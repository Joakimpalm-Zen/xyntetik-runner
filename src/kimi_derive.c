// moonshotai/Kimi-K3.1-Pro ("kimi") native safetensors foundry:
// - Local multi-shard or single-shard safetensors + config.json + tiktoken.model -> .gguf
// - Resumable 1-shard-at-a-time streaming HF conversion (<= 20 GB peak scratch disk)
// - Optional layer_map slice ingestion directly from unmodified K3.1-Pro shards
// - Protected Spine quantization (F32/BF16 norms/routers/convs/AttnRes, >=8-bit KDA/DSA gates,
//   Q4_K/Q6_K/Q8_0/BF16 bulk projections)
// - 4096-byte aligned O_DIRECT io_uring cold routed-expert bundles (lossless MXFP4 nibble
//   transpose, IQ3_XXS 3.06 bpw, Q4_K, Q8_0, or BF16)
// - Optional embedded Inferact/Kimi-K3.1-Pro-DSpark 7-token parallel drafter
//
// Compiled with QUANTIZE_CFLAGS (-fno-fast-math -ffp-contract=off).
#include "kimi.h"
#include "kimi_rans.h"

#include "compat.h"
#include "envelope.h"
#include "fp16.h"
#include "json.h"
#include "pmath.h"
#include "quants.h"
#include "runner.h"
#include "tpool.h"

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
typedef unsigned km_fp_state;
static inline km_fp_state km_ftz_clear(void) {
    unsigned csr = _mm_getcsr();
    _mm_setcsr(csr & ~0x8040u);
    return csr;
}
static inline void km_ftz_restore(km_fp_state csr) { _mm_setcsr(csr); }
#else
typedef unsigned km_fp_state;
static inline km_fp_state km_ftz_clear(void) { return 0; }
static inline void km_ftz_restore(km_fp_state csr) { (void)csr; }
#endif

// XTML sentinel marker recognized by template_detect in src/template.c (-> TMPL_KIMI_K3)
static const char KM_CHAT_TEMPLATE_XTML[] =
    "<|open|>message role=\"system\" type=\"thinking-effort\"<|sep|>"
    "`thinking_effort` guides on how much to think in your thinking channel"
    "<|close|>message<|sep|><|end_of_msg|>";

typedef struct { f16_t d; int8_t qs[32]; } km_q8_0_block;
typedef struct { uint8_t e; uint8_t qs[16]; } km_mxfp4_block;
typedef struct { uint8_t hmask[32], qs[64], scales[12]; f16_t d; } km_q3_K_block;
typedef struct { f16_t d, dmin; uint8_t scales[12], qs[128]; } km_q4_K_block;
typedef struct { uint8_t ql[128], qh[64]; int8_t scales[16]; f16_t d; } km_q6_K_block;
typedef struct { f16_t d; uint8_t qs[96]; } km_iq3_xxs_block;

_Static_assert(sizeof(km_q8_0_block)    == 34,  "km_q8_0_block size");
_Static_assert(sizeof(km_mxfp4_block)   == 17,  "km_mxfp4_block size");
_Static_assert(sizeof(km_q3_K_block)    == 110, "km_q3_K_block size");
_Static_assert(sizeof(km_q4_K_block)    == 144, "km_q4_K_block size");
_Static_assert(sizeof(km_q6_K_block)    == 210, "km_q6_K_block size");
_Static_assert(sizeof(km_iq3_xxs_block) == 98,  "km_iq3_xxs_block size");

static inline uint16_t km_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float km_e8m0_to_f32(uint8_t e) {
    if (e == 0u) return ldexpf(1.0f, -127);
    if (e == 255u) return 0.0f;
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)e << 23;
    return v.f;
}

static const float g_km_e2m1_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static uint64_t km_fnv1a64(uint64_t h, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline int km_nearest_int(float v) {
    float biased = v + 12582912.0f;
    int bits;
    memcpy(&bits, &biased, sizeof(bits));
    return (bits & 0x007fffff) - 0x00400000;
}

static inline int km_qkx_level(float v, int nmax) {
    return v > 0.0f ? km_nearest_int(v < (float)nmax ? v : (float)nmax) : 0;
}

static void km_quantize_row_q8_0(const float *x, uint8_t *dst, int n) {
    km_q8_0_block *b = (km_q8_0_block *)dst;
    for (int i = 0; i < n / 32; i++, b++) {
        const float *xp = x + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float av = fabsf(xp[j]);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        b->d = f32_to_f16_soft(d);
        for (int j = 0; j < 32; j++) b->qs[j] = (int8_t)roundf(xp[j] * id);
    }
}

static float km_make_qkx2_quants(int n, int nmax, const float *x,
                                 const float *weights, uint8_t *L,
                                 float *the_min, uint8_t *Laux,
                                 float rmin, float rdelta, int nstep) {
    float minv = x[0], maxv = x[0];
    float sum_w = weights[0], sum_x = weights[0] * x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] < minv) minv = x[i];
        if (x[i] > maxv) maxv = x[i];
        sum_w += weights[i];
        sum_x += weights[i] * x[i];
    }
    if (minv > 0.0f) minv = 0.0f;
    if (maxv == minv) {
        memset(L, 0, (size_t)n);
        *the_min = -minv;
        return 0.0f;
    }
    float iscale = (float)nmax / (maxv - minv);
    float scale = 1.0f / iscale;
    float best_mad = 0.0f;
    for (int i = 0; i < n; i++) {
        int l = km_qkx_level(iscale * (x[i] - minv), nmax);
        L[i] = (uint8_t)l;
        float diff = scale * (float)l + minv - x[i];
        best_mad += weights[i] * diff * diff;
    }
    for (int is = 0; is <= nstep; is++) {
        iscale = (rmin + rdelta * (float)is + (float)nmax) / (maxv - minv);
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < n; i++) {
            int l = km_qkx_level(iscale * (x[i] - minv), nmax);
            Laux[i] = (uint8_t)l;
            sum_l  += weights[i] * (float)l;
            sum_l2 += weights[i] * (float)(l * l);
            sum_xl += weights[i] * (float)l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D <= 0.0f) continue;
        float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
        float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
        if (this_min > 0.0f) {
            this_min = 0.0f;
            this_scale = sum_xl / sum_l2;
        }
        float mad = 0.0f;
        for (int i = 0; i < n; i++) {
            float diff = this_scale * (float)Laux[i] + this_min - x[i];
            mad += weights[i] * diff * diff;
        }
        if (mad < best_mad) {
            memcpy(L, Laux, (size_t)n);
            best_mad = mad;
            scale = this_scale;
            minv = this_min;
        }
    }
    *the_min = -minv;
    return scale;
}

static inline void km_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j    ] >> 6) << 4));
    }
}

static void km_quantize_row_q4_K(const float *x, uint8_t *dst, int n) {
    km_q4_K_block *out = (km_q4_K_block *)dst;
    for (int ib = 0; ib < n / 256; ib++, out++, x += 256) {
        uint8_t L[256], Laux[32];
        float weights[32], mins[8], scales[8];
        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < 8; j++) {
            float sum_x2 = 0.0f;
            for (int l = 0; l < 32; l++)
                sum_x2 += x[32 * j + l] * x[32 * j + l];
            float av_x = sqrtf(sum_x2 / 32.0f);
            for (int l = 0; l < 32; l++)
                weights[l] = av_x + fabsf(x[32 * j + l]);
            scales[j] = km_make_qkx2_quants(32, 15, x + 32 * j, weights,
                                            L + 32 * j, &mins[j], Laux,
                                            -1.0f, 0.1f, 20);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        float inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
        float inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
        memset(out, 0, sizeof(*out));
        for (int j = 0; j < 8; j++) {
            uint8_t ls = (uint8_t)km_nearest_int(inv_scale * scales[j]);
            uint8_t lm = (uint8_t)km_nearest_int(inv_min * mins[j]);
            if (ls > 63) ls = 63;
            if (lm > 63) lm = 63;
            if (j < 4) {
                out->scales[j] = ls;
                out->scales[j + 4] = lm;
            } else {
                out->scales[j + 4] = (uint8_t)((ls & 0xF) | ((lm & 0xF) << 4));
                out->scales[j - 4] |= (uint8_t)((ls >> 4) << 6);
                out->scales[j]     |= (uint8_t)((lm >> 4) << 6);
            }
        }
        out->d = f32_to_f16_soft(max_scale / 63.0f);
        out->dmin = f32_to_f16_soft(max_min / 63.0f);
        for (int j = 0; j < 8; j++) {
            uint8_t sc, mn;
            km_scale_min_k4(j, out->scales, &sc, &mn);
            float d = f16_to_f32(out->d) * (float)sc;
            if (d == 0.0f) continue;
            float dm = f16_to_f32(out->dmin) * (float)mn;
            for (int l = 0; l < 32; l++) {
                int q = km_nearest_int((x[32 * j + l] + dm) / d);
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                L[32 * j + l] = (uint8_t)q;
            }
        }
        uint8_t *qs = out->qs;
        for (int j = 0; j < 256; j += 64) {
            for (int l = 0; l < 32; l++)
                qs[l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 4));
            qs += 32;
        }
    }
}

static float km_make_q6_quants(int n, int nmax, const float *x, int8_t *L) {
    float vmax = 0.0f, amax = 0.0f;
    for (int i = 0; i < n; i++) {
        float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; vmax = x[i]; }
    }
    if (amax < 1e-15f) {
        memset(L, 0, (size_t)n);
        return 0.0f;
    }
    float iscale = -(float)nmax / vmax;
    float sumlx = 0.0f, suml2 = 0.0f;
    for (int i = 0; i < n; i++) {
        int l = km_nearest_int(iscale * x[i]);
        if (l < -nmax) l = -nmax;
        if (l > nmax - 1) l = nmax - 1;
        L[i] = (int8_t)(l + nmax);
        float w = x[i] * x[i];
        sumlx += w * x[i] * (float)l;
        suml2 += w * (float)(l * l);
    }
    float scale = suml2 > 0.0f ? sumlx / suml2 : 0.0f;
    float best = scale * sumlx;
    for (int is = -9; is <= 9; is++) {
        if (is == 0) continue;
        iscale = -((float)nmax + 0.1f * (float)is) / vmax;
        sumlx = suml2 = 0.0f;
        for (int i = 0; i < n; i++) {
            int l = km_nearest_int(iscale * x[i]);
            if (l < -nmax) l = -nmax;
            if (l > nmax - 1) l = nmax - 1;
            float w = x[i] * x[i];
            sumlx += w * x[i] * (float)l;
            suml2 += w * (float)(l * l);
        }
        if (suml2 > 0.0f && sumlx * sumlx > best * suml2) {
            for (int i = 0; i < n; i++) {
                int l = km_nearest_int(iscale * x[i]);
                if (l < -nmax) l = -nmax;
                if (l > nmax - 1) l = nmax - 1;
                L[i] = (int8_t)(l + nmax);
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    return scale;
}

static void km_quantize_row_q6_K(const float *x, uint8_t *dst, int n) {
    km_q6_K_block *out = (km_q6_K_block *)dst;
    for (int ib = 0; ib < n / 256; ib++, out++, x += 256) {
        int8_t L[256];
        float scales[16];
        float max_scale = 0.0f, max_abs = 0.0f;
        for (int j = 0; j < 16; j++) {
            scales[j] = km_make_q6_quants(16, 32, x + 16 * j, L + 16 * j);
            float a = fabsf(scales[j]);
            if (a > max_abs) { max_abs = a; max_scale = scales[j]; }
        }
        memset(out, 0, sizeof(*out));
        if (max_abs < 1e-15f) continue;
        float iscale = -128.0f / max_scale;
        out->d = f32_to_f16_soft(1.0f / iscale);
        for (int j = 0; j < 16; j++) {
            int l = km_nearest_int(iscale * scales[j]);
            out->scales[j] = (int8_t)(l < 127 ? l : 127);
        }
        for (int j = 0; j < 16; j++) {
            float d = f16_to_f32(out->d) * (float)out->scales[j];
            if (d == 0.0f) continue;
            for (int k = 0; k < 16; k++) {
                int l = km_nearest_int(x[16 * j + k] / d);
                if (l < -32) l = -32;
                if (l > 31) l = 31;
                L[16 * j + k] = (int8_t)(l + 32);
            }
        }
        uint8_t *ql = out->ql, *qh = out->qh;
        for (int j = 0; j < 256; j += 128) {
            for (int k = 0; k < 32; k++) {
                uint8_t q1 = L[j + k]      & 0xF;
                uint8_t q2 = L[j + k + 32] & 0xF;
                uint8_t q3 = L[j + k + 64] & 0xF;
                uint8_t q4 = L[j + k + 96] & 0xF;
                ql[k]      = (uint8_t)(q1 | (q3 << 4));
                ql[k + 32] = (uint8_t)(q2 | (q4 << 4));
                qh[k] = (uint8_t)((L[j + k] >> 4) |
                                  ((L[j + k + 32] >> 4) << 2) |
                                  ((L[j + k + 64] >> 4) << 4) |
                                  ((L[j + k + 96] >> 4) << 6));
            }
            ql += 64; qh += 32;
        }
    }
}

enum { KM_IQ3XXS_NB_CAP = 22825 };
static uint32_t   g_km_iq3xxs_qgrid[256];
static int        g_km_iq3xxs_map[4096];
static uint16_t   g_km_iq3xxs_nb[KM_IQ3XXS_NB_CAP];
static atomic_int g_km_iq3xxs_ready = 0;

static int km_iq3_cmp_pair(const void *left, const void *right) {
    const int *l = (const int *)left;
    const int *r = (const int *)right;
    return l[0] < r[0] ? -1 : l[0] > r[0] ? 1 : l[1] < r[1] ? -1 : l[1] > r[1] ? 1 : 0;
}

static inline int km_iq3_round_l(float v) {
    if (v <= 0.0f) return 0;
    if (v >= 7.0f) return 7;
    int l = km_nearest_int(v);
    return l < 0 ? 0 : (l > 7 ? 7 : l);
}

static void km_iq3xxs_tables_init(void) {
    if (atomic_load_explicit(&g_km_iq3xxs_ready, memory_order_acquire) == 2) return;
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_km_iq3xxs_ready, &expected, 1)) {
        const uint32_t *raw_grid = quants_iq3xxs_grid();
        for (int i = 0; i < 4096; i++) g_km_iq3xxs_map[i] = -1;
        for (int k = 0; k < 256; k++) {
            const uint8_t *rb = (const uint8_t *)(raw_grid + k);
            uint8_t pos[4];
            uint16_t u = 0;
            for (int i = 0; i < 4; i++) {
                int l = rb[i] >> 3;
                pos[i] = (uint8_t)(2 * l + 1);
                u |= (uint16_t)(l << (3 * i));
            }
            memcpy(g_km_iq3xxs_qgrid + k, pos, 4);
            g_km_iq3xxs_map[u] = k;
        }
        int dist2[512];
        int nb_pos = 0;
        for (int i = 0; i < 4096; i++) {
            if (g_km_iq3xxs_map[i] >= 0) continue;
            int8_t pos[4];
            for (int k = 0; k < 4; k++) pos[k] = (int8_t)(2 * ((i >> (3 * k)) & 7) + 1);
            for (int j = 0; j < 256; j++) {
                const int8_t *pg = (const int8_t *)(g_km_iq3xxs_qgrid + j);
                int d2 = 0;
                for (int k = 0; k < 4; k++) {
                    int diff = pg[k] - pos[k];
                    d2 += diff * diff;
                }
                dist2[2 * j + 0] = d2;
                dist2[2 * j + 1] = j;
            }
            qsort(dist2, 256, 2 * sizeof(int), km_iq3_cmp_pair);
            g_km_iq3xxs_map[i] = -(nb_pos + 1);
            int start = nb_pos++;
            int d2 = dist2[0], n = 0, nhave = 1;
            for (int j = 0; j < 256; j++) {
                if (dist2[2 * j] > d2) {
                    if (nhave == 2) break;
                    d2 = dist2[2 * j];
                    nhave++;
                }
                g_km_iq3xxs_nb[nb_pos++] = (uint16_t)dist2[2 * j + 1];
                n++;
            }
            g_km_iq3xxs_nb[start] = (uint16_t)n;
        }
        atomic_store_explicit(&g_km_iq3xxs_ready, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_km_iq3xxs_ready, memory_order_acquire) != 2) {}
    }
}

static int km_iq3_find_best_neighbour(const uint32_t *qgrid, const uint16_t *neighbours,
                                      const float *xval, const float *weight,
                                      float scale, int8_t *L) {
    int num_neighbors = neighbours[0];
    float best_d2 = FLT_MAX;
    int grid_index = neighbours[1];
    for (int j = 1; j <= num_neighbors; j++) {
        const int8_t *pg = (const int8_t *)(qgrid + neighbours[j]);
        float d2 = 0.0f;
        for (int i = 0; i < 4; i++) {
            float diff = scale * (float)pg[i] - xval[i];
            d2 += weight[i] * diff * diff;
        }
        if (d2 < best_d2) { best_d2 = d2; grid_index = neighbours[j]; }
    }
    const int8_t *pg = (const int8_t *)(qgrid + grid_index);
    for (int i = 0; i < 4; i++) L[i] = (int8_t)((pg[i] - 1) / 2);
    return grid_index;
}

static void km_quantize_row_iq3_xxs(const float *x, uint8_t *dst, int n) {
    km_iq3xxs_tables_init();
    const int nbl = n / 256;
    km_iq3_xxs_block *y = (km_iq3_xxs_block *)dst;
    float scales[8], weight[32], xval[32], waux[32];
    int8_t L[32], Laux[32];
    bool is_on_grid[8], is_on_grid_aux[8];
    uint8_t block_signs[4];
    uint8_t q3[96];
    uint32_t scales_and_signs[8];

    for (int ibl = 0; ibl < nbl; ibl++, y++) {
        y->d = f32_to_f16_soft(0.0f);
        memset(q3, 0, sizeof q3);
        memset(scales_and_signs, 0, sizeof scales_and_signs);
        float max_scale = 0.0f;
        const float *xbl = x + 256 * ibl;

        for (int ib = 0; ib < 8; ib++) {
            const float *xb = xbl + 32 * ib;
            for (int i = 0; i < 32; i++) {
                weight[i] = xb[i] * xb[i];
                waux[i] = sqrtf(weight[i]);
            }
            for (int k = 0; k < 4; k++) {
                int nflip = 0;
                uint8_t s = 0;
                for (int i = 0; i < 8; i++) {
                    if (xb[8 * k + i] >= 0.0f) xval[8 * k + i] = xb[8 * k + i];
                    else { xval[8 * k + i] = -xb[8 * k + i]; nflip++; s |= (uint8_t)(1u << i); }
                }
                if (nflip & 1) {
                    int imin = 0;
                    float minv = weight[8 * k] * xb[8 * k] * xb[8 * k];
                    for (int i = 1; i < 8; i++) {
                        float ax = weight[8 * k + i] * xb[8 * k + i] * xb[8 * k + i];
                        if (ax < minv) { minv = ax; imin = i; }
                    }
                    xval[8 * k + imin] = -xval[8 * k + imin];
                    s ^= (uint8_t)(1u << imin);
                }
                block_signs[k] = (uint8_t)(s & 127);
            }
            float vmax = xval[0];
            for (int i = 1; i < 32; i++) if (xval[i] > vmax) vmax = xval[i];
            memset(L, 0, sizeof L);
            if (vmax < 1e-8f) {
                scales[ib] = 0.0f;
                continue;
            }
            float best = 0.0f;
            float scale = vmax / 15.0f;
            for (int k = 0; k < 8; k++) is_on_grid[k] = true;
            for (int is = -15; is <= 15; is++) {
                float id = (15.0f + (float)is * 0.2f) / vmax;
                float this_scale = 1.0f / id;
                for (int k = 0; k < 8; k++) {
                    uint16_t u = 0;
                    for (int i = 0; i < 4; i++) {
                        int l = km_iq3_round_l(0.5f * (id * xval[4 * k + i] - 1.0f));
                        Laux[4 * k + i] = (int8_t)l;
                        u |= (uint16_t)(l << (3 * i));
                    }
                    int grid_index = g_km_iq3xxs_map[u];
                    is_on_grid_aux[k] = true;
                    if (grid_index < 0) {
                        is_on_grid_aux[k] = false;
                        const uint16_t *nb = g_km_iq3xxs_nb - grid_index - 1;
                        km_iq3_find_best_neighbour(g_km_iq3xxs_qgrid, nb,
                                                   xval + 4 * k, waux + 4 * k,
                                                   this_scale, Laux + 4 * k);
                    }
                }
                float sumqx = 0.0f, sumq2 = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float w = weight[i];
                    float q = (float)(2 * Laux[i] + 1);
                    sumqx += w * xval[i] * q;
                    sumq2 += w * q * q;
                }
                if (sumq2 > 0.0f && sumqx * sumqx > best * sumq2) {
                    scale = sumqx / sumq2;
                    best = scale * sumqx;
                    memcpy(L, Laux, 32);
                    memcpy(is_on_grid, is_on_grid_aux, sizeof is_on_grid);
                }
            }
            int n_not_ongrid = 0;
            for (int k = 0; k < 8; k++) if (!is_on_grid[k]) n_not_ongrid++;
            if (n_not_ongrid > 0 && scale > 0.0f) {
                float id = 1.0f / scale;
                for (int k = 0; k < 8; k++) {
                    if (is_on_grid[k]) continue;
                    uint16_t u = 0;
                    for (int i = 0; i < 4; i++) {
                        int l = km_iq3_round_l(0.5f * (id * xval[4 * k + i] - 1.0f));
                        u |= (uint16_t)(l << (3 * i));
                    }
                    int grid_index = g_km_iq3xxs_map[u];
                    if (grid_index < 0) {
                        const uint16_t *nb = g_km_iq3xxs_nb - grid_index - 1;
                        grid_index = km_iq3_find_best_neighbour(g_km_iq3xxs_qgrid, nb,
                                                                xval + 4 * k, waux + 4 * k,
                                                                scale, L + 4 * k);
                    }
                    const int8_t *pg = (const int8_t *)(g_km_iq3xxs_qgrid + grid_index);
                    for (int i = 0; i < 4; i++) L[4 * k + i] = (int8_t)((pg[i] - 1) / 2);
                }
                float sumqx = 0.0f, sumq2 = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float w = weight[i];
                    float q = (float)(2 * L[i] + 1);
                    sumqx += w * xval[i] * q;
                    sumq2 += w * q * q;
                }
                if (sumq2 > 0.0f) scale = sumqx / sumq2;
            }
            if (scale < 0.0f) {
                scale = -scale;
                for (int k = 0; k < 4; k++) block_signs[k] = (uint8_t)((~block_signs[k]) & 127);
            }
            for (int k = 0; k < 8; k++) {
                uint16_t u = 0;
                for (int i = 0; i < 4; i++) u |= (uint16_t)(L[4 * k + i] << (3 * i));
                int grid_index = g_km_iq3xxs_map[u];
                q3[8 * ib + k] = (uint8_t)(grid_index >= 0 ? grid_index : 0);
            }
            scales_and_signs[ib] = (uint32_t)block_signs[0]
                                 | ((uint32_t)block_signs[1] << 7)
                                 | ((uint32_t)block_signs[2] << 14)
                                 | ((uint32_t)block_signs[3] << 21);
            scales[ib] = scale;
            if (scale > max_scale) max_scale = scale;
        }
        if (max_scale == 0.0f) {
            memset(y->qs, 0, sizeof y->qs);
            continue;
        }
        float d = max_scale / 31.0f;
        y->d = f32_to_f16_soft(d * 1.0125f);
        float id = 1.0f / d;
        for (int ib = 0; ib < 8; ib++) {
            float v = 0.5f * (id * scales[ib] - 1.0f);
            int l = v <= 0.0f ? 0 : (v >= 15.0f ? 15 : km_nearest_int(v));
            if (l < 0) l = 0;
            if (l > 15) l = 15;
            scales_and_signs[ib] |= ((uint32_t)l << 28);
        }
        memcpy(q3 + 64, scales_and_signs, sizeof scales_and_signs);
        memcpy(y->qs, q3, sizeof y->qs);
    }
}

static float km_make_q3_quants(const float *x, int8_t *L) {
    float maxv = 0.0f, amax = 0.0f;
    for (int i = 0; i < 16; i++) {
        float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; maxv = x[i]; }
    }
    if (amax < 1e-15f) {
        memset(L, 0, 16u);
        return 0.0f;
    }
    float iscale = -4.0f / maxv;
    float sumlx = 0.0f, suml2 = 0.0f;
    for (int i = 0; i < 16; i++) {
        int l = km_nearest_int(iscale * x[i]);
        if (l < -4) l = -4;
        if (l > 3)  l = 3;
        L[i] = (int8_t)l;
        float w = x[i] * x[i];
        sumlx += w * x[i] * (float)l;
        suml2 += w * (float)(l * l);
    }
    for (int it = 0; it < 5; it++) {
        int n_changed = 0;
        for (int i = 0; i < 16; i++) {
            float w = x[i] * x[i];
            float slx = sumlx - w * x[i] * (float)L[i];
            if (slx > 0.0f) {
                float sl2 = suml2 - w * (float)(L[i] * L[i]);
                int nl = km_nearest_int(x[i] * sl2 / slx);
                if (nl < -4) nl = -4;
                if (nl > 3)  nl = 3;
                if (nl != (int)L[i]) {
                    slx += w * x[i] * (float)nl;
                    sl2 += w * (float)(nl * nl);
                    if (sl2 > 0.0f && slx * slx * suml2 > sumlx * sumlx * sl2) {
                        L[i] = (int8_t)nl;
                        sumlx = slx;
                        suml2 = sl2;
                        n_changed++;
                    }
                }
            }
        }
        if (!n_changed) break;
    }
    for (int i = 0; i < 16; i++) L[i] = (int8_t)(L[i] + 4);
    return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
}

static void km_quantize_row_q3_K(const float *x, uint8_t *dst, int n) {
    km_q3_K_block *out = (km_q3_K_block *)dst;
    for (int ib = 0; ib < n / 256; ib++, out++, x += 256) {
        int8_t q[256];
        float scales[16];
        float max_scale = 0.0f, amax = 0.0f;
        for (int j = 0; j < 16; j++) {
            scales[j] = km_make_q3_quants(x + 16 * j, q + 16 * j);
            float a = fabsf(scales[j]);
            if (a > amax) { amax = a; max_scale = scales[j]; }
        }
        memset(out, 0, sizeof(*out));
        if (max_scale != 0.0f) {
            float iscale = -32.0f / max_scale;
            for (int j = 0; j < 16; j++) {
                int l = km_nearest_int(iscale * scales[j]);
                if (l < -32) l = -32;
                if (l > 31)  l = 31;
                l += 32;
                if (j < 8) out->scales[j] = (uint8_t)(l & 15);
                else out->scales[j - 8] |= (uint8_t)((l & 15) << 4);
                out->scales[(j & 3) + 8] |= (uint8_t)((l >> 4) << (2 * (j >> 2)));
            }
            out->d = f32_to_f16_soft(1.0f / iscale);
        }
        for (int j = 0; j < 16; j++) {
            int sc = j < 8 ? (out->scales[j] & 15) : (out->scales[j - 8] >> 4);
            sc = (sc | (((out->scales[8 + (j & 3)] >> (2 * (j >> 2))) & 3) << 4)) - 32;
            float d = f16_to_f32(out->d) * (float)sc;
            if (d == 0.0f) continue;
            for (int k = 0; k < 16; k++) {
                int l = km_nearest_int(x[16 * j + k] / d);
                if (l < -4) l = -4;
                if (l > 3)  l = 3;
                q[16 * j + k] = (int8_t)(l + 4);
            }
        }
        int m = 0;
        uint8_t hm = 1u;
        for (int j = 0; j < 256; j++) {
            if (q[j] > 3) { out->hmask[m] |= hm; q[j] = (int8_t)(q[j] - 4); }
            if (++m == 32) { m = 0; hm = (uint8_t)(hm << 1); }
        }
        for (int j = 0; j < 256; j += 128) {
            for (int k = 0; k < 32; k++) {
                out->qs[j / 4 + k] = (uint8_t)(q[j + k] |
                                               (q[j + k + 32] << 2) |
                                               (q[j + k + 64] << 4) |
                                               (q[j + k + 96] << 6));
            }
        }
    }
}

static inline size_t km_exp_row_bytes(int qtype, int n_in) {
    return (qtype == KIMI_EXP_DUAL_E8)
         ? km_dual_e8_row_bytes(n_in)
         : ggml_row_size(qtype, (int64_t)n_in);
}

// Quantize a float32 row into `qtype` (automatically promotes 256-block K/IQ types
// to T_Q8_0 when n_in % 256 != 0 on small unit-test fixtures).
static int km_resolve_row_qtype(int qtype, int n_in) {
    if ((qtype == T_Q3_K || qtype == T_Q4_K || qtype == T_Q6_K || qtype == T_IQ3_XXS) && (n_in % 256) != 0)
        return (n_in % 32) == 0 ? T_Q8_0 : T_BF16;
    if ((qtype == T_Q8_0 || qtype == T_MXFP4 || qtype == KIMI_EXP_DUAL_E8) && (n_in % 32) != 0)
        return T_BF16;
    return qtype;
}

static bool km_encode_f32_row(int qtype, const float *src, uint8_t *dst, int n_in) {
    if (qtype == T_F32) {
        memcpy(dst, src, (size_t)n_in * 4u);
        return true;
    } else if (qtype == T_F16) {
        uint16_t *out = (uint16_t *)dst;
        for (int i = 0; i < n_in; i++) out[i] = f32_to_f16_soft(src[i]);
        return true;
    } else if (qtype == T_BF16) {
        uint16_t *out = (uint16_t *)dst;
        for (int i = 0; i < n_in; i++) out[i] = km_f32_to_bf16(src[i]);
        return true;
    } else if (qtype == T_Q8_0) {
        if ((n_in % 32) != 0) return false;
        km_quantize_row_q8_0(src, dst, n_in);
        return true;
    } else if (qtype == T_Q3_K) {
        if ((n_in % 256) != 0) return false;
        km_quantize_row_q3_K(src, dst, n_in);
        return true;
    } else if (qtype == T_Q4_K) {
        if ((n_in % 256) != 0) return false;
        km_quantize_row_q4_K(src, dst, n_in);
        return true;
    } else if (qtype == T_Q6_K) {
        if ((n_in % 256) != 0) return false;
        km_quantize_row_q6_K(src, dst, n_in);
        return true;
    } else if (qtype == T_IQ3_XXS) {
        if ((n_in % 256) != 0) return false;
        km_quantize_row_iq3_xxs(src, dst, n_in);
        return true;
    } else if (qtype == T_MXFP4) {
        if ((n_in % 32) != 0) return false;
        // Quantize float32 row into canonical block_mxfp4 (E8M0 + half-split nibbles)
        km_mxfp4_block *b = (km_mxfp4_block *)dst;
        for (int ib = 0; ib < n_in / 32; ib++, b++) {
            const float *xp = src + ib * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float a = fabsf(xp[j]);
                if (a > amax) amax = a;
            }
            if (amax < 1e-30f) {
                memset(b, 0, sizeof(*b));
                continue;
            }
            int exp_i = 0;
            frexpf(amax / 6.0f, &exp_i);
            // frexpf(v) = m * 2^exp_i with m in [0.5, 1), so ceil_pow2 >= v is 2^exp_i
            int e8 = exp_i + 127;
            if (e8 < 1) e8 = 1;
            if (e8 > 254) e8 = 254;
            b->e = (uint8_t)e8;
            float inv_d = 1.0f / km_e8m0_to_f32((uint8_t)e8);
            uint8_t nibs[32];
            for (int j = 0; j < 32; j++) {
                float v = xp[j] * inv_d;
                uint8_t sbit = v < 0.0f ? 8u : 0u;
                float av = fabsf(v);
                uint8_t mag = av > 5.0f ? 7u : av >= 3.5f ? 6u : av > 2.5f ? 5u :
                              av >= 1.75f ? 4u : av > 1.25f ? 3u : av >= 0.75f ? 2u :
                              av > 0.25f ? 1u : 0u;
                nibs[j] = (uint8_t)(sbit | mag);
            }
            for (int j = 0; j < 16; j++)
                b->qs[j] = (uint8_t)(nibs[j] | (nibs[j + 16] << 4));
        }
        return true;
    } else if (qtype == KIMI_EXP_DUAL_E8) {
        return km_dual_e8_encode_row(src, dst, n_in);
    }
    return false;
}

// Losslessly repack 1 row of compressed-tensors MXFP4 (consecutive pairs wp[n_in/2]
// + E8M0 ws[n_in/32]) into Runner's canonical block_mxfp4 (half-split [0..15 | 16..31]),
// or dequantize to float32 for re-quantizing into IQ3_XXS / Q4_K / Q8_0.
static void km_ct_mxfp4_row_to_runner(const uint8_t *wp, const uint8_t *ws,
                                      uint8_t *dst_mxfp4, int n_in) {
    km_mxfp4_block *b = (km_mxfp4_block *)dst_mxfp4;
    for (int ib = 0; ib < n_in / 32; ib++, b++) {
        const uint8_t *p = wp + ib * 16;
        b->e = ws[ib];
        for (int j = 0; j < 16; j++) {
            uint8_t n_lo = (j & 1) ? (p[j >> 1] >> 4)       : (p[j >> 1] & 0xFu);
            uint8_t n_hi = (j & 1) ? (p[8 + (j >> 1)] >> 4) : (p[8 + (j >> 1)] & 0xFu);
            if (n_lo == 8u) n_lo = 0u; // canonicalize E2M1 -0.0 -> +0.0 (0-ULP identical)
            if (n_hi == 8u) n_hi = 0u;
            b->qs[j] = (uint8_t)(n_lo | (n_hi << 4));
        }
    }
}

static void km_ct_mxfp4_row_to_f32(const uint8_t *wp, const uint8_t *ws,
                                   float *dst_f32, int n_in) {
    for (int ib = 0; ib < n_in / 32; ib++) {
        const uint8_t *p = wp + ib * 16;
        float d = km_e8m0_to_f32(ws[ib]);
        float *y = dst_f32 + ib * 32;
        for (int k = 0; k < 16; k++) {
            uint8_t byte = p[k];
            y[2 * k + 0] = g_km_e2m1_lut[byte & 0xFu] * d;
            y[2 * k + 1] = g_km_e2m1_lut[byte >> 4]   * d;
        }
    }
}

// -----------------------------------------------------------------------------
// Safetensors single-shard mmap reader (opens at most 1 shard at a time!)
// -----------------------------------------------------------------------------
typedef struct {
    char    *name;
    char     dtype[12];
    int      n_dims;
    int64_t  shape[4];
    uint64_t data_off;
    uint64_t data_len;
} km_st_entry;

typedef struct {
    char        path[1024];
    bool        temp_downloaded;
    uint8_t    *map_base;
    size_t      map_len;
    uint64_t    body_off;
    km_st_entry *entries;
    int         n_entries;
#if !defined(_WIN32)
    int         fd;
#endif
} km_st_shard;

static inline int km_fseek64(FILE *fp, uint64_t pos) {
#if defined(_WIN32)
    return _fseeki64(fp, (__int64)pos, SEEK_SET);
#else
    return fseeko(fp, (off_t)pos, SEEK_SET);
#endif
}

static void km_st_close(km_st_shard *sh) {
    if (!sh) return;
    if (sh->entries) {
        for (int i = 0; i < sh->n_entries; i++) free(sh->entries[i].name);
        free(sh->entries);
    }
#if defined(_WIN32)
    free(sh->map_base);
#else
    if (sh->map_base && sh->map_base != MAP_FAILED)
        munmap(sh->map_base, sh->map_len);
    if (sh->fd >= 0) close(sh->fd);
#endif
    if (sh->temp_downloaded && sh->path[0]) (void)plat_remove(sh->path);
    memset(sh, 0, sizeof(*sh));
#if !defined(_WIN32)
    sh->fd = -1;
#endif
}

static bool km_fetch_streaming_shard(const char *repo, const char *shard_rel,
                                     const char *scratch_dir, char *out_path, size_t out_cap,
                                     bool *owned_out) {
    if (owned_out) *owned_out = false;
    if (!repo || !*repo || !shard_rel || !*shard_rel) return false;
#if defined(_WIN32)
    (void)scratch_dir; (void)out_path; (void)out_cap;
    fprintf(stderr, "error: derive(kimi): RUNNER_KIMI_STREAM_REPO streaming requires POSIX tools\n");
    return false;
#else
    const char *sdir = (scratch_dir && *scratch_dir) ? scratch_dir : "/tmp";
    snprintf(out_path, out_cap, "%s/%s", sdir, shard_rel);
    char dl_lock[1152], owned_mark[1152];
    snprintf(dl_lock, sizeof(dl_lock), "%s.downloading", out_path);
    snprintf(owned_mark, sizeof(owned_mark), "%s.prefetched", out_path);
    plat_stat_t st;
    // Wait seamlessly if an async prefetcher is still streaming this shard into <out_path>.downloading
    int waited_s = 0;
    while (plat_stat(dl_lock, &st) == 0 && waited_s < 3600) {
        if (waited_s == 0)
            fprintf(stderr, "derive(kimi): waiting for prefetched shard %s ...\n", shard_rel);
        sleep(1);
        waited_s++;
    }
    if (plat_stat(dl_lock, &st) == 0) {
        fprintf(stderr, "error: derive(kimi): timed out waiting for %s lock release\n", dl_lock);
        return false;
    }
    if (plat_stat(out_path, &st) == 0 && st.st_size > 64) {
        bool has_mark = (plat_stat(owned_mark, &st) == 0);
        if (has_mark) (void)plat_remove(owned_mark);
        if (owned_out) *owned_out = has_mark;
        return true;
    }

    char url[1024], cache_sub[1152];
    snprintf(url, sizeof(url), "https://huggingface.co/%s/resolve/main/%s", repo, shard_rel);
    snprintf(cache_sub, sizeof(cache_sub), "%s/.kimi_hf_cache_%ld", sdir, (long)getpid());
    char cmd[8192];
    int cn = snprintf(cmd, sizeof(cmd),
             "(hf download \"%s\" \"%s\" --local-dir \"%s\" --cache-dir \"%s\" >/dev/null 2>&1 && rm -rf \"%s\") || "
             "(rm -rf \"%s\" && curl -fL --retry 5 -o \"%s.part\" \"%s\" && mv \"%s.part\" \"%s\")",
             repo, shard_rel, sdir, cache_sub, cache_sub, cache_sub, out_path, url, out_path, out_path);
    if (cn <= 0 || (size_t)cn >= sizeof(cmd)) return false;
    fprintf(stderr, "derive(kimi): streaming 1 shard %s from %s -> %s ...\n",
            shard_rel, repo, out_path);
    int rc = system(cmd);
    if (rc == 0 && plat_stat(out_path, &st) == 0 && st.st_size > 64) {
        if (owned_out) *owned_out = true;
        return true;
    }
    return false;
#endif
}

static bool km_st_open(km_st_shard *sh, const char *src_dir, const char *shard_rel,
                       const char *stream_repo, const char *scratch_dir) {
    if (!sh || !src_dir || !shard_rel) return false;
    memset(sh, 0, sizeof(*sh));
#if !defined(_WIN32)
    sh->fd = -1;
#endif
    snprintf(sh->path, sizeof(sh->path), "%s/%s", src_dir, shard_rel);
    plat_stat_t st;
    if (plat_stat(sh->path, &st) != 0) {
        bool owned = false;
        if (!km_fetch_streaming_shard(stream_repo, shard_rel, scratch_dir,
                                      sh->path, sizeof(sh->path), &owned)) {
            fprintf(stderr, "error: derive(kimi): missing safetensors shard '%s/%s'\n",
                    src_dir, shard_rel);
            return false;
        }
        sh->temp_downloaded = owned;
    }

#if defined(_WIN32)
    size_t flen = 0;
    sh->map_base = (uint8_t *)plat_read_file(sh->path, SIZE_MAX, &flen);
    if (!sh->map_base || flen < 16) { km_st_close(sh); return false; }
    sh->map_len = flen;
#else
    sh->fd = plat_open(sh->path, O_RDONLY, 0);
    if (sh->fd < 0) return false;
    struct stat fst;
    if (fstat(sh->fd, &fst) != 0 || fst.st_size < 16) { km_st_close(sh); return false; }
    sh->map_len = (size_t)fst.st_size;
    sh->map_base = (uint8_t *)mmap(NULL, sh->map_len, PROT_READ, MAP_PRIVATE, sh->fd, 0);
    if (sh->map_base == MAP_FAILED) { sh->map_base = NULL; km_st_close(sh); return false; }
#endif

    uint64_t hdr_len = 0;
    memcpy(&hdr_len, sh->map_base, 8);
    if (hdr_len == 0 || 8ULL + hdr_len > sh->map_len) {
        km_st_close(sh);
        return false;
    }
    sh->body_off = 8ULL + hdr_len;
    jv *root = json_parse((const char *)(sh->map_base + 8), (size_t)hdr_len);
    if (!root || root->type != J_OBJ) {
        jv_free(root);
        km_st_close(sh);
        return false;
    }

    sh->entries = (km_st_entry *)calloc((size_t)(root->n > 0 ? root->n : 1), sizeof(km_st_entry));
    if (!sh->entries) { jv_free(root); km_st_close(sh); return false; }

    for (int i = 0; i < root->n; i++) {
        const char *k = root->keys[i];
        jv *v = root->items[i];
        if (!k || !strcmp(k, "__metadata__") || !v || v->type != J_OBJ) continue;
        const char *dt = jv_str(jv_get(v, "dtype"), "");
        jv *shp = jv_get(v, "shape");
        jv *offs = jv_get(v, "data_offsets");
        if (!shp || shp->type != J_ARR || shp->n > 4 ||
            !offs || offs->type != J_ARR || offs->n != 2)
            continue;
        km_st_entry *e = &sh->entries[sh->n_entries++];
        e->name = strdup(k);
        snprintf(e->dtype, sizeof(e->dtype), "%s", dt);
        e->n_dims = shp->n;
        for (int d = 0; d < shp->n; d++) e->shape[d] = (int64_t)jv_num(shp->items[d], 0);
        uint64_t o0 = (uint64_t)jv_num(offs->items[0], 0);
        uint64_t o1 = (uint64_t)jv_num(offs->items[1], 0);
        e->data_off = o0;
        e->data_len = o1 >= o0 ? (o1 - o0) : 0ULL;
    }
    jv_free(root);
    return true;
}

static const km_st_entry *km_st_find(const km_st_shard *sh, const char *name) {
    if (!sh) return NULL;
    for (int i = 0; i < sh->n_entries; i++)
        if (sh->entries[i].name && !strcmp(sh->entries[i].name, name))
            return &sh->entries[i];
    return NULL;
}

static const uint8_t *km_st_ptr(const km_st_shard *sh, const km_st_entry *e) {
    if (!sh || !e || sh->body_off + e->data_off + e->data_len > sh->map_len) return NULL;
    return sh->map_base + sh->body_off + e->data_off;
}

static void km_read_elem_as_f32(const uint8_t *raw, const char *dtype, size_t n, float *dst) {
    if (!strcmp(dtype, "F32")) {
        memcpy(dst, raw, n * 4u);
    } else if (!strcmp(dtype, "BF16")) {
        const uint16_t *h = (const uint16_t *)raw;
        for (size_t i = 0; i < n; i++) dst[i] = bf16_to_f32(h[i]);
    } else if (!strcmp(dtype, "F16")) {
        const f16_t *h = (const f16_t *)raw;
        for (size_t i = 0; i < n; i++) dst[i] = f16_to_f32(h[i]);
    } else {
        memset(dst, 0, n * 4u);
    }
}

// -----------------------------------------------------------------------------
// Tiktoken BPE -> GPT-2 byte-level BPE tokens & exact canonical tiktoken merges
// -----------------------------------------------------------------------------
typedef struct {
    uint8_t *bytes;
    uint32_t len;
} km_raw_piece;

typedef struct {
    int       n_vocab;
    int       bos_id, eos_id, unk_id, pad_id;
    char    **tokens;
    float    *scores;
    int32_t  *token_type;
    char    **merges;
    int       n_merges;
} km_vocab;

static void km_vocab_free(km_vocab *v) {
    if (!v) return;
    if (v->tokens) {
        for (int i = 0; i < v->n_vocab; i++) free(v->tokens[i]);
        free(v->tokens);
    }
    if (v->merges) {
        for (int i = 0; i < v->n_merges; i++) free(v->merges[i]);
        free(v->merges);
    }
    free(v->scores);
    free(v->token_type);
    memset(v, 0, sizeof(*v));
}

static void km_b2u_init(uint16_t b2u[256]) {
    int n = 0;
    for (int b = 0; b < 256; b++) {
        bool keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        b2u[b] = (uint16_t)(keep ? b : 256 + n++);
    }
}

static char *km_bytes_to_gpt2_utf8(const uint8_t *bytes, uint32_t len, const uint16_t b2u[256]) {
    char *out = (char *)malloc((size_t)len * 3u + 1u);
    if (!out) return NULL;
    size_t p = 0;
    for (uint32_t i = 0; i < len; i++) {
        uint16_t cp = b2u[bytes[i]];
        if (cp < 0x80u) {
            out[p++] = (char)cp;
        } else {
            out[p++] = (char)(0xC0u | (cp >> 6));
            out[p++] = (char)(0x80u | (cp & 0x3Fu));
        }
    }
    out[p] = '\0';
    return out;
}

static int km_b64_val(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static uint8_t *km_b64_decode(const char *s, size_t slen, uint32_t *out_len) {
    uint8_t *out = (uint8_t *)malloc((slen * 3u) / 4u + 4u);
    if (!out) return NULL;
    uint32_t n = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < slen; i++) {
        if (s[i] == '=') break;
        int v = km_b64_val(s[i]);
        if (v < 0) continue;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out[n++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }
    *out_len = n;
    return out;
}

static int km_raw_lookup(const km_raw_piece *pieces, const int *htab, uint32_t hmask,
                         const uint8_t *bytes, uint32_t len) {
    uint64_t h = km_fnv1a64(14695981039346656037ULL, bytes, len);
    uint32_t slot = (uint32_t)h & hmask;
    while (htab[slot] >= 0) {
        int idx = htab[slot];
        if (pieces[idx].len == len && (len == 0 || memcmp(pieces[idx].bytes, bytes, len) == 0))
            return idx;
        slot = (slot + 1u) & hmask;
    }
    return -1;
}

static bool km_build_synthetic_vocab(int n_vocab, km_vocab *v) {
    memset(v, 0, sizeof(*v));
    if (n_vocab < 64) return false;
    v->n_vocab    = n_vocab;
    v->tokens     = (char **)calloc((size_t)n_vocab, sizeof(char *));
    v->scores     = (float *)calloc((size_t)n_vocab, sizeof(float));
    v->token_type = (int32_t *)calloc((size_t)n_vocab, sizeof(int32_t));
    if (!v->tokens || !v->scores || !v->token_type) { km_vocab_free(v); return false; }

    int n_spec = n_vocab >= 512 ? 32 : 8;
    int spec_base = n_vocab - n_spec;
    uint16_t b2u[256];
    km_b2u_init(b2u);
    for (int i = 0; i < spec_base; i++) {
        if (i < 256) {
            uint8_t b = (uint8_t)i;
            v->tokens[i] = km_bytes_to_gpt2_utf8(&b, 1, b2u);
        } else {
            char buf[32];
            snprintf(buf, sizeof(buf), "tok%d", i);
            v->tokens[i] = strdup(buf);
        }
        v->token_type[i] = 1; // TT_NORMAL
        v->scores[i] = -(float)i;
    }
    for (int i = spec_base; i < n_vocab; i++) {
        char buf[64];
        int off = i - spec_base;
        if (off == 0)      { snprintf(buf, sizeof(buf), "[BOS]");          v->bos_id = i; v->token_type[i] = 3; }
        else if (off == 1) { snprintf(buf, sizeof(buf), "[EOS]");          v->token_type[i] = 3; }
        else if (off == 2) { snprintf(buf, sizeof(buf), "<|end_of_msg|>"); v->eos_id = i; v->token_type[i] = 3; }
        else if (off == 3) { snprintf(buf, sizeof(buf), "<|open|>");       v->token_type[i] = 4; }
        else if (off == 4) { snprintf(buf, sizeof(buf), "<|close|>");      v->token_type[i] = 4; }
        else if (off == 5) { snprintf(buf, sizeof(buf), "<|sep|>");        v->token_type[i] = 4; }
        else if (n_spec >= 16 && off == 6) { snprintf(buf, sizeof(buf), "<|media_begin|>");   v->token_type[i] = 3; }
        else if (n_spec >= 16 && off == 7) { snprintf(buf, sizeof(buf), "<|media_content|>"); v->token_type[i] = 3; }
        else if (n_spec >= 16 && off == 8) { snprintf(buf, sizeof(buf), "<|media_end|>");     v->token_type[i] = 3; }
        else if (n_spec >= 16 && off == 9) { snprintf(buf, sizeof(buf), "<|media_pad|>");     v->token_type[i] = 3; }
        else if (i == n_vocab - 2) { snprintf(buf, sizeof(buf), "[UNK]");  v->unk_id = i; v->token_type[i] = 3; }
        else if (i == n_vocab - 1) { snprintf(buf, sizeof(buf), "[PAD]");  v->pad_id = i; v->token_type[i] = 3; }
        else { snprintf(buf, sizeof(buf), "<|reserved_token_%d|>", i);     v->token_type[i] = 3; }
        v->tokens[i] = strdup(buf);
    }
    v->n_merges = 1;
    v->merges = (char **)calloc(1, sizeof(char *));
    v->merges[0] = strdup("t o");
    return true;
}

static bool km_load_tiktoken_vocab(const char *src_dir, int n_vocab, km_vocab *v) {
    char tt_path[1024];
    snprintf(tt_path, sizeof(tt_path), "%s/tiktoken.model", src_dir);
    size_t tt_len = 0;
    char *tt_text = plat_read_file(tt_path, 32ULL * 1024ULL * 1024ULL, &tt_len);
    if (!tt_text) return km_build_synthetic_vocab(n_vocab, v);

    memset(v, 0, sizeof(*v));
    v->n_vocab    = n_vocab;
    v->tokens     = (char **)calloc((size_t)n_vocab, sizeof(char *));
    v->scores     = (float *)calloc((size_t)n_vocab, sizeof(float));
    v->token_type = (int32_t *)calloc((size_t)n_vocab, sizeof(int32_t));
    km_raw_piece *pieces = (km_raw_piece *)calloc((size_t)n_vocab, sizeof(km_raw_piece));
    if (!v->tokens || !v->scores || !v->token_type || !pieces) {
        free(tt_text);
        free(pieces);
        km_vocab_free(v);
        return false;
    }

    int n_bpe = 0;
    char *cur = tt_text;
    while (*cur) {
        while (*cur == '\r' || *cur == '\n' || *cur == ' ' || *cur == '\t') cur++;
        if (!*cur) break;
        char *sp = cur;
        while (*sp && *sp != ' ' && *sp != '\t' && *sp != '\r' && *sp != '\n') sp++;
        size_t b64_len = (size_t)(sp - cur);
        while (*sp == ' ' || *sp == '\t') sp++;
        int rank = (int)strtol(sp, &cur, 10);
        if (rank >= 0 && rank < n_vocab && b64_len > 0) {
            uint32_t blen = 0;
            uint8_t *raw = km_b64_decode(sp - b64_len - (size_t)(sp - (cur - (size_t)0) > 0 ? 0 : 0), 0, &blen);
            free(raw);
        }
    }
    // Clean second pass with exact token start pointer
    cur = tt_text;
    while (*cur) {
        while (*cur == '\r' || *cur == '\n' || *cur == ' ' || *cur == '\t') cur++;
        if (!*cur) break;
        char *tok_s = cur;
        while (*cur && *cur != ' ' && *cur != '\t' && *cur != '\r' && *cur != '\n') cur++;
        size_t b64_len = (size_t)(cur - tok_s);
        while (*cur == ' ' || *cur == '\t') cur++;
        int rank = (int)strtol(cur, &cur, 10);
        if (rank >= 0 && rank < n_vocab && b64_len > 0 && !pieces[rank].bytes) {
            pieces[rank].bytes = km_b64_decode(tok_s, b64_len, &pieces[rank].len);
            if (rank + 1 > n_bpe) n_bpe = rank + 1;
        }
    }
    free(tt_text);

    if (n_bpe <= 0 || n_bpe > n_vocab) {
        for (int i = 0; i < n_vocab; i++) free(pieces[i].bytes);
        free(pieces);
        km_vocab_free(v);
        return km_build_synthetic_vocab(n_vocab, v);
    }

    uint16_t b2u[256];
    km_b2u_init(b2u);
    for (int i = 0; i < n_bpe; i++) {
        v->tokens[i] = km_bytes_to_gpt2_utf8(pieces[i].bytes, pieces[i].len, b2u);
        v->token_type[i] = 1; // TT_NORMAL
        v->scores[i] = -(float)i;
    }

    // Populate special tokens [n_bpe .. n_vocab - 1] with Kimi-K3.1-Pro defaults,
    // then overlay exact strings/flags from tokenizer_config.json if present.
    v->bos_id = n_bpe < n_vocab ? n_bpe : 0;
    v->eos_id = (n_bpe + 2) < n_vocab ? (n_bpe + 2) : (n_vocab - 1);
    v->unk_id = n_vocab >= 2 ? (n_vocab - 2) : 0;
    v->pad_id = n_vocab - 1;

    for (int i = n_bpe; i < n_vocab; i++) {
        char buf[64];
        int off = i - n_bpe;
        int32_t tt = 3; // TT_CONTROL
        if (off == 0)          snprintf(buf, sizeof(buf), "[BOS]");
        else if (off == 1)     snprintf(buf, sizeof(buf), "[EOS]");
        else if (off == 2)     snprintf(buf, sizeof(buf), "<|end_of_msg|>");
        else if (off == 3)   { snprintf(buf, sizeof(buf), "<|open|>");  tt = 4; }
        else if (off == 4)   { snprintf(buf, sizeof(buf), "<|close|>"); tt = 4; }
        else if (off == 5)   { snprintf(buf, sizeof(buf), "<|sep|>");   tt = 4; }
        else if (off == 6)     snprintf(buf, sizeof(buf), "[start_header_id]");
        else if (off == 7)     snprintf(buf, sizeof(buf), "[end_header_id]");
        else if (off == 9)     snprintf(buf, sizeof(buf), "[EOT]");
        else if (off == 18)    snprintf(buf, sizeof(buf), "<|media_begin|>");
        else if (off == 19)    snprintf(buf, sizeof(buf), "<|media_content|>");
        else if (off == 20)    snprintf(buf, sizeof(buf), "<|media_end|>");
        else if (off == 21)    snprintf(buf, sizeof(buf), "<|media_pad|>");
        else if (off == 65)    snprintf(buf, sizeof(buf), "<osagent_mode>");
        else if (i == n_vocab - 2) snprintf(buf, sizeof(buf), "[UNK]");
        else if (i == n_vocab - 1) snprintf(buf, sizeof(buf), "[PAD]");
        else                   snprintf(buf, sizeof(buf), "<|reserved_token_%d|>", i);
        v->tokens[i] = strdup(buf);
        v->token_type[i] = tt;
    }

    char tc_path[1024];
    snprintf(tc_path, sizeof(tc_path), "%s/tokenizer_config.json", src_dir);
    size_t tc_len = 0;
    char *tc_txt = plat_read_file(tc_path, 8ULL * 1024ULL * 1024ULL, &tc_len);
    if (tc_txt) {
        jv *tc = json_parse(tc_txt, tc_len);
        free(tc_txt);
        jv *ad = jv_get(tc, "added_tokens_decoder");
        if (ad && ad->type == J_OBJ) {
            for (int i = 0; i < ad->n; i++) {
                int tid = atoi(ad->keys[i]);
                jv * item = ad->items[i];
                const char *cnt = jv_str(jv_get(item, "content"), NULL);
                if (tid >= n_bpe && tid < n_vocab && cnt && *cnt) {
                    free(v->tokens[tid]);
                    v->tokens[tid] = strdup(cnt);
                    bool sp = jv_bool(jv_get(item, "special"), true);
                    v->token_type[tid] = sp ? 3 : 4;
                    if (!strcmp(cnt, "[BOS]")) v->bos_id = tid;
                    else if (!strcmp(cnt, "<|end_of_msg|>")) v->eos_id = tid;
                    else if (!strcmp(cnt, "[UNK]")) v->unk_id = tid;
                    else if (!strcmp(cnt, "[PAD]")) v->pad_id = tid;
                }
            }
        }
        jv_free(tc);
    }

    // Recover exact canonical tiktoken BPE merges in O(n_bpe * avg_len^2)
    uint32_t hcap = 1024u;
    while ((int)hcap < n_bpe * 2) hcap <<= 1;
    int *htab = (int *)malloc(sizeof(int) * hcap);
    for (uint32_t i = 0; i < hcap; i++) htab[i] = -1;
    uint32_t hmask = hcap - 1u;
    for (int i = 0; i < n_bpe; i++) {
        uint64_t h = km_fnv1a64(14695981039346656037ULL, pieces[i].bytes, pieces[i].len);
        uint32_t slot = (uint32_t)h & hmask;
        while (htab[slot] >= 0) slot = (slot + 1u) & hmask;
        htab[slot] = i;
    }

    int mcap = n_bpe + 16;
    v->merges = (char **)malloc(sizeof(char *) * (size_t)mcap);
    for (int i = 0; i < n_bpe; i++) {
        uint32_t blen = pieces[i].len;
        if (blen < 2 || blen > 128) continue;
        const uint8_t *bp = pieces[i].bytes;
        uint32_t starts[129];
        int np = (int)blen;
        for (int p = 0; p <= np; p++) starts[p] = (uint32_t)p;
        while (np > 2) {
            int best_p = -1;
            int best_rank = i;
            for (int p = 0; p < np - 1; p++) {
                uint32_t off = starts[p];
                uint32_t plen = starts[p + 2] - off;
                int r = km_raw_lookup(pieces, htab, hmask, bp + off, plen);
                if (r >= 0 && r < best_rank) {
                    best_rank = r;
                    best_p = p;
                }
            }
            if (best_p < 0) break;
            for (int p = best_p + 1; p < np; p++) starts[p] = starts[p + 1];
            np--;
        }
        if (np == 2) {
            int r1 = km_raw_lookup(pieces, htab, hmask, bp, starts[1]);
            int r2 = km_raw_lookup(pieces, htab, hmask, bp + starts[1], blen - starts[1]);
            if (r1 >= 0 && r2 >= 0) {
                const char *s1 = v->tokens[r1], *s2 = v->tokens[r2];
                size_t l1 = strlen(s1), l2 = strlen(s2);
                char *ms = (char *)malloc(l1 + 1u + l2 + 1u);
                memcpy(ms, s1, l1);
                ms[l1] = ' ';
                memcpy(ms + l1 + 1u, s2, l2 + 1u);
                if (v->n_merges == mcap) {
                    mcap *= 2;
                    v->merges = (char **)realloc(v->merges, sizeof(char *) * (size_t)mcap);
                }
                v->merges[v->n_merges++] = ms;
            }
        }
    }
    if (v->n_merges == 0) {
        v->merges[v->n_merges++] = strdup("t o");
    }

    free(htab);
    for (int i = 0; i < n_vocab; i++) free(pieces[i].bytes);
    free(pieces);
    return true;
}

// -----------------------------------------------------------------------------
// GGUF binary header writer
// -----------------------------------------------------------------------------
typedef struct {
    uint8_t *buf;
    size_t   pos;
    size_t   cap;
    uint64_t n_kv;
    bool     failed;
} km_gw;

static void km_gw_reserve(km_gw *w, size_t add) {
    if (w->failed) return;
    if (add > SIZE_MAX - w->pos) { w->failed = true; return; }
    size_t need = w->pos + add;
    if (need <= w->cap) return;
    size_t ncap = w->cap ? w->cap : 1048576u;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2u) { ncap = need; break; }
        ncap *= 2u;
    }
    uint8_t *nb = (uint8_t *)realloc(w->buf, ncap);
    if (!nb) { w->failed = true; return; }
    w->buf = nb;
    w->cap = ncap;
}
static void km_gw_bytes(km_gw *w, const void *p, size_t n) {
    if (w->failed) return;
    km_gw_reserve(w, n);
    if (w->failed) return;
    if (n > 0) memcpy(w->buf + w->pos, p, n);
    w->pos += n;
}
static void km_gw_u8 (km_gw *w, uint8_t  v) { km_gw_bytes(w, &v, 1); }
static void km_gw_u16(km_gw *w, uint16_t v) { km_gw_bytes(w, &v, 2); }
static void km_gw_u32(km_gw *w, uint32_t v) { km_gw_bytes(w, &v, 4); }
static void km_gw_i32(km_gw *w, int32_t  v) { km_gw_bytes(w, &v, 4); }
static void km_gw_u64(km_gw *w, uint64_t v) { km_gw_bytes(w, &v, 8); }
static void km_gw_f32(km_gw *w, float    v) { km_gw_bytes(w, &v, 4); }
static void km_gw_str(km_gw *w, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    km_gw_u64(w, n);
    km_gw_bytes(w, s, (size_t)n);
}
static void km_gw_kv_str(km_gw *w, const char *k, const char *v) {
    w->n_kv++; km_gw_str(w, k); km_gw_u32(w, GGUF_T_STR); km_gw_str(w, v);
}
static void km_gw_kv_u16(km_gw *w, const char *k, uint16_t v) {
    w->n_kv++; km_gw_str(w, k); km_gw_u32(w, GGUF_T_U16); km_gw_u16(w, v);
}
static void km_gw_kv_u32(km_gw *w, const char *k, uint32_t v) {
    w->n_kv++; km_gw_str(w, k); km_gw_u32(w, GGUF_T_U32); km_gw_u32(w, v);
}
static void km_gw_kv_i32(km_gw *w, const char *k, int32_t v) {
    w->n_kv++; km_gw_str(w, k); km_gw_u32(w, GGUF_T_I32); km_gw_i32(w, v);
}
static void km_gw_kv_u64(km_gw *w, const char *k, uint64_t v) {
    w->n_kv++; km_gw_str(w, k); km_gw_u32(w, GGUF_T_U64); km_gw_u64(w, v);
}

static uint64_t km_hash_chunk64(const void *data, size_t len, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 0xcbf29ce484222325ULL ^ (seed * 0x9e3779b97f4a7c15ULL) ^ (uint64_t)len;
    size_t n8 = len >> 3;
    for (size_t i = 0; i < n8; i++) {
        uint64_t w = 0ULL;
        memcpy(&w, p + (i << 3), 8u);
        h ^= w;
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    }
    for (size_t i = n8 << 3; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001b3ULL;
    }
    h ^= (h >> 31);
    return h ? h : 1ULL;
}
static void km_gw_kv_f32(km_gw *w, const char *k, float v) {
    w->n_kv++; km_gw_str(w, k); km_gw_u32(w, GGUF_T_F32); km_gw_f32(w, v);
}
static void km_gw_kv_bool(km_gw *w, const char *k, bool v) {
    w->n_kv++; km_gw_str(w, k); km_gw_u32(w, GGUF_T_BOOL); km_gw_u8(w, v ? 1u : 0u);
}
static void km_gw_kv_arr_u32(km_gw *w, const char *k, const uint32_t *a, uint64_t n) {
    w->n_kv++; km_gw_str(w, k); km_gw_u32(w, GGUF_T_ARR); km_gw_u32(w, GGUF_T_U32);
    km_gw_u64(w, n); km_gw_bytes(w, a, (size_t)n * 4u);
}
static void km_gw_kv_arr_i32(km_gw *w, const char *k, const int32_t *a, uint64_t n) {
    w->n_kv++; km_gw_str(w, k); km_gw_u32(w, GGUF_T_ARR); km_gw_u32(w, GGUF_T_I32);
    km_gw_u64(w, n); km_gw_bytes(w, a, (size_t)n * 4u);
}
static void km_gw_kv_arr_u16(km_gw *w, const char *k, const uint16_t *a, uint64_t n) {
    w->n_kv++; km_gw_str(w, k); km_gw_u32(w, GGUF_T_ARR); km_gw_u32(w, GGUF_T_U16);
    km_gw_u64(w, n); km_gw_bytes(w, a, (size_t)n * 2u);
}
static void km_gw_kv_arr_f32(km_gw *w, const char *k, const float *a, uint64_t n) {
    w->n_kv++; km_gw_str(w, k); km_gw_u32(w, GGUF_T_ARR); km_gw_u32(w, GGUF_T_F32);
    km_gw_u64(w, n); km_gw_bytes(w, a, (size_t)n * 4u);
}
static void km_gw_kv_arr_str(km_gw *w, const char *k, char *const *a, uint64_t n) {
    w->n_kv++; km_gw_str(w, k); km_gw_u32(w, GGUF_T_ARR); km_gw_u32(w, GGUF_T_STR);
    km_gw_u64(w, n);
    for (uint64_t i = 0; i < n; i++) km_gw_str(w, a[i] ? a[i] : "");
}

// -----------------------------------------------------------------------------
// Planned output tensor entry
// -----------------------------------------------------------------------------
typedef enum {
    KM_SRC_NORM_F32 = 0,     // 1D norm/bias -> F32
    KM_SRC_ALOG_SLICE,       // 1D A_log[:kda_heads] -> F32
    KM_SRC_CONV1D,           // [dim, 1, K] -> [K, dim] F32
    KM_SRC_PROJ_2D,          // [n_out, n_in] -> GGUF [n_in, n_out] in target qtype
    KM_SRC_HOT_GATE_UP,      // 3D [exp_in, 2*n_ff_exp, n_hot]
    KM_SRC_HOT_DOWN,         // 3D [n_ff_exp, exp_in, n_hot]
    KM_SRC_COLD_BUNDLE,      // 2D T_I8 [cold_bundle_stride, n_cold], 4096-byte aligned!
    KM_SRC_DSPARK_NORM,      // DSpark 1D norm/bias -> F32
    KM_SRC_DSPARK_2D,        // DSpark 2D matrix -> GGUF [n_in, n_out]
} km_src_kind;

typedef struct {
    char        name[128];
    char        st_key[192];
    int         layer_out;
    int         layer_orig;
    km_src_kind kind;
    int         type;
    int         n_dims;
    uint64_t    ne[3];
    uint64_t    nbytes;
    uint64_t    offset;
    size_t      dir_ne0_pos;
    size_t      dir_off_pos;
    bool        align_4k;
} km_out_tensor;

typedef struct {
    km_out_tensor *list;
    int            n;
    int            cap;
} km_plan;

static void km_plan_add(km_plan *p, const char *name, const char *st_key,
                        int layer_out, int layer_orig, km_src_kind kind,
                        int type, int n_dims, uint64_t ne0, uint64_t ne1, uint64_t ne2,
                        bool align_4k) {
    if (p->n == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 512;
        p->list = (km_out_tensor *)realloc(p->list, (size_t)p->cap * sizeof(km_out_tensor));
    }
    km_out_tensor *t = &p->list[p->n++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    if (st_key) snprintf(t->st_key, sizeof(t->st_key), "%s", st_key);
    t->layer_out  = layer_out;
    t->layer_orig = layer_orig;
    t->kind       = kind;
    t->type       = type;
    t->n_dims     = n_dims;
    t->ne[0]      = ne0;
    t->ne[1]      = ne1;
    t->ne[2]      = ne2;
    t->align_4k   = align_4k;
    size_t rb = ggml_row_size(type, (int64_t)ne0);
    uint64_t rows = (n_dims >= 2 ? ne1 : 1ULL) * (n_dims >= 3 ? ne2 : 1ULL);
    t->nbytes = (uint64_t)rb * rows;
}

// Multi-threaded 2D matrix quantization worker
typedef struct {
    const uint8_t *raw;
    const char    *st_dtype;
    int            qtype;
    int            n_in;
    int            n_out;
    size_t         dst_row_bytes;
    uint8_t       *dst;
    atomic_int     failed;
} km_q2d_ctx;

static void km_q2d_worker(void *arg, int r0, int r1) {
    km_fp_state fps = km_ftz_clear();
    km_q2d_ctx *c = (km_q2d_ctx *)arg;
    if (r0 >= r1) { km_ftz_restore(fps); return; }
    float *row_f32 = (float *)malloc((size_t)c->n_in * sizeof(float));
    if (!row_f32) {
        atomic_store_explicit(&c->failed, 1, memory_order_relaxed);
        km_ftz_restore(fps);
        return;
    }
    size_t elem_b = !strcmp(c->st_dtype, "F32") ? 4u : 2u;
    for (int r = r0; r < r1; r++) {
        if (atomic_load_explicit(&c->failed, memory_order_relaxed)) break;
        const uint8_t *srow = c->raw + (size_t)r * (size_t)c->n_in * elem_b;
        km_read_elem_as_f32(srow, c->st_dtype, (size_t)c->n_in, row_f32);
        if (!km_encode_f32_row(c->qtype, row_f32, c->dst + (size_t)r * c->dst_row_bytes, c->n_in)) {
            atomic_store_explicit(&c->failed, 1, memory_order_relaxed);
            break;
        }
    }
    free(row_f32);
    km_ftz_restore(fps);
}

// Multi-threaded cold expert bundle quantization (+ optional lossless rANS & Hessian GPTQ) worker
typedef struct {
    const km_st_shard          *sh;
    const char                 *layer_prefix;
    const uint16_t             *perm_layer;
    const uint8_t              *tail_p0_layer; // [n_expert] indexed by orig_e: 1 = 1-plane Single-E8 tail
    const km_dual_e8_gptq_plan *gptq_in;       // optional rotated-Hessian GPTQ plan for w1/w3
    const km_dual_e8_gptq_plan *gptq_ff;       // optional rotated-Hessian GPTQ plan for w2
    int                         hot_count;
    int                         batch_start;
    int                         exp_in;
    int                         n_ff_exp;
    int                         cold_qtype;
    bool                        use_rans;
    uint64_t                    w1_bytes;
    uint64_t                    w3_bytes;
    uint64_t                    w2_bytes;
    uint64_t                    stride;
    uint8_t                    *dst_bundle;
    size_t                     *comp_sizes_4k; // [batch_count] exact 4096-aligned bytes when use_rans
    atomic_int                  failed;
} km_cold_exp_ctx;

static bool km_encode_one_expert_mat_ex(const km_st_shard *sh, const char *prefix,
                                        int orig_e, const char *wname,
                                        int n_out, int n_in, int qtype,
                                        const km_dual_e8_gptq_plan *gp,
                                        bool single_stage_e8,
                                        uint8_t *dst) {
    char kp[256], ks[256], kw[256];
    snprintf(kp, sizeof(kp), "%s.experts.%d.%s.weight_packed", prefix, orig_e, wname);
    snprintf(ks, sizeof(ks), "%s.experts.%d.%s.weight_scale",  prefix, orig_e, wname);
    const km_st_entry *ep = km_st_find(sh, kp);
    const km_st_entry *es = km_st_find(sh, ks);
    size_t row_b = km_exp_row_bytes(qtype, n_in);

    if (ep && es) {
        const uint8_t *wp = km_st_ptr(sh, ep);
        const uint8_t *ws = km_st_ptr(sh, es);
        if (!wp || !ws) return false;
        if (qtype == T_MXFP4) {
            for (int r = 0; r < n_out; r++) {
                km_ct_mxfp4_row_to_runner(wp + (size_t)r * (size_t)(n_in / 2),
                                          ws + (size_t)r * (size_t)(n_in / 32),
                                          dst + (size_t)r * row_b, n_in);
            }
            return true;
        }
        float *rf = (float *)malloc((size_t)n_in * sizeof(float));
        if (!rf) return false;
        for (int r = 0; r < n_out; r++) {
            km_ct_mxfp4_row_to_f32(wp + (size_t)r * (size_t)(n_in / 2),
                                   ws + (size_t)r * (size_t)(n_in / 32),
                                   rf, n_in);
            bool rok = (qtype == KIMI_EXP_DUAL_E8 && (gp || single_stage_e8))
                     ? km_dual_e8_encode_row_gptq(rf, gp, single_stage_e8, dst + (size_t)r * row_b, n_in)
                     : km_encode_f32_row(qtype, rf, dst + (size_t)r * row_b, n_in);
            if (!rok) {
                free(rf);
                return false;
            }
        }
        free(rf);
        return true;
    }

    // Unpacked BF16/F32 expert weight (unit-test & custom fine-tuned checkpoints)
    snprintf(kw, sizeof(kw), "%s.experts.%d.%s.weight", prefix, orig_e, wname);
    const km_st_entry *ew = km_st_find(sh, kw);
    if (!ew) return false;
    const uint8_t *raw = km_st_ptr(sh, ew);
    if (!raw) return false;
    size_t elem_b = !strcmp(ew->dtype, "F32") ? 4u : 2u;
    float *rf = (float *)malloc((size_t)n_in * sizeof(float));
    if (!rf) return false;
    for (int r = 0; r < n_out; r++) {
        km_read_elem_as_f32(raw + (size_t)r * (size_t)n_in * elem_b, ew->dtype, (size_t)n_in, rf);
        bool rok = (qtype == KIMI_EXP_DUAL_E8 && (gp || single_stage_e8))
                 ? km_dual_e8_encode_row_gptq(rf, gp, single_stage_e8, dst + (size_t)r * row_b, n_in)
                 : km_encode_f32_row(qtype, rf, dst + (size_t)r * row_b, n_in);
        if (!rok) {
            free(rf);
            return false;
        }
    }
    free(rf);
    return true;
}

static bool km_encode_one_expert_mat(const km_st_shard *sh, const char *prefix,
                                     int orig_e, const char *wname,
                                     int n_out, int n_in, int qtype, uint8_t *dst) {
    return km_encode_one_expert_mat_ex(sh, prefix, orig_e, wname, n_out, n_in, qtype, NULL, false, dst);
}

static void km_cold_exp_worker(void *arg, int e0, int e1) {
    km_fp_state fps = km_ftz_clear();
    km_cold_exp_ctx *c = (km_cold_exp_ctx *)arg;
    size_t raw_tot = (size_t)(c->w1_bytes + c->w3_bytes + c->w2_bytes);
    uint8_t *raw_tmp = (c->use_rans && e0 < e1) ? (uint8_t *)malloc(raw_tot) : NULL;
    if (c->use_rans && e0 < e1 && !raw_tmp) {
        atomic_store_explicit(&c->failed, 1, memory_order_relaxed);
        km_ftz_restore(fps);
        return;
    }
    for (int bi = e0; bi < e1; bi++) {
        if (atomic_load_explicit(&c->failed, memory_order_relaxed)) break;
        int ci = c->batch_start + bi;
        int orig_e = (int)c->perm_layer[c->hot_count + ci];
        bool is_tail = (c->tail_p0_layer && c->use_rans &&
                        c->cold_qtype == KIMI_EXP_DUAL_E8 && c->tail_p0_layer[orig_e] != 0u);
        uint8_t *slot_dst = c->dst_bundle + (uint64_t)bi * c->stride;
        uint8_t *enc_dst  = c->use_rans ? raw_tmp : slot_dst;
        if (!c->use_rans) memset(slot_dst, 0, (size_t)c->stride);
        if (!km_encode_one_expert_mat_ex(c->sh, c->layer_prefix, orig_e, "w1",
                                         c->n_ff_exp, c->exp_in, c->cold_qtype,
                                         c->gptq_in, is_tail, enc_dst) ||
            !km_encode_one_expert_mat_ex(c->sh, c->layer_prefix, orig_e, "w3",
                                         c->n_ff_exp, c->exp_in, c->cold_qtype,
                                         c->gptq_in, is_tail, enc_dst + c->w1_bytes) ||
            !km_encode_one_expert_mat_ex(c->sh, c->layer_prefix, orig_e, "w2",
                                         c->exp_in, c->n_ff_exp, c->cold_qtype,
                                         c->gptq_ff, is_tail, enc_dst + c->w1_bytes + c->w3_bytes)) {
            atomic_store_explicit(&c->failed, 1, memory_order_relaxed);
            break;
        }
        if (c->use_rans) {
            size_t c4k = (c->cold_qtype == KIMI_EXP_DUAL_E8)
                       ? km_rans_encode_capsule_dual_e8(raw_tmp, raw_tot, c->exp_in, c->n_ff_exp,
                                                        is_tail, slot_dst, (size_t)c->stride)
                       : km_rans_encode_capsule_ex(raw_tmp, raw_tot, c->cold_qtype,
                                                   false, slot_dst, (size_t)c->stride);
            if (c4k == 0 || (c4k % 4096u) != 0 || c4k > (size_t)c->stride) {
                atomic_store_explicit(&c->failed, 1, memory_order_relaxed);
                break;
            }
            c->comp_sizes_4k[bi] = c4k;
        }
    }
    free(raw_tmp);
    km_ftz_restore(fps);
}

typedef struct {
    uint8_t *tail_p0; // [n_layers * n_expert]
    float   *hess_in; // [n_layers * exp_in]
    float   *hess_ff; // [n_layers * n_ff_exp]
} km_clique_prof;

static void km_clique_prof_free(km_clique_prof *cp) {
    if (!cp) return;
    free(cp->tail_p0);
    free(cp->hess_in);
    free(cp->hess_ff);
    memset(cp, 0, sizeof(*cp));
}

// Build layer-l Dual-E8 GPTQ plans from KMC1 profile Hessians (or routed_expert_norm.weight^2 fallback)
static bool km_prepare_layer_e8_gptq(const km_st_shard *sh, const char *layer_prefix,
                                     int layer_out, int exp_in, int n_ff_exp, int cold_qtype,
                                     const km_clique_prof *cp,
                                     km_dual_e8_gptq_plan *gp_in,
                                     km_dual_e8_gptq_plan *gp_ff) {
    memset(gp_in, 0, sizeof(*gp_in));
    memset(gp_ff, 0, sizeof(*gp_ff));
    if (cold_qtype != KIMI_EXP_DUAL_E8) return true;

    if (cp && cp->hess_in) {
        if (!km_dual_e8_gptq_plan_init(gp_in, exp_in, cp->hess_in + (size_t)layer_out * (size_t)exp_in))
            return false;
    } else if (sh && layer_prefix) {
        char nk[256];
        snprintf(nk, sizeof(nk), "%s.routed_expert_norm.weight", layer_prefix);
        const km_st_entry *en = km_st_find(sh, nk);
        const uint8_t *raw = km_st_ptr(sh, en);
        if (en && raw && en->n_dims == 1 && en->shape[0] == (int64_t)exp_in) {
            float *nw = (float *)malloc((size_t)exp_in * sizeof(float));
            if (!nw) return false;
            km_read_elem_as_f32(raw, en->dtype, (size_t)exp_in, nw);
            for (int j = 0; j < exp_in; j++) nw[j] = nw[j] * nw[j] + 1e-6f;
            bool iok = km_dual_e8_gptq_plan_init(gp_in, exp_in, nw);
            free(nw);
            if (!iok) return false;
        }
    }
    if (cp && cp->hess_ff) {
        if (!km_dual_e8_gptq_plan_init(gp_ff, n_ff_exp, cp->hess_ff + (size_t)layer_out * (size_t)n_ff_exp)) {
            km_dual_e8_gptq_plan_free(gp_in);
            return false;
        }
    }
    return true;
}

// Deterministic 1D Nearest-Neighbor + 2-Opt TSP Co-Activation Seriation over normalized router rows
static bool km_seriate_router_clique_tsp(const float *gate_f32, const float *bias_f32,
                                         int n_expert, int n_embd, int hot_cnt,
                                         uint16_t *perm_out) {
    float *u_rows = (float *)calloc((size_t)n_expert * (size_t)n_embd, sizeof(float));
    bool  *used   = (bool *)calloc((size_t)n_expert, sizeof(bool));
    if (!u_rows || !used) {
        free(u_rows); free(used);
        return false;
    }
    for (int e = 0; e < n_expert; e++) {
        const float *gr = gate_f32 + (size_t)e * (size_t)n_embd;
        float *ur = u_rows + (size_t)e * (size_t)n_embd;
        double ss = 0.0;
        for (int d = 0; d < n_embd; d++) ss += (double)gr[d] * (double)gr[d];
        float inv = ss > 1e-20 ? (float)(1.0 / sqrt(ss)) : 0.0f;
        for (int d = 0; d < n_embd; d++) ur[d] = gr[d] * inv;
    }

    // Place top-hot_cnt experts by router bias (or L2 norm) first so VRAM hot slots hold top priors
    for (int s = 0; s < hot_cnt && s < n_expert; s++) {
        int best_e = -1;
        float best_b = -1e30f;
        for (int e = 0; e < n_expert; e++) {
            if (used[e]) continue;
            float sc = bias_f32 ? bias_f32[e] : 0.0f;
            if (sc > best_b) { best_b = sc; best_e = e; }
        }
        if (best_e < 0) break;
        used[best_e] = true;
        perm_out[s] = (uint16_t)best_e;
    }

    // Seed cold LBA chain with highest remaining router bias (lowest-ID tie-break)
    int c0 = hot_cnt;
    if (c0 < n_expert) {
        int seed_e = -1;
        float best_b = -1e30f;
        for (int e = 0; e < n_expert; e++) {
            if (used[e]) continue;
            float sc = bias_f32 ? bias_f32[e] : 0.0f;
            if (sc > best_b) { best_b = sc; seed_e = e; }
        }
        if (seed_e < 0) {
            for (int e = 0; e < n_expert; e++) if (!used[e]) { seed_e = e; break; }
        }
        used[seed_e] = true;
        perm_out[c0] = (uint16_t)seed_e;

        // Greedy Nearest-Neighbor cosine chain: places co-activated experts in adjacent LBA capsules!
        for (int s = c0 + 1; s < n_expert; s++) {
            const float *uprev = u_rows + (size_t)perm_out[s - 1] * (size_t)n_embd;
            int best_e = -1;
            float best_sim = -1e30f;
            for (int e = 0; e < n_expert; e++) {
                if (used[e]) continue;
                const float *ue = u_rows + (size_t)e * (size_t)n_embd;
                float dot = 0.0f;
                for (int d = 0; d < n_embd; d++) dot += uprev[d] * ue[d];
                if (dot > best_sim) { best_sim = dot; best_e = e; }
            }
            used[best_e] = true;
            perm_out[s] = (uint16_t)best_e;
        }

        // Local window-16 2-Opt refinement over cold chain [c0 .. n_expert - 1]
        for (int pass = 0; pass < 2; pass++) {
            for (int i = c0; i + 3 < n_expert; i++) {
                int j_lim = i + 16 < n_expert - 1 ? i + 16 : (n_expert - 2);
                const float *ui = u_rows + (size_t)perm_out[i] * (size_t)n_embd;
                const float *ui1 = u_rows + (size_t)perm_out[i + 1] * (size_t)n_embd;
                float cur_i = 0.0f;
                for (int d = 0; d < n_embd; d++) cur_i += ui[d] * ui1[d];
                for (int j = i + 2; j <= j_lim; j++) {
                    const float *uj  = u_rows + (size_t)perm_out[j] * (size_t)n_embd;
                    const float *uj1 = u_rows + (size_t)perm_out[j + 1] * (size_t)n_embd;
                    float cur_j = 0.0f, alt_a = 0.0f, alt_b = 0.0f;
                    for (int d = 0; d < n_embd; d++) {
                        cur_j += uj[d]  * uj1[d];
                        alt_a += ui[d]  * uj[d];
                        alt_b += ui1[d] * uj1[d];
                    }
                    if (alt_a + alt_b > cur_i + cur_j + 1e-5f) {
                        int lo = i + 1, hi = j;
                        while (lo < hi) {
                            uint16_t tmp = perm_out[lo];
                            perm_out[lo] = perm_out[hi];
                            perm_out[hi] = tmp;
                            lo++; hi--;
                        }
                        ui1 = u_rows + (size_t)perm_out[i + 1] * (size_t)n_embd;
                        cur_i = alt_a;
                    }
                }
            }
        }
    }
    free(u_rows);
    free(used);
    return true;
}

bool kimi_derive_is_checkpoint(const char *path) {
    if (!path || !*path) return false;
    char cfg_path[1024];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", path);
    size_t len = 0;
    char *txt = plat_read_file(cfg_path, 4ULL * 1024ULL * 1024ULL, &len);
    if (!txt) return false;
    jv *root = json_parse(txt, len);
    free(txt);
    if (!root || root->type != J_OBJ) { jv_free(root); return false; }

    const char *mt = jv_str(jv_get(root, "model_type"), "");
    bool match = !strcmp(mt, "kimi_k31") || !strcmp(mt, "kimi_k3");
    if (!match) {
        jv *archs = jv_get(root, "architectures");
        for (int i = 0; archs && archs->type == J_ARR && i < archs->n; i++) {
            const char *a = jv_str(archs->items[i], "");
            if (!strcmp(a, "KimiK31ForConditionalGeneration") ||
                !strcmp(a, "KimiK3ForConditionalGeneration")) {
                match = true;
                break;
            }
        }
    }
    jv_free(root);
    return match;
}

typedef struct {
    int   orig_e;
    float score;
} km_exp_rank;

static int km_cmp_exp_rank(const void *a, const void *b) {
    const km_exp_rank *ra = (const km_exp_rank *)a;
    const km_exp_rank *rb = (const km_exp_rank *)b;
    if (ra->score > rb->score) return -1;
    if (ra->score < rb->score) return  1;
    return ra->orig_e - rb->orig_e;
}

// Resolve which safetensors shard holds `tensor_key` via model.safetensors.index.json
static const char *km_index_shard_for(jv *weight_map, const char *tensor_key) {
    if (!weight_map || weight_map->type != J_OBJ) return "model.safetensors";
    const char *s = jv_str(jv_get(weight_map, tensor_key), NULL);
    return s ? s : "model.safetensors";
}

static bool km_ensure_shard(km_st_shard *cur, const char *src_dir, const char *want_rel,
                            const char *stream_repo, const char *scratch_dir) {
    char full_want[1024];
    snprintf(full_want, sizeof(full_want), "%s/%s", src_dir, want_rel);
    if (cur->map_base && (!strcmp(cur->path, full_want) ||
                          (cur->temp_downloaded && strstr(cur->path, want_rel))))
        return true;
    km_st_close(cur);
    return km_st_open(cur, src_dir, want_rel, stream_repo, scratch_dir);
}

static bool km_is_spine_safe_quant(int q) {
    return q == T_F32 || q == T_F16 || q == T_BF16 || q == T_Q8_0 || q == T_Q6_K;
}

static bool km_path_is_mmproj_target(const char *path) {
    if (!path || !*path) return false;
    const char *base = path;
    for (const char *p = path; *p; p++) {
        if (*p == '/' || *p == '\\') base = p + 1;
    }
    for (const char *p = base; *p; p++) {
        if ((p[0] == 'm' || p[0] == 'M') &&
            (p[1] == 'm' || p[1] == 'M') &&
            (p[2] == 'p' || p[2] == 'P') &&
            (p[3] == 'r' || p[3] == 'R') &&
            (p[4] == 'o' || p[4] == 'O') &&
            (p[5] == 'j' || p[5] == 'J'))
            return true;
    }
    return false;
}

typedef struct {
    char     name[128];
    char     st_key[192];
    int      type;
    int      n_dims;
    uint64_t ne[4];
    int      st_ndims;
    uint64_t st_shape[4];
    bool     allow_flat_pos;
    uint64_t nbytes;
    uint64_t offset;
} km_mm_tensor;

static bool km_validate_mm_st_entry(const km_mm_tensor *t, const km_st_shard *sh,
                                    const km_st_entry *se) {
    if (!t || !sh || !se) return false;
    uint64_t elem_b = 0;
    if (!strcmp(se->dtype, "BF16") || !strcmp(se->dtype, "F16")) elem_b = 2;
    else if (!strcmp(se->dtype, "F32")) elem_b = 4;
    else {
        fprintf(stderr, "error: derive(kimi-mmproj): unsupported safetensors dtype '%s' on '%s' (expected BF16, F16, or F32)\n",
                se->dtype, se->name ? se->name : t->st_key);
        return false;
    }
    bool shape_ok = false;
    if (se->n_dims == t->st_ndims) {
        shape_ok = true;
        for (int d = 0; d < t->st_ndims; d++) {
            if (se->shape[d] <= 0 || (uint64_t)se->shape[d] != t->st_shape[d]) {
                shape_ok = false;
                break;
            }
        }
    } else if (t->allow_flat_pos && se->n_dims == 2 &&
               (uint64_t)se->shape[0] == t->ne[1] &&
               (uint64_t)se->shape[1] == t->ne[0]) {
        shape_ok = true;
    }
    if (!shape_ok) {
        fprintf(stderr, "error: derive(kimi-mmproj): shape mismatch on '%s' (got %dD [%lld,%lld,%lld,%lld], expected %dD [%llu,%llu,%llu,%llu])\n",
                se->name ? se->name : t->st_key, se->n_dims,
                (long long)se->shape[0], (long long)se->shape[1],
                (long long)se->shape[2], (long long)se->shape[3],
                t->st_ndims,
                (unsigned long long)t->st_shape[0], (unsigned long long)t->st_shape[1],
                (unsigned long long)t->st_shape[2], (unsigned long long)t->st_shape[3]);
        return false;
    }
    uint64_t n_el = 1;
    for (int d = 0; d < se->n_dims; d++) {
        if (!checked_u64_mul(n_el, (uint64_t)se->shape[d], &n_el)) return false;
    }
    uint64_t exp_bytes = 0, end_off = 0, abs_end = 0;
    if (!checked_u64_mul(n_el, elem_b, &exp_bytes) || exp_bytes != se->data_len ||
        !checked_u64_add(se->data_off, se->data_len, &end_off) ||
        !checked_u64_add(sh->body_off, end_off, &abs_end) ||
        abs_end > (uint64_t)sh->map_len) {
        fprintf(stderr, "error: derive(kimi-mmproj): byte-length mismatch or truncated payload on '%s'\n",
                se->name ? se->name : t->st_key);
        return false;
    }
    return true;
}

static const km_st_entry *km_find_vis_entry(km_st_shard *cur, const char *src_dir,
                                            jv *weight_map, const char *key,
                                            const char *stream_repo, const char *scratch_dir) {
    char alt[224];
    snprintf(alt, sizeof(alt), "model.%s", key);
    const char *cand_keys[2] = { key, alt };
    for (int a = 0; a < 2; a++) {
        const char *k = cand_keys[a];
        const char *sh_rel = "model.safetensors";
        if (weight_map && weight_map->type == J_OBJ) {
            const char *s = jv_str(jv_get(weight_map, k), NULL);
            if (!s) continue;
            sh_rel = s;
        }
        if (!km_ensure_shard(cur, src_dir, sh_rel, stream_repo, scratch_dir))
            continue;
        const km_st_entry *se = km_st_find(cur, k);
        if (se) return se;
    }
    return NULL;
}

// Standalone MoonViT-V2 + PatchMergerMLPV2 -> GGUF mmproj converter (`clip.vision.projector_type = "kimi-k3"`).
// Invoked automatically when `runner derive -m <Kimi-K3.1-Pro-dir> -o <*mmproj*.gguf>` targets an mmproj filename.
static int km_derive_mmproj(const kimi_derive_opts *opts) {
    f16_init();
    int lin_q = (opts->dense_quant_given || opts->dense_quant != 0)
              ? opts->dense_quant : T_BF16;
    if (lin_q != T_BF16 && lin_q != T_F16 && lin_q != T_F32 &&
        lin_q != T_Q8_0 && lin_q != T_Q6_K && lin_q != T_Q4_K) {
        fprintf(stderr, "error: derive(kimi-mmproj): --quant supports bf16, f16, f32, q8_0, q6_k, or q4_k\n");
        return 1;
    }
    int emb_q = (lin_q == T_F32 || lin_q == T_F16) ? lin_q : T_BF16;

    const char *stream_repo = (opts->stream_repo && *opts->stream_repo)
                            ? opts->stream_repo : getenv("RUNNER_KIMI_STREAM_REPO");
    const char *scratch_dir = (opts->scratch_dir && *opts->scratch_dir)
                            ? opts->scratch_dir : getenv("RUNNER_KIMI_SCRATCH_DIR");

    char cfg_path[1024];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", opts->src_path);
    size_t cfg_len = 0;
    char *cfg_txt = plat_read_file(cfg_path, 4ULL * 1024ULL * 1024ULL, &cfg_len);
    if (!cfg_txt) {
        fprintf(stderr, "error: derive(kimi-mmproj): cannot read %s\n", cfg_path);
        return 1;
    }
    jv *cfg_root = json_parse(cfg_txt, cfg_len);
    free(cfg_txt);
    if (!cfg_root || cfg_root->type != J_OBJ) {
        jv_free(cfg_root);
        fprintf(stderr, "error: derive(kimi-mmproj): malformed %s\n", cfg_path);
        return 1;
    }
    jv *vc = jv_get(cfg_root, "vision_config");
    jv *tc = jv_get(cfg_root, "text_config");
    if (!vc || vc->type != J_OBJ) {
        jv_free(cfg_root);
        fprintf(stderr, "error: derive(kimi-mmproj): %s lacks a vision_config object\n", cfg_path);
        return 1;
    }

    int vt_layers = (int)jv_num(jv_get(vc, "vt_num_hidden_layers"), 27);
    int vt_embd   = (int)jv_num(jv_get(vc, "vt_hidden_size"),
                                jv_num(jv_get(vc, "mm_hidden_size"), 1024));
    int vt_qkv    = (int)jv_num(jv_get(vc, "qkv_hidden_size"), vt_embd);
    int vt_heads  = (int)jv_num(jv_get(vc, "vt_num_attention_heads"), 12);
    int vt_ff     = (int)jv_num(jv_get(vc, "vt_intermediate_size"), 4096);
    int proj_dim  = (int)jv_num(jv_get(vc, "text_hidden_size"),
                                tc ? jv_num(jv_get(tc, "hidden_size"), 7168) : 7168);
    int patch_sz  = (int)jv_num(jv_get(vc, "patch_size"), 14);
    int pos_h     = (int)jv_num(jv_get(vc, "init_pos_emb_height"), 64);
    int pos_w     = (int)jv_num(jv_get(vc, "init_pos_emb_width"), pos_h);
    float proj_eps = (float)jv_num(jv_get(vc, "projector_ln_eps"), 1e-5);
    int merge_sz  = 2;
    bool merge_bad = false;
    jv *mks = jv_get(vc, "merge_kernel_size");
    if (mks && mks->type == J_ARR) {
        if (mks->n == 1) {
            merge_sz = (int)jv_num(mks->items[0], -1);
        } else if (mks->n == 2) {
            int m0 = (int)jv_num(mks->items[0], -1);
            int m1 = (int)jv_num(mks->items[1], -1);
            if (m0 <= 0 || m0 != m1) merge_bad = true;
            merge_sz = m0;
        } else {
            merge_bad = true;
        }
    } else if (mks && mks->type == J_NUM) {
        merge_sz = (int)jv_num(mks, -1);
    } else if (mks && mks->type != J_NULL) {
        merge_bad = true;
    }
    jv_free(cfg_root);

    int vt_hd = (vt_heads > 0) ? (vt_qkv / vt_heads) : 0;
    if (merge_bad || vt_layers <= 0 || vt_layers > 64 || vt_embd <= 0 || vt_qkv <= 0 ||
        vt_heads <= 0 || (vt_qkv % vt_heads) != 0 || (vt_hd % 4) != 0 ||
        vt_ff <= 0 || proj_dim <= 0 ||
        patch_sz <= 0 || patch_sz > 64 || pos_h <= 0 || pos_h > 1024 || pos_h != pos_w ||
        merge_sz <= 0 || merge_sz > 16 || vt_embd > (INT_MAX / (merge_sz * merge_sz))) {
        fprintf(stderr, "error: derive(kimi-mmproj): invalid vision_config geometry\n");
        return 1;
    }

    float img_mean[3] = { 0.5f, 0.5f, 0.5f };
    float img_std[3]  = { 0.5f, 0.5f, 0.5f };
    {
        char pp_path[1024];
        snprintf(pp_path, sizeof(pp_path), "%s/preprocessor_config.json", opts->src_path);
        size_t pplen = 0;
        char *pptxt = plat_read_file(pp_path, 1ULL << 20, &pplen);
        if (pptxt) {
            jv *ppr = json_parse(pptxt, pplen);
            free(pptxt);
            jv *mpc = ppr ? jv_get(ppr, "media_proc_cfg") : NULL;
            if (!mpc || mpc->type != J_OBJ) mpc = ppr;
            jv *jm = mpc ? jv_get(mpc, "image_mean") : NULL;
            jv *js = mpc ? jv_get(mpc, "image_std")  : NULL;
            if (jm && jm->type == J_ARR && jm->n >= 3)
                for (int c = 0; c < 3; c++) img_mean[c] = (float)jv_num(jm->items[c], 0.5);
            if (js && js->type == J_ARR && js->n >= 3)
                for (int c = 0; c < 3; c++) img_std[c]  = (float)jv_num(js->items[c], 0.5);
            jv_free(ppr);
        }
    }

    char idx_path[1024];
    snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", opts->src_path);
    jv *idx_root = NULL;
    jv *wmap = NULL;
    if (plat_file_readable(idx_path)) {
        size_t idx_len = 0;
        char *idx_txt = plat_read_file(idx_path, 256ULL * 1024ULL * 1024ULL, &idx_len);
        idx_root = idx_txt ? json_parse(idx_txt, idx_len) : NULL;
        free(idx_txt);
        wmap = idx_root ? jv_get(idx_root, "weight_map") : NULL;
        if (!wmap || wmap->type != J_OBJ) {
            jv_free(idx_root);
            fprintf(stderr, "error: derive(kimi-mmproj): failed to read or parse %s\n", idx_path);
            return 1;
        }
    }

    int max_t = vt_layers * 6 + 8;
    km_mm_tensor *ts = (km_mm_tensor *)calloc((size_t)max_t, sizeof(km_mm_tensor));
    if (!ts) { jv_free(idx_root); return 1; }
    int nt = 0;

    #define ADD_MM_T(gname, skey, qt, nd, d0, d1, d2, d3, snd, s0, s1, s2, s3, flatp) do { \
        km_mm_tensor *_t = &ts[nt++]; \
        snprintf(_t->name, sizeof(_t->name), "%s", (gname)); \
        snprintf(_t->st_key, sizeof(_t->st_key), "%s", (skey)); \
        _t->type = (qt); _t->n_dims = (nd); \
        _t->ne[0] = (uint64_t)(d0); _t->ne[1] = (uint64_t)(d1); \
        _t->ne[2] = (uint64_t)(d2); _t->ne[3] = (uint64_t)(d3); \
        _t->st_ndims = (snd); \
        _t->st_shape[0] = (uint64_t)(s0); _t->st_shape[1] = (uint64_t)(s1); \
        _t->st_shape[2] = (uint64_t)(s2); _t->st_shape[3] = (uint64_t)(s3); \
        _t->allow_flat_pos = (flatp); \
        uint64_t _rows = ((nd) >= 2 ? _t->ne[1] : 1ULL) * \
                         ((nd) >= 3 ? _t->ne[2] : 1ULL) * \
                         ((nd) >= 4 ? _t->ne[3] : 1ULL); \
        _t->nbytes = (uint64_t)ggml_row_size(_t->type, (int64_t)_t->ne[0]) * _rows; \
    } while (0)

    int q_d   = km_resolve_row_qtype(lin_q, vt_embd);
    int q_qkv = km_resolve_row_qtype(lin_q, vt_qkv);
    int q_ff  = km_resolve_row_qtype(lin_q, vt_ff);
    int mdim  = vt_embd * merge_sz * merge_sz;
    int q_mm0 = km_resolve_row_qtype(lin_q, mdim);

    ADD_MM_T("v.patch_embd.weight", "vision_tower.patch_embed.proj.weight",
             emb_q, 4, patch_sz, patch_sz, 3, vt_embd,
             4, vt_embd, 3, patch_sz, patch_sz, false);
    ADD_MM_T("v.position_embd.weight", "vision_tower.patch_embed.pos_emb.weight",
             emb_q, 2, vt_embd, pos_h * pos_w, 1, 1,
             3, pos_h, pos_w, vt_embd, 1, true);

    for (int b = 0; b < vt_layers; b++) {
        char gn[128], sk[192];
        snprintf(gn, sizeof(gn), "v.blk.%d.ln1.weight", b);
        snprintf(sk, sizeof(sk), "vision_tower.encoder.blocks.%d.norm0.weight", b);
        ADD_MM_T(gn, sk, T_F32, 1, vt_embd, 1, 1, 1, 1, vt_embd, 1, 1, 1, false);

        snprintf(gn, sizeof(gn), "v.blk.%d.attn_qkv.weight", b);
        snprintf(sk, sizeof(sk), "vision_tower.encoder.blocks.%d.wqkv.weight", b);
        ADD_MM_T(gn, sk, q_d, 2, vt_embd, 3 * vt_qkv, 1, 1, 2, 3 * vt_qkv, vt_embd, 1, 1, false);

        snprintf(gn, sizeof(gn), "v.blk.%d.attn_out.weight", b);
        snprintf(sk, sizeof(sk), "vision_tower.encoder.blocks.%d.wo.weight", b);
        ADD_MM_T(gn, sk, q_qkv, 2, vt_qkv, vt_embd, 1, 1, 2, vt_embd, vt_qkv, 1, 1, false);

        snprintf(gn, sizeof(gn), "v.blk.%d.ln2.weight", b);
        snprintf(sk, sizeof(sk), "vision_tower.encoder.blocks.%d.norm1.weight", b);
        ADD_MM_T(gn, sk, T_F32, 1, vt_embd, 1, 1, 1, 1, vt_embd, 1, 1, 1, false);

        snprintf(gn, sizeof(gn), "v.blk.%d.ffn_up.weight", b);
        snprintf(sk, sizeof(sk), "vision_tower.encoder.blocks.%d.mlp.fc0.weight", b);
        ADD_MM_T(gn, sk, q_d, 2, vt_embd, vt_ff, 1, 1, 2, vt_ff, vt_embd, 1, 1, false);

        snprintf(gn, sizeof(gn), "v.blk.%d.ffn_down.weight", b);
        snprintf(sk, sizeof(sk), "vision_tower.encoder.blocks.%d.mlp.fc1.weight", b);
        ADD_MM_T(gn, sk, q_ff, 2, vt_ff, vt_embd, 1, 1, 2, vt_embd, vt_ff, 1, 1, false);
    }

    ADD_MM_T("v.post_ln.weight", "vision_tower.encoder.final_layernorm.weight",
             T_F32, 1, vt_embd, 1, 1, 1, 1, vt_embd, 1, 1, 1, false);
    ADD_MM_T("mm.0.weight", "mm_projector.proj.0.weight",
             q_mm0, 2, mdim, mdim, 1, 1, 2, mdim, mdim, 1, 1, false);
    ADD_MM_T("mm.2.weight", "mm_projector.proj.2.weight",
             q_mm0, 2, mdim, proj_dim, 1, 1, 2, proj_dim, mdim, 1, 1, false);
    ADD_MM_T("mm.post_norm.weight", "mm_projector.post_norm.weight",
             T_F32, 1, proj_dim, 1, 1, 1, 1, proj_dim, 1, 1, 1, false);
    #undef ADD_MM_T

    km_gw gw = {0};
    km_gw_u32(&gw, 0x46554747u);
    km_gw_u32(&gw, 3u);
    km_gw_u64(&gw, (uint64_t)nt);
    size_t n_kv_pos = gw.pos;
    km_gw_u64(&gw, 0ULL);

    bool custom_kimi_lic = !(opts->license && *opts->license) ||
                           !strcmp(opts->license, "kimi-k3.1-pro") ||
                           !strcmp(opts->license, "other");
    const char *lic  = custom_kimi_lic ? "other" : opts->license;
    const char *repo = (opts->base_model && *opts->base_model)
                     ? opts->base_model
                     : "https://huggingface.co/moonshotai/Kimi-K3.1-Pro";
    uint32_t ftype = lin_q == T_BF16 ? 32u : lin_q == T_F16 ? 1u : lin_q == T_F32 ? 0u :
                     lin_q == T_Q8_0 ? 7u  : lin_q == T_Q6_K ? 18u : 15u;

    km_gw_kv_str (&gw, "general.architecture", "clip");
    km_gw_kv_str (&gw, "general.type", "mmproj");
    km_gw_kv_str (&gw, "general.name", "Kimi-K3.1-Pro-MoonViT-V2");
    km_gw_kv_str (&gw, "general.license", lic);
    if (custom_kimi_lic) {
        km_gw_kv_str(&gw, "general.license.name", "kimi-k3.1-pro");
        km_gw_kv_str(&gw, "general.license.link", "LICENSE.md");
    }
    km_gw_kv_u32 (&gw, "general.base_model.count", 1u);
    km_gw_kv_str (&gw, "general.base_model.0.name", "Kimi K3.1 Pro");
    km_gw_kv_str (&gw, "general.base_model.0.organization", "Moonshot AI");
    km_gw_kv_str (&gw, "general.base_model.0.repo_url", repo);
    km_gw_kv_u32 (&gw, "general.alignment", 32u);
    km_gw_kv_u32 (&gw, "general.file_type", ftype);

    km_gw_kv_bool(&gw, "clip.has_vision_encoder", true);
    km_gw_kv_str (&gw, "clip.vision.projector_type", "kimi-k3");
    km_gw_kv_u32 (&gw, "clip.vision.block_count", (uint32_t)vt_layers);
    km_gw_kv_u32 (&gw, "clip.vision.embedding_length", (uint32_t)vt_embd);
    km_gw_kv_u32 (&gw, "clip.vision.attention.qkv_length", (uint32_t)vt_qkv);
    km_gw_kv_u32 (&gw, "clip.vision.attention.head_count", (uint32_t)vt_heads);
    km_gw_kv_u32 (&gw, "clip.vision.feed_forward_length", (uint32_t)vt_ff);
    km_gw_kv_u32 (&gw, "clip.vision.projection_dim", (uint32_t)proj_dim);
    km_gw_kv_u32 (&gw, "clip.vision.patch_size", (uint32_t)patch_sz);
    km_gw_kv_u32 (&gw, "clip.vision.image_size", (uint32_t)(pos_h * patch_sz));
    km_gw_kv_u32 (&gw, "clip.vision.spatial_merge_size", (uint32_t)merge_sz);
    km_gw_kv_bool(&gw, "clip.vision.use_rms_norm", true);
    km_gw_kv_f32 (&gw, "clip.vision.attention.layer_norm_epsilon", FLT_EPSILON);
    km_gw_kv_f32 (&gw, "clip.vision.projector_layer_norm_epsilon", proj_eps);
    km_gw_kv_f32 (&gw, "clip.vision.rope_freq_base", 10000.0f);
    km_gw_kv_arr_f32(&gw, "clip.vision.image_mean", img_mean, 3ULL);
    km_gw_kv_arr_f32(&gw, "clip.vision.image_std",  img_std,  3ULL);
    if (!gw.failed && gw.buf) memcpy(gw.buf + n_kv_pos, &gw.n_kv, 8);

    uint64_t dir_bytes = 0;
    for (int i = 0; i < nt; i++) {
        dir_bytes += 8ULL + strlen(ts[i].name) + 4ULL + (uint64_t)ts[i].n_dims * 8ULL + 4ULL + 8ULL;
    }
    uint64_t data_start = (gw.pos + dir_bytes + 31ULL) & ~31ULL;
    uint64_t cur_off = 0ULL;
    for (int i = 0; i < nt; i++) {
        cur_off = (cur_off + 31ULL) & ~31ULL;
        ts[i].offset = cur_off;
        cur_off += ts[i].nbytes;
    }
    for (int i = 0; i < nt; i++) {
        km_gw_str(&gw, ts[i].name);
        km_gw_u32(&gw, (uint32_t)ts[i].n_dims);
        for (int d = 0; d < ts[i].n_dims; d++) km_gw_u64(&gw, ts[i].ne[d]);
        km_gw_u32(&gw, (uint32_t)ts[i].type);
        km_gw_u64(&gw, ts[i].offset);
    }
    while (!gw.failed && gw.pos < data_start) km_gw_u8(&gw, 0u);
    if (gw.failed || !gw.buf) {
        fprintf(stderr, "error: derive(kimi-mmproj): out of memory building GGUF header\n");
        free(gw.buf); free(ts); jv_free(idx_root);
        return 1;
    }

    size_t out_plen = strlen(opts->out_path);
    char *tmp_out = (char *)malloc(out_plen + 5u);
    if (!tmp_out) {
        free(gw.buf); free(ts); jv_free(idx_root);
        return 1;
    }
    memcpy(tmp_out, opts->out_path, out_plen);
    memcpy(tmp_out + out_plen, ".tmp", 5u);
    FILE *fp = plat_fopen(tmp_out, "wb");
    if (!fp) {
        fprintf(stderr, "error: derive(kimi-mmproj): cannot open %s for writing\n", tmp_out);
        free(tmp_out); free(gw.buf); free(ts); jv_free(idx_root);
        return 1;
    }
    bool ok = (fwrite(gw.buf, 1, gw.pos, fp) == gw.pos);
    free(gw.buf);

    int n_threads = opts->n_threads > 0 ? opts->n_threads : 8;
    tpool *pool = tpool_create(n_threads);
    km_st_shard cur_sh = {0};
#if !defined(_WIN32)
    cur_sh.fd = -1;
#endif
    uint8_t zero_pad[32] = {0};

    for (int i = 0; ok && i < nt; i++) {
        const km_mm_tensor *t = &ts[i];
        uint64_t want_pos = data_start + t->offset;
        long cur_p = ftell(fp);
        if (cur_p >= 0 && (uint64_t)cur_p < want_pos) {
            size_t pad = (size_t)(want_pos - (uint64_t)cur_p);
            if (pad > sizeof(zero_pad) || fwrite(zero_pad, 1, pad, fp) != pad) { ok = false; break; }
        }
        const km_st_entry *se = km_find_vis_entry(&cur_sh, opts->src_path, wmap,
                                                  t->st_key, stream_repo, scratch_dir);
        const uint8_t *raw = km_st_ptr(&cur_sh, se);
        if (!se || !raw) {
            fprintf(stderr, "error: derive(kimi-mmproj): missing safetensors key '%s'\n", t->st_key);
            ok = false;
            break;
        }
        if (!km_validate_mm_st_entry(t, &cur_sh, se)) {
            ok = false;
            break;
        }
        uint8_t *out_buf = (uint8_t *)malloc((size_t)(t->nbytes > 0 ? t->nbytes : 1));
        if (!out_buf) { ok = false; break; }

        if (t->n_dims == 1) {
            km_read_elem_as_f32(raw, se->dtype, (size_t)t->ne[0], (float *)out_buf);
        } else if (t->n_dims == 4) {
            int pdim = (int)(t->ne[0] * t->ne[1] * t->ne[2]);
            int n_out = (int)t->ne[3];
            km_q2d_ctx qc = {
                .raw = raw, .st_dtype = se->dtype, .qtype = t->type,
                .n_in = pdim, .n_out = n_out,
                .dst_row_bytes = (size_t)t->nbytes / (size_t)n_out,
                .dst = out_buf, .failed = 0
            };
            tpool_run(pool, km_q2d_worker, &qc, qc.n_out);
            if (atomic_load_explicit(&qc.failed, memory_order_relaxed)) ok = false;
        } else {
            km_q2d_ctx qc = {
                .raw = raw, .st_dtype = se->dtype, .qtype = t->type,
                .n_in = (int)t->ne[0], .n_out = (int)t->ne[1],
                .dst_row_bytes = ggml_row_size(t->type, (int64_t)t->ne[0]),
                .dst = out_buf, .failed = 0
            };
            tpool_run(pool, km_q2d_worker, &qc, qc.n_out);
            if (atomic_load_explicit(&qc.failed, memory_order_relaxed)) ok = false;
        }
        if (ok && fwrite(out_buf, 1, (size_t)t->nbytes, fp) != (size_t)t->nbytes)
            ok = false;
        free(out_buf);
    }

    km_st_close(&cur_sh);
    if (pool) tpool_destroy(pool);
    if (fclose(fp) != 0) ok = false;
    if (ok) {
        if (!plat_replace_file(tmp_out, opts->out_path)) ok = false;
    }
    if (!ok) {
        (void)plat_remove(tmp_out);
        free(tmp_out);
        free(ts); jv_free(idx_root);
        return 1;
    }
    free(tmp_out);
    fprintf(stderr, "derive(kimi-mmproj): wrote %d MoonViT-V2 + PatchMergerMLPV2 tensors (%s) -> %s\n",
            nt, ggml_type_name(lin_q), opts->out_path);
    free(ts);
    jv_free(idx_root);
    return 0;
}

int kimi_derive_ingest(const kimi_derive_opts *opts) {
    f16_init();
    if (!opts || !opts->src_path || !opts->out_path) {
        fprintf(stderr, "error: derive(kimi): need -m CHECKPOINT_DIR and -o OUT.gguf\n");
        return 1;
    }
    if (km_path_is_mmproj_target(opts->out_path)) {
        return km_derive_mmproj(opts);
    }

    int dense_q = (opts->dense_quant_given || opts->dense_quant != 0)
                ? opts->dense_quant
                : (opts->protect_spine ? T_Q6_K : T_Q4_K);
    int gate_q  = opts->gate_quant  ? opts->gate_quant  : T_Q8_0;
    int warm_q  = opts->warm_quant  ? opts->warm_quant  : T_IQ3_XXS;
    int embd_q  = opts->embd_quant  ? opts->embd_quant
                                    : (opts->protect_spine && dense_q == T_Q6_K ? T_Q8_0
                                      : (dense_q == T_Q4_K ? T_Q6_K : dense_q));

    if (opts->protect_spine &&
        (!km_is_spine_safe_quant(dense_q) || !km_is_spine_safe_quant(embd_q))) {
        fprintf(stderr, "error: derive(kimi): --protect-spine requires bulk spine (--quant) and "
                "embedding/head (--embd-quant) precision to stay >= q6_k (got %s / %s)\n",
                ggml_type_name(dense_q), ggml_type_name(embd_q));
        return 1;
    }

    if (dense_q != T_BF16 && dense_q != T_Q8_0 && dense_q != T_Q6_K &&
        dense_q != T_Q4_K && dense_q != T_Q3_K && dense_q != T_F32) {
        fprintf(stderr, "error: derive(kimi): bulk spine supports bf16, q8_0, q6_k, q4_k, or q3_k\n");
        return 1;
    }
    if (embd_q != T_BF16 && embd_q != T_Q8_0 && embd_q != T_Q6_K &&
        embd_q != T_Q4_K && embd_q != T_Q3_K && embd_q != T_IQ3_XXS &&
        embd_q != T_MXFP4 && embd_q != T_F32) {
        fprintf(stderr, "error: derive(kimi): --embd-quant supports bf16, q8_0, q6_k, q4_k, q3_k, iq3_xxs, or mxfp4\n");
        return 1;
    }
    if (gate_q != T_BF16 && gate_q != T_Q8_0 && gate_q != T_F32) {
        fprintf(stderr, "error: derive(kimi): KDA/DSA protected gates must stay >= 8-bit (bf16 or q8_0)\n");
        return 1;
    }
    if (warm_q != KIMI_EXP_DUAL_E8 && warm_q != T_MXFP4 && warm_q != T_IQ3_XXS &&
        warm_q != T_Q3_K && warm_q != T_Q4_K && warm_q != T_Q8_0 &&
        warm_q != T_BF16 && warm_q != T_F32) {
        fprintf(stderr, "error: derive(kimi): --warm-quant supports dual_e8[_rans], mxfp4[_rans], q3_k[_rans], iq3_xxs[_rans], q4_k[_rans], q8_0, or bf16\n");
        return 1;
    }
    bool use_cold_rans = opts->cold_rans;

    // Foundry streaming/drafter path overrides; removed once `runner derive` exposes
    // dedicated `--stream-repo`, `--scratch-dir`, and `--dspark-dir` CLI options.
    const char *stream_repo = (opts->stream_repo && *opts->stream_repo)
                            ? opts->stream_repo : getenv("RUNNER_KIMI_STREAM_REPO");
    const char *scratch_dir = (opts->scratch_dir && *opts->scratch_dir)
                            ? opts->scratch_dir : getenv("RUNNER_KIMI_SCRATCH_DIR");
    const char *dspark_dir  = !opts->no_dspark
                            ? ((opts->dspark_path && *opts->dspark_path)
                               ? opts->dspark_path : getenv("RUNNER_KIMI_DSPARK_DIR"))
                            : NULL;

    char cfg_path[1024];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", opts->src_path);
    size_t cfg_len = 0;
    char *cfg_txt = plat_read_file(cfg_path, 4ULL * 1024ULL * 1024ULL, &cfg_len);
    if (!cfg_txt) {
        fprintf(stderr, "error: derive(kimi): cannot read %s\n", cfg_path);
        return 1;
    }
    jv *cfg_root = json_parse(cfg_txt, cfg_len);
    free(cfg_txt);
    if (!cfg_root || cfg_root->type != J_OBJ) {
        jv_free(cfg_root);
        fprintf(stderr, "error: derive(kimi): malformed %s\n", cfg_path);
        return 1;
    }
    jv *tc = jv_get(cfg_root, "text_config");
    if (!tc || tc->type != J_OBJ) tc = cfg_root;

    int cfg_layers        = (int)jv_num(jv_get(tc, "num_hidden_layers"), 93);
    int n_embd            = (int)jv_num(jv_get(tc, "hidden_size"), 7168);
    int n_ff_dense        = (int)jv_num(jv_get(tc, "intermediate_size"), 33792);
    int n_vocab           = (int)jv_num(jv_get(tc, "vocab_size"), 163840);
    int n_ctx_train       = (int)jv_num(jv_get(tc, "max_position_embeddings"), 1048576);
    float rms_eps         = (float)jv_num(jv_get(tc, "rms_norm_eps"), 1e-5);
    int attn_res_bs       = (int)jv_num(jv_get(tc, "attn_res_block_size"), 0);
    float situ_beta       = (float)jv_num(jv_get(tc, "activation_situ_beta"), 4.0);
    float situ_lin_beta   = (float)jv_num(jv_get(tc, "activation_situ_linear_beta"), 25.0);
    int first_k_dense     = (int)jv_num(jv_get(tc, "first_k_dense_replace"), 1);
    int moe_freq          = (int)jv_num(jv_get(tc, "moe_layer_freq"), 1);

    jv *lac = jv_get(tc, "linear_attn_config");
    int kda_heads     = lac ? (int)jv_num(jv_get(lac, "num_heads"), 96) : 96;
    int kda_head_dim  = lac ? (int)jv_num(jv_get(lac, "head_dim"), 128) : 128;
    int kda_conv_k    = lac ? (int)jv_num(jv_get(lac, "short_conv_kernel_size"), 4) : 4;
    int kda_gate_rank = (int)jv_num(jv_get(tc, "kda_gate_rank"), kda_head_dim);
    float kda_lb      = (lac && jv_get(lac, "gate_lower_bound") &&
                         jv_get(lac, "gate_lower_bound")->type == J_NUM)
                      ? (float)jv_num(jv_get(lac, "gate_lower_bound"), 0.0) : 0.0f;

    int n_head          = (int)jv_num(jv_get(tc, "num_attention_heads"), 96);
    int qk_nope_dim     = (int)jv_num(jv_get(tc, "qk_nope_head_dim"), 128);
    int qk_rope_dim     = (int)jv_num(jv_get(tc, "qk_rope_head_dim"), 64);
    int v_head_dim      = (int)jv_num(jv_get(tc, "v_head_dim"), 128);
    int q_lora_rank     = (int)jv_num(jv_get(tc, "q_lora_rank"), 1536);
    int kv_lora_rank    = (int)jv_num(jv_get(tc, "kv_lora_rank"), 512);
    bool mla_nope       = jv_bool(jv_get(tc, "mla_use_nope"), true);
    bool mla_out_gate   = jv_bool(jv_get(tc, "mla_use_output_gate"), true);

    jv *dsac = jv_get(tc, "dsa_config");
    int idx_heads = dsac ? (int)jv_num(jv_get(dsac, "index_num_heads"), 0) : 0;
    int idx_dim   = dsac ? (int)jv_num(jv_get(dsac, "index_head_dim"), 128) : 0;
    int idx_topk  = dsac ? (int)jv_num(jv_get(dsac, "index_topk"), 2048) : 0;

    int n_expert        = (int)jv_num(jv_get(tc, "num_experts"), 0);
    int n_expert_used   = (int)jv_num(jv_get(tc, "num_experts_per_token"), 0);
    int n_expert_shared = (int)jv_num(jv_get(tc, "num_shared_experts"), 0);
    int n_ff_exp        = (int)jv_num(jv_get(tc, "moe_intermediate_size"), 0);
    int moe_latent      = (int)jv_num(jv_get(tc, "routed_expert_hidden_size"), 0);
    bool latent_norm    = jv_bool(jv_get(tc, "latent_moe_use_norm"), true);
    bool exp_norm       = jv_bool(jv_get(tc, "moe_renormalize"), true);
    float routed_scale  = (float)jv_num(jv_get(tc, "routed_scaling_factor"), 1.0);

    // Optional layer_map for zero-copy real-shard slice testing (e.g. [0, 1, 3])
    int layer_map[KIMI_MAX_LAYERS];
    int n_layers = cfg_layers;
    jv *lmap_j = jv_get(tc, "layer_map");
    if (!lmap_j) lmap_j = jv_get(cfg_root, "layer_map");
    if (lmap_j && lmap_j->type == J_ARR && lmap_j->n > 0 && lmap_j->n <= KIMI_MAX_LAYERS) {
        n_layers = lmap_j->n;
        for (int i = 0; i < n_layers; i++) layer_map[i] = (int)jv_num(lmap_j->items[i], i);
    } else {
        if (opts->max_layers > 0 && opts->max_layers < n_layers) n_layers = opts->max_layers;
        if (n_layers > KIMI_MAX_LAYERS) n_layers = KIMI_MAX_LAYERS;
        for (int i = 0; i < n_layers; i++) layer_map[i] = i;
    }

    if (n_layers < 1 || n_layers > KIMI_MAX_LAYERS || n_expert < 0 || n_expert > KIMI_MAX_EXPERTS) {
        jv_free(cfg_root);
        fprintf(stderr, "error: derive(kimi): invalid n_layers=%d or n_expert=%d\n", n_layers, n_expert);
        return 1;
    }

    // Build 0-based DSA / full-attention layer set from 1-based dsa_layers / full_attn_layers
    bool orig_is_dsa[KIMI_MAX_LAYERS];
    memset(orig_is_dsa, 0, sizeof(orig_is_dsa));
    jv *dsa_arr = dsac ? jv_get(dsac, "dsa_layers") : NULL;
    if (!dsa_arr && lac) dsa_arr = jv_get(lac, "full_attn_layers");
    if (dsa_arr && dsa_arr->type == J_ARR) {
        for (int i = 0; i < dsa_arr->n; i++) {
            int l1 = (int)jv_num(dsa_arr->items[i], -1);
            if (l1 >= 1 && (l1 - 1) < KIMI_MAX_LAYERS) orig_is_dsa[l1 - 1] = true;
        }
    }

    uint32_t block_mixer[KIMI_MAX_LAYERS];
    uint32_t block_ffn[KIMI_MAX_LAYERS];
    uint16_t hot_arr[KIMI_MAX_LAYERS];
    int hot_want = opts->hot_experts >= 0 ? opts->hot_experts : 0;
    if (hot_want > n_expert) hot_want = n_expert;

    int n_moe_blocks = 0;
    for (int l = 0; l < n_layers; l++) {
        int orig_l = layer_map[l];
        block_mixer[l] = orig_is_dsa[orig_l] ? 2u : 1u;
        bool is_moe = n_expert > 0 && orig_l >= first_k_dense && (moe_freq <= 1 || (orig_l % moe_freq) == 0);
        block_ffn[l] = is_moe ? 2u : 1u;
        hot_arr[l]   = is_moe ? (uint16_t)hot_want : 0u;
        if (is_moe) n_moe_blocks++;
    }
    jv_free(cfg_root);

    // Load optional model.safetensors.index.json
    char idx_path[1024];
    snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", opts->src_path);
    jv *idx_root = NULL;
    jv *weight_map = NULL;
    if (plat_file_readable(idx_path)) {
        size_t idx_len = 0;
        char *idx_txt = plat_read_file(idx_path, 256ULL * 1024ULL * 1024ULL, &idx_len);
        idx_root = idx_txt ? json_parse(idx_txt, idx_len) : NULL;
        free(idx_txt);
        weight_map = idx_root ? jv_get(idx_root, "weight_map") : NULL;
        if (!weight_map || weight_map->type != J_OBJ) {
            jv_free(idx_root);
            fprintf(stderr, "error: derive(kimi): failed to read or parse %s\n", idx_path);
            return 1;
        }
    }

    // Detect whether checkpoint keys carry "language_model.model." or "model." prefix
    const char *lm_prefix = "language_model.model";
    const char *head_key  = "language_model.lm_head.weight";
    if (weight_map && weight_map->type == J_OBJ) {
        if (!jv_get(weight_map, "language_model.model.embed_tokens.weight") &&
            jv_get(weight_map, "model.embed_tokens.weight")) {
            lm_prefix = "model";
            head_key  = "lm_head.weight";
        }
    } else {
        km_st_shard probe_sh;
        if (km_st_open(&probe_sh, opts->src_path, "model.safetensors", stream_repo, scratch_dir)) {
            if (!km_st_find(&probe_sh, "language_model.model.embed_tokens.weight") &&
                km_st_find(&probe_sh, "model.embed_tokens.weight")) {
                lm_prefix = "model";
                head_key  = "lm_head.weight";
            }
            km_st_close(&probe_sh);
        }
    }

    // Optional DSpark drafter inspection
    int dsp_layers = 0, dsp_bs = 7, dsp_heads = 96, dsp_kv_heads = 16, dsp_hdim = 64;
    int dsp_ff = 14336, dsp_swa = 2048, dsp_mrank = 512, dsp_mask = n_vocab - 1;
    float dsp_theta = 10000.0f, dsp_eps = 1e-5f;
    bool dsp_has_conf = false;
    int dsp_n_aux = 0;
    uint32_t dsp_aux_layers[KIMI_MAX_DSPARK_AUX];
    memset(dsp_aux_layers, 0, sizeof(dsp_aux_layers));

    if (dspark_dir && *dspark_dir) {
        char dcfg_p[1024];
        snprintf(dcfg_p, sizeof(dcfg_p), "%s/config.json", dspark_dir);
        size_t dl = 0;
        char *dt = plat_read_file(dcfg_p, 2ULL * 1024ULL * 1024ULL, &dl);
        if (dt) {
            jv *dr = json_parse(dt, dl);
            free(dt);
            jv *tlc = jv_get(dr, "transformer_layer_config");
            if (!tlc || tlc->type != J_OBJ) tlc = dr;
            dsp_layers   = (int)jv_num(jv_get(tlc, "num_hidden_layers"), 5);
            dsp_bs       = (int)jv_num(jv_get(dr,  "block_size"), 7);
            dsp_heads    = (int)jv_num(jv_get(tlc, "num_attention_heads"), 96);
            dsp_kv_heads = (int)jv_num(jv_get(tlc, "num_key_value_heads"), 16);
            dsp_hdim     = (int)jv_num(jv_get(tlc, "head_dim"), 64);
            dsp_ff       = (int)jv_num(jv_get(tlc, "intermediate_size"), 14336);
            dsp_swa      = (int)jv_num(jv_get(tlc, "sliding_window"), 2048);
            dsp_mrank    = (int)jv_num(jv_get(dr,  "markov_rank"), 512);
            dsp_mask     = (int)jv_num(jv_get(dr,  "mask_token_id"), n_vocab - 1);
            dsp_eps      = (float)jv_num(jv_get(tlc, "rms_norm_eps"), 1e-5);
            jv *rp = jv_get(tlc, "rope_parameters");
            if (rp) dsp_theta = (float)jv_num(jv_get(rp, "rope_theta"), 10000.0);
            dsp_has_conf = jv_bool(jv_get(dr, "enable_confidence_head"), false);
            const jv *auxl = jv_get(dr, "aux_hidden_state_layer_ids");
            if (auxl && auxl->type == J_ARR && auxl->n <= KIMI_MAX_DSPARK_AUX) {
                dsp_n_aux = auxl->n;
                for (int a = 0; a < dsp_n_aux; a++) {
                    int l1 = (int)jv_num(auxl->items[a], n_layers);
                    int mapped = l1 - 1;
                    if (mapped < 0) mapped = 0;
                    if (mapped >= n_layers) mapped = (a * n_layers) / dsp_n_aux;
                    dsp_aux_layers[a] = (uint32_t)mapped;
                }
            }
            jv_free(dr);
        }
    }

    int exp_in = moe_latent > 0 ? moe_latent : n_embd;
    int eff_warm_q = km_resolve_row_qtype(warm_q, exp_in);
    if (km_resolve_row_qtype(eff_warm_q, n_ff_exp) != eff_warm_q)
        eff_warm_q = km_resolve_row_qtype(eff_warm_q, n_ff_exp);

    uint64_t cold_w1_b = n_moe_blocks > 0 ? (uint64_t)km_exp_row_bytes(eff_warm_q, exp_in)   * (uint64_t)n_ff_exp : 0ULL;
    uint64_t cold_w3_b = n_moe_blocks > 0 ? (uint64_t)km_exp_row_bytes(eff_warm_q, exp_in)   * (uint64_t)n_ff_exp : 0ULL;
    uint64_t cold_w2_b = n_moe_blocks > 0 ? (uint64_t)km_exp_row_bytes(eff_warm_q, n_ff_exp) * (uint64_t)exp_in   : 0ULL;
    uint64_t cold_hdr_pad = (use_cold_rans && n_moe_blocks > 0) ? 32ULL : 0ULL;
    uint64_t cold_stride = ((cold_hdr_pad + cold_w1_b + cold_w3_b + cold_w2_b + 4095ULL) & ~4095ULL);

    // Plan all output tensors:
    // Region 0 (32-byte aligned): non-routed spine + hot experts + optional DSpark
    // Region 1 (4096-byte aligned): cold routed-expert bundles for direct O_DIRECT io_uring!
    km_plan plan = {0};
    char nm[128], sk[192];

    snprintf(sk, sizeof(sk), "%s.embed_tokens.weight", lm_prefix);
    km_plan_add(&plan, "token_embd.weight", sk, -1, -1, KM_SRC_PROJ_2D,
                km_resolve_row_qtype(embd_q, n_embd), 2, (uint64_t)n_embd, (uint64_t)n_vocab, 0, false);
    if (attn_res_bs > 0) {
        snprintf(sk, sizeof(sk), "%s.output_attn_res_norm.weight", lm_prefix);
        km_plan_add(&plan, "output_attn_res_norm.weight", sk, -1, -1, KM_SRC_NORM_F32,
                    T_F32, 1, (uint64_t)n_embd, 0, 0, false);
        snprintf(sk, sizeof(sk), "%s.output_attn_res_proj.weight", lm_prefix);
        km_plan_add(&plan, "output_attn_res_proj.weight", sk, -1, -1, KM_SRC_PROJ_2D,
                    T_BF16, 2, (uint64_t)n_embd, 1ULL, 0, false);
    }
    snprintf(sk, sizeof(sk), "%s.norm.weight", lm_prefix);
    km_plan_add(&plan, "output_norm.weight", sk, -1, -1, KM_SRC_NORM_F32,
                T_F32, 1, (uint64_t)n_embd, 0, 0, false);
    km_plan_add(&plan, "output.weight", head_key, -1, -1, KM_SRC_PROJ_2D,
                km_resolve_row_qtype(embd_q, n_embd), 2, (uint64_t)n_embd, (uint64_t)n_vocab, 0, false);

    for (int l = 0; l < n_layers; l++) {
        int ol = layer_map[l];
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l);
        snprintf(sk, sizeof(sk), "%s.layers.%d.input_layernorm.weight", lm_prefix, ol);
        km_plan_add(&plan, nm, sk, l, ol, KM_SRC_NORM_F32, T_F32, 1, (uint64_t)n_embd, 0, 0, false);

        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", l);
        snprintf(sk, sizeof(sk), "%s.layers.%d.post_attention_layernorm.weight", lm_prefix, ol);
        km_plan_add(&plan, nm, sk, l, ol, KM_SRC_NORM_F32, T_F32, 1, (uint64_t)n_embd, 0, 0, false);

        if (attn_res_bs > 0) {
            snprintf(nm, sizeof(nm), "blk.%d.attn_res_norm.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attention_res_norm.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_NORM_F32, T_F32, 1, (uint64_t)n_embd, 0, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.attn_res_proj.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attention_res_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, T_BF16, 2, (uint64_t)n_embd, 1ULL, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.ffn_res_norm.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.mlp_res_norm.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_NORM_F32, T_F32, 1, (uint64_t)n_embd, 0, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.ffn_res_proj.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.mlp_res_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, T_BF16, 2, (uint64_t)n_embd, 1ULL, 0, false);
        }

        if (block_mixer[l] == 1u) {
            uint64_t kd = (uint64_t)kda_heads * (uint64_t)kda_head_dim;
            int dq_in = km_resolve_row_qtype(dense_q, n_embd);
            int dq_kd = km_resolve_row_qtype(dense_q, (int)kd);
            int gq_in = km_resolve_row_qtype(gate_q, n_embd);
            int gq_gr = km_resolve_row_qtype(gate_q, kda_gate_rank);

            snprintf(nm, sizeof(nm), "blk.%d.kda_q.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.q_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_in, 2, (uint64_t)n_embd, kd, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.kda_k.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.k_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_in, 2, (uint64_t)n_embd, kd, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.kda_v.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.v_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_in, 2, (uint64_t)n_embd, kd, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.kda_q_conv.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.q_conv1d.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_CONV1D, T_F32, 2, (uint64_t)kda_conv_k, kd, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.kda_k_conv.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.k_conv1d.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_CONV1D, T_F32, 2, (uint64_t)kda_conv_k, kd, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.kda_v_conv.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.v_conv1d.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_CONV1D, T_F32, 2, (uint64_t)kda_conv_k, kd, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.kda_fa.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.f_a_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, gq_in, 2, (uint64_t)n_embd, (uint64_t)kda_gate_rank, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.kda_fb.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.f_b_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, gq_gr, 2, (uint64_t)kda_gate_rank, kd, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.kda_dt_bias.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.dt_bias", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_NORM_F32, T_F32, 1, kd, 0, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.kda_a_log.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.A_log", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_ALOG_SLICE, T_F32, 1, (uint64_t)kda_heads, 0, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.kda_b.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.b_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, gq_in, 2, (uint64_t)n_embd, (uint64_t)kda_heads, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.kda_g.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.g_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_in, 2, (uint64_t)n_embd, kd, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.kda_o_norm.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.o_norm.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_NORM_F32, T_F32, 1, (uint64_t)kda_head_dim, 0, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.kda_o.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.o_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_kd, 2, kd, (uint64_t)n_embd, 0, false);
        } else {
            uint64_t q_dim   = (uint64_t)n_head * (uint64_t)(qk_nope_dim + qk_rope_dim);
            uint64_t kva_dim = (uint64_t)(kv_lora_rank + qk_rope_dim);
            uint64_t kvb_dim = (uint64_t)n_head * (uint64_t)(qk_nope_dim + v_head_dim);
            uint64_t vo_dim  = (uint64_t)n_head * (uint64_t)v_head_dim;
            int gq_in = km_resolve_row_qtype(gate_q, n_embd);
            int gq_ql = km_resolve_row_qtype(gate_q, q_lora_rank);
            int dq_ql = km_resolve_row_qtype(dense_q, q_lora_rank);
            int dq_kl = km_resolve_row_qtype(dense_q, kv_lora_rank);
            int dq_in = km_resolve_row_qtype(dense_q, n_embd);
            int dq_vo = km_resolve_row_qtype(dense_q, (int)vo_dim);

            snprintf(nm, sizeof(nm), "blk.%d.attn_q_a.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.q_a_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, gq_in, 2, (uint64_t)n_embd, (uint64_t)q_lora_rank, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.attn_q_a_norm.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.q_a_layernorm.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_NORM_F32, T_F32, 1, (uint64_t)q_lora_rank, 0, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.attn_q_b.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.q_b_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_ql, 2, (uint64_t)q_lora_rank, q_dim, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.attn_kv_a.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.kv_a_proj_with_mqa.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, gq_in, 2, (uint64_t)n_embd, kva_dim, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.attn_kv_a_norm.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.kv_a_layernorm.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_NORM_F32, T_F32, 1, (uint64_t)kv_lora_rank, 0, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.attn_kv_b.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.kv_b_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_kl, 2, (uint64_t)kv_lora_rank, kvb_dim, 0, false);

            if (mla_out_gate) {
                snprintf(nm, sizeof(nm), "blk.%d.attn_g.weight", l);
                snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.g_proj.weight", lm_prefix, ol);
                km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_in, 2, (uint64_t)n_embd, vo_dim, 0, false);
            }

            snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.o_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_vo, 2, vo_dim, (uint64_t)n_embd, 0, false);

            if (idx_heads > 0) {
                uint64_t iqd = (uint64_t)idx_heads * (uint64_t)idx_dim;
                snprintf(nm, sizeof(nm), "blk.%d.idx_wq_b.weight", l);
                snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.indexer.wq_b.weight", lm_prefix, ol);
                km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, gq_ql, 2, (uint64_t)q_lora_rank, iqd, 0, false);

                snprintf(nm, sizeof(nm), "blk.%d.idx_wk.weight", l);
                snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.indexer.wk.weight", lm_prefix, ol);
                km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, gq_in, 2, (uint64_t)n_embd, (uint64_t)idx_dim, 0, false);

                snprintf(nm, sizeof(nm), "blk.%d.idx_k_norm.weight", l);
                snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.indexer.k_norm.weight", lm_prefix, ol);
                km_plan_add(&plan, nm, sk, l, ol, KM_SRC_NORM_F32, T_F32, 1, (uint64_t)idx_dim, 0, 0, false);

                snprintf(nm, sizeof(nm), "blk.%d.idx_k_norm.bias", l);
                snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.indexer.k_norm.bias", lm_prefix, ol);
                km_plan_add(&plan, nm, sk, l, ol, KM_SRC_NORM_F32, T_F32, 1, (uint64_t)idx_dim, 0, 0, false);

                snprintf(nm, sizeof(nm), "blk.%d.idx_weights.weight", l);
                snprintf(sk, sizeof(sk), "%s.layers.%d.self_attn.indexer.weights_proj.weight", lm_prefix, ol);
                km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, T_BF16, 2, (uint64_t)n_embd, (uint64_t)idx_heads, 0, false);
            }
        }

        if (block_ffn[l] == 1u) {
            int dq_in = km_resolve_row_qtype(dense_q, n_embd);
            int dq_ff = km_resolve_row_qtype(dense_q, n_ff_dense);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.mlp.gate_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_in, 2, (uint64_t)n_embd, (uint64_t)n_ff_dense, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.mlp.up_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_in, 2, (uint64_t)n_embd, (uint64_t)n_ff_dense, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.mlp.down_proj.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_ff, 2, (uint64_t)n_ff_dense, (uint64_t)n_embd, 0, false);
        } else {
            int dq_in = km_resolve_row_qtype(dense_q, n_embd);
            int n_ff_shexp = n_expert_shared * n_ff_exp;
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.block_sparse_moe.gate.weight", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, T_BF16, 2, (uint64_t)n_embd, (uint64_t)n_expert, 0, false);

            snprintf(nm, sizeof(nm), "blk.%d.exp_probs_b.bias", l);
            snprintf(sk, sizeof(sk), "%s.layers.%d.block_sparse_moe.gate.e_score_correction_bias", lm_prefix, ol);
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_NORM_F32, T_F32, 1, (uint64_t)n_expert, 0, 0, false);

            if (n_ff_shexp > 0) {
                int dq_sh = km_resolve_row_qtype(dense_q, n_ff_shexp);
                snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", l);
                snprintf(sk, sizeof(sk), "%s.layers.%d.block_sparse_moe.shared_experts.gate_proj.weight", lm_prefix, ol);
                km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_in, 2, (uint64_t)n_embd, (uint64_t)n_ff_shexp, 0, false);

                snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp.weight", l);
                snprintf(sk, sizeof(sk), "%s.layers.%d.block_sparse_moe.shared_experts.up_proj.weight", lm_prefix, ol);
                km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_in, 2, (uint64_t)n_embd, (uint64_t)n_ff_shexp, 0, false);

                snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", l);
                snprintf(sk, sizeof(sk), "%s.layers.%d.block_sparse_moe.shared_experts.down_proj.weight", lm_prefix, ol);
                km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_sh, 2, (uint64_t)n_ff_shexp, (uint64_t)n_embd, 0, false);
            }

            if (moe_latent > 0) {
                int dq_lat = km_resolve_row_qtype(dense_q, moe_latent);
                snprintf(nm, sizeof(nm), "blk.%d.ffn_latent_down.weight", l);
                snprintf(sk, sizeof(sk), "%s.layers.%d.block_sparse_moe.routed_expert_down_proj.weight", lm_prefix, ol);
                km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_in, 2, (uint64_t)n_embd, (uint64_t)moe_latent, 0, false);

                if (latent_norm) {
                    snprintf(nm, sizeof(nm), "blk.%d.ffn_latent_norm.weight", l);
                    snprintf(sk, sizeof(sk), "%s.layers.%d.block_sparse_moe.routed_expert_norm.weight", lm_prefix, ol);
                    km_plan_add(&plan, nm, sk, l, ol, KM_SRC_NORM_F32, T_F32, 1, (uint64_t)moe_latent, 0, 0, false);
                }

                snprintf(nm, sizeof(nm), "blk.%d.ffn_latent_up.weight", l);
                snprintf(sk, sizeof(sk), "%s.layers.%d.block_sparse_moe.routed_expert_up_proj.weight", lm_prefix, ol);
                km_plan_add(&plan, nm, sk, l, ol, KM_SRC_PROJ_2D, dq_lat, 2, (uint64_t)moe_latent, (uint64_t)n_embd, 0, false);
            }

            if (hot_arr[l] > 0) {
                int hot_q = (eff_warm_q == KIMI_EXP_DUAL_E8)
                          ? km_resolve_row_qtype(T_IQ3_XXS, exp_in)
                          : eff_warm_q;
                if (km_resolve_row_qtype(hot_q, n_ff_exp) != hot_q)
                    hot_q = km_resolve_row_qtype(hot_q, n_ff_exp);
                snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_up_exps_hot.weight", l);
                snprintf(sk, sizeof(sk), "%s.layers.%d.block_sparse_moe", lm_prefix, ol);
                km_plan_add(&plan, nm, sk, l, ol, KM_SRC_HOT_GATE_UP, hot_q, 3,
                            (uint64_t)exp_in, 2ULL * (uint64_t)n_ff_exp, (uint64_t)hot_arr[l], false);

                snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps_hot.weight", l);
                km_plan_add(&plan, nm, sk, l, ol, KM_SRC_HOT_DOWN, hot_q, 3,
                            (uint64_t)n_ff_exp, (uint64_t)exp_in, (uint64_t)hot_arr[l], false);
            }
        }
    }

    // Embedded DSpark tensors in Region 0
    if (dsp_layers > 0 && dsp_n_aux > 0) {
        int dq_fc = km_resolve_row_qtype(dense_q, dsp_n_aux * n_embd);
        int dq_mr = km_resolve_row_qtype(gate_q, dsp_mrank);
        int dq_in = km_resolve_row_qtype(dense_q, n_embd);
        int dq_qo = km_resolve_row_qtype(dense_q, dsp_heads * dsp_hdim);
        int dq_ff = km_resolve_row_qtype(dense_q, dsp_ff);

        km_plan_add(&plan, "dspark.fc.weight", "fc.weight", -1, -1, KM_SRC_DSPARK_2D,
                    dq_fc, 2, (uint64_t)(dsp_n_aux * n_embd), (uint64_t)n_embd, 0, false);
        km_plan_add(&plan, "dspark.hidden_norm.weight", "hidden_norm.weight", -1, -1,
                    KM_SRC_DSPARK_NORM, T_F32, 1, (uint64_t)n_embd, 0, 0, false);
        km_plan_add(&plan, "dspark.norm.weight", "norm.weight", -1, -1,
                    KM_SRC_DSPARK_NORM, T_F32, 1, (uint64_t)n_embd, 0, 0, false);
        km_plan_add(&plan, "dspark.markov_w1.weight", "markov_head.markov_w1.weight", -1, -1,
                    KM_SRC_DSPARK_2D, dq_mr, 2, (uint64_t)dsp_mrank, (uint64_t)n_vocab, 0, false);
        km_plan_add(&plan, "dspark.markov_w2.weight", "markov_head.markov_w2.weight", -1, -1,
                    KM_SRC_DSPARK_2D, dq_mr, 2, (uint64_t)dsp_mrank, (uint64_t)n_vocab, 0, false);
        if (dsp_has_conf) {
            km_plan_add(&plan, "dspark.conf_proj.weight", "confidence_head.proj.weight", -1, -1,
                        KM_SRC_DSPARK_2D, T_F32, 2, (uint64_t)(n_embd + dsp_mrank), 1ULL, 0, false);
            km_plan_add(&plan, "dspark.conf_proj.bias", "confidence_head.proj.bias", -1, -1,
                        KM_SRC_DSPARK_NORM, T_F32, 1, 1ULL, 0, 0, false);
        }
        for (int dl = 0; dl < dsp_layers; dl++) {
            uint64_t dqd  = (uint64_t)dsp_heads * (uint64_t)dsp_hdim;
            uint64_t dkvd = (uint64_t)dsp_kv_heads * (uint64_t)dsp_hdim;
            snprintf(nm, sizeof(nm), "dspark.blk.%d.attn_norm.weight", dl);
            snprintf(sk, sizeof(sk), "layers.%d.input_layernorm.weight", dl);
            km_plan_add(&plan, nm, sk, dl, dl, KM_SRC_DSPARK_NORM, T_F32, 1, (uint64_t)n_embd, 0, 0, false);

            snprintf(nm, sizeof(nm), "dspark.blk.%d.attn_q.weight", dl);
            snprintf(sk, sizeof(sk), "layers.%d.self_attn.q_proj.weight", dl);
            km_plan_add(&plan, nm, sk, dl, dl, KM_SRC_DSPARK_2D, dq_in, 2, (uint64_t)n_embd, dqd, 0, false);

            snprintf(nm, sizeof(nm), "dspark.blk.%d.attn_k.weight", dl);
            snprintf(sk, sizeof(sk), "layers.%d.self_attn.k_proj.weight", dl);
            km_plan_add(&plan, nm, sk, dl, dl, KM_SRC_DSPARK_2D, dq_in, 2, (uint64_t)n_embd, dkvd, 0, false);

            snprintf(nm, sizeof(nm), "dspark.blk.%d.attn_v.weight", dl);
            snprintf(sk, sizeof(sk), "layers.%d.self_attn.v_proj.weight", dl);
            km_plan_add(&plan, nm, sk, dl, dl, KM_SRC_DSPARK_2D, dq_in, 2, (uint64_t)n_embd, dkvd, 0, false);

            snprintf(nm, sizeof(nm), "dspark.blk.%d.attn_q_norm.weight", dl);
            snprintf(sk, sizeof(sk), "layers.%d.self_attn.q_norm.weight", dl);
            km_plan_add(&plan, nm, sk, dl, dl, KM_SRC_DSPARK_NORM, T_F32, 1, (uint64_t)dsp_hdim, 0, 0, false);

            snprintf(nm, sizeof(nm), "dspark.blk.%d.attn_k_norm.weight", dl);
            snprintf(sk, sizeof(sk), "layers.%d.self_attn.k_norm.weight", dl);
            km_plan_add(&plan, nm, sk, dl, dl, KM_SRC_DSPARK_NORM, T_F32, 1, (uint64_t)dsp_hdim, 0, 0, false);

            snprintf(nm, sizeof(nm), "dspark.blk.%d.attn_output.weight", dl);
            snprintf(sk, sizeof(sk), "layers.%d.self_attn.o_proj.weight", dl);
            km_plan_add(&plan, nm, sk, dl, dl, KM_SRC_DSPARK_2D, dq_qo, 2, dqd, (uint64_t)n_embd, 0, false);

            snprintf(nm, sizeof(nm), "dspark.blk.%d.ffn_norm.weight", dl);
            snprintf(sk, sizeof(sk), "layers.%d.post_attention_layernorm.weight", dl);
            km_plan_add(&plan, nm, sk, dl, dl, KM_SRC_DSPARK_NORM, T_F32, 1, (uint64_t)n_embd, 0, 0, false);

            snprintf(nm, sizeof(nm), "dspark.blk.%d.ffn_gate.weight", dl);
            snprintf(sk, sizeof(sk), "layers.%d.mlp.gate_proj.weight", dl);
            km_plan_add(&plan, nm, sk, dl, dl, KM_SRC_DSPARK_2D, dq_in, 2, (uint64_t)n_embd, (uint64_t)dsp_ff, 0, false);

            snprintf(nm, sizeof(nm), "dspark.blk.%d.ffn_up.weight", dl);
            snprintf(sk, sizeof(sk), "layers.%d.mlp.up_proj.weight", dl);
            km_plan_add(&plan, nm, sk, dl, dl, KM_SRC_DSPARK_2D, dq_in, 2, (uint64_t)n_embd, (uint64_t)dsp_ff, 0, false);

            snprintf(nm, sizeof(nm), "dspark.blk.%d.ffn_down.weight", dl);
            snprintf(sk, sizeof(sk), "layers.%d.mlp.down_proj.weight", dl);
            km_plan_add(&plan, nm, sk, dl, dl, KM_SRC_DSPARK_2D, dq_ff, 2, (uint64_t)dsp_ff, (uint64_t)n_embd, 0, false);
        }
    }

    // Region 1: 4096-byte aligned cold expert bundles for O_DIRECT io_uring
    uint64_t exp_elems = 2ULL * (uint64_t)exp_in * (uint64_t)n_ff_exp +
                         (uint64_t)n_ff_exp * (uint64_t)exp_in;
    bool typed_cold_bundle = !use_cold_rans && eff_warm_q != KIMI_EXP_DUAL_E8 &&
                             exp_elems > 0ULL &&
                             (uint64_t)ggml_row_size(eff_warm_q, (int64_t)exp_elems) == cold_stride;
    for (int l = 0; l < n_layers; l++) {
        if (block_ffn[l] != 2u) continue;
        int n_cold = n_expert - (int)hot_arr[l];
        if (n_cold <= 0) continue;
        int ol = layer_map[l];
        snprintf(nm, sizeof(nm), "blk.%d.ffn_exps_cold.bundle", l);
        snprintf(sk, sizeof(sk), "%s.layers.%d.block_sparse_moe", lm_prefix, ol);
        if (use_cold_rans) {
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_COLD_BUNDLE, T_F32, 2,
                        1024ULL, (cold_stride / 4096ULL) * (uint64_t)n_cold, 0, true);
        } else if (typed_cold_bundle) {
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_COLD_BUNDLE, eff_warm_q, 2,
                        exp_elems, (uint64_t)n_cold, 0, true);
        } else {
            km_plan_add(&plan, nm, sk, l, ol, KM_SRC_COLD_BUNDLE, T_F32, 2,
                        cold_stride / 4ULL, (uint64_t)n_cold, 0, true);
        }
    }

    // Build router expert permutations (identity by default, KMC1 co-activation clique + tail profile,
    // "auto"/"clique" router-cosine 1D TSP seriation, or legacy float32 saliency ranking)
    uint16_t *perm_all = NULL;
    km_clique_prof cprof = {0};
    if (n_expert > 0) {
        perm_all = (uint16_t *)calloc((size_t)n_layers * (size_t)n_expert, sizeof(uint16_t));
        if (!perm_all) {
            free(plan.list);
            jv_free(idx_root);
            return 1;
        }
        for (int l = 0; l < n_layers; l++)
            for (int e = 0; e < n_expert; e++)
                perm_all[l * n_expert + e] = (uint16_t)e;

        if (opts->hot_profile_path && *opts->hot_profile_path) {
            if (!strcmp(opts->hot_profile_path, "auto") || !strcmp(opts->hot_profile_path, "clique")) {
                km_st_shard r_sh = {0};
#if !defined(_WIN32)
                r_sh.fd = -1;
#endif
                size_t gw_elems = (size_t)n_expert * (size_t)n_embd;
                float *g_buf = (float *)malloc(gw_elems * sizeof(float));
                float *b_buf = (float *)calloc((size_t)n_expert, sizeof(float));
                bool auto_ok = (g_buf != NULL && b_buf != NULL);
                for (int l = 0; auto_ok && l < n_layers; l++) {
                    if (block_ffn[l] != 2u) continue;
                    int ol = layer_map[l];
                    char gk[256], bk[256], spath[1280];
                    snprintf(gk, sizeof(gk), "%s.layers.%d.block_sparse_moe.gate.weight", lm_prefix, ol);
                    snprintf(bk, sizeof(bk), "%s.layers.%d.block_sparse_moe.gate.e_score_correction_bias", lm_prefix, ol);
                    const char *srel = km_index_shard_for(weight_map, gk);
                    snprintf(spath, sizeof(spath), "%s/%s", opts->src_path, srel);
                    if (!plat_file_readable(spath) ||
                        !km_ensure_shard(&r_sh, opts->src_path, srel, NULL, NULL)) {
                        fprintf(stderr, "error: derive(kimi): --hot-experts-profile %s requires locally readable router shard '%s' (pass a precomputed KMC1 FILE when streaming)\n",
                                opts->hot_profile_path, spath);
                        auto_ok = false;
                        break;
                    }
                    const km_st_entry *ge = km_st_find(&r_sh, gk);
                    const uint8_t *graw = km_st_ptr(&r_sh, ge);
                    if (!ge || !graw || ge->n_dims != 2 ||
                        ge->shape[0] != (int64_t)n_expert || ge->shape[1] != (int64_t)n_embd ||
                        (strcmp(ge->dtype, "F32") != 0 && strcmp(ge->dtype, "BF16") != 0 &&
                         strcmp(ge->dtype, "F16") != 0)) {
                        fprintf(stderr, "error: derive(kimi): invalid or missing router tensor '%s' for --hot-experts-profile %s\n",
                                gk, opts->hot_profile_path);
                        auto_ok = false;
                        break;
                    }
                    km_read_elem_as_f32(graw, ge->dtype, gw_elems, g_buf);
                    for (size_t gi = 0; gi < gw_elems; gi++) {
                        if (!fp_isfinite(g_buf[gi])) { auto_ok = false; break; }
                    }
                    if (!auto_ok) {
                        fprintf(stderr, "error: derive(kimi): non-finite router weight in '%s'\n", gk);
                        break;
                    }
                    memset(b_buf, 0, (size_t)n_expert * sizeof(float));
                    const char *bsrel = km_index_shard_for(weight_map, bk);
                    char bspath[1280];
                    snprintf(bspath, sizeof(bspath), "%s/%s", opts->src_path, bsrel);
                    if (!plat_file_readable(bspath) ||
                        !km_ensure_shard(&r_sh, opts->src_path, bsrel, NULL, NULL)) {
                        fprintf(stderr, "error: derive(kimi): --hot-experts-profile %s requires locally readable router bias shard '%s'\n",
                                opts->hot_profile_path, bspath);
                        auto_ok = false;
                        break;
                    }
                    const km_st_entry *be = km_st_find(&r_sh, bk);
                    const uint8_t *braw = km_st_ptr(&r_sh, be);
                    if (!be || !braw || be->n_dims != 1 || be->shape[0] != (int64_t)n_expert ||
                        (strcmp(be->dtype, "F32") != 0 && strcmp(be->dtype, "BF16") != 0 &&
                         strcmp(be->dtype, "F16") != 0)) {
                        fprintf(stderr, "error: derive(kimi): invalid or missing router bias '%s' for --hot-experts-profile %s\n",
                                bk, opts->hot_profile_path);
                        auto_ok = false;
                        break;
                    }
                    km_read_elem_as_f32(braw, be->dtype, (size_t)n_expert, b_buf);
                    for (int bi = 0; bi < n_expert; bi++) {
                        if (!fp_isfinite(b_buf[bi])) { auto_ok = false; break; }
                    }
                    if (!auto_ok) {
                        fprintf(stderr, "error: derive(kimi): non-finite router bias in '%s'\n", bk);
                        break;
                    }
                    if (!km_seriate_router_clique_tsp(g_buf, b_buf, n_expert, n_embd,
                                                      (int)hot_arr[l], &perm_all[l * n_expert])) {
                        auto_ok = false;
                        break;
                    }
                }
                free(g_buf);
                free(b_buf);
                km_st_close(&r_sh);
                if (!auto_ok) {
                    free(perm_all);
                    free(plan.list);
                    jv_free(idx_root);
                    return 1;
                }
            } else {
                size_t hlen = 0;
                uint8_t *hbuf = (uint8_t *)plat_read_file(opts->hot_profile_path,
                                                          64ULL * 1024ULL * 1024ULL, &hlen);
                if (!hbuf) {
                    fprintf(stderr, "error: derive(kimi): cannot read --hot-experts-profile '%s'\n",
                            opts->hot_profile_path);
                    free(perm_all);
                    free(plan.list);
                    jv_free(idx_root);
                    return 1;
                }
                uint32_t hmagic = 0u;
                if (hlen >= 4u) memcpy(&hmagic, hbuf, 4u);
                size_t legacy_f32_b = (size_t)n_layers * (size_t)n_expert * sizeof(float);
                if (hmagic == KIMI_CLIQUE_PROF_MAGIC) {
                    bool bad = (hlen < sizeof(kimi_clique_profile_hdr));
                    kimi_clique_profile_hdr chdr;
                    memset(&chdr, 0, sizeof(chdr));
                    if (!bad) memcpy(&chdr, hbuf, sizeof(chdr));
                    size_t perm_b = (size_t)n_layers * (size_t)n_expert * sizeof(uint16_t);
                    size_t tail_b = (size_t)n_layers * (size_t)n_expert * sizeof(uint8_t);
                    size_t hin_b  = (chdr.exp_in > 0u)
                                  ? ((size_t)n_layers * (size_t)chdr.exp_in * sizeof(float)) : 0u;
                    size_t hff_b  = (chdr.n_ff_exp > 0u)
                                  ? ((size_t)n_layers * (size_t)chdr.n_ff_exp * sizeof(float)) : 0u;
                    size_t need_b = sizeof(chdr) + perm_b + tail_b + hin_b + hff_b;
                    bad = bad || (chdr.version != 1u ||
                                  chdr.n_layers != (uint32_t)n_layers ||
                                  chdr.n_expert != (uint32_t)n_expert ||
                                  (chdr.exp_in > 0u && chdr.exp_in != (uint32_t)exp_in) ||
                                  (chdr.n_ff_exp > 0u && chdr.n_ff_exp != (uint32_t)n_ff_exp) ||
                                  hlen != need_b);
                    if (!bad) {
                        memcpy(perm_all, hbuf + sizeof(chdr), perm_b);
                        uint8_t *seen = (uint8_t *)malloc((size_t)n_expert);
                        if (!seen) bad = true;
                        for (int l = 0; !bad && l < n_layers; l++) {
                            memset(seen, 0, (size_t)n_expert);
                            for (int s = 0; s < n_expert; s++) {
                                uint16_t oe = perm_all[l * n_expert + s];
                                if ((int)oe >= n_expert || seen[oe]) { bad = true; break; }
                                seen[oe] = 1u;
                            }
                        }
                        free(seen);
                    }
                    if (!bad) {
                        cprof.tail_p0 = (uint8_t *)malloc(tail_b);
                        if (!cprof.tail_p0) {
                            bad = true;
                        } else {
                            memcpy(cprof.tail_p0, hbuf + sizeof(chdr) + perm_b, tail_b);
                            for (size_t ti = 0; ti < tail_b; ti++) {
                                if (cprof.tail_p0[ti] > 1u) { bad = true; break; }
                            }
                        }
                    }
                    if (!bad && hin_b > 0u) {
                        cprof.hess_in = (float *)malloc(hin_b);
                        if (!cprof.hess_in) {
                            bad = true;
                        } else {
                            memcpy(cprof.hess_in, hbuf + sizeof(chdr) + perm_b + tail_b, hin_b);
                            size_t n_hi = hin_b / sizeof(float);
                            for (size_t hi = 0; hi < n_hi; hi++) {
                                if (!fp_isfinite(cprof.hess_in[hi]) || cprof.hess_in[hi] < 0.0f) {
                                    bad = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (!bad && hff_b > 0u) {
                        cprof.hess_ff = (float *)malloc(hff_b);
                        if (!cprof.hess_ff) {
                            bad = true;
                        } else {
                            memcpy(cprof.hess_ff, hbuf + sizeof(chdr) + perm_b + tail_b + hin_b, hff_b);
                            size_t n_hf = hff_b / sizeof(float);
                            for (size_t hf = 0; hf < n_hf; hf++) {
                                if (!fp_isfinite(cprof.hess_ff[hf]) || cprof.hess_ff[hf] < 0.0f) {
                                    bad = true;
                                    break;
                                }
                            }
                        }
                    }
                    free(hbuf);
                    if (bad) {
                        fprintf(stderr, "error: derive(kimi): invalid or non-bijective KMC1 --hot-experts-profile '%s'\n",
                                opts->hot_profile_path);
                        km_clique_prof_free(&cprof);
                        free(perm_all);
                        free(plan.list);
                        jv_free(idx_root);
                        return 1;
                    }
                } else if (hlen == legacy_f32_b) {
                    bool bad_f = false;
                    km_exp_rank *rk = (km_exp_rank *)malloc((size_t)n_expert * sizeof(km_exp_rank));
                    if (!rk) bad_f = true;
                    for (int l = 0; !bad_f && l < n_layers; l++) {
                        for (int e = 0; e < n_expert; e++) {
                            float sc = 0.0f;
                            memcpy(&sc, hbuf + ((size_t)(l * n_expert + e) * sizeof(float)), sizeof(float));
                            if (!fp_isfinite(sc)) { bad_f = true; break; }
                            rk[e].orig_e = e;
                            rk[e].score  = sc;
                        }
                        if (!bad_f && block_ffn[l] == 2u) {
                            qsort(rk, (size_t)n_expert, sizeof(km_exp_rank), km_cmp_exp_rank);
                            for (int e = 0; e < n_expert; e++)
                                perm_all[l * n_expert + e] = (uint16_t)rk[e].orig_e;
                        }
                    }
                    free(rk);
                    free(hbuf);
                    if (bad_f) {
                        fprintf(stderr, "error: derive(kimi): invalid float32 saliency values in --hot-experts-profile '%s'\n",
                                opts->hot_profile_path);
                        free(perm_all);
                        free(plan.list);
                        jv_free(idx_root);
                        return 1;
                    }
                } else {
                    free(hbuf);
                    fprintf(stderr, "error: derive(kimi): invalid --hot-experts-profile '%s' (%zu bytes; expected KMC1 profile or %zu-byte float32 saliency table)\n",
                            opts->hot_profile_path, hlen, legacy_f32_b);
                    free(perm_all);
                    free(plan.list);
                    jv_free(idx_root);
                    return 1;
                }
            }
        }
    }

    // Load tiktoken vocabulary & canonical merges
    km_vocab vocab = {0};
    if (!km_load_tiktoken_vocab(opts->src_path, n_vocab, &vocab)) {
        fprintf(stderr, "error: derive(kimi): failed to construct %d-token vocabulary\n", n_vocab);
        km_clique_prof_free(&cprof);
        free(perm_all);
        free(plan.list);
        jv_free(idx_root);
        return 1;
    }

    // Partition planned tensors into 1 single file or N <= split_max_bytes multipart shards
    uint64_t split_max = opts->split_max_bytes;
    if (split_max == 0ULL) {
        // Multipart shard ceiling overrides; removed once `runner derive` exposes a
        // first-class `--split-max-size` CLI flag.
        const char *esb = getenv("RUNNER_KIMI_SPLIT_MAX_BYTES");
        const char *esg = getenv("RUNNER_KIMI_SPLIT_MAX_GB");
        if (esb && *esb) split_max = (uint64_t)strtoull(esb, NULL, 10);
        else if (esg && *esg) {
            double gb = strtod(esg, NULL);
            if (gb > 0.0) split_max = (uint64_t)(gb * 1000000000.0);
        }
    }

    int *part_t0 = (int *)calloc((size_t)(plan.n + 1), sizeof(int));
    int *part_t1 = (int *)calloc((size_t)(plan.n + 1), sizeof(int));
    int n_parts = 0;
    if (!part_t0 || !part_t1) {
        free(part_t0); free(part_t1);
        km_vocab_free(&vocab);
        km_clique_prof_free(&cprof);
        free(perm_all);
        free(plan.list);
        jv_free(idx_root);
        return 1;
    }
    if (split_max == 0ULL) {
        part_t0[0] = 0;
        part_t1[0] = plan.n;
        n_parts = 1;
    } else {
        uint64_t cur_est = (uint64_t)vocab.n_vocab * 28ULL + (uint64_t)vocab.n_merges * 24ULL + 65536ULL;
        int cur_start = 0;
        for (int i = 0; i < plan.n; i++) {
            uint64_t tb = plan.list[i].nbytes + (plan.list[i].align_4k ? 4096ULL : 128ULL);
            if (i > cur_start && cur_est + tb > split_max) {
                part_t0[n_parts] = cur_start;
                part_t1[n_parts] = i;
                n_parts++;
                cur_start = i;
                cur_est = 16384ULL;
            }
            cur_est += tb;
        }
        part_t0[n_parts] = cur_start;
        part_t1[n_parts] = plan.n;
        n_parts++;
    }

    char out_stem[1024];
    snprintf(out_stem, sizeof(out_stem), "%s", opts->out_path);
    if (n_parts > 1) {
        size_t olen = strlen(out_stem);
        if (olen > 5 && !strcmp(out_stem + olen - 5, ".gguf"))
            out_stem[olen - 5] = '\0';
    }

    // Build Part 0 GGUF header in memory
    km_gw gw = {0};
    km_gw_u32(&gw, 0x46554747u); // "GGUF"
    km_gw_u32(&gw, 3u);
    km_gw_u64(&gw, (uint64_t)(part_t1[0] - part_t0[0]));
    size_t n_kv_pos = gw.pos;
    km_gw_u64(&gw, 0ULL);

    bool custom_kimi_lic = !(opts->license && *opts->license) ||
                           !strcmp(opts->license, "kimi-k3.1-pro") ||
                           !strcmp(opts->license, "other");
    const char *lic  = custom_kimi_lic ? "other" : opts->license;
    const char *repo = (opts->base_model && *opts->base_model)
                     ? opts->base_model
                     : "https://huggingface.co/moonshotai/Kimi-K3.1-Pro";

    uint64_t logical_params = 0ULL;
    for (int i = 0; i < plan.n; i++) {
        const km_out_tensor *t = &plan.list[i];
        if (t->kind == KM_SRC_COLD_BUNDLE) {
            int n_cold_i = (t->layer_out >= 0 && t->layer_out < n_layers)
                         ? (n_expert - (int)hot_arr[t->layer_out]) : 0;
            if (n_cold_i > 0) logical_params += exp_elems * (uint64_t)n_cold_i;
        } else {
            uint64_t el = t->ne[0];
            if (t->n_dims >= 2) el *= t->ne[1];
            if (t->n_dims >= 3) el *= t->ne[2];
            logical_params += el;
        }
    }
    char size_label[32];
    if (logical_params >= 1000000000000ULL)
        snprintf(size_label, sizeof(size_label), "%.1fT", (double)logical_params / 1e12);
    else if (logical_params >= 1000000000ULL)
        snprintf(size_label, sizeof(size_label), "%.1fB", (double)logical_params / 1e9);
    else if (logical_params >= 1000000ULL)
        snprintf(size_label, sizeof(size_label), "%.1fM", (double)logical_params / 1e6);
    else
        snprintf(size_label, sizeof(size_label), "%lluK",
                 (unsigned long long)((logical_params + 999ULL) / 1000ULL));

    km_gw_kv_str (&gw, "general.architecture", "kimi");
    km_gw_kv_str (&gw, "general.name", "Kimi-K3.1-Pro");
    km_gw_kv_str (&gw, "general.size_label", size_label);
    km_gw_kv_str (&gw, "general.license", lic);
    if (custom_kimi_lic) {
        km_gw_kv_str(&gw, "general.license.name", "kimi-k3.1-pro");
        km_gw_kv_str(&gw, "general.license.link", "LICENSE.md");
    }
    km_gw_kv_u32 (&gw, "general.base_model.count", (dsp_layers > 0 && dsp_n_aux > 0) ? 2u : 1u);
    km_gw_kv_str (&gw, "general.base_model.0.name", "Kimi K3.1 Pro");
    km_gw_kv_str (&gw, "general.base_model.0.organization", "Moonshot AI");
    km_gw_kv_str (&gw, "general.base_model.0.repo_url", repo);
    if (dsp_layers > 0 && dsp_n_aux > 0) {
        km_gw_kv_str(&gw, "general.base_model.1.name", "Kimi K3.1 Pro DSpark");
        km_gw_kv_str(&gw, "general.base_model.1.organization", "Inferact");
        km_gw_kv_str(&gw, "general.base_model.1.repo_url", "https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark");
    }
    km_gw_kv_u32 (&gw, "general.alignment", 32u);
    uint32_t ftype = dense_q == T_Q4_K ? 15u : dense_q == T_Q6_K ? 18u : dense_q == T_BF16 ? 32u : 7u;
    km_gw_kv_u32 (&gw, "general.file_type", ftype);
    if (n_parts > 1) {
        km_gw_kv_u16(&gw, "split.no", 0u);
        km_gw_kv_u16(&gw, "split.count", (uint16_t)n_parts);
        km_gw_kv_i32(&gw, "split.tensors.count", (int32_t)plan.n);
    }
    km_gw_kv_u64(&gw, "split.shard_id", 0ULL);
    size_t p0_sid_pos = gw.pos - 8u;

    km_gw_kv_u32 (&gw, "kimi.block_count", (uint32_t)n_layers);
    km_gw_kv_u32 (&gw, "kimi.embedding_length", (uint32_t)n_embd);
    km_gw_kv_u32 (&gw, "kimi.feed_forward_length", (uint32_t)n_ff_dense);
    km_gw_kv_u32 (&gw, "kimi.vocab_size", (uint32_t)n_vocab);
    km_gw_kv_u32 (&gw, "kimi.context_length", (uint32_t)n_ctx_train);
    km_gw_kv_f32 (&gw, "kimi.attention.layer_norm_rms_epsilon", rms_eps);

    km_gw_kv_u32 (&gw, "kimi.attn_res.block_size", (uint32_t)attn_res_bs);
    km_gw_kv_f32 (&gw, "kimi.situ.beta", situ_beta);
    km_gw_kv_f32 (&gw, "kimi.situ.linear_beta", situ_lin_beta);

    km_gw_kv_u32 (&gw, "kimi.kda.head_count", (uint32_t)kda_heads);
    km_gw_kv_u32 (&gw, "kimi.kda.head_dim", (uint32_t)kda_head_dim);
    km_gw_kv_u32 (&gw, "kimi.kda.conv_kernel", (uint32_t)kda_conv_k);
    km_gw_kv_u32 (&gw, "kimi.kda.gate_rank", (uint32_t)kda_gate_rank);
    km_gw_kv_f32 (&gw, "kimi.kda.gate_lower_bound", kda_lb);

    km_gw_kv_u32 (&gw, "kimi.attention.head_count", (uint32_t)n_head);
    km_gw_kv_u32 (&gw, "kimi.attention.qk_nope_dim", (uint32_t)qk_nope_dim);
    km_gw_kv_u32 (&gw, "kimi.attention.qk_rope_dim", (uint32_t)qk_rope_dim);
    km_gw_kv_u32 (&gw, "kimi.attention.v_head_dim", (uint32_t)v_head_dim);
    km_gw_kv_u32 (&gw, "kimi.attention.q_lora_rank", (uint32_t)q_lora_rank);
    km_gw_kv_u32 (&gw, "kimi.attention.kv_lora_rank", (uint32_t)kv_lora_rank);
    km_gw_kv_bool(&gw, "kimi.attention.use_nope", mla_nope);
    km_gw_kv_bool(&gw, "kimi.attention.use_output_gate", mla_out_gate);
    km_gw_kv_u32 (&gw, "kimi.attention.indexer.head_count", (uint32_t)idx_heads);
    km_gw_kv_u32 (&gw, "kimi.attention.indexer.key_length", (uint32_t)idx_dim);
    km_gw_kv_u32 (&gw, "kimi.attention.indexer.top_k", (uint32_t)idx_topk);

    km_gw_kv_arr_u32(&gw, "kimi.block_mixer", block_mixer, (uint64_t)n_layers);
    km_gw_kv_arr_u32(&gw, "kimi.block_ffn",   block_ffn,   (uint64_t)n_layers);

    uint32_t *cold_offs_4k = NULL;
    uint64_t cold_offs_cnt = (use_cold_rans && n_expert > 0)
                           ? ((uint64_t)n_layers * (uint64_t)(n_expert + 1)) : 0ULL;
    size_t cold_offs_kv_pos = 0;
    if (cold_offs_cnt > 0) {
        cold_offs_4k = (uint32_t *)calloc((size_t)cold_offs_cnt, sizeof(uint32_t));
    }

    if (n_expert > 0) {
        km_gw_kv_u32 (&gw, "kimi.expert_count", (uint32_t)n_expert);
        km_gw_kv_u32 (&gw, "kimi.expert_used_count", (uint32_t)n_expert_used);
        km_gw_kv_u32 (&gw, "kimi.expert_shared_count", (uint32_t)n_expert_shared);
        km_gw_kv_u32 (&gw, "kimi.expert_feed_forward_length", (uint32_t)n_ff_exp);
        km_gw_kv_u32 (&gw, "kimi.moe_latent_size", (uint32_t)moe_latent);
        km_gw_kv_bool(&gw, "kimi.latent_moe_use_norm", latent_norm);
        km_gw_kv_bool(&gw, "kimi.expert_weights_norm", exp_norm);
        km_gw_kv_f32 (&gw, "kimi.expert_weights_scale", routed_scale);
        km_gw_kv_arr_u16(&gw, "kimi.expert_hot_count", hot_arr, (uint64_t)n_layers);
        km_gw_kv_arr_u16(&gw, "kimi.expert_permutation", perm_all,
                         (uint64_t)n_layers * (uint64_t)n_expert);
        km_gw_kv_u32 (&gw, "kimi.expert_cold_type", (uint32_t)eff_warm_q);
        km_gw_kv_u64 (&gw, "kimi.cold_w1_bytes", cold_w1_b);
        km_gw_kv_u64 (&gw, "kimi.cold_w3_bytes", cold_w3_b);
        km_gw_kv_u64 (&gw, "kimi.cold_w2_bytes", cold_w2_b);
        km_gw_kv_u64 (&gw, "kimi.cold_bundle_stride", cold_stride);
        if (use_cold_rans && cold_offs_4k) {
            km_gw_kv_bool(&gw, "kimi.cold_rans", true);
            km_gw_kv_arr_u32(&gw, "kimi.cold_offs_4k", cold_offs_4k, cold_offs_cnt);
            cold_offs_kv_pos = gw.pos - (size_t)cold_offs_cnt * 4u;
        }
    }

    size_t cold_off_pos = 0;
    {
        gw.n_kv++;
        km_gw_str(&gw, "kimi.cold_region_offset");
        km_gw_u32(&gw, GGUF_T_U64);
        cold_off_pos = gw.pos;
        km_gw_u64(&gw, 0ULL);
    }

    if (dsp_layers > 0 && dsp_n_aux > 0) {
        km_gw_kv_u32 (&gw, "kimi.dspark.layer_count", (uint32_t)dsp_layers);
        km_gw_kv_u32 (&gw, "kimi.dspark.block_size", (uint32_t)dsp_bs);
        km_gw_kv_u32 (&gw, "kimi.dspark.head_count", (uint32_t)dsp_heads);
        km_gw_kv_u32 (&gw, "kimi.dspark.head_count_kv", (uint32_t)dsp_kv_heads);
        km_gw_kv_u32 (&gw, "kimi.dspark.head_dim", (uint32_t)dsp_hdim);
        km_gw_kv_u32 (&gw, "kimi.dspark.feed_forward_length", (uint32_t)dsp_ff);
        km_gw_kv_u32 (&gw, "kimi.dspark.sliding_window", (uint32_t)dsp_swa);
        km_gw_kv_u32 (&gw, "kimi.dspark.markov_rank", (uint32_t)dsp_mrank);
        km_gw_kv_u32 (&gw, "kimi.dspark.mask_token_id", (uint32_t)dsp_mask);
        km_gw_kv_f32 (&gw, "kimi.dspark.rope_theta", dsp_theta);
        km_gw_kv_f32 (&gw, "kimi.dspark.rms_eps", dsp_eps);
        km_gw_kv_arr_u32(&gw, "kimi.dspark.aux_layers", dsp_aux_layers, (uint64_t)dsp_n_aux);
    }

    // Tokenizer metadata ("gpt2" + "kimi-k2" pre-tokenizer + XTML chat template)
    km_gw_kv_str (&gw, "tokenizer.ggml.model", "gpt2");
    km_gw_kv_str (&gw, "tokenizer.ggml.pre", "kimi-k2");
    km_gw_kv_arr_str(&gw, "tokenizer.ggml.tokens", vocab.tokens, (uint64_t)vocab.n_vocab);
    km_gw_kv_arr_f32(&gw, "tokenizer.ggml.scores", vocab.scores, (uint64_t)vocab.n_vocab);
    km_gw_kv_arr_i32(&gw, "tokenizer.ggml.token_type", vocab.token_type, (uint64_t)vocab.n_vocab);
    km_gw_kv_arr_str(&gw, "tokenizer.ggml.merges", vocab.merges, (uint64_t)vocab.n_merges);
    km_gw_kv_u32 (&gw, "tokenizer.ggml.bos_token_id", (uint32_t)vocab.bos_id);
    km_gw_kv_u32 (&gw, "tokenizer.ggml.eos_token_id", (uint32_t)vocab.eos_id);
    km_gw_kv_u32 (&gw, "tokenizer.ggml.unknown_token_id", (uint32_t)vocab.unk_id);
    km_gw_kv_u32 (&gw, "tokenizer.ggml.padding_token_id", (uint32_t)vocab.pad_id);
    km_gw_kv_bool(&gw, "tokenizer.ggml.add_bos_token", false);
    km_gw_kv_bool(&gw, "tokenizer.ggml.add_eos_token", false);
    int32_t eog_ids[3] = {
        vocab.bos_id + 1 < vocab.n_vocab ? vocab.bos_id + 1 : vocab.eos_id,
        vocab.eos_id,
        vocab.bos_id + 9 < vocab.n_vocab ? vocab.bos_id + 9 : vocab.eos_id
    };
    km_gw_kv_arr_i32(&gw, "tokenizer.ggml.eog_token_ids", eog_ids, 3ULL);
    km_gw_kv_str (&gw, "tokenizer.chat_template", KM_CHAT_TEMPLATE_XTML);

    if (!gw.failed && gw.buf) memcpy(gw.buf + n_kv_pos, &gw.n_kv, 8);

    int n_threads = opts->n_threads > 0 ? opts->n_threads : 16;
    if (eff_warm_q == T_IQ3_XXS || warm_q == KIMI_EXP_DUAL_E8) km_iq3xxs_tables_init();
    if (eff_warm_q == KIMI_EXP_DUAL_E8) (void)km_e8_get_lut();
    tpool *pool = tpool_create(n_threads);

    km_st_shard cur_sh = {0};
    km_st_shard dsp_sh = {0};
#if !defined(_WIN32)
    cur_sh.fd = -1;
    dsp_sh.fd = -1;
#endif
    bool ok = !gw.failed && gw.buf != NULL;
    if (ok && dsp_layers > 0 && dspark_dir) {
        ok = km_st_open(&dsp_sh, dspark_dir, "model.safetensors", NULL, NULL);
    }

    uint8_t zero_pad[4096];
    memset(zero_pad, 0, sizeof(zero_pad));
    uint64_t total_written_bytes = 0ULL;
    uint64_t first_cold_abs = 0ULL;
    bool saw_any_cold = false;

    if (!use_cold_rans) {
        // Fixed-offset single-pass shard-grouped multi-FD writer:
        // Opens every upstream safetensors shard AT MOST ONCE (writing both Zone-1 spine
        // and Zone-2 4K-aligned cold bundle tensors from that shard in one pass) and
        // atomically finalizes each completed output GGUF shard immediately!
        uint64_t *part_dstart = (uint64_t *)calloc((size_t)n_parts, sizeof(uint64_t));
        uint64_t *part_fsize  = (uint64_t *)calloc((size_t)n_parts, sizeof(uint64_t));
        uint64_t *part_sids   = (uint64_t *)calloc((size_t)n_parts, sizeof(uint64_t));
        size_t   *part_sidpos = (size_t *)calloc((size_t)n_parts, sizeof(size_t));
        int      *part_rem    = (int *)calloc((size_t)n_parts, sizeof(int));
        bool     *part_done   = (bool *)calloc((size_t)n_parts, sizeof(bool));
        FILE    **part_fps    = (FILE **)calloc((size_t)n_parts, sizeof(FILE *));
        int      *t_part      = (int *)calloc((size_t)plan.n, sizeof(int));
        int      *order       = (int *)calloc((size_t)plan.n, sizeof(int));
        bool     *scheduled   = (bool *)calloc((size_t)plan.n, sizeof(bool));

        if (!part_dstart || !part_fsize || !part_sids || !part_sidpos || !part_rem ||
            !part_done || !part_fps || !t_part || !order || !scheduled) {
            ok = false;
        }

        for (int pi = 0; ok && pi < n_parts; pi++) {
            int t0 = part_t0[pi], t1 = part_t1[pi];
            part_rem[pi] = t1 - t0;
            for (int i = t0; i < t1; i++) t_part[i] = pi;

            km_gw pgw = {0};
            if (pi == 0) {
                pgw = gw;
                memset(&gw, 0, sizeof(gw));
                part_sidpos[0] = p0_sid_pos;
            } else {
                km_gw_u32(&pgw, 0x46554747u);
                km_gw_u32(&pgw, 3u);
                km_gw_u64(&pgw, (uint64_t)(t1 - t0));
                size_t p_nkv_pos = pgw.pos;
                km_gw_u64(&pgw, 0ULL);
                km_gw_kv_str(&pgw, "general.architecture", "kimi");
                km_gw_kv_u32(&pgw, "general.alignment", 32u);
                km_gw_kv_u16(&pgw, "split.no", (uint16_t)pi);
                km_gw_kv_u16(&pgw, "split.count", (uint16_t)n_parts);
                km_gw_kv_i32(&pgw, "split.tensors.count", (int32_t)plan.n);
                km_gw_kv_u64(&pgw, "split.shard_id", 0ULL);
                part_sidpos[pi] = pgw.pos - 8u;
                if (!pgw.failed && pgw.buf) memcpy(pgw.buf + p_nkv_pos, &pgw.n_kv, 8);
            }
            part_sids[pi] = 0x5348415244494431ULL ^ ((uint64_t)(uint32_t)pi * 0x9e3779b97f4a7c15ULL);

            uint64_t dir_bytes = 0;
            for (int i = t0; i < t1; i++) {
                const km_out_tensor *t = &plan.list[i];
                dir_bytes += 8ULL + strlen(t->name) + 4ULL + (uint64_t)t->n_dims * 8ULL + 4ULL + 8ULL;
            }
            uint64_t data_start = (pgw.pos + dir_bytes + 31ULL) & ~31ULL;
            uint64_t cur_off = 0ULL;
            for (int i = t0; i < t1; i++) {
                km_out_tensor *t = &plan.list[i];
                if (t->align_4k) {
                    uint64_t abs_p = (data_start + cur_off + 4095ULL) & ~4095ULL;
                    cur_off = abs_p - data_start;
                    if (!saw_any_cold) { first_cold_abs = abs_p; saw_any_cold = true; }
                } else {
                    cur_off = (cur_off + 31ULL) & ~31ULL;
                }
                t->offset = cur_off;
                cur_off += t->nbytes;
            }
            part_dstart[pi] = data_start;
            part_fsize[pi]  = data_start + cur_off;
            total_written_bytes += part_fsize[pi];

            for (int i = t0; i < t1; i++) {
                km_out_tensor *t = &plan.list[i];
                km_gw_str(&pgw, t->name);
                km_gw_u32(&pgw, (uint32_t)t->n_dims);
                t->dir_ne0_pos = pgw.pos;
                for (int d = 0; d < t->n_dims; d++) km_gw_u64(&pgw, t->ne[d]);
                km_gw_u32(&pgw, (uint32_t)t->type);
                t->dir_off_pos = pgw.pos;
                km_gw_u64(&pgw, t->offset);
            }
            while (!pgw.failed && pgw.pos < data_start) km_gw_u8(&pgw, 0u);
            if (pgw.failed || !pgw.buf) {
                free(pgw.buf);
                ok = false;
                break;
            }

            char part_out[1152], tmp_out[1200];
            if (n_parts == 1)
                snprintf(part_out, sizeof(part_out), "%s", opts->out_path);
            else
                snprintf(part_out, sizeof(part_out), "%s-%05d-of-%05d.gguf", out_stem, pi + 1, n_parts);
            snprintf(tmp_out, sizeof(tmp_out), "%s.tmp", part_out);

            part_fps[pi] = plat_fopen(tmp_out, "wb");
            if (!part_fps[pi]) {
                fprintf(stderr, "error: derive(kimi): cannot open %s for writing\n", tmp_out);
                free(pgw.buf);
                ok = false;
                break;
            }
            ok = fwrite(pgw.buf, 1, pgw.pos, part_fps[pi]) == pgw.pos;
            free(pgw.buf);
#if !defined(_WIN32)
            if (ok && ftruncate(fileno(part_fps[pi]), (off_t)part_fsize[pi]) != 0) ok = false;
#endif
        }
        if (ok && part_fps && part_fps[0] && saw_any_cold) {
            if (km_fseek64(part_fps[0], cold_off_pos) != 0 ||
                fwrite(&first_cold_abs, 8, 1, part_fps[0]) != 1)
                ok = false;
        }

        // Build single-pass execution schedule grouped by upstream safetensors shard
        int n_ord = 0;
        if (ok) {
            for (int ti = 0; ti < plan.n; ti++) {
                if (plan.list[ti].kind == KM_SRC_DSPARK_NORM || plan.list[ti].kind == KM_SRC_DSPARK_2D) {
                    order[n_ord++] = ti;
                    scheduled[ti] = true;
                }
            }
            for (int ti = 0; ti < plan.n; ti++) {
                if (scheduled[ti]) continue;
                char lk_a[256];
                const km_out_tensor *ta = &plan.list[ti];
                if (ta->kind == KM_SRC_HOT_GATE_UP || ta->kind == KM_SRC_HOT_DOWN || ta->kind == KM_SRC_COLD_BUNDLE) {
                    snprintf(lk_a, sizeof(lk_a), "%s.experts.0.w1.weight_packed", ta->st_key);
                    if (weight_map && !jv_get(weight_map, lk_a))
                        snprintf(lk_a, sizeof(lk_a), "%s.experts.0.w1.weight", ta->st_key);
                } else {
                    snprintf(lk_a, sizeof(lk_a), "%s", ta->st_key);
                }
                const char *sh_a = km_index_shard_for(weight_map, lk_a);
                order[n_ord++] = ti;
                scheduled[ti] = true;
                for (int tj = ti + 1; tj < plan.n; tj++) {
                    if (scheduled[tj]) continue;
                    char lk_b[256];
                    const km_out_tensor *tb = &plan.list[tj];
                    if (tb->kind == KM_SRC_HOT_GATE_UP || tb->kind == KM_SRC_HOT_DOWN || tb->kind == KM_SRC_COLD_BUNDLE) {
                        snprintf(lk_b, sizeof(lk_b), "%s.experts.0.w1.weight_packed", tb->st_key);
                        if (weight_map && !jv_get(weight_map, lk_b))
                            snprintf(lk_b, sizeof(lk_b), "%s.experts.0.w1.weight", tb->st_key);
                    } else {
                        snprintf(lk_b, sizeof(lk_b), "%s", tb->st_key);
                    }
                    const char *sh_b = km_index_shard_for(weight_map, lk_b);
                    if (sh_a && sh_b && !strcmp(sh_a, sh_b)) {
                        order[n_ord++] = tj;
                        scheduled[tj] = true;
                    }
                }
            }
        }

        for (int oi = 0; ok && oi < n_ord; oi++) {
            int ti = order[oi];
            km_out_tensor *t = &plan.list[ti];
            int pi = t_part[ti];
            FILE *fp = part_fps[pi];
            uint64_t target_abs = part_dstart[pi] + t->offset;
            if (km_fseek64(fp, target_abs) != 0) { ok = false; break; }

            if (t->kind == KM_SRC_DSPARK_NORM || t->kind == KM_SRC_DSPARK_2D) {
                const km_st_entry *se = km_st_find(&dsp_sh, t->st_key);
                const uint8_t *raw = km_st_ptr(&dsp_sh, se);
                if (!se || !raw) {
                    fprintf(stderr, "error: derive(kimi): missing DSpark tensor '%s'\n", t->st_key);
                    ok = false; break;
                }
                uint8_t *out_buf = (uint8_t *)malloc((size_t)t->nbytes);
                if (!out_buf) { ok = false; break; }
                if (t->kind == KM_SRC_DSPARK_NORM) {
                    km_read_elem_as_f32(raw, se->dtype, (size_t)t->ne[0], (float *)out_buf);
                } else {
                    km_q2d_ctx qc = {
                        .raw = raw, .st_dtype = se->dtype, .qtype = t->type,
                        .n_in = (int)t->ne[0], .n_out = (int)t->ne[1],
                        .dst_row_bytes = ggml_row_size(t->type, (int64_t)t->ne[0]),
                        .dst = out_buf, .failed = 0
                    };
                    tpool_run(pool, km_q2d_worker, &qc, qc.n_out);
                    if (atomic_load_explicit(&qc.failed, memory_order_relaxed)) ok = false;
                }
                if (ok) {
                    part_sids[pi] ^= km_hash_chunk64(out_buf, (size_t)t->nbytes, target_abs);
                    ok = fwrite(out_buf, 1, (size_t)t->nbytes, fp) == (size_t)t->nbytes;
                }
                free(out_buf);
            } else {
                char lookup_key[256];
                if (t->kind == KM_SRC_HOT_GATE_UP || t->kind == KM_SRC_HOT_DOWN || t->kind == KM_SRC_COLD_BUNDLE) {
                    snprintf(lookup_key, sizeof(lookup_key), "%s.experts.0.w1.weight_packed", t->st_key);
                    if (weight_map && !jv_get(weight_map, lookup_key))
                        snprintf(lookup_key, sizeof(lookup_key), "%s.experts.0.w1.weight", t->st_key);
                } else {
                    snprintf(lookup_key, sizeof(lookup_key), "%s", t->st_key);
                }
                const char *shard_rel = km_index_shard_for(weight_map, lookup_key);
                if (!km_ensure_shard(&cur_sh, opts->src_path, shard_rel, stream_repo, scratch_dir)) {
                    ok = false; break;
                }

                if (t->kind == KM_SRC_COLD_BUNDLE) {
                    int n_cold_tot = (int)t->ne[1];
                    int batch_cap = 64;
                    if (batch_cap > n_cold_tot) batch_cap = n_cold_tot;
                    uint8_t *batch_buf = (uint8_t *)malloc((size_t)(batch_cap > 0 ? batch_cap : 1) * (size_t)cold_stride);
                    if (!batch_buf) { ok = false; break; }
                    km_dual_e8_gptq_plan gp_in = {0}, gp_ff = {0};
                    if (!km_prepare_layer_e8_gptq(&cur_sh, t->st_key, t->layer_out, exp_in, n_ff_exp,
                                                  eff_warm_q, &cprof, &gp_in, &gp_ff)) {
                        free(batch_buf);
                        ok = false;
                        break;
                    }
                    for (int b0 = 0; ok && b0 < n_cold_tot; b0 += batch_cap) {
                        int bc = n_cold_tot - b0;
                        if (bc > batch_cap) bc = batch_cap;
                        km_cold_exp_ctx cc = {
                            .sh = &cur_sh,
                            .layer_prefix = t->st_key,
                            .perm_layer = &perm_all[t->layer_out * n_expert],
                            .tail_p0_layer = cprof.tail_p0 ? &cprof.tail_p0[t->layer_out * n_expert] : NULL,
                            .gptq_in = gp_in.has_aniso ? &gp_in : NULL,
                            .gptq_ff = gp_ff.has_aniso ? &gp_ff : NULL,
                            .hot_count = (int)hot_arr[t->layer_out],
                            .batch_start = b0,
                            .exp_in = exp_in,
                            .n_ff_exp = n_ff_exp,
                            .cold_qtype = eff_warm_q,
                            .use_rans = false,
                            .w1_bytes = cold_w1_b,
                            .w3_bytes = cold_w3_b,
                            .w2_bytes = cold_w2_b,
                            .stride = cold_stride,
                            .dst_bundle = batch_buf,
                            .comp_sizes_4k = NULL,
                            .failed = 0
                        };
                        tpool_run(pool, km_cold_exp_worker, &cc, bc);
                        if (atomic_load_explicit(&cc.failed, memory_order_relaxed)) { ok = false; break; }
                        size_t wb = (size_t)bc * (size_t)cold_stride;
                        part_sids[pi] ^= km_hash_chunk64(batch_buf, wb, target_abs + (uint64_t)b0 * cold_stride);
                        if (fwrite(batch_buf, 1, wb, fp) != wb) { ok = false; break; }
                    }
                    km_dual_e8_gptq_plan_free(&gp_in);
                    km_dual_e8_gptq_plan_free(&gp_ff);
                    free(batch_buf);
                } else {
                    uint8_t *out_buf = (uint8_t *)malloc((size_t)(t->nbytes > 0 ? t->nbytes : 1));
                    if (!out_buf) { ok = false; break; }
                    if (t->kind == KM_SRC_NORM_F32 || t->kind == KM_SRC_ALOG_SLICE) {
                        const km_st_entry *se = km_st_find(&cur_sh, t->st_key);
                        const uint8_t *raw = km_st_ptr(&cur_sh, se);
                        if (!se || !raw) { free(out_buf); ok = false; break; }
                        km_read_elem_as_f32(raw, se->dtype, (size_t)t->ne[0], (float *)out_buf);
                    } else if (t->kind == KM_SRC_CONV1D) {
                        const km_st_entry *se = km_st_find(&cur_sh, t->st_key);
                        const uint8_t *raw = km_st_ptr(&cur_sh, se);
                        if (!se || !raw) { free(out_buf); ok = false; break; }
                        km_read_elem_as_f32(raw, se->dtype, (size_t)(t->ne[0] * t->ne[1]), (float *)out_buf);
                    } else if (t->kind == KM_SRC_PROJ_2D) {
                        const km_st_entry *se = km_st_find(&cur_sh, t->st_key);
                        if (!se && !strcmp(t->name, "output.weight")) {
                            char emb_k[192];
                            snprintf(emb_k, sizeof(emb_k), "%s.embed_tokens.weight", lm_prefix);
                            se = km_st_find(&cur_sh, emb_k);
                        }
                        const uint8_t *raw = km_st_ptr(&cur_sh, se);
                        if (!se || !raw) { free(out_buf); ok = false; break; }
                        km_q2d_ctx qc = {
                            .raw = raw, .st_dtype = se->dtype, .qtype = t->type,
                            .n_in = (int)t->ne[0], .n_out = (int)t->ne[1],
                            .dst_row_bytes = ggml_row_size(t->type, (int64_t)t->ne[0]),
                            .dst = out_buf, .failed = 0
                        };
                        tpool_run(pool, km_q2d_worker, &qc, qc.n_out);
                        if (atomic_load_explicit(&qc.failed, memory_order_relaxed)) ok = false;
                    } else if (t->kind == KM_SRC_HOT_GATE_UP || t->kind == KM_SRC_HOT_DOWN) {
                        int nh = (int)t->ne[2];
                        const uint16_t *pl = &perm_all[t->layer_out * n_expert];
                        for (int hi = 0; hi < nh; hi++) {
                            int orig_e = (int)pl[hi];
                            if (t->kind == KM_SRC_HOT_GATE_UP) {
                                size_t slice_half = ggml_row_size(t->type, (int64_t)exp_in) * (size_t)n_ff_exp;
                                uint8_t *base = out_buf + (size_t)hi * 2u * slice_half;
                                if (!km_encode_one_expert_mat(&cur_sh, t->st_key, orig_e, "w1",
                                                              n_ff_exp, exp_in, t->type, base) ||
                                    !km_encode_one_expert_mat(&cur_sh, t->st_key, orig_e, "w3",
                                                              n_ff_exp, exp_in, t->type, base + slice_half)) {
                                    ok = false; break;
                                }
                            } else {
                                size_t dn_slice = ggml_row_size(t->type, (int64_t)n_ff_exp) * (size_t)exp_in;
                                uint8_t *base = out_buf + (size_t)hi * dn_slice;
                                if (!km_encode_one_expert_mat(&cur_sh, t->st_key, orig_e, "w2",
                                                              exp_in, n_ff_exp, t->type, base)) {
                                    ok = false; break;
                                }
                            }
                        }
                    }
                    if (ok) {
                        part_sids[pi] ^= km_hash_chunk64(out_buf, (size_t)t->nbytes, target_abs);
                        ok = fwrite(out_buf, 1, (size_t)t->nbytes, fp) == (size_t)t->nbytes;
                    }
                    free(out_buf);
                }
            }

            if (ok && --part_rem[pi] == 0) {
                uint64_t final_sid = part_sids[pi] ? part_sids[pi] : 1ULL;
                bool write_ok = (km_fseek64(fp, (uint64_t)part_sidpos[pi]) == 0 &&
                                 fwrite(&final_sid, 8, 1, fp) == 1 &&
                                 fflush(fp) == 0);
                bool close_ok = (fclose(fp) == 0);
                part_fps[pi] = NULL;
                if (!write_ok || !close_ok) {
                    ok = false;
                    break;
                }
                // Finalize completed cold shards immediately when n_parts > 1 so uploaders can stream!
                if (n_parts > 1 && pi > 0) {
                    char part_out[1152], tmp_out[1200];
                    snprintf(part_out, sizeof(part_out), "%s-%05d-of-%05d.gguf", out_stem, pi + 1, n_parts);
                    snprintf(tmp_out, sizeof(tmp_out), "%s.tmp", part_out);
                    if (!plat_replace_file(tmp_out, part_out)) { ok = false; break; }
                    part_done[pi] = true;
                    fprintf(stderr, "derive(kimi): finalized shard %d/%d -> %s (%.2f GiB)\n",
                            pi + 1, n_parts, part_out, (double)part_fsize[pi] / 1073741824.0);
                }
            }
            if ((oi + 1) % 32 == 0 || oi + 1 == n_ord) {
                fprintf(stderr, "derive(kimi): wrote %d/%d tensors [latest part %d/%d]\n",
                        oi + 1, n_ord, pi + 1, n_parts);
            }
        }

        if (part_fps) {
            for (int pi = 0; pi < n_parts; pi++) {
                if (part_fps[pi]) {
                    if (fclose(part_fps[pi]) != 0) ok = false;
                }
            }
        }
        if (ok) {
            for (int pi = 0; pi < n_parts; pi++) {
                if (part_done && part_done[pi]) continue;
                char part_out[1152], tmp_out[1200];
                if (n_parts == 1)
                    snprintf(part_out, sizeof(part_out), "%s", opts->out_path);
                else
                    snprintf(part_out, sizeof(part_out), "%s-%05d-of-%05d.gguf", out_stem, pi + 1, n_parts);
                snprintf(tmp_out, sizeof(tmp_out), "%s.tmp", part_out);
                if (!plat_replace_file(tmp_out, part_out)) { ok = false; break; }
                part_done[pi] = true;
            }
        }
        free(part_dstart); free(part_fsize); free(part_sids); free(part_sidpos);
        free(part_rem); free(part_done); free(part_fps); free(t_part); free(order); free(scheduled);
    } else for (int pi = 0; ok && pi < n_parts; pi++) {
        int t0 = part_t0[pi];
        int t1 = part_t1[pi];
        km_gw pgw = {0};
        size_t cur_sid_pos = 0u;
        uint64_t cur_sid = 0x5348415244494432ULL ^ ((uint64_t)(uint32_t)pi * 0x9e3779b97f4a7c15ULL);
        if (pi == 0) {
            pgw = gw;
            memset(&gw, 0, sizeof(gw));
            cur_sid_pos = p0_sid_pos;
        } else {
            km_gw_u32(&pgw, 0x46554747u);
            km_gw_u32(&pgw, 3u);
            km_gw_u64(&pgw, (uint64_t)(t1 - t0));
            size_t p_nkv_pos = pgw.pos;
            km_gw_u64(&pgw, 0ULL);
            km_gw_kv_str(&pgw, "general.architecture", "kimi");
            km_gw_kv_u32(&pgw, "general.alignment", 32u);
            km_gw_kv_u16(&pgw, "split.no", (uint16_t)pi);
            km_gw_kv_u16(&pgw, "split.count", (uint16_t)n_parts);
            km_gw_kv_i32(&pgw, "split.tensors.count", (int32_t)plan.n);
            km_gw_kv_u64(&pgw, "split.shard_id", 0ULL);
            cur_sid_pos = pgw.pos - 8u;
            if (!pgw.failed && pgw.buf) memcpy(pgw.buf + p_nkv_pos, &pgw.n_kv, 8);
        }

        uint64_t dir_bytes = 0;
        for (int i = t0; i < t1; i++) {
            const km_out_tensor *t = &plan.list[i];
            dir_bytes += 8ULL + strlen(t->name) + 4ULL + (uint64_t)t->n_dims * 8ULL + 4ULL + 8ULL;
        }
        uint64_t data_start = (pgw.pos + dir_bytes + 31ULL) & ~31ULL;
        uint64_t cur_off = 0ULL;
        uint64_t part_cold_abs = 0ULL;
        bool part_saw_cold = false;

        for (int i = t0; i < t1; i++) {
            km_out_tensor *t = &plan.list[i];
            if (t->align_4k) {
                uint64_t abs_p = (data_start + cur_off + 4095ULL) & ~4095ULL;
                cur_off = abs_p - data_start;
                if (!part_saw_cold) { part_cold_abs = abs_p; part_saw_cold = true; }
                if (!saw_any_cold)  { first_cold_abs = abs_p; saw_any_cold = true; }
            } else {
                cur_off = (cur_off + 31ULL) & ~31ULL;
            }
            t->offset = cur_off;
            cur_off += t->nbytes;
        }
        if (pi == 0 && !pgw.failed && pgw.buf) memcpy(pgw.buf + cold_off_pos, &part_cold_abs, 8);

        for (int i = t0; i < t1; i++) {
            km_out_tensor *t = &plan.list[i];
            km_gw_str(&pgw, t->name);
            km_gw_u32(&pgw, (uint32_t)t->n_dims);
            t->dir_ne0_pos = pgw.pos;
            for (int d = 0; d < t->n_dims; d++) km_gw_u64(&pgw, t->ne[d]);
            km_gw_u32(&pgw, (uint32_t)t->type);
            t->dir_off_pos = pgw.pos;
            km_gw_u64(&pgw, t->offset);
        }
        while (!pgw.failed && pgw.pos < data_start) km_gw_u8(&pgw, 0u);
        if (pgw.failed || !pgw.buf) {
            free(pgw.buf);
            ok = false;
            break;
        }

        char part_out[1152], tmp_out[1200];
        if (n_parts == 1)
            snprintf(part_out, sizeof(part_out), "%s", opts->out_path);
        else
            snprintf(part_out, sizeof(part_out), "%s-%05d-of-%05d.gguf", out_stem, pi + 1, n_parts);
        snprintf(tmp_out, sizeof(tmp_out), "%s.tmp", part_out);

        FILE *fp = plat_fopen(tmp_out, "wb");
        if (!fp) {
            fprintf(stderr, "error: derive(kimi): cannot open %s for writing\n", tmp_out);
            free(pgw.buf);
            ok = false;
            break;
        }
        ok = fwrite(pgw.buf, 1, pgw.pos, fp) == pgw.pos;
        uint64_t file_pos = (uint64_t)pgw.pos;
        free(pgw.buf);

        for (int ti = t0; ok && ti < t1; ti++) {
            km_out_tensor *t = &plan.list[ti];
            uint64_t target_abs = t->align_4k
                                ? ((file_pos + 4095ULL) & ~4095ULL)
                                : (data_start + t->offset);
            while (file_pos < target_abs) {
                uint64_t gap = target_abs - file_pos;
                size_t chunk = gap > sizeof(zero_pad) ? sizeof(zero_pad) : (size_t)gap;
                if (fwrite(zero_pad, 1, chunk, fp) != chunk) { ok = false; break; }
                file_pos += (uint64_t)chunk;
            }
            if (!ok) break;
            if (t->align_4k) t->offset = target_abs - data_start;

            if (t->kind == KM_SRC_DSPARK_NORM || t->kind == KM_SRC_DSPARK_2D) {
                const km_st_entry *se = km_st_find(&dsp_sh, t->st_key);
                const uint8_t *raw = km_st_ptr(&dsp_sh, se);
                if (!se || !raw) {
                    fprintf(stderr, "error: derive(kimi): missing DSpark tensor '%s'\n", t->st_key);
                    ok = false; break;
                }
                uint8_t *out_buf = (uint8_t *)malloc((size_t)t->nbytes);
                if (!out_buf) { ok = false; break; }
                if (t->kind == KM_SRC_DSPARK_NORM) {
                    km_read_elem_as_f32(raw, se->dtype, (size_t)t->ne[0], (float *)out_buf);
                } else {
                    km_q2d_ctx qc = {
                        .raw = raw, .st_dtype = se->dtype, .qtype = t->type,
                        .n_in = (int)t->ne[0], .n_out = (int)t->ne[1],
                        .dst_row_bytes = ggml_row_size(t->type, (int64_t)t->ne[0]),
                        .dst = out_buf, .failed = 0
                    };
                    tpool_run(pool, km_q2d_worker, &qc, qc.n_out);
                    if (atomic_load_explicit(&qc.failed, memory_order_relaxed)) ok = false;
                }
                if (ok) {
                    cur_sid ^= km_hash_chunk64(out_buf, (size_t)t->nbytes, file_pos);
                    ok = fwrite(out_buf, 1, (size_t)t->nbytes, fp) == (size_t)t->nbytes;
                    file_pos += t->nbytes;
                }
                free(out_buf);
                continue;
            }

            char lookup_key[256];
            if (t->kind == KM_SRC_HOT_GATE_UP || t->kind == KM_SRC_HOT_DOWN || t->kind == KM_SRC_COLD_BUNDLE) {
                snprintf(lookup_key, sizeof(lookup_key), "%s.experts.0.w1.weight_packed", t->st_key);
                if (weight_map && !jv_get(weight_map, lookup_key))
                    snprintf(lookup_key, sizeof(lookup_key), "%s.experts.0.w1.weight", t->st_key);
            } else {
                snprintf(lookup_key, sizeof(lookup_key), "%s", t->st_key);
            }
            const char *shard_rel = km_index_shard_for(weight_map, lookup_key);
            if (!km_ensure_shard(&cur_sh, opts->src_path, shard_rel, stream_repo, scratch_dir)) {
                ok = false; break;
            }

            if (t->kind == KM_SRC_COLD_BUNDLE) {
                int n_cold_tot = use_cold_rans ? (n_expert - (int)hot_arr[t->layer_out]) : (int)t->ne[1];
                int batch_cap = 64;
                if (batch_cap > n_cold_tot) batch_cap = n_cold_tot;
                uint8_t *batch_buf = (uint8_t *)malloc((size_t)(batch_cap > 0 ? batch_cap : 1) * (size_t)cold_stride);
                size_t  *csizes = (size_t *)calloc((size_t)(batch_cap > 0 ? batch_cap : 1), sizeof(size_t));
                if (!batch_buf || !csizes) { free(batch_buf); free(csizes); ok = false; break; }

                uint64_t layer_written = 0ULL;
                uint32_t *loffs = (use_cold_rans && cold_offs_4k)
                                ? &cold_offs_4k[(size_t)t->layer_out * (size_t)(n_expert + 1)]
                                : NULL;
                if (loffs) loffs[0] = 0u;
                km_dual_e8_gptq_plan gp_in = {0}, gp_ff = {0};
                if (!km_prepare_layer_e8_gptq(&cur_sh, t->st_key, t->layer_out, exp_in, n_ff_exp,
                                              eff_warm_q, &cprof, &gp_in, &gp_ff)) {
                    free(batch_buf);
                    free(csizes);
                    ok = false;
                    break;
                }

                for (int b0 = 0; ok && b0 < n_cold_tot; b0 += batch_cap) {
                    int bc = n_cold_tot - b0;
                    if (bc > batch_cap) bc = batch_cap;
                    km_cold_exp_ctx cc = {
                        .sh = &cur_sh,
                        .layer_prefix = t->st_key,
                        .perm_layer = &perm_all[t->layer_out * n_expert],
                        .tail_p0_layer = cprof.tail_p0 ? &cprof.tail_p0[t->layer_out * n_expert] : NULL,
                        .gptq_in = gp_in.has_aniso ? &gp_in : NULL,
                        .gptq_ff = gp_ff.has_aniso ? &gp_ff : NULL,
                        .hot_count = (int)hot_arr[t->layer_out],
                        .batch_start = b0,
                        .exp_in = exp_in,
                        .n_ff_exp = n_ff_exp,
                        .cold_qtype = eff_warm_q,
                        .use_rans = use_cold_rans,
                        .w1_bytes = cold_w1_b,
                        .w3_bytes = cold_w3_b,
                        .w2_bytes = cold_w2_b,
                        .stride = cold_stride,
                        .dst_bundle = batch_buf,
                        .comp_sizes_4k = csizes,
                        .failed = 0
                    };
                    tpool_run(pool, km_cold_exp_worker, &cc, bc);
                    if (atomic_load_explicit(&cc.failed, memory_order_relaxed)) { ok = false; break; }

                    if (use_cold_rans) {
                        for (int bi = 0; bi < bc; bi++) {
                            size_t cb = csizes[bi];
                            cur_sid ^= km_hash_chunk64(batch_buf + (uint64_t)bi * cold_stride, cb, file_pos);
                            if (fwrite(batch_buf + (uint64_t)bi * cold_stride, 1, cb, fp) != cb) {
                                ok = false; break;
                            }
                            file_pos += (uint64_t)cb;
                            layer_written += (uint64_t)cb;
                            if (loffs) loffs[b0 + bi + 1] = (uint32_t)(layer_written >> 12);
                        }
                    } else {
                        size_t wb = (size_t)bc * (size_t)cold_stride;
                        cur_sid ^= km_hash_chunk64(batch_buf, wb, file_pos);
                        if (fwrite(batch_buf, 1, wb, fp) != wb) { ok = false; break; }
                        file_pos += (uint64_t)wb;
                        layer_written += (uint64_t)wb;
                    }
                }
                km_dual_e8_gptq_plan_free(&gp_in);
                km_dual_e8_gptq_plan_free(&gp_ff);
                if (ok && use_cold_rans) {
                    t->ne[0]  = 1024ULL;
                    t->ne[1]  = layer_written / 4096ULL;
                    t->nbytes = layer_written;
                }
                free(batch_buf);
                free(csizes);
                if ((ti + 1) % 32 == 0 || ti + 1 == t1 || ti + 1 == plan.n) {
                    fprintf(stderr, "derive(kimi): wrote %d/%d tensors [part %d/%d %.2f GiB]\n",
                            ti + 1, plan.n, pi + 1, n_parts, (double)file_pos / 1073741824.0);
                }
                continue;
            }

            uint8_t *out_buf = (uint8_t *)malloc((size_t)(t->nbytes > 0 ? t->nbytes : 1));
            if (!out_buf) { ok = false; break; }

            if (t->kind == KM_SRC_NORM_F32 || t->kind == KM_SRC_ALOG_SLICE) {
                const km_st_entry *se = km_st_find(&cur_sh, t->st_key);
                const uint8_t *raw = km_st_ptr(&cur_sh, se);
                if (!se || !raw) {
                    fprintf(stderr, "error: derive(kimi): missing '%s' in %s\n", t->st_key, shard_rel);
                    free(out_buf); ok = false; break;
                }
                km_read_elem_as_f32(raw, se->dtype, (size_t)t->ne[0], (float *)out_buf);
            } else if (t->kind == KM_SRC_CONV1D) {
                const km_st_entry *se = km_st_find(&cur_sh, t->st_key);
                const uint8_t *raw = km_st_ptr(&cur_sh, se);
                if (!se || !raw) {
                    fprintf(stderr, "error: derive(kimi): missing conv '%s'\n", t->st_key);
                    free(out_buf); ok = false; break;
                }
                size_t tot = (size_t)(t->ne[0] * t->ne[1]);
                km_read_elem_as_f32(raw, se->dtype, tot, (float *)out_buf);
            } else if (t->kind == KM_SRC_PROJ_2D) {
                const km_st_entry *se = km_st_find(&cur_sh, t->st_key);
                if (!se && !strcmp(t->name, "output.weight")) {
                    char emb_k[192];
                    snprintf(emb_k, sizeof(emb_k), "%s.embed_tokens.weight", lm_prefix);
                    se = km_st_find(&cur_sh, emb_k);
                }
                const uint8_t *raw = km_st_ptr(&cur_sh, se);
                if (!se || !raw) {
                    fprintf(stderr, "error: derive(kimi): missing 2D tensor '%s' in %s\n",
                            t->st_key, shard_rel);
                    free(out_buf); ok = false; break;
                }
                km_q2d_ctx qc = {
                    .raw = raw, .st_dtype = se->dtype, .qtype = t->type,
                    .n_in = (int)t->ne[0], .n_out = (int)t->ne[1],
                    .dst_row_bytes = ggml_row_size(t->type, (int64_t)t->ne[0]),
                    .dst = out_buf, .failed = 0
                };
                tpool_run(pool, km_q2d_worker, &qc, qc.n_out);
                if (atomic_load_explicit(&qc.failed, memory_order_relaxed)) ok = false;
            } else if (t->kind == KM_SRC_HOT_GATE_UP || t->kind == KM_SRC_HOT_DOWN) {
                int nh = (int)t->ne[2];
                const uint16_t *pl = &perm_all[t->layer_out * n_expert];
                for (int hi = 0; hi < nh; hi++) {
                    int orig_e = (int)pl[hi];
                    if (t->kind == KM_SRC_HOT_GATE_UP) {
                        size_t slice_half = ggml_row_size(t->type, (int64_t)exp_in) * (size_t)n_ff_exp;
                        uint8_t *base = out_buf + (size_t)hi * 2u * slice_half;
                        if (!km_encode_one_expert_mat(&cur_sh, t->st_key, orig_e, "w1",
                                                      n_ff_exp, exp_in, t->type, base) ||
                            !km_encode_one_expert_mat(&cur_sh, t->st_key, orig_e, "w3",
                                                      n_ff_exp, exp_in, t->type, base + slice_half)) {
                            ok = false; break;
                        }
                    } else {
                        size_t dn_slice = ggml_row_size(t->type, (int64_t)n_ff_exp) * (size_t)exp_in;
                        uint8_t *base = out_buf + (size_t)hi * dn_slice;
                        if (!km_encode_one_expert_mat(&cur_sh, t->st_key, orig_e, "w2",
                                                      exp_in, n_ff_exp, t->type, base)) {
                            ok = false; break;
                        }
                    }
                }
            }

            if (ok) {
                cur_sid ^= km_hash_chunk64(out_buf, (size_t)t->nbytes, file_pos);
                ok = fwrite(out_buf, 1, (size_t)t->nbytes, fp) == (size_t)t->nbytes;
                file_pos += t->nbytes;
            }
            free(out_buf);
            if ((ti + 1) % 32 == 0 || ti + 1 == t1 || ti + 1 == plan.n) {
                fprintf(stderr, "derive(kimi): wrote %d/%d tensors [part %d/%d %.2f GiB]\n",
                        ti + 1, plan.n, pi + 1, n_parts, (double)file_pos / 1073741824.0);
            }
        }

        // Patch variable-length 4K-aligned tensor descriptors inside this part's header
        if (ok && use_cold_rans) {
            if (pi == 0) {
                uint64_t patched_cold_abs = 0ULL;
                for (int i = t0; i < t1; i++) {
                    if (plan.list[i].align_4k) {
                        patched_cold_abs = data_start + plan.list[i].offset;
                        break;
                    }
                }
                if (km_fseek64(fp, cold_off_pos) != 0 ||
                    fwrite(&patched_cold_abs, 8, 1, fp) != 1)
                    ok = false;
            }
            for (int i = t0; ok && i < t1; i++) {
                const km_out_tensor *t = &plan.list[i];
                if (t->kind != KM_SRC_COLD_BUNDLE) continue;
                if (km_fseek64(fp, t->dir_ne0_pos) != 0 ||
                    fwrite(&t->ne[0], 8, 1, fp) != 1 ||
                    fwrite(&t->ne[1], 8, 1, fp) != 1 ||
                    km_fseek64(fp, t->dir_off_pos) != 0 ||
                    fwrite(&t->offset, 8, 1, fp) != 1) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            uint64_t final_sid = cur_sid ? cur_sid : 1ULL;
            if (km_fseek64(fp, (uint64_t)cur_sid_pos) != 0 ||
                fwrite(&final_sid, 8, 1, fp) != 1)
                ok = false;
        }
        total_written_bytes += file_pos;
        if (fclose(fp) != 0) ok = false;
    }
    free(gw.buf);

    // Patch global cold_offs_4k & first_cold_abs into Part 0 after all parts finish (rANS path)
    if (ok && use_cold_rans) {
        char p0_tmp[1200];
        if (n_parts == 1)
            snprintf(p0_tmp, sizeof(p0_tmp), "%s.tmp", opts->out_path);
        else
            snprintf(p0_tmp, sizeof(p0_tmp), "%s-00001-of-%05d.gguf.tmp", out_stem, n_parts);
        FILE *fp0 = plat_fopen(p0_tmp, "r+b");
        if (!fp0) {
            ok = false;
        } else {
            if (saw_any_cold) {
                if (km_fseek64(fp0, cold_off_pos) != 0 ||
                    fwrite(&first_cold_abs, 8, 1, fp0) != 1)
                    ok = false;
            }
            if (ok && use_cold_rans && cold_offs_4k && cold_offs_kv_pos > 0) {
                if (km_fseek64(fp0, cold_offs_kv_pos) != 0 ||
                    fwrite(cold_offs_4k, sizeof(uint32_t), (size_t)cold_offs_cnt, fp0) != (size_t)cold_offs_cnt)
                    ok = false;
            }
            if (fclose(fp0) != 0) ok = false;
        }
    }
    free(cold_offs_4k);

    km_st_close(&cur_sh);
    km_st_close(&dsp_sh);
    tpool_destroy(pool);

    char first_final[1152];
    if (n_parts == 1)
        snprintf(first_final, sizeof(first_final), "%s", opts->out_path);
    else
        snprintf(first_final, sizeof(first_final), "%s-00001-of-%05d.gguf", out_stem, n_parts);

    if (ok && use_cold_rans) {
        for (int pi = 0; pi < n_parts; pi++) {
            char part_out[1152], tmp_out[1200];
            if (n_parts == 1)
                snprintf(part_out, sizeof(part_out), "%s", opts->out_path);
            else
                snprintf(part_out, sizeof(part_out), "%s-%05d-of-%05d.gguf", out_stem, pi + 1, n_parts);
            snprintf(tmp_out, sizeof(tmp_out), "%s.tmp", part_out);
            if (!plat_replace_file(tmp_out, part_out)) {
                fprintf(stderr, "error: derive(kimi): rename %s -> %s failed\n", tmp_out, part_out);
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        for (int pi = 0; pi < n_parts; pi++) {
            char part_out[1152], tmp_out[1200];
            if (n_parts == 1)
                snprintf(part_out, sizeof(part_out), "%s", opts->out_path);
            else
                snprintf(part_out, sizeof(part_out), "%s-%05d-of-%05d.gguf", out_stem, pi + 1, n_parts);
            snprintf(tmp_out, sizeof(tmp_out), "%s.tmp", part_out);
            (void)plat_remove(tmp_out);
            (void)plat_remove(part_out);
        }
        free(part_t0); free(part_t1);
        km_vocab_free(&vocab);
        km_clique_prof_free(&cprof);
        free(perm_all);
        free(plan.list);
        jv_free(idx_root);
        return 1;
    }

    // Verify the produced GGUF (single file or complete multipart set!) against kimi_validate_gguf_header
    gguf_file vg = {0};
    kimi_shape vs = {0};
    char vwhy[512] = "";
    if (!gguf_open(&vg, first_final) ||
        kimi_validate_gguf_header(&vg, &vs, -1, dsp_layers > 0, vwhy, sizeof(vwhy)) != 0) {
        fprintf(stderr, "error: derive(kimi): post-write GGUF validation failed: %s\n", vwhy);
        gguf_close(&vg);
        for (int pi = 0; pi < n_parts; pi++) {
            char part_out[1152];
            if (n_parts == 1)
                snprintf(part_out, sizeof(part_out), "%s", opts->out_path);
            else
                snprintf(part_out, sizeof(part_out), "%s-%05d-of-%05d.gguf", out_stem, pi + 1, n_parts);
            (void)plat_remove(part_out);
        }
        free(part_t0); free(part_t1);
        km_vocab_free(&vocab);
        km_clique_prof_free(&cprof);
        free(perm_all);
        free(plan.list);
        jv_free(idx_root);
        return 1;
    }
    gguf_close(&vg);
    free(part_t0);
    free(part_t1);

    // Emit OUT.derive.json, OUT.README.md, and verbatim OUT.LICENSE.md provenance receipts
    const char *warm_lbl = (eff_warm_q == KIMI_EXP_DUAL_E8)
                         ? (vs.cold_rans ? "dual_e8_rans" : "dual_e8")
                         : (ggml_type_name(eff_warm_q) ? ggml_type_name(eff_warm_q) : "unknown");
    char json_p[1200], md_p[1200], lic_out_p[1200], lic_src_p[1024];
    snprintf(json_p,    sizeof(json_p),    "%s.derive.json", first_final);
    snprintf(md_p,      sizeof(md_p),      "%s.README.md",   first_final);
    snprintf(lic_out_p, sizeof(lic_out_p), "%s.LICENSE.md",  first_final);
    snprintf(lic_src_p, sizeof(lic_src_p), "%s/LICENSE",     opts->src_path);
    {
        size_t lic_len = 0;
        char *lic_txt = plat_read_file(lic_src_p, 1048576ULL, &lic_len);
        if (lic_txt && lic_len > 0) {
            FILE *lf = plat_fopen(lic_out_p, "wb");
            if (lf) {
                (void)fwrite(lic_txt, 1, lic_len, lf);
                fclose(lf);
            }
        }
        free(lic_txt);
    }

    FILE *jf = plat_fopen(json_p, "wb");
    if (jf) {
        fprintf(jf,
                "{\"schema_version\":\"xyntetik.runner.kimi-derive.v1\","
                "\"runner_version\":\"%s\","
                "\"architecture\":\"kimi\","
                "\"base_model\":\"%s\","
                "\"license\":\"%s\","
                "\"license_name\":\"%s\","
                "\"split_parts\":%d,"
                "\"total_file_bytes\":%" PRIu64 ","
                "\"layers\":%d,"
                "\"kda_blocks\":%d,"
                "\"gated_dsa_blocks\":%d,"
                "\"moe_blocks\":%d,"
                "\"dspark_layers\":%d,"
                "\"dense_quant\":\"%s\","
                "\"gate_quant\":\"%s\","
                "\"warm_quant\":\"%s\","
                "\"cold_rans\":%s,"
                "\"cold_bundle_stride\":%" PRIu64 ","
                "\"cold_region_offset\":%" PRIu64 ","
                "\"total_weight_bytes\":%" PRIu64 ","
                "\"vocab_size\":%d,"
                "\"bpe_merges\":%d}\n",
                RUNNER_VERSION, repo, lic, custom_kimi_lic ? "kimi-k3.1-pro" : lic,
                n_parts, total_written_bytes,
                vs.n_layers, vs.n_kda_blocks, vs.n_dsa_blocks,
                vs.n_moe_blocks, vs.n_dspark_layers,
                ggml_type_name(dense_q), ggml_type_name(gate_q), warm_lbl,
                vs.cold_rans ? "true" : "false",
                vs.cold_bundle_stride, vs.cold_region_offset, vs.total_weight_bytes,
                vocab.n_vocab, vocab.n_merges);
        fclose(jf);
    }

    FILE *mf = plat_fopen(md_p, "wb");
    if (mf) {
        fprintf(mf,
                "---\nlicense: %s\n%sbase_model:\n- %s\n%stags:\n- gguf\n- kimi\n- xyntetik-runner\n---\n\n"
                "# Kimi-K3.1-Pro (`ARCH_KIMI` 3-Tier Runner Artifact)\n\n"
                "- Architecture: `kimi` (%d layers: %d KDA + %d Gated DSA, %d AttnRes blocks, %d/%d active LatentMoE experts)\n"
                "- License: `%s`\n"
                "- Shards: %d (%.2f GiB total)\n"
                "- Embedded DSpark Drafter: %d layers (block_size=%d)\n"
                "- Protected Spine: `%s` bulk / `%s` KDA+DSA gates / `F32+BF16` norms, convs, AttnRes & routers (%.2f GiB)\n"
                "- Routed Experts: `%s` 4096-byte aligned `O_DIRECT` `io_uring` bundles (%" PRIu64 " B/expert, %.2f GiB)\n",
                lic,
                custom_kimi_lic ? "license_name: kimi-k3.1-pro\nlicense_link: LICENSE.md\n" : "",
                repo,
                (vs.n_dspark_layers > 0) ? "- https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark\n" : "",
                vs.n_layers, vs.n_kda_blocks, vs.n_dsa_blocks,
                vs.n_attn_res_blocks, vs.n_expert_used, vs.n_expert,
                custom_kimi_lic ? "kimi-k3.1-pro" : lic,
                n_parts, (double)total_written_bytes / 1073741824.0,
                vs.n_dspark_layers, vs.dspark_block_size,
                ggml_type_name(dense_q), ggml_type_name(gate_q),
                (double)vs.spine_bytes / 1073741824.0,
                warm_lbl, vs.cold_bundle_stride,
                (double)(vs.routed_hot_bytes + vs.routed_cold_bytes) / 1073741824.0);
        fclose(mf);
    }

    km_vocab_free(&vocab);
    km_clique_prof_free(&cprof);
    free(perm_all);
    free(plan.list);
    jv_free(idx_root);
    return 0;
}
