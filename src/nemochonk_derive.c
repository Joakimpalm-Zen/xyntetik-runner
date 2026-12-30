// NemoChonk-Nano-95B-A7B-Preview ("nemochonk") native foundry ingestion:
// multi-shard .safetensors + params.json + tekken.json -> .gguf / .xrgguf.
//
// Compiled with QUANTIZE_CFLAGS (-fno-fast-math -ffp-contract=off) so BF16->Q8_0
// quantization, lossless MXFP4 nibble repacking, wide-residual transforms, and
// deterministic uint16_t[E] router permutation computation are bit-identical
// across hosts and compilers.
#include "nemochonk.h"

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

#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
typedef unsigned nc_fp_state;
static inline nc_fp_state nc_ftz_clear(void) {
    unsigned csr = _mm_getcsr();
    _mm_setcsr(csr & ~0x8040u);
    return csr;
}
static inline void nc_ftz_restore(nc_fp_state csr) { _mm_setcsr(csr); }
#elif defined(__aarch64__)
typedef unsigned long nc_fp_state;
static inline nc_fp_state nc_ftz_clear(void) {
    unsigned long fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    __asm__ volatile("msr fpcr, %0" :: "r"(fpcr & ~(1UL << 24)));
    return fpcr;
}
static inline void nc_ftz_restore(nc_fp_state s) {
    __asm__ volatile("msr fpcr, %0" :: "r"(s));
}
#else
typedef unsigned nc_fp_state;
static inline nc_fp_state nc_ftz_clear(void) { return 0; }
static inline void nc_ftz_restore(nc_fp_state csr) { (void)csr; }
#endif

// ------------------------------------------------------------------
// Canonical Mistral Tekken v15 chat template (reasoning_effort default "high")
// ------------------------------------------------------------------
static const char NC_CHAT_TEMPLATE_V15[] =
    "{%- if reasoning_effort is not defined or reasoning_effort is none %}\n"
    "    {%- set reasoning_effort = 'high' %}\n"
    "{%- endif %}\n"
    "{%- if reasoning_effort not in ['low', 'high', 'max'] %}\n"
    "    {{- raise_exception('reasoning_effort should be one of low, high, max, got ' + reasoning_effort|string + '.') }}\n"
    "{%- endif %}\n"
    "{{- bos_token }}\n"
    "{%- if messages[0]['role'] == 'system' %}\n"
    "    {{- '[SYSTEM_PROMPT]' + messages[0]['content'] + '[/SYSTEM_PROMPT]' }}\n"
    "    {%- set loop_messages = messages[1:] %}\n"
    "{%- else %}\n"
    "    {%- set loop_messages = messages %}\n"
    "{%- endif %}\n"
    "{%- if tools is defined and tools is not none and tools|length > 0 %}\n"
    "    {{- '[AVAILABLE_TOOLS]' + (tools|tojson) + '[/AVAILABLE_TOOLS]' }}\n"
    "{%- endif %}\n"
    "{{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + reasoning_effort + '\"}[/MODEL_SETTINGS]' }}\n"
    "{%- for message in loop_messages %}\n"
    "    {%- if message['role'] == 'user' %}\n"
    "        {{- '[INST]' + message['content'] + '[/INST]' }}\n"
    "    {%- elif message['role'] == 'assistant' %}\n"
    "        {%- if message['reasoning_content'] is defined and message['reasoning_content'] %}\n"
    "            {{- '[THINK]' + message['reasoning_content'] + '[/THINK]' }}\n"
    "        {%- endif %}\n"
    "        {%- if message['content'] is defined and message['content'] %}\n"
    "            {{- message['content'] }}\n"
    "        {%- endif %}\n"
    "        {%- if message['tool_calls'] is defined and message['tool_calls'] %}\n"
    "            {%- for tool in message['tool_calls'] %}\n"
    "                {{- '[TOOL_CALLS]' + tool['function']['name'] + '[ARGS]' + (tool['function']['arguments'] if tool['function']['arguments'] is string else (tool['function']['arguments']|tojson)) }}\n"
    "            {%- endfor %}\n"
    "        {%- endif %}\n"
    "        {{- eos_token }}\n"
    "    {%- elif message['role'] == 'tool' %}\n"
    "        {{- '[TOOL_RESULTS]' + (message['content']|string) + '[/TOOL_RESULTS]' }}\n"
    "    {%- endif %}\n"
    "{%- endfor %}\n";

// ------------------------------------------------------------------
// Small helpers: BF16, FNV-1a-64, Q8_0, and lossless MXFP4 repacking
// ------------------------------------------------------------------
typedef struct { f16_t d; int8_t qs[32]; } nc_q8_0_block;
typedef struct { uint8_t e; uint8_t qs[16]; } nc_mxfp4_block;
typedef struct { f16_t d, dmin; uint8_t scales[12], qs[128]; } nc_q4_K_block;
typedef struct { f16_t d, dmin; uint8_t scales[12], qh[32], qs[128]; } nc_q5_K_block;
typedef struct { uint8_t ql[128], qh[64]; int8_t scales[16]; f16_t d; } nc_q6_K_block;
typedef struct { f16_t d; uint8_t qs[96]; } nc_iq3_xxs_block;
typedef struct { f16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; } nc_iq3_s_block;

_Static_assert(sizeof(nc_q4_K_block) == 144, "nc_q4_K_block size");
_Static_assert(sizeof(nc_q5_K_block) == 176, "nc_q5_K_block size");
_Static_assert(sizeof(nc_q6_K_block) == 210, "nc_q6_K_block size");
_Static_assert(sizeof(nc_iq3_xxs_block) == 98, "nc_iq3_xxs_block size");
_Static_assert(sizeof(nc_iq3_s_block) == 110, "nc_iq3_s_block size");

static inline uint16_t nc_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float nc_sigmoid(float x) {
    return 1.0f / (1.0f + p_expf(-x));
}

static uint64_t nc_fnv1a64(uint64_t h, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void nc_quantize_bf16_row_q8_0(const uint16_t *src_bf16, uint8_t *dst, int n) {
    nc_q8_0_block *b = (nc_q8_0_block *)dst;
    for (int i = 0; i < n / 32; i++, b++) {
        const uint16_t *sp = src_bf16 + i * 32;
        float xp[32];
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float v = bf16_to_f32(sp[j]);
            xp[j] = v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = d ? 1.0f / d : 0.0f;
        b->d = f32_to_f16_soft(d);
        for (int j = 0; j < 32; j++) b->qs[j] = (int8_t)roundf(xp[j] * id);
    }
}

// Self-contained portable K-quant & IQ3 row writers (built with QUANTIZE_CFLAGS
// and f32_to_f16_soft so derived files are bit-identical across x86_64/ARM64
// and unit tests do not need to link quantize.o).
static inline int nc_nearest_int(float v) {
    float biased = v + 12582912.0f;
    int bits;
    memcpy(&bits, &biased, sizeof(bits));
    return (bits & 0x007fffff) - 0x00400000;
}

static inline int nc_qkx_level(float v, int nmax) {
    return v > 0.0f ? nc_nearest_int(v < (float)nmax ? v : (float)nmax) : 0;
}

static float nc_make_qkx2_quants(int n, int nmax, const float *x,
                                 const float *weights, uint8_t *L,
                                 float *the_min, uint8_t *Laux,
                                 float rmin, float rdelta, int nstep) {
    float min = x[0], max = x[0];
    float sum_w = weights[0], sum_x = weights[0] * x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        sum_w += weights[i];
        sum_x += weights[i] * x[i];
    }
    if (min > 0.0f) min = 0.0f;
    if (max == min) {
        memset(L, 0, (size_t)n);
        *the_min = -min;
        return 0.0f;
    }
    float iscale = (float)nmax / (max - min);
    float scale = 1.0f / iscale;
    float best_mad = 0.0f;
    for (int i = 0; i < n; i++) {
        int l = nc_qkx_level(iscale * (x[i] - min), nmax);
        L[i] = (uint8_t)l;
        float diff = scale * (float)l + min - x[i];
        best_mad += weights[i] * diff * diff;
    }
    for (int is = 0; is <= nstep; is++) {
        iscale = (rmin + rdelta * (float)is + (float)nmax) / (max - min);
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < n; i++) {
            int l = nc_qkx_level(iscale * (x[i] - min), nmax);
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
            min = this_min;
        }
    }
    *the_min = -min;
    return scale;
}

static inline void nc_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j    ] >> 6) << 4));
    }
}

static void nc_quantize_row_q4_K(const float *x, uint8_t *dst, int n) {
    nc_q4_K_block *out = (nc_q4_K_block *)dst;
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
            scales[j] = nc_make_qkx2_quants(32, 15, x + 32 * j, weights,
                                            L + 32 * j, &mins[j], Laux,
                                            -1.0f, 0.1f, 20);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        float inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
        float inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
        memset(out, 0, sizeof(*out));
        for (int j = 0; j < 8; j++) {
            uint8_t ls = (uint8_t)nc_nearest_int(inv_scale * scales[j]);
            uint8_t lm = (uint8_t)nc_nearest_int(inv_min * mins[j]);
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
            nc_scale_min_k4(j, out->scales, &sc, &mn);
            float d = f16_to_f32(out->d) * (float)sc;
            if (d == 0.0f) continue;
            float dm = f16_to_f32(out->dmin) * (float)mn;
            for (int l = 0; l < 32; l++) {
                int q = nc_nearest_int((x[32 * j + l] + dm) / d);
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

static void nc_quantize_row_q5_K(const float *x, uint8_t *dst, int n) {
    nc_q5_K_block *out = (nc_q5_K_block *)dst;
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
            scales[j] = nc_make_qkx2_quants(32, 31, x + 32 * j, weights,
                                            L + 32 * j, &mins[j], Laux,
                                            -0.5f, 0.1f, 15);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        float inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
        float inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
        memset(out, 0, sizeof(*out));
        for (int j = 0; j < 8; j++) {
            uint8_t ls = (uint8_t)nc_nearest_int(inv_scale * scales[j]);
            uint8_t lm = (uint8_t)nc_nearest_int(inv_min * mins[j]);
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
            nc_scale_min_k4(j, out->scales, &sc, &mn);
            float d = f16_to_f32(out->d) * (float)sc;
            if (d == 0.0f) continue;
            float dm = f16_to_f32(out->dmin) * (float)mn;
            for (int l = 0; l < 32; l++) {
                int q = nc_nearest_int((x[32 * j + l] + dm) / d);
                if (q < 0) q = 0;
                if (q > 31) q = 31;
                L[32 * j + l] = (uint8_t)q;
            }
        }
        uint8_t *ql = out->qs, *qh = out->qh;
        uint8_t m1 = 1, m2 = 2;
        for (int j = 0; j < 256; j += 64) {
            for (int l = 0; l < 32; l++) {
                int l1 = L[j + l], l2 = L[j + l + 32];
                if (l1 > 15) { l1 -= 16; qh[l] |= m1; }
                if (l2 > 15) { l2 -= 16; qh[l] |= m2; }
                ql[l] = (uint8_t)(l1 | (l2 << 4));
            }
            m1 <<= 2; m2 <<= 2;
            ql += 32;
        }
    }
}

static float nc_make_q6_quants(int n, int nmax, const float *x, int8_t *L) {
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
        int l = nc_nearest_int(iscale * x[i]);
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
            int l = nc_nearest_int(iscale * x[i]);
            if (l < -nmax) l = -nmax;
            if (l > nmax - 1) l = nmax - 1;
            float w = x[i] * x[i];
            sumlx += w * x[i] * (float)l;
            suml2 += w * (float)(l * l);
        }
        if (suml2 > 0.0f && sumlx * sumlx > best * suml2) {
            for (int i = 0; i < n; i++) {
                int l = nc_nearest_int(iscale * x[i]);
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

static void nc_quantize_row_q6_K(const float *x, uint8_t *dst, int n) {
    nc_q6_K_block *out = (nc_q6_K_block *)dst;
    for (int ib = 0; ib < n / 256; ib++, out++, x += 256) {
        int8_t L[256];
        float scales[16];
        float max_scale = 0.0f, max_abs = 0.0f;
        for (int j = 0; j < 16; j++) {
            scales[j] = nc_make_q6_quants(16, 32, x + 16 * j, L + 16 * j);
            float a = fabsf(scales[j]);
            if (a > max_abs) { max_abs = a; max_scale = scales[j]; }
        }
        memset(out, 0, sizeof(*out));
        if (max_abs < 1e-15f) continue;
        float iscale = -128.0f / max_scale;
        out->d = f32_to_f16_soft(1.0f / iscale);
        for (int j = 0; j < 16; j++) {
            int l = nc_nearest_int(iscale * scales[j]);
            out->scales[j] = (int8_t)(l < 127 ? l : 127);
        }
        for (int j = 0; j < 16; j++) {
            float d = f16_to_f32(out->d) * (float)out->scales[j];
            if (d == 0.0f) continue;
            for (int k = 0; k < 16; k++) {
                int l = nc_nearest_int(x[16 * j + k] / d);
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

enum { NC_IQ3XXS_NB_CAP = 22825, NC_IQ3S_NB_CAP = 18296 };
static uint32_t   g_nc_iq3xxs_qgrid[256];
static int        g_nc_iq3xxs_map[4096];
static uint16_t   g_nc_iq3xxs_nb[NC_IQ3XXS_NB_CAP];
static atomic_int g_nc_iq3xxs_ready = 0;

static uint32_t   g_nc_iq3s_qgrid[512];
static int        g_nc_iq3s_map[4096];
static uint16_t   g_nc_iq3s_nb[NC_IQ3S_NB_CAP];
static atomic_int g_nc_iq3s_ready = 0;

static int nc_iq3_cmp_pair(const void *left, const void *right) {
    const int *l = (const int *)left;
    const int *r = (const int *)right;
    return l[0] < r[0] ? -1 : l[0] > r[0] ? 1 : l[1] < r[1] ? -1 : l[1] > r[1] ? 1 : 0;
}

static inline int nc_iq3_round_l(float v) {
    if (v <= 0.0f) return 0;
    if (v >= 7.0f) return 7;
    int l = nc_nearest_int(v);
    return l < 0 ? 0 : (l > 7 ? 7 : l);
}

static void nc_iq3xxs_tables_init(void) {
    if (atomic_load_explicit(&g_nc_iq3xxs_ready, memory_order_acquire) == 2) return;
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_nc_iq3xxs_ready, &expected, 1)) {
        const uint32_t *raw_grid = quants_iq3xxs_grid();
        for (int i = 0; i < 4096; i++) g_nc_iq3xxs_map[i] = -1;
        for (int k = 0; k < 256; k++) {
            const uint8_t *rb = (const uint8_t *)(raw_grid + k);
            uint8_t pos[4];
            uint16_t u = 0;
            for (int i = 0; i < 4; i++) {
                int l = rb[i] >> 3;
                pos[i] = (uint8_t)(2 * l + 1);
                u |= (uint16_t)(l << (3 * i));
            }
            memcpy(g_nc_iq3xxs_qgrid + k, pos, 4);
            g_nc_iq3xxs_map[u] = k;
        }
        int dist2[512];
        int nb_pos = 0;
        for (int i = 0; i < 4096; i++) {
            if (g_nc_iq3xxs_map[i] >= 0) continue;
            int8_t pos[4];
            for (int k = 0; k < 4; k++) pos[k] = (int8_t)(2 * ((i >> (3 * k)) & 7) + 1);
            for (int j = 0; j < 256; j++) {
                const int8_t *pg = (const int8_t *)(g_nc_iq3xxs_qgrid + j);
                int d2 = 0;
                for (int k = 0; k < 4; k++) {
                    int diff = pg[k] - pos[k];
                    d2 += diff * diff;
                }
                dist2[2 * j + 0] = d2;
                dist2[2 * j + 1] = j;
            }
            qsort(dist2, 256, 2 * sizeof(int), nc_iq3_cmp_pair);
            g_nc_iq3xxs_map[i] = -(nb_pos + 1);
            int start = nb_pos++;
            int d2 = dist2[0], n = 0, nhave = 1;
            for (int j = 0; j < 256; j++) {
                if (dist2[2 * j] > d2) {
                    if (nhave == 2) break;
                    d2 = dist2[2 * j];
                    nhave++;
                }
                g_nc_iq3xxs_nb[nb_pos++] = (uint16_t)dist2[2 * j + 1];
                n++;
            }
            g_nc_iq3xxs_nb[start] = (uint16_t)n;
        }
        atomic_store_explicit(&g_nc_iq3xxs_ready, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_nc_iq3xxs_ready, memory_order_acquire) != 2) {}
    }
}

static void nc_iq3s_tables_init(void) {
    if (atomic_load_explicit(&g_nc_iq3s_ready, memory_order_acquire) == 2) return;
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_nc_iq3s_ready, &expected, 1)) {
        const uint32_t *raw_grid = quants_iq3s_grid();
        for (int i = 0; i < 4096; i++) g_nc_iq3s_map[i] = -1;
        for (int k = 0; k < 512; k++) {
            const uint8_t *rb = (const uint8_t *)(raw_grid + k);
            uint8_t pos[4];
            uint16_t u = 0;
            for (int i = 0; i < 4; i++) {
                int l = rb[i] >> 1;
                pos[i] = (uint8_t)(2 * l + 1);
                u |= (uint16_t)(l << (3 * i));
            }
            memcpy(g_nc_iq3s_qgrid + k, pos, 4);
            g_nc_iq3s_map[u] = k;
        }
        int dist2[1024];
        int nb_pos = 0;
        for (int i = 0; i < 4096; i++) {
            if (g_nc_iq3s_map[i] >= 0) continue;
            int8_t pos[4];
            for (int k = 0; k < 4; k++) pos[k] = (int8_t)(2 * ((i >> (3 * k)) & 7) + 1);
            for (int j = 0; j < 512; j++) {
                const int8_t *pg = (const int8_t *)(g_nc_iq3s_qgrid + j);
                int d2 = 0;
                for (int k = 0; k < 4; k++) {
                    int diff = pg[k] - pos[k];
                    d2 += diff * diff;
                }
                dist2[2 * j + 0] = d2;
                dist2[2 * j + 1] = j;
            }
            qsort(dist2, 512, 2 * sizeof(int), nc_iq3_cmp_pair);
            g_nc_iq3s_map[i] = -(nb_pos + 1);
            int start = nb_pos++;
            int d2 = dist2[0], n = 0, nhave = 1;
            for (int j = 0; j < 512; j++) {
                if (dist2[2 * j] > d2) {
                    if (nhave == 2) break;
                    d2 = dist2[2 * j];
                    nhave++;
                }
                g_nc_iq3s_nb[nb_pos++] = (uint16_t)dist2[2 * j + 1];
                n++;
            }
            g_nc_iq3s_nb[start] = (uint16_t)n;
        }
        atomic_store_explicit(&g_nc_iq3s_ready, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_nc_iq3s_ready, memory_order_acquire) != 2) {}
    }
}

static int nc_iq3_find_best_neighbour(const uint32_t *qgrid, const uint16_t *neighbours,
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

static void nc_quantize_row_iq3_xxs(const float *x, uint8_t *dst, int n) {
    nc_iq3xxs_tables_init();
    const int nbl = n / 256;
    nc_iq3_xxs_block *y = (nc_iq3_xxs_block *)dst;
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
                        int l = nc_iq3_round_l(0.5f * (id * xval[4 * k + i] - 1.0f));
                        Laux[4 * k + i] = (int8_t)l;
                        u |= (uint16_t)(l << (3 * i));
                    }
                    int grid_index = g_nc_iq3xxs_map[u];
                    is_on_grid_aux[k] = true;
                    if (grid_index < 0) {
                        is_on_grid_aux[k] = false;
                        const uint16_t *nb = g_nc_iq3xxs_nb - grid_index - 1;
                        nc_iq3_find_best_neighbour(g_nc_iq3xxs_qgrid, nb,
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
                        int l = nc_iq3_round_l(0.5f * (id * xval[4 * k + i] - 1.0f));
                        u |= (uint16_t)(l << (3 * i));
                    }
                    int grid_index = g_nc_iq3xxs_map[u];
                    if (grid_index < 0) {
                        const uint16_t *nb = g_nc_iq3xxs_nb - grid_index - 1;
                        grid_index = nc_iq3_find_best_neighbour(g_nc_iq3xxs_qgrid, nb,
                                                                xval + 4 * k, waux + 4 * k,
                                                                scale, L + 4 * k);
                    }
                    const int8_t *pg = (const int8_t *)(g_nc_iq3xxs_qgrid + grid_index);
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
                int grid_index = g_nc_iq3xxs_map[u];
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
            int l = v <= 0.0f ? 0 : (v >= 15.0f ? 15 : nc_nearest_int(v));
            if (l < 0) l = 0;
            if (l > 15) l = 15;
            scales_and_signs[ib] |= ((uint32_t)l << 28);
        }
        memcpy(q3 + 64, scales_and_signs, sizeof scales_and_signs);
        memcpy(y->qs, q3, sizeof y->qs);
    }
}

static void nc_quantize_row_iq3_s(const float *x, uint8_t *dst, int n) {
    nc_iq3s_tables_init();
    const int nbl = n / 256;
    nc_iq3_s_block *y = (nc_iq3_s_block *)dst;
    float scales[8], weight[32], xval_all[8][32], waux_all[8][32];
    int8_t L[32], Laux[32];
    bool is_on_grid[8], is_on_grid_aux[8];

    for (int ibl = 0; ibl < nbl; ibl++, y++) {
        memset(y, 0, sizeof *y);
        float max_scale = 0.0f;
        const float *xbl = x + 256 * ibl;

        for (int ib = 0; ib < 8; ib++) {
            const float *xb = xbl + 32 * ib;
            float *xval = xval_all[ib];
            float *waux = waux_all[ib];
            for (int i = 0; i < 32; i++) {
                weight[i] = xb[i] * xb[i];
                waux[i] = sqrtf(weight[i]);
            }
            for (int k = 0; k < 4; k++) {
                uint8_t s = 0;
                for (int i = 0; i < 8; i++) {
                    if (xb[8 * k + i] >= 0.0f) xval[8 * k + i] = xb[8 * k + i];
                    else { xval[8 * k + i] = -xb[8 * k + i]; s |= (uint8_t)(1u << i); }
                }
                y->signs[4 * ib + k] = s;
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
                        int l = nc_iq3_round_l(0.5f * (id * xval[4 * k + i] - 1.0f));
                        Laux[4 * k + i] = (int8_t)l;
                        u |= (uint16_t)(l << (3 * i));
                    }
                    int grid_index = g_nc_iq3s_map[u];
                    is_on_grid_aux[k] = true;
                    if (grid_index < 0) {
                        is_on_grid_aux[k] = false;
                        const uint16_t *nb = g_nc_iq3s_nb - grid_index - 1;
                        nc_iq3_find_best_neighbour(g_nc_iq3s_qgrid, nb,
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
                        int l = nc_iq3_round_l(0.5f * (id * xval[4 * k + i] - 1.0f));
                        u |= (uint16_t)(l << (3 * i));
                    }
                    int grid_index = g_nc_iq3s_map[u];
                    if (grid_index < 0) {
                        const uint16_t *nb = g_nc_iq3s_nb - grid_index - 1;
                        grid_index = nc_iq3_find_best_neighbour(g_nc_iq3s_qgrid, nb,
                                                                xval + 4 * k, waux + 4 * k,
                                                                scale, L + 4 * k);
                    }
                    const int8_t *pg = (const int8_t *)(g_nc_iq3s_qgrid + grid_index);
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
            scales[ib] = scale > 0.0f ? scale : 0.0f;
            if (scales[ib] > max_scale) max_scale = scales[ib];
        }

        if (max_scale == 0.0f) {
            memset(y, 0, sizeof *y);
            continue;
        }
        float d = max_scale / 31.0f;
        y->d = f32_to_f16_soft(d);
        float d_f16 = f16_to_f32(y->d);
        if (d_f16 == 0.0f) {
            memset(y, 0, sizeof *y);
            continue;
        }
        float id = 1.0f / d_f16;
        for (int ib = 0; ib < 8; ib++) {
            float v = 0.5f * (id * scales[ib] - 1.0f);
            int nib = v <= 0.0f ? 0 : (v >= 15.0f ? 15 : nc_nearest_int(v));
            if (nib < 0) nib = 0;
            if (nib > 15) nib = 15;
            y->scales[ib / 2] |= (uint8_t)(nib << (4 * (ib & 1)));

            float dl = d_f16 * (float)(1 + 2 * nib);
            float idl = 1.0f / dl;
            const float *xval = xval_all[ib];
            const float *waux = waux_all[ib];
            for (int k = 0; k < 8; k++) {
                uint16_t u = 0;
                for (int i = 0; i < 4; i++) {
                    int l = nc_iq3_round_l(0.5f * (idl * xval[4 * k + i] - 1.0f));
                    u |= (uint16_t)(l << (3 * i));
                }
                int grid_index = g_nc_iq3s_map[u];
                if (grid_index < 0) {
                    int8_t tmp_l[4];
                    const uint16_t *nb = g_nc_iq3s_nb - grid_index - 1;
                    grid_index = nc_iq3_find_best_neighbour(g_nc_iq3s_qgrid, nb,
                                                            xval + 4 * k, waux + 4 * k,
                                                            dl, tmp_l);
                }
                y->qs[8 * ib + k] = (uint8_t)(grid_index & 255);
                y->qh[ib] |= (uint8_t)(((grid_index >> 8) & 1) << k);
            }
        }
    }
}

// Lossless MXFP4 block-32 nibble repack:
// Safetensors packs adjacent weights (2*j in low nibble, 2*j+1 in high nibble)
// in `packed` [rows, cols/2] with `scales` [rows, cols/32] UE8M0 bytes.
// Runner/GGUF T_MXFP4 (`block_mxfp4`, 17 B / 32 weights) stores `e = scale`
// followed by half-split nibbles `qs[j] = code[j] | (code[j + 16] << 4)`.
static void nc_repack_mxfp4_matrix(const uint8_t *packed, const uint8_t *scales,
                                   uint8_t *dst, int64_t rows, int64_t cols) {
    const int64_t blocks_per_row = cols / 32;
    for (int64_t r = 0; r < rows; r++) {
        const uint8_t *rp = packed + r * (cols / 2);
        const uint8_t *rs = scales + r * blocks_per_row;
        nc_mxfp4_block *out = (nc_mxfp4_block *)(dst + r * blocks_per_row * 17);
        for (int64_t b = 0; b < blocks_per_row; b++) {
            const uint8_t *pb = rp + b * 16;
            out[b].e = rs[b];
            for (int j = 0; j < 8; j++) {
                uint8_t lo_pair = pb[j];
                uint8_t hi_pair = pb[j + 8];
                uint8_t c_2j     = lo_pair & 0x0Fu;
                uint8_t c_2j1    = (lo_pair >> 4) & 0x0Fu;
                uint8_t c_2j_16  = hi_pair & 0x0Fu;
                uint8_t c_2j1_16 = (hi_pair >> 4) & 0x0Fu;
                out[b].qs[2 * j]     = (uint8_t)(c_2j  | (c_2j_16  << 4));
                out[b].qs[2 * j + 1] = (uint8_t)(c_2j1 | (c_2j1_16 << 4));
            }
        }
    }
}

// ------------------------------------------------------------------
// Multi-shard .safetensors read-only mmap store
// ------------------------------------------------------------------
enum { NC_ST_BF16 = 0, NC_ST_F32 = 1, NC_ST_U8 = 2, NC_ST_F16 = 3, NC_ST_OTHER = 4 };

typedef struct {
    char          *name;
    int            dtype;
    int            n_dims;
    int64_t        shape[4];
    const uint8_t *data;
    uint64_t       nbytes;
} nc_st_tensor;

typedef struct {
    void  *map;
    size_t size;
} nc_st_shard;

typedef struct {
    char         dir[3584];
    nc_st_shard  shards[32];
    int          n_shards;
    nc_st_tensor *tensors;
    int          n_tensors;
    int          cap_tensors;
    int         *htab;       // open-addressed index into tensors[], -1 = empty
    uint32_t     hmask;
} nc_st_store;

static void nc_st_close(nc_st_store *st) {
    if (!st) return;
    for (int i = 0; i < st->n_tensors; i++) free(st->tensors[i].name);
    free(st->tensors);
    free(st->htab);
    for (int i = 0; i < st->n_shards; i++) {
        if (st->shards[i].map) plat_munmap(st->shards[i].map, st->shards[i].size);
    }
    memset(st, 0, sizeof *st);
}

static char *nc_read_small_file(const char *path, size_t max_bytes, size_t *out_len) {
    FILE *f = plat_fopen(path, "rb");
    if (!f) return NULL;
    uint64_t sz = 0;
    if (!plat_file_size(f, &sz) || sz > max_bytes) { fclose(f); return NULL; }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    bool ok = rd == (size_t)sz && !ferror(f);
    fclose(f);
    if (!ok) { free(buf); return NULL; }
    buf[rd] = 0;
    if (out_len) *out_len = rd;
    return buf;
}

bool nemochonk_derive_is_checkpoint(const char *path) {
    if (!path || !*path) return false;
    plat_stat_t st;
    if (plat_stat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
        char p[4096];
        snprintf(p, sizeof p, "%s/params.json", path);
        return plat_file_readable(p);
    }
    size_t n = strlen(path);
    if (n > 12 && !strcmp(path + n - 12, ".safetensors")) return true;
    if (n >= 11 && !strcmp(path + n - 11, "params.json")) return true;
    return false;
}

static const nc_st_tensor *nc_st_find(const nc_st_store *st, const char *name) {
    if (!st->htab) return NULL;
    uint64_t h = nc_fnv1a64(14695981039346656037ULL, name, strlen(name));
    uint32_t slot = (uint32_t)h & st->hmask;
    for (;;) {
        int idx = st->htab[slot];
        if (idx < 0) return NULL;
        if (!strcmp(st->tensors[idx].name, name)) return &st->tensors[idx];
        slot = (slot + 1u) & st->hmask;
    }
}

static bool nc_st_index_rebuild(nc_st_store *st) {
    uint32_t cap = 1024;
    while ((int)cap < st->n_tensors * 2) cap <<= 1;
    free(st->htab);
    st->htab = malloc(sizeof(int) * cap);
    if (!st->htab) return false;
    for (uint32_t i = 0; i < cap; i++) st->htab[i] = -1;
    st->hmask = cap - 1u;
    for (int i = 0; i < st->n_tensors; i++) {
        const char *nm = st->tensors[i].name;
        uint64_t h = nc_fnv1a64(14695981039346656037ULL, nm, strlen(nm));
        uint32_t slot = (uint32_t)h & st->hmask;
        while (st->htab[slot] >= 0) {
            if (!strcmp(st->tensors[st->htab[slot]].name, nm)) {
                fprintf(stderr, "error: duplicate safetensors tensor '%s'\n", nm);
                return false;
            }
            slot = (slot + 1u) & st->hmask;
        }
        st->htab[slot] = i;
    }
    return true;
}

static bool nc_st_add_shard(nc_st_store *st, const char *shard_path) {
    if (st->n_shards >= (int)(sizeof st->shards / sizeof st->shards[0])) {
        fprintf(stderr, "error: too many safetensors shards at %s\n", shard_path);
        return false;
    }
    size_t sz = 0;
    void *map = plat_mmap_ro(shard_path, &sz);
    if (!map || sz < 16) {
        if (map) plat_munmap(map, sz);
        fprintf(stderr, "error: cannot mmap safetensors shard %s\n", shard_path);
        return false;
    }
    st->shards[st->n_shards].map = map;
    st->shards[st->n_shards].size = sz;
    st->n_shards++;

    uint64_t hlen = 0;
    memcpy(&hlen, map, 8);
    if (hlen > (128ULL << 20) || 8ULL + hlen > (uint64_t)sz) {
        fprintf(stderr, "error: malformed safetensors header in %s\n", shard_path);
        return false;
    }
    jv *hdr = json_parse((const char *)map + 8, (size_t)hlen);
    if (!hdr || hdr->type != J_OBJ) {
        jv_free(hdr);
        fprintf(stderr, "error: invalid safetensors JSON header in %s\n", shard_path);
        return false;
    }
    const uint8_t *data_base = (const uint8_t *)map + 8 + (size_t)hlen;
    const uint64_t data_avail = (uint64_t)sz - 8ULL - hlen;

    for (int i = 0; i < hdr->n; i++) {
        const char *k = hdr->keys[i];
        if (!strcmp(k, "__metadata__")) continue;
        jv *e = hdr->items[i];
        if (!e || e->type != J_OBJ) { jv_free(hdr); return false; }
        const char *dt = jv_str(jv_get(e, "dtype"), "");
        int dtype = !strcmp(dt, "BF16") ? NC_ST_BF16
                  : !strcmp(dt, "F32")  ? NC_ST_F32
                  : !strcmp(dt, "U8")   ? NC_ST_U8
                  : !strcmp(dt, "F16")  ? NC_ST_F16 : NC_ST_OTHER;
        uint64_t esz = (dtype == NC_ST_BF16 || dtype == NC_ST_F16) ? 2ULL
                     : (dtype == NC_ST_F32) ? 4ULL
                     : (dtype == NC_ST_U8)  ? 1ULL : 0ULL;
        jv *sh = jv_get(e, "shape");
        jv *off = jv_get(e, "data_offsets");
        if (!sh || sh->type != J_ARR || sh->n < 1 || sh->n > 4 ||
            !off || off->type != J_ARR || off->n != 2 || esz == 0) {
            fprintf(stderr, "error: unsupported safetensors entry '%s' (dtype %s)\n", k, dt);
            jv_free(hdr);
            return false;
        }
        uint64_t a = (uint64_t)off->items[0]->num;
        uint64_t b = (uint64_t)off->items[1]->num;
        if (b < a || b > data_avail) {
            fprintf(stderr, "error: out-of-bounds tensor '%s' in %s\n", k, shard_path);
            jv_free(hdr);
            return false;
        }
        uint64_t nelem = 1;
        int64_t shape[4] = { 1, 1, 1, 1 };
        for (int d = 0; d < sh->n; d++) {
            int64_t dim = (int64_t)sh->items[d]->num;
            if (dim <= 0) { jv_free(hdr); return false; }
            shape[d] = dim;
            nelem *= (uint64_t)dim;
        }
        if (nelem * esz != b - a) {
            fprintf(stderr, "error: size mismatch on tensor '%s' in %s\n", k, shard_path);
            jv_free(hdr);
            return false;
        }
        if (st->n_tensors == st->cap_tensors) {
            int ncap = st->cap_tensors ? st->cap_tensors * 2 : 1024;
            nc_st_tensor *grown = realloc(st->tensors, sizeof(*grown) * (size_t)ncap);
            if (!grown) { jv_free(hdr); return false; }
            st->tensors = grown;
            st->cap_tensors = ncap;
        }
        nc_st_tensor *t = &st->tensors[st->n_tensors];
        t->name = strdup(k);
        if (!t->name) { jv_free(hdr); return false; }
        t->dtype = dtype;
        t->n_dims = sh->n;
        for (int d = 0; d < 4; d++) t->shape[d] = shape[d];
        t->data = data_base + a;
        t->nbytes = b - a;
        st->n_tensors++;
    }
    jv_free(hdr);
    return true;
}

static bool nc_st_open(nc_st_store *st, const char *src_path) {
    memset(st, 0, sizeof *st);
    plat_stat_t sb;
    const char *explicit_shard = NULL;
    if (plat_stat(src_path, &sb) == 0 && S_ISDIR(sb.st_mode)) {
        snprintf(st->dir, sizeof st->dir, "%s", src_path);
        size_t dl = strlen(st->dir);
        while (dl > 1 && (st->dir[dl - 1] == '/' || st->dir[dl - 1] == '\\'))
            st->dir[--dl] = 0;
    } else {
        const char *slash = strrchr(src_path, '/');
        const char *bslash = strrchr(src_path, '\\');
        if (bslash && (!slash || bslash > slash)) slash = bslash;
        if (slash) {
            size_t dl = (size_t)(slash - src_path);
            if (dl >= sizeof st->dir) dl = sizeof st->dir - 1;
            memcpy(st->dir, src_path, dl);
            st->dir[dl] = 0;
        } else {
            snprintf(st->dir, sizeof st->dir, ".");
        }
        size_t pl = strlen(src_path);
        if (pl > 12 && !strcmp(src_path + pl - 12, ".safetensors"))
            explicit_shard = src_path;
    }

    if (explicit_shard) {
        return nc_st_add_shard(st, explicit_shard) && nc_st_index_rebuild(st);
    }

    char idx_path[4096];
    snprintf(idx_path, sizeof idx_path, "%s/consolidated.safetensors.index.json", st->dir);
    if (!plat_file_readable(idx_path))
        snprintf(idx_path, sizeof idx_path, "%s/model.safetensors.index.json", st->dir);

    if (plat_file_readable(idx_path)) {
        size_t ilen = 0;
        char *ibuf = nc_read_small_file(idx_path, 32ULL << 20, &ilen);
        if (!ibuf) {
            fprintf(stderr, "error: cannot read %s\n", idx_path);
            return false;
        }
        jv *idx = json_parse(ibuf, ilen);
        free(ibuf);
        jv *wmap = idx ? jv_get(idx, "weight_map") : NULL;
        if (!wmap || wmap->type != J_OBJ) {
            jv_free(idx);
            fprintf(stderr, "error: missing weight_map in %s\n", idx_path);
            return false;
        }
        char seen[32][256];
        int n_seen = 0;
        for (int i = 0; i < wmap->n; i++) {
            const char *fn = jv_str(wmap->items[i], NULL);
            if (!fn || !*fn) { jv_free(idx); return false; }
            bool dup = false;
            for (int j = 0; j < n_seen; j++) {
                if (!strcmp(seen[j], fn)) { dup = true; break; }
            }
            if (!dup) {
                if (n_seen >= 32) { jv_free(idx); return false; }
                snprintf(seen[n_seen++], sizeof seen[0], "%s", fn);
            }
        }
        jv_free(idx);
        for (int j = 0; j < n_seen; j++) {
            char sp[4096];
            snprintf(sp, sizeof sp, "%s/%.255s", st->dir, seen[j]);
            if (!nc_st_add_shard(st, sp)) return false;
        }
        return nc_st_index_rebuild(st);
    }

    static const char *const singles[] = {
        "consolidated.safetensors",
        "consolidated-00001-of-00001.safetensors",
        "model.safetensors",
    };
    for (size_t i = 0; i < sizeof singles / sizeof singles[0]; i++) {
        char sp[4096];
        snprintf(sp, sizeof sp, "%s/%s", st->dir, singles[i]);
        if (plat_file_readable(sp))
            return nc_st_add_shard(st, sp) && nc_st_index_rebuild(st);
    }
    fprintf(stderr, "error: no consolidated*.safetensors or model.safetensors found in %s\n", st->dir);
    return false;
}

// ------------------------------------------------------------------
// Streaming tekken.json parser (handles \u0000 in vocab[0].token_str)
// -> GPT-2 byte-level BPE tokens, token_type, and exact tiktoken merges
// ------------------------------------------------------------------
typedef struct {
    int       n_vocab;
    int       n_special;
    int       n_bpe;
    char    **tokens;      // [n_vocab] NUL-terminated UTF-8 GGUF token strings
    int32_t  *token_type;  // [n_vocab] 1=NORMAL, 3=CONTROL, 4=USER_DEFINED
    float    *scores;      // [n_vocab] 0.0f
    char    **merges;      // [n_merges] "<left> <right>"
    int       n_merges;
    int       bos_id;
    int       eos_id;
    int       unk_id;
    int       pad_id;
} nc_vocab;

static void nc_vocab_free(nc_vocab *v) {
    if (!v) return;
    for (int i = 0; i < v->n_vocab; i++) free(v->tokens ? v->tokens[i] : NULL);
    for (int i = 0; i < v->n_merges; i++) free(v->merges ? v->merges[i] : NULL);
    free(v->tokens);
    free(v->token_type);
    free(v->scores);
    free(v->merges);
    memset(v, 0, sizeof *v);
}

static void nc_b2u_init(uint16_t b2u[256]) {
    int extra = 0;
    for (int b = 0; b < 256; b++) {
        int keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        b2u[b] = (uint16_t)(keep ? b : 256 + extra++);
    }
}

static char *nc_bytes_to_gpt2_utf8(const uint8_t *raw, size_t n, const uint16_t b2u[256]) {
    char *out = malloc(n * 3 + 1);
    if (!out) return NULL;
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned cp = b2u[raw[i]];
        if (cp < 0x80u) {
            out[o++] = (char)cp;
        } else if (cp < 0x800u) {
            out[o++] = (char)(0xC0u | (cp >> 6));
            out[o++] = (char)(0x80u | (cp & 0x3Fu));
        } else {
            out[o++] = (char)(0xE0u | (cp >> 12));
            out[o++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            out[o++] = (char)(0x80u | (cp & 0x3Fu));
        }
    }
    out[o] = 0;
    return out;
}

static int nc_b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static bool nc_b64_decode(const char *s, size_t slen, uint8_t **out, size_t *out_len) {
    uint8_t *buf = malloc((slen / 4 + 1) * 3 + 1);
    if (!buf) return false;
    size_t o = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < slen; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '=') break;
        int v = nc_b64_val(c);
        if (v < 0) { free(buf); return false; }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            buf[o++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }
    *out = buf;
    *out_len = o;
    return true;
}

typedef struct { const char *p, *end; } nc_jscan;

static void nc_js_ws(nc_jscan *c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\r' || *c->p == '\n'))
        c->p++;
}

static bool nc_js_skip_string(nc_jscan *c) {
    if (c->p >= c->end || *c->p != '"') return false;
    c->p++;
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') return true;
        if (ch == '\\') {
            if (c->p >= c->end) return false;
            c->p++;
        }
    }
    return false;
}

static char *nc_js_read_string(nc_jscan *c) {
    if (c->p >= c->end || *c->p != '"') return NULL;
    const char *start = c->p + 1;
    if (!nc_js_skip_string(c)) return NULL;
    size_t raw_len = (size_t)((c->p - 1) - start);
    char *out = malloc(raw_len + 1);
    if (!out) return NULL;
    size_t o = 0;
    for (size_t i = 0; i < raw_len; ) {
        if (start[i] != '\\') {
            out[o++] = start[i++];
            continue;
        }
        if (i + 1 >= raw_len) { free(out); return NULL; }
        char e = start[i + 1];
        if (e == '"' || e == '\\' || e == '/') { out[o++] = e; i += 2; }
        else if (e == 'b') { out[o++] = '\b'; i += 2; }
        else if (e == 'f') { out[o++] = '\f'; i += 2; }
        else if (e == 'n') { out[o++] = '\n'; i += 2; }
        else if (e == 'r') { out[o++] = '\r'; i += 2; }
        else if (e == 't') { out[o++] = '\t'; i += 2; }
        else if (e == 'u' && i + 5 < raw_len) {
            unsigned cp = 0;
            for (int k = 0; k < 4; k++) {
                char hc = start[i + 2 + k];
                cp <<= 4;
                if (hc >= '0' && hc <= '9') cp |= (unsigned)(hc - '0');
                else if (hc >= 'a' && hc <= 'f') cp |= (unsigned)(hc - 'a' + 10);
                else if (hc >= 'A' && hc <= 'F') cp |= (unsigned)(hc - 'A' + 10);
            }
            i += 6;
            if (cp >= 0xD800u && cp <= 0xDBFFu && i + 5 < raw_len &&
                start[i] == '\\' && start[i + 1] == 'u') {
                unsigned lo = 0;
                for (int k = 0; k < 4; k++) {
                    char hc = start[i + 2 + k];
                    lo <<= 4;
                    if (hc >= '0' && hc <= '9') lo |= (unsigned)(hc - '0');
                    else if (hc >= 'a' && hc <= 'f') lo |= (unsigned)(hc - 'a' + 10);
                    else if (hc >= 'A' && hc <= 'F') lo |= (unsigned)(hc - 'A' + 10);
                }
                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                    cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    i += 6;
                }
            }
            if (cp == 0) {
                out[o++] = ' ';
            } else if (cp < 0x80u) {
                out[o++] = (char)cp;
            } else if (cp < 0x800u) {
                out[o++] = (char)(0xC0u | (cp >> 6));
                out[o++] = (char)(0x80u | (cp & 0x3Fu));
            } else if (cp < 0x10000u) {
                out[o++] = (char)(0xE0u | (cp >> 12));
                out[o++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                out[o++] = (char)(0x80u | (cp & 0x3Fu));
            } else {
                out[o++] = (char)(0xF0u | (cp >> 18));
                out[o++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
                out[o++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                out[o++] = (char)(0x80u | (cp & 0x3Fu));
            }
        } else {
            free(out);
            return NULL;
        }
    }
    out[o] = 0;
    return out;
}

static bool nc_js_read_i64(nc_jscan *c, int64_t *out) {
    nc_js_ws(c);
    char *endp = NULL;
    long long v = strtoll(c->p, &endp, 10);
    if (!endp || endp == c->p) return false;
    c->p = endp;
    *out = (int64_t)v;
    return true;
}

static bool nc_js_read_bool(nc_jscan *c, bool *out) {
    nc_js_ws(c);
    if (c->end - c->p >= 4 && !memcmp(c->p, "true", 4)) { c->p += 4; *out = true; return true; }
    if (c->end - c->p >= 5 && !memcmp(c->p, "false", 5)) { c->p += 5; *out = false; return true; }
    return false;
}

static bool nc_js_skip_value(nc_jscan *c) {
    nc_js_ws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') return nc_js_skip_string(c);
    if (ch == '{' || ch == '[') {
        int depth = 0;
        while (c->p < c->end) {
            char d = *c->p;
            if (d == '"') {
                if (!nc_js_skip_string(c)) return false;
                continue;
            }
            c->p++;
            if (d == '{' || d == '[') depth++;
            else if (d == '}' || d == ']') {
                if (--depth == 0) return true;
            }
        }
        return false;
    }
    while (c->p < c->end && *c->p != ',' && *c->p != '}' && *c->p != ']' &&
           *c->p != ' ' && *c->p != '\t' && *c->p != '\r' && *c->p != '\n')
        c->p++;
    return true;
}

typedef struct {
    uint8_t *bytes;
    uint32_t len;
} nc_raw_piece;

static int nc_raw_hash_lookup(const nc_raw_piece *pieces, const int *htab,
                              uint32_t hmask, const uint8_t *b, uint32_t len) {
    uint64_t h = nc_fnv1a64(14695981039346656037ULL, b, len);
    uint32_t slot = (uint32_t)h & hmask;
    for (;;) {
        int idx = htab[slot];
        if (idx < 0) return -1;
        if (pieces[idx].len == len && !memcmp(pieces[idx].bytes, b, len))
            return idx;
        slot = (slot + 1u) & hmask;
    }
}

static bool nc_load_tekken_vocab(const char *tekken_path, int expected_vocab, nc_vocab *v) {
    memset(v, 0, sizeof *v);
    v->bos_id = 1;
    v->eos_id = 2;
    v->unk_id = 0;
    v->pad_id = 11;

    size_t sz = 0;
    void *map = plat_mmap_ro(tekken_path, &sz);
    if (!map || sz < 16) {
        if (map) plat_munmap(map, sz);
        fprintf(stderr, "error: cannot mmap tekken.json at %s\n", tekken_path);
        return false;
    }

    int def_vocab = expected_vocab > 0 ? expected_vocab : 262144;
    int def_special = 1000;
    nc_raw_piece *raw_bpe = NULL;
    int raw_cap = 0, raw_max_rank = -1;
    char **spec_str = NULL;
    bool *spec_ctrl = NULL;
    int spec_cap = 0, spec_max_rank = -1;
    bool ok = true;

    nc_jscan c = { (const char *)map, (const char *)map + sz };
    nc_js_ws(&c);
    if (c.p >= c.end || *c.p != '{') ok = false;
    else c.p++;

    while (ok) {
        nc_js_ws(&c);
        if (c.p >= c.end) { ok = false; break; }
        if (*c.p == '}') { c.p++; break; }
        char *top_key = nc_js_read_string(&c);
        if (!top_key) { ok = false; break; }
        nc_js_ws(&c);
        if (c.p >= c.end || *c.p != ':') { free(top_key); ok = false; break; }
        c.p++;
        nc_js_ws(&c);

        if (!strcmp(top_key, "config") && c.p < c.end && *c.p == '{') {
            c.p++;
            while (ok) {
                nc_js_ws(&c);
                if (c.p < c.end && *c.p == '}') { c.p++; break; }
                char *ck = nc_js_read_string(&c);
                if (!ck) { ok = false; break; }
                nc_js_ws(&c);
                if (c.p >= c.end || *c.p != ':') { free(ck); ok = false; break; }
                c.p++;
                int64_t iv = 0;
                if (!strcmp(ck, "default_vocab_size") && nc_js_read_i64(&c, &iv)) def_vocab = (int)iv;
                else if (!strcmp(ck, "default_num_special_tokens") && nc_js_read_i64(&c, &iv)) def_special = (int)iv;
                else if (!nc_js_skip_value(&c)) ok = false;
                free(ck);
                nc_js_ws(&c);
                if (c.p < c.end && *c.p == ',') c.p++;
            }
        } else if (!strcmp(top_key, "vocab") && c.p < c.end && *c.p == '[') {
            c.p++;
            while (ok) {
                nc_js_ws(&c);
                if (c.p < c.end && *c.p == ']') { c.p++; break; }
                if (c.p >= c.end || *c.p != '{') { ok = false; break; }
                c.p++;
                int64_t rank = -1;
                char *b64 = NULL;
                while (ok) {
                    nc_js_ws(&c);
                    if (c.p < c.end && *c.p == '}') { c.p++; break; }
                    char *ek = nc_js_read_string(&c);
                    if (!ek) { ok = false; break; }
                    nc_js_ws(&c);
                    if (c.p >= c.end || *c.p != ':') { free(ek); ok = false; break; }
                    c.p++;
                    nc_js_ws(&c);
                    if (!strcmp(ek, "rank")) {
                        if (!nc_js_read_i64(&c, &rank)) ok = false;
                    } else if (!strcmp(ek, "token_bytes")) {
                        free(b64);
                        b64 = nc_js_read_string(&c);
                        if (!b64) ok = false;
                    } else {
                        if (!nc_js_skip_value(&c)) ok = false;
                    }
                    free(ek);
                    nc_js_ws(&c);
                    if (c.p < c.end && *c.p == ',') c.p++;
                }
                if (!ok || rank < 0 || !b64) { free(b64); ok = false; break; }
                if (rank >= raw_cap) {
                    int ncap = raw_cap ? raw_cap * 2 : 4096;
                    while (ncap <= rank) ncap *= 2;
                    nc_raw_piece *gr = realloc(raw_bpe, sizeof(*gr) * (size_t)ncap);
                    if (!gr) { free(b64); ok = false; break; }
                    memset(gr + raw_cap, 0, sizeof(*gr) * (size_t)(ncap - raw_cap));
                    raw_bpe = gr;
                    raw_cap = ncap;
                }
                uint8_t *dec = NULL;
                size_t dlen = 0;
                if (!nc_b64_decode(b64, strlen(b64), &dec, &dlen)) {
                    free(b64);
                    ok = false;
                    break;
                }
                free(b64);
                free(raw_bpe[rank].bytes);
                raw_bpe[rank].bytes = dec;
                raw_bpe[rank].len = (uint32_t)dlen;
                if ((int)rank > raw_max_rank) raw_max_rank = (int)rank;
                nc_js_ws(&c);
                if (c.p < c.end && *c.p == ',') c.p++;
            }
        } else if (!strcmp(top_key, "special_tokens") && c.p < c.end && *c.p == '[') {
            c.p++;
            while (ok) {
                nc_js_ws(&c);
                if (c.p < c.end && *c.p == ']') { c.p++; break; }
                if (c.p >= c.end || *c.p != '{') { ok = false; break; }
                c.p++;
                int64_t rank = -1;
                char *tstr = NULL;
                bool is_ctrl = true;
                while (ok) {
                    nc_js_ws(&c);
                    if (c.p < c.end && *c.p == '}') { c.p++; break; }
                    char *ek = nc_js_read_string(&c);
                    if (!ek) { ok = false; break; }
                    nc_js_ws(&c);
                    if (c.p >= c.end || *c.p != ':') { free(ek); ok = false; break; }
                    c.p++;
                    nc_js_ws(&c);
                    if (!strcmp(ek, "rank")) {
                        if (!nc_js_read_i64(&c, &rank)) ok = false;
                    } else if (!strcmp(ek, "token_str")) {
                        free(tstr);
                        tstr = nc_js_read_string(&c);
                        if (!tstr) ok = false;
                    } else if (!strcmp(ek, "is_control")) {
                        if (!nc_js_read_bool(&c, &is_ctrl)) ok = false;
                    } else {
                        if (!nc_js_skip_value(&c)) ok = false;
                    }
                    free(ek);
                    nc_js_ws(&c);
                    if (c.p < c.end && *c.p == ',') c.p++;
                }
                if (!ok || rank < 0 || !tstr) { free(tstr); ok = false; break; }
                if (rank >= spec_cap) {
                    int ncap = spec_cap ? spec_cap * 2 : 1024;
                    while (ncap <= rank) ncap *= 2;
                    char **gs = realloc(spec_str, sizeof(*gs) * (size_t)ncap);
                    bool *gc = realloc(spec_ctrl, sizeof(*gc) * (size_t)ncap);
                    if (!gs || !gc) { free(gs); free(gc); free(tstr); ok = false; break; }
                    memset(gs + spec_cap, 0, sizeof(*gs) * (size_t)(ncap - spec_cap));
                    memset(gc + spec_cap, 0, sizeof(*gc) * (size_t)(ncap - spec_cap));
                    spec_str = gs;
                    spec_ctrl = gc;
                    spec_cap = ncap;
                }
                free(spec_str[rank]);
                spec_str[rank] = tstr;
                spec_ctrl[rank] = is_ctrl;
                if ((int)rank > spec_max_rank) spec_max_rank = (int)rank;
                nc_js_ws(&c);
                if (c.p < c.end && *c.p == ',') c.p++;
            }
        } else {
            if (!nc_js_skip_value(&c)) ok = false;
        }
        free(top_key);
        nc_js_ws(&c);
        if (c.p < c.end && *c.p == ',') c.p++;
    }
    plat_munmap(map, sz);

    int n_special = def_special;
    int n_vocab = expected_vocab > 0 ? expected_vocab : def_vocab;
    int n_bpe = n_vocab - n_special;
    if (!ok || n_special < 0 || n_bpe <= 0 || raw_max_rank + 1 < n_bpe) {
        fprintf(stderr, "error: invalid tekken.json at %s (vocab=%d special=%d raw=%d)\n",
                tekken_path, n_vocab, n_special, raw_max_rank + 1);
        ok = false;
        goto cleanup;
    }

    v->n_vocab = n_vocab;
    v->n_special = n_special;
    v->n_bpe = n_bpe;
    v->tokens = calloc((size_t)n_vocab, sizeof(char *));
    v->token_type = calloc((size_t)n_vocab, sizeof(int32_t));
    v->scores = calloc((size_t)n_vocab, sizeof(float));
    if (!v->tokens || !v->token_type || !v->scores) { ok = false; goto cleanup; }

    for (int i = 0; i < n_special; i++) {
        if (i <= spec_max_rank && spec_str && spec_str[i]) {
            v->tokens[i] = spec_str[i];
            spec_str[i] = NULL;
            v->token_type[i] = spec_ctrl[i] ? 3 : 4; // CONTROL or USER_DEFINED
        } else {
            char tmp[32];
            snprintf(tmp, sizeof tmp, "<SPECIAL_%d>", i);
            v->tokens[i] = strdup(tmp);
            v->token_type[i] = 3;
        }
        if (!v->tokens[i]) { ok = false; goto cleanup; }
        if (!strcmp(v->tokens[i], "<unk>")) v->unk_id = i;
        else if (!strcmp(v->tokens[i], "<s>")) v->bos_id = i;
        else if (!strcmp(v->tokens[i], "</s>")) v->eos_id = i;
        else if (!strcmp(v->tokens[i], "<pad>")) v->pad_id = i;
    }

    uint16_t b2u[256];
    nc_b2u_init(b2u);
    for (int i = 0; i < n_bpe; i++) {
        if (!raw_bpe[i].bytes && raw_bpe[i].len > 0) { ok = false; goto cleanup; }
        v->tokens[n_special + i] = nc_bytes_to_gpt2_utf8(raw_bpe[i].bytes, raw_bpe[i].len, b2u);
        if (!v->tokens[n_special + i]) { ok = false; goto cleanup; }
        v->token_type[n_special + i] = 1; // NORMAL
    }

    // Build open-addressed raw byte piece table to derive all BPE merges
    uint32_t hcap = 1024;
    while ((int)hcap < n_bpe * 2) hcap <<= 1;
    int *htab = malloc(sizeof(int) * hcap);
    if (!htab) { ok = false; goto cleanup; }
    for (uint32_t i = 0; i < hcap; i++) htab[i] = -1;
    uint32_t hmask = hcap - 1u;
    for (int i = 0; i < n_bpe; i++) {
        uint64_t h = nc_fnv1a64(14695981039346656037ULL, raw_bpe[i].bytes, raw_bpe[i].len);
        uint32_t slot = (uint32_t)h & hmask;
        while (htab[slot] >= 0) slot = (slot + 1u) & hmask;
        htab[slot] = i;
    }

    int mcap = n_bpe > 256 ? (n_bpe - 256) * 2 : 64;
    v->merges = malloc(sizeof(char *) * (size_t)mcap);
    if (!v->merges) { free(htab); ok = false; goto cleanup; }

    for (int i = 0; i < n_bpe; i++) {
        uint32_t blen = raw_bpe[i].len;
        if (blen < 2) continue;
        const uint8_t *bp = raw_bpe[i].bytes;
        for (uint32_t k = 1; k < blen; k++) {
            int r1 = nc_raw_hash_lookup(raw_bpe, htab, hmask, bp, k);
            if (r1 < 0) continue;
            int r2 = nc_raw_hash_lookup(raw_bpe, htab, hmask, bp + k, blen - k);
            if (r2 < 0) continue;
            const char *s1 = v->tokens[n_special + r1];
            const char *s2 = v->tokens[n_special + r2];
            size_t l1 = strlen(s1), l2 = strlen(s2);
            char *ms = malloc(l1 + 1 + l2 + 1);
            if (!ms) { free(htab); ok = false; goto cleanup; }
            memcpy(ms, s1, l1);
            ms[l1] = ' ';
            memcpy(ms + l1 + 1, s2, l2 + 1);
            if (v->n_merges == mcap) {
                mcap *= 2;
                char **gm = realloc(v->merges, sizeof(char *) * (size_t)mcap);
                if (!gm) { free(ms); free(htab); ok = false; goto cleanup; }
                v->merges = gm;
            }
            v->merges[v->n_merges++] = ms;
        }
    }
    free(htab);

cleanup:
    if (raw_bpe) {
        for (int i = 0; i <= raw_max_rank; i++) free(raw_bpe[i].bytes);
        free(raw_bpe);
    }
    if (spec_str) {
        for (int i = 0; i <= spec_max_rank; i++) free(spec_str[i]);
        free(spec_str);
    }
    free(spec_ctrl);
    if (!ok) nc_vocab_free(v);
    return ok;
}

// Synthetic fallback vocabulary for unit-test fixtures without a 32 MB tekken.json
static bool nc_build_synthetic_vocab(int n_vocab, nc_vocab *v) {
    memset(v, 0, sizeof *v);
    if (n_vocab < 64) return false;
    int n_special = n_vocab >= 1024 ? 1000 : 38;
    if (n_special >= n_vocab - 16) n_special = 4;
    int n_bpe = n_vocab - n_special;

    v->n_vocab = n_vocab;
    v->n_special = n_special;
    v->n_bpe = n_bpe;
    v->bos_id = 1;
    v->eos_id = 2;
    v->unk_id = 0;
    v->pad_id = n_special > 11 ? 11 : 0;
    v->tokens = calloc((size_t)n_vocab, sizeof(char *));
    v->token_type = calloc((size_t)n_vocab, sizeof(int32_t));
    v->scores = calloc((size_t)n_vocab, sizeof(float));
    if (!v->tokens || !v->token_type || !v->scores) { nc_vocab_free(v); return false; }

    static const struct { int id; const char *s; int32_t tt; } defs[] = {
        { 0, "<unk>", 3 }, { 1, "<s>", 3 }, { 2, "</s>", 3 },
        { 3, "[INST]", 3 }, { 4, "[/INST]", 3 },
        { 5, "[AVAILABLE_TOOLS]", 3 }, { 6, "[/AVAILABLE_TOOLS]", 3 },
        { 7, "[TOOL_RESULTS]", 3 }, { 8, "[/TOOL_RESULTS]", 3 },
        { 9, "[TOOL_CALLS]", 3 }, { 11, "<pad>", 3 },
        { 17, "[SYSTEM_PROMPT]", 3 }, { 18, "[/SYSTEM_PROMPT]", 3 },
        { 32, "[ARGS]", 3 }, { 33, "[CALL_ID]", 3 },
        { 34, "[THINK]", 4 }, { 35, "[/THINK]", 4 },
        { 36, "[MODEL_SETTINGS]", 3 }, { 37, "[/MODEL_SETTINGS]", 3 },
    };
    for (int i = 0; i < n_special; i++) {
        const char *found = NULL;
        int32_t tt = 3;
        for (size_t k = 0; k < sizeof defs / sizeof defs[0]; k++) {
            if (defs[k].id == i) { found = defs[k].s; tt = defs[k].tt; break; }
        }
        char buf[32];
        if (!found) { snprintf(buf, sizeof buf, "<SPECIAL_%d>", i); found = buf; }
        v->tokens[i] = strdup(found);
        v->token_type[i] = tt;
        if (!v->tokens[i]) { nc_vocab_free(v); return false; }
    }
    uint16_t b2u[256];
    nc_b2u_init(b2u);
    for (int i = 0; i < n_bpe; i++) {
        if (i < 256) {
            uint8_t b = (uint8_t)i;
            v->tokens[n_special + i] = nc_bytes_to_gpt2_utf8(&b, 1, b2u);
        } else {
            char buf[32];
            snprintf(buf, sizeof buf, "tok%d", i);
            v->tokens[n_special + i] = strdup(buf);
        }
        v->token_type[n_special + i] = 1;
        if (!v->tokens[n_special + i]) { nc_vocab_free(v); return false; }
    }
    v->n_merges = 1;
    v->merges = calloc(1, sizeof(char *));
    if (!v->merges) { nc_vocab_free(v); return false; }
    v->merges[0] = strdup("t o");
    if (!v->merges[0]) { nc_vocab_free(v); return false; }
    return true;
}

// ------------------------------------------------------------------
// params.json parser & 72-sublayer -> 40-block schedule builder
// ------------------------------------------------------------------
typedef struct {
    int   dim;
    int   n_sublayers;
    int   n_trunk;
    int   n_mtp;
    int   n_blocks;
    int   hidden_dim;
    int   vocab_size;
    int   max_pos;
    int   n_heads;
    int   n_kv_heads;
    int   head_dim;
    float norm_eps;
    float rope_theta;
    float relu_clamp;

    int   hc_count;
    float max_forget;

    int   n_expert;
    int   n_expert_used;
    int   n_expert_shared;
    int   expert_hidden_dim;
    int   moe_latent_dim;
    float routed_scale;
    bool  expert_weights_norm;
    char  router_bias_space[32];

    int   gdp_qk_heads;
    int   gdp_v_heads;
    int   gdp_qk_dim;
    int   gdp_v_dim;
    int   gdp_conv_k;
    int   gdp_householder;
    bool  has_gdp_decay_min;
    float gdp_decay_min;

    int   dsa_heads;
    int   dsa_dim;
    int   dsa_topk;
    float dsa_eps;

    int   mtp_depth;
    char  pattern[256];
    char  block_mixer[NEMOCHONK_MAX_BLOCKS];
    char  block_ffn[NEMOCHONK_MAX_BLOCKS];
    int   sublayer_to_block[256];
} nc_hparams;

static bool nc_parse_params_json(const char *params_path, bool no_mtp, nc_hparams *hp) {
    memset(hp, 0, sizeof *hp);
    size_t plen = 0;
    char *pbuf = nc_read_small_file(params_path, 4ULL << 20, &plen);
    if (!pbuf) {
        fprintf(stderr, "error: cannot read %s\n", params_path);
        return false;
    }
    jv *root = json_parse(pbuf, plen);
    free(pbuf);
    if (!root || root->type != J_OBJ) {
        jv_free(root);
        fprintf(stderr, "error: invalid JSON in %s\n", params_path);
        return false;
    }

    const char *pat = jv_str(jv_get(root, "hybrid_layer_pattern"), "");
    jv *moe = jv_get(root, "moe");
    jv *gdp = jv_get(root, "gdp");
    jv *dsa = jv_get(root, "dsa");
    jv *res = jv_get(root, "residual");
    jv *wres = res ? jv_get(res, "wide_residual") : NULL;
    jv *ret = wres ? jv_get(wres, "retention") : NULL;
    jv *mtp = jv_get(root, "mtp");
    if (!*pat || !moe || !gdp || !dsa || !wres) {
        jv_free(root);
        fprintf(stderr, "error: %s is not a NemoChonk params.json (missing hybrid_layer_pattern/moe/gdp/dsa)\n",
                params_path);
        return false;
    }

    hp->dim = (int)jv_num(jv_get(root, "dim"), 0);
    hp->n_sublayers = (int)jv_num(jv_get(root, "n_layers"), 0);
    hp->hidden_dim = (int)jv_num(jv_get(root, "hidden_dim"), 0);
    hp->vocab_size = (int)jv_num(jv_get(root, "vocab_size"), 0);
    hp->max_pos = (int)jv_num(jv_get(root, "max_position_embeddings"), 1048576);
    hp->n_heads = (int)jv_num(jv_get(root, "n_heads"), 0);
    hp->n_kv_heads = (int)jv_num(jv_get(root, "n_kv_heads"), 1);
    hp->head_dim = (int)jv_num(jv_get(root, "head_dim"), 0);
    hp->norm_eps = (float)jv_num(jv_get(root, "norm_eps"), 1e-5);
    hp->rope_theta = (float)jv_num(jv_get(root, "rope_theta"), 10000.0);
    hp->relu_clamp = (float)jv_num(jv_get(root, "squared_relu_tanh_clamp_scale"), 16.0);

    hp->hc_count = (int)jv_num(jv_get(wres, "num_residuals"), 3);
    hp->max_forget = (float)jv_num(ret ? jv_get(ret, "max_forget") : NULL, 0.1);

    hp->n_expert = (int)jv_num(jv_get(moe, "num_experts"), 0);
    hp->n_expert_used = (int)jv_num(jv_get(moe, "num_experts_per_tok"), 0);
    hp->n_expert_shared = (int)jv_num(jv_get(moe, "num_shared_experts"), 1);
    hp->expert_hidden_dim = (int)jv_num(jv_get(moe, "expert_hidden_dim"), 0);
    hp->moe_latent_dim = (int)jv_num(jv_get(moe, "expert_latent_dim"), 0);
    hp->routed_scale = (float)jv_num(jv_get(moe, "routed_scale"), 3.16);
    const char *renorm = jv_str(jv_get(moe, "renorm_strategy"), "NORMALIZED_SIGMOID");
    hp->expert_weights_norm = strcmp(renorm, "NORMALIZED_SIGMOID") == 0;
    snprintf(hp->router_bias_space, sizeof hp->router_bias_space, "%s",
             jv_str(jv_get(moe, "router_bias_space"), "score"));

    hp->gdp_qk_heads = (int)jv_num(jv_get(gdp, "n_qk_heads"), 0);
    hp->gdp_v_heads = (int)jv_num(jv_get(gdp, "n_v_heads"), 0);
    hp->gdp_qk_dim = (int)jv_num(jv_get(gdp, "qk_head_dim"), 0);
    hp->gdp_v_dim = (int)jv_num(jv_get(gdp, "v_head_dim"), 0);
    hp->gdp_conv_k = (int)jv_num(jv_get(gdp, "conv_kernel_size"), 4);
    hp->gdp_householder = (int)jv_num(jv_get(gdp, "num_householder"), 3);
    jv *gdec = jv_get(gdp, "decay");
    jv *glb = gdec ? jv_get(gdec, "lower_bound") : NULL;
    if (glb && glb->type == J_NUM) {
        hp->has_gdp_decay_min = true;
        hp->gdp_decay_min = (float)glb->num;
    }

    hp->dsa_heads = (int)jv_num(jv_get(dsa, "n_heads"), 0);
    hp->dsa_dim = (int)jv_num(jv_get(dsa, "head_dim"), 0);
    hp->dsa_topk = (int)jv_num(jv_get(dsa, "topk"), 2048);
    hp->dsa_eps = (float)jv_num(jv_get(dsa, "norm_eps"), 1e-6);

    bool has_mtp = !no_mtp && mtp && mtp->type == J_OBJ &&
                   (int)jv_num(jv_get(mtp, "n_layers"), 0) == 1;
    hp->mtp_depth = has_mtp ? (int)jv_num(jv_get(mtp, "depth"), 3) : 0;

    snprintf(hp->pattern, sizeof hp->pattern, "%s", pat);
    jv_free(root);

    size_t pat_len = strlen(hp->pattern);
    if ((int)pat_len != hp->n_sublayers || hp->n_sublayers <= 0 || hp->n_sublayers > 250 ||
        hp->dim <= 0 || hp->dim % 32 != 0 || hp->n_expert <= 0 ||
        hp->n_expert > NEMOCHONK_MAX_EXPERTS || hp->moe_latent_dim <= 0 ||
        hp->moe_latent_dim % 32 != 0 || hp->expert_hidden_dim <= 0 ||
        hp->expert_hidden_dim % 32 != 0 || hp->gdp_householder != 3 ||
        hp->gdp_qk_heads != hp->gdp_v_heads || hp->gdp_qk_heads <= 0) {
        fprintf(stderr, "error: invalid NemoChonk geometry in %s\n", params_path);
        return false;
    }

    int bid = 0;
    for (int s = 0; s < hp->n_sublayers; ) {
        char m = hp->pattern[s];
        if ((m != 'M' && m != '*') || bid >= NEMOCHONK_MAX_BLOCKS - 2) {
            fprintf(stderr, "error: invalid hybrid_layer_pattern '%s' at index %d\n",
                    hp->pattern, s);
            return false;
        }
        hp->block_mixer[bid] = m;
        hp->sublayer_to_block[s] = bid;
        s++;
        if (s < hp->n_sublayers && (hp->pattern[s] == '-' || hp->pattern[s] == 'E')) {
            hp->block_ffn[bid] = hp->pattern[s];
            hp->sublayer_to_block[s] = bid;
            s++;
        } else {
            hp->block_ffn[bid] = 0;
        }
        bid++;
    }
    hp->n_trunk = bid;
    if (has_mtp) {
        hp->block_mixer[bid] = '*';
        hp->block_ffn[bid] = 'E';
        hp->n_mtp = 1;
        bid++;
    }
    hp->n_blocks = bid;
    return true;
}

// ------------------------------------------------------------------
// Deterministic uint16_t[E] router permutation per MoE sublayer
// ------------------------------------------------------------------
typedef struct { int e; double score; } nc_exp_rank;

static int nc_cmp_exp_rank(const void *a, const void *b) {
    const nc_exp_rank *ra = (const nc_exp_rank *)a;
    const nc_exp_rank *rb = (const nc_exp_rank *)b;
    if (ra->score > rb->score) return -1;
    if (ra->score < rb->score) return 1;
    return (ra->e > rb->e) - (ra->e < rb->e);
}

static bool nc_load_hot_profile(const char *profile_path, int n_blocks, int n_expert,
                                double *profile_scores) {
    size_t len = 0;
    char *buf = nc_read_small_file(profile_path, 16ULL << 20, &len);
    if (!buf) {
        fprintf(stderr, "error: cannot read --hot-experts-profile %s\n", profile_path);
        return false;
    }
    jv *root = json_parse(buf, len);
    free(buf);
    if (!root || root->type != J_OBJ) {
        jv_free(root);
        fprintf(stderr, "error: --hot-experts-profile %s must be a JSON object {\"blk.B\": [freq...]}\n",
                profile_path);
        return false;
    }
    for (int i = 0; i < root->n; i++) {
        const char *k = root->keys[i];
        int b = -1;
        if (sscanf(k, "blk.%d", &b) != 1 && sscanf(k, "layer_%d", &b) != 1) {
            jv_free(root);
            fprintf(stderr, "error: unrecognized key '%s' in %s\n", k, profile_path);
            return false;
        }
        if (b < 0 || b >= n_blocks) continue;
        jv *arr = root->items[i];
        if (!arr || arr->type != J_ARR || arr->n != n_expert) {
            jv_free(root);
            fprintf(stderr, "error: %s key '%s' must have %d entries\n", profile_path, k, n_expert);
            return false;
        }
        for (int e = 0; e < n_expert; e++)
            profile_scores[b * n_expert + e] = jv_num(arr->items[e], 0.0);
    }
    jv_free(root);
    return true;
}

static void nc_compute_block_perm(const nc_hparams *hp,
                                  const nc_st_tensor *tok_emb,
                                  const nc_st_tensor *pre_norm,
                                  const nc_st_tensor *gate,
                                  const nc_st_tensor *rbias,
                                  const double *profile_row,
                                  uint16_t *perm_out,
                                  uint16_t *order_out) {
    const int E = hp->n_expert;
    const int D = hp->dim;
    const int K = hp->n_expert_used;
    nc_exp_rank ranks[NEMOCHONK_MAX_EXPERTS];
    for (int e = 0; e < E; e++) {
        float b = 0.0f;
        if (rbias && rbias->dtype == NC_ST_F32)
            memcpy(&b, rbias->data + (size_t)e * 4, 4);
        else if (rbias && rbias->dtype == NC_ST_BF16) {
            uint16_t hb;
            memcpy(&hb, rbias->data + (size_t)e * 2, 2);
            b = bf16_to_f32(hb);
        }
        ranks[e].e = e;
        ranks[e].score = profile_row ? profile_row[e] : (double)b;
    }

    // When no external profile overrides the layer, run 64 deterministic
    // strided token-embedding probes through RMSNorm(shortcut_moe_pre_norm)
    // and top-K biased sigmoid routing using portable p_expf.
    if (!profile_row && tok_emb && pre_norm && gate &&
        tok_emb->dtype == NC_ST_BF16 && pre_norm->dtype == NC_ST_BF16 &&
        gate->dtype == NC_ST_BF16) {
        const int n_vocab = (int)tok_emb->shape[0];
        const int start = n_vocab > 2000 ? 1000 : 0;
        const int n_probes = (n_vocab - start) >= 64 ? 64 : (n_vocab - start);
        const int stride = n_probes > 1 ? ((n_vocab - start) / n_probes > 128 ? 128 : (n_vocab - start) / n_probes) : 1;
        float *u = malloc(sizeof(float) * (size_t)D);
        float *sc = malloc(sizeof(float) * (size_t)E);
        if (u && sc) {
            for (int p = 0; p < n_probes; p++) {
                int row = start + p * (stride > 0 ? stride : 1);
                if (row >= n_vocab) break;
                const uint16_t *erow = (const uint16_t *)(tok_emb->data + (size_t)row * (size_t)D * 2);
                const uint16_t *pn = (const uint16_t *)pre_norm->data;
                double ss = 0.0;
                for (int d = 0; d < D; d++) {
                    float v = bf16_to_f32(erow[d]);
                    u[d] = v;
                    ss += (double)v * (double)v;
                }
                float inv_rms = 1.0f / sqrtf((float)(ss / (double)D) + hp->norm_eps);
                for (int d = 0; d < D; d++)
                    u[d] = u[d] * inv_rms * bf16_to_f32(pn[d]);

                for (int e = 0; e < E; e++) {
                    const uint16_t *grow = (const uint16_t *)(gate->data + (size_t)e * (size_t)D * 2);
                    double dot = 0.0;
                    for (int d = 0; d < D; d++)
                        dot += (double)u[d] * (double)bf16_to_f32(grow[d]);
                    float b = 0.0f;
                    if (rbias && rbias->dtype == NC_ST_F32)
                        memcpy(&b, rbias->data + (size_t)e * 4, 4);
                    sc[e] = nc_sigmoid((float)dot) + b;
                }
                // Deterministic top-K selection
                bool picked[NEMOCHONK_MAX_EXPERTS] = { false };
                for (int k = 0; k < K && k < E; k++) {
                    int best = -1;
                    float best_v = -1e30f;
                    for (int e = 0; e < E; e++) {
                        if (!picked[e] && sc[e] > best_v) {
                            best_v = sc[e];
                            best = e;
                        }
                    }
                    if (best >= 0) {
                        picked[best] = true;
                        ranks[best].score += 1.0;
                    }
                }
            }
        }
        free(u);
        free(sc);
    }

    qsort(ranks, (size_t)E, sizeof(ranks[0]), nc_cmp_exp_rank);
    for (int slot = 0; slot < E; slot++) {
        int logical_e = ranks[slot].e;
        order_out[slot] = (uint16_t)logical_e;
        perm_out[logical_e] = (uint16_t)slot;
    }
}

// ------------------------------------------------------------------
// Output tensor descriptor & conversion job execution
// ------------------------------------------------------------------
enum {
    NC_OP_DIRECT_2D = 0,     // BF16 [rows, cols] -> T_Q8_0 or T_BF16
    NC_OP_REORDER_GDP = 1,   // BF16 [(H, 3, D), cols] -> transpose(0,1) -> T_Q8_0 or T_BF16
    NC_OP_SSM_CONV1D = 2,    // concat(q_conv1d, reorder(k_conv1d), reorder(v_conv1d)) -> T_BF16 [4, C]
    NC_OP_COPY_1D = 3,       // BF16 or F32 1D -> T_BF16 or T_F32
    NC_OP_SIGMOID_1D = 4,    // read_logit / write_logit -> scale * sigmoid(x) in T_BF16
    NC_OP_RETENTION_2D = 5,  // retention_logit [S] -> diag(1 - max_forget * sigmoid(-x)) in T_F32 [S, S]
    NC_OP_NEG_EXP_1D = 6,    // A_log [H] -> -exp(x) in T_F32 [H]
    NC_OP_MXFP4_STACK = 7    // stack n_slice experts order[s0..s0+n_slice) -> T_MXFP4 [cols, rows, n_slice]
};

typedef struct {
    char               name[128];
    int                type;          // ggml_type
    uint32_t           n_dims;
    uint64_t           ne[4];
    uint64_t           nbytes;
    uint64_t           offset;        // relative to GGUF data_start
    bool               warm_region;   // true -> placed in 4K-aligned Region 1 (mlock DDR5)
    int                op;
    float              op_scale;
    int                block_idx;
    bool               is_w2;         // for NC_OP_MXFP4_STACK: false=w1, true=w2
    int                slot_start;
    int                slot_count;
    const nc_st_tensor *src0;
    const nc_st_tensor *src1;
    const nc_st_tensor *src2;
    uint64_t           fnv1a64;
} nc_out_tensor;

typedef struct {
    nc_out_tensor *list;
    int            n;
    int            cap;
} nc_tensor_plan;

static nc_out_tensor *nc_plan_push(nc_tensor_plan *p, const char *name, int type,
                                   uint32_t n_dims, uint64_t ne0, uint64_t ne1, uint64_t ne2,
                                   bool warm_region, int op) {
    if (p->n == p->cap) {
        int ncap = p->cap ? p->cap * 2 : 1280;
        nc_out_tensor *g = realloc(p->list, sizeof(*g) * (size_t)ncap);
        if (!g) return NULL;
        p->list = g;
        p->cap = ncap;
    }
    nc_out_tensor *t = &p->list[p->n++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->type = type;
    t->n_dims = n_dims;
    t->ne[0] = ne0;
    t->ne[1] = n_dims >= 2 ? ne1 : 1;
    t->ne[2] = n_dims >= 3 ? ne2 : 1;
    t->ne[3] = 1;
    uint64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
    t->nbytes = (uint64_t)ggml_row_size(type, (int64_t)ne0) * rows;
    t->warm_region = warm_region;
    t->op = op;
    return t;
}

// Lookup raw safetensors tensor for block `b` (searching both s_mix and s_ffn for trunk, or mtp_layers.0)
static const nc_st_tensor *nc_find_blk_src(const nc_st_store *st, const nc_hparams *hp,
                                           int b, const char *suffix) {
    char key[256];
    if (b >= hp->n_trunk) {
        snprintf(key, sizeof key, "mtp_layers.0.%s", suffix);
        return nc_st_find(st, key);
    }
    for (int s = 0; s < hp->n_sublayers; s++) {
        if (hp->sublayer_to_block[s] != b) continue;
        snprintf(key, sizeof key, "layers.%d.%s", s, suffix);
        const nc_st_tensor *t = nc_st_find(st, key);
        if (t) return t;
    }
    return NULL;
}

static bool nc_check_src(const nc_st_tensor *t, const char *desc, int dtype,
                         int n_dims, int64_t d0, int64_t d1) {
    if (!t) {
        fprintf(stderr, "error: missing required checkpoint tensor for %s\n", desc);
        return false;
    }
    if (t->dtype != dtype || t->n_dims != n_dims || t->shape[0] != d0 ||
        (n_dims >= 2 && t->shape[1] != d1)) {
        fprintf(stderr, "error: shape/dtype mismatch on '%s' for %s (got dims=%d [%lld,%lld] dtype=%d, expected [%lld,%lld] dtype=%d)\n",
                t->name, desc, t->n_dims, (long long)t->shape[0], (long long)t->shape[1],
                t->dtype, (long long)d0, (long long)d1, dtype);
        return false;
    }
    return true;
}

// Parallel row quantizer callback
typedef struct {
    const uint16_t *src_bf16;
    uint8_t        *dst;
    int             cols;
    size_t          dst_row_bytes;
    int             out_type;
    bool            reorder_gdp;
    int             gdp_heads;
    int             gdp_r;
    int             gdp_per;
    _Atomic int     failed;
} nc_mat2d_job;

static bool nc_derive_test_alloc_fail(const char *which) {
    const char *e = getenv("RUNNER_TEST_NC_DERIVE_ALLOC_FAIL");
    return e && *e && strcmp(e, which) == 0;
}

static int nc_pub_already_locked(const char *path, void **lock_out) {
    (void)path;
    if (lock_out) *lock_out = NULL;
    return (int)PLAT_LOCK_OK;
}

static void nc_pub_noop_unlock(void *lock) {
    (void)lock;
}

static void nc_mat2d_worker(void *ctx, int r0, int r1) {
    nc_mat2d_job *j = (nc_mat2d_job *)ctx;
    if (atomic_load_explicit(&j->failed, memory_order_relaxed)) return;
    nc_fp_state csr = nc_ftz_clear();
    float *row_f32 = NULL;
    if (j->out_type == T_Q4_K || j->out_type == T_Q5_K || j->out_type == T_Q6_K) {
        if (!nc_derive_test_alloc_fail("mat2d"))
            row_f32 = malloc((size_t)j->cols * sizeof(float));
        if (!row_f32) {
            atomic_store_explicit(&j->failed, 1, memory_order_relaxed);
            nc_ftz_restore(csr);
            return;
        }
    }
    for (int r = r0; r < r1; r++) {
        if (atomic_load_explicit(&j->failed, memory_order_relaxed)) break;
        int src_r = r;
        if (j->reorder_gdp) {
            // dst row r is (u, h, p) -> src row is (h, u, p)
            int hp_span = j->gdp_heads * j->gdp_per;
            int u = r / hp_span;
            int rem = r % hp_span;
            int h = rem / j->gdp_per;
            int p = rem % j->gdp_per;
            src_r = (h * j->gdp_r + u) * j->gdp_per + p;
        }
        const uint16_t *sp = j->src_bf16 + (size_t)src_r * (size_t)j->cols;
        uint8_t *dp = j->dst + (size_t)r * j->dst_row_bytes;
        if (j->out_type == T_Q8_0) {
            nc_quantize_bf16_row_q8_0(sp, dp, j->cols);
        } else if (j->out_type == T_Q4_K || j->out_type == T_Q5_K || j->out_type == T_Q6_K) {
            for (int k = 0; k < j->cols; k++) row_f32[k] = bf16_to_f32(sp[k]);
            if (j->out_type == T_Q4_K) nc_quantize_row_q4_K(row_f32, dp, j->cols);
            else if (j->out_type == T_Q5_K) nc_quantize_row_q5_K(row_f32, dp, j->cols);
            else nc_quantize_row_q6_K(row_f32, dp, j->cols);
        } else {
            memcpy(dp, sp, (size_t)j->cols * 2);
        }
    }
    free(row_f32);
    nc_ftz_restore(csr);
}

typedef struct {
    const nc_st_tensor * const *w_src;
    const nc_st_tensor * const *s_src;
    uint8_t                    *dst;
    int64_t                     rows;
    int64_t                     cols;
    size_t                      slice_bytes;
    int                         out_type;
    _Atomic int                 failed;
} nc_mxfp4_job;

static void nc_mxfp4_worker(void *ctx, int i0, int i1) {
    nc_mxfp4_job *j = (nc_mxfp4_job *)ctx;
    if (atomic_load_explicit(&j->failed, memory_order_relaxed)) return;
    if (j->out_type == T_MXFP4) {
        for (int i = i0; i < i1; i++) {
            nc_repack_mxfp4_matrix(j->w_src[i]->data, j->s_src[i]->data,
                                   j->dst + (size_t)i * j->slice_bytes,
                                   j->rows, j->cols);
        }
        return;
    }
    nc_fp_state csr = nc_ftz_clear();
    const size_t mx_row_bytes = ggml_row_size(T_MXFP4, j->cols);
    const size_t dst_row_bytes = ggml_row_size(j->out_type, j->cols);
    uint8_t *tmp_mx = nc_derive_test_alloc_fail("mxfp4_tmp") ? NULL : malloc(mx_row_bytes);
    float *row_f32 = nc_derive_test_alloc_fail("mxfp4_row") ? NULL : malloc((size_t)j->cols * sizeof(float));
    if (!tmp_mx || !row_f32) {
        free(tmp_mx);
        free(row_f32);
        nc_ftz_restore(csr);
        atomic_store_explicit(&j->failed, 1, memory_order_relaxed);
        return;
    }
    for (int i = i0; i < i1; i++) {
        if (atomic_load_explicit(&j->failed, memory_order_relaxed)) break;
        const uint8_t *wp = j->w_src[i]->data;
        const uint8_t *sp = j->s_src[i]->data;
        uint8_t *slice_dst = j->dst + (size_t)i * j->slice_bytes;
        for (int64_t r = 0; r < j->rows; r++) {
            nc_repack_mxfp4_matrix(wp + r * (j->cols / 2),
                                   sp + r * (j->cols / 32),
                                   tmp_mx, 1, j->cols);
            dequant_row_mxfp4_ref(tmp_mx, row_f32, (int)j->cols);
            uint8_t *dp = slice_dst + (size_t)r * dst_row_bytes;
            if (j->out_type == T_IQ3_XXS) nc_quantize_row_iq3_xxs(row_f32, dp, (int)j->cols);
            else                          nc_quantize_row_iq3_s(row_f32, dp, (int)j->cols);
        }
    }
    free(tmp_mx);
    free(row_f32);
    nc_ftz_restore(csr);
}

// ------------------------------------------------------------------
// GGUF v3 binary header writer helpers
// ------------------------------------------------------------------
typedef struct {
    FILE    *f;
    uint64_t pos;
    uint64_t n_kv;
    bool     ok;
} nc_gwriter;

static void nc_gw_bytes(nc_gwriter *w, const void *p, size_t n) {
    if (!w->ok || n == 0) return;
    if (fwrite(p, 1, n, w->f) != n) { w->ok = false; return; }
    w->pos += n;
}
static void nc_gw_u8 (nc_gwriter *w, uint8_t  v) { nc_gw_bytes(w, &v, 1); }
static void nc_gw_u32(nc_gwriter *w, uint32_t v) { nc_gw_bytes(w, &v, 4); }
static void nc_gw_i32(nc_gwriter *w, int32_t  v) { nc_gw_bytes(w, &v, 4); }
static void nc_gw_u64(nc_gwriter *w, uint64_t v) { nc_gw_bytes(w, &v, 8); }
static void nc_gw_f32(nc_gwriter *w, float    v) { nc_gw_bytes(w, &v, 4); }
static void nc_gw_str(nc_gwriter *w, const char *s) {
    uint64_t n = strlen(s);
    nc_gw_u64(w, n);
    nc_gw_bytes(w, s, (size_t)n);
}
static void nc_gw_kv_str(nc_gwriter *w, const char *k, const char *v) {
    w->n_kv++; nc_gw_str(w, k); nc_gw_u32(w, GGUF_T_STR); nc_gw_str(w, v);
}
static void nc_gw_kv_u32(nc_gwriter *w, const char *k, uint32_t v) {
    w->n_kv++; nc_gw_str(w, k); nc_gw_u32(w, GGUF_T_U32); nc_gw_u32(w, v);
}
static void nc_gw_kv_f32(nc_gwriter *w, const char *k, float v) {
    w->n_kv++; nc_gw_str(w, k); nc_gw_u32(w, GGUF_T_F32); nc_gw_f32(w, v);
}
static void nc_gw_kv_bool(nc_gwriter *w, const char *k, bool v) {
    w->n_kv++; nc_gw_str(w, k); nc_gw_u32(w, GGUF_T_BOOL); nc_gw_u8(w, v ? 1 : 0);
}
static void nc_gw_kv_arr_u32(nc_gwriter *w, const char *k, const uint32_t *a, uint64_t n) {
    w->n_kv++; nc_gw_str(w, k); nc_gw_u32(w, GGUF_T_ARR); nc_gw_u32(w, GGUF_T_U32); nc_gw_u64(w, n);
    nc_gw_bytes(w, a, (size_t)n * 4);
}
static void nc_gw_kv_arr_i32(nc_gwriter *w, const char *k, const int32_t *a, uint64_t n) {
    w->n_kv++; nc_gw_str(w, k); nc_gw_u32(w, GGUF_T_ARR); nc_gw_u32(w, GGUF_T_I32); nc_gw_u64(w, n);
    nc_gw_bytes(w, a, (size_t)n * 4);
}
static void nc_gw_kv_arr_u16(nc_gwriter *w, const char *k, const uint16_t *a, uint64_t n) {
    w->n_kv++; nc_gw_str(w, k); nc_gw_u32(w, GGUF_T_ARR); nc_gw_u32(w, GGUF_T_U16); nc_gw_u64(w, n);
    nc_gw_bytes(w, a, (size_t)n * 2);
}
static void nc_gw_kv_arr_f32(nc_gwriter *w, const char *k, const float *a, uint64_t n) {
    w->n_kv++; nc_gw_str(w, k); nc_gw_u32(w, GGUF_T_ARR); nc_gw_u32(w, GGUF_T_F32); nc_gw_u64(w, n);
    nc_gw_bytes(w, a, (size_t)n * 4);
}
static void nc_gw_kv_arr_str(nc_gwriter *w, const char *k, char *const *a, uint64_t n) {
    w->n_kv++; nc_gw_str(w, k); nc_gw_u32(w, GGUF_T_ARR); nc_gw_u32(w, GGUF_T_STR); nc_gw_u64(w, n);
    for (uint64_t i = 0; i < n; i++) nc_gw_str(w, a[i]);
}
static void nc_gw_pad(nc_gwriter *w, uint64_t target_pos) {
    static const uint8_t z[4096] = { 0 };
    while (w->ok && w->pos < target_pos) {
        uint64_t rem = target_pos - w->pos;
        size_t chunk = rem > sizeof z ? sizeof z : (size_t)rem;
        nc_gw_bytes(w, z, chunk);
    }
}

static bool nc_is_vision_tensor(const char *name) {
    return !strncmp(name, "vision_encoder.", 15) ||
           !strcmp(name, "pre_mm_projector_norm.weight") ||
           !strcmp(name, "patch_merger.merging_layer.weight") ||
           !strncmp(name, "vision_language_adapter.", 24);
}

static bool nc_ends_with(const char *s, const char *suf) {
    size_t sl = strlen(s), fl = strlen(suf);
    return sl >= fl && !strcmp(s + sl - fl, suf);
}

// ------------------------------------------------------------------
// Main NemoChonk foundry ingestion entry point
// ------------------------------------------------------------------
int nemochonk_derive_ingest(const nemochonk_derive_opts *opts) {
    if (!opts || !opts->src_path || !opts->out_path) return 1;
    int dense_quant = opts->dense_quant ? opts->dense_quant : T_Q8_0;
    int gate_quant = opts->gate_quant ? opts->gate_quant : T_BF16;
    int warm_quant = opts->warm_quant ? opts->warm_quant : T_MXFP4;
    int embd_quant = opts->embd_quant ? opts->embd_quant
                   : (opts->protect_spine && dense_quant == T_Q6_K ? T_Q8_0
                     : ((dense_quant == T_Q4_K || dense_quant == T_Q5_K) ? T_Q6_K : dense_quant));
    if (opts->protect_spine && (dense_quant == T_Q4_K || dense_quant == T_Q5_K ||
                                embd_quant == T_Q4_K || embd_quant == T_Q5_K)) {
        fprintf(stderr, "error: nemochonk --protect-spine requires bulk dense/shared (--quant) and "
                "embedding/head (--embd-quant) precision to stay >= q6_k (got %s / %s)\n",
                ggml_type_name(dense_quant), ggml_type_name(embd_quant));
        return 1;
    }
    if (dense_quant != T_Q8_0 && dense_quant != T_BF16 &&
        dense_quant != T_Q6_K && dense_quant != T_Q5_K && dense_quant != T_Q4_K) {
        fprintf(stderr, "error: nemochonk bulk dense/shared quantization supports bf16, q8_0, q6_k, q5_k, or q4_k (got %s)\n",
                ggml_type_name(dense_quant));
        return 1;
    }
    if (embd_quant != T_Q8_0 && embd_quant != T_BF16 &&
        embd_quant != T_Q6_K && embd_quant != T_Q5_K && embd_quant != T_Q4_K) {
        fprintf(stderr, "error: nemochonk --embd-quant supports bf16, q8_0, q6_k, q5_k, or q4_k (got %s)\n",
                ggml_type_name(embd_quant));
        return 1;
    }
    if (gate_quant != T_BF16 && gate_quant != T_Q8_0) {
        fprintf(stderr, "error: nemochonk GDP alpha/beta and indexer projections must stay >= 8-bit (bf16 or q8_0)\n");
        return 1;
    }
    if (warm_quant != T_MXFP4 && warm_quant != T_IQ3_XXS && warm_quant != T_IQ3_S) {
        fprintf(stderr, "error: nemochonk --warm-quant supports mxfp4, iq3_xxs, or iq3_s (got %s)\n",
                ggml_type_name(warm_quant));
        return 1;
    }

    f16_init();
    double t_start = plat_now();

    nc_st_store st;
    if (!nc_st_open(&st, opts->src_path)) {
        nc_st_close(&st);
        return 1;
    }

    char params_path[4096];
    snprintf(params_path, sizeof params_path, "%s/params.json", st.dir);
    nc_hparams hp;
    if (!nc_parse_params_json(params_path, opts->no_mtp, &hp)) {
        nc_st_close(&st);
        return 1;
    }

    const bool dense_k256 = (dense_quant == T_Q4_K || dense_quant == T_Q5_K || dense_quant == T_Q6_K);
    const bool embd_k256  = (embd_quant  == T_Q4_K || embd_quant  == T_Q5_K || embd_quant  == T_Q6_K);
    const int gdp_vdim_chk = hp.gdp_v_heads * hp.gdp_v_dim;
    const int mqa_qdim_chk = hp.n_heads * hp.head_dim;
    if ((embd_k256 && (hp.dim & 255) != 0) ||
        (dense_k256 && (((hp.dim | hp.hidden_dim | hp.moe_latent_dim | hp.expert_hidden_dim |
                          gdp_vdim_chk | mqa_qdim_chk) & 255) != 0)) ||
        (warm_quant != T_MXFP4 && (((hp.moe_latent_dim | hp.expert_hidden_dim) & 255) != 0))) {
        fprintf(stderr, "error: 256-element K-quant/IQ3 quantization requires NemoChonk matrix inner dimensions divisible by 256\n");
        nc_st_close(&st);
        return 1;
    }

    // Audit raw safetensors accounting: count vision stripped & companion qscale skipped
    uint64_t n_vision_stripped = 0, bytes_vision_stripped = 0;
    uint64_t n_qscale_skipped = 0;
    uint64_t n_mtp_skipped = 0;
    for (int i = 0; i < st.n_tensors; i++) {
        const nc_st_tensor *t = &st.tensors[i];
        if (nc_is_vision_tensor(t->name)) {
            n_vision_stripped++;
            bytes_vision_stripped += t->nbytes;
        } else if (opts->no_mtp && (!strncmp(t->name, "mtp_", 4))) {
            n_mtp_skipped++;
        } else if (nc_ends_with(t->name, ".qscale_weight")) {
            n_qscale_skipped++;
        }
    }

    int hot_trunk = opts->hot_experts;
    if (hot_trunk < 0) {
        hot_trunk = hp.n_expert == 512 ? 60 : (hp.n_expert >= 8 ? hp.n_expert / 8 : 1);
    }
    if (hot_trunk < 0 || hot_trunk > hp.n_expert) {
        fprintf(stderr, "error: --hot-experts %d is outside [0, %d]\n", hot_trunk, hp.n_expert);
        nc_st_close(&st);
        return 1;
    }

    // Load tekken.json vocabulary (or build synthetic vocab for lightweight unit-test fixtures)
    nc_vocab vocab;
    char tekken_path[4096];
    snprintf(tekken_path, sizeof tekken_path, "%s/tekken.json", st.dir);
    bool vocab_ok = plat_file_readable(tekken_path)
                  ? nc_load_tekken_vocab(tekken_path, hp.vocab_size, &vocab)
                  : nc_build_synthetic_vocab(hp.vocab_size, &vocab);
    if (!vocab_ok) {
        nc_st_close(&st);
        return 1;
    }

    double *profile_scores = NULL;
    if (opts->hot_profile_path) {
        profile_scores = calloc((size_t)hp.n_blocks * (size_t)hp.n_expert, sizeof(double));
        if (!profile_scores || !nc_load_hot_profile(opts->hot_profile_path, hp.n_blocks, hp.n_expert, profile_scores)) {
            free(profile_scores);
            nc_vocab_free(&vocab);
            nc_st_close(&st);
            return 1;
        }
    }

    // Deterministic uint16_t[E] router permutation & physical slot ordering per block
    uint16_t *perm_all  = calloc((size_t)hp.n_blocks * (size_t)hp.n_expert, sizeof(uint16_t));
    uint16_t *order_all = calloc((size_t)hp.n_blocks * (size_t)hp.n_expert, sizeof(uint16_t));
    uint16_t *hot_arr   = calloc((size_t)hp.n_blocks, sizeof(uint16_t));
    const nc_st_tensor ***exp_w1_src = calloc((size_t)hp.n_blocks, sizeof(*exp_w1_src));
    const nc_st_tensor ***exp_s1_src = calloc((size_t)hp.n_blocks, sizeof(*exp_s1_src));
    const nc_st_tensor ***exp_w2_src = calloc((size_t)hp.n_blocks, sizeof(*exp_w2_src));
    const nc_st_tensor ***exp_s2_src = calloc((size_t)hp.n_blocks, sizeof(*exp_s2_src));

    nc_tensor_plan plan = { 0 };
    bool ok = perm_all && order_all && hot_arr && exp_w1_src && exp_s1_src && exp_w2_src && exp_s2_src;

    const nc_st_tensor *st_tok  = nc_st_find(&st, "tok_embeddings.weight");
    const nc_st_tensor *st_out  = nc_st_find(&st, "output.weight");
    const nc_st_tensor *st_norm = nc_st_find(&st, "norm.weight");
    const nc_st_tensor *st_hcr  = nc_st_find(&st, "wide_residual_readout.read_logit");
    ok = ok && nc_check_src(st_tok,  "token_embd.weight",  NC_ST_BF16, 2, hp.vocab_size, hp.dim)
            && nc_check_src(st_out,  "output.weight",      NC_ST_BF16, 2, hp.vocab_size, hp.dim)
            && nc_check_src(st_norm, "output_norm.weight", NC_ST_BF16, 1, hp.dim, 1)
            && nc_check_src(st_hcr,  "hc_head_read.weight", NC_ST_BF16, 1, hp.hc_count, 1);

    if (ok) {
        nc_out_tensor *t;
        t = nc_plan_push(&plan, "token_embd.weight", embd_quant, 2, (uint64_t)hp.dim, (uint64_t)hp.vocab_size, 1, false, NC_OP_DIRECT_2D);
        if (t) t->src0 = st_tok; else ok = false;
        t = nc_plan_push(&plan, "output.weight", embd_quant, 2, (uint64_t)hp.dim, (uint64_t)hp.vocab_size, 1, false, NC_OP_DIRECT_2D);
        if (t) t->src0 = st_out; else ok = false;
        t = nc_plan_push(&plan, "output_norm.weight", T_BF16, 1, (uint64_t)hp.dim, 1, 1, false, NC_OP_COPY_1D);
        if (t) t->src0 = st_norm; else ok = false;
        t = nc_plan_push(&plan, "hc_head_read.weight", T_BF16, 1, (uint64_t)hp.hc_count, 1, 1, false, NC_OP_SIGMOID_1D);
        if (t) { t->src0 = st_hcr; t->op_scale = 1.0f; } else ok = false;
    }

    uint64_t n_q8_matrices = (embd_quant == T_Q8_0) ? 2 : 0;
    uint64_t n_bf16_tensors = (embd_quant == T_BF16) ? 4 : 2;
    uint64_t n_f32_tensors = 0;
    uint64_t n_mxfp4_experts_trunk = 0, n_mxfp4_experts_mtp = 0;

    for (int b = 0; ok && b < hp.n_blocks; b++) {
        const bool is_mtp = b >= hp.n_trunk;
        char nm[128];
        nc_out_tensor *t;

        const nc_st_tensor *an = nc_find_blk_src(&st, &hp, b, "attention_norm.weight");
        if (!nc_check_src(an, "attn_norm.weight", NC_ST_BF16, 1, hp.dim, 1)) { ok = false; break; }
        snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", b);
        t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.dim, 1, 1, false, NC_OP_COPY_1D);
        if (t) { t->src0 = an; n_bf16_tensors++; } else { ok = false; break; }

        if (!is_mtp) {
            const nc_st_tensor *ar = nc_find_blk_src(&st, &hp, b, "attention_connection.reader.read_logit");
            const nc_st_tensor *aw = nc_find_blk_src(&st, &hp, b, "attention_connection.writer.write_logit");
            const nc_st_tensor *am = nc_find_blk_src(&st, &hp, b, "attention_connection.writer.discount.retention_logit");
            if (!nc_check_src(ar, "hc_attn_read", NC_ST_BF16, 1, hp.hc_count, 1) ||
                !nc_check_src(aw, "hc_attn_write", NC_ST_BF16, 1, hp.hc_count, 1) ||
                !nc_check_src(am, "hc_attn_mix", NC_ST_BF16, 1, hp.hc_count, 1)) { ok = false; break; }
            snprintf(nm, sizeof nm, "blk.%d.hc_attn_read.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.hc_count, 1, 1, false, NC_OP_SIGMOID_1D);
            if (t) { t->src0 = ar; t->op_scale = 1.0f; n_bf16_tensors++; } else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.hc_attn_write.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.hc_count, 1, 1, false, NC_OP_SIGMOID_1D);
            if (t) { t->src0 = aw; t->op_scale = 2.0f; n_bf16_tensors++; } else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.hc_attn_mix.weight", b);
            t = nc_plan_push(&plan, nm, T_F32, 2, (uint64_t)hp.hc_count, (uint64_t)hp.hc_count, 1, false, NC_OP_RETENTION_2D);
            if (t) { t->src0 = am; t->op_scale = hp.max_forget; n_f32_tensors++; } else ok = false;
        } else {
            const nc_st_tensor *eh = nc_st_find(&st, "mtp_linear.weight");
            const nc_st_tensor *en = nc_st_find(&st, "mtp_norm_e.weight");
            const nc_st_tensor *hn = nc_st_find(&st, "mtp_norm_h.weight");
            const nc_st_tensor *sn = nc_st_find(&st, "mtp_norm.weight");
            if (!nc_check_src(eh, "nextn.eh_proj.weight", NC_ST_BF16, 2, hp.dim, 2 * hp.dim) ||
                !nc_check_src(en, "nextn.enorm.weight", NC_ST_BF16, 1, hp.dim, 1) ||
                !nc_check_src(hn, "nextn.hnorm.weight", NC_ST_BF16, 1, hp.dim, 1) ||
                !nc_check_src(sn, "nextn.shared_head.norm.weight", NC_ST_BF16, 1, hp.dim, 1)) { ok = false; break; }
            snprintf(nm, sizeof nm, "blk.%d.nextn.eh_proj.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)(2 * hp.dim), (uint64_t)hp.dim, 1, false, NC_OP_DIRECT_2D);
            if (t) { t->src0 = eh; if (dense_quant == T_Q8_0) n_q8_matrices++; else if (dense_quant == T_BF16) n_bf16_tensors++; } else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.nextn.enorm.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.dim, 1, 1, false, NC_OP_COPY_1D);
            if (t) { t->src0 = en; n_bf16_tensors++; } else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.nextn.hnorm.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.dim, 1, 1, false, NC_OP_COPY_1D);
            if (t) { t->src0 = hn; n_bf16_tensors++; } else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.nextn.shared_head.norm.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.dim, 1, 1, false, NC_OP_COPY_1D);
            if (t) { t->src0 = sn; n_bf16_tensors++; } else ok = false;
        }
        if (!ok) break;

        if (hp.block_mixer[b] == 'M') {
            const int H = hp.gdp_qk_heads;
            const int R = hp.gdp_householder;
            const int qdim = H * hp.gdp_qk_dim;
            const int vdim = H * hp.gdp_v_dim;
            const int cdim = qdim + R * (qdim + vdim);

            const nc_st_tensor *wq  = nc_find_blk_src(&st, &hp, b, "attention.wq.weight");
            const nc_st_tensor *wk  = nc_find_blk_src(&st, &hp, b, "attention.wk.weight");
            const nc_st_tensor *wv  = nc_find_blk_src(&st, &hp, b, "attention.wv.weight");
            const nc_st_tensor *wg  = nc_find_blk_src(&st, &hp, b, "attention.wo_gate.weight");
            const nc_st_tensor *wo  = nc_find_blk_src(&st, &hp, b, "attention.wo.weight");
            const nc_st_tensor *qc  = nc_find_blk_src(&st, &hp, b, "attention.q_conv1d.weight");
            const nc_st_tensor *kc  = nc_find_blk_src(&st, &hp, b, "attention.k_conv1d.weight");
            const nc_st_tensor *vc  = nc_find_blk_src(&st, &hp, b, "attention.v_conv1d.weight");
            const nc_st_tensor *wd  = nc_find_blk_src(&st, &hp, b, "attention.w_decay.weight");
            const nc_st_tensor *wb  = nc_find_blk_src(&st, &hp, b, "attention.w_beta.weight");
            const nc_st_tensor *al  = nc_find_blk_src(&st, &hp, b, "attention.decay.A_log");
            const nc_st_tensor *dtb = nc_find_blk_src(&st, &hp, b, "attention.decay.dt_bias");
            const nc_st_tensor *on  = nc_find_blk_src(&st, &hp, b, "attention.o_norm.weight");

            if (!nc_check_src(wq,  "gdp.wq", NC_ST_BF16, 2, qdim, hp.dim) ||
                !nc_check_src(wk,  "gdp.wk", NC_ST_BF16, 2, qdim * R, hp.dim) ||
                !nc_check_src(wv,  "gdp.wv", NC_ST_BF16, 2, vdim * R, hp.dim) ||
                !nc_check_src(wg,  "gdp.wo_gate", NC_ST_BF16, 2, vdim, hp.dim) ||
                !nc_check_src(wo,  "gdp.wo", NC_ST_BF16, 2, hp.dim, vdim) ||
                !nc_check_src(qc,  "gdp.q_conv1d", NC_ST_BF16, 2, qdim, hp.gdp_conv_k) ||
                !nc_check_src(kc,  "gdp.k_conv1d", NC_ST_BF16, 2, qdim * R, hp.gdp_conv_k) ||
                !nc_check_src(vc,  "gdp.v_conv1d", NC_ST_BF16, 2, vdim * R, hp.gdp_conv_k) ||
                !nc_check_src(wd,  "gdp.w_decay", NC_ST_BF16, 2, H, hp.dim) ||
                !nc_check_src(wb,  "gdp.w_beta", NC_ST_BF16, 2, H * R, hp.dim) ||
                !nc_check_src(al,  "gdp.A_log", NC_ST_BF16, 1, H, 1) ||
                !nc_check_src(dtb, "gdp.dt_bias", NC_ST_BF16, 1, H, 1) ||
                !nc_check_src(on,  "gdp.o_norm", NC_ST_BF16, 1, vdim, 1)) {
                ok = false; break;
            }

            snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)hp.dim, (uint64_t)qdim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = wq; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)hp.dim, (uint64_t)(qdim * R), 1, false, NC_OP_REORDER_GDP);
            if (t) t->src0 = wk; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)hp.dim, (uint64_t)(vdim * R), 1, false, NC_OP_REORDER_GDP);
            if (t) t->src0 = wv; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.attn_gate.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)hp.dim, (uint64_t)vdim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = wg; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)vdim, (uint64_t)hp.dim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = wo; else ok = false;
            if (dense_quant == T_Q8_0) n_q8_matrices += 5; else if (dense_quant == T_BF16) n_bf16_tensors += 5;

            snprintf(nm, sizeof nm, "blk.%d.ssm_conv1d.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 2, (uint64_t)hp.gdp_conv_k, (uint64_t)cdim, 1, false, NC_OP_SSM_CONV1D);
            if (t) { t->src0 = qc; t->src1 = kc; t->src2 = vc; n_bf16_tensors++; } else ok = false;

            snprintf(nm, sizeof nm, "blk.%d.ssm_alpha.weight", b);
            t = nc_plan_push(&plan, nm, gate_quant, 2, (uint64_t)hp.dim, (uint64_t)H, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = wd; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.ssm_beta.weight", b);
            t = nc_plan_push(&plan, nm, gate_quant, 2, (uint64_t)hp.dim, (uint64_t)(H * R), 1, false, NC_OP_REORDER_GDP);
            if (t) t->src0 = wb; else ok = false;
            if (gate_quant == T_Q8_0) n_q8_matrices += 2; else n_bf16_tensors += 2;

            snprintf(nm, sizeof nm, "blk.%d.ssm_a", b);
            t = nc_plan_push(&plan, nm, T_F32, 1, (uint64_t)H, 1, 1, false, NC_OP_NEG_EXP_1D);
            if (t) { t->src0 = al; n_f32_tensors++; } else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.ssm_dt.bias", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)H, 1, 1, false, NC_OP_COPY_1D);
            if (t) { t->src0 = dtb; n_bf16_tensors++; } else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.ssm_norm.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)vdim, 1, 1, false, NC_OP_COPY_1D);
            if (t) { t->src0 = on; n_bf16_tensors++; } else ok = false;
        } else {
            const int qdim = hp.n_heads * hp.head_dim;
            const int kvdim = hp.n_kv_heads * hp.head_dim;
            const int iqdim = hp.dsa_heads * hp.dsa_dim;

            const nc_st_tensor *wq  = nc_find_blk_src(&st, &hp, b, "attention.wq.weight");
            const nc_st_tensor *wk  = nc_find_blk_src(&st, &hp, b, "attention.wk.weight");
            const nc_st_tensor *wv  = nc_find_blk_src(&st, &hp, b, "attention.wv.weight");
            const nc_st_tensor *wo  = nc_find_blk_src(&st, &hp, b, "attention.wo.weight");
            const nc_st_tensor *iqn = nc_find_blk_src(&st, &hp, b, "attention.indexer.q_input_norm.weight");
            const nc_st_tensor *iqb = nc_find_blk_src(&st, &hp, b, "attention.indexer.q_input_norm.bias");
            const nc_st_tensor *ikn = nc_find_blk_src(&st, &hp, b, "attention.indexer.k_norm.weight");
            const nc_st_tensor *ikb = nc_find_blk_src(&st, &hp, b, "attention.indexer.k_norm.bias");
            const nc_st_tensor *wqb = nc_find_blk_src(&st, &hp, b, "attention.indexer.wq_b.weight");
            const nc_st_tensor *iwk = nc_find_blk_src(&st, &hp, b, "attention.indexer.wk.weight");
            const nc_st_tensor *iwp = nc_find_blk_src(&st, &hp, b, "attention.indexer.weights_proj.weight");

            if (!nc_check_src(wq,  "mqa.wq", NC_ST_BF16, 2, qdim, hp.dim) ||
                !nc_check_src(wk,  "mqa.wk", NC_ST_BF16, 2, kvdim, hp.dim) ||
                !nc_check_src(wv,  "mqa.wv", NC_ST_BF16, 2, kvdim, hp.dim) ||
                !nc_check_src(wo,  "mqa.wo", NC_ST_BF16, 2, hp.dim, qdim) ||
                !nc_check_src(iqn, "indexer.q_norm.weight", NC_ST_BF16, 1, hp.dim, 1) ||
                !nc_check_src(iqb, "indexer.q_norm.bias", NC_ST_BF16, 1, hp.dim, 1) ||
                !nc_check_src(ikn, "indexer.k_norm.weight", NC_ST_BF16, 1, hp.dsa_dim, 1) ||
                !nc_check_src(ikb, "indexer.k_norm.bias", NC_ST_BF16, 1, hp.dsa_dim, 1) ||
                !nc_check_src(wqb, "indexer.wq_b.weight", NC_ST_BF16, 2, iqdim, hp.dim) ||
                !nc_check_src(iwk, "indexer.wk.weight", NC_ST_BF16, 2, hp.dsa_dim, hp.dim) ||
                !nc_check_src(iwp, "indexer.weights_proj.weight", NC_ST_BF16, 2, hp.dsa_heads, hp.dim)) {
                ok = false; break;
            }

            snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)hp.dim, (uint64_t)qdim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = wq; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)hp.dim, (uint64_t)kvdim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = wk; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)hp.dim, (uint64_t)kvdim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = wv; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)qdim, (uint64_t)hp.dim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = wo; else ok = false;
            if (dense_quant == T_Q8_0) n_q8_matrices += 4; else if (dense_quant == T_BF16) n_bf16_tensors += 4;

            snprintf(nm, sizeof nm, "blk.%d.indexer.q_norm.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.dim, 1, 1, false, NC_OP_COPY_1D);
            if (t) t->src0 = iqn; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.indexer.q_norm.bias", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.dim, 1, 1, false, NC_OP_COPY_1D);
            if (t) t->src0 = iqb; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.indexer.k_norm.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.dsa_dim, 1, 1, false, NC_OP_COPY_1D);
            if (t) t->src0 = ikn; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.indexer.k_norm.bias", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.dsa_dim, 1, 1, false, NC_OP_COPY_1D);
            if (t) t->src0 = ikb; else ok = false;
            n_bf16_tensors += 4;

            snprintf(nm, sizeof nm, "blk.%d.indexer.attn_q_b.weight", b);
            t = nc_plan_push(&plan, nm, gate_quant, 2, (uint64_t)hp.dim, (uint64_t)iqdim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = wqb; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.indexer.attn_k.weight", b);
            t = nc_plan_push(&plan, nm, gate_quant, 2, (uint64_t)hp.dim, (uint64_t)hp.dsa_dim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = iwk; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.indexer.proj.weight", b);
            t = nc_plan_push(&plan, nm, gate_quant, 2, (uint64_t)hp.dim, (uint64_t)hp.dsa_heads, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = iwp; else ok = false;
            if (gate_quant == T_Q8_0) n_q8_matrices += 3; else n_bf16_tensors += 3;
        }
        if (!ok || !hp.block_ffn[b]) continue;

        const nc_st_tensor *fn = nc_find_blk_src(&st, &hp, b, "ffn_norm.weight");
        if (!nc_check_src(fn, "ffn_norm.weight", NC_ST_BF16, 1, hp.dim, 1)) { ok = false; break; }
        snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", b);
        t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.dim, 1, 1, false, NC_OP_COPY_1D);
        if (t) { t->src0 = fn; n_bf16_tensors++; } else ok = false;

        if (!is_mtp) {
            const nc_st_tensor *fr = nc_find_blk_src(&st, &hp, b, "ffn_connection.reader.read_logit");
            const nc_st_tensor *fw = nc_find_blk_src(&st, &hp, b, "ffn_connection.writer.write_logit");
            const nc_st_tensor *fm = nc_find_blk_src(&st, &hp, b, "ffn_connection.writer.discount.retention_logit");
            if (!nc_check_src(fr, "hc_ffn_read", NC_ST_BF16, 1, hp.hc_count, 1) ||
                !nc_check_src(fw, "hc_ffn_write", NC_ST_BF16, 1, hp.hc_count, 1) ||
                !nc_check_src(fm, "hc_ffn_mix", NC_ST_BF16, 1, hp.hc_count, 1)) { ok = false; break; }
            snprintf(nm, sizeof nm, "blk.%d.hc_ffn_read.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.hc_count, 1, 1, false, NC_OP_SIGMOID_1D);
            if (t) { t->src0 = fr; t->op_scale = 1.0f; n_bf16_tensors++; } else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.hc_ffn_write.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.hc_count, 1, 1, false, NC_OP_SIGMOID_1D);
            if (t) { t->src0 = fw; t->op_scale = 2.0f; n_bf16_tensors++; } else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.hc_ffn_mix.weight", b);
            t = nc_plan_push(&plan, nm, T_F32, 2, (uint64_t)hp.hc_count, (uint64_t)hp.hc_count, 1, false, NC_OP_RETENTION_2D);
            if (t) { t->src0 = fm; t->op_scale = hp.max_forget; n_f32_tensors++; } else ok = false;
        }

        if (hp.block_ffn[b] == '-') {
            const nc_st_tensor *w1 = nc_find_blk_src(&st, &hp, b, "ffn.ffn.w1.weight");
            const nc_st_tensor *w2 = nc_find_blk_src(&st, &hp, b, "ffn.ffn.w2.weight");
            if (!nc_check_src(w1, "ffn_up.weight", NC_ST_BF16, 2, hp.hidden_dim, hp.dim) ||
                !nc_check_src(w2, "ffn_down.weight", NC_ST_BF16, 2, hp.dim, hp.hidden_dim)) {
                ok = false; break;
            }
            snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)hp.dim, (uint64_t)hp.hidden_dim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = w1; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)hp.hidden_dim, (uint64_t)hp.dim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = w2; else ok = false;
            if (dense_quant == T_Q8_0) n_q8_matrices += 2; else if (dense_quant == T_BF16) n_bf16_tensors += 2;
        } else if (hp.block_ffn[b] == 'E') {
            if (!is_mtp) {
                const nc_st_tensor *mr = nc_find_blk_src(&st, &hp, b, "shortcut_moe_reader.read_logit");
                if (!nc_check_src(mr, "hc_moe_read.weight", NC_ST_BF16, 1, hp.hc_count, 1)) { ok = false; break; }
                snprintf(nm, sizeof nm, "blk.%d.hc_moe_read.weight", b);
                t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.hc_count, 1, 1, false, NC_OP_SIGMOID_1D);
                if (t) { t->src0 = mr; t->op_scale = 1.0f; n_bf16_tensors++; } else ok = false;
            }
            const nc_st_tensor *pn  = nc_find_blk_src(&st, &hp, b, "shortcut_moe_pre_norm.weight");
            const nc_st_tensor *gt  = nc_find_blk_src(&st, &hp, b, "gate.weight");
            const nc_st_tensor *rb  = nc_find_blk_src(&st, &hp, b, "router_biases");
            const nc_st_tensor *ld  = nc_find_blk_src(&st, &hp, b, "routed_expert_down_proj.weight");
            const nc_st_tensor *rn  = nc_find_blk_src(&st, &hp, b, "routed_expert_norm.weight");
            const nc_st_tensor *lu  = nc_find_blk_src(&st, &hp, b, "routed_expert_up_proj.weight");
            const nc_st_tensor *sw1 = nc_find_blk_src(&st, &hp, b, "shared_experts.w1.weight");
            const nc_st_tensor *sw2 = nc_find_blk_src(&st, &hp, b, "shared_experts.w2.weight");

            if (!nc_check_src(pn,  "ffn_pre_exp_norm.weight", NC_ST_BF16, 1, hp.dim, 1) ||
                !nc_check_src(gt,  "ffn_gate_inp.weight", NC_ST_BF16, 2, hp.n_expert, hp.dim) ||
                !rb || rb->n_dims != 1 || rb->shape[0] != hp.n_expert ||
                (rb->dtype != NC_ST_F32 && rb->dtype != NC_ST_BF16) ||
                !nc_check_src(ld,  "ffn_latent_down.weight", NC_ST_BF16, 2, hp.moe_latent_dim, hp.dim) ||
                !nc_check_src(rn,  "ffn_routed_norm.weight", NC_ST_BF16, 1, hp.moe_latent_dim, 1) ||
                !nc_check_src(lu,  "ffn_latent_up.weight", NC_ST_BF16, 2, hp.dim, hp.moe_latent_dim) ||
                !nc_check_src(sw1, "ffn_up_shexp.weight", NC_ST_BF16, 2, hp.expert_hidden_dim, hp.dim) ||
                !nc_check_src(sw2, "ffn_down_shexp.weight", NC_ST_BF16, 2, hp.dim, hp.expert_hidden_dim)) {
                fprintf(stderr, "error: invalid Shortcut-MoE non-expert tensors on block %d\n", b);
                ok = false; break;
            }

            snprintf(nm, sizeof nm, "blk.%d.ffn_pre_exp_norm.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.dim, 1, 1, false, NC_OP_COPY_1D);
            if (t) { t->src0 = pn; n_bf16_tensors++; } else ok = false;

            // Router ALWAYS preserved in BF16
            snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 2, (uint64_t)hp.dim, (uint64_t)hp.n_expert, 1, false, NC_OP_DIRECT_2D);
            if (t) { t->src0 = gt; n_bf16_tensors++; } else ok = false;

            snprintf(nm, sizeof nm, "blk.%d.exp_probs_b.bias", b);
            t = nc_plan_push(&plan, nm, T_F32, 1, (uint64_t)hp.n_expert, 1, 1, false, NC_OP_COPY_1D);
            if (t) { t->src0 = rb; n_f32_tensors++; } else ok = false;

            snprintf(nm, sizeof nm, "blk.%d.ffn_latent_down.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)hp.dim, (uint64_t)hp.moe_latent_dim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = ld; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.ffn_routed_norm.weight", b);
            t = nc_plan_push(&plan, nm, T_BF16, 1, (uint64_t)hp.moe_latent_dim, 1, 1, false, NC_OP_COPY_1D);
            if (t) { t->src0 = rn; n_bf16_tensors++; } else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.ffn_latent_up.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)hp.moe_latent_dim, (uint64_t)hp.dim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = lu; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.ffn_up_shexp.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)hp.dim, (uint64_t)hp.expert_hidden_dim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = sw1; else ok = false;
            snprintf(nm, sizeof nm, "blk.%d.ffn_down_shexp.weight", b);
            t = nc_plan_push(&plan, nm, dense_quant, 2, (uint64_t)hp.expert_hidden_dim, (uint64_t)hp.dim, 1, false, NC_OP_DIRECT_2D);
            if (t) t->src0 = sw2; else ok = false;
            if (dense_quant == T_Q8_0) n_q8_matrices += 4; else if (dense_quant == T_BF16) n_bf16_tensors += 4;

            // Compute deterministic uint16_t[E] router permutation for block b
            uint16_t *bperm  = perm_all  + (size_t)b * (size_t)hp.n_expert;
            uint16_t *border = order_all + (size_t)b * (size_t)hp.n_expert;
            const double *prof_row = profile_scores ? profile_scores + (size_t)b * (size_t)hp.n_expert : NULL;
            nc_compute_block_perm(&hp, st_tok, pn, gt, rb, prof_row, bperm, border);

            // Bind all E routed expert MXFP4 weight + UE8M0 weight_scale tensors in physical slot order
            exp_w1_src[b] = calloc((size_t)hp.n_expert, sizeof(nc_st_tensor *));
            exp_s1_src[b] = calloc((size_t)hp.n_expert, sizeof(nc_st_tensor *));
            exp_w2_src[b] = calloc((size_t)hp.n_expert, sizeof(nc_st_tensor *));
            exp_s2_src[b] = calloc((size_t)hp.n_expert, sizeof(nc_st_tensor *));
            if (!exp_w1_src[b] || !exp_s1_src[b] || !exp_w2_src[b] || !exp_s2_src[b]) { ok = false; break; }

            for (int slot = 0; slot < hp.n_expert; slot++) {
                int eid = border[slot];
                char esuf[96];
                snprintf(esuf, sizeof esuf, "experts.%d.w1.weight", eid);
                const nc_st_tensor *ew1 = nc_find_blk_src(&st, &hp, b, esuf);
                snprintf(esuf, sizeof esuf, "experts.%d.w1.weight_scale", eid);
                const nc_st_tensor *es1 = nc_find_blk_src(&st, &hp, b, esuf);
                snprintf(esuf, sizeof esuf, "experts.%d.w2.weight", eid);
                const nc_st_tensor *ew2 = nc_find_blk_src(&st, &hp, b, esuf);
                snprintf(esuf, sizeof esuf, "experts.%d.w2.weight_scale", eid);
                const nc_st_tensor *es2 = nc_find_blk_src(&st, &hp, b, esuf);

                if (!nc_check_src(ew1, "expert.w1.weight", NC_ST_U8, 2, hp.expert_hidden_dim, hp.moe_latent_dim / 2) ||
                    !nc_check_src(es1, "expert.w1.weight_scale", NC_ST_U8, 2, hp.expert_hidden_dim, hp.moe_latent_dim / 32) ||
                    !nc_check_src(ew2, "expert.w2.weight", NC_ST_U8, 2, hp.moe_latent_dim, hp.expert_hidden_dim / 2) ||
                    !nc_check_src(es2, "expert.w2.weight_scale", NC_ST_U8, 2, hp.moe_latent_dim, hp.expert_hidden_dim / 32)) {
                    ok = false; break;
                }
                exp_w1_src[b][slot] = ew1;
                exp_s1_src[b][slot] = es1;
                exp_w2_src[b][slot] = ew2;
                exp_s2_src[b][slot] = es2;
            }
            if (!ok) break;

            if (is_mtp) n_mxfp4_experts_mtp += (uint64_t)hp.n_expert;
            else        n_mxfp4_experts_trunk += (uint64_t)hp.n_expert;

            // MTP drafter experts stay 100% GPU-resident (`exps_hot = E`) so 3-token
            // GPU MTP drafting has zero CPU/PCIe wait; trunk MoE splits `hot_trunk` / `E - hot_trunk`.
            int b_hot = is_mtp ? hp.n_expert : hot_trunk;
            int b_warm = hp.n_expert - b_hot;
            int b_warm_type = is_mtp ? T_MXFP4 : warm_quant;
            hot_arr[b] = (uint16_t)b_hot;

            if (b_hot == 0) {
                // Unsplit GGUF-compatible tensor names in warm DDR5 region
                snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps.weight", b);
                t = nc_plan_push(&plan, nm, b_warm_type, 3, (uint64_t)hp.moe_latent_dim, (uint64_t)hp.expert_hidden_dim, (uint64_t)hp.n_expert, true, NC_OP_MXFP4_STACK);
                if (t) { t->block_idx = b; t->is_w2 = false; t->slot_start = 0; t->slot_count = hp.n_expert; } else ok = false;
                snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", b);
                t = nc_plan_push(&plan, nm, b_warm_type, 3, (uint64_t)hp.expert_hidden_dim, (uint64_t)hp.moe_latent_dim, (uint64_t)hp.n_expert, true, NC_OP_MXFP4_STACK);
                if (t) { t->block_idx = b; t->is_w2 = true; t->slot_start = 0; t->slot_count = hp.n_expert; } else ok = false;
            } else {
                snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps_hot.weight", b);
                t = nc_plan_push(&plan, nm, T_MXFP4, 3, (uint64_t)hp.moe_latent_dim, (uint64_t)hp.expert_hidden_dim, (uint64_t)b_hot, false, NC_OP_MXFP4_STACK);
                if (t) { t->block_idx = b; t->is_w2 = false; t->slot_start = 0; t->slot_count = b_hot; } else ok = false;
                snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps_hot.weight", b);
                t = nc_plan_push(&plan, nm, T_MXFP4, 3, (uint64_t)hp.expert_hidden_dim, (uint64_t)hp.moe_latent_dim, (uint64_t)b_hot, false, NC_OP_MXFP4_STACK);
                if (t) { t->block_idx = b; t->is_w2 = true; t->slot_start = 0; t->slot_count = b_hot; } else ok = false;
                if (b_warm > 0) {
                    snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps_warm.weight", b);
                    t = nc_plan_push(&plan, nm, b_warm_type, 3, (uint64_t)hp.moe_latent_dim, (uint64_t)hp.expert_hidden_dim, (uint64_t)b_warm, true, NC_OP_MXFP4_STACK);
                    if (t) { t->block_idx = b; t->is_w2 = false; t->slot_start = b_hot; t->slot_count = b_warm; } else ok = false;
                    snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps_warm.weight", b);
                    t = nc_plan_push(&plan, nm, b_warm_type, 3, (uint64_t)hp.expert_hidden_dim, (uint64_t)hp.moe_latent_dim, (uint64_t)b_warm, true, NC_OP_MXFP4_STACK);
                    if (t) { t->block_idx = b; t->is_w2 = true; t->slot_start = b_hot; t->slot_count = b_warm; } else ok = false;
                }
            }
        }
    }

    // Partition planned tensors so ALL Region 0 (VRAM) tensors come first,
    // followed by a 4096-byte page boundary, followed by ALL Region 1 (exps_warm DDR5 mlock) tensors!
    nc_out_tensor *ordered = NULL;
    if (ok) {
        ordered = malloc(sizeof(*ordered) * (size_t)plan.n);
        if (!ordered) ok = false;
    }
    if (ok) {
        int wr = 0;
        for (int i = 0; i < plan.n; i++)
            if (!plan.list[i].warm_region) ordered[wr++] = plan.list[i];
        for (int i = 0; i < plan.n; i++)
            if (plan.list[i].warm_region) ordered[wr++] = plan.list[i];
        free(plan.list);
        plan.list = ordered;
        ordered = NULL;
    }

    // Prepare GGUF KV arrays
    uint32_t *kv_heads_arr = calloc((size_t)hp.n_blocks, sizeof(uint32_t));
    uint32_t *ff_len_arr   = calloc((size_t)hp.n_blocks, sizeof(uint32_t));
    uint32_t *exp_ff_arr   = calloc((size_t)hp.n_blocks, sizeof(uint32_t));
    if (!kv_heads_arr || !ff_len_arr || !exp_ff_arr) ok = false;
    if (ok) {
        for (int b = 0; b < hp.n_blocks; b++) {
            kv_heads_arr[b] = hp.block_mixer[b] == '*' ? (uint32_t)hp.n_kv_heads : 0u;
            ff_len_arr[b]   = hp.block_ffn[b] == '-' ? (uint32_t)hp.hidden_dim : 0u;
            exp_ff_arr[b]   = hp.block_ffn[b] == 'E' ? (uint32_t)hp.expert_hidden_dim : 0u;
        }
    }

    char detected_lic[128] = "";
    if (!opts->license || !*opts->license) {
        char rm_path[4096];
        snprintf(rm_path, sizeof rm_path, "%s/README.md", st.dir);
        FILE *rmf = plat_fopen(rm_path, "rb");
        if (rmf) {
            char line[256];
            for (int ln = 0; ln < 40 && fgets(line, sizeof line, rmf); ln++) {
                if (!strncmp(line, "license_name:", 13)) {
                    const char *p = line + 13;
                    while (*p == ' ' || *p == '\t') p++;
                    size_t k = 0;
                    while (p[k] && p[k] != '\r' && p[k] != '\n' && k < sizeof detected_lic - 1) {
                        detected_lic[k] = p[k];
                        k++;
                    }
                    detected_lic[k] = 0;
                    break;
                }
            }
            fclose(rmf);
        }
    }
    const char *lic = (opts->license && *opts->license) ? opts->license
                    : (detected_lic[0] ? detected_lic : "mistral-5-ecosystem-open-weight-license");
    const char *repo = opts->base_model && *opts->base_model
                     ? opts->base_model : "mistralai/NemoChonk-Nano-95B-A7B-Preview";

    size_t tmp_size = strlen(opts->out_path) + 80;
    char *tmp_path = calloc(1, tmp_size);
    bool tmp_made = false;
    if (!tmp_path) ok = false;

    nc_gwriter gw = { 0 };
    if (ok) {
        gw.f = plat_fopen_partial(opts->out_path, "partial", tmp_path, tmp_size, &tmp_made);
        if (!gw.f) {
            fprintf(stderr, "error: cannot stage %s for writing: %s\n", opts->out_path, strerror(errno));
            ok = false;
        } else {
            gw.ok = true;
        }
    }

    uint64_t n_kv_pos = 0;
    uint64_t warm_file_offset_pos = 0;
    uint64_t warm_file_offset = 0;
    uint64_t data_start = 0;

    if (ok) {
        nc_gw_u32(&gw, 0x46554747u); // "GGUF"
        nc_gw_u32(&gw, 3u);          // version 3
        nc_gw_u64(&gw, (uint64_t)plan.n);
        n_kv_pos = gw.pos;
        nc_gw_u64(&gw, 0ULL);        // patched with exact gw.n_kv below

        nc_gw_kv_str (&gw, "general.architecture", "nemochonk");
        nc_gw_kv_str (&gw, "general.name", "NemoChonk-Nano-95B-A7B-Preview");
        nc_gw_kv_str (&gw, "general.license", lic);
        nc_gw_kv_str (&gw, "general.base_model.0.repo_url", repo);
        uint32_t g_ftype = dense_quant == T_Q4_K ? 15u
                         : dense_quant == T_Q5_K ? 17u
                         : dense_quant == T_Q6_K ? 18u
                         : dense_quant == T_BF16 ? 32u
                         : warm_quant == T_IQ3_XXS ? 23u
                         : warm_quant == T_IQ3_S   ? 26u : 7u;
        nc_gw_kv_u32 (&gw, "general.alignment", 32u);
        nc_gw_kv_u32 (&gw, "general.file_type", g_ftype);

        nc_gw_kv_u32 (&gw, "nemochonk.block_count", (uint32_t)hp.n_blocks);
        if (hp.n_mtp > 0)
            nc_gw_kv_u32(&gw, "nemochonk.nextn_predict_layers", (uint32_t)hp.n_mtp);
        nc_gw_kv_u32 (&gw, "nemochonk.context_length", (uint32_t)hp.max_pos);
        nc_gw_kv_u32 (&gw, "nemochonk.embedding_length", (uint32_t)hp.dim);
        nc_gw_kv_arr_u32(&gw, "nemochonk.feed_forward_length", ff_len_arr, (uint64_t)hp.n_blocks);
        nc_gw_kv_u32 (&gw, "nemochonk.vocab_size", (uint32_t)hp.vocab_size);
        nc_gw_kv_f32 (&gw, "nemochonk.rope.freq_base", hp.rope_theta);

        nc_gw_kv_u32 (&gw, "nemochonk.attention.head_count", (uint32_t)hp.n_heads);
        nc_gw_kv_arr_u32(&gw, "nemochonk.attention.head_count_kv", kv_heads_arr, (uint64_t)hp.n_blocks);
        nc_gw_kv_u32 (&gw, "nemochonk.attention.key_length", (uint32_t)hp.head_dim);
        nc_gw_kv_u32 (&gw, "nemochonk.attention.value_length", (uint32_t)hp.head_dim);
        nc_gw_kv_f32 (&gw, "nemochonk.attention.layer_norm_rms_epsilon", hp.norm_eps);
        nc_gw_kv_f32 (&gw, "nemochonk.attention.layer_norm_epsilon", hp.dsa_eps);
        nc_gw_kv_u32 (&gw, "nemochonk.attention.indexer.head_count", (uint32_t)hp.dsa_heads);
        nc_gw_kv_u32 (&gw, "nemochonk.attention.indexer.key_length", (uint32_t)hp.dsa_dim);
        nc_gw_kv_u32 (&gw, "nemochonk.attention.indexer.top_k", (uint32_t)hp.dsa_topk);

        nc_gw_kv_u32 (&gw, "nemochonk.ssm.conv_kernel", (uint32_t)hp.gdp_conv_k);
        nc_gw_kv_u32 (&gw, "nemochonk.ssm.group_count", (uint32_t)hp.gdp_qk_heads);
        nc_gw_kv_u32 (&gw, "nemochonk.ssm.state_size", (uint32_t)hp.gdp_qk_dim);
        nc_gw_kv_u32 (&gw, "nemochonk.ssm.time_step_rank", (uint32_t)hp.gdp_v_heads);
        nc_gw_kv_u32 (&gw, "nemochonk.ssm.inner_size", (uint32_t)(hp.gdp_v_heads * hp.gdp_v_dim));
        if (hp.has_gdp_decay_min)
            nc_gw_kv_f32(&gw, "nemochonk.ssm.decay_min", hp.gdp_decay_min);

        nc_gw_kv_u32 (&gw, "nemochonk.hyper_connection.count", (uint32_t)hp.hc_count);
        nc_gw_kv_u32 (&gw, "nemochonk.expert_count", (uint32_t)hp.n_expert);
        nc_gw_kv_u32 (&gw, "nemochonk.expert_used_count", (uint32_t)hp.n_expert_used);
        nc_gw_kv_u32 (&gw, "nemochonk.expert_shared_count", (uint32_t)hp.n_expert_shared);
        nc_gw_kv_arr_u32(&gw, "nemochonk.expert_feed_forward_length", exp_ff_arr, (uint64_t)hp.n_blocks);
        nc_gw_kv_f32 (&gw, "nemochonk.expert_weights_scale", hp.routed_scale);
        nc_gw_kv_bool(&gw, "nemochonk.expert_weights_norm", hp.expert_weights_norm);
        nc_gw_kv_u32 (&gw, "nemochonk.expert_gating_func", 2u); // SIGMOID
        nc_gw_kv_u32 (&gw, "nemochonk.moe_latent_size", (uint32_t)hp.moe_latent_dim);
        nc_gw_kv_str (&gw, "nemochonk.router_bias_space", hp.router_bias_space);

        nc_gw_kv_arr_u16(&gw, "nemochonk.expert_hot_count", hot_arr, (uint64_t)hp.n_blocks);
        nc_gw_kv_arr_u16(&gw, "nemochonk.expert_permutation", perm_all,
                         (uint64_t)hp.n_blocks * (uint64_t)hp.n_expert);
        // Reserve 8-byte slot for exact warm_region_offset once tensor directory size is known
        gw.n_kv++;
        nc_gw_str(&gw, "nemochonk.warm_region_offset");
        nc_gw_u32(&gw, GGUF_T_U64);
        warm_file_offset_pos = gw.pos;
        nc_gw_u64(&gw, 0ULL);

        // Tokenizer v15 ("tekken-num3")
        nc_gw_kv_str (&gw, "tokenizer.ggml.model", "gpt2");
        nc_gw_kv_str (&gw, "tokenizer.ggml.pre", "tekken-num3");
        nc_gw_kv_arr_str(&gw, "tokenizer.ggml.tokens", vocab.tokens, (uint64_t)vocab.n_vocab);
        nc_gw_kv_arr_f32(&gw, "tokenizer.ggml.scores", vocab.scores, (uint64_t)vocab.n_vocab);
        nc_gw_kv_arr_i32(&gw, "tokenizer.ggml.token_type", vocab.token_type, (uint64_t)vocab.n_vocab);
        nc_gw_kv_arr_str(&gw, "tokenizer.ggml.merges", vocab.merges, (uint64_t)vocab.n_merges);
        nc_gw_kv_u32 (&gw, "tokenizer.ggml.bos_token_id", (uint32_t)vocab.bos_id);
        nc_gw_kv_u32 (&gw, "tokenizer.ggml.eos_token_id", (uint32_t)vocab.eos_id);
        nc_gw_kv_u32 (&gw, "tokenizer.ggml.unknown_token_id", (uint32_t)vocab.unk_id);
        nc_gw_kv_u32 (&gw, "tokenizer.ggml.padding_token_id", (uint32_t)vocab.pad_id);
        nc_gw_kv_bool(&gw, "tokenizer.ggml.add_bos_token", true);
        nc_gw_kv_bool(&gw, "tokenizer.ggml.add_eos_token", false);
        nc_gw_kv_str (&gw, "tokenizer.chat_template", NC_CHAT_TEMPLATE_V15);

        // Compute tensor directory byte length to know exact `data_start` before writing offsets
        uint64_t dir_bytes = 0;
        for (int i = 0; i < plan.n; i++) {
            const nc_out_tensor *t = &plan.list[i];
            dir_bytes += 8ULL + strlen(t->name) + 4ULL + (uint64_t)t->n_dims * 8ULL + 4ULL + 8ULL;
        }
        data_start = (gw.pos + dir_bytes + 31ULL) & ~31ULL;

        uint64_t cur_off = 0;
        bool entered_warm = false;
        for (int i = 0; i < plan.n; i++) {
            nc_out_tensor *t = &plan.list[i];
            if (t->warm_region && !entered_warm) {
                // Align Region 1 (`exps_warm`) to a 4096-byte OS page boundary in the file!
                uint64_t abs_pos = (data_start + cur_off + 4095ULL) & ~4095ULL;
                cur_off = abs_pos - data_start;
                warm_file_offset = abs_pos;
                entered_warm = true;
            } else {
                cur_off = (cur_off + 31ULL) & ~31ULL;
            }
            t->offset = cur_off;
            cur_off += t->nbytes;
        }

        // Write GGUF tensor directory
        for (int i = 0; i < plan.n; i++) {
            const nc_out_tensor *t = &plan.list[i];
            nc_gw_str(&gw, t->name);
            nc_gw_u32(&gw, t->n_dims);
            for (uint32_t d = 0; d < t->n_dims; d++) nc_gw_u64(&gw, t->ne[d]);
            nc_gw_i32(&gw, t->type);
            nc_gw_u64(&gw, t->offset);
        }
        nc_gw_pad(&gw, data_start);
        ok = gw.ok && gw.pos == data_start;
    }

    int nth = opts->n_threads > 0 ? opts->n_threads : plat_cpu_count();
    if (nth < 1) nth = 1;
    if (nth > 32) nth = 32;
    tpool *tp = (ok && nth > 1) ? tpool_create(nth) : NULL;

    uint8_t *work_buf = NULL;
    size_t work_cap = 0;
    double t_log = plat_now();

    for (int i = 0; ok && i < plan.n; i++) {
        nc_out_tensor *t = &plan.list[i];
        nc_gw_pad(&gw, data_start + t->offset);
        if (!gw.ok) { ok = false; break; }

        if (t->nbytes > work_cap) {
            uint8_t *nb = realloc(work_buf, (size_t)t->nbytes);
            if (!nb) {
                fprintf(stderr, "error: out of memory allocating %.1f MiB conversion buffer\n",
                        (double)t->nbytes / 1048576.0);
                ok = false;
                break;
            }
            work_buf = nb;
            work_cap = (size_t)t->nbytes;
        }

        switch (t->op) {
        case NC_OP_DIRECT_2D:
        case NC_OP_REORDER_GDP: {
            int cols = (int)t->ne[0];
            int rows = (int)t->ne[1];
            int gdp_per = (hp.gdp_qk_heads * hp.gdp_householder) > 0
                        ? rows / (hp.gdp_qk_heads * hp.gdp_householder) : 1;
            nc_mat2d_job job = {
                .src_bf16 = (const uint16_t *)t->src0->data,
                .dst = work_buf,
                .cols = cols,
                .dst_row_bytes = ggml_row_size(t->type, cols),
                .out_type = t->type,
                .reorder_gdp = (t->op == NC_OP_REORDER_GDP),
                .gdp_heads = hp.gdp_qk_heads,
                .gdp_r = hp.gdp_householder,
                .gdp_per = gdp_per,
            };
            if (tp && rows >= 32) tpool_run(tp, nc_mat2d_worker, &job, rows);
            else nc_mat2d_worker(&job, 0, rows);
            if (atomic_load_explicit(&job.failed, memory_order_relaxed)) {
                fprintf(stderr, "error: out of memory quantizing %s\n", t->name);
                ok = false;
            }
            break;
        }
        case NC_OP_SSM_CONV1D: {
            // Concat [q_conv1d; reorder(k_conv1d); reorder(v_conv1d)], each row K_c BF16 taps
            const int K_c = hp.gdp_conv_k;
            const int H = hp.gdp_qk_heads;
            const int R = hp.gdp_householder;
            const int qrows = (int)t->src0->shape[0];
            const int krows = (int)t->src1->shape[0];
            const int vrows = (int)t->src2->shape[0];
            uint16_t *dst16 = (uint16_t *)work_buf;
            memcpy(dst16, t->src0->data, (size_t)qrows * (size_t)K_c * 2);
            dst16 += (size_t)qrows * (size_t)K_c;

            int kper = krows / (H * R);
            const uint16_t *ksrc = (const uint16_t *)t->src1->data;
            for (int r = 0; r < krows; r++) {
                int u = r / (H * kper);
                int rem = r % (H * kper);
                int h = rem / kper, p = rem % kper;
                int sr = (h * R + u) * kper + p;
                memcpy(dst16 + (size_t)r * (size_t)K_c, ksrc + (size_t)sr * (size_t)K_c, (size_t)K_c * 2);
            }
            dst16 += (size_t)krows * (size_t)K_c;

            int vper = vrows / (H * R);
            const uint16_t *vsrc = (const uint16_t *)t->src2->data;
            for (int r = 0; r < vrows; r++) {
                int u = r / (H * vper);
                int rem = r % (H * vper);
                int h = rem / vper, p = rem % vper;
                int sr = (h * R + u) * vper + p;
                memcpy(dst16 + (size_t)r * (size_t)K_c, vsrc + (size_t)sr * (size_t)K_c, (size_t)K_c * 2);
            }
            break;
        }
        case NC_OP_COPY_1D: {
            int n = (int)t->ne[0];
            if (t->type == T_BF16 && t->src0->dtype == NC_ST_BF16) {
                memcpy(work_buf, t->src0->data, (size_t)n * 2);
            } else if (t->type == T_F32 && t->src0->dtype == NC_ST_F32) {
                memcpy(work_buf, t->src0->data, (size_t)n * 4);
            } else if (t->type == T_F32 && t->src0->dtype == NC_ST_BF16) {
                const uint16_t *sp = (const uint16_t *)t->src0->data;
                float *dp = (float *)work_buf;
                for (int j = 0; j < n; j++) dp[j] = bf16_to_f32(sp[j]);
            } else {
                ok = false;
            }
            break;
        }
        case NC_OP_SIGMOID_1D: {
            int n = (int)t->ne[0];
            const uint16_t *sp = (const uint16_t *)t->src0->data;
            uint16_t *dp = (uint16_t *)work_buf;
            for (int j = 0; j < n; j++) {
                float v = t->op_scale * nc_sigmoid(bf16_to_f32(sp[j]));
                dp[j] = nc_f32_to_bf16(v);
            }
            break;
        }
        case NC_OP_RETENTION_2D: {
            int S = (int)t->ne[0];
            const uint16_t *sp = (const uint16_t *)t->src0->data;
            float *dp = (float *)work_buf;
            memset(dp, 0, sizeof(float) * (size_t)S * (size_t)S);
            for (int j = 0; j < S; j++) {
                float rho = bf16_to_f32(sp[j]);
                dp[j * S + j] = 1.0f - t->op_scale * nc_sigmoid(-rho);
            }
            break;
        }
        case NC_OP_NEG_EXP_1D: {
            int n = (int)t->ne[0];
            const uint16_t *sp = (const uint16_t *)t->src0->data;
            float *dp = (float *)work_buf;
            for (int j = 0; j < n; j++) dp[j] = -p_expf(bf16_to_f32(sp[j]));
            break;
        }
        case NC_OP_MXFP4_STACK: {
            int b = t->block_idx;
            const nc_st_tensor * const *ws = (t->is_w2 ? exp_w2_src[b] : exp_w1_src[b]) + t->slot_start;
            const nc_st_tensor * const *ss = (t->is_w2 ? exp_s2_src[b] : exp_s1_src[b]) + t->slot_start;
            int64_t cols = (int64_t)t->ne[0];
            int64_t rows = (int64_t)t->ne[1];
            size_t slice_b = (size_t)rows * ggml_row_size(t->type, cols);
            if (t->type == T_IQ3_XXS) nc_iq3xxs_tables_init();
            else if (t->type == T_IQ3_S) nc_iq3s_tables_init();
            nc_mxfp4_job job = {
                .w_src = ws, .s_src = ss, .dst = work_buf,
                .rows = rows, .cols = cols, .slice_bytes = slice_b,
                .out_type = t->type,
            };
            if (tp && t->slot_count > 1) tpool_run(tp, nc_mxfp4_worker, &job, t->slot_count);
            else nc_mxfp4_worker(&job, 0, t->slot_count);
            if (atomic_load_explicit(&job.failed, memory_order_relaxed)) {
                fprintf(stderr, "error: out of memory quantizing expert stack %s\n", t->name);
                ok = false;
            }
            break;
        }
        default:
            ok = false;
            break;
        }
        if (!ok) break;

        t->fnv1a64 = nc_fnv1a64(14695981039346656037ULL, work_buf, (size_t)t->nbytes);
        nc_gw_bytes(&gw, work_buf, (size_t)t->nbytes);
        ok = gw.ok;

        if (plat_now() - t_log >= 5.0 || i + 1 == plan.n) {
            fprintf(stderr, "derive(nemochonk): wrote %d/%d tensors (%.2f GiB)\n",
                    i + 1, plan.n, (double)gw.pos / 1073741824.0);
            t_log = plat_now();
        }
    }

    if (tp) tpool_destroy(tp);
    free(work_buf);

    uint64_t final_bytes = gw.pos;
    if (ok && n_kv_pos > 0) {
        if (fseek(gw.f, (long)n_kv_pos, SEEK_SET) != 0 ||
            fwrite(&gw.n_kv, 1, 8, gw.f) != 8) {
            ok = false;
        }
    }
    if (ok && warm_file_offset_pos > 0) {
        if (fseek(gw.f, (long)warm_file_offset_pos, SEEK_SET) != 0 ||
            fwrite(&warm_file_offset, 1, 8, gw.f) != 8) {
            ok = false;
        }
    }
    if (gw.f) {
        if (fclose(gw.f) != 0) ok = false;
        gw.f = NULL;
    }

    // Self-verify the complete written GGUF file before publishing!
    nemochonk_shape verified_shape;
    if (ok) {
        gguf_file vg;
        char vwhy[512] = "";
        if (!gguf_open(&vg, tmp_path)) {
            fprintf(stderr, "error: post-write gguf_open failed on %s\n", tmp_path);
            ok = false;
        } else {
            if (nemochonk_validate_gguf_header(&vg, &verified_shape, -1, hp.n_mtp > 0,
                                               vwhy, sizeof vwhy) != 0) {
                fprintf(stderr, "error: post-write NemoChonk validation failed: %s\n", vwhy);
                ok = false;
            }
            for (int i = 0; ok && i < plan.n; i++) {
                gguf_tensor *gt = gguf_find_tensor(&vg, plan.list[i].name);
                if (!gt || gt->nbytes != plan.list[i].nbytes || !gt->data) {
                    fprintf(stderr, "error: post-write tensor mismatch on %s\n", plan.list[i].name);
                    ok = false;
                    break;
                }
                uint64_t chk = nc_fnv1a64(14695981039346656037ULL, gt->data, (size_t)gt->nbytes);
                if (chk != plan.list[i].fnv1a64) {
                    fprintf(stderr, "error: post-write FNV1a-64 checksum mismatch on %s\n", plan.list[i].name);
                    ok = false;
                    break;
                }
            }
            gguf_close(&vg);
        }
    }

    // Stage and verify OUT.derive.json, OUT.README.md, and optional OUT.LICENSE.md
    // BEFORE replacing OUT so an unavailable/unwritable sidecar never clobbers an
    // existing destination or reports success without a complete provenance record.
    size_t side_size = strlen(opts->out_path) + 24;
    size_t tmp_cap   = side_size + 64;
    char *rec_path   = ok && !nc_derive_test_alloc_fail("sidecar") ? malloc(side_size) : NULL;
    char *card_path  = ok && !nc_derive_test_alloc_fail("sidecar") ? malloc(side_size) : NULL;
    char *lic_path   = ok && !nc_derive_test_alloc_fail("sidecar") ? malloc(side_size) : NULL;
    char *rec_tmp    = ok && !nc_derive_test_alloc_fail("sidecar") ? calloc(1, tmp_cap) : NULL;
    char *card_tmp   = ok && !nc_derive_test_alloc_fail("sidecar") ? calloc(1, tmp_cap) : NULL;
    char *lic_tmp    = ok && !nc_derive_test_alloc_fail("sidecar") ? calloc(1, tmp_cap) : NULL;
    char *card_bak   = ok && !nc_derive_test_alloc_fail("sidecar") ? calloc(1, tmp_cap) : NULL;
    char *lic_bak    = ok && !nc_derive_test_alloc_fail("sidecar") ? calloc(1, tmp_cap) : NULL;
    bool rec_made = false, card_made = false, lic_made = false;
    bool has_card_bak = false, has_lic_bak = false;
    bool tmp_owned = tmp_made;

    if (ok && (!rec_path || !card_path || !lic_path || !rec_tmp || !card_tmp ||
               !lic_tmp || !card_bak || !lic_bak)) {
        fprintf(stderr, "error: out of memory allocating provenance sidecar paths\n");
        ok = false;
    }

    char fsha[65] = "";
    if (ok) {
        snprintf(rec_path, side_size, "%s.derive.json", opts->out_path);
        snprintf(card_path, side_size, "%s.README.md", opts->out_path);
        snprintf(lic_path, side_size, "%s.LICENSE.md", opts->out_path);
        if (!envelope_file_sha256(tmp_path, fsha)) {
            fprintf(stderr, "error: cannot hash staged GGUF %s\n", tmp_path);
            ok = false;
        }
    }

    if (ok) {
        FILE *rf = nc_derive_test_alloc_fail("rec_write")
                 ? NULL : plat_fopen_partial(rec_path, "tmp", rec_tmp, tmp_cap, &rec_made);
        if (!rf) {
            fprintf(stderr, "error: cannot stage provenance record %s\n", rec_path);
            ok = false;
        } else {
            fprintf(rf,
                    "{\"schema_version\":\"xyntetik.runner.nemochonk-derive.v1\","
                    "\"runner_version\":\"%s\","
                    "\"architecture\":\"nemochonk\","
                    "\"base_model\":\"%s\","
                    "\"license\":\"%s\","
                    "\"file\":{\"path\":\"%s\",\"sha256\":\"%s\",\"bytes\":%" PRIu64 "},"
                    "\"counts\":{\"raw_safetensors\":%d,\"vision_stripped\":%" PRIu64 ","
                    "\"companion_qscale_skipped\":%" PRIu64 ",\"mtp_skipped\":%" PRIu64 ","
                    "\"output_tensors\":%d,\"q8_0_matrices\":%" PRIu64 ","
                    "\"bf16_tensors\":%" PRIu64 ",\"f32_tensors\":%" PRIu64 ","
                    "\"trunk_routed_experts\":%" PRIu64 ",\"mtp_routed_experts\":%" PRIu64 ","
                    "\"hot_experts_per_trunk_layer\":%d,"
                    "\"warm_experts_per_trunk_layer\":%d,"
                    "\"warm_region_offset\":%" PRIu64 ",\"vocab_size\":%d,\"bpe_merges\":%d},"
                    "\"tensor_fnv1a64\":{",
                    RUNNER_VERSION, repo, lic, plat_path_base(opts->out_path), fsha, final_bytes,
                    st.n_tensors, n_vision_stripped, n_qscale_skipped, n_mtp_skipped,
                    plan.n, n_q8_matrices, n_bf16_tensors, n_f32_tensors,
                    n_mxfp4_experts_trunk, n_mxfp4_experts_mtp,
                    hot_trunk, hp.n_expert - hot_trunk, warm_file_offset,
                    vocab.n_vocab, vocab.n_merges);
            for (int i = 0; i < plan.n; i++) {
                fprintf(rf, "%s\"%s\":\"%016" PRIx64 "\"",
                        i ? "," : "", plan.list[i].name, plan.list[i].fnv1a64);
            }
            fprintf(rf, "}}\n");
            bool w_ok = !ferror(rf) && fflush(rf) == 0;
            if (fclose(rf) != 0 || !w_ok) {
                fprintf(stderr, "error: failed writing provenance record %s\n", rec_path);
                ok = false;
            }
        }
    }

    if (ok) {
        FILE *cf = nc_derive_test_alloc_fail("card_write")
                 ? NULL : plat_fopen_partial(card_path, "tmp", card_tmp, tmp_cap, &card_made);
        if (!cf) {
            fprintf(stderr, "error: cannot stage model card %s\n", card_path);
            ok = false;
        } else {
            const bool custom_lic = !strcmp(lic, "mistral-5-ecosystem-open-weight-license");
            fprintf(cf, "---\nbase_model: %s\n", repo);
            if (custom_lic) {
                fprintf(cf,
                        "license: other\n"
                        "license_name: %s\n"
                        "license_link: LICENSE.md\n",
                        lic);
            } else {
                fprintf(cf, "license: %s\n", lic);
            }
            fprintf(cf,
                    "tags:\n"
                    "- gguf\n"
                    "- nemochonk\n"
                    "- mxfp4\n"
                    "- xyntetik-runner\n"
                    "---\n\n"
                    "# %s (NemoChonk Text-Only Foundry Build)\n\n"
                    "- Architecture: `nemochonk` (%d trunk blocks + %d MTP block from %d sublayers)\n"
                    "- License: `%s`\n"
                    "- Vision tower stripped: %" PRIu64 " tensors (%.2f GiB)\n"
                    "- Companion MXFP8 `.qscale_weight` skipped on BF16 matrices: %" PRIu64 " tensors\n"
                    "- Token embedding & LM head quantized to `%s`; shared/dense matrices to `%s`; GDP/DSA gates to `%s`\n"
                    "- Routed experts: %" PRIu64 " trunk (`%d` `exps_hot` VRAM in `MXFP4` + `%d` `exps_warm` DDR5 in `%s` per layer) + %" PRIu64 " MTP (`MXFP4`)\n"
                    "- Output size: %.2f GiB (`%" PRIu64 "` bytes, SHA-256 `%s`)\n",
                    plat_path_base(opts->out_path),
                    hp.n_trunk, hp.n_mtp, hp.n_sublayers, lic,
                    n_vision_stripped, (double)bytes_vision_stripped / 1073741824.0,
                    n_qscale_skipped, ggml_type_name(embd_quant), ggml_type_name(dense_quant),
                    ggml_type_name(gate_quant),
                    n_mxfp4_experts_trunk, hot_trunk, hp.n_expert - hot_trunk,
                    ggml_type_name(warm_quant), n_mxfp4_experts_mtp,
                    (double)final_bytes / 1073741824.0, final_bytes, fsha);
            bool w_ok = !ferror(cf) && fflush(cf) == 0;
            if (fclose(cf) != 0 || !w_ok) {
                fprintf(stderr, "error: failed writing model card %s\n", card_path);
                ok = false;
            }
        }
    }

    bool want_lic = false;
    if (ok) {
        char src_lic[4096];
        snprintf(src_lic, sizeof src_lic, "%s/LICENSE.md", st.dir);
        if (plat_file_readable(src_lic)) {
            want_lic = true;
            size_t lsz = 0;
            char *ltxt = nc_read_small_file(src_lic, 1048576, &lsz);
            FILE *lf = ltxt ? plat_fopen_partial(lic_path, "tmp", lic_tmp, tmp_cap, &lic_made) : NULL;
            if (!ltxt || !lf) {
                if (lf) fclose(lf);
                free(ltxt);
                fprintf(stderr, "error: cannot stage license sidecar %s\n", lic_path);
                ok = false;
            } else {
                bool w_ok = fwrite(ltxt, 1, lsz, lf) == lsz && !ferror(lf) && fflush(lf) == 0;
                free(ltxt);
                if (fclose(lf) != 0 || !w_ok) {
                    fprintf(stderr, "error: failed writing license sidecar %s\n", lic_path);
                    ok = false;
                }
            }
        }
    }

    // Acquire the cross-process publish lock ONCE around destination validation,
    // card/license backup & replacement, receipt+GGUF publish, and rollback so two
    // concurrent writers never interleave sidecars and GGUF payloads.
    void *pub_lock = NULL;
    if (ok) {
        plat_lock_status lrc = nc_derive_test_alloc_fail("lock_unsupported")
                             ? PLAT_LOCK_UNSUPPORTED
                             : plat_publish_lock(opts->out_path, &pub_lock);
        if (lrc != PLAT_LOCK_OK) {
            if (pub_lock) { plat_publish_unlock(pub_lock); pub_lock = NULL; }
            fprintf(stderr, "error: cannot acquire exclusive publish lock for %s%s (destination unchanged)\n",
                    opts->out_path,
                    lrc == PLAT_LOCK_UNSUPPORTED ? " (filesystem locking unsupported)" : "");
            ok = false;
        }
    }

    // Snapshot any existing card/license sidecars for rollback and reject directory/symlink collisions
    // across all destination paths before touching anything.
    if (ok) {
        const char *chk[4] = { opts->out_path, rec_path, card_path, want_lic ? lic_path : NULL };
        for (int ci = 0; ok && ci < 4; ci++) {
            if (!chk[ci]) continue;
            plat_stat_t pst;
            bool is_link = false;
            if (plat_stat_nofollow(chk[ci], &pst, &is_link) == 0) {
                if (is_link || !S_ISREG(pst.st_mode)) {
                    fprintf(stderr, "error: destination %s is not a replaceable regular file\n", chk[ci]);
                    ok = false;
                }
            } else if (errno != ENOENT) {
                fprintf(stderr, "error: cannot inspect destination %s: %s\n", chk[ci], strerror(errno));
                ok = false;
            }
        }
    }

    for (int bi = 0; ok && bi < 2; bi++) {
        const char *sp = bi == 0 ? card_path : (want_lic ? lic_path : NULL);
        char *bp = bi == 0 ? card_bak : lic_bak;
        bool *hb = bi == 0 ? &has_card_bak : &has_lic_bak;
        if (!sp) continue;
        plat_stat_t pst;
        bool is_link = false;
        if (plat_stat_nofollow(sp, &pst, &is_link) == 0) {
            FILE *in = plat_fopen(sp, "rb");
            bool bmade = false;
            FILE *out = in ? plat_fopen_partial(sp, "bak", bp, tmp_cap, &bmade) : NULL;
            if (!in || !out) {
                if (in) fclose(in);
                if (out) fclose(out);
                if (bmade) plat_remove(bp);
                ok = false;
            } else {
                char cbuf[8192];
                size_t nr;
                bool c_ok = true;
                while ((nr = fread(cbuf, 1, sizeof cbuf, in)) > 0)
                    if (fwrite(cbuf, 1, nr, out) != nr) { c_ok = false; break; }
                if (ferror(in)) c_ok = false;
                fclose(in);
                if (fflush(out) != 0 || ferror(out)) c_ok = false;
                if (fclose(out) != 0 || !c_ok) {
                    if (bmade) plat_remove(bp);
                    ok = false;
                } else {
                    *hb = true;
                }
            }
        }
    }

    if (ok) {
        bool card_installed = plat_replace_file(card_tmp, card_path);
        if (card_installed) card_made = false;
        bool lic_installed = !want_lic || (card_installed && plat_replace_file(lic_tmp, lic_path));
        if (want_lic && lic_installed && card_installed) lic_made = false;
        if (!card_installed || !lic_installed) {
            if (card_installed) {
                if (has_card_bak) {
                    if (plat_replace_file(card_bak, card_path)) {
                        has_card_bak = false;
                    } else {
                        fprintf(stderr, "error: rollback of %s failed; backup retained at %s\n",
                                card_path, card_bak);
                        has_card_bak = false;
                    }
                } else {
                    plat_remove(card_path);
                }
            }
            fprintf(stderr, "error: cannot install sidecar %s (destination unchanged)\n",
                    !card_installed ? card_path : lic_path);
            ok = false;
        } else {
            // plat_publish_pair atomically backs up & installs rec_tmp -> rec_path, then tmp_path -> out_path,
            // rolling back rec_path and removing tmp_path/rec_tmp on failure, under our outer pub_lock.
            plat_publish_ops locked_ops = {
                .lock_pub   = nc_pub_already_locked,
                .unlock_pub = nc_pub_noop_unlock,
            };
            tmp_owned = false;
            rec_made = false;
            if (plat_publish_pair(tmp_path, opts->out_path, rec_tmp, rec_path, false, NULL, &locked_ops) != 0) {
                if (has_card_bak) {
                    if (plat_replace_file(card_bak, card_path)) {
                        has_card_bak = false;
                    } else {
                        fprintf(stderr, "error: rollback of %s failed; backup retained at %s\n",
                                card_path, card_bak);
                        has_card_bak = false;
                    }
                } else {
                    plat_remove(card_path);
                }
                if (want_lic) {
                    if (has_lic_bak) {
                        if (plat_replace_file(lic_bak, lic_path)) {
                            has_lic_bak = false;
                        } else {
                            fprintf(stderr, "error: rollback of %s failed; backup retained at %s\n",
                                    lic_path, lic_bak);
                            has_lic_bak = false;
                        }
                    } else {
                        plat_remove(lic_path);
                    }
                }
                ok = false;
            }
        }
    }
    if (pub_lock) plat_publish_unlock(pub_lock);

    if (tmp_owned) plat_remove(tmp_path);
    if (rec_made) plat_remove(rec_tmp);
    if (card_made) plat_remove(card_tmp);
    if (lic_made) plat_remove(lic_tmp);
    if (has_card_bak) plat_remove(card_bak);
    if (has_lic_bak) plat_remove(lic_bak);

    if (ok) {
        printf("derive: %s (%" PRIu64 " bytes, %.2f GiB) in %.1fs; stripped %" PRIu64 " vision tensors, "
               "skipped %" PRIu64 " companion qscale_weight tensors, wrote %d GGUF tensors "
               "(%" PRIu64 " Q8_0, %" PRIu64 " trunk + %" PRIu64 " MTP MXFP4 experts, hot=%d/warm=%d); "
               "record %s, card %s\n",
               opts->out_path, final_bytes, (double)final_bytes / 1073741824.0,
               plat_now() - t_start, n_vision_stripped, n_qscale_skipped,
               plan.n, n_q8_matrices, n_mxfp4_experts_trunk, n_mxfp4_experts_mtp,
               hot_trunk, hp.n_expert - hot_trunk, rec_path, card_path);
    }
    free(rec_path);
    free(card_path);
    free(lic_path);
    free(rec_tmp);
    free(card_tmp);
    free(lic_tmp);
    free(card_bak);
    free(lic_bak);

    for (int b = 0; b < hp.n_blocks; b++) {
        free((void *)exp_w1_src[b]);
        free((void *)exp_s1_src[b]);
        free((void *)exp_w2_src[b]);
        free((void *)exp_s2_src[b]);
    }
    free((void *)exp_w1_src);
    free((void *)exp_s1_src);
    free((void *)exp_w2_src);
    free((void *)exp_s2_src);
    free(kv_heads_arr);
    free(ff_len_arr);
    free(exp_ff_arr);
    free(perm_all);
    free(order_all);
    free(hot_arr);
    free(profile_scores);
    free(plan.list);
    free(tmp_path);
    nc_vocab_free(&vocab);
    nc_st_close(&st);
    return ok ? 0 : 1;
}
