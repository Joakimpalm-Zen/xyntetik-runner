// R6.161.1: a quantised KV cache's device against the CPU, row by row, from the
// floats each side's quantiser read (the KV tap, model_kv_tap) and the codes it
// stored. The rules were set before any count:
//
//   1. Each side's stored block equals the CPU's quantiser applied to that
//      side's OWN tapped floats (q8_quant_row, fp4_quant_row). A device that
//      quantises its own floats differently fails here, before anything else.
//   2. Pre-quantisation values: a difference is measured in ulps of its
//      block's largest value, |dx| / ulp(amax) (the quantiser's resolution
//      is relative to the block's amax; an element ulp near zero means
//      nothing). The bound is 4x the f16 arm's largest such difference, from
//      the same tap and the same blocks. Anything above the bound fails.
//   3. Where a block's stored SCALE differs, the scale is judged as its own
//      code: the two blocks' amax values must sit either side of one rounding
//      boundary of the stored scale (the two scales adjacent) within the
//      bound, else it fails, whatever the count below. Those blocks' element
//      codes are judged by rule 1 alone.
//      Scale straddles are also COUNTED, against what the tapped values
//      predict. A block whose two scale inputs differ by d, where the stored
//      scale's spacing is s, has a rounding boundary between them with
//      probability min(1, d / s), the boundaries falling anywhere relative to
//      the values; a block straddles at most once. The count over the blocks
//      is a sum of independent rare events: Poisson with mean L, the sum of
//      min(1, d / s) over EVERY block compared, those whose stored bytes agree
//      as well as those that differ. The count fails above the limit k, the
//      least count with P(X > k) <= 1e-5 under Poisson(L), computed here from
//      L (kvs_poisson_limit: 0 at L = 0, where no block can straddle; 1 at L
//      around 1e-4; 7 at 0.82; 9 at 1.56; 26 at 10).
//      R6.161.14: the direct comparison summed only the blocks whose bytes
//      already differed, a near-circular expectation (0.000488 on a k8v4 arm
//      where every block gives 0.836), and the limit was 1 below an
//      expectation of one and 10x above it. That failed a correct store about
//      one run in five at L 0.84 (P(X >= 2)), and jumped from 1 to 10 at L = 1.
//   4. Where the scales agree, every differing element code must be a
//      STRADDLE: the two codes adjacent (one rounding boundary between them)
//      and the two values within the bound. Any other difference fails.
//      More than 1 in 4,096 element straddles fails.
//
// f16 has no codes to straddle; its arm only measures the pre-quantisation
// difference the bound is taken from.
#ifndef RUNNER_KV_STRADDLE_H
#define RUNNER_KV_STRADDLE_H

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <stdlib.h>
#ifdef _WIN32
#include <malloc.h>
#endif

#include "fp16.h"
#include "model.h"

// the CPU quantisers (src/quants.c), the reference for rule 1
void q8_quant_row(const float *x, void *dst, int n);
void fp4_quant_row(const float *x, void *dst, int n);
float kv_ue4m3_to_f32(uint8_t x);

enum { KVS_F16 = 0, KVS_Q8 = 1, KVS_FP4 = 2 };

typedef struct {
    long    rows, blocks, codes;
    long    el_diff, el_straddle, el_bad;   // element codes under one scale
    long    sc_diff, sc_straddle, sc_bad;   // block scales
    double  sc_expected;                    // expected scale straddles
    long    rule1_cpu, rule1_dev;           // blocks whose codes are not their own floats'
    double  max_au;                         // largest pre-quantisation |dev - cpu| in ulps of the block's amax
    long    over_bound;                     // values whose difference exceeds the bound in force (rule 2)
    int     bad_l, bad_p;                   // the first failure's address (-1: none)
    char    bad_what[160];
} kvs_stats;

static inline void kvs_init(kvs_stats *s) {
    memset(s, 0, sizeof *s);
    s->bad_l = s->bad_p = -1;
}

static inline void kvs_bad(kvs_stats *s, int l, int p, const char *what) {
    if (s->bad_l >= 0) return;
    s->bad_l = l;
    s->bad_p = p;
    snprintf(s->bad_what, sizeof s->bad_what, "%s", what);
}

// a difference in ulps of a block's largest value (the CPU's amax)
static inline double kvs_au(float x, float y, float amax) {
    float a = fmaxf(amax, FLT_MIN);
    return fabs((double)x - (double)y) / ((double)nextafterf(a, FLT_MAX) - (double)a);
}

// the next representable fp16 above |v| minus |v| (the scale's spacing there)
static inline double kvs_f16_spacing(float v) {
    f16_t h = f32_to_f16(fabsf(v));
    float a = f16_to_f32(h), b = f16_to_f32((f16_t)(h + 1));
    return (double)b - (double)a;
}

// rule 3: the chance that one block's stored scale straddles, from the two sides' amax: the distance between the
// two scale inputs over the stored scale's spacing there, capped at 1 (a block straddles at most once). q8 stores
// amax / 127 as fp16; fp4 stores amax / 6 as UE4M3, whose spacing is read below the CPU's stored code.
static inline double kvs_straddle_chance(int kind, float amax_c, float amax_d, uint8_t scale_c) {
    double e;
    if (kind == KVS_Q8) {
        float dc = amax_c / 127.0f, dd = amax_d / 127.0f;
        e = fabs((double)dc - (double)dd) / kvs_f16_spacing(dc);
    } else {
        double sp = scale_c ? (double)kv_ue4m3_to_f32(scale_c) - (double)kv_ue4m3_to_f32((uint8_t)(scale_c - 1)) : 1.0;
        e = fabs((double)amax_c - (double)amax_d) / 6.0 / (sp > 0 ? sp : 1.0);
    }
    return e < 1.0 ? e : 1.0;
}

// P(X >= n) under Poisson(L), each term in log space so a large L does not underflow; below the mean through the
// complement of the lower sum, above it as the upper sum, whose terms fall from the first
static inline double kvs_poisson_tail_ge(long n, double L) {
    if (n <= 0) return 1.0;
    if (!(L > 0)) return 0.0;
    double lg = log(L), sum = 0.0;
    if ((double)n <= L) {
        for (long i = 0; i < n; i++) sum += exp(-L + (double)i * lg - lgamma((double)i + 1.0));
        return sum < 1.0 ? 1.0 - sum : 0.0;
    }
    for (long i = n; i < n + 1000000; i++) {
        double t = exp(-L + (double)i * lg - lgamma((double)i + 1.0));
        sum += t;
        if (t <= sum * 1e-17) break;
    }
    return sum < 1.0 ? sum : 1.0;
}

// rule 3's count limit: the least k with P(X > k) <= KVS_COUNT_ALPHA under Poisson(L)
#define KVS_COUNT_ALPHA 1e-5
static inline long kvs_poisson_limit(double L) {
    long k = 0;
    while (kvs_poisson_tail_ge(k + 1, L) > KVS_COUNT_ALPHA) k++;
    return k;
}

// e2m1 codes adjacent: magnitudes one apart, the same sign, or one of them 0
static inline bool kvs_e2m1_adjacent(uint8_t a, uint8_t b) {
    int ma = a & 7, mb = b & 7;
    if (ma - mb != 1 && mb - ma != 1) return false;
    return ma == 0 || mb == 0 || (a & 8) == (b & 8);
}

// one row (kv_dim floats and their stored codes) of one side against the other
static inline void kvs_row(kvs_stats *s, int kind, const float *xc, const uint8_t *cc,
                           const float *xd, const uint8_t *cd, int kv_dim, double bound,
                           int l, int p) {
    char why[160];
    s->rows++;
    int bel = kind == KVS_Q8 ? 32 : kind == KVS_FP4 ? 16 : kv_dim;
    for (int b0 = 0; b0 < kv_dim; b0 += bel) {
        float amax_c = 0, amax_d = 0;
        for (int j = 0; j < bel; j++) {
            amax_c = fmaxf(amax_c, fabsf(xc[b0 + j]));
            amax_d = fmaxf(amax_d, fabsf(xd[b0 + j]));
        }
        for (int j = 0; j < bel; j++) {
            double au = kvs_au(xc[b0 + j], xd[b0 + j], amax_c);
            if (au > s->max_au) s->max_au = au;
            if (kind != KVS_F16 && au > bound) s->over_bound++;
        }
        if (kind == KVS_F16) continue;
        s->blocks++;
        s->codes += bel;
        size_t bb = kind == KVS_Q8 ? 34 : 9;
        const uint8_t *bc = cc + (size_t)(b0 / bel) * bb, *bd = cd + (size_t)(b0 / bel) * bb;
        uint8_t ref[34];
        // rule 1: each side's codes are its own floats' under the CPU quantiser
        if (kind == KVS_Q8) q8_quant_row(xc + b0, ref, bel); else fp4_quant_row(xc + b0, ref, bel);
        if (memcmp(ref, bc, bb)) {
            s->rule1_cpu++;
            snprintf(why, sizeof why, "the CPU's stored block %d is not the quantiser's on its own floats", b0 / bel);
            kvs_bad(s, l, p, why);
        }
        if (kind == KVS_Q8) q8_quant_row(xd + b0, ref, bel); else fp4_quant_row(xd + b0, ref, bel);
        if (memcmp(ref, bd, bb)) {
            s->rule1_dev++;
            snprintf(why, sizeof why, "the device's stored block %d is not the CPU quantiser's on the device's own floats", b0 / bel);
            kvs_bad(s, l, p, why);
        }
        // rule 3's expectation: every block adds its chance of a straddle, the blocks whose bytes agree too
        s->sc_expected += kvs_straddle_chance(kind, amax_c, amax_d, bc[0]);
        if (!memcmp(bc, bd, bb)) continue;
        // rule 3: the scale
        bool scale_differs = kind == KVS_Q8 ? memcmp(bc, bd, 2) != 0 : bc[0] != bd[0];
        if (scale_differs) {
            s->sc_diff++;
            bool adjacent;
            if (kind == KVS_Q8) {
                f16_t hc, hd;
                memcpy(&hc, bc, 2);
                memcpy(&hd, bd, 2);
                adjacent = hc + 1 == hd || hd + 1 == hc;
            } else {
                adjacent = bc[0] + 1 == bd[0] || bd[0] + 1 == bc[0];
            }
            double au = kvs_au(amax_c, amax_d, amax_c);
            if (adjacent && au <= bound) s->sc_straddle++;
            else {
                s->sc_bad++;
                snprintf(why, sizeof why, "block %d's scale differs and is not a straddle (adjacent %d, amax %.9g vs %.9g, "
                         "%.3g amax ulps, bound %.3g)", b0 / bel, (int)adjacent, amax_c, amax_d, au, bound);
                kvs_bad(s, l, p, why);
            }
            continue;   // the elements under two scales are rule 1's alone
        }
        // rule 4: element codes under one scale
        for (int j = 0; j < bel; j++) {
            uint8_t a, b;
            bool adjacent;
            if (kind == KVS_Q8) {
                int8_t qa = (int8_t)bc[2 + j], qb = (int8_t)bd[2 + j];
                if (qa == qb) continue;
                adjacent = qa - qb == 1 || qb - qa == 1;
            } else {
                a = (uint8_t)(j < 8 ? bc[1 + j] & 0xF : bc[1 + j - 8] >> 4);
                b = (uint8_t)(j < 8 ? bd[1 + j] & 0xF : bd[1 + j - 8] >> 4);
                if (a == b) continue;
                adjacent = kvs_e2m1_adjacent(a, b);
            }
            s->el_diff++;
            double u = kvs_au(xc[b0 + j], xd[b0 + j], amax_c);
            if (adjacent && u <= bound) s->el_straddle++;
            else {
                s->el_bad++;
                snprintf(why, sizeof why, "block %d element %d: codes differ, adjacent %d, values %.9g vs %.9g "
                         "(%.3g amax ulps, bound %.3g)", b0 / bel, j, (int)adjacent, xc[b0 + j], xd[b0 + j], u, bound);
                kvs_bad(s, l, p, why);
            }
        }
    }
}

// the verdict on the rules; prints one line per figure and returns false on any failure
static inline bool kvs_report(const kvs_stats *s, const char *arm, double bound) {
    long sc_limit = kvs_poisson_limit(s->sc_expected);
    bool ok = s->rule1_cpu == 0 && s->rule1_dev == 0 && s->over_bound == 0 && s->el_bad == 0 &&
              s->sc_bad == 0 && (double)s->el_straddle * 4096.0 <= (double)s->codes &&
              s->sc_straddle <= sc_limit;
    printf("  %-6s straddles : pre-quant max %.3g ulps of the block amax (bound %.3g = 4x the f16 arm's; %ld values "
           "over it), %ld rows, %ld codes in %ld blocks\n", arm, s->max_au, bound, s->over_bound, s->rows, s->codes,
           s->blocks);
    printf("  %-6s straddles : own-floats check CPU %ld, device %ld blocks off; element codes differing %ld "
           "(straddles %ld, limit %.1f; not straddles %ld); scales differing %ld (straddles %ld, L %.3g, limit %ld, "
           "P(X >= %ld) %.2g; not straddles %ld)\n", arm, s->rule1_cpu, s->rule1_dev, s->el_diff, s->el_straddle,
           (double)s->codes / 4096.0, s->el_bad, s->sc_diff, s->sc_straddle, s->sc_expected, sc_limit, s->sc_straddle,
           kvs_poisson_tail_ge(s->sc_straddle, s->sc_expected), s->sc_bad);
    if (s->bad_l >= 0)
        printf("  %-6s straddles : first failure at layer %d, position %d: %s\n", arm, s->bad_l, s->bad_p, s->bad_what);
    return ok;
}

// ---- the capture: one run's tapped floats and stored codes, layer by position ----
typedef struct {
    model_kv_tap tap;              // handed to model_params.kv_tap before the load
    size_t       tap_bytes;        // page-rounded (Metal wraps it without a copy)
    int          n_layer, n_pos, kind_k, kind_v;
    int         *kv_dim;           // per layer
    size_t       krb, vrb;         // the largest K and V row bytes
    uint8_t     *codes;            // [n_layer][n_pos][krb + vrb]
    bool         taken;
} kvs_capture;

// sized for a model of at most max_layer layers and rows of at most stride floats
static inline bool kvs_capture_init(kvs_capture *c, int max_layer, int n_pos, int stride) {
    memset(c, 0, sizeof *c);
    c->tap.n_pos = n_pos;
    c->tap.stride = stride;
    c->tap_bytes = ((size_t)max_layer * (size_t)n_pos * 2u * (size_t)stride * sizeof(float) + 16383) & ~(size_t)16383;
    // page-aligned: Metal wraps it without a copy, and CUDA registers it
#ifdef _WIN32
    void *b = _aligned_malloc(c->tap_bytes, 16384);
    if (!b) return false;
#else
    void *b = NULL;
    if (posix_memalign(&b, 16384, c->tap_bytes)) return false;   // portability: ok (the _WIN32 branch above)
#endif
    memset(b, 0, c->tap_bytes);
    c->tap.buf = b;
    return true;
}

static inline void kvs_capture_free(kvs_capture *c) {
#ifdef _WIN32
    _aligned_free(c->tap.buf);
#else
    free(c->tap.buf);
#endif
    free(c->kv_dim);
    free(c->codes);
    memset(c, 0, sizeof *c);
}

// after the run, before model_free: the stored rows of every layer and position
static inline bool kvs_capture_take(kvs_capture *c, model_t *m) {
    if (!model_kv_sync_host(m, c->tap.n_pos)) return false;
    c->n_layer = m->n_layer;
    c->n_pos = c->tap.n_pos;
    c->kind_k = model_kv_kind_k(m);
    c->kind_v = model_kv_kind_v(m);
    c->kv_dim = calloc((size_t)m->n_layer, sizeof(int));
    for (int l = 0; l < m->n_layer; l++) {
        c->kv_dim[l] = model_kv_dim(m, l);
        if (model_k_row_bytes(m, l) > c->krb) c->krb = model_k_row_bytes(m, l);
        if (model_v_row_bytes(m, l) > c->vrb) c->vrb = model_v_row_bytes(m, l);
    }
    size_t rb = c->krb + c->vrb;
    c->codes = calloc((size_t)c->n_layer * (size_t)c->n_pos, rb);
    if (!c->kv_dim || !c->codes) return false;
    const uint8_t *kc = (const uint8_t *)m->kcache, *vc = (const uint8_t *)m->vcache;
    for (int l = 0; l < m->n_layer; l++)
        for (int p = 0; p < c->n_pos; p++) {
            int r = model_kv_row_at(m, l, p);
            uint8_t *d = c->codes + ((size_t)l * (size_t)c->n_pos + (size_t)p) * rb;
            memcpy(d, kc + model_k_byte_off(m, l) + (size_t)r * model_k_row_bytes(m, l), model_k_row_bytes(m, l));
            memcpy(d + c->krb, (vc ? vc : kc) + model_v_byte_off(m, l) + (size_t)r * model_v_row_bytes(m, l),
                   model_v_row_bytes(m, l));
        }
    c->taken = true;
    return true;
}

static inline const float *kvs_cap_x(const kvs_capture *c, int l, int p, int v) {
    return c->tap.buf + (((size_t)l * (size_t)c->n_pos + (size_t)p) * 2u + (size_t)v) * (size_t)c->tap.stride;
}
static inline const uint8_t *kvs_cap_codes(const kvs_capture *c, int l, int p, int v) {
    return c->codes + ((size_t)l * (size_t)c->n_pos + (size_t)p) * (c->krb + c->vrb) + (v ? c->krb : 0);
}

// the largest pre-quantisation difference between two captures (the f16 arm's gives the bound), in ulps
// of the block amax, over blocks of the quantised cache's widths: kind_k and kind_v of the arm judged
static inline double kvs_max_au(const kvs_capture *a, const kvs_capture *b, int kind_k, int kind_v) {
    double mx = 0;
    for (int l = 0; l < a->n_layer; l++)
        for (int p = 0; p < a->n_pos; p++)
            for (int v = 0; v < 2; v++) {
                int kind = v ? kind_v : kind_k;
                int bel = kind == KVS_Q8 ? 32 : kind == KVS_FP4 ? 16 : a->kv_dim[l];
                const float *x = kvs_cap_x(a, l, p, v), *y = kvs_cap_x(b, l, p, v);
                for (int b0 = 0; b0 < a->kv_dim[l]; b0 += bel) {
                    float am = 0;
                    for (int j = 0; j < bel; j++) am = fmaxf(am, fabsf(x[b0 + j]));
                    for (int j = 0; j < bel; j++) {
                        double u = kvs_au(x[b0 + j], y[b0 + j], am);
                        if (u > mx) mx = u;
                    }
                }
            }
    return mx;
}

// every row of the CPU capture against the device's; verbose prints each differing block
static inline void kvs_compare(kvs_stats *s, const kvs_capture *cpu, const kvs_capture *dev, double bound,
                               bool verbose) {
    for (int l = 0; l < cpu->n_layer; l++)
        for (int p = 0; p < cpu->n_pos; p++)
            for (int v = 0; v < 2; v++) {
                int kind = v ? cpu->kind_v : cpu->kind_k;
                if (kind != KVS_Q8 && kind != KVS_FP4) kind = KVS_F16;
                long el0 = s->el_diff, sc0 = s->sc_diff, b0 = s->el_bad + s->sc_bad + s->rule1_cpu + s->rule1_dev;
                const float *xc = kvs_cap_x(cpu, l, p, v), *xd = kvs_cap_x(dev, l, p, v);
                const uint8_t *cc = kvs_cap_codes(cpu, l, p, v), *cd = kvs_cap_codes(dev, l, p, v);
                kvs_row(s, kind, xc, cc, xd, cd, cpu->kv_dim[l], bound, l, p);
                if (!verbose || (s->el_diff == el0 && s->sc_diff == sc0 &&
                                 s->el_bad + s->sc_bad + s->rule1_cpu + s->rule1_dev == b0))
                    continue;
                int bel = kind == KVS_Q8 ? 32 : 16;
                size_t bb = kind == KVS_Q8 ? 34 : 9;
                for (int k = 0; k * bel < cpu->kv_dim[l]; k++) {
                    const uint8_t *bc = cc + (size_t)k * bb, *bd = cd + (size_t)k * bb;
                    if (!memcmp(bc, bd, bb)) continue;
                    float ac = 0, ad = 0;
                    double mu = 0;
                    int nd = 0;
                    for (int j = 0; j < bel; j++) {
                        ac = fmaxf(ac, fabsf(xc[k * bel + j]));
                        ad = fmaxf(ad, fabsf(xd[k * bel + j]));
                    }
                    for (int j = 0; j < bel; j++) {
                        double u = kvs_au(xc[k * bel + j], xd[k * bel + j], ac);
                        if (u > mu) mu = u;
                    }
                    for (int j = 0; j < (int)bb; j++) nd += bc[j] != bd[j];
                    unsigned scc = kind == KVS_Q8 ? (unsigned)(bc[0] | bc[1] << 8) : bc[0];
                    unsigned scd = kind == KVS_Q8 ? (unsigned)(bd[0] | bd[1] << 8) : bd[0];
                    double dc = kind == KVS_Q8 ? (double)ac / 127.0 : (double)ac / 6.0;
                    double dd = kind == KVS_Q8 ? (double)ad / 127.0 : (double)ad / 6.0;
                    printf("    kv-straddle: layer %d pos %d %c block %d: scale 0x%04x vs 0x%04x (%.9g vs %.9g), "
                           "amax %.9g vs %.9g (%.3g amax ulps), amax/qmax %.9g vs %.9g, max elem %.3g amax ulps, %d bytes differ\n",
                           l, p, v ? 'V' : 'K', k, scc, scd,
                           kind == KVS_Q8 ? (double)f16_to_f32((f16_t)scc) : (double)kv_ue4m3_to_f32((uint8_t)scc),
                           kind == KVS_Q8 ? (double)f16_to_f32((f16_t)scd) : (double)kv_ue4m3_to_f32((uint8_t)scd),
                           ac, ad, kvs_au(ac, ad, ac), dc, dd, mu, nd);
                    if (kind == KVS_Q8 && scc == scd) {
                        // the quantiser divides by its own amax / 127 (f32), not the stored f16 scale
                        float dcq = ac / 127.0f, ddq = ad / 127.0f;
                        float idc = dcq > 0 ? 1.0f / dcq : 0.0f, idd = ddq > 0 ? 1.0f / ddq : 0.0f;
                        for (int j = 0; j < bel; j++)
                            if (bc[2 + j] != bd[2 + j])
                                printf("      element %d: %.9g vs %.9g (%.3g amax ulps), x*id %.6f vs %.6f, codes %d vs %d\n", j,
                                       xc[k * bel + j], xd[k * bel + j], kvs_au(xc[k * bel + j], xd[k * bel + j], ac),
                                       xc[k * bel + j] * idc, xd[k * bel + j] * idd, (int8_t)bc[2 + j], (int8_t)bd[2 + j]);
                    }
                }
            }
}

// ---- the live replay (Q2(c)): the CPU run again, its store hook judging each block against the device's ----
// Equal codes: nothing. A straddle (rules 3 and 4): the CPU row takes the device's block, counted. Anything
// else: a failure, and nothing is adopted. The logits of this run are then compared with the device's under
// the harness's usual limits.
typedef struct {
    const kvs_capture *dev;
    double             bound;
    kvs_stats          st;
    bool               verbose;
} kvs_replay;

static inline void kvs_replay_hook(void *ctx, int l, int pos, int v, uint8_t *row, const float *x, int kv_dim) {
    kvs_replay *r = ctx;
    if (l >= r->dev->n_layer || pos >= r->dev->n_pos) return;
    int kind = v ? r->dev->kind_v : r->dev->kind_k;
    if (kind != KVS_Q8 && kind != KVS_FP4) return;
    int bel = kind == KVS_Q8 ? 32 : 16;
    size_t bb = kind == KVS_Q8 ? 34 : 9;
    const float *xd = kvs_cap_x(r->dev, l, pos, v);
    const uint8_t *cd = kvs_cap_codes(r->dev, l, pos, v);
    r->st.rows++;
    for (int k = 0; k * bel < kv_dim; k++) {
        uint8_t *bc = row + (size_t)k * bb;
        const uint8_t *bd = cd + (size_t)k * bb;
        const float *xc = x + (size_t)k * bel, *xk = xd + (size_t)k * bel;
        r->st.blocks++;
        r->st.codes += bel;
        float ac = 0, ad = 0;
        for (int j = 0; j < bel; j++) {
            ac = fmaxf(ac, fabsf(xc[j]));
            ad = fmaxf(ad, fabsf(xk[j]));
        }
        for (int j = 0; j < bel; j++) {
            double au = kvs_au(xc[j], xk[j], ac);
            if (au > r->st.max_au) r->st.max_au = au;
            if (au > r->bound) r->st.over_bound++;
        }
        r->st.sc_expected += kvs_straddle_chance(kind, ac, ad, bc[0]);
        if (!memcmp(bc, bd, bb)) continue;
        bool scale_differs = kind == KVS_Q8 ? memcmp(bc, bd, 2) != 0 : bc[0] != bd[0];
        bool straddle;
        char why[160];
        // a straddle needs both blocks to be their own floats' codes (rule 1): the CPU's is by
        // construction here; the device's is checked, so an adjacent scale or code the device did
        // not derive from its floats is never adopted
        uint8_t own[34];
        if (kind == KVS_Q8) q8_quant_row(xk, own, bel); else fp4_quant_row(xk, own, bel);
        if (memcmp(own, bd, bb)) {
            r->st.rule1_dev++;
            snprintf(why, sizeof why, "%c block %d: the device's codes are not the CPU quantiser's on the device's floats",
                     v ? 'V' : 'K', k);
            kvs_bad(&r->st, l, pos, why);
            if (r->verbose)
                printf("    kv-replay: layer %d pos %d %c block %d: the device's block is not its own floats', kept\n",
                       l, pos, v ? 'V' : 'K', k);
            continue;
        }
        if (scale_differs) {
            r->st.sc_diff++;
            bool adjacent;
            if (kind == KVS_Q8) {
                unsigned hc = (unsigned)(bc[0] | bc[1] << 8), hd = (unsigned)(bd[0] | bd[1] << 8);
                adjacent = hc + 1 == hd || hd + 1 == hc;
            } else {
                adjacent = bc[0] + 1 == bd[0] || bd[0] + 1 == bc[0];
            }
            straddle = adjacent && kvs_au(ac, ad, ac) <= r->bound;
            if (straddle) r->st.sc_straddle++;
            else {
                r->st.sc_bad++;
                snprintf(why, sizeof why, "%c block %d's scale differs, not a straddle (adjacent %d, amax %.9g vs %.9g, %.3g amax ulps)",
                         v ? 'V' : 'K', k, (int)adjacent, ac, ad, kvs_au(ac, ad, ac));
                kvs_bad(&r->st, l, pos, why);
            }
        } else {
            straddle = true;
            long n = 0;
            for (int j = 0; j < bel; j++) {
                bool adjacent;
                if (kind == KVS_Q8) {
                    int8_t qa = (int8_t)bc[2 + j], qb = (int8_t)bd[2 + j];
                    if (qa == qb) continue;
                    adjacent = qa - qb == 1 || qb - qa == 1;
                } else {
                    uint8_t a = (uint8_t)(j < 8 ? bc[1 + j] & 0xF : bc[1 + j - 8] >> 4);
                    uint8_t b = (uint8_t)(j < 8 ? bd[1 + j] & 0xF : bd[1 + j - 8] >> 4);
                    if (a == b) continue;
                    adjacent = kvs_e2m1_adjacent(a, b);
                }
                n++;
                r->st.el_diff++;
                if (!adjacent || kvs_au(xc[j], xk[j], ac) > r->bound) {
                    straddle = false;
                    snprintf(why, sizeof why, "%c block %d element %d: not a straddle (adjacent %d, %.9g vs %.9g, %.3g amax ulps)",
                             v ? 'V' : 'K', k, j, (int)adjacent, xc[j], xk[j], kvs_au(xc[j], xk[j], ac));
                }
            }
            if (straddle) r->st.el_straddle += n;
            else {
                r->st.el_bad += n;
                kvs_bad(&r->st, l, pos, why);
            }
        }
        if (r->verbose)
            printf("    kv-replay: layer %d pos %d %c block %d: %s%s\n", l, pos, v ? 'V' : 'K', k,
                   scale_differs ? "scale" : "element codes", straddle ? " straddle, adopted" : " NOT a straddle, kept");
        if (straddle) memcpy(bc, bd, bb);
    }
}

#endif
