// R6.164 gate (a) and (c): compare every pmath float function (array + scalar
// engine-shaped loops compiled with the build's DEFAULT -ffast-math flags) and
// every double helper against the strict T3 reference object.
//
// Usage:
//   ./test-pmath-gate                       (make test: double boundary/near-ties +
//                                            all named float near-ties + 2^20 sample
//                                            per unary function + 2M powf pairs)
//   ./test-pmath-gate --all [-t N]          (exhaustive 2^32 floats for ALL SIX float
//                                            functions: expf, logf, sinf, cosf, tanhf,
//                                            plus powf(10000,y), powf(0.9,y), powf(x,0.5)
//                                            over 2^32 each + 64M random powf pairs +
//                                            p_expf_sub_arr; sinf/cosf reported by
//                                            magnitude band)
//   ./test-pmath-gate --all --only expf     (exhaustive 2^32 for one function)
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Default-flags (-ffast-math) callers from test_pmath_loop_caller.o
extern void   call_expf_arr(float *dst, const float *src, int n);
extern void   call_expf_sub_arr(float *dst, const float *src, float bias, int n);
extern void   call_logf_arr(float *dst, const float *src, int n);
extern void   call_sinf_arr(float *dst, const float *src, int n);
extern void   call_cosf_arr(float *dst, const float *src, int n);
extern void   call_tanhf_arr(float *dst, const float *src, int n);
extern void   call_powf_arr(float *dst, const float *x, const float *y, int n);
extern void   call_expf_loop(float *dst, const float *src, int n);
extern void   call_logf_loop(float *dst, const float *src, int n);
extern void   call_sinf_loop(float *dst, const float *src, int n);
extern void   call_cosf_loop(float *dst, const float *src, int n);
extern void   call_tanhf_loop(float *dst, const float *src, int n);
extern void   call_powf_loop(float *dst, const float *x, const float *y, int n);
extern double call_pm_ldexp2(double x, int k);
extern double call_pm_exp_d(double x);
extern double call_pm_log_d(double x);
extern void   call_pm_sincos_d(double x, double *sn, double *cs);

// Strict T3 reference from test_pmath_strict_ref.o
extern double ref_pm_ldexp2(double x, int k);
extern double ref_pm_exp_d(double x);
extern double ref_pm_log_d(double x);
extern void   ref_pm_sincos_d(double x, double *sn, double *cs);
extern float  ref_p_expf(float x);
extern float  ref_p_logf(float x);
extern float  ref_p_sinf(float x);
extern float  ref_p_cosf(float x);
extern float  ref_p_tanhf(float x);
extern float  ref_p_powf(float x, float y);

static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float    u2flt(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint64_t dbits(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static double   u2dbl(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static int      fnan(uint32_t u) { return (u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0; }
static int      dnan(uint64_t u) { return (u & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000) &&
                                          (u & UINT64_C(0x000fffffffffffff)) != 0; }

static int float_match(uint32_t got, uint32_t ref, int exact_nan) {
    if (got == ref) return 1;
    if (!exact_nan && fnan(got) && fnan(ref)) return 1;
    return 0;
}

static int double_match(uint64_t got, uint64_t ref) {
    if (got == ref) return 1;
    if (dnan(got) && dnan(ref)) return 1;
    return 0;
}

static uint64_t ulp_dist_f(uint32_t a, uint32_t b) {
    if (fnan(a) || fnan(b)) return (fnan(a) && fnan(b)) ? 0 : UINT64_MAX;
    int64_t ia = (a & 0x80000000u) ? -(int64_t)(a & 0x7fffffffu) : (int64_t)a;
    int64_t ib = (b & 0x80000000u) ? -(int64_t)(b & 0x7fffffffu) : (int64_t)b;
    int64_t d = ia - ib;
    return (uint64_t)(d < 0 ? -d : d);
}

static int g_fail = 0;

// ---- Gate (c): double helpers on boundary and near-tie inputs
static void check_double_helpers(void) {
    static const double D_CASES[] = {
        0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0,
        1e-308, -1e-308, 2.2250738585072014e-308, 5e-324, -5e-324,
        1.7976931348623157e308, -1.7976931348623157e308,
        // R6.164 near-tie float inputs promoted to double (and 2x for tanh)
        68.28939056396484375, -14.56709003448486328125,
        136.5787811279296875, -29.1341800689697265625,
        // R6.164 logf / sinf / cosf near-ties from unknown-mac
        0.011794382706284523, 9.472407341003418,
        15.701078414916992, 17.278738021850586,
        // exp guards & reduction edges
        0.34657359027997264, -0.34657359027997264, 0.6931471805599453, -0.6931471805599453,
        88.72283935546875, 89.0, -103.972076416015625, -104.0,
        708.9999999999999, 709.0, 709.0000000000001,
        -744.9999999999999, -745.0, -745.0000000000001,
        // log mantissa split sqrt(1/2), sqrt(2) and edges
        0.7071067811865475, 0.7071067811865476, 1.4142135623730950, 1.4142135623730952,
        1e-40, 1e40, 10000.0, 500000.0, 1000000.0,
        // sincos pi/2 multiples, RoPE scales, and fmod threshold 1e15
        0.7853981633974483, 1.5707963267948966, 3.1415926535897932, 6.2831853071795865,
        1000.0, -1000.0, 1e5, -1e5, 1e14, -1e14, 1e15, -1e15, 1e16, -1e16,
    };
    const uint64_t D_SPECIAL[] = {
        UINT64_C(0x7ff0000000000000), // +inf
        UINT64_C(0xfff0000000000000), // -inf
        UINT64_C(0x7ff8000000000000), // +qNaN
        UINT64_C(0xfff8000000000000), // -qNaN
        UINT64_C(0x7ff8000000012345), // payload qNaN
        UINT64_C(0x7ff0000000000001), // sNaN
    };
    int n_dbl = 0, diffs = 0;

    static const int KS[] = { -2050, -1023, -1022, -1001, -1000, -150, -1, 0, 1, 128, 1000, 1001, 1022, 1023, 2050 };
    for (size_t i = 0; i < sizeof(D_CASES) / sizeof(D_CASES[0]); i++) {
        double x = D_CASES[i];
        uint64_t ub = dbits(x);
        for (int delta = -1; delta <= 1; delta++) {
            double xd = (delta == 0) ? x : u2dbl(ub + (uint64_t)(int64_t)delta);
            uint64_t g, r;
            g = dbits(call_pm_exp_d(xd)); r = dbits(ref_pm_exp_d(xd));
            if (!double_match(g, r)) {
                if (diffs == 0) fprintf(stderr, "FAIL: pm_exp_d(%a): got %016" PRIx64 " ref %016" PRIx64 "\n", xd, g, r);
                diffs++;
            }
            g = dbits(call_pm_log_d(xd)); r = dbits(ref_pm_log_d(xd));
            if (!double_match(g, r)) {
                if (diffs == 0) fprintf(stderr, "FAIL: pm_log_d(%a): got %016" PRIx64 " ref %016" PRIx64 "\n", xd, g, r);
                diffs++;
            }
            double gs = 0, gc = 0, rs = 0, rc = 0;
            call_pm_sincos_d(xd, &gs, &gc);
            ref_pm_sincos_d(xd, &rs, &rc);
            if (!double_match(dbits(gs), dbits(rs)) || !double_match(dbits(gc), dbits(rc))) {
                if (diffs == 0) fprintf(stderr, "FAIL: pm_sincos_d(%a): got (%016" PRIx64 ",%016" PRIx64 ") ref (%016" PRIx64 ",%016" PRIx64 ")\n",
                                        xd, dbits(gs), dbits(gc), dbits(rs), dbits(rc));
                diffs++;
            }
            n_dbl += 3;
        }
        for (size_t ki = 0; ki < sizeof(KS) / sizeof(KS[0]); ki++) {
            uint64_t g = dbits(call_pm_ldexp2(x, KS[ki]));
            uint64_t r = dbits(ref_pm_ldexp2(x, KS[ki]));
            if (!double_match(g, r)) {
                if (diffs == 0) fprintf(stderr, "FAIL: pm_ldexp2(%a, %d): got %016" PRIx64 " ref %016" PRIx64 "\n", x, KS[ki], g, r);
                diffs++;
            }
            n_dbl++;
        }
    }
    for (size_t i = 0; i < sizeof(D_SPECIAL) / sizeof(D_SPECIAL[0]); i++) {
        double xd = u2dbl(D_SPECIAL[i]);
        uint64_t g, r;
        g = dbits(call_pm_exp_d(xd)); r = dbits(ref_pm_exp_d(xd));
        if (!double_match(g, r)) { if (diffs == 0) fprintf(stderr, "FAIL: pm_exp_d(special %016" PRIx64 "): got %016" PRIx64 " ref %016" PRIx64 "\n", D_SPECIAL[i], g, r); diffs++; }
        g = dbits(call_pm_log_d(xd)); r = dbits(ref_pm_log_d(xd));
        if (!double_match(g, r)) { if (diffs == 0) fprintf(stderr, "FAIL: pm_log_d(special %016" PRIx64 "): got %016" PRIx64 " ref %016" PRIx64 "\n", D_SPECIAL[i], g, r); diffs++; }
        double gs = 0, gc = 0, rs = 0, rc = 0;
        call_pm_sincos_d(xd, &gs, &gc); ref_pm_sincos_d(xd, &rs, &rc);
        if (!double_match(dbits(gs), dbits(rs)) || !double_match(dbits(gc), dbits(rc))) {
            if (diffs == 0) fprintf(stderr, "FAIL: pm_sincos_d(special %016" PRIx64 ")\n", D_SPECIAL[i]);
            diffs++;
        }
        g = dbits(call_pm_ldexp2(xd, 10)); r = dbits(ref_pm_ldexp2(xd, 10));
        if (!double_match(g, r)) { if (diffs == 0) fprintf(stderr, "FAIL: pm_ldexp2(special %016" PRIx64 ")\n", D_SPECIAL[i]); diffs++; }
        n_dbl += 4;
    }
    printf("pmath-gate: double helpers (pm_ldexp2/exp_d/log_d/sincos_d): %d checks, %d differ\n", n_dbl, diffs);
    fflush(stdout);
    if (diffs) g_fail = 1;
}

// ---- Magnitude bands for sinf / cosf reporting (error grows with |x| when pio2_lo drops)
enum { NBANDS = 10 };
static const char *const BAND_NAMES[NBANDS] = {
    "|x|<=1",
    "(1, 10]",
    "(10, 100]",
    "(100, 1e3]",
    "(1e3, 1e4]",
    "(1e4, 1e5]",
    "(1e5, 1e7]",
    "(1e7, 1e15]",
    "(1e15, FLT_MAX]",
    "inf/NaN",
};

static int mag_band(uint32_t xb) {
    uint32_t ax = xb & 0x7fffffffu;
    if (ax >= 0x7f800000u) return 9;
    float a = u2flt(ax);
    if (a <= 1.0f) return 0;
    if (a <= 10.0f) return 1;
    if (a <= 100.0f) return 2;
    if (a <= 1e3f) return 3;
    if (a <= 1e4f) return 4;
    if (a <= 1e5f) return 5;
    if (a <= 1e7f) return 6;
    if (a <= 1e15f) return 7;
    return 8;
}

typedef struct {
    uint64_t total;
    uint64_t arr_diff;
    uint64_t loop_diff;
    uint64_t max_ulp;
    double   max_abs;
    uint32_t sample_x, sample_got, sample_ref;
} band_stat;

// ---- Gate (a): unary float functions (array + scalar loop)
typedef void (*arr_fn)(float *, const float *, int);
typedef float (*ref_fn)(float);

typedef struct {
    const char *name;
    arr_fn      arr;
    arr_fn      loop;
    ref_fn      ref;
    int         exact_nan;
    int         by_band;
} unary_spec;

static const unary_spec UNARY[] = {
    { "expf",  call_expf_arr,  call_expf_loop,  ref_p_expf,  1, 0 },
    { "logf",  call_logf_arr,  call_logf_loop,  ref_p_logf,  0, 0 },
    { "sinf",  call_sinf_arr,  call_sinf_loop,  ref_p_sinf,  0, 1 },
    { "cosf",  call_cosf_arr,  call_cosf_loop,  ref_p_cosf,  0, 1 },
    { "tanhf", call_tanhf_arr, call_tanhf_loop, ref_p_tanhf, 0, 0 },
};

static const uint32_t NAMED_F[] = {
    0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u,
    0x7fc00000u, 0xffc00000u, 0x7fc12345u, 0xffd2468au,
    0x7f800001u, 0x7fa00000u, 0xff800001u, 0x7fffffffu, 0xffffffffu,
    0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu,
    0x00800000u, 0x80800000u, 0x7f7fffffu, 0xff7fffffu,
    // R6.164 clang/gcc near-tie inputs (expf, logf, sinf, cosf)
    0x4288942bu, 0xc16912cdu,
    0x4288942au, 0x4288942cu, 0xc16912ccu, 0xc16912ceu,
    0x3c413d3au, 0x41178febu, // logf near-ties
    0x417b379au, 0x418a3adau, // sinf (15.7010784) & cosf (17.278738) examples
    // exp / tanh / log / sincos edges
    0x3f800000u, 0xbf800000u, 0x3eb17218u, 0xbeb17218u,
    0x42b17217u, 0x42b17218u, 0x42b20000u, 0xc2cff1b4u, 0xc2cff1b5u, 0xc2d00000u,
    0x38d1b717u, 0xb8d1b717u, // +-1e-4 (tanh threshold)
    0x41a00000u, 0xc1a00000u, // +-20 (tanh clamp)
    0x3fc90fdbu, 0xbfc90fdbu, // +-pi/2
    0x47c35000u, 0xc7c35000u, // +-1e5
    0x58635fa9u, 0xd8635fa9u, // +-1e15
};

enum { CHUNK = 4096 };

typedef struct {
    const unary_spec *spec;
    uint64_t          start;
    uint64_t          end;
    int               all;
    int               skip_nan;
    uint64_t          skipped_nan;
    uint64_t          arr_diff;
    uint64_t          fin_arr_diff;
    uint64_t          loop_diff;
    uint32_t          first_arr_x, first_arr_got, first_arr_ref;
    uint32_t          first_fin_x, first_fin_got, first_fin_ref;
    uint32_t          first_loop_x, first_loop_got, first_loop_ref;
    band_stat         bands[NBANDS];
} sweep_job;

static uint32_t sample20(uint32_t i) {
    return (i << 12) | ((i * 2654435761u) >> 20);
}

static void *sweep_worker(void *arg) {
    sweep_job *J = arg;
    const unary_spec *S = J->spec;
    float in[CHUNK], out_arr[CHUNK], out_loop[CHUNK];
    for (uint64_t base = J->start; base < J->end; base += CHUNK) {
        int raw_n = (J->end - base > CHUNK) ? CHUNK : (int)(J->end - base);
        int n = 0;
        for (int i = 0; i < raw_n; i++) {
            uint32_t idx = (uint32_t)(base + (uint64_t)i);
            uint32_t xb = J->all ? idx : sample20(idx);
            if (J->skip_nan && fnan(xb)) { J->skipped_nan++; continue; }
            in[n++] = u2flt(xb);
        }
        if (n == 0) continue;
        S->arr(out_arr, in, n);
        S->loop(out_loop, in, n);
        for (int i = 0; i < n; i++) {
            uint32_t xb = fbits(in[i]);
            uint32_t rf = fbits(S->ref(in[i]));
            uint32_t ga = fbits(out_arr[i]);
            uint32_t gl = fbits(out_loop[i]);
            int b = S->by_band ? mag_band(xb) : 0;
            if (S->by_band) J->bands[b].total++;
            if (!float_match(ga, rf, S->exact_nan)) {
                if (!J->arr_diff) { J->first_arr_x = xb; J->first_arr_got = ga; J->first_arr_ref = rf; }
                J->arr_diff++;
                if ((xb & 0x7f800000u) != 0x7f800000u) {
                    if (!J->fin_arr_diff) { J->first_fin_x = xb; J->first_fin_got = ga; J->first_fin_ref = rf; }
                    J->fin_arr_diff++;
                }
                if (S->by_band) {
                    band_stat *B = &J->bands[b];
                    if (!B->arr_diff) { B->sample_x = xb; B->sample_got = ga; B->sample_ref = rf; }
                    B->arr_diff++;
                    uint64_t u = ulp_dist_f(ga, rf);
                    if (u != UINT64_MAX && u > B->max_ulp) B->max_ulp = u;
                    if (isfinite(out_arr[i]) && isfinite(u2flt(rf))) {
                        double ae = fabs((double)out_arr[i] - (double)u2flt(rf));
                        if (ae > B->max_abs) B->max_abs = ae;
                    }
                }
            }
            if (!float_match(gl, rf, S->exact_nan)) {
                if (!J->loop_diff) { J->first_loop_x = xb; J->first_loop_got = gl; J->first_loop_ref = rf; }
                J->loop_diff++;
                if (S->by_band) J->bands[b].loop_diff++;
            }
        }
    }
    return NULL;
}

static void run_unary(const unary_spec *S, int all, int nthreads, int skip_nan) {
    int nn = (int)(sizeof(NAMED_F) / sizeof(NAMED_F[0]));
    float in[128], out_a[128], out_ip[128], out_l[128];
    for (int i = 0; i < nn; i++) { in[i] = u2flt(NAMED_F[i]); out_ip[i] = in[i]; }
    S->arr(out_a, in, nn);
    S->arr(out_ip, out_ip, nn);
    S->loop(out_l, in, nn);
    int named_diff = 0;
    for (int i = 0; i < nn; i++) {
        uint32_t rf = fbits(S->ref(in[i]));
        if (!float_match(fbits(out_a[i]), rf, S->exact_nan) ||
            !float_match(fbits(out_ip[i]), rf, S->exact_nan) ||
            !float_match(fbits(out_l[i]), rf, S->exact_nan)) {
            if (!named_diff)
                fprintf(stderr, "FAIL: p_%s named x=%08" PRIx32 " (%a): arr=%08" PRIx32 " inplace=%08" PRIx32
                                " loop=%08" PRIx32 " ref=%08" PRIx32 "\n",
                        S->name, NAMED_F[i], (double)in[i], fbits(out_a[i]), fbits(out_ip[i]), fbits(out_l[i]), rf);
            named_diff++;
        }
    }

    uint64_t total = all ? (UINT64_C(1) << 32) : (UINT64_C(1) << 20);
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;
    if (!all) nthreads = 1;

    sweep_job jobs[32];
    pthread_t th[32];
    uint64_t per = (total + (uint64_t)nthreads - 1) / (uint64_t)nthreads;
    per = ((per + CHUNK - 1) / CHUNK) * CHUNK;
    int launched = 0;
    for (int t = 0; t < nthreads; t++) {
        uint64_t st = (uint64_t)t * per;
        if (st >= total) break;
        uint64_t en = st + per;
        if (en > total) en = total;
        memset(&jobs[t], 0, sizeof jobs[t]);
        jobs[t].spec = S;
        jobs[t].start = st;
        jobs[t].end = en;
        jobs[t].all = all;
        jobs[t].skip_nan = skip_nan;
        launched++;
    }
    for (int t = 1; t < launched; t++) pthread_create(&th[t], NULL, sweep_worker, &jobs[t]);
    sweep_worker(&jobs[0]);
    for (int t = 1; t < launched; t++) pthread_join(th[t], NULL);

    uint64_t arr_diff = 0, fin_arr_diff = 0, loop_diff = 0, skipped_nan = 0;
    uint32_t fax = 0, fag = 0, far = 0, ffx = 0, ffg = 0, ffr = 0, flx = 0, flg = 0, flr = 0;
    band_stat agg[NBANDS];
    memset(agg, 0, sizeof agg);
    for (int t = 0; t < launched; t++) {
        if (jobs[t].arr_diff && !arr_diff) { fax = jobs[t].first_arr_x; fag = jobs[t].first_arr_got; far = jobs[t].first_arr_ref; }
        if (jobs[t].fin_arr_diff && !fin_arr_diff) { ffx = jobs[t].first_fin_x; ffg = jobs[t].first_fin_got; ffr = jobs[t].first_fin_ref; }
        if (jobs[t].loop_diff && !loop_diff) { flx = jobs[t].first_loop_x; flg = jobs[t].first_loop_got; flr = jobs[t].first_loop_ref; }
        arr_diff += jobs[t].arr_diff;
        fin_arr_diff += jobs[t].fin_arr_diff;
        loop_diff += jobs[t].loop_diff;
        skipped_nan += jobs[t].skipped_nan;
        if (S->by_band) {
            for (int b = 0; b < NBANDS; b++) {
                const band_stat *src = &jobs[t].bands[b];
                band_stat *dst = &agg[b];
                if (src->arr_diff && !dst->arr_diff) {
                    dst->sample_x = src->sample_x;
                    dst->sample_got = src->sample_got;
                    dst->sample_ref = src->sample_ref;
                }
                dst->total += src->total;
                dst->arr_diff += src->arr_diff;
                dst->loop_diff += src->loop_diff;
                if (src->max_ulp > dst->max_ulp) dst->max_ulp = src->max_ulp;
                if (src->max_abs > dst->max_abs) dst->max_abs = src->max_abs;
            }
        }
    }

    printf("pmath-gate: p_%-5s (%s): %" PRIu64 " inputs (skipped_nan=%" PRIu64 "): arr_diff=%" PRIu64
           " (finite=%" PRIu64 ") loop_diff=%" PRIu64 " named_diff=%d\n",
           S->name, all ? "2^32" : "2^20", total - skipped_nan, skipped_nan, arr_diff, fin_arr_diff, loop_diff, named_diff);
    if (S->by_band) {
        for (int b = 0; b < NBANDS; b++) {
            const band_stat *B = &agg[b];
            printf("  band %-16s: total=%10" PRIu64 " arr_diff=%10" PRIu64 " loop_diff=%10" PRIu64
                   " max_ulp=%" PRIu64 " max_abs=%.3e",
                   BAND_NAMES[b], B->total, B->arr_diff, B->loop_diff, B->max_ulp, B->max_abs);
            if (B->arr_diff)
                printf(" (ex x=%08" PRIx32 " %.9g got=%08" PRIx32 " ref=%08" PRIx32 ")",
                       B->sample_x, (double)u2flt(B->sample_x), B->sample_got, B->sample_ref);
            printf("\n");
        }
    }
    if (fin_arr_diff) {
        printf("  first finite arr_diff: x=%08" PRIx32 " (%.9g / %a) got=%08" PRIx32 " ref=%08" PRIx32 "\n",
               ffx, (double)u2flt(ffx), (double)u2flt(ffx), ffg, ffr);
    }
    fflush(stdout);
    if (arr_diff) {
        fprintf(stderr, "FAIL: p_%s arr: %" PRIu64 " diffs; first x=%08" PRIx32 " (%a) got=%08" PRIx32 " ref=%08" PRIx32 "\n",
                S->name, arr_diff, fax, (double)u2flt(fax), fag, far);
        g_fail = 1;
    }
    if (loop_diff) {
        fprintf(stderr, "FAIL: p_%s loop: %" PRIu64 " diffs; first x=%08" PRIx32 " (%a) got=%08" PRIx32 " ref=%08" PRIx32 "\n",
                S->name, loop_diff, flx, (double)u2flt(flx), flg, flr);
        g_fail = 1;
    }
    if (named_diff) g_fail = 1;
}

static void run_expf_sub(int all) {
    static const float BIASES[] = { 0.0f, 1.5f, -3.25f, 40.0f };
    uint64_t total = all ? (UINT64_C(1) << 24) : (UINT64_C(1) << 18);
    uint64_t diffs = 0;
    float in[CHUNK], out_oop[CHUNK], out_ip[CHUNK];
    for (size_t bi = 0; bi < sizeof(BIASES) / sizeof(BIASES[0]); bi++) {
        float bias = BIASES[bi];
        for (uint64_t base = 0; base < total; base += CHUNK) {
            int n = (total - base > CHUNK) ? CHUNK : (int)(total - base);
            for (int i = 0; i < n; i++) {
                uint32_t j = (uint32_t)(base + (uint64_t)i);
                uint32_t xb = all ? ((j << 8) | ((j * 151u) & 0xffu)) : sample20(j);
                in[i] = u2flt(xb);
                out_ip[i] = in[i];
            }
            call_expf_sub_arr(out_oop, in, bias, n);
            call_expf_sub_arr(out_ip, out_ip, bias, n);
            for (int i = 0; i < n; i++) {
                uint32_t rf = fbits(ref_p_expf(in[i] - bias));
                if (!float_match(fbits(out_oop[i]), rf, 1) || !float_match(fbits(out_ip[i]), rf, 1)) {
                    if (!diffs) fprintf(stderr, "FAIL: p_expf_sub_arr bias=%a x=%08" PRIx32 " oop=%08" PRIx32 " ip=%08" PRIx32 " ref=%08" PRIx32 "\n",
                                        (double)bias, fbits(in[i]), fbits(out_oop[i]), fbits(out_ip[i]), rf);
                    diffs++;
                }
            }
        }
    }
    printf("pmath-gate: p_expf_sub_arr (4 biases x %" PRIu64 "): diffs=%" PRIu64 "\n", total, diffs);
    fflush(stdout);
    if (diffs) g_fail = 1;
}

// ---- Exhaustive 2^32 1-arg slices of p_powf (matches unknown-mac's 3 slices)
typedef struct {
    int      vary_x;    // 0: fixed base c, vary y over 2^32; 1: vary x over 2^32, fixed exp c
    float    fixed_c;
    int      skip_nan;
    uint64_t start;
    uint64_t end;
    uint64_t skipped_nan;
    uint64_t arr_diff;
    uint64_t fin_arr_diff;
    uint64_t loop_diff;
    uint32_t first_x, first_got, first_ref;
    uint32_t first_fx, first_fg, first_fr;
} pow_slice_job;

static void *pow_slice_worker(void *arg) {
    pow_slice_job *J = arg;
    float xs[CHUNK], ys[CHUNK], oa[CHUNK], ol[CHUNK];
    for (uint64_t base = J->start; base < J->end; base += CHUNK) {
        int raw_n = (J->end - base > CHUNK) ? CHUNK : (int)(J->end - base);
        int n = 0;
        for (int i = 0; i < raw_n; i++) {
            uint32_t ub = (uint32_t)(base + (uint64_t)i);
            if (J->skip_nan && fnan(ub)) { J->skipped_nan++; continue; }
            float v = u2flt(ub);
            if (J->vary_x) { xs[n] = v; ys[n] = J->fixed_c; }
            else           { xs[n] = J->fixed_c; ys[n] = v; }
            n++;
        }
        if (n == 0) continue;
        call_powf_arr(oa, xs, ys, n);
        call_powf_loop(ol, xs, ys, n);
        for (int i = 0; i < n; i++) {
            uint32_t rf = fbits(ref_p_powf(xs[i], ys[i]));
            uint32_t ga = fbits(oa[i]);
            uint32_t gl = fbits(ol[i]);
            uint32_t vb = fbits(J->vary_x ? xs[i] : ys[i]);
            if (!float_match(ga, rf, 0)) {
                if (!J->arr_diff) {
                    J->first_x = vb;
                    J->first_got = ga;
                    J->first_ref = rf;
                }
                J->arr_diff++;
                if ((vb & 0x7f800000u) != 0x7f800000u) {
                    if (!J->fin_arr_diff) {
                        J->first_fx = vb;
                        J->first_fg = ga;
                        J->first_fr = rf;
                    }
                    J->fin_arr_diff++;
                }
            }
            if (!float_match(gl, rf, 0)) J->loop_diff++;
        }
    }
    return NULL;
}

static void run_powf_slice(const char *label, int vary_x, float c, int nthreads, int skip_nan) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;
    uint64_t total = UINT64_C(1) << 32;
    pow_slice_job jobs[32];
    pthread_t th[32];
    uint64_t per = (total + (uint64_t)nthreads - 1) / (uint64_t)nthreads;
    per = ((per + CHUNK - 1) / CHUNK) * CHUNK;
    int launched = 0;
    for (int t = 0; t < nthreads; t++) {
        uint64_t st = (uint64_t)t * per;
        if (st >= total) break;
        uint64_t en = st + per;
        if (en > total) en = total;
        memset(&jobs[t], 0, sizeof jobs[t]);
        jobs[t].vary_x = vary_x;
        jobs[t].fixed_c = c;
        jobs[t].skip_nan = skip_nan;
        jobs[t].start = st;
        jobs[t].end = en;
        launched++;
    }
    for (int t = 1; t < launched; t++) pthread_create(&th[t], NULL, pow_slice_worker, &jobs[t]);
    pow_slice_worker(&jobs[0]);
    for (int t = 1; t < launched; t++) pthread_join(th[t], NULL);

    uint64_t ad = 0, fad = 0, ld = 0, sn = 0;
    uint32_t fx = 0, fg = 0, fr = 0, ffx = 0, ffg = 0, ffr = 0;
    for (int t = 0; t < launched; t++) {
        if (jobs[t].arr_diff && !ad) { fx = jobs[t].first_x; fg = jobs[t].first_got; fr = jobs[t].first_ref; }
        if (jobs[t].fin_arr_diff && !fad) { ffx = jobs[t].first_fx; ffg = jobs[t].first_fg; ffr = jobs[t].first_fr; }
        ad += jobs[t].arr_diff;
        fad += jobs[t].fin_arr_diff;
        ld += jobs[t].loop_diff;
        sn += jobs[t].skipped_nan;
    }
    printf("pmath-gate: p_powf %-16s (2^32, skipped_nan=%" PRIu64 "): arr_diff=%" PRIu64
           " (finite=%" PRIu64 ") loop_diff=%" PRIu64 "\n", label, sn, ad, fad, ld);
    if (fad) {
        printf("  first finite arr_diff: v=%08" PRIx32 " (%.9g / %a) got=%08" PRIx32 " ref=%08" PRIx32 "\n",
               ffx, (double)u2flt(ffx), (double)u2flt(ffx), ffg, ffr);
    }
    fflush(stdout);
    if (ad || ld) {
        fprintf(stderr, "FAIL: p_powf %s: arr_diff=%" PRIu64 " loop_diff=%" PRIu64
                        " first=%08" PRIx32 " (%.9g) got=%08" PRIx32 " ref=%08" PRIx32 "\n",
                label, ad, ld, fx, (double)u2flt(fx), fg, fr);
        g_fail = 1;
    }
}

static uint64_t g_rng = UINT64_C(0x9E3779B97F4A7C15);
static uint32_t rng32(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float rng_range(float lo, float hi) {
    return lo + (hi - lo) * (float)(rng32() & 0xffffffu) / 16777216.0f;
}

static void run_powf(int all, int nthreads, int skip_nan) {
    static const float BASES[] = { -2.0f, -0.0f, 0.0f, 1e-37f, 1e-30f, 0.5f, 0.9f, 0.95f, 0.99f, 0.999f, 0.9999f,
                                   1.0f, 2.0f, 10000.0f, 500000.0f, 1000000.0f, 1e30f };
    static const float EXPS[]  = { -10.0f, -7.86213303f, -4.0f, -1.0f, -0.5f, -0.0625f, -0.0f, 0.0f, 0.0625f, 0.5f,
                                   1.0f, 2.0f, 3.0f, 10.0f, 100.0f, 1000.0f };
    float xs[CHUNK], ys[CHUNK], oa[CHUNK], ol[CHUNK];
    uint64_t arr_diff = 0, loop_diff = 0, checked = 0;

    int k = 0;
    for (size_t bi = 0; bi < sizeof(BASES) / sizeof(BASES[0]); bi++) {
        for (size_t ei = 0; ei < sizeof(EXPS) / sizeof(EXPS[0]); ei++) {
            xs[k] = BASES[bi]; ys[k] = EXPS[ei]; k++;
        }
    }
    call_powf_arr(oa, xs, ys, k);
    call_powf_loop(ol, xs, ys, k);
    for (int i = 0; i < k; i++) {
        uint32_t rf = fbits(ref_p_powf(xs[i], ys[i]));
        if (!float_match(fbits(oa[i]), rf, 0)) {
            if (!arr_diff) fprintf(stderr, "FAIL: p_powf named arr (%a, %a): got=%08" PRIx32 " ref=%08" PRIx32 "\n",
                                   (double)xs[i], (double)ys[i], fbits(oa[i]), rf);
            arr_diff++;
        }
        if (!float_match(fbits(ol[i]), rf, 0)) {
            if (!loop_diff) fprintf(stderr, "FAIL: p_powf named loop (%a, %a): got=%08" PRIx32 " ref=%08" PRIx32 "\n",
                                    (double)xs[i], (double)ys[i], fbits(ol[i]), rf);
            loop_diff++;
        }
    }
    checked += (uint64_t)k;

    uint64_t pairs = all ? UINT64_C(64000000) : UINT64_C(2000000);
    for (uint64_t base = 0; base < pairs; base += CHUNK) {
        int n = (pairs - base > CHUNK) ? CHUNK : (int)(pairs - base);
        for (int i = 0; i < n; i++) {
            if ((i & 7) == 0) {
                uint32_t u = rng32();
                if (skip_nan && fnan(u)) u &= ~0x00800000u;
                xs[i] = u2flt(u);
                ys[i] = rng_range(-10.0f, 10.0f);
            } else {
                xs[i] = rng_range(1e-6f, 1e6f);
                ys[i] = rng_range(-8.0f, 8.0f);
            }
        }
        call_powf_arr(oa, xs, ys, n);
        call_powf_loop(ol, xs, ys, n);
        for (int i = 0; i < n; i++) {
            uint32_t rf = fbits(ref_p_powf(xs[i], ys[i]));
            if (!float_match(fbits(oa[i]), rf, 0)) {
                if (!arr_diff) fprintf(stderr, "FAIL: p_powf arr (%a, %a): got=%08" PRIx32 " ref=%08" PRIx32 "\n",
                                       (double)xs[i], (double)ys[i], fbits(oa[i]), rf);
                arr_diff++;
            }
            if (!float_match(fbits(ol[i]), rf, 0)) {
                if (!loop_diff) fprintf(stderr, "FAIL: p_powf loop (%a, %a): got=%08" PRIx32 " ref=%08" PRIx32 "\n",
                                        (double)xs[i], (double)ys[i], fbits(ol[i]), rf);
                loop_diff++;
            }
        }
        checked += (uint64_t)n;
    }
    printf("pmath-gate: p_powf  (%" PRIu64 " pairs): arr_diff=%" PRIu64 " loop_diff=%" PRIu64 "\n",
           checked, arr_diff, loop_diff);
    fflush(stdout);
    if (arr_diff || loop_diff) g_fail = 1;

    if (all) {
        run_powf_slice("(10000, all y)", 0, 10000.0f, nthreads, skip_nan);
        run_powf_slice("(0.9, all y)",   0, 0.9f,     nthreads, skip_nan);
        run_powf_slice("(all x, 0.5)",   1, 0.5f,     nthreads, skip_nan);
    }
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    int all = 0, nthreads = 1, skip_nan = 0;
    const char *only = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--all") == 0) all = 1;
        else if (strcmp(argv[i], "--skip-nan") == 0) skip_nan = 1;
        else if (strcmp(argv[i], "--only") == 0 && i + 1 < argc) only = argv[++i];
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) nthreads = atoi(argv[++i]);
    }

    if (!only || strcmp(only, "double") == 0) check_double_helpers();
    for (size_t i = 0; i < sizeof(UNARY) / sizeof(UNARY[0]); i++) {
        if (only && strcmp(only, UNARY[i].name) != 0) continue;
        run_unary(&UNARY[i], all, nthreads, skip_nan);
    }
    if (!only || strcmp(only, "expf_sub") == 0) run_expf_sub(all);
    if (!only || strcmp(only, "powf") == 0) run_powf(all, nthreads, skip_nan);

    if (g_fail) {
        fprintf(stderr, "pmath-gate: FAILED\n");
        return 1;
    }
    printf("pmath-gate: OK\n");
    return 0;
}
