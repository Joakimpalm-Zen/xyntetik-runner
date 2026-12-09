// Default-flags (-ffast-math) engine-shaped loop caller for tests/test_pmath_gate.c (R6.164).
//
// Compiled with the build's DEFAULT $(CFLAGS) (including -ffast-math on default
// builds). Calls every pmath float function through BOTH its array entry point
// and an engine-shaped scalar loop, and calls every double helper.
//
// When PMATH_MAIN_PROBE is defined (used only to demonstrate that this gate
// FAILS against origin/main's inline pmath.h before R6.164), the array callers
// expand to direct loops over main's inline p_* functions so -ffast-math
// reassociation and FMA contraction fire inside this translation unit.
#include "pmath.h"

void call_expf_arr(float *dst, const float *src, int n) {
#ifdef PMATH_MAIN_PROBE
    for (int i = 0; i < n; i++) dst[i] = p_expf(src[i]);
#else
    p_expf_arr(dst, src, n);
#endif
}

void call_expf_sub_arr(float *dst, const float *src, float bias, int n) {
#ifdef PMATH_MAIN_PROBE
    for (int i = 0; i < n; i++) dst[i] = p_expf(src[i] - bias);
#else
    p_expf_sub_arr(dst, src, bias, n);
#endif
}

void call_logf_arr(float *dst, const float *src, int n) {
#ifdef PMATH_MAIN_PROBE
    for (int i = 0; i < n; i++) dst[i] = p_logf(src[i]);
#else
    p_logf_arr(dst, src, n);
#endif
}

void call_sinf_arr(float *dst, const float *src, int n) {
#ifdef PMATH_MAIN_PROBE
    for (int i = 0; i < n; i++) dst[i] = p_sinf(src[i]);
#else
    p_sinf_arr(dst, src, n);
#endif
}

void call_cosf_arr(float *dst, const float *src, int n) {
#ifdef PMATH_MAIN_PROBE
    for (int i = 0; i < n; i++) dst[i] = p_cosf(src[i]);
#else
    p_cosf_arr(dst, src, n);
#endif
}

void call_tanhf_arr(float *dst, const float *src, int n) {
#ifdef PMATH_MAIN_PROBE
    for (int i = 0; i < n; i++) dst[i] = p_tanhf(src[i]);
#else
    p_tanhf_arr(dst, src, n);
#endif
}

void call_powf_arr(float *dst, const float *x, const float *y, int n) {
#ifdef PMATH_MAIN_PROBE
    for (int i = 0; i < n; i++) dst[i] = p_powf(x[i], y[i]);
#else
    p_powf_arr(dst, x, y, n);
#endif
}

void call_expf_loop(float *dst, const float *src, int n)  { for (int i = 0; i < n; i++) dst[i] = p_expf(src[i]); }
void call_logf_loop(float *dst, const float *src, int n)  { for (int i = 0; i < n; i++) dst[i] = p_logf(src[i]); }
void call_sinf_loop(float *dst, const float *src, int n)  { for (int i = 0; i < n; i++) dst[i] = p_sinf(src[i]); }
void call_cosf_loop(float *dst, const float *src, int n)  { for (int i = 0; i < n; i++) dst[i] = p_cosf(src[i]); }
void call_tanhf_loop(float *dst, const float *src, int n) { for (int i = 0; i < n; i++) dst[i] = p_tanhf(src[i]); }
void call_powf_loop(float *dst, const float *x, const float *y, int n) {
    for (int i = 0; i < n; i++) dst[i] = p_powf(x[i], y[i]);
}

double call_pm_ldexp2(double x, int k) { return pm_ldexp2(x, k); }
double call_pm_exp_d(double x)         { return pm_exp_d(x); }
double call_pm_log_d(double x)         { return pm_log_d(x); }
void   call_pm_sincos_d(double x, double *sn, double *cs) { pm_sincos_d(x, sn, cs); }
