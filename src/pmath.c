// Single strict-float compilation unit for portable math (R6.164).
//
// Compiled by the Makefile with PMATH_CFLAGS: -fno-fast-math -ffp-contract=off
// -fno-trapping-math -DRUNNER_PMATH_STRICT_BODIES. Every other object in the
// binary (including -ffast-math engine units) sees declarations only, so
// fast-math reassociation and FMA contraction can never alter a Cody-Waite
// reduction or Horner step at any call site.
#if !defined(RUNNER_PMATH_STRICT_BODIES) || !defined(RUNNER_PMATH_IMPL)
#error "src/pmath.c must be compiled with PMATH_CFLAGS (-DRUNNER_PMATH_STRICT_BODIES -DRUNNER_PMATH_IMPL -fno-fast-math -ffp-contract=off)"
#endif
#if defined(__FAST_MATH__)
#error "src/pmath.c must never be compiled with -ffast-math"
#endif

#include "pmath.h"

#if defined(__clang__)
#pragma float_control(precise, on, push)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

double pm_ldexp2(double x, int k) { return pm_ldexp2_body(x, k); }
double pm_exp_d(double x)         { return pm_exp_d_body(x); }
double pm_log_d(double x)         { return pm_log_d_body(x); }
void   pm_sincos_d(double x, double *sn, double *cs) { pm_sincos_d_body(x, sn, cs); }

float p_expf(float x)          { return p_expf_body(x); }
float p_logf(float x)          { return p_logf_body(x); }
float p_sinf(float x)          { return p_sinf_body(x); }
float p_cosf(float x)          { return p_cosf_body(x); }
float p_tanhf(float x)         { return p_tanhf_body(x); }
float p_powf(float x, float y) { return p_powf_body(x, y); }

void p_expf_arr(float *dst, const float *src, int n) {
    if (dst == src) {
        float *restrict p = dst;
        for (int i = 0; i < n; i++) p[i] = p_expf_body(p[i]);
    } else {
        for (int i = 0; i < n; i++) dst[i] = p_expf_body(src[i]);
    }
}

void p_expf_sub_arr(float *dst, const float *src, float bias, int n) {
    if (dst == src) {
        float *restrict p = dst;
        for (int i = 0; i < n; i++) p[i] = p_expf_body(p[i] - bias);
    } else {
        for (int i = 0; i < n; i++) dst[i] = p_expf_body(src[i] - bias);
    }
}

void p_logf_arr(float *dst, const float *src, int n) {
    if (dst == src) {
        float *restrict p = dst;
        for (int i = 0; i < n; i++) p[i] = p_logf_body(p[i]);
    } else {
        for (int i = 0; i < n; i++) dst[i] = p_logf_body(src[i]);
    }
}

void p_sinf_arr(float *dst, const float *src, int n) {
    if (dst == src) {
        float *restrict p = dst;
        for (int i = 0; i < n; i++) p[i] = p_sinf_body(p[i]);
    } else {
        for (int i = 0; i < n; i++) dst[i] = p_sinf_body(src[i]);
    }
}

void p_cosf_arr(float *dst, const float *src, int n) {
    if (dst == src) {
        float *restrict p = dst;
        for (int i = 0; i < n; i++) p[i] = p_cosf_body(p[i]);
    } else {
        for (int i = 0; i < n; i++) dst[i] = p_cosf_body(src[i]);
    }
}

void p_tanhf_arr(float *dst, const float *src, int n) {
    if (dst == src) {
        float *restrict p = dst;
        for (int i = 0; i < n; i++) p[i] = p_tanhf_body(p[i]);
    } else {
        for (int i = 0; i < n; i++) dst[i] = p_tanhf_body(src[i]);
    }
}

void p_powf_arr(float *dst, const float *x, const float *y, int n) {
    for (int i = 0; i < n; i++) dst[i] = p_powf_body(x[i], y[i]);
}

#if defined(__clang__)
#pragma float_control(pop)
#endif
