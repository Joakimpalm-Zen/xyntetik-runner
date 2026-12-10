// Strict-float reference object for tests/test_pmath_gate.c (R6.164).
//
// Compiled with strict T3 float flags (-fno-fast-math -ffp-contract=off
// -DRUNNER_PMATH_STRICT_BODIES, WITHOUT -fno-trapping-math and WITHOUT
// -ffast-math). Holds the authoritative definition of every pmath function.
#ifndef RUNNER_PMATH_STRICT_BODIES
#error "test_pmath_strict_ref.c must be compiled with -DRUNNER_PMATH_STRICT_BODIES -fno-fast-math -ffp-contract=off"
#endif
#if defined(__FAST_MATH__)
#error "test_pmath_strict_ref.c must never be compiled with -ffast-math"
#endif

#include "pmath.h"

double ref_pm_ldexp2(double x, int k) { return pm_ldexp2(x, k); }
double ref_pm_exp_d(double x)         { return pm_exp_d(x); }
double ref_pm_log_d(double x)         { return pm_log_d(x); }
void   ref_pm_sincos_d(double x, double *sn, double *cs) { pm_sincos_d(x, sn, cs); }

float ref_p_expf(float x)          { return p_expf(x); }
float ref_p_logf(float x)          { return p_logf(x); }
float ref_p_sinf(float x)          { return p_sinf(x); }
float ref_p_cosf(float x)          { return p_cosf(x); }
float ref_p_tanhf(float x)         { return p_tanhf(x); }
float ref_p_powf(float x, float y) { return p_powf(x, y); }
