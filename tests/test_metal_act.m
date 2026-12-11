// The Metal library's activation kernels against the CPU route's own
// functions, act.h's silu_f and sigmoid_f (R6.123).
//
// Why: the library is compiled with default options, so a bare exp() is the
// device's FAST exp, and its error differs between Apple GPU generations. On
// one generation it reached 16 ulp in [-20, 20] and 64 near +-87 against a
// correctly rounded exp, where libm's expf stays within 1. k_silu_mul
// inherited that error, and test-kv-tol's k8v4 arm on test-q40.gguf read 5.48x
// its floor there, while an older generation read 0.01x. Several kernels also
// lacked act.h's -80 cut point, so a -inf input gave NaN where the CPU gives
// 0. The kernels now call act_silu and act_sigmoid (kernels.metal), and this
// test runs every kernel that does, as the backend dispatches it, with its
// other inputs set so that its output is the activation itself, or, where the
// kernel multiplies by an up projection, the activation times a deterministic
// up value in the CPU's own order, (g / (1 + expf(-g))) * u as model.c's
// gated_act has it (the multiply is where a fast-math compiler may reorder):
//
//   k_silu_mul, k_head_sigmoid_mul, k_sigmoid_mul, k_moe_actmul,
//   k_moe_gua_f32 (MOE_GUA_KERNEL), k_dn_conv, k_dn_recur (beta),
//   k_dn_gnorm, k_m2_conv, and k_m2_gnorm (its RMS scale replayed on the host),
//   and gpt-oss's swiglu_oai through k_moe_actmul and k_moe_gua_f32 (act 2),
//   against a copy of model.c's gated_act ACT_SWIGLU_OAI branch.
//
// Inputs are deterministic: zero, the smallest normals, +-20, the -80 and 80
// cut points either side, the exp overflow edge near 88, +-infinity, and an
// even grid over [-90, 90]. The reference is the host's function, compiled
// here without fast math. The bound, MAX_ULP, is stated and was measured on
// the newer generation: 5 ulp for the SiLU times its up value, 4 for the
// sigmoid; the fast exp read 61 and more. A host result within 16 smallest
// normals of zero may come back as 0: Metal's float arithmetic flushes
// subnormals, and here a subnormal SiLU or gate value times an up factor below
// 8 can still round to a normal number on the host. Those are counted apart.
// A NaN from the device is always a failure. Skips (not passes) without a
// Metal device.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/act.h"            // silu_f, sigmoid_f: the CPU route's functions
#include "../src/kernels_metal.h"  // k_metal_src

enum { GRID = 1 << 18, MAX_ULP = 8, HV = 256, PER_G = 256 };
// The largest error bounds one element; a small SAME-SIGN error in every
// activation adds up through the layers instead (an older GPU generation
// moved 6213 of 6216 olmo2 logits that way while every element stayed inside
// MAX_ULP). So each kernel's mean SIGNED error over [-20, 20], every input
// counted, must stay within this bound. It was registered before the fix
// was read against it: the previous commit's kernels read 0.645 to 0.68 ulp
// on the newer generation and fail it.
#define MAX_MEAN_SIGNED_ULP 0.5


// kernels.metal's argument structs, field for field (as src/metal.m mirrors them)
typedef struct { int n, convdim, histn, K, in_stride, sk, ng, nh, hv, keydim, inner;
                 float l2_eps, rms_eps; } dn_args;
typedef struct { int n, conv_dim, histn, K, d_in_proj, inner, ng, nh, hd, ds;
                 float rms_eps; } m2_args;
typedef struct { int n_in, n_out; uint64_t g_off, u_off, estride_g, estride_u;
                 int xs, has_bias, act, slots_per_token, ys; } moe_gua_args;

static id<MTLDevice> dev;
static id<MTLLibrary> lib;
static id<MTLCommandQueue> queue;
static int failures;

// model.c gated_act, ACT_SWIGLU_OAI branch, line for line (it is static there)
static float swiglu_oai_host(float g, float u) {
    const float alpha = 1.702f, limit = 7.0f;
    float x = g < limit ? g : limit;
    float y = u < -limit ? -limit : (u > limit ? limit : u);
    float gl = x < -50.0f ? 0.0f : x / (1.0f + expf(alpha * -x));
    return gl * (y + 1.0f);
}

static int64_t ord(float f) { int32_t i; memcpy(&i, &f, 4); return i < 0 ? (int64_t)INT32_MIN - i : i; }

static id<MTLBuffer> buf(const float *src, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:(n ? n : 1) * sizeof(float) options:MTLResourceStorageModeShared];
    if (src) memcpy(b.contents, src, n * sizeof(float)); else memset(b.contents, 0, (n ? n : 1) * sizeof(float));
    return b;
}

static float *filled(size_t n, float v) {
    float *p = malloc((n ? n : 1) * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = v;
    return p;
}

static id<MTLComputeCommandEncoder> begin(const char *name, id<MTLCommandBuffer> *cb) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!p) { fprintf(stderr, "FAIL: no pipeline for %s\n", name); exit(1); }
    *cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [*cb computeCommandEncoder];
    [e setComputePipelineState:p];
    return e;
}

static void finish(id<MTLComputeCommandEncoder> e, id<MTLCommandBuffer> cb) {
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static void check(const char *kernel, const float *xs, const float *got, const float *want, int n) {
    int64_t worst = 0; float worst_x = 0; int over = 0, ftz = 0, nan = 0;
    double signed_sum = 0; int signed_n = 0;
    for (int i = 0; i < n; i++) {
        float g = got[i], w = want[i];
        if (isnan(g) || isnan(w)) { if (!(isnan(g) && isnan(w))) { nan++; worst_x = xs[i]; } continue; }
        if (xs[i] >= -20.0f && xs[i] <= 20.0f && !isinf(g) && !isinf(w) &&
            !(fabsf(w) < 16 * FLT_MIN && g == 0.0f)) {
            signed_sum += (double)(ord(g) - ord(w));
            signed_n++;
        }
        if (g == w) continue;
        if (fabsf(w) < 16 * FLT_MIN && g == 0.0f) { ftz++; continue; }
        int64_t u = ord(g) - ord(w); if (u < 0) u = -u;
        if (isinf(g) || isinf(w)) u = INT32_MAX;
        if (u > MAX_ULP) { over++; if (over <= 3) printf("    %s: x = %.9g, device %.9g, host %.9g\n", kernel, xs[i], g, w); }
        if (u > worst) { worst = u; worst_x = xs[i]; }
    }
    double mean_signed = signed_n ? signed_sum / signed_n : 0;
    int ok = over == 0 && nan == 0 && fabs(mean_signed) <= MAX_MEAN_SIGNED_ULP;
    printf("  %-20s %7d inputs: max %lld ulp (x = %.9g), %d over %d ulp, %d NaN, %d flushed near 0, "
           "mean signed %+.3f ulp over [-20, 20] (bound %.1f)%s\n",
           kernel, n, (long long)worst, worst_x, over, MAX_ULP, nan, ftz, mean_signed,
           MAX_MEAN_SIGNED_ULP, ok ? "" : "  <-- FAIL");
    if (!ok) failures++;
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("metal act: SKIP (no Metal device)\n"); return 0; }
        NSError *err = nil;
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:k_metal_src]
                                options:nil error:&err];   // as metal.m compiles it
        if (!lib) { fprintf(stderr, "FAIL: library: %s\n", err.localizedDescription.UTF8String); return 1; }
        queue = [dev newCommandQueue];

        static const float edges[] = {
            0.0f, -0.0f, FLT_MIN, -FLT_MIN, 1e-30f, -1e-30f, 1e-7f, -1e-7f, 1.0f, -1.0f,
            20.0f, -20.0f, 79.9999924f, -79.9999924f, 80.0f, -80.0f, 80.0000076f, -80.0000076f,
            87.9f, -87.9f, 88.7f, -88.7f, 89.0f, -89.0f, 100.0f, -100.0f, INFINITY, -INFINITY };
        int ne = (int)(sizeof edges / sizeof *edges);
        int n = ((ne + GRID) + HV - 1) / HV * HV;            // a whole number of heads and groups
        float *xs = malloc((size_t)n * sizeof(float));
        memcpy(xs, edges, sizeof edges);
        for (int i = ne; i < n; i++) xs[i] = (float)(-90.0 + 180.0 * (i - ne) / (n - ne - 1));
        float *silu = malloc((size_t)n * sizeof(float)), *sig = malloc((size_t)n * sizeof(float));
        for (int i = 0; i < n; i++) { silu[i] = silu_f(xs[i]); sig[i] = sigmoid_f(xs[i]); }
        float *ones = filled((size_t)n + 2, 1.0f), *zeros = filled((size_t)n + 2, 0.0f);
        float *up = malloc((size_t)n * sizeof(float)), *gated = malloc((size_t)n * sizeof(float));
        for (int i = 0; i < n; i++) {
            up[i] = 0.3f + 1.7f * (float)((i * 2654435761u) % 1000003u) / 1000003.0f;
            gated[i] = silu_f(xs[i]) * up[i];
        }
        float *oai = malloc((size_t)n * sizeof(float));   // up values spread across the +-7 clamp
        float *oai_up = malloc((size_t)n * sizeof(float));
        for (int i = 0; i < n; i++) { oai_up[i] = 9.0f * (up[i] - 1.15f) / 0.85f; oai[i] = swiglu_oai_host(xs[i], oai_up[i]); }
        printf("metal act on %s: each activation kernel against act.h, bound %d ulp\n",
               dev.name.UTF8String, MAX_ULP);
        id<MTLCommandBuffer> cb; id<MTLComputeCommandEncoder> e;
        MTLSize grid1 = MTLSizeMake((NSUInteger)n, 1, 1), tg256 = MTLSizeMake(256, 1, 1);

        {   // k_silu_mul: g = silu(g) * u
            id<MTLBuffer> g = buf(xs, n), u = buf(up, n);
            e = begin("k_silu_mul", &cb);
            [e setBuffer:g offset:0 atIndex:0]; [e setBuffer:u offset:0 atIndex:1];
            [e setBytes:&n length:4 atIndex:2]; [e setBytes:&n length:4 atIndex:3]; [e setBytes:&n length:4 atIndex:4];
            [e dispatchThreads:grid1 threadsPerThreadgroup:tg256]; finish(e, cb);
            check("k_silu_mul", xs, g.contents, gated, n);
        }
        {   // k_head_sigmoid_mul: x *= sigmoid(g[i / hd]), x = 1, hd = 1
            id<MTLBuffer> x = buf(ones, n), g = buf(xs, n); int hd = 1;
            e = begin("k_head_sigmoid_mul", &cb);
            [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:g offset:0 atIndex:1];
            [e setBytes:&n length:4 atIndex:2]; [e setBytes:&n length:4 atIndex:3]; [e setBytes:&n length:4 atIndex:4];
            [e setBytes:&hd length:4 atIndex:5];
            [e dispatchThreads:grid1 threadsPerThreadgroup:tg256]; finish(e, cb);
            check("k_head_sigmoid_mul", xs, x.contents, sig, n);
        }
        {   // k_sigmoid_mul: x *= sigmoid(g), x = 1
            id<MTLBuffer> x = buf(ones, n), g = buf(xs, n);
            e = begin("k_sigmoid_mul", &cb);
            [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:g offset:0 atIndex:1];
            [e setBytes:&n length:4 atIndex:2]; [e setBytes:&n length:4 atIndex:3]; [e setBytes:&n length:4 atIndex:4];
            [e dispatchThreads:grid1 threadsPerThreadgroup:tg256]; finish(e, cb);
            check("k_sigmoid_mul", xs, x.contents, sig, n);
        }
        {   // k_moe_actmul, act 0 (SiLU): g = silu(g) * u
            id<MTLBuffer> g = buf(xs, n), u = buf(up, n); int args[4] = { n, n, n, 0 };
            e = begin("k_moe_actmul", &cb);
            [e setBuffer:g offset:0 atIndex:0]; [e setBuffer:u offset:0 atIndex:1]; [e setBytes:args length:16 atIndex:2];
            [e dispatchThreads:grid1 threadsPerThreadgroup:tg256]; finish(e, cb);
            check("k_moe_actmul", xs, g.contents, gated, n);
        }
        {   // k_moe_actmul, act 2 (gpt-oss swiglu_oai)
            id<MTLBuffer> g = buf(xs, n), u = buf(oai_up, n); int args[4] = { n, n, n, 2 };
            e = begin("k_moe_actmul", &cb);
            [e setBuffer:g offset:0 atIndex:0]; [e setBuffer:u offset:0 atIndex:1]; [e setBytes:args length:16 atIndex:2];
            [e dispatchThreads:grid1 threadsPerThreadgroup:tg256]; finish(e, cb);
            check("k_moe_actmul oai", xs, g.contents, oai, n);
        }
        for (int act = 0; act <= 2; act += 2) {   // k_moe_gua_f32, act 0 (SiLU) and 2 (swiglu_oai): row r's gate weights are (x_r, 0, ..., 0), its up weights (u_r, 0, ..., 0)
            // and the input is (1, 0, ..., 0), so the gate sum is x_r and the up sum u_r, exactly
            enum { NIN = 32 };
            size_t wn = (size_t)n * NIN * 2;
            float *w = calloc(wn, sizeof(float)), x[NIN] = { 1.0f };
            for (int r = 0; r < n; r++) { w[(size_t)r * NIN] = xs[r]; w[(size_t)n * NIN + (size_t)r * NIN] = act ? oai_up[r] : up[r]; }
            moe_gua_args a = { NIN, n, 0, (uint64_t)n * NIN * sizeof(float), 0, 0, NIN, 0, act, 0, n };
            int sel = 0;
            id<MTLBuffer> wb = buf(w, wn), xb = buf(x, NIN), y = buf(NULL, n);
            e = begin("k_moe_gua_f32", &cb);
            [e setBuffer:wb offset:0 atIndex:0]; [e setBuffer:xb offset:0 atIndex:1]; [e setBuffer:y offset:0 atIndex:2];
            [e setBytes:&a length:sizeof a atIndex:3]; [e setBytes:&sel length:4 atIndex:4];
            [e setBuffer:wb offset:0 atIndex:5]; [e setBuffer:wb offset:0 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(n + 7) / 8, 1, 1) threadsPerThreadgroup:tg256];
            finish(e, cb);
            check(act ? "k_moe_gua_f32 oai" : "k_moe_gua_f32", xs, y.contents, act ? oai : gated, n);
            free(w);
        }
        {   // k_dn_conv: one column, one tap of weight 1 and no window: out = silu(in)
            dn_args a = { 1, n, 0, 1, n, 0, 0, 0, 0, 0, 0, 0.0f, 0.0f };
            id<MTLBuffer> in = buf(xs, n), ring = buf(zeros, 1), w = buf(ones, n), out = buf(NULL, n);
            e = begin("k_dn_conv", &cb);
            [e setBuffer:in offset:0 atIndex:0]; [e setBuffer:ring offset:0 atIndex:1]; [e setBuffer:w offset:0 atIndex:2];
            [e setBuffer:out offset:0 atIndex:3]; [e setBytes:&a length:sizeof a atIndex:4];
            [e dispatchThreads:grid1 threadsPerThreadgroup:tg256]; finish(e, cb);
            check("k_dn_conv", xs, out.contents, silu, n);
        }
        {   // k_dn_recur: one head per input, value width 1, zero state, q = k = v = 1, no decay:
            // the output is delta = v * beta = sigmoid(braw)
            dn_args a = { 1, 2 + n, 0, 1, 0, 1, 1, n, 1, 1, n, 0.0f, 0.0f };
            id<MTLBuffer> cv = buf(ones, (size_t)n + 2), br = buf(xs, n), ar = buf(zeros, n), dt = buf(zeros, n),
                          A = buf(zeros, n), st = buf(zeros, n), y = buf(NULL, n);
            e = begin("k_dn_recur", &cb);
            [e setBuffer:cv offset:0 atIndex:0]; [e setBuffer:br offset:0 atIndex:1]; [e setBuffer:ar offset:0 atIndex:2];
            [e setBuffer:dt offset:0 atIndex:3]; [e setBuffer:A offset:0 atIndex:4]; [e setBuffer:st offset:0 atIndex:5];
            [e setBuffer:y offset:0 atIndex:6]; [e setBytes:&a length:sizeof a atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)n, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            finish(e, cb);
            check("k_dn_recur (beta)", xs, y.contents, sig, n);
        }
        {   // k_dn_gnorm: y = 1 everywhere (its RMS scale is then exactly 1), w = 1: y = silu(z)
            dn_args a = { 1, 0, 0, 0, 0, 0, 0, 0, HV, 0, n, 0.0f, 0.0f };
            id<MTLBuffer> y = buf(ones, n), z = buf(xs, n), w = buf(ones, HV);
            e = begin("k_dn_gnorm", &cb);
            [e setBuffer:y offset:0 atIndex:0]; [e setBuffer:z offset:0 atIndex:1]; [e setBuffer:w offset:0 atIndex:2];
            [e setBytes:&a length:sizeof a atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(n / HV), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            finish(e, cb);
            check("k_dn_gnorm", xs, y.contents, silu, n);
        }
        {   // k_m2_conv: one column, one tap of weight 1, zero bias, no window: out = silu(in)
            m2_args a = { 1, n, 0, 1, n, 0, 0, 0, 0, 0, 0.0f };
            id<MTLBuffer> proj = buf(xs, n), ring = buf(zeros, 1), w = buf(ones, n), b = buf(zeros, n), out = buf(NULL, n);
            e = begin("k_m2_conv", &cb);
            [e setBuffer:proj offset:0 atIndex:0]; [e setBuffer:ring offset:0 atIndex:1]; [e setBuffer:w offset:0 atIndex:2];
            [e setBuffer:b offset:0 atIndex:3]; [e setBuffer:out offset:0 atIndex:4]; [e setBytes:&a length:sizeof a atIndex:5];
            [e dispatchThreads:grid1 threadsPerThreadgroup:tg256]; finish(e, cb);
            check("k_m2_conv", xs, out.contents, silu, n);
        }
        {   // k_m2_gnorm: y = 1, w = 1, z = the inputs; the kernel scales each group of PER_G by its
            // own RMS (with a model-sized epsilon, so a group of underflowed squares keeps a finite
            // scale), and the host replays that scale on act.h's values. Finite inputs only: an
            // infinite one makes its whole group's scale 0 on both sides, which tests nothing.
            int nf = 0;
            float *zf = malloc((size_t)n * sizeof(float));
            for (int i = 0; i < n; i++) if (isfinite(xs[i])) zf[nf++] = xs[i];
            nf = nf / PER_G * PER_G;
            float *want = malloc((size_t)nf * sizeof(float));
            for (int gi = 0; gi < nf / PER_G; gi++) {
                double tot = 0;
                for (int i = 0; i < PER_G; i++) { float v = silu_f(zf[gi * PER_G + i]); want[gi * PER_G + i] = v; tot += (double)v * v; }
                float r = 1.0f / sqrtf((float)tot / PER_G + 1e-5f);
                for (int i = 0; i < PER_G; i++) want[gi * PER_G + i] = want[gi * PER_G + i] * r;
            }
            m2_args a = { 1, 0, 0, 0, nf, nf, nf / PER_G, 0, 0, 0, 1e-5f };
            id<MTLBuffer> y = buf(ones, nf), proj = buf(zf, nf), w = buf(ones, nf);
            e = begin("k_m2_gnorm", &cb);
            [e setBuffer:y offset:0 atIndex:0]; [e setBuffer:proj offset:0 atIndex:1]; [e setBuffer:w offset:0 atIndex:2];
            [e setBytes:&a length:sizeof a atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(nf / PER_G), 1, 1) threadsPerThreadgroup:tg256];
            finish(e, cb);
            check("k_m2_gnorm", zf, y.contents, want, nf);
            free(zf); free(want);
        }
        free(xs); free(silu); free(sig); free(ones); free(zeros); free(up); free(gated); free(oai); free(oai_up);
        if (failures) { printf("FAIL: %d activation kernel(s) outside %d ulp of the CPU's function, a mean signed error over %.1f ulp, or NaN\n", failures, MAX_ULP, MAX_MEAN_SIGNED_ULP); return 1; }
        printf("metal act ok (10 kernels, swiglu_oai through two of them)\n");
        return 0;
    }
}
