// Check NemoChonk's software binary64 against host IEEE arithmetic compiled
// without fast math or contraction. Check every bit except NaN payloads.
// Integer conversion has explicit saturation rules for out-of-range values.
// Exercise signed zeros, subnormals, infinities, exact and near ties,
// cancellation, kernel inputs and random finite bit patterns.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_library.h"

static int failures;
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t r64(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return rng;
}
static double bd(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static uint64_t db(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static float bf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t fb(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static bool d_isnan(uint64_t u) { return (u & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull; }
static uint64_t random_finite(void) {
    for (;;) {
        uint64_t u = r64();
        if (((u >> 52) & 0x7FF) != 0x7FF) return u;
    }
}
static double ulp_of(double a) { return nextafter(fabs(a), INFINITY) - fabs(a); }

typedef struct { uint64_t *a, *b; size_t n, cap; } cases;
static void push(cases *c, uint64_t a, uint64_t b) {
    if (c->n == c->cap) {
        c->cap = c->cap ? c->cap * 2 : 4096;
        c->a = realloc(c->a, sizeof(uint64_t) * c->cap);
        c->b = realloc(c->b, sizeof(uint64_t) * c->cap);
        if (!c->a || !c->b) { fprintf(stderr, "cannot allocate arithmetic cases\n"); exit(1); }
    }
    c->a[c->n] = a; c->b[c->n] = b; c->n++;
}

enum { OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_FROM_F32, OP_TO_F32, OP_FROM_I32, OP_TO_I32, OP_CMP, OP_FDIV, OP_FSQRT, OP_FADD,
       OP_FMUL, OP_GDIV, OP_GSQRT, OP_GADD, OP_GMUL, OP_GSUB, OP_FCMP, OP_SIGN, OP_FFMA, OP_GFMA };
static const char *OPNAME[] = { "add", "sub", "mul", "div", "from_f32", "to_f32", "from_i32", "to_i32", "cmp", "fdiv",
                                "fsqrt", "fadd", "fmul", "nc_fdiv", "nc_fsqrt", "nc_fadd", "nc_fmul", "nc_fsub", "fcmp", "sign", "fma",
                                "nc_ffma" };

// the host's answer, in the kernel's encoding
static uint64_t host(int op, uint64_t ua, uint64_t ub) {
    double a = bd(ua), b = bd(ub);
    switch (op) {
    case OP_ADD: return db(a + b);
    case OP_SUB: return db(a - b);
    case OP_MUL: return db(a * b);
    case OP_DIV: return db(a / b);
    case OP_FROM_F32: return db((double)bf((uint32_t)ua));
    case OP_TO_F32: return fb((float)a);
    case OP_FROM_I32: { int32_t i; uint32_t w = (uint32_t)ua; memcpy(&i, &w, 4); return db((double)i); }
    case OP_TO_I32: {
        // C's cast in range; the library's stated saturation (0 for a NaN) outside it
        int32_t v;
        if (a != a) v = 0;
        else if (a >= 2147483648.0) v = INT32_MAX;
        else if (a <= -2147483649.0) v = INT32_MIN;
        else if (a > -2147483649.0 && a < -2147483648.0) v = INT32_MIN;   // truncates to INT32_MIN
        else v = (int32_t)a;
        uint32_t w; memcpy(&w, &v, 4); return w;
    }
    case OP_FDIV: case OP_GDIV: return fb(bf((uint32_t)ua) / bf((uint32_t)ub));
    case OP_FSQRT: case OP_GSQRT: return fb(sqrtf(bf((uint32_t)ua)));
    case OP_FADD: case OP_GADD: return fb(bf((uint32_t)ua) + bf((uint32_t)ub));
    case OP_FMUL: case OP_GMUL: return fb(bf((uint32_t)ua) * bf((uint32_t)ub));
    case OP_GSUB: return fb(bf((uint32_t)ua) - bf((uint32_t)ub));
    case OP_FFMA: case OP_GFMA: return fb(fmaf(bf((uint32_t)ua), bf((uint32_t)ub), bf((uint32_t)(ua >> 32))));
    case OP_SIGN:
        return (uint32_t)(ua ^ 0x80000000u) | ((ua & 0x7fffffffu) << 32);
    case OP_FCMP: {
        float fa = bf((uint32_t)ua), fz = bf((uint32_t)ub);
        uint64_t g = (uint64_t)(fa > fz) | ((uint64_t)(fa < fz) << 1);
        return g | (g << 8);
    }
    case OP_CMP:
        return (uint64_t)(a < b) | ((uint64_t)(a > b) << 1) | ((uint64_t)(a <= b) << 2) | ((uint64_t)(a >= b) << 3) |
               ((uint64_t)(a == b) << 4) | ((uint64_t)(a != b) << 5);
    }
    return 0;
}

static bool same(int op, uint64_t got, uint64_t want) {
    if (op == OP_ADD || op == OP_SUB || op == OP_MUL || op == OP_DIV || op == OP_FROM_F32 || op == OP_FROM_I32)
        return got == want || (d_isnan(got) && d_isnan(want));
    if (op == OP_TO_F32 || (op >= OP_FDIV && op <= OP_GSUB) || op == OP_FFMA || op == OP_GFMA) {
        uint32_t g = (uint32_t)got, w = (uint32_t)want;
        return g == w || ((g & 0x7FFFFFFFu) > 0x7F800000u && (w & 0x7FFFFFFFu) > 0x7F800000u);
    }
    return got == want;
}

static bool subnormal(uint32_t u) {
    u &= 0x7fffffffu;
    return u > 0 && u < 0x00800000u;
}

// Classify the native control separately. No deviation in a guarded
// operation is allowed, including the comparison in the upper byte.
static bool native_flush(int op, uint32_t a, uint32_t b, uint64_t got, uint64_t want) {
    if (op == OP_FFMA)   // a, b and c (a's high half, passed in through b's upper bits by run) or the result subnormal
        return subnormal(a) || subnormal(b) || subnormal((uint32_t)(got >> 32)) || subnormal((uint32_t)want) ||
               (((uint32_t)want & 0x7F800000u) <= 0x00800000u);
    if (op == OP_FCMP)
        return (got >> 8) == (want >> 8) && (subnormal(a) || subnormal(b));
    if (op < OP_FDIV || op > OP_FMUL) return false;
    return subnormal(a) || (op != OP_FSQRT && subnormal(b)) ||
           (subnormal((uint32_t)want) && ((uint32_t)got & 0x7fffffffu) == 0);
}

static void run(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> ps, int op, const char *set,
                const cases *c) {
    if (c->n == 0 || c->n > UINT32_MAX) { failures++; return; }
    @autoreleasepool {
        id<MTLBuffer> ba = [dev newBufferWithBytes:c->a length:8 * c->n options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithBytes:c->b length:8 * c->n options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:8 * c->n options:MTLResourceStorageModeShared];
        uint32_t uop = (uint32_t)op, un = (uint32_t)c->n;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (!ba || !bb || !by || !cb || !e) {
            fprintf(stderr, "FAIL: cannot allocate Metal resources for %s/%s\n", OPNAME[op], set);
            exit(1);
        }
        [e setComputePipelineState:ps];
        [e setBuffer:ba offset:0 atIndex:0];
        [e setBuffer:bb offset:0 atIndex:1];
        [e setBuffer:by offset:0 atIndex:2];
        [e setBytes:&uop length:4 atIndex:3];
        [e setBytes:&un length:4 atIndex:4];
        [e dispatchThreads:MTLSizeMake(c->n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "FAIL: %s/%s: the command buffer failed\n", OPNAME[op], set);
            failures++;
        } else {
            const uint64_t *y = by.contents;
            size_t bad = 0, flushed = 0;
            for (size_t i = 0; i < c->n; i++) {
                uint64_t want = host(op, c->a[i], c->b[i]);
                if (!same(op, y[i], want)) {
                    uint64_t gotc = op == OP_FFMA ? (y[i] & 0xFFFFFFFFull) | (c->a[i] & 0xFFFFFFFF00000000ull) : y[i];
                    if (native_flush(op, (uint32_t)c->a[i], (uint32_t)c->b[i], gotc, want)) {
                        flushed++;
                        continue;
                    }
                    if (bad < 5)
                        fprintf(stderr, "FAIL: %s/%s case %zu: a %016llx b %016llx -> got %016llx want %016llx\n",
                                OPNAME[op], set, i, (unsigned long long)c->a[i], (unsigned long long)c->b[i],
                                (unsigned long long)y[i], (unsigned long long)want);
                    bad++;
                }
            }
            if (flushed) printf("native control %s: %zu subnormal differences\n", OPNAME[op], flushed);
            if (bad) failures++;
            printf("%-9s %-14s %8zu cases, %zu unexpected differences\n", OPNAME[op], set, c->n, bad);
        }
        [ba release]; [bb release]; [by release];
    }
}

static void edge_values(cases *v) {
    static const uint64_t raw[] = {
        0x0000000000000000ull, 0x0000000000000001ull, 0x0000000000000002ull, 0x0000000000000003ull,
        0x000FFFFFFFFFFFFFull, 0x0008000000000000ull, 0x0010000000000000ull, 0x0010000000000001ull,
        0x001FFFFFFFFFFFFFull, 0x3CA0000000000000ull, 0x3CB0000000000000ull, 0x3FE0000000000000ull,
        0x3FEFFFFFFFFFFFFFull, 0x3FF0000000000000ull, 0x3FF0000000000001ull, 0x3FF8000000000000ull,
        0x3FFFFFFFFFFFFFFFull, 0x4000000000000000ull, 0x4008000000000000ull, 0x4340000000000000ull,
        0x4340000000000001ull, 0x4330000000000001ull, 0x7FE0000000000000ull, 0x7FEFFFFFFFFFFFFFull,
        0x7FF0000000000000ull, 0x7FF8000000000000ull, 0x7FF4000000000001ull,
    };
    for (size_t i = 0; i < sizeof raw / sizeof *raw; i++) { push(v, raw[i], 0); push(v, raw[i] | (1ull << 63), 0); }
    static const double k[] = {
        6.93147180369123816490e-01, 1.90821492927058770002e-10, 1.44269504088896338700e+00, 1.0 / 6227020800.0,
        1.0 / 6.0, 1.0 / 3.0, 2.0 / 15.0, 1.4142135623730951, 6.93147180559945309417e-01, 709.0, 745.0, 89.0,
        104.0, 20.0, 1e-4, 1e300, 1e-300, 3.141592653589793, 0.0625, 16.0, 127.0, 1e308, 2.2250738585072014e-308,
        4.9406564584124654e-324 * 7, 1000.0, 1023.0, 1074.0,
    };
    for (size_t i = 0; i < sizeof k / sizeof *k; i++) { push(v, db(k[i]), 0); push(v, db(-k[i]), 0); }
}

static void binary_sets(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> ps, int op) {
    cases v = {0}, c = {0};
    edge_values(&v);
    for (size_t i = 0; i < v.n; i++)
        for (size_t j = 0; j < v.n; j++) push(&c, v.a[i], v.a[j]);
    run(dev, q, ps, op, "edge pairs", &c);
    c.n = 0;
    if (op == OP_ADD || op == OP_SUB) {
        // exact ties: b a half-integer number of a's ulps (both exactly representable), and near ties a b-ulp off
        for (int i = 0; i < 200000; i++) {
            double a = bd(random_finite());
            if (fabs(a) > 1e300 || fabs(a) < 1e-290 || a != a) continue;
            double u = ulp_of(a);
            double k = (double)(r64() % 9) + 0.5;
            double b = u * k;
            if (op == OP_SUB) b = -b;
            if (r64() & 1) b = -b;
            push(&c, db(a), db(b));
            push(&c, db(a), db(nextafter(b, INFINITY)));
            push(&c, db(a), db(nextafter(b, -INFINITY)));
        }
        run(dev, q, ps, op, "ties", &c);
        c.n = 0;
        // cancellation: a and its neighbours a few ulps away, and a scaled by 1 +- 2^-k
        for (int i = 0; i < 200000; i++) {
            double a = bd(random_finite());
            if (a != a || isinf(a)) continue;
            double b = a;
            int steps = (int)(r64() % 7);
            for (int s = 0; s < steps; s++) b = nextafter(b, (r64() & 1) ? INFINITY : -INFINITY);
            if (op == OP_ADD) b = -b;
            push(&c, db(a), db(b));
            double b2 = a * (1.0 + ldexp(1.0, -(int)(r64() % 60) - 1));
            push(&c, db(a), db(op == OP_ADD ? -b2 : b2));
        }
        run(dev, q, ps, op, "cancellation", &c);
        c.n = 0;
    }
    if (op == OP_MUL) {
        // exact ties: two 27-bit odd significands whose product is 54 bits and odd (halfway at 53), and near ties
        for (int i = 0; i < 300000; i++) {
            uint64_t p = (1ull << 26) | (r64() & ((1ull << 26) - 1)) | 1ull;
            uint64_t s = (1ull << 26) | (r64() & ((1ull << 26) - 1)) | 1ull;
            int ea = (int)(r64() % 1200) - 600, eb = (int)(r64() % 1200) - 600;
            double a = ldexp((double)p, ea), b = ldexp((double)s, eb);
            if (r64() & 1) a = -a;
            push(&c, db(a), db(b));
            push(&c, db(a), db(nextafter(b, INFINITY)));
            push(&c, db(nextafter(a, -INFINITY)), db(b));
        }
        run(dev, q, ps, op, "ties", &c);
        c.n = 0;
    }
    if (op == OP_DIV) {
        // subnormal ties: an odd multiple of 2^-1074 halved, and near it
        for (int i = 0; i < 100000; i++) {
            uint64_t k = (r64() % (1ull << 53)) | 1ull;
            double a = bd(k);
            push(&c, db(a), db(2.0));
            push(&c, db(a), db(4.0));
            push(&c, db(nextafter(a, INFINITY)), db(2.0));
            push(&c, db(a), db(nextafter(2.0, 0.0)));
        }
        run(dev, q, ps, op, "subnormal ties", &c);
        c.n = 0;
    }
    // results in and around the subnormal range
    for (int i = 0; i < 300000; i++) {
        double a = ldexp((double)(r64() % (1ull << 53)) + 1.0, -(int)(r64() % 600) - 560);
        double b = ldexp((double)(r64() % (1ull << 53)) + 1.0, (op == OP_DIV ? 1 : -1) * ((int)(r64() % 600) - 20) - 53);
        if (r64() & 1) b = -b;
        push(&c, db(a), db(b));
    }
    run(dev, q, ps, op, "subnormal", &c);
    c.n = 0;
    // the kernels' domains: exp's reduced argument against its coefficients, k * ln2 splits, the clamped inputs of
    // exp and softplus, tanh's (e - 1) / (e + 1)
    for (int i = 0; i < 400000; i++) {
        double r = ((double)(r64() >> 11) / 4503599627370496.0 - 1.0) * 0.36;
        double coef = 1.0 / (double)(1 + r64() % 13);
        double x = ((double)(r64() >> 11) / 9007199254740992.0) * 1454.0 - 745.0;
        double k = (double)((int)(x * 1.44269504088896338700));
        double e = exp(((double)(r64() >> 11) / 9007199254740992.0) * 80.0 - 40.0);
        switch (i % 4) {
        case 0: push(&c, db(r), db(coef)); break;
        case 1: push(&c, db(x), db(k * 6.93147180369123816490e-01)); break;
        case 2: push(&c, db(e - 1.0), db(e + 1.0)); break;
        default: push(&c, db(x), db(1.44269504088896338700)); break;
        }
    }
    run(dev, q, ps, op, "kernel domain", &c);
    c.n = 0;
    for (int i = 0; i < 1000000; i++) push(&c, random_finite(), random_finite());
    run(dev, q, ps, op, "random", &c);
    free(c.a); free(c.b); free(v.a); free(v.b);
}

static void conversion_sets(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> ps) {
    cases c = {0};
    static const uint32_t fspec[] = { 0x00000000u, 0x00000001u, 0x007FFFFFu, 0x00800000u, 0x3F800000u, 0x3F800001u,
                                      0x7F7FFFFFu, 0x7F800000u, 0x7FC00000u, 0x7FA00001u, 0x00400000u };
    for (size_t i = 0; i < sizeof fspec / sizeof *fspec; i++) {
        push(&c, fspec[i], 0);
        push(&c, fspec[i] | 0x80000000u, 0);
    }
    for (int i = 0; i < 1000000; i++) {
        uint32_t u = (uint32_t)r64();
        if (((u >> 23) & 0xFF) == 0xFF) continue;
        push(&c, u, 0);
    }
    run(dev, q, ps, OP_FROM_F32, "classes+random", &c);
    c.n = 0;
    // A tie that carries into each normal exponent, and its two neighbours.
    // Include the boundary from the largest subnormal to the smallest normal.
    for (uint32_t exp = 1; exp < 255; exp++) {
        const uint32_t u = exp << 23;
        const double mid = ((double)bf(u - 1) + (double)bf(u)) * 0.5;
        for (int sign = -1; sign <= 1; sign += 2) {
            push(&c, db(sign * nextafter(mid, 0.0)), 0);
            push(&c, db(sign * mid), 0);
            push(&c, db(sign * nextafter(mid, INFINITY)), 0);
        }
    }
    run(dev, q, ps, OP_TO_F32, "exponent carry", &c);
    c.n = 0;
    // to float: ties halfway between neighbouring floats, near ties, overflow and underflow boundaries, random
    for (int i = 0; i < 400000; i++) {
        uint32_t u = (uint32_t)r64() & 0x7FFFFFFFu;
        if (u >= 0x7F7FFFFFu) continue;
        float f = bf(u), g = nextafterf(f, INFINITY);
        if (isinf(g)) continue;
        double mid = ((double)f + (double)g) * 0.5;   // exact: one bit past float precision
        if (r64() & 1) mid = -mid;
        push(&c, db(mid), 0);
        push(&c, db(nextafter(mid, INFINITY)), 0);
        push(&c, db(nextafter(mid, -INFINITY)), 0);
    }
    static const double dspec[] = {
        3.4028234663852886e38, 3.4028235677973366e38, 3.4028235677973362e38, 3.4028235677973370e38, 1e39,
        1.401298464324817e-45, 7.006492321624085e-46, 7.006492321624087e-46, 7.006492321624084e-46,
        2.1019476964872256e-45, 1.1754943508222875e-38, 1.1754942106924411e-38, 1e-50, 1e-320, 0.0, 1.0,
    };
    for (size_t i = 0; i < sizeof dspec / sizeof *dspec; i++) { push(&c, db(dspec[i]), 0); push(&c, db(-dspec[i]), 0); }
    for (int i = 0; i < 400000; i++) push(&c, random_finite(), 0);
    run(dev, q, ps, OP_TO_F32, "ties+bounds+rnd", &c);
    c.n = 0;
    static const int32_t ispec[] = { 0, 1, -1, 2, -2, INT32_MAX, INT32_MIN, INT32_MAX - 1, INT32_MIN + 1, 1 << 30 };
    for (size_t i = 0; i < sizeof ispec / sizeof *ispec; i++) { uint32_t w; memcpy(&w, &ispec[i], 4); push(&c, w, 0); }
    for (int i = 0; i < 200000; i++) push(&c, (uint32_t)r64(), 0);
    run(dev, q, ps, OP_FROM_I32, "extremes+random", &c);
    c.n = 0;
    static const double tspec[] = { 0.0, 0.5, 0.9999999999999999, 1.0, 1.5, 2.5, 2147483647.0, 2147483647.5,
                                    2147483648.0, -2147483648.0, -2147483648.5, -2147483649.0, 1e10, 4.9e-324 };
    for (size_t i = 0; i < sizeof tspec / sizeof *tspec; i++) { push(&c, db(tspec[i]), 0); push(&c, db(-tspec[i]), 0); }
    push(&c, 0x7FF0000000000000ull, 0); push(&c, 0xFFF0000000000000ull, 0); push(&c, 0x7FF8000000000000ull, 0);
    for (int i = 0; i < 300000; i++) {
        double x = ((double)(r64() >> 11) / 4503599627370496.0 - 1.0) * 2200.0;   // exp's k range and beyond
        double h = (double)((int64_t)r64() % 2147483647) + ((r64() & 1) ? 0.5 : 0.0);
        push(&c, db(x), 0);
        push(&c, db(h), 0);
    }
    run(dev, q, ps, OP_TO_I32, "trunc", &c);
    c.n = 0;
    cases v = {0};
    edge_values(&v);
    for (size_t i = 0; i < v.n; i++)
        for (size_t j = 0; j < v.n; j++) push(&c, v.a[i], v.a[j]);
    for (int i = 0; i < 300000; i++) {
        uint64_t a = random_finite();
        push(&c, a, (r64() & 3) == 0 ? a : random_finite());
    }
    run(dev, q, ps, OP_CMP, "edge+random", &c);
    // Every positive float subnormal exercises the integer square root.
    // Split the sweep to reuse the existing buffer space.
    for (uint32_t start = 0; start < 0x800000u; start += 0x100000u) {
        c.n = 0;
        for (uint32_t u = start; u < start + 0x100000u; u++)
            push(&c, u, 0);
        run(dev, q, ps, OP_GSQRT, "tiny inputs", &c);
    }
    // Include all sign pairs and every exponent class in the guarded and native controls.
    for (int op = OP_FDIV; op <= OP_SIGN; op++) {
        c.n = 0;
        for (size_t i = 0; i < sizeof fspec / sizeof *fspec; i++)
            for (size_t j = 0; j < sizeof fspec / sizeof *fspec; j++)
                for (uint32_t signs = 0; signs < 4; signs++)
                    push(&c, fspec[i] | ((signs & 1u) << 31), fspec[j] | ((signs >> 1) << 31));
        for (int i = 0; i < 1000000; i++) push(&c, (uint32_t)r64(), (uint32_t)r64());
        run(dev, q, ps, op, "specials+random", &c);
        if (op == OP_SIGN) continue;
        // the normal domain: both operands normal and the exact result normal (at least 2^-125 in magnitude), where
        // the device's native operation must be IEEE round-to-nearest
        c.n = 0;
        while (c.n < 1000000) {
            uint32_t ua = (uint32_t)r64(), ub = (uint32_t)r64();
            float fa = bf(ua), fb_ = bf(ub);
            if (!isnormal(fa) || (op != OP_FSQRT && op != OP_GSQRT && !isnormal(fb_))) continue;
            float want = bf((uint32_t)host(op, ua, ub));
            if (op != OP_FCMP && (!isnormal(want) || fabsf(want) < 0x1p-125f)) continue;
            push(&c, ua, ub);
        }
        run(dev, q, ps, op, "normal domain", &c);
    }
    free(c.a); free(c.b); free(v.a); free(v.b);
}

// fmaf's sets, each case a, b, c with c riding in a's high half: every exponent class and sign, random bit patterns,
// the normal domain (where the native fma must already be correctly rounded), cancellation to tiny and zero results,
// constructed ties of the single rounding, subnormal results, and subnormal operands. The guarded nc_ffma must match
// the host's fmaf on every case; the native fma only outside the subnormal cases
static uint32_t f_sig(int bits, int e) {   // a float with a 'bits'-bit significand at exponent e
    uint32_t m = (uint32_t)(r64() & ((1u << bits) - 1u)) | (1u << (bits - 1));
    return fb(ldexpf((float)m, e - (bits - 1)));
}
static void fma_sets(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> ps) {
    static const uint32_t fspec[] = { 0x00000000u, 0x00000001u, 0x007FFFFFu, 0x00800000u, 0x00800001u, 0x3F800000u,
                                      0x3F800001u, 0x3F7FFFFFu, 0x40000000u, 0x34000000u, 0x33800000u, 0x7F7FFFFFu,
                                      0x7F800000u, 0x7FC00000u, 0x0C800000u, 0x73000000u };
    const size_t nsp = sizeof fspec / sizeof *fspec;
    cases c = { 0 };
    for (int op = OP_FFMA; op <= OP_GFMA; op++) {
        c.n = 0;
        for (size_t i = 0; i < nsp; i++)
            for (size_t j = 0; j < nsp; j++)
                for (size_t k = 0; k < nsp; k++)
                    for (uint32_t sg = 0; sg < 8; sg++)
                        push(&c, (uint64_t)(fspec[i] | ((sg & 1u) << 31)) |
                                     ((uint64_t)(fspec[k] | (((sg >> 2) & 1u) << 31)) << 32),
                             fspec[j] | (((sg >> 1) & 1u) << 31));
        for (int i = 0; i < 1000000; i++) push(&c, r64(), (uint32_t)r64());
        run(dev, q, ps, op, "specials+random", &c);
        c.n = 0;   // the normal domain: all three operands normal, the exact result normal and at least 2^-125
        while (c.n < 1000000) {
            uint64_t a = r64();
            uint32_t b = (uint32_t)r64();
            float fa = bf((uint32_t)a), fb_ = bf(b), fc = bf((uint32_t)(a >> 32));
            if (!isnormal(fa) || !isnormal(fb_) || !isnormal(fc)) continue;
            float want = fmaf(fa, fb_, fc);
            if (!isnormal(want) || fabsf(want) < 0x1p-125f) continue;
            push(&c, a, b);
        }
        run(dev, q, ps, op, "normal domain", &c);
        c.n = 0;   // cancellation: c = -fl(a b) and its neighbours, the exact result a tiny remainder or zero
        for (int i = 0; i < 500000; i++) {
            float fa = bf(f_sig(24, (int)(r64() % 60) - 30)), fb_ = bf(f_sig(24, (int)(r64() % 60) - 30));
            float pr = fa * fb_;
            uint32_t pc = fb(-pr) + (uint32_t)((int)(r64() % 5) - 2);
            push(&c, fb(fa) | ((uint64_t)pc << 32), fb(fb_));
        }
        run(dev, q, ps, op, "cancellation", &c);
        c.n = 0;   // ties: short significands (an exact 24-bit product) and c a few bits at or below its last place
        for (int i = 0; i < 500000; i++) {
            int ea = (int)(r64() % 40) - 20, eb = (int)(r64() % 40) - 20;
            float fa = bf(f_sig(12, ea)), fb_ = bf(f_sig(12, eb));
            int ep = ilogbf(fa * fb_);
            float fc = ldexpf((float)(1 + (int)(r64() % 7)), ep - 24 - (int)(r64() % 3));
            if (r64() & 1) fc = -fc;
            push(&c, fb(fa) | ((uint64_t)fb(fc) << 32), fb(fb_));
        }
        run(dev, q, ps, op, "ties", &c);
        c.n = 0;   // subnormal results, and subnormal operands against large ones
        for (int i = 0; i < 500000; i++) {
            float fa = bf(f_sig(24, -60 - (int)(r64() % 20))), fb_ = bf(f_sig(24, -60 - (int)(r64() % 20)));
            float fc = (r64() & 1) ? 0.0f : bf((uint32_t)(r64() & 0x00FFFFFFu));
            push(&c, fb(fa) | ((uint64_t)fb(fc) << 32), fb(fb_));
            uint32_t sa = (uint32_t)(r64() & 0x007FFFFFu) | 1u;
            float big = bf(f_sig(24, 20 + (int)(r64() % 100)));
            float fc2 = bf(f_sig(24, (int)(r64() % 40) - 130));
            push(&c, sa | ((uint64_t)fb(fc2) << 32), fb(big));
        }
        run(dev, q, ps, op, "subnormal", &c);
        // double-rounding traps: a subnormal (641 or 6700417 2^-149) times b = the other factor 2^e makes the exact
        // product (2^32 + 1) 2^k, one bit then another 32 places below; beside c = +-2^m with the product's leading bit
        // a binary32 half-ulp of c (above c, or below it where the ulp halves), the exact sum is a midpoint plus or minus
        // that last bit: binary64 rounding to nearest would drop it onto the midpoint and the tie would go to even
        c.n = 0;
        for (int sw = 0; sw < 2; sw++)
            for (int m = -100; m <= 100; m++)
                for (int below = 0; below < 2; below++)
                    for (uint32_t sg = 0; sg < 8; sg++) {
                        const uint32_t A = sw ? 6700417u : 641u, B = sw ? 641u : 6700417u;
                        const int eb = m + (below ? 92 : 93);   // (2^32 + 1) 2^(eb - 149) leads at 2^(m - 24 - below)
                        if (eb + 24 > 127 || eb < -126) continue;
                        float fb_ = ldexpf((float)B, eb), fc = ldexpf(1.0f, m);
                        if (!isnormal(fb_) || !isnormal(fc)) continue;
                        uint32_t ua = A | ((sg & 1u) << 31), ub = fb(fb_) | (((sg >> 1) & 1u) << 31);
                        uint32_t uc = fb(fc) | (((sg >> 2) & 1u) << 31);
                        push(&c, ua | ((uint64_t)uc << 32), ub);
                    }
        run(dev, q, ps, op, "double rounding", &c);
    }
    free(c.a); free(c.b);
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("metal softf64: skipped (no Metal device)\n");
            return 0;
        }
        char why[512] = "";
        id<MTLLibrary> lib = nc_library(dev, why, sizeof why);
        if (!lib) {
            fprintf(stderr, "FAIL: NemoChonk's library does not compile: %s\n", why);
            return 1;
        }
        NSError *err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:@"k_nc_f64_ops"];
        id<MTLComputePipelineState> ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (!ps) {
            fprintf(stderr, "FAIL: no pipeline for k_nc_f64_ops\n");
            return 1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        for (int op = OP_ADD; op <= OP_DIV; op++) binary_sets(dev, q, ps, op);
        conversion_sets(dev, q, ps);
        fma_sets(dev, q, ps);
        [q release]; [ps release]; [fn release]; [lib release]; [dev release];
    }
    if (failures) {
        fprintf(stderr, "metal softf64: %d sets differ from the host's binary64\n", failures);
        return 1;
    }
    printf("metal softf64: binary64 and guarded binary32 match the host "
           "(NaN as NaN) on every set\n");
    return 0;
}
