// Bit-identity gate for k_qknorm_full against shipped k_qknorm (R18.12.8).
//
// OLMo 2/3's qk_norm_full runs one RMSNorm over the whole Q or K projection
// width (2048 or 4096 floats). Shipped k_qknorm runs 64 threads per block, so
// each thread executes a stride-64 FMA chain over x[] and a 64-way binary tree
// over red[64]. k_qknorm_full stages x[] into shared memory across all threads
// in a wider block (e.g. 512 or 1024 threads), then runs the SAME 64 chains in
// the SAME order with the SAME tree reduction and rsqrtf, and spreads the
// x*r*w write-back across all threads. Every output bit must match shipped
// k_qknorm identically across normal, subnormal, zero, overflow, inf and NaN
// inputs and across all supported block sizes.
//
// Standalone: loads the CUDA driver API dynamically (nvcuda.dll / libcuda.so),
// JITs the committed PTX and launches both kernels directly. Builds without a
// CUDA toolkit; skips cleanly when no CUDA driver/device is present.
#include "../src/kernels_ptx.h"
#include "../src/kernels_params.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
typedef HMODULE dl_t;
static dl_t dl_open(void) { return LoadLibraryA("nvcuda.dll"); }
static void *dl_sym(dl_t h, const char *s) { return (void *)GetProcAddress(h, s); }
#else
#include <dlfcn.h>
typedef void *dl_t;
static dl_t dl_open(void) {
    dl_t h = dlopen("libcuda.so.1", RTLD_NOW);
    return h ? h : dlopen("libcuda.so", RTLD_NOW);
}
static void *dl_sym(dl_t h, const char *s) { return dlsym(h, s); }
#endif

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;

static struct {
    dl_t lib;
    CUresult (*Init)(unsigned);
    CUresult (*DeviceGet)(CUdevice *, int);
    CUresult (*PrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*CtxSetCurrent)(CUcontext);
    CUresult (*ModuleLoadData)(CUmodule *, const void *);
    CUresult (*ModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*MemAlloc)(CUdeviceptr *, size_t);
    CUresult (*MemFree)(CUdeviceptr);
    CUresult (*MemcpyHtoD)(CUdeviceptr, const void *, size_t);
    CUresult (*MemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*LaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                             unsigned, void *, void **, void **);
    CUresult (*CtxSynchronize)(void);
    CUresult (*GetErrorString)(CUresult, const char **);
} cu;

static void *sym2(const char *name) {
    char v2[64];
    snprintf(v2, sizeof v2, "%s_v2", name);
    void *p = dl_sym(cu.lib, v2);
    return p ? p : dl_sym(cu.lib, name);
}

#define CK(x) do { \
    CUresult r_ = (x); \
    if (r_) { \
        const char *s_ = "?"; \
        if (cu.GetErrorString) cu.GetErrorString(r_, &s_); \
        fprintf(stderr, "FAIL: %s -> %d (%s)\n", #x, r_, s_); \
        return 1; \
    } \
} while (0)

static uint32_t rng_st = 0x9E3779B9u;
static uint32_t rnd_u32(void) {
    rng_st ^= rng_st << 13;
    rng_st ^= rng_st >> 17;
    rng_st ^= rng_st << 5;
    return rng_st;
}

static float rnd_unit(void) {
    return (float)(int32_t)rnd_u32() / 2147483648.0f;
}

static float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static uint32_t f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

// Fill one (token, head) row of hd floats according to token index t (0..9),
// covering normal, small, signed-zero, subnormal, overflowing-square, huge,
// +/-inf, NaN, near-overflow-sum and wide-dynamic-range inputs.
static void fill_row(float *row, int hd, int t, int h) {
    for (int i = 0; i < hd; i++) {
        switch (t) {
        case 0: // normal random [-2, 2]
            row[i] = rnd_unit() * 2.0f;
            break;
        case 1: // small random [-1e-4, 1e-4]
            row[i] = rnd_unit() * 1e-4f;
            break;
        case 2: // +0.0f and -0.0f
            row[i] = u32_to_f32(((i + h) & 1) ? 0x80000000u : 0x00000000u);
            break;
        case 3: { // subnormals / denormals (both signs)
            uint32_t sign = (rnd_u32() & 1u) << 31;
            uint32_t mant = 1u + (rnd_u32() & 0x007ffffeu);
            if ((i % 7) == 0) mant = 1u; // smallest positive/negative subnormal
            row[i] = u32_to_f32(sign | mant);
            break;
        }
        case 4: // overflowing squares (x*x -> +inf)
            row[i] = ((i % 5) == 0) ? (rnd_unit() >= 0.0f ? 1e20f : -1e20f) : rnd_unit();
            break;
        case 5: // huge values near FLT_MAX
            row[i] = ((i % 3) == 0) ? u32_to_f32(((i & 1) ? 0x80000000u : 0u) | 0x7f7fffffu)
                                    : rnd_unit() * 1e37f;
            break;
        case 6: // +/-inf (pure +inf on head 0, mixed on other heads)
            if (h == 0) {
                row[i] = u32_to_f32(0x7f800000u);
            } else if ((i % 13) == 0) {
                row[i] = u32_to_f32((i & 1) ? 0xff800000u : 0x7f800000u);
            } else {
                row[i] = rnd_unit() * 3.0f;
            }
            break;
        case 7: // quiet NaN rows (distinct payloads mixed with finite values)
            if (h == 0 && (i % 19) == 0) {
                row[i] = u32_to_f32(0x7fc00001u + (uint32_t)(i & 0xff));
            } else if (h > 0 && (i % 23) == 0) {
                row[i] = u32_to_f32(0xffc00005u + (uint32_t)(i & 0x3f));
            } else {
                row[i] = rnd_unit();
            }
            break;
        case 8: // near-overflow squares: each x*x ~ 1e38 is finite, partial sums overflow
            row[i] = ((i & 1) ? 1.0f : -1.0f) * (5e18f + (float)(i % 17) * 4e17f);
            break;
        default: // wide dynamic range + negative zero, sensitive to FMA and chain order
            if ((i % 11) == 0)      row[i] = u32_to_f32(0x80000000u);
            else if ((i % 11) == 1) row[i] = rnd_unit() * 1e10f;
            else if ((i % 11) == 2) row[i] = rnd_unit() * 1e-20f;
            else                    row[i] = rnd_unit() * 4.0f;
            break;
        }
    }
}

static void fill_weights(float *w, int hd) {
    for (int i = 0; i < hd; i++) {
        switch (i % 7) {
        case 0: w[i] = 0.0f; break;
        case 1: w[i] = u32_to_f32(0x80000000u); break;
        case 2: w[i] = -1.5f + rnd_unit(); break;
        case 3: w[i] = 1e-5f * (1.0f + rnd_unit()); break;
        case 4: w[i] = 1e3f * rnd_unit(); break;
        default: w[i] = rnd_unit() * 2.0f; break;
        }
    }
}

typedef struct {
    const char *name;
    int hd;
    int n_heads;
    int tokens;
    int vs;
    float eps;
} qknorm_case_t;

static int run_case(CUfunction f_ref, CUfunction f_full, const qknorm_case_t *c) {
    static const unsigned blocks[] = { 64, 128, 256, 512, 1024 };
    const int n_blocks = (int)(sizeof blocks / sizeof blocks[0]);
    const size_t total_elems = (size_t)c->tokens * (size_t)c->vs;
    const size_t v_bytes = total_elems * sizeof(float);
    const size_t w_bytes = (size_t)c->hd * sizeof(float);
    const unsigned smem = (unsigned)((size_t)c->hd * sizeof(float));

    float *h_in = malloc(v_bytes);
    float *h_ref = malloc(v_bytes);
    float *h_got = malloc(v_bytes);
    float *h_w = malloc(w_bytes);
    if (!h_in || !h_ref || !h_got || !h_w) {
        fprintf(stderr, "FAIL: out of host memory for %s\n", c->name);
        free(h_in); free(h_ref); free(h_got); free(h_w);
        return 1;
    }

    // Fill entire buffer with a recognizable canary so padded stride gaps
    // prove neither kernel writes past n_heads * hd.
    for (size_t i = 0; i < total_elems; i++) h_in[i] = u32_to_f32(0x3f2a5a5au);
    for (int t = 0; t < c->tokens; t++) {
        for (int h = 0; h < c->n_heads; h++) {
            fill_row(h_in + (size_t)t * (size_t)c->vs + (size_t)h * (size_t)c->hd, c->hd, t, h);
        }
    }
    fill_weights(h_w, c->hd);

    CUdeviceptr dv = 0, dw = 0;
    CK(cu.MemAlloc(&dv, v_bytes));
    CK(cu.MemAlloc(&dw, w_bytes));
    CK(cu.MemcpyHtoD(dw, h_w, w_bytes));

    int hd = c->hd, vs = c->vs;
    float eps = c->eps;
    void *params[] = { &dv, &dw, &hd, &eps, &vs };
    KPARAMS_CHECK(k_qknorm, params);   // one array serves both kernels
    KPARAMS_CHECK(k_qknorm_full, params);

    // Reference: shipped k_qknorm at 64 threads, smem = 0
    CK(cu.MemcpyHtoD(dv, h_in, v_bytes));
    CK(cu.LaunchKernel(f_ref, (unsigned)c->n_heads, (unsigned)c->tokens, 1,
                       64, 1, 1, 0, NULL, params, NULL));
    CK(cu.CtxSynchronize());
    CK(cu.MemcpyDtoH(h_ref, dv, v_bytes));

    int bad = 0;
    for (int bi = 0; bi < n_blocks; bi++) {
        unsigned tpg = blocks[bi];
        CK(cu.MemcpyHtoD(dv, h_in, v_bytes));
        CK(cu.LaunchKernel(f_full, (unsigned)c->n_heads, (unsigned)c->tokens, 1,
                           tpg, 1, 1, smem, NULL, params, NULL));
        CK(cu.CtxSynchronize());
        CK(cu.MemcpyDtoH(h_got, dv, v_bytes));

        if (memcmp(h_ref, h_got, v_bytes) != 0) {
            int diffs = 0;
            for (size_t idx = 0; idx < total_elems; idx++) {
                uint32_t a = f32_to_u32(h_ref[idx]);
                uint32_t b = f32_to_u32(h_got[idx]);
                if (a != b) {
                    if (diffs < 4) {
                        size_t tok = idx / (size_t)c->vs;
                        size_t off = idx % (size_t)c->vs;
                        fprintf(stderr,
                                "  FAIL %s tpg=%u tok=%zu off=%zu: ref=0x%08x (%g) got=0x%08x (%g)\n",
                                c->name, tpg, tok, off, a, (double)h_ref[idx], b, (double)h_got[idx]);
                    }
                    diffs++;
                }
            }
            fprintf(stderr, "  FAIL %s tpg=%u: %d of %zu elements differ\n",
                    c->name, tpg, diffs, total_elems);
            bad++;
        }
    }

    cu.MemFree(dv);
    cu.MemFree(dw);
    free(h_in);
    free(h_ref);
    free(h_got);
    free(h_w);
    printf("cuda qknorm_full %-10s (hd=%4d heads=%2d tok=%2d vs=%5d): %d/%d block sizes bit-identical\n",
           c->name, c->hd, c->n_heads, c->tokens, c->vs, n_blocks - bad, n_blocks);
    return bad;
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    cu.lib = dl_open();
    if (!cu.lib) { printf("cuda qknorm_full: skipped (no CUDA driver)\n"); return 0; }
    cu.Init = dl_sym(cu.lib, "cuInit");
    cu.DeviceGet = dl_sym(cu.lib, "cuDeviceGet");
    cu.PrimaryCtxRetain = sym2("cuDevicePrimaryCtxRetain");
    cu.CtxSetCurrent = dl_sym(cu.lib, "cuCtxSetCurrent");
    cu.ModuleLoadData = dl_sym(cu.lib, "cuModuleLoadData");
    cu.ModuleGetFunction = dl_sym(cu.lib, "cuModuleGetFunction");
    cu.MemAlloc = sym2("cuMemAlloc");
    cu.MemFree = sym2("cuMemFree");
    cu.MemcpyHtoD = sym2("cuMemcpyHtoD");
    cu.MemcpyDtoH = sym2("cuMemcpyDtoH");
    cu.LaunchKernel = dl_sym(cu.lib, "cuLaunchKernel");
    cu.CtxSynchronize = dl_sym(cu.lib, "cuCtxSynchronize");
    cu.GetErrorString = dl_sym(cu.lib, "cuGetErrorString");
    if (!cu.Init || !cu.DeviceGet || !cu.PrimaryCtxRetain || !cu.CtxSetCurrent ||
        !cu.ModuleLoadData || !cu.ModuleGetFunction || !cu.MemAlloc || !cu.MemFree ||
        !cu.MemcpyHtoD || !cu.MemcpyDtoH || !cu.LaunchKernel || !cu.CtxSynchronize) {
        printf("cuda qknorm_full: skipped (driver API incomplete)\n");
        return 0;
    }
    if (cu.Init(0)) {
        printf("cuda qknorm_full: skipped (cuInit failed: no usable device)\n");
        return 0;
    }

    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CUfunction f_ref = NULL, f_full = NULL;
    CK(cu.DeviceGet(&dev, 0));
    CK(cu.PrimaryCtxRetain(&ctx, dev));
    CK(cu.CtxSetCurrent(ctx));
    CK(cu.ModuleLoadData(&mod, k_ptx_src));
    CK(cu.ModuleGetFunction(&f_ref, mod, "k_qknorm"));
    CK(cu.ModuleGetFunction(&f_full, mod, "k_qknorm_full"));

    static const qknorm_case_t cases[] = {
        { "hd4096-h1",  4096,  1, 10, 4096,          1e-6f },
        { "hd4096-h4",  4096,  4, 10, 4096 * 4,      1e-5f },
        { "hd2048-h1",  2048,  1, 10, 2048,          1e-6f },
        { "hd128-h32",   128, 32, 10, 128 * 32,      1e-5f },
        { "hd100-h2",    100,  2, 10, 100 * 2,       1e-6f },
        { "hd1000-h2",  1000,  2, 10, 1000 * 2,      1e-5f },
        { "hd4160-h2",  4160,  2, 10, 4160 * 2,      1e-6f },
        { "hd4096-pad", 4096,  2, 10, 4096 * 2 + 17, 1e-6f },
    };

    int bad = 0;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        bad += run_case(f_ref, f_full, &cases[i]);
    }
    if (bad) {
        fprintf(stderr, "FAIL: %d k_qknorm_full sub-cases differed from shipped k_qknorm\n", bad);
        return 1;
    }
    printf("cuda qknorm_full: PASS (all %zu cases x 5 block sizes bit-identical to k_qknorm)\n",
           sizeof cases / sizeof cases[0]);
    return 0;
}
