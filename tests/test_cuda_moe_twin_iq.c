// Compare shipped IQ expert kernels through the driver API on identical bytes.
// Build without CUDA headers or a device. Reject a masked device before opening the driver.
#include "../src/kernels_ptx.h"
#include "../src/kernels_params.h"
#include "../src/kernel_args.h"
#include "test_stdout.h"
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


enum { COLS = 8, MAX_N = 2048, MAX_ROWS = 33, XSTRIDE = MAX_N + 5, YSTRIDE = MAX_ROWS + 3 };
static const uint32_t sentinel = 0x7f7fffff;
static uint32_t passed;

static void put_bits(float *dst, uint32_t bits) { memcpy(dst, &bits, sizeof bits); }

static void inputs(uint8_t *weights, float *x, int stride, int n, int rows) {
    const int nb = n / 256;
    static const uint16_t half[] = {0, 0x8000, 1, 0x3c00, 0x7bff, 0xfbff, 0x8400};
    uint32_t seed = 0x193a9d05u;
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < nb; b++) {
            uint8_t *p = weights + ((size_t)r * nb + b) * stride;
            for (int q = 2; q < stride; q++) {
                seed = seed * 1664525u + 1013904223u;
                p[q] = r < 2 ? 0 : r == 2 ? 255 : (uint8_t)(seed >> 24);
            }
            uint16_t scale = !r ? 0 : half[(r + b) % (sizeof half / sizeof *half)];
            p[0] = (uint8_t)scale;
            p[1] = (uint8_t)(scale >> 8);
        }
    }
    for (int c = 0; c < COLS; c++) {
        for (int i = 0; i < XSTRIDE; i++) {
            uint32_t sign = ((i + c) & 1) ? 0x80000000u : 0;
            uint32_t mag;
            switch (c) {
            case 0: mag = 0; break;                  // signed zero
            case 1: mag = 1u + (uint32_t)(i % 7); break;
            case 2: mag = 0x007fffffu; break;        // largest subnormal
            case 3: mag = 0x00800000u; break;        // smallest normal
            case 4: mag = 0x4b800000u; break;        // cancellation at 2^24
            case 5: mag = i % 4 < 2 ? 0x4b800000u : 0x3f800000u; break;
            case 6: mag = 0x3f800000u + (uint32_t)(i % 17); break;
            default:
                seed = seed * 1664525u + 1013904223u;
                mag = 0x38800000u + (seed >> 6);
                break;
            }
            put_bits(&x[c * XSTRIDE + i], sign | mag);
        }
    }
}

static int compare(CUfunction fn, const char *name, CUdeviceptr dw, CUdeviceptr dx, CUdeviceptr dy,
                   int n, int rows, int cols, int kernel_cols, const uint32_t *ref) {
    uint32_t got[COLS * YSTRIDE];
    for (size_t i = 0; i < sizeof got / sizeof *got; i++) got[i] = sentinel;
    CK(cu.MemcpyHtoD(dy, got, sizeof got));
    mv_args args = {n, rows, 0, 0, cols, XSTRIDE, YSTRIDE};
    CUdeviceptr bias = 0;
    void *p[] = {&dw, &dx, &dy, &args, &bias};
    KPARAMS_CHECK(k_mv_iq2_s, p);
    KPARAMS_CHECK(k_gemvb_iq2_s_x8, p);
    unsigned rows_per_block = kernel_cols == 1 ? 8 : 16;
    CK(cu.LaunchKernel(fn, (rows + rows_per_block - 1) / rows_per_block,
                       1, 1, rows_per_block * 16, 1, 1, 0, NULL, p, NULL));
    CK(cu.CtxSynchronize());
    CK(cu.MemcpyDtoH(got, dy, sizeof got));
    for (int c = 0; c < COLS; c++) {
        for (int r = 0; r < YSTRIDE; r++) {
            uint32_t expected = c < cols && r < rows ? ref[c * YSTRIDE + r] : sentinel;
            if (got[c * YSTRIDE + r] != expected) {
                fprintf(stderr, "FAIL %s N=%d rows=%d columns=%d at [%d,%d] %08x != %08x\n",
                        name, n, rows, cols, c, r, got[c * YSTRIDE + r], expected);
                return 1;
            }
        }
    }
    passed++;
    return 0;
}

static int exercise(CUmodule mod, const char *kind, int stride) {
    char name[64];
    CUfunction fused, twin[COLS + 1];
    snprintf(name, sizeof name, "k_moe_mv_%s", kind);
    CK(cu.ModuleGetFunction(&fused, mod, name));
    snprintf(name, sizeof name, "k_mv_%s", kind);
    CK(cu.ModuleGetFunction(&twin[1], mod, name));
    for (int c = 2; c <= COLS; c++) {
        snprintf(name, sizeof name, "k_gemv%c_%s_x%d", c == 4 || c == 8 ? 'b' : 'x', kind, c);
        CK(cu.ModuleGetFunction(&twin[c], mod, name));
    }
    const size_t weight_bytes = (size_t)MAX_ROWS * MAX_N / 256 * stride;
    uint8_t *weights = malloc(weight_bytes);
    float *x = malloc(COLS * XSTRIDE * sizeof(float));
    if (!weights || !x) return 1;
    uint32_t ref[COLS * YSTRIDE];
    int32_t ids[COLS] = {0};    // equal expert per column
    CUdeviceptr dw, dx, dy, ds;
    CK(cu.MemAlloc(&dw, weight_bytes));
    CK(cu.MemAlloc(&dx, COLS * XSTRIDE * sizeof(float)));
    CK(cu.MemAlloc(&dy, sizeof ref));
    CK(cu.MemAlloc(&ds, sizeof ids));
    CK(cu.MemcpyHtoD(ds, ids, sizeof ids));

    const int row_counts[] = {1, 7, 8, 15, 16, 17, 31, 32, 33};
    for (int n = 512; n <= MAX_N; n *= 4) {
        for (size_t i = 0; i < sizeof row_counts / sizeof *row_counts; i++) {
            int rows = row_counts[i];
            size_t bytes = (size_t)rows * n / 256 * stride;
            inputs(weights, x, stride, n, rows);
            CK(cu.MemcpyHtoD(dw, weights, bytes));
            CK(cu.MemcpyHtoD(dx, x, COLS * XSTRIDE * sizeof(float)));
            for (size_t j = 0; j < sizeof ref / sizeof *ref; j++) ref[j] = sentinel;
            CK(cu.MemcpyHtoD(dy, ref, sizeof ref));
            moe_args args = {n, rows, 0, bytes, XSTRIDE, YSTRIDE};
            void *p[] = {&dw, &dx, &dy, &args, &ds};
            KPARAMS_CHECK(k_moe_mv_iq2_s, p);
            CK(cu.LaunchKernel(fused, (unsigned)((rows + 3) / 4), COLS, 1, 128, 1, 1, 0, NULL, p, NULL));
            CK(cu.CtxSynchronize());
            CK(cu.MemcpyDtoH(ref, dy, sizeof ref));
            for (int c = 0; c < COLS; c++) {
                if (ref[c * YSTRIDE] != 0) {
                    fprintf(stderr, "FAIL: zero-weight oracle %s\n", kind);
                    return 1;
                }
            }
            for (int c = 1; c <= COLS; c++) {
                if (compare(twin[c], kind, dw, dx, dy, n, rows, c, c, ref)) return 1;
                // Validate padded width-class dispatches and untouched dead outputs.
                int padded = c <= 4 ? 4 : 8;
                if (c != padded &&
                    compare(twin[padded], kind, dw, dx, dy, n, rows, c, padded, ref)) return 1;
            }
        }
    }
    free(x);
    free(weights);
    CK(cu.MemFree(ds)); CK(cu.MemFree(dy)); CK(cu.MemFree(dx)); CK(cu.MemFree(dw));
    return 0;
}

// Q2_K routes eight experts at once. Compare to the individual eager launches,
// including a repeated selection, a padded last warp group, and a second tile.
static int exercise_q2k(CUmodule mod) {
    CUfunction eager, fused;
    CK(cu.ModuleGetFunction(&eager, mod, "k_mv_q2_K"));
    CK(cu.ModuleGetFunction(&fused, mod, "k_moe_mv_q2_K"));
    enum { ROWS = 9, NB = 33, X = NB * 256 + 5, Y = ROWS + 3, OFF = 16 };
    const int sel[COLS] = {2, 0, 1, 0, 2, 1, 1, 0};
    uint8_t weights[OFF + 3 * ROWS * NB * 84] = {0};
    float x[COLS * X], got[COLS * Y], ref[COLS * Y];
    CUdeviceptr dw, dx, dy, ds, bias = 0;
    CK(cu.MemAlloc(&dw, sizeof weights)); CK(cu.MemAlloc(&dx, sizeof x));
    CK(cu.MemAlloc(&dy, sizeof got)); CK(cu.MemAlloc(&ds, sizeof sel));
    CK(cu.MemcpyHtoD(ds, sel, sizeof sel));
    for (int i = 0; i < COLS * X; i++) x[i] = i < X ? 1.f : (i % 37 - 18) / 19.f;
    CK(cu.MemcpyHtoD(dx, x, sizeof x));
    const int blocks[] = {2, 7, 8, 9, 31, 32, 33};
    for (size_t t = 0; t < sizeof blocks / sizeof *blocks; t++) {
        int nb = blocks[t], n = nb * 256, stride = ROWS * nb * 84;
        for (int b = 0; b < 3 * ROWS * nb; b++) {
            uint8_t *p = weights + OFF + b * 84;
            int expert = b / (ROWS * nb);
            for (int j = 0; j < 80; j++)
                p[j] = (b / nb) % ROWS ? (uint8_t)(b * 17 + 43 * j) :
                       j < 16 ? 0x11 : expert * 0x55;
            p[80] = p[82] = 0;
            p[81] = p[83] = 0x3c; // d = dmin = 1
        }
        CK(cu.MemcpyHtoD(dw, weights, sizeof weights));
        for (int xs = 0; xs <= X; xs += X) {
            for (int i = 0; i < COLS * Y; i++) put_bits(&got[i], sentinel);
            CK(cu.MemcpyHtoD(dy, got, sizeof got));
            for (int c = 0; c < COLS; c++) {
                mv_args a = {n, ROWS, OFF + sel[c] * stride, 0, 1, xs, Y};
                CUdeviceptr in = dx + c * xs * sizeof(float), out = dy + c * Y * sizeof(float);
                void *p[] = {&dw, &in, &out, &a, &bias};
                KPARAMS_CHECK(k_mv_q2_K, p);
                CK(cu.LaunchKernel(eager, 2, 1, 1, 256, 1, 1, 0, NULL, p, NULL));
            }
            CK(cu.MemcpyDtoH(ref, dy, sizeof ref));
            CK(cu.MemcpyHtoD(dy, got, sizeof got));
            moe_args a = {n, ROWS, OFF, stride, xs, Y};
            void *p[] = {&dw, &dx, &dy, &a, &ds};
            KPARAMS_CHECK(k_moe_mv_q2_K, p);
            CK(cu.LaunchKernel(fused, 2, COLS, 1, 256, 1, 1, 0, NULL, p, NULL));
            CK(cu.MemcpyDtoH(got, dy, sizeof got));
            for (int c = 0; c < COLS; c++) {
                if ((!xs && got[c * Y] != (sel[c] - 1) * n) ||
                    memcmp(got + c * Y, ref + c * Y, Y * sizeof(float))) {
                    fprintf(stderr, "FAIL Q2_K: blocks=%d xs=%d slot=%d\n", nb, xs, c);
                    return 1;
                }
            }
        }
    }
    CK(cu.MemFree(ds)); CK(cu.MemFree(dy)); CK(cu.MemFree(dx)); CK(cu.MemFree(dw));

    // Also verify k_gemvb_q2_K_x4, _x8, _x16 bit-for-bit against single-column k_mv_q2_K
    // across block counts, padded column widths 2..16, bias on/off, and sentinel tails.
    CUfunction q2_x4, q2_x8, q2_x16;
    CK(cu.ModuleGetFunction(&q2_x4, mod, "k_gemvb_q2_K_x4"));
    CK(cu.ModuleGetFunction(&q2_x8, mod, "k_gemvb_q2_K_x8"));
    CK(cu.ModuleGetFunction(&q2_x16, mod, "k_gemvb_q2_K_x16"));
    enum { Q2C = 16, Q2R = 17, Q2NB = 33, Q2X = Q2NB * 256 + 7, Q2Y = Q2R + 3, Q2OFF = 32 };
    size_t q2wb = Q2OFF + (size_t)Q2R * Q2NB * 84;
    uint8_t *q2w = calloc(1, q2wb);
    float *q2x = malloc((size_t)Q2C * Q2X * sizeof(float));
    uint32_t *q2ref = malloc((size_t)Q2C * Q2Y * sizeof(uint32_t));
    uint32_t *q2got = malloc((size_t)Q2C * Q2Y * sizeof(uint32_t));
    float q2bias[Q2R];
    if (!q2w || !q2x || !q2ref || !q2got) return 1;
    for (int r = 0; r < Q2R; r++) q2bias[r] = (r - 8) * 0.125f;
    uint32_t rng = 0x20261223u;
    for (size_t i = 0; i < (size_t)Q2C * Q2X; i++) {
        rng = rng * 1664525u + 1013904223u;
        q2x[i] = ((int32_t)(rng >> 9) - (1 << 22)) / (float)(1 << 20);
    }
    CUdeviceptr dbias = 0;
    CK(cu.MemAlloc(&dw, q2wb));
    CK(cu.MemAlloc(&dx, (size_t)Q2C * Q2X * sizeof(float)));
    CK(cu.MemAlloc(&dy, (size_t)Q2C * Q2Y * sizeof(uint32_t)));
    CK(cu.MemAlloc(&dbias, sizeof q2bias));
    CK(cu.MemcpyHtoD(dx, q2x, (size_t)Q2C * Q2X * sizeof(float)));
    CK(cu.MemcpyHtoD(dbias, q2bias, sizeof q2bias));
    for (size_t t = 0; t < sizeof blocks / sizeof *blocks; t++) {
        int nb = blocks[t], n = nb * 256;
        for (int b = 0; b < Q2R * nb; b++) {
            uint8_t *p = q2w + Q2OFF + (size_t)b * 84;
            for (int j = 0; j < 80; j++) {
                rng = rng * 1664525u + 1013904223u;
                p[j] = (uint8_t)(rng >> 24);
            }
            uint16_t hd = (b % 5 == 0) ? 0 : 0x3500u + (uint16_t)((b * 13) & 0x3ff);
            uint16_t hm = (b % 7 == 0) ? 0 : 0x3300u + (uint16_t)((b * 29) & 0x3ff);
            memcpy(p + 80, &hd, 2);
            memcpy(p + 82, &hm, 2);
        }
        CK(cu.MemcpyHtoD(dw, q2w, q2wb));
        for (int hb = 0; hb <= 1; hb++) {
            CUdeviceptr bp = hb ? dbias : 0;
            for (size_t i = 0; i < (size_t)Q2C * Q2Y; i++) q2ref[i] = sentinel;
            CK(cu.MemcpyHtoD(dy, q2ref, (size_t)Q2C * Q2Y * sizeof(uint32_t)));
            unsigned grid = (Q2R + 7) / 8;
            for (int c = 0; c < Q2C; c++) {
                mv_args a = {n, Q2R, Q2OFF, hb, 1, Q2X, Q2Y};
                CUdeviceptr in = dx + (size_t)c * Q2X * sizeof(float);
                CUdeviceptr out = dy + (size_t)c * Q2Y * sizeof(uint32_t);
                void *p[] = {&dw, &in, &out, &a, &bp};
                CK(cu.LaunchKernel(eager, grid, 1, 1, 256, 1, 1, 0, NULL, p, NULL));
            }
            CK(cu.CtxSynchronize());
            CK(cu.MemcpyDtoH(q2ref, dy, (size_t)Q2C * Q2Y * sizeof(uint32_t)));
            const int widths[] = {2, 3, 4, 5, 7, 8, 9, 15, 16};
            for (size_t wi = 0; wi < sizeof widths / sizeof *widths; wi++) {
                int cols = widths[wi];
                CUfunction fn = cols <= 4 ? q2_x4 : cols <= 8 ? q2_x8 : q2_x16;
                for (size_t i = 0; i < (size_t)Q2C * Q2Y; i++) q2got[i] = sentinel;
                CK(cu.MemcpyHtoD(dy, q2got, (size_t)Q2C * Q2Y * sizeof(uint32_t)));
                mv_args a = {n, Q2R, Q2OFF, hb, cols, Q2X, Q2Y};
                void *p[] = {&dw, &dx, &dy, &a, &bp};
                CK(cu.LaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, NULL, p, NULL));
                CK(cu.CtxSynchronize());
                CK(cu.MemcpyDtoH(q2got, dy, (size_t)Q2C * Q2Y * sizeof(uint32_t)));
                for (int c = 0; c < Q2C; c++) {
                    for (int r = 0; r < Q2Y; r++) {
                        uint32_t exp = (c < cols && r < Q2R) ? q2ref[(size_t)c * Q2Y + r] : sentinel;
                        if (q2got[(size_t)c * Q2Y + r] != exp) {
                            fprintf(stderr, "FAIL Q2_K gemvb nb=%d hb=%d cols=%d [%d,%d]: %08x != %08x\n",
                                    nb, hb, cols, c, r, q2got[(size_t)c * Q2Y + r], exp);
                            return 1;
                        }
                    }
                }
                passed++;
            }
        }
    }
    free(q2w); free(q2x); free(q2ref); free(q2got);
    CK(cu.MemFree(dbias)); CK(cu.MemFree(dy)); CK(cu.MemFree(dx)); CK(cu.MemFree(dw));
    puts("CUDA Q2_K indirect + gemvb x4/x8/x16: all grids match eager bit for bit");
    return 0;
}

int main(void) {
    test_stdout_by_line();
    const char *visible = getenv("CUDA_VISIBLE_DEVICES");
    if (visible && (!*visible || !strcmp(visible, "-1"))) {
        fprintf(stderr, "CUDA devices are hidden.\n");
        return 2;
    }
    cu.lib = dl_open();
    if (!cu.lib) { fprintf(stderr, "CUDA driver unavailable\n"); return 2; }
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
        fprintf(stderr, "CUDA driver API incomplete\n");
        return 2;
    }
    if (cu.Init(0)) {
        fprintf(stderr, "CUDA device unavailable\n");
        return 2;
    }


    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CK(cu.DeviceGet(&dev, 0));
    CK(cu.PrimaryCtxRetain(&ctx, dev));
    CK(cu.CtxSetCurrent(ctx));
    CK(cu.ModuleLoadData(&mod, k_ptx_src));
    if (exercise_q2k(mod)) return 1;
    if (exercise(mod, "iq2_s", 82) || exercise(mod, "iq3_xxs", 98) || exercise(mod, "iq3_s", 110))
        return 1;
    printf("CUDA IQ MoE twins: %u launch comparisons, 0 bit differences\n", passed);
    return 0;
}
