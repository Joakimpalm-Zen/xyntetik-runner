// G1a (R22.11 PR 3c): Qwen4's indexer scores and selection on the device, k_qsa_score and k_qsa_select, held BIT FOR
// BIT to the strict CPU function (src/qsa_score.c, linked here) on identical inputs: every score, the cut, every keep
// byte, the gap, and whether the row selects at all.
//
// Rows, each run through both sides:
//   - generated: random rows at the admitted geometry (4 heads, width 128); exact ties straddling the cut; the zero
//     plateau relu makes; a width with a tail (40) and the toy's (8, all tail); rows up to 8,304 groups with the
//     512-group budget (the 33,215-token cap's), so every radix pass runs; ties at the cut spread across the tie
//     scan's 1,024-group blocks, so a tie's rank needs the carry from the blocks before it; dense rows (no more
//     complete groups than the budget), which select nothing;
//   - traced: with --trace DIR, the CPU's own index queries and group keys from RUNNER_QSA_TRACE (q-LL.f32,
//     group-keys-LL.f32), so the device reads exactly what the CPU's selection read. The function on those inputs
//     must first give the forward's own selection (groups-LL.i32, group-gap-LL.f32, group-cut-LL.f32, bit for bit),
//     which shows the traced inputs are the ones the forward read. It cannot pass on nothing: a
//     layer with no row compared, a sparse row needing more group keys than the file holds, a listed position that
//     is not a traced sparse row, or a selected row whose query is all zero bytes (a hole in q-LL.f32: a row the
//     trace did not write, so the gate did not check it) fails; holes are counted and printed apart, never compared;
//   - faults: a NaN and a negative score written between the two kernels must come back as the row's fault flag,
//     never as a selection (the "not possible" case, run).
//
// Standalone, as tests/test_cuda_qknorm_full.c: loads the CUDA driver API dynamically, JITs the committed PTX and
// launches the kernels directly. Builds without a CUDA toolkit; skips cleanly without a driver or device.
// Usage: test-cuda-qsa [--trace DIR --heads H --dim D --ratio R --budget GB --layers L[,L...] [--every N]
//                       [--positions FILE]]
// --every N compares every N-th position's sparse row; --positions FILE also compares each "LAYER POSITION" line's
// row (whitespace separated, one pair a line), on or off that grid.
#include "../src/kernels_ptx.h"
#include "../src/kernels_params.h"
#include "qsa_score.h"
#include <math.h>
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

static int cu_ok(CUresult r, const char *what) {
    if (!r) return 1;
    const char *s = "?";
    if (cu.GetErrorString) cu.GetErrorString(r, &s);
    fprintf(stderr, "FAIL: %s -> %d (%s)\n", what, r, s);
    return 0;
}
#define CK(x) do { if (!cu_ok((x), #x)) return 0; } while (0)

static CUfunction f_score, f_select;
static int n_fail, n_rows_checked, n_sparse_checked, n_unfaithful;

static uint32_t rng_st = 0x2545F491u;
static uint32_t rnd_u32(void) {
    rng_st ^= rng_st << 13;
    rng_st ^= rng_st >> 17;
    rng_st ^= rng_st << 5;
    return rng_st;
}
static float rnd_unit(void) { return (float)(int32_t)rnd_u32() / 2147483648.0f; }
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static int scatter_case(CUfunction kernel, unsigned kb, unsigned vb) {
    enum { CAP = 22, N = 10, MAX_ROW = 128 };
    const int misses[] = {1, 3}, slots[] = {-1, 0, -1, 4};
    const unsigned src[] = {4, 5, 6, 7, 12, 13, 14, 15, 20, 21};
    const unsigned dst[] = {0, 1, 2, 3, 16, 17, 18, 19, 20, 21};
    uint8_t k[CAP * MAX_ROW], v[CAP * MAX_ROW];
    uint8_t want[CAP * MAX_ROW * 2], observed[sizeof(want)];
    uint32_t frame[N * (1 + MAX_ROW / 2)];
    size_t bytes = (size_t)CAP * (kb + vb);
    for (size_t i = 0; i < sizeof(k); i++) {
        k[i] = (uint8_t)(i + 1);
        v[i] = (uint8_t)(255 - i);
    }
    memset(want, 0xA5, bytes);
    CUdeviceptr d = 0, p = 0;
    CK(cu.MemAlloc(&d, bytes));
    size_t packed = qsa_stage_pack((uint8_t *)frame, k, v, kb, vb, 4, misses, 2, slots, 20, 20, 2);
    CK(cu.MemAlloc(&p, packed));
    CK(cu.MemcpyHtoD(d, want, bytes));
    CK(cu.MemcpyHtoD(p, frame, packed));
    for (int i = 0; i < N; i++) {
        memcpy(want + dst[i] * kb, k + src[i] * kb, kb);
        if (vb) memcpy(want + CAP * kb + dst[i] * vb, v + src[i] * vb, vb);
    }
    CUdeviceptr d_v = d + CAP * kb;
    unsigned n = N;
    void *args[] = { &d, &d_v, &p, &n, &kb, &vb };
    KPARAMS_CHECK(k_qsa_stage_scatter, args);
    CK(cu.LaunchKernel(kernel, (N + 3) / 4, 1, 1, 128, 1, 1, 0, NULL, args, NULL));
    CK(cu.CtxSynchronize());
    CK(cu.MemcpyDtoH(observed, d, bytes));
    CK(cu.MemFree(p));
    CK(cu.MemFree(d));
    if (!memcmp(want, observed, bytes)) return 1;
    fprintf(stderr, "FAIL: packed QSA scatter for K=%u V=%u\n", kb, vb);
    return 0;
}

// A batch: n_rows rows sharing one set of G group keys, row r reading its first cg[r].
typedef struct {
    const char *name;
    int H, D, G, gb, n_rows;
    float *q;      // [n_rows][H*D]
    float *keys;   // [G][D]
    int *cg;       // [n_rows]
    // fault seam: a score written over (row, group) between the kernels, row -1 for none
    int fault_row[2], fault_g[2];
    float fault_val[2];
    // traced rows: the forward's own selection, which the function must reproduce from the traced inputs
    const int32_t *want_ids;   // [n_rows][gb], NULL for generated rows
    const float *want_cut, *want_gap;   // [n_rows]
} batch;

// Run both kernels on the batch and compare every row with the CPU function. Returns 0 on a driver error.
static int run_batch(const batch *b) {
    const size_t HD = (size_t)b->H * (size_t)b->D, nr = (size_t)b->n_rows, G = (size_t)b->G;
    CUdeviceptr dq = 0, dk = 0, dcg = 0, dsc = 0, dkeep = 0, dcut = 0, dgap = 0, dmask = 0, dfault = 0;
    CK(cu.MemAlloc(&dq, sizeof(float) * nr * HD));
    CK(cu.MemAlloc(&dk, sizeof(float) * G * (size_t)b->D));
    CK(cu.MemAlloc(&dcg, sizeof(int) * nr));
    CK(cu.MemAlloc(&dsc, sizeof(float) * nr * G));
    CK(cu.MemAlloc(&dkeep, nr * G));
    CK(cu.MemAlloc(&dcut, sizeof(float) * nr));
    CK(cu.MemAlloc(&dgap, sizeof(float) * nr));
    CK(cu.MemAlloc(&dmask, sizeof(int) * nr));
    CK(cu.MemAlloc(&dfault, sizeof(int) * nr));
    CK(cu.MemcpyHtoD(dq, b->q, sizeof(float) * nr * HD));
    CK(cu.MemcpyHtoD(dk, b->keys, sizeof(float) * G * (size_t)b->D));
    CK(cu.MemcpyHtoD(dcg, b->cg, sizeof(int) * nr));
    int H = b->H, D = b->D, Gi = b->G, n = b->n_rows, gb = b->gb;
    unsigned long long threads = (unsigned long long)nr * G * 8ull;
    unsigned blocks = (unsigned)((threads + 255ull) / 256ull);
    void *a1[] = { &dq, &dk, &dsc, &dcg, &n, &H, &D, &Gi };
    KPARAMS_CHECK(k_qsa_score, a1);
    CK(cu.LaunchKernel(f_score, blocks, 1, 1, 256, 1, 1, 0, NULL, a1, NULL));
    CK(cu.CtxSynchronize());
    for (int i = 0; i < 2; i++)
        if (b->fault_row[i] >= 0)
            CK(cu.MemcpyHtoD(dsc + sizeof(float) * ((size_t)b->fault_row[i] * G + (size_t)b->fault_g[i]),
                             &b->fault_val[i], sizeof(float)));
    void *a2[] = { &dsc, &dcg, &gb, &Gi, &dkeep, &dcut, &dgap, &dmask, &dfault };
    KPARAMS_CHECK(k_qsa_select, a2);
    CK(cu.LaunchKernel(f_select, (unsigned)n, 1, 1, 1024, 1, 1, 0, NULL, a2, NULL));
    CK(cu.CtxSynchronize());
    float *sc = malloc(sizeof(float) * nr * G), *cut = malloc(sizeof(float) * nr), *gap = malloc(sizeof(float) * nr);
    uint8_t *keep = malloc(nr * G);
    int *mask = malloc(sizeof(int) * nr), *fault = malloc(sizeof(int) * nr);
    float *csc = malloc(sizeof(float) * G), *work = malloc(sizeof(float) * G);
    uint8_t *ckeep = malloc(G);
    if (!sc || !cut || !gap || !keep || !mask || !fault || !csc || !work || !ckeep) { fprintf(stderr, "FAIL: oom\n"); exit(1); }
    CK(cu.MemcpyDtoH(sc, dsc, sizeof(float) * nr * G));
    CK(cu.MemcpyDtoH(keep, dkeep, nr * G));
    CK(cu.MemcpyDtoH(cut, dcut, sizeof(float) * nr));
    CK(cu.MemcpyDtoH(gap, dgap, sizeof(float) * nr));
    CK(cu.MemcpyDtoH(mask, dmask, sizeof(int) * nr));
    CK(cu.MemcpyDtoH(fault, dfault, sizeof(int) * nr));
    int bad = 0, faults_seen = 0, sparse = 0;
    for (int r = 0; r < n; r++) {
        const float *qr = b->q + (size_t)r * HD;
        const int cg = b->cg[r];
        int injected = (b->fault_row[0] == r) || (b->fault_row[1] == r);
        if (injected) {   // the seam: the row must come back as a fault and nothing else
            if (!fault[r]) {
                printf("FAIL: %s row %d: an injected bad score was not reported as a fault\n", b->name, r);
                bad++;
            } else faults_seen++;
            continue;
        }
        if (fault[r]) { printf("FAIL: %s row %d: a fault on a row with no bad score\n", b->name, r); bad++; continue; }
        // every score the row reads, dense rows too: the score is the function of (q, key) alone. A sparse row's
        // come from qsa_select_row itself, which fills its score buffer with qsa_group_score (one computation)
        const int dense = cg <= b->gb;
        float cgap = 0.0f;
        if (dense)
            for (int g = 0; g < cg; g++) csc[g] = qsa_group_score(qr, b->keys + (size_t)g * (size_t)b->D, b->H, b->D);
        else
            cgap = qsa_select_row(qr, b->keys, b->H, b->D, cg, b->gb, csc, work, ckeep);
        int score_bad = 0;
        for (int g = 0; g < cg; g++)
            if (bits(sc[(size_t)r * G + (size_t)g]) != bits(csc[g])) {
                printf("FAIL: %s row %d group %d: device score %08x, the function's %08x\n", b->name, r, g,
                       bits(sc[(size_t)r * G + (size_t)g]), bits(csc[g]));
                bad++;
                score_bad = 1;
                break;
            }
        if (dense) {
            if (mask[r] != 0) { printf("FAIL: %s row %d: dense (cg %d <= %d) but masked\n", b->name, r, cg, b->gb); bad++; }
            continue;
        }
        sparse++;
        if (score_bad) continue;   // the selection read other scores: its failure would say nothing more
        float ccut = qsa_cut(csc, cg, b->gb, work);
        if (b->want_ids) {   // fidelity: the traced inputs are what the forward's selection read
            const int32_t *want = b->want_ids + (size_t)r * (size_t)b->gb;
            int k = 0, same = bits(ccut) == bits(b->want_cut[r]) && bits(cgap) == bits(b->want_gap[r]);
            for (int g = 0; g < cg && same; g++)
                if (ckeep[g]) same = k < b->gb && want[k++] == g;
            if (!same || k != b->gb) {
                printf("FAIL: %s row %d: the function on the traced query and keys does not give the forward's own "
                       "selection (cut %08x gap %08x, traced %08x %08x)\n", b->name, r, bits(ccut), bits(cgap),
                       bits(b->want_cut[r]), bits(b->want_gap[r]));
                bad++;
                n_unfaithful++;
                continue;
            }
        }
        if (mask[r] != 1) { printf("FAIL: %s row %d: sparse but not masked\n", b->name, r); bad++; continue; }
        if (bits(cut[r]) != bits(ccut) || bits(gap[r]) != bits(cgap)) {
            printf("FAIL: %s row %d: cut %08x gap %08x, the function's %08x %08x\n", b->name, r, bits(cut[r]),
                   bits(gap[r]), bits(ccut), bits(cgap));
            bad++;
            continue;
        }
        for (int g = 0; g < cg; g++)
            if (keep[(size_t)r * G + (size_t)g] != ckeep[g]) {
                printf("FAIL: %s row %d group %d: keep %d, the function's %d\n", b->name, r, g,
                       keep[(size_t)r * G + (size_t)g], ckeep[g]);
                bad++;
                break;
            }
    }
    n_fail += bad;
    n_rows_checked += n;
    n_sparse_checked += sparse;
    printf("%s: %s: %d rows (%d sparse), H %d D %d G %d budget %d%s\n", bad ? "FAIL" : "ok", b->name, n, sparse,
           b->H, b->D, b->G, b->gb, faults_seen ? ", injected faults reported" : "");
    free(sc); free(cut); free(gap); free(keep); free(mask); free(fault); free(csc); free(work); free(ckeep);
    cu.MemFree(dq); cu.MemFree(dk); cu.MemFree(dcg); cu.MemFree(dsc); cu.MemFree(dkeep);
    cu.MemFree(dcut); cu.MemFree(dgap); cu.MemFree(dmask); cu.MemFree(dfault);
    return 1;
}

static batch new_batch(const char *name, int H, int D, int G, int gb, int n_rows) {
    batch b = { name, H, D, G, gb, n_rows, NULL, NULL, NULL, { -1, -1 }, { 0, 0 }, { 0, 0 }, NULL, NULL, NULL };
    b.q = calloc((size_t)n_rows * (size_t)H * (size_t)D, sizeof(float));
    b.keys = calloc((size_t)G * (size_t)D, sizeof(float));
    b.cg = calloc((size_t)n_rows, sizeof(int));
    if (!b.q || !b.keys || !b.cg) { fprintf(stderr, "FAIL: oom\n"); exit(1); }
    return b;
}
static void free_batch(batch *b) { free(b->q); free(b->keys); free(b->cg); }
static void fill(float *x, size_t n, float scale) { for (size_t i = 0; i < n; i++) x[i] = rnd_unit() * scale; }

static int generated(void) {
    {   // random rows: every cg from 1 (dense) to G
        batch b = new_batch("random rows, every row length", 4, 128, 37, 8, 37);
        fill(b.q, (size_t)37 * 512, 1.0f);
        fill(b.keys, (size_t)37 * 128, 1.0f);
        for (int r = 0; r < 37; r++) b.cg[r] = r + 1;
        if (!run_batch(&b)) return 0;
        free_batch(&b);
    }
    {   // the budget and size of the 33,215-token cap: every radix pass, wide tie scans
        static const int cgs[] = { 513, 600, 1024, 2049, 4097, 8191, 8304 };
        const int n = (int)(sizeof cgs / sizeof *cgs);
        batch b = new_batch("rows up to 8,304 groups, budget 512", 4, 128, 8304, 512, n);
        fill(b.q, (size_t)n * 512, 1.0f);
        fill(b.keys, (size_t)8304 * 128, 1.0f);
        for (int r = 0; r < n; r++) b.cg[r] = cgs[r];
        if (!run_batch(&b)) return 0;
        free_batch(&b);
    }
    {   // ties at the cut across the tie scan's blocks. One base key k and its exact multiples 2k and k/2: a power of
        // two scales every rounding of the tree exactly, so the scores are 2s, s and s/2 to the bit. 200 high groups
        // (2k, at indices 3 mod 8 below 1,600), ties (k) at every index that is 0 mod 8, the rest low (k/2). The
        // budget leaves 312 places at the cut, so the last tie kept is the 312th, at index 2,488: in the third
        // 1,024-group block of k_qsa_select's scan, whose ranks need the two blocks' carry before it.
        enum { TG = 8304, TB = 512, NH = 200 };
        static const int cgs[] = { TG, 4000, 2600 };
        const int n = (int)(sizeof cgs / sizeof *cgs);
        batch b = new_batch("ties at the cut across scan blocks", 4, 128, TG, TB, n);
        float k[128];
        fill(b.q, 512, 1.0f);
        fill(k, 128, 1.0f);
        if (!(qsa_group_score(b.q, k, 4, 128) > 0.0f))   // every head's dot <= 0: -k makes them >= 0, some > 0
            for (int i = 0; i < 128; i++) k[i] = -k[i];
        for (int r = 1; r < n; r++) memcpy(b.q + (size_t)r * 512, b.q, 512 * sizeof(float));
        int high = 0, ties = 0;
        for (int g = 0; g < TG; g++) {
            float m = 0.5f;
            if (g % 8 == 3 && high < NH) { m = 2.0f; high++; }
            else if (g % 8 == 0) { m = 1.0f; ties++; }
            for (int i = 0; i < 128; i++) b.keys[(size_t)g * 128 + (size_t)i] = m * k[i];
        }
        const float s = qsa_group_score(b.q, k, 4, 128);
        if (!(s > 0.0f) || qsa_group_score(b.q, b.keys + 3 * 128, 4, 128) != 2.0f * s ||
            qsa_group_score(b.q, b.keys + 1 * 128, 4, 128) != 0.5f * s || high != NH || ties * 8 < TG) {
            printf("FAIL: ties at the cut across scan blocks: the scores do not scale exactly\n");
            n_fail++;
        }
        for (int r = 0; r < n; r++) b.cg[r] = cgs[r];   // every row: 200 above, more than 312 ties, the 312th at 2,488
        if (!run_batch(&b)) return 0;
        free_batch(&b);
    }
    {   // exact ties straddling the cut: three distinct keys, repeated (equal keys give bit-equal scores)
        batch b = new_batch("exact ties at the cut", 4, 128, 96, 8, 4);
        fill(b.q, (size_t)4 * 512, 1.0f);
        float base[3][128];
        for (int k = 0; k < 3; k++) for (int i = 0; i < 128; i++) base[k][i] = rnd_unit();
        for (int g = 0; g < 96; g++) memcpy(b.keys + (size_t)g * 128, base[(g * 7) % 3], sizeof base[0]);
        for (int r = 0; r < 4; r++) b.cg[r] = 20 + 25 * r;
        if (!run_batch(&b)) return 0;
        free_batch(&b);
    }
    {   // the zero plateau: positive queries, keys mostly negative, so most scores are exactly +0 at the cut
        batch b = new_batch("the zero plateau", 4, 128, 300, 32, 3);
        for (size_t i = 0; i < (size_t)3 * 512; i++) b.q[i] = 0.01f + fabsf(rnd_unit());
        for (int g = 0; g < 300; g++)
            for (int i = 0; i < 128; i++) {
                float v = 0.01f + fabsf(rnd_unit());
                b.keys[(size_t)g * 128 + (size_t)i] = (g % 37 == 5) ? v : -v;
            }
        for (int r = 0; r < 3; r++) b.cg[r] = 100 * (r + 1);
        if (!run_batch(&b)) return 0;
        free_batch(&b);
    }
    {   // a width with a tail past the last 32-wide step, and the toy's width (all tail)
        batch b = new_batch("width 40 (a tail)", 2, 40, 50, 4, 6);
        fill(b.q, (size_t)6 * 80, 3.0f);
        fill(b.keys, (size_t)50 * 40, 0.5f);
        for (int r = 0; r < 6; r++) b.cg[r] = 3 + 9 * r;
        if (!run_batch(&b)) return 0;
        free_batch(&b);
        batch t = new_batch("width 8 (the toy's)", 2, 8, 30, 2, 5);
        fill(t.q, (size_t)5 * 16, 2.0f);
        fill(t.keys, (size_t)30 * 8, 2.0f);
        for (int r = 0; r < 5; r++) t.cg[r] = 2 + 7 * r;
        if (!run_batch(&t)) return 0;
        free_batch(&t);
    }
    {   // the fault seam: a NaN and a negative score written between the kernels, on two sparse rows
        batch b = new_batch("faults: an injected NaN and a negative score", 4, 128, 40, 8, 4);
        fill(b.q, (size_t)4 * 512, 1.0f);
        fill(b.keys, (size_t)40 * 128, 1.0f);
        for (int r = 0; r < 4; r++) b.cg[r] = 40;
        uint32_t nan_bits = 0x7fc00001u;
        memcpy(&b.fault_val[0], &nan_bits, 4);
        b.fault_row[0] = 1; b.fault_g[0] = 17;
        b.fault_row[1] = 3; b.fault_g[1] = 2; b.fault_val[1] = -1.0f;
        if (!run_batch(&b)) return 0;
        free_batch(&b);
    }
    return 1;
}

static float *read_file(const char *path, size_t *n_floats) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *x = malloc((size_t)sz > 0 ? (size_t)sz : 1);
    if (!x || fread(x, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(x); return NULL; }
    fclose(f);
    *n_floats = (size_t)sz / 4;
    return x;
}

// --positions: (layer, position) pairs compared whatever --every says
static int *g_pos_l, *g_pos_p, g_n_pos_list;
static int read_positions(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "FAIL: --positions %s cannot be read\n", path); return 0; }
    int l, p, cap = 0;
    while (fscanf(f, "%d %d", &l, &p) == 2) {
        if (g_n_pos_list == cap) {
            cap = cap ? 2 * cap : 64;
            g_pos_l = realloc(g_pos_l, sizeof(int) * (size_t)cap);
            g_pos_p = realloc(g_pos_p, sizeof(int) * (size_t)cap);
            if (!g_pos_l || !g_pos_p) { fprintf(stderr, "FAIL: oom\n"); exit(1); }
        }
        g_pos_l[g_n_pos_list] = l;
        g_pos_p[g_n_pos_list++] = p;
    }
    int ok = feof(f) && g_n_pos_list > 0;
    fclose(f);
    if (!ok) fprintf(stderr, "FAIL: --positions %s: not a list of \"LAYER POSITION\" lines\n", path);
    return ok;
}

static int n_holes;

// The CPU's own inputs: a layer's traced sparse rows at every --every-th position and at its listed positions, in
// batches of 64 rows that share the layer's group keys (a row reads its first (p + 1) / ratio).
static int traced(const char *dir, int H, int D, int R, int gb, const char *layers, int every) {
    char list[256];
    snprintf(list, sizeof list, "%s", layers);
    const size_t HD = (size_t)H * (size_t)D;
    for (char *tok = strtok(list, ","); tok; tok = strtok(NULL, ",")) {
        int l = atoi(tok);
        char pq[4096], pk[4096], pi[4096], pg[4096], pc[4096];
        snprintf(pq, sizeof pq, "%s/q-%02d.f32", dir, l);
        snprintf(pk, sizeof pk, "%s/group-keys-%02d.f32", dir, l);
        snprintf(pi, sizeof pi, "%s/groups-%02d.i32", dir, l);
        snprintf(pg, sizeof pg, "%s/group-gap-%02d.f32", dir, l);
        snprintf(pc, sizeof pc, "%s/group-cut-%02d.f32", dir, l);
        size_t nq = 0, nk = 0, ni = 0, ng = 0, nc = 0;
        float *q = read_file(pq, &nq), *keys = read_file(pk, &nk);
        int32_t *ids = (int32_t *)read_file(pi, &ni);
        float *tgap = read_file(pg, &ng), *tcut = read_file(pc, &nc);
        const size_t np = q ? nq / HD : 0;
        if (!q || !keys || !ids || !tgap || !tcut || nq % HD || nk % (size_t)D || ni != np * (size_t)gb ||
            ng != np || nc != np) {
            printf("FAIL: traced layer %d: the trace's five files in %s cannot be read, or do not hold the same "
                   "whole rows\n", l, dir);
            n_fail++; free(q); free(keys); free(ids); free(tgap); free(tcut); continue;
        }
        const int n_pos = (int)np, G = (int)(nk / (size_t)D);
        uint8_t *listed = calloc((size_t)n_pos + 1, 1);
        if (!listed) { fprintf(stderr, "FAIL: oom\n"); exit(1); }
        int n_listed = 0;
        for (int i = 0; i < g_n_pos_list; i++) {
            if (g_pos_l[i] != l) continue;
            const int p = g_pos_p[i];
            if (p < 0 || p >= n_pos || (p + 1) / R <= gb) {
                printf("FAIL: traced layer %d: listed position %d is not a traced sparse row (%d positions)\n", l, p, n_pos);
                n_fail++;
                continue;
            }
            n_listed += !listed[p];
            listed[p] = 1;
        }
        int rows[64], k = 0, total = 0, holes = 0, short_keys = 0, first_short = -1, off_grid = 0;
        char name[128];
        snprintf(name, sizeof name, "traced layer %d", l);
        for (int p = 0; p <= n_pos; p++) {
            int flush = p == n_pos || k == 64;
            if (flush && k) {
                batch b = new_batch(name, H, D, G, gb, k);
                memcpy(b.keys, keys, sizeof(float) * (size_t)G * (size_t)D);
                int32_t *wi = malloc(sizeof(int32_t) * (size_t)k * (size_t)gb);
                float *wc = malloc(sizeof(float) * (size_t)k), *wg = malloc(sizeof(float) * (size_t)k);
                if (!wi || !wc || !wg) { fprintf(stderr, "FAIL: oom\n"); exit(1); }
                for (int i = 0; i < k; i++) {
                    memcpy(b.q + (size_t)i * HD, q + (size_t)rows[i] * HD, sizeof(float) * HD);
                    b.cg[i] = (rows[i] + 1) / R;
                    memcpy(wi + (size_t)i * (size_t)gb, ids + (size_t)rows[i] * (size_t)gb, sizeof(int32_t) * (size_t)gb);
                    wc[i] = tcut[rows[i]];
                    wg[i] = tgap[rows[i]];
                }
                b.want_ids = wi; b.want_cut = wc; b.want_gap = wg;
                if (!run_batch(&b)) return 0;
                free_batch(&b);
                free(wi); free(wc); free(wg);
                total += k;
                k = 0;
            }
            if (p == n_pos) break;
            int cg = (p + 1) / R;
            if (cg <= gb) continue;
            if (cg > G) {   // the keys file ends before this row's groups do: never a silent skip
                if (first_short < 0) first_short = p;
                short_keys++;
                continue;
            }
            if (p % every && !listed[p]) continue;
            static const uint8_t zero[4096 * 4];
            const uint8_t *qb = (const uint8_t *)(q + (size_t)p * HD);
            int hole = 1;
            for (size_t o = 0; o < HD * 4 && hole; o += sizeof zero) {
                size_t len = HD * 4 - o < sizeof zero ? HD * 4 - o : sizeof zero;
                hole = !memcmp(qb + o, zero, len);
            }
            if (hole) { holes++; continue; }
            off_grid += (p % every) != 0;
            rows[k++] = p;
        }
        if (short_keys) {
            printf("FAIL: traced layer %d: %d sparse rows need more group keys than the file's %d (first at position %d)\n",
                   l, short_keys, G, first_short);
            n_fail++;
        }
        if (!total) { printf("FAIL: traced layer %d: no row compared\n", l); n_fail++; }
        if (holes) {   // a row the trace did not write is a row the gate did not check
            printf("FAIL: traced layer %d: %d rows with an all-zero query (a hole in q-%02d.f32), not compared\n", l, holes, l);
            n_fail += holes;
        }
        n_holes += holes;
        printf("traced layer %d: %d sparse rows of %d positions compared (every %d; %d listed, %d of them off that grid)\n",
               l, total, n_pos, every, n_listed, off_grid);
        free(listed); free(q); free(keys); free(ids); free(tgap); free(tcut);
    }
    return 1;
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    const char *trace = NULL, *layers = "3", *positions = NULL;
    int H = 0, D = 0, R = 0, gb = 0, every = 1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(a, "--trace")) { trace = v; i++; }
        else if (!strcmp(a, "--heads")) { H = atoi(v); i++; }
        else if (!strcmp(a, "--dim")) { D = atoi(v); i++; }
        else if (!strcmp(a, "--ratio")) { R = atoi(v); i++; }
        else if (!strcmp(a, "--budget")) { gb = atoi(v); i++; }
        else if (!strcmp(a, "--layers")) { layers = v; i++; }
        else if (!strcmp(a, "--every")) { every = atoi(v) > 0 ? atoi(v) : 1; i++; }
        else if (!strcmp(a, "--positions")) { positions = v; i++; }
        else {
            fprintf(stderr, "usage: %s [--trace DIR --heads H --dim D --ratio R --budget GB --layers L,... [--every N] "
                            "[--positions FILE]]\n", argv[0]);
            return 2;
        }
    }
    if (trace && (H < 1 || D < 1 || R < 1 || gb < 1)) { fprintf(stderr, "--trace needs --heads, --dim, --ratio and --budget\n"); return 2; }
    if (positions && (!trace || !read_positions(positions))) {
        if (!trace) fprintf(stderr, "--positions needs --trace\n");
        return 2;
    }
    cu.lib = dl_open();
    if (!cu.lib) { printf("cuda qsa: skipped (no CUDA driver)\n"); return 0; }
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
    if (!cu.Init || !cu.DeviceGet || !cu.PrimaryCtxRetain || !cu.CtxSetCurrent || !cu.ModuleLoadData ||
        !cu.ModuleGetFunction || !cu.MemAlloc || !cu.MemFree || !cu.MemcpyHtoD || !cu.MemcpyDtoH ||
        !cu.LaunchKernel || !cu.CtxSynchronize) {
        printf("cuda qsa: skipped (driver API incomplete)\n");
        return 0;
    }
    if (cu.Init(0)) { printf("cuda qsa: skipped (cuInit failed: no usable device)\n"); return 0; }
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CUfunction scatter;
    if (!cu_ok(cu.DeviceGet(&dev, 0), "cuDeviceGet") || !cu_ok(cu.PrimaryCtxRetain(&ctx, dev), "retain") ||
        !cu_ok(cu.CtxSetCurrent(ctx), "set") || !cu_ok(cu.ModuleLoadData(&mod, k_ptx_src), "load PTX") ||
        !cu_ok(cu.ModuleGetFunction(&f_score, mod, "k_qsa_score"), "k_qsa_score") ||
        !cu_ok(cu.ModuleGetFunction(&f_select, mod, "k_qsa_select"), "k_qsa_select") ||
        !cu_ok(cu.ModuleGetFunction(&scatter, mod, "k_qsa_stage_scatter"), "k_qsa_stage_scatter"))
        return 1;
    const unsigned row_bytes[][2] = {{128, 128}, {68, 68}, {68, 36}, {36, 36}, {7, 3}, {6, 0}};
    for (size_t i = 0; i < sizeof(row_bytes) / sizeof(*row_bytes); i++)
        if (!scatter_case(scatter, row_bytes[i][0], row_bytes[i][1])) return 1;
    printf("cuda qsa: packed scatter matches all six raw K/V byte layouts\n");
    if (!generated()) return 1;
    if (trace && !traced(trace, H, D, R, gb, layers, every)) return 1;
    printf("cuda qsa: %d rows (%d sparse) compared bit for bit with qsa_select_row, %d failure(s) (%d of them a traced "
           "row the function does not reproduce, %d a traced row with an all-zero query)\n", n_rows_checked,
           n_sparse_checked, n_fail, n_unfaithful, n_holes);
    return n_fail ? 1 : 0;
}
