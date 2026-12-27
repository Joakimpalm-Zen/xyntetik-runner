// The Metal shader library must compile, and every kernel the backend looks
// up must exist in it.
//
// Why this is its own gate: a shader compile error is NOT loud in practice.
// gpu_init prints a line and returns false, the model runs on the CPU, and
// output stays correct — so a "CPU vs GPU" comparison run by hand silently
// compares the CPU path with itself and passes. That happened during the
// batched-prefill work: a kernel with mismatched position-attribute types
// stopped the whole library compiling, every run fell back, and an ad-hoc
// identity check reported success while the measured "speedup" was really
// just the CPU path. The Makefile smokes catch it (they grep stderr for
// "Metal backend"), but only if you run them.
//
// A missing FUNCTION is quieter still: mk_pipeline returns nil and the backend
// keeps going with that one pipeline unset, which for the tiled-GEMM kernels
// means silently falling back to the matvec path — a large performance
// regression with no wrong answer to trip any correctness gate.
//
// This test needs no model and no weights: compile the embedded source, then
// look up every name. Skips (not passes) when the machine has no Metal device.
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

#include "metal_library.h"

// The roster is READ OUT OF src/metal.m, not restated here.
//
// It used to be a hand-kept array carrying the comment "keep in step with it",
// and it had silently fallen five kernels behind: k_attn_coop and
// k_attn_chunk_coop (the cooperative decode attention PROMOTED to the default
// route on 2026-08-17), k_sigmoid_mul (muse-glimmer's attention output gate)
// and the two k_mvf_* fast matvecs were all looked up by mk_pipeline() and
// checked by nothing. A missing function is precisely the quiet failure this
// file exists to catch, so its roster cannot be a second copy of the backend's.
//
// Follow the literal lookups and kernel tables in metal.m. The training handle
// uses the Inkling library except for NemoChonk's nc_* products. Check all
// three libraries independently, including direct newFunctionWithName calls.
enum { MAX_KERNELS = 1024, NAME_CAP = 64, MIN_KERNELS = 50 };
enum library_kind { GENERAL, INKLING, NEMOCHONK, MPP };

static int scan_pipelines(const char *path, char names[][NAME_CAP], enum library_kind kinds[]) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char line[1024];
    int n = 0;
    bool table = false;
    enum library_kind kind = GENERAL;
    while (fgets(line, sizeof line, f)) {
        if (strstr(line, "TMVT_KERNELS[] = {") || strstr(line, "TMM_NEON_KERNELS[] = {")) {
            table = true;
            kind = INKLING;
        } else if (strstr(line, "MPP_MM_KERNELS[] = {") || strstr(line, "MPP_MM16_KERNELS[] = {") ||
                   strstr(line, "MPP_MM128_KERNELS[] = {") ||
                   strstr(line, "MPP_MOE_KERNELS[] = {") || strstr(line, "NC_MTL_FAST_K[")) {
            table = true;
            kind = MPP;
        } else if (strstr(line, "MV_KERNELS[] = {") || strstr(line, "MM_KERNELS[] = {") ||
                   strstr(line, "MVG_KERNELS[] = {") || strstr(line, "MOE_MV_KERNELS[] = {") ||
                   strstr(line, "MOE_GUA_KERNELS[] = {") || strstr(line, "MOE_MVG_KERNELS[] = {") ||
                   strstr(line, "MOE_GUAG_KERNELS[] = {") || strstr(line, "MOE_MVG_GRP_KERNELS[] = {") ||
                   strstr(line, "MOE_GUAG_GRP_KERNELS[] = {")) {
            table = true;
            kind = GENERAL;
        } else if (strstr(line, "NC_MTL_K[GPU_NC_K_COUNT] = {")) {
            table = true;
            kind = NEMOCHONK;
        }
        if (table && !strncmp(line, "};", 2)) table = false;
        const char *p = line;
        if (!table) {
            p = strstr(line, "mk_pipeline(");
            if (!p) p = strstr(line, "newFunctionWithName:");
            if (!p) continue;
            kind = strstr(p, "g->mpp_lib") ? MPP
                 : strstr(p, "h->lib") || strstr(p, "k_ink2_contract_probe") ? INKLING : GENERAL;
        }
        const char *prefix = table ? (kind == NEMOCHONK ? "\"nc_" : "\"k_") : "@\"";
        while ((p = strstr(p, prefix)) != NULL) {
            const char *name = p + (table ? 1 : 2);
            const char *end = strchr(name, '"');
            if (!end || end - name >= NAME_CAP || n == MAX_KERNELS) {
                fclose(f);
                return -1;
            }
            kinds[n] = !strncmp(name, "k_mpp_", 6) ? MPP
                     : !table && !strncmp(name, "nc_", 3) ? NEMOCHONK : kind;
            size_t len = (size_t)(end - name);
            memcpy(names[n], name, len);
            names[n][len] = 0;
            n++;
            p = end + 1;
        }
    }
    bool ok = !ferror(f);
    fclose(f);
    return ok ? n : -1;
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    const char *backend = argc > 1 ? argv[1] : "src/metal.m";
    static char kernels[MAX_KERNELS][NAME_CAP];
    static enum library_kind kinds[MAX_KERNELS];
    int n_kernels = scan_pipelines(backend, kernels, kinds);
    if (n_kernels < 0) {
        fprintf(stderr, "FAIL: cannot read %s — run this from the repo root, "
                "or pass the backend source as argv[1]\n", backend);
        return 1;
    }
    if (n_kernels < MIN_KERNELS) {
        fprintf(stderr, "FAIL: only %d mk_pipeline() lookups found in %s. The "
                "scan, not the backend, is what broke — a gate that checks "
                "nothing passes.\n", n_kernels, backend);
        return 1;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("metal shaders: skipped (no Metal device)\n");
            return 0;
        }

        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:
                                  [NSString stringWithUTF8String:k_metal_src]
                                              options:nil
                                                error:&err];
        if (!lib) {
            fprintf(stderr, "FAIL: the embedded Metal library does not compile."
                    "\n  Every run would fall back to the CPU, and any hand-run"
                    "\n  CPU-vs-GPU check would compare the CPU with itself.\n%s\n",
                    err ? err.localizedDescription.UTF8String : "(no diagnostic)");
            return 1;
        }

        id<MTLLibrary> hybrid = nil, nc = nil, mpp = nil;
        if (@available(macOS 15.0, *)) {
            char why[512] = "";
            hybrid = ink2_library(dev, false, why, sizeof why);
            if (hybrid) nc = nc_library(dev, why, sizeof why);
            if (!hybrid || !nc) {
                [hybrid release];
                fprintf(stderr, "FAIL: the strict Metal library does not compile: %s\n", why);
                [lib release];
                [dev release];
                return 1;
            }
            if (metal_device_supports_mpp(dev)) {
                mpp = mpp_library(dev, why, sizeof why);
                if (!mpp) {
                    fprintf(stderr, "FAIL: the Metal 4 MPP TensorOps library does not compile: %s\n", why);
                    [nc release];
                    [hybrid release];
                    [lib release];
                    [dev release];
                    return 1;
                }
            }
        }
        int missing = 0, skipped = 0;
        for (int i = 0; i < n_kernels; i++) {
            id<MTLLibrary> selected = kinds[i] == MPP ? mpp
                                    : kinds[i] == NEMOCHONK ? nc
                                    : kinds[i] == INKLING ? hybrid : lib;
            if (!selected) { skipped++; continue; }
            id<MTLFunction> fn = [selected newFunctionWithName:
                                      [NSString stringWithUTF8String:kernels[i]]];
            if (!fn) {
                fprintf(stderr, "FAIL: kernel %s is missing from the library "
                        "(mk_pipeline would return nil and the backend would "
                        "quietly run without it)\n", kernels[i]);
                missing++;
                continue;
            }
            // A function can exist and still fail to specialize (bad buffer
            // index, unsupported type); the backend hits that only at init.
            NSError *perr = nil;
            id<MTLComputePipelineState> p =
                [dev newComputePipelineStateWithFunction:fn error:&perr];
            if (!p) {
                fprintf(stderr, "FAIL: kernel %s compiles but has no pipeline: %s\n",
                        kernels[i],
                        perr ? perr.localizedDescription.UTF8String : "(no diagnostic)");
                missing++;
            }
            [p release];
            [fn release];
        }
        [mpp release];
        [nc release];
        [hybrid release];
        [lib release];
        [dev release];
        if (missing) return 1;
        printf("metal shaders: %d kernels present, %d skipped "
               "(roster read from %s)\n", n_kernels - skipped, skipped, backend);
    }
    return 0;
}
