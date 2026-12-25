#ifndef RUNNER_METAL_LIBRARY_H
#define RUNNER_METAL_LIBRARY_H

#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kernels_metal.h"
#include "kernels_metal_ink2.h"
#include "kernels_metal_nc.h"
#include "kernels_metal_mpp.h"

// Inkling and NemoChonk each have a separate library with precise functions.
// The main library keeps the default compiler options. Safe math alone still
// contracts a multiply and add, so both sources start with the pragma.
static const char INK2_PRAGMA[] = "#pragma METAL fp contract(off)\n";

static id<MTLLibrary> precise_library(id<MTLDevice> dev, NSString *src, const char *name,
                                     char *why, size_t why_cap) {
    if (@available(macOS 15.0, *)) {
        MTLCompileOptions *o = [[MTLCompileOptions alloc] init];
        o.mathMode = MTLMathModeSafe;
        o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        o.languageVersion = MTLLanguageVersion3_2;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&err];
        [o release];
        if (!lib && why)
            snprintf(why, why_cap, "%s", err ? err.localizedDescription.UTF8String : "(no diagnostic)");
        return lib;
    }
    if (why) snprintf(why, why_cap, "the %s library's math mode needs macOS 15 or later", name);
    return nil;
}

// NemoChonk's guarded binary32 operations (kernels_nc.metal, between its two markers), spliced as text into the
// Inkling library for its CPU-order DeltaNet heads (k_dn_recur_cpu): the same source, compiled once more, so
// tests/test_metal_softf64.m's checks of them stand for both libraries. nil when a marker is missing.
static const char NC_GUARDED_BEGIN[] = "// ---- guarded binary32 begin";
static const char NC_GUARDED_END[] = "// ---- guarded binary32 end";
static inline NSString *nc_guarded_src(void) {
    const char *b = strstr(k_metal_nc_src, NC_GUARDED_BEGIN), *e = b ? strstr(b, NC_GUARDED_END) : NULL;
    if (!b || !e) return nil;
    return [[[NSString alloc] initWithBytes:b length:(NSUInteger)(e - b) encoding:NSUTF8StringEncoding] autorelease];
}

// The Inkling contraction test also compiles a control without the pragma.
static inline id<MTLLibrary> ink2_library(id<MTLDevice> dev, bool control, char *why, size_t why_cap) {
    NSString *guarded = nc_guarded_src();
    if (!guarded) {
        if (why) snprintf(why, why_cap, "kernels_nc.metal has lost its guarded binary32 markers");
        return nil;
    }
    NSString *src = [NSString stringWithFormat:@"%s%s\n%@\n%s", control ? "" : INK2_PRAGMA,
                      k_metal_src, guarded, k_metal_ink2_src + strlen(INK2_PRAGMA)];
    return precise_library(dev, src, "Inkling", why, why_cap);
}

// Metal 4 MPP TensorOps library: compiled only on Apple10 / Apple M5+ GPUs supporting
// both MTLGPUFamilyApple10 (1010) and MTLGPUFamilyMetal4 (5002).
// RUNNER_TEST_METAL_NO_MPP=1 forces the Metal 3 fallback path (prior to Apple M5) for A/B tests.
static const char IQ_CODEBOOK_BEGIN[] = "// ---- iq codebook begin";
static const char IQ_CODEBOOK_END[]   = "// ---- iq codebook end";
static inline NSString *iq_codebook_src(void) {
    const char *b = strstr(k_metal_src, IQ_CODEBOOK_BEGIN);
    const char *e = b ? strstr(b, IQ_CODEBOOK_END) : NULL;
    if (!b || !e) return nil;
    return [[[NSString alloc] initWithBytes:b length:(NSUInteger)(e - b) encoding:NSUTF8StringEncoding] autorelease];
}

static inline id<MTLLibrary> nc_library(id<MTLDevice> dev, char *why, size_t why_cap) {
    if (strncmp(k_metal_nc_src, INK2_PRAGMA, strlen(INK2_PRAGMA)) != 0) {
        if (why) snprintf(why, why_cap, "kernels_nc.metal does not open with #pragma METAL fp contract(off)");
        return nil;
    }
    NSString *iq = iq_codebook_src();
    if (!iq) {
        if (why) snprintf(why, why_cap, "kernels.metal has lost its iq codebook markers");
        return nil;
    }
    const char *ns = strstr(k_metal_nc_src, "using namespace metal;\n");
    if (!ns) {
        if (why) snprintf(why, why_cap, "kernels_nc.metal has no metal namespace directive");
        return nil;
    }
    size_t head_len = (size_t)(ns - k_metal_nc_src) + strlen("using namespace metal;\n");
    NSString *head = [[[NSString alloc] initWithBytes:k_metal_nc_src length:head_len encoding:NSUTF8StringEncoding] autorelease];
    NSString *src = [NSString stringWithFormat:@"%@\n%@\n%s", head, iq, k_metal_nc_src + head_len];
    return precise_library(dev, src, "NemoChonk", why, why_cap);
}

static inline bool metal_device_supports_mpp(id<MTLDevice> dev) {
    if (!dev) return false;
    const char *no_mpp = getenv("RUNNER_TEST_METAL_NO_MPP");
    if (no_mpp && *no_mpp && strcmp(no_mpp, "0") != 0) return false;
    if (@available(macOS 15.0, *)) {
        return [dev supportsFamily:(MTLGPUFamily)1010] &&
               [dev supportsFamily:(MTLGPUFamily)5002];
    }
    return false;
}

static inline id<MTLLibrary> mpp_library(id<MTLDevice> dev, char *why, size_t why_cap) {
    if (!metal_device_supports_mpp(dev)) {
        if (why) snprintf(why, why_cap, "device does not support Metal 4 Apple10 MPP TensorOps");
        return nil;
    }
    NSString *iq = iq_codebook_src();
    if (!iq) {
        if (why) snprintf(why, why_cap, "kernels.metal has lost its iq codebook markers");
        return nil;
    }
    NSString *src = [NSString stringWithFormat:
        @"#include <metal_stdlib>\n"
         "#include <metal_tensor>\n"
         "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
         "using namespace metal;\n%@\n%s",
        iq, k_metal_mpp_src];
    if (@available(macOS 15.0, *)) {
        MTLCompileOptions *o = [[MTLCompileOptions alloc] init];
        o.languageVersion = (MTLLanguageVersion)(4 << 16);
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&err];
        [o release];
        if (!lib && why)
            snprintf(why, why_cap, "%s", err ? err.localizedDescription.UTF8String : "(no diagnostic)");
        return lib;
    }
    return nil;
}

#endif
