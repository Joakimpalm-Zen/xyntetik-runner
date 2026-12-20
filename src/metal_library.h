#ifndef RUNNER_METAL_LIBRARY_H
#define RUNNER_METAL_LIBRARY_H

#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>
#include "kernels_metal.h"
#include "kernels_metal_ink2.h"
#include "kernels_metal_nc.h"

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

static inline id<MTLLibrary> nc_library(id<MTLDevice> dev, char *why, size_t why_cap) {
    if (strncmp(k_metal_nc_src, INK2_PRAGMA, strlen(INK2_PRAGMA)) != 0) {
        if (why) snprintf(why, why_cap, "kernels_nc.metal does not open with #pragma METAL fp contract(off)");
        return nil;
    }
    return precise_library(dev, [NSString stringWithUTF8String:k_metal_nc_src], "NemoChonk", why, why_cap);
}

#endif
