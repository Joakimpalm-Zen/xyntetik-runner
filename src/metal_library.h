#ifndef RUNNER_METAL_LIBRARY_H
#define RUNNER_METAL_LIBRARY_H

#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>
#include "kernels_metal.h"
#include "kernels_metal_ink2.h"

// The Inkling library: kernels_ink2.metal (k_metal_ink2_src), compiled with MTLMathModeSafe, precise math functions and
// Metal 3.2. Its source opens with `#pragma METAL fp contract(off)`: Safe alone fuses a*b + c (measured on two Apple
// GPU generations), the pragma stops it. These options and the pragma are this library's ALONE: the main library
// (k_metal_src, compiled with options:nil in gpu_available and metal_open) is untouched, so no other model changes.
// control (TEST-ONLY, gpu_ink2_test_contract): the same source without its first line, the contraction check's control.
static const char INK2_PRAGMA[] = "#pragma METAL fp contract(off)\n";
static id<MTLLibrary> ink2_library(id<MTLDevice> dev, bool control, char *why, size_t why_cap) {
    if (@available(macOS 15.0, *)) {
        MTLCompileOptions *o = [[MTLCompileOptions alloc] init];
        o.mathMode = MTLMathModeSafe;
        o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        o.languageVersion = MTLLanguageVersion3_2;
        NSString *src = [NSString stringWithFormat:@"%s%s\n%s", control ? "" : INK2_PRAGMA,
                          k_metal_src, k_metal_ink2_src + strlen(INK2_PRAGMA)];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&err];
        [o release];
        if (!lib && why)
            snprintf(why, why_cap, "%s", err ? err.localizedDescription.UTF8String : "(no diagnostic)");
        return lib;
    }
    if (why) snprintf(why, why_cap, "the Inkling library's math mode needs macOS 15 or later");
    return nil;
}

#endif
