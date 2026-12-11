// Known-answer dequantization tests (KAT) against committed ggml reference
// vectors (tests/fixtures/quant-golden/ggml-b12642-dequant-kat.bin).
//
// No external library or binary is required at test time: the committed binary
// holds raw encoded blocks (zero scale, max finite scale, sign-pattern classes,
// first/last grid entries, subnormal/negative scales, and seeded random blocks)
// alongside the float32 outputs produced once by unmodified ggml-quants.c at
// llama.cpp b12642 (see tests/fixtures/quant-golden/README.md for provenance).
//
// Covers all 14 types exercised by the i-quant / K-quant / legacy-quant suites:
//   IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, IQ4_XS, IQ4_NL,
//   Q2_K, Q4_1, Q5_0, Q5_K, Q5_1.
#include "quants.h"
#include "fp16.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    return u;
}

static uint32_t ulp_dist(float a, float b) {
    uint32_t ua = f32_bits(a), ub = f32_bits(b);
    if (ua == ub) return 0;
    // treat +0.0 and -0.0 separately in bit mode; distance between them is 0 in value
    int32_t ia = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t ib = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    int64_t d = (int64_t)ia - (int64_t)ib;
    return (uint32_t)(d < 0 ? -d : d);
}

static int read_u32(FILE *f, uint32_t *out) {
    return fread(out, 4, 1, f) == 1;
}

static const char *kat_path(void) {
    const char *env = getenv("RUNNER_QUANT_KAT_PATH");
    return (env && *env) ? env : "tests/fixtures/quant-golden/ggml-b12642-dequant-kat.bin";
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    f16_init();

    const char *path = kat_path();
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "FAIL: cannot open %s\n", path);
        return 1;
    }

    char magic[8];
    uint32_t version = 0, n_types = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "RKAT0001", 8) != 0 ||
        !read_u32(f, &version) || version != 1u ||
        !read_u32(f, &n_types) || n_types != 14u) {
        fprintf(stderr, "FAIL: bad KAT header in %s\n", path);
        fclose(f);
        return 1;
    }

    int failures = 0;
    uint32_t total_blocks = 0, total_elems = 0;

    for (uint32_t ti = 0; ti < n_types; ti++) {
        uint32_t type = 0, block_elems = 0, block_bytes = 0;
        uint32_t n_blocks = 0, raw_bytes = 0, out_floats = 0;
        if (!read_u32(f, &type) || !read_u32(f, &block_elems) ||
            !read_u32(f, &block_bytes) || !read_u32(f, &n_blocks) ||
            !read_u32(f, &raw_bytes) || !read_u32(f, &out_floats)) {
            fprintf(stderr, "FAIL: truncated entry header %u\n", ti);
            fclose(f);
            return 1;
        }

        const char *name = ggml_type_name((int)type);
        if ((int)block_elems != ggml_block_size((int)type) ||
            (size_t)block_bytes != ggml_type_size((int)type) ||
            raw_bytes != n_blocks * block_bytes ||
            out_floats != n_blocks * block_elems) {
            fprintf(stderr, "FAIL: geometry mismatch for %s (type %u)\n", name, type);
            fclose(f);
            return 1;
        }

        uint8_t *raw = malloc(raw_bytes);
        float *want = malloc((size_t)out_floats * sizeof(float));
        float *got  = malloc((size_t)out_floats * sizeof(float));
        if (!raw || !want || !got) {
            fprintf(stderr, "FAIL: OOM\n");
            fclose(f);
            return 1;
        }
        if (fread(raw, 1, raw_bytes, f) != raw_bytes ||
            fread(want, sizeof(float), out_floats, f) != out_floats) {
            fprintf(stderr, "FAIL: truncated payload for %s\n", name);
            fclose(f);
            return 1;
        }

        dequant_row((int)type, raw, got, (int)out_floats);

        uint32_t bit_mismatches = 0, signed_zero_only = 0, max_ulp = 0;
        int first_bad = -1;
        for (uint32_t i = 0; i < out_floats; i++) {
            uint32_t ug = f32_bits(got[i]), uw = f32_bits(want[i]);
            if (ug != uw) {
                bit_mismatches++;
                if (first_bad < 0) first_bad = (int)i;
                if (((ug | uw) & 0x7fffffffu) == 0u) {
                    signed_zero_only++;
                } else {
                    uint32_t u = ulp_dist(got[i], want[i]);
                    if (u > max_ulp) max_ulp = u;
                }
            }
        }

        if (bit_mismatches > 0) {
            fprintf(stderr,
                    "FAIL %-8s: %u/%u bit mismatches (signed_zero_only=%u, max_ulp=%u) "
                    "first at block %u elem %u: got=%.9g (0x%08x) want=%.9g (0x%08x)\n",
                    name, bit_mismatches, out_floats, signed_zero_only, max_ulp,
                    (unsigned)first_bad / block_elems, (unsigned)first_bad % block_elems,
                    got[first_bad], f32_bits(got[first_bad]),
                    want[first_bad], f32_bits(want[first_bad]));
            failures++;
        } else {
            printf("  %-8s ok  (%u blocks, %4u elems, bit-exact)\n", name, n_blocks, out_floats);
        }

        total_blocks += n_blocks;
        total_elems  += out_floats;
        free(raw); free(want); free(got);
    }

    if (fgetc(f) != EOF) {
        fprintf(stderr, "FAIL: trailing bytes in %s\n", path);
        fclose(f);
        return 1;
    }
    fclose(f);

    if (failures > 0) {
        fprintf(stderr, "test-quant-kat: FAILED (%d/14 types mismatched)\n", failures);
        return 1;
    }
    printf("test-quant-kat: 14/14 types passed (%u blocks, %u elements)\n",
           total_blocks, total_elems);
    return 0;
}
