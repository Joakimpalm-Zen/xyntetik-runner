// R6.137: train_record_platform_json always emits well-formed JSON, whatever it is
// handed: glibc with a version, glibc without, unknown with or without. The writer
// emits this object every record; a bad string here is an invalid record.
//
// train_record_reason_names_c_library holds the one set of determinism reasons that
// name a C-library call, shared with train_determinism.
#include "train_record.h"
#include "json.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_json(const char *name, const char *libc, const char *version) {
    sbuf rec = {0};
    sb_lit(&rec, "{");
    train_record_platform_json(&rec, libc, version);
    sb_lit(&rec, "}");
    assert(!rec.failed);
    jv *j = json_parse(rec.s, rec.n);
    assert(j && j->type == J_OBJ);
    jv *plat = jv_get(j, "platform");
    assert(plat && plat->type == J_OBJ);
    const char *got_libc = jv_str(jv_get(plat, "libc"), NULL);
    assert(got_libc && !strcmp(got_libc, libc));
    jv *v = jv_get(plat, "libc_version");
    if (version && version[0]) {
        const char *got_version = jv_str(v, NULL);
        assert(got_version && !strcmp(got_version, version));
    } else {
        assert(!v || v->type == J_NULL);
    }
    jv_free(j);
    free(rec.s);
    printf("platform_json %s: ok\n", name);
}

int main(void) {
    check_json("glibc+version", "glibc", "2.43");
    check_json("glibc, no version", "glibc", "");
    check_json("unknown, no version", "unknown", "");
    check_json("unknown, version", "unknown", "2.43");

    // Version string that carries a quote, backslash and a control byte: escaped,
    // still valid JSON, still readable.
    check_json("version with escapes", "glibc", "2.43 \"quoted\" \\ x\x01");

    assert(train_record_reason_names_c_library("objective dpo: its loss calls the C library's double exp and log1p"));
    assert(train_record_reason_names_c_library("objective kl-to-teacher: its loss calls the C library's double exp and log"));
    assert(train_record_reason_names_c_library("recurrent layers: log1pf and erff outside pmath.h"));
    assert(!train_record_reason_names_c_library("not a T3 build: the dot products run in the ISA-native order"));
    assert(!train_record_reason_names_c_library("--train-gpu: products ran on the GPU"));
    assert(!train_record_reason_names_c_library("mixture of experts: no cross-ISA check"));
    assert(!train_record_reason_names_c_library(""));
    assert(!train_record_reason_names_c_library(NULL));

    printf("test_train_record: ok\n");
    return 0;
}
