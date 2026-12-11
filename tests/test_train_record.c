// R6.137: train_record_platform_json always emits well-formed JSON, whatever it is
// handed: glibc with a version, glibc without, unknown with or without. The writer
// emits this object every record; a bad string here is an invalid record.
//
// The C-library reasons are one table keyed by train_clib_reason, shared with
// train_determinism; a recorded reason matches it by exact text.
//
// train_record_platform_cause takes the host's facts as parameters, so every
// combination of known and unknown identities is checked here on any host:
// "unknown" (or no platform) is not recorded, and a difference is inferred only
// when both identities (and, for the version, both versions) are known. Record
// text is escaped: a control or line-break byte never reaches the terminal.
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

// One verdict: parse the record, run it against the given host, check the
// verdict, that the line has (or lacks) a fragment, and that it carries no
// control byte whatever the record held.
static void check_cause(const char *name, const char *record_json, const char *host_libc,
                        const char *host_version, train_platform_verdict want, const char *want_in,
                        const char *want_absent) {
    jv *rec = json_parse(record_json, strlen(record_json));
    assert(rec && rec->type == J_OBJ);
    char line[TRAIN_PLATFORM_LINE_CAP];
    train_platform_verdict got = train_record_platform_cause(rec, host_libc, host_version, line, sizeof line);
    if (got != want || (want_in && !strstr(line, want_in)) || (want_absent && strstr(line, want_absent))) {
        fprintf(stderr, "platform_cause %s: verdict %d (want %d), line \"%s\"\n", name, got, want, line);
        assert(0);
    }
    for (const unsigned char *c = (const unsigned char *)line; *c; c++) assert(*c >= 0x20 && *c != 0x7f);
    if (want == TRAIN_PLATFORM_SAME) assert(line[0] == 0);
    jv_free(rec);
    printf("platform_cause %s: ok\n", name);
}

static void check_platform_cause(void) {
    const char *glibc239 = "{\"platform\":{\"libc\":\"glibc\",\"libc_version\":\"2.39\"},\"build\":{\"math\":\"libc\"}}";
    // Not recorded: no platform, or the record's C library is unknown.
    check_cause("no platform", "{\"build\":{\"math\":\"libc\"}}", "glibc", "2.43",
                TRAIN_PLATFORM_NOT_RECORDED, "not recorded", "this host");
    check_cause("record unknown", "{\"platform\":{\"libc\":\"unknown\"}}", "glibc", "2.43",
                TRAIN_PLATFORM_NOT_RECORDED, "not recorded", "differ");
    check_cause("both unknown", "{\"platform\":{\"libc\":\"unknown\"}}", "unknown", "",
                TRAIN_PLATFORM_NOT_RECORDED, "not recorded", NULL);
    // This host unknown: nothing is inferred, though the record knows its own.
    check_cause("host unknown", glibc239, "unknown", "",
                TRAIN_PLATFORM_NOT_RECORDED, "recorded glibc 2.39, this host not recorded", "need not");
    // A version missing on one side: the versions are not compared.
    check_cause("record without version", "{\"platform\":{\"libc\":\"glibc\"}}", "glibc", "2.43",
                TRAIN_PLATFORM_NOT_RECORDED, "one side records no version", "need not");
    check_cause("host without version", glibc239, "glibc", "",
                TRAIN_PLATFORM_NOT_RECORDED, "one side records no version", "need not");
    // Both known.
    check_cause("same", glibc239, "glibc", "2.39", TRAIN_PLATFORM_SAME, NULL, NULL);
    check_cause("version differs, libc math", glibc239, "glibc", "2.43", TRAIN_PLATFORM_DIFFERS,
                "recorded glibc 2.39, this host glibc 2.43; this build's math is the C library's", NULL);
    check_cause("library differs", "{\"platform\":{\"libc\":\"musl\",\"libc_version\":\"1.2.5\"},\"build\":{\"math\":\"libc\"}}",
                "glibc", "2.43", TRAIN_PLATFORM_DIFFERS, "recorded musl 1.2.5, this host glibc 2.43", NULL);
    // Portable math: the record's table reasons are quoted from the table; others are not.
    check_cause("portable with a C-library reason",
                "{\"platform\":{\"libc\":\"glibc\",\"libc_version\":\"2.39\"},\"build\":{\"math\":\"portable\"},"
                "\"determinism_reasons\":[\"mixture of experts: no cross-ISA check\","
                "\"recurrent layers: log1pf and erff outside pmath.h\"]}",
                "glibc", "2.43", TRAIN_PLATFORM_DIFFERS,
                "name C-library calls (recurrent layers: log1pf and erff outside pmath.h), so it can still matter",
                "mixture of experts");
    check_cause("portable without", "{\"platform\":{\"libc\":\"glibc\",\"libc_version\":\"2.39\"},\"build\":{\"math\":\"portable\"},"
                "\"determinism_reasons\":[\"objective dpo\"]}",
                "glibc", "2.43", TRAIN_PLATFORM_DIFFERS, "is not expected to matter", "can still matter");
    // Control and line-break bytes from the record are escaped, never printed raw.
    check_cause("control bytes in the record",
                "{\"platform\":{\"libc\":\"glibc\\n\",\"libc_version\":\"2.39\\r\\u001b[31m\\u007f\"},\"build\":{\"math\":\"libc\"}}",
                "glibc", "2.43", TRAIN_PLATFORM_DIFFERS,
                "recorded glibc%0A 2.39%0D%1B[31m%7F, this host glibc 2.43", NULL);
    // R10.34: a backslash prints as typed; a literal '%' escapes as %25, so a
    // record cannot spell the escape of a byte it does not hold
    check_cause("backslash in the record",
                "{\"platform\":{\"libc\":\"glibc\",\"libc_version\":\"2.39\\\\x0a\"},\"build\":{\"math\":\"libc\"}}",
                "glibc", "2.43", TRAIN_PLATFORM_DIFFERS, "recorded glibc 2.39\\x0a, this host", NULL);
    check_cause("percent in the record",
                "{\"platform\":{\"libc\":\"glibc\",\"libc_version\":\"2.39%0A\"},\"build\":{\"math\":\"libc\"}}",
                "glibc", "2.43", TRAIN_PLATFORM_DIFFERS, "recorded glibc 2.39%250A, this host", NULL);
    // A very long version is cut at a whole escape; the line stays terminated.
    char longrec[1200];
    char longver[700];
    memset(longver, 'v', sizeof longver - 1);
    longver[sizeof longver - 1] = 0;
    snprintf(longrec, sizeof longrec, "{\"platform\":{\"libc\":\"glibc\",\"libc_version\":\"%s\"},\"build\":{\"math\":\"libc\"}}", longver);
    check_cause("long version", longrec, "glibc", "2.43", TRAIN_PLATFORM_DIFFERS, "vvv..., this host glibc 2.43", NULL);

    // The longest line there is: libc and version past their caps, made of bytes that
    // escape to four, on both sides, in the portable branch quoting all three reasons.
    // It fits whole: the branch's last words are there and nothing is cut.
    char worst_libc[200], worst_ver[400], worst[2400], host_l[200], host_v[400];
    memset(worst_libc, 0, sizeof worst_libc);
    memset(worst_ver, 0, sizeof worst_ver);
    for (size_t i = 0; i < 6 * 30; i += 6) memcpy(worst_libc + i, "\\u0001", 6);
    for (size_t i = 0; i < 6 * 60; i += 6) memcpy(worst_ver + i, "\\u0002", 6);
    snprintf(worst, sizeof worst,
             "{\"platform\":{\"libc\":\"%s\",\"libc_version\":\"%s\"},\"build\":{\"math\":\"portable\"},"
             "\"determinism_reasons\":[\"%s\",\"%s\",\"%s\"]}",
             worst_libc, worst_ver, train_record_c_library_reason(TRAIN_CLIB_DPO),
             train_record_c_library_reason(TRAIN_CLIB_KL_TEACHER), train_record_c_library_reason(TRAIN_CLIB_RECURRENT));
    memset(host_l, 'h', 120); host_l[120] = 0;
    memset(host_v, 'w', 300); host_v[300] = 0;
    check_cause("worst-case length", worst, host_l, host_v, TRAIN_PLATFORM_DIFFERS,
                "outside pmath.h), so it can still matter", NULL);
    {   // the caps are marked, and the whole line fits: it ends with the branch's own words
        jv *r = json_parse(worst, strlen(worst));
        char l[TRAIN_PLATFORM_LINE_CAP];
        train_record_platform_cause(r, host_l, host_v, l, sizeof l);
        assert(strstr(l, "%01...") && strstr(l, "%02...") && strstr(l, "hhh...") && strstr(l, "www..."));
        size_t ln = strlen(l);
        assert(ln < sizeof l - 1 && !strcmp(l + ln - strlen("so it can still matter"), "so it can still matter"));
        printf("platform_cause worst-case line is %zu bytes of %zu\n", ln, sizeof l);
        jv_free(r);
    }
    // And a line that cannot fit a small buffer ends with "...", never a silent cut.
    jv *wrec = json_parse(worst, strlen(worst));
    char small[64];
    train_record_platform_cause(wrec, "glibc", "2.43", small, sizeof small);
    assert(strlen(small) == sizeof small - 1 && !strcmp(small + sizeof small - 4, "..."));
    jv_free(wrec);
    printf("platform_cause cut line ends with ...: ok\n");
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    check_json("glibc+version", "glibc", "2.43");
    check_json("glibc, no version", "glibc", "");
    check_json("unknown, no version", "unknown", "");
    check_json("unknown, version", "unknown", "2.43");

    // Version string that carries a quote, backslash and a control byte: escaped,
    // still valid JSON, still readable.
    check_json("version with escapes", "glibc", "2.43 \"quoted\" \\ x\x01");

    // The table: one entry per key, the strings records have always carried.
    assert(!strcmp(train_record_c_library_reason(TRAIN_CLIB_DPO),
                   "objective dpo: its loss calls the C library's double exp and log1p"));
    assert(!strcmp(train_record_c_library_reason(TRAIN_CLIB_KL_TEACHER),
                   "objective kl-to-teacher: its loss calls the C library's double exp and log"));
    assert(!strcmp(train_record_c_library_reason(TRAIN_CLIB_RECURRENT),
                   "recurrent layers: log1pf and erff outside pmath.h"));
    assert(train_record_c_library_reason(TRAIN_CLIB_COUNT) == NULL);
    for (int r = 0; r < TRAIN_CLIB_COUNT; r++)
        assert(train_record_reason_names_c_library(train_record_c_library_reason((train_clib_reason)r)));
    // Exact text only: a prefix or an altered reason is not an entry.
    assert(!train_record_reason_names_c_library("objective dpo"));
    assert(!train_record_reason_names_c_library("objective dpo: its loss calls the C library's double exp and log1p!"));
    assert(!train_record_reason_names_c_library("not a T3 build: the dot products run in the ISA-native order"));
    assert(!train_record_reason_names_c_library("--train-gpu: products ran on the GPU"));
    assert(!train_record_reason_names_c_library("mixture of experts: no cross-ISA check"));
    assert(!train_record_reason_names_c_library(""));
    assert(!train_record_reason_names_c_library(NULL));

    check_platform_cause();

    printf("test_train_record: ok\n");
    return 0;
}
