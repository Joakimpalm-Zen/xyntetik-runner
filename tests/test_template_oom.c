// Allocation-failure tests for the chat-template renderer.
//
// render_messages_with_tools reports SIZE_MAX when a family can detect an
// allocation failure, and otherwise returns the bytes it would have written.
// What the renderer must never do is turn a failure into a DIFFERENT PROMPT
// that looks fine: the family
// preambles are built in an sbuf and then formatted into the output with
// "%s", and an sbuf whose realloc failed carries a NULL pointer, which is
// undefined behavior and prints as the four characters "(null)" on the libcs
// where it does not crash. A model then reads "(null)" as its system prompt.
//
// json.c and template.c are compiled straight into this test with their
// allocators macro-substituted, the same technique as test_json_oom.c and
// test_tokenizer_oom.c; tokenizer.c/gguf.c/compat.c link normally, so their
// allocations are not counted.
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static long alloc_calls;   // allocations attempted since the last reset
static long alloc_live;    // outstanding blocks; must return to 0
static long fail_at = -1;  // index of the allocation to fail, -1 for none

static void *t_malloc(size_t n) {
    if (fail_at >= 0 && alloc_calls++ == fail_at) return NULL;
    if (fail_at < 0) alloc_calls++;
    void *p = malloc(n);
    if (p) alloc_live++;
    return p;
}

static void *t_calloc(size_t a, size_t b) {
    if (fail_at >= 0 && alloc_calls++ == fail_at) return NULL;
    if (fail_at < 0) alloc_calls++;
    void *p = calloc(a, b);
    if (p) alloc_live++;
    return p;
}

static void *t_realloc(void *p, size_t n) {
    if (fail_at >= 0 && alloc_calls++ == fail_at) return NULL;
    if (fail_at < 0) alloc_calls++;
    void *q = realloc(p, n);
    if (q && !p) alloc_live++;   // realloc(NULL, n) behaves as malloc
    return q;
}

static void t_free(void *p) {
    if (p) alloc_live--;
    free(p);
}

#define malloc  t_malloc
#define calloc  t_calloc
#define realloc t_realloc
#define free    t_free
#include "../src/json.c"
#include "../src/template.c"
#undef malloc
#undef calloc
#undef realloc
#undef free

// One declared tool, so the families that render declarations natively (muse's
// atem block, harmony's TypeScript namespace, gemma4's <|tool>) all have
// something to build an sbuf for.
static const char *const TOOLS_SRC =
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
    "\"description\":\"Look a city up\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"city\":{\"type\":\"string\",\"description\":\"City\"},"
    "\"days\":{\"type\":\"integer\"}},\"required\":[\"city\"]}}}]";

static const int FAMILIES[] = {
    TMPL_HARMONY, TMPL_MUSE, TMPL_GEMMA4, TMPL_GEMMA4_MAINLINE, TMPL_CHATML,
    TMPL_LLAMA2, TMPL_MISTRAL, TMPL_APERTUS, TMPL_ORNITH, TMPL_GRANITE,
    TMPL_LLAMA3, TMPL_GEMMA, TMPL_PHI3, TMPL_ZEPHYR,
};

static const chat_msg MSGS[] = {
    { .role = "system",    .content = "You are terse." },
    { .role = "user",      .content = "weather in Oslo?" },
    { .role = "assistant", .content = "checking" },
    { .role = "user",      .content = "and tomorrow?" },
};
#define N_MSGS ((int)(sizeof(MSGS) / sizeof(*MSGS)))

// A family that cannot propagate a failed optional builder may return a shorter
// prompt, but it must never contain the spelling of a NULL pointer, which is
// what a "%s" of a failed sbuf produces.
static void test_render_never_formats_a_failed_buffer(void) {
    char out[8192];
    for (size_t f = 0; f < sizeof(FAMILIES) / sizeof(*FAMILIES); f++) {
        // `tools` is parsed with allocation failure OFF: it stands in for a
        // request the server already accepted, and instrumenting its parse
        // would only re-test json.c.
        fail_at = -1;
        jv *tools = json_parse(TOOLS_SRC, strlen(TOOLS_SRC));
        assert(tools != NULL);

        alloc_calls = 0;
        size_t clean = render_messages_with_tools(FAMILIES[f], MSGS, N_MSGS,
                                                  true, THINK_DEFAULT, tools,
                                                  out, sizeof(out));
        long total = alloc_calls;
        assert(clean > 0 && clean < sizeof(out));
        assert(!strstr(out, "(null)"));

        for (long k = 0; k < total; k++) {
            fail_at = k;
            alloc_calls = 0;
            alloc_live = 0;
            memset(out, 0, sizeof(out));
            render_messages_with_tools(FAMILIES[f], MSGS, N_MSGS, true,
                                       THINK_DEFAULT, tools, out, sizeof(out));
            if (strstr(out, "(null)")) {
                fprintf(stderr, "template %s: failing allocation %ld of %ld "
                        "formatted a NULL buffer:\n%s\n",
                        template_name(FAMILIES[f]), k, total, out);
                abort();
            }
            if (alloc_live != 0) {
                fprintf(stderr, "template %s: failing allocation %ld of %ld: "
                        "%ld block(s) leaked\n",
                        template_name(FAMILIES[f]), k, total, alloc_live);
                abort();
            }
        }
        fail_at = -1;
        jv_free(tools);
    }
}

// The contract in full, over every family the build knows: with any one
// allocation failing, the render either reports the failure (SIZE_MAX) or
// returns the prompt it returns when nothing fails, byte for byte. A shorter
// prompt that reads fine (the tool declarations gone, a system text dropped)
// is a different question put to the model under a 200.
static void test_a_failed_allocation_is_reported_or_changes_nothing(void) {
    static char out[32768], want[32768];
    static const chat_msg WITH_CALLS[] = {
        { .role = "system",    .content = "You are terse. Reasoning effort: high." },
        { .role = "system",    .content = "Second system text." },
        { .role = "user",      .content = "weather in Oslo?" },
        { .role = "assistant", .content = "<think>\nlook it up\n</think>\n\nchecking" },
        { .role = "user",      .content = "and tomorrow?" },
    };
    int bad = 0;
    for (size_t f = 0; f < sizeof(TEMPLATE_NAMES) / sizeof(*TEMPLATE_NAMES); f++) {
        int tmpl = TEMPLATE_NAMES[f].tmpl;
        for (int with_tools = 0; with_tools < 2; with_tools++) {
            fail_at = -1;
            jv *tools = with_tools ? json_parse(TOOLS_SRC, strlen(TOOLS_SRC)) : NULL;
            // the families that take one leading system turn get one
            char role_err[512];
            bool one_sys = !template_roles_valid(tmpl, (const char *const[]){ "system", "system" },
                                                 2, false, role_err, sizeof role_err) ||
                           tmpl == TMPL_MISTRAL_SYS || tmpl == TMPL_MISTRAL_V15;
            const chat_msg *msgs = one_sys ? MSGS : WITH_CALLS;
            int n = one_sys ? N_MSGS : (int)(sizeof WITH_CALLS / sizeof *WITH_CALLS);
            alloc_calls = 0;
            size_t clean = render_messages_with_tools(tmpl, msgs, n, true, THINK_DEFAULT,
                                                      tools, want, sizeof want);
            long total = alloc_calls;
            assert(clean != SIZE_MAX && clean < sizeof want);
            for (long k = 0; k < total; k++) {
                fail_at = k;
                alloc_calls = 0;
                alloc_live = 0;
                memset(out, 0, sizeof out);
                size_t got = render_messages_with_tools(tmpl, msgs, n, true, THINK_DEFAULT,
                                                        tools, out, sizeof out);
                if (got != SIZE_MAX && (got != clean || strcmp(out, want))) {
                    fprintf(stderr, "template %s%s: failing allocation %ld of %ld returned "
                            "a different prompt (%zu bytes for %zu)\n",
                            template_name(tmpl), with_tools ? " with tools" : "", k, total,
                            got, clean);
                    bad++;
                    break;
                }
                assert(alloc_live == 0);
            }
            fail_at = -1;
            jv_free(tools);
        }
    }
    assert(bad == 0);
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    test_render_never_formats_a_failed_buffer();
    test_a_failed_allocation_is_reported_or_changes_nothing();
    fail_at = -1;
    puts("template allocation-failure tests ok");
    return 0;
}
