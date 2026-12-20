// Allocation-failure sweep for the three inbound request translations.
//
// /v1/chat/completions, /v1/responses and /v1/messages each eat an untrusted,
// client-sized body and flatten it into chat turns before anything is
// generated. Runner runs near its memory limits on purpose (--reserve, multi-GB
// weights, hybrid splits), so a failed allocation on those paths is an ordinary
// condition, and there are only two answers this project accepts to one: refuse
// with a 5xx that says so, or succeed with the prompt the caller actually asked
// for. Never a 200 with a turn quietly missing, and never an error body
// assembled out of whatever was on the stack.
//
// server.c (handle_chat, message_text, render_prompt_alloc), api_responses.c
// and api_anthropic.c are all compiled INTO this test with the allocators
// macro-substituted, the way tests/test_json_oom.c does it; the routes are
// driven over a socketpair the way tests/test_tool_attribution.c does it, so
// the status code and message asserted here are the ones a caller would see.
#include "runner.h"
#include "json.h"
#include "http.h"
#include "server_int.h"
#include "completion.h"
#include "template.h"
#include "api.h"

#include <assert.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

// ------------------------------------------------------ injected allocator
//
// json.c comes along, because most of the memory these translations spend is
// spent through its `sbuf` builder and its `jv` tree -- a sweep that failed
// only the direct malloc/strdup calls would miss the paths that actually
// allocate. free() is deliberately NOT substituted: nothing here counts live
// blocks (tests/test_json_oom.c owns that half), so the shims hand back
// ordinary heap that ordinary free() releases.
//
// Injection is armed only for the duration of the route call, so building the
// request itself is never the thing that fails.

static long alloc_calls;
static long fail_at = -1;

static void *t_malloc(size_t n) {
    if (fail_at >= 0 && alloc_calls++ == fail_at) return NULL;
    if (fail_at < 0) alloc_calls++;
    return malloc(n);
}

static void *t_calloc(size_t a, size_t b) {
    if (fail_at >= 0 && alloc_calls++ == fail_at) return NULL;
    if (fail_at < 0) alloc_calls++;
    return calloc(a, b);
}

static void *t_realloc(void *p, size_t n) {
    if (fail_at >= 0 && alloc_calls++ == fail_at) return NULL;
    if (fail_at < 0) alloc_calls++;
    return realloc(p, n);
}

static char *t_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = t_malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

#define malloc  t_malloc
#define calloc  t_calloc
#define realloc t_realloc
#define strdup  t_strdup
#include "../src/json.c"
#include "../src/server.c"
#include "../src/api_responses.c"
#include "../src/api_anthropic.c"
#undef malloc
#undef calloc
#undef realloc
#undef strdup

// ------------------------------------------------------ captured generation

static int po_fail = 0;

static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); po_fail = 1; }
}

static char *po_prompt;

void run_completion(slot_t *s, sock_t fd, const char *prompt, int api,
                    jv *req, const tool_envelope *env, const render_state *rs) {
    (void)s; (void)fd; (void)api; (void)req; (void)env; (void)rs;
    free(po_prompt);
    po_prompt = prompt ? strdup(prompt) : NULL;
}

// completion.c's request readers, stubbed: the fields they read are absent
// from the bodies below, so the defaults are the whole behaviour.
bool absent(const jv *v) { return !v || v->type == J_NULL; }
// /metrics asks for the exact-repeat counts (R3.66); the counter is off here
bool completion_repeat_stats(unsigned long long *hashed, unsigned long long *repeats,
                             unsigned long long *cacheable) {
    *hashed = *repeats = *cacheable = 0;
    return false;
}

bool request_bool(jv *req, const char *key, bool dflt, bool *out) {
    jv *v = jv_get(req, key);
    if (absent(v)) { *out = dflt; return true; }
    if (v->type != J_BOOL) return false;
    *out = v->b;
    return true;
}

bool request_keep_alive(jv *req, bool *present, int *seconds) {
    (void)req; (void)seconds;
    *present = false;
    return true;
}

jv *request_schema(jv *req) { (void)req; return NULL; }

void server_record_work(const work_record *w) { (void)w; }

void server_work_totals(work_totals *out) {
    if (out) memset(out, 0, sizeof(*out));
}

// ------------------------------------------------------------------ fixture

static int  po_status;
static char po_message[1024];

// Markers every prompt must carry. A turn that goes missing under an injected
// failure is the silent success this project refuses, so it is checked on the
// prompt rather than inferred from a status code.
#define SYS_MARK "SYSTEMMARKERZQ"
#define USR_MARK "USERMARKERZQ"
#define RES_MARK "RESULTMARKERZQ"

// The failure to inject on the NEXT route call, -1 for none. po_run arms it
// after the request has been parsed and disarms it before the reply is read.
static long po_arm = -1;

static void po_run(void (*route)(slot_t *, sock_t, jv *), int tmpl,
                   const char *body) {
    free(po_prompt);
    po_prompt = NULL;
    po_status = 0;
    po_message[0] = 0;

    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        ck(0, "socketpair");
        return;
    }
    jv *req = json_parse(body, strlen(body));
    assert(req);
    slot_t s = {0};
    s.tmpl = tmpl;
    fail_at = po_arm;
    alloc_calls = 0;
    route(&s, (sock_t)sv[0], req);
    long used = alloc_calls;
    fail_at = -1;
    if (po_arm < 0) alloc_calls = used;
    jv_free(req);

    shutdown(sv[0], SHUT_WR);
    static char buf[16384];
    size_t got = 0;
    for (;;) {
        ssize_t r = recv(sv[1], buf + got, sizeof(buf) - 1 - got, 0);
        if (r <= 0) break;
        got += (size_t)r;
        if (got >= sizeof(buf) - 1) break;
    }
    buf[got] = 0;
    close(sv[0]);
    close(sv[1]);
    if (!strncmp(buf, "HTTP/1.1 ", 9)) po_status = atoi(buf + 9);
    const char *m = strstr(buf, "\"message\":\"");
    if (m) {
        m += 11;
        size_t n = 0;
        while (*m && *m != '"' && n < sizeof(po_message) - 1) {
            if (*m == '\\' && m[1]) m++;
            po_message[n++] = *m++;
        }
        po_message[n] = 0;
    }
}

// One injected failure, checked against the only two acceptable outcomes.
static void check_one(const char *label, long k, long total) {
    char what[256];
    if (po_prompt) {
        const char *missing = !strstr(po_prompt, SYS_MARK) ? SYS_MARK
                            : !strstr(po_prompt, USR_MARK) ? USR_MARK
                            : !strstr(po_prompt, RES_MARK) ? RES_MARK : NULL;
        if (missing) {
            snprintf(what, sizeof what,
                     "%s: allocation %ld of %ld answered 200 with %s missing "
                     "from the prompt", label, k, total, missing);
            ck(0, what);
            fprintf(stderr, "    prompt: %s\n", po_prompt);
        }
        return;
    }
    snprintf(what, sizeof what,
             "%s: allocation %ld of %ld refused rather than dropped",
             label, k, total);
    ck(po_status != 0, what);
    if (!po_status) return;
    // The refusal is a message this codebase chose, not whatever the stack
    // happened to hold: printable, and terminated inside the buffer.
    for (const char *p = po_message; *p; p++) {
        if (isprint((unsigned char)*p)) continue;
        snprintf(what, sizeof what,
                 "%s: allocation %ld of %ld: message is not printable text",
                 label, k, total);
        ck(0, what);
        break;
    }
    // An allocation failure is the server's problem. A refusal that SAYS it ran
    // out of memory and stamps 400 invalid_request_error on it tells the caller
    // to fix a request that was never wrong.
    if (strstr(po_message, "out of memory")) {
        snprintf(what, sizeof what,
                 "%s: allocation %ld of %ld answered %d for \"%.60s\", "
                 "wanted a 5xx", label, k, total, po_status, po_message);
        ck(po_status >= 500, what);
    }
}

static void sweep_exact_as(const char *label, void (*route)(slot_t *, sock_t, jv *),
                           int tmpl, const char *body, const char *want, const char *shun) {
    char what[192];
    po_arm = -1;
    po_run(route, tmpl, body);
    snprintf(what, sizeof what, "%s: a clean request builds a prompt", label);
    ck(po_prompt != NULL, what);
    if (!po_prompt) {
        fprintf(stderr, "    status %d: %s\n", po_status, po_message);
        return;
    }
    snprintf(what, sizeof what, "%s: the clean prompt carries every turn",
             label);
    ck(strstr(po_prompt, SYS_MARK) && strstr(po_prompt, USR_MARK) &&
       strstr(po_prompt, RES_MARK), what);
    // A surviving turn can still lose one parameter or a tool declaration.
    if (want) ck(strstr(po_prompt, want) && (!shun || !strstr(po_prompt, shun)), label);
    char *reference = (want || tmpl == TMPL_MUSE15) ? strdup(po_prompt) : NULL;
    if (want) ck(reference != NULL, "reference prompt copied");
    if (!want && tmpl == TMPL_MUSE15) {
        const char *key = strstr(body, "docs") ? "path" : "hour";
        ck(reference && strstr(reference, key), "muse15 call arguments");
    }
    long total = alloc_calls;
    snprintf(what, sizeof what, "%s: the sweep has allocations to fail", label);
    ck(total > 0, what);

    for (long k = 0; k < total; k++) {
        po_arm = k;
        po_run(route, tmpl, body);
        check_one(label, k, total);
        if (reference && po_prompt && strcmp(reference, po_prompt)) {
            snprintf(what, sizeof what, "%s: allocation %ld changed the rendered prompt", label, k);
            ck(0, what);
        }
    }
    free(reference);
    po_arm = -1;
    fprintf(stderr, "%s: %ld allocations swept\n", label, total);
}

// ------------------------------------------------------------ request bodies

static const char CHAT_BODY[] =
    "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
    "{\"role\":\"system\",\"content\":\"" SYS_MARK "\"},"
    "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\""
        USR_MARK "\"}]},"
    "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"c1\","
    "\"type\":\"function\",\"function\":{\"name\":\"get_time\","
    "\"arguments\":\"{\\\"hour\\\":17}\"}}]},"
    "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\""
        RES_MARK "\"}],"
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_time\","
    "\"parameters\":{\"type\":\"object\"}}}]}";

static const char RESP_BODY[] =
    "{\"model\":\"m\",\"instructions\":\"" SYS_MARK "\",\"input\":["
    "{\"type\":\"message\",\"role\":\"user\",\"content\":"
    "[{\"type\":\"input_text\",\"text\":\"" USR_MARK "\"}]},"
    "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"get_time\","
    "\"arguments\":\"{\\\"hour\\\":17}\"},"
    "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":\""
        RES_MARK "\"}],"
    "\"tools\":[{\"type\":\"function\",\"name\":\"get_time\","
    "\"parameters\":{\"type\":\"object\"}}]}";

static const char MSG_BODY[] =
    "{\"model\":\"m\",\"max_tokens\":16,"
    "\"system\":\"" SYS_MARK "\","
    "\"messages\":["
    "{\"role\":\"user\",\"content\":\"" USR_MARK "\"},"
    "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\","
    "\"id\":\"toolu_1\",\"name\":\"get_time\",\"input\":{\"hour\":17}}]},"
    "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
    "\"tool_use_id\":\"toolu_1\",\"content\":\"" RES_MARK "\"}]}],"
    "\"tools\":[{\"name\":\"get_time\",\"input_schema\":{\"type\":\"object\"}}]}";

// A thinking block on a replayed call, on Messages: for the families whose thought replay reads the conversation's
// positions the turn comes from the chat surface's renderer over the validated conversation (anth_chat_turn,
// chat_replay_positions), whose allocations are swept with the rest. The call follows the last query, so the
// clean prompt carries the thought.
#define THK_MARK "THOUGHT-7d1e"
static const char MSG_THINK_BODY[] =
    "{\"model\":\"m\",\"max_tokens\":16,"
    "\"system\":\"" SYS_MARK "\","
    "\"messages\":["
    "{\"role\":\"user\",\"content\":\"" USR_MARK "\"},"
    "{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"" THK_MARK "\","
    "\"signature\":\"s\"},{\"type\":\"tool_use\","
    "\"id\":\"toolu_1\",\"name\":\"get_time\",\"input\":{\"hour\":17}}]},"
    "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
    "\"tool_use_id\":\"toolu_1\",\"content\":\"" RES_MARK "\"}]}],"
    "\"tools\":[{\"name\":\"get_time\",\"input_schema\":{\"type\":\"object\"}}]}";

// and on chat: reasoning_content on the call
static const char Q4_ORDER_BODY[] =
    "{\"messages\":[{\"role\":\"system\",\"content\":\"" SYS_MARK "\"},"
    "{\"role\":\"user\",\"content\":\"" USR_MARK "\"},"
    "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"arguments\":\"{}\"}},"
    "{\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"arguments\":\"{}\"}}]},"
    "{\"role\":\"tool\",\"tool_call_id\":\"c2\",\"content\":\"second-result\"},"
    "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"" RES_MARK "\"}]}";

static const char CHAT_THINK_BODY[] =
    "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
    "{\"role\":\"system\",\"content\":\"" SYS_MARK "\"},"
    "{\"role\":\"user\",\"content\":\"" USR_MARK "\"},"
    "{\"role\":\"assistant\",\"content\":\"\",\"reasoning_content\":\"" THK_MARK "\","
    "\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":"
    "{\"name\":\"get_time\",\"arguments\":\"{\\\"hour\\\":17}\"}}]},"
    "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"" RES_MARK "\"}],"
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_time\","
    "\"parameters\":{\"type\":\"object\"}}}]}";

// The same on Responses: a reasoning item replayed before its call
static const char RESP_THINK_BODY[] =
    "{\"model\":\"m\",\"instructions\":\"" SYS_MARK "\",\"input\":["
    "{\"type\":\"message\",\"role\":\"user\",\"content\":"
    "[{\"type\":\"input_text\",\"text\":\"" USR_MARK "\"}]},"
    "{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"" THK_MARK "\"}]},"
    "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"get_time\","
    "\"arguments\":\"{\\\"hour\\\":17}\"},"
    "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":\"" RES_MARK "\"}],"
    "\"tools\":[{\"type\":\"function\",\"name\":\"get_time\","
    "\"parameters\":{\"type\":\"object\"}}]}";

// Muse-Glimmer-1.5 namespaces: a call to a namespace member and one to a plain function whose own name has a dot,
// each answered, replayed through both surfaces. The parameters are bare objects, so the atem constrainability check
// allocates nothing and every failure swept lands on the namespace paths.
static const char M15_CHAT_BODY[] =
    "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
    "{\"role\":\"system\",\"content\":\"" SYS_MARK "\"},"
    "{\"role\":\"user\",\"content\":\"" USR_MARK "\"},"
    "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":"
    "{\"name\":\"docs.read\",\"arguments\":\"{\\\"path\\\":\\\"a\\\"}\"}}]},"
    "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"" RES_MARK "\"},"
    "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"c2\",\"type\":\"function\",\"function\":"
    "{\"name\":\"files.read\",\"arguments\":\"{}\"}}]},"
    "{\"role\":\"tool\",\"tool_call_id\":\"c2\",\"content\":\"ok\"}],"
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"files.read\",\"parameters\":"
    "{\"type\":\"object\"}}},{\"type\":\"namespace\",\"name\":\"docs\",\"tools\":[{\"type\":"
    "\"function\",\"function\":{\"name\":\"read\",\"parameters\":{\"type\":\"object\"}}}]}]}";

static const char M15_RESP_BODY[] =
    "{\"model\":\"m\",\"instructions\":\"" SYS_MARK "\",\"input\":["
    "{\"type\":\"message\",\"role\":\"user\",\"content\":"
    "[{\"type\":\"input_text\",\"text\":\"" USR_MARK "\"}]},"
    "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"read\",\"namespace\":\"docs\","
    "\"arguments\":\"{\\\"path\\\":\\\"a\\\"}\"},"
    "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":\"" RES_MARK "\"},"
    "{\"type\":\"function_call\",\"call_id\":\"c2\",\"name\":\"files.read\",\"arguments\":\"{}\"},"
    "{\"type\":\"function_call_output\",\"call_id\":\"c2\",\"output\":\"ok\"}],"
    "\"tools\":[{\"type\":\"function\",\"name\":\"files.read\",\"parameters\":{\"type\":\"object\"}},"
    "{\"type\":\"namespace\",\"name\":\"docs\",\"tools\":[{\"type\":\"function\",\"name\":\"read\","
    "\"parameters\":{\"type\":\"object\"}}]}]}";

static void sweep(const char *label, void (*route)(slot_t *, sock_t, jv *),
                  int tmpl, const char *body) {
    sweep_exact_as(label, route, tmpl, body, NULL, NULL);
}

// Muse's native atem protocol is chosen per request by schema_atem_constrainable: a tool whose parameters the raw
// form cannot spell takes the generic JSON envelope instead. An allocation failure inside that check is not such a
// tool. These tools have properties, so the check allocates; the control's parameter name carries a '"', which
// atem cannot write, so it takes the generic envelope with or without a failure. (The replayed call is written in
// the family's own call syntax either way, so only the generic teaching text tells the two protocols apart.)
#define ATEM_TOOL_PROPS "{\"type\":\"object\",\"properties\":{\"zone\":{\"type\":\"string\"}}}"
#define ATEM_TOOL_QUOTE "{\"type\":\"object\",\"properties\":{\"a\\\"b\":{\"type\":\"string\"}}}"
// the same parameter behind a local $ref: the check resolves it first (schema_resolve_tool_refs), whose failures
// name the tool
#define ATEM_TOOL_REFS "{\"type\":\"object\",\"properties\":{\"zone\":{\"$ref\":\"#/$defs/z\"}}," \
                       "\"$defs\":{\"z\":{\"type\":\"string\"}}}"
#define GENERIC_MARK "Reply with exactly one JSON object"
#define ATEM_MARK "<atem:function_calls>"

#define ATEM_CHAT_BODY(params) \
    "{\"model\":\"m\",\"max_tokens\":16,\"messages\":[" \
    "{\"role\":\"system\",\"content\":\"" SYS_MARK "\"}," \
    "{\"role\":\"user\",\"content\":\"" USR_MARK "\"}," \
    "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":" \
    "{\"name\":\"get_time\",\"arguments\":\"{}\"}}]}," \
    "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"" RES_MARK "\"}]," \
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":" params "}}]}"
#define ATEM_RESP_BODY(params) \
    "{\"model\":\"m\",\"instructions\":\"" SYS_MARK "\",\"input\":[" \
    "{\"type\":\"message\",\"role\":\"user\",\"content\":\"" USR_MARK "\"}," \
    "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"get_time\",\"arguments\":\"{}\"}," \
    "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":\"" RES_MARK "\"}]," \
    "\"tools\":[{\"type\":\"function\",\"name\":\"get_time\",\"parameters\":" params "}]}"
#define ATEM_MSG_BODY(params) \
    "{\"model\":\"m\",\"max_tokens\":16,\"system\":\"" SYS_MARK "\",\"messages\":[" \
    "{\"role\":\"user\",\"content\":\"" USR_MARK "\"}," \
    "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"get_time\"," \
    "\"input\":{}}]}," \
    "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_1\",\"content\":\"" \
    RES_MARK "\"}]}]," \
    "\"tools\":[{\"name\":\"get_time\",\"input_schema\":" params "}]}"

static void atem_choice_sweeps(const char *family, int tmpl) {
    static const struct { const char *surface; void (*route)(slot_t *, sock_t, jv *); const char *native, *quote; }
    S[] = {
        { "chat",      handle_chat,      ATEM_CHAT_BODY(ATEM_TOOL_PROPS), ATEM_CHAT_BODY(ATEM_TOOL_QUOTE) },
        { "responses", handle_responses, ATEM_RESP_BODY(ATEM_TOOL_PROPS), ATEM_RESP_BODY(ATEM_TOOL_QUOTE) },
        { "messages",  handle_messages,  ATEM_MSG_BODY(ATEM_TOOL_PROPS),  ATEM_MSG_BODY(ATEM_TOOL_QUOTE) },
    };
    char label[96];
    for (size_t i = 0; i < sizeof S / sizeof *S; i++) {
        snprintf(label, sizeof label, "%s/%s atem tools", S[i].surface, family);
        sweep_exact_as(label, S[i].route, tmpl, S[i].native, ATEM_MARK, GENERIC_MARK);
        snprintf(label, sizeof label, "%s/%s unspellable tool (control)", S[i].surface, family);
        sweep_exact_as(label, S[i].route, tmpl, S[i].quote, GENERIC_MARK, NULL);
    }
    snprintf(label, sizeof label, "chat/%s atem tools behind a $ref", family);
    sweep_exact_as(label, handle_chat, tmpl, ATEM_CHAT_BODY(ATEM_TOOL_REFS), ATEM_MARK, GENERIC_MARK);
}

// Gemma4's native call syntax and the function-XML families' (Qwen 3.8 here) are chosen per request the same way,
// by schema_gemma4_constrainable and schema_qwen_xml_constrainable (the XML check runs for a required or named
// choice only). A failed allocation in either check is not a tool the syntax cannot spell. The controls are each
// family's documented fallback: a key with ':' that gemma4's bare keys cannot carry, and a string with maxLength,
// which the XML grammar's raw value cannot enforce. No call is replayed, so every difference is the protocol's.
#define PC_TOOL_FALLBACK_G4  "{\"type\":\"object\",\"properties\":{\"og:image\":{\"type\":\"string\"}}}"
#define PC_TOOL_FALLBACK_XML "{\"type\":\"object\",\"properties\":{\"zone\":{\"type\":\"string\",\"maxLength\":8}}}"
#define PC_CHAT(choice, params) \
    "{\"model\":\"m\",\"max_tokens\":16," choice "\"messages\":[" \
    "{\"role\":\"system\",\"content\":\"" SYS_MARK "\"}," \
    "{\"role\":\"user\",\"content\":\"" USR_MARK " " RES_MARK "\"}]," \
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":" params "}}]}"
#define PC_RESP(choice, params) \
    "{\"model\":\"m\"," choice "\"instructions\":\"" SYS_MARK "\",\"input\":[" \
    "{\"type\":\"message\",\"role\":\"user\",\"content\":\"" USR_MARK " " RES_MARK "\"}]," \
    "\"tools\":[{\"type\":\"function\",\"name\":\"get_time\",\"parameters\":" params "}]}"
#define PC_MSG(choice, params) \
    "{\"model\":\"m\",\"max_tokens\":16," choice "\"system\":\"" SYS_MARK "\",\"messages\":[" \
    "{\"role\":\"user\",\"content\":\"" USR_MARK " " RES_MARK "\"}]," \
    "\"tools\":[{\"name\":\"get_time\",\"input_schema\":" params "}]}"
#define PC_REQ_OPENAI "\"tool_choice\":\"required\","
#define PC_REQ_ANTH   "\"tool_choice\":{\"type\":\"any\"},"
#define PC_SURFACES(choice_oa, choice_an, params) \
    { { "chat", handle_chat, PC_CHAT(choice_oa, params) }, \
      { "responses", handle_responses, PC_RESP(choice_oa, params) }, \
      { "messages", handle_messages, PC_MSG(choice_an, params) } }

typedef struct { const char *surface; void (*route)(slot_t *, sock_t, jv *); const char *body; } pc_case;

// `mark` is text only the family's native declarations write (and so the exact comparison's reference)
static void pc_sweeps(const char *family, int tmpl, const char *choice, const char *mark, const pc_case native[3],
                      const pc_case fallback[3]) {
    char label[128];
    for (int i = 0; i < 3; i++) {
        snprintf(label, sizeof label, "%s/%s %s native tools", native[i].surface, family, choice);
        sweep_exact_as(label, native[i].route, tmpl, native[i].body, mark, GENERIC_MARK);
        if (!fallback) continue;
        snprintf(label, sizeof label, "%s/%s %s fallback tool (control)", fallback[i].surface, family, choice);
        sweep_exact_as(label, fallback[i].route, tmpl, fallback[i].body, GENERIC_MARK, mark);
    }
}

// Inkling 2's native protocol is chosen the same way (schema_inkling2_constrainable), on chat: its other surfaces
// refuse its structured history outright. Its documented fallback is a tool name with one of its syntax's delimiters.
#define INK_BAD_CHAT(choice) \
    "{\"model\":\"m\",\"max_tokens\":16," choice "\"messages\":[" \
    "{\"role\":\"system\",\"content\":\"" SYS_MARK "\"}," \
    "{\"role\":\"user\",\"content\":\"" USR_MARK " " RES_MARK "\"}]," \
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"bad<name\",\"parameters\":" \
    ATEM_TOOL_PROPS "}}]}"

static void inkling2_choice_sweeps(void) {
    static const char INK_MARK[] = "tool_declare";
    sweep_exact_as("chat/inkling2 auto native tools", handle_chat, TMPL_INKLING2, PC_CHAT("", ATEM_TOOL_PROPS),
                   INK_MARK, GENERIC_MARK);
    sweep_exact_as("chat/inkling2 auto fallback tool (control)", handle_chat, TMPL_INKLING2, INK_BAD_CHAT(""),
                   GENERIC_MARK, INK_MARK);
    sweep_exact_as("chat/inkling2 required native tools", handle_chat, TMPL_INKLING2,
                   PC_CHAT(PC_REQ_OPENAI, ATEM_TOOL_PROPS), INK_MARK, GENERIC_MARK);
    sweep_exact_as("chat/inkling2 required fallback tool (control)", handle_chat, TMPL_INKLING2,
                   INK_BAD_CHAT(PC_REQ_OPENAI), GENERIC_MARK, INK_MARK);
    sweep_exact_as("chat/inkling2 auto native tools behind a $ref", handle_chat, TMPL_INKLING2,
                   PC_CHAT("", ATEM_TOOL_REFS), INK_MARK, GENERIC_MARK);
}

static void protocol_choice_sweeps(void) {
    // A named choice passes a filter to the XML compiler. It must not change the failure decision.
    static const pc_case named[3] = {
        { "chat", handle_chat, PC_CHAT(
            "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_time\"}},", ATEM_TOOL_PROPS) },
        { "responses", handle_responses, PC_RESP(
            "\"tool_choice\":{\"type\":\"function\",\"name\":\"get_time\"},", ATEM_TOOL_PROPS) },
        { "messages", handle_messages, PC_MSG(
            "\"tool_choice\":{\"type\":\"tool\",\"name\":\"get_time\"},", ATEM_TOOL_PROPS) }
    };
    static const pc_case g4_auto[3] = PC_SURFACES("", "", ATEM_TOOL_PROPS);
    static const pc_case g4_auto_fb[3] = PC_SURFACES("", "", PC_TOOL_FALLBACK_G4);
    static const pc_case g4_req[3] = PC_SURFACES(PC_REQ_OPENAI, PC_REQ_ANTH, ATEM_TOOL_PROPS);
    static const pc_case g4_req_fb[3] = PC_SURFACES(PC_REQ_OPENAI, PC_REQ_ANTH, PC_TOOL_FALLBACK_G4);
    static const pc_case xml_req[3] = PC_SURFACES(PC_REQ_OPENAI, PC_REQ_ANTH, ATEM_TOOL_PROPS);
    static const pc_case xml_req_fb[3] = PC_SURFACES(PC_REQ_OPENAI, PC_REQ_ANTH, PC_TOOL_FALLBACK_XML);
    static const pc_case xml_auto[3] = PC_SURFACES("", "", PC_TOOL_FALLBACK_XML);
    static const char G4_MARK[] = "declaration:", XML_MARK[] = "<function=example_function_name>";
    pc_sweeps("gemma4", TMPL_GEMMA4, "auto", G4_MARK, g4_auto, g4_auto_fb);
    pc_sweeps("gemma4", TMPL_GEMMA4, "required", G4_MARK, g4_req, g4_req_fb);
    pc_sweeps("qwen4", TMPL_QWEN4, "named", "<function={function-name}>", named, NULL);
    pc_sweeps("qwen38", TMPL_QWEN38, "required", XML_MARK, xml_req, xml_req_fb);
    // an automatic choice is never probed: the XML family stays native, maxLength and all (guard)
    pc_sweeps("qwen38", TMPL_QWEN38, "auto", XML_MARK, xml_auto, NULL);
    // the parameter behind a local $ref, whose resolution fails with the tool named after the reason
    static const pc_case g4_refs[1] = { { "chat", handle_chat, PC_CHAT("", ATEM_TOOL_REFS) } };
    static const pc_case xml_refs[1] = { { "chat", handle_chat, PC_CHAT(PC_REQ_OPENAI, ATEM_TOOL_REFS) } };
    sweep_exact_as("chat/gemma4 auto native tools behind a $ref", handle_chat, TMPL_GEMMA4, g4_refs[0].body,
                   G4_MARK, GENERIC_MARK);
    sweep_exact_as("chat/qwen38 required native tools behind a $ref", handle_chat, TMPL_QWEN38, xml_refs[0].body,
                   XML_MARK, GENERIC_MARK);
    // the function-XML branch is the same for every family in it: Qwen3-Coder, whose turn is constrained
    sweep_exact_as("chat/qwen3-coder required native tools", handle_chat, TMPL_QWEN3_CODER, xml_req[0].body,
                   XML_MARK, GENERIC_MARK);
    sweep_exact_as("chat/qwen3-coder required fallback tool (control)", handle_chat, TMPL_QWEN3_CODER,
                   xml_req_fb[0].body, GENERIC_MARK, XML_MARK);
}

// A replayed call's arguments under an injected failure. Every family's renderer reads them (a JSON document in a
// string) to write the call in its own syntax; a failure there is the server's, and the prompt goes out whole or not
// at all. sweep() holds every turn's marker but not the call's arguments, so these hold the clean prompt byte for
// byte (SYS_MARK as the reference's `want`).
//
// Arguments that are not a JSON object never reach a renderer from the three surfaces (each refuses them, 400), and
// a renderer given them directly keeps its family's reading (`{}`, no parameters, the text as sent): pinned below as
// the renderers write them, so telling an allocation failure apart changes neither.
static const char MALFORMED_CHAT_BODY[] =
    "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
    "{\"role\":\"system\",\"content\":\"" SYS_MARK "\"},"
    "{\"role\":\"user\",\"content\":\"" USR_MARK "\"},"
    "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":"
    "{\"name\":\"get_time\",\"arguments\":\"{hour: 17\"}}]},"
    "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"" RES_MARK "\"}],"
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_time\","
    "\"parameters\":{\"type\":\"object\"}}}]}";

static void malformed_history_pins(void) {
    static const struct { int tmpl; const char *want; } P[] = {
        { TMPL_CHATML,      "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {}}\n</tool_call>" },
        { TMPL_HERMES4,     "\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {}}\n</tool_call>" },
        { TMPL_QWEN38,      "<tool_call>\n<function=get_time>\n</function>\n</tool_call>" },
        { TMPL_QWEN3_CODER, "<tool_call>\n<function=get_time>\n</function>\n</tool_call>" },
        { TMPL_GEMMA4,      "<|tool_call>call:get_time{}<tool_call|>" },
        { TMPL_MUSE,        "<atem:function_calls>\n<atem:invoke name=\"get_time\">\n</atem:invoke>\n"
                            "</atem:function_calls>" },
        { TMPL_MISTRAL,     "[TOOL_CALLS] [{\"name\": \"get_time\", \"arguments\": {hour: 17, \"id\": \"7v4n5y818\"}]" },
        { TMPL_LFM2,        "<|tool_call_start|>[get_time()]<|tool_call_end|>" },
        { TMPL_GRANITE42,   "\n<tool_call>\n<function=get_time>\n</function>\n</tool_call>" },
        { TMPL_NEMOTRON35,  "\n<tool_call>\n<function=get_time>\n</function>\n</tool_call>" },
        { TMPL_K2H,         "<ifm|think>\n</ifm|think>\n<ifm|tool_calls>\n<ifm|tool_call>get_time\n</ifm|tool_call>\n"
                            "</ifm|tool_calls>" },
        { TMPL_ORNITH,      "<tool_call>\n<function=get_time>\n</function>\n</tool_call>" },
        { TMPL_MIMO,        "<tool_call><function=get_time>{hour: 17</function></tool_call>" },
        { TMPL_FLINT,       "<tool_call>get_time</tool_call>" },
        { TMPL_SPARK,       "<tool_call>get_time</tool_call>" },
    };
    static const char doc[] =
        "[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"arguments\":\"{hour: 17\"}}]";
    jv *calls = json_parse(doc, strlen(doc));
    ck(calls != NULL, "malformed history fixture parses");
    char what[160];
    for (size_t i = 0; calls && i < sizeof P / sizeof *P; i++) {
        sbuf b = {0};
        assistant_calls_render(P[i].tmpl, "", calls, &b, NULL);
        size_t n = 0;   // the text without the tokenizer's ownership marks
        for (size_t k = 0; k < b.n; k++)
            if ((unsigned char)b.s[k] != 0xfc && (unsigned char)b.s[k] != 0xfd) b.s[n++] = b.s[k];
        snprintf(what, sizeof what, "%s: malformed replayed arguments keep the family's reading",
                 template_name(P[i].tmpl));
        ck(!b.failed && n == strlen(P[i].want) && !memcmp(b.s, P[i].want, n), what);
        free(b.s);
    }
    jv_free(calls);
    static const int F[] = { TMPL_CHATML, TMPL_GEMMA4, TMPL_QWEN38, TMPL_MUSE, TMPL_MUSE15 };
    for (size_t i = 0; i < sizeof F / sizeof *F; i++) {
        po_arm = -1;
        po_run(handle_chat, F[i], MALFORMED_CHAT_BODY);
        snprintf(what, sizeof what, "chat/%s: malformed replayed arguments are refused, as before",
                 template_name(F[i]));
        ck(!po_prompt && po_status == 400 && strstr(po_message, "must be a string containing a JSON object"), what);
    }
}

static void replay_sweeps(void) {
    char label[96];
    int swept = 0;
    for (int t = 0; t < TMPL_COUNT; t++) {
        // Inkling 2 chooses its protocol per request, as gemma4 does; that choice has sweeps of its own. DeepSeek2's
        // prompt carries no tool-result turn at all (a separate finding), so it has no whole prompt to hold.
        if (t == TMPL_INKLING2 || t == TMPL_DEEPSEEK2) continue;
        po_arm = -1;
        po_run(handle_chat, t, CHAT_BODY);
        if (!po_prompt) continue;   // a family that refuses this history outright (olmo3's has no tool protocol)
        snprintf(label, sizeof label, "chat/%s replayed arguments", template_name(t));
        // the clean prompt carries the call's argument, in whatever syntax the family writes it
        ck(strstr(po_prompt, "17") != NULL, label);
        sweep_exact_as(label, handle_chat, t, CHAT_BODY, SYS_MARK, NULL);
        swept++;
    }
    ck(swept > 20, "the replay sweep reaches the families that render tool history");
    static const struct { const char *family; int tmpl; } F[] = {
        { "chatml", TMPL_CHATML }, { "gemma4", TMPL_GEMMA4 }, { "qwen38", TMPL_QWEN38 }, { "muse", TMPL_MUSE },
        { "muse15", TMPL_MUSE15 } };
    for (size_t i = 0; i < sizeof F / sizeof *F; i++) {
        snprintf(label, sizeof label, "responses/%s replayed arguments", F[i].family);
        sweep_exact_as(label, handle_responses, F[i].tmpl, RESP_BODY, SYS_MARK, NULL);
        snprintf(label, sizeof label, "messages/%s replayed arguments", F[i].family);
        sweep_exact_as(label, handle_messages, F[i].tmpl, MSG_BODY, SYS_MARK, NULL);
    }
    malformed_history_pins();
}

// Granite 4.2 and Nemotron 3.5 fold the caller's system text into their declaration turn (tools_system_fold): the
// caller's text first, then the declarations, copied into a new turn. A declaration turn that ran out partway is
// refused, folded or not, on each surface that folds. No call is replayed, so the declarations are what is held.
#define FOLD_TOOLS "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":" \
                   "{\"type\":\"object\",\"properties\":{\"zone\":{\"type\":\"string\"}}}}}]"
static const char FOLD_CHAT_BODY[] =
    "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
    "{\"role\":\"system\",\"content\":\"" SYS_MARK "\"},"
    "{\"role\":\"user\",\"content\":\"" USR_MARK " " RES_MARK "\"}],\"tools\":" FOLD_TOOLS "}";
static const char FOLD_RESP_BODY[] =
    "{\"model\":\"m\",\"instructions\":\"" SYS_MARK "\",\"input\":["
    "{\"type\":\"message\",\"role\":\"user\",\"content\":\"" USR_MARK " " RES_MARK "\"}],"
    "\"tools\":[{\"type\":\"function\",\"name\":\"get_time\",\"parameters\":"
    "{\"type\":\"object\",\"properties\":{\"zone\":{\"type\":\"string\"}}}}]}";
static const char FOLD_MSG_BODY[] =
    "{\"model\":\"m\",\"max_tokens\":16,\"system\":\"" SYS_MARK "\",\"messages\":["
    "{\"role\":\"user\",\"content\":\"" USR_MARK " " RES_MARK "\"}],"
    "\"tools\":[{\"name\":\"get_time\",\"input_schema\":"
    "{\"type\":\"object\",\"properties\":{\"zone\":{\"type\":\"string\"}}}}]}";

static void fold_sweeps(void) {
    static const struct { const char *family; int tmpl; } F[] = {
        { "granite42", TMPL_GRANITE42 }, { "nemotron35", TMPL_NEMOTRON35 } };
    static const struct { const char *surface; void (*route)(slot_t *, sock_t, jv *); const char *body; } S[] = {
        { "chat", handle_chat, FOLD_CHAT_BODY }, { "responses", handle_responses, FOLD_RESP_BODY },
        { "messages", handle_messages, FOLD_MSG_BODY } };
    char label[96];
    for (size_t f = 0; f < sizeof F / sizeof *F; f++)
        for (size_t i = 0; i < sizeof S / sizeof *S; i++) {
            snprintf(label, sizeof label, "%s/%s folded declarations", S[i].surface, F[f].family);
            sweep_exact_as(label, S[i].route, F[f].tmpl, S[i].body, "<tools>", NULL);
        }
}

// Qwen3's and Mellum's thought spelled in a call's content (chat_message_text's reading of it, which joins and
// copies): every failure ends clean, and the clean prompt carries the thought as the call's block
#define INL_MARK "INLINE-3b9c"
static const char CHAT_INLINE_BODY[] =
    "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
    "{\"role\":\"system\",\"content\":\"" SYS_MARK "\"},"
    "{\"role\":\"user\",\"content\":\"" USR_MARK "\"},"
    "{\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"<think>" INL_MARK "</think>ok\"}],"
    "\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":"
    "{\"name\":\"get_time\",\"arguments\":\"{\\\"hour\\\":17}\"}}]},"
    "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"" RES_MARK "\"}],"
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_time\","
    "\"parameters\":{\"type\":\"object\"}}}]}";

// A Messages call turn with a thinking block and text: the thought from the block, the text a part list Qwen3's
// renderer reads as given (its spelled-thought reading leaves it alone)
static const char MSG_THINK_TEXT_BODY[] =
    "{\"model\":\"m\",\"max_tokens\":16,"
    "\"system\":\"" SYS_MARK "\","
    "\"messages\":["
    "{\"role\":\"user\",\"content\":\"" USR_MARK "\"},"
    "{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"" INL_MARK "\","
    "\"signature\":\"s\"},{\"type\":\"text\",\"text\":\"\\nok\"},{\"type\":\"tool_use\","
    "\"id\":\"toolu_1\",\"name\":\"get_time\",\"input\":{\"hour\":17}}]},"
    "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
    "\"tool_use_id\":\"toolu_1\",\"content\":\"" RES_MARK "\"}]}],"
    "\"tools\":[{\"name\":\"get_time\",\"input_schema\":{\"type\":\"object\"}}]}";

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    sweep("chat/chatml",     handle_chat,      TMPL_CHATML,  CHAT_BODY);
    sweep("chat/harmony",    handle_chat,      TMPL_HARMONY, CHAT_BODY);
    sweep("responses/chatml", handle_responses, TMPL_CHATML,  RESP_BODY);
    sweep("responses/harmony", handle_responses, TMPL_HARMONY, RESP_BODY);
    sweep("messages/chatml",  handle_messages,  TMPL_CHATML,  MSG_BODY);
    sweep("messages/harmony", handle_messages,  TMPL_HARMONY, MSG_BODY);
    // (the caller's own spelling of the block must not survive as content)
    sweep_exact_as("chat/chatml-think inline thought", handle_chat, TMPL_CHATML_THINK, CHAT_INLINE_BODY, INL_MARK,
                   "<think>" INL_MARK "</think>");
    sweep_exact_as("chat/mellum inline thought", handle_chat, TMPL_MELLUM, CHAT_INLINE_BODY, INL_MARK,
                   "<think>" INL_MARK "</think>");
    sweep_exact_as("messages/chatml-think thinking and text", handle_messages, TMPL_CHATML_THINK,
                   MSG_THINK_TEXT_BODY, INL_MARK, NULL);
    sweep_exact_as("messages/mellum thinking and text", handle_messages, TMPL_MELLUM, MSG_THINK_TEXT_BODY, INL_MARK,
                   NULL);
    sweep_exact_as("messages/qwen36 replayed thought", handle_messages, TMPL_QWEN36, MSG_THINK_BODY, THK_MARK, NULL);
    sweep_exact_as("messages/qwen38 replayed thought", handle_messages, TMPL_QWEN38, MSG_THINK_BODY, THK_MARK, NULL);
    sweep_exact_as("responses/qwen36 replayed thought", handle_responses, TMPL_QWEN36, RESP_THINK_BODY, THK_MARK,
                   NULL);
    sweep_exact_as("responses/qwen38 replayed thought", handle_responses, TMPL_QWEN38, RESP_THINK_BODY, THK_MARK,
                   NULL);
    // Qwen4's thought on chat: an allocation failure while reading it fails the render (q4_reasoning), never an
    // empty thought
    sweep_exact_as("chat/qwen4 result ordering", handle_chat, TMPL_QWEN4, Q4_ORDER_BODY, "second-result", NULL);
    sweep_exact_as("chat/qwen4 replayed thought", handle_chat, TMPL_QWEN4, CHAT_THINK_BODY, THK_MARK, NULL);
    // Qwen4's turns read their chat-form messages (the views): the thought and the call are its own segments
    sweep_exact_as("messages/qwen4 replayed thought", handle_messages, TMPL_QWEN4, MSG_THINK_BODY, THK_MARK, NULL);
    sweep_exact_as("responses/qwen4 replayed thought", handle_responses, TMPL_QWEN4, RESP_THINK_BODY, THK_MARK,
                   NULL);
    sweep("chat/muse15",      handle_chat,      TMPL_MUSE15, CHAT_BODY);
    sweep("responses/muse15", handle_responses, TMPL_MUSE15, RESP_BODY);
    sweep("messages/muse15",  handle_messages,  TMPL_MUSE15, MSG_BODY);
    sweep("chat/muse15 namespaces",      handle_chat,      TMPL_MUSE15, M15_CHAT_BODY);
    sweep("responses/muse15 namespaces", handle_responses, TMPL_MUSE15, M15_RESP_BODY);
    atem_choice_sweeps("muse",   TMPL_MUSE);
    atem_choice_sweeps("muse15", TMPL_MUSE15);
    fold_sweeps();
    replay_sweeps();
    protocol_choice_sweeps();
    inkling2_choice_sweeps();
    free(po_prompt);
    fprintf(stderr, po_fail ? "test-prompt-oom: FAILED\n"
                            : "test-prompt-oom: all checks passed\n");
    return po_fail;
}
