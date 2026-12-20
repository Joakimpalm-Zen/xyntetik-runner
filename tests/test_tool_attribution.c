// A replayed tool result must NAME the function it came from, or the request
// must be refused.
//
// Harmony (gpt-oss) writes a tool turn as an authored one:
//
//     <|start|>functions.get_weather<|channel|>commentary<|message|>...<|end|>
//
// The name comes from the tool CALL the result answers, looked up by id in the
// request history. Each of the three surfaces resolves it its own way, and
// each used to have a way of failing that produced a turn the model was never
// trained on:
//
//   * Responses and Messages resolved to NULL when the caller did not replay
//     the item that made the call -- and the renderer then falls through to
//     `<|start|>tool<|message|>`. That role string parses, but the reference
//     renderer never emits it and not one of the 23 reference goldens contains
//     it, so the model has never seen it.
//   * chat/completions resolved to the tool_call_id STRING, giving
//     `<|start|>functions.call_1`: a function name that was never declared,
//     invented from an identifier.
//
// The Responses one is the one ordinary traffic hits. This runtime is
// stateless, so a client that keeps its own history and posts only the newest
// items never sends the `function_call` back, and every turn of its tool loop
// went out off-protocol with a 200 on it.
//
// So the rule under test: when the name cannot be resolved, either it is
// DEDUCED -- exactly one tool is declared, so there is only one function the
// result can be from -- or the request is refused with a 400 that says so.
// Never a rendered turn that names nothing, and never one that names an id.
//
// handle_chat is static in src/server.c, so that TU is #included here and left
// out of the link, exactly as tests/test_prompt_budget.c does it. The prompt is
// captured from a stubbed run_completion; the refusals are read back off a real
// socketpair, so the status code and the message the caller would actually see
// are what get asserted.
#include "runner.h"
#include "json.h"
#include "http.h"
#include "server_int.h"
#include "completion.h"
#include "template.h"
#include "api.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int ta_fail = 0;

static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); ta_fail = 1; }
    else        fprintf(stderr, "ok: %s\n", what);
}

// ------------------------------------------------------ captured generation

static char *ta_prompt;
static bool ta_schema_seen;

// the named tool choice the route handed to generation ("" for none)
static char ta_named[256];

void run_completion(slot_t *s, sock_t fd, const char *prompt, int api,
                    jv *req, const tool_envelope *env, const render_state *rs) {
    (void)s; (void)fd; (void)api; (void)req; (void)env; (void)rs;
    free(ta_prompt);
    ta_prompt = prompt ? strdup(prompt) : NULL;
    ta_schema_seen = request_schema(req) != NULL;
    snprintf(ta_named, sizeof ta_named, "%s", env && env->named ? env->named : "");
    // Every check below reads the prompt as text: the literal native blocks
    // are spelled without the tokenizer's ownership marks, and the three
    // surfaces share one renderer, so the marks carry no extra signal here.
    if (ta_prompt) tok_strip_marks(ta_prompt);
}

// completion.c's request readers, stubbed: the fields they read are absent
// from every request below, so the defaults are the whole behaviour.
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

jv *request_schema(jv *req) {
    jv *rf = jv_get(req, "response_format");
    jv *sch = NULL;
    if (rf && strcmp(jv_str(jv_get(rf, "type"), ""), "json_schema") == 0) {
        jv *js = jv_get(rf, "json_schema");
        sch = js ? (jv_get(js, "schema") ? jv_get(js, "schema") : js) : NULL;
    }
    jv *fmt = jv_get(req, "format");
    if (!sch && fmt && fmt->type == J_OBJ) sch = fmt;
    if (!sch) {
        jv *tf = jv_get(jv_get(req, "text"), "format");
        if (tf && strcmp(jv_str(jv_get(tf, "type"), ""), "json_schema") == 0) {
            jv *inner = jv_get(tf, "schema");
            if (inner && inner->type == J_OBJ) sch = inner;
        }
    }
    return sch;
}

void server_record_work(const work_record *w) { (void)w; }

void server_work_totals(work_totals *out) {
    if (out) memset(out, 0, sizeof(*out));
}

#include "../src/server.c"

// ------------------------------------------------------------------ fixture

static int  ta_status;          // HTTP status the route answered with, or 0
static char ta_error[1024];     // the error body, verbatim
// The template the next ta_run() serves on. Harmony for everything the
// original attribution rule covers; the unnamed-call checks below also run it
// on a plain ChatML slot, because that drop was in the item reader and had
// nothing to do with Harmony.
static int  ta_tmpl = TMPL_HARMONY;

// Run one request body through a route on a `ta_tmpl` slot. Whatever the route
// writes to the socket is read back; whatever it hands run_completion is kept.
static void ta_run_model(void (*route)(slot_t *, sock_t, jv *), const char *body, model_t *model) {
    free(ta_prompt);
    ta_prompt = NULL;
    ta_status = 0;
    ta_error[0] = 0;

    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        ck(0, "socketpair");
        return;
    }
    jv *req = json_parse(body, strlen(body));
    assert(req);
    slot_t s = {0};
    s.tmpl = ta_tmpl;
    s.m = model;
    route(&s, (sock_t)sv[0], req);
    jv_free(req);

    shutdown(sv[0], SHUT_WR);
    static char buf[8192];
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
    if (!strncmp(buf, "HTTP/1.1 ", 9)) ta_status = atoi(buf + 9);
    // the message is a JSON string and these messages quote the id they could
    // not resolve, so the closing quote is the first UNESCAPED one
    const char *m = strstr(buf, "\"message\":\"");
    if (m) {
        m += 11;
        size_t n = 0;
        while (*m && *m != '"' && n < sizeof(ta_error) - 1) {
            if (*m == '\\' && m[1]) m++;
            ta_error[n++] = *m++;
        }
        ta_error[n] = 0;
    }
}

static void ta_run(void (*route)(slot_t *, sock_t, jv *), const char *body) {
    ta_run_model(route, body, NULL);
}

// The two shapes that must never reach a gpt-oss prompt, whatever else the
// request did. Checked on EVERY run below, refused or not.
//
// Neither check reads the rest of the turn: what a correctly named tool turn
// looks like after the name is template.c's business, and this file is about
// the name.
static void ta_never_off_protocol(const char *what) {
    char msg[192];
    if (!ta_prompt) return;
    // no Harmony role is spelled "tool" -- the roles are system, developer,
    // user, assistant, and the function's own name
    snprintf(msg, sizeof msg, "%s: no nameless <|start|>tool turn", what);
    ck(strstr(ta_prompt, "<|start|>tool") == NULL, msg);
    snprintf(msg, sizeof msg, "%s: no function name invented from a call id",
             what);
    ck(strstr(ta_prompt, "functions.call_") == NULL, msg);
}

static void ta_expect_refused(const char *what) {
    char msg[192];
    snprintf(msg, sizeof msg, "%s: answered 400", what);
    ck(ta_status == 400, msg);
    snprintf(msg, sizeof msg, "%s: no prompt was built", what);
    ck(ta_prompt == NULL, msg);
    snprintf(msg, sizeof msg, "%s: the message says what could not be done",
             what);
    ck(strstr(ta_error, "attribut") != NULL, msg);
    // these messages quote the id they could not resolve, and a real id is
    // long: a buffer that fits the prose but not the id cuts the sentence
    // that tells the caller what to change
    size_t n = strlen(ta_error);
    snprintf(msg, sizeof msg, "%s: the message is not truncated", what);
    ck(n > 0 && ta_error[n - 1] == '.', msg);
    ta_never_off_protocol(what);
    if (getenv("RUNNER_ATTR_TRACE"))
        fprintf(stderr, "--- status %d error %s\n", ta_status, ta_error);
}

static void ta_expect_bad_request(const char *what, const char *needle) {
    char msg[192];
    snprintf(msg, sizeof msg, "%s: answered 400", what);
    ck(ta_status == 400, msg);
    snprintf(msg, sizeof msg, "%s: no prompt was built", what);
    ck(ta_prompt == NULL, msg);
    snprintf(msg, sizeof msg, "%s: the error names the malformed field", what);
    ck(strstr(ta_error, needle) != NULL, msg);
}

static void ta_expect_named(const char *what, const char *fn) {
    char msg[192], want[128];
    snprintf(msg, sizeof msg, "%s: a prompt was produced", what);
    ck(ta_prompt != NULL, msg);
    // the tool turn is the only one authored by the function itself; the
    // assistant's own call turn is `<|start|>assistant to=functions.NAME`
    snprintf(want, sizeof want, "<|start|>functions.%s", fn);
    snprintf(msg, sizeof msg, "%s: the tool turn is authored by functions.%s",
             what, fn);
    ck(ta_prompt && strstr(ta_prompt, want) != NULL, msg);
    ta_never_off_protocol(what);
    if (getenv("RUNNER_ATTR_TRACE") && ta_prompt)
        fprintf(stderr, "--- prompt: %s\n", ta_prompt);
}

// A REPLAYED CALL (not a result) survived into the prompt under `fn`. Harmony
// writes the assistant's own call as a turn addressed to the function; the
// other templates write their native call syntax. Both are checked by the one
// thing that matters here: the call is in the prompt, and it names `fn`.
static void ta_expect_call_named(const char *what, const char *fn) {
    char msg[192], want[128];
    snprintf(msg, sizeof msg, "%s: a prompt was produced", what);
    ck(ta_prompt != NULL, msg);
    if (ta_tmpl == TMPL_HARMONY)
        snprintf(want, sizeof want, "<|start|>assistant to=functions.%s", fn);
    else if (ta_tmpl == TMPL_CHATML || ta_tmpl == TMPL_CHATML_THINK)
        snprintf(want, sizeof want, "\"name\": \"%s\"", fn);
    else
        snprintf(want, sizeof want, "call:%s", fn);
    snprintf(msg, sizeof msg, "%s: the replayed call is in the prompt, as %s",
             what, fn);
    ck(ta_prompt && strstr(ta_prompt, want) != NULL, msg);
    ta_never_off_protocol(what);
    if (getenv("RUNNER_ATTR_TRACE") && ta_prompt)
        fprintf(stderr, "--- prompt: %s\n", ta_prompt);
}

// ------------------------------------------------------------ request bodies

#define TA_ONE_TOOL_RESP \
    "\"tools\":[{\"type\":\"function\",\"name\":\"get_weather\"," \
    "\"parameters\":{\"type\":\"object\",\"properties\":" \
    "{\"city\":{\"type\":\"string\"}}}}]"
#define TA_TWO_TOOLS_RESP \
    "\"tools\":[{\"type\":\"function\",\"name\":\"get_weather\"," \
    "\"parameters\":{\"type\":\"object\",\"properties\":" \
    "{\"city\":{\"type\":\"string\"}}}}," \
    "{\"type\":\"function\",\"name\":\"get_time\"," \
    "\"parameters\":{\"type\":\"object\",\"properties\":{}}}]"

#define TA_ONE_TOOL_CHAT \
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"," \
    "\"parameters\":{\"type\":\"object\",\"properties\":" \
    "{\"city\":{\"type\":\"string\"}}}}}]"
#define TA_TWO_TOOLS_CHAT \
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"," \
    "\"parameters\":{\"type\":\"object\",\"properties\":" \
    "{\"city\":{\"type\":\"string\"}}}}}," \
    "{\"type\":\"function\",\"function\":{\"name\":\"get_time\"," \
    "\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]"

#define TA_ONE_TOOL_ANTH \
    "\"tools\":[{\"name\":\"get_weather\",\"input_schema\":" \
    "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}]"
#define TA_TWO_TOOLS_ANTH \
    "\"tools\":[{\"name\":\"get_weather\",\"input_schema\":" \
    "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}," \
    "{\"name\":\"get_time\",\"input_schema\":{\"type\":\"object\"}}]"

// ------------------------------------------------------------------- checks

// ---- /v1/responses: the client posts the OUTPUT of a call whose
// `function_call` item it never sent back. This is the reachable one.
//
// The refused cases carry a full-length id, the shape a real client sends, so
// the message that quotes it is checked at the size it really has.
#define TA_LONG_CALL_ID "call_fJ7mQz2xR9pL4vT8sN1kD6hG0bC3aY5wE7uI"

static void test_responses_orphan_output_two_tools(void) {
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":["
           "{\"type\":\"message\",\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"type\":\"function_call_output\",\"call_id\":\"" TA_LONG_CALL_ID
           "\",\"output\":\"sunny, 21C\"}],"
           TA_TWO_TOOLS_RESP "}");
    ta_expect_refused("responses, orphan function_call_output, 2 tools");
}

static void test_responses_orphan_output_one_tool(void) {
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":["
           "{\"type\":\"message\",\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"type\":\"function_call_output\",\"call_id\":\"call_1\","
           "\"output\":\"sunny, 21C\"}],"
           TA_ONE_TOOL_RESP "}");
    // one declared tool is not a guess: there is no other function the result
    // could be from, and the namespace the model is reading has only that one
    ta_expect_named("responses, orphan function_call_output, 1 tool",
                    "get_weather");
}

static void test_responses_resolvable_is_unchanged(void) {
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":["
           "{\"type\":\"message\",\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"type\":\"function_call\",\"call_id\":\"call_1\","
           "\"name\":\"get_time\",\"arguments\":\"{}\"},"
           "{\"type\":\"function_call_output\",\"call_id\":\"call_1\","
           "\"output\":\"12:00\"}],"
           TA_TWO_TOOLS_RESP "}");
    ta_expect_named("responses, resolvable call_id", "get_time");
}

// ---- /v1/responses: the OTHER half of the same hole. A `function_call`
// input item is the assistant's own earlier call, replayed. It carries its
// name in `name` -- and when that field was absent, responses_item_text()
// returned NULL and the loop `continue`d the item.
//
// That is the tool-attribution failure running in reverse: instead of a result
// nothing can name, a CALL nothing can name, dropped from the history while
// the request answers 200. The model is then shown a tool result for a call it
// never made, and the caller is told the turn was understood. The rule has to
// be the same one -- deduce it when exactly one tool is declared, refuse
// otherwise -- because the alternative is the silent discard f26e635 exists to
// stop.
//
// Nothing here is Harmony-specific: the drop was in the item reader, which
// every template goes through, so the refusal is checked on a ChatML slot too.

static void test_responses_unnamed_call_two_tools(void) {
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":["
           "{\"type\":\"message\",\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"type\":\"function_call\",\"call_id\":\"" TA_LONG_CALL_ID "\","
           "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}],"
           TA_TWO_TOOLS_RESP "}");
    ta_expect_refused("responses, function_call with no name, 2 tools");
}

static void test_responses_unnamed_call_one_tool(void) {
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":["
           "{\"type\":\"message\",\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"type\":\"function_call\",\"call_id\":\"call_1\","
           "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}],"
           TA_ONE_TOOL_RESP "}");
    ta_expect_call_named("responses, function_call with no name, 1 tool",
                         "get_weather");
}

static void test_responses_unnamed_call_no_tools(void) {
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":["
           "{\"type\":\"message\",\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"type\":\"function_call\",\"call_id\":\"" TA_LONG_CALL_ID "\","
           "\"arguments\":\"{}\"}]}");
    ta_expect_refused("responses, function_call with no name, no tools");
}

static void test_responses_unnamed_call_two_tools_chatml(void) {
    ta_tmpl = TMPL_CHATML;
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":["
           "{\"type\":\"message\",\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"type\":\"function_call\",\"call_id\":\"" TA_LONG_CALL_ID "\","
           "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}],"
           TA_TWO_TOOLS_RESP "}");
    ta_expect_refused("responses, function_call with no name, 2 tools, chatml");
    ta_tmpl = TMPL_HARMONY;
}

static void test_responses_unnamed_call_one_tool_chatml(void) {
    ta_tmpl = TMPL_CHATML;
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":["
           "{\"type\":\"message\",\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"type\":\"function_call\",\"call_id\":\"call_1\","
           "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}],"
           TA_ONE_TOOL_RESP "}");
    ta_expect_call_named("responses, function_call with no name, 1 tool, chatml",
                         "get_weather");
    ta_tmpl = TMPL_HARMONY;
}

static void test_responses_named_call_is_unchanged(void) {
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":["
           "{\"type\":\"message\",\"role\":\"user\",\"content\":\"time?\"},"
           "{\"type\":\"function_call\",\"call_id\":\"call_1\","
           "\"name\":\"get_time\",\"arguments\":\"{}\"}],"
           TA_TWO_TOOLS_RESP "}");
    ta_expect_call_named("responses, function_call carrying its own name",
                         "get_time");
}

static void test_responses_refuses_non_object_input_item(void) {
    ta_tmpl = TMPL_CHATML;
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":[7,{\"type\":\"message\","
           "\"role\":\"user\",\"content\":\"weather?\"}]}"
    );
    ta_expect_bad_request("responses, scalar input item", "input[0]");
    ta_tmpl = TMPL_HARMONY;
}

static void test_responses_refuses_unknown_input_item_type(void) {
    ta_tmpl = TMPL_CHATML;
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":[{\"type\":\"computer_call\","
           "\"role\":\"user\",\"content\":\"weather?\"}]}"
    );
    ta_expect_bad_request("responses, unknown input item type", "computer_call");
    ta_tmpl = TMPL_HARMONY;
}

// A replayed `reasoning` item, which Codex CLI 0.154.0 hands back on every
// turn after the first (a stateless client replays every output item it
// received). Harmony authors it on its analysis channel, exactly where the
// chat surface puts reasoning_content and the Messages surface a thinking
// block; a family whose reference strips prior thinking accepts the item
// and renders nothing of it. Neither is a refusal: the request used to be
// answered 400 and the client ended before its second turn.
static void test_responses_replayed_reasoning_item(void) {
    ta_tmpl = TMPL_HARMONY;
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":[{\"type\":\"message\","
           "\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"type\":\"reasoning\",\"id\":\"rs_1\",\"summary\":["
           "{\"type\":\"summary_text\",\"text\":\"Oslo is asked for\"}]},"
           "{\"type\":\"message\",\"role\":\"assistant\","
           "\"content\":[{\"type\":\"output_text\",\"text\":\"Sunny.\"}]},"
           "{\"type\":\"message\",\"role\":\"user\",\"content\":\"and Bergen?\"}]}"
    );
    ck(ta_prompt != NULL, "responses, harmony reasoning item: a prompt was produced");
    ck(ta_prompt && strstr(ta_prompt, "<|channel|>analysis<|message|>Oslo is asked for") != NULL,
       "responses, harmony reasoning item: replayed on the analysis channel");
    ta_tmpl = TMPL_CHATML_THINK;
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":[{\"type\":\"message\","
           "\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"type\":\"reasoning\",\"id\":\"rs_1\",\"summary\":["
           "{\"type\":\"summary_text\",\"text\":\"Oslo is asked for\"}]},"
           "{\"type\":\"message\",\"role\":\"assistant\","
           "\"content\":[{\"type\":\"output_text\",\"text\":\"Sunny.\"}]},"
           "{\"type\":\"message\",\"role\":\"user\",\"content\":\"and Bergen?\"}]}"
    );
    ck(ta_prompt != NULL, "responses, qwen3 reasoning item: accepted");
    ck(ta_prompt && strstr(ta_prompt, "Oslo is asked for") == NULL,
       "responses, qwen3 reasoning item: prior thinking is stripped, as the reference does");
    ck(ta_prompt && strstr(ta_prompt, "Sunny.") != NULL,
       "responses, qwen3 reasoning item: the assistant's answer survives");
    ta_tmpl = TMPL_HARMONY;
}

// Muse-Glimmer-1.5 on /v1/responses: a response's items, replayed as the next request's input, render exactly the
// bytes the model wrote -- the first prompt, then its reply (reasoning, commentary, a call, more commentary, the next
// call), then the results. A message item right before a call is the turn's `to=commentary` message, ending <|eom|>.
// the value `say "hi" \ C:\new & <b> it's` as JSON inside the arguments string inside the request's JSON
#define M15_VAL "say \\\\\\\"hi\\\\\\\" \\\\\\\\ C:\\\\\\\\new & <b> it's"
static void test_responses_muse15_replays_the_turn_it_wrote(void) {
    ta_tmpl = TMPL_MUSE15;
    static const char tools[] =
        "\"tools\":[{\"type\":\"function\",\"name\":\"save\",\"parameters\":{\"type\":\"object\",\"properties\":"
        "{\"text\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}},\"required\":[\"text\"]}}]";
    char body[4096];
    snprintf(body, sizeof body, "{\"model\":\"m\",\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":"
             "\"Save it.\"}],%s}", tools);
    ta_run(handle_responses, body);
    ck(ta_prompt != NULL, "responses, muse15: the first request renders");
    char *first = ta_prompt ? strdup(ta_prompt) : NULL;
    // what a 1.5 model wrote after `<|start|>assistant`, and the items a response reported for it
    static const char reply[] =
        " to=self<|message|>plan it<|eom|><|start|>assistant to=commentary<|message|>First.<|eom|>"
        "<|start|>assistant to=save<|message|><atem:function_calls>\n<atem:invoke name=\"save\">\n"
        "<atem:parameter name=\"text\">say \"hi\" \\ C:\\new & <b> it's</atem:parameter>\n"
        "<atem:parameter name=\"n\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>"
        "<|start|>assistant to=commentary<|message|>Second.<|eom|><|start|>assistant to=save<|message|>"
        "<atem:function_calls>\n<atem:invoke name=\"save\">\n<atem:parameter name=\"text\">second</atem:parameter>\n"
        "<atem:parameter name=\"n\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
    snprintf(body, sizeof body,
             "{\"model\":\"m\",\"input\":["
             "{\"type\":\"message\",\"role\":\"user\",\"content\":\"Save it.\"},"
             "{\"type\":\"reasoning\",\"id\":\"rs_0\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"plan it\"}]},"
             "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"First.\"}]},"
             "{\"type\":\"function_call\",\"call_id\":\"call_0\",\"name\":\"save\",\"arguments\":"
             "\"{\\\"text\\\":\\\"" M15_VAL "\\\",\\\"n\\\":1}\"},"
             "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Second.\"}]},"
             "{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"save\",\"arguments\":"
             "\"{\\\"text\\\":\\\"second\\\",\\\"n\\\":2}\"},"
             "{\"type\":\"function_call_output\",\"call_id\":\"call_0\",\"output\":\"ok\"},"
             "{\"type\":\"function_call_output\",\"call_id\":\"call_1\",\"output\":\"ok\"}],%s}", tools);
    ta_run(handle_responses, body);
    if (!ta_prompt) fprintf(stderr, "  status %d: %s\n", ta_status, ta_error);
    ck(ta_prompt != NULL, "responses, muse15 replay: renders");
    size_t fl = first ? strlen(first) : 0;
    bool prefix = first && ta_prompt && !strncmp(ta_prompt, first, fl);
    ck(prefix, "responses, muse15 replay: begins with the first request's prompt");
    bool exact = prefix && !strncmp(ta_prompt + fl, reply, strlen(reply));
    if (!exact && ta_prompt && first)
        fprintf(stderr, "  replayed: %.400s\n  model:    %.400s\n", ta_prompt + (prefix ? fl : 0), reply);
    ck(exact, "responses, muse15 replay: then exactly the bytes the model wrote");
    ck(exact && !strncmp(ta_prompt + fl + strlen(reply),
                         "<|start|>tool save<|message|><tool_output name=\"save\">\nok\n</tool_output><|eot|>", 79),
       "responses, muse15 replay: then the results");
    free(first);
    ta_tmpl = TMPL_HARMONY;
}

// The same turn replayed on /v1/messages: one assistant message whose blocks keep the order the response reported
// (thinking, text, tool_use, text, tool_use), then the results in a user turn.
static void test_messages_muse15_replays_the_turn_it_wrote(void) {
    ta_tmpl = TMPL_MUSE15;
    static const char tools[] =
        "\"tools\":[{\"name\":\"save\",\"input_schema\":{\"type\":\"object\",\"properties\":"
        "{\"text\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}},\"required\":[\"text\"]}}]";
    char body[4096];
    snprintf(body, sizeof body, "{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":"
             "\"Save it.\"}],%s}", tools);
    ta_run(handle_messages, body);
    char *first = ta_prompt ? strdup(ta_prompt) : NULL;
    ck(first != NULL, "messages, muse15: the first request renders");
    static const char reply[] =
        " to=self<|message|>plan it<|eom|><|start|>assistant to=commentary<|message|>First.<|eom|>"
        "<|start|>assistant to=save<|message|><atem:function_calls>\n<atem:invoke name=\"save\">\n"
        "<atem:parameter name=\"text\">one</atem:parameter>\n<atem:parameter name=\"n\">1</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eom|>"
        "<|start|>assistant to=commentary<|message|>Second.<|eom|><|start|>assistant to=save<|message|>"
        "<atem:function_calls>\n<atem:invoke name=\"save\">\n<atem:parameter name=\"text\">two</atem:parameter>\n"
        "<atem:parameter name=\"n\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
    snprintf(body, sizeof body,
             "{\"model\":\"m\",\"max_tokens\":8,\"messages\":["
             "{\"role\":\"user\",\"content\":\"Save it.\"},"
             "{\"role\":\"assistant\",\"content\":["
             "{\"type\":\"thinking\",\"thinking\":\"plan it\",\"signature\":\"\"},"
             "{\"type\":\"text\",\"text\":\"First.\"},"
             "{\"type\":\"tool_use\",\"id\":\"toolu_0\",\"name\":\"save\",\"input\":{\"text\":\"one\",\"n\":1}},"
             "{\"type\":\"text\",\"text\":\"Second.\"},"
             "{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"save\",\"input\":{\"text\":\"two\",\"n\":2}}]},"
             "{\"role\":\"user\",\"content\":["
             "{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_0\",\"content\":\"ok\"},"
             "{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_1\",\"content\":\"ok\"}]}],%s}", tools);
    ta_run(handle_messages, body);
    if (!ta_prompt) fprintf(stderr, "  status %d: %s\n", ta_status, ta_error);
    size_t fl = first ? strlen(first) : 0;
    bool prefix = first && ta_prompt && !strncmp(ta_prompt, first, fl);
    ck(prefix, "messages, muse15 replay: begins with the first request's prompt");
    bool exact = prefix && !strncmp(ta_prompt + fl, reply, strlen(reply));
    if (!exact && ta_prompt && first)
        fprintf(stderr, "  replayed: %.500s\n  model:    %.500s\n", ta_prompt + (prefix ? fl : 0), reply);
    ck(exact, "messages, muse15 replay: then exactly the bytes the model wrote");
    free(first);
    ta_tmpl = TMPL_HARMONY;
}

// Muse-Glimmer-1.5 namespaces on /v1/responses replay: a function_call item naming a namespace member
// ({"name": "read", "namespace": "docs"}) renders as the model wrote it, `to=docs.read`, and so does its result,
// found by call_id; a plain function whose own name has a dot is not split. Other families still flatten.
static void test_responses_muse15_replays_namespace_calls(void) {
    ta_tmpl = TMPL_MUSE15;
    static const char tools[] =
        "\"tools\":[{\"type\":\"function\",\"name\":\"files.read\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"x\":{\"type\":\"string\"}}}},{\"type\":\"namespace\",\"name\":\"docs\",\"tools\":["
        "{\"type\":\"function\",\"name\":\"read\",\"parameters\":{\"type\":\"object\",\"properties\":"
        "{\"path\":{\"type\":\"string\"}}}}]}]";
    char body[4096];
    snprintf(body, sizeof body, "{\"model\":\"m\",\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":"
             "\"go\"}],%s}", tools);
    ta_run(handle_responses, body);
    char *first = ta_prompt ? strdup(ta_prompt) : NULL;
    ck(first && strstr(first, "\"docs.*\"") && strstr(first, "{\"name\": \"docs.read\""),
       "responses, muse15 namespaces: the declarations render as the template writes them");
    static const char reply[] =
        " to=docs.read<|message|><atem:function_calls>\n<atem:invoke name=\"docs.read\">\n"
        "<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>"
        "<|start|>assistant to=files.read<|message|><atem:function_calls>\n<atem:invoke name=\"files.read\">\n"
        "<atem:parameter name=\"x\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
        "<|start|>tool docs.read<|message|><tool_output name=\"docs.read\">\nok\n</tool_output><|eot|>"
        "<|start|>tool files.read<|message|><tool_output name=\"files.read\">\nok\n</tool_output><|eot|>";
    snprintf(body, sizeof body,
             "{\"model\":\"m\",\"input\":["
             "{\"type\":\"message\",\"role\":\"user\",\"content\":\"go\"},"
             "{\"type\":\"function_call\",\"call_id\":\"c0\",\"name\":\"read\",\"namespace\":\"docs\","
             "\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"},"
             "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"files.read\",\"arguments\":\"{\\\"x\\\":\\\"1\\\"}\"},"
             "{\"type\":\"function_call_output\",\"call_id\":\"c0\",\"output\":\"ok\"},"
             "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":\"ok\"}],%s}", tools);
    ta_run(handle_responses, body);
    if (!ta_prompt) fprintf(stderr, "  status %d: %s\n", ta_status, ta_error);
    size_t fl = first ? strlen(first) : 0;
    bool exact = first && ta_prompt && !strncmp(ta_prompt, first, fl) && !strncmp(ta_prompt + fl, reply, strlen(reply));
    if (!exact && ta_prompt && first) fprintf(stderr, "  replayed: %.400s\n", ta_prompt + fl);
    ck(exact, "responses, muse15 namespaces: replayed calls and results are the bytes the model wrote");
    // a namespace that cannot name one is refused, not split
    snprintf(body, sizeof body, "{\"model\":\"m\",\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":"
             "\"go\"},{\"type\":\"function_call\",\"call_id\":\"c0\",\"name\":\"read\",\"namespace\":\"a.b\","
             "\"arguments\":\"{}\"}],%s}", tools);
    ta_run(handle_responses, body);
    ck(ta_status == 400 && strstr(ta_error, "namespace"), "responses, muse15: a dotted namespace on a call is refused");
    free(first);
    // another family keeps flattening a namespace into its members
    ta_tmpl = TMPL_CHATML;
    snprintf(body, sizeof body, "{\"model\":\"m\",\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":"
             "\"go\"}],\"tools\":[{\"type\":\"namespace\",\"name\":\"docs\",\"tools\":[{\"type\":\"function\","
             "\"name\":\"read\",\"parameters\":{\"type\":\"object\"}}]}]}");
    ta_run(handle_responses, body);
    ck(ta_prompt && strstr(ta_prompt, "\"read\"") && !strstr(ta_prompt, "docs.read"),
       "responses, chatml: a namespace is still flattened to its members");
    ta_tmpl = TMPL_HARMONY;
}

// Muse-Glimmer-1.5 namespaces on /v1/responses, the edges: a named choice's namespace is read the way a call
// item's is (null is no namespace) and only after the common tool_choice check, and it names a member of a declared
// namespace, never a plain function whose own name happens to have the dot; a replayed call's member name has no
// dot either (docs + x.y would be docs.x + y as well).
#define M15_EDGE_TOOLS \
    "\"tools\":[{\"type\":\"function\",\"name\":\"files.read\",\"parameters\":{\"type\":\"object\"}}," \
    "{\"type\":\"namespace\",\"name\":\"docs\",\"tools\":[{\"type\":\"function\",\"name\":\"read\"," \
    "\"parameters\":{\"type\":\"object\"}}]}]"
#define M15_EDGE_USER "{\"type\":\"message\",\"role\":\"user\",\"content\":\"go\"}"

static void m15_edge_choice(const char *choice) {
    char body[2048];
    snprintf(body, sizeof body, "{\"model\":\"m\",\"input\":[" M15_EDGE_USER "]," M15_EDGE_TOOLS
             ",\"tool_choice\":%s}", choice);
    ta_named[0] = 0;
    ta_run(handle_responses, body);
}

static void test_responses_muse15_namespace_edges(void) {
    ta_tmpl = TMPL_MUSE15;
    // "namespace": null is no namespace: the named choice stands as it would without the key
    m15_edge_choice("{\"type\":\"function\",\"name\":\"files.read\",\"namespace\":null}");
    if (!ta_prompt) fprintf(stderr, "  status %d: %s\n", ta_status, ta_error);
    ck(ta_prompt && !strcmp(ta_named, "files.read"),
       "responses, muse15: a named choice with \"namespace\": null is the plain named choice");
    // the namespace does not stand in for the common check: a choice that is not {"type": "function", "name"}
    // is refused with that check's words, namespace or not
    m15_edge_choice("{\"type\":\"custom\",\"name\":\"read\",\"namespace\":\"docs\"}");
    ck(!ta_prompt && ta_status == 400 && strstr(ta_error, "tool_choice object must be"),
       "responses, muse15: a namespaced choice of another type is refused by the common check");
    if (ta_prompt) fprintf(stderr, "  served with choice \"%s\"\n", ta_named);
    m15_edge_choice("{\"name\":\"read\",\"namespace\":\"docs\"}");
    ck(!ta_prompt && ta_status == 400 && strstr(ta_error, "tool_choice object must be"),
       "responses, muse15: a namespaced choice without a type is refused by the common check");
    if (ta_prompt) fprintf(stderr, "  served with choice \"%s\"\n", ta_named);
    // the member of a namespace nobody declared is not the plain function that shares its full name
    m15_edge_choice("{\"type\":\"function\",\"name\":\"read\",\"namespace\":\"files\"}");
    ck(!ta_prompt && ta_status == 400,
       "responses, muse15: a namespaced choice naming no declared namespace member is refused");
    if (ta_prompt) fprintf(stderr, "  served with choice \"%s\"\n", ta_named);
    // a declared namespace member still is the choice
    m15_edge_choice("{\"type\":\"function\",\"name\":\"read\",\"namespace\":\"docs\"}");
    ck(ta_prompt && !strcmp(ta_named, "docs.read"), "responses, muse15: a declared namespace member is the choice");
    // a replayed call whose member name has a dot is ambiguous, not docs.x.y
    char body[2048];
    snprintf(body, sizeof body, "{\"model\":\"m\",\"input\":[" M15_EDGE_USER ","
             "{\"type\":\"function_call\",\"call_id\":\"c0\",\"name\":\"x.y\",\"namespace\":\"docs\","
             "\"arguments\":\"{}\"}]," M15_EDGE_TOOLS "}");
    ta_run(handle_responses, body);
    ck(!ta_prompt && ta_status == 400, "responses, muse15: a replayed call with a dotted member name is refused");
    if (ta_prompt) fprintf(stderr, "  replayed: %.200s\n", strstr(ta_prompt, " to=") ? strstr(ta_prompt, " to=") : ta_prompt);
    ta_tmpl = TMPL_HARMONY;
}

// A past turn may predate the current tool set. A name collision must not
// silently move the call from its original namespace onto another tool.
static void test_responses_muse15_replay_undeclared_namespace(void) {
    ta_tmpl = TMPL_MUSE15;
    char body[2048];
    snprintf(body, sizeof body, "{\"model\":\"m\",\"input\":[" M15_EDGE_USER ","
             "{\"type\":\"function_call\",\"call_id\":\"c0\",\"name\":\"read\",\"namespace\":\"files\","
             "\"arguments\":\"{}\"}]," M15_EDGE_TOOLS "}");
    ta_run(handle_responses, body);
    ck(!ta_prompt && ta_status == 400,
       "responses, muse15: a replayed call naming an undeclared namespace's member is refused");
    ta_run(handle_responses, "{\"model\":\"m\",\"input\":[" M15_EDGE_USER ","
           "{\"type\":\"function_call\",\"call_id\":\"c0\",\"name\":\"read\",\"namespace\":\"files\","
           "\"arguments\":\"{}\"},{\"type\":\"function_call_output\",\"call_id\":\"c0\",\"output\":\"ok\"}]}");
    ck(ta_prompt && strstr(ta_prompt, " to=files.read<|message|>") &&
       strstr(ta_prompt, "<|start|>tool files.read<|message|>"),
       "responses, muse15: history keeps its namespace when tools are absent");
    ta_tmpl = TMPL_HARMONY;
}

static void test_responses_refuses_malformed_message_item(void) {
    ta_tmpl = TMPL_CHATML;
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":[{\"role\":\"user\","
           "\"content\":{\"text\":\"weather?\"}},{\"role\":\"user\","
           "\"content\":\"fallback\"}]}"
    );
    ta_expect_bad_request("responses, malformed message item", "content");
    ta_tmpl = TMPL_HARMONY;
}

static void test_responses_refuses_non_string_function_arguments(void) {
    ta_tmpl = TMPL_CHATML;
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":["
           "{\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"type\":\"function_call\",\"call_id\":\"call_1\","
           "\"name\":\"get_weather\",\"arguments\":{}}]}"
    );
    ta_expect_bad_request("responses, non-string function arguments",
                          "arguments");
    ta_tmpl = TMPL_HARMONY;
}

// ---- /v1/messages: the same hole, reached by not replaying the tool_use

static void test_messages_orphan_result_two_tools(void) {
    ta_run(handle_messages,
           "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
           "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
           "\"tool_use_id\":\"toolu_01A1B2C3D4E5F6G7H8J9K0LMNPQRSTUV\","
           "\"content\":\"sunny, 21C\"}]}],"
           TA_TWO_TOOLS_ANTH "}");
    ta_expect_refused("messages, orphan tool_result, 2 tools");
}

static void test_messages_orphan_result_one_tool(void) {
    ta_run(handle_messages,
           "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
           "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
           "\"tool_use_id\":\"toolu_1\",\"content\":\"sunny, 21C\"}]}],"
           TA_ONE_TOOL_ANTH "}");
    ta_expect_named("messages, orphan tool_result, 1 tool", "get_weather");
}

static void test_messages_resolvable_is_unchanged(void) {
    ta_run(handle_messages,
           "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
           "{\"role\":\"user\",\"content\":\"time?\"},"
           "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\","
           "\"id\":\"toolu_1\",\"name\":\"get_time\",\"input\":{}}]},"
           "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
           "\"tool_use_id\":\"toolu_1\",\"content\":\"12:00\"}]}],"
           TA_TWO_TOOLS_ANTH "}");
    ta_expect_named("messages, resolvable tool_use_id", "get_time");
}

static void test_messages_refuses_nested_image_in_tool_result(void) {
    ta_tmpl = TMPL_CHATML;
    ta_run(handle_messages,
           "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
           "{\"role\":\"user\",\"content\":\"inspect this\"},"
           "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\","
           "\"id\":\"call_1\",\"name\":\"inspect\",\"input\":{}}]},"
           "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
           "\"tool_use_id\":\"call_1\",\"content\":[{\"type\":\"image\","
           "\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\","
           "\"data\":\"AA==\"}},{\"type\":\"text\","
           "\"text\":\"visible result\"}]}]}]}"
    );
    ta_expect_bad_request("messages, nested image in tool result", "image");
    ta_tmpl = TMPL_HARMONY;
}

// ---- /v1/chat/completions: the id-as-name variant. `name` is absent and the
// tool_call_id matches nothing, so the id itself became the function name.

static void test_chat_unmatched_id_two_tools(void) {
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"role\":\"tool\",\"tool_call_id\":\"" TA_LONG_CALL_ID "\","
           "\"content\":\"sunny, 21C\"}],"
           TA_TWO_TOOLS_CHAT "}");
    ta_expect_refused("chat, unmatched tool_call_id, 2 tools");
}

static void test_chat_unmatched_id_is_refused_by_named_result_templates(void) {
    static const struct { int tmpl; const char *name; } cases[] = {
        { TMPL_CHATML, "chatml" },
        { TMPL_GEMMA4, "gemma4" },
        { TMPL_MUSE, "muse" },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        ta_tmpl = cases[i].tmpl;
        ta_run(handle_chat,
               "{\"model\":\"m\",\"messages\":["
               "{\"role\":\"user\",\"content\":\"weather?\"},"
               "{\"role\":\"tool\",\"tool_call_id\":\"" TA_LONG_CALL_ID "\","
               "\"content\":\"sunny, 21C\"}]," TA_TWO_TOOLS_CHAT "}");
        char what[160];
        snprintf(what, sizeof(what),
                 "chat, unmatched tool_call_id, 2 tools, %s", cases[i].name);
        ta_expect_refused(what);
    }
    ta_tmpl = TMPL_HARMONY;
}

static void test_chat_unmatched_id_one_tool(void) {
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"role\":\"tool\",\"tool_call_id\":\"call_1\","
           "\"content\":\"sunny, 21C\"}],"
           TA_ONE_TOOL_CHAT "}");
    ta_expect_named("chat, unmatched tool_call_id, 1 tool", "get_weather");
}

static void test_chat_no_id_at_all(void) {
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"role\":\"tool\",\"content\":\"sunny, 21C\"}],"
           TA_TWO_TOOLS_CHAT "}");
    ta_expect_refused("chat, tool result with neither name nor id, 2 tools");
}

// Nemotron 3.5 Lightning (nemotron_h_moe) ships Granite 4.2's chat template
// with Qwen3-Coder's nested-XML tool declarations and three small changes.
// Until 2026-10-09 it was detected and rendered as granite42; the strings
// below are its own template (the GGUF's tokenizer.chat_template, sha256
// 58933db77d3099b4) rendered through jinja2 the way transformers does
// (scripts/template-conformance.py's jinja_env), so each check is against
// the publisher's template, not this renderer's reading of it.
static void test_chat_nemotron35_renders_its_reference(void) {
    ta_tmpl = TMPL_NEMOTRON35;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"HI\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"set_unit\",\"description\":\" Pick a unit. \",\"parameters\":{\"type\":\"object\",\"required\":[\"unit\"],\"properties\":{\"unit\":{\"default\":\"c\",\"enum\":[\"c\",\"f\"],\"type\":\"string\",\"description\":\"the unit\"}},\"additionalProperties\":false}}}]}");
    ck(ta_prompt && !strcmp(ta_prompt,
        "<|im_start|>system\n"
        "# Tools\n"
        "\n"
        "You have access to the following functions:\n"
        "\n"
        "<tools>\n"
        "<function>\n"
        "<name>set_unit</name>\n"
        "<description>Pick a unit.</description>\n"
        "<parameters>\n"
        "<parameter>\n"
        "<name>unit</name>\n"
        "<type>string</type>\n"
        "<description>the unit</description>\n"
        "<enum>[\"c\", \"f\"]</enum>\n"
        "<default>c</default>\n"
        "</parameter>\n"
        "<additionalProperties>False</additionalProperties>\n"
        "<required>[\"unit\"]</required>\n"
        "</parameters>\n"
        "</function>\n"
        "</tools>\n"
        "\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n"
        "\n"
        "<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\n"
        "value_1\n"
        "</parameter>\n"
        "<parameter=example_parameter_2>\n"
        "This is the value for the second parameter\n"
        "that can span\n"
        "multiple lines\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "\n"
        "<IMPORTANT>\n"
        "Reminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT><|im_end|>\n"
        "<|im_start|>user\n"
        "HI<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n"),
       "nemotron 3.5, tool declarations: nested XML, enum after the description, required after the other keys");
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Q\"},{\"role\":\"assistant\",\"content\":\"B\",\"reasoning_content\":\"S\"}]}");
    ck(ta_prompt && !strcmp(ta_prompt,
        "<|im_start|>system\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Q<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n"
        "S</think>B<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n"),
       "nemotron 3.5, reasoning_content folds in with no newline either side of </think>");
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Q\"},{\"role\":\"assistant\",\"content\":\"<think>x</think> sure\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\": 1}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":\"Q2\"}]}");
    ck(ta_prompt && !strcmp(ta_prompt,
        "<|im_start|>system\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Q<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think></think> sure\n"
        "<tool_call>\n"
        "<function=f>\n"
        "<parameter=a>\n"
        "1\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "<tool_response>\n"
        "ok\n"
        "</tool_response>\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Q2<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n"),
       "nemotron 3.5, a tool-call turn before the last user keeps the text after <think></think> untrimmed");
    ta_tmpl = TMPL_HARMONY;
}

// Granite 4.2's own template trims the text after the seeded block on a
// tool-call turn before the last user (`"<think></think>" ~ c | trim`, the
// filter binding to c); Nemotron 3.5's copy dropped that trim (above). The
// expected string is ibm-granite/granite-4.2-3b's template (sha256
// f0ba43f79b3cabca) rendered through jinja2. Found 2026-10-09 beside R4.22.5.
static void test_chat_granite42_trims_a_truncated_call_turn(void) {
    ta_tmpl = TMPL_GRANITE42;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Q\"},{\"role\":\"assistant\",\"content\":\"<think>x</think> sure\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\": 1}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":\"Q2\"}]}");
    ck(ta_prompt && !strcmp(ta_prompt,
        "<|im_start|>system\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Q<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think></think>sure\n"
        "<tool_call>\n"
        "<function=f>\n"
        "<parameter=a>\n"
        "1\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "<tool_response>\n"
        "ok\n"
        "</tool_response>\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Q2<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n"),
       "granite 4.2, a truncated tool-call turn's text is trimmed after <think></think>");
    ta_tmpl = TMPL_GRANITE42;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Q\"},{\"role\":\"assistant\",\"content\":\" sure\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\": 1}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":\"Q2\"}]}");
    ck(ta_prompt && !strcmp(ta_prompt,
        "<|im_start|>system\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Q<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think></think>sure\n"
        "<tool_call>\n"
        "<function=f>\n"
        "<parameter=a>\n"
        "1\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "<tool_response>\n"
        "ok\n"
        "</tool_response>\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Q2<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n"),
       "granite 4.2, a truncated tool-call turn without a thought block: text as its template writes it");
    ta_tmpl = TMPL_NEMOTRON35;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Q\"},{\"role\":\"assistant\",\"content\":\" sure\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\": 1}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":\"Q2\"}]}");
    ck(ta_prompt && !strcmp(ta_prompt,
        "<|im_start|>system\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Q<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think></think> sure\n"
        "<tool_call>\n"
        "<function=f>\n"
        "<parameter=a>\n"
        "1\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "<tool_response>\n"
        "ok\n"
        "</tool_response>\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Q2<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n"),
       "nemotron 3.5, a truncated tool-call turn without a thought block: text as its template writes it");
    ta_tmpl = TMPL_HARMONY;
}

static void test_chat_resolvable_is_unchanged(void) {
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"time?\"},"
           "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call_1\","
           "\"type\":\"function\",\"function\":{\"name\":\"get_time\","
           "\"arguments\":\"{}\"}}]},"
           "{\"role\":\"tool\",\"tool_call_id\":\"call_1\","
           "\"content\":\"12:00\"}],"
           TA_TWO_TOOLS_CHAT "}");
    ta_expect_named("chat, resolvable tool_call_id", "get_time");
}

static void test_chat_explicit_name_is_unchanged(void) {
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"time?\"},"
           "{\"role\":\"tool\",\"name\":\"get_time\","
           "\"content\":\"12:00\"}],"
           TA_TWO_TOOLS_CHAT "}");
    ta_expect_named("chat, tool result carrying its own name", "get_time");
}

static void test_chat_refuses_non_json_tool_call_arguments(void) {
    ta_tmpl = TMPL_CHATML;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
           "{\"id\":\"call_1\",\"type\":\"function\",\"function\":{"
           "\"name\":\"get_weather\",\"arguments\":\"not-json\"}}]}]}"
    );
    ta_expect_bad_request("chat, non-JSON tool-call arguments", "arguments");
    ta_tmpl = TMPL_HARMONY;
}

static void test_chat_refuses_nameless_tool_call(void) {
    ta_tmpl = TMPL_CHATML;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"weather?\"},"
           "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
           "{\"id\":\"call_1\",\"type\":\"function\",\"function\":{"
           "\"arguments\":\"{}\"}}]}]}"
    );
    ta_expect_bad_request("chat, nameless tool call", "name");
    ta_tmpl = TMPL_HARMONY;
}

static void test_mistral_refuses_system_mid_history(void) {
    ta_tmpl = TMPL_MISTRAL;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"first\"},"
           "{\"role\":\"system\",\"content\":\"must obey\"},"
           "{\"role\":\"assistant\",\"content\":\"prior\"}]}"
    );
    ta_expect_bad_request("mistral, system mid-history", "system");
    ta_tmpl = TMPL_HARMONY;
}

static void test_llama2_refuses_consecutive_user_turns(void) {
    ta_tmpl = TMPL_LLAMA2;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"first\"},"
           "{\"role\":\"user\",\"content\":\"second\"}]}"
    );
    ta_expect_bad_request("llama2, consecutive user turns", "alternate");
    ta_tmpl = TMPL_HARMONY;
}

static void test_mistral_responses_refuses_consecutive_user_turns(void) {
    ta_tmpl = TMPL_MISTRAL;
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":["
           "{\"type\":\"message\",\"role\":\"user\",\"content\":\"first\"},"
           "{\"type\":\"message\",\"role\":\"user\",\"content\":\"second\"}]}"
    );
    ta_expect_bad_request("mistral responses, consecutive user turns",
                          "alternate");
    ta_tmpl = TMPL_HARMONY;
}

static void test_mistral_messages_refuses_consecutive_user_turns(void) {
    ta_tmpl = TMPL_MISTRAL;
    ta_run(handle_messages,
           "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
           "{\"role\":\"user\",\"content\":\"first\"},"
           "{\"role\":\"user\",\"content\":\"second\"}]}"
    );
    ta_expect_bad_request("mistral messages, consecutive user turns",
                          "alternate");
    ta_tmpl = TMPL_HARMONY;
}

static void test_mistral_tool_turn_does_not_mask_bad_prefix(void) {
    ta_tmpl = TMPL_MISTRAL;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"first\"},"
           "{\"role\":\"user\",\"content\":\"second\"},"
           "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
           "{\"id\":\"call_1\",\"type\":\"function\",\"function\":{"
           "\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},"
           "{\"role\":\"tool\",\"tool_call_id\":\"call_1\","
           "\"content\":\"sunny\"}]," TA_ONE_TOOL_CHAT "}"
    );
    ta_expect_bad_request("mistral chat, tool turn after bad prefix",
                          "alternate");
    ta_tmpl = TMPL_HARMONY;
}

static void test_qwen3_null_thinking_mode_uses_family_default(void) {
    ta_tmpl = TMPL_CHATML_THINK;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"enable_thinking\":null,\"messages\":["
           "{\"role\":\"user\",\"content\":\"question\"}]}"
    );
    ck(ta_prompt != NULL, "qwen3, null enable_thinking: a prompt was produced");
    ck(ta_prompt && strstr(ta_prompt, "<think>\n\n</think>") == NULL,
       "qwen3, null enable_thinking: null preserves the think-on default");
    ta_tmpl = TMPL_HARMONY;
}

static void test_qwen3_refuses_non_boolean_thinking_mode(void) {
    ta_tmpl = TMPL_CHATML_THINK;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"enable_thinking\":\"true\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"question\"}]}"
    );
    ta_expect_bad_request("qwen3, string enable_thinking", "enable_thinking");
    ta_tmpl = TMPL_HARMONY;
}

// ---------------------------------------------------------------------------
// CONTRACT: a tool call and its result, replayed as history, must serialize
// through the SAME model-native protocol on all three surfaces.
//
// This is review finding #4. Before it was fixed, /v1/chat/completions routed
// a replayed call through the family's native serializer (gemma4's
// format_argument, ornith's <tool_call><function=...>, muse's atem block) while
// /v1/responses and /v1/messages hard-coded the GENERIC
// '<|tool_call>call:NAME{json}<tool_call|>' on both surfaces -- so the SAME
// conversation, replayed, taught gemma4/ornith/muse a tool syntax they were
// never trained on, and tool RESULTS diverged the same way (no name, no
// <tool_response> wrap).
//
// The contract, per family: the native tool-CALL block and tool-RESULT block
// that the chat surface produces must appear BYTE-IDENTICALLY in the prompts
// the Responses and Messages surfaces build for the same logical conversation,
// and the generic form must be gone. The three logical conversations below are
// the same three turns (user question, one get_weather({city:Oslo}) call, one
// "sunny, 21C" result) written in each surface's own request vocabulary.

// The same three-turn conversation, one per surface. The slot template decides
// the protocol; the request bodies are fixed.
#define CT_CHAT_BODY \
    "{\"model\":\"m\",\"messages\":[" \
    "{\"role\":\"user\",\"content\":\"weather in Oslo?\"}," \
    "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call_1\"," \
    "\"type\":\"function\",\"function\":{\"name\":\"get_weather\"," \
    "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}}]}," \
    "{\"role\":\"tool\",\"tool_call_id\":\"call_1\"," \
    "\"content\":\"sunny, 21C\"}]," TA_ONE_TOOL_CHAT "}"
#define CT_RESP_BODY \
    "{\"model\":\"m\",\"input\":[" \
    "{\"type\":\"message\",\"role\":\"user\",\"content\":\"weather in Oslo?\"}," \
    "{\"type\":\"function_call\",\"call_id\":\"call_1\"," \
    "\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}," \
    "{\"type\":\"function_call_output\",\"call_id\":\"call_1\"," \
    "\"output\":\"sunny, 21C\"}]," TA_ONE_TOOL_RESP "}"
#define CT_MSG_BODY \
    "{\"model\":\"m\",\"max_tokens\":16,\"messages\":[" \
    "{\"role\":\"user\",\"content\":\"weather in Oslo?\"}," \
    "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\"," \
    "\"id\":\"call_1\",\"name\":\"get_weather\",\"input\":{\"city\":\"Oslo\"}}]}," \
    "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\"," \
    "\"tool_use_id\":\"call_1\",\"content\":\"sunny, 21C\"}]}]," \
    TA_ONE_TOOL_ANTH "}"

// The substring of `src` from the first `open` to the end of the following
// `close`, or NULL. This is the "protocol representation" the contract pins:
// the native tool-call / tool-result block, extracted from the reference
// (chat) prompt so it can be checked byte-for-byte in the others.
static char *ct_extract(const char *src, const char *open, const char *close) {
    if (!src) return NULL;
    const char *a = strstr(src, open);
    if (!a) return NULL;
    const char *b = strstr(a, close);
    if (!b) return NULL;
    b += strlen(close);
    size_t n = (size_t)(b - a);
    char *r = malloc(n + 1);
    if (!r) return NULL;
    memcpy(r, a, n);
    r[n] = 0;
    return r;
}

struct ct_family {
    const char *label;
    int   tmpl;
    const char *call_open, *call_close;   // the native tool-CALL block
    const char *res_open, *res_close;     // the native tool-RESULT block
    const char *generic_absent;           // must NOT survive in resp/msg, or NULL
};

static void ct_run_family(const struct ct_family *f) {
    ta_tmpl = f->tmpl;

    ta_run(handle_chat, CT_CHAT_BODY);
    char *chat = ta_prompt ? strdup(ta_prompt) : NULL;
    ta_run(handle_responses, CT_RESP_BODY);
    char *resp = ta_prompt ? strdup(ta_prompt) : NULL;
    ta_run(handle_messages, CT_MSG_BODY);
    char *msg = ta_prompt ? strdup(ta_prompt) : NULL;

    char what[192];
    snprintf(what, sizeof what, "%s: chat built a prompt", f->label);
    ck(chat != NULL, what);
    snprintf(what, sizeof what, "%s: responses built a prompt", f->label);
    ck(resp != NULL, what);
    snprintf(what, sizeof what, "%s: messages built a prompt", f->label);
    ck(msg != NULL, what);

    // The reference (chat) native blocks.
    char *call = ct_extract(chat, f->call_open, f->call_close);
    char *res  = ct_extract(chat, f->res_open, f->res_close);
    snprintf(what, sizeof what, "%s: chat emits the native tool-CALL block",
             f->label);
    ck(call != NULL, what);
    snprintf(what, sizeof what, "%s: chat emits the native tool-RESULT block",
             f->label);
    ck(res != NULL, what);

    // The contract: those exact bytes appear on the typed surfaces too.
    snprintf(what, sizeof what,
             "%s: /v1/responses replays the SAME tool-CALL bytes as chat",
             f->label);
    ck(call && resp && strstr(resp, call) != NULL, what);
    snprintf(what, sizeof what,
             "%s: /v1/messages replays the SAME tool-CALL bytes as chat",
             f->label);
    ck(call && msg && strstr(msg, call) != NULL, what);
    snprintf(what, sizeof what,
             "%s: /v1/responses replays the SAME tool-RESULT bytes as chat",
             f->label);
    ck(res && resp && strstr(resp, res) != NULL, what);
    snprintf(what, sizeof what,
             "%s: /v1/messages replays the SAME tool-RESULT bytes as chat",
             f->label);
    ck(res && msg && strstr(msg, res) != NULL, what);

    // And the generic syntax, where it differs from the native one, is gone.
    if (f->generic_absent) {
        snprintf(what, sizeof what,
                 "%s: /v1/responses no longer emits the generic '%s'",
                 f->label, f->generic_absent);
        ck(resp && strstr(resp, f->generic_absent) == NULL, what);
        snprintf(what, sizeof what,
                 "%s: /v1/messages no longer emits the generic '%s'",
                 f->label, f->generic_absent);
        ck(msg && strstr(msg, f->generic_absent) == NULL, what);
    }

    if (getenv("RUNNER_ATTR_TRACE")) {
        fprintf(stderr, "--- %s CHAT: %s\n", f->label, chat ? chat : "(null)");
        fprintf(stderr, "--- %s RESP: %s\n", f->label, resp ? resp : "(null)");
        fprintf(stderr, "--- %s MSG : %s\n", f->label, msg ? msg : "(null)");
    }
    free(chat); free(resp); free(msg); free(call); free(res);
    ta_tmpl = TMPL_HARMONY;
}

static void test_history_serialization_contract(void) {
    static const struct ct_family fams[] = {
        // Qwen: native JSON calls and grouped tool responses. The old generic
        // `<|tool_call>call:` spelling must never leak into history.
        { "chatml", TMPL_CHATML,
          "<tool_call>\n{\"name\": \"get_weather\"", "</tool_call>",
          "<tool_response>", "</tool_response>",
          "<|tool_call>call:get_weather" },
        // gemma4: native args are format_argument, not JSON. The generic JSON
        // args must be gone.
        { "gemma4", TMPL_GEMMA4,
          "<|tool_call>call:get_weather", "<tool_call|>",
          "<|tool_response>response:", "<tool_response|>",
          "{\"city\":\"Oslo\"}" },
        // ornith: <tool_call><function=...> for the call, <tool_response> for
        // the result; the generic '<|tool_call>call:' must be gone.
        { "ornith", TMPL_ORNITH,
          "<tool_call>\n<function=get_weather>", "</tool_call>",
          "<tool_response>", "</tool_response>",
          "<|tool_call>call:get_weather" },
        // granite 4.2: ornith's call and result shapes, framed by its own
        // renderer (the result is a plain tool turn the template wraps).
        { "granite42", TMPL_GRANITE42,
          "<tool_call>\n<function=get_weather>", "</tool_call>",
          "<tool_response>", "</tool_response>",
          "<|tool_call>call:get_weather" },
        // nemotron 3.5: granite 4.2's protocol, its own declarations.
        { "nemotron35", TMPL_NEMOTRON35,
          "<tool_call>\n<function=get_weather>", "</tool_call>",
          "<tool_response>", "</tool_response>",
          "<|tool_call>call:get_weather" },
        // qwen 3.8: ornith's shapes again, under its own renderer.
        { "qwen38", TMPL_QWEN38,
          "<tool_call>\n<function=get_weather>", "</tool_call>",
          "<tool_response>", "</tool_response>",
          "<|tool_call>call:get_weather" },
        // muse: the atem recipient/invoke block; result is a named tool_output.
        // The call marker is anchored to the recipient turn header so it pins
        // the REPLAYED call, not the identical-looking atem example inside the
        // native declaration block (which is present only on the chat surface;
        // declaration rendering is a separate axis this contract does not
        // touch).
        { "muse", TMPL_MUSE,
          "to=get_weather<|message|><atem:function_calls>",
          "</atem:function_calls>",
          "<tool_output name=\"get_weather\">", "</tool_output>",
          "<|tool_call>call:get_weather" },
        // mistral v0.3 and nemo: a [TOOL_CALLS] JSON list whose entry carries
        // a 9-character id, and a [TOOL_RESULTS] block naming the same id.
        // The extracted call and result include the id, so the three
        // surfaces must also agree on it.
        { "mistral", TMPL_MISTRAL,
          "[TOOL_CALLS] [{\"name\": \"get_weather\"", "}]",
          "[TOOL_RESULTS] {\"content\": ", "[/TOOL_RESULTS]",
          "<|tool_call>call:get_weather" },
        { "mistral-nemo", TMPL_MISTRAL_NEMO,
          "[TOOL_CALLS][{\"name\": \"get_weather\"", "}]",
          "[TOOL_RESULTS]{\"content\": ", "[/TOOL_RESULTS]",
          "<|tool_call>call:get_weather" },
        // harmony: already native before the fix -- guards it stays that way.
        { "harmony", TMPL_HARMONY,
          "<|start|>assistant to=functions.get_weather", "<|call|>",
          "<|start|>functions.get_weather to=assistant", "<|end|>",
          "<|tool_call>call:get_weather" },
    };
    for (size_t i = 0; i < sizeof fams / sizeof fams[0]; i++)
        ct_run_family(&fams[i]);
}

// CONTRACT (R2.4.10): the qwen35-family references trim every message's
// content (`|trim`, python's str.strip(), Unicode whitespace included), and so
// must every surface that flattens a message for them. The same conversation
// with whitespace padded round the system text, the user text and the tool
// result renders, on each of the three surfaces, exactly as it does unpadded;
// on a family whose reference does not trim (ChatML) the padding stays.
#define PC_SYS(p) p "Be brief." p
#define PC_USER(p) p "weather in Oslo?" p
#define PC_RES(p) p "sunny, 21C" p
#define PC_CHAT(p) \
    "{\"model\":\"m\",\"messages\":[" \
    "{\"role\":\"system\",\"content\":\"" PC_SYS(p) "\"}," \
    "{\"role\":\"user\",\"content\":\"" PC_USER(p) "\"}," \
    "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call_1\"," \
    "\"type\":\"function\",\"function\":{\"name\":\"get_weather\"," \
    "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}}]}," \
    "{\"role\":\"tool\",\"tool_call_id\":\"call_1\"," \
    "\"content\":\"" PC_RES(p) "\"}]," TA_ONE_TOOL_CHAT "}"
#define PC_RESP(p) \
    "{\"model\":\"m\",\"instructions\":\"" PC_SYS(p) "\",\"input\":[" \
    "{\"type\":\"message\",\"role\":\"user\",\"content\":\"" PC_USER(p) "\"}," \
    "{\"type\":\"function_call\",\"call_id\":\"call_1\"," \
    "\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}," \
    "{\"type\":\"function_call_output\",\"call_id\":\"call_1\"," \
    "\"output\":\"" PC_RES(p) "\"}]," TA_ONE_TOOL_RESP "}"
#define PC_MSG(p) \
    "{\"model\":\"m\",\"max_tokens\":16,\"system\":\"" PC_SYS(p) "\",\"messages\":[" \
    "{\"role\":\"user\",\"content\":\"" PC_USER(p) "\"}," \
    "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\"," \
    "\"id\":\"call_1\",\"name\":\"get_weather\",\"input\":{\"city\":\"Oslo\"}}]}," \
    "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\"," \
    "\"tool_use_id\":\"call_1\",\"content\":\"" PC_RES(p) "\"}]}]," \
    TA_ONE_TOOL_ANTH "}"
// ASCII whitespace and two Unicode spaces (U+00A0, U+3000)
#define PC_PAD " \\n\\t\\u00a0\\u3000 "

static void pc_surface(const char *label, void (*route)(slot_t *, sock_t, jv *),
                       const char *plain, const char *padded, bool trims) {
    ta_run(route, plain);
    char *a = ta_prompt ? strdup(ta_prompt) : NULL;
    ta_run(route, padded);
    char *b = ta_prompt ? strdup(ta_prompt) : NULL;
    char what[192];
    snprintf(what, sizeof what, "%s: both bodies built a prompt", label);
    ck(a && b, what);
    if (trims)
        snprintf(what, sizeof what, "%s: the padded conversation renders as the plain one", label);
    else
        snprintf(what, sizeof what, "%s: the padding stays on a family that does not trim", label);
    ck(a && b && (strcmp(a, b) == 0) == trims, what);
    if (getenv("RUNNER_ATTR_TRACE")) {
        fprintf(stderr, "--- %s PLAIN : %s\n", label, a ? a : "(null)");
        fprintf(stderr, "--- %s PADDED: %s\n", label, b ? b : "(null)");
    }
    free(a); free(b);
}

static void test_padded_content_contract(void) {
    static const struct { const char *label; int tmpl; bool trims; } fams[] = {
        { "ornith", TMPL_ORNITH, true },
        { "qwen35", TMPL_QWEN35, true },
        { "qwen36", TMPL_QWEN36, true },
        { "chatml", TMPL_CHATML, false },
    };
    for (size_t i = 0; i < sizeof fams / sizeof fams[0]; i++) {
        ta_tmpl = fams[i].tmpl;
        char l[64];
        snprintf(l, sizeof l, "%s chat", fams[i].label);
        pc_surface(l, handle_chat, PC_CHAT(""), PC_CHAT(PC_PAD), fams[i].trims);
        snprintf(l, sizeof l, "%s responses", fams[i].label);
        pc_surface(l, handle_responses, PC_RESP(""), PC_RESP(PC_PAD), fams[i].trims);
        snprintf(l, sizeof l, "%s messages", fams[i].label);
        pc_surface(l, handle_messages, PC_MSG(""), PC_MSG(PC_PAD), fams[i].trims);
    }
    ta_tmpl = TMPL_HARMONY;
}

// CONTRACT: the tool DECLARATION block -- the tools the client OFFERS the model
// -- must render in the family's model-native syntax on every surface, and
// byte-identically across them.
//
// This is the declaration-side twin of the #4 history-replay contract above,
// which deliberately scoped it out (see the muse note there: "declaration
// rendering is a separate axis this contract does not touch"). handle_chat sets
// env->proto (gemma4/atem) and passes the structured tools to render_prompt_alloc,
// so gemma-4 gets its `<|tool>declaration:...<tool|>` and muse its
// `<atem:...>` schema block. The typed surfaces (/v1/messages, /v1/responses)
// left those flags unset and handed render_prompt_alloc NULL, so they fell
// through to the GENERIC "You have these tools available..." block -- teaching
// gemma-4 and muse a declaration format they were never trained on. Harmony was
// already native on all three (env->proto == TP_HARMONY was the one they did set);
// Qwen uses its native `# Tools` / `<tools>` declaration and JSON
// `<tool_call>` protocol on all three surfaces.
//
// The three logical conversations are the same CT_*_BODY the replay contract
// uses: each declares one get_weather tool in its surface's own vocabulary, and
// the family's declaration renderer normalises them to the same bytes.
struct dc_family {
    const char *label;
    int   tmpl;
    const char *open, *close;   // delimit the native declaration block
    const char *generic_absent; // generic decl marker that must be gone, or NULL
};

static void dc_run_family(const struct dc_family *f) {
    ta_tmpl = f->tmpl;

    ta_run(handle_chat, CT_CHAT_BODY);
    char *chat = ta_prompt ? strdup(ta_prompt) : NULL;
    ta_run(handle_responses, CT_RESP_BODY);
    char *resp = ta_prompt ? strdup(ta_prompt) : NULL;
    ta_run(handle_messages, CT_MSG_BODY);
    char *msg = ta_prompt ? strdup(ta_prompt) : NULL;

    char what[192];
    snprintf(what, sizeof what, "%s: chat built a prompt", f->label);
    ck(chat != NULL, what);
    snprintf(what, sizeof what, "%s: responses built a prompt", f->label);
    ck(resp != NULL, what);
    snprintf(what, sizeof what, "%s: messages built a prompt", f->label);
    ck(msg != NULL, what);

    // The reference (chat) native declaration block, tool-specific bytes and
    // all, extracted so it can be checked byte-for-byte on the others.
    char *decl = ct_extract(chat, f->open, f->close);
    snprintf(what, sizeof what,
             "%s: chat emits the native tool-DECLARATION block", f->label);
    ck(decl != NULL, what);

    snprintf(what, sizeof what,
             "%s: /v1/responses declares tools with the SAME bytes as chat",
             f->label);
    ck(decl && resp && strstr(resp, decl) != NULL, what);
    snprintf(what, sizeof what,
             "%s: /v1/messages declares tools with the SAME bytes as chat",
             f->label);
    ck(decl && msg && strstr(msg, decl) != NULL, what);

    // The generic declaration block, where it differs from the native one, is
    // gone from the typed surfaces.
    if (f->generic_absent) {
        snprintf(what, sizeof what,
                 "%s: /v1/responses no longer emits the generic '%s'",
                 f->label, f->generic_absent);
        ck(resp && strstr(resp, f->generic_absent) == NULL, what);
        snprintf(what, sizeof what,
                 "%s: /v1/messages no longer emits the generic '%s'",
                 f->label, f->generic_absent);
        ck(msg && strstr(msg, f->generic_absent) == NULL, what);
    }

    if (getenv("RUNNER_ATTR_TRACE")) {
        fprintf(stderr, "--- %s DECL CHAT: %s\n", f->label, chat ? chat : "(null)");
        fprintf(stderr, "--- %s DECL RESP: %s\n", f->label, resp ? resp : "(null)");
        fprintf(stderr, "--- %s DECL MSG : %s\n", f->label, msg ? msg : "(null)");
    }
    free(chat); free(resp); free(msg); free(decl);
    ta_tmpl = TMPL_HARMONY;
}

static void test_declaration_rendering_contract(void) {
    static const struct dc_family fams[] = {
        // Qwen: `# Tools` prose and normalised function JSON between native
        // `<tools>` tags. The generic instruction must be gone.
        { "chatml", TMPL_CHATML,
          "<tools>", "</tools>",
          "You have these tools available" },
        // gemma4: `<|tool>declaration:NAME{...}<tool|>`. The generic block must
        // be gone.
        { "gemma4", TMPL_GEMMA4,
          "<|tool>declaration:get_weather", "<tool|>",
          "You have these tools available" },
        // muse: the atem JSON schema block. `// Function schemas` through the
        // trailing example pins the tool-specific bytes, not just the static
        // preamble. The generic block must be gone.
        { "muse", TMPL_MUSE,
          "// Function schemas", "</atem:function_calls>",
          "You have these tools available" },
        // mistral v0.3 and nemo: the [AVAILABLE_TOOLS] list before the last
        // user turn.
        { "mistral", TMPL_MISTRAL,
          "[AVAILABLE_TOOLS] [", "[/AVAILABLE_TOOLS]",
          "You have these tools available" },
        { "mistral-nemo", TMPL_MISTRAL_NEMO,
          "[AVAILABLE_TOOLS][", "[/AVAILABLE_TOOLS]",
          "You have these tools available" },
        // harmony: the `functions` TypeScript namespace -- already native on
        // all three before the fix; guards it stays that way.
        { "harmony", TMPL_HARMONY,
          "namespace functions {", "} // namespace functions", NULL },
    };
    for (size_t i = 0; i < sizeof fams / sizeof fams[0]; i++)
        dc_run_family(&fams[i]);
}

// ---- chat/completions: the TEXT-SPELLED call. A muse/gemma4 client that
// keeps its own history replays the assistant's tool call as the exact text
// the template spells: `<|tool_call>call:NAME{...}<tool_call|>`. That content
// NAMES the function precisely, so attributing the following result to it
// invents nothing -- unlike the id fallback this file's rule killed. The CI
// unix smoke pins the same shape from the wire (`looped == explicit`); the
// 2026-08-29 fail-closed change refused it by mistake because attribution
// consulted only tool_calls[] arrays.

// ---- /v1/messages: replayed reasoning and surface parity.
//
// A thinking-capable client replays the assistant's `thinking` blocks in the
// next turn. Whether those belong in the PROMPT is a per-family question, and
// the two vocabularies must answer it the same way for the same model: chat
// replays Harmony reasoning on the analysis channel out of reasoning_content,
// so a Messages client replaying the equivalent block has to get the same
// turn. Every other family strips prior thinking, which is what the python
// conformance suite pins (its fixture model is not Harmony).

static void test_messages_thinking_replays_on_harmony(void) {
    ta_tmpl = TMPL_HARMONY;
    ta_run(handle_messages,
           "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
           "{\"role\":\"user\",\"content\":\"hi\"},"
           "{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\","
           "\"thinking\":\"WEIGHING_THE_OPTIONS\",\"signature\":\"sig\"}]},"
           "{\"role\":\"user\",\"content\":\"go on\"}]}");
    ck(ta_prompt != NULL, "messages harmony thinking: a prompt was produced");
    ck(ta_prompt && strstr(ta_prompt, "WEIGHING_THE_OPTIONS") != NULL,
       "messages harmony thinking: the reasoning is replayed");
    ck(ta_prompt && strstr(ta_prompt, "<|channel|>analysis") != NULL,
       "messages harmony thinking: it is replayed on the analysis channel");
}

// Muse replays reasoning the way Meta's own template does: a `to=self` turn
// ending <|eom|>, before the answer or the call it led to, on all three
// surfaces (the lab, 2026-09-16: a to=self turn could never be byte-checked
// through the chat endpoint because the reasoning was dropped).
#define MUSE_SELF_TURN \
    "<|start|>assistant to=self<|message|>RATE_FIRST<|eom|>" \
    "<|start|>assistant to=get_weather<|message|><atem:function_calls>"

static void test_muse_replays_reasoning_as_a_self_turn(void) {
    ta_tmpl = TMPL_MUSE;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"weather in Oslo?\"},"
           "{\"role\":\"assistant\",\"reasoning_content\":\"RATE_FIRST\","
           "\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\","
           "\"function\":{\"name\":\"get_weather\","
           "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}}]},"
           "{\"role\":\"tool\",\"tool_call_id\":\"call_1\","
           "\"content\":\"sunny, 21C\"}]," TA_ONE_TOOL_CHAT "}");
    ck(ta_prompt != NULL, "muse chat reasoning_content: a prompt was produced");
    ck(ta_prompt && strstr(ta_prompt, MUSE_SELF_TURN) != NULL,
       "muse chat reasoning_content: a to=self turn ending <|eom|>, then the call");

    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":[{\"type\":\"message\","
           "\"role\":\"user\",\"content\":\"weather in Oslo?\"},"
           "{\"type\":\"reasoning\",\"id\":\"rs_1\",\"summary\":["
           "{\"type\":\"summary_text\",\"text\":\"RATE_FIRST\"}]},"
           "{\"type\":\"function_call\",\"call_id\":\"call_1\","
           "\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"},"
           "{\"type\":\"function_call_output\",\"call_id\":\"call_1\","
           "\"output\":\"sunny, 21C\"}]," TA_ONE_TOOL_RESP "}");
    ck(ta_prompt != NULL, "muse responses reasoning item: a prompt was produced");
    ck(ta_prompt && strstr(ta_prompt, MUSE_SELF_TURN) != NULL,
       "muse responses reasoning item: the same to=self turn as chat");

    ta_run(handle_messages,
           "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
           "{\"role\":\"user\",\"content\":\"weather in Oslo?\"},"
           "{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\","
           "\"thinking\":\"RATE_FIRST\",\"signature\":\"sig\"},"
           "{\"type\":\"tool_use\",\"id\":\"call_1\",\"name\":\"get_weather\","
           "\"input\":{\"city\":\"Oslo\"}}]},"
           "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
           "\"tool_use_id\":\"call_1\",\"content\":\"sunny, 21C\"}]}],"
           TA_ONE_TOOL_ANTH "}");
    ck(ta_prompt != NULL, "muse messages thinking: a prompt was produced");
    ck(ta_prompt && strstr(ta_prompt, MUSE_SELF_TURN) != NULL,
       "muse messages thinking: the same to=self turn as chat");
    ta_tmpl = TMPL_HARMONY;
}

// Every replayed Muse reasoning turn is one more rendered message: three
// assistant turns with reasoning_content and a call each must render all
// six turns (the array they go into was sized for Harmony's only; the
// third turn wrote past it).
static void test_muse_three_reasoning_turns_render_every_turn(void) {
    ta_tmpl = TMPL_MUSE;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"weather in Oslo?\"},"
           "{\"role\":\"assistant\",\"reasoning_content\":\"R_ONE\","
           "\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
           "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}}]},"
           "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"rainy\"},"
           "{\"role\":\"assistant\",\"reasoning_content\":\"R_TWO\","
           "\"tool_calls\":[{\"id\":\"c2\",\"type\":\"function\","
           "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Bergen\\\"}\"}}]},"
           "{\"role\":\"tool\",\"tool_call_id\":\"c2\",\"content\":\"sunny\"},"
           "{\"role\":\"assistant\",\"reasoning_content\":\"R_THREE\","
           "\"tool_calls\":[{\"id\":\"c3\",\"type\":\"function\","
           "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Tromso\\\"}\"}}]},"
           "{\"role\":\"tool\",\"tool_call_id\":\"c3\",\"content\":\"snow\"}],"
           TA_ONE_TOOL_CHAT "}");
    ck(ta_prompt != NULL, "muse three reasoning turns: a prompt was produced");
    ck(ta_prompt && strstr(ta_prompt, "to=self<|message|>R_ONE<|eom|>") != NULL,
       "muse three reasoning turns: the first self turn is rendered");
    ck(ta_prompt && strstr(ta_prompt, "to=self<|message|>R_TWO<|eom|>") != NULL,
       "muse three reasoning turns: the second self turn is rendered");
    ck(ta_prompt && strstr(ta_prompt, "to=self<|message|>R_THREE<|eom|>") != NULL,
       "muse three reasoning turns: the third self turn is rendered");
    ck(ta_prompt && strstr(ta_prompt, "<tool_output name=\"get_weather\">\nsnow") != NULL,
       "muse three reasoning turns: the last tool result is rendered after them");
    ta_tmpl = TMPL_HARMONY;
}

static void test_messages_thinking_dropped_off_harmony(void) {
    ta_tmpl = TMPL_CHATML;
    ta_run(handle_messages,
           "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
           "{\"role\":\"user\",\"content\":\"hi\"},"
           "{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\","
           "\"thinking\":\"WEIGHING_THE_OPTIONS\",\"signature\":\"sig\"}]},"
           "{\"role\":\"user\",\"content\":\"go on\"}]}");
    ck(ta_prompt != NULL, "messages chatml thinking: a prompt was produced");
    ck(ta_prompt && strstr(ta_prompt, "WEIGHING_THE_OPTIONS") == NULL,
       "messages chatml thinking: prior reasoning stays out of the prompt");
    ta_tmpl = TMPL_HARMONY;
}

// redacted_thinking is an opaque blob: nothing to replay on any family, and
// it must not become a turn of base64 the model reads as content.
static void test_messages_redacted_thinking_never_replays(void) {
    ta_tmpl = TMPL_HARMONY;
    ta_run(handle_messages,
           "{\"model\":\"m\",\"max_tokens\":16,\"messages\":["
           "{\"role\":\"user\",\"content\":\"hi\"},"
           "{\"role\":\"assistant\",\"content\":[{\"type\":"
           "\"redacted_thinking\",\"data\":\"QUFBQWRHVnpkQT09\"}]},"
           "{\"role\":\"user\",\"content\":\"go on\"}]}");
    ck(ta_prompt != NULL, "messages redacted: a prompt was produced");
    ck(ta_prompt && strstr(ta_prompt, "QUFBQWRHVnpkQT09") == NULL,
       "messages redacted: the opaque blob never reaches the prompt");
}

// ---- /v1/messages: the surface's OWN thinking control must reach the
// renderer. `thinking` was validated and then dropped: prompt construction
// read only enable_thinking, so thinking:{"type":"disabled"} rendered exactly
// like a request that said nothing about thinking at all. Under CHATML_THINK
// the two are distinguishable in the bytes -- OFF appends the closed block
// after the assistant header, DEFAULT (which is ON for this family) does not.

static void test_messages_thinking_disabled_reaches_renderer(void) {
    ta_tmpl = TMPL_CHATML_THINK;
    ta_run(handle_messages,
           "{\"model\":\"m\",\"max_tokens\":8,\"messages\":["
           "{\"role\":\"user\",\"content\":\"hi\"}],"
           "\"thinking\":{\"type\":\"disabled\"}}");
    ck(ta_prompt && strstr(ta_prompt, "<think>") != NULL,
       "messages thinking:disabled: the closed think block is rendered");
    ta_run(handle_messages,
           "{\"model\":\"m\",\"max_tokens\":8,\"messages\":["
           "{\"role\":\"user\",\"content\":\"hi\"}]}");
    ck(ta_prompt && strstr(ta_prompt, "<think>") == NULL,
       "messages thinking absent: the family default is untouched");
    // runner's cross-surface extension still works and is the fallback
    ta_run(handle_messages,
           "{\"model\":\"m\",\"max_tokens\":8,\"messages\":["
           "{\"role\":\"user\",\"content\":\"hi\"}],"
           "\"enable_thinking\":false}");
    ck(ta_prompt && strstr(ta_prompt, "<think>") != NULL,
       "messages enable_thinking:false: still honoured as the fallback");
    ta_tmpl = TMPL_HARMONY;
}

static void test_chat_text_spelled_call_resolves(void) {
    ta_tmpl = TMPL_MUSE;
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"go\"},"
           "{\"role\":\"assistant\",\"content\":"
           "\"<|tool_call>call:read_file{\\\"path\\\":\\\"a.c\\\"}<tool_call|>\"},"
           "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"data\"}]}");
    char msg[192];
    snprintf(msg, sizeof msg,
             "chat, text-spelled muse call: a prompt was produced");
    ck(ta_prompt != NULL, msg);
    snprintf(msg, sizeof msg,
             "chat, text-spelled muse call: result renders for read_file");
    ck(ta_prompt && strstr(ta_prompt,
       "<tool_output name=\"read_file\">") != NULL, msg);
    snprintf(msg, sizeof msg,
             "chat, text-spelled muse call: the id never becomes a name");
    ck(!ta_prompt || strstr(ta_prompt, "name=\"c1\"") == NULL, msg);
    ta_tmpl = TMPL_HARMONY;
}

static void test_chat_text_spelled_positional(void) {
    ta_tmpl = TMPL_MUSE;
    // two calls spelled in one assistant turn, two results: the k-th result
    // after the turn reports for the k-th spelled call
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"go\"},"
           "{\"role\":\"assistant\",\"content\":"
           "\"<|tool_call>call:get_time{}<tool_call|>"
           "<|tool_call>call:get_weather{}<tool_call|>\"},"
           "{\"role\":\"tool\",\"tool_call_id\":\"a\",\"content\":\"12:00\"},"
           "{\"role\":\"tool\",\"tool_call_id\":\"b\",\"content\":\"sunny\"}]}");
    char msg[192];
    snprintf(msg, sizeof msg,
             "chat, positional text calls: both results named in order");
    ck(ta_prompt && strstr(ta_prompt, "<tool_output name=\"get_time\">") != NULL &&
       strstr(ta_prompt, "<tool_output name=\"get_weather\">") != NULL, msg);
    ta_tmpl = TMPL_HARMONY;
}

static void test_chat_text_spelled_exhausted_refuses(void) {
    ta_tmpl = TMPL_MUSE;
    // one spelled call cannot attribute two results: past the spelled count
    // the rule stays fail-closed
    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":["
           "{\"role\":\"user\",\"content\":\"go\"},"
           "{\"role\":\"assistant\",\"content\":"
           "\"<|tool_call>call:read_file{}<tool_call|>\"},"
           "{\"role\":\"tool\",\"tool_call_id\":\"a\",\"content\":\"x\"},"
           "{\"role\":\"tool\",\"tool_call_id\":\"b\",\"content\":\"y\"}]}");
    ta_expect_refused("chat, more results than spelled calls");
    ta_tmpl = TMPL_HARMONY;
}

static void test_inkling_protocol_surface_limits(void) {
    ta_tmpl = TMPL_INKLING2;
    ta_run(handle_chat, "{\"messages\":[{\"role\":\"developer\",\"content\":\"x\"}]}");
    ta_expect_bad_request("Inkling developer", "Unknown message role");
    ta_run(handle_chat, "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\"}]}]}");
    ta_expect_bad_request("Inkling text path", "only text is accepted");
    ta_run(handle_responses, "{\"input\":\"Hello\"}");
    ta_expect_bad_request("Inkling Responses adapter", "/v1/chat/completions");
    ta_run(handle_messages, "{\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}");
    ta_expect_bad_request("Inkling Messages adapter", "/v1/chat/completions");
    ta_tmpl = TMPL_HARMONY;
}

static void test_muse_response_format_both_surfaces(void) {
    ta_tmpl = TMPL_MUSE;
    const char *sch =
        "{\"type\":\"object\",\"properties\":{"
        "\"z\":{\"type\":\"string\",\"description\":\"café <tag & 'q'>\"},"
        "\"a\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"examples\":[[1,2]]}"
        "},\"required\":[\"z\",\"a\"]}";
    const char *want =
        "In your final response to the user's latest message the output must adhere to the following json schema: "
        "{\"type\": \"object\", \"properties\": {\"z\": {\"type\": \"string\", \"description\": \"café <tag & 'q'>\"}, "
        "\"a\": {\"type\": \"array\", \"items\": {\"type\": \"integer\"}, \"examples\": [[1, 2]]}}, "
        "\"required\": [\"z\", \"a\"]}\n\n# Valid recipients:";

    char chat_body[1024], resp_body[1024];
    snprintf(chat_body, sizeof chat_body,
             "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
             "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"r\",\"schema\":%s}}}",
             sch);
    snprintf(resp_body, sizeof resp_body,
             "{\"model\":\"m\",\"input\":\"hi\","
             "\"text\":{\"format\":{\"type\":\"json_schema\",\"name\":\"r\",\"schema\":%s}}}",
             sch);
    ta_run(handle_chat, chat_body);
    char *chat_default = ta_prompt ? strdup(ta_prompt) : NULL;
    ta_run(handle_responses, resp_body);
    ck(chat_default && ta_prompt && strcmp(chat_default, ta_prompt) == 0 &&
       strstr(chat_default, want) != NULL,
       "muse json_schema default system matches across /v1/chat/completions and /v1/responses");
    free(chat_default);

    snprintf(chat_body, sizeof chat_body,
             "{\"model\":\"m\",\"messages\":[{\"role\":\"system\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"hi\"}],"
             "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"r\",\"schema\":%s}}}",
             sch);
    snprintf(resp_body, sizeof resp_body,
             "{\"model\":\"m\",\"instructions\":\"Be brief.\",\"input\":\"hi\","
             "\"text\":{\"format\":{\"type\":\"json_schema\",\"name\":\"r\",\"schema\":%s}}}",
             sch);
    ta_run(handle_chat, chat_body);
    char *chat_sys = ta_prompt ? strdup(ta_prompt) : NULL;
    ta_run(handle_responses, resp_body);
    ck(chat_sys && ta_prompt && strcmp(chat_sys, ta_prompt) == 0 &&
       strstr(chat_sys, want) != NULL,
       "muse json_schema caller system matches across /v1/chat/completions and /v1/responses");
    free(chat_sys);

    ta_run(handle_chat,
           "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
           "\"response_format\":{\"type\":\"json_object\"}}");
    ck(ta_prompt && strstr(ta_prompt, "must adhere") == NULL,
       "muse json_object adds no schema sentence");
    ta_run(handle_responses,
           "{\"model\":\"m\",\"input\":\"hi\",\"text\":{\"format\":{\"type\":\"json_object\"}}}");
    ck(ta_prompt && strstr(ta_prompt, "must adhere") == NULL,
       "muse responses json_object adds no schema sentence");
    ta_tmpl = TMPL_HARMONY;
}

#include "test_stdout.h"
// The schema belongs to generation on both surfaces. Only the publisher's
// prompt changes when the very same template is paired with student weights.
static void test_kvist_schema(void) {
    char text[16384];
    FILE *f = fopen("tests/fixtures/xyntetik-kvist-14b-chat_template.jinja", "rb");
    if (!f) { ck(0, "open Kvist template"); return; }
    size_t n = fread(text, 1, sizeof text, f);
    bool ok = n && n < sizeof text && !ferror(f);
    fclose(f);
    if (!ok) { ck(0, "read Kvist template"); return; }
    text[n] = 0;
    gguf_kv kv[] = {
        { .key="general.architecture", .type=GGUF_T_STR, .str={12, "muse-glimmer"} },
        { .key="tokenizer.chat_template", .type=GGUF_T_STR, .str={n, text} },
        { .key="muse-glimmer.block_count", .type=GGUF_T_U32, .v.u64=52 },
        { .key="muse-glimmer.embedding_length", .type=GGUF_T_U32, .v.u64=5760 },
        { .key="muse-glimmer.feed_forward_length", .type=GGUF_T_U32, .v.u64=10240 },
        { .key="muse-glimmer.attention.head_count", .type=GGUF_T_U32, .v.u64=24 },
        { .key="muse-glimmer.attention.head_count_kv", .type=GGUF_T_U32, .v.u64=2 },
        { .key="muse-glimmer.attention.key_length", .type=GGUF_T_U32, .v.u64=128 },
        { .key="muse-glimmer.attention.value_length", .type=GGUF_T_U32, .v.u64=128 },
    };
    model_t student = {0};
    student.gf.kv = kv;
    student.gf.n_kv = sizeof kv / sizeof kv[0];
    int old = SV.tmpl_override;
    ta_tmpl = TMPL_MUSE;
    for (int forced = 0; forced <= 1; forced++) {
        SV.tmpl_override = forced ? TMPL_MUSE : -1;
        for (int resp = 0; resp <= 1; resp++) {
            const char *body = resp
                ? "{\"model\":\"m\",\"input\":\"Hi\",\"text\":{\"format\":{\"type\":\"json_schema\","
                  "\"name\":\"answer\",\"schema\":{\"type\":\"object\"}}}}"
                : "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
                  "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"answer\","
                  "\"schema\":{\"type\":\"object\"}}}}";
            ta_run_model(resp ? handle_responses : handle_chat, body, &student);
            ck(ta_prompt && ta_schema_seen, "Kvist retains the generation schema");
            ck(ta_prompt && (strstr(ta_prompt, "output must adhere to the following json schema") != NULL) == forced,
               resp ? "Kvist Responses schema prompt" : "Kvist chat schema prompt");
        }
    }
    SV.tmpl_override = old;
    ta_tmpl = TMPL_HARMONY;
}

int main(void) {
    test_stdout_by_line();
    test_kvist_schema();
    test_inkling_protocol_surface_limits();
    test_history_serialization_contract();
    test_declaration_rendering_contract();
    test_padded_content_contract();
    test_responses_orphan_output_two_tools();
    test_responses_orphan_output_one_tool();
    test_responses_resolvable_is_unchanged();
    test_responses_unnamed_call_two_tools();
    test_responses_unnamed_call_one_tool();
    test_responses_unnamed_call_no_tools();
    test_responses_unnamed_call_two_tools_chatml();
    test_responses_unnamed_call_one_tool_chatml();
    test_responses_named_call_is_unchanged();
    test_responses_refuses_non_object_input_item();
    test_responses_refuses_unknown_input_item_type();
    test_messages_thinking_disabled_reaches_renderer();
    test_messages_thinking_replays_on_harmony();
    test_messages_thinking_dropped_off_harmony();
    test_muse_replays_reasoning_as_a_self_turn();
    test_muse_three_reasoning_turns_render_every_turn();
    test_muse_response_format_both_surfaces();
    test_messages_redacted_thinking_never_replays();
    test_chat_text_spelled_call_resolves();
    test_chat_text_spelled_positional();
    test_chat_text_spelled_exhausted_refuses();
    test_responses_replayed_reasoning_item();
    test_responses_muse15_replays_the_turn_it_wrote();
    test_messages_muse15_replays_the_turn_it_wrote();
    test_responses_muse15_replays_namespace_calls();
    test_responses_muse15_namespace_edges();
    test_responses_muse15_replay_undeclared_namespace();
    test_responses_refuses_malformed_message_item();
    test_responses_refuses_non_string_function_arguments();
    test_messages_orphan_result_two_tools();
    test_messages_orphan_result_one_tool();
    test_messages_resolvable_is_unchanged();
    test_messages_refuses_nested_image_in_tool_result();
    test_chat_unmatched_id_two_tools();
    test_chat_unmatched_id_is_refused_by_named_result_templates();
    test_chat_unmatched_id_one_tool();
    test_chat_no_id_at_all();
    test_chat_resolvable_is_unchanged();
    test_chat_nemotron35_renders_its_reference();
    test_chat_granite42_trims_a_truncated_call_turn();
    test_chat_explicit_name_is_unchanged();
    test_chat_refuses_non_json_tool_call_arguments();
    test_chat_refuses_nameless_tool_call();
    test_mistral_refuses_system_mid_history();
    test_llama2_refuses_consecutive_user_turns();
    test_mistral_responses_refuses_consecutive_user_turns();
    test_mistral_messages_refuses_consecutive_user_turns();
    test_mistral_tool_turn_does_not_mask_bad_prefix();
    test_qwen3_null_thinking_mode_uses_family_default();
    test_qwen3_refuses_non_boolean_thinking_mode();
    free(ta_prompt);
    fprintf(stderr, ta_fail ? "test-tool-attribution: FAILED\n"
                            : "test-tool-attribution: all checks passed\n");
    return ta_fail;
}
