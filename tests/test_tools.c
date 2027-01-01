// Strict tool-call envelope: OpenAI tools[] compiled into a discriminated
// union the sampler can enforce, and the generated envelope mapped back to
// OpenAI tool_calls.
//
// The point of the envelope is that the *schema engine* does the guaranteeing,
// so these tests do not stop at "the right JSON text was produced": every
// envelope is handed to schema_compile and driven through the same sval
// validator the sampler uses. A branch the validator would not enforce is a
// branch the model can escape.
#include "runner.h"
#include "json.h"
#include "fpenv.h"

#include <assert.h>
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Builder output carries prompt marks (tokenizer.h, PROMPT_RAW_OPEN): these
// tests compare the text the model reads, so every builder call is wrapped
// to lift the marks first. `(f)(...)` calls the real function past the macro.
static void strip_sb_(sbuf *b) { if (b && b->s) b->n = tok_strip_marks(b->s); }
#define assistant_calls_render(t, x, c, o, e) ((assistant_calls_render)(t, x, c, o, e), strip_sb_(o))
#define tool_history_render_for(t, c, s, o) ((tool_history_render_for)(t, c, s, o), strip_sb_(o))
#define tools_render_for(t, tl, o) ((tools_render_for)(t, tl, o), strip_sb_(o))
#define tools_render(tl, o) ((tools_render)(tl, o), strip_sb_(o))

static jv *parse(const char *s) {
    jv *v = json_parse(s, strlen(s));
    assert(v != NULL);
    return v;
}

// compile an envelope's schema the way the server does
static snode *compile(const tool_envelope *e) {
    jv *j = parse(e->schema_src);
    char err[192];
    snode *n = schema_compile(j, err, sizeof(err));
    if (!n) fprintf(stderr, "envelope did not compile: %s\n%s\n", err,
                    e->schema_src);
    jv_free(j);
    return n;
}

// does the compiled envelope accept this complete document?
static bool accepts(const snode *root, const char *doc) {
    sval v;
    sval_init(&v, root);
    for (int i = 0; doc[i]; i++) {
        if (!sval_feed(&v, doc + i, 1)) {
            if (getenv("RUNNER_SCHEMA_TRACE"))
                fprintf(stderr, "schema rejected byte %d (%#x), depth=%d "
                        "kind=%d phase=%d idx=%d pos=%d alive=%llu lit=%s in %s\n",
                        i, (unsigned char)doc[i], v.depth,
                        v.stack[v.depth - 1].node->kind,
                        v.stack[v.depth - 1].phase,
                        v.stack[v.depth - 1].idx,
                        v.stack[v.depth - 1].lit_pos,
                        (unsigned long long)v.stack[v.depth - 1].alive,
                        v.stack[v.depth - 1].node->n_lits
                            ? v.stack[v.depth - 1].node->lits[0] : "-",
                        doc);
            return false;
        }
    }
    return v.done || sval_at_raw_tail(&v);
}

// every byte admitted, complete or not: the negative form of accepts()
// for a prefix the grammar must refuse somewhere inside it
static bool feeds(const snode *root, const char *doc) {
    sval v;
    sval_init(&v, root);
    for (int i = 0; doc[i]; i++)
        if (!sval_feed(&v, doc + i, 1)) return false;
    return true;
}

// A JSON number has no terminator: after `<parameter=value>\n21` the newline
// both ends the number and opens the required `\n</parameter>`, so it is the
// protocol, not separator whitespace the engine may mask. It used to be
// masked (only the open number's own frame was asked), and a constrained
// Qwen3.8 that could not write its newline extended the number instead:
// a probe for 21 returned 2.1000000000000003e+101 (`21e100`), one for 13
// returned 13.000000000000002. Inside JSON the same newline after a number
// is a separator and stays maskable.
static void test_whitespace_after_a_native_number_is_protocol(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"reading\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"value\":{\"type\":\"number\"},\"unit\":{\"type\":\"string\",\"enum\":[\"C\",\"F\"]}},"
        "\"required\":[\"value\",\"unit\"]}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"count\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"n\":{\"type\":\"integer\"}},\"required\":[\"n\"]}}}]");
    char err[192];
    snode *xml = schema_compile_qwen_xml_turn(tools, false, NULL, NULL, false, err, sizeof err);
    assert(xml);
    static const char *const at_number[] = {
        "<tool_call>\n<function=reading>\n<parameter=value>\n21",
        "<tool_call>\n<function=reading>\n<parameter=value>\n21.5",
        "<tool_call>\n<function=count>\n<parameter=n>\n13",
    };
    for (size_t k = 0; k < sizeof at_number / sizeof *at_number; k++) {
        sval v;
        sval_init(&v, xml);
        assert(sval_feed(&v, at_number[k], (int)strlen(at_number[k])));
        assert(sval_ws_is_content(&v));       // the newline is the closing tag's
        assert(sval_feed(&v, "\n</parameter>\n", 14));
    }
    assert(accepts(xml, "<tool_call>\n<function=reading>\n<parameter=value>\n21\n</parameter>\n"
                        "<parameter=unit>\nC\n</parameter>\n</function>\n</tool_call>"));
    schema_free(xml);
    // the JSON spelling of the same call: there the newline is a separator
    snode *json = schema_compile_qwen_turn(tools, false, NULL, NULL, false, false, err, sizeof err);
    assert(json);
    sval w;
    sval_init(&w, json);
    const char *pre = "<tool_call>\n{\"name\": \"reading\", \"arguments\": {\"value\": 21";
    assert(sval_feed(&w, pre, (int)strlen(pre)));
    assert(!sval_ws_is_content(&w));
    schema_free(json);
    jv_free(tools);
}

static void test_atem_structured_tool_automaton(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"data.store\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"payload\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"integer\"}},\"required\":[\"x\"]},"
        "\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}},"
        "\"required\":[\"payload\",\"tags\"]}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"data.clear\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{},\"required\":[]}}}]"
    );
    char err[192];
    snode *root = schema_compile_atem_tools(tools, err, sizeof(err));
    if (!root) fprintf(stderr, "atem tools did not compile: %s\n", err);
    assert(root != NULL);
    assert(accepts(root,
        "<atem:function_calls>\n<atem:invoke name=\"data.store\">\n"
        "<atem:parameter name=\"payload\">{\"x\":2}</atem:parameter>\n"
        "<atem:parameter name=\"tags\">[\"a\",\"b\"]</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>"));
    assert(accepts(root,
        "<atem:function_calls>\n<atem:invoke name=\"data.clear\">\n"
        "</atem:invoke>\n</atem:function_calls>"));
    assert(!accepts(root,
        "<atem:function_calls>\n<atem:invoke name=\"data.store\">\n"
        "<atem:parameter name=\"tags\">[]</atem:parameter>\n"
        "<atem:parameter name=\"payload\">{\"x\":2}</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>"));
    assert(!accepts(root,
        "<atem:function_calls>\n<atem:invoke name=\"data.clear\">\n"
        "</atem:invoke>"));
    schema_free(root);
    jv_free(tools);
}

// R2.18.1, codex's read of #892: parameters that resolve to false admit no
// call. A one-member allOf of false (R2.18.1's collapse) and a root $ref to
// false (on main before it) are objects as sent, so the envelope builder's
// "must be an object" check passes them; the resolved false was then
// replaced by {"type":"object"}, and the native grammars, which read
// parameters.properties, saw a tool without parameters. Either the tool is
// refused or no call to it is admitted, on both paths.
static void test_tool_parameters_resolving_to_false_admit_no_call(void) {
    const char *params[] = {
        "{\"allOf\":[false]}",
        "{\"title\":\"p\",\"allOf\":[{\"$ref\":\"#/$defs/F\"}],\"$defs\":{\"F\":false}}",
        "{\"$ref\":\"#/$defs/F\",\"$defs\":{\"F\":false}}",
    };
    for (size_t i = 0; i < sizeof(params) / sizeof(*params); i++) {
        char src[512];
        snprintf(src, sizeof(src), "[{\"type\":\"function\",\"function\":{\"name\":\"pick\","
                 "\"parameters\":%s}}]", params[i]);
        jv *tools = parse(src);
        char err[192];
        tool_envelope e = {0};
        if (tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1) {
            jv *j = parse(e.schema_src);
            snode *root = schema_compile(j, err, sizeof(err));
            jv_free(j);
            if (root && accepts(root, "{\"tool\":\"pick\",\"args\":{}}")) {
                fprintf(stderr, "R2.18.1: parameters %s: the envelope admits a call with {} (%s)\n",
                        params[i], e.schema_src);
                assert(0);
            }
            schema_free(root);
            tool_envelope_free(&e);
        }
        snode *atem = schema_compile_atem_tools(tools, err, sizeof(err));
        if (atem && accepts(atem, "<atem:function_calls>\n<atem:invoke name=\"pick\">\n"
                                  "</atem:invoke>\n</atem:function_calls>")) {
            fprintf(stderr, "R2.18.1: parameters %s: the atem grammar admits an empty call\n", params[i]);
            assert(0);
        }
        schema_free(atem);
        jv_free(tools);
    }
}

// R2.18.1, codex's read of #892: the tool path normalises a wrapped schema
// with no $ref too (the resolver's copy is made for an allOf alone). The
// atem grammar reads parameters.properties from the JSON, so without the
// collapse a wrapped object read as a tool without parameters and an empty
// call was admitted although x is required.
static void test_atem_wrapped_parameters_without_ref(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"set\",\"parameters\":{"
        "\"title\":\"Set\",\"allOf\":[{\"type\":\"object\",\"properties\":{"
        "\"x\":{\"type\":\"integer\"}},\"required\":[\"x\"]}]}}}]");
    char err[192];
    snode *root = schema_compile_atem_tools(tools, err, sizeof(err));
    if (!root) fprintf(stderr, "R2.18.1: wrapped atem parameters did not compile: %s\n", err);
    assert(root != NULL);
    assert(accepts(root, "<atem:function_calls>\n<atem:invoke name=\"set\">\n"
                         "<atem:parameter name=\"x\">2</atem:parameter>\n"
                         "</atem:invoke>\n</atem:function_calls>"));
    assert(!accepts(root, "<atem:function_calls>\n<atem:invoke name=\"set\">\n"
                          "</atem:invoke>\n</atem:function_calls>"));
    assert(!accepts(root, "<atem:function_calls>\n<atem:invoke name=\"set\">\n"
                          "<atem:parameter name=\"x\">\"two\"</atem:parameter>\n"
                          "</atem:invoke>\n</atem:function_calls>"));
    schema_free(root);
    jv_free(tools);
}

static void test_atem_scalar_is_raw_until_parameter_close(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"notes.save\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"text\":{\"type\":\"string\"}},\"required\":[\"text\"]}}}]"
    );
    char err[192];
    snode *root = schema_compile_atem_tools(tools, err, sizeof(err));
    if (!root) fprintf(stderr, "raw atem tool did not compile: %s\n", err);
    assert(root != NULL);
    assert(accepts(root,
        "<atem:function_calls>\n<atem:invoke name=\"notes.save\">\n"
        "<atem:parameter name=\"text\">raw \"quotes\" and \\slashes"
        "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"));
    assert(!accepts(root,
        "<atem:function_calls>\n<atem:invoke name=\"notes.save\">\n"
        "<atem:parameter name=\"text\">unterminated\n"
        "</atem:invoke>\n</atem:function_calls>"));
    schema_free(root);
    jv_free(tools);
}

static void test_atem_json_scalar_schemas_are_enforced(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"set\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"level\":{\"type\":\"integer\",\"minimum\":5,\"maximum\":9},"
        "\"enabled\":{\"type\":\"boolean\"}},"
        "\"required\":[\"level\",\"enabled\"]}}}]"
    );
    char err[192];
    snode *root = schema_compile_atem_tools(tools, err, sizeof(err));
    if (!root) fprintf(stderr, "typed atem scalars did not compile: %s\n", err);
    assert(root != NULL);
    const char *head =
        "<atem:function_calls>\n<atem:invoke name=\"set\">\n"
        "<atem:parameter name=\"level\">";
    const char *middle =
        "</atem:parameter>\n<atem:parameter name=\"enabled\">";
    const char *tail =
        "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    char doc[512];
    snprintf(doc, sizeof(doc), "%s7%strue%s", head, middle, tail);
    assert(accepts(root, doc));
    snprintf(doc, sizeof(doc), "%s1.5%strue%s", head, middle, tail);
    assert(!accepts(root, doc));
    snprintf(doc, sizeof(doc), "%s100%strue%s", head, middle, tail);
    assert(!accepts(root, doc));
    snprintf(doc, sizeof(doc), "%s7%s1%s", head, middle, tail);
    assert(!accepts(root, doc));
    schema_free(root);
    jv_free(tools);
}

static void test_atem_unrepresentable_string_schema_uses_generic_envelope(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"save\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"text\":{\"type\":\"string\",\"minLength\":3}},"
        "\"required\":[\"text\"]}}}]"
    );
    tool_envelope e = {0};
    char err[192];
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    bool skip_generic = true;
    const jv *decl = tool_decl_native(TMPL_MUSE, true, true, tools, &e,
                                      &skip_generic);
    assert(decl == NULL);
    assert(!skip_generic);
    assert(e.proto == TP_MUSE_USER);
    snode *root = compile(&e);
    assert(root != NULL);
    assert(accepts(root, "{\"tool\":\"save\",\"args\":{\"text\":\"abc\"}}"));
    assert(!accepts(root, "{\"tool\":\"save\",\"args\":{\"text\":\"x\"}}"));
    schema_free(root);
    tool_envelope_free(&e);
    jv_free(tools);
}

static void test_atem_truncation_closes_started_call(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"notes.save\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"text\":{\"type\":\"string\"}},\"required\":[\"text\"]}}}]"
    );
    char err[192];
    snode *root = schema_compile_atem_tools(tools, err, sizeof(err));
    assert(root != NULL);
    const char *prefix =
        "<atem:function_calls>\n<atem:invoke name=\"notes.save\">\n"
        "<atem:parameter name=\"text\">half-written <";
    sval partial;
    sval_init(&partial, root);
    assert(sval_feed(&partial, prefix, (int)strlen(prefix)));
    char tail[512];
    int tail_n = sval_close(&partial, tail, sizeof(tail));
    assert(tail_n > 0);
    char full[1024];
    snprintf(full, sizeof(full), "%s%s", prefix, tail);
    assert(accepts(root, full));
    assert(strstr(full, "</atem:parameter>\n</atem:invoke>\n"
                        "</atem:function_calls>") != NULL);
    schema_free(root);
    jv_free(tools);
}

// Truncation INSIDE the tool name is the interesting one: the name is the
// discriminator, and the argument block that follows is chosen by it. The
// closer finishes the name from the surviving candidate, so it also has to
// record which one it picked -- otherwise the completed turn names one tool
// and carries another's parameters, and the validator that produced it
// refuses to read it back.
static void test_atem_truncation_inside_a_tool_name_picks_its_own_args(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"add\",\"parameters\":"
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},"
        "\"b\":{\"type\":\"integer\"}},\"required\":[\"a\",\"b\"]}}}]");
    char err[192];
    snode *root = schema_compile_atem_tools(tools, err, sizeof(err));
    assert(root != NULL);
    // "a" can only become "add" -- the second declared tool, not the first
    const char *prefix = "<atem:function_calls>\n<atem:invoke name=\"a";
    sval partial;
    sval_init(&partial, root);
    assert(sval_feed(&partial, prefix, (int)strlen(prefix)));
    char tail[512];
    int tail_n = sval_close(&partial, tail, sizeof(tail));
    assert(tail_n > 0);
    char full[1024];
    snprintf(full, sizeof(full), "%s%s", prefix, tail);
    if (!accepts(root, full)) fprintf(stderr, "closed turn: %s\n", full);
    assert(accepts(root, full));
    assert(strstr(full, "name=\"add\"") != NULL);
    assert(strstr(full, "name=\"a\"") != NULL);   // the parameter block's own
    assert(strstr(full, "name=\"city\"") == NULL);
    schema_free(root);
    jv_free(tools);
}

static void test_atem_buffered_maps_reasoning_and_multiple_calls(void) {
    tool_envelope e = {0};
    e.proto = TP_ATEM;
    const char *doc =
        " to=self<|message|>check both cities<|eom|><|start|>assistant"
        " to=weather.get<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"weather.get\">\n"
        "<atem:parameter name=\"city\">Oslo</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant"
        " to=weather.get<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"weather.get\">\n"
        "<atem:parameter name=\"city\">Bergen</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    sbuf content = {0}, calls = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &content, &calls) == 2);
    assert(content.n == 0);
    assert(calls.s && strstr(calls.s, "\"id\":\"call_0\""));
    assert(strstr(calls.s, "\"id\":\"call_1\""));
    assert(strstr(calls.s, "\\\"city\\\":\\\"Oslo\\\""));
    assert(strstr(calls.s, "\\\"city\\\":\\\"Bergen\\\""));
    free(content.s);
    free(calls.s);
}

static void test_atem_buffered_mapper_honors_nonterminated_length(void) {
    tool_envelope e = {.proto = TP_ATEM};
    const char *source =
        " to=ping<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"ping\">\n"
        "</atem:invoke>\n</atem:function_calls>";
    size_t n = strlen(source);
    char *doc = malloc(n);
    assert(doc != NULL);
    memcpy(doc, source, n); /* deliberately no trailing NUL */
    sbuf content = {0}, calls = {0};
    assert(tool_envelope_map(&e, doc, n, &content, &calls) == 1);
    assert(calls.s && strstr(calls.s, "\"name\":\"ping\""));
    free(doc); free(content.s); free(calls.s);
}

static void test_atem_header_discriminates_matching_invoke(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"data.store\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{},\"required\":[]}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"data.clear\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{},\"required\":[]}}}]"
    );
    char err[192];
    snode *root = schema_compile_atem_turn(
        tools, true, NULL, NULL, ATEM_TURN_DIRECT, err, sizeof(err));
    assert(root != NULL);
    assert(accepts(root, " to=data.store<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"data.store\">\n</atem:invoke>\n</atem:function_calls>"));
    assert(!accepts(root, " to=data.store<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"data.clear\">\n</atem:invoke>\n</atem:function_calls>"));
    assert(accepts(root, " to=user<|message|>plain answer<|eot|>"));
    schema_free(root);
    root = schema_compile_atem_turn(tools, false, "data.clear", NULL,
                                    ATEM_TURN_AFTER_REASONING,
                                    err, sizeof(err));
    assert(root != NULL);
    // after <|eom|> the model opens `<|start|>assistant to=NAME`; <|start|>
    // decodes to nothing, so the grammar's bytes begin at `assistant to=`
    assert(accepts(root, "assistant to=data.clear<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"data.clear\">\n</atem:invoke>\n</atem:function_calls>"));
    assert(!accepts(root, "data.clear<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"data.clear\">\n</atem:invoke>\n</atem:function_calls>"));
    schema_free(root);
    root = schema_compile_atem_turn(tools, false, "data.clear", NULL,
                                    ATEM_TURN_EITHER, err, sizeof(err));
    assert(root != NULL);
    assert(accepts(root, " to=data.clear<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"data.clear\">\n</atem:invoke>\n</atem:function_calls>"));
    assert(accepts(root, "assistant to=data.clear<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"data.clear\">\n</atem:invoke>\n</atem:function_calls>"));
    schema_free(root);
    jv_free(tools);
}

// The to=user free-text answer ends at the model's own stop token, which
// decodes to no bytes — the automaton's spelled `<|eot|>` sentinel never
// arrives on the byte stream. sval_at_raw_tail is what lets the engine accept
// a stop there; without it every native plain answer burned the full token
// budget and finished "length" (measured live 2026-08-11).
static void test_atem_stop_token_is_valid_at_the_raw_answer_tail(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"weather.get\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]"
    );
    char err[192];
    snode *root = schema_compile_atem_turn(
        tools, true, NULL, NULL, ATEM_TURN_DIRECT, err, sizeof(err));
    assert(root != NULL);

    sval v;
    sval_init(&v, root);
    const char *answer = " to=user<|message|>The answer is 391";
    assert(sval_feed(&v, answer, (int)strlen(answer)));
    assert(sval_at_raw_tail(&v));      // mid-answer: stop is a natural end

    sval_init(&v, root);
    const char *empty = " to=user<|message|>";
    assert(sval_feed(&v, empty, (int)strlen(empty)));
    assert(sval_at_raw_tail(&v));      // an empty answer is still an answer

    sval_init(&v, root);
    const char *header = " to=us";
    assert(sval_feed(&v, header, (int)strlen(header)));
    assert(!sval_at_raw_tail(&v));     // mid-header: stop would truncate it

    sval_init(&v, root);
    const char *param = " to=weather.get<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"weather.get\">\n"
        "<atem:parameter name=\"city\">Osl";
    assert(sval_feed(&v, param, (int)strlen(param)));
    assert(!sval_at_raw_tail(&v));     // a parameter value is NOT the tail:
                                       // close tags must still be emitted
    schema_free(root);
    jv_free(tools);
}

static void test_atem_declared_optional_parameters_are_constrained(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"search\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"query\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\"}},"
        "\"required\":[\"query\"]}}}]"
    );
    char err[192];
    snode *root = schema_compile_atem_turn(
        tools, true, NULL, NULL, ATEM_TURN_DIRECT, err, sizeof(err));
    assert(root != NULL);
    assert(accepts(root, " to=search<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"search\">\n"
        "<atem:parameter name=\"query\">muse</atem:parameter>\n"
        "<atem:parameter name=\"limit\">5</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>"));
    tool_envelope e = {.proto = TP_ATEM, .tools = tools};
    const char *doc = " to=search<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"search\">\n"
        "<atem:parameter name=\"query\">muse</atem:parameter>\n"
        "<atem:parameter name=\"limit\">5</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    sbuf content = {0}, calls = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &content, &calls) == 1);
    assert(calls.s && strstr(calls.s, "{\\\"query\\\":\\\"muse\\\",\\\"limit\\\":5}"));
    free(content.s); free(calls.s);
    schema_free(root);
    jv_free(tools);
}

static void test_atem_native_turn_preserves_optional_parameters(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"rank\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"first\":{\"type\":\"integer\"},"
        "\"middle\":{\"type\":\"integer\"},"
        "\"third\":{\"type\":\"integer\"}},"
        "\"required\":[\"first\",\"third\"]}}}]"
    );
    char err[192];
    snode *root = schema_compile_atem_turn(
        tools, false, NULL, NULL, ATEM_TURN_DIRECT, err, sizeof(err));
    if (!root) fprintf(stderr, "optional atem turn: %s\n", err);
    assert(root != NULL);

    const char *head = " to=rank<|message|><atem:function_calls>\n"
                       "<atem:invoke name=\"rank\">\n";
    const char *tail = "</atem:invoke>\n</atem:function_calls>";
    char doc[1024];
    snprintf(doc, sizeof(doc), "%s"
        "<atem:parameter name=\"first\">1</atem:parameter>\n"
        "<atem:parameter name=\"third\">3</atem:parameter>\n%s", head, tail);
    assert(accepts(root, doc));
    snprintf(doc, sizeof(doc), "%s"
        "<atem:parameter name=\"first\">1</atem:parameter>\n"
        "<atem:parameter name=\"middle\">2</atem:parameter>\n"
        "<atem:parameter name=\"third\">3</atem:parameter>\n%s", head, tail);
    assert(accepts(root, doc));
    snprintf(doc, sizeof(doc), "%s"
        "<atem:parameter name=\"middle\">2</atem:parameter>\n"
        "<atem:parameter name=\"third\">3</atem:parameter>\n%s", head, tail);
    assert(!accepts(root, doc));
    snprintf(doc, sizeof(doc), "%s"
        "<atem:parameter name=\"first\">1</atem:parameter>\n"
        "<atem:parameter name=\"middle\">2</atem:parameter>\n%s", head, tail);
    assert(!accepts(root, doc));
    snprintf(doc, sizeof(doc), "%s"
        "<atem:parameter name=\"first\">1</atem:parameter>\n"
        "<atem:parameter name=\"middle\">2</atem:parameter>\n"
        "<atem:parameter name=\"middle\">4</atem:parameter>\n"
        "<atem:parameter name=\"third\">3</atem:parameter>\n%s", head, tail);
    assert(!accepts(root, doc));

    schema_free(root);
    jv_free(tools);
}

// Muse's parallel turn: one to eight recipient calls in the model's trained
// form, `<|eom|><|start|>assistant` between calls and the turn's own stop
// after the last (the spelled `<|eot|>` here; the real token decodes to no
// bytes and is admitted at the gap). It was a fixed PAIR joined by a bare
// `assistant`, which refused the model's own separator.
static void test_atem_parallel_turn_constrains_one_to_eight_calls(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"weather.get\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]"
    );
    char err[192];
    snode *root = schema_compile_atem_parallel(tools, NULL, err, sizeof(err));
    assert(root != NULL);
    const char *one =
        " to=weather.get<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"weather.get\">\n"
        "<atem:parameter name=\"city\">Oslo</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    for (int n = 0; n <= 9; n++) {
        sbuf doc = {0};
        for (int k = 0; k < n; k++) {
            if (k) sb_lit(&doc, "<|eom|><|start|>assistant");
            sb_put(&doc, one, strlen(one));
        }
        sb_lit(&doc, "<|eot|>");
        bool ok = accepts(root, doc.s);
        if (ok != (n >= 1 && n <= NATIVE_PARALLEL_MAX_CALLS))
            fprintf(stderr, "atem parallel: %d calls %s\n", n, ok ? "accepted" : "refused");
        assert(ok == (n >= 1 && n <= NATIVE_PARALLEL_MAX_CALLS));
        free(doc.s);
    }
    // the old bare `assistant` join is no longer the protocol
    sbuf bare = {0};
    sb_put(&bare, one, strlen(one));
    sb_lit(&bare, "assistant");
    sb_put(&bare, one, strlen(one));
    assert(!feeds(root, bare.s));
    free(bare.s);
    // R6.68.42: a model that reasons before a required call closes its self
    // turn with <|eom|> and opens the call as `<|start|>assistant to=NAME`
    // (both controls decode to no bytes, so the grammar sees `assistant to=`).
    // The first call took only the direct ` to=` form: after the reasoning
    // every byte the model wanted was refused, only the byte-less controls
    // were legal, and the turn ran to max_tokens with no call (measured on a
    // 14B Muse-family model, tool_choice required). Either form opens the
    // first call; the calls after it keep the spelled separator.
    for (int n = 1; n <= NATIVE_PARALLEL_MAX_CALLS; n++) {
        sbuf doc = {0};
        sb_lit(&doc, "assistant");
        for (int k = 0; k < n; k++) {
            if (k) sb_lit(&doc, "<|eom|><|start|>assistant");
            sb_put(&doc, one, strlen(one));
        }
        sb_lit(&doc, "<|eot|>");
        assert(accepts(root, doc.s));
        free(doc.s);
    }
    assert(!feeds(root, "assistant to=user"));        // required: no answer branch
    assert(!feeds(root, "assistantassistant to="));
    schema_free(root); jv_free(tools);
}

static void test_muse_generic_envelope_is_constrained_behind_user_recipient(void) {
    jv *schema = parse(
        "{\"type\":\"object\",\"properties\":{\"tool\":{\"const\":\"ping\"},"
        "\"args\":{\"type\":\"object\",\"properties\":{},\"required\":[]}},"
        "\"required\":[\"tool\",\"args\"]}"
    );
    char err[192];
    snode *root = schema_compile_muse_user_payload(schema, err, sizeof(err));
    assert(root != NULL);
    assert(accepts(root,
        " to=user<|message|>{\"tool\":\"ping\",\"args\":{}}"));
    assert(accepts(root,
        "user<|message|>{\"tool\":\"ping\",\"args\":{}}"));
    assert(!accepts(root,
        " to=ping<|message|>{\"tool\":\"ping\",\"args\":{}}"));
    schema_free(root);
    jv_free(schema);

    jv *tools = parse("[{\"type\":\"function\",\"function\":{\"name\":\"ping\","
                      "\"parameters\":{\"type\":\"object\",\"properties\":{},"
                      "\"required\":[]}}}]");
    tool_envelope e;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    e.proto = TP_MUSE_USER;
    const char *doc = " to=user<|message|>{\"tool\":\"ping\",\"args\":{}}";
    sbuf content = {0}, calls = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &content, &calls) == 1);
    assert(calls.s && strstr(calls.s, "\"name\":\"ping\""));
    free(content.s); free(calls.s);

    size_t doc_n = strlen(doc);
    char *bounded = malloc(doc_n);
    assert(bounded != NULL);
    memcpy(bounded, doc, doc_n); /* deliberately no trailing NUL */
    content = (sbuf){0};
    calls = (sbuf){0};
    assert(tool_envelope_map(&e, bounded, doc_n, &content, &calls) == 1);
    assert(calls.s && strstr(calls.s, "\"name\":\"ping\""));
    free(bounded); free(content.s); free(calls.s);

    char *missing_header = malloc(2);
    assert(missing_header != NULL);
    memcpy(missing_header, "{}", 2); /* no marker and no trailing NUL */
    content = (sbuf){0};
    calls = (sbuf){0};
    assert(tool_envelope_map(&e, missing_header, 2, &content, &calls) == -1);
    free(missing_header); free(content.s); free(calls.s);

    tool_envelope_free(&e); jv_free(tools);
}

static void test_atem_auto_user_branch_honors_response_schema(void) {
    jv *tools = parse("[{\"type\":\"function\",\"function\":{\"name\":\"ping\","
                      "\"parameters\":{\"type\":\"object\",\"properties\":{},"
                      "\"required\":[]}}}]");
    jv *final = parse("{\"type\":\"object\",\"properties\":{"
                      "\"summary\":{\"type\":\"string\"}},"
                      "\"required\":[\"summary\"]}");
    char err[192];
    snode *root = schema_compile_atem_turn(
        tools, true, NULL, final, ATEM_TURN_EITHER, err, sizeof(err));
    assert(root != NULL);
    assert(accepts(root,
        " to=user<|message|>{\"summary\":\"ok\"}"));
    assert(!accepts(root,
        " to=user<|message|>{\"summary\":4}"));
    schema_free(root); jv_free(final); jv_free(tools);
}

static void test_atem_truncated_string_enum_recovers_closest_member(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"classify\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"label\":{\"type\":\"string\",\"enum\":[\"alpha\",\"beta\"]}},"
        "\"required\":[\"label\"]}}}]"
    );
    tool_envelope e = {.proto = TP_ATEM, .tools = tools};
    const char *doc = " to=classify<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"classify\">\n"
        "<atem:parameter name=\"label\">bet</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    sbuf content = {0}, calls = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &content, &calls) == 1);
    assert(calls.s && strstr(calls.s, "{\\\"label\\\":\\\"beta\\\"}"));
    free(content.s); free(calls.s); jv_free(tools);
}

static void test_atem_truncated_integer_respects_declared_bounds(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"set_level\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"level\":{\"type\":\"integer\",\"minimum\":5,\"maximum\":9}},"
        "\"required\":[\"level\"]}}}]"
    );
    tool_envelope e = {.proto = TP_ATEM, .tools = tools};
    const char *doc = " to=set_level<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"set_level\">\n"
        "<atem:parameter name=\"level\"></atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    sbuf content = {0}, calls = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &content, &calls) == 1);
    assert(calls.s && strstr(calls.s, "{\\\"level\\\":5}"));
    free(content.s); free(calls.s); jv_free(tools);
}

// R2.20: under an exclusive bound at 0 the recovered number was
// nextafter(0, ...), the smallest subnormal, a spelling json_parse refuses
// (ERANGE) and a flushing float mode reads as 0: a client that sent the call
// back in its history would be refused. It must read back, on the bound's
// side of 0, in both float modes (flush-to-zero set by hand as gcc's x86
// -ffast-math builds run).
static void tools_flush_to_zero(bool on) {
#if defined(__x86_64__) || defined(__i386__)
    fpenv_set(on ? (fpenv_get() | 0x8040u) : (fpenv_get() & ~0x8040u));
#elif defined(__aarch64__)
    fpenv_set(on ? (fpenv_get() | (1ull << 24)) : (fpenv_get() & ~(1ull << 24)));
#else
    (void)on;
#endif
}
static void test_atem_truncated_number_reads_back_inside_an_exclusive_bound(void) {
    // the last two: a narrow interval next to zero, whose readable values lie
    // under the 1e-307 the first fix fell back to
    const char *bounds[] = { "\"exclusiveMinimum\":0", "\"exclusiveMaximum\":0",
                             "\"exclusiveMinimum\":0,\"maximum\":5e-308",
                             "\"exclusiveMaximum\":0,\"minimum\":-5e-308" };
    const double lo[] = { 0, -1e308, 0, -5e-308 }, hi[] = { 1e308, 0, 5e-308, 0 };
    for (int mode = 0; mode < 2; mode++) {
        tools_flush_to_zero(mode == 1);
        for (int b = 0; b < 4; b++) {
            char src[512];
            snprintf(src, sizeof(src),
                "[{\"type\":\"function\",\"function\":{\"name\":\"set_rate\","
                "\"parameters\":{\"type\":\"object\",\"properties\":{"
                "\"rate\":{\"type\":\"number\",%s}},\"required\":[\"rate\"]}}}]", bounds[b]);
            jv *tools = parse(src);
            tool_envelope e = {.proto = TP_ATEM, .tools = tools};
            const char *doc = " to=set_rate<|message|><atem:function_calls>\n"
                "<atem:invoke name=\"set_rate\">\n"
                "<atem:parameter name=\"rate\">-</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>";
            sbuf content = {0}, calls = {0};
            assert(tool_envelope_map(&e, doc, strlen(doc), &content, &calls) == 1);
            const char *at = calls.s ? strstr(calls.s, "\\\"rate\\\":") : NULL;
            assert(at != NULL);
            at += strlen("\\\"rate\\\":");
            char num[64];
            size_t k = 0;
            while (at[k] && at[k] != '}' && k + 1 < sizeof(num)) { num[k] = at[k]; k++; }
            num[k] = 0;
            double v = 0;
            bool reads = json_number_text_ok(num, &v);
            // strictly off zero on the bound's side, and inside the far bound
            if (!reads || !(lo[b] == 0 ? v > 0 : v >= lo[b]) || !(hi[b] == 0 ? v < 0 : v <= hi[b])) {
                fprintf(stderr, "R2.20 (flush-to-zero %s): %s recovered %s (reads back %d)\n",
                        mode ? "on" : "off", bounds[b], num, reads);
                assert(0);
            }
            free(content.s); free(calls.s); jv_free(tools);
        }
    }
    tools_flush_to_zero(false);
}

// R2.19.1 (codex on #897): the atem recovery read the parameter's raw keys, so
// a number behind a $ref or a one-member allOf, which the compiler reads as
// the number it wraps, came back as the cut text in quotes, and a const or
// numeric enum came back as 0. Each shape is the forced close's: the recovery
// of a cut-off argument writes what the forced close writes for the same
// parameter (one decision), and that is the value below.
static void test_atem_recovery_reads_the_schema_the_forced_close_reads(void) {
    static const struct { const char *param, *defs, *want; } cases[] = {
        { "{\"$ref\":\"#/$defs/rate\"}", "\"rate\":{\"type\":\"number\",\"minimum\":10}", "10" },
        { "{\"allOf\":[{\"type\":\"number\",\"minimum\":10}]}", NULL, "10" },
        { "{\"allOf\":[{\"$ref\":\"#/$defs/rate\"}]}", "\"rate\":{\"type\":\"number\",\"exclusiveMaximum\":-2}", NULL },
        { "{\"type\":\"number\",\"const\":5}", NULL, "5" },
        { "{\"type\":\"number\",\"enum\":[3.5,7]}", NULL, "3.5" },
        { "{\"$ref\":\"#/$defs/level\"}", "\"level\":{\"type\":\"integer\",\"minimum\":5}", "5" },
        { "{\"allOf\":[{\"type\":\"integer\",\"maximum\":-4}]}", NULL, "-4" },
        { "{\"type\":\"integer\",\"const\":5}", NULL, "5" },
        { "{\"type\":\"integer\",\"enum\":[4,6]}", NULL, "4" },
    };
    int bad = 0;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        char params[1024], src[1400];
        snprintf(params, sizeof(params),
                 "{\"type\":\"object\",\"properties\":{\"rate\":%s},\"required\":[\"rate\"]%s%s%s}",
                 cases[c].param, cases[c].defs ? ",\"$defs\":{" : "",
                 cases[c].defs ? cases[c].defs : "", cases[c].defs ? "}" : "");
        // the forced close of {"rate": under the same parameters, as the
        // compiler reads them (local $refs inlined, one-member allOf collapsed)
        jv *pj = parse(params), *own = NULL;
        char err[256], suf[128] = "";
        jv *resolved = schema_resolve_refs(pj, &own, err, sizeof(err));
        snode *root = resolved ? schema_compile(resolved, err, sizeof(err)) : NULL;
        if (!root) { fprintf(stderr, "case %zu did not compile: %s\n", c, err); assert(0); }
        sval v;
        sval_init(&v, root);
        assert(sval_feed(&v, "{\"rate\":", 8));
        int k = sval_close(&v, suf, (int)sizeof(suf));
        assert(k > 1 && suf[k - 1] == '}');
        suf[k - 1] = 0;
        schema_free(root); jv_free(own); jv_free(pj);
        // the atem recovery of the same parameter, cut off
        snprintf(src, sizeof(src),
                 "[{\"type\":\"function\",\"function\":{\"name\":\"set_rate\",\"parameters\":%s}}]", params);
        jv *tools = parse(src);
        tool_envelope e = {.proto = TP_ATEM, .tools = tools};
        const char *doc = " to=set_rate<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"set_rate\">\n"
            "<atem:parameter name=\"rate\">-</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls>";
        sbuf content = {0}, calls = {0};
        assert(tool_envelope_map(&e, doc, strlen(doc), &content, &calls) == 1);
        const char *at = calls.s ? strstr(calls.s, "\\\"rate\\\":") : NULL;
        char got[128] = "-";
        if (at) {
            at += strlen("\\\"rate\\\":");
            size_t n = 0;
            while (at[n] && at[n] != '}' && n + 1 < sizeof(got)) { got[n] = at[n]; n++; }
            got[n] = 0;
        }
        const char *want = cases[c].want ? cases[c].want : suf;
        if (strcmp(suf, want) || strcmp(got, want)) {
            fprintf(stderr, "R2.19.1: parameter %s: the forced close writes %s, the atem recovery %s (want %s)\n",
                    cases[c].param, suf, got, want);
            bad++;
        }
        free(content.s); free(calls.s); jv_free(tools);
        // a whole number argument behind a wrapper is a number, not the
        // string it was mapped to when the wrapper hid the parameter's type
        if (strchr(cases[c].param, '$') || strstr(cases[c].param, "allOf")) {
            tools = parse(src);
            e = (tool_envelope){.proto = TP_ATEM, .tools = tools};
            const char *whole = " to=set_rate<|message|><atem:function_calls>\n"
                "<atem:invoke name=\"set_rate\">\n"
                "<atem:parameter name=\"rate\">-7</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>";
            sbuf c2 = {0}, t2 = {0};
            assert(tool_envelope_map(&e, whole, strlen(whole), &c2, &t2) == 1);
            if (!t2.s || !strstr(t2.s, "{\\\"rate\\\":-7}")) {
                fprintf(stderr, "R2.19.1: parameter %s: the whole argument -7 mapped to %s\n",
                        cases[c].param, t2.s ? t2.s : "(nothing)");
                bad++;
            }
            free(c2.s); free(t2.s); jv_free(tools);
        }
    }
    assert(bad == 0);
}

// R2.21: a cut-off argument of every JSON-spelled shape the atem grammar
// accepts is recovered as the forced close writes it: the parameter's fill
// (schema_fill), not a literal per type. The literals were false, {}, [] and
// null whatever the schema said, so a boolean const true came back false, an
// array with minItems as [], and an object with a required property as {}
// (codex, third finding on #897). Each value is compared parsed and dumped.
static char *dump_member(const char *doc, size_t n, const char *key) {
    jv *v = json_parse(doc, n);
    jv *m = jv_get(v, key);
    sbuf b = {0};
    if (m) jv_dump(m, &b);
    jv_free(v);
    return b.s;
}

static void test_atem_recovery_every_shape_the_grammar_accepts(void) {
    // each row is cut at "-" and, where given, at a prefix of its own type
    static const struct { const char *param, *defs, *cut; } cases[] = {
        { "{\"type\":\"boolean\",\"const\":true}", NULL, "tru" },
        { "{\"type\":\"boolean\",\"enum\":[true]}", NULL, NULL },
        { "{\"type\":\"null\"}", NULL, NULL },
        { "{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":3},\"minItems\":2}", NULL, "[1," },
        { "{\"type\":\"object\",\"properties\":{\"k\":{\"type\":\"integer\",\"minimum\":2}},\"required\":[\"k\"]}", NULL, "{\"k\":" },
        { "{\"$ref\":\"#/$defs/b\"}", "\"b\":{\"type\":\"boolean\",\"const\":true}", NULL },
        { "{\"allOf\":[{\"type\":\"array\",\"items\":{\"type\":\"number\",\"maximum\":-1},\"minItems\":1}]}", NULL, "[" },
        { "{\"type\":\"number\",\"minimum\":10}", NULL, "1e" },   // "1" is a whole number, kept
    };
    int bad = 0;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        char params[1024], src[1400], err[256];
        snprintf(params, sizeof(params),
                 "{\"type\":\"object\",\"properties\":{\"rate\":%s},\"required\":[\"rate\"]%s%s%s}",
                 cases[c].param, cases[c].defs ? ",\"$defs\":{" : "",
                 cases[c].defs ? cases[c].defs : "", cases[c].defs ? "}" : "");
        snprintf(src, sizeof(src),
                 "[{\"type\":\"function\",\"function\":{\"name\":\"set_rate\",\"parameters\":%s}}]", params);
        jv *tools = parse(src);
        // the shape is one the atem grammar accepts
        snode *atem = schema_compile_atem_tools(tools, err, sizeof(err));
        if (!atem) { fprintf(stderr, "R2.21: the atem grammar refuses %s: %s\n", cases[c].param, err); assert(0); }
        schema_free(atem);
        // the forced close of {"rate": under the same parameters
        jv *pj = parse(params);
        snode *root = schema_compile(pj, err, sizeof(err));
        assert(root);
        sval v;
        sval_init(&v, root);
        assert(sval_feed(&v, "{\"rate\":", 8));
        char suf[512], doc[600];
        int k = sval_close(&v, suf, (int)sizeof(suf));
        assert(k > 0);
        suf[k] = 0;
        int dn = snprintf(doc, sizeof(doc), "{\"rate\":%s", suf);
        char *want = dump_member(doc, (size_t)dn, "rate");
        schema_free(root); jv_free(pj);
        // the atem recovery of the same parameter, cut off
        const char *cuts[2] = { "-", cases[c].cut };
        for (int ci = 0; ci < 2 && cuts[ci]; ci++) {
            tool_envelope e = {.proto = TP_ATEM, .tools = tools};
            char cut[512];
            snprintf(cut, sizeof(cut), " to=set_rate<|message|><atem:function_calls>\n"
                     "<atem:invoke name=\"set_rate\">\n"
                     "<atem:parameter name=\"rate\">%s</atem:parameter>\n"
                     "</atem:invoke>\n</atem:function_calls>", cuts[ci]);
            sbuf content = {0}, calls = {0};
            int rc = tool_envelope_map(&e, cut, strlen(cut), &content, &calls);
            char *got = NULL;
            if (rc == 1 && calls.s) {
                jv *call = json_parse(calls.s, calls.n);
                const char *args = jv_str(jv_get(jv_get(call, "function"), "arguments"), "");
                got = dump_member(args, strlen(args), "rate");
                jv_free(call);
            }
            if (!want || !got || strcmp(want, got)) {
                fprintf(stderr, "R2.21: parameter %s cut at '%s': the forced close writes %s, the atem recovery %s (rc %d)\n",
                        cases[c].param, cuts[ci], want ? want : "(none)", got ? got : "(none)", rc);
                bad++;
            }
            free(got); free(content.s); free(calls.s);
        }
        free(want); jv_free(tools);
    }
    assert(bad == 0);
}

// R2.21 (the coordinator's question on #901): atem_map never sees a parameter
// whose schema the compiler refuses. Muse takes the atem protocol only when
// schema_atem_constrainable holds for every tool (tool_decl_native, template.c),
// and that compiles each JSON-spelled parameter with the compiler schema_fill
// uses. Otherwise the request keeps the generic envelope (TP_MUSE_USER), whose
// compile refuses the same schema, so the request is answered 400 ("unsupported
// tool schema", completion.c) before any turn starts. One row per type.
static void test_atem_map_never_sees_a_refused_parameter(void) {
    static const char *const refused[] = {
        "{\"type\":\"object\",\"properties\":{\"k\":{\"type\":\"string\",\"pattern\":\"(\"}}}",
        "{\"type\":\"array\",\"items\":{\"type\":\"string\",\"pattern\":\"(\"}}",
        "{\"type\":\"boolean\",\"not\":{\"const\":true}}",
        "{\"type\":\"null\",\"not\":{}}",
    };
    for (size_t i = 0; i < sizeof(refused) / sizeof(*refused); i++) {
        char src[1024];
        snprintf(src, sizeof(src),
                 "[{\"type\":\"function\",\"function\":{\"name\":\"save\",\"parameters\":"
                 "{\"type\":\"object\",\"properties\":{\"x\":%s},\"required\":[\"x\"]}}}]", refused[i]);
        jv *tools = parse(src);
        char err[192];
        jv *j = parse(refused[i]);
        snode *alone = schema_compile(j, err, sizeof(err));
        assert(alone == NULL);   // the compiler refuses the parameter's schema
        jv_free(j);
        tool_envelope e = {0};
        assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
        bool skip_generic = true;
        (void)tool_decl_native(TMPL_MUSE, true, true, tools, &e, &skip_generic);
        if (e.proto == TP_ATEM) {
            fprintf(stderr, "R2.21: %s took the atem protocol\n", refused[i]);
            assert(0);
        }
        assert(e.proto == TP_MUSE_USER);
        assert(compile(&e) == NULL);   // the generic envelope refuses it: no turn
        tool_envelope_free(&e);
        jv_free(tools);
    }
}

static const char *TOOLS =
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
      "\"description\":\"look up weather\",\"parameters\":{\"type\":\"object\","
      "\"properties\":{\"city\":{\"type\":\"string\"},"
      "\"units\":{\"enum\":[\"c\",\"f\"]}},\"required\":[\"city\",\"units\"]}}},"
     "{\"type\":\"function\",\"function\":{\"name\":\"add\","
      "\"parameters\":{\"type\":\"object\","
      "\"properties\":{\"a\":{\"type\":\"integer\"},\"b\":{\"type\":\"integer\"}},"
     "\"required\":[\"a\",\"b\"]}}}]";

static void test_ornith_native_tool_protocol(void) {
    jv *tools = parse(TOOLS);
    sbuf prompt = {0};
    tools_render_for(TMPL_ORNITH, tools, &prompt);
    assert(prompt.s != NULL);
    assert(strstr(prompt.s, "# Tools\n"));
    assert(strstr(prompt.s, "<tools>\n"));
    // SPACED, not compact: ornith.jinja:50 is `{{- tool | tojson }}`, and
    // jinja's tojson separates with `, ` and `: `. The compact spelling this
    // line used to assert was runner's own output, not the reference's.
    assert(strstr(prompt.s, "\"name\": \"get_weather\""));
    assert(strstr(prompt.s, "<function=example_function_name>"));
    assert(strstr(prompt.s, "<parameter=example_parameter_1>"));

    jv *history = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\",\\\"days\\\":2}\"}}]");
    sbuf replay = {0};
    tool_history_render_for(TMPL_ORNITH, history, false, &replay);
    assert(!strcmp(replay.s,
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nOslo\n</parameter>\n"
        "<parameter=days>\n2\n</parameter>\n"
        "</function>\n</tool_call>"));

    sbuf content = {0}, calls = {0};
    sb_lit(&content,
        "checking\n<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nOslo\n</parameter>\n"
        "<parameter=units>\n\"c\"\n</parameter>\n"
        "</function>\n</tool_call>");
    assert(tool_calls_parse_for(TMPL_ORNITH, &content, &calls) == 1);
    assert(content.n == strlen("checking\n"));

    char wrapped[1024];
    snprintf(wrapped, sizeof(wrapped), "[%.*s]", (int)calls.n, calls.s);
    jv *arr = parse(wrapped);
    jv *fn = jv_get(arr->items[0], "function");
    assert(!strcmp(jv_str(jv_get(fn, "name"), ""), "get_weather"));
    jv *args = parse(jv_str(jv_get(fn, "arguments"), ""));
    assert(!strcmp(jv_str(jv_get(args, "city"), ""), "Oslo"));
    assert(!strcmp(jv_str(jv_get(args, "units"), ""), "c"));

    jv_free(args);
    jv_free(arr);
    free(content.s);
    free(calls.s);
    free(prompt.s);
    free(replay.s);
    jv_free(history);
    jv_free(tools);
}

static void test_qwen_native_tool_protocol(void) {
    jv *tools = parse(TOOLS);
    sbuf prompt = {0};
    tools_render_for(TMPL_CHATML, tools, &prompt);
    assert(prompt.s != NULL);
    const char *qwen_head = "# Tools\n\nYou may call one or more functions ";
    assert(!strncmp(prompt.s, qwen_head, strlen(qwen_head)));
    assert(strstr(prompt.s, "<tools>\n"));
    assert(strstr(prompt.s, "\"name\": \"get_weather\""));
    assert(strstr(prompt.s,
        "<tool_call>\n{\"name\": <function-name>, "
        "\"arguments\": <args-json-object>}\n</tool_call>"));
    assert(!strstr(prompt.s, "<|tool_call>call:"));

    jv *history = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\",\\\"days\\\":2}\"}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"add\","
        "\"arguments\":\"{\\\"a\\\":1,\\\"b\\\":2}\"}}]");
    sbuf replay = {0};
    tool_history_render_for(TMPL_CHATML, history, false, &replay);
    assert(!strcmp(replay.s,
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
        "{\"city\": \"Oslo\", \"days\": 2}}\n</tool_call>\n"
        "<tool_call>\n{\"name\": \"add\", \"arguments\": "
        "{\"a\": 1, \"b\": 2}}\n</tool_call>"));

    sbuf content = {0}, calls = {0};
    sb_lit(&content,
        "checking\n<tool_call>\n{\"name\": \"get_weather\", "
        "\"arguments\": {\"city\": \"Oslo\", \"days\": 2}}\n"
        "</tool_call>");
    assert(tool_calls_parse_for(TMPL_CHATML, &content, &calls) == 1);
    assert(content.n == strlen("checking\n"));
    assert(strstr(calls.s, "\"name\":\"get_weather\""));
    assert(strstr(calls.s,
                  "{\\\"city\\\":\\\"Oslo\\\",\\\"days\\\":2}"));

    free(content.s); free(calls.s); free(prompt.s); free(replay.s);
    jv_free(history); jv_free(tools);
}

// A required/named parallel turn carries ONE TO EIGHT calls, then the stop
// marker, ending at the model's own stop token. Until 1.1.4 the native Qwen
// grammars compiled a fixed pair: one
// call could not end the turn and a third could not start. And without
// parallel_tool_calls the turn is exactly one call, which is what an agent
// bank omitting the flag got (Qwen3.8-Flash-Next, 396 turns, never more
// than one call, where llama.cpp and another engine made several in 123 and 103).
// What an absent parallel_tool_calls means (owner, 2026-10-09): several calls
// per turn, except on the families whose parallel grammar is still a fixed
// pair of calls, where it would force two on every turn.
static void test_parallel_default_per_family(void) {
    assert(tool_parallel_default(TMPL_QWEN38, NULL));
    assert(tool_parallel_default(TMPL_QWEN3_CODER, NULL));
    assert(tool_parallel_default(TMPL_CHATML, NULL));
    assert(tool_parallel_default(TMPL_GEMMA4, NULL));     // 1..N since 2026-10-09
    assert(tool_parallel_default(TMPL_MUSE, NULL));       // 1..N since 2026-10-09
    // OpenAI: auto/required allow several calls, a named function exactly one
    // (platform.openai.com function-calling guide, "Forced Function").
    jv *req_s = parse("\"required\"");
    jv *named = parse("{\"type\":\"function\",\"function\":{\"name\":\"f\"}}");
    jv *flat  = parse("{\"type\":\"function\",\"name\":\"f\"}");
    assert(tool_parallel_default(TMPL_CHATML, req_s));
    assert(!tool_parallel_default(TMPL_CHATML, named));
    assert(!tool_parallel_default(TMPL_QWEN38, flat));
    jv_free(req_s); jv_free(named); jv_free(flat);
}

// R4.26.19(d): a reasoning model closes its thought with `</think>` and then
// writes the template's own blank line before the call (Qwen3's chat template
// renders an assistant turn as `</think>\n\n` + content). A required or named
// native turn used to open on the literal `<tool_call>`, so that newline was
// vetoed and the model was pushed straight to the opener, off its own
// distribution. The first call now admits up to two newlines ahead of its
// opener and nothing else: no text, no third newline, no turn without a call.
static void test_native_first_call_admits_the_post_think_newlines(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    const char *json1 = "<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}\n</tool_call>";
    const char *xml1 = "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>";
    struct { const char *name; snode *root; const char *one; const char *end; } G[] = {
        { "qwen", schema_compile_qwen_turn(tools, false, NULL, NULL, false, false, err, sizeof err), json1, "" },
        { "qwen_parallel", schema_compile_qwen_parallel(tools, NULL, err, sizeof err), json1, "<|im_end|>" },
        { "qwen_xml", schema_compile_qwen_xml_turn(tools, false, NULL, NULL, false, err, sizeof err), xml1, "" },
        { "qwen_xml_parallel", schema_compile_qwen_xml_turn(tools, false, NULL, NULL, true, err, sizeof err), xml1, "<|im_end|>" },
    };
    static const char *const lead_ok[] = { "", "\n", "\n\n" };
    static const char *const lead_bad[] = { "\n\n\n", " ", "ok", "\nok\n" };
    for (size_t g = 0; g < sizeof G / sizeof *G; g++) {
        assert(G[g].root);
        for (size_t k = 0; k < sizeof lead_ok / sizeof *lead_ok; k++) {
            sbuf doc = {0};
            sb_put(&doc, lead_ok[k], strlen(lead_ok[k]));
            sb_put(&doc, G[g].one, strlen(G[g].one));
            sb_put(&doc, G[g].end, strlen(G[g].end));
            if (!accepts(G[g].root, doc.s))
                fprintf(stderr, "%s: lead %zu refused\n", G[g].name, k);
            assert(accepts(G[g].root, doc.s));
            free(doc.s);
        }
        for (size_t k = 0; k < sizeof lead_bad / sizeof *lead_bad; k++) {
            sbuf doc = {0};
            sb_put(&doc, lead_bad[k], strlen(lead_bad[k]));
            sb_put(&doc, G[g].one, strlen(G[g].one));
            assert(!feeds(G[g].root, doc.s));
            free(doc.s);
        }
        // newlines alone are not a turn: the call is still required
        assert(!accepts(G[g].root, "\n\n"));
        schema_free(G[g].root);
    }
    jv_free(tools);
}

static void test_native_parallel_turn_carries_one_to_eight_calls(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    const char *json1 = "<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}\n</tool_call>";
    const char *xml1 = "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>";
    // gemma4 joins its calls with no separator and ends the turn at <turn|>
    // (since 2026-10-09; it was a fixed pair before)
    const char *g4one = "<|tool_call>call:add{a:1,b:2}<tool_call|>";
    struct { const char *name; snode *root; const char *one; int tmpl; const char *sep, *end, *opener; } G[] = {
        { "qwen_parallel", schema_compile_qwen_parallel(tools, NULL, err, sizeof err), json1, TMPL_CHATML, "\n", "<|im_end|>", "<tool_call>" },
        { "qwen_xml_parallel", schema_compile_qwen_xml_turn(tools, false, NULL, NULL, true, err, sizeof err), xml1, TMPL_QWEN3_CODER, "\n", "<|im_end|>", "<tool_call>" },
        { "gemma4_parallel", schema_compile_gemma4_parallel(tools, NULL, err, sizeof err), g4one, TMPL_GEMMA4, "", "<turn|>", "<|tool_call>" },
    };
    for (size_t g = 0; g < sizeof G / sizeof *G; g++) {
        assert(G[g].root);
        for (int n = 0; n <= 9; n++) {
            sbuf doc = {0};
            for (int k = 0; k < n; k++) {
                if (k) sb_put(&doc, G[g].sep, strlen(G[g].sep));
                sb_put(&doc, G[g].one, strlen(G[g].one));
            }
            sb_put(&doc, G[g].end, strlen(G[g].end));
            bool ok = accepts(G[g].root, doc.s);
            if (ok != (n >= 1 && n <= NATIVE_PARALLEL_MAX_CALLS))
                fprintf(stderr, "%s: %d calls %s\n", G[g].name, n, ok ? "accepted" : "refused");
            assert(ok == (n >= 1 && n <= NATIVE_PARALLEL_MAX_CALLS));
            free(doc.s);
        }
        // between calls no more than a separator's worth of text
        sbuf bad = {0};
        sb_put(&bad, G[g].one, strlen(G[g].one));
        sb_lit(&bad, "\nand then ");
        sb_put(&bad, G[g].opener, strlen(G[g].opener));
        assert(!feeds(G[g].root, bad.s));
        free(bad.s);
        // every truncation after the first byte closes to a legal turn that
        // maps to whole calls (nothing generated closes to nothing)
        sbuf three = {0};
        for (int k = 0; k < 3; k++) {
            if (k) sb_put(&three, G[g].sep, strlen(G[g].sep));
            sb_put(&three, G[g].one, strlen(G[g].one));
        }
        sb_put(&three, G[g].end, strlen(G[g].end));
        tool_envelope e; bool skip = false;
        jv *required = parse("\"required\"");
        assert(tool_envelope_build_ex(tools, required, NULL, true, &e, err, sizeof err) == 1);
        tool_decl_native(G[g].tmpl, true, true, tools, &e, &skip);
        sbuf out = {0}, tc = {0};
        assert(tool_envelope_map(&e, three.s, three.n, &out, &tc) == 3);
        free(out.s); free(tc.s);
        for (size_t cut = 1; cut <= three.n; cut++) {
            sval v; sval_init(&v, G[g].root);
            if (!sval_feed(&v, three.s, (int)cut)) continue;
            char close[16384]; size_t n = sval_close(&v, close, sizeof close);
            assert(n != SIZE_MAX);
            sbuf whole = {0}, o = {0}, t = {0};
            sb_put(&whole, three.s, cut); sb_put(&whole, close, n);
            int mapped = tool_envelope_map(&e, whole.s, whole.n, &o, &t);
            if (mapped < 1)
                fprintf(stderr, "%s: cut %zu closed to [%.*s] maps %d\n", G[g].name, cut, (int)whole.n, whole.s, mapped);
            assert(mapped >= 1);
            free(whole.s); free(o.s); free(t.s);
        }
        tool_envelope_free(&e); jv_free(required); free(three.s); schema_free(G[g].root);
    }
    jv_free(tools);
}

static void test_qwen_native_turn_constrains_and_maps_calls(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    snode *root = schema_compile_qwen_turn(
        tools, true, NULL, NULL, /*allow_reasoning=*/false, true, err, sizeof(err));
    if (!root) fprintf(stderr, "qwen native turn: %s\n", err);
    assert(root != NULL);
    const char *doc =
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
        "{\"city\":\"Oslo\",\"units\":\"c\"}}\n</tool_call>";
    assert(accepts(root, doc));
    assert(!accepts(root,
        "<tool_call>\n{\"name\": \"invented\", \"arguments\": {}}\n"
        "</tool_call>"));
    assert(!accepts(root,
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
        "{\"city\":7,\"units\":\"c\"}}\n</tool_call>"));
    assert(accepts(root, "ordinary answer"));

    tool_envelope e;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    e.proto = TP_QWEN;
    e.tools = tools;
    sbuf content = {0}, calls = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &content, &calls) == 1);
    assert(content.n == 0);
    assert(strstr(calls.s, "\"name\":\"get_weather\""));
    assert(strstr(calls.s, "{\\\"city\\\":\\\"Oslo\\\","
                           "\\\"units\\\":\\\"c\\\"}"));

    free(content.s); free(calls.s);

    tool_envelope_free(&e);
    schema_free(root);
    jv_free(tools);
}

// The headline guarantee: the model cannot invent a tool name, cannot invent
// an argument key, and cannot get an argument's type wrong — the union is
// enforced during sampling rather than parsed hopefully afterward.
static void test_auto_envelope_constrains_names_and_arguments(void) {
    jv *tools = parse(TOOLS);
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    snode *root = compile(&e);
    assert(root != NULL);

    assert(accepts(root, "{\"tool\":\"get_weather\","
                         "\"args\":{\"city\":\"Oslo\",\"units\":\"c\"}}"));
    assert(accepts(root, "{\"tool\":\"add\",\"args\":{\"a\":1,\"b\":2}}"));
    // the final branch carries an ordinary assistant reply
    assert(accepts(root, "{\"tool\":\"final\",\"args\":{\"content\":\"hi\"}}"));

    // invented tool name
    assert(!accepts(root, "{\"tool\":\"rm_rf\",\"args\":{}}"));
    // right tool, wrong argument key
    assert(!accepts(root, "{\"tool\":\"add\",\"args\":{\"x\":1,\"b\":2}}"));
    // right tool, wrong argument type
    assert(!accepts(root, "{\"tool\":\"add\",\"args\":{\"a\":\"1\",\"b\":2}}"));
    // arguments belonging to the *other* branch
    assert(!accepts(root, "{\"tool\":\"add\",\"args\":{\"city\":\"Oslo\","
                          "\"units\":\"c\"}}"));
    // a required argument left out
    assert(!accepts(root, "{\"tool\":\"add\",\"args\":{\"a\":1}}"));

    schema_free(root);
    tool_envelope_free(&e);
    jv_free(tools);
}

// max_tokens can cut generation anywhere. sval_close must still produce a
// document that parses AND that the envelope itself accepts, or the caller
// receives a tool call it cannot execute.
static void test_truncated_call_stays_valid_and_executable(void) {
    jv *tools = parse(TOOLS);
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    snode *root = compile(&e);
    assert(root != NULL);

    const char *prefix = "{\"tool\":\"get_weather\",\"args\":{\"city\":\"Os";
    for (size_t cut = 1; cut <= strlen(prefix); cut++) {
        sval v;
        sval_init(&v, root);
        if (!sval_feed(&v, prefix, (int)cut)) continue; // not a reachable prefix
        char tail[512];
        int n = sval_close(&v, tail, sizeof(tail));
        assert(n >= 0);

        char doc[1024];
        snprintf(doc, sizeof(doc), "%.*s%s", (int)cut, prefix, tail);
        jv *parsed = json_parse(doc, strlen(doc));
        assert(parsed != NULL);          // valid JSON
        assert(accepts(root, doc));      // and still a legal envelope

        // and it maps back to something executable
        sbuf content = {0}, tc = {0};
        int rc = tool_envelope_map(&e, doc, strlen(doc), &content, &tc);
        assert(rc == 0 || rc == 1);
        if (rc == 1) assert(tc.n > 0);
        free(content.s);
        free(tc.s);
        jv_free(parsed);
    }
    schema_free(root);
    tool_envelope_free(&e);
    jv_free(tools);
}

static void test_tool_choice_required_removes_the_final_branch(void) {
    jv *tools = parse(TOOLS);
    jv *choice = parse("\"required\"");
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, choice, NULL, &e, err, sizeof(err)) == 1);
    snode *root = compile(&e);
    assert(root != NULL);

    assert(accepts(root, "{\"tool\":\"add\",\"args\":{\"a\":1,\"b\":2}}"));
    // "required" means a tool call is the only legal output
    assert(!accepts(root, "{\"tool\":\"final\",\"args\":{\"content\":\"hi\"}}"));

    schema_free(root);
    tool_envelope_free(&e);
    jv_free(choice);
    jv_free(tools);
}

static void test_tool_choice_named_leaves_exactly_one_branch(void) {
    jv *tools = parse(TOOLS);
    jv *choice = parse("{\"type\":\"function\",\"function\":{\"name\":\"add\"}}");
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, choice, NULL, &e, err, sizeof(err)) == 1);
    snode *root = compile(&e);
    assert(root != NULL);

    assert(accepts(root, "{\"tool\":\"add\",\"args\":{\"a\":1,\"b\":2}}"));
    assert(!accepts(root, "{\"tool\":\"get_weather\","
                          "\"args\":{\"city\":\"Oslo\",\"units\":\"c\"}}"));
    assert(!accepts(root, "{\"tool\":\"final\",\"args\":{\"content\":\"hi\"}}"));

    schema_free(root);
    tool_envelope_free(&e);
    jv_free(choice);
    jv_free(tools);
}

// "none" is not a constraint the envelope can express — it is the absence of
// tool calling — so the build declines strict mode rather than inventing one.
static void test_tool_choice_none_declines_strict_mode(void) {
    jv *tools = parse(TOOLS);
    jv *choice = parse("\"none\"");
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, choice, NULL, &e, err, sizeof(err)) == 0);
    jv_free(choice);
    jv_free(tools);

    // and no tools at all is likewise not an error, just not strict
    assert(tool_envelope_build(NULL, NULL, NULL, &e, err, sizeof(err)) == 0);
}

// tools and response_format in the same request: the caller's schema becomes
// the shape of the final branch, so "answer me in this JSON, or call a tool"
// is one union and both halves are guaranteed.
static void test_response_format_schema_becomes_the_final_branch(void) {
    jv *tools = parse(TOOLS);
    jv *final = parse("{\"type\":\"object\",\"properties\":"
                      "{\"answer\":{\"type\":\"string\"}},"
                      "\"required\":[\"answer\"]}");
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, NULL, final, &e, err, sizeof(err)) == 1);
    snode *root = compile(&e);
    assert(root != NULL);

    assert(accepts(root, "{\"tool\":\"final\",\"args\":{\"answer\":\"42\"}}"));
    assert(!accepts(root, "{\"tool\":\"final\",\"args\":{\"content\":\"42\"}}"));
    assert(accepts(root, "{\"tool\":\"add\",\"args\":{\"a\":1,\"b\":2}}"));

    // the final branch maps back as the caller's own JSON document, not as a
    // string field lifted out of it
    sbuf content = {0}, tc = {0};
    const char *doc = "{\"tool\":\"final\",\"args\":{\"answer\":\"42\"}}";
    assert(tool_envelope_map(&e, doc, strlen(doc), &content, &tc) == 0);
    assert(content.s && strstr(content.s, "\"answer\""));
    assert(tc.n == 0);
    free(content.s);
    free(tc.s);

    schema_free(root);
    tool_envelope_free(&e);
    jv_free(final);
    jv_free(tools);
}

static void test_map_produces_openai_tool_call_items(void) {
    jv *tools = parse(TOOLS);
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);

    sbuf content = {0}, tc = {0};
    const char *doc = "{\"tool\":\"get_weather\","
                      "\"args\":{\"city\":\"Oslo\",\"units\":\"c\"}}";
    assert(tool_envelope_map(&e, doc, strlen(doc), &content, &tc) == 1);
    assert(content.n == 0);           // no content alongside a tool call
    assert(tc.s != NULL);

    // the item must be a well-formed OpenAI tool_calls entry whose arguments
    // are a JSON *string* holding the argument document
    char wrapped[1024];
    snprintf(wrapped, sizeof(wrapped), "[%.*s]", (int)tc.n, tc.s);
    jv *arr = parse(wrapped);
    assert(arr->type == J_ARR && arr->n == 1);
    jv *fn = jv_get(arr->items[0], "function");
    assert(fn != NULL);
    assert(!strcmp(jv_str(jv_get(arr->items[0], "type"), ""), "function"));
    assert(jv_str(jv_get(arr->items[0], "id"), NULL) != NULL);
    assert(!strcmp(jv_str(jv_get(fn, "name"), ""), "get_weather"));
    const char *args = jv_str(jv_get(fn, "arguments"), NULL);
    assert(args != NULL);
    jv *parsed_args = parse(args);
    assert(!strcmp(jv_str(jv_get(parsed_args, "city"), ""), "Oslo"));

    jv_free(parsed_args);
    jv_free(arr);
    free(content.s);
    free(tc.s);

    // the final branch is content, not a call
    sbuf c2 = {0}, t2 = {0};
    const char *fdoc = "{\"tool\":\"final\",\"args\":{\"content\":\"hello\"}}";
    assert(tool_envelope_map(&e, fdoc, strlen(fdoc), &c2, &t2) == 0);
    assert(c2.s && !strncmp(c2.s, "hello", 5) && c2.n == 5);
    assert(t2.n == 0);
    free(c2.s);
    free(t2.s);

    tool_envelope_free(&e);
    jv_free(tools);
}

// ------------------------------------------------- streaming demultiplexer
//
// The streaming path cannot wait for the whole document, so the same mapping
// runs incrementally. These tests drive it ONE BYTE AT A TIME, which is the
// worst case a real token stream can produce and the one that catches a
// decision made on a boundary the parser happened to like.

typedef struct {
    sbuf reasoning, content, args, names; // names: calls, space-separated
    char name[64];             // the LAST call_begin, for single-call tests
    int  begins, ends;
    bool called;                // tool_stream_called() once feeding is done
} demux_log;

static int log_content(void *ud, const char *b, int n) {
    sb_put(&((demux_log *)ud)->content, b, n);
    return 0;
}
static int log_reasoning(void *ud, const char *b, int n) {
    sb_put(&((demux_log *)ud)->reasoning, b, n);
    return 0;
}
static int log_begin(void *ud, const char *name) {
    demux_log *l = ud;
    snprintf(l->name, sizeof(l->name), "%s", name);
    if (l->names.n) sb_lit(&l->names, " ");
    sb_put(&l->names, name, strlen(name));
    l->begins++;
    return 0;
}
static int log_args(void *ud, const char *b, int n) {
    sb_put(&((demux_log *)ud)->args, b, n);
    return 0;
}
static int log_end(void *ud) {
    ((demux_log *)ud)->ends++;
    return 0;
}

// feed `doc` in chunks of `step` bytes (0 == one byte at a time) and return
// what the sink saw
static void demux_step(const tool_envelope *e, const char *doc, size_t step,
                       demux_log *l) {
    memset(l, 0, sizeof(*l));
    tool_stream_sink sink = { l, log_reasoning, log_content,
                              log_begin, log_args, log_end, NULL };
    tool_stream s;
    tool_stream_init(&s, e, &sink);
    size_t len = strlen(doc);
    if (!step) step = 1;
    for (size_t i = 0; i < len; i += step) {
        size_t k = len - i < step ? len - i : step;
        assert(tool_stream_feed(&s, doc + i, (int)k) == 0);
    }
    assert(tool_stream_finish(&s) == 0);
    if (tool_stream_called(&s)) assert(l->begins >= 1);
    l->called = tool_stream_called(&s);
    tool_stream_free(&s);
}

static void demux(const tool_envelope *e, const char *doc, demux_log *l) {
    demux_step(e, doc, 1, l);
}

// a turn a budget or deadline cut: fed a byte at a time and finished as cut
static void demux_cut(const tool_envelope *e, const char *doc, demux_log *l) {
    memset(l, 0, sizeof(*l));
    tool_stream_sink sink = { l, log_reasoning, log_content,
                              log_begin, log_args, log_end, NULL };
    tool_stream s;
    tool_stream_init(&s, e, &sink);
    for (size_t i = 0; doc[i]; i++)
        assert(tool_stream_feed(&s, doc + i, 1) == 0);
    assert(tool_stream_finish_ex(&s, true) == 0);
    l->called = tool_stream_called(&s);
    tool_stream_free(&s);
}

static void log_free(demux_log *l) {
    free(l->reasoning.s);
    free(l->content.s);
    free(l->args.s);
    free(l->names.s);
}

// Nemotron Nano's native protocol (R2.4.4): one `<TOOLCALL>[...]</TOOLCALL>`
// block holding the turn's calls as a JSON list, in nvidia's template form.
static void test_nemotron_native_protocol(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    // the envelope: required takes the grammar, auto is parse-only
    tool_envelope e; bool skip = false;
    jv *required = parse("\"required\""), *autoc = parse("\"auto\"");
    assert(tool_envelope_build_ex(tools, required, NULL, true, &e, err, sizeof err) == 1);
    assert(tool_decl_native(TMPL_NEMOTRON, true, true, tools, &e, &skip) == tools);
    assert(skip && e.proto == TP_NEMOTRON && !e.parse_only && e.max_calls == NATIVE_PARALLEL_MAX_CALLS);
    tool_envelope ea; skip = false;
    assert(tool_envelope_build_ex(tools, autoc, NULL, true, &ea, err, sizeof err) == 1);
    tool_decl_native(TMPL_NEMOTRON, true, true, tools, &ea, &skip);
    assert(ea.proto == TP_NEMOTRON && ea.parse_only);
    tool_envelope_free(&ea);

    // the grammar: one to eight entries when parallel, exactly one when not
    const char *one = "{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}";
    snode *par = schema_compile_nemotron_turn(tools, NULL, true, err, sizeof err);
    snode *single = schema_compile_nemotron_turn(tools, NULL, false, err, sizeof err);
    assert(par && single);
    for (int n = 0; n <= 9; n++) {
        sbuf doc = {0};
        sb_lit(&doc, "<TOOLCALL>[");
        for (int k = 0; k < n; k++) {
            if (k) sb_lit(&doc, ", ");
            sb_put(&doc, one, strlen(one));
        }
        sb_lit(&doc, "]</TOOLCALL>");
        assert(accepts(par, doc.s) == (n >= 1 && n <= NATIVE_PARALLEL_MAX_CALLS));
        assert(accepts(single, doc.s) == (n == 1));
        free(doc.s);
    }
    // the blank line after </think> may lead the block; text may not
    sbuf lead = {0};
    sb_lit(&lead, "\n\n<TOOLCALL>["); sb_put(&lead, one, strlen(one)); sb_lit(&lead, "]</TOOLCALL>");
    assert(accepts(single, lead.s));
    assert(!feeds(single, "ok <TOOLCALL>["));
    assert(!feeds(single, "<TOOLCALL>[{\"name\": \"invented\""));
    free(lead.s);
    schema_free(par); schema_free(single);

    // the mapper and the stream read the same turn the same way
    const char *turn = "Let me add both.\n\n<TOOLCALL>[{\"name\": \"add\", \"arguments\": "
                       "{\"a\": 1, \"b\": 2}}, {\"name\": \"add\", \"arguments\": "
                       "{\"a\": 3, \"b\": 4}}]</TOOLCALL><SPECIAL_12>";
    sbuf content = {0}, tc = {0};
    assert(tool_envelope_map(&e, turn, strlen(turn), &content, &tc) == 2);
    assert(content.s && !strcmp(content.s, "Let me add both."));
    assert(strstr(tc.s, "\"id\":\"call_0\"") && strstr(tc.s, "\"id\":\"call_1\""));
    assert(strstr(tc.s, "{\\\"a\\\":3,\\\"b\\\":4}"));
    free(content.s); free(tc.s);
    static const size_t steps[] = { 1, 3, 64 };
    for (size_t i = 0; i < sizeof steps / sizeof *steps; i++) {
        demux_log l;
        demux_step(&e, turn, steps[i], &l);
        assert(l.content.s && !strcmp(l.content.s, "Let me add both."));
        assert(l.begins == 2 && l.ends == 2 && !strcmp(l.names.s, "add add"));
        assert(strstr(l.args.s, "{\"a\":1,\"b\":2}") && strstr(l.args.s, "{\"a\":3,\"b\":4}"));
        log_free(&l);
    }
    // a turn without a block is all content
    demux_log l;
    demux_step(&e, "Just text.<SPECIAL_12>", 1, &l);
    assert(l.content.s && !strcmp(l.content.s, "Just text.") && l.begins == 0);
    log_free(&l);
    tool_envelope_free(&e);
    jv_free(required); jv_free(autoc); jv_free(tools);
}


// Mistral v0.3 and Nemo's native protocol (R2.4.3): `[TOOL_CALLS]` and a JSON
// list of calls with no closing tag. The marker is a control token, so every
// choice is constrained, auto included.
static void test_mistral_native_protocol(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    jv *required = parse("\"required\""), *autoc = parse("\"auto\"");
    int tmpls[] = { TMPL_MISTRAL, TMPL_MISTRAL_NEMO };
    for (int t = 0; t < 2; t++) {
        tool_envelope e; bool skip = false;
        assert(tool_envelope_build_ex(tools, autoc, NULL, true, &e, err, sizeof err) == 1);
        assert(tool_decl_native(tmpls[t], true, true, tools, &e, &skip) == tools);
        assert(skip && e.proto == TP_MISTRAL && !e.parse_only);
        tool_envelope_free(&e);
    }
    // the v0.1 framing has no tool protocol: generic
    tool_envelope eg; bool skipg = false;
    assert(tool_envelope_build_ex(tools, autoc, NULL, true, &eg, err, sizeof err) == 1);
    assert(!tool_decl_native(TMPL_MISTRAL_V1, true, true, tools, &eg, &skipg));
    assert(!skipg && eg.proto == TP_GENERIC);
    tool_envelope_free(&eg);

    // required: the marker and one to eight entries, the list opened with or
    // without v0.3's space
    const char *one = "{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}";
    snode *par = schema_compile_mistral_turn(tools, false, NULL, NULL, true, err, sizeof err);
    snode *single = schema_compile_mistral_turn(tools, false, NULL, NULL, false, err, sizeof err);
    assert(par && single);
    for (int n = 0; n <= 9; n++) {
        sbuf doc = {0};
        sb_lit(&doc, n % 2 ? "[TOOL_CALLS] [" : "[TOOL_CALLS][");
        for (int k = 0; k < n; k++) {
            if (k) sb_lit(&doc, ", ");
            sb_put(&doc, one, strlen(one));
        }
        sb_lit(&doc, "]");
        assert(accepts(par, doc.s) == (n >= 1 && n <= NATIVE_PARALLEL_MAX_CALLS));
        assert(accepts(single, doc.s) == (n == 1));
        free(doc.s);
    }
    assert(!feeds(single, "ok [TOOL_CALLS]"));
    assert(!feeds(single, "[TOOL_CALLS][{\"name\": \"invented\""));
    schema_free(par); schema_free(single);

    // auto: prose to the stop, or prose handing off to the list
    snode *au = schema_compile_mistral_turn(tools, true, NULL, NULL, true, err, sizeof err);
    assert(au);
    assert(accepts(au, "Just text.</s>"));
    sbuf mixed = {0};
    sb_lit(&mixed, "Adding.[TOOL_CALLS]["); sb_put(&mixed, one, strlen(one)); sb_lit(&mixed, "]");
    assert(accepts(au, mixed.s));
    assert(!feeds(au, "Adding.[TOOL_CALLS][{\"name\": \"invented\""));
    free(mixed.s);
    schema_free(au);

    // the mapper and the stream read the same turn the same way
    tool_envelope e; bool skip = false;
    assert(tool_envelope_build_ex(tools, required, NULL, true, &e, err, sizeof err) == 1);
    tool_decl_native(TMPL_MISTRAL_NEMO, true, true, tools, &e, &skip);
    const char *turn = "[TOOL_CALLS][{\"name\": \"add\", \"arguments\": "
                       "{\"a\": 1, \"b\": [2]}}, {\"name\": \"add\", \"arguments\": "
                       "{\"a\": 3, \"b\": \"]\"}}]";
    sbuf content = {0}, tc = {0};
    assert(tool_envelope_map(&e, turn, strlen(turn), &content, &tc) == 2);
    assert(!content.n);
    assert(strstr(tc.s, "\"id\":\"call_0\"") && strstr(tc.s, "\"id\":\"call_1\""));
    assert(strstr(tc.s, "{\\\"a\\\":3,\\\"b\\\":\\\"]\\\"}"));
    free(content.s); free(tc.s);
    static const size_t steps[] = { 1, 3, 64 };
    for (size_t i = 0; i < sizeof steps / sizeof *steps; i++) {
        demux_log l;
        demux_step(&e, turn, steps[i], &l);
        assert(!l.content.n);
        assert(l.begins == 2 && l.ends == 2 && !strcmp(l.names.s, "add add"));
        assert(strstr(l.args.s, "{\"a\":1,\"b\":[2]}") && strstr(l.args.s, "{\"a\":3,\"b\":\"]\"}"));
        log_free(&l);
    }
    // prose before the marker is content; a turn without one is all content
    demux_log l;
    demux_step(&e, "Adding. [TOOL_CALLS] [{\"name\": \"add\", \"arguments\": {}}]", 2, &l);
    assert(l.content.s && !strcmp(l.content.s, "Adding.") && l.begins == 1);
    log_free(&l);
    demux_step(&e, "Just text.", 1, &l);
    assert(l.content.s && !strcmp(l.content.s, "Just text.") && l.begins == 0);
    log_free(&l);
    tool_envelope_free(&e);

    // ids: nine alphanumerics pass through, any other id maps to nine
    // base-36 characters, the same for a call and its result
    char a[10], b[10];
    mistral_call_id("abcDEF123", a);
    assert(!strcmp(a, "abcDEF123"));
    mistral_call_id("call_0", a);
    mistral_call_id("call_0", b);
    assert(strlen(a) == 9 && !strcmp(a, b));
    for (int i = 0; i < 9; i++) assert(isalnum((unsigned char)a[i]));
    mistral_call_id("call_1", b);
    assert(strcmp(a, b));
    jv_free(required); jv_free(autoc); jv_free(tools);
}

// Mistral's [SYSTEM_PROMPT] form (mistral3: Ministral 3 2512): a call is
// `[TOOL_CALLS]name[ARGS]{arguments}`, the next opening with its own marker,
// the turn closed by `</s>`. The markers are control tokens, so every choice
// is constrained, auto included.
static void test_mistral_sys_protocol(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    jv *required = parse("\"required\""), *autoc = parse("\"auto\"");
    tool_envelope e0; bool skip0 = false;
    assert(tool_envelope_build_ex(tools, autoc, NULL, true, &e0, err, sizeof err) == 1);
    assert(tool_decl_native(TMPL_MISTRAL_SYS, true, true, tools, &e0, &skip0) == tools);
    assert(skip0 && e0.proto == TP_MISTRAL_SYS && !e0.parse_only);
    tool_envelope_free(&e0);

    const char *one = "[TOOL_CALLS]add[ARGS]{\"a\": 1, \"b\": 2}";
    snode *par = schema_compile_msys_turn(tools, false, NULL, NULL, true, err, sizeof err);
    snode *single = schema_compile_msys_turn(tools, false, NULL, NULL, false, err, sizeof err);
    assert(par && single);
    for (int n = 0; n <= 9; n++) {
        sbuf doc = {0};
        for (int k = 0; k < n; k++) sb_put(&doc, one, strlen(one));
        sb_lit(&doc, "</s>");
        assert(accepts(par, doc.s) == (n >= 1 && n <= NATIVE_PARALLEL_MAX_CALLS));
        assert(accepts(single, doc.s) == (n == 1));
        free(doc.s);
    }
    // the turn can end on the model's own stop token after any call: a stop
    // decodes to no bytes, so the end must be a raw tail, not a literal
    // `</s>` (built that way, every turn ran to the eighth call)
    assert(accepts(single, one) && accepts(par, one));
    {
        sbuf two = {0};
        sb_put(&two, one, strlen(one)); sb_put(&two, one, strlen(one));
        assert(accepts(par, two.s) && !accepts(single, two.s));
        free(two.s);
    }
    assert(!feeds(single, "ok [TOOL_CALLS]"));
    assert(!feeds(single, "[TOOL_CALLS]invented"));
    assert(!feeds(single, "[TOOL_CALLS]add {"));
    schema_free(par); schema_free(single);
    // named: only that tool
    snode *named = schema_compile_msys_turn(tools, false, "add", NULL, false, err, sizeof err);
    assert(named && accepts(named, "[TOOL_CALLS]add[ARGS]{\"a\": 1, \"b\": 2}</s>"));
    schema_free(named);
    assert(!schema_compile_msys_turn(tools, false, "invented", NULL, false, err, sizeof err));

    // auto: prose to the stop, or prose handing off to the calls
    snode *au = schema_compile_msys_turn(tools, true, NULL, NULL, true, err, sizeof err);
    assert(au);
    assert(accepts(au, "Just text.</s>"));
    sbuf mixed = {0};
    sb_lit(&mixed, "Adding."); sb_put(&mixed, one, strlen(one)); sb_lit(&mixed, "</s>");
    assert(accepts(au, mixed.s));
    assert(!feeds(au, "Adding.[TOOL_CALLS]invented"));
    free(mixed.s);
    schema_free(au);

    // the mapper and the stream read the same turn the same way, a `}` inside
    // a string argument included
    tool_envelope e; bool skip = false;
    assert(tool_envelope_build_ex(tools, required, NULL, true, &e, err, sizeof err) == 1);
    tool_decl_native(TMPL_MISTRAL_SYS, true, true, tools, &e, &skip);
    const char *turn = "[TOOL_CALLS]add[ARGS]{\"a\": 1, \"b\": [2]}"
                       "[TOOL_CALLS]add[ARGS]{\"a\": 3, \"b\": \"}\"}</s>";
    sbuf content = {0}, tc = {0};
    assert(tool_envelope_map(&e, turn, strlen(turn), &content, &tc) == 2);
    assert(!content.n);
    assert(strstr(tc.s, "\"id\":\"call_0\"") && strstr(tc.s, "\"id\":\"call_1\""));
    assert(strstr(tc.s, "\"name\":\"add\""));
    assert(strstr(tc.s, "{\\\"a\\\": 3, \\\"b\\\": \\\"}\\\"}"));
    free(content.s); free(tc.s);
    static const size_t steps[] = { 1, 3, 64 };
    for (size_t i = 0; i < sizeof steps / sizeof *steps; i++) {
        demux_log l;
        demux_step(&e, turn, steps[i], &l);
        assert(!l.content.n);
        assert(l.begins == 2 && l.ends == 2 && !strcmp(l.names.s, "add add"));
        assert(strstr(l.args.s, "{\"a\": 1, \"b\": [2]}") && strstr(l.args.s, "{\"a\": 3, \"b\": \"}\"}"));
        log_free(&l);
    }
    // prose before the marker is content; a turn without one is all content
    demux_log l;
    demux_step(&e, "Adding.[TOOL_CALLS]add[ARGS]{}</s>", 2, &l);
    assert(l.content.s && !strcmp(l.content.s, "Adding.") && l.begins == 1);
    log_free(&l);
    demux_step(&e, "Just text.</s>", 1, &l);
    assert(l.content.s && !strcmp(l.content.s, "Just text.") && l.begins == 0);
    log_free(&l);
    tool_envelope_free(&e);
    jv_free(required); jv_free(autoc); jv_free(tools);
}

// Qwen3 (chatml-think) reasons BEFORE it calls a tool, and its reference
// template defaults thinking ON: runner emits the closed <think></think> block
// only when a caller explicitly turns thinking off, so in the default
// configuration the model produces the block itself. The turn grammar has to
// admit that, exactly as harmony and gemma4 admit theirs, or the constrained
// sampler forces a choice the family was never trained to make: think and
// forfeit the tool call, or call without thinking.
static void test_qwen_think_then_call_is_legal(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    snode *root = schema_compile_qwen_turn(
        tools, true, NULL, NULL, /*thinking=*/true, true, err, sizeof(err));
    assert(root != NULL);

    // reason first, then call: the ordinary Qwen3 agentic turn
    assert(accepts(root,
        "<think>\nthe user wants weather, I should call the tool\n</think>\n\n"
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
        "{\"city\":\"Oslo\",\"units\":\"c\"}}\n</tool_call>"));
    // reason first, then answer in plain text
    assert(accepts(root, "<think>\nno tool needed\n</think>\n\nhello<|im_end|>"));
    // and the un-thought forms stay legal, since thinking is not mandatory
    assert(accepts(root,
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
        "{\"city\":\"Oslo\",\"units\":\"c\"}}\n</tool_call>"));
    assert(accepts(root, "ordinary answer<|im_end|>"));
    // the tool name is still constrained inside a thought turn
    assert(!accepts(root,
        "<think>\nhmm\n</think>\n\n<tool_call>\n{\"name\": \"invented\", "
        "\"arguments\": {}}\n</tool_call>"));

    schema_free(root);
    jv_free(tools);
}

// Truncation recovery on the Qwen native protocol.
//
// This is the project's headline claim and every other native protocol pins
// it: a call cut off by the token budget still comes back as an executable
// tool_calls entry, because the grammar's closer finishes the document and
// the mapper accepts what the closer produced. gemma4's mapper goes further
// and treats its block close as OPTIONAL (see g4_one_call: "one cut off by a
// dropped connection may not [carry it], and the arguments are already
// complete either way"), which is the same property one layer down.
//
// Qwen was the newest native protocol and the only one with no truncation
// test, while being the only one whose mapper REQUIRES its close token. This
// walks every cut of a partial call through the real production path -
// sval_feed, sval_close, then map - and asserts the recovered call names the
// function it was calling.
static void test_qwen_truncation_stays_executable(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    snode *root = schema_compile_qwen_turn(
        tools, true, NULL, NULL, /*allow_reasoning=*/false, true, err, sizeof(err));
    assert(root != NULL);

    tool_envelope e;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    e.proto = TP_QWEN;
    e.tools = tools;

    const char *prefix = "<tool_call>\n{\"name\": \"get_weather\", "
                         "\"arguments\": {\"city\":\"Os";
    int recovered = 0;
    for (size_t cut = 1; cut <= strlen(prefix); cut++) {
        sval v;
        sval_init(&v, root);
        if (!sval_feed(&v, prefix, (int)cut)) continue; // unreachable prefix
        char tail[512];
        int n = sval_close(&v, tail, sizeof(tail));
        assert(n >= 0);

        char doc[1024];
        snprintf(doc, sizeof(doc), "%.*s%s", (int)cut, prefix, tail);
        assert(accepts(root, doc));   // the closer owes a legal document

        sbuf content = {0}, tc = {0};
        int rc = tool_envelope_map(&e, doc, strlen(doc), &content, &tc);
        assert(rc >= 0);
        if (rc == 1) {
            assert(tc.n > 0);
            assert(strstr(tc.s, "\"name\":\"get_weather\""));
            recovered++;
        }
        free(content.s);
        free(tc.s);
    }
    // a cut deep enough to have committed to the tool name must produce a
    // call; if none of them do, truncation recovery is not working here
    assert(recovered > 0);

    tool_envelope_free(&e);
    schema_free(root);
    jv_free(tools);
}

static void test_qwen_native_stream_boundaries(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    tool_envelope e;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    e.proto = TP_QWEN;
    e.tools = tools;
    const char *doc =
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
        "{\"city\":\"Oslo\",\"units\":\"c\"}}\n</tool_call>";
    for (size_t step = 1; step <= strlen(doc); step++) {
        demux_log log;
        demux_step(&e, doc, step, &log);
        assert(log.called && log.begins == 1 && log.ends == 1);
        assert(!strcmp(log.name, "get_weather"));
        assert(!strcmp(log.args.s,
                       "{\"city\":\"Oslo\",\"units\":\"c\"}"));
        assert(log.content.n == 0);
        log_free(&log);
    }
    const char *answer = "ordinary answer<|im_end|>";
    for (size_t step = 1; step <= strlen(answer); step++) {
        demux_log log;
        demux_step(&e, answer, step, &log);
        assert(!log.called);
        assert(!strcmp(log.content.s, "ordinary answer"));
        log_free(&log);
    }
    // the reference spelling after a thought is "</think>\n\n<tool_call>":
    // the content channel then starts with the blank lines, which the
    // buffered parser trims. The stream reads through them to the call, or
    // the same turn is a tool call buffered and plain text streamed.
    const char *spaced =
        "\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
        "{\"city\":\"Oslo\",\"units\":\"c\"}}\n</tool_call>";
    for (size_t step = 1; step <= strlen(spaced); step++) {
        demux_log log;
        demux_step(&e, spaced, step, &log);
        assert(log.called && log.begins == 1 && log.ends == 1);
        assert(!strcmp(log.name, "get_weather"));
        assert(log.content.n == 0);
        log_free(&log);
    }
    // whitespace that is not followed by a call stays text
    const char *spaced_text = "\n\nordinary answer<|im_end|>";
    for (size_t step = 1; step <= strlen(spaced_text); step++) {
        demux_log log;
        demux_step(&e, spaced_text, step, &log);
        assert(!log.called);
        assert(!strcmp(log.content.s, "\n\nordinary answer"));
        log_free(&log);
    }
    tool_envelope_free(&e);
    jv_free(tools);
}

// A turn that produced no visible bytes at all -- the model stopped on its
// end token straight away, or every token was a control token -- reaches
// tool_stream_finish with nothing held. The start states ask whether the
// (empty) head could still become a call opener, and that check used to run
// memcmp(NULL, lit, 0): undefined even at length zero (memcmp's pointers are
// declared nonnull, so the optimiser may drop later NULL checks), and fatal
// under -fsanitize=undefined, which is how the sanitized server died on the
// first tool-declaring qwen38 request (tests/test_sampling_defaults.py). The
// assertions hold on any build; the sanitized builds are what turn the old
// code red.
static void test_empty_turn_finishes_cleanly(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    tool_envelope e;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    e.tools = tools;
    const int protos[] = { TP_QWEN, TP_QWEN_XML, TP_GEMMA4 };
    for (size_t i = 0; i < sizeof(protos) / sizeof(*protos); i++) {
        e.proto = protos[i];
        demux_log log;
        demux_step(&e, "", 1, &log);
        assert(!log.called && log.begins == 0 && log.ends == 0);
        assert(log.content.n == 0 && log.reasoning.n == 0);
        log_free(&log);
    }
    tool_envelope_free(&e);
    jv_free(tools);
}

// the same property the SSE boundary matrix asserts one level up: what the
// client sees may not depend on where the token boundaries happened to fall
static void demux_every_split(const tool_envelope *e, const char *doc) {
    demux_log ref;
    demux_step(e, doc, 1, &ref);
    for (size_t step = 2; step <= strlen(doc) + 1; step++) {
        demux_log got;
        demux_step(e, doc, step, &got);
        assert(got.begins == ref.begins);
        assert(got.ends == ref.ends);
        assert(got.called == ref.called);
        assert(!strcmp(got.name, ref.name));
        assert(got.names.n == ref.names.n);
        assert(!got.names.n || !memcmp(got.names.s, ref.names.s, ref.names.n));
        assert(got.content.n == ref.content.n);
        assert(got.args.n == ref.args.n);
        assert(!got.content.n || !memcmp(got.content.s, ref.content.s, ref.content.n));
        assert(!got.args.n || !memcmp(got.args.s, ref.args.s, ref.args.n));
        log_free(&got);
    }
    log_free(&ref);
}

// The headline guarantee of Phase 2: a streamed call arrives as tool-call
// arguments, never as content, and never with a byte of envelope syntax.
static void test_stream_demux_never_leaks_the_envelope(void) {
    jv *tools = parse(TOOLS);
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);

    demux_log l;
    demux(&e, "{\"tool\":\"get_weather\","
              "\"args\":{\"city\":\"Oslo\",\"units\":\"c\"}}", &l);
    assert(l.begins == 1);
    assert(!strcmp(l.name, "get_weather"));
    assert(l.content.n == 0);          // no content alongside a call
    assert(l.args.s != NULL);
    // the concatenated deltas are exactly the argument document
    assert(!strcmp(l.args.s, "{\"city\":\"Oslo\",\"units\":\"c\"}"));
    log_free(&l);

    // the final branch is unescaped assistant text, and no call at all
    demux(&e, "{\"tool\":\"final\",\"args\":{\"content\":\"hi\\nthere\"}}", &l);
    assert(l.begins == 0);
    assert(l.args.n == 0);
    assert(l.content.s && !strcmp(l.content.s, "hi\nthere"));
    log_free(&l);

    tool_envelope_free(&e);
    jv_free(tools);
}

// A demux that decides differently depending on how the tokenizer happened to
// split the document would leak the envelope on some requests and not others.
static void test_stream_demux_is_boundary_independent(void) {
    jv *tools = parse(TOOLS);
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);

    demux_every_split(&e, "{\"tool\":\"add\",\"args\":{\"a\":1,\"b\":-20}}");
    demux_every_split(&e, "{\"tool\":\"final\",\"args\":"
                          "{\"content\":\"a \\\"quoted\\\" \\u00e5 tail\"}}");
    // whitespace the sampler is free to emit must not reach the client
    demux_every_split(&e, "{ \"tool\" : \"add\" , \"args\" : "
                          "{ \"a\" : 1 , \"b\" : 2 } }");

    demux_log l;
    demux(&e, "{ \"tool\" : \"add\" , \"args\" : { \"a\" : 1 , \"b\" : 2 } }", &l);
    assert(!strcmp(l.args.s, "{\"a\":1,\"b\":2}"));
    log_free(&l);

    // escapes are decoded exactly as the buffered mapper decodes them
    demux(&e, "{\"tool\":\"final\",\"args\":"
              "{\"content\":\"a \\\"q\\\" \\u00e5 \\ud83d\\ude00\"}}", &l);
    assert(!strcmp(l.content.s, "a \"q\" \xc3\xa5 \xf0\x9f\x98\x80"));
    log_free(&l);

    tool_envelope_free(&e);
    jv_free(tools);
}

static void test_atem_stream_demux_is_boundary_independent(void) {
    tool_envelope e = {0};
    e.proto = TP_ATEM;
    const char *doc =
        " to=notes.save<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"notes.save\">\n"
        "<atem:parameter name=\"text\">raw \"quote\"</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant"
        " to=notes.save<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"notes.save\">\n"
        "<atem:parameter name=\"text\">again</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    demux_every_split(&e, doc);
    demux_log l;
    demux(&e, doc, &l);
    assert(l.begins == 2);
    assert(!strcmp(l.name, "notes.save"));
    assert(l.content.n == 0);
    assert(l.args.s && !strcmp(l.args.s,
        "{\"text\":\"raw \\\"quote\\\"\"}{\"text\":\"again\"}"));
    log_free(&l);

    demux(&e, " to=user<|message|>plain answer<|eot|>", &l);
    assert(l.begins == 0 && l.args.n == 0);
    assert(l.content.s && !strcmp(l.content.s, "plain answer"));
    log_free(&l);
}

// R6.68.117: the turn's order decides, not the chunking. An answer to the
// user that closed with <|eot|> ended the turn there; bytes after it are past
// the turn. The reader looked for an invoke first, so when the answer's end
// and an invoke's opening arrived in one chunk it waited for the invoke to
// close, never gave the answer, and finished with a fault; byte by byte the
// same turn gave the answer. Found by the tool_stream fuzz target.
static void test_atem_an_answer_that_closed_ends_the_turn_in_any_chunking(void) {
    tool_envelope e = {0};
    e.proto = TP_ATEM;
    const char *doc = " to=user<|message|>done<|eot|><atem:invoke name=\"x";
    for (size_t step = 1; step <= strlen(doc); step++) {
        demux_log l;
        demux_step(&e, doc, step, &l);
        assert(l.begins == 0 && l.args.n == 0);
        assert(l.content.s && !strcmp(l.content.s, "done"));
        log_free(&l);
    }
    // the buffered reader of the same turn agrees
    sbuf content = {0}, calls = {0};
    int mapped = tool_envelope_map(&e, doc, strlen(doc), &content, &calls);
    assert(mapped == 0 && content.s && !strcmp(content.s, "done") && calls.n == 0);
    free(content.s); free(calls.s);
}

// R6.68.71: a value may spell the tag that closes its block. The grammar
// admits it (a raw value ends at its own delimiter, `</atem:parameter>` or
// `<|"|>`), so the reader must find the block's end by its structure, as the
// Qwen and Nemotron readers do. Both readers ended the block at the first
// closing tag, inside the value, and dropped the call with a fault.
static void test_a_value_may_spell_its_blocks_closing_tag(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"write\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"text\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}},"
        "\"required\":[\"text\"]}}}]");
    char err[192];
    tool_envelope e = {0};
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    e.tools = tools;

    e.proto = TP_ATEM;
    snode *root = schema_compile_atem_turn(tools, false, NULL, NULL,
                                           ATEM_TURN_DIRECT, err, sizeof err);
    assert(root);
    const char *muse =
        " to=write<|message|><atem:function_calls>\n<atem:invoke name=\"write\">\n"
        "<atem:parameter name=\"text\">close with </atem:invoke> here</atem:parameter>\n"
        "<atem:parameter name=\"n\">2</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    assert(accepts(root, muse));
    schema_free(root);
    for (size_t step = 1; step <= strlen(muse); step++) {
        demux_log l;
        demux_step(&e, muse, step, &l);
        assert(l.begins == 1 && l.ends == 1 && !strcmp(l.name, "write"));
        assert(!strcmp(l.args.s, "{\"text\":\"close with </atem:invoke> here\",\"n\":2}"));
        log_free(&l);
    }
    // an invoke the model never closed is still half a call, not a call
    {
        demux_log l = {0};
        tool_stream_sink sink = { &l, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
        tool_stream s;
        tool_stream_init(&s, &e, &sink);
        const char *open = " to=write<|message|><atem:function_calls>\n<atem:invoke name=\"write\">\n"
                           "<atem:parameter name=\"text\">a </atem:invoke> b";
        assert(tool_stream_feed(&s, open, (int)strlen(open)) == 0);
        assert(tool_stream_finish(&s) == -1 && l.begins == 0);
        tool_stream_free(&s);
        log_free(&l);
    }

    e.proto = TP_GEMMA4;
    root = schema_compile_gemma4_turn(tools, false, NULL, NULL, false, false, false, err, sizeof err);
    assert(root);
    const char *g4 =
        "<|tool_call>call:write{n:2,text:<|\"|>the block ends with <tool_call|> always<|\"|>}<tool_call|>"
        "<|tool_call>call:write{text:<|\"|>second<|\"|>}<tool_call|>";
    assert(accepts(root, "<|tool_call>call:write{n:2,text:<|\"|>the block ends with <tool_call|> always<|\"|>}<tool_call|>"));
    schema_free(root);
    for (size_t step = 1; step <= strlen(g4); step++) {
        demux_log l;
        demux_step(&e, g4, step, &l);
        assert(l.begins == 2 && l.ends == 2);
        assert(!strcmp(l.args.s, "{\"n\":2,\"text\":\"the block ends with <tool_call|> always\"}"
                                 "{\"text\":\"second\"}"));
        log_free(&l);
    }

    // The function XML of an auto turn is parsed, never constrained, and it
    // streams: the block went out of the held bytes at the first
    // `</tool_call>`, which here arrives inside the value, before the
    // parameter has closed. The buffered turn read the same bytes as a call.
    e.proto = TP_QWEN_XML;
    e.parse_only = true;
    e.max_calls = TOOL_STREAM_MAX_CALLS;
    const char *xml =
        "I will write it.\n\n<tool_call>\n<function=write>\n<parameter=text>\n"
        "a call ends with </tool_call> and\n</function> closes the function\n</parameter>\n"
        "<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>";
    for (size_t step = 1; step <= strlen(xml); step++) {
        demux_log l;
        demux_step(&e, xml, step, &l);
        assert(l.begins == 1 && l.ends == 1 && !strcmp(l.name, "write"));
        assert(!strcmp(l.args.s, "{\"text\":\"a call ends with </tool_call> and\\n"
                                 "</function> closes the function\",\"n\":2}"));
        assert(!strcmp(l.content.s, "I will write it.\n\n"));
        log_free(&l);
    }
    tool_envelope_free(&e);
    jv_free(tools);
}

// R6.68.72: a tool name or a parameter key is the caller's text, written into
// the family's call syntax. Where the syntax cannot carry it, the grammar
// made the model write a call its own reader then refused, for every call of
// that tool. A name inside a JSON string is escaped; a name or key the syntax
// has no spelling for is refused when the grammar is compiled, which sends
// the request to the generic envelope where the family has that fallback.
static int map_calls(int proto, jv *tools, const char *doc, sbuf *tc) {
    char err[192];
    tool_envelope e = {0};
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    e.proto = proto;
    e.tools = tools;
    sbuf content = {0};
    int rc = tool_envelope_map(&e, doc, strlen(doc), &content, tc);
    free(content.s);
    tool_envelope_free(&e);
    return rc;
}

static void test_names_and_keys_the_call_syntax_cannot_carry(void) {
    char err[256];
    // a name with a quote, in the JSON families: written escaped, read back
    jv *quoted = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"say \\\"hi\\\"\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]");
    static const char WANT[] = "\"name\":\"say \\\"hi\\\"\"";
    snode *root = schema_compile_qwen_turn(quoted, false, NULL, NULL, false, false, err, sizeof err);
    assert(root);
    const char *raw = "<tool_call>\n{\"name\": \"say \"hi\"\", \"arguments\": {}}\n</tool_call>";
    const char *esc = "<tool_call>\n{\"name\": \"say \\\"hi\\\"\", \"arguments\": {}}\n</tool_call>";
    assert(!feeds(root, raw) && accepts(root, esc));
    schema_free(root);
    sbuf tc = {0};
    assert(map_calls(TP_QWEN, quoted, esc, &tc) == 1 && strstr(tc.s, WANT));
    free(tc.s);

    root = schema_compile_nemotron_turn(quoted, NULL, false, err, sizeof err);
    assert(root);
    esc = "<TOOLCALL>[{\"name\": \"say \\\"hi\\\"\", \"arguments\": {}}]</TOOLCALL>";
    assert(accepts(root, esc));
    assert(!feeds(root, "<TOOLCALL>[{\"name\": \"say \"hi\"\", \"arguments\": {}}]</TOOLCALL>"));
    schema_free(root);
    tc = (sbuf){0};
    assert(map_calls(TP_NEMOTRON, quoted, esc, &tc) == 1 && strstr(tc.s, WANT));
    free(tc.s);
    jv_free(quoted);

    // the [SYSTEM_PROMPT] form writes the name bare before [ARGS]: a space
    // in it is read back, a bracket has no spelling and is refused by name
    jv *spaced = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"get weather\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]");
    root = schema_compile_msys_turn(spaced, false, NULL, NULL, false, err, sizeof err);
    assert(root);
    assert(accepts(root, "[TOOL_CALLS]get weather[ARGS]{}"));
    schema_free(root);
    tc = (sbuf){0};
    assert(map_calls(TP_MISTRAL_SYS, spaced, "[TOOL_CALLS]get weather[ARGS]{}", &tc) == 1);
    assert(strstr(tc.s, "\"name\":\"get weather\""));
    free(tc.s);
    jv_free(spaced);
    jv *bracket = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"a[b\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]");
    assert(!schema_compile_msys_turn(bracket, false, NULL, NULL, false, err, sizeof err));
    assert(strstr(err, "a[b"));
    jv_free(bracket);

    // a key the bare-key and attribute syntaxes cannot carry: the native
    // grammar is refused, naming the key
    jv *colon = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"card\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"og:image\":{\"type\":\"string\"}}}}}]");
    assert(!schema_gemma4_constrainable(colon, err, sizeof err) && strstr(err, "og:image"));
    // the other families carry that key
    assert(schema_atem_constrainable(colon, err, sizeof err));
    assert(schema_qwen_xml_constrainable(colon, NULL, false, err, sizeof err));
    jv_free(colon);
    jv *brace = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"a{b\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]");
    assert(!schema_gemma4_constrainable(brace, err, sizeof err) && strstr(err, "a{b"));
    jv_free(brace);
    jv *attr = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"card\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"a\\\"b\":{\"type\":\"string\"}}}}}]");
    assert(!schema_atem_constrainable(attr, err, sizeof err) && strstr(err, "a\"b"));
    jv_free(attr);
    jv *angle = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"card\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"a>b\":{\"type\":\"string\"}}}}}]");
    assert(!schema_qwen_xml_constrainable(angle, NULL, false, err, sizeof err) && strstr(err, "a>b"));
    jv_free(angle);
    jv *quote_name = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"say \\\"hi\\\"\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]");
    assert(!schema_atem_constrainable(quote_name, err, sizeof err) && strstr(err, "say \"hi\""));
    jv_free(quote_name);
}

// R6.68.73: `arguments` is a JSON document, which a client parses. The two
// readers of an unconstrained turn handed out what the model wrote: gemma4's
// copied any run of digits, signs and points as a number, the generic one
// any brace-matched text. A block whose arguments are not JSON is not a
// call, and its bytes stay content.
static void test_unconstrained_arguments_are_json_or_not_a_call(void) {
    static const struct { int tmpl; const char *doc; const char *args; } cases[] = {
        { TMPL_GEMMA4, "<|tool_call>call:f{a:0.5,b:-1e3}<tool_call|>", "{\\\"a\\\":0.5,\\\"b\\\":-1e3}" },
        { TMPL_GEMMA4, "<|tool_call>call:f{a:.5}<tool_call|>", NULL },
        { TMPL_GEMMA4, "<|tool_call>call:f{a:1.}<tool_call|>", NULL },
        { TMPL_GEMMA4, "<|tool_call>call:f{a:+1}<tool_call|>", NULL },
        { TMPL_GEMMA4, "<|tool_call>call:f{a:1-2}<tool_call|>", NULL },
        { TMPL_GEMMA4, "<|tool_call>call:f{a:1,a:2}<tool_call|>", NULL },
        { TMPL_LLAMA3, "<|tool_call>call:f{\"a\": 1}<tool_call|>", "{\\\"a\\\": 1}" },
        { TMPL_LLAMA3, "<|tool_call>call:f{'a': 1}<tool_call|>", NULL },
        { TMPL_LLAMA3, "<|tool_call>call:f{a: 1}<tool_call|>", NULL },
        { TMPL_LLAMA3, "<|tool_call>call:f{\"a\": 1,}<tool_call|>", NULL },
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        sbuf content = {0}, tc = {0};
        sb_put(&content, cases[i].doc, strlen(cases[i].doc));
        int n = tool_calls_parse_for(cases[i].tmpl, &content, &tc);
        if (cases[i].args) {
            assert(n == 1 && strstr(tc.s, cases[i].args));
        } else {
            assert(n == 0 && tc.n == 0);
            assert(content.n == strlen(cases[i].doc) &&
                   !memcmp(content.s, cases[i].doc, content.n));
        }
        free(content.s); free(tc.s);
    }
}

// R6.68.74: the three XML call readers (function/parameter, MiniCPM5's, the arg-key
// pairs) type a member and finish a call through one function. A parameter
// written twice is refused by each: only the function/parameter reader
// checked, and the other two handed a client the same key twice whenever the
// tool declared no parameters to validate against.
static void test_xml_readers_refuse_a_parameter_written_twice(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"note\"}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"add\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"a\":{\"type\":\"integer\"},\"b\":{\"type\":\"integer\"}},\"required\":[\"a\",\"b\"]}}}]");
    static const struct { int proto; const char *twice, *once, *ordered; } cases[] = {
        { TP_QWEN_XML,
          "<tool_call>\n<function=note>\n<parameter=k>\n1\n</parameter>\n<parameter=k>\n2\n</parameter>\n</function>\n</tool_call>",
          "<tool_call>\n<function=note>\n<parameter=k>\n1\n</parameter>\n</function>\n</tool_call>",
          "<tool_call>\n<function=add>\n<parameter=b>\n2\n</parameter>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>" },
        { TP_MINICPM_XML,
          "<function name=\"note\"><param name=\"k\">1</param><param name=\"k\">2</param></function>",
          "<function name=\"note\"><param name=\"k\">1</param></function>",
          "<function name=\"add\"><param name=\"b\">2</param><param name=\"a\">1</param></function>" },
        { TP_ARGKV,
          "<tool_call>note<arg_key>k</arg_key><arg_value>1</arg_value><arg_key>k</arg_key><arg_value>2</arg_value></tool_call>",
          "<tool_call>note<arg_key>k</arg_key><arg_value>1</arg_value></tool_call>",
          "<tool_call>add<arg_key>b</arg_key><arg_value>2</arg_value><arg_key>a</arg_key><arg_value>1</arg_value></tool_call>" },
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        char err[192];
        tool_envelope e = {0};
        assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
        e.proto = cases[i].proto;
        e.tools = tools;
        e.parse_only = true;
        e.max_calls = TOOL_STREAM_MAX_CALLS;
        sbuf content = {0}, tc = {0};
        int n = 0;
        // twice: no call, and the turn says so
        assert(tool_stream_map(&e, cases[i].twice, strlen(cases[i].twice), false,
                               &content, &tc, &n) == -1 && n == 0);
        free(content.s); free(tc.s);
        content = (sbuf){0}; tc = (sbuf){0};
        assert(tool_stream_map(&e, cases[i].once, strlen(cases[i].once), false,
                               &content, &tc, &n) == 0 && n == 1);
        assert(strstr(tc.s, "\"arguments\":\"{\\\"k\\\":1}\""));
        free(content.s); free(tc.s);
        // members come out in the declared order, whatever order they came in
        content = (sbuf){0}; tc = (sbuf){0};
        assert(tool_stream_map(&e, cases[i].ordered, strlen(cases[i].ordered), false,
                               &content, &tc, &n) == 0 && n == 1);
        assert(strstr(tc.s, "\"arguments\":\"{\\\"a\\\":1,\\\"b\\\":2}\""));
        free(content.s); free(tc.s);
        tool_envelope_free(&e);
    }
    jv_free(tools);
}

static void test_muse_schema_payload_stream_hides_recipient_header(void) {
    tool_envelope e = {.proto = TP_MUSE_PLAIN};
    const char *doc = " to=user<|message|>{\"summary\":\"ok\"}";
    demux_every_split(&e, doc);
    demux_log l;
    demux(&e, doc, &l);
    assert(l.begins == 0 && l.args.n == 0);
    assert(l.content.s && !strcmp(l.content.s, "{\"summary\":\"ok\"}"));
    log_free(&l);
}

// max_tokens can cut the envelope anywhere. sval_close completes it before
// the last bytes reach us, but a prefix that stops earlier still must not
// leak: whatever was undecided stays held back rather than becoming content.
static void test_stream_demux_holds_back_an_undecided_prefix(void) {
    jv *tools = parse(TOOLS);
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);

    static const char *const doc =
        "{\"tool\":\"get_weather\",\"args\":{\"city\":\"Oslo\",\"units\":\"c\"}}";
    char prefix[128];
    for (size_t k = 1; k < strlen(doc); k++) {
        memcpy(prefix, doc, k);
        prefix[k] = 0;
        demux_log l;
        demux_cut(&e, prefix, &l);
        // nothing that arrives is ever envelope syntax
        assert(l.content.n == 0);
        if (l.args.n)
            assert(l.args.s[0] == '{' && !strstr(l.args.s, "\"tool\""));
        // and a call is only announced once the tool is actually known
        if (l.begins) assert(!strcmp(l.name, "get_weather"));
        log_free(&l);
    }

    tool_envelope_free(&e);
    jv_free(tools);
}

// Malformed declarations are rejected at request time. Accepting them would
// mean compiling a union that does not describe the tools the caller has, and
// then guaranteeing it.
static void test_malformed_tool_declarations_are_rejected(void) {
    static const char *const bad[] = {
        "{\"not\":\"an array\"}",
        "[{\"type\":\"function\"}]",                             // no function
        "[{\"type\":\"function\",\"function\":{}}]",             // no name
        "[{\"type\":\"function\",\"function\":{\"name\":\"\"}}]", // empty name
        "[{\"type\":\"retrieval\",\"function\":{\"name\":\"a\"}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"a\",\"parameters\":7}}]",
        // duplicate names would make the discriminator ambiguous
        "[{\"type\":\"function\",\"function\":{\"name\":\"a\"}},"
         "{\"type\":\"function\",\"function\":{\"name\":\"a\"}}]",
        // "final" is the reserved discriminator for the no-call branch
        "[{\"type\":\"function\",\"function\":{\"name\":\"final\"}}]",
        // a parameters schema the compiler cannot enforce must not be
        // silently approximated: a backreference is not regular (R2.18's
        // automaton enforces ^x$, the literal this case used before)
        "[{\"type\":\"function\",\"function\":{\"name\":\"a\",\"parameters\":"
         "{\"type\":\"object\",\"properties\":{\"p\":{\"type\":\"string\","
         "\"pattern\":\"(a)\\\\1\"}}}}}]",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); i++) {
        jv *tools = parse(bad[i]);
        tool_envelope e;
        char err[192];
        int rc = tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err));
        if (rc == 1) {
            // the builder accepted it; the compiler is the last line of defence
            snode *root = compile(&e);
            assert(root == NULL);
            tool_envelope_free(&e);
        } else {
            assert(rc == -1);
            assert(err[0] != 0);
        }
        jv_free(tools);
    }
}

static void test_malformed_tool_choice_is_rejected(void) {
    static const char *const bad[] = {
        "\"maybe\"", "7", "[]",
        "{\"type\":\"retrieval\",\"function\":{\"name\":\"add\"}}",
        "{\"type\":\"function\"}",
        "{\"type\":\"function\",\"function\":{\"name\":\"nope\"}}", // not declared
    };
    jv *tools = parse(TOOLS);
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); i++) {
        jv *choice = parse(bad[i]);
        tool_envelope e;
        char err[192];
        assert(tool_envelope_build(tools, choice, NULL, &e, err,
                                   sizeof(err)) == -1);
        assert(err[0] != 0);
        jv_free(choice);
    }
    // "required" / a named tool without any tools is a contradiction, not a
    // request to answer normally
    jv *req_choice = parse("\"required\"");
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(NULL, req_choice, NULL, &e, err,
                               sizeof(err)) == -1);
    jv_free(req_choice);
    jv_free(tools);
}

// A tool with no parameters is legal and must still round-trip.
static void test_parameterless_tool(void) {
    jv *tools = parse("[{\"type\":\"function\","
                      "\"function\":{\"name\":\"ping\"}}]");
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    snode *root = compile(&e);
    assert(root != NULL);
    assert(accepts(root, "{\"tool\":\"ping\",\"args\":{}}"));

    sbuf content = {0}, tc = {0};
    const char *doc = "{\"tool\":\"ping\",\"args\":{}}";
    assert(tool_envelope_map(&e, doc, strlen(doc), &content, &tc) == 1);
    assert(tc.s && strstr(tc.s, "ping"));
    free(content.s);
    free(tc.s);

    schema_free(root);
    tool_envelope_free(&e);
    jv_free(tools);
}

// The system turn has to actually name the tools and the envelope, or the
// model has no way to produce what the sampler is willing to accept.
// parallel_tool_calls: the document is {"calls":[<entry>, ...]} over the same
// discriminated union, so several calls map in one turn. Driven directly here
// rather than through a model, because the point is the mapping — which ids
// are assigned, how entries are separated, and what a mixed document does —
// and a sampled model would only ever exercise whichever shape it happened
// to emit.
static void test_parallel_envelope_maps_several_calls(void) {
    jv *tools = parse(TOOLS);
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build_ex(tools, NULL, NULL, true, &e,
                                  err, sizeof(err)) == 1);
    assert(e.parallel);
    assert(e.max_calls > 1);

    // the schema must accept a multi-entry array
    snode *root = compile(&e);
    assert(root != NULL);
    const char *two =
        "{\"calls\":[{\"tool\":\"get_weather\","
        "\"args\":{\"city\":\"Oslo\",\"units\":\"c\"}},"
        "{\"tool\":\"get_weather\","
        "\"args\":{\"city\":\"Bergen\",\"units\":\"f\"}}]}";
    assert(accepts(root, two));

    sbuf content = {0}, tc = {0};
    int rc = tool_envelope_map(&e, two, strlen(two), &content, &tc);
    assert(rc == 2);
    assert(tc.s != NULL);
    tc.s[tc.n] = 0;
    // two complete items, separated, with distinct ascending ids
    assert(strstr(tc.s, "\"id\":\"call_0\"") != NULL);
    assert(strstr(tc.s, "\"id\":\"call_1\"") != NULL);
    assert(strstr(tc.s, "Oslo") != NULL && strstr(tc.s, "Bergen") != NULL);
    assert(strstr(tc.s, "}},{") != NULL);   // exactly one separator between them
    free(content.s); free(tc.s);

    // a single-entry array is the ordinary one-call turn
    const char *one =
        "{\"calls\":[{\"tool\":\"get_weather\","
        "\"args\":{\"city\":\"Oslo\",\"units\":\"c\"}}]}";
    content = (sbuf){0}; tc = (sbuf){0};
    assert(tool_envelope_map(&e, one, strlen(one), &content, &tc) == 1);
    free(content.s); free(tc.s);

    // the final branch rides the same array: one entry, answering directly
    const char *final_only =
        "{\"calls\":[{\"tool\":\"final\",\"args\":{\"content\":\"hi\"}}]}";
    content = (sbuf){0}; tc = (sbuf){0};
    assert(tool_envelope_map(&e, final_only, strlen(final_only),
                             &content, &tc) == 0);
    assert(content.n == 2 && memcmp(content.s, "hi", 2) == 0);
    assert(tc.n == 0);
    free(content.s); free(tc.s);

    // a document of the WRONG shape for this envelope is refused, not guessed
    const char *single_shape =
        "{\"tool\":\"get_weather\","
        "\"args\":{\"city\":\"Oslo\",\"units\":\"c\"}}";
    content = (sbuf){0}; tc = (sbuf){0};
    assert(tool_envelope_map(&e, single_shape, strlen(single_shape),
                             &content, &tc) == -1);
    free(content.s); free(tc.s);

    schema_free(root);
    tool_envelope_free(&e);
    jv_free(tools);
}

// ------------------------------------------- parallel streaming demux
//
// The single-call TS_TOOL/TS_ARGS/TS_VALUE/TS_FINAL_STR chain already knows
// how to find a "tool"/"args" (or "content") key and forward the value that
// follows -- it does not care what wraps it, since every key is located by
// scanning forward from wherever the last entry left off. The parallel
// document only adds one new decision: what happens when a value ends. For
// the plain envelope that is the whole document. Inside {"calls":[...]} it
// is one array element, and TS_ENTRY_SEP looks for the entry's own closing
// '}' and then a ',' (another entry) or ']' (done) in whatever of the input
// is left over -- which may already be sitting in the very same feed() call.

static void test_parallel_stream_demux_emits_each_call(void) {
    jv *tools = parse(TOOLS);
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build_ex(tools, NULL, NULL, true, &e,
                                  err, sizeof(err)) == 1);

    demux_log l;
    demux(&e, "{\"calls\":[{\"tool\":\"get_weather\","
              "\"args\":{\"city\":\"Oslo\",\"units\":\"c\"}},"
              "{\"tool\":\"add\",\"args\":{\"a\":1,\"b\":2}}]}", &l);
    assert(l.begins == 2 && l.ends == 2);
    assert(l.called);
    assert(!strcmp(l.names.s, "get_weather add"));
    assert(l.content.n == 0);          // no content alongside calls
    // the concatenated argument deltas are exactly the two argument
    // documents, back to back, with no separator or envelope syntax
    assert(l.args.s && !strcmp(l.args.s,
        "{\"city\":\"Oslo\",\"units\":\"c\"}{\"a\":1,\"b\":2}"));
    log_free(&l);

    // a single-entry array holding the final branch is an ordinary answer:
    // the wrapper is present, but nothing was called
    demux(&e, "{\"calls\":[{\"tool\":\"final\",\"args\":{\"content\":\"hi\"}}]}",
         &l);
    assert(l.begins == 0 && l.ends == 0);
    assert(!l.called);
    assert(l.content.s && !strcmp(l.content.s, "hi"));
    log_free(&l);

    // mixed document (the system prompt discourages this, but the schema
    // does not forbid it): a call followed by a final entry must still
    // report the call, and "called" must survive past the later non-call
    // entry rather than being reset by it
    demux(&e, "{\"calls\":[{\"tool\":\"add\",\"args\":{\"a\":1,\"b\":2}},"
              "{\"tool\":\"final\",\"args\":{\"content\":\"done\"}}]}", &l);
    assert(l.begins == 1 && l.ends == 1);
    assert(l.called);
    assert(!strcmp(l.names.s, "add"));
    assert(l.args.s && !strcmp(l.args.s, "{\"a\":1,\"b\":2}"));
    assert(l.content.s && !strcmp(l.content.s, "done"));
    log_free(&l);

    tool_envelope_free(&e);
    jv_free(tools);
}

// A demux that decides differently depending on how the tokenizer happened
// to split the array would leak the envelope, or misattribute an index, on
// some requests and not others -- exactly the failure mode the single-call
// version of this test guards against, extended across entries.
static void test_parallel_stream_demux_is_boundary_independent(void) {
    jv *tools = parse(TOOLS);
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build_ex(tools, NULL, NULL, true, &e,
                                  err, sizeof(err)) == 1);

    demux_every_split(&e, "{\"calls\":[{\"tool\":\"get_weather\","
                          "\"args\":{\"city\":\"Oslo\",\"units\":\"c\"}},"
                          "{\"tool\":\"add\",\"args\":{\"a\":1,\"b\":-2}}]}");
    // whitespace around the entry separator is exactly as free as within one
    // entry, and must not leak either
    demux_every_split(&e, "{ \"calls\" : [ { \"tool\" : \"add\" , \"args\" : "
                          "{ \"a\" : 1 , \"b\" : 2 } } , { \"tool\" : \"add\" "
                          ", \"args\" : { \"a\" : 3 , \"b\" : 4 } } ] }");
    // three entries: the between-entries loop, not just the two-call case
    demux_every_split(&e,
        "{\"calls\":[{\"tool\":\"add\",\"args\":{\"a\":1,\"b\":2}},"
        "{\"tool\":\"add\",\"args\":{\"a\":3,\"b\":4}},"
        "{\"tool\":\"get_weather\",\"args\":"
        "{\"city\":\"Bergen\",\"units\":\"f\"}}]}");

    tool_envelope_free(&e);
    jv_free(tools);
}

// max_tokens can cut a parallel document mid-call exactly as it can the
// single-call envelope. sval_close completes the array to its declared
// minItems, so the closer's tail may finish a call the model itself never
// finished typing -- and that tail reaches the demux through the very same
// feed() pipeline ordinary tokens do. Every call that was ever announced
// must still be announced, closed, and carry parseable arguments.
static void test_parallel_stream_demux_survives_truncation(void) {
    jv *tools = parse(TOOLS);
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build_ex(tools, NULL, NULL, true, &e,
                                  err, sizeof(err)) == 1);
    snode *root = compile(&e);
    assert(root != NULL);

    const char *prefix =
        "{\"calls\":[{\"tool\":\"get_weather\","
        "\"args\":{\"city\":\"Oslo\",\"units\":\"c\"}},"
        "{\"tool\":\"add\",\"args\":{\"a\":1,\"b\":";
    sval partial;
    sval_init(&partial, root);
    assert(sval_feed(&partial, prefix, (int)strlen(prefix)));
    char tail[512];
    int tail_n = sval_close(&partial, tail, sizeof(tail));
    assert(tail_n > 0);
    char full[1024];
    snprintf(full, sizeof(full), "%s%s", prefix, tail);
    assert(accepts(root, full));

    demux_log l;
    demux(&e, full, &l);
    // both entries were announced and closed, including the one the closer
    // finished on the model's behalf -- a client waiting on call_end for
    // that index must not be left hanging just because the budget ran out
    assert(l.begins == 2 && l.ends == 2);
    assert(l.called);
    assert(!strcmp(l.names.s, "get_weather add"));
    static const char *const first_args = "{\"city\":\"Oslo\",\"units\":\"c\"}";
    assert(l.args.s && !strncmp(l.args.s, first_args, strlen(first_args)));
    // the second call's arguments are whatever the closer completed them to
    // -- still valid JSON, still executable, just not the model's own text
    const char *second = l.args.s + strlen(first_args);
    jv *parsed = json_parse(second, strlen(second));
    assert(parsed && parsed->type == J_OBJ);
    jv_free(parsed);
    log_free(&l);

    // the closer's tail lands in one lump sum after however many bytes were
    // fed before it; the call sequence must not depend on where that was
    demux_every_split(&e, full);

    schema_free(root);
    tool_envelope_free(&e);
    jv_free(tools);
}

// The default build is unchanged by the new parameter: same single-object
// document, same mapping. A regression here would break every existing client.
static void test_default_envelope_is_unchanged(void) {
    jv *tools = parse(TOOLS);
    tool_envelope a, b;
    char err[192];
    assert(tool_envelope_build(tools, NULL, NULL, &a, err, sizeof(err)) == 1);
    assert(tool_envelope_build_ex(tools, NULL, NULL, false, &b,
                                  err, sizeof(err)) == 1);
    assert(!a.parallel && !b.parallel);
    assert(strcmp(a.schema_src, b.schema_src) == 0);
    assert(strcmp(a.system_turn, b.system_turn) == 0);
    tool_envelope_free(&a);
    tool_envelope_free(&b);
    jv_free(tools);
}

static void test_system_turn_teaches_the_envelope(void) {
    jv *tools = parse(TOOLS);
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    assert(e.system_turn != NULL);
    assert(strstr(e.system_turn, "get_weather"));
    assert(strstr(e.system_turn, "\"tool\""));
    assert(strstr(e.system_turn, "\"args\""));
    assert(strstr(e.system_turn, "final"));   // the no-call branch is offered
    tool_envelope_free(&e);

    jv *choice = parse("\"required\"");
    assert(tool_envelope_build(tools, choice, NULL, &e, err, sizeof(err)) == 1);
    // under "required" there is no final branch, so it must not be advertised
    assert(strstr(e.system_turn, "\"final\"") == NULL);
    tool_envelope_free(&e);
    jv_free(choice);
    jv_free(tools);
}

static void test_harmony_native_turn_constrains_channels_recipients_and_args(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    snode *root = schema_compile_harmony_turn(
        tools, true, NULL, NULL, true, err, sizeof(err));
    assert(root != NULL);
    assert(accepts(root,
        "<|channel|>commentary to=functions.add<|constrain|>json"
        "<|message|>{\"a\":1,\"b\":2}"));
    assert(accepts(root,
        "<|channel|>analysis<|message|>Need arithmetic."
        "<|end|><|start|>assistant<|channel|>commentary to=functions.add"
        "<|constrain|>json<|message|>{\"a\":1,\"b\":2}"));
    assert(accepts(root,
        "<|channel|>commentary<|message|>I’ll calculate that."
        "<|end|><|start|>assistant<|channel|>commentary to=functions.add"
        "<|constrain|>json<|message|>{\"a\":1,\"b\":2}"));
    assert(accepts(root, "<|channel|>final<|message|>No tool needed."));
    assert(accepts(root,
        "<|channel|>analysis<|message|>No tool needed."
        "<|end|><|start|>assistant<|channel|>final<|message|>The answer is 3."));
    assert(!accepts(root,
        "<|channel|>commentary to=functions.unknown<|constrain|>json<|message|>{}"));
    assert(!accepts(root,
        "<|channel|>commentary to=functions.add<|constrain|>json"
        "<|message|>{\"a\":\"1\",\"b\":2}"));
    // The analysis bound applies on the auto branch too. Lifting it there was
    // tried and refuted live (see the note in harmony_after_reasoning): the
    // model deliberates past the token budget instead of answering.
    char bounded[1024];
    const char *open = "<|channel|>analysis<|message|>";
    const char *close = "<|end|><|start|>assistant<|channel|>commentary "
                        "to=functions.add<|constrain|>json<|message|>"
                        "{\"a\":1,\"b\":2}";
    size_t at = 0;
    memcpy(bounded + at, open, strlen(open)); at += strlen(open);
    memset(bounded + at, 'x', 192); at += 192;
    memcpy(bounded + at, close, strlen(close) + 1);
    assert(accepts(root, bounded));
    bounded[strlen(open) + 192] = 'x';
    memcpy(bounded + strlen(open) + 193, close, strlen(close) + 1);
    assert(!accepts(root, bounded));

    // The reasoning block ends at the FIRST occurrence of its terminator, and
    // that terminator begins with `<|end|>` -- so reasoning that itself ends
    // with `<|end|>` puts the scanner nine bytes into a match that the tenth
    // byte breaks, with a live three-byte match (`<|e`) left behind it.
    // Restarting from zero instead steps over the real occurrence entirely,
    // and the validator then disagrees with every plain search for the same
    // bytes about where the reasoning stopped.
    assert(accepts(root,
        "<|channel|>analysis<|message|>Need arithmetic.<|end|>"
        "<|end|><|start|>assistant<|channel|>commentary to=functions.add"
        "<|constrain|>json<|message|>{\"a\":1,\"b\":2}"));
    schema_free(root);

    root = schema_compile_harmony_turn(
        tools, false, "add", NULL, false, err, sizeof(err));
    assert(root != NULL);
    assert(accepts(root,
        "<|channel|>commentary to=functions.add<|constrain|>json"
        "<|message|>{\"a\":1,\"b\":2}"));
    assert(!accepts(root,
        "<|channel|>commentary to=functions.get_weather<|constrain|>json"
        "<|message|>{\"city\":\"Oslo\",\"units\":\"c\"}"));
    assert(!accepts(root, "<|channel|>final<|message|>No call."));
    assert(!accepts(root,
        "<|channel|>analysis<|message|>Need call."
        "<|end|><|start|>assistant<|channel|>commentary to=functions.add"
        "<|constrain|>json<|message|>{\"a\":1,\"b\":2}"));
    schema_free(root);
    jv_free(tools);
}

// The same truncation on Harmony, where the discriminators NEST: the channel
// name selects a branch, and the tool name inside it selects another. A
// minimal completion emits the inner name as the first candidate, so the
// arguments after it belong to that one -- not to whatever the outer channel
// happened to choose.
static void test_harmony_truncation_pairs_the_name_it_emits(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    snode *root = schema_compile_harmony_turn(
        tools, true, NULL, NULL, true, err, sizeof(err));
    assert(root != NULL);
    const char *cuts[] = {
        "<|channel|>",                               // no channel yet
        "<|channel|>commentar",                      // inside the CHANNEL name:
                                                     // the whole call after it
                                                     // is synthesized
        "<|channel|>analysi",
        "<|channel|>commentary to=functions.",       // no tool name yet
        "<|channel|>commentary to=functions.a",      // only "add" survives
        "<|channel|>commentary to=functions.get_weather<|constrain|>json<|message|>{",
    };
    for (size_t i = 0; i < sizeof(cuts) / sizeof(*cuts); i++) {
        sval v;
        sval_init(&v, root);
        assert(sval_feed(&v, cuts[i], (int)strlen(cuts[i])));
        char tail[512];
        int n = sval_close(&v, tail, sizeof(tail));
        assert(n > 0);
        char full[1024];
        snprintf(full, sizeof(full), "%s%s", cuts[i], tail);
        if (!accepts(root, full)) fprintf(stderr, "closed turn: %s\n", full);
        assert(accepts(root, full));
    }
    // the name the closer completes decides the arguments that follow it
    sval v;
    sval_init(&v, root);
    const char *cut = "<|channel|>commentary to=functions.a";
    assert(sval_feed(&v, cut, (int)strlen(cut)));
    char tail[512];
    assert(sval_close(&v, tail, sizeof(tail)) > 0);
    char full[1024];
    snprintf(full, sizeof(full), "%s%s", cut, tail);
    assert(strstr(full, "functions.add") != NULL);
    assert(strstr(full, "\"a\":") != NULL && strstr(full, "\"b\":") != NULL);
    assert(strstr(full, "\"city\"") == NULL);
    schema_free(root);
    jv_free(tools);
}

static void test_harmony_native_mapping_and_stream_boundaries(void) {
    jv *tools = parse(TOOLS);
    tool_envelope e;
    char err[192];
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    e.proto = TP_HARMONY;
    e.tools = tools;

    sbuf reason = {0}, content = {0}, calls = {0};
    const char *doc = "<|channel|>analysis<|message|>Need arithmetic."
                      "<|end|><|start|>assistant<|channel|>commentary "
                      "to=functions.add<|constrain|>json"
                      "<|message|>{\"a\":1,\"b\":2}";
    assert(tool_envelope_map_channels(&e, doc, strlen(doc), &reason,
                                      &content, &calls) == 1);
    assert(!strcmp(reason.s, "Need arithmetic."));
    assert(content.n == 0);
    assert(strstr(calls.s, "\"name\":\"add\""));
    assert(strstr(calls.s, "{\\\"a\\\":1,\\\"b\\\":2}"));
    free(reason.s); free(content.s); free(calls.s);

    reason = (sbuf){0}; content = (sbuf){0}; calls = (sbuf){0};
    doc = "<|channel|>commentary<|message|>I’ll calculate that."
          "<|end|><|start|>assistant<|channel|>commentary "
          "to=functions.add<|constrain|>json"
          "<|message|>{\"a\":1,\"b\":2}";
    assert(tool_envelope_map_channels(&e, doc, strlen(doc), &reason,
                                      &content, &calls) == 1);
    assert(!strcmp(content.s, "I’ll calculate that."));
    free(reason.s); free(content.s); free(calls.s);

    reason = (sbuf){0}; content = (sbuf){0}; calls = (sbuf){0};
    doc = "<|channel|>analysis<|message|>Briefly."
          "<|end|><|start|>assistant<|channel|>final<|message|>"
          "The answer is 3.<|return|>";
    assert(tool_envelope_map_channels(&e, doc, strlen(doc), &reason,
                                      &content, &calls) == 0);
    assert(!strcmp(reason.s, "Briefly."));
    assert(!strcmp(content.s, "The answer is 3."));
    free(reason.s); free(content.s); free(calls.s);

    for (size_t step = 1; step <= strlen(doc); step++) {
        demux_log log;
        demux_step(&e, doc, step, &log);
        assert(!strcmp(log.reasoning.s, "Briefly."));
        assert(!strcmp(log.content.s, "The answer is 3."));
        assert(!log.called);
        log_free(&log);
    }
    doc = "<|channel|>commentary to=functions.add<|constrain|>json"
          "<|message|>{\"a\":1,\"b\":2}";
    for (size_t step = 1; step <= strlen(doc); step++) {
        demux_log log;
        demux_step(&e, doc, step, &log);
        assert(log.called && log.begins == 1 && log.ends == 1);
        assert(!strcmp(log.name, "add"));
        assert(!strcmp(log.args.s, "{\"a\":1,\"b\":2}"));
        log_free(&log);
    }
    tool_envelope_free(&e);
    jv_free(tools);
}


// ---------------------------------------------------------------- gemma4
//
// gemma4's native call is `<|tool_call>call:NAME{key:VALUE,...}<tool_call|>`,
// with strings delimited by the reserved <|"|> token and object keys left
// UNQUOTED. The point of compiling that rather than leaving the family on the
// generic JSON envelope is that `env != NULL` is what buys constrained
// decoding -- so these tests drive the same validator the sampler drives, and
// the truncation case below is the project's headline claim on this family.
// The declared OpenAI parallel envelope admits several calls in an auto
// turn too. Gemma 4's native blocks are adjacent, with no separator.
static void test_gemma4_auto_turn_allows_parallel_calls(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    const char *one = "<|tool_call>call:add{a:1,b:2}<tool_call|>";
    struct { bool thinking, primed; const char *prefix; } starts[] = {
        { false, false, "" },
        { false, false, "Checking.\n" },
        { true, false, "" },
        { true, false, "<|channel>thought\nCheck both.<channel|>" },
        { true, true, "Check both.<channel|>" },
    };
    for (int parallel = 0; parallel <= 1; parallel++) {
        tool_envelope e;
        assert(tool_envelope_build_ex(tools, NULL, NULL, parallel, &e,
                                      err, sizeof err) == 1);
        assert(e.kind == TCH_AUTO && e.parallel == (bool)parallel);
        for (size_t k = 0; k < sizeof starts / sizeof *starts; k++) {
            snode *root = schema_compile_gemma4_turn(tools, true, NULL, NULL,
                starts[k].thinking, starts[k].primed, e.parallel, err, sizeof err);
            assert(root);
            for (int n = 1; n <= NATIVE_PARALLEL_MAX_CALLS + 1; n++) {
                sbuf doc = {0};
                sb_lit(&doc, starts[k].prefix);
                for (int i = 0; i < n; i++) sb_lit(&doc, one);
                sb_lit(&doc, "<turn|>");
                assert(accepts(root, doc.s) ==
                       (n <= (parallel ? NATIVE_PARALLEL_MAX_CALLS : 1)));
                free(doc.s);
            }
            // A complete first call leaves the turn open to the next call
            // or the model's stop token. Completion must not stop here.
            sbuf first = {0};
            sb_lit(&first, starts[k].prefix); sb_lit(&first, one);
            sval v; sval_init(&v, root);
            assert(sval_feed(&v, first.s, (int)first.n) && !v.done);
            sb_lit(&first, "<|tool_call>call:undeclared{}<tool_call|>");
            assert(!accepts(root, first.s));
            free(first.s);
            schema_free(root);
        }
        tool_envelope_free(&e);
    }
    jv_free(tools);
}

static void test_gemma4_native_turn_constrains_names_and_arguments(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    snode *root = schema_compile_gemma4_turn(
        tools, true, NULL, NULL, false, false, false, err, sizeof(err));
    if (!root) fprintf(stderr, "gemma4 turn did not compile: %s\n", err);
    assert(root != NULL);
    assert(accepts(root,
        "<|tool_call>call:get_weather{city:<|\"|>Oslo<|\"|>,units:<|\"|>c<|\"|>}"
        "<tool_call|>"));
    assert(accepts(root, "<|tool_call>call:add{a:1,b:2}<tool_call|>"));
    // prose is the union's catch-all branch, and it is not the call branch:
    // a turn that says nothing about tools is a legal answer
    assert(accepts(root, "It is -3 C in Oslo.<turn|>"));
    // an undeclared name, a misspelled enum member and a mistyped integer are
    // all unreachable rather than merely unusual
    assert(!accepts(root, "<|tool_call>call:unknown{}<tool_call|>"));
    assert(!accepts(root,
        "<|tool_call>call:get_weather{city:<|\"|>Oslo<|\"|>,units:<|\"|>k<|\"|>}"
        "<tool_call|>"));
    assert(!accepts(root, "<|tool_call>call:add{a:<|\"|>1<|\"|>,b:2}<tool_call|>"));
    // keys come in jinja dictsort order, which is what the model was trained
    // on and what template.c renders into the history
    assert(!accepts(root, "<|tool_call>call:add{b:2,a:1}<tool_call|>"));
    schema_free(root);

    // tool_choice: "required" removes the prose branch entirely -- enforcement
    // IS the envelope, and this is the property that dies if gemma4 is taken
    // off the strict path to reach its native syntax
    root = schema_compile_gemma4_turn(tools, false, NULL, NULL, false, false, false,
                                      err, sizeof(err));
    assert(root != NULL);
    assert(accepts(root, "<|tool_call>call:add{a:1,b:2}<tool_call|>"));
    assert(!accepts(root, "It is -3 C in Oslo.<turn|>"));
    schema_free(root);

    // tool_choice: {"name": "add"} leaves exactly one branch
    root = schema_compile_gemma4_turn(tools, false, "add", NULL, false, false, false,
                                      err, sizeof(err));
    assert(root != NULL);
    assert(accepts(root, "<|tool_call>call:add{a:1,b:2}<tool_call|>"));
    assert(!accepts(root,
        "<|tool_call>call:get_weather{city:<|\"|>Oslo<|\"|>,units:<|\"|>c<|\"|>}"
        "<tool_call|>"));
    schema_free(root);
    jv_free(tools);
}

// The reference template's format_argument (jinja:124-155, transliterated in
// template.c) joins list items with ',' and writes key:value with no space, so
// a space after ',' or ':' is a spelling the reference never renders -- and
// one template.c's call reader refuses, which handed the whole call back as
// text: gemma-4-E4B under tool_choice wrote `{values:[9, 0, 0]}` and the
// client received the native framing as content with finish_reason "stop"
// (agent torture, 2 of 120, the same on 1.5.0). Booleans and nulls already
// refused a leading space; numbers did not.
static void test_gemma4_numbers_take_no_whitespace(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"sum_values\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"values\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"},"
        "\"minItems\":1},"
        "\"scale\":{\"type\":\"number\"},"
        "\"strict\":{\"type\":\"boolean\"}},"
        "\"required\":[\"values\",\"scale\",\"strict\"]}}}]");
    char err[192];
    snode *root = schema_compile_gemma4_turn(
        tools, false, "sum_values", NULL, false, false, false, err, sizeof(err));
    if (!root) fprintf(stderr, "gemma4 turn did not compile: %s\n", err);
    assert(root != NULL);
    assert(accepts(root,
        "<|tool_call>call:sum_values{scale:1.5,strict:true,values:[9,0,0]}<tool_call|>"));
    assert(!accepts(root,
        "<|tool_call>call:sum_values{scale:1.5,strict:true,values:[9, 0, 0]}<tool_call|>"));
    assert(!accepts(root,
        "<|tool_call>call:sum_values{scale: 1.5,strict:true,values:[9]}<tool_call|>"));
    // the boolean already refused it: the anchor for what the numbers now do
    assert(!accepts(root,
        "<|tool_call>call:sum_values{scale:1.5,strict: true,values:[9]}<tool_call|>"));
    schema_free(root);
    jv_free(tools);
}

static void test_gemma4_native_turn_preserves_optional_parameters(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"rank\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"first\":{\"type\":\"integer\"},"
        "\"middle\":{\"type\":\"integer\"},"
        "\"third\":{\"type\":\"integer\"}},"
        "\"required\":[\"first\",\"third\"]}}}]"
    );
    char err[192];
    snode *root = schema_compile_gemma4_turn(
        tools, false, NULL, NULL, false, false, false, err, sizeof(err));
    if (!root) fprintf(stderr, "optional gemma4 turn: %s\n", err);
    assert(root != NULL);

    assert(accepts(root,
        "<|tool_call>call:rank{first:1,third:3}<tool_call|>"));
    assert(accepts(root,
        "<|tool_call>call:rank{first:1,middle:2,third:3}<tool_call|>"));
    assert(!accepts(root,
        "<|tool_call>call:rank{middle:2,third:3}<tool_call|>"));
    assert(!accepts(root,
        "<|tool_call>call:rank{first:1,middle:2}<tool_call|>"));
    assert(!accepts(root,
        "<|tool_call>call:rank{first:1,middle:2,middle:4,third:3}<tool_call|>"));

    schema_free(root);
    jv_free(tools);
}

// Sixty declared properties is the validator's bitset ceiling. Reaching the
// required last member makes the native member node compare all 60 shared
// prefixes while storing each value subtree only once; bit 60 is the closer.
static void test_native_optional_member_property_ceiling(void) {
    sbuf src = {0};
    sb_fmt(&src, "%s",
           "[{\"type\":\"function\",\"function\":{\"name\":\"wide\","
           "\"parameters\":{\"type\":\"object\",\"properties\":{");
    for (int i = 0; i < 60; i++) {
        if (i) sb_fmt(&src, ",");
        sb_fmt(&src, "\"field_%02d\":{\"type\":\"integer\"}", i);
    }
    sb_fmt(&src, "%s", "},\"required\":[\"field_59\"]}}}]");
    assert(!src.failed);
    jv *tools = parse(src.s);
    char err[192];

    snode *root = schema_compile_atem_turn(
        tools, false, NULL, NULL, ATEM_TURN_DIRECT, err, sizeof(err));
    if (!root) fprintf(stderr, "wide atem turn: %s\n", err);
    assert(root != NULL);
    assert(accepts(root,
        " to=wide<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"wide\">\n"
        "<atem:parameter name=\"field_59\">59</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>"));
    schema_free(root);

    root = schema_compile_gemma4_turn(
        tools, false, NULL, NULL, false, false, false, err, sizeof(err));
    if (!root) fprintf(stderr, "wide gemma4 turn: %s\n", err);
    assert(root != NULL);
    assert(accepts(root,
        "<|tool_call>call:wide{field_59:59}<tool_call|>"));
    schema_free(root);

    free(src.s);
    jv_free(tools);
}

static void test_gemma4_thought_block_precedes_either_branch(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    snode *root = schema_compile_gemma4_turn(
        tools, true, NULL, NULL, true, false, false, err, sizeof(err));
    assert(root != NULL);
    assert(accepts(root,
        "<|channel>thought\nOslo needs a lookup.<channel|>"
        "<|tool_call>call:get_weather{city:<|\"|>Oslo<|\"|>,units:<|\"|>c<|\"|>}"
        "<tool_call|>"));
    assert(accepts(root,
        "<|channel>thought\nNo tool needed.<channel|>It is cold.<turn|>"));
    assert(accepts(root, "<|tool_call>call:add{a:1,b:2}<tool_call|>"));
    assert(accepts(root, "Plain answer.<turn|>"));
    schema_free(root);

    // the continuation turn whose PROMPT already opened the thought: the
    // document starts inside it, so the grammar must not expect the opener
    root = schema_compile_gemma4_turn(tools, true, NULL, NULL, true, true, false,
                                      err, sizeof(err));
    assert(root != NULL);
    assert(accepts(root, "Still cold.<channel|>It is -3 C.<turn|>"));
    assert(accepts(root,
        "Need the other city.<channel|>"
        "<|tool_call>call:get_weather{city:<|\"|>Bergen<|\"|>,units:<|\"|>c<|\"|>}"
        "<tool_call|>"));
    schema_free(root);
    jv_free(tools);
}

static void test_gemma4_truncated_call_still_parses(void) {
    // THE HEADLINE, on this family. A call cut off by the token budget closes
    // to the smallest schema-legal ending, and what the caller receives is
    // still JSON their client can execute.
    jv *tools = parse(TOOLS);
    char err[192];
    snode *root = schema_compile_gemma4_turn(
        tools, true, NULL, NULL, false, false, false, err, sizeof(err));
    assert(root != NULL);
    const char *partial = "<|tool_call>call:get_weather{city:<|\"|>Os";
    sval v;
    sval_init(&v, root);
    assert(sval_feed(&v, partial, (int)strlen(partial)));
    char tail[256];
    int n = sval_close(&v, tail, sizeof(tail));
    assert(n > 0);
    sbuf doc = {0};
    sb_put(&doc, partial, strlen(partial));
    sb_put(&doc, tail, (size_t)n);

    tool_envelope e = {0};
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    e.proto = TP_GEMMA4;
    e.tools = tools;
    sbuf content = {0}, calls = {0};
    assert(tool_envelope_map(&e, doc.s, doc.n, &content, &calls) == 1);
    assert(strstr(calls.s, "\"name\":\"get_weather\""));
    // the arguments field is a JSON string a client will json.loads(): the
    // native <|"|> spelling must not survive into it
    assert(!strstr(calls.s, "<|"));
    assert(strstr(calls.s, "\\\"city\\\":\\\"Os"));
    free(doc.s); free(content.s); free(calls.s);
    tool_envelope_free(&e);
    schema_free(root);
    jv_free(tools);
}

static void test_gemma4_native_mapping_and_stream_boundaries(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    tool_envelope e;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    e.proto = TP_GEMMA4;
    e.tools = tools;

    sbuf reason = {0}, content = {0}, calls = {0};
    const char *doc =
        "<|channel>thought\nNeeds a lookup.<channel|>"
        "<|tool_call>call:get_weather{city:<|\"|>Oslo<|\"|>,units:<|\"|>c<|\"|>}"
        "<tool_call|>";
    assert(tool_envelope_map_channels(&e, doc, strlen(doc), &reason,
                                      &content, &calls) == 1);
    assert(!strcmp(reason.s, "Needs a lookup."));
    assert(content.n == 0);
    assert(strstr(calls.s, "\"name\":\"get_weather\""));
    assert(strstr(calls.s, "{\\\"city\\\":\\\"Oslo\\\",\\\"units\\\":\\\"c\\\"}"));
    free(reason.s); free(content.s); free(calls.s);

    // two calls in one turn: gemma4 concatenates the blocks with no separator
    reason = (sbuf){0}; content = (sbuf){0}; calls = (sbuf){0};
    doc = "<|tool_call>call:add{a:1,b:2}<tool_call|>"
          "<|tool_call>call:add{a:3,b:4}<tool_call|>";
    assert(tool_envelope_map_channels(&e, doc, strlen(doc), &reason,
                                      &content, &calls) == 2);
    assert(strstr(calls.s, "\"id\":\"call_0\"") &&
           strstr(calls.s, "\"id\":\"call_1\""));
    free(reason.s); free(content.s); free(calls.s);

    // prose: the turn close is framing and must not reach the client
    reason = (sbuf){0}; content = (sbuf){0}; calls = (sbuf){0};
    doc = "It is -3 C in Oslo.<turn|>";
    assert(tool_envelope_map_channels(&e, doc, strlen(doc), &reason,
                                      &content, &calls) == 0);
    assert(!strcmp(content.s, "It is -3 C in Oslo."));
    free(reason.s); free(content.s); free(calls.s);

    // ---- the streamed path reaches the same call from the same bytes,
    // whatever the chunk boundaries are
    doc = "<|channel>thought\nNeeds a lookup.<channel|>"
          "<|tool_call>call:get_weather{city:<|\"|>Oslo<|\"|>,units:<|\"|>c<|\"|>}"
          "<tool_call|>";
    for (size_t step = 1; step <= strlen(doc); step++) {
        demux_log log;
        demux_step(&e, doc, step, &log);
        assert(log.called && log.begins == 1 && log.ends == 1);
        assert(!strcmp(log.name, "get_weather"));
        assert(!strcmp(log.args.s, "{\"city\":\"Oslo\",\"units\":\"c\"}"));
        assert(!strcmp(log.reasoning.s, "Needs a lookup."));
        assert(log.content.n == 0);
        log_free(&log);
    }
    doc = "It is -3 C in Oslo.<turn|>";
    for (size_t step = 1; step <= strlen(doc); step++) {
        demux_log log;
        demux_step(&e, doc, step, &log);
        assert(!log.called && log.begins == 0);
        // the held-back tail is the whole point: a chunk boundary inside
        // "<turn|>" must not leak a partial marker as assistant text
        assert(!strcmp(log.content.s, "It is -3 C in Oslo."));
        log_free(&log);
    }
    tool_envelope_free(&e);
    jv_free(tools);
}

static void test_gemma4_structured_arguments_round_trip(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"store\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"payload\":{\"type\":\"object\",\"properties\":{"
            "\"x\":{\"type\":\"integer\"},\"ok\":{\"type\":\"boolean\"}}},"
        "\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}},"
        "\"required\":[\"payload\",\"tags\"]}}}]");
    char err[192];
    snode *root = schema_compile_gemma4_turn(tools, false, NULL, NULL, false,
                                             false, false, err, sizeof(err));
    if (!root) fprintf(stderr, "gemma4 structured turn: %s\n", err);
    assert(root != NULL);
    // nested objects keep UNQUOTED keys and dictsort order (ok before x);
    // arrays are bounded but variable-length
    const char *doc = "<|tool_call>call:store{payload:{ok:true,x:2},"
                      "tags:[<|\"|>a<|\"|>,<|\"|>b<|\"|>]}<tool_call|>";
    assert(accepts(root, doc));
    assert(accepts(root,
        "<|tool_call>call:store{payload:{ok:false,x:0},tags:[]}<tool_call|>"));
    assert(!accepts(root,
        "<|tool_call>call:store{payload:{\"ok\":true,\"x\":2},tags:[]}"
        "<tool_call|>"));
    schema_free(root);

    tool_envelope e;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    e.proto = TP_GEMMA4;
    e.tools = tools;
    sbuf content = {0}, calls = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &content, &calls) == 1);
    assert(strstr(calls.s,
        "{\\\"payload\\\":{\\\"ok\\\":true,\\\"x\\\":2},"
        "\\\"tags\\\":[\\\"a\\\",\\\"b\\\"]}"));
    free(content.s); free(calls.s);
    tool_envelope_free(&e);
    jv_free(tools);
}

static void test_gemma4_zero_max_items_allows_only_empty_array(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"store\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"values\":{\"type\":\"array\",\"maxItems\":0,"
        "\"items\":{\"type\":\"integer\"}}},"
        "\"required\":[\"values\"]}}}]"
    );
    char err[192];
    snode *root = schema_compile_gemma4_turn(tools, false, NULL, NULL, false,
                                             false, false, err, sizeof(err));
    if (!root) fprintf(stderr, "zero-item gemma4 array: %s\n", err);
    assert(root != NULL);
    assert(accepts(root,
        "<|tool_call>call:store{values:[]}<tool_call|>"));
    assert(!accepts(root,
        "<|tool_call>call:store{values:[1]}<tool_call|>"));
    schema_free(root);
    jv_free(tools);
}

static void test_gemma4_boolean_const_is_enforced(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"set\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"enabled\":{\"type\":\"boolean\",\"const\":true}},"
        "\"required\":[\"enabled\"]}}}]"
    );
    char err[192];
    snode *root = schema_compile_gemma4_turn(tools, false, NULL, NULL, false,
                                             false, false, err, sizeof(err));
    assert(root != NULL);
    assert(accepts(root, "<|tool_call>call:set{enabled:true}<tool_call|>"));
    assert(!accepts(root, "<|tool_call>call:set{enabled:false}<tool_call|>"));
    schema_free(root);
    jv_free(tools);
}

static void test_gemma4_string_const_is_enforced(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"tag\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"name\":{\"type\":\"string\",\"const\":\"fixed\"}},"
        "\"required\":[\"name\"]}}}]"
    );
    char err[192];
    snode *root = schema_compile_gemma4_turn(tools, false, NULL, NULL, false,
                                             false, false, err, sizeof(err));
    assert(root != NULL);
    assert(accepts(root,
        "<|tool_call>call:tag{name:<|\"|>fixed<|\"|>}<tool_call|>"));
    assert(!accepts(root,
        "<|tool_call>call:tag{name:<|\"|>other<|\"|>}<tool_call|>"));
    schema_free(root);
    jv_free(tools);
}

static void test_gemma4_unrepresentable_string_schema_uses_generic_envelope(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"save\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"text\":{\"type\":\"string\",\"minLength\":3}},"
        "\"required\":[\"text\"]}}}]"
    );
    tool_envelope e = {0};
    char err[192];
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    bool skip_generic = true;
    const jv *decl = tool_decl_native(TMPL_GEMMA4, true, true, tools, &e,
                                      &skip_generic);
    assert(decl == NULL);
    assert(!skip_generic);
    assert(e.proto == TP_GENERIC);
    snode *root = compile(&e);
    assert(root != NULL);
    assert(accepts(root, "{\"tool\":\"save\",\"args\":{\"text\":\"abc\"}}"));
    assert(!accepts(root, "{\"tool\":\"save\",\"args\":{\"text\":\"x\"}}"));
    schema_free(root);
    tool_envelope_free(&e);
    jv_free(tools);
}

static void test_gemma4_untyped_parameter_is_refused_not_guessed(void) {
    // The generic envelope admits an untyped parameter as free JSON. gemma4's
    // native syntax has no free-form spelling, so the choice is between an
    // error and an unconstrained call that the mapper may not be able to read
    // back. It errors, and the message names the parameter.
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"note\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"body\":{\"description\":\"anything\"}}}}}]");
    char err[192];
    err[0] = 0;
    snode *root = schema_compile_gemma4_turn(tools, true, NULL, NULL, false,
                                             false, false, err, sizeof(err));
    assert(root == NULL);
    assert(strstr(err, "body") && strstr(err, "type"));
    jv_free(tools);
}

// A gemma4 array is compiled by REPLICATING the element grammar once per
// admissible position, so nesting multiplies: with the default 24-item bound
// three levels is 14k element expansions, four is 346k, and six -- which
// G4_MAX_DEPTH admits -- is past 10^8. tools[] is request data, so an
// unbounded expansion there is the client choosing how much of the server's
// memory to take. It has to be refused, and the message has to say what the
// caller can do about it.
static jv *g4_nested_array_tool(int levels) {
    char inner[512];
    snprintf(inner, sizeof(inner), "{\"type\":\"integer\"}");
    for (int i = 0; i < levels; i++) {
        char wrapped[512];
        int n = snprintf(wrapped, sizeof(wrapped),
                         "{\"type\":\"array\",\"items\":%.*s}",
                         480, inner);
        assert(n >= 0 && (size_t)n < sizeof(wrapped));
        memcpy(inner, wrapped, (size_t)n + 1);
    }
    char src[1024];
    snprintf(src, sizeof(src),
             "[{\"type\":\"function\",\"function\":{\"name\":\"f\","
             "\"parameters\":{\"type\":\"object\",\"properties\":"
             "{\"x\":%s}}}}]", inner);
    return parse(src);
}

static void test_gemma4_nested_arrays_are_bounded_not_expanded(void) {
    char err[192];
    for (int levels = 4; levels <= 6; levels++) {
        jv *tools = g4_nested_array_tool(levels);
        err[0] = 0;
        snode *root = schema_compile_gemma4_turn(tools, false, NULL, NULL,
                                                 false, false, false,
                                                 err, sizeof(err));
        assert(root == NULL);
        // six levels trips the depth ceiling first -- the innermost value sits
        // one level past G4_MAX_DEPTH -- so only four and five reach the
        // expansion ceiling. Both are refusals; the reason differs.
        assert(strstr(err, levels == 6 ? "nests deeper" : "maxItems"));
        jv_free(tools);
    }
    // what the caller does about it: bounding the arrays makes the same shape
    // compile, and it still constrains
    jv *bounded = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"x\":{\"type\":\"array\",\"maxItems\":2,\"items\":"
          "{\"type\":\"array\",\"maxItems\":2,\"items\":"
            "{\"type\":\"array\",\"maxItems\":2,\"items\":"
              "{\"type\":\"array\",\"maxItems\":2,\"items\":"
                "{\"type\":\"integer\"}}}}}}}}}]");
    err[0] = 0;
    snode *root = schema_compile_gemma4_turn(bounded, false, NULL, NULL, false,
                                             false, false, err, sizeof(err));
    if (!root) fprintf(stderr, "bounded gemma4 nesting: %s\n", err);
    assert(root != NULL);
    assert(accepts(root, "<|tool_call>call:f{x:[[[[1,2],[3]],[[4]]]]}"
                         "<tool_call|>"));
    schema_free(root);
    jv_free(bounded);

    // and the ordinary two-level case every real tool uses stays legal
    jv *ordinary = g4_nested_array_tool(2);
    err[0] = 0;
    root = schema_compile_gemma4_turn(ordinary, false, NULL, NULL, false, false, false,
                                      err, sizeof(err));
    if (!root) fprintf(stderr, "two-level gemma4 nesting: %s\n", err);
    assert(root != NULL);
    assert(accepts(root, "<|tool_call>call:f{x:[[1,2],[3]]}<tool_call|>"));
    schema_free(root);
    jv_free(ordinary);

    // An auto turn still accepts the previously supported argument shape
    // when copying its grammar for parallel calls would exceed the budget.
    // The cap may shrink, but the parameter's type must not be weakened.
    jv *large = g4_nested_array_tool(3);
    root = schema_compile_gemma4_turn(large, true, NULL, NULL, false, false, true,
                                      err, sizeof err);
    assert(root);
    assert(accepts(root, "<|tool_call>call:f{x:[[[1,2],[3]]]}<tool_call|>"));
    assert(!accepts(root, "<|tool_call>call:f{x:[[[true]]]}<tool_call|>"));
    schema_free(root);
    jv_free(large);
}

// The same truncation property as tests/test_json_schema.c states for plain
// schemas, over the NATIVE grammars: walk only the bytes the validator still
// admits, stop at a random one, and require the force-closed turn to be one
// the same validator reads back to completion. Hand-picked truncation points
// test what someone thought of; this reaches the ones nobody did -- it is what
// turned up the wrong-tool's-arguments pair above. Deterministic seed.
static uint64_t turn_rnd(void) {
    static uint64_t s = UINT64_C(0xDEADBEEF12345);
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return s;
}

static void test_native_truncation_closes_to_a_legal_turn(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    struct { const char *name; snode *root; } G[] = {
        { "atem_tools",  schema_compile_atem_tools(tools, err, sizeof(err)) },
        { "atem_turn",   schema_compile_atem_turn(tools, true, NULL, NULL,
                             ATEM_TURN_DIRECT, err, sizeof(err)) },
        { "harmony",     schema_compile_harmony_turn(tools, true, NULL, NULL,
                             true, err, sizeof(err)) },
        { "harmony_req", schema_compile_harmony_turn(tools, false, NULL, NULL,
                             false, err, sizeof(err)) },
        { "gemma4",      schema_compile_gemma4_turn(tools, true, NULL, NULL,
                             true, false, false, err, sizeof(err)) },
        { "gemma4_par",  schema_compile_gemma4_parallel(tools, NULL, err,
                             sizeof(err)) },
        { "inkling2",    schema_compile_inkling2_turn(tools, true, NULL, NULL,
                             true, false, err, sizeof(err)) },
        { "inkling2_par",schema_compile_inkling2_turn(tools, false, NULL, NULL,
                             true, true, err, sizeof(err)) },
    };
    int closed = 0;
    for (size_t g = 0; g < sizeof(G) / sizeof(*G); g++) {
        if (!G[g].root) fprintf(stderr, "%s did not compile: %s\n", G[g].name, err);
        assert(G[g].root != NULL);
        for (int iter = 0; iter < 120; iter++) {
            sval v;
            sval_init(&v, G[g].root);
            char doc[4096];
            int n = 0;
            int steps = (int)(turn_rnd() % 90);
            for (int k = 0; k < steps && n < 1500; k++) {
                unsigned char legal[128];
                int nl = 0;
                for (int c = 1; c < 0x80; c++) {
                    char b = (char)c;
                    sval t;
                    if (sval_trial(&v, &t, &b, 1)) legal[nl++] = (unsigned char)c;
                }
                if (!nl) break;
                char b = (char)legal[turn_rnd() % (unsigned)nl];
                assert(sval_feed(&v, &b, 1));
                doc[n++] = b;
                if (v.done) break;
            }
            if (v.done) continue;
            char tail[2048];
            int tn = sval_close(&v, tail, sizeof(tail));
            if (tn <= 0) continue;
            assert(n + tn < (int)sizeof(doc));
            memcpy(doc + n, tail, (size_t)tn);
            n += tn;
            doc[n] = 0;
            closed++;
            if (!accepts(G[g].root, doc))
                fprintf(stderr, "%s closed turn not re-accepted:\n%s\n",
                        G[g].name, doc);
            assert(accepts(G[g].root, doc));
        }
        schema_free(G[g].root);
    }
    assert(closed > 100);
    jv_free(tools);
}

static void test_buffered_mapper_rejects_invalid_arguments(void) {
    tool_envelope e = {0};
    sbuf content = {0}, calls = {0};
    const char *doc = "{\"tool\":\"ping\",\"args\":{}}";

    assert(tool_envelope_map(NULL, doc, strlen(doc), &content, &calls) == -1);
    assert(tool_envelope_map(&e, NULL, 0, &content, &calls) == -1);
    assert(tool_envelope_map(&e, doc, strlen(doc), NULL, &calls) == -1);
    assert(tool_envelope_map(&e, doc, strlen(doc), &content, NULL) == -1);
}


// The publisher's function-XML wire format carries raw string values. A
// string resembling JSON must remain a string, not become a number/bool.
static void test_coder_native_calls(void) {
    jv *tools = parse("[{\"type\":\"function\",\"function\":{\"name\":\"save\",\"parameters\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"}},\"required\":[\"text\"]}}}]");
    tool_envelope e; char err[192]; bool skip = false;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    tool_decl_native(TMPL_QWEN3_CODER, true, true, tools, &e, &skip);
    const char *doc = "Checking.\n<tool_call>\n<function=save>\n<parameter=text>\n001\n</parameter>\n</function>\n</tool_call>";
    sbuf out = {0}, tc = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &out, &tc) == 1);
    assert(!strcmp(out.s, "Checking.\n"));
    sbuf wrapped = {0}; sb_lit(&wrapped,"[");sb_put(&wrapped,tc.s,tc.n);sb_lit(&wrapped,"]");
    jv *calls = parse(wrapped.s);
    assert(!strcmp(jv_str(jv_get(jv_get(calls->items[0],"function"),"arguments"),""), "{\"text\":\"001\"}"));
    jv_free(calls);free(wrapped.s);free(out.s);free(tc.s);
    for (size_t step=1;step<=strlen(doc);step++) {
        demux_log log;demux_step(&e,doc,step,&log);
        assert(log.begins==1 && log.ends==1);
        assert(!strcmp(log.content.s,"Checking.\n"));
        assert(!strcmp(log.args.s,"{\"text\":\"001\"}"));
        log_free(&log);
    }
    tool_envelope_free(&e);jv_free(tools);
}

// MiMo writes Qwen3-Coder's XML compact, with no framing newlines. The
// same parser reads it, parse-only on an auto turn, buffered and streamed.
static void test_mimo_compact_xml_calls(void) {
    jv *tools = parse("[{\"type\":\"function\",\"function\":{\"name\":\"save\",\"parameters\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}},\"required\":[\"text\"]}}}]");
    tool_envelope e; char err[192]; bool skip = false;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    tool_decl_native(TMPL_MIMO, true, true, tools, &e, &skip);
    assert(e.proto == TP_QWEN_XML && e.parse_only && skip);
    const char *doc = "Saving.<tool_call><function=save><parameter=text>001</parameter><parameter=n>2</parameter></function></tool_call>";
    sbuf out = {0}, tc = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &out, &tc) == 1);
    assert(!strcmp(out.s, "Saving."));
    sbuf wrapped = {0}; sb_lit(&wrapped,"[");sb_put(&wrapped,tc.s,tc.n);sb_lit(&wrapped,"]");
    jv *calls = parse(wrapped.s);
    assert(!strcmp(jv_str(jv_get(jv_get(calls->items[0],"function"),"arguments"),""), "{\"text\":\"001\",\"n\":2}"));
    jv_free(calls);free(wrapped.s);free(out.s);free(tc.s);
    for (size_t step=1;step<=strlen(doc);step++) {
        demux_log log;demux_step(&e,doc,step,&log);
        assert(log.begins==1 && log.ends==1);
        assert(!strcmp(log.content.s,"Saving."));
        assert(!strcmp(log.args.s,"{\"text\":\"001\",\"n\":2}"));
        log_free(&log);
    }
    // a compact call cut short is never completed: dropped, a budget cut
    // keeps the turn's length verdict
    const char *cut = "<tool_call><function=save><parameter=text>00";
    demux_log l; memset(&l, 0, sizeof l);
    tool_stream_sink sink = { &l, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
    tool_stream s; tool_stream_init(&s, &e, &sink);
    assert(tool_stream_feed(&s, cut, (int)strlen(cut)) == 0);
    assert(tool_stream_finish_ex(&s, true) == 0);
    assert(l.begins == 0 && !tool_stream_called(&s));
    tool_stream_free(&s); log_free(&l);
    // a required choice has no compact grammar: the generic envelope
    tool_envelope r; bool skip2 = false;
    jv *choice = parse("\"required\"");
    assert(tool_envelope_build(tools, choice, NULL, &r, err, sizeof err) == 1);
    tool_decl_native(TMPL_MIMO, true, true, tools, &r, &skip2);
    assert(r.proto == TP_GENERIC && !skip2);
    tool_envelope_free(&r); jv_free(choice);
    tool_envelope_free(&e); jv_free(tools);
}

// Spark's GLM-style calls: <tool_call>NAME<arg_key>K</arg_key><arg_value>V
// </arg_value></tool_call>, bare in the content, parse-only, typed by the
// declaration. The template escapes nothing, so the hostile cases are a value
// that spells the closing tags and a call cut short; both surfaces, every
// chunk size.
static void test_spark_argkv_calls(void) {
    jv *tools = parse("[{\"type\":\"function\",\"function\":{\"name\":\"save\",\"parameters\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}},\"required\":[\"text\"]}}}]");
    tool_envelope e; char err[192]; bool skip = false;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    tool_decl_native(TMPL_SPARK, true, true, tools, &e, &skip);
    assert(e.proto == TP_ARGKV && e.parse_only && skip);
    assert(!strcmp(tool_envelope_protocol_name(&e), "argkv_xml"));
    const char *doc = "Checking.<tool_call>save<arg_key>text</arg_key><arg_value>001</arg_value><arg_key>n</arg_key><arg_value>2</arg_value></tool_call>";
    sbuf out = {0}, tc = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &out, &tc) == 1);
    assert(!strcmp(out.s, "Checking."));
    sbuf wrapped = {0}; sb_lit(&wrapped,"[");sb_put(&wrapped,tc.s,tc.n);sb_lit(&wrapped,"]");
    jv *calls = parse(wrapped.s);
    assert(!strcmp(jv_str(jv_get(jv_get(calls->items[0],"function"),"arguments"),""), "{\"text\":\"001\",\"n\":2}"));
    jv_free(calls);free(wrapped.s);free(out.s);free(tc.s);
    for (size_t step=1;step<=strlen(doc);step++) {
        demux_log log;demux_step(&e,doc,step,&log);
        assert(log.begins==1 && log.ends==1);
        assert(!strcmp(log.content.s,"Checking."));
        assert(!strcmp(log.args.s,"{\"text\":\"001\",\"n\":2}"));
        log_free(&log);
    }
    // two calls, then the turn end
    const char *two = "<tool_call>save<arg_key>text</arg_key><arg_value>a</arg_value></tool_call>"
                      "<tool_call>save<arg_key>text</arg_key><arg_value>b</arg_value></tool_call><｜end▁of▁sentence｜>";
    demux_log l2; demux(&e, two, &l2);
    assert(l2.begins == 2 && !strcmp(l2.names.s, "save save") && (!l2.content.s || !l2.content.n));
    log_free(&l2);
    // a value that spells both closing tags: the value ends at the
    // </arg_value> a valid continuation follows, at every chunk size
    const char *spelled = "<tool_call>save<arg_key>text</arg_key><arg_value>a</arg_value> b</tool_call> c</arg_value></tool_call>";
    for (size_t step=1;step<=strlen(spelled);step++) {
        demux_log log;demux_step(&e,spelled,step,&log);
        assert(log.begins==1);
        assert(!strcmp(log.args.s,"{\"text\":\"a</arg_value> b</tool_call> c\"}"));
        log_free(&log);
    }
    sbuf o2 = {0}, t2 = {0};
    assert(tool_envelope_map(&e, spelled, strlen(spelled), &o2, &t2) == 1);
    free(o2.s); free(t2.s);
    // truncated: never a call; a budget cut keeps "length", the model's own
    // end is a fault
    const char *cut = "Saving.<tool_call>save<arg_key>text</arg_key><arg_value>00";
    sbuf o3 = {0}, t3 = {0};
    assert(tool_envelope_map(&e, cut, strlen(cut), &o3, &t3) < 0 && !t3.n);
    free(o3.s); free(t3.s);
    for (int truncated = 0; truncated < 2; truncated++) {
        demux_log l; memset(&l, 0, sizeof l);
        tool_stream_sink sink = { &l, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
        tool_stream s; tool_stream_init(&s, &e, &sink);
        for (size_t i = 0; i < strlen(cut); i++) assert(tool_stream_feed(&s, cut + i, 1) == 0);
        assert(tool_stream_finish_ex(&s, truncated == 1) == (truncated ? 0 : -1));
        assert(l.begins == 0 && !tool_stream_called(&s));
        assert(!strcmp(l.content.s, "Saving."));
        tool_stream_free(&s); log_free(&l);
    }
    // a value that does not fit its type is refused, buffered and streamed
    const char *bad = "<tool_call>save<arg_key>text</arg_key><arg_value>x</arg_value><arg_key>n</arg_key><arg_value>two</arg_value></tool_call>";
    sbuf o4 = {0}, t4 = {0};
    assert(tool_envelope_map(&e, bad, strlen(bad), &o4, &t4) < 0);
    free(o4.s); free(t4.s);
    {
        demux_log l; memset(&l, 0, sizeof l);
        tool_stream_sink sink = { &l, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
        tool_stream s; tool_stream_init(&s, &e, &sink);
        assert(tool_stream_feed(&s, bad, (int)strlen(bad)) == 0);
        assert(tool_stream_finish(&s) == -1);
        assert(l.begins == 0);
        tool_stream_free(&s); log_free(&l);
    }
    // required: no grammar for this syntax, the generic envelope
    tool_envelope r; bool skip2 = false;
    jv *choice = parse("\"required\"");
    assert(tool_envelope_build(tools, choice, NULL, &r, err, sizeof err) == 1);
    tool_decl_native(TMPL_SPARK25, true, true, tools, &r, &skip2);
    assert(r.proto == TP_GENERIC && !skip2);
    tool_envelope_free(&r); jv_free(choice);
    // flint writes the same calls: the same protocol, auto and required alike
    tool_envelope fl; bool skip3 = false;
    assert(tool_envelope_build(tools, NULL, NULL, &fl, err, sizeof err) == 1);
    tool_decl_native(TMPL_FLINT, true, true, tools, &fl, &skip3);
    assert(fl.proto == TP_ARGKV && fl.parse_only && skip3);
    tool_envelope_free(&fl);
    tool_envelope_free(&e); jv_free(tools);
}

// K2-Horizon's calls: the Spark pairs in <ifm|...> tags, one
// <ifm|tool_call>NAME per call inside a <ifm|tool_calls> block, newlines
// between the parts. Parse-only, typed by the declaration; the frame is
// framing on both surfaces (the content stops before the newline the
// template writes in front of it), and a parsed call replays as the bytes
// the model wrote.
static void test_k2h_ifm_calls(void) {
    jv *tools = parse("[{\"type\":\"function\",\"function\":{\"name\":\"save\",\"parameters\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}},\"required\":[\"text\"]}}}]");
    tool_envelope e; char err[192]; bool skip = false;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    tool_decl_native(TMPL_K2H, true, true, tools, &e, &skip);
    assert(e.proto == TP_IFM_ARGKV && e.parse_only && skip);
    assert(!strcmp(tool_envelope_protocol_name(&e), "ifm_argkv_xml"));
    const char *block = "<ifm|tool_calls>\n<ifm|tool_call>save\n"
                        "<ifm|arg_key>text</ifm|arg_key>\n<ifm|arg_value>001</ifm|arg_value>\n"
                        "<ifm|arg_key>n</ifm|arg_key>\n<ifm|arg_value>2</ifm|arg_value>\n"
                        "</ifm|tool_call>\n</ifm|tool_calls>";
    char doc[512];
    snprintf(doc, sizeof doc, "Checking.\n%s<|ifm|im_end|>", block);
    sbuf out = {0}, tc = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &out, &tc) == 1);
    assert(!strcmp(out.s, "Checking."));
    sbuf wrapped = {0}; sb_lit(&wrapped,"[");sb_put(&wrapped,tc.s,tc.n);sb_lit(&wrapped,"]");
    jv *calls = parse(wrapped.s);
    assert(!strcmp(jv_str(jv_get(jv_get(calls->items[0],"function"),"arguments"),""), "{\"text\":\"001\",\"n\":2}"));
    // replayed, the call is the model's own block, and the turn its body
    sbuf replay = {0};
    tool_history_render_for(TMPL_K2H, calls, true, &replay);
    assert(!strcmp(replay.s, block));
    sbuf body = {0};
    k2h_assistant_body(NULL, NULL, out.s, calls, &body);
    tok_strip_marks(body.s);
    char want[640];
    snprintf(want, sizeof want, "<ifm|think>\n</ifm|think>\nChecking.\n%s", block);
    assert(!strcmp(body.s, want));
    free(replay.s); free(body.s);
    jv_free(calls);free(wrapped.s);free(out.s);free(tc.s);
    for (size_t step=1;step<=strlen(doc);step++) {
        demux_log log;demux_step(&e,doc,step,&log);
        assert(log.begins==1 && log.ends==1);
        assert(!strcmp(log.content.s,"Checking."));
        assert(!strcmp(log.args.s,"{\"text\":\"001\",\"n\":2}"));
        log_free(&log);
    }
    // two calls in one block and no prose: no content on either surface,
    // the frame never leaks
    const char *two = "<ifm|tool_calls>\n<ifm|tool_call>save\n<ifm|arg_key>text</ifm|arg_key>\n"
                      "<ifm|arg_value>a</ifm|arg_value>\n</ifm|tool_call>\n<ifm|tool_call>save\n"
                      "<ifm|arg_key>text</ifm|arg_key>\n<ifm|arg_value>b</ifm|arg_value>\n"
                      "</ifm|tool_call>\n</ifm|tool_calls><|ifm|im_end|>";
    for (size_t step=1;step<=strlen(two);step++) {
        demux_log l2; demux_step(&e, two, step, &l2);
        assert(l2.begins == 2 && !strcmp(l2.names.s, "save save") && (!l2.content.s || !l2.content.n));
        log_free(&l2);
    }
    sbuf o1 = {0}, t1 = {0};
    assert(tool_envelope_map(&e, two, strlen(two), &o1, &t1) == 2 && (!o1.s || !o1.n));
    free(o1.s); free(t1.s);
    // prose that ends in a newline and no call keeps its newline
    const char *prose = "Line one.\nLine two.\n<|ifm|im_end|>";
    for (size_t step=1;step<=strlen(prose);step++) {
        demux_log l3; demux_step(&e, prose, step, &l3);
        assert(l3.begins == 0 && !strcmp(l3.content.s, "Line one.\nLine two.\n"));
        log_free(&l3);
    }
    // a value that spells the closing tags: it ends at the </ifm|arg_value>
    // a valid continuation follows, at every chunk size
    const char *spelled = "<ifm|tool_calls>\n<ifm|tool_call>save\n<ifm|arg_key>text</ifm|arg_key>\n"
                          "<ifm|arg_value>a</ifm|arg_value> b</ifm|tool_call> c</ifm|arg_value>\n"
                          "</ifm|tool_call>\n</ifm|tool_calls>";
    for (size_t step=1;step<=strlen(spelled);step++) {
        demux_log log;demux_step(&e,spelled,step,&log);
        assert(log.begins==1);
        assert(!strcmp(log.args.s,"{\"text\":\"a</ifm|arg_value> b</ifm|tool_call> c\"}"));
        log_free(&log);
    }
    // truncated: never a call; a budget cut keeps "length", the model's own
    // end is a fault
    const char *cut = "Saving.\n<ifm|tool_calls>\n<ifm|tool_call>save\n<ifm|arg_key>text</ifm|arg_key>\n<ifm|arg_value>00";
    sbuf o3 = {0}, t3 = {0};
    assert(tool_envelope_map(&e, cut, strlen(cut), &o3, &t3) < 0 && !t3.n);
    free(o3.s); free(t3.s);
    for (int truncated = 0; truncated < 2; truncated++) {
        demux_log l; memset(&l, 0, sizeof l);
        tool_stream_sink sink = { &l, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
        tool_stream s; tool_stream_init(&s, &e, &sink);
        for (size_t i = 0; i < strlen(cut); i++) assert(tool_stream_feed(&s, cut + i, 1) == 0);
        assert(tool_stream_finish_ex(&s, truncated == 1) == (truncated ? 0 : -1));
        assert(l.begins == 0 && !tool_stream_called(&s));
        assert(!strcmp(l.content.s, "Saving."));
        tool_stream_free(&s); log_free(&l);
    }
    // required: no grammar for this syntax, the generic envelope
    tool_envelope r; bool skip2 = false;
    jv *choice = parse("\"required\"");
    assert(tool_envelope_build(tools, choice, NULL, &r, err, sizeof err) == 1);
    tool_decl_native(TMPL_K2H, true, true, tools, &r, &skip2);
    assert(r.proto == TP_GENERIC && !skip2);
    tool_envelope_free(&r); jv_free(choice);
    tool_envelope_free(&e); jv_free(tools);
}

// MiniCPM5's XML protocol: bare <function name="N"><param name="K">V</param>
// </function> blocks in the content, parse-only (never constrained), typed by
// the declaration. The three failure classes that bit the other XML family
// are pinned: a truncated call never becomes a call on either surface, a
// CDATA payload keeps an inner `]]>` that is not followed by `</param>`, and
// a bare '<' or '&' in an unwrapped value is text.
// LFM2's Python call list: one block `<|tool_call_start|>[name(k=v), ...]
// <|tool_call_end|>` (the two markers reach the demultiplexer spelled, see
// engine.c decode_piece), parse-only, read by a strict literal grammar that
// evaluates nothing. Pinned: the literal forms the template writes and the
// JSON spellings its tojson'd containers carry; brackets, quotes and the
// closing marker inside strings; every expression that is not a literal
// leaves the block as text; a truncated call is never a call on either
// surface; every chunk size.
static void test_lfm2_native_calls(void) {
    jv *tools = parse("[{\"type\":\"function\",\"function\":{\"name\":\"save\",\"parameters\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}},\"required\":[\"text\"]}}}]");
    tool_envelope e; char err[192]; bool skip = false;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    tool_decl_native(TMPL_LFM2, true, true, tools, &e, &skip);
    assert(e.proto == TP_LFM2 && e.parse_only && skip);
    assert(!strcmp(tool_envelope_protocol_name(&e), "lfm2_python"));

    static const struct { const char *doc, *content, *names, *args; } ok[] = {
        { "Checking.<|tool_call_start|>[save(text='001', n=2)]<|tool_call_end|>",
          "Checking.", "save", "{\"text\":\"001\",\"n\":2}" },
        { "<|tool_call_start|>[save(text='a'), save(text=\"b\")]<|tool_call_end|>",
          "", "save save", "{\"text\":\"a\"}{\"text\":\"b\"}" },
        // the template's own escapes, both quote styles, every literal form
        { "<|tool_call_start|>[save(text='it\\'s \\\\ a\\nb', q=\"dq \\\"x\\\"\", "
          "l=[1, \"x\", true, None], d={'k': [False, null]}, f=1.5, e=-2e3, z=.5, "
          "w=5., b=True, u='\\u00e9\\x41')]<|tool_call_end|>",
          "", "save",
          "{\"text\":\"it's \\\\ a\\nb\",\"q\":\"dq \\\"x\\\"\",\"l\":[1,\"x\",true,null],"
          "\"d\":{\"k\":[false,null]},\"f\":1.5,\"e\":-2e3,\"z\":0.5,\"w\":5.0,"
          "\"b\":true,\"u\":\"\xc3\xa9" "A\"}" },
        // brackets, parentheses, quotes and the closing marker inside strings
        { "<|tool_call_start|>[save(text='a]b)c[(', n=\"q'q\")]<|tool_call_end|>",
          "", "save", "{\"text\":\"a]b)c[(\",\"n\":\"q'q\"}" },
        { "<|tool_call_start|>[save(text=']<|tool_call_end|>')]<|tool_call_end|>",
          "", "save", "{\"text\":\"]<|tool_call_end|>\"}" },
        // whitespace the grammar allows, and trailing commas
        { "<|tool_call_start|>[ save( text = 'x' , ) , ]<|tool_call_end|>", "", "save",
          "{\"text\":\"x\"}" },
    };
    for (size_t c = 0; c < sizeof(ok) / sizeof(*ok); c++)
        for (size_t step = 1; step <= strlen(ok[c].doc); step++) {
            demux_log log; demux_step(&e, ok[c].doc, step, &log);
            if (strcmp(log.names.s ? log.names.s : "", ok[c].names) ||
                strcmp(log.args.s ? log.args.s : "", ok[c].args) ||
                strcmp(log.content.s ? log.content.s : "", ok[c].content))
                fprintf(stderr, "lfm2 case %zu step %zu: names '%s' args '%s' content '%s'\n",
                        c, step, log.names.s, log.args.s, log.content.s);
            assert(!strcmp(log.names.s ? log.names.s : "", ok[c].names));
            assert(!strcmp(log.args.s ? log.args.s : "", ok[c].args));
            assert(!strcmp(log.content.s ? log.content.s : "", ok[c].content));
            log_free(&log);
        }

    // not a call: a name, an operator, a call, a positional argument, an
    // empty list, a repeated key, a tuple, a raw newline in a quoted string,
    // a list not followed by the closing marker. Each turn is text, verbatim.
    static const char *const text[] = {
        "<|tool_call_start|>[save(text=x)]<|tool_call_end|>",
        "<|tool_call_start|>[save(n=1+2)]<|tool_call_end|>",
        "<|tool_call_start|>[save(text=str(1))]<|tool_call_end|>",
        "<|tool_call_start|>[save('pos')]<|tool_call_end|>",
        "<|tool_call_start|>[]<|tool_call_end|>",
        "<|tool_call_start|>[save(n=1, n=2)]<|tool_call_end|>",
        "<|tool_call_start|>[save(n=(1, 2))]<|tool_call_end|>",
        "<|tool_call_start|>[save(text='a\nb')]<|tool_call_end|>",
        "<|tool_call_start|>[save(n=1)] and then<|tool_call_end|>",
        "<|tool_call_start|>save(n=1)<|tool_call_end|>",
        "Use <|tool_call_start|> to call a tool.",
        "<|tool_call_start|>[save(n=Truex)]<|tool_call_end|>",
        "<|tool_call_start|>[save(n=01)]<|tool_call_end|>",
    };
    for (size_t c = 0; c < sizeof(text) / sizeof(*text); c++)
        for (size_t step = 1; step <= strlen(text[c]); step++) {
            demux_log log; demux_step(&e, text[c], step, &log);
            if (log.begins || strcmp(log.content.s ? log.content.s : "", text[c]))
                fprintf(stderr, "lfm2 text case %zu step %zu: begins %d content '%s'\n",
                        c, step, log.begins, log.content.s);
            assert(log.begins == 0 && !log.called);
            assert(!strcmp(log.content.s ? log.content.s : "", text[c]));
            log_free(&log);
        }

    // a turn may carry at most TOOL_STREAM_MAX_CALLS calls; one more is text
    sbuf many = {0};
    sb_lit(&many, "<|tool_call_start|>[");
    for (int i = 0; i <= TOOL_STREAM_MAX_CALLS; i++) sb_lit(&many, i ? ", save(n=1)" : "save(n=1)");
    sb_lit(&many, "]<|tool_call_end|>");
    demux_log lm; demux(&e, many.s, &lm);
    assert(lm.begins == 0 && !strcmp(lm.content.s, many.s));
    log_free(&lm); free(many.s);

    // truncated, streamed and buffered: half a call is never a call. A budget
    // cut keeps "length" (0); the model's own end with a call begun is a
    // fault (-1); the prose before the block is kept either way.
    const char *cut = "Saving.<|tool_call_start|>[save(text='00";
    for (int truncated = 0; truncated < 2; truncated++) {
        for (size_t step = 1; step <= strlen(cut); step++) {
            demux_log l; memset(&l, 0, sizeof l);
            tool_stream_sink sink = { &l, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
            tool_stream s; tool_stream_init(&s, &e, &sink);
            for (size_t i = 0; i < strlen(cut); i += step) {
                size_t k = strlen(cut) - i < step ? strlen(cut) - i : step;
                assert(tool_stream_feed(&s, cut + i, (int)k) == 0);
            }
            assert(tool_stream_finish_ex(&s, truncated == 1) == (truncated ? 0 : -1));
            assert(l.begins == 0 && !tool_stream_called(&s));
            assert(!strcmp(l.content.s, "Saving."));
            tool_stream_free(&s); log_free(&l);
        }
        sbuf o = {0}, t = {0};
        int n_calls = -1;
        int rc = tool_stream_map(&e, cut, strlen(cut), truncated == 1, &o, &t, &n_calls);
        assert(rc == (truncated ? 0 : -1) && n_calls == 0 && !t.n);
        assert(!strcmp(o.s, "Saving."));
        free(o.s); free(t.s);
    }
    // a block cut before any call began was prose: text on the model's end
    demux_log lp; memset(&lp, 0, sizeof lp);
    {
        tool_stream_sink sink = { &lp, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
        tool_stream s; tool_stream_init(&s, &e, &sink);
        assert(tool_stream_feed(&s, "Note <|tool_call_start|>[", 25) == 0);
        assert(tool_stream_finish_ex(&s, false) == 0);
        assert(!strcmp(lp.content.s, "Note <|tool_call_start|>["));
        tool_stream_free(&s);
    }
    log_free(&lp);

    // the buffered mapper reads exactly what the stream reads
    sbuf o = {0}, t = {0};
    assert(tool_envelope_map(&e, ok[0].doc, strlen(ok[0].doc), &o, &t) == 1);
    assert(!strcmp(o.s, "Checking."));
    assert(strstr(t.s, "\"name\":\"save\"") && strstr(t.s, "{\\\"text\\\":\\\"001\\\",\\\"n\\\":2}"));
    free(o.s); free(t.s);

    // replay: a history call is written as the template's format_arg_value
    // spells it, and reads back to the same arguments
    jv *calls = parse("[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"save\","
                      "\"arguments\":\"{\\\"text\\\":\\\"it's\\\\\\\\\\\\nx\\\",\\\"n\\\":2,"
                      "\\\"ok\\\":true,\\\"no\\\":null,\\\"l\\\":[1,\\\"a\\\"],\\\"f\\\":1.5}\"}}]");
    sbuf r = {0};
    tool_history_render_for(TMPL_LFM2, calls, false, &r);
    sb_put(&r, "", 0);
    r.n = tok_strip_marks(r.s);
    const char *want = "<|tool_call_start|>[save(text='it\\'s\\\\\\nx', n=2, ok=True, "
                       "no=None, l=[1, \"a\"], f=1.5)]<|tool_call_end|>";
    const char *flat = r.s;
    if (strcmp(flat, want)) fprintf(stderr, "lfm2 replay: %s\n", flat);
    assert(!strcmp(flat, want));
    demux_log lr; demux(&e, flat, &lr);
    assert(lr.begins == 1 && !strcmp(lr.args.s,
           "{\"text\":\"it's\\\\\\nx\",\"n\":2,\"ok\":true,\"no\":null,\"l\":[1,\"a\"],\"f\":1.5}"));
    log_free(&lr);
    free(r.s); jv_free(calls);
    tool_envelope_free(&e); jv_free(tools);
}

// LFM2.5-8B's revision (TMPL_LFM2_8B) writes a string argument raw between
// single quotes, so its model writes them raw (TP_LFM2_RAW): a quote inside a
// value is not escaped, a backslash is itself, a line break is a line break.
// A value ends at the first quote a valid continuation follows. Pinned at
// every chunk size: the hostile raw forms, the one thing the text cannot say
// (a value that spells `', KEY=` splits there), that TMPL_LFM2's escapes do
// not reach the raw reader and the raw reading does not reach the escaped
// one, both writers, and each revision's replay reading back to its own
// arguments.
static void lfm2_doc_case(const tool_envelope *e, const char *doc, const char *names,
                          const char *args, const char *content, const char *what) {
    for (size_t step = 1; step <= strlen(doc); step++) {
        demux_log log; demux_step(e, doc, step, &log);
        if (strcmp(log.names.s ? log.names.s : "", names) ||
            strcmp(log.args.s ? log.args.s : "", args) ||
            strcmp(log.content.s ? log.content.s : "", content))
            fprintf(stderr, "%s step %zu: names '%s' args '%s' content '%s'\n",
                    what, step, log.names.s, log.args.s, log.content.s);
        assert(!strcmp(log.names.s ? log.names.s : "", names));
        assert(!strcmp(log.args.s ? log.args.s : "", args));
        assert(!strcmp(log.content.s ? log.content.s : "", content));
        log_free(&log);
    }
}

static void test_lfm2_8b_raw_calls(void) {
    jv *tools = parse("[{\"type\":\"function\",\"function\":{\"name\":\"save\",\"parameters\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}},\"required\":[\"text\"]}}}]");
    tool_envelope e, x; char err[192]; bool skip = false, skip2 = false;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    tool_decl_native(TMPL_LFM2_8B, true, true, tools, &e, &skip);
    assert(e.proto == TP_LFM2_RAW && e.parse_only && skip);
    assert(!strcmp(tool_envelope_protocol_name(&e), "lfm2_python_raw"));
    assert(tool_envelope_build(tools, NULL, NULL, &x, err, sizeof err) == 1);
    tool_decl_native(TMPL_LFM2, true, true, tools, &x, &skip2);
    assert(x.proto == TP_LFM2);

    static const struct { const char *doc, *names, *args; } ok[] = {
        { "<|tool_call_start|>[save(text='001', n=2)]<|tool_call_end|>",
          "save", "{\"text\":\"001\",\"n\":2}" },
        // a quote inside, and a quote then text that is no continuation
        { "<|tool_call_start|>[save(text='it's here')]<|tool_call_end|>",
          "save", "{\"text\":\"it's here\"}" },
        { "<|tool_call_start|>[save(text='a', b')]<|tool_call_end|>",
          "save", "{\"text\":\"a', b\"}" },
        // backslashes and a line break as they are
        { "<|tool_call_start|>[save(text='C:\\new\\\\x \"q\"\nline')]<|tool_call_end|>",
          "save", "{\"text\":\"C:\\\\new\\\\\\\\x \\\"q\\\"\\nline\"}" },
        // the end of a call spelled inside, and the closing marker
        { "<|tool_call_start|>[save(text='x')] y')]<|tool_call_end|>",
          "save", "{\"text\":\"x')] y\"}" },
        { "<|tool_call_start|>[save(text=']<|tool_call_end|>')]<|tool_call_end|>",
          "save", "{\"text\":\"]<|tool_call_end|>\"}" },
        // two calls, a quote in the first value
        { "<|tool_call_start|>[save(text='a'b'), save(n=1)]<|tool_call_end|>",
          "save save", "{\"text\":\"a'b\"}{\"n\":1}" },
        // a list is Python's str() of it, a mapping its tojson: their strings
        // keep the escapes repr and tojson write; a double-quoted value too
        { "<|tool_call_start|>[save(items=['a', \"it's\", 'b\\'c', 1, True, None], "
          "m={\"k\": \"v\\\"w\"}, q=\"d\\\"q\")]<|tool_call_end|>",
          "save", "{\"items\":[\"a\",\"it's\",\"b'c\",1,true,null],\"m\":{\"k\":\"v\\\"w\"},"
          "\"q\":\"d\\\"q\"}" },
        // the limit: a value that spells `', KEY='` reads as two arguments,
        // as it does to any reader of what the template writes
        { "<|tool_call_start|>[save(text='x', n='y')]<|tool_call_end|>",
          "save", "{\"text\":\"x\",\"n\":\"y\"}" },
    };
    for (size_t c = 0; c < sizeof ok / sizeof *ok; c++)
        lfm2_doc_case(&e, ok[c].doc, ok[c].names, ok[c].args, "", "lfm2-8b raw case");

    // the two readers on the same text: the raw one keeps a backslash, the
    // escaped one decodes it; the escaped spelling of a quote is two bytes to
    // the raw reader, and a raw quote is no call to the escaped one
    lfm2_doc_case(&e, "<|tool_call_start|>[save(text='C:\\new')]<|tool_call_end|>",
                  "save", "{\"text\":\"C:\\\\new\"}", "", "raw reads \\n raw");
    lfm2_doc_case(&x, "<|tool_call_start|>[save(text='C:\\new')]<|tool_call_end|>",
                  "save", "{\"text\":\"C:\\new\"}", "", "escaped decodes \\n");
    lfm2_doc_case(&e, "<|tool_call_start|>[save(text='it\\'s')]<|tool_call_end|>",
                  "save", "{\"text\":\"it\\\\'s\"}", "", "raw keeps the backslash");
    lfm2_doc_case(&x, "<|tool_call_start|>[save(text='it's')]<|tool_call_end|>",
                  "", "", "<|tool_call_start|>[save(text='it's')]<|tool_call_end|>",
                  "a raw quote is no call to the escaped reader");

    // truncated, streamed and buffered: an open raw value is never a call
    const char *cut = "Saving.<|tool_call_start|>[save(text='it's 00";
    for (int truncated = 0; truncated < 2; truncated++) {
        sbuf o = {0}, t = {0};
        int n_calls = -1;
        int rc = tool_stream_map(&e, cut, strlen(cut), truncated == 1, &o, &t, &n_calls);
        assert(rc == (truncated ? 0 : -1) && n_calls == 0 && !t.n);
        assert(!strcmp(o.s, "Saving."));
        free(o.s); free(t.s);
    }

    // the writers: one call, each revision's spelling of the same values, and
    // each reads back through its own reader to the arguments it was given
    jv *calls = parse("[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"save\","
                      "\"arguments\":\"{\\\"text\\\":\\\"it's \\\\\\\\ C:\\\\\\\\new\\\\nline\\\","
                      "\\\"l\\\":[\\\"a\\\",\\\"it's\\\",1,2.5,true,null],"
                      "\\\"m\\\":{\\\"k\\\":\\\"v\\\"},\\\"n\\\":3,\\\"ok\\\":false,\\\"no\\\":null}\"}}]");
    const char *want_args = "{\"text\":\"it's \\\\ C:\\\\new\\nline\",\"l\":[\"a\",\"it's\",1,2.5,true,null],"
                            "\"m\":{\"k\":\"v\"},\"n\":3,\"ok\":false,\"no\":null}";
    static const struct { int tmpl; const char *want; } W[] = {
        { TMPL_LFM2_8B, "<|tool_call_start|>[save(text='it's \\ C:\\new\nline', "
                        "l=['a', \"it's\", 1, 2.5, True, None], m={\"k\": \"v\"}, n=3, ok=False, "
                        "no=None)]<|tool_call_end|>" },
        { TMPL_LFM2,    "<|tool_call_start|>[save(text='it\\'s \\\\ C:\\\\new\\nline', "
                        "l=[\"a\", \"it's\", 1, 2.5, true, null], m={\"k\": \"v\"}, n=3, ok=False, "
                        "no=None)]<|tool_call_end|>" },
    };
    for (size_t w = 0; w < 2; w++) {
        sbuf r = {0};
        tool_history_render_for(W[w].tmpl, calls, false, &r);
        sb_put(&r, "", 0);
        r.n = tok_strip_marks(r.s);
        if (strcmp(r.s, W[w].want)) fprintf(stderr, "lfm2 writer %zu: %s\n", w, r.s);
        assert(!strcmp(r.s, W[w].want));
        demux_log l; demux(w == 0 ? &e : &x, r.s, &l);
        if (l.begins != 1 || strcmp(l.args.s, want_args)) fprintf(stderr, "lfm2 read-back %zu: %s\n", w, l.args.s);
        assert(l.begins == 1 && !strcmp(l.args.s, want_args));
        log_free(&l);
        free(r.s);
    }
    jv_free(calls);
    tool_envelope_free(&e); tool_envelope_free(&x); jv_free(tools);
}

static void test_minicpm5_native_calls(void) {
    jv *tools = parse("[{\"type\":\"function\",\"function\":{\"name\":\"save\",\"parameters\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}},\"required\":[\"text\"]}}}]");
    tool_envelope e; char err[192]; bool skip = false;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    tool_decl_native(TMPL_MINICPM5, true, true, tools, &e, &skip);
    assert(e.proto == TP_MINICPM_XML && e.parse_only && skip);
    assert(!strcmp(tool_envelope_protocol_name(&e), "minicpm5_xml"));

    // prose, then one call with a string and an integer member
    const char *doc = "Checking.\n<function name=\"save\"><param name=\"text\">001</param><param name=\"n\">2</param></function>";
    sbuf out = {0}, tc = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &out, &tc) == 1);
    assert(!strcmp(out.s, "Checking.\n"));
    sbuf wrapped = {0}; sb_lit(&wrapped,"[");sb_put(&wrapped,tc.s,tc.n);sb_lit(&wrapped,"]");
    jv *calls = parse(wrapped.s);
    assert(calls && calls->n == 1);
    assert(!strcmp(jv_str(jv_get(jv_get(calls->items[0],"function"),"name"),""), "save"));
    assert(!strcmp(jv_str(jv_get(jv_get(calls->items[0],"function"),"arguments"),""), "{\"text\":\"001\",\"n\":2}"));
    jv_free(calls);free(wrapped.s);free(out.s);free(tc.s);
    // streamed at every chunk size: the same one call, the prose before it
    for (size_t step=1;step<=strlen(doc);step++) {
        demux_log log;demux_step(&e,doc,step,&log);
        assert(log.begins==1 && log.ends==1);
        assert(!strcmp(log.content.s,"Checking.\n"));
        assert(!strcmp(log.args.s,"{\"text\":\"001\",\"n\":2}"));
        log_free(&log);
    }

    // two calls in one turn, the model's newline between them is framing
    const char *two = "<function name=\"save\"><param name=\"text\">a</param></function>\n"
                      "<function name=\"save\"><param name=\"text\">b</param></function><|im_end|>";
    demux_log log2; demux(&e, two, &log2);
    assert(log2.begins == 2 && log2.ends == 2 && !strcmp(log2.names.s, "save save"));
    assert(!log2.content.s || !log2.content.n);
    log_free(&log2);

    // CDATA: an inner `]]>` not followed by </param> stays in the value, and
    // so does a '<'; an unwrapped value keeps a bare '<' and '&' as text
    const char *cd = "<function name=\"save\"><param name=\"text\"><![CDATA[x ]]> y <z]]></param></function>";
    sbuf o2 = {0}, t2 = {0};
    assert(tool_envelope_map(&e, cd, strlen(cd), &o2, &t2) == 1);
    assert(strstr(t2.s, "\\\"text\\\":\\\"x ]]> y <z\\\"") != NULL);
    free(o2.s); free(t2.s);
    demux_log log3; demux(&e, cd, &log3);
    assert(log3.begins == 1 && !strcmp(log3.args.s, "{\"text\":\"x ]]> y <z\"}"));
    log_free(&log3);
    const char *bare = "<function name=\"save\"><param name=\"text\">a < b & c</param></function>";
    demux_log log4; demux(&e, bare, &log4);
    assert(log4.begins == 1 && !strcmp(log4.args.s, "{\"text\":\"a < b & c\"}"));
    log_free(&log4);
    // a CDATA value may even spell the closing tags
    const char *tags = "<function name=\"save\"><param name=\"text\"><![CDATA[</param></function>]]></param></function>";
    demux_log log5; demux(&e, tags, &log5);
    assert(log5.begins == 1 && !strcmp(log5.args.s, "{\"text\":\"</param></function>\"}"));
    log_free(&log5);

    // truncated: half a call is not a call, buffered or streamed
    const char *cut = "Saving.\n<function name=\"save\"><param name=\"text\">001";
    sbuf o3 = {0}, t3 = {0};
    assert(tool_envelope_map(&e, cut, strlen(cut), &o3, &t3) < 0);
    assert(!t3.n);
    free(o3.s); free(t3.s);
    for (int truncated = 0; truncated < 2; truncated++) {
        demux_log l; memset(&l, 0, sizeof l);
        tool_stream_sink sink = { &l, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
        tool_stream s; tool_stream_init(&s, &e, &sink);
        for (size_t i = 0; i < strlen(cut); i++) assert(tool_stream_feed(&s, cut + i, 1) == 0);
        // a budget cut keeps "length" (0); the model's own end is a fault (-1)
        assert(tool_stream_finish_ex(&s, truncated == 1) == (truncated ? 0 : -1));
        assert(l.begins == 0 && l.ends == 0 && !tool_stream_called(&s));
        assert(!strcmp(l.content.s, "Saving.\n"));
        tool_stream_free(&s); log_free(&l);
    }
    // an undeclared member or a value that does not fit its type is refused
    const char *bad = "<function name=\"save\"><param name=\"text\">x</param><param name=\"n\">two</param></function>";
    sbuf o4 = {0}, t4 = {0};
    assert(tool_envelope_map(&e, bad, strlen(bad), &o4, &t4) < 0);
    free(o4.s); free(t4.s);
    {   // streamed: the block is dropped and the fault reaches the finish
        demux_log l; memset(&l, 0, sizeof l);
        tool_stream_sink sink = { &l, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
        tool_stream s; tool_stream_init(&s, &e, &sink);
        assert(tool_stream_feed(&s, bad, (int)strlen(bad)) == 0);
        assert(tool_stream_finish(&s) == -1);
        assert(l.begins == 0 && !tool_stream_called(&s));
        tool_stream_free(&s); log_free(&l);
    }
    tool_envelope_free(&e); jv_free(tools);
}

// The parser does not depend on the grammar's member order: parameters
// arrive in any order and the arguments object is assembled in the declared
// one, which is the order the schema validator accepts. Unknown parameters
// stay refused by the schema check, not by the ordering.
static void test_coder_parameters_in_any_order(void) {
    jv *tools = parse(TOOLS);
    tool_envelope e; char err[192]; bool skip = false;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    tool_decl_native(TMPL_QWEN3_CODER, true, true, tools, &e, &skip);
    const char *doc = "<tool_call>\n<function=add>\n<parameter=b>\n2\n</parameter>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>";
    sbuf out = {0}, tc = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &out, &tc) == 1);
    sbuf wrapped = {0}; sb_lit(&wrapped, "["); sb_put(&wrapped, tc.s, tc.n); sb_lit(&wrapped, "]");
    jv *calls = parse(wrapped.s);
    assert(!strcmp(jv_str(jv_get(jv_get(calls->items[0], "function"), "arguments"), ""), "{\"a\":1,\"b\":2}"));
    jv_free(calls); free(wrapped.s); free(out.s); free(tc.s);
    const char *unknown = "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n<parameter=zz>\n1\n</parameter>\n</function>\n</tool_call>";
    sbuf out2 = {0}, tc2 = {0};
    assert(tool_envelope_map(&e, unknown, strlen(unknown), &out2, &tc2) < 0);
    free(out2.s); free(tc2.s);
    tool_envelope_free(&e); jv_free(tools);
}

// A JSON call whose string argument spells the closing tag: the first
// `</tool_call>` in the bytes is inside the string, and cutting there hands
// the parser half a document. The tag that closes the call is the first one
// after which the body parses.
// R6.68.19: a model can write a NUL byte (a byte-fallback token). The
// demultiplexers searched their buffer with strstr, so a call behind a NUL
// was invisible while both sat in the buffer: found when the turn arrived a
// byte at a time, missed when it arrived in one piece. The turn is held by
// length; every chunking must give the same call and the same prose.
static void test_a_nul_in_the_turn_does_not_hide_a_call(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    tool_envelope e;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof(err)) == 1);
    e.proto = TP_QWEN;
    e.tools = tools;
    static const char doc[] =
        "a\0b<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
        "{\"city\":\"Oslo\"}}\n</tool_call>";
    size_t len = sizeof doc - 1;
    for (size_t step = 1; step <= len; step++) {
        demux_log log;
        memset(&log, 0, sizeof log);
        tool_stream_sink sink = { &log, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
        tool_stream s;
        tool_stream_init(&s, &e, &sink);
        for (size_t i = 0; i < len; i += step) {
            size_t k = len - i < step ? len - i : step;
            assert(tool_stream_feed(&s, doc + i, (int)k) == 0);
        }
        assert(tool_stream_finish(&s) == 0);
        assert(tool_stream_called(&s) && log.begins == 1 && log.ends == 1);
        assert(!strcmp(log.name, "get_weather"));
        assert(!strcmp(log.args.s, "{\"city\":\"Oslo\"}"));
        assert(log.content.n == 3 && !memcmp(log.content.s, "a\0b", 3));
        tool_stream_free(&s);
        log_free(&log);
    }
    tool_envelope_free(&e);
    jv_free(tools);
}

static void test_qwen_json_closing_tag_inside_a_string(void) {
    jv *tools = parse("[{\"type\":\"function\",\"function\":{\"name\":\"save\",\"parameters\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"}},\"required\":[\"text\"]}}}]");
    tool_envelope e; char err[192]; bool skip = false;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    tool_decl_native(TMPL_CHATML, true, true, tools, &e, &skip);
    assert(e.proto == TP_QWEN);
    const char *doc = "<tool_call>\n{\"name\": \"save\", \"arguments\": {\"text\": \"the tag </tool_call> is text\"}}\n</tool_call>";
    sbuf out = {0}, tc = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &out, &tc) == 1);
    sbuf wrapped = {0}; sb_lit(&wrapped, "["); sb_put(&wrapped, tc.s, tc.n); sb_lit(&wrapped, "]");
    jv *calls = parse(wrapped.s);
    assert(calls && calls->n == 1);
    assert(!strcmp(jv_str(jv_get(jv_get(calls->items[0], "function"), "arguments"), ""), "{\"text\":\"the tag </tool_call> is text\"}"));
    jv_free(calls); free(wrapped.s); free(out.s); free(tc.s);
    tool_envelope_free(&e); jv_free(tools);
}

// The parse-only XML contract (template.h, tool_envelope.parse_only): Qwen
// 3.8, Granite 4.2 and Ornith speak Qwen3-Coder's wire protocol without its
// grammar. The same demultiplexer serves them, at every byte split, and the
// buffered mapper is that demultiplexer run over the finished turn.
static const char *XML_TOOLS =
    "[{\"type\":\"function\",\"function\":{\"name\":\"glob\",\"parameters\":"
    "{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\"}},"
    "\"required\":[\"pattern\"]}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":"
    "{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"},"
    "\"timeout\":{\"type\":\"integer\"}},\"required\":[\"command\"]}}}]";

static void xml_parse_only_env(int tmpl, jv *tools, tool_envelope *e) {
    char err[192]; bool skip = false;
    assert(tool_envelope_build(tools, NULL, NULL, e, err, sizeof err) == 1);
    tool_decl_native(tmpl, true, true, tools, e, &skip);
    assert(e->proto == TP_QWEN_XML);
    assert(e->parse_only);
    assert(e->max_calls == TOOL_STREAM_MAX_CALLS);
}

static void test_xml_families_share_the_parse_only_contract(void) {
    jv *tools = parse(XML_TOOLS);
    int fams[] = { TMPL_QWEN38, TMPL_GRANITE42, TMPL_ORNITH };
    for (int i = 0; i < 3; i++) {
        tool_envelope e;
        xml_parse_only_env(fams[i], tools, &e);
        tool_envelope_free(&e);
    }
    // Qwen3-Coder's auto turn is parse-only like the others (the constrained
    // XML turn read 2/6 on the real 30B-A3B at its own temperature, the
    // model fighting the raw-string grammar); a required or named choice
    // keeps the grammar on every XML family, because a prompt alone cannot
    // enforce a choice.
    tool_envelope c; char err[192]; bool skip = false;
    assert(tool_envelope_build(tools, NULL, NULL, &c, err, sizeof err) == 1);
    tool_decl_native(TMPL_QWEN3_CODER, true, true, tools, &c, &skip);
    assert(c.proto == TP_QWEN_XML && c.parse_only && c.max_calls == TOOL_STREAM_MAX_CALLS);
    tool_envelope_free(&c);
    jv *required = parse("\"required\"");
    for (int i = 0; i < 4; i++) {
        int fam[] = { TMPL_QWEN3_CODER, TMPL_QWEN38, TMPL_GRANITE42, TMPL_ORNITH };
        tool_envelope r;
        assert(tool_envelope_build(tools, required, NULL, &r, err, sizeof err) == 1);
        tool_decl_native(fam[i], true, true, tools, &r, &skip);
        assert(r.proto == TP_QWEN_XML && !r.parse_only && r.max_calls == 1);
        tool_envelope_free(&r);
    }
    jv_free(required);
    jv_free(tools);
}

// The report's case B: prose, then three calls, at every split.
static void test_xml_parse_only_prose_and_three_calls_every_split(void) {
    jv *tools = parse(XML_TOOLS);
    tool_envelope e; xml_parse_only_env(TMPL_QWEN38, tools, &e);
    const char *doc =
        "I'll check for each file.\n"
        "<tool_call>\n<function=glob>\n<parameter=pattern>\n**/boss.json\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=glob>\n<parameter=pattern>\n**/boss.toml\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n"
        "<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>";
    for (size_t step = 1; step <= strlen(doc); step++) {
        demux_log log; demux_step(&e, doc, step, &log);
        assert(log.begins == 3 && log.ends == 3 && log.called);
        assert(!strcmp(log.names.s, "glob glob bash"));
        assert(!strcmp(log.content.s, "I'll check for each file.\n"));
        // a string stays a string, an integer is typed, in one call each
        assert(!strcmp(log.args.s,
            "{\"pattern\":\"**/boss.json\"}{\"pattern\":\"**/boss.toml\"}"
            "{\"command\":\"ls -la\",\"timeout\":30}"));
        log_free(&log);
    }
    // the buffered mapper sees the same turn
    sbuf content = {0}, tc = {0}; int n = 0;
    assert(tool_stream_map(&e, doc, strlen(doc), false, &content, &tc, &n) == 0);
    assert(n == 3);
    assert(!strcmp(content.s, "I'll check for each file.\n"));
    sbuf wrapped = {0}; sb_lit(&wrapped, "["); sb_put(&wrapped, tc.s, tc.n); sb_lit(&wrapped, "]");
    jv *calls = parse(wrapped.s);
    assert(calls && calls->n == 3);
    assert(!strcmp(jv_str(jv_get(calls->items[2], "id"), ""), "call_2"));
    assert(!strcmp(jv_str(jv_get(jv_get(calls->items[2], "function"), "arguments"), ""),
                   "{\"command\":\"ls -la\",\"timeout\":30}"));
    jv_free(calls); free(wrapped.s); free(content.s); free(tc.s);
    tool_envelope_free(&e); jv_free(tools);
}

// Prose after a call is the model's content too; whitespace between calls is
// the protocol's framing and is not.
static void test_xml_parse_only_keeps_prose_around_calls(void) {
    jv *tools = parse(XML_TOOLS);
    tool_envelope e; xml_parse_only_env(TMPL_GRANITE42, tools, &e);
    const char *doc =
        "First:\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\n"
        "and then I will summarise.";
    demux_log log; demux(&e, doc, &log);
    assert(log.begins == 1);
    assert(!strcmp(log.content.s, "First:\nand then I will summarise."));
    log_free(&log);
    tool_envelope_free(&e); jv_free(tools);
}

// An invalid block (a function nobody declared, a typed parameter that does
// not parse) is neither content nor a call: dropped, the fault reported by
// the finisher, and the valid call after it still arrives.
static void test_xml_parse_only_invalid_block_is_a_fault_not_content(void) {
    jv *tools = parse(XML_TOOLS);
    tool_envelope e; xml_parse_only_env(TMPL_QWEN38, tools, &e);
    const char *docs[] = {
        "<tool_call>\n<function=nosuch>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n"
        "<parameter=timeout>\nsoon\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
        // a required parameter missing: nothing is invented for it
        "<tool_call>\n<function=bash>\n<parameter=timeout>\n3\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
    };
    for (int d = 0; d < 3; d++) {
        for (size_t step = 1; step <= strlen(docs[d]); step += 7) {
            demux_log log; memset(&log, 0, sizeof log);
            tool_stream_sink sink = { &log, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
            tool_stream s; tool_stream_init(&s, &e, &sink);
            size_t len = strlen(docs[d]);
            for (size_t i = 0; i < len; i += step) {
                size_t k = len - i < step ? len - i : step;
                assert(tool_stream_feed(&s, docs[d] + i, (int)k) == 0);
            }
            assert(tool_stream_finish_ex(&s, false) == -1);   // the fault
            assert(log.begins == 1 && !strcmp(log.name, "bash"));
            assert(!strcmp(log.args.s, "{\"command\":\"ls\"}"));
            assert(log.content.n == 0);                        // never content
            tool_stream_free(&s); log_free(&log);
        }
        sbuf content = {0}, tc = {0}; int n = 0;
        assert(tool_stream_map(&e, docs[d], strlen(docs[d]), false, &content, &tc, &n) == -1);
        assert(n == 1 && content.n == 0);
        free(content.s); free(tc.s);
    }
    tool_envelope_free(&e); jv_free(tools);
}

// A call the turn ended inside: on a cut turn it is a truncated call, dropped
// and never completed (the caller keeps "length"); on a turn the model ended
// itself it is a fault. Text that merely mentions the tag is content.
// R2.10: Nemotron 3.5 Lightning-30B-A3B Q4_0 at temperature 0 (six identical
// turns, R4.29 row 1, CUDA) wrote three `<tool_call>` openers, each with a
// complete function block, and one `</tool_call>` at the end. On a
// parse-only (auto) turn each call stands, closed by the next opener, and
// the stream says so (implicit_close, finish_detail
// tool_call_implicit_close). The bytes below are the turn after its
// `</think>` (temp0-three-openers.output.txt, sha256 6a322d4200de5b46...),
// and the seed-6 turn at the file's own sampling (e232b13dc84fc229...).
static const char *LIGHTNING_T0 =
    "\n<tool_call>\n<function=glob>\n<parameter=pattern>\nboss.json\n</parameter>\n</function>\n"
    "<tool_call>\n<function=glob>\n<parameter=pattern>\nboss.toml\n</parameter>\n</function>\n"
    "<tool_call>\n<function=glob>\n<parameter=pattern>\nboss.yaml\n</parameter>\n</function>\n"
    "</tool_call>\n";

static void test_xml_parse_only_call_closed_by_the_next_opener(void) {
    jv *tools = parse(XML_TOOLS);
    tool_envelope e; xml_parse_only_env(TMPL_NEMOTRON35, tools, &e);
    // the fixture: three calls, each with its own pattern, flagged
    sbuf c = {0}, tc = {0}; int n = 0; bool implicit = false;
    assert(tool_stream_map_ex(&e, LIGHTNING_T0, strlen(LIGHTNING_T0), false,
                              &c, &tc, &n, &implicit) == 0);
    assert(n == 3 && implicit);
    assert(strstr(tc.s, "boss.json") && strstr(tc.s, "boss.toml") && strstr(tc.s, "boss.yaml"));
    assert(c.n == 0);
    free(c.s); free(tc.s);
    // the same calls at every chunk boundary a token stream can produce
    for (size_t step = 1; step <= strlen(LIGHTNING_T0); step++) {
        demux_log log; demux_step(&e, LIGHTNING_T0, step, &log);
        assert(log.begins == 3 && log.ends == 3);
        assert(strstr(log.args.s, "{\"pattern\":\"boss.json\"}") &&
               strstr(log.args.s, "{\"pattern\":\"boss.toml\"}") &&
               strstr(log.args.s, "{\"pattern\":\"boss.yaml\"}"));
        assert(log.content.n == 0);
        log_free(&log);
    }
    // three properly closed calls are not a tolerance
    const char *closed =
        "<tool_call>\n<function=glob>\n<parameter=pattern>\na\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=glob>\n<parameter=pattern>\nb\n</parameter>\n</function>\n</tool_call>\n";
    sbuf c2 = {0}, tc2 = {0}; int n2 = 0; bool implicit2 = true;
    assert(tool_stream_map_ex(&e, closed, strlen(closed), false, &c2, &tc2, &n2, &implicit2) == 0);
    assert(n2 == 2 && !implicit2);
    free(c2.s); free(tc2.s);
    // a last call with no closer at all is still a call the model left open:
    // the two closed by an opener stand, the turn reports the fault
    size_t cut = strlen(LIGHTNING_T0) - strlen("</tool_call>\n");
    char *open_end = malloc(cut + 1);
    assert(open_end);
    memcpy(open_end, LIGHTNING_T0, cut);
    open_end[cut] = 0;
    sbuf c3 = {0}, tc3 = {0}; int n3 = 0; bool implicit3 = false;
    assert(tool_stream_map_ex(&e, open_end, strlen(open_end), false, &c3, &tc3, &n3, &implicit3) == -1);
    assert(n3 == 2 && implicit3);
    free(c3.s); free(tc3.s); free(open_end);
    // the seed-6 turn: a parameter in attribute spelling is no call
    const char *attr =
        "\n<tool_call>\n<function=glob>\n<parameter pattern=\"boss.json\"\n</parameter>\n</function>\n</tool_call>\n";
    sbuf c4 = {0}, tc4 = {0}; int n4 = 0; bool implicit4 = false;
    assert(tool_stream_map_ex(&e, attr, strlen(attr), false, &c4, &tc4, &n4, &implicit4) == -1);
    assert(n4 == 0 && !implicit4);
    free(c4.s); free(tc4.s);
    // a constrained turn (the grammar framed it) keeps the closer required
    tool_envelope strict = e;
    strict.parse_only = false;
    sbuf c5 = {0}, tc5 = {0};
    assert(tool_envelope_map(&strict, LIGHTNING_T0, strlen(LIGHTNING_T0), &c5, &tc5) == -1);
    free(c5.s); free(tc5.s);
    tool_envelope_free(&e);   // `strict` is a shallow copy of it
    jv_free(tools);
}

static void test_xml_parse_only_open_block_at_finish(void) {
    jv *tools = parse(XML_TOOLS);
    tool_envelope e; xml_parse_only_env(TMPL_ORNITH, tools, &e);
    const char *cut =
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=bash>\n<parameter=command>\nrm -";
    for (int truncated = 0; truncated < 2; truncated++) {
        demux_log log; memset(&log, 0, sizeof log);
        tool_stream_sink sink = { &log, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
        tool_stream s; tool_stream_init(&s, &e, &sink);
        assert(tool_stream_feed(&s, cut, (int)strlen(cut)) == 0);
        assert(tool_stream_finish_ex(&s, truncated) == (truncated ? 0 : -1));
        assert(log.begins == 1 && log.ends == 1);
        assert(!strcmp(log.args.s, "{\"command\":\"ls\"}"));
        assert(log.content.n == 0);
        tool_stream_free(&s); log_free(&log);
    }
    // a stray second opener is framing, the call behind it is a call
    const char *doubled =
        "<tool_call>\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>";
    for (size_t step = 1; step <= strlen(doubled); step++) {
        demux_log log; demux_step(&e, doubled, step, &log);
        assert(log.begins == 1 && !strcmp(log.args.s, "{\"command\":\"ls\"}"));
        assert(log.content.n == 0);
        log_free(&log);
    }
    sbuf dc = {0}, dtc = {0}; int dn = 0;
    assert(tool_stream_map(&e, doubled, strlen(doubled), false, &dc, &dtc, &dn) == 0 && dn == 1);
    free(dc.s); free(dtc.s);
    // a mention whose sentence also spells the closing tag stays prose
    const char *closing = "The <tool_call> tag is closed by </tool_call>, as the docs say.";
    for (size_t step = 1; step <= strlen(closing); step++) {
        demux_log log; demux_step(&e, closing, step, &log);
        assert(log.begins == 0);
        assert(!strcmp(log.content.s, closing));
        log_free(&log);
    }
    // an opener on its own line that no function follows is stray framing:
    // the answer behind it is the content, the opener is not
    const char *stray = "<tool_call>\nThe code word is X.";
    for (size_t step = 1; step <= strlen(stray); step++) {
        demux_log log; demux_step(&e, stray, step, &log);
        assert(log.begins == 0);
        assert(!strcmp(log.content.s, "The code word is X."));
        log_free(&log);
    }
    const char *mention = "Wrap calls in a <tool_call> block, as the docs say.";
    demux_log log; memset(&log, 0, sizeof log);
    tool_stream_sink sink = { &log, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
    tool_stream s; tool_stream_init(&s, &e, &sink);
    for (size_t i = 0; i < strlen(mention); i++)
        assert(tool_stream_feed(&s, mention + i, 1) == 0);
    assert(tool_stream_finish_ex(&s, false) == 0);
    assert(log.begins == 0);
    assert(!strcmp(log.content.s, mention));
    tool_stream_free(&s); log_free(&log);
    tool_envelope_free(&e); jv_free(tools);
}

// Gemma 4's prose branch hands off to the call at the family's opener, so a
// turn that writes a word before acting (the report's case C) is a call
// with content, not content with framing in it; the buffered map and the
// streamed demultiplexer read it the same way at every split.
static void test_gemma4_prose_then_call(void) {
    jv *tools = parse("[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}}}]");
    char err[192];
    snode *root = schema_compile_gemma4_turn(tools, true, NULL, NULL, false, false, false, err, sizeof err);
    assert(root);
    const char *doc = "I will list the files.\n\n<|tool_call>call:bash{command:<|\"|>ls<|\"|>}<tool_call|>";
    assert(accepts(root, doc));
    tool_envelope e; bool skip = false;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    tool_decl_native(TMPL_GEMMA4_MAINLINE, true, true, tools, &e, &skip);
    assert(e.proto == TP_GEMMA4);
    sbuf out = {0}, tc = {0};
    assert(tool_envelope_map(&e, doc, strlen(doc), &out, &tc) == 1);
    assert(!strcmp(out.s, "I will list the files.\n\n"));
    assert(strstr(tc.s, "{\\\"command\\\":\\\"ls\\\"}"));
    free(out.s); free(tc.s);
    for (size_t step = 1; step <= strlen(doc); step++) {
        demux_log log; demux_step(&e, doc, step, &log);
        assert(log.begins == 1 && log.ends == 1);
        assert(!strcmp(log.content.s, "I will list the files.\n\n"));
        assert(!strcmp(log.args.s, "{\"command\":\"ls\"}"));
        log_free(&log);
    }
    tool_envelope_free(&e); schema_free(root); jv_free(tools);
}

// The native syntax has no insignificant whitespace: a newline between the
// function name and its `>` or before an enum-valued string parameter was
// grammatical (the walker took it for JSON whitespace at the node that
// follows the names), and the parser, which reads the syntax as written,
// then found no declaration named `f\n`. Every node of the call grammar is
// whitespace-significant; the JSON values keep JSON's own rule.
static void test_coder_grammar_has_no_insignificant_whitespace(void) {
    jv *tools = parse("[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"s\":{\"type\":\"string\",\"enum\":[\"a\",\"b\"]},\"n\":{\"type\":\"integer\"}},\"required\":[\"s\"]}}}]");
    char err[192];
    snode *root = schema_compile_qwen_xml_turn(tools, false, NULL, NULL, false, err, sizeof err);
    assert(root);
    assert(accepts(root, "<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>\n</function>\n</tool_call>"));
    assert(feeds(root, "<tool_call>\n<function=f>\n<parameter=s>\na"));
    assert(!feeds(root, "<tool_call>\n<function=f\n"));
    assert(!feeds(root, "<tool_call>\n<function=f>\n<parameter=s>\n\na"));
    assert(!feeds(root, "<tool_call>\n<function=f>\n<parameter=s>\n a"));
    // a JSON-typed value keeps JSON's whitespace rule and the parser trims it
    assert(accepts(root, "<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>\n<parameter=n>\n\n7\n</parameter>\n</function>\n</tool_call>"));
    schema_free(root); jv_free(tools);
}

static void test_qwen_prose_still_constrains_calls(void) {
    jv *tools=parse(TOOLS);char err[192];
    snode *root=schema_compile_qwen_turn(tools,true,NULL,NULL,false,true,err,sizeof err);
    assert(root);
    assert(!accepts(root,"Checking. <tool_call>\n{\"name\": \"undeclared\", \"arguments\": {}}\n</tool_call>"));
    schema_free(root);jv_free(tools);
}

static void test_coder_constrained_turn(void) {
    jv *tools=parse(TOOLS);char err[192];
    snode *root=schema_compile_qwen_xml_turn(tools,true,NULL,NULL,false,err,sizeof err);
    assert(root);
    const char *doc="Checking.\n<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>";
    assert(accepts(root,doc));
    assert(accepts(root,"Tag <tool_call>\nexample<|im_end|>"));
    assert(accepts(root,"<tool_call>\n<func<|im_end|>"));
    assert(!accepts(root,"Checking. <tool_call><function=undeclared>"));
    assert(!accepts(root,"Checking. <tool_call>\r\n\t <function=undeclared>"));
    assert(!accepts(root,"Checking. <tool_call>\n<function=undeclared>"));
    assert(!accepts(root,"<tool_call>\n<function=add>\n</function>\n</tool_call>"));
    tool_envelope e;bool skip=false;
    assert(tool_envelope_build(tools,NULL,NULL,&e,err,sizeof err)==1);
    tool_decl_native(TMPL_QWEN3_CODER,true,true,tools,&e,&skip);
    for (size_t cut=0;cut<=strlen(doc);cut++) {
        sval v;sval_init(&v,root);
        if (!sval_feed(&v,doc,(int)cut)) continue;
        char close[16384];size_t n=sval_close(&v,close,sizeof close);
        assert(n!=SIZE_MAX);
        sbuf whole={0},out={0},tc={0};sb_put(&whole,doc,cut);sb_put(&whole,close,n);
        int calls=tool_envelope_map(&e,whole.s,whole.n,&out,&tc);
        assert(calls>=0);
        free(whole.s);free(out.s);free(tc.s);
    }
    tool_envelope_free(&e);schema_free(root);jv_free(tools);
}

// Qwen3-Coder-30B-A3B at its own temperature 0.7 closes a raw string
// parameter with ` </parameter>` and `\n\n </parameter>` as often as with
// the reference's `\n</parameter>` (traced on the Linux CUDA host, 2026-09-15).
// The raw string's sentinel was `\n</parameter>`, so those closes did not
// close: the value ran on through the closing tags and a whole second call
// until a bare `\n</parameter>` happened, and the turn mapped to nothing.
// The sentinel is the closing tag itself; the parser strips the reference's
// one framing newline where it is present and keeps the model's other
// whitespace as the value's own.
static void test_coder_raw_string_closes_on_the_tag(void) {
    jv *tools=parse("[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}}}]");
    char err[192];
    snode *root=schema_compile_qwen_xml_turn(tools,true,NULL,NULL,false,err,sizeof err);
    assert(root);
    tool_envelope e;bool skip=false;
    assert(tool_envelope_build(tools,NULL,NULL,&e,err,sizeof err)==1);
    tool_decl_native(TMPL_QWEN3_CODER,true,true,tools,&e,&skip);
    struct { const char *doc; const char *args; } cases[] = {
        { "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call><|im_end|>",
          "{\"command\":\"ls\"}" },
        { "<tool_call>\n<function=bash>\n<parameter=command>\nls </parameter>\n</function>\n</tool_call><|im_end|>",
          "{\"command\":\"ls \"}" },
        { "<tool_call>\n<function=bash>\n<parameter=command>\n\nls\n\n </parameter>\n</function>\n</tool_call><|im_end|>",
          "{\"command\":\"\\nls\\n\\n \"}" },
    };
    // (the traced document's indented `</function>` is unreachable now: with
    // the value closed, the grammar's own literals steer the closers)
    for (size_t i = 0; i < 3; i++) {
        assert(accepts(root,cases[i].doc));
        sbuf out={0},tc={0};
        assert(tool_envelope_map(&e,cases[i].doc,strlen(cases[i].doc),&out,&tc)==1);
        sbuf wrapped={0};sb_lit(&wrapped,"[");sb_put(&wrapped,tc.s,tc.n);sb_lit(&wrapped,"]");
        jv *calls=parse(wrapped.s);
        assert(!strcmp(jv_str(jv_get(jv_get(calls->items[0],"function"),"arguments"),""),cases[i].args));
        jv_free(calls);free(wrapped.s);free(out.s);free(tc.s);
    }
    // and the grammar still ends the turn after its one admitted call: a
    // second opener where <|im_end|> is due is refused
    assert(!accepts(root,"<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\n<tool_call>"));
    tool_envelope_free(&e);schema_free(root);jv_free(tools);
}

// R6.68.34: one reader per native protocol. The buffered mapper is the
// stream demultiplexer run over the finished turn, so the two cannot answer
// one turn differently. `want` is the buffered result: the number of calls,
// or -1 for a turn that is not the protocol.
static void one_reader(const tool_envelope *e, const char *doc, int want) {
    demux_log l;
    memset(&l, 0, sizeof(l));
    tool_stream_sink sink = { &l, log_reasoning, log_content,
                              log_begin, log_args, log_end, NULL };
    tool_stream s;
    tool_stream_init(&s, e, &sink);
    int rs = tool_stream_feed(&s, doc, (int)strlen(doc));
    if (!rs) rs = tool_stream_finish(&s);
    tool_stream_free(&s);
    sbuf reasoning = {0}, content = {0}, tc = {0};
    int rb = tool_envelope_map_channels(e, doc, strlen(doc), &reasoning, &content, &tc);
    assert(rb == want);
    if (want < 0) {
        // refused: the stream reports the fault or leaves a call open, and
        // the buffered turn hands nothing to the client
        assert(rs != 0 || l.begins != l.ends);
        assert(!reasoning.n && !content.n && !tc.n);
    } else {
        assert(rs == 0 && l.begins == want && l.ends == want);
        assert(content.n == l.content.n &&
               (!content.n || !memcmp(content.s, l.content.s, content.n)));
        assert(reasoning.n == l.reasoning.n &&
               (!reasoning.n || !memcmp(reasoning.s, l.reasoning.s, reasoning.n)));
    }
    free(reasoning.s); free(content.s); free(tc.s);
    log_free(&l);
}

// The turns a differential run over mutated turns found the two readers
// answering differently (2026-11-12), one per kind, now with one answer.
static void test_buffered_turn_is_read_by_the_stream_reader(void) {
    jv *tools = parse(TOOLS);
    jv *required = parse("\"required\"");
    char err[192];
    bool skip = false;

    // Qwen: text after the closed call is the model's text (the buffered
    // reader dropped it); a second call left open refuses the turn
    tool_envelope q = {0};
    q.proto = TP_QWEN;
    q.tools = tools;
    one_reader(&q, "Adding.<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}\n"
                   "</tool_call> Done.", 1);
    one_reader(&q, "<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}\n</tool_call>"
                   "<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1", -1);

    // Gemma 4: a call whose block never closed is not a call (the buffered
    // reader took it for one), and a tail that could still open a block is
    // framing in both
    tool_envelope g;
    assert(tool_envelope_build_ex(tools, required, NULL, true, &g, err, sizeof err) == 1);
    tool_decl_native(TMPL_GEMMA4, true, true, tools, &g, &skip);
    assert(g.proto == TP_GEMMA4 && !g.parse_only);
    one_reader(&g, "<|tool_call>call:add{a:1,b:2}<tool_call|>", 1);
    one_reader(&g, "<|tool_call>call:add{a:1,b:2}<tool_cal", -1);
    one_reader(&g, "<|tool_call>call:add{a:1,b:<tool_call|>", -1);
    one_reader(&g, "Hello<|too", 0);
    tool_envelope_free(&g);

    // Mistral: held whitespace and a tail that could still open the block
    // are framing in both readers; text after the call is kept by both
    tool_envelope m;
    skip = false;
    assert(tool_envelope_build_ex(tools, required, NULL, true, &m, err, sizeof err) == 1);
    tool_decl_native(TMPL_MISTRAL, true, true, tools, &m, &skip);
    assert(m.proto == TP_MISTRAL && !m.parse_only);
    one_reader(&m, "Just \n", 0);
    one_reader(&m, "Adding.[TOOL_", 0);
    one_reader(&m, "[TOOL_CALLS][{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}]", 1);
    tool_envelope_free(&m);

    // Muse: an answer whose <|eot|> never arrived is still the answer in
    // both (the stream dropped it); a turn with neither a call nor an answer
    // is a fault in both (the stream reported an empty, clean turn)
    tool_envelope a = {.proto = TP_ATEM};
    demux_log l;
    demux(&a, " to=user<|message|>Hello there", &l);
    assert(l.content.s && l.content.n == 11 && !memcmp(l.content.s, "Hello there", 11));
    log_free(&l);
    one_reader(&a, " to=user<|message|>Hello there", 0);
    one_reader(&a, " to=user<|message|>Hello there<|eot|>", 0);
    one_reader(&a, " to=ping<|message|><atem:function_calls>\n<atem:invoke name=\"ping\">\n"
                   "</atem:invoke>\n</atem:function_calls>", 1);
    one_reader(&a, " to=ping<|message|><atem:function_calls>\n<atem:invoke name=\"ping\">\n", -1);
    one_reader(&a, "neither a call nor an answer", -1);
    // a closed invoke that does not map, beside a valid call: a fault, as
    // in every other protocol (the valid call used to make the turn clean)
    one_reader(&a, " to=ping<|message|><atem:function_calls>\n<atem:invoke name=\"ping\">\n"
                   "</atem:invoke>\n<atem:invoke name=\"ping\">\n"
                   "<atem:parameter name=\"x\">1\n</atem:invoke>\n</atem:function_calls>", -1);

    // A cut turn (a budget or a deadline; the caller's turn_cut) reaches the
    // buffered reader as it reaches the stream's finish: where the protocol's
    // finish drops a call the cut left open (Gemma 4 here), the calls before
    // it are kept and the list is still well formed. On a turn the model
    // ended it refuses.
    {
        tool_envelope g2;
        skip = false;
        assert(tool_envelope_build_ex(tools, required, NULL, true, &g2, err, sizeof err) == 1);
        tool_decl_native(TMPL_GEMMA4, true, true, tools, &g2, &skip);
        const char *cut = "<|tool_call>call:add{a:1,b:2}<tool_cal";
        sbuf rs = {0}, cs = {0}, ts = {0};
        assert(tool_envelope_map_turn(&g2, cut, strlen(cut), false, &rs, &cs, &ts) == -1);
        assert(tool_envelope_map_turn(&g2, cut, strlen(cut), true, &rs, &cs, &ts) == 0);
        assert(!cs.n && !ts.n);
        // the call before the cut is kept, and the list is well formed
        const char *two = "<|tool_call>call:add{a:1,b:2}<tool_call|><|tool_call>call:add{a:3";
        assert(tool_envelope_map_turn(&g2, two, strlen(two), false, &rs, &cs, &ts) == -1);
        assert(!ts.n);
        assert(tool_envelope_map_turn(&g2, two, strlen(two), true, &rs, &cs, &ts) == 1);
        sbuf w = {0};
        sb_lit(&w, "["); sb_put(&w, ts.s, ts.n); sb_lit(&w, "]");
        jv *arr = json_parse(w.s, w.n);
        assert(arr && arr->type == J_ARR && arr->n == 1);
        jv_free(arr); free(w.s);
        free(rs.s); free(cs.s); free(ts.s);
        tool_envelope_free(&g2);
    }

    jv_free(required);
    jv_free(tools);
}

// The generic envelope's streamed tool name is the decoded JSON string, as
// the buffered mapper reports it: an escaped spelling of a declared name is
// that name, not its escape sequence.
static void test_generic_stream_decodes_the_tool_name(void) {
    jv *tools = parse(TOOLS);
    char err[192];
    tool_envelope e;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    demux_log l;
    demux(&e, "{\"tool\":\"ad\\u0064\",\"args\":{\"a\":1,\"b\":2}}", &l);
    assert(l.begins == 1 && !strcmp(l.name, "add"));
    log_free(&l);

    // A parallel document: the final branch forwards only its content
    // string, so its args object closes before the entry does. The entry's
    // own brace was read as the separator and the scan gave up: the call
    // after a final branch was never announced.
    tool_envelope par;
    assert(tool_envelope_build_ex(tools, NULL, NULL, true, &par, err, sizeof err) == 1);
    demux(&par, "{\"calls\":[{\"tool\":\"final\",\"args\":{\"content\":\"hi\"}},"
                "{\"tool\":\"add\",\"args\":{\"a\":1,\"b\":2}}]}", &l);
    assert(l.begins == 1 && l.ends == 1 && !strcmp(l.name, "add"));
    assert(l.content.n == 2 && !memcmp(l.content.s, "hi", 2));
    assert(!strcmp(l.args.s, "{\"a\":1,\"b\":2}"));
    log_free(&l);
    tool_envelope_free(&par);

    // A document that is not the envelope, on a turn the model ended: the
    // buffered mapper refuses it, and the stream reports the same fault
    // (it ended as a clean, empty turn). A cut turn is not a fault.
    static const char *const bad[] = {
        "plain words", "{\"tool\":7,\"args\":{}}", "{\"tool\":\"add\"",
        "{\"tool\":\"add\",\"args\":{\"a\":1", NULL };
    for (int i = 0; bad[i]; i++) {
        sbuf content = {0}, tc = {0};
        assert(tool_envelope_map(&e, bad[i], strlen(bad[i]), &content, &tc) == -1);
        free(content.s); free(tc.s);
        memset(&l, 0, sizeof(l));
        tool_stream_sink sink = { &l, log_reasoning, log_content,
                                  log_begin, log_args, log_end, NULL };
        tool_stream s;
        tool_stream_init(&s, &e, &sink);
        assert(tool_stream_feed(&s, bad[i], (int)strlen(bad[i])) == 0);
        assert(tool_stream_finish_ex(&s, false) == -1);
        tool_stream_free(&s);
        log_free(&l);
        if (i >= 2) {            // the two that are a document cut short
            demux_cut(&e, bad[i], &l);
            log_free(&l);
        }
    }
    tool_envelope_free(&e);
    jv_free(tools);
}

static void test_inkling2_native_protocol(void) {
    jv *tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"add\",\"parameters\":"
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},"
        "\"b\":{\"type\":\"integer\"}},\"required\":[\"a\",\"b\"]}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"parameters\":"
        "{\"type\":\"object\",\"properties\":{}}}}]");
    char err[256];
    tool_envelope e;
    bool skip = false;
    assert(tool_envelope_build(tools, NULL, NULL, &e, err, sizeof err) == 1);
    assert(tool_decl_native(TMPL_INKLING2, true, true, tools, &e, &skip));
    assert(e.proto == TP_INKLING2 && skip);

    tool_envelope e_par;
    assert(tool_envelope_build_ex(tools, NULL, NULL, true, &e_par, err, sizeof err) == 1);
    assert(tool_decl_native(TMPL_INKLING2, true, true, tools, &e_par, &skip));
    assert(e_par.proto == TP_INKLING2 && skip);

    snode *g_auto = schema_compile_inkling2_turn(tools, true, NULL, NULL, true, false,
                                                 err, sizeof err);
    snode *g_req = schema_compile_inkling2_turn(tools, false, NULL, NULL, true, false,
                                                err, sizeof err);
    snode *g_named = schema_compile_inkling2_turn(tools, false, "add", NULL, false, false,
                                                  err, sizeof err);
    snode *g_par = schema_compile_inkling2_turn(tools, true, NULL, NULL, true, true,
                                                err, sizeof err);
    assert(g_auto && g_req && g_named && g_par);

    const char *bare_call =
        "<|message_model|><|content_invoke_tool_json|>"
        "{\"name\":\"add\",\"args\":{\"a\":1,\"b\":2}}"
        "<|end_message|><|content_model_end_sampling|>";
    const char *named_call =
        "<|message_model|>add<|content_invoke_tool_json|>"
        "{\"name\":\"add\",\"args\":{\"a\":3,\"b\":4}}"
        "<|end_message|><|content_model_end_sampling|>";
    const char *empty_args_call =
        "<|message_model|>ping<|content_invoke_tool_json|>"
        "{\"name\":\"ping\",\"args\":{}}"
        "<|end_message|><|content_model_end_sampling|>";
    const char *think_then_call =
        "<|message_model|><|content_thinking|>planning step<|end_message|>"
        "<|message_model|>add<|content_invoke_tool_json|>"
        "{\"name\":\"add\",\"args\":{\"a\":5,\"b\":6}}"
        "<|end_message|><|content_model_end_sampling|>";
    const char *think_then_text =
        "<|message_model|><|content_thinking|>reasoning<|end_message|>"
        "<|message_model|><|content_text|>The sum is 11.<|end_message|>"
        "<|content_model_end_sampling|>";
    const char *parallel_calls =
        "<|message_model|><|content_invoke_tool_json|>"
        "{\"name\":\"add\",\"args\":{\"a\":1,\"b\":2}}<|end_message|>"
        "<|message_model|>ping<|content_invoke_tool_json|>"
        "{\"name\":\"ping\",\"args\":{}}<|end_message|>"
        "<|content_model_end_sampling|>";

    assert(accepts(g_auto, bare_call));
    assert(accepts(g_auto, named_call));
    assert(accepts(g_auto, empty_args_call));
    assert(accepts(g_auto, think_then_call));
    assert(accepts(g_auto, think_then_text));
    assert(accepts(g_req, bare_call));
    assert(accepts(g_req, think_then_call));
    assert(accepts(g_named, named_call));
    assert(accepts(g_par, parallel_calls));

    one_reader(&e, bare_call, 1);
    one_reader(&e, named_call, 1);
    one_reader(&e, empty_args_call, 1);
    one_reader(&e, think_then_call, 1);
    one_reader(&e, think_then_text, 0);
    one_reader(&e_par, parallel_calls, 2);

    // Raw tool_calls_parse_for round-trip and demux boundary equivalence.
    for (int step = 1; step <= (int)strlen(think_then_call); step++) {
        demux_log log;
        demux_step(&e, think_then_call, (size_t)step, &log);
        assert(log.begins == 1 && log.ends == 1);
        assert(!strcmp(log.name, "add"));
        assert(!strcmp(log.reasoning.s, "planning step"));
        assert(!strcmp(log.args.s, "{\"a\":5,\"b\":6}"));
        log_free(&log);
    }
    sbuf raw_out = {0}, raw_tc = {0};
    sb_put(&raw_out, parallel_calls, strlen(parallel_calls));
    assert(tool_calls_parse_for(TMPL_INKLING2, &raw_out, &raw_tc) == 2);
    free(raw_out.s);
    free(raw_tc.s);

    // Every byte boundary cut inside the call closes to a schema-valid turn.
    const char *cuts[] = { think_then_call, parallel_calls };
    for (size_t c = 0; c < 2; c++) {
        const char *doc = cuts[c];
        snode *gr = c == 0 ? g_req : g_par;
        const tool_envelope *env = c == 0 ? &e : &e_par;
        size_t len = strlen(doc);
        for (size_t p = 1; p < len; p++) {
            sval v;
            sval_init(&v, gr);
            assert(sval_feed(&v, doc, (int)p));
            if (v.done) continue;
            char tail[2048];
            int tn = sval_close(&v, tail, sizeof tail);
            assert(tn > 0);
            size_t tot = p + (size_t)tn;
            char *closed = malloc(tot + 1);
            assert(closed);
            memcpy(closed, doc, p);
            memcpy(closed + p, tail, (size_t)tn);
            closed[tot] = 0;
            if (!accepts(gr, closed)) {
                fprintf(stderr, "inkling2 cut %zu/%zu not accepted:\n%s\n", p, len, closed);
            }
            assert(accepts(gr, closed));
            sbuf r = {0}, out = {0}, tc = {0};
            int ncalls = tool_envelope_map_channels(env, closed, tot, &r, &out, &tc);
            assert(ncalls >= 1);
            free(r.s); free(out.s); free(tc.s);
            free(closed);
        }
    }

    // Negative controls: disallowed branch, wrong recipient, malformed JSON, unclosed call.
    assert(!accepts(g_req, think_then_text));
    assert(!accepts(g_auto, parallel_calls));
    assert(!accepts(g_named, empty_args_call));
    assert(!accepts(g_named, think_then_call)); // g_named has allow_reasoning=false
    assert(!accepts(g_named,
        "<|message_model|>ping<|content_invoke_tool_json|>"
        "{\"name\":\"add\",\"args\":{\"a\":1,\"b\":2}}<|end_message|><|content_model_end_sampling|>"));
    assert(!accepts(g_auto,
        "<|message_model|>add<|content_invoke_tool_json|>"
        "{\"name\":\"ping\",\"args\":{}}<|end_message|><|content_model_end_sampling|>"));
    one_reader(&e, "<|message_model|>add<|content_invoke_tool_json|>{\"name\":\"ping\",\"args\":{}}<|end_message|>", -1);
    one_reader(&e, "<|message_model|><|content_invoke_tool_json|>{\"name\":\"add\",\"args\":{", -1);
    one_reader(&e, "<|message_model|>bad name<|content_invoke_tool_json|>{\"name\":\"add\",\"args\":{\"a\":1,\"b\":2}}<|end_message|>", -1);

    // Constrainability refuses tool names containing syntax delimiters.
    jv *bad_tools = parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"bad<name\",\"parameters\":"
        "{\"type\":\"object\",\"properties\":{}}}}]");
    assert(!schema_inkling2_constrainable(bad_tools, err, sizeof err));
    jv_free(bad_tools);

    schema_free(g_auto);
    schema_free(g_req);
    schema_free(g_named);
    schema_free(g_par);
    tool_envelope_free(&e);
    tool_envelope_free(&e_par);
    jv_free(tools);
}

static void test_f2_raw_marker_restricted_to_inkling(void) {
    jv *tools = parse(TOOLS);
    char err[256];

    // Gemma 4 constrained thought (<channel|>) and native string (<|"|>):
    // neither terminator sentinel may open for a decoded-empty control token.
    snode *g4 = schema_compile_gemma4_turn(tools, true, NULL, NULL, true, false, false,
                                           err, sizeof err);
    assert(g4);
    {
        sval v;
        sval_init(&v, g4);
        const char *pre = "<|channel>thought\nhi";
        assert(sval_feed(&v, pre, (int)strlen(pre)));
        assert(!sval_raw_marker_opens(&v, "<channel|>", 10));
        assert(!sval_raw_marker_opens(&v, "<", 1));
    }
    {
        sval v;
        sval_init(&v, g4);
        const char *pre = "<|tool_call>call:get_weather{city:<|\"|>Os";
        assert(sval_feed(&v, pre, (int)strlen(pre)));
        assert(!sval_raw_marker_opens(&v, "<|\"|>", 5));
    }
    schema_free(g4);

    // Inkling constrained thinking (<|end_message|>): DOES open so the single
    // control token <|end_message|> can close SN_RAW.
    snode *ink = schema_compile_inkling2_turn(tools, true, NULL, NULL, true, false,
                                              err, sizeof err);
    assert(ink);
    {
        sval v;
        sval_init(&v, ink);
        const char *pre = "<|message_model|><|content_thinking|>hi";
        assert(sval_feed(&v, pre, (int)strlen(pre)));
        assert(sval_raw_marker_opens(&v, "<|end_message|>", 15));
    }
    schema_free(ink);
    jv_free(tools);
}

static void test_inkling2_t3_edge_cases(void) {
    static const char *T3_TOOLS =
        "[{\"type\":\"function\",\"function\":{\"name\":\"add\",\"description\":\"Add\",\"parameters\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},\"b\":{\"type\":\"integer\"}},\"required\":[\"a\",\"b\"]}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"echo\",\"description\":\"Echo\",\"parameters\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"}},\"required\":[\"text\"]}}}]";
    jv *tools = parse(T3_TOOLS);

    // T3a: unknown tool name in parse_only mode sets a fault, drops the unknown
    // call, and preserves valid calls around it.
    {
        tool_envelope po = { .proto = TP_INKLING2, .tools = tools, .parse_only = true, .max_calls = 8 };
        const char *doc_only_unknown =
            "<|message_model|>unknown_fn<|content_invoke_tool_json|>"
            "{\"name\":\"unknown_fn\",\"args\":{\"x\":1}}"
            "<|end_message|><|content_model_end_sampling|>";
        sbuf reason = {0}, content = {0}, tc = {0};
        int nc = -1;
        assert(tool_stream_map_channels_ex(&po, doc_only_unknown, strlen(doc_only_unknown),
                                           false, &reason, &content, &tc, &nc, NULL) == -1);
        assert(tc.n == 0);
        free(reason.s); free(content.s); free(tc.s);

        const char *doc_mixed =
            "<|message_model|>unknown_fn<|content_invoke_tool_json|>"
            "{\"name\":\"unknown_fn\",\"args\":{\"x\":1}}<|end_message|>"
            "<|message_model|>add<|content_invoke_tool_json|>"
            "{\"name\":\"add\",\"args\":{\"a\":2,\"b\":3}}<|end_message|>"
            "<|content_model_end_sampling|>";
        tool_stream s;
        demux_log dl = {0};
        tool_stream_sink sink = { &dl, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
        tool_stream_init(&s, &po, &sink);
        for (size_t i = 0; i < strlen(doc_mixed); i++)
            assert(tool_stream_feed(&s, doc_mixed + i, 1) == 0);
        assert(tool_stream_finish_ex(&s, false) == -1);
        assert(s.fault);
        assert(dl.begins == 1 && dl.ends == 1 && !strcmp(dl.name, "add"));
        assert(dl.args.s && strstr(dl.args.s, "\"a\":2,\"b\":3") != NULL);
        free(dl.reasoning.s); free(dl.content.s); free(dl.args.s); free(dl.names.s);
        tool_stream_free(&s);
    }

    // T3b: a JSON string argument spelling "<|end_message|>" does not prematurely
    // close the call frame (grammar/sval_close and buffered + 1-byte stream).
    {
        char err[256];
        snode *sch = schema_compile_inkling2_turn(tools, true, NULL, NULL, true, false, err, sizeof err);
        assert(sch);
        const char *call_doc =
            "<|message_model|>echo<|content_invoke_tool_json|>"
            "{\"name\":\"echo\",\"args\":{\"text\":\"left <|end_message|> right\"}}"
            "<|end_message|><|content_model_end_sampling|>";
        sval v;
        sval_init(&v, sch);
        assert(sval_feed(&v, call_doc, (int)strlen(call_doc)) && v.done);
        schema_free(sch);

        tool_envelope env = { .proto = TP_INKLING2, .tools = tools, .parallel = true, .max_calls = 8 };
        sbuf reason = {0}, content = {0}, tc = {0};
        int nc = 0;
        assert(tool_stream_map_channels_ex(&env, call_doc, strlen(call_doc), false, &reason, &content, &tc, &nc, NULL) == 0);
        assert(nc == 1);
        assert(tc.s && strstr(tc.s, "left <|end_message|> right") != NULL);
        free(reason.s); free(content.s); free(tc.s);

        tool_stream s;
        demux_log dl = {0};
        tool_stream_sink sink = { &dl, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
        tool_stream_init(&s, &env, &sink);
        for (size_t i = 0; i < strlen(call_doc); i++)
            assert(tool_stream_feed(&s, call_doc + i, 1) == 0);
        assert(tool_stream_finish_ex(&s, false) == 0);
        assert(dl.begins == 1 && dl.ends == 1 && !strcmp(dl.name, "echo"));
        assert(dl.args.s && strstr(dl.args.s, "left <|end_message|> right") != NULL);
        free(dl.reasoning.s); free(dl.content.s); free(dl.args.s); free(dl.names.s);
        tool_stream_free(&s);
    }

    // T3c (#5): plain chat text followed directly by spelled <|end_message|>
    // outside a channel stops before <|end_message|> and never leaks it.
    {
        tool_envelope plain = { .proto = TP_INKLING_PLAIN, .parse_only = true, .max_calls = 8 };
        const char *stray = "hello<|end_message|><|content_model_end_sampling|>";
        sbuf reason = {0}, content = {0}, tc = {0};
        int nc = -1;
        assert(tool_stream_map_channels_ex(&plain, stray, strlen(stray), false,
                                           &reason, &content, &tc, &nc, NULL) == 0);
        assert(nc == 0 && content.n == 5 && !memcmp(content.s, "hello", 5));
        free(reason.s); free(content.s); free(tc.s);

        tool_stream s;
        demux_log dl = {0};
        tool_stream_sink sink = { &dl, log_reasoning, log_content, log_begin, log_args, log_end, NULL };
        tool_stream_init(&s, &plain, &sink);
        for (size_t i = 0; i < strlen(stray); i++)
            assert(tool_stream_feed(&s, stray + i, 1) == 0);
        assert(tool_stream_finish_ex(&s, false) == 0);
        assert(dl.begins == 0 && dl.content.n == 5 && !memcmp(dl.content.s, "hello", 5));
        free(dl.reasoning.s); free(dl.content.s); free(dl.args.s); free(dl.names.s);
        tool_stream_free(&s);
    }

    // F3 C contract: non-Inkling parse_only mappers passing NULL reasoning
    // (as envelope_map_buffered does via keep_reason) extract 0 reasoning
    // even when Gemma 4 or Harmony thought channels precede the call.
    {
        tool_envelope g4_po = { .proto = TP_GEMMA4, .tools = tools, .parse_only = true, .max_calls = 8 };
        const char *g4_doc = "<|channel>thought\nplan<channel|><|tool_call>call:add{a:1,b:2}<tool_call|>";
        sbuf content = {0}, tc = {0}, reason = {0};
        int nc = 0;
        assert(tool_stream_map_channels_ex(&g4_po, g4_doc, strlen(g4_doc), false,
                                           NULL, &content, &tc, &nc, NULL) == 0 && nc == 1);
        assert(tool_stream_map_channels_ex(&g4_po, g4_doc, strlen(g4_doc), false,
                                           &reason, &content, &tc, &nc, NULL) == 0 && reason.n > 0);
        free(content.s); free(tc.s); free(reason.s);

        tool_envelope h_po = { .proto = TP_HARMONY, .tools = tools, .parse_only = true, .max_calls = 8 };
        const char *h_doc =
            "<|channel|>analysis<|message|>plan<|end|>"
            "<|start|>assistant<|channel|>commentary to=functions.add<|constrain|>json<|message|>{\"a\":1,\"b\":2}";
        content = (sbuf){0}; tc = (sbuf){0}; reason = (sbuf){0}; nc = 0;
        assert(tool_stream_map_channels_ex(&h_po, h_doc, strlen(h_doc), false,
                                           NULL, &content, &tc, &nc, NULL) == 0 && nc == 1);
        assert(tool_stream_map_channels_ex(&h_po, h_doc, strlen(h_doc), false,
                                           &reason, &content, &tc, &nc, NULL) == 0 && reason.n > 0);
        free(content.s); free(tc.s); free(reason.s);
    }

    jv_free(tools);
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    test_whitespace_after_a_native_number_is_protocol();
    test_coder_constrained_turn();
    test_coder_raw_string_closes_on_the_tag();
    test_qwen_prose_still_constrains_calls();
    test_coder_native_calls();
    test_minicpm5_native_calls();
    test_lfm2_native_calls();
    test_lfm2_8b_raw_calls();
    test_mimo_compact_xml_calls();
    test_spark_argkv_calls();
    test_k2h_ifm_calls();
    test_coder_parameters_in_any_order();
    test_gemma4_prose_then_call();
    test_xml_families_share_the_parse_only_contract();
    test_xml_parse_only_prose_and_three_calls_every_split();
    test_xml_parse_only_keeps_prose_around_calls();
    test_xml_parse_only_invalid_block_is_a_fault_not_content();
    test_xml_parse_only_open_block_at_finish();
    test_xml_parse_only_call_closed_by_the_next_opener();
    test_coder_grammar_has_no_insignificant_whitespace();
    test_qwen_json_closing_tag_inside_a_string();
    test_a_nul_in_the_turn_does_not_hide_a_call();
    test_buffered_mapper_rejects_invalid_arguments();
    test_atem_structured_tool_automaton();
    test_tool_parameters_resolving_to_false_admit_no_call();
    test_atem_wrapped_parameters_without_ref();
    test_atem_scalar_is_raw_until_parameter_close();
    test_atem_json_scalar_schemas_are_enforced();
    test_atem_unrepresentable_string_schema_uses_generic_envelope();
    test_atem_truncation_closes_started_call();
    test_atem_truncation_inside_a_tool_name_picks_its_own_args();
    test_atem_buffered_maps_reasoning_and_multiple_calls();
    test_atem_buffered_mapper_honors_nonterminated_length();
    test_atem_header_discriminates_matching_invoke();
    test_atem_stop_token_is_valid_at_the_raw_answer_tail();
    test_atem_declared_optional_parameters_are_constrained();
    test_atem_native_turn_preserves_optional_parameters();
    test_atem_parallel_turn_constrains_one_to_eight_calls();
    test_muse_generic_envelope_is_constrained_behind_user_recipient();
    test_atem_auto_user_branch_honors_response_schema();
    test_atem_truncated_string_enum_recovers_closest_member();
    test_atem_truncated_integer_respects_declared_bounds();
    test_atem_truncated_number_reads_back_inside_an_exclusive_bound();
    test_atem_recovery_reads_the_schema_the_forced_close_reads();
    test_atem_recovery_every_shape_the_grammar_accepts();
    test_atem_map_never_sees_a_refused_parameter();
    test_ornith_native_tool_protocol();
    test_qwen_native_tool_protocol();
    test_qwen_native_turn_constrains_and_maps_calls();
    test_native_parallel_turn_carries_one_to_eight_calls();
    test_nemotron_native_protocol();
    test_mistral_native_protocol();
    test_mistral_sys_protocol();
    test_native_first_call_admits_the_post_think_newlines();
    test_parallel_default_per_family();
    test_auto_envelope_constrains_names_and_arguments();
    test_truncated_call_stays_valid_and_executable();
    test_tool_choice_required_removes_the_final_branch();
    test_tool_choice_named_leaves_exactly_one_branch();
    test_tool_choice_none_declines_strict_mode();
    test_response_format_schema_becomes_the_final_branch();
    test_map_produces_openai_tool_call_items();
    test_stream_demux_never_leaks_the_envelope();
    test_qwen_think_then_call_is_legal();
    test_qwen_truncation_stays_executable();
    test_qwen_native_stream_boundaries();
    test_empty_turn_finishes_cleanly();
    test_stream_demux_is_boundary_independent();
    test_atem_stream_demux_is_boundary_independent();
    test_atem_an_answer_that_closed_ends_the_turn_in_any_chunking();
    test_a_value_may_spell_its_blocks_closing_tag();
    test_names_and_keys_the_call_syntax_cannot_carry();
    test_unconstrained_arguments_are_json_or_not_a_call();
    test_xml_readers_refuse_a_parameter_written_twice();
    test_muse_schema_payload_stream_hides_recipient_header();
    test_stream_demux_holds_back_an_undecided_prefix();
    test_malformed_tool_declarations_are_rejected();
    test_malformed_tool_choice_is_rejected();
    test_parameterless_tool();
    test_parallel_envelope_maps_several_calls();
    test_parallel_stream_demux_emits_each_call();
    test_parallel_stream_demux_is_boundary_independent();
    test_parallel_stream_demux_survives_truncation();
    test_default_envelope_is_unchanged();
    test_system_turn_teaches_the_envelope();
    test_harmony_native_turn_constrains_channels_recipients_and_args();
    test_harmony_truncation_pairs_the_name_it_emits();
    test_harmony_native_mapping_and_stream_boundaries();
    test_gemma4_auto_turn_allows_parallel_calls();
    test_gemma4_native_turn_constrains_names_and_arguments();
    test_gemma4_numbers_take_no_whitespace();
    test_gemma4_native_turn_preserves_optional_parameters();
    test_native_optional_member_property_ceiling();
    test_gemma4_thought_block_precedes_either_branch();
    test_gemma4_truncated_call_still_parses();
    test_gemma4_native_mapping_and_stream_boundaries();
    test_gemma4_structured_arguments_round_trip();
    test_gemma4_zero_max_items_allows_only_empty_array();
    test_gemma4_boolean_const_is_enforced();
    test_gemma4_string_const_is_enforced();
    test_gemma4_unrepresentable_string_schema_uses_generic_envelope();
    test_gemma4_untyped_parameter_is_refused_not_guessed();
    test_gemma4_nested_arrays_are_bounded_not_expanded();
    test_native_truncation_closes_to_a_legal_turn();
    test_buffered_turn_is_read_by_the_stream_reader();
    test_generic_stream_decodes_the_tool_name();
    test_inkling2_native_protocol();
    test_f2_raw_marker_restricted_to_inkling();
    test_inkling2_t3_edge_cases();
    puts("tool envelope tests ok");
    return 0;
}
