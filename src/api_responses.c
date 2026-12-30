// OpenAI Responses request -> chat. Lifted out of server.c (RNR-019); see api.h.
#include "api.h"
#include "respstore.h"
#include "compat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ------------------------------------------------ Responses request → chat
//
// The inbound half of the translation. A Responses request says the same
// things a chat request does in a different vocabulary, so it is rewritten
// into that vocabulary once, here, and everything downstream is the path
// /v1/chat/completions already takes. Nothing below generates or samples; if
// it did, there would be two engines to keep honest instead of one.

// Responses declares a tool flat — {"type":"function","name":...,"parameters":
// ...} — where chat nests it under "function". Rather than teach the envelope
// compiler a second shape (and risk the chat path with it), the flat form is
// re-serialised into the nested one and re-parsed. Returns an owned jv the
// caller frees, or NULL with err set.
static jv *responses_tools(jv *tools, bool keep_ns, char *err, int errcap, bool *oom) {
    if (!tools || tools->type == J_NULL) return NULL;
    if (tools->type != J_ARR) {
        snprintf(err, errcap, "tools must be an array");
        return NULL;
    }
    sbuf b = {0};
    sb_lit(&b, "[");
    int emitted = 0;
    // Muse 1.5 renders the namespace and addresses its members by full name.
    // Other templates receive the group's functions at the top level.
    for (int i = 0; i < tools->n; i++) {
        jv *outer = tools->items[i];
        if (!outer || outer->type != J_OBJ) {
            snprintf(err, errcap, "each tools[] entry must be an object");
            free(b.s);
            return NULL;
        }
        if (!jv_str_ok(jv_get(outer, "type"))) {
            snprintf(err, errcap, "tools[].type must be a string");
            free(b.s);
            return NULL;
        }
        const char *otype = jv_str(jv_get(outer, "type"), "function");
        jv *group = NULL;
        if (!strcmp(otype, "namespace")) {
            group = jv_get(outer, "tools");
            if (!group || group->type != J_ARR) {
                snprintf(err, errcap,
                         "tools[].type \"namespace\" must carry a tools array");
                free(b.s);
                return NULL;
            }
        }
        int members = 0;
        bool preserve = keep_ns && group;
        if (preserve) {
            if (emitted++) sb_lit(&b, ",");
            sb_lit(&b, "{\"type\":\"namespace\"");
            static const char *const keys[] = { "name", "description", "defer_loading" };
            for (size_t j = 0; j < sizeof keys / sizeof *keys; j++) {
                jv *v = jv_get(outer, keys[j]);
                if (!v) continue;
                sb_fmt(&b, ",\"%s\":", keys[j]);
                jv_dump(v, &b);
            }
            sb_lit(&b, ",\"tools\":[");
        }
        int inner_n = group ? group->n : 1;
        for (int k = 0; k < inner_n; k++) {
            jv *t = group ? group->items[k] : outer;
            if (!t || t->type != J_OBJ) {
                snprintf(err, errcap, "each tools[] entry must be an object");
                free(b.s);
                return NULL;
            }
            if (!jv_str_ok(jv_get(t, "type"))) {
                snprintf(err, errcap, "tools[].type must be a string");
                free(b.s);
                return NULL;
            }
            const char *type = jv_str(jv_get(t, "type"), "function");
            if (strcmp(type, "function") != 0) {
                // A hosted tool the client itself marked unavailable is not a
                // request for anything, so dropping it misleads nobody. One
                // that is actually asked for is a capability this runtime does
                // not have, and saying so beats leaving the caller waiting for
                // a call that can never come.
                jv *web = jv_get(t, "external_web_access");
                if (web && web->type == J_BOOL && !web->b) continue;
                snprintf(err, errcap,
                         "tools[].type \"%.40s\" is not supported; "
                         "only \"function\" tools can run locally", type);
                free(b.s);
                return NULL;
            }
            // already nested (a client reusing its chat tool definitions)
            jv *nested = jv_get(t, "function");
            if (preserve ? members++ : emitted++) sb_lit(&b, ",");
            sb_lit(&b, "{\"type\":\"function\",\"function\":");
            if (nested && nested->type == J_OBJ) {
                jv_dump(nested, &b);
            } else {
                sb_lit(&b, "{\"name\":");
                jv *nm = jv_get(t, "name");
                if (nm) jv_dump(nm, &b); else sb_lit(&b, "null");
                jv *desc = jv_get(t, "description");
                if (desc) { sb_lit(&b, ",\"description\":"); jv_dump(desc, &b); }
                jv *params = jv_get(t, "parameters");
                if (params) { sb_lit(&b, ",\"parameters\":"); jv_dump(params, &b); }
                jv *defer = keep_ns ? jv_get(t, "defer_loading") : NULL;
                if (defer) { sb_lit(&b, ",\"defer_loading\":"); jv_dump(defer, &b); }
                sb_lit(&b, "}");
            }
            sb_lit(&b, "}");
        }
        if (preserve) sb_lit(&b, "]}");
    }
    sb_lit(&b, "]");
    if (b.failed || !b.s) {
        snprintf(err, errcap, "out of memory translating tools");
        *oom = true;
        free(b.s);
        return NULL;
    }
    jv *out = json_parse(b.s, b.n);
    free(b.s);
    if (!out) { *oom = true; snprintf(err, errcap, "out of memory translating tools"); }
    return out;
}

// Muse-Glimmer-1.5: a replayed call or a named tool_choice that names a namespace member ({"name": "read",
// "namespace": "files"}) is the member's full name, "files.read", owned by the caller; NULL with no namespace (the
// name stands as given, dots and all), or with *bad for a namespace that cannot name one.
static char *m15_qualified_name(jv *item, bool *bad, bool *oom) {
    *bad = false;
    jv *nsv = jv_get(item, "namespace");
    if (!nsv || nsv->type == J_NULL) return NULL;
    const char *ns = jv_str(nsv, NULL), *nm = jv_str(jv_get(item, "name"), NULL);
    if (!ns || !*ns || strchr(ns, '.') || !nm || !*nm || strchr(nm, '.')) { *bad = true; return NULL; }
    size_t n = strlen(ns) + 1 + strlen(nm) + 1;
    char *q = malloc(n);
    if (q) snprintf(q, n, "%s.%s", ns, nm);
    else *oom = true;
    return q;
}

// tool_choice, likewise: the named form is flat here and nested in chat.
static jv *responses_tool_choice(jv *tc, const jv *ns_tools, char *err, int errcap, bool *oom) {
    if (!tc || tc->type != J_OBJ) return NULL; // strings pass through unchanged
    const char *type = jv_str(jv_get(tc, "type"), NULL);
    const char *name = jv_str(jv_get(tc, "name"), NULL);
    if (!type || strcmp(type, "function") || !name || !name[0]) {
        snprintf(err, errcap,
                 "tool_choice object must be {\"type\":\"function\",\"name\":...}");
        return NULL;
    }
    bool bad = false;
    char *full = ns_tools ? m15_qualified_name(tc, &bad, oom) : NULL;
    if (*oom) { snprintf(err, errcap, "out of memory translating tool_choice"); return NULL; }
    const char *ns = NULL, *member = NULL;
    size_t ns_n = 0;
    if (bad || (full && !muse15_ns_split(ns_tools, full, &ns, &ns_n, &member))) {
        free(full);
        snprintf(err, errcap, "tool_choice.namespace must identify a declared namespace member");
        return NULL;
    }
    if (full) name = full;
    sbuf b = {0};
    sb_lit(&b, "{\"type\":\"function\",\"function\":{\"name\":\"");
    sb_esc(&b, name, strlen(name));
    free(full);
    sb_lit(&b, "\"}}");
    jv *out = b.failed || !b.s ? NULL : json_parse(b.s, b.n);
    free(b.s);
    // The buffer this re-parses is one this function serialised from a single
    // escaped name, so it round-trips by construction: a NULL here is the
    // allocator, not the caller's tool_choice.
    if (!out) {
        snprintf(err, errcap, "out of memory translating tool_choice");
        *oom = true;
    }
    return out;
}

// `text.format` is the Responses spelling of `response_format`. Returns the
// schema to constrain to, or NULL; *bad is set when the field is malformed.
static jv *responses_schema(jv *req, bool *bad, char *err, int errcap) {
    *bad = false;
    jv *text = jv_get(req, "text");
    if (!text || text->type == J_NULL) return NULL;
    if (text->type != J_OBJ) {
        snprintf(err, errcap, "text must be an object");
        *bad = true;
        return NULL;
    }
    jv *fmt = jv_get(text, "format");
    if (!fmt || fmt->type == J_NULL) return NULL;
    if (fmt->type != J_OBJ) {
        snprintf(err, errcap, "text.format must be an object");
        *bad = true;
        return NULL;
    }
    const char *type = jv_str(jv_get(fmt, "type"), "");
    if (!strcmp(type, "text")) return NULL;
    if (!strcmp(type, "json_object")) return NULL; // handled as json mode
    if (strcmp(type, "json_schema") != 0) {
        snprintf(err, errcap,
                 "text.format.type must be text, json_object or json_schema");
        *bad = true;
        return NULL;
    }
    // Responses puts the schema directly on the format object rather than
    // under a json_schema wrapper
    jv *sch = jv_get(fmt, "schema");
    if (!sch || sch->type != J_OBJ) {
        snprintf(err, errcap, "text.format.schema must be an object");
        *bad = true;
        return NULL;
    }
    return sch;
}

// A reasoning summary belongs only to the next assistant item. Clear it
// at any other item so it cannot migrate across a user turn or tool result.
typedef struct {
    chat_positions pos;
    q4_turn *q4;
    int preserve, index, count;
    sbuf summary;
    bool pending, no_thought;
} responses_replay;

// Consecutive Responses function calls form one Qwen4 assistant turn.
// The encoder reorders the following results by this turn's call IDs.
static jv *q4_response_calls(jv *input, int *index, const char *sole, bool *unnamed) {
    int first = *index, end = first + 1;
    while (end < input->n && !strcmp(jv_str(jv_get(input->items[end], "type"), ""), "function_call")) end++;
    jv *calls = calloc(1, sizeof(*calls));
    if (!calls) return NULL;
    calls->type = J_ARR;
    calls->items = calloc((size_t)(end - first), sizeof(*calls->items));
    if (!calls->items) { jv_free(calls); return NULL; }
    for (int k = first; k < end; k++) {
        jv *item = input->items[k];
        const char *name = jv_str(jv_get(item, "name"), "");
        if (!*name) name = sole;
        if (!name) { *unnamed = true; jv_free(calls); return NULL; }
        jv *one = tool_call_synth(name, jv_str(jv_get(item, "arguments"), "{}"),
                                  jv_str(jv_get(item, "call_id"), NULL));
        if (!one) { jv_free(calls); return NULL; }
        calls->items[calls->n++] = one->items[0];
        one->items[0] = NULL;
        jv_free(one);
    }
    *index = end - 1;
    return calls;
}

static char *replay_assistant(responses_replay *r, int tmpl, char *body, jv *calls, bool *oom) {
    jv text = { .type = J_STR, .str = body };
    return chat_replay_assistant(tmpl, &text, calls, r->summary.s, r->index, r->count,
                                 &r->pos, r->preserve, &r->no_thought, oom);
}

// Flatten one `input` item to prompt text, appending it as a chat turn.
// Returns the role to file it under, or NULL when the item carries nothing.
//
// `call_name` is the function a `function_call` item was made under, already
// resolved by the caller -- which is also where a call that cannot be named is
// refused. It is resolved out there rather than in here because Harmony needs
// the same name on the turn itself, and because a name this function cannot
// find is a reason to answer 400, not to return NULL and be skipped.
// *oom separates the two NULLs. An item that carries nothing renderable is
// skipped by the caller, which is right; an item whose text could not be
// ASSEMBLED used to take the same exit, so an allocation failure dropped a turn
// out of the conversation and the request still answered 200.
static char *responses_item_text(jv *item, int tmpl, bool vision_ok,
                                 const char **role,
                                 const char *call_name, responses_replay *rp, bool *oom) {
    const char *type = jv_str(jv_get(item, "type"), NULL);
    sbuf b = {0};
    // a tool result the caller is feeding back: this is the tool loop
    if (type && !strcmp(type, "function_call_output")) {
        jv *out = jv_get(item, "output");
        if (out && out->type == J_STR) sb_put(&b, out->str, strlen(out->str));
        else if (out) jv_dump(out, &b);
        if (b.failed) { free(b.s); *oom = true; return NULL; }
        // the qwen35-family references trim a result's content (`|trim`)
        if (template_content_trims(tmpl) && b.s) b.n = py_strip_inplace(b.s, b.n);
        // ornith frames a result as a <tool_response> block in a USER turn;
        // its own render loop keys on that content prefix. Every other family
        // carries the result plain under role "tool" (chatml wraps it in the
        // template, gemma4/muse name it on the turn header) -- the SAME
        // framing the chat surface produces via tool_result_wrap.
        if (tmpl_ornith_like(tmpl) || tmpl == TMPL_MISTRAL ||
            tmpl == TMPL_MISTRAL_NEMO || tmpl == TMPL_MISTRAL_SYS ||
            tmpl == TMPL_MISTRAL_V15 || tmpl == TMPL_KIMI) {
            // (Mistral's block names the call it answers)
            sbuf w = {0};
            *role = tool_result_wrap_id(tmpl, b.s ? b.s : "",
                                        jv_str(jv_get(item, "call_id"), NULL), &w);
            free(b.s);
            if (!w.s) { *oom = true; return NULL; } // ornith wrap is non-empty
            return w.s;
        }
        *role = "tool";
        if (b.s) return b.s;
        char *empty = strdup("");
        if (!empty) *oom = true;
        return empty;
    }
    // the assistant's own earlier call, replayed: serialized in the family's
    // native protocol -- the SAME assistant_calls_render path the chat surface
    // takes -- so a gemma4/ornith/muse history reads like what the model was
    // trained to emit rather than runner's generic call syntax.
    if (type && !strcmp(type, "function_call")) {
        *role = "assistant";
        const char *args = jv_str(jv_get(item, "arguments"), "{}");
        // Harmony's call turn is authored elsewhere (the caller replaces this
        // text with the raw arguments and sets the recipient name), so leave a
        // valid placeholder rather than route it through the generic serializer.
        if (tmpl == TMPL_HARMONY) {
            sb_fmt(&b, "<|tool_call>call:%s%s<tool_call|>", call_name, args);
            if (b.failed) { free(b.s); *oom = true; return NULL; }
            return b.s;
        }
        if (tmpl == TMPL_MUSE15) {
            // The input check already required a JSON object in this string.
            jv *obj = json_parse(args, strlen(args));
            bool ok = muse15_render_call(&b, call_name, obj);
            jv_free(obj);
            if (!ok) { free(b.s); *oom = true; return NULL; }
            return b.s;
        }
        jv *calls = tool_call_synth(call_name, args,
                                    jv_str(jv_get(item, "call_id"), NULL));
        if (!calls) { *oom = true; return NULL; }
        if (rp) {
            char *text = replay_assistant(rp, tmpl, "", calls, oom);
            jv_free(calls);
            return text;
        }
        assistant_calls_render(tmpl, "", calls, &b, NULL);
        jv_free(calls);
        if (!b.s || b.failed) { free(b.s); *oom = true; return NULL; }
        return b.s;
    }
    *role = jv_str(jv_get(item, "role"), "user");
    // "developer" is the Responses spelling of a system turn; chat templates
    // know the latter, except the families that write a developer turn of
    // their own (tmpl_renders_developer)
    if (!strcmp(*role, "developer") && !tmpl_renders_developer(tmpl)) *role = "system";
    jv *content = jv_get(item, "content");
    bool assistant_empty = !strcmp(*role, "assistant") &&
        (!content || content->type == J_NULL ||
         (content->type == J_ARR && content->n == 0));
    if (content && content->type == J_STR) {
        sb_put(&b, content->str, strlen(content->str));
    } else if (content && content->type == J_ARR) {
        if (assistant_empty) sb_put(&b, "", 0);
        for (int i = 0; i < content->n; i++) {
            jv *part = content->items[i];
            const char *pt = jv_str(jv_get(part, "type"), "");
            if (vision_ok && !strcmp(*role, "user") &&
                (!strcmp(pt, "input_image") || !strcmp(pt, "image_url") || !strcmp(pt, "image"))) {
                sb_put(&b, "", 0);
                continue;
            }
            // input_text / output_text are the Responses spellings; "text" is
            // accepted too because clients reusing chat parts send it
            if (strcmp(pt, "input_text") && strcmp(pt, "output_text") &&
                strcmp(pt, "text"))
                continue; // images and files have no local renderer
            const char *txt = jv_str(jv_get(part, "text"), NULL);
            if (!txt) continue;
            // joined as the chat surface joins a message's parts for this template (template_joins_parts_bare)
            if (b.n && !template_joins_parts_bare(tmpl)) sb_lit(&b, "\n");
            sb_put(&b, txt, strlen(txt));
        }
    } else if (assistant_empty) {
        sb_put(&b, "", 0);
    }
    if (b.failed) { free(b.s); *oom = true; return NULL; }
    // the qwen35-family references trim every message's content (`|trim`)
    if (rp && !strcmp(*role, "assistant")) {
        char *text = replay_assistant(rp, tmpl, b.s ? b.s : "", NULL, oom);
        free(b.s);
        return text;
    }
    if (template_content_trims(tmpl) && b.s) b.n = py_strip_inplace(b.s, b.n);
    return b.s;
}

static const char *responses_call_name(jv *items, int before, const char *id, char **qualified) {
    if (!items || items->type != J_ARR || !id) return NULL;
    for (int i = 0; i < before; i++) {
        jv *item = items->items[i];
        if (strcmp(jv_str(jv_get(item, "type"), ""), "function_call")) continue;
        const char *call_id = jv_str(jv_get(item, "call_id"), NULL);
        if (call_id && !strcmp(call_id, id))
            return qualified && qualified[i] ? qualified[i] : jv_str(jv_get(item, "name"), NULL);
    }
    return NULL;
}

// Stateful Responses features this runtime has no store behind. Refusing them
// is the project invariant: a client that asked the server to remember a turn
// and got a 200 would believe it did.
static bool responses_reject_stateful(sock_t fd, jv *req) {
    // store and previous_response_id are served by the in-memory store
    // (respstore.h, R10.6); their shape is checked here, their meaning in
    // responses_expand_previous and completion.c
    jv *v = jv_get(req, "previous_response_id");
    if (v && v->type != J_NULL && v->type != J_STR) {
        send_error_detail(fd, 400, "previous_response_id must be a string",
                          "previous_response_id", "invalid_type");
        return true;
    }
    v = jv_get(req, "store");
    if (v && v->type != J_NULL && v->type != J_BOOL) {
        send_error_detail(fd, 400, "store must be a boolean", "store",
                          "invalid_type");
        return true;
    }
    v = jv_get(req, "background");
    if (v && v->type != J_NULL) {
        if (v->type != J_BOOL) {
            send_error(fd, 400, "background must be a boolean");
            return true;
        }
        if (v->b) {
            send_error(fd, 400,
                       "background:true is not supported: there is no response "
                       "store to poll. Use a streaming or buffered request.");
            return true;
        }
    }
    v = jv_get(req, "conversation");
    if (v && v->type != J_NULL) {
        send_error(fd, 400,
                   "conversation is not supported: this runtime is stateless "
                   "and stores no conversation.");
        return true;
    }
    // "truncation":"auto" asks the server to silently drop history to fit; a
    // caller told 200 would never learn its context had been edited
    v = jv_get(req, "truncation");
    if (v && v->type != J_NULL && v->type != J_STR) {
        send_error(fd, 400, "truncation must be a string");
        return true;
    }
    const char *tr = jv_str(v, NULL);
    if (tr && strcmp(tr, "disabled") != 0) {
        send_error(fd, 400,
                   "truncation:\"auto\" is not supported; a prompt that exceeds "
                   "the context window is rejected rather than silently cut");
        return true;
    }
    // `include` asks for extra output payloads. One member is a request this
    // runtime answers truthfully by including nothing: encrypted reasoning
    // exists so a STATELESS client can hand a hosted model its own hidden
    // reasoning back next turn, and Codex sends `store:false` with
    // `include:["reasoning.encrypted_content"]` on every request (0.154.0);
    // there is no hidden state here to encrypt, so a reasoning item without
    // `encrypted_content` is the complete answer and the client resumes from
    // the visible history it already replays. Every other member (logprobs,
    // image URLs, file search results) names a payload this runtime cannot
    // produce, and a 200 without it would be the accepted-then-ignored shape
    // this surface refuses.
    v = jv_get(req, "include");
    if (v && v->type != J_NULL && v->type != J_ARR) {
        send_error(fd, 400, "include must be an array");
        return true;
    }
    for (int i = 0; v && v->type == J_ARR && i < v->n; i++) {
        const char *m = jv_str(v->items[i], NULL);
        if (m && !strcmp(m, "reasoning.encrypted_content")) continue;
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "include[] member %s%.60s%s is not supported; no additional "
                 "output payloads are available from this runtime",
                 m ? "\"" : "", m ? m : "of that type", m ? "\"" : "");
        send_error(fd, 400, msg);
        return true;
    }
    return false;
}

// Runner is text-only. Validate structured content before translating it so an
// image/file is never removed while adjacent text is answered successfully.
static bool responses_validate_content_parts(jv *input, bool vision_ok,
                                             char *err, size_t err_cap) {
    if (!input || input->type != J_ARR) return true;
    for (int i = 0; i < input->n; i++) {
        jv *item = input->items[i];
        if (!item || item->type != J_OBJ) {
            snprintf(err, err_cap, "input[%d] must be an object", i);
            return false;
        }
        jv *type_v = jv_get(item, "type");
        if (type_v && type_v->type != J_NULL && type_v->type != J_STR) {
            snprintf(err, err_cap, "input[%d].type must be a string", i);
            return false;
        }
        const char *item_type = jv_str(type_v, "message");
        if (!strcmp(item_type, "reasoning")) {
            // A replayed reasoning item: what a stateless client hands back
            // from the previous turn's output (Codex replays every item it
            // received). Its summary must be the shape this runtime emits.
            jv *summary = jv_get(item, "summary");
            if (summary && summary->type != J_NULL && summary->type != J_ARR) {
                snprintf(err, err_cap, "input[%d].summary must be an array", i);
                return false;
            }
            for (int k = 0; summary && summary->type == J_ARR && k < summary->n; k++) {
                jv *part = summary->items[k];
                if (!part || part->type != J_OBJ ||
                    !jv_str(jv_get(part, "text"), NULL)) {
                    snprintf(err, err_cap, "input[%d].summary[%d] must carry a "
                                           "text string", i, k);
                    return false;
                }
            }
            continue;
        }
        if (strcmp(item_type, "message") &&
            strcmp(item_type, "function_call") &&
            strcmp(item_type, "function_call_output")) {
            char te[ERR_ECHO_CAP];
            snprintf(err, err_cap,
                     "input[%d].type %s is unsupported; Runner accepts message, "
                     "function_call, function_call_output and reasoning items",
                     i, err_echo(te, item_type));
            return false;
        }
        jv *content = jv_get(item, "content");
        if (!strcmp(item_type, "message")) {
            jv *role_v = jv_get(item, "role");
            const char *role = jv_str(role_v, NULL);
            if (!role || (strcmp(role, "user") && strcmp(role, "assistant") &&
                          strcmp(role, "system") && strcmp(role, "developer"))) {
                snprintf(err, err_cap,
                         "input[%d].role must be user, assistant, system or "
                         "developer", i);
                return false;
            }
            bool assistant_empty = !strcmp(role, "assistant") &&
                (!content || content->type == J_NULL ||
                 (content->type == J_ARR && content->n == 0));
            if (!assistant_empty) {
                if (!content || (content->type != J_STR && content->type != J_ARR)) {
                    snprintf(err, err_cap,
                             "input[%d].content must be a string or an array", i);
                    return false;
                }
                if (content->type == J_ARR && content->n == 0) {
                    snprintf(err, err_cap,
                             "input[%d].content must not be an empty array", i);
                    return false;
                }
            }
        } else if (!strcmp(item_type, "function_call")) {
            jv *call_id = jv_get(item, "call_id");
            if (!call_id || call_id->type != J_STR || !call_id->str[0]) {
                snprintf(err, err_cap,
                         "input[%d].call_id must be a non-empty string", i);
                return false;
            }
            // Absent is legitimate -- an unnamed call is deduced from a sole
            // declared tool, which is the attribution rule this surface is
            // tested on. A wrong TYPE is not: jv_str hands back NULL for it,
            // so `"name": 7` took the deduction path and the caller's typo
            // came back as a successful call to whatever the one tool was.
            if (!jv_str_ok(jv_get(item, "name"))) {
                snprintf(err, err_cap, "input[%d].name must be a string", i);
                return false;
            }
            jv *args = jv_get(item, "arguments");
            jv *parsed = args && args->type == J_STR
                ? json_parse(args->str, strlen(args->str)) : NULL;
            bool valid = parsed && parsed->type == J_OBJ;
            jv_free(parsed);
            if (!valid) {
                snprintf(err, err_cap,
                         "input[%d].arguments must be a string containing a "
                         "JSON object", i);
                return false;
            }
        } else {
            // function_call_output: the other half of the tool loop, and it
            // was the least validated item on the surface.
            jv *out_v = jv_get(item, "output");
            if (!out_v) {
                // An empty string is a real tool result; a missing member is
                // not. responses_item_text used to collapse both to the same
                // empty tool turn, so malformed agent history looked
                // successfully accepted while giving the model an event that
                // never happened.
                snprintf(err, err_cap,
                         "input[%d].output is required for function_call_output",
                         i);
                return false;
            }
            // The Responses item schema types `output` as a string, and
            // responses_item_text jv_dump'ed anything else straight into the
            // prompt: a number, a bool, a bare array all became prompt text
            // the caller never chose the spelling of and cannot see. Say what
            // to send instead of guessing on their behalf.
            if (out_v->type != J_STR) {
                snprintf(err, err_cap,
                         "input[%d].output must be a string (serialize a "
                         "structured tool result before sending it)", i);
                return false;
            }
            // A result is only attributable through its call_id. The
            // function_call branch above has always required a non-empty
            // string here; the result side accepted an absent or wrongly
            // typed one and then reported for whatever the fallback found.
            jv *out_id = jv_get(item, "call_id");
            if (!out_id || out_id->type != J_STR || !out_id->str[0]) {
                snprintf(err, err_cap,
                         "input[%d].call_id must be a non-empty string", i);
                return false;
            }
        }
        if (!content || content->type != J_ARR) continue;
        for (int k = 0; k < content->n; k++) {
            jv *part = content->items[k];
            const char *type = part && part->type == J_OBJ
                ? jv_str(jv_get(part, "type"), NULL) : NULL;
            if (!type) {
                snprintf(err, err_cap,
                         "input[%d].content[%d] must be a typed object", i, k);
                return false;
            }
            if (vision_ok && !strcmp(item_type, "message") &&
                !strcmp(jv_str(jv_get(item, "role"), ""), "user") &&
                (!strcmp(type, "input_image") || !strcmp(type, "image_url") || !strcmp(type, "image"))) {
                continue;
            }
            if (strcmp(type, "input_text") && strcmp(type, "output_text") &&
                strcmp(type, "text")) {
                char te[ERR_ECHO_CAP];
                snprintf(err, err_cap,
                         "input[%d].content[%d] type %s is unsupported; "
                         "Runner accepts text input only", i, k, err_echo(te, type));
                return false;
            }
            jv *text = jv_get(part, "text");
            if (!text || text->type != J_STR) {
                snprintf(err, err_cap,
                         "input[%d].content[%d].text must be a string", i, k);
                return false;
            }
        }
    }
    return true;
}

// previous_response_id: the stored response's effective input, then its
// output items (which the Responses input grammar accepts as they are), then
// this request's input, become the request's `input`. Everything downstream
// then serves an ordinary stateless request: one code path, which is what
// makes a continued response the same request as the explicit history.
// Returns false when it answered the request itself.
static bool responses_expand_previous(sock_t fd, jv *req) {
    const char *prev = jv_str(jv_get(req, "previous_response_id"), NULL);
    if (!prev) return true;
    size_t in_n = 0, body_n = 0;
    char *in = respstore_input(prev, &in_n);
    char *body = in ? respstore_body(prev, &body_n) : NULL;
    if (!in || !body) {
        free(in); free(body);
        send_error_detail(fd, 404, "previous_response_id names no stored "
                          "response (never stored, deleted, or expired: the "
                          "store is in memory and bounded)",
                          "previous_response_id", "previous_response_not_found");
        return false;
    }
    jv *hist = json_parse(in, in_n);
    jv *b = json_parse(body, body_n);
    free(in); free(body);
    jv *out = jv_get(b, "output");
    jv *cur = jv_get(req, "input");
    // A stored conversation that does not read back is an error, never a
    // shorter history served as if it were the whole one.
    if (!hist || hist->type != J_ARR || !b || (out && out->type != J_ARR)) {
        jv_free(hist);
        jv_free(b);
        send_error(fd, 500, "the stored response named by previous_response_id "
                            "could not be read back");
        return false;
    }
    // the same refusal a request without previous_response_id gets, made
    // here because the merged array replaces `input` below
    if (cur && cur->type != J_NULL && cur->type != J_STR && cur->type != J_ARR) {
        jv_free(hist);
        jv_free(b);
        send_error(fd, 400, "input must be a string or an array of items");
        return false;
    }
    sbuf m = {0};
    sb_lit(&m, "[");
    int k = 0;
    for (int i = 0; hist && hist->type == J_ARR && i < hist->n; i++) {
        if (k++) sb_lit(&m, ",");
        jv_dump(hist->items[i], &m);
    }
    for (int i = 0; out && out->type == J_ARR && i < out->n; i++) {
        if (k++) sb_lit(&m, ",");
        jv_dump(out->items[i], &m);
    }
    if (cur && cur->type == J_STR) {
        if (k++) sb_lit(&m, ",");
        sb_lit(&m, "{\"role\":\"user\",\"content\":\"");
        sb_esc(&m, cur->str, strlen(cur->str));
        sb_lit(&m, "\"}");
    } else if (cur && cur->type == J_ARR) {
        for (int i = 0; i < cur->n; i++) {
            if (k++) sb_lit(&m, ",");
            jv_dump(cur->items[i], &m);
        }
    }
    sb_lit(&m, "]");
    jv_free(hist);
    jv_free(b);
    jv *merged = m.failed ? NULL : json_parse(m.s, m.n);
    free(m.s);
    if (!merged || !jv_set(req, "input", merged)) {
        jv_free(merged);
        send_error(fd, 500, "out of memory expanding previous_response_id");
        return false;
    }
    return true;
}

void handle_responses(slot_t *s, sock_t fd, jv *req) {
    if (s->tmpl == TMPL_INKLING2) {
        send_error(fd, 400, "Inkling structured history is supported on /v1/chat/completions only");
        return;
    }
    // OLMo 3 (R4.50.2): its template reads its own function fields, never this tool protocol, and would render a
    // call or its result as nothing; refused by name, not dropped
    if (s->tmpl == TMPL_OLMO3 || tmpl_no_tool_protocol(s->tmpl)) {   // OLMo 2 Instruct, Tulu 3: no tool protocol
        jv *tools = jv_get(req, "tools"), *input = jv_get(req, "input");
        bool tooled = tools && tools->type == J_ARR && tools->n > 0;
        for (int i = 0; !tooled && input && input->type == J_ARR && i < input->n; i++) {
            const char *type = jv_str(jv_get(input->items[i], "type"), "");
            tooled = !strcmp(type, "function_call") || !strcmp(type, "function_call_output");
        }
        if (tooled && tmpl_no_tool_protocol(s->tmpl)) {
            char e[192];
            snprintf(e, sizeof e, "the %s chat template has no tool protocol on /v1/responses (tools, function_call "
                     "items); it renders tool turns as nothing", template_name(s->tmpl));
            send_error(fd, 400, e);
            return;
        }
        if (tooled) {
            send_error(fd, 400, "the olmo3 chat template has no tool protocol on /v1/responses (tools, function_call "
                       "items); it reads messages[].functions and messages[].function_calls as strings and an "
                       "environment role, on /v1/chat/completions");
            return;
        }
    }
    if (responses_reject_stateful(fd, req)) return;
    if (!responses_expand_previous(fd, req)) return;
    if (!req_thinking_mode_valid(req)) {
        send_error(fd, 400,
                   "enable_thinking must be a boolean or null, either at the "
                   "top level or inside chat_template_kwargs");
        return;
    }
    if (template_kwarg_refused(s, fd, req, KWARG_RESPONSES)) return;

    jv *input = jv_get(req, "input");
    if (!input || input->type == J_NULL) {
        send_error(fd, 400, "missing input");
        return;
    }
    if (input->type != J_STR && input->type != J_ARR) {
        send_error(fd, 400, "input must be a string or an array of items");
        return;
    }
    jv *instructions_v = jv_get(req, "instructions");
    if (instructions_v && instructions_v->type != J_NULL &&
        instructions_v->type != J_STR) {
        send_error(fd, 400, "instructions must be a string");
        return;
    }
    // the longest refusal here: input[%d].type's 109 bytes of text, an int's 11 and an echoed type (ERR_ECHO_CAP)
    const bool vision_ok = s->m && s->m->vision != NULL;
    char ierr[256];
    if (!responses_validate_content_parts(input, vision_ok, ierr, sizeof(ierr))) {
        send_error(fd, 400, ierr);
        return;
    }
    int n_roles = input->type == J_ARR ? input->n : 1;
    const char **roles = malloc(sizeof(*roles) * (size_t)n_roles);
    if (!roles) {
        send_error(fd, 500, "out of memory validating responses history");
        return;
    }
    if (input->type == J_STR) {
        roles[0] = "user";
    } else {
        for (int i = 0; i < input->n; i++) {
            jv *item = input->items[i];
            const char *type = jv_str(jv_get(item, "type"), "message");
            if (!strcmp(type, "function_call")) roles[i] = "assistant";
            else if (!strcmp(type, "function_call_output")) roles[i] = "tool";
            // a replayed reasoning item belongs to the assistant turn that
            // follows it; it is not a turn of its own for the alternation
            // rule (it renders nothing, or Harmony's analysis channel)
            else if (!strcmp(type, "reasoning")) roles[i] = "reasoning";
            else {
                const char *role = jv_str(jv_get(item, "role"), "user");
                roles[i] = !strcmp(role, "developer") && !tmpl_renders_developer(s->tmpl)
                               ? "system" : role;
            }
        }
    }
    bool roles_ok = template_roles_valid(s->tmpl, roles, n_roles, false, ierr,
                                         sizeof(ierr));
    free(roles);
    if (!roles_ok) {
        send_error(fd, 400, ierr);
        return;
    }
    // reasoning is accepted and echoed back rather than rejected: `effort` and
    // `summary` are hints about how much thinking to do, not guarantees about
    // the response document, and a local model's thinking channel is already
    // reported as a reasoning item. A malformed one is still an error.
    jv *reasoning = jv_get(req, "reasoning");
    if (reasoning && reasoning->type != J_NULL && reasoning->type != J_OBJ) {
        send_error(fd, 400, "reasoning must be an object");
        return;
    }
    if (reasoning && reasoning->type == J_OBJ) {
        static const char *fields[] = { "effort", "summary" };
        for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); i++) {
            jv *v = jv_get(reasoning, fields[i]);
            if (v && v->type != J_NULL && v->type != J_STR) {
                char err[96];
                snprintf(err, sizeof(err), "reasoning.%s must be a string",
                         fields[i]);
                send_error(fd, 400, err);
                return;
            }
        }
    }

    char terr[224];
    // Set where the refusal is the SERVER running out of memory rather than
    // the request being wrong; a 400 invalid_request_error there tells the
    // caller to fix something they did not get wrong.
    bool oom = false;
    bool bad_fmt = false;
    jv *final_schema = responses_schema(req, &bad_fmt, terr, sizeof(terr));
    if (bad_fmt) { send_error(fd, 400, terr); return; }

    // What the request owns from here on, released at the one exit below.
    // Every refusal used to carry its own copy of the release (fourteen of
    // them), and one had drifted: "no input content" freed the list of owned
    // strings and not the strings (R6.68.43).
    jv *tools = NULL, *choice_owned = NULL;
    // Muse-Glimmer-1.5's namespace members as callable functions (NS.MEMBER), for the envelope, and the qualified
    // names its replayed calls and results go by; the renderer reads `tools`, namespaces and all
    jv *m15_flat = NULL;
    char **m15_owned = NULL;
    int n_m15 = 0;
    responses_replay replay = {0};
    tool_envelope env = {0};
    sbuf ts = {0};
    chat_msg *cm = NULL;
    char **owned = NULL;
    int n_own = 0;
    char *prompt = NULL;
    tools = responses_tools(jv_get(req, "tools"), s->tmpl == TMPL_MUSE15, terr, sizeof terr, &oom);
    if (jv_get(req, "tools") && jv_get(req, "tools")->type != J_NULL && !tools) {
        send_error(fd, oom ? 500 : 400, terr);
        goto out;
    }
    if (s->tmpl == TMPL_MUSE15) {
        char why[200];
        int error = 0;
        m15_flat = muse15_flatten_tools(tools, why, sizeof why, &error);
        if (error) { send_error(fd, error, why); goto out; }
    }
    jv *env_tools = m15_flat ? m15_flat : tools;
    {
        char why[480];
        if (!template_tools_check(s->tmpl, env_tools, why, sizeof why)) {
            send_error(fd, 400, why);
            goto out;
        }
    }
    jv *choice_raw = jv_get(req, "tool_choice");
    if (choice_raw && choice_raw->type == J_OBJ) {
        choice_owned = responses_tool_choice(choice_raw, s->tmpl == TMPL_MUSE15 ? jv_get(req, "tools") : NULL,
                                             terr, sizeof terr, &oom);
        if (!choice_owned) {
            send_error(fd, oom ? 500 : 400, terr);
            goto out;
        }
    }

    // parallel_tool_calls is read BEFORE the envelope is built, because it
    // changes the envelope's shape (the chat surface does the same). The
    // streaming demultiplexer announces each call as its own function_call
    // item, so several calls in one turn reach this surface exactly as they
    // reach chat; this used to be refused here as "not supported yet", and
    // Codex 0.154.0 sends parallel_tool_calls:true on every request.
    bool parallel = false;   // absent: tool_parallel_default (owner, 2026-10-09)
    if (!request_bool(req, "parallel_tool_calls",
                      tool_parallel_default(s->tmpl, choice_raw),
                      &parallel)) {
        send_error(fd, 400, "parallel_tool_calls must be a boolean");
        goto out;
    }
    int rc = tool_envelope_build_ex(env_tools, choice_owned ? choice_owned : choice_raw,
                                    final_schema, parallel, &env, terr, sizeof(terr));
    if (rc < 0) {
        send_error(fd, rc == TOOL_ENVELOPE_OOM ? 500 : 400, terr);
        goto out;
    }
    bool strict = rc == 1;
    // Teach declared tools in the family's model-native declaration syntax --
    // the SAME helper the chat surface uses -- instead of the generic block, so
    // a gemma4 or muse model offered tools here sees the format it was trained
    // on. env->tools aliases the heap `tools`, freed once at the tail after
    // run_completion; owns_tools stays false.
    bool native_decl = false;
    const jv *native_tools = tool_decl_native(s->tmpl, strict,
                                              /*atem_tool_calling=*/true, env_tools,
                                              &env, &native_decl);
    if (m15_flat && native_tools) native_tools = tools;   // the declarations, namespaces and all, are rendered
    if (env.decl_oom) {
        send_error(fd, 500, "out of memory choosing the tool call syntax");
        goto out;
    }
    // assemble the turns: tool system turn, then `instructions` as a system
    // message, then the input items in order
    int n_items = input->type == J_ARR ? input->n : 1;
    // The family's own declaration block, as on the chat surface: ornith and
    // granite 4.2 carry a native protocol on the envelope but render their
    // declarations here rather than in the template, and the generic block
    // used to be what this surface taught them.
    if (strict && !native_decl && !tool_envelope_native(&env))
        sb_put(&ts, env.system_turn, strlen(env.system_turn));
    else if (!native_decl)
        tools_render_for(s->tmpl, tools, &ts);
    // The tool turn is content too: a builder that ran out here left `ts` short
    // or empty and the prompt would go out without the declarations the caller
    // sent, asking the model to call tools it was never shown.
    if (!ts.failed) {
        cm = malloc(sizeof(chat_msg) * (size_t)(n_items + 3));
        // + the trimmed copies of `instructions` and a string input
        owned = malloc(sizeof(char *) * ((size_t)n_items + 2));
    }
    // client-controlled size: a NULL here would be indexed below. Fail cleanly.
    if (!cm || !owned) {
        send_error(fd, 500, "out of memory building responses prompt");
        goto out;
    }
    size_t total = ts.n + 128;
    int n_cm = 0;
    const char *instructions = jv_str(jv_get(req, "instructions"), NULL);
    // the qwen35-family references trim the system text and every message
    // (`|trim`): `instructions` and a string input are borrowed, so trimmed
    // copies stand in for them
    const char *input_str = input->type == J_STR ? input->str : NULL;
    if (template_content_trims(s->tmpl)) {
        char *ti = instructions ? py_strip_dup(instructions) : NULL;
        char *tu = input_str ? py_strip_dup(input_str) : NULL;
        if ((instructions && !ti) || (input_str && !tu)) {
            free(ti); free(tu);
            send_error(fd, 500, "out of memory building responses prompt");
            goto out;
        }
        if (ti) { owned[n_own++] = ti; instructions = ti; }
        if (tu) { owned[n_own++] = tu; input_str = tu; }
    }
    // ornith / granite 4.2 fold `instructions` into the declaration turn the
    // way the chat surface folds messages[0] (tools_system_fold): the same
    // conversation is the same prompt through every door
    if (tools_system_fold(s->tmpl, &ts, instructions)) {
        if (ts.failed) {
            send_error(fd, 500, "out of memory building responses prompt");
            goto out;
        }
        total = ts.n + 128;
        instructions = NULL;
    }
    if (ts.n)
        cm[n_cm++] = (chat_msg){ .role = "system", .content = ts.s };
    if (instructions && instructions[0]) {
        cm[n_cm++] = (chat_msg){
            .role = "system", .content = instructions,
        };
        total += strlen(instructions) + 64;
    }
    // no instructions, no tool turn, and the input does not open with a
    // system item: the publisher's default, as on the chat surface
    bool input_opens_system = false;
    if (input && input->type == J_ARR && input->n > 0) {
        const char *r0 = jv_str(jv_get(input->items[0], "role"), "");
        input_opens_system = !strcmp(r0, "system") || !strcmp(r0, "developer");
    }
    if (n_cm == 0 && !input_opens_system) {
        const char *ds = slot_default_system(s, native_tools != NULL);
        if (ds) {
            cm[n_cm++] = (chat_msg){ .role = "system", .content = ds };
            total += strlen(ds) + 64;
        }
    }
    bool replay_enabled = input->type == J_ARR && chat_replay_reads_positions(s->tmpl);
    if (replay_enabled) {
        replay.preserve = req_preserve_thinking(req);
        if (replay.preserve < 0) {
            send_error(fd, 400, "preserve_thinking must be a boolean or null");
            goto out;
        }
        replay.count = input->n;
        if (!chat_replay_positions(s->tmpl, input, API_RESPONSES, replay.preserve, &replay.pos)) {
            send_error(fd, 500, "out of memory building responses prompt");
            goto out;
        }
    }
    if (input->type == J_STR) {
        cm[n_cm++] = (chat_msg){ .role = "user", .content = input_str };
        total += strlen(input_str) + 64;
    } else {
        for (int i = 0; i < input->n; i++) {
            const char *role = "user";
            const char *type = jv_str(jv_get(input->items[i], "type"), "");
            if (!strcmp(type, "reasoning")) {
                if (replay_enabled) {
                    jv *parts = jv_get(input->items[i], "summary");
                    if (replay.pending) sb_lit(&replay.summary, "\n");
                    replay.pending = true;
                    for (int k = 0; parts && parts->type == J_ARR && k < parts->n; k++) {
                        const char *t = jv_str(jv_get(parts->items[k], "text"), "");
                        if (k) sb_lit(&replay.summary, "\n");
                        sb_put(&replay.summary, t, strlen(t));
                    }
                    if (replay.summary.failed) {
                        send_error(fd, 500, "out of memory assembling reasoning summary");
                        goto out;
                    }
                    continue;
                }
                // Harmony and Muse write a separate reasoning turn.
                if (s->tmpl != TMPL_HARMONY && !is_muse(s->tmpl)) continue;
                jv *summary = jv_get(input->items[i], "summary");
                sbuf r = {0};
                for (int k = 0; summary && summary->type == J_ARR && k < summary->n; k++) {
                    const char *t = jv_str(jv_get(summary->items[k], "text"), "");
                    if (r.n) sb_lit(&r, "\n");
                    sb_put(&r, t, strlen(t));
                }
                if (r.failed) {
                    free(r.s);
                    send_error(fd, 500, "out of memory building responses prompt");
                    goto out;
                }
                if (!r.s || !r.n) { free(r.s); continue; }
                owned[n_own++] = r.s;
                cm[n_cm++] = (chat_msg){ .role = "assistant", .content = r.s,
                                        .channel = "analysis" };
                total += r.n + 64;
                continue;
            }
            bool is_call = !strcmp(type, "function_call");
            // The function a replayed call was made under. It used to be read
            // inside responses_item_text(), which returned NULL when the item
            // carried no `name` -- and a NULL there is `continue`d, so the
            // assistant's own call left the conversation while the request
            // still answered 200. The model was then shown a tool result for a
            // call it never made, with nothing in the response saying so.
            //
            // Same rule as the unattributable tool RESULT below, for the same
            // reason: deduce the name when exactly one function is declared
            // (there is nothing to choose between), and otherwise refuse with
            // the field that would fix it. Never invent one, and never drop
            // the turn.
            const char *call_name = NULL;
            if (is_call && s->tmpl == TMPL_MUSE15) {
                // Muse-Glimmer-1.5: a call made to a namespace member goes by its full name (files.read)
                bool bad = false;
                char *q = m15_qualified_name(input->items[i], &bad, &oom);
                if (oom) { send_error(fd, 500, "out of memory qualifying function_call"); goto out; }
                if (bad) {
                    send_error(fd, 400, "a function_call's namespace must name a namespace (no '.') and carry a "
                                        "name");
                    goto out;
                }
                // History may contain tools that are no longer offered. A plain function with
                // the same full name, however, would change the recipient of the replay.
                for (int k = 0; q && tools && k < tools->n; k++) {
                    jv *fn = jv_get(tools->items[k], "function");
                    if (fn && !strcmp(q, jv_str(jv_get(fn, "name"), ""))) {
                        free(q);
                        send_error(fd, 400, "function_call namespace conflicts with a plain function");
                        goto out;
                    }
                }
                if (q && !m15_owned) m15_owned = calloc((size_t)n_items, sizeof *m15_owned);
                if (q && !m15_owned) { free(q); send_error(fd, 500, "out of memory building responses prompt"); goto out; }
                if (q) { m15_owned[i] = q; n_m15 = i + 1; call_name = q; }
            }
            if (is_call && !call_name) {
                call_name = jv_str(jv_get(input->items[i], "name"), NULL);
                if (!call_name || !call_name[0])
                    call_name = sole_tool_name(env_tools);
                if (!call_name) {
                    send_error(fd, 400,
                               "function_call cannot be attributed to a tool: "
                               "the item carries no `name`, and `tools` does "
                               "not declare exactly one function to deduce it "
                               "from. Send `name` on the function_call item.");
                    goto out;
                }
            }
            if (s->tmpl == TMPL_QWEN4) {
                jv *item = input->items[i];
                bool result = !strcmp(type, "function_call_output");
                role = is_call ? "assistant" : result ? "tool" : jv_str(jv_get(item, "role"), "user");
                bool assistant = !strcmp(role, "assistant");
                jv *id = jv_get(item, "call_id");
                jv *calls = NULL;
                if (is_call) {
                    bool unnamed = false;
                    calls = q4_response_calls(input, &i, sole_tool_name(env_tools), &unnamed);
                    if (!calls) {
                        send_error(fd, unnamed ? 400 : 500, unnamed ? "function_call cannot be attributed to a tool"
                                                                   : "out of memory building call");
                        goto out;
                    }
                }
                jv *content = is_call ? NULL : jv_get(item, result ? "output" : "content");
                jv *source = q4_turn_source(&replay.q4, content, NULL, calls, result ? id : NULL,
                                            assistant ? replay.summary.s : NULL);
                free(replay.summary.s);
                replay.summary = (sbuf){0};
                replay.pending = false;
                if (!source) { send_error(fd, 500, "out of memory building Responses turn"); goto out; }
                cm[n_cm++] = (chat_msg){ .role = role, .content = "", .source = source,
                    .no_thought = assistant && !chat_replays_thought(s->tmpl, i,
                                                                   &replay.pos, replay.preserve) };
                continue;
            }
            bool item_oom = false;
            replay.index = i;
            replay.no_thought = false;
            char *text = responses_item_text(input->items[i], s->tmpl, vision_ok, &role,
                                             call_name, replay_enabled ? &replay : NULL, &item_oom);
            if (replay.pending) {
                free(replay.summary.s);
                replay.summary = (sbuf){0};
                replay.pending = false;
            }
            if (env.proto == TP_HARMONY && is_call && text) {
                free(text);
                text = strdup(jv_str(jv_get(input->items[i], "arguments"), "{}"));
                if (!text) item_oom = true;
            }
            if (item_oom) {
                send_error(fd, 500, "out of memory building responses prompt");
                goto out;
            }
            if (!text) continue;
            owned[n_own++] = text;
            const char *name = NULL;
            bool is_output = !strcmp(type, "function_call_output");
            // muse addresses its assistant call turn ` to=NAME`, exactly as
            // harmony's recipient does, so both carry the name on the turn.
            if (is_call && (env.proto == TP_HARMONY || is_muse(s->tmpl)))
                name = call_name;
            // gemma4 and muse also NAME the RESULT on its turn header. Resolve
            // it the same way harmony does, but do NOT refuse when it cannot be
            // found: these families render an unresolved result under the
            // template's own fallback, matching the chat surface (which uses
            // tool_result_name and never refuses for them).
            else if (is_output &&
                     (is_gemma4(s->tmpl) || is_muse(s->tmpl))) {
                const char *cid = jv_str(jv_get(input->items[i], "call_id"),
                                         NULL);
                name = responses_call_name(input, i, cid, m15_owned);
                if (!name) name = sole_tool_name(env_tools);
            } else if (s->tmpl == TMPL_MUSE15 && !is_call && !is_output && !strcmp(role, "assistant") &&
                       i + 1 < input->n &&
                       !strcmp(jv_str(jv_get(input->items[i + 1], "type"), ""), "function_call")) {
                // Muse-Glimmer-1.5: an assistant message item right before a call is the turn's commentary (the
                // template's `to=commentary` message, which ends <|eom|> as the call follows), the item order a
                // response reports, so a replayed turn renders the messages the model wrote
                name = "commentary";
            } else if (env.proto == TP_HARMONY && is_output) {
                const char *cid = jv_str(jv_get(input->items[i], "call_id"),
                                         NULL);
                name = responses_call_name(input, i, cid, NULL);
                if (!name) name = sole_tool_name(env_tools);
                // Harmony has no way to say "a tool returned this" without
                // saying WHICH: the turn is authored by the function itself.
                // With nothing to name it, the choices are an off-protocol
                // turn the model has never seen or a fabricated function name,
                // and both are answered 200 as if the request had been
                // understood. So it is refused instead, with the one thing the
                // caller can act on.
                if (!name) {
                    // its own buffer: `terr` is sized for the envelope
                    // compiler's messages, and this one quotes an id
                    char e[288];
                    snprintf(e, sizeof(e),
                             "function_call_output cannot be attributed to a "
                             "tool: %s%.40s%s. This runtime is stateless, so "
                             "send the matching function_call item in `input` "
                             "alongside its output.",
                             cid ? "no function_call in `input` carries "
                                   "call_id \"" : "it carries no call_id",
                             cid ? cid : "", cid ? "\"" : "");
                    send_error(fd, 400, e);
                    goto out;
                }
            }
            const jv *item_src = (vision_ok && !is_call && !is_output && !strcmp(role, "user"))
                               ? input->items[i] : NULL;
            cm[n_cm++] = (chat_msg){ .role = role, .content = text,
                                    .name = name, .no_thought = replay.no_thought,
                                    .source = item_src };
            total += strlen(role) + strlen(text) + 64;
        }
    }
    if (n_cm == 0) {
        send_error(fd, 400, "no input content");
        goto out;
    }
    // `total` is the opening guess only -- under Harmony the tool namespace
    // it never counted is rendered into the prompt too. render_prompt_alloc
    // measures the real size and grows to it.
    int thinking = req_thinking_mode(req);
    int recipients = req_bare_recipients(req);
    if (recipients < 0) {
        send_error(fd, 400, "bare_recipients must be a boolean");
        goto out;
    }
    thinking |= recipients;
    {
        // the same reading the chat surface takes (req_template_effort)
        const char *why = NULL;
        int effort = req_template_effort(s->tmpl, req, &why);
        if (effort < 0) {
            send_error(fd, 400, why);
            goto out;
        }
        thinking |= effort;
    }
    if (vision_ok) thinking |= THINK_VISION_OK;
    render_state rs;
    prompt = render_prompt_state_rf_alloc(s->tmpl, cm, n_cm, true,
                                          thinking, native_tools, slot_prompt_schema(s, final_schema),
                                          total + 256, &rs);
    if (!prompt) {
        send_error(fd, 500, "out of memory building responses prompt");
        goto out;
    }
    run_completion(s, fd, prompt, API_RESPONSES, req, strict ? &env : NULL, &rs);
out:
    free(prompt);
    for (int i = 0; i < n_own; i++) free(owned[i]);
    free(owned);
    free(cm);
    free(ts.s);
    tool_envelope_free(&env);
    jv_free(tools);
    jv_free(choice_owned);
    jv_free(m15_flat);
    for (int i = 0; i < n_m15; i++) free(m15_owned[i]);
    free(m15_owned);
    free(replay.summary.s);
    q4_turns_free(replay.q4);
}
