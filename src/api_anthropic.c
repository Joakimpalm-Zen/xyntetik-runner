// Anthropic Messages request -> chat. Lifted out of server.c (RNR-019); see api.h.
#include "api.h"
#include "compat.h"
#include "vision.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ----------------------------------------- Anthropic Messages request → chat
//
// The inbound half of the third translation, and the same move
// handle_responses makes: an Anthropic request says the same things a chat
// request does in a different vocabulary, so it is rewritten into that
// vocabulary once, here, and everything downstream is the path
// /v1/chat/completions already takes. Nothing below generates or samples.

// A growable list of rendered chat turns.
//
// An Anthropic message does not map one-to-one onto a chat turn: a single user
// message can carry several tool_result blocks *and* text, and the chat
// vocabulary the templates speak files a tool result as its own turn. So turns
// are appended as they are produced rather than indexed by message.
typedef struct {
    q4_turn *q4;
    chat_msg *cm;
    char    **owned;     // heap turns to free; borrowed ones are not listed
    int       n, n_own, cap;
    size_t    total;     // rendered-size estimate for the prompt buffer
    bool      failed;
} turnbuf;

static void turn_add_borrowed(turnbuf *t, const char *role, const char *text) {
    if (t->n >= t->cap) { t->failed = true; return; }
    t->cm[t->n++] = (chat_msg){ .role = role, .content = text };
    t->total += strlen(role) + strlen(text) + 64;
}

static void turn_add_native(turnbuf *t, const char *role, char *text,
                            const char *name, const char *channel) {
    if (!text) { t->failed = true; return; }
    if (t->n >= t->cap) { free(text); t->failed = true; return; }
    t->owned[t->n_own++] = text;
    t->cm[t->n++] = (chat_msg){ .role = role, .content = text,
                               .name = name, .channel = channel };
    t->total += strlen(role) + strlen(text) + (name ? strlen(name) : 0) + 96;
}

// takes ownership of `text` on every path, including failure
static void turn_add(turnbuf *t, const char *role, char *text) {
    if (!text) { t->failed = true; return; }
    if (t->n >= t->cap) { free(text); t->failed = true; return; }
    t->owned[t->n_own++] = text;
    turn_add_borrowed(t, role, text);
}

static void turnbuf_free(turnbuf *t) {
    q4_turns_free(t->q4);
    for (int i = 0; i < t->n_own; i++) free(t->owned[i]);
    free(t->owned);
    free(t->cm);
}

// The text of one tool_result block. Its `content` is a string or a block
// list, and `is_error` is the one bit of the result the model needs to see
// that plain text would otherwise lose.
// A block list's text parts are joined as the chat surface joins a message's parts for the same template
// (template_joins_parts_bare), so one conversation is one prompt on either surface.
static char *anth_tool_result_text(jv *b, int tmpl, char *err, int errcap) {
    sbuf r = {0};
    jv *is_error = jv_get(b, "is_error");
    if (is_error && is_error->type != J_NULL && is_error->type != J_BOOL) {
        snprintf(err, errcap, "tool_result.is_error must be a boolean");
        return NULL;
    }
    if (jv_bool(is_error, false)) sb_lit(&r, "error: ");
    jv *c = jv_get(b, "content");
    if (!c || c->type == J_NULL) {
        snprintf(err, errcap, "tool_result.content is required");
        free(r.s);
        return NULL;
    }
    if (c && c->type == J_STR) {
        sb_put(&r, c->str, strlen(c->str));
    } else if (c && c->type == J_ARR) {
        for (int i = 0; i < c->n; i++) {
            jv *part = c->items[i];
            const char *type = part && part->type == J_OBJ
                ? jv_str(jv_get(part, "type"), NULL) : NULL;
            if (!type) {
                snprintf(err, errcap,
                         "tool_result.content[%d] must be a typed object", i);
                free(r.s);
                return NULL;
            }
            if (strcmp(type, "text")) {
                char te[ERR_ECHO_CAP];
                snprintf(err, errcap,
                         "tool_result.content[%d] type %s is unsupported; "
                         "Runner accepts text tool results only", i, err_echo(te, type));
                free(r.s);
                return NULL;
            }
            const char *txt = jv_str(jv_get(part, "text"), NULL);
            if (!txt) {
                snprintf(err, errcap,
                         "tool_result.content[%d].text must be a string", i);
                free(r.s);
                return NULL;
            }
            if (r.n && !template_joins_parts_bare(tmpl)) sb_lit(&r, "\n");
            sb_put(&r, txt, strlen(txt));
        }
    } else if (c && c->type != J_NULL) {
        snprintf(err, errcap,
                 "tool_result.content must be a string or an array of text "
                 "blocks");
        free(r.s);
        return NULL;
    }
    // A builder that ran out returns NULL, not the empty string it would
    // otherwise be indistinguishable from: an empty tool result is a result the
    // caller sent, and reporting one they did not is a wrong answer with a 200
    // on it. The caller turns this NULL into a refusal.
    if (r.failed) { free(r.s); return NULL; }
    return r.s ? r.s : strdup("");
}

// Flatten one message's content into turns. Returns false with err set when it
// carries something this runtime cannot render: dropping an image would answer
// a question about content the model never saw, which is exactly the silent
// success this project refuses.
static const char *anth_call_name(jv *messages, int before, const char *id) {
    if (!id) return NULL;
    for (int i = 0; i < before; i++) {
        jv *blocks = jv_get(messages->items[i], "content");
        if (!blocks || blocks->type != J_ARR) continue;
        for (int k = 0; k < blocks->n; k++) {
            jv *b = blocks->items[k];
            if (strcmp(jv_str(jv_get(b, "type"), ""), "tool_use")) continue;
            const char *candidate = jv_str(jv_get(b, "id"), NULL);
            if (candidate && !strcmp(candidate, id))
                return jv_str(jv_get(b, "name"), NULL);
        }
    }
    return NULL;
}

// Borrow the validated text and consume the synthesized calls on every path.
// Keep absent and empty thinking distinct, and never replay opaque redactions.
static void anth_chat_turn(turnbuf *t, int tmpl, jv *msg, jv *calls, int i, int n,
                           const chat_positions *pos, int preserve) {
    jv *content = jv_get(msg, "content");
    sbuf reasoning = {0};
    if (content && content->type == J_ARR)
        for (int k = 0; k < content->n; k++) {
            jv *b = content->items[k];
            if (strcmp(jv_str(jv_get(b, "type"), ""), "thinking")) continue;
            const char *text = jv_str(jv_get(b, "thinking"), "");
            sb_put(&reasoning, text, strlen(text));
        }
    if (reasoning.failed) { free(reasoning.s); jv_free(calls); t->failed = true; return; }
    if (tmpl == TMPL_QWEN4) {
        jv *source = q4_turn_source(&t->q4, content, NULL, calls, NULL, reasoning.s);
        free(reasoning.s);
        if (!source) { t->failed = true; return; }
        turn_add_borrowed(t, "assistant", "");
        if (!t->failed) {
            t->cm[t->n - 1].source = source;
            t->cm[t->n - 1].no_thought = !chat_replays_thought(tmpl, i, pos, preserve);
        }
        return;
    }
    bool oom = false, no_thought = false;
    char *text = chat_replay_assistant(tmpl, content, calls, reasoning.s, i, n, pos, preserve, &no_thought, &oom);
    free(reasoning.s);
    jv_free(calls);
    if (oom) { t->failed = true; return; }
    if (!text) return;
    turn_add(t, "assistant", text);
    if (!t->failed) t->cm[t->n - 1].no_thought = no_thought;
}

static bool anth_blocks(jv *messages, int message_index, jv *msg,
                        const char *role, int tmpl, bool harmony, bool vision_ok,
                        const char *sole_tool, const chat_positions *pos, int preserve, turnbuf *t,
                        char *err, int errcap) {
    jv *content = jv_get(msg, "content");
    if (!strcmp(role, "assistant") &&
        (!content || content->type == J_NULL ||
         (content->type == J_ARR && content->n == 0))) {
        // R10.35: absent and null read as [] already does here (contribute no
        // turn), matching Runner's own thinking-only empty turn once thinking
        // is dropped and keeping every previously-accepted request unchanged.
        return true;
    }
    if (content && content->type == J_STR) {
        if (pos) {
            anth_chat_turn(t, tmpl, msg, NULL, message_index, messages->n, pos, preserve);
            return true;
        }
        char *c = strdup(content->str);           // NULL sets t->failed
        // the qwen35-family references trim every message's content (`|trim`)
        if (c && template_content_trims(tmpl)) py_strip_inplace(c, strlen(c));
        turn_add(t, role, c);
        return true;
    }
    if (!content || content->type != J_ARR) {
        snprintf(err, errcap,
                 "messages[].content must be a string or an array of blocks");
        return false;
    }
    sbuf body = {0};
    // Non-harmony assistant tool CALLS are collected into an OpenAI-shaped
    // tool_calls array and serialized once the whole message is read, through
    // assistant_calls_render -- the SAME serializer the chat surface reaches.
    // Doing it here inline in a hard-coded generic syntax is exactly the bug
    // this closes: a gemma4/ornith/muse history then rendered a call the model
    // was never trained on. `first_call_name` is captured off the message (not
    // the synthesized array, which is freed before the turn is added) so muse's
    // recipient turn header can borrow a pointer that outlives it.
    sbuf calls_json = {0};
    int  n_calls = 0;
    bool has_image = false;
    const char *first_call_name = NULL;
    for (int i = 0; i < content->n; i++) {
        jv *b = content->items[i];
        if (!b || b->type != J_OBJ) {
            snprintf(err, errcap,
                     "each messages[].content block must be an object");
            free(body.s); free(calls_json.s);
            return false;
        }
        const char *bt = jv_str(jv_get(b, "type"), "");
        if (!strcmp(bt, "text")) {
            const char *txt = jv_str(jv_get(b, "text"), NULL);
            if (!txt) {
                snprintf(err, errcap, "a text block must carry a text string");
                free(body.s); free(calls_json.s);
                return false;
            }
            if (pos) continue;  // chat_message_text joins the validated parts
            if (body.n && !template_joins_parts_bare(tmpl)) sb_lit(&body, "\n");
            sb_put(&body, txt, strlen(txt));
        } else if (!strcmp(bt, "tool_use")) {
            // the assistant's own earlier call, replayed
            if (strcmp(role, "assistant")) {
                snprintf(err, errcap,
                         "a tool_use block is valid only in an assistant message");
                free(body.s); free(calls_json.s);
                return false;
            }
            const char *id = jv_str(jv_get(b, "id"), NULL);
            if (!id || !id[0]) {
                snprintf(err, errcap,
                         "a tool_use block must carry a non-empty id");
                free(body.s); free(calls_json.s);
                return false;
            }
            const char *name = jv_str(jv_get(b, "name"), NULL);
            if (!name || !name[0]) {
                snprintf(err, errcap,
                         "a tool_use block must carry a non-empty name");
                free(body.s); free(calls_json.s);
                return false;
            }
            jv *input = jv_get(b, "input");
            if (!input || input->type != J_OBJ) {
                snprintf(err, errcap,
                         "a tool_use block must carry an object input");
                free(body.s); free(calls_json.s);
                return false;
            }
            if (harmony) {
                if (body.failed) {
                    free(body.s); free(calls_json.s);
                    t->failed = true;
                    return true;
                }
                if (body.n) {
                    turn_add_native(t, role, body.s, NULL, "commentary");
                    body = (sbuf){0};
                }
                sbuf args = {0};
                if (input && input->type != J_NULL) jv_dump(input, &args);
                else sb_lit(&args, "{}");
                if (args.failed) {
                    free(args.s); free(calls_json.s);
                    t->failed = true;
                    return true;
                }
                turn_add_native(t, "assistant", args.s, name, NULL);
                continue;
            }
            if (tmpl == TMPL_MUSE15) {
                // Muse-Glimmer-1.5's turn in its blocks' order, as Harmony's: the text ahead of a call is that
                // call's `to=commentary` message, and each call its own `to=NAME` message, so a replayed turn is
                // the messages the model wrote (commentary, a call, more commentary, the next call)
                if (body.failed) { free(body.s); free(calls_json.s); t->failed = true; return true; }
                if (body.n) {
                    turn_add_native(t, role, body.s, "commentary", NULL);
                    body = (sbuf){0};
                }
                sbuf rendered = {0};
                if (!muse15_render_call(&rendered, name, input)) {
                    free(rendered.s); free(calls_json.s); t->failed = true; return true;
                }
                turn_add_native(t, "assistant", rendered.s, name, NULL);
                continue;
            }
            // `input` (a parsed object) is dumped back to a JSON string so it
            // reaches the serializer in the one shape tool_history_render_for
            // reads -- identical to the Responses `arguments` string.
            sbuf aj = {0};
            if (input && input->type != J_NULL) jv_dump(input, &aj);
            else sb_lit(&aj, "{}");
            if (aj.failed) {
                free(aj.s); free(body.s); free(calls_json.s);
                t->failed = true;
                return true;
            }
            // sb_lit evaluates its argument twice (it calls strlen on it), so
            // the array-open decision is made here, not inline in the macro.
            sb_lit(&calls_json, n_calls ? ",{\"function\":{\"name\":\""
                                        : "[{\"function\":{\"name\":\"");
            n_calls++;
            sb_esc(&calls_json, name, strlen(name));
            sb_lit(&calls_json, "\",\"arguments\":\"");
            sb_esc(&calls_json, aj.s ? aj.s : "{}", aj.s ? aj.n : 2);
            // the id rides along for the families whose call turn names it
            sb_lit(&calls_json, "\"},\"id\":\"");
            sb_esc(&calls_json, id, strlen(id));
            sb_lit(&calls_json, "\"}");
            free(aj.s);
            if (!first_call_name) first_call_name = name;
        } else if (!strcmp(bt, "tool_result")) {
            // the tool loop closing: a result is its own turn in the chat
            // vocabulary, so it is emitted ahead of whatever text accompanies
            // it in the same Anthropic message
            if (strcmp(role, "user")) {
                snprintf(err, errcap,
                         "a tool_result block is valid only in a user message");
                free(body.s); free(calls_json.s);
                return false;
            }
            // Anthropic's contract puts tool_result blocks FIRST in the user
            // message. Because a result becomes its own turn here, a message
            // that put text ahead of one was silently reordered -- the result
            // emitted first and the text deferred behind it -- so an invalid
            // conversation was answered 200 having been rewritten into a
            // different one. Refuse it instead: reordering the caller's turns
            // and not saying so is the failure mode this surface exists to
            // avoid.
            if (body.n) {
                snprintf(err, errcap,
                         "tool_result blocks must come before any text block "
                         "in the same user message");
                free(body.s); free(calls_json.s);
                return false;
            }
            const char *id = jv_str(jv_get(b, "tool_use_id"), NULL);
            if (!id || !id[0]) {
                snprintf(err, errcap,
                         "a tool_result block must carry a non-empty tool_use_id");
                free(body.s); free(calls_json.s);
                return false;
            }
            char *result = anth_tool_result_text(b, tmpl, err, errcap);
            if (!result) {
                free(body.s); free(calls_json.s);
                if (err[0]) return false;
                t->failed = true;
                return true;
            }
            const char *name = anth_call_name(messages, message_index, id);
            if (!name) name = sole_tool;
            if (harmony) {
                // Harmony authors a tool turn BY the function, so a result
                // with no name to carry has no on-protocol rendering at all:
                // it comes out as a turn shape the model has never seen. A
                // 200 on that is a wrong answer dressed as a right one, so
                // the request is refused with the thing the caller can fix.
                if (!name) {
                    snprintf(err, errcap,
                             "tool_result cannot be attributed to a tool: "
                             "%s%.40s%s. Replay the assistant tool_use block "
                             "that made the call.",
                             id ? "no tool_use block in `messages` carries id "
                                  "\"" : "it carries no tool_use_id",
                             id ? id : "", id ? "\"" : "");
                    free(result); free(body.s); free(calls_json.s);
                    return false;
                }
                turn_add_native(t, "tool", result, name, NULL);
            } else if (tmpl == TMPL_MISTRAL || tmpl == TMPL_MISTRAL_NEMO ||
                       tmpl == TMPL_MISTRAL_SYS || tmpl == TMPL_MISTRAL_V15) {
                // Mistral's result block names the call it answers
                sbuf w = {0};
                tool_result_wrap_id(tmpl, result, id, &w);
                free(result);
                if (!w.s || w.failed) { free(w.s); free(body.s); free(calls_json.s); t->failed = true; return true; }
                turn_add_native(t, "tool", w.s, NULL, NULL);
            } else if (tmpl_ornith_like(tmpl)) {
                // ornith frames a result as a <tool_response> block in a user
                // turn; its own render loop keys on that content prefix. Its
                // references trim the result first (`|trim`).
                py_strip_inplace(result, strlen(result));
                sbuf w = {0};
                tool_result_wrap(tmpl, result, &w);
                free(result);
                if (!w.s) { free(w.s); free(body.s); free(calls_json.s); t->failed = true; return true; }
                turn_add_native(t, "user", w.s, NULL, NULL);
            } else {
                // gemma4/muse NAME the result on its turn header (resolved as
                // for harmony); chatml wraps it in the template. `name` is
                // NULL for families that do not use it, which is what the
                // renderer expects.
                turn_add_native(t, "tool", result,
                                (is_gemma4(tmpl) || is_muse(tmpl))
                                    ? name : NULL, NULL);
                if (tmpl == TMPL_QWEN4 && !t->failed) {
                    jv *source = q4_turn_source(&t->q4, NULL, result, NULL, jv_get(b, "tool_use_id"), NULL);
                    if (!source) t->failed = true;
                    else t->cm[t->n - 1].source = source;
                }
            }
        } else if (!strcmp(bt, "thinking") || !strcmp(bt, "redacted_thinking")) {
            // Replayed reasoning. Anthropic wants it back so *it* can verify a
            // signature; there is nothing to verify locally.
            //
            // Whether it belongs in the PROMPT is a per-family question, and
            // the answer has to match what /v1/chat/completions does for the
            // same resident model -- otherwise the two vocabularies describe
            // different conversations to the same weights, which is the one
            // thing a translation layer must not do. Harmony authors prior
            // reasoning on its own `analysis` channel and the chat surface
            // replays it there out of `reasoning_content`, so a Messages
            // client replaying a thinking block gets the same turn.
            // Position-dependent templates use anth_chat_turn after validation.
            //
            // redacted_thinking is an opaque blob with no readable text, so
            // there is nothing to replay in either case.
            // On the TEMPLATE, not the tool protocol: `harmony` above means
            // "this turn's tool envelope is Harmony", which is false whenever
            // the request declared no tools -- and replaying reasoning has
            // nothing to do with tools. chat keys the same replay off
            // s->tmpl for that reason.
            if (!strcmp(bt, "thinking")) {
                jv *thinking = jv_get(b, "thinking");
                if (!thinking || thinking->type != J_STR) {
                    snprintf(err, errcap,
                             "a thinking block must carry a thinking string");
                    free(body.s); free(calls_json.s);
                    return false;
                }
                jv *signature = jv_get(b, "signature");
                if (!signature || signature->type != J_STR) {
                    snprintf(err, errcap,
                             "a thinking block must carry a signature string");
                    free(body.s); free(calls_json.s);
                    return false;
                }
            } else {
                jv *data = jv_get(b, "data");
                if (!data || data->type != J_STR) {
                    snprintf(err, errcap,
                             "a redacted_thinking block must carry a data string");
                    free(body.s); free(calls_json.s);
                    return false;
                }
            }
            const char *think_txt = (tmpl == TMPL_HARMONY || is_muse(tmpl)) &&
                                    !strcmp(bt, "thinking")
                ? jv_str(jv_get(b, "thinking"), NULL) : NULL;
            if (think_txt && think_txt[0])
                turn_add_native(t, "assistant", strdup(think_txt),
                                NULL, "analysis");
            continue;
        } else if (vision_ok && !strcmp(role, "user") && !strcmp(bt, "image")) {
            jv *src = jv_get(b, "source");
            if (!src || src->type != J_OBJ) {
                snprintf(err, errcap, "an image block must carry a source object");
                free(body.s); free(calls_json.s);
                return false;
            }
            has_image = true;
            continue;
        } else {
            snprintf(err, errcap,
                     "messages[].content block type \"%.40s\" is not supported; "
                     "this runtime renders text, tool_use and tool_result "
                     "blocks only", bt);
            free(body.s); free(calls_json.s);
            return false;
        }
    }
    if (body.failed || calls_json.failed) {
        free(body.s); free(calls_json.s); t->failed = true; return true;
    }
    if (has_image) {
        free(body.s);
        free(calls_json.s);
        turn_add_borrowed(t, role, "");
        if (!t->failed) t->cm[t->n - 1].source = msg;
        return true;
    }
    if (tmpl == TMPL_QWEN4 && !pos && body.s) {
        jv *source = q4_turn_source(&t->q4, content, NULL, NULL, NULL, NULL);
        free(body.s);
        free(calls_json.s);
        if (!source) { t->failed = true; return true; }
        turn_add_borrowed(t, role, "");
        if (!t->failed) t->cm[t->n - 1].source = source;
        return true;
    }
    // the qwen35-family references trim the message's content (`|trim`)
    if (template_content_trims(tmpl) && body.s) body.n = py_strip_inplace(body.s, body.n);
    if (n_calls) {
        // assemble the assistant call turn in the family's native protocol
        sb_lit(&calls_json, "]");
        jv *calls = calls_json.failed ? NULL : json_parse(calls_json.s, calls_json.n);
        free(calls_json.s);
        if (!calls) { free(body.s); t->failed = true; return true; }
        if (pos) {
            anth_chat_turn(t, tmpl, msg, calls, message_index, messages->n, pos, preserve);
            free(body.s);
            return true;
        }
        sbuf rendered = {0};
        assistant_calls_render(tmpl, body.s, calls, &rendered, NULL);
        jv_free(calls);
        free(body.s);
        if (!rendered.s || rendered.failed) {
            free(rendered.s); t->failed = true; return true;
        }
        // muse addresses its recipient turn ` to=NAME`; the name comes off the
        // message so it outlives the (freed) synthesized array.
        turn_add_native(t, role, rendered.s,
                        is_muse(tmpl) ? first_call_name : NULL, NULL);
    } else if (pos) {
        anth_chat_turn(t, tmpl, msg, NULL, message_index, messages->n, pos, preserve);
        free(body.s);
    } else if (body.n) {
        turn_add(t, role, body.s);
    } else {
        free(body.s);
    }
    return true;
}

// `system` is a string or a list of text blocks. Returns an owned string, or
// NULL when there is no system content (which is not an error).
//
// *oom separates the two NULLs. Without it a failed allocation was
// indistinguishable from "no system content", so the turn was dropped and the
// request answered 200 -- the model then reads a conversation whose system
// prompt the caller believes it was given.
static char *anth_system_text(jv *system, int tmpl, char *err, int errcap, bool *oom) {
    if (!system || system->type == J_NULL) return NULL;
    if (system->type == J_STR) {
        if (!system->str[0]) return NULL;
        char *s = strdup(system->str);
        if (!s) *oom = true;
        return s;
    }
    if (system->type != J_ARR) {
        snprintf(err, errcap,
                 "system must be a string or an array of text blocks");
        return NULL;
    }
    sbuf b = {0};
    for (int i = 0; i < system->n; i++) {
        jv *block = system->items[i];
        const char *type = block && block->type == J_OBJ
                         ? jv_str(jv_get(block, "type"), NULL) : NULL;
        if (!type || strcmp(type, "text")) {
            snprintf(err, errcap,
                     "system blocks must be objects with type \"text\"");
            free(b.s);
            return NULL;
        }
        const char *txt = jv_str(jv_get(block, "text"), NULL);
        if (!txt) {
            snprintf(err, errcap,
                     "system text blocks must carry a text string");
            free(b.s);
            return NULL;
        }
        if (b.n && !template_joins_parts_bare(tmpl)) sb_lit(&b, "\n");
        sb_put(&b, txt, strlen(txt));
    }
    if (b.failed) {
        free(b.s);
        *oom = true;
        return NULL;
    }
    return b.s;
}

// Anthropic declares a tool as {name, description, input_schema} where chat
// nests it under "function" and calls the schema "parameters". Rather than
// teach the envelope compiler a third shape (and risk the two paths already
// using it), the Anthropic form is re-serialised into the nested one and
// re-parsed — exactly what responses_tools does. Returns an owned jv.
static jv *anth_tools(jv *tools, char *err, int errcap, bool *oom) {
    if (!tools || tools->type == J_NULL) return NULL;
    if (tools->type != J_ARR) {
        snprintf(err, errcap, "tools must be an array");
        return NULL;
    }
    sbuf b = {0};
    sb_lit(&b, "[");
    for (int i = 0; i < tools->n; i++) {
        jv *t = tools->items[i];
        if (!t || t->type != J_OBJ) {
            snprintf(err, errcap, "each tools[] entry must be an object");
            free(b.s);
            return NULL;
        }
        // A server tool (web_search_*, computer_*, bash_*, text_editor_*) is
        // named by its `type`; a client function tool has no type at all.
        // Saying so beats leaving the caller waiting for a call that can never
        // come from a runtime with no such capability.
        if (!jv_str_ok(jv_get(t, "type"))) {
            snprintf(err, errcap, "tools[].type must be a string");
            free(b.s);
            return NULL;
        }
        const char *type = jv_str(jv_get(t, "type"), NULL);
        if (type && strcmp(type, "custom") != 0 && strcmp(type, "function") != 0) {
            snprintf(err, errcap,
                     "tools[].type \"%.40s\" is a server-side tool and is not "
                     "supported; only client tools can run locally", type);
            free(b.s);
            return NULL;
        }
        if (i) sb_lit(&b, ",");
        sb_lit(&b, "{\"type\":\"function\",\"function\":{\"name\":");
        jv *nm = jv_get(t, "name");
        if (nm) jv_dump(nm, &b); else sb_lit(&b, "null");
        jv *desc = jv_get(t, "description");
        if (desc) { sb_lit(&b, ",\"description\":"); jv_dump(desc, &b); }
        jv *params = jv_get(t, "input_schema");
        if (params) { sb_lit(&b, ",\"parameters\":"); jv_dump(params, &b); }
        sb_lit(&b, "}}");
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
    if (!out) snprintf(err, errcap, "tools did not translate to a valid shape");
    return out;
}

// tool_choice is an object in every Anthropic form; chat spells three of the
// four as bare strings. Returns an owned jv, or NULL with err set.
static jv *anth_tool_choice(jv *tc, char *err, int errcap, bool *oom) {
    if (!tc || tc->type == J_NULL) return NULL;
    if (tc->type != J_OBJ) {
        snprintf(err, errcap, "tool_choice must be an object");
        return NULL;
    }
    // disable_parallel_tool_use:false asks for several calls in one turn,
    // which the parallel envelope serves as it does parallel_tool_calls on
    // the OpenAI surfaces (messages_prompt reads it, R10.6); here only its
    // type is checked.
    jv *par = jv_get(tc, "disable_parallel_tool_use");
    if (par && par->type != J_NULL && par->type != J_BOOL) {
        snprintf(err, errcap,
                 "tool_choice.disable_parallel_tool_use must be a boolean");
        return NULL;
    }
    const char *type = jv_str(jv_get(tc, "type"), NULL);
    const char *mapped = NULL;
    if (!type) {
        snprintf(err, errcap, "tool_choice.type is required");
        return NULL;
    }
    if (!strcmp(type, "auto")) mapped = "\"auto\"";
    else if (!strcmp(type, "none")) mapped = "\"none\"";
    else if (!strcmp(type, "any")) mapped = "\"required\"";  // any one tool
    else if (strcmp(type, "tool") != 0) {
        snprintf(err, errcap,
                 "tool_choice.type must be \"auto\", \"any\", \"tool\" or \"none\"");
        return NULL;
    }
    sbuf b = {0};
    if (mapped) {
        sb_lit(&b, mapped);
    } else {
        const char *name = jv_str(jv_get(tc, "name"), NULL);
        if (!name || !name[0]) {
            snprintf(err, errcap,
                     "tool_choice.type \"tool\" requires a name");
            return NULL;
        }
        sb_lit(&b, "{\"type\":\"function\",\"function\":{\"name\":\"");
        sb_esc(&b, name, strlen(name));
        sb_lit(&b, "\"}}");
    }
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

// Features with no local implementation. Refusing them is the project
// invariant: a client told 200 believes the thing it asked for happened.
static bool anth_reject_unsupported(slot_t *s, sock_t fd, jv *req) {
    jv *v = jv_get(req, "mcp_servers");
    // anything but absent, null or an empty list is a request for MCP
    // servers; a malformed value (an object, a string) used to slip past a
    // check that only looked at non-empty arrays and was answered 200
    if (v && v->type != J_NULL && !(v->type == J_ARR && v->n == 0)) {
        send_error(fd, 400,
                   "mcp_servers is not supported: this runtime cannot reach "
                   "remote MCP servers on your behalf. Run the tools locally "
                   "and declare them in tools[].");
        return true;
    }
    v = jv_get(req, "container");
    if (v && v->type != J_NULL) {
        send_error(fd, 400,
                   "container is not supported: there is no code-execution "
                   "container behind this runtime.");
        return true;
    }
    v = jv_get(req, "metadata");
    if (v && v->type != J_NULL && v->type != J_OBJ) {
        send_error(fd, 400, "metadata must be an object");
        return true;
    }
    // `thinking` promises the turn will carry thinking blocks. Whether it can
    // is a property of the resident model — a thinking-tagged one separates
    // its reasoning channel already — so it is answered honestly per model
    // rather than accepted and quietly not done.
    v = jv_get(req, "thinking");
    if (v && v->type != J_NULL) {
        if (v->type != J_OBJ) {
            send_error(fd, 400, "thinking must be an object");
            return true;
        }
        const char *type = jv_str(jv_get(v, "type"), NULL);
        if (!type || (strcmp(type, "enabled") && strcmp(type, "disabled") &&
                      strcmp(type, "adaptive"))) {
            send_error(fd, 400,
                       "thinking.type must be \"enabled\", \"disabled\" or "
                       "\"adaptive\"");
            return true;
        }
        // the API defines budget_tokens as required with type "enabled"; the
        // comment below said so while the code checked it only when present,
        // so {"type":"enabled"} alone was answered 200. Shape first, then
        // the per-model answer.
        jv *budget_present = jv_get(v, "budget_tokens");
        if (!strcmp(type, "enabled") &&
            (!budget_present || budget_present->type == J_NULL)) {
            send_error(fd, 400,
                       "thinking.budget_tokens is required when thinking.type "
                       "is \"enabled\"");
            return true;
        }
        if (strcmp(type, "enabled") && budget_present &&
            budget_present->type != J_NULL) {
            send_error(fd, 400,
                       "thinking.budget_tokens is only valid when thinking.type "
                       "is \"enabled\"");
            return true;
        }
        jv *display = jv_get(v, "display");
        if (!strcmp(type, "disabled") && display && display->type != J_NULL) {
            send_error(fd, 400,
                       "thinking.display is not valid when thinking.type is "
                       "\"disabled\"");
            return true;
        }
        if (display && display->type != J_NULL &&
            (display->type != J_STR ||
             (strcmp(display->str, "summarized") &&
              strcmp(display->str, "omitted")))) {
            send_error(fd, 400,
                       "thinking.display must be \"summarized\" or \"omitted\"");
            return true;
        }
        if (!strcmp(type, "enabled") && !s->m->think_open && !s->m->split_open) {
            send_error(fd, 400,
                       "thinking:enabled is not supported by the resident "
                       "model: it has no reasoning channel to separate, so no "
                       "thinking block could be returned.");
            return true;
        }
        // budget_tokens is required alongside type:"enabled" and is bounded
        // below by the API it comes from. Runner does NOT enforce it as a
        // hard cap -- the engine cannot make a model stop reasoning and start
        // answering at a token count -- so it is checked for shape and range
        // and then treated as advisory. That limit is documented rather than
        // silent: usage.output_tokens_details.reasoning_tokens reports what
        // the turn actually spent, so a caller can see when a budget was
        // exceeded even though it was not enforced.
        jv *budget = jv_get(v, "budget_tokens");
        if (budget && budget->type != J_NULL) {
            if (budget->type != J_NUM || budget->num != floor(budget->num) ||
                budget->num < 1024 || budget->num > (double)INT_MAX) {
                send_error(fd, 400,
                           "thinking.budget_tokens must be a whole number of "
                           "1024 or more");
                return true;
            }
        }
    }
    return false;
}

// The Anthropic surface's own thinking control, mapped onto the renderer's
// tri-state. `thinking` is this API's vocabulary and wins where it is
// present; enable_thinking is runner's cross-surface extension and remains
// the fallback, so a client using either is honoured and one using both is
// not silently given the other's answer.
//
// Until this existed the field was validated and then dropped: a request
// carrying thinking:{"type":"disabled"} rendered exactly like one carrying no
// thinking at all, so the control the caller reached for did nothing.
// "adaptive" maps to DEFAULT deliberately -- letting the family's own
// template decide is what adaptive asks for.
static int messages_thinking_mode(jv *req) {
    jv *v = jv_get(req, "thinking");
    if (v && v->type == J_OBJ) {
        const char *type = jv_str(jv_get(v, "type"), NULL);
        if (type && !strcmp(type, "enabled"))  return THINK_ON;
        if (type && !strcmp(type, "disabled")) return THINK_OFF;
        if (type && !strcmp(type, "adaptive")) return THINK_DEFAULT;
    }
    return req_thinking_mode(req);
}

// Build the prompt one Messages request asks for. Shared by /v1/messages and
// /v1/messages/count_tokens so the count is necessarily the count of the
// prompt the real request would have run — the two cannot drift.
//
// Returns a heap prompt on success (caller frees) with *strict/*env set, or
// NULL having already answered `fd` with the error.
static char *messages_prompt(slot_t *s, sock_t fd, jv *req, tool_envelope *env,
                             bool *strict, render_state *rs) {
    // Initialised, because the tail below reads terr[0] to choose between a
    // caller-fixable 400 and a server 5xx. An allocation failure reaches that
    // tail without anything having written here, and an indeterminate first
    // byte meant the refusal was assembled -- and sent -- out of whatever the
    // stack happened to hold.
    char terr[224] = {0};
    // Set at every site where the refusal is the SERVER running out of memory
    // rather than the request being wrong. Kept separate from terr because
    // "the message is empty" is not the same fact.
    bool oom = false;
    *strict = false;
    memset(env, 0, sizeof(*env));

    if (!req_thinking_mode_valid(req)) {
        send_error(fd, 400,
                   "enable_thinking must be a boolean or null, either at the "
                   "top level or inside chat_template_kwargs");
        return NULL;
    }
    if (template_kwarg_refused(s, fd, req, KWARG_MESSAGES)) return NULL;
    // Muse-Glimmer-1.5 renders an effort level (its "Reasoning strength: N."): output_config.effort, Messages' own
    // spelling, reaches it here; every other family's Messages turn reads none, as before
    int m15_effort = 0;
    if (s->tmpl == TMPL_MUSE15) {
        const char *why = NULL;
        m15_effort = req_template_effort(s->tmpl, req, &why);
        if (m15_effort < 0) {
            send_error(fd, 400, why);
            return NULL;
        }
    }

    jv *msgs = jv_get(req, "messages");
    if (!msgs || msgs->type != J_ARR || msgs->n == 0) {
        send_error(fd, 400, "missing messages");
        return NULL;
    }

    const char **roles = malloc(sizeof(*roles) * (size_t)msgs->n);
    if (!roles) {
        send_error(fd, 500, "out of memory validating messages history");
        return NULL;
    }
    bool role_types_ok = true;
    for (int i = 0; i < msgs->n; i++) {
        jv *msg = msgs->items[i];
        const char *role = msg && msg->type == J_OBJ
            ? jv_str(jv_get(msg, "role"), NULL) : NULL;
        if (!role || (strcmp(role, "user") && strcmp(role, "assistant") &&
                      strcmp(role, "system"))) {
            role_types_ok = false;
            break;
        }
        roles[i] = role;
    }
    if (!role_types_ok) {
        free(roles);
        send_error(fd, 400,
                   "messages[].role must be \"user\", \"assistant\" or "
                   "\"system\"");
        return NULL;
    }
    // Claude Code sends client-harness context as a system turn inside this
    // surface's history. Keep that documented compatibility extension while
    // still checking the surrounding ordinary user/assistant sequence.
    bool roles_ok = template_roles_valid(s->tmpl, roles, msgs->n, true, terr,
                                         sizeof(terr));
    free(roles);
    if (!roles_ok) {
        send_error(fd, 400, terr);
        return NULL;
    }

    jv *tools = anth_tools(jv_get(req, "tools"), terr, sizeof(terr), &oom);
    jv *raw_tools = jv_get(req, "tools");
    if (raw_tools && raw_tools->type != J_NULL && !tools) {
        send_error(fd, oom ? 500 : 400, terr);
        return NULL;
    }
    {
        char why[480];
        if (!template_tools_check(s->tmpl, tools, why, sizeof why)) {
            jv_free(tools);
            send_error(fd, 400, why);
            return NULL;
        }
    }
    jv *choice = anth_tool_choice(jv_get(req, "tool_choice"), terr,
                                  sizeof(terr), &oom);
    jv *raw_choice = jv_get(req, "tool_choice");
    if (raw_choice && raw_choice->type != J_NULL && !choice) {
        jv_free(tools);
        send_error(fd, oom ? 500 : 400, terr);
        return NULL;
    }

    // the same envelope compiler, from the same declarations, as both OpenAI
    // surfaces: this is what makes an Anthropic tool call and a chat tool call
    // the same internal agent action
    // Absent follows Anthropic's own default, parallel use allowed (owner,
    // 2026-10-09, with the OpenAI surfaces; tool_parallel_default); an
    // explicit disable_parallel_tool_use always wins.
    jv *par = raw_choice ? jv_get(raw_choice, "disable_parallel_tool_use") : NULL;
    bool parallel = par && par->type == J_BOOL ? !par->b
                                               : tool_parallel_default(s->tmpl, NULL);
    int rc = tool_envelope_build_ex(tools, choice, NULL, parallel, env, terr,
                                    sizeof(terr));
    if (rc < 0) {
        jv_free(tools);
        jv_free(choice);
        send_error(fd, rc == TOOL_ENVELOPE_OOM ? 500 : 400, terr);
        return NULL;
    }
    *strict = rc == 1;
    // Teach declared tools in the family's model-native declaration syntax --
    // the SAME helper the chat surface uses -- instead of the generic block, so
    // a gemma4 or muse model offered tools here sees the format it was trained
    // on. An envelope borrows the translated declarations for its compiler
    // and receipts, even when its protocol is generic. Keep those alive until
    // run_completion finishes: owns_tools transfers their lifetime to the
    // envelope, while a non-strict path frees them at this function's tail.
    bool native_decl = false;
    const jv *native_tools = tool_decl_native(s->tmpl, *strict,
                                              /*atem_tool_calling=*/true, tools,
                                              env, &native_decl);
    if (env->tools) env->owns_tools = true;

    sbuf ts = {0};
    // the family's own declaration block, as on the other two surfaces
    if (*strict && !native_decl && !tool_envelope_native(env))
        sb_put(&ts, env->system_turn, strlen(env->system_turn));
    else if (!native_decl)
        tools_render_for(s->tmpl, tools, &ts);

    // upper bound on turns: the tool system turn, the system turn, and for
    // each message its own turn plus one per tool_result block it carries
    int cap = 3 + msgs->n;
    for (int i = 0; i < msgs->n; i++) {
        jv *c = jv_get(msgs->items[i], "content");
        if (c && c->type == J_ARR) cap += c->n;
    }
    turnbuf t = { .cm = malloc(sizeof(chat_msg) * (size_t)cap),
                  .owned = malloc(sizeof(char *) * (size_t)cap),
                  .cap = cap, .total = ts.n + 128 };
    if (!t.cm || !t.owned) { t.failed = true; oom = true; }

    bool ok = !t.failed;
    // Neither failed protocol selection nor a partial teaching turn can be served.
    if (env->decl_oom || ts.failed) { oom = true; ok = false; }
    if (ok) {
        char *sys = anth_system_text(jv_get(req, "system"), s->tmpl, terr, sizeof(terr),
                                     &oom);
        if (terr[0] || oom) { free(sys); ok = false; }
        else {
            // the qwen35-family references trim the system text (`|trim`)
            if (sys && template_content_trims(s->tmpl)) py_strip_inplace(sys, strlen(sys));
            // ornith / granite 4.2 fold `system` into the declaration turn
            // (tools_system_fold), as the chat surface folds messages[0]
            if (tools_system_fold(s->tmpl, &ts, sys)) {
                free(sys); sys = NULL;
                if (ts.failed) { oom = true; ok = false; }
            }
            if (ok && ts.n) turn_add_borrowed(&t, "system", ts.s);
            // no `system` and no tool turn: the publisher's default, as on
            // the chat surface
            const char *ds = slot_default_system(s, native_tools != NULL);
            if (ok && !ts.n && !sys && ds) turn_add_borrowed(&t, "system", ds);
            if (ok && sys) {
                turn_add(&t, "system", sys);
                jv *parts = jv_get(req, "system");
                if (!t.failed && s->tmpl == TMPL_QWEN4 && parts && parts->type == J_ARR) {
                    jv *source = q4_turn_source(&t.q4, parts, NULL, NULL, NULL, NULL);
                    if (!source) t.failed = true;
                    else t.cm[t.n - 1].source = source;
                }
            } else free(sys);
        }
    }
    chat_positions pos;
    bool replay = chat_replay_reads_positions(s->tmpl);
    int preserve = replay ? req_preserve_thinking(req) : 0;
    if (ok && preserve < 0) {
        snprintf(terr, sizeof(terr), "preserve_thinking must be a boolean or null");
        ok = false;
    }
    if (ok && replay && !chat_replay_positions(s->tmpl, msgs, API_MESSAGES, preserve, &pos)) {
        oom = true;
        ok = false;
    }
    for (int i = 0; ok && i < msgs->n; i++) {
        jv *msg = msgs->items[i];
        const char *role = jv_str(jv_get(msg, "role"), NULL);
        if (!role || (strcmp(role, "user") && strcmp(role, "assistant") &&
                      strcmp(role, "system"))) {
            snprintf(terr, sizeof(terr),
                     "messages[].role must be \"user\", \"assistant\" or "
                     "\"system\"");
            ok = false;
            break;
        }
        ok = anth_blocks(msgs, i, msg, role, s->tmpl, env->proto == TP_HARMONY,
                         s->m && s->m->vision != NULL,
                         sole_tool_name(tools), replay && !strcmp(role, "assistant") ? &pos : NULL,
                         preserve, &t, terr, sizeof(terr));
    }
    // t.failed is the turn buffer refusing an append: an allocation that did
    // not happen, or the cap the turn count is bounded by. Either way it is the
    // server's fault, not the request's.
    if (ok && t.failed) { oom = true; ok = false; }
    if (ok && t.n == 0) {
        snprintf(terr, sizeof(terr), "no message content");
        ok = false;
    }
    char *prompt = NULL;
    if (ok) {
        // t.total is the opening guess only -- under Harmony the tool
        // namespace it never counted is rendered into the prompt too.
        int athink = messages_thinking_mode(req) | m15_effort |
                     ((s->m && s->m->vision) ? THINK_VISION_OK : 0);
        prompt = render_prompt_state_alloc(s->tmpl, t.cm, t.n, true,
                                           athink,
                                           native_tools, t.total + 256, rs);
        if (!prompt) { oom = true; ok = false; }
    }
    turnbuf_free(&t);
    free(ts.s);
    if (!env->owns_tools) jv_free(tools);
    jv_free(choice);
    if (!ok) {
        tool_envelope_free(env);
        free(prompt);
        // Out of memory is a 5xx and says so. It used to answer 400
        // invalid_request_error, which tells the caller to fix a request that
        // was never wrong -- and the chat and Responses surfaces already
        // answer 500 for the identical failure.
        if (oom) send_error(fd, 500, "out of memory building the prompt");
        else send_error(fd, 400, terr[0] ? terr : "cannot build prompt");
        return NULL;
    }
    return prompt;
}

void handle_messages(slot_t *s, sock_t fd, jv *req) {
    if (s->tmpl == TMPL_INKLING2) {
        send_error(fd, 400, "Inkling structured history is supported on /v1/chat/completions only");
        return;
    }
    // OLMo 3 (R4.50.2): as on /v1/responses, this tool protocol has no place in its template; refused by name
    if (s->tmpl == TMPL_OLMO3 || tmpl_no_tool_protocol(s->tmpl)) {   // OLMo 2 Instruct, Tulu 3: no tool protocol
        jv *tools = jv_get(req, "tools"), *msgs = jv_get(req, "messages");
        bool tooled = tools && tools->type == J_ARR && tools->n > 0;
        for (int i = 0; !tooled && msgs && msgs->type == J_ARR && i < msgs->n; i++) {
            jv *content = jv_get(msgs->items[i], "content");
            for (int k = 0; !tooled && content && content->type == J_ARR && k < content->n; k++) {
                const char *type = jv_str(jv_get(content->items[k], "type"), "");
                tooled = !strcmp(type, "tool_use") || !strcmp(type, "tool_result");
            }
        }
        if (tooled && tmpl_no_tool_protocol(s->tmpl)) {
            char e[192];
            snprintf(e, sizeof e, "the %s chat template has no tool protocol on /v1/messages (tools, tool_use and "
                     "tool_result blocks); it renders tool turns as nothing", template_name(s->tmpl));
            send_error(fd, 400, e);
            return;
        }
        if (tooled) {
            send_error(fd, 400, "the olmo3 chat template has no tool protocol on /v1/messages (tools, tool_use and "
                       "tool_result blocks); it reads messages[].functions and messages[].function_calls as strings "
                       "and an environment role, on /v1/chat/completions");
            return;
        }
    }
    if (anth_reject_unsupported(s, fd, req)) return;
    // max_tokens is required on this surface, unlike the OpenAI ones where it
    // defaults. A caller that forgot it wants a cap, not the server's.
    jv *mt = jv_get(req, "max_tokens");
    if (!mt || mt->type == J_NULL) {
        send_error(fd, 400, "max_tokens is required");
        return;
    }
    tool_envelope env;
    bool strict = false;
    render_state rs;
    char *prompt = messages_prompt(s, fd, req, &env, &strict, &rs);
    if (!prompt) return;
    run_completion(s, fd, prompt, API_MESSAGES, req, strict ? &env : NULL, &rs);
    free(prompt);
    tool_envelope_free(&env);
}

// POST /v1/messages/count_tokens: how many input tokens this exact request
// would have cost. It runs the whole inbound translation and stops before
// generation, so the answer is the prompt the request would really have used.
void handle_count_tokens(slot_t *s, sock_t fd, jv *req) {
    if (anth_reject_unsupported(s, fd, req)) return;
    tool_envelope env;
    bool strict = false;
    render_state rs;
    char *prompt = messages_prompt(s, fd, req, &env, &strict, &rs);
    if (!prompt) return;
    int32_t *toks = NULL;
    int n = tok_encode_fit(s->tok, prompt, true, TOK_PROMPT, 0, &toks);
    free(prompt);
    tool_envelope_free(&env);
    if (n < 0) { free(toks); send_error(fd, 500, "out of memory tokenizing prompt"); return; }
    if (n == 0) { free(toks); send_error(fd, 400, "empty prompt"); return; }
    if (s->m && s->m->vision) {
        runner_vision_embed *mm_embs = NULL;
        int n_mm = 0;
        char mm_err[256] = "";
        if (!runner_vision_extract_json_images(s->m->vision, jv_get(req, "messages"), "http",
                                               &mm_embs, &n_mm, mm_err, sizeof mm_err)) {
            free(toks);
            send_error(fd, 400, mm_err[0] ? mm_err : "invalid image content part");
            return;
        }
        if (n_mm > 0) {
            int32_t *exp_toks = NULL;
            int exp_n = 0;
            runner_mm_turn *mm_t = NULL;
            bool eok = runner_vision_expand_tokens(s->m->vision, s->tok, toks, n,
                                                   mm_embs, n_mm, &exp_toks, &exp_n, &mm_t,
                                                   mm_err, sizeof mm_err);
            for (int k = 0; k < n_mm; k++) runner_vision_embed_free(&mm_embs[k]);
            free(mm_embs);
            runner_mm_turn_free(mm_t);
            free(exp_toks);
            free(toks);
            toks = NULL;
            if (!eok) {
                send_error(fd, 400, mm_err[0] ? mm_err : "failed to expand vision tokens");
                return;
            }
            n = exp_n;
        }
    }
    free(toks);
    sbuf r = {0};
    sb_fmt(&r, "{\"input_tokens\":%d}", n);
    send_built(fd, &r);
    free(r.s);
}
