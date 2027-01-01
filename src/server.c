// HTTP server: OpenAI-compatible API with N parallel inference slots.
//
//   POST /v1/chat/completions   messages, sampling params, stream (SSE),
//                               response_format {"type":"json_object"}
//   POST /v1/completions        raw prompt completion
//   POST /v1/embeddings         L2-normed embeddings, pooled as the GGUF declares
//   POST /v1/rerank             documents ranked by a yes/no relevance choice
//   POST /v1/systemone          a Clef model's typed decisions (Jev/SystemOne)
//   GET  /v1/models             the loaded model
//   GET  /v1/capabilities       registry + feature discovery
//   GET  /health                liveness
//   GET  /metrics               the same counters in Prometheus text format
//   POST /v1/runner/contexts    pin a named prefix; GET lists,
//                               DELETE /v1/runner/contexts/{id} releases;
//                               .../{id}/snapshot writes it to disk
//   GET  /v1/runner/provenance  binary and model digests, the load-time
//                               signature and envelope verdicts, the effective
//                               configuration (provenance.h)
//
// Swap-mode request bodies may carry "keep_alive" (seconds of idle before
// the model unloads; 0 = unload now, negative = keep forever).
//
// Each slot owns a full inference context (KV cache + thread pool); model
// weights are shared between slots through the page cache (mmap).
#include "runner.h"
#include "fpclass.h"
#include "fpenv.h"
#include "json.h"
#include "compat.h"
#include "http.h"
#include "server_int.h"
#include "decide.h"
#include "clef.h"
#include "scheduler.h"
#include "completion.h"
#include "api.h"
#include "server.h"
#include "provenance.h"
#include "respstore.h"
#include "kvsnap.h"
#include "session.h"
#include "envelope.h"
#include "gpu.h"
#include "vision.h"

#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <ctype.h>
#include <limits.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <stdatomic.h>
#ifdef _WIN32
#include <io.h>        // _write: the drain watchdog's note, outside stdio
#else
#include <unistd.h>
#endif




// ---------------------------------------------------------------- routes

// The publisher's fixed default system turn for the model this slot serves,
// or NULL (template_default_system); `tools` is whether the request's tools
// are rendered in the template's own declaration block. Every chat surface asks here, so the
// same system-less conversation is the same prompt through every door.
// server_template_text_override is the conformance renderer's stand-in for
// the model's template text: it drives these handlers with no model loaded.
const char *server_template_text_override;
static const char *slot_template_text(const slot_t *s) {
    const char *t = server_template_text_override;
    if (!t && s->m) t = gguf_get_str(&s->m->gf, "tokenizer.chat_template", NULL);
    return t;
}

const char *slot_default_system(const slot_t *s, bool tools) {
    return template_default_system(s->tmpl, slot_template_text(s), tools);
}

// Declared in api.h, where the reason it exists is written down.
char *render_prompt_alloc(int tmpl, const chat_msg *msgs, int n_msgs,
                          bool add_assistant, int thinking, const jv *tools,
                          size_t hint) {
    return render_prompt_state_alloc(tmpl, msgs, n_msgs, add_assistant,
                                     thinking, tools, hint, NULL);
}

// R10.27: where `prompt`'s generation prompt begins, for a recurrent slot's
// mark (render_state.gen_at). Found by rendering, not by knowing the family:
// the same messages without the generation prompt, and only if those bytes
// are what the prompt starts with. A template that writes its last message
// another way when a reply is to follow gives no boundary (0), and the slot
// marks one token short of the prompt end as it always has. One more render
// of the prompt, on every chat surface alike.
static size_t generation_prompt_at(int tmpl, const chat_msg *msgs, int n_msgs,
                                   int thinking, const jv *tools,
                                   const jv *response_schema, const char *prompt) {
    size_t plen = strlen(prompt), at = 0;
    // A head that does not fit in the prompt's own length is not its prefix.
    // Room beyond it for what a template writes only when no reply follows
    // (render_state.close_len): that closing is dropped before the compare,
    // and may be longer than the generation prompt it stands in for.
    size_t cap = plen + 1 + 64;
    char *head = malloc(cap);
    if (!head) return 0;
    render_state hs;
    size_t n = render_messages_state_rf(tmpl, msgs, n_msgs, false, thinking, tools,
                                        response_schema, head, cap, &hs);
    size_t hn = n == SIZE_MAX || n >= cap ? 0 : strlen(head);
    if (hn && hs.close_len && hs.close_len < hn) hn -= hs.close_len;
    if (hn && hn < plen && !memcmp(head, prompt, hn)) at = hn;
    free(head);
    return at;
}

// R3.62: where the preamble ends (render_state.pre_at), found the same way:
// the leading system messages rendered alone, with the tools, and only if
// those bytes are what the prompt starts with. An agent's preamble is its
// system message and tool list; everything after it changes per session.
static size_t preamble_at(int tmpl, const chat_msg *msgs, int n_msgs,
                          int thinking, const jv *tools,
                          const jv *response_schema, const char *prompt,
                          bool *has_system) {
    int k = 0;
    while (k < n_msgs && msgs[k].role && !strcmp(msgs[k].role, "system")) k++;
    *has_system = k > 0 && k < n_msgs;
    bool has_tools = (tools && tools->type == J_ARR && tools->n > 0) || response_schema != NULL;
    if (!*has_system && !(k == 0 && n_msgs > 0 && has_tools)) return 0;
    return generation_prompt_at(tmpl, msgs, k, thinking, tools, response_schema,
                                prompt);
}

char *render_prompt_state_rf_alloc(int tmpl, const chat_msg *msgs, int n_msgs,
                                   bool add_assistant, int thinking, const jv *tools,
                                   const jv *response_schema, size_t hint,
                                   render_state *st) {
    size_t cap = hint < 512 ? 512 : hint;
    for (;;) {
        char *p = malloc(cap);
        if (!p) return NULL;
        size_t n = render_messages_state_rf(tmpl, msgs, n_msgs, add_assistant,
                                            thinking, tools, response_schema,
                                            p, cap, st);
        if (n == SIZE_MAX) {
            free(p);
            return NULL;
        }
        // Complete iff the render did not fill the buffer. Two independent
        // signals, because one of them lives in a module this call does not
        // own: emit() reports an offset at or past `cap` when snprintf
        // truncated, AND a truncating snprintf always fills to cap-1. A
        // prompt that happens to end one byte short of `cap` is grown once
        // unnecessarily, which costs a render; the reverse mistake costs the
        // user's question.
        if (n < cap && strlen(p) + 1 < cap) {
            if (st && add_assistant) {
                st->gen_at = generation_prompt_at(tmpl, msgs, n_msgs, thinking,
                                                  tools, response_schema, p);
                st->pre_at = preamble_at(tmpl, msgs, n_msgs, thinking, tools,
                                         response_schema, p, &st->pre_sys);
            }
            return p;
        }
        free(p);
        if (cap > SIZE_MAX / 2) return NULL;  // no size can hold it
        size_t want = (n > cap ? n : cap) + 1;
        cap = want > cap * 2 ? want : cap * 2;
    }
}

char *render_prompt_state_alloc(int tmpl, const chat_msg *msgs, int n_msgs,
                                bool add_assistant, int thinking, const jv *tools,
                                size_t hint, render_state *st) {
    return render_prompt_state_rf_alloc(tmpl, msgs, n_msgs, add_assistant,
                                        thinking, tools, NULL, hint, st);
}

// flatten one OpenAI message to plain text: string content passes through, the
// AI-SDK part array joins its text parts, and tool calls render through the
// helpers the three surfaces share, so a replayed call is byte-identical on each
// (test_tool_attribution). NULL with *oom unset: nothing renderable (skipped);
// with *oom set: an allocation failure, which must fail the request.
// An LFM2 assistant turn (chat_template.jinja): the thought as
// `<think>...</think>` when this is a turn that keeps it (TMPL_LFM2: the last
// assistant turn, and only a non-empty thought; TMPL_LFM2_24B: every turn
// after the last user turn, a non-empty thought; TMPL_LFM2_8B: every turn
// after the last user turn, and any `thinking` the turn defines, an empty one
// too); on the others a `</think>` in the content cuts it to what follows the
// last one, trimmed. Then the content and the call list, with a trailing
// `CONTINUE_FINAL_MESSAGE_TAG ` moved after the calls, as the template moves
// it (TMPL_LFM2_8B: only on a turn that carries tool_calls).
static void lfm2_assistant_text(int tmpl, sbuf *b, sbuf *txt, const char *reason,
                                jv *calls, bool keep_thinking) {
    if (keep_thinking && reason && (*reason || tmpl == TMPL_LFM2_8B)) {
        prompt_lit(b, "<think>");
        sb_put(b, reason, strlen(reason));
        prompt_lit(b, "</think>");
    }
    const char *c = txt->s ? txt->s : "";
    size_t n = txt->n;
    if (!keep_thinking) {
        const char *cut = NULL;
        for (const char *p = c; (p = strstr(p, "</think>")); p += 8) cut = p + 8;
        if (cut) {
            n -= (size_t)(cut - c);
            c = cut;
            while (n && isspace((unsigned char)*c)) { c++; n--; }
            while (n && isspace((unsigned char)c[n - 1])) n--;
        }
    }
    static const char cfm[] = "CONTINUE_FINAL_MESSAGE_TAG ";
    bool has_cfm = (tmpl != TMPL_LFM2_8B || calls) && n >= sizeof(cfm) - 1 &&
                   !memcmp(c + n - (sizeof(cfm) - 1), cfm, sizeof(cfm) - 1);
    if (has_cfm) n -= sizeof(cfm) - 1;
    sbuf body = {0};
    sb_put(&body, c, n);
    sb_put(&body, "", 0);
    if (body.failed) b->failed = true;
    else assistant_calls_render(tmpl, body.s, calls, b, NULL);
    free(body.s);
    if (has_cfm) sb_put(b, cfm, sizeof(cfm) - 1);
}

// LFM2.5's thought field (chat_template.jinja: `message.thinking or
// message.reasoning or message.reasoning_content`, kept only when the value
// that wins is a string): the first of the three that Python calls truthy,
// or none when that one is not a string. The 8B's revision reads
// `message.thinking` alone, whenever the turn defines it.
static const char *lfm2_reasoning(jv *msg, int tmpl) {
    if (tmpl == TMPL_LFM2_8B) return jv_str(jv_get(msg, "thinking"), NULL);
    static const char *const key[] = { "thinking", "reasoning", "reasoning_content" };
    for (size_t k = 0; k < sizeof key / sizeof *key; k++) {
        jv *v = jv_get(msg, key[k]);
        bool truthy = v && (v->type == J_BOOL ? v->b
                          : v->type == J_NUM  ? v->num != 0
                          : v->type == J_STR  ? v->str[0] != 0
                          : v->type == J_ARR || v->type == J_OBJ ? v->n > 0
                          : false);
        if (truthy) return v->type == J_STR ? v->str : NULL;
    }
    return NULL;
}

// Use the same text for the last-query check and the message the model sees.
// MiniCPM-V and Qwen3 retain the API's newline between text parts.
static void append_chat_text_parts(sbuf *out, int tmpl, jv *content, bool responses) {
    const bool bare = template_joins_parts_bare(tmpl);
    int parts = 0;
    for (int i = 0; i < content->n; i++) {
        const char *type = jv_str(jv_get(content->items[i], "type"), "");
        const char *text = jv_str(jv_get(content->items[i], "text"), NULL);
        if (!text || (strcmp(type, "text") &&
                      !(responses && (!strcmp(type, "input_text") || !strcmp(type, "output_text"))))) continue;
        if (parts++ && !bare) sb_lit(out, "\n");
        sb_put(out, text, strlen(text));
    }
}

// Qwen3 and Mellum take a string reasoning_content in preference to
// inline reasoning. Otherwise they use the text before the first closing
// tag (after the last opening tag there) and the answer after the last
// closing tag. Both slices borrow the already joined message buffer.
static void qwen3_split(const char **visible, const char **reason, size_t *rn) {
    const char *s = *visible;
    if (*reason || !s) return;
    const char *first = strstr(s, "</think>");
    if (!first) return;
    const char *end = first, *start = s;
    while (end > s && end[-1] == '\n') end--;
    for (const char *p = s; end - p >= 7; p++)
        if (!memcmp(p, "<think>", 7)) start = p + 7;
    while (start < end && *start == '\n') start++;
    *reason = start;
    *rn = (size_t)(end - start);
    const char *after = first + 8, *next;
    while ((next = strstr(after, "</think>"))) after = next + 8;
    while (*after == '\n') after++;
    *visible = after;
}

static char *chat_message_text(jv *msg, int tmpl, bool replay_reason, bool last, bool *oom) {
    jv *content = jv_get(msg, "content");
    const char *role = jv_str(jv_get(msg, "role"), "user");
    const char *reason = tmpl_lfm2(tmpl) ? lfm2_reasoning(msg, tmpl)
                                         : jv_str(jv_get(msg, "reasoning_content"), NULL);
    jv *calls = jv_get(msg, "tool_calls");

    // The shared assembler and result wrapper both take flat text.
    // An assistant turn with no other
    // payload whose content is absent, null or [] reads as "" (R10.35); turns
    // that DO carry tool_calls or reasoning_content keep their existing NULL
    // text path so no previously-accepted conversation changes bytes.
    sbuf txt = {0};
    bool assistant_empty = !strcmp(role, "assistant") &&
        !(calls && calls->type == J_ARR && calls->n > 0) &&
        !(reason && reason[0]) &&
        !(tmpl == TMPL_OLMO3 && jv_str(jv_get(msg, "function_calls"), NULL)) &&
        (!content || content->type == J_NULL ||
         (content->type == J_ARR && content->n == 0));
    if (content && content->type == J_STR) {
        sb_put(&txt, content->str, strlen(content->str));
    } else if (content && content->type == J_ARR) {
        if (assistant_empty) sb_put(&txt, "", 0);
        append_chat_text_parts(&txt, tmpl, content, false);
    } else if (assistant_empty) {
        sb_put(&txt, "", 0);
    }
    // The qwen35-family references trim every message's content and its
    // reasoning_content (`|trim`, python's str.strip()) before they frame it.
    size_t reason_n = reason ? strlen(reason) : 0;
    if (template_content_trims(tmpl)) {
        if (txt.s) txt.n = py_strip_inplace(txt.s, txt.n);
        if (reason) py_strip(&reason, &reason_n);
    }

    const char *visible = txt.s;
    if ((tmpl == TMPL_CHATML_THINK || tmpl == TMPL_MELLUM) && !strcmp(role, "assistant")) {
        if (txt.failed) { free(txt.s); *oom = true; return NULL; }
        qwen3_split(&visible, &reason, &reason_n);
        // The template tests truthiness before stripping newlines. Qwen3
        // also writes an empty block on a trailing assistant turn.
        replay_reason = replay_reason && (reason_n || (tmpl == TMPL_CHATML_THINK && last));
        if (replay_reason) {
            while (reason_n && *reason == '\n') { reason++; reason_n--; }
            while (reason_n && reason[reason_n - 1] == '\n') reason_n--;
            while (visible && *visible == '\n') visible++;
        }
    }

    sbuf b = {0};
    if (tmpl_ornith_like(tmpl) && !strcmp(role, "tool")) {
        // a result is a <tool_response> block in a user turn, not a plain one
        tool_result_wrap(tmpl, txt.s ? txt.s : "", &b);
    } else if ((tmpl == TMPL_MISTRAL || tmpl == TMPL_MISTRAL_NEMO ||
                tmpl == TMPL_MISTRAL_SYS || tmpl == TMPL_MISTRAL_V15 ||
                tmpl == TMPL_KIMI) && !strcmp(role, "tool")) {
        // Mistral's and Kimi's result blocks name the call they answer
        tool_result_wrap_id(tmpl, txt.s ? txt.s : "",
                            jv_str(jv_get(msg, "tool_call_id"), NULL), &b);
    } else {
        // Ornith opens every assistant turn with its (possibly empty) thought
        // block. After the last query, Qwen3 keeps nonempty reasoning and
        // the trailing assistant block. Qwen 3.5 writes every such block,
        // Mellum only a non-empty one, MiniCPM-V 4.7 every turn, with reasoning
        // where selected; the caller selects the turns. Marked (prompt_lit), so
        // `<think>` reaches the model as its control token; the reasoning is not.
        if ((tmpl == TMPL_ORNITH || tmpl_minicpmv(tmpl) ||
             ((tmpl == TMPL_CHATML_THINK || tmpl == TMPL_QWEN38 || tmpl_qwen35(tmpl)) &&
              replay_reason) ||
             (tmpl == TMPL_MELLUM && replay_reason) ||
             (tmpl == TMPL_MINICPM5 && replay_reason)) &&
            !strcmp(role, "assistant")) {
            prompt_lit(&b, "<think>\n");
            if (reason && (replay_reason || !tmpl_minicpmv(tmpl)))
                sb_put(&b, reason, reason_n);
            prompt_lit(&b, "\n</think>\n\n");
        } else if ((tmpl == TMPL_MIMO || tmpl_argkv(tmpl)) &&
                   !strcmp(role, "assistant") && reason && *reason) {
            // MiMo, Spark and flint write `<think>` reasoning `</think>` on
            // an assistant turn, unframed; with no reasoning the renderer
            // writes MiMo's empty pair, Spark's bare `</think>` or nothing
            prompt_lit(&b, "<think>");
            sb_put(&b, reason, reason_n);
            prompt_lit(&b, "</think>");
        } else if (tmpl == TMPL_K2H && !strcmp(role, "assistant")) {
            // K2-Horizon writes a think block on every assistant turn, from
            // the first of these fields that is a string, in its template's
            // order; with none, an empty block (or the one the content
            // carries). The whole body is assembled here, calls included.
            static const struct { const char *field, *tag; } F[] = {
                { "think", "ifm|think" }, { "think_fast", "ifm|think_fast" },
                { "think_faster", "ifm|think_faster" },
                { "reasoning_content", "ifm|think" }, { "reasoning", "ifm|think" } };
            const char *r = NULL, *tag = NULL;
            for (size_t k = 0; k < sizeof F / sizeof *F && !r; k++) {
                jv *v = jv_get(msg, F[k].field);
                if (v && v->type == J_STR) { r = v->str; tag = F[k].tag; }
            }
            k2h_assistant_body(r, tag, txt.s, calls, &b);
            bool failed = b.failed || txt.failed;
            free(txt.s);
            if (failed) { free(b.s); *oom = true; return NULL; }
            return b.s;
        } else if (tmpl == TMPL_MISTRAL_V15 && !strcmp(role, "assistant") &&
                   reason && *reason) {
            prompt_lit(&b, "[THINK]");
            sb_put(&b, reason, reason_n);
            prompt_lit(&b, "[/THINK]");
        } else if (tmpl_granite42_like(tmpl) && !strcmp(role, "assistant") &&
                   reason && reason[strspn(reason, " \t\n\r\f\v")]) {
            // granite 4.2 folds a non-blank reasoning_content in as
            // `<think>\n` reasoning `\n</think>\n` content
            // (chat_template.jinja:77), Nemotron 3.5 as `<think>\n`
            // reasoning `</think>` content; the renderer then seeds or
            // truncates the block by the turn's position.
            prompt_lit(&b, "<think>\n");
            sb_put(&b, reason, reason_n);
            prompt_lit(&b, tmpl == TMPL_NEMOTRON35 ? "</think>" : "\n</think>\n");
        }
        if (tmpl_lfm2(tmpl) && !strcmp(role, "assistant"))
            lfm2_assistant_text(tmpl, &b, &txt, reason, calls, replay_reason);
        else
            assistant_calls_render(tmpl, visible, calls, &b, NULL);
    }
    bool failed = b.failed || txt.failed;
    free(txt.s);
    if (failed) { free(b.s); *oom = true; return NULL; }
    return b.s;
}

// Validate the message envelope before any turn is rendered. Defaults and
// `continue` are unsafe at this boundary: either can make a successful request
// mean a different conversation from the one the caller submitted.
// The room validate_chat_messages' refusals need: the longest is the olmo3 tool-protocol sentence, 207 bytes with the
// widest index (196 of text and an int's 11 digits and sign), the others at most 106; the caller's buffer is this
// size, so none of them is cut, and gcc's -Wformat-truncation checks every snprintf below against it at build time.
// (The unsupported content type echoes the request's own type string, which is cut at the cap if it is longer.)
enum { CHAT_MSG_ERR_CAP = 256 };
static bool validate_chat_messages(const jv *msgs, int tmpl, bool vision_ok,
                                   char *err, size_t err_cap) {
    for (int i = 0; i < msgs->n; i++) {
        jv *msg = msgs->items[i];
        if (!msg || msg->type != J_OBJ) {
            snprintf(err, err_cap, "messages[%d] must be an object", i);
            return false;
        }
        jv *role_v = jv_get(msg, "role");
        if (!role_v || role_v->type != J_STR) {
            snprintf(err, err_cap, "messages[%d].role must be a string", i);
            return false;
        }
        const char *role = role_v->str;
        // OLMo 3 (R4.50.2): its template's own function fields and its environment role, rendered exactly; the OpenAI
        // tool protocol it cannot read is refused by name, never dropped (the template renders an unknown role as
        // nothing) and never translated
        // OLMo 2 Instruct (R4.50.10) and Tulu 3 (R4.50.11): no tool protocol at all; the template renders a tool
        // turn as nothing
        if (tmpl_no_tool_protocol(tmpl) &&
            (!strcmp(role, "tool") || (jv_get(msg, "tool_calls") && jv_get(msg, "tool_calls")->type != J_NULL))) {
            snprintf(err, err_cap, "messages[%d]: the %s chat template has no tool protocol (tool turns, "
                     "tool_calls); it renders them as nothing", i, template_name(tmpl));
            return false;
        }
        if (tmpl == TMPL_OLMO3) {
            if (!strcmp(role, "tool") || (jv_get(msg, "tool_calls") && jv_get(msg, "tool_calls")->type != J_NULL)) {
                snprintf(err, err_cap, "messages[%d]: the olmo3 chat template has no OpenAI tool protocol (tool "
                         "turns, tool_calls); it reads messages[].functions and messages[].function_calls as strings "
                         "and an environment role for results", i);
                return false;
            }
            for (int f = 0; f < 2; f++) {
                const char *key = f ? "function_calls" : "functions";
                jv *fv = jv_get(msg, key);
                if (fv && fv->type != J_NULL && fv->type != J_STR) {
                    snprintf(err, err_cap, "messages[%d].%s must be a string (the olmo3 template writes it as text)",
                             i, key);
                    return false;
                }
            }
        }
        bool olmo3_env = tmpl == TMPL_OLMO3 && !strcmp(role, "environment");
        if (!olmo3_env && strcmp(role, "system") && strcmp(role, "developer") &&
            strcmp(role, "user") && strcmp(role, "assistant") &&
            strcmp(role, "tool")) {
            snprintf(err, err_cap,
                     "messages[%d].role must be system, developer, user, "
                     "assistant or tool", i);
            return false;
        }
        jv *name_v = jv_get(msg, "name");
        if (name_v && name_v->type != J_NULL && name_v->type != J_STR) {
            snprintf(err, err_cap, "messages[%d].name must be a string", i);
            return false;
        }
        jv *call_id_v = jv_get(msg, "tool_call_id");
        if (call_id_v && call_id_v->type != J_NULL &&
            call_id_v->type != J_STR) {
            snprintf(err, err_cap,
                     "messages[%d].tool_call_id must be a string", i);
            return false;
        }
        jv *calls = jv_get(msg, "tool_calls");
        if (calls && calls->type != J_NULL) {
            if (calls->type != J_ARR) {
                snprintf(err, err_cap,
                         "messages[%d].tool_calls must be an array", i);
                return false;
            }
            if (strcmp(role, "assistant")) {
                snprintf(err, err_cap,
                         "messages[%d].tool_calls is valid only on an assistant "
                         "message", i);
                return false;
            }
            for (int k = 0; k < calls->n; k++) {
                jv *call = calls->items[k];
                if (!call || call->type != J_OBJ) {
                    snprintf(err, err_cap,
                             "messages[%d].tool_calls[%d] must be an object",
                             i, k);
                    return false;
                }
                const char *id = jv_str(jv_get(call, "id"), NULL);
                if (!id || !id[0]) {
                    snprintf(err, err_cap,
                             "messages[%d].tool_calls[%d].id must be a "
                             "non-empty string", i, k);
                    return false;
                }
                const char *type = jv_str(jv_get(call, "type"), NULL);
                if (!type || strcmp(type, "function")) {
                    snprintf(err, err_cap,
                             "messages[%d].tool_calls[%d].type must be "
                             "function", i, k);
                    return false;
                }
                jv *fn = jv_get(call, "function");
                if (!fn || fn->type != J_OBJ) {
                    snprintf(err, err_cap,
                             "messages[%d].tool_calls[%d].function must be an "
                             "object", i, k);
                    return false;
                }
                const char *name = jv_str(jv_get(fn, "name"), NULL);
                if (!name || !name[0]) {
                    snprintf(err, err_cap,
                             "messages[%d].tool_calls[%d].function.name must "
                             "be a non-empty string", i, k);
                    return false;
                }
                jv *args = jv_get(fn, "arguments");
                jv *parsed = args && args->type == J_STR
                    ? json_parse(args->str, strlen(args->str)) : NULL;
                bool valid = (parsed && parsed->type == J_OBJ) ||
                    ((tmpl == TMPL_INKLING2 || tmpl == TMPL_MISTRAL_V15) &&
                     args && args->type == J_STR && !args->str[0]) ||
                    (tmpl == TMPL_MISTRAL_V15 && args && args->type == J_OBJ);
                jv_free(parsed);
                if (!valid) {
                    snprintf(err, err_cap,
                             "messages[%d].tool_calls[%d].function.arguments "
                             "must be a string containing a JSON object", i, k);
                    return false;
                }
            }
        }
        jv *reasoning = jv_get(msg, "reasoning_content");
        if (tmpl == TMPL_QWEN4) {
            // Qwen4's encoder (_reasoning_to_text) and template read a string or a list of parts, under
            // reasoning_content or, when that key is absent, reasoning: a string part as itself, a text part
            // (or one with no type) by its text, any other part as its JSON. Anything else is refused here.
            const char *key = reasoning ? "reasoning_content" : "reasoning";
            jv *r = reasoning ? reasoning : jv_get(msg, "reasoning");
            bool ok = !r || r->type == J_NULL || r->type == J_STR || r->type == J_ARR;
            for (int k = 0; ok && r && r->type == J_ARR && k < r->n; k++) {
                jv *part = r->items[k];
                if (part->type == J_STR) continue;
                jv *ty = part->type == J_OBJ ? jv_get(part, "type") : NULL;
                jv *text = part->type == J_OBJ ? jv_get(part, "text") : NULL;
                // a type the encoder compares to None and "text": absent, null or a string, nothing else
                bool text_part = !ty || ty->type == J_NULL || (ty->type == J_STR && !strcmp(ty->str, "text"));
                ok = part->type == J_OBJ && (!ty || ty->type == J_NULL || ty->type == J_STR) &&
                     (!text_part || !text || text->type == J_STR);
            }
            if (!ok) {
                snprintf(err, err_cap, "messages[%d].%s must be a string, or a list of strings and content parts "
                         "(a text part's text a string), for this model", i, key);
                return false;
            }
        } else if (reasoning && reasoning->type != J_NULL && reasoning->type != J_STR) {
            snprintf(err, err_cap,
                     "messages[%d].reasoning_content must be a string", i);
            return false;
        }
        bool is_assistant = !strcmp(role, "assistant");
        jv *content = jv_get(msg, "content");
        bool content_shape = content &&
                             (content->type == J_STR || content->type == J_ARR);
        bool content_absent = !content || content->type == J_NULL;
        if ((!content_shape && !content_absent) ||
            (content_absent && !is_assistant)) {
            snprintf(err, err_cap,
                     "messages[%d].content must be a string or an array", i);
            return false;
        }
        if (content && content->type == J_ARR) {
            if (content->n == 0 && !is_assistant) {
                snprintf(err, err_cap,
                         "messages[%d].content must not be an empty array", i);
                return false;
            }
            for (int k = 0; k < content->n; k++) {
                jv *part = content->items[k];
                const char *type = part && part->type == J_OBJ
                    ? jv_str(jv_get(part, "type"), NULL) : NULL;
                if (!type) {
                    snprintf(err, err_cap,
                             "messages[%d].content[%d] must be a typed object",
                             i, k);
                    return false;
                }
                if (tmpl == TMPL_MISTRAL_V15 && is_assistant && !strcmp(type, "thinking")) {
                    jv *th = jv_get(part, "thinking");
                    if (!th || th->type != J_STR) {
                        snprintf(err, err_cap,
                                 "messages[%d].content[%d].thinking must be a string",
                                 i, k);
                        return false;
                    }
                    continue;
                }
                if (vision_ok && (!strcmp(role, "user") || !strcmp(role, "tool")) &&
                    (!strcmp(type, "image_url") || !strcmp(type, "input_image") || !strcmp(type, "image"))) {
                    continue;
                }
                if (strcmp(type, "text")) {
                    char te[ERR_ECHO_CAP];
                    snprintf(err, err_cap,
                             "messages[%d].content[%d] type %s is unsupported; "
                             "only text is accepted", i, k, err_echo(te, type));
                    return false;
                }
                jv *text = jv_get(part, "text");
                if (!text || text->type != J_STR) {
                    snprintf(err, err_cap,
                             "messages[%d].content[%d].text must be a string",
                             i, k);
                    return false;
                }
            }
        }
    }
    return true;
}

// chat_role for the family the request renders into: `developer` stays a
// role of its own where the family's template writes one
// (tmpl_renders_developer), and is the system slot everywhere else.
static const char *chat_role_for(int tmpl, jv *msg) {
    const char *role = jv_str(jv_get(msg, "role"), "user");
    return !strcmp(role, "developer") && !tmpl_renders_developer(tmpl) ? "system" : role;
}
static const char *chat_role(jv *msg) {
    const char *role = jv_str(jv_get(msg, "role"), "user");
    return !strcmp(role, "developer") ? "system" : role;
}

bool chat_replay_reads_positions(int tmpl) {
    return tmpl_chatml_think(tmpl) || tmpl_qwen35(tmpl) || tmpl == TMPL_QWEN38 || tmpl_lfm2(tmpl) || tmpl == TMPL_QWEN4;
}

// In Messages, a user turn containing only tool results continues the
// preceding query. A text block after the results starts a new user turn.
static bool replay_user(jv *msg, int api) {
    if (api == API_RESPONSES && strcmp(jv_str(jv_get(msg, "type"), "message"), "message")) return false;
    if (strcmp(chat_role(msg), "user")) return false;
    jv *c = jv_get(msg, "content");
    if (api != API_MESSAGES || !c || c->type != J_ARR) return true;
    for (int i = 0; i < c->n; i++)
        if (!strcmp(jv_str(jv_get(c->items[i], "type"), ""), "text")) return true;
    return false;
}

// A user turn carrying a wrapped tool result continues the previous
// query. Qwen3 and Mellum check the exact text. Later Qwen templates
// strip surrounding whitespace first. Return -2 on allocation failure.
static int qwen_last_query(int tmpl, jv *msgs, int api) {
    static const char open_tag[] = "<tool_response>", close_tag[] = "</tool_response>";
    for (int i = msgs->n - 1; i >= 0; i--) {
        if (!replay_user(msgs->items[i], api)) continue;
        jv *c = jv_get(msgs->items[i], "content");
        sbuf b = {0};
        if (c && c->type == J_ARR) {
            append_chat_text_parts(&b, tmpl, c, api == API_RESPONSES);
            if (b.failed) { free(b.s); return -2; }
        }
        const char *t = b.s ? b.s : jv_str(c, "");
        size_t n = b.s ? b.n : strlen(t);
        if (!tmpl_chatml_think(tmpl)) py_strip(&t, &n);
        bool wrapped = n >= sizeof open_tag - 1 && !memcmp(t, open_tag, sizeof open_tag - 1) &&
                       n >= sizeof close_tag - 1 &&
                       !memcmp(t + n - (sizeof close_tag - 1), close_tag, sizeof close_tag - 1);
        free(b.s);
        if (!wrapped) return i;
    }
    return msgs->n - 1;
}

bool chat_replay_positions(int tmpl, jv *msgs, int api, int preserve, chat_positions *p) {
    p->last_user = p->last_assistant = -1;
    if (tmpl == TMPL_LFM2_8B || tmpl == TMPL_LFM2_24B || tmpl == TMPL_QWEN4)
        for (int i = 0; i < msgs->n; i++)
            if (replay_user(msgs->items[i], api)) p->last_user = i;
    if (tmpl == TMPL_LFM2)
        for (int i = 0; i < msgs->n; i++)
            if (!strcmp(chat_role(msgs->items[i]), "assistant") ||
                (api == API_RESPONSES && !strcmp(jv_str(jv_get(msgs->items[i], "type"), ""), "function_call")))
                p->last_assistant = i;
    bool need_query = tmpl_chatml_think(tmpl) || tmpl_qwen35(tmpl) ||
                      (tmpl == TMPL_QWEN38 && preserve == 2);
    p->last_query = need_query ? qwen_last_query(tmpl, msgs, api) : -1;
    return p->last_query != -2;
}

bool chat_replays_thought(int tmpl, int i, const chat_positions *p, int preserve_thinking) {
    // Qwen 3.8 keeps every thought unless told not to, then only those
    // after the last query: an explicit false is not an absent key there
    if (tmpl == TMPL_QWEN4) return !(preserve_thinking == 2 && i < p->last_user);
    if (tmpl == TMPL_QWEN38) return preserve_thinking != 2 || i > p->last_query;
    // Qwen3 checks the effective thought after joining the text parts.
    return (tmpl == TMPL_CHATML_THINK && i > p->last_query) ||
           ((tmpl_qwen35(tmpl) || tmpl == TMPL_MELLUM) && i > p->last_query) ||
           // Qwen 3.6 with preserve_thinking: every turn
           (tmpl == TMPL_QWEN36 && preserve_thinking == 1) ||
           // MiniCPM5, MiMo, Spark and flint write the block on every assistant turn; LFM2 on the last one only,
           // the 8B's and 24B's revisions on those after the last user
           tmpl == TMPL_MINICPM5 || tmpl == TMPL_MIMO || tmpl_argkv(tmpl) ||
           (tmpl == TMPL_LFM2 && i == p->last_assistant) ||
           ((tmpl == TMPL_LFM2_8B || tmpl == TMPL_LFM2_24B) && i > p->last_user) ||
           // LFM2's `preserve_thinking or ...`
           ((tmpl == TMPL_LFM2 || tmpl == TMPL_LFM2_24B) && preserve_thinking == 1);
}

// Kvist publishes the older Muse template, which omits the schema from the
// prompt. The parent ships the same text in its GGUFs but its current
// publisher template includes the schema. Match only the published student
// geometry and revision. An explicit template override keeps its own rules.
// Both handlers have already handed the full schema to the sampler.
const jv *slot_prompt_schema(const slot_t *s, const jv *schema) {
    if (!schema || s->tmpl != TMPL_MUSE || SV.tmpl_override >= 0 || !s->m)
        return schema;
    gguf_file *g = &s->m->gf;
    if (strcmp(gguf_get_str(g, "general.architecture", ""), "muse-glimmer"))
        return schema;
    static const char student_template_sha256[] =
        "cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678";
    static const struct { const char *key; uint32_t value; } student[] = {
        { "muse-glimmer.block_count", 52 }, { "muse-glimmer.embedding_length", 5760 },
        { "muse-glimmer.feed_forward_length", 10240 }, { "muse-glimmer.attention.head_count", 24 },
        { "muse-glimmer.attention.head_count_kv", 2 }, { "muse-glimmer.attention.key_length", 128 },
        { "muse-glimmer.attention.value_length", 128 } };
    for (size_t k = 0; k < sizeof student / sizeof *student; k++)
        if (gguf_get_u32(g, student[k].key, 0) != student[k].value) return schema;
    const char *t = gguf_get_str(g, "tokenizer.chat_template", NULL);
    if (!t) return schema;
    char hex[65];
    envelope_data_sha256(t, strlen(t), hex);
    return strcmp(hex, student_template_sha256) ? schema : NULL;
}

char *chat_replay_assistant(int tmpl, jv *content, jv *calls, char *reason, int i, int n,
                            const chat_positions *pos, int preserve, bool *no_thought, bool *oom) {
    jv role = { .type = J_STR, .str = "assistant" };
    jv thought = { .type = J_STR, .str = reason };
    jv absent = { .type = J_NULL };
    char *keys[] = { "role", "content", "tool_calls", tmpl == TMPL_LFM2_8B ? "thinking" : "reasoning_content" };
    jv *values[] = { &role, content, calls ? calls : &absent, &thought };
    jv turn = { .type = J_OBJ, .keys = keys, .items = values, .n = reason ? 4 : 3 };
    bool replay = chat_replays_thought(tmpl, i, pos, preserve);
    *no_thought = tmpl == TMPL_QWEN38 && !replay;
    return chat_message_text(&turn, tmpl, replay, i == n - 1, oom);
}

// Qwen4 tokenizes each text part and the fields of each call separately.
// Keep those boundaries without serializing and parsing another conversation.
struct q4_turn {
    q4_turn *next;
    jv source, body, thought, absent;
    jv *calls, *fields[4];
    jv *parts[];
};

void q4_turns_free(q4_turn *list) {
    while (list) {
        q4_turn *next = list->next;
        free(list->thought.str);
        jv_free(list->calls);
        free(list);
        list = next;
    }
}

jv *q4_turn_source(q4_turn **list, jv *content, char *flat, jv *calls, jv *call_id, const char *reason) {
    static char *keys[] = { "content", "tool_calls", "tool_call_id", "reasoning_content" };
    int n = content && content->type == J_ARR ? content->n : 0;
    q4_turn *q = calloc(1, sizeof(*q) + (size_t)n * sizeof(jv *));
    if (!q) { jv_free(calls); return NULL; }
    q->next = *list;
    *list = q;
    q->calls = calls;
    q->absent.type = J_NULL;
    q->source = (jv){ .type = J_OBJ, .keys = keys, .items = q->fields, .n = 4 };
    q->fields[0] = &q->body;
    q->fields[1] = calls ? calls : &q->absent;
    q->fields[2] = call_id ? call_id : &q->absent;
    q->fields[3] = reason ? &q->thought : &q->absent;
    if (reason) {
        q->thought.type = J_STR;
        q->thought.str = strdup(reason);
        if (!q->thought.str) return NULL;
    }
    if (content && content->type == J_ARR) {
        q->body = (jv){ .type = J_ARR, .items = q->parts };
        for (int i = 0; i < n; i++) {
            jv *part = content->items[i];
            const char *type = jv_str(jv_get(part, "type"), "");
            if (!strcmp(type, "image") || !strcmp(type, "input_image") || !strcmp(type, "image_url")) {
                q->parts[q->body.n++] = part;
                continue;
            }
            if (strcmp(type, "text") && strcmp(type, "input_text") && strcmp(type, "output_text")) continue;
            jv *text = jv_get(part, "text");
            if (text && text->type == J_STR) q->parts[q->body.n++] = text;
        }
    } else if (content && content->type == J_STR) q->fields[0] = content;
    else q->body = (jv){ .type = J_STR, .str = flat ? flat : "" };
    return &q->source;
}

// The function a tool turn reports for, resolved without inventing one: unlike
// template.c's tool_result_name(), an unmatched tool_call_id never becomes a
// name (Harmony would author `functions.call_1`); unresolved stays unresolved.
// A replayed call may be TEXT (`<|tool_call>call:NAME{...}` from muse and
// gemma4): the k-th result after that turn reports for its k-th spelled call,
// and past the count stays unresolved. The name is strdup'ed into owned[].
static const char *text_spelled_call_name(const jv *msgs, int message_index,
                                          char **owned, int *n_own) {
    int a = -1;
    for (int i = message_index - 1; i >= 0; i--) {
        const char *r = chat_role(msgs->items[i]);
        if (!strcmp(r, "assistant")) { a = i; break; }
        if (strcmp(r, "tool")) return NULL; // any other role breaks the loop
    }
    if (a < 0) return NULL;
    int nth = 0;
    for (int i = a + 1; i < message_index; i++)
        if (!strcmp(chat_role(msgs->items[i]), "tool")) nth++;
    const char *content = jv_str(jv_get(msgs->items[a], "content"), NULL);
    if (!content) return NULL;
    static const char MARK[] = "<|tool_call>call:";
    for (const char *p = strstr(content, MARK); p;
         p = strstr(p, MARK)) {
        p += sizeof(MARK) - 1;
        const char *b = p;
        while (*b && (isalnum((unsigned char)*b) || *b == '_' || *b == '-' ||
                      *b == '.'))
            b++;
        if (*b != '{' || b == p || b - p > 64) continue; // not a call spelling
        if (nth-- > 0) continue;
        char *nm = malloc((size_t)(b - p) + 1);
        if (!nm) return NULL;
        memcpy(nm, p, (size_t)(b - p));
        nm[b - p] = 0;
        owned[(*n_own)++] = nm;
        return nm;
    }
    return NULL;
}

static const char *chat_result_name(const jv *msgs, int message_index,
                                    char **owned, int *n_own) {
    jv *msg = msgs->items[message_index];
    const char *name = jv_str(jv_get(msg, "name"), NULL);
    if (name && name[0]) return name;
    const char *id = jv_str(jv_get(msg, "tool_call_id"), NULL);
    if (id) {
        for (int i = 0; i < message_index; i++) {
            jv *calls = jv_get(msgs->items[i], "tool_calls");
            if (!calls || calls->type != J_ARR) continue;
            for (int k = 0; k < calls->n; k++) {
                const char *candidate =
                    jv_str(jv_get(calls->items[k], "id"), NULL);
                if (!candidate || strcmp(candidate, id)) continue;
                jv *fn = jv_get(calls->items[k], "function");
                const char *fname = jv_str(jv_get(fn, "name"), NULL);
                if (fname && fname[0]) return fname;
            }
        }
    }
    // no name field and no id match: the call may be spelled in the prior
    // assistant turn's TEXT (see text_spelled_call_name)
    return text_spelled_call_name(msgs, message_index, owned, n_own);
}

// Declared in api.h, where the reason it exists is written down. It lived as
// an identical private copy in this file, api_responses.c and api_anthropic.c
// -- one definition each of the same five lines, because the commit that
// introduced it could not add to api.h.
const char *sole_tool_name(const jv *tools) {
    if (!tools || tools->type != J_ARR || tools->n != 1) return NULL;
    jv *fn = jv_get(tools->items[0], "function");
    const char *name = jv_str(jv_get(fn, "name"), NULL);
    return name && name[0] ? name : NULL;
}

// What becomes of a rendered chat prompt: generation (handle_chat), or a
// named context pinned from it (R10.4). One renderer serves both, so a
// context built from messages is byte for byte the prefix a later chat
// request renders from the same messages.
typedef void (*chat_prompt_fn)(slot_t *s, sock_t fd, const char *prompt,
                               jv *req, const tool_envelope *env,
                               const render_state *rs);

bool template_kwarg_refused(slot_t *s, sock_t fd, jv *req, int surface) {
    const char *key = req_template_kwarg_unrendered(s->tmpl, surface, req,
                                                    slot_template_text(s));
    if (!key) return false;
    char msg[256];
    snprintf(msg, sizeof msg, "chat_template_kwargs.%.96s: this model's chat template "
             "reads it and Runner does not render it, so it cannot take effect", key);
    send_error_detail(fd, 400, msg, "chat_template_kwargs", "unsupported_template_kwarg");
    return true;
}

static void handle_chat_render_ex(slot_t *s, sock_t fd, jv *req,
                                  bool add_assistant, bool want_state,
                                  chat_prompt_fn run);

static void handle_chat_render(slot_t *s, sock_t fd, jv *req,
                               bool add_assistant, chat_prompt_fn run) {
    handle_chat_render_ex(s, fd, req, add_assistant, true, run);
}

static void chat_generate(slot_t *s, sock_t fd, const char *prompt, jv *req,
                          const tool_envelope *env, const render_state *rs) {
    run_completion(s, fd, prompt, API_CHAT, req, env, rs);
}

static void handle_chat(slot_t *s, sock_t fd, jv *req) {
    handle_chat_render(s, fd, req, true, chat_generate);
}

static void handle_chat_render_ex(slot_t *s, sock_t fd, jv *req,
                                  bool add_assistant, bool want_state,
                                  chat_prompt_fn run) {
    jv *msgs = jv_get(req, "messages");
    if (!msgs || msgs->type != J_ARR || msgs->n == 0) {
        send_error(fd, 400, "missing messages");
        return;
    }
    const bool vision_ok = s->m && s->m->vision != NULL;
    char merr[CHAT_MSG_ERR_CAP];
    if (!validate_chat_messages(msgs, s->tmpl, vision_ok, merr, sizeof(merr))) {
        send_error(fd, 400, merr);
        return;
    }
    const char **roles = malloc(sizeof(*roles) * (size_t)(unsigned)msgs->n);
    if (!roles) {
        send_error(fd, 500, "out of memory validating chat history");
        return;
    }
    for (int i = 0; i < msgs->n; i++) roles[i] = chat_role_for(s->tmpl, msgs->items[i]);
    bool roles_ok = template_roles_valid(s->tmpl, roles, msgs->n, false, merr,
                                         sizeof(merr));
    free(roles);
    if (!roles_ok) {
        send_error(fd, 400, merr);
        return;
    }
    if (!req_thinking_mode_valid(req)) {
        send_error(fd, 400,
                   "enable_thinking must be a boolean or null, either at the "
                   "top level or inside chat_template_kwargs");
        return;
    }
    if (template_kwarg_refused(s, fd, req, KWARG_CHAT)) return;
    int preserve_thinking = req_preserve_thinking(req);
    if (preserve_thinking < 0) {
        send_error(fd, 400,
                   "preserve_thinking must be a boolean or null, either at the "
                   "top level or inside chat_template_kwargs");
        return;
    }
    // OpenAI "tools" become a leading system turn (template.c owns the syntax).
    //
    // Strict mode compiles them into a discriminated union that constrains
    // sampling, so the model cannot name an undeclared tool or malform its
    // arguments. It applies to streamed requests too: the envelope is
    // demultiplexed as it is generated (tool_stream) rather than parsed
    // afterward, so both paths reach the same call from the same guarantee.
    jv *tools = jv_get(req, "tools");
    // OLMo 3 declares functions in its own field (messages[].functions), so OpenAI tools[] would be dropped by its
    // template: refused by name (R4.50.2)
    if (tmpl_no_tool_protocol(s->tmpl) && tools && tools->type == J_ARR && tools->n > 0) {
        char e[160];
        snprintf(e, sizeof e, "tools: the %s chat template has no tool protocol; it renders tool turns as nothing",
                 template_name(s->tmpl));
        send_error(fd, 400, e);
        return;
    }
    if (s->tmpl == TMPL_OLMO3 && tools && tools->type == J_ARR && tools->n > 0) {
        send_error(fd, 400, "tools: the olmo3 chat template has no OpenAI tool protocol; declare functions as a "
                   "string in messages[].functions (system or user turn) and send calls back in "
                   "messages[].function_calls, results as an environment turn");
        return;
    }
    // What the request owns from here on, released at the one exit below
    // (each refusal carried its own copy of the release, R6.68.43).
    tool_envelope env = {0};
    sbuf ts = {0};
    chat_msg *cm = NULL;
    char **owned = NULL;
    int n_own = 0;
    char *prompt = NULL;
    // Muse-Glimmer-1.5's namespace declarations: render_muse15 writes them as its template does, and the envelope,
    // grammar and parser read the functions they make callable, each named NS.MEMBER
    jv *m15_flat = NULL;
    if (s->tmpl == TMPL_MUSE15) {
        char why[200];
        int error = 0;
        m15_flat = muse15_flatten_tools(tools, why, sizeof why, &error);
        if (error) { send_error(fd, error, why); goto out; }
    }
    jv *env_tools = m15_flat ? m15_flat : tools;
    // parallel_tool_calls is read BEFORE the envelope is built, because it
    // changes the envelope's shape. Silently ignoring a request for several
    // calls would leave the caller expecting calls it never gets.
    // An absent flag follows OpenAI's default, several calls per turn
    // (tool_parallel_default, owner 2026-10-09), except when tool_choice
    // names one function, which OpenAI calls exactly once.
    bool parallel = false;
    if (!request_bool(req, "parallel_tool_calls",
                      tool_parallel_default(s->tmpl, jv_get(req, "tool_choice")),
                      &parallel)) {
        send_error(fd, 400, "parallel_tool_calls must be a boolean");
        goto out;
    }
    bool atem_tool_calling = true;
    if (!request_bool(req, "atem_tool_calling", true, &atem_tool_calling)) {
        send_error(fd, 400, "atem_tool_calling must be a boolean");
        goto out;
    }
    // parallel_tool_calls:true + stream:true used to be refused here: the
    // demultiplexer tracked one call per turn, and downgrading silently
    // would leave the caller expecting calls it never got. tool_stream now
    // loops the {"calls":[...]} array the same way ts_atem already looped
    // native <atem:invoke> blocks -- announcing each call on its own index,
    // closing it, and moving to the next -- so both modes stream several
    // calls in one turn and the refusal is gone.
    char terr[224];
    jv *rf_schema = request_schema(req);
    int rc = tool_envelope_build_ex(env_tools, jv_get(req, "tool_choice"),
                                    rf_schema, parallel, &env,
                                    terr, sizeof(terr));
    if (rc < 0) {
        send_error(fd, rc == TOOL_ENVELOPE_OOM ? 500 : 400, terr);
        goto out;
    }
    // The envelope applies whenever tools are declared and callable. Ornith,
    // Granite 4.2 and Qwen 3.8 used to be excluded here to keep their native
    // XML protocol out of the generic JSON envelope; that also kept them out
    // of the streaming demultiplexer, and every streamed call they made
    // reached the client as prose (2026-09-14 Windows report). tool_decl_native
    // now gives them the XML protocol on the envelope, parse-only by
    // default, so the same parser serves them buffered and streamed.
    bool strict = rc == 1;
    if (!request_bool(req, "conditional_tool_calls", false, &env.conditional)) {
        send_error(fd, 400, "conditional_tool_calls must be a boolean");
        goto out;
    }
    if (env.conditional &&
        (!strict || env.kind != TCH_AUTO ||
         (s->tmpl != TMPL_QWEN4 && s->tmpl != TMPL_QWEN38 && s->tmpl != TMPL_QWEN3_CODER))) {
        send_error(fd, 400, "conditional_tool_calls requires tools with automatic choice "
                            "on qwen4, qwen38 or qwen3-coder");
        goto out;
    }
    // A template that refuses some declarations itself (K2-Horizon's
    // validate_tools) is answered with its reason, not rendered around
    {
        char why[480];
        if (!template_tools_check(s->tmpl, env_tools, why, sizeof why)) {
            send_error(fd, 400, why);
            goto out;
        }
    }
    if (s->tmpl == TMPL_MUSE15) {
        char why[256];
        if (!muse15_messages_check_ex(msgs, vision_ok, why, sizeof why)) {
            send_error(fd, 400, why);
            goto out;
        }
    }
    // With no tools declared or tool_choice none the flag is vacuous and stays
    // tolerated: ordinary OpenAI-shaped traffic sends it anyway.
    // tool_decl_native picks native declarations or the strict envelope's
    // teaching turn (or the generic block), the helper /v1/responses and
    // /v1/messages share, so a declared tool is taught alike on all three.
    bool native_decl = false;
    const jv *native_tools = tool_decl_native(s->tmpl, strict,
                                              atem_tool_calling, env_tools, &env,
                                              &native_decl);
    if (m15_flat && native_tools) native_tools = tools;   // the declarations, namespaces and all, are rendered
    if (env.decl_oom) {
        send_error(fd, 500, "out of memory choosing the tool call syntax");
        goto out;
    }
    bool oom = false;
    // The generic teaching turn belongs to the generic envelope only. A
    // family whose envelope carries a native protocol but renders its
    // declarations outside the template (ornith, granite 4.2) gets its own
    // declaration block from tools_render_for, exactly as it did without an
    // envelope: prompt and parser must agree on the protocol.
    if (strict && !native_decl && !tool_envelope_native(&env))
        sb_put(&ts, env.system_turn, strlen(env.system_turn));
    else if (!native_decl && !is_muse(s->tmpl))
        tools_render_for(s->tmpl, tools, &ts);
    // ornith / granite 4.2 fold the caller's system text into the
    // declaration turn the way their references do (tools_system_fold, the
    // same helper the typed surfaces use); the folded message is then skipped
    bool ornith_merged_system = false;
    if ((tmpl_ornith_like(s->tmpl) || tmpl_granite42_like(s->tmpl)) && ts.n &&
        msgs->n > 0 && !strcmp(chat_role(msgs->items[0]), "system")) {
        char *system = chat_message_text(msgs->items[0], s->tmpl, false, false, &oom);
        tools_system_fold(s->tmpl, &ts, system);
        free(system);
        ornith_merged_system = true;   // an empty system turn folds to nothing
    }
    // The tool turn is content too. A builder that ran out here left `ts`
    // short or empty and the prompt went out without the declarations the
    // caller sent -- the model is then asked to call tools it was never shown.
    if (ts.failed || oom) {
        send_error(fd, 500, "out of memory building chat prompt");
        goto out;
    }
    size_t cm_cap = (size_t)msgs->n + 2;   // + the tool turn, + a default system turn
    // Every family that replays reasoning_content as its own turn needs a
    // slot for it: Harmony (analysis channel) and Muse (the to=self turn,
    // since #121). Counting only Harmony's left Muse one slot short per
    // reasoning turn, a heap overflow the third replayed turn reached (the
    // lab, 2026-09-16: "double free or corruption" on the fourth request of
    // a Muse tool conversation; ASan on the fixture: WRITE past cm at the
    // third).
    if (s->tmpl == TMPL_HARMONY || s->tmpl == TMPL_MUSE) {
        for (int i = 0; i < msgs->n; i++) {
            jv *calls = jv_get(msgs->items[i], "tool_calls");
            if (calls && calls->type == J_ARR) cm_cap += (size_t)calls->n;
            if (jv_str(jv_get(msgs->items[i], "reasoning_content"), NULL))
                cm_cap++;
        }
    }
    cm = malloc(sizeof(chat_msg) * cm_cap);
    // one rendered content per message, plus at most one text-extracted tool
    // name per tool result (text_spelled_call_name strdup's into this array)
    owned = malloc(sizeof(char *) * (size_t)msgs->n * 2);
    // client-controlled size (a 32MB body of tiny messages): a NULL here would
    // be indexed below. Fail the request cleanly instead of crashing.
    if (!cm || !owned) {
        send_error(fd, 500, "out of memory building chat prompt");
        goto out;
    }
    size_t total = ts.n + 64;
    int n_cm = 0;
    if (ts.n)
        cm[n_cm++] = (chat_msg){ .role = "system", .content = ts.s };
    else if (msgs->n > 0 && strcmp(chat_role(msgs->items[0]), "system")) {
        // no system turn from the caller and none from the tools: the
        // publisher's template would write its own, and some write it
        // ahead of their native declarations as well
        const char *ds = slot_default_system(s, native_tools != NULL);
        if (ds) {
            cm[n_cm++] = (chat_msg){ .role = "system", .content = ds };
            total += strlen(ds) + 64;
        }
    }
    chat_positions pos;
    if (!chat_replay_positions(s->tmpl, msgs, API_CHAT, preserve_thinking, &pos)) {
        send_error(fd, 500, "out of memory building chat prompt");
        goto out;
    }
    for (int i = 0; i < msgs->n; i++) {
        if (i == 0 && ornith_merged_system) continue;
        if (s->tmpl == TMPL_INKLING2) {
            const char *original_role = jv_str(jv_get(msgs->items[i], "role"), "");
            if (strcmp(original_role, "system") && strcmp(original_role, "user") &&
                strcmp(original_role, "assistant") && strcmp(original_role, "tool")) {
                send_error(fd, 400, "Unknown message role for Inkling");
                goto out;
            }
        }
        const char *role = chat_role_for(s->tmpl, msgs->items[i]);
        const char *turn_name = NULL;
        if (!strcmp(role, "tool")) {
            turn_name = chat_result_name(msgs, i, owned, &n_own);
            if (!turn_name && s->tmpl != TMPL_INKLING2 && s->tmpl != TMPL_QWEN4)
                turn_name = sole_tool_name(env_tools);
            // A result that matches no prior call cannot be assigned safely
            // when several functions exist. Gemma4 and Muse put the resolved
            // name on the turn header; Harmony authors the turn by it; other
            // families still need the call/result relationship to be honest.
            // Qwen4's encoder names no function on a result and orders a run
            // by tool_call_id where it can: an unattributed result is rendered
            if (!turn_name && s->tmpl != TMPL_INKLING2 && s->tmpl != TMPL_QWEN4) {
                const char *id = jv_str(jv_get(msgs->items[i], "tool_call_id"),
                                        NULL);
                char e[288];
                snprintf(e, sizeof(e),
                         "messages[%d] is a tool result that cannot be "
                         "attributed to a tool: %s%.40s%s. Give it a `name`, "
                         "or a `tool_call_id` matching an earlier assistant "
                         "tool_calls[].id.", i,
                         id ? "no earlier assistant tool_calls[] carries id \""
                            : "it carries neither", id ? id : "",
                         id ? "\"" : " `name` nor `tool_call_id`");
                send_error(fd, 400, e);
                goto out;
            }
        }
        if (s->tmpl == TMPL_INKLING2) {
            cm[n_cm++] = (chat_msg){ .role = role, .content = "", .name = turn_name,
                                    .source = msgs->items[i],
                                    .effort = req_inkling_effort(req) };
            continue;
        }
        if (s->tmpl == TMPL_MISTRAL_V15 || s->tmpl == TMPL_KIMI_K3) {
            cm[n_cm++] = (chat_msg){ .role = role, .content = "", .name = turn_name,
                                    .source = msgs->items[i] };
            continue;
        }
        if (s->tmpl == TMPL_MUSE15) {
            // render_muse15 reads the message itself, as the template does: content parts, reasoning, tool_calls,
            // tool_call_id, recipient, end_turn, timestamps; and the request's current_date, cutoff_date and
            // deferred_render_mode. turn_name is Runner's own resolution of a result no call names.
            jv *kw = jv_get(req, "chat_template_kwargs");
            cm[n_cm++] = (chat_msg){ .role = role, .content = "", .name = turn_name,
                                    .source = msgs->items[i],
                                    .kwargs = kw && kw->type == J_OBJ ? kw : NULL };
            continue;
        }
        if (s->tmpl == TMPL_QWEN4) {
            // the renderer reads the message itself (render_qwen4): content
            // parts, reasoning, tool calls and tool_call_id, as the encoder
            // does. preserve_thinking false clears the reasoning of every
            // assistant turn before the last user turn (none when there is none)
            cm[n_cm++] = (chat_msg){ .role = role, .content = "", .source = msgs->items[i],
                                    .no_thought = !strcmp(role, "assistant") &&
                                                  !chat_replays_thought(s->tmpl, i, &pos, preserve_thinking) };
            continue;
        }
        // OLMo 3's renderer reads the turn's own functions / function_calls off it (render_olmo3)
        const jv *olmo3_source = s->tmpl == TMPL_OLMO3 ? msgs->items[i] : NULL;
        if (s->tmpl == TMPL_MUSE && !strcmp(role, "assistant")) {
            jv *calls = jv_get(msgs->items[i], "tool_calls");
            if (calls && calls->type == J_ARR && calls->n) {
                jv *fn = jv_get(calls->items[0], "function");
                turn_name = jv_str(jv_get(fn, "name"), NULL);
            }
        }
        // Harmony (the analysis channel) and Muse (a `to=self` turn ending
        // <|eom|>) replay reasoning_content as its own turn, as their
        // references do; the renderer spells each family's form
        if ((s->tmpl == TMPL_HARMONY || s->tmpl == TMPL_MUSE) && !strcmp(role, "assistant")) {
            const char *reason = jv_str(
                jv_get(msgs->items[i], "reasoning_content"), NULL);
            if (reason && reason[0]) {
                cm[n_cm++] = (chat_msg){ .role = "assistant",
                                        .content = reason,
                                        .channel = "analysis" };
                total += strlen(reason) + 64;
            }
        }
        // Harmony's answer and calls are separate messages on separate
        // channels; every other family's, Muse's included, is one turn built
        // by message_text below (Muse's call is the atem block, to=NAME)
        if (s->tmpl == TMPL_HARMONY && !strcmp(role, "assistant")) {
            char *visible = chat_message_text(msgs->items[i], s->tmpl, false, false, &oom);
            if (oom) break;
            jv *calls = jv_get(msgs->items[i], "tool_calls");
            bool have_calls = calls && calls->type == J_ARR && calls->n;
            if (visible && visible[0]) {
                owned[n_own++] = visible;
                cm[n_cm++] = (chat_msg){ .role = "assistant",
                                        .content = visible,
                                        .channel = have_calls
                                                   ? "commentary" : NULL };
                total += strlen(visible) + 64;
            } else {
                free(visible);
            }
            if (have_calls) for (int k = 0; k < calls->n; k++) {
                jv *fn = jv_get(calls->items[k], "function");
                const char *name = jv_str(jv_get(fn, "name"), NULL);
                const char *args = jv_str(jv_get(fn, "arguments"), "{}");
                if (!name) continue;
                cm[n_cm++] = (chat_msg){ .role = "assistant",
                                        .content = args, .name = name };
                total += strlen(name) + strlen(args) + 96;
            }
            continue;
        }
        bool replay_reason = chat_replays_thought(s->tmpl, i, &pos, preserve_thinking);
        char *content = chat_message_text(msgs->items[i], s->tmpl, replay_reason,
                                          i == msgs->n - 1, &oom);
        if (oom) break;
        // OLMo 3 writes every turn, an empty one included (and an assistant turn that is only function_calls)
        if (!content && olmo3_source && !(content = strdup(""))) { oom = true; break; }
        if (!content) continue;
        owned[n_own++] = content;
        if (tmpl_ornith_like(s->tmpl) && !strcmp(role, "tool")) role = "user";
        cm[n_cm++] = (chat_msg){
            .role = role, .content = content, .name = turn_name,
            .no_thought = s->tmpl == TMPL_QWEN38 && !replay_reason,
            .source = olmo3_source,
        };
        total += strlen(role) + strlen(content) + 64;
    }
    if (oom || n_cm == 0) {
        if (oom) send_error(fd, 500, "out of memory building chat prompt");
        else     send_error(fd, 400, "no message content");
        goto out;
    }
    // Native templates render the declarations themselves -- muse's JSON
    // block, Harmony's TypeScript namespace -- so their bytes belong in the
    // opening guess. It is only a guess: render_prompt_alloc measures the
    // real size and grows, so an under-count here costs a render pass, not a
    // truncated prompt. native_tools was chosen up front by tool_decl_native.
    sbuf tool_bytes = {0};
    if (native_tools) jv_dump(tools, &tool_bytes);
    total += tool_bytes.n + 4096;
    free(tool_bytes.s);
    int thinking = req_thinking_mode(req);
    int recipients = req_bare_recipients(req);
    if (recipients < 0) {
        send_error(fd, 400, "bare_recipients must be a boolean");
        goto out;
    }
    thinking |= recipients;
    {
        // the families whose template renders an effort, read once for every
        // surface (req_template_effort); a value the template refuses is
        // refused here
        const char *why = NULL;
        int effort = req_template_effort(s->tmpl, req, &why);
        if (effort < 0) {
            send_error(fd, 400, why);
            goto out;
        }
        thinking |= effort;
    }
    if (vision_ok) thinking |= THINK_VISION_OK;
    render_state rs = {0};
    prompt = render_prompt_state_rf_alloc(s->tmpl, cm, n_cm, add_assistant,
                                          thinking, native_tools, slot_prompt_schema(s, rf_schema),
                                          total + 256, want_state ? &rs : NULL);
    if (!prompt) {
        send_error(fd, 500, "out of memory building chat prompt");
        goto out;
    }
    if (env.conditional) {
        // Keep the original declarations in the prompt. The XML reader and
        // grammar need the same resolved types for raw strings such as "123".
        jv *resolved_tools = NULL;
        env.tools = schema_resolve_tool_refs(env.tools, &resolved_tools, terr, sizeof terr);
        env.owns_tools = resolved_tools != NULL;
        if (!env.tools) {
            send_error(fd, schema_err_oom(terr) ? 500 : 400, terr);
            goto out;
        }
    }
    run(s, fd, prompt, req, strict ? &env : NULL, want_state ? &rs : NULL);
out:
    free(prompt);
    for (int i = 0; i < n_own; i++) free(owned[i]);
    free(owned);
    free(cm);
    free(ts.s);
    tool_envelope_free(&env);
    jv_free(m15_flat);
}

// The device turn for everything that is not a completion: a context being
// pinned, a session's prompt, embeddings, rerank, decide. The engine gives the
// turn up between prefill chunks, and a loop over items gives it up between
// them (sched_prefill_yield), as a completion's prefill always has. These held
// it from their first item to their last, so a one-token request on another
// slot waited for a whole batch: 186 s behind 48 embedding inputs on Metal
// (R6.68.54).
static void readout_turn_begin(engine *e) {
    engine_set_prefill_yield(e, sched_prefill_yield, NULL);
    sched_prefill_begin();
    if (e->m && e->m->mm_turn) {
        model_mm_clear(e->m);
        engine_reset(e);
    }
}

static void readout_turn_end(engine *e) {
    sched_prefill_end();
    engine_set_prefill_yield(e, NULL, NULL);
}

// ---- named contexts (R10.4) ---------------------------------------------
//
// POST /v1/runner/contexts {id, prompt} or {id, messages[, tools]} prefills
// the prompt once and pins its KV under `id`; a request carrying
// "context_id": id forks it (completion.c checks it is a prefix first).
// GET lists them, DELETE /v1/runner/contexts/{id} releases one.
static void context_pin_prompt(slot_t *s, sock_t fd, const char *prompt,
                               bool chat, jv *req) {
    const char *id = jv_str(jv_get(req, "id"), "");
    engine *e = &s->e;
    int32_t *toks = NULL;
    int n = tok_encode_fit(s->tok, prompt, true, chat ? TOK_PROMPT : TOK_RAW,
                           0, &toks);
    if (n < 0) { free(toks); send_error(fd, 500, "out of memory tokenizing"); return; }
    if (n < 2 || n >= s->m->n_ctx) {
        free(toks);
        send_error_detail(fd, 400,
                          n >= 2 ? "the context does not fit the context "
                                   "window with room to continue it"
                          : chat ? "these messages render to (almost) "
                                   "nothing on their own in this model's "
                                   "template (some fold the system turn into "
                                   "the first user turn); a context needs at "
                                   "least 2 tokens"
                                 : "a context needs at least 2 tokens",
                          chat ? "messages" : "prompt", "invalid_value");
        return;
    }
    double t0 = now_s();
    readout_turn_begin(e);
    prefix_reuse r = engine_prefix_reuse(e, toks, n);
    // a recurrent model's pin prefills in the shape a completion's prefill takes (engine_feed_prompt, R4.48.22.2),
    // so its fold is the automatic tier's on every backend; the messages and the prompt entry both come here
    float *lg = model_has_recurrent(e->m) ? engine_feed_prompt(e, toks, r.keep, n, -1)
                                          : engine_feed(e, toks + r.keep, n - r.keep);
    int rc = lg ? prefix_context_pin(e, id, toks, n) : PFX_CTX_NOSPACE;
    readout_turn_end(e);
    double secs = now_s() - t0;
    free(toks);
    if (!lg) {
        if (e->fwd_failed)
            send_error_detail(fd, 500, "the context's prefill failed on the device; this instance computes no "
                              "more rows", NULL, "device_failed");
        else
            send_error(fd, 500, "prefill failed (context or memory)");
        return;
    }
    if (rc == PFX_CTX_UNSUPPORTED && s->m->ink2) {
        send_error_detail(fd, 409, "this model cannot fork a pinned prefix: inkling2_loop keeps its K/V and "
                          "convolution histories in its own cache, which named contexts and on-disk stores do "
                          "not carry (automatic in-memory prefix reuse across slots still applies)",
                          NULL, "context_unsupported");
        return;
    }
    if (rc == PFX_CTX_UNSUPPORTED && model_qsa_state_live(s->m)) {
        send_error_detail(fd, 409, "this model cannot fork a pinned prefix: its sparse-attention index "
                          "(Qwen4 at a context past the indexer's budget) lives beside "
                          "the KV rows, which named contexts and on-disk stores do not carry "
                          "(automatic in-memory prefix reuse across slots still applies)",
                          NULL, "context_unsupported");
        return;
    }
    if (rc == PFX_CTX_UNSUPPORTED) {
        send_error_detail(fd, 409, "this model cannot fork a pinned prefix: its "
                          "KV layout has no contiguous prefix (a ring "
                          "cache)", NULL, "context_unsupported");
        return;
    }
    if (rc == PFX_CTX_NOSPACE) {
        send_error_detail(fd, 507, "the prefix-cache budget cannot hold this "
                          "context beside the ones already pinned "
                          "(RUNNER_PREFIX_CACHE_MB, or DELETE a context)",
                          NULL, "context_budget");
        return;
    }
    if (rc < 0) { send_error(fd, 500, "could not pin the context"); return; }
    // the entry's size is the cache's own per-token arithmetic
    size_t bytes = prefix_cache_entry_bytes(s->m, n);
    char body[512];
    int bn = snprintf(body, sizeof body,
                      "{\"object\":\"runner.context\",\"id\":\"%s\","
                      "\"tokens\":%d,\"bytes\":%llu,\"prefill_tokens\":%d,"
                      "\"cached_tokens\":%d,\"seconds\":%.6f}",
                      id, n, (unsigned long long)bytes, n - r.keep, r.keep, secs);
    send_response(fd, 200, "application/json", body, (size_t)bn);
    fprintf(stderr, "[slot %d] context %s: %d tokens pinned (%d prefilled)\n",
            s->id, id, n, n - r.keep);
}

static void context_from_chat(slot_t *s, sock_t fd, const char *prompt,
                              jv *req, const tool_envelope *env,
                              const render_state *rs) {
    (void)env;   // declarations are in the rendered prompt; nothing is parsed
    (void)rs;    // a pinned prefix starts no generation
    context_pin_prompt(s, fd, prompt, true, req);
}

static void send_kvsnap(sock_t fd, bool ok, sbuf *out, const kvsnap_err *err) {
    if (ok && !out->failed) send_response(fd, 200, "application/json", out->s, out->n);
    else if (ok) send_error(fd, 500, "out of memory");
    else send_error_detail(fd, err->status, err->msg, NULL, err->code);
    free(out->s);
}

// R1.12.2: a context loaded from a --kv-snapshots snapshot instead of prefilled
static void context_from_snapshot(slot_t *s, sock_t fd, const char *id,
                                  jv *snap) {
    if (!snap || snap->type != J_STR) {
        send_error_detail(fd, 400, "snapshot must be a string", "snapshot",
                          "invalid_type");
        return;
    }
    sbuf out = {0};
    kvsnap_err err = {0};
    bool ok = kvsnap_load(&s->e, id, snap->str, &out, &err);
    send_kvsnap(fd, ok, &out, &err);
}

// R1.12.1: POST /v1/runner/contexts/{id}/snapshot {name?, receipt?}
// A context id in a URL path may arrive percent-encoded: the TypeScript
// client sends encodeURIComponent(id), which turns the ':' the id grammar
// allows into "%3A", and the raw comparison then found no such context
// (found 2026-10-05). Decode %XX (and only %XX; '+' is a literal here, not a
// space) into a bounded buffer, then validate the DECODED id against the
// same grammar every other door uses.
static bool path_segment_decode(const char *in, char *out, size_t cap) {
    size_t n = 0;
    for (const char *p = in; *p; p++) {
        int c = (unsigned char)*p;
        if (c == '%') {
            int h = hex_digit_value(p[1]), l = p[1] ? hex_digit_value(p[2]) : -1;
            if (h < 0 || l < 0) return false;
            c = h * 16 + l;
            p += 2;
        }
        if (n + 1 >= cap) return false;
        out[n++] = (char)c;
    }
    out[n] = 0;
    return true;
}

static void handle_context_snapshot(slot_t *s, sock_t fd, jv *req,
                                    const char *path) {
    char id[PFX_CTX_NAME_MAX + 1], raw[3 * PFX_CTX_NAME_MAX + 1];
    const char *p = path + sizeof("/v1/runner/contexts/") - 1;
    const char *end = strchr(p, '/');
    size_t n = end ? (size_t)(end - p) : 0;
    if (!end || strcmp(end, "/snapshot") != 0 || n == 0 || n >= sizeof raw) {
        send_error_detail(fd, 400, "not a context id", "id", "invalid_value");
        return;
    }
    memcpy(raw, p, n);
    raw[n] = 0;
    if (!path_segment_decode(raw, id, sizeof id) || !prefix_context_name_ok(id)) {
        send_error_detail(fd, 400, "not a context id", "id", "invalid_value");
        return;
    }
    sbuf out = {0};
    kvsnap_err err = {0};
    bool ok = kvsnap_save(&s->e, id, req, &out, &err);
    send_kvsnap(fd, ok, &out, &err);
}

// ---- session images over HTTP -------------------------------------------
// POST /v1/runner/sessions starts a raw-prompt generation (suspend_after stops
// it and writes its image); .../{id}/resume continues it exactly or forks it
// under another seed; GET and DELETE read and remove one. The id is the image's
// sha256; images live in --sessions DIR, the CLI's own files. A session holds
// the device turn from prefill to last token: the solo loop, so resume is exact.

static int session_text_cb(void *ud, const char *bytes, int n) {
    sb_put((sbuf *)ud, bytes, (size_t)n);
    return 0;
}

static bool session_id_ok(const char *id, size_t n) {
    if (n != 64) return false;
    for (size_t i = 0; i < n; i++)
        if (!((id[i] >= '0' && id[i] <= '9') || (id[i] >= 'a' && id[i] <= 'f')))
            return false;
    return true;
}

static void session_path(char *out, size_t cap, const char *id) {
    snprintf(out, cap, "%s/%s.session", sessions_dir(), id);
}

// Why this slot's model cannot hold a session, or NULL.
static const char *session_unsupported(const model_t *m) {
    // R4.48.57: the one predicate --resume and the image writers ask; a session would hand out an image its own
    // resume refuses
    if (!model_state_resumable(m))
        return ENGINE_STATE_UNRESUMABLE;
    if (model_has_recurrent(m) && m->gpu)
        return "a recurrent model on a device keeps state the host cannot "
               "restore; serve it with --gpu off to use sessions";
    return NULL;
}

// What session_answer built under the device turn, for the caller to write
// after giving it back: a client that stops reading must not hold the turn.
typedef struct {
    const char *why;   // the image failed: a 500 saying so
    const char *code;  // why's error code: session_image_failed when NULL
    sbuf body;         // otherwise the answer; body.failed is out of memory
} session_reply;

static void session_reply_send(sock_t fd, session_reply *a) {
    if (a->why)
        send_error_detail(fd, 500, a->why, NULL, a->code ? a->code : "session_image_failed");
    else if (a->body.failed)
        send_error(fd, 500, "out of memory");
    else
        send_response(fd, 200, "application/json", a->body.s, a->body.n);
    free(a->body.s);
    a->body = (sbuf){0};
}

// The generation from here: run to the stop point or the end, image a
// generation that is still live at a stop point, and build the answer.
static void session_answer(slot_t *s, session_reply *out, float *logits, int n_prompt,
                           int max_new, int stop_at, bool ignore_eos,
                           const char *parent, bool forked) {
    engine *e = &s->e;
    sbuf text = {0};
    const float *last = NULL;
    double t0 = now_s();
    bool live = session_run(e, logits, stop_at, session_text_cb, &text, &last);
    if (e->fwd_failed || e->oom) {
        // the generation stopped on a failed forward: no turn to answer and
        // no image to write (the state past it was never computed)
        bool dev = e->fwd_failed;
        engine_gen_end(e, session_text_cb, &text, NULL);
        engine_reset(e);
        free(text.s);
        out->why = dev ? "a forward failed on the device during generation, and this model "
                         "instance computes no more rows"
                       : "out of memory during generation";
        out->code = dev ? "device_failed" : "out_of_memory";
        return;
    }
    bool suspended = live && stop_at > 0 && e->gen_count < e->gen_max;
    // Read before engine_reset below zeroes them: a suspended session
    // answered tokens:0, generated:0 while its image carried the real
    // counts (found 2026-10-05).
    int tokens_total = e->pos, generated = e->gen_count;
    bool hit_stop = e->hit_stop;
    char id[65] = "";
    const char *why = NULL;
    if (suspended) {
        char msha[65], bsha[65], tmp[1200], final[1200];
        if (!provenance_digests(msha, bsha)) {
            why = "the resident model's digest is not available (the file "
                  "changed on disk since the load?), so no image was written";
        } else {
            snprintf(tmp, sizeof tmp, "%s/.partial-%d-%lld.session",
                     sessions_dir(), s->id, (long long)(t0 * 1e6));
            if (!session_image_write(tmp, e, s->m->path, msha, bsha, last,
                                     n_prompt, max_new, false, ignore_eos,
                                     NULL, id)) {
                why = "the image could not be written (see the server log)";
            } else {
                session_path(final, sizeof final, id);
                if (!plat_replace_file(tmp, final)) {
                    plat_remove(tmp);
                    id[0] = 0;
                    why = "the image could not be installed in --sessions";
                }
            }
        }
        // the slot does not carry a half-finished generation into the next
        // request: its state is in the image
        engine_reset(e);
    } else {
        engine_gen_end(e, session_text_cb, &text, NULL);
    }
    double secs = now_s() - t0;
    if (why) {
        free(text.s);
        out->why = why;
        return;
    }
    sbuf r = {0};
    sb_lit(&r, "{\"object\":\"runner.session\",\"id\":");
    if (id[0]) sb_fmt(&r, "\"%s\"", id); else sb_lit(&r, "null");
    sb_lit(&r, ",\"parent\":");
    if (parent) sb_fmt(&r, "\"%s\"", parent); else sb_lit(&r, "null");
    sb_fmt(&r, ",\"forked\":%s,\"text\":\"", forked ? "true" : "false");
    sb_esc(&r, text.s ? text.s : "", text.n);
    sb_fmt(&r, "\",\"tokens\":%d,\"generated\":%d,\"max_tokens\":%d,"
               "\"finish_reason\":\"%s\",\"seconds\":%.6f}",
           tokens_total, generated, max_new,
           suspended ? "suspended" : hit_stop ? "stop" : "length", secs);
    free(text.s);
    out->body = r;
    if (r.failed) return;
    fprintf(stderr, "[slot %d] session%s%s: %d tokens, %d of %d generated%s\n",
            s->id, parent ? " resume " : " ", parent ? parent : "", tokens_total,
            generated, max_new, id[0] ? ", imaged" : "");
}

static bool session_int(sock_t fd, jv *req, const char *key, int lo, int hi,
                        int *out, bool required) {
    jv *v = jv_get(req, key);
    if (!v || v->type == J_NULL) {
        if (!required) return true;
        char msg[96];
        snprintf(msg, sizeof msg, "%s is required", key);
        send_error_detail(fd, 400, msg, key, "invalid_value");
        return false;
    }
    if (!jv_int_range(v, lo, hi, out)) {
        char msg[128];
        snprintf(msg, sizeof msg, "%s must be an integer in [%d, %d]", key, lo, hi);
        send_error_detail(fd, 400, msg, key, "invalid_value");
        return false;
    }
    return true;
}

// A sampler knob from the request body: absent or null keeps the default;
// anything else must be a finite number inside [lo, hi]. jv_num() took a
// string as the default and a negative temperature as itself, so a session
// could start on an unsamplable setting that a chat request would refuse.
static bool session_float(sock_t fd, jv *req, const char *key, double lo,
                          double hi, float *out) {
    jv *v = jv_get(req, key);
    if (!v || v->type == J_NULL) return true;
    if (!jv_float_range(v, lo, hi, out)) {
        char msg[128];
        snprintf(msg, sizeof msg, "%s must be a number in [%g, %g]", key, lo, hi);
        send_error_detail(fd, 400, msg, key, "invalid_value");
        return false;
    }
    return true;
}

// A seed is a whole number the rng can hold exactly: a double carries 53
// bits, so the range is capped there rather than cast past it. 0 is one: a
// seed is mixed before it seeds the sampler (sampler_seed_state), so it is
// never the xorshift64's fixed point. *given says the request sent one.
static bool session_seed(sock_t fd, jv *req, const char *key, uint64_t *out,
                         bool *given) {
    *given = false;
    jv *v = jv_get(req, key);
    if (!v || v->type == J_NULL) return true;
    if (v->type != J_NUM || v->num < 0 || v->num > 9007199254740991.0 ||
        v->num != (double)(long long)v->num) {
        char msg[128];
        snprintf(msg, sizeof msg, "%s must be a whole number from 0 to 2^53 - 1", key);
        send_error_detail(fd, 400, msg, key, "invalid_value");
        return false;
    }
    *out = (uint64_t)v->num;
    *given = true;
    return true;
}

static void handle_session_start(slot_t *s, sock_t fd, jv *req) {
    engine *e = &s->e;
    const char *no = session_unsupported(s->m);
    if (no) { send_error_detail(fd, 409, no, NULL, "session_unsupported"); return; }
    jv *prompt = jv_get(req, "prompt");
    if (!prompt || prompt->type != J_STR) {
        send_error_detail(fd, 400, "a session starts from a raw prompt "
                          "(\"prompt\", a string)", "prompt", "invalid_value");
        return;
    }
    int max_new = 0, stop_at = 0, top_k = s->smp_base.top_k;
    if (!session_int(fd, req, "max_tokens", 1, s->m->n_ctx, &max_new, true) ||
        !session_int(fd, req, "suspend_after", 1, s->m->n_ctx, &stop_at, false) ||
        !session_int(fd, req, "top_k", 0, 1 << 20, &top_k, false))
        return;
    if (stop_at && stop_at >= max_new) {
        send_error_detail(fd, 400, "suspend_after must stop before max_tokens "
                          "is spent", "suspend_after", "invalid_value");
        return;
    }
    jv *ie = jv_get(req, "ignore_eos");
    if (ie && ie->type != J_NULL && ie->type != J_BOOL) {
        send_error_detail(fd, 400, "ignore_eos must be a boolean", "ignore_eos",
                          "invalid_value");
        return;
    }
    bool ignore_eos = ie && ie->type == J_BOOL && ie->b;
    uint64_t seed = 0;
    bool seed_given;
    s->smp = s->smp_base;
    s->smp.top_k = top_k;
    if (!session_float(fd, req, "temperature", 0.0, 10.0, &s->smp.temp) ||
        !session_float(fd, req, "top_p", 0.0, 1.0, &s->smp.top_p) ||
        !session_float(fd, req, "min_p", 0.0, 1.0, &s->smp.min_p) ||
        !session_float(fd, req, "repeat_penalty", 0.0, 10.0, &s->smp.repeat_penalty) ||
        !session_seed(fd, req, "seed", &seed, &seed_given))
        return;
    if (seed_given) s->smp.rng = sampler_seed_state(seed);   // a caller's seed, mixed
    int32_t *toks = NULL;
    int n = tok_encode_fit(s->tok, prompt->str, true, TOK_RAW, 0, &toks);
    if (n < 0) { free(toks); send_error(fd, 500, "out of memory tokenizing"); return; }
    if (n < 1 || n + max_new > s->m->n_ctx) {
        free(toks);
        send_error_detail(fd, 400, "the prompt and max_tokens do not fit the "
                          "context window", "max_tokens", "context_length_exceeded");
        return;
    }
    sched_prefill_begin();
    engine_request_defaults(e);   // nothing the previous request set survives
    engine_reset(e);
    e->ignore_eos = ignore_eos;
    // the prompt gives the turn up between chunks; the generation that
    // follows holds it, as a speculative request's does
    engine_set_prefill_yield(e, sched_prefill_yield, NULL);
    float *lg = engine_feed(e, toks, n);
    engine_set_prefill_yield(e, NULL, NULL);
    free(toks);
    if (!lg) {
        sched_prefill_end();
        if (e->fwd_failed)
            send_error_detail(fd, 500, "the prompt's forward failed on the device; this instance computes no "
                              "more rows", NULL, "device_failed");
        else
            send_error(fd, 500, "prefill failed (context or memory)");
        return;
    }
    engine_gen_begin(e, max_new);
    session_reply a = {0};
    session_answer(s, &a, lg, n, max_new, stop_at, ignore_eos, NULL, false);
    e->ignore_eos = SV.ignore_eos;   // the server's default again (R10.31), not off
    sched_prefill_end();
    session_reply_send(fd, &a);
}

static void handle_session_resume(slot_t *s, sock_t fd, jv *req,
                                  const char *path) {
    engine *e = &s->e;
    const char *p = path + sizeof("/v1/runner/sessions/") - 1;
    const char *end = strchr(p, '/');
    if (!end || strcmp(end, "/resume") != 0 || !session_id_ok(p, (size_t)(end - p))) {
        send_error_detail(fd, 400, "not a session id", "id", "invalid_value");
        return;
    }
    char id[65], file[1200];
    memcpy(id, p, 64);
    id[64] = 0;
    session_path(file, sizeof file, id);
    FILE *f = plat_fopen(file, "rb");
    if (!f) {
        send_error_detail(fd, 404, "no session of that id", "id", "session_not_found");
        return;
    }
    fclose(f);
    session_image img;
    if (!session_read(file, &img)) {
        send_error_detail(fd, 422, "the session image does not verify (see the "
                          "server log)", "id", "session_corrupt");
        return;
    }
    const session_meta *sm = &img.meta;
    char msha[65], bsha[65];
    const char *why = session_unsupported(s->m);
    int stop_at = 0;
    // A fork's seed is held to the rule a session's own is (session_seed):
    // it only checked for a whole double, so 2^53 and 2^53 + 1 both forked as
    // 2^53 into one image, and a value past 2^63 reached a long long cast it
    // does not fit (2026-10-16 review).
    uint64_t fork_seed = 0;
    bool fork = false;
    if (!session_seed(fd, req, "fork_seed", &fork_seed, &fork)) {
        session_image_free(&img);
        return;
    }
    if (!session_int(fd, req, "suspend_after", 1, sm->max_new, &stop_at, false)) {
        session_image_free(&img);
        return;
    }
    if (!why && (sm->json_mode || sm->schema_sha256[0]))
        why = "the image was generated under a JSON constraint, which a "
              "served session does not rebuild; resume it with the CLI";
    if (!why && !provenance_digests(msha, bsha))
        why = "the resident model's digest is not available";
    if (!why && strcmp(msha, sm->model_sha256) != 0)
        why = "the resident model is not the model the image was made with";
    char keywhy[320];
    if (!why) why = session_key_mismatch(sm, e, keywhy, sizeof keywhy);
    if (!why && (img.n_vocab != s->m->n_vocab ||
                 img.state_n != engine_state_bytes_at(s->m, sm->n_tokens)))
        why = "the image's state does not fit this model";
    if (!why && stop_at && (stop_at <= sm->generated || stop_at >= sm->max_new))
        why = "suspend_after must lie after the image's point and before its "
              "budget is spent";
    if (!why && sm->temp > 0 && sm->rng == 0 && !fork)
        why = "a sampled image without an rng state";
    if (why) {
        session_image_free(&img);
        send_error_detail(fd, 409, why, NULL, "session_mismatch");
        return;
    }
    s->smp = s->smp_base;
    s->smp.temp = sm->temp; s->smp.top_k = sm->top_k; s->smp.top_p = sm->top_p;
    s->smp.min_p = sm->min_p; s->smp.repeat_penalty = sm->repeat_penalty;
    // a greedy image records no rng (it is never drawn from)
    // a fork seed is a caller's seed (mixed); the image's rng is a recorded
    // state (as it is)
    s->smp.rng = fork ? sampler_seed_state(fork_seed)
                      : sm->rng ? sm->rng : 1;
    sched_prefill_begin();
    engine_request_defaults(e);   // the image, not the last request, is the state
    if (!engine_state_load(e, img.tokens, sm->n_tokens, img.state)) {
        sched_prefill_end();
        session_image_free(&img);
        send_error_detail(fd, 409, "this model's KV layout cannot be resumed",
                          NULL, "session_unsupported");
        return;
    }
    session_restore_mark(e, sm);   // R3.60: an older image's rows stay of unknown provenance
    e->ignore_eos = sm->ignore_eos;
    engine_gen_resume(e, sm->max_new, sm->n_prompt, sm->generated);
    float *lg = malloc(sizeof(float) * (size_t)s->m->n_vocab);
    if (!lg) {
        sched_prefill_end();
        session_image_free(&img);
        send_error(fd, 500, "out of memory");
        return;
    }
    memcpy(lg, img.logits, sizeof(float) * (size_t)s->m->n_vocab);
    session_reply a = {0};
    session_answer(s, &a, lg, sm->n_prompt, sm->max_new, stop_at,
                   sm->ignore_eos, id, fork);
    e->ignore_eos = SV.ignore_eos;   // the server's default again (R10.31), not off
    sched_prefill_end();
    session_reply_send(fd, &a);
    free(lg);
    session_image_free(&img);
}

// GET /v1/runner/sessions/{id}: the image's header; DELETE removes it.
static void session_route(sock_t fd, const char *method, const char *path) {
    const char *id = path + sizeof("/v1/runner/sessions/") - 1;
    if (!sessions_dir()) {
        send_error_detail(fd, 404, "sessions are off: start the server with "
                          "--sessions DIR", NULL, "sessions_off");
        return;
    }
    if (!session_id_ok(id, strlen(id))) {
        send_error_detail(fd, 400, "not a session id", "id", "invalid_value");
        return;
    }
    char file[1200];
    session_path(file, sizeof file, id);
    if (!strcmp(method, "DELETE")) {
        if (plat_remove(file) != 0) {
            send_error_detail(fd, 404, "no session of that id", "id",
                              "session_not_found");
            return;
        }
        char body[160];
        int bn = snprintf(body, sizeof body, "{\"object\":\"runner.session\","
                          "\"id\":\"%s\",\"deleted\":true}", id);
        send_response(fd, 200, "application/json", body, (size_t)bn);
        return;
    }
    session_image img;
    FILE *f = plat_fopen(file, "rb");
    if (!f) {
        send_error_detail(fd, 404, "no session of that id", "id", "session_not_found");
        return;
    }
    fclose(f);
    if (!session_read(file, &img)) {
        send_error_detail(fd, 422, "the session image does not verify", "id",
                          "session_corrupt");
        return;
    }
    const session_meta *sm = &img.meta;
    char body[768];
    int bn = snprintf(body, sizeof body,
                      "{\"object\":\"runner.session\",\"id\":\"%s\","
                      "\"model_sha256\":\"%s\",\"tokens\":%d,\"prompt_tokens\":%d,"
                      "\"generated\":%d,\"max_tokens\":%d,\"ctx\":%d,\"kv\":\"%s\","
                      "\"temperature\":%g,\"top_k\":%d,\"top_p\":%g,\"min_p\":%g,"
                      "\"repeat_penalty\":%g,\"ignore_eos\":%s,"
                      "\"binary_sha256\":\"%s\"}",
                      id, sm->model_sha256, sm->n_tokens, sm->n_prompt,
                      sm->generated, sm->max_new, sm->n_ctx, sm->kv_type,
                      (double)sm->temp, sm->top_k, (double)sm->top_p,
                      (double)sm->min_p, (double)sm->repeat_penalty,
                      sm->ignore_eos ? "true" : "false", sm->binary_sha256);
    session_image_free(&img);
    send_response(fd, 200, "application/json", body, (size_t)bn);
}

static void handle_context_create(slot_t *s, sock_t fd, jv *req) {
    const char *id = jv_str(jv_get(req, "id"), NULL);
    if (!id || !prefix_context_name_ok(id)) {
        send_error_detail(fd, 400, "id must be 1 to 64 characters of "
                          "[A-Za-z0-9._:-]", "id", "invalid_value");
        return;
    }
    // R3.62: a context under a preamble snapshot's name could stand in for
    // that snapshot in a receipt
    if (kvsnap_auto_shape(id)) {
        send_error_detail(fd, 400, "\"pre-\" and 32 hex digits names a preamble "
                          "snapshot the server writes itself; choose another id",
                          "id", "invalid_value");
        return;
    }
    jv *prompt = jv_get(req, "prompt");
    jv *msgs = jv_get(req, "messages");
    jv *snap = jv_get(req, "snapshot");
    bool has_p = prompt && prompt->type != J_NULL;
    bool has_m = msgs && msgs->type != J_NULL;
    if (snap && snap->type != J_NULL) {
        if (has_p || has_m) {
            send_error(fd, 400, "a context is a prompt, messages or a snapshot: "
                                "give exactly one");
            return;
        }
        context_from_snapshot(s, fd, id, snap);
        return;
    }
    if (has_p == has_m) {
        send_error(fd, 400, "a context is either a raw prompt (\"prompt\") or "
                            "chat messages (\"messages\", with \"tools\"): "
                            "give exactly one");
        return;
    }
    if (has_p) {
        if (prompt->type != J_STR) {
            send_error_detail(fd, 400, "prompt must be a string", "prompt",
                              "invalid_type");
            return;
        }
        context_pin_prompt(s, fd, prompt->str, false, req);
        return;
    }
    if (runner_vision_json_has_images(jv_get(req, "messages"))) {
        send_error_detail(fd, 400,
                          "named contexts cannot pin multimodal image messages: pinned KV prefixes "
                          "store token ids only, without vision embeddings or M-RoPE position state",
                          "messages", "context_unsupported");
        return;
    }
    // rendered WITHOUT the assistant generation prompt: the context is what
    // a later request's messages start with, not a turn to answer
    handle_chat_render(s, fd, req, false, context_from_chat);
}

static void send_contexts(sock_t fd) {
    prefix_context_info *v = NULL;
    int n = prefix_context_list(&v);
    if (n < 0) { send_error(fd, 500, "out of memory"); return; }
    sbuf r = {0};
    sb_lit(&r, "{\"object\":\"list\",\"data\":[");
    for (int i = 0; i < n; i++)
        sb_fmt(&r, "%s{\"id\":\"%s\",\"tokens\":%d,\"bytes\":%llu,"
                   "\"hits\":%llu,\"age_seconds\":%.3f}",
               i ? "," : "", v[i].name, v[i].tokens,
               (unsigned long long)v[i].bytes,
               (unsigned long long)v[i].hits, v[i].age_s);
    sb_lit(&r, "]}");
    free(v);
    if (r.failed) { free(r.s); send_error(fd, 500, "out of memory"); return; }
    send_response(fd, 200, "application/json", r.s, r.n);
    free(r.s);
}

static void delete_context(sock_t fd, const char *path) {
    char id[PFX_CTX_NAME_MAX + 1];
    if (!path_segment_decode(path + sizeof("/v1/runner/contexts/") - 1,
                             id, sizeof id) ||
        !prefix_context_name_ok(id)) {
        send_error_detail(fd, 400, "not a context id", "id", "invalid_value");
        return;
    }
    if (!prefix_context_release(id)) {
        send_error_detail(fd, 404, "no context of that id", "id",
                          "context_not_found");
        return;
    }
    char body[160];
    int bn = snprintf(body, sizeof body,
                      "{\"object\":\"runner.context\",\"id\":\"%s\","
                      "\"deleted\":true}", id);
    send_response(fd, 200, "application/json", body, (size_t)bn);
}

// ---- the Responses store (R10.6) ---------------------------------------
// GET /v1/responses/{id}, GET /v1/responses/{id}/input_items and
// DELETE /v1/responses/{id}. Bodyless, answered from the accept thread: the
// store has its own lock and holds no model state.
static bool response_id_ok(const char *id, size_t n) {
    if (n == 0 || n > 64) return false;
    for (size_t i = 0; i < n; i++) {
        char c = id[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '_' || c == '-'))
            return false;
    }
    return true;
}

static void stored_response_route(sock_t fd, const char *method,
                                  const char *path) {
    const char *id = path + sizeof("/v1/responses/") - 1;
    const char *slash = strchr(id, '/');
    size_t idn = slash ? (size_t)(slash - id) : strlen(id);
    bool items = slash && !strcmp(slash, "/input_items");
    char key[65];
    if (!response_id_ok(id, idn) || (slash && !items) ||
        (items && strcmp(method, "GET"))) {
        send_error_detail(fd, 404, "no such route", NULL, "not_found");
        return;
    }
    memcpy(key, id, idn);
    key[idn] = 0;
    if (!strcmp(method, "DELETE")) {
        if (!respstore_delete(key)) {
            send_error_detail(fd, 404, "no stored response of that id",
                              "response_id", "response_not_found");
            return;
        }
        char body[160];
        int bn = snprintf(body, sizeof body, "{\"id\":\"%s\",\"object\":"
                          "\"response.deleted\",\"deleted\":true}", key);
        send_response(fd, 200, "application/json", body, (size_t)bn);
        return;
    }
    size_t n = 0;
    char *doc = items ? respstore_input(key, &n) : respstore_body(key, &n);
    if (!doc) {
        send_error_detail(fd, 404, "no stored response of that id (never "
                          "stored, deleted, or expired)", "response_id",
                          "response_not_found");
        return;
    }
    if (items) {
        sbuf r = {0};
        sb_lit(&r, "{\"object\":\"list\",\"data\":");
        sb_put(&r, doc, n);
        sb_lit(&r, "}");
        free(doc);
        if (r.failed) { free(r.s); send_error(fd, 500, "out of memory"); return; }
        send_response(fd, 200, "application/json", r.s, r.n);
        free(r.s);
        return;
    }
    send_response(fd, 200, "application/json", doc, n);
    free(doc);
}

// `prompt` as an array of token ids (OpenAI's completions API accepts it):
// validated here, then decoded to the text the record carries beside the
// ids. run_completion uses the ids exactly as sent (no BOS, no re-tokenizing:
// the receipt's prompt.tokens is what --verify replays). Returns a malloc'd
// text, or NULL with the reason in `why`. A batch (strings or nested
// arrays) is refused, not taken apart.
static char *prompt_ids_text(slot_t *s, const jv *a, char *why, size_t cap) {
    if (a->n == 0) { snprintf(why, cap, "prompt is an empty array"); return NULL; }
    sbuf t = {0};
    for (int i = 0; i < a->n; i++) {
        const jv *v = a->items[i];
        if (v->type != J_NUM) {
            snprintf(why, cap, "prompt must be a string or an array of token "
                     "ids (a batch of prompts is not supported)");
            free(t.s);
            return NULL;
        }
        int id = 0;
        if (!jv_int_range(v, 0, s->tok->n_vocab - 1, &id)) {
            snprintf(why, cap, "prompt[%d] is not a token id of this model "
                     "(an integer in 0..%d)", i, s->tok->n_vocab - 1);
            free(t.s);
            return NULL;
        }
        char buf[512];
        int n = tok_decode(s->tok, id, buf, sizeof buf);
        if (n > 0) sb_put(&t, buf, (size_t)n);
        else if (tok_is_control(s->tok, id) && tok_raw(s->tok, id))
            sb_put(&t, tok_raw(s->tok, id), strlen(tok_raw(s->tok, id)));
    }
    sb_put(&t, "", 0);
    if (t.failed || !t.s) { free(t.s); snprintf(why, cap, "out of memory"); return NULL; }
    return t.s;
}

static void handle_completion(slot_t *s, sock_t fd, jv *req) {
    jv *p = jv_get(req, "prompt");
    if (p && p->type == J_ARR) {
        char why[160];
        char *text = prompt_ids_text(s, p, why, sizeof why);
        if (!text) {
            send_error(fd, !strcmp(why, "out of memory") ? 500 : 400, why);
            return;
        }
        run_completion(s, fd, text, API_TEXT, req, NULL, NULL);
        free(text);
        return;
    }
    const char *prompt = jv_str(p, NULL);
    if (!prompt) { send_error(fd, 400, "missing prompt"); return; }
    run_completion(s, fd, prompt, API_TEXT, req, NULL, NULL);
}

// One byte of the vector as the wire sees it: little-endian float32, spelled
// out rather than memcpy'd wholesale so a big-endian host emits the same bytes.
static unsigned char emb_byte(const float *v, size_t i) {
    uint32_t bits;
    memcpy(&bits, &v[i >> 2], sizeof bits);
    return (unsigned char)(bits >> (8 * (i & 3)));
}

// base64 of that byte stream. Not an optimisation we chose: the OpenAI SDKs
// send `encoding_format: "base64"` by DEFAULT and decode it client-side, so a
// server that only speaks "float" cannot be called by an official client at
// all. Refusing it was a 400 on every SDK embeddings call.
static void sb_emb_b64(sbuf *r, const float *v, int n) {
    static const char T[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t nb = (size_t)n * sizeof(float);
    for (size_t i = 0; i < nb; i += 3) {
        unsigned char b0 = emb_byte(v, i);
        unsigned char b1 = i + 1 < nb ? emb_byte(v, i + 1) : 0;
        unsigned char b2 = i + 2 < nb ? emb_byte(v, i + 2) : 0;
        char q[4];
        q[0] = T[b0 >> 2];
        q[1] = T[((b0 & 0x03) << 4) | (b1 >> 4)];
        q[2] = i + 1 < nb ? T[((b1 & 0x0F) << 2) | (b2 >> 6)] : '=';
        q[3] = i + 2 < nb ? T[b2 & 0x3F] : '=';
        sb_put(r, q, 4);
    }
}

// POST /v1/decide (R13.10): typed decisions, one prefill per state, zero
// sampled tokens. The scorer runs on this slot's engine under the device
// turn like embeddings; the KV is left holding a valid prefix, so a
// following request on the slot rewinds into it like any other.
static bool readout_should_stop(void *ud) {
    return sock_peer_closed(*(sock_t *)ud);
}

static void handle_decide(slot_t *s, sock_t fd, jv *req) {
    sbuf r = {0};
    const char *err = NULL;
    engine_set_stop(&s->e, readout_should_stop, &fd);
    readout_turn_begin(&s->e);
    int st = decide_handle(&s->e, req, SV.model_name, &r, &err);
    readout_turn_end(&s->e);
    engine_set_stop(&s->e, NULL, NULL);
    if (sock_peer_closed(fd)) { free(r.s); return; }
    if (st != 200) {
        free(r.s);
        if (s->e.fwd_failed)
            send_error_detail(fd, 500, err ? err : "decide failed", NULL, "device_failed");
        else
            send_error(fd, st, err ? err : "decide failed");
        return;
    }
    send_built(fd, &r);
    fprintf(stderr, "[slot %d] decide: %d question(s)\n", s->id,
            jv_get(req, "questions") ? jv_get(req, "questions")->n : 0);
    free(r.s);
}

// POST /v1/systemone: a Clef model's typed decisions (Jev/SystemOne body).
// One forward over the encoded record and the joint head on the host; no
// token is sampled. The forward runs from position 0 and overwrites this
// slot's KV, so the engine is reset before the device turn is released and
// the next request on the slot starts clean.
static void handle_systemone(slot_t *s, sock_t fd, jv *req) {
    sbuf r = {0};
    const char *err = NULL;
    readout_turn_begin(&s->e);
    int st = clef_systemone_handle(&s->e, req, &r, &err);
    engine_reset(&s->e);
    s->e.pos = 0;
    readout_turn_end(&s->e);
    if (st != 200) {
        free(r.s);
        send_error(fd, st, err ? err : "systemone failed");
        return;
    }
    send_built(fd, &r);
    jv *q = jv_get(req, "questions");
    fprintf(stderr, "[slot %d] systemone: %d question(s)\n", s->id, q ? q->n : 0);
    free(r.s);
}

static void handle_rerank(slot_t *s, sock_t fd, jv *req) {
    sbuf r = {0};
    const char *err = NULL;
    engine_set_stop(&s->e, readout_should_stop, &fd);
    readout_turn_begin(&s->e);
    int st = rerank_handle(&s->e, req, SV.model_name, s->tmpl, &r, &err);
    readout_turn_end(&s->e);
    engine_set_stop(&s->e, NULL, NULL);
    if (sock_peer_closed(fd)) { free(r.s); return; }
    if (st != 200) {
        free(r.s);
        if (s->e.fwd_failed)
            send_error_detail(fd, 500, err ? err : "rerank failed", NULL, "device_failed");
        else
            send_error(fd, st, err ? err : "rerank failed");
        return;
    }
    send_built(fd, &r);
    fprintf(stderr, "[slot %d] rerank: %d document(s)\n", s->id,
            jv_get(req, "documents") ? jv_get(req, "documents")->n : 0);
    free(r.s);
}

static void handle_embeddings(slot_t *s, sock_t fd, jv *req) {
    jv *input = jv_get(req, "input");
    const char *one = jv_str(input, NULL);
    int n_in = one ? 1 : (input && input->type == J_ARR ? input->n : 0);
    if (n_in == 0) { send_error(fd, 400, "missing input"); return; }

    model_t *m = s->m;
    // inkling2_loop and nemochonk keep their hidden rows inside their own
    // engines: there is no readout to pool, and reading the dense model's
    // rows served whatever they held. Refused by name.
    if (m->ink2 || m->nemochonk || m->kimi) {
        char msg[160];
        snprintf(msg, sizeof msg,
                 "this model (%s) has no embedding readout: "
                 "/v1/embeddings needs a model whose hidden states Runner can pool",
                 m->ink2 ? "inkling2_loop" : (m->nemochonk ? "nemochonk" : "kimi"));
        send_error_detail(fd, 400, msg, "input", "embeddings_unsupported");
        return;
    }
    // The checkpoint says how its vectors are read out. Mean and last are
    // implemented; a model that declares another readout (a CLS token, a
    // reranker's score head) is refused by name rather than mean-pooled into
    // a vector its publisher never defined.
    if (!model_pooling_supported(m)) {
        char msg[160];
        snprintf(msg, sizeof msg,
                 "this model declares %s pooling (%s.pooling_type = %u); "
                 "/v1/embeddings implements mean and last",
                 model_pooling_name(m->pooling_type),
                 m->arch, (unsigned)m->pooling_type);
        send_error(fd, 400, msg);
        return;
    }
    jv *encoding = jv_get(req, "encoding_format");
    bool b64 = false;
    if (!absent(encoding)) {
        if (encoding->type != J_STR) {
            send_error(fd, 400, "encoding_format must be float or base64");
            return;
        }
        if (strcmp(encoding->str, "base64") == 0) b64 = true;
        else if (strcmp(encoding->str, "float") != 0) {
            send_error(fd, 400, "encoding_format must be float or base64");
            return;
        }
    }
    jv *dimensions = jv_get(req, "dimensions");
    if (!absent(dimensions) &&
        (dimensions->type != J_NUM || !fp_isfinite(dimensions->num) ||
         dimensions->num != m->n_embd)) {
        send_error(fd, 400, "dimensions must equal the model embedding size");
        return;
    }
    float *emb = malloc(sizeof(float) * m->n_embd);
    if (!emb) { send_error(fd, 500, "out of memory"); return; }  // RNS-3
    sbuf r = {0};
    sb_lit(&r, "{\"object\":\"list\",\"data\":[");
    int total = 0;
    bool ok = true;
    // RNS-1: an error must be reported to the client only AFTER the device turn
    // is released. send_error() does a blocking socket write bounded by the 30s
    // SO_SNDTIMEO; doing it under dev_mu would stall decode_worker — and thereby
    // every other in-flight generation — behind one slow/dead embeddings client.
    // So the loop records (err_code, err_msg) and breaks; the send happens below,
    // off-lock, mirroring run_completion.
    int err_code = 0;
    const char *err_msg = NULL;
    char err_buf[128];
    // model_embed launches kernels and engine_reset touches this slot's KV —
    // the same device work every other handler serializes under dev_mu. Take the
    // device turn so an embeddings request cannot launch while decode_worker is
    // capturing a CUDA graph (hazard at dev_mu, ~line 596). Every exit from the
    // loop below is a break, so the single readout_turn_end() after the loop
    // always runs — the lock is never left held.
    readout_turn_begin(&s->e);
    for (int k = 0; k < n_in && ok; k++) {
        if (k) sched_prefill_yield(NULL);   // one input a turn
        if (sock_peer_closed(fd)) { ok = false; break; }
        const char *txt = one ? one : jv_str(input->items[k], NULL);
        if (!txt) { err_code = 400; err_msg = "input must be strings"; ok = false; break; }
        // an embedding input has no template: every byte is the caller's
        // text, and a control token spelled in it is those characters
        int32_t *toks = NULL;
        int n = tok_encode_fit(s->tok, txt, true, TOK_TEXT, 1, &toks);
        if (n < 0) {
            free(toks);
            err_code = 500; err_msg = "out of memory tokenizing input";
            ok = false;
            break;
        }
        // an embedding model's tokenizer that appends its end token does so
        // here too: last-token pooling reads out exactly that position
        if (s->tok->add_eos && s->tok->eos_id >= 0 && n > 0)
            toks[n++] = s->tok->eos_id;
        if (n == 0 || !model_embed(m, toks, n, emb, readout_should_stop, &fd)) {
            free(toks);
            err_code = 400;
            if (n == 0) err_msg = "empty input";
            else if (n > m->n_ctx) {
                snprintf(err_buf, sizeof err_buf,
                         "input exceeds context window (%d tokens; the context holds %d)",
                         n, m->n_ctx);
                err_msg = err_buf;
            } else {
                err_msg = "input exceeds context window";
            }
            ok = false;
            break;
        }
        free(toks);
        // A forward that went non-finite (an overflowed activation, a failed
        // kernel, a NaN in the weights) has no embedding to give. JSON has no
        // nan or inf, which is what %g writes for them, and base64 would hand
        // the client the bytes with nothing to tell them by: an error, read
        // by the client, in both encodings.
        bool finite = true;
        for (int j = 0; j < m->n_embd && finite; j++) finite = fp_isfinite(emb[j]);
        if (!finite) {
            err_code = 500;
            err_msg = "the model produced a non-finite embedding for this input";
            ok = false;
            break;
        }
        total += n;
        sb_fmt(&r, "%s{\"object\":\"embedding\",\"index\":%d,\"embedding\":",
               k ? "," : "", k);
        if (b64) {
            sb_lit(&r, "\"");
            sb_emb_b64(&r, emb, m->n_embd);
            sb_lit(&r, "\"");
        } else {
            // nine significant digits: the fewest that read every float32
            // back exactly, so this list and the base64 bytes are one vector
            sb_lit(&r, "[");
            for (int j = 0; j < m->n_embd; j++)
                sb_fmt(&r, "%s%.9g", j ? "," : "", (double)emb[j]);
            sb_lit(&r, "]");
        }
        sb_lit(&r, "}");
    }
    // model_embed overwrote this slot's KV cache — invalidate the prefix cache
    engine_reset(&s->e);
    s->e.pos = 0;
    readout_turn_end(&s->e);
    if (sock_peer_closed(fd)) {
        // The partial vector/response is discarded after releasing the turn.
    } else if (!ok) {
        // deferred from the loop — sent here, off the device lock (RNS-1)
        send_error(fd, err_code, err_msg);
    } else {
        sb_lit(&r, "],\"model\":\"");
        sb_esc(&r, SV.model_name, strlen(SV.model_name));
        sb_fmt(&r, "\",\"usage\":{\"prompt_tokens\":%d,\"total_tokens\":%d}}",
               total, total);
        send_built(fd, &r);
        fprintf(stderr, "[slot %d] embeddings: %d input(s), %d tok\n",
                s->id, n_in, total);
    }
    free(r.s);
    free(emb);
}

// ---------------------------------------------------------------- http

// The build that answers, on /health and /v1/capabilities: the --version
// string, so a supervisor can name the build in its own records and refuse one
// below its floor without inferring it from the feature set. A T3 build also
// names its flavor, as its receipts do; the default build writes none.
// R6.85: and its math ("portable" or "libc", runner.h), so a Windows build and
// its PORTABLE_MATH=0 opt-out answer differently.
#ifdef RUNNER_T3_BUILD
#define BUILD_JSON "\"version\":\"" RUNNER_VERSION "\",\"build_flavor\":\"t3\",\"math\":\"" RUNNER_BUILD_MATH "\""
#else
#define BUILD_JSON "\"version\":\"" RUNNER_VERSION "\",\"math\":\"" RUNNER_BUILD_MATH "\""
#endif

// /health and /v1/models read only startup-immutable strings plus an atomic
// resident snapshot, so they are safe to answer from the accept thread with no lock
// Cancel a request by id: a request takes its ids when it starts (its response
// id and the client's X-Request-Id, which a buffered client knows first). They
// stay out of /health: anything on loopback reads it, and a listed response id
// would name a stored response.
static pthread_mutex_t rq_ids_mu = PTHREAD_MUTEX_INITIALIZER;

// What a cancel waits on: one per cancelled request, made by its first cancel
// and shared by later ones, held by the slot until the request ends and by each
// waiter until it answers, all under rq_ids_mu. The end is recorded here with
// the request's own count, never read back from a slot the next request reuses.
typedef struct cancel_ticket {
    int  refs;
    bool done;
    int  generated;
} cancel_ticket;

static void ticket_drop_locked(cancel_ticket *t) {
    if (t && --t->refs == 0) free(t);
}

// Takes the slot's ids for a new request, under rq_ids_mu: false when another
// active request holds the same X-Request-Id, and then nothing is taken.
static bool request_take_ids(slot_t *s, const char *response_id) {
    for (int i = 0; s->cid_next[0] && SV.slots && i < SV.n_slots; i++) {
        slot_t *o = &SV.slots[i];
        if (o != s && o->rq_live && !strcmp(o->rq_cid, s->cid_next)) return false;
    }
    snprintf(s->rq_id, sizeof s->rq_id, "%s", response_id);
    snprintf(s->rq_cid, sizeof s->rq_cid, "%s", s->cid_next);
    atomic_store(&s->rq_cancel, 0);
    atomic_store(&s->rq_gen, 0);
    atomic_store(&SV.load_owner_cancelled, 0);
    s->rq_ticket = NULL;   // the previous request's end released its own
    s->rq_live = true;
    return true;
}

bool server_request_begin(slot_t *s, const char *response_id) {
    pthread_mutex_lock(&rq_ids_mu);
    bool ok = true;
    // Claimed before the swap (R10.12.3.3): the request is the same one, so
    // only its response id is new. Its cancel flag and sequence stay as they
    // are: a cancel that came during the load is still owed its answer.
    if (s->rq_live) snprintf(s->rq_id, sizeof s->rq_id, "%s", response_id);
    else ok = request_take_ids(s, response_id);
    pthread_mutex_unlock(&rq_ids_mu);
    return ok;
}

bool server_request_claim(slot_t *s, bool loading) {
    pthread_mutex_lock(&rq_ids_mu);
    bool ok = request_take_ids(s, "");
    if (ok && loading) atomic_store(&s->rq_phase, 3);
    pthread_mutex_unlock(&rq_ids_mu);
    return ok;
}


void server_request_end(slot_t *s) {
    pthread_mutex_lock(&rq_ids_mu);
    if (s->rq_live) {
        s->rq_live = false;
        atomic_store(&SV.load_owner_cancelled, 0);
        if (s->rq_ticket) {
            // the end of the cancelled request, as its waiters will report it
            s->rq_ticket->done = true;
            s->rq_ticket->generated = atomic_load(&s->rq_gen);
            ticket_drop_locked(s->rq_ticket);
            s->rq_ticket = NULL;
        }
    }
    s->rq_id[0] = s->rq_cid[0] = 0;
    pthread_mutex_unlock(&rq_ids_mu);
}

#define CANCEL_PREFIX "/v1/runner/requests/"
#define CANCEL_SUFFIX "/cancel"

// The id a cancel path names, or false when the path is not a cancel.
static bool cancel_path_id(const char *path, char id[65]) {
    size_t pn = sizeof CANCEL_PREFIX - 1, sn = sizeof CANCEL_SUFFIX - 1, n = strlen(path);
    if (n <= pn + sn || strncmp(path, CANCEL_PREFIX, pn) ||
        strcmp(path + n - sn, CANCEL_SUFFIX))
        return false;
    size_t idn = n - pn - sn;
    if (!request_id_valid(path + pn, idn)) { id[0] = 0; return true; }
    memcpy(id, path + pn, idn);
    id[idn] = 0;
    return true;
}

typedef struct cancel_wait {
    struct cancel_wait *next;      // the answering thread's queue, under rq_ids_mu
    sock_t         fd;
    cancel_ticket *t;   // the waiter's reference; it never reads the slot
    int            phase;
    double         until;          // when the cancel answers 504
    bool           done;           // read from the ticket when it is answered
    int            generated;
    char           id[65], rid[48];
} cancel_wait;

// How long a cancel waits for its request to stop: the request checks at
// every decode step and between prefill chunks, so this bounds a stalled
// step, not an ordinary one.
#define CANCEL_WAIT_S 30.0

// One long-lived thread answers every cancel that waits, from a queue under
// rq_ids_mu: a detached thread per cancel keeps its HANDLE under winpthreads.
// Started by the first waiting cancel, joined before the slots are freed once
// every queued cancel is answered: 200 if its request ended, 503 if it never did.
static cancel_wait *cancel_queue;
static pthread_t    cancel_thread;
static bool         cancel_thread_on, cancel_thread_stop;

static void cancel_reply(cancel_wait *w, bool stopping) {
    if (!w->done && stopping) {
        // the slot workers are joined by now: a request that has not ended
        // never will, and the server is going away
        send_error(w->fd, 503, "server shutting down: the cancelled request did not report its end");
        return;
    }
    if (!w->done) {
        send_error_detail(w->fd, 504, w->phase == 3
                          ? "the request's model load is still running; a cancel "
                            "does not stop a load, and the request ends, before "
                            "its prompt, when the load is done"
                          : "the request has not stopped yet; it stops at its "
                            "next step", NULL, "cancel_pending");
        return;
    }
    // a request cancelled while its model loaded has no response id yet
    char rid[52] = "null";
    if (w->rid[0]) snprintf(rid, sizeof rid, "\"%s\"", w->rid);
    char b[256];
    int n = snprintf(b, sizeof b, "{\"id\":\"%s\",\"request_id\":%s,"
                     "\"cancelled\":true,\"phase\":\"%s\",\"generated\":%d}",
                     w->id, rid,
                     w->phase == 3 ? "loading" : w->phase == 2 ? "generate"
                     : w->phase == 1 ? "prefill" : "starting",
                     w->generated);
    send_response(w->fd, 200, "application/json", b, (size_t)n);
}

// Takes the ticket's outcome into w and gives the ticket back; rq_ids_mu held.
static void cancel_settle_locked(cancel_wait *w) {
    w->done = w->t->done;
    w->generated = w->t->generated;
    ticket_drop_locked(w->t);
    w->t = NULL;
}

// A cancel answered where it arrived (no answering thread): it waits here.
static void cancel_answer(cancel_wait *w) {
    double until = now_s() + CANCEL_WAIT_S;
    for (;;) {
        pthread_mutex_lock(&rq_ids_mu);
        bool done = w->t->done;
        pthread_mutex_unlock(&rq_ids_mu);
        if (done || now_s() >= until || atomic_load(&SV.shutdown)) break;
        plat_sleep_ms(5);
    }
    pthread_mutex_lock(&rq_ids_mu);
    cancel_settle_locked(w);
    pthread_mutex_unlock(&rq_ids_mu);
    cancel_reply(w, atomic_load(&SV.shutdown));
}

static void *cancel_thread_main(void *arg) {
    (void)arg;
    for (;;) {
#ifdef RUNNER_TEST_CANCEL_WAIT
        // the race test holds the answering here while a cancel is queued
        pthread_mutex_lock(&rq_ids_mu);
        bool queued = cancel_queue != NULL;
        pthread_mutex_unlock(&rq_ids_mu);
        if (queued) {
            extern void runner_test_cancel_wait(void);
            runner_test_cancel_wait();
        }
#endif
        cancel_wait *ready = NULL;
        pthread_mutex_lock(&rq_ids_mu);
        bool stopping = atomic_load(&SV.shutdown);
        double now = now_s();
        for (cancel_wait **pp = &cancel_queue; *pp; ) {
            cancel_wait *w = *pp;
            if (w->t->done || now >= w->until || stopping) {
                *pp = w->next;
                cancel_settle_locked(w);
                w->next = ready;
                ready = w;
            } else {
                pp = &w->next;
            }
        }
        bool leave = cancel_thread_stop && !cancel_queue;
        pthread_mutex_unlock(&rq_ids_mu);
        while (ready) {
            cancel_wait *w = ready;
            ready = w->next;
            cancel_reply(w, stopping);
            sock_close(w->fd);
            free(w);
        }
        if (leave) return NULL;
        plat_sleep_ms(5);
    }
}

// Answer a cancel. True when the reply (or the wait for it) was taken over by
// a thread that also closes fd; false when it was sent here.
static bool handle_cancel(sock_t fd, const char *path, bool may_detach) {
    char id[65];
    cancel_path_id(path, id);
    cancel_wait *w = calloc(1, sizeof *w);
    if (!w) { send_error(fd, 500, "cannot allocate the cancel"); return false; }
    bool found = false, oom = false;
    pthread_mutex_lock(&rq_ids_mu);
    for (int i = 0; id[0] && SV.slots && i < SV.n_slots; i++) {
        slot_t *o = &SV.slots[i];
        if (o->rq_live && (!strcmp(o->rq_id, id) || (o->rq_cid[0] && !strcmp(o->rq_cid, id)))) {
            found = true;
            // the first cancel of a request makes its ticket, with the slot's reference
            cancel_ticket *t = o->rq_ticket;
            if (!t && (t = calloc(1, sizeof *t))) {
                t->refs = 1;
                o->rq_ticket = t;
            }
            if (!t) { oom = true; break; }
            t->refs++;
            w->t = t;
            atomic_store(&o->rq_cancel, 1);
            // a request still loading its model: the registry's wait reads this
            if (atomic_load(&o->rq_phase) == 3) atomic_store(&SV.load_owner_cancelled, 1);
            w->phase = atomic_load(&o->rq_phase);
            snprintf(w->rid, sizeof w->rid, "%s", o->rq_id);
            break;
        }
    }
    pthread_mutex_unlock(&rq_ids_mu);
    if (oom) {
        free(w);
        send_error(fd, 500, "cannot allocate the cancel");
        return false;
    }
    if (!found) {
        free(w);
        send_error_detail(fd, 404, "no active request has this id (it finished, "
                          "was never seen, or is still queued for a slot)",
                          NULL, "request_not_found");
        return false;
    }
    w->fd = fd;
    snprintf(w->id, sizeof w->id, "%s", id);
    if (may_detach) {
        // queued for the answering thread, started (joinable) by the first
        // cancel that waits; a stop already under way answers here instead
        w->until = now_s() + CANCEL_WAIT_S;
        pthread_mutex_lock(&rq_ids_mu);
        if (!cancel_thread_on && !cancel_thread_stop)
            cancel_thread_on = pthread_create(&cancel_thread, NULL, cancel_thread_main, NULL) == 0;
        bool queued = cancel_thread_on && !cancel_thread_stop;
        if (queued) {
            w->next = cancel_queue;
            cancel_queue = w;
        }
        pthread_mutex_unlock(&rq_ids_mu);
        if (queued) return true;
    }
    cancel_answer(w);
    free(w);
    return false;
}

static void send_health(sock_t fd) {
    char b[2432];
    int n, res = resident_load();
    // Inference requests in flight. "A model is loaded" and "the model is
    // working" look identical from outside the process, and a controller needs
    // to tell them apart. This is the count the server
    // already keeps for swap and unload decisions, so reading it costs an
    // atomic load and adds nothing to the request path. /health is not itself
    // counted (the increment at dispatch covers the inference routes only), so
    // a poller never sees its own request here.
    int active = atomic_load(&SV.active_requests);
    // Process cost and cumulative work, for a supervisor budgeting several
    // runners. RSS is the process total -- weights, KV cache, activations and
    // allocator overhead -- which is the number a machine is sized against and
    // which no mapping-level measure accounts for. The token and second totals
    // are monotonic so a dashboard can difference them over its own window.
    work_totals wt;
    server_work_totals(&wt);
    // How much of that work was batched. The scheduler already counts its
    // microbatch steps and the sequences cut into them; batch_sequences over
    // batch_steps is the mean batch size, and it is the only wire-visible
    // answer to whether continuous batching is earning its decode thread on
    // this box. Reported as the same kind of raw monotonic pair as the token
    // totals, for the same reason: the averaging window belongs to whoever is
    // asking. Both stay 0 on a server that never started the scheduler.
    unsigned long long bs = 0, bq = 0, bsf = 0;
    sched_batch_totals(&bs, &bq, &bsf);
    // The two readings come from different kernel counters on Linux (statm
    // for current, ru_maxrss for peak) whose split-RSS accounting can lag
    // each other, so a raw pair can report current above peak — observed
    // under ASan's mapping churn in the sanitized conformance leg. A
    // current reading of X is itself evidence the peak is at least X, so
    // the pair is made self-consistent at the moment it is reported.
    uint64_t cur_rss = plat_proc_rss_bytes();
    uint64_t peak_rss = plat_proc_peak_rss_bytes();
    if (peak_rss < cur_rss) peak_rss = cur_rss;
    // How many loads this process has made (R10.12.1): it moves on every
    // load, reload and swap, so a client that reads it twice and sees the
    // same number with a resident model has been talking to one load. A
    // request can require it (`expect_resident`).
    // R6.68.12: beside the resident set, the footprint where the OS has one
    // (macOS: it counts Metal's buffers, which the resident set leaves out)
    uint64_t footprint = 0;
    char fp[48] = "";
    if (plat_proc_phys_footprint_bytes(&footprint))
        snprintf(fp, sizeof fp, ",\"phys_footprint_bytes\":%llu", (unsigned long long)footprint);
    char m[576];
    snprintf(m, sizeof(m),
             ",\"load_generation\":%llu"
             ",\"rss_bytes\":%llu,\"peak_rss_bytes\":%llu%s,"
             "\"tokens_prompt\":%llu,\"tokens_generated\":%llu,"
             "\"generate_seconds\":%.6f,"
             "\"batch_steps\":%llu,\"batch_sequences\":%llu,"
             "\"batch_solo_fallbacks\":%llu",
             (unsigned long long)provenance_load_generation(NULL),
             (unsigned long long)cur_rss,
             (unsigned long long)peak_rss, fp,
             wt.prompt_tokens, wt.gen_tokens, wt.gen_seconds, bs, bq, bsf);

    // What each busy slot is doing (R10.12.7): a client waiting on a long
    // prefill can tell it from a hang, and one that closed its connection can
    // see the request leave. Headers of a streamed reply are only sent once
    // prefill is over, so this is the one place that progress is visible.
    char rq[1024];
    int rn = snprintf(rq, sizeof rq, ",\"requests\":[");
    bool first_rq = true;
    for (int i = 0; SV.slots && i < SV.n_slots; i++) {
        slot_t *sl = &SV.slots[i];
        int ph = atomic_load(&sl->rq_phase);
        if (!ph) continue;
        int w = snprintf(rq + rn, sizeof rq - (size_t)rn,
                         "%s{\"slot\":%d,\"phase\":\"%s\",\"prompt_tokens\":%d,"
                         "\"prompt_done\":%d,\"generated\":%d}",
                         first_rq ? "" : ",", i,
                         ph == 3 ? "loading" : ph == 1 ? "prefill" : "generate",
                         atomic_load(&sl->rq_prompt), atomic_load(&sl->rq_done),
                         atomic_load(&sl->rq_gen));
        // a row that does not fit is left out whole; the count above it
        // (active_requests) still says how many there are
        if (w < 0 || (size_t)w >= sizeof rq - (size_t)rn - 2) break;
        rn += w;
        first_rq = false;
    }
    snprintf(rq + rn, sizeof rq - (size_t)rn, "]");
    if (SV.n_reg > 0 && res >= 0) {
        // Registry names are char[64]. Match /v1/models' exact worst-case
        // bound so /health cannot identify the same resident by a truncated
        // string when every byte needs a six-byte JSON escape.
        char esc[63 * 6 + 2];
        json_escape(SV.reg[res].name, strlen(SV.reg[res].name), esc, sizeof(esc));
        n = snprintf(b, sizeof(b),
                     "{\"status\":\"ok\"," BUILD_JSON ",\"resident\":\"%s\","
                     "\"active_requests\":%d%s%s}", esc, active, m, rq);
    } else if (SV.n_reg > 0) {
        n = snprintf(b, sizeof(b), "{\"status\":\"ok\"," BUILD_JSON ",\"resident\":null,"
                                   "\"active_requests\":%d%s%s}", active, m, rq);
    } else {
        n = snprintf(b, sizeof(b),
                     "{\"status\":\"ok\"," BUILD_JSON ",\"active_requests\":%d%s%s}",
                     active, m, rq);
    }
    send_response(fd, 200, "application/json", b, n);
}

// The context the server runs at, for /v1/models: the resident model's, else
// the configured one; 0 when neither is known (a registry before its first
// load with no -c), and then the field is left out. A client that plans its
// prompts (pi, an agent harness) reads it instead of assuming a figure: the
// Dojo pi extension assumed 32,768 and either compacted itself to a standstill
// against a long context or overran a short one.
static int models_context_window(void) {
    int ctx = context_load();
    return ctx > 0 ? ctx : SV.mp.n_ctx;
}

static void sb_context_window(sbuf *r) {
    int ctx = models_context_window();
    if (ctx > 0) sb_fmt(r, ",\"context_window\":%d", ctx);
}

static void send_models(sock_t fd) {
    sbuf r = {0};
    sb_lit(&r, "{\"object\":\"list\",\"data\":[");
    if (SV.n_reg > 0) {
        for (int i = 0; i < SV.n_reg; i++) {
            // worst-case escape is \uXXXX per byte, so (capacity-1)*6+1
            // bounds the output exactly — a smaller buffer truncated
            // operator-chosen names mid-escape in the JSON id
            char esc[(sizeof(SV.reg[0].name) - 1) * 6 + 2];
            json_escape(SV.reg[i].name, strlen(SV.reg[i].name), esc, sizeof(esc));
            sb_fmt(&r, "%s{\"id\":\"%s\",\"object\":\"model\","
                       "\"owned_by\":\"runner\"", i ? "," : "", esc);
            sb_context_window(&r);
            sb_lit(&r, "}");
        }
    } else {
        // the single-model id is a path basename: 255 bytes on every real
        // filesystem, worst-case \uXXXX escape per byte bounds the output
        char esc[255 * 6 + 2];
        json_escape(SV.model_name, strlen(SV.model_name), esc, sizeof(esc));
        sb_fmt(&r, "{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"runner\"", esc);
        sb_context_window(&r);
        sb_lit(&r, "}");
    }
    // R8.6: every loaded adapter is a model id of its own
    for (int i = 0; i < SV.n_adapters; i++) {
        const char *bn = SV.n_reg > 0 ? SV.reg[0].name : SV.model_name;
        sb_lit(&r, ",{\"id\":\"");
        sb_esc(&r, bn, strlen(bn));
        sb_lit(&r, ":");
        sb_esc(&r, SV.adapters[i].name, strlen(SV.adapters[i].name));
        sb_lit(&r, "\",\"object\":\"model\",\"owned_by\":\"runner\"");
        sb_context_window(&r);
        sb_lit(&r, "}");
    }
    sb_lit(&r, "]}");
    send_built(fd, &r);
    free(r.s);
}

// Server-wide prefix-cache telemetry. Per-request telemetry says what one
// request saved; this says whether the cache is earning its memory —
// hit rate, resident bytes against the budget, and the prefill time it has
// avoided so far.
static struct runner_vision_model *VISION_CFG = NULL;

static void send_prefix_cache(sock_t fd) {
    prefix_cache_stats st;
    prefix_cache_stats_get(&st);
    uint64_t vh = 0, vm_st = 0;
    size_t vb = 0;
    if (VISION_CFG) runner_vision_cache_stats(VISION_CFG, &vh, &vm_st, &vb);
    char b[768];
    int n = snprintf(b, sizeof(b),
        "{\"object\":\"runner.prefix_cache\","
        "\"enabled\":%s,\"entries\":%d,\"bytes\":%llu,\"budget_bytes\":%llu,"
        "\"ttl_seconds\":%.1f,\"hits\":%llu,\"misses\":%llu,\"stores\":%llu,"
        "\"evictions\":%llu,\"tokens_reused\":%llu,"
        "\"saved_prefill_seconds\":%.6f,\"prefill_seconds_per_token\":%.9f,"
        "\"vision_cache_hits\":%llu,\"vision_cache_misses\":%llu,\"vision_cache_bytes\":%llu}",
        st.budget ? "true" : "false", st.entries,
        (unsigned long long)st.bytes, (unsigned long long)st.budget, st.ttl,
        (unsigned long long)st.hits, (unsigned long long)st.misses,
        (unsigned long long)st.stores, (unsigned long long)st.evictions,
        (unsigned long long)st.tokens_reused,
        st.saved_prefill_s, st.cost_per_token_s,
        (unsigned long long)vh, (unsigned long long)vm_st, (unsigned long long)vb);
    send_response(fd, 200, "application/json", b, n);
}

// ------------------------------------------------------------------ /metrics
//
// The facts /health and /v1/runner/prefix-cache answer, as Prometheus text
// exposition 0.0.4 (HELP and TYPE per sample, `runner_` prefix, counters end in
// `_total`). Counters and gauges only: a rate needs a window the scraper owns.
// No resident-model reads, so no swap_mu: atomic loads on the accept path, and
// the prefix cache's own mutex.

typedef struct { char *p; size_t cap, n; bool over; } mbuf;

static void m_fmt(mbuf *b, const char *fmt, ...)
    RUNNER_PRINTF(2, 3);

static void m_fmt(mbuf *b, const char *fmt, ...) {
    if (b->over) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(b->p + b->n, b->cap - b->n, fmt, ap);
    va_end(ap);
    // A truncated exposition is not a smaller exposition: a scraper reads a
    // missing metric as one that reset, and a half-written line as a parse
    // error for the whole scrape. Refuse the body instead.
    if (n < 0 || (size_t)n >= b->cap - b->n) b->over = true;
    else b->n += (size_t)n;
}

static void metric_u64(mbuf *b, const char *name, const char *type,
                       const char *help, unsigned long long v) {
    m_fmt(b, "# HELP %s %s\n# TYPE %s %s\n%s %llu\n", name, help, name, type,
          name, v);
}

static void metric_f64(mbuf *b, const char *name, const char *type,
                       const char *help, double v) {
    m_fmt(b, "# HELP %s %s\n# TYPE %s %s\n%s %.6f\n", name, help, name, type,
          name, v);
}

static void send_metrics(sock_t fd) {
    work_totals wt;
    server_work_totals(&wt);
    unsigned long long bs = 0, bq = 0, bsf = 0;
    sched_batch_totals(&bs, &bq, &bsf);
    bool batch_on = sched_batch_engaged();
    const char *batch_why = sched_batch_decline_reason();
    char batch_help[320];
    if (batch_on)
        snprintf(batch_help, sizeof(batch_help),
                 "Decode microbatch active (1) or declined (0): active.");
    else
        snprintf(batch_help, sizeof(batch_help),
                 "Decode microbatch active (1) or declined (0): %s.",
                 (batch_why && batch_why[0]) ? batch_why : "off");
    prefix_cache_stats st;
    prefix_cache_stats_get(&st);
    // Same self-consistency fix /health applies, and for the same reason: the
    // two readings come from different kernel counters whose split-RSS
    // accounting can lag each other, and a peak below the current reading is
    // an impossible pair to publish.
    uint64_t cur_rss = plat_proc_rss_bytes();
    uint64_t peak_rss = plat_proc_peak_rss_bytes();
    if (peak_rss < cur_rss) peak_rss = cur_rss;

    char buf[8192];
    mbuf b = { buf, sizeof(buf), 0, false };

    unsigned long long rp_h, rp_x, rp_c;
    if (completion_repeat_stats(&rp_h, &rp_x, &rp_c)) {
        metric_u64(&b, "runner_repeat_requests_hashed_total", "counter",
                   "Requests fingerprinted by RUNNER_REPEAT_COUNT (model, rendered prompt, "
                   "sampling settings, seed, token cap; no content kept).", rp_h);
        metric_u64(&b, "runner_repeat_requests_exact_total", "counter",
                   "Fingerprinted requests the server had seen before, exactly.", rp_x);
        metric_u64(&b, "runner_repeat_requests_cacheable_total", "counter",
                   "Exact repeats that were greedy or seeded, the ones an answer cache could serve.",
                   rp_c);
    }
    metric_u64(&b, "runner_requests_total", "counter",
               "Inference requests admitted since start. Management and "
               "telemetry routes are not counted.",
               atomic_load(&SV.total_requests));
    metric_u64(&b, "runner_prompt_tokens_total", "counter",
               "Prompt tokens accepted across every API surface.",
               wt.prompt_tokens);
    metric_u64(&b, "runner_prompt_cached_tokens_total", "counter",
               "Prompt tokens served from a reused KV prefix, included in "
               "runner_prompt_tokens_total.", wt.cached_tokens);
    metric_u64(&b, "runner_generated_tokens_total", "counter",
               "Tokens generated across every API surface.", wt.gen_tokens);
    metric_f64(&b, "runner_generate_seconds_total", "counter",
               "Seconds spent in generation, for differencing against "
               "runner_generated_tokens_total.", wt.gen_seconds);
    metric_u64(&b, "runner_batch_steps_total", "counter",
               "Decode microbatch steps that ran batched (width >= 2).", bs);
    metric_u64(&b, "runner_batch_sequences_total", "counter",
               "Sequences evaluated inside those batched microbatch steps.", bq);
    metric_u64(&b, "runner_batch_solo_fallbacks_total", "counter",
               "Solo sequence decode steps (width-1 rounds, declined microbatch "
               "fallbacks, runtime GPU fallbacks, and speculative verify rounds).", bsf);
    metric_u64(&b, "runner_prefix_cache_hits_total", "counter",
               "Shared prefix-cache lookups that forked a snapshot.", st.hits);
    metric_u64(&b, "runner_prefix_cache_misses_total", "counter",
               "Shared prefix-cache lookups that found nothing to fork.",
               st.misses);
    metric_u64(&b, "runner_prefix_cache_stores_total", "counter",
               "Prefixes published to the shared store.", st.stores);
    metric_u64(&b, "runner_prefix_cache_evictions_total", "counter",
               "Prefixes dropped for budget or age.", st.evictions);
    metric_u64(&b, "runner_prefix_cache_tokens_reused_total", "counter",
               "Prompt tokens forked out of the shared store.",
               st.tokens_reused);
    metric_f64(&b, "runner_prefix_cache_saved_prefill_seconds_total", "counter",
               "Prefill seconds those forks avoided, priced at this process's "
               "measured seconds per token.", st.saved_prefill_s);
    metric_u64(&b, "runner_speculation_rounds_total", "counter",
               "Speculative verify rounds. Zero on a server with no draft, "
               "no MTP head and no grammar fast-forward.", wt.spec_rounds);
    metric_u64(&b, "runner_speculation_drafted_tokens_total", "counter",
               "Tokens proposed by a draft source.", wt.spec_drafted);
    metric_u64(&b, "runner_speculation_accepted_tokens_total", "counter",
               "Proposed tokens the target model accepted.", wt.spec_accepted);
    metric_u64(&b, "runner_batch_engaged", "gauge",
               batch_help, batch_on ? 1ULL : 0ULL);
    metric_u64(&b, "runner_active_requests", "gauge",
               "Inference requests in flight right now.",
               (unsigned long long)(long long)atomic_load(&SV.active_requests));
    metric_u64(&b, "runner_resident_memory_bytes", "gauge",
               "Resident set of this process: weights, KV cache, activations "
               "and allocator overhead together.",
               (unsigned long long)cur_rss);
    metric_u64(&b, "runner_peak_resident_memory_bytes", "gauge",
               "High-water mark of that resident set.",
               (unsigned long long)peak_rss);
    uint64_t footprint = 0;
    if (plat_proc_phys_footprint_bytes(&footprint))
        metric_u64(&b, "runner_phys_footprint_bytes", "gauge",
                   "Physical footprint of this process (macOS): the resident set plus "
                   "the GPU driver's memory for it, Metal buffers included, and its "
                   "compressed pages.", (unsigned long long)footprint);
    metric_u64(&b, "runner_prefix_cache_bytes", "gauge",
               "Host memory the shared prefix store holds.",
               (unsigned long long)st.bytes);
    metric_u64(&b, "runner_prefix_cache_budget_bytes", "gauge",
               "Its configured ceiling; 0 disables the shared tier.",
               (unsigned long long)st.budget);
    metric_u64(&b, "runner_prefix_cache_entries", "gauge",
               "Snapshots currently held.", (unsigned long long)st.entries);

    if (b.over) {
        send_error(fd, 500, "metrics exposition did not fit its buffer");
        return;
    }
    send_response(fd, 200, "text/plain; version=0.0.4", buf, b.n);
}

// GET /v1/runner/provenance (R10.2.1): the statement a receipt carries, for
// the server as it runs now. The identity half (digests and load-time
// verdicts) is provenance.c's; the effective configuration is read here from
// the resident slot, under swap_mu for the same reason send_capabilities
// takes it -- a swap frees the model this reads.
static void send_provenance(sock_t fd) {
    sbuf r = {0};
    bool guarded = SV.n_reg > 0;
    if (guarded) pthread_mutex_lock(&SV.swap_mu);
    int res = resident_load();
    const char *id = SV.n_reg == 0 ? SV.model_name
                   : res >= 0      ? SV.reg[res].name : NULL;
    // R19.17.1: the model block names one file beside that file's digest; for a split set, the part it was started
    // from (the one hashed, as receipts name it), while /v1/models names the set
    if (id && SV.file_name && (SV.n_reg == 0 || (SV.single && res == 0))) id = SV.file_name;
    const slot_t *s0 = SV.slots ? &SV.slots[0] : NULL;
    const model_t *m = (s0 && (SV.n_reg == 0 || res >= 0)) ? s0->m : NULL;
    sb_lit(&r, "{\"object\":\"runner.provenance\"," BUILD_JSON ",");
    provenance_render(&r, id);
    sb_lit(&r, ",\"profile\":");
    if (!m) {
        sb_lit(&r, "null");
    } else {
        char gname[128] = "cpu";
        const bool on_gpu = model_uses_gpu(m);
        if (on_gpu && !gpu_available(gname, (int)sizeof gname))
            snprintf(gname, sizeof gname, "gpu");
        sb_lit(&r, "{\"device\":\"");
        sb_esc(&r, gname, strlen(gname));
        sb_fmt(&r, "\",\"gpu\":%s,\"gpu_layers\":%d,\"threads\":%d,"
                   "\"ctx\":%d,\"kv\":\"%s\",\"batch\":%d,\"slots\":%d",
               on_gpu ? "true" : "false", model_gpu_layer_count(m),
               m->tp ? tpool_size(m->tp) : 0, m->n_ctx,
               model_kv_name(m),
               m->n_batch, SV.n_slots);
        if (gpu_prompt_window(m) > 0) sb_fmt(&r, ",\"gpu_window\":%d", gpu_prompt_window(m));
        if (gpu_route_record(m)) sb_fmt(&r, ",\"gpu_route\":\"%s\"", gpu_route_record(m));
        sb_lit(&r, "}");
    }
    sb_lit(&r, ",\"config\":{");
    if (m) {
        const sampler *d = &s0->smp_base;
        sb_lit(&r, "\"sampling\":{\"preset\":");
        if (SV.preset_name) {
            sb_lit(&r, "\"");
            sb_esc(&r, SV.preset_name, strlen(SV.preset_name));
            sb_lit(&r, "\"");
        } else {
            sb_lit(&r, "null");
        }
        sb_fmt(&r, ",\"temperature\":%g,\"top_k\":%d,\"top_p\":%g,"
                   "\"min_p\":%g,\"repeat_penalty\":%g},",
               (double)d->temp, d->top_k, (double)d->top_p,
               (double)d->min_p, (double)d->repeat_penalty);
        const char *tn = template_name(s0->tmpl);
        sb_lit(&r, "\"template\":\"");
        sb_esc(&r, tn, strlen(tn));
        sb_fmt(&r, "\",\"template_forced\":%s,",
               SV.tmpl_override >= 0 ? "true" : "false");
        const engine *e = &s0->e;
        // a lookup the workload default turned on is that request's, not
        // the model's (R3.39.4): the draft object below names the default
        const char *dsrc = e->dm ? "model" : e->mtp_on ? "mtp"
                         : e->lookup_on && !e->draft_default ? "lookup" : NULL;
        if (dsrc) sb_fmt(&r, "\"draft\":\"%s\",", dsrc);
        else      sb_lit(&r, "\"draft\":null,");
    }
    sb_fmt(&r, "\"max_tokens_cap\":%d,\"reasoning_budget\":%d,"
               "\"loop_guard\":%s,\"ignore_eos\":%s,"
               "\"request_timeout_s\":%g,",
           SV.n_predict_cap, SV.reasoning_budget,
           SV.loop_guard ? "true" : "false",
           SV.ignore_eos ? "true" : "false", SV.req_timeout);
    if (SV.reasoning_temp_set)
        sb_fmt(&r, "\"reasoning_temperature\":%g,", (double)SV.reasoning_temp);
    // R8.6: the adapters a request may name, each with its digest
    sb_lit(&r, "\"adapters\":[");
    for (int i = 0; i < SV.n_adapters; i++) {
        sb_fmt(&r, "%s{\"name\":\"", i ? "," : "");
        sb_esc(&r, SV.adapters[i].name, strlen(SV.adapters[i].name));
        sb_lit(&r, "\",\"path\":\"");
        sb_esc(&r, SV.adapters[i].path, strlen(SV.adapters[i].path));
        sb_fmt(&r, "\",\"sha256\":\"%s\",\"signature\":", SV.adapters[i].sha256);
        if (SV.adapters[i].sig_json[0])
            sb_put(&r, SV.adapters[i].sig_json, strlen(SV.adapters[i].sig_json));
        else
            sb_lit(&r, "null");
        sb_lit(&r, "}");
    }
    sb_lit(&r, "],");
    sb_fmt(&r, "\"signature_policy\":{\"required\":%s,\"trusted_key\":%s},"
               "\"force_uncertified\":%s}",
           SV.signing.required ? "true" : "false",
           SV.signing.pubkey_path ? "true" : "false",
           SV.force_uncertified ? "true" : "false");
    if (guarded) pthread_mutex_unlock(&SV.swap_mu);
    sb_lit(&r, ",\"statement\":\"Digests and verdicts this process "
               "established for itself: the executable hashed at start, the "
               "model file hashed after its load and re-identified on every "
               "read, the signature and envelope verdicts the load ran under. "
               "This is not an attestation; a process can only report on "
               "itself.\"}");
    if (r.failed) {
        free(r.s);
        send_error(fd, 500, "out of memory building the provenance record");
        return;
    }
    send_response(fd, 200, "application/json", r.s, r.n);
    free(r.s);
}

static void send_capabilities(sock_t fd) {
    sbuf r = {0};
    // Unlike /health, this reports on the RESIDENT MODEL, which unload_resident()
    // frees on a swap, /unload or --ttl: read unlocked from the accept thread it
    // is a use after free (tests/test_swap_race.c). swap_mu is never held across
    // a load or generation, so this cannot park the accept loop; it exists only
    // with the registry, the one configuration in which a model can go away.
    bool guarded = SV.n_reg > 0;
    if (guarded) pthread_mutex_lock(&SV.swap_mu);
    int res = resident_load();
    sb_fmt(&r, "{\"object\":\"runner.capabilities\"," BUILD_JSON ",\"pid\":%ld,\"swap\":",
           plat_pid_self());
    sb_lit(&r, SV.n_reg > 0 && !SV.single ? "true" : "false");
    sb_lit(&r, ",\"resident\":");
    if (SV.n_reg > 0 && res >= 0) {
        sb_lit(&r, "\"");
        sb_esc(&r, SV.reg[res].name, strlen(SV.reg[res].name));
        sb_lit(&r, "\"");
    } else {
        sb_lit(&r, "null");
    }
    // The EFFECTIVE execution mode, not the requested one: a fallback says so
    // only on stderr, which a benchmark harness cannot read. `slots` is what the
    // scheduler runs; `draft` separates the asked-for from the running.
    // Registry bookkeeping owns only the single-slot draft. Other slots own
    // their drafts directly, so inspect the resident engines for all sources.
    // swap_mu protects reloads; without a registry these fields stay fixed.
    const char *dsrc = NULL;
    bool mtp_consumed = false, lookup_default = false;
    for (int i = 0; i < SV.n_slots; i++) {
        const slot_t *slot = &SV.slots[i];
        if (!slot->m) continue;
        const engine *e = &slot->e;
        mtp_consumed |= e->mtp_on;
        if (!dsrc)
            dsrc = e->dm ? "model" : e->mtp_on ? "mtp"
                 : e->lookup_on && !e->draft_default ? "lookup" : NULL;
        // R3.39.4: with no source named, a request with draft_hints takes
        // the lookup where the measured row holds (CUDA, every layer on it)
        if (engine_lookup_default(e, SV.draft_requested || SV.draft_off))
            lookup_default = true;
    }
    sb_fmt(&r, ",\"slots\":%d,\"draft\":{\"requested\":%s,\"active\":%s",
           SV.n_slots,
           SV.draft_requested ? "true" : "false",
           dsrc ? "true" : "false");
    if (dsrc) {
        sb_lit(&r, ",\"source\":\"");
        sb_lit(&r, dsrc);
        sb_lit(&r, "\"");
    }
    if (lookup_default) sb_lit(&r, ",\"default\":{\"draft_hints\":\"lookup\"}");
    if (SV.draft_requested && !dsrc && SV.draft_note) {
        sb_lit(&r, ",\"reason\":\"");
        sb_esc(&r, SV.draft_note, strlen(SV.draft_note));
        sb_lit(&r, "\"");
    }
    sb_lit(&r, "}");
    {
        bool batch_on = sched_batch_engaged();
        const char *batch_why = sched_batch_decline_reason();
        sb_fmt(&r, ",\"batching\":{\"engaged\":%s", batch_on ? "true" : "false");
        if (!batch_on && batch_why && batch_why[0]) {
            sb_lit(&r, ",\"reason\":\"");
            sb_esc(&r, batch_why, strlen(batch_why));
            sb_lit(&r, "\"");
        }
        sb_lit(&r, "}");
    }
    // The reasoning channel's own serving defaults, when the operator set
    // any. Without this an eval can only learn which sampler produced a
    // trace by reading the server's source (the lab, 2026-09-26): the
    // request carries no reasoning_* field, so the trace looks greedy.
    if (SV.reasoning_temp_set || SV.reasoning_budget > 0) {
        sb_lit(&r, ",\"reasoning\":{");
        bool first = true;
        if (SV.reasoning_temp_set) {
            sb_fmt(&r, "\"temperature\":%.2f,\"inherits\":\"top_p, min_p, top_k "
                       "from the request or the model's preset\"", SV.reasoning_temp);
            first = false;
        }
        if (SV.reasoning_budget > 0)
            sb_fmt(&r, "%s\"max_tokens\":%d", first ? "" : ",", SV.reasoning_budget);
        sb_lit(&r, "}");
    }
    sb_fmt(&r, ",\"context\":%d,\"models\":[", context_load());
    if (SV.n_reg > 0) {
        for (int i = 0; i < SV.n_reg; i++) {
            if (i) sb_lit(&r, ",");
            sb_lit(&r, "{\"id\":\"");
            sb_esc(&r, SV.reg[i].name, strlen(SV.reg[i].name));
            sb_fmt(&r, "\",\"resident\":%s}", i == res ? "true" : "false");
        }
    } else {
        sb_lit(&r, "{\"id\":\"");
        sb_esc(&r, SV.model_name, strlen(SV.model_name));
        sb_lit(&r, "\",\"resident\":true}");
    }
    model_t *pm = res >= 0 ? SV.slots[0].m : NULL;
    sb_lit(&r, "],\"agent_profile\":");
    if (!pm || !pm->agent_profile) {
        sb_lit(&r, "null");
    } else {
        sb_fmt(&r, "{\"protocol_version\":%u,\"tokenizer_version\":%u,\"schema_id\":\"",
               pm->agent_protocol_version, pm->agent_tokenizer_version);
        sb_esc(&r, pm->agent_schema_id, strlen(pm->agent_schema_id));
        sb_lit(&r, "\",\"schema_digest\":\"");
        sb_esc(&r, pm->agent_schema_digest, strlen(pm->agent_schema_digest));
        sb_lit(&r, "\",\"required_features\":[");
        for (uint64_t i = 0; i < pm->n_agent_required_features; i++) {
            if (i) sb_lit(&r, ",");
            sb_lit(&r, "\"");
            sb_esc(&r, pm->agent_required_features[i].s,
                   pm->agent_required_features[i].n);
            sb_lit(&r, "\"");
        }
        sb_lit(&r, "]}");
    }
    // A declared head is only consumed when a resident engine enables it.
    sb_fmt(&r, ",\"mtp\":{\"declared_layers\":%d,\"consumed\":%s}",
           pm ? pm->mtp_layers : 0, mtp_consumed ? "true" : "false");
    // A Clef model's joint schema head: decisions over POST /v1/systemone
    // (the chat surfaces still run its backbone like any qwen35 file).
    sb_lit(&r, pm && pm->clef
                   ? ",\"decision_head\":{\"type\":\"clef\",\"endpoint\":\"/v1/systemone\"}"
                   : ",\"decision_head\":null");
    sb_lit(&r, ",\"sampling\":{\"preset\":");
    if (SV.preset_name) {
        sb_lit(&r, "\"");
        sb_esc(&r, SV.preset_name, strlen(SV.preset_name));
        sb_lit(&r, "\"");
    } else {
        sb_lit(&r, "null");  // swap mode before the first model is resident
    }
    {
        const sampler *d = &SV.slots[0].smp_base;
        sb_fmt(&r, ",\"temperature\":%.2f,\"top_p\":%.2f,\"top_k\":%d,"
                   "\"min_p\":%.2f,\"repeat_penalty\":%.2f}",
               (double)d->temp, (double)d->top_p, d->top_k,
               (double)d->min_p, (double)d->repeat_penalty);
    }
    // The resident model's chat template and the tool protocol it selects
    // (the --tool-info answer), so a client can tell which contract its
    // tool declarations will be taught and parsed under before sending one.
    if (pm) {
        bool native = false;
        const char *fam = tool_protocol_name(SV.slots[0].tmpl, &native);
        sb_fmt(&r, ",\"template\":\"%s\",\"tool_protocol\":{\"family\":\"%s\","
                   "\"native\":%s}",
               template_name(SV.slots[0].tmpl), fam, native ? "true" : "false");
    }
    sb_lit(&r, ",\"features\":{"
               "\"responses_api\":true,"
               "\"messages_api\":true,"
               "\"json_object\":true,"
               "\"json_schema\":true,"
               "\"stop_sequences\":true,"
               "\"schema_conditionals\":true,"
               "\"schema_string_bounds\":true,"
               "\"schema_integer_bounds\":true,"
               // RI-4: qualified per surface. Buffered replies carry
               // the full runner_telemetry object, and since 2026-10-02
               // so does a streamed turn's finish chunk (the 2026-08-08
               // deferral reversed by the owner).
               "\"request_telemetry\":{\"buffered\":true,"
                                     "\"streamed\":true},"
               // GET /metrics, in Prometheus text exposition 0.0.4. Named as
               // a feature rather than assumed from the version, because a
               // scraper's alternative is to poll /health and translate, and
               // it needs to know which of the two it is talking to.
               "\"prometheus_metrics\":true,"
               // usage.prompt_tokens_details.cached_tokens on the OpenAI
               // surfaces, usage.input_tokens_details.cached_tokens on
               // Responses. Not on Messages: see the note in completion.c.
               "\"usage_cached_tokens\":true,"
               "\"prefix_cache\":true,"
               "\"prefix_cache_controls\":true,"
               "\"shared_prefix_cache\":true,"
               "\"forkable_prefixes\":true,"
               "\"repeat_penalty\":true,"
               "\"family_sampling_presets\":true}}");
    // The lock ends here and not one line later: send_built() is a blocking
    // socket write bounded only by SO_SNDTIMEO, and holding swap_mu across it
    // would let one slow reader stall every swap and /unload (RNS-1).
    if (guarded) pthread_mutex_unlock(&SV.swap_mu);
    send_built(fd, &r);
    free(r.s);
}

// One receive of a request still being read, before `deadline`. It waits in
// slices of at most REQUEST_READ_SLICE_S and gives up when a stop has been
// requested: a client stalled mid-request has been admitted to nothing, and
// without the check its slot held the shutdown for the whole read deadline
// (10 s, exactly the bound the conformance harness kills at; 2026-10-10).
// Returns the bytes read, 0 when the client closed, -1 on the deadline or a
// socket error, -2 when the server is stopping.
#define REQUEST_READ_SLICE_S 0.25
static bool stop_was_requested(void);
static int recv_request(sock_t fd, char *buf, size_t n, double deadline) {
    for (;;) {
        double remaining = deadline - now_s();
        if (remaining <= 0) return -1;
        sock_recv_timeout(fd, remaining < REQUEST_READ_SLICE_S ? remaining
                                                               : REQUEST_READ_SLICE_S);
        int r = sock_recv(fd, buf, n);
        if (r >= 0) return r;
        if (!sock_timed_out()) return -1;
        if (stop_was_requested()) return -2;
    }
}

// RUNNER_TEST_REQUEST_TAIL_MS=N sleeps N ms after a request's reply is sent,
// before the slot stops counting it active: a test hook, the way
// RUNNER_TEST_STEP_DELAY_MS slows a step. That tail is microseconds, so the
// /unload that lands in it (test_unload_honesty) is otherwise a rare CI race.
// Read once; 0 when unset.
static int test_request_tail_ms(void) {
    static _Atomic int ms = -1;
    if (ms < 0) {
        const char *v = getenv("RUNNER_TEST_REQUEST_TAIL_MS");
        int d = v && *v ? atoi(v) : 0;
        ms = d < 0 ? 0 : d;
    }
    return ms;
}

static _Thread_local char *g_affinity_chat_prompt;

static void chat_affinity_capture(slot_t *s, sock_t fd, const char *prompt,
                                  jv *req, const tool_envelope *env,
                                  const render_state *rs) {
    (void)s; (void)fd; (void)req; (void)env; (void)rs;
    free(g_affinity_chat_prompt);
    g_affinity_chat_prompt = prompt ? strdup(prompt) : NULL;
}

static bool chat_msgs_have_image(const jv *msgs) {
    if (!msgs || msgs->type != J_ARR) return false;
    for (int i = 0; i < msgs->n; i++) {
        const jv *c = jv_get(msgs->items[i], "content");
        if (!c || c->type != J_ARR) continue;
        for (int j = 0; j < c->n; j++) {
            const char *t = jv_str(jv_get(c->items[j], "type"), "");
            if (!strcmp(t, "image_url") || !strcmp(t, "input_image") ||
                !strcmp(t, "image") || jv_get(c->items[j], "image_url") ||
                jv_get(c->items[j], "image"))
                return true;
        }
    }
    return false;
}

static void affinity_ts_in(struct timespec *ts, double secs) {
    timespec_get(ts, TIME_UTC);
    long long ns = (long long)ts->tv_nsec + (long long)(secs * 1e9);
    ts->tv_sec  += (time_t)(ns / 1000000000LL);
    ts->tv_nsec  = (long)(ns % 1000000000LL);
}

// Non-blocking 1-hop idle-slot prefix affinity: when an incoming single-model
// completion lands on slot `s`, check if any currently parked or draining peer
// slot holds a strictly longer valid KV / recurrent turn-mark prefix for this
// request's prompt. A peer in `finishing` has already ended token generation
// and is writing its reply / cleaning up, so wait briefly for it to publish
// `draining` under SV.q.mu before scoring. Never waits on busy prefill/decode
// slots; at most one hop.
static bool try_affinity_handoff(slot_t *s, sock_t fd, const char *method,
                                 const char *path, char *body,
                                 size_t content_length, jv *req, int adapter) {
    if (!s || !s->m || !s->tok || SV.n_reg > 0 || SV.n_slots <= 1) return false;
    bool is_chat = !strcmp(path, "/v1/chat/completions");
    bool is_text = !strcmp(path, "/v1/completions");
    if (!is_chat && !is_text) return false;
    bool cache_prompt = true;
    if (!request_bool(req, "cache_prompt", true, &cache_prompt) || !cache_prompt)
        return false;
    if (jv_get(req, "context_id")) return false;
    if (!validate_single_model_request(SOCK_INVALID, req)) return false;

    bool any_peer = false;
    pthread_mutex_lock(&SV.q.mu);
    if (!SV.q.shutdown && SV.slots) {
        for (int i = 0; i < SV.n_slots; i++) {
            slot_t *p = &SV.slots[i];
            if (p != s && !p->has_handoff &&
                (p->finishing || ((p->parked || p->draining) && p->e.pos >= 16)) &&
                p->adapter == adapter) {
                any_peer = true;
                break;
            }
        }
    }
    pthread_mutex_unlock(&SV.q.mu);
    if (!any_peer) return false;

    if (is_chat && chat_msgs_have_image(jv_get(req, "messages")))
        return false;

    int32_t *ptoks = NULL;
    int n_ptoks = 0;
    if (is_text) {
        jv *p = jv_get(req, "prompt");
        if (p && p->type == J_ARR) {
            char why[160];
            char *txt = prompt_ids_text(s, p, why, sizeof why);
            if (txt) {
                n_ptoks = tok_encode_fit(s->tok, txt, true, TOK_PROMPT, 0, &ptoks);
                free(txt);
            }
        } else {
            const char *txt = jv_str(p, NULL);
            if (txt)
                n_ptoks = tok_encode_fit(s->tok, txt, true, TOK_PROMPT, 0, &ptoks);
        }
    } else {
        g_affinity_chat_prompt = NULL;
        handle_chat_render_ex(s, SOCK_INVALID, req, true, false, chat_affinity_capture);
        if (g_affinity_chat_prompt) {
            n_ptoks = tok_encode_fit(s->tok, g_affinity_chat_prompt, true, TOK_PROMPT, 0, &ptoks);
            free(g_affinity_chat_prompt);
            g_affinity_chat_prompt = NULL;
        }
    }
    if (!ptoks || n_ptoks < 17 || n_ptoks >= s->m->n_ctx) {
        free(ptoks);
        return false;
    }

    uint64_t want_route = (s->adapter == adapter) ? engine_prompt_route(&s->e) : 0;
    bool handed = false;
    pthread_mutex_lock(&SV.q.mu);
    struct timespec dl;
    bool have_dl = false;
    while (!SV.q.shutdown && SV.slots) {
        bool wait_finishing = false;
        for (int i = 0; i < SV.n_slots; i++) {
            slot_t *p = &SV.slots[i];
            if (p != s && p->finishing && !p->has_handoff && p->adapter == adapter) {
                wait_finishing = true;
                break;
            }
        }
        if (!wait_finishing) break;
        if (!have_dl) { affinity_ts_in(&dl, 0.25); have_dl = true; }
        if (pthread_cond_timedwait(&SV.q.cv, &SV.q.mu, &dl) == ETIMEDOUT) break;
    }
    if (!SV.q.shutdown && SV.slots) {
        int self_score = (s->adapter == adapter)
                       ? engine_affinity_score(&s->e, ptoks, n_ptoks, want_route)
                       : 0;
        slot_t *best_peer = NULL;
        int best_score = self_score;
        for (int i = 0; i < SV.n_slots; i++) {
            slot_t *p = &SV.slots[i];
            if (p == s || p->finishing || !(p->parked || p->draining) ||
                p->has_handoff || p->adapter != adapter)
                continue;
            int sc = engine_affinity_score(&p->e, ptoks, n_ptoks, want_route);
            if (sc > best_score) {
                best_score = sc;
                best_peer = p;
            }
        }
        if (best_peer && best_score >= 16) {
            slot_handoff h = {0};
            h.fd = fd;
            h.body = body;
            h.content_length = content_length;
            h.req = req;
            snprintf(h.method, sizeof h.method, "%s", method);
            snprintf(h.path, sizeof h.path, "%s", path);
            memcpy(h.cid_next, s->cid_next, sizeof h.cid_next);
            h.adapter = adapter;
            h.queue_wait_s = s->queue_wait_s;
            h.req_t0 = s->req_t0;
            bool was_parked = best_peer->parked;
            best_peer->handoff = h;
            best_peer->has_handoff = true;
            best_peer->parked = false;
            best_peer->draining = false;
            if (was_parked) pthread_cond_signal(&best_peer->wake_cv);
            handed = true;
        }
    }
    pthread_mutex_unlock(&SV.q.mu);
    free(ptoks);
    return handed;
}

static void handle_parsed_post(slot_t *s, sock_t fd, const char *method,
                               const char *path, char *body,
                               size_t content_length, jv *req,
                               int pre_adapter, bool already_routed,
                               bool *handed_off);

static void handle_conn(slot_t *s, sock_t fd, bool *handed_off) {
    if (handed_off) *handed_off = false;
    // A stalled or dead client must not pin a slot: the whole request must
    // arrive within this budget (generation itself is unbounded). Writes get
    // their own bound, since a client that stops reading would park the slot
    // forever once the read deadline is satisfied.
    sock_send_timeout(fd, 30.0);
    double deadline = now_s() + 10.0;
    char hdr[16384];
    size_t got = 0;
    char *body_start = NULL;
    while (got < sizeof(hdr) - 1) {
        double remaining = deadline - now_s();
        if (remaining <= 0) { send_error(fd, 408, "request read timed out"); return; }
        int r = recv_request(fd, hdr + got, sizeof(hdr) - 1 - got, deadline);
        if (r == -2) return;   // stopping: nothing was admitted, nothing to answer
        if (r <= 0) {
            // r == 0: orderly close, client is gone. r < 0: timeout (or a
            // socket error, where the 408 write fails harmlessly).
            if (r < 0) send_error(fd, 408, "request read timed out");
            return;
        }
        size_t prev = got;
        got += (size_t)r;
        hdr[got] = 0;
        // A NUL cannot appear in an HTTP header, and every parse below it is
        // NUL-terminated: the terminator search here, parse_request_line,
        // and the authority and framing scans all stop at the first zero
        // byte. One embedded NUL therefore hides the real "\r\n\r\n" from all
        // of them, and this loop runs to the full 16 KB buffer or the 10 s
        // deadline before answering -- a slot held for ten seconds by a
        // request that was malformed at its first byte. Refuse it there.
        if (memchr(hdr + prev, 0, (size_t)r)) {
            send_error(fd, 400, "NUL byte in request header");
            return;
        }
        if ((body_start = strstr(hdr, "\r\n\r\n")) != NULL) break;
    }
    if (!body_start) { send_error(fd, 400, "bad request"); return; }
    char *header_end = body_start;
    body_start += 4;

    char method[8] = {0}, path[256] = {0};
    char *first_header = NULL;
    if (!parse_request_line(hdr, method, path, &first_header)) {
        send_error(fd, 400, "malformed request line");
        return;
    }
    if (!validate_request_authority(first_header, header_end)) {
        send_error(fd, 403, "Host and Origin must be loopback");
        return;
    }
    // Route on the path component. SDKs use query parameters for protocol
    // feature selection — Claude Code, for example, sends
    // `/v1/messages?beta=true`. The query does not rename the resource and is
    // deliberately not interpreted by this stateless inference boundary.
    char *query = strchr(path, '?');
    if (query) *query = 0;

    size_t content_length = 0;
    if (!parse_request_framing(first_header, header_end, &content_length)) {
        send_error(fd, 400, "invalid request framing");
        return;
    }
    if (content_length > 32u * 1024 * 1024) {
        send_error(fd, 400, "body too large");
        return;
    }

    // The request's body and its parsed form, released at the one exit below
    // (each of eleven refusals carried its own copy of the release, R6.68.43).
    char *body = NULL;
    jv *req = NULL;
    if (content_length > 0) {
        body = malloc(content_length + 1);
        if (!body) { send_error(fd, 500, "cannot allocate request body"); goto out; }
        size_t have = got - (size_t)(body_start - hdr);
        if (have > content_length) have = content_length;
        memcpy(body, body_start, have);
        while (have < content_length) {
            double remaining = deadline - now_s();
            if (remaining <= 0) {
                send_error(fd, 408, "request read timed out");
                goto out;
            }
            int r = recv_request(fd, body + have, content_length - have, deadline);
            if (r == -2) goto out;
            if (r <= 0) {
                if (r < 0) send_error(fd, 408, "request read timed out");
                goto out;
            }
            have += (size_t)r;
        }
        body[content_length] = 0;
    }

    // R10.12.3.2: the client's own id for this request, which a cancel can
    // name; a completion request registers it when it starts
    if (request_header_id(first_header, header_end, "X-Request-Id", s->cid_next) < 0) {
        send_error_detail(fd, 400, "X-Request-Id must be sent once, as 1 to 64 "
                          "characters from A-Z a-z 0-9 . _ : -", "X-Request-Id",
                          "invalid_request_id");
        goto out;
    }
    char cancel_id[65];
    bool cancel_route = !strcmp(method, "POST") && cancel_path_id(path, cancel_id);
    bool bodyless_route = content_length > 0 &&
        (cancel_route ||
         (!strcmp(method, "POST") &&
          (!strcmp(path, "/unload") ||
           !strcmp(path, "/v1/runner/prefix-cache/clear"))) ||
         (!strcmp(method, "DELETE") &&
          (!strncmp(path, "/v1/runner/contexts/",
                    sizeof("/v1/runner/contexts/") - 1) ||
           !strncmp(path, "/v1/responses/", sizeof("/v1/responses/") - 1))) ||
         (!strcmp(method, "GET") &&
          !strncmp(path, "/v1/responses/", sizeof("/v1/responses/") - 1)) ||
         (!strcmp(method, "GET") &&
          (!strcmp(path, "/health") || !strcmp(path, "/v1/models") ||
           !strcmp(path, "/v1/capabilities") || !strcmp(path, "/metrics") ||
           !strcmp(path, "/v1/runner/prefix-cache") ||
           !strcmp(path, "/v1/runner/provenance") ||
           !strcmp(path, "/v1/runner/contexts"))));
    if (bodyless_route) {
        // These routes are normally served by accept_fastpath. A declared body
        // is deliberately deferred here so the slot can consume it before
        // replying; closing from the accept thread with unread bytes resets
        // the TCP connection and can discard the error response itself.
        send_error(fd, 400, "this route takes no request body");
    } else if (cancel_route) {
        // normally answered from the accept loop (accept_fastpath); this
        // path serves one that slipped past it, and waits here
        handle_cancel(fd, path, false);
    } else if (!strcmp(method, "POST") && !strcmp(path, "/unload")) {
        // Free the resident model's memory. Normally answered straight from
        // the accept loop (see accept_fastpath); this path still serves a
        // request that slipped past it.
        handle_unload(fd);
    } else if (!strcmp(method, "GET") && !strcmp(path, "/unload")) {
        // POST-only, refused explicitly rather than 404 so an old caller sees
        // why: a GET is reachable from any web page (<img src=.../unload>), and
        // a POST without a simple Content-Type brings back the CORS preflight.
        send_error(fd, 405, "unload is POST-only: GET was reachable from any "
                            "web page via <img src>. Use POST /unload");
    } else if (!strcmp(method, "GET") &&
               !strcmp(path, "/v1/runner/prefix-cache")) {
        send_prefix_cache(fd);
    } else if (!strcmp(method, "POST") &&
               !strcmp(path, "/v1/runner/prefix-cache/clear")) {
        // Explicit release, for benchmarks that need a cold cache and for
        // operators reclaiming the memory without unloading the model.
        prefix_cache_clear();
        if (VISION_CFG) runner_vision_cache_clear(VISION_CFG);
        send_prefix_cache(fd);
    } else if (!strcmp(method, "GET") &&
               !strcmp(path, "/v1/runner/provenance")) {
        send_provenance(fd);
    } else if (!strcmp(method, "GET") &&
               !strcmp(path, "/v1/runner/contexts")) {
        send_contexts(fd);
    } else if (!strcmp(method, "DELETE") &&
               !strncmp(path, "/v1/runner/contexts/",
                        sizeof("/v1/runner/contexts/") - 1)) {
        delete_context(fd, path);
    } else if ((!strcmp(method, "GET") || !strcmp(method, "DELETE")) &&
               !strncmp(path, "/v1/runner/sessions/",
                        sizeof("/v1/runner/sessions/") - 1)) {
        session_route(fd, method, path);
    } else if ((!strcmp(method, "GET") || !strcmp(method, "DELETE")) &&
               !strncmp(path, "/v1/responses/", sizeof("/v1/responses/") - 1)) {
        stored_response_route(fd, method, path);
    } else if (!strcmp(method, "GET") && !strcmp(path, "/health")) {
        send_health(fd);
    } else if (!strcmp(method, "GET") && !strcmp(path, "/v1/models")) {
        send_models(fd);
    } else if (!strcmp(method, "GET") && !strcmp(path, "/metrics")) {
        send_metrics(fd);
    } else if (!strcmp(method, "GET") && !strcmp(path, "/v1/capabilities")) {
        send_capabilities(fd);
    } else if (!strcmp(method, "POST") &&
               (!strcmp(path, "/v1/chat/completions") ||
                !strcmp(path, "/v1/responses") ||
                !strcmp(path, "/v1/messages") ||
                !strcmp(path, "/v1/messages/count_tokens") ||
                !strcmp(path, "/v1/completions") ||
                !strcmp(path, "/v1/embeddings") ||
                !strcmp(path, "/v1/decide") ||
                !strcmp(path, "/v1/systemone") ||
                !strcmp(path, "/v1/rerank") ||
                !strcmp(path, "/v1/runner/contexts") ||
                (!strncmp(path, "/v1/runner/contexts/",
                          sizeof("/v1/runner/contexts/") - 1) &&
                 strstr(path, "/snapshot")) ||
                !strcmp(path, "/v1/runner/sessions") ||
                (!strncmp(path, "/v1/runner/sessions/",
                          sizeof("/v1/runner/sessions/") - 1) &&
                 strstr(path, "/resume")))) {
        req = body ? json_parse(body, content_length) : NULL;
        bool handed = false;
        handle_parsed_post(s, fd, method, path, body, content_length, req,
                           -1, false, &handed);
        if (handed) {
            if (handed_off) *handed_off = true;
            body = NULL;
            req = NULL;
        }
    } else {
        send_error(fd, 404, "not found");
    }
out:
    jv_free(req);
    free(body);
}

static void handle_parsed_post(slot_t *s, sock_t fd, const char *method,
                               const char *path, char *body,
                               size_t content_length, jv *req,
                               int pre_adapter, bool already_routed,
                               bool *handed_off) {
    (void)body;
    (void)content_length;
    if (handed_off) *handed_off = false;
    {
        if (!req) {
            send_error(fd, 400, "invalid JSON body");
        } else {
            jv *model = jv_get(req, "model");
            // R8.6: "<model>:<adapter>" names a per-request adapter; the base
            // is then validated like any request's model
            int adapter = already_routed ? pre_adapter : request_adapter(req);
            if (model && model->type != J_NULL && model->type != J_STR) {
                send_error_detail(fd, 400, "model must be a string", "model",
                                  "invalid_type");
                return;
            }
            bool has_keep_alive = false;
            int keep_alive = 0;
            if (!request_keep_alive(req, &has_keep_alive, &keep_alive)) {
                send_error(fd, 400, "keep_alive out of range");
                return;
            }
            // Without a registry (one model under --parallel N > 1) there is no
            // idle or unload machinery, so keep_alive cannot be honoured: refused,
            // not silently dropped, with a 400 like other request fields that are
            // well-formed but not satisfiable here. No keep_alive is untouched.
            if (has_keep_alive && SV.n_reg == 0) {
                char msg[384];
                snprintf(msg, sizeof(msg),
                         "keep_alive cannot be honored: with --parallel %d and "
                         "a single model the slots hold the model directly and "
                         "never join the registry, so there is no idle-unload "
                         "to schedule against and keep_alive:0 would free "
                         "nothing. Serve with --parallel 1 for keep_alive "
                         "support.",
                         SV.n_slots);
                send_error_detail(fd, 400, msg, "keep_alive",
                                  "keep_alive_unsupported");
                return;
            }
            resident_expect expect;
            if (!request_expect_resident(fd, req, &expect)) {
                return;
            }
            if (!already_routed &&
                try_affinity_handoff(s, fd, method, path, body, content_length,
                                     req, adapter)) {
                if (handed_off) *handed_off = true;
                return;
            }
            atomic_fetch_add(&SV.active_requests, 1);
            atomic_fetch_add(&SV.total_requests, 1);
            bool ok = true;
            // R10.12.3.3: a completion request takes its ids before the swap,
            // so a cancel by its X-Request-Id reaches it while its model
            // loads, and /health lists it as "loading" meanwhile. The exit
            // below gives them back whichever way the request ends.
            bool completion = !strcmp(path, "/v1/chat/completions") ||
                              !strcmp(path, "/v1/completions") ||
                              !strcmp(path, "/v1/responses") ||
                              !strcmp(path, "/v1/messages");
            bool claimed = !completion || server_request_claim(s, SV.n_reg > 0);
            int sw = !claimed ? 0
                : SV.n_reg > 0
                ? swap_to_expect(jv_str(jv_get(req, "model"), NULL), &expect, fd)
                : single_model_expect(&expect);
            if (completion) atomic_store(&s->rq_phase, 0);   // the swap is over
            if (!claimed) {
                send_error_detail(fd, 409, "another active request has this X-Request-Id",
                                  "X-Request-Id", "duplicate_request_id");
                ok = false;
            } else if (completion && atomic_load(&s->rq_cancel)) {
                // cancelled while its model loaded: a load that went on has
                // finished and stays resident; the prompt is never processed
                send_error_detail(fd, 409, "request cancelled (POST /v1/runner/requests/"
                                  "{id}/cancel) while its model loaded, before its "
                                  "prompt was processed", NULL, "cancelled");
                ok = false;
            } else if (sw == SWAP_EXPECT_MISMATCH || sw == SWAP_EXPECT_UNKNOWN) {
                // R10.12.2: say what IS resident, so the client can decide
                // without a second round trip
                bool res = false;
                unsigned long long g = provenance_load_generation(&res);
                char msg[256];
                snprintf(msg, sizeof msg,
                         sw == SWAP_EXPECT_UNKNOWN
                         ? "expect_resident could not be checked: the resident "
                           "model's digest is not known yet or its file changed "
                           "on disk (load_generation %llu); nothing was loaded"
                         : "expect_resident does not match what is resident "
                           "(load_generation %llu, %s); nothing was loaded",
                         g, res ? "a model is resident" : "no model is resident");
                send_error_detail(fd, 409, msg, "expect_resident",
                                  sw == SWAP_EXPECT_UNKNOWN
                                  ? "resident_identity_unknown"
                                  : "resident_mismatch");
                ok = false;
            } else if (SV.n_reg > 0) {
                if (sw == SWAP_LOAD_FAILED) {
                    send_error(fd, 500,
                               "model failed to load (registered but broken; see server log)");
                    ok = false;
                } else if (sw == SWAP_ENVELOPE_REFUSED) {
                    send_error(fd, 409,
                               "model refused: outside its measured envelope for "
                               "this runtime (see server log); start the server "
                               "with --force-uncertified to override");
                    ok = false;
                } else if (sw == SWAP_SIGNATURE_REFUSED) {
                    send_error_detail(fd, 409,
                                      "model refused by signature policy (see server log)",
                                      "model", "model_signature_refused");
                    ok = false;
                } else if (sw == SWAP_ABORTED) {
                    send_error(fd, 503,
                               "model load abandoned (unload or shutdown requested; retry)");
                    ok = false;
                } else if (sw < 0) {
                    send_error_detail(fd, 404,
                                      "unknown model (see /v1/models)",
                                      "model", "model_not_found");
                    ok = false;
                }
            } else if (!validate_single_model_request(fd, req)) {
                ok = false;
            }
            if (ok) ok = slot_use_adapter(s, adapter, fd);
            if (ok) {
                if (strcmp(path, "/v1/chat/completions") == 0) handle_chat(s, fd, req);
                else if (strcmp(path, "/v1/responses") == 0) handle_responses(s, fd, req);
                else if (strcmp(path, "/v1/messages") == 0) handle_messages(s, fd, req);
                else if (strcmp(path, "/v1/messages/count_tokens") == 0)
                    handle_count_tokens(s, fd, req);
                else if (strcmp(path, "/v1/embeddings") == 0) handle_embeddings(s, fd, req);
                else if (strcmp(path, "/v1/decide") == 0) handle_decide(s, fd, req);
                else if (strcmp(path, "/v1/systemone") == 0) handle_systemone(s, fd, req);
                else if (strcmp(path, "/v1/rerank") == 0) handle_rerank(s, fd, req);
                else if (strcmp(path, "/v1/runner/contexts") == 0)
                    handle_context_create(s, fd, req);
                else if (!strncmp(path, "/v1/runner/contexts/",
                                  sizeof("/v1/runner/contexts/") - 1))
                    handle_context_snapshot(s, fd, req, path);
                else if (!strncmp(path, "/v1/runner/sessions",
                                   sizeof("/v1/runner/sessions") - 1)) {
                    if (!sessions_dir())
                        send_error_detail(fd, 404, "sessions are off: start "
                                          "the server with --sessions DIR",
                                          NULL, "sessions_off");
                    else if (!strcmp(path, "/v1/runner/sessions"))
                        handle_session_start(s, fd, req);
                    else
                        handle_session_resume(s, fd, req, path);
                }
                else handle_completion(s, fd, req);
                // Ollama-style keep_alive: seconds of idle before the model
                // unloads (swap mode); 0 unloads now, negative pins forever. 0
                // is recorded, not acted on: the safe-point block below, which
                // POST /unload defers to, also frees the draft and the snapshots.
                if (has_keep_alive && SV.n_reg > 0) {
                    pthread_mutex_lock(&SV.swap_mu);
                    if (keep_alive == 0) SV.pending_unload = true;
                    else SV.ttl = keep_alive < 0 ? 0 : keep_alive;
                    pthread_mutex_unlock(&SV.swap_mu);
                }
            }
            // whatever way the handler left, this slot is no longer working
            atomic_store(&s->rq_phase, 0);
            s->e.stat_feed = s->e.stat_gen = NULL;
            server_request_end(s);
            // Drop the request from the count BEFORE the bookkeeping lock:
            // an /unload that saw this request active left pending_unload for
            // us, and the count must already be zero when we honour it.
            if (test_request_tail_ms()) plat_sleep_ms(test_request_tail_ms());
            if (s->wake_ready && SV.n_reg == 0 && SV.n_slots > 1) {
                pthread_mutex_lock(&SV.q.mu);
                bool was_fin = s->finishing;
                s->finishing = false;
                if (!SV.q.shutdown) s->draining = true;
                if (was_fin) pthread_cond_broadcast(&SV.q.cv);
                pthread_mutex_unlock(&SV.q.mu);
            }
            atomic_fetch_sub(&SV.active_requests, 1);
            if (SV.n_reg > 0) {
                bool unloaded = false;
                pthread_mutex_lock(&SV.swap_mu);
                SV.last_used = now_s();
                if (SV.pending_unload && !SV.loading &&
                    !atomic_load(&SV.active_requests)) {
                    unload_draft();
                    unload_resident();
                    SV.pending_unload = false;
                    unloaded = true;
                }
                pthread_mutex_unlock(&SV.swap_mu);
                if (unloaded) prefix_cache_clear();
            }
        }
    }
}

// the main thread's FP control state, which the slot threads take (fpenv.h)
static fpenv_t slot_fpenv;

static void *slot_worker(void *arg) {
    slot_t *s = arg;
    fpenv_set(slot_fpenv);
    for (;;) {
        double waited = 0;
        slot_handoff h = {0};
        h.fd = SOCK_INVALID;
        bool got_handoff = false;
        sock_t fd = q_pop_slot(s, &waited, &h, &got_handoff);
        if (fd == SOCK_INVALID && !got_handoff) return NULL;
        if (got_handoff) {
            s->queue_wait_s = h.queue_wait_s;
            s->req_t0 = h.req_t0;
            memcpy(s->cid_next, h.cid_next, sizeof s->cid_next);
            handle_parsed_post(s, h.fd, h.method, h.path, h.body,
                               h.content_length, h.req, h.adapter, true, NULL);
            jv_free(h.req);
            free(h.body);
            if (s->wake_ready && SV.n_reg == 0 && SV.n_slots > 1) {
                pthread_mutex_lock(&SV.q.mu);
                bool was_fin = s->finishing;
                s->finishing = false;
                if (!SV.q.shutdown && !s->has_handoff) s->draining = true;
                if (was_fin) pthread_cond_broadcast(&SV.q.cv);
                pthread_mutex_unlock(&SV.q.mu);
            }
            sock_close_drained(h.fd);
            continue;
        }
        s->queue_wait_s = waited;
        s->req_t0 = now_s();
        bool handed_off = false;
        handle_conn(s, fd, &handed_off);
        if (!handed_off) {
            if (s->wake_ready && SV.n_reg == 0 && SV.n_slots > 1) {
                pthread_mutex_lock(&SV.q.mu);
                bool was_fin = s->finishing;
                s->finishing = false;
                if (!SV.q.shutdown && !s->has_handoff) s->draining = true;
                if (was_fin) pthread_cond_broadcast(&SV.q.cv);
                pthread_mutex_unlock(&SV.q.mu);
            }
            // a refusal before the body was read leaves bytes in the receive
            // buffer; drain them so the reply leaves as FIN, never RST
            sock_close_drained(fd);
        }
    }
}

// answer tiny requests from the accept loop, so one long generation cannot block
// /health; POST /unload too (it defers under an active load or generation, and
// must not queue behind the work holding the memory), and prefix-cache telemetry
// and release, which have their own mutex. Everything else goes to a slot.
// Two rules keep this thread admitting connections:
//  1. Only answers that fit a socket buffer are written from here; a stored
//     Responses body, /metrics and the context listing take a slot.
//  2. Every write here carries the slot path's 30 s send timeout.
static bool accept_fastpath(sock_t fd) {
#ifndef _WIN32
    // POSIX fd_set is a fixed-size bitmask indexed by fd value; FD_SET on an
    // fd >= FD_SETSIZE is undefined behavior (out-of-bounds write). Windows
    // fd_set is a count-based array instead, so it isn't affected.
    if (fd >= FD_SETSIZE) return false;
#endif
    fd_set rs;
    struct timeval tv = { 0, 250000 }; // loopback data lands in <1ms
    FD_ZERO(&rs);
    FD_SET(fd, &rs);
    if (select(fd + 1, &rs, NULL, NULL, &tv) != 1) return false;
    char hdr[2048];
    int n = sock_peek(fd, hdr, sizeof(hdr) - 1);
    if (n <= 0) { sock_close(fd); return true; } // died before speaking
    hdr[n] = 0;
    // match the path plus the space HTTP/1.x always puts before the version,
    // so "GET /healthzzz" falls through to the slot path instead of being
    // misrouted here. Bare HTTP/0.9 "GET /health\r\n" (no version) won't
    // match, but neither curl nor the xyntetik watchdog send that, so it's
    // not worth the extra branch.
    bool health = !strncmp(hdr, "GET /health ", 12);
    bool models = !strncmp(hdr, "GET /v1/models ", 15);
    bool caps = !strncmp(hdr, "GET /v1/capabilities ", 21);
    bool unload = !strncmp(hdr, "POST /unload ", 13);
    bool pfx_stats = !strncmp(hdr, "GET /v1/runner/prefix-cache ",
                              sizeof("GET /v1/runner/prefix-cache ") - 1);
    bool pfx_clear = !strncmp(hdr, "POST /v1/runner/prefix-cache/clear ",
                              sizeof("POST /v1/runner/prefix-cache/clear ") - 1);
    bool prov = !strncmp(hdr, "GET /v1/runner/provenance ",
                         sizeof("GET /v1/runner/provenance ") - 1);
    // R10.12.3.2: a cancel must not queue behind the request it cancels; the
    // wait for the stop runs on a thread of its own, never this one
    bool cancel = !strncmp(hdr, "POST " CANCEL_PREFIX, sizeof("POST " CANCEL_PREFIX) - 1);
    // Deliberately NOT here: GET /metrics, GET /v1/runner/contexts and the
    // stored-response routes (rule 1 above); the slot path serves them.
    // The old spelling still has to reach a handler, or an operator's script
    // gets a 404 that says nothing. It is not answered here — it falls through
    // to the slot path, which replies 405 with the reason.
    if (!strncmp(hdr, "GET /unload ", 12)) return false;
    if (!health && !models && !caps && !unload && !pfx_stats && !pfx_clear &&
        !prov && !cancel)
        return false;
    // Keep the request untouched until framing says it is bodyless. A partial
    // header, an oversized header, malformed framing, and every declared body
    // are handed to a slot, whose bounded reader can consume the whole request
    // before replying. The accept thread therefore never waits for a client to
    // finish speaking, and never closes a body-bearing connection with bytes
    // unread (which would turn the close into RST and lose the response).
    char *header_end = strstr(hdr, "\r\n\r\n");
    if (!header_end) return false;
    char method[8] = {0}, path[256] = {0};
    char *first_header = NULL;
    size_t content_length = 0;
    if (!parse_request_line(hdr, method, path, &first_header) ||
        !parse_request_framing(first_header, header_end, &content_length) ||
        content_length > 32u * 1024 * 1024 ||
        !validate_request_authority(first_header, header_end) ||
        content_length > 0)
        return false;

    // MSG_PEEK proved the complete header is already buffered. Consume exactly
    // those bytes, never a following body or pipelined request, before closing.
    size_t header_n = (size_t)(header_end + 4 - hdr);
    size_t got = 0;
    while (got < header_n) {
        int r = sock_recv(fd, hdr + got, header_n - got);
        if (r <= 0) { sock_close(fd); return true; }
        got += (size_t)r;
    }
    sock_send_timeout(fd, 30.0);   // rule 2: a dead reader cannot hold this thread
    (void)method;
    char cancel_id[65];
    if (cancel && !cancel_path_id(path, cancel_id)) {
        send_error(fd, 404, "not found");
        sock_close(fd);
        return true;
    }
    if (cancel) {
        if (!handle_cancel(fd, path, true)) sock_close(fd);
        return true;
    }
    if (health)          send_health(fd);
    else if (models)     send_models(fd);
    else if (prov)       send_provenance(fd);
    else if (unload)     handle_unload(fd);
    else if (pfx_stats)  send_prefix_cache(fd);
    else if (pfx_clear) {
        prefix_cache_clear();
        if (VISION_CFG) runner_vision_cache_clear(VISION_CFG);
        send_prefix_cache(fd);
    } else {
        send_capabilities(fd);
    }
    sock_close(fd);
    return true;
}

// ---------------------------------------------------------------- entry

#ifndef _WIN32
// Atomics, not volatile sig_atomic_t: the stop is requested from a signal
// handler OR from another thread (an embedding caller, the swap-race test),
// and read by the accept loop's thread. sig_atomic_t is only defined across a
// handler and the thread it interrupted; between threads it is a data race
// (ThreadSanitizer, 2026-10-10). A lock-free atomic is async-signal-safe too.
static atomic_int stop_requested;
static atomic_int listener_fd = -1;
// When the first stop arrived (plat_now, microseconds; clock_gettime is
// async-signal-safe) and which signal brought it: the drain's two bounds are
// measured from it, and a drain that hits its hard bound exits with 128 plus
// that signal.
static atomic_llong stop_at_us;
static atomic_int stop_sig = SIGTERM;

void server_request_stop(void) {
    // A second signal is the operator overruling the drain: exit now. _exit is
    // async-signal-safe (128+SIGINT — the shell's convention for a Ctrl-C kill),
    // where the alternative on a pinned drain was reaching for SIGKILL.
    if (atomic_exchange(&stop_requested, 1)) _exit(130);
    atomic_store(&stop_at_us, (long long)(plat_now() * 1e6));
    // exchange: a handler and a thread racing here close the listener once
    int fd = atomic_exchange(&listener_fd, -1);
    if (fd >= 0) {
        // shutdown() BEFORE close(): SIGTERM may land on any thread, and on Linux
        // closing the descriptor does not wake a thread already parked in
        // accept(); shutdown() does, and both calls are async-signal-safe.
        shutdown(fd, SHUT_RDWR);
        close(fd);
    }
}

static void stop_handler(int sig) {
    if (!atomic_load(&stop_requested)) atomic_store(&stop_sig, sig);
    server_request_stop();
}

static void install_stop_handlers(void) {
    struct sigaction sa = {0};
    sa.sa_handler = stop_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
}

// Between the handlers installing and the listener publishing there is nothing
// a signal can close, so startup polls this at its long stops (model loads)
// and abandons the launch instead of serving a request nobody wants anymore.
static bool stop_was_requested(void) { return atomic_load(&stop_requested) != 0; }
#else
// Windows port of the same design: stop flag + listener close + drain +
// second-signal escalation, via SetConsoleCtrlHandler. The handler runs on
// its own thread (not an async-signal context), so plain volatile stores and
// closesocket() are safe here.
static volatile LONG win_stop_requested;
static volatile SOCKET win_listener_socket = INVALID_SOCKET;

static atomic_llong stop_at_us;
static atomic_int stop_sig = 2;   // a console control event is Windows' SIGINT

void server_request_stop(void) {
    if (InterlockedExchange(&win_stop_requested, 1)) _exit(130);
    atomic_store(&stop_at_us, (long long)(plat_now() * 1e6));
    SOCKET s = win_listener_socket;
    if (s != INVALID_SOCKET) {
        win_listener_socket = INVALID_SOCKET;
        closesocket(s); // wakes accept()
    }
}

static BOOL WINAPI win_stop_handler(DWORD ctrl_type) {
    switch (ctrl_type) {
    case CTRL_C_EVENT:
    case CTRL_BREAK_EVENT:
    case CTRL_CLOSE_EVENT:
    case CTRL_SHUTDOWN_EVENT: {
        // A second Ctrl-C is the operator overruling the drain: exit now,
        // with the shell's 128+SIGINT convention for parity with POSIX.
        server_request_stop();
        if (ctrl_type == CTRL_CLOSE_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT) {
            // Returning from these lets Windows terminate the process
            // immediately; hold the handler thread briefly so the drain in
            // main gets its window (Windows grants ~5s on close).
            Sleep(4000);
        }
        return TRUE; // handled: keep running so the drain can finish
    }
    default:
        return FALSE;
    }
}

static void install_stop_handlers(void) {
    win_stop_requested = 0;
    win_listener_socket = INVALID_SOCKET;
    SetConsoleCtrlHandler(win_stop_handler, TRUE);
}

static bool stop_was_requested(void) { return win_stop_requested != 0; }
#endif

// The drain's two bounds, in seconds after the first stop request.
// GRACE: an active request may finish on its own; past it every request's stop
// predicate answers true, so a generating turn returns what it has
// (finish_detail "shutdown") and one still in its prompt gets 503. 2 s fits
// a supervisor's 3 s SIGTERM-then-SIGKILL stop.
// HARD: requests stop only between steps (a half forward would leave KV a reuse
// could trust), and one step can take minutes; past this the process exits.
// It watches all of server_run's shutdown (teardown writes too), owes nothing
// to stdio (drain_note), and ends with the run that armed it (drain_owner): a
// process may serve again (tests/test_server_restart.c). Nothing after
// server_run returns may block on output: the server writes only to unbuffered
// stderr, so exit() has nothing left to flush. docs/server-notes.md.
static atomic_llong drain_grace_us = 2000000LL,
                    drain_hard_us  = 10000000LL,
                    drain_late_us  = 0LL;
static _Atomic(const char *) drain_stage;   // static strings, safe for the watchdog to read
#define DRAIN_FIRING UINT_MAX     // drain_owner once a watchdog has claimed the exit
static atomic_uint drain_owner, drain_runs;

double server_drain_deadline(void) {
    long long t = atomic_load(&stop_at_us);
    return t ? t / 1e6 + (double)atomic_load(&drain_grace_us) / 1e6 : 0;
}

// The test hooks shorten both bounds (RUNNER_TEST_DRAIN_GRACE_MS,
// RUNNER_TEST_DRAIN_HARD_MS), the way RUNNER_TEST_STEP_DELAY_MS slows a step.
// RUNNER_TEST_DRAIN_LATE_MS wakes the watchdog that much late, as a shared
// runner's timers do: nothing else makes that happen on demand.
static void drain_bounds_init(void) {
    const char *g = getenv("RUNNER_TEST_DRAIN_GRACE_MS");
    const char *h = getenv("RUNNER_TEST_DRAIN_HARD_MS");
    atomic_store(&drain_grace_us, g && *g ? (long long)(atof(g) * 1000.0 + 0.5) : 2000000LL);
    atomic_store(&drain_hard_us,  h && *h ? (long long)(atof(h) * 1000.0 + 0.5) : 10000000LL);
    const char *l = getenv("RUNNER_TEST_DRAIN_LATE_MS");
    atomic_store(&drain_late_us,  l && *l ? (long long)(atof(l) * 1000.0 + 0.5) : 0LL);
    atomic_store(&stop_at_us, 0);
    atomic_store(&drain_stage, "admission");
}

// The watchdog's last line, written on a thread of its own with write(2).
// stderr may be a full pipe, or another thread may be parked inside fprintf
// on it holding the stream's lock; through stdio, either parks the watchdog
// with it. The note and its wait must fit INSIDE the hard stop budget.
static char drain_note_text[160];
static atomic_int drain_note_sent;

static void *drain_note(void *arg) {
    (void)arg;
    const char *p = drain_note_text;
    size_t left = strlen(p);
    while (left > 0) {
#ifdef _WIN32
        int n = _write(2, p, (unsigned)left);
#else
        ssize_t n = write(2, p, left);
#endif
        if (n <= 0) break;
        p += n;
        left -= (size_t)n;
    }
    atomic_store(&drain_note_sent, 1);
    return NULL;
}

// arg: the number of the server_run whose stop this watchdog bounds
static void *drain_watchdog(void *arg) {
    unsigned me = (unsigned)(uintptr_t)arg;
    if (atomic_load(&drain_owner) != me) return NULL;
    double hard = (double)atomic_load(&drain_hard_us) / 1e6;
    double late = (double)atomic_load(&drain_late_us) / 1e6;
    // Armed before serving: an accept-path handler, a full queue, or the
    // rejection of queued clients can block before the worker joins begin.
    long long t;
    while (!(t = atomic_load(&stop_at_us))) {
        if (atomic_load(&drain_owner) != me) return NULL;
        // This loop runs for the server's whole life, so it wakes rarely. The
        // deadline is absolute: a late wake costs the budget nothing.
        plat_sleep_ms(hard < 1 ? 10 : 100);
    }
    // The diagnostic and the exit fit inside the bound, with room for timers that
    // run late, whatever the budget. On a shared macOS runner a 10 ms sleep overshot
    // by 26 ms at the median and 90 ms at worst, and the note started 154 ms late,
    // so a 50 ms margin ended 2 stops of 8 past ten seconds and lost the note on a
    // short budget. The note gets the reserve and the exit is due halfway through
    // it: 9 s and 9.5 s at the real bound. A budget too short for 0.4 s reserves
    // half of itself, leaving the rest for the drain.
    double reserve = hard >= 2 ? 1.0 : hard / 2 < 0.4 ? hard / 2 : 0.4;
    double margin = reserve / 2;
    double until = t / 1e6 + hard, note_at = until - reserve;
    for (;;) {
        if (atomic_load(&drain_owner) != me) return NULL;   // that run shut down in time
        double left = note_at - plat_now();
        if (left <= 0) break;
        plat_sleep_ms(left > 0.1 ? 100 : (int)(left * 1000) + 1);
    }
    if (late > 0) plat_sleep_ms((int)(late * 1000));
    // claim the exit, unless the run released its bound at this very moment
    unsigned owner = me;
    if (!atomic_compare_exchange_strong(&drain_owner, &owner, DRAIN_FIRING)) return NULL;
    snprintf(drain_note_text, sizeof drain_note_text,
             "shutdown: %s still active within the %g s stop budget; exiting without waiting\n",
             atomic_load(&drain_stage), hard);
    pthread_t th;
    if (pthread_create(&th, NULL, drain_note, NULL) == 0) {
        pthread_detach(th);
        // A note that started late still gets a turn, or the exit would beat the
        // thread to the write; the bound caps that. A blocked note earns no more.
        double now = plat_now(), stop = until - margin;
        if (stop < now + 0.05) stop = now + 0.05 < until ? now + 0.05 : until;
        while (!atomic_load(&drain_note_sent)) {
            plat_sleep_ms(10);
            if (plat_now() + 0.01 >= stop) break;
        }
    }
    _exit(128 + atomic_load(&stop_sig));
}

static struct {
    const char *const *names, *const *paths;
    int   n;
    float scale;
} ADAPTER_CFG;

static bool WM_CFG_ON;
static wm_key WM_CFG;

static bool DRAFT_OFF_CFG;

void server_set_draft_off(bool off) { DRAFT_OFF_CFG = off; }

void server_set_watermark(const wm_key *key) {
    memcpy(&WM_CFG, key, sizeof WM_CFG);
    WM_CFG_ON = true;
}

void server_set_vision(struct runner_vision_model *vm) { VISION_CFG = vm; }

void server_set_adapters(const char *const *names, const char *const *paths,
                         int n, float scale) {
    ADAPTER_CFG.names = names;
    ADAPTER_CFG.paths = paths;
    ADAPTER_CFG.n = n;
    ADAPTER_CFG.scale = scale;
}

// Load the configured adapters against the preloaded model (R8.6). They run on
// the host hooks, so a slot with a device path refuses them; a swap set
// refuses them too, since the geometry they were parsed against would change
// under them.
static bool load_adapters(const model_t *base) {
    if (ADAPTER_CFG.n == 0) return true;
    if (!base) {
        fprintf(stderr, "error: --adapter needs one model served by path "
                "(-m model.gguf), not a name=path registry\n");
        return false;
    }
#ifndef RUNNER_GPU_CUDA
    for (int i = 0; i < SV.n_slots; i++)
        if (SV.slots[i].m && SV.slots[i].m->gpu) {
            fprintf(stderr, "error: --adapter runs on the CPU hooks; slot %d "
                    "has a device path (serve with --gpu off)\n", i);
            return false;
        }
#endif
    if (ADAPTER_CFG.n > RUNNER_MAX_ADAPTERS) {
        fprintf(stderr, "error: at most %d --adapter\n", RUNNER_MAX_ADAPTERS);
        return false;
    }
    for (int i = 0; i < ADAPTER_CFG.n; i++) {
        adapter_entry *a = &SV.adapters[i];
        snprintf(a->name, sizeof a->name, "%s", ADAPTER_CFG.names[i]);
        snprintf(a->path, sizeof a->path, "%s", ADAPTER_CFG.paths[i]);
        for (int j = 0; j < i; j++)
            if (!strcmp(SV.adapters[j].name, a->name)) {
                fprintf(stderr, "error: duplicate --adapter name '%s'\n", a->name);
                return false;
            }
        if (!envelope_file_sha256(a->path, a->sha256)) {
            fprintf(stderr, "error: cannot read adapter %s\n", a->path);
            return false;
        }
        // R1.2.3: each adapter answers to the operator's trusted key like
        // the model does, from its own PATH.sig
        oms_policy apol = { NULL, SV.signing.pubkey_path, SV.signing.required };
        oms_result ar;
        memset(&ar, 0, sizeof ar);
        if (!oms_check_artifact(a->path, &apol, "adapter", &ar)) return false;
        a->sig_json[0] = 0;
        if (ar.status[0]) oms_result_json(&ar, a->sig_json, sizeof a->sig_json);
        a->set = model_lora_set_load(SV.slots[0].m, a->path, ADAPTER_CFG.scale);
        if (!a->set) return false;
        SV.n_adapters = i + 1;
    }
    return true;
}

// Everything a server run holds once its threads are gone (engines, models,
// tokenizer, adapters, queue, slots), released alike for a normal shutdown and
// every refusal before the serving loop, so it reads the state as it is: slots
// not made yet, a model never loaded, a swap runtime never started.
// R3.82.6: whether a slot's model holds device state. Inkling's engine keeps
// its own CUDA handle and leaves m->gpu NULL, and counts its stacks instead.
static bool slot_on_device(const model_t *m) {
    int total = 0;
    return m && (m->gpu != NULL || model_experts_on_host(m, &total) >= 0);
}

// R3.82.6: two slots on the same side of the device can still run two routes:
// another split, other experts on the host, another KV form. The route is the
// receipt's (model_route_text: backend, device, the split and the experts on
// the host, Inkling's stacks included, KV, the backend's detail, the build),
// and slot 0's is every slot's. They share it by construction where the slots
// share one placement: CUDA slots of a file with an identity reuse one upload
// (cuda.c shared_acquire, shared_matches), and Inkling's join one placement by
// key (inkling2_model.c, r->placed = sh->placed). A CUDA slot without a file
// identity builds its own upload and re-decides its split (split_guard said so
// and served on), and an init that fails under --cpu-moe auto retries with
// fewer expert banks on the device (model.c): either can place a slot apart.
// This compares, so no slot serves on a route slot 0 does not.
static bool slot_same_route(const model_t *m0, const model_t *mi, int i) {
    char a[1024], b[1024];
    model_route_text(m0, a, sizeof a);
    model_route_text(mi, b, sizeof b);
    if (!strcmp(a, b)) return true;
    // name the fields that differ (model_route_text's order)
    static const char *const field[] = {
        "backend", "device",
        "layers on the device/layers/MoE layers/MoE layers with experts on the host/hot expert slots",
        "KV", "backend detail", "build", "codegen", "CPU activation", "weights", "compiler",
        "source and binary", "device routes" };
    const int nf = (int)(sizeof field / sizeof *field);
    char said[1536] = "";
    size_t n = 0;
    const char *p = a, *q = b;
    for (int f = 0; f < nf && n < sizeof said; f++) {
        const size_t la = strcspn(p, "|"), lb = strcspn(q, "|");
        if (la != lb || strncmp(p, q, la) != 0) {
            int w = snprintf(said + n, sizeof said - n, "%s%s: slot 0 '%.*s', slot %d '%.*s'", n ? "; " : "",
                             field[f], (int)la, p, i, (int)lb, q);
            if (w > 0) n += (size_t)w;
        }
        p += la + (p[la] == '|');
        q += lb + (q[lb] == '|');
    }
    fprintf(stderr, "error: slot %d does not run the route slot 0 runs (%s); two routes would answer the "
                    "same request differently, so the start ends here\n", i, n ? said : "the route records differ");
    return false;
}

// R3.82.6: a slot that does not run where slot 0 runs ends the start. Each
// slot after the first loads its own device instance (its KV, scratch and
// state beside the shared weights); one whose instance could not be allocated
// fell back to the CPU, and up to 1.24.0 the server kept it, said only the
// driver's "out of memory" line at the start, and served every request that
// slot took on the CPU: one request in N at another route's speed, and on a
// file whose two routes differ in the last bits, another route's bytes. It
// ends the start now, naming the slot and, where the backend counts them,
// what its buffers needed and what was free. Both directions are a mismatch
// (slot 0 refused and a later slot placed is the same fault reversed); every
// slot on the CPU, by choice or because slot 0's load fell back as a
// one-slot load does, is one route and serves.
static bool slot_route_matches(const model_t *m0, const model_t *mi, int i) {
    const bool d0 = slot_on_device(m0), di = slot_on_device(mi);
    if (d0 == di) return slot_same_route(m0, mi, i);
    uint64_t need = 0, avail = 0, refused = 0;
    const char *what = NULL;
    if (d0 && gpu_instance_shortfall(&need, &avail, &what, &refused))
        fprintf(stderr, "error: slot %d could not get its device state: its buffers need %.1f MB on the device "
                        "and %.1f MB was free (%s, %.2f MB, was refused). Slot 0 runs on the device, and a slot "
                        "on the CPU would answer its share of the requests on another route; the start ends "
                        "here (fewer slots with --parallel, or a smaller -c, may fit)\n",
                i, need / 1e6, avail / 1e6, what ? what : "?", refused / 1e6);
    else if (d0)
        fprintf(stderr, "error: slot %d could not get its device state (see the gpu: lines above). Slot 0 "
                        "runs on the device, and a slot on the CPU would answer its share of the requests on "
                        "another route; the start ends here\n", i);
    else
        fprintf(stderr, "error: slot %d runs on the device but slot 0 could not get its device state (see the "
                        "gpu: lines above); slots on two routes would answer the same request differently, "
                        "so the start ends here\n", i);
    return false;
}

static void serve_release(model_t *base, tokenizer *tok) {
    int n = SV.slots ? SV.n_slots : 0;
    // the caller's model sits in slot 0 once startup placed it there
    bool base_placed = n > 0 && base && SV.slots[0].m == base;
    for (int i = 0; i < n; i++) {
        if (SV.slots[i].has_handoff) {
            jv_free(SV.slots[i].handoff.req);
            free(SV.slots[i].handoff.body);
            if (SV.slots[i].handoff.fd != SOCK_INVALID)
                sock_close_drained(SV.slots[i].handoff.fd);
            SV.slots[i].has_handoff = false;
        }
        if (SV.slots[i].wake_ready) {
            pthread_cond_destroy(&SV.slots[i].wake_cv);
            SV.slots[i].wake_ready = false;
        }
        engine_release(&SV.slots[i].e);
        free(SV.slots[i].hint_buf);
        SV.slots[i].hint_buf = NULL;
    }
    if (SV.n_reg > 0) {
        if (SV.swap_ready) pthread_mutex_lock(&SV.swap_mu);
        unload_draft();
        unload_resident();
        if (SV.swap_ready) {
            pthread_mutex_unlock(&SV.swap_mu);
            pthread_mutex_destroy(&SV.swap_mu);
            SV.swap_ready = false;
        }
    } else {
        provenance_note_unload();
        if (tok) tokenizer_free(tok);
        for (int i = 0; i < n; i++) {
            model_t *draft = SV.slots[i].e.dm;
            if (draft) { model_free(draft); free(draft); SV.slots[i].e.dm = NULL; }
            if (!SV.slots[i].m) continue;
            model_free(SV.slots[i].m);
            if (i > 0) free(SV.slots[i].m);
            SV.slots[i].m = NULL;
        }
        if (base && !base_placed) model_free(base);
    }
    prefix_cache_clear();
    // the slots' models are gone; nothing borrows an adapter any more
    for (int i = 0; i < SV.n_adapters; i++) model_lora_set_free(SV.adapters[i].set);
    SV.n_adapters = 0;
    if (SV.q_ready) {
        pthread_cond_destroy(&SV.q.cv);
        pthread_mutex_destroy(&SV.q.mu);
        SV.q_ready = false;
    }
    free(SV.slots);
    SV.slots = NULL;
}

// A start that ends before the serving loop, refused or stopped by a signal:
// only the TTL reaper can be running (slot workers, the scheduler and the
// cancel thread start after the last such exit), so it is stopped and joined
// and the run's state released. Returns rc for the caller to return.
static int serve_start_end(model_t *base, tokenizer *tok, int rc) {
    SV.start_refused = true;
    atomic_store(&SV.shutdown, true);
    if (SV.reaper_started) {
        pthread_join(SV.reaper_th, NULL);
        SV.reaper_started = false;
    }
    serve_release(base, tok);
    return rc;
}

int server_run(model_t *base, tokenizer *tok, const char *model_path,
               const model_params *mp, sampler defaults,
               const sampler_override *ov, int port, int parallel,
               int n_threads, int ttl, const char *draft_path, int draft_k,
               bool draft_lookup, int reasoning_budget,
               const char *reasoning_budget_message, float reasoning_temp,
               bool loop_guard, bool ignore_eos,
               int tmpl_override,
               bool force_uncertified, const oms_policy *signing) {
    sock_init();
    // The shared server state lives for this call: several fields are only ever
    // set (q.shutdown, shutdown, load_cancel, reaper_started), so a second
    // server_run would start shut down. Reset here; tests/test_server_restart.c
    // serves twice. An explicit lifetime, not per instance: two servers in one
    // process would still share it.
    memset(&SV, 0, sizeof(SV));
    // no model is resident until one is placed: a refusal before that point
    // must not read the zeroed index as "entry 0 is loaded" (serve_release)
    resident_store(-1);
    // the answering thread of a previous run in this process is joined (R6.68.22)
    cancel_queue = NULL;
    cancel_thread_on = cancel_thread_stop = false;
    if (!plat_random(SV.id_seed, sizeof SV.id_seed)) {
        fprintf(stderr, "error: the OS random generator is unavailable, and a "
                "response id must not be guessable\n");
        return serve_start_end(base, tok, 1);
    }
#ifndef _WIN32
    atomic_store(&stop_requested, 0);
    atomic_store(&listener_fd, -1);
#endif
    drain_bounds_init();
    install_stop_handlers(); // resets the stop flag + listener on both platforms
    provenance_init();       // the executable's digest, once, before serving
    respstore_reset_from_env();   // an in-memory store lives with the server
    SV.ignore_eos = ignore_eos;
    // Measured-envelope enforcement for swapped-in models. registry.c resolves
    // the backend from each loaded model, since an available GPU may be unused
    // after --gpu off or a model-specific fallback.
    SV.force_uncertified = force_uncertified;
    if (signing) SV.signing = *signing;
    // Set before anything can load a model: registry.c reads it on every swap
    // and reload, so a forced template survives /unload and --ttl instead of
    // being detected away at the next request.
    SV.tmpl_override = tmpl_override;
    if (ov) SV.ov = *ov;
    // `defaults` arrives already resolved against the preloaded model; in swap
    // mode there is no model yet and swap_to resolves per load
    if (base) {
        char ident[256];
        sampler_ident(gguf_get_str(&base->gf, "general.name", NULL),
                      base->path, ident, sizeof(ident));
        // The template beats the name when they disagree (see sample.h).
        // tok is not needed: its probes are the fallback for a model with no
        // template text, and a model with no template text has only its name
        // to be identified by anyway.
        int preset_tmpl = tmpl_override >= 0 ? tmpl_override
                        : template_detect(gguf_get_str(&base->gf,
                                          "tokenizer.chat_template", NULL), NULL);
        SV.preset_name = sampler_preset_for(base->arch, ident, preset_tmpl)->name;
    } else {
        SV.preset_name = NULL;
    }
    if (parallel < 1) parallel = 1;
    if (parallel > 16) parallel = 16;
    // One named model is not a swap set: `-m name=path` pins the /v1/models id
    // and must not cost the caller --parallel slots. With one entry there is
    // nothing to swap to, so the registry gives way, not the slots; decided
    // here, ahead of swap_mode, so the --ttl default, the --draft refusal and
    // the registry setup see it.
    char single_path[sizeof(SV.reg[0].path)];
    const char *forced_name = NULL;
    const char *eq1 = strchr(model_path, '=');
    if (eq1 && parallel > 1 && !strchr(model_path, ',') &&
        eq1 != model_path && eq1[1] &&
        (size_t)(eq1 - model_path) < sizeof(SV.reg[0].name) &&
        strlen(eq1 + 1) < sizeof(single_path)) {
        static char single_name[sizeof(SV.reg[0].name)];
        snprintf(single_name, sizeof(single_name), "%.*s",
                 (int)(eq1 - model_path), model_path);
        snprintf(single_path, sizeof(single_path), "%s", eq1 + 1);
        forced_name = single_name;
        model_path  = single_path;
        fprintf(stderr,
                "note: one model named '%s' with --parallel %d — serving it on"
                " %d slots. /unload and --ttl are swap-mode features and need"
                " more than one model.\n",
                forced_name, parallel, parallel);
    }

    bool swap_mode = strchr(model_path, '=') != NULL;
    if (ttl < 0) ttl = swap_mode ? 300 : 0; // single-model default: never unload
    SV.draft_requested = draft_path != NULL || mp->mtp || draft_lookup;
    SV.draft_off = DRAFT_OFF_CFG;
    SV.draft_source = NULL;
    if (draft_lookup && swap_mode) {
        fprintf(stderr, "note: --draft-lookup needs a single served model; "
                "ignoring it in swap mode\n");
        SV.draft_note = "the prompt lookup needs a single served model; "
                        "ignored in swap mode";
        draft_lookup = false;
    }
    // RI-2 slice 2 (owner 2026-10-02): this one is a contradiction the
    // command line itself states, so it refuses at startup instead of
    // serving without the draft. The other fallbacks stay notes: a draft
    // refused at load (vocabulary, offload, memory) is a fact about the
    // environment, and `-m name=path --parallel N` keeping its slots is a
    // trade users rely on.
    if (draft_path && swap_mode) {
        fprintf(stderr, "error: --draft needs a single served model, and -m "
                "names a swap registry; serve one model with --draft, or "
                "drop --draft\n");
        return serve_start_end(base, tok, 1);
    }

    // "name=path,name2=path2" enables swap mode: one resident model,
    // loaded per request's "model" field, unloaded after ttl idle seconds
    if (strchr(model_path, '=')) {
        // Validate every limit and reject the whole spec with an exact reason
        // rather than silently truncating a name/path (which can collide or
        // select the wrong file) or dropping entries past the cap (RNR-014).
        const int max_reg = (int)(sizeof(SV.reg) / sizeof(SV.reg[0]));
        char tmp[4096];
        size_t spec_len = strlen(model_path);
        if (spec_len >= sizeof(tmp)) {
            fprintf(stderr, "error: -m registry spec is too long (max %zu bytes)\n",
                    sizeof(tmp) - 1);
            return serve_start_end(base, tok, 1);
        }
        // strtok() skips empty fields. Reject them before tokenizing so a
        // malformed registry cannot silently turn into a different one.
        if (model_path[0] == ',' || model_path[spec_len - 1] == ',' ||
            strstr(model_path, ",,")) {
            fprintf(stderr, "error: -m registry spec contains an empty entry\n");
            return serve_start_end(base, tok, 1);
        }
        snprintf(tmp, sizeof(tmp), "%s", model_path);
        for (char *tk = strtok(tmp, ","); tk; tk = strtok(NULL, ",")) {
            if (SV.n_reg >= max_reg) {
                fprintf(stderr, "error: too many models in -m (max %d)\n", max_reg);
                return serve_start_end(base, tok, 1);
            }
            char *eq = strchr(tk, '=');
            if (!eq) { fprintf(stderr, "error: bad registry entry '%s' (want name=path)\n", tk); return serve_start_end(base, tok, 1); }
            *eq = 0;
            const char *nm = tk, *pth = eq + 1;
            if (!*nm || !*pth) {
                fprintf(stderr, "error: registry entry '%s=%s' has an empty name or path\n", nm, pth);
                return serve_start_end(base, tok, 1);
            }
            if (strlen(nm) >= sizeof(SV.reg[0].name)) {
                fprintf(stderr, "error: model name '%s' is too long (max %zu chars)\n",
                        nm, sizeof(SV.reg[0].name) - 1);
                return serve_start_end(base, tok, 1);
            }
            if (strlen(pth) >= sizeof(SV.reg[0].path)) {
                fprintf(stderr, "error: model path for '%s' is too long (max %zu chars)\n",
                        nm, sizeof(SV.reg[0].path) - 1);
                return serve_start_end(base, tok, 1);
            }
            for (int j = 0; j < SV.n_reg; j++)
                if (!strcmp(SV.reg[j].name, nm)) {
                    fprintf(stderr, "error: duplicate model name '%s' in -m\n", nm);
                    return serve_start_end(base, tok, 1);
                }
            snprintf(SV.reg[SV.n_reg].name, sizeof(SV.reg[0].name), "%s", nm);
            snprintf(SV.reg[SV.n_reg].path, sizeof(SV.reg[0].path), "%s", pth);
            if (!plat_file_readable(SV.reg[SV.n_reg].path)) {
                fprintf(stderr, "error: cannot read %s\n", SV.reg[SV.n_reg].path);
                return serve_start_end(base, tok, 1);
            }
            SV.n_reg++;
        }
        // --chat-template names ONE template and a real swap set detects one per
        // model, so several entries refuse it rather than apply it to all or
        // none; checked here, where the entry count is known (a one-entry
        // `-m name=path` takes it).
        if (SV.n_reg > 1 && tmpl_override >= 0) {
            fprintf(stderr,
                    "error: --chat-template cannot be used with a swap set "
                    "(-m \"name=path,name2=path2\"): it names one template and "
                    "the set holds %d models, each detecting its own. Serve "
                    "that model on its own instance to force its template.\n",
                    SV.n_reg);
            return serve_start_end(base, tok, 1);
        }
        if (parallel > 1) {
            fprintf(stderr, "note: model swapping uses a single inference slot; "
                    "ignoring --parallel %d\n", parallel);
        }
        parallel = SV.n_reg > 0 ? 1 : parallel;
        resident_store(-1);
    }

    int threads_per_slot = n_threads / parallel;
    if (threads_per_slot < 1) threads_per_slot = 1;
    int shared_pool_threads = n_threads;   // the slots' shared pool (see below), for the banner

    // R19.17.1: a split set goes by the set's name (its first part's file) whichever part opened it, so /v1/models
    // and the capabilities name one model; a single file keeps its own name
    static char set_first[4096];
    uint32_t set_parts = 1;
    const bool is_set = SV.n_reg == 0 && !forced_name &&
                        gguf_set_name(model_path, set_first, sizeof set_first, &set_parts, NULL) && set_parts > 1;
    SV.model_name = SV.n_reg > 0 ? SV.reg[0].name
                  : forced_name  ? forced_name
                  : is_set       ? plat_path_base(set_first)
                                 : plat_path_base(model_path);
    SV.file_name = is_set ? plat_path_base(model_path) : NULL;
    SV.n_predict_cap = 1024;
    SV.reasoning_budget = reasoning_budget;
    SV.reasoning_budget_message = reasoning_budget_message;
    SV.loop_guard = loop_guard;
    SV.wm_on = WM_CFG_ON;
    if (WM_CFG_ON) {
        SV.wm_key = WM_CFG;
        fprintf(stderr, "watermark: sampled output is marked (%s, key id %s)\n",
                WM_SCHEME, SV.wm_key.id);
    }
    SV.reasoning_temp_set = reasoning_temp >= 0.0f;
    SV.reasoning_temp = reasoning_temp >= 0.0f ? reasoning_temp : 0.0f;
    SV.q.limit = (int)(sizeof(SV.q.fds) / sizeof(sock_t));
    // a queue bound may only lower the fixed fd capacity, never raise it
    SV.q.limit = (int)env_i64("RUNNER_MAX_QUEUE", 1, SV.q.limit, SV.q.limit);
    // a bad timeout must not silently become 0 (which disables the deadline)
    SV.req_timeout = env_f64("RUNNER_REQUEST_TIMEOUT", 0.0, 1e9, SV.req_timeout);
    // Shared, forkable prompt prefixes. Sized in host RAM rather than as a
    // fraction of anything, because its useful size is set by the *traffic*
    // (how many distinct system/tool/schema blocks the agents on this box
    // use); unset, each loaded model then raises it to hold one of its own
    // full-context entries (prefix_cache_fit_model, R4.26.13).
    {
        uint64_t mb  = env_u64("RUNNER_PREFIX_CACHE_MB", 0, 1u << 20, 512);
        double   cache_ttl = env_f64("RUNNER_PREFIX_CACHE_TTL", 0.0, 1e9, 600.0);
        prefix_cache_configure((size_t)mb * 1024 * 1024, cache_ttl);
    }
    context_store(base ? base->n_ctx : mp->n_ctx);
    SV.n_slots = parallel;
    SV.slots = calloc(parallel, sizeof(slot_t));
    if (!SV.slots) {
        fprintf(stderr, "error: cannot allocate server slots\n");
        return serve_start_end(base, tok, 1);
    }
    if (pthread_mutex_init(&SV.q.mu, NULL) != 0) {
        fprintf(stderr, "error: cannot initialize server queue mutex\n");
        return serve_start_end(base, tok, 1);
    }
    if (pthread_cond_init(&SV.q.cv, NULL) != 0) {
        fprintf(stderr, "error: cannot initialize server queue condition\n");
        pthread_mutex_destroy(&SV.q.mu);
        return serve_start_end(base, tok, 1);
    }
    SV.q_ready = true;
    for (int i = 0; i < parallel; i++) {
        SV.slots[i].handoff.fd = SOCK_INVALID;
        if (pthread_cond_init(&SV.slots[i].wake_cv, NULL) != 0) {
            fprintf(stderr, "error: cannot initialize slot wake condition\n");
            return serve_start_end(base, tok, 1);
        }
        SV.slots[i].wake_ready = true;
    }

    if (SV.n_reg > 0) {
        // swap mode: models are loaded on demand
        slot_t *s = &SV.slots[0];
        s->id = 0;
        s->smp = defaults;
        s->smp_base = defaults;
        if (!init_swap_runtime(mp, n_threads, ttl)) return serve_start_end(base, tok, 1);
    } else {
        int tmpl = SV.tmpl_override >= 0
                 ? SV.tmpl_override
                 : template_detect(gguf_get_str(&base->gf,
                                                "tokenizer.chat_template", NULL),
                                   tok);
        // Announced, because a forced template changes every prompt this
        // server renders and the operator asked for it explicitly. Detection
        // stays quiet: it is the default and nobody chose it.
        if (SV.tmpl_override >= 0)
            fprintf(stderr, "chat template: %s (forced by --chat-template)\n",
                    template_name(tmpl));
        model_params slot_mp = *mp;
        slot_mp.verbose = false;
        // every slot shares ONE pool of n_threads (tpool_run serializes, so
        // forwards interleave a matvec at a time); a slot's own load-time
        // pool is a single thread and is replaced right after the load
        slot_mp.n_threads = 1;
        // a reservation is a budget for the server, and every slot pays its
        // own KV cache out of it -- see the auto-fit in model_alloc_runtime
        slot_mp.n_seq = parallel;
        // sibling slots and per-slot drafts load synchronously on the startup
        // thread while slots 0..i-1 are already held; never self-wait on them
        slot_mp.vram_sibling_slot = true;
        if (base->nemochonk) slot_mp.nc_weights_from = base;
        // each slot gets its share of the CPU-forced fallback cap too
        slot_mp.cpu_fallback_threads = 0;   // the shared pool below is sized once, from the server's count
        tpool *shared_pool = NULL;

        for (int i = 0; i < parallel; i++) {
            // a Ctrl-C during a multi-slot load means "don't start": honour it
            // between loads rather than serving with the flag silently set
            if (stop_was_requested()) {
                fprintf(stderr, "shutdown requested during startup — exiting\n");
                return serve_start_end(base, tok, 0);
            }
            slot_t *s = &SV.slots[i];
            s->id = i;
            s->tok = tok;
            s->tmpl = tmpl;
            s->smp = defaults;
            s->smp.rng = defaults.rng ^ (0x9E3779B97F4A7C15ull * (unsigned)(i + 1));
            SV.base_rng = defaults.rng;
            if (i == 0) {
                s->m = base;
                // the caller's model is the resident one from here on. With
                // several slots there is no registry, and the index stays at
                // entry 0 as it always was there: /v1/capabilities and the
                // models list read it to say a model is loaded. (It was 0 from
                // the state's reset until R6.68.39 made that -1 so a refused
                // start could not read it as a loaded model.)
                resident_store(0);
                // mirror model_load's CPU-forced bump: the shared pool would
                // otherwise silently undo it
                int pool_threads = tpool_shared_threads(
                    n_threads, parallel, plat_cpu_count(),
                    base->qwen35 ? mp->cpu_fallback_threads : 0);
                shared_pool_threads = pool_threads;
                shared_pool = model_tpool_create(base, pool_threads);
                if (!shared_pool) {
                    fprintf(stderr, "error: cannot create the slots' thread pool\n");
                    return serve_start_end(base, tok, 1);
                }
                tpool_destroy(base->tp); // replace the single-thread load pool
                base->tp = shared_pool;
            } else {
                s->m = calloc(1, sizeof(model_t));
                if (!s->m) {
                    fprintf(stderr, "error: cannot allocate slot %d model\n", i);
                    return serve_start_end(base, tok, 1);
                }
                // the signature before the load (R6.68.79), as for slot 0
                bool loaded = oms_check_model(model_path, &SV.signing, NULL) &&
                              model_load(s->m, model_path, &slot_mp);
                if (!loaded) {
                    fprintf(stderr, "error: failed to load slot %d\n", i);
                    // a load that failed released its own model, and one the
                    // signature refused never began; only the container is
                    // left, and the release must not free it twice
                    free(s->m); s->m = NULL;
                    return serve_start_end(base, tok, 1);
                }
                tpool_destroy(s->m->tp);    // the single-thread load pool
                tpool_retain(shared_pool);
                s->m->tp = shared_pool;
                // R3.82.6: every slot runs where slot 0 runs, or the start ends
                if (!slot_route_matches(SV.slots[0].m, s->m, i))
                    return serve_start_end(base, tok, 1);
            }
            template_bind_think_tags(tmpl, &s->m->think_open, &s->m->think_close);
            template_bind_tokenizer(tmpl, s->tok);
            template_bind_split_tags(tmpl, s->tok, s->m->think_open, &s->m->split_open,
                                     &s->m->split_close);
            if (VISION_CFG) s->m->vision = VISION_CFG;
            if (!slot_engine_init(s)) {
                fprintf(stderr, "error: out of memory initializing slot %d engine\n", i);
                return serve_start_end(base, tok, 1);
            }
            prefix_cache_fit_model(s->m);   // R4.26.13: once per model; it only raises
            // CLI generation applies this after engine_init; server slots are
            // separate engines and must receive the same process-level flag.
            s->e.ignore_eos = ignore_eos;
            if (draft_path) {
                // per-slot draft context: each slot owns a full draft KV;
                // weights dedupe through the page cache like slot models
                s->e.dm = spec_draft_load(draft_path, s->m, &slot_mp);
                if (s->e.dm) s->e.draft_k = draft_k;
            }
            if (mp->mtp) {
                if (!model_mtp_ready(s->m)) {
                    if (s->m->ink2)
                        fprintf(stderr, "error: --mtp is not supported on inkling2_loop models\n");
                    else
                        fprintf(stderr, "error: --mtp: slot %d needs the CPU "
                                        "path (rerun with --gpu off)\n", i);
                    return serve_start_end(base, tok, 1);
                }
                s->e.mtp_on = true;
                s->e.draft_k = draft_k;
            }
            if (draft_lookup) {
                if (s->m->ink2 || !model_spec_verify_ok(s->m)) {
                    if (s->m->ink2)
                        fprintf(stderr, "error: --draft-lookup is not supported on inkling2_loop models\n");
                    else
                        fprintf(stderr, "error: --draft-lookup: slot %d needs "
                                        "host-readable hidden work (rerun with "
                                        "--gpu off)\n", i);
                    return serve_start_end(base, tok, 1);
                }
                s->e.lookup_on = true;
                s->e.draft_k = draft_k;
            }
        }

        if (draft_path) {
            bool any_draft = false;
            for (int i = 0; i < parallel; i++)
                any_draft |= SV.slots[i].e.dm != NULL;
            if (!any_draft)
                SV.draft_note = "the draft was refused at load; see the "
                                "startup log for the gate that rejected it";
        }

        if (parallel == 1) {
            // join the registry machinery so POST /unload frees the resident
            // model (the next request lazily reloads it) and --ttl works.
            // slot 0's containers are the caller's; borrowed avoids freeing
            // them on the first unload
            snprintf(SV.reg[0].name, sizeof(SV.reg[0].name), "%s", SV.model_name);
            snprintf(SV.reg[0].path, sizeof(SV.reg[0].path), "%s", model_path);
            SV.reg[0].tmpl = tmpl;
            SV.model_name = SV.reg[0].name;
            SV.n_reg = 1;
            SV.single = true;
            SV.borrowed = true;
            resident_store(0);
            SV.last_used = now_s();
            SV.draft = SV.slots[0].e.dm;
            SV.draft_k = draft_k;
            SV.draft_source = SV.draft ? "model" : mp->mtp ? "mtp"
                            : draft_lookup ? "lookup" : NULL;
            // a draft the gates rejected at startup stays rejected: only a
            // draft that actually served is worth reloading after /unload
            if (SV.draft) SV.draft_path = draft_path;
            if (!init_swap_runtime(mp, threads_per_slot, ttl)) return serve_start_end(base, tok, 1);
        }
    }

    for (int i = 0; i < SV.n_slots; i++) SV.slots[i].adapter = -1;
    if (!load_adapters(base)) return serve_start_end(base, tok, 1);

    // last long stop is behind us; a signal from here on is either caught
    // right now or by the published listener below
    if (stop_was_requested()) {
        fprintf(stderr, "shutdown requested during startup — exiting\n");
        return serve_start_end(base, tok, 0);
    }

    sock_t lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd == SOCK_INVALID) {
        fprintf(stderr, "error: cannot create server socket\n");
        return serve_start_end(base, tok, 1);
    }
    int one = 1;
#ifdef _WIN32
    // Not SO_REUSEADDR: on Windows that lets a second process bind a port in
    // use. Both then listen, the second gets no request, and when the first
    // goes its clients are reset. Exclusive also keeps another process from
    // taking this port over; a restart straight after serving still binds.
    setsockopt(lfd, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&one, sizeof(one));
#else
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, sizeof(one));
#endif
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        fprintf(stderr, "error: cannot bind 127.0.0.1:%d: is another server on this port? "
                "(%s)\n", port, sock_errstr());
        sock_close(lfd);
        return serve_start_end(base, tok, 1);
    }
    if (listen(lfd, 64) != 0) {
        fprintf(stderr, "error: cannot listen on 127.0.0.1:%d (%s)\n", port,
                sock_errstr());
        sock_close(lfd);
        return serve_start_end(base, tok, 1);
    }
#ifndef _WIN32
    atomic_store(&listener_fd, (int)lfd);
#else
    win_listener_socket = lfd;
#endif

    // Every slot's model exists now, which is the only precondition the batch
    // has. Declining is not an error: sched_generate then runs the untouched
    // solo path, which is what a single slot, swap mode, or a backend without
    // batched kernels all get.
    sched_start();

    slot_fpenv = fpenv_get();
    for (int i = 0; i < parallel; i++) {
        if (pthread_create(&SV.slots[i].th, NULL, slot_worker, &SV.slots[i]) != 0) {
            fprintf(stderr, "error: cannot start server slot %d\n", i);
            sock_close(lfd);
            return 1;
        }
    }

    // Watch from admission through teardown, including output and queued
    // client cleanup. Starting after queue_shutdown left those waits unbound.
    unsigned drain_run = atomic_fetch_add(&drain_runs, 1) + 1;
    if (drain_run == 0 || drain_run == DRAIN_FIRING)
        drain_run = atomic_fetch_add(&drain_runs, 2) + 2;
    atomic_store(&drain_owner, drain_run);
    atomic_store(&drain_note_sent, 0);
    pthread_t wd;
    if (pthread_create(&wd, NULL, drain_watchdog, (void *)(uintptr_t)drain_run) != 0) {
        // cannot serve with an unenforceable stop contract
        fprintf(stderr, "server: cannot start the stop watchdog thread\n");
        _exit(1);
    }
    pthread_detach(wd);

    if (SV.n_reg > 0 && !SV.single)
        fprintf(stderr,
                "server listening on http://127.0.0.1:%d — %d models, swap on demand"
                " (ttl %ds)\n",
                port, SV.n_reg, SV.ttl);
    else if (parallel > 1 && sched_batch_engaged())
        fprintf(stderr,
                "server listening on http://127.0.0.1:%d — %d slots sharing %d threads, "
                "continuous batching\n",
                port, parallel, shared_pool_threads);
    else if (parallel > 1)
        fprintf(stderr,
                "server listening on http://127.0.0.1:%d — %d slots sharing %d threads, "
                "batching off (%s)\n",
                port, parallel, shared_pool_threads, sched_batch_decline_reason());
    else
        fprintf(stderr,
                "server listening on http://127.0.0.1:%d — 1 slot sharing %d threads\n",
                port, shared_pool_threads);
    fputs("  POST /v1/chat/completions | POST /v1/responses | POST /v1/completions\n"
          "  POST /v1/embeddings | POST /v1/rerank | POST /v1/messages"
          " | POST /v1/messages/count_tokens\n"
          "  GET /v1/models | GET /v1/capabilities | GET /health | GET /metrics\n"
          "  GET /v1/runner/prefix-cache | POST /v1/runner/prefix-cache/clear"
          " | POST /unload\n"
          "  GET /v1/runner/provenance | POST /v1/runner/contexts"
          " | GET /v1/runner/contexts | DELETE /v1/runner/contexts/{id}"
          " | POST /v1/runner/contexts/{id}/snapshot\n"
          "  GET /v1/responses/{id} | GET /v1/responses/{id}/input_items"
          " | DELETE /v1/responses/{id}\n", stderr);

    // Say it in the banner, not only at init.
    //
    // A backend that cannot run this model's exact expert variant prints its
    // reason from gpu_init(), which scrolls past above the load line and is
    // easy to miss. The banner is the last thing on screen when a server comes
    // up, so the CPU-expert placement belongs here too.
    // Backends that count host expert stacks report their placement. The
    // generic CPU note uses the same device check as the route report.
    const model_t *m0 = SV.n_slots > 0 ? SV.slots[0].m : NULL;
    int n_stacks = 0;
    const int n_host = m0 && m0->n_expert > 0 ? model_experts_on_host(m0, &n_stacks) : -1;
    if (m0 && m0->n_expert > 0 && n_host < 0 && !model_uses_gpu(m0))
        fprintf(stderr,
                "  note: this is a sparse-MoE model and its experts are running"
                " on the CPU — expect a fraction of dense throughput\n");
    else if (n_host > 0)
        fprintf(stderr, "  note: this is a sparse-MoE model and %d of its %d expert stacks run on the CPU; expect a "
                        "fraction of the device's throughput\n", n_host, n_stacks);

    for (;;) {
        // covers the race where the signal landed after the socket-creation
        // check but before listener_fd published: the handler had no fd to
        // close, so accept() would block forever with the flag already set.
        // A signal landing after this check finds listener_fd published and
        // closes it, so accept() fails; no window remains.
        if (stop_was_requested()) break;
        sock_t cfd = accept(lfd, NULL, NULL);
        if (cfd == SOCK_INVALID) {
#ifndef _WIN32
            if (atomic_load(&stop_requested)) break;
#else
            if (win_stop_requested) break;
#endif
            if (errno == EINTR) continue;
            break;
        }
        if (!accept_fastpath(cfd)) q_push(cfd);
    }
    // Stop admission first, fail work that has not started, then allow active
    // requests to finish before dismantling the scheduler and model state.
#ifndef _WIN32
    if (atomic_exchange(&listener_fd, -1) >= 0)   // not already closed by the stop
        sock_close(lfd);
#else
    if (win_listener_socket != INVALID_SOCKET) {
        win_listener_socket = INVALID_SOCKET;
        sock_close(lfd);
    }
#endif
    // A loop that ended without a stop request (the listener failed) drains
    // by the same bounds. The watchdog is already watching before this work.
    if (!atomic_load(&stop_at_us)) atomic_store(&stop_at_us, (long long)(plat_now() * 1e6));
    queue_shutdown();
    // A worker parked in a --wait-for-vram queue would pin the joins below
    // for up to the full wait; the load gives up at its next poll instead.
    atomic_store(&SV.load_cancel, 1);
    atomic_store(&drain_stage, "slot drain/join");
    for (int i = 0; i < parallel; i++) pthread_join(SV.slots[i].th, NULL);
    atomic_store(&drain_stage, "scheduler join");
    sched_shutdown();
    atomic_store(&SV.shutdown, true);
    atomic_store(&drain_stage, "reaper join");
    if (SV.reaper_started) pthread_join(SV.reaper_th, NULL);
    // R6.68.9, R6.68.22: the answering thread sees SV.shutdown at its next
    // poll, answers every cancel still queued and leaves; the slots are freed
    // only after it is joined (a waiter used to read them freed: a stop or an
    // in-process restart during a cancel). A ticket whose request never ended
    // goes with its slot.
    atomic_store(&drain_stage, "cancel waiters");
    pthread_mutex_lock(&rq_ids_mu);
    cancel_thread_stop = true;
    bool cancel_join = cancel_thread_on;
    pthread_mutex_unlock(&rq_ids_mu);
    if (cancel_join) pthread_join(cancel_thread, NULL);
    pthread_mutex_lock(&rq_ids_mu);
    cancel_thread_on = false;
    pthread_mutex_unlock(&rq_ids_mu);
    pthread_mutex_lock(&rq_ids_mu);
    for (int i = 0; i < parallel; i++) {
        ticket_drop_locked(SV.slots[i].rq_ticket);
        SV.slots[i].rq_ticket = NULL;
    }
    pthread_mutex_unlock(&rq_ids_mu);

    atomic_store(&drain_stage, "model unload");
    serve_release(base, tok);
    // The shutdown is complete: release the bound, so its watchdog returns
    // and the process, or the next server_run in it, lives on. If the
    // watchdog claimed the exit a moment ago, it is about to _exit, and
    // returning now would hand the caller a clean stop that is not one.
    unsigned owner = drain_run;
    if (!atomic_compare_exchange_strong(&drain_owner, &owner, 0))
        for (;;) plat_sleep_ms(100);
    return 0;
}
