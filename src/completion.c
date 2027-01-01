// Generation and wire framing. Lifted out of server.c (RNR-019); see completion.h.
#include "completion.h"
#include "vision.h"
#include "fpclass.h"
#include "respstore.h"
#include "gpu.h"
#include "build_arch.h"
#include "provenance.h"
#include "receipts.h"
#include "kvsnap.h"
#include "compat.h"
#include "envelope.h"

#include "http.h"
#include "scheduler.h"

#include <errno.h>
#include <pthread.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ---------------------------------------------------------------- generation

typedef struct {
    sbuf  out;          // accumulated completion text
    sbuf  reason;       // accumulated reasoning text (thinking-tag models)
    int   fd;
    bool  stream;       // SSE mode
    bool  dead;         // client went away
    char  id[48];
    int   api;          // API_* — the dialect this response is framed in
    bool  omit_reasoning; // Anthropic thinking.display == "omitted"
    think_split ts;     // thinking-tag splitter (pass-through when untagged)
    // OpenAI "stop" sequences: matched against the content channel only
    // (reasoning text must not trigger a client's stop strings)
    const char **stop_strs; // borrowed from the request jv, valid all request
    int   n_stop;
    sbuf  hold;         // held-back tail that may still begin a stop match
    bool  stopped;      // a stop sequence matched; excluded from output
    engine *eng;        // the generating engine, so a stop match can truncate
                        // its constrained document to what was delivered
    const char *stop_hit; // which one matched (Anthropic reports it back)
    long  created;      // stamped once: every chunk of a stream reports the
                        // same creation time, as the buffered body does
    bool  role_sent;    // "role":"assistant" is emitted on the first delta only
    // strict tool envelope, streaming: the generated document is demuxed into
    // content and tool_calls deltas as it arrives, so the envelope itself is
    // never what the client receives
    tool_stream tsx;
    bool  tsx_on;
    // the buffered parse-only map closed a call by the next one's opener
    // (R2.10); the streamed turn reads tsx.implicit_close
    bool  tool_implicit;
    int   tool_index;   // OpenAI tool_calls[].index; one call per turn for now
    // Responses streaming: the typed events are ordered and each one carries a
    // monotonic sequence_number, so the emitter is a small state machine over
    // "which item / content part is currently open" rather than a formatter.
    long  seq;          // next sequence_number
    int   output_index; // index of the item being streamed
    bool  item_open;    // an output_item.added has no matching .done yet
    bool  part_open;    // likewise for content_part.added
    char  item_id[48];  // id of the open item (msg_/fc_)
    sbuf  item_text;    // its text so far, replayed in the .done events
    const char *item_kind; // "message" or "function_call"
    char *call_name;    // function_call name, once known (owned)
    // items are accumulated as they complete so the terminal event can report
    // the same `output[]` a buffered request would have returned; a client
    // that only reads response.completed must not see a different turn than
    // one that followed the deltas
    sbuf  out_items;
    sbuf  out_text;     // the `output_text` aggregate (assistant text only)
    tool_turn_order m15_order;   // Muse-Glimmer-1.5 buffered: the turn's text and calls in order
    const jv *m15_ns_tools;      // Muse-Glimmer-1.5 on /v1/responses: the request's tools, whose namespaces name calls
    // status to close the *last* item with. An item that ends because another
    // one starts did finish; one that ends because generation was cut short
    // did not, and must say so — a client rendering output[] without reading
    // the response status would otherwise show a truncated message as whole.
    const char *close_status;
    // A multi-byte character can span two generated tokens, and a delta is
    // escaped on its own — so each half would be an ill-formed sequence and
    // get replaced with U+FFFD, destroying a character the buffered path
    // renders correctly. Hold an incomplete trailing sequence back here and
    // prepend it to the next delta. Indexed by channel (0 = text,
    // 1 = reasoning) so the two streams cannot splice each other's bytes.
    // At most 3 bytes can ever be pending: a 4-byte sequence missing one.
    char  u8_pend[2][4];
    int   u8_pend_n[2];
    // the same hold for a streamed tool call's argument bytes
    char  a8_pend[4];
    int   a8_pend_n;
    // Reasoning accounting for the Responses `usage` block. Counted per
    // TOKEN, not per emit: one token can be split across channels by the
    // think splitter, and a token that contributed any reasoning bytes is a
    // reasoning token (the convention the field is read under). Counting
    // emits instead would over-count a token that straddles the boundary.
    int   reason_tokens;
    bool  tok_had_reasoning;
    // now_s() at the first visible (non-reasoning) byte, 0 until then: the
    // "first visible response" stage of the request telemetry
    double first_visible_t;
    // R4.8: the prompt's teacher-forced scores and its token ids, when echo
    // with logprobs or prompt_logprobs asked for them (owned)
    prompt_scores ps;
    int32_t *ptoks;
    // R4.12.19: the runner_telemetry.repeated_tool_calls array, when a call
    // this turn emitted repeats one already in the conversation (owned)
    char *repeat_json;
    // R1.2.2: every byte the engine emitted, before any splitting, for the
    // receipt (what --verify's replay compares against); only when on
    bool  raw_on;
    // R4.12.19: the same record kept for a streamed turn that has no receipt,
    // so the closing chunk can say which delivered calls repeat an earlier one
    bool  calls_on;
    sbuf  raw;
    // R1.1.2: the calls the turn delivered, as the receipt records them
    // ({"name","arguments"} objects, comma-separated), when raw_on
    sbuf  calls;
    int   n_calls;
    bool  call_open;   // a streamed call begun and not yet ended
    // R2.2: the offset in `out` at which the engine's closer took over (-1:
    // the model finished the document), so the turn can say which fields the
    // closer wrote. `out` is the document: what the content channel delivered.
    long  close_at;
    // R3.36: a stream written under the device turn goes through `wq`, which
    // cannot block; what the client has not taken is written after the turn.
    // too_slow: it fell STREAM_OUT_CAP behind and the generation was stopped.
    bool  out_on;
    bool  too_slow;
    stream_out wq;
} gen_ctx;

typedef struct {
    sock_t fd;
    bool  *dead; // shared with the write path's existing failure verdict
    // The request's wall-clock bound, or 0. Prefill polls this predicate
    // between chunks and decode polls it per step, so carrying the deadline
    // here is what makes the timeout cover the WHOLE request rather than only
    // the part after the prompt was processed: the bound was computed before
    // any work but was previously handed only to the decode loop, so a long
    // enough prompt overran its own timeout by the entire prefill.
    double deadline;
    bool   timed_out; // stopped by the deadline, not by a vanished client
    bool   shut_down; // stopped by the server's drain (server_drain_deadline)
    atomic_int *cancel; // R10.12.3.2: set by POST /v1/runner/requests/{id}/cancel
    bool   cancelled;  // stopped by that cancel
} client_stop;

static bool request_should_stop(void *ud) {
    client_stop *s = ud;
    if (*s->dead) return true;
    // A cancel is answerable like a deadline: the caller is still there, and
    // gets what was generated with the reason (R10.12.3.2)
    if (s->cancel && atomic_load(s->cancel)) {
        s->cancelled = true;
        return true;
    }
    // Deadline before the peer probe: a timed-out request is answerable (the
    // caller is still there and is owed a status), a disconnected one is not,
    // and conflating them would answer a live client's timeout as if nobody
    // were listening.
    if (s->deadline > 0 && now_s() >= s->deadline) {
        s->timed_out = true;
        return true;
    }
    // The server is stopping and the drain's grace is over: end the request
    // the way a deadline does, so the drain is bounded by the grace plus one
    // step rather than by the longest active request (server.c,
    // drain_grace_s). The caller is still there and is owed an answer.
    double drain = server_drain_deadline();
    if (drain > 0 && now_s() >= drain) {
        s->shut_down = true;
        return true;
    }
    if (sock_peer_closed(s->fd)) *s->dead = true;
    return *s->dead;
}

// common prefix of every streamed chunk. `created` and `model` are required by
// the ChatCompletionChunk schema and strictly-validating SDKs reject a chunk
// without them, so they are written here rather than per call site.
static void chunk_open(gen_ctx *g, sbuf *c) {
    sb_fmt(c, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":\"",
           g->id, g->api == API_CHAT ? "chat.completion.chunk" : "text_completion",
           g->created);
    sb_esc(c, SV.model_name, strlen(SV.model_name));
    sb_lit(c, "\",\"choices\":[{\"index\":0,");
}

// Every byte of a stream leaves here. False is a client that is gone. A client
// cut off for being too slow is still there and is owed the terminator, so that
// is not a failed write: the frames after the cut are dropped whole.
static bool stream_write(gen_ctx *g, const char *s, size_t n) {
    if (!g->out_on) return send_all(g->fd, s, n);
    if (g->too_slow) return true;
    int r = stream_out_write(&g->wq, g->fd, s, n);
    if (r == STREAM_OUT_FULL) g->too_slow = true;
    return r != STREAM_OUT_GONE;
}

// What a write tells the generation. The cut stops it only while the queue is
// in use: after the drain the terminator is ordinary writes, and they must go.
static int stream_stops(const gen_ctx *g) {
    return g->dead || (g->out_on && g->too_slow) ? 1 : 0;
}

// frame one built chunk body as an SSE event and push it; a failed send marks
// the client gone, which is what aborts generation upstream
static int chunk_send(gen_ctx *g, sbuf *c) {
    sbuf sse = {0};
    sb_fmt(&sse, "data: %s\n\n", c->s ? c->s : "");
    if (c->failed || sse.failed || !stream_write(g, sse.s, sse.n)) g->dead = true;
    free(c->s);
    free(sse.s);
    return stream_stops(g);
}

// One token's rendered piece for the logprob tables: the decoded bytes, or
// under the completions `special_tokens` opt-in the spelling of a control
// token, the same rule the text follows (decode_piece in engine.c), so
// `tokens`, `text_offset` and `text` agree.
static int lp_piece(slot_t *s, engine *e, int id, char *tb, size_t cap) {
    int n = tok_decode(s->tok, id, tb, (int)cap);
    if (n == 0 && e->render_special && tok_is_control(s->tok, id)) {
        const char *sp = tok_raw(s->tok, id);
        n = sp ? (int)strlen(sp) : 0;
        if (n >= (int)cap) n = (int)cap - 1;
        if (n > 0) memcpy(tb, sp, (size_t)n);
    }
    return n;
}

// One position's alternatives as the OpenAI string->float map. A JSON object
// must not repeat a key, yet lone partial UTF-8 bytes all escape to "\ufffd":
// candidates whose ESCAPED spelling matches merge at the first one's place,
// carrying the log of their summed probability. `top_token_ids` keeps every id.
static void append_top_map(sbuf *r, slot_t *s, engine *e, const lp_alt *row, int cnt) {
    char tb[512];
    sbuf key[20] = {{0}};
    int n = 0;
    while (n < cnt && n < 20 && row[n].id >= 0) {
        int tn = lp_piece(s, e, row[n].id, tb, sizeof(tb));
        sb_esc(&key[n], tb, (size_t)tn);
        n++;
    }
    sb_lit(r, "{");
    bool first = true;
    for (int j = 0; j < n; j++) {
        bool seen = false;
        for (int k = 0; k < j && !seen; k++)
            seen = key[k].n == key[j].n &&
                   (key[j].n == 0 || memcmp(key[k].s, key[j].s, key[j].n) == 0);
        if (seen) continue;
        double mx = row[j].lp, sum = 0.0;
        for (int k = j + 1; k < n; k++)
            if (row[k].lp > mx) mx = row[k].lp;
        for (int k = j; k < n; k++)
            if (key[k].n == key[j].n &&
                (key[j].n == 0 || memcmp(key[k].s, key[j].s, key[j].n) == 0))
                sum += exp(row[k].lp - mx);
        if (!first) sb_lit(r, ",");
        first = false;
        sb_lit(r, "\"");
        if (key[j].n) sb_put(r, key[j].s, key[j].n);
        sb_lit(r, "\":");
        sb_num9(r, mx + log(sum));
    }
    sb_lit(r, "}");
    for (int j = 0; j < n; j++) free(key[j].s);
}

// The terminator a generation stopped on. finish_reason "stop" covers a stop
// string, a clean end and every stop TOKEN alike, and Muse's two closers
// (<|eom|>, <|eot|>) mean different things to a harness (lab finding
// 2026-09-22). When the turn ended on a token, its id and spelling ride
// beside finish_reason on the OpenAI surfaces, buffered and on the final
// chunk; a stop-string, budget or constraint end carries neither.
static const char *inkling_ended_turn_header(const slot_t *s, const engine *e, bool chat) {
    if (!chat || s->tmpl != TMPL_INKLING2 || !e->hit_stop || e->stop_id < 0) return NULL;
    const char *sp = tok_raw(s->tok, e->stop_id);
    return template_is_inkling_turn_header(sp) ? sp : NULL;
}

static void append_stop_token(sbuf *r, slot_t *s, engine *e) {
    if (!e->hit_stop || e->stop_id < 0) return;
    const char *sp = tok_raw(s->tok, e->stop_id);
    sb_fmt(r, ",\"stop_token_id\":%d,\"stop_token\":\"", e->stop_id);
    if (sp) sb_esc(r, sp, strlen(sp));
    sb_lit(r, "\"");
    // The stop's own decision, when logprobs were asked for. It rides here
    // rather than inside `logprobs`, whose entries align one-to-one with the
    // emitted text and must not gain one for a token that decodes to nothing
    // (engine.h, stop_lp_at). Without it a position whose greedy pick is a
    // stop returns no distribution at all, so a fidelity comparison drops it
    // -- and a ONE-SIDED stop, the case worth catching, disappears from both
    // the agreement and the KLD statistics (lab, 2026-09-25).
    if (e->stop_lp_at < 0) return;
    sb_lit(r, ",\"stop_logprobs\":{\"logprob\":");
    sb_num9(r, e->stop_lp);
    sb_lit(r, ",\"top_logprobs\":");
    append_top_map(r, s, e, &e->lp_top[(size_t)e->stop_lp_at * e->lp_n], e->lp_n);
    sb_lit(r, ",\"top_token_ids\":[");
    for (int j = 0; j < e->lp_n; j++) {
        const lp_alt *a = &e->lp_top[(size_t)e->stop_lp_at * e->lp_n + j];
        if (a->id < 0) break;
        if (j) sb_lit(r, ",");
        sb_fmt(r, "%d", a->id);
    }
    sb_lit(r, "],\"top_token_logprobs\":[");
    for (int j = 0; j < e->lp_n; j++) {
        const lp_alt *a = &e->lp_top[(size_t)e->stop_lp_at * e->lp_n + j];
        if (a->id < 0) break;
        if (j) sb_lit(r, ",");
        sb_num9(r, a->lp);
    }
    sb_lit(r, "]}");
}

static void append_chat_logprobs(sbuf *r, slot_t *s, engine *e) {
    char tb[512];
    sb_lit(r, "\"logprobs\":{\"content\":[");
    for (int i = 0; i < e->lp_count; i++) {
        if (i) sb_lit(r, ",");
        int tn = lp_piece(s, e, e->lp_ids[i], tb, sizeof(tb));
        sb_lit(r, "{\"token\":\"");
        sb_esc(r, tb, tn);
        sb_lit(r, "\",\"logprob\":");
        sb_num9(r, e->lp_chosen[i]);
        sb_lit(r, ",\"top_logprobs\":[");
        for (int j = 0; j < e->lp_n; j++) {
            const lp_alt *a = &e->lp_top[(size_t)i * e->lp_n + j];
            if (a->id < 0) break;
            if (j) sb_lit(r, ",");
            tn = lp_piece(s, e, a->id, tb, sizeof(tb));
            sb_lit(r, "{\"token\":\"");
            sb_esc(r, tb, tn);
            sb_lit(r, "\",\"logprob\":");
            sb_num9(r, a->lp);
            sb_lit(r, "}");
        }
        sb_lit(r, "]}");
    }
    sb_lit(r, "]}");
}

// Legacy text logprobs. `pg` non-NULL puts echo's prompt entries first (R4.8):
// the first prompt token has nothing before it, so its logprob and
// alternatives are null, as OpenAI's echo spells them; `prompt_alts` is the
// request's alternative count for those entries (the generated ones use the
// engine's own table, e->lp_n).
static void append_text_logprobs(sbuf *r, slot_t *s, engine *e,
                                 const gen_ctx *pg, int prompt_alts) {
    char tb[512];
    int offset = 0;
    int np = pg && pg->ptoks ? pg->ps.n : 0;
    int pa = prompt_alts < (pg ? pg->ps.top_n : 0) ? prompt_alts
           : pg ? pg->ps.top_n : 0;
    sb_lit(r, "\"logprobs\":{\"tokens\":[");
    for (int i = 0; i < np + e->lp_count; i++) {
        if (i) sb_lit(r, ",");
        int id = i < np ? pg->ptoks[i] : e->lp_ids[i - np];
        int tn = lp_piece(s, e, id, tb, sizeof(tb));
        sb_lit(r, "\""); sb_esc(r, tb, tn); sb_lit(r, "\"");
    }
    // Ids alongside the rendered pieces. Two distinct ids can decode to the
    // same string (and control tokens render differently across engines), so
    // anything comparing our output to another runtime's needs the id to tell
    // "same token" from "same text" — scripts/token_divergence.py does.
    sb_lit(r, "],\"token_ids\":[");
    for (int i = 0; i < np + e->lp_count; i++) {
        if (i) sb_lit(r, ",");
        sb_fmt(r, "%d", i < np ? pg->ptoks[i] : e->lp_ids[i - np]);
    }
    sb_lit(r, "],\"token_logprobs\":[");
    for (int i = 0; i < np + e->lp_count; i++) {
        if (i) sb_lit(r, ",");
        if (i == 0 && np) sb_lit(r, "null");
        else sb_num9(r, i < np ? pg->ps.lp[i] : e->lp_chosen[i - np]);
    }
    sb_lit(r, "],\"top_logprobs\":[");
    for (int i = 0; i < np + e->lp_count; i++) {
        if (i) sb_lit(r, ",");
        if (i == 0 && np) { sb_lit(r, "null"); continue; }
        const lp_alt *row = i < np ? &pg->ps.top[(size_t)i * pg->ps.top_n]
                                   : &e->lp_top[(size_t)(i - np) * e->lp_n];
        append_top_map(r, s, e, row, i < np ? pa : e->lp_n);
    }
    // The OpenAI top_logprobs shape is a string->float map with nowhere to put
    // an id, so the ids ride in a parallel array in the same order.
    sb_lit(r, "],\"top_token_ids\":[");
    for (int i = 0; i < np + e->lp_count; i++) {
        if (i) sb_lit(r, ",");
        if (i == 0 && np) { sb_lit(r, "null"); continue; }
        const lp_alt *row = i < np ? &pg->ps.top[(size_t)i * pg->ps.top_n]
                                   : &e->lp_top[(size_t)(i - np) * e->lp_n];
        int cnt = i < np ? pa : e->lp_n;
        sb_lit(r, "[");
        for (int j = 0; j < cnt; j++) {
            const lp_alt *a = &row[j];
            if (a->id < 0) break;
            if (j) sb_lit(r, ",");
            sb_fmt(r, "%d", a->id);
        }
        sb_lit(r, "]");
    }
    // Each id's own logprob, aligned with top_token_ids. top_logprobs merges
    // candidates that share a spelling (append_top_map), so this is the only
    // place an id-keyed comparison finds every candidate's number.
    sb_lit(r, "],\"top_token_logprobs\":[");
    for (int i = 0; i < np + e->lp_count; i++) {
        if (i) sb_lit(r, ",");
        if (i == 0 && np) { sb_lit(r, "null"); continue; }
        const lp_alt *row = i < np ? &pg->ps.top[(size_t)i * pg->ps.top_n]
                                   : &e->lp_top[(size_t)(i - np) * e->lp_n];
        int cnt = i < np ? pa : e->lp_n;
        sb_lit(r, "[");
        for (int j = 0; j < cnt; j++) {
            const lp_alt *a = &row[j];
            if (a->id < 0) break;
            if (j) sb_lit(r, ",");
            sb_num9(r, a->lp);
        }
        sb_lit(r, "]");
    }
    sb_lit(r, "],\"text_offset\":[");
    for (int i = 0; i < np + e->lp_count; i++) {
        if (i) sb_lit(r, ",");
        sb_fmt(r, "%d", offset);
        offset += lp_piece(s, e, i < np ? pg->ptoks[i] : e->lp_ids[i - np],
                           tb, sizeof(tb));
    }
    sb_lit(r, "]}");
}

static void completion_cleanup(engine *e, snode *schema, gen_ctx *g) {
    engine_set_stop(e, NULL, NULL);
    engine_set_request_stops(e, NULL, 0);
    e->schema = NULL;
    free((void *)e->smp->script);
    e->smp->script = NULL;
    e->smp->script_n = e->smp->script_at = 0;
    e->smp->script_fault = false;
    e->emit_think_prelude = false;
    e->constraint_includes_prelude = false;
    e->render_special = false;
    e->n_spell = 0;
    e->spell_think = false;
    // R10.31: a request's ignore_eos is its own; the slot goes back to the server's default
    e->ignore_eos = SV.ignore_eos;
    schema_free(schema);
    if (e->m && e->m->mm_turn) {
        model_mm_clear(e->m);
        engine_reset(e);
    }
    if (g) {
        tool_stream_free(&g->tsx);
        think_free(&g->ts);
        free(g->hold.s);
        free(g->reason.s);
        free(g->out.s);
        free(g->item_text.s);
        free(g->call_name);
        free(g->out_items.s);
        free(g->out_text.s);
        tool_turn_order_free(&g->m15_order);
        prompt_scores_free(&g->ps);
        free(g->ptoks);
        g->ptoks = NULL;
        free(g->repeat_json);
        g->repeat_json = NULL;
        free(g->raw.s);
        free(g->calls.s);
        g->raw = (sbuf){0};
        g->calls = (sbuf){0};
    }
    free(e->lp_chosen); free(e->lp_ids); free(e->lp_top);
    e->lp_chosen = NULL; e->lp_ids = NULL; e->lp_top = NULL;
    e->lp_cap = e->lp_n = e->lp_count = 0;
    free(e->cl_recs);
    e->cl_recs = NULL;
    e->cl_cap = e->cl_count = e->cl_probe = 0;
    e->cl_nonfinite = false;
}

// emit one section of split output: reasoning goes to the OpenAI-style
// reasoning_content field, everything else to content
// one text delta on the named chat channel (or the legacy completion "text")
static int responses_text_delta(gen_ctx *g, int reasoning, const char *bytes,
                                int n);
static int anth_delta(gen_ctx *g, const char *kind, const char *bytes, int n);
static int anth_open_block(gen_ctx *g, const char *kind);

// How many trailing bytes of `s` start a UTF-8 sequence not finished yet, to
// hold for the next token (0 on a boundary or after a stray continuation byte).
// It reads the shape only: json_escape owns validity (U+FFFD), and the flush at
// the end of generation stops an invalid lead from being held forever.
static int u8_incomplete_tail(const char *s, int n) {
    for (int back = 1; back <= 3 && back <= n; back++) {
        unsigned char c = (unsigned char)s[n - back];
        if ((c & 0xC0) == 0x80) continue;          // continuation: keep looking
        int len = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 :
                  (c & 0xF8) == 0xF0 ? 4 : 0;
        // A lead byte whose sequence runs past the end of what we have is the
        // only case worth waiting on.
        return (len > back) ? back : 0;
    }
    return 0;
}

static int send_text_delta_raw(gen_ctx *g, int reasoning, const char *bytes, int n);

// Splice in whatever was held back last time, and hold back an unfinished
// tail this time. Callers hand over whole tokens; characters do not respect
// token boundaries.
static int send_text_delta(gen_ctx *g, int reasoning, const char *bytes, int n) {
    if (!g->stream || g->dead) return g->dead ? 1 : 0;
    int ch = reasoning ? 1 : 0;
    int held = g->u8_pend_n[ch];
    if (!held && u8_incomplete_tail(bytes, n) == 0)
        return send_text_delta_raw(g, reasoning, bytes, n);   // the common path

    int total = held + n;
    char *joined = malloc((size_t)total + 1);
    if (!joined) {
        // An OOM must not reorder the stream: the held half goes out first. It
        // escapes to U+FFFD on its own, as at the end of generation, but every
        // byte keeps the model's order.
        int rc = send_text_delta_raw(g, reasoning, g->u8_pend[ch], held);
        g->u8_pend_n[ch] = 0;
        if (rc) return rc;
        return send_text_delta_raw(g, reasoning, bytes, n);
    }
    memcpy(joined, g->u8_pend[ch], (size_t)held);
    memcpy(joined + held, bytes, (size_t)n);
    g->u8_pend_n[ch] = 0;

    int tail = u8_incomplete_tail(joined, total);
    int emit = total - tail;
    if (tail) {
        memcpy(g->u8_pend[ch], joined + emit, (size_t)tail);
        g->u8_pend_n[ch] = tail;
    }
    int rc = emit > 0 ? send_text_delta_raw(g, reasoning, joined, emit) : 0;
    free(joined);
    return rc;
}

// Emit whatever is still held back. A sequence unfinished when generation ends
// is genuinely truncated, so it goes out and is replaced with U+FFFD — the one
// honest rendering of bytes the model never completed.
static int flush_text_delta(gen_ctx *g, int reasoning) {
    int ch = reasoning ? 1 : 0;
    int held = g->u8_pend_n[ch];
    if (!held) return 0;
    g->u8_pend_n[ch] = 0;
    return send_text_delta_raw(g, reasoning, g->u8_pend[ch], held);
}

static int send_text_delta_raw(gen_ctx *g, int reasoning, const char *bytes, int n) {
    if (!g->stream || g->dead) return g->dead ? 1 : 0;
    if (g->api == API_RESPONSES) return responses_text_delta(g, reasoning, bytes, n);
    // Anthropic separates reasoning into a `thinking` content block rather
    // than a field on the message, so the channel selects the block kind
    if (g->api == API_MESSAGES && reasoning && g->omit_reasoning)
        return anth_open_block(g, "thinking");
    if (g->api == API_MESSAGES)
        return anth_delta(g, reasoning ? "thinking" : "text", bytes, n);
    sbuf c = {0};
    chunk_open(g, &c);
    if (g->api == API_CHAT) {
        sb_lit(&c, "\"delta\":{");
        if (!g->role_sent) { sb_lit(&c, "\"role\":\"assistant\","); g->role_sent = true; }
        sb_fmt(&c, "\"%s\":\"", reasoning ? "reasoning_content" : "content");
    } else {
        sb_lit(&c, "\"text\":\"");
    }
    sb_esc(&c, bytes, n);
    sb_lit(&c, g->api == API_CHAT ? "\"},\"finish_reason\":null}]}"
                                  : "\",\"finish_reason\":null}]}");
    return chunk_send(g, &c);
}

// ---- tool_stream sinks: the demuxed envelope, as OpenAI streaming events

static int sink_content(void *ud, const char *b, int n) {
    return send_text_delta(ud, 0, b, n);
}

// Muse-Glimmer-1.5's next message (tool_stream_sink.boundary): chat's one content string sets it apart by a blank
// line; on Responses and Messages it joins the text item still open (commentary, then the answer) or, after a
// call closed that item, opens its own with the next byte.
static int sink_boundary(void *ud) {
    gen_ctx *g = ud;
    if (g->api == API_RESPONSES || g->api == API_MESSAGES) {
        bool text_open = g->item_open && g->item_kind &&
                         (!strcmp(g->item_kind, "message") || !strcmp(g->item_kind, "text"));
        return text_open ? send_text_delta(g, 0, "\n\n", 2) : 0;
    }
    return send_text_delta(g, 0, "\n\n", 2);
}

static int sink_reasoning(void *ud, const char *b, int n) {
    gen_ctx *g = ud;
    sb_put(&g->reason, b, (size_t)n);
    return send_text_delta(g, 1, b, n);
}

// the opening event of a call carries everything that identifies it; the
// deltas that follow carry argument text only, keyed by the same index
static int resp_open_item(gen_ctx *g, const char *kind);
static int resp_delta(gen_ctx *g, const char *kind, const char *bytes, int n);
static int resp_close_item(gen_ctx *g);

static int anth_close_block(gen_ctx *g);

// R1.1.2: the receipt's copy of a streamed call, taken from the same bytes
// the client receives on every surface
static void rec_call_begin(gen_ctx *g, const char *name) {
    if (!g->raw_on && !g->calls_on) return;
    if (g->call_open) sb_lit(&g->calls, "\"}");   // never ended: as delivered
    sb_lit(&g->calls, g->n_calls ? ",{\"name\":\"" : "{\"name\":\"");
    sb_esc(&g->calls, name, strlen(name));
    sb_lit(&g->calls, "\",\"arguments\":\"");
    g->n_calls++;
    g->call_open = true;
}

static void rec_call_end(gen_ctx *g) {
    if ((!g->raw_on && !g->calls_on) || !g->call_open) return;
    sb_lit(&g->calls, "\"}");
    g->call_open = false;
}

static int sink_call_begin(void *ud, const char *name) {
    gen_ctx *g = ud;
    if (g->dead) return 1;
    g->a8_pend_n = 0;
    rec_call_begin(g, name);
    if (g->api == API_RESPONSES || g->api == API_MESSAGES) {
        // the name identifies the item/block, so it must be known before that
        // is announced — which is exactly when tool_stream calls this
        free(g->call_name);
        g->call_name = strdup(name);
        if (!g->call_name) { g->dead = true; return 1; }
        return g->api == API_MESSAGES ? anth_open_block(g, "tool_use")
                                      : resp_open_item(g, "function_call");
    }
    sbuf c = {0};
    chunk_open(g, &c);
    sb_lit(&c, "\"delta\":{");
    if (!g->role_sent) { sb_lit(&c, "\"role\":\"assistant\","); g->role_sent = true; }
    sb_fmt(&c, "\"tool_calls\":[{\"index\":%d,\"id\":\"call_%d\","
               "\"type\":\"function\",\"function\":{\"name\":\"",
           g->tool_index, g->tool_index);
    sb_esc(&c, name, strlen(name));
    sb_lit(&c, "\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}");
    return chunk_send(g, &c);
}

static int sink_call_args_raw(gen_ctx *g, const char *b, int n);

// A streamed call's argument bytes arrive a token at a time, and characters
// do not respect token boundaries: a character whose UTF-8 bytes were
// separate tokens went out one delta per byte, each lone byte escaped to
// U+FFFD, and the client assembled well-formed JSON holding the wrong text
// ("\ufffd\ufffdsa" for "Åsa"; v0.5.7, granite, the generic envelope). The
// unfinished tail is held until the next bytes complete it, exactly as
// send_text_delta does for content.
static int sink_call_args(void *ud, const char *b, int n) {
    gen_ctx *g = ud;
    if (g->dead) return 1;
    int held = g->a8_pend_n;
    if (!held && u8_incomplete_tail(b, n) == 0)
        return sink_call_args_raw(g, b, n);
    int total = held + n;
    char *joined = malloc((size_t)total + 1);
    if (!joined) {
        // keep the model's order, as send_text_delta does on the same failure
        g->a8_pend_n = 0;
        int rc = sink_call_args_raw(g, g->a8_pend, held);
        return rc ? rc : sink_call_args_raw(g, b, n);
    }
    memcpy(joined, g->a8_pend, (size_t)held);
    memcpy(joined + held, b, (size_t)n);
    int tail = u8_incomplete_tail(joined, total);
    int emit = total - tail;
    g->a8_pend_n = tail;
    if (tail) memcpy(g->a8_pend, joined + emit, (size_t)tail);
    int rc = emit > 0 ? sink_call_args_raw(g, joined, emit) : 0;
    free(joined);
    return rc;
}

static int sink_call_args_raw(gen_ctx *g, const char *b, int n) {
    if (g->dead) return 1;
    if ((g->raw_on || g->calls_on) && g->call_open) sb_esc(&g->calls, b, (size_t)n);
    if (g->api == API_RESPONSES) return resp_delta(g, "function_call", b, n);
    if (g->api == API_MESSAGES) return anth_delta(g, "tool_use", b, n);
    sbuf c = {0};
    chunk_open(g, &c);
    sb_fmt(&c, "\"delta\":{\"tool_calls\":[{\"index\":%d,\"function\":"
               "{\"arguments\":\"", g->tool_index);
    sb_esc(&c, b, n);
    sb_lit(&c, "\"}}]},\"finish_reason\":null}]}");
    return chunk_send(g, &c);
}

static int sink_call_end(void *ud) {
    gen_ctx *g = ud;
    int rc = 0;
    // a sequence the model never finished is truncated: it goes out as it is
    if (g->a8_pend_n) {
        int held = g->a8_pend_n;
        g->a8_pend_n = 0;
        sink_call_args_raw(g, g->a8_pend, held);
    }
    rec_call_end(g);
    if (g->api == API_RESPONSES) rc = resp_close_item(g);
    else if (g->api == API_MESSAGES) rc = anth_close_block(g);
    if (!rc) g->tool_index++;
    return rc;
}

// ------------------------------------------------- Responses API framing
//
// The one generation path framed as Responses events. SDKs validate the order
// (an item and its content part open before their deltas and close after them,
// between response.created and response.completed) and each event's name in
// both `event:` and `data.type`; sse_send writes both, and the sequence_number.

// item kinds share one state machine and differ only in these names
typedef struct {
    const char *kind;       // the item's "type"
    const char *id_prefix;
    const char *part_added, *delta, *text_done, *part_done;
} resp_shape;

static const resp_shape RESP_MESSAGE = {
    "message", "msg", "response.content_part.added",
    "response.output_text.delta", "response.output_text.done",
    "response.content_part.done" };
static const resp_shape RESP_REASONING = {
    "reasoning", "rs", "response.reasoning_summary_part.added",
    "response.reasoning_summary_text.delta",
    "response.reasoning_summary_text.done",
    "response.reasoning_summary_part.done" };
static const resp_shape RESP_CALL = {
    "function_call", "fc", NULL,
    "response.function_call_arguments.delta",
    "response.function_call_arguments.done", NULL };

static const resp_shape *resp_shape_of(const char *kind) {
    if (!kind) return &RESP_MESSAGE;
    if (!strcmp(kind, "reasoning")) return &RESP_REASONING;
    if (!strcmp(kind, "function_call")) return &RESP_CALL;
    return &RESP_MESSAGE;
}

// frame one typed SSE event. `fields` holds the event's members already written
// as `,"key":value` pairs and is freed here. One argument names the event in
// both the SSE `event:` field and `data.type`, which both SDKs validate; `seq`
// stamps sequence_number (Responses has it, Anthropic does not).
static int sse_send(gen_ctx *g, const char *type, sbuf *fields, bool seq) {
    sbuf e = {0};
    sb_fmt(&e, "event: %s\ndata: {\"type\":\"%s\"", type, type);
    if (seq) sb_fmt(&e, ",\"sequence_number\":%ld", g->seq++);
    if (fields->s) sb_put(&e, fields->s, fields->n);
    sb_lit(&e, "}\n\n");
    if (fields->failed || e.failed || !stream_write(g, e.s, e.n)) g->dead = true;
    free(fields->s);
    free(e.s);
    return stream_stops(g);
}

static int resp_send(gen_ctx *g, const char *type, sbuf *fields) {
    return sse_send(g, type, fields, true);
}

static int anth_send(gen_ctx *g, const char *type, sbuf *fields) {
    return sse_send(g, type, fields, false);
}

// the open item, rendered as a Responses output item
// a call item's name, and its namespace when it called a namespace member (muse15_ns_split)
static void resp_call_name_json(sbuf *b, const jv *ns_tools, const char *flat) {
    const char *ns = NULL, *member = NULL;
    size_t ns_n = 0;
    if (ns_tools && muse15_ns_split(ns_tools, flat, &ns, &ns_n, &member)) {
        sb_esc(b, member, strlen(member));
        sb_lit(b, "\",\"namespace\":\"");
        sb_esc(b, ns, ns_n);
        return;
    }
    sb_esc(b, flat ? flat : "", strlen(flat ? flat : ""));
}

static void resp_item_json(sbuf *b, gen_ctx *g, const char *status, bool filled) {
    const resp_shape *sh = resp_shape_of(g->item_kind);
    const char *text = g->item_text.s ? g->item_text.s : "";
    size_t text_n = g->item_text.n;
    sb_fmt(b, "{\"id\":\"%s\",\"type\":\"%s\",\"status\":\"%s\"",
           g->item_id, sh->kind, status);
    if (sh == &RESP_CALL) {
        sb_fmt(b, ",\"call_id\":\"call_%d\",\"name\":\"", g->tool_index);
        resp_call_name_json(b, g->m15_ns_tools, g->call_name);
        // arguments are already a JSON *string* on the wire, so the accumulated
        // argument text is escaped into it exactly as the chat dialect does
        sb_lit(b, "\",\"arguments\":\"");
        if (filled) sb_esc(b, text, text_n);
        sb_lit(b, "\"}");
        return;
    }
    if (sh == &RESP_REASONING) {
        sb_lit(b, ",\"summary\":[");
        if (filled) {
            sb_lit(b, "{\"type\":\"summary_text\",\"text\":\"");
            sb_esc(b, text, text_n);
            sb_lit(b, "\"}");
        }
        sb_lit(b, "]}");
        return;
    }
    sb_lit(b, ",\"role\":\"assistant\",\"content\":[");
    if (filled) {
        sb_lit(b, "{\"type\":\"output_text\",\"text\":\"");
        sb_esc(b, text, text_n);
        sb_lit(b, "\",\"annotations\":[]}");
    }
    sb_lit(b, "]}");
}

// close whatever item is open: part done (when the kind has parts), then the
// item itself. Nothing is emitted when no item is open, so this is safe to
// call on every path that ends an item — including the terminal one.
static int resp_close_item(gen_ctx *g) {
    if (!g->item_open || g->dead) return g->dead ? 1 : 0;
    const resp_shape *sh = resp_shape_of(g->item_kind);
    const char *text = g->item_text.s ? g->item_text.s : "";
    size_t text_n = g->item_text.n;
    if (g->part_open) {
        sbuf f = {0};
        sb_fmt(&f, ",\"item_id\":\"%s\",\"output_index\":%d,\"content_index\":0,"
                   "\"%s\":\"", g->item_id, g->output_index,
               sh == &RESP_CALL ? "arguments" : "text");
        sb_esc(&f, text, text_n);
        sb_lit(&f, "\"");
        if (sh != &RESP_CALL) sb_lit(&f, ",\"logprobs\":[]");
        if (resp_send(g, sh->text_done, &f)) return 1;
        if (sh->part_done) {
            sbuf p = {0};
            sb_fmt(&p, ",\"item_id\":\"%s\",\"output_index\":%d,"
                       "\"content_index\":0,\"part\":", g->item_id,
                   g->output_index);
            if (sh == &RESP_REASONING) {
                sb_lit(&p, "{\"type\":\"summary_text\",\"text\":\"");
                sb_esc(&p, text, text_n);
                sb_lit(&p, "\"}");
            } else {
                sb_lit(&p, "{\"type\":\"output_text\",\"text\":\"");
                sb_esc(&p, text, text_n);
                sb_lit(&p, "\",\"annotations\":[]}");
            }
            if (resp_send(g, sh->part_done, &p)) return 1;
        }
        g->part_open = false;
    }
    const char *status = g->close_status ? g->close_status : "completed";
    sbuf d = {0};
    sb_fmt(&d, ",\"output_index\":%d,\"item\":", g->output_index);
    resp_item_json(&d, g, status, true);
    // keep the completed item for the terminal response object
    if (g->out_items.n) sb_lit(&g->out_items, ",");
    resp_item_json(&g->out_items, g, status, true);
    if (resp_shape_of(g->item_kind) == &RESP_MESSAGE)
        sb_put(&g->out_text, g->item_text.s ? g->item_text.s : "",
               g->item_text.n);
    int rc = resp_send(g, "response.output_item.done", &d);
    g->item_open = false;
    g->output_index++;
    g->item_text.n = 0;
    return rc;
}

// open an item of `kind`, closing any item already open. The id is derived
// from the kind and the output index so it is stable and collision-free.
static int resp_open_item(gen_ctx *g, const char *kind) {
    if (g->item_open && g->item_kind && !strcmp(g->item_kind, kind)) return 0;
    if (resp_close_item(g)) return 1;
    const resp_shape *sh = resp_shape_of(kind);
    g->item_kind = sh->kind;
    snprintf(g->item_id, sizeof(g->item_id), "%s_%d", sh->id_prefix,
             g->output_index);
    sbuf a = {0};
    sb_fmt(&a, ",\"output_index\":%d,\"item\":", g->output_index);
    resp_item_json(&a, g, "in_progress", false);
    if (resp_send(g, "response.output_item.added", &a)) return 1;
    g->item_open = true;
    // a function_call carries its arguments directly on the item, so it has no
    // content part; the other kinds open one before their first delta
    if (sh->part_added) {
        sbuf p = {0};
        sb_fmt(&p, ",\"item_id\":\"%s\",\"output_index\":%d,\"content_index\":0,"
                   "\"part\":", g->item_id, g->output_index);
        if (sh == &RESP_REASONING)
            sb_lit(&p, "{\"type\":\"summary_text\",\"text\":\"\"}");
        else
            sb_lit(&p, "{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}");
        if (resp_send(g, sh->part_added, &p)) return 1;
        g->part_open = true;
    } else {
        g->part_open = true; // the arguments "part" is the item itself
    }
    return 0;
}

static int resp_delta(gen_ctx *g, const char *kind, const char *bytes, int n) {
    if (g->dead) return 1;
    if (resp_open_item(g, kind)) return 1;
    sb_put(&g->item_text, bytes, n);
    const resp_shape *sh = resp_shape_of(kind);
    sbuf f = {0};
    sb_fmt(&f, ",\"item_id\":\"%s\",\"output_index\":%d", g->item_id,
           g->output_index);
    if (sh != &RESP_CALL) sb_lit(&f, ",\"content_index\":0");
    sb_lit(&f, ",\"delta\":\"");
    sb_esc(&f, bytes, n);
    sb_lit(&f, "\"");
    if (sh == &RESP_MESSAGE) sb_lit(&f, ",\"logprobs\":[]");
    return resp_send(g, sh->delta, &f);
}

static int responses_text_delta(gen_ctx *g, int reasoning, const char *bytes,
                                int n) {
    return resp_delta(g, reasoning ? "reasoning" : "message", bytes, n);
}

// Everything the response object reports about one finished (or just-started)
// turn. Passing it as one value is what lets the buffered body and the
// terminal `response.completed` event be the *same* document: a client that
// switches `stream` on and off sees one shape, not two that drifted.
typedef struct {
    const char *status;      // in_progress | completed | incomplete
    const char *incomplete;  // reason, when status is incomplete
    // the same two facts in the Anthropic vocabulary. Both surfaces derive
    // them from the one `finish` string, so they cannot describe the turn
    // differently.
    const char *stop_reason; // end_turn | max_tokens | stop_sequence | tool_use
    const char *stop_seq;    // the matched stop sequence, when that is the reason
    bool        with_output;
    // A streamed turn already rendered its items one by one, so it hands them
    // over verbatim rather than rebuilding them from different inputs — which
    // is what keeps the streamed and buffered documents identical by
    // construction instead of by review.
    const char *output_json; size_t output_n;
    const char *output_text; size_t output_text_n;
    // The turn's tool calls, in the chat dialect's canonical shape (a J_ARR of
    // {id,type,function:{name,arguments}}). One extraction, three renderings:
    // the chat body splices the same list into `tool_calls`, and a turn that
    // called several tools must not lose the extras on the way to a surface
    // whose vocabulary happens to spell them differently.
    jv         *calls;
    const char *text;   size_t text_n;
    const char *reason; size_t reason_n;
    int         reason_tokens;
    bool        with_usage;
    int         n_prompt, n_gen, cached;
    // of `cached`, how many rows were forked out of the shared prefix cache
    // rather than left over in this slot, and what that saved
    int         forked;
    double      saved_s;
    double      gtime;
    bool        schema, json_mode, spec;
    // R4.12.16 reasoning budget: whether it fired on this turn and how many
    // reasoning tokens were counted against it. Reported only when a budget
    // was set, so an ordinary turn's telemetry is byte-for-byte what it was.
    int         reason_budget;
    int         reason_budget_tokens;
    bool        reason_forced;
    // The reasoning channel's sampler for THIS request, when one was in
    // force: an eval log has to be able to prove which sampler produced a
    // trace, and the request may carry no reasoning_* field at all when the
    // server set the default.
    // loop guard: whether it was in force, and what it did
    bool        loop_on;
    int         loop_hits, loop_span, loop_repeats, loop_window, loop_max;
    bool        loop_ended;
    bool        reason_smp;
    float       reason_temp, reason_top_p, reason_min_p;
    int         reason_top_k;
    // Speculation accounting for the `speculation` object, read from the
    // engine only when spec is true (see telemetry_json)
    const char *spec_source;
    int         spec_rounds, spec_drafted, spec_accepted;
    int         spec_lk_drafted, spec_lk_accepted;
    int         spec_hint_drafted, spec_hint_accepted;
    bool        spec_hints;     // the request carried draft_hints
    // Set when the OpenAI wire value was widened to a standard one (see
    // openai_finish): carries the reason we would otherwise have emitted.
    const char *finish_detail;
    // R2.18: a constraint fault's own words (engine.constraint_fault), beside
    // finish_detail "pattern_limit": which pattern, how many states.
    const char *fault;
    // Major page faults taken while serving this request. Nonzero means the
    // time went to disk, not to arithmetic.
    uint64_t    major_faults;
    // The request's effective sampling and protocol (req_diag below), so a
    // client can read what the server actually ran without a log.
    const struct req_diag *diag;
    jv         *req;         // echoed request fields
    bool        par_default; // parallel_tool_calls when the request is silent
    // R4.12.19: a JSON array, or NULL when no emitted call repeats one
    const char *repeated_calls;
    const char *turn_header;
    // Muse-Glimmer-1.5: the text a turn wrote beside its calls (its commentary) stays, each run of it an item in
    // the turn's order (`order`), as the streamed turn reports it; every other family's
    // buffered calls replace the message
    const tool_turn_order *order;
} resp_doc;

// What one request was served with, reported in runner_telemetry so a client
// need not infer it: the preset, the five effective sampling values and where
// each came from ("request", "cli" for a flag, "file" for the GGUF's
// general.sampling.* key, else "preset"), and the tool contract it was built on.
typedef struct req_diag {
    const char *preset;
    float temp, top_p, min_p, repeat_penalty;
    int   top_k;
    const char *src_temp, *src_top_p, *src_min_p, *src_top_k, *src_repeat;
    uint64_t seed;           // 0: not fixed by the request
    const char *template_name;
    const char *tool_protocol; // the family name --tool-info reports, or NULL
    bool  tools;             // tools were declared and callable
    bool  constrained;       // a grammar was compiled for this turn
    bool  parse_only;        // a native protocol parsed without a grammar
    // Stage timing, measured: the prefill's wall time over the tokens it
    // actually evaluated (the cached prefix costs nothing), so a client can
    // tell a slow prompt from a slow decode without subtracting generation
    // from wall. generation_seconds has always been the decode.
    double prefill_s;
    int    prefill_tokens;
    // The stages before it, each measured: the wait on the accept queue for
    // a slot, the tokenization of the rendered prompt, the wait for the
    // device turn before prefill; and the first visible (non-reasoning)
    // byte, from the moment the slot took the request (-1 when the turn
    // produced none, a reasoning-only or empty turn).
    double queue_s, tokenize_s, device_wait_s, first_visible_s;
    // How the slot arrived at prompt_cached_tokens (engine_rewind_how_name):
    // the answer to "why did my identical prompt say 0 cached".
    const char *prompt_reuse;
    // R10.4: the named context this request built on, and its length
    const char *context_id;
    int         context_tokens;
    // R8.6: the per-request adapter, when one was named
    const char *adapter_name, *adapter_sha256;
    // R1.2.2: this request's receipt (file and chain hash), or why none was
    // written while receipts are on
    const char *receipt_file, *receipt_chain, *receipt_error;
    // R1.8.1: the watermark this turn was sampled under, when one is on
    bool        wm_on;
    int         wm_marked;
    // R2.1.3: the confirmation answer, when the request set confirm_below.
    // Over every constrained decision of the turn (a step where >= 2 legal
    // tokens were probed): the lowest posterior the CHOSEN token had among
    // the legal ones, its margin over the best legal alternative, and the
    // generated-token index where that happened.
    bool        confirm_on;
    double      confirm_below;
    int         decisions;
    double      min_chosen_p, min_margin;
    int         min_at;
    bool        nonfinite;   // a probed row was not finite (engine cl_nonfinite)
    // R2.2: closure provenance, rendered JSON (owned by the request), or NULL
    // when the closer did not run
    char       *closure_json;
} req_diag;

// ---- closure provenance --------------------------------------------------
//
// When the budget ends inside a constrained document, constraint_close writes
// its valid tail; this scan marks each leaf value (and empty container) past
// the closer's offset "synthesized", across it "completed". Paths are JSON
// pointers into the document, never inside tool_calls, so strict clients parse.
typedef struct {
    const char *d;
    size_t n, i;
    long at;
    sbuf *synth, *comp;
    char path[512];
    size_t plen;
    int depth;
    bool bad;
} clscan;

static void cl_ws(clscan *c) {
    while (c->i < c->n && (c->d[c->i] == ' ' || c->d[c->i] == '\n' ||
                           c->d[c->i] == '\r' || c->d[c->i] == '\t')) c->i++;
}

static void cl_mark(clscan *c, size_t start, size_t end) {
    sbuf *to = (long)start >= c->at ? c->synth
             : (long)end > c->at ? c->comp : NULL;
    if (!to) return;
    sb_lit(to, to->n ? ",\"" : "\"");
    sb_esc(to, c->plen ? c->path : "", c->plen);
    sb_lit(to, "\"");
}

static void cl_push(clscan *c, const char *seg, size_t n, size_t *saved) {
    *saved = c->plen;
    if (c->plen + 1 >= sizeof c->path) { c->bad = true; return; }
    c->path[c->plen++] = '/';
    for (size_t k = 0; k < n && c->plen + 2 < sizeof c->path; k++) {
        if (seg[k] == '~') { c->path[c->plen++] = '~'; c->path[c->plen++] = '0'; }
        else if (seg[k] == '/') { c->path[c->plen++] = '~'; c->path[c->plen++] = '1'; }
        else c->path[c->plen++] = seg[k];
    }
    c->path[c->plen] = 0;
}

static void cl_value(clscan *c);

static bool cl_string(clscan *c, size_t *s0, size_t *s1) {
    if (c->i >= c->n || c->d[c->i] != '"') return false;
    *s0 = ++c->i;
    while (c->i < c->n && c->d[c->i] != '"') c->i += c->d[c->i] == '\\' ? 2 : 1;
    if (c->i >= c->n) { c->bad = true; return false; }
    *s1 = c->i++;
    return true;
}

static void cl_value(clscan *c) {
    if (c->bad || ++c->depth > 64) { c->bad = true; return; }
    cl_ws(c);
    if (c->i >= c->n) { c->bad = true; return; }
    size_t start = c->i;
    char ch = c->d[c->i];
    if (ch == '{' || ch == '[') {
        bool obj = ch == '{';
        c->i++;
        int count = 0;
        cl_ws(c);
        if (c->i < c->n && c->d[c->i] == (obj ? '}' : ']')) {
            c->i++;
            cl_mark(c, start, c->i);    // an empty container is a leaf
            c->depth--;
            return;
        }
        while (!c->bad) {
            size_t saved;
            char idx[16];
            if (obj) {
                cl_ws(c);
                size_t k0, k1;
                if (!cl_string(c, &k0, &k1)) { c->bad = true; break; }
                cl_ws(c);
                if (c->i >= c->n || c->d[c->i] != ':') { c->bad = true; break; }
                c->i++;
                cl_push(c, c->d + k0, k1 - k0, &saved);
            } else {
                int w = snprintf(idx, sizeof idx, "%d", count);
                cl_push(c, idx, (size_t)w, &saved);
            }
            cl_value(c);
            c->plen = saved;
            c->path[c->plen] = 0;
            count++;
            cl_ws(c);
            if (c->i < c->n && c->d[c->i] == ',') { c->i++; continue; }
            if (c->i < c->n && c->d[c->i] == (obj ? '}' : ']')) { c->i++; break; }
            c->bad = true;
        }
    } else if (ch == '"') {
        size_t s0, s1;
        if (cl_string(c, &s0, &s1)) cl_mark(c, start, c->i);
    } else {
        while (c->i < c->n && !strchr(",}] \n\r\t", c->d[c->i])) c->i++;
        if (c->i == start) c->bad = true;
        else cl_mark(c, start, c->i);
    }
    c->depth--;
}

static size_t cl_find(const char *d, size_t n, size_t from, const char *needle) {
    size_t k = strlen(needle);
    for (size_t i = from; k && i + k <= n; i++)
        if (memcmp(d + i, needle, k) == 0) return i;
    return n;
}

// The XML-style native calls (Qwen3-Coder's <function=NAME>, Muse's
// <atem:invoke>), arguments as tagged parameters. The closer only finishes the
// LAST call, so paths are its "/name" and "/arguments/KEY", sorted against `at`
// as cl_mark sorts JSON leaves; false when the document holds no such call.
static const struct {
    const char *call, *call_end, *param, *param_end, *close;
    bool framed;                                // a newline frames each value
} CL_XML[] = {
    { "<function=", ">", "<parameter=", ">", "</parameter>", true },
    { "<atem:invoke name=\"", "\"", "<atem:parameter name=\"", "\">",
      "</atem:parameter>", false },
    // MiniCPM5 (never constrained today, so the closer does not run on it;
    // the row keeps the table complete for the day it is)
    { "<function name=\"", "\">", "<param name=\"", "\">", "</param>", false },
};

static bool cl_xml(clscan *c) {
    for (size_t s = 0; s < sizeof CL_XML / sizeof *CL_XML; s++) {
        size_t last = c->n;
        for (size_t p = cl_find(c->d, c->n, 0, CL_XML[s].call); p < c->n;
             p = cl_find(c->d, c->n, p + 1, CL_XML[s].call))
            last = p;
        if (last == c->n) continue;
        size_t saved, inner;
        size_t ns = last + strlen(CL_XML[s].call);
        size_t ne = cl_find(c->d, c->n, ns, CL_XML[s].call_end);
        cl_push(c, "name", 4, &saved);
        cl_mark(c, ns, ne);
        c->plen = saved; c->path[c->plen] = 0;
        size_t i = ne < c->n ? ne + strlen(CL_XML[s].call_end) : c->n;
        while (i < c->n) {
            size_t po = cl_find(c->d, c->n, i, CL_XML[s].param);
            if (po == c->n) break;
            size_t ks = po + strlen(CL_XML[s].param);
            size_t ke = cl_find(c->d, c->n, ks, CL_XML[s].param_end);
            if (ke == c->n) break;              // the key itself is still open
            size_t vs = ke + strlen(CL_XML[s].param_end);
            if (CL_XML[s].framed && vs < c->n && c->d[vs] == '\n') vs++;
            size_t vc = cl_find(c->d, c->n, vs, CL_XML[s].close);
            size_t ve = vc;
            if (CL_XML[s].framed && ve > vs && c->d[ve - 1] == '\n') ve--;
            cl_push(c, "arguments", 9, &saved);
            cl_push(c, c->d + ks, ke - ks, &inner);
            cl_mark(c, vs, ve);
            c->plen = saved; c->path[c->plen] = 0;
            i = vc < c->n ? vc + strlen(CL_XML[s].close) : c->n;
        }
        return !c->bad;
    }
    return false;
}

// NULL when the closer did not run. The document is the content channel of a
// constrained turn. An XML-style native call is read by cl_xml; otherwise the
// JSON is read from its first '{' or '[' (a native protocol may frame it),
// and a document neither scan can read reports the byte counts with
// "fields": null.
static char *closure_json(const char *doc, size_t n, long at) {
    if (at < 0 || !doc) return NULL;
    sbuf synth = {0}, comp = {0}, out = {0};
    size_t j0 = 0;
    clscan c = { .d = doc, .n = n, .at = at, .synth = &synth, .comp = &comp };
    if (!cl_xml(&c)) {
        // a scan that gave up part-way may have marked paths already
        free(synth.s); free(comp.s);
        synth = (sbuf){0}; comp = (sbuf){0};
        c = (clscan){ .d = doc, .n = n, .at = at, .synth = &synth, .comp = &comp };
        while (j0 < n && doc[j0] != '{' && doc[j0] != '[') j0++;
        c.i = j0;
        if (j0 < n) cl_value(&c); else c.bad = true;
    }
    sb_fmt(&out, "{\"closed\":true,\"model_bytes\":%ld,\"closer_bytes\":%ld,",
           at, (long)n - at);
    if (c.bad) {
        sb_lit(&out, "\"fields\":null}");
    } else {
        sb_lit(&out, "\"fields\":{\"synthesized\":[");
        if (synth.n) sb_put(&out, synth.s, synth.n);
        sb_lit(&out, "],\"completed\":[");
        if (comp.n) sb_put(&out, comp.s, comp.n);
        sb_lit(&out, "]}}");
    }
    sb_put(&out, "", 1);
    free(synth.s); free(comp.s);
    if (out.failed) { free(out.s); return NULL; }
    return out.s;
}

static void diag_json(sbuf *r, const req_diag *d) {
    sb_fmt(r, ",\"sampling\":{\"preset\":%s%s%s,\"temperature\":%.2f,"
              "\"top_p\":%.2f,\"top_k\":%d,\"min_p\":%.2f,"
              "\"repeat_penalty\":%.2f,\"seed\":%llu,\"source\":{"
              "\"temperature\":\"%s\",\"top_p\":\"%s\",\"top_k\":\"%s\","
              "\"min_p\":\"%s\",\"repeat_penalty\":\"%s\"}}",
           d->preset ? "\"" : "", d->preset ? d->preset : "null",
           d->preset ? "\"" : "",
           (double)d->temp, (double)d->top_p, d->top_k, (double)d->min_p,
           (double)d->repeat_penalty, (unsigned long long)d->seed,
           d->src_temp, d->src_top_p, d->src_top_k, d->src_min_p, d->src_repeat);
    sb_fmt(r, ",\"tool_protocol\":{\"template\":\"%s\",\"family\":%s%s%s,"
              "\"tools\":%s,\"constrained\":%s,\"parse_only\":%s}",
           d->template_name ? d->template_name : "",
           d->tool_protocol ? "\"" : "", d->tool_protocol ? d->tool_protocol : "null",
           d->tool_protocol ? "\"" : "",
           d->tools ? "true" : "false", d->constrained ? "true" : "false",
           d->parse_only ? "true" : "false");
    sb_fmt(r, ",\"timing\":{\"queue_seconds\":%.6f,\"tokenize_seconds\":%.6f,"
              "\"device_wait_seconds\":%.6f,"
              "\"prefill_seconds\":%.6f,\"prefill_tokens\":%d,"
              "\"prefill_tok_s\":%.3f,",
           d->queue_s, d->tokenize_s, d->device_wait_s,
           d->prefill_s, d->prefill_tokens,
           d->prefill_tokens / (d->prefill_s > 0 ? d->prefill_s : 1e-9));
    if (d->first_visible_s >= 0)
        sb_fmt(r, "\"first_visible_seconds\":%.6f}", d->first_visible_s);
    else
        sb_lit(r, "\"first_visible_seconds\":null}");
    sb_fmt(r, ",\"prompt_reuse\":\"%s\"", d->prompt_reuse ? d->prompt_reuse : "none");
    if (d->context_id)
        sb_fmt(r, ",\"context\":{\"id\":\"%s\",\"tokens\":%d}",
               d->context_id, d->context_tokens);
    if (d->adapter_name) {
        sb_lit(r, ",\"adapter\":{\"name\":\"");
        sb_esc(r, d->adapter_name, strlen(d->adapter_name));
        sb_fmt(r, "\",\"sha256\":\"%s\"}", d->adapter_sha256);
    }
    if (d->wm_on)
        sb_fmt(r, ",\"watermark\":{\"scheme\":\"%s\",\"key_id\":\"%s\","
                  "\"marked_tokens\":%d}", WM_SCHEME, SV.wm_key.id, d->wm_marked);
    if (d->confirm_on) {
        sb_fmt(r, ",\"decision\":{\"schema\":\"xyntetik.runner.decision.v1\","
                  "\"confirm_below\":%.6f,\"decisions\":%d,",
               d->confirm_below, d->decisions);
        if (d->decisions > 0) {
            sb_lit(r, "\"min_chosen_prob\":");
            sb_fix6(r, d->min_chosen_p);
            sb_lit(r, ",\"min_margin\":");
            sb_fix6(r, d->min_margin);
            sb_fmt(r, ",\"at_token\":%d,", d->min_at);
        } else
            sb_lit(r, "\"min_chosen_prob\":null,\"min_margin\":null,"
                      "\"at_token\":null,");
        // a probed row that was not finite, or a confidence that is not a
        // number, is not above the bar: it needs confirmation (R6.68.118).
        // Spelled with fpclass.h's test: under fast math !(a >= b) is not a
        // NaN test (it may be compiled as a < b)
        bool confirm = d->nonfinite ||
                       (d->decisions > 0 && (!fp_finite_f64(d->min_chosen_p) ||
                                             d->min_chosen_p < d->confirm_below));
        sb_fmt(r, "\"needs_confirmation\":%s}", confirm ? "true" : "false");
    }
    if (d->closure_json) sb_fmt(r, ",\"closure\":%s", d->closure_json);
    if (d->receipt_file)
        sb_fmt(r, ",\"receipt\":{\"file\":\"%s\",\"chain_hash\":\"%s\"}",
               d->receipt_file, d->receipt_chain);
    else if (d->receipt_error)
        sb_fmt(r, ",\"receipt\":{\"error\":\"%s\"}", d->receipt_error);
}

// The speculation fields of a resp_doc, from the engine that served the
// request. One spelling for the four surfaces that build a resp_doc.
#define SPEC_DOC_FIELDS(e) \
    .spec_source = (e)->dm ? "model" : (e)->mtp_on ? "mtp" \
                 : (e)->lookup_on ? "lookup" : NULL, \
    .spec_rounds = (e)->spec_st.rounds, .spec_drafted = (e)->spec_st.drafted, \
    .spec_accepted = (e)->spec_st.accepted, \
    .spec_lk_drafted = (e)->spec_st.lk_drafted, \
    .spec_lk_accepted = (e)->spec_st.lk_accepted, \
    .spec_hint_drafted = (e)->spec_st.hint_drafted, \
    .spec_hint_accepted = (e)->spec_st.hint_accepted, \
    .spec_hints = (e)->hint_len > 0, \
    .reason_budget = (e)->think_budget, \
    .reason_budget_tokens = (e)->think_tokens, \
    .reason_forced = (e)->think_forced, \
    .loop_on = (e)->loop_guard, \
    .loop_hits = (e)->loop_hits, \
    .loop_span = (e)->loop_span, \
    .loop_repeats = (e)->loop_repeats, \
    .loop_window = (e)->loop_window, \
    .loop_max = (e)->loop_max_closes, \
    .loop_ended = (e)->loop_stop, \
    .reason_smp = (e)->think_smp, \
    .reason_temp = (e)->think_temp, \
    .reason_top_p = (e)->think_top_p, \
    .reason_min_p = (e)->think_min_p, \
    .reason_top_k = (e)->think_top_k

// Cumulative work counters (declared in server_int.h). Microseconds rather
// than a double because there is no portable atomic double, and this only
// needs summing and one division at read time.
static atomic_ullong g_total_prompt_tokens;
static atomic_ullong g_total_gen_tokens;
static atomic_ullong g_total_cached_tokens;
static atomic_ullong g_total_gen_micros;
static atomic_ullong g_total_spec_rounds;
static atomic_ullong g_total_spec_drafted;
static atomic_ullong g_total_spec_accepted;

void server_record_work(const work_record *w) {
    if (w->n_prompt > 0)
        atomic_fetch_add(&g_total_prompt_tokens, (unsigned long long)w->n_prompt);
    if (w->n_gen > 0)
        atomic_fetch_add(&g_total_gen_tokens, (unsigned long long)w->n_gen);
    if (w->n_cached > 0)
        atomic_fetch_add(&g_total_cached_tokens, (unsigned long long)w->n_cached);
    if (w->gen_seconds > 0)
        atomic_fetch_add(&g_total_gen_micros,
                         (unsigned long long)(w->gen_seconds * 1e6));
    if (w->spec_rounds > 0)
        atomic_fetch_add(&g_total_spec_rounds, (unsigned long long)w->spec_rounds);
    if (w->spec_drafted > 0)
        atomic_fetch_add(&g_total_spec_drafted, (unsigned long long)w->spec_drafted);
    if (w->spec_accepted > 0)
        atomic_fetch_add(&g_total_spec_accepted, (unsigned long long)w->spec_accepted);
}

void server_work_totals(work_totals *out) {
    out->prompt_tokens = atomic_load(&g_total_prompt_tokens);
    out->gen_tokens    = atomic_load(&g_total_gen_tokens);
    out->cached_tokens = atomic_load(&g_total_cached_tokens);
    out->spec_rounds   = atomic_load(&g_total_spec_rounds);
    out->spec_drafted  = atomic_load(&g_total_spec_drafted);
    out->spec_accepted = atomic_load(&g_total_spec_accepted);
    out->gen_seconds   = (double)atomic_load(&g_total_gen_micros) / 1e6;
}

// One rendering of runner_telemetry for every surface that carries it — chat,
// completions, responses (streamed and buffered) and messages. They report the
// same facts, so they share the one place those facts are spelled rather than
// four format strings that drift.
static void telemetry_json(sbuf *r, const resp_doc *d) {
    sb_fmt(r, "\"runner_telemetry\":{\"prompt_cached_tokens\":%d,"
              "\"prompt_forked_tokens\":%d,\"prompt_eval_tokens\":%d,"
              "\"prefix_cache_saved_seconds\":%.6f,"
              "\"generation_seconds\":%.6f,"
              "\"generation_tok_s\":%.3f,\"major_page_faults\":%llu,"
              // the counter behind that number: \"major\" where the OS
              // separates page-ins from disk (POSIX), \"all\" where it
              // counts soft faults too (Windows PageFaultCount), so the
              // report's 1.2 million on a first request reads as what it
              // was, not as a disk stall
              "\"page_fault_counter\":\"%s\","
              "\"json_mode\":%s,"
              "\"schema\":%s,\"speculative\":%s",
           d->cached, d->forked, d->n_prompt - d->cached, d->saved_s, d->gtime,
           d->n_gen / (d->gtime > 0 ? d->gtime : 1e-9),
           (unsigned long long)d->major_faults, plat_page_fault_counter(),
           d->json_mode ? "true" : "false", d->schema ? "true" : "false",
           d->spec ? "true" : "false");
    // Only present when the standard finish_reason lost a distinction, so
    // ordinary turns are byte-for-byte what they were before.
    if (d->finish_detail) sb_fmt(r, ",\"finish_detail\":\"%s\"", d->finish_detail);
    if (d->fault && *d->fault) {
        sb_lit(r, ",\"fault\":\"");
        sb_esc(r, d->fault, strlen(d->fault));
        sb_lit(r, "\"");
    }
    if (d->turn_header && *d->turn_header) {
        sb_lit(r, ",\"ended_at\":\"turn_header\",\"turn_header\":\"");
        sb_esc(r, d->turn_header, strlen(d->turn_header));
        sb_lit(r, "\"");
    }
    // Reasoning budget: present only when one was in force. `forced` says the
    // cap actually closed a turn, which is the fact a caller needs to read a
    // short reasoning trace correctly -- the model did not choose to stop.
    if (d->reason_budget > 0)
        sb_fmt(r, ",\"reasoning_budget\":{\"max_tokens\":%d,\"tokens\":%d,"
                  "\"forced_close\":%s}",
               d->reason_budget, d->reason_budget_tokens,
               d->reason_forced ? "true" : "false");
    // Likewise the reasoning channel's sampler, when one was in force. A
    // greedy request whose server sets --reasoning-temp produces a sampled
    // reasoning turn, and nothing else in the response would say so.
    if (d->loop_on)
        sb_fmt(r, ",\"loop_guard\":{\"span\":%d,\"repeats\":%d,\"window\":%d,"
                  "\"max_closes\":%d,\"interventions\":%d,\"ended_turn\":%s}",
               d->loop_span, d->loop_repeats, d->loop_window, d->loop_max,
               d->loop_hits, d->loop_ended ? "true" : "false");
    if (d->reason_smp)
        sb_fmt(r, ",\"reasoning_sampling\":{\"temperature\":%.4f,\"top_p\":%.4f,"
                  "\"min_p\":%.4f,\"top_k\":%d}",
               d->reason_temp, d->reason_top_p, d->reason_min_p, d->reason_top_k);
    if (d->diag) diag_json(r, d->diag);
    // Only present when an emitted call repeats one the conversation already
    // holds: a report for the harness, never a change to the turn (R4.12.19)
    if (d->repeated_calls)
        sb_fmt(r, ",\"repeated_tool_calls\":%s", d->repeated_calls);
    // Only present when the request took the speculative walk, for the same
    // reason: which source proposed, and what the walk did with it. Rounds,
    // drafted and accepted are the totals /metrics accumulates; the lookup's
    // share is broken out so a per-source acceptance rate is one division.
    if (d->spec) {
        sb_fmt(r, ",\"speculation\":{\"source\":\"%s\",\"rounds\":%d,"
                  "\"drafted\":%d,\"accepted\":%d,\"lookup_drafted\":%d,"
                  "\"lookup_accepted\":%d",
               d->spec_source ? d->spec_source : "grammar",
               d->spec_rounds, d->spec_drafted, d->spec_accepted,
               d->spec_lk_drafted, d->spec_lk_accepted);
        // the hints' share of the lookup's drafts, only when hints were sent
        if (d->spec_hints)
            sb_fmt(r, ",\"hint_drafted\":%d,\"hint_accepted\":%d",
                   d->spec_hint_drafted, d->spec_hint_accepted);
        sb_lit(r, "}");
    }
    sb_lit(r, "}");
}

// The OpenAI `usage` object, one renderer for every chat-dialect surface.
// `cached` (prefix-cache reuse) sits in prompt_tokens_details and is INCLUDED
// in prompt_tokens, so a bill on prompt_tokens does not move with cache luck;
// the other surfaces' spellings are in docs/api-surfaces.md.
static void openai_usage_json(sbuf *r, int n_prompt, int n_gen, int cached) {
    sb_fmt(r, "\"usage\":{\"prompt_tokens\":%d,"
              "\"prompt_tokens_details\":{\"cached_tokens\":%d},"
              "\"completion_tokens\":%d,\"total_tokens\":%d}",
           n_prompt, cached, n_gen, n_prompt + n_gen);
}

static void resp_echo(sbuf *r, jv *req, const char *key, const char *dflt) {
    jv *v = jv_get(req, key);
    sb_fmt(r, ",\"%s\":", key);
    if (!v || v->type == J_NULL) sb_lit(r, dflt);
    else jv_dump(v, r);
}

// The chat dialect's `tool_calls` array is where a turn's calls are extracted
// once; the Responses and Anthropic bodies render that same list in their own
// vocabulary. `tc` holds the entries comma-separated, because that is how the
// chat body splices them into its array -- so the parse must be over the ARRAY
// they form. Parsing `tc` on its own stops after the first entry and json_parse
// then refuses the rest as trailing garbage, which returned NULL for every
// multi-call turn and dropped the whole thing.
static jv *tool_calls_array(const sbuf *tc, int n_tc) {
    if (n_tc <= 0 || !tc->s || tc->n == 0) return NULL;
    sbuf a = {0};
    sb_lit(&a, "[");
    sb_put(&a, tc->s, tc->n);
    sb_lit(&a, "]");
    jv *v = a.failed ? NULL : json_parse(a.s, a.n);
    free(a.s);
    if (v && v->type != J_ARR) { jv_free(v); v = NULL; }
    return v;
}

// ---- a call this turn repeats one the conversation already made
//
// The chat-shaped surfaces carry the earlier calls as structure, so an emitted
// call is matched against them without parsing prose. It is REPORTED, never
// refused: an agent re-calls a tool legitimately (polling, a retry), and the
// flag lets the harness break its own loop with a reason.

// Two JSON values are the same call argument when they are equal as values:
// objects compare key by key in any order, so whitespace and key order in a
// replayed `arguments` string cannot hide a repeat.
static bool jv_same(const jv *a, const jv *b) {
    if (a->type != b->type) return false;
    switch (a->type) {
    case J_NULL: return true;
    case J_BOOL: return a->b == b->b;
    case J_NUM:  return a->num == b->num;
    case J_STR:  return !strcmp(a->str, b->str);
    case J_ARR:
        if (a->n != b->n) return false;
        for (int i = 0; i < a->n; i++)
            if (!jv_same(a->items[i], b->items[i])) return false;
        return true;
    case J_OBJ:
        if (a->n != b->n) return false;
        for (int i = 0; i < a->n; i++) {
            const jv *o = jv_get((jv *)b, a->keys[i]);
            if (!o || !jv_same(a->items[i], o)) return false;
        }
        return true;
    }
    return false;
}

typedef struct {
    const char *name;
    const jv   *args;   // the parsed arguments (or the tool_use input)
    const char *raw;    // the arguments string when it did not parse
    jv         *owned;  // a parse to free
    int         msg;    // index of the message / input item it came from
} call_ref;

// Chat and Responses spell arguments as a JSON string, Messages as a value.
static void call_ref_args(call_ref *c, const jv *v) {
    c->args = NULL; c->raw = NULL; c->owned = NULL;
    if (!v) return;
    if (v->type == J_STR) {
        c->owned = json_parse(v->str, strlen(v->str));
        if (c->owned) c->args = c->owned;
        else          c->raw = v->str;
    } else {
        c->args = v;
    }
}

static bool call_ref_same(const call_ref *a, const call_ref *b) {
    if (strcmp(a->name, b->name)) return false;
    if (a->args && b->args) return jv_same(a->args, b->args);
    if (a->raw && b->raw) return !strcmp(a->raw, b->raw);
    return !a->args && !a->raw && !b->args && !b->raw;
}

// The earlier calls a request carries, in its own surface's vocabulary.
// Returns the count; *out is the caller's to free with call_refs_free.
static int prior_calls(jv *req, int api, call_ref **out) {
    *out = NULL;
    jv *list = jv_get(req, api == API_RESPONSES ? "input" : "messages");
    if (!list || list->type != J_ARR) return 0;
    int cap = 0, n = 0;
    call_ref *v = NULL;
    for (int i = 0; i < list->n; i++) {
        jv *m = list->items[i];
        if (m->type != J_OBJ) continue;
        // each surface's list of calls inside one message
        jv *calls = NULL;
        if (api == API_RESPONSES) {
            if (strcmp(jv_str(jv_get(m, "type"), ""), "function_call")) continue;
        } else {
            if (strcmp(jv_str(jv_get(m, "role"), ""), "assistant")) continue;
            calls = jv_get(m, api == API_MESSAGES ? "content" : "tool_calls");
            if (!calls || calls->type != J_ARR) continue;
        }
        int k_n = api == API_RESPONSES ? 1 : calls->n;
        for (int k = 0; k < k_n; k++) {
            const char *name = NULL;
            const jv *args = NULL;
            if (api == API_RESPONSES) {
                name = jv_str(jv_get(m, "name"), NULL);
                args = jv_get(m, "arguments");
            } else if (api == API_MESSAGES) {
                jv *b = calls->items[k];
                if (strcmp(jv_str(jv_get(b, "type"), ""), "tool_use")) continue;
                name = jv_str(jv_get(b, "name"), NULL);
                args = jv_get(b, "input");
            } else {
                jv *f = jv_get(calls->items[k], "function");
                name = jv_str(jv_get(f, "name"), NULL);
                args = jv_get(f, "arguments");
            }
            if (!name) continue;
            if (n == cap) {
                int nc = cap ? cap * 2 : 8;
                call_ref *g = realloc(v, sizeof *v * (size_t)nc);
                if (!g) { *out = v; return n; }
                v = g; cap = nc;
            }
            v[n].name = name;
            v[n].msg = i;
            call_ref_args(&v[n], args);
            n++;
        }
    }
    *out = v;
    return n;
}

static void call_refs_free(call_ref *v, int n) {
    for (int i = 0; i < n; i++) jv_free(v[i].owned);
    free(v);
}

// R17.7: the call an earlier result answers, found by its id among the calls
// in front of it: its name and its arguments as the request spelled them (a
// JSON string on Chat and Responses, a value on Messages). False when no
// earlier call carries the id.
static bool result_call(jv *list, int api, int upto, const char *id,
                        const char **name, const jv **args) {
    if (!id || !id[0]) return false;
    for (int i = upto - 1; i >= 0; i--) {
        jv *m = list->items[i];
        if (m->type != J_OBJ) continue;
        if (api == API_RESPONSES) {
            if (strcmp(jv_str(jv_get(m, "type"), ""), "function_call") ||
                strcmp(jv_str(jv_get(m, "call_id"), ""), id)) continue;
            *name = jv_str(jv_get(m, "name"), NULL);
            *args = jv_get(m, "arguments");
            return true;
        }
        if (strcmp(jv_str(jv_get(m, "role"), ""), "assistant")) continue;
        jv *calls = jv_get(m, api == API_MESSAGES ? "content" : "tool_calls");
        if (!calls || calls->type != J_ARR) continue;
        for (int k = 0; k < calls->n; k++) {
            jv *c = calls->items[k];
            if (api == API_MESSAGES &&
                strcmp(jv_str(jv_get(c, "type"), ""), "tool_use")) continue;
            if (strcmp(jv_str(jv_get(c, "id"), ""), id)) continue;
            jv *f = api == API_MESSAGES ? c : jv_get(c, "function");
            *name = jv_str(jv_get(f, "name"), NULL);
            *args = jv_get(f, api == API_MESSAGES ? "input" : "arguments");
            return true;
        }
    }
    return false;
}

// Text parts joined as the prompt joins them ('\n' between two); a shape
// that carries no text adds nothing.
static void result_text(const jv *c, sbuf *t) {
    if (c && c->type == J_STR) {
        sb_put(t, c->str, strlen(c->str));
    } else if (c && c->type == J_ARR) {
        int parts = 0;
        for (int i = 0; i < c->n; i++) {
            const char *type = jv_str(jv_get(c->items[i], "type"), "");
            const char *txt = jv_str(jv_get(c->items[i], "text"), NULL);
            if (strcmp(type, "text") || !txt) continue;
            if (parts++) sb_lit(t, "\n");
            sb_put(t, txt, strlen(txt));
        }
    }
}

// The tool results a request carries, as data for a policy over the receipt:
// one entry per result in request order (index; call_id, name, arguments of the
// call it answers or null; is_error; text verbatim; json when the text parses).
// malloc'd; NULL with no result and no tools declared, or on OOM (*oom set).
static char *prior_results_json(jv *req, int api, bool *oom) {
    *oom = false;
    if (api == API_TEXT) return NULL;
    jv *list = jv_get(req, api == API_RESPONSES ? "input" : "messages");
    bool tools = jv_get(req, "tools") != NULL;
    sbuf r = {0};
    sb_lit(&r, "[");
    int n = 0;
    for (int i = 0; list && list->type == J_ARR && i < list->n; i++) {
        jv *m = list->items[i];
        if (m->type != J_OBJ) continue;
        // each surface's results inside one message
        jv *blocks = NULL;
        int k_n = 1;
        if (api == API_RESPONSES) {
            if (strcmp(jv_str(jv_get(m, "type"), ""), "function_call_output")) continue;
        } else if (api == API_MESSAGES) {
            if (strcmp(jv_str(jv_get(m, "role"), ""), "user")) continue;
            blocks = jv_get(m, "content");
            if (!blocks || blocks->type != J_ARR) continue;
            k_n = blocks->n;
        } else {
            if (strcmp(jv_str(jv_get(m, "role"), ""), "tool")) continue;
        }
        for (int k = 0; k < k_n; k++) {
            jv *b = blocks ? blocks->items[k] : m;
            const char *id;
            const jv *content;
            bool is_error = false;
            if (api == API_RESPONSES) {
                id = jv_str(jv_get(m, "call_id"), NULL);
                content = jv_get(m, "output");
            } else if (api == API_MESSAGES) {
                if (strcmp(jv_str(jv_get(b, "type"), ""), "tool_result")) continue;
                id = jv_str(jv_get(b, "tool_use_id"), NULL);
                content = jv_get(b, "content");
                is_error = jv_bool(jv_get(b, "is_error"), false);
            } else {
                id = jv_str(jv_get(m, "tool_call_id"), NULL);
                content = jv_get(m, "content");
            }
            const char *name = NULL;
            const jv *args = NULL;
            bool linked = result_call(list, api, i, id, &name, &args);
            if (!name && api == API_CHAT) name = jv_str(jv_get(m, "name"), NULL);
            sb_fmt(&r, "%s{\"index\":%d,\"call_id\":", n++ ? "," : "", i);
            sb_str(&r, id);
            sb_lit(&r, ",\"name\":");
            sb_str(&r, name);
            sb_lit(&r, ",\"arguments\":");
            if (!linked || !args || args->type == J_NULL) {
                sb_lit(&r, "null");
            } else if (args->type == J_STR) {
                sb_str(&r, args->str);
            } else {
                sbuf a = {0};
                jv_dump(args, &a);
                if (a.failed) r.failed = true;
                else { sb_lit(&r, "\""); sb_esc(&r, a.s, a.n); sb_lit(&r, "\""); }
                free(a.s);
            }
            sbuf t = {0};
            result_text(content, &t);
            sb_fmt(&r, ",\"is_error\":%s,\"text\":\"", is_error ? "true" : "false");
            if (t.s) sb_esc(&r, t.s, t.n);
            sb_lit(&r, "\"");
            jv *parsed = t.s && !t.failed ? json_parse(t.s, t.n) : NULL;
            if (parsed) {
                sb_lit(&r, ",\"json\":");
                jv_dump(parsed, &r);
                jv_free(parsed);
            }
            if (t.failed) r.failed = true;
            free(t.s);
            sb_lit(&r, "}");
        }
    }
    sb_lit(&r, "]");
    sb_put(&r, "", 1);
    if (r.failed) { free(r.s); *oom = true; return NULL; }
    if (!n && !tools) { free(r.s); return NULL; }
    return r.s;
}

// `emitted` is this turn's calls: the chat dialect's tool_calls array, or the
// Responses output items (function_call entries; other items are skipped and
// do not count toward `index`). Returns the telemetry array, malloc'd, or
// NULL when nothing repeats.
static char *repeated_calls_json(jv *req, int api, const jv *emitted) {
    if (!emitted || emitted->type != J_ARR || emitted->n == 0) return NULL;
    call_ref *prior = NULL;
    int n_prior = prior_calls(req, api, &prior);
    if (n_prior == 0) { free(prior); return NULL; }
    sbuf r = {0};
    int idx = 0, flagged = 0;
    for (int i = 0; i < emitted->n; i++) {
        jv *it = emitted->items[i];
        jv *f = jv_get(it, "function");
        call_ref c;
        if (f) {
            c.name = jv_str(jv_get(f, "name"), NULL);
            call_ref_args(&c, jv_get(f, "arguments"));
        } else if (!strcmp(jv_str(jv_get(it, "type"), ""), "function_call") ||
                   (jv_get(it, "name") && jv_get(it, "arguments") &&
                    !jv_get(it, "type"))) {
            // a Responses item, or the stream's own {"name","arguments"} record
            c.name = jv_str(jv_get(it, "name"), NULL);
            call_ref_args(&c, jv_get(it, "arguments"));
        } else {
            continue;
        }
        int this_idx = idx++;
        if (!c.name) { jv_free(c.owned); continue; }
        int count = 0, last = -1;
        for (int k = 0; k < n_prior; k++)
            if (call_ref_same(&c, &prior[k])) { count++; last = prior[k].msg; }
        if (count) {
            // sb_lit evaluates its argument twice; the count moves apart
            const char *open = flagged ? ",{\"index\":" : "[{\"index\":";
            flagged++;
            sb_lit(&r, open);
            sb_fmt(&r, "%d,\"name\":\"", this_idx);
            sb_esc(&r, c.name, strlen(c.name));
            sb_fmt(&r, "\",\"prior_calls\":%d,\"last_message_index\":%d}",
                   count, last);
        }
        jv_free(c.owned);
    }
    call_refs_free(prior, n_prior);
    if (!flagged || r.failed) { free(r.s); return NULL; }
    sb_lit(&r, "]");
    sb_put(&r, "", 1);
    if (r.failed) { free(r.s); return NULL; }
    return r.s;
}

// R4.12.19 for a streamed Chat or Messages turn: the calls the stream
// delivered, as rec_call_begin recorded them.
static char *repeated_calls_streamed(gen_ctx *g, jv *req, int api) {
    if (!g->calls_on || !g->n_calls || g->calls.failed) return NULL;
    sbuf a = {0};
    sb_lit(&a, "[");
    sb_put(&a, g->calls.s, g->calls.n);
    if (g->call_open) sb_lit(&a, "\"}");
    sb_lit(&a, "]");
    jv *em = a.failed ? NULL : json_parse(a.s, a.n);
    free(a.s);
    char *r = repeated_calls_json(req, api, em);
    jv_free(em);
    return r;
}

static const char *call_field(const jv *calls, int i, const char *key,
                              const char *dflt) {
    return jv_str(jv_get(jv_get(calls->items[i], "function"), key), dflt);
}

// R10.6: keep a finished response when the request said store:true. The
// input kept is the EFFECTIVE one (a previous_response_id already expanded
// into it by api_responses.c), so a continuation of this response needs
// nothing else from the store.
static void responses_store_keep(jv *req, const char *id, const char *body,
                                 size_t body_n) {
    if (!req || !jv_bool(jv_get(req, "store"), false)) return;
    jv *in = jv_get(req, "input");
    sbuf a = {0};
    if (in && in->type == J_STR) {
        sb_lit(&a, "[{\"role\":\"user\",\"content\":\"");
        sb_esc(&a, in->str, strlen(in->str));
        sb_lit(&a, "\"}]");
    } else if (in && in->type == J_ARR) {
        jv_dump(in, &a);
    } else {
        sb_lit(&a, "[]");
    }
    if (!a.failed &&
        !respstore_put(id, a.s, a.n, body, body_n))
        fprintf(stderr, "responses: %s not stored (store budget "
                "RUNNER_RESPONSES_STORE_MB is full or 0)\n", id);
    free(a.s);
}

static void responses_body(sbuf *r, gen_ctx *g, const resp_doc *d) {
    int n_calls = d->calls ? d->calls->n : 0;
    sb_fmt(r, "{\"id\":\"%s\",\"object\":\"response\",\"created_at\":%ld,"
              "\"status\":\"%s\",\"error\":null,\"incomplete_details\":",
           g->id, g->created, d->status);
    if (d->incomplete) sb_fmt(r, "{\"reason\":\"%s\"}", d->incomplete);
    else               sb_lit(r, "null");
    sb_lit(r, ",\"model\":\"");
    sb_esc(r, SV.model_name, strlen(SV.model_name));
    sb_lit(r, "\",\"output\":[");
    if (d->output_json) {
        sb_put(r, d->output_json, d->output_n);
    } else if (d->with_output) {
        int idx = 0;
        if (d->reason_n) {
            sb_fmt(r, "{\"id\":\"rs_%d\",\"type\":\"reasoning\","
                      "\"status\":\"completed\",\"summary\":"
                      "[{\"type\":\"summary_text\",\"text\":\"", idx);
            sb_esc(r, d->reason, d->reason_n);
            sb_lit(r, "\"}]}");
            idx++;
        }
        const tool_turn_order *order = n_calls && d->order && d->order->n ? d->order : NULL;
        if (n_calls) {
            for (int k = 0; k < (order ? order->n : n_calls); k++) {
                const tool_turn_seg *seg = order ? &order->v[k] : NULL;
                if (seg && !seg->call) {
                    if (idx) sb_lit(r, ",");
                    sb_fmt(r, "{\"id\":\"msg_%d\",\"type\":\"message\",\"status\":\"completed\",\"role\":"
                              "\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"", idx);
                    sb_esc(r, d->text + seg->off, seg->len);
                    sb_lit(r, "\",\"annotations\":[]}]}");
                    idx++;
                    continue;
                }
                int i = seg ? seg->index : k;
                const char *name = call_field(d->calls, i, "name", "");
                const char *args = call_field(d->calls, i, "arguments", "{}");
                if (idx) sb_lit(r, ",");
                sb_fmt(r, "{\"id\":\"fc_%d\",\"type\":\"function_call\","
                          "\"status\":\"completed\",\"call_id\":\"call_%d\","
                          "\"name\":\"", idx, i);
                resp_call_name_json(r, g->m15_ns_tools, name);
                sb_lit(r, "\",\"arguments\":\"");
                sb_esc(r, args, strlen(args));
                sb_lit(r, "\"}");
                idx++;
            }
        } else {
            if (idx) sb_lit(r, ",");
            sb_fmt(r, "{\"id\":\"msg_%d\",\"type\":\"message\","
                      "\"status\":\"%s\",\"role\":\"assistant\",\"content\":"
                      "[{\"type\":\"output_text\",\"text\":\"", idx,
                   d->incomplete ? "incomplete" : "completed");
            sb_esc(r, d->text ? d->text : "", d->text_n);
            sb_lit(r, "\",\"annotations\":[]}]}");
        }
    }
    sb_lit(r, "],\"output_text\":\"");
    // the SDK's `response.output_text` convenience aggregate: the assistant
    // text only, empty when the turn produced a call instead
    if (d->output_json) sb_esc(r, d->output_text ? d->output_text : "",
                               d->output_text_n);
    else if (d->with_output && n_calls && d->order && d->order->n) {
        // the streamed aggregate: every message item's text, in order, as written
        for (int k = 0; k < d->order->n; k++)
            if (!d->order->v[k].call) sb_esc(r, d->text + d->order->v[k].off, d->order->v[k].len);
    } else if (d->with_output && !n_calls)
        sb_esc(r, d->text ? d->text : "", d->text_n);
    sb_lit(r, "\"");
    // request echo: a Responses client reads these back off the object rather
    // than remembering what it sent
    resp_echo(r, d->req, "instructions", "null");
    resp_echo(r, d->req, "metadata", "null");
    resp_echo(r, d->req, "temperature", "null");
    resp_echo(r, d->req, "top_p", "null");
    resp_echo(r, d->req, "max_output_tokens", "null");
    resp_echo(r, d->req, "reasoning", "null");
    resp_echo(r, d->req, "text", "{\"format\":{\"type\":\"text\"}}");
    resp_echo(r, d->req, "tools", "[]");
    resp_echo(r, d->req, "tool_choice", "\"auto\"");
    resp_echo(r, d->req, "parallel_tool_calls", d->par_default ? "true" : "false");
    // R10.6: what the request asked the store to do, echoed as it was served
    resp_echo(r, d->req, "previous_response_id", "null");
    sb_fmt(r, ",\"store\":%s,",
           d->req && jv_bool(jv_get(d->req, "store"), false) ? "true" : "false");
    sb_lit(r, "\"truncation\":\"disabled\",\"user\":null,\"usage\":");
    if (d->with_usage) {
        sb_fmt(r, "{\"input_tokens\":%d,"
                  "\"input_tokens_details\":{\"cached_tokens\":%d},"
                  "\"output_tokens\":%d,"
                  "\"output_tokens_details\":{\"reasoning_tokens\":%d},"
                  "\"total_tokens\":%d}",
               d->n_prompt, d->cached, d->n_gen, d->reason_tokens,
               d->n_prompt + d->n_gen);
        sb_lit(r, ",");
        telemetry_json(r, d);
    } else {
        sb_lit(r, "null");
    }
    sb_lit(r, "}");
}

// ----------------------------------------------- Anthropic Messages framing
//
// The third vocabulary for the one generation path: a `content[]` of blocks,
// streamed as message_start, then per block content_block_start, deltas and
// content_block_stop, then message_delta (stop_reason, output tokens) and
// message_stop, which is the terminator (no `data: [DONE]`).

// The chat finish_reason for a `finish`. OpenAI's set is closed (stop, length,
// tool_calls, content_filter, function_call), so ours widen: "reasoning_limit"
// is "length" and "envelope_error" is "error", the exact one kept as
// finish_detail in runner_telemetry. The evidence: docs/api-surfaces.md.
static const char *openai_finish(const char *finish) {
    if (!strcmp(finish, "reasoning_limit")) return "length";
    // "loop" is ours too, and widened for the same reason. The turn was cut
    // short, so "length" is the standard value that describes what a client
    // sees; WHY it was cut short is finish_detail's job. Reported as "stop"
    // before this, which said the model chose to end the turn when the
    // runner ended it for repeating itself (lab, 2026-09-26).
    if (!strcmp(finish, "loop"))            return "length";
    if (!strcmp(finish, "envelope_error"))  return "error";
    if (!strcmp(finish, "client_too_slow")) return "error";
    if (!strcmp(finish, "constraint_error")) return "error";
    if (!strcmp(finish, "device_error"))    return "error";
    return finish;
}

// Non-NULL only when the wire value above lost a distinction worth keeping.
static const char *finish_detail_of(const char *finish) {
    if (!strcmp(finish, "reasoning_limit")) return "reasoning_limit";
    if (!strcmp(finish, "loop"))            return "loop";
    if (!strcmp(finish, "envelope_error"))  return "envelope_unmapped";
    if (!strcmp(finish, "client_too_slow")) return "client_too_slow";
    if (!strcmp(finish, "constraint_error")) return "pattern_limit";
    if (!strcmp(finish, "device_error"))    return "device_failed";
    return NULL;
}

// A GENERATION FAULT: nothing readable was produced, for the server's reason:
// e->oom, "envelope_error" (a document the demultiplexer could not map),
// "client_too_slow" (a stream STREAM_OUT_CAP behind; text, but none complete),
// or "device_error" (e->fwd_failed: a forward failed on the device).
// Unlike "length" or "stop", no usable turn is behind it.
static bool generation_faulted(const char *finish) {
    return !strcmp(finish, "error") || !strcmp(finish, "envelope_error") ||
           !strcmp(finish, "client_too_slow") || !strcmp(finish, "constraint_error") ||
           !strcmp(finish, "device_error");
}

// Why a Responses turn did not complete, or NULL when it did: the one
// decision behind both the buffered body and the streamed terminator. A
// generation fault is incomplete with a reason that names it ("error" is
// e->oom's spelling, run_completion), never "completed" and never
// "max_output_tokens", which would send the caller retrying with a bigger
// budget forever. A turn cut by its budget, the reasoning cap or the loop
// guard is max_output_tokens.
static const char *responses_incomplete_reason(const char *finish) {
    if (!strcmp(finish, "envelope_error")) return "envelope_unmapped";
    if (!strcmp(finish, "client_too_slow")) return "client_too_slow";
    if (!strcmp(finish, "constraint_error")) return "pattern_limit";
    if (!strcmp(finish, "error"))          return "out_of_memory";
    if (!strcmp(finish, "device_error"))   return "device_failed";
    if (!strcmp(finish, "length") || !strcmp(finish, "reasoning_limit") ||
        !strcmp(finish, "loop"))
        return "max_output_tokens";
    return NULL;
}

// Anthropic's stop_reason values all describe a turn that COMPLETED; a fault is
// an error object instead, so both callers test generation_faulted() and divert
// to anth_error_json() before this.
static const char *anth_stop_reason(const char *finish, bool stop_hit) {
    if (!strcmp(finish, "tool_calls")) return "tool_use";
    if (!strcmp(finish, "length") ||
        !strcmp(finish, "loop") ||
        !strcmp(finish, "reasoning_limit")) return "max_tokens";
    // a user stop sequence is its own terminal reason in this vocabulary, and
    // the matched string is reported alongside it
    return stop_hit ? "stop_sequence" : "end_turn";
}

// The error object's members, written once for the buffered body and the
// streamed `error` event. `api_error` (500): both faults are internal and a
// retry can clear them, which SDKs do with backoff on a 500; which fault it was
// stays in runner_telemetry. The other types: docs/api-surfaces.md.
static void anth_error_json(sbuf *r, const char *finish, const char *fault) {
    if (!strcmp(finish, "constraint_error")) {
        // R2.18: which pattern and how many states, from the engine
        sb_lit(r, "\"error\":{\"type\":\"api_error\",\"message\":\"");
        sb_esc(r, fault, strlen(fault));
        sb_lit(r, ". The request was valid; this schema's pattern needs more than one request may hold.\"}");
        sb_lit(r, ",\"runner_telemetry\":{\"finish_detail\":\"pattern_limit\"}");
        return;
    }
    const char *msg = !strcmp(finish, "envelope_error")
        ? "the model's constrained tool-call document could not be mapped "
          "back to a response, so this turn produced no readable content. "
          "The request was valid; retry it."
        : !strcmp(finish, "client_too_slow")
        ? "this stream was cut off: the client read it too slowly and fell "
          "too far behind. The request was valid; retry it and read faster."
        : !strcmp(finish, "device_error")
        ? "a forward failed on the device during generation, and this model "
          "instance computes no more rows. Restart the server; a retry here "
          "fails the same way."
        : "generation ran out of memory before producing a response. "
          "The request was valid; retry it.";
    sb_lit(r, "\"error\":{\"type\":\"api_error\",\"message\":\"");
    sb_esc(r, msg, strlen(msg));
    sb_lit(r, "\"}");
    const char *detail = finish_detail_of(finish);
    if (detail)
        sb_fmt(r, ",\"runner_telemetry\":{\"finish_detail\":\"%s\"}", detail);
}

static int anth_close_block(gen_ctx *g) {
    if (!g->item_open || g->dead) return g->dead ? 1 : 0;
    sbuf f = {0};
    sb_fmt(&f, ",\"index\":%d", g->output_index);
    int rc = anth_send(g, "content_block_stop", &f);
    g->item_open = false;
    g->output_index++;
    g->item_text.n = 0;
    return rc;
}

// open a block of `kind`, closing any block already open. Re-opening the kind
// that is already open is a no-op, which is what makes a run of deltas on one
// channel land in one block.
static int anth_open_block(gen_ctx *g, const char *kind) {
    if (g->item_open && g->item_kind && !strcmp(g->item_kind, kind)) return 0;
    if (anth_close_block(g)) return 1;
    g->item_kind = kind;
    sbuf f = {0};
    sb_fmt(&f, ",\"index\":%d,\"content_block\":", g->output_index);
    if (!strcmp(kind, "tool_use")) {
        sb_fmt(&f, "{\"type\":\"tool_use\",\"id\":\"toolu_%d\",\"name\":\"",
               g->tool_index);
        sb_esc(&f, g->call_name ? g->call_name : "",
               strlen(g->call_name ? g->call_name : ""));
        // the arguments arrive as input_json_delta text; the block opens with
        // the empty object an SDK accumulator starts from
        sb_lit(&f, "\",\"input\":{}}");
    } else if (!strcmp(kind, "thinking")) {
        sb_lit(&f, "{\"type\":\"thinking\",\"thinking\":\"\"}");
    } else {
        sb_lit(&f, "{\"type\":\"text\",\"text\":\"\"}");
    }
    if (anth_send(g, "content_block_start", &f)) return 1;
    g->item_open = true;
    return 0;
}

static int anth_delta(gen_ctx *g, const char *kind, const char *bytes, int n) {
    if (g->dead) return 1;
    if (anth_open_block(g, kind)) return 1;
    sb_put(&g->item_text, bytes, n);
    sbuf f = {0};
    sb_fmt(&f, ",\"index\":%d,\"delta\":{\"type\":\"", g->output_index);
    // each block kind carries its text under its own delta type and key; an
    // SDK dispatches on the first and reads the second
    if (!strcmp(kind, "tool_use"))
        sb_lit(&f, "input_json_delta\",\"partial_json\":\"");
    else if (!strcmp(kind, "thinking"))
        sb_lit(&f, "thinking_delta\",\"thinking\":\"");
    else
        sb_lit(&f, "text_delta\",\"text\":\"");
    sb_esc(&f, bytes, n);
    sb_lit(&f, "\"}");
    return anth_send(g, "content_block_delta", &f);
}

// The Message object, in the one shape both the buffered body and the
// streamed message_start/message_delta pair are built from. `content_json`,
// when set, is the already-rendered block list a streamed turn accumulated,
// for the same reason the Responses surface hands its items over verbatim:
// the streamed and buffered documents stay identical by construction.
static void anth_body(sbuf *r, gen_ctx *g, const resp_doc *d) {
    int n_calls = d->calls ? d->calls->n : 0;
    sb_fmt(r, "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\","
              "\"model\":\"", g->id);
    sb_esc(r, SV.model_name, strlen(SV.model_name));
    sb_lit(r, "\",\"content\":[");
    if (d->with_output) {
        int idx = 0;
        if (d->reason_n) {
            // reasoning is a block of its own here rather than a field on the
            // message, and it always precedes the answer
            sb_lit(r, "{\"type\":\"thinking\",\"thinking\":\"");
            if (!g->omit_reasoning) sb_esc(r, d->reason, d->reason_n);
            sb_lit(r, "\",\"signature\":\"\"}");
            idx++;
        }
        // Muse-Glimmer-1.5's commentary beside its calls: text blocks and tool_use blocks in the turn's order, as
        // the streamed turn sends them
        const tool_turn_order *order = n_calls && d->order && d->order->n ? d->order : NULL;
        if (n_calls) {
            for (int k = 0; k < (order ? order->n : n_calls); k++) {
                const tool_turn_seg *seg = order ? &order->v[k] : NULL;
                if (seg && !seg->call) {
                    if (idx++) sb_lit(r, ",");
                    sb_lit(r, "{\"type\":\"text\",\"text\":\"");
                    sb_esc(r, d->text + seg->off, seg->len);
                    sb_lit(r, "\"}");
                    continue;
                }
                int i = seg ? seg->index : k;
                const char *name = call_field(d->calls, i, "name", "");
                const char *args = call_field(d->calls, i, "arguments", "{}");
                if (idx++) sb_lit(r, ",");
                sb_fmt(r, "{\"type\":\"tool_use\",\"id\":\"toolu_%d\","
                          "\"name\":\"", i);
                sb_esc(r, name, strlen(name));
                // Anthropic carries the arguments as a JSON object, not a
                // string, and a call recovered from free text is only
                // brace-matched: re-dumping through the parser keeps an
                // unparseable document out of the body.
                sb_lit(r, "\",\"input\":");
                jv *parsed = json_parse(args, strlen(args));
                if (parsed && parsed->type == J_OBJ) jv_dump(parsed, r);
                else if (order) r->failed = true;  // never turn a validated invocation into an empty one
                else sb_lit(r, "{}");
                jv_free(parsed);
                sb_lit(r, "}");
            }
        } else if (d->text_n || !idx) {
            // an empty text block is still emitted when it is the only thing
            // the turn produced: content[] must never be empty
            if (idx++) sb_lit(r, ",");
            sb_lit(r, "{\"type\":\"text\",\"text\":\"");
            sb_esc(r, d->text ? d->text : "", d->text_n);
            sb_lit(r, "\"}");
        }
    }
    sb_lit(r, "],\"stop_reason\":");
    if (d->stop_reason) sb_fmt(r, "\"%s\"", d->stop_reason);
    else                sb_lit(r, "null");
    sb_lit(r, ",\"stop_sequence\":");
    sb_str(r, d->stop_seq);
    // Anthropic's cache_* usage fields describe *its* prompt-caching product
    // and are deliberately not claimed here; runner's prefix-cache figure is
    // reported in runner_telemetry, as it is on every other surface.
    sb_fmt(r, ",\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d}",
           d->n_prompt, d->n_gen);
    if (d->with_usage) {
        sb_lit(r, ",");
        telemetry_json(r, d);
    }
    sb_lit(r, "}");
}

static int emit_channel(gen_ctx *g, int reasoning, const char *bytes, int n) {
    if (!reasoning && n > 0 && g->first_visible_t == 0) g->first_visible_t = now_s();
    sb_put(reasoning ? &g->reason : &g->out, bytes, n);
    if (!g->stream || g->dead) return g->dead ? 1 : 0;
    // reasoning is its own channel and never part of the envelope document
    if (!reasoning && g->tsx_on) return tool_stream_feed(&g->tsx, bytes, n);
    return send_text_delta(g, reasoning, bytes, n);
}

// content-channel filter for user stop sequences: bytes are staged in
// g->hold so a stop spanning token boundaries still matches, and only the
// tail that could still begin a stop is withheld from the client
static int stop_feed(gen_ctx *g, const char *bytes, int n) {
    // Nothing else after a matched stop reaches the client: the think
    // splitter's held-back tail is flushed through here at the end of
    // generation, and on a thinking-tag model that tail is the text that
    // followed the stop.
    if (g->stopped) return 1;
    sb_put(&g->hold, bytes, n);
    size_t at = 0, hit_len = 0;
    for (size_t i = 0; !hit_len && i < g->hold.n; i++)
        for (int s = 0; s < g->n_stop; s++) {
            size_t len = strlen(g->stop_strs[s]);
            if (i + len <= g->hold.n &&
                memcmp(g->hold.s + i, g->stop_strs[s], len) == 0) {
                at = i;
                hit_len = len;
                g->stop_hit = g->stop_strs[s];
                break;
            }
        }
    if (hit_len) {
        if (at > 0) emit_channel(g, 0, g->hold.s, (int)at);
        // The constraint validator consumed these bytes before this sink ever
        // ran, so it is now ahead of the client's copy by everything dropped
        // here. Tell it, or the tail it synthesizes at the end of generation
        // continues a document the client does not have.
        if (g->eng) engine_constraint_truncate(g->eng, (int)(g->hold.n - at));
        g->hold.n = 0;
        g->stopped = true;
        return 1; // abort generation
    }
    size_t keep = 0;
    for (int s = 0; s < g->n_stop; s++) {
        size_t len = strlen(g->stop_strs[s]);
        size_t k = len - 1 < g->hold.n ? len - 1 : g->hold.n;
        for (; k > keep; k--)
            if (memcmp(g->hold.s + g->hold.n - k, g->stop_strs[s], k) == 0) {
                keep = k;
                break;
            }
    }
    size_t rel = g->hold.n - keep;
    int rc = 0;
    if (rel > 0) {
        rc = emit_channel(g, 0, g->hold.s, (int)rel);
        memmove(g->hold.s, g->hold.s + rel, keep);
        g->hold.n = keep;
    }
    return rc;
}

// The model's part of the turn is over without a stop match: the tail held
// back as a possible start of one was ordinary output after all.
static int stop_release(gen_ctx *g) {
    if (g->stopped || g->hold.n == 0) return 0;
    int rc = emit_channel(g, 0, g->hold.s, (int)g->hold.n);
    g->hold.n = 0;
    return rc;
}

// The buffered counterpart of tool_stream_finish: a finished strict-envelope
// document demultiplexed into what the client sees (g->out replaced, calls
// appended to tc). A truncated call parses but keeps "length", its arguments
// being minimal closures. Returns the call count, 0 for an answer, -1 unmapped.
static int envelope_map_buffered(const tool_envelope *env, gen_ctx *g, sbuf *tc,
                                 bool truncated, const char *opener, bool *fault) {
    sbuf mapped = {0};
    sbuf mapped_reason = {0};
    *fault = false;
    // The turn as the demultiplexer reads it: the opener the prompt wrote
    // (render_state), when it left a channel open, then the output.
    sbuf turn = {0};
    const char *doc = g->out.s ? g->out.s : "";
    size_t doc_n = g->out.n;
    if (opener) {
        sb_put(&turn, opener, strlen(opener));
        sb_put(&turn, doc, doc_n);
        if (turn.failed) { free(turn.s); return -1; }
        doc = turn.s;
        doc_n = turn.n;
    }
    if (env->parse_only || env->conditional) {
        // The demultiplexer IS the parser here, run over the finished turn,
        // so the buffered response carries exactly the calls a streamed one
        // would have. A fault (an invalid block, a call left open) does not
        // void the turn: the valid calls and the prose are the model's real
        // output and are kept; the finish reason names the fault.
        bool keep_reason = env->proto == TP_INKLING2 || env->proto == TP_INKLING_PLAIN ||
                           env->proto == TP_MUSE15_PLAIN ||
                           env->proto == TP_KIMI_K3 || env->proto == TP_KIMI_K3_PLAIN;
        int n_calls = 0;
        int rc = tool_stream_map_channels_ex(env, doc, doc_n, truncated,
                                             keep_reason ? &mapped_reason : NULL,
                                             &mapped, tc,
                                             &n_calls, &g->tool_implicit);
        free(turn.s);
        if ((keep_reason && mapped_reason.failed) || mapped.failed || tc->failed) {
            free(mapped_reason.s); free(mapped.s); return -1;
        }
        *fault = rc < 0;
        if (keep_reason && mapped_reason.n) { free(g->reason.s); g->reason = mapped_reason; }
        else free(mapped_reason.s);
        free(g->out.s);
        g->out = mapped;
        return n_calls;
    }
    // Muse-Glimmer-1.5: the same pass keeps the turn's order (text and committed calls), which the buffered
    // Responses and Messages framers report; a recording that fails fails the mapping, before anything is sent
    int rc = env->commentary
           ? tool_envelope_map_turn_ordered(env, doc, doc_n, truncated,
                                            &mapped_reason, &mapped, tc, &g->m15_order)
           : tool_envelope_map_turn(env, doc, doc_n, truncated, &mapped_reason, &mapped, tc);
    free(turn.s);
    if (rc >= 0 && mapped_reason.n) {
        free(g->reason.s);
        g->reason = mapped_reason;
    } else free(mapped_reason.s);
    if (rc >= 1) {
        // Prose the mapper kept beside the calls is the model's own content:
        // Harmony's commentary before its recipient-bearing call, Qwen's and
        // Gemma 4's prose before the opener. OpenAI-shaped responses permit
        // content and tool_calls together, and the streaming demux already
        // emits both in that order; the buffered turn used to discard it for
        // every protocol but Harmony, so a client that switched streaming
        // off lost the words the model wrote before acting.
        free(g->out.s);
        g->out = mapped;
    } else if (rc == 0) {
        free(g->out.s);
        g->out = mapped;         // the final branch's payload is the reply
    } else {
        // Unparseable: under a strict envelope g->out is protocol, not an
        // answer (Harmony control spellings, the envelope's own JSON), so it is
        // dropped and the turn reports the fault: an empty answer with an
        // honest finish reason can be retried, protocol dressed as content not.
        free(mapped.s);
        free(g->out.s);
        g->out = (sbuf){0};
    }
    return rc;
}

static int gen_emit(void *ud, int reasoning, const char *bytes, int n) {
    gen_ctx *g = ud;
    if (reasoning) {
        g->tok_had_reasoning = true;
        return emit_channel(g, 1, bytes, n);
    }
    // A stop sequence is a rule about the MODEL's visible text. The tail the
    // engine synthesizes to close a truncated constrained document is not
    // that — it is the server making the client's copy legal — and filtering
    // it eats exactly the bytes that do the work: closing `{"a":"xx` yields
    // `","b":""}`, and `"}"` or `"\n\n"` are ordinary stops that match a
    // closer even when the model never produced one. It can arrive after a
    // stop matched, and is still owed then.
    if (!g->eng || !g->eng->constraint_closing)
        return g->n_stop ? stop_feed(g, bytes, n) : emit_channel(g, 0, bytes, n);
    // The closer continues the document the validator holds, which includes
    // whatever the stop filter is still holding back, so that goes out first.
    // The tail used to overtake it: `{"city":"","units":"celsius"}aaa`
    // (R6.68.49). What is out by then is the model's share of the document,
    // which is where the closure report draws its line; it once drew it in a
    // copy taken ahead of the stop filter, which counted the bytes a matched
    // stop had dropped.
    int rc = stop_release(g);
    if (g->close_at < 0) g->close_at = (long)g->out.n;
    return rc ? rc : emit_channel(g, 0, bytes, n);
}

static int gen_collect(void *ud, const char *bytes, int n) {
    gen_ctx *g = ud;
    if (g->raw_on) sb_put(&g->raw, bytes, (size_t)n);
    // One call per generated token, which is what makes this the right place
    // to count reasoning tokens: gen_emit below can fire more than once for
    // the same token when the splitter cuts it across channels.
    g->tok_had_reasoning = false;
    int r = think_feed(&g->ts, bytes, n, gen_emit, g);
    if (g->tok_had_reasoning) g->reason_tokens++;
    return r;
}

// A request field the server cannot use is an error, never a silent fallback
// to the default (stringified numbers are the common case). `null` reads as
// absent: mainstream OpenAI SDKs send an unset optional field as null.
bool absent(const jv *v) { return !v || v->type == J_NULL; }

static bool request_number(jv *req, const char *key, double dflt,
                           double min, double max, double *out) {
    jv *v = jv_get(req, key);
    if (!absent(v) && v->type != J_NUM) return false;
    double n = absent(v) ? dflt : v->num;
    if (!fp_isfinite(n) || n < min || n > max) return false;
    *out = n;
    return true;
}

static bool whole_number(double n) {
    return n == floor(n);
}

// A refusal, as a validation group returns it (Step 5): the status and the
// message, plus the param and code send_error_detail carries for a field
// error. creq_send answers it with the call each check used to make for
// itself, so moving a check into a group does not move a byte on the wire.
typedef struct {
    int status;                 // 0: nothing refused
    char msg[512];
    const char *param, *code;   // NULL: send_error; set: send_error_detail
} creq_err;

static void creq_set(creq_err *err, int status, const char *msg) {
    err->status = status;
    snprintf(err->msg, sizeof err->msg, "%s", msg);
    err->param = err->code = NULL;
}

static void creq_set_detail(creq_err *err, int status, const char *msg,
                            const char *param, const char *code) {
    creq_set(err, status, msg);
    err->param = param;
    err->code = code;
}

static void creq_send(sock_t fd, const creq_err *err) {
    if (err->param)
        send_error_detail(fd, err->status, err->msg, err->param, err->code);
    else
        send_error(fd, err->status, err->msg);
}

// What every validation group reads besides the request it fills: the slot
// (its model, engine, tokenizer and sampler defaults), the surface, the tool
// envelope, and the turn's start as rendered.
typedef struct {
    slot_t *s;
    jv *req;
    int api;
    const tool_envelope *env;
    bool chat;
    bool reasoning_open;
    int think_mode;
} creq_ctx;

// R4.12.23: the extension fields' refusals name their field, as RI-5's
// sampling refusals below do; they used to send "param": null. The messages
// stay as they were, several of them listing a group of fields with their
// ranges, so `param` is what says which field of the group was wrong, and
// `code` separates a wrong type from a value outside its range.
static void refuse_field(creq_err *err, jv *req, const char *key, jtype want,
                         const char *msg) {
    jv *v = jv_get(req, key);
    creq_set_detail(err, 400, msg, key,
                    !absent(v) && v->type != want ? "invalid_type"
                                                  : "invalid_value");
}

// Name the field and the rule it broke: `param` names the field, and a wrong
// type (a number sent as a string) is told apart from a value out of range.
// `rule` states the accepted range, not the value the caller already knows.
static bool sampling_number(creq_err *err, jv *req, const char *key, double dflt,
                            double min, double max, const char *rule,
                            double *out) {
    jv *v = jv_get(req, key);
    char msg[192];
    if (!absent(v) && v->type != J_NUM) {
        snprintf(msg, sizeof(msg), "%s must be a number", key);
        creq_set_detail(err, 400, msg, key, "invalid_type");
        return false;
    }
    double n = absent(v) ? dflt : v->num;
    if (!fp_isfinite(n) || n < min || n > max) {
        snprintf(msg, sizeof(msg), "%s must be %s", key, rule);
        creq_set_detail(err, 400, msg, key, "invalid_value");
        return false;
    }
    *out = n;
    return true;
}

// Largest double strictly below 2^64, i.e. 2^64 - 2048: the next representable
// double IS 2^64, and converting that to uint64_t is undefined. Naming it lets
// the assertion below guarantee the cast rather than a runtime check that can
// never fire -- the range check already rejects anything above this, so a
// second `seed >= 2^64` test downstream would be dead code. If anyone widens
// this bound, the build stops instead of the behaviour going quietly undefined.
#define SEED_MAX 18446744073709549568.0
_Static_assert(SEED_MAX < 18446744073709551616.0,
               "seed bound must stay below 2^64 so the uint64_t cast is defined");

// negative sentinels: MT_UNLIMITED clamps to the context window later,
// The default transition sentence a forced reasoning close writes. Neutral
// between answering and calling a tool (the turn after it may be either),
// first person, and short: the sentence is generated INSIDE the reasoning
// channel and a caller reading the trace should see why it ends there.
#define REASON_BUDGET_MESSAGE "\nI have what I need; stopping deliberation here.\n"

// the other sentinels are request errors with distinct messages
enum { MT_FRACTIONAL = -5, MT_NEGATIVE = -4, MT_BAD_TYPE = -3,
       MT_NON_FINITE = -2, MT_UNLIMITED = -1 };

static int request_max_tokens(jv *req, int dflt) {
    jv *v = jv_get(req, "max_tokens");
    if (absent(v)) v = jv_get(req, "max_completion_tokens");
    // the Responses API's name for the same cap
    if (absent(v)) v = jv_get(req, "max_output_tokens");
    if (absent(v)) return dflt;
    if (v->type != J_NUM) return MT_BAD_TYPE;
    if (!fp_isfinite(v->num)) return MT_NON_FINITE;
    if (v->num < 0) return MT_NEGATIVE;
    if (v->num > INT_MAX) return INT_MAX;
    if (!whole_number(v->num)) return MT_FRACTIONAL;
    return (int)v->num;
}

bool request_keep_alive(jv *req, bool *present, int *seconds) {
    jv *v = jv_get(req, "keep_alive");
    if (!absent(v) && v->type != J_NUM) return false;
    *present = !absent(v);
    if (!*present) return true;
    if (!fp_isfinite(v->num) || v->num > INT_MAX || !whole_number(v->num))
        return false;
    *seconds = v->num < 0 ? -1 : (int)v->num;
    return true;
}

// SDKs routinely serialize neutral values for features this single-choice
// engine does not implement. Accept only the forms whose semantics are exactly
// a no-op; reject every value that would otherwise be silently ignored.
static const char *unsupported_completion_field(jv *req, int api) {
    jv *v = jv_get(req, "n");
    if (!absent(v) && (v->type != J_NUM || !fp_isfinite(v->num) || v->num != 1))
        return "n";
    v = jv_get(req, "frequency_penalty");
    if (!absent(v) && (v->type != J_NUM || !fp_isfinite(v->num) || v->num != 0))
        return "frequency_penalty";
    v = jv_get(req, "presence_penalty");
    if (!absent(v) && (v->type != J_NUM || !fp_isfinite(v->num) || v->num != 0))
        return "presence_penalty";
    v = jv_get(req, "logit_bias");
    if (!absent(v) && (v->type != J_OBJ || v->n != 0)) return "logit_bias";
    // echo and prompt_logprobs are served on /v1/completions (R4.8), where
    // the prompt is the caller's text; the chat surfaces render a prompt the
    // caller never wrote, so there is nothing of theirs to echo or score.
    v = jv_get(req, "echo");
    if (api != API_TEXT && !absent(v) && (v->type != J_BOOL || v->b))
        return "echo";
    v = jv_get(req, "conditional_tool_calls");
    if (api != API_CHAT && !absent(v) && (v->type != J_BOOL || v->b))
        return "conditional_tool_calls";
    v = jv_get(req, "prompt_logprobs");
    if (api != API_TEXT && !absent(v)) return "prompt_logprobs";
    // `user` is advisory rather than an inference control, but recognizing it
    // still means rejecting malformed values instead of accepting any JSON.
    v = jv_get(req, "user");
    if (!absent(v) && v->type != J_STR) return "user";
    return NULL;
}

// RUNNER_TEST_SCRIPTED_REPLY=1 at server start admits `runner_test_reply`, a
// string the sampler returns token for token (sample.h), for protocol tests;
// without it the field is refused, not ignored. `runner_test_fault: true` beside
// it ends the reply in an allocation failure. Returns the text (not owned) or
// NULL; *bad and *err when present and not admissible.
static const char *scripted_reply(creq_err *err, jv *req, bool *bad, bool *fault) {
    *bad = false;
    *fault = false;
    jv *v = jv_get(req, "runner_test_reply");
    jv *f = jv_get(req, "runner_test_fault");
    if (absent(v)) {
        if (!absent(f)) {
            creq_set(err, 400, "runner_test_fault needs runner_test_reply");
            *bad = true;
        }
        return NULL;
    }
    static _Atomic int on = -1;
    if (on < 0) {
        const char *env = getenv("RUNNER_TEST_SCRIPTED_REPLY");
        on = env && *env && strcmp(env, "0") != 0;
    }
    if (!on) {
        creq_set(err, 400, "runner_test_reply is a test hook; the server "
                            "was not started with RUNNER_TEST_SCRIPTED_REPLY=1");
        *bad = true;
        return NULL;
    }
    if (v->type != J_STR) {
        creq_set(err, 400, "runner_test_reply must be a string");
        *bad = true;
        return NULL;
    }
    if (!absent(f)) {
        if (f->type != J_BOOL) {
            creq_set(err, 400, "runner_test_fault must be a boolean");
            *bad = true;
            return NULL;
        }
        *fault = jv_bool(f, false);
    }
    return v->str;
}

// The scripted reply as token ids: the vocabulary's spelling when it decodes back
// byte for byte (specials as TOK_RAW), else one byte token per byte, which is what
// a script with spaces gets on the CI fixture. Returns the count (*ids to free),
// -1 on OOM, -2 when neither spelling reproduces the script.
static int scripted_reply_tokens(tokenizer *tok, const char *text,
                                 int32_t **ids) {
    *ids = NULL;
    int n = tok_encode_fit(tok, text, false, TOK_RAW, 0, ids);
    if (n < 0) return -1;
    size_t len = strlen(text), at = 0;
    bool exact = true;
    for (int i = 0; i < n && exact; i++) {
        char buf[512];
        int k = tok_decode(tok, (*ids)[i], buf, sizeof(buf));
        if (k == 0 && tok_is_control(tok, (*ids)[i])) {
            // a control token decodes to nothing; the script spelled it, so
            // consume its raw spelling (that is how a scripted `<|eom|>` or
            // `<s>` reaches the engine as the control token it is)
            const char *sp = tok_raw(tok, (*ids)[i]);
            size_t sl = sp ? strlen(sp) : 0;
            if (!sl || at + sl > len || memcmp(text + at, sp, sl)) exact = false;
            at += sl;
            continue;
        }
        if (k < 0 || at + (size_t)k > len || memcmp(text + at, buf, (size_t)k))
            exact = false;
        at += (size_t)(k > 0 ? k : 0);
    }
    if (exact && at == len) return n;
    free(*ids);
    // byte by byte, except that a control token spelled `<...>` in the
    // script is that token: the hook exists to drive the server's handling
    // of what a model emits, and a model emits `<|eom|>` as one id
    *ids = malloc(sizeof(int32_t) * (len ? len : 1));
    if (!*ids) return -1;
    int m = 0;
    for (size_t i = 0; i < len; ) {
        if (text[i] == '<') {
            const char *close = memchr(text + i, '>', len - i);
            if (close && close - (text + i) < 200) {
                char spelling[256];
                size_t sl = (size_t)(close - (text + i)) + 1;
                memcpy(spelling, text + i, sl);
                spelling[sl] = 0;
                int sid = tok_find(tok, spelling);
                if (sid >= 0 && tok_is_control(tok, sid)) {
                    (*ids)[m++] = sid;
                    i += sl;
                    continue;
                }
            }
        }
        char spelling[8];
        snprintf(spelling, sizeof(spelling), "<0x%02X>",
                 (unsigned)(unsigned char)text[i]);
        int id = tok_find(tok, spelling);
        if (id < 0) { free(*ids); *ids = NULL; return -2; }
        (*ids)[m++] = id;
        i++;
    }
    return m;
}

// a boolean request flag: absent takes the default, a non-boolean is an
// error rather than a silent `false`
bool request_bool(jv *req, const char *key, bool dflt, bool *out) {
    jv *v = jv_get(req, key);
    if (absent(v)) { *out = dflt; return true; }
    if (v->type != J_BOOL) return false;
    *out = v->b;
    return true;
}

// the caller's schema-constrained-output request: OpenAI response_format
// {type:"json_schema", json_schema:{schema:{...}}} or an Ollama-style
// "format" object. NULL when the request asked for no schema.
jv *request_schema(jv *req) {
    jv *rf = jv_get(req, "response_format");
    jv *sch = NULL;
    if (rf && strcmp(jv_str(jv_get(rf, "type"), ""), "json_schema") == 0) {
        jv *js = jv_get(rf, "json_schema");
        sch = js ? (jv_get(js, "schema") ? jv_get(js, "schema") : js) : NULL;
    }
    jv *fmt = jv_get(req, "format");
    if (!sch && fmt && fmt->type == J_OBJ) sch = fmt;
    // the Responses spelling of the same request. Resolved here rather than at
    // the route so the constrained-decoding path has exactly one entry point
    // regardless of which surface asked for it.
    if (!sch) {
        jv *tf = jv_get(jv_get(req, "text"), "format");
        if (tf && strcmp(jv_str(jv_get(tf, "type"), ""), "json_schema") == 0) {
            jv *inner = jv_get(tf, "schema");
            if (inner && inner->type == J_OBJ) sch = inner;
        }
    }
    return sch;
}

// did the caller ask for free-form JSON (rather than a schema)? Both dialects.
static bool request_json_mode(jv *req) {
    jv *rf = jv_get(req, "response_format");
    if (rf && strcmp(jv_str(jv_get(rf, "type"), ""), "json_object") == 0)
        return true;
    jv *tf = jv_get(jv_get(req, "text"), "format");
    return tf && strcmp(jv_str(jv_get(tf, "type"), ""), "json_object") == 0;
}

// The serving grammar and the replay grammar must be one compiler. The
// protocol is the effective one selected before rendering, including a
// generic fallback when the native syntax cannot enforce the tool schema.
static snode *tool_schema_compile(const tool_envelope *env, jv *final,
                                  bool thinking, bool reasoning_open,
                                  char *err, size_t cap) {
    snode *schema = NULL;
    if (env->proto == TP_HARMONY) {
        const char *only = env->kind == TCH_NAMED ? env->named : NULL;
        schema = schema_compile_harmony_turn(
            env->tools, env->kind == TCH_AUTO, only,
            env->kind == TCH_AUTO ? final : NULL,
            thinking, err, cap);
    } else if (env->proto == TP_GEMMA4) {
        const char *only = env->kind == TCH_NAMED ? env->named : NULL;
        schema = env->parallel && env->kind != TCH_AUTO
                   ? schema_compile_gemma4_parallel(env->tools, only,
                                                    err, cap)
                   : schema_compile_gemma4_turn(
                         env->tools, env->kind == TCH_AUTO, only,
                         env->kind == TCH_AUTO ? final : NULL,
                         thinking,
                         reasoning_open, env->parallel, err, cap);
    } else if (env->proto == TP_QWEN_XML) {
        schema = schema_compile_qwen_xml_turn(
            env->tools, env->kind == TCH_AUTO,
            env->kind == TCH_NAMED ? env->named : NULL,
            env->kind == TCH_AUTO ? final : NULL,
            env->parallel, err, cap);
    } else if (env->proto == TP_QWEN) {
        const char *only = env->kind == TCH_NAMED ? env->named : NULL;
        schema = env->parallel && env->kind != TCH_AUTO
                   ? schema_compile_qwen_parallel(env->tools, only,
                                                  err, cap)
                   : schema_compile_qwen_turn(
                         env->tools, env->kind == TCH_AUTO, only,
                         env->kind == TCH_AUTO ? final : NULL,
                         thinking,
                         env->parallel, err, cap);
    } else if (env->proto == TP_NEMOTRON) {
        // an auto turn is parse-only (tool_decl_native), so only a
        // required or named one reaches here
        schema = schema_compile_nemotron_turn(
            env->tools, env->kind == TCH_NAMED ? env->named : NULL,
            env->parallel, err, cap);
    } else if (env->proto == TP_MISTRAL) {
        schema = schema_compile_mistral_turn(
            env->tools, env->kind == TCH_AUTO,
            env->kind == TCH_NAMED ? env->named : NULL,
            env->kind == TCH_AUTO ? final : NULL,
            env->parallel, err, cap);
    } else if (env->proto == TP_MISTRAL_SYS) {
        schema = schema_compile_msys_turn(
            env->tools, env->kind == TCH_AUTO,
            env->kind == TCH_NAMED ? env->named : NULL,
            env->kind == TCH_AUTO ? final : NULL,
            env->parallel, err, cap);
    } else if (env->proto == TP_INKLING2) {
        const char *only = env->kind == TCH_NAMED ? env->named : NULL;
        schema = schema_compile_inkling2_turn(
            env->tools, env->kind == TCH_AUTO, only,
            env->kind == TCH_AUTO ? final : NULL,
            thinking, env->parallel, err, cap);
    } else if (env->proto == TP_ATEM && env->commentary) {
        // Muse-Glimmer-1.5: the 30B's choice below, each turn also admitting its `to=commentary` message
        const char *only = env->kind == TCH_NAMED ? env->named : NULL;
        final = env->kind == TCH_AUTO ? final : NULL;
        enum atem_turn_start start = !final && reasoning_open ? ATEM_TURN_AFTER_REASONING : ATEM_TURN_EITHER;
        schema = !final && !reasoning_open && env->parallel && env->kind != TCH_AUTO
                   ? schema_compile_atem15_parallel(env->tools, only, err, cap)
                   : schema_compile_atem15_turn(env->tools, final != NULL || env->kind == TCH_AUTO, only, final,
                                                start, err, cap);
    } else if (env->proto == TP_ATEM) {
        const char *only = env->kind == TCH_NAMED ? env->named : NULL;
        final = env->kind == TCH_AUTO ? final : NULL;
        schema = final
                   ? schema_compile_atem_turn(
                         env->tools, true, only, final, ATEM_TURN_EITHER,
                         err, cap)
                   : reasoning_open
                   ? schema_compile_atem_turn(
                         env->tools, env->kind == TCH_AUTO, only, NULL,
                         ATEM_TURN_AFTER_REASONING,
                         err, cap)
                   : env->parallel && env->kind != TCH_AUTO
                   ? schema_compile_atem_parallel(env->tools, only,
                                                 err, cap)
                   : schema_compile_atem_turn(
                         env->tools, env->kind == TCH_AUTO, only, NULL,
                         ATEM_TURN_EITHER,
                         err, cap);
    } else {
        jv *ej = json_parse(env->schema_src, strlen(env->schema_src));
        schema = ej ? (env->proto == TP_MUSE_USER
                       ? schema_compile_muse_user_payload(ej, err, cap)
                       : schema_compile(ej, err, cap)) : NULL;
        jv_free(ej);
    }
    return schema;
}

// Stable receipt names for the constrained protocols. Parse-only protocols
// never reach this table: their tokens already replay without a grammar.
static const struct { int proto; const char *name; } tool_grammars[] = {
    {TP_GENERIC, "generic"}, {TP_MUSE_USER, "muse_user"},
    {TP_ATEM, "atem"}, {TP_HARMONY, "harmony"}, {TP_GEMMA4, "gemma4"},
    {TP_INKLING2, "inkling2"}, {TP_QWEN, "qwen_json"},
    {TP_QWEN_XML, "qwen3_xml"}, {TP_NEMOTRON, "nemotron_json"},
    {TP_MISTRAL, "mistral_json"}, {TP_MISTRAL_SYS, "mistral_args"},
};

static const char *tool_grammar_name(int proto) {
    for (size_t i = 0; i < sizeof tool_grammars / sizeof *tool_grammars; i++)
        if (tool_grammars[i].proto == proto) return tool_grammars[i].name;
    return "unknown";
}

// R1.1.2: what shaped a served turn's output beyond the sampler. Each kind
// is a member of the receipt's "constraints" array, with what identifies it
// (a schema or tool list by the sha256 of its compact JSON, the stop
// sequences themselves), and a name in serve.shaped_by.
typedef struct {
    const char *kinds[10];
    int  n;
    sbuf json;   // the array's members, comma-separated
} turn_shape;

static void shape_open(turn_shape *t, const char *kind) {
    if (t->n < (int)(sizeof t->kinds / sizeof t->kinds[0])) t->kinds[t->n] = kind;
    sb_fmt(&t->json, "%s{\"kind\":\"%s\"", t->n ? "," : "", kind);
    t->n++;
}

static void json_digest(const jv *v, char hex[65]) {
    sbuf d = {0};
    jv_dump(v, &d);
    if (d.failed) snprintf(hex, 65, "unknown");
    else envelope_data_sha256(d.s, d.n, hex);
    free(d.s);
}

// R1.1.3.1: install exactly the tool constraint a served receipt carries.
// Older receipts name only a digest and cannot reconstruct a grammar.
bool completion_replay_tools(engine *e, jv *shape, jv *final,
                              char *why, size_t cap) {
    jv *tools = jv_get(shape, "declarations");
    jv *parallel = jv_get(shape, "parallel"), *thinking = jv_get(shape, "thinking");
    jv *open = jv_get(shape, "reasoning_open");
    const char *protocol = jv_str(jv_get(shape, "protocol"), "");
    if (!tools || !parallel || !thinking || !open || !protocol[0]) {
        snprintf(why, cap, "tools constraint lacks declarations or grammar settings "
                 "(declarations, parallel, protocol, thinking, reasoning_open, written since R1.1.3.1)");
        return false;
    }
    if (tools->type != J_ARR || parallel->type != J_BOOL || thinking->type != J_BOOL ||
        open->type != J_BOOL) {
        snprintf(why, cap, "malformed tools constraint");
        return false;
    }
    char hash[65];
    json_digest(tools, hash);
    if (strcmp(hash, jv_str(jv_get(shape, "sha256"), ""))) {
        snprintf(why, cap, "tools declarations do not match their sha256");
        return false;
    }
    int proto = -1;
    for (size_t i = 0; i < sizeof tool_grammars / sizeof *tool_grammars; i++)
        if (!strcmp(protocol, tool_grammars[i].name)) proto = tool_grammars[i].proto;
    if (proto < 0) {
        snprintf(why, cap, "unsupported tools protocol: %s", protocol);
        return false;
    }
    const char *choice = jv_str(jv_get(shape, "choice"), "");
    const char *name = jv_str(jv_get(shape, "name"), "");
    sbuf ch = {0};
    if (!strcmp(choice, "named") && name[0]) {
        sb_lit(&ch, "{\"type\":\"function\",\"function\":{\"name\":");
        sb_str(&ch, name);
        sb_lit(&ch, "}}");
    } else if (!strcmp(choice, "auto") || !strcmp(choice, "required")) {
        sb_str(&ch, choice);
    } else {
        snprintf(why, cap, "malformed tools choice or name");
        return false;
    }
    jv *tc = ch.failed ? NULL : json_parse(ch.s, ch.n);
    free(ch.s);
    tool_envelope env = {0};
    int built = tc ? tool_envelope_build_ex(tools, tc, final, parallel->b,
                                          &env, why, (int)cap) : TOOL_ENVELOPE_OOM;
    jv_free(tc);
    if (built != TOOL_ENVELOPE_READY) {
        if (built == TOOL_ENVELOPE_OOM) snprintf(why, cap, "out of memory rebuilding tools");
        return false;
    }
    env.proto = proto;
    env.tools = tools;
    snode *schema = tool_schema_compile(&env, final, thinking->b, open->b, why, cap);
    tool_envelope_free(&env);
    if (!schema) return false;
    schema_free((snode *)e->schema);
    e->schema = schema;
    sval_init(&e->sv, schema);
    e->constraint_includes_prelude = proto == TP_HARMONY || proto == TP_INKLING2;
    e->emit_think_prelude = e->m->think_open && proto != TP_HARMONY &&
                            proto != TP_INKLING2;
    return true;
}

// A grammar is a constraint only when one was compiled: a parse-only
// envelope (a native protocol read on the way out) leaves the tokens the
// sampler's, and a replay reproduces them.
static void turn_shape_of(turn_shape *t, jv *req, const engine *e,
                          const tool_envelope *env, bool constrain, jv *sch, int think_mode,
                          bool reasoning_open,
                          const char *const *stops, int n_stops,
                          const int *req_stops, int n_req_stops, const char *script_text) {
    char h[65];
    // the caller's schema shapes the turn directly, or as the final branch
    // of an auto tool turn's envelope
    jv *used = constrain ? (env->kind == TCH_AUTO ? request_schema(req) : NULL)
                         : sch;
    if (used) {
        json_digest(used, h);
        shape_open(t, "json_schema");
        sb_fmt(&t->json, ",\"sha256\":\"%s\"}", h);
    } else if (e->json_mode) {
        shape_open(t, "json_mode");
        sb_lit(&t->json, "}");
    }
    if (constrain) {
        json_digest(env->tools, h);
        shape_open(t, "tools");
        sb_fmt(&t->json, ",\"sha256\":\"%s\",\"choice\":\"%s\"", h,
               env->kind == TCH_REQUIRED ? "required"
             : env->kind == TCH_NAMED ? "named" : "auto");
        if (env->kind == TCH_NAMED && env->named) {
            sb_lit(&t->json, ",\"name\":\"");
            sb_esc(&t->json, env->named, strlen(env->named));
            sb_lit(&t->json, "\"");
        }
        sb_fmt(&t->json, ",\"parallel\":%s,\"protocol\":\"%s\",\"thinking\":%s,"
                         "\"reasoning_open\":%s,\"declarations\":",
               env->parallel ? "true" : "false", tool_grammar_name(env->proto),
               think_mode != THINK_OFF ? "true" : "false",
               reasoning_open ? "true" : "false");
        jv_dump(env->tools, &t->json);
        sb_lit(&t->json, "}");
    }
    if (n_stops || n_req_stops) {
        shape_open(t, "stop");
        sb_lit(&t->json, ",\"sequences\":[");
        for (int i = 0; i < n_stops; i++) {
            sb_lit(&t->json, i ? ",\"" : "\"");
            sb_esc(&t->json, stops[i], strlen(stops[i]));
            sb_lit(&t->json, "\"");
        }
        sb_lit(&t->json, "]");
        if (n_req_stops) {
            sb_lit(&t->json, ",\"token_ids\":[");
            for (int i = 0; i < n_req_stops; i++)
                sb_fmt(&t->json, "%s%d", i ? "," : "", req_stops[i]);
            sb_lit(&t->json, "]");
        }
        sb_lit(&t->json, "}");
    }
    // R1.1.3.3: the budget and the loop guard with what --verify needs to
    // run them again: the forced close's sentence as the token ids it writes
    // (set only with a budget: the guard alone closes bare,
    // creq_budget_message), and the guard's settings
    if (e->think_budget > 0) {
        shape_open(t, "reasoning_budget");
        sb_fmt(&t->json, ",\"tokens\":%d,\"message_tokens\":[", e->think_budget);
        for (int i = 0; i < e->think_msg_n; i++)
            sb_fmt(&t->json, "%s%d", i ? "," : "", (int)e->think_msg[i]);
        sb_lit(&t->json, "]}");
    }
    // special_tokens spells each generated control token in the text, so it
    // shapes the recorded output and where a stop string can match; a replay
    // decodes the same bytes only if the record says so. A scripted reply is
    // the answer itself: its digest tells two scripted turns apart.
    const char *flags[5];
    int nf = 0;
    if (e->think_smp)      flags[nf++] = "reasoning_sampling";
    if (e->loop_guard)     flags[nf++] = "loop_guard";
    if (e->ignore_eos)     flags[nf++] = "ignore_eos";
    if (e->render_special) flags[nf++] = "special_tokens";
    if (script_text)       flags[nf++] = "scripted";
    for (int i = 0; i < nf; i++) {
        shape_open(t, flags[i]);
        if (!strcmp(flags[i], "scripted")) {
            envelope_data_sha256(script_text, strlen(script_text), h);
            sb_fmt(&t->json, ",\"sha256\":\"%s\"", h);
        }
        if (!strcmp(flags[i], "loop_guard")) {
            sb_fmt(&t->json, ",\"span\":%d,\"repeats\":%d,\"window\":%d,"
                             "\"max_closes\":%d,\"everywhere\":%s",
                   e->loop_span, e->loop_repeats, e->loop_window,
                   e->loop_max_closes, e->loop_all ? "true" : "false");
        }
        sb_lit(&t->json, "}");
    }
}

// One receipt per finished generation in the CLI transcript's format, so --verify
// replays it: ids, sampler settings and start state, digests, and "serve",
// "constraints" (which --verify refuses to replay without), "tool_calls" and
// "tool_results". Returns NULL, or why nothing was written.
static const char *serve_receipt(slot_t *s, engine *e, gen_ctx *g,
                                 const char *prompt, int api, bool chat,
                                 uint64_t gen_rng, int max_tokens, int n_prompt,
                                 int n_gen, int cached, const char *reuse,
                                 bool spec_used, bool reasoning_open,
                                 const char *cut,
                                 const turn_shape *shape,
                                 const char *ctx_id, jv *req, char file[64],
                                 char chain[65]) {
    model_t *m = s->m;
    char msha[65], bsha[65];
    if (!provenance_digests(msha, bsha))
        return "the served model file is not the one loaded (or its digest "
               "failed); no receipt can name it";
    if (g->raw.failed) return "out of memory capturing the output";
    sbuf sj = {0};
    // R1.1.3.2: reasoning_open says the prompt left the turn inside the
    // model's reasoning block, so the output's first bytes were reasoning. A
    // replay that matches stop sequences on the visible text, or holds a
    // grammar back until the reasoning closes, starts from the same place.
    sb_fmt(&sj, "{\"api\":\"%s\",\"request_id\":\"%s\",\"prompt_reuse\":"
                "\"%s\",\"cached_tokens\":%d,\"reasoning_open\":%s,\"shaped_by\":[",
           api == API_TEXT ? "completions" : api == API_CHAT ? "chat.completions"
         : api == API_RESPONSES ? "responses" : "messages",
           g->id, reuse ? reuse : "none", cached, reasoning_open ? "true" : "false");
    for (int i = 0; i < shape->n && i < 10; i++)
        sb_fmt(&sj, "%s\"%s\"", i ? "," : "", shape->kinds[i]);
    sb_lit(&sj, "]");
    if (e->n_spell > 0) {
        sb_lit(&sj, ",\"spell_ids\":[");
        for (int i = 0; i < e->n_spell; i++)
            sb_fmt(&sj, "%s%d", i ? "," : "", e->spell_ids[i]);
        sb_lit(&sj, "]");
    }
    // R10.12.3.2: a turn the server cut from outside the model (a cancel, the
    // request's deadline, the drain) ends at a token the model did not
    // choose; --verify replays the recorded tokens and no further
    if (cut) sb_fmt(&sj, ",\"cut\":\"%s\"", cut);
    const char *hdr = inkling_ended_turn_header(s, e, chat);
    if (hdr) {
        sb_lit(&sj, ",\"ended_at\":\"turn_header\",\"turn_header\":\"");
        sb_esc(&sj, hdr, strlen(hdr));
        sb_lit(&sj, "\"");
    }
    // R1.12.2: the KV snapshot this request's prompt started from
    char origin[256];
    if (ctx_id && (kvsnap_auto_origin(e, ctx_id, origin, sizeof origin) ||
                   prefix_context_origin(ctx_id, origin, sizeof origin)))
        sb_fmt(&sj, ",\"kv_snapshot\":%s", origin);
    sb_lit(&sj, "}");
    sb_put(&sj, "", 1);
    sbuf cj = {0}, tj = {0};
    if (shape->n) {
        sb_lit(&cj, "[");
        sb_put(&cj, shape->json.s, shape->json.n);
        sb_lit(&cj, "]");
        sb_put(&cj, "", 1);
    }
    if (g->n_calls) {
        sb_lit(&tj, "[");
        sb_put(&tj, g->calls.s, g->calls.n);
        if (g->call_open) sb_lit(&tj, "\"}");   // cut off mid-call: as delivered
        sb_lit(&tj, "]");
        sb_put(&tj, "", 1);
    }
    bool rj_oom;
    char *rj = prior_results_json(req, api, &rj_oom);
    if (sj.failed || cj.failed || tj.failed || shape->json.failed || g->calls.failed ||
        rj_oom) {
        free(sj.s); free(cj.s); free(tj.s); free(rj);
        return "out of memory building the receipt";
    }
    char gname[128] = "cpu";
    const bool on_gpu = model_uses_gpu(m);
    if (on_gpu && !gpu_available(gname, (int)sizeof gname))
        snprintf(gname, sizeof gname, "gpu");
    const char *apath = s->adapter >= 0 ? SV.adapters[s->adapter].path
                                        : SV.mp.lora_path;
    int env_state = 0;
    bool env_known = provenance_envelope_state(&env_state);
    char route_json[MODEL_ROUTE_RECEIPT_CAP];
    model_route_receipt_json(m, route_json, sizeof route_json);
    tok_route_append(route_json, sizeof route_json, s->tok);
    transcript_info ti = {
        .runner_version = RUNNER_VERSION,
        .compiler = __VERSION__,
#ifdef _WIN32
        .os = "windows",
#elif defined(__APPLE__)
        .os = "macos",
#else
        .os = "linux",
#endif
        .arch = RUNNER_BUILD_ARCH,
#ifdef RUNNER_T3_BUILD
        .build_flavor = "t3",
#endif
        .device = on_gpu ? gname : "cpu", .gpu = on_gpu,
        .gpu_layers = model_gpu_layer_count(m),
        .gpu_window = gpu_prompt_window(m),
        .gpu_route = gpu_route_record(m),
        .threads = m->tp ? tpool_size(m->tp) : 0, .n_ctx = m->n_ctx,
        .n_batch = m->n_batch, .kv_q8 = m->kv_q8, .kv_fp4 = m->kv_fp4,
        .kv_split = m->kv_split, .kv_f32 = m->kv_f32,
        .model_path = m->path,
        .route_json = route_json,
        .adapter_path = apath, .adapter_scale = SV.mp.lora_scale,
        .seed = gen_rng,
        .temp = s->smp.temp, .top_p = s->smp.top_p, .min_p = s->smp.min_p,
        .repeat_penalty = s->smp.repeat_penalty, .top_k = s->smp.top_k,
        .n_predict = max_tokens, .bos = true,
        .prompt_text = prompt,
        .prompt_tokens = e->hist, .n_prompt = n_prompt,
        .output_text = g->raw.s ? g->raw.s : "", .output_text_len = g->raw.n,
        .output_tokens = e->hist + n_prompt, .n_output = n_gen,
        .hit_stop = e->hit_stop,
        .spec_source = spec_used ? (e->dm ? "model" : e->mtp_on ? "mtp"
                                   : e->lookup_on ? "lookup" : NULL) : NULL,
        .spec_default = spec_used && e->draft_default,
        .spec_rounds = e->spec_st.rounds, .spec_drafted = e->spec_st.drafted,
        .spec_accepted = e->spec_st.accepted,
        .spec_lk_drafted = e->spec_st.lk_drafted,
        .spec_lk_accepted = e->spec_st.lk_accepted,
        .adapter_sig_json = s->adapter >= 0 && SV.adapters[s->adapter].sig_json[0]
                            ? SV.adapters[s->adapter].sig_json : NULL,
        .model_sha256 = msha, .binary_sha256 = bsha,
        .template_name = chat ? template_name(s->tmpl) : "raw",
        .serve_json = sj.s,
        .constraints_json = cj.s,
        .tool_calls_json = tj.s,
        .tool_results_json = rj,
        .envelope_known = env_known, .envelope_state = env_state,
    };
    char wj[192] = "";
    if (SV.wm_on)
        snprintf(wj, sizeof wj, "{\"scheme\":\"%s\",\"key_id\":\"%s\","
                 "\"layers\":%d,\"context\":%d,\"marked_tokens\":%d}",
                 WM_SCHEME, SV.wm_key.id, WM_LAYERS, WM_CONTEXT, s->wm.marked);
    ti.watermark_json = wj[0] ? wj : NULL;
    bool ok = receipts_write(&ti, file, chain);
    free(sj.s);
    free(cj.s);
    free(tj.s);
    free(rj);
    return ok ? NULL : "the receipt could not be written (see server log)";
}

// One request's settings, read and checked before the slot takes any of them
// (completion_read), then installed on the slot's sampler and engine
// (completion_apply). A request refused while it is read leaves the slot as it
// found it. Pointers borrow from the request JSON, which outlives the request;
// schema is compiled here and owned by the engine once applied.
typedef struct {
    bool cache_prompt, share_prefix;
    const char *script_text;          // runner_test_reply, when given
    bool script_fault;                // runner_test_fault: end it in a fault
    double req_deadline;              // 0: none
    double temp, top_p, min_p, top_k, repeat_penalty;
    uint64_t seed;                    // exact (request_seed); meaningful when seed_given
    bool seed_given;                  // the request sent a seed (0 is one)
    int max_tokens;
    bool stream, include_usage;
    bool want_lp;
    int lp_n;
    bool special_tokens;
    bool cl_on, cl_render;
    double cl_probe_d, confirm_below;
    bool echo;
    int plp;                          // -1 = prompt_logprobs absent or null
    const char *ctx_id;
    const char *stops[4];
    int n_stops;
    int req_stops[16];
    int n_req_stops;
    bool constrain;                   // tools under a grammar
    jv *sch;                          // the request's own schema, when no envelope constrains
    snode *schema;
    // what completion_apply installs on the engine
    int think_budget;
    bool think_smp;
    float think_temp, think_top_p, think_min_p;
    int think_top_k;
    bool loop_guard, loop_all;
    bool ignore_eos;              // R10.31: this request's, the server's --ignore-eos when it names none
    int loop_span, loop_repeats, loop_window, loop_max_closes;
    int32_t think_msg[sizeof(((engine *)0)->think_msg) / sizeof(int32_t)];
    int think_msg_n;
    bool hints;                       // draft hints tokenized into s->hint_buf
    int hint_len;
    bool json_mode;
} completion_req;

// The request's shape: fields this engine refuses outright, the test-reply
// hook, and the two cache switches.
static bool creq_shape(const creq_ctx *c, completion_req *q, creq_err *err) {
    jv *req = c->req;
    int api = c->api;
    const char *unsupported = unsupported_completion_field(req, api);
    if (unsupported) {
        char msg[128];
        snprintf(msg, sizeof(msg), "%s has unsupported semantics", unsupported);
        creq_set(err, 400, msg);
        return false;
    }
    bool script_bad = false, script_fault = false;
    const char *script_text = scripted_reply(err, req, &script_bad, &script_fault);
    if (script_bad) return false;
    bool cache_prompt = true;
    bool share_prefix = true;
    if (!request_bool(req, "cache_prompt", true, &cache_prompt)) {
        creq_set(err, 400, "cache_prompt must be a boolean");
        return false;
    }
    if (!request_bool(req, "prefix_cache", true, &share_prefix)) {
        creq_set(err, 400, "prefix_cache must be a boolean");
        return false;
    }
    q->cache_prompt = cache_prompt;
    q->share_prefix = share_prefix;
    q->script_text = script_text;
    q->script_fault = script_fault;
    return true;
}

static bool creq_deadline(const creq_ctx *c, completion_req *q, creq_err *err) {
    jv *req = c->req;
    // Per-request deadline. A wall-clock bound is what a batching server owes
    // its clients that a serial one does not: your latency now depends on who
    // else is on the box, so there has to be a point past which you get your
    // (still valid, still schema-conforming) answer regardless. Expiry is a
    // truncation, not an error — it ends the generation and lets the normal
    // close path run, so finish_reason is "length" and constrained output is
    // closed to a legal document exactly as a token-ceiling hit would be.
    double req_timeout = SV.req_timeout;
    double rt;
    if (!request_number(req, "timeout", req_timeout, 0, 86400.0, &rt)) {
        creq_set(err, 400, "timeout out of range");
        return false;
    }
    req_timeout = rt;
    double req_deadline = req_timeout > 0 ? now_s() + req_timeout : 0;
    q->req_deadline = req_deadline;
    return true;
}

// seed is engine state, a uint64, and the request runs the one it sent. A
// double holds every integer below 2^53 and not every one above, so an
// integer literal longer than fifteen digits is read from its digits (json.h
// num_text): read as a double, 9007199254740993 ran, and was reported, as
// 9007199254740992, and 2^64 - 1 was refused as 2^64 (2026-10-16, the
// review's fork_seed finding, which this read shared).
static bool request_seed(creq_err *err, jv *req, uint64_t *out, bool *given) {
    jv *v = jv_get(req, "seed");
    *out = 0;
    *given = false;
    if (absent(v)) return true;
    if (v->type != J_NUM) {
        creq_set_detail(err, 400, "seed must be a number", "seed", "invalid_type");
        return false;
    }
    bool in_range;
    if (v->num_text) {
        char *end = NULL;
        errno = 0;
        unsigned long long u = strtoull(v->num_text, &end, 10);
        in_range = v->num_text[0] != '-' && errno != ERANGE && end && !*end;
        *out = (uint64_t)u;
    } else {
        in_range = fp_isfinite(v->num) && v->num >= 0 && v->num <= SEED_MAX;
        // fractional is its own message: 1.5 is inside the range
        if (in_range && !whole_number(v->num)) {
            creq_set_detail(err, 400, "seed must be a whole number", "seed", "invalid_value");
            return false;
        }
        if (in_range) *out = (uint64_t)v->num;
    }
    if (!in_range) {
        creq_set_detail(err, 400, "seed must be between 0 and 18446744073709551615",
                        "seed", "invalid_value");
        return false;
    }
    // 0 is a seed like any other: it is mixed into the sampler's state
    // (sampler_seed_state), never installed as the xorshift64's fixed point
    // it was refused for when seeds were installed raw. Presence, not the
    // value, says the request fixed its seed.
    *given = true;
    return true;
}

static bool creq_sampling(const creq_ctx *c, completion_req *q, creq_err *err) {
    slot_t *s = c->s;
    jv *req = c->req;
    // per-request sampling params start from the server defaults every time —
    // one request's overrides must not leak into the next on this slot; only
    // the rng STATE carries across so sampling sequences stay diverse
    double temp, top_p, min_p, top_k, repeat_penalty;
    uint64_t seed;
    bool seed_given;
    if (!sampling_number(err, req, "temperature", s->smp_base.temp,
                         0, FLT_MAX, "0 or greater", &temp) ||
        !sampling_number(err, req, "top_p", s->smp_base.top_p,
                         0, 1, "between 0 and 1", &top_p) ||
        !sampling_number(err, req, "min_p", s->smp_base.min_p,
                         0, 1, "between 0 and 1", &min_p) ||
        !sampling_number(err, req, "top_k", s->smp_base.top_k,
                         0, INT_MAX, "between 0 and 2147483647", &top_k) ||
        // the model's family preset decides the default; a client that wants
        // no penalty at all asks for 1. Zero is rejected rather than treated
        // as "off": the penalty divides by it.
        !sampling_number(err, req, "repeat_penalty", s->smp_base.repeat_penalty,
                         FLT_MIN, FLT_MAX,
                         "greater than 0 (send 1 for no penalty)",
                         &repeat_penalty) ||
        !request_seed(err, req, &seed, &seed_given))
        return false;   // the reader already answered, naming the field
    // top_k and seed are held as integer engine state, so accepting 2.5 and
    // truncating it to 2 would run the request with settings the caller did
    // not ask for. Not "out of range": 2.5 is inside every bound top_k has,
    // and saying otherwise sends a caller hunting for a limit they never
    // exceeded. One field per message, so a request setting both learns which
    // of them was wrong.
    if (!whole_number(top_k)) {
        creq_set_detail(err, 400, "top_k must be a whole number",
                          "top_k", "invalid_value");
        return false;
    }
    q->top_p = top_p;
    q->min_p = min_p;
    q->top_k = top_k;
    q->seed = seed;
    q->seed_given = seed_given;
    q->repeat_penalty = repeat_penalty;
    q->temp = temp;
    return true;
}

// max_tokens, in any of its three spellings.
static bool creq_max_tokens(const creq_ctx *c, completion_req *q, creq_err *err) {
    jv *req = c->req;
    int max_tokens = request_max_tokens(req, SV.n_predict_cap);
    if (max_tokens == MT_NON_FINITE) {
        creq_set(err, 400, "max_tokens out of range");
        return false;
    }
    if (max_tokens == MT_BAD_TYPE) {
        creq_set(err, 400, "max_tokens must be a number");
        return false;
    }
    // Distinct from MT_BAD_TYPE on purpose: 1.5 *is* a number, so telling a
    // caller it is not sends them looking for a type bug they do not have.
    // Name the actual rule.
    if (max_tokens == MT_FRACTIONAL) {
        creq_set(err, 400, "max_tokens must be a whole number");
        return false;
    }
    if (max_tokens == MT_NEGATIVE) {
        creq_set(err, 400, "max_tokens must be non-negative");
        return false;
    }
    q->max_tokens = max_tokens;
    return true;
}

static bool creq_reasoning_budget(const creq_ctx *c, completion_req *q, creq_err *err) {
    engine *e = &c->s->e;
    jv *req = c->req;
    // R4.12.16 reasoning budget: cap the tokens a turn may spend INSIDE its
    // reasoning channel, leaving the answer's budget untouched. The request
    // field overrides the server default (--reasoning-budget); 0 turns it
    // off for this request even when the server set one. The cap is refused
    // rather than ignored on a model whose reasoning close is not a single
    // token, because a budget that silently never fires is worse than an
    // error: the caller reads a long reasoning trace as the model's choice.
    int reason_budget = SV.reasoning_budget;
    jv *rb = jv_get(req, "reasoning_max_tokens");
    if (!absent(rb)) {
        double rbv = 0;
        if (!request_number(req, "reasoning_max_tokens", 0, 0, INT_MAX, &rbv) ||
            !whole_number(rbv)) {
            creq_set(err, 400, "reasoning_max_tokens must be a whole number "
                                "of tokens, zero or more");
            return false;
        }
        reason_budget = (int)rbv;
        if (reason_budget > 0 && e->think_end_id < 0) {
            creq_set(err, 400, "reasoning_max_tokens needs a model whose "
                                "reasoning turn ends on a single token; this "
                                "model declares none");
            return false;
        }
    }
    q->think_budget = e->think_end_id >= 0 ? reason_budget : 0;
    return true;
}

static bool creq_reasoning_sampling(const creq_ctx *c, completion_req *q, creq_err *err) {
    model_t *m = c->s->m;
    jv *req = c->req;
    double top_p = q->top_p;
    double min_p = q->min_p;
    double top_k = q->top_k;
    // R4.12.17: the reasoning channel's own sampling. A reasoning turn and an
    // answer are different jobs -- a loop needs randomness to escape it,
    // while a tool call's arguments must stay deterministic -- so these apply
    // only while the turn is a reasoning turn. Absent, nothing changes: a
    // greedy request stays greedy everywhere, which is what the gate
    // harnesses and the KLD tooling rely on.
    q->think_smp = false;
    {
        jv *rt = jv_get(req, "reasoning_temperature");
        bool any = !absent(rt) || SV.reasoning_temp_set;
        double rtemp = 0, rtop_p = top_p, rmin_p = min_p, rtop_k = top_k;
        if (any) {
            if (!request_number(req, "reasoning_temperature",
                                SV.reasoning_temp_set ? SV.reasoning_temp : 0,
                                0, 2, &rtemp)) {
                refuse_field(err, req, "reasoning_temperature", J_NUM,
                             "reasoning_temperature must be a number in 0..2");
                return false;
            }
            const char *bad = NULL;
            if (!request_number(req, "reasoning_top_p", top_p, 0, 1, &rtop_p))
                bad = "reasoning_top_p";
            else if (!request_number(req, "reasoning_min_p", min_p, 0, 1, &rmin_p))
                bad = "reasoning_min_p";
            else if (!request_number(req, "reasoning_top_k", top_k, 0, 1000, &rtop_k) ||
                     !whole_number(rtop_k))
                bad = "reasoning_top_k";
            if (bad) {
                refuse_field(err, req, bad, J_NUM,
                             "reasoning_top_p, reasoning_min_p and "
                             "reasoning_top_k must be in range "
                             "(0..1, 0..1, 0..1000 whole)");
                return false;
            }
            // Refused rather than ignored on a model with no reasoning
            // channel: a knob that silently does nothing has the caller
            // reading an unchanged trace as the setting's effect.
            if (!m->think_open || !m->think_close) {
                creq_set_detail(err, 400, "reasoning_temperature needs a model "
                                  "with a reasoning channel; this model "
                                  "declares none", "reasoning_temperature",
                                  "unsupported_parameter");
                return false;
            }
            q->think_smp = true;
            q->think_temp = (float)rtemp;
            q->think_top_p = (float)rtop_p;
            q->think_min_p = (float)rmin_p;
            q->think_top_k = (int)rtop_k;
        }
    }
    return true;
}

// R10.31: ignore_eos on a completion request, as vLLM's and llama.cpp's servers take it: the model's
// end-of-text token no longer ends the turn, so it runs to max_tokens, a fixed-length rollout. The
// sessions route read it already; this is every completion surface. The server's --ignore-eos is the
// default, and null reads as absent. A grammar's completed document still ends the turn.
static bool creq_ignore_eos(const creq_ctx *c, completion_req *q, creq_err *err) {
    bool v = SV.ignore_eos;
    if (!request_bool(c->req, "ignore_eos", SV.ignore_eos, &v)) {
        refuse_field(err, c->req, "ignore_eos", J_BOOL, "ignore_eos must be a boolean");
        return false;
    }
    q->ignore_eos = v;
    return true;
}

static bool creq_loop_guard(const creq_ctx *c, completion_req *q, creq_err *err) {
    model_t *m = c->s->m;
    jv *req = c->req;
    // R4.12.18 loop guard (detect and force-close). Off unless asked for.
    // Reasoning-only by default: every measured runaway is a reasoning turn,
    // and a repeated span in an ANSWER is often a legitimate table or list,
    // so the widening is a deliberate request rather than the default.
    q->loop_guard = false;
    {
        bool want = SV.loop_guard;
        if (!request_bool(req, "loop_guard", want, &want)) {
            refuse_field(err, req, "loop_guard", J_BOOL,
                         "loop_guard must be a boolean");
            return false;
        }
        if (want) {
            double span = 8, reps = 3, win = 256;
            bool all = false;
            const char *bad = NULL;
            if (!request_number(req, "loop_guard_span", 8, 2, 128, &span) ||
                !whole_number(span))
                bad = "loop_guard_span";
            else if (!request_number(req, "loop_guard_repeats", 3, 2, 16, &reps) ||
                     !whole_number(reps))
                bad = "loop_guard_repeats";
            else if (!request_number(req, "loop_guard_window", 256, 16, 4096, &win) ||
                     !whole_number(win))
                bad = "loop_guard_window";
            if (bad) {
                refuse_field(err, req, bad, J_NUM,
                             "loop_guard_span (2..128), loop_guard_repeats "
                             "(2..16) and loop_guard_window (16..4096) must "
                             "be whole numbers in range");
                return false;
            }
            double closes = 3;
            if (!request_number(req, "loop_guard_max_closes", 3, 1, 16, &closes) ||
                !whole_number(closes)) {
                refuse_field(err, req, "loop_guard_max_closes", J_NUM,
                             "loop_guard_max_closes must be a whole "
                             "number in 1..16");
                return false;
            }
            if (!request_bool(req, "loop_guard_everywhere", false, &all)) {
                refuse_field(err, req, "loop_guard_everywhere", J_BOOL,
                             "loop_guard_everywhere must be a boolean");
                return false;
            }
            // Each value is in its own range here; it is the window that has
            // to be wide enough to hold the repetition asked for.
            if (span * reps > win) {
                creq_set_detail(err, 400, "loop_guard_span times "
                                  "loop_guard_repeats must fit inside "
                                  "loop_guard_window", "loop_guard_window",
                                  "invalid_value");
                return false;
            }
            // Refused rather than ignored where it could never fire: without a
            // reasoning channel and without the widening there is no region to
            // watch, and a guard that silently never runs is worse than none.
            if (!all && (!m->think_open || !m->think_close)) {
                creq_set_detail(err, 400, "loop_guard watches the reasoning "
                                  "channel; this model declares none. Set "
                                  "loop_guard_everywhere to watch the whole "
                                  "turn", "loop_guard", "unsupported_parameter");
                return false;
            }
            q->loop_guard = true;
            q->loop_all = all;
            q->loop_span = (int)span;
            q->loop_repeats = (int)reps;
            q->loop_window = (int)win;
            q->loop_max_closes = (int)closes;
        }
    }
    return true;
}

static bool creq_budget_message(const creq_ctx *c, completion_req *q, creq_err *err) {
    slot_t *s = c->s;
    jv *req = c->req;
    // The sentence the forced close writes before the close token: a bare end tag
    // costs accuracy (HumanEval 79% against 89% with a message, llama.cpp's budget
    // measurement), so the default is a short neutral one and "" asks for none.
    // Tokenized here, off the generation loop; too long for the buffer is refused.
    q->think_msg_n = 0;
    if (q->think_budget > 0) {
        const char *msg = REASON_BUDGET_MESSAGE;
        bool msg_is_default = true;
        jv *rm = jv_get(req, "reasoning_budget_message");
        if (!absent(rm)) {
            if (rm->type != J_STR) {
                creq_set(err, 400, "reasoning_budget_message must be a string");
                return false;
            }
            msg = rm->str;
            msg_is_default = false;
        } else if (SV.reasoning_budget_message) {
            msg = SV.reasoning_budget_message;
            msg_is_default = false;
        }
        if (*msg) {
            // tok_encode writes at most `cap` and says nothing about the
            // rest, so a long sentence would come back looking like a fitting
            // one. tok_encode_fit sizes the buffer to the text and returns the
            // TRUE count, which is what a fit decision needs.
            int cap = (int)(sizeof(q->think_msg) / sizeof(*q->think_msg));
            int32_t *enc = NULL;
            int n = tok_encode_fit(s->tok, msg, false, TOK_TEXT, 0, &enc);
            bool fits = n > 0 && n <= cap;
            if (fits) memcpy(q->think_msg, enc, sizeof(int32_t) * (size_t)n);
            free(enc);
            if (!fits && !msg_is_default) {
                // the caller chose these words; truncating them would put
                // half a sentence in the model's voice
                creq_set(err, 400, "reasoning_budget_message does not fit the "
                                    "forced close; use a shorter sentence");
                return false;
            }
            // the built-in line on a vocabulary that spells it too expensively
            // (byte fallback): close bare rather than refuse a request the
            // caller never asked to carry a sentence at all
            q->think_msg_n = fits ? n : 0;
        }
    }
    return true;
}

static bool creq_stream(const creq_ctx *c, completion_req *q, creq_err *err) {
    jv *req = c->req;
    // "stream":"true" used to read as false and answer with a buffered
    // body, leaving a client that expected SSE waiting on events that
    // would never arrive
    bool stream = false;
    if (!request_bool(req, "stream", false, &stream)) {
        creq_set(err, 400, "stream must be a boolean");
        return false;
    }
    bool include_usage = false;
    jv *stream_options = jv_get(req, "stream_options");
    if (!absent(stream_options)) {
        if (stream_options->type != J_OBJ) {
            creq_set(err, 400, "stream_options must be an object");
            return false;
        }
        if (!request_bool(stream_options, "include_usage", false,
                          &include_usage)) {
            creq_set(err, 400,
                       "stream_options.include_usage must be a boolean");
            return false;
        }
    }
    q->stream = stream;
    q->include_usage = include_usage;
    return true;
}

static bool creq_logprobs(const creq_ctx *c, completion_req *q, creq_err *err) {
    jv *req = c->req;
    int api = c->api;
    // OpenAI logprobs. Chat uses a boolean plus top_logprobs; legacy text
    // completions use logprobs itself as the requested alternative count.
    // The engine stores one request-sized diagnostic table. Buffered replies
    // serialize it with the choice; streams send it in one diagnostic chunk
    // immediately before the terminal finish chunk.
    bool lp_on = false;
    if (api == API_CHAT && !request_bool(req, "logprobs", false, &lp_on)) {
        creq_set(err, 400, "logprobs must be a boolean");
        return false;
    }
    double lp_num = 0;
    if (api == API_TEXT &&
        (!request_number(req, "logprobs", 0, 0, 20, &lp_num) ||
         !whole_number(lp_num))) {
        creq_set(err, 400, "logprobs out of range");
        return false;
    }
    bool want_lp = (api == API_CHAT && lp_on) ||
                   (api == API_TEXT && lp_num > 0);
    if (api == API_CHAT && want_lp &&
        (!request_number(req, "top_logprobs", 0, 0, 20, &lp_num) ||
         !whole_number(lp_num))) {
        creq_set(err, 400, "top_logprobs out of range");
        return false;
    }
    int lp_n = (int)lp_num;
    if (lp_n < 0) lp_n = 0;
    // `special_tokens` (a /v1/completions extension): render control tokens
    // as their spellings in `text` and in `logprobs.tokens`. The OpenAI shape
    // stays the default; a harness scoring the wire format opts in.
    bool special_tokens = false;
    if (!request_bool(req, "special_tokens", false, &special_tokens)) {
        creq_set(err, 400, "special_tokens must be a boolean");
        return false;
    }
    if (special_tokens && api != API_TEXT) {
        creq_set(err, 400, "special_tokens is a /v1/completions extension: "
                            "the chat, Responses and Messages surfaces render "
                            "the protocol into their own fields");
        return false;
    }
    if (lp_n > 20) lp_n = 20;
    q->want_lp = want_lp;
    q->lp_n = lp_n;
    q->special_tokens = special_tokens;
    return true;
}

static bool creq_choice(const creq_ctx *c, completion_req *q, creq_err *err) {
    jv *req = c->req;
    bool stream = q->stream;
    // JC-R1 constrained-choice posteriors (suite judgment-coprocessor plan):
    // buffered-only like logprobs, and only meaningful when a schema/JSON
    // constraint gives the sampler a legal set to choose from — both are
    // validated below once the request's constraint is known.
    bool cl_on = false;
    if (!request_bool(req, "choice_logprobs", false, &cl_on)) {
        creq_set(err, 400, "choice_logprobs must be a boolean");
        return false;
    }
    double cl_probe_d = 32;
    // the probe width serves confirm_below's decisions too (below)
    bool cl_probe_used = cl_on || !absent(jv_get(req, "confirm_below"));
    if (cl_probe_used && (!request_number(req, "choice_logprobs_probe", 32, 8, 64,
                                  &cl_probe_d) ||
                  !whole_number(cl_probe_d))) {
        creq_set(err, 400, "choice_logprobs_probe out of range (8..64)");
        return false;
    }
    if (cl_on && stream) {
        creq_set(err, 400, "choice_logprobs is buffered-only; "
                            "set stream to false");
        return false;
    }
    // R2.1.3: ask for a confirmation answer. A probability in (0, 1): the
    // turn needs confirmation when any constrained decision chose a token
    // whose posterior among the legal ones was below it. The posteriors are
    // choice_logprobs', so the same constraint is required; the answer is
    // runner_telemetry.decision on every surface, buffered.
    double confirm_below = -1;
    jv *cbv = jv_get(req, "confirm_below");
    if (cbv && cbv->type != J_NULL) {
        if (cbv->type != J_NUM || !(cbv->num > 0 && cbv->num < 1)) {
            creq_set_detail(err, 400, "confirm_below must be a probability "
                              "strictly between 0 and 1", "confirm_below",
                              "invalid_value");
            return false;
        }
        if (stream) {
            creq_set_detail(err, 400, "confirm_below is buffered-only: the "
                              "answer covers the whole turn; set stream to "
                              "false", "confirm_below", "invalid_value");
            return false;
        }
        confirm_below = cbv->num;
    }
    bool cl_render = cl_on;
    if (confirm_below > 0) cl_on = true;
    q->cl_on = cl_on;
    q->cl_render = cl_render;
    q->cl_probe_d = cl_probe_d;
    q->confirm_below = confirm_below;
    return true;
}

static bool creq_prompt_scoring(const creq_ctx *c, completion_req *q, creq_err *err) {
    jv *req = c->req;
    int api = c->api;
    bool stream = q->stream;
    // R4.8: echo (OpenAI legacy) and prompt_logprobs (vLLM's spelling) score
    // the prompt teacher-forced. Buffered-only: the prompt's entries are
    // known before the first generated token, but a stream has no field for
    // them in either wire shape.
    bool echo = false;
    if (api == API_TEXT && !request_bool(req, "echo", false, &echo)) {
        creq_set(err, 400, "echo must be a boolean");
        return false;
    }
    int plp = -1;   // -1 = prompt_logprobs absent or null
    if (api == API_TEXT && !absent(jv_get(req, "prompt_logprobs"))) {
        double v = 0;
        jv *pv = jv_get(req, "prompt_logprobs");
        if (pv->type != J_NUM ||
            !request_number(req, "prompt_logprobs", 0, 0, 20, &v) ||
            !whole_number(v)) {
            creq_set(err, 400, "prompt_logprobs must be a whole number "
                                "from 0 to 20");
            return false;
        }
        plp = (int)v;
    }
    // R10.4: a request may name the context its prompt builds on; checked
    // against the prompt's tokens once they exist, below
    const char *ctx_id = NULL;
    {
        jv *cv = jv_get(req, "context_id");
        if (!absent(cv)) {
            if (cv->type != J_STR || !prefix_context_name_ok(cv->str)) {
                creq_set_detail(err, 400, "context_id must be 1 to 64 "
                                  "characters of [A-Za-z0-9._:-]",
                                  "context_id", "invalid_value");
                return false;
            }
            ctx_id = cv->str;
        }
    }
    if ((echo || plp >= 0) && stream) {
        creq_set(err, 400, echo ? "echo is buffered-only; set stream to false"
                                 : "prompt_logprobs is buffered-only; set "
                                   "stream to false");
        return false;
    }
    q->echo = echo;
    q->plp = plp;
    q->ctx_id = ctx_id;
    return true;
}

static bool creq_stops(const creq_ctx *c, completion_req *q, creq_err *err) {
    slot_t *s = c->s;
    jv *req = c->req;
    const tool_envelope *env = c->env;
    // OpenAI "stop": a string or an array of up to 4 non-empty strings.
    // Pointers borrow from req, which outlives the whole request.
    const char *stops[4];
    int n_stops = 0;
    jv *stopv = jv_get(req, "stop");
    // "stop_sequences" is the Anthropic spelling of the same field. Resolved
    // here, as max_tokens already resolves its three names, so the stop filter
    // has one implementation regardless of which surface asked for it.
    if (absent(stopv)) stopv = jv_get(req, "stop_sequences");
    if (stopv && stopv->type != J_NULL) {
        bool bad = false;
        if (stopv->type == J_STR) {
            bad = stopv->str[0] == 0;
            if (!bad) stops[n_stops++] = stopv->str;
        } else if (stopv->type == J_ARR && stopv->n <= 4) {
            for (int i = 0; i < stopv->n && !bad; i++) {
                jv *it = stopv->items[i];
                if (!it || it->type != J_STR || it->str[0] == 0) bad = true;
                else stops[n_stops++] = it->str;
            }
        } else {
            bad = true;
        }
        if (bad) {
            creq_set(err, 400,
                       "stop must be a string or an array of up to 4 non-empty strings");
            return false;
        }
    }
    // A stop sequence is a rule about the model's visible text. Under the strict
    // tool envelope the document is protocol: stop strings would fire on framing
    // the client never sees and corrupt a turn the validator already consumed,
    // so the request is refused, not ignored (docs/api-surfaces.md).
    // Stop ids for this request. A stop string that spells a control token
    // exactly stops on the token (control tokens decode to no bytes, so the text
    // matcher never sees them); `stop_token_ids` (the vLLM spelling) names ids
    // directly, up to eight, each within the vocabulary.
    int req_stops[16];
    int n_req_stops = 0;
    for (int i = 0; i < n_stops; i++) {
        int id = tok_find(s->tok, stops[i]);
        if (id >= 0 && tok_is_control(s->tok, id) && n_req_stops < 8)
            req_stops[n_req_stops++] = id;
    }
    jv *sti = jv_get(req, "stop_token_ids");
    if (!absent(sti)) {
        bool bad = sti->type != J_ARR || sti->n > 8;
        for (int i = 0; !bad && i < sti->n; i++) {
            jv *it = sti->items[i];
            double v = it && it->type == J_NUM ? it->num : -1;
            // Range BEFORE integrality: the whole-number test used to be a
            // round trip through long long, and converting 1e300 to long
            // long is undefined behaviour (UBSan flagged it; arm64 saturates,
            // x86 yields LLONG_MIN). floor() compares without converting.
            if (v < 0 || v >= (double)s->tok->n_vocab || v != floor(v) ||
                n_req_stops >= 8)
                bad = true;
            else
                req_stops[n_req_stops++] = (int)v;
        }
        if (bad) {
            creq_set(err, 400, "stop_token_ids must be an array of up to 8 token ids "
                                "within the model's vocabulary");
            return false;
        }
    }
    if ((n_stops > 0 || n_req_stops > 0) && env) {
        creq_set(err, 400,
                   "stop and stop_token_ids are not supported with tool calling: "
                   "the sequences would be matched against the tool-call protocol "
                   "the model generates, not the text you receive");
        return false;
    }
    q->n_stops = n_stops;
    q->n_req_stops = n_req_stops;
    memcpy(q->stops, stops, sizeof q->stops);
    memcpy(q->req_stops, req_stops, sizeof q->req_stops);
    return true;
}

static bool hints_take_lookup(const slot_t *s) {
    return engine_lookup_default(&s->e, SV.draft_requested || SV.draft_off);
}

static bool creq_hints(const creq_ctx *c, completion_req *q, creq_err *err) {
    slot_t *s = c->s;
    engine *e = &c->s->e;
    jv *req = c->req;
    // draft_hints (R3.7.4): strings the caller expects to be echoed. Drafts
    // only: every proposed token is verified by the target, so a hint can
    // make a turn faster and cannot change it.
    // the hints are tokenized into the slot's scratch buffer here, where a
    // failure is answered in its place among the refusals; the engine is
    // pointed at them only once the request is accepted
    q->hints = false;
    q->hint_len = 0;
    jv *dh = jv_get(req, "draft_hints");
    if (!absent(dh)) {
        bool bad = dh->type != J_ARR || dh->n > 16;
        size_t bytes = 0;
        for (int i = 0; !bad && i < dh->n; i++) {
            jv *it = dh->items[i];
            if (!it || it->type != J_STR) bad = true;
            else bytes += strlen(it->str);
        }
        if (bad || bytes > 262144) {
            creq_set(err, 400, "draft_hints must be an array of up to 16 "
                                "strings, 256 KiB in total");
            return false;
        }
        if (!e->lookup_on && !hints_take_lookup(s)) {
            if (e->m && e->m->ink2)
                creq_set(err, 400, "draft_hints is not supported on inkling2_loop models");
            else
                creq_set(err, 400, "draft_hints needs the lookup draft: start the "
                                    "server with --draft-lookup (on CUDA with every "
                                    "layer on the device a request with hints takes "
                                    "it by default); hints are proposed through the "
                                    "lookup draft's verify walk");
            return false;
        }
        // No byte count bounds a token count (tokenizer.h): a vocabulary may
        // prefix a token to every text and spell a space as three. The buffer
        // was sized at one token per byte, so short hints used the room of
        // the ones after them, which were cut or tokenized to nothing, and a
        // separator was then written past the end (R6.68.51). Each hint is
        // encoded to its true length and the buffer grows to what it holds.
        int hn = 0;
        for (int i = 0; i < dh->n; i++) {
            int32_t *enc = NULL;
            int n = tok_encode_fit(s->tok, dh->items[i]->str, false, TOK_TEXT, 0, &enc);
            size_t need = (size_t)hn + (size_t)(n > 0 ? n : 0) + 1;
            if (n >= 0 && need > (size_t)s->hint_cap) {
                int32_t *nb = need <= INT_MAX / 2
                    ? realloc(s->hint_buf, sizeof(int32_t) * need * 2) : NULL;
                if (nb) { s->hint_buf = nb; s->hint_cap = (int)(need * 2); }
                else n = -1;
            }
            if (n < 0) {
                free(enc);
                creq_set(err, 500, "out of memory tokenizing draft_hints");
                return false;
            }
            if (n) memcpy(s->hint_buf + hn, enc, sizeof(int32_t) * (size_t)n);
            free(enc);
            hn += n;
            s->hint_buf[hn++] = -1;
        }
        q->hints = true;
        q->hint_len = hn;
    }
    return true;
}

// response_format: an object of a known type, and json_mode, read once.
static bool creq_response_format(const creq_ctx *c, completion_req *q, creq_err *err) {
    jv *req = c->req;
    jv *rf = jv_get(req, "response_format");
    if (rf && rf->type != J_NULL) {   // null reads as absent, as everywhere else
        // An unrecognised or malformed response_format used to fall through to
        // unconstrained decoding while still answering 200, so a caller asking
        // for guaranteed structure silently got none.
        if (rf->type != J_OBJ) {
            creq_set(err, 400, "response_format must be an object");
            return false;
        }
        const char *rft = jv_str(jv_get(rf, "type"), "");
        if (strcmp(rft, "json_object") != 0 && strcmp(rft, "json_schema") != 0 &&
            strcmp(rft, "text") != 0) {
            creq_set(err, 400,
                       "response_format.type must be text, json_object or json_schema");
            return false;
        }
        if (strcmp(rft, "json_schema") == 0) {
            jv *js = jv_get(rf, "json_schema");
            if (!js || js->type != J_OBJ) {
                creq_set(err, 400,
                           "response_format.json_schema must be an object");
                return false;
            }
            jv *inner = jv_get(js, "schema");
            if (inner && inner->type != J_OBJ) {
                creq_set(err, 400,
                           "response_format.json_schema.schema must be an object");
                return false;
            }
        }
    }
    q->json_mode = request_json_mode(req);
    if (c->env && c->env->conditional && (q->json_mode || request_schema(req))) {
        creq_set(err, 400, "conditional_tool_calls requires a free-text answer branch");
        return false;
    }
    return true;
}

// The constraint the sampler runs under: the tool envelope's grammar for the
// family's protocol, or the request's own schema.
static bool creq_schema(const creq_ctx *c, completion_req *q, creq_err *err) {
    slot_t *s = c->s;
    jv *req = c->req;
    const tool_envelope *env = c->env;
    bool chat = c->chat;
    int think_mode = c->think_mode;
    bool reasoning_open = c->reasoning_open;
    // Constrained decoding. The tool envelope wins when present: it already
    // contains the caller's response_format schema as its `final` branch, so
    // compiling that separately would drop the tool branches.
    snode *schema = NULL;
    // A parse-only envelope constrains nothing: the family's native protocol
    // is parsed on the way out, and the caller's response_format applies as
    // it would without tools (the XML grammar has no branch to carry it).
    bool constrain = env && !env->parse_only;
    jv *sch = constrain ? NULL : request_schema(req);
    if (constrain) {
        char serr[320] = "envelope did not parse";
        schema = tool_schema_compile(env, request_schema(req),
                                     think_mode != THINK_OFF, reasoning_open,
                                     serr, sizeof serr);
        if (!schema) {
            char msg[384];
            // a reference the envelope could not inline is the real reason
            snprintf(msg, sizeof(msg), "unsupported tool schema: %s",
                     env->ref_err ? env->ref_err : serr);
            creq_set(err, 400, msg);
            return false;
        }
    } else if (sch) {
        char serr[320];   // a pattern's refusal names its construct (R2.18)
        schema = chat && is_muse(s->tmpl)
                   ? schema_compile_muse_user_payload(sch, serr, sizeof(serr))
                   : schema_compile(sch, serr, sizeof(serr));
        if (!schema) {
            char msg[384];
            snprintf(msg, sizeof(msg), "unsupported json schema: %s", serr);
            creq_set(err, 400, msg);
            return false;
        }
    }
    q->constrain = constrain;
    q->sch = sch;
    // Compiled per request and freed with it (completion_cleanup): no compiled
    // schema is shared between requests, slots or threads. That is what lets
    // a pattern automaton's DFA cache (R2.18, src/jsre.h) fill without a lock
    // on this request's slot thread. A schema cache added later would have to
    // give each request its own pool; the pool refuses a fill from a second
    // thread, in release builds too, so such a change cannot pass silently.
    q->schema = schema;
    return true;
}

// Reads and checks every field of a request and answers the first one it
// refuses. The groups run in the order the refusals have always come in
// (CREQ_GROUPS), each one validating its fields, writing what it accepted
// into q and, on a refusal, filling err; completion_read sends err the way
// each check used to send for itself (creq_send), so the bytes on the wire
// are unchanged. Nothing on the slot or its engine changes here (the draft
// hints use the slot's scratch buffer); false when the request was refused.
typedef bool (*creq_group)(const creq_ctx *, completion_req *, creq_err *);
static const creq_group CREQ_GROUPS[] = {
    creq_shape,
    creq_deadline,
    creq_sampling,
    creq_max_tokens,
    creq_reasoning_budget,
    creq_reasoning_sampling,
    creq_loop_guard,
    creq_ignore_eos,
    creq_budget_message,
    creq_stream,
    creq_logprobs,
    creq_choice,
    creq_prompt_scoring,
    creq_stops,
    creq_hints,
    creq_response_format,
    creq_schema,
};

static bool completion_read(slot_t *s, sock_t fd, int api, jv *req,
                            const tool_envelope *env, bool chat,
                            const render_state *rs, completion_req *q) {
    // the turn's start as rendered: the grammars open where the prompt left
    // the model and read the mode it was rendered under (a raw prompt keeps
    // the request's own enable_thinking)
    creq_ctx c = { .s = s, .req = req, .api = api, .env = env, .chat = chat,
                   .reasoning_open = rs && rs->reasoning_open,
                   .think_mode = rs ? rs->think_mode : req_thinking_mode(req) };
    creq_err err = { 0 };
    for (size_t i = 0; i < sizeof CREQ_GROUPS / sizeof *CREQ_GROUPS; i++)
        if (!CREQ_GROUPS[i](&c, q, &err)) {
            if (err.status) creq_send(fd, &err);
            return false;
        }
    if (chat && s->tmpl == TMPL_INKLING2 && !q->constrain && !q->schema && !q->json_mode) {
        int hdr_stops[4];
        int nh = template_inkling_turn_header_stops(s->tok, hdr_stops, 4);
        for (int i = 0; i < nh && q->n_req_stops < 16; i++) {
            bool dup = false;
            for (int j = 0; j < q->n_req_stops; j++)
                if (q->req_stops[j] == hdr_stops[i]) { dup = true; break; }
            if (!dup) q->req_stops[q->n_req_stops++] = hdr_stops[i];
        }
    }
    return true;
}

// Installs an accepted request's settings on the slot, in the order they
// were always installed: the sampler, the reasoning budget, the reasoning
// channel's sampling and the loop guard (which reasoning-turn priming
// reads), the budget sentence, the stops, the draft hints, JSON mode, the
// watermark hook and the constraint.
static void completion_apply(slot_t *s, const completion_req *q, const char *prompt,
                             bool chat, const tool_envelope *env) {
    model_t *m = s->m;
    engine *e = &s->e;
    // Every request starts from the slot's base (the server's defaults and
    // the engine's stop-token exemptions, slot_engine_init); only the rng
    // STATE carries across, so sampling sequences stay diverse.
    uint64_t rng_state = s->smp.rng;
    s->smp = s->smp_base;
    s->smp.rng = rng_state;
    s->smp.temp = (float)q->temp;
    s->smp.top_p = (float)q->top_p;
    s->smp.min_p = (float)q->min_p;
    s->smp.top_k = (int)q->top_k;
    s->smp.repeat_penalty = (float)q->repeat_penalty;
    // An explicit seed is not installed here but where generation begins
    // (run_completion): the RNG is the one sampler field that outlives a
    // request, and a refusal while the prompt is prepared would otherwise
    // leave the slot reseeded by a request that generated nothing.
    e->think_budget = q->think_budget;
    e->think_smp = q->think_smp;
    if (q->think_smp) {
        e->think_temp = q->think_temp;
        e->think_top_p = q->think_top_p;
        e->think_min_p = q->think_min_p;
        e->think_top_k = q->think_top_k;
    }
    e->ignore_eos = q->ignore_eos;
    e->loop_guard = q->loop_guard;
    if (q->loop_guard) {
        e->loop_all = q->loop_all;
        e->loop_span = q->loop_span;
        e->loop_repeats = q->loop_repeats;
        e->loop_window = q->loop_window;
        e->loop_max_closes = q->loop_max_closes;
    }
    // A prompt can already be inside the reasoning turn (a raw completion
    // resuming ` to=self`); the budget then counts from the first token. The
    // reset matters: think_on survives engine_gen_begin on purpose, so a turn
    // that ran out mid-reasoning would cap the NEXT request from its first token.
    e->think_on = false;
    engine_think_prime(e, prompt);
    e->think_msg_n = q->think_msg_n;
    if (q->think_msg_n)
        memcpy(e->think_msg, q->think_msg, sizeof(int32_t) * (size_t)q->think_msg_n);
    engine_set_request_stops(e, q->req_stops, q->n_req_stops);
    e->hint = q->hints ? s->hint_buf : NULL;
    e->hint_len = q->hints ? q->hint_len : 0;
    // R3.39.4: with no source named, the lookup is this request's alone: on
    // for a request with hints where the measured row holds, off for the next
    // request without them (a request without the signal decodes plain)
    if (!SV.draft_requested && !SV.draft_off) {
        bool on = q->hints && hints_take_lookup(s);
        e->lookup_on = on;
        e->draft_default = on;
    }
    engine_note_draft_route(e);
    e->json_mode = q->json_mode;
    // R1.8.1: every sampled turn is marked when the server has a key; the
    // hook reads the context from this slot's history at each pick
    if (SV.wm_on) {
        s->wm.key = &SV.wm_key;
        s->wm.marked = s->wm.repeats = 0;
        e->wm_prepare = wm_prepare;
        e->wm_ud = &s->wm;
    } else {
        e->wm_prepare = NULL;
        e->wm_ud = NULL;
    }
    e->schema = q->schema;
    // Preserve decoded-empty markers for the active chat parsers.
    e->n_spell = 0;
    if (chat && !e->schema && !e->json_mode) {
        if (s->tmpl == TMPL_INKLING2)
            e->n_spell = template_inkling_spell_ids(
                e->tok, e->spell_ids,
                (int)(sizeof e->spell_ids / sizeof *e->spell_ids), env != NULL);
        else if (s->tmpl == TMPL_MUSE15 && !env) {
            // the plain turn's demultiplexer reads its message framing (ts_m15_plain)
            engine_spell_control(e, "<|message|>");
            engine_spell_control(e, "<|eom|>");
            engine_spell_control(e, "<|start|>");
            engine_spell_control(e, "<|eot|>");
        }
        else if (env && proto_lfm2(env->proto)) {
            engine_spell_control(e, "<|tool_call_start|>");
            engine_spell_control(e, "<|tool_call_end|>");
        } else if (env && (env->proto == TP_QWEN_XML || env->proto == TP_QWEN)) {
            engine_spell_control(e, "<tool_call>");
            engine_spell_control(e, "</tool_call>");
        }
        engine_spell_control(e, m->think_open);
        engine_spell_control(e, m->think_close);
    }
    e->constraint_includes_prelude = q->constrain && env &&
                                     (env->proto == TP_HARMONY ||
                                      env->proto == TP_INKLING2);
    // chat responses split a thinking prelude into the reasoning channel;
    // constrained generation forwards it only when asked (raw completions
    // keep the payload-only contract)
    e->emit_think_prelude = chat && m->think_open != NULL &&
                            !(env && (env->proto == TP_HARMONY ||
                                      env->proto == TP_INKLING2));
    // a chat turn's reasoning split reads bytes: think tags that are control
    // tokens are spelled for it (R2.15), and the split is armed with them,
    // by one rule; never under a constraint, and the constraint layer does
    // not know this pair
    e->spell_think = think_split_is_control(m->think_open, m->split_open, chat,
                                            e->schema || e->json_mode);
}

// What preparing an accepted request came to: the prompt's tokens (owned
// here, freed by run_completion once the prompt is fed), the tokenizing time,
// how many leading tokens a named context covers, and the diagnostics the
// response reports.
typedef struct {
    int32_t *toks;
    int n_prompt;
    double tokenize_s;
    int ctx_tokens;
    // The first token of the generation prompt, where a recurrent slot marks
    // its fold (R10.27); -1 when the request has no such boundary.
    int anchor;
    // R3.62: the preamble's token count (the leading system messages with
    // their tools), 0 when the request has none worth a snapshot; the
    // snapshot's name; and whether this request forked from it.
    int preamble;
    int pfx_preamble;
    char pre_name[KVSNAP_AUTO_NAME];
    bool pre_loaded;
    bool omit_reasoning;
    struct runner_mm_turn *mm_turn;
    req_diag diag;
} completion_prep;

// The work an accepted request needs before its prompt is fed, each step a
// possible refusal: tokenizing the prompt (or taking caller ids as sent),
// the named-context check, the token budget the context leaves, the
// choice-logprob and logprob buffers, the diagnostics and a scripted
// reply. A refusal frees what the request installed (completion_cleanup)
// and answers; false then.
// R3.66's first slice: an opt-in count of exact repeats (RUNNER_REPEAT_COUNT=1),
// the evidence an answer cache would need first. Per request one 64-bit
// fingerprint, the head of a SHA-256 over the model's key, its adapter, the
// rendered prompt's token ids, the sampling settings, the seed and the token
// cap: one way, and no content is kept. A set of at most RPT_SLOTS
// fingerprints answers "seen before"; past that a request is hashed but not
// tracked. /metrics reports the counts (completion_repeat_stats).
enum { RPT_SLOTS = 1 << 16 };
static struct {
    pthread_mutex_t mu;
    int state;                   // -1 unread, 0 off, 1 on
    uint64_t *set;               // open addressing; 0 is empty
    int used;
    unsigned long long hashed, repeats, cacheable;
} RPT = { .mu = PTHREAD_MUTEX_INITIALIZER, .state = -1 };

bool completion_repeat_stats(unsigned long long *hashed, unsigned long long *repeats,
                             unsigned long long *cacheable) {
    pthread_mutex_lock(&RPT.mu);
    bool on = RPT.state == 1;
    *hashed = RPT.hashed; *repeats = RPT.repeats; *cacheable = RPT.cacheable;
    pthread_mutex_unlock(&RPT.mu);
    return on;
}

static bool repeat_count_on(void) {
    pthread_mutex_lock(&RPT.mu);
    if (RPT.state < 0) {
        const char *e = getenv("RUNNER_REPEAT_COUNT");
        RPT.state = e && *e && strcmp(e, "0") ? 1 : 0;
        if (RPT.state && !(RPT.set = calloc(RPT_SLOTS, sizeof(uint64_t)))) RPT.state = 0;
    }
    bool on = RPT.state == 1;
    pthread_mutex_unlock(&RPT.mu);
    return on;
}

// `shape_json` is what the receipt records as having shaped the turn beyond
// the sampler (turn_shape_of: the schema or tools by digest, stop strings
// and ids, the reasoning budget, the loop guard, ignore_eos, special_tokens,
// a scripted reply by digest), so the
// fingerprint and the receipt cannot drift. Cacheable is turn_generate's own
// test for a request that does not sample: neither its temperature nor its
// reasoning temperature is above 0, or it carries a seed.
static void repeat_count_note(const slot_t *s, const engine *e, const completion_req *q,
                              const int32_t *toks, int n_prompt,
                              const char *shape_json, size_t shape_n) {
    struct {
        uint64_t model_key, seed;
        float temp, top_p, min_p, repeat_penalty;
        float think_temp, think_top_p, think_min_p;
        int32_t top_k, think_top_k, think_smp, seed_given, max_tokens, n_prompt;
    } head;
    memset(&head, 0, sizeof head);
    head.model_key = e->model_key;
    head.temp = s->smp.temp; head.top_p = s->smp.top_p; head.min_p = s->smp.min_p;
    head.repeat_penalty = s->smp.repeat_penalty; head.top_k = s->smp.top_k;
    if (e->think_smp) {
        head.think_smp = 1;
        head.think_temp = e->think_temp; head.think_top_p = e->think_top_p;
        head.think_min_p = e->think_min_p; head.think_top_k = e->think_top_k;
    }
    head.seed_given = q->seed_given; head.seed = q->seed_given ? q->seed : 0;
    head.max_tokens = q->max_tokens; head.n_prompt = n_prompt;
    const char *ad = s->adapter >= 0 ? SV.adapters[s->adapter].sha256 : "";
    size_t na = strlen(ad), nt = (size_t)n_prompt * sizeof(int32_t);
    size_t nb = sizeof head + na + nt + shape_n;
    uint8_t *buf = malloc(nb), dg[32];
    if (!buf) return;
    memcpy(buf, &head, sizeof head);
    memcpy(buf + sizeof head, ad, na);
    if (nt) memcpy(buf + sizeof head + na, toks, nt);
    if (shape_n) memcpy(buf + sizeof head + na + nt, shape_json, shape_n);
    envelope_data_sha256_raw(buf, nb, dg);
    free(buf);
    uint64_t fp;
    memcpy(&fp, dg, sizeof fp);
    if (!fp) fp = 1;   // 0 marks an empty slot
    bool samples = s->smp.temp > 0.0f || (e->think_smp && e->think_temp > 0.0f);
    bool cacheable = !samples || q->seed_given;
    pthread_mutex_lock(&RPT.mu);
    RPT.hashed++;
    for (uint32_t i = (uint32_t)fp & (RPT_SLOTS - 1), k = 0; k < RPT_SLOTS; k++, i = (i + 1) & (RPT_SLOTS - 1)) {
        if (RPT.set[i] == fp) {
            RPT.repeats++;
            if (cacheable) RPT.cacheable++;
            break;
        }
        if (!RPT.set[i]) {
            if (RPT.used < RPT_SLOTS - 1) { RPT.set[i] = fp; RPT.used++; }
            break;
        }
    }
    pthread_mutex_unlock(&RPT.mu);
}

static bool completion_prepare(slot_t *s, sock_t fd, const char *prompt, int api,
                               jv *req, const tool_envelope *env, bool chat,
                               size_t gen_at, size_t pre_at, bool pre_sys,
                               completion_req *q, completion_prep *p) {
    model_t *m = s->m;
    engine *e = &s->e;
    int ctx_tokens = 0;
    runner_mm_turn *mm_turn = NULL;
    p->mm_turn = NULL;
    // -1 is an allocation failure (a dropped segment, or no buffer): a 500,
    // never a prompt silently short by the missing piece. The buffer is
    // sized to the text, not guessed from its byte count (tok_encode_fit).
    // A chat prompt is a render: the tokenizer recognizes control tokens
    // only in the template's own bytes, never in message content; a raw
    // completion prompt is the caller's to compose, specials and all.
    int32_t *toks = NULL;
    double tokenize_t0 = now_s();
    // `prompt` sent as token ids (server.c validated them): used exactly as
    // sent, so the receipt records the caller's ids and --verify replays them
    const jv *pid = api == API_TEXT ? jv_get(req, "prompt") : NULL;
    int n_prompt;
    if (pid && pid->type == J_ARR) {
        toks = malloc(sizeof(*toks) * (size_t)(pid->n ? pid->n : 1));
        n_prompt = toks ? pid->n : -1;
        for (int i = 0; toks && i < pid->n; i++)
            toks[i] = (int32_t)pid->items[i]->num;
    } else {
        n_prompt = tok_encode_fit(s->tok, prompt, true,
                                  chat ? TOK_PROMPT : TOK_RAW, 0, &toks);
    }
    // R10.27: the message boundary in tokens. The prompt's first gen_at bytes
    // are the messages without the generation prompt (server.c); they are a
    // boundary for the fold only if their tokens are the prompt's first
    // tokens, which a merge across the seam would break. So they are
    // tokenized and compared, not assumed: no anchor where they differ.
    // Only a slot that will mark pays the second pass.
    int anchor = -1;
    if (chat && gen_at && n_prompt > 1 && q->cache_prompt && model_has_recurrent(m)) {
        char *head = malloc(gen_at + 1);
        int32_t *ht = NULL;
        if (head) {
            memcpy(head, prompt, gen_at);
            head[gen_at] = 0;
            int hn = tok_encode_fit(s->tok, head, true, TOK_PROMPT, 0, &ht);
            if (hn > 0 && hn < n_prompt && toks &&
                !memcmp(ht, toks, sizeof(*toks) * (size_t)hn))
                anchor = hn;
        }
        free(ht);
        free(head);
    }
    // R3.62: the preamble in tokens, by the same rule: its bytes' tokens must
    // be the prompt's first tokens. Attention-only models: a recurrent fold
    // belongs to one position and cannot be cut out of a longer sequence.
    int preamble = 0;
    int pfx_preamble = 0;
    // R6.81: a request that opens with a system message, under the option,
    // and can get no snapshot says why, once: the option's line at start
    // promised one.
    if (chat && pre_sys && q->cache_prompt && q->share_prefix && kvsnap_auto_on()) {
        if (model_has_recurrent(m)) kvsnap_auto_declined(KVSNAP_NO_RECURRENT, NULL);
        else if (!pre_at) kvsnap_auto_declined(KVSNAP_NO_BOUNDARY, template_name(s->tmpl));
    }
    if (chat && pre_sys && pre_at && n_prompt > 1 && q->cache_prompt && q->share_prefix &&
        kvsnap_auto_on() && !model_has_recurrent(m)) {
        char *head = malloc(pre_at + 1);
        int32_t *ht = NULL;
        if (head) {
            memcpy(head, prompt, pre_at);
            head[pre_at] = 0;
            int hn = tok_encode_fit(s->tok, head, true, TOK_PROMPT, 0, &ht);
            if (hn >= kvsnap_auto_min() && hn < n_prompt && toks && ht) {
                if (!memcmp(ht, toks, sizeof(*toks) * (size_t)hn)) preamble = hn;
                // long enough and a boundary in bytes, but not in tokens:
                // rightly not kept, and said (R6.81)
                else kvsnap_auto_declined(KVSNAP_NO_TOKEN_BOUNDARY, template_name(s->tmpl));
            }
        }
        free(ht);
        free(head);
    }
    if (chat && pre_at && n_prompt > 1 && q->cache_prompt && q->share_prefix &&
        (model_has_recurrent(m) || model_qsa_state_live(m)) && engine_pfx_tier_serves(m)) {
        char *head = malloc(pre_at + 1);
        int32_t *ht = NULL;
        if (head) {
            memcpy(head, prompt, pre_at);
            head[pre_at] = 0;
            int hn = tok_encode_fit(s->tok, head, true, TOK_PROMPT, 0, &ht);
            if (hn >= 16 && hn < n_prompt - 1 && toks && ht &&
                !memcmp(ht, toks, sizeof(*toks) * (size_t)hn))
                pfx_preamble = hn;
        }
        free(ht);
        free(head);
    }
    double tokenize_s = now_s() - tokenize_t0;
    if (n_prompt < 0) {
        free(toks);
        completion_cleanup(e, q->schema, NULL);
        send_error(fd, 500, "out of memory tokenizing prompt");
        return false;
    }
    if (m->vision && (api == API_CHAT || api == API_RESPONSES || api == API_MESSAGES)) {
        const jv *marr = (api == API_RESPONSES) ? jv_get(req, "input") : jv_get(req, "messages");
        runner_vision_embed *mm_embs = NULL;
        int n_mm = 0;
        char mm_err[256] = "";
        if (!runner_vision_extract_json_images_cached(m->vision, marr, "http", q->cache_prompt,
                                                      &mm_embs, &n_mm, mm_err, sizeof mm_err)) {
            free(toks);
            completion_cleanup(e, q->schema, NULL);
            send_error(fd, 400, mm_err[0] ? mm_err : "invalid image content part");
            return false;
        }
        if (n_mm > 0) {
            int32_t *exp_toks = NULL;
            int exp_n = 0;
            runner_mm_turn *mm_t = NULL;
            bool eok = runner_vision_expand_tokens(m->vision, s->tok, toks, n_prompt,
                                                   mm_embs, n_mm, &exp_toks, &exp_n, &mm_t,
                                                   mm_err, sizeof mm_err);
            for (int k = 0; k < n_mm; k++) runner_vision_embed_free(&mm_embs[k]);
            free(mm_embs);
            free(toks);
            if (!eok) {
                completion_cleanup(e, q->schema, NULL);
                send_error(fd, 400, mm_err[0] ? mm_err : "failed to expand vision tokens");
                return false;
            }
            toks = exp_toks;
            n_prompt = exp_n;
            mm_turn = mm_t;
            anchor = -1;
            preamble = 0;
            pfx_preamble = 0;
        }
    }
    if (n_prompt == 0 || n_prompt >= m->n_ctx) {
        runner_mm_turn_free(mm_turn);
        free(toks);
        completion_cleanup(e, q->schema, NULL);
        if (n_prompt == 0) send_error(fd, 400, "empty prompt");
        else {
            char msg[128];
            snprintf(msg, sizeof msg,
                     "prompt does not fit the context window with room to generate (%d tokens; the context holds %d)",
                     n_prompt, m->n_ctx);
            send_error_detail(fd, 400, msg,
                              api == API_TEXT ? "prompt" :
                              api == API_RESPONSES ? "input" : "messages",
                              "context_length_exceeded");
        }
        return false;
    }
    if (q->ctx_id) {
        // The context is only worth naming if it is what this prompt starts
        // with; a caller whose system prompt changed must hear it, not be
        // served cold under a name that promised a warm prefix.
        const char *why = mm_turn != NULL
                ? "context_id cannot be combined with multimodal image inputs"
            : !q->cache_prompt || !q->share_prefix
                ? "context_id needs the prefix cache (cache_prompt and "
                  "prefix_cache must not be false)"
            : q->echo || q->plp >= 0
                ? "context_id cannot be combined with echo or prompt_logprobs, "
                  "which score the whole prompt from position 0"
            : NULL;
        if (why) {
            runner_mm_turn_free(mm_turn);
            free(toks);
            completion_cleanup(e, q->schema, NULL);
            send_error_detail(fd, 400, why, "context_id", "invalid_value");
            return false;
        }
        int at = -1;
        int cn = prefix_context_check(e, q->ctx_id, toks, n_prompt, &at);
        if (cn < 0) {
            runner_mm_turn_free(mm_turn);
            free(toks);
            completion_cleanup(e, q->schema, NULL);
            char msg[256];
            if (cn == PFX_CTX_UNKNOWN)
                snprintf(msg, sizeof msg, "no context \"%s\" is pinned for "
                         "this model (POST /v1/runner/contexts)", q->ctx_id);
            else
                snprintf(msg, sizeof msg, "the prompt does not start with "
                         "context \"%s\": it differs at token %d", q->ctx_id, at);
            send_error_detail(fd, cn == PFX_CTX_UNKNOWN ? 404 : 409, msg,
                              "context_id", cn == PFX_CTX_UNKNOWN
                              ? "context_not_found" : "context_mismatch");
            return false;
        }
        ctx_tokens = cn;
    }
    int remaining_ctx = m->n_ctx - n_prompt;
    if (q->max_tokens < 0 || q->max_tokens > remaining_ctx) q->max_tokens = remaining_ctx;

    if (q->cl_on) {
        if (!q->schema && !e->json_mode) {
            runner_mm_turn_free(mm_turn);
            free(toks);
            completion_cleanup(e, q->schema, NULL);
            send_error(fd, 400, q->confirm_below > 0
                       ? "confirm_below needs a constrained turn: a json_schema "
                         "response_format, tools under a grammar, or JSON mode "
                         "(a native protocol's auto turn is parsed, not "
                         "constrained, and has no decision to report)"
                       : "choice_logprobs requires a json_schema "
                         "response_format, tool schema, or JSON mode");
            return false;
        }
        if (e->dm) {
            runner_mm_turn_free(mm_turn);
            free(toks);
            completion_cleanup(e, q->schema, NULL);
            send_error(fd, 400, "choice_logprobs is not supported with "
                                "speculative decoding");
            return false;
        }
        if (q->max_tokens > 0) {
            e->cl_recs  = malloc(sizeof(cl_rec) * (size_t)q->max_tokens);
            if (!e->cl_recs) {
                runner_mm_turn_free(mm_turn);
                free(toks);
                completion_cleanup(e, q->schema, NULL);
                send_error(fd, 500,
                           "out of memory allocating choice_logprobs buffer");
                return false;
            }
            e->cl_cap   = q->max_tokens;
            e->cl_count = 0;
            e->cl_nonfinite = false;
            e->cl_probe = (int)q->cl_probe_d;
        }
    }
    if (q->special_tokens && (q->schema || e->json_mode)) {
        runner_mm_turn_free(mm_turn);
        free(toks);
        completion_cleanup(e, q->schema, NULL);
        send_error(fd, 400, "special_tokens cannot be combined with "
                            "response_format: a constrained payload is "
                            "validated on decoded bytes");
        return false;
    }
    e->render_special = q->special_tokens;
    if (q->want_lp && q->max_tokens > 0) {
        e->lp_cap    = q->max_tokens;
        e->lp_n      = q->lp_n;
        e->lp_chosen = malloc(sizeof(float) * q->max_tokens);
        e->lp_ids    = malloc(sizeof(int32_t) * q->max_tokens);
        e->lp_top    = q->lp_n ? malloc(sizeof(lp_alt) * (size_t)q->max_tokens * q->lp_n) : NULL;
        // These scale with max_tokens * top_logprobs (tens of MB): a NULL here
        // would be dereferenced while collecting logprobs. Fail the request
        // cleanly instead. completion_cleanup frees whatever did allocate.
        if (!e->lp_chosen || !e->lp_ids || (q->lp_n && !e->lp_top)) {
            runner_mm_turn_free(mm_turn);
            free(toks);
            completion_cleanup(e, q->schema, NULL);
            send_error(fd, 500, "out of memory allocating logprobs buffers");
            return false;
        }
    }

    bool omit_reasoning = false;
    if (api == API_MESSAGES) {
        jv *thinking = jv_get(req, "thinking");
        jv *display = thinking && thinking->type == J_OBJ
                    ? jv_get(thinking, "display") : NULL;
        omit_reasoning = display && display->type == J_STR &&
                         !strcmp(display->str, "omitted");
    }
    // The request's effective sampling, with each field's source, and the
    // tool contract it was served under (req_diag). Read back by clients
    // from runner_telemetry; the values are what the sampler holds now.
    bool native_tp = false;
    sampler_file sfile;
    model_sampling_file(&s->m->gf, &sfile);
    req_diag diag = {
        .preset = SV.preset_name,
        .temp = s->smp.temp, .top_p = s->smp.top_p, .min_p = s->smp.min_p,
        .repeat_penalty = s->smp.repeat_penalty, .top_k = s->smp.top_k,
        .src_temp = !absent(jv_get(req, "temperature")) ? "request"
                  : SV.ov.has_temp ? "cli" : sfile.has_temp ? "file" : "preset",
        .src_top_p = !absent(jv_get(req, "top_p")) ? "request"
                   : SV.ov.has_top_p ? "cli" : sfile.has_top_p ? "file" : "preset",
        .src_min_p = !absent(jv_get(req, "min_p")) ? "request"
                   : SV.ov.has_min_p ? "cli" : sfile.has_min_p ? "file" : "preset",
        .src_top_k = !absent(jv_get(req, "top_k")) ? "request"
                   : SV.ov.has_top_k ? "cli" : sfile.has_top_k ? "file" : "preset",
        .src_repeat = !absent(jv_get(req, "repeat_penalty")) ? "request"
                    : SV.ov.has_repeat_penalty ? "cli" : "preset",
        .seed = q->seed_given ? q->seed : 0,
        .template_name = template_name(s->tmpl),
        // with tools declared, the protocol this request actually runs
        // under (a fallback to the generic envelope is reported as such);
        // without, the family's native one
        .tool_protocol = !chat ? NULL
                       : env ? tool_envelope_protocol_name(env)
                       : tool_protocol_name(s->tmpl, &native_tp),
        .tools = env != NULL,
        .constrained = env != NULL && q->schema != NULL,
        .parse_only = env != NULL && env->parse_only,
        .context_id = q->ctx_id, .context_tokens = ctx_tokens,
        .adapter_name = s->adapter >= 0 ? SV.adapters[s->adapter].name : NULL,
        .adapter_sha256 = s->adapter >= 0 ? SV.adapters[s->adapter].sha256 : NULL,
    };
    if (q->script_text) {
        int32_t *ids = NULL;
        int n = scripted_reply_tokens(s->tok, q->script_text, &ids);
        if (n < 0) {
            runner_mm_turn_free(mm_turn);
            free(toks);
            completion_cleanup(e, q->schema, NULL);
            if (n == -2)
                send_error(fd, 400, "runner_test_reply cannot be spelled in "
                                    "this model's vocabulary");
            else
                send_error(fd, 500, "out of memory tokenizing runner_test_reply");
            return false;
        }
        s->smp.script = ids;
        s->smp.script_n = n;
        s->smp.script_at = 0;
        s->smp.script_fault = q->script_fault;
    }
    p->toks = toks;
    p->n_prompt = n_prompt;
    p->tokenize_s = tokenize_s;
    p->ctx_tokens = ctx_tokens;
    p->anchor = anchor;
    p->preamble = preamble;
    p->pfx_preamble = pfx_preamble;
    p->pre_name[0] = 0;
    p->pre_loaded = false;
    if (preamble) kvsnap_auto_name(e, toks, preamble, p->pre_name);
    p->omit_reasoning = omit_reasoning;
    p->mm_turn = mm_turn;
    p->diag = diag;
    return true;
}

// A stream's opening events, before any token exists (Step 10): the chat
// role delta, the Responses object created and in progress, the Messages
// shell. The driver has sent the headers.
static void respond_stream_open(gen_ctx *g, int api, const slot_t *s, jv *req,
                                const completion_prep *prep) {
    // OpenAI opens a chat stream with a role-only delta. Emitting it up
    // front rather than folding the role into whatever the first text
    // delta happens to be keeps the contract independent of what the
    // model generates — including generating nothing at all.
    if (api == API_CHAT) {
        sbuf c = {0};
        chunk_open(g, &c);
        sb_lit(&c, "\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}");
        g->role_sent = true;
        chunk_send(g, &c);
    } else if (api == API_RESPONSES) {
        // A Responses stream opens with the response object twice: created,
        // then in_progress. Both carry an empty output — the items are
        // announced as they start — so they are emitted before any token
        // exists, which is exactly what makes a client able to render the
        // turn's identity immediately.
        resp_doc d = { .par_default = tool_parallel_default(s->tmpl, jv_get(req, "tool_choice")), .status = "in_progress", .req = req };
        for (int i = 0; i < 2 && !g->dead; i++) {
            sbuf f = {0};
            sb_lit(&f, ",\"response\":");
            responses_body(&f, g, &d);
            resp_send(g, i == 0 ? "response.created"
                                : "response.in_progress", &f);
        }
    } else if (api == API_MESSAGES) {
        // An Anthropic stream opens with the whole Message object minus
        // its content: the id, model and input token count are known
        // before a token exists, and a client renders the turn's identity
        // from them immediately. stop_reason is null until message_delta.
        resp_doc d = { .par_default = tool_parallel_default(s->tmpl, jv_get(req, "tool_choice")), .n_prompt = prep->n_prompt, .req = req };
        sbuf f = {0};
        sb_lit(&f, ",\"message\":");
        anth_body(&f, g, &d);
        anth_send(g, "message_start", &f);
    }
}

// What a finished generation hands the surface that frames it (Step 10): the
// request and the slot it ran on, and the outcome every surface reports. The
// generation driver in run_completion() fills it once; the framers below
// only render it.
typedef struct {
    slot_t *s;
    engine *e;
    sock_t fd;
    int api;
    bool chat;                     // chat-shaped surface (thinking channels, tools)
    jv *req;
    const char *prompt;            // as fed (the completions echo)
    const completion_req *q;       // what the request asked for
    completion_prep *prep;         // what preparing it found (diagnostics)
    gen_ctx *g;                    // the generation's state and output
    turn_shape *shape;             // the receipt's account of the turn
    const char *finish;            // why generation stopped
    const char *cut_detail;        // what cut a turn short, when something did
    int n_gen, keep;               // tokens generated; prompt tokens reused
    double gtime;                  // generation seconds
    bool spec_used;                // speculative decoding ran
    uint64_t faults_at_start;      // page faults before the turn (telemetry)
    prefix_reuse reuse;            // how the prompt's prefix was reused
    // The rest is what run_completion's phases hand each other (R6.68.32):
    const tool_envelope *env;      // the request's tool envelope, if any
    const render_state *rs;        // the renderer's report of the prompt
    client_stop *stop;             // why a client or the server stopped the turn
    bool reasoning_open;           // the prompt left the model inside reasoning
    bool primed;                   // ...and the splitter starts there
    const char *demux_opener;      // the opener a native demultiplexer reads first
    uint64_t gen_rng;              // the sampler's state as generation started
    bool unmapped;                 // a native envelope the demultiplexer could not map
    bool turn_cut;                 // the runner ended the turn, not the model
    char receipt_file[64], receipt_chain[65];   // the receipt, once written
} turn_result;

// The Responses stream's close: the last item done, then response.completed
// or response.incomplete carrying the whole response.
static void respond_stream_responses(const turn_result *t) {
    slot_t *s = t->s;
    engine *e = t->e;
    int api = t->api;
    jv *req = t->req;
    const char *finish = t->finish;
    int n_gen = t->n_gen;
    int keep = t->keep;
    double gtime = t->gtime;
    bool spec_used = t->spec_used;
    uint64_t faults_at_start = t->faults_at_start;
    prefix_reuse reuse = t->reuse;
    gen_ctx *g = t->g;
    completion_prep *prep = t->prep;
    const completion_req *q = t->q;
    // whatever item was still streaming is closed first: an item announced
    // with output_item.added must always reach output_item.done, including
    // when generation stopped mid-item
    bool cut = strcmp(finish, "length") == 0 ||
               strcmp(finish, "reasoning_limit") == 0 ||
               strcmp(finish, "loop") == 0;
    // A faulted turn (a document nothing could read, or an allocation
    // failure mid-generation) did not complete, and the reason is neither
    // of the two standard ones. "max_output_tokens" would be the closest
    // lie, and a lie a client can act on: it retries with a larger budget
    // forever. An unrecognised reason string is inert by comparison, and
    // true (responses_incomplete_reason).
    bool failed = generation_faulted(finish);
    // a tool call that was truncated is still an executable call — the
    // envelope schema closed it to a legal document — so only a message
    // is reported as unfinished
    if ((cut || failed) && resp_shape_of(g->item_kind) == &RESP_MESSAGE)
        g->close_status = "incomplete";
    resp_close_item(g);
    if (!g->dead && g->out_items.n) {
        // R4.12.19 from the items the stream already delivered
        sbuf a = {0};
        sb_lit(&a, "[");
        sb_put(&a, g->out_items.s, g->out_items.n);
        sb_lit(&a, "]");
        jv *em = a.failed ? NULL : json_parse(a.s, a.n);
        free(a.s);
        g->repeat_json = repeated_calls_json(req, api, em);
        jv_free(em);
    }
    if (!g->dead) {
        const char *why = responses_incomplete_reason(finish);
        bool truncated = why != NULL;
        resp_doc d = { .par_default = tool_parallel_default(s->tmpl, jv_get(req, "tool_choice")), .status = truncated ? "incomplete" : "completed",
                       .incomplete = why,
                       .output_json = g->out_items.s ? g->out_items.s : "",
                       .output_n = g->out_items.n,
                       .output_text = g->out_text.s,
                       .output_text_n = g->out_text.n,
                       .with_usage = true, .fault = e->constraint_fault,
                       .n_prompt = prep->n_prompt, .n_gen = n_gen, .cached = keep,
                       .forked = reuse.forked, .saved_s = reuse.saved_s,
                       .gtime = gtime, .major_faults = plat_major_faults() - faults_at_start,
                       .schema = q->schema != NULL,
                       .json_mode = e->json_mode, .spec = spec_used,
                       SPEC_DOC_FIELDS(e), .diag = &prep->diag,
                       .req = req,
                       .repeated_calls = g->repeat_json,
                       .turn_header = inkling_ended_turn_header(s, e, t->chat) };
        sbuf f = {0};
        sb_lit(&f, ",\"response\":");
        size_t body_at = f.n;
        responses_body(&f, g, &d);
        if (!f.failed)
            responses_store_keep(req, g->id, f.s + body_at, f.n - body_at);
        resp_send(g, truncated ? "response.incomplete"
                                : "response.completed", &f);
    }
}

// A streamed Messages turn that faulted after its headers: the error event.
static void respond_stream_messages_fault(const turn_result *t) {
    const char *finish = t->finish;
    gen_ctx *g = t->g;
    // The 200 and headers are out, so the stream ends on Anthropic's `error`
    // event, never message_delta + message_stop (they assert a completed turn);
    // but it must end, since a hanging stream is a fault of its own. No closing
    // content_block_stop either: that would offer the partial as an answer.
    if (!g->dead) {
        sbuf f = {0};
        sb_lit(&f, ",");
        anth_error_json(&f, finish, t->e->constraint_fault);
        anth_send(g, "error", &f);
    }
}

// The Messages stream's close: the open block stopped, message_delta with the
// stop reason and usage, message_stop.
static void respond_stream_messages(const turn_result *t) {
    int api = t->api;
    jv *req = t->req;
    const char *finish = t->finish;
    int n_gen = t->n_gen;
    gen_ctx *g = t->g;
    completion_prep *prep = t->prep;
    // A turn that generated nothing at all still has to describe itself
    // the way the buffered body would, which always carries at least one
    // block. Opening an empty text block here is what keeps "the streamed
    // and buffered turns agree" true even in the degenerate case.
    if (!g->item_open && g->output_index == 0) anth_open_block(g, "text");
    // whatever block was still streaming is closed first: a block
    // announced with content_block_start must always reach
    // content_block_stop, including when generation stopped mid-block
    anth_close_block(g);
    if (!g->dead) {
        sbuf f = {0};
        sb_fmt(&f, ",\"delta\":{\"stop_reason\":\"%s\",\"stop_sequence\":",
               anth_stop_reason(finish, g->stop_hit != NULL));
        sb_str(&f, g->stop_hit);
        // message_delta carries the *cumulative* output token count, which
        // is the only place a streamed turn reports it
        sb_fmt(&f, "},\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d}",
               prep->n_prompt, n_gen);
        // R4.12.19: present only when a delivered call repeats one the
        // conversation already holds, so an ordinary stream is unchanged
        g->repeat_json = repeated_calls_streamed(g, req, api);
        if (g->repeat_json)
            sb_fmt(&f, ",\"runner_telemetry\":{\"repeated_tool_calls\":%s}",
                   g->repeat_json);
        if (!anth_send(g, "message_delta", &f)) {
            sbuf s2 = {0};
            anth_send(g, "message_stop", &s2);
        }
    }
}

// The chat and completions stream's close: the finish chunk, usage, [DONE].
static void respond_stream_openai(const turn_result *t) {
    slot_t *s = t->s;
    engine *e = t->e;
    sock_t fd = t->fd;
    int api = t->api;
    bool chat = t->chat;
    jv *req = t->req;
    const char *finish = t->finish;
    const char *cut_detail = t->cut_detail;
    int n_gen = t->n_gen;
    int keep = t->keep;
    gen_ctx *g = t->g;
    completion_prep *prep = t->prep;
    const completion_req *q = t->q;
    if (!g->dead) {
        if (chat && e->lp_count > 0) {
            sbuf lp = {0};
            chunk_open(g, &lp);
            sb_lit(&lp, "\"delta\":{},");
            append_chat_logprobs(&lp, s, e);
            sb_lit(&lp, ",\"finish_reason\":null}]}");
            chunk_send(g, &lp);
        } else if (!chat && e->lp_count > 0) {
            sbuf lp = {0};
            chunk_open(g, &lp);
            sb_lit(&lp, "\"text\":\"\",");
            append_text_logprobs(&lp, s, e, NULL, 0);
            sb_lit(&lp, ",\"finish_reason\":null}]}");
            chunk_send(g, &lp);
        }
        sbuf c = {0};
        chunk_open(g, &c);
        sb_fmt(&c, "%s,\"finish_reason\":\"%s\"",
               chat ? "\"delta\":{}" : "\"text\":\"\"",
               openai_finish(finish));
        append_stop_token(&c, s, e);
        sb_lit(&c, "}]");
        // RI-4 (the 2026-08-08 deferral reversed by the owner on
        // 2026-10-02): the finish chunk carries the turn's whole
        // runner_telemetry, the same object a buffered reply carries, so
        // a streaming client gets the effective sampling, the closure,
        // the decision summary and the receipt without opting into
        // include_usage. The reason widened away by openai_finish()
        // survives as finish_detail on the same object.
        const char *sdet = finish_detail_of(finish);
        if (!sdet) sdet = cut_detail;
        // R4.12.19: a repeated call, on the same chunk
        if (chat) g->repeat_json = repeated_calls_streamed(g, req, api);
        sb_fmt(&c, ",\"runner_telemetry\":{\"prompt_cached_tokens\":%d", keep);
        if (sdet) sb_fmt(&c, ",\"finish_detail\":\"%s\"", sdet);
        if (e->constraint_fault[0]) {
            sb_lit(&c, ",\"fault\":\"");
            sb_esc(&c, e->constraint_fault, strlen(e->constraint_fault));
            sb_lit(&c, "\"");
        }
        const char *hdr = inkling_ended_turn_header(s, e, chat);
        if (hdr) {
            sb_lit(&c, ",\"ended_at\":\"turn_header\",\"turn_header\":\"");
            sb_esc(&c, hdr, strlen(hdr));
            sb_lit(&c, "\"");
        }
        if (g->repeat_json)
            sb_fmt(&c, ",\"repeated_tool_calls\":%s", g->repeat_json);
        diag_json(&c, &prep->diag);
        sb_lit(&c, "}");
        sb_lit(&c, "}");
        bool ok = chunk_send(g, &c) == 0;
        // OpenAI stream_options {"include_usage": true}: one extra chunk
        // with empty choices and the request's token accounting — AI-SDK
        // clients (Cline et al.) request this on every stream
        if (ok && q->include_usage) {
            sbuf u = {0};
            sb_fmt(&u, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,"
                       "\"model\":\"", g->id,
                   chat ? "chat.completion.chunk" : "text_completion",
                   g->created);
            sb_esc(&u, SV.model_name, strlen(SV.model_name));
            sb_lit(&u, "\",\"choices\":[],");
            openai_usage_json(&u, prep->n_prompt, n_gen, keep);
            // the one terminal chunk a stream opts into is also where
            // its effective sampling and protocol can be read back
            sb_lit(&u, ",\"runner_telemetry\":{\"prompt_cached_tokens\":");
            sb_fmt(&u, "%d", keep);
            diag_json(&u, &prep->diag);
            sb_lit(&u, "}}");
            ok = chunk_send(g, &u) == 0;
        }
        if (ok) send_all(fd, "data: [DONE]\n\n", 14);
    }
}

// A buffered Messages turn: the Message, or the error object for a fault.
static void respond_buffered_messages(const turn_result *t, sbuf *tc, int n_tc) {
    slot_t *s = t->s;
    engine *e = t->e;
    sock_t fd = t->fd;
    jv *req = t->req;
    const char *finish = t->finish;
    int n_gen = t->n_gen;
    int keep = t->keep;
    double gtime = t->gtime;
    bool spec_used = t->spec_used;
    uint64_t faults_at_start = t->faults_at_start;
    prefix_reuse reuse = t->reuse;
    gen_ctx *g = t->g;
    completion_prep *prep = t->prep;
    const completion_req *q = t->q;
    // A fault is an error object here, not a Message: every stop_reason claims
    // a completed turn. Nothing partial is shipped: an unmapped envelope is
    // protocol, and the oom fault's text would need a false stop_reason; it
    // stays in the server log and on the OpenAI surfaces' "error" finish.
    if (generation_faulted(finish)) {
        sbuf r = {0};
        sb_lit(&r, "{\"type\":\"error\",");
        anth_error_json(&r, finish, e->constraint_fault);
        sb_lit(&r, "}");
        if (r.failed) send_error(fd, 500, "out of memory building "
                                          "response");
        else send_response(fd, 500, "application/json", r.s, r.n);
        free(r.s);
        free(tc->s);
        return;
    }
    // Same canonical mapping the Responses branch below uses: the
    // chat dialect's tool_calls array is where a turn's calls are
    // extracted once, and each surface only renders them in its own
    // vocabulary.
    jv *call = tool_calls_array(tc, n_tc);
    if (g->m15_order.n && n_tc > 0 && (!call || call->n != n_tc)) {
        jv_free(call);
        free(tc->s);
        send_error(fd, 500, "failed to materialize ordered tool calls");
        return;
    }
    resp_doc d = { .par_default = tool_parallel_default(s->tmpl, jv_get(req, "tool_choice")), .with_output = true,
                   .stop_reason = anth_stop_reason(finish,
                                                   g->stop_hit != NULL),
                   .stop_seq = g->stop_hit,
                   .calls = call,
                   .text = g->out.s, .text_n = g->out.n,
                   .reason = g->reason.s, .reason_n = g->reason.n,
                   .reason_tokens = g->reason_tokens,
                   .with_usage = true, .fault = e->constraint_fault,
                   .n_prompt = prep->n_prompt, .n_gen = n_gen, .cached = keep,
                   .forked = reuse.forked, .saved_s = reuse.saved_s,
                   .gtime = gtime, .major_faults = plat_major_faults() - faults_at_start,
                   .schema = q->schema != NULL,
                   .json_mode = e->json_mode, .spec = spec_used,
                   SPEC_DOC_FIELDS(e), .diag = &prep->diag,
                   .req = req,
                   .repeated_calls = g->repeat_json,
                   .turn_header = inkling_ended_turn_header(s, e, t->chat),
                   .order = s->tmpl == TMPL_MUSE15 ? &g->m15_order : NULL };
    sbuf r = {0};
    anth_body(&r, g, &d);
    send_built(fd, &r);
    free(r.s);
    jv_free(call);
    free(tc->s);
    return;
}

// A buffered Responses turn: the response object.
static void respond_buffered_responses(const turn_result *t, sbuf *tc, int n_tc) {
    slot_t *s = t->s;
    engine *e = t->e;
    sock_t fd = t->fd;
    jv *req = t->req;
    const char *finish = t->finish;
    int n_gen = t->n_gen;
    int keep = t->keep;
    double gtime = t->gtime;
    bool spec_used = t->spec_used;
    uint64_t faults_at_start = t->faults_at_start;
    prefix_reuse reuse = t->reuse;
    gen_ctx *g = t->g;
    completion_prep *prep = t->prep;
    const completion_req *q = t->q;
    // The chat dialect's tool_calls array is the canonical mapping, so
    // the Responses items are derived from it rather than re-extracted
    // from the envelope: one mapping, two renderings.
    jv *call = tool_calls_array(tc, n_tc);
    if (g->m15_order.n && n_tc > 0 && (!call || call->n != n_tc)) {
        jv_free(call);
        free(tc->s);
        send_error(fd, 500, "failed to materialize ordered tool calls");
        return;
    }
    // every reason the turn was cut short, as the streamed branch
    // counts them: a loop-guard stop came back "completed" here and
    // "incomplete" streamed, on identical text (external review,
    // 2026-09-27)
    // the streamed branch above reports the same reasons the same way
    // (responses_incomplete_reason): a faulted turn did not complete
    const char *why = responses_incomplete_reason(finish);
    bool truncated = why != NULL;
    resp_doc d = { .par_default = tool_parallel_default(s->tmpl, jv_get(req, "tool_choice")), .status = truncated ? "incomplete" : "completed",
                   .incomplete = why,
                   .with_output = true,
                   .calls = call,
                   .text = g->out.s, .text_n = g->out.n,
                   .reason = g->reason.s, .reason_n = g->reason.n,
                   .reason_tokens = g->reason_tokens,
                   .with_usage = true, .fault = e->constraint_fault,
                   .n_prompt = prep->n_prompt, .n_gen = n_gen, .cached = keep,
                   .forked = reuse.forked, .saved_s = reuse.saved_s,
                   .gtime = gtime, .major_faults = plat_major_faults() - faults_at_start,
                   .schema = q->schema != NULL,
                   .json_mode = e->json_mode, .spec = spec_used,
                   SPEC_DOC_FIELDS(e), .diag = &prep->diag,
                   .req = req,
                   .repeated_calls = g->repeat_json,
                   .turn_header = inkling_ended_turn_header(s, e, t->chat),
                   .order = s->tmpl == TMPL_MUSE15 ? &g->m15_order : NULL };
    sbuf r = {0};
    responses_body(&r, g, &d);
    if (!r.failed) responses_store_keep(req, g->id, r.s, r.n);
    send_built(fd, &r);
    free(r.s);
    jv_free(call);
    free(tc->s);
    return;
}

// A buffered chat or completions turn: the completion object.
static void respond_buffered_openai(const turn_result *t, sbuf *tc, int n_tc) {
    slot_t *s = t->s;
    engine *e = t->e;
    sock_t fd = t->fd;
    bool chat = t->chat;
    const char *prompt = t->prompt;
    const char *finish = t->finish;
    const char *cut_detail = t->cut_detail;
    int n_gen = t->n_gen;
    int keep = t->keep;
    double gtime = t->gtime;
    bool spec_used = t->spec_used;
    uint64_t faults_at_start = t->faults_at_start;
    prefix_reuse reuse = t->reuse;
    gen_ctx *g = t->g;
    completion_prep *prep = t->prep;
    const completion_req *q = t->q;
    sbuf r = {0};
    sb_fmt(&r, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":\"", g->id,
           chat ? "chat.completion" : "text_completion",
           (long)time(NULL));
    sb_esc(&r, SV.model_name, strlen(SV.model_name));
    sb_lit(&r, "\",\"choices\":[{\"index\":0,");
    if (chat) sb_lit(&r, "\"message\":{\"role\":\"assistant\",\"content\":\"");
    else      sb_lit(&r, "\"text\":\"");
    if (!chat && q->echo) sb_esc(&r, prompt, strlen(prompt));   // R4.8
    sb_esc(&r, g->out.s ? g->out.s : "", g->out.n);
    sb_lit(&r, "\"");
    if (n_tc) {
        sb_lit(&r, ",\"tool_calls\":[");
        if (tc->failed) r.failed = true;
        else sb_put(&r, tc->s, tc->n);
        sb_lit(&r, "]");
    }
    free(tc->s);
    if (chat && g->reason.n > 0) {
        sb_lit(&r, ",\"reasoning_content\":\"");
        sb_esc(&r, g->reason.s, g->reason.n);
        sb_lit(&r, "\"");
    }
    if (chat) sb_lit(&r, "},");
    else      sb_lit(&r, ",");
    if (chat && e->lp_count > 0) {
        // the body the stream's logprobs chunk carries
        append_chat_logprobs(&r, s, e);
        sb_lit(&r, ",");
    } else if (!chat && q->echo && q->want_lp && g->ptoks) {
        // echo: the prompt's teacher-forced entries, then the generated
        append_text_logprobs(&r, s, e, g, q->lp_n);
        sb_lit(&r, ",");
    } else if (!chat && e->lp_count > 0) {
        // same body as the non-streaming path, ids included
        append_text_logprobs(&r, s, e, NULL, 0);
        sb_lit(&r, ",");
    }
    if (!chat && q->plp >= 0 && g->ptoks) {
        // vLLM's prompt_logprobs: per prompt position, the actual token
        // and the top `plp` alternatives, each with its 1-based rank
        char tb[512];
        const prompt_scores *ps = &g->ps;
        sb_lit(&r, "\"prompt_logprobs\":[null");
        for (int i = 1; i < ps->n; i++) {
            const lp_alt *row = &ps->top[(size_t)i * ps->top_n];
            int want = g->ptoks[i];
            int tn = lp_piece(s, e, want, tb, sizeof(tb));
            sb_fmt(&r, ",{\"%d\":{\"logprob\":", want);
            sb_num9(&r, (double)ps->lp[i]);
            sb_fmt(&r, ",\"rank\":%d,\"decoded_token\":\"", ps->rank[i]);
            sb_esc(&r, tb, tn);
            sb_lit(&r, "\"}");
            for (int j = 0; j < q->plp && row && row[j].id >= 0; j++) {
                if (row[j].id == want) continue;
                // everything above row[j] is listed before it, so its
                // rank counts only the strictly better entries there
                int rank = 1;
                for (int k = 0; k < j; k++) rank += row[k].lp > row[j].lp;
                tn = lp_piece(s, e, row[j].id, tb, sizeof(tb));
                sb_fmt(&r, ",\"%d\":{\"logprob\":", row[j].id);
                sb_num9(&r, (double)row[j].lp);
                sb_fmt(&r, ",\"rank\":%d,\"decoded_token\":\"", rank);
                sb_esc(&r, tb, tn);
                sb_lit(&r, "\"}");
            }
            sb_lit(&r, "}");
        }
        sb_lit(&r, "],");
    }
    // JC-R1 constrained-choice posteriors: one entry per decision point
    // (a constrained step where >= 2 probed candidates were legal),
    // shared shape across the chat and text surfaces.
    if (q->cl_render && e->cl_count > 0) {
        char tb[512];
        sb_lit(&r, "\"choice_logprobs\":[");
        for (int i = 0; i < e->cl_count; i++) {
            const cl_rec *c = &e->cl_recs[i];
            if (i) sb_lit(&r, ",");
            // legal_mass at nine significant digits, not coverage's six
            // decimals: it is the number that is small when it matters
            sb_fmt(&r, "{\"index\":%d,\"n_legal\":%d,\"n_probed\":%d,"
                       "\"coverage\":", c->pos, c->n_legal, c->n_probed);
            sb_fix6(&r, c->coverage);
            sb_lit(&r, ",\"legal_mass\":");
            sb_num9(&r, (double)c->legal_mass);
            sb_lit(&r, ",\"alternatives\":[");
            int stored = c->n_legal < CL_MAX_ALT ? c->n_legal : CL_MAX_ALT;
            for (int j = 0; j < stored; j++) {
                if (j) sb_lit(&r, ",");
                int tn = lp_piece(s, e, c->ids[j], tb, sizeof(tb));
                sb_lit(&r, "{\"token\":\"");
                sb_esc(&r, tb, tn);
                sb_fmt(&r, "\",\"id\":%d,\"prob\":", c->ids[j]);
                sb_fix6(&r, c->prob[j]);
                sb_lit(&r, ",\"logprob\":");
                sb_num9(&r, c->raw_lp[j]);
                sb_lit(&r, "}");
            }
            sb_lit(&r, "]}");
        }
        sb_lit(&r, "],");
    }
    sb_fmt(&r, "\"finish_reason\":\"%s\"", openai_finish(finish));
    append_stop_token(&r, s, e);
    sb_lit(&r, "}],");
    openai_usage_json(&r, prep->n_prompt, n_gen, keep);
    sb_lit(&r, ",");
    resp_doc td = { .n_prompt = prep->n_prompt, .n_gen = n_gen, .cached = keep,
                    .forked = reuse.forked, .saved_s = reuse.saved_s,
                    .gtime = gtime, .major_faults = plat_major_faults() - faults_at_start,
                       .schema = q->schema != NULL,
                    .finish_detail = finish_detail_of(finish)
                                   ? finish_detail_of(finish) : cut_detail,
                    .fault = e->constraint_fault,
                    .json_mode = e->json_mode, .spec = spec_used,
                    SPEC_DOC_FIELDS(e), .diag = &prep->diag,
                    .repeated_calls = g->repeat_json,
                    .turn_header = inkling_ended_turn_header(s, e, chat) };
    telemetry_json(&r, &td);
    sb_lit(&r, "}");
    send_built(fd, &r);
    free(r.s);
}

// The stream an unseeded request samples from: splitmix64 of the server seed
// and the request's place among the requests that sampled, the same mix a
// request's own seed gets (sampler_seed_state, whose first output for
// seed + place * golden this is, bit for bit as before). Never 0.
uint64_t server_request_stream(uint64_t seed, uint64_t arrival) {
    return sampler_seed_state(seed + arrival * 0x9E3779B97F4A7C15ull);
}

// A stored response is read and deleted by its id alone, so an id is a
// secret (R10.15). 128 bits of a hash of the server's seed and a count: unique
// and unguessable, with the OS asked once at the start and not on each request,
// where a failure (no file descriptors left) could only give a weaker id.
static void request_id(char *out, size_t cap, const char *prefix) {
    uint8_t in[sizeof SV.id_seed + 8], d[32];
    uint64_t n = atomic_fetch_add(&SV.req_counter, 1);
    memcpy(in, SV.id_seed, sizeof SV.id_seed);
    memcpy(in + sizeof SV.id_seed, &n, 8);
    envelope_data_sha256_raw(in, sizeof in, d);
    size_t at = (size_t)snprintf(out, cap, "%s", prefix);
    for (int i = 0; i < 16; i++) snprintf(out + at + 2 * i, cap - at - 2 * i, "%02x", d[i]);
}

// The Muse plain-schema stream has no envelope of its own; its demultiplexer
// reads this one. File-scope: the stream keeps the pointer for the turn.
static const tool_envelope MUSE_PLAIN_ENV = {.proto = TP_MUSE_PLAIN};
static const tool_envelope INKLING_PLAIN_ENV = {
    .proto = TP_INKLING_PLAIN,
    .parse_only = true,
};
// Muse-Glimmer-1.5's plain chat: its recipient turns demultiplexed (template.c ts_m15_plain), self to reasoning and
// every other message's text to content, its headers never content. Muse-Glimmer-30B keeps the think splitter.
static const tool_envelope MUSE15_PLAIN_ENV = {
    .proto = TP_MUSE15_PLAIN,
    .parse_only = true,
};
static const tool_envelope KIMI_K3_PLAIN_ENV = {
    .proto = TP_KIMI_K3_PLAIN,
    .parse_only = true,
};

// Phase 1 of a turn: the prompt into the model inside one device turn, reusing
// what the slot or the shared store holds (the slot's KV is free; the store
// costs a copy but reaches across slots, requests and model swaps; a caller can
// opt out of the store alone, cache_prompt:false of both). Returns the logits to
// start from, or NULL when the request was answered here (a refusal or an end).
static float *turn_prefill(turn_result *t) {
    slot_t *s = t->s;
    engine *e = t->e;
    sock_t fd = t->fd;
    int api = t->api;
    gen_ctx *g = t->g;
    const completion_req *q = t->q;
    completion_prep *prep = t->prep;
    client_stop *stop = t->stop;
    // Prefill runs this slot's own model_forward_batch, apart from decode; it
    // cannot overlap a microbatch with this sequence, which joins one only
    // after prefill. Forking a prefix is prefill work, inside the same turn.
    // Yield the device turn between prefill chunks, or every other slot waits
    // out a long prompt (26.2 s for a short request behind a 2,300-token one).
    engine_set_stop(e, request_should_stop, stop);
    engine_set_prefill_yield(e, sched_prefill_yield, NULL);
    double device_t0 = now_s();
    sched_prefill_begin();
    prep->diag.device_wait_s = now_s() - device_t0;
    prep->diag.queue_s = s->queue_wait_s;
    prep->diag.tokenize_s = prep->tokenize_s;
    prep->diag.first_visible_s = -1;
    // Scoring the prompt reads every position's logits, so no prefix is
    // reused: the whole prompt is fed, one solo forward per token.
    bool has_mm_turn = (prep->mm_turn != NULL);
    if (has_mm_turn) {
        model_mm_set_turn(e->m, prep->mm_turn);
        prep->mm_turn = NULL;
    } else if (e->m->mm_turn) {
        model_mm_clear(e->m);
        engine_reset(e);
    }
    bool score_prompt = (q->echo && q->want_lp) || q->plp >= 0;
    if (score_prompt || has_mm_turn)
        engine_reset(e);
    else if (q->cache_prompt && q->share_prefix) {
        // what an earlier turn on this slot loaded is not this turn's
        e->snap_name[0] = 0;
        e->snap_origin[0] = 0;
        e->reuse_ctx = q->ctx_id;   // R3.60: an imported context forks only for the request naming it
        t->reuse = engine_prefix_reuse(e, prep->toks, prep->n_prompt);
        e->reuse_ctx = NULL;
        // R3.62: neither the slot nor the shared tier holds this request's
        // preamble (a new process, or an unloaded model): its snapshot, when
        // one is on disk, becomes the slot's rows, and the prompt extends
        // them. The slot's own rows, so no cache budget is involved.
        if (prep->preamble && t->reuse.keep < prep->preamble &&
            kvsnap_auto_load(e, prep->pre_name)) {
            t->reuse = (prefix_reuse){ .keep = engine_rewind_prompt(e, prep->toks, prep->n_prompt) };
            if (t->reuse.keep >= prep->preamble) {
                prep->pre_loaded = true;
                prep->diag.context_id = prep->pre_name;
                prep->diag.context_tokens = prep->preamble;
                e->rewind_how = REWIND_PREAMBLE;
            }
        }
    }
    else if (q->cache_prompt)
        t->reuse.keep = engine_rewind_prompt(e, prep->toks, prep->n_prompt);
    else
        engine_reset(e);
    t->keep = t->reuse.keep;
    if (q->ctx_id && t->keep < prep->ctx_tokens) {
        // The context passed the prefix check and still was not what the
        // prompt was built on (released between the check and here, or a
        // model that cannot fork one): the request named a warm prefix, so
        // it is refused rather than served cold under that name.
        // The turn goes back first, as at the end of this span: an exit that
        // keeps it stops every other slot, and the write below can block.
        sched_prefill_end();
        engine_set_prefill_yield(e, NULL, NULL);
        free(prep->toks);
        completion_cleanup(e, q->schema, NULL);
        send_error_detail(fd, 409, "the named context could not be forked for "
                          "this request; pin it again or drop context_id",
                          "context_id", "context_unavailable");
        return NULL;
    }
    atomic_store(&s->rq_prompt, prep->n_prompt);
    atomic_store(&s->rq_done, t->keep);
    atomic_store(&s->rq_gen, 0);
    atomic_store(&s->rq_phase, 1);
    e->stat_feed = &s->rq_done;
    e->stat_gen = &s->rq_gen;
    double prefill_t0 = now_s();
    // Name the request BEFORE any work and say it started: the completion line
    // comes only at the end, so a request that never finished left no trace.
    // The start line carries the prompt length and the cache's share of it,
    // which tells a cold prefill from something worse.
    prep->diag.prompt_reuse = engine_rewind_how_name(e->rewind_how);
    fprintf(stderr, "[slot %d] %s: start, %d prompt (%d cached, %s)\n",
            s->id, g->id, prep->n_prompt, t->keep, prep->diag.prompt_reuse);

    // A recurrent slot marks its fold so the next request can resume there.
    // A chat request marks where its generation prompt begins (R10.27): the
    // messages before it are what the next request replays, while the
    // generation prompt itself need not be (Qwen3.5's opens a think block
    // that its history renders without). Without that boundary, or when the
    // slot already sits past it (the kept run is the fold's own position),
    // the mark is one token short of the prompt end: the next request
    // resumes there if it replays this prompt verbatim (engine_rewind keeps
    // at most n - 1: one token is always fed for logits). The last prompt
    // token is fed on its own, as a kept attention prefix already feeds it.
    // Inside the device turn: on CUDA the mark reads device-resident state.
    // Attention-only models mark nothing and take the single feed.
    float *logits = NULL;
    engine_fault_clear(e);   // the failure below is this prefill's own, never an earlier turn's
    if (score_prompt) {
        g->ptoks = malloc(sizeof(int32_t) * (size_t)prep->n_prompt);
        int top_n = q->plp > q->lp_n ? q->plp : q->lp_n;
        if (g->ptoks) {
            memcpy(g->ptoks, prep->toks, sizeof(int32_t) * (size_t)prep->n_prompt);
            logits = engine_score_prompt(e, prep->toks, prep->n_prompt, top_n, &g->ps);
        }
    } else if (q->cache_prompt && prep->n_prompt > 1 &&
               (model_has_recurrent(e->m) || model_qsa_state_live(e->m))) {
        int feed_from = t->keep;
        if (!has_mm_turn && q->share_prefix &&
            prep->pfx_preamble - feed_from >= 2 &&
            prep->n_prompt - prep->pfx_preamble >= 2 &&
            (prep->anchor < 0 || prep->anchor == prep->pfx_preamble ||
             prep->anchor >= prep->pfx_preamble + 2)) {
            if (engine_feed(e, prep->toks + feed_from, prep->pfx_preamble - feed_from) != NULL &&
                e->pos == prep->pfx_preamble) {
                engine_prefix_publish(e, prep->toks, prep->pfx_preamble,
                                      prep->pfx_preamble - feed_from, now_s() - prefill_t0);
                feed_from = prep->pfx_preamble;
            } else {
                feed_from = -1;
            }
        }
        if (feed_from >= 0) {
            if (model_has_recurrent(e->m))
                logits = engine_feed_prompt(e, prep->toks, feed_from, prep->n_prompt, prep->anchor);
            else
                logits = engine_feed(e, prep->toks + feed_from, prep->n_prompt - feed_from);
        }
    } else {
        logits = engine_feed(e, prep->toks + t->keep, prep->n_prompt - t->keep);
    }
    atomic_store(&s->rq_phase, 2);
    double prefill_s = now_s() - prefill_t0;
    prep->diag.prefill_s = prefill_s;
    prep->diag.prefill_tokens = prep->n_prompt - t->keep;
    sched_prefill_end();
    engine_set_prefill_yield(e, NULL, NULL);
    // Publish outside the device turn: it is a host-memory copy, and this
    // sequence is the only writer of its own KV between prefill and decode.
    if (logits && !has_mm_turn && q->cache_prompt && q->share_prefix)
        engine_prefix_publish(e, prep->toks, prep->n_prompt, prep->n_prompt - t->keep, prefill_s);
    free(prep->toks);
    if (!logits) {
        completion_cleanup(e, q->schema, g);
        // Three ways to get here and they are not the same answer. The
        // deadline is checked first: it is the only one where the caller is
        // still on the connection AND the prompt was fine, so reporting it as
        // a context overflow would send them shortening a prompt that fits.
        if (e->fwd_failed)
            // the prompt fit (checked at tokenization): the device failed under it,
            // and a shorter prompt would not help
            send_error_detail(fd, 500, "the prompt's forward failed on the device; this "
                              "instance computes no more rows", NULL, "device_failed");
        else if (stop->cancelled)
            send_error_detail(fd, 409, "request cancelled (POST /v1/runner/requests/"
                              "{id}/cancel) before its prompt was processed",
                              NULL, "cancelled");
        else if (stop->shut_down && !stop->timed_out)
            send_error(fd, 503, "server shutting down: the request was "
                                "stopped before its prompt was processed");
        else if (stop->timed_out)
            send_error_detail(fd, 408,
                              "request timed out while processing the prompt: "
                              "prefill did not finish inside the request "
                              "timeout. Send a shorter prompt, raise the "
                              "timeout, or reuse a cached prefix.",
                              NULL, "timeout");
        else if (!g->dead && score_prompt)
            // the prompt already fit the context (checked at tokenization),
            // so a scoring failure here is the score tables' allocation
            send_error(fd, 500, "out of memory scoring the prompt");
        else if (!g->dead && e->oom)
            // the prompt fit: a forward that failed off the device is the
            // allocation's (model_forward_errored), not a context overflow
            send_error(fd, 500, "out of memory processing the prompt");
        else if (!g->dead)
            send_error_detail(fd, 400, "context overflow",
                              api == API_TEXT ? "prompt" :
                              api == API_RESPONSES ? "input" : "messages",
                              "context_length_exceeded");
        return NULL;
    }
    return logits;
}

// Phase 2: where the turn's bytes go. The reasoning splitter starts where the
// prompt left the model, a native tool protocol gets its demultiplexer, and
// a streamed response gets its header and opening events. False when the
// client was gone before the header could be written.
static bool turn_open(turn_result *t) {
    slot_t *s = t->s;
    engine *e = t->e;
    model_t *m = t->s->m;
    sock_t fd = t->fd;
    int api = t->api;
    bool chat = t->chat;
    jv *req = t->req;
    const tool_envelope *env = t->env;
    const render_state *rs = t->rs;
    gen_ctx *g = t->g;
    const completion_req *q = t->q;
    completion_prep *prep = t->prep;
    const tool_envelope *stream_env = env ? env
        : chat && s->tmpl == TMPL_INKLING2 && !q->schema && !q->json_mode
        ? &INKLING_PLAIN_ENV
        : chat && s->tmpl == TMPL_MUSE15 && !q->schema && !q->json_mode
        ? &MUSE15_PLAIN_ENV
        : chat && s->tmpl == TMPL_KIMI_K3 && !q->schema && !q->json_mode
        ? &KIMI_K3_PLAIN_ENV
        : q->stream && chat && is_muse(s->tmpl) && q->schema
        ? &MUSE_PLAIN_ENV : NULL;
    // A protocol whose own demultiplexer follows the channels (Harmony,
    // Gemma 4, and Inkling 2 Mini) starts the splitter cold and owns that
    // state; any other turn starts where its prompt left it.
    bool demux_channels = stream_env &&
                          (stream_env->proto == TP_HARMONY ||
                           stream_env->proto == TP_GEMMA4 ||
                           stream_env->proto == TP_INKLING2 ||
                           stream_env->proto == TP_INKLING_PLAIN ||
                           stream_env->proto == TP_MUSE15_PLAIN ||
                           stream_env->proto == TP_KIMI_K3 ||
                           stream_env->proto == TP_KIMI_K3_PLAIN);
    t->primed = t->reasoning_open && !demux_channels;
    // ...and that demultiplexer, streamed and buffered, reads the turn from
    // the opener the prompt wrote, as the model does: a Gemma 4 or Inkling
    // continuation whose prompt opened the thought channel is reasoning until it closes.
    t->demux_opener = demux_channels && t->reasoning_open ? rs->opener : NULL;
    if (t->primed)
        engine_think_started(e);

    // split thinking channels out of chat responses; raw completions stay raw
    if (demux_channels)
        think_init(&g->ts, NULL, NULL);
    else if (t->primed)
        think_init_reasoning(&g->ts, m->think_open, m->think_close);
    else if (e->spell_think)
        // a control-token pair, spelled for this turn (model.h split_open)
        think_init(&g->ts, m->split_open, m->split_close);
    else
        think_init(&g->ts, chat ? m->think_open : NULL, m->think_close);
    think_trim_newlines(&g->ts, m->think_trim_nl);
    if (q->stream && stream_env) {
        tool_stream_sink sink = { g, sink_reasoning, sink_content, sink_call_begin,
                                  sink_call_args, sink_call_end, sink_boundary };
        tool_stream_init(&g->tsx, stream_env, &sink);
        g->tsx_on = true;
        if (t->demux_opener)
            tool_stream_feed(&g->tsx, t->demux_opener, (int)strlen(t->demux_opener));
    }

    if (q->stream) {
        const char *hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                          "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if (!send_all(fd, hdr, strlen(hdr))) {
            completion_cleanup(e, q->schema, g);
            return false;
        }
        respond_stream_open(g, api, s, req, prep);
    }

    return true;
}

// Phase 3: generation. The request's seed takes the slot's RNG, the tokens
// are generated under the scheduler, and what the run measured is recorded:
// the confirmation statistics, the server's work counters, and the receipt's
// account of what shaped the output (named now, while the request's settings
// are installed).
static void turn_generate(turn_result *t, float *logits) {
    slot_t *s = t->s;
    engine *e = t->e;
    sock_t fd = t->fd;
    int api = t->api;
    jv *req = t->req;
    const tool_envelope *env = t->env;
    const render_state *rs = t->rs;
    gen_ctx *g = t->g;
    const completion_req *q = t->q;
    completion_prep *prep = t->prep;
    turn_shape *shape = t->shape;
    // A configured draft is not proof that this request speculated. Logprob
    // and choice-logprob capture deliberately select the solo walk, so record
    // the execution decision while those request flags are still installed.
    t->spec_used = engine_wants_spec(e);
    // The logger reads these on every path, a dead client's included.
    t->unmapped = false;
    t->gtime = 0;
    // Past the last refusal the request's seed takes the slot's RNG. A sampling
    // request takes the next place in one server-wide order (greedy takes none),
    // an unseeded one drawing from the server seed and that place: which slot
    // serves a request is timing, so a per-slot stream would not repeat under -s.
    if (s->smp.temp > 0.0f || (e->think_smp && e->think_temp > 0.0f)) {
        uint64_t place = atomic_fetch_add(&SV.sampled_requests, 1);
        s->smp.rng = q->seed_given ? sampler_seed_state(q->seed)
                                  : server_request_stream(SV.base_rng, place);
    } else if (q->seed_given) {
        s->smp.rng = sampler_seed_state(q->seed);
    }
    // R1.2.2: the sampler's state as generation starts is the receipt's seed
    t->gen_rng = s->smp.rng;
    g->raw_on = receipts_enabled();
    e->spec_governor_off = g->raw_on;
    // only a streamed chat-shaped turn with a history can repeat a call
    g->calls_on = q->stream && (api == API_CHAT || api == API_MESSAGES);
    g->close_at = -1;
    g->out_on = sched_generate_holds_turn(s);
    if (g->out_on) {
        stream_out_init(&g->wq, STREAM_OUT_CAP);
#ifdef RUNNER_TEST_TURN_GUARD
        // the cut, reached without filling the kernel's buffers
        const char *cap = getenv("RUNNER_TEST_STREAM_OUT_CAP");
        if (cap) {
            g->wq.cap = (size_t)atol(cap);
            stream_out_block_for_test(&g->wq, true);
        }
#endif
    }
    t->n_gen = sched_generate(s, logits, q->max_tokens, gen_collect, g, &t->gtime,
                               q->req_deadline);
    if (g->out_on) {
        // The turn is back: only this slot waits on the client from here. What
        // it has not taken is written now, however slowly it reads.
        g->out_on = false;
        if (!stream_out_drain(&g->wq, fd)) g->dead = true;
        stream_out_free(&g->wq);
        if (g->too_slow)
            fprintf(stderr, "[slot %d] %s: client cut off for being too slow "
                    "(%zu MiB behind a stream written under the device turn)\n",
                    s->id, g->id, STREAM_OUT_CAP >> 20);
    }
    prep->diag.wm_on = SV.wm_on;
    prep->diag.wm_marked = s->wm.marked;
    if (q->confirm_below > 0) {
        prep->diag.confirm_on = true;
        prep->diag.confirm_below = q->confirm_below;
        prep->diag.min_chosen_p = 1.0;
        prep->diag.min_margin = 1.0;
        prep->diag.nonfinite = e->cl_nonfinite;
        for (int i = 0; i < e->cl_count; i++) {
            const cl_rec *c = &e->cl_recs[i];
            int at = e->gen_start + c->pos;
            if (c->pos < 0 || at >= e->pos) continue;   // never emitted
            // A choice the grammar shaped: some probed candidate was illegal.
            // Inside free text (a string's content) every probed token is
            // legal and every step is a "decision"; those are the model's
            // wording, not a choice between the schema's branches, and a
            // confirmation that fired on them would fire on every turn.
            if (c->n_legal >= c->n_probed) continue;
            int32_t chosen = e->hist[at];
            int stored = c->n_legal < CL_MAX_ALT ? c->n_legal : CL_MAX_ALT;
            double p = -1, best_other = 0;
            for (int j = 0; j < stored; j++) {
                if (c->ids[j] == chosen) p = c->prob[j];
                else if (c->prob[j] > best_other) best_other = c->prob[j];
            }
            // a chosen token outside the stored alternatives had less than
            // every stored one, possibly far less: counted as 0, so the turn
            // asks for confirmation rather than guessing it was safe
            if (p < 0) p = 0;
            prep->diag.decisions++;
            if (!fp_finite_f64(p) || p < prep->diag.min_chosen_p) {
                prep->diag.min_chosen_p = p;
                prep->diag.min_margin = p - best_other;
                prep->diag.min_at = c->pos;
            }
        }
    }
    // The one place every surface's generation passes through, so /health's
    // and /metrics' cumulative counters see chat, completions, responses and
    // messages alike. The speculation counters are read only when this request
    // actually took the speculative walk (see work_record).
    work_record work = { .n_prompt = prep->n_prompt, .n_gen = t->n_gen,
                         .n_cached = t->keep, .gen_seconds = t->gtime };
    if (t->spec_used) {
        work.spec_rounds   = e->spec_st.rounds;
        work.spec_drafted  = e->spec_st.drafted;
        work.spec_accepted = e->spec_st.accepted;
    }
    server_record_work(&work);
    // R1.2.2: the receipt. What shaped the output is named now, while the
    // request's settings are installed; the record itself is written once the
    // turn's calls are known (a streamed turn's after its demultiplexer
    // finishes, a buffered turn's once they are mapped), and before any body
    // is built, so the body can name it.
    if (g->raw_on)
        turn_shape_of(shape, req, e, env, q->constrain, q->sch,
                      rs ? rs->think_mode : req_thinking_mode(req), t->reasoning_open,
                      q->stops, q->n_stops,
                      q->req_stops, q->n_req_stops, q->script_text);
    // R3.66: the exact-repeat count, from the same record of what shaped the
    // turn (its own copy when receipts are off), once the settings are installed
    if (repeat_count_on()) {
        turn_shape own = {0};
        const turn_shape *fs = shape;
        if (!g->raw_on) {
            turn_shape_of(&own, req, e, env, q->constrain, q->sch,
                          rs ? rs->think_mode : req_thinking_mode(req), t->reasoning_open,
                          q->stops, q->n_stops,
                          q->req_stops, q->n_req_stops, q->script_text);
            fs = &own;
        }
        // the prompt as the receipt reads it (e->hist): prep->toks is freed when
        // the prefill ends, before this turn generates
        repeat_count_note(s, e, q, e->hist, prep->n_prompt, fs->json.s, fs->json.n);
        free(own.json.s);
    }
}

// R1.2.2: the receipt. The record is written once the turn's calls are known
// (a streamed turn's after its demultiplexer finishes, a buffered turn's once
// they are mapped), and before any body is built, so the body can name it.
// Written at most once. It was a macro over eighteen of run_completion's
// locals, expanded at two places.
static void turn_receipt(turn_result *t) {
    slot_t *s = t->s;
    engine *e = t->e;
    int api = t->api;
    bool chat = t->chat;
    jv *req = t->req;
    const char *prompt = t->prompt;
    gen_ctx *g = t->g;
    const completion_req *q = t->q;
    completion_prep *prep = t->prep;
    client_stop *stop = t->stop;
    turn_shape *shape = t->shape;
    // a turn the device cut short is not the model's answer: no receipt, as
    // on the CLI (its output could never be replayed to these bytes)
    if (g->raw_on && e->m && e->m->mm_turn && !prep->diag.receipt_error)
        prep->diag.receipt_error = "multimodal vision turns are not recorded (receipts replay text tokens only)";
    if (g->raw_on && !g->dead && !e->fwd_failed && !t->receipt_file[0] && !prep->diag.receipt_error) {
        prep->diag.receipt_error = serve_receipt(
            s, e, g, prompt, api, chat, t->gen_rng, q->max_tokens, prep->n_prompt,
            t->n_gen, t->keep, prep->diag.prompt_reuse, t->spec_used, t->primed,
            !g->stopped && !e->hit_stop && !e->oom && !e->fwd_failed
                ? stop->cancelled ? "cancelled" : stop->timed_out ? "timeout"
                : stop->shut_down ? "shutdown" : NULL : NULL, shape,
            prep->diag.context_id, req, t->receipt_file, t->receipt_chain);
        if (!prep->diag.receipt_error) {
            prep->diag.receipt_file = t->receipt_file;
            prep->diag.receipt_chain = t->receipt_chain;
        }
    }
}

// Phase 4: the turn's last bytes. The splitter and the stop matcher give up
// what they held, the closure report is built from the finished document,
// a native protocol's demultiplexer finishes (and says whether the turn
// mapped), and a streamed turn's receipt is written.
static void turn_close(turn_result *t) {
    slot_t *s = t->s;
    engine *e = t->e;
    gen_ctx *g = t->g;
    const completion_req *q = t->q;
    completion_prep *prep = t->prep;
    // The socket probe and the streaming write path share g.dead. Whichever
    // learned the verdict first takes this same cleanup exit: no terminal
    // frame is owed to a peer already proven gone, and buffered responses must
    // not spend time building a body only to rediscover the failed socket.
    think_finish(&g->ts, gen_emit, g);
    stop_release(g);
    // The closure report reads the turn's document, so it is built once the
    // turn's last byte is in it. It used to be built, and the document freed,
    // before the final think_finish above: a partial tag the splitter still
    // held was then appended to the freed document, which allocated a new
    // buffer nothing released (one leak per such turn, found under ASan), and
    // the report was computed without those bytes (R6.68.20). A dead client
    // skips this; `done` frees the document on every path.
    prep->diag.closure_json = closure_json(g->out.s, g->out.n, g->close_at);
    // the first visible byte, from the moment the slot took the request
    // (a request the accept loop answered itself has no slot clock: 0)
    if (g->first_visible_t > 0 && s->req_t0 > 0)
        prep->diag.first_visible_s = g->first_visible_t - s->req_t0;
    // An envelope the demultiplexer cannot map is a GENERATION fault, not a
    // dead client: it is still reading and owed a terminal chunk.
    // tool_stream_finish returns -1 for exactly that; any other non-zero is a
    // sink refusing to write, which is the client going away.
    // Did the RUNNER end the turn rather than the model (a budget, a deadline,
    // the loop guard)? The finisher reads a still-open native call differently
    // on a cut turn (dropped, "length") and on one the model ended (a fault);
    // one test for the streamed and buffered paths.
    t->turn_cut = (!g->stopped && !e->hit_stop) || e->loop_stop;
    if (g->tsx_on) {
        int fin = tool_stream_finish_ex(&g->tsx, t->turn_cut);
        if (fin == -1)     t->unmapped = true;
        else if (fin != 0) g->dead = true;
    }
    if (q->stream) turn_receipt(t);
    // Anything still held for a multi-byte character the model never finished
    // goes out now rather than disappearing. It is genuinely truncated, so it
    // renders as U+FFFD — but silently dropping bytes would make the streamed
    // turn shorter than the buffered one, which is the invariant that matters.
    flush_text_delta(g, 0);
    flush_text_delta(g, 1);
}

// Phase 5: why the turn ended, as every surface reports it.
static void turn_reason(turn_result *t) {
    engine *e = t->e;
    gen_ctx *g = t->g;
    client_stop *stop = t->stop;
    // e->oom: generation hit an allocation failure — report it truthfully as
    // "error", never let it masquerade as a clean "stop". An unmappable
    // envelope is the same class of truth: the turn produced no answer anyone
    // can read, and reporting "stop" over an empty message would tell the
    // caller the model chose to say nothing.
    // e->fwd_failed: a forward failed on the device mid-turn. Its own finish,
    // so no surface names it out of memory or tells the client to retry an
    // instance that computes no more rows; the wire value is "error"
    t->finish = e->fwd_failed ? "device_error"
                       : e->oom ? "error"
                       : e->constraint_fault[0] ? "constraint_error"
                       : g->too_slow ? "client_too_slow"
                       : t->unmapped ? "envelope_error"
                       // the reasoning cap is the reason only while it left
                       // the payload unfinished: a document the model went on
                       // to complete is a finished turn (and a finished tool
                       // call), not one to discard as truncated
                       : e->prelude_exhausted && !engine_constraint_complete(e)
                           ? "reasoning_limit"
                       : e->loop_stop ? "loop"
                       : g->stopped || e->hit_stop ? "stop" : "length";
    // The reasoning cap fired and the model then completed the payload: the
    // wire says the turn finished, and the cap stays recoverable as
    // finish_detail, where it has lived since the wire value became "length".
    t->cut_detail = e->prelude_exhausted && strcmp(t->finish, "reasoning_limit")
                           ? "reasoning_limit" : NULL;
    // the server's drain cut the turn: the wire still says "length" (the turn
    // was cut, the text is usable), and finish_detail says by what
    if (stop->shut_down && !g->stopped && !e->hit_stop && !e->oom && !e->fwd_failed)
        t->cut_detail = "shutdown";
    // and a cancel (R10.12.3.2): the same cut, named for what made it
    if (stop->cancelled && !g->stopped && !e->hit_stop && !e->oom && !e->fwd_failed)
        t->cut_detail = "cancelled";
    // a parse-only qwen3_xml call closed by the next call's opener (R2.10):
    // the calls stand, and the detail says the framing was tolerated
    if (!t->cut_detail && g->tsx_on && g->tsx.implicit_close)
        t->cut_detail = "tool_call_implicit_close";
    // a streamed call reports the same terminal reason a buffered one does.
    // Only a CLEANLY FINISHED document may claim "tool_calls": a budget
    // truncation still parses (the closer guarantees that) but the envelope
    // must keep saying "length", or the caller executes a half-generated
    // call as if it were complete — finding A of the 2026-08-11 external
    // evaluation, which found the Responses incomplete path dead whenever a
    // tool call was present.
    if (g->tsx_on && tool_stream_called(&g->tsx) && !strcmp(t->finish, "stop"))
        t->finish = "tool_calls";

}

// Phase 6: the response. A streamed turn gets its terminal events; a
// buffered one has its calls mapped (which may settle the finish), its
// receipt written, and its body built, one framer per surface.
static void turn_respond(turn_result *t) {
    slot_t *s = t->s;
    int api = t->api;
    bool chat = t->chat;
    jv *req = t->req;
    const tool_envelope *env = t->env;
    gen_ctx *g = t->g;
    const completion_req *q = t->q;
    // The turn as every surface reports it: the generation above produced
    // it, and one framer per surface renders it in that surface's dialect.
    if (q->stream && api == API_RESPONSES)
        respond_stream_responses(t);
    else if (q->stream && api == API_MESSAGES && generation_faulted(t->finish))
        respond_stream_messages_fault(t);
    else if (q->stream && api == API_MESSAGES)
        respond_stream_messages(t);
    else if (q->stream)
        respond_stream_openai(t);
    else {
        sbuf tc = {0};
        int n_tc = 0;
        const tool_envelope *buf_env = env ? env
            : (chat && s->tmpl == TMPL_INKLING2 && !q->schema && !q->json_mode)
            ? &INKLING_PLAIN_ENV
            : (chat && s->tmpl == TMPL_MUSE15 && !q->schema && !q->json_mode)
            ? &MUSE15_PLAIN_ENV : NULL;
        if (buf_env) {
            bool fault = false;
            n_tc = envelope_map_buffered(buf_env, g, &tc, t->turn_cut,
                                         t->demux_opener, &fault);
            if (env && n_tc >= 1 && !strcmp(t->finish, "stop")) t->finish = "tool_calls";
            // The document was dropped, so the turn has no answer to report.
            // Saying "stop" over the resulting empty content would claim the
            // model chose to say nothing; the streamed path names the same
            // fault the same way.
            if (n_tc < 0) { n_tc = 0; t->finish = "envelope_error"; }
            // a parse-only fault keeps what was valid and says what went wrong
            if (fault) t->finish = "envelope_error";
            if (g->tool_implicit && !t->cut_detail) t->cut_detail = "tool_call_implicit_close";
        } else if (chat) {
            if (is_muse(s->tmpl) && q->schema)
                muse_user_payload_strip(&g->out);
            n_tc = tool_calls_parse_for(s->tmpl, &g->out, &tc);
            if (n_tc) {
                if (!strcmp(t->finish, "stop")) t->finish = "tool_calls";
                g->out.n = 0; // OpenAI convention: no content alongside
                             // tool_calls (whatever followed was the model
                             // faking a result)
            }
        }
        if (chat && n_tc > 0) {
            // R4.12.19: reported by every body below, from the one mapping
            jv *em = tool_calls_array(&tc, n_tc);
            g->repeat_json = repeated_calls_json(req, api, em);
            // R1.1.2: and recorded in the receipt from the same mapping
            for (int i = 0; g->raw_on && em && i < em->n; i++) {
                jv *f = jv_get(em->items[i], "function");
                const char *nm = jv_str(jv_get(f, "name"), "");
                const char *args = jv_str(jv_get(f, "arguments"), "");
                sb_lit(&g->calls, g->n_calls ? ",{\"name\":\"" : "{\"name\":\"");
                sb_esc(&g->calls, nm, strlen(nm));
                sb_lit(&g->calls, "\",\"arguments\":\"");
                sb_esc(&g->calls, args, strlen(args));
                sb_lit(&g->calls, "\"}");
                g->n_calls++;
            }
            jv_free(em);
        }
        turn_receipt(t);
        if (api == API_MESSAGES) respond_buffered_messages(t, &tc, n_tc);
        else if (api == API_RESPONSES) respond_buffered_responses(t, &tc, n_tc);
        else respond_buffered_openai(t, &tc, n_tc);
    }
}

// The end of every turn that generated, a dead client's included: what the
// phases allocated is released, and the slot's log line is written.
static void turn_log(turn_result *t) {
    slot_t *s = t->s;
    engine *e = t->e;
    model_t *m = t->s->m;
    gen_ctx *g = t->g;
    const completion_req *q = t->q;
    completion_prep *prep = t->prep;
    turn_shape *shape = t->shape;
    free(shape->json.s);
    free(prep->diag.closure_json);
    // A paging note only when there was paging: a per-request "0 page-ins" is
    // noise, but after eviction this line alone says the time went to the disk.
    // With every weight on a discrete device it says only what it knows, and the
    // OS's video memory budget rides along where it has one.
    uint64_t faults = plat_major_faults() - t->faults_at_start;
    char paging[192];
    paging[0] = '\0';
    if (model_paging_note_wanted(faults, prep->n_prompt + t->n_gen)) {
        model_vidmem vm = {0};
        vm.known = gpu_os_vidmem(m, &vm.budget, &vm.usage, &vm.nonlocal);
        model_paging_note(paging, sizeof(paging), faults, prep->n_prompt + t->n_gen,
                          model_weights_on_device(m), &vm);
    }
    fprintf(stderr, "[slot %d] %s: %d prompt (%d cached) + %d gen tok (%.1f tok/s)%s%s%s\n",
            s->id, g->id, prep->n_prompt, t->keep, t->n_gen,
            t->n_gen / (t->gtime > 0 ? t->gtime : 1e-9),
            q->schema ? " [schema]" : e->json_mode ? " [json]" : t->spec_used ? " [spec]" : "",
            // "[client gone]" is an accusation, and it used to be made about a
            // client that never left: an unmappable envelope set the same flag.
            // The two are named apart so a log line means what it says.
            g->dead ? " [client gone]"
                   : g->too_slow ? " [client too slow]"
                   : t->unmapped ? " [envelope unmapped]" : "", paging);
    completion_cleanup(e, q->schema, g);
}

void run_completion(slot_t *s, sock_t fd, const char *prompt, int api,
                           jv *req, const tool_envelope *env,
                           const render_state *rs) {
    bool chat = api != API_TEXT; // chat-shaped: thinking channels, tools
    engine *e = &s->e;
    // Where generation starts is the renderer's report (template.h,
    // render_state): the prompt it wrote leaves the model inside a reasoning
    // segment, or it does not. It used to be reconstructed here from the
    // family, the request's enable_thinking and two prompt-suffix probes --
    // a second copy of the renderer's decision that missed every other
    // spelling of the mode (Messages' `thinking` object rendered one start
    // and split from another). A raw prompt has no report and no split.
    bool reasoning_open = chat && rs && rs->reasoning_open;
    // Major faults are page-ins that went to disk, so the delta across a
    // request IS the paging stall rather than an inference from wall-clock: a
    // slow request that took no major faults was slow for some other reason.
    // Without this, a machine whose weights have been evicted reports a
    // cheerful tok/s while a five-token reply takes a minute.
    uint64_t faults_at_start = plat_major_faults();
    // Allocated here rather than beside the response struct, so the start line
    // below and the completion line share one name.
    char req_id[48];
    request_id(req_id, sizeof(req_id),
               api == API_RESPONSES ? "resp_" : api == API_MESSAGES ? "msg_"
                                    : api == API_CHAT ? "chatcmpl-" : "cmpl-");
    // R10.12.3.2: named before any work, so a cancel can find it from here on
    if (!server_request_begin(s, req_id)) {
        send_error_detail(fd, 409, "another active request has this X-Request-Id",
                          "X-Request-Id", "duplicate_request_id");
        return;
    }

    completion_req q;
    if (!completion_read(s, fd, api, req, env, chat, chat ? rs : NULL, &q))
        return;
    completion_apply(s, &q, prompt, chat, env);

    completion_prep prep;
    if (!completion_prepare(s, fd, prompt, api, req, env, chat,
                            chat && rs ? rs->gen_at : 0, chat && rs ? rs->pre_at : 0,
                            chat && rs && rs->pre_sys, &q, &prep)) return;

    gen_ctx g = { .out = {0}, .fd = fd, .stream = q.stream, .api = api,
                  .omit_reasoning = prep.omit_reasoning,
                  .stop_strs = q.stops, .n_stop = q.n_stops, .eng = e,
                  .created = (long)time(NULL),
                  .m15_ns_tools = api == API_RESPONSES && s->tmpl == TMPL_MUSE15 ? jv_get(req, "tools") : NULL };
    client_stop stop = { .fd = fd, .dead = &g.dead,
                         .deadline = q.req_deadline, .cancel = &s->rq_cancel };
    snprintf(g.id, sizeof(g.id), "%s", req_id);
    turn_shape shape = {0};
    turn_result t = {
        .s = s, .e = e, .fd = fd, .api = api, .chat = chat, .req = req,
        .prompt = prompt, .q = &q, .prep = &prep, .g = &g, .shape = &shape,
        .env = env, .rs = rs, .stop = &stop, .reasoning_open = reasoning_open,
        .faults_at_start = faults_at_start,
    };
    // The phases, in order, over that one context. A phase that answered the
    // request itself (a refusal, a client already gone) ends the turn.
    float *logits = turn_prefill(&t);
    if (!logits) return;
    if (!turn_open(&t)) return;
    turn_generate(&t, logits);
    if (!g.dead && s->wake_ready && SV.n_reg == 0 && SV.n_slots > 1) {
        pthread_mutex_lock(&SV.q.mu);
        if (!SV.q.shutdown) s->finishing = true;
        pthread_mutex_unlock(&SV.q.mu);
    }
    // The socket probe and the streaming write path share g.dead: no
    // terminal frame is owed to a peer already proven gone, and a buffered
    // response must not build a body only to rediscover the failed socket.
    if (!g.dead) {
        turn_close(&t);
        turn_reason(&t);
        turn_respond(&t);
    }
    turn_log(&t);
    // R3.62: after the client has its answer, a preamble this request
    // prefilled cold is written for the next process, from the rows the slot
    // still holds.
    if (prep.preamble && !prep.pre_loaded && t.keep < prep.preamble &&
        e->pos >= prep.preamble)
        kvsnap_auto_save(e, prep.pre_name, prep.preamble);
}
