// Generation engine shared by the CLI and the server: prompt feeding,
// stop-token handling, optional JSON-constrained sampling.
#include "engine.h"
#include "dflash.h"
#include "inkling2_model.h"
#include "kimi_model.h"
#include "micro_sched.h"   // R3.72: a tiled turn's decode schedule
#include "fpclass.h"   // cl_capture: a probed row that is not finite
#include "compat.h"


#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "pmath.h"
#include "pm_order.h"   // PM_IN_ORDER: sums a portable build keeps in order (R6.86)

double now_s(void) { return plat_now(); }

enum { CP_PROBE, CP_THINK, CP_AFTER_THINK, CP_OUTPUT };

// everything that decides what this engine's KV bytes mean; see the shared
// prefix cache below, which is the only thing that consumes it
static uint64_t model_identity(const model_t *m, const tokenizer *tok, bool prior);
// the constrained document recorded for engine_constraint_truncate; defined
// with the rest of the constraint layer
static void cdoc_release(engine *e);
static void mask_memo_free(engine *e);

static void constraint_reset(engine *e) {
    e->constraint_phase = !e->constraint_includes_prelude &&
                          e->m && e->m->think_open && e->m->think_close
                            ? CP_PROBE : CP_OUTPUT;
    e->constraint_tag_possible = e->constraint_phase == CP_PROBE;
    e->constraint_payload_dead = false;
    e->constraint_saw_think = false;
    e->constraint_tag_match = 0;
    e->constraint_close_match = 0;
}

_Static_assert(sizeof(((sampler *)0)->no_penalty) / sizeof(int32_t) >= TOK_STOP_MAX,
               "the repeat-penalty exemption holds the whole stop set");

// What an engine allocates for itself: the token history and the constraint
// document buffer. One release, called by every teardown (the CLI's, the
// server's slots) and by engine_init on a re-init, so a buffer added to the
// engine is freed everywhere by adding it here. The teardowns freed the
// history by hand and not the document buffer, which a run that ended
// inside or after a constrained document then left allocated (R6.68.38).
void engine_release(engine *e) {
    if (!e) return;
    free(e->hist);
    free(e->cdoc);
    mask_memo_free(e);
    e->hist = NULL;
    e->cdoc = NULL;
    e->cdoc_n = e->cdoc_cap = 0;
}

bool engine_init(engine *e, model_t *m, tokenizer *tok, sampler *smp) {
    engine_release(e); // slot engines are re-inited on model swap; e must be zeroed
    memset(e, 0, sizeof(*e));
    e->cdoc_rec = true;
    e->dsnap = -1;
    e->scored_from = INT_MAX;
    e->m = m;
    e->draft_conf_min = m ? m->draft_conf_min : 0.0f;
    e->tok = tok;
    e->smp = smp;
    e->think_start_id = -1;
    e->think_end_id = -1;
    e->pending_pos = -1;
    e->n_stop = tok_stop_ids(tok, m->arch, e->stop_ids,
                             (int)(sizeof(e->stop_ids) / sizeof(*e->stop_ids)));
    engine_bind_think_tokens(e);
    // A stop token is not repetition: penalising one the model generated can
    // leave it unable to end its turn at all. (The window holds generated
    // tokens only; the prompt no longer seeds it, see the note in engine_feed.)
    if (smp) {
        smp->n_no_penalty = 0;
        for (int i = 0; i < e->n_stop &&
             smp->n_no_penalty < (int)(sizeof(smp->no_penalty) / sizeof(*smp->no_penalty));
             i++)
            smp->no_penalty[smp->n_no_penalty++] = e->stop_ids[i];
    }
    jsonv_init(&e->jv);
    constraint_reset(e);
    // grammar fast-forward is opt-in (RUNNER_GRAMMAR_FF=1/on, parsed strictly)
    // and needs the batched verify path: byte-identical output, but slower on
    // real subword vocabularies, where a rejected round's batched forward costs
    // more than the accepted ones save. Recurrent targets are safe: a partly
    // accepted round restores the fold snapshot and re-folds the accepted prefix.
    const char *ff = getenv("RUNNER_GRAMMAR_FF");
    e->gram_ff = model_spec_verify_ok(m) &&
                 ff && (!strcmp(ff, "1") || !strcmp(ff, "on"));
    e->hist = malloc(sizeof(int32_t) * m->n_ctx);
    if (!e->hist) return false;   // no history buffer: the engine is unusable
    e->model_key = model_identity(m, tok, false);
    e->model_key_prior = m->rec_slot ? model_identity(m, tok, true) : e->model_key;
    return true;
}

static int control_id(engine *e, const char *spelling) {
    int id = spelling ? tok_find(e->tok, spelling) : -1;
    return id >= 0 && tok_is_control(e->tok, id) ? id : -1;
}

void engine_spell_control(engine *e, const char *spelling) {
    int id = control_id(e, spelling);
    if (id < 0 || e->n_spell >= (int)(sizeof e->spell_ids / sizeof *e->spell_ids)) return;
    for (int i = 0; i < e->n_spell; i++)
        if (e->spell_ids[i] == id) return;
    e->spell_ids[e->n_spell++] = id;
}

void engine_bind_think_tokens(engine *e) {
    if (!e || !e->tok || !e->m) return;
    e->think_start_id = -1;
    e->think_end_id = -1;
    e->think_close_control = control_id(e, e->m->think_close);
    if (e->m->ad && e->m->ad->id == ARCH_MUSE_GLIMMER)
        e->think_end_id = tok_find(e->tok, "<|eom|>");
    if (e->think_end_id < 0 && e->m->think_open && e->m->think_close &&
        !strcmp(e->m->think_close, "<|end_message|>")) {
        e->think_start_id = control_id(e, e->m->think_open);
        e->think_end_id = e->think_close_control;
    }
}

void engine_request_defaults(engine *e) {
    engine_set_stop(e, NULL, NULL);
    engine_set_request_stops(e, NULL, 0);
    e->schema = NULL;
    e->json_mode = false;
    e->ignore_eos = false;
    e->render_special = false;
    e->n_spell = 0;
    e->spell_think = false;
    e->emit_think_prelude = false;
    e->constraint_includes_prelude = false;
    e->think_budget = 0;
    e->think_msg_n = 0;
    e->think_smp = false;
    e->loop_guard = false;
    e->loop_all = false;
    if (e->smp) {
        free((void *)e->smp->script);
        e->smp->script = NULL;
        e->smp->script_n = e->smp->script_at = 0;
        e->smp->script_fault = false;
    }
}

void engine_reset(engine *e) {
    engine_fault_clear(e);
    e->pos = 0;
    e->scored_from = INT_MAX;
    e->rows_route = 0;
    e->hit_stop = false; e->stop_id = -1;
    e->rewind_how = REWIND_NONE;
    model_rope_for_len(e->m, 0);       // R4.40: a fresh sequence starts on the short set
    model_recurrent_mark_drop(e->m);   // a fresh sequence: the mark was over the old one
    model_kv_host_wrote(e->m, 0);      // S2: discard/unpoison any lagging device KV rows and clear sync fault
    sampler_reset(e->smp);
    jsonv_init(&e->jv);
    if (e->schema) sval_init(&e->sv, e->schema);
    constraint_reset(e);
    cdoc_release(e);
    e->dpos = 0;
    e->dsnap = -1;
    if (e->dm && e->dm->dflash) dflash_reset(e->dm->dflash);
    if (e->mtp_on) model_mtp_reset(e->m, 0);
}

// Where a PROMPT leaves the reasoning state, for every consumer of it.
// A chat request that primes the reasoning turn calls engine_think_started; a
// raw completion has no such signal, and a prompt can end inside the turn
// (`... to=self<|message|>`): without this the budget waits for a next open
// that never comes. The last marker wins: an open after the last close means
// the prompt ends inside reasoning. Text only: a control token spells no bytes.
void engine_think_prime(engine *e, const char *prompt) {
    // Every consumer of think_on primes from the prompt, not just the
    // budget: the reasoning sampler and the loop guard both need to know
    // that a raw completion resumed an open reasoning turn. Gating this on
    // the budget left the loop guard watching a channel it believed closed.
    if (!e || !prompt) return;
    if (e->think_budget <= 0 && !e->think_smp && !e->loop_guard) return;
    if (!e->m || !e->m->think_open || !e->m->think_close) return;
    const char *last_open = NULL, *last_close = NULL;
    for (const char *q = prompt; (q = strstr(q, e->m->think_open)); q++)
        last_open = q;
    for (const char *q = prompt; (q = strstr(q, e->m->think_close)); q++)
        last_close = q;
    if (last_open && (!last_close || last_open > last_close)) {
        e->think_on = true;
        e->think_open_match = e->think_close_match = 0;
    }
}

void engine_think_started(engine *e) {
    if (!e || !e->m || !e->m->think_close) return;
    // the prompt primed the reasoning turn, so the budget is already counting
    e->think_on = true;
    e->think_open_match = e->think_close_match = 0;
    e->constraint_phase = CP_THINK;
    e->constraint_tag_possible = false;
    e->constraint_tag_match = 0;
    e->constraint_close_match = 0;
}

// Rewind the DRAFT model's position. An attention-KV draft takes the cheap
// clamp: its rows are position-addressable and the catch-up refeeds
// hist[dpos..pos). A recurrent draft's fold is not sliceable back to `target`,
// so it returns to the snapshot each round takes right after its catch-up
// (dsnap): the next catch-up refeeds at most draft_k + 1 tokens. Position 0
// is the fallback when the snapshot is past `target` or the backend cannot
// restore it; model_forward_batch's pos==0 reset rebuilds the fold.
static void dpos_rewind(engine *e, int target) {
    if (e->dm && e->dm->dflash) {
        dflash_rewind(e->dm->dflash, target);
        if (e->dpos > target) e->dpos = target;
        return;
    }
    if (e->dpos <= target) return;
    if (!e->dm || !model_has_recurrent(e->dm)) { e->dpos = target; return; }
    if (e->dsnap >= 0 && e->dsnap <= target && model_recurrent_restore(e->dm, e->dsnap))
        e->dpos = e->dsnap;
    else {
        e->dpos = 0;
        e->dsnap = -1;
    }
}

// Recurrent-fold rollback for a partly accepted speculative round. The verify
// advanced the target's fold through all `nd` drafts and only `acc` were
// accepted; the fold is not sliceable, so restore the round-start snapshot and
// re-fold the accepted prefix (its KV rows are rewritten with identical
// bytes). Without a snapshot, rebuild from position 0 out of e->hist: the fold
// is never left desynced from e->pos.
static void spec_fold_sync(engine *e, const int32_t *d, int acc, int nd,
                           int round_pos) {
    model_t *m = e->m;
    if (nd > 1 && m->ink2 && model_inkling2_verify_enabled(m)) {
        if (!model_inkling2_verify_commit(m, acc)) e->fwd_failed = true;
        return;
    }
    if (nd <= 0 || acc >= nd || !model_has_recurrent(m)) return;
    // a backend with per-row checkpoints restores the fold after the last
    // kept row outright: `acc` rows are kept (row 0 the pending token, then
    // the accepted drafts), so the state after row acc-1
    if (acc >= 1 && model_recurrent_restore_row(m, acc - 1)) return;
    if (model_recurrent_restore(m, round_pos)) {
        // the kept rows again, as the verify computed them: the solo steps'
        // arithmetic, so the fold is the plain path's
        if (acc > 0) model_forward_refold(m, d, acc, round_pos);
        return;
    }
    model_recurrent_reset(m);
    for (int p = 0; p < round_pos + acc; p += m->n_batch) {
        int c = round_pos + acc - p;
        if (c > m->n_batch) c = m->n_batch;
        model_forward_batch(m, e->hist + p, c, p, false);
    }
}

// Site 2 of 2 for the flat-row assumption (model.h, model_kv_byte_off): a kept
// prefix of `keep` tokens is assumed to still sit at rows [0, keep) of every
// layer. Under a layout where a layer recycles rows, "keep" is not a rewind.
static uint64_t fnv1a_toks(const int32_t *toks, int n) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < n; i++) {
        h ^= (uint64_t)(uint32_t)toks[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void engine_refresh_identity(engine *e) {
    e->model_key = model_identity(e->m, e->tok, false);
    e->model_key_prior = e->m->rec_slot ? model_identity(e->m, e->tok, true) : e->model_key;
}

const char *engine_rewind_how_name(int how) {
    switch (how) {
    case REWIND_EXTENDED:  return "extended";
    case REWIND_KV:        return "kv";
    case REWIND_SNAPSHOT:  return "snapshot";
    case REWIND_MARK:      return "turn_mark";
    case REWIND_ANCHOR:    return "turn_anchor";
    case REWIND_RECURRENT: return "recurrent_reset";
    case REWIND_RING:      return "ring_reset";
    case REWIND_MISMATCH:  return "mismatch";
    case REWIND_ROPE:      return "rope_set";
    case REWIND_FORK:      return "prefix_cache";
    case REWIND_PREAMBLE:  return "preamble_snapshot";
    case REWIND_SCORED:    return "scored_rows";
    default:               return "none";
    }
}

static bool mark_here(engine *e, bool anchor) {
    if (!e || !e->hist || !model_has_recurrent(e->m)) return false;
    uint64_t h = fnv1a_toks(e->hist, e->pos);
    // A slot that just resumed from its mark holds exactly the mark's fold:
    // re-taking it would copy the same bytes (over PCIe, on CUDA).
    if (!(model_recurrent_mark_pos(e->m) == e->pos && e->mark_hash == h)) {
        if (!model_recurrent_mark(e->m, e->pos)) return false;
        e->mark_hash = h;
    }
    e->mark_anchor = anchor;
    return true;
}

bool engine_mark_turn(engine *e) { return mark_here(e, false); }
bool engine_mark_anchor(engine *e) { return mark_here(e, true); }

static int rewind_to(engine *e, const int32_t *toks, int n, int cap) {
    int keep = 0;
    if (e->hist)
        while (keep < e->pos && keep < n - 1 && e->hist[keep] == toks[keep])
            keep++; // n - 1: always feed at least one token to get logits
    int how = keep == e->pos ? (keep ? REWIND_EXTENDED : REWIND_NONE)
            : keep ? REWIND_KV : REWIND_MISMATCH;
    // R3.60: rows from a scoring feed are the decode route's, not a prompt's
    // prefill pass: a normal request keeps the slot's rows only below them
    if (keep > cap) { keep = cap; how = REWIND_SCORED; }
    int agree = keep, mark_before = model_recurrent_mark_pos(e->m);
    // Recurrent layers hold a fold over [0, e->pos), not a per-position prefix,
    // so keeping KV rows [0, keep) does not put the recurrent state at `keep`.
    // On an actual rewind (keep < e->pos): an exact snapshot at `keep` restores
    // the fold in a memcpy; failing that, the turn mark, where the kept run
    // reaches it, resumes from the mark; otherwise recompute from 0 and let
    // the refeed rebuild the state and the KV. keep == e->pos is a pure
    // extension.
    // A ring recycles rows: "keep the first `keep` rows" holds only while the
    // ring still has every row position `keep` reads (model_kv_ring_resumes,
    // docs/kv-ring.md); otherwise recompute from 0.
    if (keep < e->pos && !model_kv_ring_resumes(e->m, keep)) { keep = 0; how = REWIND_RING; }
    // R4.40, phi3 LongRoPE: a prompt rotates with the factor set its length
    // takes (short up to the model's original context, long past it), from
    // its first token. Rows made with the other set are no prefix of it.
    if (model_rope_for_len(e->m, n) && e->pos > 0) { keep = 0; how = REWIND_ROPE; }
    if (model_has_recurrent(e->m) && keep < e->pos) {
        int mark = model_recurrent_mark_pos(e->m);
        if (model_recurrent_restore(e->m, keep)) {
            how = REWIND_SNAPSHOT;
        } else if (mark > 0 && mark <= keep &&
                   fnv1a_toks(toks, mark) == e->mark_hash &&
                   model_recurrent_restore_mark(e->m)) {
            // The turn mark: the fold as of the prompt boundary of the request
            // this slot served last. The kept run reaches it (the new prompt
            // replays that prompt verbatim), so resume there and re-feed the
            // agreeing tail beyond it along with the new tokens: the fold is
            // not sliceable, only restorable where it was taken.
            keep = mark;
            how = e->mark_anchor ? REWIND_ANCHOR : REWIND_MARK;
        } else {
            model_recurrent_reset(e->m);   // drops the mark: hist[0,mark) is about to change
            if (keep) how = REWIND_RECURRENT;   // a mismatch at token 0 stays one
            keep = 0;
        }
    }
    // A mark past the kept run is over tokens the slot is about to overwrite.
    if (model_recurrent_mark_pos(e->m) > keep) model_recurrent_mark_drop(e->m);
    e->rewind_how = how;
    // RUNNER_REWIND_TRACE=1: where the new prompt left the slot's history,
    // and what that cost. A "0 cached" a client cannot explain is almost
    // always a template re-rendering an earlier turn differently (a think
    // block, a re-serialised call), and this says at which token.
    static _Atomic int trace = -1;
    if (trace < 0) trace = getenv("RUNNER_REWIND_TRACE") ? 1 : 0;
    if (trace) {
        fprintf(stderr, "rewind: history %d, prompt %d, agree %d, mark %d -> "
                "keep %d (%s)", e->pos, n, agree, mark_before, keep,
                engine_rewind_how_name(how));
        if (agree < e->pos && agree < n) {
            fprintf(stderr, "; diverges at %d:", agree);
            for (int i = agree > 3 ? agree - 3 : 0; i < agree + 3; i++) {
                int32_t h = i < e->pos && e->hist ? e->hist[i] : -1;
                int32_t p = i < n ? toks[i] : -1;
                fprintf(stderr, " [%d] %d %s%s%s / %d %s%s%s", i,
                        h, h >= 0 ? "'" : "", h >= 0 && e->tok ? tok_raw(e->tok, h) : "",
                        h >= 0 ? "'" : "",
                        p, p >= 0 ? "'" : "", p >= 0 && e->tok ? tok_raw(e->tok, p) : "",
                        p >= 0 ? "'" : "");
            }
        }
        fputc('\n', stderr);
    }
    // the head's KV rows [0, keep) stay valid (position-addressed); only
    // the pending hidden is lost, see model_mtp_reset
    if (e->mtp_on && keep < e->pos) model_mtp_reset(e->m, keep);
    e->pos = keep;
    // the scored rows are gone once the slot keeps none of them
    if (keep <= e->scored_from) e->scored_from = INT_MAX;
    // the draft's KV beyond the kept prefix was computed from the previous
    // request's tokens; the catch-up loop re-feeds hist[dpos..pos)
    dpos_rewind(e, keep);
    e->hit_stop = false; e->stop_id = -1;
    sampler_reset(e->smp);   // the kept prefix is prompt: it does not seed the penalty window
    jsonv_init(&e->jv);
    if (e->schema) sval_init(&e->sv, e->schema);
    constraint_reset(e);
    cdoc_release(e);
    return keep;
}

int engine_rewind(engine *e, const int32_t *toks, int n) {
    return rewind_to(e, toks, n, INT_MAX);
}

int engine_rewind_prompt(engine *e, const int32_t *toks, int n) {
    // rows of another route than this engine's now are kept for no request
    int cap = e->pos > 0 && e->rows_route != engine_prompt_route(e) ? 0 : e->scored_from;
    return rewind_to(e, toks, n, cap);
}

// R3.60: whether a prompt fed here is a prefill pass (the tile at every width,
// width-invariant from -b 2) rather than the decode route: a CPU-only run at
// -b 2 and up. engine_feed takes its route from this, and engine_prompt_route
// names it, so the two cannot disagree.
bool engine_prompt_prefill(const engine *e) {
    return model_batch_is_prefill(e->m);
}

// R3.60: the route identity of the rows this engine writes now: the receipt's
// route record of the model (model_route_hash: backend and device, layer
// split, host experts, KV, build, codegen, the CPU's activation, the switches
// set) and the prompt pass. On the CPU, -b 2 and up are one pass and -b 1 the
// decode route; a device's batch kernels make no width claim, so its width is
// part of the route. Rows persisted under one identity are never read under
// another: the store's keys, the automatic snapshot's name, a session image
// and a slot's own rows (rows_route) carry it. The model key never keyed GPU
// presence or the switches; this does.
uint64_t engine_prompt_route(const engine *e) {
    uint64_t pass = engine_prompt_prefill(e) ? 0x70726566696c6cull               // "prefill"
                  : e->m->gpu ? 0x6770752d62000000ull ^ (uint64_t)e->m->n_batch   // "gpu-b" and the width
                  : 0x736f6c6full;                                                // "solo"
    uint64_t h = (model_route_hash(e->m) ^ pass) * 0x100000001b3ull;
    return h ? h : 1;
}

int engine_affinity_score(const engine *e, const int32_t *toks, int n, uint64_t want_route) {
    if (!e || !e->m || !e->hist || e->pos <= 0 || !toks || n < 2) return 0;
    if (e->m->mm_turn) return 0;
    if (want_route && e->rows_route != want_route) return 0;
    if (model_rope_wants_long(e->m, n) != e->m->rope_long) return 0;
    int cap = e->scored_from;
    int lim = e->pos < cap ? e->pos : cap;
    if (n - 1 < lim) lim = n - 1;
    int keep = 0;
    while (keep < lim && e->hist[keep] == toks[keep]) keep++;
    if (keep <= 0) return 0;
    if (keep < e->pos && !model_kv_ring_resumes(e->m, keep)) return 0;
    if (model_has_recurrent(e->m) && keep < e->pos) {
        if (e->m->ssm_snap_pos >= 0 && e->m->ssm_snap_pos == keep)
            return keep;
        int mark = model_recurrent_mark_pos(e->m);
        if (mark > 0 && mark <= keep && fnv1a_toks(toks, mark) == e->mark_hash)
            return mark;
        return 0;
    }
    return keep;
}

// A slot's rows are of the route that wrote them: rows of another route (a
// device that fell back to the CPU, gpu_disable) serve no later request.
static uint64_t stamp_rows(engine *e) {
    uint64_t r = engine_prompt_route(e);
    if (e->pos > 0 && e->rows_route != r) e->scored_from = 0;
    e->rows_route = r;
    return r;
}

// after a feed: a route that changed during it (a device's fallback) left
// rows of no one route, which serve no later request and are never published,
// pinned or exported
static void unstamp_if_moved(engine *e, uint64_t before) {
    uint64_t now = engine_prompt_route(e);
    if (now == before) return;
    e->scored_from = 0;
    e->rows_route = now;
}

void engine_mark_scored(engine *e, int pos) {
    if (pos >= 0 && pos < e->scored_from) e->scored_from = pos;
}

// ==================================================== shared KV prefix cache
// Correctness rests on two facts and one hazard.
//   Fact 1: attention is causal, so KV row i depends on tokens [0, i] only.
//   Any prefix of a snapshot is itself a valid snapshot, so one stored prompt
//   serves every later prompt sharing a leading run of tokens with it.
//   Fact 2: the host kcache/vcache is the authoritative copy on every
//   backend (CUDA's mirror uploads what it lacks; Metal's buffer is the host
//   cache), so a snapshot is a memcpy both ways, and the install tells the
//   mirror its rows changed (model_kv_host_wrote).
//   On CUDA a prefill on a fully resident dense f32/f16 cache may defer its
//   copy-back (R18.12.2), so the newest rows can be on the device only until
//   model_kv_sync_host; pfx_save syncs first, and model_kv_host_wrote's caller
//   has written the rows it names (R18.12.2.1).
//   Hazard: a fork that does not match the new prompt's true prefix answers
//   plausibly from another request's context. So candidates keep their whole
//   token vector and are compared element by element; hashing covers only
//   what is not tokens (weights, geometry, tokenizer, cache element type),
//   where a miss costs a prefill, never a wrong answer.

static uint64_t h64(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001B3ull; }
    return h;
}
static uint64_t h64s(uint64_t h, const char *s) {
    return s ? h64(h, s, strlen(s) + 1) : h64(h, "\xff", 1);
}
static uint64_t h64i(uint64_t h, long long v) { return h64(h, &v, sizeof v); }
static uint64_t h64f(uint64_t h, double v) { return h64(h, &v, sizeof v); }

// A prefix key covers everything that changes the tokens or the cache bytes,
// not just the prompt text: it digests the tokenizer that was actually built
// (every vocabulary string, score and token type, the split rule and the
// BOS/space flags), so a tokenizer that behaves differently keys differently
// whatever the metadata said.
// Weight bytes are represented by the load-time file identity, which keeps
// admission O(prompt) and still tells a model replaced in place at the same
// path; the small tensor samples are the fallback where stat gives none.
static uint64_t model_identity(const model_t *m, const tokenizer *tok, bool prior) {
    uint64_t h = 0xCBF29CE484222325ull;
    // The identity's version. It names the adapter (a prefix computed under one
    // adapter must never serve another) and the file, not how its path was
    // spelled: the stat-backed identity (inode, size, timestamps, content
    // samples), or the resolved path where stat gives none. A bump invalidates
    // every persisted prefix and session image of the earlier version once.
    h = h64s(h, "runner.prefix.v3");
    if (!m->file_id_ok) {
        char canon[4096];
        h = h64s(h, m->path && plat_realpath(m->path, canon, sizeof canon) ? canon : m->path);
    }
    h = h64i(h, (long long)m->lora_id);
    h = h64s(h, m->arch);
    h = h64i(h, m->file_id_ok);
    h = h64i(h, (long long)m->file_size);
    h = h64i(h, (long long)m->file_ino);
    h = h64i(h, (long long)m->file_mtime_ns);
    h = h64i(h, (long long)m->file_ctime_ns);
    const long long geo[] = {
        m->n_layer, m->n_embd, m->n_head, m->n_head_kv, m->head_dim, m->n_ff,
        m->n_vocab, m->n_ctx_train, m->rope_dim, m->rope_neox, m->swa_window,
        m->ffn_act, m->v_rmsnorm, m->n_suppress,
        // context geometry and KV element type: both change what a row means
        // and where it lives (--kv f16|q8|fp4 is a real axis, not a hint)
        m->n_ctx, m->kv_q8, m->kv_fp4, m->kv_split,
    };
    h = h64(h, geo, sizeof geo);
    // R4.40: a two-set LongRoPE load rotates a short sequence with the short
    // set, where an earlier build used the long one for every sequence, so
    // rows it saved are refused. A token only when it applies: every other
    // model's key stays what it was.
    if (m->rope_long_from > 0) h = h64s(h, "runner.longrope.per-sequence");
    // --kv f32 (R6.32) is one more element type; hashed as a token only when on,
    // so the f16, q8, k8v4 and fp4 keys stay what they were
    if (m->kv_f32) h = h64s(h, "runner.kv.f32");
    h = h64f(h, m->rms_eps);       h = h64f(h, m->rope_base);
    h = h64f(h, m->rope_mscale);   h = h64f(h, m->embd_scale);
    h = h64f(h, m->attn_scale);    h = h64f(h, m->logit_softcap);
    h = h64f(h, m->logit_scale);   h = h64f(h, m->post_norm_eps);
    h = h64f(h, m->resid_scale);
    h = h64i(h, m->embd_norm);     h = h64i(h, m->nope_on_full);
    // R3.47: the recurrent state has a slot per stateful layer only; a state
    // saved with a slot for every layer (1.15.0, and the dev builds between)
    // keys differently, so it is refused, never misread
    if (m->rec_slot && !prior) h = h64s(h, "runner.fold.v2");
    for (int l = 0; l < m->n_layer; l++) {
        // `prior`: the key 1.15.0 gave the model: no fold token, and a
        // qwen35-family DeltaNet layer reserving rows of the attention shape
        int kvd = model_kv_dim(m, l);
        if (prior && m->qwen35 && kvd == 0) kvd = m->n_head_kv * model_head_dim(m, l);
        h = h64i(h, kvd);
        h = h64i(h, model_rope_dim(m, l));
        h = h64i(h, model_is_swa(m, l));
        h = h64i(h, (long long)model_k_bytes_of(m, (size_t)kvd));
        h = h64i(h, (long long)(model_kv_v_shared(m) ? 0   // 0: V is K's table
                                : model_v_bytes_of(m, (size_t)kvd)));
        const gguf_tensor *sample[2] = { m->layers[l].wq, m->layers[l].w_down };
        for (int k = 0; k < 2; k++) {
            if (!sample[k] || !sample[k]->data) { h = h64s(h, NULL); continue; }
            h = h64i(h, (long long)sample[k]->nbytes);
            h = h64(h, sample[k]->data,
                    sample[k]->nbytes < 64 ? (size_t)sample[k]->nbytes : 64);
        }
    }
    if (m->tok_embd && m->tok_embd->data) {
        h = h64i(h, (long long)m->tok_embd->nbytes);
        h = h64(h, m->tok_embd->data,
                m->tok_embd->nbytes < 256 ? (size_t)m->tok_embd->nbytes : 256);
    }
    if (!tok) return h64s(h, "no-tokenizer");
    h = h64i(h, tok->model); h = h64i(h, tok->pre);
    h = h64i(h, tok->n_vocab);
    h = h64i(h, tok->bos_id); h = h64i(h, tok->eos_id); h = h64i(h, tok->unk_id);
    h = h64i(h, tok->add_bos); h = h64i(h, tok->add_space_prefix);
    h = h64i(h, tok->scores != NULL); h = h64i(h, tok->ttype != NULL);
    for (int i = 0; i < tok->n_vocab; i++) {
        if (tok->tokens && tok->tokens[i].s)
            h = h64(h, tok->tokens[i].s, (size_t)tok->tokens[i].n);
        else
            h = h64s(h, NULL);
        if (tok->scores) h = h64(h, &tok->scores[i], sizeof(float));
        if (tok->ttype)  h = h64(h, &tok->ttype[i], sizeof(int32_t));
    }
    return h;
}

// Snapshots are packed per layer as { K[n][row_bytes] , V[n][row_bytes] },
// then — for a recurrent model — a fixed-size fold blob appended at the end. The
// n-major KV layout is what makes a partial restore a straight memcpy of the
// first c rows of each block (Fact 1 turned into code); the fold blob is NOT
// sliceable, so it is only restored on an exact full-prefix hit (tracer 5).
// A ring layer (docs/kv-ring.md) holds at most kv_ring positions, so its part
// of a snapshot over n tokens is the last min(n, kv_ring) positions, in
// position order; a flat layer's is [0, n).
// R4.48.21: the models the shared prefix tier serves, ONE predicate for its reuse, its publish, a context pin and a
// context import, so a pin is never accepted for a model the tier will not serve (the lists had drifted: a pin on
// inkling2_loop was taken, copied a KV it does not use, and was never forked). Not inkling2_loop (its cache is the
// engine's own, ink2_cache).
// Not while a sparse-attention index lives beside the KV rows (R22.11): a
// snapshot copies the rows and not the index.
// pfx_pin_serves gates on-disk prefix stores and named contexts (pin/import),
// while pfx_tier_serves serves the in-memory shared prefix tier across slots
// (including Qwen4 with live QSA sidecar and inkling2_loop).
static bool pfx_pin_serves(const model_t *m) {
    return m && !m->ink2 && !m->nemochonk && !m->kimi && !model_qsa_state_live(m);
}

static bool pfx_tier_serves(const model_t *m) {
    return m && !m->nemochonk && !m->kimi && (!m->ink2 || model_inkling2_prefix_serves(m));
}

bool engine_pfx_tier_serves(const model_t *m) {
    return pfx_tier_serves(m);
}

static bool pfx_whole_only(const model_t *m) {
    return model_has_recurrent(m) || model_qsa_state_live(m);
}

static int pfx_rows(const model_t *m, int l, int n) {
    return model_kv_is_ring(m, l) && n > m->kv_ring ? m->kv_ring : n;
}

// The oldest position a snapshot over n tokens stores for a ring layer.
static int pfx_ring_first(const model_t *m, int n) {
    return model_kv_ring_active(m) && n > m->kv_ring ? n - m->kv_ring : 0;
}

size_t prefix_cache_entry_bytes(const model_t *m, int n) {
    if (!m || n <= 0) return 0;
    if (m->ink2) return model_inkling2_prefix_bytes(m, n);
    size_t t = 0;
    for (int l = 0; l < m->n_layer; l++) {
        // shared-KV layers alias an earlier layer's rows: snapshotting them
        // would copy the same bytes twice and make save/load disagree
        if (model_kv_owner(m, l) != l) continue;
        t += (size_t)pfx_rows(m, l, n) * model_kv_row_bytes_sum(m, l);
    }
    t += model_recurrent_blob_bytes(m);  // 0 for a non-recurrent model
    t += model_qsa_blob_bytes(m, n);     // 0 unless QSA state is live
    return t;
}

// Site 1 of 2 for the flat-row assumption (model.h, model_kv_byte_off): a
// flat layer is a contiguous [0, n) run; a ring layer's positions are read
// from their slots (model_kv_row_at), oldest first, so the block is in
// position order whatever the ring's phase.
static bool pfx_save_core(model_t *m, uint8_t *dst, int n, bool include_sidecars) {
    if (m && m->ink2) return include_sidecars ? model_inkling2_prefix_save(m, dst, n) : true;
    if (!model_kv_sync_host(m, n)) return false;
    size_t off = 0;
    for (int l = 0; l < m->n_layer; l++) {
        if (model_kv_owner(m, l) != l) continue;
        size_t row_k = model_k_row_bytes(m, l), row_v = model_v_row_bytes_own(m, l);
        int rows = pfx_rows(m, l, n);
        size_t blk_k = (size_t)rows * row_k, blk_v = (size_t)rows * row_v;
        const uint8_t *k = (const uint8_t *)m->kcache + model_k_byte_off(m, l);
        const uint8_t *v = (const uint8_t *)m->vcache + model_v_byte_off(m, l);
        if (!model_kv_is_ring(m, l)) {
            memcpy(dst + off, k, blk_k);
            memcpy(dst + off + blk_k, v, blk_v);
        } else {
            for (int i = 0, p = n - rows; i < rows; i++, p++) {
                size_t slot = (size_t)model_kv_row_at(m, l, p);
                memcpy(dst + off + (size_t)i * row_k, k + slot * row_k, row_k);
                memcpy(dst + off + blk_k + (size_t)i * row_v, v + slot * row_v, row_v);
            }
        }
        off += blk_k + blk_v;
    }
    // the live fold is at position n here (the slot fed exactly n tokens), so it
    // is the fold to restore on an exact hit; no-op for a non-recurrent model.
    model_recurrent_blob_save(m, dst + off);
    off += model_recurrent_blob_bytes(m);
    if (include_sidecars && model_qsa_blob_bytes(m, n) > 0 && !model_qsa_blob_save(m, dst + off, n))
        return false;
    return true;
}

static bool pfx_save(model_t *m, uint8_t *dst, int n) {
    return pfx_save_core(m, dst, n, true);
}

// Install the first `n` positions of a snapshot taken over `stride`. A ring
// layer gets back each stored position from max(ring_lo, n - kv_ring) on, at
// its slot; ring_lo is the oldest position the snapshot holds (the caller has
// checked that position n reads nothing older, model_kv_ring_resumes's rule),
// and becomes the instance's watermark.
static void pfx_load(model_t *m, const uint8_t *src, int stride, int n, int ring_lo) {
    // S2: unpoison and clear any lagging device KV rows BEFORE writing kcache/vcache.
    model_kv_host_wrote(m, 0);
    size_t off = 0;
    int first = pfx_ring_first(m, stride);
    int from = ring_lo > first ? ring_lo : first;
    if (model_kv_ring_active(m) && n - m->kv_ring > from) from = n - m->kv_ring;
    for (int l = 0; l < m->n_layer; l++) {
        if (model_kv_owner(m, l) != l) continue;
        size_t row_k = model_k_row_bytes(m, l), row_v = model_v_row_bytes_own(m, l);
        int rows = pfx_rows(m, l, stride);
        size_t blk_k = (size_t)rows * row_k, blk_v = (size_t)rows * row_v;
        uint8_t *k = (uint8_t *)m->kcache + model_k_byte_off(m, l);
        uint8_t *v = (uint8_t *)m->vcache + model_v_byte_off(m, l);
        if (!model_kv_is_ring(m, l)) {
            memcpy(k, src + off, (size_t)n * row_k);
            memcpy(v, src + off + blk_k, (size_t)n * row_v);
        } else {
            for (int p = from; p < n; p++) {
                size_t slot = (size_t)model_kv_row_at(m, l, p), i = (size_t)(p - (stride - rows));
                memcpy(k + slot * row_k, src + off + i * row_k, row_k);
                memcpy(v + slot * row_v, src + off + blk_k + i * row_v, row_v);
            }
        }
        off += blk_k + blk_v;
    }
    if (model_kv_ring_active(m)) m->kv_ring_lo = from;
}

// A prefix shorter than this is not worth a snapshot: the copy costs more than
// the prefill it saves.
#define PFX_MIN_TOKENS  16
#define PFX_MAX_ENTRIES 64

typedef struct pfx_entry {
    struct pfx_entry *next;
    uint64_t  key;
    int32_t  *toks;
    int       n;
    uint8_t  *kv;
    size_t    bytes;
    double    used;
    uint64_t  hits;
    // R3.60: the arithmetic class the rows were made in (engine_prompt_route),
    // and whether they came from disk (prefix_context_import): an imported
    // entry is forked only by a request that names its context.
    uint64_t  cls;
    bool      imported;
    // R10.4: a named context is pinned -- no TTL, never an eviction victim --
    // and released only by name, by clear, or with the model
    bool      pinned;
    double    created;
    char      name[PFX_CTX_NAME_MAX + 1];
    // R1.12.2: the snapshot a pinned context was imported from (a JSON
    // object), empty when it was built by prefill
    char      origin[256];
    // R1.12.4: an export writes the entry to disk WITHOUT the cache lock, so
    // a multi-GB snapshot no longer stalls every slot's prefix lookup for the
    // length of a disk write. `readers` counts exports in flight; a drop while
    // one runs unlinks the entry and leaves the freeing to the last reader
    // (`dropped`). An entry's buffers are never written after it is stored,
    // so a reader needs no lock to read them.
    int       readers;
    bool      dropped;
    // under a KV ring: the oldest position the snapshot holds (rewinds before
    // it was taken can leave it above the stored span's first position), and
    // whether it holds the whole span, which is what a file can carry
    int       ring_lo;
    bool      ring_whole;
    bool      disk_ok;
} pfx_entry;

// What a ring snapshot over n tokens holds: from the instance's watermark
// (or, read back from a file, which carries only whole spans, the span's
// first position) to n.
static void pfx_ring_mark(const model_t *m, pfx_entry *ne, int n, bool from_file) {
    int first = pfx_ring_first(m, n);
    ne->ring_lo = !from_file && model_kv_ring_active(m) && m->kv_ring_lo > first
                ? m->kv_ring_lo : first;
    ne->ring_whole = ne->ring_lo <= first;
}

// Can an entry's first `best` positions be resumed from? The rule of
// model_kv_ring_resumes, against the entry's own watermark.
static bool pfx_ring_serves(const model_t *m, const pfx_entry *p, int best) {
    if (!model_kv_ring_active(m) || best <= 0) return true;
    int need = best - m->swa_window + 1;
    return (need > 0 ? need : 0) >= p->ring_lo;
}

static struct {
    pfx_entry      *head;
    size_t          bytes, inflight, budget;
    int             inflight_n;
    uint64_t        clear_gen;
    double          ttl;
    bool            configured;
    uint64_t        hits, misses, stores, evictions, tokens_reused;
    double          saved_s, cost_per_tok;
    pthread_mutex_t mu;
} PFX = { NULL, 0, 0, 0, 0, 0, 600.0, false, 0, 0, 0, 0, 0, 0.0, 0.0,
          PTHREAD_MUTEX_INITIALIZER };

static void (*g_pfx_test_stage_hook)(void);
void engine_test_pfx_stage_hook(void (*fn)(void)) { g_pfx_test_stage_hook = fn; }

// caller holds mu
static void pfx_defaults(void) {
    if (PFX.configured) return;
    PFX.configured = true;
    PFX.budget = (size_t)env_u64("RUNNER_PREFIX_CACHE_MB", 0, 1u << 20, 512)
                 * 1024 * 1024;
    PFX.ttl    = env_f64("RUNNER_PREFIX_CACHE_TTL", 0.0, 1e9, 600.0);
}

static void pfx_free_entry(pfx_entry *e) {
    free(e->toks); free(e->kv); free(e);
}

static void pfx_drop(pfx_entry **pp) {
    pfx_entry *e = *pp;
    *pp = e->next;
    PFX.bytes -= e->bytes;
    if (e->readers > 0) e->dropped = true;   // the last reader frees it
    else pfx_free_entry(e);
}

// An export is done reading `e` without the lock: free it if it was dropped
// meanwhile and this was the last reader.
static void pfx_release_reader(pfx_entry *e) {
    pthread_mutex_lock(&PFX.mu);
    if (--e->readers == 0 && e->dropped) pfx_free_entry(e);
    pthread_mutex_unlock(&PFX.mu);
}

static void pfx_expire(double now) {
    for (pfx_entry **pp = &PFX.head; *pp; ) {
        if (!(*pp)->pinned && now - (*pp)->used > PFX.ttl) {
            PFX.evictions++;
            pfx_drop(pp);
        } else {
            pp = &(*pp)->next;
        }
    }
}

static int pfx_count(void) {
    int n = 0;
    for (pfx_entry *p = PFX.head; p; p = p->next) n++;
    return n;
}

static void pfx_pinned_totals(size_t *bytes_out, int *count_out) {
    size_t b = 0;
    int n = 0;
    for (pfx_entry *p = PFX.head; p; p = p->next) {
        if (!p->pinned) continue;
        b += p->bytes;
        n++;
    }
    *bytes_out = b;
    *count_out = n;
}

// Evict until `need` more bytes fit: least recently used, but unproven
// entries first. Plain LRU fails in the case this cache exists for:
// publishing stores the whole prompt, so one-shot requests push out the
// shared system/tool/schema block the next agent request was about to hit.
// An entry forked at least once has proved it is shared and is evicted only
// when nothing unproven is left; within each class the order is LRU.
static void pfx_trim(size_t need) {
    while (PFX.head && (PFX.bytes + PFX.inflight + need > PFX.budget ||
                        pfx_count() + PFX.inflight_n >= PFX_MAX_ENTRIES)) {
        pfx_entry **victim = NULL;
        for (int proven = 0; proven <= 1 && !victim; proven++)
            for (pfx_entry **pp = &PFX.head; *pp; pp = &(*pp)->next) {
                if ((*pp)->pinned) continue;   // named: released by name only
                if (((*pp)->hits > 0) != (proven == 1)) continue;
                if (!victim || (*pp)->used < (*victim)->used) victim = pp;
            }
        if (!victim) break; // nothing evictable is left: the rest are pinned
        PFX.evictions++;
        pfx_drop(victim);
    }
}

void prefix_cache_configure(size_t budget_bytes, double ttl_s) {
    pthread_mutex_lock(&PFX.mu);
    PFX.configured = true;
    PFX.budget = budget_bytes;
    PFX.ttl    = ttl_s;
    pfx_trim(0);
    pthread_mutex_unlock(&PFX.mu);
}

size_t prefix_cache_budget_for(size_t entry_bytes, uint64_t ram_bytes) {
    size_t want = entry_bytes > SIZE_MAX / 2 ? SIZE_MAX : 2 * entry_bytes;
    if (ram_bytes > 0 && (uint64_t)want > ram_bytes / 8) want = (size_t)(ram_bytes / 8);
    return want > PFX_BUDGET_FLOOR ? want : PFX_BUDGET_FLOOR;
}

// The 512 MB floor is sized from the traffic (how many distinct system, tool
// and schema blocks a box's agents use), not from the model, and an entry
// over half the budget is not stored whole. So the budget also grows to what
// the model's own full-context entry needs, or an agent's growing prompt
// stops being cached partway to the context.
void prefix_cache_fit_model(const model_t *m) {
    const char *set = getenv("RUNNER_PREFIX_CACHE_MB");
    if (!m || m->n_ctx <= 0 || (set && *set)) return;
    size_t entry = prefix_cache_entry_bytes(m, m->n_ctx);
    uint64_t ram = plat_ram_bytes();
    size_t want = prefix_cache_budget_for(entry, ram);
    pthread_mutex_lock(&PFX.mu);
    pfx_defaults();
    bool raised = PFX.budget > 0 && want > PFX.budget;
    if (raised) PFX.budget = want;
    size_t budget = PFX.budget;
    pthread_mutex_unlock(&PFX.mu);
    if (!raised) return;
    if (want < 2 * entry)
        fprintf(stderr, "prefix cache: budget %zu MB, an eighth of RAM; one %d-token entry of "
                "this model is %zu MB, so a prompt is stored whole up to about half the "
                "budget (RUNNER_PREFIX_CACHE_MB sets it)\n",
                budget >> 20, m->n_ctx, entry >> 20);
    else
        fprintf(stderr, "prefix cache: budget %zu MB, room for one %d-token entry of this "
                "model (%zu MB) under the half-budget rule (RUNNER_PREFIX_CACHE_MB sets it)\n",
                budget >> 20, m->n_ctx, entry >> 20);
}

void prefix_cache_clear(void) {
    pthread_mutex_lock(&PFX.mu);
    while (PFX.head) pfx_drop(&PFX.head);
    PFX.bytes = 0;
    PFX.clear_gen++;
    PFX.hits = PFX.misses = PFX.stores = PFX.evictions = PFX.tokens_reused = 0;
    PFX.saved_s = 0;
    pthread_mutex_unlock(&PFX.mu);
}

void prefix_cache_stats_get(prefix_cache_stats *out) {
    pthread_mutex_lock(&PFX.mu);
    pfx_defaults();
    out->hits = PFX.hits; out->misses = PFX.misses;
    out->stores = PFX.stores; out->evictions = PFX.evictions;
    out->tokens_reused = PFX.tokens_reused;
    out->saved_prefill_s = PFX.saved_s;
    out->cost_per_token_s = PFX.cost_per_tok;
    out->bytes = PFX.bytes; out->budget = PFX.budget;
    out->entries = pfx_count();
    out->ttl = PFX.ttl;
    pthread_mutex_unlock(&PFX.mu);
}

prefix_reuse engine_prefix_reuse(engine *e, const int32_t *toks, int n) {
    // A ring snapshot holds the last positions before its end, so an entry
    // serves a shared prefix only when the ring part still covers what the
    // prefix's next position reads (pfx_ring_serves, docs/kv-ring.md).
    // Refusing the shared tier must not skip the slot's own rewind: this is the
    // only call between two requests that resets e->pos, and skipping it leaves
    // the next prompt appended to stale context.
    prefix_reuse r = { 0, 0, 0.0 };
    // the slot's own KV first: it is already in place and costs nothing (below
    // any scored rows, R3.60)
    r.keep = engine_rewind_prompt(e, toks, n);
    if (!pfx_tier_serves(e->m)) return r;   // models excluded from the in-memory shared prefix tier
    if (!e->hist || n < 2) return r;

    pthread_mutex_lock(&PFX.mu);
    pfx_defaults();
    double now = now_s();
    pfx_expire(now);

    // n - 1: at least one prompt token must still be fed, or there are no
    // logits to sample the first output token from
    int best = 0;
    pfx_entry *hit = NULL;
    const uint64_t route = engine_prompt_route(e);
    // A recurrent model forks only an entry the prompt holds whole (its fold is the one at the entry's end, see
    // below), so only such an entry is a candidate, and the longest of them is forked. Picked by the longest common
    // prefix instead, a longer entry the prompt shares only in part (the previous request's own prompt, published
    // whole) won and was declined, and the shorter whole one was never tried: a pinned context's next use after an
    // unrelated prompt was refused, and the automatic tier prefilled that prompt cold (R4.48.22.4).
    const bool whole_only = pfx_whole_only(e->m);
    for (pfx_entry *p = PFX.head; p; p = p->next) {
        if (p->key != e->model_key || p->cls != route) continue;
        // R3.60: rows from disk are of a provenance this process cannot vouch
        // for: only the request that names their context forks them
        if (p->imported && !(e->reuse_ctx && p->pinned && !strcmp(p->name, e->reuse_ctx))) continue;
        if (p->bytes != prefix_cache_entry_bytes(e->m, p->n)) continue; // stale layout
        // R4.40: an entry is a whole prompt, rotated with the factor set its
        // length took; it is a prefix only of a prompt on the same set
        if (model_rope_wants_long(e->m, p->n) != e->m->rope_long) continue;
        int c = 0;
        while (c < p->n && c < n - 1 && p->toks[c] == toks[c]) c++;
        if (whole_only && c != p->n) continue;
        if (c > best && pfx_ring_serves(e->m, p, c)) { best = c; hit = p; }
    }
    // A shared snapshot stores KV (sliceable, Fact 1) plus — for a recurrent
    // or live-QSA model — the fold/QSA blob captured at hit->n. Those blobs are
    // NOT sliceable, so such models fork ONLY an exact full-prefix hit (best == hit->n).
    bool recur = model_has_recurrent(e->m);
    bool whole = whole_only;
    bool recur_ok = !whole || (hit && best == hit->n);
    bool load_ok = false;
    if (recur_ok && hit && best >= PFX_MIN_TOKENS && best > r.keep) {
        if (e->m->ink2) {
            load_ok = model_inkling2_prefix_load(e->m, hit->kv, best);
        } else {
            // pfx_load writes host rows behind CUDA's device mirror and tells it
            // so (model_kv_host_wrote), so the next forward uploads them rather
            // than decoding against the previous request's device rows.
            pfx_load(e->m, hit->kv, hit->n, best, hit->ring_lo);
            load_ok = true;
            const size_t rec_b = model_recurrent_blob_bytes(e->m);
            const size_t qsa_b = model_qsa_blob_bytes(e->m, hit->n);
            const size_t kvb   = prefix_cache_entry_bytes(e->m, hit->n) - rec_b - qsa_b;
            if (recur && rec_b > 0)
                load_ok = model_recurrent_blob_load(e->m, hit->kv + kvb, toks, best);
            if (load_ok && qsa_b > 0)
                load_ok = model_qsa_blob_load(e->m, hit->kv + kvb + rec_b, best);
        }
    }
    if (load_ok) {
        memcpy(e->hist, toks, sizeof(int32_t) * (size_t)best);
        e->pos = best;
        // a shared entry holds no scored row (engine_prefix_publish); an
        // imported one is of unknown provenance: kept for the request that
        // named it, never published or reused by a later one
        e->scored_from = hit->imported ? 0 : INT_MAX;
        e->rows_route = route;
        e->dpos = 0;          // the draft model's KV was not forked
        e->dsnap = -1;
        e->hit_stop = false; e->stop_id = -1;
        sampler_reset(e->smp);   // a forked prefix is prompt: it does not seed the penalty window
        jsonv_init(&e->jv);
        if (e->schema) sval_init(&e->sv, e->schema);
        constraint_reset(e);

        hit->used = now;
        hit->hits++;
        e->rewind_how = REWIND_FORK;
        r.keep    = best;
        r.forked  = best;
        r.saved_s = PFX.cost_per_tok * best;
        PFX.hits++;
        PFX.tokens_reused += (uint64_t)best;
        PFX.saved_s += r.saved_s;
    } else {
        PFX.misses++;
    }
    pthread_mutex_unlock(&PFX.mu);
    return r;
}

void engine_prefix_publish(engine *e, const int32_t *toks, int n,
                           int fed, double prefill_s) {
    // A ring holds the prompt's end only while the slot is at it: past it,
    // decode has recycled rows the snapshot would claim.
    bool ring = model_kv_ring_active(e->m);
    if (!pfx_tier_serves(e->m)) return;
    // R3.60: rows a scoring feed wrote are the decode route's, and a later
    // request that forked them would read other bits than a cold prompt: the
    // shared tier takes only the rows below them
    if (n > e->scored_from) n = e->scored_from;
    // A recurrent entry's blob is the fold the slot holds now, after e->pos
    // tokens: an entry of fewer (capped at the mark) would pair its rows with
    // a later fold. So, as for a ring, it is stored only when it ends here.
    bool recur_here = pfx_whole_only(e->m);
    const uint64_t route = engine_prompt_route(e);
    if (!e->hist || n < PFX_MIN_TOKENS || e->pos < n || ((ring || recur_here) && e->pos != n)) return;
    if (e->rows_route != route) return;   // rows of another route (a fallback since they were written)

    pthread_mutex_lock(&PFX.mu);
    pfx_defaults();
    // price future hits off real measured prefill, smoothed: one request's
    // wall clock on a shared box is noise, the running average is not
    if (fed >= PFX_MIN_TOKENS && prefill_s > 0) {
        double c = prefill_s / fed;
        PFX.cost_per_tok = PFX.cost_per_tok > 0
                             ? 0.8 * PFX.cost_per_tok + 0.2 * c : c;
    }
    if (PFX.budget == 0) { pthread_mutex_unlock(&PFX.mu); return; }

    double now = now_s();
    pfx_expire(now);

    // A snapshot may not take more than half the budget, or one long prompt
    // evicts everything worth keeping. Truncating is free for attention rows: a
    // prefix of a prefix is a valid prefix (Fact 1).
    // Fact 1 covers nothing else. A recurrent entry carries the fold blob, and
    // the only fold this slot holds is the one after all `n` tokens: a shortened
    // entry would pair store_n rows with a later state, and every use of it
    // would decode from a state the prompt never had. So a recurrent model, and
    // a ring, store nothing when truncation would be needed.
    bool recur = pfx_whole_only(e->m);
    size_t per_tok = prefix_cache_entry_bytes(e->m, 1);
    int store_n = n;
    if (per_tok > 0 && prefix_cache_entry_bytes(e->m, store_n) > PFX.budget / 2)
        store_n = recur || ring ? 0 : (int)((PFX.budget / 2) / per_tok);
    // R4.40: an entry's rows are on the LongRoPE set its own length takes
    // (engine_prefix_reuse reads it so). A shortened copy of a prompt past
    // the original context would be long-set rows under a short length.
    if (store_n < n && model_rope_wants_long(e->m, store_n) != e->m->rope_long) store_n = 0;
    if (store_n < PFX_MIN_TOKENS) { pthread_mutex_unlock(&PFX.mu); return; }

    // Identical entries need only refresh. A longer entry covers a shorter
    // one only for non-recurrent models: a fold belongs to its own end.
    // A diverging sibling (!recur) sharing >= PFX_MIN_TOKENS refreshes the
    // covering entry and stores nothing. Non-destructive here so a failed or
    // raced pfx_save drops nothing prematurely; re-evaluated identically on
    // relock before linking the staged entry.
    for (int pass = 0; pass < 1; pass++) {
        int diverge_at = 0;
        for (pfx_entry *p = PFX.head; p; p = p->next) {
            int lim = p->n < store_n ? p->n : store_n, c = 0;
            if (p->key != e->model_key || p->cls != route ||
                model_rope_wants_long(e->m, p->n) != e->m->rope_long)
                continue;
            while (c < lim && p->toks[c] == toks[c]) c++;
            if (c == lim && (p->n == store_n || (!recur && p->n > store_n))) {
                p->used = now;
                pthread_mutex_unlock(&PFX.mu);
                return;
            }
            if (c < lim && c > diverge_at) diverge_at = c;
        }
        if (!recur && diverge_at >= PFX_MIN_TOKENS && diverge_at < store_n) {
            for (pfx_entry *p = PFX.head; p; p = p->next) {
                if (p->key != e->model_key || p->cls != route || p->n < diverge_at ||
                    model_rope_wants_long(e->m, p->n) != e->m->rope_long) continue;
                int c = 0;
                while (c < diverge_at && p->toks[c] == toks[c]) c++;
                if (c == diverge_at) { p->used = now; pthread_mutex_unlock(&PFX.mu); return; }
            }
        }
    }

    size_t need = prefix_cache_entry_bytes(e->m, store_n);
    size_t pinned_b = 0;
    int pinned_n = 0;
    pfx_pinned_totals(&pinned_b, &pinned_n);
    if (need > PFX.budget ||
        pinned_b + PFX.inflight > PFX.budget ||
        need > PFX.budget - (pinned_b + PFX.inflight) ||
        pinned_n + PFX.inflight_n >= PFX_MAX_ENTRIES) {
        pthread_mutex_unlock(&PFX.mu);
        return;
    }
    pfx_trim(need);
    if (PFX.bytes + PFX.inflight > PFX.budget ||
        need > PFX.budget - (PFX.bytes + PFX.inflight) ||
        pfx_count() + PFX.inflight_n >= PFX_MAX_ENTRIES) {
        pthread_mutex_unlock(&PFX.mu);
        return;
    }
    PFX.inflight += need;
    PFX.inflight_n++;
    uint64_t gen = PFX.clear_gen;
    pthread_mutex_unlock(&PFX.mu);

    // Stage the slot's GPU KV sync + host copy outside PFX.mu so concurrent
    // slots checking engine_prefix_reuse do not block behind multi-hundred-MB
    // device readbacks; revalidate all dedup/sibling rules and release the
    // in-flight budget reservation under PFX.mu on every exit.
    pfx_entry *ne = calloc(1, sizeof(*ne));
    int32_t *nt = malloc(sizeof(int32_t) * (size_t)store_n);
    uint8_t *kv = malloc(need);
    if (g_pfx_test_stage_hook) g_pfx_test_stage_hook();
    bool saved = ne && nt && kv && pfx_save(e->m, kv, store_n);
    if (saved) {
        memcpy(nt, toks, sizeof(int32_t) * (size_t)store_n);
        pfx_ring_mark(e->m, ne, store_n, false);
    }

    pthread_mutex_lock(&PFX.mu);
    PFX.inflight -= need;
    PFX.inflight_n--;
    if (!saved || PFX.clear_gen != gen || PFX.budget == 0) {
        pthread_mutex_unlock(&PFX.mu);
        free(ne); free(nt); free(kv);
        return;
    }
    now = now_s();
    pfx_expire(now);
    {
        int diverge_at = 0;
        for (pfx_entry *p = PFX.head; p; p = p->next) {
            int lim = p->n < store_n ? p->n : store_n, c = 0;
            if (p->key != e->model_key || p->cls != route ||
                model_rope_wants_long(e->m, p->n) != e->m->rope_long)
                continue;
            while (c < lim && p->toks[c] == toks[c]) c++;
            if (c == lim && (p->n == store_n || (!recur && p->n > store_n))) {
                p->used = now;
                pthread_mutex_unlock(&PFX.mu);
                free(ne); free(nt); free(kv);
                return;
            }
            if (c < lim && c > diverge_at) diverge_at = c;
        }
        if (!recur && diverge_at >= PFX_MIN_TOKENS && diverge_at < store_n) {
            for (pfx_entry *p = PFX.head; p; p = p->next) {
                if (p->key != e->model_key || p->cls != route || p->n < diverge_at ||
                    model_rope_wants_long(e->m, p->n) != e->m->rope_long) continue;
                int c = 0;
                while (c < diverge_at && p->toks[c] == toks[c]) c++;
                if (c == diverge_at) {
                    p->used = now;
                    pthread_mutex_unlock(&PFX.mu);
                    free(ne); free(nt); free(kv);
                    return;
                }
            }
        }
    }
    if (!recur) {
        for (pfx_entry **pp = &PFX.head; *pp; ) {
            pfx_entry *p = *pp;
            if (!p->pinned && p->n < store_n &&
                p->key == e->model_key && p->cls == route &&
                model_rope_wants_long(e->m, p->n) == e->m->rope_long &&
                !memcmp(p->toks, toks, sizeof(int32_t) * (size_t)p->n)) {
                pfx_drop(pp);
            } else {
                pp = &p->next;
            }
        }
    }
    pfx_trim(need);
    if (PFX.bytes + PFX.inflight > PFX.budget ||
        need > PFX.budget - (PFX.bytes + PFX.inflight) ||
        pfx_count() + PFX.inflight_n >= PFX_MAX_ENTRIES) {
        pthread_mutex_unlock(&PFX.mu);
        free(ne); free(nt); free(kv);
        return;
    }
    ne->key = e->model_key; ne->toks = nt; ne->n = store_n;
    ne->cls = route;
    ne->disk_ok = pfx_pin_serves(e->m);
    ne->kv = kv; ne->bytes = need; ne->used = now;
    ne->next = PFX.head; PFX.head = ne;
    PFX.bytes += need;
    PFX.stores++;
    pthread_mutex_unlock(&PFX.mu);
}

// ---------------------------------------------------- named contexts (R10.4)

static bool pfx_ctx_name_ok(const char *name) {
    size_t n = name ? strlen(name) : 0;
    if (n == 0 || n > PFX_CTX_NAME_MAX) return false;
    for (size_t i = 0; i < n; i++) {
        char c = name[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-' ||
              c == ':'))
            return false;
    }
    return true;
}

bool prefix_context_name_ok(const char *name) { return pfx_ctx_name_ok(name); }

static pfx_entry **pfx_find_named(const char *name) {
    for (pfx_entry **pp = &PFX.head; *pp; pp = &(*pp)->next)
        if ((*pp)->pinned && !strcmp((*pp)->name, name)) return pp;
    return NULL;
}

int prefix_context_pin(engine *e, const char *name, const int32_t *toks, int n) {
    if (!pfx_ctx_name_ok(name)) return PFX_CTX_BADNAME;
    // what the pin tier does not serve, or no history
    if (!pfx_pin_serves(e->m) || !e->hist)
        return PFX_CTX_UNSUPPORTED;
    // A recurrent model on a device pins too (R4.48.22). Its fold is moved
    // through the host buffers both ways (model_recurrent_blob_save pulls the
    // device layers' fold for pfx_save below, model_recurrent_blob_load pushes
    // it back on the fork), the seam the automatic tier forks through since
    // R4.26.7; a request naming the context is an exact full-prefix hit, the
    // only kind engine_prefix_reuse forks for a recurrent model. Until then a
    // pin there was refused (2026-10-02: the fork could not reach the fold).
    // the snapshot is taken from the slot's KV, which must hold exactly toks:
    // a recurrent fold belongs to position e->pos and nowhere else
    if (n < 1 || e->pos != n || memcmp(e->hist, toks, sizeof(int32_t) * (size_t)n))
        return PFX_CTX_MISMATCH;
    // R3.60: a context names its tokens' rows as a prompt's prefill pass
    // writes them; rows a scoring feed wrote are not those. The server pins
    // after engine_prefix_reuse, which rewinds to the mark and feeds the rest
    // as a prompt, so it never meets one; this keeps a direct caller from
    // pinning n tokens of which some are scored (a pin names exactly n).
    if (e->scored_from < n || e->rows_route != engine_prompt_route(e)) return PFX_CTX_MISMATCH;
    size_t need = prefix_cache_entry_bytes(e->m, n);
    pfx_entry *ne = calloc(1, sizeof *ne);
    int32_t *nt = malloc(sizeof(int32_t) * (size_t)n);
    uint8_t *kv = malloc(need);
    if (!ne || !nt || !kv) { free(ne); free(nt); free(kv); return PFX_CTX_NOSPACE; }
    memcpy(nt, toks, sizeof(int32_t) * (size_t)n);
    if (!pfx_save(e->m, kv, n)) { free(ne); free(nt); free(kv); return PFX_CTX_IO; }
    pfx_ring_mark(e->m, ne, n, false);

    pthread_mutex_lock(&PFX.mu);
    pfx_defaults();
    double now = now_s();
    // re-pinning a name replaces it, but only once the new entry is known to
    // fit with the old one's bytes credited: a refusal leaves the old pin
    pfx_entry **old = pfx_find_named(name);
    size_t old_bytes = old ? (*old)->bytes : 0;
    pfx_expire(now);
    pfx_trim(need > old_bytes ? need - old_bytes : 0);
    if (PFX.bytes - old_bytes + PFX.inflight + need > PFX.budget) {
        pthread_mutex_unlock(&PFX.mu);
        free(ne); free(nt); free(kv);
        return PFX_CTX_NOSPACE;
    }
    old = pfx_find_named(name);   // the trim may have moved its link
    if (old) pfx_drop(old);
    ne->key = e->model_key; ne->toks = nt; ne->n = n;
    ne->cls = engine_prompt_route(e);
    ne->disk_ok = true;
    ne->kv = kv; ne->bytes = need; ne->used = now; ne->created = now;
    ne->pinned = true;
    snprintf(ne->name, sizeof ne->name, "%s", name);
    ne->next = PFX.head; PFX.head = ne;
    PFX.bytes += need;
    PFX.stores++;
    pthread_mutex_unlock(&PFX.mu);
    return n;
}

int prefix_context_check(const engine *e, const char *name,
                         const int32_t *toks, int n, int *at) {
    if (at) *at = -1;
    if (!pfx_ctx_name_ok(name)) return PFX_CTX_BADNAME;
    pthread_mutex_lock(&PFX.mu);
    pfx_entry **pp = pfx_find_named(name);
    int rc;
    if (!pp || (*pp)->key != e->model_key) {
        rc = PFX_CTX_UNKNOWN;
    } else {
        const pfx_entry *p = *pp;
        int c = 0;
        while (c < p->n && c < n && p->toks[c] == toks[c]) c++;
        // the context must be a STRICT prefix: a prompt that ends where the
        // context ends has no token left to sample the answer from
        if (c == p->n && n > p->n) rc = p->n;
        else { rc = PFX_CTX_MISMATCH; if (at) *at = c; }
    }
    pthread_mutex_unlock(&PFX.mu);
    return rc;
}

bool prefix_context_release(const char *name) {
    if (!pfx_ctx_name_ok(name)) return false;
    pthread_mutex_lock(&PFX.mu);
    pfx_entry **pp = pfx_find_named(name);
    if (pp) pfx_drop(pp);
    pthread_mutex_unlock(&PFX.mu);
    return pp != NULL;
}

int prefix_context_list(prefix_context_info **out) {
    *out = NULL;
    pthread_mutex_lock(&PFX.mu);
    // Count, allocate and copy under the same lock: a caller cannot size its
    // own buffer from a count that another slot can invalidate before copying.
    int n = 0;
    for (pfx_entry *p = PFX.head; p; p = p->next)
        if (p->pinned) n++;
    prefix_context_info *v = n ? calloc((size_t)n, sizeof *v) : NULL;
    if (n && !v) {
        pthread_mutex_unlock(&PFX.mu);
        return PFX_CTX_NOSPACE;
    }
    double now = now_s();
    int i = 0;
    for (pfx_entry *p = PFX.head; p; p = p->next) {
        if (!p->pinned) continue;
        snprintf(v[i].name, sizeof v[i].name, "%s", p->name);
        v[i].tokens = p->n;
        v[i].bytes = p->bytes;
        v[i].hits = p->hits;
        v[i].age_s = now - p->created;
        v[i].model_key = p->key;
        i++;
    }
    pthread_mutex_unlock(&PFX.mu);
    *out = v;
    return n;
}

// ---------------------------------------------------- snapshot persistence

#define PFX_MAGIC   "runner.prefix.v1"
// R3.60: the persisted prefix store's entries were made with the width-dependent
// prompt arithmetic until R3.60, so the store keys its entries with this salt
// over the model key, and an entry saved before it is refused (its prompt is
// fed again). Only the store: the model key itself is not moved, which would
// refuse session images and named snapshots, an explicit resume that keeps
// its rows as saved.
#define PFX_STORE_SALT 0x5233362e36302e31ull   // "R36.60.1"
#define PFX_MAGIC_N 16

// FNV-1a over the body. Not a security primitive -- it is here so a truncated
// or half-written file is refused rather than believed. The refusal that
// matters (wrong model) is the key check, which a digest cannot do.
static uint64_t pfx_digest(const void *p, size_t n) {
    const uint8_t *b = p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}

static bool wr(FILE *f, const void *p, size_t n) { return fwrite(p, 1, n, f) == n; }
static bool rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n; }

int prefix_cache_save(const char *path) {
    if (!path || !*path) return -1;
    // write beside and rename, so a crash mid-write cannot leave a file that
    // passes its own digest over half a cache
    size_t path_n = strlen(path);
    if (path_n > SIZE_MAX - 64) return -1;
    size_t tmp_cap = path_n + 64;
    char *tmp = malloc(tmp_cap);
    if (!tmp) return -1;
    bool made = false;
    FILE *f = plat_fopen_partial(path, "partial", tmp, tmp_cap, &made);
    if (!f) {
        fprintf(stderr, "prefix: cannot write %s\n", tmp);
        free(tmp);
        return -1;
    }

    // A file carries no ring watermark, so a ring entry with a hole below its
    // span (a rewind before it was taken) stays in memory only.
    pthread_mutex_lock(&PFX.mu);
    uint32_t count = 0;
    // R3.60: nor an imported context or in-memory-only recurrent/QSA sidecar entry
    for (pfx_entry *p = PFX.head; p; p = p->next) count += p->disk_ok && p->ring_whole && !p->imported;

    uint64_t digest = 0xcbf29ce484222325ull;
    bool ok = wr(f, PFX_MAGIC, PFX_MAGIC_N) && wr(f, &count, sizeof count);
    for (pfx_entry *p = PFX.head; ok && p; p = p->next) {
        if (!p->disk_ok || !p->ring_whole || p->imported) continue;
        uint64_t key = p->key ^ PFX_STORE_SALT ^ p->cls, bytes = p->bytes;   // R3.60
        int32_t  n   = p->n;
        ok = wr(f, &key, sizeof key) && wr(f, &n, sizeof n) &&
             wr(f, &bytes, sizeof bytes) &&
             wr(f, p->toks, sizeof(int32_t) * (size_t)n) && wr(f, p->kv, p->bytes);
        // the digest covers exactly what a load will read back
        digest ^= pfx_digest(&key, sizeof key);   digest *= 0x100000001b3ull;
        digest ^= pfx_digest(p->toks, sizeof(int32_t) * (size_t)n);
        digest *= 0x100000001b3ull;
        digest ^= pfx_digest(p->kv, p->bytes);    digest *= 0x100000001b3ull;
    }
    pthread_mutex_unlock(&PFX.mu);

    ok = ok && wr(f, &digest, sizeof digest);
    if (fclose(f) != 0) ok = false;
    if (!ok || !plat_replace_file(tmp, path)) {
        if (made) plat_remove(tmp);
        fprintf(stderr, "prefix: failed to write %s\n", path);
        free(tmp);
        return -1;
    }
    free(tmp);
    return (int)count;
}

int prefix_cache_load(const char *path, const engine *e) {
    if (!path || !*path || !e || !e->m) return -1;
    FILE *f = plat_fopen(path, "rb");
    if (!f) return -1;                 // absent is not an error worth shouting

    char magic[PFX_MAGIC_N];
    uint32_t count = 0;
    if (!rd(f, magic, PFX_MAGIC_N) || memcmp(magic, PFX_MAGIC, PFX_MAGIC_N) != 0 ||
        !rd(f, &count, sizeof count)) {
        fprintf(stderr, "prefix: %s is not a %s file\n", path, PFX_MAGIC);
        fclose(f);
        return -1;
    }

    pthread_mutex_lock(&PFX.mu);
    pfx_defaults();
    double now = now_s();
    int loaded = 0, refused = 0;
    uint64_t digest = 0xcbf29ce484222325ull;
    bool bad = false;
    for (uint32_t i = 0; i < count && !bad; i++) {
        uint64_t key = 0, bytes = 0;
        int32_t  n = 0;
        if (!rd(f, &key, sizeof key) || !rd(f, &n, sizeof n) ||
            !rd(f, &bytes, sizeof bytes) || n < PFX_MIN_TOKENS ||
            bytes == 0 || bytes > (uint64_t)1 << 40) { bad = true; break; }
        int32_t *toks = malloc(sizeof(int32_t) * (size_t)n);
        uint8_t *kv   = malloc((size_t)bytes);
        if (!toks || !kv || !rd(f, toks, sizeof(int32_t) * (size_t)n) ||
            !rd(f, kv, (size_t)bytes)) { free(toks); free(kv); bad = true; break; }
        digest ^= pfx_digest(&key, sizeof key);  digest *= 0x100000001b3ull;
        digest ^= pfx_digest(toks, sizeof(int32_t) * (size_t)n);
        digest *= 0x100000001b3ull;
        digest ^= pfx_digest(kv, (size_t)bytes); digest *= 0x100000001b3ull;

        // The refusal that matters. A snapshot from another model, another
        // context length or another KV dtype is not adapted -- it is dropped.
        // Adapting it would be inventing KV rows, which reads as fluent output
        // and is wrong.
        if (!pfx_pin_serves(e->m) ||
            key != (e->model_key ^ PFX_STORE_SALT ^ engine_prompt_route(e)) ||   // R3.60: an older store's, another class's
            bytes != prefix_cache_entry_bytes(e->m, n)) {
            free(toks); free(kv); refused++;
            continue;
        }
        pfx_entry *ne = calloc(1, sizeof(*ne));
        if (!ne) { free(toks); free(kv); bad = true; break; }
        pfx_trim((size_t)bytes);
        if (PFX.bytes + PFX.inflight + bytes > PFX.budget) {   // does not fit the live budget
            free(toks); free(kv); free(ne);
            continue;
        }
        ne->key = key ^ PFX_STORE_SALT ^ engine_prompt_route(e); ne->toks = toks; ne->n = n;   // the model key again
        ne->cls = engine_prompt_route(e);
        ne->disk_ok = true;
        ne->kv = kv; ne->bytes = (size_t)bytes; ne->used = now;
        pfx_ring_mark(e->m, ne, n, true);
        ne->next = PFX.head; PFX.head = ne;
        PFX.bytes += (size_t)bytes;
        loaded++;
    }
    uint64_t want = 0;
    bool have_digest = !bad && rd(f, &want, sizeof want);
    pthread_mutex_unlock(&PFX.mu);
    fclose(f);

    if (bad || !have_digest || want != digest) {
        // Everything read so far is suspect, so none of it is kept. A partial
        // load of a corrupt file is the worst outcome: it looks like success.
        prefix_cache_clear();
        fprintf(stderr, "prefix: %s is truncated or corrupt — nothing loaded\n", path);
        return -1;
    }
    if (refused)
        fprintf(stderr, "prefix: %d snapshot(s) in %s belong to a different "
                "model or context — refused\n", refused, path);
    return loaded;
}

// Writes one entry the way prefix_cache_save writes each, digest included, so
// the file is a runner.prefix.v1 file a cache load would also accept.
// One entry as a runner.prefix.v1 file staged to `tmp_out` beside `path`
// without replacing `path`. n on success, PFX_CTX_IO otherwise.
static int pfx_stage_one(const char *path, uint64_t key, const int32_t *toks, int32_t n,
                         const uint8_t *kv, uint64_t bytes,
                         char *tmp_out, size_t tmp_cap) {
    if (!tmp_out || tmp_cap == 0) return PFX_CTX_IO;
    tmp_out[0] = 0;
    size_t path_n = strlen(path);
    if (path_n > SIZE_MAX - 64 || path_n + 64 > tmp_cap) return PFX_CTX_IO;
    bool made = false;
    FILE *f = plat_fopen_partial(path, "partial", tmp_out, tmp_cap, &made);
    if (!f) {
        fprintf(stderr, "prefix: cannot write %s\n", tmp_out);
        tmp_out[0] = 0;
        return PFX_CTX_IO;
    }
    uint32_t count = 1;
    uint64_t digest = 0xcbf29ce484222325ull;
    bool ok = wr(f, PFX_MAGIC, PFX_MAGIC_N) && wr(f, &count, sizeof count) &&
              wr(f, &key, sizeof key) && wr(f, &n, sizeof n) &&
              wr(f, &bytes, sizeof bytes) &&
              wr(f, toks, sizeof(int32_t) * (size_t)n) && wr(f, kv, bytes);
    digest ^= pfx_digest(&key, sizeof key);   digest *= 0x100000001b3ull;
    digest ^= pfx_digest(toks, sizeof(int32_t) * (size_t)n);
    digest *= 0x100000001b3ull;
    digest ^= pfx_digest(kv, bytes);          digest *= 0x100000001b3ull;
    ok = ok && wr(f, &digest, sizeof digest);
    if (fclose(f) != 0) ok = false;
    if (!ok) {
        if (made) plat_remove(tmp_out);
        tmp_out[0] = 0;
        return PFX_CTX_IO;
    }
    return n;
}

static int pfx_write_one(const char *path, uint64_t key, const int32_t *toks, int32_t n,
                         const uint8_t *kv, uint64_t bytes) {
    size_t path_n = strlen(path);
    if (path_n > SIZE_MAX - 64) return PFX_CTX_IO;
    size_t tmp_cap = path_n + 64;
    char *tmp = malloc(tmp_cap);
    if (!tmp) return PFX_CTX_IO;
    int rc = pfx_stage_one(path, key, toks, n, kv, bytes, tmp, tmp_cap);
    if (rc >= 0 && !plat_replace_file(tmp, path)) {
        plat_remove(tmp);
        rc = PFX_CTX_IO;
    }
    free(tmp);
    return rc;
}

static int prefix_context_export_impl(const char *name, const char *path,
                                      char *tmp_out, size_t tmp_cap) {
    if (!pfx_ctx_name_ok(name)) return PFX_CTX_BADNAME;
    if (!path || !*path) return PFX_CTX_IO;
    pthread_mutex_lock(&PFX.mu);
    pfx_entry **pp = pfx_find_named(name);
    if (!pp) {
        pthread_mutex_unlock(&PFX.mu);
        return PFX_CTX_UNKNOWN;
    }
    pfx_entry *p = *pp;
    if (!p->ring_whole) {   // a file carries no ring watermark (prefix_cache_save)
        pthread_mutex_unlock(&PFX.mu);
        return PFX_CTX_UNSUPPORTED;
    }
    p->readers++;
    pthread_mutex_unlock(&PFX.mu);
    // From here the entry is read without the lock (see `readers`).
    int n = tmp_out ? pfx_stage_one(path, p->key, p->toks, p->n, p->kv, p->bytes,
                                    tmp_out, tmp_cap)
                    : pfx_write_one(path, p->key, p->toks, p->n, p->kv, p->bytes);
    pfx_release_reader(p);
    return n;
}

int prefix_context_export(const char *name, const char *path) {
    return prefix_context_export_impl(name, path, NULL, 0);
}

int prefix_context_stage(const char *name, const char *path,
                         char *tmp_out, size_t tmp_cap) {
    return prefix_context_export_impl(name, path, tmp_out, tmp_cap);
}

static int prefix_slot_export_impl(const engine *e, int n, const char *path,
                                   char *tmp_out, size_t tmp_cap) {
    if (!path || !*path) return PFX_CTX_IO;
    // what a pin refuses, for the same reasons: no contiguous snapshot under
    // a ring, and a recurrent fold belongs to position e->pos alone
    if (!e || !e->m || !e->hist || model_kv_ring_active(e->m) ||
        model_has_recurrent(e->m))
        return PFX_CTX_UNSUPPORTED;
    if (n < 1 || e->pos < n) return PFX_CTX_MISMATCH;
    // R3.60: as a pin, never rows a scoring feed wrote. Not reached from the
    // server: the automatic preamble snapshot follows a chat request, which
    // never scores its prompt (echo and prompt_logprobs are the text API's),
    // after engine_prefix_reuse has fed the rows from the mark as a prompt.
    if (e->scored_from < n || e->rows_route != engine_prompt_route(e)) return PFX_CTX_MISMATCH;
    // R4.40.1: a file says how many tokens it holds, and its loader takes the
    // LongRoPE set that length takes. Rows of a preamble inside a sequence
    // past the original context are on the long set whatever the preamble's
    // own length, and are not written under a length that says short (the
    // rule engine_state_save and the truncated publish keep).
    if (model_rope_wants_long(e->m, n) != e->m->rope_long) return PFX_CTX_UNSUPPORTED;
    size_t need = prefix_cache_entry_bytes(e->m, n);
    uint8_t *kv = malloc(need);
    if (!kv) return PFX_CTX_NOSPACE;
    if (!pfx_save(e->m, kv, n)) { free(kv); return PFX_CTX_IO; }
    int wrote = tmp_out ? pfx_stage_one(path, e->model_key, e->hist, n, kv, need,
                                        tmp_out, tmp_cap)
                        : pfx_write_one(path, e->model_key, e->hist, n, kv, need);
    free(kv);
    return wrote;
}

int prefix_slot_export(const engine *e, int n, const char *path) {
    return prefix_slot_export_impl(e, n, path, NULL, 0);
}

int prefix_slot_stage(const engine *e, int n, const char *path,
                      char *tmp_out, size_t tmp_cap) {
    return prefix_slot_export_impl(e, n, path, tmp_out, tmp_cap);
}

// One whole runner.prefix.v1 entry read from `path` and held to this engine:
// the magic, one entry, the body digest, and the refusal that matters, as in
// prefix_cache_load: KV from another model, context length or element type
// is never adapted. 0 with *toks and *kv owned by the caller, or a PFX_CTX_*.
static int pfx_read_one(const engine *e, const char *path, int32_t **toks_out,
                        int32_t *n_out, uint8_t **kv_out, uint64_t *bytes_out) {
    FILE *f = plat_fopen(path, "rb");
    if (!f) return PFX_CTX_UNKNOWN;
    char magic[PFX_MAGIC_N];
    uint32_t count = 0;
    uint64_t key = 0, bytes = 0, want = 0;
    int32_t n = 0;
    int32_t *toks = NULL;
    uint8_t *kv = NULL;
    int rc = PFX_CTX_CORRUPT;
    if (!rd(f, magic, PFX_MAGIC_N) || memcmp(magic, PFX_MAGIC, PFX_MAGIC_N) ||
        !rd(f, &count, sizeof count) || count != 1 ||
        !rd(f, &key, sizeof key) || !rd(f, &n, sizeof n) ||
        !rd(f, &bytes, sizeof bytes) || n < 1 ||
        bytes == 0 || bytes > (uint64_t)1 << 40)
        goto out;
    // Defensive for direct C callers (prefix_context_import / prefix_slot_import):
    // kvsnap's chain-verified manifest check refuses snap_n >= e->m->n_ctx first,
    // so this branch is unreachable through kvsnap.
    if (n >= e->m->n_ctx) {
        rc = (key == e->model_key || key == e->model_key_prior)
           ? PFX_CTX_MISMATCH : PFX_CTX_CORRUPT;
        goto out;
    }
    toks = malloc(sizeof(int32_t) * (size_t)n);
    kv = malloc((size_t)bytes);
    if (!toks || !kv) { rc = PFX_CTX_NOSPACE; goto out; }
    if (!rd(f, toks, sizeof(int32_t) * (size_t)n) || !rd(f, kv, (size_t)bytes) ||
        !rd(f, &want, sizeof want) || fgetc(f) != EOF)
        goto out;
    uint64_t digest = 0xcbf29ce484222325ull;
    digest ^= pfx_digest(&key, sizeof key);  digest *= 0x100000001b3ull;
    digest ^= pfx_digest(toks, sizeof(int32_t) * (size_t)n);
    digest *= 0x100000001b3ull;
    digest ^= pfx_digest(kv, (size_t)bytes); digest *= 0x100000001b3ull;
    if (digest != want) goto out;
    if (key != e->model_key || bytes != prefix_cache_entry_bytes(e->m, n)) {
        rc = key != e->model_key && key == e->model_key_prior ? PFX_CTX_PRIOR : PFX_CTX_MISMATCH;
        goto out;
    }
    fclose(f);
    *toks_out = toks; *n_out = n; *kv_out = kv; *bytes_out = bytes;
    return 0;
out:
    fclose(f);
    free(toks);
    free(kv);
    return rc;
}

int prefix_context_import(const engine *e, const char *name, const char *path,
                          const char *origin) {
    if (!pfx_ctx_name_ok(name)) return PFX_CTX_BADNAME;
    // what a pin refuses (R4.48.22: a recurrent model on a device imports too; the fork restores the fold the
    // file holds through the host buffers, as the pin's own does)
    if (!e || !pfx_pin_serves(e->m))
        return PFX_CTX_UNSUPPORTED;
    uint64_t bytes = 0;
    int32_t n = 0;
    int32_t *toks = NULL;
    uint8_t *kv = NULL;
    int rc = pfx_read_one(e, path, &toks, &n, &kv, &bytes);
    if (rc != 0) return rc;
    pfx_entry *ne = calloc(1, sizeof *ne);
    if (!ne) { rc = PFX_CTX_NOSPACE; goto out; }
    pthread_mutex_lock(&PFX.mu);
    pfx_defaults();
    double now = now_s();
    // as in prefix_context_pin: the context being replaced is dropped only
    // once the snapshot is known to fit
    pfx_entry **old = pfx_find_named(name);
    size_t old_bytes = old ? (*old)->bytes : 0;
    pfx_expire(now);
    pfx_trim((size_t)bytes > old_bytes ? (size_t)bytes - old_bytes : 0);
    if (PFX.bytes - old_bytes + PFX.inflight + bytes > PFX.budget) {
        pthread_mutex_unlock(&PFX.mu);
        free(ne);
        rc = PFX_CTX_NOSPACE;
        goto out;
    }
    old = pfx_find_named(name);
    if (old) pfx_drop(old);
    ne->key = e->model_key; ne->toks = toks; ne->n = n;
    ne->cls = engine_prompt_route(e);
    ne->imported = true;   // R3.60: forked only by a request naming it
    ne->kv = kv; ne->bytes = (size_t)bytes; ne->used = now; ne->created = now;
    pfx_ring_mark(e->m, ne, n, true);
    ne->pinned = true;
    snprintf(ne->name, sizeof ne->name, "%s", name);
    snprintf(ne->origin, sizeof ne->origin, "%s", origin ? origin : "");
    ne->next = PFX.head; PFX.head = ne;
    PFX.bytes += (size_t)bytes;
    PFX.stores++;
    pthread_mutex_unlock(&PFX.mu);
    toks = NULL; kv = NULL;
    rc = n;
out:
    free(toks);
    free(kv);
    return rc;
}

int prefix_slot_import(engine *e, const char *path) {
    // what prefix_slot_export writes: an attention-only layout, no ring
    if (!e || !e->m || !e->hist || model_kv_ring_active(e->m) ||
        model_has_recurrent(e->m))
        return PFX_CTX_UNSUPPORTED;
    uint64_t bytes = 0;
    int32_t n = 0;
    int32_t *toks = NULL;
    uint8_t *kv = NULL;
    int rc = pfx_read_one(e, path, &toks, &n, &kv, &bytes);
    if (rc != 0) return rc;
    // the slot's own rows, as a session image is loaded: nothing of the
    // shared tier, so no budget is asked
    rc = engine_state_load(e, toks, n, kv) ? n : PFX_CTX_UNSUPPORTED;
    if (rc == n) {
        e->dpos = 0;          // a draft model's rows were not loaded
        e->dsnap = -1;
    }
    free(toks);
    free(kv);
    return rc;
}

bool prefix_context_origin(const char *name, char *out, size_t cap) {
    if (cap) out[0] = 0;
    if (!pfx_ctx_name_ok(name)) return false;
    pthread_mutex_lock(&PFX.mu);
    pfx_entry **pp = pfx_find_named(name);
    bool has = pp && (*pp)->origin[0];
    if (has) snprintf(out, cap, "%s", (*pp)->origin);
    pthread_mutex_unlock(&PFX.mu);
    return has;
}

// load a draft model for speculative decoding, with the same gates in CLI
// and server mode: the target must keep a CPU verify path, and the vocabs
// must match modulo family padding. NULL (with a stderr note) = run plain.
model_t *spec_draft_load(const char *path, const model_t *target,
                         const model_params *mp) {
    if (path && target && dflash_is_checkpoint_path(path)) {
        dflash_rt *df = dflash_load(path, (model_t *)target, mp);
        if (!df) return NULL;
        model_t *dm = calloc(1, sizeof(model_t));
        if (!dm) {
            dflash_model_free((model_t *)target);
            fprintf(stderr, "draft: out of memory — ignoring --draft\n");
            return NULL;
        }
        dm->dflash  = df;
        dm->n_vocab = target->n_vocab;
        dm->n_ctx   = target->n_ctx;
        dm->n_batch = target->n_batch;
        return dm;
    }
    if (!model_spec_verify_ok(target)) {
        // One capability question for the refusals: a partial CUDA split with
        // a recurrent layer on the device (no host-visible fold rollback), or
        // a full offload whose backend cannot hand the walk its rows
        // (gpu_spec_keep_ok). Metal and CUDA full offload pass: the forward
        // emits every row's head for the walk, each row the solo step's bits
        // (model_forward_verify), so the walk is target-exact there too.
        if (target && target->ink2)
            fprintf(stderr, "draft: speculative decoding is not supported on "
                    "inkling2_loop models — ignoring --draft\n");
        else
            fprintf(stderr, "draft: this target's backend cannot serve the "
                    "speculative verify walk (device-resident recurrent state "
                    "under a partial split) — ignoring --draft\n");
        return NULL;
    }
    model_params dmp = *mp;
    dmp.lora_path = NULL; // the target's adapter does not belong to the draft
    dmp.n_lora_extra = 0;
    dmp.n_ctx = target->n_ctx; // draft must cover the target's positions
    // Draft KV may use the requested q8 storage too. It can change which
    // tokens the draft proposes (and therefore acceptance/throughput), but the
    // target still verifies every proposal and defines the final output.
    // Respect the caller's backend policy. In particular, --gpu off is a
    // process-wide promise; silently auto-offloading the draft consumed VRAM
    // even though the target correctly stayed on CPU.
    model_t *dm = malloc(sizeof(model_t));
    if (!dm) {
        fprintf(stderr, "draft: out of memory — ignoring --draft\n");
        return NULL;   // callers treat NULL as "run plain decoding"
    }
    if (!model_load(dm, path, &dmp)) {
        // model_load memsets the struct on entry and may allocate before failing
        // (late load failures must free partial buffers to avoid leaks)
        model_free(dm);
        free(dm);
        return NULL;
    }
    if (abs(dm->n_vocab - target->n_vocab) > 512) {
        // model families pad the vocab differently per size; small
        // differences are padding ids the draft never emits
        fprintf(stderr, "draft: vocab mismatch (%d vs %d) — ignoring --draft\n",
                dm->n_vocab, target->n_vocab);
        model_free(dm);
        free(dm);
        return NULL;
    }
    // R4.40: a draft only proposes, so a LongRoPE draft keeps one factor set
    // (its catch-up has no rebuild); it costs acceptance, never output
    model_rope_one_set(dm, "a draft model");
    return dm;
}

void engine_set_request_stops(engine *e, const int *ids, int n) {
    int cap = (int)(sizeof(e->req_stop_ids) / sizeof(*e->req_stop_ids));
    e->n_req_stop = 0;
    for (int i = 0; ids && i < n && i < cap; i++) e->req_stop_ids[e->n_req_stop++] = ids[i];
}

static bool is_stop(engine *e, int id) {
    for (int i = 0; i < e->n_stop; i++) if (e->stop_ids[i] == id) return true;
    for (int i = 0; i < e->n_req_stop; i++) if (e->req_stop_ids[i] == id) return true;
    return false;
}

// hist, pos and the sampler's penalty window advance together, one batch at a
// time, because everything downstream reads hist as the answer to "which
// tokens produced the KV in [0, pos)?". Writing hist up front breaks that
// when a run is too long for the remaining context: pos would point past
// this request's rows over the previous request's hist entries, and the next
// engine_rewind would keep a prefix that matches nothing in the cache.
void engine_set_prefill_yield(engine *e, void (*yield)(void *), void *ud) {
    e->prefill_yield = yield;
    e->prefill_ud    = ud;
}

void engine_set_stop(engine *e, bool (*stop)(void *), void *ud) {
    e->stop    = stop;
    e->stop_ud = ud;
}

// RUNNER_TEST_PREFILL_DELAY_MS=N sleeps N ms between prompt chunks, where the
// stop check runs: a test hook, RUNNER_TEST_STEP_DELAY_MS's counterpart for
// prefill, so a test can cancel a request while its prompt is being processed
// (R10.12.3.2). Read once; 0 when unset.
static int test_prefill_delay_ms(void) {
    static _Atomic int ms = -1;
    if (ms < 0) {
        const char *v = getenv("RUNNER_TEST_PREFILL_DELAY_MS");
        int d = v && *v ? atoi(v) : 0;
        ms = d < 0 ? 0 : d;
    }
    return ms;
}

// R4.40, phi3 LongRoPE: the sequence is about to hold `upto` tokens. When
// that passes the model's original context the long factor set applies to
// the whole sequence, as in the publisher's forward of a sequence that long,
// so the rows held so far (rotated with the short set) are computed again
// from hist under the long one. Once per sequence, at the crossing; a prompt
// already longer than that was fed under the long set from its first token
// (engine_rewind). Not interruptible: a stop is seen after it.
//
// Only this way, short to long. `upto` is where this feed ends, not where
// the sequence ends: a long prompt arrives in pieces (a token at a time when
// it is scored, the messages and then the generation prompt in a chat
// request), and a piece that ends short of the original context is part of a
// prompt already on the long set. The way back is a new sequence: a rewind
// to a shorter prompt, or a reset.
static void rope_reach(engine *e, int upto) {
    model_t *m = e->m;
    if (m->rope_long || !model_rope_wants_long(m, upto)) return;
    model_rope_for_len(m, upto);
    if (e->pos == 0 || !e->hist) return;
    fprintf(stderr, "rope: the sequence passes %d tokens, so its %d positions are computed again "
            "with the long factors\n", m->rope_long_from, e->pos);
    for (int p = 0; p < e->pos; p += m->n_batch) {
        int c = e->pos - p < m->n_batch ? e->pos - p : m->n_batch;
        model_forward_batch(m, e->hist + p, c, p, false);
    }
    e->rope_rebuilds++;
}

// R3.60 (a test seam): RUNNER_TEST_KV_DUMP=<pos>[,<layer>]. After the feed
// that writes position <pos>, the KV rows stored there are printed: a 64-bit
// FNV-1a hash of every layer's K row and V row, and the named layer's two rows
// byte for byte as hex. Two runs of one prompt in other batch sizes are then
// diffed row by row (the first layer whose hash differs; in the named layer,
// the first differing byte), not megabytes. Read-only, announced once. The
// rows are read from the host: on the CPU and on Metal that is where they are
// stored; CUDA copies device rows back lazily, so there it refuses by name.
// Read once, by whichever slot's feed comes first: every slot may call
// engine_feed at the same time, so the switch is parsed into locals and
// published with one compare-and-swap, which also makes one announcement.
static _Atomic int kv_dump_pos = -2, kv_dump_layer = -1;
static void kv_dump_config(void) {
    if (atomic_load(&kv_dump_pos) != -2) return;
    int pos = -1, layer = -1;
    const char *v = getenv("RUNNER_TEST_KV_DUMP");
    if (v && *v) {
        char *end = NULL;
        long p = strtol(v, &end, 10);
        if (end != v && p >= 0 && p <= INT_MAX) {
            pos = (int)p;
            if (*end == ',') layer = atoi(end + 1);
        }
    }
    atomic_store(&kv_dump_layer, layer);
    int unread = -2;
    if (atomic_compare_exchange_strong(&kv_dump_pos, &unread, pos) && pos >= 0)
        fprintf(stderr, "test seam: RUNNER_TEST_KV_DUMP=%s prints the KV rows stored at position %d "
                "after the feed that writes it\n", v, pos);
}
static uint64_t kv_dump_hash(const uint8_t *b, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}
static void kv_dump_row(int pos, int l, const char *kind, const uint8_t *b, size_t n) {
    fprintf(stderr, "kvdump: pos %d layer %d %s row ", pos, l, kind);
    for (size_t i = 0; i < n; i++) fprintf(stderr, "%02x", b[i]);
    fputc('\n', stderr);
}
static void kv_dump(const engine *e, int lo, int hi) {
    const model_t *m = e->m;
    int p = atomic_load(&kv_dump_pos), named = atomic_load(&kv_dump_layer);
    if (p < lo || p >= hi) return;
    if (m->gpu && m->kv_owner != KV_OWNER_GPU_BACKEND) {
        fprintf(stderr, "kvdump: pos %d not read: the host rows are a lazy copy of the device's here\n", p);
        return;
    }
    if (!m->kcache || !m->vcache) return;
    for (int l = 0; l < m->n_layer; l++) {
        size_t kn = model_kv_dim(m, l) > 0 ? model_k_row_bytes(m, l) : 0;
        size_t vn = model_kv_dim(m, l) > 0 ? model_v_row_bytes(m, l) : 0;
        int row = model_kv_row_at(m, l, p);
        const uint8_t *k = kn ? (const uint8_t *)m->kcache + model_k_byte_off(m, l) + (size_t)row * kn : NULL;
        const uint8_t *v = vn ? (const uint8_t *)m->vcache + model_v_byte_off(m, l) + (size_t)row * vn : NULL;
        char kh[20] = "-", vh[20] = "-";
        if (k) snprintf(kh, sizeof(kh), "%016llx", (unsigned long long)kv_dump_hash(k, kn));
        if (v) snprintf(vh, sizeof(vh), "%016llx", (unsigned long long)kv_dump_hash(v, vn));
        fprintf(stderr, "kvdump: pos %d layer %d k %s v %s\n", p, l, kh, vh);
        if (l == named) {
            if (k) kv_dump_row(p, l, "k", k, kn);
            if (v) kv_dump_row(p, l, "v", v, vn);
        }
    }
}

// R4.48.34 (a test seam): RUNNER_TEST_REC_DUMP=1. After every prompt feed of a model with a recurrent fold, the
// fold the prefix cache would store there (model_recurrent_blob_save: the conv ring, the state and qwen4exp's PLE
// window, f32 words) is printed: the position, the word count, a 64-bit FNV-1a hash of its bytes and the words as
// hex. A fork's state is then compared with a cold prefill's word for word, not by six logprobs. On CUDA the save
// pulls the device's fold first, as a prefix entry's does. Read-only, announced once, read by the first feed.
static _Atomic int rec_dump_on = -1;
static void rec_dump(engine *e) {
    int on = atomic_load(&rec_dump_on);
    if (on < 0) {
        const char *v = getenv("RUNNER_TEST_REC_DUMP");
        int want = v && *v && strcmp(v, "0") != 0;
        int unread = -1;
        if (atomic_compare_exchange_strong(&rec_dump_on, &unread, want) && want)
            fprintf(stderr, "test seam: RUNNER_TEST_REC_DUMP=%s prints the recurrent fold after every prompt feed\n", v);
        on = atomic_load(&rec_dump_on);
    }
    size_t n = on > 0 ? model_recurrent_blob_bytes(e->m) : 0;
    if (!n) return;
    uint8_t *b = malloc(n);
    if (!b) return;
    if (model_recurrent_blob_save(e->m, b)) {
        fprintf(stderr, "recdump: pos %d words %zu fnv %016llx hex ", e->pos, n / sizeof(float),
                (unsigned long long)kv_dump_hash(b, n));
        for (size_t i = 0; i < n; i++) fprintf(stderr, "%02x", b[i]);
        fputc('\n', stderr);
    } else {
        fprintf(stderr, "recdump: pos %d not read: the fold could not be saved\n", e->pos);
    }
    free(b);
}

static float *engine_feed_inner(engine *e, const int32_t *toks, int n);
// R3.60: a feed is the prompt's prefill pass whatever its width, so on a
// CPU-only run every product of it takes the batch route (model.c mv_rows)
// and the KV rows do not depend on -b (from 2 up), on where the chunks fall,
// or on how much of the prompt a cache kept. A GPU run keeps its routes, its
// CPU-resident layers and host experts included. -b 1 is not a prefill pass:
// it reads the prompt one token per forward on the decode route, the
// trainer's taped forward bit for bit, which the GRPO loop's -b 1 server is
// held to (tests/test_rollout_identity.py, tests/test_kv_f32.py).
void engine_fault_clear(engine *e) {
    e->fwd_failed = false;
    e->oom = false;
}

float *engine_feed(engine *e, const int32_t *toks, int n) {
    engine_fault_clear(e);
    uint64_t r = stamp_rows(e);
    e->m->prefill_pass = engine_prompt_prefill(e);
    float *lg = engine_feed_inner(e, toks, n);
    unstamp_if_moved(e, r);
    e->m->prefill_pass = false;
    if (lg) rec_dump(e);
    return lg;
}

// R4.48.22.2: a prompt's prefill in the shape every recurrent fold is built in, for a completion and for a pinned
// context alike (completion.c; server.c context_pin_prompt): tokens [keep, mark_at), the fold marked there (at the
// anchor when it lies inside the prompt, else one token short of its end), the rest of the prompt up to its last
// token, then the last token alone. A fold's bits depend on these shapes wherever a backend's prefill chunk is not its
// decode step's bits: the Metal backend's prefill GEMM is a tolerance class against its decode matvec by design
// (metal.m enc_mv_n), and a pin fed as one batch answered differently from the automatic tier there (nemotron-H
// 4.7e-7, lfm2 more), as it did under a T3 build on CUDA (qwen4exp 4.8e-7); the CPU and a default CUDA build were
// bit-equal. One helper builds both, so they cannot drift. The last token's logits, or NULL.
float *engine_feed_prompt(engine *e, const int32_t *toks, int keep, int n, int anchor) {
    engine_fault_clear(e);
    if (n < 2 || keep < 0 || keep >= n) return NULL;
    const int last = n - 1;
    const bool at_anchor = anchor >= keep && anchor < last;
    const int mark_at = at_anchor ? anchor : last;
    bool ok = mark_at == keep ||   // resumed at the mark: nothing before it to feed
              engine_feed(e, toks + keep, mark_at - keep) != NULL;
    if (ok && at_anchor) engine_mark_anchor(e);
    else if (ok) engine_mark_turn(e);
    // the generation prompt, up to its last token
    if (ok && mark_at < last) ok = engine_feed(e, toks + mark_at, last - mark_at) != NULL;
    return ok ? engine_feed(e, toks + last, 1) : NULL;
}

// the decode step's route: prefill_pass stays false (engine.h)
float *engine_feed_solo(engine *e, int32_t tok) {
    engine_fault_clear(e);
    uint64_t r = stamp_rows(e);
    float *lg = engine_feed_inner(e, &tok, 1);
    unstamp_if_moved(e, r);
    return lg;
}

static float *engine_feed_inner(engine *e, const int32_t *toks, int n) {
    float *logits = NULL;
    model_t *m = e->m;
    kv_dump_config();
    int fed_from = e->pos;
    if (e->pos + n <= m->n_ctx) rope_reach(e, e->pos + n);
    for (int i = 0; i < n; ) {
        int chunk = n - i < m->n_batch ? n - i : m->n_batch;
        if (e->pos + chunk > m->n_ctx) return NULL;
        bool last = (i + chunk == n);
        if (e->hist) memcpy(e->hist + e->pos, toks + i, sizeof(int32_t) * chunk);
        logits = model_forward_batch(m, toks + i, chunk, e->pos, last);
        // a failed forward is not a full context: stop here, said, rather than
        // feed the later chunks into it. The device's failure is its own
        // (the instance computes no more rows); any other is the allocation's.
        if (!logits && model_forward_errored(m)) {
            if (model_forward_failed(m)) e->fwd_failed = true;
            else e->oom = true;
            return NULL;
        }
        if (e->mtp_on)
            for (int j = 0; j < chunk; j++) {
                model_mtp_feed(m, toks[i + j]);
                model_mtp_note_row(m, j);
            }
        // The prompt does NOT enter the repeat-penalty window. It used to, and a
        // prompt carrying a tool schema then held exactly the tokens a call must
        // re-type (`=`, `amount`, `from_currency`): under the generic preset's
        // penalty every sampled call on /v1/completions degenerated while greedy
        // stayed perfect (2026-09-15; granite-4.1-3b Q8_0, 0 of 8 exact at 1.10,
        // 8 of 8 at 1.0). The window holds what the model generated, which is
        // the repetition the penalty exists to discourage; tests/test_penalty_window.c.
        e->pos += chunk;
        i += chunk;
        if (e->stat_feed) atomic_fetch_add(e->stat_feed, chunk);
        if (e->progress && n > 512 && (i % 512 < m->n_batch || last))
            fprintf(stderr, "\rprompt: %d/%d tokens%s", i, n, last ? "\n" : "");
        // Between chunks, never inside one: a chunk is one model_forward_batch
        // and splitting that is the backend's business, not this loop's. Not
        // after the last chunk either -- the caller still owns the turn when
        // engine_feed returns, and releasing it here would leave the pairing
        // to be reasoned about at every call site instead of one.
        if (!last && test_prefill_delay_ms()) plat_sleep_ms(test_prefill_delay_ms());
        if (!last && e->stop && e->stop(e->stop_ud)) return NULL;
        if (!last && e->prefill_yield) e->prefill_yield(e->prefill_ud);
    }
    if (atomic_load(&kv_dump_pos) >= 0) kv_dump(e, fed_from, e->pos);
    return logits;
}

// noinline: one compiled copy is the whole point (engine.h)
__attribute__((noinline))
float engine_logsumexp(const float *logits, int n) {
    float mx = logits[0];
    for (int i = 1; i < n; i++) if (logits[i] > mx) mx = logits[i];
    double sum = 0;
    for (int i = 0; i < n; i++) { sum += expf(logits[i] - mx); PM_IN_ORDER(sum); }
    return mx + logf((float)sum);
}

float *engine_score_prompt(engine *e, const int32_t *toks, int n, int top_n,
                           prompt_scores *ps) {
    memset(ps, 0, sizeof *ps);
    engine_fault_clear(e);
    if (n < 1 || top_n < 0) return NULL;
    ps->n = n;
    ps->top_n = top_n;
    ps->lp = calloc((size_t)n, sizeof *ps->lp);
    ps->rank = calloc((size_t)n, sizeof *ps->rank);
    ps->top = top_n ? calloc((size_t)n * (size_t)top_n, sizeof *ps->top) : NULL;
    if (!ps->lp || !ps->rank || (top_n && !ps->top)) {
        prompt_scores_free(ps);
        return NULL;
    }
    engine_reset(e);
    e->scored_from = 0;   // every row below is a solo feed's (R3.60)
    // R4.40: the prompt is scored as one sequence of n tokens, on the
    // LongRoPE set that length takes from its first position
    model_rope_for_len(e->m, n);
    int V = e->m->n_vocab;
    float *logits = NULL;
    for (int i = 0; i < n; i++) {
        // the same between-chunk courtesies engine_feed extends, per token
        if (i && e->stop && e->stop(e->stop_ud)) logits = NULL;
        else logits = engine_feed_solo(e, toks[i]);
        if (!logits) { prompt_scores_free(ps); return NULL; }
        if (i + 1 == n) break;
        if (e->prefill_yield && (i & 63) == 63) e->prefill_yield(e->prefill_ud);
        // the one normalizer --score and decode-time logprobs also divide by
        float lse = engine_logsumexp(logits, V);
        int32_t want = toks[i + 1];
        float lw = logits[want] - lse;
        // ranked in logprob space, the space the alternatives are listed in
        int above = 0;
        for (int v = 0; v < V; v++) above += logits[v] - lse > lw;
        ps->lp[i + 1] = lw;
        ps->rank[i + 1] = above + 1;
        if (!top_n) continue;
        lp_alt *top = ps->top + (size_t)(i + 1) * top_n;
        int filled = 0;
        for (int v = 0; v < V; v++) {
            float lp = logits[v] - lse;
            if (filled == top_n && lp <= top[filled - 1].lp) continue;
            int j = filled < top_n ? filled++ : top_n - 1;
            while (j > 0 && top[j - 1].lp < lp) { top[j] = top[j - 1]; j--; }
            top[j].id = v; top[j].lp = lp;
        }
        for (int j = filled; j < top_n; j++) { top[j].id = -1; top[j].lp = 0; }
    }
    return logits;
}

void prompt_scores_free(prompt_scores *ps) {
    free(ps->lp);
    free(ps->rank);
    free(ps->top);
    memset(ps, 0, sizeof *ps);
}

// Advance a tag-prefix match by one byte, retaining the longest suffix that
// can still begin the tag. Tags are tiny, so the direct overlap check keeps
// this state self-contained without another allocation or public parser API.
static int tag_advance(const char *tag, int match, char c) {
    int tl = (int)strlen(tag);
    int max = match + 1 < tl ? match + 1 : tl;
    for (int k = max; k > 0; k--) {
        int start = match + 1 - k;
        bool same = true;
        for (int j = 0; j < k; j++) {
            int at = start + j;
            char got = at < match ? tag[at] : c;
            if (got != tag[j]) { same = false; break; }
        }
        if (same) return k;
    }
    return 0;
}

// A token that is nothing but insignificant whitespace is rejected under a
// schema: always legal JSON, it stays in the candidate set at every position
// and an unsure model emits runs of it until -n is exhausted. Whitespace is
// optional wherever it is legal, so refusing it removes no reachable
// document; inside a string it is content (sval_ws_is_content).
// debug_tokens is read once per process, not once per sampled token: both
// decoders call it inside their token loop. NULL against set is the whole
// test, so RUNNER_DEBUG_TOKENS=0 still enables the trace.
static bool debug_tokens(void) {
    static _Atomic int on = -1;
    if (on < 0) on = getenv("RUNNER_DEBUG_TOKENS") ? 1 : 0;
    return on == 1;
}

static bool all_insignificant_ws(const sval *sv, const char *bytes, int n) {
    // RUNNER_SCHEMA_ALLOW_WS=1 restores the old behaviour, so the effect can
    // be A/B'd in one binary rather than across two builds -- the only way
    // this project has found to keep a before/after honest.
    static _Atomic int allow = -1;
    if (allow < 0) {
        const char *e = getenv("RUNNER_SCHEMA_ALLOW_WS");
        allow = e && *e && strcmp(e, "0") ? 1 : 0;
    }
    if (allow) return false;
    if (n <= 0 || sval_ws_is_content(sv)) return false;
    for (int i = 0; i < n; i++) {
        char c = bytes[i];
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') return false;
    }
    return true;
}

// Record payload bytes so the validator can be re-seated on a prefix of them.
// A failure to grow simply stops recording: the buffer exists to make a stop
// match honest, and losing it must degrade that one behaviour rather than end
// a generation that is otherwise fine.
static void cdoc_put(engine *e, const char *bytes, int n) {
    if (!e->cdoc_rec || n <= 0) return;
    if (e->cdoc_n > INT_MAX - n) { e->cdoc_rec = false; return; }
    if (e->cdoc_n + n > e->cdoc_cap) {
        int cap = e->cdoc_cap ? e->cdoc_cap : 512;
        while (cap < e->cdoc_n + n) {
            if (cap > (1 << 26)) { e->cdoc_rec = false; return; }
            cap *= 2;
        }
        char *p = realloc(e->cdoc, (size_t)cap);
        if (!p) { e->cdoc_rec = false; return; }
        e->cdoc = p;
        e->cdoc_cap = cap;
    }
    memcpy(e->cdoc + e->cdoc_n, bytes, (size_t)n);
    e->cdoc_n += n;
}

// The recording is per generation, not per engine: it is dead weight between
// requests, and freeing it here is what keeps every teardown path that frees
// only e->hist correct.
static void cdoc_release(engine *e) {
    free(e->cdoc);
    e->cdoc = NULL;
    e->cdoc_n = e->cdoc_cap = 0;
    e->cdoc_rec = true;
}

// The validator is fed through a copy so a token whose last byte is illegal
// does not leave it half-consumed. On a scratch engine the caller's copy
// already pays for that protection, and paying twice is what constrained
// decoding costs: the sampler probes this once per candidate token, and the
// copies measured 6.6x the validation they protected.
static bool constraint_payload_feed(engine *e, bool schema,
                                    const char *bytes, int n) {
    if (schema) {
        if (all_insignificant_ws(&e->sv, bytes, n)) return false;
        if (e->constraint_scratch) return sval_feed(&e->sv, bytes, n);
        sval tmp = e->sv;
        if (!sval_feed(&tmp, bytes, n)) return false;
        e->sv = tmp;
    } else {
        if (e->constraint_scratch) return jsonv_feed(&e->jv, bytes, n);
        jsonv tmp = e->jv;
        if (!jsonv_feed(&tmp, bytes, n)) return false;
        e->jv = tmp;
    }
    cdoc_put(e, bytes, n);
    return true;
}

// Would these bytes survive the payload validator? The question
// constraint_payload_feed answers, asked without changing anything. Probing a
// candidate token needs only a scratch validator, not an engine copy: the
// trial APIs carry just the live part of one (about 300 bytes against 2,928).
static bool constraint_payload_trial(const engine *e, bool schema,
                                     const char *bytes, int n) {
    if (schema) {
        if (all_insignificant_ws(&e->sv, bytes, n)) return false;
        sval scratch;
        return sval_trial(&e->sv, &scratch, bytes, n);
    }
    jsonv scratch;
    return jsonv_trial(&e->jv, &scratch, bytes, n);
}

static void constraint_payload_reset(engine *e, bool schema) {
    if (schema) sval_init(&e->sv, e->schema);
    else        jsonv_init(&e->jv);
    e->cdoc_n = 0;
}

// Feed one decoded token through the optional thinking prelude and then the
// JSON/schema validator. On success, *visible is the first byte belonging to
// the constrained payload, or -1 when this token is entirely prelude/tag.
// The function mutates only its engine argument, so sample lookahead calls it
// on a shallow engine copy and acceptance calls it on the real engine.
static bool constraint_feed(engine *e, bool schema, const char *bytes, int n,
                            int *visible) {
    *visible = -1;
    if (e->constraint_phase == CP_OUTPUT) {
        if (!constraint_payload_feed(e, schema, bytes, n)) return false;
        *visible = 0;
        return true;
    }

    if (e->constraint_phase == CP_AFTER_THINK) {
        e->constraint_phase = CP_OUTPUT;
        if (!constraint_payload_feed(e, schema, bytes, n)) return false;
        *visible = 0;
        return true;
    }

    const char *open = e->m->think_open;
    const char *close = e->m->think_close;
    if (e->constraint_phase == CP_THINK) {
        int cl = (int)strlen(close);
        for (int i = 0; i < n; i++) {
            e->constraint_close_match = tag_advance(
                close, e->constraint_close_match, bytes[i]);
            if (e->constraint_close_match != cl) continue;
            e->constraint_phase = CP_OUTPUT;
            e->constraint_close_match = 0;
            constraint_payload_reset(e, schema);
            int at = i + 1;
            if (at < n && !constraint_payload_feed(e, schema, bytes + at, n - at))
                return false;
            if (at < n) *visible = at;
            return true;
        }
        return true;
    }

    // CP_PROBE keeps both safe starts alive: a direct constrained payload, or
    // optional leading whitespace followed by the declared opening tag.
    // Once a token was taken on the tag path ALONE its bytes are not in the
    // payload validator, so the payload path is dead: admitting it later let
    // a model write `<` (the first byte of <think>) and then `{`, and the
    // strict-schema document went out as `<{"name": ...` (Qwen3-Coder-30B,
    // the family sweep, 2026-10-02).
    bool payload_ok = !e->constraint_payload_dead;
    sval sv = e->sv;
    jsonv jstate = e->jv;
    if (payload_ok) {
        if (schema) payload_ok = sval_feed(&sv, bytes, n);
        else        payload_ok = jsonv_feed(&jstate, bytes, n);
    }

    int ol = (int)strlen(open);
    bool tag_ok = e->constraint_tag_possible;
    int match = e->constraint_tag_match;
    // A tag that itself begins with whitespace (Muse's ` to=self`) is matched
    // from its first byte: skipping "leading whitespace" there consumed the
    // tag's own space and the probe mismatched on the next byte, so the
    // model's self-addressed turn under tool_choice auto was never
    // recognised as a thinking prelude (the lab, 2026-09-16: the served turn
    // ended inside the self turn the model had chosen).
    bool open_ws = open[0] == ' ' || open[0] == '\n' || open[0] == '\r' || open[0] == '\t';
    for (int i = 0; tag_ok && i < n; i++) {
        char c = bytes[i];
        if (match == 0 && !open_ws && (c == ' ' || c == '\n' || c == '\r' || c == '\t'))
            continue;
        if (c != open[match]) { tag_ok = false; break; }
        match++;
        if (match != ol) continue;

        e->constraint_phase = CP_THINK;
        e->constraint_saw_think = true;
        e->constraint_tag_possible = false;
        e->constraint_tag_match = 0;
        e->constraint_close_match = 0;
        constraint_payload_reset(e, schema);
        int sub = -1;
        if (i + 1 < n &&
            !constraint_feed(e, schema, bytes + i + 1, n - i - 1, &sub))
            return false;
        if (sub >= 0) *visible = i + 1 + sub;
        return true;
    }

    if (!payload_ok && !tag_ok) return false;
    if (payload_ok) {
        if (schema) e->sv = sv;
        else        e->jv = jstate;
        // CP_PROBE feeds the payload validator directly rather than through
        // constraint_payload_feed, so the recording has to be made here too --
        // otherwise a document that started without a thinking prelude is
        // untruncatable.
        cdoc_put(e, bytes, n);
    }
    else if (match > 0) e->constraint_payload_dead = true;
    e->constraint_tag_possible = tag_ok;
    e->constraint_tag_match = tag_ok ? match : 0;
    if (!tag_ok) {
        e->constraint_phase = CP_OUTPUT;
        *visible = 0;
    }
    // Ambiguous leading whitespace is deliberately held back. It is optional
    // JSON whitespace if the payload wins, and prelude whitespace otherwise.
    return true;
}

static bool constraint_done(const engine *e, bool schema) {
    return e->constraint_phase == CP_OUTPUT &&
           (schema ? e->sv.done : e->jv.done);
}

bool engine_constraint_complete(const engine *e) {
    // A decoded-empty stop token completes the free-text tail without
    // sending the sentinel through the byte validator. Keep a finished
    // call even if the earlier reasoning prelude reached its limit.
    if (e->schema) return constraint_done(e, true) ||
        (((const snode *)e->schema)->no_auto_close && e->hit_stop &&
         e->constraint_phase == CP_OUTPUT && sval_at_raw_tail(&e->sv));
    return e->json_mode && constraint_done(e, false);
}

// A protocol token the model was trained on (Muse's <|message|>, <|start|>)
// decodes to no bytes, so the byte machine never observes it, yet the atem
// automata spell those markers as literals. Without this the model must type
// its protocol out as text, which is off-distribution (greedy decoding loops
// "<|message|>" to the token limit). Accept a decoded-empty token when
// feeding its raw vocabulary spelling would advance the machine, and refuse
// it while the machine consumes free content (a raw scalar, a JSON string).
// Stop tokens are excluded: constraint_token_ok's raw-tail rule owns them.
static bool constraint_spelling_ok(engine *e, int id, bool schema) {
    if (!schema || (e->constraint_phase != CP_OUTPUT &&
                    !(e->constraint_phase == CP_PROBE && !e->constraint_payload_dead)))
        return false;
    if (is_stop(e, id)) return false;
    const char *sp = tok_raw(e->tok, id);
    if (!sp || !*sp) return false;
    // Inside free content a protocol marker is corruption, with one
    // exception: a raw frame that carries a handoff marker (Gemma 4's prose
    // branch hands off at `<|tool_call>call:`), where the model's own
    // control token IS the syntax that leaves the prose for the call.
    // (sval_in_free_content, not sval_ws_is_content: the latter is also true
    // at whitespace-significant PROTOCOL positions, the whole atem header,
    // and refused Muse's own `<|message|>` after the recipient name)
    int splen = (int)strlen(sp);
    if (sval_in_free_content(&e->sv) &&
        !sval_raw_marker_opens(&e->sv, sp, splen)) return false;
    if (!constraint_payload_trial(e, true, sp, splen)) return false;
    // Inkling frames terminate raw blocks with a single control token:
    // reject a non-sentinel control token absorbed as raw/string content
    // across a lazy SN_SEQ/SN_COND boundary before SN_RAW is pushed.
    if (e->schema && ((const snode *)e->schema)->has_control_sentinel) {
        sval t = e->sv;
        t.trial = true;
        if (!sval_feed(&t, sp, splen)) return false;
        if (!t.done && t.depth > 0 && sval_in_free_content(&t)) {
            const sframe *tf = &t.stack[t.depth - 1];
            if (!tf->node || tf->node->kind != SN_RAW || (tf->sub == 0 && tf->lit_pos == 0))
                return false;
        }
    }
    return true;
}

// validity filter for constrained mode. Before a declared thinking block
// closes, ordinary tokens are allowed; stop/control tokens remain valid only
// inside that prelude or after the constrained payload is complete.
enum { MASK_MEMO_SLOTS = 16, MASK_MEMO_KEY_CAP = 1024 };
typedef struct {
    uint64_t     schema_uid;
    const tokenizer *tok;
    int          n_vocab;
    size_t       key_len;
    uint64_t     lru_tick;
    uint8_t      key[MASK_MEMO_KEY_CAP];
    uint32_t    *bits;   // 2 bits per token id: 0 = unknown, 2 = false, 3 = true
} mask_memo_slot;

struct engine_mask_memo {
    uint64_t       tick;
    int            armed_slot;
    mask_memo_slot slots[MASK_MEMO_SLOTS];
};

static void mask_memo_free(engine *e) {
    if (!e || !e->mask_memo) return;
    for (int i = 0; i < MASK_MEMO_SLOTS; i++)
        free(e->mask_memo->slots[i].bits);
    free(e->mask_memo);
    e->mask_memo = NULL;
}

static void mask_memo_arm(engine *e) {
    if (!e) return;
    if (e->mask_memo) e->mask_memo->armed_slot = -1;
    const snode *root = (const snode *)e->schema;
    if (!root || !root->uid || e->constraint_phase != CP_OUTPUT || e->sv.done ||
        e->constraint_scratch || !e->m || e->m->n_vocab <= 0 || !e->tok)
        return;
    uint8_t key[MASK_MEMO_KEY_CAP];
    // Prefix the packed validator state with request stop/prelude flags that constraint_token_ok reads.
    if (e->n_stop < 0 || e->n_req_stop < 0) return;
    size_t s1 = (size_t)e->n_stop * sizeof(int);
    size_t s2 = (size_t)e->n_req_stop * sizeof(int);
    size_t hdr = sizeof(bool) + sizeof(int) * 2 + s1 + s2;
    if (hdr >= sizeof(key)) return;
    uint8_t *kp = key;
    memcpy(kp, &e->prelude_exhausted, sizeof(bool)); kp += sizeof(bool);
    memcpy(kp, &e->n_stop, sizeof(int)); kp += sizeof(int);
    if (s1) { memcpy(kp, e->stop_ids, s1); kp += s1; }
    memcpy(kp, &e->n_req_stop, sizeof(int)); kp += sizeof(int);
    if (s2) { memcpy(kp, e->req_stop_ids, s2); kp += s2; }
    size_t sv_len = sval_memo_pack(&e->sv, key + hdr, sizeof(key) - hdr);
    if (!sv_len) return;
    size_t klen = hdr + sv_len;

    if (!e->mask_memo) {
        e->mask_memo = calloc(1, sizeof(*e->mask_memo));
        if (!e->mask_memo) return;
        e->mask_memo->armed_slot = -1;
    }
    struct engine_mask_memo *mm = e->mask_memo;
    int V = e->m->n_vocab;
    size_t words = ((size_t)V * 2u + 31u) / 32u;
    int victim = 0;
    for (int i = 0; i < MASK_MEMO_SLOTS; i++) {
        mask_memo_slot *sl = &mm->slots[i];
        if (sl->schema_uid == root->uid && sl->tok == e->tok && sl->n_vocab == V &&
            sl->key_len == klen && !memcmp(sl->key, key, klen) && sl->bits) {
            sl->lru_tick = ++mm->tick;
            mm->armed_slot = i;
            return;
        }
        if (sl->lru_tick < mm->slots[victim].lru_tick) victim = i;
    }
    mask_memo_slot *sl = &mm->slots[victim];
    if (!sl->bits || sl->n_vocab != V) {
        uint32_t *nb = calloc(words, sizeof(uint32_t));
        if (!nb) return;
        free(sl->bits);
        sl->bits = nb;
    } else {
        memset(sl->bits, 0, words * sizeof(uint32_t));
    }
    sl->schema_uid = root->uid;
    sl->tok = e->tok;
    sl->n_vocab = V;
    sl->key_len = klen;
    memcpy(sl->key, key, klen);
    sl->lru_tick = ++mm->tick;
    mm->armed_slot = victim;
}

static void mask_memo_disarm(engine *e) {
    if (e && e->mask_memo) e->mask_memo->armed_slot = -1;
}

static bool constraint_token_ok_uncached(engine *e, int id, bool schema) {
    // Stop and control tokens are valid only inside a declared thinking
    // prelude or once the constrained payload is complete. (Refusing a STOP in
    // CP_THINK too is unmeasured and not done.) After a closed thinking block
    // (CP_AFTER_THINK) the payload is owed:
    //  - a STOP is refused, whoever closed the block: with prose masked it is
    //    the likeliest token left, and the turn would end with empty content;
    //  - other control tokens are still the model's where it closed the block
    //    itself (Muse goes on in its protocol's control tokens before the
    //    payload). Where the engine closed it (the cap, gen_consume) the only
    //    control admitted is the model's own close tag, once (taking it moves the
    //    phase on, constraint_control_accept).
    if (is_stop(e, id) || tok_is_control(e->tok, id))
        return e->constraint_phase == CP_THINK ||
               (e->constraint_phase == CP_AFTER_THINK && !is_stop(e, id) &&
                (!e->prelude_exhausted || id == e->think_end_id ||
                 id == e->think_close_control)) ||
               constraint_done(e, schema) ||
               // A trailing raw value (Muse's to=user free-text answer) can
               // only ever end at the model's own stop token: its byte
               // sentinel is the SPELLED stop marker, which the token
               // decodes to no bytes. A stop there is the answer's natural
               // end; refusing it forced every such answer to burn the whole
               // token budget and finish "length". Controls that are not
               // stops stay refused — a turn header mid-answer is corruption.
               (is_stop(e, id) && schema &&
                e->constraint_phase == CP_OUTPUT &&
                sval_at_raw_tail(&e->sv)) ||
               constraint_spelling_ok(e, id, schema);
    char buf[512];
    int n = tok_decode(e->tok, id, buf, sizeof(buf));
    if (n == 0)
        return e->constraint_phase == CP_THINK ||
               constraint_done(e, schema) ||
               constraint_spelling_ok(e, id, schema);
    // Inside the payload -- every step of an ordinary constrained generation
    // -- constraint_feed is exactly one payload feed, so ask that directly.
    // The engine copy below exists for the prelude phases, which have engine
    // state (tag match, phase) to advance; the payload phase has none.
    if (e->constraint_phase == CP_OUTPUT)
        return constraint_payload_trial(e, schema, buf, n);
    engine tmp = *e;
    tmp.cdoc_rec = false;   // shallow copy: it must not touch e's recording
    tmp.constraint_scratch = true;  // ...and may be fed in place, being one
    tmp.sv.trial = true;            // a trial: it dies here, so its pattern
                                    // automaton states are not kept (R2.18)
    int visible;
    return constraint_feed(&tmp, schema, buf, n, &visible);
}

static bool constraint_token_ok(engine *e, int id, bool schema) {
    struct engine_mask_memo *mm = e ? e->mask_memo : NULL;
    if (schema && mm && mm->armed_slot >= 0 && !e->constraint_scratch) {
        mask_memo_slot *sl = &mm->slots[mm->armed_slot];
        if (id >= 0 && id < sl->n_vocab && sl->bits) {
            size_t wi = (size_t)id >> 4;
            unsigned sh = (unsigned)(id & 15) * 2u;
            uint32_t st = (sl->bits[wi] >> sh) & 3u;
            if (st >= 2u) return st == 3u;
            bool ans = constraint_token_ok_uncached(e, id, true);
            sl->bits[wi] |= (ans ? 3u : 2u) << sh;
            return ans;
        }
    }
    return constraint_token_ok_uncached(e, id, schema);
}

// See engine.h. Replay, not rollback: the validator has no un-feed, but it is
// a deterministic byte machine, so re-seating it on the delivered prefix of a
// document it already accepted reproduces exactly the state the model would
// have been in had it stopped there.
int engine_constraint_truncate(engine *e, int n) {
    if (!e || n <= 0 || (!e->schema && !e->json_mode)) return 0;
    // Nothing was recorded (an allocation failure, or no payload yet), so
    // there is no state to re-seat and the old behaviour stands.
    if (!e->cdoc_rec || e->cdoc_n <= 0) return 0;
    if (n > e->cdoc_n) n = e->cdoc_n;
    int keep = e->cdoc_n - n;
    bool schema = e->schema != NULL;
    constraint_payload_reset(e, schema);   // clears cdoc_n
    if (keep > 0) {
        // Fed directly rather than through constraint_payload_feed: the
        // whitespace suppression there is a rule about which TOKENS a
        // constrained model may sample, and replay must reproduce the bytes
        // the validator actually saw, not re-apply that rule to them.
        bool ok = schema ? sval_feed(&e->sv, e->cdoc, keep)
                         : jsonv_feed(&e->jv, e->cdoc, keep);
        if (ok) e->cdoc_n = keep;
        else constraint_payload_reset(e, schema); // unreachable: a prefix of an
                                                  // accepted document is accepted
    }
    return n;
}

static bool schema_ok(void *ud, int id) {
    return constraint_token_ok(ud, id, true);
}

static bool json_ok(void *ud, int id) {
    return constraint_token_ok(ud, id, false);
}

// R4.12.16: the reasoning budget forces its close through the SAMPLER rather
// than by injecting a token, so both the solo step and the speculative walk
// get it for free and a forced close is an ordinary sampled token everywhere
// downstream (hist, KV, penalty window, logprobs, the constraint layer, the
// splitter). While think_forcing is set exactly one token is legal, which is
// what sample_pick then returns; the constraint filter still runs on every
// other token, so a schema-constrained run keeps its guarantees.
static bool budget_ok(void *ud, int id) {
    engine *e = ud;
    // While the close is being forced exactly one token is legal: the next
    // one in the queue (the transition sentence, then the close token).
    if (e->think_forcing && e->think_force_at < e->think_force_n)
        return id == e->think_force[e->think_force_at];
    if (e->schema)    return constraint_token_ok(e, id, true);
    if (e->json_mode) return constraint_token_ok(e, id, false);
    return true;
}

// The filter a generation runs under, chosen ONCE per walk: a budget that can
// fire mid-turn has to be in the pointer from the start.
static sample_ok_fn engine_sample_filter(engine *e) {
    // Any mechanism that can arm a forced close needs the filter in the
    // pointer from the start, because the walk caches it: the budget and the
    // loop guard both do. Gating on the budget alone left the guard arming a
    // close that nothing enforced, so the loop ran on to the token limit.
    if ((e->think_budget > 0 || e->loop_guard) && e->think_end_id >= 0)
        return budget_ok;
    return e->schema ? schema_ok : e->json_mode ? json_ok : NULL;
}

// Sample one token, under the reasoning channel's own knobs when the turn is
// a reasoning turn and the caller asked for them (R4.12.17). The swap is
// around sample_pick alone: the penalty WINDOW, the constraint filter and
// every accounting path are untouched, so a request that sets nothing behaves
// exactly as before, and a constrained payload -- which is never inside a
// reasoning turn -- keeps the sampler it was given.
// `t` is the position the picked token will occupy: hist[0..t) is the
// sequence before it, which the watermark's context is read from (R1.8.1).
static int engine_pick(engine *e, float *logits, int n_vocab,
                       sample_ok_fn ok, int t) {
    sampler *s = e->smp;
    if (e->wm_prepare) e->wm_prepare(e->wm_ud, s, e->hist, e->gen_start, t);
    int tok;
    // The hex digits of a \uXXXX escape in a constrained string are picked
    // greedily. A code point is not a place for variety, and sampling it is
    // where a small model slips: granite-4.1-3b Q8_0 at temperature 0.8
    // wrote "Å" as \u00a5 or \u00a1 in 23 of 60 tool calls, a digit off
    // the \u00c5 it wrote in the other 36. Only the digits: the choice to
    // escape at all, and everything else in the string, stay the sampler's.
    bool hex = s->temp > 0 && ok && e->constraint_phase == CP_OUTPUT &&
               (e->schema ? sval_in_u_escape(&e->sv)
                          : e->json_mode && jsonv_in_u_escape(&e->jv));
    if (ok) mask_memo_arm(e);
    if (hex) {
        float t0 = s->temp;
        s->temp = 0;
        tok = sample_pick(s, logits, n_vocab, ok, e);
        s->temp = t0;
    } else if (!e->think_smp || !e->think_on) {
        tok = sample_pick(s, logits, n_vocab, ok, e);
    } else {
        float t0 = s->temp, p0 = s->top_p, m0 = s->min_p;
        int k0 = s->top_k;
        s->temp = e->think_temp; s->top_p = e->think_top_p;
        s->min_p = e->think_min_p; s->top_k = e->think_top_k;
        tok = sample_pick(s, logits, n_vocab, ok, e);
        s->temp = t0; s->top_p = p0; s->min_p = m0; s->top_k = k0;
    }
    if (ok) mask_memo_disarm(e);
    s->reweight = NULL;
    s->reweight_ud = NULL;
    return tok;
}

// Arm a forced close of the reasoning turn: the request's transition
// sentence (already tokenized, possibly empty) and then the close token. The
// budget and the loop guard both end a turn this way, so the model writes its
// own next header and everything downstream sees ordinary generation.
static void think_arm_close(engine *e) {
    if (e->think_forcing || e->think_end_id < 0) return;
    int k = 0;
    for (; k < e->think_msg_n && k < THINK_FORCE_MAX - 1; k++)
        e->think_force[k] = e->think_msg[k];
    e->think_force[k++] = (int32_t)e->think_end_id;
    e->think_force_n = k;
    e->think_force_at = 0;
    e->think_forcing = true;
    e->think_forced = true;
}

// The loop guard's detector: does the generated suffix end in `repeats`
// back-to-back copies of one span of at least `span` tokens, inside the last
// `window`? Terminal-periodic by construction, so it fires at the moment the
// repetition becomes undeniable rather than on a span that merely occurred
// twice somewhere earlier. The prompt is never examined: a document that
// legitimately repeats itself is not this model's doing.
static bool loop_detected(const engine *e) {
    // The window is hist[gen_start, pos), which is the generated text UP TO
    // but not including the token just emitted: it is written at hist[pos]
    // when the step completes, after this runs. So the guard fires one token
    // after the repetition becomes complete, which costs a token and keeps
    // this off the hot path's ordering.
    if (!e->hist) return false;
    int n = e->pos - e->gen_start;          // generated tokens so far
    if (n <= 0) return false;
    int w = n < e->loop_window ? n : e->loop_window;
    const int32_t *tail = e->hist + e->pos - w;
    int max_p = w / e->loop_repeats;
    for (int p = e->loop_span; p <= max_p; p++) {
        // cheap rejection first: the last token must equal the one a period
        // back, which kills nearly every p without touching the rest
        if (tail[w - 1] != tail[w - 1 - p]) continue;
        bool same = true;
        for (int i = 0; i < p * (e->loop_repeats - 1) && same; i++) {
            int at = w - 1 - i;
            if (tail[at] != tail[at - p]) same = false;
        }
        if (same) return true;
    }
    return false;
}

// Track whether generation is inside a reasoning turn and how many tokens it
// has spent there, then arm the force when the budget is gone. Called after
// every emitted token with that token's decoded bytes (empty for a control
// token). Three signals, in the order they are authoritative:
//   - the reasoning-close TOKEN (Muse's <|eom|>, decoded-empty) closes;
//   - under a constraint the phase machine already knows (CP_THINK);
//   - unconstrained, the architecture's think_open / think_close strings are
//     matched in the decoded stream, the same pair the chat splitter uses.
static void think_track(engine *e, int tok, const char *bytes, int n) {
    // Every consumer of think_on needs this to run: the budget, the
    // reasoning sampler and the loop guard. Gating it on the budget alone
    // left think_on stuck true for a chat request that primed the reasoning
    // turn, so the reasoning sampler kept applying after the turn closed.
    if (e->think_end_id < 0) return;
    if (e->think_budget <= 0 && !e->think_smp && !e->loop_guard) return;
    // A forced close in flight: walk the queue as its tokens come back out of
    // the sampler. They are counted as reasoning tokens like any other, so
    // `tokens` in the telemetry is what the turn actually spent.
    if (e->think_forcing && e->think_force_at < e->think_force_n &&
        tok == e->think_force[e->think_force_at])
        e->think_force_at++;
    if (tok == e->think_end_id) {          // the close, forced or the model's
        e->think_on = e->think_forcing = false;
        e->think_force_n = e->think_force_at = 0;
        e->think_open_match = e->think_close_match = 0;
        return;
    }
    if (e->think_start_id >= 0) {
        if (tok == e->think_start_id) {
            e->think_on = true;
            e->think_open_match = e->think_close_match = 0;
        }
    } else if (e->schema || e->json_mode) {
        e->think_on = e->constraint_phase == CP_THINK;
    } else if (e->m->think_open && e->m->think_close) {
        for (int i = 0; i < n; i++) {
            if (!e->think_on) {
                e->think_open_match = tag_advance(e->m->think_open,
                                                  e->think_open_match, bytes[i]);
                if (e->think_open_match == (int)strlen(e->m->think_open)) {
                    e->think_on = true;
                    e->think_open_match = e->think_close_match = 0;
                }
            } else {
                e->think_close_match = tag_advance(e->m->think_close,
                                                   e->think_close_match, bytes[i]);
                if (e->think_close_match == (int)strlen(e->m->think_close)) {
                    e->think_on = false;
                    e->think_open_match = e->think_close_match = 0;
                }
            }
        }
    }
    if (!e->think_on) return;
    // Cumulative over the request: a turn that closes and re-opens does not
    // get a fresh budget, which is what stops a forced close from becoming a
    // loop of short reasoning turns.
    if (e->think_budget > 0 && ++e->think_tokens >= e->think_budget)
        think_arm_close(e);
}

// The loop guard, run after the reasoning tracker so think_on is current.
// Inside a reasoning turn a hit closes the turn the way the budget does; with
// loop_all set, a hit anywhere else ends the turn instead, because there is
// no channel to close and continuing means the caller pays for a repetition
// it did not ask for. A forced close in flight is left alone: its own tokens
// are not a loop.
static void loop_guard_check(engine *e) {
    if (!e->loop_guard || e->think_forcing) return;
    if (!e->think_on && !e->loop_all) return;
    if (!loop_detected(e)) return;
    e->loop_hits++;
    // Past the cap the turn is not closed again: a model that re-enters
    // reasoning and loops after every close would otherwise be closed
    // forever, which spends the caller's budget more slowly rather than
    // stopping. Ending with "loop" says what happened.
    bool may_close = e->think_on && e->think_end_id >= 0 &&
                     e->loop_hits <= e->loop_max_closes;
    if (may_close) think_arm_close(e);
    else e->loop_stop = true;
}

// RUNNER_SCHEMA_TRACE=1: one line per accepted token showing what the
// constraint layer did with it -- phase, visible offset, validator depth and
// done flag, and the decoded bytes. Added 2026-08-07 after two hypotheses
// about a "generation stops with no payload" defect were both wrong from
// reading the code alone; the first trace run answered it in one line.
static void schema_trace(const engine *e, bool schema, const char *bytes,
                         int n, int visible, bool fed_ok) {
    static _Atomic int on = -1;
    if (on < 0) {
        const char *v = getenv("RUNNER_SCHEMA_TRACE");
        on = v && *v && strcmp(v, "0") ? 1 : 0;
    }
    if (!on) return;
    char esc[128];
    int k = 0;
    for (int i = 0; i < n && k < (int)sizeof(esc) - 5; i++) {
        unsigned char c = (unsigned char)bytes[i];
        if (c == '\n') { esc[k++] = '\\'; esc[k++] = 'n'; }
        else if (c == '\t') { esc[k++] = '\\'; esc[k++] = 't'; }
        else if (c < 32 || c > 126) k += snprintf(esc + k, sizeof(esc) - k, "\\x%02x", c);
        else esc[k++] = (char)c;
    }
    esc[k] = 0;
    fprintf(stderr, "schema-trace phase=%d n=%d visible=%d fed=%d done=%d "
            "depth=%d bytes=\"%s\"\n",
            e->constraint_phase, n, visible, (int)fed_ok,
            schema ? (int)e->sv.done : (int)e->jv.done,
            schema ? e->sv.depth : 0, esc);
}

// R2.18: a constrained turn that stopped because a pattern automaton hit a
// limit, not because the model ran out of legal tokens, says so: in the
// turn's fault (its finish reason) and once in the log.
static void note_pattern_fault(engine *e) {
    if (!e->schema || e->constraint_fault[0]) return;
    if (sval_pattern_fault(&e->sv, e->constraint_fault, (int)sizeof(e->constraint_fault)))
        fprintf(stderr, "runner: constrained generation stopped: %s\n", e->constraint_fault);
}

static int constraint_accept(engine *e, bool schema, const char *bytes, int n,
                             gen_cb cb, void *ud) {
    int prev_phase = e->constraint_phase;
    int prev_match = e->constraint_tag_match;
    int visible;
    bool fed = constraint_feed(e, schema, bytes, n, &visible);
    schema_trace(e, schema, bytes, n, visible, fed);
    if (!fed) { if (schema) note_pattern_fault(e); return 1; }
    if (e->constraint_phase == CP_PROBE) {
        // Hold back partial think_open prefix bytes while probing so a budget
        // cutoff before think_open completes never leaks a half-spelled tag
        // into the visible constrained payload; leading match==0 whitespace
        // remains optional JSON/prelude whitespace.
        int added_match = e->constraint_tag_match - prev_match;
        int ws_n = n - added_match;
        if (ws_n > 0 && e->emit_think_prelude && cb)
            return cb(ud, bytes, ws_n);
        return 0;
    }
    if (prev_phase == CP_PROBE && prev_match > 0 && cb &&
        (e->constraint_saw_think ? e->emit_think_prelude : true)) {
        int rc = cb(ud, e->m->think_open, prev_match);
        if (rc) return rc;
    }
    // the hidden span is the thinking prelude (tags included); chat serving
    // opts in to receive it so its splitter can surface the reasoning
    int hidden = visible >= 0 ? visible : n;
    if (hidden > 0 && e->emit_think_prelude && cb) {
        int rc = cb(ud, bytes, hidden);
        if (rc) return rc;
    }
    return cb && visible >= 0 && visible < n
             ? cb(ud, bytes + visible, n - visible) : 0;
}

// Close an open prelude and reset the payload validator. The close marker
// goes only to a caller that opted in to the reasoning channel.
static int constraint_finish_think(engine *e, bool schema,
                                   gen_cb cb, void *ud) {
    int rc = 0;
    // Only an OPENED thinking block gets the close-and-swallow treatment.
    // CP_PROBE means the model never opened one — an ambiguous-whitespace
    // prelude, say — and feeding a close tag there injects it into content:
    // measured as `    </think>` (no payload) on the ornith conformance
    // fixture, where the pre-atem behavior was `    {"answer":""}`. From the
    // probe the correct exit is the old silent flip to output.
    if (e->constraint_phase == CP_THINK) {
        if (e->emit_think_prelude && cb && e->m->think_close)
            rc = cb(ud, e->m->think_close, (int)strlen(e->m->think_close));
        e->constraint_phase = CP_AFTER_THINK;
    } else {
        e->constraint_phase = CP_OUTPUT;
    }
    e->constraint_tag_possible = false;
    e->constraint_tag_match = e->constraint_close_match = 0;
    constraint_payload_reset(e, schema);
    return rc;
}

static int constraint_control_accept(engine *e, int tok, bool schema,
                                     gen_cb cb, void *ud) {
    if (tok != e->think_end_id && tok != e->think_close_control) return 0;
    if (e->constraint_phase == CP_AFTER_THINK && e->prelude_exhausted) {
        // the model's own close after the engine's: nothing is left to
        // close, and from here only the payload is admitted
        e->constraint_phase = CP_OUTPUT;
        return 0;
    }
    if (e->constraint_phase != CP_THINK) return 0;
    int rc = constraint_finish_think(e, schema, cb, ud);
    // A normal think tag starts the payload immediately, just as when the
    // text matcher sees it. Recipient protocols have their own handoff.
    if (tok != e->think_end_id) e->constraint_phase = CP_OUTPUT;
    return rc;
}

// logprob capture: raw-logit log-softmax stats taken BEFORE sample_pick
// mutates the recent tokens' logits with the repeat penalty
typedef struct {
    float lse;                 // log sum exp of the raw logits
    float snap[256];           // raw values of the penalty-window tokens
    int   snap_ids[256], n_snap;
} lp_pre;

static void lp_capture_pre(engine *e, const float *logits, lp_pre *p) {
    int V = e->m->n_vocab;
    p->lse = engine_logsumexp(logits, V);
    p->n_snap = 0;
    sampler *s = e->smp;
    // n_recent is capped at 256 in sample.c (sampler.recent[256]); the extra
    // bound keeps this copy in range even if that invariant ever changes.
    int snap_cap = (int)(sizeof(p->snap) / sizeof(p->snap[0]));
    for (int i = 0; i < s->n_recent && p->n_snap < snap_cap; i++) {
        p->snap_ids[p->n_snap] = s->recent[i];
        p->snap[p->n_snap++]   = logits[s->recent[i]];
    }
    // top-N alternatives for this position (insertion into a small list)
    if (e->lp_n <= 0) return;
    lp_alt *top = e->lp_top + (size_t)e->lp_count * e->lp_n;
    int filled = 0;
    for (int i = 0; i < V; i++) {
        float lp = logits[i] - p->lse;
        if (filled == e->lp_n && lp <= top[filled - 1].lp) continue;
        int j = filled < e->lp_n ? filled++ : e->lp_n - 1;
        while (j > 0 && top[j - 1].lp < lp) { top[j] = top[j - 1]; j--; }
        top[j].id = i; top[j].lp = lp;
    }
    for (int j = filled; j < e->lp_n; j++) { top[j].id = -1; top[j].lp = 0; }
}

// JC-R1: probe the top candidates against the active constraint and record
// a decision point when the schema leaves a real choice (>= 2 legal). Raw
// logits, before sample_pick's repeat penalty mutates them, so the posterior
// is calibration-meaningful; legality uses the same validator trial the
// sampler itself uses, so "legal" is exactly "what sample_pick could have
// returned". Runs only inside the constrained payload — the thinking
// prelude samples freely and has no decision points.
static void cl_capture(engine *e, const float *logits) {
    if (!e->cl_cap) return;
    if (!e->schema && !e->json_mode) return;
    if (e->constraint_phase != CP_OUTPUT) return;
    int V = e->m->n_vocab;
    enum { PROBE_CAP = 64 };
    int M = e->cl_probe >= 8 && e->cl_probe <= PROBE_CAP ? e->cl_probe : 32;
    if (M > V) M = V;
    float lse = engine_logsumexp(logits, V);
    // A row that is not finite measures no decision (R6.68.118): a NaN or a
    // +inf anywhere in it makes lse NaN (engine_logsumexp's sum carries it),
    // and the probe below would compare NaNs. That probe stays bounded (j in
    // [0, M-1], lps[filled - 1] read only once filled == M) but its set is
    // degenerate, and it used to record no decision, so a turn no number
    // supported answered needs_confirmation false. Noted before the buffer's
    // limit, so a row past the last recorded decision still counts.
    if (!fp_finite_f32(lse)) {
        e->cl_nonfinite = true;
        return;
    }
    if (e->cl_count >= e->cl_cap) return;
    int   ids[PROBE_CAP]; float lps[PROBE_CAP];
    int filled = 0;
    for (int i = 0; i < V; i++) {
        float lp = logits[i] - lse;
        if (filled == M && lp <= lps[filled - 1]) continue;
        int j = filled < M ? filled++ : M - 1;
        while (j > 0 && lps[j - 1] < lp) {
            lps[j] = lps[j - 1]; ids[j] = ids[j - 1]; j--;
        }
        lps[j] = lp; ids[j] = i;
    }
    cl_rec *r = &e->cl_recs[e->cl_count];
    r->pos = e->gen_count;
    r->n_probed = filled;
    r->n_legal = 0;
    r->coverage = 0;
    double legal_mass = 0;
    bool schema = e->schema != NULL;
    for (int c = 0; c < filled; c++) {
        float pm = expf(lps[c]);
        r->coverage += pm;
        if (!constraint_token_ok(e, ids[c], schema)) continue;
        if (r->n_legal < CL_MAX_ALT) {
            r->ids[r->n_legal]    = ids[c];
            r->raw_lp[r->n_legal] = lps[c];
            r->prob[r->n_legal]   = pm;   // renormalized below
        }
        legal_mass += pm;
        r->n_legal++;
    }
    if (r->n_legal < 2 || legal_mass <= 0) return;  // forced: no decision
    // Both are probability masses, at most 1. The normalizer is
    // engine_logsumexp's float, whose rounding near a large logit (a step
    // of 1.9e-6 at 32) can leave every probability a little high: two legal
    // tokens at 31.75 summed to 1.0000014. The record states the mass, not
    // that rounding; the shared normalizer, which every logprob the runner
    // reports is taken against, stays as it is.
    if (r->coverage > 1.0f) r->coverage = 1.0f;
    r->legal_mass = legal_mass < 1.0 ? (float)legal_mass : 1.0f;
    int stored = r->n_legal < CL_MAX_ALT ? r->n_legal : CL_MAX_ALT;
    for (int i = 0; i < stored; i++)
        r->prob[i] = (float)(r->prob[i] / legal_mass);
    e->cl_count++;
}

// Grammar fast-forward: forced-continuation discovery by trial. In the
// constrained payload phase, when exactly one next byte keeps the validator
// alive, the grammar pins it. The pinned run's tokenization is proposed as a
// free draft and verified by the target like any other draft, so a
// non-canonical tokenization can only cost acceptance, never correctness.
// Probing is by trial on validator copies, as the sampler filter does.
static int grammar_forced_bytes(const engine *e, bool schema,
                                char *out, int cap, bool *doc_done) {
    *doc_done = false;
    if (e->constraint_phase != CP_OUTPUT) return 0;
    sval  sv = e->sv;
    jsonv jstate = e->jv;
    if (schema ? sv.done : jstate.done) return 0;
    int n = 0;
    while (n < cap) {
        int legal = -1;
        if (schema) {
            int fb = sval_forced_byte(&sv);
            if (fb == SVAL_FORCED_MULTI || fb == SVAL_FORCED_NONE) return n;
            if (fb > 0) legal = fb;
        }
        if (legal < 0) {
            for (int c = 1; c < 256; c++) {      // NUL is never a legal byte
                char b = (char)c;
                bool ok;
                // 255 trials per pinned byte, so the trial API's short copy is
                // what keeps this affordable: a full sval copy here was 2240
                // bytes against roughly 300.
                if (schema) { sval  t; ok = sval_trial(&sv, &t, &b, 1); }
                else        { jsonv t; ok = jsonv_trial(&jstate, &t, &b, 1); }
                if (!ok) continue;
                if (legal >= 0) return n;        // a real choice: stop here
                legal = c;
            }
        }
        if (legal < 0) return n;                 // completion boundary
        char b = (char)legal;
        if (!(schema ? sval_feed(&sv, &b, 1) : jsonv_feed(&jstate, &b, 1)))
            return n;
        out[n++] = b;
        if (schema ? sv.done : jstate.done) { *doc_done = true; return n; }
    }
    return n;
}

// JC-R2 Phase 0 trace: one JSONL record per grammar round, emitted when the
// verify walk resolves it. Byte fields are hex-encoded so arbitrary pinned
// bytes never fight JSON escaping; the analysis script decodes them. Same
// opt-in shape as RUNNER_MOE_TRACE (cached getenv + FILE*, off by default).
static FILE *gtrace_file(void) {
    static plat_env_file f;   // any slot may ask first (compat.h)
    return plat_env_file_get(&f, "RUNNER_GRAMMAR_TRACE");
}

static void gtrace_hex(FILE *fp, const char *b, int n) {
    for (int i = 0; i < n; i++) fprintf(fp, "%02x", (unsigned char)b[i]);
}

// div_i < 0: every draft accepted. Otherwise the walk diverged at draft
// index div_i: exp is the draft's token, act the target's actual pick, and
// their decoded bytes are logged so the classifier needs no tokenizer.
static void gtrace_emit(engine *e, int accepted, int div_i, int exp, int act) {
    FILE *fp = gtrace_file();
    if (!fp || e->gtr_nd <= 0) return;
    fprintf(fp, "{\"pos\":%d,\"pin\":\"", e->pos);
    gtrace_hex(fp, e->gtr_pin, e->gtr_plen);
    fprintf(fp, "\",\"draft\":[");
    for (int i = 0; i < e->gtr_nd; i++)
        fprintf(fp, "%s%d", i ? "," : "", e->gtr_d[i]);
    fprintf(fp, "],\"accepted\":%d", accepted);
    if (div_i >= 0) {
        char tb[512];
        int tn, off = 0;
        // byte offset of the diverged draft position inside the pinned run,
        // so the analyzer can separate within-pin from beyond-pin merges
        // without needing the tokenizer
        for (int i = 0; i < div_i; i++) {
            tn = tok_decode(e->tok, e->gtr_d[i], tb, sizeof(tb));
            if (tn > 0) off += tn;
        }
        fprintf(fp, ",\"div\":%d,\"off\":%d,\"exp\":%d,\"act\":%d,\"exp_b\":\"",
                div_i, off, exp, act);
        tn = exp >= 0 ? tok_decode(e->tok, exp, tb, sizeof(tb)) : 0;
        gtrace_hex(fp, tb, tn > 0 ? tn : 0);
        fprintf(fp, "\",\"act_b\":\"");
        tn = act >= 0 ? tok_decode(e->tok, act, tb, sizeof(tb)) : 0;
        gtrace_hex(fp, tb, tn > 0 ? tn : 0);
        fprintf(fp, "\"");
    }
    fprintf(fp, "}\n");
    fflush(fp);   // durable across a killed server, same reasoning as the
                  // MoE routing trace
    e->gtr_nd = 0;
}

// tokenize a pinned byte run into draft proposals, keeping only the token
// prefix that provably round-trips to a prefix of the pinned bytes — any
// tokenizer normalization the raw encode still leaks (or a byte the vocab
// cannot express) just shortens the draft, never corrupts it.
static int grammar_draft(engine *e, int32_t *d, int max_d) {
    enum { GRAM_FF_BYTES = 96 };
    char fb[GRAM_FF_BYTES], tb[512];
    bool doc_done;
    int fn = grammar_forced_bytes(e, e->schema != NULL, fb, GRAM_FF_BYTES,
                                  &doc_done);
    if (fn <= 0) return 0;
    int nd = tok_encode_raw(e->tok, fb, fn, d, max_d);
    if (nd < 0) return 0;   // an OOM drafts nothing rather than a short prefix
    int off = 0, keep = 0;
    for (int i = 0; i < nd; i++) {
        if (d[i] < 0 || d[i] >= e->m->n_vocab || tok_is_control(e->tok, d[i]))
            break;
        int tn = tok_decode(e->tok, d[i], tb, sizeof(tb));
        if (tn <= 0 || off + tn > fn || memcmp(fb + off, tb, tn) != 0) break;
        off += tn;
        keep++;
    }
    // Tail withholding: draft rejections are the model merging the final pinned
    // token with the free bytes that follow the pin. Unless the pin completes
    // the document, do not draft the token that ends exactly at the pin
    // boundary. Only when at least one draft survives: a single-token draft
    // keeps the round alive (a rejected slot costs no more than the plain decode
    // it replaces), and zeroing rounds would blind the engagement gate.
    if (!doc_done && keep > 1 && off == fn) keep--;
    if (keep > 0 && gtrace_file()) {
        memcpy(e->gtr_pin, fb, fn);
        e->gtr_plen = fn;
        memcpy(e->gtr_d, d, sizeof(int32_t) * (size_t)keep);
        e->gtr_nd = keep;
    }
    return keep;
}

// speculative decoding: sampler-equality verification (llama.cpp-style) —
// sample each position from the TARGET's logits with the full sampler chain;
// a draft is accepted when the sampled token equals it, so output follows
// exactly the same distribution as the non-speculative path
// budget expired mid-document: complete it so constrained output stays valid
// JSON (the caller's finish_reason stays "length")
static void constraint_close(engine *e, gen_cb cb, void *ud) {
    // A cut conditional turn keeps completed calls only. Closing the
    // grammar here could supply arguments the model never generated.
    if (e->schema && ((const snode *)e->schema)->no_auto_close) {
        cdoc_release(e);
        return;
    }
    e->constraint_closing = true;
    // A hard token ceiling may land inside the reasoning prelude. Preserve the
    // constrained-output contract by synthesizing the same minimal valid tail
    // used for an ordinary mid-document ceiling; reasoning tokens still count
    // toward max_new and no extra model sampling occurs here.
    if ((e->schema || e->json_mode) && e->constraint_phase != CP_OUTPUT) {
        constraint_payload_reset(e, e->schema != NULL);
        e->constraint_phase = CP_OUTPUT;
    }
    if (e->schema && !e->sv.done) {
        // sized by the schema, not by a fixed buffer: a long enum member or
        // minLength used to come back cut mid-string (2026-09-27)
        int cn = 0;
        char *cbuf = sval_close_alloc(&e->sv, &cn, SVAL_CLOSE_MAX);
        if (cbuf && cn > 0 && cb) cb(ud, cbuf, cn);
        free(cbuf);
    } else if (!e->schema && e->json_mode && !e->jv.done) {
        char cbuf[600];
        int cn = jsonv_close(&e->jv, cbuf, sizeof(cbuf));
        if (cn > 0 && cb) cb(ud, cbuf, cn);
    }
    // the recorded document has served its only purpose; every generation ends
    // here, so this is where it stops costing memory
    cdoc_release(e);
    e->constraint_closing = false;
}

// One generated token's bytes. A control token decodes to none; under the
// request's `special_tokens` opt-in (completions only) it renders as its
// vocabulary spelling, so a harness scoring the wire format from text sees
// `<|message|>` where the model put it (lab finding 2026-09-22). Never
// under a constraint: the validator's byte stream stays the decoded one.
static int decode_piece(engine *e, int tok, char *buf, int cap) {
    int n = tok_decode(e->tok, tok, buf, cap);
    bool spell = e->render_special;
    for (int i = 0; i < e->n_spell && !spell; i++) spell = e->spell_ids[i] == tok;
    // the model's think tags when they are control tokens (model.h split_open)
    if (n == 0 && !spell && e->spell_think && tok_is_control(e->tok, tok)) {
        const char *sp = tok_raw(e->tok, tok);
        const char *open = e->m->split_open, *close = e->m->split_close;
        spell = sp && ((open && !strcmp(sp, open)) || (close && !strcmp(sp, close)));
    }
    if (n == 0 && spell && !e->schema && !e->json_mode &&
        tok_is_control(e->tok, tok)) {
        const char *sp = tok_raw(e->tok, tok);
        n = sp ? (int)strlen(sp) : 0;
        if (n >= cap) n = cap - 1;
        if (n > 0) memcpy(buf, sp, (size_t)n);
    }
    return n;
}

// ---------------------------------------------- one step, shared by both loops
// A generation step has three parts that do not depend on which loop runs it:
// choosing the token, consuming it, and asking whether the turn is over. The
// speculative walk and engine_gen_step share them, so a stop sequence or a
// client that left ends the walk as it ends a plain step.

static bool gen_consume(engine *e, int tok, gen_cb cb, void *ud);

static bool engine_head_topk_env(void) {
    const char *v = getenv("RUNNER_CUDA_HEAD_TOPK");
    return v && (!strcmp(v, "1") || !strcmp(v, "on") || !strcmp(v, "true"));
}

static bool engine_spec_always_env(void) {
    const char *v = getenv("RUNNER_SPEC_ALWAYS");
    return v && (!strcmp(v, "1") || !strcmp(v, "on") || !strcmp(v, "true"));
}

static bool engine_spec_tree_env(void) {
    const char *v = getenv("RUNNER_SPEC_TREE");
    return v && (!strcmp(v, "1") || !strcmp(v, "on") || !strcmp(v, "true"));
}

static void engine_arm_head_readout(engine *e) {
    if (!e || !e->m) return;
    e->m->head_readout_mode = HEAD_READOUT_FULL;
    e->m->head_readout_temp = 1.0f;
    if (e->lp_cap > 0 || e->cl_cap > 0 || e->step_fwd != NULL) return;
    if (engine_sample_filter(e) != NULL) return;
    if (e->wm_prepare != NULL || e->think_smp) return;
    sampler *s = e->smp;
    if (!s || s->script != NULL || s->reweight != NULL) return;
    bool pen_cfg = (s->repeat_penalty != 1.0f);
    if (s->temp <= 0.0f || (s->temp < 1e-6f && !pen_cfg)) {
        if (model_head_readout_ok(e->m, HEAD_READOUT_ARGMAX))
            e->m->head_readout_mode = HEAD_READOUT_ARGMAX;
        return;
    }
    if (!pen_cfg && s->top_k >= 1 && s->top_k <= 64 && s->top_k < e->m->n_vocab &&
        (s->temp == 1.0f || engine_head_topk_env())) {
        if (model_head_readout_ok(e->m, HEAD_READOUT_TOPK64)) {
            e->m->head_readout_mode = HEAD_READOUT_TOPK64;
            e->m->head_readout_temp = s->temp;
        }
    }
}

int engine_pick_with_head_readout(engine *e, float *logits, int row,
                                  sample_ok_fn ok, int pos) {
    if (e && e->m && row >= 0 && row < e->m->head_fast_rows) {
        bool direct_ok = !e->wm_prepare && !e->think_smp && e->smp &&
                         !e->smp->script && !e->smp->reweight &&
                         e->lp_cap <= 0 && e->cl_cap <= 0;
        if (direct_ok && e->m->head_readout_mode == HEAD_READOUT_ARGMAX) {
            int best = e->m->head_fast_argmax[row];
            if (best >= 0 && best < e->m->n_vocab && (!ok || ok(e, best)))
                return best;
        } else if (direct_ok && e->m->head_readout_mode == HEAD_READOUT_TOPK64 && !ok) {
            int want_k = e->smp->top_k;
            if (want_k < 1) want_k = 1;
            if (want_k > 64) want_k = 64;
            if (want_k > e->m->n_vocab) want_k = e->m->n_vocab;
            float scaled_p[64];
            int32_t ids[64];
            for (int k = 0; k < want_k; k++) {
                scaled_p[k] = e->m->head_fast_topk[row][k].p;
                ids[k]      = e->m->head_fast_topk[row][k].id;
            }
            return sample_pick_from_topk(e->smp, scaled_p, ids, want_k);
        }
        // Any compact row that cannot be consumed directly must materialize
        // the full device row; never fall through to stale host `logits`.
        float *full = model_head_fetch_full_row(e->m, row);
        if (!full) {
            e->fwd_failed = true;
            return -1;
        }
        return engine_pick(e, full, e->m->n_vocab, ok, pos);
    }
    return engine_pick(e, logits, e->m->n_vocab, ok, pos);
}

static int gen_choose_row(engine *e, float *logits, int row, sample_ok_fn ok, int pos) {
    int tok = engine_pick_with_head_readout(e, logits, row, ok, pos);
    if (tok < 0) {
        if (tok == -2) e->oom = true;  // error, not a clean stop
        if (e->fwd_failed) return -1;  // device readback failure is not a clean stop
        note_pattern_fault(e);         // a mask a pattern automaton's limit emptied
        e->hit_stop = true;
        return -1;
    }
    sampler_accept(e->smp, tok);
    if (e->stat_gen) atomic_fetch_add(e->stat_gen, 1);
    if (debug_tokens()) fprintf(stderr, " %d", tok);
    if (is_stop(e, tok) && !e->ignore_eos) {
        e->hit_stop = true;
        e->stop_id = tok;
        return -1;
    }
    return tok;
}

// Choose the token for position `pos` from `logits` and take it into the
// sampler. Returns the token, or -1 when the turn ends here: no valid
// continuation or an allocation failure (stop_id stays -1, oom says which),
// or a stop token (stop_id names it). hit_stop is set in each case.
static int gen_choose(engine *e, float *logits, sample_ok_fn ok, int pos) {
    return gen_choose_row(e, logits, 0, ok, pos);
}

static int engine_pick_tree(engine *e, float *logits, int n_vocab,
                            sample_ok_fn ok, int t,
                            const int32_t *child_toks, int n_children,
                            int *matched_child) {
    sampler *s = e->smp;
    if (e->wm_prepare) e->wm_prepare(e->wm_ud, s, e->hist, e->gen_start, t);
    int tok;
    bool hex = s->temp > 0 && ok && e->constraint_phase == CP_OUTPUT &&
               (e->schema ? sval_in_u_escape(&e->sv)
                          : e->json_mode && jsonv_in_u_escape(&e->jv));
    if (ok) mask_memo_arm(e);
    if (hex) {
        float t0 = s->temp;
        s->temp = 0;
        tok = sample_pick_tree(s, logits, n_vocab, ok, e, child_toks, n_children, matched_child);
        s->temp = t0;
    } else if (!e->think_smp || !e->think_on) {
        tok = sample_pick_tree(s, logits, n_vocab, ok, e, child_toks, n_children, matched_child);
    } else {
        float t0 = s->temp, p0 = s->top_p, m0 = s->min_p;
        int k0 = s->top_k;
        s->temp = e->think_temp; s->top_p = e->think_top_p;
        s->min_p = e->think_min_p; s->top_k = e->think_top_k;
        tok = sample_pick_tree(s, logits, n_vocab, ok, e, child_toks, n_children, matched_child);
        s->temp = t0; s->top_p = p0; s->min_p = m0; s->top_k = k0;
    }
    if (ok) mask_memo_disarm(e);
    s->reweight = NULL;
    s->reweight_ud = NULL;
    return tok;
}

static int engine_pick_tree_with_head_readout(engine *e, float *logits, int row,
                                              sample_ok_fn ok, int pos,
                                              const int32_t *child_toks, int n_children,
                                              int *matched_child) {
    if (matched_child) *matched_child = -1;
    if (e && e->m && row >= 0 && row < e->m->head_fast_rows) {
        bool direct_ok = !e->wm_prepare && !e->think_smp && e->smp &&
                         !e->smp->script && !e->smp->reweight &&
                         e->lp_cap <= 0 && e->cl_cap <= 0;
        if (direct_ok && e->m->head_readout_mode == HEAD_READOUT_ARGMAX) {
            int best = e->m->head_fast_argmax[row];
            if (best >= 0 && best < e->m->n_vocab && (!ok || ok(e, best))) {
                if (child_toks && matched_child) {
                    for (int j = 0; j < n_children; j++)
                        if (child_toks[j] == best) { *matched_child = j; break; }
                }
                return best;
            }
        } else if (direct_ok && e->m->head_readout_mode == HEAD_READOUT_TOPK64 && !ok) {
            int want_k = e->smp->top_k;
            if (want_k < 1) want_k = 1;
            if (want_k > 64) want_k = 64;
            if (want_k > e->m->n_vocab) want_k = e->m->n_vocab;
            float scaled_p[64];
            int32_t ids[64];
            for (int k = 0; k < want_k; k++) {
                scaled_p[k] = e->m->head_fast_topk[row][k].p;
                ids[k]      = e->m->head_fast_topk[row][k].id;
            }
            return sample_pick_tree_from_topk(e->smp, scaled_p, ids, want_k,
                                              child_toks, n_children, matched_child);
        }
        float *full = model_head_fetch_full_row(e->m, row);
        if (!full) {
            e->fwd_failed = true;
            return -1;
        }
        return engine_pick_tree(e, full, e->m->n_vocab, ok, pos,
                                child_toks, n_children, matched_child);
    }
    return engine_pick_tree(e, logits, e->m->n_vocab, ok, pos,
                            child_toks, n_children, matched_child);
}

static int gen_choose_tree_row(engine *e, float *logits, int row, sample_ok_fn ok, int pos,
                               const int32_t *child_toks, int n_children, int *matched_child) {
    int tok = engine_pick_tree_with_head_readout(e, logits, row, ok, pos,
                                                 child_toks, n_children, matched_child);
    if (tok < 0) {
        if (matched_child) *matched_child = -1;
        if (tok == -2) e->oom = true;
        if (e->fwd_failed) return -1;
        note_pattern_fault(e);
        e->hit_stop = true;
        return -1;
    }
    sampler_accept(e->smp, tok);
    if (e->stat_gen) atomic_fetch_add(e->stat_gen, 1);
    if (debug_tokens()) fprintf(stderr, " %d", tok);
    if (is_stop(e, tok) && !e->ignore_eos) {
        if (matched_child) *matched_child = -1;
        e->hit_stop = true;
        e->stop_id = tok;
        return -1;
    }
    return tok;
}

typedef struct {
    int      n;
    int      max_depth;
    bool     is_linear;
    int32_t  tok[16];
    int      parent[16];
    int      depth[16];
    int32_t  pos[16];
    uint32_t mask[16];
    uint8_t  src[16];
    bool     branch_a[16];
} spec_tree_t;

static void spec_tree_init(spec_tree_t *tr, int32_t root_tok, int pos_base) {
    memset(tr, 0, sizeof(*tr));
    tr->n           = 1;
    tr->max_depth   = 0;
    tr->is_linear   = true;
    tr->tok[0]      = root_tok;
    tr->parent[0]   = -1;
    tr->depth[0]    = 0;
    tr->pos[0]      = pos_base;
    tr->mask[0]     = 1u;
    tr->branch_a[0] = true;
}

static int spec_tree_insert_chain(spec_tree_t *tr, int start_node,
                                  const int32_t *toks, int len,
                                  uint8_t src_tag, bool is_branch_a,
                                  int w_cap, int depth_cap) {
    if (!tr || !toks || len <= 0 || start_node < 0 || start_node >= tr->n) return 0;
    int cur = start_node;
    int added = 0;
    for (int j = 0; j < len; j++) {
        int next_depth = tr->depth[cur] + 1;
        if (next_depth > depth_cap) break;
        int found = -1;
        for (int c = cur + 1; c < tr->n; c++) {
            if (tr->parent[c] == cur && tr->tok[c] == toks[j]) {
                found = c;
                break;
            }
        }
        if (found >= 0) {
            if (is_branch_a) tr->branch_a[found] = true;
            cur = found;
            continue;
        }
        if (tr->n >= w_cap || tr->n >= 16) break;
        int id = tr->n++;
        if (cur != id - 1) tr->is_linear = false;
        tr->tok[id]      = toks[j];
        tr->parent[id]   = cur;
        tr->depth[id]    = next_depth;
        tr->pos[id]      = tr->pos[0] + next_depth;
        tr->mask[id]     = tr->mask[cur] | (1u << id);
        tr->src[id]      = src_tag;
        tr->branch_a[id] = is_branch_a;
        if (next_depth > tr->max_depth) tr->max_depth = next_depth;
        cur = id;
        added++;
    }
    return added;
}

// Multi-sibling prompt-lookup trie builder: discovers up to `max_branches`
// distinct n-gram continuations (n = 5..3) in hist[0..hist_len-1] that
// diverge on their first mismatching token and inserts them into `tr`.
static void spec_lookup_multi_draft(const int32_t *hist, int hist_len,
                                    spec_tree_t *tr, int branch_len,
                                    int max_branches, int w_cap, int depth_cap) {
    if (!hist || !tr || hist_len < 4 || branch_len <= 0 || max_branches <= 0) return;
    int32_t seen_first[8];
    int n_branches = 0;
    for (int n = 5; n >= 3 && n_branches < max_branches && tr->n < w_cap; n--) {
        if (hist_len < n + 1) continue;
        const int32_t *suf = hist + (hist_len - n);
        for (int end = hist_len - 2; end >= n - 1 && n_branches < max_branches && tr->n < w_cap; end--) {
            if (hist[end] != suf[n - 1] || hist[end - 1] != suf[n - 2] || hist[end - 2] != suf[n - 3])
                continue;
            bool match = true;
            for (int c = 3; c < n; c++)
                if (hist[end - c] != suf[n - 1 - c]) { match = false; break; }
            if (!match) continue;
            int32_t first_tok = hist[end + 1];
            bool dup = false;
            for (int b = 0; b < n_branches; b++)
                if (seen_first[b] == first_tok) { dup = true; break; }
            if (dup) continue;
            int32_t chain[16];
            int clen = 0;
            for (int t = end + 1; t < hist_len && clen < branch_len && clen < 15; t++)
                chain[clen++] = hist[t];
            if (clen > 0 && spec_tree_insert_chain(tr, 0, chain, clen, 2, false, w_cap, depth_cap) > 0) {
                seen_first[n_branches++] = first_tok;
            }
        }
    }
}

// True when the token just consumed ended the turn: it completed the
// constrained document, or the loop guard decided to stop. The guard's
// decision ends the walk the same way a completed document does; it was once
// acted on only by the plain step, and under --draft-lookup a scripted
// repetition ran to max_tokens (external review, 2026-09-27).
static bool gen_turn_done(engine *e) {
    if (e->schema ? constraint_done(e, true)
                  : e->json_mode && constraint_done(e, false)) return true;
    return e->loop_stop;
}

bool engine_draft_conf_ok(const float *logits, int vocab, int tok, float conf_min) {
    if (!(conf_min > 0.0f)) return true;
    if (!logits || vocab <= 0 || tok < 0 || tok >= vocab ||
        fp_nan_f32(conf_min) || conf_min > 1.0f)
        return false;
    if (!fp_finite_f32(logits[tok])) return false;
    const double z_tok = (double)logits[tok];
    const double inv_p = 1.0 / (double)conf_min;
    double denom = 0.0;
    for (int v = 0; v < vocab; v++) {
        float lv = logits[v];
        if (fp_nan_f32(lv)) return false;
        if (!fp_finite_f32(lv)) {
            if (lv > 0.0f) return false;
            continue;
        }
        double d = (double)lv - z_tok;
        if (d >= 88.0) return false;
        denom += exp(d);
        if (denom > inv_p) return false;
    }
    return denom <= inv_p;
}

// RUNNER_SPEC_PROF=1: per-phase wall time of the walk. Draft = head and
// draft-model work, verify = the batched keep-forward, logits = lazy per-row
// heads, sync = a recurrent fold's rollback, tail = the closing forward.
typedef struct { bool on; double t0, tp, draft, verify, logits, sync, tail; } spec_prof;

// The walk's summary, printed at its one exit: the round counts when a draft
// source was on (or RUNNER_SPEC_STATS asks), the phase times under
// RUNNER_SPEC_PROF. It was a macro over fifteen locals "so every exit prints
// it"; three early returns on a completed constrained document once skipped
// it (R3.3.10), which is what one exit prevents.
static void spec_report(const engine *e, const spec_prof *pf) {
    if (e->dm || e->mtp_on || e->lookup_on || getenv("RUNNER_SPEC_STATS"))
        fprintf(stderr,
                "spec: %d rounds, %d drafted, %d accepted (%.2f tok/round)"
                ", grammar %d/%d, lookup %d/%d, draft catch-up %d, vgraph %lu\n",
                e->spec_st.rounds, e->spec_st.drafted, e->spec_st.accepted,
                e->spec_st.rounds ? (double)e->gen_count / e->spec_st.rounds : 0,
                e->spec_st.gr_accepted, e->spec_st.gr_drafted,
                e->spec_st.lk_accepted, e->spec_st.lk_drafted, e->spec_st.draft_fed,
                e->m ? e->m->vgraph_launches : 0ul);
    if (e->mtp_on) model_mtp_route_report(e->m);
    if (pf->on)
        fprintf(stderr, "spec-prof: draft %.0f ms, verify %.0f ms, logits %.0f ms, "
                        "fold-sync %.0f ms, tail %.0f ms, total %.0f ms\n",
                pf->draft * 1e3, pf->verify * 1e3, pf->logits * 1e3, pf->sync * 1e3,
                pf->tail * 1e3, (now_s() - pf->t0) * 1e3);
}

// The speculative walk. One round: the pending token `cur` (emitted, sitting
// at hist[pos], not yet forwarded) rides as row 0 of a batched verify whose
// rows 1..nd are the drafts; the walk samples row by row against the target's
// own logits and stops at the first disagreement. Sampling from the target
// keeps the stream token-identical to plain decoding whatever the drafts.
// The row-0 seat is the point: the real token's forward is one more column of
// the verify, not a second full weight pass per round.
// The token that ends a round (a bonus or a mismatch) becomes the next
// round's `cur`; generation end forwards the last pending token so the KV
// covers hist[0..pos) exactly as the solo path leaves it.
typedef struct {
    bool   enabled;
    bool   seen_solo;
    int    drafted_rounds;
    int    pause_left;
    int    calib_left;
    int    probe_left;
    int    probe_toks;
    double probe_ms;
    double ema_spec_tpms;
    double ema_solo_tpms;
    double ema_acc_rate;
} spec_worth_t;

static void spec_worth_observe(spec_worth_t *w, int drafted, int accepted,
                               int emitted, double round_ms, bool was_solo) {
    if (!w->enabled || emitted <= 0 || !(round_ms > 1e-4)) return;
    double tpms = (double)emitted / round_ms;
    if (was_solo || drafted == 0) {
        if (!w->seen_solo) {
            // Ignore first solo step latency so one-time CUDA Graph capture
            // never biases solo throughput downward.
            w->seen_solo = true;
        } else {
            w->ema_solo_tpms = (w->ema_solo_tpms > 0.0)
                             ? (0.75 * w->ema_solo_tpms + 0.25 * tpms)
                             : tpms;
        }
        if (w->calib_left > 0) w->calib_left--;
        else if (w->pause_left > 0) {
            w->pause_left--;
            if (w->pause_left == 0) {
                w->probe_left = 3;
                w->probe_toks = 0;
                w->probe_ms = 0.0;
            }
        }
        return;
    }
    w->drafted_rounds++;
    double acc = (double)accepted / (double)drafted;
    w->ema_acc_rate = (w->drafted_rounds > 1)
                    ? (0.75 * w->ema_acc_rate + 0.25 * acc)
                    : acc;
    w->ema_spec_tpms = (w->ema_spec_tpms > 0.0)
                     ? (0.75 * w->ema_spec_tpms + 0.25 * tpms)
                     : tpms;
    if (w->probe_left > 0) {
        w->probe_toks += emitted;
        w->probe_ms += round_ms;
        w->probe_left--;
        if (w->probe_left == 0 && w->probe_ms > 1e-4 && w->ema_solo_tpms > 0.0) {
            double p_tpms = (double)w->probe_toks / w->probe_ms;
            if (p_tpms >= 0.97 * w->ema_solo_tpms || w->ema_acc_rate >= 0.35) {
                w->ema_spec_tpms = p_tpms;
            } else {
                w->pause_left = 32;
            }
        }
        return;
    }
    if (w->drafted_rounds >= 12) {
        if (w->ema_solo_tpms <= 0.0 && w->ema_acc_rate < 0.25) {
            w->calib_left = 3; // 1 graph-capture warmup + 2 measured solo steps
        } else if (w->ema_solo_tpms > 0.0 &&
                   w->ema_spec_tpms < 0.95 * w->ema_solo_tpms &&
                   w->ema_acc_rate < 0.35) {
            w->pause_left = 32;
        }
    }
}

// Hybrid tail extension: match the trailing [hist suffix + drafts[0..nd-1]] against
// hist[0..hist_len-1] for an exact >= min_n-gram continuation.
static int spec_lookup_tail_extend(const int32_t *hist, int hist_len,
                                   int32_t *drafts, int nd, int cap, int min_n) {
    if (!hist || !drafts || nd <= 0 || nd >= cap || min_n < 4 || min_n > 8) return 0;
    int total_avail = hist_len + nd;
    if (total_avail < min_n + 1) return 0;
    int max_w = total_avail < 8 ? total_avail : 8;
    if (max_w < min_n) return 0;
    int32_t suf[8];
    for (int j = 0; j < max_w; j++) {
        int idx = total_avail - max_w + j;
        suf[j] = (idx < hist_len) ? hist[idx] : drafts[idx - hist_len];
    }
    const int32_t s0 = suf[max_w - 1], s1 = suf[max_w - 2], s2 = suf[max_w - 3];
    for (int n = max_w; n >= min_n; n--) {
        if (hist_len < n + 1) continue;
        const int32_t *want = suf + (max_w - n);
        for (int end = hist_len - 2; end >= n - 1; end--) {
            if (hist[end] != s0 || hist[end - 1] != s1 || hist[end - 2] != s2)
                continue;
            bool match = true;
            for (int c = 3; c < n; c++) {
                if (hist[end - c] != want[n - 1 - c]) { match = false; break; }
            }
            if (!match) continue;
            int added = 0;
            for (int t = end + 1; t < hist_len && nd + added < cap; t++)
                drafts[nd + added++] = hist[t];
            if (added > 0) return added;
        }
    }
    return 0;
}

static int engine_generate_spec(engine *e, float *logits, int max_new,
                                gen_cb cb, void *ud, double *gen_time) {
    // the same per-generation state the step path starts from; the count of
    // generated tokens is the engine's (gen_count), as there
    engine_gen_begin(e, max_new);
    double t0 = now_s();
    model_t *m = e->m, *dm = e->dm;
    memset(&e->spec_st, 0, sizeof(e->spec_st));
    m->vgraph_launches = 0;
    // Draft window size. Bounded below by 1, above by the model's spec_batch
    // (rows = drafts + the pending token), and — defensively — by the fixed
    // stack buffer b[] so a future spec_batch bump can never overflow it
    // (RNC-4: d[] used to be a bare 16 unlinked to spec_batch).
    enum { SPEC_DRAFT_MAX = 16 };  // capacity of b[]; the clamps below keep the
                                   // window inside it (RUNNER_SPEC_BATCH can raise
                                   // spec_batch to 64 for a chunked --score,
                                   // RUNNER_SCORE_CHUNKED=1)
    int rb_cap = model_spec_rollback_max_rows(m) - 1;
    if (rb_cap < 1) rb_cap = 1;
    int K = engine_draft_k(e);
    if (K < 1) K = 1;
    if (K > rb_cap) K = rb_cap;
    if (K > SPEC_DRAFT_MAX - 1) K = SPEC_DRAFT_MAX - 1;
    if (K > m->n_batch - 1) K = m->n_batch - 1; // activation buffers hold n_batch rows
    if (m->ink2 && K > 7) K = 7;                // Inkling-2 verify max width is 8 (1 + 7 drafts)
    if (K < 1) K = 1;
    int32_t b[SPEC_DRAFT_MAX];   // b[0] = pending token, b[1..nd] = drafts
    int32_t *d = b + 1;
    float *dl = NULL; // draft-model logits for position dpos
    // Even under JSON/schema constraints, speculation stays target-exact:
    // the draft proposes, but only target-sampled tokens feed the validator.
    sample_ok_fn ok = engine_sample_filter(e);
    bool constrained = e->schema || e->json_mode;
    // grammar drafts fill the rollback-safe verify window; they cost no forwards
    // and a pinned token is a near-certain accept, so draft_k does not cap them
    int GK = rb_cap;
    if (GK > SPEC_DRAFT_MAX - 1) GK = SPEC_DRAFT_MAX - 1;
    if (GK > m->n_batch - 1) GK = m->n_batch - 1; // same activation-buffer bound
    if (m->ink2 && GK > 7) GK = 7;
    spec_prof pf = { .on = getenv("RUNNER_SPEC_PROF") != NULL, .t0 = t0 };
    spec_worth_t worth = {0};
    worth.enabled = !(e->spec_governor_off || engine_spec_always_env()) &&
                    (dm != NULL || e->mtp_on || e->lookup_on);
    int cur = -1;   // emitted token at hist[pos] awaiting its forward
    while ((max_new < 0 || e->gen_count < max_new) && e->pos < m->n_ctx) {
        if (e->stop && e->stop(e->stop_ud)) break;
        if (cur < 0) {
            // generation start: the first token comes from the live logits
            int tok = gen_choose(e, logits, ok, e->pos);
            if (tok < 0) goto done;
            // before the completed-document exit, as in engine_gen_step: the
            // record reads the turn's last token from hist
            if (e->hist) e->hist[e->pos] = tok;
            bool gone = gen_consume(e, tok, cb, ud);
            if (gen_turn_done(e)) {
                // a completed document ends the turn before this token's
                // forward, exactly as the walk below does mid-round
                e->hit_stop = true;
                dpos_rewind(e, e->pos);
                goto out;
            }
            cur = tok;
            if (gone) goto done;   // aborted callback: still forward the token
            continue;            // re-check the budget with the token pending
        }
        e->spec_st.rounds++;
        double round_t0 = worth.enabled ? now_s() : 0.0;
        bool worth_paused = worth.enabled && (worth.calib_left > 0 || worth.pause_left > 0);
        // R4.40: the pending token goes to position pos. A LongRoPE sequence
        // still on its short set drafts no further than the model's original
        // context, so the tokens a round keeps are the plain path's: the set
        // changes between rounds, never inside one.
        rope_reach(e, e->pos + 1);
        int lim = m->rope_long_from > 0 && !m->rope_long && m->rope_long_from < m->n_ctx
                    ? m->rope_long_from : m->n_ctx;
        // the head's pair for the pending token: (hidden of the last consumed
        // token, cur) at position pos. A queue push; it runs with the draft.
        if (e->mtp_on) model_mtp_feed(m, cur);
        // Per-draft source tag: 0 = model/mtp, 1 = grammar, 2 = lookup, 3 = hint
        uint8_t d_src[SPEC_DRAFT_MAX] = {0};
        // a grammar-pinned run drafts for free and preempts the draft model
        int nd = 0, gr = 0;
        if (e->gram_ff && constrained) {
            int cap = GK;
            if (max_new >= 0 && cap > max_new - e->gen_count) cap = max_new - e->gen_count;
            if (cap > lim - e->pos - 1) cap = lim - e->pos - 1;
            if (cap > 0) nd = gr = grammar_draft(e, d, cap);
            for (int j = 0; j < nd; j++) d_src[j] = 1;
            e->spec_st.drafted += nd; e->spec_st.gr_drafted += nd;
        }
        int k_cap = K;
        if (max_new >= 0 && k_cap > max_new - e->gen_count)
            k_cap = max_new - e->gen_count;
        int h_cap = (e->draft_k > 0) ? k_cap : (engine_cuda_full(e) ? 7 : 4);
        if (h_cap > GK) h_cap = GK;
        if (max_new >= 0 && h_cap > max_new - e->gen_count) h_cap = max_new - e->gen_count;
        if (h_cap > lim - e->pos - 1) h_cap = lim - e->pos - 1;

        // Multi-sibling speculative tree mode (RUNNER_SPEC_TREE=1 on eligible dense-KV targets)
        int tree_w_cap = model_spec_tree_max_rows(m);
        if (tree_w_cap > SPEC_DRAFT_MAX) tree_w_cap = SPEC_DRAFT_MAX;
        if (tree_w_cap > lim - e->pos)     tree_w_cap = lim - e->pos;
        if (tree_w_cap > m->n_ctx - e->pos) tree_w_cap = m->n_ctx - e->pos;
        int tree_depth_cap = k_cap;
        if (tree_depth_cap > lim - e->pos - 1) tree_depth_cap = lim - e->pos - 1;
        bool want_tree = !nd && !worth_paused && !(dm && dm->dflash) && engine_spec_tree_env() &&
                         model_spec_tree_ok(m) && tree_w_cap >= 3 && tree_depth_cap >= 1 &&
                         (dm != NULL || e->mtp_on || e->lookup_on);
        spec_tree_t tr;
        bool use_tree_verify = false;
        if (want_tree) {
            if (pf.on) pf.tp = now_s();
            spec_tree_init(&tr, cur, e->pos);
            if (e->lookup_on && e->hist) {
                spec_lookup_multi_draft(e->hist, e->pos + 1, &tr, tree_depth_cap, 3,
                                        tree_w_cap, tree_depth_cap);
                if (e->hint_len > 0 && tr.n < tree_w_cap) {
                    int32_t hd[16];
                    int hk = engine_hint_draft(e->hist, e->pos + 1, e->hint,
                                               e->hint_len, tree_depth_cap < 15 ? tree_depth_cap : 15, hd);
                    if (hk > 0)
                        spec_tree_insert_chain(&tr, 0, hd, hk, 3, false, tree_w_cap, tree_depth_cap);
                }
            } else if (!dm && e->mtp_on) {
                if (model_mtp_position(m) != e->pos + 1)
                    model_mtp_reset(m, e->pos + 1);
                int32_t md[16];
                int mn = 0;
                const float cmin = e->draft_conf_min;
                if (cmin > 0.0f) {
                    int mv = (m->mtp_vocab > 0 && m->mtp_vocab < m->n_vocab) ? m->mtp_vocab : m->n_vocab;
                    float *ml = model_mtp_draft_logits(m);
                    int best = ml ? fp_argmax_f32(ml, mv) : -1;
                    const float *h = model_mtp_hidden(m);
                    while (best >= 0 && mn < tree_depth_cap && mn < 15 && e->pos + mn + 1 < lim) {
                        bool conf_ok = engine_draft_conf_ok(ml, mv, best, cmin);
                        if (mn > 0 && !conf_ok) break;
                        md[mn++] = best;
                        if (!conf_ok || mn >= tree_depth_cap || mn >= 15 || e->pos + mn + 1 >= lim) break;
                        ml = model_mtp_step(m, h, best, e->pos + mn);
                        best = ml ? fp_argmax_f32(ml, mv) : -1;
                        h = model_mtp_hidden(m);
                    }
                } else {
                    int best = model_mtp_draft_token(m);
                    const float *h = model_mtp_hidden(m);
                    while (best >= 0 && mn < tree_depth_cap && mn < 15 && e->pos + mn + 1 < lim) {
                        md[mn++] = best;
                        if (mn >= tree_depth_cap) break;
                        best = model_mtp_step_token(m, h, best, e->pos + mn);
                        h = model_mtp_hidden(m);
                    }
                }
                int mn_head = mn;
                int tcap = h_cap > tree_depth_cap ? h_cap : tree_depth_cap;
                if (mn > 0 && e->hist && mn < h_cap && h_cap <= 15)
                    mn += spec_lookup_tail_extend(e->hist, e->pos + 1, md, mn, h_cap, 5);
                if (mn_head > 0) {
                    int ins = spec_tree_insert_chain(&tr, 0, md, mn_head, 0, true, tree_w_cap, tcap);
                    if (ins == mn_head && mn > mn_head)
                        spec_tree_insert_chain(&tr, tr.n - 1, md + mn_head, mn - mn_head, 2, true,
                                               tree_w_cap, tcap);
                }
                if (e->hist && tr.n < tree_w_cap) {
                    int lcap = h_cap > tree_depth_cap ? h_cap : tree_depth_cap;
                    if (lcap > 15) lcap = 15;
                    int32_t ld[16];
                    int ln = engine_lookup_draft_min(e->hist, e->pos + 1, 4, 8, lcap, ld);
                    if (ln > 0)
                        spec_tree_insert_chain(&tr, 0, ld, ln, 2, false, tree_w_cap, lcap);
                }
            } else if (dm) {
                while (e->dpos <= e->pos) {
                    int want = e->pos + 1 - e->dpos;
                    int chunk = want < dm->n_batch ? want : dm->n_batch;
                    if (e->dpos + chunk > dm->n_ctx) { dl = NULL; break; }
                    dl = model_forward_batch(dm, e->hist + e->dpos, chunk, e->dpos,
                                             e->dpos + chunk == e->pos + 1);
                    e->dpos += chunk;
                    e->spec_st.draft_fed += chunk;
                }
                if (dl && model_has_recurrent(dm))
                    e->dsnap = model_recurrent_snapshot(dm, e->dpos) ? e->dpos : -1;
                int32_t da[16];
                int na = 0;
                int alt0 = -1, alt1 = -1;
                const float cmin = e->draft_conf_min;
                while (dl && na < tree_depth_cap && na < 15 && e->pos + na + 1 < lim &&
                       e->dpos + 1 < dm->n_ctx) {
                    int best = sample_argmax(dl, dm->n_vocab);
                    if (best >= m->n_vocab) break;
                    bool conf_ok = engine_draft_conf_ok(dl, dm->n_vocab, best, cmin);
                    if (na > 0 && !conf_ok) break;
                    if (na == 0) {
                        int s2 = sample_second_argmax(dl, dm->n_vocab, best);
                        if (s2 >= 0 && s2 < m->n_vocab &&
                            engine_draft_conf_ok(dl, dm->n_vocab, s2, cmin))
                            alt0 = s2;
                    } else if (na == 1) {
                        int s2 = sample_second_argmax(dl, dm->n_vocab, best);
                        if (s2 >= 0 && s2 < m->n_vocab &&
                            engine_draft_conf_ok(dl, dm->n_vocab, s2, cmin))
                            alt1 = s2;
                    }
                    da[na++] = best;
                    if (cmin > 0.0f && !conf_ok) break;
                    dl = model_forward(dm, best, e->dpos++);
                }
                int max_d = h_cap > tree_depth_cap ? h_cap : tree_depth_cap;
                if (max_d > 15) max_d = 15;
                int na_head = na;
                if (na > 0 && e->hist && na < max_d)
                    na += spec_lookup_tail_extend(e->hist, e->pos + 1, da, na, max_d, 5);
                if (na_head > 0) {
                    int ins = spec_tree_insert_chain(&tr, 0, da, na_head, 0, true, tree_w_cap, max_d);
                    if (ins == na_head && na > na_head)
                        spec_tree_insert_chain(&tr, tr.n - 1, da + na_head, na - na_head, 2, true,
                                               tree_w_cap, max_d);
                }
                if (e->hist && tr.n < tree_w_cap && max_d > 0) {
                    int32_t ld[16];
                    int ln = engine_lookup_draft_min(e->hist, e->pos + 1, 4, 8, max_d, ld);
                    if (ln > 0)
                        spec_tree_insert_chain(&tr, 0, ld, ln, 2, false, tree_w_cap, max_d);
                }
                if (alt0 >= 0 && tr.n < tree_w_cap) {
                    int32_t br0[16];
                    br0[0] = alt0;
                    int blen0 = 1;
                    if (e->hist && max_d > 1)
                        blen0 += spec_lookup_tail_extend(e->hist, e->pos + 1, br0, 1, max_d, 4);
                    int ins0 = spec_tree_insert_chain(&tr, 0, br0, 1, 0, false, tree_w_cap, max_d);
                    if (ins0 == 1 && blen0 > 1)
                        spec_tree_insert_chain(&tr, tr.n - 1, br0 + 1, blen0 - 1, 2, false,
                                               tree_w_cap, max_d);
                }
                if (alt1 >= 0 && na >= 1 && tr.n > 1 && tr.parent[1] == 0 &&
                    tr.tok[1] == da[0] && tr.n < tree_w_cap && tree_depth_cap >= 2) {
                    int32_t br1[1] = { alt1 };
                    spec_tree_insert_chain(&tr, 1, br1, 1, 0, false, tree_w_cap, max_d);
                }
            }
            if (pf.on) pf.draft += now_s() - pf.tp;

            if (tr.n > 1 && !tr.is_linear) {
                use_tree_verify = true;
                for (int id = 1; id < tr.n; id++) {
                    e->spec_st.drafted++;
                    if (tr.src[id] == 2) e->spec_st.lk_drafted++;
                    else if (tr.src[id] == 3) { e->spec_st.lk_drafted++; e->spec_st.hint_drafted++; }
                }
            } else if (tr.n > 1) {
                nd = tr.n - 1;
                for (int j = 0; j < nd; j++) {
                    d[j] = tr.tok[j + 1];
                    d_src[j] = tr.src[j + 1];
                    e->spec_st.drafted++;
                    if (d_src[j] == 2) e->spec_st.lk_drafted++;
                    else if (d_src[j] == 3) { e->spec_st.lk_drafted++; e->spec_st.hint_drafted++; }
                }
            }
        }

        if (use_tree_verify) {
            int round_pos = e->pos;
            engine_arm_head_readout(e);
            if (pf.on) pf.tp = now_s();
            bool vok = model_forward_verify_tree(m, tr.tok, tr.n, round_pos, tr.pos, tr.mask);
            if (pf.on) pf.verify += now_s() - pf.tp;
            if (!vok) {
                // Clean linear/solo fallback if backend declined tree verify
                e->spec_st.drafted -= (tr.n - 1);
                for (int id = 1; id < tr.n; id++) {
                    if (tr.src[id] == 2) e->spec_st.lk_drafted--;
                    else if (tr.src[id] == 3) { e->spec_st.lk_drafted--; e->spec_st.hint_drafted--; }
                }
                nd = 0;
            } else {
                int cur_node = 0;
                int idx[16];
                idx[0] = 0;
                int A = 1;
                int round_acc = 0;
                bool on_branch_a = true;
                for (;;) {
                    if ((max_new >= 0 && e->gen_count >= max_new) ||
                        (round_pos + A >= m->n_ctx) ||
                        (e->stop && e->stop(e->stop_ud))) {
                        if (!model_kv_compact_tree(m, round_pos, idx, A)) {
                            e->fwd_failed = true;
                            goto out;
                        }
                        e->pos = round_pos + A;
                        if (!on_branch_a) dpos_rewind(e, round_pos + 1);
                        dpos_rewind(e, e->pos);
                        if (e->mtp_on) model_mtp_note_row(m, cur_node);
                        cur = -1;
                        break;
                    }
                    int c_nodes[16];
                    int32_t c_toks[16];
                    int nc = 0;
                    for (int cid = cur_node + 1; cid < tr.n; cid++) {
                        if (tr.parent[cid] == cur_node) {
                            c_nodes[nc] = cid;
                            c_toks[nc]  = tr.tok[cid];
                            nc++;
                        }
                    }
                    if (pf.on) pf.tp = now_s();
                    bool row_fast = (cur_node < m->head_fast_rows);
                    float *ti = row_fast
                              ? (m->logits ? m->logits : model_spec_row_logits(m, cur_node))
                              : model_spec_row_logits(m, cur_node);
                    if (pf.on) pf.logits += now_s() - pf.tp;
                    if (!ti) {
                        if (model_forward_failed(m)) e->fwd_failed = true;
                        else e->oom = true;
                        goto out;
                    }
                    if (e->mtp_on) model_mtp_note_row(m, cur_node);
                    int matched_j = -1;
                    int tok = gen_choose_tree_row(e, ti, cur_node, ok, round_pos + A,
                                                  c_toks, nc, &matched_j);
                    if (tok < 0) {
                        if (!model_kv_compact_tree(m, round_pos, idx, A))
                            e->fwd_failed = true;
                        e->pos = round_pos + A;
                        if (!on_branch_a) dpos_rewind(e, round_pos + 1);
                        dpos_rewind(e, e->pos);
                        cur = -1;
                        if (e->fwd_failed || e->oom) goto out;
                        goto done;
                    }
                    bool gone = gen_consume(e, tok, cb, ud);
                    bool cdone = gen_turn_done(e);
                    if (matched_j >= 0 && !gone) {
                        int next_node = c_nodes[matched_j];
                        e->hist[round_pos + A] = tok;
                        idx[A++] = next_node;
                        on_branch_a = on_branch_a && tr.branch_a[next_node];
                        e->spec_st.accepted++;
                        round_acc++;
                        if (tr.src[next_node] == 2) e->spec_st.lk_accepted++;
                        else if (tr.src[next_node] == 3) {
                            e->spec_st.lk_accepted++;
                            e->spec_st.hint_accepted++;
                        }
                        if (e->mtp_on) model_mtp_feed(m, tok);
                        if (cdone) {
                            if (!model_kv_compact_tree(m, round_pos, idx, A)) {
                                e->fwd_failed = true;
                                goto out;
                            }
                            e->hit_stop = true;
                            e->pos = round_pos + A;
                            if (!on_branch_a) dpos_rewind(e, round_pos + 1);
                            dpos_rewind(e, e->pos);
                            goto out;
                        }
                        cur_node = next_node;
                        continue;
                    }
                    if (pf.on) pf.tp = now_s();
                    if (!model_kv_compact_tree(m, round_pos, idx, A)) {
                        e->fwd_failed = true;
                        goto out;
                    }
                    if (pf.on) pf.sync += now_s() - pf.tp;
                    e->pos = round_pos + A;
                    if (e->hist && e->pos < m->n_ctx) e->hist[e->pos] = tok;
                    if (!on_branch_a) dpos_rewind(e, round_pos + 1);
                    dpos_rewind(e, e->pos);
                    if (cdone) {
                        e->hit_stop = true;
                        goto out;
                    }
                    cur = tok;
                    if (worth.enabled) {
                        spec_worth_observe(&worth, tr.n - 1, round_acc, A,
                                           (now_s() - round_t0) * 1e3, false);
                    }
                    if (gone) goto done;
                    break;
                }
                if (cur < 0) break;
                continue;
            }
        }

        // prompt-lookup drafts: the context hist[0..pos] (the pending token
        // included) is the only source; a miss drafts nothing and the round
        // is a one-row verify, i.e. plain decoding plus the search
        if (pf.on) pf.tp = now_s();
        if (!want_tree && !nd && !worth_paused && e->lookup_on && e->hist) {
            int cap = K;
            if (max_new >= 0 && cap > max_new - e->gen_count) cap = max_new - e->gen_count;
            if (cap > lim - e->pos - 1) cap = lim - e->pos - 1;
            int lk = 0, hk = 0;
            if (cap > 0) nd = lk = engine_lookup_draft(e->hist, e->pos + 1, cap, d);
            for (int j = 0; j < lk; j++) d_src[j] = 2;
            // the caller's hints, when the context itself had no match
            if (!nd && cap > 0 && e->hint_len > 0) {
                nd = lk = hk = engine_hint_draft(e->hist, e->pos + 1, e->hint,
                                                 e->hint_len, cap, d);
                for (int j = 0; j < hk; j++) d_src[j] = 3;
            }
            e->spec_st.drafted += nd; e->spec_st.lk_drafted += lk; e->spec_st.hint_drafted += hk;
        }
        // Zero-VRAM hybrid >= 6-gram prompt/output burst before MTP or Draft Model
        if (!want_tree && !nd && (e->mtp_on || dm) && !e->lookup_on && e->hist && h_cap > 0) {
            int hb = engine_lookup_draft_min(e->hist, e->pos + 1, 6, 8, h_cap, d);
            if (hb > 0) {
                nd = hb;
                for (int j = 0; j < hb; j++) d_src[j] = 2;
                e->spec_st.drafted += hb;
                e->spec_st.lk_drafted += hb;
            }
        }
        if (pf.on) pf.draft += now_s() - pf.tp;
        // NextN/MTP head drafts (no draft model). The head holds the pair
        // for every token the target consumed plus the pending one; its
        // logits propose x_{pos+1}, then chained rows (the head's own hidden
        // as the next h, the reference driver's convention) propose the
        // following positions. Provisional rows land at pos+1.. and are
        // overwritten by the true pairs once those tokens are known.
        if (pf.on) pf.tp = now_s();
        if (!want_tree && !nd && !worth_paused && !dm && e->mtp_on && k_cap > 0) {
            if (model_mtp_position(m) != e->pos + 1)
                model_mtp_reset(m, e->pos + 1); // desynced: no draft this round
            const float cmin = e->draft_conf_min;
            if (cmin > 0.0f) {
                int mv = (m->mtp_vocab > 0 && m->mtp_vocab < m->n_vocab) ? m->mtp_vocab : m->n_vocab;
                float *ml = model_mtp_draft_logits(m);
                int best = ml ? fp_argmax_f32(ml, mv) : -1;
                const float *h = model_mtp_hidden(m);
                while (best >= 0 && nd < k_cap && e->pos + nd + 1 < lim) {
                    bool conf_ok = engine_draft_conf_ok(ml, mv, best, cmin);
                    if (nd > 0 && !conf_ok) break;
                    d_src[nd] = 0;
                    d[nd++] = best;
                    e->spec_st.drafted++;
                    if (!conf_ok || nd >= k_cap || e->pos + nd + 1 >= lim) break;
                    ml = model_mtp_step(m, h, best, e->pos + nd);
                    best = ml ? fp_argmax_f32(ml, mv) : -1;
                    h = model_mtp_hidden(m);
                }
            } else {
                int best = model_mtp_draft_token(m);
                const float *h = model_mtp_hidden(m);
                while (best >= 0 && nd < k_cap && e->pos + nd + 1 < lim) {
                    d_src[nd] = 0;
                    d[nd++] = best;
                    e->spec_st.drafted++;
                    if (nd >= k_cap) break;
                    best = model_mtp_step_token(m, h, best, e->pos + nd);
                    h = model_mtp_hidden(m);
                }
            }
        }
        if (!want_tree && !nd && !worth_paused && dm && dm->dflash && k_cap > 0) {
            nd = dflash_propose(dm->dflash, m, cur, e->pos, k_cap, lim,
                                e->stop_ids, e->n_stop, e->req_stop_ids, e->n_req_stop,
                                e->ignore_eos, d);
            e->dpos = e->pos;
            e->spec_st.drafted += nd;
        }
        // catch the draft model up on hist[dpos..pos], the pending token
        // included, so its drafts start at pos+1
        while (!want_tree && !nd && !worth_paused && dm && !dm->dflash && k_cap > 0 && e->dpos <= e->pos) {
            int want = e->pos + 1 - e->dpos;
            int chunk = want < dm->n_batch ? want : dm->n_batch;
            if (e->dpos + chunk > dm->n_ctx) { dl = NULL; break; }
            dl = model_forward_batch(dm, e->hist + e->dpos, chunk, e->dpos,
                                     e->dpos + chunk == e->pos + 1);
            e->dpos += chunk;
            e->spec_st.draft_fed += chunk;
        }
        // a recurrent draft's fold now covers hist[0..pos], the pending token
        // included: the point a rejection returns to (dpos_rewind)
        if (!want_tree && !nd && !worth_paused && dl && dm && !dm->dflash && k_cap > 0 && model_has_recurrent(dm))
            e->dsnap = model_recurrent_snapshot(dm, e->dpos) ? e->dpos : -1;
        // draft up to k_cap tokens greedily (nd == 0 degrades to plain decoding)
        const float cmin = e->draft_conf_min;
        while (!want_tree && !gr && !worth_paused && dl && dm && !dm->dflash && nd < k_cap && e->pos + nd + 1 < lim &&
               e->dpos + 1 < dm->n_ctx) {
            int best = sample_argmax(dl, dm->n_vocab);
            if (best >= m->n_vocab) break; // padding id the target can't embed
            bool conf_ok = engine_draft_conf_ok(dl, dm->n_vocab, best, cmin);
            if (nd > 0 && !conf_ok) break;
            d_src[nd] = 0;
            d[nd++] = best;
            e->spec_st.drafted++;
            if (cmin > 0.0f && !conf_ok) break;
            dl = model_forward(dm, best, e->dpos++);
        }
        // Hybrid >= 5-gram tail extension / paused fallback for MTP & Draft Model
        if (!want_tree && !gr && (e->mtp_on || dm) && !e->lookup_on && e->hist && nd < h_cap) {
            int added = 0;
            if (nd > 0) {
                added = spec_lookup_tail_extend(e->hist, e->pos + 1, d, nd, h_cap, 5);
            } else if (worth_paused && h_cap > 0) {
                added = engine_lookup_draft_min(e->hist, e->pos + 1, 5, 8, h_cap, d);
            }
            if (added > 0) {
                for (int j = 0; j < added; j++) d_src[nd + j] = 2;
                nd += added;
                e->spec_st.drafted += added;
                e->spec_st.lk_drafted += added;
            }
        }
        // Tracer 6: the batched verify below advances a recurrent TARGET's fold
        // through every row; snapshot the round-start fold so a partially-
        // accepted round can roll back to the accepted prefix (spec_fold_sync).
        if (pf.on) pf.draft += now_s() - pf.tp;
        int round_pos = e->pos;
        b[0] = cur;
        int nb = nd + 1;
        if (nd && model_has_recurrent(m))
            model_recurrent_snapshot(m, round_pos);
        // one batched target forward computes every row's hidden state; row
        // logits are pulled lazily as the walk reaches them. A backend that
        // cannot serve the keep-forward gets a solo forward of the pending
        // token instead: plain decoding, one row.
        float *row0 = NULL;
        if (pf.on) pf.tp = now_s();
        engine_arm_head_readout(e);
        // Nothing drafted: the round is one decode step, so it takes the
        // decode path itself, the same bits (test-spec-identity) and on CUDA
        // the captured graph the keep-forward does not use (a one-row verify
        // ran eager launches; lookup rounds with no match are most rounds on
        // text unlike the prompt). MTP reads the round's hidden rows, so it
        // keeps the verify forward unless worth_paused uses graph decode's mtp_save_rows.
        bool solo = nd == 0 && (!e->mtp_on || worth_paused);
        if (solo) {
            row0 = model_forward(m, cur, e->pos);
        } else if (!model_forward_verify(m, b, nb, e->pos)) {
            nd = 0; nb = 1;
            solo = true;
            row0 = model_forward(m, cur, e->pos);
        }
        if (solo && !row0) {
            // the decode step returned no row: the turn ends as an error,
            // never on a stale verify row (engine_gen_step's rule)
            if (model_forward_failed(m)) e->fwd_failed = true;
            else e->oom = true;
            if (pf.on) pf.verify += now_s() - pf.tp;
            goto out;
        }
        if (pf.on) pf.verify += now_s() - pf.tp;
        // walk the rows: 0 = the pending token, 1..nd = the drafts. Row i's
        // logits sample the token for position pos+i+1, which must equal
        // draft d[i] (= b[i+1]) for the walk to continue.
        int i = 0;
        int round_acc = 0;
        for (; i <= nd; i++) {
            if (max_new >= 0 && e->gen_count >= max_new) break;
            // Row i consumes position pos+i and proposes pos+i+1. The
            // final context row has no seat for its bonus token. Leave via
            // the consumed-prefix cleanup below, keeping its KV but emitting
            // nothing beyond hist's allocation (also read by transcripts).
            if (e->pos + i + 1 >= m->n_ctx) break;
            if (e->stop && e->stop(e->stop_ud)) break;
            if (pf.on) pf.tp = now_s();
            bool row_fast = (i < m->head_fast_rows);
            float *ti = row_fast
                      ? (m->logits ? m->logits : (i == 0 && row0 ? row0 : model_spec_row_logits(m, i)))
                      : ((i == 0 && row0) ? row0 : model_spec_row_logits(m, i));
            if (pf.on) pf.logits += now_s() - pf.tp;
            if (!ti) {
                if (!solo && m->ink2 && model_inkling2_verify_enabled(m))
                    (void)model_inkling2_verify_commit(m, 0);
                if (model_forward_failed(m)) e->fwd_failed = true;
                else e->oom = true;
                goto out;
            }
            // b[i] is consumed: its hidden is the head's h for the next pair
            if (e->mtp_on) model_mtp_note_row(m, i);
            int tok = gen_choose_row(e, ti, i, ok, e->pos + i + 1);
            if (tok < 0) {
                // no continuation, an allocation/device failure or a stop token:
                // the turn ends with the consumed rows' KV kept
                e->pos += i + 1;
                spec_fold_sync(e, b, i + 1, nb, round_pos);
                dpos_rewind(e, e->pos);
                cur = -1;
                if (e->fwd_failed || e->oom) goto out;
                goto done;
            }
            bool gone = gen_consume(e, tok, cb, ud);
            bool cdone = gen_turn_done(e);
            if (i < nd && tok == d[i] && !gone) {
                e->hist[e->pos + i + 1] = tok; // accepted: its KV is already right
                e->spec_st.accepted++;
                round_acc++;
                if (d_src[i] == 1) e->spec_st.gr_accepted++;
                else if (d_src[i] == 2) e->spec_st.lk_accepted++;
                else if (d_src[i] == 3) { e->spec_st.lk_accepted++; e->spec_st.hint_accepted++; }
                if (e->mtp_on) model_mtp_feed(m, tok); // pair (h of row i, tok)
                if (cdone) {
                    if (gr) gtrace_emit(e, i + 1, -1, -1, -1);
                    e->hit_stop = true;
                    e->pos += i + 2;
                    spec_fold_sync(e, b, i + 2, nb, round_pos);
                    dpos_rewind(e, e->pos);
                    goto out;
                }
                continue;
            }
            // mismatch, bonus position, or aborted: rows 0..i are consumed and
            // the real token becomes the next round's pending token
            if (gr) gtrace_emit(e, i < nd ? i : nd,
                                i < nd ? i : -1,
                                i < nd ? d[i] : -1,
                                i < nd ? tok : -1);
            e->pos += i + 1;
            // roll a recurrent fold back to the consumed prefix BEFORE the
            // next forward folds on top of it
            if (pf.on) pf.tp = now_s();
            spec_fold_sync(e, b, i + 1, nb, round_pos);
            if (pf.on) pf.sync += now_s() - pf.tp;
            if (e->hist && e->pos < m->n_ctx) e->hist[e->pos] = tok;
            if (cdone) {
                e->hit_stop = true;
                dpos_rewind(e, e->pos);
                goto out;
            }
            cur = tok;
            // the draft's KV beyond the consumed prefix was computed from the
            // abandoned drafts; the next catch-up refeeds from here (the
            // pending token included), which also refreshes dl
            dpos_rewind(e, e->pos);
            if (worth.enabled) {
                spec_worth_observe(&worth, nd, round_acc, round_acc + 1,
                                   (now_s() - round_t0) * 1e3, solo);
            }
            if (gone) {
                // An aborted callback is not only a client that left: a
                // matched stop sequence arrives here too, and leaving by this
                // door skipped the close entirely, so the caller was served a
                // constrained document with no legal ending at all. The solo
                // loop always closes (engine_gen_end does), and which loop
                // served the request must not decide what the client gets.
                goto done;
            }
            i = -1; // signal: already advanced
            break;
        }
        if (i >= 0) {
            // budget or stop poll hit before row i was sampled: rows 0..i are
            // consumed (b[i] was emitted by row i-1's accept), nothing pends
            e->pos += i + 1;
            spec_fold_sync(e, b, i + 1, nb, round_pos);
            dpos_rewind(e, e->pos);
            if (e->mtp_on) model_mtp_note_row(m, i);
            cur = -1;
            break;
        }
    }
done:
    if (cur >= 0 && e->pos < m->n_ctx) {
        // forward the pending token so the KV covers hist[0..pos) exactly as
        // the solo path leaves it (a continuing chat feeds from here)
        if (pf.on) pf.tp = now_s();
        rope_reach(e, e->pos + 1);
        model_forward(m, cur, e->pos);
        if (pf.on) pf.tail += now_s() - pf.tp;
        if (e->mtp_on) {
            model_mtp_feed(m, cur);
            model_mtp_note_row(m, 0);
        }
        e->pos++;
        dpos_rewind(e, e->pos);
    }
    constraint_close(e, cb, ud);
out:
    m->head_readout_mode = HEAD_READOUT_FULL;
    m->head_fast_rows = 0;
    // the one exit: a completed document or a guard stop arrives here without
    // the pending-token forward and the close above, every other end through them
    if (gen_time) *gen_time = now_s() - t0;
    spec_report(e, &pf);
    return e->gen_count;
}

// ------------------------------------------------- the generation step
// A decode step has two halves: the per-sequence work (sample, constrain,
// stop-check, stream) and the forward that produces the next step's logits.
// Continuous batching keeps the first and takes the second away, because one
// thread issues every batched forward (model_batch_decode). engine_generate
// below is written on the same three calls the scheduler uses, so there is
// one copy of the sampler/schema/stop/stream logic.

void engine_gen_begin(engine *e, int max_new) {
    if (e->m) e->m->route_micro_tiles_seen = false;
    if (e->m && e->m->micro_steps) micro_sched_reset(e->m->micro_steps);   // R3.72
    e->hit_stop  = false; e->stop_id = -1;
    engine_fault_clear(e);
    e->constraint_fault[0] = 0;
    e->lp_count  = 0;
    e->stop_lp_at = -1; e->stop_lp = 0;
    e->gen_max   = max_new;
    e->gen_count = 0;
    e->prelude_count = 0;
    e->prelude_exhausted = false;
    e->prelude_max = max_new < 0 ? 0 : (max_new > 1 ? max_new / 2 : max_new);
    // think_on is NOT reset: a prompt that primed the reasoning turn
    // (engine_think_started) opened it before generation began.
    e->think_tokens = 0;
    e->think_forcing = e->think_forced = false;
    e->think_force_n = e->think_force_at = 0;
    e->loop_hits = 0; e->loop_stop = false;
    e->gen_start = e->pos;
    e->pending_pos = -1;
    e->gen_t0    = now_s();
}

// Everything a step does with a token after choosing it and before handing
// it out: its bytes through the constraint validator and to the caller, the
// reasoning and loop trackers, the counts, the prelude budget. Shared with
// engine_gen_resume, which replays generated tokens through exactly this, so
// a resumed generation's state is the one the step built, by construction.
// True when the step must end the generation (the caller left, or closing a
// prelude failed).
static bool gen_consume(engine *e, int tok, gen_cb cb, void *ud) {
    char buf[512];
    int n = decode_piece(e, tok, buf, sizeof(buf));
    bool in_prelude = (e->schema || e->json_mode) &&
                      e->constraint_phase != CP_OUTPUT;
    int rc = e->schema && n > 0
               ? constraint_accept(e, true, buf, n, cb, ud)
           : e->json_mode && n > 0
               ? constraint_accept(e, false, buf, n, cb, ud)
           : cb && n > 0 ? cb(ud, buf, n) : 0;
    if (!rc && (e->schema || e->json_mode))
        rc = constraint_control_accept(e, tok, e->schema != NULL, cb, ud);
    if (!rc && e->schema && n == 0 && constraint_spelling_ok(e, tok, true)) {
        const char *sp = tok_raw(e->tok, tok);
        rc = constraint_accept(e, true, sp, (int)strlen(sp), cb, ud);
    }
    think_track(e, tok, buf, n);
    loop_guard_check(e);
    if (rc != 0) { e->gen_count++; return true; } // client gone
    e->gen_count++;
    if (in_prelude && (e->constraint_phase == CP_PROBE ||
                       e->constraint_phase == CP_THINK) && e->prelude_max > 0 &&
        ++e->prelude_count >= e->prelude_max) {
        e->prelude_exhausted = true;
        // A model that opens a thinking block and never closes it must not end
        // the request with an empty document: under an active constraint the
        // prelude is not the deliverable, so the budget cap closes the
        // prelude: the phase moves to output, the payload validator is reset,
        // and the rest of the budget goes on the payload. prelude_exhausted
        // still records why, so the server keeps reporting "reasoning_limit".
        // No `else`: `in_prelude` already required a constraint, so an
        // unconstrained turn never reaches this bound and runs to max_tokens.
        if (constraint_finish_think(e, e->schema != NULL, cb, ud) != 0)
            return true;
    }
    return false;
}

// RUNNER_TEST_STEP_DELAY_MS=N sleeps N ms before every generation step: a
// test hook. A fixture model generates thousands of tokens a second, so a
// test of what the server reports DURING a request, or of what a disconnect
// leaves behind, has nothing to observe without it. Read once; 0 when unset.
static int test_step_delay_ms(void) {
    static _Atomic int ms = -1;
    if (ms < 0) {
        const char *v = getenv("RUNNER_TEST_STEP_DELAY_MS");
        int d = v && *v ? atoi(v) : 0;
        ms = d < 0 ? 0 : d;   // one store: another thread never sees a draft
    }
    return ms;
}

int engine_gen_step(engine *e, const float *logits, gen_cb cb, void *ud,
                    int32_t *next_tok, int *next_pos) {
    if (test_step_delay_ms()) plat_sleep_ms(test_step_delay_ms());
    // Arriving here at all means the caller forwarded the row the previous
    // step handed out -- `logits` is that forward's result. Anything still
    // outstanding when engine_gen_end runs was abandoned instead.
    e->pending_pos = -1;
    // No row: the forward that should have made it failed. The turn ends as
    // an error, not by sampling one; the device's failure says so, any other
    // is the allocation's (the scheduler and session loops ask the same).
    if (!logits) {
        if (model_forward_failed(e->m)) e->fwd_failed = true;
        else e->oom = true;
        return ENGINE_STEP_DONE;
    }
    if (!((e->gen_max < 0 || e->gen_count < e->gen_max) && e->pos < e->m->n_ctx))
        return ENGINE_STEP_DONE;
    lp_pre pre;
    pre.lse = 0; pre.n_snap = 0;
    bool want_lp = e->lp_cap && e->lp_count < e->lp_cap;
    if (want_lp) lp_capture_pre(e, logits, &pre);
    if (e->cl_cap) cl_capture(e, logits);
    int tok = gen_choose(e, (float *)logits, engine_sample_filter(e), e->pos);
    if (tok < 0) {
        // The stop's own decision, recorded beside the aligned arrays rather
        // than in them (see engine.h). lp_capture_pre already filled this
        // slot's alternatives; only the chosen value and the index are new.
        if (e->stop_id >= 0 && want_lp) {
            float raw = logits[e->stop_id];
            for (int i = 0; i < pre.n_snap; i++)
                if (pre.snap_ids[i] == e->stop_id) { raw = pre.snap[i]; break; }
            e->stop_lp = raw - pre.lse;
            e->stop_lp_at = e->lp_count;
        }
        return ENGINE_STEP_DONE;
    }
    if (want_lp) {
        float raw = logits[tok]; // unmutated unless in the penalty window
        for (int i = 0; i < pre.n_snap; i++)
            if (pre.snap_ids[i] == tok) { raw = pre.snap[i]; break; }
        e->lp_ids[e->lp_count]    = tok;
        e->lp_chosen[e->lp_count] = raw - pre.lse;
        e->lp_count++;
    }
    // Written before the exits below: a token that completes a constrained
    // document (or trips the loop guard) is counted and delivered but never
    // forwarded, and a record's output tokens are read from hist. It used to
    // be written only on the way to its forward, so such a record named
    // whatever hist held there instead of the turn's last token.
    if (e->hist && e->pos < e->m->n_ctx) e->hist[e->pos] = tok;
    if (gen_consume(e, tok, cb, ud)) return ENGINE_STEP_DONE;
    if (gen_turn_done(e)) { e->hit_stop = true; return ENGINE_STEP_DONE; }
    // the token goes to position e->pos: the sequence then holds one more
    rope_reach(e, e->pos + 1);
    *next_tok = (int32_t)tok;
    *next_pos = e->pos++;
    e->pending_pos = *next_pos;
    return ENGINE_STEP_MORE;
}

int engine_gen_end(engine *e, gen_cb cb, void *ud, double *gen_time) {
    // A step whose forward never happened (a deadline, a failed microbatch, a
    // shutdown -- see sched_generate) owns no KV row: give it back before
    // anything reads e->pos as the extent of this sequence's cache.
    if (e->pending_pos >= 0) {
        e->pos = e->pending_pos;
        dpos_rewind(e, e->pos);
        e->pending_pos = -1;
    }
    constraint_close(e, cb, ud);
    if (gen_time) *gen_time = now_s() - e->gen_t0;
    return e->gen_count;
}

// ---- session images (R1.3) --------------------------------------------------

size_t engine_state_bytes_at(const model_t *m, int n) {
    if (!m || n <= 0 || m->ink2) return 0;
    size_t t = 0;
    for (int l = 0; l < m->n_layer; l++) {
        if (model_kv_owner(m, l) != l) continue;
        t += (size_t)pfx_rows(m, l, n) * model_kv_row_bytes_sum(m, l);
    }
    t += model_recurrent_blob_bytes(m);
    return t;
}

size_t engine_state_bytes(const engine *e) {
    return e ? engine_state_bytes_at(e->m, e->pos) : 0;
}

bool engine_state_save(const engine *e, uint8_t *dst) {
    // an image carries no ring watermark: a ring with a hole below its span
    // (a rewind before this point) cannot be imaged whole
    if (!e || !e->m || !dst ||
        (model_kv_ring_active(e->m) && e->m->kv_ring_lo > pfx_ring_first(e->m, e->pos)))
        return false;
    // R4.40: an image says how many tokens it holds, not which LongRoPE set
    // rotated them; the loader takes the set that length takes. A sequence
    // left short of its prompt under the long set (a stopped prefill) is
    // the one state where the two differ, and it is not imaged.
    if (model_rope_wants_long(e->m, e->pos) != e->m->rope_long) return false;
    return pfx_save_core(e->m, dst, e->pos, false);
}

bool engine_state_load(engine *e, const int32_t *hist, int n, const uint8_t *src) {
    if (!e || !e->m || !e->hist || !src || n < 1 || n > e->m->n_ctx || !model_state_resumable(e->m))
        return false;   // R4.48.57: before anything changes
    engine_reset(e);
    model_rope_for_len(e->m, n);   // the set an image of n tokens was made with
    pfx_load(e->m, src, n, n, pfx_ring_first(e->m, n));
    if (model_has_recurrent(e->m)) {
        size_t kvb = engine_state_bytes_at(e->m, n) - model_recurrent_blob_bytes(e->m);
        if (!model_recurrent_blob_load(e->m, src + kvb, hist, n)) return false;
    }
    memcpy(e->hist, hist, sizeof(int32_t) * (size_t)n);
    e->pos = n;
    e->rewind_how = REWIND_NONE;
    // R3.60: the state bytes carry no scored mark, so the loaded rows are of
    // unknown provenance: the resume that loaded them continues from them, a
    // later request refeeds them and none is published. A caller that knows
    // the mark (a session image that carries it) sets e->scored_from after.
    e->scored_from = 0;
    e->rows_route = 0;   // and of no route this engine can name
    return true;
}

void engine_gen_resume(engine *e, int max_new, int n_prompt, int n_generated) {
    int end = e->pos;
    e->pos = n_prompt;
    engine_gen_begin(e, max_new);     // gen_start = the prompt's end, as it was
    for (int i = 0; i < n_generated; i++) {
        int tok = e->hist[n_prompt + i];
        sampler_accept(e->smp, tok);
        if (e->stat_gen) atomic_fetch_add(e->stat_gen, 1);
        gen_consume(e, tok, NULL, NULL);
        e->pos++;
    }
    e->pos = end;
    e->pending_pos = -1;
}

// The speculative walk owns its own forwards and cannot interleave with
// logprob/choice-logprob capture (both hook the solo step path).
bool engine_wants_spec(const engine *e) {
    if (e->lp_cap || e->cl_cap) return false;
    if (e->dm || e->mtp_on || e->lookup_on) return true;
    return e->gram_ff && (e->schema || e->json_mode);
}

// Draft width per backend and draft source
// (docs/compat-reports/r3.3.7-draft-width-defaults-2026-11-03). On CUDA a
// verify row costs about 0.2 of a step up to eight rows, so a lookup round
// takes 7 (the ninth row steps off the exact route); the NextN head pays its
// own draft step per token and does best at 2. Everywhere else 4: the CPU's
// verify row costs 0.45 to 0.78 of a step, and a partial offload keeps CPU
// layers that pay that per row. An adaptive width was measured and lost.
int engine_draft_k(const engine *e) {
    if (e->m && e->m->nemochonk) {
        int cap = model_spec_rollback_max_rows(e->m) - 1;
        if (cap < 1) cap = 1;
        if (e->draft_k > 0) return e->draft_k < cap ? e->draft_k : cap;
        return cap; // Depth-3 MTP / 5-slot GDP ring -> W <= 4 (1 + 3) verify
    }
    if (e->m && e->m->kimi) {
        int cap = model_spec_rollback_max_rows(e->m) - 1;
        if (cap < 1) cap = 1;
        int def_k = model_kimi_mtp_default_k(e->m);
        if (def_k > cap) def_k = cap;
        if (e->draft_k > 0) return e->draft_k < cap ? e->draft_k : cap;
        return def_k; // DSpark block_size = 7 / 10-slot KDA ring -> W <= 8 (1 + 7) verify
    }
    if (e->dm && e->dm->dflash) {
        int max_k = dflash_max_k(e->dm->dflash);
        int k = e->draft_k > 0 ? e->draft_k : dflash_default_k(e->dm->dflash);
        return k > max_k ? max_k : k;
    }
    if (e->draft_k > 0) return e->draft_k;
    if (engine_cuda_full(e) && !e->dm) {
        if (e->mtp_on) return 2;
        if (e->lookup_on) return 7;
    }
    return 4;
}

bool engine_cuda_full(const engine *e) {
    const model_t *m = e->m;
    return m && !m->ink2 && !m->nemochonk && !m->kimi && !strcmp(model_backend_name(m), "cuda") && m->gpu_layers >= m->n_layer;
}

void engine_note_draft_route(engine *e) {
    const char *src = e->dm ? "model" : e->mtp_on ? "mtp" : e->lookup_on ? "lookup" : NULL;
    if (e->m) model_route_draft(e->m, src, src && e->draft_default);
}

static bool engine_draft_scope_forced(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RUNNER_TEST_DRAFT_SCOPE");
        on = v && *v && strcmp(v, "0") != 0;
    }
    return on;
}

bool engine_lookup_default(const engine *e, bool source_chosen) {
    return !source_chosen && (engine_cuda_full(e) || engine_draft_scope_forced()) &&
           model_spec_verify_ok(e->m);
}

int engine_lookup_draft_min(const int32_t *hist, int len, int min_n, int max_n,
                            int k, int32_t *out) {
    if (!hist || !out || k <= 0) return 0;
    if (min_n < 3) min_n = 3;
    if (max_n > 12) max_n = 12;
    if (min_n > max_n || len < min_n + 1) return 0;
    const int32_t s0 = hist[len - 1], s1 = hist[len - 2], s2 = hist[len - 3];
    for (int n = max_n; n >= min_n; n--) {
        if (len < n + 1) continue;
        for (int end = len - 2; end >= n - 1; end--) {
            if (hist[end] != s0 || hist[end - 1] != s1 || hist[end - 2] != s2)
                continue;
            bool match = true;
            for (int c = 3; c < n; c++) {
                if (hist[end - c] != hist[len - 1 - c]) { match = false; break; }
            }
            if (!match) continue;
            int nd = 0, next = end + 1, P = len - next;
            for (int t = next; nd < k; t++, nd++)
                out[nd] = t < len ? hist[t] : out[nd - P];
            return nd;
        }
    }
    return 0;
}

int engine_lookup_draft(const int32_t *hist, int len, int k, int32_t *out) {
    if (!hist || !out || k <= 0 || len < ENGINE_LOOKUP_N_MIN + 1) return 0;
    // Single-pass reverse scan anchored on the mandatory trailing 3-gram
    // (ENGINE_LOOKUP_N_MIN == 3, ENGINE_LOOKUP_N_MAX == 5): every 3-, 4-, or
    // 5-gram match ends at `end` <= len - 2 with hist[end-2..end] == hist[len-3..len-1].
    _Static_assert(ENGINE_LOOKUP_N_MIN == 3 && ENGINE_LOOKUP_N_MAX == 5,
                   "single-pass reverse lookup assumes N_MIN=3, N_MAX=5");
    const int32_t s0 = hist[len - 1], s1 = hist[len - 2], s2 = hist[len - 3];
    const int32_t s3 = len >= 5 ? hist[len - 4] : 0;
    const int32_t s4 = len >= 6 ? hist[len - 5] : 0;
    int best4_end = -1, best3_end = -1;
    for (int end = len - 2; end >= 2; end--) {
        if (hist[end] != s0 || hist[end - 1] != s1 || hist[end - 2] != s2) continue;
        if (len >= 6 && end >= 4 && hist[end - 3] == s3 && hist[end - 4] == s4) {
            int nd = 0, next = end + 1, P = len - next;
            for (int t = next; nd < k; t++, nd++)
                out[nd] = t < len ? hist[t] : out[nd - P];
            return nd;
        }
        if (best4_end < 0 && len >= 5 && end >= 3 && hist[end - 3] == s3)
            best4_end = end;
        else if (best3_end < 0)
            best3_end = end;
    }
    int win_end = best4_end >= 0 ? best4_end : best3_end;
    if (win_end < 0) return 0;
    int nd = 0, next = win_end + 1, P = len - next;
    for (int t = next; nd < k; t++, nd++)
        out[nd] = t < len ? hist[t] : out[nd - P];
    return nd;
}

int engine_hint_draft(const int32_t *hist, int len, const int32_t *hint,
                      int hint_len, int k, int32_t *out) {
    if (!hist || !hint || !out || k <= 0 || hint_len <= 0) return 0;
    for (int n = ENGINE_LOOKUP_N_MAX; n >= ENGINE_LOOKUP_N_MIN; n--) {
        if (len < n) continue;
        const int32_t *suf = hist + len - n;
        // an occurrence starts at j and needs one token after it, in the
        // same run: hint[j..j+n-1] == suf and hint[j+n] is not a separator
        for (int j = 0; j + n < hint_len; j++) {
            int i = 0;
            while (i < n && hint[j + i] == suf[i]) i++;
            if (i < n) continue;        // a separator never equals a token id
            int nd = 0;
            for (int t = j + n; t < hint_len && nd < k && hint[t] >= 0; t++)
                out[nd++] = hint[t];
            if (nd) return nd;
        }
    }
    return 0;
}

int engine_generate(engine *e, float *logits, int max_new,
                    gen_cb cb, void *ud, double *gen_time) {
    if (engine_wants_spec(e)) {
        // the speculative walk has exits that bypass constraint_close (a
        // completed document, a client that left); release here so no path
        // out of a generation keeps the recording alive
        int n = engine_generate_spec(e, logits, max_new, cb, ud, gen_time);
        cdoc_release(e);
        return n;
    }
    engine_gen_begin(e, max_new);
    int32_t tok; int pos;
    while (engine_gen_step(e, logits, cb, ud, &tok, &pos) == ENGINE_STEP_MORE) {
        if (e->stop && e->stop(e->stop_ud)) break;
        engine_arm_head_readout(e);
        logits = e->step_fwd ? e->step_fwd(e->step_fwd_ud, e->m, tok, pos)
                             : model_forward(e->m, tok, pos);
    }
    if (e->m) {
        e->m->head_readout_mode = HEAD_READOUT_FULL;
        e->m->head_fast_rows = 0;
    }
    return engine_gen_end(e, cb, ud, gen_time);
}
