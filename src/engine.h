// One generation: prompt, sampling loop, constraints, KV reuse.
#ifndef RUNNER_ENGINE_H
#define RUNNER_ENGINE_H

#include <stdint.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include "model.h"
#include "tokenizer.h"
#include "sample.h"
#include "schema.h"
#include "jsonmode.h"

// return nonzero to abort generation (e.g. client disconnected)
typedef int (*gen_cb)(void *ud, const char *bytes, int n);

// Forced-close budget: the transition sentence plus the close token. Sized
// for a byte-fallback vocabulary, where a short English sentence can cost one
// token per byte (the CI fixture spells the default line in 50-odd tokens
// where a real vocabulary spends a dozen). A sentence that does not fit is
// never truncated: half a sentence in the model's voice is worse than none,
// so a caller's is refused at the request and the built-in default falls
// back to the bare close.
#define THINK_FORCE_MAX 256

typedef struct { int32_t id; float lp; } lp_alt; // logprob alternative

// JC-R1 constrained-choice posterior: one DECISION POINT — a constrained
// sampling step where >= 2 of the probed top candidates were legal under
// the active schema/JSON constraint. prob[] is the softmax renormalized
// over the legal probed set (raw logits, temperature-free); coverage is
// the full-softmax mass of everything probed, so a consumer can see how
// much distribution the probe examined; legal_mass is the full-softmax mass
// of the legal probed candidates, the renormalizer prob[] was divided by,
// so a forced choice between continuations the model barely considers
// (legal_mass 1e-4, posteriors that still sum to 1) can be told from a
// real one. Alternatives beyond CL_MAX_ALT count toward
// n_legal/renormalization but are not stored.
#define CL_MAX_ALT 8
typedef struct {
    int32_t pos;                 // emitted-token index in this generation
    int32_t n_legal;             // legal candidates among the probed set
    int32_t n_probed;            // candidates probed (n_legal of them legal)
    float   coverage;            // full-softmax mass of ALL probed candidates
    float   legal_mass;          // full-softmax mass of the LEGAL probed ones
    int32_t ids[CL_MAX_ALT];     // legal alternatives, descending probability
    float   prob[CL_MAX_ALT];    // renormalized over the legal probed set
    float   raw_lp[CL_MAX_ALT];  // full-vocab log-softmax of each
} cl_rec;

typedef struct {
    model_t   *m;
    tokenizer *tok;
    sampler   *smp;
    int  pos;              // next free KV slot
    int  stop_ids[TOK_STOP_MAX];
    int  n_stop;
    // Stop ids the REQUEST added: a stop string that spells a control token
    // exactly, stop_token_ids, or Inkling turn-header stops in unconstrained chat.
    // Live for one request; completion_cleanup clears them.
    int  req_stop_ids[16];
    int  n_req_stop;
    bool ignore_eos;
    bool hit_stop;         // last generate ended on a stop token / json done
    // The terminator the last generate ended on, when it ended on a TOKEN
    // (an engine stop id or a request stop id): its vocabulary id, else -1
    // (stop string, budget, constraint close, no legal continuation). The
    // server reports it beside finish_reason, since "stop" alone cannot tell
    // Muse's <|eom|> from its <|eot|> (lab finding 2026-09-22).
    int  stop_id;
    // Request opt-in (completions `special_tokens`): a control token that is
    // not a stop renders as its vocabulary spelling to the callback and the
    // logprob tables instead of decoding to nothing. Never under a
    // constraint; the validator's byte stream stays the decoded one.
    bool render_special;
    // Control ids a parse-only tool protocol reads by spelling: decoded to
    // their vocabulary text although control (LFM2's two call markers).
    // Live for one request; engine_request_defaults clears them.
    int  spell_ids[8];
    int  n_spell;
    // A chat turn of a model whose think tags are single CONTROL tokens
    // (Apertus's <|inner_prefix|> and <|inner_suffix|>): those two are decoded
    // to their spelling, so the reasoning split, which reads bytes, sees the
    // turn open and close. Without it the deliberation came back as the
    // answer (R2.15). Live for one request, never in a raw completion, whose
    // text is the decoded one.
    bool spell_think;
    bool oom;              // generation aborted on an allocation failure — the
                           // finish reason is "error", never a silent "stop"
    // The last feed or generation stopped because a forward failed on the
    // device (model_forward_failed): no row came back, and the instance
    // computes no more. Not a full context: every surface says which, as a
    // device failure (finish "device_error", HTTP 500 device_failed). A
    // forward that failed for another reason (model_forward_errored: an
    // allocation, a refusal) sets oom instead. Both are cleared by
    // engine_fault_clear: engine_reset, every feed entry and engine_gen_begin.
    bool fwd_failed;
    // R2.18: a pattern automaton (src/jsre.h) hit a limit mid-generation: the
    // turn ends as a fault this names (which pattern, how many states), never
    // as a document narrower than the pattern allows. Empty when none did.
    char constraint_fault[320];
    bool json_mode;        // constrain output to a single JSON object
    const snode *schema;   // constrain output to a JSON schema (overrides json_mode)
    // Constrained mode hides the thinking prelude from the output callback by
    // default (a raw completion's contract is "constrained payload only").
    // Chat serving sets this so the prelude reaches the callback too, where
    // the server's thinking-tag splitter routes it to the reasoning channel —
    // without it, a thinking model's schema call that exhausts max_tokens
    // mid-think returns empty content AND empty reasoning: undiagnosable.
    bool emit_think_prelude;
    // Native Harmony schemas include their own channel/reasoning prelude;
    // constrain from the first generated byte instead of probing for the
    // model family's ordinary think markers outside the schema.
    bool constraint_includes_prelude;
    sval  sv;
    jsonv jv;
    // The constrained payload exactly as it was fed to sv/jv, so the validator
    // can be re-seated on any PREFIX of it (engine_constraint_truncate). Only
    // the real engine records: the sample-lookahead copies below are shallow,
    // and a copy that appended here would realloc the original's buffer out
    // from under it. Lives for one generation; see cdoc_release.
    char *cdoc; int cdoc_n, cdoc_cap;
    bool  cdoc_rec;
    // True while the generation callback is receiving the engine's synthesized
    // closing tail rather than the model's output. A sink that filters model
    // text — a client `stop` sequence is the one that exists — must pass this
    // through untouched: it is the server completing a truncated document to
    // something legal, and the bytes that do that are exactly the ones an
    // ordinary stop (`}`, `"\n\n"`) matches.
    bool  constraint_closing;
    // Set only on the shallow engine copies constraint_token_ok makes to test
    // a candidate token. It says "this engine is already a throwaway", which
    // lets the constraint layer feed the validators in place instead of
    // through a second copy of its own: a rejected token cannot leave a
    // half-consumed validator behind when the whole engine is discarded a
    // line later. Never true on an engine anyone reads afterwards.
    bool  constraint_scratch;
    // constrained thinking-tag prelude: probe for think_open, sample freely
    // through think_close, then enforce sv/jv and emit only the payload
    uint8_t constraint_phase;
    bool    constraint_tag_possible;
    bool    constraint_payload_dead;   // a probe token matched the tag only
    int     constraint_tag_match, constraint_close_match;
    int     think_start_id;     // control-token reasoning open, e.g. Inkling <|content_thinking|>
    int     think_end_id;       // single control-token reasoning close (<|eom|>, <|end_message|>)
    int     prelude_max, prelude_count;
    // R4.12.16 reasoning budget (budget forcing, s1-style). A distilled
    // student can state its answer in the first sentence of a reasoning turn
    // and then hedge for hundreds of tokens without ever closing it (the lab
    // measured 3.4x the parent's reasoning length on Kvist-14B, 2 turns in 17
    // never closing at all). With think_budget > 0, once a turn's cumulative
    // REASONING tokens reach it the sampler is restricted to the model's
    // reasoning-close token, so the turn closes and the model addresses its
    // next recipient normally. Counted per request across every reasoning
    // turn in it, so a model that closes and immediately re-opens gets no
    // second budget. Never a stop: the answer still runs to max_tokens.
    // Needs a model whose reasoning close is a single token (think_end_id).
    int     think_budget;    // 0 = off
    int     think_tokens;    // reasoning tokens this request
    bool    think_on;        // inside a reasoning turn right now
    bool    think_forcing;   // the forced close is being emitted
    bool    think_forced;    // the budget fired at least once (telemetry)
    int     think_open_match, think_close_match;
    // What the forced close emits, token by token: an optional transition
    // sentence in the model's own voice, then the reasoning-close token.
    // The sentence is not decoration. A bare terminator drops a model mid
    // sentence and measurably costs accuracy on the answer that follows
    // (llama.cpp's own budget PR reports HumanEval 93% uncapped, ~89% capped
    // with a message, 79% capped with a bare end tag on Qwen3.5-9B; s1
    // 2501.19393 and Qwen3's "Considering the limited time..." use the same
    // pattern), so runner defaults to a short neutral one and lets a caller
    //replace it or ask for the bare close with an empty string.
    int32_t think_force[THINK_FORCE_MAX];
    int     think_force_n, think_force_at;
    // the request's transition sentence, tokenized once at request setup
    int32_t think_msg[THINK_FORCE_MAX - 1];
    int     think_msg_n;
    bool    prelude_exhausted;
    bool progress;         // print prompt progress to stderr
    // Where an observer on another thread reads this engine's progress
    // (the server's /health): prompt tokens fed so far and tokens generated,
    // added to as they happen. NULL = nobody is watching. Pointers, not
    // counters here, because an engine is copied by value for constraint
    // trials and an atomic member would be copied with it.
    atomic_int *stat_feed, *stat_gen;
    int32_t *hist;         // tokens whose KV occupies slots [0, pos)
    // What the last engine_rewind / engine_prefix_reuse did with the slot's
    // previous state (a rewind_how value), and the recurrent turn mark's
    // binding: the fold in the model's mark buffers was taken over hist[0,
    // mark_pos), whose FNV-1a hash this is. Belt and braces over the
    // structural rule (the mark is dropped whenever pos moves below it).
    int      rewind_how;
    // R3.60: the first position whose KV row a scoring feed wrote, INT_MAX
    // when none does. A scored prompt (echo, prompt_logprobs) and decide's
    // scored tokens are fed one token at a time on the decode route
    // (engine_feed_solo), whose rows differ in their last bits from the rows
    // a prompt's prefill pass writes. A normal request reuses the slot's rows
    // only below this mark (engine_rewind_prompt), and nothing at or past it
    // is published, pinned or exported. engine_reset clears it, and so does a
    // rewind below it. Generated tokens are decode rows too, and are not
    // marked: a continuation reuses them, as it always has (docs/kernel-routes.md).
    int      scored_from;
    // R3.60: the context the request in progress names (its context_id), or
    // NULL: an imported context is forked only by a request naming it.
    const char *reuse_ctx;
    // R3.60: the route identity of the rows this slot holds (engine_prompt_route
    // when they were written), 0 for none known: rows of another route than
    // the engine's now are reused by no later request
    uint64_t rows_route;
    int      rope_rebuilds;   // R4.40: times a sequence was recomputed at the LongRoPE crossing
    uint64_t mark_hash;
    // R3.62: the preamble snapshot this slot's rows were last loaded from
    // (its name, and the origin object a receipt records), "" when none
    char     snap_name[40];
    char     snap_origin[256];
    bool     mark_anchor;   // the mark was taken at a message boundary
    // optional per-token logprob capture (server "logprobs"): caller points
    // these at buffers sized [lp_cap] / [lp_cap * lp_n] before generating
    float   *lp_chosen;    // chosen-token logprob per emitted token
    int32_t *lp_ids;       // chosen token id per emitted token
    lp_alt  *lp_top;       // top-N alternatives per token
    int      lp_n, lp_cap, lp_count;
    // The STOP position's decision. A stop token is a decision the model
    // made, and on a fidelity comparison it is the interesting one: a
    // quantisation that flips "stop here" against "keep going" is exactly the
    // divergence the comparison exists to catch. It is kept OUT of the arrays
    // above because those align one-to-one with the emitted text, and a stop
    // token decodes to no bytes; a caller zipping tokens with logprobs must
    // not find an extra entry. lp_capture_pre has already written this
    // position's alternatives at slot lp_count, which lp_count never reaches,
    // so stop_lp_at names that slot rather than copying it.
    // Reported beside stop_token/stop_token_id, never inside logprobs.
    // (lab finding 2026-09-25: a position whose greedy pick is a stop came
    // back with no logprobs block at all, so kld-compare-raw counted it as a
    // failed position and a ONE-SIDED stop silently left both the agreement
    // and the KLD statistics, biasing fidelity upward.)
    float    stop_lp;      // logprob of the stop token itself
    int      stop_lp_at;   // slot in lp_top holding its alternatives, -1 if none
    // R4.12.17 reasoning-channel sampling. A reasoning turn and an answer are
    // different jobs: a loop needs randomness to escape (looping is worst
    // under greedy decoding, arXiv 2512.12895) while a tool call's arguments
    // must stay deterministic, and a flat penalty across both garbles the
    // call (R4.12.7). These knobs replace the sampler's own ONLY while the
    // turn is a reasoning turn -- the same think_on the reasoning budget
    // tracks -- and only when the caller asked for them. think_smp off
    // leaves every existing request byte-identical, greedy included.
    bool     think_smp;    // the four knobs below are in force
    float    think_temp, think_top_p, think_min_p;
    int      think_top_k;
    // R4.12.18 loop guard, detect-and-force-close half. A distilled model
    // that starts repeating inside a reasoning turn runs to the token limit
    // and the turn is lost; the lab measured 6 of 9 closed-loop failures that
    // way, and 18 of 19 capped training rollouts carried a repeated span.
    // Detection looks at the GENERATED suffix only, never the prompt: a span
    // of loop_span tokens repeated loop_repeats times back to back inside the
    // last loop_window. On a hit inside a reasoning turn the turn is closed
    // through the same path the budget uses, so the model writes its next
    // header itself; outside one (only reachable with loop_all) the turn
    // stops and the envelope says "loop". Reasoning-only by default because
    // every measured runaway is a reasoning turn and a repeated span in an
    // ANSWER is often a legitimate table or list.
    bool     loop_guard, loop_all;
    int      loop_span, loop_repeats, loop_window;
    // How many times a reasoning turn may be force-closed before the request
    // gives up and ends. A model can re-enter reasoning after each close and
    // loop again: the lab measured one task taking 5 closes and 648 thinking
    // tokens without ever terminating (2026-09-26). Closing a turn forever is
    // not a guard, it is a slower loop, so the cap converts it into an honest
    // stop the caller can see.
    int      loop_max_closes;
    int      loop_hits;    // how many times it fired this request
    bool     loop_stop;    // ended the turn (outside a reasoning turn)
    int      gen_start;    // hist index where this generation began
    // JC-R1 "choice_logprobs": constrained-choice posteriors. When cl_cap>0
    // and a schema/JSON constraint is active, each payload sampling step
    // probes the top cl_probe candidates by raw logit against the validator
    // and records a decision point when >= 2 are legal — the renormalized
    // posterior over the legal set is the calibrated verdict surface the
    // judgment co-processor reads (suite docs/plans/judgment-coprocessor.md).
    cl_rec  *cl_recs;      // caller-owned buffer [cl_cap]
    int      cl_cap, cl_count, cl_probe;
    // a probed row was not finite (R6.68.118): no decision was measurable
    // there, and the turn's confirmation answer is yes whatever else it held
    bool     cl_nonfinite;
    // speculative decoding: a small draft model proposes draft_k tokens per
    // round, the target verifies them in one batched forward
    model_t *dm;           // draft model (NULL = off)
    int      dpos;         // draft KV position (may trail pos)
    int      dsnap;        // a recurrent draft's fold snapshot position, -1 none
                           // (R3.3.8: a rejection restores it, not position 0)
    int      draft_k;      // drafts per round; 0 = the default (engine_draft_k)
    // NextN/MTP head drafts: no draft model; the target's own predictor
    // block proposes draft_k tokens per round (model_mtp_* in model.h).
    // The engine feeds the head every token the target consumes, so the
    // head's KV always covers hist[0..pos).
    bool     mtp_on;
    // Prompt-lookup drafts (--draft-lookup): no weights, no draft forward.
    // Each round the last n context tokens are searched for in the context
    // itself (prompt plus everything generated so far) and the tokens that
    // followed their most recent earlier occurrence are proposed, up to
    // draft_k; no match proposes nothing, so that round costs one search.
    // Exclusive with dm and mtp_on (one draft source per run); grammar
    // fast-forward still preempts it under a constraint, as it does the
    // others. See engine_lookup_draft.
    bool     lookup_on;
    // R3.39.4: the active source above came from the workload default
    // (engine_draft_default), not from a flag; the route line says so
    bool     draft_default;
    // Draft hints (R3.7.4): text the caller expects the model to echo, a
    // file about to be quoted or a tool result, as token runs separated by
    // -1. Searched only when the context lookup proposed nothing, with the
    // same n-gram rule, and verified by the same walk, so a wrong hint costs
    // one verify column and never a token. Borrowed for one request; needs
    // lookup_on. See engine_hint_draft.
    const int32_t *hint;
    int      hint_len;
    // JC-R2 grammar fast-forward: when the active constraint pins a unique
    // byte continuation, its tokenization is drafted for free (no draft
    // forwards) and verified by the target exactly like a draft-model
    // proposal, so output stays sampler-identical to plain decoding.
    // Opt-in via RUNNER_GRAMMAR_FF=1 (see engine_init for the measured
    // reason); needs model_spec_verify_ok, including supported full offload.
    bool     gram_ff;
    struct { int rounds, drafted, accepted,      // all drafts (every source)
                 gr_drafted, gr_accepted,        // grammar-pinned drafts only
                 lk_drafted, lk_accepted,        // prompt-lookup drafts only
                 hint_drafted, hint_accepted,    // of those, from draft hints
                 draft_fed; }                    // tokens the draft's catch-up fed
             spec_st;                            // reset per generation
    // JC-R2 Phase 0 trace (RUNNER_GRAMMAR_TRACE=path): the current grammar
    // round's pinned bytes + drafted ids, stashed at draft time and emitted
    // as one JSONL record when the verify walk resolves the round. Slot-safe
    // (per-engine, not file-static) because --serve runs parallel slots.
    char     gtr_pin[96];  // pinned bytes (GRAM_FF_BYTES)
    int      gtr_plen;
    int32_t  gtr_d[16];    // drafted ids (SPEC_DRAFT_MAX)
    int      gtr_nd;
    // in-flight generation budget, owned by engine_gen_begin/step/end
    int      gen_max, gen_count;
    // KV row engine_gen_step handed out for the caller to forward, -1 when
    // none is outstanding; see engine_gen_end.
    int      pending_pos;
    double   gen_t0;
    // yielded between prefill chunks (see engine_set_prefill_yield)
    void (*prefill_yield)(void *ud);
    void *prefill_ud;
    // request cancellation, sampled only at complete prefill/decode steps
    bool (*stop)(void *ud);
    // R1.8.1: the watermark's per-pick hook (watermark.h, wm_prepare), NULL
    // when off. Called before every pick with the tokens before the one being
    // picked (hist[0..t)) and the generation's first position; it installs
    // or clears the sampler's reweight, so the engine never links it.
    void (*wm_prepare)(void *ud, sampler *s, const int32_t *hist, int start,
                       int t);
    void *wm_ud;
    void *stop_ud;
    // identity of everything that decides what this engine's KV bytes mean:
    // the weights, the geometry, the tokenizer and the cache element type.
    // Computed once by engine_init; see engine_prefix_reuse.
    uint64_t model_key;
    // the key 1.15.0 gave this model (a fold slot for every layer of a
    // hybrid, R3.47; KV rows on a qwen35-family DeltaNet layer, R3.44);
    // model_key for a model without recurrent layers. Only names why a saved
    // state is refused, never admits one.
    uint64_t model_key_prior;
    // R3.72: the forward engine_generate's plain loop takes for each decode
    // step, NULL for model_forward. --verify sets it to replay a tiled turn's
    // recorded microbatch steps (main.c replay_micro_fwd).
    float *(*step_fwd)(void *ud, model_t *m, int32_t tok, int pos);
    void *step_fwd_ud;
} engine;

// Called between prefill chunks so a caller holding the device turn can drop
// it and let someone else in.
//
// Prefill is the longest single thing a slot does, and it used to hold that
// turn for all of it: measured on Qwen2.5-7B, a short request arriving during
// a 2,300-token prefill waited 26.2 s against 0.237 s alone -- 110x, i.e. the
// whole prefill. engine_feed already walks the prompt in n_batch chunks, so
// the fix is to let the caller yield between them; the hold becomes one chunk
// instead of one prompt.
//
// Unset is a no-op: the CLI, and any server without a scheduler running.
void engine_set_prefill_yield(engine *e, void (*yield)(void *ud), void *ud);

// Install a request-scoped cancellation predicate. It is sampled between
// complete prefill chunks and decode steps, never inside a model forward.
// Unset is a no-op.
void engine_set_stop(engine *e, bool (*stop)(void *ud), void *ud);

// True when this request should take the speculative walk (a draft model,
// the MTP head, the prompt lookup, and/or grammar fast-forward under an
// active constraint): shared by engine_generate and the server's scheduler
// dispatch so they cannot drift.
bool engine_wants_spec(const engine *e);

// The draft width a round takes: draft_k when the caller set one, else the
// default for this backend and draft source (R3.3.7; engine.c).
int engine_draft_k(const engine *e);

// True when the target runs on CUDA with every layer on the device: the one
// scope the measured draft rows cover (R3.3.7, R3.39.4).
bool engine_cuda_full(const engine *e);

// Names the run's draft source on the route line (RUNNER_DEBUG_ROUTE), with
// ":default" when the workload default chose it. Call once the source is set.
void engine_note_draft_route(engine *e);

// R3.39.4: which draft source a run takes when the caller named none. The
// lookup and the NextN head are identity class (the verify walk emits plain
// decoding's tokens), so the only question is speed, and the answer is the
// measured rows (docs/compat-reports/r3.3.7-draft-width-defaults-2026-11-03),
// keyed on what the request says before a token is decoded:
// - the server, a request with draft_hints (the caller declared text to be
//   echoed, an edit): the lookup, 2.86x plain on an edit at width 7;
// - the CLI, output constrained to one JSON document (--json, --schema) on
//   the measured row's model (Qwen3.5-4B's NextN head): the head, 1.13x at 2;
// - anything else is plain decoding: the head reads 0.88x on prose, and the
//   lookup has no prose row. Only on CUDA with every layer on the device.
// No per-request head on the server: while on, the head is fed every token,
// prefill included, so a prose request would pay for it and a request that
// turned it on would find no head KV under a reused prefix.
typedef enum { DRAFT_DEFAULT_NONE = 0, DRAFT_DEFAULT_LOOKUP, DRAFT_DEFAULT_MTP } draft_default;
typedef struct {
    bool server;         // the HTTP server, else a one-shot CLI run
    bool chosen;         // the caller named a source, or --draft off
    bool cuda_full;      // engine_cuda_full
    bool json_output;    // the output is constrained to one JSON document
    bool hints;          // the request carries draft_hints
    bool head_measured;  // the file's NextN head is the measured row's model
} draft_workload;
draft_default engine_draft_default(const draft_workload *w);

// RUNNER_TEST_DRAFT_SCOPE=1, for tests only: the default sites treat any
// backend as the measured scope and any single NextN head as the measured
// model, so a CPU host can drive both defaults and verify their records.
// It never changes a token: both sources are identity class.
bool engine_draft_scope_forced(void);

// The prompt-lookup search, the whole of the fourth draft source. `hist` is
// the context so far, hist[len-1] the token whose successors are wanted.
// For n from ENGINE_LOOKUP_N_MAX down to ENGINE_LOOKUP_N_MIN, find the MOST
// RECENT earlier occurrence of the last n tokens (an occurrence may overlap
// the suffix, which is what a run of repeats looks like) and copy the k
// tokens that followed it into `out`: the context after the occurrence,
// then, past the context end, the proposal's own period (a match P tokens
// back means the context has repeated with period P since, and the guess
// is that it keeps doing so). The longest n that matches wins; returns k,
// or 0 when nothing matched. Pure: no allocation, no state, O(len * n)
// integer compares per call. Pinned against hand-computed proposals in
// tests/test_lookup_draft.c.
// N_MIN=3 by measurement (SmolLM2-135M, 2026-09-04): 2-gram matches were
// mostly spurious (an unrelated prompt drafted 24 tokens and had 1 accepted;
// at 3 it drafted 4), and each wrong draft is a wasted verify column, while
// the input-grounded rows kept their drafts (99% and 80% acceptance).
enum { ENGINE_LOOKUP_N_MIN = 3, ENGINE_LOOKUP_N_MAX = 5 };
int engine_lookup_draft(const int32_t *hist, int len, int k, int32_t *out);
// The same search over the caller's hints instead of the context: the last n
// context tokens (n from N_MAX down to N_MIN) are looked for in `hint`, a
// sequence of token runs separated by -1, and the tokens that follow the
// FIRST occurrence in the first run that has one are proposed, up to k and
// never across a separator. Returns the count, 0 on no match. Pure.
int engine_hint_draft(const int32_t *hist, int len, const int32_t *hint,
                      int hint_len, int k, int32_t *out);

// Frees what the engine allocated for itself (history, constraint document
// buffer). Every teardown calls it; safe on a zeroed engine and twice.
void engine_release(engine *e);

// Returns false if the per-context history buffer could not be allocated;
// the caller must not use the engine in that case.
bool   engine_init(engine *e, model_t *m, tokenizer *tok, sampler *smp);
// Rebind control-token reasoning markers after template_bind_think_tags.
void   engine_bind_think_tokens(engine *e);
void   engine_reset(engine *e); // clear KV position + sampler + json state
// Every option one REQUEST sets on the engine, back to its default: the
// stops, the schema and JSON mode, ignore_eos, the reasoning budget and its
// sampler, the loop guard, rendered specials and the scripted reply.
// engine_reset clears a SEQUENCE (positions, caches); this clears the request
// that shaped it. A chat request sets what it needs at its start, so what it
// left behind reached the next request on the slot that did not set the same
// field: a session on a slot that had just served a json_object turn
// generated under JSON mode (found 2026-10-05).
void   engine_request_defaults(engine *e);
void   engine_think_started(engine *e); // prompt already contains think_open
// Read the prompt's reasoning state (the last think_open/think_close wins)
// so a raw completion that resumes an open reasoning turn is treated as one
// from its first generated token. Needed by the budget, the reasoning
// sampler and the loop guard alike.
void   engine_think_prime(engine *e, const char *prompt);
// keep the KV for the longest common prefix of hist and toks, reset the rest
// of the engine state; returns how many prompt tokens can be skipped
int    engine_rewind(engine *e, const int32_t *toks, int n);
// engine_rewind for the start of a normal request: it keeps no row at or past
// e->scored_from, so a prompt never reuses the decode route's rows of an
// earlier scoring request (R3.60). decide's own rewinds between its options
// keep engine_rewind, which reuses the solo rows of its own path.
int    engine_rewind_prompt(engine *e, const int32_t *toks, int n);
// a scoring feed is about to write the solo row of position pos (decide)
void   engine_mark_scored(engine *e, int pos);
// R3.60: whether a prompt here is a prefill pass (engine_feed's route choice),
// and the route identity of the rows this engine writes now: the model's route
// record, the switches set and the prompt pass. Every store key, snapshot name,
// session image and slot stamp carries the identity.
bool     engine_prompt_prefill(const engine *e);
uint64_t engine_prompt_route(const engine *e);
// What engine_rewind (or the prefix fork after it) did with the slot's
// previous state; engine_rewind_how_name spells it for the request telemetry
// (runner_telemetry.timing.cache) and the start line, so a client that sees
// "0 cached" on a prompt it just sent can read WHY instead of guessing.
enum rewind_how {
    REWIND_NONE = 0,   // cache off or a fresh slot: nothing to keep
    REWIND_EXTENDED,   // the prompt extends the slot's history verbatim
    REWIND_KV,         // attention rows [0, keep) kept, the tail re-fed
    REWIND_SNAPSHOT,   // recurrent fold restored from the exact snapshot at keep
    REWIND_MARK,       // recurrent fold resumed at the turn mark, tail re-fed
    REWIND_ANCHOR,     // the same, the mark taken at the last message boundary
    REWIND_RECURRENT,  // recurrent fold not restorable at keep: recomputed from 0
    REWIND_RING,       // KV ring: any rewind recomputes from 0
    REWIND_MISMATCH,   // the prompt differs from history at its first token
    REWIND_ROPE,       // LongRoPE: the prompt's length takes the other factor set
    REWIND_FORK,       // forked from the shared prefix cache (engine_prefix_reuse)
    REWIND_PREAMBLE,   // the slot's rows were loaded from a preamble snapshot (R3.62)
    REWIND_SCORED,     // rows from a scoring feed's decode route: kept only below them (R3.60)
};
const char *engine_rewind_how_name(int how);
// Recurrent turn mark (model_recurrent_mark): checkpoint the fold at the
// slot's current position, the prompt boundary of the request being served,
// so the NEXT request on this slot can resume there. An agent client's next
// prompt replays this one, the reply re-rendered by the template, then a new
// turn: the kept run ends where the re-rendering first differs, past the
// prompt but short of e->pos, where no exact snapshot exists, and before
// the mark a recurrent slot re-folded the whole prompt on every turn.
// engine_rewind resumes from the mark whenever the kept run reaches it.
// false = not a recurrent model (nothing to mark) or the mark failed.
bool   engine_mark_turn(engine *e);
// The same mark, taken where the request's generation prompt begins (R10.27).
// The generation prompt is the part of a chat prompt the next request need
// not replay: Qwen3.5's opens a think block its history renders without, so
// a mark inside it was a token or two past where the next prompt parted and
// the fold reset on every turn. The engine only remembers that the mark is
// such an anchor, for the telemetry's word (REWIND_ANCHOR).
bool   engine_mark_anchor(engine *e);
// A recurrent model's prompt prefill, for a completion and a pinned context alike (R4.48.22.2): toks [keep, n) fed
// as [keep, mark_at), the mark, [mark_at, n - 1), then the last token alone, mark_at the anchor when it lies in
// [keep, n - 1) and n - 1 otherwise (anchor < 0: none). n >= 2, 0 <= keep < n. The last token's logits, or NULL.
float *engine_feed_prompt(engine *e, const int32_t *toks, int keep, int n, int anchor);
// The request's own stop ids (engine.req_stop_ids): up to 8, replaced whole;
// n = 0 clears them.
void   engine_set_request_stops(engine *e, const int *ids, int n);
// Recompute the engine's model identity (the prefix-cache key) after the
// model's adapter changed (R8.6); cheap enough to do per adapter switch.
void   engine_refresh_identity(engine *e);
// feed tokens (batched); returns last-token logits, or NULL on overflow/stop,
// or on a failed forward (e->fwd_failed then; the prompt's later chunks are
// not fed).
// The prompt's prefill pass: on a CPU-only run its bits do not depend on the
// batch size (from 2 up) or the chunking (R3.60), and they are not the decode
// step's. At -b 1 the prompt is read on the decode route, one token a forward.
float *engine_feed(engine *e, const int32_t *toks, int n);
// Clear the last operation's fault (fwd_failed, oom): a caller about to start
// a new one reads only its own (engine_reset and the feeds call it).
void   engine_fault_clear(engine *e);
// feed ONE token through the decode step's route, the solo forward the
// sampler sees and `--score` uses: for a caller whose numbers must be those
// (echo / prompt_logprobs, the decision scorer). Same returns as engine_feed.
float *engine_feed_solo(engine *e, int32_t tok);

// The log-softmax normalizer of one logits row: float max, a double sum of
// expf(l - max), float result. EVERY logprob the runner reports divides by
// this one function -- decode-time logprobs, choice_logprobs, prompt scoring
// and `--score` -- because under -ffast-math the compiler may order the double
// sum differently in each place it is inlined, and two copies of the same loop
// then disagree in the last bit (measured: echo against --score, 2026-09-30).
float  engine_logsumexp(const float *logits, int n);

// Teacher-forced scoring of a prompt (R4.8, echo / prompt_logprobs). The KV
// is reset and toks fed ONE TOKEN AT A TIME from position 0 -- the solo
// forward `--score` uses and the sampler sees at decode, not the batched
// prefill, whose rows are not bit-identical to it -- and position i (1..n-1)
// records log P(toks[i] | toks[..i]) with the sampler's log-softmax
// arithmetic, the token's 1-based rank (1 + the count of strictly larger
// logits) and, when top_n > 0, the top_n alternatives best first. Entry 0 is
// unused: nothing precedes the first token. Returns the logits after the
// last token, ready for generation, or NULL on context overflow, a stop
// request or an allocation failure (ps is then empty).
typedef struct {
    int      n, top_n;   // n = the prompt's token count
    float   *lp;         // [n]
    int32_t *rank;       // [n]
    lp_alt  *top;        // [n * top_n], NULL when top_n == 0
} prompt_scores;
float *engine_score_prompt(engine *e, const int32_t *toks, int n, int top_n,
                           prompt_scores *ps);
void   prompt_scores_free(prompt_scores *ps);
// sample until stop/limit, streaming decoded bytes to cb; returns token count
int    engine_generate(engine *e, float *logits, int max_new,
                       gen_cb cb, void *ud, double *gen_time);

// The same generation, one step at a time, for a caller that owns the forward.
//
// Continuous batching needs the forward hoisted out of the loop: one thread
// must issue every model_batch_decode, while the sampler, schema validator,
// stop check, logprob capture and streaming callback stay per-sequence and run
// wherever the caller likes. Splitting engine_generate at that seam — rather
// than writing a second batched generation loop — is what keeps a batched
// request's output identical to a solo one by construction.
//
//   engine_gen_begin(e, max_new);
//   while (engine_gen_step(e, logits, cb, ud, &tok, &pos) == ENGINE_STEP_MORE)
//       logits = <forward tok at pos, batched or not>;
//   n = engine_gen_end(e, cb, ud, &secs);
//
// A caller that abandons the loop early (deadline, cancellation) must still
// call engine_gen_end: that is where a truncated constrained document is
// closed to something valid, and where the KV row of the forward that never
// happened is given back. engine_gen_step counts *next_pos as occupied the
// moment it hands it over — everything downstream reads e->pos as "rows
// [0, pos) hold KV computed from hist[0, pos)" — so a step whose forward is
// abandoned must not leave that row claimed, or the next request's
// engine_rewind keeps a row nobody ever wrote.
enum { ENGINE_STEP_DONE = 0, ENGINE_STEP_MORE = 1 };
// Discard the last `n` bytes of the constrained document, as if the model had
// never generated them, and returns how many were actually discarded.
//
// A sink that does not deliver everything the engine handed it — a client
// `stop` sequence drops the matched bytes and whatever was held behind them —
// leaves the validator AHEAD of the document the client received, and the
// closing tail engine_gen_end synthesizes then continues a state nobody has.
// Reporting the shortfall here re-seats the validator on exactly the delivered
// prefix, so the closer completes the client's copy instead of the engine's.
//
// The truncation point is a byte offset, not a token or a node boundary: it may
// land mid-token, inside a string, or between an object's members. All three
// are ordinary validator states, because the payload is replayed from its start
// and the validator is a byte machine — there is no un-feed, and none is needed.
//
// Call it before engine_gen_end (or before engine_generate returns, i.e. from
// the generation callback itself); afterwards the document is gone.
int    engine_constraint_truncate(engine *e, int n);
// Has the constrained payload (JSON mode or a schema) been completed by the
// model? False with no constraint. A turn whose reasoning prelude hit its
// cap and whose payload then finished is a finished turn, not a truncated
// one.
bool   engine_constraint_complete(const engine *e);

void   engine_gen_begin(engine *e, int max_new);

// ---- session images (R1.3) ----------------------------------------------
// The live sequence as bytes and back: the KV rows of [0, pos) per layer and
// the recurrent fold at pos, in the prefix cache's entry layout
// (prefix_cache_entry_bytes(m, pos) bytes). Load installs n rows and
// hist[0..n) on a reset engine, leaving it at pos n. Both refuse a ring or
// tied-V cache (no contiguous rows).
size_t engine_state_bytes(const engine *e);
bool   engine_state_save(const engine *e, uint8_t *dst);
bool   engine_state_load(engine *e, const int32_t *hist, int n, const uint8_t *src);
// R4.48.57: the sentence --resume prints when a model's image cannot be resumed, and --session-out, --suspend-after
// and the server's sessions print when they refuse to write one (model_state_resumable)
#define ENGINE_STATE_UNRESUMABLE "this model's KV layout (a tied-V cache, or a ring with a gap below its span) cannot be resumed"
// Resume a suspended generation: with the state of n_prompt + n_generated
// tokens loaded, begin a generation of max_new tokens exactly as
// engine_gen_begin would have at the prompt's end, then replay the
// n_generated tokens through the bookkeeping a step runs after its pick
// (penalty window, constraint validator, reasoning and loop trackers,
// counts) without sampling or forwarding. The next engine_gen_step then
// continues as if the generation had never stopped; the caller restores
// the sampler's rng and supplies the next-token logits.
void   engine_gen_resume(engine *e, int max_new, int n_prompt, int n_generated);
int    engine_gen_step(engine *e, const float *logits, gen_cb cb, void *ud,
                       int32_t *next_tok, int *next_pos);
int    engine_gen_end(engine *e, gen_cb cb, void *ud, double *gen_time);
// load a draft model for speculative decoding (shared by CLI and server);
// see engine.c for the gates. NULL = speculation could not be enabled.
model_t *spec_draft_load(const char *path, const model_t *target,
                         const model_params *mp);
double now_s(void);

//
// engine_rewind reuses the KV a slot happens to still hold from its own last
// request. This is the same idea made durable and shareable: a completed
// prefix is snapshotted out of a slot's KV cache into host memory, and any
// slot serving a compatible model can fork it back in. Agent traffic is what
// pays for it — every request in a session repeats the same system prompt,
// tool list and schema verbatim, and that block is usually most of the prompt.
//
// Two calls, in the order a request meets them:
//
//   prefix_reuse r = engine_prefix_reuse(e, toks, n);   // before prefill
//   logits = engine_feed(e, toks + r.keep, n - r.keep);
//   engine_prefix_publish(e, toks, n, r.keep, prefill_seconds); // after
//
// There is deliberately no "look up" / "install" pair: installing a prefix
// that does not match the prompt is the one failure mode that produces a
// plausible wrong answer instead of an error, so the decision and the install
// are one operation that never sees a token vector it did not itself compare.
typedef struct {
    int    keep;     // prompt tokens whose KV is in place; feed from here
    int    forked;   // of those, tokens installed from a shared snapshot
    double saved_s;  // prefill seconds those forked tokens would have cost,
                     // priced at this process's measured seconds-per-token
} prefix_reuse;
prefix_reuse engine_prefix_reuse(engine *e, const int32_t *toks, int n);
// Offer the KV now occupying [0, n) for future forks. fed is how many of those
// tokens this request actually prefilled and prefill_s how long that took;
// together they price future hits. Cheap and safe to call unconditionally.
void engine_prefix_publish(engine *e, const int32_t *toks, int n,
                           int fed, double prefill_s);

typedef struct {
    uint64_t hits, misses, stores, evictions;
    uint64_t tokens_reused;
    double   saved_prefill_s;   // cumulative, same pricing as prefix_reuse
    double   cost_per_token_s;  // measured prefill cost behind that figure
    size_t   bytes, budget;
    int      entries;
    double   ttl;
} prefix_cache_stats;

// budget 0 disables the shared cache (each slot's own rewind is unaffected);
// ttl_s is how long an unused snapshot survives.
void   prefix_cache_configure(size_t budget_bytes, double ttl_s);
void   prefix_cache_stats_get(prefix_cache_stats *out);
void   prefix_cache_clear(void);
// host bytes one n-token snapshot of this model would occupy
size_t prefix_cache_entry_bytes(const model_t *m, int n);
// R4.26.13: the default budget for a model whose full-context entry costs
// `entry_bytes`: room for one such entry under the half-budget rule (twice
// it), never below PFX_BUDGET_FLOOR and never above an eighth of `ram_bytes`
// (0: no cap known, the floor alone).
#define PFX_BUDGET_FLOOR ((size_t)512 * 1024 * 1024)
size_t prefix_cache_budget_for(size_t entry_bytes, uint64_t ram_bytes);
// With RUNNER_PREFIX_CACHE_MB unset, raise the budget to
// prefix_cache_budget_for(this model's n_ctx entry, plat_ram_bytes()) and
// say so on stderr; a set RUNNER_PREFIX_CACHE_MB is used as given. Called
// once per model a server loads (its slots, a registry swap); it only
// raises, so a swap to a smaller model keeps the larger budget's ceiling.
void   prefix_cache_fit_model(const model_t *m);

// ---- named contexts (R10.4) ---------------------------------------------
//
// The prefix cache serves repeated prefixes blindly: a snapshot survives
// only while traffic keeps it warm, and nothing says which prefix a caller
// meant. A NAMED context is a snapshot a client asked for: the prompt it
// names is prefilled once, pinned (no TTL, never evicted by traffic, still
// counted in the cache budget) and forked by any request whose tokens start
// with it. A request that names a context its prompt does not start with is
// told so rather than silently served cold.
#define PFX_CTX_NAME_MAX 64
enum {
    PFX_CTX_UNKNOWN     = -1,   // no context of that name for this model
    PFX_CTX_MISMATCH    = -2,   // it exists but the tokens do not extend it
    PFX_CTX_NOSPACE     = -3,   // the budget cannot hold it beside other pins
    PFX_CTX_UNSUPPORTED = -4,   // ring or tied-V KV: no contiguous snapshot
    PFX_CTX_BADNAME     = -5,   // 1..64 of [A-Za-z0-9._:-]
    PFX_CTX_CORRUPT     = -6,   // a snapshot file that is not one whole entry
    PFX_CTX_IO          = -7,   // the snapshot file could not be written
    PFX_CTX_PRIOR       = -8,   // saved under the pre-R3.44 qwen35 KV layout
};
bool prefix_context_name_ok(const char *name);
// Pin the KV the slot holds for toks[0, n) (e->pos must be n, e->hist toks)
// under `name`, replacing a context of that name. Returns n or a PFX_CTX_*.
int  prefix_context_pin(engine *e, const char *name, const int32_t *toks, int n);
// Does context `name` (for e's model) strictly prefix toks[0, n)? Returns its
// token count, or PFX_CTX_UNKNOWN / PFX_CTX_MISMATCH (*at = the first token
// that differs) / PFX_CTX_BADNAME.
int  prefix_context_check(const engine *e, const char *name,
                          const int32_t *toks, int n, int *at);
bool prefix_context_release(const char *name);
typedef struct {
    char     name[PFX_CTX_NAME_MAX + 1];
    int      tokens;
    size_t   bytes;
    uint64_t hits;
    double   age_s;
    uint64_t model_key;
} prefix_context_info;
// Captures all named contexts under one lock. Returns the count, or
// PFX_CTX_NOSPACE on allocation failure. Caller frees *out; it is NULL for
// an empty list or failure. Later cache mutations cannot change the snapshot.
int  prefix_context_list(prefix_context_info **out);

// ---- snapshot persistence (runner.prefix.v1) --------------------------
//
// A warm prefix cache is worth minutes of prefill and it dies with the
// process. These write it to a file and read it back, so a restarted server
// answers the first agent request at fork speed instead of prefill speed.
//
// The trust question is the whole design. A snapshot is raw KV bytes: loading
// one that does not belong to this model does not error, it produces a
// confident wrong answer, which is the single failure mode this cache's
// lookup path was built to avoid. So the file carries the engine's
// `model_key` -- which already binds the weights, the geometry, the tokenizer,
// the context length and the KV element type -- and every entry whose key does
// not match the live engine is refused, not adapted. The file is also checked
// for a magic, a version, a length-consistent body and a payload digest before
// any of it is believed; a truncated or edited file loads nothing.
//
// It is opt-in and explicit. There is no default path and no automatic
// discovery: a cache directory that another user can write is a way to hand
// this process someone else's KV, and the way not to have that problem is not
// to go looking for files nobody asked for.
//
// Returns the number of entries written / loaded, or -1 on an I/O or format
// error (with a reason on stderr). Loading is additive and skips anything that
// does not fit the live budget.
int prefix_cache_save(const char *path);
int prefix_cache_load(const char *path, const engine *e);

// R1.12: one named context as a runner.prefix.v1 file of exactly one entry
// (prefix_cache_save's format), and back. Export returns the token count or
// PFX_CTX_UNKNOWN / PFX_CTX_BADNAME / PFX_CTX_IO on an I/O error. Import makes the
// same checks a cache load makes -- magic, one whole entry, the body digest,
// this engine's model_key and the entry size its KV type implies -- and
// pins the entry under `name`, remembering `origin` (a JSON object naming the
// snapshot, <= 255 bytes) for the receipts of requests built on it. Returns
// the token count, PFX_CTX_UNKNOWN (unreadable), PFX_CTX_CORRUPT,
// PFX_CTX_MISMATCH (another model, context or KV type), PFX_CTX_PRIOR (this
// model under the KV layout before R3.44), PFX_CTX_NOSPACE or PFX_CTX_BADNAME.
int  prefix_context_export(const char *name, const char *path);
int  prefix_context_stage(const char *name, const char *path,
                          char *tmp_out, size_t tmp_cap);
// The same file, written straight from the slot: rows [0, n) of what e holds
// (e->pos at least n), on a model without recurrent layers, a ring or tied-V
// (PFX_CTX_UNSUPPORTED otherwise). It takes nothing from the prefix cache's
// budget: the copy lives for the length of the write (R3.62).
int  prefix_slot_export(const engine *e, int n, const char *path);
int  prefix_slot_stage(const engine *e, int n, const char *path,
                       char *tmp_out, size_t tmp_cap);
// And back: the entry's rows become the slot's own (e->pos its token count,
// e->hist its tokens), held to this engine like any import. Nothing is added
// to the prefix cache. Returns the token count or a PFX_CTX_*.
int  prefix_slot_import(engine *e, const char *path);
int  prefix_context_import(const engine *e, const char *name, const char *path,
                           const char *origin);
// The origin a pinned context was imported with; false when it was built by
// prefill (or is not pinned).
bool prefix_context_origin(const char *name, char *out, size_t cap);

#endif // RUNNER_ENGINE_H
