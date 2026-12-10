// Continuous batching: the scheduler that decides which sequences decode
// together. See sched.c for why there is one decode thread rather than one
// per slot.
//
// The interface is deliberately six functions wide. SCH -- the batch, the
// per-sequence states, the device turn, the worker scratch -- is private to
// sched.c and nothing outside it names any of that.
#ifndef RUNNER_SCHEDULER_H
#define RUNNER_SCHEDULER_H

#include "server_int.h"

// Is the multi-slot decode scheduler running? A single-slot or swap server
// never starts it. Note: sched_on() can be true even when the model's GPU
// microbatch declined (requests then decode sequentially via the fallback);
// ask sched_batch_engaged() to know whether real multi-sequence microbatching
// is active.
bool sched_on(void);
bool sched_batch_engaged(void);
// Human-readable reason why microbatching is off ("" when engaged).
const char *sched_batch_decline_reason(void);
// Cumulative microbatch steps that actually ran batched (width >= 2), the
// sequences evaluated inside them, and solo fallback steps (declined model,
// runtime fallback, speculative walk, or width == 1), monotonic for the life
// of the process. Zero on a server that never started the scheduler.
void sched_batch_totals(unsigned long long *steps, unsigned long long *seqs,
                        unsigned long long *solo_fallbacks);
// Start / tear down the decode thread. sched_start allocates every buffer the
// worker will need, so the worker itself can never fail (RNR-005).
bool sched_start(void);
void sched_shutdown(void);
// Prefill and decode must interleave rather than overlap -- a microbatch
// captures a CUDA graph, and any other launch in the context breaks capture.
// A slot takes the device turn around its own prefill with these.
void sched_prefill_begin(void);
void sched_prefill_end(void);
// The turn given up and asked for again, so whoever waited goes first: what
// keeps a hold to one chunk of work. It has the signature an engine yields a
// prefill with (engine_set_prefill_yield); `ud` is not read.
void sched_prefill_yield(void *ud);
// engine_generate's contract, served out of shared microbatches. The per-token
// work is the engine's own, so a request's tokens do not depend on how busy
// the server was; all this changes is where the forward happens.
int  sched_generate(slot_t *s, float *logits, int max_new,
                    gen_cb cb, void *ud, double *gen_time, double deadline);
// Will sched_generate run this request's callback with the device turn held?
// The speculative walk does: it stays solo, under one turn. Its callback must
// not block on a client then (stream_out in http.h).
bool sched_generate_holds_turn(const slot_t *s);

#endif // RUNNER_SCHEDULER_H
