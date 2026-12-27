// Fixed worker pool: run one index range function over N items.
#ifndef RUNNER_TPOOL_H
#define RUNNER_TPOOL_H


typedef void (*tp_fn)(void *ctx, int i0, int i1); // process items [i0, i1)
typedef struct tpool tpool;
#include <stddef.h>
// A pool may own one equal, disjoint scratch span per participant. Attach
// before publishing the pool or dispatching any jobs; release is called
// exactly once by the last holder, after every worker has joined.
void tpool_set_scratch(tpool *tp, void *memory, size_t stride, void (*release)(void *));
void *tpool_worker_scratch(size_t bytes); // only inside the current callback
size_t tpool_scratch_bytes(const tpool *tp);
tpool *tpool_create(int n_threads);
void   tpool_run(tpool *tp, tp_fn fn, void *ctx, int n_items);
void   tpool_destroy(tpool *tp);
// A pool shared by several model instances (the server's slots): each holder
// retains it once and destroys it once; the last destroy frees the threads.
// tpool_run serializes runs, so holders may call it from their own threads
// and their forwards interleave one matvec at a time.
void   tpool_retain(tpool *tp);
// The size of the one pool every server slot shares: the server's thread
// count, at least `floor` (a model's CPU-forced fallback count), and one CPU
// short of the affinity mask when more than one slot shares it (the slots'
// own threads and the HTTP thread need a CPU; 16 pool threads on 16 cores
// halved a lone request, 15 did not, 2026-10-08). The one place the policy
// lives; server.c calls it and tests/test_thread_default.c pins it.
int    tpool_shared_threads(int n_threads, int parallel, int cpus, int floor);
int    tpool_size(const tpool *tp);  // workers incl. the calling thread

#include <stdbool.h>
#include <stdint.h>
// Active-forward spin scope: workers spin up to RUNNER_TPOOL_SPIN relax
// iterations only while at least one holder is inside [begin, end), parking
// immediately on condvars outside forward passes so post-forward CPU burn is 0.
void     tpool_forward_begin(tpool *tp);
void     tpool_forward_end(tpool *tp);
uint64_t tpool_park_count(const tpool *tp);
uint64_t tpool_spin_wake_count(const tpool *tp);

// RUNNER_CPU_PROF=1: a per-step breakdown of CPU decode, printed at exit
// (quants.c). The forward brackets each one-token step; a caller tags the
// runs it is about to issue and names its serial regions.
bool   tprof_enabled(void);
double tprof_now(void);
void   tprof_step_begin(void);
void   tprof_step_end(void);
void   tprof_set_tag(uint64_t tag);
void   tprof_region(const char *name, double s);

#endif // RUNNER_TPOOL_H
