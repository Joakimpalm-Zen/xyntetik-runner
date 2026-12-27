// DFlash2 parallel block-diffusion speculative drafting on Metal.
#ifndef RUNNER_DFLASH_H
#define RUNNER_DFLASH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "model.h"

typedef struct dflash_rt dflash_rt;

#ifdef RUNNER_GPU_METAL
bool       dflash_is_checkpoint_path(const char *path);
dflash_rt *dflash_load(const char *path, model_t *target, const model_params *mp);
void       dflash_model_free(model_t *m);
int        dflash_default_k(const dflash_rt *df);
int        dflash_max_k(const dflash_rt *df);
bool       gpu_ink2_mpp_available(void);
unsigned long gpu_ink2_mpp_moe_dispatches(void);
void       dflash_rewind(dflash_rt *df, int target_pos);
void       dflash_reset(dflash_rt *df);
void       dflash_get_bounds(const dflash_rt *df, int *kv_pos, int *ring_lo,
                             int *feat_lo, int *feat_hi);
int        dflash_propose(dflash_rt *df, model_t *target, int32_t cur_tok, int cur_pos,
                          int k_cap, int lim, const int *stop_ids, int n_stop,
                          const int *req_stop_ids, int n_req_stop, bool ignore_eos,
                          int32_t *out_drafts);
#else
static inline bool dflash_is_checkpoint_path(const char *path) { (void)path; return false; }
static inline dflash_rt *dflash_load(const char *path, model_t *target, const model_params *mp) {
    (void)path; (void)target; (void)mp;
    return NULL;
}
static inline void dflash_model_free(model_t *m) { (void)m; }
static inline int  dflash_default_k(const dflash_rt *df) { (void)df; return 4; }
static inline int  dflash_max_k(const dflash_rt *df) { (void)df; return 15; }
static inline bool gpu_ink2_mpp_available(void) { return false; }
static inline unsigned long gpu_ink2_mpp_moe_dispatches(void) { return 0; }
static inline void dflash_rewind(dflash_rt *df, int target_pos) { (void)df; (void)target_pos; }
static inline void dflash_reset(dflash_rt *df) { (void)df; }
static inline void dflash_get_bounds(const dflash_rt *df, int *kv_pos, int *ring_lo,
                                     int *feat_lo, int *feat_hi) {
    (void)df;
    if (kv_pos) *kv_pos = 0;
    if (ring_lo) *ring_lo = 0;
    if (feat_lo) *feat_lo = 0;
    if (feat_hi) *feat_hi = 0;
}
static inline int  dflash_propose(dflash_rt *df, model_t *target, int32_t cur_tok, int cur_pos,
                                  int k_cap, int lim, const int *stop_ids, int n_stop,
                                  const int *req_stop_ids, int n_req_stop, bool ignore_eos,
                                  int32_t *out_drafts) {
    (void)df; (void)target; (void)cur_tok; (void)cur_pos; (void)k_cap; (void)lim;
    (void)stop_ids; (void)n_stop; (void)req_stop_ids; (void)n_req_stop;
    (void)ignore_eos; (void)out_drafts;
    return 0;
}
#endif

#endif // RUNNER_DFLASH_H
