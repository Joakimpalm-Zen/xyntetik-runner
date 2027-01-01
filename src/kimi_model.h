// moonshotai/Kimi-K3.1-Pro ("kimi") 3-tier inference + DSpark speculative
// drafting + CPU LoRA training engine and model_t seam:
// - Block Attention Residuals (AttnRes, block_size = 12)
// - Kimi Delta Attention (KDA, 96 heads x 128 dim, lower_bound = -5.0,
//   3-slot + compact 8-row input-replay speculative verify rollback)
// - Gated DeepSeek Sparse Attention (DSA, Absorbed NoPE MLA + FP32 LayerNorm
//   top-2048 indexer + g_proj sigmoid output gate)
// - SiTU(4.0, 25.0) gated activation
// - Stable LatentMoE (FreeToken q* dual-bus DDR5 CPU SIMD + PCIe Gen 5 x8 GPU,
//   dynamic DDR5 LRU expert cache, 4 KB-aligned O_DIRECT io_uring NVMe streamer,
//   CED-MoE unnormalized prefix-mass cold-tail deferral)
// - Embedded Inferact/Kimi-K3.1-Pro-DSpark 7-token parallel drafter + MarkovHead
#ifndef RUNNER_KIMI_MODEL_H
#define RUNNER_KIMI_MODEL_H

#include "kimi.h"
#include "model.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t hot_vram_hits;
    uint64_t ddr5_lru_hits;
    uint64_t ddr5_gpu_split;
    uint64_t ddr5_cpu_split;
    uint64_t nvme_cold_reads;
    uint64_t nvme_cold_bytes;
    uint64_t ced_deferred_slots;
    uint64_t dspark_rounds;
    uint64_t dspark_drafted;
    uint64_t dspark_cache_steered;
    uint64_t uring_coalesced_reads;
} kimi_runtime_stats;

bool        model_kimi_bind(model_t *m, const model_params *p);
bool        model_kimi_runtime(model_t *m, const model_params *p);
float      *model_kimi_forward(model_t *m, const int32_t *tokens, int n,
                               int pos, bool want_logits, bool keep_all);
float      *model_kimi_row(model_t *m, int b);
void        model_kimi_free(model_t *m);

bool        model_kimi_cuda(const model_t *m);
int         model_kimi_n_block(const model_t *m);
int         model_kimi_moe_layers(const model_t *m);
int         model_kimi_moe_host_layers(const model_t *m);
int         model_kimi_moe_hot_total(const model_t *m);
bool        model_kimi_last_ok(const model_t *m);
bool        model_kimi_device_failed(const model_t *m);
const char *model_kimi_route_detail(const model_t *m);
bool        model_kimi_async_unverifiable(const model_t *m);
void        model_kimi_each_host_range(const model_t *m,
                                       void (*fn)(const void *addr, size_t len, void *ctx),
                                       void *ctx);
void        model_kimi_get_stats(const model_t *m, kimi_runtime_stats *st);
bool        model_kimi_seqmoe_active(const model_t *m);
int         model_kimi_lru_total_slots(const model_t *m);
void        model_kimi_set_avail_ram_for_test(uint64_t bytes);

// Speculative verify + 3-slot + compact 8-row input-replay KDA rollback (W <= 8: 1 + 7 DSpark drafts)
bool        model_kimi_verify(model_t *m, const int32_t *tokens, int n, int pos);
int         model_kimi_rollback_max_rows(const model_t *m);
void        model_kimi_recurrent_reset(model_t *m);
bool        model_kimi_recurrent_snapshot(model_t *m, int pos);
bool        model_kimi_recurrent_restore(model_t *m, int pos);
bool        model_kimi_recurrent_restore_row(model_t *m, int r);
bool        model_kimi_recurrent_mark(model_t *m, int pos, bool restore);

// Embedded Kimi-K3.1-Pro-DSpark speculative drafter (wired through model_mtp_* in model.c)
bool        model_kimi_mtp_ready(const model_t *m);
int         model_kimi_mtp_default_k(const model_t *m);
void        model_kimi_mtp_reset(model_t *m, int pos);
void        model_kimi_mtp_note_row(model_t *m, int b);
void        model_kimi_mtp_note_hidden(model_t *m, const float *h);
bool        model_kimi_mtp_feed(model_t *m, int32_t tok);
float      *model_kimi_mtp_draft_logits(model_t *m);
float      *model_kimi_mtp_step(model_t *m, const float *h, int32_t tok, int pos);
int         model_kimi_mtp_draft_token(model_t *m);
int         model_kimi_mtp_step_token(model_t *m, const float *h, int32_t tok, int pos);
const float *model_kimi_mtp_hidden(const model_t *m);
int         model_kimi_mtp_position(const model_t *m);

// CPU LoRA adapter & training hooks (`runner train` / `--lora`)
gguf_tensor *model_kimi_slot_base(const model_t *m, int l, int s);
bool         model_kimi_block_moe(const model_t *m, int l);
bool         model_kimi_lora_backward(model_t *m, const int32_t *toks, int T,
                                      const float *pos_w, double *loss_out);
bool         model_kimi_train_logits(model_t *m, const int32_t *toks, int T, float *logits);

// Test-only CUDA expert fault-injection seam (<0 = disabled, 0 = fail z_lat HtoD,
// N > 0 = fail on N-th GPU expert dispatch across the forward call).
void         model_kimi_test_set_gpu_exp_fail(int fail_at);
uint64_t     kimi_adjust_avail_ram_post_upload(uint64_t avail_start, uint64_t avail_pre_up,
                                               uint64_t avail_post_up, uint64_t host_alloc_so_far,
                                               uint64_t released_host_bytes);
void         model_kimi_set_avail_ram_samples_for_test(bool active, uint64_t avail_start,
                                                       uint64_t avail_pre_up, uint64_t avail_post_up);

// Calibration & Pareto probe hooks (no-op unless explicitly registered by offline tools)
void         model_kimi_set_routing_knobs(model_t *m, float psr_tau, float ced_theta,
                                          bool reset_lru_and_stats);

typedef struct {
    int             phase;           // 0 = post-mixer, 1 = post-FFN / post-LatentMoE
    int             N;
    int             D;
    char            mixer;           // 'K' or 'D'
    char            ffn;             // 'D' or 'M'
    const float    *x_norm;          // [N, D] pre-mixer norm (phase 0) or pre-FFN norm (phase 1)
    const float    *proj_out_in;     // [N, proj_out_in_dim] input to kda_o/attn_output (phase 0) or ffn_down/shexp_down (phase 1)
    int             proj_out_in_dim;
    // Populated in phase == 1 when ffn == 'M' (LatentMoE):
    int             n_expert;
    int             exp_in;
    int             file_hot;
    const uint16_t *perm_l;          // [n_expert] slot -> original expert ID
    const float    *z_lat_all;       // [N, exp_in]
    const float    *lat_sum_all;     // [N, exp_in] ground-truth routed expert mixture
    const uint8_t  *tok_npicks;      // [N]
    const int16_t  *tok_pick_slot;   // [N * 16] ukey = (slot << 1) | apro_p0
    const int32_t  *tok_pick_pidx;   // [N * 16] index into lm_pairs_out
    const float    *tok_pick_w;      // [N * 16] gating weight wi
    const float    *lm_pairs_out;    // [total_pairs, exp_in] individual expert outputs E_e(z_t)
    int             total_pairs;
} kimi_layer_probe_view;

typedef void (*kimi_layer_probe_fn)(int layer, const kimi_layer_probe_view *v, void *ud);
void         model_kimi_set_layer_probe(model_t *m, kimi_layer_probe_fn fn, void *ud);

#endif // RUNNER_KIMI_MODEL_H
