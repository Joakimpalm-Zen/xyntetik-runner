// NemoChonk-Nano-95B-A7B-Preview ("nemochonk") inference engine and model_t seam:
// 3-stream Wide-Residual, Depth-3 Gated DeltaProduct (sm_120 register-fused +
// chunkwise WY + C reference), Shortcut-MoE with canonical block-32 Q8
// activations and bit-exact sm_120 CUDA + AVX2/AVX-512 MXFP4 execution, and
// causal NoPE Multi-Query Attention.
#ifndef RUNNER_NEMOCHONK_MODEL_H
#define RUNNER_NEMOCHONK_MODEL_H

#include "model.h"
#include "nemochonk.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Canonical block-32 quantized MoE activation (40 bytes, 4-byte aligned)
// consumed identically by sm_120 CUDA kernels (exps_hot) and CPU AVX2/AVX-512
// workers (exps_warm) so moving experts between VRAM and DDR5 produces
// bit-identical output logits and Ed25519 replay receipts.
typedef struct {
    float   d;
    int32_t sum_q;
    int8_t  qs[32];
} nc_q8_block;

bool        model_nemochonk_bind(model_t *m, const model_params *p);
bool        model_nemochonk_runtime(model_t *m, const model_params *p);
float      *model_nemochonk_forward(model_t *m, const int32_t *tokens, int n,
                                    int pos, bool want_logits, bool keep_all);
float      *model_nemochonk_row(model_t *m, int b);
void        model_nemochonk_free(model_t *m);

bool        model_nemochonk_cuda(const model_t *m);
int         model_nemochonk_n_block(const model_t *m);
int         model_nemochonk_moe_layers(const model_t *m);
int         model_nemochonk_moe_host_layers(const model_t *m);
int         model_nemochonk_moe_hot_total(const model_t *m);
bool        model_nemochonk_last_ok(const model_t *m);
bool        model_nemochonk_device_failed(const model_t *m);
const char *model_nemochonk_route_detail(const model_t *m);
// the device memory the load's layout asked for (0 on the CPU route) and the runtime's explicit host allocations:
// what fit charges for the same choices (nemochonk_layout_compute)
// adapter slots on trunk block l: the base tensor slot s names (NULL: no adapter there), and whether l is a MoE block
// (its up/down slots are the shared expert's)
gguf_tensor *model_nemochonk_slot_base(const model_t *m, int l, int s);
bool         model_nemochonk_block_moe(const model_t *m, int l);
// whether this load's device route applies an adapter itself (the Metal route; CUDA serves adapters on the host)
bool         model_nemochonk_device_lora(const model_t *m);
// Incremental device charge at load. Only the first server slot pays for shared weights.
uint64_t     model_nemochonk_device_bytes(const model_t *m);
// LoRA training on the CPU route: one window from position 0, the summed weighted cross-entropy over transitions t
// -> t+1 (pos_w[t], NULL: all 1) into *loss_out and its gradient added into the adapter's dA/dB (model_lora_gradbuf)
bool         model_nemochonk_lora_backward(model_t *m, const int32_t *toks, int T, const float *pos_w,
                                           double *loss_out);
// test hooks: the training forward's logits for a window from position 0 (T x n_vocab), and forgetting the
// selections and expert choices RUNNER_TEST_NC_BW_EXACT froze
bool         model_nemochonk_train_logits(model_t *m, const int32_t *toks, int T, float *logits);
// --train-gpu's product counts for the record: trunk and head forward device, CPU; expert forward device, CPU; trunk
// and head transposed device, CPU; expert transposed device, CPU
void         model_nemochonk_train_counts(const model_t *m, long c[8]);
void         model_nemochonk_bw_unfreeze(model_t *m);
void         model_nemochonk_set_expert_hist(model_t *m, uint64_t *hist_64x512);
uint64_t     model_nemochonk_host_bytes(const model_t *m);
void        model_nemochonk_each_host_range(const model_t *m,
                                            void (*fn)(const void *addr, size_t len, void *ctx),
                                            void *ctx);

// Direct unit-test & parity verification entry points (Milestone 3 gate).
void nc_quantize_q8_cpu(const float *x, nc_q8_block *out, int n_cols, int n_rows);

void nc_mxfp4_expert_ref_cpu(const void *w1_mxfp4, const void *w2_mxfp4,
                             const nc_q8_block *zq, float *out_lat,
                             int moe_latent, int n_ff_exp);

void nc_mxfp4_expert_simd_cpu(const void *w1_mxfp4, const void *w2_mxfp4,
                              const nc_q8_block *zq, float *out_lat,
                              int moe_latent, int n_ff_exp);

// TEST-ONLY: the reference MXFP4 x canonical-Q8 product of one matrix ([n_out rows of n_in / 32 blocks]), the
// clamped ReLU^2 applied when act
void nc_test_mxfp4_matvec_q8(const void *w, const nc_q8_block *xq, float *y, int n_in, int n_out, bool act);
bool nc_test_mxfp4_expert_cuda(const void *w1_mxfp4, const void *w2_mxfp4,
                               const nc_q8_block *zq, float *out_lat,
                               int moe_latent, int n_ff_exp);
int  nc_test_warm_last_workers(void);

void nc_gdp_step_ref_cpu(const float *q, const float *k, const float *v,
                         const float *decay, const float *beta,
                         const float *gate_raw, const uint16_t *ssm_norm_bf16,
                         float *S_state, float *gdp_out, float rms_eps,
                         int H, int K_qk, int V_dim, int T, bool reset_state);

void nc_gdp_chunkwise_wy_cpu(const float *q, const float *k, const float *v,
                             const float *decay, const float *beta,
                             const float *gate_raw, const uint16_t *ssm_norm_bf16,
                             float *S_state, float *gdp_out, float rms_eps,
                             int H, int K_qk, int V_dim, int T,
                             int chunk_substeps, bool reset_state);

bool nc_test_gdp_recur_cuda(const float *q, const float *k, const float *v,
                            const float *decay, const float *beta,
                            const float *gate_raw, const uint16_t *ssm_norm_bf16,
                            float *S_state, float *gdp_out, float rms_eps,
                            int H, int K_qk, int V_dim, int T, bool reset_state);

// Milestone 4 FP8 (E4M3FN) Sparse-MQA + DSA Indexer helpers & test hooks.
float   nc_fp8_group_scale_cpu(float amax);
uint8_t nc_f32_to_e4m3fn_cpu(float x);
float   nc_e4m3fn_to_f32_cpu(uint8_t b);

void nc_dsa_topk_select_cpu(const float *scores, int32_t *sel_out, int seq_len, int K_top);
bool nc_test_dsa_topk_cuda(const float *scores, int32_t *sel_out, int seq_len, int K_top);

void model_nemochonk_mqa_tap(model_t *m, bool enable, int mqa_idx, int target_pos,
                             float *scores_out, int score_cap,
                             int32_t *keys_out, int keys_cap);

// Milestone 5: 5-slot O(1) GDP recurrent rollback ring & Depth-3 MTP (W = 4 verify).
bool         model_nemochonk_verify(model_t *m, const int32_t *tokens, int n, int pos);
void         model_nemochonk_recurrent_reset(model_t *m);
bool         model_nemochonk_recurrent_mark(model_t *m, int pos, bool restore);
bool         model_nemochonk_recurrent_snapshot(model_t *m, int pos);
bool         model_nemochonk_recurrent_restore(model_t *m, int pos);
bool         model_nemochonk_recurrent_restore_row(model_t *m, int r);
int          model_nemochonk_gdp_live_slot(const model_t *m);

bool         model_nemochonk_mtp_ready(const model_t *m);
int          model_nemochonk_mtp_position(const model_t *m);
void         model_nemochonk_mtp_reset(model_t *m, int pos);
bool         model_nemochonk_mtp_feed(model_t *m, int32_t tok);
void         model_nemochonk_mtp_note_row(model_t *m, int b);
void         model_nemochonk_mtp_note_hidden(model_t *m, const float *h);
float       *model_nemochonk_mtp_draft_logits(model_t *m);
float       *model_nemochonk_mtp_step(model_t *m, const float *h, int32_t tok, int pos);
int          model_nemochonk_mtp_draft_token(model_t *m);
int          model_nemochonk_mtp_step_token(model_t *m, const float *h, int32_t tok, int pos);
const float *model_nemochonk_mtp_hidden(const model_t *m);

bool         nc_test_vmm_info(const model_t *m, size_t *gran_out, size_t *phys_out, size_t *va_out,
                              uint64_t *moe_va_out, uint64_t *kv_va_out,
                              int *kv_pages_out, int *moe_pages_out, int *free_pages_out);

#endif
