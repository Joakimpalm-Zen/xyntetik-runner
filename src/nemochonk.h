// NemoChonk-Nano-95B-A7B-Preview ("nemochonk") foundry ingestion, GGUF header
// validation, and 16 GB VRAM + 64 GB DDR5 memory fit planner.
#ifndef RUNNER_NEMOCHONK_H
#define RUNNER_NEMOCHONK_H

#include "gguf.h"
#include "model.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct fj;

#define NEMOCHONK_MAX_BLOCKS  64
#define NEMOCHONK_MAX_EXPERTS 512

typedef struct {
    const char *src_path;          // checkpoint directory or .safetensors path
    const char *out_path;          // destination .gguf / .xrgguf path
    const char *hot_profile_path;  // optional expert activation frequency file
    const char *license;           // optional SPDX license override
    const char *base_model;        // optional publisher repo@revision
    int         dense_quant;       // T_Q8_0 (default), T_BF16, T_Q6_K, T_Q5_K, or T_Q4_K
    int         embd_quant;        // 0 = follow dense_quant (Q6_K for Q4_K/Q5_K), or explicit type
    int         gate_quant;        // T_BF16 (default) or T_Q8_0 (>= 8-bit)
    int         warm_quant;        // T_MXFP4 (default), T_IQ3_XXS, or T_IQ3_S
    int         hot_experts;       // trunk hot experts/layer (-1 = auto 60 for 512)
    int         n_threads;         // worker pool threads (<= 0 = auto)
    bool        no_mtp;            // omit block 40 MTP drafter when true
    bool        protect_spine;     // enforce >= Q6_K/Q8_0 on non-routed spine
} nemochonk_derive_opts;

typedef struct {
    int      n_trunk;
    int      n_mtp;
    int      n_blocks;             // n_trunk + n_mtp
    int      n_embd;
    int      n_ff_dense;
    int      n_vocab;
    int      n_ctx_train;
    int      n_head;
    int      n_head_kv;
    int      head_dim;
    int      idx_heads;
    int      idx_dim;
    int      idx_topk;
    int      gdp_qk_heads;
    int      gdp_v_heads;
    int      gdp_qk_dim;
    int      gdp_v_dim;
    int      gdp_conv_k;
    int      hc_count;
    int      n_expert;
    int      n_expert_used;
    int      n_expert_shared;
    int      n_ff_exp;
    int      moe_latent;
    float    routed_scale;
    float    rms_eps;
    float    ln_eps;

    int      n_gdp_blocks;
    int      n_mqa_blocks;         // trunk Sparse-MQA blocks
    int      n_dense_ffn_blocks;
    int      n_moe_blocks;         // trunk Shortcut-MoE blocks

    char     block_mixer[NEMOCHONK_MAX_BLOCKS]; // 'M' (GDP) or '*' (SparseMQA)
    char     block_ffn[NEMOCHONK_MAX_BLOCKS];   // 0 (none), '-' (Dense), 'E' (ShortcutMoE)
    uint16_t file_hot[NEMOCHONK_MAX_BLOCKS];    // stored exps_hot count per block
    uint16_t eff_hot[NEMOCHONK_MAX_BLOCKS];     // effective VRAM hot experts per block
    uint8_t  hot_exp_type[NEMOCHONK_MAX_BLOCKS];
    uint8_t  warm_exp_type[NEMOCHONK_MAX_BLOCKS];
    uint8_t  warm_down_type[NEMOCHONK_MAX_BLOCKS];  // W2 can differ from W1 on the host
    bool     compact_host;
    uint16_t perm[NEMOCHONK_MAX_BLOCKS * NEMOCHONK_MAX_EXPERTS];
    bool     has_perm;
    uint64_t warm_region_offset;

    uint64_t total_weight_bytes;
    uint64_t dense_shared_bytes;   // trunk non-routed weights (VRAM)
    uint64_t mtp_nonexp_bytes;     // MTP non-routed weights (VRAM)
    uint64_t mtp_exp_bytes;        // MTP routed experts (VRAM when MTP active)
    uint64_t trunk_routed_bytes;   // all trunk routed experts (hot + warm)
    uint64_t single_expert_bytes;  // w1 + w2 bytes of one routed expert pair
    uint64_t exps_hot_bytes;       // trunk exps_hot bytes placed in VRAM
    uint64_t exps_warm_bytes;      // trunk exps_warm bytes mlock'd in DDR5
    // the device's dense arena exactly as the load packs it: each trunk non-routed tensor from a 256-byte boundary,
    // and each MoE block's uint16 router permutation; the MTP block's own (packed after them when it is bound)
    uint64_t dense_arena_bytes;
    uint64_t mtp_arena_bytes;
} nemochonk_shape;

// True when `path` names a NemoChonk safetensors checkpoint directory or shard
// rather than an already-built GGUF file.
bool nemochonk_derive_is_checkpoint(const char *path);

// Convert a NemoChonk safetensors checkpoint into a text-only GGUF / XRGGUF,
// stripping vision weights, skipping companion MXFP8 qscale_weight tensors on
// BF16 matrices, quantizing bulk shared/dense matrices to Q8_0, preserving
// BF16 routers/norms and >=8-bit GDP/indexer gates, losslessly repacking
// native MXFP4 routed experts into exps_hot (VRAM) and exps_warm (4K-aligned
// DDR5 mlock) with deterministic uint16_t[512] router permutations, and
// writing OUT.derive.json and OUT.README.md. Returns 0 on success.
int  nemochonk_derive_ingest(const nemochonk_derive_opts *opts);

// Validate all metadata, non-expert and expert tensor shapes/dtypes, and
// uint16_t[E] router permutation bijections of an open GGUF header `g`.
// `hot_override` < 0 keeps the file's `nemochonk.expert_hot_count` split;
// `0..n_expert` models overriding trunk `exps_hot` per MoE layer.
// Returns 0 on success, -1 with a human-readable refusal in `why`.
int  nemochonk_validate_gguf_header(gguf_file *g, nemochonk_shape *s,
                                    int hot_override, bool charge_mtp,
                                    char *why, size_t why_cap);
int  nemochonk_validate_load(gguf_file *g, nemochonk_shape *s, const model_params *mp,
                             int n_ctx, int slots, char *why, size_t why_cap);

// The memory a load takes, as one function of the shape and the load's own choices, shared by the load
// (model_nemochonk_runtime sizes and places its device arenas and scratch from it) and by fit (which charges it): the
// five device arenas, each scratch buffer's offset in its arena, the device runtime's own buffers, and the host
// allocations the runtime makes for the route it took.
enum {
    NC_SCR_TOKS, NC_SCR_H, NC_SCR_X, NC_SCR_SHORT, NC_SCR_DELTA, NC_SCR_DELTA2, NC_SCR_Q, NC_SCR_K, NC_SCR_V,
    NC_SCR_GATE, NC_SCR_ALPHA, NC_SCR_BETA, NC_SCR_CONV_OUT, NC_SCR_QN, NC_SCR_KN, NC_SCR_VN, NC_SCR_DEC, NC_SCR_BET,
    NC_SCR_FF_MID, NC_SCR_MOE_LOGITS, NC_SCR_MOE_Z, NC_SCR_MOE_SLOTS, NC_SCR_MOE_WEIGHTS, NC_SCR_MOE_ZQ,
    NC_SCR_HOT_TASKS, NC_SCR_HOT_H, NC_SCR_HOT_HQ, NC_SCR_EXP_OUT, NC_SCR_IDX_K_RAW, NC_SCR_IDX_K_LN,
    NC_SCR_IDX_U_LN, NC_SCR_IDX_Q_RAW, NC_SCR_IDX_W_RAW, NC_SCR_IDX_Q_E4M3, NC_SCR_IDX_W_SC, NC_SCR_DSA_SCORES,
    NC_SCR_SEL_KEYS, NC_SCR_LOGITS, NC_SCR_PCIE_W1, NC_SCR_PCIE_W2, NC_SCR_PCIE_TASKS, NC_SCR_TARGET_H,
    NC_SCR_MTP_PEND_H, NC_SCR_MTP_CHAIN_H, NC_SCR_MTP_CAT, NC_SCR_MTP_HROWS, NC_SCR_COUNT
};
// the host-side records the layout sizes (the engine checks them against its types at compile time)
#define NC_LAYOUT_Q8_BLOCK_BYTES  40u   // nc_q8_block
#define NC_LAYOUT_HOT_TASK_BYTES  16u   // nc_hot_task
#define NC_LAYOUT_WARM_PICK_BYTES 12u   // nc_warm_pick
#define NC_LAYOUT_PCIE_SLOTS      8u    // NC_PCIE_STAGE_SLOTS

typedef struct {
    int      n_ctx, n_batch, max_chunk, max_picks;
    bool     on_device, mtp_bound, pcie;
    uint64_t w1_slice, w2_slice;               // one routed expert's W1 / W2 slice, MXFP4
    uint64_t pcie_w1_slice, pcie_w2_slice;     // one staged warm expert's W1 / W2 slice
    uint64_t w1_hot_slice[NEMOCHONK_MAX_BLOCKS], w2_hot_slice[NEMOCHONK_MAX_BLOCKS];
    uint64_t w1_warm_slice[NEMOCHONK_MAX_BLOCKS], w2_warm_slice[NEMOCHONK_MAX_BLOCKS];
    // device arenas (bytes each allocation asks for)
    uint64_t dense;                            // shape's dense arena (+ the MTP block's when bound)
    uint64_t hot;                              // hot expert slices per MoE layer (+ the MTP block's experts)
    uint64_t gdp_s_layer, gdp_conv_layer, gdp_slot, gdp;
    uint64_t mqa_k_layer, mqa_v_layer, mqa_scales_layer, idx_k_layer, idx_scale_layer, mtp_kv, mqa, mqa_host;
    bool     mqa_paged;
    int      mqa_chunk_shift, mqa_n_chunks;
    uint64_t mqa_k_chunk_layer, mqa_v_chunk_layer, mqa_sc_chunk_layer, mqa_layer_chunk;
    uint64_t mtp_kv_chunk_layer, mqa_chunk_bytes;
    uint64_t mqa_pt_bytes, mqa_idx_mtp_pt, mqa_vram_kv;
    uint64_t scr[NC_SCR_COUNT];                // each scratch buffer's offset (UINT64_MAX: not allocated)
    uint64_t scratch;
    uint64_t runtime;                          // the device runtime's own buffers (Metal: zero stand-in, error word)
    uint64_t device_total;
    uint64_t host_runtime;                     // the runtime's explicit host allocations for the route it took
} nemochonk_layout;

// n_ctx and n_batch as the load clamps them (the batch to the context, the chunk to 512); on_device: the device route
// was taken; mtp_bound: --mtp / --draft mtp without --no-mtp on a file with the predictor block; pcie: --pcie-frac > 0
void nemochonk_layout_compute(const nemochonk_shape *s, int n_ctx, int n_batch, bool on_device, bool mtp_bound,
                              bool pcie, nemochonk_layout *L);
bool nemochonk_kv_lend_enabled(void);
bool nemochonk_can_warm_pool(const nemochonk_shape *s, const nemochonk_layout *L,
                             bool fast_route_ok, bool hot_experts_given,
                             float pcie_frac, bool has_lora,
                             uint64_t *slice_b_out, int *max_rem_out);

// `runner fit` / `runner --info fit` deterministic memory plan and validator
// for `general.architecture == "nemochonk"`.
typedef struct {
    int      n_ctx;
    int      max_chunk;
    int      hot_per_layer;
    int      warm_per_layer;
    uint64_t mqa_row_bytes;
    uint64_t vram_dense_shared;
    uint64_t vram_mtp;
    uint64_t vram_mqa_arena;
    uint64_t vram_gdp_rings;
    uint64_t vram_ctx_arena;
    uint64_t vram_exps_hot;
    uint64_t vram_scratch_dma;
    uint64_t cuda_kept;
    uint64_t vram_total;
    uint64_t ram_exps_warm;
    uint64_t ram_worker_scratch;
    uint64_t ram_locked_total;
    uint64_t host_runtime;       // the runtime's explicit host allocations (nemochonk_layout_compute)
    uint64_t device_runtime;     // the device runtime's own buffers (Metal: zero stand-in, error word)
    bool     unified;            // device memory is system memory (Metal): it counts against the host's RAM too
} nemochonk_fit_plan;

void nemochonk_compute_fit_plan(const nemochonk_shape *s, int n_ctx,
                                int n_batch, int n_threads, int slots,
                                bool mtp_on, bool use_gpu,
                                nemochonk_fit_plan *p);

// as nemochonk_compute_fit_plan, with --pcie-frac's staging (pcie) and unified memory (no discrete headroom)
void nemochonk_compute_fit_plan_ex(const nemochonk_shape *s, int n_ctx, int n_batch, int n_threads, int slots,
                                   bool mtp_on, bool use_gpu, bool pcie, bool unified, nemochonk_fit_plan *p);

// Keep the planner and the runtime on the same backend for a load-time adapter.
static inline bool nemochonk_host_adapter(const model_params *p) {
#if defined(RUNNER_GPU_METAL) || defined(RUNNER_GPU_CUDA)
    (void)p;
    return false;
#else
    return p && p->lora_path;
#endif
}

int  model_nemochonk_fit_print(gguf_file *g, const char *path, int n_ctx_want,
                               const model_params *mp, int n_seq, struct fj *w);

int      model_nemochonk_extra_hot_count(const model_t *m);
int      model_nemochonk_max_extra_hot_count(const model_t *m);
int      model_nemochonk_kv_vram_chunks(const model_t *m);
int      model_nemochonk_kv_mapped_chunks(const model_t *m);
int      model_nemochonk_kv_chunk_tokens(const model_t *m);
int      model_nemochonk_kv_total_chunks(const model_t *m);
long     model_nemochonk_kv_evictions(const model_t *m);
long     model_nemochonk_kv_refills(const model_t *m);
long     model_nemochonk_warm_promotions(const model_t *m);
uint64_t model_nemochonk_warm_hits(const model_t *m);
uint64_t model_nemochonk_warm_misses(const model_t *m);
uint64_t model_nemochonk_opt_pool_bytes(const model_t *m);
uint64_t model_nemochonk_elastic_pool_bytes(const model_t *m);

#endif
