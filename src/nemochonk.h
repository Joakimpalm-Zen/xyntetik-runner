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
    int         dense_quant;       // T_Q8_0 (default) or T_BF16
    int         gate_quant;        // T_BF16 (default) or T_Q8_0 (>= 8-bit)
    int         hot_experts;       // trunk hot experts/layer (-1 = auto 60 for 512)
    int         n_threads;         // worker pool threads (<= 0 = auto)
    bool        no_mtp;            // omit block 40 MTP drafter when true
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

// `runner fit` / `runner --info fit` deterministic memory plan and validator
// for `general.architecture == "nemochonk"`.
typedef struct {
    int      n_ctx;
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
} nemochonk_fit_plan;

void nemochonk_compute_fit_plan(const nemochonk_shape *s, int n_ctx,
                                int n_batch, int n_threads, int slots,
                                bool mtp_on, bool use_gpu,
                                nemochonk_fit_plan *p);

int  model_nemochonk_fit_print(gguf_file *g, const char *path, int n_ctx_want,
                               const model_params *mp, int n_seq, struct fj *w);

#endif
