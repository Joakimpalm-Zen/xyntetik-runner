// moonshotai/Kimi-K3.1-Pro ("kimi") native safetensors foundry, GGUF header
// validation, and 3-tier (16 GB VRAM + 64 GB DDR5 + O_DIRECT io_uring NVMe)
// memory fit planner, with embedded Inferact/Kimi-K3.1-Pro-DSpark support.
#ifndef RUNNER_KIMI_H
#define RUNNER_KIMI_H

#include "gguf.h"
#include "model.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct fj;

#define KIMI_MAX_LAYERS          128
#define KIMI_MAX_ATTN_RES_BLOCKS  16
#define KIMI_MAX_EXPERTS        1024
#define KIMI_MAX_DSPARK_LAYERS     8
#define KIMI_MAX_DSPARK_AUX        8
#define KIMI_SPEC_RING_SLOTS       3   // 0=active, 1=verify snap, 2=durable prompt mark (compact KDA input-replay!)
#define KIMI_MAX_VERIFY_ROWS      16   // max speculative verify batch W = 1 + 15 (2-block chained DSpark drafts)

// Custom Dual-E8 (S2 + S1 + rANS) wire codec code for cold expert bundles
// alongside standard GGUF types (T_MXFP4, T_IQ3_XXS, T_Q2_K, T_Q4_K, T_Q8_0, T_BF16).
#define KIMI_EXP_DUAL_E8         251

// Binary Co-Activation Clique 1D-TSP LBA Permutation + Heterogeneous Tail + Hessian Profile ("KMC1")
// accepted by `--hot-profile`:
//   [0..23] : kimi_clique_profile_hdr
//   perm    : uint16_t [n_layers * n_expert] (per-layer physical slot -> orig_e bijection)
//   tail_p0 : uint8_t  [n_layers * n_expert] (indexed by orig_e: 1 = 1-plane Single-E8 Hessian tail)
//   hess_in : float    [n_layers * exp_in]   (optional when exp_in > 0: E[z_j^2] for w1/w3 GPTQ)
//   hess_ff : float    [n_layers * n_ff_exp] (optional when n_ff_exp > 0: E[h_j^2] for w2 GPTQ)
#define KIMI_CLIQUE_PROF_MAGIC   0x31434D4Bu // "KMC1"

typedef struct {
    uint32_t magic;       // KIMI_CLIQUE_PROF_MAGIC
    uint32_t version;     // 1
    uint32_t n_layers;
    uint32_t n_expert;
    uint32_t exp_in;
    uint32_t n_ff_exp;
} kimi_clique_profile_hdr;

_Static_assert(sizeof(kimi_clique_profile_hdr) == 24, "kimi_clique_profile_hdr must be 24 bytes");

typedef struct {
    const char *src_path;          // Kimi-K3.1-Pro checkpoint dir (or index/config dir for streaming)
    const char *out_path;          // destination .gguf path
    const char *dspark_path;       // optional Kimi-K3.1-Pro-DSpark checkpoint dir to embed
    const char *stream_repo;       // optional HF repo (e.g. "moonshotai/Kimi-K3.1-Pro") for 1-shard-at-a-time streaming
    const char *scratch_dir;       // optional <=20 GB scratch dir for streaming shard fetches
    const char *hot_profile_path;  // optional per-layer expert saliency / frequency file
    const char *license;           // optional SPDX license override
    const char *base_model;        // optional publisher repo@revision
    int         dense_quant;       // T_Q4_K (Protected Spine default), T_Q6_K, T_Q8_0, or T_BF16
    int         embd_quant;        // 0 = auto (T_Q6_K for Q4_K, else dense_quant), or explicit type
    int         gate_quant;        // T_Q8_0 or T_BF16 (>=8-bit KDA f_a/f_b/b + DSA q_a/kv_a/indexer)
    int         warm_quant;        // T_IQ3_XXS (default), T_Q3_K, T_MXFP4, T_Q4_K, T_Q8_0, T_BF16, or KIMI_EXP_DUAL_E8
    int         hot_experts;       // VRAM hot experts/layer (-1 = auto 0 when spine fills 16 GB VRAM)
    int         max_layers;        // 0 = all layers in config; >0 = deterministic prefix/slice limit
    int         n_threads;         // worker pool threads (<= 0 = auto)
    bool        no_dspark;         // omit DSpark drafter even if dspark_path is set
    bool        cold_rans;         // lossless 12-bit chunked rANS wire compression on cold O_DIRECT capsules
    bool        protect_spine;     // enforce >= q6_k floor on bulk spine (--quant) and embedding/head (--embd-quant)
    bool        dense_quant_given; // true when caller explicitly supplied --quant (disambiguates T_F32 == 0)
    uint64_t    split_max_bytes;   // >0 = stream-write <stem>-00001-of-000NN.gguf shards <= split_max_bytes
} kimi_derive_opts;

typedef struct {
    int      n_parts;              // 1 for single-file GGUF, >1 for multipart split set
    int      n_layers;
    int      n_embd;
    int      n_ff_dense;
    int      n_vocab;
    int      n_ctx_train;
    float    rms_eps;

    // Attention Residuals (AttnRes)
    int      attn_res_block_size;  // 12 on Kimi-K3.1-Pro (0 = disabled)
    int      n_attn_res_blocks;    // ceil(n_layers / attn_res_block_size) = 8

    // SiTU activation: gate_act = situ_beta * tanh(g / situ_beta) * sigmoid(g),
    // up_act = situ_linear_beta * tanh(u / situ_linear_beta)
    float    situ_beta;            // 4.0 on Kimi-K3.1-Pro
    float    situ_linear_beta;     // 25.0 on Kimi-K3.1-Pro

    // Kimi Delta Attention (KDA, 69 layers on Kimi-K3.1-Pro)
    int      kda_heads;            // 96
    int      kda_head_dim;         // 128
    int      kda_conv_k;           // 4
    int      kda_gate_rank;        // 128 (f_a_proj -> f_b_proj low-rank decay gate)
    float    kda_gate_lower_bound; // -5.0 on Kimi-K3.1-Pro (0.0 = unbounded -A * softplus)

    // Gated DSA / Absorbed NoPE MLA (24 layers on Kimi-K3.1-Pro)
    int      n_head;               // 96
    int      qk_nope_dim;          // 128
    int      qk_rope_dim;          // 64 (unrotated key suffix when mla_use_nope = true)
    int      v_head_dim;           // 128
    int      q_lora_rank;          // 1536
    int      kv_lora_rank;         // 512
    bool     mla_use_nope;         // true
    bool     mla_use_output_gate;  // true (g_proj sigmoid gate before o_proj)
    int      idx_heads;            // 32 (0 = dense MLA without DSA indexer)
    int      idx_dim;              // 128
    int      idx_topk;             // 2048

    // Stable LatentMoE (92 layers on Kimi-K3.1-Pro)
    int      n_expert;             // 896
    int      n_expert_used;        // 16
    int      n_expert_shared;      // 2
    int      n_ff_exp;             // 3072
    int      n_ff_shexp;           // 6144 (n_expert_shared * n_ff_exp)
    int      moe_latent;           // 3584 (0 = non-latent MoE)
    bool     latent_use_norm;      // true (routed_expert_norm RMSNorm on summed latent output)
    bool     expert_weights_norm;  // true (renormalize top-k sigmoid scores before routed_scale)
    float    routed_scale;         // 2.827

    // Embedded Kimi-K3.1-Pro-DSpark speculative drafter (optional)
    int      n_dspark_layers;      // 5 when embedded, 0 otherwise
    int      dspark_block_size;    // 7 (predicts 7 tokens/round from [anchor, mask x 6])
    int      dspark_heads;         // 96
    int      dspark_kv_heads;      // 16
    int      dspark_head_dim;      // 64
    int      dspark_ff;            // 14336
    int      dspark_swa;           // 2048
    int      dspark_markov_rank;   // 512
    int      dspark_mask_id;       // 163839
    float    dspark_rope_theta;    // 10000.0f
    float    dspark_rms_eps;       // 1e-5f
    bool     dspark_has_conf;      // confidence_head present
    int      n_dspark_aux;         // 5
    int      dspark_aux_layers[KIMI_MAX_DSPARK_AUX]; // 0-based layer indices (75, 79, 83, 87, 91)

    int      n_kda_blocks;
    int      n_dsa_blocks;
    int      n_dense_ffn_blocks;
    int      n_moe_blocks;

    char     block_mixer[KIMI_MAX_LAYERS]; // 'K' (KDA) or 'D' (Gated DSA / MLA)
    char     block_ffn[KIMI_MAX_LAYERS];   // 'D' (Dense SiTU) or 'M' (LatentMoE)
    uint16_t file_hot[KIMI_MAX_LAYERS];    // hot experts stored in 3D hot tensors
    uint16_t eff_hot[KIMI_MAX_LAYERS];     // effective VRAM-resident hot experts
    uint8_t  hot_exp_type[KIMI_MAX_LAYERS];
    uint8_t  cold_exp_type[KIMI_MAX_LAYERS];

    // Exact byte geometry of one cold expert bundle (4096-byte aligned for O_DIRECT io_uring)
    uint64_t cold_w1_bytes;        // gate [moe_latent, n_ff_exp]
    uint64_t cold_w3_bytes;        // up   [moe_latent, n_ff_exp]
    uint64_t cold_w2_bytes;        // down [n_ff_exp, moe_latent]
    uint64_t cold_bundle_stride;   // max 4096-aligned capsule bytes (uncompressed or max rANS packet)
    uint64_t cold_region_offset;   // 4096-aligned absolute file offset of cold bundles
    bool     cold_rans;            // true when cold capsules carry 32B KMR1/KMR0 headers & variable 4K offsets
    const uint32_t *cold_offs_4k;  // GGUF mmap ptr: [n_layers * (n_expert + 1)] 4K page offsets per layer

    uint16_t perm[KIMI_MAX_LAYERS * KIMI_MAX_EXPERTS];
    bool     has_perm;

    uint64_t total_weight_bytes;
    uint64_t spine_bytes;          // all non-routed trunk tensors (VRAM + DDR5 FreeToken split)
    uint64_t dspark_bytes;         // embedded DSpark drafter tensors
    uint64_t routed_hot_bytes;     // VRAM hot expert bytes
    uint64_t routed_cold_bytes;    // DDR5 warm / NVMe cold 4K-aligned expert bundle bytes

    // Exact horizontal 256B-aligned VRAM packing ledger shared by kimi_fit.c & kimi_model.c
    uint64_t out_pack_bytes;
    uint64_t max_2d_spine_bytes;
    uint64_t max_hot_stage_bytes;
    int      n_dsp_pack;
    uint64_t dsp_pack_bytes[3 + KIMI_MAX_DSPARK_LAYERS * 7];
    uint64_t tier_a_spine_bytes[KIMI_MAX_LAYERS][3];
    uint64_t tok_embd_bytes;
    uint64_t out_res_proj_bytes;
    uint64_t tier_a_hot_bytes[KIMI_MAX_LAYERS][2];
    uint64_t tier_b_ffn_bytes[KIMI_MAX_LAYERS][3];
    uint64_t tier_c_mix_bytes[KIMI_MAX_LAYERS][8];
    uint64_t asvd_v_bytes[KIMI_MAX_LAYERS][3];
    uint64_t attn_kv_b_bytes[KIMI_MAX_LAYERS];
    uint64_t attn_res_proj_bytes[KIMI_MAX_LAYERS];
    uint64_t ffn_res_proj_bytes[KIMI_MAX_LAYERS];
    uint64_t svdp_bytes[KIMI_MAX_LAYERS];
} kimi_shape;

typedef struct {
    int      n_ctx;
    int      n_batch;
    int      n_threads;
    int      slots;
    bool     use_gpu;
    bool     dspark_on;
    bool     seqmoe_active;        // true when 8-slot SeqMoE lookahead staging is budgeted & enabled
    int      vram_spine_layers;    // trunk spine layers resident in GDDR7 VRAM
    int      ddr5_spine_layers;    // trunk spine layers resident in DDR5 (FreeToken dual-bus)
    int      hot_per_layer;        // VRAM hot routed experts/layer
    int      ddr5_lru_per_layer;   // DDR5 warm/LRU routed experts/layer
    int      nvme_cold_per_layer;  // cold routed experts/layer streamed via O_DIRECT io_uring

    uint64_t dsa_kv_row_bytes;     // bytes/token/DSA-layer ([kv_c(512) | k_pe(64)] + idx_k(128))
    uint64_t kv_flat_bytes;        // total Gated DSA + DSpark KV cache bytes (host or device)
    uint64_t vram_spine;
    uint64_t vram_dspark;
    uint64_t vram_kda_rings;       // KDA multi-slot recurrent + conv state rings
    uint64_t vram_dsa_kv;          // Gated DSA + DSpark KV cache
    uint64_t vram_exps_hot;
    uint64_t vram_scratch_dma;
    uint64_t vram_total;

    uint64_t ram_spine;            // non-routed spine spillover in DDR5
    uint64_t ram_exps_lru;         // DDR5 warm / dynamic LRU expert cache
    uint64_t ram_uring_staging;    // 4K-aligned O_DIRECT io_uring staging ring
    uint64_t ram_worker_scratch;   // CPU AVX-512 / AVX2 worker scratch
    uint64_t ram_total;

    uint64_t nvme_cold_bytes;      // remaining cold expert arena on NVMe SSD
} kimi_fit_plan;

// True when `path` names a Kimi-K3.1-Pro / Kimi-K3 safetensors checkpoint directory.
bool kimi_derive_is_checkpoint(const char *path);

// Ingest a Kimi-K3.1-Pro checkpoint (local or 1-shard-at-a-time streaming) into an
// ARCH_KIMI ("kimi") GGUF with Protected Spine quantization, 4 KB-aligned O_DIRECT
// cold expert bundles, and optional embedded Kimi-K3.1-Pro-DSpark drafter.
int  kimi_derive_ingest(const kimi_derive_opts *opts);

// Validate GGUF header metadata, all non-expert and expert tensor shapes/dtypes,
// 4096-byte cold bundle alignment, and router uint16[E] permutation bijections.
int  kimi_validate_gguf_header(gguf_file *g, kimi_shape *s,
                               int hot_override, bool charge_dspark,
                               char *why, size_t why_cap);

int  kimi_validate_load(gguf_file *g, kimi_shape *s, const model_params *mp,
                        int n_ctx, int slots, char *why, size_t why_cap);

int  kimi_apply_spine_override_ledger(gguf_file *base_g, gguf_file *ov_g,
                                      kimi_shape *s, char *why, size_t why_cap);

// Sentinel passed as `ram_budget` to `kimi_compute_fit_plan()` when host RAM probes
// are unavailable (distinct from `0ULL`, which means an exhausted 0-byte measured budget).
#define KIMI_RAM_BUDGET_UNKNOWN  UINT64_MAX

void kimi_compute_fit_plan(const kimi_shape *s, int n_ctx, int n_batch,
                           int n_threads, int slots, bool dspark_on, bool use_gpu,
                           uint64_t vram_budget, uint64_t ram_budget,
                           kimi_fit_plan *p);

// Shared device scratch + horizontal 256B-aligned VRAM arena sizing used identically
// by kimi_compute_fit_plan() and model_kimi_runtime(). Returns false if free_b cannot
// hold the device compute/staging reserve plus a non-empty weight arena.
bool kimi_plan_vram_horizontal(const kimi_shape *s, bool dspark_on, uint64_t free_b,
                               uint64_t *base_reserve_out, uint64_t *dev_spine_stage_out,
                               uint64_t *arena_bytes_out, uint64_t *vram_spine_out,
                               uint64_t *vram_dspark_out, uint64_t *vram_hot_out,
                               int *moe_vram_layers_out);

static inline int kimi_auto_lru_total_slots(uint64_t avail_ram_bytes, uint64_t fixed_ram_bytes,
                                            int n_moe_blocks, uint64_t cold_bundle_stride,
                                            int max_rem_exp) {
    if (n_moe_blocks <= 0 || cold_bundle_stride == 0ULL || max_rem_exp <= 0) return 0;
    const uint64_t os_reserve = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    uint64_t usable = avail_ram_bytes > os_reserve ? (avail_ram_bytes - os_reserve) : 0ULL;
    uint64_t budget = usable > fixed_ram_bytes ? (usable - fixed_ram_bytes) : 0ULL;
    uint64_t tot = budget / cold_bundle_stride;
    uint64_t max_tot = (uint64_t)n_moe_blocks * (uint64_t)max_rem_exp;
    if (tot > max_tot) tot = max_tot;
    return (int)tot;
}

static inline int kimi_auto_lru_per_layer(uint64_t avail_ram_bytes, int n_moe_blocks,
                                          uint64_t cold_bundle_stride, int max_rem_exp) {
    if (n_moe_blocks <= 0) return 0;
    return kimi_auto_lru_total_slots(avail_ram_bytes, 0ULL, n_moe_blocks,
                                     cold_bundle_stride, max_rem_exp) / n_moe_blocks;
}

static inline size_t kimi_chunk_work_floats(const kimi_shape *s) {
    if (!s || s->n_embd <= 0) return 0u;
    size_t max_blk = (size_t)(s->n_attn_res_blocks > 0 ? s->n_attn_res_blocks : 1);
    return 16u * (4u + max_blk) * (size_t)s->n_embd;
}

static inline size_t kimi_dspark_work_floats(const kimi_shape *s, int dsp_bcap) {
    if (!s || s->n_embd <= 0 || dsp_bcap <= 0) return 0u;
    size_t D   = (size_t)s->n_embd;
    size_t QD  = (size_t)s->dspark_heads * (size_t)s->dspark_head_dim;
    size_t KVD = (size_t)s->dspark_kv_heads * (size_t)s->dspark_head_dim;
    size_t FF  = (size_t)s->dspark_ff;
    size_t MR  = (size_t)s->dspark_markov_rank;
    size_t V   = (size_t)s->n_vocab;
    size_t prop_fl = (size_t)dsp_bcap * (3u * D + 2u * QD + 2u * KVD + 2u * FF) +
                     MR + V + 2u * D;
    size_t ins_fl  = 2u * D + 2u * KVD;
    return prop_fl > ins_fl ? prop_fl : ins_fl;
}

int  model_kimi_fit_print(gguf_file *g, const char *path, int n_ctx_want,
                          const model_params *mp, int slots, struct fj *w);
int  model_kimi_fit_print_to(gguf_file *g, const char *path, int n_ctx_want,
                             const model_params *mp, int slots, struct fj *w, FILE *txt_out);
void kimi_fit_test_set_ram_probes(int mode, uint64_t avail_b, uint64_t total_b);

#endif // RUNNER_KIMI_H
