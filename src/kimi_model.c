// moonshotai/Kimi-K3.1-Pro ("kimi") 3-tier inference + DSpark speculative
// drafting + CPU LoRA training engine and model_t seam.
//
// Compiled with INKLING2_CFLAGS (-fno-fast-math -ffp-contract=off
// -DRUNNER_PMATH_STRICT_BODIES) so portable transcendental functions
// (p_expf, p_tanhf) match sm_120 CUDA device kernels across KDA, Gated DSA,
// AttnRes, SiTU(4.0, 25.0), LatentMoE, and DSpark.

#include "kimi_model.h"
#include "kimi_rans.h"
#include "kimi_uring.h"

#include "arch.h"
#include "compat.h"
#include "fp16.h"
#include "fpclass.h"
#include "gpu.h"
#include "pmath.h"
#include "quants.h"
#include "tpool.h"
#include "vision.h"

#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// -----------------------------------------------------------------------------
// Strict portable math helpers matching src/kimi_cuda.cu
// -----------------------------------------------------------------------------
static int km_test_gpu_fail_at = -1;
static int km_test_gpu_exp_seq = 0;

void model_kimi_test_set_gpu_exp_fail(int fail_at) {
    km_test_gpu_fail_at = fail_at;
    km_test_gpu_exp_seq = 0;
}

static inline float km_sigmoid(float x) {
    return 1.0f / (1.0f + p_expf(-x));
}

static inline float km_silu(float x) {
    return x / (1.0f + p_expf(-x));
}

static inline float km_softplus(float x) {
    return x > 20.0f ? x : log1pf(p_expf(x));
}

static inline float km_situ_elem(float g, float u, float beta, float lin_beta,
                                 float *d_g_out, float *d_u_out) {
    float gb = g / beta;
    float th_g = p_tanhf(gb);
    float sg_g = km_sigmoid(g);
    float ga = beta * th_g * sg_g;
    float ua, dua;
    if (lin_beta > 0.0f) {
        float ub = u / lin_beta;
        float th_u = p_tanhf(ub);
        ua  = lin_beta * th_u;
        dua = 1.0f - th_u * th_u;
    } else {
        ua  = u;
        dua = 1.0f;
    }
    if (d_g_out) {
        float d_th = 1.0f - th_g * th_g;
        float dga = d_th * sg_g + beta * th_g * sg_g * (1.0f - sg_g);
        *d_g_out = dga * ua;
    }
    if (d_u_out) {
        *d_u_out = ga * dua;
    }
    return ga * ua;
}

// -----------------------------------------------------------------------------
// Bound tensor wrapper (host GGUF pointer + optional GDDR7 device address)
// -----------------------------------------------------------------------------
typedef struct {
    const gguf_tensor *t;
    const uint8_t     *host;
    uint64_t           dev;
    int                type;
    uint64_t           nbytes;
} km_wt;

typedef struct {
    char  mixer; // 'K' (KDA) or 'D' (Gated DSA / MLA)
    char  ffn;   // 'D' (Dense SiTU) or 'M' (LatentMoE)
    int   kda_idx;
    int   dsa_idx;
    int   moe_idx;
    bool  spine_on_gpu;

    km_wt attn_norm, ffn_norm;
    km_wt attn_res_norm, attn_res_proj;
    km_wt ffn_res_norm,  ffn_res_proj;

    // KDA tensors (+ optional Method B Head-Wise ASVD factorizations [D -> H*r -> H*HD])
    km_wt kda_q, kda_k, kda_v;
    km_wt kda_q_asvd_u, kda_q_asvd_v;
    km_wt kda_k_asvd_u, kda_k_asvd_v;
    km_wt kda_g_asvd_u, kda_g_asvd_v;
    int   kda_q_asvd_r, kda_k_asvd_r, kda_g_asvd_r;
    km_wt kda_q_conv, kda_k_conv, kda_v_conv;
    km_wt kda_fa, kda_fb, kda_dt_bias, kda_a_log, kda_b, kda_g, kda_o_norm, kda_o;

    // Gated DSA / Absorbed NoPE MLA tensors
    km_wt attn_q_a, attn_q_a_norm, attn_q_b;
    km_wt attn_kv_a, attn_kv_a_norm, attn_kv_b;
    km_wt attn_g, attn_output;
    km_wt idx_wq_b, idx_wk, idx_k_norm_w, idx_k_norm_b, idx_weights;

    // Dense SiTU FFN tensors
    km_wt ffn_gate, ffn_up, ffn_down;

    // LatentMoE tensors (+ optional Method C SVDP contextual sparsity predictors)
    km_wt ffn_gate_inp, exp_probs_b;
    km_wt ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    km_wt shexp_svdp_u, shexp_svdp_v, shexp_svdp_thr, ffn_down_shexp_col;
    int   shexp_svdp_r;
    km_wt ffn_latent_down, ffn_latent_norm, ffn_latent_up;
    km_wt exps_gate_up_hot, exps_down_hot;
    km_wt exps_cold_bundle;
    uint32_t cold_part_idx;
    uint64_t cold_file_abs_off;
} km_layer;

typedef struct {
    km_wt attn_norm, attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output;
    km_wt ffn_norm, ffn_gate, ffn_up, ffn_down;
} km_dspark_layer;

// Dynamic DDR5 W-TinyLFU cache slot for cold routed experts
typedef struct {
    int      cold_idx;    // -1 = empty, else [0 .. n_cold - 1]
    uint64_t last_stamp;
} km_lru_meta;

#define KM_PSR_MAX_SLOTS      128
#define KM_SEQMOE_SLOTS       8
#define KM_MAX_SPINE_SIDECARS 4
#define KM_DSP_MAX_SENTINELS  4

typedef struct {
    kimi_shape s;
    bool       on_cuda;
    bool       last_ok;
    bool       dev_failed;
    bool       async_io;
    bool       lr_attnres;
    bool       seqmoe_on;
    bool       has_spine_override;
    float      ced_theta;
    float      psr_tau;
    float      apro_tau;
    float      pcie_frac;
    char       route_detail[384];
    gguf_file  spine_gfs[KM_MAX_SPINE_SIDECARS];
    int        n_spine_gfs;

    int        n_ctx;
    int        n_batch;
    int        max_batch;
    int        n_threads;

    km_wt      tok_embd;
    km_wt      out_attn_res_norm;
    km_wt      out_attn_res_proj;
    km_wt      output_norm;
    km_wt      output;
    km_layer   layers[KIMI_MAX_LAYERS];

    // Embedded DSpark drafter
    bool            dspark_bound;
    km_wt           dsp_fc, dsp_hidden_norm, dsp_norm;
    km_wt           dsp_markov_w1, dsp_markov_w2;
    km_wt           dsp_conf_w, dsp_conf_b;
    km_dspark_layer dsp_layers[KIMI_MAX_DSPARK_LAYERS];
    int             dsp_kv_cap;
    float          *dsp_k_cache;       // [n_dspark_layers, dsp_kv_cap, kv_heads * head_dim]
    float          *dsp_v_cache;
    float          *dsp_aux_ring;      // [max_batch, n_dspark_aux * n_embd] from last target forward
    float          *dsp_pending_aux;   // [n_dspark_aux * n_embd] for next model_mtp_feed
    bool            dsp_has_pending;
    int             dsp_ctx_pos;       // target tokens committed into dsp_k/v_cache
    int             dsp_feed_pos;
    int32_t         dsp_last_tok;
    int32_t         dsp_cached_drafts[16];
    int             dsp_cached_n;
    int             dsp_cached_cursor;
    bool            dsp_block_full;    // true when current block proposed all B tokens without conf early-stop
    int             dsp_chain_next_pos;// next query position for chained multi-block DSpark drafting (W <= 16)
    int             dsp_round_total;   // total tokens drafted in current verify round (<= KIMI_MAX_VERIFY_ROWS - 1)
    float           dsp_cum_conf;      // cumulative ConfidenceHead acceptance probability across chained blocks
    float           dsp_bellman_E;     // cumulative expected committed tokens across current draft round
    float           dsp_bellman_C;     // cumulative normalized sweep cost across current draft round
    float           dsp_last_overlap;  // deterministic sentinel-router PSR+batch overlap of preceding draft
    int             dsp_n_sentinels;   // 0..4 cold-bearing sentinel MoE layers for cache-steered drafting
    int             dsp_sentinel_l[KM_DSP_MAX_SENTINELS];
    uint8_t         dsp_batch_seen[KM_DSP_MAX_SENTINELS][KIMI_MAX_EXPERTS];
    int             dsp_last_acc;      // deterministic accepted draft count from preceding verify round (-1 = none)
    int             dsp_block_cap;     // max drafted steps cached in dsp_block_logits (1..15)
    float          *dsp_block_logits;  // [dsp_block_cap, n_vocab] real base + Markov logits per drafted step
    float          *dsp_last_hidden;   // [n_embd]
    float          *dsp_work_buf;      // persistent [dsp_work_floats] work arena (eliminates per-draft calloc/free)
    size_t          dsp_work_floats;
    bool            dsp_work_pinned;
    bool            dsp_logits_pinned;
    bool            dsp_pending_pinned;

    // KDA recurrent state: [n_kda_blocks][H * D * D] + conv [n_kda_blocks][3 * 3 * H * D]
    size_t     kda_state_floats_per_layer; // H * D * D
    size_t     kda_conv_floats_per_layer;  // 3 * (K - 1) * H * D
    size_t     kda_replay_stride;          // 4 * (H * D) + H floats per token per KDA layer
    float     *kda_state_host;             // 3 full slots: 0=active, 1=verify snap, 2=durable prompt mark
    float     *kda_conv_host;
    float     *kda_replay_in;              // [KIMI_MAX_VERIFY_ROWS, n_kda_blocks, kda_replay_stride]
    int        kda_snap_pos;
    int        kda_mark_pos;
    int        kda_verify_rows;
    bool       kda_snap_valid;
    bool       kda_mark_valid;

    // Gated DSA Absorbed NoPE MLA KV cache + Indexer K cache on host (and mirrored on GPU when on_cuda)
    int        mla_kv_row_elems;           // kv_lora_rank + qk_rope_dim (576)
    f16_t     *mla_kv_host;                // [n_dsa_blocks, n_ctx, mla_kv_row_elems]
    f16_t     *idx_k_host;                 // [n_dsa_blocks, n_ctx, idx_dim]

    // GPU device handle & device arenas (KDA recurrence & DSA KV execute on host RAM)
    gpu_kimi  *gpu;
    uint64_t   dev_spine_arena;
    size_t     dev_spine_bytes;
    uint64_t   dev_spine_stage;            // single-HtoD staging slot for DDR5 spine projections during prefill
    size_t     dev_spine_stage_bytes;
    size_t     dev_scr_vec_bytes;          // exact byte capacity of each dev_x/y/tmp1/tmp2/tmp3 vector arena
    size_t     dev_exp_pairs_bytes;        // exact byte capacity of dev_exp_pairs (reused by GPU KDA/DSA in prefill)
    size_t     dev_zgath_bytes;            // exact byte capacity of each dev_z_gath[0..1]
    size_t     dev_stage_bytes;            // exact byte capacity of each dev_exp_stage[0..1] / dev_rans_stage[0..1]
    int        gpu_pair_ring_cap;          // dynamic pair output ring capacity (8192 on >=4 GiB GPU, else 2048)
    int        gpu_zgath_cap;              // gathered token input capacity per stage (2048)
    uint64_t   dev_x, dev_y, dev_tmp1, dev_tmp2, dev_tmp3, dev_blocks, dev_prefix, dev_logits;
    uint64_t   dev_exp_stage[2];           // PCIe Gen 5 x8 double-buffered staging slots for FreeToken q*
    uint64_t   dev_z_gath[2];              // per-stage [16, 8192] gathered input buffer for dual-stream overlap
    uint64_t   dev_exp_pairs;              // [256, 8192] canonical per-(expert,use) output vectors on GPU
    uint64_t   dev_shexp_buf;              // [16, 2*n_ff_shexp + 2*D] concurrent Shared-Expert GPU scratch
    uint64_t   dev_rans_stage[2];          // double-buffered compressed rANS capsule H2D staging slots
    uint64_t   dev_rans_err;               // 4-byte sticky device error flag for km_rans_decode_plane
    bool       rans_err_armed;             // true when dev_rans_err is zeroed on Stream 0 and awaiting check
    float     *pinned_z_gath[2];           // page-locked host gather buffers for non-blocking Stream 1 H2D
    bool       z_gath_is_pinned[2];
    float     *exp_pairs_host;             // [256, 8192] canonical CPU expert pair output buffer
    float     *gpu_pairs_host;             // [256, 8192] canonical GPU expert pair D2H destination
    bool       gpu_pairs_is_pinned;
    float     *pinned_mv_x;                // [dev_scr_vec_bytes] page-locked matvec input staging buffer
    bool       mv_x_is_pinned;
    float     *pinned_mv_y;                // [dev_scr_vec_bytes] page-locked matvec/FreeToken output buffer
    bool       mv_y_is_pinned;

    // DDR5 dynamic W-TinyLFU cache + O_DIRECT io_uring NVMe streamer (1 handle per GGUF shard w/ cold bundles)
    kimi_uring *uring;                     // first active cold-part uring handle (for telemetry)
    kimi_uring **urings;                   // [n_urings] indexed by cold_part_idx
    uint32_t    n_urings;
    int         lru_slots_per_layer;       // mean slots/layer (uniform when RUNNER_KIMI_LRU_EXPERTS set)
    int         lru_total_slots;           // exact sum of lru_layer_cap[0 .. n_moe_blocks - 1]
    int         lru_layer_off[KIMI_MAX_LAYERS];
    int         lru_layer_cap[KIMI_MAX_LAYERS];
    uint8_t    *lru_arena;                 // 4096-aligned [lru_total_slots * cold_bundle_stride]
    bool        lru_arena_pinned;
    km_lru_meta *lru_meta;                 // [lru_total_slots]
    float       *lru_freq;                 // [n_moe_blocks * KIMI_MAX_EXPERTS] decaying W-TinyLFU sketch
    char         workset_path[1024];       // optional persistent KMWS0001 working-set file
    uint64_t    lru_clock;
    int         uring_ring_cap;
    uint8_t    *uring_stage_buf;           // 4096-aligned [uring_ring_cap * cold_bundle_stride]
    bool        uring_stage_pinned;
    uint8_t    *rans_unpack_buf;           // 4096-aligned [uring_ring_cap * cold_bundle_stride] when cold_rans

    // PSR (arXiv:2610.34721) Deterministic History-Only Logical Cache R_l (3 full ring slots matching KDA!)
    int         psr_cap;
    int16_t    *psr_slots;                 // [KIMI_SPEC_RING_SLOTS, n_moe_blocks, KM_PSR_MAX_SLOTS]
    uint64_t   *psr_stamps;                // [KIMI_SPEC_RING_SLOTS, n_moe_blocks, KM_PSR_MAX_SLOTS]
    int16_t    *psr_replay_cidx;           // [KIMI_MAX_VERIFY_ROWS, n_moe_blocks, 17] ([0]=cnt, [1..16]=cidx)
    uint64_t    psr_clock[KIMI_SPEC_RING_SLOTS];
    uint64_t    psr_hits[KIMI_SPEC_RING_SLOTS];
    uint64_t    psr_total[KIMI_SPEC_RING_SLOTS];

    // SeqMoE (arXiv:2609.12978) Multi-Layer Lookahead Prefetch Ring (L -> L+2..L+4 across shards)
    uint8_t    *seqmoe_buf;                // 4096-aligned [KM_SEQMOE_SLOTS * cold_bundle_stride]
    bool        seqmoe_active;
    int         seqmoe_target_layer;
    uint32_t    seqmoe_part_idx;
    int         seqmoe_n;
    int         seqmoe_cidx[KM_SEQMOE_SLOTS];
    uint32_t    seqmoe_len[KM_SEQMOE_SLOTS];

    // Host activation & output buffers
    float      *logits_all;                // [logits_cap_rows, n_vocab] (lazily grown up to max_batch)
    int         logits_cap_rows;
    float      *scratch_host;
    size_t      scratch_floats;
    bool        scratch_pinned;
    float      *chunk_work_buf;            // persistent [chunk_work_floats] T<=16 microbatch activation arena
    size_t      chunk_work_floats;
    bool        chunk_work_pinned;

    kimi_runtime_stats stats;
    kimi_layer_probe_fn probe_fn;
    void               *probe_ud;
} km_rt;

static inline km_rt *km_of(model_t *m) {
    return m ? (km_rt *)m->kimi : NULL;
}
static inline const km_rt *km_cof(const model_t *m) {
    return m ? (const km_rt *)m->kimi : NULL;
}

static inline void km_cold_capsule_loc(const kimi_shape *s, int l, int cold_idx,
                                       uint64_t *rel_off_out, uint32_t *len_4k_bytes_out) {
    if (s->cold_rans && s->cold_offs_4k) {
        const uint32_t *loffs = &s->cold_offs_4k[(size_t)l * (size_t)(s->n_expert + 1)];
        uint32_t p0 = loffs[cold_idx];
        uint32_t p1 = loffs[cold_idx + 1];
        *rel_off_out      = (uint64_t)p0 * 4096ULL;
        *len_4k_bytes_out = (p1 > p0) ? ((p1 - p0) * 4096u) : 0u;
    } else {
        *rel_off_out      = (uint64_t)cold_idx * s->cold_bundle_stride;
        *len_4k_bytes_out = (uint32_t)s->cold_bundle_stride;
    }
}

static bool km_bind_wt(gguf_file *g, const char *name, km_wt *out) {
    memset(out, 0, sizeof(*out));
    const gguf_tensor *t = gguf_find_tensor(g, name);
    if (!t) return false;
    out->t      = t;
    out->host   = (const uint8_t *)t->data;
    out->type   = (int)t->type;
    out->nbytes = t->nbytes;
    return out->host != NULL;
}

static void km_try_override_wt(gguf_file *ov_g, const char *name, km_wt *w) {
    if (!ov_g || !w || !w->t) return;
    const gguf_tensor *ot = gguf_find_tensor(ov_g, name);
    if (!ot || !ot->data || ot->nbytes == 0 ||
        !ggml_type_supported(ot->type) || ot->type == T_Q1_0)
        return;
    if (ot->n_dims != w->t->n_dims || ot->ne[0] != w->t->ne[0] ||
        (ot->n_dims >= 2 && ot->ne[1] != w->t->ne[1]) ||
        (ot->n_dims == 1 && ot->type != w->t->type))
        return;
    const uint8_t *old_host = w->host;
    size_t old_bytes = (size_t)w->nbytes;
    w->t      = ot;
    w->host   = (const uint8_t *)ot->data;
    w->type   = (int)ot->type;
    w->nbytes = ot->nbytes;
    if (old_host && old_bytes >= 1048576u)
        plat_release_pages(old_host, old_bytes);
}

bool model_kimi_bind(model_t *m, const model_params *p) {
    char why[512] = "";
    km_rt *rt = (km_rt *)calloc(1, sizeof(*rt));
    if (!rt) return false;

    int req_ctx = (p && p->n_ctx > 0) ? p->n_ctx : 4096;
    if (kimi_validate_load(&m->gf, &rt->s, p, req_ctx, p && p->n_seq > 0 ? p->n_seq : 1,
                           why, sizeof(why)) != 0) {
        fprintf(stderr, "error: invalid kimi GGUF: %s\n", why);
        free(rt);
        return false;
    }

    gguf_file *g = &m->gf;
    bool ok = km_bind_wt(g, "token_embd.weight",  &rt->tok_embd) &&
              km_bind_wt(g, "output_norm.weight", &rt->output_norm) &&
              km_bind_wt(g, "output.weight",      &rt->output);
    if (ok && rt->s.attn_res_block_size > 0) {
        ok = km_bind_wt(g, "output_attn_res_norm.weight", &rt->out_attn_res_norm) &&
             km_bind_wt(g, "output_attn_res_proj.weight", &rt->out_attn_res_proj);
    }

    int kda_i = 0, dsa_i = 0, moe_i = 0;
    char nm[128];
    for (int l = 0; ok && l < rt->s.n_layers; l++) {
        km_layer *ly = &rt->layers[l];
        ly->mixer   = rt->s.block_mixer[l];
        ly->ffn     = rt->s.block_ffn[l];
        ly->kda_idx = (ly->mixer == 'K') ? kda_i++ : -1;
        ly->dsa_idx = (ly->mixer == 'D') ? dsa_i++ : -1;
        ly->moe_idx = (ly->ffn   == 'M') ? moe_i++ : -1;

        #define KM_REQ(fld, suf) do { \
            snprintf(nm, sizeof(nm), "blk.%d." suf, l); \
            if (!km_bind_wt(g, nm, &ly->fld)) ok = false; \
        } while (0)

        KM_REQ(attn_norm, "attn_norm.weight");
        KM_REQ(ffn_norm,  "ffn_norm.weight");
        if (rt->s.attn_res_block_size > 0) {
            KM_REQ(attn_res_norm, "attn_res_norm.weight");
            KM_REQ(attn_res_proj, "attn_res_proj.weight");
            KM_REQ(ffn_res_norm,  "ffn_res_norm.weight");
            KM_REQ(ffn_res_proj,  "ffn_res_proj.weight");
        }
        if (ly->mixer == 'K') {
            KM_REQ(kda_q,       "kda_q.weight");
            KM_REQ(kda_k,       "kda_k.weight");
            KM_REQ(kda_v,       "kda_v.weight");
            KM_REQ(kda_q_conv,  "kda_q_conv.weight");
            KM_REQ(kda_k_conv,  "kda_k_conv.weight");
            KM_REQ(kda_v_conv,  "kda_v_conv.weight");
            KM_REQ(kda_fa,      "kda_fa.weight");
            KM_REQ(kda_fb,      "kda_fb.weight");
            KM_REQ(kda_dt_bias, "kda_dt_bias.weight");
            KM_REQ(kda_a_log,   "kda_a_log.weight");
            KM_REQ(kda_b,       "kda_b.weight");
            KM_REQ(kda_g,       "kda_g.weight");
            KM_REQ(kda_o_norm,  "kda_o_norm.weight");
            KM_REQ(kda_o,       "kda_o.weight");
        } else {
            KM_REQ(attn_q_a,       "attn_q_a.weight");
            KM_REQ(attn_q_a_norm,  "attn_q_a_norm.weight");
            KM_REQ(attn_q_b,       "attn_q_b.weight");
            KM_REQ(attn_kv_a,      "attn_kv_a.weight");
            KM_REQ(attn_kv_a_norm, "attn_kv_a_norm.weight");
            KM_REQ(attn_kv_b,      "attn_kv_b.weight");
            KM_REQ(attn_output,    "attn_output.weight");
            if (rt->s.mla_use_output_gate)
                KM_REQ(attn_g, "attn_g.weight");
            if (rt->s.idx_heads > 0) {
                KM_REQ(idx_wq_b,     "idx_wq_b.weight");
                KM_REQ(idx_wk,       "idx_wk.weight");
                KM_REQ(idx_k_norm_w, "idx_k_norm.weight");
                KM_REQ(idx_k_norm_b, "idx_k_norm.bias");
                KM_REQ(idx_weights,  "idx_weights.weight");
            }
        }
        if (ly->ffn == 'D') {
            KM_REQ(ffn_gate, "ffn_gate.weight");
            KM_REQ(ffn_up,   "ffn_up.weight");
            KM_REQ(ffn_down, "ffn_down.weight");
        } else {
            KM_REQ(ffn_gate_inp, "ffn_gate_inp.weight");
            KM_REQ(exp_probs_b,  "exp_probs_b.bias");
            if (rt->s.n_ff_shexp > 0) {
                KM_REQ(ffn_gate_shexp, "ffn_gate_shexp.weight");
                KM_REQ(ffn_up_shexp,   "ffn_up_shexp.weight");
                KM_REQ(ffn_down_shexp, "ffn_down_shexp.weight");
            }
            if (rt->s.moe_latent > 0) {
                KM_REQ(ffn_latent_down, "ffn_latent_down.weight");
                KM_REQ(ffn_latent_up,   "ffn_latent_up.weight");
                if (rt->s.latent_use_norm)
                    KM_REQ(ffn_latent_norm, "ffn_latent_norm.weight");
            }
            if (rt->s.file_hot[l] > 0) {
                KM_REQ(exps_gate_up_hot, "ffn_gate_up_exps_hot.weight");
                KM_REQ(exps_down_hot,    "ffn_down_exps_hot.weight");
            }
            if ((int)rt->s.file_hot[l] < rt->s.n_expert) {
                KM_REQ(exps_cold_bundle, "ffn_exps_cold.bundle");
                if (ok) {
                    uint32_t nmap = gguf_map_count(g);
                    const uint8_t *cp = ly->exps_cold_bundle.host;
                    bool found_p = false;
                    for (uint32_t pi = 0; pi < nmap; pi++) {
                        size_t psz = 0;
                        const uint8_t *pbase = (const uint8_t *)gguf_map_part(g, pi, &psz);
                        if (pbase && cp >= pbase && cp < pbase + psz) {
                            ly->cold_part_idx = pi;
                            ly->cold_file_abs_off = (uint64_t)(cp - pbase);
                            found_p = true;
                            break;
                        }
                    }
                    if (!found_p) ok = false;
                }
            }
        }
        #undef KM_REQ
    }

    if (ok && p && p->mtp && (p->no_mtp || rt->s.n_dspark_layers <= 0)) {
        fprintf(stderr, "error: mtp: %s\n",
                p->no_mtp ? "cannot bind embedded DSpark drafter when --no-mtp is set"
                          : "the export declares no embedded DSpark drafter");
        ok = false;
    }
    if (ok && rt->s.n_dspark_layers > 0 && !(p && (p->no_mtp || p->train))) {
        ok = km_bind_wt(g, "dspark.fc.weight",          &rt->dsp_fc) &&
             km_bind_wt(g, "dspark.hidden_norm.weight", &rt->dsp_hidden_norm) &&
             km_bind_wt(g, "dspark.norm.weight",        &rt->dsp_norm) &&
             km_bind_wt(g, "dspark.markov_w1.weight",   &rt->dsp_markov_w1) &&
             km_bind_wt(g, "dspark.markov_w2.weight",   &rt->dsp_markov_w2);
        if (ok && rt->s.dspark_has_conf) {
            ok = km_bind_wt(g, "dspark.conf_proj.weight", &rt->dsp_conf_w) &&
                 km_bind_wt(g, "dspark.conf_proj.bias",   &rt->dsp_conf_b);
        }
        for (int dl = 0; ok && dl < rt->s.n_dspark_layers; dl++) {
            km_dspark_layer *dly = &rt->dsp_layers[dl];
            #define KM_DREQ(fld, suf) do { \
                snprintf(nm, sizeof(nm), "dspark.blk.%d." suf, dl); \
                if (!km_bind_wt(g, nm, &dly->fld)) ok = false; \
            } while (0)
            KM_DREQ(attn_norm,   "attn_norm.weight");
            KM_DREQ(attn_q,      "attn_q.weight");
            KM_DREQ(attn_k,      "attn_k.weight");
            KM_DREQ(attn_v,      "attn_v.weight");
            KM_DREQ(attn_q_norm, "attn_q_norm.weight");
            KM_DREQ(attn_k_norm, "attn_k_norm.weight");
            KM_DREQ(attn_output, "attn_output.weight");
            KM_DREQ(ffn_norm,    "ffn_norm.weight");
            KM_DREQ(ffn_gate,    "ffn_gate.weight");
            KM_DREQ(ffn_up,      "ffn_up.weight");
            KM_DREQ(ffn_down,    "ffn_down.weight");
            #undef KM_DREQ
        }
        if (ok) rt->dspark_bound = true;
    }

    if (!ok) {
        fprintf(stderr, "error: failed to bind required kimi tensors\n");
        free(rt);
        return false;
    }

    // Optional companion Zone-1 spine sidecar override (GPTQ asymmetric quants, Method B Head-Wise ASVD,
    // Method C SVDP shared-expert sparsity predictors, and ReMoE router locality overrides;
    // supports up to 4 semicolon-separated stacked sidecars applied left-to-right);
    // removed once `--spine-override` is promoted to a first-class CLI option.
    const char *eso = getenv("RUNNER_KIMI_SPINE_OVERRIDE");
    if (eso && *eso) {
        const char *cur = eso;
        while (*cur) {
            while (*cur == ';') cur++;
            if (!*cur) break;
            const char *end = cur;
            while (*end && *end != ';') end++;
            size_t plen = (size_t)(end - cur);
            if (rt->n_spine_gfs >= KM_MAX_SPINE_SIDECARS || plen == 0u || plen >= 4096u) {
                fprintf(stderr, "error: kimi: spine override list exceeds %d entries or path limit\n",
                        KM_MAX_SPINE_SIDECARS);
                for (int si = 0; si < rt->n_spine_gfs; si++) gguf_close(&rt->spine_gfs[si]);
                free(rt);
                return false;
            }
            char one_p[4096];
            memcpy(one_p, cur, plen);
            one_p[plen] = '\0';
            gguf_file *og = &rt->spine_gfs[rt->n_spine_gfs];
            if (!gguf_open(og, one_p)) {
                fprintf(stderr, "error: kimi: failed to open spine override '%s'\n", one_p);
                for (int si = 0; si < rt->n_spine_gfs; si++) gguf_close(&rt->spine_gfs[si]);
                free(rt);
                return false;
            }
            rt->n_spine_gfs++;
            rt->has_spine_override = true;
            if (kimi_apply_spine_override_ledger(g, og, &rt->s, why, sizeof(why)) != 0) {
                fprintf(stderr, "error: invalid kimi spine override '%s': %s\n", one_p, why);
                for (int si = 0; si < rt->n_spine_gfs; si++) gguf_close(&rt->spine_gfs[si]);
                free(rt);
                return false;
            }
            km_try_override_wt(og, "token_embd.weight",  &rt->tok_embd);
            km_try_override_wt(og, "output_norm.weight", &rt->output_norm);
            km_try_override_wt(og, "output.weight",      &rt->output);
            if (rt->s.attn_res_block_size > 0) {
                km_try_override_wt(og, "output_attn_res_norm.weight", &rt->out_attn_res_norm);
                km_try_override_wt(og, "output_attn_res_proj.weight", &rt->out_attn_res_proj);
            }
            char unm[128], vnm[128];
            for (int l = 0; l < rt->s.n_layers; l++) {
                km_layer *ly = &rt->layers[l];
                #define KM_OV(fld, suf) do { \
                    snprintf(nm, sizeof(nm), "blk.%d." suf, l); \
                    km_try_override_wt(og, nm, &ly->fld); \
                } while (0)
                KM_OV(attn_norm, "attn_norm.weight");
                KM_OV(ffn_norm,  "ffn_norm.weight");
                if (rt->s.attn_res_block_size > 0) {
                    KM_OV(attn_res_norm, "attn_res_norm.weight");
                    KM_OV(attn_res_proj, "attn_res_proj.weight");
                    KM_OV(ffn_res_norm,  "ffn_res_norm.weight");
                    KM_OV(ffn_res_proj,  "ffn_res_proj.weight");
                }
                if (ly->mixer == 'K') {
                    struct { const char *wname; km_wt *u; km_wt *v; int *r_out; } clr_asvd[3] = {
                        { "kda_q.weight", &ly->kda_q_asvd_u, &ly->kda_q_asvd_v, &ly->kda_q_asvd_r },
                        { "kda_k.weight", &ly->kda_k_asvd_u, &ly->kda_k_asvd_v, &ly->kda_k_asvd_r },
                        { "kda_g.weight", &ly->kda_g_asvd_u, &ly->kda_g_asvd_v, &ly->kda_g_asvd_r },
                    };
                    for (int ai = 0; ai < 3; ai++) {
                        snprintf(nm, sizeof(nm), "blk.%d.%s", l, clr_asvd[ai].wname);
                        if (gguf_find_tensor(og, nm) && *clr_asvd[ai].r_out > 0) {
                            *clr_asvd[ai].r_out = 0;
                            memset(clr_asvd[ai].u, 0, sizeof(km_wt));
                            memset(clr_asvd[ai].v, 0, sizeof(km_wt));
                        }
                    }
                    KM_OV(kda_q, "kda_q.weight");
                    KM_OV(kda_k, "kda_k.weight");
                    KM_OV(kda_v, "kda_v.weight");
                    KM_OV(kda_q_conv, "kda_q_conv.weight");
                    KM_OV(kda_k_conv, "kda_k_conv.weight");
                    KM_OV(kda_v_conv, "kda_v_conv.weight");
                    KM_OV(kda_fa, "kda_fa.weight");
                    KM_OV(kda_fb, "kda_fb.weight");
                    KM_OV(kda_dt_bias, "kda_dt_bias.weight");
                    KM_OV(kda_a_log, "kda_a_log.weight");
                    KM_OV(kda_b, "kda_b.weight");
                    KM_OV(kda_g, "kda_g.weight");
                    KM_OV(kda_o_norm, "kda_o_norm.weight");
                    KM_OV(kda_o, "kda_o.weight");

                    // Bind optional Head-Wise ASVD factor pairs [D -> H*r -> H*HD]
                    struct { const char *stem; km_wt *base; km_wt *u; km_wt *v; int *r_out; } asvds[3] = {
                        { "kda_q", &ly->kda_q, &ly->kda_q_asvd_u, &ly->kda_q_asvd_v, &ly->kda_q_asvd_r },
                        { "kda_k", &ly->kda_k, &ly->kda_k_asvd_u, &ly->kda_k_asvd_v, &ly->kda_k_asvd_r },
                        { "kda_g", &ly->kda_g, &ly->kda_g_asvd_u, &ly->kda_g_asvd_v, &ly->kda_g_asvd_r },
                    };
                    for (int ai = 0; ai < 3; ai++) {
                        snprintf(unm, sizeof(unm), "blk.%d.%s_asvd_u.weight", l, asvds[ai].stem);
                        snprintf(vnm, sizeof(vnm), "blk.%d.%s_asvd_v.weight", l, asvds[ai].stem);
                        if (gguf_find_tensor(og, unm) && gguf_find_tensor(og, vnm)) {
                            km_wt tmp_u = {0}, tmp_v = {0};
                            if (km_bind_wt(og, unm, &tmp_u) && km_bind_wt(og, vnm, &tmp_v)) {
                                *asvds[ai].u     = tmp_u;
                                *asvds[ai].v     = tmp_v;
                                *asvds[ai].r_out = (int)tmp_v.t->ne[0];
                                if (!(p && p->train) && asvds[ai].base->host && asvds[ai].base->nbytes >= 1048576u)
                                    plat_release_pages(asvds[ai].base->host, (size_t)asvds[ai].base->nbytes);
                            }
                        }
                    }
                } else {
                    KM_OV(attn_q_a,      "attn_q_a.weight");
                    KM_OV(attn_q_a_norm, "attn_q_a_norm.weight");
                    KM_OV(attn_q_b,      "attn_q_b.weight");
                    KM_OV(attn_kv_a,     "attn_kv_a.weight");
                    KM_OV(attn_kv_a_norm,"attn_kv_a_norm.weight");
                    KM_OV(attn_kv_b,     "attn_kv_b.weight");
                    KM_OV(attn_output,   "attn_output.weight");
                    if (rt->s.mla_use_output_gate) KM_OV(attn_g, "attn_g.weight");
                    if (rt->s.idx_heads > 0) {
                        KM_OV(idx_wq_b,     "idx_wq_b.weight");
                        KM_OV(idx_wk,       "idx_wk.weight");
                        KM_OV(idx_k_norm_w, "idx_k_norm.weight");
                        KM_OV(idx_k_norm_b, "idx_k_norm.bias");
                        KM_OV(idx_weights,  "idx_weights.weight");
                    }
                }
                if (ly->ffn == 'D') {
                    KM_OV(ffn_gate, "ffn_gate.weight");
                    KM_OV(ffn_up,   "ffn_up.weight");
                    KM_OV(ffn_down, "ffn_down.weight");
                } else {
                    KM_OV(ffn_gate_inp, "ffn_gate_inp.weight");
                    KM_OV(exp_probs_b,  "exp_probs_b.bias");
                    if (rt->s.n_ff_shexp > 0) {
                        char g_nm[128], u_nm[128], d_nm[128], tnm[128], col_nm[128];
                        snprintf(g_nm,   sizeof(g_nm),   "blk.%d.ffn_gate_shexp.weight", l);
                        snprintf(u_nm,   sizeof(u_nm),   "blk.%d.ffn_up_shexp.weight", l);
                        snprintf(d_nm,   sizeof(d_nm),   "blk.%d.ffn_down_shexp.weight", l);
                        snprintf(unm,    sizeof(unm),    "blk.%d.shexp_svdp_u.weight", l);
                        snprintf(vnm,    sizeof(vnm),    "blk.%d.shexp_svdp_v.weight", l);
                        snprintf(tnm,    sizeof(tnm),    "blk.%d.shexp_svdp_thr.weight", l);
                        snprintf(col_nm, sizeof(col_nm), "blk.%d.ffn_down_shexp_col.weight", l);
                        bool has_svdp_here = gguf_find_tensor(og, unm) || gguf_find_tensor(og, vnm) ||
                                             gguf_find_tensor(og, tnm) || gguf_find_tensor(og, col_nm);
                        if ((gguf_find_tensor(og, g_nm) || gguf_find_tensor(og, u_nm) ||
                             gguf_find_tensor(og, d_nm) || has_svdp_here) &&
                            ly->shexp_svdp_r > 0) {
                            ly->shexp_svdp_r = 0;
                            memset(&ly->shexp_svdp_u,       0, sizeof(km_wt));
                            memset(&ly->shexp_svdp_v,       0, sizeof(km_wt));
                            memset(&ly->shexp_svdp_thr,     0, sizeof(km_wt));
                            memset(&ly->ffn_down_shexp_col, 0, sizeof(km_wt));
                        }
                        KM_OV(ffn_gate_shexp, "ffn_gate_shexp.weight");
                        KM_OV(ffn_up_shexp,   "ffn_up_shexp.weight");
                        KM_OV(ffn_down_shexp, "ffn_down_shexp.weight");
                        if (has_svdp_here) {
                            km_wt tmp_su = {0}, tmp_sv = {0}, tmp_st = {0}, tmp_col = {0};
                            if (km_bind_wt(og, unm, &tmp_su) &&
                                km_bind_wt(og, vnm, &tmp_sv) &&
                                km_bind_wt(og, tnm, &tmp_st)) {
                                ly->shexp_svdp_u   = tmp_su;
                                ly->shexp_svdp_v   = tmp_sv;
                                ly->shexp_svdp_thr = tmp_st;
                                ly->shexp_svdp_r   = (int)tmp_su.t->ne[1];
                                if (km_bind_wt(og, col_nm, &tmp_col))
                                    ly->ffn_down_shexp_col = tmp_col;
                            }
                        }
                    }
                    if (rt->s.moe_latent > 0) {
                        KM_OV(ffn_latent_down, "ffn_latent_down.weight");
                        KM_OV(ffn_latent_up,   "ffn_latent_up.weight");
                        if (rt->s.latent_use_norm)
                            KM_OV(ffn_latent_norm, "ffn_latent_norm.weight");
                    }
                }
                #undef KM_OV
            }
            if (rt->dspark_bound) {
                km_try_override_wt(og, "dspark.norm.weight",      &rt->dsp_norm);
                km_try_override_wt(og, "dspark.conf_proj.weight", &rt->dsp_conf_w);
                km_try_override_wt(og, "dspark.conf_proj.bias",   &rt->dsp_conf_b);
            }
            cur = end;
        }
    }

    // Select up to 4 evenly spaced cold-bearing sentinel MoE layers for deterministic
    // PSR/batch cache-steered DSpark near-tie selection and Bellman overlap probing.
    {
        int cold_moe_l[KIMI_MAX_LAYERS];
        int n_cm = 0;
        for (int l = 0; l < rt->s.n_layers; l++) {
            const km_layer *ly = &rt->layers[l];
            if (ly->ffn == 'M' && ly->moe_idx >= 0 &&
                (rt->s.n_expert - (int)rt->s.file_hot[l]) > 0 &&
                ly->ffn_gate_inp.host && ly->ffn_norm.host && ly->exp_probs_b.host) {
                cold_moe_l[n_cm++] = l;
            }
        }
        rt->dsp_n_sentinels = 0;
        if (n_cm > 0) {
            int want_s = n_cm < KM_DSP_MAX_SENTINELS ? n_cm : KM_DSP_MAX_SENTINELS;
            for (int si = 0; si < want_s; si++) {
                int idx = (want_s == 1) ? 0 : (si * (n_cm - 1)) / (want_s - 1);
                rt->dsp_sentinel_l[rt->dsp_n_sentinels++] = cold_moe_l[idx];
            }
        }
    }

    rt->last_ok = true;
    m->kimi = rt;
    snprintf(m->arch, sizeof(m->arch), "kimi");
    m->ad = arch_find("kimi");
    m->n_layer = 0;
    m->mtp_layers = rt->s.n_dspark_layers;
    m->mtp_ready  = rt->dspark_bound;
    m->n_embd = rt->s.n_embd;
    m->n_head = rt->s.n_head > 0 ? rt->s.n_head : rt->s.kda_heads;
    m->n_head_kv = m->n_head;
    m->head_dim = rt->s.kda_head_dim > 0 ? rt->s.kda_head_dim : 128;
    m->n_ff = rt->s.n_ff_dense;
    m->n_vocab = rt->s.n_vocab;
    m->n_ctx_train = rt->s.n_ctx_train;
    m->n_expert = rt->s.n_expert;
    m->n_expert_used = rt->s.n_expert_used;
    return true;
}

// Pack a weight into GPU arena if budget allows
typedef struct {
    gpu_kimi *gpu;
    uint64_t  base;
    size_t    cur;
    size_t    cap;
    size_t    released_host_bytes;
    bool      upload;
    bool      ok;
} km_packer;

static inline bool km_gpu_supports_matvec(int wtype, int n_in) {
    if (n_in <= 0) return false;
    if (wtype == T_F32 || wtype == T_BF16) return true;
    if (wtype == T_Q8_0 || wtype == T_MXFP4 || wtype == KIMI_EXP_DUAL_E8) return (n_in & 31) == 0;
    if (wtype == T_Q3_K || wtype == T_Q4_K || wtype == T_Q5_K || wtype == T_Q6_K ||
        wtype == T_IQ3_XXS || wtype == T_IQ3_S || wtype == T_IQ2_S || wtype == T_IQ4_XS)
        return (n_in & 255) == 0;
    return false;
}

static bool km_try_pack_wt(km_packer *pk, km_wt *w) {
    if (!w || !w->t || w->nbytes == 0) return true;
    size_t off = (pk->cur + 255u) & ~(size_t)255u;
    if (off + (size_t)w->nbytes > pk->cap) return false;
    pk->cur = off + (size_t)w->nbytes;
    if (pk->upload) {
        w->dev = pk->base + (uint64_t)off;
        if (!gpu_kimi_htod(pk->gpu, w->dev, w->host, (size_t)w->nbytes)) {
            pk->ok = false;
            return false;
        }
        // Release clean host mmap page-cache pages for 2D projections now resident in
        // GPU VRAM so ~14.8 GiB is not duplicated in DDR5 or triggering MGLRU reclaim.
        if (w->t->n_dims == 2 && w->nbytes >= 1048576u &&
            km_gpu_supports_matvec(w->type, (int)w->t->ne[0])) {
            plat_release_pages(w->host, (size_t)w->nbytes);
            pk->released_host_bytes += (size_t)w->nbytes;
        }
    }
    return true;
}

// Horizontal tensor-granular VRAM packing:
// Never wastes VRAM on host-only embeddings (tok_embd = 1.16 GiB), CPU-absorbed
// attn_kv_b (248 MiB), or 1D norm/conv/bias vectors. Packs active km_matvec
// matrices in maximum-throughput priority order:
//   1. output.weight (shared by Kimi LM head & DSpark 7-token draft head)
//   2. Embedded 5L DSpark projections + Markov w2 + ConfidenceHead (~2.00 GiB)
//   3. All-layer LatentMoE router + down/up projections + hot routed experts
//   4. Shared Experts / Dense FFN across layers (executes on GPU concurrently with NVMe I/O!)
//   5. KDA & Gated DSA projection matrices across layers until VRAM arena is full.
static void km_pack_vram_horizontal(km_packer *pk, km_rt *rt, int *full_or_moe_layers_out) {
    const kimi_shape *s = &rt->s;
    (void)km_try_pack_wt(pk, &rt->output);

    if (rt->dspark_bound) {
        (void)km_try_pack_wt(pk, &rt->dsp_fc);
        (void)km_try_pack_wt(pk, &rt->dsp_markov_w2);
        if (s->dspark_has_conf)
            (void)km_try_pack_wt(pk, &rt->dsp_conf_w);
        for (int dl = 0; dl < s->n_dspark_layers; dl++) {
            km_dspark_layer *dly = &rt->dsp_layers[dl];
            (void)km_try_pack_wt(pk, &dly->attn_q);
            (void)km_try_pack_wt(pk, &dly->attn_k);
            (void)km_try_pack_wt(pk, &dly->attn_v);
            (void)km_try_pack_wt(pk, &dly->attn_output);
            (void)km_try_pack_wt(pk, &dly->ffn_gate);
            (void)km_try_pack_wt(pk, &dly->ffn_up);
            (void)km_try_pack_wt(pk, &dly->ffn_down);
        }
    }

    // Tier A: LatentMoE routers, latent bottleneck projections, and hot experts across all layers
    for (int l = 0; l < s->n_layers; l++) {
        km_layer *ly = &rt->layers[l];
        if (ly->ffn != 'M') continue;
        (void)km_try_pack_wt(pk, &ly->ffn_gate_inp);
        if (s->moe_latent > 0) {
            (void)km_try_pack_wt(pk, &ly->ffn_latent_down);
            (void)km_try_pack_wt(pk, &ly->ffn_latent_up);
        }
        if (s->eff_hot[l] > 0 && ly->exps_gate_up_hot.t && ly->exps_gate_up_hot.nbytes > 0) {
            (void)km_try_pack_wt(pk, &ly->exps_gate_up_hot);
            (void)km_try_pack_wt(pk, &ly->exps_down_hot);
        }
    }

    // Tier B: Shared Experts (and Dense Layer 0 FFN) so GPU computes Shared Experts during NVMe I/O
    int moe_vram_cnt = 0;
    for (int l = 0; l < s->n_layers; l++) {
        km_layer *ly = &rt->layers[l];
        bool ffn_ok = true;
        if (ly->ffn == 'D') {
            ffn_ok = km_try_pack_wt(pk, &ly->ffn_gate) &&
                     km_try_pack_wt(pk, &ly->ffn_up) &&
                     km_try_pack_wt(pk, &ly->ffn_down);
        } else if (s->n_ff_shexp > 0) {
            ffn_ok = km_try_pack_wt(pk, &ly->ffn_gate_shexp) &&
                     km_try_pack_wt(pk, &ly->ffn_up_shexp) &&
                     km_try_pack_wt(pk, &ly->ffn_down_shexp);
        }
        if (!pk->upload) ly->spine_on_gpu = ffn_ok;
        if (ffn_ok) moe_vram_cnt++;
    }

    // Tier C: Fill remaining GDDR7 budget with KDA and Gated DSA projection matrices
    for (int l = 0; l < s->n_layers; l++) {
        km_layer *ly = &rt->layers[l];
        if (ly->mixer == 'K') {
            (void)km_try_pack_wt(pk, ly->kda_q_asvd_r > 0 ? &ly->kda_q_asvd_u : &ly->kda_q);
            (void)km_try_pack_wt(pk, ly->kda_k_asvd_r > 0 ? &ly->kda_k_asvd_u : &ly->kda_k);
            (void)km_try_pack_wt(pk, &ly->kda_v);
            (void)km_try_pack_wt(pk, &ly->kda_fa);
            (void)km_try_pack_wt(pk, &ly->kda_fb);
            (void)km_try_pack_wt(pk, &ly->kda_b);
            (void)km_try_pack_wt(pk, ly->kda_g_asvd_r > 0 ? &ly->kda_g_asvd_u : &ly->kda_g);
            (void)km_try_pack_wt(pk, &ly->kda_o);
        } else {
            (void)km_try_pack_wt(pk, &ly->attn_q_a);
            (void)km_try_pack_wt(pk, &ly->attn_kv_a);
            (void)km_try_pack_wt(pk, &ly->attn_q_b);
            if (s->mla_use_output_gate) (void)km_try_pack_wt(pk, &ly->attn_g);
            (void)km_try_pack_wt(pk, &ly->attn_output);
            if (s->idx_heads > 0) {
                (void)km_try_pack_wt(pk, &ly->idx_wq_b);
                (void)km_try_pack_wt(pk, &ly->idx_wk);
                (void)km_try_pack_wt(pk, &ly->idx_weights);
            }
        }
    }
    if (full_or_moe_layers_out) *full_or_moe_layers_out = moe_vram_cnt;
}

static uint64_t g_kimi_test_avail_ram_override = 0ULL;
static bool     g_kimi_test_ram_samples_active = false;
static uint64_t g_kimi_test_ram_s_start = 0ULL;
static uint64_t g_kimi_test_ram_s_pre   = 0ULL;
static uint64_t g_kimi_test_ram_s_post  = 0ULL;

void model_kimi_set_avail_ram_for_test(uint64_t bytes) {
    g_kimi_test_avail_ram_override = bytes;
}

void model_kimi_set_avail_ram_samples_for_test(bool active, uint64_t avail_start,
                                               uint64_t avail_pre_up, uint64_t avail_post_up) {
    g_kimi_test_ram_samples_active = active;
    g_kimi_test_ram_s_start = avail_start;
    g_kimi_test_ram_s_pre   = avail_pre_up;
    g_kimi_test_ram_s_post  = avail_post_up;
}

uint64_t kimi_adjust_avail_ram_post_upload(uint64_t avail_start, uint64_t avail_pre_up,
                                           uint64_t avail_post_up, uint64_t host_alloc_so_far,
                                           uint64_t released_host_bytes) {
    if (avail_start == KIMI_RAM_BUDGET_UNKNOWN || avail_start == 0ULL)
        return avail_start;
    // Zero-valued pre/post readings indicate an unavailable OS MemAvailable probe and
    // must never be misinterpreted as real memory drops or rebounds.
    if (avail_pre_up == 0ULL && avail_post_up == 0ULL)
        return avail_start;

    uint64_t eff = avail_start;
    if (avail_pre_up > 0ULL) {
        // 1) Subtract any external MemAvailable drop between entry (avail_start) and pre-upload
        //    (avail_pre_up) that exceeds Runner's own persistent host buffer allocations so far.
        uint64_t expected_floor = (avail_start > host_alloc_so_far) ? (avail_start - host_alloc_so_far) : 0ULL;
        if (avail_pre_up < expected_floor) {
            uint64_t ext_drop = expected_floor - avail_pre_up;
            eff = (eff > ext_drop) ? (eff - ext_drop) : 0ULL;
        }
    }
    if (avail_pre_up > 0ULL && avail_post_up > 0ULL) {
        // 2) Apply upload delta: credit clean mmap rebound up to released_host_bytes, or subtract
        //    any further external drop observed during GPU upload.
        if (avail_post_up >= avail_pre_up) {
            uint64_t rebound = avail_post_up - avail_pre_up;
            if (rebound > released_host_bytes) rebound = released_host_bytes;
            if (eff <= UINT64_MAX - 1ULL - rebound) eff += rebound;
            else eff = UINT64_MAX - 1ULL;
        } else {
            uint64_t up_drop = avail_pre_up - avail_post_up;
            eff = (eff > up_drop) ? (eff - up_drop) : 0ULL;
        }
    }
    if (avail_post_up > 0ULL) {
        // 3) Never exceed actual post-upload live MemAvailable + Runner's already-allocated host buffers
        //    (which kimi_compute_fit_plan subtracts inside ram_fixed_total).
        uint64_t live_ceil = (avail_post_up <= UINT64_MAX - 1ULL - host_alloc_so_far)
                           ? (avail_post_up + host_alloc_so_far) : (UINT64_MAX - 1ULL);
        if (eff > live_ceil) eff = live_ceil;
    }
    if (eff == KIMI_RAM_BUDGET_UNKNOWN) eff = KIMI_RAM_BUDGET_UNKNOWN - 1ULL;
    return eff;
}

bool model_kimi_runtime(model_t *m, const model_params *p) {
    km_rt *rt = km_of(m);
    if (!rt) return false;
    uint64_t avail_ram_start = KIMI_RAM_BUDGET_UNKNOWN;
    if (g_kimi_test_ram_samples_active) {
        avail_ram_start = g_kimi_test_ram_s_start;
    } else if (g_kimi_test_avail_ram_override > 0ULL) {
        avail_ram_start = g_kimi_test_avail_ram_override;
    } else {
        uint64_t probed = plat_ram_available_bytes();
        if (probed > 0ULL) {
            avail_ram_start = probed;
        } else {
            uint64_t rtot = plat_ram_bytes();
            avail_ram_start = (rtot > 0ULL) ? (rtot * 85ULL / 100ULL) : KIMI_RAM_BUDGET_UNKNOWN;
        }
    }

    rt->n_ctx = (p && p->n_ctx > 0) ? p->n_ctx : 4096;
    if (rt->n_ctx > rt->s.n_ctx_train) rt->n_ctx = rt->s.n_ctx_train;
    rt->n_batch = (p && p->n_batch > 0) ? p->n_batch : 2048;
    if (rt->n_batch > rt->n_ctx) rt->n_batch = rt->n_ctx;
    rt->max_batch = rt->n_batch < 16 ? 16 : rt->n_batch;
    rt->n_threads = (p && p->n_threads > 0) ? p->n_threads : plat_default_thread_count();
    if (rt->n_threads < 1) rt->n_threads = 1;

    m->n_ctx = rt->n_ctx;
    m->n_batch = rt->n_batch;
    m->draft_conf_min = p ? p->draft_conf_min : 0.0f;
    rt->dsp_last_acc = -1;
    m->spec_batch = model_kimi_rollback_max_rows(m); // W <= 8 (1 + 7 DSpark drafts)
    if (!m->tp) {
        m->tp = tpool_create(rt->n_threads);
        if (!m->tp) return false;
    }

    // Experimental CED-MoE cold-tail deferral threshold; removed when folded into
    // a first-class CLI/request routing policy after real-checkpoint certification.
    const char *env_ced = getenv("RUNNER_KIMI_CED_THETA");
    rt->ced_theta = (env_ced && *env_ced) ? strtof(env_ced, NULL) : 0.0f;
    // Experimental PSR (arXiv:2610.34721) deterministic Logical-Cache steering bonus;
    // removed once unified MoE routing policy CLI flags land.
    const char *env_psr = getenv("RUNNER_KIMI_PSR_TAU");
    rt->psr_tau = (env_psr && *env_psr) ? strtof(env_psr, NULL) : 0.0f;
    if (rt->psr_tau < 0.0f || !fp_isfinite(rt->psr_tau)) rt->psr_tau = 0.0f;
    // Experimental APRO-MoE (arXiv:2612.16084) progressive Plane-0 base threshold on 2-plane Dual-E8 capsules;
    // removed once unified adaptive bit-plane CLI controls land.
    const char *env_apro = getenv("RUNNER_KIMI_APRO_TAU");
    rt->apro_tau = (env_apro && *env_apro) ? strtof(env_apro, NULL) : 0.0f;
    if (rt->apro_tau < 0.0f || !fp_isfinite(rt->apro_tau)) rt->apro_tau = 0.0f;
    // Experimental LR-AttnRes (arXiv:2607.09694v2) depth-wise r = D/8 tail-coordinate key norm slicing;
    // removed once folded into architecture config / CLI flags.
    const char *env_lrar = getenv("RUNNER_KIMI_LR_ATTNRES");
    rt->lr_attnres = (env_lrar && *env_lrar && strcmp(env_lrar, "0") != 0);
    // Experimental SeqMoE (arXiv:2609.12978) multi-layer cross-shard lookahead io_uring prefetching;
    // removed once unified `--moe-prefetch` covers ARCH_KIMI lookahead depth.
    const char *env_seqm = getenv("RUNNER_KIMI_SEQMOE");
    rt->seqmoe_on = (!env_seqm || !*env_seqm) ? true : (strcmp(env_seqm, "0") != 0);
    if (rt->ced_theta < 0.0f) rt->ced_theta = 0.0f;

    // Experimental async io_uring timing mode (marks replay UNVERIFIABLE); removed
    // when async cold-expert scheduling is controlled by a CLI flag.
    const char *env_async = getenv("RUNNER_KIMI_ASYNC_IO");
    rt->async_io = env_async && *env_async && strcmp(env_async, "0") != 0;

    // FreeToken optimal PCIe Gen 5 x8 (28.7 GB/s) vs Dual-Channel DDR5 (50+ GB/s) split: q* ~= 0.36
    rt->pcie_frac = (p && p->pcie_frac > 0.0f) ? p->pcie_frac : 0.36f;
    if (rt->pcie_frac > 1.0f) rt->pcie_frac = 1.0f;

    uint64_t host_alloc_so_far = 0ULL;
    // Allocate host KDA 3-slot recurrent + conv ring + compact 8-row input-replay buffer (+3.36 GiB freed!)
    if (rt->s.n_kda_blocks > 0) {
        rt->kda_state_floats_per_layer = (size_t)rt->s.kda_heads *
                                         (size_t)rt->s.kda_head_dim *
                                         (size_t)rt->s.kda_head_dim;
        int ck = rt->s.kda_conv_k > 1 ? (rt->s.kda_conv_k - 1) : 1;
        rt->kda_conv_floats_per_layer = 3u * (size_t)ck *
                                        (size_t)rt->s.kda_heads *
                                        (size_t)rt->s.kda_head_dim;
        rt->kda_replay_stride = 4u * (size_t)rt->s.kda_heads * (size_t)rt->s.kda_head_dim +
                                (size_t)rt->s.kda_heads;
        size_t tot_s = (size_t)KIMI_SPEC_RING_SLOTS * (size_t)rt->s.n_kda_blocks * rt->kda_state_floats_per_layer;
        size_t tot_c = (size_t)KIMI_SPEC_RING_SLOTS * (size_t)rt->s.n_kda_blocks * rt->kda_conv_floats_per_layer;
        size_t tot_r = (size_t)KIMI_MAX_VERIFY_ROWS * (size_t)rt->s.n_kda_blocks * rt->kda_replay_stride;
        rt->kda_state_host = (float *)calloc(tot_s, sizeof(float));
        rt->kda_conv_host  = (float *)calloc(tot_c, sizeof(float));
        rt->kda_replay_in  = (float *)calloc(tot_r, sizeof(float));
        if (!rt->kda_state_host || !rt->kda_conv_host || !rt->kda_replay_in) return false;
        host_alloc_so_far += ((uint64_t)tot_s + (uint64_t)tot_c + (uint64_t)tot_r) * sizeof(float);
    }

    // Allocate host Gated DSA Absorbed NoPE MLA KV + Indexer K caches
    if (rt->s.n_dsa_blocks > 0) {
        rt->mla_kv_row_elems = rt->s.kv_lora_rank + rt->s.qk_rope_dim;
        size_t kv_cnt = (size_t)rt->s.n_dsa_blocks * (size_t)rt->n_ctx * (size_t)rt->mla_kv_row_elems;
        rt->mla_kv_host = (f16_t *)calloc(kv_cnt, sizeof(f16_t));
        if (!rt->mla_kv_host) return false;
        host_alloc_so_far += (uint64_t)kv_cnt * sizeof(f16_t);
        if (rt->s.idx_heads > 0) {
            size_t ik_cnt = (size_t)rt->s.n_dsa_blocks * (size_t)rt->n_ctx * (size_t)rt->s.idx_dim;
            rt->idx_k_host = (f16_t *)calloc(ik_cnt, sizeof(f16_t));
            if (!rt->idx_k_host) return false;
            host_alloc_so_far += (uint64_t)ik_cnt * sizeof(f16_t);
        }
    }

    // Allocate DSpark context/query KV cache & buffers
    if (rt->dspark_bound) {
        rt->dsp_kv_cap = rt->s.dspark_swa + 32;
        if (rt->dsp_kv_cap > rt->n_ctx + 32) rt->dsp_kv_cap = rt->n_ctx + 32;
        size_t kv_elems = (size_t)rt->s.n_dspark_layers * (size_t)rt->dsp_kv_cap *
                          (size_t)rt->s.dspark_kv_heads * (size_t)rt->s.dspark_head_dim;
        rt->dsp_block_cap = rt->s.dspark_block_size > 0 ? rt->s.dspark_block_size : 7;
        if (rt->dsp_block_cap > 15) rt->dsp_block_cap = 15;
        rt->dsp_k_cache      = (float *)calloc(kv_elems, sizeof(float));
        rt->dsp_v_cache      = (float *)calloc(kv_elems, sizeof(float));
        rt->dsp_aux_ring     = (float *)calloc((size_t)rt->max_batch * (size_t)rt->s.n_dspark_aux *
                                               (size_t)rt->s.n_embd, sizeof(float));
        rt->dsp_pending_aux  = (float *)calloc((size_t)rt->s.n_dspark_aux * (size_t)rt->s.n_embd, sizeof(float));
        rt->dsp_block_logits = (float *)calloc((size_t)rt->dsp_block_cap * (size_t)rt->s.n_vocab, sizeof(float));
        rt->dsp_last_hidden  = (float *)calloc((size_t)rt->s.n_embd, sizeof(float));
        rt->dsp_work_floats  = kimi_dspark_work_floats(&rt->s, rt->dsp_block_cap);
        rt->dsp_work_buf     = rt->dsp_work_floats > 0
                             ? (float *)calloc(rt->dsp_work_floats, sizeof(float)) : NULL;
        if (!rt->dsp_k_cache || !rt->dsp_v_cache || !rt->dsp_aux_ring ||
            !rt->dsp_pending_aux || !rt->dsp_block_logits || !rt->dsp_last_hidden ||
            (rt->dsp_work_floats > 0 && !rt->dsp_work_buf))
            return false;
        host_alloc_so_far += (2ULL * (uint64_t)kv_elems +
                              (uint64_t)(rt->max_batch + 1) * (uint64_t)rt->s.n_dspark_aux * (uint64_t)rt->s.n_embd +
                              (uint64_t)rt->dsp_block_cap * (uint64_t)rt->s.n_vocab +
                              (uint64_t)rt->s.n_embd +
                              (uint64_t)rt->dsp_work_floats) * sizeof(float);
    }

    // Allocate output logits (eagerly 16 rows for decode/verify, lazily grown for --score) & host scratch
    rt->logits_cap_rows = 16;
    if (rt->logits_cap_rows > rt->max_batch) rt->logits_cap_rows = rt->max_batch;
    rt->logits_all = (float *)calloc((size_t)rt->logits_cap_rows * (size_t)rt->s.n_vocab, sizeof(float));
    m->logits = (float *)calloc((size_t)rt->s.n_vocab, sizeof(float));
    int max_dim = rt->s.n_embd;
    if (rt->s.n_ff_dense > max_dim) max_dim = rt->s.n_ff_dense;
    if (rt->s.kda_heads * rt->s.kda_head_dim > max_dim) max_dim = rt->s.kda_heads * rt->s.kda_head_dim;
    if (rt->s.n_head * (rt->s.qk_nope_dim + rt->s.v_head_dim) > max_dim)
        max_dim = rt->s.n_head * (rt->s.qk_nope_dim + rt->s.v_head_dim);
    if (2 * rt->s.n_ff_exp > max_dim) max_dim = 2 * rt->s.n_ff_exp;
    if (rt->s.n_ff_shexp > max_dim) max_dim = rt->s.n_ff_shexp;
    if (rt->s.n_expert > max_dim) max_dim = rt->s.n_expert;
    if (rt->s.idx_heads * rt->s.idx_dim > max_dim) max_dim = rt->s.idx_heads * rt->s.idx_dim;
    if (rt->dspark_bound && rt->s.dspark_ff > max_dim) max_dim = rt->s.dspark_ff;
    if (rt->dspark_bound && rt->s.n_dspark_aux * rt->s.n_embd > max_dim)
        max_dim = rt->s.n_dspark_aux * rt->s.n_embd;

    rt->scratch_floats = (size_t)16 * (size_t)max_dim * 16u + (size_t)rt->n_ctx * 16u + 65536u;
    rt->scratch_host = (float *)calloc(rt->scratch_floats, sizeof(float));
    rt->chunk_work_floats = kimi_chunk_work_floats(&rt->s);
    rt->chunk_work_buf = rt->chunk_work_floats > 0
                       ? (float *)calloc(rt->chunk_work_floats, sizeof(float)) : NULL;
    int exp_in_alloc = rt->s.moe_latent > 0 ? rt->s.moe_latent : rt->s.n_embd;
    if (exp_in_alloc < 64) exp_in_alloc = 64;
    rt->exp_pairs_host = (float *)calloc(256u * (size_t)exp_in_alloc, sizeof(float));
    if (!rt->logits_all || !m->logits || !rt->scratch_host ||
        (rt->chunk_work_floats > 0 && !rt->chunk_work_buf) || !rt->exp_pairs_host)
        return false;
    host_alloc_so_far += ((uint64_t)(rt->logits_cap_rows + 1) * (uint64_t)rt->s.n_vocab +
                          (uint64_t)rt->scratch_floats +
                          (uint64_t)rt->chunk_work_floats +
                          256ULL * (uint64_t)exp_in_alloc) * sizeof(float);

    // Open 4 KB-aligned O_DIRECT io_uring cold expert streamer when cold bundles exist
    bool has_cold_bundles = rt->s.n_moe_blocks > 0 && rt->s.cold_bundle_stride > 0 &&
                            (int)rt->s.file_hot[rt->s.n_layers - 1] < rt->s.n_expert;
    if (has_cold_bundles && m->path) {
        bool force_pread = false;
        // Diagnostic pread fallback switch; removed when io_uring and pread share
        // the unified cold-cache CLI selector.
        const char *ep = getenv("RUNNER_KIMI_FORCE_PREAD");
        if (ep && *ep && strcmp(ep, "0") != 0) force_pread = true;
        uint32_t nmap = gguf_map_count(&m->gf);
        if (nmap == 0) nmap = 1;
        rt->urings = (kimi_uring **)calloc((size_t)nmap, sizeof(kimi_uring *));
        if (!rt->urings) return false;
        rt->n_urings = nmap;
        for (int l = 0; l < rt->s.n_layers; l++) {
            if (rt->layers[l].ffn != 'M' || (int)rt->s.file_hot[l] >= rt->s.n_expert) continue;
            uint32_t pi = rt->layers[l].cold_part_idx;
            if (pi >= nmap || rt->urings[pi]) continue;
            const char *mapped_p = gguf_map_path(&m->gf, pi);
            const char *open_p   = (mapped_p && *mapped_p) ? mapped_p : m->path;
            rt->urings[pi] = kimi_uring_open(open_p, 256u, true, force_pread);
            if (!rt->urings[pi]) {
                fprintf(stderr, "error: kimi: failed to open O_DIRECT/io_uring stream on %s\n", open_p);
                return false;
            }
            if (!rt->uring) rt->uring = rt->urings[pi];
        }
        rt->uring_ring_cap = 128;
        rt->uring_stage_buf = (uint8_t *)kimi_alloc_aligned4k((size_t)rt->uring_ring_cap *
                                                              (size_t)rt->s.cold_bundle_stride);
        if (!rt->uring_stage_buf) return false;
        if (rt->s.cold_rans) {
            rt->rans_unpack_buf = (uint8_t *)kimi_alloc_aligned4k((size_t)rt->uring_ring_cap *
                                                                  (size_t)rt->s.cold_bundle_stride);
            if (!rt->rans_unpack_buf) return false;
        }
    }

    // Initialize sm_120 CUDA device tier BEFORE sizing DDR5 expert cache so exact DDR5 spine spillover is known!
    int vram_layers = 0;
    size_t vram_budget_used = 0;
    bool want_gpu = (!p || p->gpu_mode != GPU_OFF) && m->lora == NULL;
    if (want_gpu) {
        rt->gpu = gpu_kimi_open();
        if (rt->gpu) {
            size_t free_b = 0, tot_b = 0;
            if (!gpu_mem_info(&free_b, &tot_b)) free_b = 14ULL * 1024ULL * 1024ULL * 1024ULL;
            // Optional VRAM budget cap in MiB for Kimi tier simulation; removed once
            // `--reserve vram` governs ARCH_KIMI device placement directly.
            const char *evram = getenv("RUNNER_KIMI_VRAM_MIB");
            if (evram && *evram) {
                uint64_t cap_b = (uint64_t)strtoull(evram, NULL, 10) * 1024ULL * 1024ULL;
                if (cap_b < free_b) free_b = (size_t)cap_b;
            }
            vram_budget_used = free_b;

            rt->gpu_zgath_cap = 2048;
            rt->gpu_pair_ring_cap = (free_b >= 4ULL * 1024ULL * 1024ULL * 1024ULL) ? 8192 : 2048;
            size_t scr_vec = 16u * (size_t)max_dim * sizeof(float);
            size_t pairs_b = (size_t)rt->gpu_pair_ring_cap * (size_t)exp_in_alloc * sizeof(float);
            size_t zgath_b = (size_t)rt->gpu_zgath_cap * (size_t)exp_in_alloc * sizeof(float);
            rt->dev_scr_vec_bytes   = scr_vec;
            rt->dev_exp_pairs_bytes = pairs_b;
            rt->dev_zgath_bytes     = zgath_b;
            size_t shexp_b = 16u * (size_t)(2 * rt->s.n_ff_shexp + 2 * rt->s.n_embd + 64) * sizeof(float);
            size_t stage_b = rt->s.cold_bundle_stride > 0 ? (size_t)rt->s.cold_bundle_stride : 4096u;
            if (rt->s.max_hot_stage_bytes > (uint64_t)stage_b)
                stage_b = (size_t)rt->s.max_hot_stage_bytes;
            rt->dev_stage_bytes = stage_b;

            uint64_t plan_base_res = 0ULL, plan_stage_2d = 0ULL, plan_arena_b = 0ULL;
            bool dev_ok = kimi_plan_vram_horizontal(&rt->s, rt->dspark_bound, (uint64_t)free_b,
                                                    &plan_base_res, &plan_stage_2d, &plan_arena_b,
                                                    NULL, NULL, NULL, &vram_layers);
            rt->dev_spine_stage_bytes = (size_t)plan_stage_2d;
            size_t spine_cap = dev_ok ? (free_b - (size_t)(plan_base_res + plan_stage_2d)) : 0u;

            uint64_t avail_pre_up = 0ULL, avail_post_up = 0ULL, released_up = 0ULL;
            if (dev_ok) {
                km_packer dry = { .gpu = rt->gpu, .cap = spine_cap, .upload = false, .ok = true };
                km_pack_vram_horizontal(&dry, rt, &vram_layers);
                rt->dev_spine_bytes = (dry.cur + 255u) & ~(size_t)255u;
                if (rt->dev_spine_bytes > 0 &&
                    gpu_kimi_alloc(rt->gpu, &rt->dev_spine_arena, rt->dev_spine_bytes)) {
                    km_packer up = {
                        .gpu = rt->gpu, .base = rt->dev_spine_arena,
                        .cap = rt->dev_spine_bytes, .upload = true, .ok = true
                    };
                    avail_pre_up = g_kimi_test_ram_samples_active
                                 ? g_kimi_test_ram_s_pre
                                 : ((g_kimi_test_avail_ram_override == 0ULL) ? plat_ram_available_bytes() : 0ULL);
                    km_pack_vram_horizontal(&up, rt, NULL);
                    dev_ok = up.ok;
                    released_up = (uint64_t)up.released_host_bytes;
                    avail_post_up = !dev_ok ? 0ULL
                                  : (g_kimi_test_ram_samples_active
                                     ? g_kimi_test_ram_s_post
                                     : ((g_kimi_test_avail_ram_override == 0ULL) ? plat_ram_available_bytes() : 0ULL));
                } else {
                    dev_ok = false;
                }
            }

            if (dev_ok) {
                size_t blk_b = 16u * (size_t)(rt->s.n_attn_res_blocks + 2) *
                               (size_t)rt->s.n_embd * sizeof(float);
                dev_ok = gpu_kimi_alloc(rt->gpu, &rt->dev_x,      scr_vec) &&
                         gpu_kimi_alloc(rt->gpu, &rt->dev_y,      scr_vec) &&
                         gpu_kimi_alloc(rt->gpu, &rt->dev_tmp1,   scr_vec) &&
                         gpu_kimi_alloc(rt->gpu, &rt->dev_tmp2,   scr_vec) &&
                         gpu_kimi_alloc(rt->gpu, &rt->dev_tmp3,   scr_vec) &&
                         gpu_kimi_alloc(rt->gpu, &rt->dev_prefix, scr_vec) &&
                         gpu_kimi_alloc(rt->gpu, &rt->dev_blocks, blk_b) &&
                         gpu_kimi_alloc(rt->gpu, &rt->dev_logits,
                                        16u * (size_t)rt->s.n_vocab * sizeof(float)) &&
                         gpu_kimi_alloc(rt->gpu, &rt->dev_exp_stage[0], stage_b) &&
                         gpu_kimi_alloc(rt->gpu, &rt->dev_exp_stage[1], stage_b) &&
                         gpu_kimi_alloc(rt->gpu, &rt->dev_z_gath[0],    zgath_b) &&
                         gpu_kimi_alloc(rt->gpu, &rt->dev_z_gath[1],    zgath_b) &&
                         gpu_kimi_alloc(rt->gpu, &rt->dev_exp_pairs,    pairs_b) &&
                         gpu_kimi_alloc(rt->gpu, &rt->dev_shexp_buf,    shexp_b) &&
                         (rt->dev_spine_stage_bytes == 0u ||
                          gpu_kimi_alloc(rt->gpu, &rt->dev_spine_stage, rt->dev_spine_stage_bytes)) &&
                         (!rt->s.cold_rans ||
                          (gpu_kimi_alloc(rt->gpu, &rt->dev_rans_stage[0], stage_b) &&
                           gpu_kimi_alloc(rt->gpu, &rt->dev_rans_stage[1], stage_b) &&
                           gpu_kimi_alloc(rt->gpu, &rt->dev_rans_err, sizeof(int))));
                if (dev_ok) {
                    rt->pinned_z_gath[0] = (float *)gpu_kimi_host_alloc(rt->gpu, zgath_b, &rt->z_gath_is_pinned[0]);
                    rt->pinned_z_gath[1] = (float *)gpu_kimi_host_alloc(rt->gpu, zgath_b, &rt->z_gath_is_pinned[1]);
                    rt->gpu_pairs_host   = (float *)gpu_kimi_host_alloc(rt->gpu, pairs_b, &rt->gpu_pairs_is_pinned);
                    rt->pinned_mv_x      = (float *)gpu_kimi_host_alloc(rt->gpu, scr_vec, &rt->mv_x_is_pinned);
                    rt->pinned_mv_y      = (float *)gpu_kimi_host_alloc(rt->gpu, scr_vec, &rt->mv_y_is_pinned);
                    if (!rt->pinned_z_gath[0] || !rt->pinned_z_gath[1] || !rt->gpu_pairs_host ||
                        !rt->pinned_mv_x || !rt->pinned_mv_y)
                        dev_ok = false;
                }
            }

            if (dev_ok) {
                rt->on_cuda = true;
                if (g_kimi_test_ram_samples_active || g_kimi_test_avail_ram_override == 0ULL) {
                    uint64_t staging_so_far = (rt->uring_stage_buf ? (uint64_t)rt->uring_ring_cap * rt->s.cold_bundle_stride : 0ULL) +
                                              (rt->rans_unpack_buf ? (uint64_t)rt->uring_ring_cap * rt->s.cold_bundle_stride : 0ULL);
                    avail_ram_start = kimi_adjust_avail_ram_post_upload(
                        avail_ram_start, avail_pre_up, avail_post_up,
                        host_alloc_so_far + staging_so_far, released_up);
                }
                if (rt->uring_stage_buf && rt->uring_ring_cap > 0 && rt->s.cold_bundle_stride > 0) {
                    rt->uring_stage_pinned = gpu_kimi_host_register(
                        rt->gpu, rt->uring_stage_buf,
                        (size_t)rt->uring_ring_cap * (size_t)rt->s.cold_bundle_stride);
                }
                if (rt->scratch_host && rt->scratch_floats > 0 &&
                    rt->scratch_floats * sizeof(float) <= (512ULL << 20)) {
                    rt->scratch_pinned = gpu_kimi_host_register(
                        rt->gpu, rt->scratch_host, rt->scratch_floats * sizeof(float));
                }
                if (rt->chunk_work_buf && rt->chunk_work_floats > 0) {
                    rt->chunk_work_pinned = gpu_kimi_host_register(
                        rt->gpu, rt->chunk_work_buf, rt->chunk_work_floats * sizeof(float));
                }
                if (rt->dsp_work_buf && rt->dsp_work_floats > 0) {
                    rt->dsp_work_pinned = gpu_kimi_host_register(
                        rt->gpu, rt->dsp_work_buf, rt->dsp_work_floats * sizeof(float));
                }
                if (rt->dsp_block_logits && rt->dsp_block_cap > 0 && rt->s.n_vocab > 0) {
                    rt->dsp_logits_pinned = gpu_kimi_host_register(
                        rt->gpu, rt->dsp_block_logits,
                        (size_t)rt->dsp_block_cap * (size_t)rt->s.n_vocab * sizeof(float));
                }
                if (rt->dsp_pending_aux && rt->s.n_dspark_aux > 0 && rt->s.n_embd > 0) {
                    rt->dsp_pending_pinned = gpu_kimi_host_register(
                        rt->gpu, rt->dsp_pending_aux,
                        (size_t)rt->s.n_dspark_aux * (size_t)rt->s.n_embd * sizeof(float));
                }
            } else {
                vram_layers = 0;
                for (int l = 0; l < rt->s.n_layers; l++) rt->layers[l].spine_on_gpu = false;
                gpu_kimi_host_free(rt->gpu, rt->pinned_mv_y,      rt->mv_y_is_pinned);
                gpu_kimi_host_free(rt->gpu, rt->pinned_mv_x,      rt->mv_x_is_pinned);
                gpu_kimi_host_free(rt->gpu, rt->gpu_pairs_host,   rt->gpu_pairs_is_pinned);
                gpu_kimi_host_free(rt->gpu, rt->pinned_z_gath[1], rt->z_gath_is_pinned[1]);
                gpu_kimi_host_free(rt->gpu, rt->pinned_z_gath[0], rt->z_gath_is_pinned[0]);
                rt->pinned_mv_x = rt->pinned_mv_y = NULL;
                rt->gpu_pairs_host = NULL;
                rt->pinned_z_gath[0] = rt->pinned_z_gath[1] = NULL;
                gpu_kimi_free_ptr(rt->gpu, rt->dev_rans_err);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_rans_stage[1]);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_rans_stage[0]);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_spine_stage);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_shexp_buf);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_exp_pairs);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_z_gath[1]);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_z_gath[0]);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_exp_stage[1]);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_exp_stage[0]);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_logits);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_blocks);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_prefix);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_tmp3);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_tmp2);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_tmp1);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_y);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_x);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_spine_arena);
                gpu_kimi_close(rt->gpu);
                rt->gpu = NULL;
            }
        }
    }

    // Dynamic DDR5 W-TinyLFU expert cache (shared fixed_ram budget with kimi_compute_fit_plan,
    // unequal per-layer concentration caps, and optional KMWS0001 persistent working-set pre-warm!).
    if (has_cold_bundles && m->path) {
        rt->lru_freq = (float *)calloc((size_t)rt->s.n_moe_blocks * KIMI_MAX_EXPERTS, sizeof(float));
        bool ws_loaded = false;
        // Optional persistent expert working-set file ("Cost falls with use");
        // removed once `--moe-workset` is promoted to a unified CLI option.
        const char *ews = getenv("RUNNER_KIMI_WORKSET");
        if (ews && *ews) {
            size_t wlen = strlen(ews);
            if (wlen + 32u >= sizeof(rt->workset_path)) {
                fprintf(stderr, "error: kimi: RUNNER_KIMI_WORKSET path too long (%zu bytes)\n", wlen);
                return false;
            }
            memcpy(rt->workset_path, ews, wlen + 1u);
            FILE *wfp = plat_fopen(rt->workset_path, "rb");
            if (wfp) {
                uint8_t whdr[16];
                uint16_t wm = 0, we = 0;
                if (fread(whdr, 1, 16, wfp) == 16 && memcmp(whdr, "KMWS0001", 8) == 0) {
                    memcpy(&wm, whdr + 8, 2);
                    memcpy(&we, whdr + 10, 2);
                    if ((int)wm == rt->s.n_moe_blocks && we > 0 &&
                        (int)we <= KIMI_MAX_EXPERTS && rt->lru_freq) {
                        bool r_ok = true;
                        for (int mi = 0; mi < rt->s.n_moe_blocks; mi++) {
                            float *fm = rt->lru_freq + (size_t)mi * KIMI_MAX_EXPERTS;
                            if (fread(fm, sizeof(float), (size_t)we, wfp) != (size_t)we) {
                                r_ok = false; break;
                            }
                            for (int e = 0; e < (int)we; e++) {
                                float v = fm[e];
                                if (!fp_isfinite(v) || v < 0.0f) v = 0.0f;
                                else if (v > 1e6f) v = 1e6f;
                                fm[e] = 0.5f * v;
                            }
                        }
                        if (!r_ok) {
                            memset(rt->lru_freq, 0,
                                   (size_t)rt->s.n_moe_blocks * KIMI_MAX_EXPERTS * sizeof(float));
                        }
                        ws_loaded = r_ok;
                    }
                }
                fclose(wfp);
            }
        }

        // Dynamic DDR5 LRU cache (configurable via RUNNER_KIMI_LRU_EXPERTS; default auto-fit).
        // Removed once unified host expert cache sizing (`--moe-cache`) covers ARCH_KIMI.
        const char *elru = getenv("RUNNER_KIMI_LRU_EXPERTS");
        int n_cold_max = rt->s.n_expert - (int)rt->s.file_hot[rt->s.n_layers - 1];
        int tot_slots = 0;
        bool explicit_uniform = (elru && *elru);
        bool seqmoe_budget_ok = true;
        if (explicit_uniform) {
            int lru_pl = atoi(elru);
            if (lru_pl < 0) lru_pl = 0;
            if (lru_pl > n_cold_max) lru_pl = n_cold_max;
            tot_slots = lru_pl * rt->s.n_moe_blocks;
            seqmoe_budget_ok = (tot_slots > 0);
            for (int mi = 0; mi < rt->s.n_moe_blocks; mi++) {
                rt->lru_layer_cap[mi] = lru_pl;
                rt->lru_layer_off[mi] = mi * lru_pl;
            }
            rt->lru_slots_per_layer = lru_pl;
        } else {
            if (g_kimi_test_ram_samples_active && !rt->on_cuda) {
                uint64_t staging_so_far = (rt->uring_stage_buf ? (uint64_t)rt->uring_ring_cap * rt->s.cold_bundle_stride : 0ULL) +
                                          (rt->rans_unpack_buf ? (uint64_t)rt->uring_ring_cap * rt->s.cold_bundle_stride : 0ULL);
                avail_ram_start = kimi_adjust_avail_ram_post_upload(
                    avail_ram_start, g_kimi_test_ram_s_pre, g_kimi_test_ram_s_post,
                    host_alloc_so_far + staging_so_far, 0ULL);
            }
            kimi_fit_plan fplan;
            kimi_compute_fit_plan(&rt->s, rt->n_ctx, rt->n_batch, rt->n_threads, 1,
                                  rt->dspark_bound, rt->on_cuda,
                                  (uint64_t)vram_budget_used, avail_ram_start, &fplan);
            seqmoe_budget_ok = fplan.seqmoe_active;
            tot_slots = (int)(fplan.ram_exps_lru / rt->s.cold_bundle_stride);
            if (tot_slots < 0) tot_slots = 0;
            int max_tot = rt->s.n_moe_blocks * n_cold_max;
            if (tot_slots > max_tot) tot_slots = max_tot;

            // Allocate unequal per-layer capacities weighted by router concentration!
            double lw[KIMI_MAX_LAYERS];
            double wsum = 0.0;
            for (int l = 0; l < rt->s.n_layers; l++) {
                const km_layer *ly = &rt->layers[l];
                if (ly->ffn != 'M' || ly->moe_idx < 0) continue;
                int mi = ly->moe_idx;
                int n_cold_l = rt->s.n_expert - (int)rt->s.file_hot[l];
                double wt = 1.0;
                if (ws_loaded && rt->lru_freq) {
                    const float *fm = rt->lru_freq + (size_t)mi * KIMI_MAX_EXPERTS;
                    double fsum = 0.0;
                    for (int e = 0; e < n_cold_l; e++) fsum += (double)fm[e] + 1e-5;
                    double H = 0.0;
                    for (int e = 0; e < n_cold_l; e++) {
                        double pe = ((double)fm[e] + 1e-5) / fsum;
                        H -= pe * log(pe);
                    }
                    double ppl = exp(H);
                    if (ppl < 16.0) ppl = 16.0;
                    wt = 1.0 / sqrt(ppl);
                } else if (ly->exp_probs_b.host) {
                    const float *b = (const float *)ly->exp_probs_b.host;
                    int E = rt->s.n_expert;
                    double bm = 0.0, b2 = 0.0;
                    for (int e = 0; e < E; e++) bm += (double)b[e];
                    bm /= (double)(E > 0 ? E : 1);
                    for (int e = 0; e < E; e++) { double df = (double)b[e] - bm; b2 += df * df; }
                    double sd = sqrt(b2 / (double)(E > 0 ? E : 1));
                    wt = 1.0 + 3.0 * (sd < 0.25 ? sd * 4.0 : 1.0);
                }
                lw[mi] = wt;
                wsum += wt;
            }
            int assigned = 0;
            for (int mi = 0; mi < rt->s.n_moe_blocks; mi++) {
                int c = wsum > 0.0 ? (int)floor((double)tot_slots * lw[mi] / wsum) : 0;
                if (c > n_cold_max) c = n_cold_max;
                rt->lru_layer_cap[mi] = c;
                assigned += c;
            }
            while (assigned < tot_slots) {
                int best_m = -1;
                for (int mi = 0; mi < rt->s.n_moe_blocks; mi++) {
                    if (rt->lru_layer_cap[mi] < n_cold_max &&
                        (best_m < 0 || lw[mi] > lw[best_m]))
                        best_m = mi;
                }
                if (best_m < 0) break;
                rt->lru_layer_cap[best_m]++;
                lw[best_m] *= 0.985;
                assigned++;
            }
            int cur_off = 0;
            for (int mi = 0; mi < rt->s.n_moe_blocks; mi++) {
                rt->lru_layer_off[mi] = cur_off;
                cur_off += rt->lru_layer_cap[mi];
            }
            tot_slots = cur_off;
            rt->lru_slots_per_layer = rt->s.n_moe_blocks > 0 ? (tot_slots / rt->s.n_moe_blocks) : 0;
        }
        rt->lru_total_slots = tot_slots;

        if (tot_slots > 0) {
            size_t lru_bytes = (size_t)tot_slots * (size_t)rt->s.cold_bundle_stride;
            rt->lru_arena = (uint8_t *)kimi_alloc_aligned4k(lru_bytes);
            rt->lru_meta  = (km_lru_meta *)calloc((size_t)tot_slots, sizeof(km_lru_meta));
            if (!rt->lru_arena || !rt->lru_meta) {
                kimi_free_aligned4k(rt->lru_arena); rt->lru_arena = NULL;
                free(rt->lru_meta);                 rt->lru_meta  = NULL;
                rt->lru_slots_per_layer = 0;
                rt->lru_total_slots     = 0;
                memset(rt->lru_layer_cap, 0, sizeof(rt->lru_layer_cap));
            } else {
                for (int i = 0; i < tot_slots; i++) rt->lru_meta[i].cold_idx = -1;
                if (rt->on_cuda && lru_bytes <= 8ULL * 1024ULL * 1024ULL * 1024ULL)
                    rt->lru_arena_pinned = gpu_kimi_host_register(rt->gpu, rt->lru_arena, lru_bytes);

                // Sequential LBA-ordered O_DIRECT startup pre-warm from saved KMWS0001 working set
                // (supports both raw O_DIRECT direct-to-LRU DMA and 24-thread KMR1 rANS cold capsules!).
                if (ws_loaded && rt->lru_freq && (!rt->s.cold_rans || rt->uring_stage_buf)) {
                    size_t raw_tot_ws = (size_t)(rt->s.cold_w1_bytes + rt->s.cold_w3_bytes + rt->s.cold_w2_bytes);
                    int batch_cap_ws = (rt->s.cold_rans && rt->uring_ring_cap > 0 && rt->uring_ring_cap < 128)
                                     ? rt->uring_ring_cap : 128;
                    if (rt->s.cold_rans && m->tp) tpool_forward_begin(m->tp);
                    for (int l = 0; l < rt->s.n_layers; l++) {
                        km_layer *ly = &rt->layers[l];
                        if (ly->ffn != 'M' || ly->moe_idx < 0) continue;
                        int mi = ly->moe_idx;
                        int cap_m = rt->lru_layer_cap[mi];
                        int n_cold_l = rt->s.n_expert - (int)rt->s.file_hot[l];
                        kimi_uring *lur = (rt->urings && ly->cold_part_idx < rt->n_urings)
                                        ? rt->urings[ly->cold_part_idx] : rt->uring;
                        if (cap_m <= 0 || n_cold_l <= 0 || !lur) continue;
                        const float *fm = rt->lru_freq + (size_t)mi * KIMI_MAX_EXPERTS;

                        // Pick top-cap_m cold experts with positive working-set frequency
                        int top_c[KIMI_MAX_EXPERTS];
                        int n_warm = 0;
                        bool picked[KIMI_MAX_EXPERTS] = {false};
                        for (int s_i = 0; s_i < cap_m && s_i < n_cold_l; s_i++) {
                            int best_e = -1;
                            float best_f = 0.0f;
                            for (int e = 0; e < n_cold_l; e++) {
                                if (!picked[e] && fm[e] > best_f) { best_f = fm[e]; best_e = e; }
                            }
                            if (best_e < 0) break;
                            picked[best_e] = true;
                            top_c[n_warm++] = best_e;
                        }
                        // Sort ascending by cold_idx for sequential LBA reads (~8.0 GB/s!)
                        for (int a = 1; a < n_warm; a++) {
                            int kv = top_c[a], b = a - 1;
                            while (b >= 0 && top_c[b] > kv) { top_c[b + 1] = top_c[b]; b--; }
                            top_c[b + 1] = kv;
                        }
                        for (int w0 = 0; w0 < n_warm; w0 += batch_cap_ws) {
                            int wn = (n_warm - w0) < batch_cap_ws ? (n_warm - w0) : batch_cap_ws;
                            kimi_io_req preqs[128];
                            int req_slot_s[128];
                            int n_req = 0;
                            for (int k = 0; k < wn; k++) {
                                int cidx = top_c[w0 + k];
                                int slot_s = w0 + k;
                                if (rt->s.cold_rans) {
                                    uint64_t rel_off = 0ULL;
                                    uint32_t req_len = 0u;
                                    km_cold_capsule_loc(&rt->s, l, cidx, &rel_off, &req_len);
                                    if (req_len == 0u || req_len > rt->s.cold_bundle_stride) continue;
                                    preqs[n_req].offset   = ly->cold_file_abs_off + rel_off;
                                    preqs[n_req].dst      = rt->uring_stage_buf +
                                                            (size_t)n_req * (size_t)rt->s.cold_bundle_stride;
                                    preqs[n_req].len      = req_len;
                                    preqs[n_req].user_tag = (uint32_t)n_req;
                                    req_slot_s[n_req]     = slot_s;
                                    n_req++;
                                } else {
                                    preqs[n_req].offset   = ly->cold_file_abs_off +
                                                            (uint64_t)cidx * rt->s.cold_bundle_stride;
                                    preqs[n_req].dst      = rt->lru_arena +
                                                            ((size_t)rt->lru_layer_off[mi] + (size_t)slot_s) *
                                                            (size_t)rt->s.cold_bundle_stride;
                                    preqs[n_req].len      = (uint32_t)rt->s.cold_bundle_stride;
                                    preqs[n_req].user_tag = (uint32_t)n_req;
                                    req_slot_s[n_req]     = slot_s;
                                    n_req++;
                                }
                            }
                            if (n_req <= 0) continue;
                            int sub = kimi_uring_submit_reads(lur, preqs, n_req);
                            while (sub > 0 && kimi_uring_inflight(lur) > 0) {
                                kimi_io_cqe cqes[64];
                                int got = kimi_uring_harvest(lur, cqes, 64, 1);
                                if (got <= 0) break;
                                for (int ci = 0; ci < got; ci++) {
                                    uint32_t tag = cqes[ci].user_tag;
                                    if (tag >= (uint32_t)n_req ||
                                        cqes[ci].res != (int32_t)preqs[tag].len)
                                        continue;
                                    int ss = req_slot_s[tag];
                                    if (rt->s.cold_rans) {
                                        uint8_t *dst_lru = rt->lru_arena +
                                            ((size_t)rt->lru_layer_off[mi] + (size_t)ss) *
                                            (size_t)rt->s.cold_bundle_stride;
                                        if (!km_rans_decode_capsule_cpu_ex(
                                                (const uint8_t *)preqs[tag].dst,
                                                (size_t)preqs[tag].len, raw_tot_ws,
                                                false, dst_lru, m->tp))
                                            continue;
                                    }
                                    km_lru_meta *ms = &rt->lru_meta[rt->lru_layer_off[mi] + ss];
                                    ms->cold_idx   = top_c[ss];
                                    ms->last_stamp = ++rt->lru_clock;
                                }
                            }
                            if (kimi_uring_inflight(lur) > 0) {
                                kimi_uring_close(lur);
                                if (rt->urings && ly->cold_part_idx < rt->n_urings)
                                    rt->urings[ly->cold_part_idx] = NULL;
                                if (rt->uring == lur) rt->uring = NULL;
                                break;
                            }
                        }
                    }
                    if (rt->s.cold_rans && m->tp) tpool_forward_end(m->tp);
                }
            }
        }

        // Initialize PSR (arXiv:2610.34721) Deterministic Logical Cache R_l + SeqMoE lookahead ring!
        // Fixed architectural logical window independent of physical LRU / available RAM so
        // PSR & APRO decisions stay 0-ULP invariant across LRU sizes and --record/--verify runs.
        if (rt->s.n_moe_blocks > 0) {
            int pcap = rt->s.n_expert_used > 0 ? rt->s.n_expert_used : 16;
            if (pcap > KM_PSR_MAX_SLOTS) pcap = KM_PSR_MAX_SLOTS;
            if (pcap < 4) pcap = 4;
            rt->psr_cap = pcap;
            size_t psr_n = (size_t)KIMI_SPEC_RING_SLOTS * (size_t)rt->s.n_moe_blocks * KM_PSR_MAX_SLOTS;
            rt->psr_slots  = (int16_t *)malloc(psr_n * sizeof(int16_t));
            rt->psr_stamps = (uint64_t *)calloc(psr_n, sizeof(uint64_t));
            rt->psr_replay_cidx = (int16_t *)calloc((size_t)KIMI_MAX_VERIFY_ROWS *
                                                    (size_t)rt->s.n_moe_blocks * 17u, sizeof(int16_t));
            if (!rt->psr_slots || !rt->psr_stamps || !rt->psr_replay_cidx) return false;
            for (size_t i = 0; i < psr_n; i++) rt->psr_slots[i] = -1;
        }
        if (rt->seqmoe_on && seqmoe_budget_ok && rt->urings && rt->n_urings > 1 &&
            !rt->async_io && rt->lru_total_slots > 0 &&
            rt->s.cold_bundle_stride > 0) {
            rt->seqmoe_buf = (uint8_t *)kimi_alloc_aligned4k((size_t)KM_SEQMOE_SLOTS *
                                                             (size_t)rt->s.cold_bundle_stride);
        }
    }

    int max_stripe_lanes = 1;
    if (rt->urings) {
        for (uint32_t pi = 0; pi < rt->n_urings; pi++) {
            int ln = kimi_uring_lanes(rt->urings[pi]);
            if (ln > max_stripe_lanes) max_stripe_lanes = ln;
        }
    }
    char stripe_tag[24] = "";
    if (max_stripe_lanes > 1)
        snprintf(stripe_tag, sizeof(stripe_tag), ",stripe=%dx", max_stripe_lanes);

    bool has_sm120_tc = rt->on_cuda &&
                        gpu_kimi_has_kernel(rt->gpu, GPU_KIMI_K_SM120_GEMM_MXF8F6F4);
    snprintf(rt->route_detail, sizeof(rt->route_detail),
             "kimi_3tier=%s,spine_vram=%d/%d,ddr5_lru=%d/%d,io=%s(%s%s),freetoken_q=%.2f,ced=%.3f%s%s%s%s",
             rt->on_cuda ? "cuda+ddr5+nvme" : "cpu+nvme",
             vram_layers, rt->s.n_layers,
             rt->lru_slots_per_layer, rt->s.n_expert,
             rt->uring ? kimi_uring_backend(rt->uring) : "mmap",
             (rt->uring && kimi_uring_is_direct(rt->uring)) ? "O_DIRECT" : "buffered",
             stripe_tag,
             rt->pcie_frac, rt->ced_theta,
             rt->dspark_bound ? ",dspark=on" : "",
             rt->s.cold_rans ? ",rans=on" : "",
             has_sm120_tc ? ",sm120_tc=on" : "",
             rt->has_spine_override ? ",spine_override=on" : "");
    if (rt->psr_tau > 0.0f) {
        size_t rl = strlen(rt->route_detail);
        if (rl + 24 < sizeof(rt->route_detail))
            snprintf(rt->route_detail + rl, sizeof(rt->route_detail) - rl, ",psr=%.3f", rt->psr_tau);
    }
    if (rt->apro_tau > 0.0f) {
        size_t rl = strlen(rt->route_detail);
        if (rl + 24 < sizeof(rt->route_detail))
            snprintf(rt->route_detail + rl, sizeof(rt->route_detail) - rl, ",apro=%.3f", rt->apro_tau);
    }
    if (rt->async_io) {
        size_t rl = strlen(rt->route_detail);
        if (rl + 24 < sizeof(rt->route_detail))
            snprintf(rt->route_detail + rl, sizeof(rt->route_detail) - rl, ",UNVERIFIABLE_ASYNC_IO");
    }

    // Trigger sequential kernel NVMe readahead on DDR5-resident spine spillover (w->dev == 0)
    // in Zone 1 file order (~2.6s @ 8 GB/s vs ~28.6s of synchronous demand page faults!)
    if (plat_willneed_available() &&
        plat_ram_available_bytes() >= 16ULL * 1024ULL * 1024ULL * 1024ULL) {
        bool keep_train_base = (p && p->train);
        for (int l = 0; l < rt->s.n_layers; l++) {
            const km_layer *ly = &rt->layers[l];
            const km_wt *sp_w[] = {
                (ly->kda_q_asvd_r > 0 && !keep_train_base) ? NULL : &ly->kda_q,
                (ly->kda_k_asvd_r > 0 && !keep_train_base) ? NULL : &ly->kda_k,
                &ly->kda_v, &ly->kda_fa, &ly->kda_fb,
                &ly->kda_b,
                (ly->kda_g_asvd_r > 0 && !keep_train_base) ? NULL : &ly->kda_g,
                &ly->kda_o,
                &ly->kda_q_asvd_u, &ly->kda_q_asvd_v,
                &ly->kda_k_asvd_u, &ly->kda_k_asvd_v,
                &ly->kda_g_asvd_u, &ly->kda_g_asvd_v,
                &ly->attn_q_a, &ly->attn_kv_a, &ly->attn_q_b, &ly->attn_kv_b,
                &ly->attn_g, &ly->attn_output,
                &ly->idx_wq_b, &ly->idx_wk, &ly->idx_weights,
                &ly->ffn_gate, &ly->ffn_up, &ly->ffn_down,
                &ly->ffn_gate_inp, &ly->ffn_latent_down, &ly->ffn_latent_up,
                &ly->ffn_gate_shexp, &ly->ffn_up_shexp,
                (ly->shexp_svdp_r > 0 && ly->ffn_down_shexp_col.host && !keep_train_base) ? NULL : &ly->ffn_down_shexp,
                &ly->ffn_down_shexp_col, &ly->shexp_svdp_u, &ly->shexp_svdp_v
            };
            for (size_t wi = 0; wi < sizeof(sp_w) / sizeof(sp_w[0]); wi++) {
                const km_wt *w = sp_w[wi];
                if (w && w->t && w->host && w->dev == 0 && w->nbytes >= 65536u)
                    plat_willneed(w->host, (size_t)w->nbytes);
            }
        }
    }
    return true;
}

void model_kimi_free(model_t *m) {
    km_rt *rt = km_of(m);
    if (!rt) return;
    if (rt->workset_path[0] && rt->lru_freq && rt->s.n_moe_blocks > 0) {
        char tmp_p[1088];
        bool made = false;
        FILE *wfp = plat_fopen_partial(rt->workset_path, "tmp", tmp_p, sizeof(tmp_p), &made);
        if (wfp) {
            uint8_t whdr[16] = { 'K', 'M', 'W', 'S', '0', '0', '0', '1', 0, 0, 0, 0, 0, 0, 0, 0 };
            uint16_t wm = (uint16_t)rt->s.n_moe_blocks;
            uint16_t we = (uint16_t)KIMI_MAX_EXPERTS;
            memcpy(whdr + 8,  &wm, 2);
            memcpy(whdr + 10, &we, 2);
            size_t n_fl = (size_t)rt->s.n_moe_blocks * KIMI_MAX_EXPERTS;
            bool w_ok = fwrite(whdr, 1, 16, wfp) == 16 &&
                        fwrite(rt->lru_freq, sizeof(float), n_fl, wfp) == n_fl &&
                        fflush(wfp) == 0 && !ferror(wfp);
            if (fclose(wfp) != 0) w_ok = false;
            if (!w_ok || !plat_replace_file(tmp_p, rt->workset_path)) {
                if (made) (void)plat_remove(tmp_p);
            }
        }
    }
    if (rt->gpu) {
        if (rt->dsp_pending_pinned) gpu_kimi_host_unregister(rt->gpu, rt->dsp_pending_aux);
        if (rt->dsp_logits_pinned)  gpu_kimi_host_unregister(rt->gpu, rt->dsp_block_logits);
        if (rt->dsp_work_pinned)    gpu_kimi_host_unregister(rt->gpu, rt->dsp_work_buf);
        if (rt->chunk_work_pinned)  gpu_kimi_host_unregister(rt->gpu, rt->chunk_work_buf);
        if (rt->scratch_pinned)     gpu_kimi_host_unregister(rt->gpu, rt->scratch_host);
        if (rt->uring_stage_pinned) gpu_kimi_host_unregister(rt->gpu, rt->uring_stage_buf);
        if (rt->lru_arena_pinned)   gpu_kimi_host_unregister(rt->gpu, rt->lru_arena);
        gpu_kimi_host_free(rt->gpu, rt->pinned_mv_y,      rt->mv_y_is_pinned);
        gpu_kimi_host_free(rt->gpu, rt->pinned_mv_x,      rt->mv_x_is_pinned);
        gpu_kimi_host_free(rt->gpu, rt->gpu_pairs_host,   rt->gpu_pairs_is_pinned);
        gpu_kimi_host_free(rt->gpu, rt->pinned_z_gath[1], rt->z_gath_is_pinned[1]);
        gpu_kimi_host_free(rt->gpu, rt->pinned_z_gath[0], rt->z_gath_is_pinned[0]);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_rans_err);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_rans_stage[1]);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_rans_stage[0]);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_spine_stage);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_shexp_buf);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_exp_pairs);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_z_gath[1]);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_z_gath[0]);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_exp_stage[0]);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_exp_stage[1]);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_logits);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_blocks);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_prefix);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_tmp3);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_tmp2);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_tmp1);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_y);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_x);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_spine_arena);
        gpu_kimi_close(rt->gpu);
    }
    if (rt->urings) {
        if (rt->seqmoe_active && rt->seqmoe_part_idx < rt->n_urings &&
            rt->urings[rt->seqmoe_part_idx]) {
            kimi_uring *sur = rt->urings[rt->seqmoe_part_idx];
            while (kimi_uring_inflight(sur) > 0) {
                kimi_io_cqe drain[16];
                int inf = kimi_uring_inflight(sur);
                int want = inf < 16 ? inf : 16;
                if (kimi_uring_harvest(sur, drain, want, want) <= 0) break;
            }
            rt->seqmoe_active = false;
        }
        for (uint32_t pi = 0; pi < rt->n_urings; pi++) {
            if (rt->urings[pi]) kimi_uring_close(rt->urings[pi]);
        }
        free(rt->urings);
    }
    for (int si = 0; si < rt->n_spine_gfs; si++) gguf_close(&rt->spine_gfs[si]);
    kimi_free_aligned4k(rt->seqmoe_buf);
    kimi_free_aligned4k(rt->rans_unpack_buf);
    kimi_free_aligned4k(rt->uring_stage_buf);
    kimi_free_aligned4k(rt->lru_arena);
    free(rt->psr_replay_cidx);
    free(rt->psr_stamps);
    free(rt->psr_slots);
    free(rt->lru_meta);
    free(rt->lru_freq);
    free(rt->kda_replay_in);
    free(rt->kda_state_host);
    free(rt->kda_conv_host);
    free(rt->mla_kv_host);
    free(rt->idx_k_host);
    free(rt->dsp_k_cache);
    free(rt->dsp_v_cache);
    free(rt->dsp_aux_ring);
    free(rt->dsp_pending_aux);
    free(rt->dsp_block_logits);
    free(rt->dsp_last_hidden);
    free(rt->dsp_work_buf);
    free(rt->exp_pairs_host);
    free(rt->logits_all);
    free(rt->chunk_work_buf);
    free(rt->scratch_host);
    free(rt);
    m->kimi = NULL;
}

// -----------------------------------------------------------------------------
// Host parallel & GPU sm_120 matrix-vector / batch-vector execution
// -----------------------------------------------------------------------------
typedef struct {
    const uint8_t *w_host;
    int            wtype;
    const float   *x;
    int            x_stride;
    float         *y;
    int            y_stride;
    int            n_in;
    int            n_out;
    int            T;
    float          beta_dst;
} km_mv_job;

static void km_mv_host_worker(void *arg, int r0, int r1) {
    const km_mv_job *j = (const km_mv_job *)arg;
    if (r0 >= r1) return;
    size_t row_b = ggml_row_size(j->wtype, (int64_t)j->n_in);
    const float *xs[VEC_DOT_MULTI_MAX];
    for (int r = r0; r < r1; r++) {
        const uint8_t *wr = j->w_host + (size_t)r * row_b;
        for (int t0 = 0; t0 < j->T; t0 += VEC_DOT_MULTI_MAX) {
            int nc = j->T - t0;
            if (nc > VEC_DOT_MULTI_MAX) nc = VEC_DOT_MULTI_MAX;
            for (int c = 0; c < nc; c++) xs[c] = j->x + (size_t)(t0 + c) * (size_t)j->x_stride;
            float out_c[VEC_DOT_MULTI_MAX];
            if (nc == 1) {
                out_c[0] = vec_dot(j->wtype, wr, xs[0], j->n_in);
            } else {
                vec_dot_multi(j->wtype, wr, xs, nc, j->n_in, out_c);
            }
            for (int c = 0; c < nc; c++) {
                float *dst = &j->y[(size_t)(t0 + c) * (size_t)j->y_stride + (size_t)r];
                *dst = (j->beta_dst != 0.0f) ? (j->beta_dst * (*dst) + out_c[c]) : out_c[c];
            }
        }
    }
}

static bool km_launch_dev_gemm(km_rt *rt, uint64_t w_dev, int wtype,
                               uint64_t x_dev, int xs,
                               uint64_t y_dev, int ys,
                               int n_in, int n_out, int T, float beta_dst) {
    if (T <= 0 || n_in <= 0 || n_out <= 0) return true;
    if (T >= 8 && ((n_in & 31) == 0) &&
        gpu_kimi_has_kernel(rt->gpu, GPU_KIMI_K_SM120_GEMM_MXF8F6F4)) {
        void *args[] = { &w_dev, &wtype, &x_dev, &xs, &y_dev, &ys, &n_in, &n_out, &T, &beta_dst };
        unsigned gx = ((unsigned)n_out + 31u) / 32u;
        unsigned gy = ((unsigned)T + 63u) / 64u;
        return gpu_kimi_launch(rt->gpu, GPU_KIMI_K_SM120_GEMM_MXF8F6F4,
                               gx, gy, 1u, 128u, 1u, 1u, 0u, 0, args);
    }
    unsigned gx = ((unsigned)n_out + 3u) / 4u;
    for (int sub = 0; sub < T; sub += 16) {
        int c = (T - sub) < 16 ? (T - sub) : 16;
        uint64_t xd = x_dev + (uint64_t)((size_t)sub * (size_t)xs * sizeof(float));
        uint64_t yd = y_dev + (uint64_t)((size_t)sub * (size_t)ys * sizeof(float));
        void *args[] = { &w_dev, &wtype, &xd, &xs, &yd, &ys, &n_in, &n_out, &c, &beta_dst };
        if (!gpu_kimi_launch(rt->gpu, GPU_KIMI_K_MATVEC_UNIVERSAL,
                             gx, 1u, 1u, 128u, 1u, 1u, 0u, 0, args))
            return false;
    }
    return true;
}

static inline bool km_ptr_in_range(const void *ptr, size_t nbytes,
                                   const void *base, size_t cap_bytes) {
    if (!ptr || !base || cap_bytes == 0u || nbytes > cap_bytes) return false;
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t b = (uintptr_t)base;
    return p >= b && (p - b) <= (cap_bytes - nbytes);
}

static inline bool km_is_pinned_host_range(const km_rt *rt, const void *ptr, size_t nbytes) {
    if (!rt || !ptr || nbytes == 0u) return false;
    if (rt->scratch_pinned &&
        km_ptr_in_range(ptr, nbytes, rt->scratch_host, rt->scratch_floats * sizeof(float)))
        return true;
    if (rt->chunk_work_pinned &&
        km_ptr_in_range(ptr, nbytes, rt->chunk_work_buf, rt->chunk_work_floats * sizeof(float)))
        return true;
    if (rt->dsp_work_pinned &&
        km_ptr_in_range(ptr, nbytes, rt->dsp_work_buf, rt->dsp_work_floats * sizeof(float)))
        return true;
    if (rt->dsp_logits_pinned &&
        km_ptr_in_range(ptr, nbytes, rt->dsp_block_logits,
                        (size_t)rt->dsp_block_cap * (size_t)rt->s.n_vocab * sizeof(float)))
        return true;
    if (rt->dsp_pending_pinned &&
        km_ptr_in_range(ptr, nbytes, rt->dsp_pending_aux,
                        (size_t)rt->s.n_dspark_aux * (size_t)rt->s.n_embd * sizeof(float)))
        return true;
    return false;
}

static bool km_matvec(model_t *m, km_rt *rt, const km_wt *w,
                      const float *x_host, float *y_host,
                      int n_in, int n_out, int T, float beta_dst,
                      int lora_layer, int lora_slot) {
    if (rt->on_cuda && w->dev != 0 && T <= 16 && km_gpu_supports_matvec(w->type, n_in)) {
        size_t x_bytes = (size_t)T * (size_t)n_in * sizeof(float);
        size_t y_bytes = (size_t)T * (size_t)n_out * sizeof(float);
        uint64_t y_buf = (n_out == rt->s.n_vocab && rt->dev_logits != 0)
                       ? rt->dev_logits : rt->dev_y;
        const float *x_src = x_host;
        if (x_bytes > 0u && !km_is_pinned_host_range(rt, x_host, x_bytes) &&
            rt->pinned_mv_x && rt->mv_x_is_pinned && x_bytes <= rt->dev_scr_vec_bytes) {
            memcpy(rt->pinned_mv_x, x_host, x_bytes);
            x_src = rt->pinned_mv_x;
        }
        bool bounce_y = (y_bytes > 0u && !km_is_pinned_host_range(rt, y_host, y_bytes) &&
                         rt->pinned_mv_y && rt->mv_y_is_pinned && y_bytes <= rt->dev_scr_vec_bytes);
        float *y_dma = bounce_y ? rt->pinned_mv_y : y_host;
        if (beta_dst != 0.0f && bounce_y)
            memcpy(rt->pinned_mv_y, y_host, y_bytes);

        bool ok_dev = gpu_kimi_htod_async(rt->gpu, rt->dev_x, x_src, x_bytes, 0) &&
                      (beta_dst == 0.0f ||
                       gpu_kimi_htod_async(rt->gpu, y_buf, y_dma, y_bytes, 0)) &&
                      km_launch_dev_gemm(rt, w->dev, w->type, rt->dev_x, n_in,
                                         y_buf, n_out, n_in, n_out, T, beta_dst) &&
                      gpu_kimi_dtoh_async(rt->gpu, y_dma, y_buf, y_bytes, 0) &&
                      gpu_kimi_sync_stream(rt->gpu, 0);
        if (!ok_dev) {
            (void)gpu_kimi_sync_stream(rt->gpu, 0);
            rt->dev_failed = true;
            return false;
        }
        if (bounce_y)
            memcpy(y_host, rt->pinned_mv_y, y_bytes);
    } else if (rt->on_cuda && w->dev == 0 && rt->dev_spine_stage != 0 && T <= 16 &&
               m->lora == NULL && m->tp && tpool_size(m->tp) > 1 &&
               rt->pcie_frac > 0.05f && rt->pcie_frac < 0.99f &&
               w->nbytes >= (8ULL << 20) && km_gpu_supports_matvec(w->type, n_in)) {
        // Method D FreeToken q* Dual-Bus Row-Split on DDR5 Attention/FFN Spine Projections:
        // Streams n_gpu = round(q* * n_out) rows asynchronously over PCIe Gen 5 x8 to sm_120
        // while 9900X AVX-512/AVX2 threads simultaneously compute the remaining n_out - n_gpu rows!
        int n_gpu = ((int)roundf(rt->pcie_frac * (float)n_out)) & ~31;
        size_t row_b = ggml_row_size(w->type, (int64_t)n_in);
        size_t gpu_wb = (size_t)n_gpu * row_b;
        size_t x_bytes  = (size_t)T * (size_t)n_in * sizeof(float);
        size_t yg_bytes = (size_t)T * (size_t)n_gpu * sizeof(float);
        uint64_t y_buf = rt->dev_y;
        bool can_split = (n_gpu >= 32 && n_gpu < n_out && gpu_wb <= rt->dev_spine_stage_bytes &&
                          yg_bytes <= rt->dev_scr_vec_bytes);
        bool heap_yg = false;
        float *y_gpu_part = NULL;
        if (can_split) {
            if (rt->pinned_mv_y) {
                y_gpu_part = rt->pinned_mv_y;
            } else {
                y_gpu_part = (float *)malloc(yg_bytes);
                heap_yg = (y_gpu_part != NULL);
            }
        }
        bool split_ok = false;
        if (y_gpu_part) {
            const float *x_src = x_host;
            if (x_bytes > 0u && !km_is_pinned_host_range(rt, x_host, x_bytes) &&
                rt->pinned_mv_x && rt->mv_x_is_pinned && x_bytes <= rt->dev_scr_vec_bytes) {
                memcpy(rt->pinned_mv_x, x_host, x_bytes);
                x_src = rt->pinned_mv_x;
            }
            if (beta_dst != 0.0f) {
                for (int t = 0; t < T; t++)
                    memcpy(y_gpu_part + (size_t)t * (size_t)n_gpu,
                           y_host     + (size_t)t * (size_t)n_out,
                           (size_t)n_gpu * sizeof(float));
            }
            bool cpu_suffix_done = false;
            bool launched =
                gpu_kimi_htod_async(rt->gpu, rt->dev_x, x_src, x_bytes, 0) &&
                gpu_kimi_htod_async(rt->gpu, rt->dev_spine_stage, w->host, gpu_wb, 0) &&
                (beta_dst == 0.0f ||
                 gpu_kimi_htod_async(rt->gpu, y_buf, y_gpu_part, yg_bytes, 0)) &&
                km_launch_dev_gemm(rt, rt->dev_spine_stage, w->type, rt->dev_x, n_in,
                                   y_buf, n_gpu, n_in, n_gpu, T, beta_dst) &&
                gpu_kimi_dtoh_async(rt->gpu, y_gpu_part, y_buf, yg_bytes, 0);
            if (launched) {
                km_mv_job cpu_job = {
                    .w_host = w->host + gpu_wb, .wtype = w->type,
                    .x = x_host, .x_stride = n_in,
                    .y = y_host + n_gpu, .y_stride = n_out,
                    .n_in = n_in, .n_out = n_out - n_gpu, .T = T, .beta_dst = beta_dst
                };
                tpool_run(m->tp, km_mv_host_worker, &cpu_job, cpu_job.n_out);
                cpu_suffix_done = true;
                if (gpu_kimi_sync_stream(rt->gpu, 0)) {
                    for (int t = 0; t < T; t++)
                        memcpy(y_host     + (size_t)t * (size_t)n_out,
                               y_gpu_part + (size_t)t * (size_t)n_gpu,
                               (size_t)n_gpu * sizeof(float));
                    split_ok = true;
                }
            }
            if (!split_ok) {
                (void)gpu_kimi_sync(rt->gpu);
                if (heap_yg) free(y_gpu_part);
                rt->dev_failed = true;
                const char *fb = getenv("RUNNER_GPU_FALLBACK");
                if (fb && !strcmp(fb, "fail")) {
                    fprintf(stderr, "error: kimi CUDA FreeToken row-split failed (RUNNER_GPU_FALLBACK=fail)\n");
                    exit(3);
                }
                km_mv_job job = {
                    .w_host = w->host, .wtype = w->type,
                    .x = x_host, .x_stride = n_in,
                    .y = y_host, .y_stride = n_out,
                    .n_in = n_in, .n_out = cpu_suffix_done ? n_gpu : n_out, .T = T, .beta_dst = beta_dst
                };
                if (m->tp && (int64_t)job.n_out * (int64_t)n_in >= 32768LL)
                    tpool_run(m->tp, km_mv_host_worker, &job, job.n_out);
                else
                    km_mv_host_worker(&job, 0, job.n_out);
            } else if (heap_yg) {
                free(y_gpu_part);
            }
        } else {
            km_mv_job job = {
                .w_host = w->host, .wtype = w->type,
                .x = x_host, .x_stride = n_in,
                .y = y_host, .y_stride = n_out,
                .n_in = n_in, .n_out = n_out, .T = T, .beta_dst = beta_dst
            };
            if (m->tp && (int64_t)n_out * (int64_t)n_in >= 32768LL)
                tpool_run(m->tp, km_mv_host_worker, &job, job.n_out);
            else
                km_mv_host_worker(&job, 0, job.n_out);
        }
    } else {
        km_mv_job job = {
            .w_host = w->host, .wtype = w->type,
            .x = x_host, .x_stride = n_in,
            .y = y_host, .y_stride = n_out,
            .n_in = n_in, .n_out = n_out, .T = T, .beta_dst = beta_dst
        };
        if (m->tp && (int64_t)n_out * (int64_t)n_in >= 32768LL)
            tpool_run(m->tp, km_mv_host_worker, &job, job.n_out);
        else
            km_mv_host_worker(&job, 0, job.n_out);
    }

    if (m->lora && lora_layer >= 0 && lora_slot >= 0) {
        model_lora_apply_slot(m, lora_layer, lora_slot, y_host, n_out, x_host, n_in, n_in, n_out, T);
    }
    return true;
}

typedef struct {
    const km_wt *w;
    float       *y_host;
    int          n_out;
    int          lora_layer;
    int          lora_slot;
} km_mv_proj;

#define KM_MV_GROUP_MAX 8

// Multi-projection same-input CUDA batching (beta_dst == 0, T <= 16):
// Uploads shared x_host -> rt->dev_x ONCE on Stream 0, pipelines all eligible VRAM-resident
// GEMMs across disjoint {dev_y, dev_tmp1, dev_tmp2, dev_tmp3} waves with async DtoH into
// pinned host outputs, and synchronizes Stream 0 ONCE at the end (0-ULP identical to km_matvec).
static bool km_matvec_group(model_t *m, km_rt *rt, const float *x_host,
                            int n_in, int T, const km_mv_proj *projs, int n_projs) {
    if (n_projs <= 0) return true;
    if (n_projs == 1 || n_projs > KM_MV_GROUP_MAX || !rt->on_cuda || m->lora != NULL ||
        T <= 0 || T > 16 || n_in <= 0 ||
        (size_t)T * (size_t)n_in * sizeof(float) > rt->dev_scr_vec_bytes ||
        rt->dev_y == 0 || rt->dev_tmp1 == 0 || rt->dev_tmp2 == 0 || rt->dev_tmp3 == 0) {
        for (int i = 0; i < n_projs; i++) {
            if (!km_matvec(m, rt, projs[i].w, x_host, projs[i].y_host,
                           n_in, projs[i].n_out, T, 0.0f,
                           projs[i].lora_layer, projs[i].lora_slot))
                return false;
        }
        return true;
    }

    int  gpu_idx[KM_MV_GROUP_MAX];
    bool in_gpu[KM_MV_GROUP_MAX] = {false};
    int  n_gpu_p = 0;
    for (int i = 0; i < n_projs; i++) {
        const km_mv_proj *pr = &projs[i];
        if (pr->w && pr->w->dev != 0 && pr->n_out > 0 &&
            (size_t)T * (size_t)pr->n_out * sizeof(float) <= rt->dev_scr_vec_bytes &&
            km_gpu_supports_matvec(pr->w->type, n_in)) {
            gpu_idx[n_gpu_p++] = i;
            in_gpu[i] = true;
        }
    }

    if (n_gpu_p < 2) {
        for (int i = 0; i < n_projs; i++) {
            if (!km_matvec(m, rt, projs[i].w, x_host, projs[i].y_host,
                           n_in, projs[i].n_out, T, 0.0f,
                           projs[i].lora_layer, projs[i].lora_slot))
                return false;
        }
        return true;
    }

    size_t x_bytes = (size_t)T * (size_t)n_in * sizeof(float);
    const float *x_src = x_host;
    if (!km_is_pinned_host_range(rt, x_host, x_bytes) &&
        rt->pinned_mv_x && rt->mv_x_is_pinned && x_bytes <= rt->dev_scr_vec_bytes) {
        memcpy(rt->pinned_mv_x, x_host, x_bytes);
        x_src = rt->pinned_mv_x;
    }
    if (!gpu_kimi_htod_async(rt->gpu, rt->dev_x, x_src, x_bytes, 0)) {
        (void)gpu_kimi_sync_stream(rt->gpu, 0);
        rt->dev_failed = true;
        return false;
    }

    const uint64_t y_devs[4] = { rt->dev_y, rt->dev_tmp1, rt->dev_tmp2, rt->dev_tmp3 };
    for (int g0 = 0; g0 < n_gpu_p; g0 += 4) {
        int gn = (n_gpu_p - g0) < 4 ? (n_gpu_p - g0) : 4;
        for (int s_i = 0; s_i < gn; s_i++) {
            const km_mv_proj *pr = &projs[gpu_idx[g0 + s_i]];
            if (!km_launch_dev_gemm(rt, pr->w->dev, pr->w->type, rt->dev_x, n_in,
                                    y_devs[s_i], pr->n_out, n_in, pr->n_out, T, 0.0f)) {
                (void)gpu_kimi_sync_stream(rt->gpu, 0);
                rt->dev_failed = true;
                return false;
            }
        }
        size_t mv_y_used = 0u;
        float *bounce_ptr[4] = { NULL, NULL, NULL, NULL };
        bool any_bounced = false;
        for (int s_i = 0; s_i < gn; s_i++) {
            const km_mv_proj *pr = &projs[gpu_idx[g0 + s_i]];
            size_t yb = (size_t)T * (size_t)pr->n_out * sizeof(float);
            float *ydst = pr->y_host;
            if (!km_is_pinned_host_range(rt, pr->y_host, yb) &&
                rt->pinned_mv_y && rt->mv_y_is_pinned &&
                mv_y_used + yb <= rt->dev_scr_vec_bytes) {
                ydst = (float *)((uint8_t *)rt->pinned_mv_y + mv_y_used);
                bounce_ptr[s_i] = ydst;
                mv_y_used += yb;
                any_bounced = true;
            }
            if (!gpu_kimi_dtoh_async(rt->gpu, ydst, y_devs[s_i], yb, 0)) {
                (void)gpu_kimi_sync_stream(rt->gpu, 0);
                rt->dev_failed = true;
                return false;
            }
        }
        if (any_bounced || (g0 + gn >= n_gpu_p)) {
            if (!gpu_kimi_sync_stream(rt->gpu, 0)) {
                rt->dev_failed = true;
                return false;
            }
            if (any_bounced) {
                for (int s_i = 0; s_i < gn; s_i++) {
                    if (bounce_ptr[s_i]) {
                        const km_mv_proj *pr = &projs[gpu_idx[g0 + s_i]];
                        memcpy(pr->y_host, bounce_ptr[s_i],
                               (size_t)T * (size_t)pr->n_out * sizeof(float));
                    }
                }
            }
        }
    }

    if (n_gpu_p < n_projs) {
        for (int i = 0; i < n_projs; i++) {
            if (in_gpu[i]) continue;
            if (!km_matvec(m, rt, projs[i].w, x_host, projs[i].y_host,
                           n_in, projs[i].n_out, T, 0.0f,
                           projs[i].lora_layer, projs[i].lora_slot))
                return false;
        }
    }
    return true;
}

// Large-batch (N > 16) Layer-Major spine matrix-batch multiplication:
// Uploads any DDR5-resident spine matrix (w->dev == 0) ONCE into rt->dev_spine_stage
// over PCIe Gen 5 x8 (~2.4 ms) and sweeps all N tokens on sm_120 GDDR7 (448 GB/s)!
static bool km_matvec_batch(model_t *m, km_rt *rt, const km_wt *w,
                            const float *x_host, float *y_host,
                            int n_in, int n_out, int N, float beta_dst,
                            int lora_layer, int lora_slot) {
    if (N <= 16) {
        return km_matvec(m, rt, w, x_host, y_host, n_in, n_out, N, beta_dst, lora_layer, lora_slot);
    }
    bool can_gpu = rt->on_cuda && km_gpu_supports_matvec(w->type, n_in) &&
                   (w->dev != 0 || (rt->dev_spine_stage != 0 &&
                                    w->nbytes > 0 && w->nbytes <= rt->dev_spine_stage_bytes));
    if (can_gpu) {
        uint64_t w_dev = w->dev;
        if (w_dev == 0) {
            if (!gpu_kimi_htod(rt->gpu, rt->dev_spine_stage, w->host, (size_t)w->nbytes)) {
                rt->dev_failed = true;
                return false;
            }
            w_dev = rt->dev_spine_stage;
        }
        uint64_t y_buf = (n_out == rt->s.n_vocab && rt->dev_logits != 0)
                       ? rt->dev_logits : rt->dev_y;
        int wtype = w->type;
        int xs = n_in;
        int ys = n_out;
        int exp_in_sz = rt->s.moe_latent > 0 ? rt->s.moe_latent : rt->s.n_embd;
        if (exp_in_sz < 64) exp_in_sz = 64;
        size_t zg_bytes = (size_t)(rt->gpu_zgath_cap > 0 ? rt->gpu_zgath_cap : 2048) *
                          (size_t)exp_in_sz * sizeof(float);
        int max_io = n_in > n_out ? n_in : n_out;
        int tile_rows = (rt->dev_z_gath[0] != 0 && rt->dev_z_gath[1] != 0 && max_io > 0)
                      ? (int)((zg_bytes / ((size_t)max_io * sizeof(float))) & ~15u)
                      : 0;
        if (tile_rows >= 32) {
            for (int off0 = 0; off0 < N; off0 += tile_rows) {
                int blk_r = (N - off0) < tile_rows ? (N - off0) : tile_rows;
                const float *xb = x_host + (size_t)off0 * (size_t)n_in;
                float       *yb = y_host + (size_t)off0 * (size_t)n_out;
                if (!gpu_kimi_htod(rt->gpu, rt->dev_z_gath[0], xb,
                                   (size_t)blk_r * (size_t)n_in * sizeof(float)))
                    return false;
                if (beta_dst != 0.0f) {
                    if (!gpu_kimi_htod(rt->gpu, rt->dev_z_gath[1], yb,
                                       (size_t)blk_r * (size_t)n_out * sizeof(float)))
                        return false;
                }
                if (!km_launch_dev_gemm(rt, w_dev, wtype, rt->dev_z_gath[0], xs,
                                        rt->dev_z_gath[1], ys, n_in, n_out, blk_r, beta_dst) ||
                    !gpu_kimi_dtoh(rt->gpu, yb, rt->dev_z_gath[1],
                                   (size_t)blk_r * (size_t)n_out * sizeof(float))) {
                    rt->dev_failed = true;
                    return false;
                }
            }
        } else {
            uint64_t x_dev = rt->dev_x;
            uint64_t y_dev = y_buf;
            for (int off = 0; off < N; off += 16) {
                int c = (N - off) < 16 ? (N - off) : 16;
                const float *xc = x_host + (size_t)off * (size_t)n_in;
                float       *yc = y_host + (size_t)off * (size_t)n_out;
                if (!gpu_kimi_htod(rt->gpu, rt->dev_x, xc, (size_t)c * (size_t)n_in * sizeof(float)))
                    return false;
                if (beta_dst != 0.0f) {
                    if (!gpu_kimi_htod(rt->gpu, y_buf, yc, (size_t)c * (size_t)n_out * sizeof(float)))
                        return false;
                }
                if (!km_launch_dev_gemm(rt, w_dev, wtype, x_dev, xs,
                                        y_dev, ys, n_in, n_out, c, beta_dst) ||
                    !gpu_kimi_dtoh(rt->gpu, yc, y_buf, (size_t)c * (size_t)n_out * sizeof(float))) {
                    rt->dev_failed = true;
                    return false;
                }
            }
        }
    } else {
        km_mv_job job = {
            .w_host = w->host, .wtype = w->type,
            .x = x_host, .x_stride = n_in,
            .y = y_host, .y_stride = n_out,
            .n_in = n_in, .n_out = n_out, .T = N, .beta_dst = beta_dst
        };
        if (m->tp && (int64_t)n_out * (int64_t)n_in >= 32768LL)
            tpool_run(m->tp, km_mv_host_worker, &job, job.n_out);
        else
            km_mv_host_worker(&job, 0, job.n_out);
    }

    if (m->lora && lora_layer >= 0 && lora_slot >= 0) {
        model_lora_apply_slot(m, lora_layer, lora_slot, y_host, n_out, x_host, n_in, n_in, n_out, N);
    }
    return true;
}

typedef struct {
    const km_wt *v_wt;
    const float *u_act; // [N, H * r]
    float       *y_out; // [N, H * HD]
    int          N;
    int          H;
    int          HD;
    int          r;
} km_asvd_exp_ctx;

static void km_asvd_exp_worker(void *arg, int h0, int h1) {
    const km_asvd_exp_ctx *c = (const km_asvd_exp_ctx *)arg;
    if (h0 >= h1) return;
    int r = c->r, HD = c->HD, H = c->H;
    size_t v_rb = ggml_row_size(c->v_wt->type, (int64_t)r);
    float v_row[256];
    for (int h = h0; h < h1; h++) {
        const uint8_t *vh_base = c->v_wt->host + (size_t)(h * HD) * v_rb;
        for (int d = 0; d < HD; d++) {
            const uint8_t *vr = vh_base + (size_t)d * v_rb;
            if (c->v_wt->type == T_F32) {
                const float *vf = (const float *)vr;
                for (int t = 0; t < c->N; t++) {
                    const float *uh = c->u_act + (size_t)t * (size_t)(H * r) + (size_t)(h * r);
                    float acc = 0.0f;
                    for (int k = 0; k < r; k++) acc += vf[k] * uh[k];
                    c->y_out[(size_t)t * (size_t)(H * HD) + (size_t)(h * HD + d)] = acc;
                }
            } else {
                dequant_row(c->v_wt->type, vr, v_row, r);
                for (int t = 0; t < c->N; t++) {
                    const float *uh = c->u_act + (size_t)t * (size_t)(H * r) + (size_t)(h * r);
                    float acc = 0.0f;
                    for (int k = 0; k < r; k++) acc += v_row[k] * uh[k];
                    c->y_out[(size_t)t * (size_t)(H * HD) + (size_t)(h * HD + d)] = acc;
                }
            }
        }
    }
}

static void km_asvd_expand_host(model_t *m, const km_wt *asvd_v, int asvd_r,
                                const float *u_act, const float *x_norm,
                                float *y_out, int D, int H, int HD, int N,
                                int lora_layer, int lora_slot) {
    km_asvd_exp_ctx actx = {
        .v_wt = asvd_v, .u_act = u_act, .y_out = y_out,
        .N = N, .H = H, .HD = HD, .r = asvd_r
    };
    if (m->tp && H > 1)
        tpool_run(m->tp, km_asvd_exp_worker, &actx, H);
    else
        km_asvd_exp_worker(&actx, 0, H);
    if (m->lora && lora_layer >= 0 && lora_slot >= 0) {
        model_lora_apply_slot(m, lora_layer, lora_slot, y_out, H * HD, x_norm, D, D, H * HD, N);
    }
}

static bool km_kda_proj_or_asvd(model_t *m, km_rt *rt, const km_wt *base_w,
                                const km_wt *asvd_u, const km_wt *asvd_v, int asvd_r,
                                const float *x_norm, float *y_out,
                                int D, int H, int HD, int N,
                                int lora_layer, int lora_slot) {
    if (asvd_r <= 0 || asvd_r > 256 || !asvd_u->host || !asvd_v->host) {
        return km_matvec_batch(m, rt, base_w, x_norm, y_out, D, H * HD, N, 0.0f, lora_layer, lora_slot);
    }
    int HR = H * asvd_r;
    float *u_act = (float *)malloc((size_t)N * (size_t)HR * sizeof(float));
    if (!u_act) return false;
    if (!km_matvec_batch(m, rt, asvd_u, x_norm, u_act, D, HR, N, 0.0f, -1, -1)) {
        free(u_act);
        return false;
    }
    km_asvd_expand_host(m, asvd_v, asvd_r, u_act, x_norm, y_out, D, H, HD, N, lora_layer, lora_slot);
    free(u_act);
    return true;
}

typedef struct {
    const km_wt   *gate_w;
    const km_wt   *up_w;
    const float   *x_norm;
    const int     *act_ch;
    const uint8_t *act_mask; // [N, nsh]: per-token exact SVDP threshold mask (0-ULP batch-invariant)
    float         *mid_act;  // [N, n_act]
    int            D;
    int            N;
    int            nsh;
    int            n_act;
    float          situ_beta;
    float          situ_lin_beta;
} km_svdp_gu_ctx;

static void km_svdp_gu_worker(void *arg, int a0, int a1) {
    const km_svdp_gu_ctx *c = (const km_svdp_gu_ctx *)arg;
    if (a0 >= a1) return;
    size_t grb = ggml_row_size(c->gate_w->type, (int64_t)c->D);
    size_t urb = ggml_row_size(c->up_w->type,   (int64_t)c->D);
    const float *xs[VEC_DOT_MULTI_MAX];
    int active_t[VEC_DOT_MULTI_MAX];
    for (int ai = a0; ai < a1; ai++) {
        int ch = c->act_ch[ai];
        const uint8_t *gr = c->gate_w->host + (size_t)ch * grb;
        const uint8_t *ur = c->up_w->host   + (size_t)ch * urb;
        int nc = 0;
        for (int t = 0; t < c->N; t++) {
            if (!c->act_mask[(size_t)t * (size_t)c->nsh + (size_t)ch]) {
                c->mid_act[(size_t)t * (size_t)c->n_act + (size_t)ai] = 0.0f;
                continue;
            }
            xs[nc] = c->x_norm + (size_t)t * (size_t)c->D;
            active_t[nc] = t;
            nc++;
            if (nc == VEC_DOT_MULTI_MAX) {
                float gv[VEC_DOT_MULTI_MAX], uv[VEC_DOT_MULTI_MAX];
                vec_dot_multi(c->gate_w->type, gr, xs, nc, c->D, gv);
                vec_dot_multi(c->up_w->type,   ur, xs, nc, c->D, uv);
                for (int k = 0; k < nc; k++) {
                    c->mid_act[(size_t)active_t[k] * (size_t)c->n_act + (size_t)ai] =
                        km_situ_elem(gv[k], uv[k], c->situ_beta, c->situ_lin_beta, NULL, NULL);
                }
                nc = 0;
            }
        }
        if (nc > 0) {
            float gv[VEC_DOT_MULTI_MAX], uv[VEC_DOT_MULTI_MAX];
            if (nc == 1) {
                gv[0] = vec_dot(c->gate_w->type, gr, xs[0], c->D);
                uv[0] = vec_dot(c->up_w->type,   ur, xs[0], c->D);
            } else {
                vec_dot_multi(c->gate_w->type, gr, xs, nc, c->D, gv);
                vec_dot_multi(c->up_w->type,   ur, xs, nc, c->D, uv);
            }
            for (int k = 0; k < nc; k++) {
                c->mid_act[(size_t)active_t[k] * (size_t)c->n_act + (size_t)ai] =
                    km_situ_elem(gv[k], uv[k], c->situ_beta, c->situ_lin_beta, NULL, NULL);
            }
        }
    }
}

static bool km_try_shexp_svdp_cpu(model_t *m, km_rt *rt, const km_layer *ly,
                                  const float *x_norm, float *y_accum, int N) {
    const kimi_shape *s = &rt->s;
    int R = ly->shexp_svdp_r;
    int D = s->n_embd;
    int nsh = s->n_ff_shexp;
    if (R <= 0 || nsh <= 0 || m->lora != NULL ||
        !ly->shexp_svdp_u.host || !ly->shexp_svdp_v.host || !ly->shexp_svdp_thr.host)
        return false;

    float   *u_tmp    = (float *)malloc((size_t)N * (size_t)R   * sizeof(float));
    float   *g_hat    = (float *)malloc((size_t)N * (size_t)nsh * sizeof(float));
    int     *act_ch   = (int *)malloc((size_t)nsh * sizeof(int));
    uint8_t *act_mask = (uint8_t *)calloc((size_t)N * (size_t)nsh, 1u);
    if (!u_tmp || !g_hat || !act_ch || !act_mask) {
        free(u_tmp); free(g_hat); free(act_ch); free(act_mask);
        return false;
    }
    if (!km_matvec_batch(m, rt, &ly->shexp_svdp_u, x_norm, u_tmp, D, R,   N, 0.0f, -1, -1) ||
        !km_matvec_batch(m, rt, &ly->shexp_svdp_v, u_tmp,  g_hat, R, nsh, N, 0.0f, -1, -1)) {
        free(u_tmp); free(g_hat); free(act_ch); free(act_mask);
        return false;
    }
    const float *thr = (const float *)ly->shexp_svdp_thr.host;
    int n_act = 0;
    for (int c = 0; c < nsh; c++) {
        float tc = thr[c];
        bool active = false;
        for (int t = 0; t < N; t++) {
            if (g_hat[(size_t)t * (size_t)nsh + (size_t)c] >= tc) {
                act_mask[(size_t)t * (size_t)nsh + (size_t)c] = 1u;
                active = true;
            }
        }
        if (active) act_ch[n_act++] = c;
    }
    free(u_tmp);
    free(g_hat);

    if (n_act == 0) {
        free(act_ch);
        free(act_mask);
        return true;
    }

    float *mid_act = (float *)malloc((size_t)N * (size_t)n_act * sizeof(float));
    if (!mid_act) { free(act_ch); free(act_mask); return false; }

    km_svdp_gu_ctx gctx = {
        .gate_w = &ly->ffn_gate_shexp, .up_w = &ly->ffn_up_shexp,
        .x_norm = x_norm, .act_ch = act_ch, .act_mask = act_mask, .mid_act = mid_act,
        .D = D, .N = N, .nsh = nsh, .n_act = n_act,
        .situ_beta = s->situ_beta, .situ_lin_beta = s->situ_linear_beta
    };
    if (m->tp && n_act >= 16)
        tpool_run(m->tp, km_svdp_gu_worker, &gctx, n_act);
    else
        km_svdp_gu_worker(&gctx, 0, n_act);
    free(act_mask);

    bool ok = true;
    if (ly->ffn_down_shexp_col.host &&
        ly->ffn_down_shexp_col.t->ne[0] == (uint64_t)D &&
        ly->ffn_down_shexp_col.t->ne[1] == (uint64_t)nsh) {
        // Channel-major transposed W_down [nsh, D]: touch ONLY the n_act active DDR5 rows!
        size_t crb = ggml_row_size(ly->ffn_down_shexp_col.type, (int64_t)D);
        float *col_buf = (float *)malloc((size_t)D * sizeof(float));
        if (!col_buf) { ok = false; }
        else {
            for (int ai = 0; ai < n_act; ai++) {
                int ch = act_ch[ai];
                dequant_row(ly->ffn_down_shexp_col.type,
                            ly->ffn_down_shexp_col.host + (size_t)ch * crb, col_buf, D);
                for (int t = 0; t < N; t++) {
                    float mval = mid_act[(size_t)t * (size_t)n_act + (size_t)ai];
                    if (mval == 0.0f) continue;
                    float *yd = y_accum + (size_t)t * (size_t)D;
                    for (int d = 0; d < D; d++) yd[d] += mval * col_buf[d];
                }
            }
            free(col_buf);
        }
    } else {
        float *mid_full = (float *)calloc((size_t)N * (size_t)nsh, sizeof(float));
        if (!mid_full) { ok = false; }
        else {
            for (int t = 0; t < N; t++) {
                for (int ai = 0; ai < n_act; ai++)
                    mid_full[(size_t)t * (size_t)nsh + (size_t)act_ch[ai]] =
                        mid_act[(size_t)t * (size_t)n_act + (size_t)ai];
            }
            ok = km_matvec_batch(m, rt, &ly->ffn_down_shexp, mid_full, y_accum, nsh, D, N, 1.0f, -1, -1);
            free(mid_full);
        }
    }
    free(mid_act);
    free(act_ch);
    return ok;
}

// -----------------------------------------------------------------------------
// Host RMSNorm, LayerNorm, and AttnRes (exact FP64 variance sums + optional LR-AttnRes)
// -----------------------------------------------------------------------------
static void km_rmsnorm_cpu(const float *x, const float *w, float *out, float eps, int D, int T) {
    for (int t = 0; t < T; t++) {
        const float *xr = x + (size_t)t * (size_t)D;
        float *yr = out + (size_t)t * (size_t)D;
        double ss = 0.0;
        for (int d = 0; d < D; d++) ss += (double)xr[d] * (double)xr[d];
        float inv = 1.0f / sqrtf((float)(ss / (double)D) + eps);
        for (int d = 0; d < D; d++) yr[d] = xr[d] * inv * w[d];
    }
}

static void km_layernorm_cpu(const float *x, const float *w, const float *b,
                             float *out, float eps, int D, int T) {
    for (int t = 0; t < T; t++) {
        const float *xr = x + (size_t)t * (size_t)D;
        float *yr = out + (size_t)t * (size_t)D;
        double s1 = 0.0, s2 = 0.0;
        for (int d = 0; d < D; d++) {
            double v = (double)xr[d];
            s1 += v;
            s2 += v * v;
        }
        double mean = s1 / (double)D;
        double var  = s2 / (double)D - mean * mean;
        if (var < 0.0) var = 0.0;
        float inv = 1.0f / sqrtf((float)var + eps);
        float mf  = (float)mean;
        for (int d = 0; d < D; d++) yr[d] = (xr[d] - mf) * inv * w[d] + b[d];
    }
}

static float km_proj_elem(const km_wt *pw, int d) {
    if (pw->type == T_BF16) return bf16_to_f32(((const uint16_t *)pw->host)[d]);
    if (pw->type == T_F16)  return f16_to_f32(((const f16_t *)pw->host)[d]);
    return ((const float *)pw->host)[d];
}

static void km_attn_res_mix_ex_cpu(const float *prefix, const float *blocks,
                                   int n_blocks, int max_blocks,
                                   const float *norm_w, const km_wt *proj_w,
                                   float *out, float eps, int D, int T, bool lr_slice) {
    if (n_blocks <= 0) {
        if (out != prefix) memcpy(out, prefix, (size_t)T * (size_t)D * sizeof(float));
        return;
    }
    int n_src = n_blocks + 1;
    int d_start = (lr_slice && D >= 64) ? (D - (D >> 3)) : 0;
    int d_cnt   = D - d_start;
    for (int t = 0; t < T; t++) {
        const float *pr = prefix + (size_t)t * (size_t)D;
        float *yr = out + (size_t)t * (size_t)D;
        float scores[KIMI_MAX_ATTN_RES_BLOCKS + 1];
        for (int src = 0; src < n_src; src++) {
            const float *vr = (src < n_blocks)
                            ? (blocks + ((size_t)t * (size_t)max_blocks + (size_t)src) * (size_t)D)
                            : pr;
            double ss = 0.0, dt = 0.0;
            for (int d = d_start; d < D; d++) {
                float v = vr[d];
                ss += (double)v * (double)v;
                dt += (double)v * (double)(norm_w[d] * km_proj_elem(proj_w, d));
            }
            float inv = 1.0f / sqrtf((float)(ss / (double)d_cnt) + eps);
            scores[src] = (float)dt * inv;
        }
        float mx = scores[0];
        for (int s = 1; s < n_src; s++) if (scores[s] > mx) mx = scores[s];
        float probs[KIMI_MAX_ATTN_RES_BLOCKS + 1];
        float denom = 0.0f;
        for (int s = 0; s < n_src; s++) {
            probs[s] = p_expf(scores[s] - mx);
            denom += probs[s];
        }
        float inv_d = 1.0f / denom;
        for (int s = 0; s < n_src; s++) probs[s] *= inv_d;

        for (int d = 0; d < D; d++) {
            float acc = probs[n_blocks] * pr[d];
            for (int src = 0; src < n_blocks; src++) {
                const float *vr = blocks + ((size_t)t * (size_t)max_blocks + (size_t)src) * (size_t)D;
                acc += probs[src] * vr[d];
            }
            yr[d] = acc;
        }
    }
}

static void km_attn_res_mix_cpu(const float *prefix, const float *blocks,
                                int n_blocks, int max_blocks,
                                const float *norm_w, const km_wt *proj_w,
                                float *out, float eps, int D, int T) {
    km_attn_res_mix_ex_cpu(prefix, blocks, n_blocks, max_blocks, norm_w, proj_w, out, eps, D, T, false);
}

// -----------------------------------------------------------------------------
// Gated DSA Top-K Indexer selection (exact deterministic tie-break on index)
// -----------------------------------------------------------------------------
static void km_dsa_select_topk(const float *scores, int seq_len, int topk,
                               int32_t *sel_out, int32_t *cnt_out) {
    if (seq_len <= topk) {
        for (int i = 0; i < seq_len; i++) sel_out[i] = i;
        *cnt_out = seq_len;
        return;
    }
    // Min-heap of size topk over (score, -pos)
    for (int i = 0; i < topk; i++) sel_out[i] = i;
    // Build min-heap where smallest score (or larger index on tie) is at root 0
    #define KM_LESS(a_idx, b_idx) \
        (scores[a_idx] < scores[b_idx] || (scores[a_idx] == scores[b_idx] && (a_idx) > (b_idx)))
    for (int i = (topk / 2) - 1; i >= 0; i--) {
        int p = i;
        for (;;) {
            int l = 2 * p + 1, r = l + 1, sm = p;
            if (l < topk && KM_LESS(sel_out[l], sel_out[sm])) sm = l;
            if (r < topk && KM_LESS(sel_out[r], sel_out[sm])) sm = r;
            if (sm == p) break;
            int32_t tmp = sel_out[p]; sel_out[p] = sel_out[sm]; sel_out[sm] = tmp;
            p = sm;
        }
    }
    for (int s = topk; s < seq_len; s++) {
        if (!KM_LESS(s, sel_out[0])) {
            sel_out[0] = s;
            int p = 0;
            for (;;) {
                int l = 2 * p + 1, r = l + 1, sm = p;
                if (l < topk && KM_LESS(sel_out[l], sel_out[sm])) sm = l;
                if (r < topk && KM_LESS(sel_out[r], sel_out[sm])) sm = r;
                if (sm == p) break;
                int32_t tmp = sel_out[p]; sel_out[p] = sel_out[sm]; sel_out[sm] = tmp;
                p = sm;
            }
        }
    }
    #undef KM_LESS
    // Sort selected indices ascending for deterministic sequential KV traversal
    for (int i = 1; i < topk; i++) {
        int32_t key = sel_out[i];
        int j = i - 1;
        while (j >= 0 && sel_out[j] > key) {
            sel_out[j + 1] = sel_out[j];
            j--;
        }
        sel_out[j + 1] = key;
    }
    *cnt_out = topk;
}

// -----------------------------------------------------------------------------
// 3-Tier LatentMoE Execution:
// 1. Sigmoid + e_score_correction_bias top-k selection + optional CED-MoE deferral
// 2. Tier 0 VRAM hot experts, Tier 1 DDR5 LRU cache, Tier 2 O_DIRECT io_uring NVMe
// 3. FreeToken q* concurrent CPU AVX-512/AVX2 + PCIe Gen 5 x8 sm_120 GPU evaluation
// -----------------------------------------------------------------------------
typedef struct {
    int     slot;         // physical slot [0 .. n_expert - 1]
    bool    is_hot;
    bool    run_on_gpu;
    bool    ran_on_gpu;
    bool    cpu_done;
    bool    is_rans_pkt;
    bool    apro_p0_only;
    bool    lru_mask_p0;
    int     cold_idx;     // slot - file_hot
    int     pair_off;     // canonical offset in [0 .. total_pairs - 1]
    int     direct_lru_s; // >= 0 when O_DIRECT wrote straight into lru_arena slot
    int     unpack_slot;  // index in rt->rans_unpack_buf, or -1
    const uint8_t *rans_pkt_ptr;
    uint32_t       rans_pkt_cap;
    bool           async_deferred;
    const uint8_t *w1_ptr;
    const uint8_t *w3_ptr;
    const uint8_t *w2_ptr;
    int     qtype;
    float   max_w;
    // Active token references (tok_idx, weight)
    int     n_uses;
    int     tok_idx[16];
    float   tok_w[16];
} km_uniq_exp;

// Pure prefix-deterministic APRO-MoE Plane-0 decision: depends solely on
// history-only PSR logical cache membership before token t, token t's own
// router weight wi, and immutable GGUF KMR1 2-plane capsule header geometry.
static inline bool km_apro_want_plane0(const km_rt *rt, const kimi_shape *s,
                                       const km_layer *ly, int l, int cold_idx,
                                       bool was_in_psr, float wi, uint32_t *p0_4k_out) {
    if (p0_4k_out) *p0_4k_out = 0u;
    if (!(rt->apro_tau > 0.0f && s->cold_rans && !was_in_psr &&
          cold_idx >= 0 && (int)s->cold_exp_type[l] == KIMI_EXP_DUAL_E8 &&
          wi < rt->apro_tau && ly->exps_cold_bundle.host))
        return false;
    uint64_t rel_off = 0ULL;
    uint32_t full_len = 0u;
    km_cold_capsule_loc(s, l, cold_idx, &rel_off, &full_len);
    if (full_len < 32u) return false;
    km_rans_hdr rh;
    memcpy(&rh, ly->exps_cold_bundle.host + rel_off, 32u);
    if (rh.magic != KM_RANS_MAGIC_COMP || rh.plane_mode != 2u ||
        rh.n_planes != 2u || rh.plane1_off <= 32u || rh.plane1_off >= rh.comp_bytes)
        return false;
    uint32_t p0_4k = (rh.plane1_off + 4095u) & ~4095u;
    if (p0_4k == 0u || p0_4k > full_len) return false;
    if (p0_4k_out) *p0_4k_out = p0_4k;
    return true;
}

typedef struct {
    bool     raw_copy;
    int      n_planes;
    uint64_t p_dev[2];
    uint32_t raw_len[2];
    uint32_t n_chunks[2];
    int      smode[2];
} km_gpu_rans_plan;

static bool km_gpu_stage_rans_async(km_rt *rt, int sb, const uint8_t *pkt, size_t pkt_cap,
                                    size_t expect_raw_bytes, bool plane0_only,
                                    uint64_t dst_dev, km_gpu_rans_plan *plan) {
    if (!rt->gpu || !rt->dev_rans_stage[sb] || !rt->dev_rans_err ||
        !pkt || pkt_cap < 32u || !plan)
        return false;
    memset(plan, 0, sizeof(*plan));
    size_t stage_cap = rt->dev_stage_bytes;
    if (stage_cap == 0u || expect_raw_bytes > stage_cap) return false;

    km_rans_hdr hdr;
    memcpy(&hdr, pkt, 32u);
    if (hdr.raw_bytes != (uint32_t)expect_raw_bytes) return false;
    if (hdr.magic == KM_RANS_MAGIC_RAW && hdr.plane_mode == 0xFFu) {
        if (32u + expect_raw_bytes > pkt_cap) return false;
        if (!gpu_kimi_htod_async(rt->gpu, dst_dev, pkt + 32u, expect_raw_bytes, 1))
            return false;
        plan->raw_copy = true;
        return true;
    }
    if (hdr.magic != KM_RANS_MAGIC_COMP || hdr.chunk_shift != KM_RANS_CHUNK_SHIFT)
        return false;
    bool do_p0_only = plane0_only && (hdr.plane_mode == 2u) && (hdr.n_planes == 2u);
    if (!do_p0_only && ((size_t)hdr.comp_bytes > pkt_cap || (size_t)hdr.comp_bytes > stage_cap))
        return false;
    uint64_t rstage = rt->dev_rans_stage[sb];

    if (hdr.plane_mode == 0u && hdr.n_planes == 1u) {
        if (hdr.plane0_off < 32u || hdr.plane0_off >= hdr.comp_bytes ||
            hdr.plane0_len != (uint32_t)expect_raw_bytes)
            return false;
        uint32_t n_chunks = 0;
        if (!km_rans_validate_plane_hdr(pkt + hdr.plane0_off,
                                        (size_t)(hdr.comp_bytes - hdr.plane0_off),
                                        hdr.plane0_len, &n_chunks))
            return false;
        if (!gpu_kimi_htod_async(rt->gpu, rstage, pkt, (size_t)hdr.comp_bytes, 1))
            return false;
        plan->n_planes    = 1;
        plan->p_dev[0]    = rstage + (uint64_t)hdr.plane0_off;
        plan->raw_len[0]  = hdr.plane0_len;
        plan->n_chunks[0] = n_chunks;
        plan->smode[0]    = 0;
        return true;
    }
    if (hdr.plane_mode == 2u && hdr.n_planes == 1u) {
        if ((expect_raw_bytes % 25u) != 0) return false;
        size_t n_blk = expect_raw_bytes / 25u;
        if (hdr.plane0_len != (uint32_t)(n_blk * 17u) || hdr.plane1_len != 0u ||
            hdr.plane0_off < 32u || hdr.plane0_off >= hdr.comp_bytes)
            return false;
        uint32_t nc0 = 0;
        if (!km_rans_validate_plane_hdr(pkt + hdr.plane0_off,
                                        (size_t)(hdr.comp_bytes - hdr.plane0_off),
                                        hdr.plane0_len, &nc0))
            return false;
        if (!gpu_kimi_memset_zero_async(rt->gpu, dst_dev, expect_raw_bytes, 1) ||
            !gpu_kimi_htod_async(rt->gpu, rstage, pkt, (size_t)hdr.comp_bytes, 1))
            return false;
        plan->n_planes    = 1;
        plan->p_dev[0]    = rstage + (uint64_t)hdr.plane0_off;
        plan->raw_len[0]  = hdr.plane0_len;
        plan->n_chunks[0] = nc0;
        plan->smode[0]    = 3;
        return true;
    }
    if ((hdr.plane_mode == 1u || hdr.plane_mode == 2u) && hdr.n_planes == 2u) {
        size_t stride_sb = (hdr.plane_mode == 1u) ? 17u : 25u;
        size_t p0_unit   = (hdr.plane_mode == 1u) ? 1u  : 17u;
        size_t p1_unit   = (hdr.plane_mode == 1u) ? 16u : 8u;
        int    sm0       = (hdr.plane_mode == 1u) ? 1   : 3;
        int    sm1       = (hdr.plane_mode == 1u) ? 2   : 4;
        if ((expect_raw_bytes % stride_sb) != 0) return false;
        size_t n_blk = expect_raw_bytes / stride_sb;
        if (hdr.plane0_len != (uint32_t)(n_blk * p0_unit) ||
            hdr.plane1_len != (uint32_t)(n_blk * p1_unit))
            return false;
        if (hdr.plane0_off < 32u || hdr.plane1_off <= hdr.plane0_off ||
            hdr.plane1_off >= hdr.comp_bytes)
            return false;
        uint32_t nc0 = 0, nc1 = 0;
        if (!km_rans_validate_plane_hdr(pkt + hdr.plane0_off,
                                        (size_t)(hdr.plane1_off - hdr.plane0_off),
                                        hdr.plane0_len, &nc0))
            return false;
        if (do_p0_only) {
            if ((size_t)hdr.plane1_off > pkt_cap || (size_t)hdr.plane1_off > stage_cap)
                return false;
            // E8 code 0 is the all-zeros vector (0,0,0,0,0,0,0,0), so zeroing dst_dev
            // asynchronously on Stream 1 makes all Stage-2 S1 symbols 0 (0 * s2 == 0.0f).
            if (!gpu_kimi_memset_zero_async(rt->gpu, dst_dev, expect_raw_bytes, 1) ||
                !gpu_kimi_htod_async(rt->gpu, rstage, pkt, (size_t)hdr.plane1_off, 1))
                return false;
            plan->n_planes    = 1;
            plan->p_dev[0]    = rstage + (uint64_t)hdr.plane0_off;
            plan->raw_len[0]  = hdr.plane0_len;
            plan->n_chunks[0] = nc0;
            plan->smode[0]    = sm0;
            return true;
        }
        if (!km_rans_validate_plane_hdr(pkt + hdr.plane1_off,
                                        (size_t)(hdr.comp_bytes - hdr.plane1_off),
                                        hdr.plane1_len, &nc1))
            return false;
        if (!gpu_kimi_htod_async(rt->gpu, rstage, pkt, (size_t)hdr.comp_bytes, 1))
            return false;
        plan->n_planes    = 2;
        plan->p_dev[0]    = rstage + (uint64_t)hdr.plane0_off;
        plan->raw_len[0]  = hdr.plane0_len;
        plan->n_chunks[0] = nc0;
        plan->smode[0]    = sm0;
        plan->p_dev[1]    = rstage + (uint64_t)hdr.plane1_off;
        plan->raw_len[1]  = hdr.plane1_len;
        plan->n_chunks[1] = nc1;
        plan->smode[1]    = sm1;
        return true;
    }
    return false;
}

static bool km_gpu_launch_rans_decode(km_rt *rt, const km_gpu_rans_plan *plan, uint64_t dst_dev) {
    if (!rt || !rt->gpu || !plan) return false;
    if (plan->raw_copy) return true;
    if (!rt->rans_err_armed) {
        if (!gpu_kimi_memset_zero_async(rt->gpu, rt->dev_rans_err, sizeof(int), 0))
            return false;
        rt->rans_err_armed = true;
    }
    uint64_t e_dev = rt->dev_rans_err;
    for (int pi = 0; pi < plan->n_planes; pi++) {
        uint64_t p_dev = plan->p_dev[pi];
        uint32_t rlen  = plan->raw_len[pi];
        uint32_t nchk  = plan->n_chunks[pi];
        int      smode = plan->smode[pi];
        void *args[] = { &p_dev, &rlen, &nchk, &smode, &dst_dev, &e_dev };
        if (!gpu_kimi_launch(rt->gpu, GPU_KIMI_K_RANS_DECODE_PLANE,
                             (unsigned)((nchk + 127u) / 128u), 1u, 1u,
                             128u, 1u, 1u, 0u, 0, args))
            return false;
    }
    return true;
}

static bool km_gpu_verify_rans_err(km_rt *rt) {
    if (!rt || !rt->gpu || !rt->rans_err_armed) return true;
    int err_host = -1;
    rt->rans_err_armed = false;
    return gpu_kimi_dtoh(rt->gpu, &err_host, rt->dev_rans_err, sizeof(err_host)) &&
           err_host == 0;
}

static inline size_t km_exp_row_bytes(int qtype, int n_cols) {
    return (qtype == KIMI_EXP_DUAL_E8)
         ? km_dual_e8_row_bytes(n_cols)
         : ggml_row_size(qtype, (int64_t)n_cols);
}

static inline void km_exp_dequant_row(int qtype, const uint8_t *src, float *dst, int n_cols) {
    if (qtype == KIMI_EXP_DUAL_E8)
        km_dual_e8_dequant_row(src, dst, n_cols);
    else
        dequant_row(qtype, src, dst, n_cols);
}

static inline float km_exp_vec_dot_single(int qtype, const uint8_t *w_row, const float *x, int n_cols) {
    if (qtype == KIMI_EXP_DUAL_E8) {
        const float *xp = x;
        float out = 0.0f;
        km_dual_e8_dot_unrot_multi(w_row, &xp, 1, n_cols, &out);
        return out;
    }
    return vec_dot(qtype, w_row, x, n_cols);
}

static void km_eval_one_expert_cpu(const uint8_t *w1, const uint8_t *w3, const uint8_t *w2,
                                   int qtype, const float *z_tok,
                                   int exp_in, int n_ff_exp,
                                   float situ_beta, float situ_lin_beta,
                                   float weight, float *acc_out, float *mid_buf) {
    size_t rb_in = km_exp_row_bytes(qtype, exp_in);
    size_t rb_ff = km_exp_row_bytes(qtype, n_ff_exp);
    if (qtype == KIMI_EXP_DUAL_E8) {
        int max_c = (exp_in > n_ff_exp) ? exp_in : n_ff_exp;
        float rot_stk[4096];
        float *rot = (max_c <= 4096) ? rot_stk : (float *)malloc((size_t)max_c * sizeof(float));
        if (rot) {
            km_dual_e8_hadamard32_row(z_tok, rot, exp_in);
            const float *rp = rot;
            for (int r = 0; r < n_ff_exp; r++) {
                float g = 0.0f, u = 0.0f;
                km_dual_e8_dot2_prerot_multi(w1 + (size_t)r * rb_in, w3 + (size_t)r * rb_in,
                                             &rp, 1, exp_in, &g, &u);
                mid_buf[r] = km_situ_elem(g, u, situ_beta, situ_lin_beta, NULL, NULL);
            }
            km_dual_e8_hadamard32_row(mid_buf, rot, n_ff_exp);
            for (int r = 0; r < exp_in; r++) {
                float d = 0.0f;
                km_dual_e8_dot_prerot_multi(w2 + (size_t)r * rb_ff, &rp, 1, n_ff_exp, &d);
                acc_out[r] += weight * d;
            }
            if (rot != rot_stk) free(rot);
        } else {
            const float *zp = z_tok;
            const float *mp = mid_buf;
            for (int r = 0; r < n_ff_exp; r++) {
                float g = 0.0f, u = 0.0f;
                km_dual_e8_dot_unrot_multi(w1 + (size_t)r * rb_in, &zp, 1, exp_in, &g);
                km_dual_e8_dot_unrot_multi(w3 + (size_t)r * rb_in, &zp, 1, exp_in, &u);
                mid_buf[r] = km_situ_elem(g, u, situ_beta, situ_lin_beta, NULL, NULL);
            }
            for (int r = 0; r < exp_in; r++) {
                float d = 0.0f;
                km_dual_e8_dot_unrot_multi(w2 + (size_t)r * rb_ff, &mp, 1, n_ff_exp, &d);
                acc_out[r] += weight * d;
            }
        }
        return;
    }
    for (int r = 0; r < n_ff_exp; r++) {
        float g = vec_dot(qtype, w1 + (size_t)r * rb_in, z_tok, exp_in);
        float u = vec_dot(qtype, w3 + (size_t)r * rb_in, z_tok, exp_in);
        mid_buf[r] = km_situ_elem(g, u, situ_beta, situ_lin_beta, NULL, NULL);
    }
    for (int r = 0; r < exp_in; r++) {
        float d = vec_dot(qtype, w2 + (size_t)r * rb_ff, mid_buf, n_ff_exp);
        acc_out[r] += weight * d;
    }
}

static void km_eval_dual_e8_multi_cpu(const uint8_t *w1, const uint8_t *w3, const uint8_t *w2,
                                      int nu, const int *tok_indices, const float *z_in,
                                      int exp_in, int n_ff_exp,
                                      float situ_beta, float situ_lin_beta,
                                      float *pair_dst, float *mid_buf, float *rot_in) {
    size_t rb_in = km_dual_e8_row_bytes(exp_in);
    size_t rb_ff = km_dual_e8_row_bytes(n_ff_exp);
    int max_c = (exp_in > n_ff_exp) ? exp_in : n_ff_exp;
    float *rot_alloc = rot_in ? NULL
                              : (float *)malloc((size_t)VEC_DOT_MULTI_MAX * (size_t)max_c * sizeof(float));
    float *rot_buf = rot_in ? rot_in : rot_alloc;
    const float *xrs[VEC_DOT_MULTI_MAX];
    for (int u0 = 0; u0 < nu; u0 += VEC_DOT_MULTI_MAX) {
        int nc = nu - u0;
        if (nc > VEC_DOT_MULTI_MAX) nc = VEC_DOT_MULTI_MAX;
        if (rot_buf) {
            for (int c = 0; c < nc; c++) {
                float *dst_r = rot_buf + (size_t)c * (size_t)max_c;
                km_dual_e8_hadamard32_row(z_in + (size_t)tok_indices[u0 + c] * (size_t)exp_in,
                                          dst_r, exp_in);
                xrs[c] = dst_r;
            }
            for (int r = 0; r < n_ff_exp; r++) {
                float gv[VEC_DOT_MULTI_MAX], uv[VEC_DOT_MULTI_MAX];
                km_dual_e8_dot2_prerot_multi(w1 + (size_t)r * rb_in, w3 + (size_t)r * rb_in,
                                             xrs, nc, exp_in, gv, uv);
                for (int c = 0; c < nc; c++)
                    mid_buf[(size_t)c * (size_t)n_ff_exp + (size_t)r] =
                        km_situ_elem(gv[c], uv[c], situ_beta, situ_lin_beta, NULL, NULL);
            }
            for (int c = 0; c < nc; c++) {
                float *dst_r = rot_buf + (size_t)c * (size_t)max_c;
                km_dual_e8_hadamard32_row(mid_buf + (size_t)c * (size_t)n_ff_exp, dst_r, n_ff_exp);
                xrs[c] = dst_r;
            }
            for (int r = 0; r < exp_in; r++) {
                float dv[VEC_DOT_MULTI_MAX];
                km_dual_e8_dot_prerot_multi(w2 + (size_t)r * rb_ff, xrs, nc, n_ff_exp, dv);
                for (int c = 0; c < nc; c++)
                    pair_dst[(size_t)(u0 + c) * (size_t)exp_in + (size_t)r] = dv[c];
            }
        } else {
            for (int c = 0; c < nc; c++)
                xrs[c] = z_in + (size_t)tok_indices[u0 + c] * (size_t)exp_in;
            for (int r = 0; r < n_ff_exp; r++) {
                float gv[VEC_DOT_MULTI_MAX], uv[VEC_DOT_MULTI_MAX];
                km_dual_e8_dot_unrot_multi(w1 + (size_t)r * rb_in, xrs, nc, exp_in, gv);
                km_dual_e8_dot_unrot_multi(w3 + (size_t)r * rb_in, xrs, nc, exp_in, uv);
                for (int c = 0; c < nc; c++)
                    mid_buf[(size_t)c * (size_t)n_ff_exp + (size_t)r] =
                        km_situ_elem(gv[c], uv[c], situ_beta, situ_lin_beta, NULL, NULL);
            }
            for (int c = 0; c < nc; c++)
                xrs[c] = mid_buf + (size_t)c * (size_t)n_ff_exp;
            for (int r = 0; r < exp_in; r++) {
                float dv[VEC_DOT_MULTI_MAX];
                km_dual_e8_dot_unrot_multi(w2 + (size_t)r * rb_ff, xrs, nc, n_ff_exp, dv);
                for (int c = 0; c < nc; c++)
                    pair_dst[(size_t)(u0 + c) * (size_t)exp_in + (size_t)r] = dv[c];
            }
        }
    }
    free(rot_alloc);
}

static void km_eval_expert_pairs_cpu(const km_uniq_exp *ue, const float *z_in,
                                     int exp_in, int n_ff_exp,
                                     float situ_beta, float situ_lin_beta,
                                     float *pair_dst, float *mid_buf, float *rot_buf) {
    int nu = ue->n_uses;
    if (nu <= 0) return;
    if (ue->qtype == KIMI_EXP_DUAL_E8) {
        int tids[16];
        for (int i = 0; i < nu; i++) tids[i] = (int)ue->tok_idx[i];
        km_eval_dual_e8_multi_cpu(ue->w1_ptr, ue->w3_ptr, ue->w2_ptr, nu, tids, z_in,
                                  exp_in, n_ff_exp, situ_beta, situ_lin_beta,
                                  pair_dst, mid_buf, rot_buf);
        return;
    }
    size_t rb_in = km_exp_row_bytes(ue->qtype, exp_in);
    size_t rb_ff = km_exp_row_bytes(ue->qtype, n_ff_exp);
    if (nu == 1) {
        const float *z_tok = z_in + (size_t)ue->tok_idx[0] * (size_t)exp_in;
        for (int r = 0; r < n_ff_exp; r++) {
            float g = vec_dot(ue->qtype, ue->w1_ptr + (size_t)r * rb_in, z_tok, exp_in);
            float u = vec_dot(ue->qtype, ue->w3_ptr + (size_t)r * rb_in, z_tok, exp_in);
            mid_buf[r] = km_situ_elem(g, u, situ_beta, situ_lin_beta, NULL, NULL);
        }
        for (int r = 0; r < exp_in; r++)
            pair_dst[r] = vec_dot(ue->qtype, ue->w2_ptr + (size_t)r * rb_ff, mid_buf, n_ff_exp);
        return;
    }
    const float *xs[VEC_DOT_MULTI_MAX];
    for (int u0 = 0; u0 < nu; u0 += VEC_DOT_MULTI_MAX) {
        int nc = nu - u0;
        if (nc > VEC_DOT_MULTI_MAX) nc = VEC_DOT_MULTI_MAX;
        for (int c = 0; c < nc; c++)
            xs[c] = z_in + (size_t)ue->tok_idx[u0 + c] * (size_t)exp_in;
        for (int r = 0; r < n_ff_exp; r++) {
            float gv[VEC_DOT_MULTI_MAX], uv[VEC_DOT_MULTI_MAX];
            if (nc == 1) {
                gv[0] = vec_dot(ue->qtype, ue->w1_ptr + (size_t)r * rb_in, xs[0], exp_in);
                uv[0] = vec_dot(ue->qtype, ue->w3_ptr + (size_t)r * rb_in, xs[0], exp_in);
            } else {
                vec_dot_multi(ue->qtype, ue->w1_ptr + (size_t)r * rb_in, xs, nc, exp_in, gv);
                vec_dot_multi(ue->qtype, ue->w3_ptr + (size_t)r * rb_in, xs, nc, exp_in, uv);
            }
            for (int c = 0; c < nc; c++)
                mid_buf[(size_t)c * (size_t)n_ff_exp + (size_t)r] =
                    km_situ_elem(gv[c], uv[c], situ_beta, situ_lin_beta, NULL, NULL);
        }
        const float *ms[VEC_DOT_MULTI_MAX];
        for (int c = 0; c < nc; c++) ms[c] = mid_buf + (size_t)c * (size_t)n_ff_exp;
        for (int r = 0; r < exp_in; r++) {
            float dv[VEC_DOT_MULTI_MAX];
            if (nc == 1)
                dv[0] = vec_dot(ue->qtype, ue->w2_ptr + (size_t)r * rb_ff, ms[0], n_ff_exp);
            else
                vec_dot_multi(ue->qtype, ue->w2_ptr + (size_t)r * rb_ff, ms, nc, n_ff_exp, dv);
            for (int c = 0; c < nc; c++)
                pair_dst[(size_t)(u0 + c) * (size_t)exp_in + (size_t)r] = dv[c];
        }
    }
}

typedef struct {
    int      ui;
    uint64_t offset;
    uint32_t len;
    int      direct_lru_slot; // >= 0 if DMA writes straight into lru_arena
} km_miss_plan;

static int km_cmp_miss_offset(const void *a, const void *b) {
    const km_miss_plan *ma = (const km_miss_plan *)a;
    const km_miss_plan *mb = (const km_miss_plan *)b;
    return (ma->offset > mb->offset) ? 1 : ((ma->offset < mb->offset) ? -1 : (ma->ui - mb->ui));
}

// Dual-stream GPU routed-expert dispatcher (called solely on coordinator tid == 0):
// Stream 1 performs async pinned PCIe Gen 5 x8 HtoD into stage[sb], synchronized via
// disable-timing CUDA events with Stream 0 SM execution into canonical dev_exp_pairs.
static bool km_dispatch_one_gpu_expert(km_rt *rt, km_layer *ly, km_uniq_exp *ue,
                                       const float *z_lat, int exp_in, int *gpu_ord_io) {
    const kimi_shape *s = &rt->s;
    if (km_test_gpu_fail_at > 0 && ++km_test_gpu_exp_seq == km_test_gpu_fail_at) return false;
    if (!ue->w1_ptr && !ue->is_rans_pkt) return false;
    int ord = (*gpu_ord_io)++;
    int sb  = ord & 1;
    uint64_t st_base = rt->dev_exp_stage[sb];
    size_t w1_b = km_exp_row_bytes(ue->qtype, exp_in) * (size_t)s->n_ff_exp;
    size_t w3_b = w1_b;
    size_t w2_b = km_exp_row_bytes(ue->qtype, s->n_ff_exp) * (size_t)exp_in;
    uint64_t w1_d = 0, w3_d = 0, w2_d = 0;
    int nu = ue->n_uses;
    if (nu <= 0 || (nu > 1 && exp_in > 8192)) return false;

    // Wait on Stream 1 until Stream 0 finished prior compute using stage[sb]
    if (ord >= 2) {
        if (!gpu_kimi_wait_event(rt->gpu, 1, 2 + sb)) return false;
        if (nu > 1 && !gpu_kimi_sync_event(rt->gpu, 0 + sb)) return false;
    }

    bool used_stream1 = false;
    bool have_rplan   = false;
    km_gpu_rans_plan rplan;
    if (ue->is_hot && ly->exps_gate_up_hot.dev != 0 && ly->exps_down_hot.dev != 0) {
        uint64_t gu_d = ly->exps_gate_up_hot.dev + (uint64_t)((size_t)ue->slot * (w1_b + w3_b));
        w1_d = gu_d;
        w3_d = gu_d + (uint64_t)w1_b;
        w2_d = ly->exps_down_hot.dev + (uint64_t)((size_t)ue->slot * w2_b);
    } else if (ue->is_hot) {
        if (!gpu_kimi_htod_async(rt->gpu, st_base, ue->w1_ptr, w1_b + w3_b, 1) ||
            !gpu_kimi_htod_async(rt->gpu, st_base + (uint64_t)(w1_b + w3_b), ue->w2_ptr, w2_b, 1))
            return false;
        used_stream1 = true;
        w1_d = st_base;
        w3_d = st_base + (uint64_t)w1_b;
        w2_d = st_base + (uint64_t)(w1_b + w3_b);
    } else if (ue->is_rans_pkt) {
        size_t tot_exp_b = w1_b + w3_b + w2_b;
        if (!km_gpu_stage_rans_async(rt, sb, ue->rans_pkt_ptr, (size_t)ue->rans_pkt_cap,
                                     tot_exp_b, ue->apro_p0_only, st_base, &rplan))
            return false;
        used_stream1 = true;
        have_rplan   = true;
        w1_d = st_base;
        w3_d = st_base + (uint64_t)w1_b;
        w2_d = st_base + (uint64_t)(w1_b + w3_b);
    } else if (ue->lru_mask_p0) {
        size_t tot_exp_b = w1_b + w3_b + w2_b;
        uint8_t *tmp_m = (uint8_t *)malloc(tot_exp_b);
        if (!tmp_m) return false;
        km_dual_e8_copy_plane0_raw(tmp_m, ue->w1_ptr, tot_exp_b);
        bool ok_up = gpu_kimi_htod_async(rt->gpu, st_base, tmp_m, tot_exp_b, 1) &&
                     gpu_kimi_sync_stream(rt->gpu, 1);
        free(tmp_m);
        if (!ok_up) return false;
        w1_d = st_base;
        w3_d = st_base + (uint64_t)w1_b;
        w2_d = st_base + (uint64_t)(w1_b + w3_b);
    } else {
        size_t tot_exp_b = w1_b + w3_b + w2_b;
        if (!gpu_kimi_htod_async(rt->gpu, st_base, ue->w1_ptr, tot_exp_b, 1))
            return false;
        used_stream1 = true;
        w1_d = st_base;
        w3_d = st_base + (uint64_t)w1_b;
        w2_d = st_base + (uint64_t)(w1_b + w3_b);
    }

    uint64_t x_in_d = 0;
    if (nu == 1) {
        x_in_d = rt->dev_x + (uint64_t)((size_t)ue->tok_idx[0] * (size_t)exp_in * sizeof(float));
    } else {
        float *zg = rt->pinned_z_gath[sb];
        for (int u = 0; u < nu; u++) {
            memcpy(zg + (size_t)u * (size_t)exp_in,
                   z_lat + (size_t)ue->tok_idx[u] * (size_t)exp_in,
                   (size_t)exp_in * sizeof(float));
        }
        if (!gpu_kimi_htod_async(rt->gpu, rt->dev_z_gath[sb], zg,
                                 (size_t)nu * (size_t)exp_in * sizeof(float), 1))
            return false;
        used_stream1 = true;
        x_in_d = rt->dev_z_gath[sb];
    }

    if (used_stream1) {
        if (!gpu_kimi_record_event(rt->gpu, 0 + sb, 1) ||
            !gpu_kimi_wait_event(rt->gpu, 0, 0 + sb))
            return false;
    }
    if (have_rplan && !km_gpu_launch_rans_decode(rt, &rplan, st_base))
        return false;

    int qt     = ue->qtype;
    int nff    = s->n_ff_exp;
    int tot_ff = nu * nff;
    float sb_v = s->situ_beta, sl_v = s->situ_linear_beta;
    uint64_t g_d   = rt->dev_tmp1;
    uint64_t up_d  = rt->dev_tmp1 + (uint64_t)((size_t)nu * (size_t)nff * sizeof(float));
    uint64_t m_d   = rt->dev_tmp2;
    uint64_t out_d = rt->dev_exp_pairs + (uint64_t)((size_t)ue->pair_off * (size_t)exp_in * sizeof(float));
    void *as[] = { &g_d,  &up_d, &m_d,  &sb_v,   &sl_v,  &tot_ff };

    if (!km_launch_dev_gemm(rt, w1_d, qt, x_in_d, exp_in, g_d,   nff,    exp_in, nff,    nu, 0.0f) ||
        !km_launch_dev_gemm(rt, w3_d, qt, x_in_d, exp_in, up_d,  nff,    exp_in, nff,    nu, 0.0f) ||
        !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_SITU_MUL, (unsigned)((tot_ff + 255) / 256), 1u, 1u, 256u, 1u, 1u, 0u, 0, as) ||
        !km_launch_dev_gemm(rt, w2_d, qt, m_d,    nff,    out_d, exp_in, nff,    exp_in, nu, 0.0f) ||
        !gpu_kimi_record_event(rt->gpu, 2 + sb, 0))
        return false;

    ue->ran_on_gpu = true;
    return true;
}

typedef struct {
    km_rt        *rt;
    km_layer     *ly;
    int           layer_idx;
    km_uniq_exp  *uniq;
    int           n_uniq;
    const float  *z_lat;
    int           exp_in;
    int           n_ff_exp;
    float         situ_beta;
    float         situ_lin_beta;
    size_t        raw_cold_tot;
    kimi_uring   *layer_ur;
    km_miss_plan *misses;
    int           n_miss;
    bool         *miss_ok;
    int          *n_unpack_used_ptr;
    int          *gpu_ord_ptr;
    bool         *gpu_ok_ptr;

    int           ready_q[256];
    atomic_int    ready_head;
    atomic_int    ready_tail;
    atomic_int    cpu_done_cnt;
    atomic_int    producer_done;
    atomic_int    cpu_failed;
} km_overlap_moe_ctx;

static bool km_consume_one_cpu_exp(km_overlap_moe_ctx *c, int ui, float *mid, float *rot) {
    km_rt *rt = c->rt;
    const kimi_shape *s = &rt->s;
    km_uniq_exp *ue = &c->uniq[ui];
    uint8_t *tmp_up = NULL;
    if (ue->is_rans_pkt) {
        if (!ue->rans_pkt_ptr) return false;
        uint8_t *up_dst = NULL;
        if (ue->unpack_slot >= 0 && rt->rans_unpack_buf) {
            up_dst = rt->rans_unpack_buf + (size_t)ue->unpack_slot * (size_t)s->cold_bundle_stride;
        } else {
            tmp_up = (uint8_t *)malloc((size_t)s->cold_bundle_stride);
            if (!tmp_up) return false;
            up_dst = tmp_up;
        }
        // Pass NULL pool because we are already executing in parallel across all tpool workers
        if (!km_rans_decode_capsule_cpu_ex(ue->rans_pkt_ptr, (size_t)ue->rans_pkt_cap,
                                           c->raw_cold_tot, ue->apro_p0_only, up_dst, NULL)) {
            free(tmp_up);
            return false;
        }
        ue->w1_ptr = up_dst;
        ue->w3_ptr = up_dst + s->cold_w1_bytes;
        ue->w2_ptr = up_dst + s->cold_w1_bytes + s->cold_w3_bytes;
        ue->is_rans_pkt = false;
    } else if (ue->lru_mask_p0) {
        if (!ue->w1_ptr) return false;
        uint8_t *up_dst = NULL;
        if (ue->unpack_slot >= 0 && rt->rans_unpack_buf) {
            up_dst = rt->rans_unpack_buf + (size_t)ue->unpack_slot * (size_t)s->cold_bundle_stride;
        } else {
            tmp_up = (uint8_t *)malloc(c->raw_cold_tot);
            if (!tmp_up) return false;
            up_dst = tmp_up;
        }
        km_dual_e8_copy_plane0_raw(up_dst, ue->w1_ptr, c->raw_cold_tot);
        ue->w1_ptr = up_dst;
        ue->w3_ptr = up_dst + s->cold_w1_bytes;
        ue->w2_ptr = up_dst + s->cold_w1_bytes + s->cold_w3_bytes;
    }
    if (!ue->w1_ptr || !ue->w3_ptr || !ue->w2_ptr) {
        free(tmp_up);
        return false;
    }
    float *pair_dst = rt->exp_pairs_host + (size_t)ue->pair_off * (size_t)c->exp_in;
    km_eval_expert_pairs_cpu(ue, c->z_lat, c->exp_in, c->n_ff_exp,
                             c->situ_beta, c->situ_lin_beta, pair_dst, mid, rot);
    if (tmp_up) {
        ue->w1_ptr = ue->w3_ptr = ue->w2_ptr = NULL;
        free(tmp_up);
    }
    ue->cpu_done = true;
    return true;
}

static void km_overlap_moe_worker(void *arg, int t0, int t1) {
    km_overlap_moe_ctx *c = (km_overlap_moe_ctx *)arg;
    int max_c = (c->exp_in > c->n_ff_exp) ? c->exp_in : c->n_ff_exp;
    float *mid = (float *)malloc((size_t)VEC_DOT_MULTI_MAX * (size_t)c->n_ff_exp * sizeof(float));
    float *rot = (float *)malloc((size_t)VEC_DOT_MULTI_MAX * (size_t)max_c * sizeof(float));
    if (!mid) {
        atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);
    }

    for (int tid = t0; tid < t1; tid++) {
        if (tid == 0) {
            // Coordinator thread (calling thread 0):
            // 1. Dispatch already-resident GPU experts immediately while NVMe DMA runs
            //    (pushing any failed or unlaunched GPU-selected resident expert to ready_q!)
            km_rt *rt = c->rt;
            const kimi_shape *s = &rt->s;
            int ring_cap = rt->uring_ring_cap > 0 ? rt->uring_ring_cap : 128;
            for (int ui = 0; ui < c->n_uniq; ui++) {
                km_uniq_exp *ue = &c->uniq[ui];
                if (!ue->run_on_gpu || (!ue->w1_ptr && !ue->is_rans_pkt)) continue;
                if (!*c->gpu_ok_ptr ||
                    !km_dispatch_one_gpu_expert(rt, c->ly, ue, c->z_lat, c->exp_in,
                                                c->gpu_ord_ptr)) {
                    *c->gpu_ok_ptr = false;
                    ue->ran_on_gpu = false;
                    if ((ue->is_rans_pkt || ue->lru_mask_p0) && ue->unpack_slot < 0 &&
                        rt->rans_unpack_buf && *c->n_unpack_used_ptr < ring_cap)
                        ue->unpack_slot = (*c->n_unpack_used_ptr)++;
                    int qpos = atomic_load_explicit(&c->ready_tail, memory_order_relaxed);
                    c->ready_q[qpos] = ui;
                    atomic_store_explicit(&c->ready_tail, qpos + 1, memory_order_release);
                }
            }

            // 2. Arrival-driven windowed io_uring submission & CQE harvest (128-capsule waves, 0 mmap overflow!)
            for (int w0 = 0; w0 < c->n_miss; w0 += ring_cap) {
                int wn = c->n_miss - w0;
                if (wn > ring_cap) wn = ring_cap;

                // Before wave > 0 reuses uring_stage_buf / rans_unpack_buf, drain wave consumers & Stream 1!
                if (w0 > 0) {
                    int pub_target = atomic_load_explicit(&c->ready_tail, memory_order_relaxed);
                    while (atomic_load_explicit(&c->cpu_done_cnt, memory_order_acquire) < pub_target) {
                        int ch = atomic_load_explicit(&c->ready_head, memory_order_relaxed);
                        int ct = atomic_load_explicit(&c->ready_tail, memory_order_acquire);
                        if (ch < ct &&
                            atomic_compare_exchange_weak_explicit(&c->ready_head, &ch, ch + 1,
                                                                  memory_order_acq_rel, memory_order_relaxed)) {
                            if (!mid || !km_consume_one_cpu_exp(c, c->ready_q[ch], mid, rot))
                                atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);
                            atomic_fetch_add_explicit(&c->cpu_done_cnt, 1, memory_order_release);
                        }
                    }
                    if (rt->on_cuda && *c->gpu_ord_ptr > 0) {
                        if (!gpu_kimi_sync_stream(rt->gpu, 1)) {
                            *c->gpu_ok_ptr = false;
                            (void)gpu_kimi_sync(rt->gpu);
                        }
                    }
                    for (int pk = w0 - ring_cap; pk < w0; pk++) {
                        if (pk < 0) continue;
                        if (c->misses[pk].direct_lru_slot < 0) {
                            km_uniq_exp *pue = &c->uniq[c->misses[pk].ui];
                            pue->w1_ptr = pue->w3_ptr = pue->w2_ptr = NULL;
                            pue->is_rans_pkt  = false;
                            pue->rans_pkt_ptr = NULL;
                            pue->unpack_slot  = -1;
                        }
                    }
                    *c->n_unpack_used_ptr = 0;
                }

                // Sort wave requests by ascending file offset (LBA order) for optimal NVMe throughput
                qsort(c->misses + w0, (size_t)wn, sizeof(km_miss_plan), km_cmp_miss_offset);

                kimi_io_req wreqs[128];
                bool handled[128];
                int32_t res_tag[128];
                for (int k = 0; k < wn; k++) {
                    handled[k] = false;
                    res_tag[k] = -1;
                    const km_miss_plan *mp = &c->misses[w0 + k];
                    uint8_t *dst = NULL;
                    if (mp->direct_lru_slot >= 0 && rt->lru_arena && c->ly->moe_idx >= 0) {
                        dst = rt->lru_arena +
                              ((size_t)rt->lru_layer_off[c->ly->moe_idx] +
                               (size_t)mp->direct_lru_slot) * (size_t)s->cold_bundle_stride;
                    } else {
                        dst = rt->uring_stage_buf + (size_t)k * (size_t)s->cold_bundle_stride;
                    }
                    wreqs[k].offset   = mp->offset;
                    wreqs[k].dst      = dst;
                    wreqs[k].len      = mp->len;
                    wreqs[k].user_tag = (uint32_t)k;
                }

                int sub = (c->layer_ur && rt->uring_stage_buf)
                        ? kimi_uring_submit_reads(c->layer_ur, wreqs, wn) : 0;

                if (sub > 0) {
                    if (rt->async_io) {
                        kimi_io_cqe cqes[128];
                        int got = kimi_uring_harvest(c->layer_ur, cqes, sub, 0);
                        if (got < 0) got = 0;
                        for (int ci = 0; ci < got; ci++) {
                            uint32_t tag = cqes[ci].user_tag;
                            if (tag < (uint32_t)wn) res_tag[tag] = cqes[ci].res;
                        }
                        while (kimi_uring_inflight(c->layer_ur) > 0) {
                            kimi_io_cqe drain[64];
                            int inf = kimi_uring_inflight(c->layer_ur);
                            int want = inf < 64 ? inf : 64;
                            if (kimi_uring_harvest(c->layer_ur, drain, want, want) <= 0) break;
                        }
                        if (kimi_uring_inflight(c->layer_ur) > 0) {
                            kimi_uring_close(c->layer_ur);
                            if (rt->urings && c->ly->cold_part_idx < rt->n_urings)
                                rt->urings[c->ly->cold_part_idx] = NULL;
                            if (rt->uring == c->layer_ur) rt->uring = NULL;
                            atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);
                            break;
                        }
                    } else {
                        // Exact arrival-driven harvest: wake on >= 1 completed capsule and immediately
                        // dispatch to CUDA Dual-Stream or spinning CPU AVX-512 workers!
                        while (kimi_uring_inflight(c->layer_ur) > 0) {
                            kimi_io_cqe cqes[32];
                            int got = kimi_uring_harvest(c->layer_ur, cqes, 32, 1);
                            if (got <= 0) break;

                            for (int ci = 0; ci < got; ci++) {
                                uint32_t tag = cqes[ci].user_tag;
                                if (tag >= (uint32_t)wn || handled[tag]) continue;
                                handled[tag] = true;
                                res_tag[tag] = cqes[ci].res;
                                const km_miss_plan *mp = &c->misses[w0 + (int)tag];
                                km_uniq_exp *ue = &c->uniq[mp->ui];
                                uint64_t rel_off = 0ULL;
                                uint32_t req_len = 0u;
                                km_cold_capsule_loc(s, c->layer_idx, ue->cold_idx, &rel_off, &req_len);
                                bool ok_rd = (cqes[ci].res == (int32_t)wreqs[tag].len);
                                const uint8_t *src = ok_rd
                                                   ? (const uint8_t *)wreqs[tag].dst
                                                   : (c->ly->exps_cold_bundle.host + rel_off);
                                if (!src) {
                                    atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);
                                    continue;
                                }
                                uint32_t eff_len = ok_rd ? wreqs[tag].len : req_len;
                                c->miss_ok[w0 + (int)tag] = ok_rd;
                                if (ok_rd) {
                                    rt->stats.nvme_cold_reads++;
                                    rt->stats.nvme_cold_bytes += (uint64_t)eff_len;
                                }
                                if (s->cold_rans) {
                                    ue->is_rans_pkt  = true;
                                    ue->rans_pkt_ptr = src;
                                    ue->rans_pkt_cap = eff_len;
                                } else {
                                    ue->w1_ptr = src;
                                    ue->w3_ptr = src + s->cold_w1_bytes;
                                    ue->w2_ptr = src + s->cold_w1_bytes + s->cold_w3_bytes;
                                }
                                bool sent_gpu = false;
                                if (ue->run_on_gpu && *c->gpu_ok_ptr) {
                                    if (km_dispatch_one_gpu_expert(rt, c->ly, ue, c->z_lat, c->exp_in,
                                                                   c->gpu_ord_ptr)) {
                                        sent_gpu = true;
                                    } else {
                                        *c->gpu_ok_ptr = false;
                                        ue->ran_on_gpu = false;
                                    }
                                }
                                if (!sent_gpu) {
                                    if (s->cold_rans && rt->rans_unpack_buf && *c->n_unpack_used_ptr < ring_cap)
                                        ue->unpack_slot = (*c->n_unpack_used_ptr)++;
                                    int qpos = atomic_load_explicit(&c->ready_tail, memory_order_relaxed);
                                    c->ready_q[qpos] = mp->ui;
                                    atomic_store_explicit(&c->ready_tail, qpos + 1, memory_order_release);
                                }
                            }
                        }
                        if (kimi_uring_inflight(c->layer_ur) > 0) {
                            kimi_uring_close(c->layer_ur);
                            if (rt->urings && c->ly->cold_part_idx < rt->n_urings)
                                rt->urings[c->ly->cold_part_idx] = NULL;
                            if (rt->uring == c->layer_ur) rt->uring = NULL;
                            atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);
                            break;
                        }
                    }
                }

                // Fallback handling for any unhandled wave entries (async_io deferral or submit error)
                for (int k = 0; k < wn; k++) {
                    if (handled[k]) continue;
                    const km_miss_plan *mp = &c->misses[w0 + k];
                    km_uniq_exp *ue = &c->uniq[mp->ui];
                    bool ok_rd = (res_tag[k] == (int32_t)wreqs[k].len);
                    if (rt->async_io && sub > 0 && !ok_rd) {
                        ue->async_deferred = true;
                        continue;
                    }
                    uint64_t rel_off = 0ULL;
                    uint32_t req_len = 0u;
                    km_cold_capsule_loc(s, c->layer_idx, ue->cold_idx, &rel_off, &req_len);
                    const uint8_t *src = ok_rd
                                       ? (const uint8_t *)wreqs[k].dst
                                       : (c->ly->exps_cold_bundle.host + rel_off);
                    if (!src) {
                        atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);
                        continue;
                    }
                    uint32_t eff_len = ok_rd ? wreqs[k].len : req_len;
                    c->miss_ok[w0 + k] = ok_rd;
                    if (ok_rd) {
                        rt->stats.nvme_cold_reads++;
                        rt->stats.nvme_cold_bytes += (uint64_t)eff_len;
                    }
                    if (s->cold_rans) {
                        ue->is_rans_pkt  = true;
                        ue->rans_pkt_ptr = src;
                        ue->rans_pkt_cap = eff_len;
                    } else {
                        ue->w1_ptr = src;
                        ue->w3_ptr = src + s->cold_w1_bytes;
                        ue->w2_ptr = src + s->cold_w1_bytes + s->cold_w3_bytes;
                    }
                    bool sent_gpu = false;
                    if (ue->run_on_gpu && *c->gpu_ok_ptr) {
                        if (km_dispatch_one_gpu_expert(rt, c->ly, ue, c->z_lat, c->exp_in,
                                                       c->gpu_ord_ptr)) {
                            sent_gpu = true;
                        } else {
                            *c->gpu_ok_ptr = false;
                            ue->ran_on_gpu = false;
                        }
                    }
                    if (!sent_gpu) {
                        if (s->cold_rans && rt->rans_unpack_buf && *c->n_unpack_used_ptr < ring_cap)
                            ue->unpack_slot = (*c->n_unpack_used_ptr)++;
                        int qpos = atomic_load_explicit(&c->ready_tail, memory_order_relaxed);
                        c->ready_q[qpos] = mp->ui;
                        atomic_store_explicit(&c->ready_tail, qpos + 1, memory_order_release);
                    }
                }
            }
            atomic_store_explicit(&c->producer_done, 1, memory_order_release);
        }

        // Dynamic lock-free work-stealing loop (all threads 0 .. nth-1 participate!)
        for (;;) {
            int ch = atomic_load_explicit(&c->ready_head, memory_order_relaxed);
            int ct = atomic_load_explicit(&c->ready_tail, memory_order_acquire);
            if (ch < ct) {
                if (atomic_compare_exchange_weak_explicit(&c->ready_head, &ch, ch + 1,
                                                          memory_order_acq_rel, memory_order_relaxed)) {
                    if (!mid || !km_consume_one_cpu_exp(c, c->ready_q[ch], mid, rot))
                        atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);
                    atomic_fetch_add_explicit(&c->cpu_done_cnt, 1, memory_order_release);
                }
                continue;
            }
            if (atomic_load_explicit(&c->producer_done, memory_order_acquire)) {
                if (atomic_load_explicit(&c->ready_head, memory_order_relaxed) >=
                    atomic_load_explicit(&c->ready_tail, memory_order_acquire))
                    break;
            }
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }
    }
    free(rot);
    free(mid);
}

static int km_lru_find_readonly(const km_rt *rt, int moe_idx, int cold_idx) {
    if (moe_idx < 0 || moe_idx >= rt->s.n_moe_blocks || !rt->lru_meta) return -1;
    int cap = rt->lru_layer_cap[moe_idx];
    if (cap <= 0) return -1;
    const km_lru_meta *ml = &rt->lru_meta[rt->lru_layer_off[moe_idx]];
    for (int s = 0; s < cap; s++) {
        if (ml[s].cold_idx == cold_idx) return s;
    }
    return -1;
}

static int km_lru_lookup(km_rt *rt, int moe_idx, int cold_idx) {
    int s = km_lru_find_readonly(rt, moe_idx, cold_idx);
    if (s >= 0) {
        rt->lru_meta[rt->lru_layer_off[moe_idx] + s].last_stamp = ++rt->lru_clock;
    }
    return s;
}

static int km_cache_pick_victim(const km_rt *rt, int moe_idx, int cand_cold_idx,
                                const bool *busy_slot) {
    if (moe_idx < 0 || moe_idx >= rt->s.n_moe_blocks || !rt->lru_meta || !rt->lru_arena)
        return -1;
    int cap = rt->lru_layer_cap[moe_idx];
    if (cap <= 0) return -1;
    const km_lru_meta *ml = &rt->lru_meta[rt->lru_layer_off[moe_idx]];
    const float *fm = rt->lru_freq ? &rt->lru_freq[(size_t)moe_idx * KIMI_MAX_EXPERTS] : NULL;
    int best_s = -1;
    double best_sc = 1e30;
    for (int s = 0; s < cap; s++) {
        if (busy_slot && busy_slot[s]) continue;
        if (ml[s].cold_idx < 0) return s;
        double f_res = (fm && ml[s].cold_idx < KIMI_MAX_EXPERTS) ? (double)fm[ml[s].cold_idx] : 0.0;
        double sc = f_res + 1e-9 * (double)ml[s].last_stamp;
        if (sc < best_sc) { best_sc = sc; best_s = s; }
    }
    if (best_s >= 0 && fm && cand_cold_idx >= 0 && cand_cold_idx < KIMI_MAX_EXPERTS) {
        int v_cidx = ml[best_s].cold_idx;
        double f_cand = (double)fm[cand_cold_idx];
        double f_vict = (v_cidx >= 0 && v_cidx < KIMI_MAX_EXPERTS) ? (double)fm[v_cidx] : 0.0;
        if (f_cand + 0.05 < f_vict) return -1;
    }
    return best_s;
}

static uint8_t *km_lru_insert(km_rt *rt, int moe_idx, int cold_idx) {
    int victim = km_cache_pick_victim(rt, moe_idx, cold_idx, NULL);
    if (victim < 0) return NULL;
    km_lru_meta *ml = &rt->lru_meta[rt->lru_layer_off[moe_idx]];
    ml[victim].cold_idx   = cold_idx;
    ml[victim].last_stamp = ++rt->lru_clock;
    return rt->lru_arena + ((size_t)rt->lru_layer_off[moe_idx] + (size_t)victim) *
                           (size_t)rt->s.cold_bundle_stride;
}

// PSR (arXiv:2610.34721) Deterministic History-Only Logical Cache R_l helpers
// (pure function of committed token routing history; lowest-ID tie-break, 0 timing jitter!).
static inline bool km_psr_contains(const km_rt *rt, int moe_idx, int cold_idx) {
    if (!rt->psr_slots || moe_idx < 0 || cold_idx < 0 || rt->psr_cap <= 0) return false;
    const int16_t *ps = rt->psr_slots + (size_t)moe_idx * KM_PSR_MAX_SLOTS;
    for (int s = 0; s < rt->psr_cap; s++) {
        if ((int)ps[s] == cold_idx) return true;
    }
    return false;
}

static inline void km_psr_touch(km_rt *rt, int moe_idx, int cold_idx) {
    if (!rt->psr_slots || !rt->psr_stamps || moe_idx < 0 || cold_idx < 0 || rt->psr_cap <= 0)
        return;
    int16_t  *ps = rt->psr_slots  + (size_t)moe_idx * KM_PSR_MAX_SLOTS;
    uint64_t *pt = rt->psr_stamps + (size_t)moe_idx * KM_PSR_MAX_SLOTS;
    rt->psr_total[0]++;
    for (int s = 0; s < rt->psr_cap; s++) {
        if ((int)ps[s] == cold_idx) {
            pt[s] = ++rt->psr_clock[0];
            rt->psr_hits[0]++;
            return;
        }
    }
    int victim = 0;
    for (int s = 0; s < rt->psr_cap; s++) {
        if (ps[s] < 0) { victim = s; break; }
        if (pt[s] < pt[victim] || (pt[s] == pt[victim] && ps[s] > ps[victim]))
            victim = s;
    }
    ps[victim] = (int16_t)cold_idx;
    pt[victim] = ++rt->psr_clock[0];
}

// SeqMoE (arXiv:2609.12978) Multi-Layer Cross-Shard Lookahead Prefetch Drain & Submit
static void km_seqmoe_drain(km_rt *rt, bool commit_to_lru, tpool *tp) {
    if (!rt->seqmoe_active) return;
    kimi_uring *sur = (rt->urings && rt->seqmoe_part_idx < rt->n_urings)
                    ? rt->urings[rt->seqmoe_part_idx] : NULL;
    bool ok_tag[KM_SEQMOE_SLOTS] = {false};
    if (sur) {
        while (kimi_uring_inflight(sur) > 0) {
            kimi_io_cqe cqes[KM_SEQMOE_SLOTS];
            int inf = kimi_uring_inflight(sur);
            int want = inf < KM_SEQMOE_SLOTS ? inf : KM_SEQMOE_SLOTS;
            int got = kimi_uring_harvest(sur, cqes, want, 1);
            if (got <= 0) break;
            for (int i = 0; i < got; i++) {
                uint32_t tag = cqes[i].user_tag;
                if (tag < (uint32_t)rt->seqmoe_n && cqes[i].res == (int32_t)rt->seqmoe_len[tag]) {
                    ok_tag[tag] = true;
                    rt->stats.nvme_cold_reads++;
                    rt->stats.nvme_cold_bytes += (uint64_t)rt->seqmoe_len[tag];
                }
            }
        }
        if (kimi_uring_inflight(sur) > 0) {
            kimi_uring_close(sur);
            rt->urings[rt->seqmoe_part_idx] = NULL;
            if (rt->uring == sur) rt->uring = NULL;
            commit_to_lru = false;
        }
    }
    if (commit_to_lru && rt->seqmoe_buf && rt->seqmoe_target_layer >= 0 &&
        rt->seqmoe_target_layer < rt->s.n_layers) {
        int mi = rt->layers[rt->seqmoe_target_layer].moe_idx;
        if (mi >= 0 && rt->lru_layer_cap[mi] > 0 && rt->lru_meta && rt->lru_arena) {
            size_t raw_tot = (size_t)(rt->s.cold_w1_bytes + rt->s.cold_w3_bytes + rt->s.cold_w2_bytes);
            km_lru_meta *ml = &rt->lru_meta[rt->lru_layer_off[mi]];
            for (int k = 0; k < rt->seqmoe_n; k++) {
                if (!ok_tag[k]) continue;
                int cidx = rt->seqmoe_cidx[k];
                if (km_lru_find_readonly(rt, mi, cidx) >= 0) continue;
                int victim = km_cache_pick_victim(rt, mi, cidx, NULL);
                if (victim < 0) continue;
                uint8_t *dst = rt->lru_arena +
                               ((size_t)rt->lru_layer_off[mi] + (size_t)victim) *
                               (size_t)rt->s.cold_bundle_stride;
                const uint8_t *src = rt->seqmoe_buf + (size_t)k * (size_t)rt->s.cold_bundle_stride;
                if (rt->s.cold_rans) {
                    ml[victim].cold_idx = -1;
                    if (km_rans_decode_capsule_cpu_ex(src, (size_t)rt->seqmoe_len[k],
                                                      raw_tot, false, dst, tp)) {
                        ml[victim].cold_idx   = cidx;
                        ml[victim].last_stamp = ++rt->lru_clock;
                    }
                } else {
                    memcpy(dst, src, raw_tot);
                    ml[victim].cold_idx   = cidx;
                    ml[victim].last_stamp = ++rt->lru_clock;
                }
            }
        }
    }
    rt->seqmoe_active = false;
    rt->seqmoe_n = 0;
}

static void km_seqmoe_maybe_prefetch(km_rt *rt, int cur_layer) {
    if (rt->seqmoe_active || !rt->seqmoe_on || !rt->seqmoe_buf || !rt->urings ||
        rt->n_urings <= 1 || rt->async_io ||
        rt->lru_total_slots <= 0 || !rt->lru_freq)
        return;
    uint32_t cur_part = rt->layers[cur_layer].cold_part_idx;
    for (int la = cur_layer + 2; la <= cur_layer + 5 && la < rt->s.n_layers; la++) {
        const km_layer *lya = &rt->layers[la];
        if (lya->ffn != 'M' || lya->moe_idx < 0) continue;
        if (lya->cold_part_idx == cur_part || lya->cold_part_idx >= rt->n_urings) continue;
        kimi_uring *ura = rt->urings[lya->cold_part_idx];
        if (!ura || kimi_uring_inflight(ura) > 0) continue;
        int mi = lya->moe_idx;
        int cap_m = rt->lru_layer_cap[mi];
        int n_cold_l = rt->s.n_expert - (int)rt->s.file_hot[la];
        if (cap_m <= 0 || n_cold_l <= 0) continue;
        const float *fm = rt->lru_freq + (size_t)mi * KIMI_MAX_EXPERTS;
        int want = cap_m < KM_SEQMOE_SLOTS ? cap_m : KM_SEQMOE_SLOTS;
        int picks[KM_SEQMOE_SLOTS];
        int np = 0;
        for (int s_i = 0; s_i < want; s_i++) {
            int best_e = -1;
            float best_f = 0.5f;
            for (int e = 0; e < n_cold_l; e++) {
                if (fm[e] <= best_f) continue;
                bool dup = false;
                for (int j = 0; j < np; j++) if (picks[j] == e) { dup = true; break; }
                if (dup || km_lru_find_readonly(rt, mi, e) >= 0) continue;
                best_f = fm[e];
                best_e = e;
            }
            if (best_e < 0) break;
            picks[np++] = best_e;
        }
        if (np <= 0) continue;
        // Sort ascending by cold_idx for sequential LBA merge on lookahead shard
        for (int a = 1; a < np; a++) {
            int kv = picks[a], b = a - 1;
            while (b >= 0 && picks[b] > kv) { picks[b + 1] = picks[b]; b--; }
            picks[b + 1] = kv;
        }
        kimi_io_req reqs[KM_SEQMOE_SLOTS];
        int nr = 0;
        for (int k = 0; k < np; k++) {
            uint64_t rel_off = 0ULL;
            uint32_t req_len = 0u;
            km_cold_capsule_loc(&rt->s, la, picks[k], &rel_off, &req_len);
            if (req_len == 0u || req_len > rt->s.cold_bundle_stride) continue;
            reqs[nr].offset   = lya->cold_file_abs_off + rel_off;
            reqs[nr].dst      = rt->seqmoe_buf + (size_t)nr * (size_t)rt->s.cold_bundle_stride;
            reqs[nr].len      = req_len;
            reqs[nr].user_tag = (uint32_t)nr;
            rt->seqmoe_cidx[nr] = picks[k];
            rt->seqmoe_len[nr]  = req_len;
            nr++;
        }
        if (nr > 0 && kimi_uring_submit_reads(ura, reqs, nr) > 0) {
            rt->seqmoe_active       = true;
            rt->seqmoe_target_layer = la;
            rt->seqmoe_part_idx     = lya->cold_part_idx;
            rt->seqmoe_n            = nr;
        }
        break;
    }
}

static bool km_run_latent_moe_chunk(model_t *m, km_rt *rt, int l, km_layer *ly,
                                    const float *x_ffn_norm, float *mlp_out,
                                    int T, bool record_psr_rows) {
    const kimi_shape *s = &rt->s;
    int D = s->n_embd;
    int E = s->n_expert;
    int K = s->n_expert_used;
    int exp_in = s->moe_latent > 0 ? s->moe_latent : D;

    float *scr = rt->scratch_host;
    float *gate_logits = scr; scr += (size_t)T * (size_t)E;
    float *z_lat       = scr; scr += (size_t)T * (size_t)exp_in;
    float *lat_sum     = scr; scr += (size_t)T * (size_t)exp_in;
    float *shexp_g     = scr; scr += (size_t)T * (size_t)s->n_ff_shexp;
    float *shexp_u     = scr; scr += (size_t)T * (size_t)s->n_ff_shexp;
    float *shexp_gpu_y = scr; scr += (size_t)T * (size_t)D;

    // 1. Router gate + optional LatentMoE down_proj (batched in 1 HtoD + 1 sync on CUDA!)
    if (s->moe_latent > 0) {
        const km_mv_proj moe_in_projs[2] = {
            { &ly->ffn_gate_inp,    gate_logits, E,      -1, -1 },
            { &ly->ffn_latent_down, z_lat,       exp_in, -1, -1 },
        };
        if (!km_matvec_group(m, rt, x_ffn_norm, D, T, moe_in_projs, 2))
            return false;
    } else {
        if (!km_matvec(m, rt, &ly->ffn_gate_inp, x_ffn_norm, gate_logits, D, E, T, 0.0f, -1, -1))
            return false;
        memcpy(z_lat, x_ffn_norm, (size_t)T * (size_t)D * sizeof(float));
    }

    // Build inverse permutation orig_e -> physical slot
    uint16_t inv_perm[KIMI_MAX_EXPERTS];
    const uint16_t *pl = &s->perm[l * E];
    for (int slot = 0; slot < E; slot++) inv_perm[pl[slot]] = (uint16_t)slot;

    const float *bias = (const float *)ly->exp_probs_b.host;
    int file_hot = (int)s->file_hot[l];
    float *freq_m = (rt->lru_freq && ly->moe_idx >= 0)
                  ? &rt->lru_freq[(size_t)ly->moe_idx * KIMI_MAX_EXPERTS] : NULL;
    if (freq_m) {
        int n_cold_l = E - file_hot;
        for (int c = 0; c < n_cold_l && c < KIMI_MAX_EXPERTS; c++) freq_m[c] *= 0.985f;
    }

    // 2. Top-K Sigmoid + e_score_correction_bias routing + optional CED-MoE cold deferral
    km_uniq_exp uniq[256];
    int n_uniq = 0;
    int slot_to_uniq[2 * KIMI_MAX_EXPERTS];
    for (int e = 0; e < 2 * E; e++) slot_to_uniq[e] = -1;
    int   tok_npicks[16];
    int   tok_pick_ui[16][16];
    int   tok_pick_u[16][16];
    float tok_pick_w[16][16];
    memset(tok_npicks, 0, sizeof(tok_npicks));

    for (int t = 0; t < T; t++) {
        const float *gl = gate_logits + (size_t)t * (size_t)E;
        int   top_e[64];
        float top_sel[64];
        float top_raw[64];
        int kk = K <= 64 ? K : 64;
        for (int i = 0; i < kk; i++) { top_e[i] = -1; top_sel[i] = -1e30f; top_raw[i] = 0.0f; }

        for (int e = 0; e < E; e++) {
            float raw_p = km_sigmoid(gl[e]);
            float sel_p = raw_p + bias[e];
            if (rt->psr_tau > 0.0f) {
                int slot_e = (int)inv_perm[e];
                if (slot_e < file_hot || km_psr_contains(rt, ly->moe_idx, slot_e - file_hot))
                    sel_p += rt->psr_tau;
            }
            if (sel_p > top_sel[kk - 1]) {
                int p_i = kk - 1;
                while (p_i > 0 && sel_p > top_sel[p_i - 1]) {
                    top_sel[p_i] = top_sel[p_i - 1];
                    top_raw[p_i] = top_raw[p_i - 1];
                    top_e[p_i]   = top_e[p_i - 1];
                    p_i--;
                }
                top_sel[p_i] = sel_p;
                top_raw[p_i] = raw_p;
                top_e[p_i]   = e;
            }
        }

        float w_norm = 1.0f;
        if (s->expert_weights_norm) {
            float sum_raw = 0.0f;
            for (int i = 0; i < kk; i++) sum_raw += top_raw[i];
            if (sum_raw > 1e-20f) w_norm = 1.0f / sum_raw;
        }
        float weights[64];
        for (int i = 0; i < kk; i++) weights[i] = top_raw[i] * w_norm * s->routed_scale;

        for (int i = 1; i < kk; i++) {
            float kw = weights[i];
            int ke = top_e[i];
            int j = i - 1;
            while (j >= 0 && weights[j] < kw) {
                weights[j + 1] = weights[j];
                top_e[j + 1]   = top_e[j];
                j--;
            }
            weights[j + 1] = kw;
            top_e[j + 1]   = ke;
        }

        int16_t *psr_rec = (record_psr_rows && rt->psr_replay_cidx &&
                            ly->moe_idx >= 0 && t < KIMI_MAX_VERIFY_ROWS)
                         ? &rt->psr_replay_cidx[((size_t)t * (size_t)s->n_moe_blocks +
                                                 (size_t)ly->moe_idx) * 17u]
                         : NULL;
        if (psr_rec) psr_rec[0] = 0;

        float prefix_mass = 0.0f;
        for (int i = 0; i < kk; i++) {
            int orig_e = top_e[i];
            if (orig_e < 0) continue;
            float wi = weights[i];
            prefix_mass += wi;
            int slot = (int)inv_perm[orig_e];
            bool is_hot = slot < file_hot;
            int cold_idx = slot - file_hot;
            bool was_in_psr = !is_hot && cold_idx >= 0 && km_psr_contains(rt, ly->moe_idx, cold_idx);
            if (rt->ced_theta > 0.0f && i > 0 && !is_hot && !was_in_psr) {
                float share = prefix_mass > 1e-20f ? (wi / prefix_mass) : 0.0f;
                if (share < rt->ced_theta) {
                    rt->stats.ced_deferred_slots++;
                    continue;
                }
            }
            uint32_t apro_p0_len = 0u;
            bool tok_p0 = !is_hot && km_apro_want_plane0(rt, s, ly, l, cold_idx, was_in_psr, wi, &apro_p0_len);
            // APRO-MoE (arXiv:2612.16084): rank DDR5 cache retention by cumulative router Gate-Mass!
            if (!is_hot && freq_m && cold_idx >= 0 && cold_idx < KIMI_MAX_EXPERTS)
                freq_m[cold_idx] += 10.0f * wi;
            if (!is_hot && cold_idx >= 0) {
                km_psr_touch(rt, ly->moe_idx, cold_idx);
                if (psr_rec && psr_rec[0] < 16) {
                    int pc = ++psr_rec[0];
                    psr_rec[pc] = (int16_t)cold_idx;
                }
            }

            int ukey = (slot << 1) | (tok_p0 ? 1 : 0);
            int ui = slot_to_uniq[ukey];
            if (ui < 0) {
                if (n_uniq >= 256) continue;
                ui = n_uniq++;
                slot_to_uniq[ukey] = ui;
                memset(&uniq[ui], 0, sizeof(uniq[ui]));
                uniq[ui].slot         = slot;
                uniq[ui].is_hot       = is_hot;
                uniq[ui].apro_p0_only = tok_p0;
                uniq[ui].cold_idx     = cold_idx;
                uniq[ui].direct_lru_s = -1;
                uniq[ui].unpack_slot  = -1;
                uniq[ui].qtype        = is_hot ? (int)s->hot_exp_type[l] : (int)s->cold_exp_type[l];
            }
            if (wi > uniq[ui].max_w) uniq[ui].max_w = wi;
            if (uniq[ui].n_uses < 16) {
                int u = uniq[ui].n_uses++;
                uniq[ui].tok_idx[u] = t;
                uniq[ui].tok_w[u]   = wi;
                if (tok_npicks[t] < 16) {
                    int pk = tok_npicks[t]++;
                    tok_pick_ui[t][pk] = ui;
                    tok_pick_u[t][pk]  = u;
                    tok_pick_w[t][pk]  = wi;
                }
            }
        }
    }

    // 3. Partition FreeToken q*, assign canonical pair offsets, and plan Zero-Copy Direct-to-LRU I/O!
    uint32_t gpu_thr = (rt->on_cuda && rt->pcie_frac > 0.0f)
                     ? (uint32_t)roundf(rt->pcie_frac * 1024.0f) : 0u;
    int total_pairs = 0;
    int n_gpu_exp = 0, n_cpu_exp = 0;
    km_miss_plan misses[256];
    int miss_orig_uis[256];
    bool miss_ok[256];
    memset(miss_ok, 0, sizeof(miss_ok));
    int n_miss = 0;
    int n_unpack_used = 0;
    size_t raw_cold_tot = (size_t)(s->cold_w1_bytes + s->cold_w3_bytes + s->cold_w2_bytes);
    kimi_uring *layer_ur = (rt->urings && ly->cold_part_idx < rt->n_urings)
                         ? rt->urings[ly->cold_part_idx] : rt->uring;

    int lru_cap = (ly->moe_idx >= 0) ? rt->lru_layer_cap[ly->moe_idx] : 0;
    int lru_off = (ly->moe_idx >= 0) ? rt->lru_layer_off[ly->moe_idx] : 0;
    bool *lru_hit_slot = lru_cap > 0 ? (bool *)calloc((size_t)lru_cap, sizeof(bool)) : NULL;

    int init_cpu_q[256];
    int n_init_cpu = 0;

    for (int ui = 0; ui < n_uniq; ui++) {
        km_uniq_exp *ue = &uniq[ui];
        ue->pair_off = total_pairs;
        total_pairs += ue->n_uses;

        bool hot_on_dev = ue->is_hot && ly->exps_gate_up_hot.dev != 0 && ly->exps_down_hot.dev != 0;
        bool high_invoc = (T >= 4 && ue->n_uses >= 4 && rt->pcie_frac > 0.0f);
        uint32_t h10 = (uint32_t)((((uint64_t)(uint32_t)ue->slot + 1ULL) * 2654435761ULL >> 22) & 1023ULL);
        ue->run_on_gpu = rt->on_cuda && (hot_on_dev || rt->pcie_frac >= 1.0f || high_invoc || h10 < gpu_thr);
        if (ue->run_on_gpu) n_gpu_exp++;
        else n_cpu_exp++;

        if (ue->is_hot) {
            rt->stats.hot_vram_hits++;
            size_t w1_b = ggml_row_size(ue->qtype, (int64_t)exp_in) * (size_t)s->n_ff_exp;
            size_t gu_slice = 2u * w1_b;
            size_t dn_slice = ggml_row_size(ue->qtype, (int64_t)s->n_ff_exp) * (size_t)exp_in;
            const uint8_t *gu_base = ly->exps_gate_up_hot.host + (size_t)ue->slot * gu_slice;
            ue->w1_ptr = gu_base;
            ue->w3_ptr = gu_base + w1_b;
            ue->w2_ptr = ly->exps_down_hot.host + (size_t)ue->slot * dn_slice;
            if (!ue->run_on_gpu) init_cpu_q[n_init_cpu++] = ui;
        } else {
            int lru_s = km_lru_lookup(rt, ly->moe_idx, ue->cold_idx);
            if (lru_s >= 0) {
                rt->stats.ddr5_lru_hits++;
                if (lru_hit_slot) lru_hit_slot[lru_s] = true;
                const uint8_t *rec = rt->lru_arena +
                    ((size_t)lru_off + (size_t)lru_s) *
                    (size_t)s->cold_bundle_stride;
                ue->w1_ptr = rec;
                ue->w3_ptr = rec + s->cold_w1_bytes;
                ue->w2_ptr = rec + s->cold_w1_bytes + s->cold_w3_bytes;
                ue->lru_mask_p0 = ue->apro_p0_only;
                if (ue->lru_mask_p0 && !ue->run_on_gpu && rt->rans_unpack_buf &&
                    n_unpack_used < rt->uring_ring_cap)
                    ue->unpack_slot = n_unpack_used++;
                if (!ue->run_on_gpu) init_cpu_q[n_init_cpu++] = ui;
            } else if (layer_ur && rt->uring_stage_buf) {
                uint64_t rel_off = 0ULL;
                uint32_t req_len = 0u;
                km_cold_capsule_loc(s, l, ue->cold_idx, &rel_off, &req_len);
                if (ue->apro_p0_only && ly->exps_cold_bundle.host) {
                    km_rans_hdr rh;
                    memcpy(&rh, ly->exps_cold_bundle.host + rel_off, 32u);
                    if (rh.magic == KM_RANS_MAGIC_COMP && rh.plane_mode == 2u && rh.plane1_off > 32u) {
                        uint32_t p0_4k = (rh.plane1_off + 4095u) & ~4095u;
                        if (p0_4k > 0u && p0_4k <= req_len) req_len = p0_4k;
                    }
                }
                misses[n_miss].ui              = ui;
                misses[n_miss].offset          = ly->cold_file_abs_off + rel_off;
                misses[n_miss].len             = req_len;
                misses[n_miss].direct_lru_slot = -1;
                miss_orig_uis[n_miss]          = ui;
                n_miss++;
            } else {
                uint64_t rel_off = 0ULL;
                uint32_t req_len = 0u;
                km_cold_capsule_loc(s, l, ue->cold_idx, &rel_off, &req_len);
                const uint8_t *rec = ly->exps_cold_bundle.host + rel_off;
                if (s->cold_rans) {
                    ue->is_rans_pkt  = true;
                    ue->rans_pkt_ptr = rec;
                    ue->rans_pkt_cap = req_len;
                    if (!ue->run_on_gpu && rt->rans_unpack_buf && n_unpack_used < rt->uring_ring_cap)
                        ue->unpack_slot = n_unpack_used++;
                } else {
                    ue->w1_ptr = rec;
                    ue->w3_ptr = rec + s->cold_w1_bytes;
                    ue->w2_ptr = rec + s->cold_w1_bytes + s->cold_w3_bytes;
                }
                if (!ue->run_on_gpu) init_cpu_q[n_init_cpu++] = ui;
            }
        }
    }

    // Zero-Copy Direct-to-LRU victim binding with W-TinyLFU frequency admission:
    // Evaluate misses in descending W-TinyLFU frequency order so recurring experts win
    // idle cache slots directly via O_DIRECT DMA (0 memcpy!) while 1-hit outliers are bypassed!
    if (!s->cold_rans && !rt->async_io && lru_cap > 0 && n_miss > 0 && lru_hit_slot && rt->lru_meta) {
        km_lru_meta *ml = &rt->lru_meta[lru_off];
        bool *busy_slot = (bool *)calloc((size_t)lru_cap, sizeof(bool));
        if (busy_slot) {
            memcpy(busy_slot, lru_hit_slot, (size_t)lru_cap * sizeof(bool));
            int ord_m[256];
            for (int m_i = 0; m_i < n_miss; m_i++) ord_m[m_i] = m_i;
            if (freq_m) {
                for (int a = 1; a < n_miss; a++) {
                    int kv = ord_m[a];
                    float fk = freq_m[uniq[misses[kv].ui].cold_idx];
                    int b = a - 1;
                    while (b >= 0 && freq_m[uniq[misses[ord_m[b]].ui].cold_idx] < fk) {
                        ord_m[b + 1] = ord_m[b];
                        b--;
                    }
                    ord_m[b + 1] = kv;
                }
            }
            for (int r_i = 0; r_i < n_miss; r_i++) {
                int m_i = ord_m[r_i];
                int cidx = uniq[misses[m_i].ui].cold_idx;
                int best_s = km_cache_pick_victim(rt, ly->moe_idx, cidx, busy_slot);
                if (best_s >= 0) {
                    busy_slot[best_s] = true;
                    ml[best_s].cold_idx = -1;
                    misses[m_i].direct_lru_slot = best_s;
                    uniq[misses[m_i].ui].direct_lru_s = best_s;
                }
            }
            free(busy_slot);
        }
    }
    free(lru_hit_slot);

    rt->stats.ddr5_gpu_split += (uint64_t)n_gpu_exp;
    rt->stats.ddr5_cpu_split += (uint64_t)n_cpu_exp;

    // 4. Upload z_lat to GPU & launch GPU Shared Experts concurrently before NVMe harvest!
    bool gpu_ok = rt->on_cuda && (km_test_gpu_fail_at != 0);
    if (gpu_ok && n_gpu_exp > 0) {
        if (!gpu_kimi_htod_async(rt->gpu, rt->dev_x, z_lat,
                                 (size_t)T * (size_t)exp_in * sizeof(float), 0))
            gpu_ok = false;
    }
    bool shexp_on_gpu = false;
    if (gpu_ok && m->lora == NULL && s->n_ff_shexp > 0 && T <= 16 &&
        ly->ffn_gate_shexp.dev != 0 && ly->ffn_up_shexp.dev != 0 && ly->ffn_down_shexp.dev != 0) {
        int nsh = s->n_ff_shexp;
        int tot_sh = T * nsh;
        uint64_t sx_d  = rt->dev_shexp_buf;
        uint64_t sg_d  = sx_d + (uint64_t)((size_t)T * (size_t)D * sizeof(float));
        uint64_t su_d  = sg_d + (uint64_t)((size_t)tot_sh * sizeof(float));
        uint64_t sy_d  = su_d + (uint64_t)((size_t)tot_sh * sizeof(float));
        uint64_t wg_d  = ly->ffn_gate_shexp.dev, wu_d = ly->ffn_up_shexp.dev, wd_d = ly->ffn_down_shexp.dev;
        int tg = ly->ffn_gate_shexp.type, tu = ly->ffn_up_shexp.type, td = ly->ffn_down_shexp.type;
        float sb_v = s->situ_beta, sl_v = s->situ_linear_beta;
        void *as[] = { &sg_d, &su_d, &sg_d, &sb_v, &sl_v, &tot_sh };
        if (gpu_kimi_htod_async(rt->gpu, sx_d, x_ffn_norm, (size_t)T * (size_t)D * sizeof(float), 0) &&
            km_launch_dev_gemm(rt, wg_d, tg, sx_d, D,   sg_d, nsh, D,   nsh, T, 0.0f) &&
            km_launch_dev_gemm(rt, wu_d, tu, sx_d, D,   su_d, nsh, D,   nsh, T, 0.0f) &&
            gpu_kimi_launch(rt->gpu, GPU_KIMI_K_SITU_MUL, (unsigned)((tot_sh + 255) / 256), 1u, 1u, 256u, 1u, 1u, 0u, 0, as) &&
            km_launch_dev_gemm(rt, wd_d, td, sg_d, nsh, sy_d, D,   nsh, D,   T, 0.0f)) {
            shexp_on_gpu = true;
        }
    }

    // 5. Execute overlapped NVMe io_uring + Dual-Stream CUDA + Work-Stealing CPU pool!
    int gpu_ord = 0;
    int nth = m->tp ? tpool_size(m->tp) : 1;
    if (nth < 1) nth = 1;

    km_overlap_moe_ctx octx;
    memset(&octx, 0, sizeof(octx));
    octx.rt               = rt;
    octx.ly               = ly;
    octx.layer_idx        = l;
    octx.uniq             = uniq;
    octx.n_uniq           = n_uniq;
    octx.z_lat            = z_lat;
    octx.exp_in           = exp_in;
    octx.n_ff_exp         = s->n_ff_exp;
    octx.situ_beta        = s->situ_beta;
    octx.situ_lin_beta    = s->situ_linear_beta;
    octx.raw_cold_tot     = raw_cold_tot;
    octx.layer_ur         = layer_ur;
    octx.misses           = misses;
    octx.n_miss           = n_miss;
    octx.miss_ok          = miss_ok;
    octx.n_unpack_used_ptr = &n_unpack_used;
    octx.gpu_ord_ptr      = &gpu_ord;
    octx.gpu_ok_ptr       = &gpu_ok;
    for (int i = 0; i < n_init_cpu; i++) octx.ready_q[i] = init_cpu_q[i];
    atomic_init(&octx.ready_head, 0);
    atomic_init(&octx.ready_tail, n_init_cpu);
    atomic_init(&octx.cpu_done_cnt, 0);
    atomic_init(&octx.producer_done, 0);
    atomic_init(&octx.cpu_failed, 0);

    if (m->tp && nth > 1)
        tpool_run(m->tp, km_overlap_moe_worker, &octx, nth);
    else
        km_overlap_moe_worker(&octx, 0, 1);

    if (atomic_load_explicit(&octx.cpu_failed, memory_order_relaxed)) {
        if (rt->on_cuda) {
            (void)gpu_kimi_sync(rt->gpu);
            rt->rans_err_armed = false;
        }
        return false;
    }

    if (gpu_ok && gpu_ord > 0 && total_pairs > 0) {
        if (!km_gpu_verify_rans_err(rt) ||
            !gpu_kimi_dtoh(rt->gpu, rt->gpu_pairs_host, rt->dev_exp_pairs,
                           (size_t)total_pairs * (size_t)exp_in * sizeof(float)))
            gpu_ok = false;
    } else if (gpu_ok && rt->rans_err_armed) {
        if (!km_gpu_verify_rans_err(rt)) gpu_ok = false;
    }

    // Check GPU fallback after draining device streams & re-resolving immutable cold GGUF weights
    if (rt->on_cuda && !gpu_ok) {
        (void)gpu_kimi_sync(rt->gpu);
        rt->rans_err_armed = false;
        const char *fb = getenv("RUNNER_GPU_FALLBACK");
        if (fb && !strcmp(fb, "fail")) {
            fprintf(stderr, "error: kimi CUDA expert evaluation failed (RUNNER_GPU_FALLBACK=fail)\n");
            exit(3);
        }
        fprintf(stderr, "warning: kimi CUDA expert evaluation failed on layer %d; falling back to CPU\n", l);
        shexp_on_gpu = false;
        int max_c_fb = (exp_in > s->n_ff_exp) ? exp_in : s->n_ff_exp;
        float *mid_fb = (float *)malloc((size_t)VEC_DOT_MULTI_MAX * (size_t)s->n_ff_exp * sizeof(float));
        float *rot_fb = (float *)malloc((size_t)VEC_DOT_MULTI_MAX * (size_t)max_c_fb * sizeof(float));
        if (!mid_fb) { free(rot_fb); return false; }
        for (int ui = 0; ui < n_uniq; ui++) {
            km_uniq_exp *ue = &uniq[ui];
            if (ue->async_deferred || ue->cpu_done) continue;
            ue->ran_on_gpu = false;
            if (!ue->is_hot) {
                uint64_t rel_off = 0ULL;
                uint32_t req_len = 0u;
                km_cold_capsule_loc(s, l, ue->cold_idx, &rel_off, &req_len);
                const uint8_t *rec = ly->exps_cold_bundle.host
                                   ? (ly->exps_cold_bundle.host + rel_off) : NULL;
                if (!rec) { free(rot_fb); free(mid_fb); return false; }
                if (s->cold_rans) {
                    ue->is_rans_pkt  = true;
                    ue->rans_pkt_ptr = rec;
                    ue->rans_pkt_cap = req_len;
                    ue->unpack_slot  = -1;
                    ue->w1_ptr = ue->w3_ptr = ue->w2_ptr = NULL;
                } else {
                    ue->is_rans_pkt = false;
                    ue->w1_ptr = rec;
                    ue->w3_ptr = rec + s->cold_w1_bytes;
                    ue->w2_ptr = rec + s->cold_w1_bytes + s->cold_w3_bytes;
                }
            }
            if (!km_consume_one_cpu_exp(&octx, ui, mid_fb, rot_fb)) {
                free(rot_fb);
                free(mid_fb);
                return false;
            }
        }
        free(rot_fb);
        free(mid_fb);
    }

    // Batch-invariant canonical 0-ULP per-token reduction in pk = 0 .. tok_npicks[t] - 1 order!
    // Matches T=1 single decode, T=8 speculative verify, T=16 chunk, and N=2048 Layer-Major Prefill!
    memset(lat_sum, 0, (size_t)T * (size_t)exp_in * sizeof(float));
    for (int t = 0; t < T; t++) {
        float *dst_l = lat_sum + (size_t)t * (size_t)exp_in;
        for (int pk = 0; pk < tok_npicks[t]; pk++) {
            int ui = tok_pick_ui[t][pk];
            const km_uniq_exp *ue = &uniq[ui];
            if (ue->async_deferred) continue;
            int u = tok_pick_u[t][pk];
            const float *src_p = (ue->ran_on_gpu ? rt->gpu_pairs_host : rt->exp_pairs_host) +
                                 (size_t)(ue->pair_off + u) * (size_t)exp_in;
            float wt = tok_pick_w[t][pk];
            for (int r = 0; r < exp_in; r++) dst_l[r] += wt * src_p[r];
        }
    }

    // Commit DDR5 LRU cache state in canonical miss_orig_uis[0 .. n_miss - 1] order:
    // - Direct-DMA slots need 0 bytes copied (only metadata commit!).
    // - GPU-decoded cold_rans misses skip per-expert 12.9 MB DtoH and only unpack across 24 CPU
    //   threads when W-TinyLFU actually admits the expert into DDR5 LRU!
    if (lru_cap > 0 && n_miss > 0) {
        bool *miss_ok_by_ui = (bool *)calloc(256u, sizeof(bool));
        if (miss_ok_by_ui) {
            for (int k = 0; k < n_miss; k++) {
                if (miss_ok[k]) miss_ok_by_ui[misses[k].ui] = true;
            }
            for (int oi = 0; oi < n_miss; oi++) {
                int ui = miss_orig_uis[oi];
                if (!miss_ok_by_ui[ui] || uniq[ui].apro_p0_only) continue;
                if (uniq[ui].direct_lru_s >= 0) {
                    if (!uniq[ui].w1_ptr) continue;
                    km_lru_meta *mslot = &rt->lru_meta[lru_off + uniq[ui].direct_lru_s];
                    mslot->cold_idx   = uniq[ui].cold_idx;
                    mslot->last_stamp = ++rt->lru_clock;
                } else if ((s->cold_rans || rt->async_io) && (!rt->on_cuda || gpu_ok)) {
                    if (uniq[ui].w1_ptr) {
                        uint8_t *cached = km_lru_insert(rt, ly->moe_idx, uniq[ui].cold_idx);
                        if (cached) memcpy(cached, uniq[ui].w1_ptr, raw_cold_tot);
                    } else if (s->cold_rans && uniq[ui].ran_on_gpu &&
                               km_lru_find_readonly(rt, ly->moe_idx, uniq[ui].cold_idx) < 0) {
                        const uint8_t *psrc = uniq[ui].rans_pkt_ptr;
                        size_t plen = (size_t)uniq[ui].rans_pkt_cap;
                        if ((!psrc || plen == 0u) && !rt->async_io) {
                            uint64_t rel_off = 0ULL;
                            uint32_t req_len = 0u;
                            km_cold_capsule_loc(s, l, uniq[ui].cold_idx, &rel_off, &req_len);
                            psrc = ly->exps_cold_bundle.host ? (ly->exps_cold_bundle.host + rel_off) : NULL;
                            plen = (size_t)req_len;
                        }
                        if (psrc && plen > 0u) {
                            int victim = km_cache_pick_victim(rt, ly->moe_idx, uniq[ui].cold_idx, NULL);
                            if (victim >= 0) {
                                km_lru_meta *ml = &rt->lru_meta[lru_off];
                                uint8_t *dst_c = rt->lru_arena +
                                                 ((size_t)lru_off + (size_t)victim) *
                                                 (size_t)s->cold_bundle_stride;
                                ml[victim].cold_idx = -1;
                                if (km_rans_decode_capsule_cpu_ex(psrc, plen, raw_cold_tot,
                                                                  false, dst_c, m->tp)) {
                                    ml[victim].cold_idx   = uniq[ui].cold_idx;
                                    ml[victim].last_stamp = ++rt->lru_clock;
                                }
                            }
                        }
                    }
                }
            }
            free(miss_ok_by_ui);
        }
    }

    // 5. Routed output transform: routed_expert_norm(lat_sum) -> routed_expert_up_proj
    if (s->moe_latent > 0) {
        if (s->latent_use_norm) {
            km_rmsnorm_cpu(lat_sum, (const float *)ly->ffn_latent_norm.host,
                           z_lat, s->rms_eps, exp_in, T);
        } else {
            memcpy(z_lat, lat_sum, (size_t)T * (size_t)exp_in * sizeof(float));
        }
        if (!km_matvec(m, rt, &ly->ffn_latent_up, z_lat, mlp_out, exp_in, D, T, 0.0f, -1, -1))
            return false;
    } else {
        memcpy(mlp_out, lat_sum, (size_t)T * (size_t)D * sizeof(float));
    }

    // 7. Add always-on Shared Experts (already computed asynchronously on GPU during NVMe harvest when VRAM-resident!)
    if (s->n_ff_shexp > 0) {
        if (shexp_on_gpu) {
            int nsh = s->n_ff_shexp;
            uint64_t sy_d = rt->dev_shexp_buf +
                            (uint64_t)(((size_t)T * (size_t)D + 2u * (size_t)T * (size_t)nsh) * sizeof(float));
            if (gpu_kimi_dtoh(rt->gpu, shexp_gpu_y, sy_d, (size_t)T * (size_t)D * sizeof(float))) {
                for (size_t i = 0; i < (size_t)T * (size_t)D; i++)
                    mlp_out[i] += shexp_gpu_y[i];
            } else {
                const char *fb = getenv("RUNNER_GPU_FALLBACK");
                if (fb && !strcmp(fb, "fail")) {
                    fprintf(stderr, "error: kimi CUDA shared-expert DtoH failed (RUNNER_GPU_FALLBACK=fail)\n");
                    exit(3);
                }
                shexp_on_gpu = false;
            }
        }
        if (!shexp_on_gpu) {
            if (!km_try_shexp_svdp_cpu(m, rt, ly, x_ffn_norm, mlp_out, T)) {
                const km_mv_proj sh_gu_projs[2] = {
                    { &ly->ffn_gate_shexp, shexp_g, s->n_ff_shexp, l, LW_GATE },
                    { &ly->ffn_up_shexp,   shexp_u, s->n_ff_shexp, l, LW_UP },
                };
                if (!km_matvec_group(m, rt, x_ffn_norm, D, T, sh_gu_projs, 2))
                    return false;
                size_t tot_sh = (size_t)T * (size_t)s->n_ff_shexp;
                for (size_t i = 0; i < tot_sh; i++)
                    shexp_g[i] = km_situ_elem(shexp_g[i], shexp_u[i], s->situ_beta, s->situ_linear_beta, NULL, NULL);
                if (!km_matvec(m, rt, &ly->ffn_down_shexp, shexp_g, mlp_out,
                               s->n_ff_shexp, D, T, 1.0f, l, LW_DOWN))
                    return false;
            }
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Parallel 96-Head KDA ShortConv(K=4) + Recurrent State Update (0-ULP exact!)
// Each head h owns disjoint [h*HD .. (h+1)*HD-1] conv channels and [HD, HD] state
// matrix (64 KiB hot in private L2 cache across all T tokens).
// -----------------------------------------------------------------------------
typedef struct {
    km_rt       *rt;
    int          ki;
    int          T;
    int          H;
    int          HD;
    int          KD;
    int          CK;
    bool         replay_state_only;
    bool         use_lb;
    float        lb_val;
    float        rms_eps;
    const float *q_raw, *k_raw, *v_raw;
    float       *q_c,   *k_c,   *v_c;
    const float *raw_g, *raw_b, *g_out;
    float       *o_rec;
    const float *wq, *wk, *wv;
    const float *dt_b, *a_log, *on_w;
    float       *st_layer;
    float       *cv_layer;
} km_kda_par_ctx;

static void km_kda_head_worker(void *arg, int h0, int h1) {
    const km_kda_par_ctx *c = (const km_kda_par_ctx *)arg;
    int T = c->T, H = c->H, HD = c->HD, KD = c->KD, CK = c->CK;
    int hist_len = CK - 1;
    float inv_sqrt_hd = 1.0f / sqrtf((float)HD);
    const float *w_arr[3] = { c->wq, c->wk, c->wv };

    for (int h = h0; h < h1; h++) {
        int d0 = h * HD;
        int d1 = d0 + HD;
        float A = p_expf(c->a_log[h]);
        const float *dh = c->dt_b + d0;
        float *Sh = c->st_layer + (size_t)h * (size_t)HD * (size_t)HD;

        for (int t = 0; t < T; t++) {
            const float *in_arr[3] = {
                c->q_raw + (size_t)t * (size_t)KD,
                c->k_raw + (size_t)t * (size_t)KD,
                c->v_raw + (size_t)t * (size_t)KD
            };
            float *out_arr[3] = {
                c->q_c + (size_t)t * (size_t)KD,
                c->k_c + (size_t)t * (size_t)KD,
                c->v_c + (size_t)t * (size_t)KD
            };
            for (int ch_i = 0; ch_i < 3; ch_i++) {
                float *chist = c->cv_layer + (size_t)ch_i * (size_t)hist_len * (size_t)KD;
                for (int d = d0; d < d1; d++) {
                    const float *wd = w_arr[ch_i] + (size_t)d * (size_t)CK;
                    float in_val = in_arr[ch_i][d];
                    float acc = wd[CK - 1] * in_val;
                    for (int hk = 0; hk < hist_len; hk++)
                        acc += wd[hk] * chist[(size_t)hk * (size_t)KD + (size_t)d];
                    for (int hk = 0; hk + 1 < hist_len; hk++)
                        chist[(size_t)hk * (size_t)KD + (size_t)d] =
                            chist[(size_t)(hk + 1) * (size_t)KD + (size_t)d];
                    if (hist_len > 0)
                        chist[(size_t)(hist_len - 1) * (size_t)KD + (size_t)d] = in_val;
                    out_arr[ch_i][d] = km_silu(acc);
                }
            }

            const float *qh  = c->q_c   + (size_t)t * (size_t)KD + d0;
            const float *kh  = c->k_c   + (size_t)t * (size_t)KD + d0;
            const float *vh  = c->v_c   + (size_t)t * (size_t)KD + d0;
            const float *gh  = c->raw_g + (size_t)t * (size_t)KD + d0;
            const float *goh = c->replay_state_only ? NULL : (c->g_out + (size_t)t * (size_t)KD + d0);
            float       *oh  = c->replay_state_only ? NULL : (c->o_rec + (size_t)t * (size_t)KD + d0);
            float beta = km_sigmoid(c->raw_b[(size_t)t * (size_t)H + (size_t)h]);

            float q2 = 0.0f, k2 = 0.0f;
            for (int j = 0; j < HD; j++) {
                q2 += qh[j] * qh[j];
                k2 += kh[j] * kh[j];
            }
            float q_inv = (1.0f / sqrtf(q2 + 1e-6f)) * inv_sqrt_hd;
            float k_inv = 1.0f / sqrtf(k2 + 1e-6f);

            float qn[128], kn[128], eg[128];
            for (int j = 0; j < HD; j++) {
                qn[j] = qh[j] * q_inv;
                kn[j] = kh[j] * k_inv;
                float gi = gh[j] + dh[j];
                float gate = c->use_lb ? (c->lb_val * km_sigmoid(A * gi))
                                       : (-A * km_softplus(gi));
                eg[j] = p_expf(gate);
            }

            double oss = 0.0;
            for (int i = 0; i < HD; i++) {
                float *Srow = Sh + (size_t)i * (size_t)HD;
                float dot_k = 0.0f;
                for (int j = 0; j < HD; j++) {
                    float sj = Srow[j] * eg[j];
                    Srow[j] = sj;
                    dot_k += sj * kn[j];
                }
                float corr = beta * (vh[i] - dot_k);
                float dot_q = 0.0f;
                for (int j = 0; j < HD; j++) {
                    float sj = Srow[j] + corr * kn[j];
                    Srow[j] = sj;
                    if (!c->replay_state_only) dot_q += sj * qn[j];
                }
                if (!c->replay_state_only) {
                    oh[i] = dot_q;
                    oss += (double)dot_q * (double)dot_q;
                }
            }
            if (!c->replay_state_only) {
                float o_inv = 1.0f / sqrtf((float)(oss / (double)HD) + c->rms_eps);
                for (int i = 0; i < HD; i++)
                    oh[i] = oh[i] * o_inv * c->on_w[i] * km_sigmoid(goh[i]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Parallel Gated DSA Top-2048 Indexer & 96-Head Absorbed NoPE MLA (0-ULP exact!)
// Dequantizes each head's W_Kb[h] ONCE across all T tokens in the batch!
// -----------------------------------------------------------------------------
typedef struct {
    const f16_t *ik_cache;
    const float *iqt;
    const float *iwt;
    float       *scores;
    int          IH;
    int          ID;
    float        idx_sc;
} km_dsa_idx_ctx;

static void km_dsa_idx_worker(void *arg, int sp0, int sp1) {
    const km_dsa_idx_ctx *c = (const km_dsa_idx_ctx *)arg;
    int IH = c->IH, ID = c->ID;
    for (int sp = sp0; sp < sp1; sp++) {
        const f16_t *iks = c->ik_cache + (size_t)sp * (size_t)ID;
        float ks_f[256];
        for (int d = 0; d < ID; d++) ks_f[d] = f16_to_f32(iks[d]);
        float tot = 0.0f;
        for (int ih = 0; ih < IH; ih++) {
            const float *qih = c->iqt + ih * ID;
            float dt = 0.0f;
            for (int d = 0; d < ID; d++) dt += qih[d] * ks_f[d];
            if (dt > 0.0f) tot += c->iwt[ih] * dt;
        }
        c->scores[sp] = tot * c->idx_sc;
    }
}

typedef struct {
    const uint8_t *kvb_host;
    int            kvb_type;
    size_t         kvb_rb;
    const float   *q_all;
    const float   *g_raw;
    float         *o_heads;
    const float   *kvc_all;     // [T, max_sel, KVTOT]
    const int32_t *sel_cnts;    // [T]
    int            max_sel;
    int            T;
    int            H;
    int            D_no;
    int            D_pe;
    int            D_qk;
    int            D_v;
    int            KVL;
    int            KVTOT;
    int            VO;
    float          sm_scale;
    bool           use_gate;
    atomic_int     failed;
} km_dsa_head_ctx;

static void km_dsa_head_worker(void *arg, int h0, int h1) {
    km_dsa_head_ctx *c = (km_dsa_head_ctx *)arg;
    if (h0 >= h1) return;
    int T = c->T, H = c->H, D_no = c->D_no, D_pe = c->D_pe, D_qk = c->D_qk;
    int D_v = c->D_v, KVL = c->KVL, KVTOT = c->KVTOT, VO = c->VO;
    size_t kvb_rb = c->kvb_rb;

    float *row_tmp = (float *)malloc((size_t)KVL * sizeof(float));
    float *q_lat_t = (float *)malloc((size_t)T * (size_t)KVL * sizeof(float));
    float *ctx_lat = (float *)malloc((size_t)KVL * sizeof(float));
    float *logits_k = (float *)malloc((size_t)(c->max_sel > 0 ? c->max_sel : 1) * sizeof(float));
    if (!row_tmp || !q_lat_t || !ctx_lat || !logits_k) {
        free(row_tmp); free(q_lat_t); free(ctx_lat); free(logits_k);
        atomic_store_explicit(&c->failed, 1, memory_order_relaxed);
        return;
    }

    for (int h = h0; h < h1; h++) {
        const uint8_t *wkb_h = c->kvb_host + (size_t)(h * (D_no + D_v)) * kvb_rb;
        const uint8_t *wvb_h = wkb_h + (size_t)D_no * kvb_rb;

        // Dequantize each row i of W_Kb[h] ONCE across all T tokens in the sweep!
        memset(q_lat_t, 0, (size_t)T * (size_t)KVL * sizeof(float));
        for (int i = 0; i < D_no; i++) {
            bool any_nz = false;
            for (int t = 0; t < T; t++) {
                if (c->q_all[(size_t)t * (size_t)(H * D_qk) + (size_t)(h * D_qk + i)] != 0.0f) {
                    any_nz = true; break;
                }
            }
            if (!any_nz) continue;
            dequant_row(c->kvb_type, wkb_h + (size_t)i * kvb_rb, row_tmp, KVL);
            for (int t = 0; t < T; t++) {
                float qi = c->q_all[(size_t)t * (size_t)(H * D_qk) + (size_t)(h * D_qk + i)];
                if (qi == 0.0f) continue;
                float *ql = q_lat_t + (size_t)t * (size_t)KVL;
                for (int d = 0; d < KVL; d++) ql[d] += qi * row_tmp[d];
            }
        }

        for (int t = 0; t < T; t++) {
            int sel_cnt = c->sel_cnts[t];
            const float *q_lat_h = q_lat_t + (size_t)t * (size_t)KVL;
            const float *q_pe    = c->q_all + (size_t)t * (size_t)(H * D_qk) + (size_t)(h * D_qk + D_no);
            const float *kvc_t   = c->kvc_all + (size_t)t * (size_t)c->max_sel * (size_t)KVTOT;
            const float *gt_base = c->g_raw + (size_t)t * (size_t)VO;
            float       *oh      = c->o_heads + (size_t)t * (size_t)VO + (size_t)(h * D_v);

            float mx = -1e30f;
            for (int ki = 0; ki < sel_cnt; ki++) {
                const float *kr = kvc_t + (size_t)ki * (size_t)KVTOT;
                float dot = 0.0f;
                for (int d = 0; d < KVL; d++)  dot += q_lat_h[d] * kr[d];
                for (int d = 0; d < D_pe; d++) dot += q_pe[d]    * kr[KVL + d];
                float lg = dot * c->sm_scale;
                logits_k[ki] = lg;
                if (lg > mx) mx = lg;
            }
            float denom = 0.0f;
            memset(ctx_lat, 0, (size_t)KVL * sizeof(float));
            for (int ki = 0; ki < sel_cnt; ki++) {
                float w = p_expf(logits_k[ki] - mx);
                denom += w;
                const float *kr = kvc_t + (size_t)ki * (size_t)KVTOT;
                for (int d = 0; d < KVL; d++) ctx_lat[d] += w * kr[d];
            }
            float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
            for (int d = 0; d < KVL; d++) ctx_lat[d] *= inv_d;

            for (int j = 0; j < D_v; j++) {
                float v = vec_dot(c->kvb_type, wvb_h + (size_t)j * kvb_rb, ctx_lat, KVL);
                if (c->use_gate) v *= km_sigmoid(gt_base[h * D_v + j]);
                oh[j] = v;
            }
        }
    }

    free(row_tmp); free(q_lat_t); free(ctx_lat); free(logits_k);
}

// -----------------------------------------------------------------------------
// Layer-Wide (N > 16) Parallel KDA & Parallel Gated DSA for Layer-Major Prefill
// Eliminates 128x redundant W_Kb dequantization and 500x redundant f16->f32
// MLA KV conversions by converting mla_cache[0..pos+N-1] ONCE per DSA layer!
// -----------------------------------------------------------------------------
typedef struct {
    const f16_t *src_f16;
    float       *dst_f32;
} km_f16_unpack_ctx;

static void km_f16_unpack_worker(void *arg, int i0, int i1) {
    const km_f16_unpack_ctx *c = (const km_f16_unpack_ctx *)arg;
    for (int i = i0; i < i1; i++) c->dst_f32[i] = f16_to_f32(c->src_f16[i]);
}

typedef struct {
    const float *ik_f32;     // [max_seq, ID]
    const float *idx_q;      // [N, IH * ID]
    const float *idx_w;      // [N, IH]
    int32_t     *sel_idx_all;// [N, max_sel]
    int32_t     *sel_cnts;   // [N]
    int          pos;
    int          IH;
    int          ID;
    int          topk;
    int          max_sel;
    float        idx_sc;
    atomic_int   failed;
} km_dsa_batch_sel_ctx;

static void km_dsa_batch_sel_worker(void *arg, int t0, int t1) {
    km_dsa_batch_sel_ctx *c = (km_dsa_batch_sel_ctx *)arg;
    if (t0 >= t1) return;
    int max_seq = c->pos + t1;
    float *scores = (float *)malloc((size_t)(max_seq + 16) * sizeof(float));
    if (!scores) {
        atomic_store_explicit(&c->failed, 1, memory_order_relaxed);
        return;
    }
    int IH = c->IH, ID = c->ID;
    for (int t = t0; t < t1; t++) {
        int seq_len = c->pos + t + 1;
        int32_t *sel_dst = c->sel_idx_all + (size_t)t * (size_t)c->max_sel;
        if (IH > 0 && c->topk > 0 && seq_len > c->topk) {
            const float *iqt = c->idx_q + (size_t)t * (size_t)(IH * ID);
            const float *iwt = c->idx_w + (size_t)t * (size_t)IH;
            for (int sp = 0; sp < seq_len; sp++) {
                const float *ks_f = c->ik_f32 + (size_t)sp * (size_t)ID;
                float tot = 0.0f;
                for (int ih = 0; ih < IH; ih++) {
                    const float *qih = iqt + ih * ID;
                    float dt = 0.0f;
                    for (int d = 0; d < ID; d++) dt += qih[d] * ks_f[d];
                    if (dt > 0.0f) tot += iwt[ih] * dt;
                }
                scores[sp] = tot * c->idx_sc;
            }
            int32_t cnt = 0;
            km_dsa_select_topk(scores, seq_len, c->topk, sel_dst, &cnt);
            c->sel_cnts[t] = cnt;
        } else {
            for (int sp = 0; sp < seq_len; sp++) sel_dst[sp] = sp;
            c->sel_cnts[t] = seq_len;
        }
    }
    free(scores);
}

typedef struct {
    const uint8_t *kvb_host;
    int            kvb_type;
    size_t         kvb_rb;
    const float   *q_all;
    const float   *g_raw;
    float         *o_heads;
    const float   *mla_f32;      // [pos + N, KVTOT] unpacked once per layer!
    const int32_t *sel_idx_all;  // [N, max_sel]
    const int32_t *sel_cnts;     // [N]
    int            max_sel;
    int            N;
    int            H;
    int            D_no;
    int            D_pe;
    int            D_qk;
    int            D_v;
    int            KVL;
    int            KVTOT;
    int            VO;
    float          sm_scale;
    bool           use_gate;
    atomic_int     failed;
} km_dsa_batch_head_ctx;

static void km_dsa_batch_head_worker(void *arg, int h0, int h1) {
    km_dsa_batch_head_ctx *c = (km_dsa_batch_head_ctx *)arg;
    if (h0 >= h1) return;
    int N = c->N, H = c->H, D_no = c->D_no, D_pe = c->D_pe, D_qk = c->D_qk;
    int D_v = c->D_v, KVL = c->KVL, KVTOT = c->KVTOT, VO = c->VO;
    size_t kvb_rb = c->kvb_rb;

    float *row_tmp  = (float *)malloc((size_t)KVL * sizeof(float));
    float *q_lat_t  = (float *)malloc((size_t)N * (size_t)KVL * sizeof(float));
    float *ctx_blk  = (float *)malloc((size_t)VEC_DOT_MULTI_MAX * (size_t)KVL * sizeof(float));
    float *logits_k = (float *)malloc((size_t)(c->max_sel > 0 ? c->max_sel : 1) * sizeof(float));
    if (!row_tmp || !q_lat_t || !ctx_blk || !logits_k) {
        free(row_tmp); free(q_lat_t); free(ctx_blk); free(logits_k);
        atomic_store_explicit(&c->failed, 1, memory_order_relaxed);
        return;
    }

    for (int h = h0; h < h1; h++) {
        const uint8_t *wkb_h = c->kvb_host + (size_t)(h * (D_no + D_v)) * kvb_rb;
        const uint8_t *wvb_h = wkb_h + (size_t)D_no * kvb_rb;

        // Dequantize each row i of W_Kb[h] ONCE across all N tokens in the layer!
        memset(q_lat_t, 0, (size_t)N * (size_t)KVL * sizeof(float));
        for (int i = 0; i < D_no; i++) {
            dequant_row(c->kvb_type, wkb_h + (size_t)i * kvb_rb, row_tmp, KVL);
            for (int t = 0; t < N; t++) {
                float qi = c->q_all[(size_t)t * (size_t)(H * D_qk) + (size_t)(h * D_qk + i)];
                if (qi == 0.0f) continue;
                float *ql = q_lat_t + (size_t)t * (size_t)KVL;
                for (int d = 0; d < KVL; d++) ql[d] += qi * row_tmp[d];
            }
        }

        // Process attention + W_Vb projection in VEC_DOT_MULTI_MAX (8-token) tiles!
        for (int t0 = 0; t0 < N; t0 += VEC_DOT_MULTI_MAX) {
            int nc = (N - t0) < VEC_DOT_MULTI_MAX ? (N - t0) : VEC_DOT_MULTI_MAX;
            const float *cs_ptrs[VEC_DOT_MULTI_MAX];
            for (int tc = 0; tc < nc; tc++) {
                int t = t0 + tc;
                int sel_cnt = c->sel_cnts[t];
                const int32_t *seli = c->sel_idx_all + (size_t)t * (size_t)c->max_sel;
                const float *q_lat_h = q_lat_t + (size_t)t * (size_t)KVL;
                const float *q_pe    = c->q_all + (size_t)t * (size_t)(H * D_qk) + (size_t)(h * D_qk + D_no);
                float *ctx_lat       = ctx_blk + (size_t)tc * (size_t)KVL;
                cs_ptrs[tc] = ctx_lat;

                float mx = -1e30f;
                for (int ki = 0; ki < sel_cnt; ki++) {
                    const float *kr = c->mla_f32 + (size_t)seli[ki] * (size_t)KVTOT;
                    float dot = 0.0f;
                    for (int d = 0; d < KVL; d++)  dot += q_lat_h[d] * kr[d];
                    for (int d = 0; d < D_pe; d++) dot += q_pe[d]    * kr[KVL + d];
                    float lg = dot * c->sm_scale;
                    logits_k[ki] = lg;
                    if (lg > mx) mx = lg;
                }
                float denom = 0.0f;
                memset(ctx_lat, 0, (size_t)KVL * sizeof(float));
                for (int ki = 0; ki < sel_cnt; ki++) {
                    float w = p_expf(logits_k[ki] - mx);
                    denom += w;
                    const float *kr = c->mla_f32 + (size_t)seli[ki] * (size_t)KVTOT;
                    for (int d = 0; d < KVL; d++) ctx_lat[d] += w * kr[d];
                }
                float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
                for (int d = 0; d < KVL; d++) ctx_lat[d] *= inv_d;
            }

            for (int j = 0; j < D_v; j++) {
                float vv[VEC_DOT_MULTI_MAX];
                if (nc == 1)
                    vv[0] = vec_dot(c->kvb_type, wvb_h + (size_t)j * kvb_rb, cs_ptrs[0], KVL);
                else
                    vec_dot_multi(c->kvb_type, wvb_h + (size_t)j * kvb_rb, cs_ptrs, nc, KVL, vv);
                for (int tc = 0; tc < nc; tc++) {
                    int t = t0 + tc;
                    float v = vv[tc];
                    if (c->use_gate) v *= km_sigmoid(c->g_raw[(size_t)t * (size_t)VO + (size_t)(h * D_v + j)]);
                    c->o_heads[(size_t)t * (size_t)VO + (size_t)(h * D_v + j)] = v;
                }
            }
        }
    }

    free(row_tmp); free(q_lat_t); free(ctx_blk); free(logits_k);
}

static inline size_t km_align256_sz(size_t x) {
    return (x + 255u) & ~(size_t)255u;
}

// GPU KDA ShortConv + Recurrent Step + FusedRMSNormGated inside idle dev_exp_pairs:
// Updates host st_layer / cv_layer ONLY after all GPU kernels and DtoH complete, so
// any device failure leaves host recurrent state untouched for deterministic fallback.
static bool km_try_gpu_kda_batch(km_rt *rt, const km_layer *ly,
                                 int N, int H, int HD, int KD, int CK,
                                 bool use_lb, float lb_val, float rms_eps,
                                 const float *q_raw, const float *k_raw, const float *v_raw,
                                 const float *raw_g, const float *raw_b, const float *g_out,
                                 float *o_rec, float *st_layer, float *cv_layer) {
    if (!rt->on_cuda || !rt->gpu || rt->dev_exp_pairs == 0 || km_test_gpu_fail_at == 0)
        return false;
    if (N <= 0 || H <= 0 || HD <= 0 || HD > 128 || CK < 1 || CK > 8)
        return false;
    int hlen = (CK > 1) ? (CK - 1) : 1;
    size_t st_b  = (size_t)H * (size_t)HD * (size_t)HD * sizeof(float);
    size_t cv1_b = (size_t)hlen * (size_t)KD * sizeof(float);
    size_t cv_b  = 3u * cv1_b;
    size_t cw_b  = (size_t)KD * (size_t)CK * sizeof(float);
    size_t dtb_b = (size_t)KD * sizeof(float);
    size_t al_b  = (size_t)H * sizeof(float);
    size_t onw_b = (size_t)HD * sizeof(float);

    size_t off = 0;
    uint64_t base = rt->dev_exp_pairs;
    uint64_t d_st  = base + off; off += km_align256_sz(st_b);
    uint64_t d_cv  = base + off; off += km_align256_sz(cv_b);
    uint64_t d_wq  = base + off; off += km_align256_sz(cw_b);
    uint64_t d_wk  = base + off; off += km_align256_sz(cw_b);
    uint64_t d_wv  = base + off; off += km_align256_sz(cw_b);
    uint64_t d_dtb = base + off; off += km_align256_sz(dtb_b);
    uint64_t d_al  = base + off; off += km_align256_sz(al_b);
    uint64_t d_onw = base + off; off += km_align256_sz(onw_b);

    if (off >= rt->dev_exp_pairs_bytes) return false;
    size_t avail = rt->dev_exp_pairs_bytes - off;
    size_t per_tok_approx = (8u * (size_t)KD + (size_t)H) * sizeof(float) + 2560u;
    int tc_max = (int)(avail / per_tok_approx);
    if (tc_max > N)   tc_max = N;
    if (tc_max > 128) tc_max = 128;
    if (tc_max < 1)   return false;

    size_t tk_kd = km_align256_sz((size_t)tc_max * (size_t)KD * sizeof(float));
    size_t tk_h  = km_align256_sz((size_t)tc_max * (size_t)H * sizeof(float));
    if (off + 8u * tk_kd + tk_h > rt->dev_exp_pairs_bytes) return false;

    uint64_t d_q_in  = base + off; off += tk_kd;
    uint64_t d_k_in  = base + off; off += tk_kd;
    uint64_t d_v_in  = base + off; off += tk_kd;
    uint64_t d_qc    = base + off; off += tk_kd;
    uint64_t d_kc    = base + off; off += tk_kd;
    uint64_t d_vc    = base + off; off += tk_kd;
    uint64_t d_rg    = base + off; off += tk_kd;
    uint64_t d_go    = base + off; off += tk_kd;
    uint64_t d_rb    = base + off;

    if (!gpu_kimi_htod(rt->gpu, d_st,  st_layer, st_b) ||
        !gpu_kimi_htod(rt->gpu, d_cv,  cv_layer, cv_b) ||
        !gpu_kimi_htod(rt->gpu, d_wq,  ly->kda_q_conv.host, cw_b) ||
        !gpu_kimi_htod(rt->gpu, d_wk,  ly->kda_k_conv.host, cw_b) ||
        !gpu_kimi_htod(rt->gpu, d_wv,  ly->kda_v_conv.host, cw_b) ||
        !gpu_kimi_htod(rt->gpu, d_dtb, ly->kda_dt_bias.host, dtb_b) ||
        !gpu_kimi_htod(rt->gpu, d_al,  ly->kda_a_log.host, al_b) ||
        !gpu_kimi_htod(rt->gpu, d_onw, ly->kda_o_norm.host, onw_b))
        return false;

    uint64_t d_cv_q = d_cv;
    uint64_t d_cv_k = d_cv + (uint64_t)cv1_b;
    uint64_t d_cv_v = d_cv + 2ULL * (uint64_t)cv1_b;
    int use_lb_i = use_lb ? 1 : 0;
    unsigned gx_conv = ((unsigned)KD + 127u) / 128u;

    for (int t0 = 0; t0 < N; t0 += tc_max) {
        int tc = (N - t0) < tc_max ? (N - t0) : tc_max;
        size_t b_kd = (size_t)tc * (size_t)KD * sizeof(float);
        size_t b_h  = (size_t)tc * (size_t)H * sizeof(float);
        if (!gpu_kimi_htod(rt->gpu, d_q_in, q_raw + (size_t)t0 * (size_t)KD, b_kd) ||
            !gpu_kimi_htod(rt->gpu, d_k_in, k_raw + (size_t)t0 * (size_t)KD, b_kd) ||
            !gpu_kimi_htod(rt->gpu, d_v_in, v_raw + (size_t)t0 * (size_t)KD, b_kd) ||
            !gpu_kimi_htod(rt->gpu, d_rg,   raw_g + (size_t)t0 * (size_t)KD, b_kd) ||
            !gpu_kimi_htod(rt->gpu, d_rb,   raw_b + (size_t)t0 * (size_t)H,  b_h)  ||
            !gpu_kimi_htod(rt->gpu, d_go,   g_out + (size_t)t0 * (size_t)KD, b_kd))
            return false;

        void *aq[] = { &d_q_in, &d_cv_q, &d_wq, &d_qc, &CK, &KD, &tc };
        void *ak[] = { &d_k_in, &d_cv_k, &d_wk, &d_kc, &CK, &KD, &tc };
        void *av[] = { &d_v_in, &d_cv_v, &d_wv, &d_vc, &CK, &KD, &tc };
        void *ar[] = { &d_qc, &d_kc, &d_vc, &d_rg, &d_rb, &d_dtb, &d_al,
                       &d_st, &d_q_in, &lb_val, &use_lb_i, &H, &HD, &tc };
        void *an[] = { &d_q_in, &d_go, &d_onw, &d_k_in, &rms_eps, &H, &HD, &tc };

        if (!gpu_kimi_launch(rt->gpu, GPU_KIMI_K_KDA_CONV_SILU, gx_conv, 1u, 1u, 128u, 1u, 1u, 0u, 0, aq) ||
            !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_KDA_CONV_SILU, gx_conv, 1u, 1u, 128u, 1u, 1u, 0u, 0, ak) ||
            !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_KDA_CONV_SILU, gx_conv, 1u, 1u, 128u, 1u, 1u, 0u, 0, av) ||
            !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_KDA_RECUR_STEP, (unsigned)H, 1u, 1u, (unsigned)HD, 1u, 1u, 0u, 0, ar) ||
            !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_KDA_RMSNORM_GATED, (unsigned)H, (unsigned)tc, 1u, (unsigned)HD, 1u, 1u, 0u, 0, an) ||
            !gpu_kimi_dtoh(rt->gpu, o_rec + (size_t)t0 * (size_t)KD, d_k_in, b_kd))
            return false;
    }

    if (!gpu_kimi_dtoh(rt->gpu, st_layer, d_st, st_b)) return false;
    if (CK > 1 && !gpu_kimi_dtoh(rt->gpu, cv_layer, d_cv, cv_b)) return false;
    return true;
}

// GPU Gated DSA Top-K Indexer + 96-Head Absorbed NoPE MLA inside idle dev_exp_pairs:
// Reads FP16 mla_cache / ik_cache directly on-device (zero host FP32 cache unpack!).
static bool km_try_gpu_dsa_batch(km_rt *rt, const km_layer *ly,
                                 int N, int pos, int H, int D_no, int D_pe, int D_qk,
                                 int D_v, int KVL, int KVTOT, int IH, int ID, int VO,
                                 int topk, bool use_gate, float sm_scale,
                                 const f16_t *mla_cache, const f16_t *ik_cache,
                                 const float *q_all, const float *g_raw,
                                 const float *idx_q, const float *idx_w,
                                 float *o_heads) {
    if (!rt->on_cuda || !rt->gpu || rt->dev_exp_pairs == 0 || km_test_gpu_fail_at == 0)
        return false;
    if (N <= 0 || H <= 0 || KVL <= 0 || KVL > 512 || D_no <= 0 || D_v <= 0 || D_pe < 0)
        return false;
    if (!km_gpu_supports_matvec(ly->attn_kv_b.type, KVL) || ly->attn_kv_b.type == KIMI_EXP_DUAL_E8)
        return false;

    int max_seq = pos + N;
    if (max_seq <= 0) return false;
    bool need_sparse = (IH > 0 && topk > 0 && max_seq > topk);
    int topk_cap = need_sparse ? topk : 1;

    size_t off = 0;
    uint64_t base = rt->dev_exp_pairs;
    uint64_t d_kvb = ly->attn_kv_b.dev;
    bool upload_kvb_to_pairs = false;
    if (d_kvb == 0) {
        if (rt->dev_spine_stage != 0 && ly->attn_kv_b.nbytes <= rt->dev_spine_stage_bytes) {
            if (!gpu_kimi_htod(rt->gpu, rt->dev_spine_stage, ly->attn_kv_b.host, (size_t)ly->attn_kv_b.nbytes))
                return false;
            d_kvb = rt->dev_spine_stage;
        } else {
            d_kvb = base + off;
            off += km_align256_sz((size_t)ly->attn_kv_b.nbytes);
            upload_kvb_to_pairs = true;
        }
    }

    size_t mla_b = (size_t)max_seq * (size_t)KVTOT * sizeof(f16_t);
    size_t ik_b  = need_sparse ? ((size_t)max_seq * (size_t)ID * sizeof(f16_t)) : 0u;
    uint64_t d_mla = base + off; off += km_align256_sz(mla_b);
    uint64_t d_ik  = base + off; off += km_align256_sz(ik_b);
    if (off >= rt->dev_exp_pairs_bytes) return false;

    size_t avail = rt->dev_exp_pairs_bytes - off;
    size_t per_tok = ((size_t)H * (size_t)(D_qk + 2 * KVL + (D_pe > 0 ? D_pe : 1)) +
                      (size_t)(use_gate ? 2 * VO : VO) +
                      (need_sparse ? ((size_t)(IH * ID + IH + max_seq + topk_cap + 4)) : 0u)) *
                     sizeof(float) + 4096u;
    int tc_max = (int)(avail / per_tok);
    if (tc_max > N)  tc_max = N;
    if (tc_max > 32) tc_max = 32;
    if (tc_max < 1)  return false;

    size_t b_qall   = km_align256_sz((size_t)tc_max * (size_t)(H * D_qk) * sizeof(float));
    size_t b_qlat   = km_align256_sz((size_t)tc_max * (size_t)(H * KVL) * sizeof(float));
    size_t b_qpe    = km_align256_sz((size_t)tc_max * (size_t)(H * (D_pe > 0 ? D_pe : 1)) * sizeof(float));
    size_t b_ctx    = b_qlat;
    size_t b_graw   = use_gate ? km_align256_sz((size_t)tc_max * (size_t)VO * sizeof(float)) : 0u;
    size_t b_oheads = km_align256_sz((size_t)tc_max * (size_t)VO * sizeof(float));
    size_t b_iq     = need_sparse ? km_align256_sz((size_t)tc_max * (size_t)(IH * ID) * sizeof(float)) : 0u;
    size_t b_iw     = need_sparse ? km_align256_sz((size_t)tc_max * (size_t)IH * sizeof(float)) : 0u;
    size_t b_sc     = need_sparse ? km_align256_sz((size_t)tc_max * (size_t)max_seq * sizeof(float)) : 0u;
    size_t b_seli   = need_sparse ? km_align256_sz((size_t)tc_max * (size_t)topk_cap * sizeof(int32_t)) : 0u;
    size_t b_selc   = need_sparse ? km_align256_sz((size_t)tc_max * sizeof(int32_t)) : 0u;

    if (off + b_qall + b_qlat + b_qpe + b_ctx + b_graw + b_oheads +
        b_iq + b_iw + b_sc + b_seli + b_selc > rt->dev_exp_pairs_bytes)
        return false;

    uint64_t d_qall   = base + off; off += b_qall;
    uint64_t d_qlat   = base + off; off += b_qlat;
    uint64_t d_qpe    = base + off; off += b_qpe;
    uint64_t d_ctx    = base + off; off += b_ctx;
    uint64_t d_graw   = use_gate ? (base + off) : 0ULL; off += b_graw;
    uint64_t d_oheads = base + off; off += b_oheads;
    uint64_t d_iq     = need_sparse ? (base + off) : 0ULL; off += b_iq;
    uint64_t d_iw     = need_sparse ? (base + off) : 0ULL; off += b_iw;
    uint64_t d_sc     = need_sparse ? (base + off) : 0ULL; off += b_sc;
    uint64_t d_seli   = need_sparse ? (base + off) : 0ULL; off += b_seli;
    uint64_t d_selc   = need_sparse ? (base + off) : 0ULL;

    if (upload_kvb_to_pairs &&
        !gpu_kimi_htod(rt->gpu, d_kvb, ly->attn_kv_b.host, (size_t)ly->attn_kv_b.nbytes))
        return false;
    if (!gpu_kimi_htod(rt->gpu, d_mla, mla_cache, mla_b)) return false;
    if (need_sparse && !gpu_kimi_htod(rt->gpu, d_ik, ik_cache, ik_b)) return false;

    float   *h_sc   = need_sparse ? (float *)malloc((size_t)tc_max * (size_t)max_seq * sizeof(float)) : NULL;
    int32_t *h_seli = need_sparse ? (int32_t *)malloc((size_t)tc_max * (size_t)topk_cap * sizeof(int32_t)) : NULL;
    int32_t *h_selc = need_sparse ? (int32_t *)malloc((size_t)tc_max * sizeof(int32_t)) : NULL;
    if (need_sparse && (!h_sc || !h_seli || !h_selc)) {
        free(h_sc); free(h_seli); free(h_selc);
        return false;
    }

    int kvb_type = ly->attn_kv_b.type;
    int use_gate_i = use_gate ? 1 : 0;
    bool ok = true;

    for (int t0 = 0; ok && t0 < N; t0 += tc_max) {
        int tc = (N - t0) < tc_max ? (N - t0) : tc_max;
        int pos_chunk = pos + t0;

        if (need_sparse) {
            if (!gpu_kimi_htod(rt->gpu, d_iq, idx_q + (size_t)t0 * (size_t)(IH * ID),
                               (size_t)tc * (size_t)(IH * ID) * sizeof(float)) ||
                !gpu_kimi_htod(rt->gpu, d_iw, idx_w + (size_t)t0 * (size_t)IH,
                               (size_t)tc * (size_t)IH * sizeof(float))) {
                ok = false; break;
            }
            void *ai[] = { &d_iq, &d_iw, &d_ik, &d_sc, &pos_chunk, &max_seq, &IH, &ID, &tc };
            if (!gpu_kimi_launch(rt->gpu, GPU_KIMI_K_DSA_IDX_SCORE,
                                 ((unsigned)max_seq + 127u) / 128u, (unsigned)tc, 1u,
                                 128u, 1u, 1u, 0u, 0, ai) ||
                !gpu_kimi_dtoh(rt->gpu, h_sc, d_sc, (size_t)tc * (size_t)max_seq * sizeof(float))) {
                ok = false; break;
            }
            for (int ti = 0; ti < tc; ti++) {
                int seq_len = pos_chunk + ti + 1;
                int32_t cnt = 0;
                km_dsa_select_topk(h_sc + (size_t)ti * (size_t)max_seq, seq_len, topk,
                                   h_seli + (size_t)ti * (size_t)topk_cap, &cnt);
                h_selc[ti] = cnt;
            }
            if (!gpu_kimi_htod(rt->gpu, d_seli, h_seli, (size_t)tc * (size_t)topk_cap * sizeof(int32_t)) ||
                !gpu_kimi_htod(rt->gpu, d_selc, h_selc, (size_t)tc * sizeof(int32_t))) {
                ok = false; break;
            }
        }

        if (!gpu_kimi_htod(rt->gpu, d_qall, q_all + (size_t)t0 * (size_t)(H * D_qk),
                           (size_t)tc * (size_t)(H * D_qk) * sizeof(float))) {
            ok = false; break;
        }
        if (use_gate &&
            !gpu_kimi_htod(rt->gpu, d_graw, g_raw + (size_t)t0 * (size_t)VO,
                           (size_t)tc * (size_t)VO * sizeof(float))) {
            ok = false; break;
        }

        uint64_t zero_ptr = 0ULL;
        uint64_t qpe_arg  = (D_pe > 0) ? d_qpe : zero_ptr;
        uint64_t seli_arg = need_sparse ? d_seli : zero_ptr;
        uint64_t selc_arg = need_sparse ? d_selc : zero_ptr;
        void *aa[] = { &d_kvb, &kvb_type, &d_qall, &d_qlat, &qpe_arg,
                       &H, &D_no, &D_pe, &D_v, &KVL, &tc };
        void *am[] = { &d_qlat, &qpe_arg, &d_mla, &seli_arg, &selc_arg,
                       &d_ctx, &sm_scale, &pos_chunk, &H, &KVL, &D_pe, &topk_cap, &tc };
        void *ap[] = { &d_kvb, &kvb_type, &d_ctx, &d_graw, &d_oheads,
                       &H, &D_no, &D_v, &KVL, &tc, &use_gate_i };

        if (!gpu_kimi_launch(rt->gpu, GPU_KIMI_K_DSA_ABSORB_Q_WKB,
                             ((unsigned)KVL + 31u) / 32u, (unsigned)H, 1u,
                             128u, 1u, 1u, 0u, 0, aa) ||
            !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_DSA_MLA_ABSORBED_CTX,
                             (unsigned)H, (unsigned)tc, 1u,
                             128u, 1u, 1u, 0u, 0, am) ||
            !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_DSA_PROJ_WVB_GATED,
                             ((unsigned)D_v + 3u) / 4u, (unsigned)H, 1u,
                             128u, 1u, 1u, 0u, 0, ap) ||
            !gpu_kimi_dtoh(rt->gpu, o_heads + (size_t)t0 * (size_t)VO, d_oheads,
                           (size_t)tc * (size_t)VO * sizeof(float))) {
            ok = false; break;
        }
    }

    free(h_sc); free(h_seli); free(h_selc);
    return ok;
}

static bool km_run_layer_mixer_batch(model_t *m, km_rt *rt, int l, km_layer *ly,
                                     const float *x_norm, float *sub_out,
                                     int N, int pos, float *mix_buf) {
    const kimi_shape *s = &rt->s;
    int D = s->n_embd;
    if (ly->mixer == 'K') {
        int H  = s->kda_heads;
        int HD = s->kda_head_dim;
        int KD = H * HD;
        int CK = s->kda_conv_k;
        int GR = s->kda_gate_rank;

        float *p = mix_buf;
        float *q_raw = p; p += (size_t)N * (size_t)KD;
        float *k_raw = p; p += (size_t)N * (size_t)KD;
        float *v_raw = p; p += (size_t)N * (size_t)KD;
        float *fa    = p; p += (size_t)N * (size_t)GR;
        float *raw_g = p; p += (size_t)N * (size_t)KD;
        float *raw_b = p; p += (size_t)N * (size_t)H;
        float *g_out = p; p += (size_t)N * (size_t)KD;
        float *o_rec = p; p += (size_t)N * (size_t)KD;

        bool ok = km_kda_proj_or_asvd(m, rt, &ly->kda_q, &ly->kda_q_asvd_u, &ly->kda_q_asvd_v,
                                      ly->kda_q_asvd_r, x_norm, q_raw, D, H, HD, N, l, LW_Q) &&
                  km_kda_proj_or_asvd(m, rt, &ly->kda_k, &ly->kda_k_asvd_u, &ly->kda_k_asvd_v,
                                      ly->kda_k_asvd_r, x_norm, k_raw, D, H, HD, N, l, LW_K) &&
                  km_matvec_batch(m, rt, &ly->kda_v,  x_norm, v_raw, D,  KD, N, 0.0f, l, LW_V) &&
                  km_matvec_batch(m, rt, &ly->kda_fa, x_norm, fa,    D,  GR, N, 0.0f, -1, -1) &&
                  km_matvec_batch(m, rt, &ly->kda_fb, fa,     raw_g, GR, KD, N, 0.0f, l, LW_ALPHA) &&
                  km_matvec_batch(m, rt, &ly->kda_b,  x_norm, raw_b, D,  H,  N, 0.0f, l, LW_BETA) &&
                  km_kda_proj_or_asvd(m, rt, &ly->kda_g, &ly->kda_g_asvd_u, &ly->kda_g_asvd_v,
                                      ly->kda_g_asvd_r, x_norm, g_out, D, H, HD, N, l, LW_ZGATE);
        if (!ok) return false;

        int ki = ly->kda_idx;
        float *st_layer = rt->kda_state_host + (size_t)ki * rt->kda_state_floats_per_layer;
        float *cv_layer = rt->kda_conv_host  + (size_t)ki * rt->kda_conv_floats_per_layer;

        if (!km_try_gpu_kda_batch(rt, ly, N, H, HD, KD, CK,
                                  s->kda_gate_lower_bound < 0.0f, s->kda_gate_lower_bound,
                                  s->rms_eps, q_raw, k_raw, v_raw, raw_g, raw_b, g_out,
                                  o_rec, st_layer, cv_layer)) {
            // Safe in-place q_c=q_raw, k_c=k_raw, v_c=v_raw (km_kda_head_worker reads in_val before writing out_arr)!
            km_kda_par_ctx kctx = {
                .rt = rt, .ki = ki, .T = N, .H = H, .HD = HD, .KD = KD, .CK = CK,
                .replay_state_only = false,
                .use_lb = s->kda_gate_lower_bound < 0.0f,
                .lb_val = s->kda_gate_lower_bound,
                .rms_eps = s->rms_eps,
                .q_raw = q_raw, .k_raw = k_raw, .v_raw = v_raw,
                .q_c   = q_raw, .k_c   = k_raw, .v_c   = v_raw,
                .raw_g = raw_g, .raw_b = raw_b, .g_out = g_out, .o_rec = o_rec,
                .wq = (const float *)ly->kda_q_conv.host,
                .wk = (const float *)ly->kda_k_conv.host,
                .wv = (const float *)ly->kda_v_conv.host,
                .dt_b  = (const float *)ly->kda_dt_bias.host,
                .a_log = (const float *)ly->kda_a_log.host,
                .on_w  = (const float *)ly->kda_o_norm.host,
                .st_layer = st_layer, .cv_layer = cv_layer
            };
            if (m->tp && H > 1)
                tpool_run(m->tp, km_kda_head_worker, &kctx, H);
            else
                km_kda_head_worker(&kctx, 0, H);
        }

        return km_matvec_batch(m, rt, &ly->kda_o, o_rec, sub_out, KD, D, N, 0.0f, l, LW_O);
    } else {
        int H     = s->n_head;
        int D_no  = s->qk_nope_dim;
        int D_pe  = s->qk_rope_dim;
        int D_qk  = D_no + D_pe;
        int D_v   = s->v_head_dim;
        int QL    = s->q_lora_rank;
        int KVL   = s->kv_lora_rank;
        int KVTOT = KVL + D_pe;
        int IH    = s->idx_heads;
        int ID    = s->idx_dim;
        int VO    = H * D_v;

        float *p = mix_buf;
        float *q_a     = p; p += (size_t)N * (size_t)QL;
        float *q_res   = p; p += (size_t)N * (size_t)QL;
        float *q_all   = p; p += (size_t)N * (size_t)(H * D_qk);
        float *kv_a    = p; p += (size_t)N * (size_t)KVTOT;
        float *kv_cn   = p; p += (size_t)N * (size_t)KVL;
        float *g_raw   = p; p += (size_t)N * (size_t)VO;
        float *o_heads = p; p += (size_t)N * (size_t)VO;
        float *idx_q   = p; p += (size_t)N * (size_t)(IH > 0 ? IH * ID : 1);
        float *idx_kr  = p; p += (size_t)N * (size_t)(IH > 0 ? ID : 1);
        float *idx_kn  = p; p += (size_t)N * (size_t)(IH > 0 ? ID : 1);
        float *idx_w   = p; p += (size_t)N * (size_t)(IH > 0 ? IH : 1);

        bool ok = km_matvec_batch(m, rt, &ly->attn_q_a,  x_norm, q_a,   D,  QL,    N, 0.0f, l, LW_Q) &&
                  km_matvec_batch(m, rt, &ly->attn_kv_a, x_norm, kv_a,  D,  KVTOT, N, 0.0f, l, LW_KVA);
        if (!ok) return false;
        km_rmsnorm_cpu(q_a, (const float *)ly->attn_q_a_norm.host, q_res, s->rms_eps, QL, N);
        ok = km_matvec_batch(m, rt, &ly->attn_q_b, q_res, q_all, QL, H * D_qk, N, 0.0f, -1, -1);
        if (ok && s->mla_use_output_gate)
            ok = km_matvec_batch(m, rt, &ly->attn_g, x_norm, g_raw, D, VO, N, 0.0f, l, LW_ZGATE);
        if (!ok) return false;

        int di = ly->dsa_idx;
        f16_t *mla_cache = rt->mla_kv_host + (size_t)di * (size_t)rt->n_ctx * (size_t)KVTOT;
        for (int t = 0; t < N; t++) {
            const float *kva_t = kv_a + (size_t)t * (size_t)KVTOT;
            float *kvc_t = kv_cn + (size_t)t * (size_t)KVL;
            km_rmsnorm_cpu(kva_t, (const float *)ly->attn_kv_a_norm.host, kvc_t, s->rms_eps, KVL, 1);
            f16_t *dst_kv = mla_cache + (size_t)(pos + t) * (size_t)KVTOT;
            for (int d = 0; d < KVL; d++)  dst_kv[d] = f32_to_f16_soft(kvc_t[d]);
            for (int d = 0; d < D_pe; d++) dst_kv[KVL + d] = f32_to_f16_soft(kva_t[KVL + d]);
        }

        f16_t *ik_cache = NULL;
        if (IH > 0) {
            ok = km_matvec_batch(m, rt, &ly->idx_wq_b,    q_res,  idx_q,  QL, IH * ID, N, 0.0f, -1, -1) &&
                 km_matvec_batch(m, rt, &ly->idx_wk,      x_norm, idx_kr, D,  ID,      N, 0.0f, -1, -1) &&
                 km_matvec_batch(m, rt, &ly->idx_weights, x_norm, idx_w,  D,  IH,      N, 0.0f, -1, -1);
            if (!ok) return false;
            km_layernorm_cpu(idx_kr,
                             (const float *)ly->idx_k_norm_w.host,
                             (const float *)ly->idx_k_norm_b.host,
                             idx_kn, s->rms_eps, ID, N);
            ik_cache = rt->idx_k_host + (size_t)di * (size_t)rt->n_ctx * (size_t)ID;
            for (int t = 0; t < N; t++) {
                f16_t *dst_ik = ik_cache + (size_t)(pos + t) * (size_t)ID;
                const float *src_ik = idx_kn + (size_t)t * (size_t)ID;
                for (int d = 0; d < ID; d++) dst_ik[d] = f32_to_f16_soft(src_ik[d]);
            }
        }

        if (km_try_gpu_dsa_batch(rt, ly, N, pos, H, D_no, D_pe, D_qk, D_v, KVL, KVTOT,
                                 IH, ID, VO, s->idx_topk, s->mla_use_output_gate,
                                 1.0f / sqrtf((float)D_qk), mla_cache, ik_cache,
                                 q_all, g_raw, idx_q, idx_w, o_heads)) {
            return km_matvec_batch(m, rt, &ly->attn_output, o_heads, sub_out, VO, D, N, 0.0f, l, LW_O);
        }

        int max_seq = pos + N;
        int max_sel = (IH > 0 && s->idx_topk > 0 && max_seq > s->idx_topk) ? s->idx_topk : max_seq;
        if (max_sel < 1) max_sel = 1;

        float   *mla_f32     = (float *)malloc((size_t)max_seq * (size_t)KVTOT * sizeof(float));
        float   *ik_f32      = (IH > 0) ? (float *)malloc((size_t)max_seq * (size_t)ID * sizeof(float)) : NULL;
        int32_t *sel_idx_all = (int32_t *)malloc((size_t)N * (size_t)max_sel * sizeof(int32_t));
        int32_t *sel_cnts    = (int32_t *)malloc((size_t)N * sizeof(int32_t));
        if (!mla_f32 || (IH > 0 && !ik_f32) || !sel_idx_all || !sel_cnts) {
            free(mla_f32); free(ik_f32); free(sel_idx_all); free(sel_cnts);
            return false;
        }

        // Unpack f16 MLA KV (+ Indexer K) ONCE per layer across all threads!
        km_f16_unpack_ctx u_mla = { .src_f16 = mla_cache, .dst_f32 = mla_f32 };
        int tot_mla_el = max_seq * KVTOT;
        if (m->tp && tot_mla_el >= 16384)
            tpool_run(m->tp, km_f16_unpack_worker, &u_mla, tot_mla_el);
        else
            km_f16_unpack_worker(&u_mla, 0, tot_mla_el);

        if (IH > 0) {
            km_f16_unpack_ctx u_ik = { .src_f16 = ik_cache, .dst_f32 = ik_f32 };
            int tot_ik_el = max_seq * ID;
            if (m->tp && tot_ik_el >= 16384)
                tpool_run(m->tp, km_f16_unpack_worker, &u_ik, tot_ik_el);
            else
                km_f16_unpack_worker(&u_ik, 0, tot_ik_el);
        }

        km_dsa_batch_sel_ctx sctx = {
            .ik_f32 = ik_f32, .idx_q = idx_q, .idx_w = idx_w,
            .sel_idx_all = sel_idx_all, .sel_cnts = sel_cnts,
            .pos = pos, .IH = IH, .ID = ID, .topk = s->idx_topk, .max_sel = max_sel,
            .idx_sc = (IH > 0 && ID > 0) ? ((1.0f / sqrtf((float)IH)) * (1.0f / sqrtf((float)ID))) : 0.0f,
            .failed = 0
        };
        if (m->tp && N > 1)
            tpool_run(m->tp, km_dsa_batch_sel_worker, &sctx, N);
        else
            km_dsa_batch_sel_worker(&sctx, 0, N);
        if (atomic_load_explicit(&sctx.failed, memory_order_relaxed)) ok = false;

        if (ok) {
            km_dsa_batch_head_ctx dctx = {
                .kvb_host = ly->attn_kv_b.host, .kvb_type = ly->attn_kv_b.type,
                .kvb_rb = ggml_row_size(ly->attn_kv_b.type, (int64_t)KVL),
                .q_all = q_all, .g_raw = g_raw, .o_heads = o_heads,
                .mla_f32 = mla_f32, .sel_idx_all = sel_idx_all, .sel_cnts = sel_cnts,
                .max_sel = max_sel, .N = N, .H = H, .D_no = D_no, .D_pe = D_pe, .D_qk = D_qk,
                .D_v = D_v, .KVL = KVL, .KVTOT = KVTOT, .VO = VO,
                .sm_scale = 1.0f / sqrtf((float)D_qk), .use_gate = s->mla_use_output_gate,
                .failed = 0
            };
            if (m->tp && H > 1)
                tpool_run(m->tp, km_dsa_batch_head_worker, &dctx, H);
            else
                km_dsa_batch_head_worker(&dctx, 0, H);
            if (atomic_load_explicit(&dctx.failed, memory_order_relaxed)) ok = false;
        }

        free(mla_f32); free(ik_f32); free(sel_idx_all); free(sel_cnts);
        if (!ok) return false;
        return km_matvec_batch(m, rt, &ly->attn_output, o_heads, sub_out, VO, D, N, 0.0f, l, LW_O);
    }
}

static bool km_ensure_logits_rows(km_rt *rt, int need_rows) {
    if (need_rows <= rt->logits_cap_rows) return true;
    if (need_rows > rt->max_batch) return false;
    float *nb = (float *)realloc(rt->logits_all,
                                 (size_t)need_rows * (size_t)rt->s.n_vocab * sizeof(float));
    if (!nb) return false;
    memset(nb + (size_t)rt->logits_cap_rows * (size_t)rt->s.n_vocab, 0,
           (size_t)(need_rows - rt->logits_cap_rows) * (size_t)rt->s.n_vocab * sizeof(float));
    rt->logits_all = nb;
    rt->logits_cap_rows = need_rows;
    return true;
}

static bool km_run_layer_mixer_micro(model_t *m, km_rt *rt, int l, km_layer *ly,
                                     const float *x_norm, float *sub_out,
                                     int T, int pos, bool record_kda_rows) {
    const kimi_shape *s = &rt->s;
    int D = s->n_embd;
    if (ly->mixer == 'K') {
        int H  = s->kda_heads;
        int HD = s->kda_head_dim;
        int KD = H * HD;
        int CK = s->kda_conv_k;
        int GR = s->kda_gate_rank;

        float *scr = rt->scratch_host;
        float *q_raw = scr; scr += (size_t)T * (size_t)KD;
        float *k_raw = scr; scr += (size_t)T * (size_t)KD;
        float *v_raw = scr; scr += (size_t)T * (size_t)KD;
        float *q_c   = scr; scr += (size_t)T * (size_t)KD;
        float *k_c   = scr; scr += (size_t)T * (size_t)KD;
        float *v_c   = scr; scr += (size_t)T * (size_t)KD;
        float *fa    = scr; scr += (size_t)T * (size_t)GR;
        float *raw_g = scr; scr += (size_t)T * (size_t)KD;
        float *raw_b = scr; scr += (size_t)T * (size_t)H;
        float *g_out = scr; scr += (size_t)T * (size_t)KD;
        float *o_rec = scr; scr += (size_t)T * (size_t)KD;

        bool q_asvd = (ly->kda_q_asvd_r > 0 && ly->kda_q_asvd_r <= 256 &&
                       ly->kda_q_asvd_u.host && ly->kda_q_asvd_v.host);
        bool k_asvd = (ly->kda_k_asvd_r > 0 && ly->kda_k_asvd_r <= 256 &&
                       ly->kda_k_asvd_u.host && ly->kda_k_asvd_v.host);
        bool g_asvd = (ly->kda_g_asvd_r > 0 && ly->kda_g_asvd_r <= 256 &&
                       ly->kda_g_asvd_u.host && ly->kda_g_asvd_v.host);
        float *uq_act = NULL, *uk_act = NULL, *ug_act = NULL;
        bool uq_heap = false, uk_heap = false, ug_heap = false;
        size_t scr_rem = (size_t)(scr - rt->scratch_host) < rt->scratch_floats
                       ? (rt->scratch_floats - (size_t)(scr - rt->scratch_host)) : 0u;
        if (q_asvd) {
            size_t nf = (size_t)T * (size_t)(H * ly->kda_q_asvd_r);
            if (nf <= scr_rem) { uq_act = scr; scr += nf; scr_rem -= nf; }
            else { uq_act = (float *)malloc(nf * sizeof(float)); uq_heap = true; }
        }
        if (k_asvd) {
            size_t nf = (size_t)T * (size_t)(H * ly->kda_k_asvd_r);
            if (nf <= scr_rem) { uk_act = scr; scr += nf; scr_rem -= nf; }
            else { uk_act = (float *)malloc(nf * sizeof(float)); uk_heap = true; }
        }
        if (g_asvd) {
            size_t nf = (size_t)T * (size_t)(H * ly->kda_g_asvd_r);
            if (nf <= scr_rem) { ug_act = scr; scr += nf; scr_rem -= nf; }
            else { ug_act = (float *)malloc(nf * sizeof(float)); ug_heap = true; }
        }
        if ((q_asvd && !uq_act) || (k_asvd && !uk_act) || (g_asvd && !ug_act)) {
            if (uq_heap) free(uq_act);
            if (uk_heap) free(uk_act);
            if (ug_heap) free(ug_act);
            return false;
        }

        const km_mv_proj kda_x_projs[6] = {
            { q_asvd ? &ly->kda_q_asvd_u : &ly->kda_q, q_asvd ? uq_act : q_raw,
              q_asvd ? (H * ly->kda_q_asvd_r) : KD, q_asvd ? -1 : l, q_asvd ? -1 : LW_Q },
            { k_asvd ? &ly->kda_k_asvd_u : &ly->kda_k, k_asvd ? uk_act : k_raw,
              k_asvd ? (H * ly->kda_k_asvd_r) : KD, k_asvd ? -1 : l, k_asvd ? -1 : LW_K },
            { &ly->kda_v,  v_raw, KD, l,  LW_V },
            { &ly->kda_fa, fa,    GR, -1, -1 },
            { &ly->kda_b,  raw_b, H,  l,  LW_BETA },
            { g_asvd ? &ly->kda_g_asvd_u : &ly->kda_g, g_asvd ? ug_act : g_out,
              g_asvd ? (H * ly->kda_g_asvd_r) : KD, g_asvd ? -1 : l, g_asvd ? -1 : LW_ZGATE },
        };
        bool ok = km_matvec_group(m, rt, x_norm, D, T, kda_x_projs, 6);
        if (ok && q_asvd)
            km_asvd_expand_host(m, &ly->kda_q_asvd_v, ly->kda_q_asvd_r, uq_act, x_norm, q_raw, D, H, HD, T, l, LW_Q);
        if (ok && k_asvd)
            km_asvd_expand_host(m, &ly->kda_k_asvd_v, ly->kda_k_asvd_r, uk_act, x_norm, k_raw, D, H, HD, T, l, LW_K);
        if (ok && g_asvd)
            km_asvd_expand_host(m, &ly->kda_g_asvd_v, ly->kda_g_asvd_r, ug_act, x_norm, g_out, D, H, HD, T, l, LW_ZGATE);
        if (uq_heap) free(uq_act);
        if (uk_heap) free(uk_act);
        if (ug_heap) free(ug_act);
        if (ok)
            ok = km_matvec(m, rt, &ly->kda_fb, fa, raw_g, GR, KD, T, 0.0f, l, LW_ALPHA);
        if (!ok) return false;

        int ki = ly->kda_idx;
        float *st_layer = rt->kda_state_host + (size_t)ki * rt->kda_state_floats_per_layer;
        float *cv_layer = rt->kda_conv_host  + (size_t)ki * rt->kda_conv_floats_per_layer;

        // Save compact 1D pre-KDA inputs [T <= 8, 4*KD + H] (1.50 MiB/layer vs 51.4 MiB full state!)
        if (record_kda_rows && rt->kda_replay_in && T <= KIMI_MAX_VERIFY_ROWS) {
            size_t lstride = (size_t)KIMI_MAX_VERIFY_ROWS * rt->kda_replay_stride;
            float *rbase = rt->kda_replay_in + (size_t)ki * lstride;
            memcpy(rbase + 0u * (size_t)KIMI_MAX_VERIFY_ROWS * (size_t)KD, q_raw, (size_t)T * (size_t)KD * sizeof(float));
            memcpy(rbase + 1u * (size_t)KIMI_MAX_VERIFY_ROWS * (size_t)KD, k_raw, (size_t)T * (size_t)KD * sizeof(float));
            memcpy(rbase + 2u * (size_t)KIMI_MAX_VERIFY_ROWS * (size_t)KD, v_raw, (size_t)T * (size_t)KD * sizeof(float));
            memcpy(rbase + 3u * (size_t)KIMI_MAX_VERIFY_ROWS * (size_t)KD, raw_g, (size_t)T * (size_t)KD * sizeof(float));
            memcpy(rbase + 4u * (size_t)KIMI_MAX_VERIFY_ROWS * (size_t)KD, raw_b, (size_t)T * (size_t)H  * sizeof(float));
        }

        km_kda_par_ctx kctx = {
            .rt = rt, .ki = ki, .T = T, .H = H, .HD = HD, .KD = KD, .CK = CK,
            .replay_state_only = false,
            .use_lb = s->kda_gate_lower_bound < 0.0f,
            .lb_val = s->kda_gate_lower_bound,
            .rms_eps = s->rms_eps,
            .q_raw = q_raw, .k_raw = k_raw, .v_raw = v_raw,
            .q_c   = q_c,   .k_c   = k_c,   .v_c   = v_c,
            .raw_g = raw_g, .raw_b = raw_b, .g_out = g_out, .o_rec = o_rec,
            .wq = (const float *)ly->kda_q_conv.host,
            .wk = (const float *)ly->kda_k_conv.host,
            .wv = (const float *)ly->kda_v_conv.host,
            .dt_b  = (const float *)ly->kda_dt_bias.host,
            .a_log = (const float *)ly->kda_a_log.host,
            .on_w  = (const float *)ly->kda_o_norm.host,
            .st_layer = st_layer, .cv_layer = cv_layer
        };
        if (m->tp && H > 1)
            tpool_run(m->tp, km_kda_head_worker, &kctx, H);
        else
            km_kda_head_worker(&kctx, 0, H);

        return km_matvec(m, rt, &ly->kda_o, o_rec, sub_out, KD, D, T, 0.0f, l, LW_O);
    } else {
        int H     = s->n_head;
        int D_no  = s->qk_nope_dim;
        int D_pe  = s->qk_rope_dim;
        int D_qk  = D_no + D_pe;
        int D_v   = s->v_head_dim;
        int QL    = s->q_lora_rank;
        int KVL   = s->kv_lora_rank;
        int KVTOT = KVL + D_pe;
        int IH    = s->idx_heads;
        int ID    = s->idx_dim;
        int VO    = H * D_v;

        float *scr = rt->scratch_host;
        float *q_a     = scr; scr += (size_t)T * (size_t)QL;
        float *q_res   = scr; scr += (size_t)T * (size_t)QL;
        float *q_all   = scr; scr += (size_t)T * (size_t)(H * D_qk);
        float *kv_a    = scr; scr += (size_t)T * (size_t)KVTOT;
        float *kv_cn   = scr; scr += (size_t)T * (size_t)KVL;
        float *g_raw   = scr; scr += (size_t)T * (size_t)VO;
        float *o_heads = scr; scr += (size_t)T * (size_t)VO;
        float *idx_q   = scr; scr += (size_t)T * (size_t)(IH > 0 ? IH * ID : 1);
        float *idx_kr  = scr; scr += (size_t)T * (size_t)(IH > 0 ? ID : 1);
        float *idx_kn  = scr; scr += (size_t)T * (size_t)(IH > 0 ? ID : 1);
        float *idx_w   = scr; scr += (size_t)T * (size_t)(IH > 0 ? IH : 1);
        float *scores  = scr; scr += (size_t)(rt->n_ctx + 16);

        km_mv_proj dsa_x_projs[5];
        int n_dx = 0;
        dsa_x_projs[n_dx++] = (km_mv_proj){ &ly->attn_q_a,  q_a,   QL,    l, LW_Q };
        dsa_x_projs[n_dx++] = (km_mv_proj){ &ly->attn_kv_a, kv_a,  KVTOT, l, LW_KVA };
        if (s->mla_use_output_gate)
            dsa_x_projs[n_dx++] = (km_mv_proj){ &ly->attn_g, g_raw, VO, l, LW_ZGATE };
        if (IH > 0) {
            dsa_x_projs[n_dx++] = (km_mv_proj){ &ly->idx_wk,      idx_kr, ID, -1, -1 };
            dsa_x_projs[n_dx++] = (km_mv_proj){ &ly->idx_weights, idx_w,  IH, -1, -1 };
        }
        bool ok = km_matvec_group(m, rt, x_norm, D, T, dsa_x_projs, n_dx);
        if (!ok) return false;

        km_rmsnorm_cpu(q_a, (const float *)ly->attn_q_a_norm.host, q_res, s->rms_eps, QL, T);
        km_mv_proj dsa_q_projs[2];
        int n_dq = 0;
        dsa_q_projs[n_dq++] = (km_mv_proj){ &ly->attn_q_b, q_all, H * D_qk, -1, -1 };
        if (IH > 0)
            dsa_q_projs[n_dq++] = (km_mv_proj){ &ly->idx_wq_b, idx_q, IH * ID, -1, -1 };
        ok = km_matvec_group(m, rt, q_res, QL, T, dsa_q_projs, n_dq);
        if (!ok) return false;

        int di = ly->dsa_idx;
        f16_t *mla_cache = rt->mla_kv_host + (size_t)di * (size_t)rt->n_ctx * (size_t)KVTOT;
        for (int t = 0; t < T; t++) {
            const float *kva_t = kv_a + (size_t)t * (size_t)KVTOT;
            float *kvc_t = kv_cn + (size_t)t * (size_t)KVL;
            km_rmsnorm_cpu(kva_t, (const float *)ly->attn_kv_a_norm.host, kvc_t, s->rms_eps, KVL, 1);
            f16_t *dst_kv = mla_cache + (size_t)(pos + t) * (size_t)KVTOT;
            for (int d = 0; d < KVL; d++)  dst_kv[d] = f32_to_f16_soft(kvc_t[d]);
            for (int d = 0; d < D_pe; d++) dst_kv[KVL + d] = f32_to_f16_soft(kva_t[KVL + d]);
        }

        f16_t *ik_cache = NULL;
        if (IH > 0) {
            km_layernorm_cpu(idx_kr,
                             (const float *)ly->idx_k_norm_w.host,
                             (const float *)ly->idx_k_norm_b.host,
                             idx_kn, s->rms_eps, ID, T);
            ik_cache = rt->idx_k_host + (size_t)di * (size_t)rt->n_ctx * (size_t)ID;
            for (int t = 0; t < T; t++) {
                f16_t *dst_ik = ik_cache + (size_t)(pos + t) * (size_t)ID;
                const float *src_ik = idx_kn + (size_t)t * (size_t)ID;
                for (int d = 0; d < ID; d++) dst_ik[d] = f32_to_f16_soft(src_ik[d]);
            }
        }

        size_t kvb_rb = ggml_row_size(ly->attn_kv_b.type, (int64_t)KVL);
        float sm_scale = 1.0f / sqrtf((float)D_qk);
        int max_seq_chunk = pos + T;
        int max_sel = (IH > 0 && s->idx_topk > 0 && max_seq_chunk > s->idx_topk)
                    ? s->idx_topk : max_seq_chunk;
        if (max_sel < 1) max_sel = 1;

        int32_t *sel_idx = (int32_t *)malloc((size_t)(max_sel + 16) * sizeof(int32_t));
        int32_t  sel_cnts[16];
        float   *kvc_all = (float *)malloc((size_t)T * (size_t)max_sel * (size_t)KVTOT * sizeof(float));
        if (!sel_idx || !kvc_all) {
            free(sel_idx); free(kvc_all);
            return false;
        }

        for (int t = 0; t < T; t++) {
            int seq_len = pos + t + 1;
            int32_t sel_cnt = seq_len;
            if (IH > 0 && s->idx_topk > 0 && seq_len > s->idx_topk) {
                km_dsa_idx_ctx ictx = {
                    .ik_cache = ik_cache,
                    .iqt = idx_q + (size_t)t * (size_t)(IH * ID),
                    .iwt = idx_w + (size_t)t * (size_t)IH,
                    .scores = scores,
                    .IH = IH, .ID = ID,
                    .idx_sc = (1.0f / sqrtf((float)IH)) * (1.0f / sqrtf((float)ID))
                };
                if (m->tp && seq_len >= 512)
                    tpool_run(m->tp, km_dsa_idx_worker, &ictx, seq_len);
                else
                    km_dsa_idx_worker(&ictx, 0, seq_len);
                km_dsa_select_topk(scores, seq_len, s->idx_topk, sel_idx, &sel_cnt);
            } else {
                for (int sp = 0; sp < seq_len; sp++) sel_idx[sp] = sp;
                sel_cnt = seq_len;
            }
            sel_cnts[t] = sel_cnt;

            float *kvc_t = kvc_all + (size_t)t * (size_t)max_sel * (size_t)KVTOT;
            for (int ki = 0; ki < sel_cnt; ki++) {
                const f16_t *src_kv = mla_cache + (size_t)sel_idx[ki] * (size_t)KVTOT;
                float *dst_f = kvc_t + (size_t)ki * (size_t)KVTOT;
                for (int d = 0; d < KVTOT; d++) dst_f[d] = f16_to_f32(src_kv[d]);
            }
        }

        km_dsa_head_ctx dctx = {
            .kvb_host = ly->attn_kv_b.host, .kvb_type = ly->attn_kv_b.type, .kvb_rb = kvb_rb,
            .q_all = q_all, .g_raw = g_raw, .o_heads = o_heads,
            .kvc_all = kvc_all, .sel_cnts = sel_cnts, .max_sel = max_sel,
            .T = T, .H = H, .D_no = D_no, .D_pe = D_pe, .D_qk = D_qk,
            .D_v = D_v, .KVL = KVL, .KVTOT = KVTOT, .VO = VO,
            .sm_scale = sm_scale, .use_gate = s->mla_use_output_gate,
            .failed = 0
        };
        if (m->tp && H > 1)
            tpool_run(m->tp, km_dsa_head_worker, &dctx, H);
        else
            km_dsa_head_worker(&dctx, 0, H);

        if (atomic_load_explicit(&dctx.failed, memory_order_relaxed)) ok = false;
        free(sel_idx); free(kvc_all);
        if (!ok) return false;
        return km_matvec(m, rt, &ly->attn_output, o_heads, sub_out, VO, D, T, 0.0f, l, LW_O);
    }
}

// -----------------------------------------------------------------------------
// Forward pass over a chunk of T <= 16 tokens starting at `pos`
// -----------------------------------------------------------------------------
static bool km_forward_chunk(model_t *m, km_rt *rt, const int32_t *tokens, int T,
                             int pos, bool want_logits, bool keep_all,
                             bool record_kda_rows, int batch_off) {
    const kimi_shape *s = &rt->s;
    int D = s->n_embd;
    int max_blk = s->n_attn_res_blocks > 0 ? s->n_attn_res_blocks : 1;

    size_t need_cw = (size_t)T * (size_t)(4 + max_blk) * (size_t)D;
    bool cw_heap = false;
    float *cw_base = NULL;
    if (rt->chunk_work_buf && need_cw <= rt->chunk_work_floats) {
        cw_base = rt->chunk_work_buf;
    } else {
        cw_base = (float *)calloc(need_cw, sizeof(float));
        if (!cw_base) return false;
        cw_heap = true;
    }
    float *prefix  = cw_base;
    float *blocks  = prefix + (size_t)T * (size_t)D;
    float *h_mix   = blocks + (size_t)T * (size_t)max_blk * (size_t)D;
    float *x_norm  = h_mix  + (size_t)T * (size_t)D;
    float *sub_out = x_norm + (size_t)T * (size_t)D;

    // 1. Token embedding lookup (with multimodal --mmproj embedding span injection)
    size_t emb_rb = ggml_row_size(rt->tok_embd.type, (int64_t)D);
    for (int t = 0; t < T; t++) {
        const float *mm_e = runner_mm_emb_at(m->mm_turn, pos + t);
        if (mm_e) {
            memcpy(prefix + (size_t)t * (size_t)D, mm_e, (size_t)D * sizeof(float));
        } else {
            int32_t tok = tokens[t];
            if (tok < 0 || tok >= s->n_vocab) tok = 0;
            dequant_row(rt->tok_embd.type, rt->tok_embd.host + (size_t)tok * emb_rb,
                        prefix + (size_t)t * (size_t)D, D);
        }
    }

    int num_res_blocks = 0;
    bool ok = true;

    for (int l = 0; ok && l < s->n_layers; l++) {
        km_layer *ly = &rt->layers[l];

        // SeqMoE (arXiv:2609.12978): harvest completed lookahead prefetches for layer l
        // (or shared shard) and issue non-blocking L+2..L+5 lookahead before KDA/DSA runs!
        if (rt->seqmoe_active &&
            (rt->seqmoe_target_layer == l ||
             (ly->ffn == 'M' && rt->seqmoe_part_idx == ly->cold_part_idx))) {
            km_seqmoe_drain(rt, true, m->tp);
        }
        km_seqmoe_maybe_prefetch(rt, l);

        // Pre-attention AttnRes + RMSNorm
        if (s->attn_res_block_size > 0) {
            km_attn_res_mix_ex_cpu(prefix, blocks, num_res_blocks, max_blk,
                                   (const float *)ly->attn_res_norm.host, &ly->attn_res_proj,
                                   h_mix, s->rms_eps, D, T, rt->lr_attnres);
            if ((l % s->attn_res_block_size) == 0) {
                for (int t = 0; t < T; t++) {
                    memcpy(blocks + ((size_t)t * (size_t)max_blk + (size_t)num_res_blocks) * (size_t)D,
                           prefix + (size_t)t * (size_t)D,
                           (size_t)D * sizeof(float));
                }
                num_res_blocks++;
                memset(prefix, 0, (size_t)T * (size_t)D * sizeof(float));
            }
            km_rmsnorm_cpu(h_mix, (const float *)ly->attn_norm.host, x_norm, s->rms_eps, D, T);
        } else {
            km_rmsnorm_cpu(prefix, (const float *)ly->attn_norm.host, x_norm, s->rms_eps, D, T);
        }

        // Token Mixer: KDA ('K') or Gated DSA ('D')
        ok = km_run_layer_mixer_micro(m, rt, l, ly, x_norm, sub_out, T, pos, record_kda_rows);
        if (!ok) break;

        for (size_t i = 0; i < (size_t)T * (size_t)D; i++) prefix[i] += sub_out[i];

        // Post-attention AttnRes + RMSNorm
        if (s->attn_res_block_size > 0) {
            km_attn_res_mix_ex_cpu(prefix, blocks, num_res_blocks, max_blk,
                                   (const float *)ly->ffn_res_norm.host, &ly->ffn_res_proj,
                                   h_mix, s->rms_eps, D, T, rt->lr_attnres);
            km_rmsnorm_cpu(h_mix, (const float *)ly->ffn_norm.host, x_norm, s->rms_eps, D, T);
        } else {
            km_rmsnorm_cpu(prefix, (const float *)ly->ffn_norm.host, x_norm, s->rms_eps, D, T);
        }

        // FFN / LatentMoE
        if (ly->ffn == 'D') {
            float *scr = rt->scratch_host;
            float *fg = scr; scr += (size_t)T * (size_t)s->n_ff_dense;
            float *fu = scr; scr += (size_t)T * (size_t)s->n_ff_dense;
            const km_mv_proj dffn_projs[2] = {
                { &ly->ffn_gate, fg, s->n_ff_dense, l, LW_GATE },
                { &ly->ffn_up,   fu, s->n_ff_dense, l, LW_UP },
            };
            ok = km_matvec_group(m, rt, x_norm, D, T, dffn_projs, 2);
            if (!ok) break;
            size_t tot_ff = (size_t)T * (size_t)s->n_ff_dense;
            for (size_t i = 0; i < tot_ff; i++)
                fg[i] = km_situ_elem(fg[i], fu[i], s->situ_beta, s->situ_linear_beta, NULL, NULL);
            ok = km_matvec(m, rt, &ly->ffn_down, fg, sub_out, s->n_ff_dense, D, T, 0.0f, l, LW_DOWN);
        } else {
            ok = km_run_latent_moe_chunk(m, rt, l, ly, x_norm, sub_out, T, record_kda_rows);
        }
        if (!ok) break;

        for (size_t i = 0; i < (size_t)T * (size_t)D; i++) prefix[i] += sub_out[i];

        // Capture DSpark auxiliary prefix_sum stream after designated target layers!
        if (rt->dspark_bound) {
            for (int a = 0; a < s->n_dspark_aux; a++) {
                if (s->dspark_aux_layers[a] == l) {
                    for (int t = 0; t < T; t++) {
                        int dst_row = batch_off + t;
                        if (dst_row < 0 || dst_row >= rt->max_batch) continue;
                        float *dst_a = rt->dsp_aux_ring +
                            ((size_t)dst_row * (size_t)s->n_dspark_aux + (size_t)a) * (size_t)D;
                        memcpy(dst_a, prefix + (size_t)t * (size_t)D, (size_t)D * sizeof(float));
                    }
                }
            }
        }
    }

    if (rt->seqmoe_active) km_seqmoe_drain(rt, false, NULL);
    if (ok && want_logits) {
        if (s->attn_res_block_size > 0) {
            km_attn_res_mix_ex_cpu(prefix, blocks, num_res_blocks, max_blk,
                                   (const float *)rt->out_attn_res_norm.host, &rt->out_attn_res_proj,
                                   h_mix, s->rms_eps, D, T, rt->lr_attnres);
            km_rmsnorm_cpu(h_mix, (const float *)rt->output_norm.host, x_norm, s->rms_eps, D, T);
        } else {
            km_rmsnorm_cpu(prefix, (const float *)rt->output_norm.host, x_norm, s->rms_eps, D, T);
        }

        int t_start = keep_all ? 0 : (T - 1);
        int n_rows  = keep_all ? T : 1;
        if (keep_all && !km_ensure_logits_rows(rt, batch_off + T)) {
            ok = false;
        }
        float *dst_l = keep_all
                     ? (rt->logits_all + (size_t)batch_off * (size_t)s->n_vocab)
                     : m->logits;
        if (ok) {
            ok = km_matvec(m, rt, &rt->output, x_norm + (size_t)t_start * (size_t)D,
                           dst_l, D, s->n_vocab, n_rows, 0.0f, -1, -1);
        }
        if (ok && keep_all) {
            memcpy(m->logits, dst_l + (size_t)(T - 1) * (size_t)s->n_vocab,
                   (size_t)s->n_vocab * sizeof(float));
        }
    }

    if (cw_heap) free(cw_base);
    return ok;
}

// -----------------------------------------------------------------------------
// Phase 1D: Full-Prompt Layer-Major Prefill (N > 16, up to 2,048 tokens/tile)
// Processes all N tokens through Layer l before advancing to Layer l+1, reading
// each active cold expert AT MOST ONCE per layer in ascending LBA order with
// 0-ULP batch-invariant parity against chunk_max = 16!
// -----------------------------------------------------------------------------
typedef struct {
    int            slot;
    bool           is_hot;
    bool           run_on_gpu;
    bool           ran_on_gpu;
    bool           cpu_done;
    bool           is_rans_pkt;
    bool           apro_p0_only;
    bool           lru_mask_p0;
    bool           async_deferred;
    int            cold_idx;
    int            unpack_slot;
    const uint8_t *rans_pkt_ptr;
    uint32_t       rans_pkt_cap;
    const uint8_t *w1_ptr;
    const uint8_t *w3_ptr;
    const uint8_t *w2_ptr;
    int            qtype;
    int            n_uses;
    int            pair_off;
} km_lm_exp;

typedef struct {
    int ai;
    int gpu_base;
    int nu;
} km_lm_gpu_pend;

static void km_eval_lm_expert_cpu(const km_lm_exp *ae, const int *tok_list,
                                  const float *z_in, int exp_in, int n_ff_exp,
                                  float situ_beta, float situ_lin_beta,
                                  float *pair_dst, float *mid_buf, float *rot_buf) {
    int nu = ae->n_uses;
    if (nu <= 0) return;
    if (ae->qtype == KIMI_EXP_DUAL_E8) {
        km_eval_dual_e8_multi_cpu(ae->w1_ptr, ae->w3_ptr, ae->w2_ptr, nu, tok_list, z_in,
                                  exp_in, n_ff_exp, situ_beta, situ_lin_beta,
                                  pair_dst, mid_buf, rot_buf);
        return;
    }
    size_t rb_in = km_exp_row_bytes(ae->qtype, exp_in);
    size_t rb_ff = km_exp_row_bytes(ae->qtype, n_ff_exp);
    const float *xs[VEC_DOT_MULTI_MAX];
    for (int u0 = 0; u0 < nu; u0 += VEC_DOT_MULTI_MAX) {
        int nc = nu - u0;
        if (nc > VEC_DOT_MULTI_MAX) nc = VEC_DOT_MULTI_MAX;
        for (int c = 0; c < nc; c++)
            xs[c] = z_in + (size_t)tok_list[u0 + c] * (size_t)exp_in;
        for (int r = 0; r < n_ff_exp; r++) {
            float gv[VEC_DOT_MULTI_MAX], uv[VEC_DOT_MULTI_MAX];
            if (nc == 1) {
                gv[0] = vec_dot(ae->qtype, ae->w1_ptr + (size_t)r * rb_in, xs[0], exp_in);
                uv[0] = vec_dot(ae->qtype, ae->w3_ptr + (size_t)r * rb_in, xs[0], exp_in);
            } else {
                vec_dot_multi(ae->qtype, ae->w1_ptr + (size_t)r * rb_in, xs, nc, exp_in, gv);
                vec_dot_multi(ae->qtype, ae->w3_ptr + (size_t)r * rb_in, xs, nc, exp_in, uv);
            }
            for (int c = 0; c < nc; c++)
                mid_buf[(size_t)c * (size_t)n_ff_exp + (size_t)r] =
                    km_situ_elem(gv[c], uv[c], situ_beta, situ_lin_beta, NULL, NULL);
        }
        const float *ms[VEC_DOT_MULTI_MAX];
        for (int c = 0; c < nc; c++) ms[c] = mid_buf + (size_t)c * (size_t)n_ff_exp;
        for (int r = 0; r < exp_in; r++) {
            float dv[VEC_DOT_MULTI_MAX];
            if (nc == 1)
                dv[0] = vec_dot(ae->qtype, ae->w2_ptr + (size_t)r * rb_ff, ms[0], n_ff_exp);
            else
                vec_dot_multi(ae->qtype, ae->w2_ptr + (size_t)r * rb_ff, ms, nc, n_ff_exp, dv);
            for (int c = 0; c < nc; c++)
                pair_dst[(size_t)(u0 + c) * (size_t)exp_in + (size_t)r] = dv[c];
        }
    }
}

typedef struct {
    km_rt          *rt;
    km_layer       *ly;
    int             layer_idx;
    km_lm_exp      *exps;
    int             n_act;
    const int      *flat_tok;
    const float    *z_lat_all;
    float          *lm_pairs_out;
    int             exp_in;
    int             n_ff_exp;
    float           situ_beta;
    float           situ_lin_beta;
    size_t          raw_cold_tot;
    kimi_uring     *layer_ur;
    km_miss_plan   *misses;
    int             n_miss;
    bool           *miss_ok;
    int            *n_unpack_used_ptr;
    int            *gpu_ord_ptr;
    int            *gpu_cursor_ptr;
    km_lm_gpu_pend *gpu_pend;
    int            *n_gpu_pend_ptr;
    bool           *gpu_ok_ptr;

    int             ready_q[2 * KIMI_MAX_EXPERTS];
    atomic_int      ready_head;
    atomic_int      ready_tail;
    atomic_int      cpu_done_cnt;
    atomic_int      producer_done;
    atomic_int      cpu_failed;
} km_lm_overlap_ctx;

static bool km_lm_flush_gpu_ring(km_lm_overlap_ctx *c) {
    int cur = *c->gpu_cursor_ptr;
    if (cur <= 0) return true;
    km_rt *rt = c->rt;
    if (!km_gpu_verify_rans_err(rt) ||
        !gpu_kimi_dtoh(rt->gpu, rt->gpu_pairs_host, rt->dev_exp_pairs,
                       (size_t)cur * (size_t)c->exp_in * sizeof(float)))
        return false;
    int np = *c->n_gpu_pend_ptr;
    for (int i = 0; i < np; i++) {
        const km_lm_gpu_pend *gp = &c->gpu_pend[i];
        km_lm_exp *ae = &c->exps[gp->ai];
        memcpy(c->lm_pairs_out + (size_t)ae->pair_off * (size_t)c->exp_in,
               rt->gpu_pairs_host + (size_t)gp->gpu_base * (size_t)c->exp_in,
               (size_t)gp->nu * (size_t)c->exp_in * sizeof(float));
    }
    *c->gpu_cursor_ptr = 0;
    *c->n_gpu_pend_ptr = 0;
    *c->gpu_ord_ptr    = 0;
    return true;
}

static bool km_lm_dispatch_gpu_exp(km_lm_overlap_ctx *c, int ai) {
    km_rt *rt = c->rt;
    const kimi_shape *s = &rt->s;
    if (km_test_gpu_fail_at > 0 && ++km_test_gpu_exp_seq == km_test_gpu_fail_at) return false;
    km_lm_exp *ae = &c->exps[ai];
    int nu = ae->n_uses;
    int ring_cap = rt->gpu_pair_ring_cap > 0 ? rt->gpu_pair_ring_cap : 2048;
    int zg_cap   = rt->gpu_zgath_cap > 0 ? rt->gpu_zgath_cap : 2048;
    if (nu <= 0 || nu > zg_cap || nu > ring_cap || c->exp_in > 8192) return false;
    if (!ae->w1_ptr && !ae->is_rans_pkt) return false;

    if (*c->gpu_cursor_ptr + nu > ring_cap) {
        if (!km_lm_flush_gpu_ring(c)) return false;
    }

    int ord = (*c->gpu_ord_ptr)++;
    int sb  = ord & 1;
    int gpu_base = *c->gpu_cursor_ptr;
    uint64_t st_base = rt->dev_exp_stage[sb];
    size_t w1_b = km_exp_row_bytes(ae->qtype, c->exp_in) * (size_t)s->n_ff_exp;
    size_t w3_b = w1_b;
    size_t w2_b = km_exp_row_bytes(ae->qtype, s->n_ff_exp) * (size_t)c->exp_in;
    uint64_t w1_d = 0, w3_d = 0, w2_d = 0;

    if (ord >= 2) {
        if (!gpu_kimi_wait_event(rt->gpu, 1, 2 + sb)) return false;
        if (!gpu_kimi_sync_event(rt->gpu, 0 + sb)) return false;
    }

    bool used_stream1 = false;
    bool have_rplan   = false;
    km_gpu_rans_plan rplan;
    if (ae->is_hot && c->ly->exps_gate_up_hot.dev != 0 && c->ly->exps_down_hot.dev != 0) {
        uint64_t gu_d = c->ly->exps_gate_up_hot.dev + (uint64_t)((size_t)ae->slot * (w1_b + w3_b));
        w1_d = gu_d;
        w3_d = gu_d + (uint64_t)w1_b;
        w2_d = c->ly->exps_down_hot.dev + (uint64_t)((size_t)ae->slot * w2_b);
    } else if (ae->is_hot) {
        if (!gpu_kimi_htod_async(rt->gpu, st_base, ae->w1_ptr, w1_b + w3_b, 1) ||
            !gpu_kimi_htod_async(rt->gpu, st_base + (uint64_t)(w1_b + w3_b), ae->w2_ptr, w2_b, 1))
            return false;
        used_stream1 = true;
        w1_d = st_base; w3_d = st_base + (uint64_t)w1_b; w2_d = st_base + (uint64_t)(w1_b + w3_b);
    } else if (ae->is_rans_pkt) {
        size_t tot_exp_b = w1_b + w3_b + w2_b;
        if (!km_gpu_stage_rans_async(rt, sb, ae->rans_pkt_ptr, (size_t)ae->rans_pkt_cap,
                                     tot_exp_b, ae->apro_p0_only, st_base, &rplan))
            return false;
        used_stream1 = true;
        have_rplan   = true;
        w1_d = st_base; w3_d = st_base + (uint64_t)w1_b; w2_d = st_base + (uint64_t)(w1_b + w3_b);
    } else if (ae->lru_mask_p0) {
        size_t tot_exp_b = w1_b + w3_b + w2_b;
        uint8_t *tmp_m = (uint8_t *)malloc(tot_exp_b);
        if (!tmp_m) return false;
        km_dual_e8_copy_plane0_raw(tmp_m, ae->w1_ptr, tot_exp_b);
        bool ok_up = gpu_kimi_htod_async(rt->gpu, st_base, tmp_m, tot_exp_b, 1) &&
                     gpu_kimi_sync_stream(rt->gpu, 1);
        free(tmp_m);
        if (!ok_up) return false;
        w1_d = st_base; w3_d = st_base + (uint64_t)w1_b; w2_d = st_base + (uint64_t)(w1_b + w3_b);
    } else {
        size_t tot_exp_b = w1_b + w3_b + w2_b;
        if (!gpu_kimi_htod_async(rt->gpu, st_base, ae->w1_ptr, tot_exp_b, 1))
            return false;
        used_stream1 = true;
        w1_d = st_base; w3_d = st_base + (uint64_t)w1_b; w2_d = st_base + (uint64_t)(w1_b + w3_b);
    }

    const int *toks = c->flat_tok + ae->pair_off;
    float *zg = rt->pinned_z_gath[sb];
    for (int u = 0; u < nu; u++) {
        memcpy(zg + (size_t)u * (size_t)c->exp_in,
               c->z_lat_all + (size_t)toks[u] * (size_t)c->exp_in,
               (size_t)c->exp_in * sizeof(float));
    }
    if (!gpu_kimi_htod_async(rt->gpu, rt->dev_z_gath[sb], zg,
                             (size_t)nu * (size_t)c->exp_in * sizeof(float), 1))
        return false;
    used_stream1 = true;

    if (used_stream1) {
        if (!gpu_kimi_record_event(rt->gpu, 0 + sb, 1) ||
            !gpu_kimi_wait_event(rt->gpu, 0, 0 + sb))
            return false;
    }
    if (have_rplan && !km_gpu_launch_rans_decode(rt, &rplan, st_base))
        return false;

    int qt  = ae->qtype;
    int nff = s->n_ff_exp;
    int ein = c->exp_in;
    float sb_v = s->situ_beta, sl_v = s->situ_linear_beta;
    int step_cap = 16;
    if (gpu_kimi_has_kernel(rt->gpu, GPU_KIMI_K_SM120_GEMM_MXF8F6F4) &&
        rt->dev_scr_vec_bytes > 0 && nff > 0) {
        int by_buf = (int)(rt->dev_scr_vec_bytes / ((size_t)nff * sizeof(float)));
        if (by_buf >= 64)      step_cap = 64;
        else if (by_buf >= 32) step_cap = 32;
    }

    // Evaluate all nu tokens in Tensor Core / Warp batches while expert weight stays hot in stage[sb]!
    for (int u0 = 0; u0 < nu; u0 += step_cap) {
        int nc = nu - u0;
        if (nc > step_cap) nc = step_cap;
        int tot_ff = nc * nff;
        uint64_t x_d   = rt->dev_z_gath[sb] + (uint64_t)((size_t)u0 * (size_t)ein * sizeof(float));
        uint64_t g_d   = rt->dev_tmp1;
        uint64_t up_d  = (step_cap > 16) ? rt->dev_tmp3
                       : (rt->dev_tmp1 + (uint64_t)((size_t)tot_ff * sizeof(float)));
        uint64_t m_d   = rt->dev_tmp2;
        uint64_t out_d = rt->dev_exp_pairs + (uint64_t)((size_t)(gpu_base + u0) * (size_t)ein * sizeof(float));
        void *as[] = { &g_d, &up_d, &m_d, &sb_v, &sl_v, &tot_ff };
        if (!km_launch_dev_gemm(rt, w1_d, qt, x_d, ein, g_d,   nff, ein, nff, nc, 0.0f) ||
            !km_launch_dev_gemm(rt, w3_d, qt, x_d, ein, up_d,  nff, ein, nff, nc, 0.0f) ||
            !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_SITU_MUL, (unsigned)((tot_ff + 255) / 256), 1u, 1u, 256u, 1u, 1u, 0u, 0, as) ||
            !km_launch_dev_gemm(rt, w2_d, qt, m_d, nff, out_d, ein, nff, ein, nc, 0.0f))
            return false;
    }
    if (!gpu_kimi_record_event(rt->gpu, 2 + sb, 0))
        return false;

    int pi = (*c->n_gpu_pend_ptr)++;
    c->gpu_pend[pi].ai       = ai;
    c->gpu_pend[pi].gpu_base = gpu_base;
    c->gpu_pend[pi].nu       = nu;
    *c->gpu_cursor_ptr += nu;
    ae->ran_on_gpu = true;
    return true;
}

static bool km_lm_consume_cpu_exp(km_lm_overlap_ctx *c, int ai, float *mid, float *rot) {
    km_rt *rt = c->rt;
    const kimi_shape *s = &rt->s;
    km_lm_exp *ae = &c->exps[ai];
    uint8_t *tmp_up = NULL;
    if (ae->is_rans_pkt) {
        if (!ae->rans_pkt_ptr) return false;
        uint8_t *up_dst = NULL;
        if (ae->unpack_slot >= 0 && rt->rans_unpack_buf) {
            up_dst = rt->rans_unpack_buf + (size_t)ae->unpack_slot * (size_t)s->cold_bundle_stride;
        } else {
            tmp_up = (uint8_t *)malloc((size_t)s->cold_bundle_stride);
            if (!tmp_up) return false;
            up_dst = tmp_up;
        }
        if (!km_rans_decode_capsule_cpu_ex(ae->rans_pkt_ptr, (size_t)ae->rans_pkt_cap,
                                           c->raw_cold_tot, ae->apro_p0_only, up_dst, NULL)) {
            free(tmp_up);
            return false;
        }
        ae->w1_ptr = up_dst;
        ae->w3_ptr = up_dst + s->cold_w1_bytes;
        ae->w2_ptr = up_dst + s->cold_w1_bytes + s->cold_w3_bytes;
        ae->is_rans_pkt = false;
    } else if (ae->lru_mask_p0) {
        if (!ae->w1_ptr) return false;
        uint8_t *up_dst = NULL;
        if (ae->unpack_slot >= 0 && rt->rans_unpack_buf) {
            up_dst = rt->rans_unpack_buf + (size_t)ae->unpack_slot * (size_t)s->cold_bundle_stride;
        } else {
            tmp_up = (uint8_t *)malloc(c->raw_cold_tot);
            if (!tmp_up) return false;
            up_dst = tmp_up;
        }
        km_dual_e8_copy_plane0_raw(up_dst, ae->w1_ptr, c->raw_cold_tot);
        ae->w1_ptr = up_dst;
        ae->w3_ptr = up_dst + s->cold_w1_bytes;
        ae->w2_ptr = up_dst + s->cold_w1_bytes + s->cold_w3_bytes;
    }
    if (!ae->w1_ptr || !ae->w3_ptr || !ae->w2_ptr) {
        free(tmp_up);
        return false;
    }
    km_eval_lm_expert_cpu(ae, c->flat_tok + ae->pair_off, c->z_lat_all, c->exp_in, c->n_ff_exp,
                          c->situ_beta, c->situ_lin_beta,
                          c->lm_pairs_out + (size_t)ae->pair_off * (size_t)c->exp_in, mid, rot);
    if (tmp_up) {
        ae->w1_ptr = ae->w3_ptr = ae->w2_ptr = NULL;
        free(tmp_up);
    }
    ae->cpu_done = true;
    return true;
}

static void km_lm_overlap_worker(void *arg, int t0, int t1) {
    km_lm_overlap_ctx *c = (km_lm_overlap_ctx *)arg;
    int max_c = (c->exp_in > c->n_ff_exp) ? c->exp_in : c->n_ff_exp;
    float *mid = (float *)malloc((size_t)VEC_DOT_MULTI_MAX * (size_t)c->n_ff_exp * sizeof(float));
    float *rot = (float *)malloc((size_t)VEC_DOT_MULTI_MAX * (size_t)max_c * sizeof(float));
    if (!mid) atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);

    for (int tid = t0; tid < t1; tid++) {
        if (tid == 0) {
            km_rt *rt = c->rt;
            const kimi_shape *s = &rt->s;
            int ring_cap = rt->uring_ring_cap > 0 ? rt->uring_ring_cap : 128;
            for (int ai = 0; ai < c->n_act; ai++) {
                km_lm_exp *ae = &c->exps[ai];
                if (!ae->run_on_gpu || (!ae->w1_ptr && !ae->is_rans_pkt)) continue;
                if (!*c->gpu_ok_ptr || !km_lm_dispatch_gpu_exp(c, ai)) {
                    *c->gpu_ok_ptr = false;
                    ae->ran_on_gpu = false;
                    if ((ae->is_rans_pkt || ae->lru_mask_p0) && ae->unpack_slot < 0 &&
                        rt->rans_unpack_buf && *c->n_unpack_used_ptr < ring_cap)
                        ae->unpack_slot = (*c->n_unpack_used_ptr)++;
                    int qpos = atomic_load_explicit(&c->ready_tail, memory_order_relaxed);
                    c->ready_q[qpos] = ai;
                    atomic_store_explicit(&c->ready_tail, qpos + 1, memory_order_release);
                }
            }

            for (int w0 = 0; w0 < c->n_miss; w0 += ring_cap) {
                int wn = c->n_miss - w0;
                if (wn > ring_cap) wn = ring_cap;

                if (w0 > 0) {
                    int pub_target = atomic_load_explicit(&c->ready_tail, memory_order_relaxed);
                    while (atomic_load_explicit(&c->cpu_done_cnt, memory_order_acquire) < pub_target) {
                        int ch = atomic_load_explicit(&c->ready_head, memory_order_relaxed);
                        int ct = atomic_load_explicit(&c->ready_tail, memory_order_acquire);
                        if (ch < ct &&
                            atomic_compare_exchange_weak_explicit(&c->ready_head, &ch, ch + 1,
                                                                  memory_order_acq_rel, memory_order_relaxed)) {
                            if (!mid || !km_lm_consume_cpu_exp(c, c->ready_q[ch], mid, rot))
                                atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);
                            atomic_fetch_add_explicit(&c->cpu_done_cnt, 1, memory_order_release);
                        }
                    }
                    if (rt->on_cuda && *c->gpu_ord_ptr > 0) {
                        if (!gpu_kimi_sync_stream(rt->gpu, 1)) {
                            *c->gpu_ok_ptr = false;
                            (void)gpu_kimi_sync(rt->gpu);
                        }
                    }
                    for (int pk = w0 - ring_cap; pk < w0; pk++) {
                        if (pk < 0) continue;
                        if (c->misses[pk].direct_lru_slot < 0) {
                            km_lm_exp *pae = &c->exps[c->misses[pk].ui];
                            pae->w1_ptr = pae->w3_ptr = pae->w2_ptr = NULL;
                            pae->is_rans_pkt  = false;
                            pae->rans_pkt_ptr = NULL;
                            pae->unpack_slot  = -1;
                        }
                    }
                    *c->n_unpack_used_ptr = 0;
                }

                qsort(c->misses + w0, (size_t)wn, sizeof(km_miss_plan), km_cmp_miss_offset);

                kimi_io_req wreqs[128];
                bool handled[128];
                int32_t res_tag[128];
                for (int k = 0; k < wn; k++) {
                    handled[k] = false;
                    res_tag[k] = -1;
                    const km_miss_plan *mp = &c->misses[w0 + k];
                    uint8_t *dst = (mp->direct_lru_slot >= 0 && rt->lru_arena && c->ly->moe_idx >= 0)
                                 ? (rt->lru_arena + ((size_t)rt->lru_layer_off[c->ly->moe_idx] +
                                                     (size_t)mp->direct_lru_slot) * (size_t)s->cold_bundle_stride)
                                 : (rt->uring_stage_buf + (size_t)k * (size_t)s->cold_bundle_stride);
                    wreqs[k].offset   = mp->offset;
                    wreqs[k].dst      = dst;
                    wreqs[k].len      = mp->len;
                    wreqs[k].user_tag = (uint32_t)k;
                }

                int sub = (c->layer_ur && rt->uring_stage_buf)
                        ? kimi_uring_submit_reads(c->layer_ur, wreqs, wn) : 0;

                if (sub > 0 && !rt->async_io) {
                    while (kimi_uring_inflight(c->layer_ur) > 0) {
                        kimi_io_cqe cqes[32];
                        int got = kimi_uring_harvest(c->layer_ur, cqes, 32, 1);
                        if (got <= 0) break;

                        for (int ci = 0; ci < got; ci++) {
                            uint32_t tag = cqes[ci].user_tag;
                            if (tag >= (uint32_t)wn || handled[tag]) continue;
                            handled[tag] = true;
                            res_tag[tag] = cqes[ci].res;
                            const km_miss_plan *mp = &c->misses[w0 + (int)tag];
                            km_lm_exp *ae = &c->exps[mp->ui];
                            uint64_t rel_off = 0ULL;
                            uint32_t req_len = 0u;
                            km_cold_capsule_loc(s, c->layer_idx, ae->cold_idx, &rel_off, &req_len);
                            bool ok_rd = (cqes[ci].res == (int32_t)wreqs[tag].len);
                            const uint8_t *src = ok_rd
                                               ? (const uint8_t *)wreqs[tag].dst
                                               : (c->ly->exps_cold_bundle.host + rel_off);
                            if (!src) {
                                atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);
                                continue;
                            }
                            uint32_t eff_len = ok_rd ? wreqs[tag].len : req_len;
                            c->miss_ok[w0 + (int)tag] = ok_rd;
                            if (ok_rd) {
                                rt->stats.nvme_cold_reads++;
                                rt->stats.nvme_cold_bytes += (uint64_t)eff_len;
                            }
                            if (s->cold_rans) {
                                ae->is_rans_pkt  = true;
                                ae->rans_pkt_ptr = src;
                                ae->rans_pkt_cap = eff_len;
                            } else {
                                ae->w1_ptr = src;
                                ae->w3_ptr = src + s->cold_w1_bytes;
                                ae->w2_ptr = src + s->cold_w1_bytes + s->cold_w3_bytes;
                            }
                            bool sent_gpu = false;
                            if (ae->run_on_gpu && *c->gpu_ok_ptr) {
                                if (km_lm_dispatch_gpu_exp(c, mp->ui)) {
                                    sent_gpu = true;
                                } else {
                                    *c->gpu_ok_ptr = false;
                                    ae->ran_on_gpu = false;
                                }
                            }
                            if (!sent_gpu) {
                                if (s->cold_rans && rt->rans_unpack_buf && *c->n_unpack_used_ptr < ring_cap)
                                    ae->unpack_slot = (*c->n_unpack_used_ptr)++;
                                int qpos = atomic_load_explicit(&c->ready_tail, memory_order_relaxed);
                                c->ready_q[qpos] = mp->ui;
                                atomic_store_explicit(&c->ready_tail, qpos + 1, memory_order_release);
                            }
                        }
                    }
                    if (kimi_uring_inflight(c->layer_ur) > 0) {
                        kimi_uring_close(c->layer_ur);
                        if (rt->urings && c->ly->cold_part_idx < rt->n_urings)
                            rt->urings[c->ly->cold_part_idx] = NULL;
                        if (rt->uring == c->layer_ur) rt->uring = NULL;
                        atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);
                        break;
                    }
                } else if (sub > 0 && rt->async_io) {
                    kimi_io_cqe cqes[128];
                    int got = kimi_uring_harvest(c->layer_ur, cqes, sub, 0);
                    for (int ci = 0; ci < got; ci++) {
                        uint32_t tag = cqes[ci].user_tag;
                        if (tag < (uint32_t)wn) res_tag[tag] = cqes[ci].res;
                    }
                    while (kimi_uring_inflight(c->layer_ur) > 0) {
                        kimi_io_cqe drain[64];
                        int inf = kimi_uring_inflight(c->layer_ur);
                        int want = inf < 64 ? inf : 64;
                        if (kimi_uring_harvest(c->layer_ur, drain, want, want) <= 0) break;
                    }
                    if (kimi_uring_inflight(c->layer_ur) > 0) {
                        kimi_uring_close(c->layer_ur);
                        if (rt->urings && c->ly->cold_part_idx < rt->n_urings)
                            rt->urings[c->ly->cold_part_idx] = NULL;
                        if (rt->uring == c->layer_ur) rt->uring = NULL;
                        atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);
                        break;
                    }
                }

                for (int k = 0; k < wn; k++) {
                    if (handled[k]) continue;
                    const km_miss_plan *mp = &c->misses[w0 + k];
                    km_lm_exp *ae = &c->exps[mp->ui];
                    bool ok_rd = (res_tag[k] == (int32_t)wreqs[k].len);
                    if (rt->async_io && sub > 0 && !ok_rd) {
                        ae->async_deferred = true;
                        continue;
                    }
                    uint64_t rel_off = 0ULL;
                    uint32_t req_len = 0u;
                    km_cold_capsule_loc(s, c->layer_idx, ae->cold_idx, &rel_off, &req_len);
                    const uint8_t *src = ok_rd
                                       ? (const uint8_t *)wreqs[k].dst
                                       : (c->ly->exps_cold_bundle.host + rel_off);
                    if (!src) {
                        atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);
                        continue;
                    }
                    uint32_t eff_len = ok_rd ? wreqs[k].len : req_len;
                    c->miss_ok[w0 + k] = ok_rd;
                    if (ok_rd) {
                        rt->stats.nvme_cold_reads++;
                        rt->stats.nvme_cold_bytes += (uint64_t)eff_len;
                    }
                    if (s->cold_rans) {
                        ae->is_rans_pkt  = true;
                        ae->rans_pkt_ptr = src;
                        ae->rans_pkt_cap = eff_len;
                    } else {
                        ae->w1_ptr = src;
                        ae->w3_ptr = src + s->cold_w1_bytes;
                        ae->w2_ptr = src + s->cold_w1_bytes + s->cold_w3_bytes;
                    }
                    bool sent_gpu = false;
                    if (ae->run_on_gpu && *c->gpu_ok_ptr) {
                        if (km_lm_dispatch_gpu_exp(c, mp->ui)) {
                            sent_gpu = true;
                        } else {
                            *c->gpu_ok_ptr = false;
                            ae->ran_on_gpu = false;
                        }
                    }
                    if (!sent_gpu) {
                        if (s->cold_rans && rt->rans_unpack_buf && *c->n_unpack_used_ptr < ring_cap)
                            ae->unpack_slot = (*c->n_unpack_used_ptr)++;
                        int qpos = atomic_load_explicit(&c->ready_tail, memory_order_relaxed);
                        c->ready_q[qpos] = mp->ui;
                        atomic_store_explicit(&c->ready_tail, qpos + 1, memory_order_release);
                    }
                }
            }
            atomic_store_explicit(&c->producer_done, 1, memory_order_release);
        }

        for (;;) {
            int ch = atomic_load_explicit(&c->ready_head, memory_order_relaxed);
            int ct = atomic_load_explicit(&c->ready_tail, memory_order_acquire);
            if (ch < ct) {
                if (atomic_compare_exchange_weak_explicit(&c->ready_head, &ch, ch + 1,
                                                          memory_order_acq_rel, memory_order_relaxed)) {
                    if (!mid || !km_lm_consume_cpu_exp(c, c->ready_q[ch], mid, rot))
                        atomic_store_explicit(&c->cpu_failed, 1, memory_order_relaxed);
                    atomic_fetch_add_explicit(&c->cpu_done_cnt, 1, memory_order_release);
                }
                continue;
            }
            if (atomic_load_explicit(&c->producer_done, memory_order_acquire)) {
                if (atomic_load_explicit(&c->ready_head, memory_order_relaxed) >=
                    atomic_load_explicit(&c->ready_tail, memory_order_acquire))
                    break;
            }
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }
    }
    free(rot);
    free(mid);
}

typedef struct {
    const uint8_t *tok_npicks;
    const int32_t *tok_pick_pidx;
    const float   *tok_pick_w;
    const float   *lm_pairs_out;
    float         *lat_sum_all;
    int            exp_in;
} km_lm_red_ctx;

static void km_lm_reduce_worker(void *arg, int t0, int t1) {
    const km_lm_red_ctx *c = (const km_lm_red_ctx *)arg;
    int ein = c->exp_in;
    for (int t = t0; t < t1; t++) {
        float *dst = c->lat_sum_all + (size_t)t * (size_t)ein;
        memset(dst, 0, (size_t)ein * sizeof(float));
        int np = (int)c->tok_npicks[t];
        for (int pk = 0; pk < np; pk++) {
            int32_t pidx = c->tok_pick_pidx[(size_t)t * 16u + (size_t)pk];
            if (pidx < 0) continue;
            float wt = c->tok_pick_w[(size_t)t * 16u + (size_t)pk];
            const float *src = c->lm_pairs_out + (size_t)pidx * (size_t)ein;
            for (int r = 0; r < ein; r++) dst[r] += wt * src[r];
        }
    }
}

static bool km_forward_layer_major(model_t *m, km_rt *rt, const int32_t *tokens, int N,
                                   int pos, bool want_logits, bool keep_all, int batch_off) {
    const kimi_shape *s = &rt->s;
    int D = s->n_embd;
    int E = s->n_expert;
    int K = s->n_expert_used;
    int exp_in = s->moe_latent > 0 ? s->moe_latent : D;
    int max_blk = s->n_attn_res_blocks > 0 ? s->n_attn_res_blocks : 1;

    size_t kda_floats = (size_t)N * (size_t)(6 * s->kda_heads * s->kda_head_dim + s->kda_gate_rank + s->kda_heads + 64);
    size_t dsa_floats = (size_t)N * (size_t)(2 * s->q_lora_rank + (s->kv_lora_rank + s->qk_rope_dim) + s->kv_lora_rank +
                                             s->n_head * (s->qk_nope_dim + s->qk_rope_dim) +
                                             2 * s->n_head * s->v_head_dim +
                                             (s->idx_heads > 0 ? (s->idx_heads * s->idx_dim + 2 * s->idx_dim + s->idx_heads) : 4) + 64);
    size_t ffn_floats = (size_t)N * (size_t)((2 * s->n_ff_dense > (2 * s->n_ff_shexp + exp_in + s->n_expert)
                                              ? (2 * s->n_ff_dense)
                                              : (2 * s->n_ff_shexp + exp_in + s->n_expert)) + 64);
    size_t mix_floats = kda_floats;
    if (dsa_floats > mix_floats) mix_floats = dsa_floats;
    if (ffn_floats > mix_floats) mix_floats = ffn_floats;
    if (mix_floats < 65536u) mix_floats = 65536u;

    float   *prefix        = (float *)calloc((size_t)N * (size_t)D, sizeof(float));
    float   *blocks        = (float *)calloc((size_t)N * (size_t)max_blk * (size_t)D, sizeof(float));
    float   *h_mix         = (float *)calloc((size_t)N * (size_t)D, sizeof(float));
    float   *x_norm        = (float *)calloc((size_t)N * (size_t)D, sizeof(float));
    float   *sub_out       = (float *)calloc((size_t)N * (size_t)D, sizeof(float));
    float   *z_lat_all     = (float *)calloc((size_t)N * (size_t)exp_in, sizeof(float));
    float   *lat_sum_all   = (float *)calloc((size_t)N * (size_t)exp_in, sizeof(float));
    float   *mix_buf       = (float *)calloc(mix_floats, sizeof(float));
    uint8_t *tok_npicks    = (uint8_t *)calloc((size_t)N, sizeof(uint8_t));
    int16_t *tok_pick_slot = (int16_t *)malloc((size_t)N * 16u * sizeof(int16_t));
    int32_t *tok_pick_pidx = (int32_t *)malloc((size_t)N * 16u * sizeof(int32_t));
    float   *tok_pick_w    = (float *)malloc((size_t)N * 16u * sizeof(float));
    int     *flat_tok      = (int *)malloc((size_t)N * 16u * sizeof(int));
    km_lm_exp    *lm_exps       = (km_lm_exp *)malloc(2u * (size_t)KIMI_MAX_EXPERTS * sizeof(km_lm_exp));
    km_miss_plan *lm_misses     = (km_miss_plan *)malloc(2u * (size_t)KIMI_MAX_EXPERTS * sizeof(km_miss_plan));
    km_lm_gpu_pend *lm_gpu_pend = (km_lm_gpu_pend *)malloc(2u * (size_t)KIMI_MAX_EXPERTS * sizeof(km_lm_gpu_pend));
    float   *lm_pairs_out  = NULL;
    size_t   lm_pairs_cap  = 0;

    if (!prefix || !blocks || !h_mix || !x_norm || !sub_out || !z_lat_all ||
        !lat_sum_all || !mix_buf || !tok_npicks || !tok_pick_slot || !tok_pick_pidx ||
        !tok_pick_w || !flat_tok || !lm_exps || !lm_misses || !lm_gpu_pend) {
        free(lm_gpu_pend); free(lm_misses); free(lm_exps);
        free(prefix); free(blocks); free(h_mix); free(x_norm); free(sub_out);
        free(z_lat_all); free(lat_sum_all); free(mix_buf); free(tok_npicks); free(tok_pick_slot);
        free(tok_pick_pidx); free(tok_pick_w); free(flat_tok);
        return false;
    }

    // 1. Embed all N prompt tokens
    size_t emb_rb = ggml_row_size(rt->tok_embd.type, (int64_t)D);
    for (int t = 0; t < N; t++) {
        const float *mm_e = runner_mm_emb_at(m->mm_turn, pos + t);
        if (mm_e) {
            memcpy(prefix + (size_t)t * (size_t)D, mm_e, (size_t)D * sizeof(float));
        } else {
            int32_t tok = tokens[t];
            if (tok < 0 || tok >= s->n_vocab) tok = 0;
            dequant_row(rt->tok_embd.type, rt->tok_embd.host + (size_t)tok * emb_rb,
                        prefix + (size_t)t * (size_t)D, D);
        }
    }

    int num_res_blocks = 0;
    bool ok = true;

    for (int l = 0; ok && l < s->n_layers; l++) {
        km_layer *ly = &rt->layers[l];

        // Pre-attention AttnRes + RMSNorm across all N tokens
        if (s->attn_res_block_size > 0) {
            bool is_blk_boundary = ((l % s->attn_res_block_size) == 0);
            for (int off = 0; off < N; off += 16) {
                int c = (N - off) < 16 ? (N - off) : 16;
                float *pr_c = prefix + (size_t)off * (size_t)D;
                float *bl_c = blocks + (size_t)off * (size_t)max_blk * (size_t)D;
                float *hm_c = h_mix  + (size_t)off * (size_t)D;
                float *xn_c = x_norm + (size_t)off * (size_t)D;
                km_attn_res_mix_ex_cpu(pr_c, bl_c, num_res_blocks, max_blk,
                                       (const float *)ly->attn_res_norm.host, &ly->attn_res_proj,
                                       hm_c, s->rms_eps, D, c, rt->lr_attnres);
                if (is_blk_boundary) {
                    for (int t = 0; t < c; t++) {
                        memcpy(bl_c + ((size_t)t * (size_t)max_blk + (size_t)num_res_blocks) * (size_t)D,
                               pr_c + (size_t)t * (size_t)D, (size_t)D * sizeof(float));
                    }
                    memset(pr_c, 0, (size_t)c * (size_t)D * sizeof(float));
                }
                km_rmsnorm_cpu(hm_c, (const float *)ly->attn_norm.host, xn_c, s->rms_eps, D, c);
            }
            if (is_blk_boundary) num_res_blocks++;
        } else {
            km_rmsnorm_cpu(prefix, (const float *)ly->attn_norm.host, x_norm, s->rms_eps, D, N);
        }

        // Layer-wide Causal Mixer (KDA / Gated DSA): single-HtoD spine staging + once-per-layer MLA unpack
        ok = km_run_layer_mixer_batch(m, rt, l, ly, x_norm, sub_out, N, pos, mix_buf);
        if (!ok) break;
        if (rt->probe_fn) {
            int odim = 0;
            const float *oin = NULL;
            if (ly->mixer == 'K') {
                int KD = s->kda_heads * s->kda_head_dim;
                odim = KD;
                oin  = mix_buf + (size_t)N * (size_t)(5 * KD + s->kda_gate_rank + s->kda_heads);
            } else {
                int VO = s->n_head * s->v_head_dim;
                odim = VO;
                oin  = mix_buf + (size_t)N * (size_t)(2 * s->q_lora_rank +
                       s->n_head * (s->qk_nope_dim + s->qk_rope_dim) +
                       (s->kv_lora_rank + s->qk_rope_dim) + s->kv_lora_rank + VO);
            }
            kimi_layer_probe_view pv;
            memset(&pv, 0, sizeof(pv));
            pv.phase           = 0;
            pv.N               = N;
            pv.D               = D;
            pv.mixer           = ly->mixer;
            pv.ffn             = ly->ffn;
            pv.x_norm          = x_norm;
            pv.proj_out_in     = oin;
            pv.proj_out_in_dim = odim;
            rt->probe_fn(l, &pv, rt->probe_ud);
        }
        for (size_t i = 0; i < (size_t)N * (size_t)D; i++) prefix[i] += sub_out[i];

        // Post-attention AttnRes + RMSNorm
        if (s->attn_res_block_size > 0) {
            km_attn_res_mix_ex_cpu(prefix, blocks, num_res_blocks, max_blk,
                                   (const float *)ly->ffn_res_norm.host, &ly->ffn_res_proj,
                                   h_mix, s->rms_eps, D, N, rt->lr_attnres);
            km_rmsnorm_cpu(h_mix, (const float *)ly->ffn_norm.host, x_norm, s->rms_eps, D, N);
        } else {
            km_rmsnorm_cpu(prefix, (const float *)ly->ffn_norm.host, x_norm, s->rms_eps, D, N);
        }

        // FFN / Layer-Major LatentMoE
        if (ly->ffn == 'D') {
            float *fg = mix_buf;
            float *fu = mix_buf + (size_t)N * (size_t)s->n_ff_dense;
            ok = km_matvec_batch(m, rt, &ly->ffn_gate, x_norm, fg, D, s->n_ff_dense, N, 0.0f, l, LW_GATE) &&
                 km_matvec_batch(m, rt, &ly->ffn_up,   x_norm, fu, D, s->n_ff_dense, N, 0.0f, l, LW_UP);
            if (ok) {
                size_t tot_ff = (size_t)N * (size_t)s->n_ff_dense;
                for (size_t i = 0; i < tot_ff; i++)
                    fg[i] = km_situ_elem(fg[i], fu[i], s->situ_beta, s->situ_linear_beta, NULL, NULL);
                if (rt->probe_fn) {
                    kimi_layer_probe_view pv;
                    memset(&pv, 0, sizeof(pv));
                    pv.phase           = 1;
                    pv.N               = N;
                    pv.D               = D;
                    pv.mixer           = ly->mixer;
                    pv.ffn             = ly->ffn;
                    pv.x_norm          = x_norm;
                    pv.proj_out_in     = fg;
                    pv.proj_out_in_dim = s->n_ff_dense;
                    rt->probe_fn(l, &pv, rt->probe_ud);
                }
                ok = km_matvec_batch(m, rt, &ly->ffn_down, fg, sub_out, s->n_ff_dense, D, N, 0.0f, l, LW_DOWN);
            }
        } else {
            uint16_t inv_perm[KIMI_MAX_EXPERTS];
            const uint16_t *pl = &s->perm[l * E];
            for (int slot = 0; slot < E; slot++) inv_perm[pl[slot]] = (uint16_t)slot;
            const float *bias = (const float *)ly->exp_probs_b.host;
            int file_hot = (int)s->file_hot[l];
            int slot_cnt[2 * KIMI_MAX_EXPERTS];
            memset(slot_cnt, 0, sizeof(slot_cnt));
            memset(tok_npicks, 0, (size_t)N * sizeof(uint8_t));

            // Route all N tokens across layer l in a single batch projection!
            float *gate_logits_all = mix_buf;
            if (!km_matvec_batch(m, rt, &ly->ffn_gate_inp, x_norm, gate_logits_all, D, E, N, 0.0f, -1, -1)) {
                ok = false; break;
            }
            if (s->moe_latent > 0) {
                if (!km_matvec_batch(m, rt, &ly->ffn_latent_down, x_norm, z_lat_all, D, exp_in, N, 0.0f, -1, -1)) {
                    ok = false; break;
                }
            } else {
                memcpy(z_lat_all, x_norm, (size_t)N * (size_t)D * sizeof(float));
            }

            for (int t = 0; t < N; t++) {
                const float *gl = gate_logits_all + (size_t)t * (size_t)E;
                    int   top_e[64];
                    float top_sel[64];
                    float top_raw[64];
                    int kk = K <= 64 ? K : 64;
                    for (int i = 0; i < kk; i++) { top_e[i] = -1; top_sel[i] = -1e30f; top_raw[i] = 0.0f; }

                    for (int e = 0; e < E; e++) {
                        float raw_p = km_sigmoid(gl[e]);
                        float sel_p = raw_p + bias[e];
                        if (rt->psr_tau > 0.0f) {
                            int slot_e = (int)inv_perm[e];
                            if (slot_e < file_hot || km_psr_contains(rt, ly->moe_idx, slot_e - file_hot))
                                sel_p += rt->psr_tau;
                        }
                        if (sel_p > top_sel[kk - 1]) {
                            int p_i = kk - 1;
                            while (p_i > 0 && sel_p > top_sel[p_i - 1]) {
                                top_sel[p_i] = top_sel[p_i - 1];
                                top_raw[p_i] = top_raw[p_i - 1];
                                top_e[p_i]   = top_e[p_i - 1];
                                p_i--;
                            }
                            top_sel[p_i] = sel_p;
                            top_raw[p_i] = raw_p;
                            top_e[p_i]   = e;
                        }
                    }

                    float w_norm = 1.0f;
                    if (s->expert_weights_norm) {
                        float sum_raw = 0.0f;
                        for (int i = 0; i < kk; i++) sum_raw += top_raw[i];
                        if (sum_raw > 1e-20f) w_norm = 1.0f / sum_raw;
                    }
                    float weights[64];
                    for (int i = 0; i < kk; i++) weights[i] = top_raw[i] * w_norm * s->routed_scale;

                    for (int i = 1; i < kk; i++) {
                        float kw = weights[i];
                        int ke = top_e[i];
                        int j = i - 1;
                        while (j >= 0 && weights[j] < kw) {
                            weights[j + 1] = weights[j];
                            top_e[j + 1]   = top_e[j];
                            j--;
                        }
                        weights[j + 1] = kw;
                        top_e[j + 1]   = ke;
                    }

                    float prefix_mass = 0.0f;
                    float *lm_freq_m = (rt->lru_freq && ly->moe_idx >= 0)
                                     ? &rt->lru_freq[(size_t)ly->moe_idx * KIMI_MAX_EXPERTS] : NULL;
                    for (int i = 0; i < kk && tok_npicks[t] < 16u; i++) {
                        int orig_e = top_e[i];
                        if (orig_e < 0) continue;
                        float wi = weights[i];
                        prefix_mass += wi;
                        int slot = (int)inv_perm[orig_e];
                        bool is_hot = slot < file_hot;
                        int cold_idx = slot - file_hot;
                        bool was_in_psr = !is_hot && cold_idx >= 0 && km_psr_contains(rt, ly->moe_idx, cold_idx);
                        if (rt->ced_theta > 0.0f && i > 0 && !is_hot && !was_in_psr) {
                            float share = prefix_mass > 1e-20f ? (wi / prefix_mass) : 0.0f;
                            if (share < rt->ced_theta) {
                                rt->stats.ced_deferred_slots++;
                                continue;
                            }
                        }
                        uint32_t apro_p0_len = 0u;
                        bool tok_p0 = !is_hot && km_apro_want_plane0(rt, s, ly, l, cold_idx, was_in_psr, wi, &apro_p0_len);
                        if (!is_hot && lm_freq_m && cold_idx >= 0 && cold_idx < KIMI_MAX_EXPERTS)
                            lm_freq_m[cold_idx] += 10.0f * wi;
                        if (!is_hot && cold_idx >= 0)
                            km_psr_touch(rt, ly->moe_idx, cold_idx);
                        int ukey = (slot << 1) | (tok_p0 ? 1 : 0);
                        uint8_t pk = tok_npicks[t]++;
                        tok_pick_slot[(size_t)t * 16u + (size_t)pk] = (int16_t)ukey;
                        tok_pick_pidx[(size_t)t * 16u + (size_t)pk] = -1;
                        tok_pick_w[(size_t)t * 16u + (size_t)pk]    = wi;
                        slot_cnt[ukey]++;
                    }
            }
            if (!ok) break;

            // Build CSR active expert table across all N tokens (keyed by (slot, apro_p0))
            int slot_to_ai[2 * KIMI_MAX_EXPERTS];
            int slot_cur[2 * KIMI_MAX_EXPERTS];
            int n_act = 0;
            int total_pairs = 0;
            for (int ukey = 0; ukey < 2 * E; ukey++) {
                if (slot_cnt[ukey] <= 0) {
                    slot_to_ai[ukey] = -1;
                    continue;
                }
                int slot = ukey >> 1;
                bool is_p0 = (ukey & 1) != 0;
                int ai = n_act++;
                slot_to_ai[ukey] = ai;
                memset(&lm_exps[ai], 0, sizeof(km_lm_exp));
                lm_exps[ai].slot         = slot;
                lm_exps[ai].is_hot       = slot < file_hot;
                lm_exps[ai].apro_p0_only = is_p0;
                lm_exps[ai].cold_idx     = slot - file_hot;
                lm_exps[ai].unpack_slot  = -1;
                lm_exps[ai].qtype        = lm_exps[ai].is_hot ? (int)s->hot_exp_type[l] : (int)s->cold_exp_type[l];
                lm_exps[ai].n_uses       = slot_cnt[ukey];
                lm_exps[ai].pair_off     = total_pairs;
                slot_cur[ukey]           = total_pairs;
                total_pairs             += slot_cnt[ukey];
            }

            for (int t = 0; t < N; t++) {
                int np = (int)tok_npicks[t];
                for (int pk = 0; pk < np; pk++) {
                    int ukey = (int)tok_pick_slot[(size_t)t * 16u + (size_t)pk];
                    int pidx = slot_cur[ukey]++;
                    flat_tok[pidx] = t;
                    tok_pick_pidx[(size_t)t * 16u + (size_t)pk] = pidx;
                }
            }

            if ((size_t)total_pairs > lm_pairs_cap) {
                size_t new_cap = (size_t)total_pairs;
                float *nb = (float *)realloc(lm_pairs_out, new_cap * (size_t)exp_in * sizeof(float));
                if (!nb) { ok = false; break; }
                lm_pairs_out = nb;
                lm_pairs_cap = new_cap;
            }

            uint32_t gpu_thr = (rt->on_cuda && rt->pcie_frac > 0.0f)
                             ? (uint32_t)roundf(rt->pcie_frac * 1024.0f) : 0u;
            int n_gpu_exp = 0, n_cpu_exp = 0;
            km_miss_plan *misses = lm_misses;
            bool miss_ok[2 * KIMI_MAX_EXPERTS];
            memset(miss_ok, 0, sizeof(miss_ok));
            int n_miss = 0;
            int n_unpack_used = 0;
            size_t raw_cold_tot = (size_t)(s->cold_w1_bytes + s->cold_w3_bytes + s->cold_w2_bytes);
            kimi_uring *layer_ur = (rt->urings && ly->cold_part_idx < rt->n_urings)
                                 ? rt->urings[ly->cold_part_idx] : rt->uring;
            int init_cpu_q[2 * KIMI_MAX_EXPERTS];
            int n_init_cpu = 0;

            for (int ai = 0; ai < n_act; ai++) {
                km_lm_exp *ae = &lm_exps[ai];
                bool hot_on_dev = ae->is_hot && ly->exps_gate_up_hot.dev != 0 && ly->exps_down_hot.dev != 0;
                uint32_t h10 = (uint32_t)((((uint64_t)(uint32_t)ae->slot + 1ULL) * 2654435761ULL >> 22) & 1023ULL);
                // Batch-aware FreeToken split: heavy-hitter experts (nu >= 12) + q* of tail run on sm_120 GPU,
                // while 23 AVX-512 CPU threads consume the remaining 1..11-use experts in parallel with NVMe + GPU!
                int ring_cap_g = rt->gpu_pair_ring_cap > 0 ? rt->gpu_pair_ring_cap : 2048;
                int zg_cap_g   = rt->gpu_zgath_cap > 0 ? rt->gpu_zgath_cap : 2048;
                bool high_reuse_gpu = (N >= 64) && (ae->n_uses >= 12);
                ae->run_on_gpu = rt->on_cuda && (ae->n_uses <= zg_cap_g) && (ae->n_uses <= ring_cap_g) &&
                                 (hot_on_dev || high_reuse_gpu || rt->pcie_frac >= 1.0f || h10 < gpu_thr);
                if (ae->run_on_gpu) n_gpu_exp++;
                else n_cpu_exp++;

                if (ae->is_hot) {
                    rt->stats.hot_vram_hits++;
                    size_t w1_b = ggml_row_size(ae->qtype, (int64_t)exp_in) * (size_t)s->n_ff_exp;
                    size_t gu_slice = 2u * w1_b;
                    size_t dn_slice = ggml_row_size(ae->qtype, (int64_t)s->n_ff_exp) * (size_t)exp_in;
                    const uint8_t *gu_base = ly->exps_gate_up_hot.host + (size_t)ae->slot * gu_slice;
                    ae->w1_ptr = gu_base;
                    ae->w3_ptr = gu_base + w1_b;
                    ae->w2_ptr = ly->exps_down_hot.host + (size_t)ae->slot * dn_slice;
                    if (!ae->run_on_gpu) init_cpu_q[n_init_cpu++] = ai;
                } else {
                    int lru_s = km_lru_lookup(rt, ly->moe_idx, ae->cold_idx);
                    if (lru_s >= 0 && ly->moe_idx >= 0) {
                        rt->stats.ddr5_lru_hits++;
                        const uint8_t *rec = rt->lru_arena +
                            ((size_t)rt->lru_layer_off[ly->moe_idx] + (size_t)lru_s) *
                            (size_t)s->cold_bundle_stride;
                        ae->w1_ptr = rec;
                        ae->w3_ptr = rec + s->cold_w1_bytes;
                        ae->w2_ptr = rec + s->cold_w1_bytes + s->cold_w3_bytes;
                        ae->lru_mask_p0 = ae->apro_p0_only;
                        if (ae->lru_mask_p0 && !ae->run_on_gpu && rt->rans_unpack_buf &&
                            n_unpack_used < rt->uring_ring_cap)
                            ae->unpack_slot = n_unpack_used++;
                        if (!ae->run_on_gpu) init_cpu_q[n_init_cpu++] = ai;
                    } else if (layer_ur && rt->uring_stage_buf) {
                        uint64_t rel_off = 0ULL;
                        uint32_t req_len = 0u;
                        km_cold_capsule_loc(s, l, ae->cold_idx, &rel_off, &req_len);
                        if (ae->apro_p0_only && ly->exps_cold_bundle.host) {
                            km_rans_hdr rh;
                            memcpy(&rh, ly->exps_cold_bundle.host + rel_off, 32u);
                            if (rh.magic == KM_RANS_MAGIC_COMP && rh.plane_mode == 2u && rh.plane1_off > 32u) {
                                uint32_t p0_4k = (rh.plane1_off + 4095u) & ~4095u;
                                if (p0_4k > 0u && p0_4k <= req_len) req_len = p0_4k;
                            }
                        }
                        misses[n_miss].ui              = ai;
                        misses[n_miss].offset          = ly->cold_file_abs_off + rel_off;
                        misses[n_miss].len             = req_len;
                        misses[n_miss].direct_lru_slot = -1;
                        n_miss++;
                    } else {
                        uint64_t rel_off = 0ULL;
                        uint32_t req_len = 0u;
                        km_cold_capsule_loc(s, l, ae->cold_idx, &rel_off, &req_len);
                        const uint8_t *rec = ly->exps_cold_bundle.host + rel_off;
                        if (s->cold_rans) {
                            ae->is_rans_pkt  = true;
                            ae->rans_pkt_ptr = rec;
                            ae->rans_pkt_cap = req_len;
                            if (!ae->run_on_gpu && rt->rans_unpack_buf && n_unpack_used < rt->uring_ring_cap)
                                ae->unpack_slot = n_unpack_used++;
                        } else {
                            ae->w1_ptr = rec;
                            ae->w3_ptr = rec + s->cold_w1_bytes;
                            ae->w2_ptr = rec + s->cold_w1_bytes + s->cold_w3_bytes;
                        }
                        if (!ae->run_on_gpu) init_cpu_q[n_init_cpu++] = ai;
                    }
                }
            }

            rt->stats.ddr5_gpu_split += (uint64_t)n_gpu_exp;
            rt->stats.ddr5_cpu_split += (uint64_t)n_cpu_exp;

            int gpu_ord = 0, gpu_cursor = 0, n_gpu_pend = 0;
            bool gpu_ok = rt->on_cuda && (km_test_gpu_fail_at != 0);
            km_lm_gpu_pend *gpu_pend = lm_gpu_pend;
            int nth = m->tp ? tpool_size(m->tp) : 1;
            if (nth < 1) nth = 1;

            km_lm_overlap_ctx lctx;
            memset(&lctx, 0, sizeof(lctx));
            lctx.rt                = rt;
            lctx.ly                = ly;
            lctx.layer_idx         = l;
            lctx.exps              = lm_exps;
            lctx.n_act             = n_act;
            lctx.flat_tok          = flat_tok;
            lctx.z_lat_all         = z_lat_all;
            lctx.lm_pairs_out      = lm_pairs_out;
            lctx.exp_in            = exp_in;
            lctx.n_ff_exp          = s->n_ff_exp;
            lctx.situ_beta         = s->situ_beta;
            lctx.situ_lin_beta     = s->situ_linear_beta;
            lctx.raw_cold_tot      = raw_cold_tot;
            lctx.layer_ur          = layer_ur;
            lctx.misses            = misses;
            lctx.n_miss            = n_miss;
            lctx.miss_ok           = miss_ok;
            lctx.n_unpack_used_ptr = &n_unpack_used;
            lctx.gpu_ord_ptr       = &gpu_ord;
            lctx.gpu_cursor_ptr    = &gpu_cursor;
            lctx.gpu_pend          = gpu_pend;
            lctx.n_gpu_pend_ptr    = &n_gpu_pend;
            lctx.gpu_ok_ptr        = &gpu_ok;
            for (int i = 0; i < n_init_cpu; i++) lctx.ready_q[i] = init_cpu_q[i];
            atomic_init(&lctx.ready_head, 0);
            atomic_init(&lctx.ready_tail, n_init_cpu);
            atomic_init(&lctx.cpu_done_cnt, 0);
            atomic_init(&lctx.producer_done, 0);
            atomic_init(&lctx.cpu_failed, 0);

            if (m->tp && nth > 1)
                tpool_run(m->tp, km_lm_overlap_worker, &lctx, nth);
            else
                km_lm_overlap_worker(&lctx, 0, 1);

            if (atomic_load_explicit(&lctx.cpu_failed, memory_order_relaxed)) {
                if (rt->on_cuda) {
                    (void)gpu_kimi_sync(rt->gpu);
                    rt->rans_err_armed = false;
                }
                ok = false; break;
            }
            if (gpu_ok && gpu_cursor > 0) {
                if (!km_lm_flush_gpu_ring(&lctx)) gpu_ok = false;
            } else if (gpu_ok && rt->rans_err_armed) {
                if (!km_gpu_verify_rans_err(rt)) gpu_ok = false;
            }
            if (rt->on_cuda && !gpu_ok) {
                (void)gpu_kimi_sync(rt->gpu);
                rt->rans_err_armed = false;
                const char *fb = getenv("RUNNER_GPU_FALLBACK");
                if (fb && !strcmp(fb, "fail")) {
                    fprintf(stderr, "error: kimi CUDA layer-major evaluation failed (RUNNER_GPU_FALLBACK=fail)\n");
                    exit(3);
                }
                int max_c_fb = (exp_in > s->n_ff_exp) ? exp_in : s->n_ff_exp;
                float *mid_fb = (float *)malloc((size_t)VEC_DOT_MULTI_MAX * (size_t)s->n_ff_exp * sizeof(float));
                float *rot_fb = (float *)malloc((size_t)VEC_DOT_MULTI_MAX * (size_t)max_c_fb * sizeof(float));
                if (!mid_fb) {
                    free(rot_fb);
                    ok = false; break;
                }
                for (int ai = 0; ai < n_act; ai++) {
                    km_lm_exp *ae = &lm_exps[ai];
                    if (ae->async_deferred || ae->cpu_done) continue;
                    ae->ran_on_gpu = false;
                    if (!ae->is_hot) {
                        uint64_t rel_off = 0ULL;
                        uint32_t req_len = 0u;
                        km_cold_capsule_loc(s, l, ae->cold_idx, &rel_off, &req_len);
                        const uint8_t *rec = ly->exps_cold_bundle.host
                                           ? (ly->exps_cold_bundle.host + rel_off) : NULL;
                        if (!rec) { ok = false; break; }
                        if (s->cold_rans) {
                            ae->is_rans_pkt  = true;
                            ae->rans_pkt_ptr = rec;
                            ae->rans_pkt_cap = req_len;
                            ae->unpack_slot  = -1;
                            ae->w1_ptr = ae->w3_ptr = ae->w2_ptr = NULL;
                        } else {
                            ae->is_rans_pkt = false;
                            ae->w1_ptr = rec;
                            ae->w3_ptr = rec + s->cold_w1_bytes;
                            ae->w2_ptr = rec + s->cold_w1_bytes + s->cold_w3_bytes;
                        }
                    }
                    if (!km_lm_consume_cpu_exp(&lctx, ai, mid_fb, rot_fb)) { ok = false; break; }
                }
                free(rot_fb);
                free(mid_fb);
                if (!ok) break;
            }

            // Mask out async_deferred pairs if async_io was active
            if (rt->async_io) {
                for (int t = 0; t < N; t++) {
                    int np = (int)tok_npicks[t];
                    for (int pk = 0; pk < np; pk++) {
                        int ukey = (int)tok_pick_slot[(size_t)t * 16u + (size_t)pk];
                        int ai = (ukey >= 0 && ukey < 2 * E) ? slot_to_ai[ukey] : -1;
                        if (ai >= 0 && lm_exps[ai].async_deferred)
                            tok_pick_pidx[(size_t)t * 16u + (size_t)pk] = -1;
                    }
                }
            }

            // Parallel canonical 0-ULP per-token reduction!
            km_lm_red_ctx rctx = {
                .tok_npicks = tok_npicks, .tok_pick_pidx = tok_pick_pidx,
                .tok_pick_w = tok_pick_w, .lm_pairs_out = lm_pairs_out,
                .lat_sum_all = lat_sum_all, .exp_in = exp_in
            };
            if (m->tp && N > 16)
                tpool_run(m->tp, km_lm_reduce_worker, &rctx, N);
            else
                km_lm_reduce_worker(&rctx, 0, N);

            // Populate up to lru_layer_cap[moe_idx] highest-frequency surviving experts from the last wave!
            int lru_cap = (ly->moe_idx >= 0) ? rt->lru_layer_cap[ly->moe_idx] : 0;
            int ring_cap = rt->uring_ring_cap > 0 ? rt->uring_ring_cap : 128;
            if (lru_cap > 0 && n_miss > 0 && !rt->async_io && (!rt->on_cuda || gpu_ok)) {
                int last_w0 = ((n_miss - 1) / ring_cap) * ring_cap;
                int lru_off_lm = rt->lru_layer_off[ly->moe_idx];
                for (int k = last_w0; k < n_miss; k++) {
                    if (!miss_ok[k]) continue;
                    int ai = misses[k].ui;
                    if (lm_exps[ai].apro_p0_only) continue;
                    if (lm_exps[ai].w1_ptr) {
                        uint8_t *cached = km_lru_insert(rt, ly->moe_idx, lm_exps[ai].cold_idx);
                        if (cached) memcpy(cached, lm_exps[ai].w1_ptr, raw_cold_tot);
                    } else if (s->cold_rans && lm_exps[ai].ran_on_gpu && lm_exps[ai].rans_pkt_ptr &&
                               lm_exps[ai].rans_pkt_cap > 0u &&
                               km_lru_find_readonly(rt, ly->moe_idx, lm_exps[ai].cold_idx) < 0) {
                        int victim = km_cache_pick_victim(rt, ly->moe_idx, lm_exps[ai].cold_idx, NULL);
                        if (victim >= 0) {
                            km_lru_meta *ml = &rt->lru_meta[lru_off_lm];
                            uint8_t *dst_c = rt->lru_arena +
                                             ((size_t)lru_off_lm + (size_t)victim) *
                                             (size_t)s->cold_bundle_stride;
                            ml[victim].cold_idx = -1;
                            if (km_rans_decode_capsule_cpu_ex(lm_exps[ai].rans_pkt_ptr,
                                                              (size_t)lm_exps[ai].rans_pkt_cap,
                                                              raw_cold_tot, false, dst_c, m->tp)) {
                                ml[victim].cold_idx   = lm_exps[ai].cold_idx;
                                ml[victim].last_stamp = ++rt->lru_clock;
                            }
                        }
                    }
                }
            }

            // Routed norm + latent_up + Shared Experts across all N tokens via Single-HtoD km_matvec_batch!
            {
                float *zl_all = mix_buf;
                float *sg_all = mix_buf + (size_t)N * (size_t)exp_in;
                float *su_all = sg_all  + (size_t)N * (size_t)s->n_ff_shexp;
                if (s->moe_latent > 0) {
                    const float *lu_in = lat_sum_all;
                    if (s->latent_use_norm) {
                        km_rmsnorm_cpu(lat_sum_all, (const float *)ly->ffn_latent_norm.host,
                                       zl_all, s->rms_eps, exp_in, N);
                        lu_in = zl_all;
                    }
                    if (!km_matvec_batch(m, rt, &ly->ffn_latent_up, lu_in, sub_out, exp_in, D, N, 0.0f, -1, -1))
                        ok = false;
                } else {
                    memcpy(sub_out, lat_sum_all, (size_t)N * (size_t)D * sizeof(float));
                }

                if (ok && s->n_ff_shexp > 0) {
                    if ((ly->ffn_gate_shexp.dev == 0 || ly->ffn_up_shexp.dev == 0 || ly->ffn_down_shexp.dev == 0) &&
                        km_try_shexp_svdp_cpu(m, rt, ly, x_norm, sub_out, N)) {
                        // Sparse SVDP Shared-Expert path succeeded on DDR5!
                    } else if (!km_matvec_batch(m, rt, &ly->ffn_gate_shexp, x_norm, sg_all, D, s->n_ff_shexp, N, 0.0f, l, LW_GATE) ||
                               !km_matvec_batch(m, rt, &ly->ffn_up_shexp,   x_norm, su_all, D, s->n_ff_shexp, N, 0.0f, l, LW_UP)) {
                        ok = false;
                    } else {
                        size_t tot_sh = (size_t)N * (size_t)s->n_ff_shexp;
                        for (size_t i = 0; i < tot_sh; i++)
                            sg_all[i] = km_situ_elem(sg_all[i], su_all[i], s->situ_beta, s->situ_linear_beta, NULL, NULL);
                        if (!km_matvec_batch(m, rt, &ly->ffn_down_shexp, sg_all, sub_out, s->n_ff_shexp, D, N, 1.0f, l, LW_DOWN))
                            ok = false;
                    }
                }
                if (ok && rt->probe_fn) {
                    // Ensure sg_all holds dense post-SiTU shared-expert hidden state even if SVDP was active
                    if (s->n_ff_shexp > 0 && ly->shexp_svdp_r > 0 &&
                        (ly->ffn_gate_shexp.dev == 0 || ly->ffn_up_shexp.dev == 0 || ly->ffn_down_shexp.dev == 0)) {
                        if (!km_matvec_batch(m, rt, &ly->ffn_gate_shexp, x_norm, sg_all, D, s->n_ff_shexp, N, 0.0f, l, LW_GATE) ||
                            !km_matvec_batch(m, rt, &ly->ffn_up_shexp,   x_norm, su_all, D, s->n_ff_shexp, N, 0.0f, l, LW_UP)) {
                            ok = false;
                        } else {
                            size_t tot_sh = (size_t)N * (size_t)s->n_ff_shexp;
                            for (size_t i = 0; i < tot_sh; i++)
                                sg_all[i] = km_situ_elem(sg_all[i], su_all[i], s->situ_beta, s->situ_linear_beta, NULL, NULL);
                        }
                    }
                    if (ok) {
                        kimi_layer_probe_view pv;
                        memset(&pv, 0, sizeof(pv));
                        pv.phase           = 1;
                        pv.N               = N;
                        pv.D               = D;
                        pv.mixer           = ly->mixer;
                        pv.ffn             = ly->ffn;
                        pv.x_norm          = x_norm;
                        pv.proj_out_in     = (s->n_ff_shexp > 0) ? sg_all : NULL;
                        pv.proj_out_in_dim = s->n_ff_shexp;
                        pv.n_expert        = E;
                        pv.exp_in          = exp_in;
                        pv.file_hot        = file_hot;
                        pv.perm_l          = pl;
                        pv.z_lat_all       = z_lat_all;
                        pv.lat_sum_all     = lat_sum_all;
                        pv.tok_npicks      = tok_npicks;
                        pv.tok_pick_slot   = tok_pick_slot;
                        pv.tok_pick_pidx   = tok_pick_pidx;
                        pv.tok_pick_w      = tok_pick_w;
                        pv.lm_pairs_out    = lm_pairs_out;
                        pv.total_pairs     = total_pairs;
                        rt->probe_fn(l, &pv, rt->probe_ud);
                    }
                }
            }
        }
        if (!ok) break;

        for (size_t i = 0; i < (size_t)N * (size_t)D; i++) prefix[i] += sub_out[i];

        if (rt->dspark_bound) {
            for (int a = 0; a < s->n_dspark_aux; a++) {
                if (s->dspark_aux_layers[a] == l) {
                    for (int t = 0; t < N; t++) {
                        int dst_row = batch_off + t;
                        if (dst_row < 0 || dst_row >= rt->max_batch) continue;
                        float *dst_a = rt->dsp_aux_ring +
                            ((size_t)dst_row * (size_t)s->n_dspark_aux + (size_t)a) * (size_t)D;
                        memcpy(dst_a, prefix + (size_t)t * (size_t)D, (size_t)D * sizeof(float));
                    }
                }
            }
        }
    }

    if (ok && want_logits) {
        if (keep_all) {
            if (!km_ensure_logits_rows(rt, batch_off + N)) ok = false;
            for (int off = 0; ok && off < N; off += 16) {
                int c = (N - off) < 16 ? (N - off) : 16;
                float *pr_c = prefix + (size_t)off * (size_t)D;
                float *bl_c = blocks + (size_t)off * (size_t)max_blk * (size_t)D;
                float *hm_c = h_mix  + (size_t)off * (size_t)D;
                float *xn_c = x_norm + (size_t)off * (size_t)D;
                if (s->attn_res_block_size > 0) {
                    km_attn_res_mix_ex_cpu(pr_c, bl_c, num_res_blocks, max_blk,
                                           (const float *)rt->out_attn_res_norm.host, &rt->out_attn_res_proj,
                                           hm_c, s->rms_eps, D, c, rt->lr_attnres);
                    km_rmsnorm_cpu(hm_c, (const float *)rt->output_norm.host, xn_c, s->rms_eps, D, c);
                } else {
                    km_rmsnorm_cpu(pr_c, (const float *)rt->output_norm.host, xn_c, s->rms_eps, D, c);
                }
                ok = km_matvec(m, rt, &rt->output, xn_c,
                               rt->logits_all + (size_t)(batch_off + off) * (size_t)s->n_vocab,
                               D, s->n_vocab, c, 0.0f, -1, -1);
            }
            if (ok) {
                memcpy(m->logits,
                       rt->logits_all + (size_t)(batch_off + N - 1) * (size_t)s->n_vocab,
                       (size_t)s->n_vocab * sizeof(float));
            }
        } else {
            int last_t = N - 1;
            float *pr_l = prefix + (size_t)last_t * (size_t)D;
            float *bl_l = blocks + (size_t)last_t * (size_t)max_blk * (size_t)D;
            if (s->attn_res_block_size > 0) {
                km_attn_res_mix_ex_cpu(pr_l, bl_l, num_res_blocks, max_blk,
                                       (const float *)rt->out_attn_res_norm.host, &rt->out_attn_res_proj,
                                       h_mix, s->rms_eps, D, 1, rt->lr_attnres);
                km_rmsnorm_cpu(h_mix, (const float *)rt->output_norm.host, x_norm, s->rms_eps, D, 1);
            } else {
                km_rmsnorm_cpu(pr_l, (const float *)rt->output_norm.host, x_norm, s->rms_eps, D, 1);
            }
            ok = km_matvec(m, rt, &rt->output, x_norm, m->logits, D, s->n_vocab, 1, 0.0f, -1, -1);
        }
    }

    free(lm_gpu_pend); free(lm_misses); free(lm_exps);
    free(lm_pairs_out); free(flat_tok); free(tok_pick_w); free(tok_pick_pidx);
    free(tok_pick_slot); free(tok_npicks); free(mix_buf); free(lat_sum_all); free(z_lat_all);
    free(sub_out); free(x_norm); free(h_mix); free(blocks); free(prefix);
    return ok;
}

float *model_kimi_forward(model_t *m, const int32_t *tokens, int n,
                          int pos, bool want_logits, bool keep_all) {
    km_rt *rt = km_of(m);
    if (!rt || n <= 0 || pos < 0 || pos + n > rt->n_ctx) {
        if (rt) rt->last_ok = false;
        return NULL;
    }
    if (pos == 0) model_kimi_recurrent_reset(m);

    if (keep_all && n > rt->max_batch) {
        rt->last_ok = false;
        return NULL;
    }

    if (m->tp) tpool_forward_begin(m->tp);
    if (rt->seqmoe_active) km_seqmoe_drain(rt, false, NULL);
    if (n > 16) {
        const int lm_tile = (rt->n_batch >= 2048)
                          ? (rt->n_batch <= 4096 ? rt->n_batch : 4096)
                          : 2048;
        for (int off = 0; off < n; off += lm_tile) {
            int c = (n - off) < lm_tile ? (n - off) : lm_tile;
            bool last_c = (off + c == n);
            bool wl = want_logits && (keep_all || last_c);
            if (!km_forward_layer_major(m, rt, tokens + off, c, pos + off, wl, keep_all, off)) {
                if (m->tp) tpool_forward_end(m->tp);
                rt->last_ok = false;
                return NULL;
            }
        }
    } else {
        const int chunk_max = 16;
        for (int off = 0; off < n; off += chunk_max) {
            int c = n - off;
            if (c > chunk_max) c = chunk_max;
            bool last_c = (off + c == n);
            bool wl = want_logits && (keep_all || last_c);
            if (!km_forward_chunk(m, rt, tokens + off, c, pos + off, wl, keep_all, false, off)) {
                if (m->tp) tpool_forward_end(m->tp);
                rt->last_ok = false;
                return NULL;
            }
        }
    }
    if (m->tp) tpool_forward_end(m->tp);
    rt->last_ok = true;
    return want_logits ? m->logits : NULL;
}

float *model_kimi_row(model_t *m, int b) {
    km_rt *rt = km_of(m);
    if (!rt || b < 0 || b >= rt->logits_cap_rows) return NULL;
    return rt->logits_all + (size_t)b * (size_t)rt->s.n_vocab;
}

// -----------------------------------------------------------------------------
// Compact 3-Slot KDA Recurrent Rollback + 0-ULP Parallel Input Replay (+3.36 GiB Freed!)
// -----------------------------------------------------------------------------
int model_kimi_rollback_max_rows(const model_t *m) {
    const km_rt *rt = km_cof(m);
    if (!rt) return 1;
    // Slot 0 = active state, Slot 1 = pre-verify snap, Slot 2 = durable prompt-cache mark,
    // plus 8-row compact 1D pre-KDA input replay buffer -> max W = 8 (1 + 7 DSpark drafts)!
    return KIMI_MAX_VERIFY_ROWS;
}

void model_kimi_recurrent_reset(model_t *m) {
    km_rt *rt = km_of(m);
    if (!rt) return;
    if (rt->seqmoe_active) km_seqmoe_drain(rt, false, NULL);
    if (rt->s.n_kda_blocks > 0) {
        memset(rt->kda_state_host, 0,
               (size_t)KIMI_SPEC_RING_SLOTS * (size_t)rt->s.n_kda_blocks *
               rt->kda_state_floats_per_layer * sizeof(float));
        memset(rt->kda_conv_host, 0,
               (size_t)KIMI_SPEC_RING_SLOTS * (size_t)rt->s.n_kda_blocks *
               rt->kda_conv_floats_per_layer * sizeof(float));
    }
    if (rt->psr_slots && rt->psr_stamps && rt->s.n_moe_blocks > 0) {
        size_t psr_n = (size_t)KIMI_SPEC_RING_SLOTS * (size_t)rt->s.n_moe_blocks * KM_PSR_MAX_SLOTS;
        for (size_t i = 0; i < psr_n; i++) rt->psr_slots[i] = -1;
        memset(rt->psr_stamps, 0, psr_n * sizeof(uint64_t));
        memset(rt->psr_clock,  0, sizeof(rt->psr_clock));
        memset(rt->psr_hits,   0, sizeof(rt->psr_hits));
        memset(rt->psr_total,  0, sizeof(rt->psr_total));
    }
    rt->kda_snap_valid = false;
    rt->kda_mark_valid = false;
    rt->kda_verify_rows = 0;
    rt->dsp_last_acc = -1;
    if (rt->dspark_bound) model_kimi_mtp_reset(m, 0);
}

static void km_copy_kda_slot(km_rt *rt, int dst_slot, int src_slot) {
    if (dst_slot == src_slot) return;
    if (rt->s.n_kda_blocks > 0) {
        size_t sb = (size_t)rt->s.n_kda_blocks * rt->kda_state_floats_per_layer * sizeof(float);
        size_t cb = (size_t)rt->s.n_kda_blocks * rt->kda_conv_floats_per_layer  * sizeof(float);
        memcpy(rt->kda_state_host + (size_t)dst_slot * (size_t)rt->s.n_kda_blocks * rt->kda_state_floats_per_layer,
               rt->kda_state_host + (size_t)src_slot * (size_t)rt->s.n_kda_blocks * rt->kda_state_floats_per_layer, sb);
        memcpy(rt->kda_conv_host  + (size_t)dst_slot * (size_t)rt->s.n_kda_blocks * rt->kda_conv_floats_per_layer,
               rt->kda_conv_host  + (size_t)src_slot * (size_t)rt->s.n_kda_blocks * rt->kda_conv_floats_per_layer, cb);
    }
    if (rt->psr_slots && rt->psr_stamps && rt->s.n_moe_blocks > 0) {
        size_t pn = (size_t)rt->s.n_moe_blocks * KM_PSR_MAX_SLOTS;
        memcpy(rt->psr_slots  + (size_t)dst_slot * pn,
               rt->psr_slots  + (size_t)src_slot * pn, pn * sizeof(int16_t));
        memcpy(rt->psr_stamps + (size_t)dst_slot * pn,
               rt->psr_stamps + (size_t)src_slot * pn, pn * sizeof(uint64_t));
        rt->psr_clock[dst_slot] = rt->psr_clock[src_slot];
        rt->psr_hits[dst_slot]  = rt->psr_hits[src_slot];
        rt->psr_total[dst_slot] = rt->psr_total[src_slot];
    }
}

bool model_kimi_recurrent_snapshot(model_t *m, int pos) {
    km_rt *rt = km_of(m);
    if (!rt) return false;
    km_copy_kda_slot(rt, 1, 0);
    rt->kda_snap_pos = pos;
    rt->kda_snap_valid = true;
    return true;
}

bool model_kimi_recurrent_restore(model_t *m, int pos) {
    km_rt *rt = km_of(m);
    if (!rt || !rt->kda_snap_valid || rt->kda_snap_pos != pos) return false;
    km_copy_kda_slot(rt, 0, 1);
    return true;
}

bool model_kimi_recurrent_restore_row(model_t *m, int r) {
    km_rt *rt = km_of(m);
    if (!rt || r < 0 || r >= rt->kda_verify_rows || r >= KIMI_MAX_VERIFY_ROWS)
        return false;
    rt->dsp_last_acc = r;
    // Fast path: if all verified rows [0 .. kda_verify_rows - 1] were accepted,
    // active Slot 0 already holds the exact 0-ULP state (0 ms, zero copies!).
    if (r == rt->kda_verify_rows - 1 || (rt->s.n_kda_blocks <= 0 && rt->s.n_moe_blocks <= 0)) {
        rt->kda_verify_rows = 0;
        return true;
    }
    if (!rt->kda_snap_valid) return false;
    if (rt->s.n_kda_blocks > 0 && !rt->kda_replay_in) return false;
    const kimi_shape *s = &rt->s;
    int T_rep = r + 1;
    int H  = s->kda_heads;
    int HD = s->kda_head_dim;
    int KD = H * HD;
    int CK = s->kda_conv_k;

    float *rep_qkv = NULL;
    if (s->n_kda_blocks > 0) {
        rep_qkv = (float *)malloc(3u * (size_t)T_rep * (size_t)KD * sizeof(float));
        if (!rep_qkv) return false;
    }

    km_copy_kda_slot(rt, 0, 1);
    if (rt->psr_replay_cidx && rt->psr_slots && rt->s.n_moe_blocks > 0) {
        for (int t = 0; t < T_rep; t++) {
            for (int mi = 0; mi < rt->s.n_moe_blocks; mi++) {
                const int16_t *pr = &rt->psr_replay_cidx[((size_t)t * (size_t)rt->s.n_moe_blocks +
                                                          (size_t)mi) * 17u];
                int cnt = (int)pr[0];
                for (int k = 1; k <= cnt && k <= 16; k++)
                    km_psr_touch(rt, mi, (int)pr[k]);
            }
        }
    }
    if (s->n_kda_blocks > 0) {
        if (m->tp) tpool_forward_begin(m->tp);
        for (int l = 0; l < s->n_layers; l++) {
            const km_layer *ly = &rt->layers[l];
            if (ly->mixer != 'K' || ly->kda_idx < 0) continue;
            int ki = ly->kda_idx;
            size_t lstride = (size_t)KIMI_MAX_VERIFY_ROWS * rt->kda_replay_stride;
            const float *rbase = rt->kda_replay_in + (size_t)ki * lstride;
            const float *qr = rbase + 0u * (size_t)KIMI_MAX_VERIFY_ROWS * (size_t)KD;
            const float *kr = rbase + 1u * (size_t)KIMI_MAX_VERIFY_ROWS * (size_t)KD;
            const float *vr = rbase + 2u * (size_t)KIMI_MAX_VERIFY_ROWS * (size_t)KD;
            const float *gr = rbase + 3u * (size_t)KIMI_MAX_VERIFY_ROWS * (size_t)KD;
            const float *br = rbase + 4u * (size_t)KIMI_MAX_VERIFY_ROWS * (size_t)KD;

            km_kda_par_ctx kctx = {
                .rt = rt, .ki = ki, .T = T_rep, .H = H, .HD = HD, .KD = KD, .CK = CK,
                .replay_state_only = true,
                .use_lb = s->kda_gate_lower_bound < 0.0f,
                .lb_val = s->kda_gate_lower_bound,
                .rms_eps = s->rms_eps,
                .q_raw = qr, .k_raw = kr, .v_raw = vr,
                .q_c   = rep_qkv,
                .k_c   = rep_qkv + (size_t)T_rep * (size_t)KD,
                .v_c   = rep_qkv + 2u * (size_t)T_rep * (size_t)KD,
                .raw_g = gr, .raw_b = br, .g_out = NULL, .o_rec = NULL,
                .wq = (const float *)ly->kda_q_conv.host,
                .wk = (const float *)ly->kda_k_conv.host,
                .wv = (const float *)ly->kda_v_conv.host,
                .dt_b  = (const float *)ly->kda_dt_bias.host,
                .a_log = (const float *)ly->kda_a_log.host,
                .on_w  = (const float *)ly->kda_o_norm.host,
                .st_layer = rt->kda_state_host + (size_t)ki * rt->kda_state_floats_per_layer,
                .cv_layer = rt->kda_conv_host  + (size_t)ki * rt->kda_conv_floats_per_layer
            };
            if (m->tp && H > 1)
                tpool_run(m->tp, km_kda_head_worker, &kctx, H);
            else
                km_kda_head_worker(&kctx, 0, H);
        }
        if (m->tp) tpool_forward_end(m->tp);
    }
    free(rep_qkv);
    rt->kda_verify_rows = 0;
    return true;
}

bool model_kimi_recurrent_mark(model_t *m, int pos, bool restore) {
    km_rt *rt = km_of(m);
    if (!rt) return false;
    const int mark_slot = KIMI_SPEC_RING_SLOTS - 1;
    if (restore) {
        if (!rt->kda_mark_valid || rt->kda_mark_pos != pos) return false;
        km_copy_kda_slot(rt, 0, mark_slot);
        return true;
    }
    m->ssm_mark_pos = pos;
    km_copy_kda_slot(rt, mark_slot, 0);
    rt->kda_mark_pos = pos;
    rt->kda_mark_valid = true;
    return true;
}

bool model_kimi_verify(model_t *m, const int32_t *tokens, int n, int pos) {
    km_rt *rt = km_of(m);
    if (!rt || n <= 0 || n > model_kimi_rollback_max_rows(m) || pos < 0 || pos + n > rt->n_ctx)
        return false;
    model_kimi_recurrent_snapshot(m, pos);
    rt->kda_verify_rows = 0;
    rt->dsp_last_acc = n > 1 ? (n - 1) : -1;
    if (m->tp) tpool_forward_begin(m->tp);
    bool ok = km_forward_chunk(m, rt, tokens, n, pos, true, true, true, 0);
    if (m->tp) tpool_forward_end(m->tp);
    if (!ok) {
        rt->last_ok = false;
        return false;
    }
    rt->kda_verify_rows = n;
    rt->last_ok = true;
    return true;
}

// -----------------------------------------------------------------------------
// Embedded Inferact/Kimi-K3.1-Pro-DSpark 7-Token Parallel Speculative Drafter
// -----------------------------------------------------------------------------
static void km_dspark_rope_qknorm_cpu(float *vec, const float *norm_w, int pos,
                                      float theta, float eps, int n_heads, int hd) {
    int half = hd >> 1;
    float cs_stk[256], sn_stk[256];
    float *cs_tab = (half <= 256) ? cs_stk : (float *)malloc((size_t)half * 2u * sizeof(float));
    float *sn_tab = (half <= 256) ? sn_stk : (cs_tab ? cs_tab + half : NULL);
    if (cs_tab) {
        for (int d = 0; d < half; d++) {
            float freq = powf(theta, -2.0f * (float)d / (float)hd);
            float ang  = (float)pos * freq;
            cs_tab[d]  = cosf(ang);
            sn_tab[d]  = sinf(ang);
        }
    }
    for (int h = 0; h < n_heads; h++) {
        float *vh = vec + h * hd;
        double ss = 0.0;
        for (int d = 0; d < hd; d++) ss += (double)vh[d] * (double)vh[d];
        float inv = 1.0f / sqrtf((float)(ss / (double)hd) + eps);
        for (int d = 0; d < hd; d++) vh[d] = vh[d] * inv * norm_w[d];
        if (cs_tab) {
            for (int d = 0; d < half; d++) {
                float cs = cs_tab[d], sn = sn_tab[d];
                float x0 = vh[d], x1 = vh[d + half];
                vh[d]        = x0 * cs - x1 * sn;
                vh[d + half] = x1 * cs + x0 * sn;
            }
        } else {
            for (int d = 0; d < half; d++) {
                float freq = powf(theta, -2.0f * (float)d / (float)hd);
                float ang  = (float)pos * freq;
                float cs   = cosf(ang), sn = sinf(ang);
                float x0 = vh[d], x1 = vh[d + half];
                vh[d]        = x0 * cs - x1 * sn;
                vh[d + half] = x1 * cs + x0 * sn;
            }
        }
    }
    if (cs_tab && cs_tab != cs_stk) free(cs_tab);
}

static bool km_dspark_insert_context_pos(model_t *m, km_rt *rt, const float *aux_cat, int ctx_pos) {
    const kimi_shape *s = &rt->s;
    int D = s->n_embd;
    int kvd = s->dspark_kv_heads * s->dspark_head_dim;
    size_t need_fl = 2u * (size_t)D + 2u * (size_t)kvd;
    bool heap_w = false;
    float *wbase = NULL;
    if (rt->dsp_work_buf && need_fl <= rt->dsp_work_floats) {
        wbase = rt->dsp_work_buf;
    } else {
        wbase = (float *)malloc(need_fl * sizeof(float));
        if (!wbase) return false;
        heap_w = true;
    }
    float *fc_out = wbase;
    float *h_norm = fc_out + (size_t)D;
    float *k_tmp  = h_norm + (size_t)D;
    float *v_tmp  = k_tmp  + (size_t)kvd;

    bool ok = km_matvec(m, rt, &rt->dsp_fc, aux_cat, fc_out, s->n_dspark_aux * D, D, 1, 0.0f, -1, -1);
    km_rmsnorm_cpu(fc_out, (const float *)rt->dsp_hidden_norm.host, h_norm, s->dspark_rms_eps, D, 1);

    int slot = ctx_pos % rt->dsp_kv_cap;
    for (int dl = 0; ok && dl < s->n_dspark_layers; dl++) {
        km_dspark_layer *dly = &rt->dsp_layers[dl];
        const km_mv_proj kv_projs[2] = {
            { &dly->attn_k, k_tmp, kvd, -1, -1 },
            { &dly->attn_v, v_tmp, kvd, -1, -1 },
        };
        ok = km_matvec_group(m, rt, h_norm, D, 1, kv_projs, 2);
        km_dspark_rope_qknorm_cpu(k_tmp, (const float *)dly->attn_k_norm.host, ctx_pos,
                                  s->dspark_rope_theta, s->dspark_rms_eps,
                                  s->dspark_kv_heads, s->dspark_head_dim);
        size_t off = ((size_t)dl * (size_t)rt->dsp_kv_cap + (size_t)slot) * (size_t)kvd;
        memcpy(rt->dsp_k_cache + off, k_tmp, (size_t)kvd * sizeof(float));
        memcpy(rt->dsp_v_cache + off, v_tmp, (size_t)kvd * sizeof(float));
    }
    if (heap_w) free(wbase);
    return ok;
}

// Deterministic history-pure sentinel-router probe for Cache-Steered DSpark drafting
// and Marginal-I/O Bellman sweep-cost estimation (reads ONLY PSR's fixed architectural
// logical cache R_l + intra-round draft picks, preserving 0-ULP VERIFIED T1 replay!).
static float km_dspark_probe_sentinel_overlap(km_rt *rt, const float *h_base,
                                              int32_t cand_tok, bool commit_seen,
                                              float *probe_scr) {
    const kimi_shape *s = &rt->s;
    if (!rt || rt->dsp_n_sentinels <= 0 || !h_base || !probe_scr || !rt->tok_embd.host)
        return 0.0f;
    int D = s->n_embd;
    int E = s->n_expert;
    int K = s->n_expert_used;
    if (D <= 0 || E <= 0 || K <= 0) return 0.0f;
    int kk = K <= 64 ? K : 64;

    float *u_vec  = probe_scr;
    float *u_norm = probe_scr + (size_t)D;
    int32_t tid = (cand_tok >= 0 && cand_tok < s->n_vocab) ? cand_tok : 0;
    size_t emb_rb = ggml_row_size(rt->tok_embd.type, (int64_t)D);
    dequant_row(rt->tok_embd.type, rt->tok_embd.host + (size_t)tid * emb_rb, u_vec, D);
    // Unit-RMS balance candidate token embedding (0.75) with DSpark contextual hidden state (0.25)
    // so late-layer DSpark norm growth cannot drown out candidate-token router differentiation.
    double ss_e = 0.0, ss_h = 0.0;
    for (int d = 0; d < D; d++) {
        ss_e += (double)u_vec[d]  * (double)u_vec[d];
        ss_h += (double)h_base[d] * (double)h_base[d];
    }
    float sc_e = 0.75f / sqrtf((float)(ss_e / (double)D) + s->rms_eps);
    float sc_h = 0.25f / sqrtf((float)(ss_h / (double)D) + s->rms_eps);
    for (int d = 0; d < D; d++) u_vec[d] = sc_e * u_vec[d] + sc_h * h_base[d];

    int tot_cold = 0;
    int hit_cold = 0;
    uint16_t inv_perm[KIMI_MAX_EXPERTS];

    for (int si = 0; si < rt->dsp_n_sentinels; si++) {
        int l = rt->dsp_sentinel_l[si];
        const km_layer *ly = &rt->layers[l];
        if (!ly->ffn_norm.host || !ly->ffn_gate_inp.host || !ly->exp_probs_b.host) continue;

        km_rmsnorm_cpu(u_vec, (const float *)ly->ffn_norm.host, u_norm, s->rms_eps, D, 1);
        const uint16_t *pl = &s->perm[l * E];
        for (int slot = 0; slot < E; slot++) inv_perm[pl[slot]] = (uint16_t)slot;

        int file_hot = (int)s->file_hot[l];
        const float *bias = (const float *)ly->exp_probs_b.host;
        size_t g_rb = ggml_row_size(ly->ffn_gate_inp.type, (int64_t)D);

        int   top_e[64];
        float top_sel[64];
        for (int i = 0; i < kk; i++) { top_e[i] = -1; top_sel[i] = -1e30f; }

        for (int e = 0; e < E; e++) {
            float gl_e  = vec_dot(ly->ffn_gate_inp.type,
                                  ly->ffn_gate_inp.host + (size_t)e * g_rb, u_norm, D);
            float raw_p = km_sigmoid(gl_e);
            float sel_p = raw_p + bias[e];
            if (rt->psr_tau > 0.0f) {
                int slot_e = (int)inv_perm[e];
                if (slot_e < file_hot || km_psr_contains(rt, ly->moe_idx, slot_e - file_hot))
                    sel_p += rt->psr_tau;
            }
            if (sel_p > top_sel[kk - 1]) {
                int p_i = kk - 1;
                while (p_i > 0 && sel_p > top_sel[p_i - 1]) {
                    top_sel[p_i] = top_sel[p_i - 1];
                    top_e[p_i]   = top_e[p_i - 1];
                    p_i--;
                }
                top_sel[p_i] = sel_p;
                top_e[p_i]   = e;
            }
        }

        for (int i = 0; i < kk; i++) {
            int orig_e = top_e[i];
            if (orig_e < 0) continue;
            int slot = (int)inv_perm[orig_e];
            if (slot < file_hot) continue;
            int cidx = slot - file_hot;
            if (cidx < 0 || cidx >= KIMI_MAX_EXPERTS) continue;
            tot_cold++;
            if (rt->dsp_batch_seen[si][cidx] || km_psr_contains(rt, ly->moe_idx, cidx))
                hit_cold++;
            if (commit_seen)
                rt->dsp_batch_seen[si][cidx] = 1u;
        }
    }
    return tot_cold > 0 ? ((float)hit_cold / (float)tot_cold) : 1.0f;
}

static bool km_dspark_propose_block(model_t *m, km_rt *rt, int anchor_pos, int32_t anchor_tok) {
    const kimi_shape *s = &rt->s;
    int B   = s->dspark_block_size > 0 ? s->dspark_block_size : 7;
    if (B > rt->dsp_block_cap) B = rt->dsp_block_cap;
    int rem_round = (KIMI_MAX_VERIFY_ROWS - 1) - rt->dsp_round_total;
    if (B > rem_round) B = rem_round;
    if (anchor_pos + B > rt->n_ctx) B = rt->n_ctx - anchor_pos;
    if (B <= 0 || !rt->dsp_block_logits) return false;
    int D   = s->n_embd;
    int QH  = s->dspark_heads;
    int KVH = s->dspark_kv_heads;
    int HD  = s->dspark_head_dim;
    int QD  = QH * HD;
    int KVD = KVH * HD;
    int FF  = s->dspark_ff;
    int MR  = s->dspark_markov_rank;

    size_t need_fl = (size_t)B * ((size_t)(3 * D) + (size_t)(2 * QD) +
                                  (size_t)(2 * KVD) + (size_t)(2 * FF)) +
                     (size_t)MR + (size_t)s->n_vocab + 2u * (size_t)D;
    bool heap_w = false;
    float *wcur = NULL;
    if (rt->dsp_work_buf && need_fl <= rt->dsp_work_floats) {
        wcur = rt->dsp_work_buf;
    } else {
        wcur = (float *)calloc(need_fl, sizeof(float));
        if (!wcur) return false;
        heap_w = true;
    }
    float *wbase  = wcur;
    float *H_cur  = wcur; wcur += (size_t)B * (size_t)D;
    float *X_n    = wcur; wcur += (size_t)B * (size_t)D;
    float *Q_all  = wcur; wcur += (size_t)B * (size_t)QD;
    float *K_all  = wcur; wcur += (size_t)B * (size_t)KVD;
    float *V_all  = wcur; wcur += (size_t)B * (size_t)KVD;
    float *A_out  = wcur; wcur += (size_t)B * (size_t)QD;
    float *Sub    = wcur; wcur += (size_t)B * (size_t)D;
    float *Fg     = wcur; wcur += (size_t)B * (size_t)FF;
    float *Fu     = wcur; wcur += (size_t)B * (size_t)FF;
    float *M_emb  = wcur; wcur += (size_t)MR;
    float *M_bias = wcur; wcur += (size_t)s->n_vocab;
    float *probe_arena = wcur;
    float *Base_L = rt->dsp_block_logits;

    // 1. Embed query block [anchor_tok, mask_id x (B-1)] using shared target token_embd!
    size_t emb_rb = ggml_row_size(rt->tok_embd.type, (int64_t)D);
    for (int q = 0; q < B; q++) {
        int32_t tid = (q == 0) ? anchor_tok : s->dspark_mask_id;
        if (tid < 0 || tid >= s->n_vocab) tid = 0;
        dequant_row(rt->tok_embd.type, rt->tok_embd.host + (size_t)tid * emb_rb,
                    H_cur + (size_t)q * (size_t)D, D);
    }

    bool ok = true;
    int gqa_rep = QH / KVH;
    float attn_sc = 1.0f / sqrtf((float)HD);

    // 2. Run 5 causal 2048-SWA GQA Qwen3 layers across all B = 7 query positions in parallel!
    for (int dl = 0; ok && dl < s->n_dspark_layers; dl++) {
        km_dspark_layer *dly = &rt->dsp_layers[dl];
        km_rmsnorm_cpu(H_cur, (const float *)dly->attn_norm.host, X_n, s->dspark_rms_eps, D, B);
        const km_mv_proj qkv_projs[3] = {
            { &dly->attn_q, Q_all, QD,  -1, -1 },
            { &dly->attn_k, K_all, KVD, -1, -1 },
            { &dly->attn_v, V_all, KVD, -1, -1 },
        };
        ok = km_matvec_group(m, rt, X_n, D, B, qkv_projs, 3);
        if (!ok) break;

        for (int q = 0; q < B; q++) {
            int p_q = anchor_pos + q;
            km_dspark_rope_qknorm_cpu(Q_all + (size_t)q * (size_t)QD,
                                      (const float *)dly->attn_q_norm.host, p_q,
                                      s->dspark_rope_theta, s->dspark_rms_eps, QH, HD);
            km_dspark_rope_qknorm_cpu(K_all + (size_t)q * (size_t)KVD,
                                      (const float *)dly->attn_k_norm.host, p_q,
                                      s->dspark_rope_theta, s->dspark_rms_eps, KVH, HD);
            // Provisionally write query K/V at p_q (overwritten when target accepts & commits!)
            int slot = p_q % rt->dsp_kv_cap;
            size_t off = ((size_t)dl * (size_t)rt->dsp_kv_cap + (size_t)slot) * (size_t)KVD;
            memcpy(rt->dsp_k_cache + off, K_all + (size_t)q * (size_t)KVD, (size_t)KVD * sizeof(float));
            memcpy(rt->dsp_v_cache + off, V_all + (size_t)q * (size_t)KVD, (size_t)KVD * sizeof(float));
        }

        for (int q = 0; q < B; q++) {
            int p_q = anchor_pos + q;
            int s_lo = p_q - s->dspark_swa + 1;
            if (s_lo < 0) s_lo = 0;
            for (int h = 0; h < QH; h++) {
                int kvh = h / gqa_rep;
                const float *qh = Q_all + (size_t)q * (size_t)QD + (size_t)(h * HD);
                float *oh = A_out + (size_t)q * (size_t)QD + (size_t)(h * HD);
                float mx = -1e30f;
                float sum_e = 0.0f;
                memset(oh, 0, (size_t)HD * sizeof(float));
                for (int sp = s_lo; sp <= p_q; sp++) {
                    int slot = sp % rt->dsp_kv_cap;
                    size_t off = ((size_t)dl * (size_t)rt->dsp_kv_cap + (size_t)slot) * (size_t)KVD +
                                 (size_t)(kvh * HD);
                    const float *kh = rt->dsp_k_cache + off;
                    const float *vh = rt->dsp_v_cache + off;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; d++) dot += qh[d] * kh[d];
                    float lg = dot * attn_sc;
                    float new_m = lg > mx ? lg : mx;
                    float alpha = p_expf(mx - new_m);
                    float w = p_expf(lg - new_m);
                    mx = new_m;
                    sum_e = sum_e * alpha + w;
                    for (int d = 0; d < HD; d++) oh[d] = oh[d] * alpha + w * vh[d];
                }
                float inv = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
                for (int d = 0; d < HD; d++) oh[d] *= inv;
            }
        }

        ok = km_matvec(m, rt, &dly->attn_output, A_out, Sub, QD, D, B, 0.0f, -1, -1);
        if (!ok) break;
        for (size_t i = 0; i < (size_t)B * (size_t)D; i++) H_cur[i] += Sub[i];

        km_rmsnorm_cpu(H_cur, (const float *)dly->ffn_norm.host, X_n, s->dspark_rms_eps, D, B);
        const km_mv_proj gu_projs[2] = {
            { &dly->ffn_gate, Fg, FF, -1, -1 },
            { &dly->ffn_up,   Fu, FF, -1, -1 },
        };
        ok = km_matvec_group(m, rt, X_n, D, B, gu_projs, 2);
        if (!ok) break;
        for (size_t i = 0; i < (size_t)B * (size_t)FF; i++) Fg[i] = km_silu(Fg[i]) * Fu[i];
        ok = km_matvec(m, rt, &dly->ffn_down, Fg, Sub, FF, D, B, 0.0f, -1, -1);
        if (!ok) break;
        for (size_t i = 0; i < (size_t)B * (size_t)D; i++) H_cur[i] += Sub[i];
    }

    // 3. Final RMSNorm + shared target LM head base logits + sequential MarkovHead sampling!
    if (ok) {
        km_rmsnorm_cpu(H_cur, (const float *)rt->dsp_norm.host, X_n, s->dspark_rms_eps, D, B);
        memcpy(rt->dsp_last_hidden, X_n, (size_t)D * sizeof(float));
        ok = km_matvec(m, rt, &rt->output, X_n, Base_L, D, s->n_vocab, B, 0.0f, -1, -1);
    }

    if (ok) {
        // DSpark ConfidenceHead, Marginal-I/O Bellman Renewal-Reward Stopping & PSR Cache-Steered
        // near-tie selection (`RUNNER_KIMI_DSPARK_CONF_MIN=auto`, `bellman`, `auto:steer=<margin>`,
        // `auto:nosteer`, or explicit numeric floor `<P>`); removed once `--draft-conf-min` subsumes
        // embedded DSpark cost-aware confidence gating directly.
        const char *econf = getenv("RUNNER_KIMI_DSPARK_CONF_MIN");
        bool env_auto = (econf && (!strncmp(econf, "auto", 4) || !strncmp(econf, "bellman", 7)));
        bool bellman_auto = env_auto || (!econf && m->draft_conf_min > 0.0f);
        float steer_margin = 0.0f;
        if (env_auto) {
            steer_margin = 0.25f;
            if (strstr(econf, "nosteer")) {
                steer_margin = 0.0f;
            } else {
                const char *sp = strstr(econf, "steer=");
                if (sp) {
                    float sv = strtof(sp + 6, NULL);
                    steer_margin = (sv >= 0.0f && fp_isfinite(sv)) ? sv : 0.0f;
                }
            }
        }
        float conf_min = (econf && *econf && !env_auto)
                       ? strtof(econf, NULL)
                       : (m->draft_conf_min > 0.0f ? m->draft_conf_min : (env_auto ? 0.12f : 0.0f));
        float step_min = (!env_auto && bellman_auto) ? 0.50f : 0.0f;

        uint64_t cache_h = rt->psr_hits[0];
        uint64_t cache_t = rt->psr_total[0];
        float psr_hit_rate = cache_t > 0 ? (float)((double)cache_h / (double)cache_t) : 0.0f;
        if (psr_hit_rate < 0.0f) psr_hit_rate = 0.0f;
        if (psr_hit_rate > 0.96f) psr_hit_rate = 0.96f;

        float *probe_scr = (env_auto && rt->dsp_n_sentinels > 0) ? probe_arena : NULL;

        float conf_logits[32];
        bool have_conf = ((env_auto || conf_min > 0.0f || step_min > 0.0f) && s->dspark_has_conf &&
                          rt->dsp_conf_w.host && rt->dsp_conf_b.host &&
                          rt->dsp_conf_w.t && rt->dsp_conf_b.t);
        bool conf_1d = have_conf &&
                       rt->dsp_conf_w.t->ne[0] == (uint64_t)(D + MR) &&
                       rt->dsp_conf_w.t->ne[1] == 1ULL &&
                       rt->dsp_conf_b.t->ne[0] >= 1ULL;
        bool conf_2d = have_conf && !conf_1d &&
                       rt->dsp_conf_w.t->ne[0] == (uint64_t)D &&
                       rt->dsp_conf_w.t->ne[1] == 2ULL &&
                       rt->dsp_conf_b.t->ne[0] >= 2ULL;
        if (!conf_1d && !conf_2d) have_conf = false;
        if (conf_2d) {
            if (!km_matvec(m, rt, &rt->dsp_conf_w, X_n, conf_logits, D, 2, B, 0.0f, -1, -1)) {
                have_conf = false;
                conf_2d   = false;
            }
        }
        float *conf_w1d_f32 = NULL;
        if (conf_1d) {
            if (rt->dsp_conf_w.type != T_F32) {
                conf_w1d_f32 = (float *)malloc((size_t)(D + MR) * sizeof(float));
                if (conf_w1d_f32)
                    dequant_row(rt->dsp_conf_w.type, rt->dsp_conf_w.host, conf_w1d_f32, D + MR);
                else {
                    have_conf = false;
                    conf_1d   = false;
                }
            }
        }
        const float *cw1 = conf_1d
                         ? (conf_w1d_f32 ? conf_w1d_f32 : (const float *)rt->dsp_conf_w.host)
                         : NULL;
        const float *cb = have_conf ? (const float *)rt->dsp_conf_b.host : NULL;
        size_t w1_rb = ggml_row_size(rt->dsp_markov_w1.type, (int64_t)MR);

        if (env_auto && rt->dsp_round_total == 0) {
            rt->dsp_bellman_E    = 1.0f;
            rt->dsp_bellman_C    = 0.68f + (1.0f - psr_hit_rate);
            rt->dsp_last_overlap = psr_hit_rate;
            if (probe_scr) {
                float ov0 = km_dspark_probe_sentinel_overlap(rt, H_cur, anchor_tok, true, probe_scr);
                rt->dsp_last_overlap = 0.50f * psr_hit_rate + 0.50f * ov0;
            }
        }

        int B_limit = B;
        if (bellman_auto && rt->dsp_last_acc == 0) {
            if (rt->dsp_round_total > 0) {
                B_limit = 0;
            } else if (B_limit > 2) {
                // Preceding sweep rejected draft 0: throttle speculative block to B=2 only when anchor p0 < 0.62
                float p0 = 0.0f;
                if (conf_1d && cw1 && cb) {
                    int32_t t0 = (anchor_tok >= 0 && anchor_tok < s->n_vocab) ? anchor_tok : 0;
                    dequant_row(rt->dsp_markov_w1.type,
                                rt->dsp_markov_w1.host + (size_t)t0 * w1_rb, M_emb, MR);
                    double z0 = (double)cb[0];
                    for (int d = 0; d < D; d++)  z0 += (double)cw1[d]     * (double)X_n[d];
                    for (int d = 0; d < MR; d++) z0 += (double)cw1[D + d] * (double)M_emb[d];
                    p0 = km_sigmoid((float)z0);
                } else if (conf_2d && cb) {
                    float c0 = conf_logits[0] + cb[0];
                    float c1 = conf_logits[1] + cb[1];
                    p0 = 1.0f / (1.0f + p_expf(c0 - c1));
                }
                if (p0 < 0.62f) B_limit = 2;
            }
        }

        int e_pool = s->n_expert < 192 ? s->n_expert : 192;
        if (e_pool < 6 * s->n_expert_used) e_pool = 6 * s->n_expert_used;
        if (e_pool < 1) e_pool = 1;
        float uniq_decay_base = 1.0f - ((float)s->n_expert_used / (float)e_pool);
        if (uniq_decay_base < 0.35f) uniq_decay_base = 0.35f;

        int32_t prev_tok = anchor_tok;
        int eff_B = 0;
        float cum_conf = (rt->dsp_round_total > 0) ? rt->dsp_cum_conf : 1.0f;
        rt->dsp_cached_cursor = 0;
        for (int q = 0; q < B_limit; q++) {
            int round_r = rt->dsp_round_total + q;
            if (prev_tok < 0 || prev_tok >= s->n_vocab) prev_tok = 0;
            dequant_row(rt->dsp_markov_w1.type,
                        rt->dsp_markov_w1.host + (size_t)prev_tok * w1_rb, M_emb, MR);

            float p_acc = 1.0f;
            float delta_C = 0.0f;
            if (have_conf) {
                if (conf_1d && cw1 && cb) {
                    const float *xnq = X_n + (size_t)q * (size_t)D;
                    double zq = (double)cb[0];
                    for (int d = 0; d < D; d++)  zq += (double)cw1[d]     * (double)xnq[d];
                    for (int d = 0; d < MR; d++) zq += (double)cw1[D + d] * (double)M_emb[d];
                    p_acc = km_sigmoid((float)zq);
                } else if (conf_2d && cb) {
                    float c0 = conf_logits[2 * q + 0] + cb[0];
                    float c1 = conf_logits[2 * q + 1] + cb[1];
                    p_acc = 1.0f / (1.0f + p_expf(c0 - c1));
                }
                if (env_auto) {
                    float h_eff = 0.45f * psr_hit_rate + 0.55f * rt->dsp_last_overlap;
                    if (h_eff < 0.0f) h_eff = 0.0f;
                    if (h_eff > 0.96f) h_eff = 0.96f;
                    if (round_r < B) {
                        float alpha_r = 0.52f * uniq_decay_base * powf(0.80f, (float)round_r);
                        delta_C = 0.025f + (1.0f - h_eff) * alpha_r;
                    } else {
                        float alpha_r = 0.85f * powf(uniq_decay_base, (float)(round_r - B + 1));
                        delta_C = 0.140f + (1.0f - h_eff) * alpha_r;
                    }
                    float delta_E = cum_conf * p_acc;
                    if (round_r > 0 &&
                        ((delta_E * rt->dsp_bellman_C) < (rt->dsp_bellman_E * delta_C) ||
                         delta_E < conf_min))
                        break;
                } else if ((q > 0 || rt->dsp_round_total > 0) &&
                           (p_acc < step_min || (cum_conf * p_acc) < conf_min)) {
                    break;
                }
            }

            if (!km_matvec(m, rt, &rt->dsp_markov_w2, M_emb, M_bias,
                           MR, s->n_vocab, 1, 0.0f, -1, -1)) {
                ok = false; break;
            }
            float *lq = Base_L + (size_t)q * (size_t)s->n_vocab;
            int   top_id[4] = { 0, -1, -1, -1 };
            float top_v[4]  = { -1e30f, -1e30f, -1e30f, -1e30f };
            for (int v = 0; v < s->n_vocab; v++) {
                float lv = lq[v] + M_bias[v];
                lq[v] = lv;
                if (lv > top_v[3]) {
                    int ti = 3;
                    while (ti > 0 && lv > top_v[ti - 1]) {
                        top_v[ti]  = top_v[ti - 1];
                        top_id[ti] = top_id[ti - 1];
                        ti--;
                    }
                    top_v[ti]  = lv;
                    top_id[ti] = v;
                }
            }

            // Fallback Bellman probability from top-1 draft softmax when ConfidenceHead is absent
            if (env_auto && !have_conf) {
                double s_exp = 0.0;
                for (int v = 0; v < s->n_vocab; v++)
                    s_exp += exp((double)lq[v] - (double)top_v[0]);
                p_acc = s_exp > 0.0 ? (float)(1.0 / s_exp) : 0.0f;
                float h_eff = 0.45f * psr_hit_rate + 0.55f * rt->dsp_last_overlap;
                if (h_eff > 0.96f) h_eff = 0.96f;
                delta_C = 0.035f + (1.0f - h_eff) * powf(uniq_decay_base, (float)(round_r + 1));
                float delta_E = cum_conf * p_acc;
                if (round_r > 0 &&
                    ((delta_E * rt->dsp_bellman_C) < (rt->dsp_bellman_E * delta_C) ||
                     delta_E < conf_min))
                    break;
            }

            int best_id = top_id[0];
            if (probe_scr && steer_margin > 0.0f && top_id[1] >= 0 &&
                (top_v[0] - top_v[1]) <= steer_margin) {
                const float *hq = H_cur + (size_t)q * (size_t)D;
                float best_sc = -1e30f;
                int best_c = 0;
                for (int c = 0; c < 4 && top_id[c] >= 0; c++) {
                    if ((top_v[0] - top_v[c]) > steer_margin) break;
                    float ov_c = km_dspark_probe_sentinel_overlap(rt, hq, top_id[c], false, probe_scr);
                    float sc_c = top_v[c] + steer_margin * ov_c;
                    if (sc_c > best_sc) {
                        best_sc = sc_c;
                        best_c  = c;
                    }
                }
                if (best_c > 0) {
                    best_id = top_id[best_c];
                    lq[best_id] = top_v[0] + 1e-4f;
                    rt->stats.dspark_cache_steered++;
                }
            }
            if (probe_scr) {
                rt->dsp_last_overlap = km_dspark_probe_sentinel_overlap(
                    rt, H_cur + (size_t)q * (size_t)D, best_id, true, probe_scr);
            }
            if (env_auto) {
                rt->dsp_bellman_E += cum_conf * p_acc;
                rt->dsp_bellman_C += delta_C;
            }
            if (have_conf || env_auto)
                cum_conf *= p_acc;

            rt->dsp_cached_drafts[q] = (int32_t)best_id;
            prev_tok = (int32_t)best_id;
            eff_B++;
        }
        rt->dsp_cached_n = eff_B;
        rt->dsp_cum_conf = cum_conf;
        if (ok) {
            rt->dsp_block_full     = (eff_B == B && eff_B > 0);
            rt->dsp_chain_next_pos = anchor_pos + eff_B;
            rt->dsp_round_total   += eff_B;
            rt->stats.dspark_rounds++;
            rt->stats.dspark_drafted += (uint64_t)eff_B;
        } else {
            rt->dsp_block_full = false;
        }
        free(conf_w1d_f32);
    }

    if (heap_w) free(wbase);
    return ok;
}

bool model_kimi_mtp_ready(const model_t *m) {
    const km_rt *rt = km_cof(m);
    return rt && rt->dspark_bound;
}

int model_kimi_mtp_default_k(const model_t *m) {
    const km_rt *rt = km_cof(m);
    return (rt && rt->dspark_bound && rt->s.dspark_block_size > 0) ? rt->s.dspark_block_size : 7;
}

void model_kimi_mtp_reset(model_t *m, int pos) {
    km_rt *rt = km_of(m);
    if (!rt || !rt->dspark_bound) return;
    rt->dsp_feed_pos = pos;
    if (pos <= 0) {
        rt->dsp_ctx_pos = 0;
        rt->dsp_has_pending = false;
    } else if (rt->dsp_ctx_pos > pos - 1) {
        rt->dsp_ctx_pos = pos - 1;
    }
    rt->dsp_cached_n = 0;
    rt->dsp_cached_cursor = 0;
    rt->dsp_block_full = false;
    rt->dsp_round_total = 0;
}

void model_kimi_mtp_note_row(model_t *m, int b) {
    km_rt *rt = km_of(m);
    if (!rt || !rt->dspark_bound || b < 0 || b >= rt->max_batch) return;
    size_t row_sz = (size_t)rt->s.n_dspark_aux * (size_t)rt->s.n_embd;
    memcpy(rt->dsp_pending_aux, rt->dsp_aux_ring + (size_t)b * row_sz, row_sz * sizeof(float));
    rt->dsp_has_pending = true;
}

void model_kimi_mtp_note_hidden(model_t *m, const float *h) {
    (void)m; (void)h;
}

bool model_kimi_mtp_feed(model_t *m, int32_t tok) {
    km_rt *rt = km_of(m);
    if (!rt || !rt->dspark_bound) return false;
    // Pair (pending_aux of position dsp_feed_pos - 1, tok at position dsp_feed_pos):
    // commits context KV for position (dsp_feed_pos - 1) and records anchor tok!
    if (rt->dsp_has_pending && rt->dsp_feed_pos >= 0) {
        int cpos = rt->dsp_ctx_pos;
        if (m->tp) tpool_forward_begin(m->tp);
        bool ok = km_dspark_insert_context_pos(m, rt, rt->dsp_pending_aux, cpos);
        if (m->tp) tpool_forward_end(m->tp);
        if (!ok) return false;
        rt->dsp_ctx_pos = cpos + 1;
        rt->dsp_has_pending = false;
    }
    rt->dsp_last_tok = tok;
    rt->dsp_feed_pos++;
    rt->dsp_cached_n = 0;
    rt->dsp_cached_cursor = 0;
    rt->dsp_block_full = false;
    rt->dsp_round_total = 0;
    return true;
}

float *model_kimi_mtp_draft_logits(model_t *m) {
    km_rt *rt = km_of(m);
    if (!rt || !rt->dspark_bound) return NULL;
    int anchor_pos = rt->dsp_feed_pos - 1;
    if (anchor_pos < 0) anchor_pos = 0;
    rt->dsp_round_total = 0;
    rt->dsp_cum_conf = 1.0f;
    rt->dsp_bellman_E = 1.0f;
    rt->dsp_bellman_C = 0.0f;
    rt->dsp_block_full = false;
    memset(rt->dsp_batch_seen, 0, sizeof(rt->dsp_batch_seen));
    if (m->tp) tpool_forward_begin(m->tp);
    bool ok = km_dspark_propose_block(m, rt, anchor_pos, rt->dsp_last_tok);
    if (m->tp) tpool_forward_end(m->tp);
    if (!ok || rt->dsp_cached_n <= 0)
        return NULL;
    rt->dsp_cached_cursor = 1;
    return rt->dsp_block_logits;
}

int model_kimi_mtp_draft_token(model_t *m) {
    km_rt *rt = km_of(m);
    if (!rt || !rt->dspark_bound) return -1;
    int anchor_pos = rt->dsp_feed_pos - 1;
    if (anchor_pos < 0) anchor_pos = 0;
    rt->dsp_round_total = 0;
    rt->dsp_cum_conf = 1.0f;
    rt->dsp_bellman_E = 1.0f;
    rt->dsp_bellman_C = 0.0f;
    rt->dsp_block_full = false;
    memset(rt->dsp_batch_seen, 0, sizeof(rt->dsp_batch_seen));
    if (m->tp) tpool_forward_begin(m->tp);
    bool ok = km_dspark_propose_block(m, rt, anchor_pos, rt->dsp_last_tok);
    if (m->tp) tpool_forward_end(m->tp);
    if (!ok || rt->dsp_cached_n <= 0)
        return -1;
    rt->dsp_cached_cursor = 1;
    return (int)rt->dsp_cached_drafts[0];
}

float *model_kimi_mtp_step(model_t *m, const float *h, int32_t tok, int pos) {
    (void)h; (void)pos;
    km_rt *rt = km_of(m);
    if (!rt || !rt->dspark_bound) return NULL;
    if (rt->dsp_cached_cursor >= rt->dsp_cached_n) {
        if (!rt->dsp_block_full || rt->dsp_round_total >= (KIMI_MAX_VERIFY_ROWS - 1) ||
            rt->dsp_chain_next_pos >= rt->n_ctx)
            return NULL;
        if (m->tp) tpool_forward_begin(m->tp);
        bool ok = km_dspark_propose_block(m, rt, rt->dsp_chain_next_pos, tok);
        if (m->tp) tpool_forward_end(m->tp);
        if (!ok || rt->dsp_cached_n <= 0)
            return NULL;
        rt->dsp_cached_cursor = 1;
        return rt->dsp_block_logits;
    }
    int q = rt->dsp_cached_cursor++;
    return rt->dsp_block_logits + (size_t)q * (size_t)rt->s.n_vocab;
}

int model_kimi_mtp_step_token(model_t *m, const float *h, int32_t tok, int pos) {
    (void)h; (void)pos;
    km_rt *rt = km_of(m);
    if (!rt || !rt->dspark_bound) return -1;
    if (rt->dsp_cached_cursor >= rt->dsp_cached_n) {
        if (!rt->dsp_block_full || rt->dsp_round_total >= (KIMI_MAX_VERIFY_ROWS - 1) ||
            rt->dsp_chain_next_pos >= rt->n_ctx)
            return -1;
        if (m->tp) tpool_forward_begin(m->tp);
        bool ok = km_dspark_propose_block(m, rt, rt->dsp_chain_next_pos, tok);
        if (m->tp) tpool_forward_end(m->tp);
        if (!ok || rt->dsp_cached_n <= 0)
            return -1;
        rt->dsp_cached_cursor = 1;
        return (int)rt->dsp_cached_drafts[0];
    }
    return (int)rt->dsp_cached_drafts[rt->dsp_cached_cursor++];
}

const float *model_kimi_mtp_hidden(const model_t *m) {
    const km_rt *rt = km_cof(m);
    return (rt && rt->dspark_bound) ? rt->dsp_last_hidden : NULL;
}

int model_kimi_mtp_position(const model_t *m) {
    const km_rt *rt = km_cof(m);
    return (rt && rt->dspark_bound) ? rt->dsp_feed_pos : 0;
}

// -----------------------------------------------------------------------------
// Telemetry & Query Hooks
// -----------------------------------------------------------------------------
bool model_kimi_cuda(const model_t *m) {
    const km_rt *rt = km_cof(m);
    return rt && rt->on_cuda;
}
int model_kimi_n_block(const model_t *m) {
    const km_rt *rt = km_cof(m);
    return rt ? rt->s.n_layers : 0;
}
int model_kimi_moe_layers(const model_t *m) {
    const km_rt *rt = km_cof(m);
    return rt ? rt->s.n_moe_blocks : 0;
}
int model_kimi_moe_host_layers(const model_t *m) {
    const km_rt *rt = km_cof(m);
    if (!rt) return 0;
    int cnt = 0;
    for (int l = 0; l < rt->s.n_layers; l++)
        if (rt->s.block_ffn[l] == 'M' && (int)rt->s.eff_hot[l] < rt->s.n_expert) cnt++;
    return cnt;
}
int model_kimi_moe_hot_total(const model_t *m) {
    const km_rt *rt = km_cof(m);
    if (!rt) return 0;
    int tot = 0;
    for (int l = 0; l < rt->s.n_layers; l++)
        if (rt->s.block_ffn[l] == 'M') tot += (int)rt->s.eff_hot[l];
    return tot;
}
bool model_kimi_last_ok(const model_t *m) {
    const km_rt *rt = km_cof(m);
    return rt && rt->last_ok;
}
bool model_kimi_device_failed(const model_t *m) {
    const km_rt *rt = km_cof(m);
    return rt && rt->dev_failed;
}
const char *model_kimi_route_detail(const model_t *m) {
    const km_rt *rt = km_cof(m);
    return rt ? rt->route_detail : "";
}
bool model_kimi_async_unverifiable(const model_t *m) {
    const km_rt *rt = km_cof(m);
    return rt && rt->async_io;
}
void model_kimi_each_host_range(const model_t *m,
                                void (*fn)(const void *addr, size_t len, void *ctx),
                                void *ctx) {
    const km_rt *rt = km_cof(m);
    if (!rt || !fn) return;
    if (rt->lru_arena && rt->lru_total_slots > 0) {
        fn(rt->lru_arena,
           (size_t)rt->lru_total_slots * (size_t)rt->s.cold_bundle_stride, ctx);
    }
}
void model_kimi_get_stats(const model_t *m, kimi_runtime_stats *st) {
    const km_rt *rt = km_cof(m);
    if (!st) return;
    if (!rt) { memset(st, 0, sizeof(*st)); return; }
    *st = rt->stats;
    uint64_t coal = 0ULL;
    if (rt->urings && rt->n_urings > 0) {
        for (uint32_t pi = 0; pi < rt->n_urings; pi++) {
            if (rt->urings[pi]) coal += kimi_uring_coalesced_reads(rt->urings[pi]);
        }
    } else if (rt->uring) {
        coal = kimi_uring_coalesced_reads(rt->uring);
    }
    st->uring_coalesced_reads = coal;
}
bool model_kimi_seqmoe_active(const model_t *m) {
    const km_rt *rt = km_cof(m);
    return rt && rt->seqmoe_buf != NULL;
}
int model_kimi_lru_total_slots(const model_t *m) {
    const km_rt *rt = km_cof(m);
    return rt ? rt->lru_total_slots : 0;
}

// -----------------------------------------------------------------------------
// CPU LoRA Adapter Slot Mapping & Analytic Backward Pass (`runner train`)
// -----------------------------------------------------------------------------
gguf_tensor *model_kimi_slot_base(const model_t *m, int l, int s) {
    const km_rt *rt = km_cof(m);
    if (!rt || l < 0 || l >= rt->s.n_layers) return NULL;
    const km_layer *ly = &rt->layers[l];
    const km_wt *w = NULL;
    switch (s) {
    case LW_Q:     w = (ly->mixer == 'K') ? &ly->kda_q  : &ly->attn_q_a; break;
    case LW_K:     w = (ly->mixer == 'K') ? &ly->kda_k  : NULL; break;
    case LW_V:     w = (ly->mixer == 'K') ? &ly->kda_v  : NULL; break;
    case LW_O:     w = (ly->mixer == 'K') ? &ly->kda_o  : &ly->attn_output; break;
    case LW_ZGATE: w = (ly->mixer == 'K') ? &ly->kda_g  : (rt->s.mla_use_output_gate ? &ly->attn_g : NULL); break;
    case LW_ALPHA: w = (ly->mixer == 'K') ? &ly->kda_fb : NULL; break;
    case LW_BETA:  w = (ly->mixer == 'K') ? &ly->kda_b  : NULL; break;
    case LW_KVA:   w = (ly->mixer == 'D') ? &ly->attn_kv_a : NULL; break;
    case LW_GATE:  w = (ly->ffn == 'D') ? &ly->ffn_gate : (rt->s.n_ff_shexp > 0 ? &ly->ffn_gate_shexp : NULL); break;
    case LW_UP:    w = (ly->ffn == 'D') ? &ly->ffn_up   : (rt->s.n_ff_shexp > 0 ? &ly->ffn_up_shexp   : NULL); break;
    case LW_DOWN:  w = (ly->ffn == 'D') ? &ly->ffn_down : (rt->s.n_ff_shexp > 0 ? &ly->ffn_down_shexp : NULL); break;
    default: break;
    }
    return (w && w->t) ? (gguf_tensor *)w->t : NULL;
}

bool model_kimi_block_moe(const model_t *m, int l) {
    const km_rt *rt = km_cof(m);
    return rt && l >= 0 && l < rt->s.n_layers && rt->layers[l].ffn == 'M';
}

static void km_rmsnorm_bwd(const float *x, const float *w, const float *dy,
                           float *dx_add, float eps, int D, int T) {
    for (int t = 0; t < T; t++) {
        const float *xr = x  + (size_t)t * (size_t)D;
        const float *dr = dy + (size_t)t * (size_t)D;
        float *dx = dx_add + (size_t)t * (size_t)D;
        double ss = 0.0, dot_wdx = 0.0;
        for (int d = 0; d < D; d++) {
            ss += (double)xr[d] * (double)xr[d];
            dot_wdx += (double)(dr[d] * w[d]) * (double)xr[d];
        }
        double var_e = ss / (double)D + (double)eps;
        double inv = 1.0 / sqrt(var_e);
        double c = dot_wdx / ((double)D * var_e);
        for (int d = 0; d < D; d++)
            dx[d] += (float)(inv * ((double)(dr[d] * w[d]) - (double)xr[d] * c));
    }
}

static void km_attn_res_bwd(const float *prefix, const float *blocks,
                            int n_blocks, int max_blocks,
                            const float *norm_w, const km_wt *proj_w,
                            const float *dy, float *d_prefix_add, float *d_blocks_add,
                            float eps, int D, int T) {
    if (n_blocks <= 0) {
        for (size_t i = 0; i < (size_t)T * (size_t)D; i++) d_prefix_add[i] += dy[i];
        return;
    }
    int n_src = n_blocks + 1;
    for (int t = 0; t < T; t++) {
        const float *pr = prefix + (size_t)t * (size_t)D;
        const float *dr = dy     + (size_t)t * (size_t)D;
        float scores[KIMI_MAX_ATTN_RES_BLOCKS + 1];
        float invs[KIMI_MAX_ATTN_RES_BLOCKS + 1];
        for (int src = 0; src < n_src; src++) {
            const float *vr = (src < n_blocks)
                            ? (blocks + ((size_t)t * (size_t)max_blocks + (size_t)src) * (size_t)D)
                            : pr;
            double ss = 0.0, dt = 0.0;
            for (int d = 0; d < D; d++) {
                float v = vr[d];
                ss += (double)v * (double)v;
                dt += (double)v * (double)(norm_w[d] * km_proj_elem(proj_w, d));
            }
            invs[src] = 1.0f / sqrtf((float)(ss / (double)D) + eps);
            scores[src] = (float)dt * invs[src];
        }
        float mx = scores[0];
        for (int s = 1; s < n_src; s++) if (scores[s] > mx) mx = scores[s];
        float probs[KIMI_MAX_ATTN_RES_BLOCKS + 1];
        float denom = 0.0f;
        for (int s = 0; s < n_src; s++) { probs[s] = p_expf(scores[s] - mx); denom += probs[s]; }
        for (int s = 0; s < n_src; s++) probs[s] /= denom;

        // d_probs[src] = dot(dy, v_src)
        double d_probs[KIMI_MAX_ATTN_RES_BLOCKS + 1];
        double sum_p_dp = 0.0;
        for (int src = 0; src < n_src; src++) {
            const float *vr = (src < n_blocks)
                            ? (blocks + ((size_t)t * (size_t)max_blocks + (size_t)src) * (size_t)D)
                            : pr;
            double dp = 0.0;
            for (int d = 0; d < D; d++) dp += (double)dr[d] * (double)vr[d];
            d_probs[src] = dp;
            sum_p_dp += (double)probs[src] * dp;
        }

        for (int src = 0; src < n_src; src++) {
            const float *vr = (src < n_blocks)
                            ? (blocks + ((size_t)t * (size_t)max_blocks + (size_t)src) * (size_t)D)
                            : pr;
            float *dv = (src < n_blocks)
                      ? (d_blocks_add + ((size_t)t * (size_t)max_blocks + (size_t)src) * (size_t)D)
                      : (d_prefix_add + (size_t)t * (size_t)D);
            double d_score = (double)probs[src] * (d_probs[src] - sum_p_dp);
            // score = dot(v, sw) * inv, inv = (ss/D + eps)^(-1/2)
            double inv = (double)invs[src];
            double var_e = 1.0 / (inv * inv);
            double c = ((double)scores[src] / inv) / ((double)D * var_e);
            for (int d = 0; d < D; d++) {
                double sw = (double)(norm_w[d] * km_proj_elem(proj_w, d));
                double dv_score = d_score * inv * (sw - (double)vr[d] * c);
                dv[d] += (float)((double)probs[src] * (double)dr[d] + dv_score);
            }
        }
    }
}

typedef struct {
    float *prefix_in;     // [T, D] entering layer
    float *blocks_in;     // [T, max_blk, D] entering layer
    int    n_blk_pre;
    int    n_blk_post;
    bool   wrote_blk;
    float *h_attn_in;     // [T, D]
    float *x_attn_norm;   // [T, D]
    float *prefix_mid;    // [T, D] entering post-attn AttnRes
    float *h_ffn_in;      // [T, D]
    float *x_ffn_norm;    // [T, D]

    // FFN / Shared-Expert saved activations
    float *ffn_g, *ffn_u, *ffn_mid;
    int    ffn_width;
    // Routed MoE saved expert picks for exact transposed Jacobian on frozen experts + router weights
    int   *moe_slots;     // [T, K]
    int   *moe_orig_e;    // [T, K]
    float *moe_raw_p;     // [T, K]
    float *moe_weights;   // [T, K]
    float *moe_z_lat;     // [T, exp_in]
    float *moe_lat_sum;   // [T, exp_in]
    float *moe_lat_norm;  // [T, exp_in]

    // KDA saved activations
    float *kda_q_raw, *kda_k_raw, *kda_v_raw;
    float *kda_q_c,   *kda_k_c,   *kda_v_c;
    float *kda_fa,    *kda_raw_g, *kda_raw_b, *kda_g_out;
    float *kda_o_pre_gate, *kda_o_gated;
    float *kda_S_hist;    // [T + 1, H, HD, HD]

    // Gated DSA saved activations
    float *dsa_q_a, *dsa_q_res, *dsa_q_all, *dsa_kv_a, *dsa_kv_cn;
    float *dsa_g_raw, *dsa_o_pre_gate, *dsa_o_heads;
    int32_t *dsa_sel_idx; // [T, T]
    int32_t *dsa_sel_cnt; // [T]
} km_bwd_layer_tape;

static bool km_lora_fwd_bwd(model_t *m, const int32_t *toks, int T,
                            const float *pos_w, double *loss_out,
                            float *logits_out, bool do_bwd) {
    km_rt *rt = km_of(m);
    if (!rt || !toks || T < (do_bwd ? 2 : 1) || T > rt->n_ctx) return false;
    if (do_bwd && !m->lora && !runner_mm_wants_dx(m->mm_turn)) return false;
    bool saved_cuda = rt->on_cuda;
    rt->on_cuda = false;
    model_kimi_recurrent_reset(m);

    const kimi_shape *s = &rt->s;
    int D = s->n_embd;
    int L = s->n_layers;
    int max_blk = s->n_attn_res_blocks > 0 ? s->n_attn_res_blocks : 1;

    km_bwd_layer_tape *tape = (km_bwd_layer_tape *)calloc((size_t)L, sizeof(km_bwd_layer_tape));
    float *prefix = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    float *blocks = (float *)calloc((size_t)T * (size_t)max_blk * (size_t)D, sizeof(float));
    if (!tape || !prefix || !blocks) {
        free(tape); free(prefix); free(blocks);
        rt->on_cuda = saved_cuda;
        return false;
    }

    size_t emb_rb = ggml_row_size(rt->tok_embd.type, (int64_t)D);
    for (int t = 0; t < T; t++) {
        const float *mm_e = runner_mm_emb_at(m->mm_turn, t);
        if (mm_e) {
            memcpy(prefix + (size_t)t * (size_t)D, mm_e, (size_t)D * sizeof(float));
        } else {
            int32_t tok = toks[t];
            if (tok < 0 || tok >= s->n_vocab) tok = 0;
            dequant_row(rt->tok_embd.type, rt->tok_embd.host + (size_t)tok * emb_rb,
                        prefix + (size_t)t * (size_t)D, D);
        }
    }

    int num_res_blocks = 0;
    uint16_t inv_perm[KIMI_MAX_EXPERTS];
    bool bwd_ok = true;
    float *h_out = NULL, *x_out = NULL, *logits = NULL, *d_log = NULL;
    float *dx_out = NULL, *dh_out = NULL, *d_pref = NULL, *d_blks = NULL;

    // ---------------- FORWARD TAPE RECORDING ----------------
    for (int l = 0; l < L; l++) {
        km_layer *ly = &rt->layers[l];
        km_bwd_layer_tape *tp = &tape[l];

        tp->prefix_in   = (float *)malloc((size_t)T * (size_t)D * sizeof(float));
        tp->blocks_in   = (float *)malloc((size_t)T * (size_t)max_blk * (size_t)D * sizeof(float));
        tp->h_attn_in   = (float *)malloc((size_t)T * (size_t)D * sizeof(float));
        tp->x_attn_norm = (float *)malloc((size_t)T * (size_t)D * sizeof(float));
        tp->prefix_mid  = (float *)malloc((size_t)T * (size_t)D * sizeof(float));
        tp->h_ffn_in    = (float *)malloc((size_t)T * (size_t)D * sizeof(float));
        tp->x_ffn_norm  = (float *)malloc((size_t)T * (size_t)D * sizeof(float));
        memcpy(tp->prefix_in, prefix, (size_t)T * (size_t)D * sizeof(float));
        memcpy(tp->blocks_in, blocks, (size_t)T * (size_t)max_blk * (size_t)D * sizeof(float));
        tp->n_blk_pre = num_res_blocks;

        if (s->attn_res_block_size > 0) {
            km_attn_res_mix_cpu(prefix, blocks, num_res_blocks, max_blk,
                                (const float *)ly->attn_res_norm.host, &ly->attn_res_proj,
                                tp->h_attn_in, s->rms_eps, D, T);
            if ((l % s->attn_res_block_size) == 0) {
                for (int t = 0; t < T; t++) {
                    memcpy(blocks + ((size_t)t * (size_t)max_blk + (size_t)num_res_blocks) * (size_t)D,
                           prefix + (size_t)t * (size_t)D, (size_t)D * sizeof(float));
                }
                num_res_blocks++;
                tp->wrote_blk = true;
                memset(prefix, 0, (size_t)T * (size_t)D * sizeof(float));
            }
            km_rmsnorm_cpu(tp->h_attn_in, (const float *)ly->attn_norm.host, tp->x_attn_norm, s->rms_eps, D, T);
        } else {
            memcpy(tp->h_attn_in, prefix, (size_t)T * (size_t)D * sizeof(float));
            km_rmsnorm_cpu(tp->h_attn_in, (const float *)ly->attn_norm.host, tp->x_attn_norm, s->rms_eps, D, T);
        }
        tp->n_blk_post = num_res_blocks;

        float *attn_out = (float *)calloc((size_t)T * (size_t)D, sizeof(float));

        if (ly->mixer == 'K') {
            int H = s->kda_heads, HD = s->kda_head_dim, KD = H * HD, CK = s->kda_conv_k, GR = s->kda_gate_rank;
            tp->kda_q_raw = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            tp->kda_k_raw = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            tp->kda_v_raw = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            tp->kda_q_c   = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            tp->kda_k_c   = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            tp->kda_v_c   = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            tp->kda_fa    = (float *)calloc((size_t)T * (size_t)GR, sizeof(float));
            tp->kda_raw_g = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            tp->kda_raw_b = (float *)calloc((size_t)T * (size_t)H,  sizeof(float));
            tp->kda_g_out = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            tp->kda_o_pre_gate = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            tp->kda_o_gated    = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            tp->kda_S_hist     = (float *)calloc((size_t)(T + 1) * (size_t)(H * HD * HD), sizeof(float));

            (void)km_matvec(m, rt, &ly->kda_q,  tp->x_attn_norm, tp->kda_q_raw, D,  KD, T, 0.0f, l, LW_Q);
            (void)km_matvec(m, rt, &ly->kda_k,  tp->x_attn_norm, tp->kda_k_raw, D,  KD, T, 0.0f, l, LW_K);
            (void)km_matvec(m, rt, &ly->kda_v,  tp->x_attn_norm, tp->kda_v_raw, D,  KD, T, 0.0f, l, LW_V);
            (void)km_matvec(m, rt, &ly->kda_fa, tp->x_attn_norm, tp->kda_fa,    D,  GR, T, 0.0f, -1, -1);
            (void)km_matvec(m, rt, &ly->kda_fb, tp->kda_fa,      tp->kda_raw_g, GR, KD, T, 0.0f, l, LW_ALPHA);
            (void)km_matvec(m, rt, &ly->kda_b,  tp->x_attn_norm, tp->kda_raw_b, D,  H,  T, 0.0f, l, LW_BETA);
            (void)km_matvec(m, rt, &ly->kda_g,  tp->x_attn_norm, tp->kda_g_out, D,  KD, T, 0.0f, l, LW_ZGATE);

            const float *wq = (const float *)ly->kda_q_conv.host;
            const float *wk = (const float *)ly->kda_k_conv.host;
            const float *wv = (const float *)ly->kda_v_conv.host;
            for (int t = 0; t < T; t++) {
                for (int d = 0; d < KD; d++) {
                    float aq = 0.0f, ak = 0.0f, av = 0.0f;
                    for (int hk = 0; hk < CK; hk++) {
                        int ts = t - (CK - 1 - hk);
                        if (ts >= 0) {
                            aq += wq[(size_t)d * (size_t)CK + (size_t)hk] * tp->kda_q_raw[(size_t)ts * (size_t)KD + (size_t)d];
                            ak += wk[(size_t)d * (size_t)CK + (size_t)hk] * tp->kda_k_raw[(size_t)ts * (size_t)KD + (size_t)d];
                            av += wv[(size_t)d * (size_t)CK + (size_t)hk] * tp->kda_v_raw[(size_t)ts * (size_t)KD + (size_t)d];
                        }
                    }
                    tp->kda_q_c[(size_t)t * (size_t)KD + (size_t)d] = km_silu(aq);
                    tp->kda_k_c[(size_t)t * (size_t)KD + (size_t)d] = km_silu(ak);
                    tp->kda_v_c[(size_t)t * (size_t)KD + (size_t)d] = km_silu(av);
                }
            }

            const float *dt_b  = (const float *)ly->kda_dt_bias.host;
            const float *a_log = (const float *)ly->kda_a_log.host;
            const float *on_w  = (const float *)ly->kda_o_norm.host;
            bool use_lb = s->kda_gate_lower_bound < 0.0f;
            float inv_sqrt_hd = 1.0f / sqrtf((float)HD);

            for (int t = 0; t < T; t++) {
                const float *S_prev = tp->kda_S_hist + (size_t)t * (size_t)(H * HD * HD);
                float       *S_next = tp->kda_S_hist + (size_t)(t + 1) * (size_t)(H * HD * HD);
                for (int h = 0; h < H; h++) {
                    const float *qh = tp->kda_q_c   + (size_t)t * (size_t)KD + h * HD;
                    const float *kh = tp->kda_k_c   + (size_t)t * (size_t)KD + h * HD;
                    const float *vh = tp->kda_v_c   + (size_t)t * (size_t)KD + h * HD;
                    const float *gh = tp->kda_raw_g + (size_t)t * (size_t)KD + h * HD;
                    const float *goh = tp->kda_g_out + (size_t)t * (size_t)KD + h * HD;
                    float *opre = tp->kda_o_pre_gate + (size_t)t * (size_t)KD + h * HD;
                    float *ogat = tp->kda_o_gated    + (size_t)t * (size_t)KD + h * HD;

                    float q2 = 0.0f, k2 = 0.0f;
                    for (int j = 0; j < HD; j++) { q2 += qh[j] * qh[j]; k2 += kh[j] * kh[j]; }
                    float q_inv = (1.0f / sqrtf(q2 + 1e-6f)) * inv_sqrt_hd;
                    float k_inv = 1.0f / sqrtf(k2 + 1e-6f);
                    float A = p_expf(a_log[h]);
                    float beta = km_sigmoid(tp->kda_raw_b[(size_t)t * (size_t)H + h]);

                    float qn[128], kn[128], eg[128];
                    for (int j = 0; j < HD; j++) {
                        qn[j] = qh[j] * q_inv;
                        kn[j] = kh[j] * k_inv;
                        float gi = gh[j] + dt_b[h * HD + j];
                        float gate = use_lb ? (s->kda_gate_lower_bound * km_sigmoid(A * gi))
                                            : (-A * km_softplus(gi));
                        eg[j] = p_expf(gate);
                    }
                    const float *Sp = S_prev + (size_t)h * (size_t)(HD * HD);
                    float       *Sn = S_next + (size_t)h * (size_t)(HD * HD);
                    double oss = 0.0;
                    for (int i = 0; i < HD; i++) {
                        float dot_k = 0.0f;
                        for (int j = 0; j < HD; j++) dot_k += (Sp[i * HD + j] * eg[j]) * kn[j];
                        float corr = beta * (vh[i] - dot_k);
                        float dot_q = 0.0f;
                        for (int j = 0; j < HD; j++) {
                            float sj = Sp[i * HD + j] * eg[j] + corr * kn[j];
                            Sn[i * HD + j] = sj;
                            dot_q += sj * qn[j];
                        }
                        opre[i] = dot_q;
                        oss += (double)dot_q * (double)dot_q;
                    }
                    float o_inv = 1.0f / sqrtf((float)(oss / (double)HD) + s->rms_eps);
                    for (int i = 0; i < HD; i++)
                        ogat[i] = opre[i] * o_inv * on_w[i] * km_sigmoid(goh[i]);
                }
            }
            (void)km_matvec(m, rt, &ly->kda_o, tp->kda_o_gated, attn_out, KD, D, T, 0.0f, l, LW_O);
        } else {
            // Gated DSA forward tape
            int H = s->n_head, D_no = s->qk_nope_dim, D_pe = s->qk_rope_dim, D_qk = D_no + D_pe;
            int D_v = s->v_head_dim, QL = s->q_lora_rank, KVL = s->kv_lora_rank, KVTOT = KVL + D_pe;
            int IH = s->idx_heads, ID = s->idx_dim, VO = H * D_v;

            tp->dsa_q_a        = (float *)calloc((size_t)T * (size_t)QL, sizeof(float));
            tp->dsa_q_res      = (float *)calloc((size_t)T * (size_t)QL, sizeof(float));
            tp->dsa_q_all      = (float *)calloc((size_t)T * (size_t)(H * D_qk), sizeof(float));
            tp->dsa_kv_a       = (float *)calloc((size_t)T * (size_t)KVTOT, sizeof(float));
            tp->dsa_kv_cn      = (float *)calloc((size_t)T * (size_t)KVL, sizeof(float));
            tp->dsa_g_raw      = (float *)calloc((size_t)T * (size_t)VO, sizeof(float));
            tp->dsa_o_pre_gate = (float *)calloc((size_t)T * (size_t)VO, sizeof(float));
            tp->dsa_o_heads    = (float *)calloc((size_t)T * (size_t)VO, sizeof(float));
            tp->dsa_sel_idx    = (int32_t *)calloc((size_t)T * (size_t)T, sizeof(int32_t));
            tp->dsa_sel_cnt    = (int32_t *)calloc((size_t)T, sizeof(int32_t));

            (void)km_matvec(m, rt, &ly->attn_q_a,  tp->x_attn_norm, tp->dsa_q_a,  D, QL,    T, 0.0f, l, LW_Q);
            (void)km_matvec(m, rt, &ly->attn_kv_a, tp->x_attn_norm, tp->dsa_kv_a, D, KVTOT, T, 0.0f, l, LW_KVA);
            km_rmsnorm_cpu(tp->dsa_q_a, (const float *)ly->attn_q_a_norm.host, tp->dsa_q_res, s->rms_eps, QL, T);
            (void)km_matvec(m, rt, &ly->attn_q_b, tp->dsa_q_res, tp->dsa_q_all, QL, H * D_qk, T, 0.0f, -1, -1);
            if (s->mla_use_output_gate)
                (void)km_matvec(m, rt, &ly->attn_g, tp->x_attn_norm, tp->dsa_g_raw, D, VO, T, 0.0f, l, LW_ZGATE);

            for (int t = 0; t < T; t++) {
                km_rmsnorm_cpu(tp->dsa_kv_a + (size_t)t * (size_t)KVTOT,
                               (const float *)ly->attn_kv_a_norm.host,
                               tp->dsa_kv_cn + (size_t)t * (size_t)KVL, s->rms_eps, KVL, 1);
            }

            // Indexer selection (matches inference quantized FP16 KV rounding!)
            float *idx_q = NULL, *idx_kr = NULL, *idx_kn = NULL, *idx_w = NULL;
            if (IH > 0) {
                idx_q  = (float *)calloc((size_t)T * (size_t)(IH * ID), sizeof(float));
                idx_kr = (float *)calloc((size_t)T * (size_t)ID, sizeof(float));
                idx_kn = (float *)calloc((size_t)T * (size_t)ID, sizeof(float));
                idx_w  = (float *)calloc((size_t)T * (size_t)IH, sizeof(float));
                (void)km_matvec(m, rt, &ly->idx_wq_b,    tp->dsa_q_res,   idx_q,  QL, IH * ID, T, 0.0f, -1, -1);
                (void)km_matvec(m, rt, &ly->idx_wk,      tp->x_attn_norm, idx_kr, D,  ID,      T, 0.0f, -1, -1);
                (void)km_matvec(m, rt, &ly->idx_weights, tp->x_attn_norm, idx_w,  D,  IH,      T, 0.0f, -1, -1);
                km_layernorm_cpu(idx_kr, (const float *)ly->idx_k_norm_w.host,
                                 (const float *)ly->idx_k_norm_b.host, idx_kn, s->rms_eps, ID, T);
            }

            size_t kvb_rb = ggml_row_size(ly->attn_kv_b.type, (int64_t)KVL);
            float sm_scale = 1.0f / sqrtf((float)D_qk);
            float *row_tmp = (float *)malloc((size_t)KVL * sizeof(float));
            float *q_lat_h = (float *)malloc((size_t)KVL * sizeof(float));
            float *ctx_lat = (float *)malloc((size_t)KVL * sizeof(float));
            float *sc_tmp  = (float *)malloc((size_t)T * sizeof(float));

            for (int t = 0; t < T; t++) {
                int seq_len = t + 1;
                if (IH > 0 && seq_len > s->idx_topk) {
                    float idx_sc = (1.0f / sqrtf((float)IH)) * (1.0f / sqrtf((float)ID));
                    for (int sp = 0; sp < seq_len; sp++) {
                        float tot = 0.0f;
                        for (int ih = 0; ih < IH; ih++) {
                            float dt = 0.0f;
                            for (int d = 0; d < ID; d++)
                                dt += idx_q[(size_t)t * (size_t)(IH * ID) + ih * ID + d] *
                                      f16_to_f32(f32_to_f16_soft(idx_kn[(size_t)sp * (size_t)ID + d]));
                            if (dt > 0.0f) tot += idx_w[(size_t)t * (size_t)IH + ih] * dt;
                        }
                        sc_tmp[sp] = tot * idx_sc;
                    }
                    km_dsa_select_topk(sc_tmp, seq_len, s->idx_topk,
                                       tp->dsa_sel_idx + (size_t)t * (size_t)T, &tp->dsa_sel_cnt[t]);
                } else {
                    for (int sp = 0; sp < seq_len; sp++) tp->dsa_sel_idx[(size_t)t * (size_t)T + sp] = sp;
                    tp->dsa_sel_cnt[t] = seq_len;
                }

                int sel_cnt = tp->dsa_sel_cnt[t];
                const int32_t *seli = tp->dsa_sel_idx + (size_t)t * (size_t)T;
                for (int h = 0; h < H; h++) {
                    const float *q_no = tp->dsa_q_all + (size_t)t * (size_t)(H * D_qk) + h * D_qk;
                    const float *q_pe = q_no + D_no;
                    const uint8_t *wkb_h = ly->attn_kv_b.host + (size_t)(h * (D_no + D_v)) * kvb_rb;
                    const uint8_t *wvb_h = wkb_h + (size_t)D_no * kvb_rb;

                    memset(q_lat_h, 0, (size_t)KVL * sizeof(float));
                    for (int i = 0; i < D_no; i++) {
                        dequant_row(ly->attn_kv_b.type, wkb_h + (size_t)i * kvb_rb, row_tmp, KVL);
                        for (int d = 0; d < KVL; d++) q_lat_h[d] += q_no[i] * row_tmp[d];
                    }
                    float mx = -1e30f;
                    for (int ki = 0; ki < sel_cnt; ki++) {
                        int sp = seli[ki];
                        const float *kvc = tp->dsa_kv_cn + (size_t)sp * (size_t)KVL;
                        const float *kpe = tp->dsa_kv_a  + (size_t)sp * (size_t)KVTOT + KVL;
                        float dot = 0.0f;
                        for (int d = 0; d < KVL; d++)  dot += q_lat_h[d] * kvc[d];
                        for (int d = 0; d < D_pe; d++) dot += q_pe[d]    * kpe[d];
                        sc_tmp[ki] = dot * sm_scale;
                        if (sc_tmp[ki] > mx) mx = sc_tmp[ki];
                    }
                    float denom = 0.0f;
                    memset(ctx_lat, 0, (size_t)KVL * sizeof(float));
                    for (int ki = 0; ki < sel_cnt; ki++) {
                        int sp = seli[ki];
                        const float *kvc = tp->dsa_kv_cn + (size_t)sp * (size_t)KVL;
                        float w = p_expf(sc_tmp[ki] - mx);
                        denom += w;
                        for (int d = 0; d < KVL; d++) ctx_lat[d] += w * kvc[d];
                    }
                    for (int d = 0; d < KVL; d++) ctx_lat[d] /= denom;

                    for (int j = 0; j < D_v; j++) {
                        float v = vec_dot(ly->attn_kv_b.type, wvb_h + (size_t)j * kvb_rb, ctx_lat, KVL);
                        tp->dsa_o_pre_gate[(size_t)t * (size_t)VO + h * D_v + j] = v;
                        if (s->mla_use_output_gate)
                            v *= km_sigmoid(tp->dsa_g_raw[(size_t)t * (size_t)VO + h * D_v + j]);
                        tp->dsa_o_heads[(size_t)t * (size_t)VO + h * D_v + j] = v;
                    }
                }
            }
            free(row_tmp); free(q_lat_h); free(ctx_lat); free(sc_tmp);
            free(idx_q); free(idx_kr); free(idx_kn); free(idx_w);
            (void)km_matvec(m, rt, &ly->attn_output, tp->dsa_o_heads, attn_out, VO, D, T, 0.0f, l, LW_O);
        }

        for (size_t i = 0; i < (size_t)T * (size_t)D; i++) prefix[i] += attn_out[i];
        free(attn_out);
        memcpy(tp->prefix_mid, prefix, (size_t)T * (size_t)D * sizeof(float));

        if (s->attn_res_block_size > 0) {
            km_attn_res_mix_cpu(prefix, blocks, num_res_blocks, max_blk,
                                (const float *)ly->ffn_res_norm.host, &ly->ffn_res_proj,
                                tp->h_ffn_in, s->rms_eps, D, T);
            km_rmsnorm_cpu(tp->h_ffn_in, (const float *)ly->ffn_norm.host, tp->x_ffn_norm, s->rms_eps, D, T);
        } else {
            memcpy(tp->h_ffn_in, prefix, (size_t)T * (size_t)D * sizeof(float));
            km_rmsnorm_cpu(tp->h_ffn_in, (const float *)ly->ffn_norm.host, tp->x_ffn_norm, s->rms_eps, D, T);
        }

        float *mlp_out = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
        if (ly->ffn == 'D') {
            int FF = s->n_ff_dense;
            tp->ffn_width = FF;
            tp->ffn_g   = (float *)calloc((size_t)T * (size_t)FF, sizeof(float));
            tp->ffn_u   = (float *)calloc((size_t)T * (size_t)FF, sizeof(float));
            tp->ffn_mid = (float *)calloc((size_t)T * (size_t)FF, sizeof(float));
            (void)km_matvec(m, rt, &ly->ffn_gate, tp->x_ffn_norm, tp->ffn_g, D, FF, T, 0.0f, l, LW_GATE);
            (void)km_matvec(m, rt, &ly->ffn_up,   tp->x_ffn_norm, tp->ffn_u, D, FF, T, 0.0f, l, LW_UP);
            for (size_t i = 0; i < (size_t)T * (size_t)FF; i++)
                tp->ffn_mid[i] = km_situ_elem(tp->ffn_g[i], tp->ffn_u[i], s->situ_beta, s->situ_linear_beta, NULL, NULL);
            (void)km_matvec(m, rt, &ly->ffn_down, tp->ffn_mid, mlp_out, FF, D, T, 0.0f, l, LW_DOWN);
        } else {
            int E = s->n_expert, K = s->n_expert_used;
            int exp_in = s->moe_latent > 0 ? s->moe_latent : D;
            const uint16_t *pl = &s->perm[l * E];
            for (int slot = 0; slot < E; slot++) inv_perm[pl[slot]] = (uint16_t)slot;

            tp->moe_slots   = (int *)malloc((size_t)T * (size_t)K * sizeof(int));
            tp->moe_orig_e  = (int *)malloc((size_t)T * (size_t)K * sizeof(int));
            tp->moe_raw_p   = (float *)calloc((size_t)T * (size_t)K, sizeof(float));
            tp->moe_weights = (float *)calloc((size_t)T * (size_t)K, sizeof(float));
            tp->moe_z_lat   = (float *)calloc((size_t)T * (size_t)exp_in, sizeof(float));
            tp->moe_lat_sum = (float *)calloc((size_t)T * (size_t)exp_in, sizeof(float));
            tp->moe_lat_norm = (float *)calloc((size_t)T * (size_t)exp_in, sizeof(float));

            float *gl = (float *)calloc((size_t)T * (size_t)E, sizeof(float));
            (void)km_matvec(m, rt, &ly->ffn_gate_inp, tp->x_ffn_norm, gl, D, E, T, 0.0f, -1, -1);
            if (s->moe_latent > 0)
                (void)km_matvec(m, rt, &ly->ffn_latent_down, tp->x_ffn_norm, tp->moe_z_lat, D, exp_in, T, 0.0f, -1, -1);
            else
                memcpy(tp->moe_z_lat, tp->x_ffn_norm, (size_t)T * (size_t)D * sizeof(float));

            const float *bias = (const float *)ly->exp_probs_b.host;
            float *mid_tmp = (float *)malloc((size_t)s->n_ff_exp * sizeof(float));
            int file_hot = (int)s->file_hot[l];
            size_t raw_c_tot = (size_t)(s->cold_w1_bytes + s->cold_w3_bytes + s->cold_w2_bytes);
            uint8_t *rans_tmp = (s->cold_rans && raw_c_tot > 0) ? (uint8_t *)malloc(raw_c_tot) : NULL;

            for (int t = 0; t < T; t++) {
                int top_e[64]; float top_sel[64]; float top_raw[64];
                for (int i = 0; i < K; i++) { top_e[i] = -1; top_sel[i] = -1e30f; top_raw[i] = 0.0f; }
                for (int e = 0; e < E; e++) {
                    float rp = km_sigmoid(gl[(size_t)t * (size_t)E + e]);
                    float sp = rp + bias[e];
                    if (sp > top_sel[K - 1]) {
                        int p = K - 1;
                        while (p > 0 && sp > top_sel[p - 1]) {
                            top_sel[p] = top_sel[p - 1]; top_raw[p] = top_raw[p - 1]; top_e[p] = top_e[p - 1]; p--;
                        }
                        top_sel[p] = sp; top_raw[p] = rp; top_e[p] = e;
                    }
                }
                float wn = 1.0f;
                if (s->expert_weights_norm) {
                    float sr = 0.0f;
                    for (int i = 0; i < K; i++) sr += top_raw[i];
                    if (sr > 1e-20f) wn = 1.0f / sr;
                }
                for (int i = 0; i < K; i++) {
                    int slot = (int)inv_perm[top_e[i]];
                    float wi = top_raw[i] * wn * s->routed_scale;
                    tp->moe_slots[t * K + i]   = slot;
                    tp->moe_orig_e[t * K + i]  = top_e[i];
                    tp->moe_raw_p[t * K + i]   = top_raw[i];
                    tp->moe_weights[t * K + i] = wi;
                    const uint8_t *w1, *w3, *w2;
                    int qt;
                    if (slot < file_hot) {
                        qt = (int)s->hot_exp_type[l];
                        size_t w1_b = ggml_row_size(qt, (int64_t)exp_in) * (size_t)s->n_ff_exp;
                        size_t w2_b = ggml_row_size(qt, (int64_t)s->n_ff_exp) * (size_t)exp_in;
                        const uint8_t *gu = ly->exps_gate_up_hot.host + (size_t)slot * (2u * w1_b);
                        w1 = gu; w3 = gu + w1_b;
                        w2 = ly->exps_down_hot.host + (size_t)slot * w2_b;
                    } else {
                        qt = (int)s->cold_exp_type[l];
                        uint64_t rel_off = 0ULL; uint32_t req_len = 0u;
                        km_cold_capsule_loc(s, l, slot - file_hot, &rel_off, &req_len);
                        const uint8_t *rec = ly->exps_cold_bundle.host + rel_off;
                        if (s->cold_rans) {
                            if (!rans_tmp ||
                                !km_rans_decode_capsule_cpu(rec, (size_t)req_len, raw_c_tot, rans_tmp, m->tp)) {
                                free(rans_tmp); free(mid_tmp); free(gl); free(mlp_out);
                                bwd_ok = false;
                                goto cleanup;
                            }
                            rec = rans_tmp;
                        }
                        w1 = rec; w3 = rec + s->cold_w1_bytes; w2 = rec + s->cold_w1_bytes + s->cold_w3_bytes;
                    }
                    km_eval_one_expert_cpu(w1, w3, w2, qt, tp->moe_z_lat + (size_t)t * (size_t)exp_in,
                                           exp_in, s->n_ff_exp, s->situ_beta, s->situ_linear_beta,
                                           wi, tp->moe_lat_sum + (size_t)t * (size_t)exp_in, mid_tmp);
                }
            }
            free(rans_tmp);
            free(mid_tmp); free(gl);

            if (s->moe_latent > 0) {
                if (s->latent_use_norm)
                    km_rmsnorm_cpu(tp->moe_lat_sum, (const float *)ly->ffn_latent_norm.host,
                                   tp->moe_lat_norm, s->rms_eps, exp_in, T);
                else
                    memcpy(tp->moe_lat_norm, tp->moe_lat_sum, (size_t)T * (size_t)exp_in * sizeof(float));
                (void)km_matvec(m, rt, &ly->ffn_latent_up, tp->moe_lat_norm, mlp_out, exp_in, D, T, 0.0f, -1, -1);
            } else {
                memcpy(mlp_out, tp->moe_lat_sum, (size_t)T * (size_t)D * sizeof(float));
            }

            if (s->n_ff_shexp > 0) {
                int SH = s->n_ff_shexp;
                tp->ffn_width = SH;
                tp->ffn_g   = (float *)calloc((size_t)T * (size_t)SH, sizeof(float));
                tp->ffn_u   = (float *)calloc((size_t)T * (size_t)SH, sizeof(float));
                tp->ffn_mid = (float *)calloc((size_t)T * (size_t)SH, sizeof(float));
                (void)km_matvec(m, rt, &ly->ffn_gate_shexp, tp->x_ffn_norm, tp->ffn_g, D, SH, T, 0.0f, l, LW_GATE);
                (void)km_matvec(m, rt, &ly->ffn_up_shexp,   tp->x_ffn_norm, tp->ffn_u, D, SH, T, 0.0f, l, LW_UP);
                for (size_t i = 0; i < (size_t)T * (size_t)SH; i++)
                    tp->ffn_mid[i] = km_situ_elem(tp->ffn_g[i], tp->ffn_u[i], s->situ_beta, s->situ_linear_beta, NULL, NULL);
                (void)km_matvec(m, rt, &ly->ffn_down_shexp, tp->ffn_mid, mlp_out, SH, D, T, 1.0f, l, LW_DOWN);
            }
        }

        for (size_t i = 0; i < (size_t)T * (size_t)D; i++) prefix[i] += mlp_out[i];
        free(mlp_out);
    }

    // ---------------- HEAD & CROSS-ENTROPY LOSS + d_prefix ----------------
    h_out  = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    x_out  = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    logits = (float *)calloc((size_t)T * (size_t)s->n_vocab, sizeof(float));
    d_log  = (float *)calloc((size_t)T * (size_t)s->n_vocab, sizeof(float));
    dx_out = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    dh_out = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    d_pref = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    d_blks = (float *)calloc((size_t)T * (size_t)max_blk * (size_t)D, sizeof(float));

    if (s->attn_res_block_size > 0) {
        km_attn_res_mix_cpu(prefix, blocks, num_res_blocks, max_blk,
                            (const float *)rt->out_attn_res_norm.host, &rt->out_attn_res_proj,
                            h_out, s->rms_eps, D, T);
    } else {
        memcpy(h_out, prefix, (size_t)T * (size_t)D * sizeof(float));
    }
    km_rmsnorm_cpu(h_out, (const float *)rt->output_norm.host, x_out, s->rms_eps, D, T);
    (void)km_matvec(m, rt, &rt->output, x_out, logits, D, s->n_vocab, T, 0.0f, -1, -1);
    if (logits_out) {
        memcpy(logits_out, logits, (size_t)T * (size_t)s->n_vocab * sizeof(float));
    }
    if (!do_bwd) goto cleanup;

    double total_loss = 0.0;
    for (int t = 0; t < T - 1; t++) {
        float pw = pos_w ? pos_w[t] : 1.0f;
        if (pw == 0.0f) continue;
        const float *lt = logits + (size_t)t * (size_t)s->n_vocab;
        float *dl = d_log + (size_t)t * (size_t)s->n_vocab;
        float mx = lt[0];
        for (int v = 1; v < s->n_vocab; v++) if (lt[v] > mx) mx = lt[v];
        double denom = 0.0;
        for (int v = 0; v < s->n_vocab; v++) {
            float e = p_expf(lt[v] - mx);
            dl[v] = e;
            denom += (double)e;
        }
        int32_t target = toks[t + 1];
        total_loss += (double)pw * (model_strict_log_d(denom) - ((double)lt[target] - (double)mx));
        float inv_d = (float)(1.0 / denom);
        for (int v = 0; v < s->n_vocab; v++)
            dl[v] = pw * (dl[v] * inv_d - (v == target ? 1.0f : 0.0f));
    }
    if (loss_out) *loss_out = total_loss;

    // Backprop through output.weight -> output_norm -> output_attn_res
    (void)model_matvec_t_add(m, rt->output.t, d_log, dx_out, D, s->n_vocab, T);
    km_rmsnorm_bwd(h_out, (const float *)rt->output_norm.host, dx_out, dh_out, s->rms_eps, D, T);
    if (s->attn_res_block_size > 0) {
        km_attn_res_bwd(prefix, blocks, num_res_blocks, max_blk,
                        (const float *)rt->out_attn_res_norm.host, &rt->out_attn_res_proj,
                        dh_out, d_pref, d_blks, s->rms_eps, D, T);
    } else {
        memcpy(d_pref, dh_out, (size_t)T * (size_t)D * sizeof(float));
    }

    // ---------------- REVERSE LAYER WALK ----------------
    for (int l = L - 1; l >= 0; l--) {
        km_layer *ly = &rt->layers[l];
        km_bwd_layer_tape *tp = &tape[l];

        // 1. Backprop through FFN / LatentMoE (d_mlp_out == d_pref)
        float *dx_ffn = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
        float *dh_ffn = (float *)calloc((size_t)T * (size_t)D, sizeof(float));

        if (ly->ffn == 'D') {
            int FF = tp->ffn_width;
            float *d_mid = (float *)calloc((size_t)T * (size_t)FF, sizeof(float));
            float *d_g   = (float *)calloc((size_t)T * (size_t)FF, sizeof(float));
            float *d_u   = (float *)calloc((size_t)T * (size_t)FF, sizeof(float));
            (void)model_lora_site_backward(m, l, LW_DOWN, ly->ffn_down.t, tp->ffn_mid, d_pref, d_mid, FF, D, T);
            for (size_t i = 0; i < (size_t)T * (size_t)FF; i++) {
                float dg, du;
                (void)km_situ_elem(tp->ffn_g[i], tp->ffn_u[i], s->situ_beta, s->situ_linear_beta, &dg, &du);
                d_g[i] = d_mid[i] * dg;
                d_u[i] = d_mid[i] * du;
            }
            (void)model_lora_site_backward(m, l, LW_GATE, ly->ffn_gate.t, tp->x_ffn_norm, d_g, dx_ffn, D, FF, T);
            (void)model_lora_site_backward(m, l, LW_UP,   ly->ffn_up.t,   tp->x_ffn_norm, d_u, dx_ffn, D, FF, T);
            free(d_mid); free(d_g); free(d_u);
        } else {
            if (s->n_ff_shexp > 0) {
                int SH = tp->ffn_width;
                float *d_mid = (float *)calloc((size_t)T * (size_t)SH, sizeof(float));
                float *d_g   = (float *)calloc((size_t)T * (size_t)SH, sizeof(float));
                float *d_u   = (float *)calloc((size_t)T * (size_t)SH, sizeof(float));
                (void)model_lora_site_backward(m, l, LW_DOWN, ly->ffn_down_shexp.t, tp->ffn_mid, d_pref, d_mid, SH, D, T);
                for (size_t i = 0; i < (size_t)T * (size_t)SH; i++) {
                    float dg, du;
                    (void)km_situ_elem(tp->ffn_g[i], tp->ffn_u[i], s->situ_beta, s->situ_linear_beta, &dg, &du);
                    d_g[i] = d_mid[i] * dg;
                    d_u[i] = d_mid[i] * du;
                }
                (void)model_lora_site_backward(m, l, LW_GATE, ly->ffn_gate_shexp.t, tp->x_ffn_norm, d_g, dx_ffn, D, SH, T);
                (void)model_lora_site_backward(m, l, LW_UP,   ly->ffn_up_shexp.t,   tp->x_ffn_norm, d_u, dx_ffn, D, SH, T);
                free(d_mid); free(d_g); free(d_u);
            }
            // Frozen routed experts transposed Jacobian (router top-k treated piecewise constant)
            int exp_in = s->moe_latent > 0 ? s->moe_latent : D;
            float *d_lat_n = (float *)calloc((size_t)T * (size_t)exp_in, sizeof(float));
            float *d_lat_s = (float *)calloc((size_t)T * (size_t)exp_in, sizeof(float));
            float *dz_lat  = (float *)calloc((size_t)T * (size_t)exp_in, sizeof(float));
            if (s->moe_latent > 0) {
                (void)model_matvec_t_add(m, ly->ffn_latent_up.t, d_pref, d_lat_n, exp_in, D, T);
                if (s->latent_use_norm)
                    km_rmsnorm_bwd(tp->moe_lat_sum, (const float *)ly->ffn_latent_norm.host,
                                   d_lat_n, d_lat_s, s->rms_eps, exp_in, T);
                else
                    memcpy(d_lat_s, d_lat_n, (size_t)T * (size_t)exp_in * sizeof(float));
            } else {
                memcpy(d_lat_s, d_pref, (size_t)T * (size_t)D * sizeof(float));
            }

            int E = s->n_expert, K = s->n_expert_used, NFF = s->n_ff_exp, file_hot = (int)s->file_hot[l];
            float *d_gl   = (float *)calloc((size_t)T * (size_t)E, sizeof(float));
            float *g_tmp  = (float *)malloc((size_t)NFF * sizeof(float));
            float *u_tmp  = (float *)malloc((size_t)NFF * sizeof(float));
            float *m_tmp  = (float *)malloc((size_t)NFF * sizeof(float));
            float *dm_tmp = (float *)malloc((size_t)NFF * sizeof(float));
            float *wr_tmp = (float *)malloc((size_t)(exp_in > NFF ? exp_in : NFF) * sizeof(float));
            size_t raw_cb_bwd = (size_t)(s->cold_w1_bytes + s->cold_w3_bytes + s->cold_w2_bytes);
            uint8_t *rans_bwd_tmp = (s->cold_rans && raw_cb_bwd > 0) ? (uint8_t *)malloc(raw_cb_bwd) : NULL;

            for (int t = 0; t < T; t++) {
                const float *zt = tp->moe_z_lat + (size_t)t * (size_t)exp_in;
                const float *dy_l = d_lat_s + (size_t)t * (size_t)exp_in;
                float *dzt = dz_lat + (size_t)t * (size_t)exp_in;
                double dw_raw[64];
                double sum_p = 0.0, sum_w_dw = 0.0;
                for (int i = 0; i < K; i++) {
                    int slot = tp->moe_slots[t * K + i];
                    float wi = tp->moe_weights[t * K + i];
                    float pi = tp->moe_raw_p[t * K + i];
                    sum_p += (double)pi;
                    const uint8_t *w1, *w3, *w2;
                    int qt;
                    if (slot < file_hot) {
                        qt = (int)s->hot_exp_type[l];
                        size_t w1_b = ggml_row_size(qt, (int64_t)exp_in) * (size_t)NFF;
                        size_t w2_b = ggml_row_size(qt, (int64_t)NFF) * (size_t)exp_in;
                        const uint8_t *gu = ly->exps_gate_up_hot.host + (size_t)slot * (2u * w1_b);
                        w1 = gu; w3 = gu + w1_b;
                        w2 = ly->exps_down_hot.host + (size_t)slot * w2_b;
                    } else {
                        qt = (int)s->cold_exp_type[l];
                        uint64_t rel_off = 0ULL; uint32_t req_len = 0u;
                        km_cold_capsule_loc(s, l, slot - file_hot, &rel_off, &req_len);
                        const uint8_t *rec = ly->exps_cold_bundle.host + rel_off;
                        if (s->cold_rans) {
                            if (!rans_bwd_tmp ||
                                !km_rans_decode_capsule_cpu(rec, (size_t)req_len, raw_cb_bwd, rans_bwd_tmp, m->tp)) {
                                free(rans_bwd_tmp);
                                free(g_tmp); free(u_tmp); free(m_tmp); free(dm_tmp); free(wr_tmp);
                                free(d_gl); free(d_lat_n); free(d_lat_s); free(dz_lat);
                                free(dx_ffn); free(dh_ffn);
                                bwd_ok = false;
                                goto cleanup;
                            }
                            rec = rans_bwd_tmp;
                        }
                        w1 = rec; w3 = rec + s->cold_w1_bytes; w2 = rec + s->cold_w1_bytes + s->cold_w3_bytes;
                    }
                    size_t rb_in = km_exp_row_bytes(qt, exp_in);
                    size_t rb_ff = km_exp_row_bytes(qt, NFF);
                    for (int r = 0; r < NFF; r++) {
                        g_tmp[r] = km_exp_vec_dot_single(qt, w1 + (size_t)r * rb_in, zt, exp_in);
                        u_tmp[r] = km_exp_vec_dot_single(qt, w3 + (size_t)r * rb_in, zt, exp_in);
                        m_tmp[r] = km_situ_elem(g_tmp[r], u_tmp[r], s->situ_beta, s->situ_linear_beta, NULL, NULL);
                        dm_tmp[r] = 0.0f;
                    }
                    double dot_dy_ey = 0.0;
                    for (int r = 0; r < exp_in; r++) {
                        float ey_r = km_exp_vec_dot_single(qt, w2 + (size_t)r * rb_ff, m_tmp, NFF);
                        dot_dy_ey += (double)dy_l[r] * (double)ey_r;
                        float dyr = wi * dy_l[r];
                        km_exp_dequant_row(qt, w2 + (size_t)r * rb_ff, wr_tmp, NFF);
                        for (int c = 0; c < NFF; c++) dm_tmp[c] += dyr * wr_tmp[c];
                    }
                    dw_raw[i] = dot_dy_ey;
                    sum_w_dw += (double)wi * dot_dy_ey;
                    for (int r = 0; r < NFF; r++) {
                        float dg, du;
                        (void)km_situ_elem(g_tmp[r], u_tmp[r], s->situ_beta, s->situ_linear_beta, &dg, &du);
                        float dgr = dm_tmp[r] * dg, dur = dm_tmp[r] * du;
                        km_exp_dequant_row(qt, w1 + (size_t)r * rb_in, wr_tmp, exp_in);
                        for (int c = 0; c < exp_in; c++) dzt[c] += dgr * wr_tmp[c];
                        km_exp_dequant_row(qt, w3 + (size_t)r * rb_in, wr_tmp, exp_in);
                        for (int c = 0; c < exp_in; c++) dzt[c] += dur * wr_tmp[c];
                    }
                }
                for (int i = 0; i < K; i++) {
                    int orig_e = tp->moe_orig_e[t * K + i];
                    double pi = (double)tp->moe_raw_p[t * K + i];
                    double dp = s->expert_weights_norm && sum_p > 1e-20
                              ? (((double)s->routed_scale * dw_raw[i] - sum_w_dw) / sum_p)
                              : ((double)s->routed_scale * dw_raw[i]);
                    d_gl[(size_t)t * (size_t)E + (size_t)orig_e] = (float)(dp * pi * (1.0 - pi));
                }
            }
            free(rans_bwd_tmp);
            free(g_tmp); free(u_tmp); free(m_tmp); free(dm_tmp); free(wr_tmp);
            (void)model_matvec_t_add(m, ly->ffn_gate_inp.t, d_gl, dx_ffn, D, E, T);
            free(d_gl);
            if (s->moe_latent > 0)
                (void)model_matvec_t_add(m, ly->ffn_latent_down.t, dz_lat, dx_ffn, D, exp_in, T);
            else
                for (size_t i = 0; i < (size_t)T * (size_t)D; i++) dx_ffn[i] += dz_lat[i];
            free(d_lat_n); free(d_lat_s); free(dz_lat);
        }

        km_rmsnorm_bwd(tp->h_ffn_in, (const float *)ly->ffn_norm.host, dx_ffn, dh_ffn, s->rms_eps, D, T);
        if (s->attn_res_block_size > 0) {
            // Reconstruct blocks present at post-attn AttnRes
            float *blks_post = (float *)malloc((size_t)T * (size_t)max_blk * (size_t)D * sizeof(float));
            memcpy(blks_post, tp->blocks_in, (size_t)T * (size_t)max_blk * (size_t)D * sizeof(float));
            if (tp->wrote_blk) {
                for (int t = 0; t < T; t++)
                    memcpy(blks_post + ((size_t)t * (size_t)max_blk + (size_t)tp->n_blk_pre) * (size_t)D,
                           tp->prefix_in + (size_t)t * (size_t)D, (size_t)D * sizeof(float));
            }
            km_attn_res_bwd(tp->prefix_mid, blks_post, tp->n_blk_post, max_blk,
                            (const float *)ly->ffn_res_norm.host, &ly->ffn_res_proj,
                            dh_ffn, d_pref, d_blks, s->rms_eps, D, T);
            free(blks_post);
        } else {
            for (size_t i = 0; i < (size_t)T * (size_t)D; i++) d_pref[i] += dh_ffn[i];
        }
        free(dx_ffn); free(dh_ffn);

        // 2. Backprop through Token Mixer (d_attn_out == d_pref)
        float *dx_attn = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
        float *dh_attn = (float *)calloc((size_t)T * (size_t)D, sizeof(float));

        if (ly->mixer == 'K') {
            int H = s->kda_heads, HD = s->kda_head_dim, KD = H * HD, CK = s->kda_conv_k, GR = s->kda_gate_rank;
            float *do_gat = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            float *do_pre = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            float *dg_out = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            float *dq_c   = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            float *dk_c   = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            float *dv_c   = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            float *draw_g = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            float *draw_b = (float *)calloc((size_t)T * (size_t)H,  sizeof(float));
            float *d_S    = (float *)calloc((size_t)(H * HD * HD),  sizeof(float));

            (void)model_lora_site_backward(m, l, LW_O, ly->kda_o.t, tp->kda_o_gated, d_pref, do_gat, KD, D, T);

            const float *on_w  = (const float *)ly->kda_o_norm.host;
            const float *dt_b  = (const float *)ly->kda_dt_bias.host;
            const float *a_log = (const float *)ly->kda_a_log.host;
            bool use_lb = s->kda_gate_lower_bound < 0.0f;
            float inv_sqrt_hd = 1.0f / sqrtf((float)HD);

            // Reverse time recurrence t = T - 1 .. 0
            for (int t = T - 1; t >= 0; t--) {
                const float *S_prev = tp->kda_S_hist + (size_t)t * (size_t)(H * HD * HD);
                const float *S_next = tp->kda_S_hist + (size_t)(t + 1) * (size_t)(H * HD * HD);
                for (int h = 0; h < H; h++) {
                    const float *opre = tp->kda_o_pre_gate + (size_t)t * (size_t)KD + h * HD;
                    const float *goh  = tp->kda_g_out      + (size_t)t * (size_t)KD + h * HD;
                    const float *dog  = do_gat             + (size_t)t * (size_t)KD + h * HD;
                    float       *dop  = do_pre             + (size_t)t * (size_t)KD + h * HD;
                    float       *dgo  = dg_out             + (size_t)t * (size_t)KD + h * HD;

                    double oss = 0.0;
                    for (int i = 0; i < HD; i++) oss += (double)opre[i] * (double)opre[i];
                    double var_e = oss / (double)HD + (double)s->rms_eps;
                    double o_inv = 1.0 / sqrt(var_e);
                    double dot_wx = 0.0;
                    double dy_norm[128];
                    for (int i = 0; i < HD; i++) {
                        float sg = km_sigmoid(goh[i]);
                        double normed_w = (double)opre[i] * o_inv * (double)on_w[i];
                        dgo[i] = (float)((double)dog[i] * normed_w * (double)sg * (double)(1.0f - sg));
                        dy_norm[i] = (double)dog[i] * (double)sg * (double)on_w[i];
                        dot_wx += dy_norm[i] * (double)opre[i];
                    }
                    double c_o = dot_wx / ((double)HD * var_e);
                    for (int i = 0; i < HD; i++)
                        dop[i] = (float)(o_inv * (dy_norm[i] - (double)opre[i] * c_o));

                    const float *qh = tp->kda_q_c   + (size_t)t * (size_t)KD + h * HD;
                    const float *kh = tp->kda_k_c   + (size_t)t * (size_t)KD + h * HD;
                    const float *vh = tp->kda_v_c   + (size_t)t * (size_t)KD + h * HD;
                    const float *gh = tp->kda_raw_g + (size_t)t * (size_t)KD + h * HD;
                    float q2 = 0.0f, k2 = 0.0f;
                    for (int j = 0; j < HD; j++) { q2 += qh[j] * qh[j]; k2 += kh[j] * kh[j]; }
                    float q_inv = (1.0f / sqrtf(q2 + 1e-6f)) * inv_sqrt_hd;
                    float k_inv = 1.0f / sqrtf(k2 + 1e-6f);
                    float A = p_expf(a_log[h]);
                    float rb_v = tp->kda_raw_b[(size_t)t * (size_t)H + h];
                    float beta = km_sigmoid(rb_v);

                    float qn[128], kn[128], eg[128], dgate_dgi[128];
                    for (int j = 0; j < HD; j++) {
                        qn[j] = qh[j] * q_inv;
                        kn[j] = kh[j] * k_inv;
                        float gi = gh[j] + dt_b[h * HD + j];
                        if (use_lb) {
                            float sg = km_sigmoid(A * gi);
                            eg[j] = p_expf(s->kda_gate_lower_bound * sg);
                            dgate_dgi[j] = s->kda_gate_lower_bound * A * sg * (1.0f - sg);
                        } else {
                            float sg = km_sigmoid(gi);
                            eg[j] = p_expf(-A * km_softplus(gi));
                            dgate_dgi[j] = -A * sg;
                        }
                    }

                    const float *Sp = S_prev + (size_t)h * (size_t)(HD * HD);
                    const float *Sn = S_next + (size_t)h * (size_t)(HD * HD);
                    float *dSh = d_S + (size_t)h * (size_t)(HD * HD);

                    float dqn[128], dkn[128], deg[128];
                    memset(dqn, 0, sizeof(dqn));
                    memset(dkn, 0, sizeof(dkn));
                    memset(deg, 0, sizeof(deg));
                    float dbeta = 0.0f;
                    float *dvc = dv_c + (size_t)t * (size_t)KD + h * HD;

                    for (int i = 0; i < HD; i++) {
                        for (int j = 0; j < HD; j++) {
                            dSh[i * HD + j] += dop[i] * qn[j];
                            dqn[j]          += dop[i] * Sn[i * HD + j];
                        }
                        float dot_k = 0.0f;
                        for (int j = 0; j < HD; j++) dot_k += (Sp[i * HD + j] * eg[j]) * kn[j];
                        float diff = vh[i] - dot_k;
                        float corr = beta * diff;
                        float dcorr = 0.0f;
                        for (int j = 0; j < HD; j++) {
                            float ds = dSh[i * HD + j];
                            dcorr   += ds * kn[j];
                            dkn[j]  += ds * corr;
                        }
                        dbeta  += dcorr * diff;
                        dvc[i] += dcorr * beta;
                        float d_dot_k = -dcorr * beta;
                        for (int j = 0; j < HD; j++) {
                            float d_sdec = dSh[i * HD + j] + d_dot_k * kn[j];
                            dkn[j] += d_dot_k * (Sp[i * HD + j] * eg[j]);
                            deg[j] += d_sdec * Sp[i * HD + j];
                            dSh[i * HD + j] = d_sdec * eg[j];
                        }
                    }

                    draw_b[(size_t)t * (size_t)H + h] = dbeta * beta * (1.0f - beta);
                    float *drg = draw_g + (size_t)t * (size_t)KD + h * HD;
                    for (int j = 0; j < HD; j++) drg[j] = deg[j] * eg[j] * dgate_dgi[j];

                    // L2 norm backward for q and k
                    double dot_q = 0.0, dot_k = 0.0;
                    for (int j = 0; j < HD; j++) {
                        dot_q += (double)dqn[j] * (double)qh[j];
                        dot_k += (double)dkn[j] * (double)kh[j];
                    }
                    double q_den = (double)q2 + 1e-6;
                    double k_den = (double)k2 + 1e-6;
                    float *dqc = dq_c + (size_t)t * (size_t)KD + h * HD;
                    float *dkc = dk_c + (size_t)t * (size_t)KD + h * HD;
                    for (int j = 0; j < HD; j++) {
                        dqc[j] = (float)((double)q_inv * ((double)dqn[j] - (double)qh[j] * (dot_q / q_den)));
                        dkc[j] = (float)((double)k_inv * ((double)dkn[j] - (double)kh[j] * (dot_k / k_den)));
                    }
                }
            }

            // ShortConv(K=4) + SiLU backward
            float *dq_raw = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            float *dk_raw = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            float *dv_raw = (float *)calloc((size_t)T * (size_t)KD, sizeof(float));
            const float *wq = (const float *)ly->kda_q_conv.host;
            const float *wk = (const float *)ly->kda_k_conv.host;
            const float *wv = (const float *)ly->kda_v_conv.host;
            for (int t = 0; t < T; t++) {
                for (int d = 0; d < KD; d++) {
                    float aq = 0.0f, ak = 0.0f, av = 0.0f;
                    for (int hk = 0; hk < CK; hk++) {
                        int ts = t - (CK - 1 - hk);
                        if (ts >= 0) {
                            aq += wq[(size_t)d * (size_t)CK + (size_t)hk] * tp->kda_q_raw[(size_t)ts * (size_t)KD + (size_t)d];
                            ak += wk[(size_t)d * (size_t)CK + (size_t)hk] * tp->kda_k_raw[(size_t)ts * (size_t)KD + (size_t)d];
                            av += wv[(size_t)d * (size_t)CK + (size_t)hk] * tp->kda_v_raw[(size_t)ts * (size_t)KD + (size_t)d];
                        }
                    }
                    float sq = km_sigmoid(aq), sk = km_sigmoid(ak), sv = km_sigmoid(av);
                    float daq = dq_c[(size_t)t * (size_t)KD + (size_t)d] * (sq + aq * sq * (1.0f - sq));
                    float dak = dk_c[(size_t)t * (size_t)KD + (size_t)d] * (sk + ak * sk * (1.0f - sk));
                    float dav = dv_c[(size_t)t * (size_t)KD + (size_t)d] * (sv + av * sv * (1.0f - sv));
                    for (int hk = 0; hk < CK; hk++) {
                        int ts = t - (CK - 1 - hk);
                        if (ts >= 0) {
                            dq_raw[(size_t)ts * (size_t)KD + (size_t)d] += daq * wq[(size_t)d * (size_t)CK + (size_t)hk];
                            dk_raw[(size_t)ts * (size_t)KD + (size_t)d] += dak * wk[(size_t)d * (size_t)CK + (size_t)hk];
                            dv_raw[(size_t)ts * (size_t)KD + (size_t)d] += dav * wv[(size_t)d * (size_t)CK + (size_t)hk];
                        }
                    }
                }
            }

            float *dfa = (float *)calloc((size_t)T * (size_t)GR, sizeof(float));
            (void)model_lora_site_backward(m, l, LW_Q,     ly->kda_q.t,  tp->x_attn_norm, dq_raw, dx_attn, D,  KD, T);
            (void)model_lora_site_backward(m, l, LW_K,     ly->kda_k.t,  tp->x_attn_norm, dk_raw, dx_attn, D,  KD, T);
            (void)model_lora_site_backward(m, l, LW_V,     ly->kda_v.t,  tp->x_attn_norm, dv_raw, dx_attn, D,  KD, T);
            (void)model_lora_site_backward(m, l, LW_ALPHA, ly->kda_fb.t, tp->kda_fa,      draw_g, dfa,     GR, KD, T);
            (void)model_matvec_t_add(m, ly->kda_fa.t, dfa, dx_attn, D, GR, T);
            (void)model_lora_site_backward(m, l, LW_BETA,  ly->kda_b.t,  tp->x_attn_norm, draw_b, dx_attn, D,  H,  T);
            (void)model_lora_site_backward(m, l, LW_ZGATE, ly->kda_g.t,  tp->x_attn_norm, dg_out, dx_attn, D,  KD, T);

            free(dfa); free(dq_raw); free(dk_raw); free(dv_raw);
            free(do_gat); free(do_pre); free(dg_out);
            free(dq_c); free(dk_c); free(dv_c); free(draw_g); free(draw_b); free(d_S);
        } else {
            // Gated DSA backward
            int H = s->n_head, D_no = s->qk_nope_dim, D_pe = s->qk_rope_dim, D_qk = D_no + D_pe;
            int D_v = s->v_head_dim, QL = s->q_lora_rank, KVL = s->kv_lora_rank, KVTOT = KVL + D_pe;
            int VO = H * D_v;

            float *do_heads = (float *)calloc((size_t)T * (size_t)VO, sizeof(float));
            float *do_pre   = (float *)calloc((size_t)T * (size_t)VO, sizeof(float));
            float *dg_raw   = (float *)calloc((size_t)T * (size_t)VO, sizeof(float));
            float *dq_all   = (float *)calloc((size_t)T * (size_t)(H * D_qk), sizeof(float));
            float *dkv_cn   = (float *)calloc((size_t)T * (size_t)KVL, sizeof(float));
            float *dkv_a    = (float *)calloc((size_t)T * (size_t)KVTOT, sizeof(float));
            float *dq_res   = (float *)calloc((size_t)T * (size_t)QL, sizeof(float));
            float *dq_a     = (float *)calloc((size_t)T * (size_t)QL, sizeof(float));

            (void)model_lora_site_backward(m, l, LW_O, ly->attn_output.t, tp->dsa_o_heads, d_pref, do_heads, VO, D, T);

            for (size_t i = 0; i < (size_t)T * (size_t)VO; i++) {
                if (s->mla_use_output_gate) {
                    float sg = km_sigmoid(tp->dsa_g_raw[i]);
                    do_pre[i] = do_heads[i] * sg;
                    dg_raw[i] = do_heads[i] * tp->dsa_o_pre_gate[i] * sg * (1.0f - sg);
                } else {
                    do_pre[i] = do_heads[i];
                }
            }

            size_t kvb_rb = ggml_row_size(ly->attn_kv_b.type, (int64_t)KVL);
            float sm_scale = 1.0f / sqrtf((float)D_qk);
            float *row_tmp = (float *)malloc((size_t)KVL * sizeof(float));
            float *q_lat_h = (float *)malloc((size_t)KVL * sizeof(float));
            float *dq_lat  = (float *)malloc((size_t)KVL * sizeof(float));
            float *dctx    = (float *)malloc((size_t)KVL * sizeof(float));
            float *probs   = (float *)malloc((size_t)T * sizeof(float));
            float *dprobs  = (float *)malloc((size_t)T * sizeof(float));

            for (int t = 0; t < T; t++) {
                int sel_cnt = tp->dsa_sel_cnt[t];
                const int32_t *seli = tp->dsa_sel_idx + (size_t)t * (size_t)T;
                for (int h = 0; h < H; h++) {
                    const float *q_no = tp->dsa_q_all + (size_t)t * (size_t)(H * D_qk) + h * D_qk;
                    const float *q_pe = q_no + D_no;
                    float *dq_no = dq_all + (size_t)t * (size_t)(H * D_qk) + h * D_qk;
                    float *dq_pe = dq_no + D_no;
                    const uint8_t *wkb_h = ly->attn_kv_b.host + (size_t)(h * (D_no + D_v)) * kvb_rb;
                    const uint8_t *wvb_h = wkb_h + (size_t)D_no * kvb_rb;

                    memset(q_lat_h, 0, (size_t)KVL * sizeof(float));
                    for (int i = 0; i < D_no; i++) {
                        dequant_row(ly->attn_kv_b.type, wkb_h + (size_t)i * kvb_rb, row_tmp, KVL);
                        for (int d = 0; d < KVL; d++) q_lat_h[d] += q_no[i] * row_tmp[d];
                    }

                    float mx = -1e30f;
                    for (int ki = 0; ki < sel_cnt; ki++) {
                        int sp = seli[ki];
                        const float *kvc = tp->dsa_kv_cn + (size_t)sp * (size_t)KVL;
                        const float *kpe = tp->dsa_kv_a  + (size_t)sp * (size_t)KVTOT + KVL;
                        float dot = 0.0f;
                        for (int d = 0; d < KVL; d++)  dot += q_lat_h[d] * kvc[d];
                        for (int d = 0; d < D_pe; d++) dot += q_pe[d]    * kpe[d];
                        probs[ki] = dot * sm_scale;
                        if (probs[ki] > mx) mx = probs[ki];
                    }
                    float denom = 0.0f;
                    for (int ki = 0; ki < sel_cnt; ki++) { probs[ki] = p_expf(probs[ki] - mx); denom += probs[ki]; }
                    for (int ki = 0; ki < sel_cnt; ki++) probs[ki] /= denom;

                    // dctx = W_Vb^T @ do_pre[t, h]
                    memset(dctx, 0, (size_t)KVL * sizeof(float));
                    for (int j = 0; j < D_v; j++) {
                        float dy_v = do_pre[(size_t)t * (size_t)VO + h * D_v + j];
                        dequant_row(ly->attn_kv_b.type, wvb_h + (size_t)j * kvb_rb, row_tmp, KVL);
                        for (int d = 0; d < KVL; d++) dctx[d] += dy_v * row_tmp[d];
                    }

                    double sum_p_dp = 0.0;
                    for (int ki = 0; ki < sel_cnt; ki++) {
                        int sp = seli[ki];
                        const float *kvc = tp->dsa_kv_cn + (size_t)sp * (size_t)KVL;
                        float *dkvc = dkv_cn + (size_t)sp * (size_t)KVL;
                        float dp = 0.0f;
                        for (int d = 0; d < KVL; d++) {
                            dp += dctx[d] * kvc[d];
                            dkvc[d] += probs[ki] * dctx[d];
                        }
                        dprobs[ki] = dp;
                        sum_p_dp += (double)probs[ki] * (double)dp;
                    }

                    memset(dq_lat, 0, (size_t)KVL * sizeof(float));
                    for (int ki = 0; ki < sel_cnt; ki++) {
                        int sp = seli[ki];
                        const float *kvc = tp->dsa_kv_cn + (size_t)sp * (size_t)KVL;
                        const float *kpe = tp->dsa_kv_a  + (size_t)sp * (size_t)KVTOT + KVL;
                        float *dkvc = dkv_cn + (size_t)sp * (size_t)KVL;
                        float *dkpe = dkv_a  + (size_t)sp * (size_t)KVTOT + KVL;
                        float dlogit = (float)((double)probs[ki] * ((double)dprobs[ki] - sum_p_dp)) * sm_scale;
                        for (int d = 0; d < KVL; d++) {
                            dq_lat[d] += dlogit * kvc[d];
                            dkvc[d]   += dlogit * q_lat_h[d];
                        }
                        for (int d = 0; d < D_pe; d++) {
                            dq_pe[d] += dlogit * kpe[d];
                            dkpe[d]  += dlogit * q_pe[d];
                        }
                    }

                    for (int i = 0; i < D_no; i++) {
                        dequant_row(ly->attn_kv_b.type, wkb_h + (size_t)i * kvb_rb, row_tmp, KVL);
                        float s_dq = 0.0f;
                        for (int d = 0; d < KVL; d++) s_dq += dq_lat[d] * row_tmp[d];
                        dq_no[i] += s_dq;
                    }
                }
            }
            free(row_tmp); free(q_lat_h); free(dq_lat); free(dctx); free(probs); free(dprobs);

            for (int t = 0; t < T; t++) {
                km_rmsnorm_bwd(tp->dsa_kv_a + (size_t)t * (size_t)KVTOT,
                               (const float *)ly->attn_kv_a_norm.host,
                               dkv_cn + (size_t)t * (size_t)KVL,
                               dkv_a  + (size_t)t * (size_t)KVTOT, s->rms_eps, KVL, 1);
            }

            (void)model_matvec_t_add(m, ly->attn_q_b.t, dq_all, dq_res, QL, H * D_qk, T);
            km_rmsnorm_bwd(tp->dsa_q_a, (const float *)ly->attn_q_a_norm.host, dq_res, dq_a, s->rms_eps, QL, T);
            (void)model_lora_site_backward(m, l, LW_Q,   ly->attn_q_a.t,  tp->x_attn_norm, dq_a,  dx_attn, D, QL,    T);
            (void)model_lora_site_backward(m, l, LW_KVA, ly->attn_kv_a.t, tp->x_attn_norm, dkv_a, dx_attn, D, KVTOT, T);
            if (s->mla_use_output_gate)
                (void)model_lora_site_backward(m, l, LW_ZGATE, ly->attn_g.t, tp->x_attn_norm, dg_raw, dx_attn, D, VO, T);

            free(do_heads); free(do_pre); free(dg_raw); free(dq_all);
            free(dkv_cn); free(dkv_a); free(dq_res); free(dq_a);
        }

        km_rmsnorm_bwd(tp->h_attn_in, (const float *)ly->attn_norm.host, dx_attn, dh_attn, s->rms_eps, D, T);

        if (s->attn_res_block_size > 0) {
            float *d_pref_prev = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
            if (tp->wrote_blk) {
                // prefix was zeroed when written into blocks[n_blk_pre] -> d_pref from later does NOT
                // flow back through prefix, instead d_blks[n_blk_pre] flows into d_pref_prev!
                for (int t = 0; t < T; t++) {
                    float *db_slot = d_blks + ((size_t)t * (size_t)max_blk + (size_t)tp->n_blk_pre) * (size_t)D;
                    memcpy(d_pref_prev + (size_t)t * (size_t)D, db_slot, (size_t)D * sizeof(float));
                    memset(db_slot, 0, (size_t)D * sizeof(float));
                }
            } else {
                memcpy(d_pref_prev, d_pref, (size_t)T * (size_t)D * sizeof(float));
            }
            km_attn_res_bwd(tp->prefix_in, tp->blocks_in, tp->n_blk_pre, max_blk,
                            (const float *)ly->attn_res_norm.host, &ly->attn_res_proj,
                            dh_attn, d_pref_prev, d_blks, s->rms_eps, D, T);
            memcpy(d_pref, d_pref_prev, (size_t)T * (size_t)D * sizeof(float));
            free(d_pref_prev);
        } else {
            for (size_t i = 0; i < (size_t)T * (size_t)D; i++) d_pref[i] += dh_attn[i];
        }
        free(dx_attn); free(dh_attn);
    }

    if (runner_mm_wants_dx(m->mm_turn))
        runner_mm_accum_dx(m->mm_turn, d_pref, T, D, 1);

cleanup:
    for (int l = 0; l < L; l++) {
        km_bwd_layer_tape *tp = &tape[l];
        free(tp->prefix_in); free(tp->blocks_in); free(tp->h_attn_in); free(tp->x_attn_norm);
        free(tp->prefix_mid); free(tp->h_ffn_in); free(tp->x_ffn_norm);
        free(tp->ffn_g); free(tp->ffn_u); free(tp->ffn_mid);
        free(tp->moe_slots); free(tp->moe_orig_e); free(tp->moe_raw_p);
        free(tp->moe_weights); free(tp->moe_z_lat);
        free(tp->moe_lat_sum); free(tp->moe_lat_norm);
        free(tp->kda_q_raw); free(tp->kda_k_raw); free(tp->kda_v_raw);
        free(tp->kda_q_c); free(tp->kda_k_c); free(tp->kda_v_c);
        free(tp->kda_fa); free(tp->kda_raw_g); free(tp->kda_raw_b); free(tp->kda_g_out);
        free(tp->kda_o_pre_gate); free(tp->kda_o_gated); free(tp->kda_S_hist);
        free(tp->dsa_q_a); free(tp->dsa_q_res); free(tp->dsa_q_all);
        free(tp->dsa_kv_a); free(tp->dsa_kv_cn); free(tp->dsa_g_raw);
        free(tp->dsa_o_pre_gate); free(tp->dsa_o_heads);
        free(tp->dsa_sel_idx); free(tp->dsa_sel_cnt);
    }
    free(tape);
    free(prefix); free(blocks);
    free(h_out); free(x_out); free(logits); free(d_log);
    free(dx_out); free(dh_out); free(d_pref); free(d_blks);
    rt->on_cuda = saved_cuda;
    return bwd_ok;
}

bool model_kimi_train_logits(model_t *m, const int32_t *toks, int T, float *logits) {
    return logits && km_lora_fwd_bwd(m, toks, T, NULL, NULL, logits, false);
}

bool model_kimi_lora_backward(model_t *m, const int32_t *toks, int T,
                              const float *pos_w, double *loss_out) {
    return km_lora_fwd_bwd(m, toks, T, pos_w, loss_out, NULL, true);
}

void model_kimi_set_routing_knobs(model_t *m, float psr_tau, float ced_theta,
                                  bool reset_lru_and_stats) {
    km_rt *rt = km_of(m);
    if (!rt) return;
    rt->psr_tau   = (psr_tau   >= 0.0f && fp_isfinite(psr_tau))   ? psr_tau   : 0.0f;
    rt->ced_theta = (ced_theta >= 0.0f && fp_isfinite(ced_theta)) ? ced_theta : 0.0f;
    if (reset_lru_and_stats) {
        if (rt->seqmoe_active) km_seqmoe_drain(rt, false, NULL);
        if (rt->lru_meta && rt->lru_total_slots > 0) {
            for (int i = 0; i < rt->lru_total_slots; i++) {
                rt->lru_meta[i].cold_idx   = -1;
                rt->lru_meta[i].last_stamp = 0ULL;
            }
        }
        if (rt->lru_freq && rt->s.n_moe_blocks > 0) {
            memset(rt->lru_freq, 0,
                   (size_t)rt->s.n_moe_blocks * (size_t)KIMI_MAX_EXPERTS * sizeof(float));
        }
        memset(&rt->stats, 0, sizeof(rt->stats));
        if (rt->urings && rt->n_urings > 0) {
            for (uint32_t pi = 0; pi < rt->n_urings; pi++)
                if (rt->urings[pi]) kimi_uring_reset_stats(rt->urings[pi]);
        } else if (rt->uring) {
            kimi_uring_reset_stats(rt->uring);
        }
    }
}

void model_kimi_set_layer_probe(model_t *m, kimi_layer_probe_fn fn, void *ud) {
    km_rt *rt = km_of(m);
    if (!rt) return;
    rt->probe_fn = fn;
    rt->probe_ud = ud;
}
