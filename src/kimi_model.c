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

    // KDA tensors
    km_wt kda_q, kda_k, kda_v;
    km_wt kda_q_conv, kda_k_conv, kda_v_conv;
    km_wt kda_fa, kda_fb, kda_dt_bias, kda_a_log, kda_b, kda_g, kda_o_norm, kda_o;

    // Gated DSA / Absorbed NoPE MLA tensors
    km_wt attn_q_a, attn_q_a_norm, attn_q_b;
    km_wt attn_kv_a, attn_kv_a_norm, attn_kv_b;
    km_wt attn_g, attn_output;
    km_wt idx_wq_b, idx_wk, idx_k_norm_w, idx_k_norm_b, idx_weights;

    // Dense SiTU FFN tensors
    km_wt ffn_gate, ffn_up, ffn_down;

    // LatentMoE tensors
    km_wt ffn_gate_inp, exp_probs_b;
    km_wt ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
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

// Dynamic DDR5 LRU cache slot for cold routed experts
typedef struct {
    int      cold_idx;    // -1 = empty, else [0 .. n_cold - 1]
    uint64_t last_stamp;
} km_lru_meta;

typedef struct {
    kimi_shape s;
    bool       on_cuda;
    bool       last_ok;
    bool       dev_failed;
    bool       async_io;
    float      ced_theta;
    float      pcie_frac;
    char       route_detail[320];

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
    int             dsp_block_cap;     // max drafted steps cached in dsp_block_logits (1..15)
    float          *dsp_block_logits;  // [dsp_block_cap, n_vocab] real base + Markov logits per drafted step
    float          *dsp_last_hidden;   // [n_embd]

    // KDA recurrent state: [n_kda_blocks][H * D * D] + conv [n_kda_blocks][3 * 3 * H * D]
    size_t     kda_state_floats_per_layer; // H * D * D
    size_t     kda_conv_floats_per_layer;  // 3 * (K - 1) * H * D
    float     *kda_state_host;             // active slot on host (and rollback slots [1..KIMI_SPEC_RING_SLOTS-1])
    float     *kda_conv_host;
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
    uint64_t   dev_x, dev_y, dev_tmp1, dev_tmp2, dev_tmp3, dev_blocks, dev_prefix, dev_logits;
    uint64_t   dev_exp_stage[2];           // PCIe Gen 5 x8 double-buffered staging slots for FreeToken q*
    uint64_t   dev_rans_stage;             // compressed rANS capsule H2D staging buffer
    uint64_t   dev_rans_err;               // 4-byte device error flag for km_rans_decode_plane

    // DDR5 dynamic LRU cache + O_DIRECT io_uring NVMe streamer (1 handle per GGUF shard w/ cold bundles)
    kimi_uring *uring;                     // first active cold-part uring handle (for telemetry)
    kimi_uring **urings;                   // [n_urings] indexed by cold_part_idx
    uint32_t    n_urings;
    int         lru_slots_per_layer;
    uint8_t    *lru_arena;                 // 4096-aligned [n_moe_blocks * lru_slots_per_layer * cold_bundle_stride]
    bool        lru_arena_pinned;
    km_lru_meta *lru_meta;                 // [n_moe_blocks * lru_slots_per_layer]
    uint64_t    lru_clock;
    int         uring_ring_cap;
    uint8_t    *uring_stage_buf;           // 4096-aligned [uring_ring_cap * cold_bundle_stride]
    bool        uring_stage_pinned;
    uint8_t    *rans_unpack_buf;           // 4096-aligned [uring_ring_cap * cold_bundle_stride] when cold_rans

    // Host activation & output buffers
    float      *logits_all;                // [max_batch, n_vocab]
    float      *scratch_host;
    size_t      scratch_floats;

    kimi_runtime_stats stats;
} km_rt;

static inline km_rt *km_of(model_t *m) {
    return m ? (km_rt *)m->kimi : NULL;
}
static inline const km_rt *km_cof(const model_t *m) {
    return m ? (const km_rt *)m->kimi : NULL;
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
    bool      upload;
    bool      ok;
} km_packer;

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
    }
    return true;
}

static bool km_pack_layer_spine(km_packer *pk, km_layer *ly, const kimi_shape *s) {
    size_t save_cur = pk->cur;
    bool ok = km_try_pack_wt(pk, &ly->attn_norm) &&
              km_try_pack_wt(pk, &ly->ffn_norm);
    if (ok && s->attn_res_block_size > 0) {
        ok = km_try_pack_wt(pk, &ly->attn_res_norm) &&
             km_try_pack_wt(pk, &ly->attn_res_proj) &&
             km_try_pack_wt(pk, &ly->ffn_res_norm) &&
             km_try_pack_wt(pk, &ly->ffn_res_proj);
    }
    if (ok && ly->mixer == 'K') {
        ok = km_try_pack_wt(pk, &ly->kda_q) &&
             km_try_pack_wt(pk, &ly->kda_k) &&
             km_try_pack_wt(pk, &ly->kda_v) &&
             km_try_pack_wt(pk, &ly->kda_q_conv) &&
             km_try_pack_wt(pk, &ly->kda_k_conv) &&
             km_try_pack_wt(pk, &ly->kda_v_conv) &&
             km_try_pack_wt(pk, &ly->kda_fa) &&
             km_try_pack_wt(pk, &ly->kda_fb) &&
             km_try_pack_wt(pk, &ly->kda_dt_bias) &&
             km_try_pack_wt(pk, &ly->kda_a_log) &&
             km_try_pack_wt(pk, &ly->kda_b) &&
             km_try_pack_wt(pk, &ly->kda_g) &&
             km_try_pack_wt(pk, &ly->kda_o_norm) &&
             km_try_pack_wt(pk, &ly->kda_o);
    } else if (ok) {
        ok = km_try_pack_wt(pk, &ly->attn_q_a) &&
             km_try_pack_wt(pk, &ly->attn_q_a_norm) &&
             km_try_pack_wt(pk, &ly->attn_q_b) &&
             km_try_pack_wt(pk, &ly->attn_kv_a) &&
             km_try_pack_wt(pk, &ly->attn_kv_a_norm) &&
             km_try_pack_wt(pk, &ly->attn_kv_b) &&
             km_try_pack_wt(pk, &ly->attn_output);
        if (ok && s->mla_use_output_gate) ok = km_try_pack_wt(pk, &ly->attn_g);
        if (ok && s->idx_heads > 0) {
            ok = km_try_pack_wt(pk, &ly->idx_wq_b) &&
                 km_try_pack_wt(pk, &ly->idx_wk) &&
                 km_try_pack_wt(pk, &ly->idx_k_norm_w) &&
                 km_try_pack_wt(pk, &ly->idx_k_norm_b) &&
                 km_try_pack_wt(pk, &ly->idx_weights);
        }
    }
    if (ok && ly->ffn == 'D') {
        ok = km_try_pack_wt(pk, &ly->ffn_gate) &&
             km_try_pack_wt(pk, &ly->ffn_up) &&
             km_try_pack_wt(pk, &ly->ffn_down);
    } else if (ok) {
        ok = km_try_pack_wt(pk, &ly->ffn_gate_inp) &&
             km_try_pack_wt(pk, &ly->exp_probs_b);
        if (ok && s->n_ff_shexp > 0) {
            ok = km_try_pack_wt(pk, &ly->ffn_gate_shexp) &&
                 km_try_pack_wt(pk, &ly->ffn_up_shexp) &&
                 km_try_pack_wt(pk, &ly->ffn_down_shexp);
        }
        if (ok && s->moe_latent > 0) {
            ok = km_try_pack_wt(pk, &ly->ffn_latent_down) &&
                 km_try_pack_wt(pk, &ly->ffn_latent_up);
            if (ok && s->latent_use_norm)
                ok = km_try_pack_wt(pk, &ly->ffn_latent_norm);
        }
        if (ok && ly->exps_gate_up_hot.t && ly->exps_gate_up_hot.nbytes > 0) {
            ok = km_try_pack_wt(pk, &ly->exps_gate_up_hot) &&
                 km_try_pack_wt(pk, &ly->exps_down_hot);
        }
    }
    if (!ok) pk->cur = save_cur;
    return ok;
}

bool model_kimi_runtime(model_t *m, const model_params *p) {
    km_rt *rt = km_of(m);
    if (!rt) return false;

    rt->n_ctx = (p && p->n_ctx > 0) ? p->n_ctx : 4096;
    if (rt->n_ctx > rt->s.n_ctx_train) rt->n_ctx = rt->s.n_ctx_train;
    rt->n_batch = (p && p->n_batch > 0) ? p->n_batch : 256;
    if (rt->n_batch > rt->n_ctx) rt->n_batch = rt->n_ctx;
    rt->max_batch = rt->n_batch < 16 ? 16 : rt->n_batch;
    rt->n_threads = (p && p->n_threads > 0) ? p->n_threads : 16;

    m->n_ctx = rt->n_ctx;
    m->n_batch = rt->n_batch;
    m->spec_batch = model_kimi_rollback_max_rows(m); // W <= 8 (1 + 7 DSpark drafts)
    if (!m->tp) {
        m->tp = tpool_create(rt->n_threads);
        if (!m->tp) return false;
    }

    // Experimental CED-MoE cold-tail deferral threshold; removed when folded into
    // a first-class CLI/request routing policy after real-checkpoint certification.
    const char *env_ced = getenv("RUNNER_KIMI_CED_THETA");
    rt->ced_theta = (env_ced && *env_ced) ? strtof(env_ced, NULL) : 0.0f;
    if (rt->ced_theta < 0.0f) rt->ced_theta = 0.0f;

    // Experimental async io_uring timing mode (marks replay UNVERIFIABLE); removed
    // when async cold-expert scheduling is controlled by a CLI flag.
    const char *env_async = getenv("RUNNER_KIMI_ASYNC_IO");
    rt->async_io = env_async && *env_async && strcmp(env_async, "0") != 0;

    // FreeToken optimal PCIe Gen 5 x8 (28.7 GB/s) vs Dual-Channel DDR5 (50+ GB/s) split: q* ~= 0.36
    rt->pcie_frac = (p && p->pcie_frac > 0.0f) ? p->pcie_frac : 0.36f;
    if (rt->pcie_frac > 1.0f) rt->pcie_frac = 1.0f;

    // Allocate host KDA multi-slot recurrent + conv rollback ring
    if (rt->s.n_kda_blocks > 0) {
        rt->kda_state_floats_per_layer = (size_t)rt->s.kda_heads *
                                         (size_t)rt->s.kda_head_dim *
                                         (size_t)rt->s.kda_head_dim;
        int ck = rt->s.kda_conv_k > 1 ? (rt->s.kda_conv_k - 1) : 1;
        rt->kda_conv_floats_per_layer = 3u * (size_t)ck *
                                        (size_t)rt->s.kda_heads *
                                        (size_t)rt->s.kda_head_dim;
        size_t tot_s = (size_t)KIMI_SPEC_RING_SLOTS * (size_t)rt->s.n_kda_blocks * rt->kda_state_floats_per_layer;
        size_t tot_c = (size_t)KIMI_SPEC_RING_SLOTS * (size_t)rt->s.n_kda_blocks * rt->kda_conv_floats_per_layer;
        rt->kda_state_host = (float *)calloc(tot_s, sizeof(float));
        rt->kda_conv_host  = (float *)calloc(tot_c, sizeof(float));
        if (!rt->kda_state_host || !rt->kda_conv_host) return false;
    }

    // Allocate host Gated DSA Absorbed NoPE MLA KV + Indexer K caches
    if (rt->s.n_dsa_blocks > 0) {
        rt->mla_kv_row_elems = rt->s.kv_lora_rank + rt->s.qk_rope_dim;
        size_t kv_cnt = (size_t)rt->s.n_dsa_blocks * (size_t)rt->n_ctx * (size_t)rt->mla_kv_row_elems;
        rt->mla_kv_host = (f16_t *)calloc(kv_cnt, sizeof(f16_t));
        if (!rt->mla_kv_host) return false;
        if (rt->s.idx_heads > 0) {
            size_t ik_cnt = (size_t)rt->s.n_dsa_blocks * (size_t)rt->n_ctx * (size_t)rt->s.idx_dim;
            rt->idx_k_host = (f16_t *)calloc(ik_cnt, sizeof(f16_t));
            if (!rt->idx_k_host) return false;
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
        if (!rt->dsp_k_cache || !rt->dsp_v_cache || !rt->dsp_aux_ring ||
            !rt->dsp_pending_aux || !rt->dsp_block_logits || !rt->dsp_last_hidden)
            return false;
    }

    // Allocate output logits & generous host scratch
    rt->logits_all = (float *)calloc((size_t)rt->max_batch * (size_t)rt->s.n_vocab, sizeof(float));
    m->logits = (float *)calloc((size_t)rt->s.n_vocab, sizeof(float));
    int max_dim = rt->s.n_embd;
    if (rt->s.n_ff_dense > max_dim) max_dim = rt->s.n_ff_dense;
    if (rt->s.kda_heads * rt->s.kda_head_dim > max_dim) max_dim = rt->s.kda_heads * rt->s.kda_head_dim;
    if (rt->s.n_head * (rt->s.qk_nope_dim + rt->s.v_head_dim) > max_dim)
        max_dim = rt->s.n_head * (rt->s.qk_nope_dim + rt->s.v_head_dim);
    if (2 * rt->s.n_ff_exp > max_dim) max_dim = 2 * rt->s.n_ff_exp;
    if (rt->s.n_ff_shexp > max_dim) max_dim = rt->s.n_ff_shexp;
    if (rt->dspark_bound && rt->s.dspark_ff > max_dim) max_dim = rt->s.dspark_ff;
    if (rt->dspark_bound && rt->s.n_dspark_aux * rt->s.n_embd > max_dim)
        max_dim = rt->s.n_dspark_aux * rt->s.n_embd;

    rt->scratch_floats = (size_t)16 * (size_t)max_dim * 16u + (size_t)rt->n_ctx * 16u + 65536u;
    rt->scratch_host = (float *)calloc(rt->scratch_floats, sizeof(float));
    if (!rt->logits_all || !m->logits || !rt->scratch_host) return false;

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
            char part_p[4096];
            const char *open_p = m->path;
            if (nmap > 1) {
                if (!gguf_split_part_path(m->path, pi, part_p, sizeof(part_p), NULL)) {
                    fprintf(stderr, "error: kimi: cannot resolve split GGUF part %u from %s\n",
                            pi + 1u, m->path);
                    return false;
                }
                open_p = part_p;
            }
            rt->urings[pi] = kimi_uring_open(open_p, 256u, true, force_pread);
            if (!rt->urings[pi]) {
                fprintf(stderr, "error: kimi: failed to open O_DIRECT/io_uring stream on %s\n", open_p);
                return false;
            }
            if (!rt->uring) rt->uring = rt->urings[pi];
        }
        rt->uring_ring_cap = rt->s.cold_bundle_stride > (4ULL * 1024ULL * 1024ULL) ? 64 : 128;
        rt->uring_stage_buf = (uint8_t *)kimi_alloc_aligned4k((size_t)rt->uring_ring_cap *
                                                              (size_t)rt->s.cold_bundle_stride);
        if (!rt->uring_stage_buf) return false;
        if (rt->s.cold_rans) {
            rt->rans_unpack_buf = (uint8_t *)kimi_alloc_aligned4k((size_t)rt->uring_ring_cap *
                                                                  (size_t)rt->s.cold_bundle_stride);
            if (!rt->rans_unpack_buf) return false;
        }

        // Dynamic DDR5 LRU cache (configurable via RUNNER_KIMI_LRU_EXPERTS; default auto-fit).
        // Removed once unified host expert cache sizing (`--moe-cache`) covers ARCH_KIMI.
        const char *elru = getenv("RUNNER_KIMI_LRU_EXPERTS");
        int n_cold_max = rt->s.n_expert - (int)rt->s.file_hot[rt->s.n_layers - 1];
        int lru_pl = (elru && *elru)
                   ? atoi(elru)
                   : kimi_auto_lru_per_layer(plat_ram_available_bytes(), rt->s.n_moe_blocks,
                                             rt->s.cold_bundle_stride, n_cold_max);
        if (lru_pl < 0) lru_pl = 0;
        if (lru_pl > n_cold_max) lru_pl = n_cold_max;
        rt->lru_slots_per_layer = lru_pl;
        if (lru_pl > 0) {
            size_t lru_bytes = (size_t)rt->s.n_moe_blocks * (size_t)lru_pl *
                               (size_t)rt->s.cold_bundle_stride;
            rt->lru_arena = (uint8_t *)kimi_alloc_aligned4k(lru_bytes);
            rt->lru_meta  = (km_lru_meta *)calloc((size_t)rt->s.n_moe_blocks * (size_t)lru_pl,
                                                  sizeof(km_lru_meta));
            if (!rt->lru_arena || !rt->lru_meta) {
                kimi_free_aligned4k(rt->lru_arena); rt->lru_arena = NULL;
                free(rt->lru_meta);                 rt->lru_meta  = NULL;
                rt->lru_slots_per_layer = 0;
            } else {
                for (int i = 0; i < rt->s.n_moe_blocks * lru_pl; i++)
                    rt->lru_meta[i].cold_idx = -1;
            }
        }
    }

    // Initialize sm_120 CUDA device tier when GPU is enabled and no host LoRA training is active
    int vram_layers = 0;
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

            size_t scr_vec = 16u * (size_t)max_dim * sizeof(float);
            size_t stage_b = rt->s.cold_bundle_stride > 0 ? (size_t)rt->s.cold_bundle_stride : 4096u;
            if (rt->s.n_moe_blocks > 0) {
                int exp_in_sz = rt->s.moe_latent > 0 ? rt->s.moe_latent : rt->s.n_embd;
                for (int l = 0; l < rt->s.n_layers; l++) {
                    if (rt->layers[l].ffn != 'M' || rt->s.file_hot[l] == 0) continue;
                    int hqt = (int)rt->s.hot_exp_type[l];
                    size_t hb = 2u * ggml_row_size(hqt, (int64_t)exp_in_sz) * (size_t)rt->s.n_ff_exp +
                                ggml_row_size(hqt, (int64_t)rt->s.n_ff_exp) * (size_t)exp_in_sz;
                    if (hb > stage_b) stage_b = hb;
                }
            }
            size_t reserve_b = 8u * scr_vec +
                               16u * (size_t)rt->s.n_vocab * sizeof(float) +
                               (rt->s.cold_rans ? 3u : 2u) * stage_b + 384ULL * 1024ULL * 1024ULL;

            bool dev_ok = free_b > reserve_b;
            size_t spine_cap = dev_ok ? (free_b - reserve_b) : 0u;

            if (dev_ok) {
                km_packer dry = { .gpu = rt->gpu, .cap = spine_cap, .upload = false, .ok = true };
                bool head_fits = km_try_pack_wt(&dry, &rt->tok_embd) &&
                                 km_try_pack_wt(&dry, &rt->output_norm) &&
                                 km_try_pack_wt(&dry, &rt->output);
                if (head_fits && rt->s.attn_res_block_size > 0) {
                    head_fits = km_try_pack_wt(&dry, &rt->out_attn_res_norm) &&
                                km_try_pack_wt(&dry, &rt->out_attn_res_proj);
                }
                if (head_fits) {
                    for (int l = 0; l < rt->s.n_layers; l++) {
                        if (km_pack_layer_spine(&dry, &rt->layers[l], &rt->s)) {
                            rt->layers[l].spine_on_gpu = true;
                            vram_layers++;
                        } else {
                            rt->layers[l].spine_on_gpu = false;
                        }
                    }
                    rt->dev_spine_bytes = (dry.cur + 255u) & ~(size_t)255u;
                    if (rt->dev_spine_bytes > 0 &&
                        gpu_kimi_alloc(rt->gpu, &rt->dev_spine_arena, rt->dev_spine_bytes)) {
                        km_packer up = {
                            .gpu = rt->gpu, .base = rt->dev_spine_arena,
                            .cap = rt->dev_spine_bytes, .upload = true, .ok = true
                        };
                        (void)km_try_pack_wt(&up, &rt->tok_embd);
                        (void)km_try_pack_wt(&up, &rt->output_norm);
                        (void)km_try_pack_wt(&up, &rt->output);
                        if (rt->s.attn_res_block_size > 0) {
                            (void)km_try_pack_wt(&up, &rt->out_attn_res_norm);
                            (void)km_try_pack_wt(&up, &rt->out_attn_res_proj);
                        }
                        for (int l = 0; l < rt->s.n_layers; l++) {
                            if (rt->layers[l].spine_on_gpu)
                                (void)km_pack_layer_spine(&up, &rt->layers[l], &rt->s);
                        }
                        dev_ok = up.ok;
                    } else {
                        dev_ok = false;
                    }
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
                         (!rt->s.cold_rans ||
                          (gpu_kimi_alloc(rt->gpu, &rt->dev_rans_stage, stage_b) &&
                           gpu_kimi_alloc(rt->gpu, &rt->dev_rans_err, sizeof(int))));
            }

            if (dev_ok) {
                rt->on_cuda = true;
                if (rt->uring_stage_buf && rt->uring_ring_cap > 0 && rt->s.cold_bundle_stride > 0) {
                    rt->uring_stage_pinned = gpu_kimi_host_register(
                        rt->gpu, rt->uring_stage_buf,
                        (size_t)rt->uring_ring_cap * (size_t)rt->s.cold_bundle_stride);
                }
                if (rt->lru_arena && rt->lru_slots_per_layer > 0) {
                    size_t lru_b = (size_t)rt->s.n_moe_blocks * (size_t)rt->lru_slots_per_layer *
                                   (size_t)rt->s.cold_bundle_stride;
                    if (lru_b <= 8ULL * 1024ULL * 1024ULL * 1024ULL)
                        rt->lru_arena_pinned = gpu_kimi_host_register(rt->gpu, rt->lru_arena, lru_b);
                }
            } else {
                vram_layers = 0;
                for (int l = 0; l < rt->s.n_layers; l++) rt->layers[l].spine_on_gpu = false;
                gpu_kimi_free_ptr(rt->gpu, rt->dev_rans_err);
                gpu_kimi_free_ptr(rt->gpu, rt->dev_rans_stage);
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
                rt->gpu = NULL;
            }
        }
    }

    snprintf(rt->route_detail, sizeof(rt->route_detail),
             "kimi_3tier=%s,spine_vram=%d/%d,ddr5_lru=%d/%d,io=%s(%s),freetoken_q=%.2f,ced=%.3f%s%s",
             rt->on_cuda ? "cuda+ddr5+nvme" : "cpu+nvme",
             vram_layers, rt->s.n_layers,
             rt->lru_slots_per_layer, rt->s.n_expert,
             rt->uring ? kimi_uring_backend(rt->uring) : "mmap",
             (rt->uring && kimi_uring_is_direct(rt->uring)) ? "O_DIRECT" : "buffered",
             rt->pcie_frac, rt->ced_theta,
             rt->dspark_bound ? ",dspark=on" : "",
             rt->s.cold_rans ? ",rans=on" : "");
    if (rt->async_io) {
        size_t rl = strlen(rt->route_detail);
        if (rl + 24 < sizeof(rt->route_detail))
            snprintf(rt->route_detail + rl, sizeof(rt->route_detail) - rl, ",UNVERIFIABLE_ASYNC_IO");
    }
    return true;
}

void model_kimi_free(model_t *m) {
    km_rt *rt = km_of(m);
    if (!rt) return;
    if (rt->gpu) {
        if (rt->uring_stage_pinned) gpu_kimi_host_unregister(rt->gpu, rt->uring_stage_buf);
        if (rt->lru_arena_pinned)   gpu_kimi_host_unregister(rt->gpu, rt->lru_arena);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_rans_err);
        gpu_kimi_free_ptr(rt->gpu, rt->dev_rans_stage);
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
        for (uint32_t pi = 0; pi < rt->n_urings; pi++) {
            if (rt->urings[pi]) kimi_uring_close(rt->urings[pi]);
        }
        free(rt->urings);
    }
    kimi_free_aligned4k(rt->rans_unpack_buf);
    kimi_free_aligned4k(rt->uring_stage_buf);
    kimi_free_aligned4k(rt->lru_arena);
    free(rt->lru_meta);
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
    free(rt->logits_all);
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
    for (int t0 = 0; t0 < j->T; t0 += VEC_DOT_MULTI_MAX) {
        int nc = j->T - t0;
        if (nc > VEC_DOT_MULTI_MAX) nc = VEC_DOT_MULTI_MAX;
        for (int c = 0; c < nc; c++) xs[c] = j->x + (size_t)(t0 + c) * (size_t)j->x_stride;
        for (int r = r0; r < r1; r++) {
            const uint8_t *wr = j->w_host + (size_t)r * row_b;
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

static bool km_matvec(model_t *m, km_rt *rt, const km_wt *w,
                      const float *x_host, float *y_host,
                      int n_in, int n_out, int T, float beta_dst,
                      int lora_layer, int lora_slot) {
    if (rt->on_cuda && w->dev != 0 && T <= 16) {
        uint64_t y_buf = (n_out == rt->s.n_vocab && rt->dev_logits != 0)
                       ? rt->dev_logits : rt->dev_y;
        if (!gpu_kimi_htod(rt->gpu, rt->dev_x, x_host, (size_t)T * (size_t)n_in * sizeof(float)))
            return false;
        if (beta_dst != 0.0f) {
            if (!gpu_kimi_htod(rt->gpu, y_buf, y_host, (size_t)T * (size_t)n_out * sizeof(float)))
                return false;
        }
        uint64_t w_dev = w->dev;
        int wtype = w->type;
        uint64_t x_dev = rt->dev_x;
        int xs = n_in;
        uint64_t y_dev = y_buf;
        int ys = n_out;
        void *args[] = { &w_dev, &wtype, &x_dev, &xs, &y_dev, &ys, &n_in, &n_out, &T, &beta_dst };
        unsigned gx = (unsigned)((n_out + 3) / 4);
        if (!gpu_kimi_launch(rt->gpu, GPU_KIMI_K_MATVEC_UNIVERSAL, gx, 1u, 1u,
                             128u, 1u, 1u, 0u, 0, args) ||
            !gpu_kimi_dtoh(rt->gpu, y_host, y_buf, (size_t)T * (size_t)n_out * sizeof(float))) {
            rt->dev_failed = true;
            return false;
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

// -----------------------------------------------------------------------------
// Host RMSNorm, LayerNorm, and AttnRes (exact FP64 variance sums)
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

static void km_attn_res_mix_cpu(const float *prefix, const float *blocks,
                                int n_blocks, int max_blocks,
                                const float *norm_w, const km_wt *proj_w,
                                float *out, float eps, int D, int T) {
    if (n_blocks <= 0) {
        if (out != prefix) memcpy(out, prefix, (size_t)T * (size_t)D * sizeof(float));
        return;
    }
    int n_src = n_blocks + 1;
    for (int t = 0; t < T; t++) {
        const float *pr = prefix + (size_t)t * (size_t)D;
        float *yr = out + (size_t)t * (size_t)D;
        float scores[KIMI_MAX_ATTN_RES_BLOCKS + 1];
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
            float inv = 1.0f / sqrtf((float)(ss / (double)D) + eps);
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
    bool    is_rans_pkt;
    int     cold_idx;     // slot - file_hot
    int     unpack_slot;  // index in rt->rans_unpack_buf, or -1
    const uint8_t *rans_pkt_ptr;
    uint32_t       rans_pkt_cap;
    bool           async_deferred;
    const uint8_t *w1_ptr;
    const uint8_t *w3_ptr;
    const uint8_t *w2_ptr;
    int     qtype;
    // Active token references (tok_idx, weight)
    int     n_uses;
    int     tok_idx[16];
    float   tok_w[16];
} km_uniq_exp;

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

static bool km_gpu_decode_rans_capsule(km_rt *rt, const uint8_t *pkt, size_t pkt_cap,
                                       size_t expect_raw_bytes, uint64_t dst_dev) {
    if (!rt->gpu || !rt->dev_rans_stage || !rt->dev_rans_err || pkt_cap < 32u) return false;
    km_rans_hdr hdr;
    memcpy(&hdr, pkt, 32u);
    if (hdr.raw_bytes != (uint32_t)expect_raw_bytes) return false;
    if (hdr.magic == KM_RANS_MAGIC_RAW && hdr.plane_mode == 0xFFu) {
        if (32u + expect_raw_bytes > pkt_cap) return false;
        return gpu_kimi_htod_async(rt->gpu, dst_dev, pkt + 32u, expect_raw_bytes, 0);
    }
    if (hdr.magic != KM_RANS_MAGIC_COMP || hdr.comp_bytes > pkt_cap ||
        hdr.chunk_shift != KM_RANS_CHUNK_SHIFT)
        return false;
    if (hdr.plane_mode == 0u && hdr.n_planes == 1u) {
        if (hdr.plane0_off < 32u || hdr.plane0_off >= hdr.comp_bytes ||
            hdr.plane0_len != (uint32_t)expect_raw_bytes)
            return false;
        uint32_t n_chunks = 0;
        if (!km_rans_validate_plane_hdr(pkt + hdr.plane0_off,
                                        (size_t)(hdr.comp_bytes - hdr.plane0_off),
                                        hdr.plane0_len, &n_chunks))
            return false;
        if (!gpu_kimi_memset_zero(rt->gpu, rt->dev_rans_err, sizeof(int)) ||
            !gpu_kimi_htod_async(rt->gpu, rt->dev_rans_stage, pkt, (size_t)hdr.comp_bytes, 0))
            return false;
        uint64_t p_dev = rt->dev_rans_stage + (uint64_t)hdr.plane0_off;
        uint64_t e_dev = rt->dev_rans_err;
        uint32_t rlen = hdr.plane0_len;
        int smode = 0;
        void *args[] = { &p_dev, &rlen, &n_chunks, &smode, &dst_dev, &e_dev };
        int err_host = -1;
        return gpu_kimi_launch(rt->gpu, GPU_KIMI_K_RANS_DECODE_PLANE,
                               (unsigned)((n_chunks + 127u) / 128u), 1u, 1u,
                               128u, 1u, 1u, 0u, 0, args) &&
               gpu_kimi_dtoh(rt->gpu, &err_host, rt->dev_rans_err, sizeof(err_host)) &&
               err_host == 0;
    }
    if (hdr.plane_mode == 1u && hdr.n_planes == 2u) {
        if ((expect_raw_bytes % 17u) != 0) return false;
        size_t n_blk = expect_raw_bytes / 17u;
        if (hdr.plane0_len != (uint32_t)n_blk || hdr.plane1_len != (uint32_t)(n_blk * 16u))
            return false;
        if (hdr.plane0_off < 32u || hdr.plane1_off <= hdr.plane0_off ||
            hdr.plane1_off >= hdr.comp_bytes)
            return false;
        uint32_t nc0 = 0, nc1 = 0;
        if (!km_rans_validate_plane_hdr(pkt + hdr.plane0_off,
                                        (size_t)(hdr.plane1_off - hdr.plane0_off),
                                        hdr.plane0_len, &nc0) ||
            !km_rans_validate_plane_hdr(pkt + hdr.plane1_off,
                                        (size_t)(hdr.comp_bytes - hdr.plane1_off),
                                        hdr.plane1_len, &nc1))
            return false;
        if (!gpu_kimi_memset_zero(rt->gpu, rt->dev_rans_err, sizeof(int)) ||
            !gpu_kimi_htod_async(rt->gpu, rt->dev_rans_stage, pkt, (size_t)hdr.comp_bytes, 0))
            return false;
        uint64_t p0_dev = rt->dev_rans_stage + (uint64_t)hdr.plane0_off;
        uint64_t p1_dev = rt->dev_rans_stage + (uint64_t)hdr.plane1_off;
        uint64_t e_dev  = rt->dev_rans_err;
        uint32_t rl0 = hdr.plane0_len, rl1 = hdr.plane1_len;
        int sm1 = 1, sm2 = 2;
        void *a0[] = { &p0_dev, &rl0, &nc0, &sm1, &dst_dev, &e_dev };
        void *a1[] = { &p1_dev, &rl1, &nc1, &sm2, &dst_dev, &e_dev };
        int err_host = -1;
        return gpu_kimi_launch(rt->gpu, GPU_KIMI_K_RANS_DECODE_PLANE,
                               (unsigned)((nc0 + 127u) / 128u), 1u, 1u,
                               128u, 1u, 1u, 0u, 0, a0) &&
               gpu_kimi_launch(rt->gpu, GPU_KIMI_K_RANS_DECODE_PLANE,
                               (unsigned)((nc1 + 127u) / 128u), 1u, 1u,
                               128u, 1u, 1u, 0u, 0, a1) &&
               gpu_kimi_dtoh(rt->gpu, &err_host, rt->dev_rans_err, sizeof(err_host)) &&
               err_host == 0;
    }
    return false;
}

typedef struct {
    const km_uniq_exp *exps;
    const int         *cpu_ids;
    int                n_cpu;
    const float       *z_in;      // [T, exp_in]
    int                exp_in;
    int                n_ff_exp;
    float              situ_beta;
    float              situ_lin_beta;
    int                T;
    int                nth;
    float             *partials;  // [n_threads, T, exp_in]
    atomic_int         failed;
} km_cpu_moe_ctx;

static void km_eval_one_expert_cpu(const uint8_t *w1, const uint8_t *w3, const uint8_t *w2,
                                   int qtype, const float *z_tok,
                                   int exp_in, int n_ff_exp,
                                   float situ_beta, float situ_lin_beta,
                                   float weight, float *acc_out, float *mid_buf) {
    size_t rb_in = ggml_row_size(qtype, (int64_t)exp_in);
    size_t rb_ff = ggml_row_size(qtype, (int64_t)n_ff_exp);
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

static void km_eval_expert_multi_cpu(const km_uniq_exp *ue, const float *z_in,
                                     int exp_in, int n_ff_exp,
                                     float situ_beta, float situ_lin_beta,
                                     float *my_acc, float *mid_buf) {
    int nu = ue->n_uses;
    if (nu <= 0) return;
    if (nu == 1) {
        int t = ue->tok_idx[0];
        km_eval_one_expert_cpu(ue->w1_ptr, ue->w3_ptr, ue->w2_ptr, ue->qtype,
                               z_in + (size_t)t * (size_t)exp_in, exp_in, n_ff_exp,
                               situ_beta, situ_lin_beta, ue->tok_w[0],
                               my_acc + (size_t)t * (size_t)exp_in, mid_buf);
        return;
    }
    size_t rb_in = ggml_row_size(ue->qtype, (int64_t)exp_in);
    size_t rb_ff = ggml_row_size(ue->qtype, (int64_t)n_ff_exp);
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
            for (int c = 0; c < nc; c++) {
                int t = ue->tok_idx[u0 + c];
                my_acc[(size_t)t * (size_t)exp_in + (size_t)r] += ue->tok_w[u0 + c] * dv[c];
            }
        }
    }
}

static void km_cpu_moe_worker(void *arg, int t0, int t1) {
    km_cpu_moe_ctx *c = (km_cpu_moe_ctx *)arg;
    int nth = c->nth > 0 ? c->nth : 1;
    int n_work = c->n_cpu;
    float *mid = n_work > 0 ? (float *)malloc((size_t)VEC_DOT_MULTI_MAX * (size_t)c->n_ff_exp * sizeof(float)) : NULL;
    if (n_work > 0 && !mid) {
        atomic_store_explicit(&c->failed, 1, memory_order_relaxed);
    }
    for (int tid = t0; tid < t1; tid++) {
        float *my_acc = c->partials + (size_t)tid * (size_t)c->T * (size_t)c->exp_in;
        memset(my_acc, 0, (size_t)c->T * (size_t)c->exp_in * sizeof(float));
        if (n_work <= 0 || !mid) continue;
        int i0 = (int)((int64_t)n_work * tid / nth);
        int i1 = (int)((int64_t)n_work * (tid + 1) / nth);
        for (int ci = i0; ci < i1; ci++) {
            const km_uniq_exp *ue = &c->exps[c->cpu_ids[ci]];
            if (!ue->w1_ptr || !ue->w3_ptr || !ue->w2_ptr) {
                atomic_store_explicit(&c->failed, 1, memory_order_relaxed);
                break;
            }
            km_eval_expert_multi_cpu(ue, c->z_in, c->exp_in, c->n_ff_exp,
                                     c->situ_beta, c->situ_lin_beta, my_acc, mid);
        }
    }
    free(mid);
}

static int km_lru_lookup(km_rt *rt, int moe_idx, int cold_idx) {
    if (rt->lru_slots_per_layer <= 0 || !rt->lru_meta) return -1;
    km_lru_meta *ml = &rt->lru_meta[moe_idx * rt->lru_slots_per_layer];
    for (int s = 0; s < rt->lru_slots_per_layer; s++) {
        if (ml[s].cold_idx == cold_idx) {
            ml[s].last_stamp = ++rt->lru_clock;
            return s;
        }
    }
    return -1;
}

static uint8_t *km_lru_insert(km_rt *rt, int moe_idx, int cold_idx) {
    if (rt->lru_slots_per_layer <= 0 || !rt->lru_meta || !rt->lru_arena) return NULL;
    km_lru_meta *ml = &rt->lru_meta[moe_idx * rt->lru_slots_per_layer];
    int victim = 0;
    uint64_t best_st = UINT64_MAX;
    for (int s = 0; s < rt->lru_slots_per_layer; s++) {
        if (ml[s].cold_idx < 0) { victim = s; break; }
        if (ml[s].last_stamp < best_st) { best_st = ml[s].last_stamp; victim = s; }
    }
    ml[victim].cold_idx   = cold_idx;
    ml[victim].last_stamp = ++rt->lru_clock;
    return rt->lru_arena + ((size_t)moe_idx * (size_t)rt->lru_slots_per_layer + (size_t)victim) *
                           (size_t)rt->s.cold_bundle_stride;
}

static bool km_run_latent_moe_chunk(model_t *m, km_rt *rt, int l, km_layer *ly,
                                    const float *x_ffn_norm, float *mlp_out, int T) {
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

    // 1. Router gate + optional LatentMoE down_proj
    if (!km_matvec(m, rt, &ly->ffn_gate_inp, x_ffn_norm, gate_logits, D, E, T, 0.0f, -1, -1))
        return false;
    if (s->moe_latent > 0) {
        if (!km_matvec(m, rt, &ly->ffn_latent_down, x_ffn_norm, z_lat, D, exp_in, T, 0.0f, -1, -1))
            return false;
    } else {
        memcpy(z_lat, x_ffn_norm, (size_t)T * (size_t)D * sizeof(float));
    }

    // Build inverse permutation orig_e -> physical slot
    uint16_t inv_perm[KIMI_MAX_EXPERTS];
    const uint16_t *pl = &s->perm[l * E];
    for (int slot = 0; slot < E; slot++) inv_perm[pl[slot]] = (uint16_t)slot;

    const float *bias = (const float *)ly->exp_probs_b.host;
    int file_hot = (int)s->file_hot[l];

    // 2. Top-K Sigmoid + e_score_correction_bias routing + optional CED-MoE cold deferral
    km_uniq_exp uniq[256];
    int n_uniq = 0;
    int slot_to_uniq[KIMI_MAX_EXPERTS];
    for (int e = 0; e < E; e++) slot_to_uniq[e] = -1;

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
            if (sel_p > top_sel[kk - 1]) {
                int pos = kk - 1;
                while (pos > 0 && sel_p > top_sel[pos - 1]) {
                    top_sel[pos] = top_sel[pos - 1];
                    top_raw[pos] = top_raw[pos - 1];
                    top_e[pos]   = top_e[pos - 1];
                    pos--;
                }
                top_sel[pos] = sel_p;
                top_raw[pos] = raw_p;
                top_e[pos]   = e;
            }
        }

        // Native mixture weights BEFORE optional CED-MoE unnormalized cold-tail deferral
        float w_norm = 1.0f;
        if (s->expert_weights_norm) {
            float sum_raw = 0.0f;
            for (int i = 0; i < kk; i++) sum_raw += top_raw[i];
            if (sum_raw > 1e-20f) w_norm = 1.0f / sum_raw;
        }
        float weights[64];
        for (int i = 0; i < kk; i++) weights[i] = top_raw[i] * w_norm * s->routed_scale;

        // Sort picks by native weight descending for prefix-mass CED-MoE evaluation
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
        for (int i = 0; i < kk; i++) {
            int orig_e = top_e[i];
            if (orig_e < 0) continue;
            float wi = weights[i];
            prefix_mass += wi;
            int slot = (int)inv_perm[orig_e];
            bool is_hot = slot < file_hot;
            int cold_idx = slot - file_hot;
            bool in_lru = !is_hot && (km_lru_lookup(rt, ly->moe_idx, cold_idx) >= 0);

            // CED-MoE (arXiv:2611.34983): only defer truly cold NVMe picks below theta_B,
            // NEVER renormalizing remaining mixture weights!
            if (rt->ced_theta > 0.0f && i > 0 && !is_hot && !in_lru) {
                float share = prefix_mass > 1e-20f ? (wi / prefix_mass) : 0.0f;
                if (share < rt->ced_theta) {
                    rt->stats.ced_deferred_slots++;
                    continue;
                }
            }

            int ui = slot_to_uniq[slot];
            if (ui < 0) {
                if (n_uniq >= 256) continue;
                ui = n_uniq++;
                slot_to_uniq[slot] = ui;
                memset(&uniq[ui], 0, sizeof(uniq[ui]));
                uniq[ui].slot        = slot;
                uniq[ui].is_hot      = is_hot;
                uniq[ui].cold_idx    = cold_idx;
                uniq[ui].unpack_slot = -1;
                uniq[ui].qtype       = is_hot ? (int)s->hot_exp_type[l] : (int)s->cold_exp_type[l];
            }
            if (uniq[ui].n_uses < 16) {
                int u = uniq[ui].n_uses++;
                uniq[ui].tok_idx[u] = t;
                uniq[ui].tok_w[u]   = wi;
            }
        }
    }

    // 3. Resolve pointers across Tier 0 (VRAM/hot), Tier 1 (DDR5 LRU), Tier 2 (NVMe O_DIRECT io_uring)
    kimi_io_req io_reqs[256];
    int io_uniq_map[256];
    int n_io = 0;
    int n_unpack_used = 0;
    uint8_t *extra_unpack_ptrs[256];
    int n_extra_unpack = 0;
    size_t raw_cold_tot = (size_t)(s->cold_w1_bytes + s->cold_w3_bytes + s->cold_w2_bytes);

    kimi_uring *layer_ur = (rt->urings && ly->cold_part_idx < rt->n_urings)
                         ? rt->urings[ly->cold_part_idx] : rt->uring;

    for (int ui = 0; ui < n_uniq; ui++) {
        km_uniq_exp *ue = &uniq[ui];
        if (ue->is_hot) {
            rt->stats.hot_vram_hits++;
            size_t w1_b = ggml_row_size(ue->qtype, (int64_t)exp_in) * (size_t)s->n_ff_exp;
            size_t gu_slice = 2u * w1_b;
            size_t dn_slice = ggml_row_size(ue->qtype, (int64_t)s->n_ff_exp) * (size_t)exp_in;
            const uint8_t *gu_base = ly->exps_gate_up_hot.host + (size_t)ue->slot * gu_slice;
            ue->w1_ptr = gu_base;
            ue->w3_ptr = gu_base + w1_b;
            ue->w2_ptr = ly->exps_down_hot.host + (size_t)ue->slot * dn_slice;
        } else {
            int lru_s = km_lru_lookup(rt, ly->moe_idx, ue->cold_idx);
            if (lru_s >= 0) {
                rt->stats.ddr5_lru_hits++;
                const uint8_t *rec = rt->lru_arena +
                    ((size_t)ly->moe_idx * (size_t)rt->lru_slots_per_layer + (size_t)lru_s) *
                    (size_t)s->cold_bundle_stride;
                ue->w1_ptr = rec;
                ue->w3_ptr = rec + s->cold_w1_bytes;
                ue->w2_ptr = rec + s->cold_w1_bytes + s->cold_w3_bytes;
            } else if (layer_ur && rt->uring_stage_buf && n_io < rt->uring_ring_cap) {
                uint64_t rel_off = 0ULL;
                uint32_t req_len = 0u;
                km_cold_capsule_loc(s, l, ue->cold_idx, &rel_off, &req_len);
                uint8_t *dst = rt->uring_stage_buf + (size_t)n_io * (size_t)s->cold_bundle_stride;
                io_reqs[n_io].offset   = ly->cold_file_abs_off + rel_off;
                io_reqs[n_io].dst      = dst;
                io_reqs[n_io].len      = req_len;
                io_reqs[n_io].user_tag = (uint32_t)n_io;
                io_uniq_map[n_io]      = ui;
                n_io++;
            } else {
                // Direct fallback into GGUF mmap when staging ring overflows
                uint64_t rel_off = 0ULL;
                uint32_t req_len = 0u;
                km_cold_capsule_loc(s, l, ue->cold_idx, &rel_off, &req_len);
                const uint8_t *rec = ly->exps_cold_bundle.host + rel_off;
                if (s->cold_rans) {
                    ue->is_rans_pkt  = true;
                    ue->rans_pkt_ptr = rec;
                    ue->rans_pkt_cap = req_len;
                    if (rt->rans_unpack_buf && n_unpack_used < rt->uring_ring_cap)
                        ue->unpack_slot = n_unpack_used++;
                } else {
                    ue->w1_ptr = rec;
                    ue->w3_ptr = rec + s->cold_w1_bytes;
                    ue->w2_ptr = rec + s->cold_w1_bytes + s->cold_w3_bytes;
                }
            }
        }
    }

    bool io_ready[256];
    memset(io_ready, 0, sizeof(io_ready));

    if (n_io > 0 && layer_ur) {
        int32_t res_by_tag[256];
        for (int k = 0; k < n_io; k++) res_by_tag[k] = -1;
        int sub = kimi_uring_submit_reads(layer_ur, io_reqs, n_io);
        if (sub > 0) {
            kimi_io_cqe cqes[256];
            int min_want = rt->async_io ? 0 : sub;
            int got = kimi_uring_harvest(layer_ur, cqes, sub, min_want);
            if (got < 0) got = 0;
            for (int c = 0; c < got; c++) {
                uint32_t tag = cqes[c].user_tag;
                if (tag < (uint32_t)n_io) {
                    res_by_tag[tag] = cqes[c].res;
                    if (cqes[c].res == (int32_t)io_reqs[tag].len)
                        io_ready[tag] = true;
                }
            }
            // Drain any remaining inflight CQEs before staging buffers can be reused on later layers!
            while (kimi_uring_inflight(layer_ur) > 0) {
                kimi_io_cqe drain[64];
                int inf = kimi_uring_inflight(layer_ur);
                int want = inf < 64 ? inf : 64;
                int dgot = kimi_uring_harvest(layer_ur, drain, want, want);
                if (dgot <= 0) break;
                if (!rt->async_io) {
                    for (int c = 0; c < dgot; c++) {
                        uint32_t tag = drain[c].user_tag;
                        if (tag < (uint32_t)n_io) {
                            res_by_tag[tag] = drain[c].res;
                            if (drain[c].res == (int32_t)io_reqs[tag].len)
                                io_ready[tag] = true;
                        }
                    }
                }
            }
            if (kimi_uring_inflight(layer_ur) > 0) {
                // Close ring to synchronously quiesce kernel in-flight DMA before failing forward!
                kimi_uring_close(layer_ur);
                if (rt->urings && ly->cold_part_idx < rt->n_urings)
                    rt->urings[ly->cold_part_idx] = NULL;
                if (rt->uring == layer_ur) rt->uring = NULL;
                return false;
            }
        }
        for (int k = 0; k < n_io; k++) {
            int ui = io_uniq_map[k];
            if (rt->async_io && sub > 0 && !io_ready[k]) {
                uniq[ui].async_deferred = true;
                continue;
            }
            uint64_t rel_off = 0ULL;
            uint32_t req_len = 0u;
            km_cold_capsule_loc(s, l, uniq[ui].cold_idx, &rel_off, &req_len);
            bool used_stage = (res_by_tag[k] == (int32_t)io_reqs[k].len);
            const uint8_t *src = used_stage
                               ? (const uint8_t *)io_reqs[k].dst
                               : (ly->exps_cold_bundle.host + rel_off);
            if (!src) return false;
            io_ready[k] = used_stage;
            if (s->cold_rans) {
                uniq[ui].is_rans_pkt  = true;
                uniq[ui].rans_pkt_ptr = src;
                uniq[ui].rans_pkt_cap = req_len;
                if (rt->rans_unpack_buf && n_unpack_used < rt->uring_ring_cap)
                    uniq[ui].unpack_slot = n_unpack_used++;
            } else {
                uniq[ui].w1_ptr = src;
                uniq[ui].w3_ptr = src + s->cold_w1_bytes;
                uniq[ui].w2_ptr = src + s->cold_w1_bytes + s->cold_w3_bytes;
            }
            if (used_stage) {
                rt->stats.nvme_cold_reads++;
                rt->stats.nvme_cold_bytes += (uint64_t)req_len;
            }
        }
    }

    // 4. FreeToken q* Dual-Bus Partition (batch-invariant per physical slot so
    //    T=1 plain decode and T=8 speculative verify evaluate every expert on
    //    the identical compute unit while achieving the q* PCIe/DDR5 split!):
    memset(lat_sum, 0, (size_t)T * (size_t)exp_in * sizeof(float));
    int n_gpu_exp = 0;
    int cpu_ids[256];
    int n_cpu_exp = 0;
    uint32_t gpu_thr = (rt->on_cuda && rt->pcie_frac > 0.0f)
                     ? (uint32_t)roundf(rt->pcie_frac * 1024.0f) : 0u;
    for (int ui = 0; ui < n_uniq; ui++) {
        km_uniq_exp *ue = &uniq[ui];
        if (ue->async_deferred) continue;
        bool hot_on_dev = ue->is_hot && ly->exps_gate_up_hot.dev != 0 && ly->exps_down_hot.dev != 0;
        uint32_t h10 = (uint32_t)((((uint64_t)(uint32_t)ue->slot + 1ULL) * 2654435761ULL >> 22) & 1023ULL);
        bool use_gpu = rt->on_cuda && (hot_on_dev || rt->pcie_frac >= 1.0f || h10 < gpu_thr);
        ue->run_on_gpu = use_gpu;
        if (use_gpu) n_gpu_exp++;
        else cpu_ids[n_cpu_exp++] = ui;
    }
    rt->stats.ddr5_gpu_split += (uint64_t)n_gpu_exp;
    rt->stats.ddr5_cpu_split += (uint64_t)n_cpu_exp;

    float z_gath[16 * 8192];
    bool gpu_moe_ran = false;
    if (n_gpu_exp > 0 && rt->on_cuda) {
        gpu_moe_ran = gpu_kimi_htod(rt->gpu, rt->dev_x, z_lat,
                                    (size_t)T * (size_t)exp_in * sizeof(float)) &&
                      gpu_kimi_memset_zero(rt->gpu, rt->dev_tmp3,
                                           (size_t)T * (size_t)exp_in * sizeof(float));
        int gpu_ord = 0;
        for (int ui = 0; gpu_moe_ran && ui < n_uniq; ui++) {
            km_uniq_exp *ue = &uniq[ui];
            if (!ue->run_on_gpu || (!ue->w1_ptr && !ue->is_rans_pkt)) continue;
            int sb = (gpu_ord++) & 1;
            uint64_t st_base = rt->dev_exp_stage[sb];
            size_t w1_b = ggml_row_size(ue->qtype, (int64_t)exp_in) * (size_t)s->n_ff_exp;
            size_t w3_b = w1_b;
            size_t w2_b = ggml_row_size(ue->qtype, (int64_t)s->n_ff_exp) * (size_t)exp_in;
            uint64_t w1_d = 0, w3_d = 0, w2_d = 0;
            if (ue->is_hot && ly->exps_gate_up_hot.dev != 0 && ly->exps_down_hot.dev != 0) {
                uint64_t gu_d = ly->exps_gate_up_hot.dev + (uint64_t)((size_t)ue->slot * (w1_b + w3_b));
                w1_d = gu_d;
                w3_d = gu_d + (uint64_t)w1_b;
                w2_d = ly->exps_down_hot.dev + (uint64_t)((size_t)ue->slot * w2_b);
            } else if (ue->is_hot) {
                if (!gpu_kimi_htod_async(rt->gpu, st_base, ue->w1_ptr, w1_b + w3_b, 0) ||
                    !gpu_kimi_htod_async(rt->gpu, st_base + (uint64_t)(w1_b + w3_b), ue->w2_ptr, w2_b, 0)) {
                    gpu_moe_ran = false; break;
                }
                w1_d = st_base;
                w3_d = st_base + (uint64_t)w1_b;
                w2_d = st_base + (uint64_t)(w1_b + w3_b);
            } else if (ue->is_rans_pkt) {
                size_t tot_exp_b = w1_b + w3_b + w2_b;
                if (!km_gpu_decode_rans_capsule(rt, ue->rans_pkt_ptr, (size_t)ue->rans_pkt_cap,
                                                tot_exp_b, st_base)) {
                    gpu_moe_ran = false; break;
                }
                if (rt->lru_slots_per_layer > 0) {
                    uint8_t *up_dst = (ue->unpack_slot >= 0 && rt->rans_unpack_buf)
                                    ? (rt->rans_unpack_buf + (size_t)ue->unpack_slot * (size_t)s->cold_bundle_stride)
                                    : (uint8_t *)malloc((size_t)s->cold_bundle_stride);
                    if (up_dst) {
                        if (ue->unpack_slot < 0) extra_unpack_ptrs[n_extra_unpack++] = up_dst;
                        if (gpu_kimi_dtoh(rt->gpu, up_dst, st_base, tot_exp_b)) {
                            ue->w1_ptr = up_dst;
                            ue->w3_ptr = up_dst + w1_b;
                            ue->w2_ptr = up_dst + w1_b + w3_b;
                            ue->is_rans_pkt = false;
                        }
                    }
                }
                w1_d = st_base;
                w3_d = st_base + (uint64_t)w1_b;
                w2_d = st_base + (uint64_t)(w1_b + w3_b);
            } else {
                size_t tot_exp_b = w1_b + w3_b + w2_b;
                if (!gpu_kimi_htod_async(rt->gpu, st_base, ue->w1_ptr, tot_exp_b, 0)) {
                    gpu_moe_ran = false; break;
                }
                w1_d = st_base;
                w3_d = st_base + (uint64_t)w1_b;
                w2_d = st_base + (uint64_t)(w1_b + w3_b);
            }

            int qt = ue->qtype;
            int nff = s->n_ff_exp;
            int nu = ue->n_uses;
            float zero_b = 0.0f;
            if (nu == 1) {
                int t = ue->tok_idx[0];
                uint64_t xt_d = rt->dev_x + (uint64_t)((size_t)t * (size_t)exp_in * sizeof(float));
                uint64_t g_d  = rt->dev_tmp1;
                uint64_t up_d = rt->dev_tmp1 + (uint64_t)((size_t)nff * sizeof(float));
                uint64_t m_d  = rt->dev_tmp2;
                uint64_t y_d  = rt->dev_y;
                int one_t = 1;
                void *a1[] = { &w1_d, &qt, &xt_d, &exp_in, &g_d,  &nff, &exp_in, &nff, &one_t, &zero_b };
                void *a3[] = { &w3_d, &qt, &xt_d, &exp_in, &up_d, &nff, &exp_in, &nff, &one_t, &zero_b };
                unsigned gx_ff = (unsigned)((nff + 3) / 4);
                float sb_v = s->situ_beta, sl_v = s->situ_linear_beta;
                void *as[] = { &g_d, &up_d, &m_d, &sb_v, &sl_v, &nff };
                void *a2[] = { &w2_d, &qt, &m_d, &nff, &y_d, &exp_in, &nff, &exp_in, &one_t, &zero_b };
                unsigned gx_in = (unsigned)((exp_in + 3) / 4);
                uint64_t acc_d = rt->dev_tmp3 + (uint64_t)((size_t)t * (size_t)exp_in * sizeof(float));
                float wt = ue->tok_w[0];
                void *aa[] = { &acc_d, &y_d, &wt, &exp_in };

                if (!gpu_kimi_launch(rt->gpu, GPU_KIMI_K_MATVEC_UNIVERSAL, gx_ff, 1u, 1u, 128u, 1u, 1u, 0u, 0, a1) ||
                    !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_MATVEC_UNIVERSAL, gx_ff, 1u, 1u, 128u, 1u, 1u, 0u, 0, a3) ||
                    !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_SITU_MUL, (unsigned)((nff + 255) / 256), 1u, 1u, 256u, 1u, 1u, 0u, 0, as) ||
                    !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_MATVEC_UNIVERSAL, gx_in, 1u, 1u, 128u, 1u, 1u, 0u, 0, a2) ||
                    !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_VEC_ADD_SCALE, (unsigned)((exp_in + 255) / 256), 1u, 1u, 256u, 1u, 1u, 0u, 0, aa)) {
                    gpu_moe_ran = false; break;
                }
            } else if (nu > 1 && exp_in <= 8192) {
                // Single-pass batched GPU expert evaluation across all nu active tokens!
                for (int u = 0; u < nu; u++) {
                    memcpy(z_gath + (size_t)u * (size_t)exp_in,
                           z_lat + (size_t)ue->tok_idx[u] * (size_t)exp_in,
                           (size_t)exp_in * sizeof(float));
                }
                uint64_t xg_d = rt->dev_prefix;
                uint64_t g_d  = rt->dev_tmp1;
                uint64_t up_d = rt->dev_tmp1 + (uint64_t)((size_t)nu * (size_t)nff * sizeof(float));
                uint64_t m_d  = rt->dev_tmp2;
                uint64_t y_d  = rt->dev_y;
                int tot_ff    = nu * nff;
                unsigned gx_ff = (unsigned)((nff + 3) / 4);
                unsigned gx_in = (unsigned)((exp_in + 3) / 4);
                float sb_v = s->situ_beta, sl_v = s->situ_linear_beta;
                void *a1[] = { &w1_d, &qt, &xg_d, &exp_in, &g_d,  &nff, &exp_in, &nff, &nu, &zero_b };
                void *a3[] = { &w3_d, &qt, &xg_d, &exp_in, &up_d, &nff, &exp_in, &nff, &nu, &zero_b };
                void *as[] = { &g_d, &up_d, &m_d, &sb_v, &sl_v, &tot_ff };
                void *a2[] = { &w2_d, &qt, &m_d, &nff, &y_d, &exp_in, &nff, &exp_in, &nu, &zero_b };
                if (!gpu_kimi_htod_async(rt->gpu, xg_d, z_gath, (size_t)nu * (size_t)exp_in * sizeof(float), 0) ||
                    !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_MATVEC_UNIVERSAL, gx_ff, 1u, 1u, 128u, 1u, 1u, 0u, 0, a1) ||
                    !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_MATVEC_UNIVERSAL, gx_ff, 1u, 1u, 128u, 1u, 1u, 0u, 0, a3) ||
                    !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_SITU_MUL, (unsigned)((tot_ff + 255) / 256), 1u, 1u, 256u, 1u, 1u, 0u, 0, as) ||
                    !gpu_kimi_launch(rt->gpu, GPU_KIMI_K_MATVEC_UNIVERSAL, gx_in, 1u, 1u, 128u, 1u, 1u, 0u, 0, a2)) {
                    gpu_moe_ran = false; break;
                }
                for (int u = 0; u < nu; u++) {
                    int t = ue->tok_idx[u];
                    uint64_t acc_d = rt->dev_tmp3 + (uint64_t)((size_t)t * (size_t)exp_in * sizeof(float));
                    uint64_t yu_d  = y_d + (uint64_t)((size_t)u * (size_t)exp_in * sizeof(float));
                    float wt = ue->tok_w[u];
                    void *aa[] = { &acc_d, &yu_d, &wt, &exp_in };
                    if (!gpu_kimi_launch(rt->gpu, GPU_KIMI_K_VEC_ADD_SCALE,
                                         (unsigned)((exp_in + 255) / 256), 1u, 1u, 256u, 1u, 1u, 0u, 0, aa)) {
                        gpu_moe_ran = false; break;
                    }
                }
                if (!gpu_moe_ran) break;
            }
        }
        if (!gpu_moe_ran) {
            (void)gpu_kimi_sync(rt->gpu);
            const char *fb = getenv("RUNNER_GPU_FALLBACK");
            if (fb && !strcmp(fb, "fail")) {
                fprintf(stderr, "error: kimi CUDA expert evaluation failed (RUNNER_GPU_FALLBACK=fail)\n");
                exit(3);
            }
            fprintf(stderr, "warning: kimi CUDA expert evaluation failed on layer %d; falling back to CPU\n", l);
            n_gpu_exp = 0;
            n_cpu_exp = 0;
            for (int ui = 0; ui < n_uniq; ui++) {
                if (!uniq[ui].async_deferred) cpu_ids[n_cpu_exp++] = ui;
            }
        }
    }

    // Parallel CPU rANS decompression for any CPU-assigned compressed cold misses
    for (int ci = 0; ci < n_cpu_exp; ci++) {
        km_uniq_exp *ue = &uniq[cpu_ids[ci]];
        if (!ue->is_rans_pkt) continue;
        if (!ue->rans_pkt_ptr) {
            for (int e = 0; e < n_extra_unpack; e++) free(extra_unpack_ptrs[e]);
            return false;
        }
        uint8_t *up_dst = (ue->unpack_slot >= 0 && rt->rans_unpack_buf)
                        ? (rt->rans_unpack_buf + (size_t)ue->unpack_slot * (size_t)s->cold_bundle_stride)
                        : (uint8_t *)malloc((size_t)s->cold_bundle_stride);
        if (!up_dst) {
            for (int e = 0; e < n_extra_unpack; e++) free(extra_unpack_ptrs[e]);
            return false;
        }
        if (ue->unpack_slot < 0) extra_unpack_ptrs[n_extra_unpack++] = up_dst;
        if (!km_rans_decode_capsule_cpu(ue->rans_pkt_ptr, (size_t)ue->rans_pkt_cap,
                                        raw_cold_tot, up_dst, m->tp)) {
            for (int e = 0; e < n_extra_unpack; e++) free(extra_unpack_ptrs[e]);
            return false;
        }
        ue->w1_ptr = up_dst;
        ue->w3_ptr = up_dst + s->cold_w1_bytes;
        ue->w2_ptr = up_dst + s->cold_w1_bytes + s->cold_w3_bytes;
        ue->is_rans_pkt = false;
    }

    // Run CPU AVX-512/AVX2 workers concurrently while GPU stream 0 executes!
    int nth = m->tp ? tpool_size(m->tp) : 1;
    if (nth < 1) nth = 1;
    float *partials = (float *)calloc((size_t)nth * (size_t)T * (size_t)exp_in, sizeof(float));
    if (!partials) {
        for (int e = 0; e < n_extra_unpack; e++) free(extra_unpack_ptrs[e]);
        return false;
    }
    km_cpu_moe_ctx cctx = {
        .exps = uniq, .cpu_ids = cpu_ids, .n_cpu = n_cpu_exp,
        .z_in = z_lat, .exp_in = exp_in, .n_ff_exp = s->n_ff_exp,
        .situ_beta = s->situ_beta, .situ_lin_beta = s->situ_linear_beta,
        .T = T, .nth = nth, .partials = partials, .failed = 0
    };
    if (m->tp && n_cpu_exp > 1)
        tpool_run(m->tp, km_cpu_moe_worker, &cctx, nth);
    else
        km_cpu_moe_worker(&cctx, 0, nth);
    if (atomic_load_explicit(&cctx.failed, memory_order_relaxed)) {
        if (gpu_moe_ran) (void)gpu_kimi_sync(rt->gpu);
        for (int e = 0; e < n_extra_unpack; e++) free(extra_unpack_ptrs[e]);
        free(partials);
        return false;
    }

    if (gpu_moe_ran) {
        if (!gpu_kimi_dtoh(rt->gpu, lat_sum, rt->dev_tmp3,
                           (size_t)T * (size_t)exp_in * sizeof(float))) {
            for (int e = 0; e < n_extra_unpack; e++) free(extra_unpack_ptrs[e]);
            free(partials);
            rt->dev_failed = true;
            return false;
        }
    }
    for (int th = 0; th < nth; th++) {
        const float *pt = partials + (size_t)th * (size_t)T * (size_t)exp_in;
        for (size_t i = 0; i < (size_t)T * (size_t)exp_in; i++) lat_sum[i] += pt[i];
    }
    free(partials);

    // Deterministic sweep-boundary DDR5 LRU insertion in k = 0 .. n_io - 1 order
    // (never overwrites active LRU slots during evaluation, and invariant to CQE completion order!)
    for (int k = 0; k < n_io; k++) {
        if (!io_ready[k]) continue;
        int ui = io_uniq_map[k];
        if (!uniq[ui].w1_ptr) continue;
        uint8_t *cached = km_lru_insert(rt, ly->moe_idx, uniq[ui].cold_idx);
        if (cached) memcpy(cached, uniq[ui].w1_ptr, raw_cold_tot);
    }
    for (int e = 0; e < n_extra_unpack; e++) free(extra_unpack_ptrs[e]);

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

    // 6. Add always-on Shared Experts (receiving untransformed x_ffn_norm!)
    if (s->n_ff_shexp > 0) {
        if (!km_matvec(m, rt, &ly->ffn_gate_shexp, x_ffn_norm, shexp_g,
                       D, s->n_ff_shexp, T, 0.0f, l, LW_GATE) ||
            !km_matvec(m, rt, &ly->ffn_up_shexp,   x_ffn_norm, shexp_u,
                       D, s->n_ff_shexp, T, 0.0f, l, LW_UP))
            return false;
        size_t tot_sh = (size_t)T * (size_t)s->n_ff_shexp;
        for (size_t i = 0; i < tot_sh; i++)
            shexp_g[i] = km_situ_elem(shexp_g[i], shexp_u[i], s->situ_beta, s->situ_linear_beta, NULL, NULL);
        if (!km_matvec(m, rt, &ly->ffn_down_shexp, shexp_g, mlp_out,
                       s->n_ff_shexp, D, T, 1.0f, l, LW_DOWN))
            return false;
    }
    return true;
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

    float *prefix = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    float *blocks = (float *)calloc((size_t)T * (size_t)max_blk * (size_t)D, sizeof(float));
    float *h_mix  = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    float *x_norm = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    float *sub_out = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    if (!prefix || !blocks || !h_mix || !x_norm || !sub_out) {
        free(prefix); free(blocks); free(h_mix); free(x_norm); free(sub_out);
        return false;
    }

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

        // Pre-attention AttnRes + RMSNorm
        if (s->attn_res_block_size > 0) {
            km_attn_res_mix_cpu(prefix, blocks, num_res_blocks, max_blk,
                                (const float *)ly->attn_res_norm.host, &ly->attn_res_proj,
                                h_mix, s->rms_eps, D, T);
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

            ok = km_matvec(m, rt, &ly->kda_q,  x_norm, q_raw, D,  KD, T, 0.0f, l, LW_Q) &&
                 km_matvec(m, rt, &ly->kda_k,  x_norm, k_raw, D,  KD, T, 0.0f, l, LW_K) &&
                 km_matvec(m, rt, &ly->kda_v,  x_norm, v_raw, D,  KD, T, 0.0f, l, LW_V) &&
                 km_matvec(m, rt, &ly->kda_fa, x_norm, fa,    D,  GR, T, 0.0f, -1, -1) &&
                 km_matvec(m, rt, &ly->kda_fb, fa,     raw_g, GR, KD, T, 0.0f, l, LW_ALPHA) &&
                 km_matvec(m, rt, &ly->kda_b,  x_norm, raw_b, D,  H,  T, 0.0f, l, LW_BETA) &&
                 km_matvec(m, rt, &ly->kda_g,  x_norm, g_out, D,  KD, T, 0.0f, l, LW_ZGATE);
            if (!ok) break;

            int ki = ly->kda_idx;
            float *st_layer = rt->kda_state_host + (size_t)ki * rt->kda_state_floats_per_layer;
            float *cv_layer = rt->kda_conv_host  + (size_t)ki * rt->kda_conv_floats_per_layer;
            int hist_len = CK - 1;

            const float *wq = (const float *)ly->kda_q_conv.host;
            const float *wk = (const float *)ly->kda_k_conv.host;
            const float *wv = (const float *)ly->kda_v_conv.host;
            const float *dt_b  = (const float *)ly->kda_dt_bias.host;
            const float *a_log = (const float *)ly->kda_a_log.host;
            const float *on_w  = (const float *)ly->kda_o_norm.host;
            bool use_lb = s->kda_gate_lower_bound < 0.0f;
            float inv_sqrt_hd = 1.0f / sqrtf((float)HD);

            for (int t = 0; t < T; t++) {
                // Causal ShortConv(K=4) + SiLU on q, k, v
                const float *in_arr[3] = {
                    q_raw + (size_t)t * (size_t)KD,
                    k_raw + (size_t)t * (size_t)KD,
                    v_raw + (size_t)t * (size_t)KD
                };
                float *out_arr[3] = {
                    q_c + (size_t)t * (size_t)KD,
                    k_c + (size_t)t * (size_t)KD,
                    v_c + (size_t)t * (size_t)KD
                };
                const float *w_arr[3] = { wq, wk, wv };
                for (int c = 0; c < 3; c++) {
                    float *chist = cv_layer + (size_t)c * (size_t)hist_len * (size_t)KD;
                    for (int d = 0; d < KD; d++) {
                        const float *wd = w_arr[c] + (size_t)d * (size_t)CK;
                        float acc = wd[CK - 1] * in_arr[c][d];
                        for (int hk = 0; hk < hist_len; hk++)
                            acc += wd[hk] * chist[(size_t)hk * (size_t)KD + (size_t)d];
                        for (int hk = 0; hk + 1 < hist_len; hk++)
                            chist[(size_t)hk * (size_t)KD + (size_t)d] =
                                chist[(size_t)(hk + 1) * (size_t)KD + (size_t)d];
                        if (hist_len > 0)
                            chist[(size_t)(hist_len - 1) * (size_t)KD + (size_t)d] = in_arr[c][d];
                        out_arr[c][d] = km_silu(acc);
                    }
                }

                // KDA recurrent update per head
                const float *qt_all = q_c   + (size_t)t * (size_t)KD;
                const float *kt_all = k_c   + (size_t)t * (size_t)KD;
                const float *vt_all = v_c   + (size_t)t * (size_t)KD;
                const float *gt_all = raw_g + (size_t)t * (size_t)KD;
                const float *bt_all = raw_b + (size_t)t * (size_t)H;
                const float *go_all = g_out + (size_t)t * (size_t)KD;
                float       *ot_all = o_rec + (size_t)t * (size_t)KD;

                for (int h = 0; h < H; h++) {
                    const float *qh = qt_all + h * HD;
                    const float *kh = kt_all + h * HD;
                    const float *vh = vt_all + h * HD;
                    const float *gh = gt_all + h * HD;
                    const float *dh = dt_b   + h * HD;
                    const float *goh = go_all + h * HD;
                    float *oh = ot_all + h * HD;
                    float *Sh = st_layer + (size_t)h * (size_t)HD * (size_t)HD;

                    float q2 = 0.0f, k2 = 0.0f;
                    for (int j = 0; j < HD; j++) {
                        q2 += qh[j] * qh[j];
                        k2 += kh[j] * kh[j];
                    }
                    float q_inv = (1.0f / sqrtf(q2 + 1e-6f)) * inv_sqrt_hd;
                    float k_inv = 1.0f / sqrtf(k2 + 1e-6f);
                    float A = p_expf(a_log[h]);
                    float beta = km_sigmoid(bt_all[h]);

                    float qn[128], kn[128], eg[128];
                    for (int j = 0; j < HD; j++) {
                        qn[j] = qh[j] * q_inv;
                        kn[j] = kh[j] * k_inv;
                        float gi = gh[j] + dh[j];
                        float gate = use_lb ? (s->kda_gate_lower_bound * km_sigmoid(A * gi))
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
                            dot_q += sj * qn[j];
                        }
                        oh[i] = dot_q;
                        oss += (double)dot_q * (double)dot_q;
                    }
                    // FusedRMSNormGated
                    float o_inv = 1.0f / sqrtf((float)(oss / (double)HD) + s->rms_eps);
                    for (int i = 0; i < HD; i++)
                        oh[i] = oh[i] * o_inv * on_w[i] * km_sigmoid(goh[i]);
                }

                // Record per-row KDA checkpoint into ring slot (2 + t) during speculative verify!
                if (record_kda_rows && (2 + t) < KIMI_SPEC_RING_SLOTS) {
                    int rslot = 2 + t;
                    float *dst_s = rt->kda_state_host +
                                   ((size_t)rslot * (size_t)s->n_kda_blocks + (size_t)ki) *
                                   rt->kda_state_floats_per_layer;
                    float *dst_c = rt->kda_conv_host +
                                   ((size_t)rslot * (size_t)s->n_kda_blocks + (size_t)ki) *
                                   rt->kda_conv_floats_per_layer;
                    memcpy(dst_s, st_layer, rt->kda_state_floats_per_layer * sizeof(float));
                    memcpy(dst_c, cv_layer, rt->kda_conv_floats_per_layer  * sizeof(float));
                }
            }

            ok = km_matvec(m, rt, &ly->kda_o, o_rec, sub_out, KD, D, T, 0.0f, l, LW_O);
        } else {
            // Gated DSA (Absorbed NoPE MLA + FP32 LayerNorm top-2048 indexer + g_proj output gate)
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

            ok = km_matvec(m, rt, &ly->attn_q_a,  x_norm, q_a,   D,  QL,       T, 0.0f, l, LW_Q) &&
                 km_matvec(m, rt, &ly->attn_kv_a, x_norm, kv_a,  D,  KVTOT,    T, 0.0f, l, LW_KVA);
            if (!ok) break;
            km_rmsnorm_cpu(q_a, (const float *)ly->attn_q_a_norm.host, q_res, s->rms_eps, QL, T);
            ok = km_matvec(m, rt, &ly->attn_q_b, q_res, q_all, QL, H * D_qk, T, 0.0f, -1, -1);
            if (ok && s->mla_use_output_gate)
                ok = km_matvec(m, rt, &ly->attn_g, x_norm, g_raw, D, VO, T, 0.0f, l, LW_ZGATE);
            if (!ok) break;

            // RMSNorm on kv_a[:KVL] -> kv_cn, store [kv_cn | k_pe] into MLA KV cache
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
                ok = km_matvec(m, rt, &ly->idx_wq_b,    q_res,  idx_q,  QL, IH * ID, T, 0.0f, -1, -1) &&
                     km_matvec(m, rt, &ly->idx_wk,      x_norm, idx_kr, D,  ID,      T, 0.0f, -1, -1) &&
                     km_matvec(m, rt, &ly->idx_weights, x_norm, idx_w,  D,  IH,      T, 0.0f, -1, -1);
                if (!ok) break;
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

            // Absorbed NoPE MLA per token & head:
            // kv_b_proj has shape [H * (D_no + D_v), KVL] -> per head h:
            //   W_Kb[h] is rows [h*(D_no+D_v) + 0 .. D_no-1], each length KVL
            //   W_Vb[h] is rows [h*(D_no+D_v) + D_no .. D_no+D_v-1], each length KVL
            // So q_lat[h, 0..KVL-1] = sum_{i=0..D_no-1} q_nope[h, i] * dequant(W_Kb[h, i])!
            // And o_head[h, j] = vec_dot(W_Vb[h, j], ctx_lat[h], KVL)!
            size_t kvb_rb = ggml_row_size(ly->attn_kv_b.type, (int64_t)KVL);
            float sm_scale = 1.0f / sqrtf((float)D_qk);
            int topk_cap = s->idx_topk > 0 ? s->idx_topk : rt->n_ctx;
            int32_t *sel_idx = (int32_t *)malloc((size_t)(topk_cap + 16) * sizeof(int32_t));
            float *row_tmp = (float *)malloc((size_t)KVL * sizeof(float));
            float *q_lat_h = (float *)malloc((size_t)KVL * sizeof(float));
            float *ctx_lat = (float *)malloc((size_t)KVL * sizeof(float));
            float *kvc_f32 = (float *)malloc((size_t)(topk_cap + 16) * (size_t)KVTOT * sizeof(float));
            float *logits_k = (float *)malloc((size_t)(topk_cap + 16) * sizeof(float));

            for (int t = 0; t < T; t++) {
                int seq_len = pos + t + 1;
                int32_t sel_cnt = seq_len;
                if (IH > 0 && seq_len > s->idx_topk) {
                    float idx_sc = (1.0f / sqrtf((float)IH)) * (1.0f / sqrtf((float)ID));
                    const float *iqt = idx_q + (size_t)t * (size_t)(IH * ID);
                    const float *iwt = idx_w + (size_t)t * (size_t)IH;
                    for (int sp = 0; sp < seq_len; sp++) {
                        const f16_t *iks = ik_cache + (size_t)sp * (size_t)ID;
                        float ks_f[256];
                        for (int d = 0; d < ID; d++) ks_f[d] = f16_to_f32(iks[d]);
                        float tot = 0.0f;
                        for (int ih = 0; ih < IH; ih++) {
                            const float *qih = iqt + ih * ID;
                            float dt = 0.0f;
                            for (int d = 0; d < ID; d++) dt += qih[d] * ks_f[d];
                            if (dt > 0.0f) tot += iwt[ih] * dt;
                        }
                        scores[sp] = tot * idx_sc;
                    }
                    km_dsa_select_topk(scores, seq_len, s->idx_topk, sel_idx, &sel_cnt);
                } else {
                    if (seq_len > topk_cap) {
                        sel_idx = (int32_t *)realloc(sel_idx, (size_t)seq_len * sizeof(int32_t));
                        kvc_f32 = (float *)realloc(kvc_f32, (size_t)seq_len * (size_t)KVTOT * sizeof(float));
                        logits_k = (float *)realloc(logits_k, (size_t)seq_len * sizeof(float));
                        topk_cap = seq_len;
                    }
                    for (int sp = 0; sp < seq_len; sp++) sel_idx[sp] = sp;
                    sel_cnt = seq_len;
                }

                // Materialize selected FP16 KV rows once across all 96 heads!
                for (int ki = 0; ki < sel_cnt; ki++) {
                    const f16_t *src_kv = mla_cache + (size_t)sel_idx[ki] * (size_t)KVTOT;
                    float *dst_f = kvc_f32 + (size_t)ki * (size_t)KVTOT;
                    for (int d = 0; d < KVTOT; d++) dst_f[d] = f16_to_f32(src_kv[d]);
                }

                const float *qt_base = q_all   + (size_t)t * (size_t)(H * D_qk);
                const float *gt_base = g_raw   + (size_t)t * (size_t)VO;
                float       *ot_base = o_heads + (size_t)t * (size_t)VO;

                for (int h = 0; h < H; h++) {
                    const float *q_no = qt_base + h * D_qk;
                    const float *q_pe = q_no + D_no;
                    const uint8_t *wkb_h = ly->attn_kv_b.host + (size_t)(h * (D_no + D_v)) * kvb_rb;
                    const uint8_t *wvb_h = wkb_h + (size_t)D_no * kvb_rb;

                    memset(q_lat_h, 0, (size_t)KVL * sizeof(float));
                    for (int i = 0; i < D_no; i++) {
                        float qi = q_no[i];
                        if (qi == 0.0f) continue;
                        dequant_row(ly->attn_kv_b.type, wkb_h + (size_t)i * kvb_rb, row_tmp, KVL);
                        for (int d = 0; d < KVL; d++) q_lat_h[d] += qi * row_tmp[d];
                    }

                    float mx = -1e30f;
                    for (int ki = 0; ki < sel_cnt; ki++) {
                        const float *kr = kvc_f32 + (size_t)ki * (size_t)KVTOT;
                        float dot = 0.0f;
                        for (int d = 0; d < KVL; d++)  dot += q_lat_h[d] * kr[d];
                        for (int d = 0; d < D_pe; d++) dot += q_pe[d]    * kr[KVL + d];
                        float lg = dot * sm_scale;
                        logits_k[ki] = lg;
                        if (lg > mx) mx = lg;
                    }
                    float denom = 0.0f;
                    memset(ctx_lat, 0, (size_t)KVL * sizeof(float));
                    for (int ki = 0; ki < sel_cnt; ki++) {
                        float w = p_expf(logits_k[ki] - mx);
                        denom += w;
                        const float *kr = kvc_f32 + (size_t)ki * (size_t)KVTOT;
                        for (int d = 0; d < KVL; d++) ctx_lat[d] += w * kr[d];
                    }
                    float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
                    for (int d = 0; d < KVL; d++) ctx_lat[d] *= inv_d;

                    float *oh = ot_base + h * D_v;
                    for (int j = 0; j < D_v; j++) {
                        float v = vec_dot(ly->attn_kv_b.type, wvb_h + (size_t)j * kvb_rb, ctx_lat, KVL);
                        if (s->mla_use_output_gate) v *= km_sigmoid(gt_base[h * D_v + j]);
                        oh[j] = v;
                    }
                }
            }

            free(sel_idx); free(row_tmp); free(q_lat_h); free(ctx_lat); free(kvc_f32); free(logits_k);
            ok = km_matvec(m, rt, &ly->attn_output, o_heads, sub_out, VO, D, T, 0.0f, l, LW_O);
        }
        if (!ok) break;

        for (size_t i = 0; i < (size_t)T * (size_t)D; i++) prefix[i] += sub_out[i];

        // Post-attention AttnRes + RMSNorm
        if (s->attn_res_block_size > 0) {
            km_attn_res_mix_cpu(prefix, blocks, num_res_blocks, max_blk,
                                (const float *)ly->ffn_res_norm.host, &ly->ffn_res_proj,
                                h_mix, s->rms_eps, D, T);
            km_rmsnorm_cpu(h_mix, (const float *)ly->ffn_norm.host, x_norm, s->rms_eps, D, T);
        } else {
            km_rmsnorm_cpu(prefix, (const float *)ly->ffn_norm.host, x_norm, s->rms_eps, D, T);
        }

        // FFN / LatentMoE
        if (ly->ffn == 'D') {
            float *scr = rt->scratch_host;
            float *fg = scr; scr += (size_t)T * (size_t)s->n_ff_dense;
            float *fu = scr; scr += (size_t)T * (size_t)s->n_ff_dense;
            ok = km_matvec(m, rt, &ly->ffn_gate, x_norm, fg, D, s->n_ff_dense, T, 0.0f, l, LW_GATE) &&
                 km_matvec(m, rt, &ly->ffn_up,   x_norm, fu, D, s->n_ff_dense, T, 0.0f, l, LW_UP);
            if (!ok) break;
            size_t tot_ff = (size_t)T * (size_t)s->n_ff_dense;
            for (size_t i = 0; i < tot_ff; i++)
                fg[i] = km_situ_elem(fg[i], fu[i], s->situ_beta, s->situ_linear_beta, NULL, NULL);
            ok = km_matvec(m, rt, &ly->ffn_down, fg, sub_out, s->n_ff_dense, D, T, 0.0f, l, LW_DOWN);
        } else {
            ok = km_run_latent_moe_chunk(m, rt, l, ly, x_norm, sub_out, T);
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

    if (ok && want_logits) {
        if (s->attn_res_block_size > 0) {
            km_attn_res_mix_cpu(prefix, blocks, num_res_blocks, max_blk,
                                (const float *)rt->out_attn_res_norm.host, &rt->out_attn_res_proj,
                                h_mix, s->rms_eps, D, T);
            km_rmsnorm_cpu(h_mix, (const float *)rt->output_norm.host, x_norm, s->rms_eps, D, T);
        } else {
            km_rmsnorm_cpu(prefix, (const float *)rt->output_norm.host, x_norm, s->rms_eps, D, T);
        }

        int t_start = keep_all ? 0 : (T - 1);
        int n_rows  = keep_all ? T : 1;
        float *dst_l = keep_all
                     ? (rt->logits_all + (size_t)batch_off * (size_t)s->n_vocab)
                     : m->logits;
        ok = km_matvec(m, rt, &rt->output, x_norm + (size_t)t_start * (size_t)D,
                       dst_l, D, s->n_vocab, n_rows, 0.0f, -1, -1);
        if (ok && keep_all) {
            memcpy(m->logits, dst_l + (size_t)(T - 1) * (size_t)s->n_vocab,
                   (size_t)s->n_vocab * sizeof(float));
        }
    }

    free(prefix); free(blocks); free(h_mix); free(x_norm); free(sub_out);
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

    int chunk_max = 16;
    if (keep_all && n > rt->max_batch) {
        rt->last_ok = false;
        return NULL;
    }
    for (int off = 0; off < n; off += chunk_max) {
        int c = n - off;
        if (c > chunk_max) c = chunk_max;
        bool last_c = (off + c == n);
        bool wl = want_logits && (keep_all || last_c);
        if (!km_forward_chunk(m, rt, tokens + off, c, pos + off, wl, keep_all, false, off)) {
            rt->last_ok = false;
            return NULL;
        }
    }
    rt->last_ok = true;
    return want_logits ? m->logits : NULL;
}

float *model_kimi_row(model_t *m, int b) {
    km_rt *rt = km_of(m);
    if (!rt || b < 0 || b >= rt->max_batch) return NULL;
    return rt->logits_all + (size_t)b * (size_t)rt->s.n_vocab;
}

// -----------------------------------------------------------------------------
// 10-Slot O(1) KDA Recurrent Rollback Ring & Speculative Verify
// -----------------------------------------------------------------------------
int model_kimi_rollback_max_rows(const model_t *m) {
    const km_rt *rt = km_cof(m);
    if (!rt) return 1;
    // Slot 0 = active state, Slot 1 = verify snap, Slots 2..9 = verify rows 0..7,
    // Slot 10 = dedicated durable prompt-cache mark -> max W = 8 (1 + 7 DSpark drafts)
    return KIMI_SPEC_RING_SLOTS - 3;
}

void model_kimi_recurrent_reset(model_t *m) {
    km_rt *rt = km_of(m);
    if (!rt) return;
    if (rt->s.n_kda_blocks > 0) {
        memset(rt->kda_state_host, 0,
               (size_t)KIMI_SPEC_RING_SLOTS * (size_t)rt->s.n_kda_blocks *
               rt->kda_state_floats_per_layer * sizeof(float));
        memset(rt->kda_conv_host, 0,
               (size_t)KIMI_SPEC_RING_SLOTS * (size_t)rt->s.n_kda_blocks *
               rt->kda_conv_floats_per_layer * sizeof(float));
    }
    rt->kda_snap_valid = false;
    rt->kda_mark_valid = false;
    rt->kda_verify_rows = 0;
    if (rt->dspark_bound) model_kimi_mtp_reset(m, 0);
}

static void km_copy_kda_slot(km_rt *rt, int dst_slot, int src_slot) {
    if (rt->s.n_kda_blocks <= 0 || dst_slot == src_slot) return;
    size_t sb = (size_t)rt->s.n_kda_blocks * rt->kda_state_floats_per_layer * sizeof(float);
    size_t cb = (size_t)rt->s.n_kda_blocks * rt->kda_conv_floats_per_layer  * sizeof(float);
    memcpy(rt->kda_state_host + (size_t)dst_slot * (size_t)rt->s.n_kda_blocks * rt->kda_state_floats_per_layer,
           rt->kda_state_host + (size_t)src_slot * (size_t)rt->s.n_kda_blocks * rt->kda_state_floats_per_layer, sb);
    memcpy(rt->kda_conv_host  + (size_t)dst_slot * (size_t)rt->s.n_kda_blocks * rt->kda_conv_floats_per_layer,
           rt->kda_conv_host  + (size_t)src_slot * (size_t)rt->s.n_kda_blocks * rt->kda_conv_floats_per_layer, cb);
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
    if (!rt || r < 0 || r >= rt->kda_verify_rows || (2 + r) >= (KIMI_SPEC_RING_SLOTS - 1))
        return false;
    // r is 0-based index of last kept verify row (engine passes acc - 1);
    // state after row r was checkpointed into ring slot (2 + r).
    km_copy_kda_slot(rt, 0, 2 + r);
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
    if (!km_forward_chunk(m, rt, tokens, n, pos, true, true, true, 0)) {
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
    for (int h = 0; h < n_heads; h++) {
        float *vh = vec + h * hd;
        double ss = 0.0;
        for (int d = 0; d < hd; d++) ss += (double)vh[d] * (double)vh[d];
        float inv = 1.0f / sqrtf((float)(ss / (double)hd) + eps);
        for (int d = 0; d < hd; d++) vh[d] = vh[d] * inv * norm_w[d];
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

static bool km_dspark_insert_context_pos(model_t *m, km_rt *rt, const float *aux_cat, int ctx_pos) {
    const kimi_shape *s = &rt->s;
    int D = s->n_embd;
    int kvd = s->dspark_kv_heads * s->dspark_head_dim;
    float *fc_out = (float *)malloc((size_t)D * sizeof(float));
    float *h_norm = (float *)malloc((size_t)D * sizeof(float));
    float *k_tmp  = (float *)malloc((size_t)kvd * sizeof(float));
    float *v_tmp  = (float *)malloc((size_t)kvd * sizeof(float));
    if (!fc_out || !h_norm || !k_tmp || !v_tmp) {
        free(fc_out); free(h_norm); free(k_tmp); free(v_tmp);
        return false;
    }
    bool ok = km_matvec(m, rt, &rt->dsp_fc, aux_cat, fc_out, s->n_dspark_aux * D, D, 1, 0.0f, -1, -1);
    km_rmsnorm_cpu(fc_out, (const float *)rt->dsp_hidden_norm.host, h_norm, s->dspark_rms_eps, D, 1);

    int slot = ctx_pos % rt->dsp_kv_cap;
    for (int dl = 0; ok && dl < s->n_dspark_layers; dl++) {
        km_dspark_layer *dly = &rt->dsp_layers[dl];
        ok = km_matvec(m, rt, &dly->attn_k, h_norm, k_tmp, D, kvd, 1, 0.0f, -1, -1) &&
             km_matvec(m, rt, &dly->attn_v, h_norm, v_tmp, D, kvd, 1, 0.0f, -1, -1);
        km_dspark_rope_qknorm_cpu(k_tmp, (const float *)dly->attn_k_norm.host, ctx_pos,
                                  s->dspark_rope_theta, s->dspark_rms_eps,
                                  s->dspark_kv_heads, s->dspark_head_dim);
        size_t off = ((size_t)dl * (size_t)rt->dsp_kv_cap + (size_t)slot) * (size_t)kvd;
        memcpy(rt->dsp_k_cache + off, k_tmp, (size_t)kvd * sizeof(float));
        memcpy(rt->dsp_v_cache + off, v_tmp, (size_t)kvd * sizeof(float));
    }
    free(fc_out); free(h_norm); free(k_tmp); free(v_tmp);
    return ok;
}

static bool km_dspark_propose_block(model_t *m, km_rt *rt, int anchor_pos, int32_t anchor_tok) {
    const kimi_shape *s = &rt->s;
    int B   = s->dspark_block_size > 0 ? s->dspark_block_size : 7;
    if (B > rt->dsp_block_cap) B = rt->dsp_block_cap;
    if (B <= 0 || !rt->dsp_block_logits) return false;
    int D   = s->n_embd;
    int QH  = s->dspark_heads;
    int KVH = s->dspark_kv_heads;
    int HD  = s->dspark_head_dim;
    int QD  = QH * HD;
    int KVD = KVH * HD;
    int FF  = s->dspark_ff;
    int MR  = s->dspark_markov_rank;

    float *H_cur  = (float *)calloc((size_t)B * (size_t)D, sizeof(float));
    float *X_n    = (float *)calloc((size_t)B * (size_t)D, sizeof(float));
    float *Q_all  = (float *)calloc((size_t)B * (size_t)QD, sizeof(float));
    float *K_all  = (float *)calloc((size_t)B * (size_t)KVD, sizeof(float));
    float *V_all  = (float *)calloc((size_t)B * (size_t)KVD, sizeof(float));
    float *A_out  = (float *)calloc((size_t)B * (size_t)QD, sizeof(float));
    float *Sub    = (float *)calloc((size_t)B * (size_t)D, sizeof(float));
    float *Fg     = (float *)calloc((size_t)B * (size_t)FF, sizeof(float));
    float *Fu     = (float *)calloc((size_t)B * (size_t)FF, sizeof(float));
    float *Base_L = rt->dsp_block_logits;
    float *M_emb  = (float *)calloc((size_t)MR, sizeof(float));
    float *M_bias = (float *)calloc((size_t)s->n_vocab, sizeof(float));
    if (!H_cur || !X_n || !Q_all || !K_all || !V_all || !A_out ||
        !Sub || !Fg || !Fu || !M_emb || !M_bias) {
        free(H_cur); free(X_n); free(Q_all); free(K_all); free(V_all); free(A_out);
        free(Sub); free(Fg); free(Fu); free(M_emb); free(M_bias);
        return false;
    }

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
        ok = km_matvec(m, rt, &dly->attn_q, X_n, Q_all, D, QD,  B, 0.0f, -1, -1) &&
             km_matvec(m, rt, &dly->attn_k, X_n, K_all, D, KVD, B, 0.0f, -1, -1) &&
             km_matvec(m, rt, &dly->attn_v, X_n, V_all, D, KVD, B, 0.0f, -1, -1);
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
        ok = km_matvec(m, rt, &dly->ffn_gate, X_n, Fg, D, FF, B, 0.0f, -1, -1) &&
             km_matvec(m, rt, &dly->ffn_up,   X_n, Fu, D, FF, B, 0.0f, -1, -1);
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
        // DSpark ConfidenceHead early-stop threshold; removed once `--draft-conf-min`
        // subsumes embedded DSpark confidence gating directly.
        const char *econf = getenv("RUNNER_KIMI_DSPARK_CONF_MIN");
        float conf_min = (econf && *econf) ? strtof(econf, NULL) : 0.0f;
        float conf_logits[32];
        bool have_conf = (conf_min > 0.0f && s->dspark_has_conf &&
                          rt->dsp_conf_w.host && rt->dsp_conf_b.host);
        if (have_conf) {
            if (!km_matvec(m, rt, &rt->dsp_conf_w, X_n, conf_logits, D, 2, B, 0.0f, -1, -1))
                have_conf = false;
        }
        const float *cb = have_conf ? (const float *)rt->dsp_conf_b.host : NULL;

        size_t w1_rb = ggml_row_size(rt->dsp_markov_w1.type, (int64_t)MR);
        int32_t prev_tok = anchor_tok;
        int eff_B = 0;
        float cum_conf = 1.0f;
        rt->dsp_cached_cursor = 0;
        for (int q = 0; q < B; q++) {
            if (have_conf && q > 0) {
                float c0 = conf_logits[2 * q + 0] + cb[0];
                float c1 = conf_logits[2 * q + 1] + cb[1];
                float p_acc = 1.0f / (1.0f + p_expf(c0 - c1));
                cum_conf *= p_acc;
                if (cum_conf < conf_min) break;
            }
            if (prev_tok < 0 || prev_tok >= s->n_vocab) prev_tok = 0;
            dequant_row(rt->dsp_markov_w1.type,
                        rt->dsp_markov_w1.host + (size_t)prev_tok * w1_rb, M_emb, MR);
            if (!km_matvec(m, rt, &rt->dsp_markov_w2, M_emb, M_bias,
                           MR, s->n_vocab, 1, 0.0f, -1, -1)) {
                ok = false; break;
            }
            float *lq = Base_L + (size_t)q * (size_t)s->n_vocab;
            int best_id = 0;
            float best_v = lq[0] + M_bias[0];
            lq[0] = best_v;
            for (int v = 1; v < s->n_vocab; v++) {
                float lv = lq[v] + M_bias[v];
                lq[v] = lv;
                if (lv > best_v) { best_v = lv; best_id = v; }
            }
            rt->dsp_cached_drafts[q] = (int32_t)best_id;
            prev_tok = (int32_t)best_id;
            eff_B++;
        }
        rt->dsp_cached_n = eff_B;
        if (ok) {
            rt->stats.dspark_rounds++;
            rt->stats.dspark_drafted += (uint64_t)eff_B;
        }
    }

    free(H_cur); free(X_n); free(Q_all); free(K_all); free(V_all); free(A_out);
    free(Sub); free(Fg); free(Fu); free(M_emb); free(M_bias);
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
        if (!km_dspark_insert_context_pos(m, rt, rt->dsp_pending_aux, cpos))
            return false;
        rt->dsp_ctx_pos = cpos + 1;
        rt->dsp_has_pending = false;
    }
    rt->dsp_last_tok = tok;
    rt->dsp_feed_pos++;
    rt->dsp_cached_n = 0;
    rt->dsp_cached_cursor = 0;
    return true;
}

float *model_kimi_mtp_draft_logits(model_t *m) {
    km_rt *rt = km_of(m);
    if (!rt || !rt->dspark_bound) return NULL;
    int anchor_pos = rt->dsp_feed_pos - 1;
    if (anchor_pos < 0) anchor_pos = 0;
    if (!km_dspark_propose_block(m, rt, anchor_pos, rt->dsp_last_tok) || rt->dsp_cached_n <= 0)
        return NULL;
    rt->dsp_cached_cursor = 1;
    return rt->dsp_block_logits;
}

int model_kimi_mtp_draft_token(model_t *m) {
    km_rt *rt = km_of(m);
    if (!rt || !rt->dspark_bound) return -1;
    int anchor_pos = rt->dsp_feed_pos - 1;
    if (anchor_pos < 0) anchor_pos = 0;
    if (!km_dspark_propose_block(m, rt, anchor_pos, rt->dsp_last_tok) || rt->dsp_cached_n <= 0)
        return -1;
    rt->dsp_cached_cursor = 1;
    return (int)rt->dsp_cached_drafts[0];
}

float *model_kimi_mtp_step(model_t *m, const float *h, int32_t tok, int pos) {
    (void)h; (void)tok; (void)pos;
    km_rt *rt = km_of(m);
    if (!rt || !rt->dspark_bound || rt->dsp_cached_cursor >= rt->dsp_cached_n) return NULL;
    int q = rt->dsp_cached_cursor++;
    return rt->dsp_block_logits + (size_t)q * (size_t)rt->s.n_vocab;
}

int model_kimi_mtp_step_token(model_t *m, const float *h, int32_t tok, int pos) {
    (void)h; (void)tok; (void)pos;
    km_rt *rt = km_of(m);
    if (!rt || !rt->dspark_bound || rt->dsp_cached_cursor >= rt->dsp_cached_n) return -1;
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
    if (rt->lru_arena && rt->lru_slots_per_layer > 0) {
        fn(rt->lru_arena,
           (size_t)rt->s.n_moe_blocks * (size_t)rt->lru_slots_per_layer *
           (size_t)rt->s.cold_bundle_stride, ctx);
    }
}
void model_kimi_get_stats(const model_t *m, kimi_runtime_stats *st) {
    const km_rt *rt = km_cof(m);
    if (!st) return;
    if (!rt) { memset(st, 0, sizeof(*st)); return; }
    *st = rt->stats;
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
                        if (s->cold_rans && rans_tmp) {
                            (void)km_rans_decode_capsule_cpu(rec, (size_t)req_len, raw_c_tot, rans_tmp, m->tp);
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
    float *h_out  = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    float *x_out  = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    float *logits = (float *)calloc((size_t)T * (size_t)s->n_vocab, sizeof(float));
    float *d_log  = (float *)calloc((size_t)T * (size_t)s->n_vocab, sizeof(float));
    float *dx_out = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    float *dh_out = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    float *d_pref = (float *)calloc((size_t)T * (size_t)D, sizeof(float));
    float *d_blks = (float *)calloc((size_t)T * (size_t)max_blk * (size_t)D, sizeof(float));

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
                        if (s->cold_rans && rans_bwd_tmp) {
                            (void)km_rans_decode_capsule_cpu(rec, (size_t)req_len, raw_cb_bwd, rans_bwd_tmp, m->tp);
                            rec = rans_bwd_tmp;
                        }
                        w1 = rec; w3 = rec + s->cold_w1_bytes; w2 = rec + s->cold_w1_bytes + s->cold_w3_bytes;
                    }
                    size_t rb_in = ggml_row_size(qt, (int64_t)exp_in);
                    size_t rb_ff = ggml_row_size(qt, (int64_t)NFF);
                    for (int r = 0; r < NFF; r++) {
                        g_tmp[r] = vec_dot(qt, w1 + (size_t)r * rb_in, zt, exp_in);
                        u_tmp[r] = vec_dot(qt, w3 + (size_t)r * rb_in, zt, exp_in);
                        m_tmp[r] = km_situ_elem(g_tmp[r], u_tmp[r], s->situ_beta, s->situ_linear_beta, NULL, NULL);
                        dm_tmp[r] = 0.0f;
                    }
                    double dot_dy_ey = 0.0;
                    for (int r = 0; r < exp_in; r++) {
                        float ey_r = vec_dot(qt, w2 + (size_t)r * rb_ff, m_tmp, NFF);
                        dot_dy_ey += (double)dy_l[r] * (double)ey_r;
                        float dyr = wi * dy_l[r];
                        dequant_row(qt, w2 + (size_t)r * rb_ff, wr_tmp, NFF);
                        for (int c = 0; c < NFF; c++) dm_tmp[c] += dyr * wr_tmp[c];
                    }
                    dw_raw[i] = dot_dy_ey;
                    sum_w_dw += (double)wi * dot_dy_ey;
                    for (int r = 0; r < NFF; r++) {
                        float dg, du;
                        (void)km_situ_elem(g_tmp[r], u_tmp[r], s->situ_beta, s->situ_linear_beta, &dg, &du);
                        float dgr = dm_tmp[r] * dg, dur = dm_tmp[r] * du;
                        dequant_row(qt, w1 + (size_t)r * rb_in, wr_tmp, exp_in);
                        for (int c = 0; c < exp_in; c++) dzt[c] += dgr * wr_tmp[c];
                        dequant_row(qt, w3 + (size_t)r * rb_in, wr_tmp, exp_in);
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
    return true;
}

bool model_kimi_train_logits(model_t *m, const int32_t *toks, int T, float *logits) {
    return logits && km_lora_fwd_bwd(m, toks, T, NULL, NULL, logits, false);
}

bool model_kimi_lora_backward(model_t *m, const int32_t *toks, int T,
                              const float *pos_w, double *loss_out) {
    return km_lora_fwd_bwd(m, toks, T, pos_w, loss_out, NULL, true);
}
