// NemoChonk-Nano-95B-A7B-Preview ("nemochonk") GGUF header validator and
// 16 GB VRAM + 64 GB DDR5 memory planner (`runner fit` / `runner --info fit`).
#include "nemochonk.h"

#include "compat.h"
#include "fitjson.h"
#include "lora_internal.h"
#include "gpu.h"
#include "quants.h"

#include <inttypes.h>
#include <stdarg.h>
#ifdef RUNNER_GPU_METAL
#include <stdatomic.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t nc_a256(uint64_t x) { return (x + 255u) & ~(uint64_t)255u; }

bool nemochonk_kv_lend_enabled(void) {
    const char *lend = getenv("RUNNER_NC_KV_LEND");
    return !(lend && (!strcmp(lend, "0") || !strcmp(lend, "off")));
}

bool nemochonk_can_warm_pool(const nemochonk_shape *s, const nemochonk_layout *L,
                             bool fast_route_ok, bool hot_experts_given,
                             float pcie_frac, bool has_lora,
                             uint64_t *slice_b_out, int *max_rem_out) {
    if (slice_b_out) *slice_b_out = 0ULL;
    if (max_rem_out) *max_rem_out = 0;
    if (!s || !L || s->compact_host || !nemochonk_kv_lend_enabled()) return false;
    bool warm_homog = s->n_moe_blocks > 0;
    uint64_t slice_b = 0ULL;
    int max_rem = s->n_expert;
    for (int b = 0; b < s->n_trunk; b++) {
        if (s->block_ffn[b] != 'E') continue;
        if (s->eff_hot[b] < s->file_hot[b] && s->hot_exp_type[b] != s->warm_exp_type[b])
            warm_homog = false;
        uint64_t ww1 = L->w1_warm_slice[b], ww2 = L->w2_warm_slice[b];
        if (ww1 == 0 || ww1 != ww2 || (ww1 & 15ULL) != 0ULL) warm_homog = false;
        if (slice_b == 0) slice_b = ww1;
        else if (slice_b != ww1) warm_homog = false;
        int rem = s->n_expert - (int)s->eff_hot[b];
        if (rem < max_rem) max_rem = rem;
    }
    if (slice_b_out) *slice_b_out = slice_b;
    if (max_rem_out) *max_rem_out = max_rem > 0 ? max_rem : 0;
    const char *tc = getenv("RUNNER_TEST_NC_KV_CHUNK");
    const bool test_chunk_on = tc && *tc;
    const bool fast_cuda = (s->n_expert >= 64) && !has_lora && fast_route_ok;
    return (fast_cuda || test_chunk_on) && !hot_experts_given && pcie_frac <= 0.0f &&
           !has_lora && (s->n_expert >= 256 || test_chunk_on) &&
           warm_homog && max_rem > 0 && slice_b > 0;
}

#ifdef RUNNER_GPU_CUDA
static int nc_mqa_chunk_shift_cfg(bool *forced_out) {
    if (forced_out) *forced_out = false;
    if (!nemochonk_kv_lend_enabled()) return 0;
    const char *tc = getenv("RUNNER_TEST_NC_KV_CHUNK");
    if (tc && *tc) {
        long v = strtol(tc, NULL, 10);
        if (v >= 8 && v <= 65536 && (v & (v - 1)) == 0) {
            int sh = 0;
            while ((1L << sh) < v) sh++;
            if (forced_out) *forced_out = true;
            return sh;
        }
    }
    return 14; // 16,384 tokens per chunk (~66 MiB across 8 Sparse-MQA blocks)
}
#endif

#if defined(__GNUC__)
__attribute__((format(printf, 3, 4)))
#endif
static int nc_fail(char *why, size_t cap, const char *fmt, ...) {
    if (why && cap > 0) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(why, cap, fmt, ap);
        va_end(ap);
    }
    return -1;
}

static const gguf_tensor *nc_require_tensor(gguf_file *g, const char *name,
                                            uint32_t dims, uint64_t ne0,
                                            uint64_t ne1, uint64_t ne2,
                                            char *why, size_t cap) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    if (!t) {
        nc_fail(why, cap, "missing required tensor '%s'", name);
        return NULL;
    }
    if (t->n_dims != dims || t->ne[0] != ne0 ||
        (dims >= 2 && t->ne[1] != ne1) || (dims >= 3 && t->ne[2] != ne2)) {
        nc_fail(why, cap, "tensor '%s' has shape [%llu,%llu,%llu] (%u-D), expected [%llu,%llu,%llu] (%u-D)",
                name, (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
                (unsigned long long)t->ne[2], t->n_dims,
                (unsigned long long)ne0, (unsigned long long)ne1,
                (unsigned long long)ne2, dims);
        return NULL;
    }
    return t;
}

static bool nc_is_norm_dtype(int t) {
    return t == T_BF16 || t == T_F32 || t == T_F16;
}

static bool nc_is_ge8bit_dtype(int t) {
    return t == T_Q8_0 || t == T_BF16 || t == T_F16 || t == T_F32;
}

static bool nc_is_kquant_dtype(int t) {
    return t == T_Q4_K || t == T_Q5_K || t == T_Q6_K;
}

static bool nc_is_dense_mat_dtype(int t, uint64_t n_in) {
    return nc_is_ge8bit_dtype(t) || (nc_is_kquant_dtype(t) && (n_in & 255u) == 0u);
}

static bool nc_is_routed_exp_dtype(int t) {
    return t == T_MXFP4 || t == T_IQ3_XXS || t == T_IQ3_S;
}

static bool nc_host_iq(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S;
}

int nemochonk_validate_gguf_header(gguf_file *g, nemochonk_shape *s,
                                   int hot_override, bool charge_mtp,
                                   char *why, size_t why_cap) {
    if (why && why_cap) why[0] = 0;
    if (!g || !s) return nc_fail(why, why_cap, "null GGUF handle");
    memset(s, 0, sizeof *s);

    const char *arch = gguf_get_str(g, "general.architecture", "");
    if (strcmp(arch, "nemochonk") != 0)
        return nc_fail(why, why_cap, "architecture is '%s', expected 'nemochonk'", arch);

    int n_blocks = (int)gguf_get_u32(g, "nemochonk.block_count", 0);
    int n_mtp    = (int)gguf_get_u32(g, "nemochonk.nextn_predict_layers", 0);
    if (n_blocks <= 0 || n_blocks > NEMOCHONK_MAX_BLOCKS || n_mtp < 0 || n_mtp > 1 || n_blocks <= n_mtp)
        return nc_fail(why, why_cap, "invalid nemochonk.block_count=%d nextn=%d", n_blocks, n_mtp);

    s->n_blocks     = n_blocks;
    s->n_mtp        = n_mtp;
    s->n_trunk      = n_blocks - n_mtp;
    s->n_embd       = (int)gguf_get_u32(g, "nemochonk.embedding_length", 0);
    s->n_vocab      = (int)gguf_get_u32(g, "nemochonk.vocab_size", 0);
    s->n_ctx_train  = (int)gguf_get_u32(g, "nemochonk.context_length", 262144);
    s->n_head       = (int)gguf_get_u32(g, "nemochonk.attention.head_count", 0);
    s->head_dim     = (int)gguf_get_u32(g, "nemochonk.attention.key_length", 0);
    int v_dim       = (int)gguf_get_u32(g, "nemochonk.attention.value_length", 0);
    s->idx_heads    = (int)gguf_get_u32(g, "nemochonk.attention.indexer.head_count", 0);
    s->idx_dim      = (int)gguf_get_u32(g, "nemochonk.attention.indexer.key_length", 0);
    s->idx_topk     = (int)gguf_get_u32(g, "nemochonk.attention.indexer.top_k", 0);
    s->gdp_conv_k   = (int)gguf_get_u32(g, "nemochonk.ssm.conv_kernel", 0);
    s->gdp_qk_heads = (int)gguf_get_u32(g, "nemochonk.ssm.group_count", 0);
    s->gdp_qk_dim   = (int)gguf_get_u32(g, "nemochonk.ssm.state_size", 0);
    s->gdp_v_heads  = (int)gguf_get_u32(g, "nemochonk.ssm.time_step_rank", 0);
    int ssm_inner   = (int)gguf_get_u32(g, "nemochonk.ssm.inner_size", 0);
    s->hc_count     = (int)gguf_get_u32(g, "nemochonk.hyper_connection.count", 0);
    s->n_expert     = (int)gguf_get_u32(g, "nemochonk.expert_count", 0);
    s->n_expert_used = (int)gguf_get_u32(g, "nemochonk.expert_used_count", 0);
    s->n_expert_shared = (int)gguf_get_u32(g, "nemochonk.expert_shared_count", 0);
    s->moe_latent   = (int)gguf_get_u32(g, "nemochonk.moe_latent_size", 0);
    s->routed_scale = gguf_get_f32(g, "nemochonk.expert_weights_scale", 3.16f);
    s->rms_eps      = gguf_get_f32(g, "nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    s->ln_eps       = gguf_get_f32(g, "nemochonk.attention.layer_norm_epsilon", 1e-6f);

    if (s->n_vocab <= 0) {
        gguf_kv *toks = gguf_get(g, "tokenizer.ggml.tokens");
        if (toks && toks->type == GGUF_T_ARR) s->n_vocab = (int)toks->arr_n;
    }

    if (s->n_embd <= 0 || s->n_vocab <= 0 || s->n_head <= 0 || s->head_dim <= 0 ||
        s->head_dim != v_dim || s->idx_heads <= 0 || s->idx_dim <= 0 || s->idx_topk <= 0 ||
        s->gdp_conv_k != 4 || s->gdp_qk_heads <= 0 || s->gdp_qk_heads != s->gdp_v_heads ||
        s->gdp_qk_dim <= 0 || ssm_inner <= 0 || ssm_inner % s->gdp_v_heads != 0 ||
        s->hc_count != 3 || s->n_expert <= 0 || s->n_expert > NEMOCHONK_MAX_EXPERTS ||
        s->n_expert_used <= 0 || s->n_expert_used > s->n_expert ||
        s->n_expert_shared != 1 || s->moe_latent <= 0) {
        return nc_fail(why, why_cap, "invalid NemoChonk metadata geometry");
    }
    s->gdp_v_dim = ssm_inner / s->gdp_v_heads;

    const char *bspace = gguf_get_str(g, "nemochonk.router_bias_space", "");
    if (strcmp(bspace, "score") != 0 && strcmp(bspace, "logit") != 0)
        return nc_fail(why, why_cap, "unsupported nemochonk.router_bias_space '%s'", bspace);

    if (hot_override > s->n_expert)
        return nc_fail(why, why_cap, "--hot-experts %d exceeds model expert_count %d",
                       hot_override, s->n_expert);

    gguf_kv *w_off = gguf_get(g, "nemochonk.warm_region_offset");
    if (w_off && (w_off->type == GGUF_T_U64 || w_off->type == GGUF_T_U32))
        s->warm_region_offset = w_off->v.u64;

    gguf_kv *perm_kv = gguf_get(g, "nemochonk.expert_permutation");
    if (perm_kv) {
        if (perm_kv->type != GGUF_T_ARR ||
            perm_kv->arr_n != (uint64_t)s->n_blocks * (uint64_t)s->n_expert)
            return nc_fail(why, why_cap, "nemochonk.expert_permutation length mismatch");
        s->has_perm = true;
        for (int b = 0; b < s->n_blocks; b++) {
            for (int e = 0; e < s->n_expert; e++) {
                uint32_t p = gguf_get_u32_idx(g, "nemochonk.expert_permutation",
                                              (uint64_t)b * (uint64_t)s->n_expert + (uint64_t)e,
                                              UINT32_MAX);
                if (p >= (uint32_t)s->n_expert)
                    return nc_fail(why, why_cap, "expert_permutation[%d][%d]=%u out of range", b, e, p);
                s->perm[b * NEMOCHONK_MAX_EXPERTS + e] = (uint16_t)p;
            }
        }
    } else {
        for (int b = 0; b < s->n_blocks; b++)
            for (int e = 0; e < s->n_expert; e++)
                s->perm[b * NEMOCHONK_MAX_EXPERTS + e] = (uint16_t)e;
    }

    // Validate top-level trunk tensors
    const gguf_tensor *t_tok  = nc_require_tensor(g, "token_embd.weight",  2, (uint64_t)s->n_embd, (uint64_t)s->n_vocab, 1, why, why_cap);
    const gguf_tensor *t_out  = nc_require_tensor(g, "output.weight",      2, (uint64_t)s->n_embd, (uint64_t)s->n_vocab, 1, why, why_cap);
    const gguf_tensor *t_norm = nc_require_tensor(g, "output_norm.weight", 1, (uint64_t)s->n_embd, 1, 1, why, why_cap);
    const gguf_tensor *t_hcr  = nc_require_tensor(g, "hc_head_read.weight", 1, (uint64_t)s->hc_count, 1, 1, why, why_cap);
    if (!t_tok || !t_out || !t_norm || !t_hcr) return -1;
    if (!nc_is_dense_mat_dtype((int)t_tok->type, t_tok->ne[0]) ||
        !nc_is_dense_mat_dtype((int)t_out->type, t_out->ne[0]))
        return nc_fail(why, why_cap, "token_embd / output have unsupported type (%s / %s)",
                       ggml_type_name(t_tok->type), ggml_type_name(t_out->type));
    if (!nc_is_norm_dtype((int)t_norm->type) || !nc_is_norm_dtype((int)t_hcr->type))
        return nc_fail(why, why_cap, "output_norm / hc_head_read must stay float/BF16");

    s->dense_shared_bytes += t_tok->nbytes + t_out->nbytes + t_norm->nbytes + t_hcr->nbytes;
    s->dense_arena_bytes += nc_a256(t_tok->nbytes) + nc_a256(t_out->nbytes) + nc_a256(t_norm->nbytes) +
                            nc_a256(t_hcr->nbytes);

    for (uint64_t i = 0; i < g->n_tensors; i++)
        s->total_weight_bytes += g->tensors[i].nbytes;

    for (int b = 0; b < s->n_blocks; b++) {
        const bool is_mtp = b >= s->n_trunk;
        uint32_t kv_h  = gguf_get_u32_idx(g, "nemochonk.attention.head_count_kv", (uint64_t)b, 0);
        uint32_t ff_d  = gguf_get_u32_idx(g, "nemochonk.feed_forward_length", (uint64_t)b, 0);
        uint32_t ff_e  = gguf_get_u32_idx(g, "nemochonk.expert_feed_forward_length", (uint64_t)b, 0);

        s->block_mixer[b] = (kv_h == 0) ? 'M' : '*';
        s->block_ffn[b]   = (ff_e > 0) ? 'E' : (ff_d > 0) ? '-' : 0;
        if (!is_mtp) {
            if (s->block_mixer[b] == 'M') s->n_gdp_blocks++;
            else {
                s->n_mqa_blocks++;
                s->n_head_kv = (int)kv_h;
            }
            if (s->block_ffn[b] == '-') {
                s->n_dense_ffn_blocks++;
                s->n_ff_dense = (int)ff_d;
            } else if (s->block_ffn[b] == 'E') {
                s->n_moe_blocks++;
                s->n_ff_exp = (int)ff_e;
            }
        } else if (s->n_ff_exp == 0 && ff_e > 0) {
            s->n_ff_exp = (int)ff_e;
        }

        uint64_t *nonexp_acc = is_mtp ? &s->mtp_nonexp_bytes : &s->dense_shared_bytes;
        uint64_t *arena_acc = is_mtp ? &s->mtp_arena_bytes : &s->dense_arena_bytes;   // as the load packs them
#define NC_ACC(nb) do { *nonexp_acc += (nb); *arena_acc += nc_a256(nb); } while (0)
        char nm[128];
        const gguf_tensor *t;

        snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", b);
        t = nc_require_tensor(g, nm, 1, (uint64_t)s->n_embd, 1, 1, why, why_cap);
        if (!t || !nc_is_norm_dtype((int)t->type))
            return why[0] ? -1 : nc_fail(why, why_cap, "%s must be BF16/F32", nm);
        NC_ACC(t->nbytes);

        if (!is_mtp) {
            snprintf(nm, sizeof nm, "blk.%d.hc_attn_read.weight", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->hc_count, 1, 1, why, why_cap);
            if (!t) return -1;
            NC_ACC(t->nbytes);
            snprintf(nm, sizeof nm, "blk.%d.hc_attn_write.weight", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->hc_count, 1, 1, why, why_cap);
            if (!t) return -1;
            NC_ACC(t->nbytes);
            snprintf(nm, sizeof nm, "blk.%d.hc_attn_mix.weight", b);
            t = nc_require_tensor(g, nm, 2, (uint64_t)s->hc_count, (uint64_t)s->hc_count, 1, why, why_cap);
            if (!t) return -1;
            NC_ACC(t->nbytes);
        } else {
            snprintf(nm, sizeof nm, "blk.%d.nextn.eh_proj.weight", b);
            t = nc_require_tensor(g, nm, 2, (uint64_t)(2 * s->n_embd), (uint64_t)s->n_embd, 1, why, why_cap);
            if (!t) return -1;
            if (!nc_is_dense_mat_dtype((int)t->type, t->ne[0]))
                return nc_fail(why, why_cap, "%s has unsupported type %s", nm, ggml_type_name(t->type));
            NC_ACC(t->nbytes);
            const char * const mtp_norms[3] = { "enorm", "hnorm", "shared_head.norm" };
            for (int k = 0; k < 3; k++) {
                snprintf(nm, sizeof nm, "blk.%d.nextn.%s.weight", b, mtp_norms[k]);
                t = nc_require_tensor(g, nm, 1, (uint64_t)s->n_embd, 1, 1, why, why_cap);
                if (!t || !nc_is_norm_dtype((int)t->type))
                    return why[0] ? -1 : nc_fail(why, why_cap, "%s must be BF16/F32", nm);
                NC_ACC(t->nbytes);
            }
        }

        if (s->block_mixer[b] == 'M') {
            uint64_t qdim = (uint64_t)s->gdp_qk_heads * (uint64_t)s->gdp_qk_dim;
            uint64_t vdim = (uint64_t)s->gdp_v_heads * (uint64_t)s->gdp_v_dim;
            uint64_t cdim = qdim + 3ULL * (qdim + vdim);

            const struct { const char *suf; uint64_t n0, n1; int kind; } mats[] = {
                { "attn_q.weight",      (uint64_t)s->n_embd, qdim, 1 },
                { "attn_k.weight",      (uint64_t)s->n_embd, qdim * 3ULL, 1 },
                { "attn_v.weight",      (uint64_t)s->n_embd, vdim * 3ULL, 1 },
                { "attn_gate.weight",   (uint64_t)s->n_embd, vdim, 1 },
                { "attn_output.weight", vdim, (uint64_t)s->n_embd, 1 },
                { "ssm_conv1d.weight",  (uint64_t)s->gdp_conv_k, cdim, 0 },
                { "ssm_alpha.weight",   (uint64_t)s->n_embd, (uint64_t)s->gdp_qk_heads, 2 },
                { "ssm_beta.weight",    (uint64_t)s->n_embd, (uint64_t)s->gdp_qk_heads * 3ULL, 2 },
            };
            for (size_t k = 0; k < sizeof mats / sizeof mats[0]; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", b, mats[k].suf);
                t = nc_require_tensor(g, nm, 2, mats[k].n0, mats[k].n1, 1, why, why_cap);
                if (!t) return -1;
                if (mats[k].kind == 2 && !nc_is_ge8bit_dtype((int)t->type))
                    return nc_fail(why, why_cap, "%s has sub-8-bit type %s (forbidden)",
                                   nm, ggml_type_name(t->type));
                if (mats[k].kind == 1 && !nc_is_dense_mat_dtype((int)t->type, mats[k].n0))
                    return nc_fail(why, why_cap, "%s has unsupported type %s",
                                   nm, ggml_type_name(t->type));
                NC_ACC(t->nbytes);
            }
            snprintf(nm, sizeof nm, "blk.%d.ssm_a", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->gdp_qk_heads, 1, 1, why, why_cap);
            if (!t) return -1;
            NC_ACC(t->nbytes);
            snprintf(nm, sizeof nm, "blk.%d.ssm_dt.bias", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->gdp_qk_heads, 1, 1, why, why_cap);
            if (!t) return -1;
            NC_ACC(t->nbytes);
            snprintf(nm, sizeof nm, "blk.%d.ssm_norm.weight", b);
            t = nc_require_tensor(g, nm, 1, vdim, 1, 1, why, why_cap);
            if (!t || !nc_is_norm_dtype((int)t->type))
                return why[0] ? -1 : nc_fail(why, why_cap, "%s must be BF16/F32", nm);
            NC_ACC(t->nbytes);
        } else {
            uint64_t qdim = (uint64_t)s->n_head * (uint64_t)s->head_dim;
            uint64_t kvdim = (uint64_t)kv_h * (uint64_t)s->head_dim;
            uint64_t iqdim = (uint64_t)s->idx_heads * (uint64_t)s->idx_dim;
            const struct { const char *suf; uint64_t n0, n1; bool ge8; } mats[] = {
                { "attn_q.weight",           (uint64_t)s->n_embd, qdim, false },
                { "attn_k.weight",           (uint64_t)s->n_embd, kvdim, false },
                { "attn_v.weight",           (uint64_t)s->n_embd, kvdim, false },
                { "attn_output.weight",      qdim, (uint64_t)s->n_embd, false },
                { "indexer.attn_q_b.weight", (uint64_t)s->n_embd, iqdim, true },
                { "indexer.attn_k.weight",   (uint64_t)s->n_embd, (uint64_t)s->idx_dim, true },
                { "indexer.proj.weight",     (uint64_t)s->n_embd, (uint64_t)s->idx_heads, true },
            };
            for (size_t k = 0; k < sizeof mats / sizeof mats[0]; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", b, mats[k].suf);
                t = nc_require_tensor(g, nm, 2, mats[k].n0, mats[k].n1, 1, why, why_cap);
                if (!t) return -1;
                if (mats[k].ge8 && !nc_is_ge8bit_dtype((int)t->type))
                    return nc_fail(why, why_cap, "%s has sub-8-bit type %s (forbidden)",
                                   nm, ggml_type_name(t->type));
                if (!mats[k].ge8 && !nc_is_dense_mat_dtype((int)t->type, mats[k].n0))
                    return nc_fail(why, why_cap, "%s has unsupported type %s",
                                   nm, ggml_type_name(t->type));
                NC_ACC(t->nbytes);
            }
            const struct { const char *suf; uint64_t n0; } norms[] = {
                { "indexer.q_norm.weight", (uint64_t)s->n_embd },
                { "indexer.q_norm.bias",   (uint64_t)s->n_embd },
                { "indexer.k_norm.weight", (uint64_t)s->idx_dim },
                { "indexer.k_norm.bias",   (uint64_t)s->idx_dim },
            };
            for (size_t k = 0; k < sizeof norms / sizeof norms[0]; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", b, norms[k].suf);
                t = nc_require_tensor(g, nm, 1, norms[k].n0, 1, 1, why, why_cap);
                if (!t || !nc_is_norm_dtype((int)t->type))
                    return why[0] ? -1 : nc_fail(why, why_cap, "%s must be BF16/F32", nm);
                NC_ACC(t->nbytes);
            }
        }

        if (!s->block_ffn[b]) continue;

        snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", b);
        t = nc_require_tensor(g, nm, 1, (uint64_t)s->n_embd, 1, 1, why, why_cap);
        if (!t || !nc_is_norm_dtype((int)t->type))
            return why[0] ? -1 : nc_fail(why, why_cap, "%s must be BF16/F32", nm);
        NC_ACC(t->nbytes);

        if (!is_mtp) {
            snprintf(nm, sizeof nm, "blk.%d.hc_ffn_read.weight", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->hc_count, 1, 1, why, why_cap);
            if (!t) return -1;
            NC_ACC(t->nbytes);
            snprintf(nm, sizeof nm, "blk.%d.hc_ffn_write.weight", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->hc_count, 1, 1, why, why_cap);
            if (!t) return -1;
            NC_ACC(t->nbytes);
            snprintf(nm, sizeof nm, "blk.%d.hc_ffn_mix.weight", b);
            t = nc_require_tensor(g, nm, 2, (uint64_t)s->hc_count, (uint64_t)s->hc_count, 1, why, why_cap);
            if (!t) return -1;
            NC_ACC(t->nbytes);
        }

        if (s->block_ffn[b] == '-') {
            snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", b);
            t = nc_require_tensor(g, nm, 2, (uint64_t)s->n_embd, (uint64_t)ff_d, 1, why, why_cap);
            if (!t || !nc_is_dense_mat_dtype((int)t->type, (uint64_t)s->n_embd))
                return why[0] ? -1 : nc_fail(why, why_cap, "%s has unsupported type %s", nm, ggml_type_name(t->type));
            NC_ACC(t->nbytes);
            snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", b);
            t = nc_require_tensor(g, nm, 2, (uint64_t)ff_d, (uint64_t)s->n_embd, 1, why, why_cap);
            if (!t || !nc_is_dense_mat_dtype((int)t->type, (uint64_t)ff_d))
                return why[0] ? -1 : nc_fail(why, why_cap, "%s has unsupported type %s", nm, ggml_type_name(t->type));
            NC_ACC(t->nbytes);
        } else if (s->block_ffn[b] == 'E') {
            *arena_acc += nc_a256(2u * (uint64_t)s->n_expert);   // the router permutation, uint16 per expert
            // Verify router permutation bijection on MoE block b
            bool seen[NEMOCHONK_MAX_EXPERTS] = { false };
            for (int e = 0; e < s->n_expert; e++) {
                uint16_t slot = s->perm[b * NEMOCHONK_MAX_EXPERTS + e];
                if (slot >= (uint16_t)s->n_expert || seen[slot])
                    return nc_fail(why, why_cap, "blk.%d expert_permutation is not a bijection on [0,%d)",
                                   b, s->n_expert);
                seen[slot] = true;
            }

            if (!is_mtp) {
                snprintf(nm, sizeof nm, "blk.%d.hc_moe_read.weight", b);
                t = nc_require_tensor(g, nm, 1, (uint64_t)s->hc_count, 1, 1, why, why_cap);
                if (!t) return -1;
                NC_ACC(t->nbytes);
            }
            snprintf(nm, sizeof nm, "blk.%d.ffn_pre_exp_norm.weight", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->n_embd, 1, 1, why, why_cap);
            if (!t || !nc_is_norm_dtype((int)t->type))
                return why[0] ? -1 : nc_fail(why, why_cap, "%s must be BF16/F32", nm);
            NC_ACC(t->nbytes);

            snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", b);
            t = nc_require_tensor(g, nm, 2, (uint64_t)s->n_embd, (uint64_t)s->n_expert, 1, why, why_cap);
            if (!t || !nc_is_norm_dtype((int)t->type))
                return why[0] ? -1 : nc_fail(why, why_cap, "%s router must stay BF16/F32 (got %s)",
                                             nm, ggml_type_name(t->type));
            NC_ACC(t->nbytes);

            snprintf(nm, sizeof nm, "blk.%d.exp_probs_b.bias", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->n_expert, 1, 1, why, why_cap);
            if (!t) return -1;
            NC_ACC(t->nbytes);

            snprintf(nm, sizeof nm, "blk.%d.ffn_routed_norm.weight", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->moe_latent, 1, 1, why, why_cap);
            if (!t || !nc_is_norm_dtype((int)t->type))
                return why[0] ? -1 : nc_fail(why, why_cap, "%s must be BF16/F32", nm);
            NC_ACC(t->nbytes);

            const struct { const char *suf; uint64_t n0, n1; } moemats[] = {
                { "ffn_latent_down.weight", (uint64_t)s->n_embd, (uint64_t)s->moe_latent },
                { "ffn_latent_up.weight",   (uint64_t)s->moe_latent, (uint64_t)s->n_embd },
                { "ffn_up_shexp.weight",    (uint64_t)s->n_embd, (uint64_t)ff_e },
                { "ffn_down_shexp.weight",  (uint64_t)ff_e, (uint64_t)s->n_embd },
            };
            for (size_t k = 0; k < sizeof moemats / sizeof moemats[0]; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", b, moemats[k].suf);
                t = nc_require_tensor(g, nm, 2, moemats[k].n0, moemats[k].n1, 1, why, why_cap);
                if (!t || !nc_is_dense_mat_dtype((int)t->type, moemats[k].n0))
                    return why[0] ? -1 : nc_fail(why, why_cap, "%s has unsupported type %s", nm, ggml_type_name(t->type));
                NC_ACC(t->nbytes);
            }

            // Routed experts: either split (ffn_{up,down}_exps_hot + optional _warm) or unsplit (ffn_{up,down}_exps)
            snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps.weight", b);
            const gguf_tensor *up_all = gguf_find_tensor(g, nm);
            uint64_t b_exp_bytes = 0;
            uint16_t f_hot = 0;
            int hot_t = T_MXFP4, warm_t = T_MXFP4;

            if (up_all) {
                if (!nc_require_tensor(g, nm, 3, (uint64_t)s->moe_latent, (uint64_t)ff_e, (uint64_t)s->n_expert, why, why_cap))
                    return -1;
                snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", b);
                const gguf_tensor *dn_all = nc_require_tensor(g, nm, 3, (uint64_t)ff_e, (uint64_t)s->moe_latent, (uint64_t)s->n_expert, why, why_cap);
                if (!dn_all) return -1;
                if (up_all->type != dn_all->type || !nc_is_routed_exp_dtype((int)up_all->type))
                    return nc_fail(why, why_cap, "blk.%d routed experts have unsupported type (%s / %s)",
                                   b, ggml_type_name(up_all->type), ggml_type_name(dn_all->type));
                if ((int)up_all->type != T_MXFP4 && (((s->moe_latent & 255) != 0) || ((ff_e & 255u) != 0u)))
                    return nc_fail(why, why_cap, "blk.%d IQ3 routed experts require 256-multiple dims", b);
                hot_t = warm_t = (int)up_all->type;
                f_hot = (uint16_t)gguf_get_u32_idx(g, "nemochonk.expert_hot_count", (uint64_t)b, 0);
                b_exp_bytes = up_all->nbytes + dn_all->nbytes;
            } else {
                f_hot = (uint16_t)gguf_get_u32_idx(g, "nemochonk.expert_hot_count", (uint64_t)b, 0);
                if (f_hot == 0 || f_hot > (uint16_t)s->n_expert)
                    return nc_fail(why, why_cap, "blk.%d missing ffn_up_exps and invalid expert_hot_count=%u", b, f_hot);
                snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps_hot.weight", b);
                const gguf_tensor *up_h = nc_require_tensor(g, nm, 3, (uint64_t)s->moe_latent, (uint64_t)ff_e, f_hot, why, why_cap);
                snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps_hot.weight", b);
                const gguf_tensor *dn_h = nc_require_tensor(g, nm, 3, (uint64_t)ff_e, (uint64_t)s->moe_latent, f_hot, why, why_cap);
                if (!up_h || !dn_h) return -1;
                if (up_h->type != dn_h->type || !nc_is_routed_exp_dtype((int)up_h->type))
                    return nc_fail(why, why_cap, "blk.%d exps_hot has unsupported type (%s / %s)",
                                   b, ggml_type_name(up_h->type), ggml_type_name(dn_h->type));
                if ((int)up_h->type != T_MXFP4 && (((s->moe_latent & 255) != 0) || ((ff_e & 255u) != 0u)))
                    return nc_fail(why, why_cap, "blk.%d IQ3 exps_hot requires 256-multiple dims", b);
                hot_t = warm_t = (int)up_h->type;
                b_exp_bytes = up_h->nbytes + dn_h->nbytes;

                uint16_t f_warm = (uint16_t)(s->n_expert - f_hot);
                if (f_warm > 0) {
                    snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps_warm.weight", b);
                    const gguf_tensor *up_w = nc_require_tensor(g, nm, 3, (uint64_t)s->moe_latent, (uint64_t)ff_e, f_warm, why, why_cap);
                    snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps_warm.weight", b);
                    const gguf_tensor *dn_w = nc_require_tensor(g, nm, 3, (uint64_t)ff_e, (uint64_t)s->moe_latent, f_warm, why, why_cap);
                    if (!up_w || !dn_w) return -1;
                    if (up_w->type != dn_w->type || !nc_is_routed_exp_dtype((int)up_w->type)) {
                        // H104 keeps every mixed IQ pair on the host. Never move a row
                        // across the file split or allow it into a device expert kernel.
                        if (hot_t != T_MXFP4 || f_hot != 104 || s->n_expert != 512 || s->n_mtp ||
                            s->moe_latent != 768 || ff_e != 4096 ||
                            !nc_host_iq(up_w->type) || !nc_host_iq(dn_w->type))
                            return nc_fail(why, why_cap, "blk.%d exps_warm has unsupported type (%s / %s)",
                                           b, ggml_type_name(up_w->type), ggml_type_name(dn_w->type));
#ifndef RUNNER_GPU_METAL
                        return nc_fail(why, why_cap, "NemoChonk H104 requires Apple Silicon Metal");
#endif
                        s->compact_host = true;
                    }
                    s->warm_down_type[b] = (uint8_t)dn_w->type;
                    if ((int)up_w->type != T_MXFP4 && (((s->moe_latent & 255) != 0) || ((ff_e & 255u) != 0u)))
                        return nc_fail(why, why_cap, "blk.%d IQ exps_warm requires 256-multiple dims", b);
                    if (up_h->ne[2] + up_w->ne[2] != (uint64_t)s->n_expert)
                        return nc_fail(why, why_cap, "blk.%d expert count pruned (%llu != %d)",
                                       b, (unsigned long long)(up_h->ne[2] + up_w->ne[2]), s->n_expert);
                    warm_t = (int)up_w->type;
                    b_exp_bytes += up_w->nbytes + dn_w->nbytes;
                }
            }

            uint64_t hot_one  = (uint64_t)ff_e * ggml_row_size(hot_t, s->moe_latent) +
                                (uint64_t)s->moe_latent * ggml_row_size(hot_t, (int)ff_e);
            int down_t = s->warm_down_type[b] ? s->warm_down_type[b] : warm_t;
            uint64_t warm_one = (uint64_t)ff_e * ggml_row_size(warm_t, s->moe_latent) +
                                (uint64_t)s->moe_latent * ggml_row_size(down_t, (int)ff_e);
            s->single_expert_bytes = hot_one;
            s->file_hot[b] = f_hot;
            s->hot_exp_type[b]  = (uint8_t)hot_t;
            s->warm_exp_type[b] = (uint8_t)warm_t;

            if (is_mtp) {
                if (hot_t != warm_t)
                    return nc_fail(why, why_cap, "blk.%d MTP experts must be homogeneous", b);
                s->eff_hot[b] = charge_mtp ? (uint16_t)s->n_expert : 0;
                s->mtp_exp_bytes += b_exp_bytes;
            } else {
                uint16_t e_hot = hot_override >= 0 ? (uint16_t)hot_override
                               : (f_hot > 0 ? f_hot : (uint16_t)(s->n_expert == 512 ? 60 : s->n_expert / 8));
                if (hot_t != warm_t && e_hot > f_hot)
                    return nc_fail(why, why_cap,
                                   "blk.%d --hot-experts %u exceeds stored exps_hot %u on heterogeneous %s/%s bank",
                                   b, (unsigned)e_hot, (unsigned)f_hot,
                                   ggml_type_name(hot_t), ggml_type_name(warm_t));
                s->eff_hot[b] = e_hot;
                s->trunk_routed_bytes += b_exp_bytes;
                s->exps_hot_bytes  += (uint64_t)e_hot * hot_one;
                if (hot_t == warm_t) {
                    s->exps_warm_bytes += (uint64_t)(s->n_expert - e_hot) * warm_one;
                } else {
                    s->exps_warm_bytes += (uint64_t)(f_hot - e_hot) * hot_one +
                                          (uint64_t)(s->n_expert - f_hot) * warm_one;
                }
            }
        }
    }

#undef NC_ACC
    if (s->compact_host) {
        if (!s->has_perm)
            return nc_fail(why, why_cap, "NemoChonk H104 requires the stored expert_permutation");
        for (int b = 0; b < s->n_trunk; b++) {
            if (s->block_ffn[b] != 'E') continue;
            if (gguf_get_u32_idx(g, "nemochonk.expert_feed_forward_length", b, 0) != 4096 ||
                gguf_get_u32_idx(g, "nemochonk.expert_hot_count", b, 0) != 104 || s->eff_hot[b] != 104 || s->hot_exp_type[b] != T_MXFP4 ||
                !nc_host_iq(s->warm_exp_type[b]) || !nc_host_iq(s->warm_down_type[b]))
                return nc_fail(why, why_cap, "NemoChonk H104 requires --hot-experts 104 and mixed host IQ banks");
        }
    }
    return 0;
}

void nemochonk_layout_compute(const nemochonk_shape *sh, int n_ctx, int n_batch, bool on_device, bool mtp_bound,
                              bool pcie, nemochonk_layout *L) {
    memset(L, 0, sizeof *L);
    for (int k = 0; k < NC_SCR_COUNT; k++) L->scr[k] = UINT64_MAX;
    int nb = n_batch > 0 ? n_batch : 512;
    if (nb > n_ctx) nb = n_ctx;
    int mc = nb < 512 ? nb : 512;
    if (mc < 1) mc = 1;
    L->n_ctx = n_ctx;
    L->n_batch = nb;
    L->max_chunk = mc;
    L->on_device = on_device;
    L->mtp_bound = mtp_bound;
    L->pcie = pcie;
    const uint64_t D = (uint64_t)sh->n_embd, V = (uint64_t)sh->n_vocab, C = (uint64_t)n_ctx, M = (uint64_t)mc;
    const uint64_t H_gdp = (uint64_t)sh->gdp_qk_heads, K_gdp = (uint64_t)sh->gdp_qk_dim, V_gdp = (uint64_t)sh->gdp_v_dim;
    const uint64_t cdim = H_gdp * K_gdp + 3u * H_gdp * (K_gdp + V_gdp);
    L->w1_slice = (uint64_t)sh->n_ff_exp * ggml_row_size(T_MXFP4, sh->moe_latent);
    L->w2_slice = (uint64_t)sh->moe_latent * ggml_row_size(T_MXFP4, sh->n_ff_exp);
    for (int b = 0; b < sh->n_blocks && b < NEMOCHONK_MAX_BLOCKS; b++) {
        if (sh->block_ffn[b] != 'E') continue;
        int ht = sh->hot_exp_type[b] ? (int)sh->hot_exp_type[b] : T_MXFP4;
        int wt = sh->warm_exp_type[b] ? (int)sh->warm_exp_type[b] : ht;
        int wd = sh->warm_down_type[b] ? sh->warm_down_type[b] : wt;
        L->w1_hot_slice[b]  = (uint64_t)sh->n_ff_exp * ggml_row_size(ht, sh->moe_latent);
        L->w2_hot_slice[b]  = (uint64_t)sh->moe_latent * ggml_row_size(ht, sh->n_ff_exp);
        L->w1_warm_slice[b] = (uint64_t)sh->n_ff_exp * ggml_row_size(wt, sh->moe_latent);
        L->w2_warm_slice[b] = (uint64_t)sh->moe_latent * ggml_row_size(wd, sh->n_ff_exp);
        if (b < sh->n_trunk) {
            uint64_t pw1 = L->w1_warm_slice[b];
            uint64_t pw2 = L->w2_warm_slice[b];
            if (sh->file_hot[b] > sh->eff_hot[b] && L->w1_hot_slice[b] > pw1) pw1 = L->w1_hot_slice[b];
            if (sh->file_hot[b] > sh->eff_hot[b] && L->w2_hot_slice[b] > pw2) pw2 = L->w2_hot_slice[b];
            if (pw1 > L->pcie_w1_slice) L->pcie_w1_slice = pw1;
            if (pw2 > L->pcie_w2_slice) L->pcie_w2_slice = pw2;
        }
    }
    if (L->pcie_w1_slice == 0) L->pcie_w1_slice = L->w1_slice;
    if (L->pcie_w2_slice == 0) L->pcie_w2_slice = L->w2_slice;

    if (on_device) {
        // 1. the dense arena (the packer's: the validator summed it tensor by tensor)
        L->dense = sh->dense_arena_bytes + (mtp_bound ? sh->mtp_arena_bytes : 0u);
        // 2. hot expert slices: each MoE layer's W1 then W2 slices from 256-byte boundaries, the MTP block's when bound
        const int hot_blk_lim = mtp_bound ? sh->n_blocks : sh->n_trunk;
        for (int b = 0; b < hot_blk_lim; b++) {
            if (sh->block_ffn[b] != 'E' || sh->eff_hot[b] == 0) continue;
            L->hot = nc_a256(L->hot) + (uint64_t)sh->eff_hot[b] * L->w1_hot_slice[b];
            L->hot = nc_a256(L->hot) + (uint64_t)sh->eff_hot[b] * L->w2_hot_slice[b];
        }
        // 3. the 5-slot GDP rings
        L->gdp_s_layer = nc_a256(4u * H_gdp * V_gdp * K_gdp);
        L->gdp_conv_layer = nc_a256(4u * 3u * cdim);
        L->gdp_slot = (uint64_t)sh->n_gdp_blocks * (L->gdp_s_layer + L->gdp_conv_layer);
        L->gdp = 5u * L->gdp_slot;
        // 4. the FP8 Sparse-MQA caches and DSA indexer keys per MQA block, the MTP block's BF16 caches when bound
        L->mqa_k_layer = nc_a256(C * (uint64_t)sh->head_dim);
        L->mqa_v_layer = nc_a256(C * (uint64_t)sh->head_dim);
        L->mqa_scales_layer = nc_a256(4u * C * 4u);
        L->idx_k_layer = nc_a256(C * (uint64_t)sh->idx_dim);
        L->idx_scale_layer = nc_a256(4u * C);
        L->mtp_kv = nc_a256(2u * C * (uint64_t)sh->head_dim);
        const uint64_t mqa_kv = (uint64_t)sh->n_mqa_blocks * (L->mqa_k_layer + L->mqa_v_layer + L->mqa_scales_layer);
        const uint64_t mtp_kv_pair = mtp_bound ? 2u * L->mtp_kv : 0u;
        const uint64_t mqa_idx_only = ((uint64_t)sh->n_mqa_blocks + (mtp_bound ? 1u : 0u)) *
                                      (L->idx_k_layer + L->idx_scale_layer);
#ifdef RUNNER_GPU_CUDA
        const char *force_hmqa = getenv("RUNNER_TEST_NC_MQA_HOST");
        const char *force_pmqa_h = getenv("RUNNER_TEST_NC_MQA_PAGED_HOST");
        bool forced_chunk = false;
        int cshift = (sh->n_mqa_blocks > 0 && !(force_hmqa && !strcmp(force_hmqa, "1")))
                   ? nc_mqa_chunk_shift_cfg(&forced_chunk) : 0;
        bool want_paged = cshift > 0 && (forced_chunk || (n_ctx > (1 << cshift) && mqa_kv >= (64ULL << 20)));
        if (want_paged) {
            uint64_t CT = 1ULL << cshift;
            int n_chunks = (int)((C + CT - 1ULL) >> cshift);
            if (n_chunks < 1) n_chunks = 1;
            L->mqa_paged          = true;
            L->mqa_chunk_shift    = cshift;
            L->mqa_n_chunks       = n_chunks;
            L->mqa_k_chunk_layer  = nc_a256(CT * (uint64_t)sh->head_dim);
            L->mqa_v_chunk_layer  = nc_a256(CT * (uint64_t)sh->head_dim);
            L->mqa_sc_chunk_layer = nc_a256(4u * CT * 4u);
            L->mqa_layer_chunk    = L->mqa_k_chunk_layer + L->mqa_v_chunk_layer + L->mqa_sc_chunk_layer;
            L->mtp_kv_chunk_layer = mtp_bound ? nc_a256(2u * CT * (uint64_t)sh->head_dim) : 0u;
            L->mqa_chunk_bytes    = (uint64_t)sh->n_mqa_blocks * L->mqa_layer_chunk + 2u * L->mtp_kv_chunk_layer;
            L->mqa_pt_bytes       = nc_a256((uint64_t)n_chunks * sizeof(uint64_t));
            uint64_t chunk_phys = L->mqa_chunk_bytes;
            size_t vmm_gran = 0;
            if (on_device && gpu_cuda_vmm_requested() && gpu_cuda_vmm_granularity(&vmm_gran) && vmm_gran > 0)
                chunk_phys = ((chunk_phys + (uint64_t)vmm_gran - 1ULL) / (uint64_t)vmm_gran) * (uint64_t)vmm_gran;
            uint64_t paged_kv_tot = (uint64_t)n_chunks * L->mqa_chunk_bytes;
            uint64_t paged_kv_vram = (uint64_t)n_chunks * chunk_phys;
            bool host_backing = (mqa_kv >= (1536ULL << 20)) ||
                                (force_pmqa_h && !strcmp(force_pmqa_h, "1"));
            if (host_backing) {
                L->mqa_host       = paged_kv_tot;
                L->mqa_idx_mtp_pt = mqa_idx_only + L->mqa_pt_bytes;
                L->mqa_vram_kv    = 0u;
                L->mqa            = L->mqa_idx_mtp_pt;
            } else {
                L->mqa_host       = 0u;
                L->mqa_idx_mtp_pt = mqa_idx_only + L->mqa_pt_bytes;
                L->mqa_vram_kv    = paged_kv_vram;
                L->mqa            = L->mqa_idx_mtp_pt + L->mqa_vram_kv;
            }
        } else if (mqa_kv >= (1536ULL << 20) || (force_hmqa && !strcmp(force_hmqa, "1") && mqa_kv > 0)) {
            L->mqa_host = mqa_kv + mtp_kv_pair;
            L->mqa = mqa_idx_only;
        } else
#endif
        {
            L->mqa_host = 0u;
            L->mqa = mqa_kv + mtp_kv_pair + mqa_idx_only;
        }
        // 5. the scratch arena for max_chunk tokens
        const uint64_t qdim_mqa = (uint64_t)sh->n_head * (uint64_t)sh->head_dim, qdim_gdp = H_gdp * K_gdp;
        const uint64_t q_max = qdim_mqa > qdim_gdp ? qdim_mqa : qdim_gdp;
        const uint64_t k_max = 3u * qdim_gdp > (uint64_t)sh->head_dim ? 3u * qdim_gdp : (uint64_t)sh->head_dim;
        const uint64_t v_max = 3u * H_gdp * V_gdp > (uint64_t)sh->head_dim ? 3u * H_gdp * V_gdp : (uint64_t)sh->head_dim;
        uint64_t ff_max = sh->n_ff_dense > sh->n_ff_exp ? (uint64_t)sh->n_ff_dense : (uint64_t)sh->n_ff_exp;
        if (qdim_mqa > ff_max) ff_max = qdim_mqa;
        uint64_t picks = M * (uint64_t)(sh->n_expert_used > 0 ? sh->n_expert_used : 0);
        if (picks < 1) picks = 1;
        const uint64_t ih = (uint64_t)(sh->idx_heads > 0 ? sh->idx_heads : 4);
        const uint64_t id = (uint64_t)(sh->idx_dim > 0 ? sh->idx_dim : 128);
        const uint64_t itop = (uint64_t)(sh->idx_topk > 0 ? sh->idx_topk : 2048);
        const uint64_t lat = (uint64_t)sh->moe_latent, ffe = (uint64_t)sh->n_ff_exp, E = (uint64_t)sh->n_expert;
        uint64_t soff = 0;
#define NC_SCR(k, bytes) do { soff = nc_a256(soff); L->scr[k] = soff; soff += (bytes); } while (0)
        NC_SCR(NC_SCR_TOKS,        4u * M);
        NC_SCR(NC_SCR_H,           4u * M * 3u * D);
        NC_SCR(NC_SCR_X,           4u * M * D);
        NC_SCR(NC_SCR_SHORT,       4u * M * D);
        NC_SCR(NC_SCR_DELTA,       4u * M * D);
        NC_SCR(NC_SCR_DELTA2,      4u * M * D);
        NC_SCR(NC_SCR_Q,           4u * M * (q_max > 0 ? q_max : D));
        NC_SCR(NC_SCR_K,           4u * M * (k_max > 0 ? k_max : D));
        NC_SCR(NC_SCR_V,           4u * M * (v_max > 0 ? v_max : D));
        NC_SCR(NC_SCR_GATE,        4u * M * (H_gdp * V_gdp + 16u));
        NC_SCR(NC_SCR_ALPHA,       4u * M * (H_gdp + 16u));
        NC_SCR(NC_SCR_BETA,        4u * M * (3u * H_gdp + 16u));
        NC_SCR(NC_SCR_CONV_OUT,    4u * M * (cdim + 16u));
        NC_SCR(NC_SCR_QN,          4u * M * (qdim_gdp + 16u));
        NC_SCR(NC_SCR_KN,          4u * M * (3u * qdim_gdp + 16u));
        NC_SCR(NC_SCR_VN,          4u * M * (3u * H_gdp * V_gdp + 16u));
        NC_SCR(NC_SCR_DEC,         4u * M * (H_gdp + 16u));
        NC_SCR(NC_SCR_BET,         4u * M * (3u * H_gdp + 16u));
        NC_SCR(NC_SCR_FF_MID,      4u * M * (ff_max > 0 ? ff_max : D));
        NC_SCR(NC_SCR_MOE_LOGITS,  4u * M * E);
        NC_SCR(NC_SCR_MOE_Z,       4u * M * lat);
        NC_SCR(NC_SCR_MOE_SLOTS,   2u * picks);
        NC_SCR(NC_SCR_MOE_WEIGHTS, 4u * picks);
        NC_SCR(NC_SCR_MOE_ZQ,      NC_LAYOUT_Q8_BLOCK_BYTES * M * (lat >> 5));
        NC_SCR(NC_SCR_HOT_TASKS,   NC_LAYOUT_HOT_TASK_BYTES * picks);
        NC_SCR(NC_SCR_HOT_H,       4u * picks * ffe);
        NC_SCR(NC_SCR_HOT_HQ,      NC_LAYOUT_Q8_BLOCK_BYTES * picks * (ffe >> 5));
        NC_SCR(NC_SCR_EXP_OUT,     4u * picks * lat);
        NC_SCR(NC_SCR_IDX_K_RAW,   4u * M * id);
        NC_SCR(NC_SCR_IDX_K_LN,    4u * M * id);
        NC_SCR(NC_SCR_IDX_U_LN,    4u * M * D);
        NC_SCR(NC_SCR_IDX_Q_RAW,   4u * M * ih * id);
        NC_SCR(NC_SCR_IDX_W_RAW,   4u * M * ih);
        NC_SCR(NC_SCR_IDX_Q_E4M3,  4u * M * ih * id);
        NC_SCR(NC_SCR_IDX_W_SC,    4u * M * ih);
        const uint64_t dsa_qb = mc < 16 ? (uint64_t)mc : 16u;
        NC_SCR(NC_SCR_DSA_SCORES,  4u * dsa_qb * C);
        NC_SCR(NC_SCR_SEL_KEYS,    4u * M * itop);
        const uint64_t lg_mc = mc < 64 ? (uint64_t)mc : 64u;
        NC_SCR(NC_SCR_LOGITS,      4u * lg_mc * V);
        if (pcie) {
            NC_SCR(NC_SCR_PCIE_W1,    NC_LAYOUT_PCIE_SLOTS * (L->pcie_w1_slice > 0 ? L->pcie_w1_slice : 256u));
            NC_SCR(NC_SCR_PCIE_W2,    NC_LAYOUT_PCIE_SLOTS * (L->pcie_w2_slice > 0 ? L->pcie_w2_slice : 256u));
            NC_SCR(NC_SCR_PCIE_TASKS, NC_LAYOUT_HOT_TASK_BYTES * picks);
        }
        if (mtp_bound) {
            const uint64_t th_rows = (uint64_t)(nb > mc ? nb : mc);
            NC_SCR(NC_SCR_TARGET_H,    4u * th_rows * D);
            NC_SCR(NC_SCR_MTP_PEND_H,  4u * D);
            NC_SCR(NC_SCR_MTP_CHAIN_H, 4u * D);
            NC_SCR(NC_SCR_MTP_CAT,     4u * M * 2u * D);
            NC_SCR(NC_SCR_MTP_HROWS,   4u * M);
        }
#undef NC_SCR
        L->scratch = nc_a256(soff);
#ifdef RUNNER_GPU_METAL
        L->runtime = GPU_NC_METAL_ZERO_BYTES + GPU_NC_METAL_ERR_BYTES;
#endif
        L->device_total = L->dense + L->hot + L->gdp + L->mqa + L->scratch + L->runtime;
    }

    // the runtime's explicit host allocations for the route it took (model_nemochonk_runtime)
    const uint64_t hp = M * (uint64_t)(sh->n_expert_used > 0 ? sh->n_expert_used : 1);
    const uint64_t nffw = (uint64_t)(sh->n_ff_exp > 0 ? sh->n_ff_exp : 32);
    const uint64_t hlat = (uint64_t)(sh->moe_latent > 0 ? sh->moe_latent : 32);
    L->max_picks = (int)hp;
    uint64_t h = 4u * V;                                                           // logits
    h += 4u * hp * nffw + NC_LAYOUT_Q8_BLOCK_BYTES * hp * (nffw >> 5) + NC_LAYOUT_WARM_PICK_BYTES * (hp + 1u);
    h += 2u * hp + 4u * hp + NC_LAYOUT_Q8_BLOCK_BYTES * M * (hlat >> 5) + 4u * hp * hlat + NC_LAYOUT_HOT_TASK_BYTES * hp;
    if (on_device && L->mqa_host > 0)
        h += L->mqa_host;
    if (on_device && pcie)
        h += NC_LAYOUT_PCIE_SLOTS * (L->pcie_w1_slice > 0 ? L->pcie_w1_slice : 256u) +
             NC_LAYOUT_PCIE_SLOTS * (L->pcie_w2_slice > 0 ? L->pcie_w2_slice : 256u) + NC_LAYOUT_HOT_TASK_BYTES * hp;
    if (mtp_bound) {
        const uint64_t qcap = (uint64_t)(nb > mc ? nb : mc);
        h += 4u * qcap * 2u + 4u * D + 4u * V;
        if (!on_device)
            h += 2u * 2u * C * (uint64_t)sh->head_dim + C * (uint64_t)sh->idx_dim + 4u * C + 4u * qcap * D + 4u * D;
    }
    if (!on_device) {
        if (sh->n_gdp_blocks > 0)
            h += 4u * 5u * (uint64_t)sh->n_gdp_blocks * H_gdp * V_gdp * K_gdp + 4u * 5u * (uint64_t)sh->n_gdp_blocks * 3u * cdim;
        if (sh->n_mqa_blocks > 0) {
            const uint64_t nm = (uint64_t)sh->n_mqa_blocks * C;
            h += 2u * nm * (uint64_t)sh->head_dim + 16u * nm + nm * (uint64_t)sh->idx_dim + 4u * nm;
        }
        uint64_t big = sh->n_ff_dense > sh->n_ff_exp ? (uint64_t)sh->n_ff_dense : (uint64_t)sh->n_ff_exp;
        if (cdim > big) big = cdim;
        if ((uint64_t)sh->n_head * (uint64_t)sh->head_dim > big) big = (uint64_t)sh->n_head * (uint64_t)sh->head_dim;
        if (D > big) big = D;
        h += 4u * M * 3u * D + 4u * M * big * 8u;
    }
    L->host_runtime = h;
}

void nemochonk_compute_fit_plan(const nemochonk_shape *s, int n_ctx,
                                int n_batch, int n_threads, int slots,
                                bool mtp_on, bool use_gpu,
                                nemochonk_fit_plan *p) {
    nemochonk_compute_fit_plan_ex(s, n_ctx, n_batch, n_threads, slots, mtp_on, use_gpu, false, false, p);
}

// The charges are the load's own layout (nemochonk_layout_compute): the device arenas the load allocates for these
// choices, the device runtime's buffers, and the runtime's host allocations; plus the warm experts the host locks
// and the worker pool's scratch. A discrete device (CUDA) keeps its driver headroom; on unified memory (Metal) the
// device arenas are system memory too, which the caller adds to the host's total.
void nemochonk_compute_fit_plan_ex(const nemochonk_shape *s, int n_ctx, int n_batch, int n_threads, int slots,
                                   bool mtp_on, bool use_gpu, bool pcie, bool unified, nemochonk_fit_plan *p) {
    memset(p, 0, sizeof *p);
    if (slots < 1) slots = 1;
    if (n_threads < 1) n_threads = 1;
    p->n_ctx = n_ctx;
    p->unified = unified;

    for (int b = 0; use_gpu && b < s->n_trunk; b++) {
        if (s->block_ffn[b] == 'E') { p->hot_per_layer = s->eff_hot[b]; break; }
    }
    p->warm_per_layer = s->n_expert - p->hot_per_layer;

    // per token per attention layer: FP8 K and V rows with their group scales, the FP8 indexer key and its scale
    const uint64_t kv_groups = ((uint64_t)s->head_dim + 127ULL) / 128ULL;
    p->mqa_row_bytes = 2ULL * (uint64_t)s->head_dim + 2ULL * kv_groups * 4ULL + (uint64_t)s->idx_dim + 4ULL;

    nemochonk_layout L;
    nemochonk_layout_compute(s, n_ctx, n_batch, use_gpu, mtp_on, pcie, &L);
    p->max_chunk = L.max_chunk;
    if (use_gpu) {
        uint64_t trunk_hot = 0;   // the hot arena's trunk part (the MTP block's experts follow it)
        for (int b = 0; b < s->n_trunk; b++) {
            if (s->block_ffn[b] != 'E' || s->eff_hot[b] == 0) continue;
            trunk_hot = nc_a256(trunk_hot) + (uint64_t)s->eff_hot[b] * L.w1_hot_slice[b];
            trunk_hot = nc_a256(trunk_hot) + (uint64_t)s->eff_hot[b] * L.w2_hot_slice[b];
        }
        p->vram_dense_shared = s->dense_arena_bytes;
        p->vram_exps_hot     = trunk_hot;
        p->vram_mtp          = mtp_on ? (L.dense - s->dense_arena_bytes) + (L.hot - trunk_hot) : 0ULL;
        p->vram_mqa_arena    = L.mqa * (uint64_t)slots;
        p->vram_gdp_rings    = L.gdp * (uint64_t)slots;
        p->vram_ctx_arena    = p->vram_mqa_arena + p->vram_gdp_rings;
        p->cuda_kept         = unified ? 0ULL : (224ULL << 20);
        p->device_runtime    = L.runtime * (uint64_t)slots;
        p->vram_scratch_dma  = (L.scratch + L.runtime) * (uint64_t)slots + p->cuda_kept;
        p->vram_total        = p->vram_dense_shared + p->vram_mtp + p->vram_ctx_arena + p->vram_exps_hot +
                               p->vram_scratch_dma;
    }

    // the host: the warm experts it locks (every weight on the CPU route), the worker pool's scratch, the runtime's
    // explicit allocations for the route
    const uint64_t mtp_bytes = mtp_on ? (s->mtp_nonexp_bytes + s->mtp_exp_bytes) : 0ULL;
    p->host_runtime       = L.host_runtime * (uint64_t)slots;
    p->ram_worker_scratch = (uint64_t)n_threads * 1048576ULL;
    p->ram_exps_warm      = use_gpu ? s->exps_warm_bytes
                                    : (s->dense_shared_bytes + s->trunk_routed_bytes + mtp_bytes);
    p->ram_locked_total   = p->ram_exps_warm + p->ram_worker_scratch + p->host_runtime;
}

// ------------------------------------------------------------------
// `runner fit` / `runner --info fit` report for `nemochonk`
// ------------------------------------------------------------------
#define NC_TXT(...) do { if (!w) printf(__VA_ARGS__); } while (0)

// Plan a load-time adapter from headers alone. Each valid pair has two
// persistent F32 copies on Metal and one on CPU, even for F16/BF16 files.
// The Metal temporary is reused across projections of different ranks.
static bool nc_adapter_fit(gguf_file *g, const nemochonk_shape *s, const char *path,
                           uint64_t *pairs, uint64_t *rank) {
    gguf_file a;
    if (!gguf_open_header(&a, path)) return false;
    bool ok = false;
    if (strcmp(gguf_get_str(&a, "general.type", ""), "adapter") ||
        strcmp(gguf_get_str(&a, "adapter.type", ""), "lora") ||
        !model_lora_arch_ok("nemochonk", gguf_get_str(&a, "general.architecture", "")) ||
        !(gguf_get_f32(&a, "adapter.lora.alpha", 0) > 0) || !a.n_tensors ||
        a.n_tensors > 2ULL * LW_SLOTS * (unsigned)s->n_trunk) goto done;
    uint64_t matched = 0;
    for (int l = 0; l < s->n_trunk; l++) {
        const bool gdp = s->block_mixer[l] == 'M';
        const char ffn = s->block_ffn[l];
        const char *const names[] = {
            "attn_q", "attn_k", "attn_v", "attn_output",
            gdp ? "attn_gate" : NULL, gdp ? "ssm_alpha" : NULL, gdp ? "ssm_beta" : NULL,
            ffn == '-' ? "ffn_up" : ffn == 'E' ? "ffn_up_shexp" : NULL,
            ffn == '-' ? "ffn_down" : ffn == 'E' ? "ffn_down_shexp" : NULL,
        };
        for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
            if (!names[i]) continue;
            char key[96];
            int n = snprintf(key, sizeof key, "blk.%d.%s.weight", l, names[i]);
            if (n <= 0 || (size_t)n + sizeof ".lora_a" > sizeof key) goto done;
            memcpy(key + n, ".lora_a", sizeof ".lora_a");
            const gguf_tensor *ta = gguf_find_tensor(&a, key);
            memcpy(key + n, ".lora_b", sizeof ".lora_b");
            const gguf_tensor *tb = gguf_find_tensor(&a, key);
            if (!ta && !tb) continue;
            key[n] = 0;
            const gguf_tensor *w = gguf_find_tensor(g, key);
            if (!ta || !tb || !w || ta->n_dims != 2 || tb->n_dims != 2 ||
                (ta->type != T_F32 && ta->type != T_F16 && ta->type != T_BF16) ||
                (tb->type != T_F32 && tb->type != T_F16 && tb->type != T_BF16) ||
                ta->ne[0] != w->ne[0] || tb->ne[1] != w->ne[1] ||
                ta->ne[1] != tb->ne[0] || !ta->ne[1] || ta->ne[1] > LORA_R_MAX) goto done;
            const uint64_t r = ta->ne[1];
            if (r > *rank) *rank = r;
            *pairs += sizeof(float) * r * (w->ne[0] + w->ne[1]);
            matched += 2;
        }
    }
    ok = matched == a.n_tensors;
done:
    gguf_close(&a);
    return ok;
}

static int nemochonk_default_hot_override(gguf_file *g, const model_params *mp, int n_ctx_want) {
    if (mp && mp->hot_experts_given) return mp->hot_experts;
#ifdef RUNNER_GPU_METAL
    if (mp && (mp->gpu_mode == GPU_OFF || nemochonk_host_adapter(mp) ||
               mp->lora_requests || mp->fit_adapter_count > 0))
        return -1;
    uint32_t n_exp = gguf_get_u32(g, "nemochonk.expert_count", 0);
    if (n_exp < 64 || n_exp > NEMOCHONK_MAX_EXPERTS) return -1;
    char gpu_name[128] = "";
    if (!gpu_available(gpu_name, sizeof gpu_name)) return -1;
    size_t ws = 0;
    size_t max_buf = gpu_nc_max_buffer_bytes();
    uint64_t ram_total = plat_ram_bytes();
    if (max_buf == 0 || !gpu_max_working_set(&ws) || ws == 0 || ram_total == 0) return -1;
    static _Atomic int s_nc_fast_ok = 0;
    bool fast_ok = s_nc_fast_ok != 0;
    if (!fast_ok) {
        gpu_nc *probe = gpu_nc_open();
        fast_ok = probe && gpu_nc_fast_ok(probe);
        if (probe) gpu_nc_close(probe);
        if (fast_ok) s_nc_fast_ok = 1;
    }
    if (!fast_ok) return -1;

    const bool charge_mtp = !(mp && mp->no_mtp);
    nemochonk_shape s;
    char why[512] = "";
    if (nemochonk_validate_gguf_header(g, &s, (int)n_exp, charge_mtp, why, sizeof why) != 0)
        return -1;
    const bool mtp_on = mp && mp->mtp && !mp->no_mtp && s.n_mtp > 0;
    const int def_ctx = s.n_ctx_train >= 262144 ? 262144 : s.n_ctx_train;
    const int req_ctx = n_ctx_want > 0 ? n_ctx_want : (mp && mp->n_ctx > 0 ? mp->n_ctx : 0);
    const int n_ctx = req_ctx > 0 ? req_ctx : def_ctx;
    if (n_ctx > s.n_ctx_train) return -1;
    const int n_batch = mp ? mp->n_batch : 0;
    const bool pcie = mp && mp->pcie_frac > 0.0f;
    int n_threads = (mp && mp->n_threads > 0) ? mp->n_threads : plat_default_thread_count();
    if (n_threads < 1) n_threads = 1;

    nemochonk_layout L;
    nemochonk_layout_compute(&s, n_ctx, n_batch, true, mtp_on, pcie, &L);
    if (L.dense > (uint64_t)max_buf || L.hot > (uint64_t)max_buf ||
        L.gdp > (uint64_t)max_buf || L.mqa > (uint64_t)max_buf || L.scratch > (uint64_t)max_buf)
        return -1;
    nemochonk_fit_plan plan;
    nemochonk_compute_fit_plan_ex(&s, n_ctx, n_batch, n_threads, 1, mtp_on, true, pcie, true, &plan);
    if (plan.vram_total + (8ULL << 30) <= (uint64_t)ws &&
        plan.ram_locked_total + plan.vram_total + (16ULL << 30) <= ram_total)
        return (int)n_exp;
#else
    (void)g; (void)n_ctx_want;
#endif
    return -1;
}

// Apply the same restrictions to a dry run and a real bind.
int nemochonk_validate_load(gguf_file *g, nemochonk_shape *s, const model_params *mp,
                            int n_ctx, int slots, char *why, size_t why_cap) {
    int hot = nemochonk_default_hot_override(g, mp, n_ctx);
    if (nemochonk_validate_gguf_header(g, s, hot, !mp || !mp->no_mtp, why, why_cap) != 0)
        return -1;
    if (s->compact_host && (!mp || mp->gpu_mode == GPU_OFF || slots > 1 || mp->mtp ||
                            mp->pcie_frac > 0 || mp->lora_path || mp->lora_requests || mp->fit_adapter_count))
        return nc_fail(why, why_cap, "NemoChonk H104 requires one Metal slot, no MTP, PCIe offload or adapters");
    return 0;
}

int model_nemochonk_fit_print(gguf_file *g, const char *path, int n_ctx_want,
                              const model_params *mp, int n_seq, struct fj *w) {
    const int slots = n_seq > 1 ? n_seq : 1;

    nemochonk_shape s;
    char why[512] = "";
    if (nemochonk_validate_load(g, &s, mp, n_ctx_want, slots, why, sizeof why) != 0) {
        if (w) fj_refusal(w, "will_not_load", "loader_refuses", why, 0, 0);
        NC_TXT("fit: %s\n  verdict       WILL NOT LOAD - %s\n", path, why);
        return 1;
    }

    // the drafter is charged where the load binds it: --mtp / --draft mtp, not under --no-mtp
    const bool mtp_on = mp->mtp && !mp->no_mtp && s.n_mtp > 0;
    const int default_ctx = s.n_ctx_train >= 262144 ? 262144 : s.n_ctx_train;
    const int n_ctx = n_ctx_want > 0 ? n_ctx_want : default_ctx;
    if (n_ctx > s.n_ctx_train) {
        snprintf(why, sizeof why, "requested context %d exceeds trained max_position_embeddings %d",
                 n_ctx, s.n_ctx_train);
        if (w) fj_refusal(w, "will_not_load", "context_exceeds_trained", why, 0, 0);
        NC_TXT("fit: %s\n  verdict       WILL NOT LOAD - %s\n", path, why);
        return 1;
    }

    // Probe host RAM & discrete GPU VRAM before selecting hybrid vs CPU-only plan
    const uint64_t ram_total = plat_ram_bytes();
    const uint64_t ram_avail = plat_ram_available_bytes();
    const uint64_t ram_budget = ram_avail > 0 ? ram_avail : ram_total;

    char gpu_name[128] = "";
    bool has_gpu = mp->gpu_mode != GPU_OFF && !nemochonk_host_adapter(mp) &&
                   gpu_available(gpu_name, sizeof gpu_name);
    // Generic GPU support does not establish that the separate NemoChonk
    // library can run. Check its pipelines without allocating model arenas.
    if (has_gpu) {
        gpu_nc *probe = gpu_nc_open();
        has_gpu = probe != NULL;
        if (probe) gpu_nc_close(probe);
    }
    if (s.compact_host && !has_gpu) {
        const char *msg = "NemoChonk H104 requires an available Metal device";
        if (w) fj_refusal(w, "will_not_load", "loader_refuses", msg, 0, 0);
        NC_TXT("fit: %s\n  verdict       WILL NOT LOAD - %s\n", path, msg);
        return 1;
    }
    model_gpu_budget_info gbi;
    memset(&gbi, 0, sizeof gbi);
#ifdef RUNNER_GPU_METAL
    // unified memory: the device arenas are system memory, bounded by the device's working set and, with the host's
    // own charges, by the RAM available
    const bool unified = true;
    size_t ws = 0;
    uint64_t vram_cap = (has_gpu && gpu_max_working_set(&ws)) ? (uint64_t)ws : ram_total;
    uint64_t vram_free_budget = vram_cap;
#else
    const bool unified = false;
    uint64_t vram_cap = 16ULL << 30;   // a discrete device's default when the driver gives no budget
    uint64_t vram_free_budget = vram_cap;
    if (has_gpu && gpu_device_budget(mp->reserve_vram_pct, 0, false, &gbi)) {
        vram_cap = gbi.driver_total > 0 ? gbi.driver_total : gbi.budget;
        vram_free_budget = gbi.budget;
    }
#endif

    int n_threads = mp->n_threads > 0 ? mp->n_threads : plat_default_thread_count();
    if (n_threads < 1) n_threads = 1;
    nemochonk_fit_plan plan;
    nemochonk_compute_fit_plan_ex(&s, n_ctx, mp->n_batch, n_threads, slots, mtp_on, has_gpu, mp->pcie_frac > 0.0f,
                                  unified, &plan);

    // Per-request sets coexist on the host. A change of adapter frees
    // the previous device pairs before the next set is uploaded.
    uint64_t host_adapter = 0, dev_pairs = 0, dev_temp = 0;
    const char *reason = NULL;
    if (mp->fit_adapter_count && mp->lora_path)
        reason = "use either --lora or per-request --adapter";
    const int count = mp->lora_path ? (1 + mp->n_lora_extra) : mp->fit_adapter_count;
    for (int i = 0; !reason && i < count; i++) {
        const char *file = mp->lora_path
                         ? (i == 0 ? mp->lora_path : mp->lora_extra_paths[i - 1])
                         : mp->fit_adapter_paths[i];
        uint64_t pairs = 0, rank = 0;
        if (!nc_adapter_fit(g, &s, file, &pairs, &rank)) {
            reason = "cannot read a compatible NemoChonk LoRA adapter header";
            break;
        }
        host_adapter += pairs + (uint64_t)s.n_trunk * LW_SLOTS * sizeof(struct lora_w);
        const uint64_t temp = sizeof(float) * (uint64_t)plan.max_chunk * rank;
        if (has_gpu && pairs + temp > dev_pairs + dev_temp) {
            dev_pairs = pairs;
            dev_temp = temp;
        }
    }
    if (reason) {
        if (w) fj_refusal(w, "will_not_load", "loader_refuses", reason, 0, 0);
        NC_TXT("fit: %s\n  verdict       WILL NOT LOAD - %s\n", path, reason);
        return 1;
    }
    // A selected adapter's device copy and workspace belong to each slot.
    dev_pairs *= (uint64_t)slots;
    dev_temp *= (uint64_t)slots;
    if (mp->lora_path) host_adapter *= (uint64_t)slots;
    const uint64_t vram_dense_shared = plan.vram_dense_shared;
    const uint64_t vram_mtp          = plan.vram_mtp;
    const uint64_t vram_mqa_arena    = plan.vram_mqa_arena;
    const uint64_t vram_gdp_rings    = plan.vram_gdp_rings;
    const uint64_t vram_ctx_arena    = plan.vram_ctx_arena;
    const uint64_t vram_exps_hot     = plan.vram_exps_hot;
    const uint64_t vram_scratch_dma  = plan.vram_scratch_dma + dev_temp;
    const uint64_t cuda_kept         = plan.cuda_kept;
    const uint64_t vram_total        = plan.vram_total + dev_pairs + dev_temp;
    const uint64_t ram_exps_warm     = plan.ram_exps_warm;
    const uint64_t ram_worker_scratch = plan.ram_worker_scratch;
    const uint64_t ram_locked_total  = plan.ram_locked_total + host_adapter;
    const int      hot_per_layer     = plan.hot_per_layer;
    const int      warm_per_layer    = plan.warm_per_layer;

    // Fit decision: on the device route the device arenas must fit the device's budget AND the host's charges must fit
    // the RAM available (on unified memory with the device arenas added, being the same memory); on the host route
    // (no device, or --gpu off) host RAM alone decides.
    const uint64_t host_need = ram_locked_total + (has_gpu && unified ? vram_total : 0ULL);
    const bool vram_fits = !has_gpu || (vram_total <= vram_free_budget);
    const bool ram_fits  = (ram_budget == 0) || (host_need <= ram_budget);
    const bool overall_fits = has_gpu ? (vram_fits && ram_fits) : ram_fits;

    const uint64_t active_hot_bytes = s.dense_shared_bytes +
        (s.trunk_routed_bytes * (uint64_t)s.n_expert_used / (uint64_t)s.n_expert);

    nemochonk_layout L_fit;
    nemochonk_layout_compute(&s, n_ctx, mp->n_batch, has_gpu, mtp_on, mp->pcie_frac > 0.0f, &L_fit);
    bool cuda_elastic = false;
    uint64_t elastic_pool_est = 0;
    int extra_hot_max_est = 0, extra_hot_min_est = 0;
    uint64_t gddr_ceil_toks = 0;
    size_t nc_vmm_gran = 0;
    bool nc_vmm_on = has_gpu && !unified && gpu_cuda_vmm_requested() &&
                     gpu_cuda_vmm_granularity(&nc_vmm_gran) && nc_vmm_gran > 0;
    uint64_t nc_vmm_va_est = 0;
    if (has_gpu && !unified && overall_fits) {
        uint64_t safety_floor = 640ULL << 20;
        const char *fe = getenv("RUNNER_NC_VRAM_FLOOR_MIB");
        if (fe && *fe) {
            long fm = strtol(fe, NULL, 10);
            if (fm >= 0 && fm <= 65536) safety_floor = (uint64_t)fm << 20;
        }
        uint64_t slice_b = 0;
        int max_rem = 0;
        bool has_lora = (mp->lora_path != NULL) || (mp->fit_adapter_count > 0);
        bool can_warm = nemochonk_can_warm_pool(&s, &L_fit, gpu_nc_fast_route_ok(),
                                                mp->hot_experts_given, mp->pcie_frac,
                                                has_lora, &slice_b, &max_rem);
        uint64_t kv_floor_0 = L_fit.mqa_paged ? L_fit.mqa_vram_kv : 0ULL;
        uint64_t rung_b = (can_warm && s.n_moe_blocks > 0)
                        ? 2ULL * (uint64_t)s.n_moe_blocks * slice_b : 0ULL;
        uint64_t chunk_fit_b = L_fit.mqa_chunk_bytes;
        if (nc_vmm_on && chunk_fit_b > 0)
            chunk_fit_b = ((chunk_fit_b + (uint64_t)nc_vmm_gran - 1ULL) / (uint64_t)nc_vmm_gran) * (uint64_t)nc_vmm_gran;
        uint64_t max_warm_b = (can_warm && max_rem > 0) ? (uint64_t)max_rem * rung_b : 0ULL;
        if (nc_vmm_on && max_warm_b > 0)
            max_warm_b = ((max_warm_b + (uint64_t)nc_vmm_gran - 1ULL) / (uint64_t)nc_vmm_gran) * (uint64_t)nc_vmm_gran;
        uint64_t max_kv_b   = L_fit.mqa_paged
                            ? (uint64_t)(L_fit.mqa_host > 0 ? slots : 1) *
                              (uint64_t)L_fit.mqa_n_chunks * chunk_fit_b : 0ULL;
        uint64_t max_useful = max_warm_b + max_kv_b;
        uint64_t max_opp    = max_useful > kv_floor_0 ? max_useful - kv_floor_0 : 0ULL;
        uint64_t opp_b      = 0ULL;
        if ((can_warm || (L_fit.mqa_paged && L_fit.mqa_host > 0)) &&
            max_opp > 0 && vram_free_budget > vram_total + safety_floor) {
            opp_b = (vram_free_budget - vram_total - safety_floor) & ~255ULL;
            if (nc_vmm_on) opp_b = (opp_b / (uint64_t)nc_vmm_gran) * (uint64_t)nc_vmm_gran;
            if (opp_b > max_opp) opp_b = max_opp;
            if (!nc_vmm_on) {
                if (L_fit.mqa_host == 0)
                    opp_b = rung_b > 0 ? (opp_b / rung_b) * rung_b : 0ULL;
                else if (!can_warm)
                    opp_b = chunk_fit_b > 0
                          ? (opp_b / chunk_fit_b) * chunk_fit_b : 0ULL;
            } else if (!can_warm && chunk_fit_b > 0) {
                opp_b = (opp_b / chunk_fit_b) * chunk_fit_b;
            }
        }
        elastic_pool_est = kv_floor_0 + opp_b;
        if (nc_vmm_on && elastic_pool_est > 0) {
            elastic_pool_est = ((elastic_pool_est + (uint64_t)nc_vmm_gran - 1ULL) / (uint64_t)nc_vmm_gran) * (uint64_t)nc_vmm_gran;
            nc_vmm_va_est = max_warm_b + (L_fit.mqa_paged
                ? (uint64_t)(L_fit.mqa_host > 0 ? slots : 1) * (uint64_t)L_fit.mqa_n_chunks * chunk_fit_b
                : 0ULL);
        } else {
            nc_vmm_on = false;
        }
        cuda_elastic = L_fit.mqa_paged || elastic_pool_est > 0;
        if (can_warm && rung_b > 0 && elastic_pool_est > 0) {
            uint64_t init_kv = L_fit.mqa_paged
                             ? (L_fit.mqa_host > 0 ? (uint64_t)slots * chunk_fit_b : chunk_fit_b)
                             : 0ULL;
            if (init_kv > elastic_pool_est) init_kv = elastic_pool_est;
            extra_hot_max_est = (int)((elastic_pool_est - init_kv) / rung_b);
            if (extra_hot_max_est > max_rem) extra_hot_max_est = max_rem;
            uint64_t full_kv = L_fit.mqa_paged
                             ? (L_fit.mqa_host > 0 ? (uint64_t)slots * (uint64_t)L_fit.mqa_n_chunks * chunk_fit_b
                                                   : kv_floor_0)
                             : 0ULL;
            if (full_kv < elastic_pool_est) {
                extra_hot_min_est = (int)((elastic_pool_est - full_kv) / rung_b);
                if (extra_hot_min_est > max_rem) extra_hot_min_est = max_rem;
            }
        }
        if (L_fit.mqa_paged && chunk_fit_b > 0) {
            if (L_fit.mqa_host == 0) {
                gddr_ceil_toks = (uint64_t)n_ctx;
            } else {
                uint64_t tot_slabs = elastic_pool_est / chunk_fit_b;
                uint64_t per_slot  = tot_slabs / (uint64_t)slots;
                gddr_ceil_toks = per_slot * (1ULL << L_fit.mqa_chunk_shift);
                if (gddr_ceil_toks > (uint64_t)n_ctx) gddr_ceil_toks = (uint64_t)n_ctx;
            }
        } else if (has_gpu && L_fit.mqa_host == 0) {
            gddr_ceil_toks = (uint64_t)n_ctx;
        }
    }

    if (w) {
        fj_obj(w, "model");
        fj_str(w, "architecture", "nemochonk");
        fj_i64(w, "layers", s.n_trunk);
        fj_i64(w, "experts", s.n_expert);
        fj_i64(w, "experts_used", s.n_expert_used);
        fj_bool(w, "sparse", true);
        fj_i64(w, "nextn_blocks_declared", s.n_mtp);
        fj_bool(w, "nextn_blocks_charged", mtp_on);
        fj_u64(w, "split_parts", 1);
        fj_end(w);

        fj_obj(w, "context");
        fj_i64_or_null(w, "requested", n_ctx_want > 0, n_ctx_want);
        fj_i64(w, "effective", n_ctx);
        fj_i64(w, "trained", s.n_ctx_train);
        fj_i64(w, "cap", s.n_ctx_train);
        fj_end(w);

        fj_obj(w, "estimate");
        fj_u64(w, "weights_bytes", s.total_weight_bytes);
        fj_u64(w, "hot_set_bytes", active_hot_bytes);
        fj_u64(w, "cpu_matvec_scratch_bytes", ram_worker_scratch);
        fj_null(w, "row_gathered_bytes");
        fj_u64(w, "slots", (uint64_t)slots);
        fj_obj(w, "kv_flat_bytes");
        fj_u64(w, "fp8", vram_ctx_arena);
        fj_end(w);
        fj_end(w);

        fj_obj(w, "machine");
        fj_u64_or_null(w, "available_ram_bytes", ram_avail > 0, ram_avail);
        fj_str(w, "gpu", has_gpu ? gpu_name : NULL);
        fj_end(w);

        fj_obj(w, "detail");
        fj_obj(w, "nemochonk");
        fj_i64(w, "gdp_blocks", s.n_gdp_blocks);
        fj_i64(w, "sparse_mqa_blocks", s.n_mqa_blocks);
        fj_i64(w, "dense_ffn_blocks", s.n_dense_ffn_blocks);
        fj_i64(w, "shortcut_moe_blocks", s.n_moe_blocks);
        fj_i64(w, "hot_experts_per_layer", hot_per_layer);
        fj_i64(w, "warm_experts_per_layer", warm_per_layer);
        fj_bool(w, "router_permutation_verified", true);
        fj_u64(w, "warm_region_offset", s.warm_region_offset);
        fj_u64(w, "vram_dense_shared_bytes", vram_dense_shared);
        fj_u64(w, "vram_mtp_bytes", vram_mtp);
        fj_u64(w, "vram_sparse_mqa_arena_bytes", vram_mqa_arena);
        fj_u64(w, "vram_gdp_rings_bytes", vram_gdp_rings);
        fj_u64(w, "vram_exps_hot_bytes", vram_exps_hot);
        fj_u64(w, "vram_scratch_dma_bytes", vram_scratch_dma);
        fj_u64(w, "adapter_host_bytes", host_adapter);
        fj_u64(w, "adapter_device_bytes", dev_pairs + dev_temp);
        fj_u64(w, "vram_total_bytes", vram_total);
        fj_u64(w, "vram_budget_bytes", vram_free_budget);
        fj_u64(w, "ram_exps_warm_mlock_bytes", ram_exps_warm);
        fj_u64(w, "ram_worker_scratch_bytes", ram_worker_scratch);
        fj_u64(w, "ram_locked_total_bytes", ram_locked_total);
        fj_u64(w, "ram_total_bytes", ram_total);
        fj_str(w, "memory", unified ? "unified" : "discrete");
        fj_u64(w, "host_runtime_bytes", plan.host_runtime);
        fj_u64(w, "device_runtime_bytes", plan.device_runtime);
        uint64_t fit_warm_rung_b = cuda_elastic && s.n_moe_blocks > 0 && L_fit.w1_warm_slice[0] == 0
                                 ? 0ULL : 0ULL;
        (void)fit_warm_rung_b;
        uint64_t report_rung_b = 0ULL;
        if (cuda_elastic && s.n_moe_blocks > 0) {
            for (int b = 0; b < s.n_trunk; b++)
                if (s.block_ffn[b] == 'E') {
                    report_rung_b = 2ULL * (uint64_t)s.n_moe_blocks * L_fit.w1_warm_slice[b];
                    break;
                }
        }
        bool cuda_disc = has_gpu && !unified;
        fj_bool(w, "mqa_kv_paged", cuda_elastic && L_fit.mqa_paged);
        fj_i64_or_null(w, "mqa_kv_chunk_tokens", cuda_elastic && L_fit.mqa_paged,
                       L_fit.mqa_paged ? (1LL << L_fit.mqa_chunk_shift) : 0);
        fj_u64_or_null(w, "mqa_kv_chunk_bytes", cuda_elastic && L_fit.mqa_paged, L_fit.mqa_chunk_bytes);
        fj_u64_or_null(w, "warm_rung_bytes", cuda_elastic && report_rung_b > 0, report_rung_b);
        fj_i64_or_null(w, "mqa_kv_total_chunks", cuda_elastic && L_fit.mqa_paged, L_fit.mqa_n_chunks);
        fj_u64_or_null(w, "mqa_kv_host_overflow_bytes", cuda_disc, L_fit.mqa_host * (uint64_t)slots);
        fj_u64_or_null(w, "mqa_kv_gddr_ceiling_tokens", cuda_disc, gddr_ceil_toks);
        fj_u64_or_null(w, "elastic_pool_est_bytes", cuda_disc, elastic_pool_est);
        if (nc_vmm_on) {
            fj_bool(w, "vmm_enabled", true);
            fj_u64(w, "vmm_granularity_bytes", (uint64_t)nc_vmm_gran);
            fj_u64(w, "vmm_physical_bytes", elastic_pool_est);
            fj_u64(w, "vmm_va_reserved_bytes", nc_vmm_va_est);
        }
        fj_i64_or_null(w, "extra_hot_est_max_per_layer", cuda_disc, extra_hot_max_est);
        fj_i64_or_null(w, "extra_hot_est_min_per_layer", cuda_disc, extra_hot_min_est);
        fj_end(w);
        fj_end(w);

        // plans.host describes a separate --gpu off run, including its
        // host KV cache, runtime buffers and the entire expert bank.
        nemochonk_fit_plan cpu = plan;
        if (has_gpu)
            nemochonk_compute_fit_plan_ex(&s, n_ctx, mp->n_batch, n_threads, slots, mtp_on, false, false,
                                          unified, &cpu);
        const uint64_t cpu_need = cpu.ram_locked_total + host_adapter;
        fj_obj(w, "plans");
        fj_obj(w, "host");
        fj_str(w, "code", !ram_budget || cpu_need <= ram_budget ? "fits" : "pages");
        fj_str(w, "kv_format", "fp8");
        fj_u64(w, "required_host_bytes", cpu_need);
        fj_u64_or_null(w, "available_host_bytes", ram_budget > 0, ram_budget);
        fj_i64_or_null(w, "spare_host_bytes", ram_budget > 0, fj_spare(ram_budget, cpu_need));
        fj_end(w);
        if (!has_gpu) {
            fj_null(w, "device");
        } else {
            fj_obj(w, "device");
            fj_str(w, "code", overall_fits ? "fits" : "pages");
            fj_str(w, "kv_format", "fp8");
            fj_u64(w, "required_host_bytes", host_need);
            fj_u64_or_null(w, "available_host_bytes", ram_budget > 0, ram_budget);
            fj_i64_or_null(w, "spare_host_bytes", ram_budget > 0, fj_spare(ram_budget, host_need));
            fj_obj(w, "placement");
            fj_str(w, "backend", unified ? "metal" : "cuda");
            fj_str(w, "device", gpu_name);
            fj_u64(w, "budget_bytes", vram_free_budget);
            fj_u64(w, "scratch_and_headroom_bytes", vram_scratch_dma);
            fj_u64(w, "headroom_bytes", cuda_kept);
            fj_u64(w, "device_bytes", vram_total);
            fj_u64(w, "device_weight_bytes", vram_dense_shared + vram_mtp + vram_exps_hot + dev_pairs);
            fj_null(w, "per_kv_format");
            fj_str(w, "full_offload_kv_format", "fp8");
            fj_str(w, "experts_on_host", warm_per_layer > 0 ? "exps_warm_mlock" : NULL);
            fj_end(w);
            fj_end(w);
        }
        fj_end(w);

        fj_obj(w, "verdict");
        fj_str(w, "code", overall_fits ? "fits" : "pages");
        fj_str(w, "plan", has_gpu ? "device" : "host");
        fj_str(w, "kv_format", "fp8");
        // A device plan must fit both budgets. On unified memory the
        // remaining system RAM may be smaller than the working-set margin.
        int64_t spare = fj_spare(ram_budget, host_need);
        if (has_gpu) {
            const int64_t dev_spare = fj_spare(vram_free_budget, vram_total);
            if (!ram_budget || dev_spare < spare) spare = dev_spare;
        }
        fj_i64_or_null(w, "spare_bytes", has_gpu || ram_budget > 0, spare);
        fj_end(w);

        fj_arr(w, "gates");
        fj_end_arr(w);
        fj_arr(w, "notes");
        if (has_gpu)
            fj_note(w, "nemochonk_hybrid_tier",
                    unified ? "Dense/shared core, MTP drafter when bound, static FP8 Sparse-MQA arena, 5-slot GDP rings "
                              "and exps_hot are device buffers in unified memory, charged against the RAM as well; "
                              "exps_warm stays in the 4K-aligned mlock region"
                            : "Dense/shared core, MTP drafter when bound, static FP8 Sparse-MQA arena, 5-slot GDP rings, "
                              "and exps_hot reside in GPU VRAM; exps_warm resides in 4K-aligned mlock DDR5");
        else
            fj_note(w, "nemochonk_host_tier",
                    "Every weight, every routed expert, the context state and the runtime's buffers are on the host");
        fj_end_arr(w);
        return overall_fits ? 0 : 1;
    }

    const char *hot_dtype_label = "native MXFP4", *warm_dtype_label = "native MXFP4";
    for (int b = 0; b < s.n_trunk; b++) {
        if (s.block_ffn[b] == 'E') {
            int ht = s.hot_exp_type[b] ? (int)s.hot_exp_type[b] : T_MXFP4;
            int wt = s.warm_exp_type[b] ? (int)s.warm_exp_type[b] : ht;
            if (ht != T_MXFP4) hot_dtype_label = ggml_type_name(ht);
            if (wt != T_MXFP4) warm_dtype_label = ggml_type_name(wt);
            break;
        }
    }
    if (s.compact_host) warm_dtype_label = "mixed IQ2/IQ3";
    const char *mtp_note = s.n_mtp <= 0 ? ""
                         : mtp_on ? ", 1 Depth-3 MTP block charged (bound by --draft mtp)"
                         : mp->no_mtp ? ", 1 Depth-3 MTP block skipped (--no-mtp)"
                                      : ", 1 Depth-3 MTP block declared, not bound (--draft mtp binds it)";
    NC_TXT("fit: %s\n", path);
    NC_TXT("  model         nemochonk, %d trunk blocks (%d GDP, %d Sparse-MQA, %d DenseFFN, %d Shortcut-MoE), "
           "%d routed experts (%d active + %d shared)%s\n",
           s.n_trunk, s.n_gdp_blocks, s.n_mqa_blocks, s.n_dense_ffn_blocks, s.n_moe_blocks,
           s.n_expert, s.n_expert_used, s.n_expert_shared, mtp_note);
    NC_TXT("  context       %d tokens (trained %d), %d slot%s\n",
           n_ctx, s.n_ctx_train, slots, slots == 1 ? "" : "s");
    NC_TXT("  file weights  %.2f GiB (%" PRIu64 " bytes; router uint16[%d] permutation verified)\n",
           (double)s.total_weight_bytes / 1073741824.0, s.total_weight_bytes, s.n_expert);
    if (has_gpu) {
        if (unified)
            NC_TXT("  device tier   %s (unified memory: working set %.2f GiB; its buffers are system RAM too)\n",
                   gpu_name, (double)vram_free_budget / 1073741824.0);
        else
            NC_TXT("  vram tier     %s (free budget %.2f GiB / %.2f GiB total)\n",
                   gpu_name, (double)vram_free_budget / 1073741824.0, (double)vram_cap / 1073741824.0);
        NC_TXT("    dense+shrd  %.2f GiB (embeddings, LM head, %d GDP, %d Sparse-MQA+indexer, %d DenseFFN, %d shared+latent+routers)\n",
               (double)vram_dense_shared / 1073741824.0,
               s.n_gdp_blocks, s.n_mqa_blocks, s.n_dense_ffn_blocks, s.n_moe_blocks);
        if (mtp_on)
            NC_TXT("    mtp drafter %.2f GiB (Depth-3 MTP block %d, all %d MTP experts on the device)\n",
                   (double)vram_mtp / 1073741824.0, s.n_trunk, s.n_expert);
        NC_TXT("    ctx arena   %.2f GiB (%.2f GiB FP8 E4M3 Sparse-MQA + DSA indexer @ %" PRIu64 " B/tok/layer + %.2f GiB %d x 5-slot GDP rings)\n",
               (double)vram_ctx_arena / 1073741824.0,
               (double)vram_mqa_arena / 1073741824.0, plan.mqa_row_bytes,
               (double)vram_gdp_rings / 1073741824.0, s.n_gdp_blocks);
        NC_TXT("    exps_hot    %.2f GiB (%d/%d = %.1f%% hot experts/layer in %s)\n",
               (double)vram_exps_hot / 1073741824.0, hot_per_layer, s.n_expert,
               100.0 * (double)hot_per_layer / (double)s.n_expert, hot_dtype_label);
        if (dev_pairs) NC_TXT("    adapter     %" PRIu64 " bytes for device pairs, %" PRIu64 " temporary bytes in scratch\n",
                               dev_pairs, dev_temp);
        NC_TXT("    scratch     %.2f GiB (compute workspace%s%s)\n",
               (double)vram_scratch_dma / 1073741824.0, mp->pcie_frac > 0.0f ? ", --pcie-frac staging" : "",
               unified ? ", the device runtime's buffers" : ", CUDA allowance");
        NC_TXT("    %s  %.2f GiB (%" PRIu64 " bytes)\n", unified ? "DEVICE TOTAL" : "VRAM TOTAL  ",
               (double)vram_total / 1073741824.0, vram_total);
        if (cuda_elastic) {
            if (L_fit.mqa_paged)
                NC_TXT("    elastic     %.2f GiB pool (%d tok Sparse-MQA%s slabs x %d, GDDR7 up to %" PRIu64 " tok/slot; "
                       "lends +%d..+%d warm experts/layer -> %d..%d/%d on GPU)\n",
                       (double)elastic_pool_est / 1073741824.0,
                       1 << L_fit.mqa_chunk_shift, mtp_on ? "+MTP" : "", L_fit.mqa_n_chunks, gddr_ceil_toks,
                       extra_hot_min_est, extra_hot_max_est,
                       hot_per_layer + extra_hot_min_est, hot_per_layer + extra_hot_max_est, s.n_expert);
            else
                NC_TXT("    elastic     %.2f GiB pool (lends +%d warm experts/layer -> %d/%d on GPU)\n",
                       (double)elastic_pool_est / 1073741824.0,
                       extra_hot_max_est, hot_per_layer + extra_hot_max_est, s.n_expert);
        }
    }
    NC_TXT("  ddr5 tier     %.2f GiB available / %.2f GiB total system RAM\n",
           (double)ram_avail / 1073741824.0, (double)ram_total / 1073741824.0);
    if (has_gpu)
        NC_TXT("    exps_warm   %.2f GiB (%d/%d warm experts/layer in %s, %smlock @ offset %" PRIu64 ")\n",
               (double)ram_exps_warm / 1073741824.0, warm_per_layer, s.n_expert, warm_dtype_label,
               s.warm_region_offset % 4096 == 0 ? "4K-aligned " : "", s.warm_region_offset);
    else
        NC_TXT("    weights     %.2f GiB (every weight on the host: all %d/%d routed experts/layer, the dense core%s)\n",
               (double)ram_exps_warm / 1073741824.0, s.n_expert, s.n_expert, mtp_on ? ", the MTP block" : "");
    NC_TXT("    cpu         %.2f GiB (%d worker threads canonical Q8_1/MXFP8 scratch)\n",
           (double)ram_worker_scratch / 1073741824.0, n_threads);
    NC_TXT("    runtime     %.2f GiB (the runtime's host buffers%s)\n", (double)plan.host_runtime / 1073741824.0,
           has_gpu ? "" : ", the context state on the host");
    if (host_adapter) NC_TXT("    adapter     %" PRIu64 " bytes for host pairs and slots\n", host_adapter);
    NC_TXT("    RAM LOCKED  %.2f GiB (%" PRIu64 " bytes; %.2f GiB free for OS/tools)\n",
           (double)ram_locked_total / 1073741824.0, ram_locked_total,
           ram_total > host_need ? (double)(ram_total - host_need) / 1073741824.0 : 0.0);
    if (has_gpu && unified)
        NC_TXT("    + device    %.2f GiB of device buffers in the same memory: %.2f GiB in all\n",
               (double)vram_total / 1073741824.0, (double)host_need / 1073741824.0);
    if (has_gpu)
        NC_TXT("  verdict       %s (%s %.2f / %.2f GiB, %s %.2f / %.2f GiB at ctx %d)\n",
               overall_fits ? "FITS" : "DOES NOT FIT", unified ? "device" : "VRAM",
               (double)vram_total / 1073741824.0, (double)vram_free_budget / 1073741824.0,
               unified ? "RAM" : "locked RAM", (double)host_need / 1073741824.0, (double)ram_budget / 1073741824.0, n_ctx);
    else
        NC_TXT("  verdict       %s (host: RAM %.2f / %.2f GiB at ctx %d)\n", overall_fits ? "FITS" : "DOES NOT FIT",
               (double)host_need / 1073741824.0, (double)ram_budget / 1073741824.0, n_ctx);
    return overall_fits ? 0 : 1;
}
