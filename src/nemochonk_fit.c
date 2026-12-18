// NemoChonk-Nano-95B-A7B-Preview ("nemochonk") GGUF header validator and
// 16 GB VRAM + 64 GB DDR5 memory planner (`runner fit` / `runner --info fit`).
#include "nemochonk.h"

#include "compat.h"
#include "fitjson.h"
#include "gpu.h"
#include "quants.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (!nc_is_ge8bit_dtype((int)t_tok->type) || !nc_is_ge8bit_dtype((int)t_out->type))
        return nc_fail(why, why_cap, "token_embd / output must stay >= 8-bit");
    if (!nc_is_norm_dtype((int)t_norm->type) || !nc_is_norm_dtype((int)t_hcr->type))
        return nc_fail(why, why_cap, "output_norm / hc_head_read must stay float/BF16");

    s->dense_shared_bytes += t_tok->nbytes + t_out->nbytes + t_norm->nbytes + t_hcr->nbytes;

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
        char nm[128];
        const gguf_tensor *t;

        snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", b);
        t = nc_require_tensor(g, nm, 1, (uint64_t)s->n_embd, 1, 1, why, why_cap);
        if (!t || !nc_is_norm_dtype((int)t->type))
            return why[0] ? -1 : nc_fail(why, why_cap, "%s must be BF16/F32", nm);
        *nonexp_acc += t->nbytes;

        if (!is_mtp) {
            snprintf(nm, sizeof nm, "blk.%d.hc_attn_read.weight", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->hc_count, 1, 1, why, why_cap);
            if (!t) return -1;
            *nonexp_acc += t->nbytes;
            snprintf(nm, sizeof nm, "blk.%d.hc_attn_write.weight", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->hc_count, 1, 1, why, why_cap);
            if (!t) return -1;
            *nonexp_acc += t->nbytes;
            snprintf(nm, sizeof nm, "blk.%d.hc_attn_mix.weight", b);
            t = nc_require_tensor(g, nm, 2, (uint64_t)s->hc_count, (uint64_t)s->hc_count, 1, why, why_cap);
            if (!t) return -1;
            *nonexp_acc += t->nbytes;
        } else {
            snprintf(nm, sizeof nm, "blk.%d.nextn.eh_proj.weight", b);
            t = nc_require_tensor(g, nm, 2, (uint64_t)(2 * s->n_embd), (uint64_t)s->n_embd, 1, why, why_cap);
            if (!t) return -1;
            *nonexp_acc += t->nbytes;
            const char * const mtp_norms[3] = { "enorm", "hnorm", "shared_head.norm" };
            for (int k = 0; k < 3; k++) {
                snprintf(nm, sizeof nm, "blk.%d.nextn.%s.weight", b, mtp_norms[k]);
                t = nc_require_tensor(g, nm, 1, (uint64_t)s->n_embd, 1, 1, why, why_cap);
                if (!t || !nc_is_norm_dtype((int)t->type))
                    return why[0] ? -1 : nc_fail(why, why_cap, "%s must be BF16/F32", nm);
                *nonexp_acc += t->nbytes;
            }
        }

        if (s->block_mixer[b] == 'M') {
            uint64_t qdim = (uint64_t)s->gdp_qk_heads * (uint64_t)s->gdp_qk_dim;
            uint64_t vdim = (uint64_t)s->gdp_v_heads * (uint64_t)s->gdp_v_dim;
            uint64_t cdim = qdim + 3ULL * (qdim + vdim);

            const struct { const char *suf; uint64_t n0, n1; bool ge8; } mats[] = {
                { "attn_q.weight",      (uint64_t)s->n_embd, qdim, true },
                { "attn_k.weight",      (uint64_t)s->n_embd, qdim * 3ULL, true },
                { "attn_v.weight",      (uint64_t)s->n_embd, vdim * 3ULL, true },
                { "attn_gate.weight",   (uint64_t)s->n_embd, vdim, true },
                { "attn_output.weight", vdim, (uint64_t)s->n_embd, true },
                { "ssm_conv1d.weight",  (uint64_t)s->gdp_conv_k, cdim, false },
                { "ssm_alpha.weight",   (uint64_t)s->n_embd, (uint64_t)s->gdp_qk_heads, true },
                { "ssm_beta.weight",    (uint64_t)s->n_embd, (uint64_t)s->gdp_qk_heads * 3ULL, true },
            };
            for (size_t k = 0; k < sizeof mats / sizeof mats[0]; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", b, mats[k].suf);
                t = nc_require_tensor(g, nm, 2, mats[k].n0, mats[k].n1, 1, why, why_cap);
                if (!t) return -1;
                if (mats[k].ge8 && !nc_is_ge8bit_dtype((int)t->type))
                    return nc_fail(why, why_cap, "%s has sub-8-bit type %s (forbidden)",
                                   nm, ggml_type_name(t->type));
                *nonexp_acc += t->nbytes;
            }
            snprintf(nm, sizeof nm, "blk.%d.ssm_a", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->gdp_qk_heads, 1, 1, why, why_cap);
            if (!t) return -1;
            *nonexp_acc += t->nbytes;
            snprintf(nm, sizeof nm, "blk.%d.ssm_dt.bias", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->gdp_qk_heads, 1, 1, why, why_cap);
            if (!t) return -1;
            *nonexp_acc += t->nbytes;
            snprintf(nm, sizeof nm, "blk.%d.ssm_norm.weight", b);
            t = nc_require_tensor(g, nm, 1, vdim, 1, 1, why, why_cap);
            if (!t || !nc_is_norm_dtype((int)t->type))
                return why[0] ? -1 : nc_fail(why, why_cap, "%s must be BF16/F32", nm);
            *nonexp_acc += t->nbytes;
        } else {
            uint64_t qdim = (uint64_t)s->n_head * (uint64_t)s->head_dim;
            uint64_t kvdim = (uint64_t)kv_h * (uint64_t)s->head_dim;
            uint64_t iqdim = (uint64_t)s->idx_heads * (uint64_t)s->idx_dim;
            const struct { const char *suf; uint64_t n0, n1; } mats[] = {
                { "attn_q.weight",           (uint64_t)s->n_embd, qdim },
                { "attn_k.weight",           (uint64_t)s->n_embd, kvdim },
                { "attn_v.weight",           (uint64_t)s->n_embd, kvdim },
                { "attn_output.weight",      qdim, (uint64_t)s->n_embd },
                { "indexer.attn_q_b.weight", (uint64_t)s->n_embd, iqdim },
                { "indexer.attn_k.weight",   (uint64_t)s->n_embd, (uint64_t)s->idx_dim },
                { "indexer.proj.weight",     (uint64_t)s->n_embd, (uint64_t)s->idx_heads },
            };
            for (size_t k = 0; k < sizeof mats / sizeof mats[0]; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", b, mats[k].suf);
                t = nc_require_tensor(g, nm, 2, mats[k].n0, mats[k].n1, 1, why, why_cap);
                if (!t) return -1;
                if (!nc_is_ge8bit_dtype((int)t->type))
                    return nc_fail(why, why_cap, "%s has sub-8-bit type %s (forbidden)",
                                   nm, ggml_type_name(t->type));
                *nonexp_acc += t->nbytes;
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
                *nonexp_acc += t->nbytes;
            }
        }

        if (!s->block_ffn[b]) continue;

        snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", b);
        t = nc_require_tensor(g, nm, 1, (uint64_t)s->n_embd, 1, 1, why, why_cap);
        if (!t || !nc_is_norm_dtype((int)t->type))
            return why[0] ? -1 : nc_fail(why, why_cap, "%s must be BF16/F32", nm);
        *nonexp_acc += t->nbytes;

        if (!is_mtp) {
            snprintf(nm, sizeof nm, "blk.%d.hc_ffn_read.weight", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->hc_count, 1, 1, why, why_cap);
            if (!t) return -1;
            *nonexp_acc += t->nbytes;
            snprintf(nm, sizeof nm, "blk.%d.hc_ffn_write.weight", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->hc_count, 1, 1, why, why_cap);
            if (!t) return -1;
            *nonexp_acc += t->nbytes;
            snprintf(nm, sizeof nm, "blk.%d.hc_ffn_mix.weight", b);
            t = nc_require_tensor(g, nm, 2, (uint64_t)s->hc_count, (uint64_t)s->hc_count, 1, why, why_cap);
            if (!t) return -1;
            *nonexp_acc += t->nbytes;
        }

        if (s->block_ffn[b] == '-') {
            snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", b);
            t = nc_require_tensor(g, nm, 2, (uint64_t)s->n_embd, (uint64_t)ff_d, 1, why, why_cap);
            if (!t || !nc_is_ge8bit_dtype((int)t->type))
                return why[0] ? -1 : nc_fail(why, why_cap, "%s must stay >= 8-bit", nm);
            *nonexp_acc += t->nbytes;
            snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", b);
            t = nc_require_tensor(g, nm, 2, (uint64_t)ff_d, (uint64_t)s->n_embd, 1, why, why_cap);
            if (!t || !nc_is_ge8bit_dtype((int)t->type))
                return why[0] ? -1 : nc_fail(why, why_cap, "%s must stay >= 8-bit", nm);
            *nonexp_acc += t->nbytes;
        } else if (s->block_ffn[b] == 'E') {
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
                *nonexp_acc += t->nbytes;
            }
            snprintf(nm, sizeof nm, "blk.%d.ffn_pre_exp_norm.weight", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->n_embd, 1, 1, why, why_cap);
            if (!t || !nc_is_norm_dtype((int)t->type))
                return why[0] ? -1 : nc_fail(why, why_cap, "%s must be BF16/F32", nm);
            *nonexp_acc += t->nbytes;

            snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", b);
            t = nc_require_tensor(g, nm, 2, (uint64_t)s->n_embd, (uint64_t)s->n_expert, 1, why, why_cap);
            if (!t || !nc_is_norm_dtype((int)t->type))
                return why[0] ? -1 : nc_fail(why, why_cap, "%s router must stay BF16/F32 (got %s)",
                                             nm, ggml_type_name(t->type));
            *nonexp_acc += t->nbytes;

            snprintf(nm, sizeof nm, "blk.%d.exp_probs_b.bias", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->n_expert, 1, 1, why, why_cap);
            if (!t) return -1;
            *nonexp_acc += t->nbytes;

            snprintf(nm, sizeof nm, "blk.%d.ffn_routed_norm.weight", b);
            t = nc_require_tensor(g, nm, 1, (uint64_t)s->moe_latent, 1, 1, why, why_cap);
            if (!t || !nc_is_norm_dtype((int)t->type))
                return why[0] ? -1 : nc_fail(why, why_cap, "%s must be BF16/F32", nm);
            *nonexp_acc += t->nbytes;

            const struct { const char *suf; uint64_t n0, n1; } moemats[] = {
                { "ffn_latent_down.weight", (uint64_t)s->n_embd, (uint64_t)s->moe_latent },
                { "ffn_latent_up.weight",   (uint64_t)s->moe_latent, (uint64_t)s->n_embd },
                { "ffn_up_shexp.weight",    (uint64_t)s->n_embd, (uint64_t)ff_e },
                { "ffn_down_shexp.weight",  (uint64_t)ff_e, (uint64_t)s->n_embd },
            };
            for (size_t k = 0; k < sizeof moemats / sizeof moemats[0]; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", b, moemats[k].suf);
                t = nc_require_tensor(g, nm, 2, moemats[k].n0, moemats[k].n1, 1, why, why_cap);
                if (!t || !nc_is_ge8bit_dtype((int)t->type))
                    return why[0] ? -1 : nc_fail(why, why_cap, "%s must stay >= 8-bit", nm);
                *nonexp_acc += t->nbytes;
            }

            // Routed experts: either split (ffn_{up,down}_exps_hot + optional _warm) or unsplit (ffn_{up,down}_exps)
            snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps.weight", b);
            const gguf_tensor *up_all = gguf_find_tensor(g, nm);
            uint64_t b_exp_bytes = 0;
            uint16_t f_hot = 0;

            if (up_all) {
                if (!nc_require_tensor(g, nm, 3, (uint64_t)s->moe_latent, (uint64_t)ff_e, (uint64_t)s->n_expert, why, why_cap))
                    return -1;
                snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", b);
                const gguf_tensor *dn_all = nc_require_tensor(g, nm, 3, (uint64_t)ff_e, (uint64_t)s->moe_latent, (uint64_t)s->n_expert, why, why_cap);
                if (!dn_all) return -1;
                if (up_all->type != T_MXFP4 || dn_all->type != T_MXFP4)
                    return nc_fail(why, why_cap, "blk.%d routed experts must be native MXFP4 (got %s)",
                                   b, ggml_type_name(up_all->type));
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
                if (up_h->type != T_MXFP4 || dn_h->type != T_MXFP4)
                    return nc_fail(why, why_cap, "blk.%d exps_hot must be native MXFP4 (got %s)",
                                   b, ggml_type_name(up_h->type));
                b_exp_bytes = up_h->nbytes + dn_h->nbytes;

                uint16_t f_warm = (uint16_t)(s->n_expert - f_hot);
                if (f_warm > 0) {
                    snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps_warm.weight", b);
                    const gguf_tensor *up_w = nc_require_tensor(g, nm, 3, (uint64_t)s->moe_latent, (uint64_t)ff_e, f_warm, why, why_cap);
                    snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps_warm.weight", b);
                    const gguf_tensor *dn_w = nc_require_tensor(g, nm, 3, (uint64_t)ff_e, (uint64_t)s->moe_latent, f_warm, why, why_cap);
                    if (!up_w || !dn_w) return -1;
                    if (up_w->type != T_MXFP4 || dn_w->type != T_MXFP4)
                        return nc_fail(why, why_cap, "blk.%d exps_warm must be native MXFP4 (got %s)",
                                       b, ggml_type_name(up_w->type));
                    if (up_h->ne[2] + up_w->ne[2] != (uint64_t)s->n_expert)
                        return nc_fail(why, why_cap, "blk.%d expert count pruned (%llu != %d)",
                                       b, (unsigned long long)(up_h->ne[2] + up_w->ne[2]), s->n_expert);
                    b_exp_bytes += up_w->nbytes + dn_w->nbytes;
                }
            }

            uint64_t one_exp = b_exp_bytes / (uint64_t)s->n_expert;
            s->single_expert_bytes = one_exp;
            s->file_hot[b] = f_hot;

            if (is_mtp) {
                s->eff_hot[b] = charge_mtp ? (uint16_t)s->n_expert : 0;
                s->mtp_exp_bytes += b_exp_bytes;
            } else {
                uint16_t e_hot = hot_override >= 0 ? (uint16_t)hot_override
                               : (f_hot > 0 ? f_hot : (uint16_t)(s->n_expert == 512 ? 60 : s->n_expert / 8));
                s->eff_hot[b] = e_hot;
                s->trunk_routed_bytes += b_exp_bytes;
                s->exps_hot_bytes  += (uint64_t)e_hot * one_exp;
                s->exps_warm_bytes += (uint64_t)(s->n_expert - e_hot) * one_exp;
            }
        }
    }

    (void)charge_mtp;
    return 0;
}

void nemochonk_compute_fit_plan(const nemochonk_shape *s, int n_ctx,
                                int n_batch, int n_threads, int slots,
                                bool mtp_on, bool use_gpu,
                                nemochonk_fit_plan *p) {
    memset(p, 0, sizeof *p);
    if (slots < 1) slots = 1;
    if (n_threads < 1) n_threads = 1;
    p->n_ctx = n_ctx;

    for (int b = 0; b < s->n_trunk; b++) {
        if (s->block_ffn[b] == 'E') { p->hot_per_layer = s->eff_hot[b]; break; }
    }
    p->warm_per_layer = s->n_expert - p->hot_per_layer;

    // 1. Sparse-MQA static FP8 (`fp8_ds_mla`) KV + FP8 DSA Indexer arena:
    //    Per token per attention layer:
    //    - KV latent: 2 * head_dim FP8_E4M3 bytes + 4 * FP32 group-128 scales = 528 B (for head_dim=256)
    //    - DSA Indexer K: idx_dim FP8_E4M3 bytes + 1 * FP32 UE8M0 scale = 132 B (for idx_dim=128)
    //    64-token page-aligned capacity.
    const uint64_t n_ctx_aligned = ((uint64_t)n_ctx + 63ULL) & ~63ULL;
    const uint64_t kv_groups     = ((uint64_t)s->head_dim + 127ULL) / 128ULL;
    const uint64_t mqa_kv_row_b  = 2ULL * (uint64_t)s->head_dim + 2ULL * kv_groups * 4ULL;
    const uint64_t mqa_idx_row_b = (uint64_t)s->idx_dim + 4ULL;
    const uint64_t mqa_layers    = (uint64_t)s->n_mqa_blocks + (mtp_on ? (uint64_t)s->n_mtp : 0ULL);
    p->mqa_row_bytes  = mqa_kv_row_b + mqa_idx_row_b;
    p->vram_mqa_arena = mqa_layers * p->mqa_row_bytes * n_ctx_aligned * (uint64_t)slots;

    // 2. 5-slot GDP recurrent speculative rollback rings (1 committed + 4 speculative slots):
    //    S_ring[5]: FP32 [gdp_v_heads, gdp_v_dim, gdp_qk_dim]
    //    conv_ring[5]: BF16 [gdp_conv_k - 1, qdim + 3 * (qdim + vdim)]
    const uint64_t qdim = (uint64_t)s->gdp_qk_heads * (uint64_t)s->gdp_qk_dim;
    const uint64_t vdim = (uint64_t)s->gdp_v_heads * (uint64_t)s->gdp_v_dim;
    const uint64_t cdim = qdim + 3ULL * (qdim + vdim);
    const uint64_t gdp_slot_b = 4ULL * (uint64_t)s->gdp_v_heads * (uint64_t)s->gdp_v_dim * (uint64_t)s->gdp_qk_dim
                              + 2ULL * (uint64_t)(s->gdp_conv_k - 1) * cdim;
    p->vram_gdp_rings = (uint64_t)s->n_gdp_blocks * 5ULL * gdp_slot_b * (uint64_t)slots;
    p->vram_ctx_arena = p->vram_mqa_arena + p->vram_gdp_rings;

    // 3. VRAM weight tiers & scratch / PCIe 5.0 x8 double-buffered async DMA staging
    const uint64_t mtp_bytes      = mtp_on ? (s->mtp_nonexp_bytes + s->mtp_exp_bytes) : 0ULL;
    const uint64_t pcie_dma_stage = use_gpu ? (2ULL * 3ULL * s->single_expert_bytes) : 0ULL;
    const int      batch_w        = n_batch > 0 ? n_batch : 512;
    const uint64_t act_scratch    = (uint64_t)slots * (4ULL * 4ULL * (uint64_t)s->n_vocab +
                                    (uint64_t)batch_w * (uint64_t)s->n_embd * 32ULL);
    p->cuda_kept         = use_gpu ? (224ULL << 20) : 0ULL;
    p->vram_dense_shared = use_gpu ? s->dense_shared_bytes : 0ULL;
    p->vram_mtp          = use_gpu ? mtp_bytes : 0ULL;
    p->vram_exps_hot     = use_gpu ? s->exps_hot_bytes : 0ULL;
    p->vram_scratch_dma  = use_gpu ? (pcie_dma_stage + act_scratch + p->cuda_kept) : 0ULL;
    p->vram_total        = use_gpu
                         ? (p->vram_dense_shared + p->vram_mtp + p->vram_ctx_arena + p->vram_exps_hot + p->vram_scratch_dma)
                         : 0ULL;

    // 4. System DDR5 mlock tier (`exps_warm` + canonical Q8_1/MXFP8 CPU worker pool + pinned DMA)
    p->ram_worker_scratch = (uint64_t)n_threads * 1048576ULL + pcie_dma_stage;
    p->ram_exps_warm      = use_gpu ? s->exps_warm_bytes
                                    : (s->dense_shared_bytes + s->trunk_routed_bytes + mtp_bytes);
    p->ram_locked_total   = p->ram_exps_warm + p->ram_worker_scratch +
                            (use_gpu ? 0ULL : (p->vram_ctx_arena + act_scratch));
}

// ------------------------------------------------------------------
// `runner fit` / `runner --info fit` report for `nemochonk`
// ------------------------------------------------------------------
#define NC_TXT(...) do { if (!w) printf(__VA_ARGS__); } while (0)

int model_nemochonk_fit_print(gguf_file *g, const char *path, int n_ctx_want,
                              const model_params *mp, int n_seq, struct fj *w) {
    const int slots = n_seq > 1 ? n_seq : 1;
    const bool charge_mtp = !mp->no_mtp;
    const int hot_override = mp->hot_experts_given ? mp->hot_experts : -1;

    nemochonk_shape s;
    char why[512] = "";
    if (nemochonk_validate_gguf_header(g, &s, hot_override, charge_mtp, why, sizeof why) != 0) {
        if (w) fj_refusal(w, "will_not_load", "loader_refuses", why, 0, 0);
        NC_TXT("fit: %s\n  verdict       WILL NOT LOAD - %s\n", path, why);
        return 1;
    }

    const bool mtp_on = charge_mtp && s.n_mtp > 0;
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
    bool has_gpu = (mp->gpu_mode != GPU_OFF) && gpu_available(gpu_name, sizeof gpu_name);
    model_gpu_budget_info gbi;
    memset(&gbi, 0, sizeof gbi);
    uint64_t vram_cap = 16ULL << 30;
    uint64_t vram_free_budget = vram_cap;
    if (has_gpu && gpu_device_budget(mp->reserve_vram_pct, 0, false, &gbi)) {
        vram_cap = gbi.driver_total > 0 ? gbi.driver_total : gbi.budget;
        vram_free_budget = gbi.budget > 0 ? gbi.budget : vram_cap;
    }

    int n_threads = mp->n_threads > 0 ? mp->n_threads : plat_cpu_count();
    if (n_threads < 1) n_threads = 1;
    nemochonk_fit_plan plan;
    nemochonk_compute_fit_plan(&s, n_ctx, mp->n_batch, n_threads, slots, mtp_on, has_gpu, &plan);

    const uint64_t vram_dense_shared = plan.vram_dense_shared;
    const uint64_t vram_mtp          = plan.vram_mtp;
    const uint64_t vram_mqa_arena    = plan.vram_mqa_arena;
    const uint64_t vram_gdp_rings    = plan.vram_gdp_rings;
    const uint64_t vram_ctx_arena    = plan.vram_ctx_arena;
    const uint64_t vram_exps_hot     = plan.vram_exps_hot;
    const uint64_t vram_scratch_dma  = plan.vram_scratch_dma;
    const uint64_t cuda_kept         = plan.cuda_kept;
    const uint64_t vram_total        = plan.vram_total;
    const uint64_t ram_exps_warm     = plan.ram_exps_warm;
    const uint64_t ram_worker_scratch = plan.ram_worker_scratch;
    const uint64_t ram_locked_total  = plan.ram_locked_total;
    const int      hot_per_layer     = plan.hot_per_layer;
    const int      warm_per_layer    = plan.warm_per_layer;

    // Fit decision: on hybrid GPU route, VRAM must fit live device budget AND locked DDR5 must fit available/total RAM;
    // when no GPU is present (or --gpu off), host RAM alone decides fit.
    const bool vram_fits = !has_gpu || (vram_total <= vram_free_budget);
    const bool ram_fits  = (ram_budget == 0) || (ram_locked_total <= ram_budget);
    const bool overall_fits = has_gpu ? (vram_fits && ram_fits) : ram_fits;

    const uint64_t active_hot_bytes = s.dense_shared_bytes +
        (s.trunk_routed_bytes * (uint64_t)s.n_expert_used / (uint64_t)s.n_expert);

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
        fj_u64(w, "vram_total_bytes", vram_total);
        fj_u64(w, "vram_budget_bytes", vram_free_budget);
        fj_u64(w, "ram_exps_warm_mlock_bytes", ram_exps_warm);
        fj_u64(w, "ram_worker_scratch_bytes", ram_worker_scratch);
        fj_u64(w, "ram_locked_total_bytes", ram_locked_total);
        fj_u64(w, "ram_total_bytes", ram_total);
        fj_end(w);
        fj_end(w);

        fj_obj(w, "plans");
        fj_obj(w, "host");
        fj_str(w, "code", ram_fits ? "fits" : "pages");
        fj_str(w, "kv_format", "fp8");
        fj_u64(w, "required_host_bytes", ram_locked_total);
        fj_u64_or_null(w, "available_host_bytes", ram_budget > 0, ram_budget);
        fj_i64_or_null(w, "spare_host_bytes", ram_budget > 0, fj_spare(ram_budget, ram_locked_total));
        fj_end(w);
        if (!has_gpu) {
            fj_null(w, "device");
        } else {
            fj_obj(w, "device");
            fj_str(w, "code", overall_fits ? "fits" : "pages");
            fj_str(w, "kv_format", "fp8");
            fj_u64(w, "required_host_bytes", ram_locked_total);
            fj_u64_or_null(w, "available_host_bytes", ram_budget > 0, ram_budget);
            fj_i64_or_null(w, "spare_host_bytes", ram_budget > 0, fj_spare(ram_budget, ram_locked_total));
            fj_obj(w, "placement");
            fj_str(w, "backend", "cuda");
            fj_str(w, "device", gpu_name);
            fj_u64(w, "budget_bytes", vram_free_budget);
            fj_u64(w, "scratch_and_headroom_bytes", vram_scratch_dma);
            fj_u64(w, "headroom_bytes", cuda_kept);
            fj_u64(w, "device_bytes", vram_total);
            fj_u64(w, "device_weight_bytes", vram_dense_shared + vram_mtp + vram_exps_hot);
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
        fj_i64_or_null(w, "spare_bytes", has_gpu, fj_spare(vram_free_budget, vram_total));
        fj_end(w);

        fj_arr(w, "gates");
        fj_end_arr(w);
        fj_arr(w, "notes");
        fj_note(w, "nemochonk_hybrid_tier",
                "Dense/shared core, MTP drafter, static FP8 Sparse-MQA arena, 5-slot GDP rings, "
                "and exps_hot reside in GPU VRAM; exps_warm resides in 4K-aligned mlock DDR5");
        fj_end_arr(w);
        return overall_fits ? 0 : 1;
    }

    NC_TXT("fit: %s\n", path);
    NC_TXT("  model         nemochonk, %d trunk blocks (%d GDP, %d Sparse-MQA, %d DenseFFN, %d Shortcut-MoE), "
           "%d routed experts (%d active + %d shared)%s\n",
           s.n_trunk, s.n_gdp_blocks, s.n_mqa_blocks, s.n_dense_ffn_blocks, s.n_moe_blocks,
           s.n_expert, s.n_expert_used, s.n_expert_shared,
           s.n_mtp > 0 ? (mtp_on ? ", 1 Depth-3 MTP block charged" : ", 1 Depth-3 MTP block skipped (--no-mtp)") : "");
    NC_TXT("  context       %d tokens (trained %d), %d slot%s\n",
           n_ctx, s.n_ctx_train, slots, slots == 1 ? "" : "s");
    NC_TXT("  file weights  %.2f GiB (%" PRIu64 " bytes; router uint16[%d] permutation verified)\n",
           (double)s.total_weight_bytes / 1073741824.0, s.total_weight_bytes, s.n_expert);
    if (has_gpu) {
        NC_TXT("  vram tier     %s (free budget %.2f GiB / %.2f GiB total)\n",
               gpu_name,
               (double)vram_free_budget / 1073741824.0, (double)vram_cap / 1073741824.0);
        NC_TXT("    dense+shrd  %.2f GiB (embeddings, LM head, %d GDP, %d Sparse-MQA+indexer, %d DenseFFN, %d shared+latent+routers)\n",
               (double)vram_dense_shared / 1073741824.0,
               s.n_gdp_blocks, s.n_mqa_blocks, s.n_dense_ffn_blocks, s.n_moe_blocks);
        if (s.n_mtp > 0)
            NC_TXT("    mtp drafter %.2f GiB (Depth-3 MTP block 40%s)\n",
                   (double)vram_mtp / 1073741824.0, mtp_on ? ", all 512 MTP experts on GPU" : " omitted");
        NC_TXT("    256k/arena  %.2f GiB (%.2f GiB FP8 E4M3 Sparse-MQA + DSA indexer @ %" PRIu64 " B/tok/layer + %.2f GiB %d x 5-slot GDP rings)\n",
               (double)vram_ctx_arena / 1073741824.0,
               (double)vram_mqa_arena / 1073741824.0, plan.mqa_row_bytes,
               (double)vram_gdp_rings / 1073741824.0, s.n_gdp_blocks);
        NC_TXT("    exps_hot    %.2f GiB (%d/%d = %.1f%% hot experts/layer in native MXFP4)\n",
               (double)vram_exps_hot / 1073741824.0, hot_per_layer, s.n_expert,
               100.0 * (double)hot_per_layer / (double)s.n_expert);
        NC_TXT("    scratch+dma %.2f GiB (compute workspace, PCIe 5.0 x8 async DMA staging, CUDA allowance)\n",
               (double)vram_scratch_dma / 1073741824.0);
        NC_TXT("    VRAM TOTAL  %.2f GiB (%" PRIu64 " bytes)\n",
               (double)vram_total / 1073741824.0, vram_total);
    }
    NC_TXT("  ddr5 tier     %.2f GiB available / %.2f GiB total system RAM\n",
           (double)ram_avail / 1073741824.0, (double)ram_total / 1073741824.0);
    NC_TXT("    exps_warm   %.2f GiB (%d/%d warm experts/layer in native MXFP4, 4K-aligned mlock @ offset %" PRIu64 ")\n",
           (double)ram_exps_warm / 1073741824.0, warm_per_layer, s.n_expert, s.warm_region_offset);
    NC_TXT("    cpu+dma     %.2f GiB (%d worker threads canonical Q8_1/MXFP8 scratch + pinned DMA)\n",
           (double)ram_worker_scratch / 1073741824.0, n_threads);
    NC_TXT("    RAM LOCKED  %.2f GiB (%" PRIu64 " bytes; %.2f GiB free for OS/tools)\n",
           (double)ram_locked_total / 1073741824.0, ram_locked_total,
           ram_total > ram_locked_total ? (double)(ram_total - ram_locked_total) / 1073741824.0 : 0.0);
    NC_TXT("  verdict       %s (VRAM %.2f / %.2f GiB, locked RAM %.2f / %.2f GiB at ctx %d)\n",
           overall_fits ? "FITS" : "DOES NOT FIT",
           (double)vram_total / 1073741824.0, (double)vram_free_budget / 1073741824.0,
           (double)ram_locked_total / 1073741824.0, (double)ram_budget / 1073741824.0, n_ctx);
    return overall_fits ? 0 : 1;
}
