// moonshotai/Kimi-K3.1-Pro ("kimi") GGUF header validator and 3-tier
// (16 GB VRAM + 64 GB DDR5 + O_DIRECT io_uring NVMe) memory planner.
#include "kimi.h"

#include "compat.h"
#include "fitjson.h"
#include "gpu.h"
#include "quants.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

RUNNER_PRINTF(3, 4)
static int km_fail(char *why, size_t cap, const char *fmt, ...) {
    if (why && cap > 0) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(why, cap, fmt, ap);
        va_end(ap);
    }
    return -1;
}

static const gguf_tensor *km_require_tensor(gguf_file *g, const char *name,
                                            uint32_t dims, uint64_t ne0,
                                            uint64_t ne1, uint64_t ne2,
                                            char *why, size_t cap) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    if (!t) {
        km_fail(why, cap, "missing required tensor '%s'", name);
        return NULL;
    }
    if (t->n_dims != dims || t->ne[0] != ne0 ||
        (dims >= 2 && t->ne[1] != ne1) || (dims >= 3 && t->ne[2] != ne2)) {
        km_fail(why, cap,
                "tensor '%s' has shape [%llu,%llu,%llu] (%u-D), expected [%llu,%llu,%llu] (%u-D)",
                name, (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
                (unsigned long long)t->ne[2], t->n_dims,
                (unsigned long long)ne0, (unsigned long long)ne1,
                (unsigned long long)ne2, dims);
        return NULL;
    }
    return t;
}

static uint64_t km_gguf_get_u64(gguf_file *g, const char *key, uint64_t dflt) {
    const gguf_kv *kv = gguf_get(g, key);
    if (!kv) return dflt;
    if (kv->type == GGUF_T_U64 || kv->type == GGUF_T_U32 || kv->type == GGUF_T_U16 || kv->type == GGUF_T_U8)
        return kv->v.u64;
    if (kv->type == GGUF_T_I64 || kv->type == GGUF_T_I32 || kv->type == GGUF_T_I16 || kv->type == GGUF_T_I8)
        return kv->v.i64 >= 0 ? (uint64_t)kv->v.i64 : dflt;
    return dflt;
}

static uint64_t km_tensor_bytes_checked(const gguf_tensor *t) {
    if (!t || !ggml_type_supported(t->type) || t->type == T_Q1_0 || t->nbytes == 0ULL)
        return 0ULL;
    int bs = ggml_block_size(t->type);
    if (bs <= 0 || t->ne[0] == 0ULL || (t->ne[0] % (uint64_t)bs) != 0ULL)
        return 0ULL;
    size_t row_b = ggml_row_size(t->type, (int64_t)t->ne[0]);
    uint64_t rows = 1ULL;
    for (uint32_t d = 1; d < t->n_dims; d++) {
        if (t->ne[d] == 0ULL || rows > UINT64_MAX / t->ne[d]) return 0ULL;
        rows *= t->ne[d];
    }
    if (row_b == 0u || rows > UINT64_MAX / (uint64_t)row_b) return 0ULL;
    uint64_t want = (uint64_t)row_b * rows;
    return want == t->nbytes ? want : 0ULL;
}

static const char *km_exp_type_label(int t, bool cold_rans) {
    if (t == KIMI_EXP_DUAL_E8) return cold_rans ? "dual_e8_rans" : "dual_e8";
    const char *nm = ggml_type_name(t);
    return nm ? nm : "unknown";
}

int kimi_validate_gguf_header(gguf_file *g, kimi_shape *s,
                              int hot_override, bool charge_dspark,
                              char *why, size_t why_cap) {
    if (!g || !s) return km_fail(why, why_cap, "null GGUF or shape");
    memset(s, 0, sizeof(*s));

    const char *arch = gguf_get_str(g, "general.architecture", "");
    if (strcmp(arch, "kimi") != 0)
        return km_fail(why, why_cap, "expected general.architecture 'kimi', got '%s'", arch);

    s->n_parts     = (int)gguf_map_count(g);
    if (s->n_parts < 1) s->n_parts = 1;
    s->n_layers    = (int)gguf_get_u32(g, "kimi.block_count", 0);
    s->n_embd      = (int)gguf_get_u32(g, "kimi.embedding_length", 0);
    s->n_ff_dense  = (int)gguf_get_u32(g, "kimi.feed_forward_length", 0);
    s->n_vocab     = (int)gguf_get_u32(g, "kimi.vocab_size", 0);
    s->n_ctx_train = (int)gguf_get_u32(g, "kimi.context_length", 0);
    s->rms_eps     = gguf_get_f32(g, "kimi.attention.layer_norm_rms_epsilon", 1e-5f);

    if (s->n_layers < 1 || s->n_layers > KIMI_MAX_LAYERS)
        return km_fail(why, why_cap, "kimi.block_count %d out of range [1..%d]",
                       s->n_layers, KIMI_MAX_LAYERS);
    if (s->n_embd < 32 || (s->n_embd % 32) != 0)
        return km_fail(why, why_cap, "kimi.embedding_length %d must be a multiple of 32", s->n_embd);
    if (s->n_vocab < 64 || s->n_ctx_train < 16)
        return km_fail(why, why_cap, "invalid vocab_size=%d or context_length=%d",
                       s->n_vocab, s->n_ctx_train);

    s->attn_res_block_size = (int)gguf_get_u32(g, "kimi.attn_res.block_size", 0);
    if (s->attn_res_block_size > 0) {
        s->n_attn_res_blocks = (s->n_layers + s->attn_res_block_size - 1) / s->attn_res_block_size;
        if (s->n_attn_res_blocks > KIMI_MAX_ATTN_RES_BLOCKS)
            return km_fail(why, why_cap, "attn_res blocks %d exceeds max %d",
                           s->n_attn_res_blocks, KIMI_MAX_ATTN_RES_BLOCKS);
    }

    s->situ_beta        = gguf_get_f32(g, "kimi.situ.beta", 4.0f);
    s->situ_linear_beta = gguf_get_f32(g, "kimi.situ.linear_beta", 25.0f);

    s->kda_heads            = (int)gguf_get_u32(g, "kimi.kda.head_count", 0);
    s->kda_head_dim         = (int)gguf_get_u32(g, "kimi.kda.head_dim", 0);
    s->kda_conv_k           = (int)gguf_get_u32(g, "kimi.kda.conv_kernel", 4);
    s->kda_gate_rank        = (int)gguf_get_u32(g, "kimi.kda.gate_rank", 0);
    s->kda_gate_lower_bound = gguf_get_f32(g, "kimi.kda.gate_lower_bound", 0.0f);

    s->n_head              = (int)gguf_get_u32(g, "kimi.attention.head_count", 0);
    s->qk_nope_dim         = (int)gguf_get_u32(g, "kimi.attention.qk_nope_dim", 0);
    s->qk_rope_dim         = (int)gguf_get_u32(g, "kimi.attention.qk_rope_dim", 0);
    s->v_head_dim          = (int)gguf_get_u32(g, "kimi.attention.v_head_dim", 0);
    s->q_lora_rank         = (int)gguf_get_u32(g, "kimi.attention.q_lora_rank", 0);
    s->kv_lora_rank        = (int)gguf_get_u32(g, "kimi.attention.kv_lora_rank", 0);
    s->mla_use_nope        = gguf_get_bool(g, "kimi.attention.use_nope", true);
    s->mla_use_output_gate = gguf_get_bool(g, "kimi.attention.use_output_gate", true);
    s->idx_heads           = (int)gguf_get_u32(g, "kimi.attention.indexer.head_count", 0);
    s->idx_dim             = (int)gguf_get_u32(g, "kimi.attention.indexer.key_length", 0);
    s->idx_topk            = (int)gguf_get_u32(g, "kimi.attention.indexer.top_k", 0);

    s->n_expert            = (int)gguf_get_u32(g, "kimi.expert_count", 0);
    s->n_expert_used       = (int)gguf_get_u32(g, "kimi.expert_used_count", 0);
    s->n_expert_shared     = (int)gguf_get_u32(g, "kimi.expert_shared_count", 0);
    s->n_ff_exp            = (int)gguf_get_u32(g, "kimi.expert_feed_forward_length", 0);
    s->n_ff_shexp          = s->n_expert_shared * s->n_ff_exp;
    s->moe_latent          = (int)gguf_get_u32(g, "kimi.moe_latent_size", 0);
    s->latent_use_norm     = gguf_get_bool(g, "kimi.latent_moe_use_norm", true);
    s->expert_weights_norm = gguf_get_bool(g, "kimi.expert_weights_norm", true);
    s->routed_scale        = gguf_get_f32(g, "kimi.expert_weights_scale", 1.0f);

    if (s->n_expert > KIMI_MAX_EXPERTS)
        return km_fail(why, why_cap, "kimi.expert_count %d exceeds max %d",
                       s->n_expert, KIMI_MAX_EXPERTS);

    const gguf_kv *kv_mix = gguf_get(g, "kimi.block_mixer");
    const gguf_kv *kv_ffn = gguf_get(g, "kimi.block_ffn");
    if (!kv_mix || kv_mix->type != GGUF_T_ARR || kv_mix->arr_type != GGUF_T_U32 ||
        (int)kv_mix->arr_n != s->n_layers)
        return km_fail(why, why_cap, "missing or invalid kimi.block_mixer array");
    if (!kv_ffn || kv_ffn->type != GGUF_T_ARR || kv_ffn->arr_type != GGUF_T_U32 ||
        (int)kv_ffn->arr_n != s->n_layers)
        return km_fail(why, why_cap, "missing or invalid kimi.block_ffn array");

    const uint32_t *mix_arr = (const uint32_t *)kv_mix->arr_raw;
    const uint32_t *ffn_arr = (const uint32_t *)kv_ffn->arr_raw;
    for (int l = 0; l < s->n_layers; l++) {
        if (mix_arr[l] == 1u) {
            s->block_mixer[l] = 'K';
            s->n_kda_blocks++;
        } else if (mix_arr[l] == 2u) {
            s->block_mixer[l] = 'D';
            s->n_dsa_blocks++;
        } else {
            return km_fail(why, why_cap, "invalid block_mixer[%d]=%u", l, mix_arr[l]);
        }
        if (ffn_arr[l] == 1u) {
            s->block_ffn[l] = 'D';
            s->n_dense_ffn_blocks++;
        } else if (ffn_arr[l] == 2u) {
            s->block_ffn[l] = 'M';
            s->n_moe_blocks++;
        } else {
            return km_fail(why, why_cap, "invalid block_ffn[%d]=%u", l, ffn_arr[l]);
        }
    }

    if (s->n_moe_blocks > 0) {
        if (s->n_expert < 2 || s->n_expert_used < 1 || s->n_expert_used > s->n_expert ||
            s->n_expert_used > 16)
            return km_fail(why, why_cap, "invalid MoE expert_count=%d used=%d (max used=16)",
                           s->n_expert, s->n_expert_used);
        if (s->n_ff_exp < 32 || (s->n_ff_exp % 32) != 0)
            return km_fail(why, why_cap, "kimi.expert_feed_forward_length %d must be multiple of 32",
                           s->n_ff_exp);
        int exp_in = s->moe_latent > 0 ? s->moe_latent : s->n_embd;
        if (exp_in < 32 || exp_in > 8192 || (exp_in % 32) != 0)
            return km_fail(why, why_cap, "routed expert input dim %d must be multiple of 32 in [32, 8192]", exp_in);
    }

    const gguf_kv *kv_hot = gguf_get(g, "kimi.expert_hot_count");
    if (kv_hot && kv_hot->type == GGUF_T_ARR && kv_hot->arr_type == GGUF_T_U16 &&
        (int)kv_hot->arr_n == s->n_layers) {
        const uint16_t *ha = (const uint16_t *)kv_hot->arr_raw;
        for (int l = 0; l < s->n_layers; l++) {
            if (s->block_ffn[l] == 'M') {
                if ((int)ha[l] > s->n_expert)
                    return km_fail(why, why_cap, "expert_hot_count[%d]=%u > n_expert=%d",
                                   l, (unsigned)ha[l], s->n_expert);
                s->file_hot[l] = ha[l];
                int eff = hot_override >= 0 ? hot_override : (int)ha[l];
                if (eff > (int)ha[l]) eff = (int)ha[l];
                if (eff < 0) eff = 0;
                s->eff_hot[l] = (uint16_t)eff;
            }
        }
    } else if (s->n_moe_blocks > 0) {
        return km_fail(why, why_cap, "missing kimi.expert_hot_count u16[%d]", s->n_layers);
    }

    uint32_t cold_type_u = gguf_get_u32(g, "kimi.expert_cold_type", (uint32_t)T_IQ3_XXS);
    s->cold_w1_bytes      = km_gguf_get_u64(g, "kimi.cold_w1_bytes", 0ULL);
    s->cold_w3_bytes      = km_gguf_get_u64(g, "kimi.cold_w3_bytes", 0ULL);
    s->cold_w2_bytes      = km_gguf_get_u64(g, "kimi.cold_w2_bytes", 0ULL);
    s->cold_bundle_stride = km_gguf_get_u64(g, "kimi.cold_bundle_stride", 0ULL);
    s->cold_region_offset = km_gguf_get_u64(g, "kimi.cold_region_offset", 0ULL);
    s->cold_rans          = gguf_get_bool(g, "kimi.cold_rans", false);

    bool any_cold = false;
    for (int l = 0; l < s->n_layers; l++) {
        if (s->block_ffn[l] == 'M' && (int)s->file_hot[l] < s->n_expert) {
            any_cold = true;
            s->cold_exp_type[l] = (uint8_t)cold_type_u;
        }
    }
    if (any_cold) {
        if (s->cold_bundle_stride == 0ULL || (s->cold_bundle_stride % 4096ULL) != 0ULL)
            return km_fail(why, why_cap,
                           "kimi.cold_bundle_stride %" PRIu64 " must be a non-zero multiple of 4096",
                           s->cold_bundle_stride);
        if (s->cold_w1_bytes + s->cold_w3_bytes + s->cold_w2_bytes > s->cold_bundle_stride)
            return km_fail(why, why_cap, "cold w1+w3+w2 exceeds cold_bundle_stride");
        if ((s->cold_region_offset % 4096ULL) != 0ULL)
            return km_fail(why, why_cap,
                           "kimi.cold_region_offset %" PRIu64 " is not 4096-byte aligned for O_DIRECT",
                           s->cold_region_offset);
        if (s->cold_rans) {
            const gguf_kv *kv_co = gguf_get(g, "kimi.cold_offs_4k");
            uint64_t want_n = (uint64_t)s->n_layers * (uint64_t)(s->n_expert + 1);
            if (!kv_co || kv_co->type != GGUF_T_ARR || kv_co->arr_type != GGUF_T_U32 ||
                kv_co->arr_n != want_n)
                return km_fail(why, why_cap, "missing or invalid kimi.cold_offs_4k u32[%" PRIu64 "]", want_n);
            s->cold_offs_4k = (const uint32_t *)kv_co->arr_raw;
        }
    }

    const gguf_kv *kv_perm = gguf_get(g, "kimi.expert_permutation");
    if (s->n_moe_blocks > 0) {
        if (!kv_perm || kv_perm->type != GGUF_T_ARR || kv_perm->arr_type != GGUF_T_U16 ||
            kv_perm->arr_n != (uint64_t)s->n_layers * (uint64_t)s->n_expert)
            return km_fail(why, why_cap, "missing or invalid kimi.expert_permutation");
        memcpy(s->perm, kv_perm->arr_raw,
               (size_t)s->n_layers * (size_t)s->n_expert * sizeof(uint16_t));
        s->has_perm = true;
        uint8_t seen[KIMI_MAX_EXPERTS];
        for (int l = 0; l < s->n_layers; l++) {
            if (s->block_ffn[l] != 'M') continue;
            memset(seen, 0, (size_t)s->n_expert);
            const uint16_t *pl = &s->perm[l * s->n_expert];
            for (int e = 0; e < s->n_expert; e++) {
                if ((int)pl[e] >= s->n_expert || seen[pl[e]])
                    return km_fail(why, why_cap,
                                   "kimi.expert_permutation layer %d is not a bijection at index %d",
                                   l, e);
                seen[pl[e]] = 1u;
            }
        }
    }

    // Validate global trunk tensors
    const gguf_tensor *t_emb = km_require_tensor(g, "token_embd.weight", 2,
                                                 (uint64_t)s->n_embd, (uint64_t)s->n_vocab, 0,
                                                 why, why_cap);
    const gguf_tensor *t_on  = km_require_tensor(g, "output_norm.weight", 1,
                                                 (uint64_t)s->n_embd, 0, 0, why, why_cap);
    const gguf_tensor *t_out = km_require_tensor(g, "output.weight", 2,
                                                 (uint64_t)s->n_embd, (uint64_t)s->n_vocab, 0,
                                                 why, why_cap);
    if (!t_emb || !t_on || !t_out) return -1;
    s->tok_embd_bytes = km_tensor_bytes_checked(t_emb);
    s->out_pack_bytes = km_tensor_bytes_checked(t_out);
    s->spine_bytes += s->tok_embd_bytes +
                      km_tensor_bytes_checked(t_on) +
                      s->out_pack_bytes;

    if (s->attn_res_block_size > 0) {
        const gguf_tensor *arn = km_require_tensor(g, "output_attn_res_norm.weight", 1,
                                                   (uint64_t)s->n_embd, 0, 0, why, why_cap);
        const gguf_tensor *arp = km_require_tensor(g, "output_attn_res_proj.weight", 2,
                                                   (uint64_t)s->n_embd, 1ULL, 0, why, why_cap);
        if (!arn || !arp) return -1;
        if (arp->type != T_F32 && arp->type != T_BF16 && arp->type != T_F16)
            return km_fail(why, why_cap, "tensor 'output_attn_res_proj.weight' must be F32, BF16, or F16");
        s->out_res_proj_bytes = km_tensor_bytes_checked(arp);
        s->spine_bytes += km_tensor_bytes_checked(arn) + s->out_res_proj_bytes;
    }

    char tname[128];
    for (int l = 0; l < s->n_layers; l++) {
        snprintf(tname, sizeof(tname), "blk.%d.attn_norm.weight", l);
        const gguf_tensor *an = km_require_tensor(g, tname, 1, (uint64_t)s->n_embd, 0, 0, why, why_cap);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_norm.weight", l);
        const gguf_tensor *fn = km_require_tensor(g, tname, 1, (uint64_t)s->n_embd, 0, 0, why, why_cap);
        if (!an || !fn) return -1;
        s->spine_bytes += km_tensor_bytes_checked(an) + km_tensor_bytes_checked(fn);

        if (s->attn_res_block_size > 0) {
            snprintf(tname, sizeof(tname), "blk.%d.attn_res_norm.weight", l);
            const gguf_tensor *rn1 = km_require_tensor(g, tname, 1, (uint64_t)s->n_embd, 0, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.attn_res_proj.weight", l);
            const gguf_tensor *rp1 = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, 1ULL, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.ffn_res_norm.weight", l);
            const gguf_tensor *rn2 = km_require_tensor(g, tname, 1, (uint64_t)s->n_embd, 0, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.ffn_res_proj.weight", l);
            const gguf_tensor *rp2 = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, 1ULL, 0, why, why_cap);
            if (!rn1 || !rp1 || !rn2 || !rp2) return -1;
            if ((rp1->type != T_F32 && rp1->type != T_BF16 && rp1->type != T_F16) ||
                (rp2->type != T_F32 && rp2->type != T_BF16 && rp2->type != T_F16))
                return km_fail(why, why_cap, "AttnRes proj tensor at layer %d must be F32, BF16, or F16", l);
            s->attn_res_proj_bytes[l] = km_tensor_bytes_checked(rp1);
            s->ffn_res_proj_bytes[l]  = km_tensor_bytes_checked(rp2);
            s->spine_bytes += km_tensor_bytes_checked(rn1) + s->attn_res_proj_bytes[l] +
                              km_tensor_bytes_checked(rn2) + s->ffn_res_proj_bytes[l];
        }

        if (s->block_mixer[l] == 'K') {
            uint64_t kd = (uint64_t)s->kda_heads * (uint64_t)s->kda_head_dim;
            const gguf_tensor *tq, *tk, *tv, *tqc, *tkc, *tvc, *tfa, *tfb, *tdt, *tal, *tb, *tg, *ton, *to;
            snprintf(tname, sizeof(tname), "blk.%d.kda_q.weight", l);
            tq = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, kd, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.kda_k.weight", l);
            tk = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, kd, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.kda_v.weight", l);
            tv = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, kd, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.kda_q_conv.weight", l);
            tqc = km_require_tensor(g, tname, 2, (uint64_t)s->kda_conv_k, kd, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.kda_k_conv.weight", l);
            tkc = km_require_tensor(g, tname, 2, (uint64_t)s->kda_conv_k, kd, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.kda_v_conv.weight", l);
            tvc = km_require_tensor(g, tname, 2, (uint64_t)s->kda_conv_k, kd, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.kda_fa.weight", l);
            tfa = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, (uint64_t)s->kda_gate_rank, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.kda_fb.weight", l);
            tfb = km_require_tensor(g, tname, 2, (uint64_t)s->kda_gate_rank, kd, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.kda_dt_bias.weight", l);
            tdt = km_require_tensor(g, tname, 1, kd, 0, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.kda_a_log.weight", l);
            tal = km_require_tensor(g, tname, 1, (uint64_t)s->kda_heads, 0, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.kda_b.weight", l);
            tb = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, (uint64_t)s->kda_heads, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.kda_g.weight", l);
            tg = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, kd, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.kda_o_norm.weight", l);
            ton = km_require_tensor(g, tname, 1, (uint64_t)s->kda_head_dim, 0, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.kda_o.weight", l);
            to = km_require_tensor(g, tname, 2, kd, (uint64_t)s->n_embd, 0, why, why_cap);
            if (!tq || !tk || !tv || !tqc || !tkc || !tvc || !tfa || !tfb ||
                !tdt || !tal || !tb || !tg || !ton || !to)
                return -1;
            if (tqc->type != T_F32 || tkc->type != T_F32 || tvc->type != T_F32)
                return km_fail(why, why_cap, "KDA conv1d taps at layer %d must be F32", l);
            s->tier_c_mix_bytes[l][0] = km_tensor_bytes_checked(tq);
            s->tier_c_mix_bytes[l][1] = km_tensor_bytes_checked(tk);
            s->tier_c_mix_bytes[l][2] = km_tensor_bytes_checked(tv);
            s->tier_c_mix_bytes[l][3] = km_tensor_bytes_checked(tfa);
            s->tier_c_mix_bytes[l][4] = km_tensor_bytes_checked(tfb);
            s->tier_c_mix_bytes[l][5] = km_tensor_bytes_checked(tb);
            s->tier_c_mix_bytes[l][6] = km_tensor_bytes_checked(tg);
            s->tier_c_mix_bytes[l][7] = km_tensor_bytes_checked(to);
            for (int mi = 0; mi < 8; mi++) {
                if (s->tier_c_mix_bytes[l][mi] > s->max_2d_spine_bytes)
                    s->max_2d_spine_bytes = s->tier_c_mix_bytes[l][mi];
            }
            s->spine_bytes += km_tensor_bytes_checked(tq) + km_tensor_bytes_checked(tk) +
                              km_tensor_bytes_checked(tv) + km_tensor_bytes_checked(tqc) +
                              km_tensor_bytes_checked(tkc) + km_tensor_bytes_checked(tvc) +
                              km_tensor_bytes_checked(tfa) + km_tensor_bytes_checked(tfb) +
                              km_tensor_bytes_checked(tdt) + km_tensor_bytes_checked(tal) +
                              km_tensor_bytes_checked(tb) + km_tensor_bytes_checked(tg) +
                              km_tensor_bytes_checked(ton) + km_tensor_bytes_checked(to);
        } else {
            uint64_t q_dim   = (uint64_t)s->n_head * (uint64_t)(s->qk_nope_dim + s->qk_rope_dim);
            uint64_t kva_dim = (uint64_t)(s->kv_lora_rank + s->qk_rope_dim);
            uint64_t kvb_dim = (uint64_t)s->n_head * (uint64_t)(s->qk_nope_dim + s->v_head_dim);
            uint64_t vo_dim  = (uint64_t)s->n_head * (uint64_t)s->v_head_dim;
            snprintf(tname, sizeof(tname), "blk.%d.attn_q_a.weight", l);
            const gguf_tensor *tqa = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, (uint64_t)s->q_lora_rank, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.attn_q_a_norm.weight", l);
            const gguf_tensor *tqan = km_require_tensor(g, tname, 1, (uint64_t)s->q_lora_rank, 0, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.attn_q_b.weight", l);
            const gguf_tensor *tqb = km_require_tensor(g, tname, 2, (uint64_t)s->q_lora_rank, q_dim, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.attn_kv_a.weight", l);
            const gguf_tensor *tkva = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, kva_dim, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.attn_kv_a_norm.weight", l);
            const gguf_tensor *tkvan = km_require_tensor(g, tname, 1, (uint64_t)s->kv_lora_rank, 0, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.attn_kv_b.weight", l);
            const gguf_tensor *tkvb = km_require_tensor(g, tname, 2, (uint64_t)s->kv_lora_rank, kvb_dim, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.attn_output.weight", l);
            const gguf_tensor *tao = km_require_tensor(g, tname, 2, vo_dim, (uint64_t)s->n_embd, 0, why, why_cap);
            if (!tqa || !tqan || !tqb || !tkva || !tkvan || !tkvb || !tao) return -1;
            s->tier_c_mix_bytes[l][0] = km_tensor_bytes_checked(tqa);
            s->tier_c_mix_bytes[l][1] = km_tensor_bytes_checked(tkva);
            s->tier_c_mix_bytes[l][2] = km_tensor_bytes_checked(tqb);
            s->tier_c_mix_bytes[l][4] = km_tensor_bytes_checked(tao);
            s->attn_kv_b_bytes[l]     = km_tensor_bytes_checked(tkvb);
            s->spine_bytes += km_tensor_bytes_checked(tqa) + km_tensor_bytes_checked(tqan) +
                              km_tensor_bytes_checked(tqb) + km_tensor_bytes_checked(tkva) +
                              km_tensor_bytes_checked(tkvan) + s->attn_kv_b_bytes[l] +
                              km_tensor_bytes_checked(tao);
            if (s->mla_use_output_gate) {
                snprintf(tname, sizeof(tname), "blk.%d.attn_g.weight", l);
                const gguf_tensor *tag = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, vo_dim, 0, why, why_cap);
                if (!tag) return -1;
                s->tier_c_mix_bytes[l][3] = km_tensor_bytes_checked(tag);
                s->spine_bytes += s->tier_c_mix_bytes[l][3];
            }
            if (s->idx_heads > 0) {
                uint64_t iqd = (uint64_t)s->idx_heads * (uint64_t)s->idx_dim;
                snprintf(tname, sizeof(tname), "blk.%d.idx_wq_b.weight", l);
                const gguf_tensor *tiq = km_require_tensor(g, tname, 2, (uint64_t)s->q_lora_rank, iqd, 0, why, why_cap);
                snprintf(tname, sizeof(tname), "blk.%d.idx_wk.weight", l);
                const gguf_tensor *tik = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, (uint64_t)s->idx_dim, 0, why, why_cap);
                snprintf(tname, sizeof(tname), "blk.%d.idx_k_norm.weight", l);
                const gguf_tensor *tiknw = km_require_tensor(g, tname, 1, (uint64_t)s->idx_dim, 0, 0, why, why_cap);
                snprintf(tname, sizeof(tname), "blk.%d.idx_k_norm.bias", l);
                const gguf_tensor *tiknb = km_require_tensor(g, tname, 1, (uint64_t)s->idx_dim, 0, 0, why, why_cap);
                snprintf(tname, sizeof(tname), "blk.%d.idx_weights.weight", l);
                const gguf_tensor *tiw = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, (uint64_t)s->idx_heads, 0, why, why_cap);
                if (!tiq || !tik || !tiknw || !tiknb || !tiw) return -1;
                s->tier_c_mix_bytes[l][5] = km_tensor_bytes_checked(tiq);
                s->tier_c_mix_bytes[l][6] = km_tensor_bytes_checked(tik);
                s->tier_c_mix_bytes[l][7] = km_tensor_bytes_checked(tiw);
                s->spine_bytes += km_tensor_bytes_checked(tiq) + km_tensor_bytes_checked(tik) +
                                  km_tensor_bytes_checked(tiknw) + km_tensor_bytes_checked(tiknb) +
                                  km_tensor_bytes_checked(tiw);
            }
            for (int mi = 0; mi < 8; mi++) {
                if (s->tier_c_mix_bytes[l][mi] > s->max_2d_spine_bytes)
                    s->max_2d_spine_bytes = s->tier_c_mix_bytes[l][mi];
            }
        }

        if (s->block_ffn[l] == 'D') {
            snprintf(tname, sizeof(tname), "blk.%d.ffn_gate.weight", l);
            const gguf_tensor *fg = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, (uint64_t)s->n_ff_dense, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.ffn_up.weight", l);
            const gguf_tensor *fu = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, (uint64_t)s->n_ff_dense, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.ffn_down.weight", l);
            const gguf_tensor *fd = km_require_tensor(g, tname, 2, (uint64_t)s->n_ff_dense, (uint64_t)s->n_embd, 0, why, why_cap);
            if (!fg || !fu || !fd) return -1;
            s->tier_b_ffn_bytes[l][0] = km_tensor_bytes_checked(fg);
            s->tier_b_ffn_bytes[l][1] = km_tensor_bytes_checked(fu);
            s->tier_b_ffn_bytes[l][2] = km_tensor_bytes_checked(fd);
            for (int bi = 0; bi < 3; bi++) {
                if (s->tier_b_ffn_bytes[l][bi] > s->max_2d_spine_bytes)
                    s->max_2d_spine_bytes = s->tier_b_ffn_bytes[l][bi];
            }
            s->spine_bytes += s->tier_b_ffn_bytes[l][0] + s->tier_b_ffn_bytes[l][1] +
                              s->tier_b_ffn_bytes[l][2];
        } else {
            uint64_t exp_in = (uint64_t)(s->moe_latent > 0 ? s->moe_latent : s->n_embd);
            snprintf(tname, sizeof(tname), "blk.%d.ffn_gate_inp.weight", l);
            const gguf_tensor *tgi = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, (uint64_t)s->n_expert, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "blk.%d.exp_probs_b.bias", l);
            const gguf_tensor *teb = km_require_tensor(g, tname, 1, (uint64_t)s->n_expert, 0, 0, why, why_cap);
            if (!tgi || !teb) return -1;
            s->tier_a_spine_bytes[l][0] = km_tensor_bytes_checked(tgi);
            s->spine_bytes += s->tier_a_spine_bytes[l][0] + km_tensor_bytes_checked(teb);

            if (s->n_ff_shexp > 0) {
                snprintf(tname, sizeof(tname), "blk.%d.ffn_gate_shexp.weight", l);
                const gguf_tensor *sg = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, (uint64_t)s->n_ff_shexp, 0, why, why_cap);
                snprintf(tname, sizeof(tname), "blk.%d.ffn_up_shexp.weight", l);
                const gguf_tensor *su = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, (uint64_t)s->n_ff_shexp, 0, why, why_cap);
                snprintf(tname, sizeof(tname), "blk.%d.ffn_down_shexp.weight", l);
                const gguf_tensor *sd = km_require_tensor(g, tname, 2, (uint64_t)s->n_ff_shexp, (uint64_t)s->n_embd, 0, why, why_cap);
                if (!sg || !su || !sd) return -1;
                s->tier_b_ffn_bytes[l][0] = km_tensor_bytes_checked(sg);
                s->tier_b_ffn_bytes[l][1] = km_tensor_bytes_checked(su);
                s->tier_b_ffn_bytes[l][2] = km_tensor_bytes_checked(sd);
                for (int bi = 0; bi < 3; bi++) {
                    if (s->tier_b_ffn_bytes[l][bi] > s->max_2d_spine_bytes)
                        s->max_2d_spine_bytes = s->tier_b_ffn_bytes[l][bi];
                }
                s->spine_bytes += s->tier_b_ffn_bytes[l][0] + s->tier_b_ffn_bytes[l][1] +
                                  s->tier_b_ffn_bytes[l][2];
            }
            if (s->moe_latent > 0) {
                snprintf(tname, sizeof(tname), "blk.%d.ffn_latent_down.weight", l);
                const gguf_tensor *ld = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, exp_in, 0, why, why_cap);
                snprintf(tname, sizeof(tname), "blk.%d.ffn_latent_up.weight", l);
                const gguf_tensor *lu = km_require_tensor(g, tname, 2, exp_in, (uint64_t)s->n_embd, 0, why, why_cap);
                if (!ld || !lu) return -1;
                s->tier_a_spine_bytes[l][1] = km_tensor_bytes_checked(ld);
                s->tier_a_spine_bytes[l][2] = km_tensor_bytes_checked(lu);
                s->spine_bytes += s->tier_a_spine_bytes[l][1] + s->tier_a_spine_bytes[l][2];
                if (s->latent_use_norm) {
                    snprintf(tname, sizeof(tname), "blk.%d.ffn_latent_norm.weight", l);
                    const gguf_tensor *ln = km_require_tensor(g, tname, 1, exp_in, 0, 0, why, why_cap);
                    if (!ln) return -1;
                    s->spine_bytes += km_tensor_bytes_checked(ln);
                }
            }

            if (s->file_hot[l] > 0) {
                snprintf(tname, sizeof(tname), "blk.%d.ffn_gate_up_exps_hot.weight", l);
                const gguf_tensor *hgu = km_require_tensor(g, tname, 3, exp_in,
                                                           2ULL * (uint64_t)s->n_ff_exp,
                                                           (uint64_t)s->file_hot[l], why, why_cap);
                snprintf(tname, sizeof(tname), "blk.%d.ffn_down_exps_hot.weight", l);
                const gguf_tensor *hdn = km_require_tensor(g, tname, 3, (uint64_t)s->n_ff_exp,
                                                           exp_in, (uint64_t)s->file_hot[l], why, why_cap);
                if (!hgu || !hdn) return -1;
                s->hot_exp_type[l] = (uint8_t)hgu->type;
                s->tier_a_hot_bytes[l][0] = km_tensor_bytes_checked(hgu);
                s->tier_a_hot_bytes[l][1] = km_tensor_bytes_checked(hdn);
                s->routed_hot_bytes += s->tier_a_hot_bytes[l][0] + s->tier_a_hot_bytes[l][1];
                uint64_t hb = 2ULL * (uint64_t)ggml_row_size((int)hgu->type, (int64_t)exp_in) * (uint64_t)s->n_ff_exp +
                              (uint64_t)ggml_row_size((int)hgu->type, (int64_t)s->n_ff_exp) * exp_in;
                if (hb > s->max_hot_stage_bytes) s->max_hot_stage_bytes = hb;
            }

            int n_cold = s->n_expert - (int)s->file_hot[l];
            if (n_cold > 0) {
                snprintf(tname, sizeof(tname), "blk.%d.ffn_exps_cold.bundle", l);
                uint64_t want_ne0 = s->cold_bundle_stride / 4ULL;
                uint64_t want_ne1 = (uint64_t)n_cold;
                if (s->cold_rans && s->cold_offs_4k) {
                    const uint32_t *loffs = &s->cold_offs_4k[(size_t)l * (size_t)(s->n_expert + 1)];
                    if (loffs[0] != 0u)
                        return km_fail(why, why_cap, "kimi.cold_offs_4k[%d][0]=%u != 0", l, loffs[0]);
                    for (int ci = 0; ci < n_cold; ci++) {
                        if (loffs[ci + 1] <= loffs[ci] ||
                            (uint64_t)(loffs[ci + 1] - loffs[ci]) * 4096ULL > s->cold_bundle_stride)
                            return km_fail(why, why_cap,
                                           "invalid kimi.cold_offs_4k[%d][%d..%d]=[%u,%u]",
                                           l, ci, ci + 1, loffs[ci], loffs[ci + 1]);
                    }
                    want_ne0 = 1024ULL;
                    want_ne1 = (uint64_t)loffs[n_cold];
                }
                const gguf_tensor *cb = gguf_find_tensor(g, tname);
                if (!cb) return km_fail(why, why_cap, "missing required tensor '%s'", tname);
                uint64_t exp_elems = 2ULL * exp_in * (uint64_t)s->n_ff_exp +
                                     (uint64_t)s->n_ff_exp * exp_in;
                bool valid_typed = !s->cold_rans &&
                                   s->cold_exp_type[l] != KIMI_EXP_DUAL_E8 &&
                                   (int)cb->type == (int)s->cold_exp_type[l] &&
                                   cb->n_dims == 2u &&
                                   cb->ne[0] == exp_elems &&
                                   cb->ne[1] == (uint64_t)n_cold &&
                                   km_tensor_bytes_checked(cb) == s->cold_bundle_stride * (uint64_t)n_cold;
                bool valid_words = cb->type == T_F32 &&
                                   cb->n_dims == 2u &&
                                   cb->ne[0] == want_ne0 &&
                                   cb->ne[1] == want_ne1;
                if (!valid_typed && !valid_words) {
                    return km_fail(why, why_cap,
                                   "tensor '%s' has shape [%llu,%llu] (%u-D, type=%d), expected typed [%llu,%d] (type=%d) or F32 words [%llu,%llu]",
                                   tname, (unsigned long long)cb->ne[0], (unsigned long long)cb->ne[1],
                                   cb->n_dims, (int)cb->type,
                                   (unsigned long long)exp_elems, n_cold, (int)s->cold_exp_type[l],
                                   (unsigned long long)want_ne0, (unsigned long long)want_ne1);
                }
                uint64_t abs_off = 0ULL;
                if (g->header_only) {
                    abs_off = cb->header_offset;
                } else {
                    bool found_part = false;
                    uint32_t nmap = gguf_map_count(g);
                    const uint8_t *p = (const uint8_t *)cb->data;
                    for (uint32_t pi = 0; pi < nmap; pi++) {
                        size_t psz = 0;
                        const uint8_t *pbase = (const uint8_t *)gguf_map_part(g, pi, &psz);
                        if (pbase && p >= pbase && p < pbase + psz) {
                            abs_off = (uint64_t)(p - pbase);
                            found_part = true;
                            break;
                        }
                    }
                    if (!found_part)
                        return km_fail(why, why_cap, "tensor '%s' lies outside GGUF mapped parts", tname);
                }
                if ((abs_off % 4096ULL) != 0ULL)
                    return km_fail(why, why_cap,
                                   "tensor '%s' file offset %" PRIu64 " is not 4096-byte aligned",
                                   tname, abs_off);
                s->routed_cold_bytes += km_tensor_bytes_checked(cb);
            }
        }
    }

    // Embedded Kimi-K3.1-Pro-DSpark speculative drafter
    s->n_dspark_layers = (int)gguf_get_u32(g, "kimi.dspark.layer_count", 0);
    if (s->n_dspark_layers > 0) {
        if (s->n_dspark_layers > KIMI_MAX_DSPARK_LAYERS)
            return km_fail(why, why_cap, "dspark.layer_count %d exceeds max %d",
                           s->n_dspark_layers, KIMI_MAX_DSPARK_LAYERS);
        s->dspark_block_size  = (int)gguf_get_u32(g, "kimi.dspark.block_size", 7);
        s->dspark_heads       = (int)gguf_get_u32(g, "kimi.dspark.head_count", 96);
        s->dspark_kv_heads    = (int)gguf_get_u32(g, "kimi.dspark.head_count_kv", 16);
        s->dspark_head_dim    = (int)gguf_get_u32(g, "kimi.dspark.head_dim", 64);
        s->dspark_ff          = (int)gguf_get_u32(g, "kimi.dspark.feed_forward_length", 14336);
        s->dspark_swa         = (int)gguf_get_u32(g, "kimi.dspark.sliding_window", 2048);
        s->dspark_markov_rank = (int)gguf_get_u32(g, "kimi.dspark.markov_rank", 512);
        s->dspark_mask_id     = (int)gguf_get_u32(g, "kimi.dspark.mask_token_id", s->n_vocab - 1);
        s->dspark_rope_theta  = gguf_get_f32(g, "kimi.dspark.rope_theta", 10000.0f);
        s->dspark_rms_eps     = gguf_get_f32(g, "kimi.dspark.rms_eps", 1e-5f);

        const gguf_kv *kv_aux = gguf_get(g, "kimi.dspark.aux_layers");
        if (!kv_aux || kv_aux->type != GGUF_T_ARR || kv_aux->arr_type != GGUF_T_U32 ||
            kv_aux->arr_n < 1 || kv_aux->arr_n > KIMI_MAX_DSPARK_AUX)
            return km_fail(why, why_cap, "missing or invalid kimi.dspark.aux_layers");
        s->n_dspark_aux = (int)kv_aux->arr_n;
        const uint32_t *aux_raw = (const uint32_t *)kv_aux->arr_raw;
        for (int a = 0; a < s->n_dspark_aux; a++) {
            if ((int)aux_raw[a] >= s->n_layers)
                return km_fail(why, why_cap, "dspark.aux_layers[%d]=%u >= n_layers=%d",
                               a, aux_raw[a], s->n_layers);
            s->dspark_aux_layers[a] = (int)aux_raw[a];
        }

        const gguf_tensor *dfc = km_require_tensor(g, "dspark.fc.weight", 2,
                                                   (uint64_t)(s->n_dspark_aux * s->n_embd),
                                                   (uint64_t)s->n_embd, 0, why, why_cap);
        const gguf_tensor *dhn = km_require_tensor(g, "dspark.hidden_norm.weight", 1,
                                                   (uint64_t)s->n_embd, 0, 0, why, why_cap);
        const gguf_tensor *dn  = km_require_tensor(g, "dspark.norm.weight", 1,
                                                   (uint64_t)s->n_embd, 0, 0, why, why_cap);
        const gguf_tensor *mw1 = km_require_tensor(g, "dspark.markov_w1.weight", 2,
                                                   (uint64_t)s->dspark_markov_rank,
                                                   (uint64_t)s->n_vocab, 0, why, why_cap);
        const gguf_tensor *mw2 = km_require_tensor(g, "dspark.markov_w2.weight", 2,
                                                   (uint64_t)s->dspark_markov_rank,
                                                   (uint64_t)s->n_vocab, 0, why, why_cap);
        if (!dfc || !dhn || !dn || !mw1 || !mw2) return -1;
        uint64_t db = km_tensor_bytes_checked(dfc) + km_tensor_bytes_checked(dhn) +
                      km_tensor_bytes_checked(dn) + km_tensor_bytes_checked(mw1) +
                      km_tensor_bytes_checked(mw2);
        s->n_dsp_pack = 0;
        s->dsp_pack_bytes[s->n_dsp_pack++] = km_tensor_bytes_checked(dfc);
        s->dsp_pack_bytes[s->n_dsp_pack++] = km_tensor_bytes_checked(mw2);

        const gguf_tensor *cpw = gguf_find_tensor(g, "dspark.conf_proj.weight");
        const gguf_tensor *cpb = gguf_find_tensor(g, "dspark.conf_proj.bias");
        if (cpw && cpb) {
            s->dspark_has_conf = true;
            uint64_t cpw_b = km_tensor_bytes_checked(cpw);
            db += cpw_b + km_tensor_bytes_checked(cpb);
            s->dsp_pack_bytes[s->n_dsp_pack++] = cpw_b;
        }

        uint64_t dq_dim  = (uint64_t)s->dspark_heads * (uint64_t)s->dspark_head_dim;
        uint64_t dkv_dim = (uint64_t)s->dspark_kv_heads * (uint64_t)s->dspark_head_dim;
        for (int dl = 0; dl < s->n_dspark_layers; dl++) {
            snprintf(tname, sizeof(tname), "dspark.blk.%d.attn_norm.weight", dl);
            const gguf_tensor *dan = km_require_tensor(g, tname, 1, (uint64_t)s->n_embd, 0, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "dspark.blk.%d.attn_q.weight", dl);
            const gguf_tensor *daq = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, dq_dim, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "dspark.blk.%d.attn_k.weight", dl);
            const gguf_tensor *dak = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, dkv_dim, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "dspark.blk.%d.attn_v.weight", dl);
            const gguf_tensor *dav = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, dkv_dim, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "dspark.blk.%d.attn_q_norm.weight", dl);
            const gguf_tensor *daqn = km_require_tensor(g, tname, 1, (uint64_t)s->dspark_head_dim, 0, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "dspark.blk.%d.attn_k_norm.weight", dl);
            const gguf_tensor *dakn = km_require_tensor(g, tname, 1, (uint64_t)s->dspark_head_dim, 0, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "dspark.blk.%d.attn_output.weight", dl);
            const gguf_tensor *dao = km_require_tensor(g, tname, 2, dq_dim, (uint64_t)s->n_embd, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "dspark.blk.%d.ffn_norm.weight", dl);
            const gguf_tensor *dfn = km_require_tensor(g, tname, 1, (uint64_t)s->n_embd, 0, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "dspark.blk.%d.ffn_gate.weight", dl);
            const gguf_tensor *dfg = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, (uint64_t)s->dspark_ff, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "dspark.blk.%d.ffn_up.weight", dl);
            const gguf_tensor *dfu = km_require_tensor(g, tname, 2, (uint64_t)s->n_embd, (uint64_t)s->dspark_ff, 0, why, why_cap);
            snprintf(tname, sizeof(tname), "dspark.blk.%d.ffn_down.weight", dl);
            const gguf_tensor *dfd = km_require_tensor(g, tname, 2, (uint64_t)s->dspark_ff, (uint64_t)s->n_embd, 0, why, why_cap);
            if (!dan || !daq || !dak || !dav || !daqn || !dakn || !dao ||
                !dfn || !dfg || !dfu || !dfd)
                return -1;
            s->dsp_pack_bytes[s->n_dsp_pack++] = km_tensor_bytes_checked(daq);
            s->dsp_pack_bytes[s->n_dsp_pack++] = km_tensor_bytes_checked(dak);
            s->dsp_pack_bytes[s->n_dsp_pack++] = km_tensor_bytes_checked(dav);
            s->dsp_pack_bytes[s->n_dsp_pack++] = km_tensor_bytes_checked(dao);
            s->dsp_pack_bytes[s->n_dsp_pack++] = km_tensor_bytes_checked(dfg);
            s->dsp_pack_bytes[s->n_dsp_pack++] = km_tensor_bytes_checked(dfu);
            s->dsp_pack_bytes[s->n_dsp_pack++] = km_tensor_bytes_checked(dfd);
            db += km_tensor_bytes_checked(dan) + km_tensor_bytes_checked(daq) +
                  km_tensor_bytes_checked(dak) + km_tensor_bytes_checked(dav) +
                  km_tensor_bytes_checked(daqn) + km_tensor_bytes_checked(dakn) +
                  km_tensor_bytes_checked(dao) + km_tensor_bytes_checked(dfn) +
                  km_tensor_bytes_checked(dfg) + km_tensor_bytes_checked(dfu) +
                  km_tensor_bytes_checked(dfd);
        }
        s->dspark_bytes = charge_dspark ? db : 0ULL;
    }

    s->total_weight_bytes = s->spine_bytes + s->dspark_bytes +
                            s->routed_hot_bytes + s->routed_cold_bytes;
    return 0;
}

int kimi_validate_load(gguf_file *g, kimi_shape *s, const model_params *mp,
                       int n_ctx, int slots, char *why, size_t why_cap) {
    int hot_ov = (mp && mp->hot_experts_given) ? mp->hot_experts : -1;
    bool dspark_on = !(mp && mp->no_mtp);
    if (kimi_validate_gguf_header(g, s, hot_ov, dspark_on, why, why_cap) != 0)
        return -1;
    if (n_ctx < 16 || slots < 1)
        return km_fail(why, why_cap, "invalid n_ctx=%d or slots=%d", n_ctx, slots);
    return 0;
}

static bool km_ov_replace_1(gguf_file *base_g, gguf_file *ov_g, const char *tname,
                            uint64_t *spine_io, uint64_t *slot_io,
                            char *why, size_t why_cap) {
    const gguf_tensor *ot = gguf_find_tensor(ov_g, tname);
    if (!ot) return true;
    const gguf_tensor *bt = gguf_find_tensor(base_g, tname);
    if (!bt) return true;
    if (ot->n_dims != bt->n_dims ||
        ot->ne[0] != bt->ne[0] ||
        (ot->n_dims >= 2 && ot->ne[1] != bt->ne[1]) ||
        (ot->n_dims >= 3 && ot->ne[2] != bt->ne[2])) {
        km_fail(why, why_cap, "spine-override tensor '%s' shape mismatch ([%llu,%llu] vs [%llu,%llu])",
                tname, (unsigned long long)ot->ne[0], (unsigned long long)ot->ne[1],
                (unsigned long long)bt->ne[0], (unsigned long long)bt->ne[1]);
        return false;
    }
    if ((bt->n_dims == 1 || slot_io == NULL) && ot->type != bt->type) {
        const char *got_nm  = ggml_type_name(ot->type);
        const char *want_nm = ggml_type_name(bt->type);
        km_fail(why, why_cap, "spine-override %s tensor '%s' has type '%s', expected '%s'",
                bt->n_dims == 1 ? "1D" : "fixed-dtype",
                tname, got_nm ? got_nm : "unknown", want_nm ? want_nm : "f32");
        return false;
    }
    uint64_t ob = km_tensor_bytes_checked(ot);
    uint64_t bb = (slot_io && *slot_io > 0ULL) ? *slot_io : km_tensor_bytes_checked(bt);
    if (ob == 0ULL) {
        km_fail(why, why_cap, "spine-override tensor '%s' has invalid byte size", tname);
        return false;
    }
    if (*spine_io >= bb) *spine_io = (*spine_io - bb) + ob;
    else *spine_io = ob;
    if (slot_io) *slot_io = ob;
    return true;
}

int kimi_apply_spine_override_ledger(gguf_file *base_g, gguf_file *ov_g,
                                     kimi_shape *s, char *why, size_t why_cap) {
    if (!base_g || !ov_g || !s) return 0;
    if (!km_ov_replace_1(base_g, ov_g, "token_embd.weight", &s->spine_bytes, &s->tok_embd_bytes, why, why_cap) ||
        !km_ov_replace_1(base_g, ov_g, "output_norm.weight", &s->spine_bytes, NULL, why, why_cap) ||
        !km_ov_replace_1(base_g, ov_g, "output.weight", &s->spine_bytes, &s->out_pack_bytes, why, why_cap))
        return -1;
    if (s->attn_res_block_size > 0) {
        const gguf_tensor *orp = gguf_find_tensor(ov_g, "output_attn_res_proj.weight");
        if (orp && orp->type != T_F32 && orp->type != T_BF16 && orp->type != T_F16)
            return km_fail(why, why_cap, "spine-override 'output_attn_res_proj.weight' must be F32, BF16, or F16");
        if (!km_ov_replace_1(base_g, ov_g, "output_attn_res_norm.weight", &s->spine_bytes, NULL, why, why_cap) ||
            !km_ov_replace_1(base_g, ov_g, "output_attn_res_proj.weight", &s->spine_bytes, &s->out_res_proj_bytes, why, why_cap))
            return -1;
    }

    char tname[128], unm[128], vnm[128];
    for (int l = 0; l < s->n_layers; l++) {
        snprintf(tname, sizeof(tname), "blk.%d.attn_norm.weight", l);
        if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, NULL, why, why_cap)) return -1;
        snprintf(tname, sizeof(tname), "blk.%d.ffn_norm.weight", l);
        if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, NULL, why, why_cap)) return -1;
        if (s->attn_res_block_size > 0) {
            snprintf(tname, sizeof(tname), "blk.%d.attn_res_norm.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, NULL, why, why_cap)) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.attn_res_proj.weight", l);
            const gguf_tensor *arp = gguf_find_tensor(ov_g, tname);
            if (arp && arp->type != T_F32 && arp->type != T_BF16 && arp->type != T_F16)
                return km_fail(why, why_cap, "spine-override '%s' must be F32, BF16, or F16", tname);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->attn_res_proj_bytes[l], why, why_cap)) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.ffn_res_norm.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, NULL, why, why_cap)) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.ffn_res_proj.weight", l);
            const gguf_tensor *frp = gguf_find_tensor(ov_g, tname);
            if (frp && frp->type != T_F32 && frp->type != T_BF16 && frp->type != T_F16)
                return km_fail(why, why_cap, "spine-override '%s' must be F32, BF16, or F16", tname);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->ffn_res_proj_bytes[l], why, why_cap)) return -1;
        }

        if (s->block_mixer[l] == 'K') {
            const char *ks[8] = { "kda_q.weight", "kda_k.weight", "kda_v.weight", "kda_fa.weight",
                                  "kda_fb.weight", "kda_b.weight", "kda_g.weight", "kda_o.weight" };
            for (int ki = 0; ki < 8; ki++) {
                snprintf(tname, sizeof(tname), "blk.%d.%s", l, ks[ki]);
                if (gguf_find_tensor(ov_g, tname)) {
                    int ai_clr = (ki == 0) ? 0 : (ki == 1) ? 1 : (ki == 6) ? 2 : -1;
                    if (ai_clr >= 0 && s->asvd_v_bytes[l][ai_clr] > 0ULL) {
                        if (s->spine_bytes >= s->asvd_v_bytes[l][ai_clr])
                            s->spine_bytes -= s->asvd_v_bytes[l][ai_clr];
                        s->asvd_v_bytes[l][ai_clr] = 0ULL;
                    }
                }
                if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_c_mix_bytes[l][ki], why, why_cap))
                    return -1;
            }
            const char *k1d[5] = { "kda_q_conv.weight", "kda_k_conv.weight", "kda_v_conv.weight",
                                   "kda_dt_bias.weight", "kda_a_log.weight" };
            for (int ki = 0; ki < 5; ki++) {
                snprintf(tname, sizeof(tname), "blk.%d.%s", l, k1d[ki]);
                if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, NULL, why, why_cap)) return -1;
            }
            snprintf(tname, sizeof(tname), "blk.%d.kda_o_norm.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, NULL, why, why_cap)) return -1;

            // Optional Head-Wise ASVD factor pairs replacing kda_{q,k,g}.weight
            const char *asvd_stem[3] = { "kda_q", "kda_k", "kda_g" };
            const int   asvd_slot[3] = { 0, 1, 6 };
            for (int ai = 0; ai < 3; ai++) {
                snprintf(unm, sizeof(unm), "blk.%d.%s_asvd_u.weight", l, asvd_stem[ai]);
                snprintf(vnm, sizeof(vnm), "blk.%d.%s_asvd_v.weight", l, asvd_stem[ai]);
                const gguf_tensor *tu = gguf_find_tensor(ov_g, unm);
                const gguf_tensor *tv = gguf_find_tensor(ov_g, vnm);
                if (tu || tv) {
                    if (!tu || !tv || tu->n_dims != 2 || tv->n_dims != 2) {
                        return km_fail(why, why_cap, "incomplete or non-2D ASVD pair '%s' / '%s'", unm, vnm);
                    }
                    uint64_t r = tv->ne[0];
                    if (r < 1ULL || r > (uint64_t)s->kda_head_dim || r > 256ULL ||
                        tu->ne[0] != (uint64_t)s->n_embd ||
                        tu->ne[1] != (uint64_t)s->kda_heads * r ||
                        tv->ne[1] != (uint64_t)(s->kda_heads * s->kda_head_dim)) {
                        return km_fail(why, why_cap, "invalid ASVD shapes on '%s' ([%llu,%llu]) / '%s' ([%llu,%llu])",
                                       unm, (unsigned long long)tu->ne[0], (unsigned long long)tu->ne[1],
                                       vnm, (unsigned long long)tv->ne[0], (unsigned long long)tv->ne[1]);
                    }
                    uint64_t ub = km_tensor_bytes_checked(tu);
                    uint64_t vb = km_tensor_bytes_checked(tv);
                    uint64_t old_b = s->tier_c_mix_bytes[l][asvd_slot[ai]] + s->asvd_v_bytes[l][ai];
                    if (ub == 0ULL || vb == 0ULL)
                        return km_fail(why, why_cap, "invalid ASVD byte size on '%s'", unm);
                    if (s->spine_bytes >= old_b) s->spine_bytes = (s->spine_bytes - old_b) + ub + vb;
                    else s->spine_bytes += ub + vb;
                    s->tier_c_mix_bytes[l][asvd_slot[ai]] = ub;
                    s->asvd_v_bytes[l][ai] = vb;
                }
            }
        } else {
            snprintf(tname, sizeof(tname), "blk.%d.attn_q_a.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_c_mix_bytes[l][0], why, why_cap)) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.attn_kv_a.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_c_mix_bytes[l][1], why, why_cap)) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.attn_q_b.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_c_mix_bytes[l][2], why, why_cap)) return -1;
            if (s->mla_use_output_gate) {
                snprintf(tname, sizeof(tname), "blk.%d.attn_g.weight", l);
                if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_c_mix_bytes[l][3], why, why_cap)) return -1;
            }
            snprintf(tname, sizeof(tname), "blk.%d.attn_output.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_c_mix_bytes[l][4], why, why_cap)) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.attn_kv_b.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->attn_kv_b_bytes[l], why, why_cap)) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.attn_q_a_norm.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, NULL, why, why_cap)) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.attn_kv_a_norm.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, NULL, why, why_cap)) return -1;
            if (s->idx_heads > 0) {
                snprintf(tname, sizeof(tname), "blk.%d.idx_wq_b.weight", l);
                if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_c_mix_bytes[l][5], why, why_cap)) return -1;
                snprintf(tname, sizeof(tname), "blk.%d.idx_wk.weight", l);
                if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_c_mix_bytes[l][6], why, why_cap)) return -1;
                snprintf(tname, sizeof(tname), "blk.%d.idx_k_norm.weight", l);
                if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, NULL, why, why_cap)) return -1;
                snprintf(tname, sizeof(tname), "blk.%d.idx_k_norm.bias", l);
                if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, NULL, why, why_cap)) return -1;
                snprintf(tname, sizeof(tname), "blk.%d.idx_weights.weight", l);
                if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_c_mix_bytes[l][7], why, why_cap)) return -1;
            }
        }

        if (s->block_ffn[l] == 'D') {
            snprintf(tname, sizeof(tname), "blk.%d.ffn_gate.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_b_ffn_bytes[l][0], why, why_cap)) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.ffn_up.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_b_ffn_bytes[l][1], why, why_cap)) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.ffn_down.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_b_ffn_bytes[l][2], why, why_cap)) return -1;
        } else {
            snprintf(tname, sizeof(tname), "blk.%d.ffn_gate_inp.weight", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_a_spine_bytes[l][0], why, why_cap)) return -1;
            snprintf(tname, sizeof(tname), "blk.%d.exp_probs_b.bias", l);
            if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, NULL, why, why_cap)) return -1;
            if (s->moe_latent > 0) {
                snprintf(tname, sizeof(tname), "blk.%d.ffn_latent_down.weight", l);
                if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_a_spine_bytes[l][1], why, why_cap)) return -1;
                snprintf(tname, sizeof(tname), "blk.%d.ffn_latent_up.weight", l);
                if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, &s->tier_a_spine_bytes[l][2], why, why_cap)) return -1;
                if (s->latent_use_norm) {
                    snprintf(tname, sizeof(tname), "blk.%d.ffn_latent_norm.weight", l);
                    if (!km_ov_replace_1(base_g, ov_g, tname, &s->spine_bytes, NULL, why, why_cap)) return -1;
                }
            }
            if (s->n_ff_shexp > 0) {
                char g_nm[128], u_nm[128], d_nm[128];
                snprintf(g_nm, sizeof(g_nm), "blk.%d.ffn_gate_shexp.weight", l);
                snprintf(u_nm, sizeof(u_nm), "blk.%d.ffn_up_shexp.weight", l);
                snprintf(d_nm, sizeof(d_nm), "blk.%d.ffn_down_shexp.weight", l);
                bool shexp_overridden = gguf_find_tensor(ov_g, g_nm) ||
                                        gguf_find_tensor(ov_g, u_nm) ||
                                        gguf_find_tensor(ov_g, d_nm);
                if (!km_ov_replace_1(base_g, ov_g, g_nm, &s->spine_bytes, &s->tier_b_ffn_bytes[l][0], why, why_cap)) return -1;
                if (!km_ov_replace_1(base_g, ov_g, u_nm, &s->spine_bytes, &s->tier_b_ffn_bytes[l][1], why, why_cap)) return -1;
                if (!km_ov_replace_1(base_g, ov_g, d_nm, &s->spine_bytes, &s->tier_b_ffn_bytes[l][2], why, why_cap)) return -1;

                // Optional SVDP contextual sparsity predictors (shexp_svdp_{u,v,thr}) + optional channel-major down
                snprintf(unm, sizeof(unm), "blk.%d.shexp_svdp_u.weight", l);
                snprintf(vnm, sizeof(vnm), "blk.%d.shexp_svdp_v.weight", l);
                snprintf(tname, sizeof(tname), "blk.%d.shexp_svdp_thr.weight", l);
                const gguf_tensor *su = gguf_find_tensor(ov_g, unm);
                const gguf_tensor *sv = gguf_find_tensor(ov_g, vnm);
                const gguf_tensor *st = gguf_find_tensor(ov_g, tname);
                char col_nm[128];
                snprintf(col_nm, sizeof(col_nm), "blk.%d.ffn_down_shexp_col.weight", l);
                const gguf_tensor *scol = gguf_find_tensor(ov_g, col_nm);
                if ((shexp_overridden || su || sv || st || scol) && s->svdp_bytes[l] > 0ULL) {
                    if (s->spine_bytes >= s->svdp_bytes[l]) s->spine_bytes -= s->svdp_bytes[l];
                    s->svdp_bytes[l] = 0ULL;
                }
                if (su || sv || st || scol) {
                    uint64_t sub_b = su ? km_tensor_bytes_checked(su) : 0ULL;
                    uint64_t svb_b = sv ? km_tensor_bytes_checked(sv) : 0ULL;
                    uint64_t stb_b = st ? km_tensor_bytes_checked(st) : 0ULL;
                    if (!su || !sv || !st || sub_b == 0ULL || svb_b == 0ULL || stb_b == 0ULL ||
                        su->n_dims != 2 || sv->n_dims != 2 || st->n_dims != 1 ||
                        st->type != T_F32 || su->ne[0] != (uint64_t)s->n_embd ||
                        su->ne[1] < 1ULL || su->ne[1] != sv->ne[0] ||
                        sv->ne[1] != (uint64_t)s->n_ff_shexp || st->ne[0] != (uint64_t)s->n_ff_shexp) {
                        return km_fail(why, why_cap, "invalid SVDP predictor tensors at layer %d", l);
                    }
                    uint64_t scol_b = 0ULL;
                    if (scol) {
                        scol_b = km_tensor_bytes_checked(scol);
                        if (scol_b == 0ULL || scol->n_dims != 2 ||
                            scol->ne[0] != (uint64_t)s->n_embd ||
                            scol->ne[1] != (uint64_t)s->n_ff_shexp) {
                            return km_fail(why, why_cap, "invalid '%s' shape/type at layer %d", col_nm, l);
                        }
                    }
                    s->svdp_bytes[l] = sub_b + svb_b + stb_b + scol_b;
                    s->spine_bytes += s->svdp_bytes[l];
                }
            }
        }
    }

    if (s->n_dspark_layers > 0 && s->dspark_bytes > 0ULL) {
        if (!km_ov_replace_1(base_g, ov_g, "dspark.norm.weight", &s->dspark_bytes, NULL, why, why_cap))
            return -1;
        uint64_t *conf_slot = (s->dspark_has_conf && s->n_dsp_pack >= 3) ? &s->dsp_pack_bytes[2] : NULL;
        if (!km_ov_replace_1(base_g, ov_g, "dspark.conf_proj.weight", &s->dspark_bytes, conf_slot, why, why_cap) ||
            !km_ov_replace_1(base_g, ov_g, "dspark.conf_proj.bias",   &s->dspark_bytes, NULL,      why, why_cap))
            return -1;
    }

    s->max_2d_spine_bytes = s->out_pack_bytes;
    for (int l = 0; l < s->n_layers; l++) {
        for (int i = 0; i < 3; i++) {
            if (s->tier_a_spine_bytes[l][i] > s->max_2d_spine_bytes)
                s->max_2d_spine_bytes = s->tier_a_spine_bytes[l][i];
            if (s->tier_b_ffn_bytes[l][i] > s->max_2d_spine_bytes)
                s->max_2d_spine_bytes = s->tier_b_ffn_bytes[l][i];
        }
        for (int i = 0; i < 8; i++) {
            if (s->tier_c_mix_bytes[l][i] > s->max_2d_spine_bytes)
                s->max_2d_spine_bytes = s->tier_c_mix_bytes[l][i];
        }
    }
    s->total_weight_bytes = s->spine_bytes + s->dspark_bytes +
                            s->routed_hot_bytes + s->routed_cold_bytes;
    return 0;
}

static int km_max_runtime_dim(const kimi_shape *s, bool dspark_active) {
    int max_dim = s->n_embd;
    if (s->n_ff_dense > max_dim) max_dim = s->n_ff_dense;
    if (s->kda_heads * s->kda_head_dim > max_dim) max_dim = s->kda_heads * s->kda_head_dim;
    if (s->n_head * (s->qk_nope_dim + s->v_head_dim) > max_dim)
        max_dim = s->n_head * (s->qk_nope_dim + s->v_head_dim);
    if (2 * s->n_ff_exp > max_dim) max_dim = 2 * s->n_ff_exp;
    if (s->n_ff_shexp > max_dim) max_dim = s->n_ff_shexp;
    if (s->n_expert > max_dim) max_dim = s->n_expert;
    if (s->idx_heads * s->idx_dim > max_dim) max_dim = s->idx_heads * s->idx_dim;
    if (dspark_active && s->dspark_ff > max_dim) max_dim = s->dspark_ff;
    if (dspark_active && s->n_dspark_aux * s->n_embd > max_dim)
        max_dim = s->n_dspark_aux * s->n_embd;
    return max_dim;
}

static bool km_sim_try_pack(uint64_t *cur_io, uint64_t cap, uint64_t nbytes,
                            uint64_t *bucket_io) {
    if (nbytes == 0ULL) return true;
    uint64_t off = (*cur_io + 255ULL) & ~255ULL;
    if (off > cap || nbytes > cap - off) return false;
    *cur_io = off + nbytes;
    if (bucket_io) *bucket_io += nbytes;
    return true;
}

static void km_sim_pack_horizontal(const kimi_shape *s, bool dspark_active, uint64_t cap,
                                   uint64_t *cur_out, uint64_t *spine_out,
                                   uint64_t *dspark_out, uint64_t *hot_out,
                                   int *moe_layers_out) {
    uint64_t cur = 0ULL, sp = 0ULL, dsp = 0ULL, hot = 0ULL;
    (void)km_sim_try_pack(&cur, cap, s->out_pack_bytes, &sp);

    if (dspark_active) {
        for (int i = 0; i < s->n_dsp_pack; i++)
            (void)km_sim_try_pack(&cur, cap, s->dsp_pack_bytes[i], &dsp);
    }

    // Tier A: LatentMoE router + down/up projections + active hot experts
    for (int l = 0; l < s->n_layers; l++) {
        if (s->block_ffn[l] != 'M') continue;
        (void)km_sim_try_pack(&cur, cap, s->tier_a_spine_bytes[l][0], &sp);
        if (s->moe_latent > 0) {
            (void)km_sim_try_pack(&cur, cap, s->tier_a_spine_bytes[l][1], &sp);
            (void)km_sim_try_pack(&cur, cap, s->tier_a_spine_bytes[l][2], &sp);
        }
        if (s->eff_hot[l] > 0 && s->tier_a_hot_bytes[l][0] > 0ULL) {
            (void)km_sim_try_pack(&cur, cap, s->tier_a_hot_bytes[l][0], &hot);
            (void)km_sim_try_pack(&cur, cap, s->tier_a_hot_bytes[l][1], &hot);
        }
    }

    // Tier B: Dense Layer 0 FFN & Shared Experts across layers (matching short-circuit &&)
    int moe_cnt = 0;
    for (int l = 0; l < s->n_layers; l++) {
        bool ffn_ok = true;
        if (s->block_ffn[l] == 'D' || s->n_ff_shexp > 0) {
            ffn_ok = km_sim_try_pack(&cur, cap, s->tier_b_ffn_bytes[l][0], &sp) &&
                     km_sim_try_pack(&cur, cap, s->tier_b_ffn_bytes[l][1], &sp) &&
                     km_sim_try_pack(&cur, cap, s->tier_b_ffn_bytes[l][2], &sp);
        }
        if (ffn_ok) moe_cnt++;
    }

    // Tier C: KDA & Gated DSA projection matrices
    for (int l = 0; l < s->n_layers; l++) {
        for (int mi = 0; mi < 8; mi++)
            (void)km_sim_try_pack(&cur, cap, s->tier_c_mix_bytes[l][mi], &sp);
    }

    if (cur_out)        *cur_out        = cur;
    if (spine_out)      *spine_out      = sp;
    if (dspark_out)     *dspark_out     = dsp;
    if (hot_out)        *hot_out        = hot;
    if (moe_layers_out) *moe_layers_out = moe_cnt;
}

bool kimi_plan_vram_horizontal(const kimi_shape *s, bool dspark_on, uint64_t free_b,
                               uint64_t *base_reserve_out, uint64_t *dev_spine_stage_out,
                               uint64_t *arena_bytes_out, uint64_t *vram_spine_out,
                               uint64_t *vram_dspark_out, uint64_t *vram_hot_out,
                               int *moe_vram_layers_out) {
    if (base_reserve_out)    *base_reserve_out    = 0ULL;
    if (dev_spine_stage_out) *dev_spine_stage_out = 0ULL;
    if (arena_bytes_out)     *arena_bytes_out     = 0ULL;
    if (vram_spine_out)      *vram_spine_out      = 0ULL;
    if (vram_dspark_out)     *vram_dspark_out     = 0ULL;
    if (vram_hot_out)        *vram_hot_out        = 0ULL;
    if (moe_vram_layers_out) *moe_vram_layers_out = 0;
    if (!s) return false;

    bool dsp_act = dspark_on && s->n_dspark_layers > 0;
    int max_dim = km_max_runtime_dim(s, dsp_act);
    int exp_in_alloc = s->moe_latent > 0 ? s->moe_latent : s->n_embd;
    if (exp_in_alloc < 64) exp_in_alloc = 64;

    uint64_t zgath_cap = 2048ULL;
    uint64_t pair_cap  = (free_b >= 4ULL * 1024ULL * 1024ULL * 1024ULL) ? 8192ULL : 2048ULL;
    uint64_t scr_vec   = 16ULL * (uint64_t)max_dim * 4ULL;
    uint64_t blk_b     = 16ULL * (uint64_t)(s->n_attn_res_blocks + 2) * (uint64_t)s->n_embd * 4ULL;
    uint64_t pairs_b   = pair_cap * (uint64_t)exp_in_alloc * 4ULL;
    uint64_t zgath_b   = zgath_cap * (uint64_t)exp_in_alloc * 4ULL;
    uint64_t shexp_b   = 16ULL * (uint64_t)(2 * s->n_ff_shexp + 2 * s->n_embd + 64) * 4ULL;
    uint64_t stage_b   = s->cold_bundle_stride > 0ULL ? s->cold_bundle_stride : 4096ULL;
    if (s->max_hot_stage_bytes > stage_b) stage_b = s->max_hot_stage_bytes;

    uint64_t base_reserve = 6ULL * scr_vec + blk_b + pairs_b + 2ULL * zgath_b + shexp_b +
                            16ULL * (uint64_t)s->n_vocab * 4ULL +
                            (s->cold_rans ? 4ULL : 2ULL) * stage_b +
                            384ULL * 1024ULL * 1024ULL;
    if (base_reserve_out) *base_reserve_out = base_reserve;
    if (free_b <= base_reserve) return false;

    uint64_t max_2d = (free_b >= 2ULL * 1024ULL * 1024ULL * 1024ULL) ? s->max_2d_spine_bytes : 0ULL;
    uint64_t stage_2d = 0ULL;
    if (max_2d > 0ULL) {
        uint64_t probe_cur = 0ULL;
        uint64_t probe_cap = free_b - base_reserve;
        km_sim_pack_horizontal(s, dsp_act, probe_cap, &probe_cur, NULL, NULL, NULL, NULL);
        uint64_t aligned_2d = (max_2d + 4095ULL) & ~4095ULL;
        if (probe_cur + max_2d > probe_cap && free_b > base_reserve + aligned_2d)
            stage_2d = aligned_2d;
    }
    if (dev_spine_stage_out) *dev_spine_stage_out = stage_2d;

    uint64_t reserve = base_reserve + stage_2d;
    if (free_b <= reserve) return false;

    uint64_t spine_cap = free_b - reserve;
    uint64_t dry_cur = 0ULL, v_sp = 0ULL, v_dsp = 0ULL, v_hot = 0ULL;
    int moe_cnt = 0;
    km_sim_pack_horizontal(s, dsp_act, spine_cap, &dry_cur, &v_sp, &v_dsp, &v_hot, &moe_cnt);
    uint64_t arena_b = (dry_cur + 255ULL) & ~255ULL;
    if (arena_b == 0ULL) return false;

    if (arena_bytes_out)     *arena_bytes_out     = arena_b;
    if (vram_spine_out)      *vram_spine_out      = v_sp;
    if (vram_dspark_out)     *vram_dspark_out     = v_dsp;
    if (vram_hot_out)        *vram_hot_out        = v_hot;
    if (moe_vram_layers_out) *moe_vram_layers_out = moe_cnt;
    return true;
}

void kimi_compute_fit_plan(const kimi_shape *s, int n_ctx, int n_batch,
                           int n_threads, int slots, bool dspark_on, bool use_gpu,
                           uint64_t vram_budget, uint64_t ram_budget,
                           kimi_fit_plan *p) {
    memset(p, 0, sizeof(*p));
    if (!s) return;
    if (n_ctx <= 0) n_ctx = 8192;
    if (n_ctx > s->n_ctx_train) n_ctx = s->n_ctx_train;
    if (n_batch <= 0) n_batch = 2048;
    if (n_batch > n_ctx) n_batch = n_ctx;
    if (n_threads <= 0) n_threads = plat_default_thread_count();
    if (n_threads < 1) n_threads = 1;
    if (slots <= 0) slots = 1;

    p->n_ctx      = n_ctx;
    p->n_batch    = n_batch;
    p->n_threads  = n_threads;
    p->slots      = slots;
    p->use_gpu    = use_gpu;
    p->dspark_on  = dspark_on && s->n_dspark_layers > 0;

    // Absorbed NoPE MLA caches [kv_c(512) | k_pe(64)] in FP16 (2 B/val) + idx_k(128) in FP16
    uint64_t mla_row = (uint64_t)(s->kv_lora_rank + s->qk_rope_dim) * 2ULL;
    uint64_t idx_row = s->idx_heads > 0 ? (uint64_t)s->idx_dim * 2ULL : 0ULL;
    p->dsa_kv_row_bytes = mla_row + idx_row;

    uint64_t dsa_kv_device = (uint64_t)s->n_dsa_blocks * p->dsa_kv_row_bytes *
                             (uint64_t)n_ctx * (uint64_t)slots;
    uint64_t dsp_kv_host = 0ULL;
    if (p->dspark_on) {
        int swa_rows = s->dspark_swa + 32;
        if (swa_rows > n_ctx + 32) swa_rows = n_ctx + 32;
        dsp_kv_host = (uint64_t)s->n_dspark_layers * 2ULL *
                      (uint64_t)s->dspark_kv_heads * (uint64_t)s->dspark_head_dim *
                      4ULL * (uint64_t)swa_rows * (uint64_t)slots;
    }
    uint64_t dsa_kv_total = dsa_kv_device + dsp_kv_host;
    p->kv_flat_bytes = dsa_kv_total;

    // KDA recurrent FP32 state [kda_heads, kda_head_dim, kda_head_dim] + (conv_k - 1) ring
    uint64_t ck = (uint64_t)(s->kda_conv_k > 1 ? (s->kda_conv_k - 1) : 1);
    uint64_t kda_one_slot_layer = (uint64_t)s->kda_heads * (uint64_t)s->kda_head_dim *
                                  (uint64_t)s->kda_head_dim * 4ULL +
                                  3ULL * ck *
                                  (uint64_t)s->kda_heads * (uint64_t)s->kda_head_dim * 4ULL;
    uint64_t kda_replay_row_layer = (uint64_t)(4 * s->kda_heads * s->kda_head_dim + s->kda_heads) * 4ULL;
    uint64_t kda_active_all = (uint64_t)s->n_kda_blocks * kda_one_slot_layer * (uint64_t)slots;
    uint64_t kda_rollback_host = ((uint64_t)s->n_kda_blocks * kda_one_slot_layer *
                                  (uint64_t)(KIMI_SPEC_RING_SLOTS - 1) +
                                  (uint64_t)s->n_kda_blocks * kda_replay_row_layer *
                                  (uint64_t)KIMI_MAX_VERIFY_ROWS) * (uint64_t)slots;

    int hot_pl = 0;
    for (int l = 0; l < s->n_layers; l++) {
        if (s->block_ffn[l] == 'M') { hot_pl = (int)s->eff_hot[l]; break; }
    }
    p->hot_per_layer = hot_pl;

    bool gpu_placed = false;
    uint64_t eff_vram_cap = vram_budget;
    if (use_gpu) {
        uint64_t base_res = 0ULL, stage_2d = 0ULL, arena_b = 0ULL;
        uint64_t v_sp = 0ULL, v_dsp = 0ULL, v_hot = 0ULL;
        int moe_vram_cnt = 0;
        if (kimi_plan_vram_horizontal(s, p->dspark_on, eff_vram_cap,
                                      &base_res, &stage_2d, &arena_b,
                                      &v_sp, &v_dsp, &v_hot, &moe_vram_cnt)) {
            gpu_placed = true;
            uint64_t packed_sum  = v_sp + v_dsp + v_hot;
            uint64_t arena_pad   = arena_b > packed_sum ? (arena_b - packed_sum) : 0ULL;
            p->vram_dsa_kv       = 0ULL;
            p->vram_kda_rings    = 0ULL;
            p->vram_spine        = v_sp;
            p->vram_dspark       = v_dsp;
            p->vram_exps_hot     = v_hot;
            p->vram_scratch_dma  = base_res + stage_2d + arena_pad;
            p->vram_total        = p->vram_spine + p->vram_dspark +
                                   p->vram_exps_hot + p->vram_scratch_dma;
            p->vram_spine_layers = moe_vram_cnt;
            p->ddr5_spine_layers = s->n_layers - moe_vram_cnt;

            uint64_t host_sp  = s->spine_bytes > v_sp ? (s->spine_bytes - v_sp) : 0ULL;
            uint64_t tot_dsp  = p->dspark_on ? s->dspark_bytes : 0ULL;
            uint64_t host_dsp = tot_dsp > v_dsp ? (tot_dsp - v_dsp) : 0ULL;
            uint64_t host_hot = s->routed_hot_bytes > v_hot ? (s->routed_hot_bytes - v_hot) : 0ULL;
            p->ram_spine      = host_sp + host_dsp + host_hot + dsa_kv_total + kda_active_all;
        }
    }
    if (!gpu_placed) {
        p->use_gpu           = false;
        p->ram_spine         = s->spine_bytes + (p->dspark_on ? s->dspark_bytes : 0ULL) +
                               s->routed_hot_bytes + dsa_kv_total + kda_active_all;
        p->vram_spine_layers = 0;
        p->ddr5_spine_layers = s->n_layers;
    }

    // Exact persistent runtime host buffers + peak Layer-Major (N <= 2048) & Gated DSA unpack scratch
    int max_dim = km_max_runtime_dim(s, p->dspark_on);
    int max_batch = n_batch < 16 ? 16 : n_batch;
    int exp_in = s->moe_latent > 0 ? s->moe_latent : s->n_embd;
    int exp_in_alloc = exp_in < 64 ? 64 : exp_in;

    uint64_t persist_scr = kda_rollback_host +
        ((uint64_t)16 * (uint64_t)max_dim * 16ULL + (uint64_t)n_ctx * 16ULL + 65536ULL) * 4ULL +
        (uint64_t)kimi_chunk_work_floats(s) * 4ULL +
        256ULL * (uint64_t)exp_in_alloc * 4ULL +
        ((uint64_t)max_batch + 1ULL) * (uint64_t)s->n_vocab * 4ULL +
        (uint64_t)s->n_moe_blocks * (uint64_t)KIMI_MAX_EXPERTS * 4ULL;
    if (p->dspark_on) {
        int dsp_bcap = s->dspark_block_size > 0 ? s->dspark_block_size : 7;
        if (dsp_bcap > 15) dsp_bcap = 15;
        persist_scr += ((uint64_t)(max_batch + 1) * (uint64_t)s->n_dspark_aux * (uint64_t)s->n_embd +
                        (uint64_t)dsp_bcap * (uint64_t)s->n_vocab +
                        (uint64_t)s->n_embd +
                        (uint64_t)kimi_dspark_work_floats(s, dsp_bcap)) * 4ULL;
    }
    if (gpu_placed) {
        uint64_t pair_cap = (eff_vram_cap >= 4ULL * 1024ULL * 1024ULL * 1024ULL) ? 8192ULL : 2048ULL;
        persist_scr += (2ULL * 2048ULL + pair_cap) * (uint64_t)exp_in_alloc * 4ULL +
                       2ULL * 16ULL * (uint64_t)max_dim * 4ULL;
    }

    uint64_t kvtot = (uint64_t)(s->kv_lora_rank + s->qk_rope_dim);
    uint64_t max_sel = (s->idx_heads > 0 && s->idx_topk > 0 && n_ctx > s->idx_topk)
                     ? (uint64_t)s->idx_topk : (uint64_t)n_ctx;
    if (max_sel < 1ULL) max_sel = 1ULL;

    uint64_t micro_peak = (uint64_t)n_threads * 4ULL * 1024ULL * 1024ULL;
    if (s->n_dsa_blocks > 0) {
        uint64_t t_mic = (uint64_t)(n_batch < 16 ? (n_batch > 0 ? n_batch : 1) : 16);
        micro_peak += (t_mic * max_sel * kvtot + (max_sel + 16ULL)) * 4ULL +
                      (uint64_t)n_threads * ((t_mic + 2ULL) * (uint64_t)s->kv_lora_rank + max_sel) * 4ULL;
    }

    uint64_t lm_peak = 0ULL;
    if (n_batch > 16) {
        uint64_t N_lm = (uint64_t)(n_batch < 4096 ? n_batch : 4096);
        uint64_t max_blk = (uint64_t)(s->n_attn_res_blocks > 0 ? s->n_attn_res_blocks : 1);
        uint64_t kda_fl = N_lm * (uint64_t)(6 * s->kda_heads * s->kda_head_dim +
                                            s->kda_gate_rank + s->kda_heads + 64);
        uint64_t dsa_fl = N_lm * (uint64_t)(2 * s->q_lora_rank + (s->kv_lora_rank + s->qk_rope_dim) +
                                            s->kv_lora_rank +
                                            s->n_head * (s->qk_nope_dim + s->qk_rope_dim) +
                                            2 * s->n_head * s->v_head_dim +
                                            (s->idx_heads > 0
                                             ? (s->idx_heads * s->idx_dim + 2 * s->idx_dim + s->idx_heads)
                                             : 4) + 64);
        uint64_t ffn_w  = (uint64_t)(2 * s->n_ff_dense > (2 * s->n_ff_shexp + exp_in + s->n_expert)
                                     ? (2 * s->n_ff_dense)
                                     : (2 * s->n_ff_shexp + exp_in + s->n_expert));
        uint64_t ffn_fl = N_lm * (ffn_w + 64ULL);
        uint64_t mix_fl = kda_fl;
        if (dsa_fl > mix_fl) mix_fl = dsa_fl;
        if (ffn_fl > mix_fl) mix_fl = ffn_fl;
        if (mix_fl < 65536ULL) mix_fl = 65536ULL;

        uint64_t k_used = (uint64_t)(s->n_expert_used > 0 ? s->n_expert_used : 16);
        lm_peak = N_lm * (4ULL + max_blk) * (uint64_t)s->n_embd * 4ULL +
                  2ULL * N_lm * (uint64_t)exp_in * 4ULL +
                  mix_fl * 4ULL +
                  N_lm * (1ULL + 16ULL * (2ULL + 4ULL + 4ULL + 4ULL)) +
                  N_lm * k_used * (uint64_t)exp_in * 4ULL;

        uint64_t sub_moe = (uint64_t)n_threads * (uint64_t)VEC_DOT_MULTI_MAX *
                           (uint64_t)(s->n_ff_exp > 0 ? s->n_ff_exp : 3072) * 4ULL;
        uint64_t sub_dsa = 0ULL;
        if (s->n_dsa_blocks > 0) {
            uint64_t unp_b = (uint64_t)n_ctx *
                             (kvtot + (s->idx_heads > 0 ? (uint64_t)s->idx_dim : 0ULL)) * 4ULL +
                             N_lm * (max_sel + 1ULL) * 4ULL;
            uint64_t sel_t = (uint64_t)n_threads * ((uint64_t)n_ctx + 16ULL) * 4ULL;
            uint64_t hd_t  = (uint64_t)n_threads *
                             ((N_lm + 1ULL + (uint64_t)VEC_DOT_MULTI_MAX) * (uint64_t)s->kv_lora_rank +
                              max_sel) * 4ULL;
            sub_dsa = unp_b + (sel_t > hd_t ? sel_t : hd_t);
        }
        lm_peak += (sub_dsa > sub_moe ? sub_dsa : sub_moe);
    }

    const char *eapro = getenv("RUNNER_KIMI_APRO_TAU");
    double apro_v = (eapro && *eapro) ? strtod(eapro, NULL) : 0.0;
    uint64_t apro_worker_ovf = (s->cold_rans && apro_v > 0.0 && s->cold_bundle_stride > 0)
                             ? ((uint64_t)n_threads * s->cold_bundle_stride) : 0ULL;
    p->ram_worker_scratch = persist_scr + (lm_peak > micro_peak ? lm_peak : micro_peak) + apro_worker_ovf;

    // Match runtime 128-slot 4 KB-aligned O_DIRECT io_uring staging ring (+ rANS unpack ring + optional 8-slot SeqMoE lookahead)
    const char *eseq = getenv("RUNNER_KIMI_SEQMOE");
    const char *easy = getenv("RUNNER_KIMI_ASYNC_IO");
    bool seqmoe_on = (!eseq || !*eseq) ? true : (strcmp(eseq, "0") != 0);
    bool async_io  = (easy && *easy && strcmp(easy, "0") != 0);
    uint64_t ring_slots = 128ULL;
    uint64_t ring_mult  = s->cold_rans ? 2ULL : 1ULL;
    uint64_t base_uring = s->cold_bundle_stride > 0
                        ? (ring_mult * ring_slots * s->cold_bundle_stride)
                        : (64ULL * 1024ULL * 1024ULL);
    int rem_exp = s->n_moe_blocks > 0 ? (s->n_expert - hot_pl) : 0;
    bool can_seqmoe = (seqmoe_on && s->n_parts > 1 && !async_io &&
                       s->cold_bundle_stride > 0 && rem_exp > 0);
    uint64_t eff_ram_cap = (ram_budget != KIMI_RAM_BUDGET_UNKNOWN)
                         ? ram_budget
                         : (54ULL * 1024ULL * 1024ULL * 1024ULL);
    const char *elru = getenv("RUNNER_KIMI_LRU_EXPERTS");
    int tot_slots = 0;
    int lru_pl = 0;
    uint64_t seq_bytes = can_seqmoe ? (8ULL * s->cold_bundle_stride) : 0ULL;

    if (rem_exp > 0 && s->cold_bundle_stride > 0) {
        if (elru && *elru) {
            lru_pl = atoi(elru);
            if (lru_pl > rem_exp) lru_pl = rem_exp;
            if (lru_pl < 0) lru_pl = 0;
            tot_slots = lru_pl * s->n_moe_blocks;
            if (tot_slots <= 0) seq_bytes = 0ULL;
        } else {
            uint64_t fixed_with_seq = p->ram_spine + p->ram_worker_scratch + base_uring + seq_bytes;
            tot_slots = kimi_auto_lru_total_slots(eff_ram_cap, fixed_with_seq, s->n_moe_blocks,
                                                  s->cold_bundle_stride, rem_exp);
            if (tot_slots <= 0 && seq_bytes > 0ULL) {
                seq_bytes = 0ULL;
                uint64_t fixed_no_seq = p->ram_spine + p->ram_worker_scratch + base_uring;
                tot_slots = kimi_auto_lru_total_slots(eff_ram_cap, fixed_no_seq, s->n_moe_blocks,
                                                      s->cold_bundle_stride, rem_exp);
            }
            lru_pl = tot_slots / s->n_moe_blocks;
        }
        p->ddr5_lru_per_layer  = lru_pl;
        p->nvme_cold_per_layer = rem_exp - lru_pl;
        p->ram_exps_lru        = (uint64_t)tot_slots * s->cold_bundle_stride;
        uint64_t max_tot_rem   = (uint64_t)s->n_moe_blocks * (uint64_t)rem_exp;
        p->nvme_cold_bytes     = ((uint64_t)tot_slots >= max_tot_rem)
                               ? 0ULL
                               : (s->routed_cold_bytes * (max_tot_rem - (uint64_t)tot_slots) / max_tot_rem);
    } else {
        seq_bytes = 0ULL;
    }

    p->seqmoe_active     = (seq_bytes > 0ULL);
    p->ram_uring_staging = base_uring + seq_bytes;
    uint64_t fixed_ram = p->ram_spine + p->ram_worker_scratch + p->ram_uring_staging;
    p->ram_total = fixed_ram + p->ram_exps_lru;
}

static int      g_kimi_fit_test_ram_mode  = 0;
static uint64_t g_kimi_fit_test_ram_avail = 0ULL;
static uint64_t g_kimi_fit_test_ram_total = 0ULL;

void kimi_fit_test_set_ram_probes(int mode, uint64_t avail_b, uint64_t total_b) {
    g_kimi_fit_test_ram_mode  = mode;
    g_kimi_fit_test_ram_avail = avail_b;
    g_kimi_fit_test_ram_total = total_b;
}

int model_kimi_fit_print_to(gguf_file *g, const char *path, int n_ctx_want,
                            const model_params *mp, int slots, struct fj *w, FILE *txt_out) {
    if (!txt_out) txt_out = stdout;
    kimi_shape s;
    char why[512] = "";
    int hot_ov = (mp && mp->hot_experts_given) ? mp->hot_experts : -1;
    bool dspark_on = !(mp && mp->no_mtp);
    if (kimi_validate_gguf_header(g, &s, hot_ov, dspark_on, why, sizeof(why)) != 0) {
        if (w) {
            fj_refusal(w, "will_not_load", "invalid_kimi_gguf", why, 0, 0);
            return 1;
        }
        fprintf(stderr, "error: %s: %s\n", path, why);
        return 1;
    }
    // Apply optional companion Zone-1 spine sidecar ledger when RUNNER_KIMI_SPINE_OVERRIDE is set
    // (supports up to 4 semicolon-separated stacked sidecars applied left-to-right);
    // removed once `--spine-override` is exposed as a first-class CLI flag.
    const char *eso = getenv("RUNNER_KIMI_SPINE_OVERRIDE");
    if (eso && *eso) {
        const char *cur = eso;
        int n_ov = 0;
        while (*cur) {
            while (*cur == ';') cur++;
            if (!*cur) break;
            const char *end = cur;
            while (*end && *end != ';') end++;
            size_t plen = (size_t)(end - cur);
            if (n_ov >= 4 || plen == 0u || plen >= 4096u) {
                snprintf(why, sizeof(why), "spine override list exceeds 4 entries or path limit");
                if (w) {
                    fj_refusal(w, "will_not_load", "invalid_kimi_spine_override", why, 0, 0);
                    return 1;
                }
                fprintf(stderr, "error: %s: %s\n", eso, why);
                return 1;
            }
            char one_p[4096];
            memcpy(one_p, cur, plen);
            one_p[plen] = '\0';
            gguf_file ov_g;
            memset(&ov_g, 0, sizeof(ov_g));
            if (!gguf_open_header(&ov_g, one_p) ||
                kimi_apply_spine_override_ledger(g, &ov_g, &s, why, sizeof(why)) != 0) {
                gguf_close(&ov_g);
                if (!why[0]) snprintf(why, sizeof(why), "failed to open spine override '%.380s'", one_p);
                if (w) {
                    fj_refusal(w, "will_not_load", "invalid_kimi_spine_override", why, 0, 0);
                    return 1;
                }
                fprintf(stderr, "error: %s: %s\n", one_p, why);
                return 1;
            }
            gguf_close(&ov_g);
            n_ov++;
            cur = end;
        }
    }

    int n_ctx = n_ctx_want > 0 ? n_ctx_want : (mp && mp->n_ctx > 0 ? mp->n_ctx : 8192);
    if (n_ctx > s.n_ctx_train) n_ctx = s.n_ctx_train;
    int n_batch = (mp && mp->n_batch > 0) ? mp->n_batch : 2048;
    if (n_batch > n_ctx) n_batch = n_ctx;
    int n_threads = (mp && mp->n_threads > 0) ? mp->n_threads : plat_default_thread_count();
    if (n_threads < 1) n_threads = 1;
    if (slots <= 0) slots = 1;

    char gpu_name[256] = "";
    gpu_kimi *kprobe = (!mp || mp->gpu_mode != GPU_OFF) ? gpu_kimi_open() : NULL;
    bool has_gpu = (kprobe != NULL) && gpu_available(gpu_name, sizeof(gpu_name));
    if (kprobe) gpu_kimi_close(kprobe);
    size_t vram_free = 0, vram_tot = 0;
    if (has_gpu && !gpu_mem_info(&vram_free, &vram_tot)) {
        vram_free = 15ULL * 1024ULL * 1024ULL * 1024ULL;
        vram_tot  = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    }
    uint64_t ram_avail = (g_kimi_fit_test_ram_mode != 0)
                       ? g_kimi_fit_test_ram_avail : plat_ram_available_bytes();
    uint64_t ram_total = (g_kimi_fit_test_ram_mode != 0)
                       ? g_kimi_fit_test_ram_total : plat_ram_bytes();
    uint64_t vram_budget = (uint64_t)vram_free;
    // Match runtime RUNNER_KIMI_VRAM_MIB cap; removed once `--reserve vram` governs ARCH_KIMI directly.
    const char *evram = getenv("RUNNER_KIMI_VRAM_MIB");
    if (has_gpu && evram && *evram) {
        uint64_t cap_b = (uint64_t)strtoull(evram, NULL, 10) * 1024ULL * 1024ULL;
        if (cap_b < vram_budget) vram_budget = cap_b;
    }
    uint64_t ram_budget  = (g_kimi_fit_test_ram_mode == 2)
                         ? 0ULL
                         : (ram_avail > 0 ? ram_avail
                            : (ram_total > 0 ? (ram_total * 85ULL / 100ULL) : KIMI_RAM_BUDGET_UNKNOWN));
    bool ram_known       = (ram_budget != KIMI_RAM_BUDGET_UNKNOWN);
    bool avail_probe_ok  = (ram_avail > 0ULL) || (g_kimi_fit_test_ram_mode == 2);

    kimi_fit_plan plan;
    kimi_compute_fit_plan(&s, n_ctx, n_batch, n_threads, slots, dspark_on, has_gpu,
                          vram_budget, ram_budget, &plan);

    // 3-tier fit: fits in 3-tier mode whenever active VRAM + DDR5 working set fits
    // (cold routed experts stream explicitly via 4K-aligned O_DIRECT io_uring).
    // Use plan.use_gpu (actual horizontal placement outcome, not raw has_gpu probe)
    // so an insufficient VRAM budget (e.g. RUNNER_KIMI_VRAM_MIB=0 or 128) reports host fallback!
    bool use_dev = plan.use_gpu;
    bool vram_ok = !use_dev || plan.vram_total <= vram_budget;
    bool ram_ok  = !ram_known || (plan.ram_total <= ram_budget);
    bool fits_3tier = vram_ok && ram_ok;

    if (w) {
        fj_obj(w, "model");
        fj_str(w, "architecture", "kimi");
        fj_i64(w, "layers", s.n_layers);
        fj_i64(w, "experts", s.n_expert);
        fj_i64(w, "experts_used", s.n_expert_used);
        fj_bool(w, "sparse", s.n_moe_blocks > 0);
        fj_i64(w, "nextn_blocks_declared", s.n_dspark_layers);
        fj_bool(w, "nextn_blocks_charged", plan.dspark_on);
        uint64_t split_parts = km_gguf_get_u64(g, "split.count",
                                               (uint64_t)(gguf_map_count(g) > 0 ? gguf_map_count(g) : 1u));
        if (split_parts == 0ULL) split_parts = 1ULL;
        fj_u64(w, "split_parts", split_parts);
        fj_end(w);

        fj_obj(w, "context");
        fj_i64_or_null(w, "requested", n_ctx_want > 0, n_ctx_want);
        fj_i64(w, "effective", plan.n_ctx);
        fj_i64(w, "trained", s.n_ctx_train);
        fj_i64(w, "cap", s.n_ctx_train);
        fj_end(w);

        fj_obj(w, "estimate");
        fj_u64(w, "weights_bytes", s.total_weight_bytes);
        fj_u64(w, "hot_set_bytes", s.spine_bytes + (plan.dspark_on ? s.dspark_bytes : 0ULL));
        fj_u64(w, "cpu_matvec_scratch_bytes", plan.ram_worker_scratch);
        fj_null(w, "row_gathered_bytes");
        fj_u64(w, "slots", (uint64_t)slots);
        fj_obj(w, "kv_flat_bytes");
        fj_u64(w, "f16", plan.kv_flat_bytes);
        fj_end(w);
        fj_end(w);

        fj_obj(w, "machine");
        fj_u64_or_null(w, "available_ram_bytes", avail_probe_ok, ram_avail);
        fj_str(w, "gpu", has_gpu ? gpu_name : NULL);
        fj_end(w);

        fj_obj(w, "detail");
        fj_obj(w, "kimi");
        fj_i64(w, "kda_blocks", s.n_kda_blocks);
        fj_i64(w, "gated_dsa_blocks", s.n_dsa_blocks);
        fj_i64(w, "dense_ffn_blocks", s.n_dense_ffn_blocks);
        fj_i64(w, "latent_moe_blocks", s.n_moe_blocks);
        fj_i64(w, "attn_res_blocks", s.n_attn_res_blocks);
        fj_i64(w, "vram_spine_layers", plan.vram_spine_layers);
        fj_i64(w, "ddr5_spine_layers", plan.ddr5_spine_layers);
        fj_i64(w, "hot_experts_per_layer", plan.hot_per_layer);
        fj_i64(w, "ddr5_lru_experts_per_layer", plan.ddr5_lru_per_layer);
        fj_i64(w, "nvme_cold_experts_per_layer", plan.nvme_cold_per_layer);
        fj_u64(w, "cold_bundle_stride_bytes", s.cold_bundle_stride);
        fj_u64(w, "cold_region_offset", s.cold_region_offset);
        fj_u64(w, "vram_total_bytes", plan.vram_total);
        fj_u64(w, "ram_total_bytes", plan.ram_total);
        fj_u64(w, "nvme_cold_arena_bytes", plan.nvme_cold_bytes);
        fj_end(w);
        fj_end(w);

        int64_t hspare = ram_known ? fj_spare(ram_budget, plan.ram_total) : 0;
        fj_obj(w, "plans");
        fj_obj(w, "host");
        fj_str(w, "code", fits_3tier ? "fits" : "pages");
        fj_str(w, "kv_format", "f16");
        fj_u64(w, "required_host_bytes", plan.ram_total);
        fj_u64_or_null(w, "available_host_bytes", ram_known, ram_known ? ram_budget : 0ULL);
        fj_i64_or_null(w, "spare_host_bytes", ram_known, hspare);
        fj_end(w);
        if (!use_dev) {
            fj_null(w, "device");
        } else {
            fj_obj(w, "device");
            fj_str(w, "code", fits_3tier ? "fits" : "pages");
            fj_str(w, "kv_format", "f16");
            fj_u64(w, "required_host_bytes", plan.ram_total);
            fj_u64_or_null(w, "available_host_bytes", ram_known, ram_known ? ram_budget : 0ULL);
            fj_i64_or_null(w, "spare_host_bytes", ram_known, hspare);
            fj_obj(w, "placement");
            fj_str(w, "backend", "cuda");
            fj_str(w, "device", gpu_name);
            fj_u64(w, "budget_bytes", vram_budget);
            fj_u64(w, "scratch_and_headroom_bytes", plan.vram_scratch_dma);
            fj_u64(w, "headroom_bytes", 0ULL);
            fj_u64(w, "device_bytes", plan.vram_total);
            fj_u64(w, "device_weight_bytes", plan.vram_spine + plan.vram_dspark + plan.vram_exps_hot);
            fj_null(w, "per_kv_format");
            fj_str(w, "full_offload_kv_format", "f16");
            fj_str(w, "experts_on_host",
                   plan.nvme_cold_per_layer > 0 ? "ddr5_lru+nvme_io_uring_odirect" : "ddr5_warm");
            fj_end(w);
            fj_end(w);
        }
        fj_end(w);

        fj_obj(w, "verdict");
        fj_str(w, "code", fits_3tier ? "fits" : "pages");
        fj_str(w, "plan", use_dev ? "device" : "host");
        fj_str(w, "kv_format", "f16");
        bool spare_known = use_dev || ram_known;
        int64_t spare = 0;
        if (use_dev && ram_known) {
            int64_t dspare = fj_spare(vram_budget, plan.vram_total);
            spare = (dspare < hspare) ? dspare : hspare;
        } else if (use_dev) {
            spare = fj_spare(vram_budget, plan.vram_total);
        } else if (ram_known) {
            spare = hspare;
        }
        fj_i64_or_null(w, "spare_bytes", spare_known, spare);
        fj_end(w);

        fj_arr(w, "gates");
        fj_end_arr(w);
        fj_arr(w, "notes");
        fj_note(w, "kimi_3tier_pipeline",
                "Non-routed spine splits zero-SSD across VRAM + FreeToken DDR5; cold routed experts stream "
                "from 4096-byte aligned O_DIRECT io_uring bundles without MGLRU page-cache thrashing");
        fj_end_arr(w);
        return fits_3tier ? 0 : 1;
    }

    const char *cold_lbl = s.n_moe_blocks > 0 ? km_exp_type_label((int)s.cold_exp_type[s.n_layers - 1], s.cold_rans) : "none";
    fprintf(txt_out, "fit: %s\n", path);
    fprintf(txt_out, "  model         kimi (%d layers: %d KDA, %d Gated-DSA, %d AttnRes blocks; %d/%d active LatentMoE experts%s)\n",
            s.n_layers, s.n_kda_blocks, s.n_dsa_blocks, s.n_attn_res_blocks,
            s.n_expert_used, s.n_expert,
            plan.dspark_on ? " + embedded 5L DSpark drafter" : "");
    fprintf(txt_out, "  context       %d tokens (trained %d), %d slot%s\n",
            plan.n_ctx, s.n_ctx_train, slots, slots == 1 ? "" : "s");
    fprintf(txt_out, "  file weights  %.2f GiB (spine %.2f GiB, DSpark %.2f GiB, routed %.2f GiB in %s)\n",
            (double)s.total_weight_bytes / 1073741824.0,
            (double)s.spine_bytes / 1073741824.0,
            (double)s.dspark_bytes / 1073741824.0,
            (double)(s.routed_hot_bytes + s.routed_cold_bytes) / 1073741824.0,
            cold_lbl);
    if (use_dev) {
        fprintf(txt_out, "  vram tier     %s (%.2f / %.2f GiB: %d spine layers, KDA state %.2f GiB, DSA KV %.2f GiB%s)\n",
                gpu_name,
                (double)plan.vram_total / 1073741824.0,
                (double)vram_budget / 1073741824.0,
                plan.vram_spine_layers,
                (double)plan.vram_kda_rings / 1073741824.0,
                (double)plan.vram_dsa_kv / 1073741824.0,
                plan.dspark_on ? ", DSpark" : "");
    }
    if (ram_known) {
        fprintf(txt_out, "  ddr5 tier     %.2f / %.2f GiB (%d FreeToken spine layers = %.2f GiB, %d/%d warm/LRU experts/layer = %.2f GiB, io_uring ring = %.2f GiB)\n",
                (double)plan.ram_total / 1073741824.0,
                (double)ram_budget / 1073741824.0,
                plan.ddr5_spine_layers,
                (double)plan.ram_spine / 1073741824.0,
                plan.ddr5_lru_per_layer, s.n_expert,
                (double)plan.ram_exps_lru / 1073741824.0,
                (double)plan.ram_uring_staging / 1073741824.0);
    } else {
        fprintf(txt_out, "  ddr5 tier     %.2f GiB / unknown (%d FreeToken spine layers = %.2f GiB, %d/%d warm/LRU experts/layer = %.2f GiB, io_uring ring = %.2f GiB)\n",
                (double)plan.ram_total / 1073741824.0,
                plan.ddr5_spine_layers,
                (double)plan.ram_spine / 1073741824.0,
                plan.ddr5_lru_per_layer, s.n_expert,
                (double)plan.ram_exps_lru / 1073741824.0,
                (double)plan.ram_uring_staging / 1073741824.0);
    }
    if (plan.nvme_cold_per_layer > 0) {
        fprintf(txt_out, "  nvme tier     %.2f GiB (%d/%d cold experts/layer @ %" PRIu64 " B 4K-aligned O_DIRECT io_uring bundle)\n",
                (double)plan.nvme_cold_bytes / 1073741824.0,
                plan.nvme_cold_per_layer, s.n_expert, s.cold_bundle_stride);
    }
    fprintf(txt_out, "  verdict       %s\n", fits_3tier ? "FITS (3-tier zero-SSD-spine)" : "DOES NOT FIT");
    return fits_3tier ? 0 : 1;
}

int model_kimi_fit_print(gguf_file *g, const char *path, int n_ctx_want,
                         const model_params *mp, int slots, struct fj *w) {
    return model_kimi_fit_print_to(g, path, n_ctx_want, mp, slots, w, stdout);
}
