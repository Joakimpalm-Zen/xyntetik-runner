// End-to-end unit, sm_120 CUDA, O_DIRECT io_uring, embedded DSpark 7-token
// speculative rollback, and analytic vs finite-difference LoRA gradient gate
// for moonshotai/Kimi-K3.1-Pro (ARCH_KIMI / "kimi").
#include "test_stdout.h"
#include "kimi.h"
#include "kimi_rans.h"
#include "kimi_model.h"
#include "engine.h"
#include "fitjson.h"
#include "fp16.h"
#include "fpclass.h"
#include "gguf.h"
#include "gpu.h"
#include "lora_internal.h"
#include "model.h"
#include "quants.h"
#include "sample.h"
#include "tokenizer.h"
#include "compat.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <process.h>
#define km_test_getpid() ((long)_getpid())
static void km_test_unsetenv(const char *name) { _putenv_s(name, ""); }
#else
#include <unistd.h>
#define km_test_getpid() ((long)getpid())
static void km_test_unsetenv(const char *name) { unsetenv(name); }
#endif

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rand_uniform(uint64_t *s, float scale) {
    double u = (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)((2.0 * u - 1.0) * (double)scale);
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

typedef struct {
    char     name[192];
    char     dtype[16];
    int      ndims;
    uint64_t shape[3];
    uint8_t *bytes;
    size_t   nbytes;
} st_item;

typedef struct {
    st_item *items;
    int      n;
    int      cap;
} st_builder;

static void stb_add_raw(st_builder *b, const char *name, const char *dtype,
                        int ndims, uint64_t d0, uint64_t d1, uint64_t d2,
                        const void *data, size_t nbytes) {
    if (b->n == b->cap) {
        b->cap = b->cap ? b->cap * 2 : 256;
        b->items = (st_item *)realloc(b->items, (size_t)b->cap * sizeof(st_item));
    }
    st_item *it = &b->items[b->n++];
    memset(it, 0, sizeof(*it));
    snprintf(it->name, sizeof(it->name), "%s", name);
    snprintf(it->dtype, sizeof(it->dtype), "%s", dtype);
    it->ndims = ndims;
    it->shape[0] = d0; it->shape[1] = d1; it->shape[2] = d2;
    it->bytes = (uint8_t *)malloc(nbytes ? nbytes : 1u);
    if (nbytes) memcpy(it->bytes, data, nbytes);
    it->nbytes = nbytes;
}

static void stb_add_bf16_1d(st_builder *b, const char *name, int n, uint64_t *rng, float base, float sc) {
    uint16_t *buf = (uint16_t *)malloc((size_t)n * 2u);
    for (int i = 0; i < n; i++) buf[i] = f32_to_bf16_rne(base + rand_uniform(rng, sc));
    stb_add_raw(b, name, "BF16", 1, (uint64_t)n, 0, 0, buf, (size_t)n * 2u);
    free(buf);
}

static void stb_add_f32_1d(st_builder *b, const char *name, int n, uint64_t *rng, float base, float sc) {
    float *buf = (float *)malloc((size_t)n * 4u);
    for (int i = 0; i < n; i++) buf[i] = base + rand_uniform(rng, sc);
    stb_add_raw(b, name, "F32", 1, (uint64_t)n, 0, 0, buf, (size_t)n * 4u);
    free(buf);
}

static void stb_add_bf16_2d(st_builder *b, const char *name, int rows, int cols, uint64_t *rng, float sc) {
    size_t cnt = (size_t)rows * (size_t)cols;
    uint16_t *buf = (uint16_t *)malloc(cnt * 2u);
    for (size_t i = 0; i < cnt; i++) buf[i] = f32_to_bf16_rne(rand_uniform(rng, sc));
    stb_add_raw(b, name, "BF16", 2, (uint64_t)rows, (uint64_t)cols, 0, buf, cnt * 2u);
    free(buf);
}

static void stb_add_bf16_conv(st_builder *b, const char *name, int dim, int k, uint64_t *rng, float sc) {
    size_t cnt = (size_t)dim * (size_t)k;
    uint16_t *buf = (uint16_t *)malloc(cnt * 2u);
    for (size_t i = 0; i < cnt; i++) buf[i] = f32_to_bf16_rne(rand_uniform(rng, sc));
    stb_add_raw(b, name, "BF16", 3, (uint64_t)dim, 1, (uint64_t)k, buf, cnt * 2u);
    free(buf);
}

// Synthesize compressed-tensors MXFP4 consecutive-pair weight_packed [rows, cols/2] + weight_scale [rows, cols/32]
static void stb_add_ct_mxfp4(st_builder *b, const char *prefix, int rows, int cols, uint64_t *rng) {
    int nblk = cols / 32;
    uint8_t *wp = (uint8_t *)malloc((size_t)rows * (size_t)(cols / 2));
    uint8_t *ws = (uint8_t *)malloc((size_t)rows * (size_t)nblk);
    for (int r = 0; r < rows; r++) {
        for (int blk = 0; blk < nblk; blk++) {
            // E8M0 biased exponent around 2^-5 .. 2^-3 (122 .. 124)
            ws[r * nblk + blk] = (uint8_t)(122 + (splitmix64(rng) % 3));
            uint8_t *dst = wp + (size_t)r * (size_t)(cols / 2) + (size_t)blk * 16u;
            for (int j = 0; j < 16; j++) {
                uint8_t nib0 = (uint8_t)(splitmix64(rng) & 0x0Fu);
                uint8_t nib1 = (uint8_t)(splitmix64(rng) & 0x0Fu);
                dst[j] = (uint8_t)(nib0 | (uint8_t)(nib1 << 4));
            }
        }
    }
    char nm[224];
    snprintf(nm, sizeof(nm), "%s.weight_packed", prefix);
    stb_add_raw(b, nm, "U8", 2, (uint64_t)rows, (uint64_t)(cols / 2), 0,
                wp, (size_t)rows * (size_t)(cols / 2));
    snprintf(nm, sizeof(nm), "%s.weight_scale", prefix);
    stb_add_raw(b, nm, "U8", 2, (uint64_t)rows, (uint64_t)nblk, 0,
                ws, (size_t)rows * (size_t)nblk);
    free(wp);
    free(ws);
}

static bool stb_write_safetensors(const st_builder *b, const char *path) {
    size_t hdr_cap = (size_t)b->n * 256u + 4096u;
    char *hdr = (char *)malloc(hdr_cap);
    size_t pos = 0;
    pos += (size_t)snprintf(hdr + pos, hdr_cap - pos, "{");
    uint64_t off = 0;
    for (int i = 0; i < b->n; i++) {
        const st_item *it = &b->items[i];
        char sh[96];
        if (it->ndims == 1)
            snprintf(sh, sizeof(sh), "[%llu]", (unsigned long long)it->shape[0]);
        else if (it->ndims == 2)
            snprintf(sh, sizeof(sh), "[%llu,%llu]",
                     (unsigned long long)it->shape[0], (unsigned long long)it->shape[1]);
        else
            snprintf(sh, sizeof(sh), "[%llu,%llu,%llu]",
                     (unsigned long long)it->shape[0], (unsigned long long)it->shape[1],
                     (unsigned long long)it->shape[2]);
        uint64_t end = off + (uint64_t)it->nbytes;
        pos += (size_t)snprintf(hdr + pos, hdr_cap - pos,
                                "%s\"%s\":{\"dtype\":\"%s\",\"shape\":%s,\"data_offsets\":[%llu,%llu]}",
                                i ? "," : "", it->name, it->dtype, sh,
                                (unsigned long long)off, (unsigned long long)end);
        off = end;
    }
    pos += (size_t)snprintf(hdr + pos, hdr_cap - pos, "}");
    while ((pos & 7u) != 0u) hdr[pos++] = ' ';

    FILE *fp = fopen(path, "wb");
    if (!fp) { free(hdr); return false; }
    uint64_t hlen = (uint64_t)pos;
    bool ok = fwrite(&hlen, 8, 1, fp) == 1 && fwrite(hdr, 1, pos, fp) == pos;
    for (int i = 0; ok && i < b->n; i++) {
        if (b->items[i].nbytes > 0)
            ok = fwrite(b->items[i].bytes, 1, b->items[i].nbytes, fp) == b->items[i].nbytes;
    }
    fclose(fp);
    free(hdr);
    return ok;
}

static void stb_free(st_builder *b) {
    for (int i = 0; i < b->n; i++) free(b->items[i].bytes);
    free(b->items);
    memset(b, 0, sizeof(*b));
}

static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static void b64_encode(const uint8_t *in, size_t len, char *out) {
    size_t j = 0;
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = (uint32_t)in[i] << 16;
        if (i + 1 < len) v |= (uint32_t)in[i + 1] << 8;
        if (i + 2 < len) v |= (uint32_t)in[i + 2];
        out[j++] = B64[(v >> 18) & 63u];
        out[j++] = B64[(v >> 12) & 63u];
        out[j++] = (i + 1 < len) ? B64[(v >> 6) & 63u] : '=';
        out[j++] = (i + 2 < len) ? B64[v & 63u] : '=';
    }
    out[j] = '\0';
}

static bool build_synthetic_kimi_checkpoints(const char *kimi_dir, const char *dsp_dir) {
    (void)plat_mkdir_exist_ok(kimi_dir);
    (void)plat_mkdir_exist_ok(dsp_dir);

    const int V = 264; // 256 byte tokens + 8 XTML special tokens
    const int D = 64, FFD = 128, L = 3;
    const int KH = 2, KD = 32, KCK = 4, KGR = 32;
    const int NH = 2, QNOPE = 32, QROPE = 32, VHD = 32, QLR = 64, KVLR = 64;
    const int IH = 2, ID = 32, ITOPK = 4;
    const int NE = 8, K = 3, NSH = 1, FFE = 64, LAT = 64;

    char p[512];
    snprintf(p, sizeof(p), "%s/config.json", kimi_dir);
    FILE *fc = fopen(p, "wb");
    if (!fc) return false;
    fprintf(fc,
        "{\n"
        "  \"architectures\": [\"KimiK31ForConditionalGeneration\"],\n"
        "  \"model_type\": \"kimi_k31\",\n"
        "  \"text_config\": {\n"
        "    \"model_type\": \"kimi_k31_text\",\n"
        "    \"hidden_size\": %d,\n"
        "    \"intermediate_size\": %d,\n"
        "    \"num_hidden_layers\": %d,\n"
        "    \"vocab_size\": %d,\n"
        "    \"max_position_embeddings\": 2048,\n"
        "    \"rms_norm_eps\": 1e-5,\n"
        "    \"attn_res_block_size\": 2,\n"
        "    \"activation_situ_beta\": 4.0,\n"
        "    \"activation_situ_linear_beta\": 25.0,\n"
        "    \"first_k_dense_replace\": 1,\n"
        "    \"moe_layer_freq\": 1,\n"
        "    \"kda_gate_rank\": %d,\n"
        "    \"linear_attn_config\": {\n"
        "      \"num_heads\": %d,\n"
        "      \"head_dim\": %d,\n"
        "      \"short_conv_kernel_size\": %d,\n"
        "      \"gate_lower_bound\": -5.0,\n"
        "      \"full_attn_layers\": [3]\n"
        "    },\n"
        "    \"num_attention_heads\": %d,\n"
        "    \"qk_nope_head_dim\": %d,\n"
        "    \"qk_rope_head_dim\": %d,\n"
        "    \"v_head_dim\": %d,\n"
        "    \"q_lora_rank\": %d,\n"
        "    \"kv_lora_rank\": %d,\n"
        "    \"mla_use_nope\": true,\n"
        "    \"mla_use_output_gate\": true,\n"
        "    \"dsa_config\": {\n"
        "      \"dsa_layers\": [3],\n"
        "      \"index_num_heads\": %d,\n"
        "      \"index_head_dim\": %d,\n"
        "      \"index_topk\": %d\n"
        "    },\n"
        "    \"num_experts\": %d,\n"
        "    \"num_experts_per_token\": %d,\n"
        "    \"num_shared_experts\": %d,\n"
        "    \"moe_intermediate_size\": %d,\n"
        "    \"routed_expert_hidden_size\": %d,\n"
        "    \"latent_moe_use_norm\": true,\n"
        "    \"moe_renormalize\": true,\n"
        "    \"routed_scaling_factor\": 1.0\n"
        "  }\n"
        "}\n",
        D, FFD, L, V, KGR, KH, KD, KCK,
        NH, QNOPE, QROPE, VHD, QLR, KVLR,
        IH, ID, ITOPK, NE, K, NSH, FFE, LAT);
    fclose(fc);

    // Write tiktoken.model (256 single-byte tokens) + tokenizer_config.json (8 XTML control tokens)
    snprintf(p, sizeof(p), "%s/tiktoken.model", kimi_dir);
    FILE *ft = fopen(p, "wb");
    if (!ft) return false;
    for (int b = 0; b < 256; b++) {
        uint8_t ch = (uint8_t)b;
        char b64[16];
        b64_encode(&ch, 1, b64);
        fprintf(ft, "%s %d\n", b64, b);
    }
    fclose(ft);

    snprintf(p, sizeof(p), "%s/tokenizer_config.json", kimi_dir);
    FILE *ftc = fopen(p, "wb");
    if (!ftc) return false;
    fprintf(ftc,
        "{\n"
        "  \"add_bos_token\": false,\n"
        "  \"bos_token\": \"[BOS]\",\n"
        "  \"eos_token\": \"[EOS]\",\n"
        "  \"added_tokens_decoder\": {\n"
        "    \"256\": {\"content\": \"[BOS]\", \"special\": true},\n"
        "    \"257\": {\"content\": \"[EOS]\", \"special\": true},\n"
        "    \"258\": {\"content\": \"<|open|>\", \"special\": true},\n"
        "    \"259\": {\"content\": \"<|close|>\", \"special\": true},\n"
        "    \"260\": {\"content\": \"<|attr|>\", \"special\": true},\n"
        "    \"261\": {\"content\": \"<|content|>\", \"special\": true},\n"
        "    \"262\": {\"content\": \"<|delim|>\", \"special\": true},\n"
        "    \"263\": {\"content\": \"<|mask|>\", \"special\": true}\n"
        "  }\n"
        "}\n");
    fclose(ftc);

    uint64_t rng = 0x202612304B494D49ULL;
    st_builder sb = {0};
    stb_add_bf16_2d(&sb, "language_model.model.embed_tokens.weight", V, D, &rng, 0.12f);
    stb_add_bf16_1d(&sb, "language_model.model.norm.weight", D, &rng, 1.0f, 0.15f);
    stb_add_bf16_2d(&sb, "language_model.lm_head.weight", V, D, &rng, 0.12f);
    stb_add_bf16_1d(&sb, "language_model.model.output_attn_res_norm.weight", D, &rng, 1.0f, 0.10f);
    stb_add_bf16_2d(&sb, "language_model.model.output_attn_res_proj.weight", 1, D, &rng, 0.15f);

    char nm[224];
    for (int l = 0; l < L; l++) {
        #define KN(suf) (snprintf(nm, sizeof(nm), "language_model.model.layers.%d." suf, l), nm)
        stb_add_bf16_1d(&sb, KN("input_layernorm.weight"), D, &rng, 1.0f, 0.12f);
        stb_add_bf16_1d(&sb, KN("post_attention_layernorm.weight"), D, &rng, 1.0f, 0.12f);
        stb_add_bf16_1d(&sb, KN("self_attention_res_norm.weight"), D, &rng, 1.0f, 0.10f);
        stb_add_bf16_2d(&sb, KN("self_attention_res_proj.weight"), 1, D, &rng, 0.15f);
        stb_add_bf16_1d(&sb, KN("mlp_res_norm.weight"), D, &rng, 1.0f, 0.10f);
        stb_add_bf16_2d(&sb, KN("mlp_res_proj.weight"), 1, D, &rng, 0.15f);

        if (l != 2) {
            int kdim = KH * KD;
            stb_add_bf16_2d(&sb, KN("self_attn.q_proj.weight"), kdim, D, &rng, 0.12f);
            stb_add_bf16_2d(&sb, KN("self_attn.k_proj.weight"), kdim, D, &rng, 0.12f);
            stb_add_bf16_2d(&sb, KN("self_attn.v_proj.weight"), kdim, D, &rng, 0.12f);
            stb_add_bf16_conv(&sb, KN("self_attn.q_conv1d.weight"), kdim, KCK, &rng, 0.20f);
            stb_add_bf16_conv(&sb, KN("self_attn.k_conv1d.weight"), kdim, KCK, &rng, 0.20f);
            stb_add_bf16_conv(&sb, KN("self_attn.v_conv1d.weight"), kdim, KCK, &rng, 0.20f);
            stb_add_bf16_2d(&sb, KN("self_attn.f_a_proj.weight"), KGR, D, &rng, 0.15f);
            stb_add_bf16_2d(&sb, KN("self_attn.f_b_proj.weight"), kdim, KGR, &rng, 0.15f);
            stb_add_f32_1d (&sb, KN("self_attn.dt_bias"), kdim, &rng, 0.05f, 0.10f);
            stb_add_f32_1d (&sb, KN("self_attn.A_log"), kdim, &rng, -0.5f, 0.25f);
            stb_add_bf16_2d(&sb, KN("self_attn.b_proj.weight"), KH, D, &rng, 0.15f);
            stb_add_bf16_2d(&sb, KN("self_attn.g_proj.weight"), kdim, D, &rng, 0.15f);
            stb_add_f32_1d (&sb, KN("self_attn.o_norm.weight"), KD, &rng, 1.0f, 0.10f);
            stb_add_bf16_2d(&sb, KN("self_attn.o_proj.weight"), D, kdim, &rng, 0.12f);
        } else {
            stb_add_bf16_2d(&sb, KN("self_attn.q_a_proj.weight"), QLR, D, &rng, 0.15f);
            stb_add_bf16_1d(&sb, KN("self_attn.q_a_layernorm.weight"), QLR, &rng, 1.0f, 0.10f);
            stb_add_bf16_2d(&sb, KN("self_attn.q_b_proj.weight"), NH * (QNOPE + QROPE), QLR, &rng, 0.12f);
            stb_add_bf16_2d(&sb, KN("self_attn.kv_a_proj_with_mqa.weight"), KVLR + QROPE, D, &rng, 0.15f);
            stb_add_bf16_1d(&sb, KN("self_attn.kv_a_layernorm.weight"), KVLR, &rng, 1.0f, 0.10f);
            stb_add_bf16_2d(&sb, KN("self_attn.kv_b_proj.weight"), NH * (QNOPE + VHD), KVLR, &rng, 0.12f);
            stb_add_bf16_2d(&sb, KN("self_attn.g_proj.weight"), NH * VHD, D, &rng, 0.15f);
            stb_add_bf16_2d(&sb, KN("self_attn.o_proj.weight"), D, NH * VHD, &rng, 0.12f);
            stb_add_bf16_2d(&sb, KN("self_attn.indexer.wq_b.weight"), IH * ID, QLR, &rng, 0.15f);
            stb_add_bf16_2d(&sb, KN("self_attn.indexer.wk.weight"), ID, D, &rng, 0.15f);
            stb_add_bf16_1d(&sb, KN("self_attn.indexer.k_norm.weight"), ID, &rng, 1.0f, 0.10f);
            stb_add_bf16_1d(&sb, KN("self_attn.indexer.k_norm.bias"), ID, &rng, 0.0f, 0.05f);
            stb_add_bf16_2d(&sb, KN("self_attn.indexer.weights_proj.weight"), IH, D, &rng, 0.15f);
        }

        if (l == 0) {
            stb_add_bf16_2d(&sb, KN("mlp.gate_proj.weight"), FFD, D, &rng, 0.12f);
            stb_add_bf16_2d(&sb, KN("mlp.up_proj.weight"), FFD, D, &rng, 0.12f);
            stb_add_bf16_2d(&sb, KN("mlp.down_proj.weight"), D, FFD, &rng, 0.12f);
        } else {
            stb_add_bf16_2d(&sb, KN("block_sparse_moe.gate.weight"), NE, D, &rng, 0.25f);
            stb_add_f32_1d (&sb, KN("block_sparse_moe.gate.e_score_correction_bias"), NE, &rng, 0.0f, 0.08f);
            stb_add_bf16_2d(&sb, KN("block_sparse_moe.shared_experts.gate_proj.weight"), NSH * FFE, D, &rng, 0.12f);
            stb_add_bf16_2d(&sb, KN("block_sparse_moe.shared_experts.up_proj.weight"), NSH * FFE, D, &rng, 0.12f);
            stb_add_bf16_2d(&sb, KN("block_sparse_moe.shared_experts.down_proj.weight"), D, NSH * FFE, &rng, 0.12f);
            stb_add_bf16_2d(&sb, KN("block_sparse_moe.routed_expert_down_proj.weight"), LAT, D, &rng, 0.15f);
            stb_add_bf16_2d(&sb, KN("block_sparse_moe.routed_expert_up_proj.weight"), D, LAT, &rng, 0.15f);
            stb_add_bf16_1d(&sb, KN("block_sparse_moe.routed_expert_norm.weight"), LAT, &rng, 1.0f, 0.10f);
            for (int e = 0; e < NE; e++) {
                char ep[200];
                snprintf(ep, sizeof(ep), "language_model.model.layers.%d.block_sparse_moe.experts.%d.w1", l, e);
                stb_add_ct_mxfp4(&sb, ep, FFE, LAT, &rng);
                snprintf(ep, sizeof(ep), "language_model.model.layers.%d.block_sparse_moe.experts.%d.w3", l, e);
                stb_add_ct_mxfp4(&sb, ep, FFE, LAT, &rng);
                snprintf(ep, sizeof(ep), "language_model.model.layers.%d.block_sparse_moe.experts.%d.w2", l, e);
                stb_add_ct_mxfp4(&sb, ep, LAT, FFE, &rng);
            }
        }
        #undef KN
    }
    snprintf(p, sizeof(p), "%s/model.safetensors", kimi_dir);
    bool ok = stb_write_safetensors(&sb, p);
    stb_free(&sb);
    if (!ok) return false;

    // Synthesize DSpark checkpoint
    snprintf(p, sizeof(p), "%s/config.json", dsp_dir);
    FILE *fd = fopen(p, "wb");
    if (!fd) return false;
    fprintf(fd,
        "{\n"
        "  \"architectures\": [\"DSparkModel\"],\n"
        "  \"block_size\": 7,\n"
        "  \"markov_rank\": 32,\n"
        "  \"mask_token_id\": 263,\n"
        "  \"enable_confidence_head\": true,\n"
        "  \"aux_hidden_state_layer_ids\": [1, 3],\n"
        "  \"transformer_layer_config\": {\n"
        "    \"num_hidden_layers\": 2,\n"
        "    \"num_attention_heads\": 4,\n"
        "    \"num_key_value_heads\": 2,\n"
        "    \"head_dim\": 16,\n"
        "    \"intermediate_size\": 128,\n"
        "    \"sliding_window\": 64,\n"
        "    \"rms_norm_eps\": 1e-5,\n"
        "    \"rope_parameters\": {\"rope_theta\": 10000.0}\n"
        "  }\n"
        "}\n");
    fclose(fd);

    st_builder dsb = {0};
    stb_add_bf16_2d(&dsb, "fc.weight", D, 2 * D, &rng, 0.12f);
    stb_add_bf16_1d(&dsb, "hidden_norm.weight", D, &rng, 1.0f, 0.10f);
    stb_add_bf16_1d(&dsb, "norm.weight", D, &rng, 1.0f, 0.10f);
    stb_add_bf16_2d(&dsb, "markov_head.markov_w1.weight", V, 32, &rng, 0.12f);
    stb_add_bf16_2d(&dsb, "markov_head.markov_w2.weight", V, 32, &rng, 0.12f);
    stb_add_bf16_2d(&dsb, "confidence_head.proj.weight", 1, D + 32, &rng, 0.15f);
    stb_add_bf16_1d(&dsb, "confidence_head.proj.bias", 1, &rng, 0.0f, 0.05f);
    for (int dl = 0; dl < 2; dl++) {
        #define DN(suf) (snprintf(nm, sizeof(nm), "layers.%d." suf, dl), nm)
        stb_add_bf16_1d(&dsb, DN("input_layernorm.weight"), D, &rng, 1.0f, 0.10f);
        stb_add_bf16_2d(&dsb, DN("self_attn.q_proj.weight"), 4 * 16, D, &rng, 0.12f);
        stb_add_bf16_2d(&dsb, DN("self_attn.k_proj.weight"), 2 * 16, D, &rng, 0.12f);
        stb_add_bf16_2d(&dsb, DN("self_attn.v_proj.weight"), 2 * 16, D, &rng, 0.12f);
        stb_add_bf16_1d(&dsb, DN("self_attn.q_norm.weight"), 16, &rng, 1.0f, 0.10f);
        stb_add_bf16_1d(&dsb, DN("self_attn.k_norm.weight"), 16, &rng, 1.0f, 0.10f);
        stb_add_bf16_2d(&dsb, DN("self_attn.o_proj.weight"), D, 4 * 16, &rng, 0.12f);
        stb_add_bf16_1d(&dsb, DN("post_attention_layernorm.weight"), D, &rng, 1.0f, 0.10f);
        stb_add_bf16_2d(&dsb, DN("mlp.gate_proj.weight"), 128, D, &rng, 0.12f);
        stb_add_bf16_2d(&dsb, DN("mlp.up_proj.weight"), 128, D, &rng, 0.12f);
        stb_add_bf16_2d(&dsb, DN("mlp.down_proj.weight"), D, 128, &rng, 0.12f);
        #undef DN
    }
    snprintf(p, sizeof(p), "%s/model.safetensors", dsp_dir);
    ok = stb_write_safetensors(&dsb, p);
    stb_free(&dsb);
    return ok;
}

static bool build_synthetic_multiwave_kimi(const char *tok_src_dir, const char *mw_dir) {
    (void)plat_mkdir_exist_ok(mw_dir);
    const int V = 264;
    const int D = 32, FFD = 64, L = 2;
    const int KH = 1, KD = 32, KCK = 4, KGR = 32;
    const int NE = 148, K = 16, NSH = 1, FFE = 32, LAT = 32;

    char p[576], sp[576], cp_buf[4096];
    const char *tfiles[2] = { "tiktoken.model", "tokenizer_config.json" };
    for (int ti = 0; ti < 2; ti++) {
        snprintf(sp, sizeof(sp), "%s/%s", tok_src_dir, tfiles[ti]);
        snprintf(p,  sizeof(p),  "%s/%s", mw_dir,      tfiles[ti]);
        FILE *fi = plat_fopen(sp, "rb"), *fo = plat_fopen(p, "wb");
        if (!fi || !fo) { if (fi) fclose(fi); if (fo) fclose(fo); return false; }
        size_t nr;
        while ((nr = fread(cp_buf, 1, sizeof(cp_buf), fi)) > 0) (void)fwrite(cp_buf, 1, nr, fo);
        fclose(fi);
        fclose(fo);
    }

    snprintf(p, sizeof(p), "%s/config.json", mw_dir);
    FILE *fc = plat_fopen(p, "wb");
    if (!fc) return false;
    fprintf(fc,
        "{\n"
        "  \"architectures\": [\"KimiK31ForConditionalGeneration\"],\n"
        "  \"model_type\": \"kimi_k31\",\n"
        "  \"text_config\": {\n"
        "    \"model_type\": \"kimi_k31_text\",\n"
        "    \"hidden_size\": %d,\n"
        "    \"intermediate_size\": %d,\n"
        "    \"num_hidden_layers\": %d,\n"
        "    \"vocab_size\": %d,\n"
        "    \"max_position_embeddings\": 256,\n"
        "    \"rms_norm_eps\": 1e-5,\n"
        "    \"attn_res_block_size\": 2,\n"
        "    \"activation_situ_beta\": 4.0,\n"
        "    \"activation_situ_linear_beta\": 25.0,\n"
        "    \"first_k_dense_replace\": 1,\n"
        "    \"moe_layer_freq\": 1,\n"
        "    \"kda_gate_rank\": %d,\n"
        "    \"linear_attn_config\": {\n"
        "      \"num_heads\": %d,\n"
        "      \"head_dim\": %d,\n"
        "      \"short_conv_kernel_size\": %d,\n"
        "      \"gate_lower_bound\": -5.0,\n"
        "      \"full_attn_layers\": []\n"
        "    },\n"
        "    \"num_attention_heads\": 1,\n"
        "    \"qk_nope_head_dim\": 32,\n"
        "    \"qk_rope_head_dim\": 32,\n"
        "    \"v_head_dim\": 32,\n"
        "    \"q_lora_rank\": 32,\n"
        "    \"kv_lora_rank\": 32,\n"
        "    \"mla_use_nope\": true,\n"
        "    \"mla_use_output_gate\": true,\n"
        "    \"num_experts\": %d,\n"
        "    \"num_experts_per_token\": %d,\n"
        "    \"num_shared_experts\": %d,\n"
        "    \"moe_intermediate_size\": %d,\n"
        "    \"routed_expert_hidden_size\": %d,\n"
        "    \"latent_moe_use_norm\": true,\n"
        "    \"moe_renormalize\": true,\n"
        "    \"routed_scaling_factor\": 1.0\n"
        "  }\n"
        "}\n",
        D, FFD, L, V, KGR, KH, KD, KCK, NE, K, NSH, FFE, LAT);
    fclose(fc);

    uint64_t rng = 0x202612314D574156ULL;
    st_builder sb = {0};

    // Embed tokens 10..24 with strong orthogonal basis spikes on dims 0..14 so a 16-token
    // or 24-token sequence deterministically activates all 148 routed experts (>128 misses!).
    uint16_t *emb = (uint16_t *)malloc((size_t)V * (size_t)D * 2u);
    for (int v = 0; v < V; v++) {
        for (int d = 0; d < D; d++) {
            float val = rand_uniform(&rng, 0.04f);
            if (v >= 10 && v < 26 && d == (v - 10)) val += 4.0f;
            emb[v * D + d] = f32_to_bf16_rne(val);
        }
    }
    stb_add_raw(&sb, "language_model.model.embed_tokens.weight", "BF16", 2,
                (uint64_t)V, (uint64_t)D, 0, emb, (size_t)V * (size_t)D * 2u);
    free(emb);

    stb_add_bf16_1d(&sb, "language_model.model.norm.weight", D, &rng, 1.0f, 0.10f);
    stb_add_bf16_2d(&sb, "language_model.lm_head.weight", V, D, &rng, 0.12f);
    stb_add_bf16_1d(&sb, "language_model.model.output_attn_res_norm.weight", D, &rng, 1.0f, 0.05f);
    stb_add_bf16_2d(&sb, "language_model.model.output_attn_res_proj.weight", 1, D, &rng, 0.10f);

    char nm[224];
    for (int l = 0; l < L; l++) {
        #define MWN(suf) (snprintf(nm, sizeof(nm), "language_model.model.layers.%d." suf, l), nm)
        // Small mixer/dense projections keep token basis spikes intact into layer 1's router
        float msc = (l == 0) ? 0.02f : 0.05f;
        stb_add_bf16_1d(&sb, MWN("input_layernorm.weight"), D, &rng, 1.0f, 0.02f);
        stb_add_bf16_1d(&sb, MWN("post_attention_layernorm.weight"), D, &rng, 1.0f, 0.02f);
        stb_add_bf16_1d(&sb, MWN("self_attention_res_norm.weight"), D, &rng, 1.0f, 0.02f);
        stb_add_bf16_2d(&sb, MWN("self_attention_res_proj.weight"), 1, D, &rng, 0.02f);
        stb_add_bf16_1d(&sb, MWN("mlp_res_norm.weight"), D, &rng, 1.0f, 0.02f);
        stb_add_bf16_2d(&sb, MWN("mlp_res_proj.weight"), 1, D, &rng, 0.02f);

        int kdim = KH * KD;
        stb_add_bf16_2d(&sb, MWN("self_attn.q_proj.weight"), kdim, D, &rng, msc);
        stb_add_bf16_2d(&sb, MWN("self_attn.k_proj.weight"), kdim, D, &rng, msc);
        stb_add_bf16_2d(&sb, MWN("self_attn.v_proj.weight"), kdim, D, &rng, msc);
        stb_add_bf16_conv(&sb, MWN("self_attn.q_conv1d.weight"), kdim, KCK, &rng, msc);
        stb_add_bf16_conv(&sb, MWN("self_attn.k_conv1d.weight"), kdim, KCK, &rng, msc);
        stb_add_bf16_conv(&sb, MWN("self_attn.v_conv1d.weight"), kdim, KCK, &rng, msc);
        stb_add_bf16_2d(&sb, MWN("self_attn.f_a_proj.weight"), KGR, D, &rng, msc);
        stb_add_bf16_2d(&sb, MWN("self_attn.f_b_proj.weight"), kdim, KGR, &rng, msc);
        stb_add_f32_1d (&sb, MWN("self_attn.dt_bias"), kdim, &rng, 0.02f, 0.02f);
        stb_add_f32_1d (&sb, MWN("self_attn.A_log"), kdim, &rng, -0.5f, 0.10f);
        stb_add_bf16_2d(&sb, MWN("self_attn.b_proj.weight"), KH, D, &rng, msc);
        stb_add_bf16_2d(&sb, MWN("self_attn.g_proj.weight"), kdim, D, &rng, msc);
        stb_add_f32_1d (&sb, MWN("self_attn.o_norm.weight"), KD, &rng, 1.0f, 0.02f);
        stb_add_bf16_2d(&sb, MWN("self_attn.o_proj.weight"), D, kdim, &rng, msc);

        if (l == 0) {
            stb_add_bf16_2d(&sb, MWN("mlp.gate_proj.weight"), FFD, D, &rng, msc);
            stb_add_bf16_2d(&sb, MWN("mlp.up_proj.weight"), FFD, D, &rng, msc);
            stb_add_bf16_2d(&sb, MWN("mlp.down_proj.weight"), D, FFD, &rng, msc);
        } else {
            uint16_t *gw = (uint16_t *)malloc((size_t)NE * (size_t)D * 2u);
            for (int e = 0; e < NE; e++) {
                int grp = e / 10; // 0..14 -> 10 experts per token 10+grp (8 for grp=14)
                for (int d = 0; d < D; d++) {
                    float val = rand_uniform(&rng, 0.05f);
                    if (d == grp) val += 6.0f;
                    gw[e * D + d] = f32_to_bf16_rne(val);
                }
            }
            stb_add_raw(&sb, MWN("block_sparse_moe.gate.weight"), "BF16", 2,
                        (uint64_t)NE, (uint64_t)D, 0, gw, (size_t)NE * (size_t)D * 2u);
            free(gw);
            stb_add_f32_1d (&sb, MWN("block_sparse_moe.gate.e_score_correction_bias"), NE, &rng, 0.0f, 0.01f);
            stb_add_bf16_2d(&sb, MWN("block_sparse_moe.shared_experts.gate_proj.weight"), NSH * FFE, D, &rng, 0.12f);
            stb_add_bf16_2d(&sb, MWN("block_sparse_moe.shared_experts.up_proj.weight"), NSH * FFE, D, &rng, 0.12f);
            stb_add_bf16_2d(&sb, MWN("block_sparse_moe.shared_experts.down_proj.weight"), D, NSH * FFE, &rng, 0.12f);
            stb_add_bf16_2d(&sb, MWN("block_sparse_moe.routed_expert_down_proj.weight"), LAT, D, &rng, 0.15f);
            stb_add_bf16_2d(&sb, MWN("block_sparse_moe.routed_expert_up_proj.weight"), D, LAT, &rng, 0.15f);
            stb_add_bf16_1d(&sb, MWN("block_sparse_moe.routed_expert_norm.weight"), LAT, &rng, 1.0f, 0.05f);
            for (int e = 0; e < NE; e++) {
                char ep[200];
                snprintf(ep, sizeof(ep), "language_model.model.layers.%d.block_sparse_moe.experts.%d.w1", l, e);
                stb_add_ct_mxfp4(&sb, ep, FFE, LAT, &rng);
                snprintf(ep, sizeof(ep), "language_model.model.layers.%d.block_sparse_moe.experts.%d.w3", l, e);
                stb_add_ct_mxfp4(&sb, ep, FFE, LAT, &rng);
                snprintf(ep, sizeof(ep), "language_model.model.layers.%d.block_sparse_moe.experts.%d.w2", l, e);
                stb_add_ct_mxfp4(&sb, ep, LAT, FFE, &rng);
            }
        }
        #undef MWN
    }
    snprintf(p, sizeof(p), "%s/model.safetensors", mw_dir);
    bool ok = stb_write_safetensors(&sb, p);
    stb_free(&sb);
    return ok;
}

static float max_abs_diff(const float *a, const float *b, int n) {
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        if (!fp_isfinite(a[i]) || !fp_isfinite(b[i])) return INFINITY;
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

#ifdef RUNNER_GPU_CUDA
static int argmax_f32(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}
#endif

static int capture_cb(void *ud, const char *piece, int n) {
    (void)ud; (void)piece; (void)n;
    return 0;
}

int main(void) {
    test_stdout_by_line();
    const char *tbase = getenv("TMPDIR");
    if (!tbase || !*tbase) tbase = getenv("TEMP");
    if (!tbase || !*tbase) tbase = getenv("TMP");
#ifndef _WIN32
    if (!tbase || !*tbase) tbase = "/tmp";
#endif
    if (!tbase || !*tbase) tbase = ".";
    char tmp_dir[256];
    snprintf(tmp_dir, sizeof(tmp_dir), "%s/test_kimi_%ld", tbase, km_test_getpid());
    (void)plat_mkdir_exist_ok(tmp_dir);

    char kimi_dir[320], dsp_dir[320], gguf_bf16[320], gguf_dsp[320];
    snprintf(kimi_dir,  sizeof(kimi_dir),  "%s/kimi_ckpt", tmp_dir);
    snprintf(dsp_dir,   sizeof(dsp_dir),   "%s/dspark_ckpt", tmp_dir);
    snprintf(gguf_bf16, sizeof(gguf_bf16), "%s/kimi_bf16.gguf", tmp_dir);
    snprintf(gguf_dsp,  sizeof(gguf_dsp),  "%s/kimi_dspark.gguf", tmp_dir);

    if (!build_synthetic_kimi_checkpoints(kimi_dir, dsp_dir)) {
        fprintf(stderr, "FAIL: build_synthetic_kimi_checkpoints\n");
        return 1;
    }
    if (!kimi_derive_is_checkpoint(kimi_dir)) {
        fprintf(stderr, "FAIL: kimi_derive_is_checkpoint returned false\n");
        return 1;
    }

    // 1. Ingest BF16 + MXFP4 cold O_DIRECT bundles (hot_experts = 0)
    kimi_derive_opts o1 = {
        .src_path = kimi_dir, .out_path = gguf_bf16,
        .license = "Apache-2.0", .base_model = "moonshotai/Kimi-K3.1-Pro@test",
        .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
        .warm_quant = T_MXFP4, .hot_experts = 0, .n_threads = 4, .no_dspark = true
    };
    if (kimi_derive_ingest(&o1) != 0) {
        fprintf(stderr, "FAIL: kimi_derive_ingest(bf16) failed\n");
        return 1;
    }

    // 2. Ingest Protected Spine + hot_experts=2 + cold bundles + embedded DSpark
    kimi_derive_opts o2 = {
        .src_path = kimi_dir, .out_path = gguf_dsp, .dspark_path = dsp_dir,
        .license = "Apache-2.0", .base_model = "moonshotai/Kimi-K3.1-Pro@test",
        .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
        .warm_quant = T_MXFP4, .hot_experts = 2, .n_threads = 4, .no_dspark = false
    };
    if (kimi_derive_ingest(&o2) != 0) {
        fprintf(stderr, "FAIL: kimi_derive_ingest(dspark) failed\n");
        return 1;
    }

    // Check GGUF header validation & 4096-byte O_DIRECT alignment + fit planner
    {
        gguf_file gf;
        if (!gguf_open_header(&gf, gguf_dsp)) {
            fprintf(stderr, "FAIL: gguf_open_header\n");
            return 1;
        }
        kimi_shape sh;
        char why[256] = "";
        if (kimi_validate_gguf_header(&gf, &sh, -1, true, why, sizeof(why)) != 0) {
            fprintf(stderr, "FAIL: kimi_validate_gguf_header: %s\n", why);
            return 1;
        }
        if ((sh.cold_bundle_stride % 4096ULL) != 0ULL || (sh.cold_region_offset % 4096ULL) != 0ULL ||
            sh.n_dspark_layers != 2 || sh.dspark_block_size != 7) {
            fprintf(stderr, "FAIL: unexpected kimi_shape geometry\n");
            return 1;
        }
        gguf_close(&gf);
        fprintf(stderr, "ok: GGUF header validation + 4096-byte O_DIRECT cold bundle alignment\n");
    }

    // 3. CPU == sm_120 CUDA == O_DIRECT io_uring (LRU=0 vs LRU=4 vs pread) parity
    int32_t seq[14] = { 17, 42, 99, 12, 201, 65, 88, 130, 7, 54, 19, 77, 144, 23 };
    const int V = 264;
    float cpu_prefill[264], cpu_dec[4][264];

    {
        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "0");
        model_t mc;
        memset(&mc, 0, sizeof(mc));
        model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF };
        if (!model_load(&mc, gguf_bf16, &mp)) {
            fprintf(stderr, "FAIL: model_load(CPU)\n");
            return 1;
        }
        float *lg = model_forward_batch(&mc, seq, 10, 0, true);
        if (!lg) { fprintf(stderr, "FAIL: CPU prefill forward\n"); return 1; }
        memcpy(cpu_prefill, lg, sizeof(cpu_prefill));
        for (int s = 0; s < 4; s++) {
            lg = model_forward(&mc, seq[10 + s], 10 + s);
            if (!lg) { fprintf(stderr, "FAIL: CPU decode step %d\n", s); return 1; }
            memcpy(cpu_dec[s], lg, sizeof(cpu_dec[s]));
        }
        kimi_runtime_stats st;
        model_kimi_get_stats(&mc, &st);
        if (st.nvme_cold_reads == 0) {
            fprintf(stderr, "FAIL: expected cold O_DIRECT io_uring reads when hot=0, lru=0\n");
            return 1;
        }
        model_free(&mc);
    }

    // Compare DDR5 LRU=4 + pread fallback on CPU: must be bit-identical (0-ULP)!
    {
        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "4");
        (void)plat_setenv("RUNNER_KIMI_FORCE_PREAD", "1");
        model_t mp_m;
        memset(&mp_m, 0, sizeof(mp_m));
        model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF };
        if (!model_load(&mp_m, gguf_bf16, &mp)) return 1;
        float *lg = model_forward_batch(&mp_m, seq, 10, 0, true);
        if (max_abs_diff(lg, cpu_prefill, V) != 0.0f) {
            fprintf(stderr, "FAIL: LRU/pread CPU prefill differed from O_DIRECT io_uring\n");
            return 1;
        }
        for (int s = 0; s < 4; s++) {
            lg = model_forward(&mp_m, seq[10 + s], 10 + s);
            if (max_abs_diff(lg, cpu_dec[s], V) != 0.0f) {
                fprintf(stderr, "FAIL: LRU/pread CPU decode %d differed\n", s);
                return 1;
            }
        }
        kimi_runtime_stats st;
        model_kimi_get_stats(&mp_m, &st);
        if (st.ddr5_lru_hits == 0) {
            fprintf(stderr, "FAIL: expected DDR5 LRU cache hits when lru=4\n");
            return 1;
        }
        model_free(&mp_m);
        km_test_unsetenv("RUNNER_KIMI_FORCE_PREAD");
        fprintf(stderr, "ok: cold streamer == DDR5 LRU == pread 0-ULP bit-exact\n");
    }

    // Compare CUDA + FreeToken dual-bus split against CPU reference!
    char gname[128] = "";
#ifdef RUNNER_GPU_CUDA
    if (gpu_available(gname, sizeof(gname))) {
        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
        model_t mg;
        memset(&mg, 0, sizeof(mg));
        model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_AUTO, .pcie_frac = 0.50f };
        if (!model_load(&mg, gguf_bf16, &mp)) {
            fprintf(stderr, "FAIL: model_load(CUDA)\n");
            return 1;
        }
        if (!model_kimi_cuda(&mg)) {
            fprintf(stderr, "FAIL: expected CUDA active on %s\n", gname);
            return 1;
        }
        float *lg = model_forward_batch(&mg, seq, 10, 0, true);
        float d0 = max_abs_diff(lg, cpu_prefill, V);
        if (d0 > 1e-4f || argmax_f32(lg, V) != argmax_f32(cpu_prefill, V)) {
            fprintf(stderr, "FAIL: CUDA vs CPU prefill max_diff=%g\n", (double)d0);
            return 1;
        }
        float max_dec_d = d0;
        for (int s = 0; s < 4; s++) {
            lg = model_forward(&mg, seq[10 + s], 10 + s);
            float ds = max_abs_diff(lg, cpu_dec[s], V);
            if (ds > max_dec_d) max_dec_d = ds;
            if (ds > 1e-4f || argmax_f32(lg, V) != argmax_f32(cpu_dec[s], V)) {
                fprintf(stderr, "FAIL: CUDA vs CPU decode[%d] max_diff=%g\n", s, (double)ds);
                return 1;
            }
        }
        kimi_runtime_stats st;
        model_kimi_get_stats(&mg, &st);
        if (st.ddr5_gpu_split == 0 || st.ddr5_cpu_split == 0) {
            fprintf(stderr, "FAIL: expected FreeToken dual-bus GPU+CPU expert split active\n");
            return 1;
        }
        model_free(&mg);
        fprintf(stderr, "ok: CUDA + FreeToken dual-bus == CPU (max_diff=%.3g, 100%% top-1)\n",
                (double)max_dec_d);
    }
#endif

    // 4. Speculative verify + 10-slot O(1) KDA rollback + Embedded DSpark 7-token drafter
    {
        int32_t plain_hist[64], spec_hist[64];
        int plain_n = 0, spec_n = 0;
        for (int arm = 0; arm < 2; arm++) {
            model_t m;
            memset(&m, 0, sizeof(m));
            model_params mp = {
                .n_ctx = 128, .n_batch = 32, .n_threads = 4,
                .gpu_mode = gpu_available(gname, sizeof(gname)) ? GPU_AUTO : GPU_OFF,
                .no_mtp = (arm == 0)
            };
            if (!model_load(&m, gguf_dsp, &mp)) return 1;
            tokenizer tok;
            if (!tokenizer_init(&tok, &m.gf)) return 1;
            sampler smp;
            memset(&smp, 0, sizeof(smp));
            smp.temp = 0.0f; smp.top_p = 1.0f; smp.repeat_penalty = 1.0f; smp.rng = 12345ULL;
            engine e;
            if (!engine_init(&e, &m, &tok, &smp)) return 1;
            e.ignore_eos = true;
            e.mtp_on = (arm == 1);

            float *lg = engine_feed(&e, seq, 8);
            if (!lg) return 1;
            int ng = engine_generate(&e, lg, 16, capture_cb, NULL, NULL);
            if (ng != 16) {
                fprintf(stderr, "FAIL: arm %d generated %d != 16 tokens\n", arm, ng);
                return 1;
            }
            if (arm == 0) {
                plain_n = ng;
                memcpy(plain_hist, e.hist + 8, (size_t)ng * sizeof(int32_t));
            } else {
                spec_n = ng;
                memcpy(spec_hist, e.hist + 8, (size_t)ng * sizeof(int32_t));
                if (e.spec_st.drafted < 7 || e.spec_st.rounds < 1) {
                    fprintf(stderr, "FAIL: DSpark drafter did not propose 7-token blocks (drafted=%d)\n",
                            e.spec_st.drafted);
                    return 1;
                }
            }
            engine_release(&e);
            tokenizer_free(&tok);
            model_free(&m);
        }
        if (plain_n != spec_n || memcmp(plain_hist, spec_hist, (size_t)plain_n * sizeof(int32_t)) != 0) {
            for (int k = 0; k < plain_n && k < spec_n; k++) {
                fprintf(stderr, "  hist[%2d]: plain=%d spec=%d%s\n", k,
                        plain_hist[k], spec_hist[k], plain_hist[k] != spec_hist[k] ? " <-- DIFF" : "");
            }
            fprintf(stderr, "FAIL: DSpark W=8 speculative verify + KDA 10-slot rollback != plain decode!\n");
            return 1;
        }
        // Verify --draft-conf-min receives real per-step DSpark suffix logits (not synthetic 10/0)
        // and preserves bit-for-bit greedy parity when truncating low-confidence suffix steps.
        {
            model_t mc;
            memset(&mc, 0, sizeof(mc));
            model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = false };
            if (!model_load(&mc, gguf_dsp, &mp)) return 1;
            tokenizer tok;
            if (!tokenizer_init(&tok, &mc.gf)) return 1;
            sampler smp;
            memset(&smp, 0, sizeof(smp));
            smp.temp = 0.0f; smp.top_p = 1.0f; smp.repeat_penalty = 1.0f; smp.rng = 12345ULL;
            engine e;
            if (!engine_init(&e, &mc, &tok, &smp)) return 1;
            e.ignore_eos = true;
            e.mtp_on = true;
            e.draft_conf_min = 0.9999f;
            float *lg = engine_feed(&e, seq, 8);
            if (!lg) return 1;
            float *dl0 = model_mtp_draft_logits(&mc);
            float *dl1 = model_mtp_step(&mc, model_mtp_hidden(&mc), 0, 9);
            if (!dl0 || !dl1 || dl0 == dl1) {
                fprintf(stderr, "FAIL: DSpark suffix step did not expose distinct per-step logits\n");
                return 1;
            }
            int zeros1 = 0;
            for (int v = 0; v < V; v++) if (dl1[v] == 0.0f) zeros1++;
            if (zeros1 >= V - 2) {
                fprintf(stderr, "FAIL: DSpark suffix logits look synthetic (%d/%d exact zeros)\n", zeros1, V);
                return 1;
            }
            // Reset MTP cursor back to engine position before generating under high draft_conf_min
            model_mtp_reset(&mc, e.pos);
            for (int i = 0; i < 8; i++) {
                model_kimi_mtp_note_row(&mc, 0);
                (void)model_mtp_feed(&mc, seq[i]);
            }
            int ng = engine_generate(&e, lg, 16, capture_cb, NULL, NULL);
            if (ng != 16 || memcmp(plain_hist, e.hist + 8, (size_t)ng * sizeof(int32_t)) != 0) {
                fprintf(stderr, "FAIL: DSpark under draft_conf_min=0.9999 diverged from plain decode\n");
                return 1;
            }
            if (e.spec_st.drafted >= 78) {
                fprintf(stderr, "FAIL: expected draft_conf_min=0.9999 to truncate DSpark suffix steps (drafted=%d)\n",
                        e.spec_st.drafted);
                return 1;
            }
            engine_release(&e);
            tokenizer_free(&tok);
            model_free(&mc);
        }
        fprintf(stderr, "ok: Embedded DSpark 7-token parallel drafter + 3-slot KDA replay rollback == plain decode bit-for-bit\n");
    }

    // 4B. Accepted-prefix (acc = 3 of W = 8) KDA rollback + durable prompt-mark survival across verify rounds
    {
        model_t mv;
        memset(&mv, 0, sizeof(mv));
        model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF };
        if (!model_load(&mv, gguf_bf16, &mp)) return 1;
        if (!model_forward_batch(&mv, seq, 8, 0, true)) return 1;
        if (!model_kimi_recurrent_mark(&mv, 8, false)) {
            fprintf(stderr, "FAIL: model_kimi_recurrent_mark(save) failed\n");
            return 1;
        }
        // Golden solo continuation: accept [19, 77, 144] at pos 8..10, then bonus 23 at pos 11
        int32_t cont_gold[4] = { 19, 77, 144, 23 };
        float gold_p11[264];
        for (int i = 0; i < 4; i++) {
            float *lg = model_forward(&mv, cont_gold[i], 8 + i);
            if (!lg) return 1;
            if (i == 3) memcpy(gold_p11, lg, sizeof(gold_p11));
        }

        // Restore durable mark at pos 8, run W=8 verify with 3 matching prefix tokens + 5 diverged tail tokens
        if (!model_kimi_recurrent_mark(&mv, 8, true)) {
            fprintf(stderr, "FAIL: model_kimi_recurrent_mark(restore #1) failed\n");
            return 1;
        }
        int32_t vbatch[8] = { 19, 77, 144, 99, 88, 12, 65, 201 };
        if (!model_kimi_verify(&mv, vbatch, 8, 8) ||
            !model_kimi_recurrent_restore_row(&mv, 2)) {
            fprintf(stderr, "FAIL: model_kimi_verify / restore_row(2) failed\n");
            return 1;
        }
        float *lg_after_rb = model_forward(&mv, 23, 11);
        if (!lg_after_rb || max_abs_diff(lg_after_rb, gold_p11, V) != 0.0f) {
            fprintf(stderr, "FAIL: accepted-prefix (acc=3) KDA rollback != plain decode 0-ULP\n");
            return 1;
        }

        // Verify durable prompt mark (slot 10) survived the W=8 verify round intact!
        if (!model_kimi_recurrent_mark(&mv, 8, true)) {
            fprintf(stderr, "FAIL: durable prompt mark lost after W=8 verify round\n");
            return 1;
        }
        float *lg_mark = NULL;
        for (int i = 0; i < 4; i++) {
            lg_mark = model_forward(&mv, cont_gold[i], 8 + i);
            if (!lg_mark) return 1;
        }
        if (max_abs_diff(lg_mark, gold_p11, V) != 0.0f) {
            fprintf(stderr, "FAIL: durable prompt mark restore != plain decode 0-ULP\n");
            return 1;
        }
        model_free(&mv);
        fprintf(stderr, "ok: Accepted-prefix (acc=3/8) KDA rollback + durable slot-10 prompt mark == 0-ULP\n");
    }

    // 5. CED-MoE unnormalized prefix-mass cold-tail deferral check
    {
        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "0");
        (void)plat_setenv("RUNNER_KIMI_CED_THETA", "0.25");
        model_t mc;
        memset(&mc, 0, sizeof(mc));
        model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF };
        if (!model_load(&mc, gguf_bf16, &mp)) return 1;
        float *lg = model_forward_batch(&mc, seq, 8, 0, true);
        if (!lg) return 1;
        kimi_runtime_stats st;
        model_kimi_get_stats(&mc, &st);
        if (st.ced_deferred_slots == 0) {
            fprintf(stderr, "FAIL: expected CED-MoE to defer cold tail picks at theta=0.25\n");
            return 1;
        }
        model_free(&mc);
        km_test_unsetenv("RUNNER_KIMI_CED_THETA");
        fprintf(stderr, "ok: CED-MoE unnormalized cold-tail deferral active (%llu slots deferred)\n",
                (unsigned long long)st.ced_deferred_slots);

        // 5B. RUNNER_KIMI_ASYNC_IO=1 cold-read / deferral safety on CPU (and CUDA when present)
        (void)plat_setenv("RUNNER_KIMI_ASYNC_IO", "1");
        model_t ma;
        memset(&ma, 0, sizeof(ma));
        if (!model_load(&ma, gguf_bf16, &mp) || !model_forward_batch(&ma, seq, 6, 0, true)) {
            fprintf(stderr, "FAIL: RUNNER_KIMI_ASYNC_IO=1 CPU forward failed\n");
            return 1;
        }
        model_free(&ma);
#ifdef RUNNER_GPU_CUDA
        if (gpu_available(gname, sizeof(gname))) {
            model_t mag;
            memset(&mag, 0, sizeof(mag));
            model_params mpg = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_AUTO, .pcie_frac = 0.50f };
            if (!model_load(&mag, gguf_bf16, &mpg) || !model_forward_batch(&mag, seq, 6, 0, true)) {
                fprintf(stderr, "FAIL: RUNNER_KIMI_ASYNC_IO=1 CUDA forward failed\n");
                return 1;
            }
            model_free(&mag);
        }
#endif
        km_test_unsetenv("RUNNER_KIMI_ASYNC_IO");
    }

    // 6. Analytic vs central finite-difference LoRA gradient check across KDA + Gated DSA + SiTU + AttnRes
    {
        model_t mt;
        memset(&mt, 0, sizeof(mt));
        model_params mp = { .n_ctx = 64, .n_batch = 16, .n_threads = 2, .gpu_mode = GPU_OFF, .train = true };
        if (!model_load(&mt, gguf_bf16, &mp)) return 1;
        if (!model_lora_train_init(&mt, 2, 4.0f, 4242ULL)) {
            fprintf(stderr, "FAIL: model_lora_train_init on kimi\n");
            return 1;
        }
        // Populate non-zero B weights as well so both ga AND gb receive non-zero first-step gradients!
        uint64_t grng = 0x123456789ABCDEF0ULL;
        int nl = model_layer_count(&mt);
        for (int l = 0; l < nl; l++) {
            for (int s = 0; s < LW_SLOTS; s++) {
                struct lora_w *lw = &mt.lora[(size_t)l * LW_SLOTS + s];
                if (!lw->r) continue;
                gguf_tensor *bt = model_kimi_slot_base(&mt, l, s);
                if (!bt) continue;
                size_t na = (size_t)lw->r * (size_t)bt->ne[0];
                size_t nb = (size_t)bt->ne[1] * (size_t)lw->r;
                for (size_t i = 0; i < na; i++) lw->a[i] = rand_uniform(&grng, 0.08f);
                for (size_t i = 0; i < nb; i++) lw->b[i] = rand_uniform(&grng, 0.08f);
            }
        }

        int32_t ttoks[8] = { 17, 42, 99, 12, 201, 65, 88, 130 };
        float pos_w[7] = { 1.0f, 0.5f, 1.0f, 1.25f, 0.75f, 1.0f, 1.0f };
        model_lora_grad_zero(&mt);
        double loss0 = 0.0;
        if (!model_kimi_lora_backward(&mt, ttoks, 8, pos_w, &loss0) || !isfinite(loss0)) {
            fprintf(stderr, "FAIL: model_kimi_lora_backward failed\n");
            return 1;
        }

        const float eps_fd = 3e-3f;
        double max_rel = 0.0;
        int checked = 0;
        for (int l = 0; l < nl; l++) {
            static const int probe_slots[] = {
                LW_Q, LW_K, LW_V, LW_O, LW_ZGATE, LW_ALPHA, LW_BETA, LW_KVA, LW_GATE, LW_UP, LW_DOWN
            };
            for (size_t si = 0; si < sizeof(probe_slots) / sizeof(probe_slots[0]); si++) {
                int s = probe_slots[si];
                struct lora_w *lw = &mt.lora[(size_t)l * LW_SLOTS + s];
                if (!lw->r || !lw->ga || !lw->gb) continue;
                gguf_tensor *bt = model_kimi_slot_base(&mt, l, s);
                if (!bt) continue;
                for (int side = 0; side < 2; side++) {
                    size_t n_elem = (side == 0)
                                  ? ((size_t)lw->r * (size_t)bt->ne[0])
                                  : ((size_t)bt->ne[1] * (size_t)lw->r);
                    if (n_elem == 0) continue;
                    float *param = (side == 0) ? lw->a : lw->b;
                    const float *grad = (side == 0) ? lw->ga : lw->gb;
                    int idx = (int)((size_t)(l * 7 + s * 3 + side * 5) % n_elem);
                    float orig = param[idx];
                    double ana = (double)grad[idx];

                    param[idx] = orig + eps_fd;
                    double lp = 0.0;
                    float *lg_buf = (float *)malloc(7u * (size_t)V * sizeof(float));
                    if (!model_kimi_train_logits(&mt, ttoks, 7, lg_buf)) return 1;
                    for (int t = 0; t < 7; t++) {
                        const float *lt = lg_buf + (size_t)t * (size_t)V;
                        float mx = lt[0];
                        for (int v = 1; v < V; v++) if (lt[v] > mx) mx = lt[v];
                        double sm = 0.0;
                        for (int v = 0; v < V; v++) sm += exp((double)lt[v] - (double)mx);
                        lp += (double)pos_w[t] * (-((double)lt[ttoks[t + 1]] - (double)mx - log(sm)));
                    }

                    param[idx] = orig - eps_fd;
                    double lm = 0.0;
                    if (!model_kimi_train_logits(&mt, ttoks, 7, lg_buf)) return 1;
                    for (int t = 0; t < 7; t++) {
                        const float *lt = lg_buf + (size_t)t * (size_t)V;
                        float mx = lt[0];
                        for (int v = 1; v < V; v++) if (lt[v] > mx) mx = lt[v];
                        double sm = 0.0;
                        for (int v = 0; v < V; v++) sm += exp((double)lt[v] - (double)mx);
                        lm += (double)pos_w[t] * (-((double)lt[ttoks[t + 1]] - (double)mx - log(sm)));
                    }
                    free(lg_buf);
                    param[idx] = orig;

                    double num = (lp - lm) / (2.0 * (double)eps_fd);
                    double denom = fmax(0.1, fmax(fabs(ana), fabs(num)));
                    double rel = fabs(ana - num) / denom;
                    if (rel > max_rel) max_rel = rel;
                    if (rel > 5e-3) {
                        fprintf(stderr, "FAIL: LoRA grad mismatch L%d slot %d side %d: ana=%.8g num=%.8g rel=%.4g\n",
                                l, s, side, ana, num, rel);
                        return 1;
                    }
                    checked++;
                }
            }
        }
        model_free(&mt);
        fprintf(stderr, "ok: Analytic vs central-FD LoRA gradients matched across %d KDA/DSA/SiTU/AttnRes coordinates (max_rel=%.3g)\n",
                checked, max_rel);
    }

    // 7. Lossless 12-bit chunked rANS cold capsules (cold_rans=true):
    //    Verify 0-ULP bit-exact identity against uncompressed MXFP4 across CPU,
    //    O_DIRECT io_uring, DDR5 LRU, and sm_120 CUDA km_rans_decode_plane!
    {
        char gguf_rans[320];
        snprintf(gguf_rans, sizeof(gguf_rans), "%s/kimi_bf16_rans.gguf", tmp_dir);
        kimi_derive_opts orans = {
            .src_path = kimi_dir, .out_path = gguf_rans,
            .license = "Apache-2.0", .base_model = "moonshotai/Kimi-K3.1-Pro@test",
            .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
            .warm_quant = T_MXFP4, .hot_experts = 0, .n_threads = 4,
            .no_dspark = true, .cold_rans = true
        };
        if (kimi_derive_ingest(&orans) != 0) {
            fprintf(stderr, "FAIL: kimi_derive_ingest(cold_rans=true) failed\n");
            return 1;
        }
        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
        model_t mr;
        memset(&mr, 0, sizeof(mr));
        model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF };
        if (!model_load(&mr, gguf_rans, &mp)) {
            fprintf(stderr, "FAIL: model_load(CPU cold_rans)\n");
            return 1;
        }
        float *lg = model_forward_batch(&mr, seq, 10, 0, true);
        if (!lg || max_abs_diff(lg, cpu_prefill, V) != 0.0f) {
            fprintf(stderr, "FAIL: cold_rans CPU prefill != uncompressed MXFP4 (diff=%g)\n",
                    lg ? (double)max_abs_diff(lg, cpu_prefill, V) : -1.0);
            return 1;
        }
        for (int s = 0; s < 4; s++) {
            lg = model_forward(&mr, seq[10 + s], 10 + s);
            if (!lg || max_abs_diff(lg, cpu_dec[s], V) != 0.0f) {
                fprintf(stderr, "FAIL: cold_rans CPU decode[%d] != uncompressed MXFP4\n", s);
                return 1;
            }
        }
        model_free(&mr);

        bool ran_cuda_rans = false;
#ifdef RUNNER_GPU_CUDA
        if (gpu_available(gname, sizeof(gname))) {
            model_t mrg;
            memset(&mrg, 0, sizeof(mrg));
            model_params mpg = {
                .n_ctx = 128, .n_batch = 32, .n_threads = 4,
                .gpu_mode = GPU_AUTO, .pcie_frac = 0.50f
            };
            if (!model_load(&mrg, gguf_rans, &mpg) || !model_kimi_cuda(&mrg)) {
                fprintf(stderr, "FAIL: model_load(CUDA cold_rans)\n");
                return 1;
            }
            lg = model_forward_batch(&mrg, seq, 10, 0, true);
            float dr0 = max_abs_diff(lg, cpu_prefill, V);
            if (dr0 > 1e-4f || argmax_f32(lg, V) != argmax_f32(cpu_prefill, V)) {
                fprintf(stderr, "FAIL: cold_rans CUDA prefill max_diff=%g\n", (double)dr0);
                return 1;
            }
            for (int s = 0; s < 4; s++) {
                lg = model_forward(&mrg, seq[10 + s], 10 + s);
                float drs = max_abs_diff(lg, cpu_dec[s], V);
                if (drs > 1e-4f || argmax_f32(lg, V) != argmax_f32(cpu_dec[s], V)) {
                    fprintf(stderr, "FAIL: cold_rans CUDA decode[%d] max_diff=%g\n", s, (double)drs);
                    return 1;
                }
            }
            model_free(&mrg);
            ran_cuda_rans = true;
        }
#endif
        fprintf(stderr, "ok: Lossless 12-bit rANS cold capsules 0-ULP bit-exact on %s\n",
                ran_cuda_rans ? "CPU + CUDA" : "CPU");
    }

    // 8. T_Q3_K (256-block, 3.4375 bpw) + 1-plane chunked rANS (plane_mode=0)
    //    CPU == sm_120 CUDA km_rans_decode_plane(scatter_mode=0) + km_matvec_universal(T_Q3_K)
    {
        enum { Q3_ROWS = 64, Q3_COLS = 512, Q3_T = 4 };
        size_t q3_rb = ggml_row_size(T_Q3_K, Q3_COLS);
        size_t q3_tot = (size_t)Q3_ROWS * q3_rb; // 64 * 220 = 14,080 bytes
        uint8_t *q3_raw = (uint8_t *)malloc(q3_tot);
        uint64_t qrng = 0x51334B52414E53ULL;
        for (size_t off = 0; off + 110 <= q3_tot; off += 110) {
            // Biased hmask/qs distribution so 1-plane rANS compresses < 4K pages!
            memset(q3_raw + off, 0x00, 32);
            for (size_t j = 32; j < 108; j++)
                q3_raw[off + j] = (uint8_t)(splitmix64(&qrng) & 0x1Fu);
            q3_raw[off + 108] = 0x00;
            q3_raw[off + 109] = 0x2C; // FP16 d = 0.0625
        }
        size_t cap_max = ((32u + q3_tot) + 4095u) & ~(size_t)4095u;
        uint8_t *pkt = (uint8_t *)malloc(cap_max);
        size_t pkt_4k = km_rans_encode_capsule(q3_raw, q3_tot, T_Q3_K, pkt, cap_max);
        km_rans_hdr rh;
        memcpy(&rh, pkt, sizeof(rh));
        if (pkt_4k == 0 || rh.magic != KM_RANS_MAGIC_COMP || rh.plane_mode != 0u) {
            fprintf(stderr, "FAIL: expected compressed 1-plane KMR1 capsule for T_Q3_K (pkt_4k=%zu magic=0x%x mode=%u)\n",
                    pkt_4k, rh.magic, (unsigned)rh.plane_mode);
            return 1;
        }
        uint8_t *dec_cpu = (uint8_t *)calloc(1, q3_tot);
        if (!km_rans_decode_capsule_cpu(pkt, pkt_4k, q3_tot, dec_cpu, NULL) ||
            memcmp(dec_cpu, q3_raw, q3_tot) != 0) {
            fprintf(stderr, "FAIL: 1-plane rANS CPU decode mismatch on T_Q3_K\n");
            return 1;
        }

        float xq[Q3_T * Q3_COLS], y_cpu[Q3_T * Q3_ROWS];
        for (int i = 0; i < Q3_T * Q3_COLS; i++) xq[i] = rand_uniform(&qrng, 0.25f);
        const float *xptrs[Q3_T] = { xq, xq + Q3_COLS, xq + 2 * Q3_COLS, xq + 3 * Q3_COLS };
        for (int r = 0; r < Q3_ROWS; r++) {
            float outs[Q3_T];
            vec_dot_multi(T_Q3_K, q3_raw + (size_t)r * q3_rb, xptrs, Q3_T, Q3_COLS, outs);
            for (int t = 0; t < Q3_T; t++) y_cpu[t * Q3_ROWS + r] = outs[t];
        }
        double cpu_norm2 = 0.0;
        for (int i = 0; i < Q3_T * Q3_ROWS; i++) {
            if (!isfinite(y_cpu[i])) {
                fprintf(stderr, "FAIL: non-finite T_Q3_K CPU dot output\n");
                return 1;
            }
            cpu_norm2 += (double)y_cpu[i] * (double)y_cpu[i];
        }
        if (!(cpu_norm2 > 0.0)) {
            fprintf(stderr, "FAIL: zero T_Q3_K CPU dot output\n");
            return 1;
        }

        // Negative controls in isolated buffers: corrupted terminal state & malformed chunk offset
        uint8_t *bad_pkt = (uint8_t *)malloc(pkt_4k);
        memcpy(bad_pkt, pkt, pkt_4k);
        bad_pkt[rh.plane0_off + 540u] ^= 0x5Au;
        {
            uint8_t *bad_dst = (uint8_t *)calloc(1, q3_tot);
            if (km_rans_decode_capsule_cpu(bad_pkt, pkt_4k, q3_tot, bad_dst, NULL)) {
                fprintf(stderr, "FAIL: expected corrupted rANS payload to be rejected\n");
                return 1;
            }
            uint8_t *bad_hdr = (uint8_t *)malloc(pkt_4k);
            memcpy(bad_hdr, pkt, pkt_4k);
            uint32_t bad_off = 0x7FFFFFFFu;
            memcpy(bad_hdr + rh.plane0_off + 524u, &bad_off, 4u);
            uint32_t dummy_nc = 0;
            if (km_rans_validate_plane_hdr(bad_hdr + rh.plane0_off,
                                           (size_t)(rh.comp_bytes - rh.plane0_off),
                                           rh.plane0_len, &dummy_nc)) {
                fprintf(stderr, "FAIL: expected out-of-bounds rANS chunk offset to be rejected\n");
                return 1;
            }
            free(bad_hdr);
            free(bad_dst);
        }

#ifdef RUNNER_GPU_CUDA
        if (gpu_available(gname, sizeof(gname))) {
            float y_gpu[Q3_T * Q3_ROWS];
            gpu_kimi *gk = gpu_kimi_open();
            if (!gk) { fprintf(stderr, "FAIL: gpu_kimi_open in Test 8\n"); return 1; }
            uint64_t d_pkt = 0, d_w = 0, d_x = 0, d_y = 0, d_err = 0, d_bad_w = 0;
            if (!gpu_kimi_alloc(gk, &d_pkt,   pkt_4k) ||
                !gpu_kimi_alloc(gk, &d_w,     q3_tot) ||
                !gpu_kimi_alloc(gk, &d_bad_w, q3_tot) ||
                !gpu_kimi_alloc(gk, &d_x,     sizeof(xq)) ||
                !gpu_kimi_alloc(gk, &d_y,     sizeof(y_gpu)) ||
                !gpu_kimi_alloc(gk, &d_err,   sizeof(int))) {
                fprintf(stderr, "FAIL: gpu_kimi_alloc in Test 8\n");
                return 1;
            }
            // Device negative control: flipped rANS payload byte must flag d_err != 0
            if (!gpu_kimi_memset_zero(gk, d_err, sizeof(int)) ||
                !gpu_kimi_htod(gk, d_pkt, bad_pkt, pkt_4k)) {
                fprintf(stderr, "FAIL: gpu_kimi_htod(bad_pkt) in Test 8\n");
                return 1;
            }
            uint64_t p0_ptr = d_pkt + (uint64_t)rh.plane0_off;
            uint32_t raw_u32 = rh.plane0_len;
            uint32_t n_chunks = (raw_u32 + 4095u) >> 12;
            int smode = 0;
            void *bargs[] = { &p0_ptr, &raw_u32, &n_chunks, &smode, &d_bad_w, &d_err };
            int bad_err = 0;
            if (!gpu_kimi_launch(gk, GPU_KIMI_K_RANS_DECODE_PLANE, (n_chunks + 127u) / 128u,
                                 1u, 1u, 128u, 1u, 1u, 0u, 0, bargs) ||
                !gpu_kimi_dtoh(gk, &bad_err, d_err, sizeof(bad_err)) ||
                bad_err == 0) {
                fprintf(stderr, "FAIL: expected GPU rANS terminal-state error on corrupted stream (got %d)\n", bad_err);
                return 1;
            }

            // Positive GPU decode into isolated d_w buffer
            if (!gpu_kimi_memset_zero(gk, d_err, sizeof(int)) ||
                !gpu_kimi_htod(gk, d_pkt, pkt, pkt_4k) ||
                !gpu_kimi_htod(gk, d_x,   xq,  sizeof(xq))) {
                fprintf(stderr, "FAIL: gpu_kimi_htod in Test 8\n");
                return 1;
            }
            void *rargs[] = { &p0_ptr, &raw_u32, &n_chunks, &smode, &d_w, &d_err };
            int ok_err = -1;
            if (!gpu_kimi_launch(gk, GPU_KIMI_K_RANS_DECODE_PLANE, (n_chunks + 127u) / 128u,
                                 1u, 1u, 128u, 1u, 1u, 0u, 0, rargs) ||
                !gpu_kimi_dtoh(gk, &ok_err, d_err, sizeof(ok_err)) ||
                ok_err != 0) {
                fprintf(stderr, "FAIL: GPU_KIMI_K_RANS_DECODE_PLANE(mode=0) err=%d\n", ok_err);
                return 1;
            }
            uint8_t *dec_gpu = (uint8_t *)calloc(1, q3_tot);
            if (!gpu_kimi_dtoh(gk, dec_gpu, d_w, q3_tot) ||
                memcmp(dec_gpu, q3_raw, q3_tot) != 0) {
                fprintf(stderr, "FAIL: GPU 1-plane rANS decode mismatch\n");
                return 1;
            }
            free(dec_gpu);

            int wt = T_Q3_K, cols = Q3_COLS, rows = Q3_ROWS, nt = Q3_T;
            float beta = 0.0f;
            void *margs[] = { &d_w, &wt, &d_x, &cols, &d_y, &rows, &cols, &rows, &nt, &beta };
            if (!gpu_kimi_launch(gk, GPU_KIMI_K_MATVEC_UNIVERSAL, (unsigned)((rows + 3) / 4),
                                 1u, 1u, 128u, 1u, 1u, 0u, 0, margs) ||
                !gpu_kimi_dtoh(gk, y_gpu, d_y, sizeof(y_gpu))) {
                fprintf(stderr, "FAIL: GPU_KIMI_K_MATVEC_UNIVERSAL(T_Q3_K)\n");
                return 1;
            }
            float dq3 = max_abs_diff(y_gpu, y_cpu, Q3_T * Q3_ROWS);
            if (!isfinite(dq3) || dq3 > 1e-4f) {
                fprintf(stderr, "FAIL: T_Q3_K CUDA vs CPU max_diff=%g\n", (double)dq3);
                return 1;
            }
            gpu_kimi_free_ptr(gk, d_err);
            gpu_kimi_free_ptr(gk, d_bad_w);
            gpu_kimi_free_ptr(gk, d_pkt);
            gpu_kimi_free_ptr(gk, d_w);
            gpu_kimi_free_ptr(gk, d_x);
            gpu_kimi_free_ptr(gk, d_y);
            gpu_kimi_close(gk);
            fprintf(stderr, "ok: T_Q3_K + 1-plane rANS CUDA == CPU (0-byte rANS diff, matvec max_diff=%.3g)\n",
                    (double)dq3);
        } else
#endif
        {
            fprintf(stderr, "ok: T_Q3_K + 1-plane rANS CPU roundtrip verified\n");
        }
        free(bad_pkt);
        free(dec_cpu);
        free(pkt);
        free(q3_raw);
    }

    // 9. Multipart split-GGUF (<stem>-00001-of-000NN.gguf) + Kimi K3.1-Pro License
    //    compliance + per-shard O_DIRECT io_uring == single-file 0-ULP bit-exact!
    {
        char lic_f[512];
        snprintf(lic_f, sizeof(lic_f), "%s/LICENSE", kimi_dir);
        FILE *fl = plat_fopen(lic_f, "wb");
        if (!fl) return 1;
        fprintf(fl, "Kimi K3.1-Pro License\nCopyright (c) 2026 Moonshot AI\n");
        fclose(fl);

        char split_out[512];
        snprintf(split_out, sizeof(split_out), "%s/kimi_split.gguf", tmp_dir);
        kimi_derive_opts osplit = {
            .src_path = kimi_dir, .out_path = split_out,
            .license = NULL, // verify default -> "other" + "kimi-k3.1-pro" + .LICENSE.md!
            .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
            .warm_quant = T_MXFP4, .hot_experts = 0, .n_threads = 4,
            .no_dspark = true, .cold_rans = true,
            .split_max_bytes = 36000ULL // forces >= 3 shards with cold bundles on separate shards!
        };
        if (kimi_derive_ingest(&osplit) != 0) {
            fprintf(stderr, "FAIL: kimi_derive_ingest(split_max_bytes) failed\n");
            return 1;
        }
        // Locate kimi_split-00001-of-000NN.gguf
        char p1[512] = "";
        int found_n = 0;
        for (int np = 2; np <= 64; np++) {
            char cand[512];
            snprintf(cand, sizeof(cand), "%s/kimi_split-00001-of-%05d.gguf", tmp_dir, np);
            if (plat_file_readable(cand)) {
                snprintf(p1, sizeof(p1), "%s", cand);
                found_n = np;
                break;
            }
        }
        if (found_n < 2) {
            fprintf(stderr, "FAIL: expected >= 2 multipart shards for kimi_split\n");
            return 1;
        }
        char lic_sidecar[576];
        snprintf(lic_sidecar, sizeof(lic_sidecar), "%s.LICENSE.md", p1);
        if (!plat_file_readable(lic_sidecar)) {
            fprintf(stderr, "FAIL: expected %s to be emitted verbatim\n", lic_sidecar);
            return 1;
        }

        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "0"); // force cold O_DIRECT io_uring across shard FDs!
        model_t ms;
        memset(&ms, 0, sizeof(ms));
        model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF };
        if (!model_load(&ms, p1, &mp)) {
            fprintf(stderr, "FAIL: model_load(multipart split GGUF)\n");
            return 1;
        }
        const char *glic = gguf_get_str(&ms.gf, "general.license", "");
        const char *glic_nm = gguf_get_str(&ms.gf, "general.license.name", "");
        if (strcmp(glic, "other") != 0 || strcmp(glic_nm, "kimi-k3.1-pro") != 0) {
            fprintf(stderr, "FAIL: unexpected license metadata (%s / %s)\n", glic, glic_nm);
            return 1;
        }
        float *lg = model_forward_batch(&ms, seq, 10, 0, true);
        if (!lg || max_abs_diff(lg, cpu_prefill, V) != 0.0f) {
            fprintf(stderr, "FAIL: multipart split GGUF prefill != single-file 0-ULP\n");
            return 1;
        }
        for (int s = 0; s < 4; s++) {
            lg = model_forward(&ms, seq[10 + s], 10 + s);
            if (!lg || max_abs_diff(lg, cpu_dec[s], V) != 0.0f) {
                fprintf(stderr, "FAIL: multipart split GGUF decode[%d] != single-file 0-ULP\n", s);
                return 1;
            }
        }
        kimi_runtime_stats st;
        model_kimi_get_stats(&ms, &st);
        if (st.nvme_cold_reads == 0) {
            fprintf(stderr, "FAIL: expected cold O_DIRECT io_uring reads across multipart shards\n");
            return 1;
        }
        model_free(&ms);

        // Also test fixed-offset single-pass shard-grouped multi-FD writer (!cold_rans)!
        char split_fix[512];
        snprintf(split_fix, sizeof(split_fix), "%s/kimi_split_fix.gguf", tmp_dir);
        kimi_derive_opts osfix = osplit;
        osfix.out_path  = split_fix;
        osfix.cold_rans = false;
        if (kimi_derive_ingest(&osfix) != 0) {
            fprintf(stderr, "FAIL: kimi_derive_ingest(split fixed-offset) failed\n");
            return 1;
        }
        char pf1[512] = "";
        for (int np = 2; np <= 64; np++) {
            char cand[512];
            snprintf(cand, sizeof(cand), "%s/kimi_split_fix-00001-of-%05d.gguf", tmp_dir, np);
            if (plat_file_readable(cand)) { snprintf(pf1, sizeof(pf1), "%s", cand); break; }
        }
        if (!pf1[0]) {
            fprintf(stderr, "FAIL: expected multipart shards for kimi_split_fix\n");
            return 1;
        }
        memset(&ms, 0, sizeof(ms));
        if (!model_load(&ms, pf1, &mp)) return 1;
        lg = model_forward_batch(&ms, seq, 10, 0, true);
        if (!lg || max_abs_diff(lg, cpu_prefill, V) != 0.0f) {
            fprintf(stderr, "FAIL: fixed-offset multipart split GGUF prefill != 0-ULP\n");
            return 1;
        }
        for (int s = 0; s < 4; s++) {
            lg = model_forward(&ms, seq[10 + s], 10 + s);
            if (!lg || max_abs_diff(lg, cpu_dec[s], V) != 0.0f) {
                fprintf(stderr, "FAIL: fixed-offset multipart split GGUF decode[%d] != 0-ULP\n", s);
                return 1;
            }
        }
        model_free(&ms);
        // Verify --protect-spine rejects sub-Q6_K bulk spine and embedding/head overrides!
        {
            char out_ps[576];
            snprintf(out_ps, sizeof(out_ps), "%s/kimi_ps_bad.gguf", tmp_dir);
            kimi_derive_opts ops_dq = {
                .src_path = kimi_dir, .out_path = out_ps, .license = "Apache-2.0",
                .dense_quant = T_Q4_K, .embd_quant = T_Q8_0, .gate_quant = T_Q8_0,
                .warm_quant = T_IQ3_XXS, .hot_experts = 0, .n_threads = 2,
                .no_dspark = true, .protect_spine = true
            };
            kimi_derive_opts ops_eq = ops_dq;
            ops_eq.dense_quant = T_Q6_K;
            ops_eq.embd_quant  = T_Q4_K;
            if (kimi_derive_ingest(&ops_dq) == 0 || kimi_derive_ingest(&ops_eq) == 0) {
                fprintf(stderr, "FAIL: expected --protect-spine to reject < q6_k spine or embd override\n");
                return 1;
            }
        }
#ifndef _WIN32
        // Verify unmarked pre-existing scratch shard survives streaming ingest close untouched!
        {
            char meta_dir[512], scr_dir[512], src_st[576], dst_st[576], out_scr[576], cp_buf[4096];
            snprintf(meta_dir, sizeof(meta_dir), "%s/stream_meta", tmp_dir);
            snprintf(scr_dir,  sizeof(scr_dir),  "%s/stream_scr",  tmp_dir);
            (void)plat_mkdir_exist_ok(meta_dir);
            (void)plat_mkdir_exist_ok(scr_dir);
            const char *mfiles[3] = { "config.json", "tiktoken.model", "tokenizer_config.json" };
            for (int mi = 0; mi < 3; mi++) {
                char s_p[576], d_p[576];
                snprintf(s_p, sizeof(s_p), "%s/%s", kimi_dir, mfiles[mi]);
                snprintf(d_p, sizeof(d_p), "%s/%s", meta_dir, mfiles[mi]);
                FILE *fi = plat_fopen(s_p, "rb"), *fo = plat_fopen(d_p, "wb");
                if (!fi || !fo) return 1;
                size_t nr;
                while ((nr = fread(cp_buf, 1, sizeof(cp_buf), fi)) > 0) (void)fwrite(cp_buf, 1, nr, fo);
                fclose(fi); fclose(fo);
            }
            snprintf(src_st, sizeof(src_st), "%s/model.safetensors", kimi_dir);
            snprintf(dst_st, sizeof(dst_st), "%s/model.safetensors", scr_dir);
            {
                FILE *fi = plat_fopen(src_st, "rb"), *fo = plat_fopen(dst_st, "wb");
                if (!fi || !fo) return 1;
                size_t nr;
                while ((nr = fread(cp_buf, 1, sizeof(cp_buf), fi)) > 0) (void)fwrite(cp_buf, 1, nr, fo);
                fclose(fi); fclose(fo);
            }
            snprintf(out_scr, sizeof(out_scr), "%s/kimi_scr_keep.gguf", tmp_dir);
            kimi_derive_opts oscr = {
                .src_path = meta_dir, .out_path = out_scr,
                .stream_repo = "moonshotai/Kimi-K3.1-Pro", .scratch_dir = scr_dir,
                .license = "Apache-2.0", .dense_quant = T_BF16, .embd_quant = T_BF16,
                .gate_quant = T_BF16, .warm_quant = T_MXFP4, .hot_experts = 0,
                .n_threads = 2, .no_dspark = true
            };
            if (kimi_derive_ingest(&oscr) != 0 || !plat_file_readable(dst_st)) {
                fprintf(stderr, "FAIL: unmarked pre-existing scratch shard was deleted or ingest failed\n");
                return 1;
            }
        }
#endif
        fprintf(stderr, "ok: Multipart %d-shard split-GGUF (rANS + single-pass fixed-offset) + kimi-k3.1-pro license + per-shard cold streamer == 0-ULP\n",
                found_n);
    }

    // 10. Layer-Major Prefill (N = 24 > 16) 0-ULP parity vs sequential T = 8 chunks (CPU + CUDA)
    //     and RUNNER_KIMI_WORKSET (KMWS0001) atomic save, reload, startup pre-warm & NaN/corrupt resilience
    {
        int32_t lm_seq[25] = {
            17, 42, 99, 12, 201, 65, 88, 130, 7, 54, 19, 77,
            144, 23, 5, 180, 31, 112, 240, 61, 93, 15, 208, 49, 121
        };
        float *ref_rows = (float *)malloc(24u * (size_t)V * sizeof(float));
        float  ref_next[264];
        if (!ref_rows) return 1;

        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
        {
            model_t m_seq;
            memset(&m_seq, 0, sizeof(m_seq));
            model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&m_seq, gguf_bf16, &mp)) return 1;
            for (int c = 0; c < 3; c++) {
                if (!model_kimi_forward(&m_seq, lm_seq + c * 8, 8, c * 8, true, true)) return 1;
                for (int r = 0; r < 8; r++) {
                    const float * src_r = model_kimi_row(&m_seq, r);
                    if (!src_r) return 1;
                    memcpy(ref_rows + (size_t)(c * 8 + r) * (size_t)V, src_r, (size_t)V * sizeof(float));
                }
            }
            float *lg24 = model_forward(&m_seq, lm_seq[24], 24);
            if (!lg24) return 1;
            memcpy(ref_next, lg24, sizeof(ref_next));
            model_free(&m_seq);
        }

        char ws_path[576];
        snprintf(ws_path, sizeof(ws_path), "%s/workset_test.kmws", tmp_dir);
        (void)plat_remove(ws_path);
        (void)plat_setenv("RUNNER_KIMI_WORKSET", ws_path);
        // Pre-create a decoy <ws_path>.tmp file to verify KMWS atomic save uses an exclusive
        // unique sibling temporary file rather than clobbering a shared <path>.tmp!
        char decoy_tmp[600];
        snprintf(decoy_tmp, sizeof(decoy_tmp), "%s.tmp", ws_path);
        {
            FILE *dfp = plat_fopen(decoy_tmp, "wb");
            if (!dfp || fwrite("DECOY", 1, 5, dfp) != 5) return 1;
            fclose(dfp);
        }
        {
            model_t m_lm;
            memset(&m_lm, 0, sizeof(m_lm));
            model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&m_lm, gguf_bf16, &mp)) return 1;
            float *last_lm = model_kimi_forward(&m_lm, lm_seq, 24, 0, true, true);
            if (!last_lm) return 1;
            for (int r = 0; r < 24; r++) {
                const float * cand_r = model_kimi_row(&m_lm, r);
                if (!cand_r || max_abs_diff(cand_r, ref_rows + (size_t)r * (size_t)V, V) != 0.0f) {
                    fprintf(stderr, "FAIL: Layer-Major CPU row %d != chunked forward (diff=%g)\n",
                            r, cand_r ? (double)max_abs_diff(cand_r, ref_rows + (size_t)r * (size_t)V, V) : -1.0);
                    return 1;
                }
            }
            float *lg24 = model_forward(&m_lm, lm_seq[24], 24);
            if (!lg24 || max_abs_diff(lg24, ref_next, V) != 0.0f) {
                fprintf(stderr, "FAIL: post-Layer-Major KDA/DSA decode state != chunked forward (diff=%g)\n",
                        lg24 ? (double)max_abs_diff(lg24, ref_next, V) : -1.0);
                return 1;
            }
            model_free(&m_lm);
        }
        if (!plat_file_readable(ws_path)) {
            fprintf(stderr, "FAIL: RUNNER_KIMI_WORKSET did not persist %s on model_free\n", ws_path);
            return 1;
        }
        {
            size_t dlen = 0;
            char *dbuf = plat_read_file(decoy_tmp, 64, &dlen);
            if (!dbuf || dlen != 5 || memcmp(dbuf, "DECOY", 5) != 0) {
                fprintf(stderr, "FAIL: KMWS save clobbered shared %s instead of unique sibling temp\n", decoy_tmp);
                free(dbuf);
                return 1;
            }
            free(dbuf);
            (void)plat_remove(decoy_tmp);
        }

        // Reload with persisted KMWS0001 workset + explicit positive LRU capacity (deterministic on low-RAM CI!)
        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
        {
            model_t m_ws;
            memset(&m_ws, 0, sizeof(m_ws));
            model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&m_ws, gguf_bf16, &mp)) return 1;
            float *lg0 = model_forward(&m_ws, lm_seq[0], 0);
            kimi_runtime_stats wst;
            model_kimi_get_stats(&m_ws, &wst);
            if (!lg0 || max_abs_diff(lg0, ref_rows, V) != 0.0f || wst.ddr5_lru_hits == 0) {
                fprintf(stderr, "FAIL: KMWS0001 startup pre-warm failed (diff=%g, lru_hits=%llu)\n",
                        lg0 ? (double)max_abs_diff(lg0, ref_rows, V) : -1.0,
                        (unsigned long long)wst.ddr5_lru_hits);
                return 1;
            }
            model_free(&m_ws);
        }

        // Reject overly-long truncated RUNNER_KIMI_WORKSET path
        {
            char long_ws[1040];
            memset(long_ws, 'a', 1000);
            long_ws[1000] = '\0';
            (void)plat_setenv("RUNNER_KIMI_WORKSET", long_ws);
            model_t m_long;
            memset(&m_long, 0, sizeof(m_long));
            model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (model_load(&m_long, gguf_bf16, &mp)) {
                fprintf(stderr, "FAIL: expected overly-long RUNNER_KIMI_WORKSET path to be refused\n");
                model_free(&m_long);
                return 1;
            }
            (void)plat_setenv("RUNNER_KIMI_WORKSET", ws_path);
        }

        // Corrupt / NaN workset resilience: overwrite floats with NaN/-Inf, verify finite 0-ULP load
        {
            FILE *cfp = plat_fopen(ws_path, "r+b");
            if (!cfp) return 1;
            uint32_t bad_bits[4] = { 0x7FC00001u, 0xFF800000u, 0x7F800000u, 0xFFFFFFFFu };
            (void)fseek(cfp, 16, SEEK_SET);
            (void)fwrite(bad_bits, sizeof(uint32_t), 4, cfp);
            fclose(cfp);

            model_t m_bad;
            memset(&m_bad, 0, sizeof(m_bad));
            model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&m_bad, gguf_bf16, &mp)) return 1;
            float *lg0 = model_forward(&m_bad, lm_seq[0], 0);
            if (!lg0 || max_abs_diff(lg0, ref_rows, V) != 0.0f) {
                fprintf(stderr, "FAIL: NaN/Inf KMWS0001 sanitization failed\n");
                return 1;
            }
            model_free(&m_bad);
        }
        (void)plat_setenv("RUNNER_KIMI_WORKSET", "");

        // Deterministic kimi_compute_fit_plan checks: low-RAM auto-LRU=0, batch/context scratch scaling,
        // and horizontal VRAM placement parity
        {
            km_test_unsetenv("RUNNER_KIMI_LRU_EXPERTS");
            gguf_file gf_fit;
            memset(&gf_fit, 0, sizeof(gf_fit));
            if (!gguf_open(&gf_fit, gguf_dsp)) return 1;
            kimi_shape s_fit;
            char why_fit[256] = "";
            if (kimi_validate_gguf_header(&gf_fit, &s_fit, -1, true, why_fit, sizeof(why_fit)) != 0) {
                gguf_close(&gf_fit);
                return 1;
            }
            kimi_fit_plan p_low, p_b16, p_b2048, p_gpu_zero, p_gpu_tiny, p_gpu_mid;
            const uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
            kimi_compute_fit_plan(&s_fit, 256, 32, 4, 1, true, false, 0, 6ULL * GiB, &p_low);
            kimi_compute_fit_plan(&s_fit, 2048, 16, 4, 1, true, false, 0, 16ULL * GiB, &p_b16);
            kimi_compute_fit_plan(&s_fit, 2048, 2048, 4, 1, true, false, 0, 16ULL * GiB, &p_b2048);
            kimi_compute_fit_plan(&s_fit, 256, 32, 4, 1, true, true, 0ULL, 16ULL * GiB, &p_gpu_zero);
            kimi_compute_fit_plan(&s_fit, 256, 32, 4, 1, true, true, 64ULL * 1024ULL * 1024ULL, 16ULL * GiB, &p_gpu_tiny);
            kimi_compute_fit_plan(&s_fit, 256, 32, 4, 1, true, true, 2ULL * GiB, 16ULL * GiB, &p_gpu_mid);

            // Also verify model_kimi_fit_print JSON reports host plan / null device when RUNNER_KIMI_VRAM_MIB=128
            (void)plat_setenv("RUNNER_KIMI_VRAM_MIB", "128");
            model_params mp_fit = { .n_ctx = 256, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_AUTO };
            fj fjw;
            fj_begin(&fjw, gguf_dsp);
            (void)model_kimi_fit_print(&gf_fit, gguf_dsp, 256, &mp_fit, 1, &fjw);
            fj_finish(&fjw);
            bool json_host_ok = fjw.b.s && !fjw.b.failed &&
                                strstr(fjw.b.s, "\"plan\":\"host\"") != NULL &&
                                strstr(fjw.b.s, "\"device\":null") != NULL;
            free(fjw.b.s);
            km_test_unsetenv("RUNNER_KIMI_VRAM_MIB");
            gguf_close(&gf_fit);

            if (!json_host_ok) {
                fprintf(stderr, "FAIL: expected RUNNER_KIMI_VRAM_MIB=128 fit JSON to report host plan & device:null\n");
                return 1;
            }
            if (p_low.ddr5_lru_per_layer != 0 || p_low.ram_exps_lru != 0ULL) {
                fprintf(stderr, "FAIL: expected 0 auto-LRU slots under 6 GiB RAM budget\n");
                return 1;
            }
            if (p_b16.ddr5_lru_per_layer <= 0 ||
                p_b2048.ram_worker_scratch <= p_b16.ram_worker_scratch) {
                fprintf(stderr, "FAIL: expected Layer-Major batch=2048 scratch > batch=16 scratch (%llu vs %llu)\n",
                        (unsigned long long)p_b2048.ram_worker_scratch,
                        (unsigned long long)p_b16.ram_worker_scratch);
                return 1;
            }
            if (p_gpu_zero.use_gpu || p_gpu_zero.vram_total != 0ULL ||
                p_gpu_tiny.use_gpu || p_gpu_tiny.vram_total != 0ULL || p_gpu_tiny.vram_spine_layers != 0) {
                fprintf(stderr, "FAIL: expected 0/64 MiB VRAM budget below reserve to fall back cleanly to host\n");
                return 1;
            }
            if (!p_gpu_mid.use_gpu || p_gpu_mid.vram_total > 2ULL * GiB ||
                p_gpu_mid.vram_spine == 0ULL || p_gpu_mid.vram_dspark == 0ULL) {
                fprintf(stderr, "FAIL: expected 2 GiB VRAM horizontal fit plan to pack spine + DSpark within budget\n");
                return 1;
            }
            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
        }

        bool ran_cuda_lm = false;
#ifdef RUNNER_GPU_CUDA
        if (gpu_available(gname, sizeof(gname))) {
            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
            model_t m_lmg;
            memset(&m_lmg, 0, sizeof(m_lmg));
            model_params mpg = {
                .n_ctx = 128, .n_batch = 32, .n_threads = 4,
                .gpu_mode = GPU_AUTO, .pcie_frac = 0.50f, .no_mtp = true
            };
            if (!model_load(&m_lmg, gguf_bf16, &mpg) || !model_kimi_cuda(&m_lmg)) {
                fprintf(stderr, "FAIL: model_load(CUDA Layer-Major)\n");
                return 1;
            }
            if (!model_kimi_forward(&m_lmg, lm_seq, 24, 0, true, true)) return 1;
            for (int r = 0; r < 24; r++) {
                const float *cand_r = model_kimi_row(&m_lmg, r);
                float dr = cand_r ? max_abs_diff(cand_r, ref_rows + (size_t)r * (size_t)V, V) : 1.0f;
                if (dr > 1e-4f || argmax_f32(cand_r, V) != argmax_f32(ref_rows + (size_t)r * (size_t)V, V)) {
                    fprintf(stderr, "FAIL: CUDA Layer-Major row %d mismatch (max_diff=%g)\n", r, (double)dr);
                    return 1;
                }
            }
            float *lg24 = model_forward(&m_lmg, lm_seq[24], 24);
            float d24 = lg24 ? max_abs_diff(lg24, ref_next, V) : 1.0f;
            if (d24 > 1e-4f || argmax_f32(lg24, V) != argmax_f32(ref_next, V)) {
                fprintf(stderr, "FAIL: CUDA post-Layer-Major decode mismatch (max_diff=%g)\n", (double)d24);
                return 1;
            }
            model_free(&m_lmg);
            ran_cuda_lm = true;
        }
#endif
        free(ref_rows);
        fprintf(stderr, "ok: Layer-Major prefill (N=24) == chunked forward 0-ULP (%s) + KMWS0001 workset pre-warm & NaN resilience\n",
                ran_cuda_lm ? "CPU + CUDA" : "CPU");
    }

    // 11. Multi-Wave (>128 unique cold misses: 148 experts = 2 hot + 2 LRU + 144 cold misses)
    //     uring_stage_buf & rans_unpack_buf wave recycling + early/late CUDA->CPU fallback parity
    {
        char mw_dir[576], mw_raw[576], mw_rans[576];
        snprintf(mw_dir,  sizeof(mw_dir),  "%s/mw_ckpt",      tmp_dir);
        snprintf(mw_raw,  sizeof(mw_raw),  "%s/mw_raw.gguf",  tmp_dir);
        snprintf(mw_rans, sizeof(mw_rans), "%s/mw_rans.gguf", tmp_dir);
        if (!build_synthetic_multiwave_kimi(kimi_dir, mw_dir)) {
            fprintf(stderr, "FAIL: build_synthetic_multiwave_kimi failed\n");
            return 1;
        }
        kimi_derive_opts omw = {
            .src_path = mw_dir, .out_path = mw_raw, .license = "Apache-2.0",
            .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
            .warm_quant = T_MXFP4, .hot_experts = 2, .n_threads = 4,
            .no_dspark = true, .cold_rans = false
        };
        if (kimi_derive_ingest(&omw) != 0) {
            fprintf(stderr, "FAIL: kimi_derive_ingest(mw_raw) failed\n");
            return 1;
        }
        omw.out_path  = mw_rans;
        omw.cold_rans = true;
        if (kimi_derive_ingest(&omw) != 0) {
            fprintf(stderr, "FAIL: kimi_derive_ingest(mw_rans) failed\n");
            return 1;
        }

        int32_t mw_seq[24];
        for (int i = 0; i < 24; i++) mw_seq[i] = 10 + (i % 16);

        bool ran_cuda_mw = false;
        const char *mw_paths[2] = { mw_raw, mw_rans };
        for (int ri = 0; ri < 2; ri++) {
            float *ref16 = (float *)malloc(16u * (size_t)V * sizeof(float));
            float *ref24 = (float *)malloc(24u * (size_t)V * sizeof(float));
            if (!ref16 || !ref24) return 1;

            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
            {
                model_t mc;
                memset(&mc, 0, sizeof(mc));
                model_params mp = { .n_ctx = 64, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
                if (!model_load(&mc, mw_paths[ri], &mp)) return 1;
                // Reference 3x8 chunked forward for 24 tokens
                for (int c = 0; c < 3; c++) {
                    if (!model_kimi_forward(&mc, mw_seq + c * 8, 8, c * 8, true, true)) return 1;
                    for (int r = 0; r < 8; r++)
                        memcpy(ref24 + (size_t)(c * 8 + r) * (size_t)V, model_kimi_row(&mc, r), (size_t)V * sizeof(float));
                }
                model_free(&mc);
            }
            float ref_next16[264], ref_next17[264];
            {
                model_t m16;
                memset(&m16, 0, sizeof(m16));
                model_params mp = { .n_ctx = 64, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
                if (!model_load(&m16, mw_paths[ri], &mp)) return 1;
                if (!model_kimi_forward(&m16, mw_seq, 16, 0, true, true)) return 1;
                kimi_runtime_stats st16;
                model_kimi_get_stats(&m16, &st16);
                if (st16.nvme_cold_reads <= 128) {
                    fprintf(stderr, "FAIL: expected >128 unique cold misses in T=16 multi-wave fixture, got %llu\n",
                            (unsigned long long)st16.nvme_cold_reads);
                    return 1;
                }
                for (int r = 0; r < 16; r++)
                    memcpy(ref16 + (size_t)r * (size_t)V, model_kimi_row(&m16, r), (size_t)V * sizeof(float));
                if (max_abs_diff(ref16, ref24, 16 * V) != 0.0f) {
                    fprintf(stderr, "FAIL: multi-wave T=16 CPU != 2x8 CPU (rans=%d)\n", ri);
                    return 1;
                }
                float *lg16 = model_forward(&m16, mw_seq[0], 16);
                if (!lg16) return 1;
                memcpy(ref_next16, lg16, sizeof(ref_next16));
                float *lg17 = model_forward(&m16, mw_seq[14], 17);
                if (!lg17) return 1;
                memcpy(ref_next17, lg17, sizeof(ref_next17));
                model_free(&m16);
            }
            // Verify synchronous CPU decode (both raw & rANS) admits misses into DDR5 LRU and hits on repeat!
            {
                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "32");
                model_t msync;
                memset(&msync, 0, sizeof(msync));
                model_params mp = { .n_ctx = 64, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
                if (!model_load(&msync, mw_paths[ri], &mp)) return 1;
                if (!model_forward(&msync, mw_seq[14], 0)) return 1;
                kimi_runtime_stats sb, sa;
                model_kimi_get_stats(&msync, &sb);
                if (!model_forward(&msync, mw_seq[14], 1)) return 1;
                model_kimi_get_stats(&msync, &sa);
                if (sa.ddr5_lru_hits <= sb.ddr5_lru_hits) {
                    fprintf(stderr, "FAIL: synchronous CPU decode did not hit DDR5 LRU on repeat (rans=%d, %llu -> %llu)\n",
                            ri, (unsigned long long)sb.ddr5_lru_hits, (unsigned long long)sa.ddr5_lru_hits);
                    return 1;
                }
                model_free(&msync);
            }
            // Exercise RUNNER_KIMI_ASYNC_IO=1 + synchronous pread + full LRU=148 across >128 misses:
            // - Early Wave-0 token mw_seq[0] at pos=16 must stay 0-ULP (never polluted by Wave-1 slot reuse)
            // - Final-wave token mw_seq[14] at pos=17 must BOTH hit DDR5 LRU AND stay 0-ULP!
            {
                (void)plat_setenv("RUNNER_KIMI_ASYNC_IO", "1");
                (void)plat_setenv("RUNNER_KIMI_FORCE_PREAD", "1");
                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "148");
                model_t mas;
                memset(&mas, 0, sizeof(mas));
                model_params mp = { .n_ctx = 64, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
                if (!model_load(&mas, mw_paths[ri], &mp)) return 1;
                if (!model_kimi_forward(&mas, mw_seq, 16, 0, true, true)) return 1;
                float *lg_as = model_forward(&mas, mw_seq[0], 16);
                if (!lg_as || max_abs_diff(lg_as, ref_next16, V) != 0.0f) {
                    fprintf(stderr, "FAIL: multi-wave ASYNC_IO LRU reuse corrupted Wave-0 expert (rans=%d, diff=%g)\n",
                            ri, lg_as ? (double)max_abs_diff(lg_as, ref_next16, V) : -1.0);
                    return 1;
                }
                kimi_runtime_stats as_b, as_a;
                model_kimi_get_stats(&mas, &as_b);
                float *lg_as17 = model_forward(&mas, mw_seq[14], 17);
                model_kimi_get_stats(&mas, &as_a);
                if (!lg_as17 || max_abs_diff(lg_as17, ref_next17, V) != 0.0f ||
                    as_a.ddr5_lru_hits <= as_b.ddr5_lru_hits) {
                    fprintf(stderr, "FAIL: multi-wave ASYNC_IO final-wave repeat failed or missed LRU (rans=%d, diff=%g, hits=%llu->%llu)\n",
                            ri, lg_as17 ? (double)max_abs_diff(lg_as17, ref_next17, V) : -1.0,
                            (unsigned long long)as_b.ddr5_lru_hits, (unsigned long long)as_a.ddr5_lru_hits);
                    return 1;
                }
                model_free(&mas);
                (void)plat_setenv("RUNNER_KIMI_ASYNC_IO", "");
                (void)plat_setenv("RUNNER_KIMI_FORCE_PREAD", "");
                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
            }
            {
                model_t mlm;
                memset(&mlm, 0, sizeof(mlm));
                model_params mp = { .n_ctx = 64, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
                if (!model_load(&mlm, mw_paths[ri], &mp)) return 1;
                if (!model_kimi_forward(&mlm, mw_seq, 24, 0, true, true)) return 1;
                kimi_runtime_stats st24;
                model_kimi_get_stats(&mlm, &st24);
                if (st24.nvme_cold_reads <= 128 || max_abs_diff(model_kimi_row(&mlm, 0), ref24, 24 * V) != 0.0f) {
                    fprintf(stderr, "FAIL: multi-wave N=24 Layer-Major CPU != 3x8 CPU (rans=%d, reads=%llu, diff=%g)\n",
                            ri, (unsigned long long)st24.nvme_cold_reads,
                            (double)max_abs_diff(model_kimi_row(&mlm, 0), ref24, 24 * V));
                    return 1;
                }
                model_free(&mlm);
            }

#ifdef RUNNER_GPU_CUDA
            if (gpu_available(gname, sizeof(gname))) {
                const int fail_points[4] = { -1, 0, 1, 136 };
                for (int fi = 0; fi < 4; fi++) {
                    int fp = fail_points[fi];
                    // Exercise T=16 chunked multi-wave CUDA + fallback (with hot + pre-populated LRU + >128 misses!)
                    {
                        model_t mg;
                        memset(&mg, 0, sizeof(mg));
                        model_params mpg = {
                            .n_ctx = 64, .n_batch = 32, .n_threads = 4,
                            .gpu_mode = GPU_AUTO, .pcie_frac = 1.0f, .no_mtp = true
                        };
                        if (!model_load(&mg, mw_paths[ri], &mpg) || !model_kimi_cuda(&mg)) {
                            fprintf(stderr, "FAIL: model_load(CUDA multi-wave T=16)\n");
                            return 1;
                        }
                        // Warm 2 LRU slots first so hot + LRU + >128 cold misses coexist!
                        model_kimi_test_set_gpu_exp_fail(-1);
                        if (!model_forward(&mg, mw_seq[0], 0)) return 1;
                        model_kimi_test_set_gpu_exp_fail(fp);
                        if (!model_kimi_forward(&mg, mw_seq, 16, 0, true, true)) {
                            fprintf(stderr, "FAIL: multi-wave T=16 forward failed at fail_at=%d (rans=%d)\n", fp, ri);
                            model_kimi_test_set_gpu_exp_fail(-1);
                            return 1;
                        }
                        model_kimi_test_set_gpu_exp_fail(-1);
                        for (int r = 0; r < 16; r++) {
                            const float *cr = model_kimi_row(&mg, r);
                            float dr = cr ? max_abs_diff(cr, ref16 + (size_t)r * (size_t)V, V) : INFINITY;
                            if (dr > 1e-4f || argmax_f32(cr, V) != argmax_f32(ref16 + (size_t)r * (size_t)V, V)) {
                                fprintf(stderr, "FAIL: CUDA multi-wave T=16 fail_at=%d rans=%d row=%d diff=%g\n",
                                        fp, ri, r, (double)dr);
                                return 1;
                            }
                        }
                        model_free(&mg);
                    }
                    // Exercise N=24 Layer-Major multi-wave CUDA + fallback (hot + LRU + >128 misses!)
                    {
                        model_t mg;
                        memset(&mg, 0, sizeof(mg));
                        model_params mpg = {
                            .n_ctx = 64, .n_batch = 32, .n_threads = 4,
                            .gpu_mode = GPU_AUTO, .pcie_frac = 1.0f, .no_mtp = true
                        };
                        if (!model_load(&mg, mw_paths[ri], &mpg) || !model_kimi_cuda(&mg)) {
                            fprintf(stderr, "FAIL: model_load(CUDA multi-wave N=24)\n");
                            return 1;
                        }
                        model_kimi_test_set_gpu_exp_fail(-1);
                        if (!model_forward(&mg, mw_seq[0], 0)) return 1;
                        model_kimi_test_set_gpu_exp_fail(fp);
                        if (!model_kimi_forward(&mg, mw_seq, 24, 0, true, true)) {
                            fprintf(stderr, "FAIL: multi-wave N=24 forward failed at fail_at=%d (rans=%d)\n", fp, ri);
                            model_kimi_test_set_gpu_exp_fail(-1);
                            return 1;
                        }
                        model_kimi_test_set_gpu_exp_fail(-1);
                        for (int r = 0; r < 24; r++) {
                            const float *cr = model_kimi_row(&mg, r);
                            float dr = cr ? max_abs_diff(cr, ref24 + (size_t)r * (size_t)V, V) : INFINITY;
                            if (dr > 1e-4f || argmax_f32(cr, V) != argmax_f32(ref24 + (size_t)r * (size_t)V, V)) {
                                fprintf(stderr, "FAIL: CUDA multi-wave N=24 fail_at=%d rans=%d row=%d diff=%g\n",
                                        fp, ri, r, (double)dr);
                                return 1;
                            }
                        }
                        model_free(&mg);
                    }
                }
                ran_cuda_mw = true;
            }
#endif
            free(ref16);
            free(ref24);
        }
        fprintf(stderr, "ok: Multi-wave (>128 unique cold misses, raw + rANS) wave recycling & ASYNC_IO LRU parity (%s)\n",
                ran_cuda_mw ? "CPU + CUDA early/late fallback fail_at={-1,0,1,136}" : "CPU");
    }

    char rm_cmd[320];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf \"%s\"", tmp_dir);
    int rm_rc = system(rm_cmd);
    (void)rm_rc;
    printf("test-kimi: ALL CHECKS PASSED\n");
    return 0;
}
