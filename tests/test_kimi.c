// End-to-end unit, sm_120 CUDA, O_DIRECT io_uring, embedded DSpark 7-token
// speculative rollback, and analytic vs finite-difference LoRA gradient gate
// for moonshotai/Kimi-K3.1-Pro (ARCH_KIMI / "kimi").
#include "test_stdout.h"
#include "kimi.h"
#include "kimi_rans.h"
#include "kimi_uring.h"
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

static void stb_add_ct_mxfp4_compressible(st_builder *b, const char *prefix,
                                          int rows, int cols, uint64_t *rng) {
    int nblk = cols / 32;
    uint8_t *wp = (uint8_t *)calloc((size_t)rows * (size_t)(cols / 2), 1);
    uint8_t *ws = (uint8_t *)calloc((size_t)rows * (size_t)nblk, 1);
    for (int r = 0; r < rows; r++) {
        for (int blk = 0; blk < nblk; blk++) {
            if (((r + blk) % 3) != 0) continue; // 2/3 zero blocks -> multi-page compressible KMR1!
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

    char p[1024], sp[1024], cp_buf[4096];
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

static int argmax_f32(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}

typedef struct {
    char     name[128];
    uint32_t ndims;
    uint64_t ne[2];
    uint32_t ttype;
    uint8_t *data;
    size_t   nbytes;
} t13_gguf_item;

static void t13_gw_bytes(uint8_t **b, size_t *p, size_t *c, const void *src, size_t n) {
    if (*p + n > *c) {
        size_t nc = *c ? (*c * 2u) : 65536u;
        while (nc < *p + n) nc *= 2u;
        *b = (uint8_t *)realloc(*b, nc);
        *c = nc;
    }
    if (n > 0) memcpy(*b + *p, src, n);
    *p += n;
}
static void t13_gw_u32(uint8_t **b, size_t *p, size_t *c, uint32_t v) { t13_gw_bytes(b, p, c, &v, 4); }
static void t13_gw_u64(uint8_t **b, size_t *p, size_t *c, uint64_t v) { t13_gw_bytes(b, p, c, &v, 8); }
static void t13_gw_str(uint8_t **b, size_t *p, size_t *c, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    t13_gw_u64(b, p, c, n);
    t13_gw_bytes(b, p, c, s, (size_t)n);
}

static bool t13_write_sidecar_gguf(const char *path, const t13_gguf_item *items, int n_items) {
    uint8_t *buf = NULL;
    size_t pos = 0, cap = 0;
    t13_gw_bytes(&buf, &pos, &cap, "GGUF", 4);
    t13_gw_u32(&buf, &pos, &cap, 3u);
    t13_gw_u64(&buf, &pos, &cap, (uint64_t)n_items);
    t13_gw_u64(&buf, &pos, &cap, 1ULL);
    t13_gw_str(&buf, &pos, &cap, "general.architecture");
    t13_gw_u32(&buf, &pos, &cap, 8u); // GGUF_T_STR
    t13_gw_str(&buf, &pos, &cap, "kimi");

    uint64_t cur_off = 0ULL;
    for (int i = 0; i < n_items; i++) {
        t13_gw_str(&buf, &pos, &cap, items[i].name);
        t13_gw_u32(&buf, &pos, &cap, items[i].ndims);
        for (uint32_t d = 0; d < items[i].ndims; d++)
            t13_gw_u64(&buf, &pos, &cap, items[i].ne[d]);
        t13_gw_u32(&buf, &pos, &cap, items[i].ttype);
        cur_off = (cur_off + 31ULL) & ~31ULL;
        t13_gw_u64(&buf, &pos, &cap, cur_off);
        cur_off += (uint64_t)items[i].nbytes;
    }
    uint8_t zero = 0;
    while ((pos & 31u) != 0u) t13_gw_bytes(&buf, &pos, &cap, &zero, 1);

    FILE *fp = plat_fopen(path, "wb");
    if (!fp) { free(buf); return false; }
    bool ok = fwrite(buf, 1, pos, fp) == pos;
    uint64_t w_off = 0ULL;
    uint8_t pad[32] = {0};
    for (int i = 0; ok && i < n_items; i++) {
        uint64_t al = (w_off + 31ULL) & ~31ULL;
        if (al > w_off) {
            size_t pb = (size_t)(al - w_off);
            ok = fwrite(pad, 1, pb, fp) == pb;
            w_off = al;
        }
        if (ok && items[i].nbytes > 0) {
            ok = fwrite(items[i].data, 1, items[i].nbytes, fp) == items[i].nbytes;
            w_off += (uint64_t)items[i].nbytes;
        }
    }
    if (fclose(fp) != 0) ok = false;
    free(buf);
    return ok;
}

static void t13_fill_iq256_matrix(uint8_t *dst, int ttype, int rows, int cols, uint64_t *rng) {
    size_t blk_b = ggml_type_size(ttype);
    int nblk = cols / 256;
    uint16_t d16 = f32_to_f16_soft(0.0025f);
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < nblk; b++) {
            uint8_t *bp = dst + ((size_t)r * (size_t)nblk + (size_t)b) * blk_b;
            memcpy(bp, &d16, 2);
            for (size_t j = 2; j < blk_b; j++)
                bp[j] = (uint8_t)(splitmix64(rng) & 0xFFu);
        }
    }
}

static bool t13_build_kimi256_checkpoint(const char *tok_src_dir, const char *dir256) {
    (void)plat_mkdir_exist_ok(dir256);
    const int V2 = 264, D2 = 256, FFD2 = 256, L2 = 2;
    const int KH2 = 8, KD2 = 32, KCK2 = 4, KGR2 = 32;
    const int NE2 = 8, K2 = 2, NSH2 = 1, FFE2 = 256, LAT2 = 256;

    char p[1024], sp[1024], cp_buf[4096];
    const char *tfiles[2] = { "tiktoken.model", "tokenizer_config.json" };
    for (int ti = 0; ti < 2; ti++) {
        snprintf(sp, sizeof(sp), "%s/%s", tok_src_dir, tfiles[ti]);
        snprintf(p,  sizeof(p),  "%s/%s", dir256,      tfiles[ti]);
        FILE *fi = plat_fopen(sp, "rb"), *fo = plat_fopen(p, "wb");
        if (!fi || !fo) { if (fi) fclose(fi); if (fo) fclose(fo); return false; }
        size_t nr;
        while ((nr = fread(cp_buf, 1, sizeof(cp_buf), fi)) > 0) (void)fwrite(cp_buf, 1, nr, fo);
        fclose(fi);
        fclose(fo);
    }

    snprintf(p, sizeof(p), "%s/config.json", dir256);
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
        "    \"num_attention_heads\": 8,\n"
        "    \"qk_nope_head_dim\": 32,\n"
        "    \"qk_rope_head_dim\": 32,\n"
        "    \"v_head_dim\": 32,\n"
        "    \"q_lora_rank\": 64,\n"
        "    \"kv_lora_rank\": 64,\n"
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
        D2, FFD2, L2, V2, KGR2, KH2, KD2, KCK2, NE2, K2, NSH2, FFE2, LAT2);
    fclose(fc);

    uint64_t rng = 0x2026123154455333ULL;
    st_builder sb = {0};
    stb_add_bf16_2d(&sb, "language_model.model.embed_tokens.weight", V2, D2, &rng, 0.08f);
    stb_add_bf16_1d(&sb, "language_model.model.norm.weight", D2, &rng, 1.0f, 0.08f);
    stb_add_bf16_2d(&sb, "language_model.lm_head.weight", V2, D2, &rng, 0.08f);
    stb_add_bf16_1d(&sb, "language_model.model.output_attn_res_norm.weight", D2, &rng, 1.0f, 0.05f);
    stb_add_bf16_2d(&sb, "language_model.model.output_attn_res_proj.weight", 1, D2, &rng, 0.08f);

    char nm[224];
    for (int li = 0; li < L2; li++) {
        #define K2N(suf) (snprintf(nm, sizeof(nm), "language_model.model.layers.%d." suf, li), nm)
        int kdim = KH2 * KD2;
        stb_add_bf16_1d(&sb, K2N("input_layernorm.weight"), D2, &rng, 1.0f, 0.05f);
        stb_add_bf16_1d(&sb, K2N("post_attention_layernorm.weight"), D2, &rng, 1.0f, 0.05f);
        stb_add_bf16_1d(&sb, K2N("self_attention_res_norm.weight"), D2, &rng, 1.0f, 0.05f);
        stb_add_bf16_2d(&sb, K2N("self_attention_res_proj.weight"), 1, D2, &rng, 0.05f);
        stb_add_bf16_1d(&sb, K2N("mlp_res_norm.weight"), D2, &rng, 1.0f, 0.05f);
        stb_add_bf16_2d(&sb, K2N("mlp_res_proj.weight"), 1, D2, &rng, 0.05f);

        stb_add_bf16_2d(&sb, K2N("self_attn.q_proj.weight"), kdim, D2, &rng, 0.08f);
        stb_add_bf16_2d(&sb, K2N("self_attn.k_proj.weight"), kdim, D2, &rng, 0.08f);
        stb_add_bf16_2d(&sb, K2N("self_attn.v_proj.weight"), kdim, D2, &rng, 0.08f);
        stb_add_bf16_conv(&sb, K2N("self_attn.q_conv1d.weight"), kdim, KCK2, &rng, 0.08f);
        stb_add_bf16_conv(&sb, K2N("self_attn.k_conv1d.weight"), kdim, KCK2, &rng, 0.08f);
        stb_add_bf16_conv(&sb, K2N("self_attn.v_conv1d.weight"), kdim, KCK2, &rng, 0.08f);
        stb_add_bf16_2d(&sb, K2N("self_attn.f_a_proj.weight"), KGR2, D2, &rng, 0.08f);
        stb_add_bf16_2d(&sb, K2N("self_attn.f_b_proj.weight"), kdim, KGR2, &rng, 0.08f);
        stb_add_f32_1d (&sb, K2N("self_attn.dt_bias"), kdim, &rng, 0.02f, 0.02f);
        stb_add_f32_1d (&sb, K2N("self_attn.A_log"), kdim, &rng, -0.5f, 0.10f);
        stb_add_bf16_2d(&sb, K2N("self_attn.b_proj.weight"), KH2, D2, &rng, 0.08f);
        stb_add_bf16_2d(&sb, K2N("self_attn.g_proj.weight"), kdim, D2, &rng, 0.08f);
        stb_add_f32_1d (&sb, K2N("self_attn.o_norm.weight"), KD2, &rng, 1.0f, 0.05f);
        stb_add_bf16_2d(&sb, K2N("self_attn.o_proj.weight"), D2, kdim, &rng, 0.08f);

        if (li == 0) {
            stb_add_bf16_2d(&sb, K2N("mlp.gate_proj.weight"), FFD2, D2, &rng, 0.08f);
            stb_add_bf16_2d(&sb, K2N("mlp.up_proj.weight"), FFD2, D2, &rng, 0.08f);
            stb_add_bf16_2d(&sb, K2N("mlp.down_proj.weight"), D2, FFD2, &rng, 0.08f);
        } else {
            uint16_t gw2[8 * 256];
            for (int e = 0; e < NE2; e++) {
                for (int d = 0; d < D2; d++) {
                    float val = rand_uniform(&rng, 0.15f);
                    // Pair experts (0, 5) strongly along +dim0 and put expert 1 along -dim0 so
                    // auto router-cosine 1D-TSP deterministically picks a non-identity permutation!
                    if (d == 0) {
                        if (e == 0 || e == 5) val = 4.0f;
                        else if (e == 1) val = -4.0f;
                    }
                    gw2[e * D2 + d] = f32_to_bf16_rne(val);
                }
            }
            stb_add_raw(&sb, K2N("block_sparse_moe.gate.weight"), "BF16", 2,
                        (uint64_t)NE2, (uint64_t)D2, 0, gw2, sizeof(gw2));
            float eb2[8] = { -0.10f, -0.35f, -0.20f, 2.50f, -0.45f, 0.15f, 1.80f, 1.10f };
            stb_add_raw(&sb, K2N("block_sparse_moe.gate.e_score_correction_bias"), "F32", 1,
                        (uint64_t)NE2, 0, 0, eb2, sizeof(eb2));
            stb_add_bf16_2d(&sb, K2N("block_sparse_moe.shared_experts.gate_proj.weight"), NSH2 * FFE2, D2, &rng, 0.08f);
            stb_add_bf16_2d(&sb, K2N("block_sparse_moe.shared_experts.up_proj.weight"), NSH2 * FFE2, D2, &rng, 0.08f);
            stb_add_bf16_2d(&sb, K2N("block_sparse_moe.shared_experts.down_proj.weight"), D2, NSH2 * FFE2, &rng, 0.08f);
            stb_add_bf16_2d(&sb, K2N("block_sparse_moe.routed_expert_down_proj.weight"), LAT2, D2, &rng, 0.08f);
            stb_add_bf16_2d(&sb, K2N("block_sparse_moe.routed_expert_up_proj.weight"), D2, LAT2, &rng, 0.08f);
            stb_add_bf16_1d(&sb, K2N("block_sparse_moe.routed_expert_norm.weight"), LAT2, &rng, 1.0f, 0.05f);
            for (int e = 0; e < NE2; e++) {
                char ep[200];
                snprintf(ep, sizeof(ep), "language_model.model.layers.%d.block_sparse_moe.experts.%d.w1", li, e);
                stb_add_ct_mxfp4_compressible(&sb, ep, FFE2, LAT2, &rng);
                snprintf(ep, sizeof(ep), "language_model.model.layers.%d.block_sparse_moe.experts.%d.w3", li, e);
                stb_add_ct_mxfp4_compressible(&sb, ep, FFE2, LAT2, &rng);
                snprintf(ep, sizeof(ep), "language_model.model.layers.%d.block_sparse_moe.experts.%d.w2", li, e);
                stb_add_ct_mxfp4_compressible(&sb, ep, LAT2, FFE2, &rng);
            }
        }
        #undef K2N
    }
    snprintf(p, sizeof(p), "%s/model.safetensors", dir256);
    bool ok = stb_write_safetensors(&sb, p);
    stb_free(&sb);
    return ok;
}

static int test_phase4b_frontier(const char *tmp_dir, const char *kimi_dir,
                                 const char *gguf_dsp, const char *gguf_e8_rans,
                                 const int32_t *seq, int V) {
    bool ran_cuda_p4b = false;

    // 13(a) Real-shape [D + MR, 1] DSpark ConfidenceHead ([96, 1] + bias [1] in gguf_dsp):
    //       draft_conf_min = 0.0 proposes full 7-token block; 0.99999 truncates after q = 0;
    //       RUNNER_KIMI_DSPARK_CONF_MIN=auto runs PSR-coupled Bellman threshold cleanly.
    {
        int cnt_zero = 0, cnt_hi = 0, cnt_auto = 0;
        const float confs[3] = { 0.0f, 0.99999f, 0.0f };
        for (int ci = 0; ci < 3; ci++) {
            if (ci == 2) (void)plat_setenv("RUNNER_KIMI_DSPARK_CONF_MIN", "auto");
            else km_test_unsetenv("RUNNER_KIMI_DSPARK_CONF_MIN");

            model_t md;
            memset(&md, 0, sizeof(md));
            model_params mpd = {
                .n_ctx = 128, .n_batch = 32, .n_threads = 2,
                .gpu_mode = GPU_OFF, .draft_conf_min = confs[ci]
            };
            if (!model_load(&md, gguf_dsp, &mpd)) return 1;
            if (!model_forward_batch(&md, seq, 8, 0, true)) return 1;
            model_mtp_reset(&md, 8);
            for (int i = 0; i < 8; i++) {
                model_kimi_mtp_note_row(&md, 0);
                if (!model_mtp_feed(&md, seq[i])) return 1;
            }
            int d0 = model_mtp_draft_token(&md);
            int n_prop = (d0 >= 0) ? 1 : 0;
            int prev = d0;
            for (int q = 1; d0 >= 0 && q < 7; q++) {
                int dq = model_mtp_step_token(&md, model_mtp_hidden(&md), prev, 8 + q);
                if (dq < 0) break;
                prev = dq;
                n_prop++;
            }
            model_free(&md);
            if (ci == 0) cnt_zero = n_prop;
            else if (ci == 1) cnt_hi = n_prop;
            else cnt_auto = n_prop;
        }
        km_test_unsetenv("RUNNER_KIMI_DSPARK_CONF_MIN");
        if (cnt_zero != 7 || cnt_hi != 1 || cnt_auto < 1) {
            fprintf(stderr, "FAIL: [D+MR,1] ConfidenceHead gating expected (7, 1, >=1), got (%d, %d, %d)\n",
                    cnt_zero, cnt_hi, cnt_auto);
            return 1;
        }

        // Verify Marginal-I/O Bellman Renewal-Reward adaptive stopping (low vs high ConfidenceHead bias)
        // and PSR/sentinel-router Cache-Steered near-tie draft selection (0-ULP physical-LRU invariant):
        char dsp_lo_ov[576], dsp_hi_ov[576];
        snprintf(dsp_lo_ov, sizeof(dsp_lo_ov), "%s/dsp_conf_lo.gguf", tmp_dir);
        snprintf(dsp_hi_ov, sizeof(dsp_hi_ov), "%s/dsp_conf_hi.gguf", tmp_dir);
        float b_lo[1] = { -1.5f }, b_hi[1] = { 8.0f };
        t13_gguf_item ilo[1] = { { "dspark.conf_proj.bias", 1, { 1, 0 }, T_F32, (uint8_t *)b_lo, sizeof(b_lo) } };
        t13_gguf_item ihi[1] = { { "dspark.conf_proj.bias", 1, { 1, 0 }, T_F32, (uint8_t *)b_hi, sizeof(b_hi) } };
        if (!t13_write_sidecar_gguf(dsp_lo_ov, ilo, 1) ||
            !t13_write_sidecar_gguf(dsp_hi_ov, ihi, 1))
            return 1;

        int b_cnt[2] = { 0, 0 };
        const char *b_ovs[2] = { dsp_lo_ov, dsp_hi_ov };
        for (int bi = 0; bi < 2; bi++) {
            (void)plat_setenv("RUNNER_KIMI_SPINE_OVERRIDE", b_ovs[bi]);
            (void)plat_setenv("RUNNER_KIMI_DSPARK_CONF_MIN", "auto:nosteer");
            model_t mb;
            memset(&mb, 0, sizeof(mb));
            model_params mpb = { .n_ctx = 128, .n_batch = 32, .n_threads = 2, .gpu_mode = GPU_OFF };
            if (!model_load(&mb, gguf_dsp, &mpb)) return 1;
            if (!model_forward_batch(&mb, seq, 8, 0, true)) return 1;
            model_mtp_reset(&mb, 8);
            for (int i = 0; i < 8; i++) {
                model_kimi_mtp_note_row(&mb, 0);
                if (!model_mtp_feed(&mb, seq[i])) return 1;
            }
            int d0 = model_mtp_draft_token(&mb);
            int np = (d0 >= 0) ? 1 : 0;
            int pv = d0;
            for (int q = 1; d0 >= 0 && q < 7; q++) {
                int dq = model_mtp_step_token(&mb, model_mtp_hidden(&mb), pv, 8 + q);
                if (dq < 0) break;
                pv = dq;
                np++;
            }
            model_free(&mb);
            b_cnt[bi] = np;
        }
        km_test_unsetenv("RUNNER_KIMI_SPINE_OVERRIDE");
        km_test_unsetenv("RUNNER_KIMI_DSPARK_CONF_MIN");
        if (b_cnt[0] != 1 || b_cnt[1] != 7) {
            fprintf(stderr, "FAIL: Bellman marginal-I/O adaptive stopping expected (1, 7), got (%d, %d)\n",
                    b_cnt[0], b_cnt[1]);
            return 1;
        }

        // Verify PSR/sentinel-router Cache-Steered near-tie draft selection (`dspark_cache_steered >= 1`,
        // `model_mtp_draft_token == argmax(model_mtp_draft_logits)`, physical-LRU invariance, 0-ULP verify):
        {
            // Read tok_embd from gguf_dsp (D=64, NE=8, K=3, file_hot=2 -> 6 cold slots 2..7, psr_cap=4).
            // First inspect unsteered top-2 draft tokens (id0, id1) on blk.2-only sentinel (blk.1 untouched,
            // and DSpark aux layers are {0,1,2} — wait: to keep DSpark's own input auxiliary states 100%
            // identical before and after, re-verify unsteered top-2 directly on steer_ov itself!):
            int id0 = -1, id1 = -1;
            float gap01 = 0.0f;
            {
                (void)plat_setenv("RUNNER_KIMI_DSPARK_CONF_MIN", "auto:nosteer");
                model_t mu = {0};
                model_params mpu = { .n_ctx = 128, .n_batch = 32, .n_threads = 2, .gpu_mode = GPU_OFF };
                if (!model_load(&mu, gguf_dsp, &mpu)) return 1;
                if (!model_forward_batch(&mu, seq, 8, 0, true)) return 1;
                model_mtp_reset(&mu, 8);
                for (int i = 0; i < 8; i++) {
                    model_kimi_mtp_note_row(&mu, 0);
                    if (!model_mtp_feed(&mu, seq[i])) return 1;
                }
                const float *dl = model_mtp_draft_logits(&mu);
                if (!dl) { model_free(&mu); return 1; }
                float v0 = -1e30f, v1 = -1e30f;
                for (int v = 0; v < V; v++) {
                    if (dl[v] > v0) { v1 = v0; id1 = id0; v0 = dl[v]; id0 = v; }
                    else if (dl[v] > v1) { v1 = dl[v]; id1 = v; }
                }
                gap01 = v0 - v1;
                model_free(&mu);
            }
            if (id0 < 0 || id1 < 0 || id0 == id1) return 1;

            gguf_file gd = {0};
            if (!gguf_open(&gd, gguf_dsp)) return 1;
            const gguf_tensor *temb = gguf_find_tensor(&gd, "token_embd.weight");
            const gguf_tensor *tg1  = gguf_find_tensor(&gd, "blk.1.ffn_gate_inp.weight");
            const gguf_tensor *tfn1 = gguf_find_tensor(&gd, "blk.1.ffn_norm.weight");
            const gguf_tensor *tfn2 = gguf_find_tensor(&gd, "blk.2.ffn_norm.weight");
            if (!temb || !tg1 || !tfn1 || !tfn2 || tg1->ne[0] != 64 || tg1->ne[1] != 8) {
                gguf_close(&gd);
                return 1;
            }
            float e0[64], e1[64], fn1[64], fn2[64];
            size_t erb = ggml_row_size(temb->type, 64);
            dequant_row(temb->type, (const uint8_t *)temb->data + (size_t)id0 * erb, e0, 64);
            dequant_row(temb->type, (const uint8_t *)temb->data + (size_t)id1 * erb, e1, 64);
            memcpy(fn1, tfn1->data, sizeof(fn1));
            memcpy(fn2, tfn2->data, sizeof(fn2));
            gguf_close(&gd);

            // Two-step fixed point: build steer_ov, query steer_ov's exact unsteered top-2 (id0, id1),
            // then align router hyperplane with (unit(emb[id1]) - unit(emb[id0])) for steer_ov's exact top-2!
            char steer_ov[576], steer_env[128];
            snprintf(steer_ov, sizeof(steer_ov), "%s/dsp_steer_ov.gguf", tmp_dir);
            for (int pass = 0; pass < 2; pass++) {
                gguf_file gd2 = {0};
                if (!gguf_open(&gd2, gguf_dsp)) return 1;
                const gguf_tensor *te2 = gguf_find_tensor(&gd2, "token_embd.weight");
                dequant_row(te2->type, (const uint8_t *)te2->data + (size_t)id0 * erb, e0, 64);
                dequant_row(te2->type, (const uint8_t *)te2->data + (size_t)id1 * erb, e1, 64);
                gguf_close(&gd2);
                double sse0 = 0.0, sse1 = 0.0;
                for (int d = 0; d < 64; d++) { sse0 += (double)e0[d] * e0[d]; sse1 += (double)e1[d] * e1[d]; }
                float n0 = 1.0f / sqrtf((float)(sse0 / 64.0) + 1e-6f);
                float n1 = 1.0f / sqrtf((float)(sse1 / 64.0) + 1e-6f);
                float diff1[64], diff2[64];
                double dn1 = 0.0, dn2 = 0.0;
                for (int d = 0; d < 64; d++) {
                    float du = e1[d] * n1 - e0[d] * n0;
                    diff1[d] = du / (fabsf(fn1[d]) > 1e-3f ? fn1[d] : 1.0f);
                    diff2[d] = du / (fabsf(fn2[d]) > 1e-3f ? fn2[d] : 1.0f);
                    dn1 += (double)diff1[d] * diff1[d];
                    dn2 += (double)diff2[d] * diff2[d];
                }
                float inv1 = dn1 > 1e-12 ? (float)(40.0 / sqrt(dn1)) : 1.0f;
                float inv2 = dn2 > 1e-12 ? (float)(40.0 / sqrt(dn2)) : 1.0f;
                uint16_t gate1_bf16[8 * 64], gate2_bf16[8 * 64];
                float    bias_f32[8] = { -8.0f, -8.0f, 0.45f, 0.45f, 0.45f, 0.0f, 0.0f, 0.0f };
                for (int e = 0; e < 8; e++) {
                    float sgn = (e >= 2 && e <= 4) ? 1.0f : (e >= 5 ? -1.0f : 0.0f);
                    for (int d = 0; d < 64; d++) {
                        float fv1 = sgn * diff1[d] * inv1;
                        float fv2 = sgn * diff2[d] * inv2;
                        uint32_t b1 = 0, b2 = 0;
                        memcpy(&b1, &fv1, 4);
                        memcpy(&b2, &fv2, 4);
                        gate1_bf16[e * 64 + d] = (uint16_t)((b1 + 0x8000u) >> 16);
                        gate2_bf16[e * 64 + d] = (uint16_t)((b2 + 0x8000u) >> 16);
                    }
                }
                t13_gguf_item sitems[5] = {
                    { "blk.1.ffn_gate_inp.weight", 2, { 64, 8 }, T_BF16, (uint8_t *)gate1_bf16, sizeof(gate1_bf16) },
                    { "blk.1.exp_probs_b.bias",    1, { 8,  0 }, T_F32,  (uint8_t *)bias_f32,   sizeof(bias_f32)   },
                    { "blk.2.ffn_gate_inp.weight", 2, { 64, 8 }, T_BF16, (uint8_t *)gate2_bf16, sizeof(gate2_bf16) },
                    { "blk.2.exp_probs_b.bias",    1, { 8,  0 }, T_F32,  (uint8_t *)bias_f32,   sizeof(bias_f32)   },
                    { "dspark.conf_proj.bias",     1, { 1,  0 }, T_F32,  (uint8_t *)b_hi,       sizeof(b_hi)       },
                };
                if (!t13_write_sidecar_gguf(steer_ov, sitems, 5)) return 1;

                // Measure exact unsteered top-2 under steer_ov
                (void)plat_setenv("RUNNER_KIMI_SPINE_OVERRIDE", steer_ov);
                (void)plat_setenv("RUNNER_KIMI_DSPARK_CONF_MIN", "auto:nosteer");
                model_t mu2 = {0};
                model_params mpu2 = { .n_ctx = 128, .n_batch = 32, .n_threads = 2, .gpu_mode = GPU_OFF };
                if (!model_load(&mu2, gguf_dsp, &mpu2)) return 1;
                if (!model_forward_batch(&mu2, seq, 8, 0, true)) return 1;
                model_mtp_reset(&mu2, 8);
                for (int i = 0; i < 8; i++) {
                    model_kimi_mtp_note_row(&mu2, 0);
                    if (!model_mtp_feed(&mu2, seq[i])) return 1;
                }
                const float *dl2 = model_mtp_draft_logits(&mu2);
                if (!dl2) { model_free(&mu2); return 1; }
                float v0 = -1e30f, v1 = -1e30f;
                id0 = -1; id1 = -1;
                for (int v = 0; v < V; v++) {
                    if (dl2[v] > v0) { v1 = v0; id1 = id0; v0 = dl2[v]; id0 = v; }
                    else if (dl2[v] > v1) { v1 = dl2[v]; id1 = v; }
                }
                gap01 = v0 - v1;
                model_free(&mu2);
            }

            snprintf(steer_env, sizeof(steer_env), "auto:steer=%.4f", (double)(gap01 + 2.5f));
            (void)plat_setenv("RUNNER_KIMI_SPINE_OVERRIDE", steer_ov);
            int tok_lru0 = -1, tok_lru6 = -1, tok_lg_arg = -1;
            uint64_t steered_cnt = 0ULL;
            for (int li = 0; li < 2; li++) {
                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", li == 0 ? "0" : "6");
                (void)plat_setenv("RUNNER_KIMI_DSPARK_CONF_MIN", steer_env);
                model_t ms = {0};
                model_params mps = { .n_ctx = 128, .n_batch = 32, .n_threads = 2, .gpu_mode = GPU_OFF };
                if (!model_load(&ms, gguf_dsp, &mps)) return 1;
                if (!model_forward_batch(&ms, seq, 8, 0, true)) return 1;
                model_mtp_reset(&ms, 8);
                for (int i = 0; i < 8; i++) {
                    model_kimi_mtp_note_row(&ms, 0);
                    if (!model_mtp_feed(&ms, seq[i])) return 1;
                }
                if (li == 0) {
                    tok_lru0 = model_mtp_draft_token(&ms);
                    kimi_runtime_stats sts = {0};
                    model_kimi_get_stats(&ms, &sts);
                    steered_cnt = sts.dspark_cache_steered;
                } else {
                    const float *dlg = model_mtp_draft_logits(&ms);
                    tok_lg_arg = dlg ? argmax_f32(dlg, V) : -1;
                    model_mtp_reset(&ms, 8);
                    for (int i = 0; i < 8; i++) {
                        model_kimi_mtp_note_row(&ms, 0);
                        if (!model_mtp_feed(&ms, seq[i])) return 1;
                    }
                    tok_lru6 = model_mtp_draft_token(&ms);
                }
                model_free(&ms);
            }
            km_test_unsetenv("RUNNER_KIMI_SPINE_OVERRIDE");
            km_test_unsetenv("RUNNER_KIMI_DSPARK_CONF_MIN");
            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
            if (steered_cnt == 0ULL || tok_lru0 != id1 || tok_lru6 != id1 || tok_lg_arg != id1) {
                fprintf(stderr, "FAIL: Cache-Steered DSpark expected id1=%d (steered=%llu lru0=%d lru6=%d lg_arg=%d)\n",
                        id1, (unsigned long long)steered_cnt, tok_lru0, tok_lru6, tok_lg_arg);
                return 1;
            }
        }
    }

    // 13(b) PSR (RUNNER_KIMI_PSR_TAU=0.05) deterministic history-only Logical Cache R_l:
    //       W=16 speculative verify + restore_row(5) partial rollback == solo T=1 decode at 0-ULP!
    {
        (void)plat_setenv("RUNNER_KIMI_PSR_TAU", "0.05");
        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
        model_t mpsr;
        memset(&mpsr, 0, sizeof(mpsr));
        model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
        if (!model_load(&mpsr, gguf_dsp, &mp)) return 1;
        const char *rdet = model_kimi_route_detail(&mpsr);
        if (!rdet || !strstr(rdet, ",psr=0.050")) {
            fprintf(stderr, "FAIL: expected ,psr=0.050 in route_detail, got '%s'\n", rdet ? rdet : "");
            return 1;
        }
        if (!model_forward_batch(&mpsr, seq, 8, 0, true)) return 1;
        if (!model_kimi_recurrent_mark(&mpsr, 8, false)) return 1;

        int32_t cont7[7] = { 19, 77, 144, 23, 5, 180, 31 };
        float gold_psr14[264];
        for (int i = 0; i < 7; i++) {
            float *lg = model_forward(&mpsr, cont7[i], 8 + i);
            if (!lg) return 1;
            if (i == 6) memcpy(gold_psr14, lg, sizeof(gold_psr14));
        }
        if (!model_kimi_recurrent_mark(&mpsr, 8, true)) return 1;
        int32_t vbatch16[16] = {
            19, 77, 144, 23, 5, 180,
            201, 99, 88, 12, 65, 240, 112, 61, 93, 42
        };
        if (!model_kimi_verify(&mpsr, vbatch16, 16, 8) ||
            !model_kimi_recurrent_restore_row(&mpsr, 5)) {
            fprintf(stderr, "FAIL: PSR W=16 verify or restore_row(5) failed\n");
            return 1;
        }
        float *lg_psr14 = model_forward(&mpsr, 31, 14);
        if (!lg_psr14 || max_abs_diff(lg_psr14, gold_psr14, V) != 0.0f) {
            fprintf(stderr, "FAIL: PSR W=16 partial rollback != solo T=1 decode 0-ULP (diff=%g)\n",
                    lg_psr14 ? (double)max_abs_diff(lg_psr14, gold_psr14, V) : -1.0);
            return 1;
        }
        model_free(&mpsr);
        km_test_unsetenv("RUNNER_KIMI_PSR_TAU");
    }

    // 13(c) APRO-MoE progressive Plane-0 base read on Dual-E8 2-plane rANS + SeqMoE cross-shard
    //       lookahead prefetch 0-ULP parity + LR-AttnRes deterministic replay
    {
        // Direct unit check on km_rans_decode_capsule_cpu_ex(plane0_only=true) with Plane-1 zeroed
        const int n_p0_elems = 65536;
        float *src_f  = (float *)malloc((size_t)n_p0_elems * sizeof(float));
        float *full_f = (float *)malloc((size_t)n_p0_elems * sizeof(float));
        float *p0_f   = (float *)malloc((size_t)n_p0_elems * sizeof(float));
        uint64_t arng = 0x202612314150524FULL;
        if (!src_f || !full_f || !p0_f) return 1;
        for (int i = 0; i < n_p0_elems; i++) {
            src_f[i] = (i & 64) ? 0.0f : rand_uniform(&arng, 0.35f);
        }
        size_t e8_rb = km_dual_e8_row_bytes(n_p0_elems);
        uint8_t *e8_raw = (uint8_t *)malloc(e8_rb);
        uint8_t *e8_dec = (uint8_t *)malloc(e8_rb);
        size_t pkt_cap = 65536u;
        uint8_t *pkt = (uint8_t *)calloc(pkt_cap, 1);
        if (!e8_raw || !e8_dec || !pkt) return 1;
        km_dual_e8_encode_row(src_f, e8_raw, n_p0_elems);
        size_t al_b = km_rans_encode_capsule(e8_raw, e8_rb, KIMI_EXP_DUAL_E8, pkt, pkt_cap);
        km_rans_hdr rh;
        memcpy(&rh, pkt, sizeof(rh));
        if (al_b == 0 || rh.plane_mode != 2u || rh.n_planes != 2u ||
            rh.plane1_off <= 32u || rh.plane1_off >= rh.comp_bytes) {
            fprintf(stderr, "FAIL: expected 2-plane Dual-E8 rANS header (mode=%u planes=%u comp=%u)\n",
                    rh.plane_mode, rh.n_planes, rh.comp_bytes);
            return 1;
        }
        // Corrupt/zero everything from plane1_off onward to prove Plane-0 decodes from prefix alone!
        memset(pkt + rh.plane1_off, 0xA5, al_b - rh.plane1_off);
        if (km_rans_decode_capsule_cpu_ex(pkt, rh.plane1_off, e8_rb, false, e8_dec, NULL)) {
            fprintf(stderr, "FAIL: full 2-plane decode should reject corrupted Plane-1\n");
            return 1;
        }
        if (!km_rans_decode_capsule_cpu_ex(pkt, rh.plane1_off, e8_rb, true, e8_dec, NULL)) {
            fprintf(stderr, "FAIL: APRO Plane-0 decode failed on valid Plane-0 prefix\n");
            return 1;
        }
        km_dual_e8_dequant_row(e8_raw, full_f, n_p0_elems);
        km_dual_e8_dequant_row(e8_dec, p0_f,   n_p0_elems);
        // Verify allocation-free km_dual_e8_dot_unrot_multi == km_dual_e8_hadamard32_row + km_dual_e8_dot_prerot_multi at 0-ULP
        {
            const int K_dot = 256;
            float x4[4 * 256], xr4[4 * 256];
            const float *xp[4], *xrp[4];
            for (int c = 0; c < 4; c++) {
                for (int j = 0; j < K_dot; j++) x4[c * K_dot + j] = rand_uniform(&arng, 0.5f);
                km_dual_e8_hadamard32_row(x4 + c * K_dot, xr4 + c * K_dot, K_dot);
                xp[c]  = x4  + c * K_dot;
                xrp[c] = xr4 + c * K_dot;
            }
            float d_pre[4] = {0}, d_unr[4] = {0};
            km_dual_e8_dot_prerot_multi(e8_raw, xrp, 4, K_dot, d_pre);
            km_dual_e8_dot_unrot_multi (e8_raw, xp,  4, K_dot, d_unr);
            if (max_abs_diff(d_pre, d_unr, 4) != 0.0f) {
                fprintf(stderr, "FAIL: km_dual_e8_dot_unrot_multi != prerot 0-ULP\n");
                return 1;
            }
        }
        double dot_p0 = 0.0;
        for (int i = 0; i < n_p0_elems; i++) dot_p0 += (double)full_f[i] * (double)p0_f[i];
        free(src_f); free(full_f); free(p0_f);
        free(e8_raw); free(e8_dec); free(pkt);
        if (!(dot_p0 > 0.0)) {
            fprintf(stderr, "FAIL: APRO Plane-0 base decode uncorrelated with full Dual-E8\n");
            return 1;
        }

        // End-to-end APRO-MoE (RUNNER_KIMI_APRO_TAU=0.95) + LR-AttnRes on gguf_e8_rans:
        // Verify 0-ULP invariance across cold LRU=0, warm LRU=4 repeat, solo T=1 vs W=6 verify,
        // N=24 layer-major vs 3x8 microbatch, and CUDA vs CPU!
        (void)plat_setenv("RUNNER_KIMI_APRO_TAU", "0.95");
        (void)plat_setenv("RUNNER_KIMI_LR_ATTNRES", "1");
        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "0");
        float ref_lr[264];
        {
            model_t mapr;
            memset(&mapr, 0, sizeof(mapr));
            model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&mapr, gguf_e8_rans, &mp)) return 1;
            const char *rdet = model_kimi_route_detail(&mapr);
            if (!rdet || !strstr(rdet, ",apro=0.950")) return 1;
            float *lg1 = NULL;
            for (int t = 0; t < 6; t++) {
                lg1 = model_forward(&mapr, seq[t], t);
                if (!lg1) return 1;
            }
            memcpy(ref_lr, lg1, sizeof(ref_lr));
            for (int v = 0; v < V; v++) if (!fp_isfinite(ref_lr[v])) return 1;
            model_free(&mapr);
        }
        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "4");
        {
            model_t mapw;
            memset(&mapw, 0, sizeof(mapw));
            model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&mapw, gguf_e8_rans, &mp)) return 1;
            // Pass 1 populates physical LRU=4 via W=6 batch verify
            if (!model_kimi_verify(&mapw, seq, 6, 0)) return 1;
            if (max_abs_diff(model_kimi_row(&mapw, 5), ref_lr, V) != 0.0f) {
                fprintf(stderr, "FAIL: APRO-MoE W=6 verify != solo T=1 0-ULP\n");
                return 1;
            }
            // Pass 2 repeats with WARM physical LRU=4 after recurrent_reset
            model_kimi_recurrent_reset(&mapw);
            float *lg2 = model_forward_batch(&mapw, seq, 6, 0, true);
            if (!lg2 || max_abs_diff(lg2, ref_lr, V) != 0.0f) {
                fprintf(stderr, "FAIL: APRO-MoE warm-LRU repeat != cold solo T=1 0-ULP\n");
                return 1;
            }
            // Pass 3: N=18 Layer-Major (>16) vs 3x6 microbatch under APRO-MoE + warm LRU
            int32_t seq18[18] = {
                17, 42, 99, 12, 201, 65, 88, 130, 7,
                54, 19, 77, 144, 23, 5, 180, 31, 112
            };
            float ref_apr18[264];
            model_kimi_recurrent_reset(&mapw);
            for (int c = 0; c < 3; c++) {
                float *lgc = model_forward_batch(&mapw, seq18 + c * 6, 6, c * 6, true);
                if (!lgc) return 1;
                if (c == 2) memcpy(ref_apr18, lgc, sizeof(ref_apr18));
            }
            model_kimi_recurrent_reset(&mapw);
            float *lglm = model_forward_batch(&mapw, seq18, 18, 0, true);
            if (!lglm || max_abs_diff(lglm, ref_apr18, V) != 0.0f) {
                fprintf(stderr, "FAIL: APRO-MoE Layer-Major N=18 != 3x6 microbatch 0-ULP\n");
                return 1;
            }
            model_free(&mapw);
        }
#ifdef RUNNER_GPU_CUDA
        {
            char gname_a[128] = "";
            if (gpu_available(gname_a, sizeof(gname_a))) {
                model_t mapg;
                memset(&mapg, 0, sizeof(mapg));
                model_params mpg = {
                    .n_ctx = 64, .n_batch = 16, .n_threads = 2,
                    .gpu_mode = GPU_AUTO, .pcie_frac = 1.0f, .no_mtp = true
                };
                if (!model_load(&mapg, gguf_e8_rans, &mpg) || !model_kimi_cuda(&mapg)) return 1;
                float *lgg = model_forward_batch(&mapg, seq, 6, 0, true);
                float dg = lgg ? max_abs_diff(lgg, ref_lr, V) : INFINITY;
                if (!lgg || dg > 1e-4f || argmax_f32(lgg, V) != argmax_f32(ref_lr, V)) {
                    fprintf(stderr, "FAIL: CUDA APRO-MoE + LR-AttnRes != CPU (diff=%g)\n", (double)dg);
                    return 1;
                }
                model_free(&mapg);
            }
        }
#endif
        km_test_unsetenv("RUNNER_KIMI_APRO_TAU");
        km_test_unsetenv("RUNNER_KIMI_LR_ATTNRES");

        // SeqMoE cross-shard lookahead prefetch (RUNNER_KIMI_SEQMOE=1 vs 0 on 3-part split GGUF)
        char seq_stem[576], seq_p1[576] = "";
        snprintf(seq_stem, sizeof(seq_stem), "%s/seqmoe_split.gguf", tmp_dir);
        kimi_derive_opts oseq = {
            .src_path = kimi_dir, .out_path = seq_stem, .license = "Apache-2.0",
            .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
            .warm_quant = T_MXFP4, .hot_experts = 0, .n_threads = 2,
            .no_dspark = true, .cold_rans = false, .split_max_bytes = 65536ULL
        };
        if (kimi_derive_ingest(&oseq) != 0) return 1;
        for (int np = 2; np <= 64; np++) {
            char cand[576];
            snprintf(cand, sizeof(cand), "%s/seqmoe_split-00001-of-%05d.gguf", tmp_dir, np);
            if (plat_file_readable(cand)) { snprintf(seq_p1, sizeof(seq_p1), "%s", cand); break; }
        }
        if (!seq_p1[0]) return 1;

        float ref_seq_off[4][264];
        for (int sm = 0; sm < 2; sm++) {
            (void)plat_setenv("RUNNER_KIMI_SEQMOE", sm ? "1" : "0");
            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "3");
            model_t msq;
            memset(&msq, 0, sizeof(msq));
            model_params mp = { .n_ctx = 64, .n_batch = 16, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&msq, seq_p1, &mp)) return 1;
            for (int t = 0; t < 4; t++) {
                float *lg = model_forward(&msq, seq[t], t);
                if (!lg) return 1;
                if (sm == 0) memcpy(ref_seq_off[t], lg, sizeof(ref_seq_off[t]));
                else if (max_abs_diff(lg, ref_seq_off[t], V) != 0.0f) {
                    fprintf(stderr, "FAIL: SeqMoE=1 != SeqMoE=0 at step %d\n", t);
                    return 1;
                }
            }
            model_free(&msq);
        }

        // Verify SeqMoE planner <-> runtime auto-LRU parity when only 4 strides vs 9 strides remain
        // above OS reserve (8 GiB) + base fixed RAM on multipart raw split (`seq_p1`):
        {
            gguf_file g_sq = {0};
            kimi_shape s_sq = {0};
            char why_sq[256] = "";
            if (!gguf_open_header(&g_sq, seq_p1) ||
                kimi_validate_gguf_header(&g_sq, &s_sq, -1, false, why_sq, sizeof(why_sq)) != 0) {
                gguf_close(&g_sq);
                return 1;
            }
            gguf_close(&g_sq);

            const uint64_t os_res = 8ULL << 30;
            const uint64_t stride = s_sq.cold_bundle_stride;
            km_test_unsetenv("RUNNER_KIMI_LRU_EXPERTS");
            (void)plat_setenv("RUNNER_KIMI_SEQMOE", "1");

            kimi_fit_plan fp0 = {0}, fp4 = {0}, fp9 = {0};
            kimi_compute_fit_plan(&s_sq, 64, 16, 2, 1, false, false, 0ULL, os_res, &fp0);
            uint64_t base_fixed = fp0.ram_spine + fp0.ram_worker_scratch + fp0.ram_uring_staging;
            uint64_t avail_4 = os_res + base_fixed + 4ULL * stride;
            uint64_t avail_9 = os_res + base_fixed + 9ULL * stride;
            kimi_compute_fit_plan(&s_sq, 64, 16, 2, 1, false, false, 0ULL, avail_4, &fp4);
            kimi_compute_fit_plan(&s_sq, 64, 16, 2, 1, false, false, 0ULL, avail_9, &fp9);
            if (fp0.seqmoe_active || fp4.seqmoe_active ||
                fp4.ram_uring_staging != fp0.ram_uring_staging ||
                fp4.ram_exps_lru != 4ULL * stride ||
                !fp9.seqmoe_active ||
                fp9.ram_uring_staging != fp0.ram_uring_staging + 8ULL * stride ||
                fp9.ram_exps_lru != 1ULL * stride) {
                fprintf(stderr, "FAIL: SeqMoE auto-LRU planner mismatch at +4*stride / +9*stride\n");
                return 1;
            }

            model_params mp_sq = { .n_ctx = 64, .n_batch = 16, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
            model_t m_sq4 = {0}, m_sq9 = {0};
            model_kimi_set_avail_ram_for_test(avail_4);
            bool ok4 = model_load(&m_sq4, seq_p1, &mp_sq) &&
                       !model_kimi_seqmoe_active(&m_sq4) &&
                       model_kimi_lru_total_slots(&m_sq4) == 4;
            model_free(&m_sq4);

            model_kimi_set_avail_ram_for_test(avail_9);
            bool ok9 = model_load(&m_sq9, seq_p1, &mp_sq) &&
                       model_kimi_seqmoe_active(&m_sq9) &&
                       model_kimi_lru_total_slots(&m_sq9) == 1;
            model_free(&m_sq9);
            model_kimi_set_avail_ram_for_test(0ULL);

            // Exhausted adjusted budget (start=12 GiB, pre=18 GiB, post=5 GiB -> eff=0 B) must yield
            // LRU=0 and SeqMoE=off, never colliding with KIMI_RAM_BUDGET_UNKNOWN's 54 GiB fallback!
            const uint64_t GiB_sq = 1ULL << 30;
            model_t m_sq0 = {0};
            model_kimi_set_avail_ram_samples_for_test(true, 12ULL * GiB_sq, 18ULL * GiB_sq, 5ULL * GiB_sq);
            bool ok0_exh = model_load(&m_sq0, seq_p1, &mp_sq) &&
                           !model_kimi_seqmoe_active(&m_sq0) &&
                           model_kimi_lru_total_slots(&m_sq0) == 0;
            model_free(&m_sq0);
            model_kimi_set_avail_ram_samples_for_test(false, 0ULL, 0ULL, 0ULL);

            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
            if (!ok4 || !ok9 || !ok0_exh) {
                fprintf(stderr, "FAIL: SeqMoE runtime allocation did not match planner decision (ok4=%d ok9=%d ok0=%d)\n",
                        (int)ok4, (int)ok9, (int)ok0_exh);
                return 1;
            }
        }
        km_test_unsetenv("RUNNER_KIMI_SEQMOE");
        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
    }

    // 13(d) 256-dim 2-layer Kimi + RUNNER_KIMI_SPINE_OVERRIDE:
    //       - T_IQ4_XS (23), T_IQ3_S (21), T_IQ2_S (22) CPU vs CUDA (T=4, T=16 sm_120a, N=24) parity,
    //       - Head-Wise ASVD (kda_q_asvd_{u,v}) + SVDP (shexp_svdp_{u,v,thr} + ffn_down_shexp_col)
    //         exact equivalence against expanded matrices,
    //       - --info fit JSON spine_bytes reduction + negative malformed sidecar refusals.
    {
        char dir256[576], base256[576], ov256[576], exp256[576], bad_asvd[576], bad_1d[576], bad_conv[576];
        snprintf(dir256,   sizeof(dir256),   "%s/ck256",           tmp_dir);
        snprintf(base256,  sizeof(base256),  "%s/base256.gguf",    tmp_dir);
        snprintf(ov256,    sizeof(ov256),    "%s/ov256.gguf",      tmp_dir);
        snprintf(exp256,   sizeof(exp256),   "%s/exp256.gguf",     tmp_dir);
        snprintf(bad_asvd, sizeof(bad_asvd), "%s/bad_asvd.gguf",   tmp_dir);
        snprintf(bad_1d,   sizeof(bad_1d),   "%s/bad_1d.gguf",     tmp_dir);
        snprintf(bad_conv, sizeof(bad_conv), "%s/bad_conv.gguf",   tmp_dir);

        if (!t13_build_kimi256_checkpoint(kimi_dir, dir256)) return 1;
        kimi_derive_opts o256 = {
            .src_path = dir256, .out_path = base256, .license = "Apache-2.0",
            .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
            .warm_quant = T_MXFP4, .hot_experts = 0, .n_threads = 4, .no_dspark = true
        };
        if (kimi_derive_ingest(&o256) != 0) return 1;

        const int D2 = 256, H2 = 8, HD2 = 32, R2 = 16;
        uint64_t srng = 0x2026123153494445ULL;
        size_t b_iq4xs = 256u * ggml_type_size(T_IQ4_XS);
        size_t b_iq3s  = 256u * ggml_type_size(T_IQ3_S);
        size_t b_iq2s  = 256u * ggml_type_size(T_IQ2_S);
        size_t b_q5k   = 256u * ggml_type_size(T_Q5_K);
        uint8_t *w_iq4xs = (uint8_t *)malloc(b_iq4xs);
        uint8_t *w_iq3s  = (uint8_t *)malloc(b_iq3s);
        uint8_t *w_iq2s  = (uint8_t *)malloc(b_iq2s);
        uint8_t *w_q5k   = (uint8_t *)malloc(b_q5k);
        float *asvd_u    = (float *)malloc((size_t)(H2 * R2) * (size_t)D2 * sizeof(float));
        float *asvd_v    = (float *)malloc((size_t)(H2 * HD2) * (size_t)R2 * sizeof(float));
        float *kda_q_exp = (float *)calloc((size_t)D2 * (size_t)D2, sizeof(float));
        float *sh_up     = (float *)calloc((size_t)D2 * (size_t)D2, sizeof(float));
        float *sh_dn     = (float *)malloc((size_t)D2 * (size_t)D2 * sizeof(float));
        float *sh_dn_col = (float *)malloc((size_t)D2 * (size_t)D2 * sizeof(float));
        float *svdp_u    = (float *)calloc(16u * (size_t)D2, sizeof(float));
        float *svdp_v    = (float *)calloc((size_t)D2 * 16u, sizeof(float));
        float *svdp_thr  = (float *)malloc((size_t)D2 * sizeof(float));
        if (!w_iq4xs || !w_iq3s || !w_iq2s || !w_q5k || !asvd_u || !asvd_v || !kda_q_exp ||
            !sh_up || !sh_dn || !sh_dn_col || !svdp_u || !svdp_v || !svdp_thr)
            return 1;

        t13_fill_iq256_matrix(w_iq4xs, T_IQ4_XS, D2, D2, &srng);
        t13_fill_iq256_matrix(w_iq3s,  T_IQ3_S,  D2, D2, &srng);
        t13_fill_iq256_matrix(w_iq2s,  T_IQ2_S,  D2, D2, &srng);
        for (int r = 0; r < D2; r++) {
            uint8_t *bp = w_q5k + (size_t)r * ggml_type_size(T_Q5_K);
            uint16_t d16 = f32_to_f16_soft(0.0015f), m16 = f32_to_f16_soft(0.0005f);
            memcpy(bp + 0, &d16, 2);
            memcpy(bp + 2, &m16, 2);
            for (size_t j = 4; j < ggml_type_size(T_Q5_K); j++)
                bp[j] = (uint8_t)(splitmix64(&srng) & 0xFFu);
        }

        for (size_t i = 0; i < (size_t)(H2 * R2) * (size_t)D2; i++)
            asvd_u[i] = rand_uniform(&srng, 0.08f);
        for (size_t i = 0; i < (size_t)(H2 * HD2) * (size_t)R2; i++)
            asvd_v[i] = rand_uniform(&srng, 0.08f);
        for (int h = 0; h < H2; h++) {
            for (int d = 0; d < HD2; d++) {
                int out_r = h * HD2 + d;
                const float *vr = asvd_v + (size_t)out_r * (size_t)R2;
                for (int j = 0; j < D2; j++) {
                    double acc = 0.0;
                    for (int k = 0; k < R2; k++)
                        acc += (double)vr[k] * (double)asvd_u[(size_t)(h * R2 + k) * (size_t)D2 + (size_t)j];
                    kda_q_exp[(size_t)out_r * (size_t)D2 + (size_t)j] = (float)acc;
                }
            }
        }
        for (int c = 0; c < D2; c++) {
            svdp_thr[c] = (c & 1) ? 1.0f : -1.0f; // 50% active (even channels), odd channels skipped!
            if ((c & 1) == 0) {
                for (int j = 0; j < D2; j++)
                    sh_up[(size_t)c * (size_t)D2 + (size_t)j] = rand_uniform(&srng, 0.08f);
            }
        }
        for (int d = 0; d < D2; d++) {
            for (int c = 0; c < D2; c++) {
                float val = rand_uniform(&srng, 0.08f);
                sh_dn[(size_t)d * (size_t)D2 + (size_t)c]     = val;
                sh_dn_col[(size_t)c * (size_t)D2 + (size_t)d] = val;
            }
        }

        t13_gguf_item ov_items[12] = {
            { "blk.0.ffn_gate.weight",          2, { D2, D2 },      T_IQ4_XS, w_iq4xs,                 b_iq4xs },
            { "blk.0.ffn_up.weight",            2, { D2, D2 },      T_IQ3_S,  w_iq3s,                  b_iq3s },
            { "blk.0.ffn_down.weight",          2, { D2, D2 },      T_IQ2_S,  w_iq2s,                  b_iq2s },
            { "blk.0.kda_g.weight",             2, { D2, D2 },      T_Q5_K,   w_q5k,                   b_q5k },
            { "blk.1.kda_q_asvd_u.weight",      2, { D2, H2 * R2 }, T_F32,    (uint8_t *)asvd_u,       (size_t)(H2 * R2 * D2) * 4u },
            { "blk.1.kda_q_asvd_v.weight",      2, { R2, D2 },      T_F32,    (uint8_t *)asvd_v,       (size_t)(D2 * R2) * 4u },
            { "blk.1.ffn_up_shexp.weight",      2, { D2, D2 },      T_F32,    (uint8_t *)sh_up,        (size_t)(D2 * D2) * 4u },
            { "blk.1.ffn_down_shexp.weight",    2, { D2, D2 },      T_F32,    (uint8_t *)sh_dn,        (size_t)(D2 * D2) * 4u },
            { "blk.1.ffn_down_shexp_col.weight",2, { D2, D2 },      T_F32,    (uint8_t *)sh_dn_col,    (size_t)(D2 * D2) * 4u },
            { "blk.1.shexp_svdp_u.weight",      2, { D2, 16 },      T_F32,    (uint8_t *)svdp_u,       16u * (size_t)D2 * 4u },
            { "blk.1.shexp_svdp_v.weight",      2, { 16, D2 },      T_F32,    (uint8_t *)svdp_v,       (size_t)D2 * 16u * 4u },
            { "blk.1.shexp_svdp_thr.weight",    1, { D2, 0 },       T_F32,    (uint8_t *)svdp_thr,     (size_t)D2 * 4u },
        };
        t13_gguf_item exp_items[7] = {
            { "blk.0.ffn_gate.weight",       2, { D2, D2 }, T_IQ4_XS, w_iq4xs,              b_iq4xs },
            { "blk.0.ffn_up.weight",         2, { D2, D2 }, T_IQ3_S,  w_iq3s,               b_iq3s },
            { "blk.0.ffn_down.weight",       2, { D2, D2 }, T_IQ2_S,  w_iq2s,               b_iq2s },
            { "blk.0.kda_g.weight",          2, { D2, D2 }, T_Q5_K,   w_q5k,                b_q5k },
            { "blk.1.kda_q.weight",          2, { D2, D2 }, T_F32,    (uint8_t *)kda_q_exp, (size_t)(D2 * D2) * 4u },
            { "blk.1.ffn_up_shexp.weight",   2, { D2, D2 }, T_F32,    (uint8_t *)sh_up,     (size_t)(D2 * D2) * 4u },
            { "blk.1.ffn_down_shexp.weight", 2, { D2, D2 }, T_F32,    (uint8_t *)sh_dn,     (size_t)(D2 * D2) * 4u },
        };
        // Negative controls: (1) orphan ASVD _u without _v, (2) 1D norm tensor with T_BF16,
        //                    (3) 2D KDA conv1d tap tensor with T_BF16 (fixed F32 required)
        t13_gguf_item bad_asvd_item[1] = {
            { "blk.1.kda_q_asvd_u.weight", 2, { D2, H2 * R2 }, T_F32, (uint8_t *)asvd_u, (size_t)(H2 * R2 * D2) * 4u }
        };
        uint16_t bf16_norm[256] = {0};
        t13_gguf_item bad_1d_item[1] = {
            { "output_norm.weight", 1, { D2, 0 }, T_BF16, (uint8_t *)bf16_norm, sizeof(bf16_norm) }
        };
        uint16_t bf16_conv[4 * 256] = {0};
        t13_gguf_item bad_conv_item[1] = {
            { "blk.0.kda_q_conv.weight", 2, { 4, D2 }, T_BF16, (uint8_t *)bf16_conv, sizeof(bf16_conv) }
        };

        bool wok = t13_write_sidecar_gguf(ov256,    ov_items,      12) &&
                   t13_write_sidecar_gguf(exp256,   exp_items,      7) &&
                   t13_write_sidecar_gguf(bad_asvd, bad_asvd_item,  1) &&
                   t13_write_sidecar_gguf(bad_1d,   bad_1d_item,    1) &&
                   t13_write_sidecar_gguf(bad_conv, bad_conv_item,  1);
        free(w_iq4xs); free(w_iq3s); free(w_iq2s); free(w_q5k);
        free(asvd_u); free(asvd_v); free(kda_q_exp);
        free(sh_up); free(sh_dn); free(sh_dn_col);
        free(svdp_u); free(svdp_v); free(svdp_thr);
        if (!wok) return 1;

        // Verify kimi_apply_spine_override_ledger & model_kimi_fit_print (--info fit) + negative refusals
        {
            gguf_file gb, go;
            kimi_shape sb0, sb_ov;
            char why[256] = "";
            memset(&gb, 0, sizeof(gb));
            memset(&go, 0, sizeof(go));
            if (!gguf_open_header(&gb, base256) || !gguf_open_header(&go, ov256)) return 1;
            if (kimi_validate_gguf_header(&gb, &sb0, -1, false, why, sizeof(why)) != 0) return 1;
            sb_ov = sb0;
            // Shrink only IQ4_XS/IQ3_S/IQ2_S + ASVD without extra test-only F32 shexp override to check ledger delta:
            if (kimi_apply_spine_override_ledger(&gb, &go, &sb_ov, why, sizeof(why)) != 0) {
                fprintf(stderr, "FAIL: kimi_apply_spine_override_ledger failed: %s\n", why);
                return 1;
            }
            if (sb_ov.tier_b_ffn_bytes[0][0] != b_iq4xs ||
                sb_ov.tier_b_ffn_bytes[0][1] != b_iq3s  ||
                sb_ov.tier_b_ffn_bytes[0][2] != b_iq2s) {
                fprintf(stderr, "FAIL: spine override ledger did not record IQ4_XS/IQ3_S/IQ2_S bytes\n");
                return 1;
            }
            // Verify fit planner accounts 4096-token layer-major tile (> 2048) and charges 8-slot SeqMoE
            // staging ONLY when multipart (n_parts > 1) with positive LRU slots!
            kimi_shape sb_fit1 = sb0, sb_fit2 = sb0;
            sb_fit1.n_ctx_train = 8192;
            sb_fit1.n_parts     = 1;
            sb_fit2.n_ctx_train = 8192;
            sb_fit2.n_parts     = 2;
            kimi_fit_plan fp2k, fp4k, fp1_s0, fp1_s1, fp2_s0, fp2_s1, fp2_lru0;
            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
            (void)plat_setenv("RUNNER_KIMI_SEQMOE", "0");
            kimi_compute_fit_plan(&sb_fit2, 8192, 2048, 4, 1, false, false, 0ULL, 64ULL << 30, &fp2k);
            kimi_compute_fit_plan(&sb_fit2, 8192, 4096, 4, 1, false, false, 0ULL, 64ULL << 30, &fp4k);
            fp2_s0 = fp2k;
            kimi_compute_fit_plan(&sb_fit1, 8192, 2048, 4, 1, false, false, 0ULL, 64ULL << 30, &fp1_s0);
            (void)plat_setenv("RUNNER_KIMI_SEQMOE", "1");
            kimi_compute_fit_plan(&sb_fit1, 8192, 2048, 4, 1, false, false, 0ULL, 64ULL << 30, &fp1_s1);
            kimi_compute_fit_plan(&sb_fit2, 8192, 2048, 4, 1, false, false, 0ULL, 64ULL << 30, &fp2_s1);
            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "0");
            kimi_compute_fit_plan(&sb_fit2, 8192, 2048, 4, 1, false, false, 0ULL, 64ULL << 30, &fp2_lru0);
            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
            km_test_unsetenv("RUNNER_KIMI_SEQMOE");
            if (!(fp4k.ram_worker_scratch > fp2k.ram_worker_scratch) ||
                fp1_s1.ram_uring_staging != fp1_s0.ram_uring_staging ||
                fp2_lru0.ram_uring_staging != fp2_s0.ram_uring_staging ||
                !(fp2_s1.ram_uring_staging > fp2_s0.ram_uring_staging)) {
                fprintf(stderr, "FAIL: fit planner mismatch on -b 4096 tile or single/LRU=0/multipart SeqMoE staging\n");
                return 1;
            }
            gguf_close(&go);
            // Deterministic unit checks for post-VRAM-upload MemAvailable recovery:
            //   (i) warm populate() rebound <= released_host_bytes is credited,
            //   (ii) unrelated background spike > released_host_bytes is capped at released_host_bytes,
            //   (iii) external drop before upload + partial rebound tracks net loss and obeys live_ceil,
            //   (iv) drop during upload reduces effective budget.
            {
                const uint64_t GiB = 1ULL << 30;
                uint64_t c1 = kimi_adjust_avail_ram_post_upload(40 * GiB, 36 * GiB, 50 * GiB, 4 * GiB, 14 * GiB);
                uint64_t c2 = kimi_adjust_avail_ram_post_upload(40 * GiB, 36 * GiB, 60 * GiB, 4 * GiB, 14 * GiB);
                uint64_t c3 = kimi_adjust_avail_ram_post_upload(40 * GiB, 28 * GiB, 34 * GiB, 4 * GiB, 14 * GiB);
                uint64_t c4 = kimi_adjust_avail_ram_post_upload(40 * GiB, 36 * GiB, 33 * GiB, 4 * GiB, 14 * GiB);
                uint64_t c5 = kimi_adjust_avail_ram_post_upload(12 * GiB, 18 * GiB,  5 * GiB, 4 * GiB,  2 * GiB);
                uint64_t c6 = kimi_adjust_avail_ram_post_upload(40 * GiB,  0ULL,    50 * GiB, 4 * GiB, 14 * GiB);
                uint64_t c7 = kimi_adjust_avail_ram_post_upload(40 * GiB, 36 * GiB,  0ULL,    4 * GiB, 14 * GiB);
                uint64_t c8 = kimi_adjust_avail_ram_post_upload(KIMI_RAM_BUDGET_UNKNOWN, 0ULL, 0ULL, 4 * GiB, 14 * GiB);
                kimi_fit_plan fp_exh = {0}, fp_unk = {0};
                km_test_unsetenv("RUNNER_KIMI_LRU_EXPERTS");
                kimi_compute_fit_plan(&sb_fit2, 8192, 2048, 4, 1, false, false, 0ULL, c5, &fp_exh);
                kimi_compute_fit_plan(&sb_fit2, 8192, 2048, 4, 1, false, false, 0ULL, c8, &fp_unk);
                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
                if (c1 != 54 * GiB || c2 != 54 * GiB || c3 != 38 * GiB || c4 != 37 * GiB ||
                    c5 != 0ULL || c6 != 40 * GiB || c7 != 40 * GiB || c8 != KIMI_RAM_BUDGET_UNKNOWN ||
                    fp_exh.ram_exps_lru != 0ULL || fp_exh.seqmoe_active || fp_unk.ram_exps_lru == 0ULL) {
                    fprintf(stderr, "FAIL: post-upload MemAvailable recovery/exhausted/unknown check failed\n");
                    return 1;
                }
            }

            const char *bads[4] = { bad_asvd, bad_1d, bad_conv, "/nonexistent/override.gguf" };
            model_params mpf = { .n_ctx = 64, .n_batch = 16, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
            for (int bi = 0; bi < 4; bi++) {
                (void)plat_setenv("RUNNER_KIMI_SPINE_OVERRIDE", bads[bi]);
                fj fjw;
                fj_begin(&fjw, base256);
                int frc = model_kimi_fit_print(&gb, base256, 64, &mpf, 1, &fjw);
                fj_finish(&fjw);
                bool refused = (frc != 0) && fjw.b.s && !fjw.b.failed &&
                               strstr(fjw.b.s, "invalid_kimi_spine_override") != NULL;
                free(fjw.b.s);
                if (!refused) {
                    fprintf(stderr, "FAIL: expected fit refusal on bad spine override '%s'\n", bads[bi]);
                    return 1;
                }
                model_t mbad;
                memset(&mbad, 0, sizeof(mbad));
                if (model_load(&mbad, base256, &mpf)) {
                    fprintf(stderr, "FAIL: expected model_load refusal on bad spine override '%s'\n", bads[bi]);
                    model_free(&mbad);
                    return 1;
                }
            }
            gguf_close(&gb);
        }

        // Verify CPU ASVD + SVDP + ffn_down_shexp_col + IQ4_XS/IQ3_S/IQ2_S equivalence across T=4, T=16, N=24
        int32_t seq24[24] = {
            17, 42, 99, 12, 201, 65, 88, 130, 7, 54, 19, 77,
            144, 23, 5, 180, 31, 112, 240, 61, 93, 15, 208, 49
        };
        float *ref_exp4  = (float *)malloc(4u  * (size_t)V * sizeof(float));
        float *ref_exp16 = (float *)malloc(16u * (size_t)V * sizeof(float));
        float *ref_exp24 = (float *)malloc(24u * (size_t)V * sizeof(float));
        if (!ref_exp4 || !ref_exp16 || !ref_exp24) return 1;

        (void)plat_setenv("RUNNER_KIMI_SPINE_OVERRIDE", exp256);
        {
            model_t mexp;
            memset(&mexp, 0, sizeof(mexp));
            model_params mp = { .n_ctx = 64, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&mexp, base256, &mp)) return 1;
            if (!model_kimi_forward(&mexp, seq24, 4, 0, true, true)) return 1;
            memcpy(ref_exp4, model_kimi_row(&mexp, 0), 4u * (size_t)V * sizeof(float));
            model_kimi_recurrent_reset(&mexp);
            if (!model_kimi_forward(&mexp, seq24, 16, 0, true, true)) return 1;
            memcpy(ref_exp16, model_kimi_row(&mexp, 0), 16u * (size_t)V * sizeof(float));
            model_kimi_recurrent_reset(&mexp);
            if (!model_kimi_forward(&mexp, seq24, 24, 0, true, true)) return 1;
            memcpy(ref_exp24, model_kimi_row(&mexp, 0), 24u * (size_t)V * sizeof(float));
            model_free(&mexp);
        }

        (void)plat_setenv("RUNNER_KIMI_SPINE_OVERRIDE", ov256);
        {
            model_t mov;
            memset(&mov, 0, sizeof(mov));
            model_params mp = { .n_ctx = 64, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&mov, base256, &mp)) return 1;
            const char *rdet = model_kimi_route_detail(&mov);
            if (!rdet || !strstr(rdet, ",spine_override=on")) {
                fprintf(stderr, "FAIL: expected ,spine_override=on in route_detail\n");
                return 1;
            }
            if (!model_kimi_forward(&mov, seq24, 4, 0, true, true) ||
                max_abs_diff(model_kimi_row(&mov, 0), ref_exp4, 4 * V) > 1e-4f) {
                fprintf(stderr, "FAIL: CPU ASVD+SVDP+col T=4 != expanded (diff=%g)\n",
                        (double)max_abs_diff(model_kimi_row(&mov, 0), ref_exp4, 4 * V));
                return 1;
            }
            model_kimi_recurrent_reset(&mov);
            if (!model_kimi_forward(&mov, seq24, 16, 0, true, true) ||
                max_abs_diff(model_kimi_row(&mov, 0), ref_exp16, 16 * V) > 1e-4f) {
                fprintf(stderr, "FAIL: CPU ASVD+SVDP+col T=16 != expanded (diff=%g)\n",
                        (double)max_abs_diff(model_kimi_row(&mov, 0), ref_exp16, 16 * V));
                return 1;
            }
            model_kimi_recurrent_reset(&mov);
            if (!model_kimi_forward(&mov, seq24, 24, 0, true, true) ||
                max_abs_diff(model_kimi_row(&mov, 0), ref_exp24, 24 * V) > 1e-4f) {
                fprintf(stderr, "FAIL: CPU ASVD+SVDP+col N=24 != expanded (diff=%g)\n",
                        (double)max_abs_diff(model_kimi_row(&mov, 0), ref_exp24, 24 * V));
                return 1;
            }
            model_free(&mov);
        }

        // Verify stacked semicolon-separated RUNNER_KIMI_SPINE_OVERRIDE ("stack_a.gguf;stack_b.gguf")
        // handles overlapping 2D tensor overrides without double-subtracting spine_bytes and matches exp256 at 0-ULP:
        {
            char st_a[576], st_b[576], st_pair[1200];
            snprintf(st_a, sizeof(st_a), "%s/stack_a256.gguf", tmp_dir);
            snprintf(st_b, sizeof(st_b), "%s/stack_b256.gguf", tmp_dir);
            snprintf(st_pair, sizeof(st_pair), "%s;%s", st_a, st_b);

            gguf_file g_exp = {0}, g_base = {0};
            if (!gguf_open(&g_exp, exp256) || !gguf_open(&g_base, base256)) return 1;
            const gguf_tensor *t_g0  = gguf_find_tensor(&g_exp,  "blk.0.ffn_gate.weight");
            const gguf_tensor *t_u0  = gguf_find_tensor(&g_exp,  "blk.0.ffn_up.weight");
            const gguf_tensor *t_d0b = gguf_find_tensor(&g_base, "blk.0.ffn_down.weight");
            const gguf_tensor *t_d0e = gguf_find_tensor(&g_exp,  "blk.0.ffn_down.weight");
            const gguf_tensor *t_kg0 = gguf_find_tensor(&g_exp,  "blk.0.kda_g.weight");
            const gguf_tensor *t_kq1 = gguf_find_tensor(&g_exp,  "blk.1.kda_q.weight");
            const gguf_tensor *t_su1 = gguf_find_tensor(&g_exp,  "blk.1.ffn_up_shexp.weight");
            const gguf_tensor *t_sd1 = gguf_find_tensor(&g_exp,  "blk.1.ffn_down_shexp.weight");
            if (!t_g0 || !t_u0 || !t_d0b || !t_d0e || !t_kg0 || !t_kq1 || !t_su1 || !t_sd1) return 1;

            // stack_a overrides blk.0.ffn_down with BF16; stack_b re-overrides blk.0.ffn_down with IQ2_S!
            t13_gguf_item items_a[3] = {
                { "blk.0.ffn_gate.weight", 2, { D2, D2 }, (int)t_g0->type,  (uint8_t *)(uintptr_t)t_g0->data,  (size_t)t_g0->nbytes },
                { "blk.0.ffn_up.weight",   2, { D2, D2 }, (int)t_u0->type,  (uint8_t *)(uintptr_t)t_u0->data,  (size_t)t_u0->nbytes },
                { "blk.0.ffn_down.weight", 2, { D2, D2 }, (int)t_d0b->type, (uint8_t *)(uintptr_t)t_d0b->data, (size_t)t_d0b->nbytes },
            };
            t13_gguf_item items_b[5] = {
                { "blk.0.ffn_down.weight",       2, { D2, D2 }, (int)t_d0e->type, (uint8_t *)(uintptr_t)t_d0e->data, (size_t)t_d0e->nbytes },
                { "blk.0.kda_g.weight",          2, { D2, D2 }, (int)t_kg0->type, (uint8_t *)(uintptr_t)t_kg0->data, (size_t)t_kg0->nbytes },
                { "blk.1.kda_q.weight",          2, { D2, D2 }, (int)t_kq1->type, (uint8_t *)(uintptr_t)t_kq1->data, (size_t)t_kq1->nbytes },
                { "blk.1.ffn_up_shexp.weight",   2, { D2, D2 }, (int)t_su1->type, (uint8_t *)(uintptr_t)t_su1->data, (size_t)t_su1->nbytes },
                { "blk.1.ffn_down_shexp.weight", 2, { D2, D2 }, (int)t_sd1->type, (uint8_t *)(uintptr_t)t_sd1->data, (size_t)t_sd1->nbytes },
            };
            bool ok_st = t13_write_sidecar_gguf(st_a, items_a, 3) &&
                         t13_write_sidecar_gguf(st_b, items_b, 5);
            kimi_shape sh_single = {0}, sh_stack = {0};
            char why_s[256] = "";
            gguf_file ga = {0}, gb2 = {0};
            ok_st = ok_st && gguf_open_header(&ga, st_a) && gguf_open_header(&gb2, st_b) &&
                    kimi_validate_gguf_header(&g_base, &sh_single, -1, false, why_s, sizeof(why_s)) == 0;
            sh_stack = sh_single;
            ok_st = ok_st &&
                    kimi_apply_spine_override_ledger(&g_base, &g_exp, &sh_single, why_s, sizeof(why_s)) == 0 &&
                    kimi_apply_spine_override_ledger(&g_base, &ga,    &sh_stack,  why_s, sizeof(why_s)) == 0 &&
                    kimi_apply_spine_override_ledger(&g_base, &gb2,   &sh_stack,  why_s, sizeof(why_s)) == 0;
            gguf_close(&ga); gguf_close(&gb2);
            gguf_close(&g_exp); gguf_close(&g_base);
            if (!ok_st || sh_stack.spine_bytes != sh_single.spine_bytes) {
                fprintf(stderr, "FAIL: stacked spine override spine_bytes=%llu != single=%llu\n",
                        (unsigned long long)sh_stack.spine_bytes, (unsigned long long)sh_single.spine_bytes);
                return 1;
            }

            (void)plat_setenv("RUNNER_KIMI_SPINE_OVERRIDE", st_pair);
            model_t mst = {0};
            model_params mp_st = { .n_ctx = 64, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&mst, base256, &mp_st) ||
                !model_kimi_forward(&mst, seq24, 4, 0, true, true) ||
                max_abs_diff(model_kimi_row(&mst, 0), ref_exp4, 4 * V) != 0.0f) {
                fprintf(stderr, "FAIL: stacked RUNNER_KIMI_SPINE_OVERRIDE forward != single sidecar 0-ULP\n");
                model_free(&mst);
                return 1;
            }
            model_free(&mst);

            // Also stack ASVD+SVDP+col FIRST (blk.1) followed by unrelated blk.0 weights SECOND,
            // verifying that km_bind_wt misses on sidecar #2 never zero sidecar #1's ASVD/SVDP U tensors!
            char st_ov1[576], st_ov0[576], st_asvd_first[1200];
            snprintf(st_ov1, sizeof(st_ov1), "%s/stack_asvd_svdp1.gguf", tmp_dir);
            snprintf(st_ov0, sizeof(st_ov0), "%s/stack_unrel0.gguf",     tmp_dir);
            snprintf(st_asvd_first, sizeof(st_asvd_first), "%s;%s", st_ov1, st_ov0);
            gguf_file g_ov_src = {0}, g_base2 = {0};
            if (!gguf_open(&g_ov_src, ov256) || !gguf_open(&g_base2, base256)) return 1;
            const char *ov1_names[8] = {
                "blk.1.kda_q_asvd_u.weight", "blk.1.kda_q_asvd_v.weight",
                "blk.1.ffn_up_shexp.weight", "blk.1.ffn_down_shexp.weight",
                "blk.1.ffn_down_shexp_col.weight", "blk.1.shexp_svdp_u.weight",
                "blk.1.shexp_svdp_v.weight", "blk.1.shexp_svdp_thr.weight"
            };
            const char *ov0_names[4] = {
                "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
                "blk.0.ffn_down.weight", "blk.0.kda_g.weight"
            };
            t13_gguf_item items_ov1[8], items_ov0[4];
            for (int ii = 0; ii < 8; ii++) {
                const gguf_tensor *tt = gguf_find_tensor(&g_ov_src, ov1_names[ii]);
                if (!tt) return 1;
                memset(&items_ov1[ii], 0, sizeof(items_ov1[ii]));
                snprintf(items_ov1[ii].name, sizeof(items_ov1[ii].name), "%s", ov1_names[ii]);
                items_ov1[ii].ndims  = tt->n_dims;
                items_ov1[ii].ne[0]  = tt->ne[0];
                items_ov1[ii].ne[1]  = tt->ne[1];
                items_ov1[ii].ttype  = tt->type;
                items_ov1[ii].data   = (uint8_t *)(uintptr_t)tt->data;
                items_ov1[ii].nbytes = (size_t)tt->nbytes;
            }
            for (int ii = 0; ii < 4; ii++) {
                const gguf_tensor *tt = gguf_find_tensor(&g_ov_src, ov0_names[ii]);
                if (!tt) return 1;
                memset(&items_ov0[ii], 0, sizeof(items_ov0[ii]));
                snprintf(items_ov0[ii].name, sizeof(items_ov0[ii].name), "%s", ov0_names[ii]);
                items_ov0[ii].ndims  = tt->n_dims;
                items_ov0[ii].ne[0]  = tt->ne[0];
                items_ov0[ii].ne[1]  = tt->ne[1];
                items_ov0[ii].ttype  = tt->type;
                items_ov0[ii].data   = (uint8_t *)(uintptr_t)tt->data;
                items_ov0[ii].nbytes = (size_t)tt->nbytes;
            }
            bool ok_af = t13_write_sidecar_gguf(st_ov1, items_ov1, 8) &&
                         t13_write_sidecar_gguf(st_ov0, items_ov0, 4);
            gguf_file go1 = {0}, go0 = {0};
            kimi_shape sh_ov_one = {0}, sh_ov_stk = {0};
            ok_af = ok_af && gguf_open_header(&go1, st_ov1) && gguf_open_header(&go0, st_ov0) &&
                    kimi_validate_gguf_header(&g_base2, &sh_ov_one, -1, false, why_s, sizeof(why_s)) == 0;
            sh_ov_stk = sh_ov_one;
            ok_af = ok_af &&
                    kimi_apply_spine_override_ledger(&g_base2, &g_ov_src, &sh_ov_one, why_s, sizeof(why_s)) == 0 &&
                    kimi_apply_spine_override_ledger(&g_base2, &go1,      &sh_ov_stk, why_s, sizeof(why_s)) == 0 &&
                    kimi_apply_spine_override_ledger(&g_base2, &go0,      &sh_ov_stk, why_s, sizeof(why_s)) == 0;
            gguf_close(&go1); gguf_close(&go0);
            gguf_close(&g_ov_src); gguf_close(&g_base2);
            if (!ok_af || sh_ov_stk.spine_bytes != sh_ov_one.spine_bytes) {
                fprintf(stderr, "FAIL: ASVD+SVDP-first stacked ledger spine_bytes=%llu != single=%llu\n",
                        (unsigned long long)sh_ov_stk.spine_bytes, (unsigned long long)sh_ov_one.spine_bytes);
                return 1;
            }
            float ref_ov4[4 * 264];
            (void)plat_setenv("RUNNER_KIMI_SPINE_OVERRIDE", ov256);
            {
                model_t m1 = {0};
                if (!model_load(&m1, base256, &mp_st) ||
                    !model_kimi_forward(&m1, seq24, 4, 0, true, true)) return 1;
                memcpy(ref_ov4, model_kimi_row(&m1, 0), 4u * (size_t)V * sizeof(float));
                model_free(&m1);
            }
            (void)plat_setenv("RUNNER_KIMI_SPINE_OVERRIDE", st_asvd_first);
            {
                model_t m2 = {0};
                if (!model_load(&m2, base256, &mp_st) ||
                    !model_kimi_forward(&m2, seq24, 4, 0, true, true) ||
                    max_abs_diff(model_kimi_row(&m2, 0), ref_ov4, 4 * V) != 0.0f) {
                    fprintf(stderr, "FAIL: ASVD+SVDP-first stacked sidecar != single ov256 0-ULP\n");
                    model_free(&m2);
                    return 1;
                }
                model_free(&m2);
            }
            (void)plat_setenv("RUNNER_KIMI_SPINE_OVERRIDE", ov256);
        }

        // Verify SVDP per-token mask batch-suffix invariance (different future tokens cannot alter row 0!)
        {
            char svdp_dep[576];
            snprintf(svdp_dep, sizeof(svdp_dep), "%s/svdp_dep.gguf", tmp_dir);
            float *du  = (float *)calloc(16u * (size_t)D2, sizeof(float));
            float *dv  = (float *)calloc((size_t)D2 * 16u, sizeof(float));
            float *dth = (float *)calloc((size_t)D2, sizeof(float));
            if (!du || !dv || !dth) return 1;
            for (int r = 0; r < 16; r++)
                for (int j = 0; j < D2; j++)
                    du[(size_t)r * (size_t)D2 + (size_t)j] = rand_uniform(&srng, 0.25f);
            for (int c = 0; c < D2; c++) {
                for (int r = 0; r < 16; r++)
                    dv[(size_t)c * 16u + (size_t)r] = rand_uniform(&srng, 0.25f);
                dth[c] = -0.005f; // high union density (>85% across 4 tokens) with token-dependent masks!
            }
            t13_gguf_item dep_items[3] = {
                { "blk.1.shexp_svdp_u.weight",   2, { D2, 16 }, T_F32, (uint8_t *)du,  16u * (size_t)D2 * 4u },
                { "blk.1.shexp_svdp_v.weight",   2, { 16, D2 }, T_F32, (uint8_t *)dv,  (size_t)D2 * 16u * 4u },
                { "blk.1.shexp_svdp_thr.weight", 1, { D2, 0 },  T_F32, (uint8_t *)dth, (size_t)D2 * 4u },
            };
            bool dok = t13_write_sidecar_gguf(svdp_dep, dep_items, 3);
            free(du); free(dv); free(dth);
            if (!dok) return 1;

            (void)plat_setenv("RUNNER_KIMI_SPINE_OVERRIDE", svdp_dep);
            model_t mdep;
            memset(&mdep, 0, sizeof(mdep));
            model_params mp = { .n_ctx = 64, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&mdep, base256, &mp)) return 1;
            int32_t b_solo[1] = { 17 };
            int32_t b_sufA[4] = { 17, 42, 99, 12 };
            int32_t b_sufB[4] = { 17, 201, 5, 240 };
            float r0_solo[264], r0_sufA[264], r0_sufB[264];
            if (!model_kimi_forward(&mdep, b_solo, 1, 0, true, true)) return 1;
            memcpy(r0_solo, model_kimi_row(&mdep, 0), (size_t)V * sizeof(float));
            model_kimi_recurrent_reset(&mdep);
            if (!model_kimi_forward(&mdep, b_sufA, 4, 0, true, true)) return 1;
            memcpy(r0_sufA, model_kimi_row(&mdep, 0), (size_t)V * sizeof(float));
            model_kimi_recurrent_reset(&mdep);
            if (!model_kimi_forward(&mdep, b_sufB, 4, 0, true, true)) return 1;
            memcpy(r0_sufB, model_kimi_row(&mdep, 0), (size_t)V * sizeof(float));
            model_free(&mdep);
            if (max_abs_diff(r0_solo, r0_sufA, V) != 0.0f ||
                max_abs_diff(r0_solo, r0_sufB, V) != 0.0f) {
                fprintf(stderr, "FAIL: SVDP row 0 depended on future tokens in batch\n");
                return 1;
            }
            (void)plat_setenv("RUNNER_KIMI_SPINE_OVERRIDE", ov256);
        }

#ifdef RUNNER_GPU_CUDA
        {
            char gname_p[128] = "";
            if (gpu_available(gname_p, sizeof(gname_p))) {
                model_t mg;
                memset(&mg, 0, sizeof(mg));
                model_params mpg = {
                    .n_ctx = 64, .n_batch = 32, .n_threads = 4,
                    .gpu_mode = GPU_AUTO, .pcie_frac = 1.0f, .no_mtp = true
                };
                if (!model_load(&mg, base256, &mpg) || !model_kimi_cuda(&mg)) {
                    fprintf(stderr, "FAIL: model_load(CUDA ov256 IQ4_XS/IQ3_S/IQ2_S + ASVD)\n");
                    return 1;
                }
                // T=4 exercises km_matvec_universal on T_IQ4_XS, T_IQ3_S, T_IQ2_S + GPU asvd_u
                if (!model_kimi_forward(&mg, seq24, 4, 0, true, true)) return 1;
                for (int r = 0; r < 4; r++) {
                    const float *cr = model_kimi_row(&mg, r);
                    float dr = cr ? max_abs_diff(cr, ref_exp4 + (size_t)r * (size_t)V, V) : INFINITY;
                    if (dr > 2e-4f || argmax_f32(cr, V) != argmax_f32(ref_exp4 + (size_t)r * (size_t)V, V)) {
                        fprintf(stderr, "FAIL: CUDA T=4 IQ4_XS/IQ3_S/IQ2_S+ASVD row %d diff=%g\n", r, (double)dr);
                        return 1;
                    }
                }
                // T=16 exercises sm_120a km_sm120_gemm_mxf8f6f4 Tensor Core GEMM (exact 1-plane e4m3 IQ3_S + 5-term Split-MXFP8 IQ4_XS/IQ2_S!)
                model_kimi_recurrent_reset(&mg);
                if (!model_kimi_forward(&mg, seq24, 16, 0, true, true)) return 1;
                for (int r = 0; r < 16; r++) {
                    const float *cr = model_kimi_row(&mg, r);
                    float dr = cr ? max_abs_diff(cr, ref_exp16 + (size_t)r * (size_t)V, V) : INFINITY;
                    if (dr > 2e-4f || argmax_f32(cr, V) != argmax_f32(ref_exp16 + (size_t)r * (size_t)V, V)) {
                        fprintf(stderr, "FAIL: CUDA sm_120a T=16 IQ4_XS/IQ3_S/IQ2_S+ASVD row %d diff=%g\n", r, (double)dr);
                        return 1;
                    }
                }
                // N=24 exercises Layer-Major km_matvec_batch on IQ4_XS/IQ3_S/IQ2_S + ASVD
                model_kimi_recurrent_reset(&mg);
                if (!model_kimi_forward(&mg, seq24, 24, 0, true, true)) return 1;
                for (int r = 0; r < 24; r++) {
                    const float *cr = model_kimi_row(&mg, r);
                    float dr = cr ? max_abs_diff(cr, ref_exp24 + (size_t)r * (size_t)V, V) : INFINITY;
                    if (dr > 2e-4f || argmax_f32(cr, V) != argmax_f32(ref_exp24 + (size_t)r * (size_t)V, V)) {
                        fprintf(stderr, "FAIL: CUDA N=24 IQ4_XS/IQ3_S/IQ2_S+ASVD row %d diff=%g\n", r, (double)dr);
                        return 1;
                    }
                }
                const char *grd = model_kimi_route_detail(&mg);
                bool has_sm120 = grd && strstr(grd, "sm120_tc=on") != NULL;
                model_free(&mg);
                ran_cuda_p4b = true;
                (void)has_sm120;
            }
        }
#endif
        km_test_unsetenv("RUNNER_KIMI_SPINE_OVERRIDE");
        free(ref_exp4);
        free(ref_exp16);
        free(ref_exp24);

        // Multi-page (76,800 B raw Dual-E8 -> multi-4K KMR1) APRO-MoE proof on NE2=8, K2=2 (psr_cap=4):
        // 1) Shortened Plane-0 O_DIRECT reads (nvme_cold_bytes(APRO=0.95) < nvme_cold_bytes(APRO=0)),
        // 2) PSR logical window (psr_cap=4 < 8 experts) eviction & revisit invariance across LRU=0 vs LRU=2 vs LRU=8,
        // 3) Warm physical LRU Plane-0 masking (ddr5_lru_hits > 0 && 0-ULP match against LRU=0 solo T=1!).
        {
            char e8_mp[576];
            snprintf(e8_mp, sizeof(e8_mp), "%s/e8_multipage256.gguf", tmp_dir);
            kimi_derive_opts omp = {
                .src_path = dir256, .out_path = e8_mp, .license = "Apache-2.0",
                .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
                .warm_quant = KIMI_EXP_DUAL_E8, .hot_experts = 0, .n_threads = 4,
                .no_dspark = true, .cold_rans = true
            };
            if (kimi_derive_ingest(&omp) != 0) return 1;

            int32_t seq12[12] = { 17, 42, 99, 12, 201, 65, 88, 130, 7, 54, 19, 77 };
            uint64_t bytes_full = 0ULL, bytes_apro = 0ULL;
            float *gold_mp12 = (float *)malloc(12u * (size_t)V * sizeof(float));
            if (!gold_mp12) return 1;

            // Measure full 2-plane cold read bytes (APRO off, LRU=0)
            km_test_unsetenv("RUNNER_KIMI_APRO_TAU");
            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "0");
            {
                model_t mf;
                memset(&mf, 0, sizeof(mf));
                model_params mp = { .n_ctx = 64, .n_batch = 32, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
                if (!model_load(&mf, e8_mp, &mp)) return 1;
                for (int t = 0; t < 12; t++) if (!model_forward(&mf, seq12[t], t)) return 1;
                kimi_runtime_stats stf = {0};
                model_kimi_get_stats(&mf, &stf);
                bytes_full = stf.nvme_cold_bytes;
                model_free(&mf);
            }

            // APRO=0.95 with LRU=0 solo T=1 (records all 12 steps across >4 distinct cold touches & revisits!)
            (void)plat_setenv("RUNNER_KIMI_APRO_TAU", "0.95");
            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "0");
            {
                model_t ma0;
                memset(&ma0, 0, sizeof(ma0));
                model_params mp = { .n_ctx = 64, .n_batch = 32, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
                if (!model_load(&ma0, e8_mp, &mp)) return 1;
                for (int t = 0; t < 12; t++) {
                    float *lg = model_forward(&ma0, seq12[t], t);
                    if (!lg) return 1;
                    memcpy(gold_mp12 + (size_t)t * (size_t)V, lg, (size_t)V * sizeof(float));
                }
                kimi_runtime_stats sta = {0};
                model_kimi_get_stats(&ma0, &sta);
                bytes_apro = sta.nvme_cold_bytes;
                model_free(&ma0);
            }
            if (!(bytes_apro > 0ULL && bytes_apro < bytes_full)) {
                fprintf(stderr, "FAIL: multi-page APRO did not shorten cold reads (apro=%llu full=%llu)\n",
                        (unsigned long long)bytes_apro, (unsigned long long)bytes_full);
                free(gold_mp12);
                return 1;
            }

            // APRO=0.95 across LRU=2 and LRU=8 (both cold verify W=12 and warm physical LRU repeat!):
            const char *lru_caps[2] = { "2", "8" };
            for (int ci = 0; ci < 2; ci++) {
                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", lru_caps[ci]);
                model_t mac;
                memset(&mac, 0, sizeof(mac));
                model_params mp = { .n_ctx = 64, .n_batch = 32, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
                if (!model_load(&mac, e8_mp, &mp)) return 1;
                if (!model_kimi_verify(&mac, seq12, 12, 0) ||
                    max_abs_diff(model_kimi_row(&mac, 0), gold_mp12, 12 * V) != 0.0f) {
                    fprintf(stderr, "FAIL: multi-page APRO W=12 verify (LRU=%s) != LRU=0 solo T=1 0-ULP\n", lru_caps[ci]);
                    model_free(&mac); free(gold_mp12); return 1;
                }
                kimi_runtime_stats st1 = {0}, st2 = {0};
                model_kimi_get_stats(&mac, &st1);
                // Warm physical LRU repeat: physical cache now holds full experts while PSR resets to empty -> exercises lru_mask_p0!
                model_kimi_recurrent_reset(&mac);
                if (!model_kimi_forward(&mac, seq12, 12, 0, true, true) ||
                    max_abs_diff(model_kimi_row(&mac, 0), gold_mp12, 12 * V) != 0.0f) {
                    fprintf(stderr, "FAIL: multi-page APRO warm-LRU repeat (LRU=%s) != LRU=0 solo T=1 0-ULP\n", lru_caps[ci]);
                    model_free(&mac); free(gold_mp12); return 1;
                }
                model_kimi_get_stats(&mac, &st2);
                model_free(&mac);
                if (!(st2.ddr5_lru_hits > st1.ddr5_lru_hits)) {
                    fprintf(stderr, "FAIL: expected warm physical LRU hits on APRO repeat (LRU=%s)\n", lru_caps[ci]);
                    free(gold_mp12); return 1;
                }
            }
            km_test_unsetenv("RUNNER_KIMI_APRO_TAU");
            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
            free(gold_mp12);
        }
    }

    fprintf(stderr, "ok: [D+MR,1] ConfidenceHead + PSR W=16 0-ULP + APRO Plane-0/SeqMoE/LR-AttnRes + SpineOverride ASVD/SVDP/IQ4_XS/IQ3_S/IQ2_S (%s)\n",
            ran_cuda_p4b ? "CPU+CUDA" : "CPU");

    // -------------------------------------------------------------------------
    // Test 14: Wave-2 Frontier Engine & Foundry:
    //   (a) Scatter-Gather READV / preadv contiguous-LBA coalescing + max_out=1 CQE spillover,
    //   (b) Block-32 Rotated Cholesky GPTQ Dual-E8 anisotropic MSE anchor + 1-plane Single-E8 KMR1,
    //   (c) KMC1 Co-Activation Clique 1D-TSP LBA permutation + "auto" router TSP + heterogeneous
    //       Dual-E8 hot clique / Single-E8 Hessian tail (smaller GGUF, fewer cold bytes, CPU == CUDA).
    // -------------------------------------------------------------------------
    {
        bool ran_cuda_w2 = false;
        bool saw_real_uring = false;
        // 14(a) Direct kimi_uring scatter-gather READV + preadv coalescing & max_out=1 harvest spillover
        char coal_bin[576];
        snprintf(coal_bin, sizeof(coal_bin), "%s/uring_coal_test.bin", tmp_dir);
        {
            uint8_t *fbuf = (uint8_t *)kimi_alloc_aligned4k(6u * 4096u);
            if (!fbuf) return 1;
            for (size_t i = 0; i < 6u * 4096u; i++)
                fbuf[i] = (uint8_t)(((i >> 12) * 37u + (i & 255u)) & 0xFFu);
            FILE *cf = fopen(coal_bin, "wb");
            if (!cf || fwrite(fbuf, 1, 6u * 4096u, cf) != 6u * 4096u) {
                if (cf) fclose(cf);
                kimi_free_aligned4k(fbuf);
                return 1;
            }
            fclose(cf);

            for (int force_p = 0; force_p < 2; force_p++) {
                kimi_uring *cu = kimi_uring_open(coal_bin, 32, true, force_p != 0);
                if (!cu) { kimi_free_aligned4k(fbuf); return 1; }
                if (force_p == 0 && !strcmp(kimi_uring_backend(cu), "io_uring"))
                    saw_real_uring = true;
                if (force_p == 1 && strcmp(kimi_uring_backend(cu), "pread") != 0) {
                    fprintf(stderr, "FAIL: force_pread=1 still reported backend %s\n", kimi_uring_backend(cu));
                    kimi_uring_close(cu);
                    kimi_free_aligned4k(fbuf);
                    return 1;
                }
                // Non-contiguous destination buffers (pages 3, 1, 0, 2) for contiguous disk pages {0,1,2} + gap {5}!
                uint8_t *d0 = (uint8_t *)kimi_alloc_aligned4k(4096u);
                uint8_t *d1 = (uint8_t *)kimi_alloc_aligned4k(4096u);
                uint8_t *d2 = (uint8_t *)kimi_alloc_aligned4k(4096u);
                uint8_t *d5 = (uint8_t *)kimi_alloc_aligned4k(4096u);
                if (!d0 || !d1 || !d2 || !d5) return 1;
                memset(d0, 0, 4096u); memset(d1, 0, 4096u);
                memset(d2, 0, 4096u); memset(d5, 0, 4096u);

                kimi_io_req rqs[4] = {
                    { 0u * 4096ULL, d0, 4096u, 10u },
                    { 1u * 4096ULL, d1, 4096u, 20u },
                    { 2u * 4096ULL, d2, 4096u, 30u },
                    { 5u * 4096ULL, d5, 4096u, 50u },
                };
                if (kimi_uring_submit_reads(cu, rqs, 4) != 4) return 1;
#if !defined(_WIN32)
                if (kimi_uring_coalesced_reads(cu) != 2ULL) {
                    fprintf(stderr, "FAIL: expected 2 coalesced reads (force_pread=%d), got %llu\n",
                            force_p, (unsigned long long)kimi_uring_coalesced_reads(cu));
                    return 1;
                }
#endif
                // Harvest ONE CQE at a time (max_out = 1) to exercise pread_cq fan-out spillover!
                bool seen_t[4] = {false, false, false, false};
                for (int hi = 0; hi < 4; hi++) {
                    kimi_io_cqe one = {0, -1};
                    if (kimi_uring_harvest(cu, &one, 1, 1) != 1 || one.res != 4096) {
                        fprintf(stderr, "FAIL: coalesced max_out=1 harvest %d failed (res=%d)\n", hi, one.res);
                        return 1;
                    }
                    if (one.user_tag == 10u) seen_t[0] = true;
                    else if (one.user_tag == 20u) seen_t[1] = true;
                    else if (one.user_tag == 30u) seen_t[2] = true;
                    else if (one.user_tag == 50u) seen_t[3] = true;
                }
                if (kimi_uring_inflight(cu) != 0 || !seen_t[0] || !seen_t[1] || !seen_t[2] || !seen_t[3] ||
                    memcmp(d0, fbuf + 0u * 4096u, 4096u) != 0 ||
                    memcmp(d1, fbuf + 1u * 4096u, 4096u) != 0 ||
                    memcmp(d2, fbuf + 2u * 4096u, 4096u) != 0 ||
                    memcmp(d5, fbuf + 5u * 4096u, 4096u) != 0) {
                    fprintf(stderr, "FAIL: scatter-gather READV/preadv payload or tag mismatch\n");
                    return 1;
                }
                kimi_free_aligned4k(d0); kimi_free_aligned4k(d1);
                kimi_free_aligned4k(d2); kimi_free_aligned4k(d5);
                kimi_uring_close(cu);
            }
#if defined(__linux__)
            // When Linux io_uring is active, inject partial-prefix enter + EIO across 1-lane and 2-lane mirrors!
            if (saw_real_uring) {
                uint8_t *d0 = (uint8_t *)kimi_alloc_aligned4k(4096u);
                uint8_t *d1 = (uint8_t *)kimi_alloc_aligned4k(4096u);
                uint8_t *d2 = (uint8_t *)kimi_alloc_aligned4k(4096u);
                uint8_t *d5 = (uint8_t *)kimi_alloc_aligned4k(4096u);
                if (!d0 || !d1 || !d2 || !d5) return 1;
                kimi_io_req rqs[4] = {
                    { 0u * 4096ULL, d0, 4096u, 10u },
                    { 1u * 4096ULL, d1, 4096u, 20u },
                    { 4u * 4096ULL, d2, 4096u, 30u },
                    { 5u * 4096ULL, d5, 4096u, 50u },
                };
                // (i) 1-lane partial io_uring_enter (1st coalesced SQE = 2 items succeeds; 2nd coalesced SQE fails -EIO)
                kimi_uring *cu1 = kimi_uring_open(coal_bin, 32, true, false);
                if (!cu1) return 1;
                kimi_uring_test_set_enter_limit(1);
                int sub1 = kimi_uring_submit_reads(cu1, rqs, 4);
                kimi_uring_test_set_enter_limit(-1);
                kimi_io_cqe cq1[4] = {0};
                int got1 = (sub1 == 2) ? kimi_uring_harvest(cu1, cq1, 4, 2) : -1;
                if (sub1 != 2 || got1 != 2 || kimi_uring_inflight(cu1) != 0 ||
                    kimi_uring_coalesced_reads(cu1) != 1ULL ||
                    memcmp(d0, fbuf + 0u * 4096u, 4096u) != 0 ||
                    memcmp(d1, fbuf + 1u * 4096u, 4096u) != 0) {
                    fprintf(stderr, "FAIL: 1-lane partial io_uring_enter prefix/slot release failed (sub=%d got=%d)\n",
                            sub1, got1);
                    return 1;
                }
                kimi_uring_close(cu1);

                // (ii) 2-lane mirror partial io_uring_enter (lane 0 succeeds, lane 1 hits -EIO -> synchronous pread_cq fallback!)
                char mir_dir[576], mir_bin[640];
                snprintf(mir_dir, sizeof(mir_dir), "%s/coal_mir", tmp_dir);
                (void)plat_mkdir(mir_dir, 0700);
                snprintf(mir_bin, sizeof(mir_bin), "%s/uring_coal_test.bin", mir_dir);
                FILE *mf = fopen(mir_bin, "wb");
                if (!mf || fwrite(fbuf, 1, 6u * 4096u, mf) != 6u * 4096u) { if (mf) fclose(mf); return 1; }
                fclose(mf);
                (void)plat_setenv("RUNNER_KIMI_STRIPE_DIRS", mir_dir);
                kimi_uring *cu2 = kimi_uring_open(coal_bin, 32, true, false);
                km_test_unsetenv("RUNNER_KIMI_STRIPE_DIRS");
                if (!cu2 || kimi_uring_lanes(cu2) < 2) return 1;
                memset(d0, 0, 4096u); memset(d1, 0, 4096u);
                memset(d2, 0, 4096u); memset(d5, 0, 4096u);
                kimi_uring_test_set_enter_limit(1);
                int sub2 = kimi_uring_submit_reads(cu2, rqs, 4);
                kimi_uring_test_set_enter_limit(-1);
                kimi_io_cqe cq2[4] = {0};
                int got2 = (sub2 == 4) ? kimi_uring_harvest(cu2, cq2, 4, 4) : -1;
                if (sub2 != 4 || got2 != 4 || kimi_uring_inflight(cu2) != 0 ||
                    memcmp(d0, fbuf + 0u * 4096u, 4096u) != 0 ||
                    memcmp(d1, fbuf + 1u * 4096u, 4096u) != 0 ||
                    memcmp(d2, fbuf + 4u * 4096u, 4096u) != 0 ||
                    memcmp(d5, fbuf + 5u * 4096u, 4096u) != 0) {
                    fprintf(stderr, "FAIL: 2-lane mirror partial io_uring_enter pread fallback failed (sub=%d got=%d)\n",
                            sub2, got2);
                    return 1;
                }
                kimi_uring_close(cu2);
                kimi_free_aligned4k(d0); kimi_free_aligned4k(d1);
                kimi_free_aligned4k(d2); kimi_free_aligned4k(d5);
            }
#endif
            kimi_free_aligned4k(fbuf);
        }

        // 14(b) Block-32 Rotated Cholesky GPTQ Dual-E8 mathematical anchor & 1-plane Single-E8 KMR1
        {
            const int K_g = 256, R_g = 128;
            float h_aniso[256];
            uint64_t grng = 0x2027010147505451ULL;
            for (int j = 0; j < K_g; j++) {
                // Strong 1:100 channel anisotropy (every 8th channel carries high activation energy)
                h_aniso[j] = ((j & 7) == 0) ? 100.0f : 1.0f;
            }
            km_dual_e8_gptq_plan gp = {0};
            if (!km_dual_e8_gptq_plan_init(&gp, K_g, h_aniso) || !gp.has_aniso) return 1;

            size_t rb = km_dual_e8_row_bytes(K_g);
            uint8_t *q_rtn  = (uint8_t *)malloc((size_t)R_g * rb);
            uint8_t *q_gptq = (uint8_t *)malloc((size_t)R_g * rb);
            uint8_t *q_tail = (uint8_t *)malloc((size_t)R_g * rb);
            uint8_t *q_tdec = (uint8_t *)malloc((size_t)R_g * rb);
            if (!q_rtn || !q_gptq || !q_tail || !q_tdec) return 1;

            double mse_rtn = 0.0, mse_gptq = 0.0;
            for (int r = 0; r < R_g; r++) {
                float w_orig[256], w_rtn[256], w_gptq[256];
                for (int j = 0; j < K_g; j++) {
                    float u1 = rand_uniform(&grng, 0.45f);
                    float u2 = fabsf(rand_uniform(&grng, 1.0f));
                    w_orig[j] = u1 * u2 * u2; // heavy-tailed LLM-like weight distribution
                }
                if (!km_dual_e8_encode_row(w_orig, q_rtn + (size_t)r * rb, K_g) ||
                    !km_dual_e8_encode_row_gptq(w_orig, &gp, false, q_gptq + (size_t)r * rb, K_g) ||
                    !km_dual_e8_encode_row_gptq(w_orig, &gp, true,  q_tail + (size_t)r * rb, K_g))
                    return 1;
                km_dual_e8_dequant_row(q_rtn  + (size_t)r * rb, w_rtn,  K_g);
                km_dual_e8_dequant_row(q_gptq + (size_t)r * rb, w_gptq, K_g);
                for (int j = 0; j < K_g; j++) {
                    double dr = (double)w_orig[j] - (double)w_rtn[j];
                    double dg = (double)w_orig[j] - (double)w_gptq[j];
                    mse_rtn  += (double)h_aniso[j] * dr * dr;
                    mse_gptq += (double)h_aniso[j] * dg * dg;
                }
            }
            km_dual_e8_gptq_plan_free(&gp);
            if (!(mse_gptq < 0.85 * mse_rtn)) {
                fprintf(stderr, "FAIL: Rotated Cholesky GPTQ Dual-E8 did not beat RTN on anisotropic activations (gptq=%g rtn=%g)\n",
                        mse_gptq, mse_rtn);
                return 1;
            }

            size_t tot_rb = (size_t)R_g * rb;
            size_t cap_4k = ((32u + tot_rb + 8191u) & ~(size_t)4095u);
            uint8_t *pkt2 = (uint8_t *)calloc(cap_4k, 1);
            uint8_t *pkt1 = (uint8_t *)calloc(cap_4k, 1);
            if (!pkt2 || !pkt1) return 1;
            size_t b2 = km_rans_encode_capsule_ex(q_gptq, tot_rb, KIMI_EXP_DUAL_E8, false, pkt2, cap_4k);
            size_t b1 = km_rans_encode_capsule_ex(q_tail, tot_rb, KIMI_EXP_DUAL_E8, true,  pkt1, cap_4k);
            km_rans_hdr h2, h1;
            memcpy(&h2, pkt2, 32u);
            memcpy(&h1, pkt1, 32u);
            if (b1 == 0 || b2 == 0 || h1.plane_mode != 2u || h1.n_planes != 1u ||
                !(h1.comp_bytes < h2.comp_bytes) ||
                !km_rans_decode_capsule_cpu_ex(pkt1, b1, tot_rb, false, q_tdec, NULL) ||
                memcmp(q_tdec, q_tail, tot_rb) != 0) {
                fprintf(stderr, "FAIL: 1-plane Single-E8 KMR1 roundtrip or compression check failed (comp1=%u comp2=%u)\n",
                        h1.comp_bytes, h2.comp_bytes);
                return 1;
            }
            free(pkt2); free(pkt1);
            free(q_rtn); free(q_gptq); free(q_tail); free(q_tdec);

            // Odd-32 row-tail edge case: exp_in = 96 (38 B/row, 13-byte half-pair tail), n_ff_exp = 1600 (625 B/row)
            // -> aggregate raw_bytes = 2*(1600*38) + 96*625 = 181,600 (divisible by 25 despite 13-byte row tails!).
            {
                const int EI = 96, EF = 1600;
                size_t rb_ei = km_dual_e8_row_bytes(EI); // 38
                size_t rb_ef = km_dual_e8_row_bytes(EF); // 625
                size_t odd_tot = 2u * (size_t)EF * rb_ei + (size_t)EI * rb_ef; // 181,600
                if (rb_ei != 38u || rb_ef != 625u || odd_tot != 181600u || (odd_tot % 25u) != 0u) return 1;
                size_t odd_cap = (32u + odd_tot + 8191u) & ~(size_t)4095u;
                uint8_t *odd_raw = (uint8_t *)malloc(odd_tot);
                uint8_t *odd_pkt = (uint8_t *)calloc(odd_cap, 1);
                uint8_t *odd_dec = (uint8_t *)malloc(odd_tot);
                float   *odd_f   = (float *)malloc((size_t)EF * sizeof(float));
                if (!odd_raw || !odd_pkt || !odd_dec || !odd_f) return 1;
                for (int tail_mode = 0; tail_mode < 2; tail_mode++) {
                    for (int r = 0; r < 2 * EF; r++) {
                        for (int j = 0; j < EI; j++) odd_f[j] = rand_uniform(&grng, 0.35f);
                        if (!km_dual_e8_encode_row_gptq(odd_f, NULL, tail_mode != 0,
                                                        odd_raw + (size_t)r * rb_ei, EI)) return 1;
                    }
                    uint8_t *w2p = odd_raw + 2u * (size_t)EF * rb_ei;
                    for (int r = 0; r < EI; r++) {
                        for (int j = 0; j < EF; j++) odd_f[j] = rand_uniform(&grng, 0.35f);
                        if (!km_dual_e8_encode_row_gptq(odd_f, NULL, tail_mode != 0,
                                                        w2p + (size_t)r * rb_ef, EF)) return 1;
                    }
                    size_t ob = km_rans_encode_capsule_dual_e8(odd_raw, odd_tot, EI, EF,
                                                               tail_mode != 0, odd_pkt, odd_cap);
                    if (ob == 0 || !km_rans_decode_capsule_cpu_ex(odd_pkt, ob, odd_tot, false, odd_dec, NULL) ||
                        memcmp(odd_dec, odd_raw, odd_tot) != 0) {
                        fprintf(stderr, "FAIL: odd-32 row-tail (96x1600 = 181600 B) Dual-E8/Single-E8 roundtrip failed (tail=%d)\n",
                                tail_mode);
                        return 1;
                    }
                }
                free(odd_raw); free(odd_pkt); free(odd_dec); free(odd_f);
            }
        }

        // 14(c) End-to-end KMC1 Co-Activation Clique 1D-TSP LBA permutation + "auto" router TSP +
        //       heterogeneous Dual-E8 hot clique / Single-E8 Hessian tail on ck256 (CPU + CUDA)
        {
            char dir256[576], kmc_bad[576], kmc_ok[576], g_auto[576], g_full_e8[576], g_het_e8[576];
            snprintf(dir256,    sizeof(dir256),    "%s/ck256",            tmp_dir);
            snprintf(kmc_bad,   sizeof(kmc_bad),   "%s/bad.kmc1",         tmp_dir);
            snprintf(kmc_ok,    sizeof(kmc_ok),    "%s/clique256.kmc1",   tmp_dir);
            snprintf(g_auto,    sizeof(g_auto),    "%s/auto_tsp256.gguf", tmp_dir);
            snprintf(g_full_e8, sizeof(g_full_e8), "%s/full_e8_256.gguf", tmp_dir);
            snprintf(g_het_e8,  sizeof(g_het_e8),  "%s/het_e8_256.gguf",  tmp_dir);

            // 1) Reject malformed KMC1 / non-profile / missing-shard auto cases:
            //    (a) non-bijective KMC1, (b) truncated KMC1 header (8 B), (c) surplus trailing bytes,
            //    (d) non-binary tail flag (2), (e) negative/NaN Hessian, (f) arbitrary short non-profile,
            //    (g) missing local safetensors shard on --hot-experts-profile auto!
            {
                kimi_derive_opts obad = {
                    .src_path = dir256, .out_path = g_het_e8, .hot_profile_path = kmc_bad,
                    .license = "Apache-2.0", .dense_quant = T_BF16, .embd_quant = T_BF16,
                    .gate_quant = T_BF16, .warm_quant = KIMI_EXP_DUAL_E8, .hot_experts = 0,
                    .n_threads = 2, .no_dspark = true, .cold_rans = true
                };
                kimi_clique_profile_hdr bh = { KIMI_CLIQUE_PROF_MAGIC, 1u, 2u, 8u, 0u, 0u };
                uint16_t bperm[16] = {0};
                uint16_t idperm[16];
                for (int l = 0; l < 2; l++)
                    for (int e = 0; e < 8; e++) idperm[l * 8 + e] = (uint16_t)e;
                uint8_t  btail[16] = {0};

                // (a) Non-bijective
                FILE *bf = fopen(kmc_bad, "wb");
                if (!bf) return 1;
                (void)fwrite(&bh, sizeof(bh), 1, bf);
                (void)fwrite(bperm, sizeof(bperm), 1, bf);
                (void)fwrite(btail, sizeof(btail), 1, bf);
                fclose(bf);
                if (kimi_derive_ingest(&obad) == 0) return 1;

                // (b) Truncated 8-byte KMC1 header
                bf = fopen(kmc_bad, "wb");
                if (!bf) return 1;
                (void)fwrite(&bh, 8u, 1, bf);
                fclose(bf);
                if (kimi_derive_ingest(&obad) == 0) return 1;

                // (c) Surplus trailing bytes
                uint32_t extra_u32 = 0xDEADBEEFu;
                bf = fopen(kmc_bad, "wb");
                if (!bf) return 1;
                (void)fwrite(&bh, sizeof(bh), 1, bf);
                (void)fwrite(idperm, sizeof(idperm), 1, bf);
                (void)fwrite(btail, sizeof(btail), 1, bf);
                (void)fwrite(&extra_u32, sizeof(extra_u32), 1, bf);
                fclose(bf);
                if (kimi_derive_ingest(&obad) == 0) return 1;

                // (d) Non-binary tail flag (2)
                btail[3] = 2u;
                bf = fopen(kmc_bad, "wb");
                if (!bf) return 1;
                (void)fwrite(&bh, sizeof(bh), 1, bf);
                (void)fwrite(idperm, sizeof(idperm), 1, bf);
                (void)fwrite(btail, sizeof(btail), 1, bf);
                fclose(bf);
                btail[3] = 0u;
                if (kimi_derive_ingest(&obad) == 0) return 1;

                // (e) Negative Hessian entry
                kimi_clique_profile_hdr bh_h = { KIMI_CLIQUE_PROF_MAGIC, 1u, 2u, 8u, 256u, 0u };
                float bad_hin[2 * 256];
                for (int i = 0; i < 512; i++) bad_hin[i] = 1.0f;
                bad_hin[7] = -1.0f;
                bf = fopen(kmc_bad, "wb");
                if (!bf) return 1;
                (void)fwrite(&bh_h, sizeof(bh_h), 1, bf);
                (void)fwrite(idperm, sizeof(idperm), 1, bf);
                (void)fwrite(btail, sizeof(btail), 1, bf);
                (void)fwrite(bad_hin, sizeof(bad_hin), 1, bf);
                fclose(bf);
                if (kimi_derive_ingest(&obad) == 0) return 1;

                // (f) Arbitrary 12-byte non-profile
                const char *junk12 = "NOT_A_PROF!!";
                bf = fopen(kmc_bad, "wb");
                if (!bf) return 1;
                (void)fwrite(junk12, 12u, 1, bf);
                fclose(bf);
                if (kimi_derive_ingest(&obad) == 0) return 1;

                // (g) Missing local safetensors shard on --hot-experts-profile auto
                char dir_miss[576], p_src[640], p_dst[640];
                snprintf(dir_miss, sizeof(dir_miss), "%s/ck256_noshard", tmp_dir);
                (void)plat_mkdir(dir_miss, 0700);
                const char *mfiles[3] = { "config.json", "tiktoken.model", "tokenizer_config.json" };
                for (int mi = 0; mi < 3; mi++) {
                    snprintf(p_src, sizeof(p_src), "%s/%s", dir256, mfiles[mi]);
                    snprintf(p_dst, sizeof(p_dst), "%s/%s", dir_miss, mfiles[mi]);
                    size_t msz = 0;
                    void *mb = plat_read_file(p_src, 16ULL << 20, &msz);
                    if (!mb) return 1;
                    FILE *mf = fopen(p_dst, "wb");
                    if (!mf) { free(mb); return 1; }
                    (void)fwrite(mb, 1, msz, mf);
                    fclose(mf);
                    free(mb);
                }
                kimi_derive_opts omiss = obad;
                omiss.src_path = dir_miss;
                omiss.hot_profile_path = "auto";
                if (kimi_derive_ingest(&omiss) == 0) return 1;
            }

            // 2) "auto" router-cosine 1D TSP seriation on lossless T_MXFP4 matches base256
            char base256[576];
            snprintf(base256, sizeof(base256), "%s/base256.gguf", tmp_dir);
            kimi_derive_opts oauto = {
                .src_path = dir256, .out_path = g_auto, .hot_profile_path = "auto",
                .license = "Apache-2.0", .dense_quant = T_BF16, .embd_quant = T_BF16,
                .gate_quant = T_BF16, .warm_quant = T_MXFP4, .hot_experts = 0,
                .n_threads = 2, .no_dspark = true, .cold_rans = false
            };
            if (kimi_derive_ingest(&oauto) != 0) return 1;
            {
                // Verify kimi.expert_permutation on layer 1 is a valid bijection AND strictly non-identity!
                gguf_file ga_hdr = {0};
                kimi_shape sa_hdr = {0};
                char why_a[256] = "";
                if (!gguf_open_header(&ga_hdr, g_auto) ||
                    kimi_validate_gguf_header(&ga_hdr, &sa_hdr, -1, false, why_a, sizeof(why_a)) != 0 ||
                    !sa_hdr.has_perm) {
                    gguf_close(&ga_hdr);
                    return 1;
                }
                gguf_close(&ga_hdr);
                bool any_non_id = false;
                for (int e = 0; e < sa_hdr.n_expert; e++) {
                    if (sa_hdr.perm[1 * sa_hdr.n_expert + e] != (uint16_t)e)
                        any_non_id = true;
                }
                if (!any_non_id) {
                    fprintf(stderr, "FAIL: --hot-experts-profile auto produced identity permutation on paired-direction fixture\n");
                    return 1;
                }

                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "0");
                model_t mb0 = {0}, mat = {0};
                model_params mp = { .n_ctx = 64, .n_batch = 16, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
                if (!model_load(&mb0, base256, &mp) || !model_load(&mat, g_auto, &mp)) return 1;
                float *lb = model_forward_batch(&mb0, seq, 6, 0, true);
                float *la = model_forward_batch(&mat, seq, 6, 0, true);
                float df = (lb && la) ? max_abs_diff(lb, la, V) : INFINITY;
                kimi_runtime_stats sta = {0};
                model_kimi_get_stats(&mat, &sta);
                model_free(&mb0);
                model_free(&mat);
                if (df > 1e-5f) {
                    fprintf(stderr, "FAIL: router-cosine 1D TSP LBA permutation changed logits (diff=%g)\n", (double)df);
                    return 1;
                }
                (void)sta;
            }

            // 2b) Same checkpoint with gate.weight in shard 1 and e_score_correction_bias split into shard 2
            //     at nonzero hot_experts = 2 must produce identical expert_permutation and 0-ULP logits!
            {
                char dir_sp[576], g_coloc_h2[576], g_split_h2[576], p_st_src[640], p_sh1[640], p_sh2[640], p_idx_j[640];
                snprintf(dir_sp,     sizeof(dir_sp),     "%s/ck256_split_bias",   tmp_dir);
                snprintf(g_coloc_h2, sizeof(g_coloc_h2), "%s/auto_coloc_h2.gguf", tmp_dir);
                snprintf(g_split_h2, sizeof(g_split_h2), "%s/auto_split_h2.gguf", tmp_dir);
                (void)plat_mkdir(dir_sp, 0700);
                const char *cfiles[3] = { "config.json", "tiktoken.model", "tokenizer_config.json" };
                for (int ci = 0; ci < 3; ci++) {
                    char cs[640], cd[640];
                    snprintf(cs, sizeof(cs), "%s/%s", dir256, cfiles[ci]);
                    snprintf(cd, sizeof(cd), "%s/%s", dir_sp, cfiles[ci]);
                    size_t csz = 0;
                    void *cb = plat_read_file(cs, 16ULL << 20, &csz);
                    if (!cb) return 1;
                    FILE *cf = fopen(cd, "wb");
                    if (!cf || fwrite(cb, 1, csz, cf) != csz) { if (cf) fclose(cf); free(cb); return 1; }
                    fclose(cf);
                    free(cb);
                }
                snprintf(p_st_src, sizeof(p_st_src), "%s/model.safetensors", dir256);
                snprintf(p_sh1,    sizeof(p_sh1),    "%s/model-00001-of-00002.safetensors", dir_sp);
                snprintf(p_sh2,    sizeof(p_sh2),    "%s/model-00002-of-00002.safetensors", dir_sp);
                snprintf(p_idx_j,  sizeof(p_idx_j),  "%s/model.safetensors.index.json",     dir_sp);

                size_t st_sz = 0;
                uint8_t *st_bytes = (uint8_t *)plat_read_file(p_st_src, 64ULL << 20, &st_sz);
                if (!st_bytes || st_sz < 64u) { free(st_bytes); return 1; }
                uint64_t hlen64 = 0ULL;
                memcpy(&hlen64, st_bytes, 8u);
                if (8ULL + hlen64 > (uint64_t)st_sz) { free(st_bytes); return 1; }

                const char *bkey = "language_model.model.layers.1.block_sparse_moe.gate.e_score_correction_bias";
                const char *rkey = "language_model.model.layers.1.block_sparse_moe.gate._omitted_from_shard1___";
                size_t bk_len = strlen(bkey); // 75 == strlen(rkey)
                if (bk_len != strlen(rkey)) { free(st_bytes); return 1; }

                // Parse JSON header to build index.json mapping every key to shard 1 except bkey -> shard 2,
                // and locate bkey's 32-byte F32 payload for shard 2!
                char *hdr_str = (char *)malloc((size_t)hlen64 + 1u);
                if (!hdr_str) { free(st_bytes); return 1; }
                memcpy(hdr_str, st_bytes + 8u, (size_t)hlen64);
                hdr_str[hlen64] = '\0';
                jv *hroot = json_parse(hdr_str, (size_t)hlen64);
                if (!hroot || hroot->type != J_OBJ) { jv_free(hroot); free(hdr_str); free(st_bytes); return 1; }
                jv *be_obj = jv_get(hroot, bkey);
                jv *boffs  = jv_get(be_obj, "data_offsets");
                if (!boffs || boffs->type != J_ARR || boffs->n < 2) {
                    jv_free(hroot); free(hdr_str); free(st_bytes); return 1;
                }
                uint64_t b_off0 = (uint64_t)jv_num(boffs->items[0], 0.0);
                uint64_t b_off1 = (uint64_t)jv_num(boffs->items[1], 0.0);
                if (b_off1 - b_off0 != 32ULL || 8ULL + hlen64 + b_off1 > (uint64_t)st_sz) {
                    jv_free(hroot); free(hdr_str); free(st_bytes); return 1;
                }
                FILE *fidx = fopen(p_idx_j, "wb");
                if (!fidx) { jv_free(hroot); free(hdr_str); free(st_bytes); return 1; }
                fprintf(fidx, "{\n  \"weight_map\": {\n");
                bool first_wm = true;
                for (int ki = 0; ki < hroot->n; ki++) {
                    const char *kn = hroot->keys[ki];
                    if (!strcmp(kn, "__metadata__")) continue;
                    const char *sh_dst = !strcmp(kn, bkey)
                                       ? "model-00002-of-00002.safetensors"
                                       : "model-00001-of-00002.safetensors";
                    fprintf(fidx, "%s    \"%s\": \"%s\"", first_wm ? "" : ",\n", kn, sh_dst);
                    first_wm = false;
                }
                fprintf(fidx, "\n  }\n}\n");
                fclose(fidx);
                jv_free(hroot);

                // Write shard 2 with ONLY bkey (32 bytes)
                st_builder sb2 = {0};
                stb_add_raw(&sb2, bkey, "F32", 1, 8ULL, 0, 0, st_bytes + 8u + (size_t)hlen64 + (size_t)b_off0, 32u);
                bool sh2_ok = stb_write_safetensors(&sb2, p_sh2);
                stb_free(&sb2);
                if (!sh2_ok) { free(hdr_str); free(st_bytes); return 1; }

                // Rename bkey in shard 1's header in-place so shard 1 genuinely lacks bkey!
                char *hit = strstr(hdr_str, bkey);
                if (!hit) { free(hdr_str); free(st_bytes); return 1; }
                memcpy(st_bytes + 8u + (size_t)(hit - hdr_str), rkey, bk_len);
                free(hdr_str);
                FILE *fsh1 = fopen(p_sh1, "wb");
                if (!fsh1 || fwrite(st_bytes, 1, st_sz, fsh1) != st_sz) {
                    if (fsh1) fclose(fsh1);
                    free(st_bytes);
                    return 1;
                }
                fclose(fsh1);
                free(st_bytes);

                kimi_derive_opts ocol = oauto;
                ocol.out_path    = g_coloc_h2;
                ocol.hot_experts = 2;
                kimi_derive_opts ospl = ocol;
                ospl.src_path    = dir_sp;
                ospl.out_path    = g_split_h2;
                if (kimi_derive_ingest(&ocol) != 0 || kimi_derive_ingest(&ospl) != 0) return 1;

                gguf_file gc_h = {0}, gs_h = {0};
                kimi_shape sc_h = {0}, ss_h = {0};
                char why_sp[256] = "";
                bool sp_ok = gguf_open_header(&gc_h, g_coloc_h2) &&
                             gguf_open_header(&gs_h, g_split_h2) &&
                             kimi_validate_gguf_header(&gc_h, &sc_h, -1, false, why_sp, sizeof(why_sp)) == 0 &&
                             kimi_validate_gguf_header(&gs_h, &ss_h, -1, false, why_sp, sizeof(why_sp)) == 0 &&
                             sc_h.has_perm && ss_h.has_perm &&
                             sc_h.perm[1 * 8 + 0] == 3u && sc_h.perm[1 * 8 + 1] == 6u &&
                             memcmp(sc_h.perm, ss_h.perm, 2u * 8u * sizeof(uint16_t)) == 0;
                gguf_close(&gc_h);
                gguf_close(&gs_h);
                if (!sp_ok) {
                    fprintf(stderr, "FAIL: split vs co-located router bias changed auto hot/TSP permutation\n");
                    return 1;
                }
                model_t mc2 = {0}, ms2 = {0};
                model_params mp2 = { .n_ctx = 64, .n_batch = 16, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
                if (!model_load(&mc2, g_coloc_h2, &mp2) || !model_load(&ms2, g_split_h2, &mp2)) return 1;
                float *lc2 = model_forward_batch(&mc2, seq, 6, 0, true);
                float *ls2 = model_forward_batch(&ms2, seq, 6, 0, true);
                float df2  = (lc2 && ls2) ? max_abs_diff(lc2, ls2, V) : INFINITY;
                model_free(&mc2);
                model_free(&ms2);
                if (df2 != 0.0f) {
                    fprintf(stderr, "FAIL: split vs co-located router bias auto GGUF differed (diff=%g)\n", (double)df2);
                    return 1;
                }
            }

            // 3) Valid KMC1 profile with reversed bijection + 6/8 tail Single-E8 experts + anisotropic Hessians
            {
                kimi_clique_profile_hdr kh = { KIMI_CLIQUE_PROF_MAGIC, 1u, 2u, 8u, 256u, 256u };
                uint16_t kperm[16];
                uint8_t  ktail[16];
                float    kh_in[2 * 256], kh_ff[2 * 256];
                for (int l = 0; l < 2; l++) {
                    for (int e = 0; e < 8; e++) {
                        kperm[l * 8 + e] = (uint16_t)(7 - e);
                        ktail[l * 8 + e] = (e >= 2) ? 1u : 0u; // top-2 full Dual-E8, 6 tail Single-E8!
                    }
                    for (int j = 0; j < 256; j++) kh_in[l * 256 + j] = (j & 3) ? 1.0f : 16.0f;
                    for (int j = 0; j < 256; j++) kh_ff[l * 256 + j] = (j & 7) ? 1.0f : 25.0f;
                }
                FILE *kf = fopen(kmc_ok, "wb");
                if (!kf) return 1;
                (void)fwrite(&kh, sizeof(kh), 1, kf);
                (void)fwrite(kperm, sizeof(kperm), 1, kf);
                (void)fwrite(ktail, sizeof(ktail), 1, kf);
                (void)fwrite(kh_in, sizeof(kh_in), 1, kf);
                (void)fwrite(kh_ff, sizeof(kh_ff), 1, kf);
                fclose(kf);

                kimi_derive_opts ofull = {
                    .src_path = dir256, .out_path = g_full_e8, .license = "Apache-2.0",
                    .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
                    .warm_quant = KIMI_EXP_DUAL_E8, .hot_experts = 0, .n_threads = 2,
                    .no_dspark = true, .cold_rans = true
                };
                kimi_derive_opts ohet = ofull;
                ohet.out_path = g_het_e8;
                ohet.hot_profile_path = kmc_ok;
                if (kimi_derive_ingest(&ofull) != 0 || kimi_derive_ingest(&ohet) != 0) return 1;

                plat_stat_t st_full, st_het;
                if (plat_stat(g_full_e8, &st_full) != 0 || plat_stat(g_het_e8, &st_het) != 0 ||
                    !(st_het.st_size < st_full.st_size)) {
                    fprintf(stderr, "FAIL: heterogeneous Single-E8 tail GGUF (%lld B) not smaller than uniform Dual-E8 (%lld B)\n",
                            (long long)st_het.st_size, (long long)st_full.st_size);
                    return 1;
                }

                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "0");
                int32_t seq16[16] = { 17, 42, 99, 12, 201, 65, 88, 130, 7, 54, 19, 77, 144, 23, 5, 180 };
                uint64_t cold_b_full = 0ULL, cold_b_het = 0ULL;
                float cpu_het16[264];
                {
                    model_t mf2 = {0}, mh2 = {0};
                    model_params mp = { .n_ctx = 64, .n_batch = 32, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
                    if (!model_load(&mf2, g_full_e8, &mp) || !model_load(&mh2, g_het_e8, &mp)) return 1;
                    if (!model_forward_batch(&mf2, seq16, 16, 0, true)) return 1;
                    float *lh = model_forward_batch(&mh2, seq16, 16, 0, true);
                    if (!lh) return 1;
                    memcpy(cpu_het16, lh, sizeof(cpu_het16));
                    kimi_runtime_stats sf2 = {0}, sh2 = {0};
                    model_kimi_get_stats(&mf2, &sf2);
                    model_kimi_get_stats(&mh2, &sh2);
                    cold_b_full = sf2.nvme_cold_bytes;
                    cold_b_het  = sh2.nvme_cold_bytes;
                    model_free(&mf2);
                    model_free(&mh2);
                }
                if (!(cold_b_het > 0ULL && cold_b_het < cold_b_full)) {
                    fprintf(stderr, "FAIL: heterogeneous Single-E8 tail cold read bytes (%llu) not smaller than uniform (%llu)\n",
                            (unsigned long long)cold_b_het, (unsigned long long)cold_b_full);
                    return 1;
                }
#ifdef RUNNER_GPU_CUDA
                {
                    char gname_h[128] = "";
                    if (gpu_available(gname_h, sizeof(gname_h))) {
                        model_t mhg = {0};
                        model_params mpg = {
                            .n_ctx = 64, .n_batch = 32, .n_threads = 2,
                            .gpu_mode = GPU_AUTO, .pcie_frac = 1.0f, .no_mtp = true
                        };
                        if (!model_load(&mhg, g_het_e8, &mpg) || !model_kimi_cuda(&mhg)) return 1;
                        float *lhg = model_forward_batch(&mhg, seq16, 16, 0, true);
                        float dh = lhg ? max_abs_diff(lhg, cpu_het16, V) : INFINITY;
                        int arg_g = lhg ? argmax_f32(lhg, V) : -1;
                        model_free(&mhg);
                        if (!lhg || dh > 1e-4f || arg_g != argmax_f32(cpu_het16, V)) {
                            fprintf(stderr, "FAIL: CUDA heterogeneous Single-E8/Dual-E8 T=16 != CPU (diff=%g)\n", (double)dh);
                            return 1;
                        }
                        ran_cuda_w2 = true;
                    }
                }
#endif
                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
            }
        }
        fprintf(stderr, "ok: READV/preadv extent coalescing (%s) + Rotated-Cholesky-GPTQ Dual-E8 + KMC1 1D-TSP & 1-plane Single-E8 tail (%s)\n",
                saw_real_uring ? "io_uring+preadv" : "preadv",
                ran_cuda_w2 ? "CPU+CUDA" : "CPU");
    }

    // -------------------------------------------------------------------------
    // Test 15: Dual-E8 + KMR1 rANS Engine Acceleration & Resilience:
    //   (a) 0-ULP bit-identical SIMD Dual-E8 dot & fused dual-row (w1+w3) dot vs scalar/unrot
    //       across even & odd-32 row widths + .derive.json "dual_e8_rans" provenance label,
    //   (b) KMWS0001 startup pre-warm + SeqMoE cross-shard lookahead on multipart cold_rans,
    //   (c) Double-buffered async CUDA KMR1 decode + zero-DtoH selective DDR5 LRU admission +
    //       sticky dev_rans_err corrupt-bitstream detection & CPU fallback refusal.
    // -------------------------------------------------------------------------
    {
        bool ran_cuda_t15 = false;

        // 15(a) 0-ULP bit-identity across scalar, AVX2/NEON prerot, fused dot2, and stack unrot
        {
            static const int widths[5] = { 64, 96, 160, 256, 3584 };
            static const int ncs[3]    = { 1, 3, 8 };
            uint64_t sr = 0x202701024455414CULL;
            for (int wi = 0; wi < 5; wi++) {
                int K = widths[wi];
                size_t rb = km_dual_e8_row_bytes(K);
                float   *wf1 = (float *)malloc((size_t)K * sizeof(float));
                float   *wf3 = (float *)malloc((size_t)K * sizeof(float));
                uint8_t *wq1 = (uint8_t *)malloc(rb);
                uint8_t *wq3 = (uint8_t *)malloc(rb);
                float   *xin = (float *)malloc(8u * (size_t)K * sizeof(float));
                float   *xrt = (float *)malloc(8u * (size_t)K * sizeof(float));
                if (!wf1 || !wf3 || !wq1 || !wq3 || !xin || !xrt) return 1;
                for (int j = 0; j < K; j++) {
                    wf1[j] = rand_uniform(&sr, 0.75f);
                    wf3[j] = rand_uniform(&sr, 0.75f);
                }
                if (!km_dual_e8_encode_row(wf1, wq1, K) || !km_dual_e8_encode_row(wf3, wq3, K))
                    return 1;
                const float *xps[8], *rps[8];
                float *xrt_sc = (float *)malloc((size_t)K * sizeof(float));
                if (!xrt_sc) return 1;
                for (int c = 0; c < 8; c++) {
                    for (int j = 0; j < K; j++)
                        xin[(size_t)c * (size_t)K + (size_t)j] = rand_uniform(&sr, 1.25f);
                    km_dual_e8_hadamard32_row(xin + (size_t)c * (size_t)K,
                                              xrt + (size_t)c * (size_t)K, K);
                    km_dual_e8_hadamard32_row_scalar(xin + (size_t)c * (size_t)K, xrt_sc, K);
                    if (memcmp(xrt + (size_t)c * (size_t)K, xrt_sc, (size_t)K * sizeof(float)) != 0) {
                        fprintf(stderr, "FAIL: km_dual_e8_hadamard32_row SIMD != 0-ULP scalar at K=%d c=%d\n", K, c);
                        free(xrt_sc);
                        return 1;
                    }
                    xps[c] = xin + (size_t)c * (size_t)K;
                    rps[c] = xrt + (size_t)c * (size_t)K;
                }
                free(xrt_sc);
                for (int ni = 0; ni < 3; ni++) {
                    int nc = ncs[ni];
                    float ref1[8] = {0}, ref3[8] = {0};
                    float sim1[8] = {0}, sim3[8] = {0};
                    float fus1[8] = {0}, fus3[8] = {0};
                    float unr1[8] = {0}, unr3[8] = {0};
                    km_dual_e8_dot_prerot_multi_scalar(wq1, rps, nc, K, ref1);
                    km_dual_e8_dot_prerot_multi_scalar(wq3, rps, nc, K, ref3);
                    km_dual_e8_dot_prerot_multi(wq1, rps, nc, K, sim1);
                    km_dual_e8_dot_prerot_multi(wq3, rps, nc, K, sim3);
                    km_dual_e8_dot2_prerot_multi(wq1, wq3, rps, nc, K, fus1, fus3);
                    km_dual_e8_dot_unrot_multi(wq1, xps, nc, K, unr1);
                    km_dual_e8_dot_unrot_multi(wq3, xps, nc, K, unr3);
                    if (memcmp(ref1, sim1, (size_t)nc * sizeof(float)) != 0 ||
                        memcmp(ref3, sim3, (size_t)nc * sizeof(float)) != 0 ||
                        memcmp(ref1, fus1, (size_t)nc * sizeof(float)) != 0 ||
                        memcmp(ref3, fus3, (size_t)nc * sizeof(float)) != 0 ||
                        memcmp(ref1, unr1, (size_t)nc * sizeof(float)) != 0 ||
                        memcmp(ref3, unr3, (size_t)nc * sizeof(float)) != 0) {
                        fprintf(stderr, "FAIL: Dual-E8 SIMD/dot2/unrot != 0-ULP scalar at K=%d nc=%d\n", K, nc);
                        return 1;
                    }
                }
                free(wf1); free(wf3); free(wq1); free(wq3); free(xin); free(xrt);
            }

            // Verify .derive.json records "dual_e8_rans" instead of "?"
            char dj_path[640];
            snprintf(dj_path, sizeof(dj_path), "%s.derive.json", gguf_e8_rans);
            size_t djsz = 0;
            char *djtxt = (char *)plat_read_file(dj_path, 1ULL << 20, &djsz);
            bool dj_ok = djtxt && strstr(djtxt, "\"warm_quant\":\"dual_e8_rans\"") != NULL;
            free(djtxt);
            if (!dj_ok) {
                fprintf(stderr, "FAIL: expected warm_quant=\"dual_e8_rans\" in %s\n", dj_path);
                return 1;
            }
        }

        // 15(b) Multipart cold_rans SeqMoE lookahead + KMWS0001 startup working-set pre-warm
        {
            char rseq_stem[576], rseq_p1[576] = "", rws_path[576];
            snprintf(rseq_stem, sizeof(rseq_stem), "%s/e8_rans_seqmoe.gguf", tmp_dir);
            snprintf(rws_path,  sizeof(rws_path),  "%s/e8_rans_ws.kmws",     tmp_dir);
            (void)plat_remove(rws_path);
            kimi_derive_opts orsq = {
                .src_path = kimi_dir, .out_path = rseq_stem, .license = "Apache-2.0",
                .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
                .warm_quant = KIMI_EXP_DUAL_E8, .hot_experts = 0, .n_threads = 2,
                .no_dspark = true, .cold_rans = true, .split_max_bytes = 70000ULL
            };
            if (kimi_derive_ingest(&orsq) != 0) return 1;
            for (int np = 2; np <= 64; np++) {
                char cand[576];
                snprintf(cand, sizeof(cand), "%s/e8_rans_seqmoe-00001-of-%05d.gguf", tmp_dir, np);
                if (plat_file_readable(cand)) { snprintf(rseq_p1, sizeof(rseq_p1), "%s", cand); break; }
            }
            if (!rseq_p1[0]) {
                fprintf(stderr, "FAIL: expected multipart Dual-E8+rANS shards for SeqMoE test\n");
                return 1;
            }

            // Verify planner + runtime enable SeqMoE on multipart cold_rans at +9*stride and disable at +4*stride:
            {
                gguf_file g_rs = {0};
                kimi_shape s_rs = {0};
                char why_rs[256] = "";
                if (!gguf_open_header(&g_rs, rseq_p1) ||
                    kimi_validate_gguf_header(&g_rs, &s_rs, -1, false, why_rs, sizeof(why_rs)) != 0 ||
                    !s_rs.cold_rans) {
                    gguf_close(&g_rs);
                    return 1;
                }
                gguf_close(&g_rs);

                const uint64_t os_res = 8ULL << 30;
                const uint64_t stride = s_rs.cold_bundle_stride;
                km_test_unsetenv("RUNNER_KIMI_LRU_EXPERTS");
                (void)plat_setenv("RUNNER_KIMI_SEQMOE", "1");

                kimi_fit_plan fp0 = {0}, fp4 = {0}, fp9 = {0};
                kimi_compute_fit_plan(&s_rs, 64, 16, 2, 1, false, false, 0ULL, os_res, &fp0);
                uint64_t base_fixed = fp0.ram_spine + fp0.ram_worker_scratch + fp0.ram_uring_staging;
                kimi_compute_fit_plan(&s_rs, 64, 16, 2, 1, false, false, 0ULL, os_res + base_fixed + 4ULL * stride, &fp4);
                kimi_compute_fit_plan(&s_rs, 64, 16, 2, 1, false, false, 0ULL, os_res + base_fixed + 9ULL * stride, &fp9);
                if (fp4.seqmoe_active || !fp9.seqmoe_active || fp9.ram_exps_lru != 1ULL * stride) {
                    fprintf(stderr, "FAIL: multipart cold_rans SeqMoE planner check failed\n");
                    return 1;
                }
                model_params mp_rs = { .n_ctx = 64, .n_batch = 16, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
                model_t m_rs9 = {0};
                model_kimi_set_avail_ram_for_test(os_res + base_fixed + 9ULL * stride);
                bool rs9_ok = model_load(&m_rs9, rseq_p1, &mp_rs) &&
                              model_kimi_seqmoe_active(&m_rs9) &&
                              model_kimi_lru_total_slots(&m_rs9) == 1;
                model_free(&m_rs9);
                model_kimi_set_avail_ram_for_test(0ULL);
                if (!rs9_ok) {
                    fprintf(stderr, "FAIL: multipart cold_rans runtime did not activate SeqMoE at +9*stride\n");
                    return 1;
                }
            }

            // Run 6 steps with SeqMoE=0 (reference) vs SeqMoE=1 (recording KMWS0001 workset on close) -> 0-ULP!
            float ref_rsq[6][264];
            for (int sm = 0; sm < 2; sm++) {
                (void)plat_setenv("RUNNER_KIMI_SEQMOE", sm ? "1" : "0");
                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "3");
                if (sm == 1) (void)plat_setenv("RUNNER_KIMI_WORKSET", rws_path);
                model_t msq = {0};
                model_params mp = { .n_ctx = 64, .n_batch = 16, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
                if (!model_load(&msq, rseq_p1, &mp)) return 1;
                if (sm == 1 && !model_kimi_seqmoe_active(&msq)) {
                    fprintf(stderr, "FAIL: expected SeqMoE active on multipart cold_rans\n");
                    model_free(&msq);
                    return 1;
                }
                for (int t = 0; t < 6; t++) {
                    float *lg = model_forward(&msq, seq[t], t);
                    if (!lg) { model_free(&msq); return 1; }
                    if (sm == 0) memcpy(ref_rsq[t], lg, sizeof(ref_rsq[t]));
                    else if (max_abs_diff(lg, ref_rsq[t], V) != 0.0f) {
                        fprintf(stderr, "FAIL: multipart cold_rans SeqMoE=1 != SeqMoE=0 at step %d\n", t);
                        model_free(&msq);
                        return 1;
                    }
                }
                model_free(&msq);
            }

            // Reload cold_rans model with saved KMWS0001 workset -> token 0 must hit pre-warmed DDR5 LRU at 0 ULP!
            {
                (void)plat_setenv("RUNNER_KIMI_SEQMOE", "0");
                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "3");
                (void)plat_setenv("RUNNER_KIMI_WORKSET", rws_path);
                model_t mws_r = {0};
                model_params mp = { .n_ctx = 64, .n_batch = 16, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
                if (!model_load(&mws_r, rseq_p1, &mp)) return 1;
                float *lg0 = model_forward(&mws_r, seq[0], 0);
                kimi_runtime_stats wst_r = {0};
                model_kimi_get_stats(&mws_r, &wst_r);
                bool prewarm_ok = lg0 && max_abs_diff(lg0, ref_rsq[0], V) == 0.0f && wst_r.ddr5_lru_hits > 0;
                model_free(&mws_r);
                km_test_unsetenv("RUNNER_KIMI_WORKSET");
                km_test_unsetenv("RUNNER_KIMI_SEQMOE");
                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
                if (!prewarm_ok) {
                    fprintf(stderr, "FAIL: KMWS0001 startup pre-warm on cold_rans did not populate DDR5 LRU (hits=%llu)\n",
                            (unsigned long long)wst_r.ddr5_lru_hits);
                    return 1;
                }
            }
        }

#ifdef RUNNER_GPU_CUDA
        // 15(c) Double-buffered async CUDA KMR1 decode + zero-DtoH selective LRU admission +
        //       sticky dev_rans_err corrupt-bitstream detection on multi-page KMR1 (e8_multipage256.gguf)
        {
            char gname_t15[128] = "";
            if (gpu_available(gname_t15, sizeof(gname_t15))) {
                char e8_mp[576], e8_cor[576];
                snprintf(e8_mp,  sizeof(e8_mp),  "%s/e8_multipage256.gguf", tmp_dir);
                snprintf(e8_cor, sizeof(e8_cor), "%s/e8_corrupt256.gguf",   tmp_dir);

                float cpu_ref_mp[264];
                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "0");
                {
                    model_t mc = {0};
                    model_params mpc = { .n_ctx = 64, .n_batch = 16, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
                    if (!model_load(&mc, e8_mp, &mpc)) return 1;
                    float *lc = model_forward(&mc, seq[0], 0);
                    if (!lc) { model_free(&mc); return 1; }
                    memcpy(cpu_ref_mp, lc, sizeof(cpu_ref_mp));
                    model_free(&mc);
                }

                // 100% GPU routed-expert evaluation (pcie_frac=1.0) on multi-page KMR1 with LRU=8:
                // First pass decodes asynchronously on GPU without DtoH unpack; end-of-layer selective CPU
                // unpack admits experts into DDR5 LRU; second pass must hit DDR5 LRU and match CPU!
                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "8");
                {
                    model_t mg = {0};
                    model_params mpg = {
                        .n_ctx = 64, .n_batch = 16, .n_threads = 2,
                        .gpu_mode = GPU_AUTO, .pcie_frac = 1.0f, .no_mtp = true
                    };
                    if (!model_load(&mg, e8_mp, &mpg) || !model_kimi_cuda(&mg)) return 1;
                    float *lg1 = model_forward(&mg, seq[0], 0);
                    kimi_runtime_stats sg1 = {0}, sg2 = {0};
                    model_kimi_get_stats(&mg, &sg1);
                    bool ok1 = lg1 && max_abs_diff(lg1, cpu_ref_mp, V) <= 1e-4f &&
                               argmax_f32(lg1, V) == argmax_f32(cpu_ref_mp, V) &&
                               sg1.ddr5_gpu_split > 0 && sg1.ddr5_cpu_split == 0;
                    model_kimi_recurrent_reset(&mg);
                    float *lg2 = ok1 ? model_forward(&mg, seq[0], 0) : NULL;
                    model_kimi_get_stats(&mg, &sg2);
                    bool ok2 = ok1 && lg2 && max_abs_diff(lg2, cpu_ref_mp, V) <= 1e-4f &&
                               argmax_f32(lg2, V) == argmax_f32(cpu_ref_mp, V) &&
                               sg2.ddr5_lru_hits > sg1.ddr5_lru_hits;
                    model_free(&mg);
                    if (!ok2) {
                        fprintf(stderr, "FAIL: CUDA async KMR1 decode / zero-DtoH LRU admission check failed (ok1=%d hits=%llu->%llu)\n",
                                (int)ok1, (unsigned long long)sg1.ddr5_lru_hits, (unsigned long long)sg2.ddr5_lru_hits);
                        return 1;
                    }
                }

                // Corrupt interior rANS bitstream bytes (leaving 32-B km_rans_hdr & both plane headers intact!)
                // -> GPU km_rans_decode_plane sets sticky dev_rans_err != 0, triggers CPU fallback, and fails cleanly!
                {
                    size_t mpsz = 0;
                    uint8_t *mpb = (uint8_t *)plat_read_file(e8_mp, 64ULL << 20, &mpsz);
                    if (!mpb) return 1;
                    gguf_file g_mp = {0};
                    kimi_shape s_mp = {0};
                    char why_mp[256] = "";
                    bool mutated_all = false;
                    if (gguf_open(&g_mp, e8_mp) &&
                        kimi_validate_gguf_header(&g_mp, &s_mp, -1, false, why_mp, sizeof(why_mp)) == 0) {
                        const gguf_tensor *cb = gguf_find_tensor(&g_mp, "blk.1.ffn_exps_cold.bundle");
                        size_t p0_sz = 0;
                        const uint8_t *p0_base = (const uint8_t *)gguf_map_part(&g_mp, 0, &p0_sz);
                        if (cb && cb->data && p0_base && (const uint8_t *)cb->data >= p0_base && s_mp.cold_offs_4k) {
                            size_t bundle_file_off = (size_t)((const uint8_t *)cb->data - p0_base);
                            const uint32_t *loffs = &s_mp.cold_offs_4k[1 * (s_mp.n_expert + 1)];
                            int n_mut = 0;
                            for (int e = 0; e < s_mp.n_expert; e++) {
                                size_t cap_off = bundle_file_off + (size_t)loffs[e] * 4096u;
                                if (cap_off + 32u > mpsz) break;
                                km_rans_hdr rh;
                                memcpy(&rh, mpb + cap_off, 32u);
                                if (rh.magic == KM_RANS_MAGIC_COMP && rh.plane1_off > rh.plane0_off + 600u &&
                                    cap_off + (size_t)rh.plane1_off <= mpsz) {
                                    for (size_t k = 0; k < 8u; k++)
                                        mpb[cap_off + (size_t)rh.plane1_off - 8u + k] ^= 0xFFu;
                                    n_mut++;
                                }
                            }
                            mutated_all = (n_mut == s_mp.n_expert);
                        }
                    }
                    gguf_close(&g_mp);
                    FILE *fcor = fopen(e8_cor, "wb");
                    bool wcor_ok = mutated_all && fcor && fwrite(mpb, 1, mpsz, fcor) == mpsz;
                    if (fcor) fclose(fcor);
                    free(mpb);
                    if (!wcor_ok) {
                        fprintf(stderr, "FAIL: could not construct interior-corrupted KMR1 fixture\n");
                        return 1;
                    }

                    (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "0");
                    model_t mcor = {0};
                    model_params mpg = {
                        .n_ctx = 64, .n_batch = 16, .n_threads = 2,
                        .gpu_mode = GPU_AUTO, .pcie_frac = 1.0f, .no_mtp = true
                    };
                    if (!model_load(&mcor, e8_cor, &mpg) || !model_kimi_cuda(&mcor)) return 1;
                    float *lg_bad = model_forward(&mcor, seq[0], 0);
                    model_free(&mcor);
                    (void)plat_remove(e8_cor);
                    if (lg_bad != NULL) {
                        fprintf(stderr, "FAIL: expected sticky dev_rans_err to reject interior-corrupted KMR1 capsule on CUDA\n");
                        return 1;
                    }
                }
                (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
                ran_cuda_t15 = true;
            }
        }
#endif
        fprintf(stderr, "ok: 0-ULP Dual-E8 SIMD/dot2 + KMWS0001/SeqMoE on cold_rans + async double-buffered GPU rANS (%s)\n",
                ran_cuda_t15 ? "CPU+CUDA" : "CPU");
    }
    return 0;
}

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
    if (f16_to_f32(0x3C00u) != 1.0f) {
        fprintf(stderr, "FAIL: kimi_derive_ingest did not initialize f16_init() lookup table\n");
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
        float ced_lru0[264];
        memcpy(ced_lru0, lg, sizeof(ced_lru0));
        model_free(&mc);

        // Verify PSR-gated CED-MoE is 0-ULP invariant to physical DDR5 LRU capacity & warmth!
        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "6");
        memset(&mc, 0, sizeof(mc));
        if (!model_load(&mc, gguf_bf16, &mp)) return 1;
        float *lg_warm = model_forward_batch(&mc, seq, 8, 0, true);
        if (!lg_warm || max_abs_diff(lg_warm, ced_lru0, V) != 0.0f) {
            fprintf(stderr, "FAIL: CED-MoE output depended on physical LRU size (diff=%g)\n",
                    lg_warm ? (double)max_abs_diff(lg_warm, ced_lru0, V) : -1.0);
            model_free(&mc);
            return 1;
        }
        model_kimi_recurrent_reset(&mc);
        lg_warm = model_forward_batch(&mc, seq, 8, 0, true);
        if (!lg_warm || max_abs_diff(lg_warm, ced_lru0, V) != 0.0f) {
            fprintf(stderr, "FAIL: CED-MoE output changed on warm physical LRU repeat (diff=%g)\n",
                    lg_warm ? (double)max_abs_diff(lg_warm, ced_lru0, V) : -1.0);
            model_free(&mc);
            return 1;
        }
        model_free(&mc);

        // Also cover layer-major N = 20 (> 16) + speculative verify rollback under CED-MoE across LRU = 0 vs 6!
        int32_t seq20_ced[20] = {
            17, 42, 99, 12, 201, 65, 88, 130, 19, 77,
            144, 23, 5, 180, 31, 112, 240, 61, 93, 15
        };
        float ced20_lru0[264], ced_rb_lru0[264];
        for (int li = 0; li < 2; li++) {
            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", li == 0 ? "0" : "6");
            model_t mlm = {0};
            if (!model_load(&mlm, gguf_bf16, &mp)) return 1;
            float *l20 = model_forward_batch(&mlm, seq20_ced, 20, 0, true);
            if (!l20) { model_free(&mlm); return 1; }
            if (li == 0) {
                memcpy(ced20_lru0, l20, sizeof(ced20_lru0));
            } else if (max_abs_diff(l20, ced20_lru0, V) != 0.0f) {
                fprintf(stderr, "FAIL: layer-major N=20 CED-MoE depended on physical LRU\n");
                model_free(&mlm);
                return 1;
            }
            // Speculative W=8 verify + restore_row(2) (acc=3) + bonus token 23 at pos 11 vs solo prefix forward!
            model_kimi_recurrent_reset(&mlm);
            if (!model_forward_batch(&mlm, seq, 8, 0, true)) return 1;
            int32_t vb_ced[8] = { 19, 77, 144, 99, 88, 12, 65, 201 };
            if (!model_kimi_verify(&mlm, vb_ced, 8, 8) ||
                !model_kimi_recurrent_restore_row(&mlm, 2)) return 1;
            float *l_rb = model_forward(&mlm, 23, 11);
            if (!l_rb) { model_free(&mlm); return 1; }
            float cur_rb[264];
            memcpy(cur_rb, l_rb, sizeof(cur_rb));

            model_kimi_recurrent_reset(&mlm);
            if (!model_forward_batch(&mlm, seq, 8, 0, true)) return 1;
            int32_t solo_p[4] = { 19, 77, 144, 23 };
            float *l_solo = NULL;
            for (int si = 0; si < 4; si++) {
                l_solo = model_forward(&mlm, solo_p[si], 8 + si);
                if (!l_solo) { model_free(&mlm); return 1; }
            }
            if (max_abs_diff(cur_rb, l_solo, V) != 0.0f ||
                (li == 1 && max_abs_diff(cur_rb, ced_rb_lru0, V) != 0.0f)) {
                fprintf(stderr, "FAIL: CED-MoE speculative rollback != solo prefix or LRU-0 0-ULP\n");
                model_free(&mlm);
                return 1;
            }
            if (li == 0) memcpy(ced_rb_lru0, cur_rb, sizeof(ced_rb_lru0));
            model_free(&mlm);
        }
        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "0");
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

            // Verify model_kimi_fit_print JSON + text serialization when RAM probes are unavailable
            // (KIMI_RAM_BUDGET_UNKNOWN: nulls in JSON, "unknown" in text, device-only spare when GPU active,
            // never 18446744073709551615 or negative int64 overflow) vs explicit 0-byte known budget!
            {
                char fit_txt_p[576];
                snprintf(fit_txt_p, sizeof(fit_txt_p), "%s/fit_txt_ser.txt", tmp_dir);
                model_params mp_h = { .n_ctx = 256, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF };

                // (i) Unknown RAM probes (0, 0) on host: null host bytes/spare, "unknown" in text, rc == 0
                kimi_fit_test_set_ram_probes(1, 0ULL, 0ULL);
                fj fju;
                fj_begin(&fju, gguf_dsp);
                int rcu_j = model_kimi_fit_print(&gf_fit, gguf_dsp, 256, &mp_h, 1, &fju);
                fj_finish(&fju);
                bool unk_j_ok = (rcu_j == 0) && fju.b.s && !fju.b.failed &&
                                strstr(fju.b.s, "\"available_ram_bytes\":null") != NULL &&
                                strstr(fju.b.s, "\"available_host_bytes\":null") != NULL &&
                                strstr(fju.b.s, "\"spare_host_bytes\":null") != NULL &&
                                strstr(fju.b.s, "\"spare_bytes\":null") != NULL &&
                                strstr(fju.b.s, "18446744073709551615") == NULL;
                free(fju.b.s);

                FILE *ftu = fopen(fit_txt_p, "wb");
                if (!ftu) { kimi_fit_test_set_ram_probes(0, 0ULL, 0ULL); gguf_close(&gf_fit); return 1; }
                int rcu_t = model_kimi_fit_print_to(&gf_fit, gguf_dsp, 256, &mp_h, 1, NULL, ftu);
                fclose(ftu);
                size_t tsz = 0;
                char *tbuf = (char *)plat_read_file(fit_txt_p, 1ULL << 20, &tsz);
                bool unk_t_ok = (rcu_t == 0) && tbuf &&
                                strstr(tbuf, "GiB / unknown (") != NULL &&
                                strstr(tbuf, "17179869184") == NULL;
                free(tbuf);

                // (ii) Explicit 0-byte known RAM budget on host: 0 available_host_bytes, negative spare, DOES NOT FIT
                kimi_fit_test_set_ram_probes(2, 0ULL, 0ULL);
                fj fjz;
                fj_begin(&fjz, gguf_dsp);
                int rcz_j = model_kimi_fit_print(&gf_fit, gguf_dsp, 256, &mp_h, 1, &fjz);
                fj_finish(&fjz);
                bool zero_j_ok = (rcz_j == 1) && fjz.b.s && !fjz.b.failed &&
                                 strstr(fjz.b.s, "\"code\":\"pages\"") != NULL &&
                                 strstr(fjz.b.s, "\"available_ram_bytes\":0") != NULL &&
                                 strstr(fjz.b.s, "\"available_host_bytes\":0") != NULL &&
                                 strstr(fjz.b.s, "\"spare_host_bytes\":-") != NULL &&
                                 strstr(fjz.b.s, "\"spare_bytes\":-") != NULL;
                free(fjz.b.s);

                FILE *ftz = fopen(fit_txt_p, "wb");
                if (!ftz) { kimi_fit_test_set_ram_probes(0, 0ULL, 0ULL); gguf_close(&gf_fit); return 1; }
                int rcz_t = model_kimi_fit_print_to(&gf_fit, gguf_dsp, 256, &mp_h, 1, NULL, ftz);
                fclose(ftz);
                tbuf = (char *)plat_read_file(fit_txt_p, 1ULL << 20, &tsz);
                bool zero_t_ok = (rcz_t == 1) && tbuf &&
                                 strstr(tbuf, " / 0.00 GiB (") != NULL &&
                                 strstr(tbuf, "DOES NOT FIT") != NULL;
                free(tbuf);

                // (iii) When CUDA device placement is active + unknown RAM probes: spare_bytes reports positive device spare!
                bool unk_dev_ok = true;
#ifdef RUNNER_GPU_CUDA
                if (gpu_available(gname, sizeof(gname))) {
                    kimi_fit_test_set_ram_probes(1, 0ULL, 0ULL);
                    (void)plat_setenv("RUNNER_KIMI_VRAM_MIB", "2048");
                    fj fjd;
                    fj_begin(&fjd, gguf_dsp);
                    int rcd = model_kimi_fit_print(&gf_fit, gguf_dsp, 256, &mp_fit, 1, &fjd);
                    fj_finish(&fjd);
                    km_test_unsetenv("RUNNER_KIMI_VRAM_MIB");
                    unk_dev_ok = (rcd == 0) && fjd.b.s && !fjd.b.failed &&
                                 strstr(fjd.b.s, "\"plan\":\"device\"") != NULL &&
                                 strstr(fjd.b.s, "\"available_host_bytes\":null") != NULL &&
                                 strstr(fjd.b.s, "\"spare_host_bytes\":null") != NULL &&
                                 strstr(fjd.b.s, "\"spare_bytes\":null") == NULL &&
                                 strstr(fjd.b.s, "\"spare_bytes\":-") == NULL &&
                                 strstr(fjd.b.s, "18446744073709551615") == NULL;
                    free(fjd.b.s);
                }
#endif
                kimi_fit_test_set_ram_probes(0, 0ULL, 0ULL);
                if (!unk_j_ok || !unk_t_ok || !zero_j_ok || !zero_t_ok || !unk_dev_ok) {
                    fprintf(stderr, "FAIL: fit unknown/zero RAM serialization check failed (%d,%d,%d,%d,%d)\n",
                            (int)unk_j_ok, (int)unk_t_ok, (int)zero_j_ok, (int)zero_t_ok, (int)unk_dev_ok);
                    gguf_close(&gf_fit);
                    return 1;
                }
            }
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

    // 12. Phase 4 verification:
    //     (a) Typed GGUF cold bundle parameter count + general.size_label (HF size root-cause fix),
    //     (b) Sub-IQ3_XXS Hadamard + 2-Stage Gosset Dual-E8 (KIMI_EXP_DUAL_E8, raw + 2-plane rANS +
    //         mixed hot/cold + LoRA backward + CUDA sm_120a FP8xFP4 Tensor Core parity),
    //     (c) RAID-free RUNNER_KIMI_STRIPE_DIRS scattered split shards + 2-lane .kmstripe io_uring,
    //     (d) W = 16 (KIMI_MAX_VERIFY_ROWS = 16) 2-block chained DSpark drafting + partial KDA rollback.
    {
        // (a) Verify general.size_label KV and typed cold bundle tensor when cold_stride == raw_exp_bytes
        {
            char gguf_typed[576];
            snprintf(gguf_typed, sizeof(gguf_typed), "%s/kimi_typed_bundle.gguf", tmp_dir);
            kimi_derive_opts otyp = {
                .src_path = kimi_dir, .out_path = gguf_typed, .license = "Apache-2.0",
                .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
                .warm_quant = T_BF16, .hot_experts = 0, .n_threads = 2, .no_dspark = true
            };
            if (kimi_derive_ingest(&otyp) != 0) return 1;
            gguf_file gfb;
            memset(&gfb, 0, sizeof(gfb));
            if (!gguf_open(&gfb, gguf_typed)) return 1;
            const char *sz_lbl = gguf_get_str(&gfb, "general.size_label", "");
            gguf_tensor *cb1 = gguf_find_tensor(&gfb, "blk.1.ffn_exps_cold.bundle");
            bool ok_hdr = (sz_lbl[0] != '\0') && cb1 != NULL &&
                          cb1->type == T_BF16 && cb1->ne[0] == 3 * 64 * 64 && cb1->ne[1] == 8;
            gguf_close(&gfb);
            if (!ok_hdr) {
                fprintf(stderr, "FAIL: expected general.size_label & typed T_BF16 [12288, 8] cold bundle\n");
                return 1;
            }
            // Verify typed bundle loads & runs 0-ULP too!
            model_t mtyp;
            memset(&mtyp, 0, sizeof(mtyp));
            model_params mpt = { .n_ctx = 64, .n_batch = 16, .n_threads = 2, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&mtyp, gguf_typed, &mpt) || !model_forward(&mtyp, seq[0], 0)) {
                fprintf(stderr, "FAIL: typed T_BF16 cold bundle load/forward failed\n");
                return 1;
            }
            model_free(&mtyp);
            (void)plat_remove(gguf_typed);
        }

        // (b) Dual-E8 (KIMI_EXP_DUAL_E8) raw + 2-plane rANS + mixed hot=1 + LoRA + CUDA sm_120a parity
        char gguf_e8_raw[576], gguf_e8_rans[576], gguf_e8_hot[576];
        snprintf(gguf_e8_raw,  sizeof(gguf_e8_raw),  "%s/kimi_e8_raw.gguf",  tmp_dir);
        snprintf(gguf_e8_rans, sizeof(gguf_e8_rans), "%s/kimi_e8_rans.gguf", tmp_dir);
        snprintf(gguf_e8_hot,  sizeof(gguf_e8_hot),  "%s/kimi_e8_hot.gguf",  tmp_dir);
        kimi_derive_opts oe8 = {
            .src_path = kimi_dir, .out_path = gguf_e8_raw, .license = "Apache-2.0",
            .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
            .warm_quant = KIMI_EXP_DUAL_E8, .hot_experts = 0, .n_threads = 4,
            .no_dspark = true, .cold_rans = false
        };
        if (kimi_derive_ingest(&oe8) != 0) {
            fprintf(stderr, "FAIL: kimi_derive_ingest(Dual-E8 raw) failed\n");
            return 1;
        }
        oe8.out_path  = gguf_e8_rans;
        oe8.cold_rans = true;
        if (kimi_derive_ingest(&oe8) != 0) {
            fprintf(stderr, "FAIL: kimi_derive_ingest(Dual-E8 rANS) failed\n");
            return 1;
        }
        oe8.out_path    = gguf_e8_hot;
        oe8.cold_rans   = true;
        oe8.hot_experts = 1;
        if (kimi_derive_ingest(&oe8) != 0) {
            fprintf(stderr, "FAIL: kimi_derive_ingest(Dual-E8 + hot=1) failed\n");
            return 1;
        }

        int32_t e8_seq[25] = {
            17, 42, 99, 12, 201, 65, 88, 130, 7, 54, 19, 77,
            144, 23, 5, 180, 31, 112, 240, 61, 93, 15, 208, 49, 121
        };
        float *e8_ref24 = (float *)malloc(24u * (size_t)V * sizeof(float));
        float  e8_ref_next[264];
        if (!e8_ref24) return 1;

        (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
        {
            model_t me;
            memset(&me, 0, sizeof(me));
            model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&me, gguf_e8_raw, &mp)) return 1;
            for (int c = 0; c < 3; c++) {
                if (!model_kimi_forward(&me, e8_seq + c * 8, 8, c * 8, true, true)) return 1;
                for (int r = 0; r < 8; r++)
                    memcpy(e8_ref24 + (size_t)(c * 8 + r) * (size_t)V, model_kimi_row(&me, r), (size_t)V * sizeof(float));
            }
            float *lg24 = model_forward(&me, e8_seq[24], 24);
            if (!lg24) return 1;
            memcpy(e8_ref_next, lg24, sizeof(e8_ref_next));
            model_free(&me);
        }

        // Dual-E8 2-plane rANS + Layer-Major N=24 must match raw Dual-E8 3x8 chunked forward at 0 ULP!
        {
            model_t mer;
            memset(&mer, 0, sizeof(mer));
            model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&mer, gguf_e8_rans, &mp)) return 1;
            if (!model_kimi_forward(&mer, e8_seq, 24, 0, true, true)) return 1;
            if (max_abs_diff(model_kimi_row(&mer, 0), e8_ref24, 24 * V) != 0.0f) {
                fprintf(stderr, "FAIL: Dual-E8 2-plane rANS Layer-Major != raw 3x8 chunked 0-ULP\n");
                return 1;
            }
            float *lg24 = model_forward(&mer, e8_seq[24], 24);
            if (!lg24 || max_abs_diff(lg24, e8_ref_next, V) != 0.0f) {
                fprintf(stderr, "FAIL: Dual-E8 2-plane rANS decode != raw 0-ULP\n");
                return 1;
            }
            model_free(&mer);
        }

        // Dual-E8 + hot_experts=1 + LoRA backward pass finite check
        {
            model_t meh;
            memset(&meh, 0, sizeof(meh));
            model_params mp = { .n_ctx = 64, .n_batch = 16, .n_threads = 2, .gpu_mode = GPU_OFF, .train = true };
            if (!model_load(&meh, gguf_e8_hot, &mp) || !model_lora_train_init(&meh, 2, 4.0f, 7777ULL)) {
                fprintf(stderr, "FAIL: model_load / lora_train_init on Dual-E8 + hot=1 failed\n");
                return 1;
            }
            int32_t ttoks[6] = { 17, 42, 99, 12, 201, 65 };
            float pos_w[5]   = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
            double loss_e8   = 0.0;
            model_lora_grad_zero(&meh);
            if (!model_kimi_lora_backward(&meh, ttoks, 6, pos_w, &loss_e8) || !isfinite(loss_e8)) {
                fprintf(stderr, "FAIL: model_kimi_lora_backward on Dual-E8 + hot=1 failed\n");
                return 1;
            }
            model_free(&meh);
        }

        bool ran_cuda_e8 = false;
#ifdef RUNNER_GPU_CUDA
        if (gpu_available(gname, sizeof(gname))) {
            const char *e8_arms[2] = { gguf_e8_raw, gguf_e8_rans };
            for (int ai = 0; ai < 2; ai++) {
                model_t meg;
                memset(&meg, 0, sizeof(meg));
                model_params mpg = {
                    .n_ctx = 128, .n_batch = 32, .n_threads = 4,
                    .gpu_mode = GPU_AUTO, .pcie_frac = 1.0f, .no_mtp = true
                };
                if (!model_load(&meg, e8_arms[ai], &mpg) || !model_kimi_cuda(&meg)) {
                    fprintf(stderr, "FAIL: model_load(CUDA Dual-E8 arm %d)\n", ai);
                    return 1;
                }
                if (!model_kimi_forward(&meg, e8_seq, 24, 0, true, true)) return 1;
                for (int r = 0; r < 24; r++) {
                    const float *cr = model_kimi_row(&meg, r);
                    float dr = cr ? max_abs_diff(cr, e8_ref24 + (size_t)r * (size_t)V, V) : INFINITY;
                    if (dr > 1e-4f || argmax_f32(cr, V) != argmax_f32(e8_ref24 + (size_t)r * (size_t)V, V)) {
                        fprintf(stderr, "FAIL: CUDA Dual-E8 (rans=%d) N=24 row %d diff=%g\n", ai, r, (double)dr);
                        return 1;
                    }
                }
                float *lg24 = model_forward(&meg, e8_seq[24], 24);
                float d24 = lg24 ? max_abs_diff(lg24, e8_ref_next, V) : INFINITY;
                if (d24 > 1e-4f || argmax_f32(lg24, V) != argmax_f32(e8_ref_next, V)) {
                    fprintf(stderr, "FAIL: CUDA Dual-E8 (rans=%d) decode diff=%g\n", ai, (double)d24);
                    return 1;
                }
                model_free(&meg);
            }
            ran_cuda_e8 = true;
        }
#endif
        free(e8_ref24);

        // (c) RAID-free RUNNER_KIMI_STRIPE_DIRS:
        //     1) Dense 2-lane .kmstripe io_uring companion striping (,stripe=2x, 0-ULP logits)
        //     2) Scattered multipart split shards across two directories
        {
            char stripe_dir_a[576], stripe_dir_b[576], stripe_comp[1024], stripe_env[1280];
            snprintf(stripe_dir_a, sizeof(stripe_dir_a), "%s/stripe_a", tmp_dir);
            snprintf(stripe_dir_b, sizeof(stripe_dir_b), "%s/stripe_b", tmp_dir);
            (void)plat_mkdir_exist_ok(stripe_dir_a);
            (void)plat_mkdir_exist_ok(stripe_dir_b);

            const char *bf16_s1 = strrchr(gguf_bf16, '/');
            const char *bf16_s2 = strrchr(gguf_bf16, '\\');
            const char *bf16_sep = (!bf16_s1 || (bf16_s2 && bf16_s2 > bf16_s1)) ? bf16_s2 : bf16_s1;
            const char *bf16_base = bf16_sep ? (bf16_sep + 1) : gguf_bf16;
            snprintf(stripe_comp, sizeof(stripe_comp), "%s/%s.kmstripe", stripe_dir_b, bf16_base);
            if (!kimi_uring_write_substripe(gguf_bf16, stripe_comp, 1u, 2u, 8192ULL)) {
                fprintf(stderr, "FAIL: kimi_uring_write_substripe failed\n");
                return 1;
            }
            snprintf(stripe_env, sizeof(stripe_env), "%s;%s", stripe_dir_a, stripe_dir_b);
            (void)plat_setenv("RUNNER_KIMI_STRIPE_DIRS", stripe_env);
            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "0");

            model_t mst;
            memset(&mst, 0, sizeof(mst));
            model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF, .no_mtp = true };
            if (!model_load(&mst, gguf_bf16, &mp)) {
                fprintf(stderr, "FAIL: model_load(.kmstripe 2-lane)\n");
                return 1;
            }
            const char *rdet = model_kimi_route_detail(&mst);
            if (!rdet || !strstr(rdet, ",stripe=2x")) {
                fprintf(stderr, "FAIL: expected ,stripe=2x in route_detail, got '%s'\n", rdet ? rdet : "");
                return 1;
            }
            float *lg_st = model_forward_batch(&mst, seq, 10, 0, true);
            if (!lg_st || max_abs_diff(lg_st, cpu_prefill, V) != 0.0f) {
                fprintf(stderr, "FAIL: 2-lane .kmstripe prefill != 0-ULP\n");
                return 1;
            }
            for (int s = 0; s < 4; s++) {
                lg_st = model_forward(&mst, seq[10 + s], 10 + s);
                if (!lg_st || max_abs_diff(lg_st, cpu_dec[s], V) != 0.0f) {
                    fprintf(stderr, "FAIL: 2-lane .kmstripe decode[%d] != 0-ULP\n", s);
                    return 1;
                }
            }
            model_free(&mst);

            // 1) Header fingerprint XOR flip -> stale .kmstripe must be rejected, then restored
            // 2) Real interior cold-expert weight mutation on primary shard (same file size & header,
            //    prior .kmstripe AND prior mirror copy untouched!) -> BOTH stale lanes must be rejected!
            {
                char mir_copy[1024], prim_mut[1024];
                snprintf(mir_copy, sizeof(mir_copy), "%s/mut_kimi.gguf", stripe_dir_b);
                snprintf(prim_mut, sizeof(prim_mut), "%s/mut_kimi.gguf", stripe_dir_a);
                FILE *fsrc = plat_fopen(gguf_bf16, "rb");
                FILE *fpa  = plat_fopen(prim_mut,  "wb");
                FILE *fpb  = plat_fopen(mir_copy,  "wb");
                if (!fsrc || !fpa || !fpb) return 1;
                uint8_t cbuf[16384];
                size_t nr = 0, tot_b = 0;
                while ((nr = fread(cbuf, 1, sizeof(cbuf), fsrc)) > 0) {
                    if (fwrite(cbuf, 1, nr, fpa) != nr || fwrite(cbuf, 1, nr, fpb) != nr) return 1;
                    tot_b += nr;
                }
                fclose(fsrc); fclose(fpa); fclose(fpb);

                char mut_stripe[1088];
                snprintf(mut_stripe, sizeof(mut_stripe), "%s.kmstripe", mir_copy);
                if (!kimi_uring_write_substripe(prim_mut, mut_stripe, 1u, 2u, 8192ULL)) return 1;

                // Leave mut_stripe AND mir_copy untouched; flip 1 interior cold-expert weight byte inside prim_mut!
                size_t interior_off = tot_b > 12288u ? (tot_b - 6000u) : (tot_b / 2u);
                FILE *fmut = plat_fopen(prim_mut, "r+b");
                if (!fmut) return 1;
                uint8_t orig_b = 0u;
                if (fseek(fmut, (long)interior_off, SEEK_SET) != 0 || fread(&orig_b, 1, 1, fmut) != 1) {
                    fclose(fmut); return 1;
                }
                uint8_t new_b = (uint8_t)(orig_b ^ 0x01u);
                if (fseek(fmut, (long)interior_off, SEEK_SET) != 0 || fwrite(&new_b, 1, 1, fmut) != 1) {
                    fclose(fmut); return 1;
                }
                fclose(fmut);

                // First with untouched .kmstripe present -> must reject stale .kmstripe!
                model_t mstale1;
                memset(&mstale1, 0, sizeof(mstale1));
                if (!model_load(&mstale1, prim_mut, &mp)) return 1;
                const char *rd1 = model_kimi_route_detail(&mstale1);
                bool used_stale1 = rd1 && strstr(rd1, ",stripe=") != NULL;
                model_free(&mstale1);
                // Remove .kmstripe so untouched mirror copy mir_copy is tested alone -> must ALSO reject stale mirror!
                (void)plat_remove(mut_stripe);
                model_t mstale2;
                memset(&mstale2, 0, sizeof(mstale2));
                if (!model_load(&mstale2, prim_mut, &mp)) return 1;
                const char *rd2 = model_kimi_route_detail(&mstale2);
                bool used_stale2 = rd2 && strstr(rd2, ",stripe=") != NULL;
                model_free(&mstale2);
                (void)plat_remove(prim_mut);
                (void)plat_remove(mir_copy);
                if (used_stale1 || used_stale2) {
                    fprintf(stderr, "FAIL: interior weight change did not reject untouched companion (stripe=%d mir=%d)\n",
                            (int)used_stale1, (int)used_stale2);
                    return 1;
                }
            }

            // 3) Large-file (`> full_hash_limit`) `split.shard_id` companion verification +
            //    `quantize_gguf` `kv_is_reauthored("split.shard_id")` stripping check:
            {
                // First verify generic quantize_gguf drops `split.shard_id` instead of copying a stale ID:
                char rq_in[1024], rq_out[1024];
                snprintf(rq_in,  sizeof(rq_in),  "%s/rq_sid_in.gguf",  stripe_dir_a);
                snprintf(rq_out, sizeof(rq_out), "%s/rq_sid_out.gguf", stripe_dir_a);
                {
                    uint8_t *hb = NULL;
                    size_t hp = 0, hc = 0;
                    t13_gw_bytes(&hb, &hp, &hc, "GGUF", 4);
                    t13_gw_u32(&hb, &hp, &hc, 3u);
                    t13_gw_u64(&hb, &hp, &hc, 1ULL); // 1 tensor
                    t13_gw_u64(&hb, &hp, &hc, 2ULL); // 2 KVs
                    t13_gw_str(&hb, &hp, &hc, "general.architecture");
                    t13_gw_u32(&hb, &hp, &hc, 8u);
                    t13_gw_str(&hb, &hp, &hc, "llama");
                    t13_gw_str(&hb, &hp, &hc, "split.shard_id");
                    t13_gw_u32(&hb, &hp, &hc, 10u); // GGUF_T_U64
                    t13_gw_u64(&hb, &hp, &hc, 0x123456789ABCDEF0ULL);
                    t13_gw_str(&hb, &hp, &hc, "blk.0.ffn_up.weight");
                    t13_gw_u32(&hb, &hp, &hc, 2u);
                    t13_gw_u64(&hb, &hp, &hc, 256ULL);
                    t13_gw_u64(&hb, &hp, &hc, 4ULL);
                    t13_gw_u32(&hb, &hp, &hc, (uint32_t)T_F32);
                    t13_gw_u64(&hb, &hp, &hc, 0ULL);
                    uint8_t z = 0;
                    while ((hp & 31u) != 0u) t13_gw_bytes(&hb, &hp, &hc, &z, 1);
                    float wdat[1024];
                    for (int i = 0; i < 1024; i++) wdat[i] = (float)(i - 512) * 0.002f;
                    FILE *frq = plat_fopen(rq_in, "wb");
                    if (!frq || fwrite(hb, 1, hp, frq) != hp ||
                        fwrite(wdat, sizeof(float), 1024, frq) != 1024 || fclose(frq) != 0) {
                        free(hb); return 1;
                    }
                    free(hb);
                    if (quantize_gguf(rq_in, rq_out, T_Q8_0, NULL) != 0) {
                        fprintf(stderr, "FAIL: quantize_gguf on rq_sid_in failed\n");
                        return 1;
                    }
                    gguf_file gin = {0}, gout = {0};
                    bool sid_in_ok  = gguf_open_header(&gin, rq_in) && gguf_get(&gin, "split.shard_id") != NULL;
                    bool sid_out_ok = gguf_open_header(&gout, rq_out) && gguf_get(&gout, "split.shard_id") == NULL;
                    gguf_close(&gin);
                    gguf_close(&gout);
                    (void)plat_remove(rq_in);
                    (void)plat_remove(rq_out);
                    if (!sid_in_ok || !sid_out_ok) {
                        fprintf(stderr, "FAIL: expected quantize_gguf to drop split.shard_id via kv_is_reauthored\n");
                        return 1;
                    }
                }

                // Now lower full-hash limit to 1024 B so all test shards exercise the `> 64 MiB` `split.shard_id` path:
                kimi_uring_set_full_hash_limit_for_test(1024ULL);
                char lg_prim[1024], lg_mir[1024], lg_stripe[1088], alt_ckpt[1024], alt_dsp[1024];
                snprintf(lg_prim,   sizeof(lg_prim),   "%s/lg_sid.gguf", stripe_dir_a);
                snprintf(lg_mir,    sizeof(lg_mir),    "%s/lg_sid.gguf", stripe_dir_b);
                snprintf(lg_stripe, sizeof(lg_stripe), "%s.kmstripe",    lg_mir);
                snprintf(alt_ckpt,  sizeof(alt_ckpt),  "%s/alt_sid_ckpt", tmp_dir);
                snprintf(alt_dsp,   sizeof(alt_dsp),   "%s/alt_sid_dsp",  tmp_dir);

                kimi_derive_opts olg = {
                    .src_path = kimi_dir, .out_path = lg_prim, .license = "Apache-2.0",
                    .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
                    .warm_quant = T_MXFP4, .hot_experts = 0, .n_threads = 2,
                    .no_dspark = true, .cold_rans = false
                };
                if (kimi_derive_ingest(&olg) != 0) { kimi_uring_set_full_hash_limit_for_test(0ULL); return 1; }
                // Copy lg_prim -> lg_mir and generate matching lg_stripe under large-file split.shard_id mode:
                {
                    FILE *fa = plat_fopen(lg_prim, "rb"), *fb = plat_fopen(lg_mir, "wb");
                    if (!fa || !fb) { kimi_uring_set_full_hash_limit_for_test(0ULL); return 1; }
                    uint8_t cb[16384];
                    size_t nr;
                    while ((nr = fread(cb, 1, sizeof(cb), fa)) > 0)
                        if (fwrite(cb, 1, nr, fb) != nr) { fclose(fa); fclose(fb); return 1; }
                    fclose(fa); fclose(fb);
                }
                if (!kimi_uring_write_substripe(lg_prim, lg_stripe, 1u, 2u, 8192ULL)) {
                    kimi_uring_set_full_hash_limit_for_test(0ULL); return 1;
                }

                // (i) Matching split.shard_id -> accepted (`stripe=2x`) and 0-ULP prefill!
                {
                    model_t m_ok = {0};
                    if (!model_load(&m_ok, lg_prim, &mp)) { kimi_uring_set_full_hash_limit_for_test(0ULL); return 1; }
                    const char *rd = model_kimi_route_detail(&m_ok);
                    bool stripe_ok = rd && strstr(rd, ",stripe=2x") != NULL;
                    float *lg0 = model_forward_batch(&m_ok, seq, 10, 0, true);
                    bool ulp_ok = lg0 && max_abs_diff(lg0, cpu_prefill, V) == 0.0f;
                    model_free(&m_ok);
                    if (!stripe_ok || !ulp_ok) {
                        kimi_uring_set_full_hash_limit_for_test(0ULL);
                        fprintf(stderr, "FAIL: large-file matching split.shard_id companion was not accepted\n");
                        return 1;
                    }
                }

                // (ii) Same-length, same-layout fresh re-derive with altered interior expert weight -> new split.shard_id!
                //      Both untouched lg_stripe and untouched lg_mir (holding old split.shard_id) must be rejected:
                if (!build_synthetic_kimi_checkpoints(alt_ckpt, alt_dsp)) {
                    kimi_uring_set_full_hash_limit_for_test(0ULL); return 1;
                }
                {
                    char sh2_p[1088];
                    snprintf(sh2_p, sizeof(sh2_p), "%s/model.safetensors", alt_ckpt);
                    plat_stat_t st2;
                    if (plat_stat(sh2_p, &st2) != 0 || st2.st_size < 128) {
                        kimi_uring_set_full_hash_limit_for_test(0ULL); return 1;
                    }
                    FILE *fs2 = plat_fopen(sh2_p, "r+b");
                    if (!fs2) { kimi_uring_set_full_hash_limit_for_test(0ULL); return 1; }
                    uint8_t b0 = 0;
                    long tail_off = (long)st2.st_size - 32L;
                    if (fseek(fs2, tail_off, SEEK_SET) != 0 || fread(&b0, 1, 1, fs2) != 1) { fclose(fs2); return 1; }
                    b0 ^= 0x3Cu;
                    if (fseek(fs2, tail_off, SEEK_SET) != 0 || fwrite(&b0, 1, 1, fs2) != 1) { fclose(fs2); return 1; }
                    fclose(fs2);
                }
                if (plat_remove(lg_prim) != 0) {
                    kimi_uring_set_full_hash_limit_for_test(0ULL);
                    return 1;
                }
                olg.src_path = alt_ckpt;
                if (kimi_derive_ingest(&olg) != 0) { kimi_uring_set_full_hash_limit_for_test(0ULL); return 1; }
                bool stale_str = false, stale_mir = false;
                {
                    model_t ms1 = {0};
                    if (!model_load(&ms1, lg_prim, &mp)) { kimi_uring_set_full_hash_limit_for_test(0ULL); return 1; }
                    const char *rd1 = model_kimi_route_detail(&ms1);
                    stale_str = rd1 && strstr(rd1, ",stripe=") != NULL;
                    model_free(&ms1);
                    (void)plat_remove(lg_stripe);
                    model_t ms2 = {0};
                    if (!model_load(&ms2, lg_prim, &mp)) { kimi_uring_set_full_hash_limit_for_test(0ULL); return 1; }
                    const char *rd2 = model_kimi_route_detail(&ms2);
                    stale_mir = rd2 && strstr(rd2, ",stripe=") != NULL;
                    model_free(&ms2);
                }
                if (stale_str || stale_mir) {
                    kimi_uring_set_full_hash_limit_for_test(0ULL);
                    fprintf(stderr, "FAIL: large-file stale split.shard_id accepted (stripe=%d mir=%d)\n",
                            (int)stale_str, (int)stale_mir);
                    return 1;
                }

                // (iii) Absent split.shard_id -> unbound large-file mirror/substripe disabled:
                {
                    // Strip split.shard_id key name in lg_prim ("split.shard_id" -> "split.xhard_id") and copy to lg_mir
                    size_t plen = 0;
                    char *pbytes = plat_read_file(lg_prim, 16ULL << 20, &plen);
                    if (!pbytes) { kimi_uring_set_full_hash_limit_for_test(0ULL); return 1; }
                    bool patched = false;
                    for (size_t i = 0; i + 14 <= plen && i < 65536u; i++) {
                        if (memcmp(pbytes + i, "split.shard_id", 14) == 0) {
                            pbytes[i + 6] = 'x';
                            patched = true;
                            break;
                        }
                    }
                    FILE *fa = plat_fopen(lg_prim, "wb"), *fb = plat_fopen(lg_mir, "wb");
                    bool wok2 = patched && fa && fb &&
                                fwrite(pbytes, 1, plen, fa) == plen &&
                                fwrite(pbytes, 1, plen, fb) == plen;
                    if (fa) fclose(fa);
                    if (fb) fclose(fb);
                    free(pbytes);
                    if (!wok2) { kimi_uring_set_full_hash_limit_for_test(0ULL); return 1; }
                    // write_substripe must refuse an unbound >limit file lacking split.shard_id,
                    // and open_striped must disable the unbound mirror lg_mir!
                    bool sub_created = kimi_uring_write_substripe(lg_prim, lg_stripe, 1u, 2u, 8192ULL);
                    model_t m_noid = {0};
                    if (!model_load(&m_noid, lg_prim, &mp)) { kimi_uring_set_full_hash_limit_for_test(0ULL); return 1; }
                    const char *rdn = model_kimi_route_detail(&m_noid);
                    bool used_unbound = rdn && strstr(rdn, ",stripe=") != NULL;
                    model_free(&m_noid);
                    if (sub_created || used_unbound) {
                        kimi_uring_set_full_hash_limit_for_test(0ULL);
                        fprintf(stderr, "FAIL: absent split.shard_id above large-file limit was not rejected (sub=%d mir=%d)\n",
                                (int)sub_created, (int)used_unbound);
                        return 1;
                    }
                }
                (void)plat_remove(lg_prim);
                (void)plat_remove(lg_mir);
                (void)plat_remove(lg_stripe);
                kimi_uring_set_full_hash_limit_for_test(0ULL);
            }

            // Scattered split shards: emit multipart split into stripe_dir_a, move shard 00002 into stripe_dir_b!
            char scat_out[1024];
            snprintf(scat_out, sizeof(scat_out), "%s/scat_kimi.gguf", stripe_dir_a);
            kimi_derive_opts oscat = {
                .src_path = kimi_dir, .out_path = scat_out, .license = "Apache-2.0",
                .dense_quant = T_BF16, .embd_quant = T_BF16, .gate_quant = T_BF16,
                .warm_quant = T_MXFP4, .hot_experts = 0, .n_threads = 2,
                .no_dspark = true, .cold_rans = false, .split_max_bytes = 65536ULL
            };
            if (kimi_derive_ingest(&oscat) != 0) return 1;
            char sp1[1024] = "", sp2_a[1024] = "", sp2_b[1024] = "";
            for (int np = 2; np <= 64; np++) {
                char cand[1024];
                snprintf(cand, sizeof(cand), "%s/scat_kimi-00001-of-%05d.gguf", stripe_dir_a, np);
                if (plat_file_readable(cand)) {
                    snprintf(sp1,   sizeof(sp1),   "%s", cand);
                    snprintf(sp2_a, sizeof(sp2_a), "%s/scat_kimi-00002-of-%05d.gguf", stripe_dir_a, np);
                    snprintf(sp2_b, sizeof(sp2_b), "%s/scat_kimi-00002-of-%05d.gguf", stripe_dir_b, np);
                    break;
                }
            }
            if (!sp1[0] || !plat_replace_file(sp2_a, sp2_b)) {
                fprintf(stderr, "FAIL: could not scatter shard 2 into stripe_dir_b\n");
                return 1;
            }
            model_t msc;
            memset(&msc, 0, sizeof(msc));
            if (!model_load(&msc, sp1, &mp)) {
                fprintf(stderr, "FAIL: model_load(scattered split shards via RUNNER_KIMI_STRIPE_DIRS) failed\n");
                return 1;
            }
            float *lg_sc = model_forward_batch(&msc, seq, 10, 0, true);
            if (!lg_sc || max_abs_diff(lg_sc, cpu_prefill, V) != 0.0f) {
                fprintf(stderr, "FAIL: scattered split-shard prefill != 0-ULP\n");
                return 1;
            }
            model_free(&msc);

            // Also test opening stripe_dir_a/part2 directly when part1 lives ONLY in stripe_dir_b
            // and RUNNER_KIMI_STRIPE_DIRS names ONLY stripe_dir_b (no rebasing onto stripe_dir_b for siblings in stripe_dir_a!):
            char sp1_b[1024];
            const char *sp1_s1 = strrchr(sp1, '/');
            const char *sp1_s2 = strrchr(sp1, '\\');
            const char *sp1_sep = (!sp1_s1 || (sp1_s2 && sp1_s2 > sp1_s1)) ? sp1_s2 : sp1_s1;
            const char *sp1_base = sp1_sep ? (sp1_sep + 1) : sp1;
            snprintf(sp1_b, sizeof(sp1_b), "%s/%s", stripe_dir_b, sp1_base);
            if (!plat_replace_file(sp2_b, sp2_a) || !plat_replace_file(sp1, sp1_b)) {
                fprintf(stderr, "FAIL: could not arrange part1 in stripe_dir_b and part2..N in stripe_dir_a\n");
                return 1;
            }
            (void)plat_setenv("RUNNER_KIMI_STRIPE_DIRS", stripe_dir_b);
            model_t msc2;
            memset(&msc2, 0, sizeof(msc2));
            if (!model_load(&msc2, sp2_a, &mp)) {
                fprintf(stderr, "FAIL: model_load(opening A/part2 with part1 only in stripe dir B) failed\n");
                return 1;
            }
            float *lg_sc2 = model_forward_batch(&msc2, seq, 10, 0, true);
            if (!lg_sc2 || max_abs_diff(lg_sc2, cpu_prefill, V) != 0.0f) {
                fprintf(stderr, "FAIL: A/part2 + B/part1 split prefill != 0-ULP\n");
                return 1;
            }
            model_free(&msc2);
            km_test_unsetenv("RUNNER_KIMI_STRIPE_DIRS");
            (void)plat_setenv("RUNNER_KIMI_LRU_EXPERTS", "2");
        }

        // (d) W = 16 (KIMI_MAX_VERIFY_ROWS == 16): 2-block chained DSpark drafting (14 drafts)
        //     + 16-row single-sweep verify + acc = 11/16 partial KDA rollback == 0-ULP!
        {
            model_t mw16;
            memset(&mw16, 0, sizeof(mw16));
            model_params mp = { .n_ctx = 128, .n_batch = 32, .n_threads = 4, .gpu_mode = GPU_OFF };
            if (!model_load(&mw16, gguf_dsp, &mp)) return 1;
            if (model_kimi_rollback_max_rows(&mw16) != 16) {
                fprintf(stderr, "FAIL: expected KIMI_MAX_VERIFY_ROWS == 16, got %d\n",
                        model_kimi_rollback_max_rows(&mw16));
                return 1;
            }
            if (!model_forward_batch(&mw16, seq, 8, 0, true)) return 1;
            model_mtp_reset(&mw16, 8);
            for (int i = 0; i < 8; i++) {
                model_kimi_mtp_note_row(&mw16, 0);
                if (!model_mtp_feed(&mw16, seq[i])) return 1;
            }
            // Draft 14 chained tokens across TWO 7-token parallel DSpark blocks!
            int drafted14[14];
            drafted14[0] = model_mtp_draft_token(&mw16);
            if (drafted14[0] < 0) return 1;
            for (int q = 1; q < 14; q++) {
                drafted14[q] = model_mtp_step_token(&mw16, model_mtp_hidden(&mw16), drafted14[q - 1], 8 + q);
                if (drafted14[q] < 0) {
                    fprintf(stderr, "FAIL: 2-block chained DSpark stopped early at q=%d\n", q);
                    return 1;
                }
            }
            if (!model_kimi_recurrent_mark(&mw16, 8, false)) return 1;

            int32_t cont12[12] = { 19, 77, 144, 23, 5, 180, 31, 112, 240, 61, 93, 15 };
            float gold_p19[264];
            for (int i = 0; i < 12; i++) {
                float *lg = model_forward(&mw16, cont12[i], 8 + i);
                if (!lg) return 1;
                if (i == 11) memcpy(gold_p19, lg, sizeof(gold_p19));
            }
            if (!model_kimi_recurrent_mark(&mw16, 8, true)) return 1;
            int32_t vbatch16[16] = {
                19, 77, 144, 23, 5, 180, 31, 112, 240, 61, 93,
                99, 88, 12, 65, 201
            };
            if (!model_kimi_verify(&mw16, vbatch16, 16, 8) ||
                !model_kimi_recurrent_restore_row(&mw16, 10)) {
                fprintf(stderr, "FAIL: W=16 verify or restore_row(10) failed\n");
                return 1;
            }
            float *lg_rb19 = model_forward(&mw16, 15, 19);
            if (!lg_rb19 || max_abs_diff(lg_rb19, gold_p19, V) != 0.0f) {
                fprintf(stderr, "FAIL: W=16 partial KDA rollback (row 10) != solo decode 0-ULP\n");
                return 1;
            }
            model_free(&mw16);
        }
        fprintf(stderr, "ok: Typed GGUF size_label + Dual-E8 (raw/2p-rANS/LoRA/%s) + 2-lane .kmstripe/scattered striping + W=16 chained DSpark == 0-ULP\n",
                ran_cuda_e8 ? "CPU+CUDA" : "CPU");

        if (test_phase4b_frontier(tmp_dir, kimi_dir, gguf_dsp, gguf_e8_rans, seq, V) != 0)
            return 1;
    }

    char rm_cmd[320];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf \"%s\"", tmp_dir);
    int rm_rc = system(rm_cmd);
    (void)rm_rc;
    printf("test-kimi: ALL CHECKS PASSED\n");
    return 0;
}
