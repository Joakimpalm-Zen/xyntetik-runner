// Milestone 1 gate test: NemoChonk foundry ingestion (`nemochonk_derive_ingest`),
// companion `.qscale_weight` skip proof, lossless MXFP4 nibble repacking across
// all 16 E2M1 codes and boundary UE8M0 scales, deterministic uint16_t[E] router
// permutation bijection + exps_hot / 4K-aligned exps_warm split, and
// `nemochonk_validate_gguf_header` negative controls.
#include "nemochonk.h"
#include "test_stdout.h"
#include "compat.h"
#include "fitjson.h"
#include "fp16.h"
#include "gguf.h"
#include "json.h"
#include "pmath.h"
#include "quants.h"

#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static uint16_t f32_to_bf16_test(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

// Reference OCP E2M1 magnitude * 2^(ue8m0 - 127) matching quants.c dot_tables_init
static float e2m1_ref(uint8_t code, uint8_t ue8m0) {
    static const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return lut[code & 0x0Fu] * ldexpf(1.0f, (int)ue8m0 - 127);
}

typedef struct {
    char     name[192];
    char     dtype[8];
    int      n_dims;
    int64_t  shape[4];
    uint8_t *bytes;
    size_t   nbytes;
} st_builder_item;

typedef struct {
    st_builder_item *items;
    int              n, cap;
} st_builder;

static void stb_add(st_builder *b, const char *name, const char *dtype,
                    int n_dims, int64_t d0, int64_t d1, const void *src, size_t nbytes) {
    if (b->n == b->cap) {
        b->cap = b->cap ? b->cap * 2 : 256;
        b->items = realloc(b->items, sizeof(*b->items) * (size_t)b->cap);
        assert(b->items);
    }
    st_builder_item *it = &b->items[b->n++];
    memset(it, 0, sizeof *it);
    snprintf(it->name, sizeof it->name, "%s", name);
    snprintf(it->dtype, sizeof it->dtype, "%s", dtype);
    it->n_dims = n_dims;
    it->shape[0] = d0;
    it->shape[1] = d1;
    it->bytes = malloc(nbytes ? nbytes : 1);
    assert(it->bytes);
    if (nbytes) memcpy(it->bytes, src, nbytes);
    it->nbytes = nbytes;
}

static void stb_add_bf16_det(st_builder *b, const char *name, int n_dims,
                             int64_t d0, int64_t d1, uint32_t seed, float scale) {
    size_t n = (size_t)d0 * (size_t)(n_dims >= 2 ? d1 : 1);
    uint16_t *buf = malloc(n * 2);
    assert(buf);
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        int32_t sv = (int32_t)(s >> 16) - 32768;
        float v = ((float)sv / 32768.0f) * scale;
        buf[i] = f32_to_bf16_test(v);
    }
    stb_add(b, name, "BF16", n_dims, d0, d1, buf, n * 2);
    free(buf);
}

static void stb_add_f32_const(st_builder *b, const char *name, int n_dims,
                              int64_t d0, int64_t d1, float val) {
    size_t n = (size_t)d0 * (size_t)(n_dims >= 2 ? d1 : 1);
    float *buf = malloc(n * 4);
    assert(buf);
    for (size_t i = 0; i < n; i++) buf[i] = val + 0.001f * (float)(i % 17);
    stb_add(b, name, "F32", n_dims, d0, d1, buf, n * 4);
    free(buf);
}

static void stb_add_mxfp4_det(st_builder *b, const char *base, int64_t rows, int64_t cols,
                              int expert_id, int proj_id) {
    size_t nb_w = (size_t)rows * (size_t)(cols / 2);
    size_t nb_s = (size_t)rows * (size_t)(cols / 32);
    uint8_t *w = malloc(nb_w);
    uint8_t *sc = malloc(nb_s);
    assert(w && sc);
    // Deterministically cover all 16 E2M1 codes (0..15) in both low & high nibbles
    // and UE8M0 scales across boundary exponents including subnormal 0 (0, 77, 120, 127, 128, 134).
    static const uint8_t scales_ring[6] = { 0, 77, 120, 127, 128, 134 };
    for (size_t i = 0; i < nb_w; i++) {
        uint8_t c_even = (uint8_t)((i + (size_t)expert_id * 3u + (size_t)proj_id * 7u) & 0x0Fu);
        uint8_t c_odd  = (uint8_t)((i * 5u + (size_t)expert_id + 1u) & 0x0Fu);
        w[i] = (uint8_t)(c_even | (c_odd << 4));
    }
    for (size_t i = 0; i < nb_s; i++) {
        sc[i] = scales_ring[(i + (size_t)expert_id + (size_t)proj_id) % 6];
    }
    char nm[256];
    snprintf(nm, sizeof nm, "%s.weight", base);
    stb_add(b, nm, "U8", 2, rows, cols / 2, w, nb_w);
    snprintf(nm, sizeof nm, "%s.weight_scale", base);
    stb_add(b, nm, "U8", 2, rows, cols / 32, sc, nb_s);
    free(w);
    free(sc);
}

static void stb_write_safetensors(const st_builder *b, const char *path) {
    size_t hcap = (size_t)b->n * 256 + 64;
    char *hdr = malloc(hcap);
    assert(hdr);
    size_t pos = 0;
    pos += (size_t)snprintf(hdr + pos, hcap - pos, "{");
    uint64_t off = 0;
    for (int i = 0; i < b->n; i++) {
        const st_builder_item *it = &b->items[i];
        if (it->n_dims == 1) {
            pos += (size_t)snprintf(hdr + pos, hcap - pos,
                "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%lld],\"data_offsets\":[%" PRIu64 ",%" PRIu64 "]}",
                i ? "," : "", it->name, it->dtype, (long long)it->shape[0],
                off, off + (uint64_t)it->nbytes);
        } else {
            pos += (size_t)snprintf(hdr + pos, hcap - pos,
                "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%lld,%lld],\"data_offsets\":[%" PRIu64 ",%" PRIu64 "]}",
                i ? "," : "", it->name, it->dtype,
                (long long)it->shape[0], (long long)it->shape[1],
                off, off + (uint64_t)it->nbytes);
        }
        off += (uint64_t)it->nbytes;
    }
    pos += (size_t)snprintf(hdr + pos, hcap - pos, "}");
    while (pos % 8 != 0) hdr[pos++] = ' ';

    FILE *f = fopen(path, "wb");
    assert(f);
    uint64_t hlen = (uint64_t)pos;
    assert(fwrite(&hlen, 1, 8, f) == 8);
    assert(fwrite(hdr, 1, pos, f) == pos);
    for (int i = 0; i < b->n; i++) {
        assert(fwrite(b->items[i].bytes, 1, b->items[i].nbytes, f) == b->items[i].nbytes);
    }
    fclose(f);
    free(hdr);
}

static void stb_free(st_builder *b) {
    for (int i = 0; i < b->n; i++) free(b->items[i].bytes);
    free(b->items);
    memset(b, 0, sizeof *b);
}

static const st_builder_item *stb_find(const st_builder *b, const char *name) {
    for (int i = 0; i < b->n; i++)
        if (!strcmp(b->items[i].name, name)) return &b->items[i];
    return NULL;
}

int main(void) {
    test_stdout_by_line();
    f16_init();

    char dir_tmpl[] = "/tmp/test-nemochonk-m1-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    assert(dir);

    // Scaled-down NemoChonk geometry exercising ALL 4 sublayer types + MTP + vision + qscale_weight:
    // Pattern "M-M*EME" (7 sublayers -> 4 trunk blocks: b0="M-", b1="M", b2="*E", b3="ME") + b4="*E" (MTP)
    const int D = 64, FF = 128, V = 128;
    const int H_mqa = 4, HKV = 1, HD = 32;
    const int IDX_H = 2, IDX_D = 32;
    const int GDP_H = 2, GDP_QK = 32, GDP_V = 32, GDP_K = 4; // qdim=64, vdim=64
    const int E = 16, E_USED = 4, E_FF = 64, LAT = 32;

    char params_path[512], st_path[512], out_path[512];
    snprintf(params_path, sizeof params_path, "%s/params.json", dir);
    snprintf(st_path, sizeof st_path, "%s/consolidated.safetensors", dir);
    snprintf(out_path, sizeof out_path, "%s/derived.gguf", dir);

    FILE *pf = fopen(params_path, "wb");
    assert(pf);
    fprintf(pf,
        "{\n"
        "  \"dim\": %d, \"n_layers\": 7, \"hidden_dim\": %d, \"vocab_size\": %d,\n"
        "  \"max_position_embeddings\": 262144, \"n_heads\": %d, \"n_kv_heads\": %d, \"head_dim\": %d,\n"
        "  \"norm_eps\": 1e-5, \"rope_theta\": 10000.0, \"squared_relu_tanh_clamp_scale\": 16.0,\n"
        "  \"hybrid_layer_pattern\": \"M-M*EME\",\n"
        "  \"residual\": {\"wide_residual\": {\"num_residuals\": 3, \"retention\": {\"max_forget\": 0.1}}},\n"
        "  \"moe\": {\"num_experts\": %d, \"num_experts_per_tok\": %d, \"num_shared_experts\": 1,\n"
        "            \"expert_hidden_dim\": %d, \"expert_latent_dim\": %d, \"routed_scale\": 3.16,\n"
        "            \"renorm_strategy\": \"NORMALIZED_SIGMOID\", \"router_bias_space\": \"score\", \"shortcut_moe_pos1\": true},\n"
        "  \"gdp\": {\"n_qk_heads\": %d, \"n_v_heads\": %d, \"qk_head_dim\": %d, \"v_head_dim\": %d,\n"
        "            \"conv_kernel_size\": %d, \"num_householder\": 3, \"decay\": {\"lower_bound\": null}},\n"
        "  \"dsa\": {\"n_heads\": %d, \"head_dim\": %d, \"topk\": 64, \"norm_eps\": 1e-6, \"rope_head_dim\": 0},\n"
        "  \"mtp\": {\"n_layers\": 1, \"depth\": 3, \"is_moe\": true, \"shortcut_moe\": true}\n"
        "}\n",
        D, FF, V, H_mqa, HKV, HD, E, E_USED, E_FF, LAT, GDP_H, GDP_H, GDP_QK, GDP_V, GDP_K, IDX_H, IDX_D);
    fclose(pf);

    st_builder b = { 0 };
    // Vision tensors that MUST be stripped
    stb_add_bf16_det(&b, "vision_encoder.conv1.weight", 2, 64, 64, 11, 0.5f);
    stb_add_bf16_det(&b, "pre_mm_projector_norm.weight", 1, 64, 1, 12, 1.0f);
    stb_add_bf16_det(&b, "patch_merger.merging_layer.weight", 2, 64, 64, 13, 0.5f);
    stb_add_bf16_det(&b, "vision_language_adapter.w_in.weight", 2, 64, 64, 14, 0.5f);

    // Top-level trunk tensors
    stb_add_bf16_det(&b, "tok_embeddings.weight", 2, V, D, 100, 0.4f);
    stb_add_bf16_det(&b, "output.weight", 2, V, D, 101, 0.4f);
    stb_add_bf16_det(&b, "norm.weight", 1, D, 1, 102, 1.0f);
    stb_add_bf16_det(&b, "wide_residual_readout.read_logit", 1, 3, 1, 103, 0.5f);

    // Sublayers: s=0(M,b0), s=1(-,b0), s=2(M,b1), s=3(*,b2)+s=4(E,b2 stored on s=3), s=5(M,b3)+s=6(E,b3 stored on s=5)
    const int gdp_subs[3] = { 0, 2, 5 };
    for (int gi = 0; gi < 3; gi++) {
        int s = gdp_subs[gi];
        char nm[160];
        uint32_t sd = 200u + (uint32_t)s * 30u;
        snprintf(nm, sizeof nm, "layers.%d.attention_norm.weight", s); stb_add_bf16_det(&b, nm, 1, D, 1, sd+1, 1.0f);
        snprintf(nm, sizeof nm, "layers.%d.attention_connection.reader.read_logit", s); stb_add_bf16_det(&b, nm, 1, 3, 1, sd+2, 0.7f);
        snprintf(nm, sizeof nm, "layers.%d.attention_connection.writer.write_logit", s); stb_add_bf16_det(&b, nm, 1, 3, 1, sd+3, 0.7f);
        snprintf(nm, sizeof nm, "layers.%d.attention_connection.writer.discount.retention_logit", s); stb_add_bf16_det(&b, nm, 1, 3, 1, sd+4, 0.7f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wq.weight", s); stb_add_bf16_det(&b, nm, 2, GDP_H*GDP_QK, D, sd+5, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wk.weight", s); stb_add_bf16_det(&b, nm, 2, GDP_H*GDP_QK*3, D, sd+6, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wv.weight", s); stb_add_bf16_det(&b, nm, 2, GDP_H*GDP_V*3, D, sd+7, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wo_gate.weight", s); stb_add_bf16_det(&b, nm, 2, GDP_H*GDP_V, D, sd+8, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wo.weight", s); stb_add_bf16_det(&b, nm, 2, D, GDP_H*GDP_V, sd+9, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.q_conv1d.weight", s); stb_add_bf16_det(&b, nm, 2, GDP_H*GDP_QK, GDP_K, sd+10, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.k_conv1d.weight", s); stb_add_bf16_det(&b, nm, 2, GDP_H*GDP_QK*3, GDP_K, sd+11, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.v_conv1d.weight", s); stb_add_bf16_det(&b, nm, 2, GDP_H*GDP_V*3, GDP_K, sd+12, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.w_decay.weight", s); stb_add_bf16_det(&b, nm, 2, GDP_H, D, sd+13, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.w_beta.weight", s); stb_add_bf16_det(&b, nm, 2, GDP_H*3, D, sd+14, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.decay.A_log", s); stb_add_bf16_det(&b, nm, 1, GDP_H, 1, sd+15, 0.5f);
        snprintf(nm, sizeof nm, "layers.%d.attention.decay.dt_bias", s); stb_add_bf16_det(&b, nm, 1, GDP_H, 1, sd+16, 0.2f);
        snprintf(nm, sizeof nm, "layers.%d.attention.o_norm.weight", s); stb_add_bf16_det(&b, nm, 1, GDP_H*GDP_V, 1, sd+17, 1.0f);
    }

    // Sublayer 1: Dense FFN with tiny 1e-4 companion qscale_weight trap!
    stb_add_bf16_det(&b, "layers.1.ffn_norm.weight", 1, D, 1, 501, 1.0f);
    stb_add_bf16_det(&b, "layers.1.ffn_connection.reader.read_logit", 1, 3, 1, 502, 0.5f);
    stb_add_bf16_det(&b, "layers.1.ffn_connection.writer.write_logit", 1, 3, 1, 503, 0.5f);
    stb_add_bf16_det(&b, "layers.1.ffn_connection.writer.discount.retention_logit", 1, 3, 1, 504, 0.5f);
    stb_add_bf16_det(&b, "layers.1.ffn.ffn.w1.weight", 2, FF, D, 505, 0.45f);
    stb_add_f32_const(&b, "layers.1.ffn.ffn.w1.qscale_weight", 2, FF, D / 32, 0.0001220703125f);
    stb_add_bf16_det(&b, "layers.1.ffn.ffn.w2.weight", 2, D, FF, 506, 0.45f);
    stb_add_f32_const(&b, "layers.1.ffn.ffn.w2.qscale_weight", 2, D, FF / 32, 0.0001220703125f);

    // Sparse-MQA sublayers: s=3 (trunk b2) and mtp_layers.0 (MTP b4)
    const char *mqa_pfxs[2] = { "layers.3", "mtp_layers.0" };
    for (int mi = 0; mi < 2; mi++) {
        const char *p = mqa_pfxs[mi];
        char nm[192];
        uint32_t sd = 700u + (uint32_t)mi * 50u;
        snprintf(nm, sizeof nm, "%s.attention_norm.weight", p); stb_add_bf16_det(&b, nm, 1, D, 1, sd+1, 1.0f);
        if (mi == 0) {
            snprintf(nm, sizeof nm, "%s.attention_connection.reader.read_logit", p); stb_add_bf16_det(&b, nm, 1, 3, 1, sd+2, 0.5f);
            snprintf(nm, sizeof nm, "%s.attention_connection.writer.write_logit", p); stb_add_bf16_det(&b, nm, 1, 3, 1, sd+3, 0.5f);
            snprintf(nm, sizeof nm, "%s.attention_connection.writer.discount.retention_logit", p); stb_add_bf16_det(&b, nm, 1, 3, 1, sd+4, 0.5f);
        }
        snprintf(nm, sizeof nm, "%s.attention.wq.weight", p); stb_add_bf16_det(&b, nm, 2, H_mqa*HD, D, sd+5, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.wq.qscale_weight", p); stb_add_f32_const(&b, nm, 2, H_mqa*HD, D/32, 0.000244140625f);
        snprintf(nm, sizeof nm, "%s.attention.wk.weight", p); stb_add_bf16_det(&b, nm, 2, HKV*HD, D, sd+6, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.wk.qscale_weight", p); stb_add_f32_const(&b, nm, 2, HKV*HD, D/32, 0.000244140625f);
        snprintf(nm, sizeof nm, "%s.attention.wv.weight", p); stb_add_bf16_det(&b, nm, 2, HKV*HD, D, sd+7, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.wo.weight", p); stb_add_bf16_det(&b, nm, 2, D, H_mqa*HD, sd+8, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.q_input_norm.weight", p); stb_add_bf16_det(&b, nm, 1, D, 1, sd+9, 1.0f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.q_input_norm.bias", p); stb_add_bf16_det(&b, nm, 1, D, 1, sd+10, 0.1f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.k_norm.weight", p); stb_add_bf16_det(&b, nm, 1, IDX_D, 1, sd+11, 1.0f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.k_norm.bias", p); stb_add_bf16_det(&b, nm, 1, IDX_D, 1, sd+12, 0.1f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.wq_b.weight", p); stb_add_bf16_det(&b, nm, 2, IDX_H*IDX_D, D, sd+13, 0.3f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.wq_b.qscale_weight", p); stb_add_f32_const(&b, nm, 2, IDX_H*IDX_D, D/32, 0.000244140625f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.wk.weight", p); stb_add_bf16_det(&b, nm, 2, IDX_D, D, sd+14, 0.3f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.weights_proj.weight", p); stb_add_bf16_det(&b, nm, 2, IDX_H, D, sd+15, 0.3f);
    }

    // Shortcut-MoE on s=3 (b2), s=5 (b3), and mtp_layers.0 (b4)
    const char *moe_pfxs[3] = { "layers.3", "layers.5", "mtp_layers.0" };
    for (int mi = 0; mi < 3; mi++) {
        const char *p = moe_pfxs[mi];
        char nm[192];
        uint32_t sd = 900u + (uint32_t)mi * 100u;
        snprintf(nm, sizeof nm, "%s.ffn_norm.weight", p); stb_add_bf16_det(&b, nm, 1, D, 1, sd+1, 1.0f);
        if (mi < 2) {
            snprintf(nm, sizeof nm, "%s.ffn_connection.reader.read_logit", p); stb_add_bf16_det(&b, nm, 1, 3, 1, sd+2, 0.5f);
            snprintf(nm, sizeof nm, "%s.ffn_connection.writer.write_logit", p); stb_add_bf16_det(&b, nm, 1, 3, 1, sd+3, 0.5f);
            snprintf(nm, sizeof nm, "%s.ffn_connection.writer.discount.retention_logit", p); stb_add_bf16_det(&b, nm, 1, 3, 1, sd+4, 0.5f);
            snprintf(nm, sizeof nm, "%s.shortcut_moe_reader.read_logit", p); stb_add_bf16_det(&b, nm, 1, 3, 1, sd+5, 0.5f);
        }
        snprintf(nm, sizeof nm, "%s.shortcut_moe_pre_norm.weight", p); stb_add_bf16_det(&b, nm, 1, D, 1, sd+6, 1.0f);
        snprintf(nm, sizeof nm, "%s.gate.weight", p); stb_add_bf16_det(&b, nm, 2, E, D, sd+7, 0.4f);

        // Give reverse-ordered router_biases so permutation is guaranteed non-identity!
        float rbias[16];
        for (int e = 0; e < E; e++) rbias[e] = (float)(e * 0.25f) - 1.5f;
        snprintf(nm, sizeof nm, "%s.router_biases", p);
        stb_add(&b, nm, "F32", 1, E, 1, rbias, sizeof(rbias));

        snprintf(nm, sizeof nm, "%s.routed_expert_down_proj.weight", p); stb_add_bf16_det(&b, nm, 2, LAT, D, sd+8, 0.35f);
        snprintf(nm, sizeof nm, "%s.routed_expert_norm.weight", p); stb_add_bf16_det(&b, nm, 1, LAT, 1, sd+9, 1.0f);
        snprintf(nm, sizeof nm, "%s.routed_expert_up_proj.weight", p); stb_add_bf16_det(&b, nm, 2, D, LAT, sd+10, 0.35f);
        snprintf(nm, sizeof nm, "%s.shared_experts.w1.weight", p); stb_add_bf16_det(&b, nm, 2, E_FF, D, sd+11, 0.35f);
        snprintf(nm, sizeof nm, "%s.shared_experts.w1.qscale_weight", p); stb_add_f32_const(&b, nm, 2, E_FF, D/32, 0.0001f);
        snprintf(nm, sizeof nm, "%s.shared_experts.w2.weight", p); stb_add_bf16_det(&b, nm, 2, D, E_FF, sd+12, 0.35f);
        for (int e = 0; e < E; e++) {
            snprintf(nm, sizeof nm, "%s.experts.%d.w1", p, e);
            stb_add_mxfp4_det(&b, nm, E_FF, LAT, e + mi * 17, 1);
            snprintf(nm, sizeof nm, "%s.experts.%d.w2", p, e);
            stb_add_mxfp4_det(&b, nm, LAT, E_FF, e + mi * 17, 2);
        }
    }

    // MTP top-level projection & norms
    stb_add_bf16_det(&b, "mtp_linear.weight", 2, D, 2 * D, 1300, 0.35f);
    stb_add_f32_const(&b, "mtp_linear.qscale_weight", 2, D, (2 * D) / 32, 0.0001f);
    stb_add_bf16_det(&b, "mtp_norm_e.weight", 1, D, 1, 1301, 1.0f);
    stb_add_bf16_det(&b, "mtp_norm_h.weight", 1, D, 1, 1302, 1.0f);
    stb_add_bf16_det(&b, "mtp_norm.weight", 1, D, 1, 1303, 1.0f);

    stb_write_safetensors(&b, st_path);

    // Run foundry ingestion with hot_experts = 3 (warm = 13)
    nemochonk_derive_opts opts = {
        .src_path = dir,
        .out_path = out_path,
        .dense_quant = T_Q8_0,
        .gate_quant = T_BF16,
        .hot_experts = 3,
        .n_threads = 4,
        .no_mtp = false,
    };
    assert(nemochonk_derive_ingest(&opts) == 0);

    // Open and validate the derived GGUF
    gguf_file g;
    assert(gguf_open(&g, out_path));
    nemochonk_shape sh;
    char why[512] = "";
    assert(nemochonk_validate_gguf_header(&g, &sh, -1, true, why, sizeof why) == 0);
    assert(sh.n_trunk == 4 && sh.n_mtp == 1 && sh.n_blocks == 5);
    assert(sh.warm_region_offset > 0 && (sh.warm_region_offset % 4096ULL) == 0);

    // 1. Vision tensors must be completely absent
    for (uint64_t i = 0; i < g.n_tensors; i++) {
        assert(strstr(g.tensors[i].name, "vision") == NULL);
        assert(strstr(g.tensors[i].name, "patch_merger") == NULL);
        assert(strstr(g.tensors[i].name, "qscale") == NULL);
    }

    // 2. CRITICAL SCALE FIX check: blk.0.ffn_up.weight (from layers.1.ffn.ffn.w1.weight,
    //    which had a 1.22e-4 qscale_weight companion!) must match true unscaled BF16 within Q8_0 tolerance
    gguf_tensor *ffn_up = gguf_find_tensor(&g, "blk.0.ffn_up.weight");
    const st_builder_item *raw_w1 = stb_find(&b, "layers.1.ffn.ffn.w1.weight");
    assert(ffn_up && ffn_up->type == T_Q8_0 && raw_w1);
    float deq_row[64];
    dequant_row(T_Q8_0, ffn_up->data, deq_row, D);
    const uint16_t *raw_w1_bf16 = (const uint16_t *)raw_w1->bytes;
    float max_abs = 0.0f, max_err = 0.0f;
    for (int d = 0; d < D; d++) {
        float ref = bf16_to_f32(raw_w1_bf16[d]);
        float err = fabsf(deq_row[d] - ref);
        if (fabsf(ref) > max_abs) max_abs = fabsf(ref);
        if (err > max_err) max_err = err;
    }
    assert(max_abs > 0.25f);             // true magnitude preserved (not shrunk by 1e-4!)
    assert(max_err < max_abs / 100.0f);  // clean single-pass Q8_0 accuracy (< 1%)

    // 3. Router & norms in BF16; indexer & GDP alpha/beta in BF16 (>= 8-bit)
    gguf_tensor *router = gguf_find_tensor(&g, "blk.2.ffn_gate_inp.weight");
    gguf_tensor *anorm  = gguf_find_tensor(&g, "blk.2.attn_norm.weight");
    gguf_tensor *idx_qb = gguf_find_tensor(&g, "blk.2.indexer.attn_q_b.weight");
    gguf_tensor *salpha = gguf_find_tensor(&g, "blk.0.ssm_alpha.weight");
    assert(router && router->type == T_BF16);
    assert(anorm  && anorm->type  == T_BF16);
    assert(idx_qb && idx_qb->type == T_BF16);
    assert(salpha && salpha->type == T_BF16);

    // 4. Lossless MXFP4 bit-exact check across permuted exps_hot and exps_warm!
    gguf_tensor *up_hot  = gguf_find_tensor(&g, "blk.2.ffn_up_exps_hot.weight");
    gguf_tensor *up_warm = gguf_find_tensor(&g, "blk.2.ffn_up_exps_warm.weight");
    assert(up_hot && up_hot->type == T_MXFP4 && up_hot->ne[2] == 3);
    assert(up_warm && up_warm->type == T_MXFP4 && up_warm->ne[2] == 13);
    // Verify warm tensor file offset equals 4096-aligned warm_region_offset
    size_t map_sz = 0;
    const uint8_t *map_base = (const uint8_t *)gguf_map_part(&g, 0, &map_sz);
    assert((uint64_t)((const uint8_t *)up_warm->data - map_base) == sh.warm_region_offset);

    // Check every logical expert e in 0..E-1 against raw safetensors E2M1 * UE8M0 bit-for-bit!
    bool non_identity = false;
    const size_t slice_bytes = (size_t)E_FF * ggml_row_size(T_MXFP4, LAT);
    for (int e = 0; e < E; e++) {
        uint16_t slot = sh.perm[2 * NEMOCHONK_MAX_EXPERTS + e];
        if (slot != (uint16_t)e) non_identity = true;
        const uint8_t *slice_ptr = (slot < 3)
            ? ((const uint8_t *)up_hot->data + (size_t)slot * slice_bytes)
            : ((const uint8_t *)up_warm->data + (size_t)(slot - 3) * slice_bytes);

        char wn[192], sn[192];
        snprintf(wn, sizeof wn, "layers.3.experts.%d.w1.weight", e);
        snprintf(sn, sizeof sn, "layers.3.experts.%d.w1.weight_scale", e);
        const st_builder_item *rw = stb_find(&b, wn);
        const st_builder_item *rs = stb_find(&b, sn);
        assert(rw && rs);

        for (int r = 0; r < E_FF; r++) {
            float got[32];
            dequant_row_mxfp4_ref(slice_ptr + (size_t)r * ggml_row_size(T_MXFP4, LAT), got, LAT);
            const uint8_t *pbytes = rw->bytes + (size_t)r * (size_t)(LAT / 2);
            uint8_t uesc = rs->bytes[r];
            for (int c = 0; c < LAT; c++) {
                uint8_t nib = (c & 1) ? ((pbytes[c / 2] >> 4) & 0x0Fu) : (pbytes[c / 2] & 0x0Fu);
                float want = e2m1_ref(nib, uesc);
                assert(memcmp(&got[c], &want, 4) == 0);
            }
        }
    }
    assert(non_identity); // proves permutation actually reordered experts!

    // 5. Exercise `model_nemochonk_fit_print` (JSON schema xyntetik.runner.fit.v1)
    model_params mp = {0};
    mp.n_threads = 4;
    fj fit_w;
    fj_begin(&fit_w, out_path);
    assert(model_nemochonk_fit_print(&g, out_path, 4096, &mp, 1, &fit_w) == 0);
    fj_finish(&fit_w);
    assert(fit_w.b.s && !fit_w.b.failed);
    jv *fit_j = json_parse(fit_w.b.s, fit_w.b.n);
    assert(fit_j != NULL);
    jv *fit_model = jv_get(fit_j, "model");
    jv *fit_verdict = jv_get(fit_j, "verdict");
    assert(fit_model && strcmp(jv_str(jv_get(fit_model, "architecture"), ""), "nemochonk") == 0);
    assert(fit_verdict && strcmp(jv_str(jv_get(fit_verdict, "code"), ""), "fits") == 0);
    jv_free(fit_j);
    free(fit_w.b.s);

    // 6. Verify 95.2B full-scale hybrid VRAM + DDR5 budget at --context 262144
    nemochonk_shape full_s = {0};
    full_s.n_trunk = 40;
    full_s.n_mtp = 1;
    full_s.n_blocks = 41;
    full_s.n_embd = 3072;
    full_s.n_vocab = 262144;
    full_s.n_ctx_train = 1048576;
    full_s.n_head = 32;
    full_s.n_head_kv = 1;
    full_s.head_dim = 256;
    full_s.idx_heads = 4;
    full_s.idx_dim = 128;
    full_s.idx_topk = 2048;
    full_s.gdp_qk_heads = 8;
    full_s.gdp_v_heads = 8;
    full_s.gdp_qk_dim = 128;
    full_s.gdp_v_dim = 64;
    full_s.gdp_conv_k = 4;
    full_s.hc_count = 3;
    full_s.n_expert = 512;
    full_s.n_expert_used = 10;
    full_s.n_expert_shared = 1;
    full_s.n_ff_exp = 3072;
    full_s.moe_latent = 1024;
    full_s.n_gdp_blocks = 32;
    full_s.n_mqa_blocks = 8;
    full_s.n_dense_ffn_blocks = 4;
    full_s.n_moe_blocks = 28;
    full_s.block_ffn[2] = 'E';
    full_s.eff_hot[2] = 60;
    full_s.single_expert_bytes = 2ULL * 3072ULL * ggml_row_size(T_MXFP4, 1024); // 3,334,144 B
    full_s.dense_shared_bytes  = 5379628544ULL; // ~5.01 GiB exact Q8_0 + BF16 core
    full_s.mtp_nonexp_bytes    = 99562240ULL;   // ~0.09 GiB MTP non-expert
    full_s.mtp_exp_bytes       = 512ULL * full_s.single_expert_bytes; // ~1.59 GiB MTP experts
    full_s.trunk_routed_bytes  = 28ULL * 512ULL * full_s.single_expert_bytes;
    full_s.exps_hot_bytes      = 28ULL * 60ULL * full_s.single_expert_bytes;
    full_s.exps_warm_bytes     = 28ULL * 452ULL * full_s.single_expert_bytes;
    // the layout the plan charges walks every block: the 28 trunk MoE layers at 60 hot, the MTP block's 512, and the
    // dense arenas as the packer lays them out (the core's tensors rounded to 256 bytes, plus each block's router
    // permutation: a little over the raw sums)
    for (int fb = 0; fb < 40; fb++) full_s.block_ffn[fb] = 0;
    for (int fb = 12; fb < 40; fb++) { full_s.block_ffn[fb] = 'E'; full_s.eff_hot[fb] = 60; }
    full_s.block_ffn[40] = 'E';
    full_s.eff_hot[40] = 512;
    full_s.n_ff_dense = 12288;
    full_s.dense_arena_bytes = full_s.dense_shared_bytes + 28ULL * 1024ULL + (1ULL << 20);
    full_s.mtp_arena_bytes = full_s.mtp_nonexp_bytes + 1024ULL + (64ULL << 10);
    nemochonk_fit_plan full_p;
    nemochonk_compute_fit_plan(&full_s, 262144, 512, 24, 1, true, true, &full_p);
    printf("m1 full-scale plan: device %.2f GiB (dense %.2f, mtp %.2f, ctx %.2f, hot %.2f, scratch %.2f), host locked "
           "%.2f GiB\n", full_p.vram_total / 1073741824.0, full_p.vram_dense_shared / 1073741824.0,
           full_p.vram_mtp / 1073741824.0, full_p.vram_ctx_arena / 1073741824.0, full_p.vram_exps_hot / 1073741824.0,
           full_p.vram_scratch_dma / 1073741824.0, full_p.ram_locked_total / 1073741824.0);
    assert(full_p.mqa_row_bytes == 660ULL);
    assert(full_p.vram_total < (15ULL << 30));       // Milestone 1 gate: < 15.0 GiB VRAM
    assert(full_p.ram_locked_total < (41ULL << 30)); // Milestone 1 gate: < 41.0 GiB locked DDR5

    // H104 block 4 has IQ2_XS up and IQ2_XXS down. Their GGML blocks
    // encode 256 weights in 74 and 66 bytes respectively. Check both
    // strides and keep this mixed bank out of homogeneous warm pooling.
    nemochonk_shape mixed = full_s;
    mixed.moe_latent = 768;
    mixed.n_ff_exp = 4096;
    mixed.n_moe_blocks = 1;
    mixed.n_blocks = mixed.n_trunk = 1;
    mixed.n_mtp = 0;
    mixed.block_ffn[0] = 'E';
    mixed.file_hot[0] = mixed.eff_hot[0] = 104;
    mixed.hot_exp_type[0] = T_MXFP4;
    mixed.warm_exp_type[0] = T_IQ2_XS;
    mixed.warm_down_type[0] = T_IQ2_XXS;
    mixed.compact_host = true;
    nemochonk_layout split;
    nemochonk_layout_compute(&mixed, 4096, 256, true, false, false, &split);
    assert(split.w1_warm_slice[0] == 4096ULL * 3 * 74);
    assert(split.w2_warm_slice[0] == 768ULL * 16 * 66);
    assert(!nemochonk_can_warm_pool(&mixed, &split, true, false, 0, false, NULL, NULL));

    // 7. Negative control: corrupt router type to Q4_K in descriptor -> validator must refuse!
    router->type = T_Q4_K;
    assert(nemochonk_validate_gguf_header(&g, &sh, -1, true, why, sizeof why) == -1);
    assert(strstr(why, "router must stay BF16") != NULL);
    router->type = T_BF16;

    gguf_close(&g);
    stb_free(&b);

    // Cleanup temporary fixture files
    char rm_p[560];
    snprintf(rm_p, sizeof rm_p, "%s/derived.gguf.derive.json", dir); unlink(rm_p);
    snprintf(rm_p, sizeof rm_p, "%s/derived.gguf.README.md", dir); unlink(rm_p);
    unlink(out_path);
    unlink(st_path);
    unlink(params_path);
    rmdir(dir);

    printf("test-nemochonk-m1: PASS (vision strip, qscale_weight skip, >=8-bit floors, bit-exact MXFP4 repack, uint16 bijection, 4K page alignment)\n");
    return 0;
}
