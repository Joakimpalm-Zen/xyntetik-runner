// Milestone 4 regression & verification tests for NemoChonk ("nemochonk"):
// 1. OCP E4M3FN (FP8) round-to-nearest-even & zero-safe group-128 power-of-two scale parity.
// 2. Deterministic 4-pass IEEE radix top-K selector (0-ULP CPU == sm_120 CUDA across
//    1976-positive + 328-zero cutoff ties and 262,144-token long-context scans).
// 3. End-to-end synthetic Sparse-MQA + DSA Indexer GGUF crossing dense -> sparse
//    (idx_topk = 8, T = 20): 0-ULP invariance across W=1 solo decode, batched
//    keep-forward, --hot-experts {0,6,16}, and --gpu off, with constant
//    gpu_live_buffers() proving zero mid-session CUDA allocations.
// 4. Optional real-95.2B checkpoint validation modes (--oracle-2304 and --long-ctx
//    across 32K, 128K, and 256K tokens).

#include "compat.h"
#include "gguf.h"
#include "gpu.h"
#include "json.h"
#include "model.h"
#include "nemochonk.h"
#include "nemochonk_model.h"
#include "quants.h"
#include "test_stdout.h"
#include "tokenizer.h"

#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifdef RUNNER_GPU_METAL
#define NC_TEST_DEVICE "Metal"
#else
#define NC_TEST_DEVICE "sm_120 CUDA"
#endif

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint16_t f32_to_bf16_t(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

typedef struct {
    char    name[192];
    char    dtype[12];
    int     n_dims;
    int64_t shape[2];
    uint8_t *bytes;
    size_t  nbytes;
} st_item;

typedef struct {
    st_item *items;
    int      n;
    int      cap;
} st_bld;

static void sb_add(st_bld *b, const char *name, const char *dtype,
                   int n_dims, int64_t d0, int64_t d1,
                   const void *data, size_t nbytes) {
    if (b->n == b->cap) {
        b->cap = b->cap ? b->cap * 2 : 128;
        b->items = realloc(b->items, sizeof(*b->items) * (size_t)b->cap);
        assert(b->items);
    }
    st_item *it = &b->items[b->n++];
    memset(it, 0, sizeof *it);
    snprintf(it->name, sizeof it->name, "%s", name);
    snprintf(it->dtype, sizeof it->dtype, "%s", dtype);
    it->n_dims = n_dims;
    it->shape[0] = d0;
    it->shape[1] = d1;
    it->bytes = malloc(nbytes ? nbytes : 1);
    assert(it->bytes);
    if (nbytes) memcpy(it->bytes, data, nbytes);
    it->nbytes = nbytes;
}

static void sb_add_bf16(st_bld *b, const char *name, int n_dims,
                        int64_t d0, int64_t d1, uint32_t seed, float amp) {
    size_t n = (size_t)d0 * (size_t)(n_dims == 2 ? d1 : 1);
    uint16_t *buf = malloc(n * 2);
    assert(buf);
    uint32_t x = seed ? seed : 1u;
    for (size_t i = 0; i < n; i++) {
        x = x * 1664525u + 1013904223u;
        float v = ((float)((int32_t)(x >> 16) - 32768) / 32768.0f) * amp;
        buf[i] = f32_to_bf16_t(v);
    }
    sb_add(b, name, "BF16", n_dims, d0, d1, buf, n * 2);
    free(buf);
}

static void sb_add_mxfp4(st_bld *b, const char *base, int64_t rows, int64_t cols, uint32_t seed) {
    assert(cols % 32 == 0);
    size_t nb_w = (size_t)rows * (size_t)(cols / 2);
    size_t nb_s = (size_t)rows * (size_t)(cols / 32);
    uint8_t *w = malloc(nb_w);
    uint8_t *sc = malloc(nb_s);
    assert(w && sc);
    uint32_t x = seed ? seed : 7u;
    for (size_t i = 0; i < nb_w; i++) {
        x = x * 1664525u + 1013904223u;
        w[i] = (uint8_t)(x >> 24);
    }
    for (size_t i = 0; i < nb_s; i++) {
        x = x * 1664525u + 1013904223u;
        sc[i] = (uint8_t)(122u + ((x >> 24) % 5u));
    }
    char nm[256];
    snprintf(nm, sizeof nm, "%s.weight", base);
    sb_add(b, nm, "U8", 2, rows, cols / 2, w, nb_w);
    snprintf(nm, sizeof nm, "%s.weight_scale", base);
    sb_add(b, nm, "U8", 2, rows, cols / 32, sc, nb_s);
    free(w);
    free(sc);
}

static void sb_write(const st_bld *b, const char *path) {
    size_t hcap = (size_t)b->n * 256 + 64;
    char *hdr = malloc(hcap);
    assert(hdr);
    size_t pos = 0;
    pos += (size_t)snprintf(hdr + pos, hcap - pos, "{");
    uint64_t off = 0;
    for (int i = 0; i < b->n; i++) {
        const st_item *it = &b->items[i];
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

static void sb_free(st_bld *b) {
    for (int i = 0; i < b->n; i++) free(b->items[i].bytes);
    free(b->items);
    memset(b, 0, sizeof *b);
}

// -----------------------------------------------------------------------------
// 1. OCP E4M3FN (FP8) round-to-nearest-even & zero-safe power-of-two scales
// -----------------------------------------------------------------------------
static void test_fp8_e4m3fn_and_zero_safe_scales(void) {
    // Zero-safe scale (mistral.py:605-615 sets omitted amax floor to 0.0)
    assert(nc_fp8_group_scale_cpu(0.0f) == 0.0f);
    assert(nc_fp8_group_scale_cpu(448.0f * 0.0078125f) == 0.0078125f);
    assert(nc_fp8_group_scale_cpu(448.0f * 0.0078125f * 1.0001f) == 0.015625f);
    assert(nc_fp8_group_scale_cpu(448.0f) == 1.0f);

    // Every finite E4M3FN byte round-trips exactly through f32
    for (int b = 0; b < 256; b++) {
        float f = nc_e4m3fn_to_f32_cpu((uint8_t)b);
        if ((b & 0x7F) == 0x7F) {
            assert(isnan(f));
            assert((nc_f32_to_e4m3fn_cpu(f) & 0x7Fu) == 0x7Fu);
        } else {
            assert(isfinite(f));
            uint8_t rt = nc_f32_to_e4m3fn_cpu(f);
            assert(rt == (uint8_t)b);
        }
    }

    // Saturation to +-448.0 (0x7E / 0xFE, never 0x7F NaN) and IEEE ties-to-even
    assert(nc_f32_to_e4m3fn_cpu(448.0f)   == 0x7Eu);
    assert(nc_f32_to_e4m3fn_cpu(10000.0f) == 0x7Eu);
    assert(nc_f32_to_e4m3fn_cpu(-448.0f)  == 0xFEu);
    assert(nc_f32_to_e4m3fn_cpu(-9999.0f) == 0xFEu);

    // Subnormal midpoints (spacing 2^-9): 0.5 * 2^-9 -> 0 (even), 1.5 * 2^-9 -> 2 (even),
    // 7.5 * 2^-9 -> 8 (0x08 = 2^-6, exact carry into smallest normal!)
    const float u_sub = ldexpf(1.0f, -9);
    assert(nc_f32_to_e4m3fn_cpu(0.5f * u_sub) == 0x00u);
    assert(nc_f32_to_e4m3fn_cpu(1.5f * u_sub) == 0x02u);
    assert(nc_f32_to_e4m3fn_cpu(2.5f * u_sub) == 0x02u);
    assert(nc_f32_to_e4m3fn_cpu(3.5f * u_sub) == 0x04u);
    assert(nc_f32_to_e4m3fn_cpu(7.5f * u_sub) == 0x08u);
    assert(nc_e4m3fn_to_f32_cpu(0x08u) == ldexpf(1.0f, -6));

    printf("ok: OCP E4M3FN round-to-nearest-even & zero-safe group-128 scales\n");
}

// -----------------------------------------------------------------------------
// 2. Deterministic 4-pass IEEE radix top-K selector: cutoff ties & 256K parity
// -----------------------------------------------------------------------------
static void test_dsa_radix_topk_ties_and_256k_parity(void) {
    // Sublayer 39 profile: 2,304 keys with 1,976 positive scores and 328 exact +-0.0f ties
    const int N1 = 2304, K = 2048;
    float *sc1 = calloc((size_t)N1, sizeof(float));
    int32_t *k_cpu1 = malloc(sizeof(int32_t) * (size_t)K);
    int32_t *k_gpu1 = malloc(sizeof(int32_t) * (size_t)K);
    assert(sc1 && k_cpu1 && k_gpu1);

    int zero_indices[328];
    int n_z = 0, n_p = 0;
    uint32_t rng = 0x39A51D01u;
    for (int i = 0; i < N1; i++) {
        // Place 328 zeros deterministically across the 2,304 positions
        bool is_z = ((N1 - i) <= (328 - n_z)) || (n_z < 328 && ((i * 7 + 3) % 7 == 0));
        if (is_z) {
            sc1[i] = (n_z & 1) ? -0.0f : 0.0f; // mix -0.0f and +0.0f
            zero_indices[n_z++] = i;
        } else {
            rng = rng * 1664525u + 1013904223u;
            sc1[i] = 0.001f + 4.0f * ((float)(rng >> 8) / 16777216.0f);
            n_p++;
        }
    }
    assert(n_p == 1976 && n_z == 328);

    nc_dsa_topk_select_cpu(sc1, k_cpu1, N1, K);
    int got_pos = 0, got_zero = 0;
    for (int i = 0; i < K; i++) {
        if (i > 0) assert(k_cpu1[i] > k_cpu1[i - 1]); // strictly ascending sequence order
        if (sc1[k_cpu1[i]] > 0.0f) got_pos++;
        else {
            assert(sc1[k_cpu1[i]] == 0.0f);
            assert(k_cpu1[i] == zero_indices[got_zero]); // lowest-index tie-break!
            got_zero++;
        }
    }
    assert(got_pos == 1976 && got_zero == 72);

    bool ran_device = nc_test_dsa_topk_cuda(sc1, k_gpu1, N1, K);
    if (ran_device) {
        assert(memcmp(k_cpu1, k_gpu1, sizeof(int32_t) * (size_t)K) == 0);
    }

    // Full 262,144-token (256K) long-context scan parity (negative, zero, positive scores)
    const int N2 = 262144;
    float *sc2 = malloc(sizeof(float) * (size_t)N2);
    int32_t *k_cpu2 = malloc(sizeof(int32_t) * (size_t)K);
    int32_t *k_gpu2 = malloc(sizeof(int32_t) * (size_t)K);
    assert(sc2 && k_cpu2 && k_gpu2);
    for (int i = 0; i < N2; i++) {
        rng = rng * 1664525u + 1013904223u;
        if ((i & 31) == 0) sc2[i] = 0.0f;
        else sc2[i] = ((float)((int32_t)(rng >> 8) - 8388608) / 2097152.0f);
    }
    nc_dsa_topk_select_cpu(sc2, k_cpu2, N2, K);
    for (int i = 1; i < K; i++) assert(k_cpu2[i] > k_cpu2[i - 1]);
    if (ran_device) {
        assert(nc_test_dsa_topk_cuda(sc2, k_gpu2, N2, K));
        assert(memcmp(k_cpu2, k_gpu2, sizeof(int32_t) * (size_t)K) == 0);
    }

    printf("ok: DSA 4-pass IEEE radix top-2048 (1976+72/328 zero ties & 262,144-key CPU%s 0-ULP)\n",
           ran_device ? " == " NC_TEST_DEVICE : "");

    free(sc1); free(k_cpu1); free(k_gpu1);
    free(sc2); free(k_cpu2); free(k_gpu2);
}

// -----------------------------------------------------------------------------
// 3. End-to-end synthetic Sparse-MQA + DSA Indexer crossing dense -> sparse
//    (idx_topk = 8, T = 20) + zero mid-session CUDA allocation verification
// -----------------------------------------------------------------------------
static void run_sparse_arm(const char *gguf_path, int hot_exp, bool gpu_off, bool solo_steps,
                           const int32_t *toks, int n_toks, float *out_all, int n_vocab,
                           int32_t *tap_keys_out, int tap_k) {
    model_t m;
    memset(&m, 0, sizeof m);
    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.n_ctx = 0; // exercise default min(n_ctx_train, 262144) sizing!
    mp.n_batch = 32;
    mp.n_threads = 4;
    mp.gpu_mode = gpu_off ? GPU_OFF : GPU_AUTO;
    if (hot_exp >= 0) {
        mp.hot_experts = hot_exp;
        mp.hot_experts_given = true;
    }

    assert(model_load(&m, gguf_path, &mp));
    assert(m.n_ctx == 64); // n_ctx_train == 64 -> min(64, 262144)
    long live_after_load = gpu_live_buffers();

    if (tap_keys_out) {
        model_nemochonk_mqa_tap(&m, true, 0, n_toks - 1, NULL, 0, tap_keys_out, tap_k);
    }

    if (solo_steps) {
        for (int t = 0; t < n_toks; t++) {
            float *lg = model_forward(&m, toks[t], t);
            assert(lg != NULL);
            assert(gpu_live_buffers() == live_after_load); // zero mid-session allocs!
            memcpy(out_all + (size_t)t * (size_t)n_vocab, lg, sizeof(float) * (size_t)n_vocab);
        }
    } else {
        assert(model_forward_batch_keep(&m, toks, n_toks, 0));
        assert(gpu_live_buffers() == live_after_load); // zero mid-session allocs!
        for (int t = 0; t < n_toks; t++) {
            float *lg = model_spec_row_logits(&m, t);
            assert(lg != NULL);
            memcpy(out_all + (size_t)t * (size_t)n_vocab, lg, sizeof(float) * (size_t)n_vocab);
        }
    }
    model_free(&m);
}

static void test_end_to_end_sparse_mqa_zero_alloc_and_invariance(void) {
    char dir_tmpl[] = "/tmp/test-nemochonk-m4-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    assert(dir);

    const int D = 64, FF = 128, V = 128;
    const int H_mqa = 4, HKV = 1, HD = 32;
    const int IDX_H = 2, IDX_D = 32, IDX_TOPK = 8;
    const int GDP_H = 2, GDP_QK = 32, GDP_V = 32, GDP_K = 4;
    const int E = 16, E_USED = 4, E_FF = 64, LAT = 32;

    char params_path[512], st_path[512], out_path[512];
    snprintf(params_path, sizeof params_path, "%s/params.json", dir);
    snprintf(st_path, sizeof st_path, "%s/consolidated.safetensors", dir);
    snprintf(out_path, sizeof out_path, "%s/m4-synth.gguf", dir);

    FILE *pf = fopen(params_path, "wb");
    assert(pf);
    fprintf(pf,
        "{\n"
        "  \"dim\": %d, \"n_layers\": 7, \"hidden_dim\": %d, \"vocab_size\": %d,\n"
        "  \"max_position_embeddings\": 64, \"n_heads\": %d, \"n_kv_heads\": %d, \"head_dim\": %d,\n"
        "  \"norm_eps\": 1e-5, \"rope_theta\": 10000.0, \"squared_relu_tanh_clamp_scale\": 16.0,\n"
        "  \"hybrid_layer_pattern\": \"M-M*EME\",\n"
        "  \"residual\": {\"wide_residual\": {\"num_residuals\": 3, \"retention\": {\"max_forget\": 0.1}}},\n"
        "  \"moe\": {\"num_experts\": %d, \"num_experts_per_tok\": %d, \"num_shared_experts\": 1,\n"
        "            \"expert_hidden_dim\": %d, \"expert_latent_dim\": %d, \"routed_scale\": 3.16,\n"
        "            \"renorm_strategy\": \"NORMALIZED_SIGMOID\", \"router_bias_space\": \"score\", \"shortcut_moe_pos1\": true},\n"
        "  \"gdp\": {\"n_qk_heads\": %d, \"n_v_heads\": %d, \"qk_head_dim\": %d, \"v_head_dim\": %d,\n"
        "            \"conv_kernel_size\": %d, \"num_householder\": 3, \"decay\": {\"lower_bound\": null}},\n"
        "  \"dsa\": {\"n_heads\": %d, \"head_dim\": %d, \"topk\": %d, \"norm_eps\": 1e-6, \"rope_head_dim\": 0},\n"
        "  \"mtp\": {\"n_layers\": 1, \"depth\": 3, \"is_moe\": true, \"shortcut_moe\": true}\n"
        "}\n",
        D, FF, V, H_mqa, HKV, HD, E, E_USED, E_FF, LAT,
        GDP_H, GDP_H, GDP_QK, GDP_V, GDP_K, IDX_H, IDX_D, IDX_TOPK);
    fclose(pf);

    st_bld b = { 0 };
    sb_add_bf16(&b, "tok_embeddings.weight", 2, V, D, 110, 0.4f);
    sb_add_bf16(&b, "output.weight", 2, V, D, 111, 0.4f);
    sb_add_bf16(&b, "norm.weight", 1, D, 1, 112, 1.0f);
    sb_add_bf16(&b, "wide_residual_readout.read_logit", 1, 3, 1, 113, 0.5f);

    const int gdp_subs[3] = { 0, 2, 5 };
    for (int gi = 0; gi < 3; gi++) {
        int sub = gdp_subs[gi];
        char nm[160];
        uint32_t sd = 220u + (uint32_t)sub * 30u;
        snprintf(nm, sizeof nm, "layers.%d.attention_norm.weight", sub); sb_add_bf16(&b, nm, 1, D, 1, sd+1, 1.0f);
        snprintf(nm, sizeof nm, "layers.%d.attention_connection.reader.read_logit", sub); sb_add_bf16(&b, nm, 1, 3, 1, sd+2, 0.7f);
        snprintf(nm, sizeof nm, "layers.%d.attention_connection.writer.write_logit", sub); sb_add_bf16(&b, nm, 1, 3, 1, sd+3, 0.7f);
        snprintf(nm, sizeof nm, "layers.%d.attention_connection.writer.discount.retention_logit", sub); sb_add_bf16(&b, nm, 1, 3, 1, sd+4, 0.7f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wq.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_QK, D, sd+5, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wk.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_QK*3, D, sd+6, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wv.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_V*3, D, sd+7, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wo_gate.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_V, D, sd+8, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.wo.weight", sub); sb_add_bf16(&b, nm, 2, D, GDP_H*GDP_V, sd+9, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.q_conv1d.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_QK, GDP_K, sd+10, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.k_conv1d.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_QK*3, GDP_K, sd+11, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.v_conv1d.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*GDP_V*3, GDP_K, sd+12, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.w_decay.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H, D, sd+13, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.w_beta.weight", sub); sb_add_bf16(&b, nm, 2, GDP_H*3, D, sd+14, 0.3f);
        snprintf(nm, sizeof nm, "layers.%d.attention.decay.A_log", sub); sb_add_bf16(&b, nm, 1, GDP_H, 1, sd+15, 0.5f);
        snprintf(nm, sizeof nm, "layers.%d.attention.decay.dt_bias", sub); sb_add_bf16(&b, nm, 1, GDP_H, 1, sd+16, 0.2f);
        snprintf(nm, sizeof nm, "layers.%d.attention.o_norm.weight", sub); sb_add_bf16(&b, nm, 1, GDP_H*GDP_V, 1, sd+17, 1.0f);
    }

    sb_add_bf16(&b, "layers.1.ffn_norm.weight", 1, D, 1, 511, 1.0f);
    sb_add_bf16(&b, "layers.1.ffn_connection.reader.read_logit", 1, 3, 1, 512, 0.5f);
    sb_add_bf16(&b, "layers.1.ffn_connection.writer.write_logit", 1, 3, 1, 513, 0.5f);
    sb_add_bf16(&b, "layers.1.ffn_connection.writer.discount.retention_logit", 1, 3, 1, 514, 0.5f);
    sb_add_bf16(&b, "layers.1.ffn.ffn.w1.weight", 2, FF, D, 515, 0.45f);
    sb_add_bf16(&b, "layers.1.ffn.ffn.w2.weight", 2, D, FF, 516, 0.45f);

    const char *mqa_pfxs[2] = { "layers.3", "mtp_layers.0" };
    for (int mi = 0; mi < 2; mi++) {
        const char *pfx = mqa_pfxs[mi];
        char nm[192];
        uint32_t sd = 710u + (uint32_t)mi * 50u;
        snprintf(nm, sizeof nm, "%s.attention_norm.weight", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+1, 1.0f);
        if (mi == 0) {
            snprintf(nm, sizeof nm, "%s.attention_connection.reader.read_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+2, 0.5f);
            snprintf(nm, sizeof nm, "%s.attention_connection.writer.write_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+3, 0.5f);
            snprintf(nm, sizeof nm, "%s.attention_connection.writer.discount.retention_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+4, 0.5f);
        }
        snprintf(nm, sizeof nm, "%s.attention.wq.weight", pfx); sb_add_bf16(&b, nm, 2, H_mqa*HD, D, sd+5, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.wk.weight", pfx); sb_add_bf16(&b, nm, 2, HKV*HD, D, sd+6, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.wv.weight", pfx); sb_add_bf16(&b, nm, 2, HKV*HD, D, sd+7, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.wo.weight", pfx); sb_add_bf16(&b, nm, 2, D, H_mqa*HD, sd+8, 0.35f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.q_input_norm.weight", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+9, 1.0f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.q_input_norm.bias", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+10, 0.1f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.k_norm.weight", pfx); sb_add_bf16(&b, nm, 1, IDX_D, 1, sd+11, 1.0f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.k_norm.bias", pfx); sb_add_bf16(&b, nm, 1, IDX_D, 1, sd+12, 0.1f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.wq_b.weight", pfx); sb_add_bf16(&b, nm, 2, IDX_H*IDX_D, D, sd+13, 0.4f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.wk.weight", pfx); sb_add_bf16(&b, nm, 2, IDX_D, D, sd+14, 0.4f);
        snprintf(nm, sizeof nm, "%s.attention.indexer.weights_proj.weight", pfx); sb_add_bf16(&b, nm, 2, IDX_H, D, sd+15, 0.5f);
    }

    const char *moe_pfxs[3] = { "layers.3", "layers.5", "mtp_layers.0" };
    for (int mi = 0; mi < 3; mi++) {
        const char *pfx = moe_pfxs[mi];
        char nm[192];
        uint32_t sd = 910u + (uint32_t)mi * 100u;
        snprintf(nm, sizeof nm, "%s.ffn_norm.weight", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+1, 1.0f);
        if (mi < 2) {
            snprintf(nm, sizeof nm, "%s.ffn_connection.reader.read_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+2, 0.5f);
            snprintf(nm, sizeof nm, "%s.ffn_connection.writer.write_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+3, 0.5f);
            snprintf(nm, sizeof nm, "%s.ffn_connection.writer.discount.retention_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+4, 0.5f);
            snprintf(nm, sizeof nm, "%s.shortcut_moe_reader.read_logit", pfx); sb_add_bf16(&b, nm, 1, 3, 1, sd+5, 0.5f);
        }
        snprintf(nm, sizeof nm, "%s.shortcut_moe_pre_norm.weight", pfx); sb_add_bf16(&b, nm, 1, D, 1, sd+6, 1.0f);
        snprintf(nm, sizeof nm, "%s.gate.weight", pfx); sb_add_bf16(&b, nm, 2, E, D, sd+7, 0.4f);

        float rbias[16];
        for (int e = 0; e < E; e++) rbias[e] = (float)(e * 0.15f) - 1.0f;
        snprintf(nm, sizeof nm, "%s.router_biases", pfx);
        sb_add(&b, nm, "F32", 1, E, 1, rbias, sizeof(rbias));

        snprintf(nm, sizeof nm, "%s.shared_experts.w1.weight", pfx); sb_add_bf16(&b, nm, 2, E_FF, D, sd+8, 0.4f);
        snprintf(nm, sizeof nm, "%s.shared_experts.w2.weight", pfx); sb_add_bf16(&b, nm, 2, D, E_FF, sd+9, 0.4f);
        snprintf(nm, sizeof nm, "%s.routed_expert_down_proj.weight", pfx); sb_add_bf16(&b, nm, 2, LAT, D, sd+10, 0.4f);
        snprintf(nm, sizeof nm, "%s.routed_expert_norm.weight", pfx); sb_add_bf16(&b, nm, 1, LAT, 1, sd+11, 1.0f);
        snprintf(nm, sizeof nm, "%s.routed_expert_up_proj.weight", pfx); sb_add_bf16(&b, nm, 2, D, LAT, sd+12, 0.4f);

        for (int e = 0; e < E; e++) {
            snprintf(nm, sizeof nm, "%s.experts.%d.w1", pfx, e);
            sb_add_mxfp4(&b, nm, E_FF, LAT, sd + 30u + (uint32_t)e * 2u);
            snprintf(nm, sizeof nm, "%s.experts.%d.w2", pfx, e);
            sb_add_mxfp4(&b, nm, LAT, E_FF, sd + 31u + (uint32_t)e * 2u);
        }
    }

    sb_add_bf16(&b, "mtp_linear.weight", 2, D, 2 * D, 1310, 0.35f);
    sb_add_bf16(&b, "mtp_norm_e.weight", 1, D, 1, 1311, 1.0f);
    sb_add_bf16(&b, "mtp_norm_h.weight", 1, D, 1, 1312, 1.0f);
    sb_add_bf16(&b, "mtp_norm.weight", 1, D, 1, 1313, 1.0f);

    sb_write(&b, st_path);
    sb_free(&b);

    nemochonk_derive_opts dopts = {
        .src_path = dir,
        .out_path = out_path,
        .dense_quant = T_Q8_0,
        .gate_quant = T_BF16,
        .hot_experts = 6,
        .n_threads = 2,
        .no_mtp = false,
    };
    assert(nemochonk_derive_ingest(&dopts) == 0);

    const int n_toks = 20;
    const int32_t toks[20] = {
        1, 17, 33, 48, 65, 81, 99, 104, 121, 7,
        29, 54, 72, 13, 91, 118, 42, 63, 88, 109
    };
    const size_t n_floats = (size_t)n_toks * (size_t)V;

    float *lg_solo_6  = malloc(sizeof(float) * n_floats);
    float *lg_batch_6 = malloc(sizeof(float) * n_floats);
    float *lg_hot_0   = malloc(sizeof(float) * n_floats);
    float *lg_hot_16  = malloc(sizeof(float) * n_floats);
    float *lg_cpu     = malloc(sizeof(float) * n_floats);
    assert(lg_solo_6 && lg_batch_6 && lg_hot_0 && lg_hot_16 && lg_cpu);

    int32_t tap_gpu[8] = { -1 }, tap_cpu[8] = { -1 };
    long live_before = gpu_live_buffers();

    run_sparse_arm(out_path,  6, false, true,  toks, n_toks, lg_solo_6,  V, tap_gpu, IDX_TOPK);
    run_sparse_arm(out_path,  6, false, false, toks, n_toks, lg_batch_6, V, NULL, 0);
    run_sparse_arm(out_path,  0, false, false, toks, n_toks, lg_hot_0,   V, NULL, 0);
    run_sparse_arm(out_path, 16, false, false, toks, n_toks, lg_hot_16,  V, NULL, 0);
    run_sparse_arm(out_path,  0, true,  false, toks, n_toks, lg_cpu,     V, tap_cpu, IDX_TOPK);

    long live_after = gpu_live_buffers();
    assert(live_before == live_after);

    for (int k = 0; k < IDX_TOPK; k++) {
        assert(tap_gpu[k] >= 0 && tap_gpu[k] < n_toks);
        if (k > 0) assert(tap_gpu[k] > tap_gpu[k - 1]);
        assert(tap_gpu[k] == tap_cpu[k]);
    }
    for (size_t i = 0; i < n_floats; i++) {
        assert(isfinite(lg_solo_6[i]));
    }
    assert(memcmp(lg_solo_6, lg_batch_6, sizeof(float) * n_floats) == 0);
    assert(memcmp(lg_solo_6, lg_hot_0,   sizeof(float) * n_floats) == 0);
    assert(memcmp(lg_solo_6, lg_hot_16,  sizeof(float) * n_floats) == 0);
    assert(memcmp(lg_solo_6, lg_cpu,     sizeof(float) * n_floats) == 0);

    printf("ok: Sparse-MQA + DSA Indexer (idx_topk=8, T=20) 0-ULP invariant across W=1, batch, hot={0,6,16}, and --gpu off (0 mid-session allocs)\n");

    free(lg_solo_6); free(lg_batch_6); free(lg_hot_0); free(lg_hot_16); free(lg_cpu);
    char rec_path[560], card_path[560];
    snprintf(rec_path, sizeof rec_path, "%s.derive.json", out_path);
    snprintf(card_path, sizeof card_path, "%s.README.md", out_path);
    unlink(params_path);
    unlink(st_path);
    unlink(out_path);
    unlink(rec_path);
    unlink(card_path);
    rmdir(dir);
}

// -----------------------------------------------------------------------------
// 4. Optional Real-95.2B Model Validation Modes (--oracle-2304 and --long-ctx)
// -----------------------------------------------------------------------------
static int argmax_f32(const float *v, int n) {
    int bi = 0;
    float bv = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > bv) { bv = v[i]; bi = i; }
    }
    return bi;
}

static double full_vocab_kld_f64(const float *gold, const float *cand, int n, double *margin_out) {
    double gmax = (double)gold[0], g2 = -1e300, cmax = (double)cand[0];
    for (int i = 1; i < n; i++) {
        double gv = (double)gold[i];
        if (gv > gmax) { g2 = gmax; gmax = gv; }
        else if (gv > g2) { g2 = gv; }
        if ((double)cand[i] > cmax) cmax = (double)cand[i];
    }
    if (margin_out) *margin_out = gmax - g2;
    double zg = 0.0, zc = 0.0;
    for (int i = 0; i < n; i++) {
        zg += exp((double)gold[i] - gmax);
        zc += exp((double)cand[i] - cmax);
    }
    double lzg = gmax + log(zg);
    double lzc = cmax + log(zc);
    double kl = 0.0;
    for (int i = 0; i < n; i++) {
        double lpg = (double)gold[i] - lzg;
        double lpc = (double)cand[i] - lzc;
        kl += exp(lpg) * (lpg - lpc);
    }
    return kl;
}

static int run_oracle_2304(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s --oracle-2304 <model.gguf> <tokens-2304.json> <m4-2304-fp8.logits.f32> <s5.keys.i32> <s39.keys.i32>\n", argv[0]);
        return 1;
    }
    const char *gguf_path   = argv[2];
    const char *toks_path   = argv[3];
    const char *logits_path = argv[4];
    const char *s5_path     = argv[5];
    const char *s39_path    = argv[6];

    size_t jlen = 0;
    char *jbuf = plat_read_file(toks_path, 16u << 20, &jlen);
    assert(jbuf);
    jv *root = json_parse(jbuf, jlen);
    free(jbuf);
    assert(root);
    jv *tarr = jv_get(root, "tokens");
    assert(tarr && tarr->type == J_ARR && tarr->n == 2304);
    int32_t toks[2304];
    for (int i = 0; i < 2304; i++) toks[i] = (int32_t)jv_num(tarr->items[i], 0);
    jv_free(root);

    const int V = 262144;
    float *ref_lg = malloc(sizeof(float) * 16u * (size_t)V);
    int32_t *ref_s5  = malloc(sizeof(int32_t) * 16u * 2048u);
    int32_t *ref_s39 = malloc(sizeof(int32_t) * 16u * 2048u);
    assert(ref_lg && ref_s5 && ref_s39);

    FILE *fl = fopen(logits_path, "rb"); assert(fl);
    assert(fread(ref_lg, sizeof(float), 16u * (size_t)V, fl) == 16u * (size_t)V);
    fclose(fl);
    FILE *f5 = fopen(s5_path, "rb"); assert(f5);
    assert(fread(ref_s5, sizeof(int32_t), 16u * 2048u, f5) == 16u * 2048u);
    fclose(f5);
    FILE *f39 = fopen(s39_path, "rb"); assert(f39);
    assert(fread(ref_s39, sizeof(int32_t), 16u * 2048u, f39) == 16u * 2048u);
    fclose(f39);

    model_t m;
    memset(&m, 0, sizeof m);
    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.n_ctx = 0; // verify default 262,144 static FP8 Sparse-MQA arena!
    mp.n_batch = 512;
    mp.n_threads = 24;
    mp.gpu_mode = GPU_AUTO;

    assert(model_load(&m, gguf_path, &mp));
    assert(m.n_ctx == 262144);
    long live_init = gpu_live_buffers();
    size_t vfree0 = 0, vtot0 = 0;
    (void)gpu_mem_info(&vfree0, &vtot0);

    // Chunked prefill 0..62, inspect control pos 63
    assert(model_nemochonk_forward(&m, toks, 63, 0, false, false) == NULL);
    float *lg63 = model_forward(&m, toks[63], 63);
    assert(lg63);
    int top63 = argmax_f32(lg63, V);

    // Chunked prefill 64..2046, inspect control pos 2047
    assert(model_nemochonk_forward(&m, toks + 64, 2047 - 64, 64, false, false) == NULL);
    float *lg2047 = model_forward(&m, toks[2047], 2047);
    assert(lg2047);
    int top2047 = argmax_f32(lg2047, V);

    // Chunked prefill 2048..2287 (sparse regime!)
    assert(model_nemochonk_forward(&m, toks + 2048, 2288 - 2048, 2048, false, false) == NULL);

    // Score positions 2288..2302, then tap sublayer 5 (mqa_idx=0) at pos 2303
    double kl_sum = 0.0, kl_max = 0.0;
    int top1_agree = 0, mq_agree = 0, mq_tot = 0;
    int32_t got_s5[2048];
    for (int i = 0; i < 16; i++) {
        int pos = 2288 + i;
        if (pos == 2303) {
            model_nemochonk_mqa_tap(&m, true, 0, 2303, NULL, 0, got_s5, 2048);
        }
        float *lg = model_forward(&m, toks[pos], pos);
        assert(lg != NULL);
        assert(gpu_live_buffers() == live_init);

        const float *gr = ref_lg + (size_t)i * (size_t)V;
        double margin = 0.0;
        double kl = full_vocab_kld_f64(gr, lg, V, &margin);
        kl_sum += kl;
        if (kl > kl_max) kl_max = kl;
        int gt = argmax_f32(gr, V);
        int ct = argmax_f32(lg, V);
        if (gt == ct) top1_agree++;
        if (margin >= 0.05) {
            mq_tot++;
            if (gt == ct) mq_agree++;
        }
        if (pos == 2303) {
            printf("pos 2303: gold_top1=%d cand_top1=%d kld=%.6f\n", gt, ct, kl);
            assert(ct == 1263);
        }
    }
    model_nemochonk_mqa_tap(&m, false, 0, 0, NULL, 0, NULL, 0);

    // Compute key-set overlap at sublayer 5 pos 2303 (row 15 of ref_s5)
    uint8_t seen[2304] = {0};
    const int32_t *r5_last = ref_s5 + 15u * 2048u;
    for (int k = 0; k < 2048; k++) seen[r5_last[k]] = 1;
    int overlap_s5 = 0;
    for (int k = 0; k < 2048; k++) {
        if (k > 0) assert(got_s5[k] > got_s5[k - 1]);
        if (seen[got_s5[k]]) overlap_s5++;
    }

    size_t vfree1 = 0, vtot1 = 0;
    (void)gpu_mem_info(&vfree1, &vtot1);

    printf("oracle-2304 (-c %d static FP8 arena): live_buffers=%ld->%ld vram_used=%.2f GiB\n",
           m.n_ctx, live_init, gpu_live_buffers(),
           vtot1 ? (double)(vtot1 - vfree1) / 1073741824.0 : 0.0);
    printf("  controls: pos63=%d (want 149788), pos2047=%d (want 1032)\n", top63, top2047);
    printf("  sublayer 5 pos 2303 key overlap vs FP32 shard ref: %d/2048 (%.2f%%)\n",
           overlap_s5, 100.0 * (double)overlap_s5 / 2048.0);
    printf("  pos 2288..2303 (16 sparse rows): mean_kld=%.6f max_kld=%.6f top1=%d/16 margin>=0.05=%d/%d\n",
           kl_sum / 16.0, kl_max, top1_agree, mq_agree, mq_tot);

    assert(top63 == 149788);
    assert(top2047 == 1032);
    assert(kl_sum / 16.0 < 0.05);
    assert(overlap_s5 >= 1980);

    model_free(&m);
    assert(gpu_live_buffers() == 0);
    free(ref_lg); free(ref_s5); free(ref_s39);
    return 0;
}

static double eval_nll_window(model_t *m, const int32_t *toks, int pos_start, int n_eval, int n_vocab) {
    double nll = 0.0;
    for (int i = 0; i < n_eval; i++) {
        float *lg = model_forward(m, toks[pos_start + i], pos_start + i);
        assert(lg != NULL);
        float mx = lg[0];
        for (int v = 1; v < n_vocab; v++) if (lg[v] > mx) mx = lg[v];
        double zs = 0.0;
        for (int v = 0; v < n_vocab; v++) zs += exp((double)lg[v] - (double)mx);
        double lse = (double)mx + log(zs);
        int32_t target = toks[pos_start + i + 1];
        nll += (lse - (double)lg[target]);
    }
    return nll / (double)n_eval;
}

static int run_long_ctx_gate(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s --long-ctx <model.gguf> <corpus.txt>\n", argv[0]);
        return 1;
    }
    const char *gguf_path   = argv[2];
    const char *corpus_path = argv[3];

    model_t m;
    memset(&m, 0, sizeof m);
    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.n_ctx = 262144;
    mp.n_batch = 512;
    mp.n_threads = 24;
    mp.gpu_mode = GPU_AUTO;

    assert(model_load(&m, gguf_path, &mp));
    tokenizer tok;
    memset(&tok, 0, sizeof tok);
    assert(tokenizer_init(&tok, &m.gf));

    size_t clen = 0;
    char *cbuf = plat_read_file(corpus_path, 32u << 20, &clen);
    assert(cbuf && clen > 0);
    int32_t *ctoks = malloc(sizeof(int32_t) * ((size_t)clen + 16u));
    assert(ctoks);
    int n_ctoks = tok_encode(&tok, cbuf, ctoks, (int)clen + 8, false, false);
    free(cbuf);
    assert(n_ctoks > 1200);
    // Hold out 3 disjoint 33-token spans at the tail of ctoks so 32K, 128K, and 256K
    // evaluate NLL/perplexity on genuinely unseen corpus continuations!
    const int eval_win = 32;
    const int holdout_span = eval_win + 1;
    const int n_fill = n_ctoks - 3 * holdout_span;
    assert(n_fill > 512);

    // Three distinct code-symbol needles placed right after BOS, queried at 32K, 128K, and 256K
    // in ONE continuous 262,144-token session!
    const char *needle_def =
        "// Deshi workspace endpoint constants\n"
        "static const uint32_t DESHI_PORT_ALPHA = 49157;\n"
        "static const uint32_t DESHI_PORT_BETA  = 58231;\n"
        "static const uint32_t DESHI_PORT_GAMMA = 63949;\n\n";
    const char *qrys[3] = {
        "\n\n// Return DESHI_PORT_ALPHA literal:\nuint32_t get_alpha(void) { return DESHI_PORT_ALPHA; /* = ",
        "\n\n// Return DESHI_PORT_BETA literal:\nuint32_t get_beta(void) { return DESHI_PORT_BETA; /* = ",
        "\n\n// Return DESHI_PORT_GAMMA literal:\nuint32_t get_gamma(void) { return DESHI_PORT_GAMMA; /* = ",
    };
    const char *expect_str[3] = { "49157", "58231", "63949" };
    const char *labels[3]     = { "32K",   "128K",  "256K"  };
    const int   checkpoints[3] = { 32768,  131072,  262144  };

    int32_t ndef_ids[256];
    int n_ndef = tok_encode(&tok, needle_def, ndef_ids, 256, true, false);
    assert(n_ndef > 8);

    const int max_ctx = 262144;
    int32_t *stream = malloc(sizeof(int32_t) * (size_t)max_ctx);
    assert(stream);
    memcpy(stream, ndef_ids, sizeof(int32_t) * (size_t)n_ndef);
    for (int p = n_ndef; p < max_ctx; p++) {
        stream[p] = ctoks[(p - n_ndef) % n_fill];
    }

    // One-token warmup at pos=0 so the CUDA driver's first-launch parameter page is
    // resident before measuring steady-state VRAM across 32K -> 128K -> 256K.
    assert(model_forward(&m, ndef_ids[0], 0) != NULL);

    long live0 = gpu_live_buffers();
    size_t vfree0 = 0, vtot0 = 0;
    (void)gpu_mem_info(&vfree0, &vtot0);

    int cur_pos = 0;
    for (int ci = 0; ci < 3; ci++) {
        int32_t nqry_ids[128];
        int n_nqry = tok_encode(&tok, qrys[ci], nqry_ids, 128, false, false);
        assert(n_nqry > 4);

        int tgt = checkpoints[ci];
        int gen_budget = 8;
        int p_nll = tgt - eval_win - (n_nqry - 1) - gen_budget;
        assert(p_nll > cur_pos);
        memcpy(stream + p_nll, ctoks + n_fill + ci * holdout_span,
               sizeof(int32_t) * (size_t)holdout_span);

        double t0 = mono_sec();
        int n_pf = p_nll - cur_pos;
        assert(model_nemochonk_forward(&m, stream + cur_pos, n_pf, cur_pos, false, false) == NULL);
        double dt = mono_sec() - t0;
        cur_pos = p_nll;
        assert(gpu_live_buffers() == live0);

        double nll = eval_nll_window(&m, stream, cur_pos, eval_win, m.n_vocab);
        cur_pos += eval_win;
        assert(isfinite(nll) && nll > 0.1 && nll < 6.0);

        assert(model_nemochonk_forward(&m, nqry_ids, n_nqry - 1, cur_pos, false, false) == NULL);
        cur_pos += n_nqry - 1;
        int32_t cur_tok = nqry_ids[n_nqry - 1];
        char gen_buf[256] = "";
        size_t gpos = 0;
        for (int g = 0; g < gen_budget; g++) {
            float *lg = model_forward(&m, cur_tok, cur_pos++);
            assert(lg != NULL);
            assert(gpu_live_buffers() == live0);
            cur_tok = argmax_f32(lg, m.n_vocab);
            char piece[64];
            int slen = tok_decode(&tok, cur_tok, piece, (int)sizeof piece);
            if (slen > 0 && gpos + (size_t)slen + 1 < sizeof gen_buf) {
                memcpy(gen_buf + gpos, piece, (size_t)slen);
                gpos += (size_t)slen;
                gen_buf[gpos] = '\0';
            }
        }
        assert(cur_pos == tgt);
        size_t vf = 0, vt = 0;
        (void)gpu_mem_info(&vf, &vt);
        long long vdelta = (long long)vfree0 - (long long)vf;
        printf("%s gate (pos=%d, prefill=%.1f tok/s): nll=%.4f ppl=%.2f needle_gen=\"%s\" live_buffers=%ld->%ld vram=%.2f GiB (delta=%+lld B)\n",
               labels[ci], cur_pos, dt > 0.0 ? (double)n_pf / dt : 0.0,
               nll, exp(nll), gen_buf, live0, gpu_live_buffers(),
               vt ? (double)(vt - vf) / 1073741824.0 : 0.0,
               vdelta);
        assert(gpu_live_buffers() == live0);
        assert(vdelta >= -(16LL << 20) && vdelta <= (16LL << 20));
        assert(strstr(gen_buf, expect_str[ci]) != NULL);
    }

    free(stream);
    free(ctoks);
    tokenizer_free(&tok);
    model_free(&m);
    assert(gpu_live_buffers() == 0);
    return 0;
}

int main(int argc, char **argv) {
    test_stdout_by_line();
    if (argc >= 2 && !strcmp(argv[1], "--oracle-2304")) {
        return run_oracle_2304(argc, argv);
    }
    if (argc >= 2 && !strcmp(argv[1], "--long-ctx")) {
        return run_long_ctx_gate(argc, argv);
    }

    test_fp8_e4m3fn_and_zero_safe_scales();
    test_dsa_radix_topk_ties_and_256k_parity();
    test_end_to_end_sparse_mqa_zero_alloc_and_invariance();
    printf("test-nemochonk-m4: ALL PASSED\n");
    return 0;
}
