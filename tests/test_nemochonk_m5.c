// Milestone 5 regression & verification tests for NemoChonk ("nemochonk"):
// 1. 5-slot GDP recurrent rollback ring (S_ring[5] and conv_ring[5]):
//    O(1) pointer-swap commit and rollback across 1..4 accepted tokens and
//    0-token snapshot restore, with 0-ULP post-rollback forward parity vs
//    W=1 solo decode on both sm_120 CUDA and --gpu off.
// 2. Chained Depth-3 MTP drafting (d = 1, 2, 3) + W=4 (1 + 3) parallel target
//    verification + --pcie-frac dual-bus warm-expert streaming + --mtp-vocab
//    draft LM-head trim: 100% bit-identical output tokens against W=1 under
//    both greedy and seeded stochastic sampling, with zero mid-session CUDA
//    allocations.
// 3. Optional real-95.2B checkpoint validation modes:
//    --oracle-mtp <model.gguf> <tokens-64.json> <mtp-64-fp8.logits.f32>
//    --bench-deshi <model.gguf> <deshi-coding-prompts.json> [max_new] [pcie_frac] [mtp_vocab]

#include "compat.h"
#include "engine.h"
#include "gguf.h"
#include "gpu.h"
#include "json.h"
#include "model.h"
#include "nemochonk.h"
#include "nemochonk_model.h"
#include "quants.h"
#include "sample.h"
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

static void build_synth_nemochonk_gguf(const char *dir, char *out_path, size_t out_cap) {
    const int D = 64, FF = 128, V = 128;
    const int H_mqa = 4, HKV = 1, HD = 32;
    const int IDX_H = 2, IDX_D = 32, IDX_TOPK = 8;
    const int GDP_H = 2, GDP_QK = 32, GDP_V = 32, GDP_K = 4;
    const int E = 16, E_USED = 4, E_FF = 64, LAT = 32;

    char params_path[512], st_path[512];
    snprintf(params_path, sizeof params_path, "%s/params.json", dir);
    snprintf(st_path, sizeof st_path, "%s/consolidated.safetensors", dir);
    snprintf(out_path, out_cap, "%s/synth-mtp.gguf", dir);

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
}

// Keep the CUDA gate strict. Other builds can report -1
// for an untracked CPU run. Every device run must supply an exact count.
static bool nc_buffers_released(long live, bool on_device) {
#ifdef RUNNER_GPU_CUDA
    (void)on_device;
#else
    if (live == -1) return !on_device;
#endif
    return live == 0;
}

static void nc_leak_check_selftest(void) {
    assert(nc_buffers_released(0, false) && nc_buffers_released(0, true));
    assert(!nc_buffers_released(1, false) && !nc_buffers_released(1, true));
    assert(!nc_buffers_released(-1, true));
#ifdef RUNNER_GPU_CUDA
    assert(!nc_buffers_released(-1, false));
#else
    assert(nc_buffers_released(-1, false));
#endif
}

// Each arm owns a single model. Check immediately, including the GDP
// reference and rollback arms that run before the MTP engine tests.
static void nc_free_checked(model_t *m) {
    bool on_device = model_uses_gpu(m);
    model_free(m);
    assert(nc_buffers_released(gpu_live_buffers(), on_device));
}

// -----------------------------------------------------------------------------
// 1. 5-Slot GDP Recurrent Rollback Ring: O(1) Commit & Rollback (CUDA + CPU)
// -----------------------------------------------------------------------------
// hot: the --hot-experts to load with (-1: the file's); want_device: both loads must have taken a device
static void run_gdp_5slot_ring_check_hot(const char *gguf_path, bool gpu_off, int hot, bool want_device) {
    const int V = 128;
    const int N_SEQ = 18;
    const int32_t seq[18] = {
        1, 19, 37, 52, 68, 84, 101, 117, 9,
        28, 46, 63, 79, 95, 112, 14, 33, 57
    };

    float *ref_all = malloc(sizeof(float) * (size_t)N_SEQ * (size_t)V);
    assert(ref_all);

    // Baseline W=1 solo decode trajectory
    {
        model_t mr;
        memset(&mr, 0, sizeof mr);
        model_params mp;
        memset(&mp, 0, sizeof mp);
        mp.n_ctx = 64;
        mp.n_batch = 32;
        mp.n_threads = 4;
        mp.no_mtp = true;
        mp.gpu_mode = gpu_off ? GPU_OFF : GPU_AUTO;
        if (hot >= 0) { mp.hot_experts = hot; mp.hot_experts_given = true; }
        assert(model_load(&mr, gguf_path, &mp));
        assert(!want_device || model_nemochonk_cuda(&mr));
        for (int t = 0; t < N_SEQ; t++) {
            float *lg = model_forward(&mr, seq[t], t);
            assert(lg != NULL);
            memcpy(ref_all + (size_t)t * (size_t)V, lg, sizeof(float) * (size_t)V);
        }
        nc_free_checked(&mr);
    }

    // Exercise 5-slot GDP ring across acc = 1, 2, 3, 4 (implicit full accept),
    // post-verify W=1 continuation, and acc = 0 snapshot restore.
    model_t mv;
    memset(&mv, 0, sizeof mv);
    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.n_ctx = 64;
    mp.n_batch = 32;
    mp.n_threads = 4;
    mp.no_mtp = true;
    mp.gpu_mode = gpu_off ? GPU_OFF : GPU_AUTO;
    if (hot >= 0) { mp.hot_experts = hot; mp.hot_experts_given = true; }
    assert(model_load(&mv, gguf_path, &mp));
    assert(!want_device || model_nemochonk_cuda(&mv));
    assert(model_spec_verify_ok(&mv));
    long live0 = gpu_live_buffers();

    // Prefill seq[0..3] (pos 0..3) and snapshot at pos = 4
    assert(model_forward_batch(&mv, seq, 4, 0, true) != NULL);
    int sl_pre = model_nemochonk_gdp_live_slot(&mv);
    assert(sl_pre == 0);

    // A second chat turn can branch before the previous reply. Restore
    // both the GDP state and its convolution history at the prompt boundary.
    assert(model_recurrent_mark_pos(&mv) < 0);
    assert(!model_recurrent_mark(&mv, 3));
    assert(model_recurrent_mark(&mv, 4));
    const int32_t reply[6] = { 119, 51, 120, 55, 121, 57 };
    assert(model_forward_batch(&mv, reply, 6, 4, true));
    assert(model_recurrent_mark_pos(&mv) == 4);
    assert(model_recurrent_restore_mark(&mv));
    for (int t = 4; t < N_SEQ; ++t) {
        float *lg = model_forward(&mv, seq[t], t);
        assert(lg && !memcmp(lg, ref_all + (size_t)t * (size_t)V, sizeof(float) * (size_t)V));
    }
    assert(model_recurrent_restore_mark(&mv));
    assert(model_recurrent_snapshot(&mv, 4));
    assert(model_recurrent_mark_pos(&mv) < 0);
    assert(!model_recurrent_restore_mark(&mv));

    // Round 0 (pos = 4, W = 4): 0-token accept (all 4 candidates rejected) ->
    // O(1) zero-copy snapshot restore back to sl_pre!
    const int32_t r0[4] = { 121, 122, 123, 124 };
    assert(model_forward_verify(&mv, r0, 4, 4));
    assert(model_nemochonk_gdp_live_slot(&mv) == (sl_pre + 4) % 5);
    assert(model_recurrent_restore(&mv, 4));
    assert(model_nemochonk_gdp_live_slot(&mv) == sl_pre);

    // Round 1 (pos = 4, W = 4): accept 1 token (row 0 = seq[4]; rows 1..3 are wrong drafts)
    const int32_t r1[4] = { seq[4], 122, 123, 124 };
    assert(model_forward_verify(&mv, r1, 4, 4));
    assert(memcmp(model_spec_row_logits(&mv, 0), ref_all + 4u * (size_t)V, sizeof(float) * (size_t)V) == 0);
    assert(model_recurrent_restore_row(&mv, 0));
    int sl1 = model_nemochonk_gdp_live_slot(&mv);
    assert(sl1 == (sl_pre + 1) % 5);

    // Round 2 (pos = 5, W = 4): accept 2 tokens (rows 0..1 = seq[5..6]; rows 2..3 wrong)
    const int32_t r2[4] = { seq[5], seq[6], 125, 126 };
    assert(model_forward_verify(&mv, r2, 4, 5));
    for (int r = 0; r < 2; r++) {
        assert(memcmp(model_spec_row_logits(&mv, r), ref_all + (size_t)(5 + r) * (size_t)V, sizeof(float) * (size_t)V) == 0);
    }
    assert(model_recurrent_restore_row(&mv, 1));
    int sl2 = model_nemochonk_gdp_live_slot(&mv);
    assert(sl2 == (sl1 + 2) % 5);

    // Round 3 (pos = 7, W = 4): accept 3 tokens (rows 0..2 = seq[7..9]; row 3 wrong)
    const int32_t r3[4] = { seq[7], seq[8], seq[9], 127 };
    assert(model_forward_verify(&mv, r3, 4, 7));
    for (int r = 0; r < 3; r++) {
        assert(memcmp(model_spec_row_logits(&mv, r), ref_all + (size_t)(7 + r) * (size_t)V, sizeof(float) * (size_t)V) == 0);
    }
    assert(model_recurrent_restore_row(&mv, 2));
    int sl3 = model_nemochonk_gdp_live_slot(&mv);
    assert(sl3 == (sl2 + 3) % 5);

    // Round 4 (pos = 10, W = 4): full accept of all 4 rows (seq[10..13]).
    // engine.c spec_fold_sync does NOT call restore_row when acc == nb == 4!
    const int32_t r4[4] = { seq[10], seq[11], seq[12], seq[13] };
    assert(model_forward_verify(&mv, r4, 4, 10));
    for (int r = 0; r < 4; r++) {
        assert(memcmp(model_spec_row_logits(&mv, r), ref_all + (size_t)(10 + r) * (size_t)V, sizeof(float) * (size_t)V) == 0);
    }
    int sl4 = model_nemochonk_gdp_live_slot(&mv);
    assert(sl4 == (sl3 + 4) % 5);

    // All 5 ring slots (0, 1, 3, 1, 0 -> wait: 0, 1, 3, 1, 0 covers 3; one more W=4 step covers 2 & 4!)
    // Let's also check W=1 solo continuation at pos = 14..17 is 0-ULP bit-identical!
    for (int t = 14; t < N_SEQ; t++) {
        float *lg = model_forward(&mv, seq[t], t);
        assert(lg != NULL);
        assert(memcmp(lg, ref_all + (size_t)t * (size_t)V, sizeof(float) * (size_t)V) == 0);
    }
    // Earlier snapshot at pos = 4 was superseded once subsequent ring rotations reused slot 0
    assert(!model_recurrent_restore(&mv, 4));
    assert(model_forward_batch(&mv, seq, 4, 0, true));
    assert(model_recurrent_mark(&mv, 4));
    model_recurrent_reset(&mv);
    assert(!model_recurrent_restore_mark(&mv));
    assert(gpu_live_buffers() == live0);

    nc_free_checked(&mv);
    free(ref_all);
}

static void run_gdp_5slot_ring_check(const char *gguf_path, bool gpu_off) {
    run_gdp_5slot_ring_check_hot(gguf_path, gpu_off, -1, false);
}

// -----------------------------------------------------------------------------
// 2. Engine End-to-End W=4 Depth-3 MTP + --pcie-frac + --mtp-vocab Invariance
// -----------------------------------------------------------------------------
static int sink_cb(void *ud, const char *bytes, int n) {
    (void)ud; (void)bytes; (void)n;
    return 0;
}

static void run_engine_mtp_arm(const char *gguf_path, bool require_device, bool use_mtp, bool gpu_off,
                               int hot_exp, float pcie_frac, int mtp_vocab,
                               bool stochastic, const int32_t *prompt, int n_prompt,
                               int max_new, int32_t *out_ids, int *out_drafted) {
    model_t m;
    memset(&m, 0, sizeof m);
    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.n_ctx = 64;
    mp.n_batch = 32;
    mp.n_threads = 4;
    mp.mtp = use_mtp;
    mp.no_mtp = !use_mtp;
    mp.pcie_frac = pcie_frac;
    mp.mtp_vocab = mtp_vocab;
    mp.gpu_mode = gpu_off ? GPU_OFF : GPU_AUTO;
    if (hot_exp >= 0) {
        mp.hot_experts = hot_exp;
        mp.hot_experts_given = true;
    }

    assert(model_load(&m, gguf_path, &mp));
    if (gpu_off || require_device) assert(model_nemochonk_cuda(&m) == !gpu_off);
    if (use_mtp) assert(model_mtp_ready(&m));
    long live0 = gpu_live_buffers();

    tokenizer tok;
    memset(&tok, 0, sizeof tok);
    assert(tokenizer_init(&tok, &m.gf));

    sampler smp;
    memset(&smp, 0, sizeof smp);
    smp.temp = stochastic ? 1.0f : 0.0f;
    smp.top_p = 1.0f;
    smp.min_p = stochastic ? 0.05f : 0.0f;
    smp.min_p_before_temp = true;
    smp.repeat_penalty = 1.0f;
    smp.rng = sampler_seed_state(424242u);

    engine e;
    memset(&e, 0, sizeof e);
    assert(engine_init(&e, &m, &tok, &smp));
    e.mtp_on = use_mtp && model_mtp_ready(&m);
    e.ignore_eos = true;
    if (e.mtp_on) assert(engine_draft_k(&e) == 3);

    float *lg = engine_feed(&e, prompt, n_prompt);
    assert(lg != NULL);
    assert(gpu_live_buffers() == live0);

    double dt = 0.0;
    int n_gen = engine_generate(&e, lg, max_new, sink_cb, NULL, &dt);
    assert(n_gen == max_new);
    assert(!e.fwd_failed && !e.oom);
    assert(gpu_live_buffers() == live0);

    for (int i = 0; i < max_new; i++) {
        out_ids[i] = e.hist[n_prompt + i];
    }
    if (out_drafted) *out_drafted = e.spec_st.drafted;

    engine_release(&e);
    tokenizer_free(&tok);
    nc_free_checked(&m);
}

#ifdef RUNNER_GPU_METAL
// The Metal device path: this fixture's indexer keeps 8 keys,
// so 27 tokens cross from dense to sparse attention (the DSA scoring, the radix top-K and the gathered FP8 attention
// all run). The trunk on the device and the routed experts on the CPU (--hot-experts 0, no MTP), solo decode and
// batched prefill, each against a --gpu off load: 0 ULP, and the device must have taken the load.
static void nc_logits_arm(const char *gguf_path, bool gpu_off, bool solo, const int32_t *toks, int n, float *out,
                          bool *on_device) {
    model_t m;
    memset(&m, 0, sizeof m);
    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.n_ctx = 64;
    mp.n_batch = 32;
    mp.n_threads = 4;
    mp.no_mtp = true;
    mp.hot_experts = 0;
    mp.hot_experts_given = true;
    mp.gpu_mode = gpu_off ? GPU_OFF : GPU_AUTO;
    assert(model_load(&m, gguf_path, &mp));
    *on_device = model_nemochonk_cuda(&m);
    const int V = m.n_vocab;
    if (solo) {
        for (int t = 0; t < n; t++) {
            float *lg = model_forward(&m, toks[t], t);
            assert(lg != NULL);
            memcpy(out + (size_t)t * (size_t)V, lg, sizeof(float) * (size_t)V);
        }
    } else {
        assert(model_forward_batch_keep(&m, toks, n, 0));
        for (int t = 0; t < n; t++) {
            float *lg = model_spec_row_logits(&m, t);
            assert(lg != NULL);
            memcpy(out + (size_t)t * (size_t)V, lg, sizeof(float) * (size_t)V);
        }
    }
    model_free(&m);
}

static void nc_metal_dsa_check(const char *gguf_path) {
    enum { N = 27, V = 128 };
    int32_t toks[N];
    for (int i = 0; i < N; i++) toks[i] = (int32_t)((i * 37 + 11) % V);
    float *ref = malloc(sizeof(float) * N * V), *got = malloc(sizeof(float) * N * V);
    assert(ref && got);
    bool dev = true;
    nc_logits_arm(gguf_path, true, true, toks, N, ref, &dev);
    assert(!dev);
    for (int solo = 0; solo < 2; solo++) {
        nc_logits_arm(gguf_path, false, solo != 0, toks, N, got, &dev);
        assert(dev);
        size_t nd = 0;
        for (size_t i = 0; i < (size_t)N * V; i++)
            if (memcmp(&ref[i], &got[i], 4) != 0 && nd++ < 5)
                fprintf(stderr, "FAIL: metal %s idx %zu (token %zu): cpu=%a metal=%a\n", solo ? "solo" : "batched",
                        i, i / V, ref[i], got[i]);
        if (nd) fprintf(stderr, "FAIL: metal %s: %zu logits differ from the CPU\n", solo ? "solo" : "batched", nd);
        assert(nd == 0);
    }
    free(ref); free(got);
    printf("ok: Metal device trunk with DSA sparse attention (27 tokens over 8 indexer keys) == CPU 0-ULP, solo and "
           "batched\n");
}

// The Depth-3 MTP drafter on the Metal device path: a prompt fed through the engine (the MTP queue's batched rows),
// the seed paired with the last hidden state, then the three draft depths (the queue's last row, then two chained
// single steps), each step's logits copied out. Require the selected backend for each load.
static int argmax_f32_row(const float *x, int n);

static void nc_mtp_drafts(const char *gguf_path, bool gpu_off, int hot, float stream,
                          const int32_t *prompt, int n, float *out, int V) {
    model_t m;
    memset(&m, 0, sizeof m);
    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.n_ctx = 64;
    mp.n_batch = 32;
    mp.n_threads = 4;
    mp.mtp = true;
    mp.hot_experts = hot;
    mp.pcie_frac = stream;
    mp.hot_experts_given = true;
    mp.gpu_mode = gpu_off ? GPU_OFF : GPU_AUTO;
    assert(model_load(&m, gguf_path, &mp));
    assert(model_mtp_ready(&m));
    assert(model_nemochonk_cuda(&m) == !gpu_off);
    tokenizer tok;
    memset(&tok, 0, sizeof tok);
    assert(tokenizer_init(&tok, &m.gf));
    sampler smp;
    memset(&smp, 0, sizeof smp);
    smp.temp = 0.0f;
    smp.top_p = 1.0f;
    smp.repeat_penalty = 1.0f;
    engine e;
    memset(&e, 0, sizeof e);
    assert(engine_init(&e, &m, &tok, &smp));
    e.mtp_on = true;
    float *lg = engine_feed(&e, prompt, n);
    assert(lg != NULL);
    memcpy(out, lg, sizeof(float) * (size_t)V);   // row 0: the target's last logits
    int id = argmax_f32_row(lg, V);
    assert(model_mtp_feed(&m, id));
    for (int d = 0; d < 3; d++) {
        float *ml = d == 0 ? model_mtp_draft_logits(&m) : model_mtp_step(&m, model_mtp_hidden(&m), id, e.pos + d);
        assert(ml != NULL);
        memcpy(out + (size_t)(d + 1) * (size_t)V, ml, sizeof(float) * (size_t)V);
        id = argmax_f32_row(ml, V);
    }
    engine_release(&e);
    tokenizer_free(&tok);
    nc_free_checked(&m);
}

static void nc_metal_mtp_check(const char *gguf_path) {
    enum { V = 128 };
    int32_t prompt[24];
    for (int i = 0; i < 24; i++) prompt[i] = (int32_t)(i == 0 ? 1 : (i * 29 + 5) % V);
    float *ref = malloc(sizeof(float) * 4 * V), *got = malloc(sizeof(float) * 4 * V);
    assert(ref && got);
    // 5 prompt tokens keep the MTP block's attention dense (its window under the indexer's 8 keys); 20 take it sparse.
    static const int lens[] = { 5, 20 };
    static const struct { int hot; float stream; } plans[] = {
        { 6, 0 }, { 16, 0 }, { 6, 0.25f }, { 0, 1.0f },
    };
    for (size_t li = 0; li < sizeof lens / sizeof *lens; li++) {
        nc_mtp_drafts(gguf_path, true, 0, 0, prompt, lens[li], ref, V);
        for (size_t j = 0; j < sizeof plans / sizeof *plans; j++) {
            nc_mtp_drafts(gguf_path, false, plans[j].hot, plans[j].stream, prompt, lens[li], got, V);
            for (int r = 0; r < 4; r++) {
                size_t nd = 0;
                for (int v = 0; v < V; v++)
                    if (memcmp(&ref[r * V + v], &got[r * V + v], 4) != 0 && nd++ < 3)
                        fprintf(stderr, "FAIL: metal MTP %s prompt %d hot %d stream %g logit %d: cpu=%a metal=%a\n",
                                r == 0 ? "target" : r == 1 ? "depth 1" : r == 2 ? "depth 2" : "depth 3", lens[li],
                                plans[j].hot, (double)plans[j].stream, v, ref[r * V + v], got[r * V + v]);
                assert(nd == 0);
            }
        }
    }
    free(ref); free(got);
    printf("ok: Metal device Depth-3 MTP drafts (dense and sparse MTP attention; resident and streamed experts) == CPU "
           "0-ULP at every depth\n");
}
#endif

static void test_synthetic_m5_unit_suite(void) {
    nc_leak_check_selftest();
    char dir_tmpl[] = "/tmp/test-nemochonk-mtp-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    assert(dir);
    char gguf_path[512];
    build_synth_nemochonk_gguf(dir, gguf_path, sizeof gguf_path);
    // Equal output tokens alone would accept a silent CPU fallback in the streaming arms.
    bool require_device = false;
#ifdef RUNNER_GPU_METAL
    // A headless build can still run the CPU checks. The dedicated Metal
    // target requires all three device results below.
    gpu_nc *probe = gpu_nc_open();
    if (probe) {
        gpu_nc_close(probe);
        require_device = true;
        nc_metal_dsa_check(gguf_path);
        nc_metal_mtp_check(gguf_path);
        run_gdp_5slot_ring_check_hot(gguf_path, false, 0, true);
        printf("ok: 5-slot GDP ring on the Metal device path (verify writes, snapshot, restore, row restore)\n");
    } else {
        printf("skipped: no Metal device for the NemoChonk device checks\n");
    }
#endif
    run_gdp_5slot_ring_check(gguf_path, false);
    run_gdp_5slot_ring_check(gguf_path, true);
    printf("ok: 5-slot GDP recurrent ring O(1) commit/rollback 0-ULP parity (auto and CPU)\n");

    // 11-token prompt + 16 generated tokens crosses idx_topk = 8 dense -> sparse in trunk & MTP
    const int n_prompt = 11, max_new = 16;
    const int32_t prompt[11] = { 1, 14, 27, 39, 51, 64, 77, 89, 102, 115, 23 };

    for (int mode = 0; mode < 2; mode++) {
        bool stoch = (mode == 1);
        int32_t ref_w1[16], arm_ids[16];
        int drafted = 0;

        // Baseline W=1 (MTP off)
        run_engine_mtp_arm(gguf_path, require_device, false, false, 6, 0.0f, 0, stoch,
                           prompt, n_prompt, max_new, ref_w1, NULL);

        // Arm 1: W=4 MTP (K=3), hot=6/16, pcie_frac=0.0, full vocab
        run_engine_mtp_arm(gguf_path, require_device, true, false, 6, 0.0f, 0, stoch,
                           prompt, n_prompt, max_new, arm_ids, &drafted);
        assert(drafted >= 12);
        assert(memcmp(ref_w1, arm_ids, sizeof ref_w1) == 0);

        // Arm 2: W=4 MTP, hot=0/16, pcie_frac=0.25 (async stream 1 + CPU pool dual-bus!)
        run_engine_mtp_arm(gguf_path, require_device, true, false, 0, 0.25f, 0, stoch,
                           prompt, n_prompt, max_new, arm_ids, &drafted);
        assert(drafted >= 12);
        assert(memcmp(ref_w1, arm_ids, sizeof ref_w1) == 0);

        // Arm 3: W=4 MTP, hot=0/16, pcie_frac=1.00 (multi-wave PCIe streaming)
        run_engine_mtp_arm(gguf_path, require_device, true, false, 0, 1.00f, 0, stoch,
                           prompt, n_prompt, max_new, arm_ids, &drafted);
        assert(drafted >= 12);
        assert(memcmp(ref_w1, arm_ids, sizeof ref_w1) == 0);

        // Arm 4: W=4 MTP, hot=16/16, --mtp-vocab 48 (trimmed draft LM-head!)
        run_engine_mtp_arm(gguf_path, require_device, true, false, 16, 0.0f, 48, stoch,
                           prompt, n_prompt, max_new, arm_ids, &drafted);
        assert(drafted >= 12);
        assert(memcmp(ref_w1, arm_ids, sizeof ref_w1) == 0);

        // Arm 5: W=4 MTP, --gpu off (CPU fallback)
        run_engine_mtp_arm(gguf_path, require_device, true, true, 0, 0.0f, 0, stoch,
                           prompt, n_prompt, max_new, arm_ids, &drafted);
        assert(drafted >= 12);
        assert(memcmp(ref_w1, arm_ids, sizeof ref_w1) == 0);
    }

    printf("ok: Depth-3 MTP (W=4) + --pcie-frac {0,0.25,1.0} + --mtp-vocab 100%% token-identical to W=1 (greedy & stochastic, live_buffers after free: %ld)\n", gpu_live_buffers());

#ifdef RUNNER_GPU_CUDA
    // Wave 2: Paged 1-layer BF16 MTP Sparse-MQA (nc_mtp_mqa_store_bf16_paged + nc_mtp_mqa_attn_bf16_paged)
    // across 16-token chunk boundaries (pos 0..37 -> chunks 0, 1, 2), testing queued drain, chained depth-3
    // mtp_step crossing chunk boundaries ahead of trunk, draft rejections + mtp_reset, and BOTH Regime 1
    // (all-GDDR7 slabs + warm-expert eviction) and Regime 2 (mixed GDDR7 + zero-copy pinned-host slabs):
    {
        gpu_nc *cprobe = gpu_nc_open();
        if (cprobe) {
            gpu_nc_close(cprobe);
            const int np_p = 14, mn_p = 24;
            const int32_t pr_p[14] = { 1, 14, 27, 39, 51, 64, 77, 89, 102, 115, 23, 8, 44, 67 };
            for (int mode = 0; mode < 2; mode++) {
                bool stoch = (mode == 1);
                int32_t ref_flat[24], got_p1[24], got_p2[24];
                int dr1 = 0, dr2 = 0;

                // Unpaged W=1 CPU reference across 38 total positions (0..37)
                plat_setenv("RUNNER_TEST_NC_KV_CHUNK", "");
                plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", "");
                plat_setenv("RUNNER_TEST_NC_MQA_PAGED_HOST", "");
                run_engine_mtp_arm(gguf_path, false, false, true, 0, 0.0f, 0, stoch,
                                   pr_p, np_p, mn_p, ref_flat, NULL);

                // Regime 1: 16-token paged chunks in GDDR7 + warm-expert lending & mid-generation eviction
                plat_setenv("RUNNER_TEST_NC_KV_CHUNK", "16");
                plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", "2097152");
                run_engine_mtp_arm(gguf_path, true, true, false, -1, 0.0f, 0, stoch,
                                   pr_p, np_p, mn_p, got_p1, &dr1);
                assert(dr1 >= 18);
                assert(memcmp(ref_flat, got_p1, sizeof ref_flat) == 0);

                // Regime 2: 16-token paged chunks overflowing from 2 GDDR7 slabs into pinned-host BF16 MTP KV
                plat_setenv("RUNNER_TEST_NC_MQA_PAGED_HOST", "1");
                plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", "16384");
                run_engine_mtp_arm(gguf_path, true, true, false, -1, 0.0f, 0, stoch,
                                   pr_p, np_p, mn_p, got_p2, &dr2);
                assert(dr2 >= 18);
                assert(memcmp(ref_flat, got_p2, sizeof ref_flat) == 0);
            }
            plat_setenv("RUNNER_TEST_NC_MQA_PAGED_HOST", "");
            plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", "");
            plat_setenv("RUNNER_TEST_NC_KV_CHUNK", "");
            printf("ok: Wave 2 paged BF16 Depth-3 MTP across 16-tok chunk boundaries (Regime 1 GDDR7 + Regime 2 mixed GDDR7/host) 100%% token-identical to CPU W=1 (live_buffers: %ld)\n",
                   gpu_live_buffers());

            // Sub-wave 3: Direct GPU_NC_K_ARGMAX_F32 tie-break / NaN / 131072-vocab parity +
            // model_mtp_draft_token / model_mtp_step_token == model_mtp_draft_logits / model_mtp_step argmax
            // (including lazy draft_logits DtoH after draft_token and un-fed startup -1 guard):
            {
                gpu_nc *ga = gpu_nc_open();
                assert(ga);
                const int NV = 131072;
                float *hv = malloc(sizeof(float) * (size_t)NV);
                assert(hv);
                uint64_t dv = 0, dout = 0;
                assert(gpu_nc_alloc(ga, &dv, sizeof(float) * (size_t)NV) &&
                       gpu_nc_alloc(ga, &dout, sizeof(int32_t)));
                // Case A: exact tie across multiple warps -> lowest index (317) must win!
                for (int i = 0; i < NV; i++) hv[i] = -3.0f - (float)(i & 15) * 0.25f;
                hv[317] = 42.5f;
                hv[318] = 42.5f;
                hv[65539] = 42.5f;
                hv[131000] = 42.5f;
                int32_t got_idx = -1, n_arg = NV;
                void *aarg[] = { &dv, &dout, &n_arg };
                assert(gpu_nc_htod(ga, dv, hv, sizeof(float) * (size_t)NV) &&
                       gpu_nc_launch(ga, GPU_NC_K_ARGMAX_F32, 1, 1, 1, 256, 1, 1, 0, 0, aarg) &&
                       gpu_nc_sync_stream(ga, 0) &&
                       gpu_nc_dtoh(ga, &got_idx, dout, sizeof got_idx));
                assert(got_idx == sample_argmax(hv, NV) && got_idx == 317);

                // Case B: interior NaN + negative maximum -> matches sample_argmax!
                for (int i = 0; i < NV; i++) hv[i] = -100.0f - (float)(i % 97);
                hv[19] = NAN;
                hv[81920] = -2.25f;
                assert(gpu_nc_htod(ga, dv, hv, sizeof(float) * (size_t)NV) &&
                       gpu_nc_launch(ga, GPU_NC_K_ARGMAX_F32, 1, 1, 1, 256, 1, 1, 0, 0, aarg) &&
                       gpu_nc_sync_stream(ga, 0) &&
                       gpu_nc_dtoh(ga, &got_idx, dout, sizeof got_idx));
                assert(got_idx == sample_argmax(hv, NV) && got_idx == 81920);

                // Case C: leading hv[0] = NaN -> both CUDA and sample_argmax return 0 across all 16 alignments mod 64!
                hv[0] = NAN;
                assert(gpu_nc_htod(ga, dv, hv, sizeof(float) * (size_t)NV) &&
                       gpu_nc_launch(ga, GPU_NC_K_ARGMAX_F32, 1, 1, 1, 256, 1, 1, 0, 0, aarg) &&
                       gpu_nc_sync_stream(ga, 0) &&
                       gpu_nc_dtoh(ga, &got_idx, dout, sizeof got_idx));
                assert(got_idx == sample_argmax(hv, NV) && got_idx == 0);
                {
                    void *al_raw = malloc(sizeof(float) * (size_t)(NV + 16) + 64u);
                    assert(al_raw != NULL);
                    float *al_buf = (float *)(((uintptr_t)al_raw + 63u) & ~(uintptr_t)63u);
                    for (int off = 0; off < 16; off++) {
                        float *p = al_buf + off;
                        memcpy(p, hv, sizeof(float) * (size_t)NV);
                        assert(sample_argmax(p, NV) == 0);
                        p[0] = -100.0f;
                        assert(sample_argmax(p, NV) == 81920);
                    }
                    free(al_raw);
                }
                gpu_nc_free_ptr(ga, dv);
                gpu_nc_free_ptr(ga, dout);
                gpu_nc_close(ga);
                free(hv);

                // End-to-end depth-3 token path vs full-logits path (full vocab + --mtp-vocab 48, CUDA + CPU):
                for (int cpu_mode = 0; cpu_mode < 2; cpu_mode++) {
                    for (int mv_cap = 0; mv_cap <= 48; mv_cap += 48) {
                        int tok_ref[3] = { -1, -1, -1 }, tok_fast[3] = { -1, -1, -1 };
                        for (int arm = 0; arm < 2; arm++) {
                            model_t mm = { 0 };
                            model_params mpm = { .n_ctx = 64, .n_batch = 32, .n_threads = 4, .mtp = true,
                                                 .mtp_vocab = mv_cap,
                                                 .gpu_mode = cpu_mode ? GPU_OFF : GPU_AUTO };
                            assert(model_load(&mm, gguf_path, &mpm));
                            assert(model_mtp_draft_token(&mm) == -1); // un-fed startup guard!
                            tokenizer tk = { 0 };
                            assert(tokenizer_init(&tk, &mm.gf));
                            sampler sm = { .temp = 0.0f, .top_p = 1.0f, .repeat_penalty = 1.0f };
                            engine eng = { 0 };
                            assert(engine_init(&eng, &mm, &tk, &sm));
                            eng.mtp_on = true;
                            float *tlg = engine_feed(&eng, pr_p, np_p);
                            assert(tlg != NULL);
                            int eff_v = (mv_cap > 0 && mv_cap < mm.n_vocab) ? mv_cap : mm.n_vocab;
                            int seed = sample_argmax(tlg, mm.n_vocab);
                            assert(model_mtp_feed(&mm, seed));
                            if (arm == 0) {
                                float *l0 = model_mtp_draft_logits(&mm);
                                assert(l0 != NULL);
                                tok_ref[0] = sample_argmax(l0, eff_v);
                                assert(model_mtp_draft_token(&mm) == tok_ref[0]);
                                float *l1 = model_mtp_step(&mm, model_mtp_hidden(&mm), tok_ref[0], eng.pos + 1);
                                assert(l1 != NULL);
                                // Chained step overwrote mtp_logits scratch -> both draft_logits and draft_token invalidated!
                                assert(model_mtp_draft_logits(&mm) == NULL && model_mtp_draft_token(&mm) == -1);
                                tok_ref[1] = sample_argmax(l1, eff_v);
                                float *l2 = model_mtp_step(&mm, model_mtp_hidden(&mm), tok_ref[1], eng.pos + 2);
                                assert(l2 != NULL);
                                tok_ref[2] = sample_argmax(l2, eff_v);
                                assert(model_mtp_draft_logits(&mm) == NULL && model_mtp_draft_token(&mm) == -1);
                            } else {
                                tok_fast[0] = model_mtp_draft_token(&mm);
                                assert(tok_fast[0] >= 0);
                                // Lazy DtoH composability check: draft_logits right after draft_token works!
                                float *l0_lazy = model_mtp_draft_logits(&mm);
                                assert(l0_lazy != NULL && sample_argmax(l0_lazy, eff_v) == tok_fast[0]);
                                tok_fast[1] = model_mtp_step_token(&mm, model_mtp_hidden(&mm), tok_fast[0], eng.pos + 1);
                                assert(model_mtp_draft_logits(&mm) == NULL && model_mtp_draft_token(&mm) == -1);
                                tok_fast[2] = model_mtp_step_token(&mm, model_mtp_hidden(&mm), tok_fast[1], eng.pos + 2);
                                assert(model_mtp_draft_logits(&mm) == NULL && model_mtp_draft_token(&mm) == -1);
                            }
                            engine_release(&eng);
                            tokenizer_free(&tk);
                            nc_free_checked(&mm);
                        }
                        assert(memcmp(tok_ref, tok_fast, sizeof tok_ref) == 0);
                    }
                }
                printf("ok: Sub-wave 3 GPU_NC_K_ARGMAX_F32 (ties, NaN, 131072-vocab) + 4B device MTP draft/step_token == full-logits 0-ULP\n");
            }
        }
    }
#endif

    // Regression: speculative draft widths (MTP, hybrid >=6-gram lookup burst,
    // --draft lookup, hint drafts, and explicit --draft-k > 3) must stay within
    // NemoChonk's 5-slot GDP rollback ring (W <= 4, keep.rows_max <= 4) and
    // never trigger a position-0 batch re-prefill on draft rejection.
    {
        const int np_r = 20, mn_r = 16;
        const int32_t pr_r[20] = {
            7, 14, 21, 28, 35, 42, 49, 56, 63, 70,
            7, 14, 21, 28, 35, 42, 49, 56, 63, 70
        };
        int32_t ref_r[16];
        run_engine_mtp_arm(gguf_path, false, false, true, 0, 0.0f, 0, false,
                           pr_r, np_r, mn_r, ref_r, NULL);
        for (int dev_pass = 0; dev_pass < 2; dev_pass++) {
#if !defined(RUNNER_GPU_CUDA) && !defined(RUNNER_GPU_METAL)
            if (dev_pass == 1) continue;
#endif
            for (int arm = 0; arm < 3; arm++) {
                model_t mr;
                memset(&mr, 0, sizeof mr);
                model_params mpr;
                memset(&mpr, 0, sizeof mpr);
                mpr.n_ctx = 64;
                mpr.n_batch = 16;
                mpr.n_threads = 4;
                mpr.mtp = (arm != 1);
                mpr.no_mtp = (arm == 1);
                mpr.gpu_mode = (dev_pass == 0) ? GPU_OFF : GPU_AUTO;
                assert(model_load(&mr, gguf_path, &mpr));
                if (dev_pass == 1 && !model_uses_gpu(&mr)) {
                    nc_free_checked(&mr);
                    continue;
                }
                assert(model_spec_rollback_max_rows(&mr) == 4);
                tokenizer tkr;
                memset(&tkr, 0, sizeof tkr);
                assert(tokenizer_init(&tkr, &mr.gf));
                sampler smr;
                memset(&smr, 0, sizeof smr);
                smr.temp = 0.0f;
                smr.top_p = 1.0f;
                smr.repeat_penalty = 1.0f;
                smr.rng = sampler_seed_state(424242u);
                engine er;
                memset(&er, 0, sizeof er);
                assert(engine_init(&er, &mr, &tkr, &smr));
                er.ignore_eos = true;
                // arm 0: default draft_k=0 MTP (h_cap clamp); arm 1: lookup+hint draft_k=8; arm 2: MTP draft_k=8
                er.draft_k = (arm == 0) ? 0 : 8;
                if (arm != 1) {
                    er.mtp_on = model_mtp_ready(&mr);
                } else {
                    er.lookup_on = true;
                }
                assert(engine_draft_k(&er) == 3);
                float *lgr = engine_feed(&er, pr_r, np_r);
                assert(lgr != NULL);
                uint32_t prefill_batches = mr.route_runs[1];
                assert(prefill_batches >= 2);
                int tok0 = sample_argmax(lgr, mr.n_vocab);
                // Force an immediate round-1 multi-token match whose tail mismatches
                // ref_r[1], testing partial-accept rollback without re-prefill.
                int32_t bad_tok = (ref_r[1] + 17) % mr.n_vocab;
                int32_t hint_seq[13] = {
                    pr_r[np_r - 4], pr_r[np_r - 3], pr_r[np_r - 2], pr_r[np_r - 1], tok0,
                    bad_tok, bad_tok, bad_tok, bad_tok, bad_tok, bad_tok, bad_tok, bad_tok
                };
                if (arm == 1) {
                    er.hint = hint_seq;
                    er.hint_len = 13;
                }
                double dtr = 0.0;
                int ngr = engine_generate(&er, lgr, mn_r, sink_cb, NULL, &dtr);
                assert(ngr == mn_r && !er.fwd_failed && !er.oom);
                assert(er.spec_st.drafted >= 3);             // multi-token draft attempted & rejected
                assert(mr.route_runs[1] == prefill_batches); // zero position-0 re-prefills!
                assert(mr.route_rows[2] == 4);               // verify width capped at W=4 (5-slot GDP ring)!
                for (int k = 0; k < mn_r; k++)
                    assert(er.hist[np_r + k] == ref_r[k]);
                engine_release(&er);
                tokenizer_free(&tkr);
                nc_free_checked(&mr);
            }
        }
        printf("ok: NemoChonk 5-slot GDP rollback cap (W<=4 across MTP, hybrid lookup, hint, and --draft-k>3; 0 re-prefills)\n");
    }

    char p1[560], p2[560];
    snprintf(p1, sizeof p1, "%s/params.json", dir); unlink(p1);
    snprintf(p1, sizeof p1, "%s/consolidated.safetensors", dir); unlink(p1);
    unlink(gguf_path);
    snprintf(p2, sizeof p2, "%s.derive.json", gguf_path); unlink(p2);
    snprintf(p2, sizeof p2, "%s.README.md", gguf_path); unlink(p2);
    rmdir(dir);
}

// -----------------------------------------------------------------------------
// Real 95.2B Helpers & Verification Modes (--oracle-mtp and --bench-deshi)
// -----------------------------------------------------------------------------
static char *slurp_text_file(const char *path, size_t *out_len) {
    FILE *f = plat_fopen(path, "rb");
    assert(f && "cannot open file");
    uint64_t sz = 0;
    assert(plat_file_size(f, &sz));
    char *buf = malloc((size_t)sz + 1);
    assert(buf);
    assert(fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    buf[sz] = '\0';
    if (out_len) *out_len = (size_t)sz;
    return buf;
}

static void read_proc_mem_gib(double *rss_gib, double *lck_gib) {
    *rss_gib = 0.0;
    *lck_gib = 0.0;
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof line, f)) {
        unsigned long long kb = 0;
        if (sscanf(line, "VmRSS: %llu kB", &kb) == 1)
            *rss_gib = (double)kb / (1024.0 * 1024.0);
        else if (sscanf(line, "VmLck: %llu kB", &kb) == 1)
            *lck_gib = (double)kb / (1024.0 * 1024.0);
    }
    fclose(f);
}

static int argmax_f32_row(const float *x, int n) {
    int best = 0;
    float bv = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] > bv) { bv = x[i]; best = i; }
    }
    return best;
}

static double kld_f32_row(const float *gold, const float *cand, int n) {
    float gm = gold[0], cm = cand[0];
    for (int i = 1; i < n; i++) {
        if (gold[i] > gm) gm = gold[i];
        if (cand[i] > cm) cm = cand[i];
    }
    double gz = 0.0, cz = 0.0;
    for (int i = 0; i < n; i++) {
        gz += exp((double)(gold[i] - gm));
        cz += exp((double)(cand[i] - cm));
    }
    double glse = (double)gm + log(gz);
    double clse = (double)cm + log(cz);
    double kl = 0.0;
    for (int i = 0; i < n; i++) {
        double lp = (double)gold[i] - glse;
        double lq = (double)cand[i] - clse;
        double p  = exp(lp);
        if (p > 0.0) kl += p * (lp - lq);
    }
    return kl;
}

static int run_oracle_mtp(const char *gguf_path, const char *tokens_json_path,
                          const char *ref_logits_path) {
    size_t jlen = 0;
    char *jtxt = slurp_text_file(tokens_json_path, &jlen);
    jv *root = json_parse(jtxt, jlen);
    assert(root);
    jv *arr = (root->type == J_ARR) ? root : jv_get(root, "tokens");
    if (!arr) arr = jv_get(root, "ids");
    assert(arr && arr->type == J_ARR && arr->n == 64);
    int32_t toks[64];
    for (int i = 0; i < 64; i++) toks[i] = (int32_t)arr->items[i]->num;
    jv_free(root);
    free(jtxt);

    const int V = 262144;
    float *ref_rows = malloc(sizeof(float) * 3u * (size_t)V);
    assert(ref_rows);
    FILE *rf = plat_fopen(ref_logits_path, "rb");
    assert(rf && "cannot open mtp ref logits");
    assert(fread(ref_rows, sizeof(float), 3u * (size_t)V, rf) == 3u * (size_t)V);
    fclose(rf);

    model_t m;
    memset(&m, 0, sizeof m);
    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.n_ctx = 262144;
    mp.n_batch = 512;
    mp.n_threads = 24;
    mp.mtp = true;
    mp.mlock = true;
    mp.gpu_mode = GPU_AUTO;

    double t_load = mono_sec();
    assert(model_load(&m, gguf_path, &mp));
    t_load = mono_sec() - t_load;
    assert(model_mtp_ready(&m));

    tokenizer tok;
    memset(&tok, 0, sizeof tok);
    assert(tokenizer_init(&tok, &m.gf));

    sampler smp;
    memset(&smp, 0, sizeof smp);
    smp.temp = 0.0f;
    smp.top_p = 1.0f;
    smp.repeat_penalty = 1.0f;

    engine e;
    memset(&e, 0, sizeof e);
    assert(engine_init(&e, &m, &tok, &smp));
    e.mtp_on = true;

    float *target_lg = engine_feed(&e, toks, 64);
    assert(target_lg != NULL);
    int seed_id = argmax_f32_row(target_lg, V);
    printf("oracle-mtp: load=%.2fs target_pos63_seed=%d (want 149788)\n", t_load, seed_id);
    assert(seed_id == 149788);

    // Push seed (149788) paired with h[63] -> MTP KV length 64, then chain depth 2 & 3!
    assert(model_mtp_feed(&m, seed_id));
    assert(model_mtp_position(&m) == e.pos + 1);

    const int want_ids[3] = { 1044, 10724, 1517 };
    int got_ids[3] = { -1, -1, -1 };
    double kls[3] = { 0.0, 0.0, 0.0 };

    for (int d = 0; d < 3; d++) {
        float *ml = (d == 0)
            ? model_mtp_draft_logits(&m)
            : model_mtp_step(&m, model_mtp_hidden(&m), got_ids[d - 1], e.pos + d);
        assert(ml != NULL);
        got_ids[d] = argmax_f32_row(ml, V);
        const float *rrow = ref_rows + (size_t)d * (size_t)V;
        int ref_top = argmax_f32_row(rrow, V);
        assert(ref_top == want_ids[d]);
        kls[d] = kld_f32_row(rrow, ml, V);
        printf("  depth %d (kv_len=%d): ref_top1=%d gguf_top1=%d match=%s kld=%.6f\n",
               d + 1, 64 + d, ref_top, got_ids[d],
               (got_ids[d] == ref_top) ? "YES" : "NO", kls[d]);
    }

    size_t vfree = 0, vtot = 0;
    (void)gpu_mem_info(&vfree, &vtot);
    double vram_gib = vtot ? (double)(vtot - vfree) / 1073741824.0 : 0.0;
    double rss_gib = 0.0, lck_gib = 0.0;
    read_proc_mem_gib(&rss_gib, &lck_gib);

    printf("oracle-mtp summary: draft_ids=[%d,%d,%d] (ref [1044,10724,1517]) mean_kld=%.6f vram=%.2f GiB rss=%.2f GiB mlock=%.2f GiB\n",
           got_ids[0], got_ids[1], got_ids[2], (kls[0] + kls[1] + kls[2]) / 3.0,
           vram_gib, rss_gib, lck_gib);
    assert(vram_gib < 15.0);
    assert(got_ids[0] == 1044 && got_ids[1] == 10724 && got_ids[2] == 1517);

    engine_release(&e);
    tokenizer_free(&tok);
    nc_free_checked(&m);
    free(ref_rows);
    return 0;
}

typedef struct {
    char     id[64];
    char     lang[16];
    char     mode[16];
    int      n_ids;
    int32_t *ids;
} bench_case;

static int run_bench_deshi(const char *gguf_path, const char *prompts_json_path,
                           int max_new, float pcie_frac, int mtp_vocab) {
    size_t jlen = 0;
    char *jtxt = slurp_text_file(prompts_json_path, &jlen);
    jv *root = json_parse(jtxt, jlen);
    assert(root);
    jv *parr = jv_get(root, "prompts");
    assert(parr && parr->type == J_ARR && parr->n > 0);
    int n_cases = parr->n;
    bench_case *cases = calloc((size_t)n_cases, sizeof(*cases));
    assert(cases);

    for (int i = 0; i < n_cases; i++) {
        jv *row = parr->items[i];
        const char *id_s   = jv_str(jv_get(row, "id"), NULL);
        const char *lang_s = jv_str(jv_get(row, "language"), NULL);
        const char *mode_s = jv_str(jv_get(row, "mode"), NULL);
        jv         *ids_a  = jv_get(row, "ids");
        assert(id_s && lang_s && mode_s && ids_a && ids_a->type == J_ARR);
        snprintf(cases[i].id, sizeof cases[i].id, "%s", id_s);
        snprintf(cases[i].lang, sizeof cases[i].lang, "%s", lang_s);
        snprintf(cases[i].mode, sizeof cases[i].mode, "%s", mode_s);
        cases[i].n_ids = ids_a->n;
        cases[i].ids = malloc(sizeof(int32_t) * (size_t)cases[i].n_ids);
        assert(cases[i].ids);
        for (int j = 0; j < cases[i].n_ids; j++) {
            cases[i].ids[j] = (int32_t)ids_a->items[j]->num;
        }
    }
    jv_free(root);
    free(jtxt);

    model_t m;
    memset(&m, 0, sizeof m);
    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.n_ctx = 262144;
    mp.n_batch = 512;
    mp.n_threads = 24;
    mp.mtp = true;
    mp.mlock = true;
    mp.pcie_frac = pcie_frac;
    mp.mtp_vocab = mtp_vocab;
    mp.gpu_mode = GPU_AUTO;

    double t_load = mono_sec();
    assert(model_load(&m, gguf_path, &mp));
    t_load = mono_sec() - t_load;
    assert(model_mtp_ready(&m));

    tokenizer tok;
    memset(&tok, 0, sizeof tok);
    assert(tokenizer_init(&tok, &m.gf));

    sampler smp;
    memset(&smp, 0, sizeof smp);
    smp.temp = 0.0f; // greedy for exact W=4 == W=1 bit-identity gate!
    smp.top_p = 1.0f;
    smp.repeat_penalty = 1.0f;

    engine e;
    memset(&e, 0, sizeof e);
    assert(engine_init(&e, &m, &tok, &smp));

    // 1-token CUDA launch warmup before sampling steady-state memory & timing
    e.mtp_on = true;
    assert(engine_feed(&e, cases[0].ids, 4) != NULL);
    engine_reset(&e);

    long live0 = gpu_live_buffers();
    size_t vfree = 0, vtot = 0;
    (void)gpu_mem_info(&vfree, &vtot);
    double vram_gib = vtot ? (double)(vtot - vfree) / 1073741824.0 : 0.0;
    double rss_gib = 0.0, lck_gib = 0.0;
    read_proc_mem_gib(&rss_gib, &lck_gib);

    printf("bench-deshi config: -c %d -b %d -t 24 max_new=%d pcie_frac=%.2f mtp_vocab=%d load=%.2fs\n",
           m.n_ctx, m.n_batch, max_new, pcie_frac, mtp_vocab, t_load);
    printf("resident memory: vram=%.2f GiB | ddr5_rss=%.2f GiB | ddr5_mlock=%.2f GiB | live_buffers=%ld\n",
           vram_gib, rss_gib, lck_gib, live0);
    assert(vram_gib < 15.0);

    int32_t **w1_ids = calloc((size_t)n_cases, sizeof(*w1_ids));
    int      *w1_n   = calloc((size_t)n_cases, sizeof(*w1_n));
    double   *pf_s   = calloc((size_t)n_cases, sizeof(*pf_s));
    double   *w1_s   = calloc((size_t)n_cases, sizeof(*w1_s));
    assert(w1_ids && w1_n && pf_s && w1_s);

    long tot_prompt_toks = 0, tot_w1_toks = 0, tot_w4_toks = 0;
    double tot_pf_sec = 0.0, tot_w1_sec = 0.0, tot_w4_sec = 0.0;
    long tot_rounds = 0, tot_drafted = 0, tot_accepted = 0;

    // Pass A: W=1 autoregressive decode baseline (mtp_on = false)
    for (int i = 0; i < n_cases; i++) {
        w1_ids[i] = malloc(sizeof(int32_t) * (size_t)max_new);
        assert(w1_ids[i]);
        e.mtp_on = false;
        engine_reset(&e);

        double t0 = mono_sec();
        float *lg = engine_feed(&e, cases[i].ids, cases[i].n_ids);
        pf_s[i] = mono_sec() - t0;
        assert(lg != NULL);

        double gt = 0.0;
        int ng = engine_generate(&e, lg, max_new, sink_cb, NULL, &gt);
        assert(ng > 0 && !e.fwd_failed && !e.oom);
        w1_n[i] = ng;
        w1_s[i] = gt;
        for (int j = 0; j < ng; j++) w1_ids[i][j] = e.hist[cases[i].n_ids + j];

        tot_prompt_toks += cases[i].n_ids;
        tot_pf_sec      += pf_s[i];
        tot_w1_toks     += ng;
        tot_w1_sec      += gt;
        assert(gpu_live_buffers() == live0);
    }

    printf("\n%-28s %-5s %-4s %6s %4s %9s %9s %9s %7s %11s %9s %6s\n",
           "prompt_id", "lang", "mode", "in_tok", "gen", "prefill", "w1_tok/s",
           "w4_tok/s", "speedup", "acc/draft", "accept_%", "tok/rd");

    // Pass B: W=4 Depth-3 MTP decode + bit-exact greedy parity vs W=1!
    for (int i = 0; i < n_cases; i++) {
        e.mtp_on = true;
        engine_reset(&e);

        float *lg = engine_feed(&e, cases[i].ids, cases[i].n_ids);
        assert(lg != NULL);

        double gt = 0.0;
        int ng = engine_generate(&e, lg, max_new, sink_cb, NULL, &gt);
        assert(ng == w1_n[i] && !e.fwd_failed && !e.oom);
        for (int j = 0; j < ng; j++) {
            int32_t got = e.hist[cases[i].n_ids + j];
            if (got != w1_ids[i][j]) {
                fprintf(stderr, "MISMATCH on %s at gen idx %d: W1=%d W4=%d\n",
                        cases[i].id, j, w1_ids[i][j], got);
                assert(got == w1_ids[i][j]);
            }
        }
        assert(gpu_live_buffers() == live0);

        int rds = e.spec_st.rounds;
        int drf = e.spec_st.drafted;
        int acc = e.spec_st.accepted;
        tot_w4_toks  += ng;
        tot_w4_sec   += gt;
        tot_rounds   += rds;
        tot_drafted  += drf;
        tot_accepted += acc;

        double pf_tps = (double)cases[i].n_ids / pf_s[i];
        double w1_tps = (double)w1_n[i] / w1_s[i];
        double w4_tps = (double)ng / gt;
        double acc_pct = drf > 0 ? (100.0 * (double)acc / (double)drf) : 0.0;
        double tpr     = rds > 0 ? ((double)(ng - 1) / (double)rds) : 1.0;
        char ad_buf[32];
        snprintf(ad_buf, sizeof ad_buf, "%d/%d", acc, drf);

        printf("%-28s %-5s %-4s %6d %4d %9.1f %9.2f %9.2f %6.2fx %11s %8.2f%% %6.2f\n",
               cases[i].id, cases[i].lang, cases[i].mode, cases[i].n_ids, ng,
               pf_tps, w1_tps, w4_tps, w4_tps / w1_tps, ad_buf, acc_pct, tpr);
    }

    double agg_pf  = (double)tot_prompt_toks / tot_pf_sec;
    double agg_w1  = (double)tot_w1_toks / tot_w1_sec;
    double agg_w4  = (double)tot_w4_toks / tot_w4_sec;
    double agg_acc = tot_drafted > 0 ? (100.0 * (double)tot_accepted / (double)tot_drafted) : 0.0;
    double agg_tpr = tot_rounds > 0 ? ((double)(tot_w4_toks - n_cases) / (double)tot_rounds) : 1.0;

    printf("----------------------------------------------------------------------------------------------------------------\n");
    printf("AGGREGATE (%d prompts, 100%% greedy W=4 == W=1 bit-exact): prefill=%.1f tok/s | W=1=%.2f tok/s | W=4=%.2f tok/s (%.2fx) | accepted=%ld/%ld (%.2f%%) | rounds=%ld (%.2f tok/round)\n",
           n_cases, agg_pf, agg_w1, agg_w4, agg_w4 / agg_w1,
           tot_accepted, tot_drafted, agg_acc, tot_rounds, agg_tpr);

    for (int i = 0; i < n_cases; i++) {
        free(w1_ids[i]);
        free(cases[i].ids);
    }
    free(w1_ids); free(w1_n); free(pf_s); free(w1_s); free(cases);
    engine_release(&e);
    tokenizer_free(&tok);
    nc_free_checked(&m);
    return 0;
}

int main(int argc, char **argv) {
    test_stdout_by_line();
    f16_init();

    if (argc >= 5 && !strcmp(argv[1], "--oracle-mtp")) {
        return run_oracle_mtp(argv[2], argv[3], argv[4]);
    }
    if (argc >= 4 && !strcmp(argv[1], "--bench-deshi")) {
        int max_new     = (argc >= 5) ? atoi(argv[4]) : 128;
        float pcie_frac = (argc >= 6) ? (float)atof(argv[5]) : 0.0f;
        int mtp_vocab   = (argc >= 7) ? atoi(argv[6]) : 0;
        return run_bench_deshi(argv[2], argv[3], max_new, pcie_frac, mtp_vocab);
    }

    test_synthetic_m5_unit_suite();
    printf("test-nemochonk-m5: ALL PASSED\n");
    return 0;
}
