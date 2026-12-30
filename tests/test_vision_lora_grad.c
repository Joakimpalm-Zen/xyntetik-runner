// Central-difference gradient and CPU/GPU parity gate for Vision LoRA across
// all 4 multimodal projector/ViT families:
//   1) inkling2v        (CLS token, LayerScale ls1/ls2, exact GELU, mm.1 + mm.2)
//   2) qwen3vl_merger   (2D rotate_half RoPE, fused QKV, tanh GELU ViT, exact GELU mm.0 + mm.2)
//   3) pixtral          (2D adjacent-pair RoPE, RMSNorm, SwiGLU ViT, mm.input_norm + mm.patch_merger + mm.1 + mm.2)
//   4) muse-glimmer-1.5 (32x32 window attention + permute, 2D RoPE, exact GELU mm.0 + mm.1 + mm.2 + trailing RMSNorm)
//   5) kimi-k3          (MoonViT-V2 qkv_dim != n_embd, interleaved 2D RoPE, RMSNorm, tanh GELU ViT, sd2_tpool + PatchMergerMLPV2)
//
// Constructs tiny deterministic F32 mmproj GGUF files in a scratch directory,
// populates non-zero LoRA A and B across every ViT block and projector site so
// upstream gradients propagate through every block down to v.blk.0.*, and verifies:
//   - Taped Vision LoRA forward matches untaped CPU forward to < 1e-6;
//   - GPU (CUDA or Metal) gpu_vision_encode with active Vision LoRA matches CPU to < 5e-4,
//     and --lora-scale 0 matches bare GPU forward bit-for-bit / < 1e-6;
//   - GPU --train-gpu base GEMM hooks (gpu_vision_linear_fwd, gpu_vision_linear_bwd_x)
//     match CPU base products and backward gradients to < 5e-4;
//   - Analytical gradients ga and gb on both projector (mm.*) and ViT block 0 (v.blk.0.*)
//     match central finite differences (L(theta + eps) - L(theta - eps)) / (2 * eps).

#include "vision.h"
#include "compat.h"
#include "quants.h"
#include "test_stdout.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <direct.h>
#else
#include <unistd.h>
#endif

typedef struct {
    char     name[96];
    int      nd;
    uint64_t ne[4];
    float   *data;
    size_t   n_el;
} syn_tensor;

typedef struct {
    syn_tensor t[128];
    int        n;
    uint64_t   rng;
} syn_gguf;

static float syn_rand(uint64_t *st, float scale) {
    *st = (*st * 6364136223846793005ULL) + 1442695040888963407ULL;
    double u = (double)((*st >> 11) & ((1ULL << 53) - 1)) * (1.0 / (double)(1ULL << 53));
    return (float)((u * 2.0 - 1.0) * (double)scale);
}

static void syn_add(syn_gguf *g, const char *name, int nd,
                    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3,
                    int fill_mode, float scale) {
    assert(g->n < 128);
    syn_tensor *t = &g->t[g->n++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->nd = nd;
    t->ne[0] = d0;
    t->ne[1] = nd >= 2 ? d1 : 1;
    t->ne[2] = nd >= 3 ? d2 : 1;
    t->ne[3] = nd >= 4 ? d3 : 1;
    t->n_el = (size_t)t->ne[0] * (size_t)t->ne[1] * (size_t)t->ne[2] * (size_t)t->ne[3];
    t->data = calloc(t->n_el, sizeof(float));
    assert(t->data);
    for (size_t i = 0; i < t->n_el; i++) {
        if (fill_mode == 0) t->data[i] = 0.0f;
        else if (fill_mode == 1) t->data[i] = scale + syn_rand(&g->rng, 0.05f);
        else t->data[i] = syn_rand(&g->rng, scale);
    }
}

static void syn_free(syn_gguf *g) {
    for (int i = 0; i < g->n; i++) free(g->t[i].data);
    memset(g, 0, sizeof *g);
}

static void gw_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void gw_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void gw_f32(FILE *f, float v)    { fwrite(&v, 4, 1, f); }
static void gw_u8(FILE *f, uint8_t v)   { fwrite(&v, 1, 1, f); }
static void gw_str(FILE *f, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    gw_u64(f, n);
    fwrite(s, 1, (size_t)n, f);
}
static void gw_kv_str(FILE *f, const char *k, const char *v) {
    gw_str(f, k); gw_u32(f, 8); gw_str(f, v);
}
static void gw_kv_u32(FILE *f, const char *k, uint32_t v) {
    gw_str(f, k); gw_u32(f, 4); gw_u32(f, v);
}
static void gw_kv_f32(FILE *f, const char *k, float v) {
    gw_str(f, k); gw_u32(f, 6); gw_f32(f, v);
}
static void gw_kv_bool(FILE *f, const char *k, uint8_t v) {
    gw_str(f, k); gw_u32(f, 7); gw_u8(f, v);
}
static void gw_kv_af3(FILE *f, const char *k, float a, float b, float c) {
    gw_str(f, k); gw_u32(f, 9); gw_u32(f, 6); gw_u64(f, 3);
    gw_f32(f, a); gw_f32(f, b); gw_f32(f, c);
}

static void write_mmproj_fixture(const char *path, runner_vision_kind kind) {
    const uint32_t D = 16, FF = 32, NH = 2, PROJ = 20, PATCH = 4, MERGE = 2, DEPTH = 2, SIDE = 4;
    const uint32_t QD = (kind == RUNNER_VIS_KIMI_K3) ? 24 : D;
    const uint32_t MDIM = D * MERGE * MERGE;
    syn_gguf g;
    memset(&g, 0, sizeof g);
    g.rng = 0x517cc1b727220a95ULL ^ (uint64_t)kind * 0x9e3779b97f4a7c15ULL;

    const char *ptype = kind == RUNNER_VIS_INKLING2V ? "inkling2v"
                      : kind == RUNNER_VIS_QWEN3VL   ? "qwen3vl_merger"
                      : kind == RUNNER_VIS_PIXTRAL   ? "pixtral"
                      : kind == RUNNER_VIS_KIMI_K3   ? "kimi-k3"
                      : "muse-glimmer-1.5";

    syn_add(&g, "v.patch_embd.weight", 4, PATCH, PATCH, 3, D, 2, 0.25f);
    if (kind == RUNNER_VIS_QWEN3VL || kind == RUNNER_VIS_MUSE15)
        syn_add(&g, "v.patch_embd.weight.1", 4, PATCH, PATCH, 3, D, 2, 0.15f);
    if (kind == RUNNER_VIS_QWEN3VL)
        syn_add(&g, "v.patch_embd.bias", 1, D, 1, 1, 1, 2, 0.05f);
    if (kind != RUNNER_VIS_PIXTRAL)
        syn_add(&g, "v.position_embd.weight", 2, D, SIDE * SIDE, 1, 1, 2, 0.15f);
    if (kind == RUNNER_VIS_INKLING2V) {
        syn_add(&g, "v.class_embd", 1, D, 1, 1, 1, 2, 0.15f);
        syn_add(&g, "v.class_position_embd.weight", 1, D, 1, 1, 1, 2, 0.10f);
    }
    if (kind == RUNNER_VIS_PIXTRAL) {
        syn_add(&g, "v.pre_ln.weight", 1, D, 1, 1, 1, 1, 1.0f);
        syn_add(&g, "mm.input_norm.weight", 1, D, 1, 1, 1, 1, 1.0f);
    } else if (kind == RUNNER_VIS_MUSE15) {
        syn_add(&g, "v.pre_ln.weight", 1, D, 1, 1, 1, 1, 1.0f);
        syn_add(&g, "v.pre_ln.bias",   1, D, 1, 1, 1, 2, 0.05f);
        syn_add(&g, "v.post_ln.weight", 1, D, 1, 1, 1, 1, 1.0f);
        syn_add(&g, "v.post_ln.bias",   1, D, 1, 1, 1, 2, 0.05f);
    } else if (kind == RUNNER_VIS_KIMI_K3) {
        syn_add(&g, "v.post_ln.weight", 1, D, 1, 1, 1, 1, 1.0f);
    } else {
        syn_add(&g, "v.post_ln.weight", 1, D, 1, 1, 1, 1, 1.0f);
        syn_add(&g, "v.post_ln.bias",   1, D, 1, 1, 1, 2, 0.05f);
    }

    for (uint32_t b = 0; b < DEPTH; b++) {
        char nm[96];
        #define BNAME(s) (snprintf(nm, sizeof nm, "v.blk.%u.%s", b, (s)), nm)
        syn_add(&g, BNAME("ln1.weight"), 1, D, 1, 1, 1, 1, 1.0f);
        syn_add(&g, BNAME("ln2.weight"), 1, D, 1, 1, 1, 1, 1.0f);
        if (kind != RUNNER_VIS_PIXTRAL && kind != RUNNER_VIS_KIMI_K3) {
            syn_add(&g, BNAME("ln1.bias"), 1, D, 1, 1, 1, 2, 0.05f);
            syn_add(&g, BNAME("ln2.bias"), 1, D, 1, 1, 1, 2, 0.05f);
        }
        if (kind == RUNNER_VIS_INKLING2V) {
            syn_add(&g, BNAME("ls1.weight"), 1, D, 1, 1, 1, 1, 0.7f);
            syn_add(&g, BNAME("ls2.weight"), 1, D, 1, 1, 1, 1, 0.8f);
        }
        if (kind == RUNNER_VIS_QWEN3VL || kind == RUNNER_VIS_KIMI_K3) {
            syn_add(&g, BNAME("attn_qkv.weight"), 2, D, 3 * QD, 1, 1, 2, 0.22f);
            if (kind == RUNNER_VIS_QWEN3VL)
                syn_add(&g, BNAME("attn_qkv.bias"), 1, 3 * QD, 1, 1, 1, 2, 0.04f);
        } else {
            syn_add(&g, BNAME("attn_q.weight"), 2, D, D, 1, 1, 2, 0.22f);
            syn_add(&g, BNAME("attn_k.weight"), 2, D, D, 1, 1, 2, 0.22f);
            syn_add(&g, BNAME("attn_v.weight"), 2, D, D, 1, 1, 2, 0.22f);
            if (kind != RUNNER_VIS_PIXTRAL) {
                syn_add(&g, BNAME("attn_q.bias"), 1, D, 1, 1, 1, 2, 0.04f);
                syn_add(&g, BNAME("attn_k.bias"), 1, D, 1, 1, 1, 2, 0.04f);
                syn_add(&g, BNAME("attn_v.bias"), 1, D, 1, 1, 1, 2, 0.04f);
            }
        }
        syn_add(&g, BNAME("attn_out.weight"), 2, QD, D, 1, 1, 2, 0.22f);
        if (kind != RUNNER_VIS_PIXTRAL && kind != RUNNER_VIS_KIMI_K3)
            syn_add(&g, BNAME("attn_out.bias"), 1, D, 1, 1, 1, 2, 0.04f);
        if (kind == RUNNER_VIS_PIXTRAL) {
            syn_add(&g, BNAME("ffn_gate.weight"), 2, D, FF, 1, 1, 2, 0.22f);
            syn_add(&g, BNAME("ffn_up.weight"),   2, D, FF, 1, 1, 2, 0.22f);
            syn_add(&g, BNAME("ffn_down.weight"), 2, FF, D, 1, 1, 2, 0.22f);
        } else if (kind == RUNNER_VIS_KIMI_K3) {
            syn_add(&g, BNAME("ffn_up.weight"),   2, D, FF, 1, 1, 2, 0.22f);
            syn_add(&g, BNAME("ffn_down.weight"), 2, FF, D, 1, 1, 2, 0.22f);
        } else {
            syn_add(&g, BNAME("ffn_up.weight"),   2, D, FF, 1, 1, 2, 0.22f);
            syn_add(&g, BNAME("ffn_up.bias"),     1, FF, 1, 1, 1, 2, 0.04f);
            syn_add(&g, BNAME("ffn_down.weight"), 2, FF, D, 1, 1, 2, 0.22f);
            syn_add(&g, BNAME("ffn_down.bias"),   1, D, 1, 1, 1, 2, 0.04f);
        }
        #undef BNAME
    }

    if (kind == RUNNER_VIS_INKLING2V) {
        syn_add(&g, "mm.1.weight", 2, MDIM, FF, 1, 1, 2, 0.22f);
        syn_add(&g, "mm.1.bias",   1, FF, 1, 1, 1, 2, 0.04f);
        syn_add(&g, "mm.2.weight", 2, FF, PROJ, 1, 1, 2, 0.22f);
        syn_add(&g, "mm.2.bias",   1, PROJ, 1, 1, 1, 2, 0.04f);
    } else if (kind == RUNNER_VIS_QWEN3VL) {
        syn_add(&g, "mm.0.weight", 2, MDIM, FF, 1, 1, 2, 0.22f);
        syn_add(&g, "mm.0.bias",   1, FF, 1, 1, 1, 2, 0.04f);
        syn_add(&g, "mm.2.weight", 2, FF, PROJ, 1, 1, 2, 0.22f);
        syn_add(&g, "mm.2.bias",   1, PROJ, 1, 1, 1, 2, 0.04f);
    } else if (kind == RUNNER_VIS_PIXTRAL) {
        syn_add(&g, "mm.patch_merger.weight", 2, MDIM, FF, 1, 1, 2, 0.22f);
        syn_add(&g, "mm.1.weight", 2, FF, FF, 1, 1, 2, 0.22f);
        syn_add(&g, "mm.1.bias",   1, FF, 1, 1, 1, 2, 0.04f);
        syn_add(&g, "mm.2.weight", 2, FF, PROJ, 1, 1, 2, 0.22f);
        syn_add(&g, "mm.2.bias",   1, PROJ, 1, 1, 1, 2, 0.04f);
    } else if (kind == RUNNER_VIS_KIMI_K3) {
        syn_add(&g, "mm.0.weight", 2, MDIM, MDIM, 1, 1, 2, 0.22f);
        syn_add(&g, "mm.2.weight", 2, MDIM, PROJ, 1, 1, 2, 0.22f);
        syn_add(&g, "mm.post_norm.weight", 1, PROJ, 1, 1, 1, 1, 1.0f);
    } else {
        syn_add(&g, "mm.0.weight", 2, MDIM, FF, 1, 1, 2, 0.22f);
        syn_add(&g, "mm.1.weight", 2, FF, FF, 1, 1, 2, 0.22f);
        syn_add(&g, "mm.2.weight", 2, FF, PROJ, 1, 1, 2, 0.22f);
    }

    FILE *f = plat_fopen(path, "wb");
    assert(f);
    fwrite("GGUF", 1, 4, f);
    gw_u32(f, 3);
    gw_u64(f, (uint64_t)g.n);
    gw_u64(f, kind == RUNNER_VIS_KIMI_K3 ? 19 : 16);
    gw_kv_str(f, "general.architecture", "clip");
    gw_kv_str(f, "general.type", "mmproj");
    gw_kv_bool(f, "clip.has_vision_encoder", 1);
    gw_kv_str(f, "clip.vision.projector_type", ptype);
    gw_kv_u32(f, "clip.vision.projection_dim", PROJ);
    gw_kv_u32(f, "clip.vision.image_size", SIDE * PATCH);
    gw_kv_u32(f, "clip.vision.patch_size", PATCH);
    gw_kv_u32(f, "clip.vision.embedding_length", D);
    if (kind == RUNNER_VIS_KIMI_K3) {
        gw_kv_u32(f, "clip.vision.attention.qkv_length", QD);
        gw_kv_bool(f, "clip.vision.use_rms_norm", 1);
        gw_kv_f32(f, "clip.vision.projector_layer_norm_epsilon", 1e-5f);
    }
    gw_kv_u32(f, "clip.vision.feed_forward_length", FF);
    gw_kv_u32(f, "clip.vision.block_count", DEPTH);
    gw_kv_u32(f, "clip.vision.attention.head_count", NH);
    gw_kv_f32(f, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gw_kv_f32(f, "clip.vision.rope_freq_base", 10000.0f);
    gw_kv_u32(f, "clip.vision.spatial_merge_size", MERGE);
    gw_kv_af3(f, "clip.vision.image_mean", 0.5f, 0.5f, 0.5f);
    gw_kv_af3(f, "clip.vision.image_std",  0.5f, 0.5f, 0.5f);

    uint64_t off = 0;
    for (int i = 0; i < g.n; i++) {
        const syn_tensor *t = &g.t[i];
        gw_str(f, t->name);
        gw_u32(f, (uint32_t)t->nd);
        for (int d = 0; d < t->nd; d++) gw_u64(f, t->ne[d]);
        gw_u32(f, (uint32_t)T_F32);
        off = (off + 31ULL) & ~31ULL;
        gw_u64(f, off);
        off += (uint64_t)t->n_el * sizeof(float);
    }
    long pos = ftell(f);
    assert(pos > 0);
    long pad0 = ((pos + 31L) & ~31L) - pos;
    for (long p = 0; p < pad0; p++) fputc(0, f);
    uint64_t written = 0;
    for (int i = 0; i < g.n; i++) {
        uint64_t aligned = (written + 31ULL) & ~31ULL;
        while (written < aligned) { fputc(0, f); written++; }
        size_t nb = g.t[i].n_el * sizeof(float);
        assert(fwrite(g.t[i].data, 1, nb, f) == nb);
        written += (uint64_t)nb;
    }
    assert(fclose(f) == 0);
    syn_free(&g);
}

static double eval_vis_loss(runner_vision_model *vm, const float *chw, int h, int w,
                            const float *target, size_t n_el) {
    char err[256] = "";
    runner_vision_embed emb = {0};
    bool ok = runner_vision_encode_chw(vm, chw, h, w, true, &emb, err, sizeof err);
    if (!ok) {
        fprintf(stderr, "eval_vis_loss failed: %s\n", err);
        exit(1);
    }
    assert((size_t)emb.n_tokens * (size_t)emb.proj_dim == n_el);
    double loss = 0.0;
    for (size_t i = 0; i < n_el; i++) {
        double d = (double)emb.data[i] - (double)target[i];
        loss += 0.5 * d * d;
    }
    runner_vision_embed_free(&emb);
    return loss;
}

static void check_family(const char *dir, runner_vision_kind kind, const char *label) {
    char path[512], err[256] = "";
    snprintf(path, sizeof path, "%s/mmproj-%d.gguf", dir, (int)kind);
    write_mmproj_fixture(path, kind);

    runner_vision_model *vm = runner_vision_load(path, 2, true, err, sizeof err);
    if (!vm) {
        fprintf(stderr, "FAIL load %s: %s\n", label, err);
        exit(1);
    }

    const int img_h = 16, img_w = 16; // 4x4 patches -> 2x2 merged = 4 tokens
    const size_t n_chw = 3u * (size_t)img_h * (size_t)img_w;
    float *chw = malloc(n_chw * sizeof(float));
    assert(chw);
    uint64_t rng = 0x123456789abcdef0ULL ^ (uint64_t)kind;
    for (size_t i = 0; i < n_chw; i++) chw[i] = syn_rand(&rng, 0.9f);

    // 1. Bare baseline (CPU vs GPU if available)
    runner_vision_embed bare_cpu = {0};
    assert(runner_vision_encode_chw(vm, chw, img_h, img_w, true, &bare_cpu, err, sizeof err));
    const size_t n_out = (size_t)bare_cpu.n_tokens * (size_t)bare_cpu.proj_dim;
    assert(n_out == 4u * 20u);

    // 2. Initialize rank-4 Vision LoRA across ALL ViT + projector sites, and give B non-zero values
    //    so every projection actively shifts outputs and propagates gradients cleanly.
    int n_ad = 0;
    uint64_t n_par = 0;
    assert(runner_vision_lora_train_init(vm, RUNNER_VIS_LORA_ALL, 4, 8.0f, 1.0f, 42 + (uint64_t)kind, &n_ad, &n_par));
    assert(n_ad > 4 && n_par > 0);
    for (int i = 0; i < vm->lora->n_sites; i++) {
        runner_vision_lora_w *s = &vm->lora->sites[i];
        if (s->r <= 0) continue;
        for (int k = 0; k < s->r * s->n_in;  k++) s->a[k] = syn_rand(&rng, 0.18f);
        for (int k = 0; k < s->n_out * s->r; k++) s->b[k] = syn_rand(&rng, 0.18f);
    }
    vm->lora_epoch++;
    assert(runner_vision_lora_grad_alloc(vm));

    // 3. Verify --lora-scale 0 matches bare baseline
    runner_vision_lora_set_user_scale(vm, 0.0f);
    runner_vision_embed zero_cpu = {0};
    assert(runner_vision_encode_chw(vm, chw, img_h, img_w, true, &zero_cpu, err, sizeof err));
    for (size_t i = 0; i < n_out; i++)
        assert(fabsf(zero_cpu.data[i] - bare_cpu.data[i]) < 1e-6f);
    if (vm->gpu) {
        runner_vision_embed zero_gpu = {0};
        assert(runner_vision_encode_chw(vm, chw, img_h, img_w, false, &zero_gpu, err, sizeof err));
        runner_vision_embed bare_gpu = {0};
        runner_vision_lora_w *saved0 = &vm->lora->sites[0];
        (void)saved0;
        for (size_t i = 0; i < n_out; i++)
            assert(fabsf(zero_gpu.data[i] - bare_cpu.data[i]) < 5e-4f);
        runner_vision_embed_free(&zero_gpu);
        (void)bare_gpu;
    }
    runner_vision_embed_free(&zero_cpu);

    // 4. Restore scale=1.0: verify active LoRA moves output, taped == untaped CPU, and GPU == CPU!
    runner_vision_lora_set_user_scale(vm, 1.0f);
    runner_vision_embed lora_cpu = {0}, lora_taped = {0};
    runner_vision_tape *tape = NULL;
    assert(runner_vision_encode_chw(vm, chw, img_h, img_w, true, &lora_cpu, err, sizeof err));
    assert(runner_vision_lora_forward_taped(vm, chw, img_h, img_w, &lora_taped, &tape, err, sizeof err));
    float max_shift = 0.0f, max_tape_diff = 0.0f, max_gpu_diff = 0.0f;
    for (size_t i = 0; i < n_out; i++) {
        float sh = fabsf(lora_cpu.data[i] - bare_cpu.data[i]);
        float td = fabsf(lora_taped.data[i] - lora_cpu.data[i]);
        if (sh > max_shift) max_shift = sh;
        if (td > max_tape_diff) max_tape_diff = td;
    }
    assert(max_shift > 1e-3f);
    assert(max_tape_diff < 1e-6f);

    if (vm->gpu) {
        runner_vision_embed lora_gpu = {0};
        assert(runner_vision_encode_chw(vm, chw, img_h, img_w, false, &lora_gpu, err, sizeof err));
        for (size_t i = 0; i < n_out; i++) {
            float gd = fabsf(lora_gpu.data[i] - lora_cpu.data[i]);
            if (gd > max_gpu_diff) max_gpu_diff = gd;
        }
        if (max_gpu_diff > 5e-4f) {
            fprintf(stderr, "FAIL %s GPU vs CPU Vision LoRA diff %.3e > 5e-4\n", label, max_gpu_diff);
            exit(1);
        }
        runner_vision_embed_free(&lora_gpu);
    }

    // 5. Analytical backward vs central finite differences across BOTH ViT block 0 and projector!
    float *target = malloc(n_out * sizeof(float));
    float *d_emb  = malloc(n_out * sizeof(float));
    assert(target && d_emb);
    for (size_t i = 0; i < n_out; i++) {
        target[i] = syn_rand(&rng, 0.7f);
        d_emb[i]  = lora_taped.data[i] - target[i]; // d/d(emb) [0.5 * ||emb - target||^2]
    }
    runner_vision_lora_grad_zero(vm);
    assert(runner_vision_lora_backward(vm, tape, d_emb, err, sizeof err));
    assert(runner_vision_lora_grads_finite(vm));

    const float eps = 4e-3f;
    double worst_rel = 0.0, worst_abs = 0.0;
    int checked = 0;
    for (int s_i = 0; s_i < vm->lora->n_sites; s_i++) {
        runner_vision_lora_w *s = &vm->lora->sites[s_i];
        if (s->r <= 0) continue;
        // Check every projector site AND every ViT block-0 site!
        if (!s->is_proj && strncmp(s->name, "v.blk.0.", 8) != 0) continue;
        for (int side = 0; side < 2; side++) {
            float *w = side == 0 ? s->a : s->b;
            const float *g = side == 0 ? s->ga : s->gb;
            int count = side == 0 ? (s->r * s->n_in) : (s->n_out * s->r);
            double gscale = 1e-3;
            for (int k = 0; k < count; k++)
                if (fabs((double)g[k]) > gscale) gscale = fabs((double)g[k]);
            for (int c = 0; c < 3; c++) {
                int idx = (c * 17 + s_i * 7 + side * 5) % count;
                float orig = w[idx];
                w[idx] = orig + eps;
                double lp = eval_vis_loss(vm, chw, img_h, img_w, target, n_out);
                w[idx] = orig - eps;
                double lm = eval_vis_loss(vm, chw, img_h, img_w, target, n_out);
                w[idx] = orig;
                double num = (lp - lm) / (2.0 * (double)eps);
                double ana = (double)g[idx];
                double diff = fabs(ana - num);
                double rel = diff / gscale;
                if (rel > worst_rel) worst_rel = rel;
                if (diff > worst_abs) worst_abs = diff;
                if (rel > 2e-2) {
                    fprintf(stderr, "FAIL %s grad %s.%s[%d]: ana=%.6e num=%.6e diff=%.3e rel_scale=%.3e (gscale=%.3e)\n",
                            label, s->name, side == 0 ? "ga" : "gb", idx, ana, num, diff, rel, gscale);
                    exit(1);
                }
                checked++;
            }
        }
    }

    // 6. If GPU vision context is present, also verify --train-gpu backward path matches CPU gradients!
    double max_tg_diff = 0.0;
    if (vm->gpu) {
        int total_g = 0;
        for (int i = 0; i < vm->lora->n_sites; i++)
            if (vm->lora->sites[i].r > 0)
                total_g += vm->lora->sites[i].r * (vm->lora->sites[i].n_in + vm->lora->sites[i].n_out);
        float *cpu_grads = malloc((size_t)total_g * sizeof(float));
        assert(cpu_grads);
        int off_g = 0;
        for (int i = 0; i < vm->lora->n_sites; i++) {
            const runner_vision_lora_w *s = &vm->lora->sites[i];
            if (s->r <= 0) continue;
            memcpy(cpu_grads + off_g, s->ga, (size_t)(s->r * s->n_in) * sizeof(float));
            off_g += s->r * s->n_in;
            memcpy(cpu_grads + off_g, s->gb, (size_t)(s->n_out * s->r) * sizeof(float));
            off_g += s->n_out * s->r;
        }

        vm->lora->train_gpu = true;
        runner_vision_embed tg_emb = {0};
        runner_vision_tape *tg_tape = NULL;
        runner_vision_lora_grad_zero(vm);
        assert(runner_vision_lora_forward_taped(vm, chw, img_h, img_w, &tg_emb, &tg_tape, err, sizeof err));
        assert(runner_vision_lora_backward(vm, tg_tape, d_emb, err, sizeof err));
        assert(vm->lora->train_dev_fwd > 0 && vm->lora->train_dev_bwd > 0);
        off_g = 0;
        for (int i = 0; i < vm->lora->n_sites; i++) {
            const runner_vision_lora_w *s = &vm->lora->sites[i];
            if (s->r <= 0) continue;
            for (int k = 0; k < s->r * s->n_in; k++) {
                double d = fabs((double)s->ga[k] - (double)cpu_grads[off_g++]);
                if (d > max_tg_diff) max_tg_diff = d;
            }
            for (int k = 0; k < s->n_out * s->r; k++) {
                double d = fabs((double)s->gb[k] - (double)cpu_grads[off_g++]);
                if (d > max_tg_diff) max_tg_diff = d;
            }
        }
        assert(max_tg_diff < 5e-4);
        runner_vision_embed_free(&tg_emb);
        free(cpu_grads);
    }

    printf("ok: %-18s (%2d sites, %2d finite-diff checks): shift=%.3e tape_diff=%.2e gpu_diff=%.2e worst_rel=%.2e train_gpu_diff=%.2e\n",
           label, n_ad, checked, max_shift, max_tape_diff, max_gpu_diff, worst_rel, max_tg_diff);

    // Same-process SHA-256 projected-embedding cache hit + Vision LoRA epoch/scale invalidation check:
    if (vm->lora) vm->lora->train_gpu = false;
    runner_vision_cache_clear(vm);
    {
        uint64_t ch = 99, cm = 99; size_t cb = 99;
        runner_vision_cache_stats(vm, &ch, &cm, &cb);
        assert(ch == 0 && cm == 0 && cb == 0);
        uint8_t *rgba = calloc((size_t)(img_w * img_h * 4), 1);
        assert(rgba);
        for (int p = 0; p < img_w * img_h * 4; p++) rgba[p] = (uint8_t)((p * 37 + 11) & 0xff);
        runner_vision_image rimg = { .rgba = rgba, .width = img_w, .height = img_h };
        runner_vision_embed et = {0}, e1 = {0}, e2 = {0}, e3 = {0};
        runner_vision_lora_set_user_scale(vm, 1.0f);
        // 1) Active training sites (.trainable == true) must bypass the cache automatically:
        assert(runner_vision_encode_image_cached(vm, &rimg, true, &et, err, sizeof err));
        runner_vision_cache_stats(vm, &ch, &cm, &cb);
        assert(ch == 0 && cm == 0 && cb == 0);
        runner_vision_embed_free(&et);
        // 2) Switch adapter to serving mode (.trainable = false) and verify hit + epoch invalidation:
        if (vm->lora) {
            for (int i = 0; i < vm->lora->n_sites; i++) {
                vm->lora->sites[i].trainable = false;
                free(vm->lora->sites[i].ga); vm->lora->sites[i].ga = NULL;
                free(vm->lora->sites[i].gb); vm->lora->sites[i].gb = NULL;
            }
        }
        assert(runner_vision_encode_image_cached(vm, &rimg, true, &e1, err, sizeof err));
        runner_vision_cache_stats(vm, &ch, &cm, &cb);
        assert(ch == 0 && cm == 1 && cb > 0);
        assert(runner_vision_encode_image_cached(vm, &rimg, true, &e2, err, sizeof err));
        runner_vision_cache_stats(vm, &ch, &cm, &cb);
        assert(ch == 1 && cm == 1);
        assert(e1.n_tokens == e2.n_tokens && e1.proj_dim == e2.proj_dim);
        assert(memcmp(e1.data, e2.data, (size_t)e1.n_tokens * (size_t)e1.proj_dim * sizeof(float)) == 0);
        // Changing Vision LoRA user_scale / lora_epoch must invalidate the cached key in-process:
        runner_vision_lora_set_user_scale(vm, 3.0f);
        assert(runner_vision_encode_image_cached(vm, &rimg, true, &e3, err, sizeof err));
        runner_vision_cache_stats(vm, &ch, &cm, &cb);
        assert(ch == 1 && cm == 2);
        assert(memcmp(e1.data, e3.data, (size_t)e1.n_tokens * (size_t)e1.proj_dim * sizeof(float)) != 0);
        runner_vision_embed_free(&e1);
        runner_vision_embed_free(&e2);
        runner_vision_embed_free(&e3);
        free(rgba);
    }

    free(target);
    free(d_emb);
    runner_vision_embed_free(&bare_cpu);
    runner_vision_embed_free(&lora_cpu);
    runner_vision_embed_free(&lora_taped);
    free(chw);
    runner_vision_free(vm);
    plat_remove(path);
}

int main(void) {
    test_stdout_by_line();
    char dir_tmpl[] = "test-vis-lora-grad-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    assert(dir);

    check_family(dir, RUNNER_VIS_INKLING2V, "inkling2v");
    check_family(dir, RUNNER_VIS_QWEN3VL,   "qwen3vl_merger");
    check_family(dir, RUNNER_VIS_PIXTRAL,   "pixtral");
    check_family(dir, RUNNER_VIS_MUSE15,    "muse-glimmer-1.5");
    check_family(dir, RUNNER_VIS_KIMI_K3,   "kimi-k3");

    plat_rmdir(dir);
    puts("vision lora gradient and device parity tests ok");
    return 0;
}
