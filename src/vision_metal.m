// Apple Silicon Metal 4 (mpp::tensor_ops) & Metal 3 Vision Encoder Backend
// Implements gpu_vision_init, gpu_vision_free, and gpu_vision_encode (vision.h)
// for all four Tier-1 vision families:
//   1. RUNNER_VIS_INKLING2V (inkling2v)
//   2. RUNNER_VIS_QWEN3VL   (qwen3vl_merger)
//   3. RUNNER_VIS_PIXTRAL   (pixtral)
//   4. RUNNER_VIS_MUSE15    (muse-glimmer-1.5)
//   5. RUNNER_VIS_KIMI_K3   (kimi-k3)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "vision.h"
#include "fp16.h"
#include "quants.h"
#include "metal_library.h"
#include "kernels_metal_vision.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef RUNNER_VISION_HAS_LORA
bool gpu_vision_linear_fwd(gpu_vision_ctx *vc, const runner_vision_model *vm,
                           const gguf_tensor *W, const gguf_tensor *B,
                           const float *X, int N, int K, int O, float *Y);
bool gpu_vision_linear_bwd_x(gpu_vision_ctx *vc, const runner_vision_model *vm,
                             const gguf_tensor *W,
                             const float *dY, int N, int K, int O, float *dX);
#endif

typedef struct {
    uint32_t N;
    uint32_t n_in;
    uint32_t n_out;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t w_type;
    uint32_t has_bias;
    uint32_t has_row_scale;
    uint32_t accum;
    float    w_scale;
} vis_mtl_linear_args;

typedef struct {
    uint32_t N;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t hd;
    uint32_t q_row_stride;
    uint32_t kv_row_stride;
    uint32_t out_row_stride;
    uint32_t q_head_stride;
    uint32_t kv_head_stride;
    uint32_t q_off;
    uint32_t k_off;
    uint32_t v_off;
    uint32_t has_seg;
    uint32_t has_bounds;
    uint32_t has_mask;
    uint32_t mask_stride;
    float    scale;
} vis_mtl_fa_args;

typedef struct {
    uint32_t N;
    uint32_t C;
    uint32_t in_stride;
    uint32_t out_stride;
    uint32_t has_weight;
    uint32_t has_bias;
    uint32_t is_rms;
    float    eps;
} vis_mtl_norm_args;

typedef struct {
    uint32_t N;
    uint32_t heads;
    uint32_t hd;
    uint32_t row_stride;
    uint32_t head_stride;
    uint32_t base_off;
} vis_mtl_rope_args;

typedef struct {
    uint32_t N;
    uint32_t D;
    uint32_t gate_stride;
    uint32_t up_stride;
    uint32_t gate_off;
    uint32_t up_off;
    uint32_t elem_step;
    uint32_t act;
} vis_mtl_gated_args;

typedef struct {
    uint32_t C_in;
    uint32_t T_frames;
    uint32_t H_img;
    uint32_t W_img;
    uint32_t pT;
    uint32_t pH;
    uint32_t pW;
    uint32_t merge_order;
} vis_mtl_im2col_args;

typedef struct {
    uint32_t gh;
    uint32_t gw;
    uint32_t D;
    uint32_t base_h;
    uint32_t base_w;
    uint32_t align_corners;
    uint32_t merge_order;
    uint32_t zero_pad;
    uint32_t muse_swap_grid;
} vis_mtl_pos2d_args;

typedef struct {
    uint32_t gt;
    uint32_t gh;
    uint32_t gw;
    uint32_t D;
    uint32_t m;
    uint32_t c_outer;
} vis_mtl_merge_args;

typedef struct {
    const gguf_tensor *src;
    id<MTLBuffer>      buf;
    uint32_t           w_type;
    uint32_t           n_in;
    uint32_t           n_out;
} vis_mtl_mat;

typedef struct {
    const gguf_tensor *src;
    id<MTLBuffer>      buf;
    uint32_t           n;
} vis_mtl_vec_entry;

typedef struct {
    const gguf_tensor *base;
    vis_mtl_mat        a;
    vis_mtl_mat        b;
    int                r;
    float              scale;
} vis_mtl_lora_pair;

#define VIS_MAX_VEC_MAP (RUNNER_VISION_MAX_BLOCKS * 16 + 32)

typedef struct {
    id<MTLBuffer> ln1_w, ln1_b;
    id<MTLBuffer> ln2_w, ln2_b;
    id<MTLBuffer> ls1_w, ls2_w;
    vis_mtl_mat   attn_qkv_w;
    id<MTLBuffer> attn_qkv_b;
    vis_mtl_mat   attn_q_w, attn_k_w, attn_v_w, attn_out_w;
    id<MTLBuffer> attn_q_b, attn_k_b, attn_v_b, attn_out_b;
    vis_mtl_mat   ffn_gate_w, ffn_up_w, ffn_down_w;
    id<MTLBuffer> ffn_gate_b, ffn_up_b, ffn_down_b;
} vis_mtl_block;

struct gpu_vision_ctx {
    id<MTLDevice>               dev;
    id<MTLCommandQueue>         queue;
    id<MTLLibrary>              lib;
    bool                        use_mpp;

    id<MTLComputePipelineState> p_linear;
    id<MTLComputePipelineState> p_linear_bwd_x;
    id<MTLComputePipelineState> p_flash_attn;
    id<MTLComputePipelineState> p_norm;
    id<MTLComputePipelineState> p_rope_2d;
    id<MTLComputePipelineState> p_act_unary;
    id<MTLComputePipelineState> p_act_gated;
    id<MTLComputePipelineState> p_im2col;
    id<MTLComputePipelineState> p_add_pos_2d;
    id<MTLComputePipelineState> p_spatial_merge;
    id<MTLComputePipelineState> p_copy_f32;

    id<MTLBuffer>               dummy;

    // Uploaded static model weights
    id<MTLBuffer>               b_cls;
    vis_mtl_mat                 w_patch;
    id<MTLBuffer>               b_patch;
    id<MTLBuffer>               b_pos_emb;
    uint32_t                    pos_base_h;
    uint32_t                    pos_base_w;
    id<MTLBuffer>               b_pre_ln_w,  b_pre_ln_b;
    id<MTLBuffer>               b_post_ln_w, b_post_ln_b;
    id<MTLBuffer>               b_mm_in_norm_w;
    id<MTLBuffer>               b_mm_post_norm_w;
    vis_mtl_mat                 w_mm_merger;
    vis_mtl_mat                 w_mm0, w_mm1, w_mm2;
    id<MTLBuffer>               b_mm0, b_mm1, b_mm2;
    int                         n_layers;
    vis_mtl_block               blocks[RUNNER_VISION_MAX_BLOCKS];
    int                         n_vec_map;
    vis_mtl_vec_entry           vec_map[VIS_MAX_VEC_MAP];

    // Cached active Vision LoRA pairs (synced lazily on vm->lora_epoch)
    bool                        lora_synced;
    uint64_t                    synced_lora_epoch;
    const void                 *synced_lora_ptr;
    int                         n_lora_pairs;
    int                         cap_lora_pairs;
    int                         max_lora_r;
    vis_mtl_lora_pair          *lora_pairs;
    id<MTLBuffer>               s_lora_r;

    // Reusable --train-gpu linear forward / backward-X scratch buffers
    id<MTLBuffer>               s_train_in;
    id<MTLBuffer>               s_train_out;

    // Cached geometry-dependent tables (rebuilt only when patch grid changes)
    int                         cached_gh;
    int                         cached_gw;
    int                         n_win_segs;
    id<MTLBuffer>               b_rope_cos;
    id<MTLBuffer>               b_rope_sin;
    id<MTLBuffer>               b_rope_map;
    id<MTLBuffer>               b_seg_id;

    // Reusable activation scratch buffers
    id<MTLBuffer>               s_chw;
    id<MTLBuffer>               s_patches;
    id<MTLBuffer>               s_h;
    id<MTLBuffer>               s_u;
    id<MTLBuffer>               s_qkv;
    id<MTLBuffer>               s_q;
    id<MTLBuffer>               s_k;
    id<MTLBuffer>               s_v;
    id<MTLBuffer>               s_attn_out;
    id<MTLBuffer>               s_ff;
    id<MTLBuffer>               s_ff2;
    id<MTLBuffer>               s_merged;
    id<MTLBuffer>               s_mm0;
    id<MTLBuffer>               s_mm1;
    id<MTLBuffer>               s_out;
};

static void vis_release_buf(id<MTLBuffer> *pb) {
    if (*pb) {
        [*pb release];
        *pb = nil;
    }
}

static void vis_release_pso(id<MTLComputePipelineState> *pp) {
    if (*pp) {
        [*pp release];
        *pp = nil;
    }
}

static bool vis_ensure_buf(id<MTLDevice> dev, id<MTLBuffer> *pb, size_t need_bytes) {
    if (need_bytes == 0) need_bytes = 16;
    if (*pb && (size_t)(*pb).length >= need_bytes) return true;
    vis_release_buf(pb);
    *pb = [dev newBufferWithLength:(NSUInteger)need_bytes options:MTLResourceStorageModeShared];
    return *pb != nil;
}

static size_t vis_tensor_numel(const gguf_tensor *t) {
    if (!t || t->n_dims == 0) return 0;
    size_t n = 1;
    for (uint32_t i = 0; i < t->n_dims; i++) n *= (size_t)t->ne[i];
    return n;
}

static id<MTLBuffer> vis_upload_vec_f32(gpu_vision_ctx *vc, const gguf_tensor *t) {
    if (!vc || !t || !t->data) return nil;
    size_t n = vis_tensor_numel(t);
    if (n == 0) return nil;
    id<MTLBuffer> b = [vc->dev newBufferWithLength:(NSUInteger)(n * sizeof(float))
                                           options:MTLResourceStorageModeShared];
    if (!b) return nil;
    dequant_row((int)t->type, t->data, (float *)b.contents, (int)n);
    if (vc->n_vec_map < VIS_MAX_VEC_MAP) {
        vc->vec_map[vc->n_vec_map].src = t;
        vc->vec_map[vc->n_vec_map].buf = b;
        vc->vec_map[vc->n_vec_map].n   = (uint32_t)n;
        vc->n_vec_map++;
    }
    return b;
}

static bool vis_native_mat_supported(int ggml_type, uint32_t n_in) {
    switch (ggml_type) {
    case T_F32:
    case T_F16:
    case T_BF16:
        return true;
    case T_Q8_0:
        return (n_in % 32u) == 0u;
    case T_Q4_K:
    case T_Q5_K:
    case T_Q6_K:
        return (n_in % 256u) == 0u;
    default:
        return false;
    }
}

static bool vis_upload_mat(id<MTLDevice> dev, const gguf_tensor *t, vis_mtl_mat *out_m) {
    memset(out_m, 0, sizeof(*out_m));
    if (!t) return true;
    if (!t->data || t->n_dims < 2) return false;
    size_t total = vis_tensor_numel(t);
    uint64_t n_out64 = t->ne[t->n_dims - 1];
    if (n_out64 == 0 || (total % (size_t)n_out64) != 0) return false;
    uint32_t n_out = (uint32_t)n_out64;
    uint32_t n_in  = (uint32_t)(total / (size_t)n_out);

    if (vis_native_mat_supported((int)t->type, n_in)) {
        out_m->src    = t;
        out_m->buf = [dev newBufferWithBytes:t->data
                                      length:(NSUInteger)t->nbytes
                                     options:MTLResourceStorageModeShared];
        if (!out_m->buf) return false;
        out_m->w_type = (uint32_t)t->type;
        out_m->n_in   = n_in;
        out_m->n_out  = n_out;
        return true;
    }

    // Fallback: dequantize exotic or non-block-aligned matrix once to F32
    id<MTLBuffer> b = [dev newBufferWithLength:(NSUInteger)(total * sizeof(float))
                                       options:MTLResourceStorageModeShared];
    if (!b) return false;
    size_t row_bytes = t->nbytes / (size_t)n_out;
    float *dst = (float *)b.contents;
    const uint8_t *src = (const uint8_t *)t->data;
    for (uint32_t r = 0; r < n_out; r++) {
        dequant_row((int)t->type, src + (size_t)r * row_bytes, dst + (size_t)r * n_in, (int)n_in);
    }
    out_m->src    = t;
    out_m->buf    = b;
    out_m->w_type = (uint32_t)T_F32;
    out_m->n_in   = n_in;
    out_m->n_out  = n_out;
    return true;
}

static bool vis_upload_patch_sum(id<MTLDevice> dev, const gguf_tensor *t0,
                                 const gguf_tensor *t1, vis_mtl_mat *out_m) {
    if (!t1) return vis_upload_mat(dev, t0, out_m);
    memset(out_m, 0, sizeof(*out_m));
    if (!t0 || !t0->data || !t1->data || t0->n_dims < 2) return false;
    size_t total = vis_tensor_numel(t0);
    if (total == 0 || vis_tensor_numel(t1) != total) return false;
    uint32_t n_out = (uint32_t)t0->ne[t0->n_dims - 1];
    uint32_t n_in  = (uint32_t)(total / (size_t)n_out);

    id<MTLBuffer> b = [dev newBufferWithLength:(NSUInteger)(total * sizeof(float))
                                       options:MTLResourceStorageModeShared];
    if (!b) return false;
    float *tmp = (float *)malloc(total * sizeof(float));
    if (!tmp) {
        [b release];
        return false;
    }
    float *dst = (float *)b.contents;
    size_t rb0 = t0->nbytes / (size_t)n_out;
    size_t rb1 = t1->nbytes / (size_t)n_out;
    for (uint32_t r = 0; r < n_out; r++) {
        dequant_row((int)t0->type, (const uint8_t *)t0->data + (size_t)r * rb0,
                    dst + (size_t)r * n_in, (int)n_in);
        dequant_row((int)t1->type, (const uint8_t *)t1->data + (size_t)r * rb1,
                    tmp + (size_t)r * n_in, (int)n_in);
    }
    for (size_t i = 0; i < total; i++) dst[i] += tmp[i];
    free(tmp);

    out_m->buf    = b;
    out_m->w_type = (uint32_t)T_F32;
    out_m->n_in   = n_in;
    out_m->n_out  = n_out;
    return true;
}

static id<MTLComputePipelineState> vis_make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    NSString *ns = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:ns];
    if (!fn) return nil;
    NSError *pso_err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&pso_err];
    [fn release];
    return p;
}

static id<MTLLibrary> vis_compile_library(id<MTLDevice> dev, bool *out_use_mpp) {
    NSString *src = [NSString stringWithUTF8String:k_metal_vision_src];
    const char *no_mpp = getenv("RUNNER_VISION_NO_MPP");
    bool allow_mpp = !(no_mpp && *no_mpp && strcmp(no_mpp, "0") != 0);
    if (allow_mpp && metal_device_supports_mpp(dev)) {
        if (@available(macOS 15.0, *)) {
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = (MTLLanguageVersion)(4 << 16);
            opts.preprocessorMacros = @{ @"VISION_USE_MPP" : @1 };
            NSError *comp_err = nil;
            id<MTLLibrary> lib4 = [dev newLibraryWithSource:src options:opts error:&comp_err];
            [opts release];
            if (lib4) {
                *out_use_mpp = true;
                return lib4;
            }
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.preprocessorMacros = @{ @"VISION_USE_MPP" : @0 };
    NSError *comp_err = nil;
    id<MTLLibrary> lib3 = [dev newLibraryWithSource:src options:opts error:&comp_err];
    [opts release];
    *out_use_mpp = false;
    return lib3;
}

static void vis_clear_lora(gpu_vision_ctx *vc, bool free_array) {
    if (!vc) return;
    for (int i = 0; i < vc->cap_lora_pairs; i++) {
        vis_release_buf(&vc->lora_pairs[i].a.buf);
        vis_release_buf(&vc->lora_pairs[i].b.buf);
        vc->lora_pairs[i].base  = NULL;
        vc->lora_pairs[i].r     = 0;
        vc->lora_pairs[i].scale = 0.0f;
    }
    vc->n_lora_pairs = 0;
    vc->max_lora_r   = 0;
    if (free_array) {
        free(vc->lora_pairs);
        vc->lora_pairs     = NULL;
        vc->cap_lora_pairs = 0;
        vis_release_buf(&vc->s_lora_r);
    }
}

#ifdef RUNNER_VISION_HAS_LORA
static bool vis_f32_any_nonzero(const float *p, size_t n) {
    const uint32_t *u = (const uint32_t *)p;
    for (size_t i = 0; i < n; i++) {
        if ((u[i] & 0x7FFFFFFFu) != 0u) return true;
    }
    return false;
}

static bool vis_sync_lora(gpu_vision_ctx *vc, const runner_vision_model *vm, size_t max_N) {
    if (!vc || !vm) return false;
    const runner_vision_lora *vl = vm->lora;
    if (!vl || vl->n_active <= 0 || vl->n_sites <= 0) {
        if (vc->n_lora_pairs > 0 || vc->cap_lora_pairs > 0) {
            vis_clear_lora(vc, true);
        }
        vc->lora_synced       = false;
        vc->synced_lora_epoch = vm->lora_epoch;
        vc->synced_lora_ptr   = NULL;
        return true;
    }

    if (!vc->lora_synced || vc->synced_lora_epoch != vm->lora_epoch ||
        vc->synced_lora_ptr != (const void *)vl) {
        if (vl->n_sites > vc->cap_lora_pairs) {
            vis_mtl_lora_pair *np = (vis_mtl_lora_pair *)realloc(
                vc->lora_pairs, (size_t)vl->n_sites * sizeof(vis_mtl_lora_pair));
            if (!np) return false;
            memset(np + vc->cap_lora_pairs, 0,
                   (size_t)(vl->n_sites - vc->cap_lora_pairs) * sizeof(vis_mtl_lora_pair));
            vc->lora_pairs     = np;
            vc->cap_lora_pairs = vl->n_sites;
        }

        int n_live = 0;
        int max_r  = 0;
        for (int i = 0; i < vl->n_sites; i++) {
            const runner_vision_lora_w *sw = &vl->sites[i];
            if (!sw->base || sw->r <= 0 || sw->n_in <= 0 || sw->n_out <= 0 ||
                !sw->a || !sw->b || sw->scale == 0.0f) {
                continue;
            }
            size_t na = (size_t)sw->r * (size_t)sw->n_in;
            size_t nb = (size_t)sw->n_out * (size_t)sw->r;
            if (!vis_f32_any_nonzero(sw->b, nb) || !vis_f32_any_nonzero(sw->a, na)) {
                continue;
            }

            vis_mtl_lora_pair *dp = &vc->lora_pairs[n_live];
            if (!vis_ensure_buf(vc->dev, &dp->a.buf, na * sizeof(float)) ||
                !vis_ensure_buf(vc->dev, &dp->b.buf, nb * sizeof(float))) {
                return false;
            }
            memcpy(dp->a.buf.contents, sw->a, na * sizeof(float));
            memcpy(dp->b.buf.contents, sw->b, nb * sizeof(float));
            dp->base     = sw->base;
            dp->r        = sw->r;
            dp->scale    = sw->scale;
            dp->a.src    = NULL;
            dp->a.w_type = (uint32_t)T_F32;
            dp->a.n_in   = (uint32_t)sw->n_in;
            dp->a.n_out  = (uint32_t)sw->r;
            dp->b.src    = NULL;
            dp->b.w_type = (uint32_t)T_F32;
            dp->b.n_in   = (uint32_t)sw->r;
            dp->b.n_out  = (uint32_t)sw->n_out;
            if (sw->r > max_r) max_r = sw->r;
            n_live++;
        }

        for (int i = n_live; i < vc->cap_lora_pairs; i++) {
            vis_release_buf(&vc->lora_pairs[i].a.buf);
            vis_release_buf(&vc->lora_pairs[i].b.buf);
            vc->lora_pairs[i].base  = NULL;
            vc->lora_pairs[i].r     = 0;
            vc->lora_pairs[i].scale = 0.0f;
        }

        vc->n_lora_pairs      = n_live;
        vc->max_lora_r        = max_r;
        vc->lora_synced       = true;
        vc->synced_lora_epoch = vm->lora_epoch;
        vc->synced_lora_ptr   = (const void *)vl;
    }

    if (vc->n_lora_pairs > 0 && vc->max_lora_r > 0) {
        if (!vis_ensure_buf(vc->dev, &vc->s_lora_r,
                            max_N * (size_t)vc->max_lora_r * sizeof(float))) {
            return false;
        }
    }
    return true;
}
#endif

static const vis_mtl_lora_pair *vis_find_lora_pair(const gpu_vision_ctx *vc, const gguf_tensor *base) {
    if (!vc || !base || vc->n_lora_pairs <= 0) return NULL;
    for (int i = 0; i < vc->n_lora_pairs; i++) {
        if (vc->lora_pairs[i].base == base) return &vc->lora_pairs[i];
    }
    return NULL;
}

static const vis_mtl_mat *vis_find_mat(const gpu_vision_ctx *vc, const gguf_tensor *W) {
    if (!vc || !W) return NULL;
    if (vc->w_patch.src == W && vc->w_patch.buf)         return &vc->w_patch;
    if (vc->w_mm_merger.src == W && vc->w_mm_merger.buf) return &vc->w_mm_merger;
    if (vc->w_mm0.src == W && vc->w_mm0.buf)             return &vc->w_mm0;
    if (vc->w_mm1.src == W && vc->w_mm1.buf)             return &vc->w_mm1;
    if (vc->w_mm2.src == W && vc->w_mm2.buf)             return &vc->w_mm2;
    for (int l = 0; l < vc->n_layers; l++) {
        const vis_mtl_block *b = &vc->blocks[l];
        if (b->attn_qkv_w.src == W && b->attn_qkv_w.buf) return &b->attn_qkv_w;
        if (b->attn_q_w.src   == W && b->attn_q_w.buf)   return &b->attn_q_w;
        if (b->attn_k_w.src   == W && b->attn_k_w.buf)   return &b->attn_k_w;
        if (b->attn_v_w.src   == W && b->attn_v_w.buf)   return &b->attn_v_w;
        if (b->attn_out_w.src == W && b->attn_out_w.buf) return &b->attn_out_w;
        if (b->ffn_gate_w.src == W && b->ffn_gate_w.buf) return &b->ffn_gate_w;
        if (b->ffn_up_w.src   == W && b->ffn_up_w.buf)   return &b->ffn_up_w;
        if (b->ffn_down_w.src == W && b->ffn_down_w.buf) return &b->ffn_down_w;
    }
    return NULL;
}

static id<MTLBuffer> vis_find_bias(const gpu_vision_ctx *vc, const gguf_tensor *B, uint32_t want_n) {
    if (!vc || !B) return nil;
    for (int i = 0; i < vc->n_vec_map; i++) {
        if (vc->vec_map[i].src == B) {
            return (vc->vec_map[i].n == want_n) ? vc->vec_map[i].buf : nil;
        }
    }
    return nil;
}

static void vis_enc_linear_raw(gpu_vision_ctx *vc, id<MTLComputeCommandEncoder> enc,
                               const vis_mtl_mat *W, id<MTLBuffer> X, uint32_t x_off_f32, uint32_t x_stride,
                               id<MTLBuffer> B, id<MTLBuffer> RS,
                               id<MTLBuffer> Y, uint32_t y_off_f32, uint32_t y_stride,
                               uint32_t N, uint32_t accum, float w_scale) {
    vis_mtl_linear_args a = {
        N, W->n_in, W->n_out, x_stride, y_stride, W->w_type,
        B ? 1u : 0u, RS ? 1u : 0u, accum, w_scale
    };
    [enc setComputePipelineState:vc->p_linear];
    [enc setBuffer:W->buf offset:0 atIndex:0];
    [enc setBuffer:X offset:(NSUInteger)x_off_f32 * sizeof(float) atIndex:1];
    [enc setBuffer:(B ? B : vc->dummy) offset:0 atIndex:2];
    [enc setBuffer:(RS ? RS : vc->dummy) offset:0 atIndex:3];
    [enc setBuffer:Y offset:(NSUInteger)y_off_f32 * sizeof(float) atIndex:4];
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((W->n_out + 31u) / 32u, (N + 31u) / 32u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void vis_enc_linear(gpu_vision_ctx *vc, id<MTLComputeCommandEncoder> enc,
                           const vis_mtl_mat *W, id<MTLBuffer> X, uint32_t x_off_f32, uint32_t x_stride,
                           id<MTLBuffer> B, id<MTLBuffer> RS,
                           id<MTLBuffer> Y, uint32_t y_off_f32, uint32_t y_stride,
                           uint32_t N, uint32_t accum) {
    vis_enc_linear_raw(vc, enc, W, X, x_off_f32, x_stride, B, RS, Y, y_off_f32, y_stride, N, accum, 1.0f);
    const vis_mtl_lora_pair *lp = vis_find_lora_pair(vc, W->src);
    if (lp && lp->r > 0 && lp->scale != 0.0f &&
        lp->a.n_in == W->n_in && lp->b.n_out == W->n_out && vc->s_lora_r) {
        uint32_t r = (uint32_t)lp->r;
        vis_enc_linear_raw(vc, enc, &lp->a, X, x_off_f32, x_stride,
                           nil, nil, vc->s_lora_r, 0u, r, N, 0u, 1.0f);
        vis_enc_linear_raw(vc, enc, &lp->b, vc->s_lora_r, 0u, r,
                           nil, RS, Y, y_off_f32, y_stride, N, 1u, lp->scale);
    }
}

static void vis_enc_norm(gpu_vision_ctx *vc, id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> X, uint32_t x_off_f32,
                         id<MTLBuffer> W, id<MTLBuffer> B,
                         id<MTLBuffer> Y, uint32_t y_off_f32,
                         uint32_t N, uint32_t C, uint32_t is_rms, float eps) {
    vis_mtl_norm_args a = { N, C, C, C, W ? 1u : 0u, B ? 1u : 0u, is_rms, eps };
    [enc setComputePipelineState:vc->p_norm];
    [enc setBuffer:X offset:(NSUInteger)x_off_f32 * sizeof(float) atIndex:0];
    [enc setBuffer:(W ? W : vc->dummy) offset:0 atIndex:1];
    [enc setBuffer:(B ? B : vc->dummy) offset:0 atIndex:2];
    [enc setBuffer:Y offset:(NSUInteger)y_off_f32 * sizeof(float) atIndex:3];
    [enc setBytes:&a length:sizeof(a) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void vis_enc_act_unary(gpu_vision_ctx *vc, id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> buf, uint32_t n_elems, uint32_t act_kind) {
    [enc setComputePipelineState:vc->p_act_unary];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBuffer:buf offset:0 atIndex:1];
    [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
    [enc setBytes:&act_kind length:sizeof(act_kind) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((n_elems + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static bool vis_prepare_tables(gpu_vision_ctx *vc, const runner_vision_model *vm, int gh, int gw) {
    if (vc->cached_gh == gh && vc->cached_gw == gw) return true;

    const int np    = gh * gw;
    const int cls_n = vm->has_cls ? 1 : 0;
    const int nt    = np + cls_n;
    const int hd    = vm->head_dim;
    const int half  = hd / 2;
    const int qtr   = hd / 4;
    const float theta = (vm->rope_theta > 0.0f) ? vm->rope_theta : 10000.0f;

    if (!vis_ensure_buf(vc->dev, &vc->b_rope_cos, (size_t)nt * (size_t)hd * sizeof(float)) ||
        !vis_ensure_buf(vc->dev, &vc->b_rope_sin, (size_t)nt * (size_t)hd * sizeof(float)) ||
        !vis_ensure_buf(vc->dev, &vc->b_rope_map, (size_t)hd * sizeof(int32_t)) ||
        !vis_ensure_buf(vc->dev, &vc->b_seg_id,   (size_t)nt * sizeof(int32_t))) {
        return false;
    }

    float   *cos_t = (float *)vc->b_rope_cos.contents;
    float   *sin_t = (float *)vc->b_rope_sin.contents;
    int32_t *rmap  = (int32_t *)vc->b_rope_map.contents;
    int32_t *seg   = (int32_t *)vc->b_seg_id.contents;
    memset(rmap, 0, (size_t)hd * sizeof(int32_t));
    memset(seg,  0, (size_t)nt * sizeof(int32_t));

    if (cls_n) {
        for (int d = 0; d < hd; d++) {
            cos_t[d] = 1.0f;
            sin_t[d] = 0.0f;
        }
    }

    if (vm->kind == RUNNER_VIS_INKLING2V) {
        // 2D view_as_complex interleaved pairs (2k, 2k+1), 1-indexed (px + 1, py + 1),
        // x in [0..half-1], y in [half..hd-1], tokens in 2x2 merge_order = 1
        for (int k = 0; k < half; k++) {
            rmap[2 * k]     = -(2 * k + 2);
            rmap[2 * k + 1] = +(2 * k + 1);
        }
        const int mw = gw / 2;
        for (int idx = 0; idx < np; idx++) {
            int blk = idx >> 2, sub = idx & 3;
            int py = (blk / mw) * 2 + (sub >> 1);
            int px = (blk % mw) * 2 + (sub & 1);
            float *ct = cos_t + (size_t)(idx + cls_n) * (size_t)hd;
            float *st = sin_t + (size_t)(idx + cls_n) * (size_t)hd;
            for (int k = 0; k < qtr; k++) {
                float freq = powf(theta, -(float)(2 * k) / (float)half);
                float ax = (float)(px + 1) * freq;
                float ay = (float)(py + 1) * freq;
                ct[2 * k]            = ct[2 * k + 1]            = cosf(ax);
                st[2 * k]            = st[2 * k + 1]            = sinf(ax);
                ct[half + 2 * k]     = ct[half + 2 * k + 1]     = cosf(ay);
                st[half + 2 * k]     = st[half + 2 * k + 1]     = sinf(ay);
            }
        }
    } else if (vm->kind == RUNNER_VIS_QWEN3VL) {
        // 2D NeoX half-split (d, d + half), 0-indexed (py, px) in 2x2 merge_order = 1,
        // y in [0..qtr-1] & [half..half+qtr-1], x in [qtr..half-1] & [half+qtr..hd-1]
        for (int d = 0; d < half; d++) {
            rmap[d]        = -(d + half + 1);
            rmap[d + half] = +(d + 1);
        }
        const int mw = gw / 2;
        for (int idx = 0; idx < np; idx++) {
            int blk = idx >> 2, sub = idx & 3;
            int py = (blk / mw) * 2 + (sub >> 1);
            int px = (blk % mw) * 2 + (sub & 1);
            float *ct = cos_t + (size_t)idx * (size_t)hd;
            float *st = sin_t + (size_t)idx * (size_t)hd;
            for (int k = 0; k < qtr; k++) {
                float freq = powf(theta, -(float)(2 * k) / (float)half);
                float ay = (float)py * freq;
                float ax = (float)px * freq;
                ct[k]       = ct[half + k]       = cosf(ay);
                st[k]       = st[half + k]       = sinf(ay);
                ct[qtr + k] = ct[half + qtr + k] = cosf(ax);
                st[qtr + k] = st[half + qtr + k] = sinf(ax);
            }
        }
    } else if (vm->kind == RUNNER_VIS_PIXTRAL) {
        // Pixtral 2D pairwise adjacent RoPE (2k, 2k+1) matching Tekken/GGUF attn_q/attn_k,
        // 0-indexed raster (py, px): even freqs theta^(-4k/hd) for H in [0..half-1],
        // odd freqs theta^(-(4k+2)/hd) for W in [half..hd-1]
        for (int k = 0; k < half; k++) {
            rmap[2 * k]     = -(2 * k + 2);
            rmap[2 * k + 1] = +(2 * k + 1);
        }
        for (int idx = 0; idx < np; idx++) {
            int py = idx / gw;
            int px = idx % gw;
            float *ct = cos_t + (size_t)idx * (size_t)hd;
            float *st = sin_t + (size_t)idx * (size_t)hd;
            for (int k = 0; k < qtr; k++) {
                float fh = powf(theta, -(float)(4 * k) / (float)hd);
                float fw = powf(theta, -(float)(4 * k + 2) / (float)hd);
                float ay = (float)py * fh;
                float ax = (float)px * fw;
                ct[2 * k]        = ct[2 * k + 1]        = cosf(ay);
                st[2 * k]        = st[2 * k + 1]        = sinf(ay);
                ct[half + 2 * k] = ct[half + 2 * k + 1] = cosf(ax);
                st[half + 2 * k] = st[half + 2 * k + 1] = sinf(ax);
            }
        }
    } else if (vm->kind == RUNNER_VIS_MUSE15) {
        // 2D pairwise adjacent RoPE (2k, 2k+1) matching GGUF attn_q/attn_k permutation,
        // 1-indexed raster (px + 1, py + 1): W in [0..half-1], H in [half..hd-1],
        // plus 32x32 window segment IDs for 3x window + 1x full attention layers.
        const int wside = (vc->pos_base_h > 0u) ? (int)vc->pos_base_h : 32;
        const int nwh   = (gh + wside - 1) / wside;
        const int nww   = (gw + wside - 1) / wside;
        vc->n_win_segs  = nwh * nww;
        for (int k = 0; k < half; k++) {
            rmap[2 * k]     = -(2 * k + 2);
            rmap[2 * k + 1] = +(2 * k + 1);
        }
        for (int idx = 0; idx < np; idx++) {
            int py = idx / gw;
            int px = idx % gw;
            seg[idx] = (py / wside) * nww + (px / wside);
            float *ct = cos_t + (size_t)idx * (size_t)hd;
            float *st = sin_t + (size_t)idx * (size_t)hd;
            for (int k = 0; k < qtr; k++) {
                float freq = powf(theta, -(float)(2 * k) / (float)half);
                float ax = (float)(px + 1) * freq;
                float ay = (float)(py + 1) * freq;
                ct[2 * k]        = ct[2 * k + 1]        = cosf(ax);
                st[2 * k]        = st[2 * k + 1]        = sinf(ax);
                ct[half + 2 * k] = ct[half + 2 * k + 1] = cosf(ay);
                st[half + 2 * k] = st[half + 2 * k + 1] = sinf(ay);
            }
        }
    } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
        // MoonViT-V2 Rope2DPosEmbRepeated: 0-indexed raster (px=col, py=row),
        // interleaved complex pairs cat([x_cis, y_cis], dim=-1) at freq theta^(-4k/hd).
        for (int k = 0; k < half; k++) {
            rmap[2 * k]     = -(2 * k + 2);
            rmap[2 * k + 1] = +(2 * k + 1);
        }
        for (int idx = 0; idx < np; idx++) {
            int py = idx / gw;
            int px = idx % gw;
            float *ct = cos_t + (size_t)idx * (size_t)hd;
            float *st = sin_t + (size_t)idx * (size_t)hd;
            for (int k = 0; k < qtr; k++) {
                float freq = powf(theta, -(float)(4 * k) / (float)hd);
                float ax = (float)px * freq;
                float ay = (float)py * freq;
                ct[4 * k + 0] = ct[4 * k + 1] = cosf(ax);
                st[4 * k + 0] = st[4 * k + 1] = sinf(ax);
                ct[4 * k + 2] = ct[4 * k + 3] = cosf(ay);
                st[4 * k + 2] = st[4 * k + 3] = sinf(ay);
            }
        }
    }

    vc->cached_gh = gh;
    vc->cached_gw = gw;
    return true;
}

gpu_vision_ctx *gpu_vision_init(const runner_vision_model *vm) {
    @autoreleasepool {
        if (!vm) return NULL;
        if (vm->kind != RUNNER_VIS_INKLING2V &&
            vm->kind != RUNNER_VIS_QWEN3VL   &&
            vm->kind != RUNNER_VIS_PIXTRAL   &&
            vm->kind != RUNNER_VIS_MUSE15    &&
            vm->kind != RUNNER_VIS_KIMI_K3) {
            return NULL;
        }
        const int qkv_d = vm->qkv_dim > 0 ? vm->qkv_dim : (vm->n_heads * vm->head_dim);
        if (vm->n_layers <= 0 || vm->n_layers > RUNNER_VISION_MAX_BLOCKS ||
            vm->n_embd <= 0 || qkv_d <= 0 || vm->n_heads <= 0 ||
            vm->head_dim <= 0 || vm->head_dim > 128 ||
            qkv_d != vm->n_heads * vm->head_dim ||
            vm->n_ff <= 0 || vm->proj_dim <= 0 || vm->patch_size <= 0 ||
            vm->spatial_merge <= 0 || !vm->patch_embd_w) {
            return NULL;
        }

        f16_init();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;

        gpu_vision_ctx *vc = (gpu_vision_ctx *)calloc(1, sizeof(gpu_vision_ctx));
        if (!vc) {
            [dev release];
            return NULL;
        }
        vc->dev      = dev;
        vc->n_layers = vm->n_layers;
        vc->queue    = [dev newCommandQueue];
        vc->lib      = vis_compile_library(dev, &vc->use_mpp);
        vc->dummy    = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (!vc->queue || !vc->lib || !vc->dummy) {
            gpu_vision_free(vc);
            return NULL;
        }
        memset(vc->dummy.contents, 0, 256);

        vc->p_linear        = vis_make_pso(dev, vc->lib, "k_vis_linear_f32");
        vc->p_linear_bwd_x  = vis_make_pso(dev, vc->lib, "k_vis_linear_bwd_x_f32");
        vc->p_flash_attn    = vis_make_pso(dev, vc->lib, "k_vis_flash_attn");
        vc->p_norm          = vis_make_pso(dev, vc->lib, "k_vis_norm_f32");
        vc->p_rope_2d       = vis_make_pso(dev, vc->lib, "k_vis_rope_2d");
        vc->p_act_unary     = vis_make_pso(dev, vc->lib, "k_vis_act_unary");
        vc->p_act_gated     = vis_make_pso(dev, vc->lib, "k_vis_act_gated");
        vc->p_im2col        = vis_make_pso(dev, vc->lib, "k_vis_im2col_patch");
        vc->p_add_pos_2d    = vis_make_pso(dev, vc->lib, "k_vis_add_pos_emb_2d");
        vc->p_spatial_merge = vis_make_pso(dev, vc->lib, "k_vis_spatial_merge");
        vc->p_copy_f32      = vis_make_pso(dev, vc->lib, "k_vis_copy_f32");
        if (!vc->p_linear || !vc->p_linear_bwd_x || !vc->p_flash_attn || !vc->p_norm ||
            !vc->p_rope_2d || !vc->p_act_unary || !vc->p_act_gated || !vc->p_im2col ||
            !vc->p_add_pos_2d || !vc->p_spatial_merge || !vc->p_copy_f32) {
            gpu_vision_free(vc);
            return NULL;
        }

        const uint32_t D = (uint32_t)vm->n_embd;
        if (vm->has_cls) {
            if (!vm->class_embd) {
                gpu_vision_free(vc);
                return NULL;
            }
            vc->b_cls = vis_upload_vec_f32(vc, vm->class_embd);
            if (!vc->b_cls) {
                gpu_vision_free(vc);
                return NULL;
            }
            if (vm->class_pos_embd) {
                id<MTLBuffer> cp = vis_upload_vec_f32(vc, vm->class_pos_embd);
                if (vc->n_vec_map > 0 && vc->vec_map[vc->n_vec_map - 1].buf == cp) {
                    vc->n_vec_map--;
                }
                if (!cp) {
                    gpu_vision_free(vc);
                    return NULL;
                }
                float *dst = (float *)vc->b_cls.contents;
                const float *src = (const float *)cp.contents;
                for (uint32_t d = 0; d < D; d++) dst[d] += src[d];
                [cp release];
            }
        }

        if (!vis_upload_patch_sum(dev, vm->patch_embd_w, vm->patch_embd_w1, &vc->w_patch)) {
            gpu_vision_free(vc);
            return NULL;
        }
        vc->b_patch = vis_upload_vec_f32(vc, vm->patch_embd_b);

        if (vm->pos_embd_w) {
            size_t n_pos_tot = vis_tensor_numel(vm->pos_embd_w);
            if (n_pos_tot == 0 || (n_pos_tot % (size_t)D) != 0) {
                gpu_vision_free(vc);
                return NULL;
            }
            size_t n_pos = n_pos_tot / (size_t)D;
            uint32_t side = (uint32_t)(sqrt((double)n_pos) + 0.5);
            if ((size_t)side * (size_t)side != n_pos) {
                gpu_vision_free(vc);
                return NULL;
            }
            vc->b_pos_emb  = vis_upload_vec_f32(vc, vm->pos_embd_w);
            vc->pos_base_h = side;
            vc->pos_base_w = side;
            if (!vc->b_pos_emb) {
                gpu_vision_free(vc);
                return NULL;
            }
        }

        #define VIS_UPLOAD_VEC(src_t, dst_b) do { \
            (dst_b) = vis_upload_vec_f32(vc, (src_t)); \
            if ((src_t) != NULL && !(dst_b)) { gpu_vision_free(vc); return NULL; } \
        } while (0)

        VIS_UPLOAD_VEC(vm->pre_ln_w,        vc->b_pre_ln_w);
        VIS_UPLOAD_VEC(vm->pre_ln_b,        vc->b_pre_ln_b);
        VIS_UPLOAD_VEC(vm->post_ln_w,       vc->b_post_ln_w);
        VIS_UPLOAD_VEC(vm->post_ln_b,       vc->b_post_ln_b);
        VIS_UPLOAD_VEC(vm->mm_input_norm_w, vc->b_mm_in_norm_w);
        VIS_UPLOAD_VEC(vm->mm_post_norm_w,  vc->b_mm_post_norm_w);

        if (!vis_upload_mat(dev, vm->mm_patch_merger_w, &vc->w_mm_merger) ||
            !vis_upload_mat(dev, vm->mm0_w, &vc->w_mm0) ||
            !vis_upload_mat(dev, vm->mm1_w, &vc->w_mm1) ||
            !vis_upload_mat(dev, vm->mm2_w, &vc->w_mm2)) {
            gpu_vision_free(vc);
            return NULL;
        }
        VIS_UPLOAD_VEC(vm->mm0_b, vc->b_mm0);
        VIS_UPLOAD_VEC(vm->mm1_b, vc->b_mm1);
        VIS_UPLOAD_VEC(vm->mm2_b, vc->b_mm2);

        for (int l = 0; l < vm->n_layers; l++) {
            const runner_vision_block *sb = &vm->blocks[l];
            vis_mtl_block *db = &vc->blocks[l];
            VIS_UPLOAD_VEC(sb->ln1_w, db->ln1_w);
            VIS_UPLOAD_VEC(sb->ln1_b, db->ln1_b);
            VIS_UPLOAD_VEC(sb->ln2_w, db->ln2_w);
            VIS_UPLOAD_VEC(sb->ln2_b, db->ln2_b);
            VIS_UPLOAD_VEC(sb->ls1_w, db->ls1_w);
            VIS_UPLOAD_VEC(sb->ls2_w, db->ls2_w);

            if (!vis_upload_mat(dev, sb->attn_qkv_w, &db->attn_qkv_w) ||
                !vis_upload_mat(dev, sb->attn_q_w,   &db->attn_q_w)   ||
                !vis_upload_mat(dev, sb->attn_k_w,   &db->attn_k_w)   ||
                !vis_upload_mat(dev, sb->attn_v_w,   &db->attn_v_w)   ||
                !vis_upload_mat(dev, sb->attn_out_w, &db->attn_out_w) ||
                !vis_upload_mat(dev, sb->ffn_gate_w, &db->ffn_gate_w) ||
                !vis_upload_mat(dev, sb->ffn_up_w,   &db->ffn_up_w)   ||
                !vis_upload_mat(dev, sb->ffn_down_w, &db->ffn_down_w)) {
                gpu_vision_free(vc);
                return NULL;
            }
            VIS_UPLOAD_VEC(sb->attn_qkv_b, db->attn_qkv_b);
            VIS_UPLOAD_VEC(sb->attn_q_b,   db->attn_q_b);
            VIS_UPLOAD_VEC(sb->attn_k_b,   db->attn_k_b);
            VIS_UPLOAD_VEC(sb->attn_v_b,   db->attn_v_b);
            VIS_UPLOAD_VEC(sb->attn_out_b, db->attn_out_b);
            VIS_UPLOAD_VEC(sb->ffn_gate_b, db->ffn_gate_b);
            VIS_UPLOAD_VEC(sb->ffn_up_b,   db->ffn_up_b);
            VIS_UPLOAD_VEC(sb->ffn_down_b, db->ffn_down_b);
        }
        #undef VIS_UPLOAD_VEC

        return vc;
    }
}

void gpu_vision_free(gpu_vision_ctx *vc) {
    @autoreleasepool {
        if (!vc) return;

        for (int l = 0; l < vc->n_layers; l++) {
            vis_mtl_block *db = &vc->blocks[l];
            vis_release_buf(&db->ln1_w);
            vis_release_buf(&db->ln1_b);
            vis_release_buf(&db->ln2_w);
            vis_release_buf(&db->ln2_b);
            vis_release_buf(&db->ls1_w);
            vis_release_buf(&db->ls2_w);
            vis_release_buf(&db->attn_qkv_w.buf);
            vis_release_buf(&db->attn_qkv_b);
            vis_release_buf(&db->attn_q_w.buf);
            vis_release_buf(&db->attn_q_b);
            vis_release_buf(&db->attn_k_w.buf);
            vis_release_buf(&db->attn_k_b);
            vis_release_buf(&db->attn_v_w.buf);
            vis_release_buf(&db->attn_v_b);
            vis_release_buf(&db->attn_out_w.buf);
            vis_release_buf(&db->attn_out_b);
            vis_release_buf(&db->ffn_gate_w.buf);
            vis_release_buf(&db->ffn_gate_b);
            vis_release_buf(&db->ffn_up_w.buf);
            vis_release_buf(&db->ffn_up_b);
            vis_release_buf(&db->ffn_down_w.buf);
            vis_release_buf(&db->ffn_down_b);
        }

        vis_release_buf(&vc->b_cls);
        vis_release_buf(&vc->w_patch.buf);
        vis_release_buf(&vc->b_patch);
        vis_release_buf(&vc->b_pos_emb);
        vis_release_buf(&vc->b_pre_ln_w);
        vis_release_buf(&vc->b_pre_ln_b);
        vis_release_buf(&vc->b_post_ln_w);
        vis_release_buf(&vc->b_post_ln_b);
        vis_release_buf(&vc->b_mm_in_norm_w);
        vis_release_buf(&vc->b_mm_post_norm_w);
        vis_release_buf(&vc->w_mm_merger.buf);
        vis_release_buf(&vc->w_mm0.buf);
        vis_release_buf(&vc->b_mm0);
        vis_release_buf(&vc->w_mm1.buf);
        vis_release_buf(&vc->b_mm1);
        vis_release_buf(&vc->w_mm2.buf);
        vis_release_buf(&vc->b_mm2);

        vis_release_buf(&vc->b_rope_cos);
        vis_release_buf(&vc->b_rope_sin);
        vis_release_buf(&vc->b_rope_map);
        vis_release_buf(&vc->b_seg_id);

        vis_clear_lora(vc, true);
        vis_release_buf(&vc->s_train_in);
        vis_release_buf(&vc->s_train_out);

        vis_release_buf(&vc->s_chw);
        vis_release_buf(&vc->s_patches);
        vis_release_buf(&vc->s_h);
        vis_release_buf(&vc->s_u);
        vis_release_buf(&vc->s_qkv);
        vis_release_buf(&vc->s_q);
        vis_release_buf(&vc->s_k);
        vis_release_buf(&vc->s_v);
        vis_release_buf(&vc->s_attn_out);
        vis_release_buf(&vc->s_ff);
        vis_release_buf(&vc->s_ff2);
        vis_release_buf(&vc->s_merged);
        vis_release_buf(&vc->s_mm0);
        vis_release_buf(&vc->s_mm1);
        vis_release_buf(&vc->s_out);
        vis_release_buf(&vc->dummy);

        vis_release_pso(&vc->p_linear);
        vis_release_pso(&vc->p_linear_bwd_x);
        vis_release_pso(&vc->p_flash_attn);
        vis_release_pso(&vc->p_norm);
        vis_release_pso(&vc->p_rope_2d);
        vis_release_pso(&vc->p_act_unary);
        vis_release_pso(&vc->p_act_gated);
        vis_release_pso(&vc->p_im2col);
        vis_release_pso(&vc->p_add_pos_2d);
        vis_release_pso(&vc->p_spatial_merge);
        vis_release_pso(&vc->p_copy_f32);

        if (vc->lib)   [vc->lib release];
        if (vc->queue) [vc->queue release];
        if (vc->dev)   [vc->dev release];
        free(vc);
    }
}

bool gpu_vision_encode(gpu_vision_ctx *vc, const runner_vision_model *vm,
                       const float *chw, int img_h, int img_w,
                       runner_vision_embed *out) {
    @autoreleasepool {
        if (!vc || !vm || !chw || !out || img_h <= 0 || img_w <= 0) return false;
        const int ps = vm->patch_size;
        const int sm = vm->spatial_merge;
        if ((img_h % (ps * sm)) != 0 || (img_w % (ps * sm)) != 0) return false;

        const int gh       = img_h / ps;
        const int gw       = img_w / ps;
        const int mh       = gh / sm;
        const int mw       = gw / sm;
        const int np       = gh * gw;
        const int cls_n    = vm->has_cls ? 1 : 0;
        const int nt       = np + cls_n;
        const int n_merged = mh * mw;

        const uint32_t D         = (uint32_t)vm->n_embd;
        const uint32_t QD        = (uint32_t)(vm->qkv_dim > 0 ? vm->qkv_dim : (vm->n_heads * vm->head_dim));
        const uint32_t heads     = (uint32_t)vm->n_heads;
        const uint32_t hd        = (uint32_t)vm->head_dim;
        const uint32_t FF        = (uint32_t)vm->n_ff;
        const uint32_t proj_dim  = (uint32_t)vm->proj_dim;
        const uint32_t patch_dim = 3u * (uint32_t)ps * (uint32_t)ps;
        const uint32_t merge_dim = (uint32_t)(sm * sm) * D;
        const uint32_t is_rms    = vm->use_rms_norm ? 1u : 0u;
        const float    eps       = vm->ln_eps;

        if (vc->w_patch.n_in != patch_dim || vc->w_patch.n_out != D) return false;
        if (!vis_prepare_tables(vc, vm, gh, gw)) return false;

#ifdef RUNNER_VISION_HAS_LORA
        const size_t max_lora_N = (nt > n_merged) ? (size_t)nt : (size_t)n_merged;
        if (!vis_sync_lora(vc, vm, max_lora_N)) return false;
#endif

        const size_t chw_bytes = 3u * (size_t)img_h * (size_t)img_w * sizeof(float);
        uint32_t mm0_dim = vc->w_mm0.buf ? vc->w_mm0.n_out :
                           (vc->w_mm_merger.buf ? vc->w_mm_merger.n_out : merge_dim);
        uint32_t mm1_dim = vc->w_mm1.buf ? vc->w_mm1.n_out : mm0_dim;

        if (!vis_ensure_buf(vc->dev, &vc->s_chw,      chw_bytes) ||
            !vis_ensure_buf(vc->dev, &vc->s_patches,  (size_t)np * patch_dim * sizeof(float)) ||
            !vis_ensure_buf(vc->dev, &vc->s_h,        (size_t)nt * D * sizeof(float)) ||
            !vis_ensure_buf(vc->dev, &vc->s_u,        (size_t)nt * D * sizeof(float)) ||
            !vis_ensure_buf(vc->dev, &vc->s_attn_out, (size_t)nt * QD * sizeof(float)) ||
            !vis_ensure_buf(vc->dev, &vc->s_ff,       (size_t)nt * FF * sizeof(float)) ||
            !vis_ensure_buf(vc->dev, &vc->s_merged,   (size_t)n_merged * merge_dim * sizeof(float)) ||
            !vis_ensure_buf(vc->dev, &vc->s_mm0,      (size_t)n_merged * mm0_dim * sizeof(float)) ||
            !vis_ensure_buf(vc->dev, &vc->s_mm1,      (size_t)n_merged * mm1_dim * sizeof(float)) ||
            !vis_ensure_buf(vc->dev, &vc->s_out,      (size_t)n_merged * proj_dim * sizeof(float))) {
            return false;
        }

        const bool has_fused_qkv = (vc->blocks[0].attn_qkv_w.buf != nil);
        if (has_fused_qkv) {
            if (!vis_ensure_buf(vc->dev, &vc->s_qkv, (size_t)nt * 3u * QD * sizeof(float))) return false;
        } else {
            if (!vis_ensure_buf(vc->dev, &vc->s_q, (size_t)nt * QD * sizeof(float)) ||
                !vis_ensure_buf(vc->dev, &vc->s_k, (size_t)nt * QD * sizeof(float)) ||
                !vis_ensure_buf(vc->dev, &vc->s_v, (size_t)nt * QD * sizeof(float))) {
                return false;
            }
        }
        if (vc->blocks[0].ffn_gate_w.buf != nil) {
            if (!vis_ensure_buf(vc->dev, &vc->s_ff2, (size_t)nt * FF * sizeof(float))) return false;
        }

        memcpy(vc->s_chw.contents, chw, chw_bytes);

        id<MTLCommandBuffer> cb = [vc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) return false;

        const uint32_t merge_ord = (vm->kind == RUNNER_VIS_INKLING2V || vm->kind == RUNNER_VIS_QWEN3VL) ? 1u : 0u;
        const uint32_t h_pat_off = (uint32_t)cls_n * D;

        // 1. Optional CLS row 0
        if (cls_n) {
            [enc setComputePipelineState:vc->p_copy_f32];
            [enc setBuffer:vc->b_cls offset:0 atIndex:0];
            [enc setBuffer:vc->s_h offset:0 atIndex:1];
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2. Patch extraction (im2col) + linear patch projection
        {
            vis_mtl_im2col_args ia = {
                3u, 1u, (uint32_t)img_h, (uint32_t)img_w,
                1u, (uint32_t)ps, (uint32_t)ps, merge_ord
            };
            uint32_t tf0 = 0u;
            [enc setComputePipelineState:vc->p_im2col];
            [enc setBuffer:vc->s_chw offset:0 atIndex:0];
            [enc setBuffer:vc->s_patches offset:0 atIndex:1];
            [enc setBytes:&ia length:sizeof(ia) atIndex:2];
            [enc setBytes:&tf0 length:sizeof(tf0) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((patch_dim + 31u) / 32u, ((uint32_t)np + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            vis_enc_linear(vc, enc, &vc->w_patch, vc->s_patches, 0u, patch_dim,
                           vc->b_patch, nil, vc->s_h, h_pat_off, D, (uint32_t)np, 0u);
        }

        // 3. Optional 2D bilinear position embedding + pre-LayerNorm / pre-RMSNorm
        if (vc->b_pos_emb) {
            uint32_t align_c   = (vm->kind == RUNNER_VIS_QWEN3VL) ? 1u : 0u;
            uint32_t zero_pad  = (vm->kind == RUNNER_VIS_MUSE15)  ? 1u : 0u;
            uint32_t muse_swap = (vm->kind == RUNNER_VIS_MUSE15 &&
                                  strcmp(vm->proj_type, "muse-glimmer") == 0) ? 1u : 0u;
            vis_mtl_pos2d_args pa = {
                (uint32_t)gh, (uint32_t)gw, D,
                vc->pos_base_h, vc->pos_base_w, align_c, merge_ord, zero_pad, muse_swap
            };
            [enc setComputePipelineState:vc->p_add_pos_2d];
            [enc setBuffer:vc->s_h offset:(NSUInteger)h_pat_off * sizeof(float) atIndex:0];
            [enc setBuffer:vc->b_pos_emb offset:0 atIndex:1];
            [enc setBytes:&pa length:sizeof(pa) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((D + 31u) / 32u, ((uint32_t)np + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
        if (vc->b_pre_ln_w) {
            vis_enc_norm(vc, enc, vc->s_h, 0u, vc->b_pre_ln_w, vc->b_pre_ln_b,
                         vc->s_h, 0u, (uint32_t)nt, D, is_rms, eps);
        }

        // 4. ViT transformer blocks
        const float attn_scale = 1.0f / sqrtf((float)hd);
        const uint32_t vit_act = (vm->kind == RUNNER_VIS_QWEN3VL ||
                                  vm->kind == RUNNER_VIS_KIMI_K3) ? 1u : 0u;

        for (int l = 0; l < vc->n_layers; l++) {
            const vis_mtl_block *blk = &vc->blocks[l];
            uint32_t use_seg = 0u;
            if (vm->kind == RUNNER_VIS_MUSE15 && vc->n_win_segs > 1) {
                bool is_full = (((l + 1) % 4) == 0) || (l == vc->n_layers - 1);
                if (!is_full) use_seg = 1u;
            }

            vis_enc_norm(vc, enc, vc->s_h, 0u, blk->ln1_w, blk->ln1_b,
                         vc->s_u, 0u, (uint32_t)nt, D, is_rms, eps);

            if (blk->attn_qkv_w.buf) {
                vis_enc_linear(vc, enc, &blk->attn_qkv_w, vc->s_u, 0u, D,
                               blk->attn_qkv_b, nil, vc->s_qkv, 0u, 3u * QD, (uint32_t)nt, 0u);

                vis_mtl_rope_args rq = { (uint32_t)nt, heads, hd, 3u * QD, hd, 0u };
                vis_mtl_rope_args rk = { (uint32_t)nt, heads, hd, 3u * QD, hd, QD };
                [enc setComputePipelineState:vc->p_rope_2d];
                [enc setBuffer:vc->s_qkv offset:0 atIndex:0];
                [enc setBuffer:vc->b_rope_cos offset:0 atIndex:1];
                [enc setBuffer:vc->b_rope_sin offset:0 atIndex:2];
                [enc setBuffer:vc->b_rope_map offset:0 atIndex:3];
                [enc setBytes:&rq length:sizeof(rq) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(heads, (uint32_t)nt, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setBytes:&rk length:sizeof(rk) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(heads, (uint32_t)nt, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                vis_mtl_fa_args fa = {
                    (uint32_t)nt, heads, heads, hd,
                    3u * QD, 3u * QD, QD, hd, hd,
                    0u, QD, 2u * QD,
                    0u, 0u, 0u, 0u, attn_scale
                };
                [enc setComputePipelineState:vc->p_flash_attn];
                [enc setBuffer:vc->s_qkv offset:0 atIndex:0];
                [enc setBuffer:vc->s_qkv offset:0 atIndex:1];
                [enc setBuffer:vc->s_qkv offset:0 atIndex:2];
                [enc setBuffer:vc->b_seg_id offset:0 atIndex:3];
                [enc setBuffer:vc->dummy offset:0 atIndex:4];
                [enc setBuffer:vc->dummy offset:0 atIndex:5];
                [enc setBuffer:vc->s_attn_out offset:0 atIndex:6];
                [enc setBytes:&fa length:sizeof(fa) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(heads, ((uint32_t)nt + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                vis_enc_linear(vc, enc, &blk->attn_q_w, vc->s_u, 0u, D,
                               blk->attn_q_b, nil, vc->s_q, 0u, QD, (uint32_t)nt, 0u);
                vis_enc_linear(vc, enc, &blk->attn_k_w, vc->s_u, 0u, D,
                               blk->attn_k_b, nil, vc->s_k, 0u, QD, (uint32_t)nt, 0u);
                vis_enc_linear(vc, enc, &blk->attn_v_w, vc->s_u, 0u, D,
                               blk->attn_v_b, nil, vc->s_v, 0u, QD, (uint32_t)nt, 0u);

                vis_mtl_rope_args ra = { (uint32_t)nt, heads, hd, QD, hd, 0u };
                [enc setComputePipelineState:vc->p_rope_2d];
                [enc setBuffer:vc->s_q offset:0 atIndex:0];
                [enc setBuffer:vc->b_rope_cos offset:0 atIndex:1];
                [enc setBuffer:vc->b_rope_sin offset:0 atIndex:2];
                [enc setBuffer:vc->b_rope_map offset:0 atIndex:3];
                [enc setBytes:&ra length:sizeof(ra) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(heads, (uint32_t)nt, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setBuffer:vc->s_k offset:0 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(heads, (uint32_t)nt, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                vis_mtl_fa_args fa = {
                    (uint32_t)nt, heads, heads, hd,
                    QD, QD, QD, hd, hd,
                    0u, 0u, 0u,
                    use_seg, 0u, 0u, 0u, attn_scale
                };
                [enc setComputePipelineState:vc->p_flash_attn];
                [enc setBuffer:vc->s_q offset:0 atIndex:0];
                [enc setBuffer:vc->s_k offset:0 atIndex:1];
                [enc setBuffer:vc->s_v offset:0 atIndex:2];
                [enc setBuffer:vc->b_seg_id offset:0 atIndex:3];
                [enc setBuffer:vc->dummy offset:0 atIndex:4];
                [enc setBuffer:vc->dummy offset:0 atIndex:5];
                [enc setBuffer:vc->s_attn_out offset:0 atIndex:6];
                [enc setBytes:&fa length:sizeof(fa) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(heads, ((uint32_t)nt + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            vis_enc_linear(vc, enc, &blk->attn_out_w, vc->s_attn_out, 0u, QD,
                           blk->attn_out_b, blk->ls1_w, vc->s_h, 0u, D, (uint32_t)nt, 1u);

            vis_enc_norm(vc, enc, vc->s_h, 0u, blk->ln2_w, blk->ln2_b,
                         vc->s_u, 0u, (uint32_t)nt, D, is_rms, eps);

            if (blk->ffn_gate_w.buf) {
                vis_enc_linear(vc, enc, &blk->ffn_gate_w, vc->s_u, 0u, D,
                               blk->ffn_gate_b, nil, vc->s_ff, 0u, FF, (uint32_t)nt, 0u);
                vis_enc_linear(vc, enc, &blk->ffn_up_w, vc->s_u, 0u, D,
                               blk->ffn_up_b, nil, vc->s_ff2, 0u, FF, (uint32_t)nt, 0u);
                vis_mtl_gated_args ga = { (uint32_t)nt, FF, FF, FF, 0u, 0u, 1u, 3u };
                [enc setComputePipelineState:vc->p_act_gated];
                [enc setBuffer:vc->s_ff offset:0 atIndex:0];
                [enc setBuffer:vc->s_ff2 offset:0 atIndex:1];
                [enc setBuffer:vc->s_ff offset:0 atIndex:2];
                [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((FF + 31u) / 32u, ((uint32_t)nt + 7u) / 8u, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            } else {
                vis_enc_linear(vc, enc, &blk->ffn_up_w, vc->s_u, 0u, D,
                               blk->ffn_up_b, nil, vc->s_ff, 0u, FF, (uint32_t)nt, 0u);
                vis_enc_act_unary(vc, enc, vc->s_ff, (uint32_t)nt * FF, vit_act);
            }

            vis_enc_linear(vc, enc, &blk->ffn_down_w, vc->s_ff, 0u, FF,
                           blk->ffn_down_b, blk->ls2_w, vc->s_h, 0u, D, (uint32_t)nt, 1u);
        }

        // 5. Family-exact post-norm, 2x2 spatial merger, and multimodal projector
        if (vm->kind == RUNNER_VIS_INKLING2V) {
            id<MTLBuffer> pat_src = vc->s_h;
            uint32_t pat_off = h_pat_off;
            if (vc->b_post_ln_w) {
                vis_enc_norm(vc, enc, vc->s_h, h_pat_off, vc->b_post_ln_w, vc->b_post_ln_b,
                             vc->s_u, 0u, (uint32_t)np, D, is_rms, eps);
                pat_src = vc->s_u;
                pat_off = 0u;
            }
            vis_enc_linear(vc, enc, &vc->w_mm1, pat_src, pat_off, merge_dim,
                           vc->b_mm1, nil, vc->s_mm1, 0u, mm1_dim, (uint32_t)n_merged, 0u);
            vis_enc_act_unary(vc, enc, vc->s_mm1, (uint32_t)n_merged * mm1_dim, 0u);
            vis_enc_linear(vc, enc, &vc->w_mm2, vc->s_mm1, 0u, mm1_dim,
                           vc->b_mm2, nil, vc->s_out, 0u, proj_dim, (uint32_t)n_merged, 0u);
        } else if (vm->kind == RUNNER_VIS_QWEN3VL) {
            vis_enc_norm(vc, enc, vc->s_h, 0u, vc->b_post_ln_w, vc->b_post_ln_b,
                         vc->s_u, 0u, (uint32_t)np, D, is_rms, eps);
            vis_enc_linear(vc, enc, &vc->w_mm0, vc->s_u, 0u, merge_dim,
                           vc->b_mm0, nil, vc->s_mm0, 0u, mm0_dim, (uint32_t)n_merged, 0u);
            vis_enc_act_unary(vc, enc, vc->s_mm0, (uint32_t)n_merged * mm0_dim, 0u);
            vis_enc_linear(vc, enc, &vc->w_mm2, vc->s_mm0, 0u, mm0_dim,
                           vc->b_mm2, nil, vc->s_out, 0u, proj_dim, (uint32_t)n_merged, 0u);
        } else if (vm->kind == RUNNER_VIS_PIXTRAL) {
            vis_enc_norm(vc, enc, vc->s_h, 0u, vc->b_mm_in_norm_w, nil,
                         vc->s_u, 0u, (uint32_t)np, D, 1u, eps);
            vis_mtl_merge_args ma = { 1u, (uint32_t)gh, (uint32_t)gw, D, (uint32_t)sm, 1u };
            [enc setComputePipelineState:vc->p_spatial_merge];
            [enc setBuffer:vc->s_u offset:0 atIndex:0];
            [enc setBuffer:vc->s_merged offset:0 atIndex:1];
            [enc setBytes:&ma length:sizeof(ma) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((merge_dim + 31u) / 32u, ((uint32_t)n_merged + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            vis_enc_linear(vc, enc, &vc->w_mm_merger, vc->s_merged, 0u, merge_dim,
                           nil, nil, vc->s_mm0, 0u, mm0_dim, (uint32_t)n_merged, 0u);
            vis_enc_linear(vc, enc, &vc->w_mm1, vc->s_mm0, 0u, mm0_dim,
                           vc->b_mm1, nil, vc->s_mm1, 0u, mm1_dim, (uint32_t)n_merged, 0u);
            vis_enc_act_unary(vc, enc, vc->s_mm1, (uint32_t)n_merged * mm1_dim, 1u);
            vis_enc_linear(vc, enc, &vc->w_mm2, vc->s_mm1, 0u, mm1_dim,
                           vc->b_mm2, nil, vc->s_out, 0u, proj_dim, (uint32_t)n_merged, 0u);
        } else if (vm->kind == RUNNER_VIS_MUSE15) {
            vis_enc_norm(vc, enc, vc->s_h, 0u, vc->b_post_ln_w, vc->b_post_ln_b,
                         vc->s_u, 0u, (uint32_t)np, D, is_rms, eps);
            vis_mtl_merge_args ma = { 1u, (uint32_t)gh, (uint32_t)gw, D, (uint32_t)sm, 1u };
            [enc setComputePipelineState:vc->p_spatial_merge];
            [enc setBuffer:vc->s_u offset:0 atIndex:0];
            [enc setBuffer:vc->s_merged offset:0 atIndex:1];
            [enc setBytes:&ma length:sizeof(ma) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((merge_dim + 31u) / 32u, ((uint32_t)n_merged + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            vis_enc_linear(vc, enc, &vc->w_mm0, vc->s_merged, 0u, merge_dim,
                           vc->b_mm0, nil, vc->s_mm0, 0u, mm0_dim, (uint32_t)n_merged, 0u);
            vis_enc_act_unary(vc, enc, vc->s_mm0, (uint32_t)n_merged * mm0_dim, 0u);
            vis_enc_linear(vc, enc, &vc->w_mm1, vc->s_mm0, 0u, mm0_dim,
                           vc->b_mm1, nil, vc->s_mm1, 0u, mm1_dim, (uint32_t)n_merged, 0u);
            vis_enc_act_unary(vc, enc, vc->s_mm1, (uint32_t)n_merged * mm1_dim, 0u);
            vis_enc_linear(vc, enc, &vc->w_mm2, vc->s_mm1, 0u, mm1_dim,
                           vc->b_mm2, nil, vc->s_out, 0u, proj_dim, (uint32_t)n_merged, 0u);
            vis_enc_norm(vc, enc, vc->s_out, 0u, nil, nil,
                         vc->s_out, 0u, (uint32_t)n_merged, proj_dim, 1u, 1e-5f);
        } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
            vis_enc_norm(vc, enc, vc->s_h, 0u, vc->b_post_ln_w, vc->b_post_ln_b,
                         vc->s_u, 0u, (uint32_t)np, D, is_rms, eps);
            vis_mtl_merge_args ma = { 1u, (uint32_t)gh, (uint32_t)gw, D, (uint32_t)sm, 0u };
            [enc setComputePipelineState:vc->p_spatial_merge];
            [enc setBuffer:vc->s_u offset:0 atIndex:0];
            [enc setBuffer:vc->s_merged offset:0 atIndex:1];
            [enc setBytes:&ma length:sizeof(ma) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((merge_dim + 31u) / 32u, ((uint32_t)n_merged + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            vis_enc_linear(vc, enc, &vc->w_mm0, vc->s_merged, 0u, merge_dim,
                           vc->b_mm0, nil, vc->s_mm0, 0u, mm0_dim, (uint32_t)n_merged, 0u);
            vis_enc_act_unary(vc, enc, vc->s_mm0, (uint32_t)n_merged * mm0_dim, 0u);
            vis_enc_linear(vc, enc, &vc->w_mm2, vc->s_mm0, 0u, mm0_dim,
                           vc->b_mm2, nil, vc->s_out, 0u, proj_dim, (uint32_t)n_merged, 0u);
            float proj_eps = vm->proj_ln_eps > 0.0f ? vm->proj_ln_eps : 1e-5f;
            vis_enc_norm(vc, enc, vc->s_out, 0u, vc->b_mm_post_norm_w, nil,
                         vc->s_out, 0u, (uint32_t)n_merged, proj_dim, 1u, proj_eps);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        const size_t out_bytes = (size_t)n_merged * (size_t)proj_dim * sizeof(float);
        if (!out->data || out->n_tokens != n_merged || out->proj_dim != (int)proj_dim) {
            float *dst = (float *)malloc(out_bytes);
            if (!dst) return false;
            out->data = dst;
        }
        out->n_tokens = n_merged;
        out->proj_dim = (int)proj_dim;
        out->patch_h  = gh;
        out->patch_w  = gw;
        out->merged_h = mh;
        out->merged_w = mw;
        memcpy(out->data, vc->s_out.contents, out_bytes);
        return true;
    }
}

bool gpu_vision_linear_fwd(gpu_vision_ctx *vc, const runner_vision_model *vm,
                           const gguf_tensor *W, const gguf_tensor *B,
                           const float *X, int N, int K, int O, float *Y) {
    @autoreleasepool {
        (void)vm;
        if (!vc || !W || !X || !Y || N <= 0 || K <= 0 || O <= 0) return false;
        const vis_mtl_mat *mw = vis_find_mat(vc, W);
        if (!mw || mw->n_in != (uint32_t)K || mw->n_out != (uint32_t)O) return false;

        id<MTLBuffer> mb = nil;
        if (B) {
            mb = vis_find_bias(vc, B, (uint32_t)O);
            if (!mb) return false;
        }

        const size_t in_bytes  = (size_t)N * (size_t)K * sizeof(float);
        const size_t out_bytes = (size_t)N * (size_t)O * sizeof(float);
        if (!vis_ensure_buf(vc->dev, &vc->s_train_in,  in_bytes) ||
            !vis_ensure_buf(vc->dev, &vc->s_train_out, out_bytes)) {
            return false;
        }
        memcpy(vc->s_train_in.contents, X, in_bytes);

        id<MTLCommandBuffer> cb = [vc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) return false;

        vis_enc_linear_raw(vc, enc, mw, vc->s_train_in, 0u, (uint32_t)K,
                           mb, nil, vc->s_train_out, 0u, (uint32_t)O,
                           (uint32_t)N, 0u, 1.0f);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        memcpy(Y, vc->s_train_out.contents, out_bytes);
        return true;
    }
}

bool gpu_vision_linear_bwd_x(gpu_vision_ctx *vc, const runner_vision_model *vm,
                             const gguf_tensor *W,
                             const float *dY, int N, int K, int O, float *dX) {
    @autoreleasepool {
        (void)vm;
        if (!vc || !W || !dY || !dX || N <= 0 || K <= 0 || O <= 0) return false;
        const vis_mtl_mat *mw = vis_find_mat(vc, W);
        if (!mw || mw->n_in != (uint32_t)K || mw->n_out != (uint32_t)O) return false;

        const size_t dy_bytes = (size_t)N * (size_t)O * sizeof(float);
        const size_t dx_bytes = (size_t)N * (size_t)K * sizeof(float);
        if (!vis_ensure_buf(vc->dev, &vc->s_train_in,  dy_bytes) ||
            !vis_ensure_buf(vc->dev, &vc->s_train_out, dx_bytes)) {
            return false;
        }
        memcpy(vc->s_train_in.contents, dY, dy_bytes);

        id<MTLCommandBuffer> cb = [vc->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) return false;

        vis_mtl_linear_args a = {
            (uint32_t)N, (uint32_t)K, (uint32_t)O,
            (uint32_t)K, (uint32_t)O, mw->w_type,
            0u, 0u, 0u, 1.0f
        };
        [enc setComputePipelineState:vc->p_linear_bwd_x];
        [enc setBuffer:mw->buf offset:0 atIndex:0];
        [enc setBuffer:vc->s_train_in offset:0 atIndex:1];
        [enc setBuffer:vc->s_train_out offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)K + 31u) / 32u, ((uint32_t)N + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        memcpy(dX, vc->s_train_out.contents, dx_bytes);
        return true;
    }
}
