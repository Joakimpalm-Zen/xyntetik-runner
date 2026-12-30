// Multimodal vision encoder interface (--mmproj) for Inkling 2 (inkling2v),
// Qwen4 (qwen3vl_merger), NemoChonk / Mistral3 (pixtral), Muse-Glimmer-1.5
// (muse-glimmer-1.5), and Kimi-K3 / Kimi-K3.1-Pro (kimi-k3), shared across
// C CPU, Linux/Windows CUDA, and macOS Metal.
#ifndef RUNNER_VISION_H
#define RUNNER_VISION_H

#include "gguf.h"
#include "tokenizer.h"

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define RUNNER_VISION_MAX_BLOCKS 64

typedef enum {
    RUNNER_VIS_NONE      = 0,
    RUNNER_VIS_INKLING2V = 1, // clip.vision.projector_type = "inkling2v"
    RUNNER_VIS_QWEN3VL   = 2, // clip.projector_type        = "qwen3vl_merger"
    RUNNER_VIS_PIXTRAL   = 3, // clip.vision.projector_type = "pixtral"
    RUNNER_VIS_MUSE15    = 4, // clip.vision.projector_type = "muse-glimmer-1.5"
    RUNNER_VIS_KIMI_K3   = 5, // clip.vision.projector_type = "kimi-k3"
} runner_vision_kind;

typedef struct {
    gguf_tensor *ln1_w, *ln1_b;
    gguf_tensor *ln2_w, *ln2_b;
    gguf_tensor *ls1_w, *ls2_w;           // LayerScale (Inkling 2)
    gguf_tensor *attn_qkv_w, *attn_qkv_b; // Fused [Q; K; V] (Qwen4)
    gguf_tensor *attn_q_w,   *attn_q_b;
    gguf_tensor *attn_k_w,   *attn_k_b;
    gguf_tensor *attn_v_w,   *attn_v_b;
    gguf_tensor *attn_out_w, *attn_out_b;
    gguf_tensor *ffn_gate_w, *ffn_gate_b; // SwiGLU w1 (Pixtral / NemoChonk)
    gguf_tensor *ffn_up_w,   *ffn_up_b;   // fc1 / SwiGLU w3
    gguf_tensor *ffn_down_w, *ffn_down_b; // fc2 / SwiGLU w2
} runner_vision_block;

typedef struct gpu_vision_ctx gpu_vision_ctx;

typedef struct runner_vision_model {
    gguf_file           gf;
    runner_vision_kind  kind;
    char                proj_type[64];

    int                 n_layers;
    int                 n_embd;
    int                 qkv_dim;      // attention Q/K/V width (= n_heads * head_dim; 1536 vs n_embd=1024 on MoonViT-V2)
    int                 n_heads;
    int                 head_dim;
    int                 n_ff;
    int                 proj_dim;
    int                 patch_size;
    int                 image_size;
    int                 spatial_merge;
    float               ln_eps;
    float               proj_ln_eps;  // PatchMergerMLPV2 post_norm RMSNorm epsilon (default 1e-5)
    float               rope_theta;
    float               image_mean[3];
    float               image_std[3];
    bool                use_rms_norm;
    bool                has_cls;

    gguf_tensor        *class_embd;
    gguf_tensor        *class_pos_embd;
    gguf_tensor        *patch_embd_w;     // [P_W, P_H, 3, D]
    gguf_tensor        *patch_embd_w1;    // temporal second frame [P_W, P_H, 3, D] (Qwen4, Muse-1.5)
    gguf_tensor        *patch_embd_b;     // [D] (Qwen4)
    gguf_tensor        *pos_embd_w;       // [D, N_pos]
    gguf_tensor        *pre_ln_w,  *pre_ln_b;
    gguf_tensor        *post_ln_w, *post_ln_b;
    gguf_tensor        *mm_input_norm_w;   // Pixtral pre-merger RMSNorm [D]
    gguf_tensor        *mm_patch_merger_w; // Pixtral 2x2 merger [D*4, D]
    gguf_tensor        *mm0_w, *mm0_b;
    gguf_tensor        *mm1_w, *mm1_b;
    gguf_tensor        *mm2_w, *mm2_b;
    gguf_tensor        *mm_post_norm_w;  // Kimi-K3 PatchMergerMLPV2 post_norm RMSNorm [proj_dim]

    runner_vision_block blocks[RUNNER_VISION_MAX_BLOCKS];
    int                 n_threads;
    gpu_vision_ctx     *gpu;
    pthread_mutex_t     gpu_mu;     // serializes shared vm->gpu scratch across --parallel N slots
    bool                gpu_mu_init;
    struct runner_vision_lora *lora;
    uint64_t            lora_epoch; // bumped (>0) whenever vm->lora loads, updates, scales, or clears
    uint64_t            load_id;    // unique per-load instance ID for projected-embedding cache keys
    pthread_mutex_t     cache_mu;   // guards immutable post-projector LRU embedding cache
    bool                cache_mu_init;
    struct vis_embed_cache_entry *cache_head;
    struct vis_embed_cache_entry *cache_tail;
    size_t              cache_bytes;
    uint64_t            cache_hits;
    uint64_t            cache_misses;
} runner_vision_model;

typedef struct {
    uint8_t *rgba;      // row-major [height, width, 4] RGBA8 (alpha=255 when opaque)
    int      width;
    int      height;
    bool     had_alpha;
} runner_vision_image;

typedef struct {
    float *data;        // row-major [n_tokens, proj_dim] float32 embeddings in LLM token order
    int    n_tokens;    // merged_h * merged_w
    int    proj_dim;    // matches LLM hidden width
    int    patch_h;     // pre-merge ViT patch rows (img_h / patch_size)
    int    patch_w;     // pre-merge ViT patch cols (img_w / patch_size)
    int    merged_h;    // patch_h / spatial_merge
    int    merged_w;    // patch_w / spatial_merge
    int    orig_w;      // pre-resize source image width (used by Kimi-K3 "image WxH" header)
    int    orig_h;      // pre-resize source image height (used by Kimi-K3 "image WxH" header)
} runner_vision_embed;

// Load and validate an mmproj GGUF file. When `use_gpu` is true, binds the
// active backend's GPU vision context if supported, falling back cleanly to CPU.
runner_vision_model *runner_vision_load(const char *mmproj_path, int n_threads,
                                        bool use_gpu, char *err, size_t err_cap);
bool runner_vision_bind_gpu(runner_vision_model *vm);
bool runner_vision_arch_compatible(const char *model_arch, const runner_vision_model *vm);
void runner_vision_free(runner_vision_model *vm);

// Decode PNG, JPEG, PPM/PGM, BMP, or `data:image/...;base64,...` bytes/files into RGBA8.
bool runner_vision_decode_image_bytes(const uint8_t *bytes, size_t len,
                                      runner_vision_image *out, char *err, size_t err_cap);
bool runner_vision_decode_image_file(const char *path_or_data_uri,
                                     runner_vision_image *out, char *err, size_t err_cap);
void runner_vision_image_free(runner_vision_image *img);

// Family-exact resize/pad/checkerboard/normalize into contiguous float32 CHW [3, out_h, out_w].
// Caller frees `*chw_out` with `free()`.
bool runner_vision_preprocess(const runner_vision_model *vm, const runner_vision_image *img,
                              float **chw_out, int *out_h, int *out_w,
                              char *err, size_t err_cap);

// Run ViT + spatial merger + multimodal projector on normalized CHW [3, img_h, img_w].
// Uses `gpu_vision_encode` when `vm->gpu` is active and `force_cpu` is false, else SIMD CPU.
bool runner_vision_encode_chw(runner_vision_model *vm, const float *chw,
                              int img_h, int img_w, bool force_cpu,
                              runner_vision_embed *out, char *err, size_t err_cap);

// Full image -> LLM token embeddings pipeline (preprocess + encode_chw).
bool runner_vision_encode_image(runner_vision_model *vm, const runner_vision_image *img,
                                runner_vision_embed *out, char *err, size_t err_cap);
bool runner_vision_encode_image_cached(runner_vision_model *vm, const runner_vision_image *img,
                                       bool allow_cache, runner_vision_embed *out,
                                       char *err, size_t err_cap);
void runner_vision_cache_clear(runner_vision_model *vm);
void runner_vision_cache_stats(runner_vision_model *vm, uint64_t *hits,
                               uint64_t *misses, size_t *bytes);
bool runner_vision_image_geometry(const runner_vision_model *vm, int img_h, int img_w,
                                  int *out_h, int *out_w, int *merged_h,
                                  int *merged_w, int *n_tokens);
void runner_vision_embed_free(runner_vision_embed *emb);

// Backend GPU hooks (vision_cuda.c / cuda.c on CUDA, vision_metal.m on Metal, gpu_none.c on CPU-only).
gpu_vision_ctx *gpu_vision_init(const runner_vision_model *vm);
void            gpu_vision_free(gpu_vision_ctx *vc);
bool            gpu_vision_encode(gpu_vision_ctx *vc, const runner_vision_model *vm,
                                  const float *chw, int img_h, int img_w,
                                  runner_vision_embed *out);

// ============================================================================
// Vision LoRA (Projector + ViT Blocks): Serving, Taped Backward & --train-gpu
// ============================================================================
#define RUNNER_VISION_HAS_LORA 1
#define RUNNER_VISION_LORA_R_MAX 512
#define RUNNER_VISION_MAX_LORA_SITES (RUNNER_VISION_MAX_BLOCKS * 8 + 8)

typedef enum {
    RUNNER_VIS_LORA_OFF       = 0, // freeze vision encoder & projector (adapt text backbone only)
    RUNNER_VIS_LORA_PROJECTOR = 1, // adapt multimodal merger/projector linear layers (mm.*)
    RUNNER_VIS_LORA_ALL       = 2, // adapt all ViT block linear projections (v.blk.*) + projector (mm.*)
} runner_vision_lora_mode;

typedef struct {
    const gguf_tensor *base;      // pointer into vm->gf.tensors[] (non-NULL when site exists in vm)
    char               name[96];  // canonical base tensor name, e.g. "v.blk.0.attn_qkv.weight" or "mm.2.weight"
    bool               is_proj;   // true for mm.* projector/merger tensors, false for v.blk.* ViT tensors
    bool               trainable; // true when this site is updated in the active training run
    int                n_in;      // base->ne[0]
    int                n_out;     // base->ne[1]
    int                r;         // active LoRA rank (0 when unadapted)
    float              scale;     // user_scale * (alpha / r)
    float             *a;         // [r * n_in], row-major: row k has length n_in (ne[0]=n_in, ne[1]=r)
    float             *b;         // [n_out * r], row-major: row j has length r   (ne[0]=r, ne[1]=n_out)
    float             *ga, *gb;   // gradients (same shapes as a, b), allocated for training
    float             *ma, *va;   // AdamW 1st & 2nd moments for a
    float             *mb, *vb;   // AdamW 1st & 2nd moments for b
} runner_vision_lora_w;

typedef struct runner_vision_lora {
    int                  n_sites;    // total discoverable 2D linear sites in vm
    int                  n_active;   // count of sites with r > 0
    float                alpha;      // adapter.lora.alpha
    float                user_scale; // --lora-scale multiplier (default 1.0f)
    bool                 train_gpu;  // true when --train-gpu requests GPU base products
    long                 train_dev_fwd, train_host_fwd;
    long                 train_dev_bwd, train_host_bwd;
    runner_vision_lora_w sites[RUNNER_VISION_MAX_LORA_SITES];
} runner_vision_lora;

typedef struct runner_vision_tape runner_vision_tape;

static inline const runner_vision_lora_w *runner_vision_lora_find(
        const runner_vision_model *vm, const gguf_tensor *base) {
    if (!vm || !vm->lora || !base || vm->lora->n_active <= 0) return NULL;
    const runner_vision_lora *vl = vm->lora;
    for (int i = 0; i < vl->n_sites; i++) {
        if (vl->sites[i].base == base) {
            return (vl->sites[i].r > 0 && vl->sites[i].a && vl->sites[i].b)
                       ? &vl->sites[i] : NULL;
        }
    }
    return NULL;
}

bool runner_vision_lora_is_tensor_name(const char *tname);
bool runner_vision_lora_ensure(runner_vision_model *vm, float alpha, float user_scale);
void runner_vision_lora_clear(runner_vision_model *vm);
void runner_vision_lora_set_user_scale(runner_vision_model *vm, float user_scale);
bool runner_vision_lora_parse_tensor(runner_vision_model *vm, const gguf_tensor *t,
                                     uint64_t *id_inout, char *err, size_t err_cap);
bool runner_vision_lora_finalize_load(runner_vision_model *vm, char *err, size_t err_cap);
bool runner_vision_lora_train_init(runner_vision_model *vm, runner_vision_lora_mode mode,
                                   int rank, float alpha, float user_scale, uint64_t seed,
                                   int *out_n_adapted, uint64_t *out_n_params);
bool runner_vision_lora_train_configure(runner_vision_model *vm, runner_vision_lora_mode mode,
                                        bool is_resume, int rank, float alpha, float user_scale,
                                        uint64_t seed, int *out_n_adapted, uint64_t *out_n_params,
                                        char *err, size_t err_cap);
int         runner_vision_lora_n_trainable(const runner_vision_model *vm);
const char *runner_vision_lora_effective_scope(const runner_vision_model *vm);
bool runner_vision_lora_grad_alloc(runner_vision_model *vm);
void runner_vision_lora_grad_zero(runner_vision_model *vm);
void runner_vision_lora_grad_scale(runner_vision_model *vm, float s);
void runner_vision_lora_grad_norms(const runner_vision_model *vm,
                                   double *max_l2_inout, double *sum_l2_inout, int *n_layers_inout);
bool runner_vision_lora_grads_finite(const runner_vision_model *vm);
void runner_vision_lora_adam_step(runner_vision_model *vm, int step, float lr,
                                  float beta1, float beta2, float eps, float wd);
bool runner_vision_lora_optim_write(const runner_vision_model *vm, FILE *f);
bool runner_vision_lora_optim_read(runner_vision_model *vm, FILE *f, char *why, size_t cap);
int32_t runner_vision_marker_id(const runner_vision_model *vm, tokenizer *tok);

bool runner_vision_lora_forward_frozen(runner_vision_model *vm, const float *chw,
                                       int img_h, int img_w,
                                       bool allow_gpu, bool count_products,
                                       runner_vision_embed *out,
                                       char *err, size_t err_cap);
bool runner_vision_lora_forward_taped(runner_vision_model *vm, const float *chw,
                                      int img_h, int img_w,
                                      runner_vision_embed *out_emb,
                                      runner_vision_tape **out_tape,
                                      char *err, size_t err_cap);
bool runner_vision_lora_backward(runner_vision_model *vm, runner_vision_tape *tape,
                                 const float *d_emb, char *err, size_t err_cap);
void runner_vision_tape_free(runner_vision_tape *tape);

// Optional GPU dense linear helpers for Vision LoRA `--train-gpu` (implemented in vision_metal.m on Metal
// and cuda.c on CUDA; gpu_none.c stubs return false so vision.c falls back to SIMD CPU):
// 1) Base linear forward / recompute: Y[N, O] = X[N, K] @ W[O, K]^T + (B ? B[O] : 0)  (overwrites Y, no LoRA delta)
bool gpu_vision_linear_fwd(gpu_vision_ctx *vc, const runner_vision_model *vm,
                           const gguf_tensor *W, const gguf_tensor *B,
                           const float *X, int N, int K, int O, float *Y);
// 2) Base linear input gradient: dX[N, K] = dY[N, O] @ W[O, K]  (overwrites dX, no LoRA delta)
bool gpu_vision_linear_bwd_x(gpu_vision_ctx *vc, const runner_vision_model *vm,
                             const gguf_tensor *W,
                             const float *dY, int N, int K, int O, float *dX);

// ============================================================================
// Per-Turn Multimodal Token Expansion, Embedding Spans & Qwen4 3D M-RoPE
// ============================================================================
struct jv;

typedef struct {
    int    pos_start;   // physical token index where this image's span begins
    int    n_tokens;    // merged_h * merged_w injected embeddings
    int    merged_h;
    int    merged_w;
    int    proj_dim;
    bool   pixtral_2d;  // true for Pixtral: each row has merged_w [IMG] + 1 [IMG_BREAK]/[IMG_END]
    float *embeds;      // [n_tokens * proj_dim], heap-owned
    float *d_embeds;    // optional [n_tokens * proj_dim] gradient buffer populated at end of layer-0 backward
} runner_mm_span;

typedef struct runner_mm_turn {
    runner_mm_span *spans;
    int             n_spans;
    bool            mrope_active; // true for Qwen4 3D interleaved M-RoPE [11, 11, 10]
    int             mrope_n;      // prompt token count covered by mrope_pos
    int             mrope_delta;  // position offset added to p for p >= mrope_n
    int32_t        *mrope_pos;    // [3 * mrope_n]: (t, h, w) per prompt position
    uint64_t        epoch;        // unique non-zero turn ID for device cache sync
} runner_mm_turn;

static inline const float *runner_mm_emb_at(const runner_mm_turn *mm, int pos) {
    if (!mm || pos < 0) return NULL;
    for (int i = 0; i < mm->n_spans; i++) {
        const runner_mm_span *s = &mm->spans[i];
        if (!s->pixtral_2d) {
            if (pos >= s->pos_start && pos < s->pos_start + s->n_tokens)
                return s->embeds + (size_t)(pos - s->pos_start) * (size_t)s->proj_dim;
        } else {
            int stride = s->merged_w + 1;
            int span_len = s->merged_h * stride;
            if (pos >= s->pos_start && pos < s->pos_start + span_len) {
                int rel = pos - s->pos_start;
                int r = rel / stride, c = rel % stride;
                if (c < s->merged_w)
                    return s->embeds + (size_t)(r * s->merged_w + c) * (size_t)s->proj_dim;
                return NULL;
            }
        }
    }
    return NULL;
}

static inline bool runner_mm_wants_dx(const runner_mm_turn *mm) {
    if (!mm) return false;
    for (int i = 0; i < mm->n_spans; i++)
        if (mm->spans[i].d_embeds) return true;
    return false;
}

static inline void runner_mm_accum_dx(const runner_mm_turn *mm, const float *dx,
                                      int T, int n_embd, int n_streams) {
    if (!mm || !dx || T <= 0 || n_embd <= 0 || n_streams <= 0) return;
    const size_t row_w = (size_t)n_streams * (size_t)n_embd;
    for (int i = 0; i < mm->n_spans; i++) {
        const runner_mm_span *s = &mm->spans[i];
        if (!s->d_embeds || s->proj_dim != n_embd) continue;
        if (!s->pixtral_2d) {
            for (int k = 0; k < s->n_tokens; k++) {
                int pos = s->pos_start + k;
                if (pos < 0 || pos >= T) continue;
                float *dst = s->d_embeds + (size_t)k * (size_t)n_embd;
                const float *src0 = dx + (size_t)pos * row_w;
                for (int c = 0; c < n_streams; c++) {
                    const float *sc = src0 + (size_t)c * (size_t)n_embd;
                    for (int d = 0; d < n_embd; d++) dst[d] += sc[d];
                }
            }
        } else {
            const int stride = s->merged_w + 1;
            for (int r = 0; r < s->merged_h; r++) {
                for (int col = 0; col < s->merged_w; col++) {
                    int pos = s->pos_start + r * stride + col;
                    int k   = r * s->merged_w + col;
                    if (pos < 0 || pos >= T || k >= s->n_tokens) continue;
                    float *dst = s->d_embeds + (size_t)k * (size_t)n_embd;
                    const float *src0 = dx + (size_t)pos * row_w;
                    for (int c = 0; c < n_streams; c++) {
                        const float *sc = src0 + (size_t)c * (size_t)n_embd;
                        for (int d = 0; d < n_embd; d++) dst[d] += sc[d];
                    }
                }
            }
        }
    }
}

void runner_mm_turn_free(runner_mm_turn *mm);

// Expand single-token vision placeholders in `in_toks[0..n_in)` for `embs[0..n_images)`
// (taking ownership or copying `embs[i].data` into `*out_mm`) and produce `*out_toks` (`*out_n`).
bool runner_vision_expand_tokens(const runner_vision_model *vm, tokenizer *tok,
                                 const int32_t *in_toks, int n_in,
                                 const runner_vision_embed *embs, int n_images,
                                 int32_t **out_toks, int *out_n,
                                 runner_mm_turn **out_mm,
                                 char *err, size_t err_cap);

// Return true if `arr` (chat `messages` or Responses `input`) contains any image content part.
bool runner_vision_json_has_images(const struct jv *arr);

// Extract and encode all image content parts in chronological order from an OpenAI
// chat `messages` array ("chat"), Responses `input` array ("responses"), or Anthropic
// `messages` array ("anthropic"). Returns true with `*out_n == 0` when no image parts exist.
bool runner_vision_extract_json_images(runner_vision_model *vm, const struct jv *arr,
                                       const char *surface,
                                       runner_vision_embed **out_embs, int *out_n,
                                       char *err, size_t err_cap);
bool runner_vision_extract_json_images_cached(runner_vision_model *vm, const struct jv *arr,
                                              const char *surface, bool allow_cache,
                                              runner_vision_embed **out_embs, int *out_n,
                                              char *err, size_t err_cap);
bool runner_vision_count_json_tokens(const runner_vision_model *vm, tokenizer *tok,
                                     const struct jv *arr,
                                     const int32_t *in_toks, int n_in, int *out_n,
                                     char *err, size_t err_cap);

#endif // RUNNER_VISION_H
