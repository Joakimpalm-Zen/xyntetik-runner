// Multimodal vision encoder interface (--mmproj) for Inkling 2 (inkling2v),
// Qwen4 (qwen3vl_merger), NemoChonk / Mistral3 (pixtral), and Muse-Glimmer-1.5
// (muse-glimmer-1.5), shared across C CPU, Linux/Windows CUDA, and macOS Metal.
#ifndef RUNNER_VISION_H
#define RUNNER_VISION_H

#include "gguf.h"
#include "tokenizer.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define RUNNER_VISION_MAX_BLOCKS 64

typedef enum {
    RUNNER_VIS_NONE      = 0,
    RUNNER_VIS_INKLING2V = 1, // clip.vision.projector_type = "inkling2v"
    RUNNER_VIS_QWEN3VL   = 2, // clip.projector_type        = "qwen3vl_merger"
    RUNNER_VIS_PIXTRAL   = 3, // clip.vision.projector_type = "pixtral"
    RUNNER_VIS_MUSE15    = 4, // clip.vision.projector_type = "muse-glimmer-1.5"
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
    int                 n_heads;
    int                 head_dim;
    int                 n_ff;
    int                 proj_dim;
    int                 patch_size;
    int                 image_size;
    int                 spatial_merge;
    float               ln_eps;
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

    runner_vision_block blocks[RUNNER_VISION_MAX_BLOCKS];
    int                 n_threads;
    gpu_vision_ctx     *gpu;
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
} runner_vision_embed;

// Load and validate an mmproj GGUF file. When `use_gpu` is true, binds the
// active backend's GPU vision context if supported, falling back cleanly to CPU.
runner_vision_model *runner_vision_load(const char *mmproj_path, int n_threads,
                                        bool use_gpu, char *err, size_t err_cap);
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
void runner_vision_embed_free(runner_vision_embed *emb);

// Backend GPU hooks (vision_cuda.c on CUDA, vision_metal.m on Metal, gpu_none.c on CPU-only).
gpu_vision_ctx *gpu_vision_init(const runner_vision_model *vm);
void            gpu_vision_free(gpu_vision_ctx *vc);
bool            gpu_vision_encode(gpu_vision_ctx *vc, const runner_vision_model *vm,
                                  const float *chw, int img_h, int img_w,
                                  runner_vision_embed *out);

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

void runner_mm_turn_free(runner_mm_turn *mm);

// Expand single-token vision placeholders in `in_toks[0..n_in)` for `embs[0..n_images)`
// (taking ownership or copying `embs[i].data` into `*out_mm`) and produce `*out_toks` (`*out_n`).
bool runner_vision_expand_tokens(const runner_vision_model *vm, tokenizer *tok,
                                 const int32_t *in_toks, int n_in,
                                 const runner_vision_embed *embs, int n_images,
                                 int32_t **out_toks, int *out_n,
                                 runner_mm_turn **out_mm,
                                 char *err, size_t err_cap);

// Extract and encode all image content parts in chronological order from an OpenAI
// chat `messages` array ("chat"), Responses `input` array ("responses"), or Anthropic
// `messages` array ("anthropic"). Returns true with `*out_n == 0` when no image parts exist.
bool runner_vision_extract_json_images(runner_vision_model *vm, const struct jv *arr,
                                       const char *surface,
                                       runner_vision_embed **out_embs, int *out_n,
                                       char *err, size_t err_cap);

#endif // RUNNER_VISION_H
