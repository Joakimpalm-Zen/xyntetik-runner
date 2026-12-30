// Weights, geometry and per-sequence state: the inference core.
#ifndef RUNNER_MODEL_H
#define RUNNER_MODEL_H

#include <math.h>
#include <stdio.h>
#include <string.h>
#include "fp16.h"
#include "fpclass.h"   // model_lora_values_finite, under fast math
#include "gguf.h"
#include "arch.h"
#include "quants.h"
#include "tpool.h"
#include "sample.h"

// the forward paths the route record counts (model.c route_path_name)
#define MODEL_ROUTE_PATHS 5

typedef enum {
    KV_OWNER_MALLOC = 0,
    KV_OWNER_GPU_BACKEND = 1,
} kv_owner_t;
// ACT_SWIGLU_OAI is gpt-oss's clamped alpha-sigmoid GLU. Verified against
// llama.cpp ggml_compute_forward_swiglu_oai_f32 (alpha 1.702, limit 7):
//   x = min(gate, limit); y = clamp(up, -limit, limit)
//   out = (x / (1 + exp(-alpha*x))) * (y + 1)
// Plain SwiGLU here is silently-wrong output, which is why it is its own op.
// ACT_GELU is the tanh approximation (gemma); ACT_GELU_ERF is the exact
// erf form, transformers' ACT2FN["gelu"] (spark2_5)
enum { ACT_SILU = 0, ACT_GELU = 1, ACT_SWIGLU_OAI = 2, ACT_XIELU = 3,
       ACT_GELU_ERF = 4 };

// softplus, in ggml's exact form including the linear cutover at 20 — above
// it log1p(exp(x)) is the identity to float precision and expf overflows.
static inline float softplus_f32(float x) {
    return x > 20.0f ? x : logf(1.0f + expf(x));
}

// xIELU (Apertus). Transcribed from ggml's op_xielu (MIT, The ggml
// authors; see NOTICE):
//   x >  0 : alpha_p * x^2 + beta * x
//   x <= 0 : (expm1(min(x, eps)) - x) * alpha_n + beta * x
// `an` and `ap` are the EFFECTIVE parameters, already through the transform
// ggml_xielu applies when it builds the node (softplus, and beta folded into
// alpha_n); model_load does that once per layer. Passing the file's raw values
// here is the bug this signature exists to prevent -- see model.c.
// Unlike every other activation here it is UNGATED — Apertus has no
// ffn_gate tensor, so the FFN is up -> xielu -> down.
static inline float xielu(float x, float an, float ap, float b, float eps) {
    if (x > 0.0f) return ap * x * x + b * x;
    float mn = x < eps ? x : eps;
    return (expm1f(mn) - x) * an + b * x;
}

// d/dx xielu, for the trainer's backward: each piece's own derivative,
// chosen by the forward's own tests so x = 0 and x = eps (where the pieces
// meet) take the middle piece, as the forward does there:
//   x >  0         : 2 * alpha_p * x + beta
//   x <  eps       : alpha_n * expm1(x) + beta
//   eps <= x <= 0  : beta - alpha_n   (min(x, eps) is the constant eps)
static inline float xielu_d(float x, float an, float ap, float b, float eps) {
    if (x > 0.0f) return 2.0f * ap * x + b;
    if (x < eps) return an * expm1f(x) + b;
    return b - an;
}
// R8.27: one pre-activation into the backward's piece counts, by the branch
// xielu() and xielu_d() take (below eps, eps..0 including 0, above 0). The
// counts are 64-bit: one backward feeds layers times n_ff times tokens, which
// passes INT_MAX at 64 layers, n_ff 16384 and 2048 tokens.
static inline void xielu_piece_count(int64_t pc[3], float x, float eps) {
    pc[x > 0.0f ? 2 : x < eps ? 0 : 1]++;
}

// Router gating functions, numbered as llama.cpp's llama_expert_gating_func_type
// so a GGUF's expert_gating_func value maps across without translation.
enum {
    EXPERT_GATE_NONE           = 0,
    EXPERT_GATE_SOFTMAX        = 1,
    EXPERT_GATE_SIGMOID        = 2,
    EXPERT_GATE_SOFTMAX_WEIGHT = 3,  // softmax over the SELECTED weights
    EXPERT_GATE_SQRT_SOFTPLUS  = 4,
};
typedef struct {
    gguf_tensor *attn_norm, *wq, *wk, *wv, *wo;
    float       *bq, *bk, *bv, *bo;      // optional biases (f32, converted)
    gguf_tensor *ffn_norm, *w_gate, *w_up, *w_down;
    int          n_ff;          // THIS layer's dense-FFN width. gemma-4 E2B
                                 // publishes real per-layer variation
                                 // (6144/12288) via an ARRAY-typed
                                 // feed_forward_length; everywhere else this
                                 // equals model_t.n_ff, which holds the MAX
                                 // (scratch buffers size off the max)
    // sparse-MoE FFN (Mixtral / Qwen3-MoE): a router picks expert_used of
    // expert_count experts, each a SwiGLU FFN, weighted-summed. When is_moe is
    // set these replace w_gate/w_up/w_down for this layer.
    bool         is_moe;
    int          n_expert;      // THIS layer's expert count, read from its own
                                 // router tensor's ne[1] at load time — usually
                                 // equals model_t.n_expert, but --prune-experts
                                 // writes fused expert tensors with fewer
                                 // blocks for pruned layers, and every MoE
                                 // forward path routes over n_expert, not the
                                 // model-wide count (model.c's check_shape3
                                 // calls require every one of a layer's expert
                                 // tensors to agree on this exact value)
    int          n_ff_exp;      // THIS layer's routed-expert width, 0 when the
                                 // model has one (model_t.n_ff_exp). Nemotron 3.5
                                 // Bolt publishes it per layer (1536 to 2560) via
                                 // an ARRAY-typed expert_feed_forward_length;
                                 // model_t.n_ff_exp then holds the MAX, which
                                 // sizes scratch (model.c moe_expert_ff)
    gguf_tensor *ffn_gate_inp;   // router: n_embd -> n_expert logits (F32)
    // modern fused 3D expert tensors ({.., n_expert}); NULL when split
    // gpt-oss: per-head learned attention-sink logits [n_head], F32. They
    // join the attention softmax DENOMINATOR only — no value row — so the
    // head's output is scaled down without attending anywhere.
    float       *attn_sinks;
    // Selection-only probability bias (DeepSeek V3 aux-loss-free balancing).
    // Added to the probabilities for TOP-K SELECTION and deliberately not to
    // the weights the selected experts are scaled by.
    float       *exp_probs_b;
    // Shared always-on expert (Qwen2-MoE / DeepSeek): a dense FFN over the
    // same normed input, added to the routed output. Qwen2-MoE additionally
    // gates it by sigmoid of a scalar router; DeepSeek has no gate.
    gguf_tensor *w_gate_shexp, *w_up_shexp, *w_down_shexp;
    gguf_tensor *ffn_gate_inp_shexp;
    // Gemma-4 E-series per-layer embeddings: a gate into the PLE width, an
    // elementwise product with this layer's slice of the per-layer table, a
    // projection back to n_embd and its own RMS norm.
    gguf_tensor *ple_gate;       // [n_embd, n_embd_ple]  (blk.N.inp_gate)
    gguf_tensor *ple_proj;       // [n_embd_ple, n_embd]  (blk.N.proj)
    float       *ple_post_norm;  // [n_embd]              (blk.N.post_norm)
    // qwen4exp hyper-connections (DeepSeek-V4 style): the residual is HC
    // parallel streams [hc * n_embd] per token in place of the pre-norms.
    // Two mixers per block, one before the token mixer and one before the
    // FFN: a grouped RMS norm over each stream with a [hc * n_embd] gamma
    // (the converter folded 1 + w), a low-rank down/up producing the mixed
    // n_embd input, and an inject [hc * n_embd -> hc] whose 2*sigmoid(./hc)
    // scatters the block output back into every stream.
    float       *hc_attn_norm, *hc_ffn_norm;        // [hc * n_embd] F32
    gguf_tensor *hc_attn_down, *hc_attn_up, *hc_attn_inject;
    gguf_tensor *hc_ffn_down,  *hc_ffn_up,  *hc_ffn_inject;
    // A Qwen4 text export's sparse-attention indexer (QSA) on a full-attention
    // block: a query projection of qwen4_index_heads heads and a one-head key
    // projection of the attention input, each width qwen4_index_dim, with a
    // per-head RMS norm (the converter folded the publisher's 1 + w into it).
    gguf_tensor *idx_wq, *idx_wk;         // [n_embd, heads * dim], [n_embd, dim]
    float       *idx_qnorm, *idx_knorm;   // [dim] F32
    // qwen4exp PLE n-gram layer (one block carries it): the hashed rows of
    // the n-gram table are gathered on the host (model_ple4_rows), then
    // key/value projections, three grouped norms, a dilated depthwise conv
    // and a SiLU fold them into every stream.
    bool         ple4;
    gguf_tensor *ple4_key, *ple4_value, *ple4_conv1d;   // [n_embd, hc*n_embd], [n_embd, n_embd], [K, hc*n_embd]
    float       *ple4_norm_key, *ple4_norm_query, *ple4_norm_conv;  // [hc * n_embd] F32
    float       *ple4_conv_w;      // [hc * n_embd][conv_kernel] F32, dequantized at load
    // gpt-oss: router bias [n_expert] and per-expert FFN biases. The expert
    // biases are added to each expert's own gate/up/down result BEFORE the
    // routing weight multiplies it (llama.cpp build_moe_ffn ordering).
    float       *ffn_gate_inp_b;     // [n_expert]
    float       *ffn_gate_exps_b;    // [n_ff_exp * n_expert]
    float       *ffn_up_exps_b;      // [n_ff_exp * n_expert]
    float       *ffn_down_exps_b;    // [n_embd * n_expert]
    gguf_tensor *ffn_gate_exps;  // 3D {n_embd, n_ff, n_expert}
    gguf_tensor *ffn_up_exps;    // 3D {n_embd, n_ff, n_expert}
    gguf_tensor *ffn_down_exps;  // 3D {n_ff, n_embd, n_expert}
    // LatentMoE (Nemotron 3.5): the routed experts run at moe_latent width.
    // down projects the normed input into it before the experts, up projects
    // their weighted sum back; the router and the shared expert stay full width.
    gguf_tensor *ffn_latent_down;  // {n_embd, moe_latent}
    gguf_tensor *ffn_latent_up;    // {moe_latent, n_embd}
    // legacy split layout: one 2D tensor per expert (older Mixtral GGUFs)
    bool         moe_split;
    gguf_tensor **moe_g, **moe_u, **moe_d;  // [n_expert] each, when moe_split
    // gemma-4 MoE: gate and up fused in one 3D tensor {n_embd, 2*n_ff_exp,
    // n_expert} (first half gate, second up); a per-expert down scale; a router
    // input scale; and — every gemma-4 MoE layer ALSO runs a dense GELU FFN as a
    // shared expert (w_gate/w_up/w_down), summed with the routed experts.
    bool         moe_gemma;              // gemma-4 dual-branch (dense + routed) MoE layer
    gguf_tensor *ffn_gate_up_exps;       // fused 3D {n_embd, 2*n_ff_exp, n_expert}
    float       *down_exps_scale;        // [n_expert] per-expert down-projection scale
    float       *gate_inp_scale;         // [n_embd] router-input scale (gemma-4)
    float       *ffn_pre_norm2_w, *ffn_post_norm1_w, *ffn_post_norm2_w; // gemma-4 MoE branch norms
    float       *attn_norm_w, *ffn_norm_w; // norm weights as f32
    // LayerNorm biases, non-NULL only for a layer_norm arch (stablelm). The
    // GGUF carries them as blk.N.attn_norm.bias / blk.N.ffn_norm.bias; an
    // RMSNorm family has no such tensor and leaves these NULL.
    float       *attn_norm_b, *ffn_norm_b;
    float       *qnorm_w, *knorm_w;      // per-head Q/K norms (qwen3, gemma3/4)
    float       *post_attn_norm_w, *post_ffn_norm_w; // gemma sandwich norms
    float        out_scale;              // whole-layer output scalar (gemma4; 1.0 = off)
    // Qwen3.5 hybrid layers. Full-attention layers keep using the fields
    // above; recurrent layers use this compact Gated DeltaNet weight set.
    bool         recurrent;
    // nemotron_h: each block is EXACTLY ONE of {SSM, attention, MLP} — a single
    // pre-norm and a single residual. skip_mixer marks an MLP-only block (no
    // attention/SSM); skip_ffn marks an SSM/attention block (no FFN). Both 0
    // for every other arch, which always runs mixer THEN FFN.
    bool         skip_mixer, skip_ffn;
    gguf_tensor *wqkv, *wq_gate, *ssm_conv, *ssm_beta, *ssm_alpha, *ssm_out;
    // deepseek2 multi-head latent attention (R4.4.5): Q from attn_q (or the
    // q-lora pair attn_q_a -> norm -> attn_q_b), one shared latent and rope
    // key from attn_kv_a_mqa ([latent | k_pe]), the latent RMS-normed by
    // attn_kv_a_norm, then decompressed per head by the legacy unsplit
    // attn_kv_b ([k_nope | v] rows per head). wq above is attn_q or attn_q_b.
    gguf_tensor *wq_a, *wkv_a, *wkv_b;
    float       *q_a_norm_w, *kv_a_norm_w;
    float       *mla_kvb;   // attn_kv_b dequantized (the absorbed form's k- and v-rows)
    float *ssm_conv_w;   // qwen35: ssm_conv dequantized once at load, [convdim][kernel]
    float       *ssm_dt, *ssm_a, *ssm_norm_w;
    // Granite-4 h-series (`granitehybrid`) Mamba-2 mixer. A DIFFERENT tensor
    // set from Gated DeltaNet: it carries an input projection (zxBCdt), a
    // depthwise conv1d with a bias, a per-head D skip, and reuses ssm_conv
    // (conv1d.weight), ssm_dt (dt.bias), ssm_a (A), ssm_norm_w (gated RMS
    // norm) and ssm_out (out_proj) above at Mamba-2 shapes.
    gguf_tensor *ssm_in;        // in_proj [n_embd, 2*d_inner + 2*n_group*d_state + n_head]
    float       *ssm_conv1d_b;  // conv1d bias [conv_dim = d_inner + 2*n_group*d_state]
    float       *ssm_d;         // D skip, per head [n_ssm_head]
    // lfm2's short convolution reuses ssm_in (in_proj, [n_embd, 3*n_embd]),
    // ssm_conv / ssm_conv_w (the depthwise kernel, [n_embd][conv_kernel],
    // no bias) and ssm_out (out_proj, [n_embd, n_embd]).
} layer_t;

// Return expert `e`'s weight for one MoE FFN projection (which: 0=gate, 1=up,
// 2=down) as a 2D tensor, handling both the fused 3D layout (a slice) and the
// legacy split-per-expert layout. Shared by the CPU and GPU MoE forward paths.
gguf_tensor moe_expert_weight(const layer_t *ly, int which, int e,
                              int n_embd, int n_ff_exp);

// One model_t is one *sequence*: a set of weights plus the mutable state
// needed to decode one stream against them. The fields below are grouped by
// which half of that they belong to, because concurrent serving turns the
// distinction into a memory bill:
//
//   IMMUTABLE (weight side) — derived from the GGUF and never written after
//   model_load returns. Two model_t values loaded from the same file with the
//   same parameters hold bit-identical copies of all of it, so it is safe to
//   share. The CUDA backend already does: gpu_init keys a refcounted device
//   registry on the file identity and geometry below, so `--parallel N`
//   uploads the weights once rather than N times (see src/cuda.c).
//
//   PER-SEQUENCE (state side) — written by every forward pass. Never share:
//   two sequences writing one KV cache is silent cross-contamination.
//
// The struct is still one type, but the OWNERSHIP is split, and the release
// functions are its authority (model_free calls them in this order). Fields
// were added by feature, so the two section markers below say where each
// half began, not where every field sits.
//
//   backend       gpu and gpu_owner (gpu_free), train_gpu (gpu_train_free);
//                 kcache/vcache too while kv_owner says a backend holds them
//   adapter       lora (model_lora_free); lora_borrowed marks a request's
//                 table, which is not this instance's to free
//   placement     moe_host, --cpu-moe's per-layer expert placement
//   VRAM lease    vram (vram_release), this instance's cross-process claim
//   per-instance  what runtime_free() releases: the KV caches and offsets,
//                 activations, every family's scratch and recurrent state,
//                 the rope tables and the worker pool, allocated by
//                 model_alloc_runtime()'s stages, and the buffers the forward
//                 paths add on first use (all_logits, the MTP queue, the
//                 recurrent and PLE keep rows, the MoE probe). Never shared.
//   shared        the bind phase's output, held by a refcounted
//                 `model_weights` record (one per file and weight-side
//                 parameters) and released by its last holder
//                 (model_free_weights): the mapping and parse (gf, path), the
//                 layer array and every f32 norm and bias conversion in it,
//                 the per-layer geometry tables (l_*, kv_src), suppress,
//                 fused_splits, the output, hyper-connection and MTP norms.
//                 Tensor pointers point into the shared mapping, strings into
//                 the parse or at literals; scalars set by the bind phase are
//                 copied with the record and not written again.
//   transient     the training tape and backward scratch (tape, bw_*) live
//                 inside one training step; fwd_tokens is the caller's ids
//                 for one forward.
//
// Every instance's copy of a shared pointer aliases the record's, which is
// what kept this split from touching a field access in the backends.
// R6.161.1, a test seam: every K/V store also copies the floats its quantiser
// is about to read into buf, at [layer][position][0 = K, 1 = V][stride], so a
// gate can compare the device's values and codes with the CPU's before and
// after quantising. Set by a harness through model_params.kv_tap; NULL (off) by
// default, and it changes no arithmetic. On Metal buf must be page-aligned (the
// backend wraps it without a copy); positions at or past n_pos are not copied.
typedef struct model_kv_tap {
    float *buf;
    int    n_pos;    // positions buf holds
    int    stride;   // floats a row (at least every layer's kv_dim)
    // The replay hook (CPU only, NULL by default): called after the CPU stores
    // a K (v = 0) or V (v = 1) row, with the row's codes and the floats they
    // came from; a harness may rewrite the codes (adopting the device's at a
    // rounding straddle) before any read of that row.
    void (*hook)(void *ctx, int l, int pos, int v, uint8_t *row, const float *x, int kv_dim);
    void  *ctx;
} model_kv_tap;

typedef enum {
    HEAD_READOUT_FULL   = 0,
    HEAD_READOUT_ARGMAX = 1,
    HEAD_READOUT_TOPK64 = 2,
} model_head_readout_mode;

typedef struct {
    float   p;
    int32_t id;
} model_head_cand;

typedef struct {
    // ---- immutable: file and geometry ----
    gguf_file gf;
    // --mlock succeeded for this mapping, so model_free must unlock it before
    // unmapping. Tracked rather than re-derived: an munlock of a mapping that
    // was never locked is a silent no-op that would hide a failed lock. The
    // ranges are owned by whoever frees the mapping: the shared record's
    // proto when the weights are shared, the model itself otherwise. A
    // sharing instance only copies the flag.
    bool      weights_locked;
    struct model_lock_span *lock_spans;
    uint32_t  n_lock_spans;
    // R18.13: Linux post-bind PTE population (MADV_POPULATE_READ).
    // weights_populated lives on the shared owner when m->W is set, so
    // --parallel N populates once; pop_registered tracks non-shared instances
    // (such as inkling2_loop) in model.c's active-file table.
    bool      weights_populated;
    bool      pop_registered;
    uint64_t  weights_populated_bytes;
    uint64_t  weights_lazy_bytes;
    char     *path;          // owned copy of the load path (shared-weight key)
    bool      file_id_ok;    // stat-backed identity below is valid
    uint64_t  file_size, file_ino;
    int64_t   file_mtime_ns, file_ctime_ns;
    char      arch[32];
    // the architecture's row (arch.h), looked up once at admission; never
    // NULL on a loaded model (an unknown name gets the unknown row)
    const arch_desc *ad;
    // inkling2_loop: the model's own engine and weight source (src/inkling2_model.c), NULL for every other family;
    // when set, the forward, the logits rows and the recurrent seam answer from it and none of the llama-style
    // layer state below is allocated
    void     *ink2;
    void     *nemochonk;
    void     *kimi;
    int       mtp_vocab;
    float     draft_conf_min;
    // R6.68.29: a plan made for --info fit (model_plan): its binders keep the
    // first refusal here (bind_err) and print no informational line; a load
    // clears it before its own plan
    bool      plan_only;
    char      plan_why[240];
    bool      agent_profile;
    uint32_t  agent_protocol_version, agent_tokenizer_version;
    const char *agent_schema_id, *agent_schema_digest;
    gg_str    *agent_required_features;
    uint64_t  n_agent_required_features;
    int       n_layer, n_embd, n_head, n_head_kv, head_dim, n_ff;
    int       n_vocab, n_ctx_train, rope_dim;
    // the longest context this file's admission covers, 0 for none: for a
    // qwen4exp file the CPU route's checked context (QWEN4_CPU_CTX); where a
    // device route is possible the load holds it to the indexer's top_k, the
    // sparse attention the device runs dense (R6.68.55; model_ctx_admit
    // applies it to a load and to the fit)
    int       ctx_cap;
    // How /v1/embeddings reads a vector out: {arch}.pooling_type, llama.cpp's
    // enum (0 none, 1 mean, 2 cls, 3 last, 4 rank). Absent reads as 0, and
    // 0 or 1 pool the mean; model_embed implements 3 as the last position.
    uint32_t  pooling_type;
    // sparse-MoE (0 = dense model). n_ff_exp is the per-expert FFN width.
    int       n_expert, n_expert_used, n_ff_exp;
    float    *moe_logits;  // [n_expert] router scratch (forward, single token)
    float    *shexp_in, *shexp_g, *shexp_u, *shexp_o;  // shared-expert scratch
    float    *moe_sel_scores;   // [n_expert] selection scores when biased/grouped
    float    *moe_group_score;  // [n_expert_groups] group-limited top-k scratch
    float    *moe_gate;    // [n_ff_exp]
    float    *moe_up;      // [n_ff_exp]
    float    *moe_dexp;    // [n_embd] one expert's down output
    float    *moe_out;     // [n_embd] weighted expert-sum accumulator
    float    *gemma_scr;   // [4][n_embd] gemma-4 MoE per-token scratch (rin, xn, mlp, xn2);
                           // heap, not VLAs: the forward runs on 512 KB server threads
    // Grouped-by-expert prefill scratch (sized for a full prompt batch): route
    // all tokens, then run each expert once over ALL its routed tokens as a
    // batched matmul instead of one-at-a-time. Decode (n==1) never uses these.
    float    *moe_out_b;   // [n_batch][n_embd] per-token output accumulator
    float    *moe_lat;     // [n_batch][moe_latent] the latent experts' input
    float    *moe_dall;    // [n_batch][n_expert_used][n_embd] each token's expert
                           // outputs, summed in the ROUTER's order at the end
    float    *moe_gath;    // [n_batch][n_embd] one expert's gathered inputs
    float    *moe_gate_b;  // [n_batch][n_ff_exp] batched gate
    float    *moe_up_b;    // [n_batch][n_ff_exp] batched up
    float    *moe_dexp_b;  // [n_batch][n_embd] batched down output
    int      *moe_sel;     // [n_batch][n_expert_used] per-token selected experts
    float    *moe_selw;    // [n_batch][n_expert_used] per-token renormalized weights
    float    *moe_trace_norms; // [n_batch][n_expert_used] scratch: L2 norm of
                                // each selected expert's own FFN output this
                                // forward, filled only when RUNNER_MOE_TRACE is
                                // set (moe_ffn_grouped's prefill path needs it
                                // held across its per-expert loop, since trace
                                // emission there happens per-token afterward)
    int      *moe_gidx;    // [n_batch] current expert's token indices
    float    *moe_gw;      // [n_batch] current expert's per-token weights
    int       fwd_pos;     // starting KV position of the batch this forward call
                            // is processing; RUNNER_MOE_TRACE reads it to log
                            // each routed token's absolute sequence position
    float    *moe_probe_hist;  // [3][n_batch][n_embd] ring of the last three
                                // gemma-4 layers' post-attention hidden states,
                                // for RUNNER_MOE_PROBE's lookahead router replay
    int       moe_probe_depth; // how many of the 3 ring slots are valid for
                                // the forward call in progress (reset with
                                // fwd_pos; layer 0 always sees 0)
    bool      rope_neox;     // NeoX-style rotation (qwen2) vs adjacent pairs (llama)
    float     rms_eps, rope_base;
    float     rope_mscale;   // YaRN attention magnitude scale (1.0 = off)
    float     embd_scale;    // token embedding multiplier (gemma: sqrt(n_embd))
    int       swa_window;    // sliding-window size for local layers (0 = none)
    // per-layer geometry overrides (NULL = uniform, use the scalars above);
    // heterogeneous archs (gemma4) vary kv heads / head dim / rope dim per layer
    int      *l_head_kv;     // [n_layer] kv heads per layer
    int      *l_head_dim;    // [n_layer] head dim per layer (K == V required)
    int      *l_rope_dim;    // [n_layer] rotated dims per layer
    bool     *l_is_swa;      // [n_layer] sliding-window layer flags
    // Sublayer removal (--remove-sublayer): a block whose attention or FFN
    // tensors were physically dropped from the file, declared the way
    // llama.cpp's per-layer arrays declare it (a 0 in attention.head_count /
    // head_count_kv, or in feed_forward_length, for that block). NULL when
    // nothing is removed. The forward pass omits the branch (skip_mixer /
    // skip_ffn on the layer) and a removed attention reserves no KV rows.
    bool     *l_no_attn;     // [n_layer] attention removed
    bool     *l_no_ffn;      // [n_layer] FFN removed
    int       n_removed;     // removed sublayers in total (0 = a normal file)
    int       kv_ring;       // rows a sliding layer owns (0 = flat n_ctx rows)
    int       kv_ring_lo;    // oldest position every ring layer still holds
                             // (model_kv_ring_note keeps it; docs/kv-ring.md)
    char      kv_ring_why[192];   // why the ring is on or off, for -v
    // R3.1.7 split attention: 0 decides per call (fewer heads than threads,
    // a long span), 1 always, -1 never. Load sets 0; tests/test_attn_split.c
    // forces 1 and -1. The split is bit-identical, so only speed can differ.
    int       attn_split;
    long      attn_split_runs;  // split passes taken: the gate's engagement check
    // R3.27 batched attention: a prefill batch's (row, head) items in one pool
    // pass; 0 on, -1 one pass per row (RUNNER_ATTN_BATCH=0 sets -1 at load).
    // Bit-identical either way, so only speed can differ.
    int       attn_batch;
    long      attn_batch_runs;  // batched passes taken: the gate's engagement check
    size_t   *kv_off;        // [n_layer+1] element offsets into the V cache and
                             // the K cache alike
    float     attn_scale;    // 0 = default 1/sqrt(head_dim(l)), else fixed
    int       ffn_act;       // ACT_SILU (default) or ACT_GELU (gemma)
    bool      v_rmsnorm;     // weightless per-head RMS norm on V (gemma4)
    bool      qwen35;
    bool      granite_hybrid; // granitehybrid: Mamba-2 recurrent layers interleaved
                              // with GQA attention, per-layer typed off the
                              // attention.head_count_kv array (0 => recurrent)
    bool      nemotron_h;    // nemotron_h (Nemotron-Nano-9B-v2): Mamba-2 / attn /
                             // MLP hybrid, NON-MoE, grouped scan (n_group=8),
                             // NoPE attention, gate-less squared-ReLU MLP
    bool      lfm2;          // lfm2 / lfm2moe (Liquid LFM2, LFM2.5): short-
                             // convolution layers interleaved with GQA
                             // attention, per-layer typed off the
                             // attention.head_count_kv array (0 => conv)
    bool      ffn_relu2;     // gate-less MLP: down(relu(up(x))^2) (nemotron_h)
    bool      moe_gemma;     // gemma-4 dual-branch MoE (CPU-only; no GPU dual-branch kernel yet)
    bool      moe_prefetch;  // hand routed experts to the OS as whole blocks
                             // (only pays when weights exceed RAM)
    bool      ffn_var;       // per-layer FFN widths differ (gemma-4 E2B):
                             // CPU sizes per layer; device backends refuse
    int       full_attn_interval;
    // The recurrent mixer's geometry, set by the bind phase for the families
    // that have one (Gated DeltaNet: qwen35, qwen4exp; Mamba-2: granitehybrid,
    // nemotron_h) and zero on every other: the conv kernel width, the inner
    // (value) width, the state size, the value heads and the groups.
    struct { int conv_kernel, inner, state, v_heads, groups; } ssm;
    float     logit_softcap; // final logits = c*tanh(x/c) when > 0
    float     logit_scale;   // final logits *= this BEFORE the softcap
                             // (muse-glimmer <arch>.logit_scale; 1 = off)
    float     post_norm_eps; // eps for the sandwich norms (post_attention_norm
                             // / post_ffw_norm) ONLY: muse-glimmer fixes these
                             // at 1e-8 while pre-norms keep rms_eps. 0 = use
                             // rms_eps, which every other arch does.
    bool      embd_norm;     // weightless RMS norm on the embedding row
                             // (muse-glimmer), applied where embd_scale is
    float     resid_scale;   // granite muP: BOTH branch outputs (attention
                             // and FFN) x this before their residual adds;
                             // 1 = off, which every other arch keeps
    int32_t  *suppress;      // token ids forced to -inf in the logits
    int       n_suppress;    // (tokenizer.ggml.suppress_tokens)
    const char *think_open, *think_close; // thinking-tag pair (architecture's,
                                          // else the template's), or NULL
    // A family whose think tags are single CONTROL tokens (Apertus, R2.15)
    // has no text pair: think_open stays NULL, so no constraint grows a text
    // prelude it could never satisfy (with think_open set, every tools turn
    // of the family failed). This pair is the chat turn's alone: the engine
    // spells the two tokens and the reasoning split reads them. NULL elsewhere.
    const char *split_open, *split_close;
    bool        think_trim_nl;  // the publisher's template strips newlines at
                                // the close: trailing off the reasoning,
                                // leading off the content (think_trim_newlines)
    gguf_tensor *tok_embd;
    gguf_tensor *output;     // may equal tok_embd (tied)
    float       *out_norm_w;
    float       *out_norm_b;             // output LayerNorm bias (stablelm)
    // The family normalises with LayerNorm (subtract the mean, divide by the
    // standard deviation, scale, then add a bias) rather than RMSNorm. Set
    // from the architecture, and the reason the `stablelm` path was wrong
    // until 2026-09-07: RMSNorm neither centres nor adds the bias, and the
    // GGUF's norm bias tensors were being loaded by nobody.
    bool         norm_layernorm;
    int          norm_groups;     // k2-horizon: the hidden-state RMSNorms
                                  // normalise this many equal slices (0 or
                                  // 1: full width)
    layer_t     *layers;
    // phi3 fuses Q/K/V and the FFN gate/up into single tensors; these are the
    // sliced descriptors the layers point at, owned here so they outlive init
    gguf_tensor *fused_splits;
    float       *rope_inv_freq; // [rope_dim/2], scaling factors folded in
    float       *rope_inv_freq_local; // sliding-window layers, own base, unscaled
    int          rope_dim_local;      // rotated dims on sliding layers
    // phi3 LongRoPE served with a context over the model's original one
    // (R4.40): two factor sets, chosen per sequence as the publisher's code
    // chooses them. A sequence of up to rope_long_from tokens rotates with
    // the short set; a longer one with the long set, from its first token.
    // rope_inv_freq (and a device's copy of it) holds the set this instance's
    // KV rows were made with, and rope_long says which. rope_long_from == 0:
    // the model has one set and none of this applies.
    float       *rope_freq_short, *rope_freq_long;   // [rope_dim/2] each, or NULL
    int          rope_long_from;
    bool         rope_long;
    // ---- per-sequence: mutable state, one set per decoding stream ----
    tpool *tp;               // worker pool used by this instance
    bool cpu_mv_failed;       // a failed CPU projection poisoned this forward
    int    n_ctx, n_batch;
    int    spec_want_all;    // >0: the NEXT forward emits logits for every
                             // column (speculative verify), not just the last
    // RUNNER_DEBUG_ROUTE: why this instance runs on the CPU when a GPU was
    // asked for ("" while it is not), and the last route line printed.
    // Sized to hold ink2_share.why (up to 363 bytes with a 159-byte device name).
    char     route_fallback[512];
    uint64_t route_last;
    // the draft source the engine runs (model_route_draft), "" for none
    char     route_draft[24];
    // the device failed mid-run and the CPU finished it (gpu_runtime_failure):
    // the run's closing speeds are then the CPU's, and say so
    bool     gpu_lost;
    // S2 (R18.12.2): device failed while host KV lagged it and the sync to
    // rescue dirty rows failed; forward must fail cleanly rather than continue
    // on stale host rows until the slot is reset (model_kv_host_wrote(m, 0)).
    bool     kv_sync_failed;
    // the forward paths this instance ran (plan P1): solo, batch, keep, mtp,
    // micro; how many forwards and the widest row count of each
    uint32_t route_runs[MODEL_ROUTE_PATHS];
    int      route_rows[MODEL_ROUTE_PATHS];
    bool     route_micro_tiles_seen; // actual tiled decode since generation began
    // R3.72: which decode positions ran the tiles, at what width (micro_sched.h);
    // allocated at the first tiled step, cleared with route_micro_tiles_seen
    struct micro_sched *micro_steps;
    f16_t *kcache, *vcache;  // [n_layer][n_ctx][kv_dim], fp16 (or q8_0 blocks
                             // when kv_q8 — treated as raw bytes then)
    kv_owner_t kv_owner;     // malloc on CPU/CUDA; backend-owned on Metal
    bool       prefill_pass; // engine_feed is feeding a prompt on a CPU-only run (R3.60)
    bool   kv_q8;            // KV rows stored as q8_0 blocks (CPU and CUDA)
    bool   kv_fp4;           // KV rows stored as fp4 blocks (16 values in 9 bytes)
    bool   kv_split;         // K rows q8_0, V rows fp4 (--kv k8v4): the caches differ
    bool   kv_f32;           // --kv f32 / --train-kv-f32: K and V rows f32, CPU only (kind 3)
    // deepseek2: why this load takes the naive MLA form (training, an adapter at load, per-request adapters),
    // or NULL for the absorbed default (model_load from model_params; bind_meta_deepseek2 reads it)
    const char *mla_naive_why;
    model_kv_tap *kv_tap;    // R6.161.1 test seam (model_params.kv_tap): the pre-quantisation K/V
    float *x, *xb, *xb2, *q, *hb, *hb2;   // [n_batch][dim] activations
    float *k_tmp, *v_tmp;                 // [n_batch][kv_dim]
    float *q_gate;                        // qwen35 full-attention output gate
    float *ssm_qkv, *ssm_z, *ssm_aux;     // qwen35 recurrent scratch
    float *ssm_cw;                         // qwen35 dequantized conv-kernel row
    float *ssm_conv_state, *ssm_state_mem; // qwen35 per-sequence recurrent state
    size_t ssm_conv_floats, ssm_state_floats; // their sizes, for a state comparison (R3.78)
    bool   ssm_state_backend;  // the two above point into backend buffers (Metal)
    // R3.47: the slot of layer l's recurrent state in every per-layer fold
    // buffer (host, device, snapshots, the blob), -1 for a layer without one;
    // n_rec slots in all. NULL: the 1.15.0 layout, slot l of n_layer
    // (RUNNER_KV_RECURRENT_ROWS=1, or a model without recurrent layers).
    int   *rec_slot;
    int    n_rec;
    // Recurrent-state cache seam (SSM tracer 4): a fixed-size snapshot of the
    // conv ring + SSD/DeltaNet state, keyed by the position it was taken at.
    // Recurrent state is a fold, not a prefix — the state at pos n cannot
    // produce the state at k<n — so a rewind/rollback that must land at an
    // earlier position restores this blob when it holds exactly that position,
    // else recomputes from 0. One depth (the last snapshot), which is all the
    // spec-decode/abandoned-step rollback boundary and the CUDA q35_*_prev
    // pattern need; per-slot because each decoding stream owns its own model_t.
    float *ssm_conv_snap, *ssm_state_snap; // snapshot of the two buffers above
    // CPU per-row checkpoints of a keep-forward (speculative verify): slot r
    // holds both buffers' image after row r, so a partially accepted round
    // restores the fold outright instead of re-folding the accepted rows
    // (the device path keeps its own, gpu_recurrent_restore_row)
    float *ssm_conv_keep, *ssm_state_keep;  // [spec_batch][buffer]
    int    ssm_keep_n;                      // rows the last keep-forward filed (0: none)
    bool   ssm_keep_failed;                 // latched for the forward if lazy keep calloc failed
    int    ssm_snap_pos;                   // position that snapshot is valid at, -1 = none
    // Turn mark (tracer 7): a second, independent checkpoint of the same two
    // buffers, taken at a request's prompt boundary so the NEXT request on the
    // slot can resume the fold there instead of re-folding the whole prompt.
    // Lazily allocated at the first mark (one more fold copy of host RAM, only
    // on slots that serve a recurrent model); -1 = none.
    float *ssm_conv_mark, *ssm_state_mark;
    int    ssm_mark_pos;
    float *att, *logits;
    // --- LoRA adapter (adaptation D2): frozen base + low-rank f32 deltas,
    // CPU dense projections. lora is [n_layer][LW_SLOTS] or NULL; lora_id
    // folds into the engine's model identity so cached prefixes can never
    // cross an adapter boundary. Everything that changes what the hooks
    // compute changes it: a load (the file's tensors, alpha and the user
    // scale), model_lora_use (the set's id), train-init (seed and rank),
    // every optimizer step, and a release (0). The DPO bypass is the one
    // exception, and it never outlives the step that brackets it.
    struct lora_w *lora;
    bool     lora_borrowed;  // lora is a per-request adapter's table (R8.6)
    uint64_t lora_id;
    float    lora_alpha;     // adapter alpha (load or train-init), for saving
    struct {
        struct lora_w *tab;
        float          alpha;
        uint64_t       id;
        bool           borrowed;
    } lora_stack[8];         // MODEL_MAX_LORAS: stacked multi-adapter inference
    int      n_lora;
    // R8.25.2 full-weight training: [n_layer][LW_SLOTS] float masters with
    // AdamW state, one per dense projection, in place of an adapter; the
    // projection tensors themselves are the read copy (NULL when off)
    struct full_w *full;
    // D3 activation tape: [n_layer+1][tape_T][residual width] layer entries
    // and the final pre-head residual. Qwen4 stores all HC streams per row.
    // The tapes belong to one backward call.
    float *tape;
    float *ple4_tape;
    uint8_t *qsa_tape;   // [slot][tape_T][packed complete groups]
    // backward-only scratch (R8.9.6): per-owner-layer dK/dV accumulated from
    // the layers that share its cache ([n_layer][T * bw_share_kvmax]), and
    // the per-layer-embedding slices for the window ([T][n_layer][n_embd_ple])
    float *bw_dk_share, *bw_dv_share;
    int    bw_share_kvmax;
    float *bw_ple;
    int    tape_T;
    // Read-only observer of the taped forward: called with position t's
    // logits (the head transforms applied, as the sampler reads them) right
    // after its forward. --train-logprobs reports through it; NULL = off.
    void (*tape_logits_cb)(void *ud, int t, const float *logits);
    void  *tape_logits_ud;
    float *all_logits;       // lazy [spec_batch][n_vocab] (speculative verify)
    int    spec_batch;       // rows all_logits can hold
    bool   spec_exact;       // this keep-forward is a verify round: rows in decode arithmetic
    const int32_t  *spec_tree_pos;   // non-NULL during tree verify: logical RoPE pos [n]
    const uint32_t *spec_tree_mask;  // non-NULL during tree verify: ancestor bitmask [n]
    model_head_readout_mode head_readout_mode; // default HEAD_READOUT_FULL (0)
    float                   head_readout_temp; // sampler temp for HEAD_READOUT_TOPK64
    int                     head_fast_rows;    // >0 when last forward populated fast readout for rows [0..head_fast_rows)
    bool                    head_fetch_failed; // lazy device full-row readback failed
    uint32_t                head_fast_fetched_mask; // bitmask of rows already fetched for current forward
    float                  *head_fast_fetched_ptr[16];
    int32_t                 head_fast_argmax[16];
    model_head_cand         head_fast_topk[16][64];
    uint64_t                head_bytes_avoided; // net logit DtoH bytes saved by GPU head readout
    unsigned long           vgraph_launches;    // fixed-bucket verify CUDA graph replays this turn
    int    xdim;             // row stride for xb and xb2, including DeltaNet output
    int    reserve_vram_pct; // VRAM cap for the GPU backend (0 = free VRAM)
    int    gpu_layers_override; // forced leading GPU layer count (0 = auto)
    int    gpu_window_req;   // model_params.gpu_window: the CUDA prompt window asked for
    int    gpu_instances;    // instances that will share one device upload
                             // (--parallel N): the CUDA split budgets each
                             // one's KV and scratch, the weights once
    int    mtp_layers;       // declared multi-token-prediction blocks excluded
                             // from the backbone; dense decoding never runs
                             // them. With model_params.mtp and exactly one
                             // block, the head below is bound and consumed
                             // by the speculative walk (on the CPU, or on
                             // CUDA with the whole trunk on the device).
    // NextN/MTP predictor head: block n_layer bound as an ordinary attention
    // layer (layers[n_layer], KV region kv_off[n_layer..n_layer+1]) plus the
    // head-specific tensors. The head consumes pairs (h_{p-1}, x_p) at
    // position p, where h is the backbone's final residual (pre-norm) and x
    // the token, and predicts x_{p+1}; the target's verify walk keeps output
    // token-identical to plain decoding.
    // Clef (arch "clef"): the joint schema head over the final hidden
    // states, bound by model_clef_bind and run by clef.c. NULL on every
    // other architecture. Shared host weights, like the norms above.
    struct clef_head *clef;
    // set around a forward whose every row's final residual must land in
    // x on the host (model_hidden_states): a fully offloaded backend
    // copies its rows back as a partial split hands over its boundary
    bool   want_hidden;
    bool   mtp_ready;        // head bound, including its extra layer of tables and KV
    bool   mtp_alloc_failed; // lazy scratch allocation failed, keep the bound layout for teardown
    bool   mtp_external;     // the block came from --mtp-file, not the trunk
    gguf_tensor *mtp_eh_proj;   // [2*n_embd, n_embd]  concat(enorm e, hnorm h)
    float *mtp_enorm_w, *mtp_hnorm_w, *mtp_head_norm_w;
    // hyper-connection heads (qwen4exp): hnorm is per stream [hc*n_embd], the
    // head norm is the block's own stream mixer, and the hidden the head
    // reads and chains is the WIDE residual [hc*n_embd] (mtp_hw below)
    gguf_tensor *mtp_hc_head_down, *mtp_hc_head_up;
    float   *mtp_hmix;       // [n_embd] mixed head input (hyper-connection heads)
    float   *mtp_res;        // [n_batch][mtp_hw] the block's own residual: a drain
                             // must not overwrite trunk rows the engine still reads
    int      mtp_hw;         // hidden width the head consumes: n_embd, or hc*n_embd
    gguf_tensor *mtp_embd, *mtp_head; // per-head or the backbone's shared ones
    float   *mtp_h;          // queue: [n_batch][mtp_hw] previous-position hidden
    int32_t *mtp_tok;        // queue: [n_batch] tokens
    int      mtp_qn;         // queued pairs not yet run through the head
    int      mtp_pos;        // position the next queued pair lands at
    float   *mtp_pending;    // [mtp_hw] h of the last fed position (next pair's h)
    float   *mtp_cat;        // [n_batch * hc][2*n_embd] head input scratch
    float   *mtp_logits;     // [n_vocab] head logits of the last row run
    int      mtp_logits_pos; // position those logits predict (-1 = none)
    float   *mtp_hid;        // [mtp_hw] head hidden of the last row run
                             // (post head norm) -- the chained draft's h
    // Gemma-4 E-series. n_embd_ple > 0 turns on per-layer embeddings;
    // kv_from_start < n_layer turns on shared KV, where every layer at or
    // past it computes no K/V of its own and reads kv_src[l] instead.
    int    n_embd_ple;
    // qwen4exp: hyper-connection count and low rank; the head mixer that
    // replaces output_norm; the wide residual [n_batch][hc * n_embd]; the
    // inject scratch [n_batch][hc]; the PLE hash geometry and table.
    bool   hyper_conn;
    const int32_t *fwd_tokens;                   // this forward's token ids (PLE hash)
    // The tokens this model was fed, seq[0, seq_n), kept only where a backend
    // folds the recurrent state in the host's own memory (ssm_state_backend):
    // a device forward that fails there has no earlier copy of the fold, and
    // the host rebuilds it from these (forward_refold_lost). Recorded by the
    // forward itself, so every caller is covered, a draft model's drafts too.
    int32_t *seq;
    int      seq_n;
    int    hc_count, hc_low_rank;
    int    qwen4_index_heads, qwen4_index_dim;
    bool   qwen4_text_export;                  // Qwen4 layout or tokenizer marker
    bool   qwen4_pruned_experts;               // at least one block below the declared ceiling
    // QSA on the CPU route (R22.11): the indexer scores groups of qsa_ratio
    // tokens and a query attends the top qsa_budget / qsa_ratio complete groups
    // plus its own incomplete group's tokens (model.c, attn_qsa). The state is
    // allocated only when a row can see more complete groups than that (a
    // context of qsa_budget + qsa_ratio or more): per indexed layer (qsa_slot[l],
    // -1 elsewhere) every token's raw index key and every complete group's
    // normed, rotated key, both indexed by position like the KV rows, so a
    // rewind and a re-feed rewrite them as they rewrite the cache.
    bool   qsa;
    int    qsa_ratio, qsa_budget, qsa_n_slots, qsa_groups, qsa_kraw_cap; // qsa_groups: n_ctx / ratio + 1
    // the context was held to qsa_budget for a device route (runtime_context); if the device then does not
    // start, model_alloc_runtime decides the context again for the CPU route (R22.11 PR 3a)
    bool   qsa_device_held;
    int   *qsa_slot;                         // [n_layer + 1]: the trunk's, then the MTP head's block (R22.15)
    float *qsa_kraw, *qsa_kgrp;              // [slots][qsa_kraw_cap][dim], [slots][qsa_groups][dim]
    float *qsa_q, *qsa_k;                    // scratch [B][heads * dim], [B][dim]
    float *qsa_score;                        // scratch [B][2 * qsa_groups]
    float *qsa_gap;                          // [B]: last kept minus first dropped score
    uint8_t *qsa_keep;                       // [B][qsa_groups]: the complete groups row b attends
    uint8_t *qsa_masked;                     // [B]: row b attends a selection, not every position
    float       *hc_head_norm;                  // [hc * n_embd]
    gguf_tensor *hc_head_down, *hc_head_up;
    float       *x_hc, *hc_inject, *hc_mix_lo;  // scratch
    int    ple4_layer;                           // -1 when none
    int    ple4_ngram, ple4_heads_per_gram, ple4_n_heads, ple4_conv_kernel;
    int    ple4_head_dim;                        // embedding_length_per_layer_input
    int32_t ple4_eos;
    uint64_t ple4_mult[8];
    uint32_t ple4_off[64], ple4_vocab[64];
    gguf_tensor *ple4_table;                     // [ple4_head_dim, rows], owned by GGUF
    int32_t *ple4_prev;                          // [n_ctx] token history for the hash
    float  *ple4_emb, *ple4_tmp, *ple4_conv_hist; // scratch; conv_hist's first
                                                  // (K-1)*ngram rows are recurrent STATE
    float  *ple4_hist_snap, *ple4_hist_mark;      // its rollback snapshot and turn mark
    float  *ple4_fwd_snap;                        // pre-forward copy for GPU->CPU fallback rollback
    float  *ple4_hist_keep;  // [(hist + spec_batch)][hcd]: the pre-slide window of a keep-forward
    int     ple4_keep_n;     // rows that keep-forward had (0: none)
    int    kv_from_start;
    int   *kv_src;               // [n_layer] cache-owning layer for each layer
    gguf_tensor *ple_tok_embd;   // [n_embd_ple * n_layer, n_vocab]
    gguf_tensor *ple_model_proj; // [n_embd, n_embd_ple * n_layer]
    float       *ple_proj_norm;  // [n_embd_ple]
    float       *ple;            // scratch [n_batch][n_layer][n_embd_ple]
    float       *ple_tmp;        // scratch [n_batch][n_embd_ple]
    // Sliding-window layers are usually their own rope regime (gemma locals
    // rope at 10k with no scaling while globals run 1M + YaRN). gpt-oss is
    // not like that: llama.cpp passes the same freq_base, freq_scale,
    // ext_factor and attn_factor for EVERY layer and varies only the KV
    // window, so its sliding layers must rope exactly like its global ones.
    // Generalized MoE router (llama.cpp build_moe_ffn). Defaults reproduce the
    // softmax + top-k + renormalize path every currently-certified MoE uses,
    // so an arch that sets none of these is bit-for-bit unaffected.
    int    expert_gating;        // EXPERT_GATE_* above
    // xIELU parameters, one per layer (Apertus publishes them as arrays).
    float *xielu_an, *xielu_ap, *xielu_b, *xielu_eps;
    int    n_ff_shexp;           // shared-expert FFN width (0 = no shared expert)
    int    moe_latent;           // LatentMoE expert width (0 = experts at n_embd)
    int    n_expert_groups;      // >1 enables group-limited top-k (DeepSeek V3)
    int    n_group_used;         // groups kept when n_expert_groups > 1
    float  expert_w_scale;       // 0 or 1 = no scaling
    bool   expert_norm_w;        // renormalize the selected weights
    // Llama-4 attention knobs. Both default off, so every other arch is
    // untouched. NoPE: every no_rope_layer_step-th layer skips rope entirely.
    // Attention temperature: on those SAME layers (and only those — it is the
    // else-branch of the rope test in llama.cpp's llama4 graph) Q is scaled by
    // a per-token factor that grows with position.
    int    no_rope_layer_step;    // 0 = every layer ropes
    bool   nope_on_full;          // muse-glimmer: rope exactly the sliding
                                  // layers; full-attention layers are NoPE.
                                  // Follows l_is_swa (a bool pattern array in
                                  // the GGUF) rather than a periodic step.
    int    attn_temp_floor_scale;
    float  attn_temp_scale;
    float  attn_temp_offset;
    bool   attn_temp_all;         // mistral3: the temperature scales Q on
                                  // every layer, after its rope (llama 4
                                  // applies it on the NoPE layers only)
    bool   swa_rope_global;
    bool   gptoss;           // gpt-oss: attention sinks + swiglu_oai + MoE
    // olmo2 (R4.50.1): no pre-norms (each branch's OUTPUT is normed, post_attn_norm_w / post_ffn_norm_w), one RMS norm
    // over the whole q and k projections rather than per head, and sliding layers that rotate at the global base
    // unscaled (rope.freq_base_swa when the file has it), not at the 10k other families default to
    bool   post_norm_only;
    bool   qk_norm_full;
    bool   swa_base_global;
    // TEST-ONLY (R4.50.3): tests/test_lora_grad.c's live control sets it, nothing else does. The QK-norm ADJOINT is
    // then taken per head while the forward stays full width, a wrong gradient the FD gate must fail on.
    bool   test_qk_bw_per_head;
    bool   flint;            // flint: sinks + QK norms + NoPE full layers + MoE
                             // biases; no GPU kernels for those yet
    // deepseek2 (R4.4.5 step b): multi-head latent attention on the CPU. The
    // naive form: each token's latent is decompressed into per-head K and V
    // (layer_t.wkv_b), laid out in head_dim (key_length) wide heads as
    // Q, K = [pe | nope] (rope on the leading rope_dim dims) and V =
    // [v | 0], so the shared attention kernels run unchanged; the first
    // mla_v_dim of each head's output are packed before attn_output.
    bool   deepseek2;
    int    mla_kv_lora;      // attention.kv_lora_rank (512 on V2-Lite)
    int    mla_q_lora;       // attention.q_lora_rank (0: a plain attn_q)
    int    mla_v_dim;        // attention.value_length (128)
    int    mla_qk;           // attention.key_length (192): the publisher's head width
    bool   mla_absorb;       // the absorbed form: one 576-wide KV head [k_pe | latent],
                             // Q per head [q_pe | k_b^T q_nope]; RUNNER_MLA_NAIVE=1 keeps
                             // the naive form (the identity gate's oracle)
    float *mla_scratch;      // per row: kv_a, normed latent, kv_b out, q-lora
    bool   attn_qkv_split;   // spark2_5: Q, K and V fused in blk.N.attn_qkv
                             // (FFN separate), sliced at bind time
    bool   attn_gate_heads;  // spark2_5: the output gate is one sigmoid per
                             // HEAD (blk.N.attn_gate is n_embd x n_head),
                             // scaling all head_dim outputs of that head
    bool   attn_out_gate;    // afmoe: per-element sigmoid output gate from a
                             // separate blk.N.attn_gate projection of the
                             // normed block input (Qwen "G1"), applied to the
                             // concatenated heads before attn_output. Reuses
                             // the qwen35 q_gate scratch; CPU only for now.
    int    n_dense_lead;     // afmoe leading_dense_block_count: the first N
                             // layers of an n_expert>0 model are plain dense
                             // FFN (no router). 0 everywhere else.
    bool   cpu_moe;          // keep sparse expert FFNs on the host while CUDA
                             // runs the remaining tensors/layers
    bool  *moe_host;         // [n_layer] per-layer expert placement under
                             // cpu_moe: true = this layer's expert FFN runs on
                             // the host. NULL when cpu_moe is off (no layer
                             // bounces). Decided once per file at upload and
                             // shared by every instance on that upload.
    int    cpu_moe_layers;   // requested host-expert layer count (params copy)
    // RUNNER_MOE_HOT (R3.30): a host layer's experts the CUDA upload keeps in
    // a device hot bank. [n_layer * n_expert] slot of each expert in its
    // layer's bank, -1 = host; NULL when the knob is unset.
    int   *moe_hot_slot;
    int   *moe_hot_n;        // [n_layer] slots in each layer's hot bank
    int    moe_hot_total;    // slots over every layer
    int    moe_auto_placed;  // --cpu-moe auto: device expert banks the last plan placed
    int    moe_auto_trim;    // --cpu-moe auto: banks to hold back after a device
                             // init ran out of memory (model.c retries gpu_init)
    int    gpu_layers;       // leading layers run on GPU (n_layer = full,
                             // <n_layer = partial offload, CPU finishes the rest).
                             // Decided by the first instance to upload a given
                             // file and reused by every instance sharing it, so
                             // parallel slots cannot end up on different splits.
    // R3.60: the route identity, kept once computed (model_route_hash) with
    // what it was computed for; a transition (a device falling back to the
    // CPU, model_route_transition) makes the next call recompute it
    uint64_t    route_hash;
    const void *route_gpu;
    int         route_layers;
    unsigned    route_epoch, route_hash_epoch;
    bool        route_known;
    int         test_route_flip_at;   // RUNNER_TEST_ROUTE_FLIP_AT at load: a forced transition there, -1 none
    void  *gpu;              // active GPU backend context (NULL = CPU path).
    struct gpu_ink2 *metal_products; // Qwen4 host state with Metal weight projections.
    // Each Qwen4 instance owns its device copies. Keep counters even
    // when the slot table itself could not be allocated.
    struct q4_lora_dev {
        uint64_t id;
        struct q4_lora_pair *pair;
        int n, n_pairs;
        size_t bytes;
        long n_dev, n_host, n_fail;
        bool attempted;
    } metal_lora;
    void  *train_gpu;        // D8 training context (cuda.c): device twin of
                             // the backward's transposed matvec, weights
                             // cached on first use. NULL = CPU backward.
                             // Independent of `gpu` — the model itself stays
                             // CPU-resident under --train.
    int64_t train_xielu_pieces[3]; // the last backward's xIELU pre-activations
                             // by piece (below eps, eps..0, above 0), for the
                             // gradient gate to show every piece was fed
    bool   train_dev;        // R8.19 device mode: every weight product of a
                             // training step and of its evals on train_gpu
                             // (gpu_train_mm), tolerance-equivalent to the
                             // CPU, not its bytes (--train-gpu)
    bool   train_resident;   // R8.24.1 B R1/R2: this step's taped forward and backward run resident
    bool   train_res_failed; // a resident round failed: the step fails (the host holds no tape)
    long   train_res_windows; // backward windows that ran resident (lbw_resident_begin)
    bool   train_res_head;    // R3: this resident step's head runs on the device
    long   train_res_head_windows; // windows whose head ran on the device (the gate reads it)
    long   train_res_steps;   // training steps every window of which ran resident (main.c),
                              // the record's products.resident_steps
    long   train_res_adam_steps; // R4: steps whose optimizer ran on the device
                              // (model_lora_res_adam_step), products.resident_adam_steps
    bool   train_opt_dev;     // R4: the device holds the run's AdamW moments
    bool   train_opt_host_old; // ... and the host's copies are older than the device's
    bool   train_opt_pull_fail; // a test seam (RUNNER_TEST_TRAIN_OPT_PULL_FAIL): their pull fails
    bool   train_dev_ffn;    // R8.24.1 B: within a device-mode backward, the
                             // gated FFN (products, adapter, activation) runs
                             // on the device (gpu_train_ffn_*)
    uint64_t train_gpu_budget; // --train-gpu-budget: the device bytes the
                             // weights may take, 0 = the free memory measured
                             // at the start; which weights fit decides the
                             // adapter's bits, so this is an input the
                             // record names
    int    train_gpu_err;    // why gpu_train_init declined: 1 no usable
                             // device, 2 the budget is not free on it
    bool   train_dn_lost;    // R8.21: a DeltaNet layer's recurrent state
                             // held on the device could not be brought back
                             // to the host; the step that saw it fails
    void  *gpu_owner;        // backend resource owner, possibly retained after
                             // m->gpu is detached so CPU fallback can keep
                             // reading backend-owned unified-memory KV.
    struct vram_lease *vram; // this instance's entry in the cross-process VRAM
                             // registry (NULL on CPU-only runs, which are never
                             // accounted and never refused)
    struct runner_vision_model *vision;  // shared vision encoder (--mmproj), not owned by model_t
    struct runner_mm_turn      *mm_turn; // active turn's image embeddings & M-RoPE table, owned per instance
    struct dflash_rt           *dflash;     // owned DFlash2 runtime when this model_t is a DFlash2 draft handle
    struct dflash_rt           *dflash_tap; // weak tap on a target model_t while a DFlash2 draft is attached
    // The immutable half above is not owned by this instance: it belongs to a
    // refcounted record holding the mmap, the parsed metadata, the layer array
    // and every f32 conversion, shared by every model_t loaded from the same
    // file with the same weight-side parameters. Every pointer in the
    // immutable section aliases into it, so field access is unchanged and only
    // ownership moved. NULL only for a load that failed before publishing.
    struct model_weights *W;
} model_t;
// per-layer geometry accessors: uniform models keep the scalars, heterogeneous
// archs (gemma4) override per layer
// Per-layer tables have n_layer entries; the NextN/MTP head at index n_layer
// takes the model-wide value (its block has the backbone's attention shape).
static inline int model_head_dim(const model_t *m, int l) {
    return (m->l_head_dim && l < m->n_layer) ? m->l_head_dim[l] : m->head_dim;
}
static inline int model_n_head_kv(const model_t *m, int l) {
    return (m->l_head_kv && l < m->n_layer) ? m->l_head_kv[l] : m->n_head_kv;
}
static inline int model_kv_dim(const model_t *m, int l) {
    return model_n_head_kv(m, l) * model_head_dim(m, l);
}
static inline int model_q_dim(const model_t *m, int l) {
    return m->n_head * model_head_dim(m, l);
}
// The shared xb2 rows hold the gated DeltaNet heads before ssm_out.
// Their total width is independent of both query and embedding widths.
// The full Metal backend has a dedicated dn_y buffer for these rows.
static inline int model_xdim(const model_t *m, int max_q_dim) {
    int width = max_q_dim > m->n_embd ? max_q_dim : m->n_embd;
    return m->qwen35 && m->ssm.inner > width ? m->ssm.inner : width;
}
// The factor set a sequence of seq_len tokens rotates with (R4.40).
static inline bool model_rope_wants_long(const model_t *m, int seq_len) {
    return m->rope_long_from > 0 && seq_len > m->rope_long_from;
}
// Put this instance on the set a sequence of seq_len tokens rotates with.
// true when the set changed: every KV row the instance holds was rotated
// with the other one, so the caller recomputes the sequence from position 0.
bool model_rope_for_len(model_t *m, int seq_len);
// A backend that cannot change sets per sequence: keep the long set for
// every sequence, as before R4.40, and say what that costs a short prompt.
void model_rope_one_set(model_t *m, const char *who);

// dst[j] = num[j] / den[j], each the correctly rounded float quotient: how
// every rotary factor table is built (R6.78). dst may be num. Declared for
// the LongRoPE gate, which checks the rounding exactly.
void model_rope_div_factors(float *dst, const float *num, const float *den, int n);

static inline int model_rope_dim(const model_t *m, int l) {
    return (m->l_rope_dim && l < m->n_layer) ? m->l_rope_dim[l] : m->rope_dim;
}
// CUDA and Metal both support a softmax router with optional renormalisation
// after top-k. A router bias rides the matvec tail. Selection-only biases,
// group-limited top-k and weight scaling require separate handling.
static inline bool model_moe_router_is_plain_any_norm(const model_t *m) {
    return m->expert_gating == EXPERT_GATE_SOFTMAX &&
           m->n_expert_groups <= 1 &&
           (m->expert_w_scale == 0.0f || m->expert_w_scale == 1.0f);
}
// Does layer l apply rope? llama.cpp: n_no_rope_layer_step > 0 &&
// (il + 1) % n_no_rope_layer_step != 0.
// muse-glimmer instead ropes exactly its sliding layers (use_rope =
// is_swa(il)), whose pattern is a per-layer bool array, so nope_on_full
// follows l_is_swa rather than a periodic step.
static inline bool model_layer_ropes(const model_t *m, int l) {
    if (m->nope_on_full) return m->l_is_swa != NULL && m->l_is_swa[l];
    return !(m->no_rope_layer_step > 0 &&
             (l + 1) % m->no_rope_layer_step == 0);
}
// A bound predictor is one additional indexed attention block. Keep the
// fit and the device's placement/offset walks on the same layer boundary.
static inline bool model_qsa_indexed_layer(const model_t *m, int l, bool mtp) {
    return m->layers && l >= 0 &&
           (l < m->n_layer || (mtp && l == m->n_layer)) &&
           m->layers[l].idx_wq != NULL;
}

// R22.13 PR 3d: rotary width for Qwen4's sparse-attention indexer on layer l.
// Matches transformers 5.27.0 modeling_qwen4.py: Qwen4TextQSAIndexer.forward
// (lines 313, 327-329) applies apply_rotary_pos_emb to both index Q and group K
// using the same position_embeddings that Qwen4TextAttention.forward (429-441)
// applies to attention Q/K. Both CPU (attn_qsa) and CUDA (tile_qsa_prep) read
// this one helper so they always agree on whether and how many dims to rotate.
static inline int model_qsa_rope_dim(const model_t *m, int l) {
    return model_layer_ropes(m, l) ? model_rope_dim(m, l) : 0;
}
// The per-token Q scale of the attention temperature, from llama.cpp's
// llm_graph_input_attn_temp::set_input. Returns 1 when the knob is off.
static inline float model_attn_temp(const model_t *m, int pos) {
    if (m->attn_temp_scale == 0.0f || m->attn_temp_floor_scale == 0) return 1.0f;
    return logf(floorf(((float)pos + m->attn_temp_offset) /
                       (float)m->attn_temp_floor_scale) + 1.0f)
           * m->attn_temp_scale + 1.0f;
}
// Whether layer l scales Q by that temperature: llama 4 on the layers that
// skip rope (instead of the rotation), mistral3 on every layer (after it).
static inline bool model_temp_applies(const model_t *m, int l) {
    return m->attn_temp_scale != 0.0f && (m->attn_temp_all || !model_layer_ropes(m, l));
}
static inline float model_rope_mscale(const model_t *m, int l) {
    bool local = m->l_is_swa != NULL && m->l_is_swa[l];
    return (local && !m->swa_rope_global) ? 1.0f : m->rope_mscale;
}
static inline bool model_is_swa(const model_t *m, int l) {
    return m->l_is_swa != NULL && l < m->n_layer && m->l_is_swa[l];
}
// Does this layer recycle its rows? Only sliding layers do, and only when the
// ring is narrower than the context (otherwise it would save nothing).
static inline bool model_kv_is_ring(const model_t *m, int l) {
    return m->kv_ring > 0 && m->kv_ring < m->n_ctx && model_is_swa(m, l);
}
// Rows layer l owns. The ONE place that answers it; every size, offset and
// index below is derived from this so a ring cannot be half-applied.
static inline int model_kv_rows(const model_t *m, int l) {
    return model_kv_is_ring(m, l) ? m->kv_ring : m->n_ctx;
}
// Where absolute position p lives in layer l's rows.
static inline int model_kv_row_at(const model_t *m, int l, int p) {
    return model_kv_is_ring(m, l) ? p % m->kv_ring : p;
}
// Is ANY layer ringed? The flat-row call sites (see model_kv_byte_off) use
// this to refuse rather than to read past an allocation.
static inline bool model_kv_ring_active(const model_t *m) {
    if (m->kv_ring <= 0 || m->kv_ring >= m->n_ctx || !m->l_is_swa) return false;
    for (int l = 0; l < m->n_layer; l++) if (m->l_is_swa[l]) return true;
    return false;
}
// The ring's low watermark (docs/kv-ring.md). A write of positions
// [pos, pos + n) overwrites the slots of [pos - R, pos + n - R), so the oldest
// position still held is max(lo, pos + n - R); a write at 0 starts afresh.
// Every forward that writes KV notes it (model_forward_batch, the microbatch).
static inline void model_kv_ring_note(model_t *m, int pos, int n) {
    if (!model_kv_ring_active(m)) return;
    int lo = pos == 0 ? 0 : m->kv_ring_lo, w = pos + n - m->kv_ring;
    m->kv_ring_lo = w > lo ? w : lo;
}
// Can this instance resume at `keep` (attend from position keep on, with the
// rows it holds)? Position keep reads [keep - swa_window + 1, keep), which
// must all still be held. keep = 0 reads nothing. Always true without a ring.
// The one rule rewind, the prefix cache and the state snapshots ask.
static inline bool model_kv_ring_resumes(const model_t *m, int keep) {
    if (!model_kv_ring_active(m) || keep <= 0) return true;
    int need = keep - m->swa_window + 1;
    return (need > 0 ? need : 0) >= m->kv_ring_lo;
}
// R8.34: the attention scale 1 / sqrt(width) as a strict build computes it
// (the square root, then the divide, each rounded), in every build. Under
// -ffast-math GCC on x86 took it from an approximate reciprocal square root,
// a bit off at widths such as 24, 96 and 168; Apple clang kept the divide.
float  model_scale_inv_sqrt(int width);
// R8.34: MLA's scale mscale^2 / sqrt(qk), as a strict build computes it
float  model_scale_mla(float mscale, int qk);
// Layer l's attention scale: the model's own, or 1 / sqrt(its head width) as above. Defined in model.c beside the
// two helpers, not inline here: an inline in this header must not need a symbol that only some includers link
// (tests/test_metal_ownership.m compiles metal.m without model.c), and the scale's one strict copy stays in model.c.
float  model_attn_scale(const model_t *m, int l);
// bytes per cached KV row / per layer start, honoring the storage format.
// q8_0 packs each 32 values into a 34-byte block; kv_dim is always a
// multiple of 32 when kv_q8 is enabled (checked at load)
// The K cache and the V cache each have a storage KIND (0 f16, 1 q8_0, 2
// fp4) and, since --kv k8v4, the two may differ, so every byte offset and row
// size in the engine names the cache it addresses: the *_k_* family for K,
// the *_v_* family for V, and the *_sum forms where an account wants both.
// fp4 packs 16 values into 9 bytes, q8_0 32 into 34, f16 2 each.
static inline int model_kv_kind_k(const model_t *m) {
    if (m->kv_f32) return 3;   // --kv f32 and --train-kv-f32 (R8.25.2, R6.32), CPU only
    return m->kv_fp4 ? 2 : (m->kv_q8 || m->kv_split) ? 1 : 0;
}
static inline int model_kv_kind_v(const model_t *m) {
    if (m->kv_f32) return 3;
    return (m->kv_fp4 || m->kv_split) ? 2 : m->kv_q8 ? 1 : 0;
}
// deepseek2's absorbed form keeps one [k_pe | latent] row per token and layer
// and reads V as that same row: the output takes only V's latent slice, which
// is K's (attn_output, k_mla_v_absorb). So the V table IS the K table: one
// allocation, V's offsets land on K's rows, the store writes K only, and every
// copy and account skips V (R3.31; it allocated and wrote a second 576-wide
// table until then, 62,208 against 31,104 B a token at f16). Only while the
// two share a format: under --kv k8v4 (K q8_0, V fp4) V keeps its own table.
static inline bool model_kv_v_shared(const model_t *m) {
    return m->mla_absorb && model_kv_kind_k(m) == model_kv_kind_v(m);
}
// the KV cache type as --kv spells it: receipts, the route, --info, KV
// snapshots and session images all name it this way
static inline const char *model_kv_name(const model_t *m) {
    return m->kv_f32 ? "f32" : m->kv_fp4 ? "fp4" : m->kv_split ? "k8v4" : m->kv_q8 ? "q8" : "f16";
}
// The KV formats a geometry can take (R6.68.40). Attention cuts a layer's row
// at kvh * head_dim, so a quantized format applies only when every head is a
// whole number of its blocks: q8_0 (and k8v4, whose K rows are q8_0) 32
// values, fp4 16; f16 and f32 take any width. head_dim[l] for each of the n
// trunk layers, or NULL when they all share `scalar` (model_t's own
// l_head_dim / head_dim). bind_kv_layout and --info fit both ask this, so a
// fit cannot offer a format its load would decline.
enum { MODEL_KV_FMT_Q8 = 1u << 0, MODEL_KV_FMT_K8V4 = 1u << 1, MODEL_KV_FMT_FP4 = 1u << 2 };
static inline unsigned model_kv_formats(const int *head_dim, int n, int scalar) {
    unsigned ok = MODEL_KV_FMT_Q8 | MODEL_KV_FMT_K8V4 | MODEL_KV_FMT_FP4;
    for (int l = 0; l < n; l++) {
        int hd = head_dim ? head_dim[l] : scalar;
        if (hd % 32) ok &= ~(unsigned)(MODEL_KV_FMT_Q8 | MODEL_KV_FMT_K8V4);
        if (hd % 16) ok &= ~(unsigned)MODEL_KV_FMT_FP4;
    }
    return ok;
}
static inline size_t kv_bytes_of_kind(int kind, size_t e) {
    return kind == 3 ? e * sizeof(float) : kind == 2 ? e / 16 * 9
         : kind == 1 ? e / 32 * 34 : e * sizeof(f16_t);
}
static inline size_t model_k_bytes_of(const model_t *m, size_t e) {
    return kv_bytes_of_kind(model_kv_kind_k(m), e);
}
static inline size_t model_v_bytes_of(const model_t *m, size_t e) {
    return kv_bytes_of_kind(model_kv_kind_v(m), e);
}
static inline size_t model_k_row_bytes(const model_t *m, int l) {
    return model_k_bytes_of(m, (size_t)model_kv_dim(m, l));
}
static inline size_t model_v_row_bytes(const model_t *m, int l) {
    return model_v_bytes_of(m, (size_t)model_kv_dim(m, l));
}
// The bytes a V row owns: 0 when V is the K table (model_kv_v_shared), so
// snapshots, host-device copies and accounts skip it. Reads still address V
// through model_v_row_bytes and model_v_byte_off, which land on K's rows.
static inline size_t model_v_row_bytes_own(const model_t *m, int l) {
    return model_kv_v_shared(m) ? 0 : model_v_row_bytes(m, l);
}
// K row + V row: the per-position cost accounts use
static inline size_t model_kv_row_bytes_sum(const model_t *m, int l) {
    return model_k_row_bytes(m, l) + model_v_row_bytes_own(m, l);
}

// Reservation auto-fit (`-c 0` with --reserve-ram/--reserve-vram): how many
// context tokens fit a budget once the weights and every slot's activation head
// are paid for, and the clamp that turns that into a context length. Public so
// the arithmetic can be gated without a machine big enough to reach the regime.
#define MODEL_AUTOFIT_HEAD (256u << 20)   // activations + slack, per slot
long long model_autofit_tokens(uint64_t budget, uint64_t weights,
                               uint64_t head_per_seq, uint64_t kv_per_tok,
                               int n_seq);
int       model_autofit_clamp(long long best, int n_ctx_train);
// The GPU split's decisions as pure arithmetic, shared by the CUDA loader,
// the Metal wrap and --fit (see model.c): the leading-layer fit, the full
// split's output charge, and --cpu-moe auto's expert banks with the retry
// trim. Public so every boundary is gated without a device.
// The device-side rules a plan prices with: a separately uploaded tensor's
// allocation rounding, and an integrated device's RAM cap.
#define GPU_PLAN_GRAN ((uint64_t)2 << 20)
uint64_t  gpu_plan_binding_bytes(uint64_t nbytes, bool bound);
uint64_t  gpu_plan_unified_cap(uint64_t budget, uint64_t ram_available);
int       gpu_plan_runs(const uint64_t *off, const uint64_t *len, int n, uint64_t gap,
                        uint64_t *lo, uint64_t *hi);
int       gpu_plan_prefix(const uint64_t *cost, int n, int cap, uint64_t budget,
                          uint64_t *used);
bool      gpu_plan_full_split(int *layers, int n_layer, uint64_t *used,
                              const uint64_t *cost, uint64_t tail, uint64_t budget,
                              bool *gave_back);
int       gpu_plan_expert_banks(const bool *is_moe, const uint64_t *bank,
                                int layers, uint64_t owed, uint64_t budget,
                                uint64_t *used, bool *host, int trim,
                                int placed_before);
// The device offload budget the layer fit may spend, from the driver's free
// memory view bounded by the OS video-memory budget for this process where
// the OS publishes one (WDDM), capped by --reserve-vram; *headroom is what
// the fit must additionally hold back for the driver context, PTX JIT, the
// allocator's own slack and the OS reserve: the larger of 512 MiB and one
// sixteenth of the budget, since a flat 512 MiB let a 12 GB card fill to
// 11.7 GB and page, and a 16 GB slice run its last allocation into the
// wall. Public so the arithmetic is gated without a card.
// R6.141: ONE pure budget calculation feeding every CUDA placement and fit
// path (generic loader, --fit, --kv-ring auto, auto-fit context, and
// inkling2_loop). `already_held` is bytes already allocated by this placement
// before the query (0 for the generic loader; fit_reserved_bytes() for
// inkling2_loop) and is deducted from --reserve vram=P's share of total VRAM;
// `driver_free` and `os_budget - os_usage` already reflect it.
typedef struct {
    uint64_t budget;        // effective remaining device budget (bytes)
    uint64_t headroom;      // generic loader headroom: max(512 MiB, budget / 32)
    uint64_t driver_free;   // driver's free view (bytes)
    uint64_t driver_total;  // device's total memory (bytes)
    uint64_t os_budget;     // OS video-memory budget for this process (0 if !os_known)
    uint64_t os_usage;      // OS video-memory usage for this process (0 if !os_known)
    uint64_t os_avail;      // os_budget > os_usage ? os_budget - os_usage : 0
    uint64_t reserve_cap;   // driver_total / 100 * reserve_pct (0 if reserve_pct <= 0)
    bool     os_known;      // true when an OS budget (or test seam) was supplied
    bool     os_bound;      // true when os_avail strictly narrowed the effective budget
    bool     reserve_bound; // true when --reserve vram=P strictly narrowed the effective budget
} model_gpu_budget_info;

uint64_t  model_gpu_budget_plan(uint64_t driver_free, uint64_t driver_total,
                                bool os_known, uint64_t os_budget, uint64_t os_usage,
                                int reserve_pct, uint64_t already_held,
                                model_gpu_budget_info *out);
// Parse RUNNER_TEST_GPU_OS_BUDGET="<budget_bytes>[,<usage_bytes>]". Pure,
// strict decimal parsing (rejects empty, negative, overflow, trailing junk).
bool      model_parse_os_budget_seam(const char *s, uint64_t *budget,
                                     uint64_t *usage);

uint64_t  model_gpu_budget(uint64_t driver_free, uint64_t driver_total,
                           bool os_known, uint64_t os_budget, uint64_t os_usage,
                           int reserve_pct, uint64_t *headroom);
// Ring row admission without signed overflow: returns n_ctx when the window
// plus one in-flight batch would not make a smaller allocation.
int       model_kv_ring_rows(int window, int batch, int n_ctx);
enum { KV_RING_AUTO = 0, KV_RING_ON = 1, KV_RING_OFF = 2 };
// Effective --kv-ring mode with RUNNER_KV_RING applied; *src names the winner.
int       model_kv_ring_resolve(int mode, const char **src);
// Whether to warn that the KV cache, not the model's own size, is what pushed
// layers off the device -- the one case a smaller -c can take back.
bool      model_kv_trade_note(int gpu_layers, int n_layer, uint64_t kv_dev,
                              uint64_t weights);
// R3.47: where layer l's recurrent state sits in a per-layer fold buffer,
// and how many slots such a buffer has (model_t.rec_slot)
static inline size_t model_rec_slot(const model_t *m, int l) {
    return m->rec_slot ? (size_t)m->rec_slot[l] : (size_t)l;
}
static inline size_t model_rec_count(const model_t *m) {
    return m->rec_slot ? (size_t)m->n_rec : (size_t)m->n_layer;
}
// Which layer physically owns layer l's KV rows. Identity everywhere except
// gemma4 E-series shared-KV layers, which compute no K/V and read an earlier
// layer's cache. l == n_layer is the total-size sentinel and never remapped.
static inline int model_kv_owner(const model_t *m, int l) {
    return (m->kv_src && l < m->n_layer) ? m->kv_src[l] : l;
}
// Byte offset of layer l's rows in the V cache (its owner's rows under
// shared KV); the K form is below and differs under k8v4.
static inline size_t model_v_byte_off(const model_t *m, int l) {
    size_t e = m->kv_off[model_kv_owner(m, l)];
    return model_v_bytes_of(m, e);
}
// Byte offset of layer l's rows in the K cache (its owner's rows under shared
// KV); it differs from the V offset only in bytes, under k8v4.
static inline size_t model_k_byte_off(const model_t *m, int l) {
    return model_k_bytes_of(m, m->kv_off[model_kv_owner(m, l)]);
}
// Bytes covering the first `l` layers' K rows (differs from the V number
// under k8v4).
static inline size_t model_k_boundary_bytes(const model_t *m, int l) {
    return model_k_bytes_of(m, m->kv_off[l]);
}
// THE FLAT-ROW ASSUMPTION, and the two features that still depend on it.
//
// Every layer's cache is n_ctx rows indexed by ABSOLUTE position: row p of
// layer l lives at model_kv_byte_off(m, l) + p * model_kv_row_bytes(m, l),
// for every p in [0, n_ctx). Two engine features bake that in by copying a
// contiguous [0, n) run rather than asking per row:
//
//   1. pfx_save / pfx_load  (engine.c) -- prefix-cache snapshot and install
//   2. engine_rewind        (engine.c) -- partial reuse of a slot's own KV
//
// CUDA's kv_upload / kv_copyback used to be two more sites. Ring support made
// them layout-aware: they mirror the whole ring rather than interpreting an
// absolute [lo, hi) span. Keep enumerating backend mirrors when this layout
// changes; their removal from the refusal list is not permission to skip them.
//
// A layout where a layer owns FEWER than n_ctx rows -- a sliding-window ring
// being the obvious one, since a local layer can never read past swa_window
// (see the t0 clamp in model.c's attention loop) -- breaks both unless they
// refuse it. A one-shot -p never touches the prefix cache, so the memory-safety
// bug is invisible to the most common smoke path.
//
// So: ANY change to KV row addressing enumerates these features first. Changing
// the allocation without changing them is not a partial implementation, it is
// an out-of-bounds write that most test paths will not reach.
// Bytes covering the first `l` layers' cache rows -- the raw cumulative
// boundary. Unlike model_kv_byte_off(), this does NOT redirect through
// model_kv_owner(): that redirect answers "where does layer l's own data
// live", which is wrong for a boundary/count question. Sizing the whole host
// cache (l = n_layer) or a partial device split's buffer (l = gpu_layers)
// needs this one -- calling model_kv_byte_off(m, gpu_layers) instead
// undersizes the buffer whenever gpu_layers itself lands on a shared-KV
// layer, since it would be redirected back to that layer's (earlier) owner.
static inline size_t model_v_boundary_bytes(const model_t *m, int l) {
    size_t e = m->kv_off[l];
    return model_v_bytes_of(m, e);
}
// K + V raw cumulative boundary: allocation and device-split accounting
static inline size_t model_kv_boundary_bytes_sum(const model_t *m, int l) {
    return model_k_boundary_bytes(m, l) +
           (model_kv_v_shared(m) ? 0 : model_v_boundary_bytes(m, l));
}
void        model_ple_prepass(model_t *m, const int32_t *tokens, int n,
                              const float *x, float *out, float *scratch);
// cpu_moe_layers sentinels; any value >= 0 is a literal host-expert layer count
enum { CPU_MOE_ALL = -1, CPU_MOE_AUTO = -2 };

typedef struct {
    int   gpu_mode;    // GPU_AUTO | GPU_OFF
    int   n_threads;   // worker threads for this instance (0 = 1)
    // When the count above came from the small "GPU does the math" default
    // and the architecture turns out to be CPU-forced (the recurrent qwen3.5
    // path has no GPU kernels), model_load raises the pool to this cap
    // instead. 0 = the user pinned -t or a CPU reservation; never raise.
    int   cpu_fallback_threads;
    int   n_ctx;       // 0 = default (min(train ctx, 4096)), or reservation
                       // auto-fit when a reservation is set
    int   n_batch;     // prompt batch size, 0 = default 64
    float rope_base;   // >0 overrides model rope theta
    float rope_scale;  // >0 forces linear rope scaling by this factor
    float yarn_factor; // >1 compounds a model's native YaRN scaling
    bool  verbose;
    // resource reservation: percentage of *total* VRAM / RAM this instance
    // may use (0 = unmanaged). With -c 0, the context window is sized to
    // fill whatever the reservation leaves after the weights — small models
    // grow their context into the reserved room, capped at the train ctx.
    int   reserve_vram_pct;
    // force exactly this many leading layers onto the GPU (the rest run on the
    // CPU); 0 = auto-fit to available/reserved VRAM. Like llama.cpp's -ngl.
    int   gpu_layers_override;
    // CUDA prompt window to build for, in columns (a multiple of 64): 0 picks
    // it from the memory the split leaves spare (model_gpu_window). Set by
    // --verify from the record, because the window decides which kernel route
    // a prompt's last partial tile takes and so belongs to the arithmetic.
    int   gpu_window;
    // Keep sparse MoE expert FFNs in system RAM while the CUDA backend runs
    // attention, norms, embeddings/output and any dense layers. This is
    // tensor-role placement, distinct from the leading-layer split above.
    bool  cpu_moe;
    // How many MoE layers keep their experts on the host, when cpu_moe is set.
    // CPU_MOE_ALL reproduces the original all-or-nothing flag; CPU_MOE_AUTO
    // fills the remaining VRAM budget with expert banks and hosts the rest;
    // N >= 0 hosts exactly the deepest N MoE layers (device-resident experts
    // stay a leading run, matching the leading-layer split's direction).
    int   cpu_moe_layers;
    int   reserve_ram_pct;
    // How many sequences will share this reservation. A reservation is a
    // budget for the whole server, and its two halves scale differently: the
    // weights are uploaded once and shared, the KV cache and activation head
    // are paid per slot. 0 or 1 means a lone sequence. The -c 0 auto-fit
    // sizes the context by it (an explicit -c is the caller's own
    // arithmetic), and the CUDA split budgets that many instances of KV and
    // scratch (model_t.gpu_instances), so every slot fits the split the
    // first one decides.
    int   n_seq;
    // --wait-for-vram: seconds to queue behind other registered runners rather
    // than refusing outright. 0 = refuse immediately (the default).
    int   vram_wait_secs;
    // Sibling slot loaded synchronously on the startup thread while this
    // process already holds earlier slots (server_run's i >= 1 loop, per-slot
    // drafts, microbatch companion instances): queue behind other runner
    // processes when wait_secs > 0, but never self-wait behind our own PID's
    // startup slots.
    bool  vram_sibling_slot;
    // Borrowed only during a sibling load on the server startup thread.
    const model_t *nc_weights_from;
    // --vram-priority / RUNNER_VRAM_PRIORITY: advisory small-integer tag on
    // this claim, default 0. Shown in the refusal listing; among several
    // --wait-for-vram waiters on one GPU, decides who is admitted first once
    // space frees (see vram_claim's header comment for the exact, bounded
    // rule). No effect at all outside a --wait-for-vram queue.
    int   vram_priority;
    // Load cancellation: asked at each poll of the --wait-for-vram queue, where
    // a stop makes the load fail promptly (vramreg.h). The serving layer sets
    // it; standalone loads leave it NULL.
    const struct vram_cancel *load_cancel;
    // store the KV cache as q8_0 instead of fp16: halves cache bytes, so it
    // roughly doubles the context that fits a given VRAM/RAM reservation.
    // Lossy — output is NOT token-identical to an fp16 cache — so f16 stays
    // the default. Requires every layer's head_dim to be a multiple of 32.
    bool  kv_q8;
    // store the KV cache as fp4 blocks (E2M1 values, one UE4M3 scale per 16
    // channels, no second-level scale; quantised after RoPE): about a quarter
    // of the f16 bytes, so twice the context of q8. Lossier than q8; f16 stays
    // the default. Requires every layer's head_dim to be a multiple of 16.
    bool  kv_fp4;
    // K rows q8_0 and V rows fp4 (--kv k8v4): measured 2026-09-18 as the
    // side that survives 4 bits (K does not); about 41% of the f16 bytes.
    bool  kv_split;
    // R4.48.8.5: --kv f16 asked by name (f16 is also the default when nothing is asked), so an engine without an f16
    // cache (inkling2_loop) can say it keeps its own
    bool  kv_f16;
    // R8.25.2: K and V rows as f32 (kind 3), for a training run only
    // (--train-kv-f32); the CPU path, no tied V, never asked by inference
    bool  kv_f32;
    // true when --kv (or --train-kv-f32) was explicitly passed by the caller
    bool  kv_given;
    // optional pre-opened multimodal vision model (mmap-loaded before model_lora_load so joint adapters bind cleanly)
    struct runner_vision_model *vision;
    bool  vision_auto;
    // R4.48.19: a training load (--train, --dpo, and a training record's replay). inkling2_loop takes its reference
    // route then, whose float32 matrices its backward reads (the fast route serves views of the stored rows).
    bool  train;
    // --kv-ring (docs/kv-ring.md): KV_RING_AUTO (0, the default) gives
    // sliding-window layers only their window when the weights and the flat
    // cache would not fit the device budget (or, on the CPU, available RAM);
    // KV_RING_ON and KV_RING_OFF force it. RUNNER_KV_RING overrides either.
    int   kv_ring;
    // --moe-prefetch: hand routed experts to the OS as whole blocks before the
    // FFN reads them. 0 = auto (platform default: on for Apple Silicon when
    // weights exceed available RAM, off elsewhere — the A/B'd split), 1 =
    // force on, -1 = force off. A flag rather than env-only because a GUI
    // relaunch (a LaunchAgent) does not inherit a shell's environment.
    int   moe_prefetch;
    // --mlock: wire the mmap'd weights into RAM so the OS cannot reclaim them.
    // Opt-in and fail-soft by design: locking 5 GB on a 16 GB laptop can cause
    // the pressure it was meant to prevent, so a refusal is reported and the
    // load continues. Without it, weights are clean file-backed pages and are
    // the first thing a loaded machine evicts.
    bool  mlock;
    // --yield-on-request: opt in to the cooperative VRAM yield primitive.
    // --serve polls vram_yield_requested() for the resident model only while
    // idle between requests (no --ttl/-m swap concept applies otherwise), and
    // on a hit releases it cleanly and logs why. Off by default: nothing
    // outside this process can make it give memory back except this flag.
    bool  yield_on_request;
    bool  mtp;         // consume a declared NextN/MTP head (speculative drafts)
    bool  no_mtp;      // --no-mtp: skip charging/binding a default NextN/MTP head (nemochonk)
    int   hot_experts; // --hot-experts N: override VRAM hot routed experts/layer
    bool  hot_experts_given;
    float pcie_frac;   // --pcie-frac F: dual-bus async PCIe 5.0 x8 warm-expert stream fraction [0, 1]
    int   mtp_vocab;   // --mtp-vocab N: optional draft LM-head vocabulary prefix trim (0 = full vocab)
    float draft_conf_min; // --draft-conf-min P: minimum draft softmax probability [0, 1] to chain drafts (0 = off)
    // --mtp-file: a companion GGUF carrying the NextN/MTP block the main file
    // was exported without (llama.cpp's MTP-only layout: the same arch and
    // depth, nextn_predict_layers 1, the block at index n_layer). Implies mtp.
    const char *mtp_path;
    // Target adapter is part of the load contract, including server slot
    // copies and lazy reloads. Path is borrowed for the params' lifetime;
    // scale is explicit (0 is a valid no-op), ignored when path is NULL.
    const char *lora_path;
    // per-request adapters will be served (--adapter NAME=PATH with --serve): an adapter can arrive after the
    // load, so a model whose cheapest form cannot carry one (deepseek2's absorbed MLA) loads the form that can
    bool  lora_requests;
    // Borrowed only for --info fit with one or more --adapter options.
    const char *const *fit_adapter_paths;
    int   fit_adapter_count;
    const char *lora_sig;   // R1.2.3: explicit OMS bundle for lora_path (NULL: PATH.sig)
    float lora_scale;
    const char *lora_extra_paths[8];
    float       lora_extra_scales[8];
    int         n_lora_extra;
    model_kv_tap *kv_tap;   // R6.161.1 test seam: see model_kv_tap; NULL in every real load
} model_params;

enum { MODEL_MAX_LORAS = 8 };

// R4.12.6: the publisher sampling defaults the file carries (sample.h).
// A value outside its range (temp outside [0,10], top_p outside (0,1], min_p
// outside [0,1], a negative or fractional top_k) is ignored, not trusted.
void   model_sampling_file(gguf_file *gf, sampler_file *out);
bool   model_load(model_t *m, const char *path, const model_params *p);
// LoRA adapter loading (adaptation D2): llama.cpp adapter-GGUF naming
// (blk.N.<proj>.weight.lora_a/_b + adapter.lora.alpha), f32 tensors, dense
// transformer projections (attn q/k/v/output, ffn gate/up/down), CPU path
// only. Fails closed — unknown target, shape/rank mismatch, unsupported
// arch or a GPU-resident model refuse with a named reason. user_scale
// multiplies the adapter's alpha/r (1.0 = as trained).
bool   model_lora_load(model_t *m, const char *path, float user_scale);
bool   model_lora_append(model_t *m, const char *path, float user_scale);
int    model_lora_count(const model_t *m);
bool   model_lora_slot_at(const model_t *m, int adapter_idx, int layer, int slot,
                          const float **a, const float **b, int *r, float *scale,
                          int *n_in, int *n_out);
void   model_lora_free(model_t *m);
// Per-request adapters (R8.6): an adapter parsed once against a model's
// geometry by the same refusals --lora applies, then BORROWED by any model of
// that geometry for one request at a time (model_lora_use; NULL removes it).
// The model never frees a borrowed table. A model using the full device
// graph or owning a --lora adapter refuses a swap. Qwen4's hybrid graph
// can switch adapters and releases the previous device copies on a swap.
typedef struct lora_set lora_set;
lora_set *model_lora_set_load(model_t *m, const char *path, float scale);
void      model_lora_set_free(lora_set *ls);
uint64_t  model_lora_set_id(const lora_set *ls);
bool      model_lora_use(model_t *m, const lora_set *ls);
// --info adapter: whether a device load of this file adds an adapter's deltas on the device (Qwen4's Metal products
// route requested, unless the TEST-ONLY host-delta control holds them on the host)
bool      model_qwen4_lora_device(const model_t *m);
// --- adaptation D3: backward through the LoRA path (CPU reference).
// model_lora_backward teacher-forces toks[0..n) from position 0 (clobbering
// KV rows [0,n)), computes the summed NLL over transitions, and ACCUMULATES
// dL/dA, dL/dB for every adapted projection into the adapter's grad buffers
// (allocated on first use; model_lora_grad_zero clears them). Frozen base
// weights receive no gradient; activation gradients flow through them via a
// transposed quantized matvec. Fails closed (false) on any feature outside
// the reference scope: GPU-resident, recurrent, MoE, q8 KV, the FFN
// activations gpt-oss and apertus use, the weightless V norm, per-layer
// embeddings, sinks and tied or absent V.
// test hooks for the finite-difference gate: the forward's gated activation
// and the backward's d/dg of act(g), dispatched on the activation kind
float  model_ffn_act(int act, float g, float u);
float  model_ffn_act_deriv(int act, float g);
// gpt-oss's clamped GLU adjoint (the backward's own): d gate and d up for the upstream gradient dh at (g, u)
void   model_ffn_oai_bw(float g, float u, float dh, float *dg, float *du);
// R8.24.1 B1: dh*u*act'(g) and dh*act(g), the gate and up sites' expressions
float  model_ffn_dg(int act, float dh, float u, float g);
float  model_ffn_du(int act, float dh, float g);
// R8.24.1 B2: one row through the host's rmsnorm (o = x*r*w, w NULL the
// weightless form) and its adjoint (dx += r*w*dy - c*x), for the device twins' gate
void   model_rmsnorm(float *o, const float *x, const float *w, int n, float eps);
void   model_rmsnorm_bw(const float *x, const float *w, const float *dy, float *dx,
                        int n, float eps);
// R8.24.1 B3: one position's row through the host's rope_apply (adjoint 0)
// or rope_unapply (adjoint 1), for the device twins' gate
void   model_rope_ref(model_t *m, float *v, int n_heads, int pos, int layer, int adjoint);
// R8.24.1 B4: the forward's attention over T positions through the host's
// attn_run (causal, a sliding window of swa rows, 0 none), for the device twin's gate
// R8.24.1 B, the resident step's scope (out/r8241/B-resident-design.md), by
// shape. resident_shape: the facts the planes and the scope depend on, filled
// from a model by model_resident_why or by hand in the gate. The widths are
// each layer's largest; adapter_floats is the sum over every slot with an
// adapter of r (n_in + n_out); avail the device bytes the planes may take
// beside the weights.
typedef struct {
    int n_layer, n_embd, q_dim, kv_dim, n_ff, n_head, T, rank_max;
    size_t k_row_b, v_row_b;
    long long adapter_floats;
    size_t avail;
} resident_shape;
// the device bytes the resident step's planes take: the tape, the training
// K/V rows, the residual and dx, a layer's work planes, the attention
// backward's probability blocks, the adapters with their gradients
size_t model_resident_need(const resident_shape *rs);
// NULL when the step's T, rank and planes are within the resident scope, else why
const char *model_resident_shape_why(const resident_shape *rs);
// NULL when layer l's shape is within the resident scope for a step of T rows, else why
const char *model_resident_layer_why(const model_t *m, int l, int T);
// NULL when the whole step of T rows can run resident within avail device
// bytes beside the weights, else the first reason it runs the slot path
const char *model_resident_why(const model_t *m, int T, size_t avail);
// R8.24.1 B, the attention slots' scope by shape: NULL when layer l's
// attention over n rows from pos can run through the device twin, else why not
const char *model_attn_dev_why(const model_t *m, int l, int pos, int n, int hd, int n_kv,
                               int q_dim, int out_stride);
bool   model_attn_ref(int T, int n_head, int kv_mul, int hd, int swa, float scale,
                      int kind_k, int kind_v, const void *kc, const void *vc,
                      size_t k_row_b, size_t v_row_b, const float *q, float *ao);
// R8.24.1 B5: the head through the host's code, for the device twin's gate:
// apply_head_transforms then train_row_lse on one row (the transformed target
// logit out), and head_rows_bw's per-row adjoint (no teacher) on rows in place
double model_head_fw_ref(float *logits, int V, float logit_scale, float softcap,
                         const int32_t *suppress, int n_suppress, int target,
                         float *z_target);
bool   model_head_bw_ref(float *probs, int V, int rows, float logit_scale, float softcap,
                         const int32_t *suppress, int n_suppress, const int32_t *targets,
                         const float *pos_w);
// R8.24.1 B7: adam_buf over n parameters. The four buffers must be disjoint.
void   model_adam_ref(float *th, const float *g, float *mo, float *vo, size_t n, float lr,
                      float b1, float b2, float eps, float wd, float bc1, float bc2);
// R8.24.1 B R4: model_lora_grad_scale's loop over n floats (k_tscale's gate)
void   model_grad_scale_ref(float *g, size_t n, float f);
// R8.24.1 B6: one site's adapter through the host's code (lora_apply, then the
// backward's four passes) on caller arrays, for the device twins' gate
bool   model_lora_site_ref(int r, int n_in, int n_out, int nb, float s,
                           const float *A, const float *B, const float *x,
                           const float *dy, float *y, float *ga, float *gb,
                           float *dx);
// test hooks: the serving xIELU and the backward's derivative (R8.27)
float  model_xielu(float x, float an, float ap, float b, float eps);
float  model_xielu_deriv(float x, float an, float ap, float b, float eps);
bool   model_lora_backward(model_t *m, const int32_t *toks, int n,
                           double *loss_out);
// weighted variant: pos_w[t] scales transition t (predicting toks[t+1]) in
// both loss and gradient; 0 masks it out entirely (prompt masking /
// advantage weighting). NULL = all ones.
bool   model_lora_backward_w(model_t *m, const int32_t *toks, int n,
                             const float *pos_w, double *loss_out);
// R8.15, distillation: a teacher's distribution per transition. Transition t
// (the one scoring toks[t+1]) lists k distinct token ids at ids[t*k ..] with
// their natural-log probabilities at logp[t*k ..], the teacher's top-k over
// the full vocabulary. The rest of the vocabulary is one tail bucket holding
// the mass the list leaves. KD_K_MAX bounds k.
enum { KD_K_MAX = 1024 };
typedef struct {
    int k;
    const int32_t *ids;
    const float *logp;
} lora_teacher;
// model_lora_backward_w with the teacher as the target: per transition,
// KL(teacher top-k + tail || student, coarsened the same way), weighted by
// pos_w exactly as the cross-entropy is. A one-hot teacher (k 1, logp 0 on
// toks[t+1]) is the weighted cross-entropy, loss and gradient bit for bit.
bool   model_lora_backward_kd(model_t *m, const int32_t *toks, int n,
                              const float *pos_w, const lora_teacher *tch,
                              double *loss_out);
// --- adaptation D4: fresh trainable adapters (A seeded, B zero -> exact
// no-op start), one AdamW step from the accumulated gradients (byte-
// deterministic), and the adapter-GGUF writer (the format --lora reads).
// R8.25.2 full-weight training. Every dense projection (attn q/k/v/o, ffn
// gate/up/down) of an F32 file gets an f32 master in a private buffer, which
// the forward and the backward read in place of the mapped bytes, so a saved
// variant holds exactly what the last step read. A quantized file is refused:
// a Q8_0 read copy trained through the shipped grid was measured no better
// than quantizing the float variant afterwards (R8.25.2.2). The dense gradient
// dW += dy^T x is accumulated at every projection site of the adapter
// backward, each row over positions in ascending order.
bool   model_full_train_init(model_t *m, char *why, size_t cap);
bool   model_full_on(const model_t *m);
// R18.11: anything only training allocates is present: the full-weight masters, the activation tape,
// backward scratch, the device training context, or an adapter slot's gradients or AdamW moments.
// A model that only serves, with or without an adapter, must answer false.
bool   model_has_training_state(const model_t *m);
void   model_full_grad_zero(model_t *m);
void   model_full_grad_scale(model_t *m, float f);
bool   model_full_grad_norms(model_t *m, double *max_out, double *mean_out);
bool   model_full_adam_step(model_t *m, float lr, float beta1, float beta2,
                            float eps, float wd, int step);
// the trained tensors (count, parameters)
int    model_full_count(const model_t *m, uint64_t *params);
// Write a variant: src_path (the file the model was loaded from) with every
// trained tensor replaced by its master. Offsets and types are unchanged, so
// every other byte is src_path's.
bool   model_full_write(model_t *m, const char *src_path, const char *out_path,
                        char *why, size_t cap);
// test hook: a site's gradient (n_out rows of n_in floats), or NULL
const float *model_full_grad(const model_t *m, int layer, int slot, int *n_in, int *n_out);
const float *model_full_master(const model_t *m, int layer, int slot);
void   model_full_free(model_t *m);
// Gate A2's hook (RUNNER_TRAIN_FULL_DUMP): every trained tensor's gradient L2
// norm to PREFIX.norms.json, and the whole gradient of each tensor named in
// `full` (comma-separated GGUF names) to PREFIX.NAME.f32
bool   model_full_dump(const model_t *m, const char *prefix, const char *full);
bool   model_lora_train_init(model_t *m, int rank, float alpha,
                             uint64_t seed);
// R8.24.1: --train-gpu's forward scratch registered with the training
// context (gpu_train_pin) for faster copies; no value depends on it
void   model_train_pin_scratch(model_t *m);
bool   model_lora_adam_step(model_t *m, float lr, float beta1, float beta2,
                            float eps, float wd, int step);
// R8.24.1 B R4: the step's optimizer on the device, after a step every
// window of which ran resident (main.c): the norms (the step log's, and the
// non-finite check) from the host's code on the host's copy of the
// gradients, then on the device the scale and AdamW on the sites' own
// gradients, checked finite there too, the moments kept on the device across
// steps (up from the host's when those are newer: a resume, a host step, the
// first step), then A and B back to the host.
// scale: the mean's 1 / wsum, as model_lora_grad_scale takes it; 1 for none.
// 1: done (*gmax, *gmean set); 0: not here, the host's step runs (why said
// once on stderr); -1: the device failed (said), the step fails; -2: a
// gradient is not finite, and nothing has changed.
int    model_lora_res_adam_step(model_t *m, float scale, float lr, float beta1, float beta2,
                                float eps, float wd, int step, double *gmax, double *gmean);
// R4: AdamW's bias correction 1 - beta^step, as a T3 build's powf gives it,
// in every build (the device optimizer's; the CPU trainer keeps powf)
float  model_adam_bias_corr(float beta, int step);
// R4: a fresh adapter's A init range 1 / sqrt(n_in) and its scale alpha /
// rank, a T3 build's in every build
float  model_lora_init_scale(int64_t n_in);
float  model_lora_alpha_scale(float alpha, int rank);
// R8.30: the rope inverse frequencies base^(-2j/dim), j below half: the model's
// rope table (and its local one), which every back end's rope is built from
void   model_rope_inv_freq_fill(float *out, int half, float base, int dim);
// R22.11: transformers' default-rope recipe, Qwen4 text exports only: 1 / float32(base ** float32(2j / dim))
void   model_rope_inv_freq_fill_pub(float *out, int half, float base, int dim);
// the strict double log those functions use (pmath.h's pm_log_d as a T3 build
// computes it, in every build), for the gate
double model_strict_log_d(double x);
bool   model_lora_save(model_t *m, const char *path);
// a separate engine's backward (nemochonk): a projection site's adjoint (the frozen base's transposed product into
// dxin, and with an adapter there dA/dB and its share of dxin), and a frozen projection's transposed product; both add
bool   model_lora_site_backward(model_t *m, int l, int slot, const gguf_tensor *w, const float *xin, const float *dy,
                                float *dxin, int n_in, int n_out, int nb);
bool   model_matvec_t_add(model_t *m, const gguf_tensor *w, const float *dy, float *dx, int n_in, int n_out, int nb);
// a separate engine's adapter hook (nemochonk): y[nb][ys] += scale * B (A x) on projection (layer, slot)
bool   model_lora_apply_slot(model_t *m, int layer, int slot, float *y, int ys, const float *x, int xs, int n_in,
                             int n_out, int nb);   // true: an adapter sat on the slot and was applied
// The largest rank among the adapter's projections; 0 without an adapter.
int    model_lora_rank(const model_t *m);
void   model_lora_grad_zero(model_t *m);
// The adapted projection sites, in the order every consumer walks them. A
// backend applying the adapter itself (cuda.c) needs to name them, so the
// enum is public rather than private to model.c.
// The first seven are the dense transformer projections. LW_QKV through
// LW_ALPHA belong to Gated DeltaNet. Both Gated DeltaNet and Mamba-2
// have an ssm_out projection (LW_SSMO). Only Mamba-2 uses LW_SSMI.
// LW_KVA and LW_KVB name DeepSeek2's attn_kv_a_mqa and attn_kv_b.
enum { LW_Q, LW_K, LW_V, LW_O, LW_GATE, LW_UP, LW_DOWN,
       LW_QKV, LW_ZGATE, LW_BETA, LW_ALPHA, LW_SSMO, LW_KVA, LW_KVB, LW_SSMI, LW_SLOTS };
// Whether an adapter declaring adapter_arch may apply to a model of
// model_arch: the same architecture, or a qwen35 adapter on clef, whose
// backbone is qwen35 under its own key prefix (an adapter trained on the
// Qwen3.5/3.8 backbone and converted by llama.cpp says "qwen35").
// Header-only so the merge (quantize.c, linked without model.c into its own
// test binaries) applies the same rule as the loader.
static inline bool model_lora_arch_ok(const char *model_arch, const char *adapter_arch) {
    if (!model_arch || !adapter_arch) return false;
    return strcmp(model_arch, adapter_arch) == 0 ||
           (strcmp(model_arch, "clef") == 0 && strcmp(adapter_arch, "qwen35") == 0);
}
// An adapter tensor's values, converted to f32: true when every one is
// finite, else false having said which tensor and what it holds (R6.68.116).
// Both adapter readers ask it (lora_parse_tensor for --lora, --adapter and a
// training run's adapter; merge_set_resolve for --merge-lora): a NaN or an
// infinity in A or B is a NaN or infinite delta on every weight its row
// touches. fpclass.h's tests: fast math folds isfinite(), and LLVM turns a
// plain exponent-bits test back into it.
static inline bool model_lora_values_finite(const char *name, const float *v, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        if (!fp_finite_f32(v[i])) {
            fprintf(stderr, "error: adapter tensor '%s' is not finite: element %lld "
                    "is %s\n", name, (long long)i,
                    fp_nan_f32(v[i]) ? "NaN" : v[i] < 0 ? "-infinity" : "infinity");
            return false;
        }
    }
    return true;
}
// What a backend needs to apply the adapter at one projection site: the f32
// A [r][n_in] and B [n_out][r] host buffers, the rank, and the scale already
// folded to (alpha/r) * user scale. false = no adapter on that (layer, slot),
// which is the common case and not an error.
// The two eligibility questions --adapt-info answers (R8.9.1): can an adapter
// be served on this model, and can one be trained on it. Each is the check
// the real operation runs, with the reason it would print.
bool   model_lora_serve_supported(const model_t *m, char *why, size_t cap);
bool   model_lora_train_supported(model_t *m, char *why, size_t cap);

typedef struct {
    int window;
    uint64_t activation_tape, ple_tape, qsa_tape, scratch, adapter, total;
    // deepseek2: the KV a training load's naive MLA form holds beyond the absorbed rows a plain load's fit counts
    uint64_t kv_form;
} model_train_workspace;
bool model_qwen4_train_workspace(const model_t *m, int window, int batch, int rank,
                                 model_train_workspace *out);
// deepseek2's CPU LoRA training workspace, planned in the naive MLA form a training load takes, at a context of
// n_ctx rows (the KV the form adds over the absorbed rows included)
bool model_fit_mla_train(gguf_file *g, int window, int batch, int rank, int n_ctx, bool kv_f32,
                         model_train_workspace *out);
bool model_fit_qwen4_train(gguf_file *g, int window, int batch, int rank,
                           model_train_workspace *out);

// CPU training tape and Qwen4's frozen residual operators. HC takes one
// row in reverse. The combine starts dx with the identity contribution,
// and the mix adds the branch and injection contributions. PLE4 adds its
// window's contributions in place to the gradient of its output residual.
typedef struct {
    const float *norm;
    const gguf_tensor *down, *up, *inject;
} model_hc_weights;
size_t model_lora_tape_width(const model_t *m);
bool model_lora_tape_begin(model_t *m, int T);
void model_lora_tape_end(model_t *m);
void model_hc_mix(model_t *m, const model_hc_weights *w, float *out, int stride, int n);
void model_hc_combine(model_t *m, const float *branch, int stride, int n);
bool model_hc_mix_bw(model_t *m, const model_hc_weights *w, const float *x,
                     const float *dy, const float *di, float *dx);
void model_hc_combine_bw(const model_t *m, const float *inject, const float *branch,
                         const float *dy, float *dx, float *db, float *di);
bool model_ple4_bw(model_t *m, float *dx);

bool   model_lora_slot(const model_t *m, int layer, int slot,
                       const float **a, const float **b, int *r, float *scale,
                       int *n_in, int *n_out);
// FD-test access: the parameter / gradient buffer for (layer, slot, which)
// where slot indexes [q,k,v,o,gate,up,down] and which is 0=A 1=B; returns
// NULL if that slot has no adapter. *count = element count.
float *model_lora_param(model_t *m, int layer, int slot, int which,
                        int *count);
float *model_lora_gradbuf(model_t *m, int layer, int slot, int which,
                          int *count);
bool   model_lora_grad_alloc(model_t *m);

// --- pairwise (DPO) support. Three small primitives, no new kernel: a DPO
// step's gradient is beta*sigmoid(r_l - r_w) times the DIFFERENCE of two
// weighted-CE gradients, and model_lora_backward_w already supplies those
// with a sign (pos_w is linear, negatives included).
//
// The reference policy is these same weights with the adapter bypassed, so
// pi_ref needs no second model in memory: bypass(true) stashes every slot
// scale and zeroes it, bypass(false) restores.
//
// REFUSES a GPU-resident model, and that refusal is the point. These are the
// HOST scales; a device-bound adapter carries its own cached copy, so on the
// GPU path the bypass would change nothing, pi_ref would silently equal
// pi_theta, every margin would be exactly 0, and a DPO run would report a
// falling loss while learning nothing. --train is CPU-only today so the
// situation cannot arise, which is precisely why it has to fail loudly the
// day that changes rather than train against the wrong reference.
bool   model_lora_bypass(model_t *m, bool on);
// Forward-only weighted NLL over exactly the transitions
// model_lora_backward_w scores, with no tape and no reverse sweep: what a
// reference log-probability costs when no gradient is wanted. mask NULL =
// all ones; a zero entry drops that transition.
bool   model_seq_nll(model_t *m, const int32_t *toks, int n,
                     const float *mask, double *nll_out);
// Multiply every gradient buffer by f. The DPO scalar is only known after
// both halves of the pair have been accumulated, so it is applied here
// rather than folded into pos_w.
void   model_lora_grad_scale(model_t *m, float f);
// R8.17, the distillation recipe in --train: per-layer gradient norms (the
// largest and the mean; false on a non-finite gradient), the AdamW moments to
// and from a checkpoint's sidecar, and a forward-only evaluation of one row.
bool   model_lora_grad_norms(model_t *m, double *max_out, double *mean_out);
bool   model_lora_optim_write(model_t *m, FILE *f);
bool   model_lora_optim_read(model_t *m, FILE *f, char *why, size_t cap);
// R4: the device's AdamW moments back into the host's when the device's are
// newer (a no-op otherwise); false, with the error on stderr, when they did
// not come back. A checkpoint calls it before it installs anything, so the
// pull that can fail runs while the previous checkpoint is still whole.
bool   model_lora_optim_sync(model_t *m);
typedef struct {
    double loss, weight;          // weighted loss sum, and the weights' magnitude
    long   top1_topk, top1_vocab;  // top-1 agreements over the positions
    long   positions;
} lora_eval_acc;
bool   model_lora_eval_row(model_t *m, const int32_t *toks, int n,
                           const float *pos_w, const lora_teacher *tch,
                           lora_eval_acc *acc);

// The identity a shared-weights record is keyed on: which file this actually
// is, beyond the path it was spelled with. Every keyed view of a file — the
// host parse in model.c, the device upload in cuda.c, and the prefix-cache key
// — goes through it, so it lives in one place and reports its own failures.
// `ctime` is optional (nullable). A NULL `registry` suppresses the diagnostic
// for callers whose load path has already reported the loss.
//
// Returns false when the file cannot be identified, and SAYS SO on stderr with
// the errno, naming `registry` and the consequence. That diagnostic is the
// point of the function: an unidentifiable file is loaded privately, which
// silently turns off weight sharing AND lets the instance re-decide its own
// CPU/GPU split. Nothing else on either platform notices — the Windows mmap
// path uses GetFileSizeEx and the POSIX one fstat, so a broken stat() shows up
// nowhere else in a load. A correctness difference hiding inside an
// optimization's fallback is exactly the 2026-08-04 shared-weights split
// defect (see the CHANGELOG entry for the fix).
//
// RUNNER_TEST_NO_FILE_ID forces the failure so the fallback is reachable from a
// test on a machine where stat() works; see `make test-shared-noid`.
bool   model_file_identity(const char *path, const char *registry,
                           uint64_t *size, uint64_t *ino,
                           int64_t *mtime, int64_t *ctime);

// The model-aware pool factory also reserves the worker matvec arena. A
// server replacing a one-thread load pool must use this same factory.
tpool *model_tpool_create(const model_t *m, int threads);
uint64_t model_mv_scratch_bytes(const gguf_file *g, int threads);
void   model_free(model_t *m); // frees everything incl. GPU context and mmap
void   model_mm_clear(model_t *m);
void   model_mm_set_turn(model_t *m, struct runner_mm_turn *mm);
// process n tokens starting at position pos; returns logits of the last
// token if want_logits, else NULL
float *model_forward_batch(model_t *m, const int32_t *tokens, int n, int pos,
                           bool want_logits);
// single-token convenience wrapper
float *model_forward(model_t *m, int token, int pos);
// The instance cannot publish another row from its current state: a CPU
// matvec failed, a KV state could not be synchronized, or Inkling 2's device
// failed. Ordinary GPU failures that recover on the CPU do not set this.
bool   model_forward_failed(const model_t *m);
// The last forward returned no row due to a failed operation or refusal.
bool   model_forward_errored(const model_t *m);

// ---- recurrent-state cache seam (SSM tracer 4) -------------------------
//
// The KV cache rests on "any prefix of a stored sequence is a valid snapshot"
// (engine.c Fact 1). Recurrent (SSM) state has NO such property: it is a fold
// over the whole prefix, so the state after position n cannot reproduce the
// state after k<n. These make that state a first-class, snapshot-able object
// so a rewind, an abandoned step, a rejected speculative draft or a warm-cache
// fork can checkpoint and restore it instead of silently carrying the wrong
// fold. The blob is FIXED-size (independent of context length): the conv ring
// plus the SSD/DeltaNet state, for every recurrent layer. State lives on the
// model_t and each decoding stream owns its own model_t, so the (slot,pos) key
// the design names is (this model_t, pos).
//
// True for qwen35 / granitehybrid / nemotron_h once their state is allocated.
bool model_has_recurrent(const model_t *m);
// R4.48.57: whether --resume could load this model's session image (model.c); ENGINE_STATE_UNRESUMABLE says why not
bool model_state_resumable(const model_t *m);
// R22.11: whether the route keeps a sparse-attention index (QSA) beside
// the KV rows. Session images and on-disk named contexts refuse such a model;
// the in-memory shared prefix tier snapshots the live QSA index beside the KV rows.
bool   model_qsa_state_live(const model_t *m);
size_t model_qsa_blob_bytes(const model_t *m, int n);
bool   model_qsa_blob_save(const model_t *m, uint8_t *dst, int n);
bool   model_qsa_blob_load(model_t *m, const uint8_t *src, int n);
// R22.13 PR 3d: shared QSA replay and trace helpers used by both the CPU and
// CUDA attention paths so RUNNER_QSA_REPLAY, RUNNER_REPLAY_DIFFS and
// RUNNER_QSA_TRACE keep one implementation and one counter set.
bool model_qsa_replay_on(void);
bool model_qsa_trace_on(void);
void model_qsa_trace_key(int l, int g, const float *k, int D);
void model_qsa_replay_and_trace(const model_t *m, int l, int pos, int n,
                                bool live, int keep_stride, int sc_stride,
                                const uint8_t *masked, uint8_t *keep,
                                const float *sc, const float *gap,
                                const float *cut, const float *q,
                                bool *any_imposed);
// R4.48.41: how many of a model's expert stacks run on the host, and in *total how many it has, as its backend counts
// them. -1 when the backend does not count them; the caller's generic rule (m->gpu) then applies.
int model_experts_on_host(const model_t *m, int *total);
// Zero the live recurrent state and invalidate any snapshot: a fresh sequence.
void model_recurrent_reset(model_t *m);
// Copy the live recurrent state into the snapshot, tagged with `pos`. No-op
// (returns false) on a non-recurrent model. Depth one: replaces the last.
bool model_recurrent_snapshot(model_t *m, int pos);
// If a snapshot tagged exactly `pos` is held, copy it back over the live state
// and return true; otherwise leave the live state untouched and return false —
// the caller must then recompute the recurrent layers from position 0.
bool model_recurrent_restore(model_t *m, int pos);
// After row r of the last keep-forward, without re-folding (device checkpoints
// + the host PLE window); false = not available, roll back and re-fold.
bool model_recurrent_restore_row(model_t *m, int r);
// Serialize the recurrent fold to / from a caller-owned byte buffer, so the
// prefix cache can store it beside the KV and restore it on an exact full-prefix
// hit. `model_recurrent_blob_bytes` is 0 on a non-recurrent model. The fold is
// not sliceable, so a load is only valid at the exact position it was saved.
size_t model_recurrent_blob_bytes(const model_t *m);
bool model_recurrent_blob_save(const model_t *m, uint8_t *dst);
// `toks[0, n)`: the sequence the blob's fold was taken over, which a later
// rebuild of the fold feeds again and which becomes qwen4exp's PLE token
// history (R4.48.22.1). NULL when the caller does not hold it, which a
// qwen4exp model refuses (false, nothing changed): its next tokens hash their
// predecessors, and a fold without them cannot be continued exactly.
bool model_recurrent_blob_load(model_t *m, const uint8_t *src,
                               const int32_t *toks, int n);
// Turn mark (tracer 7). The snapshot above is the rollback slot: spec-decode
// re-takes it every round, so it never survives to the next request. The mark
// is a second checkpoint with one owner, the prompt boundary of the request a
// slot is serving, kept until the slot's history stops containing the tokens
// it was folded over. Backend-aware: a device-resident fold (CUDA) is pulled
// to the host buffers before the copy and pushed back after a restore, so
// the mark works for the offloaded recurrent models the report was about,
// which the depth-one snapshot never did. `model_recurrent_mark` returns
// false on a non-recurrent model, when the mark buffers cannot be allocated,
// or when the device copy fails (then no mark is held).
bool model_recurrent_mark(model_t *m, int pos);
int  model_recurrent_mark_pos(const model_t *m);   // -1 = none held
// Copy the mark back over the live fold (and the device, when it lives there).
// false = no mark, or the device push failed and the live fold is now
// UNDEFINED: the caller must recompute from position 0.
bool model_recurrent_restore_mark(model_t *m);
void model_recurrent_mark_drop(model_t *m);
// Internal backend bridge for tensor-role placement: apply one complete MoE
// FFN (including its residual) to m->x on the host. CUDA uses this after its
// attention sublayer and then resumes on-device. False rejects a non-MoE layer.
bool   model_moe_ffn_cpu(model_t *m, int layer, int n);
// qwen4exp: experts on the premixed input in m->xb, output left in m->xb
bool   model_moe_ffn_cpu_premixed(model_t *m, int layer, int n);
// RUNNER_MOE_HOT: parse a hot file's text into m->moe_hot_*; false, having
// said why on stderr, when the file is malformed or the model is out of the
// placement's scope
#define MOE_HOT_MAX_EXPERT 256
bool   model_moe_hot_parse(model_t *m, const char *text);
// RUNNER_MOE_HOT's host half: over n rows of normed input x (stride xs) and
// the device's routing sel/selw, the experts layer's hot bank lacks, by the
// CPU path's own grouped expert. terms[(b * used + s) * n_embd] gets slot s's
// routing weight times its down output for each slot routed off the bank;
// the other slots are left as they are.
bool   model_moe_hot_terms(model_t *m, int layer, int n, const float *x, int xs,
                           const int *sel, const float *selw, float *terms);
bool   model_moe_hot_terms_ex(model_t *m, int layer, int n, const float *x, int xs,
                              const int *slot, const int *sel, const float *selw,
                              float *terms);
bool   model_moe_shexp_terms(model_t *m, int layer, int n, const float *x, int xs,
                             float *out);
// qwen4exp: the PLE block over m->x_hc rows (device boundary)
bool   model_ple4_block_host(model_t *m, int layer, const int32_t *tokens, int n, int pos,
                            float *trace);
void   model_ple4_stage(model_t *m, int32_t token, int pos, float *frame);
void   model_ple4_gather_rows(model_t *m, const int32_t *tokens, int n, int pos, float *out);
// byte cost of one layer's expert half (router + experts + gemma shared branch)
uint64_t model_layer_expert_bytes(const layer_t *ly, int n_expert);
// bytes a single token actually touches: the whole file for a dense model
// (returned as 0 — the caller already has the file size), or everything except
// the unrouted expert banks for a sparse MoE
uint64_t model_hot_set_bytes(const model_t *m);

// ---------------------------------------------------- pre-download fit check
// What a GGUF would cost on this machine, computed from its HEADER alone so
// the question can be answered before the weights are downloaded. Pair with
// gguf_open_header(); see model_fit_report()'s comment for what is estimated
// rather than exact.
typedef struct {
    // A bounded, printable COPY of general.architecture, not a pointer into
    // the mapping: this is reported to a terminal from an unvalidated file
    // (--fit runs before any admission gate), and the raw bytes are the
    // file's to choose. See meta_printable() in model.c.
    char     arch[32];
    int      n_layer, n_ctx, train_ctx, n_expert, n_expert_used;
    int      ctx_cap;
    // R3.45: n_layer is the trunk, as the loader counts it; n_mtp the
    // declared NextN/MTP blocks past it (nextn_predict_layers), charged
    // only when `mtp` (--mtp) would bind them
    int      n_mtp;
    bool     mtp;
    bool     mtp_external;       // companion descriptors attached to the fit header
    bool     inference_gated;    // Qwen4 held by a switch: the estimate stands (an unchecked geometry, or a possible device route)
    bool     inference_gated_geometry;   // ... because the file's geometry is not a checked one
    // a GPU load with no placement named keeps the expert banks and their
    // routing on the host (model_moe_router_host_default over the plan,
    // R6.68.78): nemotron_h_moe's CUDA default
    bool     moe_host_default;
    bool     sparse;             // routed-MoE: hot set is smaller than weights
    uint64_t weights;            // whole file, per the header
    uint64_t gathered;           // E-series token table: only selected rows are read
    uint64_t hot;                // streamed per token, excluding gathered/unrouted rows
    uint64_t cpu_mv_bytes;       // one pool shared by all server slots
    // Generic Metal uses the host estimate once for both processors.
    // Its layer counts size the initial mapping, not a second VRAM pool.
    const char *metal_mode;
    char     metal_reason[384];
    uint64_t qwen4_metal_workspace; // private unified-memory buffers, per slot
    uint64_t metal_mtp_workspace;   // the Metal device head's buffers (gpu_mtp_*), per slot
    uint64_t kv_f16_per_tok, kv_q8_per_tok, kv_fp4_per_tok, kv_k8v4_per_tok;
    uint64_t kv_f16, kv_q8, kv_fp4, kv_k8v4; // at n_ctx; 0 when that KV format is illegal
    uint64_t available;          // RAM available now, 0 = could not tell
    bool     swa;                // declares a sliding window (its KV is the flat cache)
    // Slots that will share the weights (--parallel N; model_fit_report sets
    // 1). Each pays its own KV cache, and on a discrete GPU its own scratch;
    // the kv_* totals above are for ONE slot, the split and the verdict
    // charge n_seq of them.
    int      n_seq;
    int      requested_kv;       // FIT_KV_* for MTP admission, -1 for unmodelled f32
    // Discrete GPU (model_fit_gpu). With gpu set, the verdict compares RAM
    // against what stays on the HOST once the leading layers that fit the
    // device budget are offloaded, which is how a CUDA load splits. Per KV
    // format, in the order f16, q8, k8v4, fp4 (FIT_KV_*); a format that is
    // illegal for the model keeps gpu_layers -1.
    bool     gpu;
    uint64_t gpu_budget, gpu_fixed;   // offload budget; scratch and headroom
    int      gpu_layers[4];
    uint64_t host_need[4];            // RAM the CPU side needs with that split
    uint64_t gpu_used[4];             // device bytes that split would hold
    uint64_t gpu_weights[4];          // of which the layers' weights and the head (R3.58)
    // R3.50: the KV ring a load turns on (--kv-ring, model.c kv_ring_wanted).
    // Set by the caller before model_fit_gpu: the mode (KV_RING_*) and the
    // prompt batch, which sizes a ringed layer's rows (window + batch).
    // model_fit_gpu sets kv_ring[k] when that format's split was charged the
    // ring, and kv_ring_rows to the rows a sliding layer gets.
    int      kv_ring_mode, n_batch;
    bool     kv_ring[4];
    int      kv_ring_rows, n_swa_layers;
    // R22.16 PR 4: Qwen4 sparse-attention paged K/V placement per KV format
    // (computed by model_qsa_kv_plan, shared with cuda.c).
    bool     qsa;
    bool     qsa_paged[4];
    int      qsa_stage_rows[4];
    uint64_t qsa_stage_bytes[4];
    uint64_t qsa_index_bytes;
    uint64_t gpu_fixed_k[4];     // per-KV-format fixed GPU charge (f16/q8/k8v4/fp4)
    // R6.68.29: why the loader would refuse this file, when model_fit_report
    // returns false because its plan did (the loader's own reason); "" else
    char     refused[240];
    // why this build's GPU backend runs the file's routed experts on the CPU,
    // or "" (model_moe_route_why over the plan's expert counts and the
    // backend's caps, R6.68.67): the words the load prints
    char     route_why[200];
    // why a CUDA load runs the file on the CPU for an odd attention head
    // width, or "" (model_gpu_odd_head_why over the plan, R6.68.112)
    char     head_why[200];
    bool     nh_metal_declined;  // the bound Nemotron-H MoE plan failed Metal admission
    // R3.82.6 PR-B: device capability input (0 = no card queried, assumes
    // compute capability >= 8.0 for TC2) and per-instance table charge + driver
    // overhead allowance + gate-batch charge (--parallel > 1).
    int      gpu_cc_major;
    bool     gpu_tc2_assumed;
    uint64_t gpu_inst_raw;
    uint64_t gpu_inst_allow;
    uint64_t gpu_batch_charge;
    bool     has_lora;
    bool     cpu_moe_req;
    int      cpu_moe_layers_req;
    uint64_t vmm_gran;
    bool     vmm_on[4];
    uint64_t vmm_phys[4];
    uint64_t vmm_va[4];
} model_fit;

enum { FIT_KV_F16 = 0, FIT_KV_Q8, FIT_KV_K8V4, FIT_KV_FP4 };

typedef enum {
    FIT_UNKNOWN, FIT_FITS, FIT_FITS_WITH_KV, FIT_PAGES, FIT_MTP_PARTIAL_SPLIT,
} model_fit_verdict_code;

typedef struct {
    model_fit_verdict_code code;
    int      kv_format;       // selected format or the least costly attempt, -1 if unknown
    uint64_t required_bytes;  // host RAM needed for that placement
    uint64_t budget_bytes;    // available host RAM, 0 when unknown
} model_fit_decision;

// Bytes of the allocated KV a run can ever read back, and how many layers
// slide. Equal to the allocation on a model with no sliding layers; strictly
// smaller when a window is shorter than the context. See model.c.
size_t      model_kv_reachable_bytes(const model_t *m);
int         model_kv_swa_layers(const model_t *m);
// CUDA's file representations and separately materialized per-layer f32
// tables. Header-only: no tensor data is read. host_experts omits only the
// expert bias tables; norms and Gemma defaults still upload for host layers.
typedef struct { uint64_t file, tables; } gpu_layer_charge;
gpu_layer_charge model_cuda_layer_charge(gguf_file *g, int layer, bool host_experts);
// Qwen4 projection and norm charges shared by the header fit and CUDA plan.
uint64_t model_cuda_qwen4_output_bytes(const model_t *m, bool bound);
uint64_t model_cuda_qwen4_mtp_bytes(const model_t *m, bool host_experts, bool bound);
uint64_t model_cuda_qwen4_head_tables(const model_t *m);

typedef struct {
    size_t frame, scratch, history, weights, trace;
    int bf16_lanes;
} model_ple4_cuda;
model_ple4_cuda model_ple4_cuda_plan(const model_t *m);


// R22.11: the checked Qwen4 geometry a text export's structure equals, or NULL
const char *qwen4_checked_geometry(const model_t *m);
// An external MTP companion is attached to g's header by this call. Keep
// the same header handle for subsequent model_fit_gpu calls using the report.
bool        model_fit_report(gguf_file *g, int n_ctx_want, int n_batch_want,
                             bool mtp, const char *mtp_path, int gpu_mode, model_fit *out);
// RUNNER_DEBUG_VRAM: the fit's geometry line, the shape of a load's own
void        model_fit_print_geometry(gguf_file *g, const model_fit *f);
model_fit_decision model_fit_decide(const model_fit *f, bool device);
const char *model_fit_verdict_text(model_fit_decision decision);
// R3.63: the first cache format (FIT_KV_Q8..FIT_KV_FP4, the report's order)
// that puts every layer on the device when the default f16 cache leaves
// some on the CPU; -1 when f16 already holds them all, when no format
// does, or when there is no device split to speak of.
int model_fit_full_offload(const model_fit *f);
// Fill the discrete-GPU half of a fit from the header's tensor table: the
// loader's own split (leading layers, each its weights plus its KV, after a
// fixed charge for the token embedding, activation scratch and `headroom`),
// for each KV format. `max_layers` > 0 caps the count like --gpu-layers.
// Pure arithmetic over the header, so it is gated without a card.
#ifdef RUNNER_GPU_METAL
void model_fit_metal(gguf_file *g, model_fit *f, int cap);
#endif
bool        model_fit_gpu(gguf_file *g, model_fit *f, uint64_t budget,
                          uint64_t headroom, int max_layers, bool host_experts);
// The device activation scratch of one CUDA instance (cuda.c allocates it),
// split into what each prompt-window column costs and what is paid whatever
// the window: the prefill score sub-tile (64 query columns over the
// context) and one logits row. The split plan and --fit charge
// `fixed + 64 * per_col`; a wider window spends only what that plan leaves
// spare (model_gpu_window), so it never costs a layer.
enum { GPU_WINDOW_MIN = 64, GPU_WINDOW_MAX = 512 };
typedef struct { uint64_t per_col, fixed; } gpu_act_cost;
gpu_act_cost model_gpu_act_cost(uint64_t n_embd, uint64_t xdim, uint64_t q_dim,
                                uint64_t kv_dim, uint64_t n_ff, uint64_t n_head,
                                uint64_t n_ctx, uint64_t n_vocab);
// R22.16 PR 4: bounded ring capacity (in rows, rounded up to a multiple of
// ratio so every group's R consecutive raw keys stay contiguous) for QSA raw
// index keys. Caps raw keys to a few MiB even at 1M context while preserving
// rollback slack across group boundaries. Takes the same (n_ctx, n_batch,
// ratio) in model_fit_report, model_qsa_kv_plan, and model_load_internal.
static inline int model_qsa_kraw_cap(int n_ctx, int n_batch, int ratio) {
    if (ratio <= 0 || n_ctx <= 0) return 0;
    int need = n_batch > GPU_WINDOW_MAX ? n_batch : GPU_WINDOW_MAX;
    need += ratio * 16;
    int cap = ((need + ratio - 1) / ratio) * ratio;
    int n_ctx_r = ((n_ctx + ratio - 1) / ratio) * ratio;
    return cap < n_ctx_r ? cap : n_ctx_r;
}

typedef enum {
    QSA_KV_RESIDENT = 0,
    QSA_KV_PAGED    = 1,
} qsa_kv_mode;

enum { QSA_PAGED_SCORE_SUB = 16, QSA_STAGE_ROWS_MAX = 16384 };

// R22.16 PR 4: ONE placement calculation for Qwen4 sparse-attention K/V,
// consumed by both --info fit (model_fit_gpu) and the CUDA loader (cuda.c).
typedef struct {
    qsa_kv_mode mode;
    bool        live;            // n_ctx >= qsa_budget + qsa_ratio
    bool        forced;          // set by RUNNER_TEST_QSA_PAGED=1|0
    bool        all_attn;        // every device attention layer is paged QSA (compacts g->att)
    int         stage_rows;      // 1-layer shared device staging rows (paged), else 0
    int         score_sub;       // QSA score/keep sub-tile rows (16 paged, 64 resident)
    int         att_ctx;         // g->att width per (col, head): budget+ratio (paged) or n_ctx
    int         kraw_cap;        // bounded raw-key ring rows per QSA layer (multiple of ratio)
    uint64_t    k_row_b;         // max K row bytes across QSA layers
    uint64_t    v_row_b;         // max own V row bytes across QSA layers
    uint64_t    max_attend;      // budget + ratio
    uint64_t    vram_budget;     // VRAM budget consumed by the placement decision
    uint64_t    stage_kv_bytes;  // device staging K+V + new-tile K+V + row_map/pos/len (per instance)
    uint64_t    dev_att_bytes;   // g->att bytes (per instance)
    uint64_t    dev_qsa_fixed;   // qsa_kraw + qsa_kgrp + score/keep/meta bytes (per instance)
    uint64_t    dev_qsa_per_col; // (H + 1) * D * 4 bytes per window column
    uint64_t    host_qsa_bytes;  // host qsa_kraw + qsa_kgrp bytes (per instance)
    bool        vram_kgrp_set;   // vram_kgrp_slots overrides n_slots for MGB_QSA_KGRP
    uint64_t    vram_kgrp_slots; // leading QSA slots whose kgrp stays in VRAM (tail mapped on host)
    const char *why;
} qsa_kv_plan;

// Resolve RUNNER_TEST_QSA_PAGED: -1 auto, 0 resident, 1 paged.
int model_qsa_paged_env(void);

// Unified QSA placement calculation for one (KV format, VRAM budget, slots).
qsa_kv_plan model_qsa_kv_plan(uint64_t n_slots, uint64_t n_ctx, uint64_t n_batch,
                              uint64_t n_head, uint64_t ratio, uint64_t budget,
                              uint64_t idx_heads, uint64_t idx_dim,
                              uint64_t k_row_b, uint64_t v_row_b,
                              uint64_t flat_kv_all, uint64_t vram_budget,
                              uint64_t slots);
void model_qsa_kv_plan_set_vram_kgrp(qsa_kv_plan *p, uint64_t n_slots, uint64_t vram_kgrp_slots,
                                     uint64_t n_ctx, uint64_t ratio, uint64_t idx_dim);
void model_qsa_kv_plan_promote_paged(qsa_kv_plan *p, uint64_t n_slots, uint64_t n_ctx,
                                     uint64_t n_head, uint64_t ratio, uint64_t budget,
                                     uint64_t idx_dim);
bool model_kv_host_mapped_wanted(bool ring, bool qsa_paged, uint64_t slots,
                                 int n_swa_layers, int n_layer, uint64_t global_kv_bytes);
// Ensure host QSA selection scratch (qsa_score, qsa_keep) is allocated when
// QSA is live. Called at load for CPU/partial-split routes and at every
// runtime GPU->CPU hand-over (gpu_release_to_cpu, hidden_rows_begin).
bool model_qsa_ensure_cpu_scratch(model_t *m);
// R3.46: what a hybrid's recurrent layers add to one device instance beyond
// the attention activations, as cuda_alloc_recurrent allocates it at the
// narrowest window: the fold (qwen35's Gated DeltaNet) or the conv window
// and SSM state (Mamba-2), twice (the live copy and the speculative
// rollback's) for each of the n_rec layers that hold state (R3.47), and
// MODEL_GPU_MVB rows of the mixer scratch. The split plan
// (cuda.c cuda_instance_dims) and --fit both charge this one figure.
enum { MODEL_GPU_REC_NONE, MODEL_GPU_REC_DELTANET, MODEL_GPU_REC_MAMBA2 };
#define MODEL_GPU_MVB 64   // cuda.c MVB, the activation rows of a scratch buffer
// R3.82.6: the device buffers one CUDA instance allocates (every --parallel
// slot, and a draft model), by name and bytes, in the order cuda.c allocates
// them. cuda.c builds the shape (the model's widths, the window, and the route
// decisions the device and the switches make) and allocates exactly these
// rows, so a list and an allocation cannot disagree; the gate batch's rows
// (gpu_batch_create) are model_gpu_batch_rows'. Pure: a host test holds the
// rows for known dimensions. The fills and copies a row needs (the KV and
// recurrent zeros, the gather and replay tables) are cuda.c's, after the rows.
typedef enum {
    MGB_KC, MGB_VC, MGB_KVG_TAB, MGB_KVG_DEV, MGB_KVG_POS,
    MGB_PLE, MGB_PLE_G, MGB_X, MGB_XB, MGB_XB2,
    MGB_MTP_H, MGB_MTP_PENDING, MGB_MTP_CAT, MGB_MTP_HID, MGB_MTP_EN, MGB_MTP_HN, MGB_MTP_ROWS,
    MGB_SNAP_STATE, MGB_SNAP_HIST,
    MGB_X_HC, MGB_HC_XN, MGB_HC_GATE, MGB_HC_LO, MGB_HC_INJECT, MGB_SPLITK,
    MGB_Q, MGB_KT, MGB_VT, MGB_MLA_BUF, MGB_HB, MGB_HB2, MGB_Q8X_Q, MGB_Q8X_D,
    MGB_SHEXP_IN, MGB_SHEXP_G, MGB_SHEXP_U, MGB_SHEXP_O, MGB_SHEXP_GATE,
    MGB_ATT, MGB_VCOL_POS, MGB_VCOL_KCP, MGB_VCOL_VCP, MGB_ATTN_PART, MGB_LOGITS, MGB_XSC,
    MGB_XH, MGB_I8_XQ, MGB_I8_XD, MGB_I8_XS, MGB_POS_DEV,
    MGB_Q35_MIX, MGB_Q35_CV, MGB_Q35_Z, MGB_Q35_BETA, MGB_Q35_ALPHA, MGB_Q35_GATE,
    MGB_Q35_HIST, MGB_Q35_STATE, MGB_Q35_HIST_PREV, MGB_Q35_STATE_PREV,
    MGB_MAMBA_PROJ, MGB_MAMBA_XBC, MGB_MAMBA_Y, MGB_MAMBA_CONV, MGB_MAMBA_STATE, MGB_MAMBA_CONV_PREV,
    MGB_MOE_LOGITS, MGB_MOE_EOUT, MGB_MOE_SEL, MGB_MOE_SELW, MGB_MOE_HB, MGB_MOE_HB2,
    MGB_MOE_GATH, MGB_MOE_DOUT, MGB_MOE_GIDX, MGB_MOE_GW, MGB_MOE_HOT_SEL,
    MGB_REPLAY_TAB, MGB_REPLAY_CNT, MGB_MOE_GPOS, MGB_MOE_GSEL, MGB_MOE_SLOTS,
    MGB_MOE_LQ, MGB_MOE_LSC, MGB_MOE_LFLAG, MGB_MOE_LSEL0, MGB_G_SCR,
    MGB_QSA_KRAW, MGB_QSA_KGRP, MGB_QSA_Q, MGB_QSA_K, MGB_QSA_SC, MGB_QSA_KEEP,
    MGB_QSA_CG, MGB_QSA_CUT, MGB_QSA_GAP, MGB_QSA_MASKED, MGB_QSA_FAULT,
    MGB_QSA_STAGE_K, MGB_QSA_STAGE_V, MGB_QSA_KV_NEW_K, MGB_QSA_KV_NEW_V,
    MGB_QSA_ROW_MAP, MGB_QSA_ROW_POS, MGB_QSA_ROW_LEN, MGB_QSA_POS0,
    // the gate batch (gpu_batch_create), once per batch of slots
    MGB_PLE4_WORK, MGB_PLE4_HIST,
    MGB_QSA_HOT_K, MGB_QSA_HOT_V, MGB_QSA_HOT_PLACE, MGB_QSA_HOT_TAGS,
    MGB_BATCH_LOGITS, MGB_BATCH_POS, MGB_BATCH_KCP, MGB_BATCH_VCP,
    MGB_COUNT
} model_gpu_buf;
typedef struct { model_gpu_buf id; uint64_t bytes; } model_gpu_row;
typedef struct {
    // cuda.c's kernel constants: MVB, ATT_COLS, TC_N, ATTN_SPLITS,
    // SPLITK_PARTIALS, KVG_ROWS and sizeof(kvg_entry)
    uint64_t mvb, att_cols, tc_n, attn_splits, splitk_partials, kvg_rows, kvg_entry;
    // the window, the widths (per-layer maxima), the context and the logit rows
    uint64_t win, n_layer, n_embd, xdim, q_dim, kv_dim, max_hd, n_ff, n_head, n_ctx,
             n_vocab, logit_rows, n_batch;
    // the device layers' K and V bytes (0: none; a 256-byte stand-in is
    // allocated), and whether V is K's rows (the absorbed MLA form: no V row)
    uint64_t k_bytes, v_bytes; bool v_shared;
    // the KV gather: on, over kvg_layers layers, kvg_row bytes a row
    bool kvg; uint64_t kvg_layers, kvg_row;
    uint64_t n_embd_ple;                      // gemma-3n's per-layer embeddings (0: none)
    // a NextN/MTP block on the device: its streams' width, and a qwen35
    // verify's recurrent snapshots (snap_rows rows of q35_state + q35_hist)
    bool mtp; uint64_t mtp_hcd; bool mtp_snap; uint64_t snap_rows;
    bool hyper_conn; uint64_t hc_count, hc_low_rank;
    bool mla; uint64_t mla_cols;              // deepseek2's absorbed attention columns
    bool moe_gemma; uint64_t n_ff_exp;
    bool q8x; uint64_t q8x_cap;               // RUNNER_CUDA_Q8X's input staging
    bool shexp; uint64_t n_ff_shexp;          // a shared expert on the device
    bool tc2; uint64_t xh_cap; bool i8;       // TC2's fp16 activations; the int8 route's
    // qwen35's Gated DeltaNet (elements: the conv history and the state)
    bool qwen35; uint64_t q35_mixdim, q35_convdim, ssm_inner, ssm_v_heads, q35_hist, q35_state;
    // Mamba-2 (granite hybrid, nemotron-h): widths and elements
    bool mamba; uint64_t mamba_dip, mamba_cd, mamba_conv, mamba_state;
    bool attn_gate;                           // gated attention outside qwen35
    // sparse MoE: experts, picks a token (clamped), and the routes taken
    uint64_t n_expert, moe_used; bool moe_hot, replay; uint64_t replay_cells;
    bool twin, limb;
    // Qwen4 sparse attention (QSA): offloaded QSA layers, indexer geometry,
    // bounded raw-key ring capacity, and (when paged) 1-layer K/V staging.
    uint64_t qsa_dev_slots, qsa_dim, qsa_heads, qsa_groups, qsa_kraw_cap, qsa_score_sub;
    bool     qsa_paged, qsa_all_attn, qsa_vram_kgrp_set;
    uint64_t qsa_vram_kgrp_slots;
    uint64_t qsa_dev_att_bytes, qsa_stage_rows, qsa_stage_k_row, qsa_stage_v_row, qsa_max_attend;
    bool     att_unused, kv_host_mapped;
    uint64_t ple4_work, ple4_hist;
    uint64_t qsa_hot_slots, qsa_hot_groups, qsa_hot_rows;
} model_gpu_inst_shape;
// Price the option after the full trunk has fit. Only a successful plan
// updates the instance allocation table and reports its shared weight charge.
uint64_t model_gpu_ple4_fit(const model_t *m, model_gpu_inst_shape *shape,
                            uint64_t slots, uint64_t spare, uint64_t *shared);
// Admit the per-layer zero-sync QSA VRAM hot-slot cache after full placement.
uint64_t model_gpu_qsa_hot_fit(const model_t *m, model_gpu_inst_shape *shape,
                               uint64_t slots, uint64_t spare);
// Admit the measured Qwen4 default after full placement. Charge all slots
// from the remaining budget and update the instance shape only on admission.
uint64_t model_gpu_qwen4_twin_fit(const model_t *m, model_gpu_inst_shape *shape,
                                uint64_t slots, uint64_t spare);
// The rows, in allocation order, into out[MGB_COUNT]; returns how many.
int model_gpu_inst_rows(const model_gpu_inst_shape *S, model_gpu_row *out);
uint64_t model_gpu_inst_bytes(const model_gpu_inst_shape *S);
// R3.82.6 PR-B: an allowance for the driver's 2 MiB allocation rounding; on
// Linux driver 595 it matched the measured take to within the 2 MiB step the
// driver reports free memory in, over seven instances, with the load's
// headroom covering the rest; Windows uses the same form until measured.
uint64_t model_gpu_inst_allowance(const model_gpu_row *rows, int n_rows);
// Total per-instance device charge (raw table sum + driver allowance).
uint64_t model_gpu_inst_charge(const model_gpu_inst_shape *S, uint64_t *raw_out,
                               uint64_t *allow_out);
// The gate batch's rows: MVB logit rows and positions, and the KV row offsets.
int model_gpu_batch_rows(uint64_t mvb, uint64_t n_vocab, model_gpu_row *out);
uint64_t model_gpu_batch_charge(uint64_t mvb, uint64_t n_vocab, uint64_t *raw_out,
                                uint64_t *allow_out);
const char *model_gpu_buf_name(model_gpu_buf id);
// R3.82.6 PR-B: one base-shape builder shared by --info fit (model_fit_gpu),
// the CUDA split/window planner, and cuda_instance_shape.
int  model_default_spec_batch(void);
bool model_moe_twin_type_ok(int type);
bool model_moe_twin_eligible_plan(const model_t *m, bool host_experts);
bool model_moe_limb_scope_ok(const model_t *m);
void model_gpu_base_shape(const model_t *m, uint64_t rec_n, uint64_t win, uint64_t n_ctx,
                          uint64_t n_batch, bool mtp, bool mtp_snap, bool shexp,
                          bool tc2, bool i8, bool q8x, bool kvg, bool twin, bool limb,
                          bool moe_hot, bool replay, uint64_t replay_cells,
                          uint64_t k_bytes, uint64_t v_bytes,
                          uint64_t dev_layers, uint64_t kvg_row,
                          const qsa_kv_plan *qsa_plan,
                          model_gpu_inst_shape *S);
void model_gpu_shape_print(const char *tag, const model_gpu_inst_shape *S);
// Table-driven prompt window: widest multiple of GPU_WINDOW_MIN up to
// min(n_batch, GPU_WINDOW_MAX) (and <= force when positive) whose full-table
// charge delta over S_min (including driver allowance) for `instances` slots
// fits inside `spare`.
int model_gpu_window_for_shape(const model_gpu_inst_shape *S_min, uint64_t spare,
                               int instances, int n_batch, int force);
// Why a family runs on the CPU though a GPU is present (LayerNorm, lfm2,
// grouped norms, flint, deepseek2 off CUDA), or NULL: the loader's decline
// and --fit's answer for the same file.
// R6.68.67: why a device bank whose router takes at most max_experts experts
// and max_used picks a token cannot route this model (its words in buf, which
// is returned), or NULL when it can. The load (cuda_admit, Metal's router
// check) and --info fit give the same words. Inline, like model_kv_formats:
// the backends' own tests compile them without model.c.
static inline const char *model_moe_route_why(int n_expert, int n_used,
                                              int max_experts, int max_used,
                                              char *buf, size_t n) {
    if (n_expert <= max_experts && n_used <= max_used) return NULL;
    snprintf(buf, n, "this model routes %d of %d experts a token, and a device "
             "bank routes at most %d of %d", n_used, n_expert, max_used, max_experts);
    return buf;
}
const char *model_gpu_cpu_only_why(const char *arch, int norm_groups);
// R3.42: why LFM2 stays on CPU given the requested layer count and weight types, or NULL.
const char *model_gpu_weights_why(const char *arch, const gguf_file *g, char *why, size_t cap, int requested, int layers);
// R6.68.112: why a CUDA load keeps a model whose attention heads are an odd
// width on the CPU, written to buf; NULL when none is, or the build has no
// CUDA. The loader, cuda_admit and --info fit ask it alike.
const char *model_gpu_odd_head_why(const model_t *m, char *buf, size_t n);
// R6.68.78: whether a GPU load that names no placement keeps this model's
// expert banks and their routing on the host (R3.43a.2): a nemotron_h_moe
// router the device kernel cannot run (not plain softmax: another gating
// function, a group limit, a weight scale), unless LatentMoE or per-layer
// expert widths keep the model off the device anyway, or
// RUNNER_CPU_MOE_DEFAULT=0. One rule over a loaded model or the fit's plan:
// model_default_placement asks it for a load, --info fit for its plan.
bool        model_moe_router_host_default(const model_t *m);
uint64_t model_gpu_recurrent_cost(int kind, uint64_t n_rec, uint64_t conv_kernel,
                                  uint64_t inner, uint64_t state, uint64_t groups,
                                  uint64_t v_heads, uint64_t q_dim);
// The prompt window, in columns, a device instance is built for: the widest
// multiple of 64 up to min(n_batch, GPU_WINDOW_MAX) (and up to `force` when
// that is positive, RUNNER_CUDA_WINDOW) whose scratch beyond 64 columns,
// `per_col` bytes a column for each of `instances` slots, fits `spare`;
// GPU_WINDOW_MIN otherwise.
int model_gpu_window(uint64_t spare, uint64_t per_col, int instances,
                     int n_batch, int force);
// Per-forward tile step within an allocated prompt window `win` for `rem`
// remaining columns: keeps any `rem <= win` as a single tile, preserves the
// minimum forward count `ceil(rem / win)`, and when 128-column wide TC2 GEMMs
// (`wide_tc`) are active, rebalances multi-tile forwards onto 128-column
// boundaries whenever doing so strictly dominates greedy `win` in padded GEMM
// columns or reduces tile-width imbalance at equal padded GEMM columns.
int model_gpu_tile_step(int win, int rem, bool wide_tc);
// residency warning text; false when no warning is warranted (see model.c)
// Should a load hint the WHOLE weight mapping to the OS (WILLNEED sweep)?
// Prompt-batch default from TOTAL RAM (a fixed machine fact, not the ambient
// free figure — see the definition for why that distinction is determinism).
int      model_batch_default_for(uint64_t total_ram);
// R3.74: the default prompt batch for a GPU mode (GPU_AUTO, GPU_OFF) and a
// total RAM figure: the rule both the load and main's preflight use
int      model_batch_default(int gpu_mode, uint64_t total_ram);
bool     model_paging_note_wanted(uint64_t faults, int tokens);
// Whether every weight a forward reads was copied into a discrete device's
// own memory (all layers and the head on the GPU, no expert bank kept on the
// host, not a unified-memory backend). Then a request's page faults cannot be
// host weight pages, whatever their count.
bool     model_weights_on_device(const model_t *m);
// The video memory figures the paging note may carry (gpu_os_vidmem).
typedef struct { bool known; uint64_t budget, usage, nonlocal; } model_vidmem;
// The per-request paging note, or "" when model_paging_note_wanted says the
// count is noise. on_device chooses the wording; vm (may be NULL) adds the
// process's video memory against its budget and its shared-memory usage.
// Returns the length written.
size_t   model_paging_note(char *out, size_t cap, uint64_t faults, int tokens,
                           bool on_device, const model_vidmem *vm);
bool     model_residency_warning(uint64_t need, uint64_t hot, uint64_t have,
                                 bool locked, char *buf, size_t n);
// --mlock plan for one mapping of `size` bytes: the hot ranges left after
// removing the row-gathered (`cold`) byte ranges. Offsets are from the
// mapping's start, which is page aligned. A cold range keeps only its whole
// pages, so a page it shares with a hot neighbour stays locked; ranges
// outside the mapping are clipped. Writes at most `max` ranges in ascending
// order and returns how many there are (n_cold + 1 always suffices).
typedef struct { size_t off, len; } model_lock_range;
size_t   model_lock_plan(size_t size, size_t page, const model_lock_range *cold,
                         size_t n_cold, model_lock_range *out, size_t max);
// R18.13: host-used weight byte ranges to prefault into Linux page tables
// after bind (MADV_POPULATE_READ). Excludes the GGUF header prefix and any
// weights uploaded to a device; under --cpu-moe returns only the host-computed
// expert stacks (and any CPU-side layers). Writes at most `max` ranges, sums
// their bytes into *total_bytes (if non-NULL), and returns the total count.
typedef struct { const void *addr; size_t len; } model_mem_range;
typedef enum {
    MODEL_POP_OFF    = 0,
    MODEL_POP_CACHED = 1, // default (C): mincore first, MADV_POPULATE_READ cached runs only
    MODEL_POP_FULL   = 2, // opt-in (A): RUNNER_POPULATE=full, blocking MADV_POPULATE_READ
} model_pop_mode;
typedef struct {
    model_pop_mode mode;
    uint64_t       mapped_bytes;
    uint64_t       lazy_bytes;
    double         seconds;
    const char    *skip_reason; // NULL when populate ran; short reason when skipped
    const char    *lru_mode;    // "mglru" or "classic" on Linux, NULL off Linux
} model_populate_result;
model_pop_mode model_populate_mode_parse(const char *env);
size_t   model_populate_format_line(char *buf, size_t cap,
                                    const model_populate_result *res);
bool     model_populate_wanted(uint64_t host_bytes, uint64_t available,
                               bool locked, bool moe_prefetch, bool opt_out);
size_t   model_populate_ranges(const model_t *m, model_mem_range *out,
                               size_t max, uint64_t *total_bytes);
// Bytes populated / left lazy by this load instance (0 when skipped, opted
// out, off-Linux, device-resident, or already populated by an earlier
// --parallel slot).
uint64_t model_populated_bytes(const model_t *m);
uint64_t model_populated_lazy_bytes(const model_t *m);
// Run the post-bind populate pass on an already-bound model_t (exposed so
// tests can verify cached / full / mincore-trap / device-resident / cgroup
// refusal directly).
uint64_t model_populate_weights(model_t *m, bool locked);
// Advisory prefetch of the experts a router just selected. Fed by whichever
// router ran, so it is architecture-agnostic; cannot change output.
void     model_moe_prefetch(const model_t *m, const layer_t *ly,
                            const int *sel, int used);
// fill m->moe_host for a requested host-expert layer count (see model.c)
void   model_moe_place_host(model_t *m, int host_layers);
// speculative verify: forward a small batch keeping hidden states, then pull
// each row's logits lazily (false/NULL on full GPU offload, a device-resident
// recurrent fold, or n > spec_batch)
bool   model_forward_batch_keep(model_t *m, const int32_t *tokens, int n, int pos);
// R3.60: whether a batch forward on m is a prefill pass (model_t.prefill_pass):
// a CPU-only model at -b 2 and up, where every host product takes the batch
// route at every width, so the rows do not depend on how many share a batch.
// A device's batch kernels make no width claim. engine_feed's prompt and the
// chunked score route (R4.51) both take their pass from this one rule.
bool   model_batch_is_prefill(const model_t *m);
// The speculative walk's verify round: model_forward_batch_keep with every
// row computed as a solo decode step at its position would compute it, so
// the walk's tokens are the plain path's (a backend whose batched rows are
// not the solo step's bits switches to the decode arithmetic for the round).
bool   model_forward_verify(model_t *m, const int32_t *tokens, int n, int pos);
// The walk's re-fold of a round's kept rows after a recurrent fold was rolled
// back (no per-row checkpoint): a forward without logits whose rows are the
// solo steps' bits, as the verify's were, so the fold it leaves is the one
// plain decoding would have.
void   model_forward_refold(model_t *m, const int32_t *tokens, int n, int pos);
// whether the batched verify path above can run at all for this model
bool   model_spec_verify_ok(const model_t *m);
// widest speculative verify batch (1 pending + drafts) that preserves O(1) rollback without position-0 re-prefill
int    model_spec_rollback_max_rows(const model_t *m);
// dense-KV multi-sibling speculative tree verification (W <= 16)
bool   model_spec_tree_ok(const model_t *m);
int    model_spec_tree_max_rows(const model_t *m);
bool   model_forward_verify_tree(model_t *m, const int32_t *tokens, int n, int pos_base,
                                 const int32_t *tree_pos, const uint32_t *tree_mask);
bool   model_kv_compact_tree(model_t *m, int pos_base, const int *idx, int n_keep);
// the backend the route record names: "cpu", "cuda", "metal" (or "gpu")
const char *model_backend_name(const model_t *m);
// R4.48.32: effective GPU use and physical/offloaded layer counts for reporting,
// receipts, --verify, --doctor, and provenance (includes architectures with
// their own device binding such as inkling2_loop, where m->gpu and m->n_layer
// stay NULL/0 so generic layer loops skip m->layers).
bool        model_uses_gpu(const model_t *m);
int         model_layer_count(const model_t *m);
int         model_gpu_layer_count(const model_t *m);
float *model_spec_row_logits(model_t *m, int b);
// R22.11: row b's logits after a host model_forward_batch(.., false): chunked
// --score's wide route (RUNNER_SCORE_ROWS); NULL off the host route
float *model_score_row_logits(model_t *m, int b);
// The caller wrote KV rows [lo, ...) into the host cache itself (a prefix
// snapshot or a session image installed): a device mirror of the cache takes
// them from the host before it reads them (gpu_kv_host_wrote). The caller HAS
// WRITTEN those rows: since R18.12.2 a CUDA prefill may leave rows on the
// device only (a deferred copy-back), and this call drops them. A caller that
// wants the device to re-read a slot whose host rows may lag syncs first
// (model_kv_sync_host), as tests/test_spec_identity.c's reference does.
void   model_kv_host_wrote(model_t *m, int lo);
// Pull any device-only KV rows in [0, upto) back into the host kcache/vcache
// before a host-side reader touches them (no-op when clean or non-CUDA).
bool   model_kv_sync_host(model_t *m, int upto);
// Backbone final residual of verify/prefill row b (valid until the next
// forward on the CPU path; NULL when the rows live on a GPU).
const float *model_hidden_row(const model_t *m, int b);

// NextN/MTP head consumption. The engine feeds every token the backbone
// consumed, in order, and hands over the backbone hidden that token produced:
//   model_mtp_feed(m, tok)      -- pair (pending h, tok) lands at mtp_pos
//   model_mtp_note_hidden(m, h) -- h becomes the pending h for the next pair
// Pairs queue up (at most n_batch) and run through the head in one batch when
// the queue fills or a draft is requested. model_mtp_draft_logits runs the
// queue and returns the head's logits for position mtp_pos (the next token);
// model_mtp_step runs one chained row (h, tok) at `pos` (its KV slot is
// provisional: the next true feed at that position overwrites it) and
// returns the logits for pos+1; model_mtp_hidden is that row's head hidden,
// the h for the following chained step. model_mtp_reset(pos) drops the queue
// and restarts at `pos` (pos == 0 also zeroes the pending h).
bool         model_mtp_ready(const model_t *m);
void         model_mtp_route_report(const model_t *m);   // where the head's work ran (stderr, once per run)
bool         model_test_mtp_head_fail(void);   // TEST-ONLY: RUNNER_TEST_MTP_HEAD_FAIL's seam
int          model_mtp_position(const model_t *m); // pairs fed so far
void         model_mtp_reset(model_t *m, int pos);
bool         model_mtp_feed(model_t *m, int32_t tok);
void         model_mtp_note_hidden(model_t *m, const float *h);
void         model_mtp_note_row(model_t *m, int b);   // row b of the last forward, host or device
float       *model_mtp_draft_logits(model_t *m);
float       *model_mtp_step(model_t *m, const float *h, int32_t tok, int pos);
int          model_mtp_draft_token(model_t *m);
int          model_mtp_step_token(model_t *m, const float *h, int32_t tok, int pos);
const float *model_mtp_hidden(const model_t *m);
// mean-pooled L2-normalized embedding of toks; clobbers KV slots [0, n)
// Pooled, L2-normalized embedding of `toks` under m->pooling_type: the mean
// of every position's final-normed hidden state (none or mean declared), or
// the last position's alone (last). Returns false for a pooling it does not
// implement; model_pooling_supported() lets a caller refuse before any work.
enum { MODEL_POOL_NONE = 0, MODEL_POOL_MEAN = 1, MODEL_POOL_CLS = 2,
       MODEL_POOL_LAST = 3, MODEL_POOL_RANK = 4 };
bool   model_pooling_supported(const model_t *m);
const char *model_pooling_name(uint32_t pooling_type);
// Optional request stop is polled between complete forward chunks. False on
// stop; the caller discards the partial output and invalidates its KV prefix.
bool   model_embed(model_t *m, const int32_t *toks, int n, float *out,
                   bool (*stop)(void *), void *stop_ud);
// Every position's final hidden state of `toks`, after the output norm
// (what a transformers model returns as last_hidden_state), into
// out[n][n_embd]. Runs from position 0 and clobbers KV slots [0, n): the
// caller resets its engine afterwards. False when n is outside (0, n_ctx]
// or a forward fails.
bool   model_hidden_states(model_t *m, const int32_t *toks, int n, float *out);
// Y[b] = W X[b] (+ bias) for b in [0, n_batch) on the host, the projection
// every CPU layer runs (any weight type this build decodes, f32
// activations). For heads that live outside the layer loop (clef.c).
void   model_matmul(model_t *m, float *y, int y_stride, const gguf_tensor *w,
                    const float *x, int x_stride, int n_in, int n_out,
                    const float *bias, int n_batch);
// The per-row embedding transforms every forward path applies right after the
// dequantized table row lands in a host buffer: the gemma-family sqrt(n_embd)
// scale, then muse-glimmer's weightless RMS norm. One function so the CPU,
// CUDA and Metal host-side copies cannot drift (same reasoning as RNC-2).
void   model_embd_transform(const model_t *m, float *row);
// ------------------------------------------------ continuous batching (Phase 6)
//
// The decode primitive continuous batching is built on: advance N independent
// sequences by exactly one token each, in one pass over the weights.
//
// This is deliberately *only* the primitive. Deciding which sequences are
// ready, when to cut a batch, how to admit and evict them, and what to do with
// the logits afterwards is scheduling, and scheduling belongs to the server.
// What this owns is the part the server cannot express: the microbatch itself,
// and the guarantee that being in one changes nothing about the answer.
//
//   model_batch *b = model_batch_create(slots, n_slots);
//   ...
//   model_batch_decode(b, idx, tok, pos, n_ready, logits);   // once per step
//
// Sequences are the same model_t values the server already owns, so they keep
// their own KV cache, position, sampler and schema state, and a sequence can
// leave or rejoin a batch between steps at no cost — it is named per call, not
// enrolled. A sequence that is prefilling, cancelled, or not yet ready simply
// is not listed that step.
typedef struct model_batch model_batch;

// Largest number of sequences one microbatch evaluates at once. Longer lists
// are split into consecutive microbatches, so this is a performance boundary,
// not a limit on the caller.
//
// It is the backends' token-tile width: the activation scratch is already this
// many columns wide and the multi-column matvec kernels unroll over it, so a
// microbatch of this size reuses machinery that exists rather than adding any.
#define MODEL_BATCH_MAX 8
// room for model_route_receipt_json: the route's fields and a tiled turn's
// decode schedule (R3.72); a schedule past it is marked truncated, not cut
#define MODEL_ROUTE_RECEIPT_CAP (768 + 16384)
int model_batch_max(void);

// Group sequences loaded from the same file with the same parameters into a
// batch context. Never fails in a way the caller must handle: with no batching
// backend the context still works and decodes sequentially, so the scheduler
// above it needs no backend-specific branch.
model_batch *model_batch_create(model_t **seqs, int n);
// Create a sequential-only batch context with an explicit caller-supplied
// decline reason (e.g. server-wide speculative decoding / MTP) without
// allocating a backend microbatch.
model_batch *model_batch_create_declined(model_t **seqs, int n, const char *why);
void         model_batch_free(model_batch *b);

// Advance the n sequences named by idx (indices into the create() array) by
// one token each. tok[i] is the token to evaluate for that sequence and pos[i]
// the KV position it occupies; out[i] receives that sequence's logits, valid
// until the next call.
//
// Guarantee: out[i] is bit-identical to what model_forward(seq, tok[i], pos[i])
// would have returned. Batching is a throughput decision and never a numerical
// one — see tests/test_batch.c, which is that claim as a test. The one
// exception is opt-in: Metal's RUNNER_METAL_BATCH_TILES runs 6 or more
// columns on the GEMM tiles, tolerance-class (tests/test_metal_batch_tiles.py).
//
// Returns false only if the step could not be evaluated at all. A member
// whose own forward returned no row (an inkling2_loop instance the device
// failed under, model_forward_errored) gets out[i] == NULL; the others still
// get their rows.
// Did this batch get a live backend microbatch? False means every decode falls
// through to the sequential path — the identity gate uses this to refuse a
// vacuous self-comparison, and the server banner / capabilities / metrics read
// this alongside model_batch_decline_reason().
bool model_batch_engaged(const model_batch *b);
// Human-readable reason why the microbatch did not engage (or was orphaned),
// or "" when engaged.
const char *model_batch_decline_reason(const model_batch *b);
// Step counts from the most recent model_batch_decode() call:
//   batched_steps: chunks that actually ran batched on the device (width >= 2)
//   batched_seqs:  sequences evaluated inside those batched chunks
//   solo_steps:    chunks run solo (declined microbatch, runtime fallback, or width == 1)
void model_batch_last_counts(const model_batch *b,
                             unsigned long long *batched_steps,
                             unsigned long long *batched_seqs,
                             unsigned long long *solo_steps);
bool model_batch_decode(model_batch *b, const int *idx, const int32_t *tok,
                        const int *pos, int n, float **out);

// RUNNER_DEBUG_TIME=1 stage timing summary (stderr), no-op when unset
void model_debug_time_report(void);

// The route a forward actually took (plan P1), recorded after the forward on
// whatever backend it ended on: backend and device, the split and where the
// experts run, the rows and the path (solo, batch, keep, mtp, micro), the KV
// type, the weight types by share, the CPU's activation (f32 or int8), the
// backend's own facts (gpu_route_detail), why it runs on the CPU when a GPU
// was asked for, the build and codegen flags, and every RUNNER_* switch set.
// With RUNNER_DEBUG_ROUTE=1 model_route_note prints it to stderr whenever it
// differs from the last line this instance printed; otherwise each forward
// costs two stores and a compare. model_route_json writes the run's record as
// a JSON object (--bench-json): every path taken with its forward count and
// widest rows, the process's kernel counters and the compiler.
void model_route_note(model_t *m, int rows, const char *path);
// The draft source the route line names (draft=SRC, draft=SRC:default when
// the workload default chose it); NULL clears it (R3.39.4).
void model_route_draft(model_t *m, const char *src, bool by_default);
void model_route_json(const model_t *m, char *out, int cap);
// The part a receipt carries as profile.route and --verify checks on replay:
// the backend, the CPU's activation and the backend's detail line.
void model_route_receipt_json(const model_t *m, char *out, int cap);
// R12.1b: on a canonical (T3) build, the weight types without a canonical-order
// kernel, comma-separated; false on any other build
bool model_canon_gaps(const model_t *m, char *out, size_t cap);
// The part of that record a --score file carries (score_route): the model
// file (model_json, the caller's object), the paths its forwards took (solo:
// one row a forward; keep: the batched rows of a chunked score), each with its
// widest rows, and the backend and its detail line.
void model_score_route_json(const model_t *m, const char *model_json, char *out, int cap);
// RUNNER_MOE_REPLAY and RUNNER_MOE_TRACE for a device router (R3.21.2).
// model_moe_replay_table: the trace as [npos][n_layer][used] expert ids, -1
// in slot 0 where it holds no record (malloc'd, the caller frees), or NULL
// when replay is off; a record of another expert count or layer is refused.
// model_moe_replay_ids: one (position, layer)'s recorded experts or NULL,
// counted as uncovered, for a router on the host (the CUDA eager paths).
// model_moe_replay_count adds the device's counts to the exit report.
// model_moe_trace_route writes one routing as a trace record, with each
// selected expert's output norm (NULL: an empty "norms" array).
bool model_moe_replay_on(void);
int *model_moe_replay_table(int n_layer, int used, int *npos);
const int *model_moe_replay_ids(int pos, int layer, int used);
void model_moe_replay_count(unsigned long forced, unsigned long differed,
                            unsigned long missing);
// The routing pin of test-gpu-identity (R3.25.1), the same choice and counts
// from memory: model_moe_pin_record(true) records every CPU routing from now
// on (clearing the last record), false stops; model_moe_pin_replay(true)
// replays what was recorded to every router RUNNER_MOE_REPLAY pins, for
// models loaded from then on, and returns the routings it holds; on 0 it
// sets *why (when why is not NULL) to the cause: nothing recorded, a
// duplicate (position, layer), or a RUNNER_MOE_REPLAY file is set. false
// ends it. model_moe_pin_counts: the slots forced, those whose
// own choice differed, the (position, layer) pairs it did not hold.
void model_moe_pin_record(bool on);
size_t model_moe_pin_replay(bool on, const char **why);
void model_moe_pin_counts(unsigned long *forced, unsigned long *differed,
                          unsigned long *missing);
bool model_moe_trace_on(void);
void model_moe_trace_route(int pos, int layer, const int *sel, const float *selw,
                           const float *norms, int used);

// R3.60: a hash of the route a forward takes on this model now (the receipt's
// route record: backend, device, layer split, host experts, KV, the backend's
// detail, build, codegen, the CPU's activation, the weight types) and of the
// switches set (runner_switch_counts). Rows made under another hash are
// another arithmetic's.
uint64_t model_route_hash(const model_t *m);
// runner_switch_counts, the switches' rule, is in compat.h (shared with the
// training record's reader, src/train_record.c)
// the facts model_route_hash hashes, as text, and how many times it has been
// computed in this process (for the tests)
int      model_route_text(const model_t *m, char *out, size_t cap);
uint64_t model_route_hash_count(void);
// a runtime change of the route (a fallback); the next model_route_hash
// computes the identity again
void     model_route_transition(model_t *m);
// the source the binary was built from, as the receipt prints it (once, at
// start; a library that names none hashes "")
void     model_route_set_build(const char *revision, bool dirty, const char *binary_sha256);

// Non-mutating GPU head readout (exact Argmax / Bitonic Top-64) and lazy full-row fallback.
bool   model_head_readout_ok(const model_t *m, model_head_readout_mode mode);
float *model_head_fetch_full_row(model_t *m, int row);
bool   model_inkling2_head_readout_ok(const model_t *m, model_head_readout_mode mode);
float *model_inkling2_fetch_full_row(model_t *m, int row);
bool   model_nemochonk_head_readout_ok(const model_t *m, model_head_readout_mode mode);
float *model_nemochonk_fetch_full_row(model_t *m, int row);

#endif // RUNNER_MODEL_H
