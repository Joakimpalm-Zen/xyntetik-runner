// R4.48: Inkling 2 Mini (inkling2_loop), the text path. The internal structure as DATA and the signature of every
// piece of the forward, so the pieces can be written apart and joined without argument.
//
// The structure (loop range, pass count, block size, which applications are global) is read from the model's
// config or header, never written here: nothing below names 6, 18, 3, 24 or 48. A layer APPLICATION is one visit of
// a physical layer in forward order; the weights are indexed by physical layer (the passes share every tensor), and
// the cache, the convolution states and every per-application counter by application.
//
// The reference is transformers pull request 51050 at 6173a2f6 (modeling_inkling2_loop.py). Each piece below names
// the reference module it reproduces; the fixture harness (tests/test_inkling2_fixture.c) feeds a piece that
// module's recorded inputs and compares its outputs with the module's recorded outputs.
#ifndef INKLING2_H
#define INKLING2_H

#include <stddef.h>
#include <stdint.h>

#define INK2_MAX_BLOCK 64     // physical layers
#define INK2_MAX_APP   256    // layer applications
#define INK2_MAX_THREADS 64
#define INK2_MAX_HEAD_DIM 128
#define INK2_MAX_LORA_RANK 256
// R4.48.58: the largest sizes an inkling2_loop header may declare (the published Inkling 2 Mini's in brackets); a value
// past one, or below 1, is refused at load by name. Each sits far above any published file and keeps the int products
// built on these sizes in range: 2 x ff x hidden <= 2^29, heads x extent <= 2^30.
#define INK2_MAX_HIDDEN  16384       // embedding_length [2304]; also loop.gate_rank's [64]
#define INK2_MAX_FF      16384       // expert_feed_forward_length [1152]
#define INK2_MAX_VOCAB   (1 << 21)   // vocab_size [201024]; vocab_size_unpadded [200058] is at most vocab_size
#define INK2_MAX_EXTENT  (1 << 20)   // a relative bank's span: attention.relative_extent [1024], sliding_window [1024]
#define INK2_MAX_CONV_K  64          // shortconv.l_cache [4]
#define INK2_MAX_EXPERT  4096        // expert_count [128]
#define INK2_MAX_HEADS   1024        // attention.head_count [24], head_count_kv [8], per layer

// INK2_REWIND: a call at 0 < p0 != the cache's n_past (a rewind into, or a gap past, what the cache holds): refused,
// see ink2_cache.
typedef enum { INK2_OK = 0, INK2_NOT_IMPLEMENTED = 1, INK2_BAD_INPUT = 2, INK2_NO_TENSOR = 3, INK2_REWIND = 4 } ink2_status;

typedef struct {
    // the loop, as read
    int n_block;              // physical layers (num_hidden_layers / block_count)
    int attn_res_block;       // n_layers_per_attn_res_block: a block state completes after layers b with (b+1) % it == 0
    int loop_start, loop_end; // looped physical layers [start, end)
    int loop_passes;          // total passes over the core (>= 1)
    int loop_gate_rank;
    unsigned char block_global[INK2_MAX_BLOCK];   // 1 = full ("hybrid"), 0 = sliding ("hybrid_sliding")
    // derived: the schedule of applications
    int n_app;
    int app_block[INK2_MAX_APP];  // physical layer of application a
    int app_pass[INK2_MAX_APP];   // 0 outside the core; 0..passes-1 inside
    // dimensions
    int hidden, vocab, vocab_used;
    int n_head, n_kv, head_dim;            // full layers
    int swa_n_head, swa_n_kv, swa_head_dim; // sliding layers
    int window, d_rel, rel_extent, conv_k;
    int n_expert, n_used, ff;
    int log_floor;
    float log_alpha, eps, qk_clip, rel_clip, route_scale, gate_cap, up_cap, final_cap;
} ink2_shape;

// Fills the derived schedule from the fields above and checks the reference's own rules (validate_architecture):
// start > 0, start and end multiples of attn_res_block, end <= n_block, passes >= 1, n_app <= INK2_MAX_APP.
// Returns 0, or -1 with a reason in why.
int ink2_shape_derive(ink2_shape *s, char *why, size_t why_n);
static inline int ink2_app_global(const ink2_shape *s, int a) { return s->block_global[s->app_block[a]]; }
// n ** -0.5 rounded to float32, without pow (the attention and depth-read scales; see the definition)
float ink2_inv_sqrt(int n);

// Threads over independent OUTPUTS (matvec rows, the experts' rows, the router's experts, vocabulary rows, attention
// heads, message-gate rows): each output is computed by the same serial loop at any thread count, so the bits do not
// depend on it. Model loads bind their house `tpool` onto the calling thread via ink2_set_tpool (CLI's m->tp or the
// server's shared_pool); standalone callers without a model_t fall back to ink2_set_threads / INK2_THREADS (default 1).
// INK2_PAR_MIN: the least work (multiply-adds) a chunk gets, default 16384 (1 forces every loop parallel, for tests).
struct tpool;
struct tpool *ink2_set_tpool(struct tpool *tp);
int ink2_set_threads(int n);
int ink2_get_threads(void);
// What the pool really did, for the tests: the parallel loops that split their range over more than one thread since
// the process began, and the threads (workers + the caller) the last of them ran on. A count of 1 splits nothing.
#define INK2_PAR_STATS 1
void ink2_par_stats(long *split_loops, int *last_pool);
// TEST-ONLY hook called on the caller thread each time ink2_par enters a parallel split; NULL disables.
void ink2_set_test_par_hook(void (*fn)(void *ctx), void *ctx);

// A tensor as the pieces see it: float32, row-major, ne[0] the fastest dimension (GGUF order). The fixture's reader
// and, later, the GGUF reader both hand pieces this; names are the reference's module paths for now.
//
// R4.48.15, the fast route's VIEW: q non-NULL means the tensor is also (or only) its rows as stored in the file, ggml
// type qtype, q_row_bytes apart, ne[0] values a row, and the engine's linear operations run on them with the house
// kernels (src/quants.h vec_dot / vec_dot_multi: float32 activations, the weights decoded in registers, a vectorized
// sum; threads split rows, never a sum). data may then be NULL. q_scale: NULL, or one factor per ne[2] (an expert
// stack's per-expert .scale), applied after the dot. q_act8: TEST-ONLY, the 8-bit control (each activation row
// quantized to 8 bits before the dot, as llama.cpp's CPU product does). A builder zeroes the struct first, so a
// provider that knows nothing of views serves none and the reference code runs.
typedef struct {
    const char *name; const float *data; int n_dims; int64_t ne[4];
    int qtype; const void *q; size_t q_row_bytes; const float *q_scale; int q_act8;
    void *dev; int dev_i;   // R4.48.9: the view's device copy (the binder's handle, its index), or NULL
} ink2_tensor;
// R4.48.9: the device functions are the INSTANCE's, never process-wide: ink2_tensor.dev and ink2_cache.dev point at
// the binder's instance, which begins with an ink2_dev_hdr whose ops (read-only, set before any view is marked) the
// engine calls. A bind in one instance therefore writes nothing another instance's forward reads (the second read of
// G2b 2a: process-wide hook pointers were written by each bind while other instances' forwards read them).
// The device product: a view with dev set runs its linear operation through ops->lin (the same arguments as the
// engine's ink2_lin, x and y with their strides); nonzero is a device failure, and the output is then NaN so no row
// passes for the device's. A view without dev: the CPU.
typedef int (*ink2_dev_lin_fn)(const ink2_tensor *W, int64_t row0, int n_out, int n_in, int T, const float *x,
                               size_t x_stride, float *y, size_t y_stride, float scale);
// R4.48.9 G2b step 1: the device expert body. On the fast route, when both of a layer's expert stacks (t13 gate_up
// [E][2F][H], t2 down [E][H][F]) have dev set, ink2_experts_fast hands the whole body to ops->experts: x [T][H], the
// router's chosen [T][E] (0/1) and wt [T][E], out [T][H] (it writes it whole). The host router stays the CPU route's
// code. It returns 0 (done), 1 (this instance keeps the CPU body) or below 0 (a device failure: out is then NaN, as
// for a failed product). NULL ops->experts: the CPU body.
typedef int (*ink2_dev_experts_fn)(const ink2_shape *s, const ink2_tensor *t13, const ink2_tensor *t2, int T,
                                   const float *x, const unsigned char *chosen, const float *wt, float *out);
// R4.48.9 G2b step 2a: the device attention core. For a cache whose dev is set (its binder's instance), the engine
// computes Q [T][Q], the new K and V [T][C], the relative bias bank [T][nh][ext] and the sinks [T][nh] on the host as
// before and hands the core to ops->attn with that instance: its device ring takes the K and V, and it writes att
// [T][Q]; 0 (done; the host K/V ring is not written), 1 (this instance keeps the host core and its host ring) or
// below 0 (a device failure: att is then NaN). NULL, or a cache without dev: the host core.
typedef struct { int nh, nkv, hd, C, Q, window, global, ext; float scale; } ink2_attn_dims;
typedef int (*ink2_dev_attn_fn)(void *dev, int app, const ink2_attn_dims *d, int T, const int *pos,
                                const float *q, const float *k, const float *v, const float *rl, const float *sk,
                                float *att);
// R4.48.9 G2b step 2b: the whole attention block on the device. For a cache whose dev is set, before any host work,
// the engine offers ops->block one application's block: its inputs xq, xk, xv [T][H] (a sliding layer's are the same
// pointer), its sizes and factors, its views by role (q, k, v, the full layer's dynamic taps kd and vd or NULL, the
// bank's linear r, the sinks s, the gate g, the output o) and its small F32 tensors (q scale, k and v taps, the
// bank's scale and proj), and whether a LoRA adapter is active. It returns 0 (done: out [T][H] written, the device
// rings and histories hold the chunk), 1 (the engine runs its own path: 2a's), below 0 (a device failure: out is NaN;
// -2: refused with a sentence, the forward refuses).
typedef struct {
    int app, T; const int *pos; const float *xq, *xk, *xv; float *out; int lora;
    int H, nh, nkv, hd, K, dr, ext, window, global;
    float scale, qk_clip, rel_clip, eps, log_alpha, log_floor;
    const ink2_tensor *v[9];    // q, k, v, kd, vd, r, s, g, o
    const ink2_tensor *f[5];    // q scale, k taps, v taps, bank scale, bank proj
} ink2_block_call;
// R4.48.9 D1d.3b: the decode step's plan, every tensor one application of the forward reads, resolved ONCE by the
// engine's own binds (ink2_attn_bind, ink2_moe_bind, the forward's names), so a resident step reads exactly what
// ink2_decoder_layer_lora does. The block call's views and dimensions are filled; its T, positions, rows are not.
typedef struct {
    int block, global, loop, boundary;   // the application's block; a full layer; a loop class; a block boundary
    int n_read;                          // attention_input's queries: 1 sliding, 3 full (layer 0 reads none: x itself)
    const ink2_tensor *read_q;           // model.layers.b.attention_input.query (NULL at layer 0)
    const ink2_tensor *norm[3];          // q / k / v input norms (sliding: input_layernorm in [0], [1] and [2] NULL)
    const ink2_tensor *mlp_q;            // mlp_input.query
    const ink2_tensor *post_norm;        // post_attention_layernorm
    const ink2_tensor *gate[4][3];       // a loop layer's q, k, v, mlp message gates: down, forget, message (else NULL)
    const ink2_tensor *conv[2];          // post_attention_convolution / post_mlp_convolution conv1d weights
    ink2_block_call blk;                 // the attention block (the views, the dimensions)
    const ink2_tensor *router, *t13, *t2;   // the expert layer: the router's view, the stacks (the fast route's views)
    const float *br;                     // the router's bias
} ink2_step_app;
typedef struct {
    const ink2_tensor *embed, *embed_norm, *final_q, *norm, *msg_q, *head;
    ink2_step_app *app;                  // [n_app], the caller's
    int n_app;
} ink2_step_plan;
// (ink2_step_plan_build and ink2_cache_post_hist: declared after ink2_weights and ink2_cache, below)
typedef int (*ink2_dev_block_fn)(void *dev, const ink2_block_call *b);
// TEST-ONLY: how many times the host ran an attention block's q/k/v/bank work in this process (step 2b's check)
long ink2_attn_host_glue_calls(void);
// R4.48.9 D1a: one message step of the loop's message gates (ink2_message_steps_c's fast path) offered to the device
// when its weights' views are a device instance's: per role (n_roles <= 3) the down, forget and message gate views,
// x rows [T][H], message rows at stride msg_stride, out [T][H] (host memory). The op returns 0 (done), 1 (the host
// path), below 0 (a device failure: the outputs are NaN).
typedef struct {
    int n_roles, T, H, r;
    float eps;
    const ink2_tensor *wd[3], *wf[3], *wg[3];
    const float *const *xs, *const *msgs;
    size_t msg_stride;
    float *const *outs;
} ink2_msg_call;
typedef int (*ink2_dev_msg_fn)(void *dev, const ink2_msg_call *m);
// R4.48.9 D1b: one application's expert layer offered whole (the router, then the expert body) when its views are a
// device instance's: the router's F32 rows wr [E][H] and bias br [E], the stacks, the layer's input x [T][H] (normed)
// and out [T][H]; chosen [T][E] and margin [T] non-NULL when the selection observer wants them. The op returns 0
// (done), 1 (the host path: the router on the host, then the experts op), below 0 (a device failure: out is NaN).
typedef struct {
    const ink2_shape *s;
    const ink2_tensor *wr, *t13, *t2;
    const float *br;
    int T;
    const float *x;
    float *out;
    unsigned char *chosen;
    float *margin;
} ink2_moe_call;
typedef int (*ink2_dev_moe_fn)(void *dev, const ink2_moe_call *m);
// TEST-ONLY: how many times the host router ran (D1b's check that it did not on the CUDA route)
long ink2_route_host_calls(void);
// TEST-ONLY: how many times the host ran a message step's fast path in this process (D1a's check that it did not);
// and the engine's p_tanhf as compiled in inkling2.c (the reference of the device port)
long ink2_msg_host_calls(void);
// R4.48.47 stage A (TEST-ONLY): the prompt's host stages run at T > 1 (block reads, the loop messages' read, RMS norm
// rows, post convolutions, residual adds, block-state packs), counted once a call; decode (T = 1) is not counted
long ink2_prompt_host_stages(void);
float ink2_test_p_tanhf(float x);
float ink2_test_p_expf(float x);
// TEST-ONLY (D1d.1): the decode step's remaining ops as the forward runs them (the device ports' reference): the RMS
// norm of one row (wt NULL: unweighted); the depth attention of one position (states [n_kv][H] -> out [nq][H], 0 or
// -1); the short convolution over T positions with its history and the history store (hist NULL: none); the softcap
void ink2_test_rms_norm(const float *x, int n, float eps, const float *wt, float *y);
int ink2_test_depth_attn(const float *q, int nq, const float *states, int n_kv, int H, float *out);
void ink2_test_short_conv(const float *cw, int C, int K, int T, const float *lin, float *out, int p0, float *hist);
float ink2_test_softcap(float v, float cap);
// R4.48.9 D1d.3b: the whole forward of ONE position on the device (the resident decode step): emb_row [hidden] is the
// token's embedding row as the forward dequantizes it, logits [vocab_used] the softcapped row out. 0 done (every
// application's slot then holds p0 + 1), 1 not taken (the forward runs as before), -1 a device failure. p0 -1 (and
// NULL rows): no step, the forward is about to run on the host's state; the binder brings what it keeps on the device
// there first (1, or -1 on a failure).
typedef int (*ink2_dev_step_fn)(void *dev, int p0, const float *emb_row, float *logits);
// R4.48.47 stage A: a prompt chunk of T > 1 positions whole on the device (the resident prompt): emb_rows [T][hidden]
// the tokens' embedding rows as the forward dequantizes them; logits NULL (none wanted), the last row's
// [vocab_used] (last_only) or every row's [T][vocab_used], softcapped. 0 done (every application's slot then holds
// p0 + T), 1 not taken (the forward runs as before), -1 a device failure.
typedef int (*ink2_dev_prompt_fn)(void *dev, int p0, int T, const float *emb_rows, float *logits, int last_only);
// A LoRA adapter's delta on a projection whose view (W) a device instance holds: y [T][n_out] += scale * B (A x),
// x [T][n_in], A [r][n_in], B [n_out][r], in the host's chains (ink2_lora_apply: each A row's sum by fmaf over the
// inputs, each output's sum by fmaf over the rank, then fmaf(scale, sum, y)). 0: done on the device; 1: declined
// (the host adds it); below 0: a device failure (the output is then NaN, as a failed product's).
typedef int (*ink2_dev_lora_fn)(void *dev, const ink2_tensor *W, const float *a, const float *b, int r, float scale,
                                int n_out, int n_in, int T, const float *x, float *y);
enum { INK2_LIN_PARTS_MAX = 128 };
typedef struct ink2_lin_ctx {
    const ink2_tensor *W;
    int64_t row0;
    int n_out, n_in, T;
    const float *x;
    size_t xs;
    float *y;
    size_t ys;
    float scale;
} ink2_lin_ctx;
// A group of independent products or two-stage dependent chain. 0 done, 1 declined before submission, negative on failure.
typedef struct ink2_dev_ops { ink2_dev_lin_fn lin; ink2_dev_experts_fn experts; ink2_dev_attn_fn attn;
                              ink2_dev_block_fn block; ink2_dev_msg_fn msg; ink2_dev_moe_fn moe;
                              ink2_dev_step_fn step; ink2_dev_prompt_fn prompt; ink2_dev_lora_fn lora;
                              int (*lin_group)(const ink2_lin_ctx *, int);
                              int (*lin_chain)(const ink2_lin_ctx *, int, const ink2_lin_ctx *, int); } ink2_dev_ops;
typedef struct { const ink2_dev_ops *ops; } ink2_dev_hdr;   // the first member of every binder's instance
// TEST-ONLY: how many times the host attention core ran in this process (G2b step 2a's check that it did not)
long ink2_attn_host_core_calls(void);
// TEST-ONLY: how many host product ranges ran over a view a device instance holds (0 on the CUDA route: every such
// product goes to the device, fused decode or not)
long ink2_host_dev_products(void);
// TEST-ONLY: the router's selections as the fast route made them, for the selection-agreement observable: per call,
// the layer (block), T positions, chosen [T][E] and margin [T] (the k-th chosen score + bias minus the best unchosen
// one: how near the selection was to flipping). NULL (the default): nothing is computed.
typedef void (*ink2_sel_obs_fn)(void *ctx, int block, int T, int E, const unsigned char *chosen, const float *margin);
void ink2_set_sel_observer(ink2_sel_obs_fn fn, void *ctx);
typedef const ink2_tensor *(*ink2_lookup_fn)(void *ctx, const char *name);
// OPTIONAL: one expert of an expert stack (`model.layers.<b>.mlp.experts.gate_up_proj` [E][2F][H] or `.down_proj`
// [E][H][F]), as a 2-D tensor (ne[0] the stack's ne[0], ne[1] its ne[1]): the same float32 values as row e of the
// stack `get` would return, without the stack. A provider that decodes on lookup offers it so a token touches only
// its chosen experts (a whole real stack is 2.7 GB in float32). NULL: the pieces take the stack from `get`.
// The pieces hold at most two expert results at a time (the expert's gate_up_proj, then its down_proj).
typedef const ink2_tensor *(*ink2_expert_fn)(void *ctx, const char *stack_name, int e);
typedef struct { ink2_lookup_fn get; void *ctx; ink2_expert_fn get_expert; } ink2_weights;
// TEST-ONLY (D1b): the host router itself (ink2_route_one) at T positions of x [T][H], router rows wr [E][H] and bias
// br [E] (the shape's n_expert, n_used, route_scale): scores sc [T][E], choices chosen [T][E], weights wt [T][E]; B1's
// reference
void ink2_test_route(const ink2_shape *s, const float *wr, const float *br, int T, const float *x, float *sc,
                     unsigned char *chosen, float *wt);
// TEST-ONLY (D1a): the host message step itself (ink2_message_steps_c) on the given weights, the device op bypassed:
// the reference the device message step is held to bit for bit
ink2_status ink2_test_message_steps(const ink2_shape *s, const ink2_weights *w, int block, const char *const *roles,
                                    int n_roles, int T, const float *const *xs, const float *const *msgs,
                                    size_t msg_stride, float *const *outs);

// The cache, indexed by APPLICATION. Each application owns its K and V rows and its convolution histories; two
// passes over one physical layer never share a slot.
// A call over positions p0..p0+T-1 reads the slot's K and V rows below p0 and its convolution histories (only when
// p0 > 0: a call at p0 = 0 is a prefill whatever the slot holds), and writes its own rows and histories; n_past is
// then p0 + T.
// A REWIND (0 < p0 < n_past: a shared prefix, then a different continuation) is REFUSED with INK2_REWIND, and so is
// a gap (p0 > n_past). The K and V rows of 0..p0-1 would still be right, but each convolution history is a ring of
// the NEWEST conv_k - 1 input rows, so after a rewind it holds rows at and past p0, not p0-K+1..p0-1. A real rewind
// will need, per application, the four histories as of p0: either saved with the rows (each history row kept per
// position, as K and V are, or a snapshot at each point a caller may rewind to), or recomputed from the inputs of
// positions p0-K+1..p0-1 (the K and V convolutions' inputs are their linear outputs, so the K/V projection inputs of
// those positions, or the linear outputs themselves, kept per position; the post convolutions' inputs are the
// attention output and the expert output of those positions).
// R4.48.8.5: the K/V rows' storage. F32 as always; Q8 is the house's q8_0 row (quants.c q8_quant_row: C/32 blocks of an
// fp16 scale and 32 int8 values, 34 bytes each), read at attention as (float)q * d, exact in float32; RT (TEST-ONLY)
// float32 rows holding each row's q8 round trip, the reference a Q8 cache must equal bit for bit
// (tests/test_inkling2_kvq8.c). Q8 needs every application's head_dim to be a multiple of 32.
enum { INK2_KV_F32 = 0, INK2_KV_Q8 = 1, INK2_KV_RT = 2 };
typedef struct {
    int n_app, n_ctx;
    int kv;                  // INK2_KV_F32, INK2_KV_Q8 or INK2_KV_RT
    unsigned char **k, **v;  // [n_app] -> rows[a] rows of rb[a] bytes: [n_kv * head_dim] values in the kind's storage
    size_t *rb;              // [n_app] the bytes of one K (or V) row (ink2_kv_row_bytes)
    unsigned char *rt_tmp;   // INK2_KV_RT: one q8 row, the round trip's scratch
    float **conv;            // [n_app] -> the layer's four short-convolution histories, by the reference's conv_idx
                             // (0 k_proj.sconv, 1 v_proj.sconv, 2 post_attention_convolution, 3 post_mlp_convolution):
                             // each a ring of conv_k - 1 input rows, position u in row u % (conv_k - 1), rows as wide
                             // as the widest of the four
    size_t *conv_floats;     // [n_app]
    int *n_past;             // [n_app]
    int *rows;               // [n_app] rows each K/V buffer holds: n_ctx, or for a sliding application under
                             // ink2_cache_init_window, window - 1 + max_chunk
    int *k0;                 // [n_app] the position of buffer row 0 (0 for a full-size buffer)
    int max_chunk;           // 0: any T up to n_ctx; else the widest call the sliding buffers take
    int test_drop_key;       // TEST-ONLY (the cap's control, which must change the rows): the windowed path also
                             // drops the first key the mask admits; 0 in use
    float *work_fwd, *work_dl, *work_op;            // reusable forward/layer/op scratch; grown lazily, freed in ink2_cache_free
    size_t work_fwd_cap, work_dl_cap, work_op_cap;
    float *work_route;       // the MoE layer's routing tables over T positions (R4.48.20.4); as work_op
    size_t work_route_cap;
    void *dev;               // R4.48.9 G2b step 2a: the device binder's instance whose rings hold this cache's K/V
                             // (its ink2_dev_hdr's ops get it), or NULL: the host rings above
    const struct runner_mm_turn *mm_turn; // active multimodal embeddings (post-embed_norm override), or NULL
} ink2_cache;
int  ink2_cache_init(ink2_cache *c, const ink2_shape *s, int n_ctx);
// The same with each SLIDING application's K and V held for the window only: window - 1 + max_chunk rows that slide
// forward, instead of n_ctx (40 of Inkling 2 Mini's 48 applications: 0.5 GiB of K/V at any context instead of
// 2.5 GiB at 8K). The keys a call reads are the ones its mask admits, in the same order, so the outputs are the
// full-size cache's bit for bit. A call wider than max_chunk is refused (INK2_BAD_INPUT).
int  ink2_cache_init_window(ink2_cache *c, const ink2_shape *s, int n_ctx, int max_chunk);
// R4.48.8.5: either of the above (max_chunk 0: full-size buffers) with the K/V rows in storage kind (INK2_KV_*); -1
// when the kind does not fit the shape (Q8 or RT with a head_dim not a multiple of 32) or memory runs out
int  ink2_cache_init_kind(ink2_cache *c, const ink2_shape *s, int n_ctx, int max_chunk, int kind);
// R4.48.8.5: the sizes every cache count shares (the host cache, the device rings, --info fit), so none can disagree:
// application a's K (or V) row width in values (n_kv * head_dim of its layer type), its row bytes in a kind, the rows
// its buffer holds (n_ctx, or for a sliding one under a chunk window - 1 + max_chunk when smaller), whether a kind
// fits the shape, and the host cache's K/V and convolution bytes for one slot
int      ink2_app_kv_width(const ink2_shape *s, int a);
size_t   ink2_kv_row_bytes(int C, int kind);
int      ink2_kv_app_rows(const ink2_shape *s, int a, int n_ctx, int max_chunk);
int      ink2_kv_kind_ok(const ink2_shape *s, int kind);
uint64_t ink2_cache_plan_bytes(const ink2_shape *s, int n_ctx, int max_chunk, int kind);
// the bytes of K/V, convolution and bookkeeping the cache holds
size_t ink2_cache_bytes(const ink2_cache *c, const ink2_shape *s);
void ink2_cache_free(ink2_cache *c);

// ---- the pieces. Each is a stub until it lands; every stub returns INK2_NOT_IMPLEMENTED, so the harness is red
// for it. T is the number of positions; x and out are [T][hidden] unless said otherwise.

// The expert layer: Inkling2LoopSparseMoeBlock (`model.layers.<b>.mlp`): router (sigmoid scores plus the gate bias,
// top n_used, normalized, times route_scale), the softcapped SwiGLU experts, their weighted sum.
ink2_status ink2_expert_layer(const ink2_shape *s, const ink2_weights *w, int block, int T,
                              const float *x, float *out);

// The attention internals: the layer's self_attn (`model.layers.<b>.self_attn`, Inkling2LoopSlidingAttention or
// Inkling2LoopFullAttention): Q, K, V projections with their norms, L2 clips and (full layers) the log-length scale,
// the short and (full layers) dynamic K and V convolutions, the hidden-conditioned relative bias, the per-token
// sinks, the gated output projection. Q, K and V each take their own input (the reference's hidden_states,
// key_hidden_states and value_hidden_states: three block reads). pos[T] are the positions, consecutive from p0 =
// pos[0]; the cache slot is the application's: K and V rows below p0 and the K and V convolution histories are read
// from it (p0 > 0), this call's rows and histories written to it. out is [T][hidden]; probs, if not NULL, gets the
// attention probabilities [n_head][T][p0 + T], the reference's second output (the sink's column excluded, as the
// reference returns them).
ink2_status ink2_attention(const ink2_shape *s, const ink2_weights *w, ink2_cache *c, int app, int T,
                           const int *pos, const float *xq, const float *xk, const float *xv,
                           float *out, float *probs);

// The head: `model.norm` output in, `lm_head` then `logit_softcap` out; logits are [T][vocab_used] (the padded rows
// never reach them).
ink2_status ink2_head(const ink2_shape *s, const ink2_weights *w, int T, const float *x, float *logits);
// TEST-ONLY: cumulative rows evaluated by ink2_head (across all forwards in the process).
long ink2_head_rows(void);
// TEST-ONLY (R4.48.20.4): the MoE layer's allocations since the process began, its routing tables, the expert body's
// position lists and an instance's scratch growing; a forward after the first at the same width allocates none.
long ink2_moe_allocs(void);
// TEST-ONLY (R4.48.25.1): the decode fusion on or off within a process. RUNNER_INK2_DECODE_FUSE=0 turns it off, and is
// read once, at the engine's first use.
void ink2_set_decode_fuse(int on);
// TEST-ONLY: perturb position p0's post-embed hidden state by delta when p0 > 0, so split invariance tests can
// prove chunk boundaries are live.
void ink2_set_test_chunk_bump(float delta);

// The block-state read: Inkling2LoopBlockAttentionResidual (`model.layers.<b>.attention_input`, `.mlp_input`,
// `model.final_input`): a depth-wise attention over the completed block states [T][n_blocks][hidden] and the partial
// state [T][hidden], one output per query the module holds (3 for attention_input: Q, K and V inputs; 1 for
// mlp_input and final_input). `which` is the module path; out is [n_out][T][hidden], n_out set on return.
ink2_status ink2_block_read(const ink2_shape *s, const ink2_weights *w, const char *which, int T, int n_blocks,
                            const float *block_states, const float *partial, float *out, int *n_out);

// The expert layer's selection alone: sel [T][n_used], the chosen experts in ascending index, by the same router code
// ink2_expert_layer runs (ties lowest index first).
ink2_status ink2_expert_selection(const ink2_shape *s, const ink2_weights *w, int block, int T, const float *x, int *sel);

// The cross-pass message read: Inkling2LoopMessageAttentionResidual (`model.message_input`), in passes after the
// first: the previous pass's block states [T][n_prev][hidden] and the current state [T][hidden] in, one message per
// role out, [T][4][hidden] (q, k, v, mlp), for the loop layer at core index `loop_layer`.
ink2_status ink2_message_input(const ink2_shape *s, const ink2_weights *w, int loop_layer, int T, int n_prev,
                               const float *prev_block_states, const float *x, float *out);

// The message step: Inkling2LoopMessageGate (`model.layers.<b>.<role>_message_gate`, role q, k, v or mlp) on a core
// layer in passes after the first: x and message are [T][hidden].
ink2_status ink2_message_step(const ink2_shape *s, const ink2_weights *w, int block, const char *role, int T,
                              const float *x, const float *message, float *out);

// Whether physical layer `block` is a block boundary, as the reference decides it (is_block_boundary = layer_idx %
// n_layers_per_attn_res_block == 0). At a boundary the layer's INPUT joins the block states: inside the layer, before
// its MLP input reads them (and the attention output starts the new partial block, with no residual add); and in the
// model's loop, after the layer, for every later layer. Block states are per position: a token never reads
// another token's.
static inline int ink2_block_boundary(const ink2_shape *s, int block) { return block % s->attn_res_block == 0; }

// One decoder-layer application (`model.layers.<b>` at its visit `app`: Inkling2LoopSlidingDecoderLayer,
// FullDecoderLayer, SlidingLoopDecoderLayer or FullLoopDecoderLayer by the layer's type and the loop range), in the
// reference's order:
//   reads = attention_input(block_states, x) (1 query sliding, 3 full; layer 0 has none: x);
//   per role r of q, k, v: (messages given) r_message_gate(read_r, message_r); then input_layernorm (sliding, shared)
//     or r_input_layernorm (full), weighted;
//   a = post_attention_convolution(self_attn(Q, K, V inputs));
//   boundary: residual = a and the MLP reads block_states + [x]; otherwise residual = x + a, block_states;
//   m = mlp_input(those, residual); (messages) mlp_message_gate(m, message_mlp); post_attention_layernorm; mlp;
//   post_mlp_convolution; out = residual + that.
// block_states [T][n_blocks][hidden] are the states before this layer; messages [T][4][hidden] (q, k, v, mlp) are
// model.message_input's output in passes after the first on a loop layer, NULL otherwise. The caller grows its block
// states by x after the call when ink2_block_boundary(s, app_block[app]).
ink2_status ink2_decoder_layer(const ink2_shape *s, const ink2_weights *w, ink2_cache *c, int app, int T,
                               const int *pos, const float *x, const float *block_states, int n_blocks,
                               const float *messages, float *out);

// The same, also returning the layer's own expert selection sel [T][n_used] (the harness's selection check).
ink2_status ink2_decoder_layer_sel(const ink2_shape *s, const ink2_weights *w, ink2_cache *c, int app, int T,
                                   const int *pos, const float *x, const float *block_states, int n_blocks,
                                   const float *messages, float *out, int *sel);

// The whole text model on token ids, logits [T][vocab_used]: Inkling2LoopNormedEmbedding; the pre-loop layers; the
// first pass over the core; each later pass restarting from the pre-loop hidden and block states, its messages read
// from the PREVIOUS pass's block states (those after the one its first core layer appended) and final hidden state;
// the post-loop layers; final_input; norm; lm_head and the softcap. ink2_forward is one prefill on a fresh cache.
ink2_status ink2_forward(const ink2_shape *s, const ink2_weights *w, int T, const int *ids, float *logits);
// The same over positions p0..p0+T-1 on a cache that holds positions 0..p0-1 (one slot per application): a prefill
// at p0 = 0, a chunk or one token after. ink2_forward is this at p0 = 0: one code path. app_states, if not NULL, gets
// every application's output [n_app][T][hidden]. flags: 0, or the TEST-ONLY mis-wirings below (the harness's
// controls, which must fail its wiring gate).
#define INK2_MISWIRE_RESTART  1   // later passes restart from the input of the last pre-loop layer, not its output
#define INK2_MISWIRE_OWN_PASS 2   // later passes read their own pass's block states for the messages
#define INK2_LOGITS_LAST      4   // when logits != NULL, compute norm + head only for the final row (T - 1) into logits[0..vocab_used-1]
// Optional LoRA adapter callback on attention linear projections (slots 0=Q, 1=K, 2=V, 3=O).
// When NULL or slot returns false, the unadapted base forward runs untouched.
typedef struct {
    void *ctx;
    int (*slot)(void *ctx, int block, int slot, const float **a, const float **b,
                int *r, float *scale, int *n_in, int *n_out);
    long *host_calls;   // optional count of applied deltas, including projections with no device view
} ink2_lora;

ink2_status ink2_forward_chunk(const ink2_shape *s, const ink2_weights *w, ink2_cache *c, int p0, int T,
                               const int *ids, float *logits, int flags, float *app_states);
// Same forward with an optional LoRA adapter (`lora` may be NULL) and optional expert selection output.
// `logits` may be NULL to skip the final norm and lm_head pass (when caller recomputes head downstream).
// R4.48.9 D1d.3b: the decode step's plan (ink2_step_plan above). p->app must hold s->n_app entries; INK2_NO_TENSOR
// names nothing (the caller then declines the resident step)
ink2_status ink2_step_plan_build(const ink2_shape *s, const ink2_weights *w, ink2_step_plan *p);
// the post convolutions' host histories of application app (k 0: post_attention, 1: post_mlp): conv_k - 1 rows of
// hidden floats, position u's row at u % (conv_k - 1); NULL without one
float *ink2_cache_post_hist(const ink2_shape *s, ink2_cache *c, int app, int k);
ink2_status ink2_forward_chunk_lora(const ink2_shape *s, const ink2_weights *w, const ink2_lora *lora, ink2_cache *c,
                                    int p0, int T, const int *ids, float *logits, int flags, float *app_states,
                                    int *app_sel);

// Shared strict helpers from src/inkling2.c for src/inkling2_bwd.c.
float ink2_inv_sqrt(int n);
void  ink2_par(int64_t n, int64_t work, void (*fn)(void *ctx, int64_t i0, int64_t i1), void *ctx);
// TEST-ONLY (the first-light comparison): the same forward, also returning every application's expert selection
// app_sel [n_app][T][n_used] (each position's chosen experts in ascending index, from ink2_decoder_layer_sel: the
// router run again on the same MLP input, so nothing else changes). app_sel NULL is ink2_forward_chunk exactly.
ink2_status ink2_forward_chunk_sel(const ink2_shape *s, const ink2_weights *w, ink2_cache *c, int p0, int T,
                                   const int *ids, float *logits, int flags, float *app_states, int *app_sel);

// One operation of a layer or the model on recorded inputs, for the fixture harness's single-step lines (the ops and
// their layouts are listed beside the definition in inkling2.c); the same code the forward runs.
ink2_status ink2_op_step(const ink2_shape *s, const ink2_weights *w, const char *module, const char *op, int n, int in_d,
                         const float *const *in, const int *iin, float *out, float *out2, int *iout);

// The attention's sub-steps one at a time, on a sub-module's recorded inputs, for the fixture harness (the steps and
// their inputs are listed beside the definition in inkling2.c).
ink2_status ink2_attention_step(const ink2_shape *s, const ink2_weights *w, int app, const char *step, int T,
                                const int *pos, const float *const *in, float *out, float *out2);

// TEST-ONLY isolated relative-branch activation probe (inert unless RUNNER_TEST_INK2_REL_PROBE is set).
typedef struct {
    int app;
    int T, H;
    float eps;
    const float *d;
    float *xq_in;
    float *g_rel;
} ink2_rel_probe;
void ink2_set_rel_probe(ink2_rel_probe *p);
ink2_rel_probe *ink2_active_rel_probe(void);

// TEST-ONLY (R4.48.25, tests/test_inkling2_vmath.c): the fast route's own kernels, run as the route runs them,
// for the operation-level gate.
// - ink2_test_vmath_form: the form this build takes, "avx2", "neon" or "scalar" (a build without either takes
//   pmath's scalar forms on the fast route too).
// - ink2_test_vmath: y[i] = exp(x[i]) (fn INK2_VM_EXP), in whole vector blocks and a scalar tail, as the attention's
//   softmax takes them. Returns 0, or -1 for an unknown fn. (R4.48.26 removed the vector tanh: its only caller was the
//   vector SwiGLU.)
// - ink2_test_swiglu: the SwiGLU of n rows of act [n][2F] (the gate's F values then the up's), in place, through the
//   route's ink2_swiglu_range, with the given softcaps.
// - ink2_test_swiglu_ref (R4.48.26): the reference route's scalar SwiGLU (ink2_swiglu) of one gate and up value.
// - ink2_test_attn_core: one query against nk keys of one head (hd wide, keys and values nk x hd, a sink logit, no
//   relative bias, every key admitted), through the fast core (fast = 1) or the reference core (fast = 0); out [hd].
enum { INK2_VM_EXP = 0 };
const char *ink2_test_vmath_form(void);
int ink2_test_vmath(int fn, const float *x, float *y, int n);
void ink2_test_swiglu(float gate_cap, float up_cap, float *act, int F, int n);
float ink2_test_swiglu_ref(float gate_cap, float up_cap, float g, float u);
ink2_status ink2_test_attn_core(int fast, int hd, int nk, const float *q, const float *k, const float *v, float sink,
                                float *out);

// Inkling 2 Mini's --train-gpu (Metal; src/inkling2_model.c): the backward's products through the training instance.
// rows: y[t] = W x[t] for T rows (x stride n_in, y stride n_out); mvT: dx[t] += W^T dy[t] (strides n_out, n_in). Each
// returns 1 when it wrote its whole output with the host loop's bits (a device output the guard flagged recomputed by
// the references below), 0 when it wrote nothing (the caller runs its own loop on its untouched input).
typedef struct ink2_train_dev {
    void *ctx;
    int (*rows)(void *ctx, const float *W, int n_out, int n_in, int T, const float *x, float *y);
    int (*mvT)(void *ctx, const float *W, int n_out, int n_in, int T, const float *dy, float *dx);
} ink2_train_dev;
// The reference route's products as the host computes them, in this strict unit: one output of ink2_matvec (the
// serial uncontracted dot), ink2_matvec over T strided columns, and one input of the backward's transposed chain
// (src/inkling2_bwd.c b_mvT_range: fmaf from acc over ascending outputs, a zero dy skipped).
float ink2_ref_dot(const float *row, const float *x, int n_in);
void  ink2_ref_rows(const float *W, int n_out, int n_in, int T, const float *x, size_t xs, float *y, size_t ys);
float ink2_ref_mvT_one(const float *W, int n_out, int n_in, int i, const float *dyt, float acc);
// the experts' transposed chain for one input (inkling2_bwd.c b_moe_layer): fmaf from acc over every output, a zero
// dy included
float ink2_ref_mvT_one_all(const float *W, int n_out, int n_in, int i, const float *dyt, float acc);
// Inkling's experts under --train-gpu: the reference route's expert layers (the forward's ink2_expert_layer_c and the
// backward's b_moe_layer) run experts as the outer loop over every position's routing, each expert's positions in one
// product, when the thread running them has this set (model_inkling2_lora_backward sets it for its call and restores
// it). rows: y [T][n_out] = W x for expert e's matrix (stack 0 gate_up, 1 down) of layer; mvT: dx [T][n_in] += W^T dy
// with every term. 1: done with the host loop's bits; 0: not done (the caller's loop runs on its untouched input).
typedef struct ink2_train_experts {
    void *ctx;
    int (*rows)(void *ctx, int layer, int stack, int e, const float *W, int n_out, int n_in, int T, const float *x,
                float *y);
    int (*mvT)(void *ctx, int layer, int stack, int e, const float *W, int n_out, int n_in, int T, const float *dy,
               float *dx);
} ink2_train_experts;
void ink2_set_train_experts(const ink2_train_experts *h);
const ink2_train_experts *ink2_get_train_experts(void);

#endif
