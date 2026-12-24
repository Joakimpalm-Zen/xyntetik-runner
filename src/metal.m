// Metal GPU backend: full single-token forward pass on Apple GPUs.
// Compiled without ARC; every object lives for the process lifetime.
#import <Metal/Metal.h>

#include "runner.h"
#include "inkling2.h"
#include "fpclass.h"
#include "metal_library.h"
#include "compat.h"   // plat_ram_available_bytes: the residency guard below
#include "metal_admission.h"
#include "dn_eps.h"
#include "micro_sched.h"   // MICRO_SCHED_TILES_MIN: the tiles' floor, one value for the recorder and the replay

#include <mach/mach.h>   // vm_allocate: the KV cache's host allocation (R3.68)
#include <pthread.h>
#include <time.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

// Direct ggml type indices. Missing pipelines stay nil, including for
// types supported only by other backends or the Inkling library.
enum { METAL_TYPE_SLOTS = T_Q2_0 + 1 };
// Weight-mmap wraps. Enough for a 64 GB monolithic file at the M1's 4.29 GB
// per-buffer ceiling, with room to spare; exceeding it is reported, not
// silently truncated.
enum { METAL_MAX_WBUF = 24 };

typedef struct {
    id<MTLDevice>       dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> p_rmsnorm, p_qknorm, p_headnorm, p_rope, p_store, p_attn;
    id<MTLComputePipelineState> p_attn_chunk, p_attn_comb;
    id<MTLComputePipelineState> p_attn_coop, p_attn_chunk_coop;  // cooperative KV score read
    id<MTLComputePipelineState> p_attn_chunk_gqa;   // one group per KV head (grouped-query)
    id<MTLComputePipelineState> p_attn_tile;   // prefill: several columns share each KV read
    // R8.8, the loaded adapter on the device: A and B per (layer, slot) for
    // the GPU-resident layers (NULL where there is none), the rank and the
    // folded scale beside them, and the [columns][r] inner-projection scratch.
    id<MTLComputePipelineState> p_lora_a, p_lora_b;
    id<MTLBuffer> *lora_a, *lora_b;
    int           *lora_r_of;
    float         *lora_scale;
    int            lora_n, lora_r;
    id<MTLBuffer>  lora_t;
    size_t         lora_t_cols;
    id<MTLComputePipelineState> p_silu, p_gelu, p_add, p_scale;
    id<MTLComputePipelineState> p_sigmul;   // attention output gate (x *= sigmoid(g))
    id<MTLComputePipelineState> p_head_sigmul, p_gelu_erf;   // spark2_5
    id<MTLComputePipelineState> p_moe_route, p_moe_actmul, p_moe_sum, p_trace_copy;
    id<MTLComputePipelineState> p_moe_route_replay;
    int           moe_renorm;   // the router's renormalisation (expert_weights_norm), k_moe_route's flag
    int           moe_gating;   // 0 softmax, 1 sigmoid (moe_route_opts.gating)
    float         moe_wscale;   // expert_weights_scale (0 or 1: none)
    id<MTLComputePipelineState> p_mv[METAL_TYPE_SLOTS];       // indexed by ggml type
    id<MTLComputePipelineState> p_mm[METAL_TYPE_SLOTS];       // tiled prefill GEMM
    id<MTLComputePipelineState> p_mvf[METAL_TYPE_SLOTS];      // fast decode matvec
    id<MTLComputePipelineState> p_mvfc_q4k;   // its Q4_K twin, columns inside the block walk
    id<MTLComputePipelineState> p_mvg_q4k;   // narrow-slice Q4_K decode (R3.28.2)
    id<MTLComputePipelineState> p_mvg_q6k;   // narrow-slice Q6_K decode (R3.28.3)
    id<MTLComputePipelineState> p_mvc[METAL_TYPE_SLOTS];      // identity matvec twins, columns inside
    id<MTLComputePipelineState> p_mv2[METAL_TYPE_SLOTS];      // two-row identity decode matvec
    id<MTLComputePipelineState> p_moe_mv[METAL_TYPE_SLOTS];   // indexed by ggml type
    id<MTLComputePipelineState> p_moe_gua[METAL_TYPE_SLOTS]; // fused gate+up+act
    id<MTLComputePipelineState> p_rope_store, p_add_rmsnorm; // decode fusion
    id<MTLComputePipelineState> p_layernorm, p_add_layernorm; // stablelm's LayerNorm, its norms [w | b]
    id<MTLComputePipelineState> p_attn_front_q8;             // front megakernel
    id<MTLComputePipelineState> p_attn_front_q40, p_attn_front_q4k;
    id<MTLComputePipelineState> p_attn_front_q6k, p_attn_front_q4k6;
    id<MTLComputePipelineState> p_moe_mm[METAL_TYPE_SLOTS];  // grouped MMA, f32-staged
    id<MTLComputePipelineState> p_moe_mmh[METAL_TYPE_SLOTS];  // half-staged twins
    id<MTLComputePipelineState> p_moe_group;                 // slot-by-expert sort
    // The model mmap, wrapped zero-copy: one buffer, or several when the file
    // exceeds maxBufferLength. Cuts fall at TENSOR boundaries, so a dispatch
    // binds the one buffer holding its tensor plus an offset; adjacent wraps may
    // overlap by a page because a no-copy wrap starts page-aligned.
    id<MTLBuffer> wbuf[METAL_MAX_WBUF];
    uint64_t      wbuf_base[METAL_MAX_WBUF];   // host address of each wrap's byte 0
    uint64_t      wbuf_end[METAL_MAX_WBUF];    // one past its last byte's address
    int           n_wbuf;
    bool          weights_copied;
    // Sticky: a weight range no wrap holds ends the offload for this model.
    bool          bind_failed;
    // R3.68: the KV cache is the host allocation kv_host_k / kv_host_v
    // (m->kcache, m->vcache point at it), and the GPU sees each device layer's
    // K and V rows through kreg[l] / vreg[l], a no-copy buffer over the rows
    // [0, kv_mapped) of that region, row 0 at byte kreg_in[l] / vreg_in[l].
    uint8_t      *kv_host_k, *kv_host_v;
    size_t        kv_host_k_len, kv_host_v_len;   // page-rounded
    // the absorbed multi-head latent attention's one table (model_kv_v_shared): V reads the K row, so the V host
    // allocation and every V region ARE K's (one allocation, one store, one free)
    bool          kv_v_shared;
    id<MTLBuffer> *kreg, *vreg;
    uint64_t     *kreg_in, *vreg_in;
    int           kv_mapped;     // rows every region covers (clamped to its own rows)
    int           kv_step;       // rows per grow
    int           kv_layers;     // the device layers: only their regions are wrapped
    bool          kv_skip_grow;  // RUNNER_TEST_METAL_KV_SKIP_GROW: skip one grow
    uint64_t      kv_wlen, kv_ws_limit;   // the wrapped weights and the working set, for a grow
    int           kv_grows;      // grows since the load, for the end-of-run line
    int           kv_high;       // the most rows the cache mapped (a refusal unmaps; this stays)
    int           kv_refused_rows;   // the grow that did not fit, when one did not
    bool          kv_refused;    // a grow did not fit: every later reserve says so (kv_why)
    char          kv_why[256];
    char          last_error[256];  // R6.98: last runtime forward error, carried into route_fallback
    id<MTLBuffer> x, xb, xb2, q, kt, vt, hb, hb2, att, logits;
    id<MTLBuffer> xsc;              // per-column max|x| for the scaled tiled GEMMs
    int           xsc_cap;          // columns it holds
    id<MTLComputePipelineState> p_colabsmax;
    id<MTLBuffer> agate;             // [n][q_dim] attention output gate scratch
    // qwen35 Gated DeltaNet (R4.10): the mixer's pipelines, its per-column
    // scratch (the fused projection, z, raw beta and alpha, the conv output,
    // the heads' output) and per-layer constants. The recurrent state is the
    // model's own: m->ssm_conv_state and m->ssm_state_mem point into dn_conv
    // and dn_state, as m->kcache points into kc.
    id<MTLComputePipelineState> p_dn_conv, p_dn_ring, p_dn_l2norm, p_dn_recur,
                                p_dn_gnorm, p_q35_split;
    id<MTLComputePipelineState> p_m2_conv, p_m2_scan, p_m2_gnorm;   // Mamba-2
    id<MTLComputePipelineState> p_lf_conv, p_lf_ring;   // LFM2's short convolution (R3.42)
    id<MTLComputePipelineState> p_relu2;   // nemotron_h's gate-less MLP
    id<MTLComputePipelineState> p_xielu;   // Apertus's gate-less MLP
    // deepseek2's multi-head latent attention (kernels.metal k_mla_*): the layout steps around the shared attention
    // kernels, both forms; mla is their per-column scratch (metal_mla_cols), mla_kvn / mla_kvb per layer the latent's
    // RMS norm and (the absorbed form) kv_b dequantized, as the CPU holds them
    id<MTLComputePipelineState> p_mla_q_naive, p_mla_kv_naive, p_mla_pack, p_mla_q_absorb, p_mla_k_absorb,
                                p_mla_out_absorb, p_mla_mv_f32;
    id<MTLBuffer> mla;
    id<MTLBuffer> *mla_kvn, *mla_kvb;   // per layer (METAL_LAYER_TABLES)
    id<MTLBuffer> *selb;                // per MoE layer: the selection-only bias (exp_probs_b), nil without one
    id<MTLBuffer> dn_qkv, dn_z, dn_braw, dn_araw, dn_aux, dn_y;
    id<MTLBuffer> dn_conv, dn_state;
    id<MTLBuffer> *dn_cw, *dn_dt, *dn_A, *dn_nw;   // per layer, nil off recurrent layers
    id<MTLBuffer> *dn_cb, *dn_D;                   // Mamba-2: the conv bias, the D skip
    id<MTLBuffer> att_acc, att_ms;   // chunked-decode partials
    id<MTLBuffer> moe_logits, moe_sel, moe_selw, moe_hb, moe_hb2, moe_eout;
    id<MTLBuffer> moe_colmap, moe_eoff;   // grouped-MMA slot map + offsets
    id<MTLBuffer> moe_trace_logits;
    // RUNNER_MOE_REPLAY (and test-gpu-identity's pin) on the router, R3.25.1:
    // the recorded choices as [replay_npos][replay_nlayer][used] ids, the
    // three counters model.c reports, and the first column's position
    id<MTLBuffer> replay_tab, replay_cnt;
    int           replay_npos, replay_nlayer, route_pos;
    bool          replay_tried;
    id<MTLBuffer> moe_sh, moe_shl;   // shared expert: [out | gate | up] per column, its gate logits
    id<MTLBuffer> moe_lat;           // LatentMoE: [the experts' input | their weighted sum], each n x latent
    id<MTLBuffer> inv_freq, inv_freq_local, out_norm, dummy;
    int           norm_embd, norm_groups;   // k2-horizon: a norm over the hidden vector (width norm_embd) runs in
                                            // norm_groups equal slices, as model.c's xnorm (1: full width)
    bool          layernorm;                // StableLM main norms use [weight | bias]
    id<MTLBuffer> tapbuf;   // R6.161.1 test seam: model_kv_tap's buffer, wrapped without a copy (nil: off)
    id<MTLBuffer> *ppn;                 // gemma4 E-series per-layer post_norm
    id<MTLBuffer> ple, ple_tmp;         // [n][n_layer][P] slices, [n][P] gate
    id<MTLBuffer> *attn_norm, *ffn_norm;        // per layer
    id<MTLBuffer> *bq, *bk, *bv, *bo;           // per layer, may be nil
    id<MTLBuffer> *qn, *kn;                     // qwen3 per-head q/k norms
    id<MTLBuffer> *sinks;                       // gpt-oss attention sinks
    id<MTLBuffer> *gib, *geb, *ueb, *deb;       // gpt-oss MoE biases
    id<MTLBuffer> *pan, *pfn;                   // gemma sandwich norms
    id<MTLBuffer> *gpn1, *gprn2, *gpn2;         // gemma4 MoE branch norms
    id<MTLBuffer> *ggis, *gdsc;                 // gemma4 router/down scales
    id<MTLBuffer> suppress;                     // gemma never-emit token ids
    int batch_cap;                              // scratch rows allocated
    int att_cols;                               // columns of scores `att` holds
    bool mv_q4k_default;   // the fast Q4_K matvec is this model's default:
                           // dense models only (metal_mv_fast_for)
    // The NextN/MTP head on the device (gpu_mtp_*, a full split of a one-stream model): its block, index n_layer,
    // runs here over the per-layer tables and KV region the load extended by one (metal_nl); mtp_rows holds the
    // last forward's final residual rows (host copies: the head pairs each with the next token)
    bool          mtp;
    float        *mtp_rows;                       // [n_batch][n_embd]
    id<MTLBuffer> mtp_in, mtp_cat, mtp_logits;    // [2][64][n_embd] embeddings then h rows; [64][2 n_embd]; [n_vocab]
    id<MTLBuffer> mtp_enorm, mtp_hnorm, mtp_hdnorm;
} gpu_t;

// The layers the device's per-layer state covers: the backbone, and the NextN/MTP block when a head is bound (one
// stream: hyper-connection families run their head on the Qwen4 products route)
static int metal_nl(const model_t *m) {
    return m->n_layer + (m->mtp_ready && !m->hyper_conn ? 1 : 0);
}

static void lora_dev_release(gpu_t *g);

// The per-layer constant tables of gpu_t, each an array of n_layer buffers.
// One list for the places that walk them all (the allocation with its check,
// the release), so a table named here is made, checked and freed together.
#define METAL_LAYER_TABLES(X)                                              \
    X(attn_norm) X(ffn_norm) X(bq) X(bk) X(bv) X(bo) X(qn) X(kn) X(sinks) \
    X(gib) X(geb) X(ueb) X(deb) X(ppn) X(pan) X(pfn)                      \
    X(gpn1) X(gprn2) X(gpn2) X(ggis) X(gdsc)                              \
    X(dn_cw) X(dn_dt) X(dn_A) X(dn_nw) X(dn_cb) X(dn_D) X(selb)           \
    X(mla_kvn) X(mla_kvb)

// mirrors struct mv_args in kernels.metal — keep the field order in step
typedef struct { int n_in, n_out; uint64_t w_off; int has_bias;
                 int n_col, x_stride, y_stride, col_tile; } mv_args;
typedef struct { int n_in, n_out, n_col; uint64_t w_off;
                 int has_bias, x_stride, y_stride; } mm_args;
typedef struct { int n, x_stride, y_stride; float eps; } norm_args;
// mirrors struct dn_args in kernels.metal — keep the field order in step
typedef struct { int n, convdim, histn, K, in_stride, sk, ng, nh, hv, keydim, inner;
                 float l2_eps, rms_eps; } dn_args;
// mirrors struct m2_args in kernels.metal — keep the field order in step
typedef struct { int n, conv_dim, histn, K, d_in_proj, inner, ng, nh, hd, ds;
                 float rms_eps; } m2_args;

// kernels.metal's lf_args (R3.42)
typedef struct { int n, E, histn, K, stride; } lf_args;

// A recurrent model whose mixer layers Metal runs (R4.10): the qwen35 Gated
// DeltaNet, the Mamba-2 hybrids, and LFM2's short convolution (dense and MoE).
static bool metal_recurrent(const model_t *m) {
    return m->qwen35 || m->granite_hybrid || m->nemotron_h || m->lfm2;
}
typedef struct { int kv_dim, q8, stride, pos, kv_rows; uint64_t off, row_b;
                 int vq8; uint64_t voff, vrow_b;
                 int tap, tap_stride, tap_npos, tap_pad; uint64_t tap_base; } store_args;
typedef struct { int n_head, n_kv, head_dim, half_dim, pos, neox;
                 float mscale; int q_off_e, k_off_e, v_off_e;
                 uint64_t kc_off, vc_off;
                 int tap, tap_stride, tap_npos, tap_pad; uint64_t tap_base; } rope_store_args;
// R6.161.1: the tap fields of a store's arguments for layer l (all zero when
// the tap is off, and the kernels then never touch buffer 5 / 7)
#define METAL_TAP_FIELDS(G, M, L) \
    ((G)->tapbuf && (M)->kv_tap) ? 1 : 0, \
    ((G)->tapbuf && (M)->kv_tap) ? (M)->kv_tap->stride : 0, \
    ((G)->tapbuf && (M)->kv_tap) ? (M)->kv_tap->n_pos : 0, 0, \
    ((G)->tapbuf && (M)->kv_tap) ? (uint64_t)(L) * (uint64_t)(M)->kv_tap->n_pos * 2u * (uint64_t)(M)->kv_tap->stride : 0
typedef struct { int n; float eps; } add_norm_args;
typedef struct { int n_embd, n_head, n_kv, head_dim, half_dim, pos, neox;
                 float mscale, eps;
                 uint64_t wq_off, wk_off, wv_off;
                 int has_bq, has_bk, has_bv;
                 uint64_t kc_off, vc_off;
                 int has_qn, has_kn; } attn_front_args;
typedef struct { int n_in, n_out; uint64_t g_off, u_off, estride_g, estride_u;
                 int xs, has_bias, act, slots_per_token, ys; } moe_gua_args;
typedef struct { int head_dim, n_heads, half_dim, pos, neox; float mscale; int stride; } rope_args;
// mirrors struct moe_route_opts in kernels.metal — keep the field order in step
typedef struct { int renorm, gating, has_selb; float wscale; } moe_route_opts;
// mirrors struct mla_args in kernels.metal — keep the field order in step
typedef struct { int n, H, r, rd, hd, qk, qn, vd, q_dim, kv_dim, xdim; } mla_args;
typedef struct { int head_dim, n_head, n_head_kv, n_ctx, pos; uint64_t l_off; float scale; int q8, window, has_sinks;
                 int q_stride, att_stride, out_stride, kv_rows; uint64_t v_off; int vq8; } attn_args;
typedef struct { int head_dim, n_head, n_head_kv, n_ctx, pos; uint64_t l_off; float scale;
                 int q8, window, chunk, n_chunks, kv_rows; uint64_t v_off; int vq8; } attn_chunk_args;
typedef struct { int head_dim, n_head, n_chunks, has_sinks; } attn_comb_args;

// Chunked decode attention, split by HEAD COUNT: the point is to fill the GPU,
// so the target is threadgroups (n_head * n_chunks); few-head models split
// finer, many-head ones hardly. RUNNER_METAL_ATTN_CHUNK sets a size to measure,
// 0 disables the split. The sweeps: docs/metal-tuning-evidence.md.
#define METAL_ATTN_MAX_CHUNKS 64
#define METAL_ATTN_TARGET_GROUPS 256
// A FLOOR on positions per chunk, not a veto on chunking: below it the split is
// overhead (8 chunks of 5 at 40 tokens measured slower). Short context falls
// back to the single-pass kernel through the n_chunks < 2 test below.
#define METAL_ATTN_MIN_CHUNK 128
static int metal_attn_chunk_override(void) {
    static _Atomic int v = -2;
    if (v == -2) {
        const char *e = getenv("RUNNER_METAL_ATTN_CHUNK");
        int r = -1;
        if (e && *e) { long n = strtol(e, NULL, 10); if (n >= 0) r = (int)n; }
        v = r;   // one store: another slot never reads the draft -1
    }
    return v;
}

typedef struct { int n_in, n_out; uint64_t w_off, estride;
                 int xs, ys, has_bias, bias_stride, slots_per_token;
                 int n_slots; } moe_args;   // n_slots: expert-major only

// RUNNER_MOE_REPLAY's device counts (forced slots, slots that differed,
// uncovered pairs) into model.c's report, and reset.
static void metal_replay_flush(gpu_t *g) {
    if (!g->replay_cnt) return;
    unsigned *c = (unsigned *)g->replay_cnt.contents;
    if (c[0] || c[1] || c[2]) {
        model_moe_replay_count(c[0], c[1], c[2]);
        c[0] = c[1] = c[2] = 0;
    }
}

// RUNNER_MOE_REPLAY (or test-gpu-identity's pin) on the router: model.c's
// table, built once per backend at its first forward. A table the device
// cannot hold leaves the router free, which the replay counts then show.
static void metal_replay_setup(gpu_t *g, model_t *m) {
    if (g->replay_tried) return;
    g->replay_tried = true;
    if (m->n_expert <= 0 || !model_moe_replay_on()) return;
    int np = 0;
    int *tab = model_moe_replay_table(m->n_layer, m->n_expert_used, &np);
    if (!tab) return;
    size_t cells = (size_t)np * m->n_layer * m->n_expert_used;
    g->replay_tab = [g->dev newBufferWithBytes:tab length:sizeof(int) * (cells ? cells : 1)
                                       options:MTLResourceStorageModeShared];
    free(tab);
    g->replay_cnt = [g->dev newBufferWithLength:3 * sizeof(unsigned)
                                       options:MTLResourceStorageModeShared];
    if (!g->replay_tab || !g->replay_cnt) {
        fprintf(stderr, "gpu: Metal MoE replay table allocation failed; the "
                "router stays free\n");
        [g->replay_tab release]; [g->replay_cnt release];
        g->replay_tab = g->replay_cnt = nil;
        return;
    }
    memset(g->replay_cnt.contents, 0, 3 * sizeof(unsigned));
    g->replay_npos = np;
    g->replay_nlayer = m->n_layer;
}

// ---------------------------------------------- the KV cache, mapped as used
// R3.68. The KV cache is the host's own allocation, page-aligned and zero-
// filled on demand as the CPU path's is, and m->kcache and m->vcache point into
// it. The GPU sees each device layer's K and V rows through a no-copy buffer
// over the rows in use, wrapped from the page at or below the region's start
// (region starts come from the one kv_off table, model_k_byte_off and
// model_v_byte_off, and are not page-aligned in general). The GPU makes a
// buffer resident in full at its first use (measured on Apple silicon, R3.68), so what
// is resident is what the buffers cover: a short prompt at -c 8192 holds one
// step of rows, not the context. A grow replaces the buffers at the top of a
// forward, in fixed steps; nothing is copied and storage stays shared, so the
// prefix cache, snapshots and the CPU fallback read the same memory as before.
// The pause a grow costs is the first use of the new buffers, which maps their
// whole range again: 7.8 to 41 ms per 256-row step at 2,048 to 8,192 rows of
// Qwen3-4B, under a fifth of a decode token at that context (R3.68).
enum { METAL_KV_STEP = 256 };

static int metal_kv_step_rows(void) {
    // RUNNER_TEST_METAL_KV_STEP: a gate arm, so a small step crosses many grows
    const char *v = getenv("RUNNER_TEST_METAL_KV_STEP");
    long r = v && *v ? strtol(v, NULL, 10) : 0;
    return r > 0 && r < INT_MAX ? (int)r : METAL_KV_STEP;
}

static int metal_kv_region_rows(const model_t *m, int l, int rows) {
    int own = model_kv_rows(m, l);
    return rows < own ? rows : own;
}

// The KV bytes the device layers' regions cover at `rows` rows; `layers`
// bounds the count to the device layers (n_layer before the split is known).
static uint64_t metal_kv_bytes_at(const model_t *m, int layers, int rows) {
    uint64_t b = 0;
    for (int l = 0; l < layers && l < metal_nl(m); l++) {
        if (model_kv_owner(m, l) != l) continue;
        size_t e = (size_t)metal_kv_region_rows(m, l, rows) * (size_t)model_kv_dim(m, l);
        b += (uint64_t)model_k_bytes_of(m, e);
        if (!model_kv_v_shared(m)) b += (uint64_t)model_v_bytes_of(m, e);
    }
    return b;
}

// A no-copy buffer over host bytes [start, start + len), from the page at or
// below start; *in is where start sits inside it.
static id<MTLBuffer> metal_kv_wrap(id<MTLDevice> dev, uint8_t *host, size_t host_len,
                                   size_t start, size_t len, uint64_t *in) {
    size_t pg = (size_t)vm_page_size;
    size_t lo = start / pg * pg, hi = (start + len + pg - 1) / pg * pg;
    if (hi > host_len) hi = host_len;
    *in = (uint64_t)(start - lo);
    return [dev newBufferWithBytesNoCopy:host + lo length:hi - lo
                                 options:MTLResourceStorageModeShared deallocator:nil];
}

static void metal_kv_free_regions(id<MTLBuffer> *k, id<MTLBuffer> *v, uint64_t *ik, uint64_t *iv,
                                  int n_layer) {
    for (int l = 0; l < n_layer; l++) {
        if (k) [k[l] release];
        if (v) [v[l] release];
    }
    free(k); free(v); free(ik); free(iv);
}

static void metal_kv_unmap(gpu_t *g, int n_layer) {
    if (!g) return;
    metal_kv_free_regions(g->kreg, g->vreg, g->kreg_in, g->vreg_in, n_layer);
    g->kreg = g->vreg = NULL;
    g->kreg_in = g->vreg_in = NULL;
    g->kv_mapped = 0;
}

// Cover rows [0, rows) of every device region (each clamped to its own rows).
// The new buffers are made before the old ones go, so a failure leaves the
// mapping as it was.
static bool metal_kv_map(gpu_t *g, const model_t *m, int rows) {
    int nl = metal_nl(m);
    id<MTLBuffer> *nk = calloc((size_t)nl, sizeof(id)), *nv = calloc((size_t)nl, sizeof(id));
    uint64_t *ik = calloc((size_t)nl, sizeof(uint64_t)), *iv = calloc((size_t)nl, sizeof(uint64_t));
    bool ok = nk && nv && ik && iv;
    for (int l = 0; ok && l < g->kv_layers && l < nl; l++) {
        if (model_kv_owner(m, l) != l) continue;
        size_t e = (size_t)metal_kv_region_rows(m, l, rows) * (size_t)model_kv_dim(m, l);
        size_t klen = model_k_bytes_of(m, e), vlen = model_v_bytes_of(m, e);
        if (klen) {
            nk[l] = metal_kv_wrap(g->dev, g->kv_host_k, g->kv_host_k_len,
                                  model_k_byte_off(m, l), klen, &ik[l]);
            ok = nk[l] != nil;
        }
        if (ok && g->kv_v_shared) {
            nv[l] = [nk[l] retain];   // the same rows (model_v_byte_off is K's offset in the one table)
            iv[l] = ik[l];
        } else if (ok && vlen) {
            nv[l] = metal_kv_wrap(g->dev, g->kv_host_v, g->kv_host_v_len,
                                  model_v_byte_off(m, l), vlen, &iv[l]);
            ok = nv[l] != nil;
        }
    }
    if (!ok) {
        metal_kv_free_regions(nk, nv, ik, iv, nl);
        return false;
    }
    metal_kv_free_regions(g->kreg, g->vreg, g->kreg_in, g->vreg_in, nl);
    g->kreg = nk; g->vreg = nv; g->kreg_in = ik; g->vreg_in = iv;
    g->kv_mapped = rows < m->n_ctx ? rows : m->n_ctx;
    if (g->kv_mapped > g->kv_high) g->kv_high = g->kv_mapped;
    return true;
}

// Layer l's K (V) region buffer and where its row 0 sits in it: the values a
// bind site passes in place of the whole cache and model_k_byte_off.
static inline id<MTLBuffer> metal_kbuf(const gpu_t *g, const model_t *m, int l) {
    id<MTLBuffer> b = g->kreg ? g->kreg[model_kv_owner(m, l)] : nil;
    return b ? b : g->dummy;
}
static inline id<MTLBuffer> metal_vbuf(const gpu_t *g, const model_t *m, int l) {
    id<MTLBuffer> b = g->vreg ? g->vreg[model_kv_owner(m, l)] : nil;
    return b ? b : g->dummy;
}
static inline uint64_t metal_koff(const gpu_t *g, const model_t *m, int l) {
    return g->kreg_in ? g->kreg_in[model_kv_owner(m, l)] : 0;
}
static inline uint64_t metal_voff(const gpu_t *g, const model_t *m, int l) {
    return g->vreg_in ? g->vreg_in[model_kv_owner(m, l)] : 0;
}

// The host-side check before every encode: the rows a forward writes and
// reads must be mapped. A kernel reading past a region's buffer is undefined
// on Apple GPUs, so a missed grow is refused here, loudly, as a runtime
// failure (the CPU then continues on the same rows).
static bool metal_kv_covers(gpu_t *g, int rows) {
    if (rows <= g->kv_mapped) return true;
    snprintf(g->last_error, sizeof g->last_error,
             "KV rows up to %d are not mapped (%d mapped)", rows, g->kv_mapped);
    fprintf(stderr, "gpu: KV rows up to %d are not mapped (%d mapped): the forward is "
            "refused before it is encoded\n", rows, g->kv_mapped);
    return false;
}

// The KV cache's host allocations (R3.68) live in this process: how many and
// how large, and how many were ever made. Only the held-after-free seam reads
// them: an unload that released the region buffers but not the allocation
// under them moves neither the device figure nor, at a small context, the
// footprint (fable's read of #877).
static _Atomic long kv_host_live, kv_host_live_bytes, kv_host_made;

static void metal_kv_host_free(uint8_t *p, size_t len) {
    if (!p) return;
    vm_deallocate(mach_task_self(), (vm_address_t)p, len);
    atomic_fetch_sub(&kv_host_live, 1);
    atomic_fetch_sub(&kv_host_live_bytes, (long)len);
}

static void gpu_release_state(gpu_t *g, int n_layer) {
    if (!g) return;
#define X(t)                                                       \
    if (g->t) {                                                    \
        for (int l = 0; l < n_layer; l++) [g->t[l] release];       \
        free(g->t);                                                \
    }
    METAL_LAYER_TABLES(X)
#undef X
    [g->p_attn_coop release]; [g->p_attn_chunk_coop release]; [g->p_attn_chunk_gqa release];
    [g->p_attn_tile release];
    [g->p_dn_conv release]; [g->p_dn_ring release]; [g->p_dn_l2norm release];
    [g->p_dn_recur release]; [g->p_dn_gnorm release]; [g->p_q35_split release];
    [g->p_m2_conv release]; [g->p_m2_scan release]; [g->p_m2_gnorm release];
    [g->p_lf_conv release]; [g->p_lf_ring release];
    [g->p_relu2 release];
    [g->p_xielu release];
    [g->p_mla_q_naive release]; [g->p_mla_kv_naive release]; [g->p_mla_pack release];
    [g->p_mla_q_absorb release]; [g->p_mla_k_absorb release]; [g->p_mla_out_absorb release]; [g->p_mla_mv_f32 release];
    [g->mla release];
    [g->p_lora_a release]; [g->p_lora_b release];
    metal_replay_flush(g);
    lora_dev_release(g);
    for (int i = 0; i < g->n_wbuf; i++) [g->wbuf[i] release];
    metal_kv_unmap(g, n_layer);
    metal_kv_host_free(g->kv_host_k, g->kv_host_k_len);
    if (!g->kv_v_shared) metal_kv_host_free(g->kv_host_v, g->kv_host_v_len);
    g->kv_host_k = g->kv_host_v = NULL;
    id<MTLBuffer> bufs[] = { g->x, g->xb, g->xb2,
                             g->q, g->kt, g->vt, g->hb, g->hb2, g->att,
                             g->logits, g->att_acc, g->att_ms,
                             g->moe_logits, g->moe_sel, g->moe_selw,
                             g->moe_trace_logits, g->replay_tab, g->replay_cnt,
                             g->moe_hb, g->moe_hb2, g->moe_eout,
                             g->moe_colmap, g->moe_eoff, g->moe_sh, g->moe_shl, g->moe_lat,
                             g->inv_freq, g->inv_freq_local, g->out_norm,
                             g->dummy, g->tapbuf, g->suppress, g->ple, g->ple_tmp,
                             g->agate, g->dn_qkv, g->dn_z, g->dn_braw,
                             g->dn_araw, g->dn_aux, g->dn_y, g->dn_conv,
                             g->dn_state, g->mtp_in, g->mtp_cat, g->mtp_logits,
                             g->mtp_enorm, g->mtp_hnorm, g->mtp_hdnorm };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(*bufs); i++) [bufs[i] release];
    free(g->mtp_rows);
    g->mtp_rows = NULL;
    g->mtp = false;
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_mv[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_mm[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_mvf[i] release];
    [g->p_mvfc_q4k release];
    [g->p_mvg_q4k release];
    [g->p_mvg_q6k release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_mvc[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_mv2[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_moe_mv[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_moe_gua[i] release];
    [g->p_rope_store release]; [g->p_add_rmsnorm release];
    [g->p_layernorm release]; [g->p_add_layernorm release];
    [g->p_attn_front_q8 release];
    [g->p_attn_front_q40 release]; [g->p_attn_front_q4k release];
    [g->p_attn_front_q6k release]; [g->p_attn_front_q4k6 release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_moe_mm[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_moe_mmh[i] release];
    [g->p_moe_group release];
    [g->p_rmsnorm release]; [g->p_qknorm release]; [g->p_headnorm release];
    [g->p_rope release]; [g->p_store release]; [g->p_attn release];
    [g->p_attn_chunk release]; [g->p_attn_comb release];
    [g->p_silu release]; [g->p_gelu release]; [g->p_add release];
    [g->p_sigmul release]; [g->p_head_sigmul release]; [g->p_gelu_erf release];
    [g->p_scale release];
    [g->p_moe_route release]; [g->p_moe_actmul release];
    [g->p_moe_sum release]; [g->p_trace_copy release];
    [g->p_moe_route_replay release];
    if (g->xsc) [g->xsc release];
    if (g->p_colabsmax) [g->p_colabsmax release];
    [g->queue release];
    [g->dev release];
    free(g);
}

static bool metal_init_injected(const char *point) {
    const char *inject = getenv("RUNNER_METAL_INIT_INJECT_FAILURE");
    return inject && *inject && strcmp(inject, "0") &&
           (!strcmp(inject, "always") || !strcmp(inject, point));
}

// RUNNER_METAL_INIT_INJECT_FAILURE=const:<table>: the named per-layer constant
// table cannot be made (tests/test_gpu_declines.py); const:xsc, the tiled
// GEMMs' per-column scale buffer (metal_ensure_xsc,
// tests/test_batch_rows_match_cpu.py).
static bool metal_const_injected(const char *table) {
    const char *inj = getenv("RUNNER_METAL_INIT_INJECT_FAILURE");
    return inj && !strncmp(inj, "const:", 6) && !strcmp(inj + 6, table);
}

static bool metal_env_on(const char *name) {
    const char *v = getenv(name);
    return v && *v && strcmp(v, "0");
}

static bool metal_moe_batch_on(void) {
    const char *v = getenv("RUNNER_METAL_MOE_BATCH");
    return !v || !*v || (strcmp(v, "0") && strcmp(v, "off"));
}

// Decode fusion (RUNNER_METAL_FUSE, default ON): fold the per-layer decode
// chain — rope(q)+rope(k)+store, residual-add+rmsnorm, MoE gate+up+act —
// into single dispatches. Every fused kernel reproduces the unfused
// arithmetic element for element, so the contract is BYTE IDENTITY against
// RUNNER_METAL_FUSE=0, held by test-metal-fuse. Justified by the measured
// dispatch budget (686/token, 3.4-4.8 us chain cost each on 128 GB Apple Silicon Mac), not by
// any other engine's shape.
static bool metal_fuse_on(void) {
    const char *v = getenv("RUNNER_METAL_FUSE");
    return !v || !*v || (strcmp(v, "0") && strcmp(v, "off"));
}

static void metal_fuse_announce(void) {
    static _Atomic bool told;   // any slot may get here first (compat.h)
    if (plat_once(&told)) {
        fprintf(stderr, "gpu: decode fusion on "
                "(byte-identical; RUNNER_METAL_FUSE=0 disables)\n");
    }
}

static void metal_front_announce(id<MTLComputePipelineState> pipe,
                                 gpu_t *g) {
    static _Atomic bool told;   // any slot may get here first (compat.h)
    if (!plat_once(&told)) return;
    const char *name =
        pipe == g->p_attn_front_q8   ? "q8_0"    :
        pipe == g->p_attn_front_q40  ? "q4_0"    :
        pipe == g->p_attn_front_q4k  ? "q4_k"    :
        pipe == g->p_attn_front_q6k  ? "q6_k"    :
        pipe == g->p_attn_front_q4k6 ? "q4k+q6k" : "?";
    fprintf(stderr, "gpu: attention front on (%s)\n", name);
}

// Grouped simdgroup-MMA expert FFNs for prefill (RUNNER_METAL_MOE_MM, on by
// default). The k-sum is reassociated, so it answers to the fidelity bar
// (test-moe-mm-ab), not byte identity. 0 for "0"/"off", 2 for "half", else 1;
// not cached: the mv-vs-mm harness toggles it between loads in one process.
static int metal_moe_mm_on(void) {
    const char *v = getenv("RUNNER_METAL_MOE_MM");
    if (!v || !*v) return 1;
    if (!strcmp(v, "0") || !strcmp(v, "off")) return 0;
    return strcmp(v, "half") == 0 ? 2 : 1;
}

// A tiled GEMM steps its input 32 wide (MM_TK) and has no tail step: n_in
// must be a whole number of k-steps (every real model's is), and a K-quant
// chunk indexes a 256-superblock, so that too. One rule for the dense tile
// and the grouped expert tile. The expert tile had none: an expert layer 16
// wide read 16 past each weight row and each activation row, into the next
// row and the next slot.
static bool metal_mm_width_ok(uint32_t type, int n_in) {
    return n_in % 32 == 0 && !(ggml_block_size(type) == 256 && n_in % 256 != 0);
}


static bool gpu_init_fail(model_t *m, gpu_t *g, id<MTLLibrary> lib,
                          const char *why) {
    if (why && *why)
        fprintf(stderr, "gpu: Metal initialization failed (%s) — using CPU\n", why);
    else
        fprintf(stderr, "gpu: Metal initialization failed — using CPU\n");
    if (lib) [lib release];
    gpu_release_state(g, m ? metal_nl(m) : 0);
    return false;
}

// RUNNER_METAL_ATT_BYTES: the score scratch's bound (METAL_ATT_BYTES), so a
// test fixture's batch can be made to span several attention dispatches.
static uint64_t metal_att_bytes(void) {
    static _Atomic long long v = -1;
    if (v < 0) {
        const char *e = getenv("RUNNER_METAL_ATT_BYTES");
        long long b = e && *e ? atoll(e) : 0;
        v = b > 0 ? b : (long long)METAL_ATT_BYTES;   // one store
    }
    return (uint64_t)v;
}

static bool metal_buffer_ok(id<MTLBuffer> b) {
    return b != nil && b.contents != NULL;
}

// RUNNER_METAL_INJECT_FAILURE: "always", or N for the Nth command buffer
// checked across every slot ("once" and any other word: the first), as
// RUNNER_CUDA_INJECT_FAILURE=N fails the Nth device forward. N past 1 lands
// on a forward that follows others, with a recurrent fold live.
static bool metal_command_failed(id<MTLCommandBuffer> cb) {
    const char *inject = getenv("RUNNER_METAL_INJECT_FAILURE");
    static _Atomic long checked;
    bool injected = false;
    if (inject && *inject && strcmp(inject, "0")) {
        long k = atomic_fetch_add(&checked, 1) + 1;
        long want = atol(inject);
        injected = strcmp(inject, "always") == 0 || k == (want > 0 ? want : 1);
    }
    return injected || cb.status == MTLCommandBufferStatusError;
}

// One-line cb.error diagnostic (R6.98): keeps domain, code, localizedDescription,
// and optional command buffer label when MTLCommandBufferStatusError occurs,
// flattening embedded line breaks so the runtime-failure output stays one line.
static void metal_flat_copy(char *dst, size_t cap, const char *src) {
    if (!cap) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t j = 0;
    for (size_t i = 0; src[i] && j + 1 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        dst[j++] = (c == '\n' || c == '\r' || c == '\t') ? ' ' : (char)c;
    }
    dst[j] = '\0';
}

static void metal_format_cb_error(char *out, size_t cap, const char *what,
                                  id<MTLCommandBuffer> cb) {
    if (!cap) return;
    if (cb && cb.status == MTLCommandBufferStatusError) {
        NSError *err = cb.error;
        char dom[128], desc[256], lbl[128];
        metal_flat_copy(dom, sizeof dom,
                        err && err.domain ? err.domain.UTF8String : NULL);
        metal_flat_copy(desc, sizeof desc,
                        err && err.localizedDescription ? err.localizedDescription.UTF8String : NULL);
        metal_flat_copy(lbl, sizeof lbl,
                        cb.label && cb.label.length ? cb.label.UTF8String : NULL);
        long code = err ? (long)err.code : 0;
        const char *d = dom[0] ? dom : "unknown";
        const char *m = desc[0] ? desc : "no description";
        if (lbl[0])
            snprintf(out, cap, "%s (%s code=%ld: %s, label=%s)", what, d, code, m, lbl);
        else
            snprintf(out, cap, "%s (%s code=%ld: %s)", what, d, code, m);
    } else {
        snprintf(out, cap, "%s", what);
    }
}

static void metal_report_cb_error(const char *what, const char *action,
                                  id<MTLCommandBuffer> cb) {
    char msg[576];
    metal_format_cb_error(msg, sizeof msg, what, cb);
    fprintf(stderr, "gpu: %s — %s\n", msg, action);
}

static id<MTLBuffer> new_f32_scratch(id<MTLDevice> dev, size_t n) {
    if (n > SIZE_MAX / sizeof(float)) return nil;
    return [dev newBufferWithLength:n * sizeof(float)
                            options:MTLResourceStorageModeShared];
}

static void release_buf(id<MTLBuffer> b) {
    [b release];
}

// The Gated DeltaNet mixer's per-column scratch for nb columns, all or none.
// dn_qkv holds a recurrent layer's fused projection (conv_dim a column) and
// an attention layer's interleaved Q and gate (2 q_dim), as m->ssm_qkv does.
static bool metal_dn_scratch(gpu_t *g, model_t *m, size_t nb) {
    int q_dim = 0;
    for (int l = 0; l < metal_nl(m); l++)
        if (model_q_dim(m, l) > q_dim) q_dim = model_q_dim(m, l);
    int keydim = m->ssm.state * m->ssm.groups;
    int convdim = 2 * keydim + m->ssm.inner;
    int qkv = convdim > 2 * q_dim ? convdim : 2 * q_dim;
    int d_in_proj = convdim + m->ssm.inner + m->ssm.v_heads;   // Mamba-2's [z | xBC | dt]
    if (d_in_proj > qkv) qkv = d_in_proj;
    if (m->lfm2 && 3 * m->ssm.inner > qkv) qkv = 3 * m->ssm.inner;   // LFM2's [B | C | x]
    // LFM2 has no SSD heads (v_heads 0): its raw beta and alpha scratch is
    // unused, and a zero-length buffer is nil, so it takes one float
    size_t vh = m->ssm.v_heads > 0 ? (size_t)m->ssm.v_heads : 1;
    id<MTLBuffer> b[6] = {
        new_f32_scratch(g->dev, nb * (size_t)qkv),
        new_f32_scratch(g->dev, nb * (size_t)m->ssm.inner),
        new_f32_scratch(g->dev, nb * vh),
        new_f32_scratch(g->dev, nb * vh),
        new_f32_scratch(g->dev, nb * (size_t)convdim),
        new_f32_scratch(g->dev, nb * (size_t)m->ssm.inner) };
    bool ok = true;
    for (int i = 0; i < 6; i++) ok = ok && metal_buffer_ok(b[i]);
    if (!ok) {
        for (int i = 0; i < 6; i++) release_buf(b[i]);
        return false;
    }
    id<MTLBuffer> *dst[6] = { &g->dn_qkv, &g->dn_z, &g->dn_braw, &g->dn_araw,
                              &g->dn_aux, &g->dn_y };
    for (int i = 0; i < 6; i++) { release_buf(*dst[i]); *dst[i] = b[i]; }
    return true;
}

// The ONE place per-column scratch is sized: gpu_init calls it for n = 1 and
// gpu_forward_batch for larger batches, so a buffer added here exists in both
// (two lists once drifted and single-token sessions ran on nil bindings;
// `make test-metal-decode-only` holds it).
// deepseek2's per-column scratch (g->mla), region by region as mla_project lays the CPU's out: the kv_a output
// [r + rd], the normed latent [r], kv_b's output [H * (qn + vd)], the raw Q of the absorbed form [H * qk], and the
// heads' values packed for attn_output [H * vd]; each region starts on a 64-float boundary (metal_mla_off)
static size_t metal_mla_pad(size_t f) { return (f + 63) & ~(size_t)63; }
static size_t metal_mla_cols(const model_t *m) {
    size_t r = (size_t)m->mla_kv_lora, rd = (size_t)m->rope_dim, H = (size_t)m->n_head;
    size_t qk = (size_t)m->mla_qk, vd = (size_t)m->mla_v_dim, kvw = qk - rd + vd;
    return metal_mla_pad(r + rd) + metal_mla_pad(r) + metal_mla_pad(H * kvw) +
           metal_mla_pad(m->mla_absorb ? H * qk : 1) + metal_mla_pad(H * vd);
}
// region k's offset in floats for a forward of n columns (the regions in order, each n rows of its width)
enum { MLA_KVA, MLA_LAT, MLA_KVO, MLA_QR, MLA_OUT };
static size_t metal_mla_off(const model_t *m, int n, int region) {
    size_t r = (size_t)m->mla_kv_lora, rd = (size_t)m->rope_dim, H = (size_t)m->n_head;
    size_t qk = (size_t)m->mla_qk, vd = (size_t)m->mla_v_dim, kvw = qk - rd + vd;
    size_t w[4] = { r + rd, r, H * kvw, m->mla_absorb ? H * qk : 1 };
    size_t off = 0;
    for (int k = 0; k < region; k++) off += metal_mla_pad((size_t)n * w[k]);
    return off;
}

static bool metal_ensure_batch(gpu_t *g, model_t *m, int n) {
    if (!g || n <= g->batch_cap) return true;
    // eligibility keeps heterogeneous models off this path, but size off the
    // per-layer maxima anyway so the two sizing sites cannot drift apart
    int q_dim  = m->n_head * m->head_dim;
    int kv_dim = m->n_head_kv * m->head_dim;
    for (int l = 0; l < metal_nl(m); l++) {
        if (model_q_dim(m, l)  > q_dim)  q_dim  = model_q_dim(m, l);
        if (model_kv_dim(m, l) > kv_dim) kv_dim = model_kv_dim(m, l);
    }
    int xdim   = q_dim > m->n_embd ? q_dim : m->n_embd;
    size_t nb = (size_t)n;

    id<MTLBuffer> x      = new_f32_scratch(g->dev, nb * (size_t)m->n_embd);
    id<MTLBuffer> xb     = new_f32_scratch(g->dev, nb * (size_t)xdim);
    id<MTLBuffer> xb2    = new_f32_scratch(g->dev, nb * (size_t)xdim);
    // xdim, not q_dim: the gemma-4 MoE branch reuses q as its routed-branch
    // scratch and writes n_embd floats at offset 0 (enc_gemma_moe_ffn), and
    // gemma geometries decouple head_dim from n_embd in the direction that
    // makes q the SMALLER of the two -- gemma-3-4b is n_embd 2560 against
    // n_head 8 x head_dim 256 = 2048. At decode (nb == 1) the difference is
    // written straight past the end of the buffer.
    id<MTLBuffer> q      = new_f32_scratch(g->dev, nb * (size_t)xdim);
    id<MTLBuffer> kt     = new_f32_scratch(g->dev, nb * (size_t)kv_dim);
    id<MTLBuffer> vt     = new_f32_scratch(g->dev, nb * (size_t)kv_dim);
    id<MTLBuffer> hb     = new_f32_scratch(g->dev, nb * (size_t)m->n_ff);
    id<MTLBuffer> hb2    = new_f32_scratch(g->dev, nb * (size_t)m->n_ff);
    // the scores of as many columns as the scratch's bound allows: a wider
    // batch's attention goes out that many columns a dispatch
    // (metal_enc_attn_core, metal_admission.h)
    size_t att_cols = (size_t)metal_att_cols(n, m->n_head, m->n_ctx, metal_att_bytes());
    id<MTLBuffer> att    = new_f32_scratch(g->dev, att_cols * (size_t)m->n_head *
                                                   (size_t)m->n_ctx);
    if (metal_env_on("RUNNER_METAL_STATS"))
        fprintf(stderr, "metal-scratch n=%d att=%zu B\n", n,
                att_cols * (size_t)m->n_head * (size_t)m->n_ctx * sizeof(float));
    id<MTLBuffer> logits = new_f32_scratch(g->dev, nb * (size_t)m->n_vocab);
    int P = m->n_embd_ple;
    id<MTLBuffer> ple = nil, ple_tmp = nil;
    if (P > 0) {
        ple     = new_f32_scratch(g->dev, nb * (size_t)m->n_layer * P);
        ple_tmp = new_f32_scratch(g->dev, nb * (size_t)P);
    }
    id<MTLBuffer> agate = nil;
    bool gated = m->attn_out_gate || m->qwen35;   // qwen35: Q's interleaved gate
    if (gated)
        agate = new_f32_scratch(g->dev, nb * (size_t)q_dim);
    id<MTLBuffer> moe_logits = nil, moe_sel = nil, moe_selw = nil;
    id<MTLBuffer> moe_trace_logits = nil;
    id<MTLBuffer> moe_hb = nil, moe_hb2 = nil, moe_eout = nil;
    id<MTLBuffer> moe_colmap = nil, moe_eoff = nil;
    id<MTLBuffer> moe_sh = nil, moe_shl = nil, moe_lat = nil;
    bool shexp = m->n_expert > 0 && m->n_ff_shexp > 0;
    bool latent = m->n_expert > 0 && m->moe_latent > 0;
    if (m->n_expert > 0) {
        size_t route_slots = nb * (size_t)m->n_expert_used *
                             (size_t)metal_nl(m);
        size_t slots = nb * (size_t)m->n_expert_used;
        size_t moe_ff = (size_t)m->n_ff_exp * (m->moe_gemma ? 2u : 1u);
        moe_logits = new_f32_scratch(g->dev, nb * (size_t)m->n_expert);
        moe_sel    = [g->dev newBufferWithLength:sizeof(int) * route_slots
                                         options:MTLResourceStorageModeShared];
        moe_selw   = new_f32_scratch(g->dev, route_slots);
        moe_hb     = new_f32_scratch(g->dev, slots * moe_ff);
        moe_hb2    = new_f32_scratch(g->dev, slots * moe_ff);
        moe_eout   = new_f32_scratch(g->dev, slots * (size_t)m->n_embd);
        moe_colmap = [g->dev newBufferWithLength:sizeof(int) * slots
                                         options:MTLResourceStorageModeShared];
        moe_eoff   = [g->dev newBufferWithLength:sizeof(int) *
                                                 ((size_t)m->n_expert + 1)
                                         options:MTLResourceStorageModeShared];
        if (getenv("RUNNER_MOE_TRACE"))
            moe_trace_logits = new_f32_scratch(g->dev, nb * (size_t)metal_nl(m) *
                                                        (size_t)m->n_expert);
        if (shexp) {
            moe_sh  = new_f32_scratch(g->dev, nb * ((size_t)m->n_embd +
                                                   2 * (size_t)m->n_ff_shexp));
            moe_shl = new_f32_scratch(g->dev, nb);
        }
        if (latent) moe_lat = new_f32_scratch(g->dev, nb * 2u * (size_t)m->moe_latent);
    }
    if (!metal_buffer_ok(x) || !metal_buffer_ok(xb) || !metal_buffer_ok(xb2) ||
        !metal_buffer_ok(q) || !metal_buffer_ok(kt) || !metal_buffer_ok(vt) ||
        !metal_buffer_ok(hb) || !metal_buffer_ok(hb2) || !metal_buffer_ok(att) ||
        !metal_buffer_ok(logits) ||
        (P > 0 && (!metal_buffer_ok(ple) || !metal_buffer_ok(ple_tmp))) ||
        (gated && !metal_buffer_ok(agate)) ||
        (m->n_expert > 0 &&
         (!metal_buffer_ok(moe_logits) || !metal_buffer_ok(moe_sel) ||
          !metal_buffer_ok(moe_selw) || !metal_buffer_ok(moe_hb) ||
          !metal_buffer_ok(moe_hb2) || !metal_buffer_ok(moe_eout) ||
          !metal_buffer_ok(moe_colmap) || !metal_buffer_ok(moe_eoff) ||
          (getenv("RUNNER_MOE_TRACE") && !metal_buffer_ok(moe_trace_logits)) ||
          (shexp && (!metal_buffer_ok(moe_sh) || !metal_buffer_ok(moe_shl))) ||
          (latent && !metal_buffer_ok(moe_lat))))) {
        release_buf(x); release_buf(xb); release_buf(xb2); release_buf(q);
        release_buf(kt); release_buf(vt); release_buf(hb); release_buf(hb2);
        release_buf(att); release_buf(logits);
        release_buf(ple); release_buf(ple_tmp); release_buf(agate);
        release_buf(moe_logits); release_buf(moe_sel); release_buf(moe_selw);
        release_buf(moe_hb); release_buf(moe_hb2); release_buf(moe_eout);
        release_buf(moe_colmap); release_buf(moe_eoff);
        release_buf(moe_trace_logits);
        release_buf(moe_sh); release_buf(moe_shl); release_buf(moe_lat);
        return false;
    }

    release_buf(g->x); release_buf(g->xb); release_buf(g->xb2);
    release_buf(g->q); release_buf(g->kt); release_buf(g->vt);
    release_buf(g->hb); release_buf(g->hb2); release_buf(g->att);
    release_buf(g->logits);
    g->x = x; g->xb = xb; g->xb2 = xb2; g->q = q; g->kt = kt; g->vt = vt;
    g->hb = hb; g->hb2 = hb2; g->att = att; g->logits = logits;
    g->att_cols = (int)att_cols;
    if (P > 0) {
        release_buf(g->ple); release_buf(g->ple_tmp);
        g->ple = ple; g->ple_tmp = ple_tmp;
    }
    if (gated) {
        release_buf(g->agate);
        g->agate = agate;
    }
    if (m->n_expert > 0) {
        release_buf(g->moe_logits); release_buf(g->moe_sel);
        release_buf(g->moe_selw); release_buf(g->moe_hb);
        release_buf(g->moe_hb2); release_buf(g->moe_eout);
        release_buf(g->moe_colmap); release_buf(g->moe_eoff);
        release_buf(g->moe_trace_logits);
        release_buf(g->moe_sh); release_buf(g->moe_shl); release_buf(g->moe_lat);
        g->moe_logits = moe_logits; g->moe_sel = moe_sel;
        g->moe_selw = moe_selw; g->moe_hb = moe_hb;
        g->moe_hb2 = moe_hb2; g->moe_eout = moe_eout;
        g->moe_colmap = moe_colmap; g->moe_eoff = moe_eoff;
        g->moe_trace_logits = moe_trace_logits;
        g->moe_sh = moe_sh; g->moe_shl = moe_shl; g->moe_lat = moe_lat;
    }
    if (metal_recurrent(m) && !metal_dn_scratch(g, m, nb)) return false;
    if (m->deepseek2) {
        id<MTLBuffer> mla = new_f32_scratch(g->dev, nb * metal_mla_cols(m));
        if (!metal_buffer_ok(mla)) { release_buf(mla); return false; }
        release_buf(g->mla);
        g->mla = mla;
    }
    g->batch_cap = n;
    return true;
}

// A device that exists is not a backend that works: --caps compiles the shader
// library as gpu_init does, so a failing library reports Metal unusable instead
// of a run that falls back to the CPU (tests/test_metal_shaders.m gates it).
// R4.48.70: every Metal device creation goes through here and is counted; a
// --gpu off run must create none (gpu_driver_load_attempts).
static _Atomic unsigned long g_driver_loads;
static id<MTLDevice> metal_device_create(void) {
    g_driver_loads++;
    return MTLCreateSystemDefaultDevice();
}
unsigned long gpu_driver_load_attempts(void) { return g_driver_loads; }
// R3.82.6: this backend does not count an instance's buffers
bool gpu_instance_shortfall(uint64_t *need, uint64_t *free_bytes,
                            const char **what, uint64_t *what_bytes) {
    (void)need; (void)free_bytes; (void)what; (void)what_bytes;
    return false;
}
void gpu_cuda_plan_switches(bool *tc2_forced_out, bool *tc2_off_out,
                            bool *sm80_on_out, bool *i8_on_out,
                            bool *q8x_on_out, bool *kvg_on_out,
                            bool *eager_out, int *limb_req_out) {
    if (tc2_forced_out) *tc2_forced_out = false;
    if (tc2_off_out)    *tc2_off_out = false;
    if (sm80_on_out)    *sm80_on_out = true;
    if (i8_on_out)      *i8_on_out = false;
    if (q8x_on_out)     *q8x_on_out = false;
    if (kvg_on_out)     *kvg_on_out = true;
    if (eager_out)      *eager_out = false;
    if (limb_req_out)   *limb_req_out = -1;
}

// Every exported function that reaches Objective-C drains its own autorelease
// pool: callers are plain C threads with none, and each load leaked ~113 MB in
// the driver without it. Nothing pool-dependent outlives a return
// (tests/test_metal_memory.py).
bool gpu_available(char *name, int cap) {
    @autoreleasepool {
    id<MTLDevice> dev = metal_device_create();
    if (!dev) {
        fprintf(stderr, "gpu: no Metal device is available — using CPU\n");
        return false;
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:
                              [NSString stringWithUTF8String:k_metal_src]
                                           options:nil
                                             error:&err];
    if (!lib) {
        fprintf(stderr, "gpu: Metal device present but its shader library does "
                "not compile — reporting no GPU backend (every run would be "
                "CPU-speed): %s\n",
                err ? err.localizedDescription.UTF8String : "(no diagnostic)");
        [dev release];
        return false;
    }
    if (name) snprintf(name, cap, "%s", dev.name.UTF8String);
    [lib release];
    [dev release];
    return true;
    }
}

bool gpu_unified_memory(void) { return true; }

// No WDDM on macOS: unified memory has no separate video budget to report.
bool gpu_os_vidmem(const model_t *m, uint64_t *budget, uint64_t *usage,
                   uint64_t *nonlocal) {
    (void)m; (void)budget; (void)usage; (void)nonlocal;
    return false;
}

// unified memory: --fit's RAM figure is already the device's budget
bool gpu_device_budget(int reserve_vram_pct, uint64_t already_held,
                       bool allow_integrated, model_gpu_budget_info *out) {
    (void)reserve_vram_pct; (void)already_held; (void)allow_integrated; (void)out;
    return false;
}

bool gpu_offload_budget(int reserve_vram_pct, uint64_t *budget,
                        uint64_t *headroom) {
    (void)reserve_vram_pct; (void)budget; (void)headroom;
    return false;
}

bool gpu_mem_info(size_t *free_bytes, size_t *total_bytes) {
    // unified memory: the RAM reservation governs; no separate VRAM pool
    (void)free_bytes; (void)total_bytes;
    return false;
}

// k_metal_sha is generated into kernels_metal.h alongside the source string
// itself, so it can only agree with the shaders this binary actually holds.
const char *gpu_shader_source_sha(void) { return k_metal_sha; }
const char *gpu_compute_capability(void) { return NULL; }   // a CUDA notion

bool gpu_max_working_set(size_t *bytes) {
    @autoreleasepool {
    id<MTLDevice> dev = metal_device_create();
    if (!dev) return false;
    uint64_t ws = dev.recommendedMaxWorkingSetSize;
    [dev release];
    if (ws == 0) return false;
    if (bytes) *bytes = (size_t)ws;
    return true;
    }
}

// Never run on a Mac. Returning false leaves the VRAM registry off on Metal,
// which is right: unified memory has no device-private pool, so --reserve-ram
// governs. Registry accounting would return [MTLDevice registryID] and need
// gpu_mem_info to report the working set, both to verify on a Mac first.
bool gpu_device_id(char *id, int cap) {
    (void)id; (void)cap;
    return false;
}

static bool gpu_type_ok(int type) {
    switch (type) {
        case T_F32: case T_F16: case T_BF16: case T_Q8_0: case T_Q4_0:
        case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q2_K: case T_Q3_K:
        case T_Q4_K:
        case T_Q5_K: case T_Q6_K: case T_IQ4_NL: case T_IQ4_XS: case T_MXFP4:
        case T_IQ1_S: case T_IQ1_M: case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S:
        case T_IQ3_XXS: case T_IQ3_S:
        case T_NVFP4:   // k_mv_nvfp4 (Nemotron 3.5 Bolt's SSM projections); its scale companion: enc_mv_n
            return true;
        default:
            return false;
    }
}

// Deterministic tracer for the "no Metal kernel for this type" diagnostic:
// every dense format the loader reads now has a kernel here, so the message
// below is reached naturally only by MoE expert types. The
// fallback contract (tensor and type named, output byte-identical to the
// CPU) is held by tests/test_gpu_declines.py through
// RUNNER_METAL_INIT_INJECT_FAILURE=no-kernel:IQ2_XXS, the same mechanism as
// cuda.c's inject_no_kernel.
static bool metal_inject_no_kernel(int type) {
    const char *inj = getenv("RUNNER_METAL_INIT_INJECT_FAILURE");
    return inj && !strncmp(inj, "no-kernel:", 10) &&
           !strcmp(inj + 10, ggml_type_name(type));
}

// The --caps answer for this backend, sourced from the admission test above so
// the advertised list and the loader agree by construction.
bool gpu_quant_ok(int type) { return gpu_type_ok(type); }

static bool metal_moe_type_ok(int type) {
    switch (type) {
        case T_F32: case T_F16: case T_Q8_0: case T_Q4_0: case T_Q4_1:
        case T_Q5_0: case T_Q5_1:   // Mellum's down banks (k_moe_mv_q5_0 / _q5_1, their gate-up and GEMM twins)
        case T_Q2_K: case T_Q3_K: case T_Q4_K: case T_Q5_K: case T_Q6_K:
        case T_MXFP4:
        case T_IQ2_XXS:   // Nemotron 3.5 Bolt (k_moe_mv_iq2_xxs; no grouped GEMM: its slots take the matvec)
            return true;
        default:
            return false;
    }
}

// R22.11 PR 3a: the admission (metal_admit and the checks it calls) speaks its refusal when gpu_init asks it, and
// is quiet when the load asks it ahead, through gpu_takes, to decide the route before the context is fixed: one
// function decides both, and a reason prints once
static _Thread_local bool admit_quiet;
static _Thread_local model_fit *admit_fit;
#define ADMIT_SAY(...) do {                                                         \
    if (admit_fit) {                                                               \
        char *reason = admit_fit->metal_reason;                                    \
        snprintf(reason, sizeof admit_fit->metal_reason, __VA_ARGS__);             \
        reason[strcspn(reason, "\n")] = '\0';                                      \
    } else if (!admit_quiet) fprintf(stderr, __VA_ARGS__);                         \
} while (0)

// Only products that always pass through enc_mv_n may carry a scale.
// Other projections can reach fused kernels that omit the multiplier.
static bool metal_tensor_type_ok_as(const gguf_tensor *t, bool moe, bool scaled_ok) {
    if (!t) return true;
    if (t->scale != 1.0f && !scaled_ok) {
        ADMIT_SAY( "gpu: tensor %s carries a per-tensor scale companion, "
                "unsupported for this Metal projection — using CPU\n", t->name);
        return false;
    }
    if ((moe ? metal_moe_type_ok(t->type) : gpu_type_ok(t->type)) &&
        !metal_inject_no_kernel(t->type))
        return true;
    ADMIT_SAY( "gpu: tensor %s uses %s, which has no Metal%s kernel — "
            "using CPU\n", t->name, ggml_type_name(t->type),
            moe ? " MoE" : "");
    return false;
}

static bool metal_tensor_type_ok(const gguf_tensor *t, bool moe) {
    return metal_tensor_type_ok_as(t, moe, false);
}

// The most experts (and picks) k_moe_route and k_moe_route_replay take: their per-token score arrays
// (kernels.metal MOE_ROUTE_MAX, the same number)
#define METAL_MOE_ROUTE_MAX 512

static bool metal_moe_supported(const model_t *m) {
    if (m->n_expert <= 0) return true;
    char why[200];
    if (m->n_expert_used < 1 ||
        model_moe_route_why(m->n_expert, m->n_expert_used, METAL_MOE_ROUTE_MAX, METAL_MOE_ROUTE_MAX, why,
                            sizeof why)) {
        // the words --info fit gives for the same file (R6.68.67)
        ADMIT_SAY( "gpu: %s, using CPU\n", m->n_expert_used < 1
                ? "this MoE geometry is outside the Metal router limit" : why);
        return false;
    }
    // LatentMoE (Nemotron 3.5 Super and Bolt): the experts run at the latent width between ffn_latent_down and
    // ffn_latent_up (enc_moe_ffn_batch); per-layer expert widths and counts each run at the layer's own
    for (int l = 0; l < metal_nl(m); l++) {
        const layer_t *ly = &m->layers[l];
        if (ly->is_moe && ly->ffn_latent_down &&
            (!metal_tensor_type_ok(ly->ffn_latent_down, false) || !metal_tensor_type_ok(ly->ffn_latent_up, false)))
            return false;
    }
    // The device handles softmax and sigmoid with optional selection bias,
    // renormalization and weight scaling. It cannot restrict top-k to groups.
    if (!(m->expert_gating == EXPERT_GATE_SOFTMAX || m->expert_gating == EXPERT_GATE_SIGMOID) ||
        m->n_expert_groups > 1) {
        ADMIT_SAY( "gpu: this model's MoE router has no Metal kernel — using CPU\n");
        return false;
    }
    // The shared expert runs as the CPU's shexp_add does (enc_shexp): a gated
    // dense FFN at its own width, scaled by sigmoid of its scalar router when
    // there is one (Qwen2-MoE, Qwen3.5-MoE) and unscaled when there is none.
    // nemotron_h_moe's gate-less squared-ReLU shared expert runs as its own chain (up, k_relu2, down), the CPU's
    // shexp_project; a gate-less shared expert of any other activation has none.
    for (int l = 0; l < metal_nl(m); l++) {
        const layer_t *ly = &m->layers[l];
        if (ly->w_up_shexp && !ly->w_gate_shexp && !m->ffn_relu2) {
            ADMIT_SAY( "gpu: a gate-less shared expert has no Metal path yet — using CPU\n");
            return false;
        }
    }
    if (m->ffn_act != ACT_SILU &&
        !(m->gptoss && m->ffn_act == ACT_SWIGLU_OAI) &&
        !(m->moe_gemma && m->ffn_act == ACT_GELU)) {
        ADMIT_SAY( "gpu: this MoE activation has no Metal kernel yet — using CPU\n");
        return false;
    }
    for (int l = 0; l < metal_nl(m); l++) {
        const layer_t *ly = &m->layers[l];
        if (!ly->is_moe) continue;
        if (ly->moe_split) {
            ADMIT_SAY( "gpu: split expert layout is not on the metal backend yet — using CPU\n");
            return false;
        }
        if (ly->moe_gemma) {
            if (!ly->ffn_gate_inp || !ly->ffn_gate_up_exps ||
                !ly->ffn_down_exps || !ly->w_gate || !ly->w_up || !ly->w_down) {
                ADMIT_SAY( "gpu: unsupported Gemma MoE tensor layout for Metal — using CPU\n");
                return false;
            }
            if (!metal_tensor_type_ok(ly->ffn_gate_inp, false) ||
                !metal_tensor_type_ok(ly->ffn_gate_up_exps, true) ||
                !metal_tensor_type_ok(ly->ffn_down_exps, true)) {
                return false;
            }
        } else {
            // nemotron_h_moe's experts are gate-less (relu(up)^2, the CPU's moe_expert_act_row)
            if (!ly->ffn_gate_inp || (!ly->ffn_gate_exps && !m->ffn_relu2) ||
                !ly->ffn_up_exps || !ly->ffn_down_exps) {
                ADMIT_SAY( "gpu: unsupported MoE tensor layout for Metal — using CPU\n");
                return false;
            }
            if (!metal_tensor_type_ok(ly->ffn_gate_inp, false) ||
                !metal_tensor_type_ok(ly->ffn_gate_exps, true) ||
                !metal_tensor_type_ok(ly->ffn_up_exps, true) ||
                !metal_tensor_type_ok(ly->ffn_down_exps, true)) {
                return false;
            }
        }
    }
    return true;
}

static id<MTLComputePipelineState> mk_pipeline(id<MTLDevice> dev,
                                               id<MTLLibrary> lib,
                                               NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    NSError *err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    [fn release];
    if (!p) fprintf(stderr, "gpu: pipeline %s failed: %s\n",
                    name.UTF8String, err.localizedDescription.UTF8String);
    // Threadgroup memory is the occupancy currency: an Apple GPU core has
    // 32 KB of it, so a kernel asking 14 KB gets 2 resident threadgroups and
    // one asking 8 KB gets 4. That ratio is invisible from throughput alone,
    // and a tile-shape sweep that cannot see it is guessing.
    if (p && metal_env_on("RUNNER_METAL_STATS"))
        fprintf(stderr, "metal-pipeline %-16s tgmem=%5lu B  max_threads=%lu\n",
                name.UTF8String,
                (unsigned long)p.staticThreadgroupMemoryLength,
                (unsigned long)p.maxTotalThreadsPerThreadgroup);
    return p;
}

// ------------------------------------------------ twin admission (R6.160)
// Four identity-class kernels are rewrites ("twins") of a one-column or
// one-row kernel and serve only where they give that kernel's bits on this
// device: k_mvfc_q4_K (of k_mvf_q4_K), k_mvc_q8_0 and k_mvc_q6_K (of k_mv_q8_0
// and k_mv_q6_K), k_mv2_q6_K (of k_mv_q6_K). Each is admitted twice: by a
// synthetic probe when the pipelines are made (random blocks plus the boundary
// rows below, every column slot, bias on and off), and by a probe at every
// shape the loaded model will send it, over every row of a real tensor of that
// shape (metal_twin_shape_probe, after the weights are placed). The synthetic
// probe alone stopped at 37 rows, so a twin wrong past row 37 was admitted and
// served (R6.160). A refusal is one stderr line naming the twin and the shape;
// the one-column kernel then serves, with the same bits, so no route field
// moves. gpu_twin_refusals() is the count a gate asserts zero on.
enum { TW_MVFC_Q4K, TW_MVC_Q8_0, TW_MVC_Q6K, TW_MV2_Q6K, TW_N };
static const char *const tw_name[TW_N] = { "k_mvfc_q4_K", "k_mvc_q8_0", "k_mvc_q6_K", "k_mv2_q6_K" };
static const char *const tw_base[TW_N] = { "k_mvf_q4_K", "k_mv_q8_0", "k_mv_q6_K", "k_mv_q6_K" };
static _Atomic int g_twin_refusals;
int gpu_twin_refusals(void) { return g_twin_refusals; }

static void metal_twin_refused(int tw, int n_in, int n_out, const char *where) {
    g_twin_refusals++;
    fprintf(stderr, "gpu: %s is not bit-identical to %s on this device at %d x %d (%s); "
            "%s serves instead, with the same bits\n",
            tw_name[tw], tw_base[tw], n_in, n_out, where, tw_base[tw]);
}

// The synthetic probe's verdict line: a differing bit, or a probe that could
// not run (said as such); either refuses the twin and counts.
static void metal_twin_not_admitted(int tw, int n_in, int n_out, const char *norun) {
    if (!norun) { metal_twin_refused(tw, n_in, n_out, "the load's synthetic probe"); return; }
    g_twin_refusals++;
    fprintf(stderr, "gpu: %s could not be probed at %d x %d (the load's synthetic probe: %s); "
            "it is refused, and %s serves instead\n", tw_name[tw], n_in, n_out, norun, tw_base[tw]);
}

// Where a block's fp16 scales sit, by type: Q8_0 d; Q6_K d; Q4_K d and dmin.
// Returns how many (0: not a twin's type); *bsz is the block's bytes, *bel its
// elements.
static int metal_twin_block(int type, int *bsz, int *bel, int dpos[2]) {
    if (type == T_Q8_0) { *bsz = 34;  *bel = 32;  dpos[0] = 0;   return 1; }
    if (type == T_Q6_K) { *bsz = 210; *bel = 256; dpos[0] = 208; return 1; }
    if (type == T_Q4_K) { *bsz = 144; *bel = 256; dpos[0] = 0; dpos[1] = 2; return 2; }
    return 0;
}

// Deterministic boundary rows over the random ones (AGENTS.md: random inputs
// are not equivalence): rows 0 to 5 of a synthetic probe take, block by
// block, the lowest codes and zero scales under the largest finite fp16
// scale; every byte 0xFF (top codes, top 6-bit scales and mins) under the
// largest and under the smallest subnormal scale; the all-zero block; every
// byte 0x80 (int8's most negative code) under the largest scale; every byte
// 0x7F under the smallest normal scale.
static void metal_twin_boundary_rows(uint8_t *wh, int type, int bsz, size_t rb, int n_out) {
    static const struct { uint8_t fill; uint16_t d; } br[] = {
        { 0x00, 0x7BFF }, { 0xFF, 0x7BFF }, { 0xFF, 0x0001 },
        { 0x00, 0x0000 }, { 0x80, 0x7BFF }, { 0x7F, 0x0400 },
    };
    int bsz_t, bel, dpos[2], nd = metal_twin_block(type, &bsz_t, &bel, dpos);
    (void)bsz_t;
    for (int row = 0; row < (int)(sizeof br / sizeof *br) && row < n_out; row++)
        for (size_t blk = 0; blk < rb / (size_t)bsz; blk++) {
            uint8_t *b = wh + (size_t)row * rb + blk * (size_t)bsz;
            memset(b, br[row].fill, (size_t)bsz);
            for (int k = 0; k < nd; k++) {
                b[dpos[k]] = (uint8_t)(br[row].d & 0xFF);
                b[dpos[k] + 1] = (uint8_t)(br[row].d >> 8);
            }
        }
}

// Two different quiet-NaN payloads, so a row neither kernel writes still
// differs between the two outputs.
static void metal_twin_sentinel(id<MTLBuffer> y, size_t n, uint32_t pat) {
    uint32_t *p = (uint32_t *)y.contents;
    for (size_t i = 0; i < n; i++) p[i] = pat;
}

// The two-row Q6_K decode matvec (k_mv2_q6_K) is admitted only when it is
// bit-identical to k_mv_q6_K on this device: the same weights and
// activations through both, at a width where every lane takes one
// half-superblock and at one where lanes take several, with odd row counts
// so the second row of the last simdgroup is past the end. Pseudo-random
// quants, scales and activations plus the boundary rows; any differing bit
// refuses it.
static bool metal_mv2_self_test_run(id<MTLDevice> dev, id<MTLComputePipelineState> p1,
                                    id<MTLComputePipelineState> p2) {
    if (!p1 || !p2) return false;
    static const int shp[][2] = { { 2048, 37 }, { 8192, 21 } };
    bool ok = true;
    int fail_in = 0, fail_out = 0;
    const char *norun = NULL;   // why the probe could not run, if it could not
    id<MTLCommandQueue> q = [dev newCommandQueue];
    for (size_t si = 0; ok && si < sizeof shp / sizeof *shp; si++) {
        int n_in = shp[si][0], n_out = shp[si][1];
        fail_in = n_in; fail_out = n_out;
        size_t rb = (size_t)n_in / 256 * 210, wbytes = rb * n_out;
        uint8_t *wh = malloc(wbytes);
        float *xh = malloc(sizeof(float) * n_in);
        if (!wh || !xh) { free(wh); free(xh); ok = false; norun = "a probe buffer could not be allocated"; break; }
        uint32_t r = 2463534242u;
        for (size_t i = 0; i < wbytes; i++) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; wh[i] = (uint8_t)r; }
        for (size_t blk = 0; blk < wbytes / 210; blk++) {   // finite fp16 d, as a real block has
            wh[blk * 210 + 208] = (uint8_t)(blk * 37); wh[blk * 210 + 209] = 0x1c + (uint8_t)(blk % 8);
        }
        metal_twin_boundary_rows(wh, T_Q6_K, 210, rb, n_out);
        for (int i = 0; i < n_in; i++) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; xh[i] = (float)(int)(r % 2001 - 1000) / 997.0f; }
        id<MTLBuffer> wbuf = [dev newBufferWithBytes:wh length:wbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> xb = [dev newBufferWithBytes:xh length:sizeof(float) * n_in options:MTLResourceStorageModeShared];
        id<MTLBuffer> y1 = [dev newBufferWithLength:sizeof(float) * n_out options:MTLResourceStorageModeShared];
        id<MTLBuffer> y2 = [dev newBufferWithLength:sizeof(float) * n_out options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:sizeof(float) * n_out options:MTLResourceStorageModeShared];
        free(wh); free(xh);
        if (!wbuf || !xb || !y1 || !y2 || !bb) { ok = false; norun = "a probe buffer could not be allocated"; }
        if (ok) {
            metal_twin_sentinel(y1, (size_t)n_out, 0x7fc00001u);
            metal_twin_sentinel(y2, (size_t)n_out, 0x7fc00002u);
            mv_args a = { n_in, n_out, 0, 0, 1, n_in, n_out, 1 };
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int k = 0; k < 2; k++) {
                [e setComputePipelineState:k ? p2 : p1];
                [e setBuffer:wbuf offset:0 atIndex:0]; [e setBuffer:xb offset:0 atIndex:1];
                [e setBuffer:k ? y2 : y1 offset:0 atIndex:2]; [e setBytes:&a length:sizeof a atIndex:3];
                [e setBuffer:bb offset:0 atIndex:4];
                int rows = k ? 8 : 4;   // rows a 128-thread threadgroup covers
                [e dispatchThreadgroups:MTLSizeMake((n_out + rows - 1) / rows, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) norun = "the probe's command buffer did not complete";
            ok = !norun && memcmp(y1.contents, y2.contents, sizeof(float) * n_out) == 0;
        }
        [wbuf release]; [xb release]; [y1 release]; [y2 release]; [bb release];
    }
    [q release];
    if (!ok) metal_twin_not_admitted(TW_MV2_Q6K, fail_in, fail_out, norun);
    return ok;
}

// A column-inner matvec twin (R3.24 (a)) against its one-column kernel: the
// twin over five columns must give each column the bits the one-column kernel
// gives it alone, on random blocks with finite fp16 scales, at two shapes, or
// it is not admitted (the compiler may contract a rewritten loop differently,
// as k_mv2_q6_K found). `rows` is the output rows a simdgroup computes, the
// same for both kernels.
static bool metal_mvc_self_test_run(id<MTLDevice> dev, id<MTLComputePipelineState> p1,
                                    id<MTLComputePipelineState> pc, int type, int rows, int tw) {
    if (!p1 || !pc) return false;
    int bsz, bel, dpos[2], nd = metal_twin_block(type, &bsz, &bel, dpos);
    if (!nd) return false;
    // 13 columns: one full tile of 8 and a partial one of 5, so every column
    // slot of the twin's tile is compared on this device, and each shape
    // once without a bias and once with one (R6.68.87 sends every MoE prompt
    // batch's router and shared-branch matvecs through these twins; five
    // columns and no bias left slots 5 to 7 and the bias add unproven)
    enum { NC = 13 };
    static const int shp[][2] = { { 2048, 37 }, { 4096, 21 } };
    bool ok = true;
    int fail_in = 0, fail_out = 0;
    const char *norun = NULL;   // why the probe could not run, if it could not
    id<MTLCommandQueue> q = [dev newCommandQueue];
    for (size_t sj = 0; ok && sj < 2 * (sizeof shp / sizeof *shp); sj++) {
        size_t si = sj / 2;
        int has_bias = (int)(sj & 1);
        int n_in = shp[si][0], n_out = shp[si][1];
        size_t rb = (size_t)n_in / bel * bsz, wbytes = rb * n_out;
        uint8_t *wh = malloc(wbytes);
        float *xh = malloc(sizeof(float) * n_in * NC);
        if (!wh || !xh) { free(wh); free(xh); ok = false; norun = "a probe buffer could not be allocated"; break; }
        uint32_t r = 2463534242u + (uint32_t)type;
        for (size_t i = 0; i < wbytes; i++) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; wh[i] = (uint8_t)r; }
        for (size_t blk = 0; blk < wbytes / bsz; blk++)   // finite fp16 scales, as a real block has
            for (int k = 0; k < nd; k++) {
                wh[blk * bsz + dpos[k]] = (uint8_t)(blk * 37 + k);
                wh[blk * bsz + dpos[k] + 1] = 0x1c + (uint8_t)((blk + k) % 8);
            }
        metal_twin_boundary_rows(wh, type, bsz, rb, n_out);
        for (int i = 0; i < n_in * NC; i++) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; xh[i] = (float)(int)(r % 2001 - 1000) / 997.0f; }
        for (int i = 0; i < n_in; i++) {   // boundary columns: all ones, and +-1000 alternating
            xh[i] = 1.0f;
            xh[n_in + i] = (i & 1) ? -1000.0f : 1000.0f;
        }
        fail_in = n_in; fail_out = n_out;
        id<MTLBuffer> wbuf = [dev newBufferWithBytes:wh length:wbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> xb = [dev newBufferWithBytes:xh length:sizeof(float) * n_in * NC options:MTLResourceStorageModeShared];
        id<MTLBuffer> y1 = [dev newBufferWithLength:sizeof(float) * n_out * NC options:MTLResourceStorageModeShared];
        id<MTLBuffer> y2 = [dev newBufferWithLength:sizeof(float) * n_out * NC options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:sizeof(float) * n_out options:MTLResourceStorageModeShared];
        free(wh); free(xh);
        if (!wbuf || !xb || !y1 || !y2 || !bb) { ok = false; norun = "a probe buffer could not be allocated"; }
        if (ok) {
            float *bh = bb.contents;
            for (int i = 0; i < n_out; i++) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; bh[i] = (float)(int)(r % 2001 - 1000) / 499.0f; }
            metal_twin_sentinel(y1, (size_t)n_out * NC, 0x7fc00001u);
            metal_twin_sentinel(y2, (size_t)n_out * NC, 0x7fc00002u);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            int tg_rows = 4 * rows;
            for (int c = 0; c < NC; c++) {   // the one-column kernel, a column at a time
                mv_args a = { n_in, n_out, 0, has_bias, 1, n_in, n_out, 1 };
                [e setComputePipelineState:p1];
                [e setBuffer:wbuf offset:0 atIndex:0];
                [e setBuffer:xb offset:sizeof(float) * (size_t)n_in * c atIndex:1];
                [e setBuffer:y1 offset:sizeof(float) * (size_t)n_out * c atIndex:2];
                [e setBytes:&a length:sizeof a atIndex:3];
                [e setBuffer:bb offset:0 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((n_out + tg_rows - 1) / tg_rows, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            mv_args a = { n_in, n_out, 0, has_bias, NC, n_in, n_out, 8 };
            [e setComputePipelineState:pc];
            [e setBuffer:wbuf offset:0 atIndex:0]; [e setBuffer:xb offset:0 atIndex:1];
            [e setBuffer:y2 offset:0 atIndex:2]; [e setBytes:&a length:sizeof a atIndex:3];
            [e setBuffer:bb offset:0 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((n_out + tg_rows - 1) / tg_rows, (NC + 7) / 8, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) norun = "the probe's command buffer did not complete";
            ok = !norun && memcmp(y1.contents, y2.contents, sizeof(float) * n_out * NC) == 0;
        }
        [wbuf release]; [xb release]; [y1 release]; [y2 release]; [bb release];
    }
    [q release];
    if (!ok) metal_twin_not_admitted(tw, fail_in, fail_out, norun);
    return ok;
}

// The synthetic verdicts, once per process: the device and the compiled
// shader are the process's, so a second load (a server's next slot) would only
// repeat the probe and its stderr line.
static pthread_mutex_t g_tws_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_tws[TW_N];   // 0 not run, 1 admitted, 2 refused

static bool metal_mv2_self_test(id<MTLDevice> dev, id<MTLComputePipelineState> p1,
                                id<MTLComputePipelineState> p2) {
    if (!p1 || !p2) return false;
    pthread_mutex_lock(&g_tws_mu);
    if (!g_tws[TW_MV2_Q6K]) g_tws[TW_MV2_Q6K] = metal_mv2_self_test_run(dev, p1, p2) ? 1 : 2;
    bool ok = g_tws[TW_MV2_Q6K] == 1;
    pthread_mutex_unlock(&g_tws_mu);
    return ok;
}

static bool metal_mvc_self_test(id<MTLDevice> dev, id<MTLComputePipelineState> p1,
                                id<MTLComputePipelineState> pc, int type, int rows, int tw) {
    if (!p1 || !pc) return false;
    pthread_mutex_lock(&g_tws_mu);
    if (!g_tws[tw]) g_tws[tw] = metal_mvc_self_test_run(dev, p1, pc, type, rows, tw) ? 1 : 2;
    bool ok = g_tws[tw] == 1;
    pthread_mutex_unlock(&g_tws_mu);
    return ok;
}

// RUNNER_METAL_MV2=0 keeps every decode matvec on its one-row identity kernel
// (the A/B against k_mv2_q6_K). Read once: the per-matvec dispatch path.
static bool metal_mv2_on(void) {
    static _Atomic int v = -1;
    if (v < 0) {
        const char *e = getenv("RUNNER_METAL_MV2");
        v = !(e && *e && (strcmp(e, "0") == 0 || strcmp(e, "off") == 0));
    }
    return v > 0;
}

static id<MTLBuffer> f32_buf(id<MTLDevice> dev, const float *src, size_t n) {
    if (!src) return nil;
    return [dev newBufferWithBytes:src length:n * sizeof(float)
                           options:MTLResourceStorageModeShared];
}

// stablelm's norms on the device: one buffer [w | b], n each (k_layernorm); a missing w is ones, a missing b zeros
static id<MTLBuffer> norm_pair_buf(id<MTLDevice> dev, const float *w, const float *b, size_t n) {
    if (n > SIZE_MAX / (2 * sizeof(float))) return nil;
    float *tmp = malloc(2 * n * sizeof(float));
    if (!tmp) return nil;
    for (size_t i = 0; i < n; i++) {
        tmp[i] = w ? w[i] : 1.0f;
        tmp[n + i] = b ? b[i] : 0.0f;
    }
    id<MTLBuffer> buf = [dev newBufferWithBytes:tmp length:2 * n * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    free(tmp);
    return buf;
}

static id<MTLBuffer> f32_buf_ones(id<MTLDevice> dev, const float *src, size_t n) {
    if (src) return f32_buf(dev, src, n);
    if (n > SIZE_MAX / sizeof(float)) return nil;
    float *tmp = malloc(n * sizeof(float));
    if (!tmp) return nil;
    for (size_t i = 0; i < n; i++) tmp[i] = 1.0f;
    id<MTLBuffer> b = [dev newBufferWithBytes:tmp length:n * sizeof(float)
                                      options:MTLResourceStorageModeShared];
    free(tmp);
    return b;
}

// One per-layer constant onto the device, checked where it is made, so a
// table cannot be uploaded and left out of a check kept beside it (R6.68.86:
// the E-series post-norm was, and a failed allocation reached the first
// forward as a nil buffer). `name` is the table's, for the failure injection.
typedef enum {
    LC_IF_PRESENT,   // nil where the model has none
    LC_REQUIRED,     // the layer cannot run without it
    LC_OR_ONES,      // ones where the file has none
} layer_const_need;
static bool layer_const(id<MTLDevice> dev, id<MTLBuffer> *dst, const char *name,
                        const float *src, size_t n, layer_const_need need) {
    *dst = nil;
    if (!src && need == LC_IF_PRESENT) return true;
    if (metal_const_injected(name)) return false;
    *dst = need == LC_OR_ONES ? f32_buf_ones(dev, src, n) : f32_buf(dev, src, n);
    return metal_buffer_ok(*dst);
}


// Static half of the attention-front admission (nil = not front-capable),
// shared with the deferred-add decision. Served: qk-norm; not: v_rmsnorm, gated
// attention; n_embd <= 7936 for the staged row. MoE only, as measured: it wins
// back dispatch latency and starves a dense matvec-bound model
// (docs/metal-tuning-evidence.md). RUNNER_METAL_FRONT=all (test-only) lifts it.
static bool metal_front_all(void) {
    const char *v = getenv("RUNNER_METAL_FRONT");
    return v && (!strcmp(v, "all") || !strcmp(v, "1"));
}

static bool metal_front_off(void) {
    const char *v = getenv("RUNNER_METAL_FRONT");
    return v && (!strcmp(v, "0") || !strcmp(v, "off"));
}

static id<MTLComputePipelineState> metal_front_pipe(gpu_t *g, model_t *m,
                                                    int l) {
    if (l >= m->n_layer || metal_front_off()) return nil;
    layer_t *ly = &m->layers[l];
    if (m->kv_q8 || m->kv_fp4 || m->kv_split || model_kv_owner(m, l) != l || !model_layer_ropes(m, l) ||
        m->v_rmsnorm || (m->attn_out_gate && ly->wq_gate) || m->qwen35 || m->norm_groups > 1 || m->norm_layernorm ||
        !g->attn_norm[l] || m->qk_norm_full ||
        !ly->wq || !ly->wk || !ly->wv ||
        (m->n_expert <= 0 && !metal_front_all()) || m->n_embd > 7936)
        return nil;
    int tq = ly->wq->type, tk = ly->wk->type, tv = ly->wv->type;
    if (tq == T_Q8_0 && tk == T_Q8_0 && tv == T_Q8_0 && m->n_embd % 32 == 0)
        return g->p_attn_front_q8;
    if (tq == T_Q4_0 && tk == T_Q4_0 && tv == T_Q4_0 && m->n_embd % 32 == 0)
        return g->p_attn_front_q40;
    if (m->n_embd % 256) return nil;
    if (tq == T_Q4_K && tk == T_Q4_K && tv == T_Q4_K)
        return g->p_attn_front_q4k;
    if (tq == T_Q6_K && tk == T_Q6_K && tv == T_Q6_K)
        return g->p_attn_front_q6k;
    if (tq == T_Q4_K && tk == T_Q4_K && tv == T_Q6_K)
        return g->p_attn_front_q4k6;
    return nil;
}

static bool metal_front_capable(gpu_t *g, model_t *m, int l) {
    return metal_front_pipe(g, m, l) != nil;
}

static float *gpu_forward_native_batch(model_t *m, const int32_t *tokens,
                                       int n, int pos);

// Tiled prefill GEMM (k_mm_*): simdgroup matrix units instead of one output
// element per simdgroup. Not bit-identical to the matvec path by construction
// — the weight is dequantized before the multiply and the sum is reassociated
// into 8-element matrix steps — so it answers to tests/test_tc_tol.c, the same
// tolerance gate the CUDA tensor-core prefill answers to, through this hook.
// -1 restores the env default (RUNNER_METAL_MM), 0 pins the matvec path on,
// 1 forces the tiled path wherever a kernel exists for the weight type.
enum { MM_ENV_UNSET = -2 };
// Atomic, these states and the dispatch counters below: every slot reads and
// counts, and a test hook may set a state meanwhile.
static _Atomic int g_mm_state = MM_ENV_UNSET;
static _Atomic unsigned long g_tc_dispatches = 0;

void gpu_tc_force(int on) {
    g_mm_state = on < 0 ? MM_ENV_UNSET : (on != 0);
}

unsigned long gpu_tc2_dispatches(void) { return 0; }   // CUDA's pipelined TC2 kernels
unsigned long gpu_i8_dispatches(void) { return 0; }    // CUDA's int8 route
unsigned long gpu_tc2_reused(void) { return 0; }
unsigned long gpu_tc2_80_dispatches(void) { return 0; }
unsigned long gpu_moe_twin_tiles(void) { return 0; }   // CUDA's by-expert MoE prefill
void gpu_moe_twin_force(int on) { (void)on; }
unsigned long gpu_tc2_wide_dispatches(void) { return 0; }   // CUDA's 128-column TC2 tile
void gpu_tc2_wide_force(int on) { (void)on; }
int gpu_prompt_window(const model_t *m) { (void)m; return 0; }   // CUDA's prompt window
void gpu_route_pin(int mask) { (void)mask; }             // CUDA's arithmetic routes
bool gpu_test_mv(model_t *m, gguf_tensor *w, const float *x, float *y,   // CUDA's test hook (R6.62)
                 int n_in, int n_out, int tn) {
    (void)m; (void)w; (void)x; (void)y; (void)n_in; (void)n_out; (void)tn;
    return false;
}
bool gpu_test_moe_q4_0(model_t *m, int layer, int proj, int expert, int route, int prefill,
                       const float *x, int cols, float *y) {   // CUDA's test hook (R3.81)
    (void)m; (void)layer; (void)proj; (void)expert; (void)route; (void)prefill;
    (void)x; (void)cols; (void)y;
    return false;
}
unsigned long gpu_moe_limb_tiles(void) { return 0; }
bool gpu_moe_limb_has_tile(const model_t *m) { (void)m; return false; }
int gpu_route_active(const model_t *m) { (void)m; return 0; }
void gpu_recur_seq_force(int on) { (void)on; }          // CUDA's whole-tile recurrent kernels
unsigned long gpu_recur_seq_dispatches(void) { return 0; }
unsigned long gpu_exact_verify_tiles(void) { return 0; }  // CUDA's exact verify rows
unsigned long gpu_tc_dispatches(void) { return g_tc_dispatches; }
// per weight type, both tiled branches (tensor and mm) counted together
enum { MM_TYPE_N = 64 };
static _Atomic unsigned long g_tc_dispatches_type[MM_TYPE_N];
unsigned long gpu_tc_dispatches_type(int type) {
    return type >= 0 && type < MM_TYPE_N ? g_tc_dispatches_type[type] : 0;
}
// a CUDA notion: Metal's routes name their own GEMMs in its backend_detail
bool gpu_tc_takes(const model_t *m, int type) { (void)m; (void)type; return false; }
bool gpu_prefill_twin16(const model_t *m, int type) { (void)m; (void)type; return false; }
int gpu_prefill_route(const model_t *m, int type, int batch, bool scaled) {
    (void)m; (void)type; (void)batch; (void)scaled; return GPU_PREFILL_NONE;
}
int gpu_prefill_route_shape(const model_t *m, int type, int n_in, int n_out, int batch, bool scaled) {
    (void)m; (void)type; (void)n_in; (void)n_out; (void)batch; (void)scaled; return GPU_PREFILL_NONE;
}
static void count_tc_dispatch(int type) {
    g_tc_dispatches++;
    if (type >= 0 && type < MM_TYPE_N) g_tc_dispatches_type[type]++;
}

// The tiled-GEMM pipelines by weight type: the table the pipelines are
// created from and the one gpu_tc_type_has_kernel() answers from, so the
// tolerance gate's "TC-capable" cannot drift from what exists.
static const struct { int type; const char *name; } MV_KERNELS[] = {
    { T_F32, "k_mv_f32" },
    { T_F16, "k_mv_f16" },
    { T_Q8_0, "k_mv_q8_0" },
    { T_Q4_0, "k_mv_q4_0" },
    { T_Q4_1, "k_mv_q4_1" },
    { T_Q5_0, "k_mv_q5_0" },
    { T_Q5_1, "k_mv_q5_1" },
    { T_Q2_K, "k_mv_q2_K" },
    { T_Q3_K, "k_mv_q3_K" },
    { T_BF16, "k_mv_bf16" },
    { T_IQ4_NL, "k_mv_iq4_nl" },
    { T_IQ4_XS, "k_mv_iq4_xs" },
    { T_Q4_K, "k_mv_q4_K" },
    { T_Q5_K, "k_mv_q5_K" },
    { T_Q6_K, "k_mv_q6_K" },
    { T_MXFP4, "k_mv_mxfp4" },
    { T_NVFP4, "k_mv_nvfp4" },   // no GEMM: a prefill batch takes the multi-column matvec
    { T_IQ1_S, "k_mv_iq1_s" },
    { T_IQ1_M, "k_mv_iq1_m" },
    { T_IQ2_XXS, "k_mv_iq2_xxs" },
    { T_IQ2_XS, "k_mv_iq2_xs" },
    { T_IQ2_S, "k_mv_iq2_s" },
    { T_IQ3_XXS, "k_mv_iq3_xxs" },
    { T_IQ3_S, "k_mv_iq3_s" },
};

static const struct { int type; const char *name; } MM_KERNELS[] = {
    { T_F32,    "k_mm_f32" },    { T_F16,    "k_mm_f16" },
    { T_Q8_0,   "k_mm_q8_0" },   { T_Q4_0,   "k_mm_q4_0" },
    { T_Q2_K,   "k_mm_q2_K" },   { T_Q3_K,   "k_mm_q3_K" },
    { T_BF16,   "k_mm_bf16" },   { T_IQ4_NL, "k_mm_iq4_nl" },
    { T_IQ4_XS, "k_mm_iq4_xs" }, { T_Q4_K,   "k_mm_q4_K" },
    { T_Q6_K,   "k_mm_q6_K" },   { T_MXFP4,  "k_mm_mxfp4" },
    { T_IQ1_S,  "k_mm_iq1_s" },  { T_IQ1_M,  "k_mm_iq1_m" },
    { T_IQ2_XXS, "k_mm_iq2_xxs" }, { T_IQ2_XS, "k_mm_iq2_xs" },
    { T_IQ2_S,  "k_mm_iq2_s" },  { T_IQ3_XXS, "k_mm_iq3_xxs" },
    { T_IQ3_S,  "k_mm_iq3_s" },
    { T_Q5_K,   "k_mm_q5_K" },   { T_Q4_1,   "k_mm_q4_1" },
    { T_Q5_0,   "k_mm_q5_0" },   { T_Q5_1,   "k_mm_q5_1" },
};
bool gpu_tc_type_has_kernel(int type) {
    for (size_t i = 0; i < sizeof MM_KERNELS / sizeof *MM_KERNELS; i++)
        if (MM_KERNELS[i].type == type) return true;
    return false;
}

static bool metal_mm_on(void) {
    int st = g_mm_state;   // one read
    if (st == MM_ENV_UNSET) {
        const char *e = getenv("RUNNER_METAL_MM");
        int v = !e || !*e ? -1                           // promoted default
              : strcmp(e, "0") && strcmp(e, "off");
        // only from unread: a value gpu_tc_force set meanwhile stands
        st = atomic_compare_exchange_strong(&g_mm_state, &(int){ MM_ENV_UNSET }, v) ? v : g_mm_state;
    }
    if (st >= 0) return st != 0;
    return true;   // promoted: every type with a k_mm_* kernel, prefill only
}

// Fast decode matvec (k_mvf_*): the reassociating twin of the identity matvec,
// n_col == 1 only (kernels.metal; gated by tests/test_mv_tol.c). Default Q4_K
// only, promoted on its fidelity rows; RUNNER_METAL_MV=0 restores identity (every
// byte comparison sets it), =1 takes every fast kernel. gpu_mv_force: 0, 1, -1.
enum { MV_ENV_UNSET = -2, MV_OFF = 0, MV_ALL = 1, MV_Q4_K = 2 };
static _Atomic int g_mv_state = MV_ENV_UNSET;

void gpu_mv_force(int on) {
    g_mv_state = on < 0 ? MV_ENV_UNSET : on ? MV_ALL : MV_OFF;
}

// Cooperative KV score read (k_attn_coop / k_attn_chunk_coop): a simd_sum over
// 32 lane partials, so it is off the identity route and answers to
// tests/test_attn_tol.c. On by default; RUNNER_METAL_ATTN_COOP=0 pins the
// byte-identical kernel, as RUNNER_METAL_MM=0 does for prefill.
enum { COOP_ENV_UNSET = -2 };
static _Atomic int g_coop_state = COOP_ENV_UNSET;
static _Atomic unsigned long g_coop_dispatches = 0;

void gpu_attn_coop_force(int on) {
    g_coop_state = on < 0 ? COOP_ENV_UNSET : (on != 0);
}
unsigned long gpu_attn_tiled_dispatches(void) { return 0; }   // CUDA's tiled prefill attention
unsigned long gpu_attn_tc_dispatches(void) { return 0; }      // CUDA's tensor-core attention
unsigned long gpu_attn_dec_gqa_dispatches(void) { return 0; } // CUDA's grouped decode attention
unsigned long gpu_attn_dec_mla_dispatches(void) { return 0; } // CUDA's absorbed MLA decode attention
unsigned long gpu_attn_tcw_mla_dispatches(void) { return 0; } // CUDA's absorbed MLA tensor-core prefill attention
unsigned long gpu_kv_gather_tokens(void) { return 0; }        // CUDA's KV copy-back
unsigned long gpu_attn_coop_dispatches(void) { return g_coop_dispatches; }

// Decode attention under grouped-query attention serves every query head of
// a KV head from one threadgroup, so the group's K and V rows are fetched
// once (k_attn_chunk_gqa). The same bytes as k_attn_chunk_coop;
// RUNNER_METAL_ATTN_GQA=0 pins that kernel.
static _Atomic unsigned long g_gqa_dispatches;
unsigned long gpu_attn_gqa_dispatches(void) { return g_gqa_dispatches; }

// Dispatches per named kernel (R6.149). A route count says a route ran, not
// which kernel: the grouped-head kernel ran under the cooperative count, so
// the 16-bit arm of the attention gate never ran the kernels it named and
// still read a nonzero count. These are counted from the pipeline actually
// set at the decode matvec and decode attention sites, so a tolerance arm can
// assert that the kernel it names is the one that ran.
enum { KD_MVF_Q4_0, KD_MVF_Q8_0, KD_MVF_Q4_K, KD_MVFC_Q4_K, KD_MVG_Q4_K, KD_MVG_Q6_K,
       KD_ATTN, KD_ATTN_COOP, KD_ATTN_TILE, KD_ATTN_CHUNK, KD_ATTN_CHUNK_COOP,
       KD_ATTN_CHUNK_GQA, KD_N };
static const char *const kd_name[KD_N] = {
    "k_mvf_q4_0", "k_mvf_q8_0", "k_mvf_q4_K", "k_mvfc_q4_K", "k_mvg_q4_K", "k_mvg_q6_K",
    "k_attn", "k_attn_coop", "k_attn_tile", "k_attn_chunk", "k_attn_chunk_coop",
    "k_attn_chunk_gqa",
};
static _Atomic unsigned long g_kd[KD_N];
static void kd_count(const gpu_t *g, id<MTLComputePipelineState> p) {
    if (!p) return;
    const id<MTLComputePipelineState> map[KD_N] = {
        g->p_mvf[T_Q4_0], g->p_mvf[T_Q8_0], g->p_mvf[T_Q4_K], g->p_mvfc_q4k,
        g->p_mvg_q4k, g->p_mvg_q6k,
        g->p_attn, g->p_attn_coop, g->p_attn_tile, g->p_attn_chunk, g->p_attn_chunk_coop,
        g->p_attn_chunk_gqa,
    };
    for (int i = 0; i < KD_N; i++)
        if (map[i] == p) { g_kd[i]++; return; }
}
unsigned long gpu_kernel_dispatches(const char *kernel) {
    for (int i = 0; kernel && i < KD_N; i++)
        if (!strcmp(kernel, kd_name[i])) return g_kd[i];
    return 0;
}
// CUDA-only route; present so its gate links and reports 'never here'.
unsigned long gpu_splitk_dispatches(void) { return 0; }
unsigned long gpu_splitk_twin_dispatches(void) { return 0; }
static _Atomic long g_nc_live;               // NemoChonk device buffers alive
static _Atomic bool g_nc_tracked;            // a handle has opened: gpu_live_buffers counts them
// -1 (nothing tracked) until a NemoChonk device handle opens; from then, the NemoChonk device buffers alive
long gpu_live_buffers(void) { return g_nc_tracked ? (long)g_nc_live : -1; }
static _Atomic long long g_nc_live_bytes;
long long gpu_nc_live_bytes(void) { return g_nc_tracked ? (long long)g_nc_live_bytes : -1; }
const char *gpu_module_failure(void) { return NULL; }
static bool metal_attn_gqa_on(void) {
    static _Atomic int v = -1;
    if (v < 0) {
        const char *e = getenv("RUNNER_METAL_ATTN_GQA");
        v = !(e && e[0] == '0');
    }
    return v;
}

// Prefill attention tiles several columns per threadgroup so they share each
// KV read (k_attn_tile). Byte-identical to k_attn; RUNNER_METAL_ATTN_TILE=0
// pins the one-column kernel for an identity investigation.
static _Atomic unsigned long g_tile_dispatches;
unsigned long gpu_attn_tile_dispatches(void) { return g_tile_dispatches; }
static bool metal_attn_tile_on(void) {
    static _Atomic int v = -1;
    if (v < 0) {
        const char *e = getenv("RUNNER_METAL_ATTN_TILE");
        v = !(e && e[0] == '0');
    }
    return v;
}

// RUNNER_METAL_ATTN_TILE_WIDE: the tile for heads 257 to 512 wide (R3.6.3.2),
// which otherwise run k_attn. Byte-identical either way, so the switch is a
// speed choice. On by default for gemma-4's E-series (gemma4 with per-layer
// embeddings: Nemotron 3.5 Bolt E4B, gemma-4-E2B/E4B), the family CUDA's
// wide kernel defaults to and the one it was measured on; 0 keeps k_attn
// for those heads, 1 takes the tile for every model with them.
static bool metal_attn_wide_on(const model_t *m) {
    static _Atomic int on = -1;   // -1 unread, 2 unset (the family default)
    if (on < 0) {
        const char *e = getenv("RUNNER_METAL_ATTN_TILE_WIDE");
        on = !e || !*e ? 2 : strcmp(e, "0") != 0;
    }
    return on == 2 ? m && m->ad && m->ad->id == ARCH_GEMMA4 && m->n_embd_ple > 0 : on == 1;
}

static void lora_dev_release(gpu_t *g) {
    for (int i = 0; i < g->lora_n; i++) {
        if (g->lora_a && g->lora_a[i]) [g->lora_a[i] release];
        if (g->lora_b && g->lora_b[i]) [g->lora_b[i] release];
    }
    free(g->lora_a);     g->lora_a = NULL;
    free(g->lora_b);     g->lora_b = NULL;
    free(g->lora_r_of);  g->lora_r_of = NULL;
    free(g->lora_scale); g->lora_scale = NULL;
    if (g->lora_t) [g->lora_t release];
    g->lora_t = nil;
    g->lora_t_cols = 0;
    g->lora_r = 0;
    g->lora_n = 0;
}

// The adapter's delta at one projection site: y += scale * B (A x), over n
// columns. A no-op, and the whole cost of the check, where this (layer, slot)
// carries no adapter, which is every site of an unadapted model.
// enc_lora_at: x and y at byte offsets (deepseek2's MLA rows share one scratch buffer)
static void enc_lora_at(gpu_t *g, id<MTLComputeCommandEncoder> e, int l, int slot,
                        id<MTLBuffer> x, NSUInteger xo, id<MTLBuffer> y, NSUInteger yo,
                        int n_in, int n_out, int n, int xs, int ys) {
    if (!g->lora_a) return;
    size_t idx = (size_t)l * LW_SLOTS + (size_t)slot;
    id<MTLBuffer> A = g->lora_a[idx], B = g->lora_b[idx];
    if (!A || !B) return;
    if (g->lora_t_cols < (size_t)n) {
        // sized for the widest batch seen; a batch is re-encoded rarely
        if (g->lora_t) [g->lora_t release];
        g->lora_t = new_f32_scratch(g->dev, (size_t)n * (size_t)g->lora_r);
        g->lora_t_cols = g->lora_t ? (size_t)n : 0;
        if (!g->lora_t) return;
    }
    struct { int n_in, n_out, r, xs, ys; float scale; } la =
        { n_in, n_out, g->lora_r_of[idx], xs, ys, g->lora_scale[idx] };
    [e setComputePipelineState:g->p_lora_a];
    [e setBuffer:A offset:0 atIndex:0];
    [e setBuffer:x offset:xo atIndex:1];
    [e setBuffer:g->lora_t offset:0 atIndex:2];
    [e setBytes:&la length:sizeof(la) atIndex:3];
    [e dispatchThreads:MTLSizeMake((NSUInteger)la.r, (NSUInteger)n, 1)
      threadsPerThreadgroup:MTLSizeMake(la.r < 32 ? (NSUInteger)la.r : 32, 1, 1)];
    [e setComputePipelineState:g->p_lora_b];
    [e setBuffer:B offset:0 atIndex:0];
    [e setBuffer:g->lora_t offset:0 atIndex:1];
    [e setBuffer:y offset:yo atIndex:2];
    [e setBytes:&la length:sizeof(la) atIndex:3];
    [e dispatchThreads:MTLSizeMake((NSUInteger)n_out, (NSUInteger)n, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

static void enc_lora(gpu_t *g, id<MTLComputeCommandEncoder> e, int l, int slot,
                     id<MTLBuffer> x, id<MTLBuffer> y, int n_in, int n_out,
                     int n, int xs, int ys) {
    enc_lora_at(g, e, l, slot, x, 0, y, 0, n_in, n_out, n, xs, ys);
}

static bool metal_attn_coop_on(void) {
    int st = g_coop_state;   // one read
    if (st == COOP_ENV_UNSET) {
        const char *e = getenv("RUNNER_METAL_ATTN_COOP");
        int v = !e || !*e ? -1                            // promoted default
              : strcmp(e, "0") && strcmp(e, "off");
        // only from unread: a value gpu_attn_coop_force set meanwhile stands
        st = atomic_compare_exchange_strong(&g_coop_state, &(int){ COOP_ENV_UNSET }, v) ? v : g_coop_state;
    }
    if (st >= 0) return st != 0;
    return true;   // promoted: decode attention, every arch that reaches it
}

static _Atomic unsigned long g_mv_dispatches = 0;
unsigned long gpu_mv_dispatches(void) { return g_mv_dispatches; }
static _Atomic unsigned long g_mv2_dispatches = 0;
unsigned long gpu_mv2_dispatches(void) { return g_mv2_dispatches; }

static int metal_mv_state(void) {
    // Cache the env read: this sits in the per-matvec dispatch path, and
    // gpu_mv_force(-1) resets to UNSET so the next call re-reads it.
    int st = g_mv_state;   // one read
    if (st == MV_ENV_UNSET) {
        const char *e = getenv("RUNNER_METAL_MV");
        int v = !e || !*e ? MV_Q4_K
              : !strcmp(e, "0") || !strcmp(e, "off") ? MV_OFF : MV_ALL;
        // only from unread: a value gpu_mv_force set meanwhile stands
        st = atomic_compare_exchange_strong(&g_mv_state, &(int){ MV_ENV_UNSET }, v) ? v : g_mv_state;
    }
    return st;
}

// whether a matvec over `type` takes the fast kernel (when the type has one):
// every type under RUNNER_METAL_MV=1; by default Q4_K on a dense model whose
// input is at least MV_Q4K_FAST_MIN wide (1536 lost; docs/metal-tuning-evidence.md).
// Type and width alone decide, so a microbatch column and a solo step match bits.
#define MV_Q4K_FAST_MIN 2048
// the route detail names the floor from the same constant (mv=fast-q4_K>=2048)
#define MV_STR_(x) #x
#define MV_STR(x) MV_STR_(x)
// The narrow-slice Q4_K kernel (k_mvg_q4_K) takes the Q4_K decode matvecs the
// fast route would (MV_Q4K_FAST_MIN up on a dense model; all under MV=1, none
// under =0), beating both others there (docs/metal-tuning-evidence.md).
// RUNNER_METAL_MVG=0 keeps k_mvf_q4_K (the A/B against what it replaced).
static bool metal_mvg_on(void) {
    static _Atomic int v = -1;
    if (v < 0) {
        const char *e = getenv("RUNNER_METAL_MVG");
        v = !(e && *e && (strcmp(e, "0") == 0 || strcmp(e, "off") == 0));
    }
    return v > 0;
}
static bool metal_mv_fast_for(const gpu_t *g, int type, int n_in);
static bool metal_q4k_mvg_for(const gpu_t *g, int n_in) {
    return metal_mvg_on() && metal_mv_fast_for(g, T_Q4_K, n_in);
}
// The narrow-slice Q6_K kernel (k_mvg_q6_K) takes Q6_K decode matvecs of a
// dense model from MV_Q6K_FAST_MIN wide (all under RUNNER_METAL_MV=1, none
// under =0); RUNNER_METAL_MVG=0 keeps k_mv2_q6_K / k_mv_q6_K. A tolerance
// route, unlike k_mv2_q6_K; the timings are in docs/metal-tuning-evidence.md.
#define MV_Q6K_FAST_MIN 1536
// R3.42: a tall Q6_K matrix (an output head: one row per token of
// the vocabulary) takes the narrow-slice kernel below MV_Q6K_FAST_MIN too. The
// 1536 floor was measured on layer matrices; LFM2.5-350M's tied head
// (65,536 x 1,024) spends 6.8 of a token's 10.4 ms on the identity matvec.
#define MV_Q6K_TALL_MIN 32768
static bool metal_q6k_mvg_for(const gpu_t *g, int n_in, int n_out) {
    int st = metal_mv_state();
    return metal_mvg_on() && (st == MV_ALL ||
           (st == MV_Q4_K && g->mv_q4k_default &&
            (n_in >= MV_Q6K_FAST_MIN || n_out >= MV_Q6K_TALL_MIN)));
}
static bool metal_mv_fast_for(const gpu_t *g, int type, int n_in) {
    int st = metal_mv_state();
    return st == MV_ALL || (st == MV_Q4_K && type == T_Q4_K && g->mv_q4k_default &&
                            n_in >= MV_Q4K_FAST_MIN);
}

void gpu_moe_eager_force(int on) { (void)on; }

bool gpu_moe_ok(void) {
    return true;    // plain fused sparse-MoE routes and experts run on Metal
}

// A block whose attention or FFN was removed (--remove-sublayer) is encoded
// without that branch: gpu_forward_many skips it per block.
// Metal maps the file; there is no device copy of the weights to share.
bool gpu_shared_weights_resident(const model_t *m) { (void)m; return false; }

bool gpu_removed_sublayers_ok(void) { return true; }
// Each instance uploads its own rope tables (metal_upload_constants), in
// shared storage, and every forward waits for its commands: between two
// forwards the table is this instance's alone to rewrite.
bool gpu_rope_sets_ok(void) { return true; }
void gpu_rope_changed(model_t *m) {
    @autoreleasepool {
    gpu_t *g = m->gpu;
    if (!g) return;
    if (g->inv_freq)
        memcpy([g->inv_freq contents], m->rope_inv_freq, sizeof(float) * (size_t)(m->rope_dim / 2));
    if (g->inv_freq_local && m->rope_inv_freq_local)
        memcpy([g->inv_freq_local contents], m->rope_inv_freq_local,
               sizeof(float) * (size_t)(m->rope_dim_local / 2));
    }
}
// the Metal microbatch rotates every column from one table: a two-set model's
// sequences decode one by one there (model.c)
bool gpu_batch_rope_sets_ok(void) { return false; }
bool gpu_rope_table_in_use(const model_t *m, float *out, int n) {
    @autoreleasepool {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g || !g->inv_freq || !out || n != m->rope_dim / 2) return false;
    memcpy(out, [g->inv_freq contents], sizeof(float) * (size_t)n);
    return true;
    }
}
// the Metal router's limits (metal_moe_supported refuses past them)
bool gpu_moe_route_caps(int *max_experts, int *max_used) {
    *max_experts = METAL_MOE_ROUTE_MAX;
    *max_used = METAL_MOE_ROUTE_MAX;
    return true;
}

// what this answers (main.c's adapter capability) is whether a qwen35
// adapter runs on the device: on Metal the model's forward does (dense, full offload, metal_admit), and an
// adapter's deltas with it (metal_enc_dn, the fused Q of its attention, the FFN's sites)
bool gpu_qwen35_ok(void) { return true; }
bool gpu_qsa_ok(void) { return false; }

bool gpu_eseries_ok(void) {
    // The per-layer-embedding branch landed in 0.1.11 and is gated by
    // `make test-metal-eseries`. Before that this was honestly false, which is
    // exactly the window a scheduler had no way to see.
    return true;
}

bool gpu_kv_q8_ok(void) {
    return true;
}
bool gpu_kv_fp4_ok(void) {
    return true;    // k_store_kv / k_attn* read fp4 blocks (kv_kind 2)
}
bool gpu_kv_f32_ok(void) {
    return false;   // the Metal attention reads f16, q8_0 and fp4 rows; --kv f32 is CPU-only here
}

// Whether every tensor the device reads sits whole inside one wrap (under a
// split, only the first `wlen` bytes count): a tensor straddling a buffer
// boundary refuses the wrap. Defined once the wraps exist.
static bool metal_wrap_check(gpu_t *g, model_t *m, uint64_t wlen);

// Tensors no Metal kernel ever reads. The gemma-4 E-series per-layer token
// embedding (per_layer_token_embd, 2.31 GB in the 5.15 GB E4B QAT file) is
// gathered one row per token on the host (model_ple_prepass); only the rows
// it touches are ever paged in. Wrapping it would make the whole table part
// of the Metal working set, and counting it would size admission by bytes
// that are never resident: on an 8 GB M1 with 3.6 GB available, E4B was sent
// to the CPU at about 0.2 words per second although its hot set is 2.8 GB.
static bool metal_host_only(const model_t *m, const gguf_tensor *t) {
    return t && (t == m->ple_tok_embd || t == m->ple4_table);
}
static uint64_t metal_host_only_bytes(const model_t *m) {
    return m->ple_tok_embd ? m->ple_tok_embd->nbytes : 0;
}

// Per-buffer ceiling for the weight wraps. RUNNER_METAL_MAX_BUF overrides the
// device's maxBufferLength so the multi-buffer path can be exercised on a
// machine whose models all fit one buffer -- which is every machine this was
// developed on. Without a knob the split path would ship untested.
static uint64_t metal_wbuf_cap(id<MTLDevice> dev) {
    const char *e = getenv("RUNNER_METAL_MAX_BUF");
    if (e && *e) {
        long long v = atoll(e);
        if (v > 0) return (uint64_t)v;
    }
    return (uint64_t)dev.maxBufferLength;
}

// Wrap [0, wlen) of the model mmap in as few zero-copy buffers as the
// per-buffer ceiling allows, cut only at TENSOR boundaries so every kernel
// binds one buffer plus an offset. A cut rounds its base down to a page, so
// wraps may overlap by a page of read-only bytes never addressed twice.
static bool metal_wrap_weights_try(gpu_t *g, model_t *m, id<MTLDevice> dev,
                                   uint64_t wlen, size_t page);

// A wrap that fails releases what it made. The attempt can refuse after some
// wraps exist (the buffer-count cap, or a later tensor larger than the
// per-buffer cap), and the caller's fallback then reuses wbuf[0] for the
// whole-file copy: wraps left behind would leak, unvisited by gpu_free, and
// the KV grows would charge the copy alone while they stayed alive (codex's
// third read of PR G).
static bool metal_wrap_weights(gpu_t *g, model_t *m, id<MTLDevice> dev,
                               uint64_t wlen, size_t page) {
    if (metal_wrap_weights_try(g, m, dev, wlen, page)) return true;
    for (int i = 0; i < g->n_wbuf; i++) {
        [g->wbuf[i] release];
        g->wbuf[i] = nil;
    }
    g->n_wbuf = 0;
    return false;
}

static bool metal_wrap_weights_try(gpu_t *g, model_t *m, id<MTLDevice> dev,
                                   uint64_t wlen, size_t page) {
    uint64_t cap = metal_wbuf_cap(dev);
    g->n_wbuf = 0;
    if (wlen == 0 || cap == 0) return false;

    // Extents are HOST ADDRESSES: a split GGUF has one mapping per part, and
    // an address is the one key valid across all of them. A wrap can never
    // span two mappings (their address ranges are unrelated), so each extent
    // remembers its part and the grouping below cuts on a part change.
    uint32_t n_parts = gguf_map_count(&m->gf);
    uint64_t pbase[64], pend[64];
    if (n_parts == 0 || n_parts > 64) return false;
    for (uint32_t p = 0; p < n_parts; p++) {
        size_t psz;
        void *pm = gguf_map_part(&m->gf, p, &psz);
        if (!pm || !psz) return false;
        pbase[p] = (uint64_t)(uintptr_t)pm;
        pend[p]  = pbase[p] + psz;
    }

    // Tensor extents inside the wrapped prefix, in file order. GGUF writes
    // them ascending, but nothing in the format promises it, and a descending
    // file would silently produce overlapping groups -- so sort. The wlen
    // prefix (a partial layer split) is a part-0 file-offset concept and a
    // multi-part set never takes one: gpu_init refuses that combination.
    uint64_t n = m->gf.n_tensors;
    typedef struct { uint64_t beg, end; uint32_t part; } ext;
    ext *ex = calloc(n ? n : 1, sizeof(ext));
    if (!ex) return false;
    uint64_t n_ex = 0, left_out = 0;
    for (uint64_t i = 0; i < n; i++) {
        gguf_tensor *t = &m->gf.tensors[i];
        if (!t->data) continue;
        if (metal_host_only(m, t)) { left_out += t->nbytes; continue; }
        uint64_t beg = (uint64_t)(uintptr_t)t->data;
        uint64_t end = beg + t->nbytes;
        if (n_parts == 1) {
            uint64_t off = beg - pbase[0];
            if (off >= wlen) continue;      // beyond the wrapped prefix
            if (off + t->nbytes > wlen) end = pbase[0] + wlen;
            ex[n_ex].part = 0;
        } else {
            uint32_t p = 0;
            while (p < n_parts && !(beg >= pbase[p] && end <= pend[p])) p++;
            if (p == n_parts) { free(ex); return false; }  // outside every map
            ex[n_ex].part = p;
        }
        ex[n_ex].beg = beg;
        ex[n_ex].end = end;
        n_ex++;
    }
    if (n_ex == 0) { free(ex); return false; }
    for (uint64_t i = 1; i < n_ex; i++) {   // insertion sort: near-sorted input
        ext k = ex[i];
        uint64_t j = i;
        while (j > 0 && ex[j - 1].beg > k.beg) { ex[j] = ex[j - 1]; j--; }
        ex[j] = k;
    }

    uint64_t gi = 0;
    bool capcut = false;
    while (gi < n_ex) {
        if (g->n_wbuf >= METAL_MAX_WBUF) {
            fprintf(stderr, "gpu: this model needs more than %d weight buffers "
                    "at a %.2f GB per-buffer limit — not wrapping\n",
                    METAL_MAX_WBUF, cap / 1e9);
            free(ex);
            return false;
        }
        uint32_t part = ex[gi].part;
        uint64_t base = ex[gi].beg & ~(uint64_t)(page - 1);
        if (base < pbase[part]) base = pbase[part];   // maps are page-aligned
        uint64_t last = ex[gi].end;
        if (last - base > cap) {
            // One tensor bigger than the ceiling. Nothing here can split it,
            // and pretending otherwise would wrap it short.
            fprintf(stderr, "gpu: a single %.2f GB tensor exceeds the %.2f GB "
                    "per-buffer limit — not wrapping\n",
                    (double)(ex[gi].end - ex[gi].beg) / 1e9, cap / 1e9);
            free(ex);
            return false;
        }
        uint64_t gj = gi + 1;
        // A hole longer than a page is a host-only tensor left out above;
        // a group that spanned it would wrap it after all, so cut there.
        while (gj < n_ex && ex[gj].part == part &&
               ex[gj].beg <= last + page &&
               ex[gj].end - base <= cap) { last = ex[gj].end; gj++; }
        if (gj < n_ex && ex[gj].part == part && ex[gj].beg <= last + page)
            capcut = true;  // cut by the per-buffer ceiling, not a hole

        uint64_t len = (last - base + page - 1) & ~(uint64_t)(page - 1);
        if (base + len > pend[part]) len = pend[part] - base;
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(uint8_t *)(uintptr_t)base
                                                 length:(NSUInteger)len
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (!b) {
            for (int i = 0; i < g->n_wbuf; i++) { [g->wbuf[i] release]; g->wbuf[i] = nil; }
            g->n_wbuf = 0;
            free(ex);
            return false;
        }
        g->wbuf[g->n_wbuf] = b;
        g->wbuf_base[g->n_wbuf] = base;
        g->wbuf_end[g->n_wbuf] = base + len;
        g->n_wbuf++;
        gi = gj;
    }
    free(ex);
    if (!metal_wrap_check(g, m, wlen)) {
        for (int i = 0; i < g->n_wbuf; i++) { [g->wbuf[i] release]; g->wbuf[i] = nil; }
        g->n_wbuf = 0;
        return false;
    }
    if (left_out)
        fprintf(stderr, "gpu: the %.2f GB per-layer embedding table stays on "
                "the host (gathered by row); the Metal wrap leaves it out\n",
                left_out / 1e9);
    if (capcut)
        fprintf(stderr, "gpu: weights wrapped in %d buffers (%.2f GB "
                "per-buffer limit)\n", g->n_wbuf, cap / 1e9);
    return true;
}

// Which wrap holds [off, off+len), and where inside it: the LENGTH counts, as a
// kernel reads the whole tensor. nil means no single wrap holds it, which
// metal_wrap_check() rules out at init, so callers treat nil as a programming
// error rather than bind something plausible.
static id<MTLBuffer> metal_wbuf_for(gpu_t *g, uint64_t off, uint64_t len,
                                    uint64_t *within) {
    for (int i = 0; i < g->n_wbuf; i++)
        if (off >= g->wbuf_base[i] && off + len <= g->wbuf_end[i]) {
            *within = off - g->wbuf_base[i];
            return g->wbuf[i];
        }
    *within = 0;
    return nil;
}

// RUNNER_METAL_INJECT_BIND_FAILURE=1: make the next weight binding
// unresolvable. The situation is otherwise unreachable by construction — a
// split GGUF is refused at load and a single-file wrap is checked at init —
// so without a hook the recovery path below could only be reasoned about, not
// run. Same argument as the command-buffer hook in docs/metal-fallback.md.
static bool metal_bind_inject(void) {
    static _Atomic int on = -1;
    if (on < 0) {
        const char *v = getenv("RUNNER_METAL_INJECT_BIND_FAILURE");
        on = v && *v && strcmp(v, "0") ? 1 : 0;
    }
    return on > 0;
}

// Bind helper for the three sites that address the weight mmap; with one wrap
// it always resolves. When it cannot, the offload ENDS (a sticky flag): buffer 0
// at offset 0 keeps the encoder well formed, the forward still runs, and its
// result is discarded before anything reads it; the CPU finishes the turn.
static uint64_t metal_bind_weights(gpu_t *g, id<MTLComputeCommandEncoder> e,
                                   uint64_t off, uint64_t len) {
    uint64_t within = 0;
    id<MTLBuffer> wb = metal_wbuf_for(g, off, len, &within);
    if (!wb || metal_bind_inject()) {
        if (!g->bind_failed) {
            g->bind_failed = true;
            snprintf(g->last_error, sizeof g->last_error,
                     "no weight wrap holds [%llu,+%llu)",
                     (unsigned long long)off, (unsigned long long)len);
            fprintf(stderr, "gpu: no weight wrap holds [%llu,+%llu) — "
                    "falling back to CPU\n",
                    (unsigned long long)off, (unsigned long long)len);
        }
        wb = g->wbuf[0];
        within = 0;
    }
    [e setBuffer:wb offset:0 atIndex:0];
    return within;
}

// Every range a kernel will address must sit inside ONE wrap. The split is
// made at tensor boundaries so this holds by construction; checking it turns a
// silent wrong-answer bug into a refusal that falls back to a copied buffer.
// MoE expert banks are checked at full tensor length because the kernel strides
// across experts from the base offset, so the whole stack has to be reachable.
static bool metal_wrap_check(gpu_t *g, model_t *m, uint64_t wlen) {
    for (uint64_t i = 0; i < m->gf.n_tensors; i++) {
        gguf_tensor *t = &m->gf.tensors[i];
        if (!t->data || metal_host_only(m, t)) continue;
        uint64_t addr = (uint64_t)(uintptr_t)t->data;
        uint64_t len = t->nbytes;
        if (gguf_map_count(&m->gf) == 1) {
            // the wlen prefix (partial layer split) exists only single-map
            uint64_t off = addr - (uint64_t)(uintptr_t)m->gf.map;
            if (off >= wlen) continue;
            if (off + len > wlen) len = wlen - off;
        }
        uint64_t within;
        if (!metal_wbuf_for(g, addr, len, &within)) {
            fprintf(stderr, "gpu: tensor %s straddles a weight-buffer boundary "
                    "— not wrapping\n", t->name);
            return false;
        }
    }
    return true;
}

// R6.160: each twin against its base kernel at every shape this model sends
// it, over every row of a real placed tensor of that shape. The columns are the
// served tile (RUNNER_METAL_COL_TILE, at most MVFC_COLS) plus one, so every
// column slot of a full tile and the second tile's first slot run on every
// row; the twins have one runtime column loop, so no other width takes a
// different path. k_mv2_q6_K serves one column and is probed at one. Bias off
// and on. Any differing bit, or a row either kernel leaves unwritten, refuses
// the twin for this load; so does a probe that cannot run (its own line), and a
// base kernel whose column walk does not give one column, dispatched alone,
// that column's bits at this shape. A verdict is kept per (twin, shape) for the
// process, so the slots of a multi-slot server, which load the same file,
// probe once; a tensor not on the device gives no verdict.
static int metal_col_tile(void);
static pthread_mutex_t g_twp_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { int tw, n_in, n_out; bool ok; } g_twp[256];
static int g_twp_n;

static int metal_twp_find(int tw, int n_in, int n_out) {   // -1 unknown, else 0/1
    for (int i = 0; i < g_twp_n; i++)
        if (g_twp[i].tw == tw && g_twp[i].n_in == n_in && g_twp[i].n_out == n_out)
            return g_twp[i].ok;
    return -1;
}

// The probe's outcome for one tensor. TWP_SKIP is no verdict: the tensor is
// not on the device (a split leaves it on the host), so nothing is cached and
// the next tensor of the shape is tried.
enum { TWP_OK, TWP_DIFF, TWP_WALK, TWP_NORUN, TWP_SKIP };

static int metal_twin_probe_one(gpu_t *g, id<MTLComputePipelineState> p1, int rows1,
                                id<MTLComputePipelineState> pc, int rowsc, int nc, int tile,
                                const gguf_tensor *t, int n_in, int n_out, const char **why) {
    uint64_t within = 0;
    id<MTLBuffer> wb = metal_wbuf_for(g, (uint64_t)(uintptr_t)t->data, t->nbytes, &within);
    if (!wb) return TWP_SKIP;
    id<MTLDevice> dev = g->dev;
    size_t nx = (size_t)n_in * nc, ny = (size_t)n_out * nc;
    id<MTLBuffer> xb = [dev newBufferWithLength:sizeof(float) * nx options:MTLResourceStorageModeShared];
    id<MTLBuffer> y1 = [dev newBufferWithLength:sizeof(float) * ny options:MTLResourceStorageModeShared];
    id<MTLBuffer> y2 = [dev newBufferWithLength:sizeof(float) * ny options:MTLResourceStorageModeShared];
    id<MTLBuffer> y3 = [dev newBufferWithLength:sizeof(float) * (size_t)n_out options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithLength:sizeof(float) * n_out options:MTLResourceStorageModeShared];
    int res = TWP_OK;
    if (!xb || !y1 || !y2 || !y3 || !bb) { res = TWP_NORUN; *why = "a probe buffer could not be allocated"; }
    if (res == TWP_OK) {
        uint32_t r = 2463534242u ^ (uint32_t)n_in ^ ((uint32_t)n_out << 7);
        float *xh = xb.contents, *bh = bb.contents;
        for (size_t i = 0; i < nx; i++) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; xh[i] = (float)(int)(r % 2001 - 1000) / 997.0f; }
        for (int i = 0; i < n_out; i++) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; bh[i] = (float)(int)(r % 2001 - 1000) / 499.0f; }
    }
    // the solo column: the last, which sits in the second tile wherever nc > 1
    int cs = nc - 1;
    for (int has_bias = 0; res == TWP_OK && has_bias < 2; has_bias++) {
        metal_twin_sentinel(y1, ny, 0x7fc00001u);
        metal_twin_sentinel(y2, ny, 0x7fc00002u);
        metal_twin_sentinel(y3, (size_t)n_out, 0x7fc00003u);
        id<MTLCommandBuffer> cb = [g->queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        // (1) the base kernel walking the same columns in the same tiles:
        // exactly what serves when the twin is refused (enc_mv_n)
        mv_args a = { n_in, n_out, within, has_bias, nc, n_in, n_out, tile };
        [e setComputePipelineState:p1];
        [e setBuffer:wb offset:0 atIndex:0]; [e setBuffer:xb offset:0 atIndex:1];
        [e setBuffer:y1 offset:0 atIndex:2]; [e setBytes:&a length:sizeof a atIndex:3];
        [e setBuffer:bb offset:0 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((n_out + 4 * rows1 - 1) / (4 * rows1), (nc + tile - 1) / tile, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        // (2) the base kernel on column cs alone: the walk must give that
        // column the one-column bits at this shape too, not only on fixtures
        mv_args a1 = { n_in, n_out, within, has_bias, 1, n_in, n_out, 1 };
        [e setBuffer:xb offset:sizeof(float) * (size_t)n_in * cs atIndex:1];
        [e setBuffer:y3 offset:0 atIndex:2]; [e setBytes:&a1 length:sizeof a1 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((n_out + 4 * rows1 - 1) / (4 * rows1), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        // (3) the twin over the same columns
        [e setComputePipelineState:pc];
        [e setBuffer:wb offset:0 atIndex:0]; [e setBuffer:xb offset:0 atIndex:1];
        [e setBuffer:y2 offset:0 atIndex:2]; [e setBytes:&a length:sizeof a atIndex:3];
        [e setBuffer:bb offset:0 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((n_out + 4 * rowsc - 1) / (4 * rowsc), (nc + tile - 1) / tile, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            res = TWP_NORUN; *why = "the probe's command buffer did not complete";
        } else if (memcmp((const float *)y1.contents + (size_t)n_out * cs, y3.contents,
                          sizeof(float) * (size_t)n_out)) {
            res = TWP_WALK;
        } else if (memcmp(y1.contents, y2.contents, sizeof(float) * ny)) {
            res = TWP_DIFF;
        }
    }
    [xb release]; [y1 release]; [y2 release]; [y3 release]; [bb release];
    return res;
}

static void metal_twin_shape_probe(gpu_t *g, model_t *m) {
    @autoreleasepool {
    int tile = metal_col_tile();
    if (tile > 8) tile = 8;   // the twins' cap (MVFC_COLS), as enc_mv_n applies it
    struct { id<MTLComputePipelineState> *pc, p1; int type, rows1, rowsc, nc, tile; } tw[TW_N] = {
        [TW_MVFC_Q4K] = { &g->p_mvfc_q4k,     g->p_mvf[T_Q4_K], T_Q4_K, 2, 2, tile + 1, tile },
        [TW_MVC_Q8_0] = { &g->p_mvc[T_Q8_0],  g->p_mv[T_Q8_0],  T_Q8_0, 1, 1, tile + 1, tile },
        [TW_MVC_Q6K]  = { &g->p_mvc[T_Q6_K],  g->p_mv[T_Q6_K],  T_Q6_K, 1, 1, tile + 1, tile },
        [TW_MV2_Q6K]  = { &g->p_mv2[T_Q6_K],  g->p_mv[T_Q6_K],  T_Q6_K, 1, 2, 1, 1 },
    };
    // RUNNER_TEST_TWIN_REFUSE=<twin>: that twin's next unprobed shape is
    // refused without a probe, so the refusal path (one line, the count, the
    // base kernel's bits) can be run on a device where every twin passes
    const char *force = getenv("RUNNER_TEST_TWIN_REFUSE");
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    int probed = 0;
    for (int k = 0; k < TW_N; k++) {
        if (!*tw[k].pc || !tw[k].p1) continue;
        int bsz, bel, dpos[2];
        if (!metal_twin_block(tw[k].type, &bsz, &bel, dpos)) continue;
        for (uint64_t i = 0; *tw[k].pc && i < m->gf.n_tensors; i++) {
            const gguf_tensor *t = &m->gf.tensors[i];
            if ((int)t->type != tw[k].type || !t->data || metal_host_only(m, t)) continue;
            if (t->n_dims != 2 || t->ne[0] % (uint64_t)bel || t->ne[1] == 0) continue;
            // the token table is gathered, not multiplied, unless it is the head
            if (t == m->tok_embd && m->output != m->tok_embd) continue;
            if (t->ne[0] > INT32_MAX || t->ne[1] > INT32_MAX) continue;
            int n_in = (int)t->ne[0], n_out = (int)t->ne[1];
            pthread_mutex_lock(&g_twp_mu);
            int v = metal_twp_find(k, n_in, n_out);
            if (v < 0) {
                const char *why = "";
                int res = force && !strcmp(force, tw_name[k]) ? TWP_DIFF
                        : metal_twin_probe_one(g, tw[k].p1, tw[k].rows1, *tw[k].pc, tw[k].rowsc,
                                               tw[k].nc, tw[k].tile, t, n_in, n_out, &why);
                if (res != TWP_SKIP) {
                    probed++;
                    v = res == TWP_OK;
                    if (g_twp_n < (int)(sizeof g_twp / sizeof *g_twp))
                        g_twp[g_twp_n++] = (typeof(g_twp[0])){ k, n_in, n_out, v };
                    char where[192];
                    snprintf(where, sizeof where, "every row of %s, %d columns", t->name, tw[k].nc);
                    if (force && !strcmp(force, tw_name[k])) {
                        g_twin_refusals++;
                        fprintf(stderr, "gpu: %s refused at %d x %d by the test seam RUNNER_TEST_TWIN_REFUSE; "
                                "%s serves instead, with the same bits\n", tw_name[k], n_in, n_out, tw_base[k]);
                    } else if (res == TWP_DIFF) {
                        metal_twin_refused(k, n_in, n_out, where);
                    } else if (res == TWP_WALK) {
                        g_twin_refusals++;
                        fprintf(stderr, "gpu: %s walking %d columns does not give column %d the bits of a "
                                "one-column dispatch on this device at %d x %d (%s); %s is refused, and the "
                                "column walk that serves instead is not proven here\n", tw_base[k], tw[k].nc,
                                tw[k].nc - 1, n_in, n_out, t->name, tw_name[k]);
                    } else if (res == TWP_NORUN) {
                        g_twin_refusals++;
                        fprintf(stderr, "gpu: %s could not be probed at %d x %d (%s: %s); it is refused, "
                                "and %s serves instead\n", tw_name[k], n_in, n_out, t->name, why, tw_base[k]);
                    }
                }
            }
            pthread_mutex_unlock(&g_twp_mu);
            if (v == 0) { [*tw[k].pc release]; *tw[k].pc = nil; }
        }
    }
    if (metal_env_on("RUNNER_METAL_STATS"))
    {
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        fprintf(stderr, "metal-twin-probe: %d shape(s) probed in %.1f ms\n", probed,
                (double)(ts1.tv_sec - ts0.tv_sec) * 1e3 + (double)(ts1.tv_nsec - ts0.tv_nsec) / 1e6);
    }
    }
}

// A test seam stands in for one measurement in this one decision, and says so
// on stderr at every load it changes. It only lowers a limit: a value above
// the measured one is not used, and that is said too, so an inherited seam can
// never loosen the hardware's admission silently (codex's read of PR F).
static uint64_t metal_test_seam(const char *name, uint64_t measured, const char *what) {
    const char *t = getenv(name);
    if (!t || !*t) return measured;
    uint64_t v = (uint64_t)strtoull(t, NULL, 10) << 20;
    if (v > measured) {
        fprintf(stderr, "test seam: %s=%s is above the measured %s (%llu MB), so the "
                "measured value is kept: a seam only lowers a limit\n", name, t, what,
                (unsigned long long)(measured >> 20));
        return measured;
    }
    fprintf(stderr, "test seam: %s=%s in place of the measured %s (%llu MB)\n", name, t, what,
            (unsigned long long)(measured >> 20));
    return v;
}

static bool metal_partial_pays(const model_t *m, uint64_t wrapped, char *why, size_t whycap) {
    uint64_t have = metal_test_seam("RUNNER_TEST_RAM_AVAILABLE_MB", plat_ram_available_bytes(),
                                    "available RAM");
    if (!have) {                             // cannot tell: do not gamble
        snprintf(why, whycap, "the available RAM could not be read, so no split can be "
                 "priced against it");
        return false;
    }
    // On unified memory a split's resident set is the whole machine's, not the
    // device's share: the weights (the wrapped prefix and the CPU layers the
    // host streams every token), and the KV cache, which Metal allocates for
    // the whole context and every layer up front and keeps resident, where the
    // CPU alone pages its KV in as it is used. Pinning more than the machine
    // has thrashes (Phi-3.5-mini at -c 8192 on an 8 GB Mac: 0.09 to 0.5 tok/s
    // against 7 to 8 on the CPU, R3.67; 8x and 35x slower before that,
    // docs/metal-tuning-evidence.md). Host-only tables (metal_host_only) are
    // row-gathered, not streamed, so their size is not what has to stay
    // resident.
    uint64_t weights = m->gf.map_size - metal_host_only_bytes(m);
    // R3.68: the KV the load maps is its first step; each grow checks the rest
    uint64_t kv = metal_kv_bytes_at(m, metal_nl(m), metal_kv_step_rows());   // a bound head's block region too
    uint64_t margin = have / 16;             // the OS and scratch beyond the KV
    if (weights + kv + margin > have || wrapped > weights) {
        snprintf(why, whycap, "a split would hold %.2f GB resident (%.2f GB of weights and "
                 "%.2f GB of KV for its first %d rows, the KV growing as the context fills) "
                 "against %.2f GB of RAM available, so CPU-only is faster (--gpu-layers forces "
                 "a split anyway)",
                 (double)(weights + kv) / 1e9, (double)weights / 1e9, (double)kv / 1e9,
                 metal_kv_step_rows(), (double)have / 1e9);
        return false;
    }
    return true;
}

// A non-layer tensor after the layers is outside a prefix wrap: allowed only if
// the device never reads it under a split (head, out_norm, token_embd, the
// E-series projection and norm, host-only tables); anything else is refused.
// Layers may be in any order: the wrap runs to the farthest device-layer
// tensor, and a host layer inside that span is wrapped, never read, and counted.
static bool metal_split_never_reads(const model_t *m, const gguf_tensor *w) {
    return !strcmp(w->name, "output_norm.weight") || !strcmp(w->name, "output.weight") ||
           !strcmp(w->name, "token_embd.weight") ||
           // gemma-4 E-series' per-layer input: the host's prepass reads the
           // projection and its norm (model_ple_prepass); the device reads
           // only each block's own ple_proj
           !strcmp(w->name, "per_layer_model_proj.weight") ||
           !strcmp(w->name, "per_layer_proj_norm.weight") ||
           // rope frequency factors (llama3's rope_freqs, phi3's LongRoPE
           // pair): the host folds them into rope_inv_freq at load
           // (model.c) and no kernel reads the tensors (R3.67)
           !strcmp(w->name, "rope_freqs.weight") ||
           !strcmp(w->name, "rope_factors_long.weight") ||
           !strcmp(w->name, "rope_factors_short.weight") ||
           metal_host_only(m, w);   // the row-gathered tables, never wrapped
}

static int metal_fit_layers(model_t *m, uint64_t budget, int cap,
                            bool *layout_ok, uint64_t *wrap_end,
                            const char **refused) {
    *layout_ok = false;
    *wrap_end = 0;
    *refused = NULL;
    uint64_t *end_of = calloc((size_t)m->n_layer + 1, sizeof(uint64_t));
    if (!end_of) return 0;
    uint64_t prologue_end = 0;
    int prev_layer = -1;
    bool ok = true;
    for (uint64_t t = 0; t < m->gf.n_tensors && ok; t++) {
        gguf_tensor *w = &m->gf.tensors[t];
        uint64_t beg = m->gf.header_only ? w->header_offset : (uint64_t)((uint8_t *)w->data - (uint8_t *)m->gf.map);
        uint64_t end = beg + w->nbytes;
        int li = strncmp(w->name, "blk.", 4) ? -1 : atoi(w->name + 4);
        if (li < 0) {
            if (prev_layer >= 0) {                         // non-layer after a layer
                if (metal_split_never_reads(m, w)) continue;
                *refused = w->name;
                ok = false;
                break;
            }
            if (end > prologue_end) prologue_end = end;
        } else if (li >= m->n_layer) {
            *refused = w->name;
            ok = false;                                    // out of range
        } else {
            prev_layer = li;                               // any order (see above)
            if (end > end_of[li + 1]) end_of[li + 1] = end;
        }
    }
    int K = 0;
    if (ok && end_of[m->n_layer] > 0) {
        end_of[0] = prologue_end;
        for (int i = 1; i <= m->n_layer; i++)
            if (end_of[i] < end_of[i - 1]) end_of[i] = end_of[i - 1];
        *layout_ok = true;
        // the leading-layer fit the other backends make (gpu_plan_prefix):
        // the prologue is what the wrap holds whatever the split, and a
        // layer costs how far it moves the wrap's end; end_of holds those
        // costs from here (each entry is read before it is overwritten)
        uint64_t used = end_of[0];
        for (int i = 0; i < m->n_layer; i++) end_of[i] = end_of[i + 1] - end_of[i];
        K = gpu_plan_prefix(end_of, m->n_layer, cap, budget, &used);
        if (K > 0) *wrap_end = used;
    }
    free(end_of);
    return K;
}

// Admission: every refusal that needs no device, in the order the loader
// has always checked them.
static bool metal_admit(model_t *m) {
    // qwen35 runs on Metal dense, as a whole model (R4.10): the Gated
    // DeltaNet mixer has device kernels, and the other shapes keep the CPU
    if (m->granite_hybrid || m->nemotron_h) {
        const char *why = m->ssm.state > 256 ? "with a state wider than 256"
                        : m->ssm.conv_kernel - 1 > 8 ? "with a conv window over 8"
                        : NULL;
        if (why) {
            ADMIT_SAY( "gpu: '%s' %s is not on the metal backend yet — using CPU\n",
                    m->arch, why);
            return false;
        }
    }
    if (m->lfm2 && m->ssm.conv_kernel - 1 > 8) {
        ADMIT_SAY( "gpu: '%s' with a conv window over 8 is not on the metal backend yet — using CPU\n",
                m->arch);
        return false;
    }
    // A clef file is this backbone: its decision head runs on the host in
    // f32 (clef.c) over every row's final hidden state, which a whole-model
    // forward hands back from g->x when the caller sets want_hidden
    // (gpu_hidden_rows_ok, metal_handoff_boundary), as on CUDA.
    if (m->qwen35) {
        const char *why = m->hyper_conn ? "with hyper-connections (qwen4exp)"
                        : m->ssm.inner / m->ssm.v_heads > 256 ? "with a head wider than 256"
                        : m->ssm.conv_kernel - 1 > 8 ? "with a conv window over 8"
                        : NULL;
        for (int l = 0; !why && l < metal_nl(m); l++)
            if (!m->layers[l].recurrent && m->layers[l].bq)
                why = "with a Q bias";
        if (why) {
            ADMIT_SAY( "gpu: qwen35 %s is not on the metal backend yet — using CPU\n", why);
            return false;
        }
    }
    // spark2_5's per-head gate (k_head_sigmoid_mul) and exact GELU
    // (k_gelu_erf_mul) run on the device for the dense FFN; the MoE kernels
    // know SiLU, tanh-GELU and swiglu_oai only, and the activation check
    // below keeps an expert FFN with the exact GELU on the CPU.
    // afmoe (gated attention with sparse MoE: the dense output gate, the sigmoid router's selection bias,
    // renormalised and scaled weights, the ungated shared expert, the sandwich norms, NoPE global layers) runs here
    // on the kernels each piece already has; held to the CPU under one routing (RUNNER_MOE_REPLAY) by
    // tests/test_afmoe.py, where the CPU's own single-row and chunked scores part by as much as the device does
    // deepseek2 (both forms of the multi-head latent attention): the projections and the layout steps around the
    // shared attention kernels (metal_enc_mla_project, metal_enc_attn_out); a q-lora (attn_q_a) is not encoded here
    if (m->deepseek2) {
        for (int l = 0; l < m->n_layer; l++) {
            const layer_t *ly = &m->layers[l];
            if (ly->wq_a || !ly->wq || !ly->wkv_a || !ly->wkv_b || !ly->kv_a_norm_w || !ly->wo ||
                (m->mla_absorb && !ly->mla_kvb)) {
                ADMIT_SAY("gpu: deepseek2 %s is not on the metal backend yet — using CPU\n",
                          ly->wq_a ? "with a q-lora (attn_q_a)" : "with this attention layout");
                return false;
            }
            if (!metal_tensor_type_ok(ly->wkv_a, false) || !metal_tensor_type_ok(ly->wkv_b, false)) return false;
        }
    }
    if (!metal_moe_supported(m))
        return false;
    if (m->ffn_act != ACT_SILU && m->ffn_act != ACT_GELU &&
        !(m->n_expert == 0 && m->ffn_act == ACT_GELU_ERF) &&
        !(m->n_expert == 0 && m->ffn_act == ACT_XIELU) &&
        !(m->n_expert > 0 && m->gptoss && m->ffn_act == ACT_SWIGLU_OAI)) {
        ADMIT_SAY( "gpu: '%s' FFN activation is not on the metal backend yet — using CPU\n",
                m->arch);
        return false;
    }
    // every weight matmul must have a kernel for its quant type: the backbone's, and a bound head's (its block's
    // layer below with the backbone's, its eh_proj and LM head here; its embedding rows are dequantized on the host)
    if (!metal_tensor_type_ok(m->output, false)) return false;
    if (metal_nl(m) > m->n_layer &&
        (!metal_tensor_type_ok(m->mtp_eh_proj, false) || !metal_tensor_type_ok(m->mtp_head, false)))
        return false;
    for (int l = 0; l < metal_nl(m); l++) {
        layer_t *ly = &m->layers[l];
        if (!ly->wv && !m->v_rmsnorm && !ly->skip_mixer && !(metal_recurrent(m) && ly->recurrent) &&
            !m->deepseek2) {
            ADMIT_SAY( "gpu: '%s' layer layout is not on the metal backend yet — using CPU\n",
                    m->arch);
            return false;
        }
        // rope_setup builds the local table from the window metadata only
        // for a live instance. A header plan has no runtime tables yet.
        if (model_is_swa(m, l) && (m->plan_only ? m->swa_window <= 0 : !m->rope_inv_freq_local)) {
            ADMIT_SAY( "gpu: '%s' sliding-window rope table is missing — using CPU\n",
                    m->arch);
            return false;
        }
        // EVERY tensor this layer hands to enc_mv_n: it indexes the pipeline
        // tables by type, so an unadmitted type is a nil pipeline or an
        // out-of-range read. Sized off the array, not a hand-kept literal.
        gguf_tensor *ws[] = { ly->wq, ly->wk, ly->wv, ly->wo,
                              ly->w_gate, ly->w_up, ly->w_down, ly->wq_gate,
                              ly->ple_gate, ly->ple_proj,
                              ly->wqkv, ly->ssm_beta, ly->ssm_alpha };
        for (size_t i = 0; i < sizeof(ws) / sizeof(*ws); i++)
            if (!metal_tensor_type_ok(ws[i], false)) return false;
        gguf_tensor *scaled[] = { ly->ssm_in, ly->ssm_out, ly->w_up_shexp, ly->w_down_shexp,
                                  ly->w_gate_shexp, ly->ffn_gate_inp_shexp };
        for (size_t i = 0; i < sizeof(scaled) / sizeof(*scaled); i++)
            if (!metal_tensor_type_ok_as(scaled[i], false, true)) return false;
    }
    return true;
}

// The device, its shader library and the backend state. On a failure
// nothing is left allocated; on success the library is the caller's.
static gpu_t *metal_open(id<MTLLibrary> *lib_out) {
    id<MTLDevice> dev = metal_init_injected("device")
                      ? nil : metal_device_create();
    if (!dev) {
        fprintf(stderr, "gpu: no Metal device is available — using CPU\n");
        return NULL;
    }

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:
                              [NSString stringWithUTF8String:k_metal_src]
                                           options:nil
                                             error:&err];
    if (!lib) {
        fprintf(stderr, "gpu: shader compile failed: %s\n",
                err.localizedDescription.UTF8String);
        [dev release];
        return NULL;
    }

    gpu_t *g = calloc(1, sizeof(gpu_t));
    if (!g) {
        fprintf(stderr, "gpu: Metal backend state allocation failed — using "
                "CPU\n");
        [lib release];
        [dev release];
        return NULL;
    }
    g->dev = dev;
    g->queue = [dev newCommandQueue];
    *lib_out = lib;
    return g;
}

// Every compute pipeline the encoders index, by kernel name.
static void metal_make_pipelines(gpu_t *g, id<MTLDevice> dev, id<MTLLibrary> lib) {
    g->p_rmsnorm      = mk_pipeline(dev, lib, @"k_rmsnorm");
    g->p_qknorm       = mk_pipeline(dev, lib, @"k_qknorm");
    g->p_headnorm     = mk_pipeline(dev, lib, @"k_head_rmsnorm");
    g->p_rope         = mk_pipeline(dev, lib, @"k_rope");
    g->p_store        = mk_pipeline(dev, lib, @"k_store_kv");
    g->p_attn         = mk_pipeline(dev, lib, @"k_attn");
    g->p_attn_coop    = mk_pipeline(dev, lib, @"k_attn_coop");
    g->p_attn_tile    = mk_pipeline(dev, lib, @"k_attn_tile");
    g->p_lora_a       = mk_pipeline(dev, lib, @"k_lora_a");
    g->p_lora_b       = mk_pipeline(dev, lib, @"k_lora_b");
    g->p_attn_chunk_coop = mk_pipeline(dev, lib, @"k_attn_chunk_coop");
    g->p_mla_q_naive  = mk_pipeline(dev, lib, @"k_mla_q_naive");
    g->p_mla_kv_naive = mk_pipeline(dev, lib, @"k_mla_kv_naive");
    g->p_mla_pack     = mk_pipeline(dev, lib, @"k_mla_pack");
    g->p_mla_q_absorb = mk_pipeline(dev, lib, @"k_mla_q_absorb");
    g->p_mla_k_absorb = mk_pipeline(dev, lib, @"k_mla_k_absorb");
    g->p_mla_mv_f32 = mk_pipeline(dev, lib, @"k_mla_mv_f32");
    g->p_mla_out_absorb = mk_pipeline(dev, lib, @"k_mla_out_absorb");
    g->p_attn_chunk_gqa = mk_pipeline(dev, lib, @"k_attn_chunk_gqa");
    g->p_attn_chunk   = mk_pipeline(dev, lib, @"k_attn_chunk");
    g->p_attn_comb    = mk_pipeline(dev, lib, @"k_attn_combine");
    g->p_silu         = mk_pipeline(dev, lib, @"k_silu_mul");
    g->p_gelu         = mk_pipeline(dev, lib, @"k_gelu_mul");
    g->p_add          = mk_pipeline(dev, lib, @"k_add");
    g->p_sigmul       = mk_pipeline(dev, lib, @"k_sigmoid_mul");
    g->p_head_sigmul  = mk_pipeline(dev, lib, @"k_head_sigmoid_mul");
    g->p_dn_conv      = mk_pipeline(dev, lib, @"k_dn_conv");
    g->p_dn_ring      = mk_pipeline(dev, lib, @"k_dn_ring");
    g->p_dn_l2norm    = mk_pipeline(dev, lib, @"k_dn_l2norm");
    g->p_dn_recur     = mk_pipeline(dev, lib, @"k_dn_recur");
    g->p_dn_gnorm     = mk_pipeline(dev, lib, @"k_dn_gnorm");
    g->p_q35_split    = mk_pipeline(dev, lib, @"k_q35_split");
    g->p_m2_conv      = mk_pipeline(dev, lib, @"k_m2_conv");
    g->p_m2_scan      = mk_pipeline(dev, lib, @"k_m2_scan");
    g->p_m2_gnorm     = mk_pipeline(dev, lib, @"k_m2_gnorm");
    g->p_lf_conv      = mk_pipeline(dev, lib, @"k_lfm2_conv");
    g->p_lf_ring      = mk_pipeline(dev, lib, @"k_lfm2_ring");
    g->p_relu2        = mk_pipeline(dev, lib, @"k_relu2");
    g->p_xielu        = mk_pipeline(dev, lib, @"k_xielu");
    g->p_gelu_erf     = mk_pipeline(dev, lib, @"k_gelu_erf_mul");
    g->p_scale        = mk_pipeline(dev, lib, @"k_scale");
    g->p_moe_route    = mk_pipeline(dev, lib, @"k_moe_route");
    g->p_moe_route_replay = mk_pipeline(dev, lib, @"k_moe_route_replay");
    g->p_moe_actmul   = mk_pipeline(dev, lib, @"k_moe_actmul");
    g->p_moe_sum      = mk_pipeline(dev, lib, @"k_moe_sum");
    g->p_trace_copy   = mk_pipeline(dev, lib, @"k_trace_copy_f32");
    g->p_colabsmax    = mk_pipeline(dev, lib, @"k_colabsmax");
    for (size_t i = 0; i < sizeof MM_KERNELS / sizeof *MM_KERNELS; i++)
        g->p_mm[MM_KERNELS[i].type] =
            mk_pipeline(dev, lib, [NSString stringWithUTF8String:MM_KERNELS[i].name]);
    for (size_t i = 0; i < sizeof(MV_KERNELS) / sizeof(*MV_KERNELS); i++)
        g->p_mv[MV_KERNELS[i].type] =
            mk_pipeline(dev, lib, [NSString stringWithUTF8String:MV_KERNELS[i].name]);

    // Fast (reassociating) decode matvec, gated by RUNNER_METAL_MV. Only the
    // two types that carry real decode traffic on the models this was measured
    // against; a type with no entry here simply keeps the identity kernel, so
    // the coverage can grow one measured format at a time.
    g->p_mvf[T_Q4_0]  = mk_pipeline(dev, lib, @"k_mvf_q4_0");
    g->p_mvf[T_Q8_0]  = mk_pipeline(dev, lib, @"k_mvf_q8_0");
    g->p_mvf[T_Q4_K]  = mk_pipeline(dev, lib, @"k_mvf_q4_K");
    // the column-inner twins (R3.24 (a)), each admitted only where it gives
    // its one-column kernel's bits on this device
    g->p_mvfc_q4k     = mk_pipeline(dev, lib, @"k_mvfc_q4_K");
    g->p_mvg_q4k      = mk_pipeline(dev, lib, @"k_mvg_q4_K");
    g->p_mvg_q6k      = mk_pipeline(dev, lib, @"k_mvg_q6_K");
    if (g->p_mvfc_q4k && !metal_mvc_self_test(dev, g->p_mvf[T_Q4_K], g->p_mvfc_q4k, T_Q4_K, 2, TW_MVFC_Q4K)) {
        [g->p_mvfc_q4k release];
        g->p_mvfc_q4k = nil;
    }
    g->p_mvc[T_Q8_0]  = mk_pipeline(dev, lib, @"k_mvc_q8_0");
    g->p_mvc[T_Q6_K]  = mk_pipeline(dev, lib, @"k_mvc_q6_K");
    for (int t = 0; t < METAL_TYPE_SLOTS; t++)
        if (g->p_mvc[t] && !metal_mvc_self_test(dev, g->p_mv[t], g->p_mvc[t], t, 1,
                                                t == T_Q8_0 ? TW_MVC_Q8_0 : TW_MVC_Q6K)) {
            [g->p_mvc[t] release];
            g->p_mvc[t] = nil;
        }
    g->p_mv2[T_Q6_K]  = mk_pipeline(dev, lib, @"k_mv2_q6_K");
    if (g->p_mv2[T_Q6_K] && !metal_mv2_self_test(dev, g->p_mv[T_Q6_K], g->p_mv2[T_Q6_K])) {
        [g->p_mv2[T_Q6_K] release];
        g->p_mv2[T_Q6_K] = nil;
    }
    g->p_moe_mv[T_F32]  = mk_pipeline(dev, lib, @"k_moe_mv_f32");
    g->p_moe_mv[T_F16]  = mk_pipeline(dev, lib, @"k_moe_mv_f16");
    g->p_moe_mv[T_Q8_0] = mk_pipeline(dev, lib, @"k_moe_mv_q8_0");
    g->p_moe_mv[T_Q4_0] = mk_pipeline(dev, lib, @"k_moe_mv_q4_0");
    g->p_moe_mv[T_Q4_1] = mk_pipeline(dev, lib, @"k_moe_mv_q4_1");
    g->p_moe_mv[T_Q5_0] = mk_pipeline(dev, lib, @"k_moe_mv_q5_0");
    g->p_moe_mv[T_Q5_1] = mk_pipeline(dev, lib, @"k_moe_mv_q5_1");
    g->p_moe_mv[T_Q2_K] = mk_pipeline(dev, lib, @"k_moe_mv_q2_K");
    g->p_moe_mv[T_Q3_K] = mk_pipeline(dev, lib, @"k_moe_mv_q3_K");
    g->p_moe_mv[T_Q4_K] = mk_pipeline(dev, lib, @"k_moe_mv_q4_K");
    g->p_moe_mv[T_Q5_K] = mk_pipeline(dev, lib, @"k_moe_mv_q5_K");
    g->p_moe_mv[T_Q6_K] = mk_pipeline(dev, lib, @"k_moe_mv_q6_K");
    g->p_moe_mv[T_MXFP4] = mk_pipeline(dev, lib, @"k_moe_mv_mxfp4");
    g->p_moe_mv[T_IQ2_XXS] = mk_pipeline(dev, lib, @"k_moe_mv_iq2_xxs");   // Nemotron 3.5 Bolt's experts
    g->p_rope_store       = mk_pipeline(dev, lib, @"k_rope_store");
    g->p_attn_front_q8    = mk_pipeline(dev, lib, @"k_attn_front_q8_0");
    g->p_attn_front_q40   = mk_pipeline(dev, lib, @"k_attn_front_q4_0");
    g->p_attn_front_q4k   = mk_pipeline(dev, lib, @"k_attn_front_q4_k");
    g->p_attn_front_q6k   = mk_pipeline(dev, lib, @"k_attn_front_q6_k");
    g->p_attn_front_q4k6  = mk_pipeline(dev, lib, @"k_attn_front_q4k_q6k");
    g->p_add_rmsnorm      = mk_pipeline(dev, lib, @"k_add_rmsnorm");
    g->p_layernorm        = mk_pipeline(dev, lib, @"k_layernorm");
    g->p_add_layernorm    = mk_pipeline(dev, lib, @"k_add_layernorm");
    g->p_moe_gua[T_F32]   = mk_pipeline(dev, lib, @"k_moe_gua_f32");
    g->p_moe_gua[T_F16]   = mk_pipeline(dev, lib, @"k_moe_gua_f16");
    g->p_moe_gua[T_Q8_0]  = mk_pipeline(dev, lib, @"k_moe_gua_q8_0");
    g->p_moe_gua[T_Q4_0]  = mk_pipeline(dev, lib, @"k_moe_gua_q4_0");
    g->p_moe_gua[T_Q4_1]  = mk_pipeline(dev, lib, @"k_moe_gua_q4_1");
    g->p_moe_gua[T_Q5_0]  = mk_pipeline(dev, lib, @"k_moe_gua_q5_0");
    g->p_moe_gua[T_Q5_1]  = mk_pipeline(dev, lib, @"k_moe_gua_q5_1");
    g->p_moe_gua[T_Q2_K]  = mk_pipeline(dev, lib, @"k_moe_gua_q2_K");
    g->p_moe_gua[T_Q3_K]  = mk_pipeline(dev, lib, @"k_moe_gua_q3_K");
    g->p_moe_gua[T_Q4_K]  = mk_pipeline(dev, lib, @"k_moe_gua_q4_K");
    g->p_moe_gua[T_Q5_K]  = mk_pipeline(dev, lib, @"k_moe_gua_q5_K");
    g->p_moe_gua[T_Q6_K]  = mk_pipeline(dev, lib, @"k_moe_gua_q6_K");
    g->p_moe_gua[T_MXFP4] = mk_pipeline(dev, lib, @"k_moe_gua_mxfp4");
    g->p_moe_gua[T_IQ2_XXS] = mk_pipeline(dev, lib, @"k_moe_gua_iq2_xxs");
    g->p_moe_group        = mk_pipeline(dev, lib, @"k_moe_group");
    g->p_moe_mm[T_Q8_0]   = mk_pipeline(dev, lib, @"k_moe_mm_q8_0");
    g->p_moe_mm[T_MXFP4]  = mk_pipeline(dev, lib, @"k_moe_mm_mxfp4");
    g->p_moe_mm[T_F32]    = mk_pipeline(dev, lib, @"k_moe_mm_f32");
    g->p_moe_mm[T_F16]    = mk_pipeline(dev, lib, @"k_moe_mm_f16");
    g->p_moe_mm[T_Q4_0]   = mk_pipeline(dev, lib, @"k_moe_mm_q4_0");
    g->p_moe_mm[T_Q4_1]   = mk_pipeline(dev, lib, @"k_moe_mm_q4_1");
    g->p_moe_mm[T_Q5_0]   = mk_pipeline(dev, lib, @"k_moe_mm_q5_0");
    g->p_moe_mm[T_Q5_1]   = mk_pipeline(dev, lib, @"k_moe_mm_q5_1");
    g->p_moe_mm[T_Q2_K]   = mk_pipeline(dev, lib, @"k_moe_mm_q2_K");
    g->p_moe_mm[T_Q3_K]   = mk_pipeline(dev, lib, @"k_moe_mm_q3_K");
    g->p_moe_mm[T_Q4_K]   = mk_pipeline(dev, lib, @"k_moe_mm_q4_K");
    g->p_moe_mm[T_Q6_K]   = mk_pipeline(dev, lib, @"k_moe_mm_q6_K");
    g->p_moe_mmh[T_Q8_0]  = mk_pipeline(dev, lib, @"k_moe_mmh_q8_0");
    g->p_moe_mmh[T_MXFP4] = mk_pipeline(dev, lib, @"k_moe_mmh_mxfp4");
}

// Every pipeline the admitted types need exists.
static bool metal_check_pipelines(model_t *m, gpu_t *g) {
    if (!g->p_rmsnorm || !g->p_rope || !g->p_store || !g->p_attn ||
        !g->p_attn_chunk || !g->p_attn_comb ||
        !g->p_silu || !g->p_gelu || !g->p_add || !g->p_scale || !g->p_sigmul ||
        !g->p_head_sigmul || !g->p_gelu_erf ||
        !g->queue || !g->p_qknorm || !g->p_headnorm ||
        !g->p_moe_route || !g->p_moe_actmul || !g->p_moe_sum ||
        !g->p_trace_copy || !g->p_moe_route_replay)
        return gpu_init_fail(m, g, nil, "pipeline allocation");
    if (m->qwen35 && (!g->p_dn_conv || !g->p_dn_ring || !g->p_dn_l2norm ||
                      !g->p_dn_recur || !g->p_dn_gnorm || !g->p_q35_split))
        return gpu_init_fail(m, g, nil, "Gated DeltaNet pipeline allocation");
    if ((m->granite_hybrid || m->nemotron_h) &&
        (!g->p_dn_ring || !g->p_m2_conv || !g->p_m2_scan || !g->p_m2_gnorm ||
         (m->ffn_relu2 && !g->p_relu2)))
        return gpu_init_fail(m, g, nil, "Mamba-2 pipeline allocation");
    if (m->lfm2 && (!g->p_lf_conv || !g->p_lf_ring))
        return gpu_init_fail(m, g, nil, "LFM2 short-convolution pipeline allocation");
    if (m->norm_layernorm && (!g->p_layernorm || !g->p_add_layernorm))
        return gpu_init_fail(m, g, nil, "LayerNorm pipeline allocation");
    if (m->ffn_act == ACT_XIELU && !g->p_xielu)
        return gpu_init_fail(m, g, nil, "xIELU pipeline allocation");
    if (m->deepseek2 && (!g->p_mla_q_naive || !g->p_mla_kv_naive || !g->p_mla_pack || !g->p_mla_q_absorb ||
                         !g->p_mla_k_absorb || !g->p_mla_out_absorb))
        return gpu_init_fail(m, g, nil, "multi-head latent attention pipeline allocation");
    // Admission and the pipeline tables agree BY CONSTRUCTION: enc_mv and
    // enc_moe_mv index them by type with no nil check, and a nil pipeline
    // state raises mid-forward. Checking from the loader's own predicates
    // makes a type without a kernel a loud refusal at load.
    for (int t = 0; t < METAL_TYPE_SLOTS; t++) {
        if (gpu_type_ok(t) && !g->p_mv[t]) {
            fprintf(stderr, "gpu: no Metal matvec kernel for admitted type %s\n",
                    ggml_type_name(t));
            return gpu_init_fail(m, g, nil, "pipeline allocation");
        }
        if (m->n_expert > 0 && metal_moe_type_ok(t) && !g->p_moe_mv[t]) {
            fprintf(stderr, "gpu: no Metal MoE kernel for admitted type %s\n",
                    ggml_type_name(t));
            return gpu_init_fail(m, g, nil, "MoE pipeline allocation");
        }
    }
    if (metal_init_injected("state"))
        return gpu_init_fail(m, g, nil, "injected state allocation failure");
    return true;
}

// How many leading layers run on the device, and how much of the mapping
// is wrapped for them.
static bool metal_choose_split(model_t *m, id<MTLDevice> dev,
                               size_t page, int *gpu_K_out, size_t *wlen_out,
                               uint64_t *ws_limit_out, char *reason, size_t cap_reason) {
    // weights: wrap the mmap zero-copy (page aligned; length page-rounded —
    // mmap always maps whole pages, so the rounded tail is valid memory).
    // wlen is a prefix limit in part-0 file-offset space; for a multi-part
    // set it is never a prefix (full offload only) and wtotal carries the
    // budget question across every part's mapping.
    size_t wlen = (m->gf.map_size + page - 1) & ~(page - 1);
    uint64_t wtotal = gguf_mapped_size(&m->gf) - metal_host_only_bytes(m);

    // Choose K. Full offload stays the default; a partial split only when the
    // whole file cannot be wrapped or --gpu-layers asks for one. The ceiling
    // covers KV and scratch too (a 5.17 GB wrap was refused under 5.73 GB), so
    // the budget subtracts what this load allocates and keeps a margin.
    int gpu_K = m->n_layer;
    uint64_t ws_limit = dev.recommendedMaxWorkingSetSize;
    // RUNNER_TEST_METAL_WORKING_SET_MB: a lower working set, so a test fixture
    // can need a partial split (R3.67)
    ws_limit = metal_test_seam("RUNNER_TEST_METAL_WORKING_SET_MB", ws_limit, "Metal working set");
    {
        // recommendedMaxWorkingSetSize is the aggregate ceiling; maxBufferLength
        // only bounds each wrap, which metal_wrap_weights() splits, so it must
        // not clamp this budget.
        uint64_t other = metal_other_bytes(
            metal_kv_bytes_at(m, metal_nl(m), metal_kv_step_rows()),   // R3.68: the first step (a head's too)
            m->n_batch, m->n_head, m->n_ctx);
        if (metal_nl(m) > m->n_layer)
            other += gpu_metal_mtp_workspace_bytes(m->n_embd, m->n_vocab, m->n_batch);
        metal_weight_limits limits = {
            .working_set = ws_limit,
            .max_buffer = (uint64_t)dev.maxBufferLength,
        };
        uint64_t budget = metal_full_weight_budget(limits, other);
        int cap = m->gpu_layers_override;
        bool need_split = wtotal > budget || (cap > 0 && cap < m->n_layer);
        if (need_split && m->gf.n_maps > 1) {
            // Either the whole set exceeds the budget or a layer split was
            // forced; both need the prefix arithmetic one mapping cannot span.
            snprintf(reason, cap_reason,
                "a split GGUF takes a full Metal offload only — a partial "
                "layer split cannot span its separate part mappings (merge "
                "to one file with --quantize --quant keep for a split)");
            return false;
        }
        if (need_split) {
            bool layout_ok = false;
            uint64_t wrap_end = 0;
            const char *refused = NULL;
            int fit = metal_fit_layers(m, budget, cap, &layout_ok, &wrap_end, &refused);
            char split_why[384];
            if (!layout_ok) {
                char why[256];
                snprintf(why, sizeof why, "its tensor layout forbids a partial split "
                         "(%s is stored after a layer, or names a layer out of range; "
                         "a split wraps a file prefix)", refused ? refused : "a tensor");
                if (wlen > budget) {
                    snprintf(reason, cap_reason, "model exceeds the Metal working set and %s", why);
                    return false;
                }
                if (!m->plan_only) fprintf(stderr, "gpu: --gpu-layers ignored — %s\n", why);
            } else if (fit < 1) {
                snprintf(reason, cap_reason, "not even one layer fits the Metal working set");
                return false;
            } else if (wlen > budget && cap <= 0 &&
                       !metal_partial_pays(m, wrap_end, split_why, sizeof split_why)) {
                // Auto-selected partial offload that would make things WORSE:
                // residency pays only if what it pins and what the CPU streams
                // fit in RAM together, else the pinned part starves the
                // streaming part (gemma-4-26B on 8 GB: 1.5 to 0.21 tok/s;
                // Phi-3.5-mini at -c 8192: 0.09 against 7.8, R3.67).
                snprintf(reason, cap_reason, "%s", split_why);
                return false;
            } else {
                gpu_K = fit;
                if (gpu_K < m->n_layer) {
                    wlen = (size_t)((wrap_end + page - 1) & ~(uint64_t)(page - 1));
                    if (wlen > m->gf.map_size)
                        wlen = (m->gf.map_size + page - 1) & ~(size_t)(page - 1);
                }
            }
        }
    }
    *gpu_K_out = gpu_K;
    *wlen_out = wlen;
    // R3.68: what a KV grow charges for the weights is set where the weight
    // buffers are made (metal_place_weights), from the buffers made.
    *ws_limit_out = ws_limit;
    return true;
}

// A header fit runs the same layout, working set and residency checks as
// startup. No weight pointers, pipelines or device buffers are needed.
void gpu_metal_placement(model_t *m, model_fit *f) {
    @autoreleasepool {
        id<MTLDevice> dev = metal_device_create();
        if (!dev) return;
        f->gpu_budget = dev.recommendedMaxWorkingSetSize;
        if (gpu_qwen4_metal_requested(m)) {
            // Projections on Metal inside a host graph, not a layer split.
            f->metal_mode = "mixed";
            [dev release];
            return;
        }
        admit_fit = f;
        bool admitted = gpu_takes(m, false);
        admit_fit = NULL;
        if (!admitted) {
            [dev release];
            return;
        }
        const uint64_t kv[] = { f->kv_f16, f->kv_q8, f->kv_k8v4, f->kv_fp4 };
        int requested = f->requested_kv;
        if (requested < 0 || requested > FIT_KV_FP4 || !kv[requested]) requested = FIT_KV_F16;
        for (int k = 0; k < 4; ++k) {
            f->gpu_layers[k] = -1;
            if (k && !kv[k]) continue;
            m->kv_q8 = k == FIT_KV_Q8;
            m->kv_fp4 = k == FIT_KV_FP4;
            m->kv_split = k == FIT_KV_K8V4;
            int layers = 0;
            size_t len;
            char why[384] = "";
            if (!metal_choose_split(m, dev, 16384, &layers, &len, &f->gpu_budget, why, sizeof why)) {
                layers = 0;
            } else if (metal_recurrent(m) && layers < m->n_layer) {
                snprintf(why, sizeof why, "Metal cannot split this recurrent model across CPU and GPU");
                layers = 0;
            }
            f->gpu_layers[k] = layers;
            if (k != requested) continue;
            if (!layers) snprintf(f->metal_reason, sizeof f->metal_reason, "%s", why);
            else f->metal_mode = layers < m->n_layer ? "partial" : "full";
        }
        [dev release];
    }
}

// The weights on the device: zero-copy wraps of the mapping, or one copied
// buffer when a single file cannot be wrapped.
static bool metal_place_weights(model_t *m, gpu_t *g, id<MTLDevice> dev,
                                size_t wlen, size_t page) {
    if (!metal_wrap_weights(g, m, dev, wlen, page)) {
        if (m->gf.n_maps > 1)
            // One copied buffer cannot stand in for several mappings, and
            // copying parts separately would just re-implement the wrap that
            // already failed. Refuse; the run continues on the CPU.
            return gpu_init_fail(m, g, nil,
                "could not wrap the split GGUF's part mappings");
        // fallback: copy (costs RAM but still works). One buffer by
        // definition -- a copy this large only happens for a model well under
        // the per-buffer ceiling, since the ceiling is what forced the split.
        g->wbuf[0] = [dev newBufferWithBytes:m->gf.map
                                      length:m->gf.map_size
                                     options:MTLResourceStorageModeShared];
        g->wbuf_base[0] = (uint64_t)(uintptr_t)m->gf.map;
        g->wbuf_end[0] = g->wbuf_base[0] + m->gf.map_size;
        g->n_wbuf = g->wbuf[0] ? 1 : 0;
        g->weights_copied = true;
        if (g->wbuf[0]) {
            g->kv_wlen = (uint64_t)m->gf.map_size;   // the copy holds the whole file
            return true;
        }
        {
            // say what was asked for and what the device allows — the RAM
            // warning two lines below this in a load gives numbers, and a
            // bare "allocation failed" gives a scheduler nothing to reason
            // with (16 GB-Mac field report, 2026-08-05)
            char why[192];
            uint64_t ws = dev.recommendedMaxWorkingSetSize;
            // Name BOTH limits: a message quoting only the working set reads
            // as self-contradictory whenever maxBufferLength is what refused
            // the allocation, and that is the common case (it is 0.75x the
            // working set). A field report spent its entire run trying to
            // reconcile "10.3 requested, 12.7 limit, failed".
            uint64_t mb = (uint64_t)dev.maxBufferLength;
            snprintf(why, sizeof why,
                     "weight buffer allocation: %.1f GB requested; device max "
                     "single buffer %.1f GB, working set %.1f GB%s",
                     wlen / 1e9, mb / 1e9, ws / 1e9,
                     (uint64_t)wlen > mb ? " — exceeds the per-buffer limit"
                     : ((uint64_t)wlen > ws ? " — exceeds the working set" : ""));
            return gpu_init_fail(m, g, nil, why);
        }
    }
    // R3.68: what a KV grow charges for the weights is what the device holds:
    // the wraps made (every part of a multi-part file, a split's prefix, and
    // never the host-only tables, which the wraps cut around), or the whole
    // file when the wrap failed and it was copied (above). codex's reads of PR
    // G: a multi-part file was charged one part, and a copied split its prefix.
    g->kv_wlen = 0;
    for (int i = 0; i < g->n_wbuf; i++) g->kv_wlen += g->wbuf_end[i] - g->wbuf_base[i];
    return true;
}

// The KV cache, the per-column scratch and the decode attention partials.
// A recurrent model's two state arrays, as model.c allocates them: the conv
// window [slot][conv_kernel - 1][conv_dim] and the heads' state
// [slot][heads][head width][qwen35: head width, Mamba-2: d_state], one slot
// per recurrent layer (model_rec_slot, R3.47).
static void metal_dn_state_bytes(const model_t *m, size_t *conv, size_t *state) {
    int hv = m->ssm.v_heads ? m->ssm.inner / m->ssm.v_heads : 0;   // LFM2: the ring alone
    *conv = sizeof(float) * model_rec_count(m) * (size_t)(m->ssm.conv_kernel - 1) *
            (size_t)(2 * m->ssm.state * m->ssm.groups + m->ssm.inner);
    *state = sizeof(float) * model_rec_count(m) * (size_t)m->ssm.v_heads * hv *
             (size_t)(m->qwen35 ? hv : m->ssm.state);
}

// A shared-storage buffer of n bytes (the caller owns it).
static id<MTLBuffer> new_shared_buf(id<MTLDevice> dev, size_t n) {
    return [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
}

static uint8_t *metal_kv_host_alloc(size_t bytes, size_t *len) {
    size_t pg = (size_t)vm_page_size;
    *len = (bytes ? bytes : 1) + pg - 1;
    *len = *len / pg * pg;
    vm_address_t a = 0;
    if (vm_allocate(mach_task_self(), &a, *len, VM_FLAGS_ANYWHERE) != KERN_SUCCESS) return NULL;
    atomic_fetch_add(&kv_host_live, 1);
    atomic_fetch_add(&kv_host_live_bytes, (long)*len);
    atomic_fetch_add(&kv_host_made, 1);
    return (uint8_t *)a;   // zero-filled on demand: untouched rows are never resident
}

static bool metal_alloc_state(model_t *m, gpu_t *g, id<MTLDevice> dev) {
    size_t k_bytes = model_k_boundary_bytes(m, metal_nl(m));
    size_t v_bytes = model_v_boundary_bytes(m, metal_nl(m));
    // R3.68: one host allocation per cache, as the CPU path has, and the first
    // step of rows mapped for the device; a forward grows the rest as it needs
    g->kv_host_k = metal_kv_host_alloc(k_bytes, &g->kv_host_k_len);
    g->kv_v_shared = model_kv_v_shared(m);
    if (g->kv_v_shared) {
        g->kv_host_v = g->kv_host_k;
        g->kv_host_v_len = g->kv_host_k_len;
    } else
        g->kv_host_v = metal_kv_host_alloc(v_bytes, &g->kv_host_v_len);
    if (!g->kv_host_k || !g->kv_host_v)
        return gpu_init_fail(m, g, nil, "KV host allocation");
    g->kv_step = metal_kv_step_rows();
    g->kv_skip_grow = getenv("RUNNER_TEST_METAL_KV_SKIP_GROW") != NULL;
    if (!metal_kv_map(g, m, g->kv_step < m->n_ctx ? g->kv_step : m->n_ctx))
        return gpu_init_fail(m, g, nil, "KV buffer allocation");
    if (metal_init_injected("after-kv"))
        return gpu_init_fail(m, g, nil, "injected post-KV allocation failure");

    // Per-column scratch (x, xb, xb2, q, kt, vt, hb, hb2, att, logits, the
    // E-series PLE slices and the attention output gate) through the same
    // function a prompt batch widens it with, so the two cannot list different
    // buffers. g->batch_cap is still 0 from the calloc, so this allocates.
    if (!metal_ensure_batch(g, m, 1))
        return gpu_init_fail(m, g, nil, "batch scratch allocation");
    if (metal_recurrent(m)) {
        // the recurrent state, taken over from the host in metal_publish
        size_t cb, sb;
        metal_dn_state_bytes(m, &cb, &sb);
        g->dn_conv  = new_shared_buf(dev, cb ? cb : 4);
        g->dn_state = new_shared_buf(dev, sb ? sb : 4);
        if (!metal_buffer_ok(g->dn_conv) || !metal_buffer_ok(g->dn_state))
            return gpu_init_fail(m, g, nil, "recurrent state allocation");
    }
    g->dummy  = new_shared_buf(dev, 4);
    // Chunked decode attention partials: one (max, sum, hd-vector) per (head,
    // chunk), no batch dimension (the split runs at n == 1 only), so sized
    // here: metal_ensure_batch returns early for single-token sessions.
    g->att_acc = new_shared_buf(dev, sizeof(float) * (size_t)m->n_head *
                        METAL_ATTN_MAX_CHUNKS * (size_t)model_head_dim(m, 0));
    g->att_ms  = new_shared_buf(dev, sizeof(float) * (size_t)m->n_head *
                        METAL_ATTN_MAX_CHUNKS * 2);
    if (!metal_buffer_ok(g->dummy) ||
        !metal_buffer_ok(g->att_acc) || !metal_buffer_ok(g->att_ms))
        return gpu_init_fail(m, g, nil, "scratch buffer allocation");
    return true;
}

// The norm weights, biases and other small constants, per model and per
// layer, copied into device buffers.
static bool metal_upload_constants(model_t *m, gpu_t *g, id<MTLDevice> dev) {
    // Q-bias width off the per-layer MAXIMUM: gemma4 varies q width per layer,
    // and a global-scalar size would overrun on the widest one. The per-column
    // scratch takes the same maxima inside metal_ensure_batch().
    int q_dim = m->n_head * m->head_dim;
    for (int l = 0; l < metal_nl(m); l++)
        if (model_q_dim(m, l) > q_dim) q_dim = model_q_dim(m, l);
    g->moe_renorm = m->expert_norm_w ? 1 : 0;
    g->moe_gating = m->expert_gating == EXPERT_GATE_SIGMOID ? 1 : 0;
    g->moe_wscale = m->expert_w_scale;
    g->inv_freq = f32_buf(dev, m->rope_inv_freq, m->rope_dim / 2);
    g->inv_freq_local = f32_buf(dev, m->rope_inv_freq_local,
                                m->rope_dim_local / 2);
    g->layernorm = m->norm_layernorm;
    g->out_norm = g->layernorm ? norm_pair_buf(dev, m->out_norm_w, m->out_norm_b, m->n_embd)
                               : f32_buf(dev, m->out_norm_w, m->n_embd);
    g->norm_embd = m->n_embd;
    g->norm_groups = m->norm_groups > 1 ? m->norm_groups : 1;
    if (m->n_suppress > 0)
        g->suppress = [dev newBufferWithBytes:m->suppress
                                       length:(size_t)m->n_suppress * sizeof(int32_t)
                                      options:MTLResourceStorageModeShared];
    if (!metal_buffer_ok(g->inv_freq) || !metal_buffer_ok(g->out_norm) ||
        (m->rope_inv_freq_local && !metal_buffer_ok(g->inv_freq_local)) ||
        (m->n_suppress > 0 && !metal_buffer_ok(g->suppress)))
        return gpu_init_fail(m, g, nil, "shared constant allocation");
    bool tables = true;
#define X(t) tables = (g->t = calloc((size_t)metal_nl(m), sizeof(id))) != NULL && tables;
    METAL_LAYER_TABLES(X)
#undef X
    if (!tables) return gpu_init_fail(m, g, nil, "per-layer table allocation");
// g->t[l] from `src`, checked where it is made (layer_const)
#define LC(t, src, n, need) layer_const(dev, &g->t[l], #t, src, n, need)
    for (int l = 0; l < metal_nl(m); l++) {
        layer_t *ly = &m->layers[l];
        if (ly->exp_probs_b && !LC(selb, ly->exp_probs_b, (size_t)ly->n_expert, LC_REQUIRED))
            return gpu_init_fail(m, g, nil, "MoE selection bias allocation");
        if (m->deepseek2) {
            const int r = m->mla_kv_lora, kvw = m->mla_qk - m->rope_dim + m->mla_v_dim;
            if (!LC(mla_kvn, ly->kv_a_norm_w, (size_t)r, LC_REQUIRED) ||
                (m->mla_absorb && !LC(mla_kvb, ly->mla_kvb, (size_t)m->n_head * kvw * r, LC_REQUIRED)))
                return gpu_init_fail(m, g, nil, "multi-head latent attention constant allocation");
        }
        if (m->qwen35 && ly->recurrent) {
            int nh = m->ssm.v_heads, hv = m->ssm.inner / nh;
            int convdim = 2 * m->ssm.state * m->ssm.groups + m->ssm.inner;
            if (!LC(dn_cw, ly->ssm_conv_w, (size_t)convdim * m->ssm.conv_kernel, LC_REQUIRED) ||
                !LC(dn_dt, ly->ssm_dt, nh, LC_REQUIRED) ||
                !LC(dn_A, ly->ssm_a, nh, LC_REQUIRED) ||
                !LC(dn_nw, ly->ssm_norm_w, hv, LC_REQUIRED))
                return gpu_init_fail(m, g, nil, "Gated DeltaNet constant allocation");
        }
        if ((m->granite_hybrid || m->nemotron_h) && ly->recurrent) {
            // the conv kernel dequantized once, row by row as the CPU's
            // serial core does, so both read the same values
            int nh = m->ssm.v_heads, K = m->ssm.conv_kernel;
            int conv_dim = m->ssm.inner + 2 * m->ssm.groups * m->ssm.state;
            float *cw = malloc(sizeof(float) * (size_t)conv_dim * K);
            if (!cw) return gpu_init_fail(m, g, nil, "Mamba-2 conv staging");
            size_t wrs = ggml_row_size(ly->ssm_conv->type, K);
            for (int c = 0; c < conv_dim; c++)
                dequant_row(ly->ssm_conv->type,
                            (const uint8_t *)ly->ssm_conv->data + (size_t)c * wrs,
                            cw + (size_t)c * K, K);
            bool ok = LC(dn_cw, cw, (size_t)conv_dim * K, LC_REQUIRED);
            free(cw);
            if (!ok ||
                !LC(dn_cb, ly->ssm_conv1d_b, conv_dim, LC_REQUIRED) ||
                !LC(dn_dt, ly->ssm_dt, nh, LC_REQUIRED) ||
                !LC(dn_A, ly->ssm_a, nh, LC_REQUIRED) ||
                !LC(dn_D, ly->ssm_d, nh, LC_REQUIRED) ||
                !LC(dn_nw, ly->ssm_norm_w, m->ssm.inner, LC_REQUIRED))
                return gpu_init_fail(m, g, nil, "Mamba-2 constant allocation");
        }
        if (m->lfm2 && ly->recurrent &&
            !LC(dn_cw, ly->ssm_conv_w, (size_t)m->ssm.inner * m->ssm.conv_kernel, LC_REQUIRED))
            return gpu_init_fail(m, g, nil, "LFM2 short-convolution constant allocation");
        int l_hd = model_head_dim(m, l);
        int l_q_dim = model_q_dim(m, l);
        int l_kv_dim = model_kv_dim(m, l);
        // a MoE layer's tables at ITS OWN expert count (a pruned file's layers differ; the model's count sizes
        // only the scratch), as CUDA uploads them
        const int l_ne = ly->n_expert > 0 ? ly->n_expert : m->n_expert;
        size_t exp_ff = (size_t)l_ne * (size_t)m->n_ff_exp;
        // a nemotron_h block is one sublayer: its SSM and attention blocks
        // carry no FFN norm, its MLP blocks no mixer; an olmo2 block
        // (post_norm_only) has no pre-norms at all, only pan/pfn after
        bool ok;
        if (g->layernorm) {
            if (!ly->attn_norm_w || !ly->ffn_norm_w || metal_const_injected("attn_norm") ||
                metal_const_injected("ffn_norm"))
                return gpu_init_fail(m, g, nil, "LayerNorm constants");
            g->attn_norm[l] = norm_pair_buf(dev, ly->attn_norm_w, ly->attn_norm_b, m->n_embd);
            g->ffn_norm[l] = norm_pair_buf(dev, ly->ffn_norm_w, ly->ffn_norm_b, m->n_embd);
            ok = metal_buffer_ok(g->attn_norm[l]) && metal_buffer_ok(g->ffn_norm[l]);
        } else {
            ok = LC(attn_norm, ly->attn_norm_w, m->n_embd,
                    (ly->skip_mixer || m->post_norm_only) ? LC_IF_PRESENT : LC_REQUIRED) &&
                 LC(ffn_norm, ly->ffn_norm_w, m->n_embd,
                    (ly->skip_ffn || m->post_norm_only) ? LC_IF_PRESENT : LC_REQUIRED);
        }
        ok = ok && LC(bq, ly->bq, q_dim, LC_IF_PRESENT) &&
                  LC(bk, ly->bk, l_kv_dim, LC_IF_PRESENT) &&
                  LC(bv, ly->bv, l_kv_dim, LC_IF_PRESENT) &&
                  LC(bo, ly->bo, m->n_embd, LC_IF_PRESENT) &&
                  LC(qn, ly->qnorm_w, m->qk_norm_full ? l_q_dim : l_hd, LC_IF_PRESENT) &&
                  LC(kn, ly->knorm_w, m->qk_norm_full ? l_kv_dim : l_hd, LC_IF_PRESENT) &&
                  LC(sinks, ly->attn_sinks, m->n_head, LC_IF_PRESENT) &&
                  LC(pan, ly->post_attn_norm_w, m->n_embd, LC_IF_PRESENT) &&
                  LC(ppn, ly->ple_post_norm, m->n_embd, LC_IF_PRESENT) &&
                  LC(pfn, ly->post_ffn_norm_w, m->n_embd, LC_IF_PRESENT) &&
                  LC(gib, ly->ffn_gate_inp_b, l_ne, LC_IF_PRESENT) &&
                  LC(geb, ly->ffn_gate_exps_b, exp_ff, LC_IF_PRESENT) &&
                  LC(ueb, ly->ffn_up_exps_b, exp_ff, LC_IF_PRESENT) &&
                  LC(deb, ly->ffn_down_exps_b,
                     (size_t)l_ne * (size_t)m->n_embd, LC_IF_PRESENT);
        if (ok && ly->moe_gemma) {
            float *gs = malloc(sizeof(float) * (size_t)m->n_embd);
            if (!gs) return gpu_init_fail(m, g, nil, "Gemma router scale allocation");
            float inv = 1.0f / sqrtf((float)m->n_embd);
            for (int i = 0; i < m->n_embd; i++)
                gs[i] = (ly->gate_inp_scale ? ly->gate_inp_scale[i] : 1.0f) * inv;
            ok = LC(gpn1, ly->ffn_post_norm1_w, m->n_embd, LC_OR_ONES) &&
                 LC(gprn2, ly->ffn_pre_norm2_w, m->n_embd, LC_OR_ONES) &&
                 LC(gpn2, ly->ffn_post_norm2_w, m->n_embd, LC_OR_ONES) &&
                 LC(ggis, gs, m->n_embd, LC_REQUIRED) &&
                 LC(gdsc, ly->down_exps_scale, l_ne, LC_OR_ONES);
            free(gs);
        }
        if (!ok) return gpu_init_fail(m, g, nil, "per-layer buffer allocation");
    }
#undef LC
    return true;
}

// The backend handed to the model.
static void metal_publish(model_t *m, gpu_t *g, id<MTLDevice> dev, int gpu_K,
                          size_t wlen, uint64_t ws_limit) {
    // CPU batch prompt processing writes the same cache through these pointers,
    // but do not detach the malloc-owned cache until every Metal allocation has
    // succeeded. Any failure above falls back with the CPU KV still intact.
    // the one table's V is its K: the host freed (and now points) once
    if (m->vcache != m->kcache) free(m->vcache);
    free(m->kcache);
    m->kcache = (f16_t *)g->kv_host_k;
    m->vcache = (f16_t *)g->kv_host_v;
    g->kv_ws_limit = ws_limit;
    fprintf(stderr, "gpu: the KV cache grows with the context, %d rows at a time (%d of %d "
            "mapped); a grow that does not fit in RAM continues on the CPU\n",
            g->kv_step, g->kv_mapped, m->n_ctx);
    if (metal_recurrent(m) && g->dn_conv && g->dn_state && !m->ssm_state_backend) {
        // the same hand-over for the recurrent state: the host's fold (zero at
        // load, or a restored one) moves into the buffers the kernels update,
        // and every host path (snapshot, blob, keep, restore) keeps reading
        // and writing it through the same two pointers
        size_t cb, sb;
        metal_dn_state_bytes(m, &cb, &sb);
        memcpy(g->dn_conv.contents, m->ssm_conv_state, cb);
        if (sb) memcpy(g->dn_state.contents, m->ssm_state_mem, sb);
        free(m->ssm_conv_state); free(m->ssm_state_mem);
        m->ssm_conv_state = (float *)g->dn_conv.contents;
        m->ssm_state_mem = (float *)g->dn_state.contents;
        m->ssm_state_backend = true;
    }
    m->kv_owner = KV_OWNER_GPU_BACKEND;
    m->gpu = g;
    m->gpu_owner = g;
    // The fast Q4_K decode matvec's default covers dense models: its D1 rows
    // are dense (Llama-3.2-3B, Qwen2.5-1.5B), and D1 is held as written for
    // MoE families, where routing flips decide the mean (owner, 2026-10-23).
    // A MoE model keeps the identity kernel unless RUNNER_METAL_MV=1.
    g->mv_q4k_default = m->n_expert <= 0;
    // K layers on the device. Full offload (K == n_layer) returns logits and
    // never reaches the CPU loop; a partial split leaves the boundary
    // activation in the host x buffer and the CPU finishes from layer K.
    // Setting this wrong in either direction is silent: too high and the
    // dispatcher asks for logits the device never computed, too low and every
    // layer is re-run on the CPU, discarding the GPU's work.
    m->gpu_layers = gpu_K;
    fprintf(stderr, "gpu: Metal backend on %s%s\n", dev.name.UTF8String,
            g->weights_copied ? " (weights copied)" : " (zero-copy weights)");
    if (gpu_K < m->n_layer)
        fprintf(stderr, "gpu: partial offload — %d of %d layers on the GPU "
                "(%.1f GB wrapped of %.1f GB; working set %.1f GB). The "
                "remaining %d run on the CPU.\n",
                gpu_K, m->n_layer, wlen / 1e9, m->gf.map_size / 1e9,
                ws_limit / 1e9, m->n_layer - gpu_K);
}

// The device head's own state, once the split is known: a full split with a bound one-stream head (its block's tables
// and KV region were made with the backbone's: metal_nl). Its three norms as constants, staging for a drain's tile of
// 64 pairs, its logits apart from the trunk's, and the rows buffer. Anything missing leaves the head off:
// gpu_mtp_bound is false, model_mtp_ready with it, and an explicit draft request fails closed as before.
// The device head's buffers per slot, as metal_mtp_init makes them: staging for a drain's tile (64 pairs of embedding
// and h rows), the concatenated rows, its logits, its three norms, and the host rows buffer the trunk's rows go to
size_t gpu_metal_mtp_workspace_bytes(int n_embd, int n_vocab, int n_batch) {
    const size_t E = (size_t)n_embd;
    return sizeof(float) * (2 * 64 * E + 64 * 2 * E + (size_t)n_vocab + 3 * E + (size_t)n_batch * E);
}

static void metal_mtp_init(model_t *m, gpu_t *g, id<MTLDevice> dev, int gpu_K) {
    g->mtp = false;
    if (metal_nl(m) == m->n_layer || gpu_K < m->n_layer) return;
    if (g->layernorm || g->norm_groups > 1) {   // the head's norms are plain RMSNorms (model.c mtp_inputs, mtp_head)
        fprintf(stderr, "gpu: the MTP head is not on the metal backend for this norm layout; drafts from it are off\n");
        return;
    }
    const size_t E = (size_t)m->n_embd;
    g->mtp_enorm = f32_buf(dev, m->mtp_enorm_w, E);
    g->mtp_hnorm = f32_buf(dev, m->mtp_hnorm_w, E);
    g->mtp_hdnorm = f32_buf(dev, m->mtp_head_norm_w ? m->mtp_head_norm_w : m->out_norm_w, E);
    g->mtp_in = new_f32_scratch(dev, 2 * 64 * E);
    g->mtp_cat = new_f32_scratch(dev, 64 * 2 * E);
    g->mtp_logits = new_f32_scratch(dev, (size_t)m->n_vocab);
    g->mtp_rows = calloc((size_t)m->n_batch * E, sizeof(float));
    g->mtp = metal_buffer_ok(g->mtp_enorm) && metal_buffer_ok(g->mtp_hnorm) && metal_buffer_ok(g->mtp_hdnorm) &&
             metal_buffer_ok(g->mtp_in) && metal_buffer_ok(g->mtp_cat) && metal_buffer_ok(g->mtp_logits) &&
             g->mtp_rows != NULL;
    if (!g->mtp) {
        fprintf(stderr, "gpu: the MTP head's device buffers could not be made; drafts from it are off\n");
        return;
    }
    if (getenv("RUNNER_DEBUG_VRAM"))   // what was allocated, beside the fit's estimate (metal_mtp_workspace_bytes)
        fprintf(stderr, "Metal MTP head workspace: %zu bytes per slot\n",
                (size_t)(g->mtp_in.length + g->mtp_cat.length + g->mtp_logits.length + g->mtp_enorm.length +
                         g->mtp_hnorm.length + g->mtp_hdnorm.length) + sizeof(float) * (size_t)m->n_batch * E);
}

// R22.11 PR 3a: the backend's answer to "would you take this model", from the admission gpu_init itself makes
// (metal_admit, every refusal that needs no device), opening no device; quiet unless `say`
bool gpu_takes(const model_t *m, bool say) {
    @autoreleasepool {
    admit_quiet = !say;
    bool ok = metal_admit((model_t *)m);   // it only reads the model: it writes no field
    admit_quiet = false;
    return ok;
    }
}

bool gpu_init(model_t *m) {
    @autoreleasepool {
    // A split GGUF has one mapping per part. The weight wraps are keyed by
    // HOST ADDRESS (not file offset), so each part's mapping gets its own
    // tensor-boundary wraps and a multi-part set takes a full offload like a
    // single file. What the separate mappings cannot express is a partial
    // LAYER split: the prefix arithmetic in metal_fit_layers is file-offset
    // arithmetic over one mapping, so that case refuses to CPU below rather
    // than guessing.
    if (!metal_admit(m)) return false;
    id<MTLLibrary> lib = nil;
    gpu_t *g = metal_open(&lib);
    if (!g) return false;
    id<MTLDevice> dev = g->dev;
    metal_make_pipelines(g, dev, lib);
    [lib release];
    lib = nil;
    if (!metal_check_pipelines(m, g)) return false;
    size_t page = 16384;
    int gpu_K;
    size_t wlen;
    uint64_t ws_limit;
    char reason[384];
    if (!metal_choose_split(m, dev, page, &gpu_K, &wlen, &ws_limit, reason, sizeof reason))
        return gpu_init_fail(m, g, nil, reason);
    if (metal_recurrent(m) && gpu_K < m->n_layer) {
        // a split's host suffix would fold the state the device prefix also
        // folds, through a seam no gate has measured
        fprintf(stderr, "gpu: '%s' fits only %d of %d layers on the metal backend; "
                "a partial split is not served — using CPU\n", m->arch, gpu_K, m->n_layer);
        gpu_release_state(g, metal_nl(m));
        return false;
    }
    if (!metal_place_weights(m, g, dev, wlen, page)) return false;
    metal_twin_shape_probe(g, m);
    g->kv_layers = gpu_K == m->n_layer ? metal_nl(m) : gpu_K;   // a head's block region on a full split
    if (!metal_alloc_state(m, g, dev)) return false;
    if (m->kv_tap && m->kv_tap->buf) {   // R6.161.1 test seam: the harness's buffer, page-aligned
        size_t tb = (size_t)m->n_layer * (size_t)m->kv_tap->n_pos * 2u * (size_t)m->kv_tap->stride * sizeof(float);
        tb = (tb + 16383) & ~(size_t)16383;
        g->tapbuf = [dev newBufferWithBytesNoCopy:m->kv_tap->buf length:tb
                                          options:MTLResourceStorageModeShared deallocator:nil];
        if (!g->tapbuf) return gpu_init_fail(m, g, nil, "the KV tap buffer (a test seam) could not be wrapped");
    }
    if (!metal_upload_constants(m, g, dev)) return false;
    metal_publish(m, g, dev, gpu_K, wlen, ws_limit);
    metal_mtp_init(m, g, dev, gpu_K);
    return true;
    }
}

// ---------------------------------------------------------------- encoding

// ------------------------------------------------------- dispatch census
// Counts dispatches by kind, so a prefill census at two batch sizes shows which
// kinds scale with n (collapsed) and which do not (batched); throughput cannot.
// Printed under RUNNER_METAL_STATS but always counted (a branch costs more than
// the add), atomically, since parallel slots encode at once.
static struct {
    _Atomic unsigned long mm, mv, mvf, rmsnorm, qknorm, headnorm, rope, store,
                          attn, attn_chunk, elem, moe, ple;
    // KV bytes an attention dispatch will read, accumulated for DECODE only
    // (n == 1), split by whether the layer slides. Decode-only because at
    // n > 1 each column attends over its own growing range and a single
    // `pos` does not describe the read; counting prefill here would produce
    // an underestimate that looks authoritative.
    _Atomic unsigned long long kv_global, kv_swa;
    _Atomic unsigned long      kv_layers_global, kv_layers_swa;
    // `ah` (the per-head attention scores) is device memory the decode kernel
    // round-trips ~4x per head over the attended span (write, max scan,
    // exp-sum, weighted read). Counted here so "is the scores buffer worth
    // moving to threadgroup memory" is a measurement, not the plan's
    // arithmetic — same decode-only framing as the KV bytes above.
    _Atomic unsigned long long scores_bytes;
} g_disp;

static void enc_norm_n(gpu_t *g, id<MTLComputeCommandEncoder> e, bool layernorm,
                          id<MTLBuffer> x, NSUInteger x_off,
                          id<MTLBuffer> y, NSUInteger y_off, id<MTLBuffer> w,
                          int n, float eps,
                          int n_col, int x_stride, int y_stride) {
    // k2-horizon: a norm over the hidden vector normalises its groups' slices apart (model.c's xnorm rule: the width
    // is the hidden size), one threadgroup per (column, group); otherwise one group, the kernel as it always ran
    const int groups = g->norm_groups > 1 && n == g->norm_embd ? g->norm_groups : 1;
    norm_args a = { n / groups, x_stride, y_stride, eps };
    [e setComputePipelineState:layernorm ? g->p_layernorm : g->p_rmsnorm];
    [e setBuffer:x offset:x_off atIndex:0];
    [e setBuffer:y offset:y_off atIndex:1];
    [e setBuffer:w offset:0 atIndex:2];
    [e setBytes:&a length:sizeof(a) atIndex:3];
    g_disp.rmsnorm++;
    [e dispatchThreadgroups:MTLSizeMake(n_col, groups, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// A block can also carry RMSNorms on the attention projections and
// branch outputs. Their buffers contain weights only, even on StableLM.
static void enc_rmsnorm_n(gpu_t *g, id<MTLComputeCommandEncoder> e,
                          id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> y, NSUInteger y_off,
                          id<MTLBuffer> w, int n, float eps, int n_col, int x_stride, int y_stride) {
    enc_norm_n(g, e, false, x, x_off, y, y_off, w, n, eps, n_col, x_stride, y_stride);
}

static void enc_xnorm_n(gpu_t *g, id<MTLComputeCommandEncoder> e,
                        id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> y, NSUInteger y_off,
                        id<MTLBuffer> w, int n, float eps, int n_col, int x_stride, int y_stride) {
    enc_norm_n(g, e, g->layernorm, x, x_off, y, y_off, w, n, eps, n_col, x_stride, y_stride);
}

// Decode fusion F2: residual add + the following rmsnorm, one dispatch.
// Byte-identical to k_add then k_rmsnorm (same strided sum, same tree).
static void enc_add_xnorm(gpu_t *g, id<MTLComputeCommandEncoder> e,
                            id<MTLBuffer> x, id<MTLBuffer> d,
                            id<MTLBuffer> y, id<MTLBuffer> w,
                            int n, float eps) {
    // k2-horizon: each group's slice added and normalised by its own threadgroup (the slices are independent)
    const int groups = g->norm_groups > 1 && n == g->norm_embd ? g->norm_groups : 1;
    add_norm_args a = { n / groups, eps };
    [e setComputePipelineState:g->layernorm ? g->p_add_layernorm : g->p_add_rmsnorm];
    [e setBuffer:x offset:0 atIndex:0];
    [e setBuffer:d offset:0 atIndex:1];
    [e setBuffer:y offset:0 atIndex:2];
    [e setBuffer:w offset:0 atIndex:3];
    [e setBytes:&a length:sizeof(a) atIndex:4];
    g_disp.rmsnorm++;
    [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_xnorm(gpu_t *g, id<MTLComputeCommandEncoder> e,
                        id<MTLBuffer> x, NSUInteger x_off,
                        id<MTLBuffer> y, NSUInteger y_off, id<MTLBuffer> w,
                        int n, float eps) {
    enc_xnorm_n(g, e, x, x_off, y, y_off, w, n, eps, 1, n, n);
}

// RUNNER_METAL_BATCH_TILES=1 (R3.24 (b), opt-in by owner decision
// 2026-11-01): the decode microbatch's weight products take the prefill GEMM
// tiles instead of the multi-column identity matvec. The tiles sum in another
// order, so a slot's tokens are no longer its solo decode's bits: a
// tolerance-class route with its own D1 rows, off by default, and named in the
// route detail (micro=tiles) so a receipt says which ran.
static bool metal_batch_tiles_on(void) {
    static _Atomic int v = -1;
    if (v < 0) {
        const char *s = getenv("RUNNER_METAL_BATCH_TILES");
        v = s && *s && strcmp(s, "0") && strcmp(s, "off");
    }
    return v;
}

// n_col columns in one dispatch (the MV macros in kernels.metal): the weight
// row stays in cache after the first column; bit-identical to n_col enc_mv calls.
// A multi-column twin (k_mvfc_q4_K, p_mvc) takes the columns when it built and
// passed metal_mvc_self_test; without one, the one-column kernel walks them.
// Columns per threadgroup in the batched matmul, tunable without a rebuild.
static int metal_col_tile(void) {
    static _Atomic int v = -1;
    if (v < 0) {
        const char *s = getenv("RUNNER_METAL_COL_TILE");
        int t = s && *s ? atoi(s) : 8;
        v = t < 1 ? 1 : t;   // one store: another slot never reads a tile of 0
    }
    return v;
}

static void enc_mv_cols(gpu_t *g, id<MTLComputeCommandEncoder> e,
                        gguf_tensor *w, id<MTLBuffer> x, NSUInteger x_off,
                        id<MTLBuffer> y, NSUInteger y_off,
                        int n_in, int n_out, id<MTLBuffer> bias,
                        int n_col, int x_stride, int y_stride, bool decode);
static bool enc_mm_tiles(gpu_t *g, id<MTLComputeCommandEncoder> e,
                         gguf_tensor *w, id<MTLBuffer> x, NSUInteger x_off,
                         id<MTLBuffer> y, NSUInteger y_off,
                         int n_in, int n_out, id<MTLBuffer> bias,
                         int n_col, int x_stride, int y_stride);

// The per-column scale buffer for the tiled GEMMs, grown to the batch on
// demand (a buffer allocation is not an encoder operation, so growing it
// mid-encode is fine; it only grows). false leaves the dense tile's caller
// on the matvec path and an expert tensor on the f32-staged tile
// (moe_mm_pick).
static bool metal_ensure_xsc(gpu_t *g, int n_col) {
    if (metal_const_injected("xsc")) return false;
    if (g->xsc && n_col <= g->xsc_cap) return true;
    id<MTLBuffer> nb = new_f32_scratch(g->dev, (size_t)(n_col < 64 ? 64 : n_col));
    if (!nb) return false;
    if (g->xsc) [g->xsc release];
    g->xsc = nb;
    g->xsc_cap = n_col < 64 ? 64 : n_col;
    return true;
}

static void enc_mv_n_raw(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                         gguf_tensor *w, id<MTLBuffer> x, NSUInteger x_off,
                         id<MTLBuffer> y, NSUInteger y_off,
                         int n_in, int n_out, id<MTLBuffer> bias,
                         int n_col, int x_stride, int y_stride);
static void enc_elem_n(gpu_t *g, id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, id<MTLBuffer> a,
                       NSUInteger a_off, id<MTLBuffer> b, NSUInteger b_off, int n, int n_col, int a_stride,
                       int b_stride);

static void enc_scale_n(gpu_t *g, id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, NSUInteger x_off,
                        int n, float scale, int n_col, int stride);

// Match mv_rows: multiply the completed dot by the companion before adding bias.
static void enc_mv_n(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                     gguf_tensor *w, id<MTLBuffer> x, NSUInteger x_off,
                     id<MTLBuffer> y, NSUInteger y_off,
                     int n_in, int n_out, id<MTLBuffer> bias,
                     int n_col, int x_stride, int y_stride) {
    if (w->scale == 1.0f) {
        enc_mv_n_raw(g, e, m, w, x, x_off, y, y_off, n_in, n_out, bias, n_col, x_stride, y_stride);
        return;
    }
    enc_mv_n_raw(g, e, m, w, x, x_off, y, y_off, n_in, n_out, nil, n_col, x_stride, y_stride);
    enc_scale_n(g, e, y, y_off, n_out, w->scale, n_col, y_stride);
    if (bias) enc_elem_n(g, e, g->p_add, y, y_off, bias, 0, n_out, n_col, y_stride, 0);
}

static void enc_mv_n_raw(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                         gguf_tensor *w, id<MTLBuffer> x, NSUInteger x_off,
                         id<MTLBuffer> y, NSUInteger y_off,
                         int n_in, int n_out, id<MTLBuffer> bias,
                         int n_col, int x_stride, int y_stride) {
    // The narrowest batches (2 and 3 columns) take the multi-column IDENTITY
    // matvec, not GEMM tiles that are mostly padding; 4 and up take the tiles.
    // Only prompt chunks and scoring reach this, none held to a solo step's
    // bits (measured: docs/metal-tuning-evidence.md).
    if (n_col > 1 && n_col <= 3) {
        enc_mv_cols(g, e, w, x, x_off, y, y_off, n_in, n_out, bias,
                    n_col, x_stride, y_stride, false);
        return;
    }
    if (n_col > 1 && enc_mm_tiles(g, e, w, x, x_off, y, y_off, n_in, n_out,
                                  bias, n_col, x_stride, y_stride))
        return;
    enc_mv_cols(g, e, w, x, x_off, y, y_off, n_in, n_out, bias,
                n_col, x_stride, y_stride, n_col == 1);
}

// The GEMM tiles of enc_mv_n: the Metal 4 tensor GEMM where it admitted the
// weight type, else the simdgroup tile. Returns false, encoding nothing, when
// neither takes this weight and shape. Tolerance-class against the matvec (a
// different summation order), so the decode microbatch reaches it only under
// its opt-in (metal_batch_tiles_on).
static bool enc_mm_tiles(gpu_t *g, id<MTLComputeCommandEncoder> e,
                         gguf_tensor *w, id<MTLBuffer> x, NSUInteger x_off,
                         id<MTLBuffer> y, NSUInteger y_off,
                         int n_in, int n_out, id<MTLBuffer> bias,
                         int n_col, int x_stride, int y_stride) {
    // Tiled GEMM when this is a real batch, a kernel exists for the weight
    // type and the input is a width the tile steps whole (metal_mm_width_ok).
    if (metal_mm_on() && g->p_mm[w->type] && metal_mm_width_ok(w->type, n_in) &&
        metal_ensure_xsc(g, n_col)) {
        // Per-column max|x| first (k_colabsmax into g->xsc), then the tile:
        // the GEMM stages its activation tile scaled by it and scales the
        // product back, so an activation outlier past half's range (a
        // recorded exposure since the CUDA kernels met one, 2026-09-14) is
        // a finite operand here too. Gated by test-tc-overflow on Darwin.
        [e setComputePipelineState:g->p_colabsmax];
        [e setBuffer:x offset:x_off atIndex:0];
        [e setBuffer:g->xsc offset:0 atIndex:1];
        [e setBytes:&n_in length:sizeof n_in atIndex:2];
        [e setBytes:&x_stride length:sizeof x_stride atIndex:3];
        [e setBytes:&n_col length:sizeof n_col atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n_col, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e setComputePipelineState:g->p_mm[w->type]];
        mm_args ma = { n_in, n_out, n_col,
                       metal_bind_weights(g, e,
                           (uint64_t)(uintptr_t)w->data,
                           w->nbytes),
                       bias != nil, x_stride, y_stride };
        [e setBuffer:x offset:x_off atIndex:1];
        [e setBuffer:y offset:y_off atIndex:2];
        [e setBytes:&ma length:sizeof(ma) atIndex:3];
        [e setBuffer:bias ? bias : g->dummy offset:0 atIndex:4];
        [e setBuffer:g->xsc offset:0 atIndex:5];
        // MM_TILE_M/MM_TILE_N mirror MM_TM/MM_TN in kernels.metal -- this file
        // cannot see that #define (the shader is compiled from an embedded
        // source string at runtime, not by clang alongside this file), so the
        // two are kept in step by hand, the same way mv_args/mm_args already
        // are (see the struct comment above).
        enum { MM_TILE_M = 64, MM_TILE_N = 32 };
        g_disp.mm++;
        count_tc_dispatch(w->type);
        [e dispatchThreadgroups:MTLSizeMake((n_out + MM_TILE_M - 1) / MM_TILE_M,
                                            (n_col + MM_TILE_N - 1) / MM_TILE_N, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }
    return false;
}

// The identity matvec tail of enc_mv_n, callable directly: microbatch decode
// must stay BIT-IDENTICAL to solo decode, so it never takes the mm/tensor
// branches (CUDA's enc_mv_batch keeps the same rule). `decode`: the columns are
// decode steps, where the fast matvec may run; a prefill batch keeps identity.
static void enc_mv_cols(gpu_t *g, id<MTLComputeCommandEncoder> e,
                        gguf_tensor *w, id<MTLBuffer> x, NSUInteger x_off,
                        id<MTLBuffer> y, NSUInteger y_off,
                        int n_in, int n_out, id<MTLBuffer> bias,
                        int n_col, int x_stride, int y_stride, bool decode) {
    int col_tile = metal_col_tile();
    if (col_tile > n_col) col_tile = n_col;
    mv_args a = { n_in, n_out, 0,
                  bias != nil, n_col, x_stride, y_stride, col_tile };
    // Fast decode matvec: decode columns only (one token, or the microbatch's
    // slots, whose columns must be the solo step's bits). A prefill batch that
    // lands here keeps the identity kernel: the fast kernel would put a
    // non-identity result on the PREFILL path, where the tolerance gate
    // (decode-only by construction) has never looked.
    id<MTLComputePipelineState> mv = g->p_mv[w->type];
    int rows_sg = 1;   // output rows a simdgroup computes
    if (decode && w->type == T_Q6_K && g->p_mvg_q6k && metal_q6k_mvg_for(g, n_in, n_out)) {
        mv = g->p_mvg_q6k;
        rows_sg = 4;   // MVG6_NR; several columns walk the one-column arithmetic
        g_mv_dispatches++;
        g_disp.mvf++;
    } else if (decode && w->type == T_Q4_K && g->p_mvg_q4k && metal_q4k_mvg_for(g, n_in)) {
        mv = g->p_mvg_q4k;
        rows_sg = 4;   // MVG_NR; several columns walk the one-column arithmetic
        g_mv_dispatches++;
        g_disp.mvf++;
    } else if (decode && metal_mv_fast_for(g, w->type, n_in) && g->p_mvf[w->type]) {
        mv = g->p_mvf[w->type];
        rows_sg = w->type == T_Q4_K ? 2 : 1;   // k_mvf_q4_K takes two rows
        // several decode columns of Q4_K: the twin that reads each block
        // once for the whole tile, each column still the one-column bits
        // (R3.24 (a); kernels.metal caps a tile at MVFC_COLS = 8)
        if (w->type == T_Q4_K && n_col > 1 && g->p_mvfc_q4k) {
            mv = g->p_mvfc_q4k;
            if (a.col_tile > 8) a.col_tile = col_tile = 8;
        }
        g_mv_dispatches++;
        g_disp.mvf++;
    } else if (n_col == 1 && g->p_mv2[w->type] && metal_mv2_on()) {
        // the two-row identity matvec, admitted by metal_mv2_self_test
        mv = g->p_mv2[w->type];
        rows_sg = 2;
        g_mv2_dispatches++;
        g_disp.mv++;
    } else {
        // several columns of an identity matvec: the twin that reads each
        // block once for the tile, each column its one-column bits (R3.24
        // (a), admitted by metal_mvc_self_test; MVFC_COLS = 8 a tile)
        if (n_col > 1 && g->p_mvc[w->type]) {
            mv = g->p_mvc[w->type];
            if (a.col_tile > 8) a.col_tile = col_tile = 8;
        }
        g_disp.mv++;
    }
    [e setComputePipelineState:mv];
    kd_count(g, mv);
    a.w_off = metal_bind_weights(g, e,
                  (uint64_t)(uintptr_t)w->data,
                  w->nbytes);
    [e setBuffer:x offset:x_off atIndex:1];
    [e setBuffer:y offset:y_off atIndex:2];
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:bias ? bias : g->dummy offset:0 atIndex:4];
    // 128 threads = 4 simdgroups = 4 rows per threadgroup (8 for the
    // two-row kernels)
    int tg_rows = 4 * rows_sg;
    [e dispatchThreadgroups:MTLSizeMake((n_out + tg_rows - 1) / tg_rows,
                                        (n_col + col_tile - 1) / col_tile, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_mv(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                   gguf_tensor *w, id<MTLBuffer> x, NSUInteger x_off,
                   id<MTLBuffer> y, NSUInteger y_off,
                   int n_in, int n_out, id<MTLBuffer> bias) {
    enc_mv_n(g, e, m, w, x, x_off, y, y_off, n_in, n_out, bias,
             1, n_in, n_out);
}

// A matvec whose every column must be a decode step's bits, over the n
// columns of a prompt batch: the MoE router and the gemma-4 MoE's shared
// branch, where a tolerance-class GEMM could flip a route. One dispatch
// carries the columns (enc_mv_cols under `decode`: the kernel a one-column
// step takes, or its column-inner twin, admitted only where it gives that
// kernel's bits), where there was one dispatch a column (R6.68.87).
static void enc_mv_decode_cols(gpu_t *g, id<MTLComputeCommandEncoder> e,
                               gguf_tensor *w, id<MTLBuffer> x, id<MTLBuffer> y,
                               int n_in, int n_out, id<MTLBuffer> bias,
                               int n_col, int x_stride, int y_stride) {
    enc_mv_cols(g, e, w, x, 0, y, 0, n_in, n_out, bias, n_col, x_stride, y_stride, true);
}

// n_col columns in one dispatch (grid.y), stride elements apart. Each
// (head, column) pair is an independent reduction, so this is bit-identical to
// n_col separate enc_qknorm calls -- see the kernel comment. It exists because
// the per-token encoding of this op was 50n of the 240n per-token dispatches
// measured in docs/metal-dispatch-census-2026-08-13.md.
static void enc_qknorm_n(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                         id<MTLBuffer> v, NSUInteger v_off, id<MTLBuffer> w,
                         int n_heads, int hd, int n_col, int stride) {
    float eps = m->rms_eps;
    [e setComputePipelineState:g->p_qknorm];
    [e setBuffer:v offset:v_off atIndex:0];
    [e setBuffer:w offset:0 atIndex:1];
    [e setBytes:&hd length:4 atIndex:2];
    [e setBytes:&eps length:4 atIndex:3];
    [e setBytes:&stride length:4 atIndex:4];
    g_disp.qknorm++;
    [e dispatchThreadgroups:MTLSizeMake(n_heads, n_col, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}


// Batched twin of enc_qknorm_n, same bit-identity argument. src and dst share
// one stride: the K and V staging buffers are both strided by kv_dim.
static void enc_headnorm_n(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                           id<MTLBuffer> src, NSUInteger src_off,
                           id<MTLBuffer> dst, NSUInteger dst_off,
                           id<MTLBuffer> w, int n_heads, int hd,
                           int n_col, int stride) {
    float eps = m->rms_eps;
    int has_weight = w != nil;
    [e setComputePipelineState:g->p_headnorm];
    [e setBuffer:src offset:src_off atIndex:0];
    [e setBuffer:dst offset:dst_off atIndex:1];
    [e setBuffer:w ? w : g->dummy offset:0 atIndex:2];
    [e setBytes:&hd length:4 atIndex:3];
    [e setBytes:&eps length:4 atIndex:4];
    [e setBytes:&has_weight length:4 atIndex:5];
    [e setBytes:&stride length:4 atIndex:6];
    g_disp.headnorm++;
    [e dispatchThreadgroups:MTLSizeMake(n_heads, n_col, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}


static void enc_rope_n(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                       id<MTLBuffer> v, NSUInteger v_off, int n_heads, int pos,
                       int layer, int n_col, int stride) {
    bool local = model_is_swa(m, layer);
    int hd = model_head_dim(m, layer);
    int rope_dim = model_rope_dim(m, layer);
    rope_args a = { hd, n_heads, rope_dim / 2, pos,
                    m->rope_neox, model_rope_mscale(m, layer), stride };
    [e setComputePipelineState:g->p_rope];
    [e setBuffer:v offset:v_off atIndex:0];
    [e setBuffer:(local && g->inv_freq_local) ? g->inv_freq_local : g->inv_freq
          offset:0 atIndex:1];
    [e setBytes:&a length:sizeof(a) atIndex:2];
    g_disp.rope++;
    [e dispatchThreads:MTLSizeMake(a.half_dim, n_heads, n_col)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}


// n_col columns in one dispatch (grid.y), a_stride/b_stride elements apart.
// Bit-identical to n_col separate calls -- every element was already
// independent, so only the encoding changes. See the kernel-family comment in
// kernels.metal for why this exists.
static void enc_elem_n(gpu_t *g, id<MTLComputeCommandEncoder> e,
                       id<MTLComputePipelineState> p,
                       id<MTLBuffer> a, NSUInteger a_off,
                       id<MTLBuffer> b, NSUInteger b_off, int n,
                       int n_col, int a_stride, int b_stride) {
    [e setComputePipelineState:p];
    [e setBuffer:a offset:a_off atIndex:0];
    [e setBuffer:b offset:b_off atIndex:1];
    [e setBytes:&n length:4 atIndex:2];
    [e setBytes:&a_stride length:4 atIndex:3];
    [e setBytes:&b_stride length:4 atIndex:4];
    g_disp.elem++;
    [e dispatchThreads:MTLSizeMake(n, n_col, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// spark2_5's per-head output gate over n columns: x[h*hd + d] *= sigmoid(g[h])
static void enc_head_sigmul_n(gpu_t *g, id<MTLComputeCommandEncoder> e,
                              id<MTLBuffer> x, id<MTLBuffer> gate, int n, int hd,
                              int n_col, int x_stride, int g_stride) {
    [e setComputePipelineState:g->p_head_sigmul];
    [e setBuffer:x offset:0 atIndex:0];
    [e setBuffer:gate offset:0 atIndex:1];
    [e setBytes:&n length:4 atIndex:2];
    [e setBytes:&x_stride length:4 atIndex:3];
    [e setBytes:&g_stride length:4 atIndex:4];
    [e setBytes:&hd length:4 atIndex:5];
    g_disp.elem++;
    [e dispatchThreads:MTLSizeMake(n, n_col, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// The dense FFN's gated activation for the model's ffn_act (admission keeps
// every other activation off the device).
static id<MTLComputePipelineState> metal_act_pipeline(gpu_t *g, const model_t *m) {
    return m->ffn_act == ACT_GELU     ? g->p_gelu
         : m->ffn_act == ACT_GELU_ERF ? g->p_gelu_erf
                                      : g->p_silu;
}

// Single column. Still used by the MoE FFN, which stays per-token because
// routing picks different experts per token.
static void enc_elem(gpu_t *g, id<MTLComputeCommandEncoder> e,
                     id<MTLComputePipelineState> p,
                     id<MTLBuffer> a, NSUInteger a_off,
                     id<MTLBuffer> b, NSUInteger b_off, int n) {
    enc_elem_n(g, e, p, a, a_off, b, b_off, n, 1, 0, 0);
}

static void enc_scale_n(gpu_t *g, id<MTLComputeCommandEncoder> e,
                        id<MTLBuffer> x, NSUInteger x_off,
                        int n, float scale, int n_col, int stride) {
    [e setComputePipelineState:g->p_scale];
    [e setBuffer:x offset:x_off atIndex:0];
    [e setBytes:&scale length:4 atIndex:1];
    [e setBytes:&n length:4 atIndex:2];
    [e setBytes:&stride length:4 atIndex:3];
    g_disp.elem++;
    [e dispatchThreads:MTLSizeMake(n, n_col, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_scale(gpu_t *g, id<MTLComputeCommandEncoder> e,
                      id<MTLBuffer> x, NSUInteger x_off,
                      int n, float scale) {
    enc_scale_n(g, e, x, x_off, n, scale, 1, 0);
}

// Head transforms (logit softcap / suppressed tokens) deliberately do NOT
// live on the backend: model_forward_batch applies them on the host for both
// the batched and the solo path, so the two cannot drift apart. A Metal-side
// copy existed here and double-applied the softcap.
// `col` is the first token's column in the forward (its position is
// g->route_pos + col), `layer` the MoE layer: the replay router's key.
static void enc_moe_route(gpu_t *g, id<MTLComputeCommandEncoder> e,
                          int ne, int used, int tokens,
                          NSUInteger logits_off, NSUInteger sel_off,
                          int layer, int col) {
    int ls = ne;
    // the router's options (kernels.metal moe_route_opts) and the layer's selection-only bias, if it has one
    id<MTLBuffer> selb = g->selb && layer >= 0 && g->selb[layer] ? g->selb[layer] : g->dummy;
    const moe_route_opts ro = { g->moe_renorm, g->moe_gating, selb != g->dummy, g->moe_wscale };
    [e setComputePipelineState:g->replay_tab ? g->p_moe_route_replay : g->p_moe_route];
    [e setBuffer:g->moe_logits offset:logits_off atIndex:0];
    [e setBuffer:g->moe_sel offset:sel_off atIndex:1];
    [e setBuffer:g->moe_selw offset:sel_off atIndex:2];
    [e setBytes:&ne length:4 atIndex:3];
    [e setBytes:&used length:4 atIndex:4];
    [e setBytes:&tokens length:4 atIndex:5];
    [e setBytes:&ls length:4 atIndex:6];
    if (g->replay_tab) {
        int pos0 = g->route_pos + col;
        [e setBuffer:g->replay_tab offset:0 atIndex:7];
        [e setBuffer:g->replay_cnt offset:0 atIndex:8];
        [e setBytes:&g->replay_npos length:4 atIndex:9];
        [e setBytes:&g->replay_nlayer length:4 atIndex:10];
        [e setBytes:&pos0 length:4 atIndex:11];
        [e setBytes:&layer length:4 atIndex:12];
        [e setBytes:&ro length:sizeof ro atIndex:13];
        [e setBuffer:selb offset:0 atIndex:14];
    } else {
        [e setBytes:&ro length:sizeof ro atIndex:7];
        [e setBuffer:selb offset:0 atIndex:8];
    }
    g_disp.moe++;
    [e dispatchThreads:MTLSizeMake(tokens, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// ne: the layer's experts (the copy's length); ne_max: the model's count, every layer's block in the trace buffer
static void enc_moe_trace_logits(gpu_t *g, id<MTLComputeCommandEncoder> e,
                                 int layer, int tokens, int ne, int ne_max) {
    if (!g->moe_trace_logits) return;
    int count = tokens * ne;
    [e setComputePipelineState:g->p_trace_copy];
    [e setBuffer:g->moe_logits offset:0 atIndex:0];
    [e setBuffer:g->moe_trace_logits
          offset:(NSUInteger)((size_t)layer * (size_t)tokens * (size_t)ne_max * sizeof(float))
          atIndex:1];
    [e setBytes:&count length:sizeof(count) atIndex:2];
    g_disp.moe++;
    [e dispatchThreads:MTLSizeMake(count, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_moe_mv(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                       gguf_tensor *base, uint64_t estride,
                       id<MTLBuffer> x, NSUInteger x_off,
                       id<MTLBuffer> y, NSUInteger y_off,
                       int n_in, int n_out, int nslots, int xs, int ys,
                       id<MTLBuffer> bias, int bias_stride,
                       NSUInteger sel_off, int slots_per_token) {
    (void)m;
    [e setComputePipelineState:g->p_moe_mv[base->type]];
    moe_args a = { n_in, n_out,
                   metal_bind_weights(g, e,
                       (uint64_t)(uintptr_t)base->data,
                       base->nbytes),
                   estride, xs, ys, bias != nil, bias_stride,
                   slots_per_token, nslots };
    [e setBuffer:x offset:x_off atIndex:1];
    [e setBuffer:y offset:y_off atIndex:2];
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:g->moe_sel offset:sel_off atIndex:4];
    [e setBuffer:bias ? bias : g->dummy offset:0 atIndex:5];
    g_disp.moe++;
    [e dispatchThreadgroups:MTLSizeMake((n_out + 3) / 4, nslots, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Group this layer's slots by expert: colmap gets the slot ids ordered by
// expert, eoff the per-expert [begin, end) offsets. One threadgroup; the
// buffers are hazard-tracked, so the mm dispatches below wait on it and the
// next layer's grouping waits on them.
static void enc_moe_group(gpu_t *g, id<MTLComputeCommandEncoder> e,
                          int ne, int nslots, NSUInteger sel_off) {
    [e setComputePipelineState:g->p_moe_group];
    [e setBuffer:g->moe_sel offset:sel_off atIndex:0];
    [e setBuffer:g->moe_colmap offset:0 atIndex:1];
    [e setBuffer:g->moe_eoff offset:0 atIndex:2];
    [e setBytes:&ne length:4 atIndex:3];
    [e setBytes:&nslots length:4 atIndex:4];
    g_disp.moe++;
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// The activation rows an expert tile reads: the tokens for gate and up (each
// token's row serves its slots_per_token slots), the slots for down (0).
static int moe_xrows(int nslots, int slots_per_token) {
    return slots_per_token ? nslots / slots_per_token : nslots;
}

// One expert tensor's grouped tile and the scale buffer it reads, chosen
// together: the half-staged twin reads max|x| from g->xsc, so it is taken only
// once that buffer holds this tensor's rows, else the f32 tile (logged once).
// pso nil: the per-slot matvec (no kernel, a partial tile step, no half twin).
typedef struct { id<MTLComputePipelineState> pso; bool half; } moe_mm_route;

static moe_mm_route moe_mm_pick(gpu_t *g, int mm_mode, uint32_t type, int n_in,
                                int nslots, int slots_per_token) {
    moe_mm_route r = { nil, false };
    if (!mm_mode || !metal_mm_width_ok(type, n_in)) return r;
    if (mm_mode == 2) {
        if (!g->p_moe_mmh[type]) return r;
        if (metal_ensure_xsc(g, moe_xrows(nslots, slots_per_token))) {
            r.pso = g->p_moe_mmh[type];
            r.half = true;
            return r;
        }
        static _Atomic bool told;   // any slot may get here first (compat.h)
        if (plat_once(&told))
            fprintf(stderr, "gpu: the half-staged expert tile's scale buffer could not "
                    "be made, so those experts take the f32-staged tile "
                    "(RUNNER_METAL_MOE_MM=half)\n");
    }
    r.pso = g->p_moe_mm[type];
    return r;
}

// Grouped simdgroup-MMA expert matmul: the dense k_mm tile shape over one
// expert's gathered token columns, grid z spanning experts. Column tiles
// beyond an expert's count exit on two int reads. Requires enc_moe_group to
// have run for this layer's sel window, and r from moe_mm_pick for these
// rows (g->xsc only grows, so it still holds them).
static void enc_moe_mm(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                       moe_mm_route r,
                       gguf_tensor *base, uint64_t estride,
                       id<MTLBuffer> x, id<MTLBuffer> y,
                       int n_in, int n_out, int nslots, int xs, int ys,
                       id<MTLBuffer> bias, int bias_stride,
                       int slots_per_token, int ne) {   // ne: the layer's experts, the grid's z
    enum { MM_TILE_M = 64, MM_TILE_N = 32 };   // mirrors MM_TM/MM_TN
    // The half-staged twins stage the activation rows scaled by their
    // max|x|: one k_colabsmax over the x rows into g->xsc first, before the
    // GEMM's own bindings (the pass uses buffer 0 for x, the GEMM for the
    // weights). The float-staged kernels ignore buffer 7 and get the dummy.
    int xrows = moe_xrows(nslots, slots_per_token);
    if (r.half) {
        [e setComputePipelineState:g->p_colabsmax];
        [e setBuffer:x offset:0 atIndex:0];
        [e setBuffer:g->xsc offset:0 atIndex:1];
        [e setBytes:&n_in length:sizeof n_in atIndex:2];
        [e setBytes:&xs length:sizeof xs atIndex:3];
        [e setBytes:&xrows length:sizeof xrows atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)xrows, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [e setComputePipelineState:r.pso];
    struct { int n_in, n_out; uint64_t w_off, estride;
             int xs, ys, has_bias, bias_stride, slots_per_token; } a = {
        n_in, n_out,
        metal_bind_weights(g, e, (uint64_t)(uintptr_t)base->data, base->nbytes),
        estride, xs, ys, bias != nil, bias_stride, slots_per_token };
    [e setBuffer:x offset:0 atIndex:1];
    [e setBuffer:y offset:0 atIndex:2];
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:bias ? bias : g->dummy offset:0 atIndex:4];
    [e setBuffer:g->moe_colmap offset:0 atIndex:5];
    [e setBuffer:g->moe_eoff offset:0 atIndex:6];
    [e setBuffer:r.half ? g->xsc : g->dummy offset:0 atIndex:7];
    g_disp.moe++;
    [e dispatchThreadgroups:MTLSizeMake((n_out + MM_TILE_M - 1) / MM_TILE_M,
                                        (nslots + MM_TILE_N - 1) / MM_TILE_N,
                                        ne)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_moe_actmul(gpu_t *g, id<MTLComputeCommandEncoder> e,
                           id<MTLBuffer> gbuf, NSUInteger goff,
                           id<MTLBuffer> ubuf, NSUInteger uoff,
                           int nff, int nslots, int gss, int uss, int act) {
    int args[4] = { nff, gss, uss, act };
    [e setComputePipelineState:g->p_moe_actmul];
    [e setBuffer:gbuf offset:goff atIndex:0];
    [e setBuffer:ubuf offset:uoff atIndex:1];
    [e setBytes:args length:sizeof(args) atIndex:2];
    g_disp.moe++;
    [e dispatchThreads:MTLSizeMake(nff, nslots, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_moe_sum(gpu_t *g, id<MTLComputeCommandEncoder> e,
                        id<MTLBuffer> out, NSUInteger out_off,
                        int n, int nslots, int es, id<MTLBuffer> dscale,
                        NSUInteger sel_off, int tokens, int out_stride,
                        int fuse_add) {
    int has_dscale = dscale != nil;
    [e setComputePipelineState:g->p_moe_sum];
    [e setBuffer:out offset:out_off atIndex:0];
    [e setBuffer:g->moe_eout offset:0 atIndex:1];
    [e setBuffer:g->moe_selw offset:sel_off atIndex:2];
    [e setBuffer:dscale ? dscale : g->dummy offset:0 atIndex:3];
    [e setBuffer:g->moe_sel offset:sel_off atIndex:4];
    [e setBytes:&n length:4 atIndex:5];
    [e setBytes:&nslots length:4 atIndex:6];
    [e setBytes:&es length:4 atIndex:7];
    [e setBytes:&has_dscale length:4 atIndex:8];
    [e setBytes:&tokens length:4 atIndex:9];
    [e setBytes:&out_stride length:4 atIndex:10];
    [e setBytes:&fuse_add length:4 atIndex:11];
    g_disp.moe++;
    [e dispatchThreads:MTLSizeMake(n, tokens, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Metal's KV cache is host memory the backend owns (m->kcache points at
// g->kv_host_k, which the region buffers map, R3.68), and the CPU path is about
// to read and overwrite those rows. Releasing it here would pull them out from
// under the fallback. Keep
// gpu_owner reachable for model_free(), but make m->gpu NULL so no future
// forward tries to submit Metal work.
void gpu_disable(model_t *m) {
    if (!m) return;
    m->gpu = NULL;
    m->gpu_layers = 0;
}

// The host buffers are the live fold on Metal: the Mamba-2 mixers run on the
// host, and the qwen35 DeltaNet's device state is the host's own memory
// (metal_publish), so nothing moves between the two. Between forwards (the
// only time these run) the round-start mark and the rollback are therefore
// host copies into the model's snapshot arrays, valid until the next mark.
bool gpu_recurrent_download(model_t *m) { (void)m; return true; }
bool gpu_recurrent_upload(model_t *m) { (void)m; return true; }
bool gpu_recurrent_rollback_mark(model_t *m) {
    size_t cb, sb;
    metal_dn_state_bytes(m, &cb, &sb);
    if (!m->ssm_state_backend || !m->ssm_conv_snap || (sb && !m->ssm_state_snap)) return false;
    memcpy(m->ssm_conv_snap, m->ssm_conv_state, cb);
    if (sb) memcpy(m->ssm_state_snap, m->ssm_state_mem, sb);
    return true;
}
bool gpu_recurrent_rollback(model_t *m) {
    size_t cb, sb;
    metal_dn_state_bytes(m, &cb, &sb);
    if (!m->ssm_state_backend || !m->ssm_conv_snap || (sb && !m->ssm_state_snap)) return false;
    memcpy(m->ssm_conv_state, m->ssm_conv_snap, cb);
    if (sb) memcpy(m->ssm_state_mem, m->ssm_state_snap, sb);
    return true;
}
bool gpu_recurrent_restore_row(model_t *m, int r) { (void)m; (void)r; return false; }
// ---- NextN/MTP head on the device -------------------------------------------------------------------------------
// The CPU head's twin (model.c mtp_run) for a one-stream model whose trunk runs whole here, as CUDA's (cuda.c
// gpu_mtp_*): per queued pair (h, tok) the input [enorm(embed(tok)) ; hnorm(h)] is projected by eh_proj into the
// block's residual rows, the block runs through metal_fwd_layer at index n_layer (its own KV region, its experts on
// the device), and the head norm and LM head give the logits; the head-normed last row is the next chained step's h.
// Memory is unified, so the hidden rows the head pairs are host copies of the trunk's final residual rows
// (metal_mtp_save_rows after each forward) filed into the host queue model.c keeps; the head's logits have their own
// buffer (the trunk's are still the caller's). Hyper-connection families run their head on the Qwen4 products route.
bool gpu_mtp_bound(const model_t *m) {
    const gpu_t *g = m ? (const gpu_t *)m->gpu : NULL;
    return g && g->mtp && m->mtp_ready && !m->hyper_conn && m->gpu_layers >= m->n_layer;
}

bool gpu_mtp_note_row(model_t *m, int row) {
    gpu_t *g = (gpu_t *)m->gpu;
    if (!gpu_mtp_bound(m) || row < 0 || row >= m->n_batch || !m->mtp_pending) return false;
    memcpy(m->mtp_pending, g->mtp_rows + (size_t)row * m->n_embd, sizeof(float) * (size_t)m->n_embd);
    return true;
}

bool gpu_mtp_queue_pending(model_t *m, int slot) {
    if (!gpu_mtp_bound(m) || slot < 0 || slot >= m->n_batch || !m->mtp_h || !m->mtp_pending) return false;
    memcpy(m->mtp_h + (size_t)slot * m->mtp_hw, m->mtp_pending, sizeof(float) * (size_t)m->mtp_hw);
    return true;
}

// model.c's reset drops the queue and, at position 0, zeroes the pending h: the device holds nothing else of the
// head's (its KV rows are rewritten from the reset position on)
bool gpu_mtp_reset(model_t *m, int pos) {
    (void)pos;
    return gpu_mtp_bound(m);
}

// Metal has no batched-decode kernels yet, so it declines the microbatch and
// model_batch_decode decodes sequentially. The port is the same shape as the
// CUDA one (per-column position and per-sequence KV buffer, batched twins of
// the batch-1 matvec kernels) and is tracked in FUTURE.md Phase 6; unified
// memory removes the KV upload/copyback half of it entirely.
bool gpu_mvt(model_t *mm, const gguf_tensor *w, const float *dy, float *dx,
             int n_in, int n_out, int batch) {
    (void)mm; (void)w; (void)dy; (void)dx; (void)n_in; (void)n_out;
    (void)batch;
    return false;   // no Metal training path yet
}

// Metal has no adapter kernels yet: refusing here is what turns --lora on a
// Metal-offloaded model into a named error instead of a silently unadapted
// answer (R8.7.2 shipped the CUDA half only).
bool gpu_mvcanon(model_t *mm, const gguf_tensor *w, const float *x, float *y,
                 int n_in, int n_out) {
    (void)mm; (void)w; (void)x; (void)y; (void)n_in; (void)n_out;
    return false;   // no canonical-order shaders yet
}

// ------------------------------------- adapter residency (LoRA on Metal)
//
// Once, after model_lora_load and before any forward: copies A and B for every
// GPU-resident (layer, slot) that has one; host layers keep their own hook.
// Fails loudly: an unadapted model looks exactly like a weak adapter.
bool gpu_lora_bind(model_t *mm) {
    @autoreleasepool {
    gpu_t *g = mm->gpu;
    if (!g) return false;
    if (!g->p_lora_a || !g->p_lora_b) {
        fprintf(stderr, "error: the Metal adapter kernels did not compile; "
                "run with --gpu off\n");
        return false;
    }
    lora_dev_release(g);
    size_t n = (size_t)mm->n_layer * LW_SLOTS;
    g->lora_a = calloc(n, sizeof(*g->lora_a));
    g->lora_b = calloc(n, sizeof(*g->lora_b));
    g->lora_r_of = calloc(n, sizeof(*g->lora_r_of));
    g->lora_scale = calloc(n, sizeof(*g->lora_scale));
    if (!g->lora_a || !g->lora_b || !g->lora_r_of || !g->lora_scale) {
        lora_dev_release(g);
        return false;
    }
    g->lora_n = (int)n;
    int G = mm->gpu_layers < mm->n_layer ? mm->gpu_layers : mm->n_layer;
    size_t bytes = 0;
    for (int l = 0; l < G; l++) {
        for (int sl = 0; sl < LW_SLOTS; sl++) {
            const float *a = NULL, *b = NULL;
            int r = 0, n_in = 0, n_out = 0;
            float scale = 0.0f;
            if (!model_lora_slot(mm, l, sl, &a, &b, &r, &scale, &n_in, &n_out))
                continue;
            // The routed-expert FFN has no adapter site on the device: its
            // projections run inside the MoE kernels.
            // (the gemma-4 dual-branch FFN's adapters sit on its dense branch: enc_gemma_moe_ffn_batch)
            if (mm->layers[l].is_moe && !mm->layers[l].moe_gemma && sl >= LW_GATE && sl <= LW_DOWN) {
                fprintf(stderr, "error: the adapter targets the FFN of block "
                        "%d, a routed-expert block the Metal path cannot "
                        "adapt; run with --gpu off\n", l);
                lora_dev_release(g);
                return false;
            }
            size_t na = sizeof(float) * (size_t)r * (size_t)n_in;
            size_t nb = sizeof(float) * (size_t)n_out * (size_t)r;
            size_t idx = (size_t)l * LW_SLOTS + (size_t)sl;
            g->lora_a[idx] = [g->dev newBufferWithBytes:a length:na
                                                options:MTLResourceStorageModeShared];
            g->lora_b[idx] = [g->dev newBufferWithBytes:b length:nb
                                                options:MTLResourceStorageModeShared];
            if (!g->lora_a[idx] || !g->lora_b[idx]) {
                fprintf(stderr, "error: cannot place the adapter on the device "
                        "(%.1f MB placed); run with --gpu off\n", bytes / 1e6);
                lora_dev_release(g);
                return false;
            }
            g->lora_r_of[idx] = r;
            g->lora_scale[idx] = scale;
            if (r > g->lora_r) g->lora_r = r;
            bytes += na + nb;
        }
    }
    if (!g->lora_r) {          // adapter loaded, nothing on the device half
        lora_dev_release(g);
        return true;
    }
    fprintf(stderr, "gpu: adapter on device for %d block%s (%.1f MB)\n",
            G, G == 1 ? "" : "s", bytes / 1e6);
    return true;
    }
}
void gpu_lora_unbind(model_t *mm) {
    @autoreleasepool {
    if (mm->gpu) lora_dev_release(mm->gpu);
    }
}

bool gpu_train_pin(model_t *mm, void *p, size_t bytes) {
    (void)mm; (void)p; (void)bytes;
    return false;
}

void *gpu_train_host_buf(model_t *mm, int slot, size_t bytes) {
    (void)mm; (void)slot; (void)bytes;
    return NULL;
}

bool gpu_train_rmsnorm_check(model_t *mm, const trn_args *a, const float *x,
                             const float *w, const float *dy, float *y, float *dx) {
    (void)mm; (void)a; (void)x; (void)w; (void)dy; (void)y; (void)dx;
    return false;
}
bool gpu_train_rope_check(model_t *mm, const trope_args *a, const float *fr, float *v) {
    (void)mm; (void)a; (void)fr; (void)v;
    return false;
}
size_t gpu_train_res_avail(model_t *mm) { (void)mm; return 0; }
bool gpu_train_res_begin(model_t *mm, int T) { (void)mm; (void)T; return false; }
bool gpu_train_res_round(model_t *mm, int n, int pos) { (void)mm; (void)n; (void)pos; return false; }
bool gpu_train_res_bw_begin(model_t *mm, const float *dx, int T) { (void)mm; (void)dx; (void)T; return false; }
const char *gpu_train_res_head_begin(model_t *mm, int rows) { (void)mm; (void)rows; return "no CUDA device"; }
bool gpu_train_res_head(model_t *mm, int n, int pos, const int *run_b, const int *run_len, int nruns,
                        const int32_t *targets, const float *pos_w, int nc, double *lse, float *z_target) {
    (void)mm; (void)n; (void)pos; (void)run_b; (void)run_len; (void)nruns; (void)targets; (void)pos_w; (void)nc;
    (void)lse; (void)z_target;
    return false;
}
bool gpu_train_res_layer_bw(model_t *mm, int l) { (void)mm; (void)l; return false; }
bool gpu_train_res_bw_end(model_t *mm) { (void)mm; return false; }
bool gpu_train_add_check(model_t *mm, const tadd_args *a, float *x, const float *y) {
    (void)mm; (void)a; (void)x; (void)y;
    return false;
}
bool gpu_train_kv_store_check(model_t *mm, const tkv_args *a, const float *src,
                              unsigned char *dst) {
    (void)mm; (void)a; (void)src; (void)dst;
    return false;
}
bool gpu_train_adam_check(model_t *mm, const tadam_args *a, float *th, const float *g,
                          float *mo, float *vo) {
    (void)mm; (void)a; (void)th; (void)g; (void)mo; (void)vo;
    return false;
}
bool gpu_train_scale_check(model_t *mm, float *g, size_t n, float f) {
    (void)mm; (void)g; (void)n; (void)f;
    return false;
}
bool gpu_train_res_adam_ok(model_t *mm) { (void)mm; return false; }
bool gpu_train_res_optim_put(model_t *mm, int l, int which, const float *ma, const float *va,
                             const float *mb, const float *vb) {
    (void)mm; (void)l; (void)which; (void)ma; (void)va; (void)mb; (void)vb;
    return false;
}
bool gpu_train_res_optim_get(model_t *mm, int l, int which, float *ma, float *va, float *mb,
                             float *vb) {
    (void)mm; (void)l; (void)which; (void)ma; (void)va; (void)mb; (void)vb;
    return false;
}
int gpu_train_res_adam(model_t *mm, float scale, const tadam_args *a, bool plant_nan) {
    (void)mm; (void)scale; (void)a; (void)plant_nan;
    return -1;
}
bool gpu_train_site_ab_pull(model_t *mm, int l, int which, float *a, float *b) {
    (void)mm; (void)l; (void)which; (void)a; (void)b;
    return false;
}
bool gpu_train_head_check(model_t *mm, const thead_args *a, float *z, const int32_t *targets,
                          const float *pos_w, const int32_t *suppress, double *lse,
                          float *z_target) {
    (void)mm; (void)a; (void)z; (void)targets; (void)pos_w; (void)suppress; (void)lse;
    (void)z_target;
    return false;
}
bool gpu_train_attn_fw_check(model_t *mm, const tattn_args *a, const void *kc,
                             const void *vc, const float *q, float *ao) {
    (void)mm; (void)a; (void)kc; (void)vc; (void)q; (void)ao;
    return false;
}
bool gpu_train_ffn_check(model_t *mm, int act, const float *g, const float *u,
                         const float *dh, float *h, float *dg, float *du, int n) {
    (void)mm; (void)act; (void)g; (void)u; (void)dh; (void)h; (void)dg; (void)du; (void)n;
    return false;
}
bool gpu_train_lora_check(model_t *mm, int r, int n_in, int n_out, int nb, float s,
                          const float *A, const float *B, const float *x,
                          const float *dy, float *y, float *ga, float *gb, float *dx) {
    (void)mm; (void)r; (void)n_in; (void)n_out; (void)nb; (void)s; (void)A; (void)B;
    (void)x; (void)dy; (void)y; (void)ga; (void)gb; (void)dx;
    return false;
}
bool gpu_train_ffn_dev_ok(model_t *mm) { (void)mm; return false; }
bool gpu_train_site_push(model_t *mm, int l, int which, const float *a,
                         const float *b, const float *ga, const float *gb,
                         int r, int n_in, int n_out, float s) {
    (void)mm; (void)l; (void)which; (void)a; (void)b; (void)ga; (void)gb;
    (void)r; (void)n_in; (void)n_out; (void)s;
    return false;
}
bool gpu_train_site_pull(model_t *mm, int l, int which, float *ga, float *gb) {
    (void)mm; (void)l; (void)which; (void)ga; (void)gb;
    return false;
}
bool gpu_train_ffn_fw_norm(model_t *mm, int l, const gguf_tensor *wg, const gguf_tensor *wu,
                           const gguf_tensor *wd, const float *nw, float eps, const float *x,
                           int x_stride, float *y, int y_stride, int E, int nff, int nb) {
    (void)mm; (void)l; (void)wg; (void)wu; (void)wd; (void)nw; (void)eps; (void)x;
    (void)x_stride; (void)y; (void)y_stride; (void)E; (void)nff; (void)nb;
    return false;
}
bool gpu_train_ffn_fw(model_t *mm, int l, const gguf_tensor *wg, const gguf_tensor *wu,
                      const gguf_tensor *wd, const float *x, int x_stride, float *y,
                      int y_stride, int E, int nff, int nb) {
    (void)mm; (void)l; (void)wg; (void)wu; (void)wd; (void)x; (void)x_stride; (void)y;
    (void)y_stride; (void)E; (void)nff; (void)nb;
    return false;
}
bool gpu_train_ffn_recompute(model_t *mm, int l, const gguf_tensor *wg,
                             const gguf_tensor *wu, const float *xn2, int E, int nff,
                             int T) {
    (void)mm; (void)l; (void)wg; (void)wu; (void)xn2; (void)E; (void)nff; (void)T;
    return false;
}
bool gpu_train_ffn_bw(model_t *mm, int l, const gguf_tensor *wg, const gguf_tensor *wu,
                      const gguf_tensor *wd, const float *dbr, float *dxn2, int E,
                      int nff, int T) {
    (void)mm; (void)l; (void)wg; (void)wu; (void)wd; (void)dbr; (void)dxn2; (void)E;
    (void)nff; (void)T;
    return false;
}

bool gpu_train_dn_ok(model_t *mm, const tdn_args *a) {
    (void)mm; (void)a;
    return false;
}

bool gpu_train_dn_fw(model_t *mm, const tdn_args *a, const float *cv,
                     const float *beta, const float *decay, float *state,
                     float *y) {
    (void)mm; (void)a; (void)cv; (void)beta; (void)decay; (void)state; (void)y;
    return false;
}

bool gpu_train_dn_bw(model_t *mm, const tdn_args *a, const float *cv,
                     const float *dy, float *dq, float *dk, float *dv,
                     float *dbeta, float *ddecay) {
    (void)mm; (void)a; (void)cv; (void)dy; (void)dq; (void)dk; (void)dv;
    (void)dbeta; (void)ddecay;
    return false;
}

void gpu_train_dn_counts(model_t *mm, long *dev, long *failed) {
    (void)mm;
    *dev = *failed = 0;
}

bool gpu_train_dn_pull(model_t *mm) {
    (void)mm;
    return true;
}

void gpu_train_dn_reset(model_t *mm) { (void)mm; }

bool gpu_train_attn_bw(model_t *mm, const tab_args *a, const void *kc,
                       const void *vc, const float *q, const float *dao,
                       float *dq, float *dk, float *dv) {
    (void)mm; (void)a; (void)kc; (void)vc; (void)q; (void)dao; (void)dq;
    (void)dk; (void)dv;
    return false;
}

void gpu_train_attn_counts(model_t *mm, long *dev, long *failed) {
    (void)mm;
    *dev = *failed = 0;
}


void gpu_free(model_t *m) {
    @autoreleasepool {
    if (!m) return;
    gpu_t *g = m->gpu_owner ? (gpu_t *)m->gpu_owner : (gpu_t *)m->gpu;
    // R3.68: the engine's own count of the run's KV grows (the identity gate
    // reads it: a grow that never happened cannot pass for one)
    if (g && (g->kv_grows > 0 || g->kv_refused)) {
        char ended[96] = "";
        if (g->kv_refused)
            snprintf(ended, sizeof ended, "; a grow to %d rows did not fit, so the run ended on "
                     "the CPU", g->kv_refused_rows);
        fprintf(stderr, "gpu: the KV cache grew %d time%s, to %d of %d rows%s\n", g->kv_grows,
                g->kv_grows == 1 ? "" : "s", g->kv_high, m->n_ctx, ended);
    }
    m->gpu = NULL;
    m->gpu_owner = NULL;
    if (!g) return;
    // The KV cache pointers alias MTLBuffer.contents. Detach before releasing
    // the buffers so model_free() never calls free() on borrowed memory.
    if (m->kv_owner == KV_OWNER_GPU_BACKEND) {
        m->kcache = NULL;
        m->vcache = NULL;
        m->kv_owner = KV_OWNER_MALLOC;
    }
    if (m->ssm_state_backend) {
        m->ssm_conv_state = NULL;
        m->ssm_state_mem = NULL;
        m->ssm_state_backend = false;
    }
    gpu_release_state(g, metal_nl(m));
    }
    // RUNNER_TEST_METAL_HELD_AFTER_FREE (a gate arm): the bytes this
    // process's Metal device still holds once the model is released and the
    // pool above has drained. A buffer the release path never visits (a wrap
    // leaked on a failure path) shows here, and no other process moves it, as
    // it would the machine-wide driver figure (codex's third read of PR G).
    if (getenv("RUNNER_TEST_METAL_HELD_AFTER_FREE")) {
        @autoreleasepool {
            id<MTLDevice> dev = metal_device_create();
            fprintf(stderr, "test: the Metal device holds %llu bytes after the model is freed\n",
                    (unsigned long long)(dev ? dev.currentAllocatedSize : 0));
            [dev release];
        }
        // the KV cache's host allocations, which no device figure counts
        fprintf(stderr, "test: %ld KV host allocations (%ld bytes) remain after the model is freed, "
                "of %ld made\n", atomic_load(&kv_host_live), atomic_load(&kv_host_live_bytes),
                atomic_load(&kv_host_made));
    }
}

// The native prompt-batch encoder implements exactly the plain llama shape.
// Every feature beyond it — MoE, GELU dense FFN, embedding scale, weightless
// V norm / V-less layers, sandwich norms, per-layer output scale, logit
// softcap or suppressed tokens, heterogeneous per-layer geometry — is
// implemented only by the per-token path, so a model carrying any of them
// must take that path or the batch would be silently wrong (the gemma3/4
// families hit several of these at once).

// Partial split hand-off: the CPU loop resumes at layer gpu_layers and reads
// the boundary hidden state from the host x buffer. On Metal this is a copy
// within one address space -- g->x is shared storage, so it IS host memory --
// and it is small (n * n_embd floats; 11 KB at decode). The KV needs nothing:
// m->kcache/m->vcache point at the host allocation the region buffers map
// (R3.68), so the layers the device just wrote are already visible to the CPU.
static void metal_handoff_boundary(model_t *m, int n) {
    gpu_t *g = (gpu_t *)m->gpu;
    if (!g || !m->x) return;
    memcpy(m->x, g->x.contents, sizeof(float) * (size_t)n * m->n_embd);
}

// A speculative verify round (model_forward_verify): each row must be a solo
// step's bits, and n > 1 takes other kernels than a decode step, so the round
// runs as its solo steps in order, each writing its KV row before the next
// reads it; the rows' logits (or a split's boundary activations) are kept.
// After a device forward: its final residual rows (g->x, before the output norm), filed at row `at` of the rows the
// head pairs with the next tokens (gpu_mtp_note_row); the head's own runs overwrite g->x, never these
static void metal_mtp_save_rows(gpu_t *g, const model_t *m, int at, int n) {
    if (!g->mtp || at < 0 || n < 1 || at + n > m->n_batch) return;
    memcpy(g->mtp_rows + (size_t)at * m->n_embd, g->x.contents, sizeof(float) * (size_t)n * m->n_embd);
}

static float *metal_forward_rows(model_t *m, const int32_t *tokens, int n, int pos,
                                 bool partial) {
    gpu_t *g = (gpu_t *)m->gpu;
    size_t nv = (size_t)m->n_vocab;
    float *rows = partial ? NULL : malloc(sizeof(float) * nv * (size_t)n);
    if (!partial && !rows) return NULL;
    float *lg = NULL;
    for (int c = 0; c < n; c++) {
        lg = gpu_forward_native_batch(m, tokens + c, 1, pos + c);
        if (!lg) { free(rows); return NULL; }
        metal_mtp_save_rows(g, m, c, 1);
        if (partial || (m->want_hidden && !m->hyper_conn))
            memcpy(m->x + (size_t)c * m->n_embd, g->x.contents,
                   sizeof(float) * (size_t)m->n_embd);
        if (rows) memcpy(rows + (size_t)c * nv, lg, sizeof(float) * nv);
    }
    if (rows) {
        memcpy(g->logits.contents, rows, sizeof(float) * nv * (size_t)n);
        free(rows);
        lg = (float *)g->logits.contents + (size_t)(n - 1) * nv;
    }
    return lg;
}

bool gpu_forward_batch(model_t *m, const int32_t *tokens, int n, int pos,
                       bool want_logits, float **logits) {
    @autoreleasepool {
    // One encoder for every n, decode included. There used to be a second,
    // per-token encoder here; keeping two implementations of the same layer
    // loop cost three defects (features silently missing behind an
    // eligibility check, a double-applied logit softcap, and wrong output on
    // real gemma-4 E2B weights) before it was removed. A scratch allocation
    // failure now falls back to the CPU loudly instead of to a second path.
    gpu_t *g = (gpu_t *)m->gpu;
    if (g) g->last_error[0] = '\0';
    if (!metal_ensure_batch(g, m, n)) {
        if (g) snprintf(g->last_error, sizeof g->last_error,
                        "Metal batch scratch allocation failed");
        fprintf(stderr, "gpu: Metal batch scratch allocation failed — "
                "releasing the backend, continuing on CPU\n");
        return false;
    }
    bool partial = m->gpu_layers > 0 && m->gpu_layers < m->n_layer;
    bool rows = m->spec_exact && n > 1;
    metal_replay_setup((gpu_t *)m->gpu, m);
    float *lg = rows ? metal_forward_rows(m, tokens, n, pos, partial)
                     : gpu_forward_native_batch(m, tokens, n, pos);
    if (!lg) return false;
    if (!rows) metal_mtp_save_rows((gpu_t *)m->gpu, m, 0, n);
    metal_replay_flush((gpu_t *)m->gpu);
    if (partial) {
        if (!rows) metal_handoff_boundary(m, n);
        if (logits) *logits = NULL;
        return true;
    }
    if (m->want_hidden && !m->hyper_conn && !rows) metal_handoff_boundary(m, n);
    if (logits) *logits = want_logits ? lg : NULL;
    return true;
    }
}


static NSUInteger foff(size_t elems) {
    return (NSUInteger)(elems * sizeof(float));
}

static void enc_relu2(gpu_t *g, id<MTLComputeCommandEncoder> e, id<MTLBuffer> buf, NSUInteger off, int n);
// The routed experts of one MoE layer over n tokens: they read xin (din wide, rows xs apart: the normed hidden state,
// or a LatentMoE layer's latent projection) and their weighted sum goes to sum_out (rows sum_stride apart), or, with
// sum_add, onto the residual stream g->x. The layer's own expert width (moe_expert_ff: Bolt's vary by layer)
static void enc_moe_experts_batch(gpu_t *g, id<MTLComputeCommandEncoder> e,
                                  model_t *m, layer_t *ly,
                                  int n, id<MTLBuffer> xin, int din, int xs,
                                  id<MTLBuffer> sum_out, NSUInteger sum_off, int sum_stride, NSUInteger sel_off,
                                  bool sum_add) {
    const int n_embd = din, xdim = xs;   // the experts' input width and row stride
    int used = m->n_expert_used, slots = n * used;
    int nff = ly->n_ff_exp > 0 ? ly->n_ff_exp : m->n_ff_exp;
    const bool gateless = !ly->ffn_gate_exps;   // nemotron_h_moe: down(relu(up)^2)
    uint64_t gstride = gateless ? 0 : (uint64_t)nff * ggml_row_size(ly->ffn_gate_exps->type, n_embd);
    uint64_t ustride = (uint64_t)nff *
                       ggml_row_size(ly->ffn_up_exps->type, n_embd);
    uint64_t dstride = (uint64_t)n_embd *
                       ggml_row_size(ly->ffn_down_exps->type, nff);

    int l = (int)(ly - m->layers);
    // Grouped-MMA route (RUNNER_METAL_MOE_MM): sort slots by expert once,
    // then any expert tensor whose type has a k_moe_mm kernel runs as a real
    // GEMM over its token group; the rest stay on the slot-major matvec.
    int mm_mode = n > 1 ? metal_moe_mm_on() : 0;
    // per tensor (moe_mm_pick): its type has a kernel, its input is a width
    // the tile steps whole (gate and up read n_embd, down reads the expert
    // width), and a half-staged tile has its scale buffer
    moe_mm_route gate_mm = gateless ? (moe_mm_route){ 0 }
                                    : moe_mm_pick(g, mm_mode, ly->ffn_gate_exps->type, n_embd, slots, used),
                 up_mm   = moe_mm_pick(g, mm_mode, ly->ffn_up_exps->type, n_embd,
                                       slots, used),
                 down_mm = moe_mm_pick(g, mm_mode, ly->ffn_down_exps->type, nff,
                                       slots, 0);
    bool mm = gate_mm.pso || up_mm.pso || down_mm.pso;
    if (mm) {
        static _Atomic bool announced;   // any slot may get here first (compat.h)
        if (plat_once(&announced)) {
            fprintf(stderr, "gpu: MoE grouped-MMA prefill kernels on "
                    "(%s-staged, RUNNER_METAL_MOE_MM)\n",
                    gate_mm.half || up_mm.half || down_mm.half ? "half" : "f32");
        }
        enc_moe_group(g, e, ly->n_expert, slots, sel_off);
    }
    // Decode fusion F3: gate-mv + up-mv + actmul in ONE dispatch per layer
    // (budget: -2 x n_layer per token). Same dot bodies, same bias points,
    // same activation code — byte identity is the gate. Needs gate and up
    // to share a quant type and to resolve inside one weight wrap.
    bool gua = !gateless && n == 1 && metal_fuse_on() && !mm &&
               ly->ffn_gate_exps->type == ly->ffn_up_exps->type &&
               g->p_moe_gua[ly->ffn_gate_exps->type] &&
               (g->geb[l] != nil) == (g->ueb[l] != nil);
    if (gua) {
        uint64_t gw = 0, uw = 0;
        id<MTLBuffer> gb = metal_wbuf_for(g,
            (uint64_t)(uintptr_t)ly->ffn_gate_exps->data,
            ly->ffn_gate_exps->nbytes, &gw);
        id<MTLBuffer> ub = metal_wbuf_for(g,
            (uint64_t)(uintptr_t)ly->ffn_up_exps->data,
            ly->ffn_up_exps->nbytes, &uw);
        if (gb && gb == ub) {
            metal_fuse_announce();
            moe_gua_args a = { n_embd, nff, gw, uw, gstride, ustride,
                               xdim, g->geb[l] != nil, m->ffn_act, used, nff };
            [e setComputePipelineState:g->p_moe_gua[ly->ffn_gate_exps->type]];
            [e setBuffer:gb offset:0 atIndex:0];
            [e setBuffer:xin offset:0 atIndex:1];
            [e setBuffer:g->moe_hb offset:0 atIndex:2];
            [e setBytes:&a length:sizeof(a) atIndex:3];
            [e setBuffer:g->moe_sel offset:sel_off atIndex:4];
            [e setBuffer:g->geb[l] ? g->geb[l] : g->dummy offset:0 atIndex:5];
            [e setBuffer:g->ueb[l] ? g->ueb[l] : g->dummy offset:0 atIndex:6];
            g_disp.moe++;
            [e dispatchThreadgroups:MTLSizeMake((nff + 3) / 4, slots, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            goto gua_done;
        }
    }
    if (gateless) {
        // the up projection into the down projection's input, then relu(u)^2 in place (moe_expert_act_row)
        if (up_mm.pso)
            enc_moe_mm(g, e, m, up_mm, ly->ffn_up_exps, ustride, xin, g->moe_hb,
                       n_embd, nff, slots, xdim, nff, g->ueb[l], nff, used, ly->n_expert);
        else
            enc_moe_mv(g, e, m, ly->ffn_up_exps, ustride, xin, 0, g->moe_hb, 0, n_embd, nff, slots, xdim, nff,
                       g->ueb[l], nff, sel_off, used);
        enc_relu2(g, e, g->moe_hb, 0, slots * nff);
        goto gua_done;
    }
    if (gate_mm.pso)
        enc_moe_mm(g, e, m, gate_mm,
                   ly->ffn_gate_exps, gstride, xin, g->moe_hb,
                   n_embd, nff, slots, xdim, nff, g->geb[l], nff, used, ly->n_expert);
    else
        enc_moe_mv(g, e, m, ly->ffn_gate_exps, gstride, xin, 0,
                   g->moe_hb, 0, n_embd, nff, slots, xdim, nff,
                   g->geb[l], nff, sel_off, used);
    if (up_mm.pso)
        enc_moe_mm(g, e, m, up_mm,
                   ly->ffn_up_exps, ustride, xin, g->moe_hb2,
                   n_embd, nff, slots, xdim, nff, g->ueb[l], nff, used, ly->n_expert);
    else
        enc_moe_mv(g, e, m, ly->ffn_up_exps, ustride, xin, 0,
                   g->moe_hb2, 0, n_embd, nff, slots, xdim, nff,
                   g->ueb[l], nff, sel_off, used);
    enc_moe_actmul(g, e, g->moe_hb, 0, g->moe_hb2, 0,
                   nff, slots, nff, nff, m->ffn_act);
    gua_done: ;
    // A down-projection + weighted-sum fold (F6) was built and measured
    // 2026-09-01: byte-identical (after pinning its accumulate to fma —
    // see the per-inlining-site contraction note on the score gates) and a
    // CONSISTENT -0.5..-0.9%% on both MoE flagships: collapsing the down
    // matvec's (n_embd x slots) grid to n_embd rows narrows the heaviest
    // weight sweep of the layer 4x, and that costs more than the one
    // dispatch it saves. The mild corollary of the F4 rule. Removed.
    if (down_mm.pso)
        enc_moe_mm(g, e, m, down_mm,
                   ly->ffn_down_exps, dstride, g->moe_hb,
                   g->moe_eout, nff, n_embd, slots, nff, n_embd,
                   g->deb[l], n_embd, 0, ly->n_expert);
    else
        enc_moe_mv(g, e, m, ly->ffn_down_exps, dstride, g->moe_hb, 0,
                   g->moe_eout, 0, nff, n_embd, slots, nff, n_embd,
                   g->deb[l], n_embd, sel_off, 0);
    // Decode fusion F5: fold the post-FFN residual add into the sum —
    // write the residual stream directly (x[i] + s, k_add's expression).
    if (sum_add) {
        metal_fuse_announce();
        enc_moe_sum(g, e, g->x, 0, n_embd, used, n_embd, nil,
                    sel_off, n, n_embd, 1);
    } else
        enc_moe_sum(g, e, sum_out, sum_off, n_embd, used, n_embd, nil,
                    sel_off, n, sum_stride, 0);
}

static int  metal_nan_stage(void);
static bool metal_scan_bad(const float *p, int n, const char *what, int layer);

// A scan point of the gemma MoE encoders (RUNNER_METAL_NAN_STAGE at `stage`
// or deeper, and a caller that can restart its command buffer): what was
// encoded so far is run, `buf` is scanned for a non-finite value, and
// encoding goes on in a fresh command buffer. Returns the encoder to use.
static id<MTLComputeCommandEncoder> metal_scan_point(
        gpu_t *g, id<MTLComputeCommandEncoder> e, id<MTLCommandBuffer> *cbp,
        id<MTLComputeCommandEncoder> *ep, int stage, int layer,
        id<MTLBuffer> buf, size_t count, const char *what) {
    if (!cbp || metal_nan_stage() < stage) return e;
    [e endEncoding]; [*cbp commit]; [*cbp waitUntilCompleted];
    metal_scan_bad((const float *)buf.contents, (int)count, what, layer);
    *cbp = [g->queue commandBuffer];
    e = [*cbp computeCommandEncoder];
    *ep = e;
    return e;
}

static void enc_gemma_moe_experts_batch(gpu_t *g,
                                        id<MTLComputeCommandEncoder> e,
                                        model_t *m, layer_t *ly, int l,
                                        int n, int xdim,
                                        NSUInteger sel_off,
                                        id<MTLCommandBuffer> *cbp,
                                        id<MTLComputeCommandEncoder> *ep) {
    int n_embd = m->n_embd;
    int used = m->n_expert_used, slots = n * used;
    int nff = m->n_ff_exp;
    uint64_t gustride = (uint64_t)(2 * (size_t)nff) *
                        ggml_row_size(ly->ffn_gate_up_exps->type, n_embd);
    uint64_t dstride = (uint64_t)n_embd *
                       ggml_row_size(ly->ffn_down_exps->type, nff);

    enc_moe_mv(g, e, m, ly->ffn_gate_up_exps, gustride, g->xb2, 0,
               g->moe_hb, 0, n_embd, 2 * nff, slots, xdim, 2 * nff,
               nil, 0, sel_off, used);
    e = metal_scan_point(g, e, cbp, ep, 4, l, g->xb2, (size_t)n * xdim, "exp:in-xb2");
    e = metal_scan_point(g, e, cbp, ep, 4, l, g->moe_hb, (size_t)slots * 2 * nff, "exp:gate_up");
    enc_moe_actmul(g, e, g->moe_hb, 0, g->moe_hb, foff(nff),
                   nff, slots, 2 * nff, 2 * nff, ACT_GELU);
    e = metal_scan_point(g, e, cbp, ep, 4, l, g->moe_hb, (size_t)slots * 2 * nff, "exp:actmul");
    enc_moe_mv(g, e, m, ly->ffn_down_exps, dstride, g->moe_hb, 0,
               g->moe_eout, 0, nff, n_embd, slots, 2 * nff, n_embd,
               nil, 0, sel_off, 0);
    e = metal_scan_point(g, e, cbp, ep, 4, l, g->moe_eout, (size_t)slots * n_embd, "exp:down");
    enc_moe_sum(g, e, g->q, 0, n_embd, used, n_embd, g->gdsc[l],
                sel_off, n, xdim, 0);
}

// The shared expert of n columns, from the normed input the router read
// (g->xb, column stride xdim), into moe_sh's first n * n_embd floats: the
// CPU's shexp_add up to its final add, which enc_moe_ffn_batch makes once the
// routed sum is in g->xb. moe_sh holds [out n*n_embd | gate n*nf | up n*nf].
// x[i] = relu(x[i])^2 over n floats at byte offset off of buf (k_relu2: the CPU's r = max(x, 0); r * r)
static void enc_relu2(gpu_t *g, id<MTLComputeCommandEncoder> e, id<MTLBuffer> buf, NSUInteger off, int n) {
    [e setComputePipelineState:g->p_relu2];
    [e setBuffer:buf offset:off atIndex:0];
    [e setBytes:&n length:4 atIndex:1];
    g_disp.elem++;
    [e dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_shexp(gpu_t *g, id<MTLComputeCommandEncoder> e,
                      model_t *m, layer_t *ly, int n, int xdim) {
    int ne = m->n_embd, nf = m->n_ff_shexp;
    NSUInteger o_off = 0;
    NSUInteger g_off = foff((size_t)n * ne);
    NSUInteger u_off = foff((size_t)n * ne + (size_t)n * nf);
    if (!ly->w_gate_shexp) {
        // nemotron_h_moe's gate-less squared-ReLU shared expert (shexp_project): down(relu(up)^2), always on, no
        // per-branch router
        enc_mv_n(g, e, m, ly->w_up_shexp, g->xb, 0, g->moe_sh, g_off, ne, nf, nil, n, xdim, nf);
        enc_relu2(g, e, g->moe_sh, g_off, n * nf);
        enc_mv_n(g, e, m, ly->w_down_shexp, g->moe_sh, g_off, g->moe_sh, o_off, nf, ne, nil, n, nf, ne);
        return;
    }
    enc_mv_n(g, e, m, ly->w_up_shexp, g->xb, 0, g->moe_sh, u_off,
             ne, nf, nil, n, xdim, nf);
    enc_mv_n(g, e, m, ly->w_gate_shexp, g->xb, 0, g->moe_sh, g_off,
             ne, nf, nil, n, xdim, nf);
    enc_elem(g, e, metal_act_pipeline(g, m), g->moe_sh, g_off,
             g->moe_sh, u_off, n * nf);
    enc_mv_n(g, e, m, ly->w_down_shexp, g->moe_sh, g_off, g->moe_sh, o_off,
             nf, ne, nil, n, nf, ne);
    if (ly->ffn_gate_inp_shexp) {
        enc_mv_n(g, e, m, ly->ffn_gate_inp_shexp, g->xb, 0, g->moe_shl, 0,
                 ne, 1, nil, n, xdim, 1);
        // one logit per column: the "head" is the whole row
        enc_head_sigmul_n(g, e, g->moe_sh, g->moe_shl, ne, ne, n, ne, 1);
    }
}

static void enc_moe_ffn_batch(gpu_t *g, id<MTLComputeCommandEncoder> e,
                              model_t *m, layer_t *ly, int l,
                              int n, int xdim, bool norm_done,
                              bool sum_add) {
    int ne = ly->n_expert, used = m->n_expert_used;   // the layer's own experts (a pruned file's differ)
    if (!norm_done)
        enc_xnorm_n(g, e, g->x, 0, g->xb, 0, g->ffn_norm[l],
                      m->n_embd, m->rms_eps, n, m->n_embd, xdim);
    NSUInteger sel_off = foff((size_t)l * n * used);
    // A fused router matvec + route (single threadgroup) was built and
    // measured 2026-09-01: byte-identical, and 30B decode COLLAPSED 77 -> 40
    // tok/s — one threadgroup means one GPU core streaming the ~1 MB router
    // matrix that the split mv grid spreads across the chip. Same lesson as
    // the dense-model front admission, at matvec scale: never trade a
    // parallel weight sweep for a dispatch. Removed; the split pair stays.
    enc_mv_decode_cols(g, e, ly->ffn_gate_inp, g->xb, g->moe_logits,
                       m->n_embd, ne, g->gib[l], n, xdim, ne);
    enc_moe_trace_logits(g, e, l, n, ne, m->n_expert);
    if (metal_moe_batch_on()) {
        enc_moe_route(g, e, ne, used, n, 0, sel_off, l, 0);
    } else {
        for (int b = 0; b < n; b++)
            enc_moe_route(g, e, ne, used, 1,
                          foff((size_t)b * ne),
                          sel_off + foff((size_t)b * used), l, b);
    }
    // the shared expert reads g->xb before the routed sum overwrites it
    if (ly->w_up_shexp) enc_shexp(g, e, m, ly, n, xdim);
    if (ly->ffn_latent_down) {
        // LatentMoE (model.c moe_ffn): the experts read the normed input projected to the latent width, and their
        // weighted sum comes back to n_embd through ffn_latent_up; the router and the shared expert stay at n_embd
        const int L = m->moe_latent;
        const NSUInteger sum_off = foff((size_t)n * L);
        enc_mv_n(g, e, m, ly->ffn_latent_down, g->xb, 0, g->moe_lat, 0, m->n_embd, L, nil, n, xdim, L);
        enc_moe_experts_batch(g, e, m, ly, n, g->moe_lat, L, L, g->moe_lat, sum_off, L, sel_off, false);
        enc_mv_n(g, e, m, ly->ffn_latent_up, g->moe_lat, sum_off, g->xb, 0, L, m->n_embd, nil, n, L, xdim);
    } else
        enc_moe_experts_batch(g, e, m, ly, n, g->xb, m->n_embd, xdim, g->xb, 0, xdim, sel_off, sum_add);
    if (ly->w_up_shexp)
        enc_elem_n(g, e, g->p_add, g->xb, 0, g->moe_sh, 0,
                   m->n_embd, n, xdim, m->n_embd);
}

static void enc_gemma_moe_ffn_batch(gpu_t *g, id<MTLComputeCommandEncoder> e,
                                    model_t *m, layer_t *ly, int l,
                                    int n, int xdim,
                                    id<MTLCommandBuffer> *cbp,
                                    id<MTLComputeCommandEncoder> *ep) {
    int ne = ly->n_expert, used = m->n_expert_used;   // the layer's own experts
    int n_embd = m->n_embd, dff = m->n_ff;

    // Every token retains the old reduction and matvec arithmetic. Only the
    // independent normalization columns share dispatches in this first slice.
    enc_xnorm_n(g, e, g->x, 0, g->xb2, 0, g->ffn_norm[l],
                  n_embd, m->rms_eps, n, n_embd, xdim);
    enc_mv_decode_cols(g, e, ly->w_gate, g->xb2, g->hb, n_embd, dff, nil, n, xdim, dff);
    enc_mv_decode_cols(g, e, ly->w_up, g->xb2, g->hb2, n_embd, dff, nil, n, xdim, dff);
    // the dense branch's adapters (model.c gemma_moe_ffn), the routed experts carrying none
    enc_lora(g, e, l, LW_GATE, g->xb2, g->hb, n_embd, dff, n, xdim, dff);
    enc_lora(g, e, l, LW_UP, g->xb2, g->hb2, n_embd, dff, n, xdim, dff);
    enc_elem_n(g, e, g->p_gelu, g->hb, 0, g->hb2, 0, dff, n, dff, dff);
    enc_mv_decode_cols(g, e, ly->w_down, g->hb, g->xb, dff, n_embd, nil, n, dff, xdim);
    enc_lora(g, e, l, LW_DOWN, g->hb, g->xb, dff, n_embd, n, dff, xdim);
    e = metal_scan_point(g, e, cbp, ep, 3, l, g->xb, (size_t)n * xdim, "moe:dense-shared");
    enc_rmsnorm_n(g, e, g->xb, 0, g->xb, 0, g->gpn1[l],
                  n_embd, m->rms_eps, n, xdim, xdim);
    e = metal_scan_point(g, e, cbp, ep, 3, l, g->xb, (size_t)n * xdim, "moe:dense-gpn1");

    enc_rmsnorm_n(g, e, g->x, 0, g->xb2, 0, g->gprn2[l],
                  n_embd, m->rms_eps, n, n_embd, xdim);
    enc_rmsnorm_n(g, e, g->x, 0, g->q, 0, g->ggis[l],
                  n_embd, m->rms_eps, n, n_embd, xdim);
    enc_mv_decode_cols(g, e, ly->ffn_gate_inp, g->q, g->moe_logits,
                       n_embd, ne, nil, n, xdim, ne);
    enc_moe_trace_logits(g, e, l, n, ne, m->n_expert);
    NSUInteger sel_off = foff((size_t)l * n * used);
    if (metal_moe_batch_on()) {
        enc_moe_route(g, e, ne, used, n, 0, sel_off, l, 0);
    } else {
        for (int b = 0; b < n; b++)
            enc_moe_route(g, e, ne, used, 1,
                          foff((size_t)b * ne),
                          sel_off + foff((size_t)b * used), l, b);
    }
    e = metal_scan_point(g, e, cbp, ep, 3, l, g->moe_logits, (size_t)n * ne, "moe:router-logits");
    enc_gemma_moe_experts_batch(g, e, m, ly, l, n, xdim, sel_off, cbp, ep);
    if (cbp && metal_nan_stage() >= 4) e = *ep;
    e = metal_scan_point(g, e, cbp, ep, 3, l, g->q, (size_t)n * xdim, "moe:experts-out");
    enc_rmsnorm_n(g, e, g->q, 0, g->q, 0, g->gpn2[l],
                  n_embd, m->rms_eps, n, xdim, xdim);
    enc_elem_n(g, e, g->p_add, g->xb, 0, g->q, 0,
               n_embd, n, xdim, xdim);
    // GP may end the encoder supplied by the caller and replace it. Hand the
    // live encoder back before the caller emits the post-FFN probes/norms;
    // otherwise trace levels 3 and 4 continue through an already-ended
    // encoder even though ordinary inference (trace level 0) is unaffected.
    if (ep && metal_nan_stage() >= 3) *ep = e;
}

// gemma-4 E-series per-layer embeddings, mirroring model.c's CPU tail: gate,
// GELU-gated against this layer's slice of the table, project to n_embd, own
// RMS norm, into the residual; after the FFN residual, BEFORE the output scale.
// m->ple comes from the host prepass and is copied in once per forward.
static void enc_ple(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                    layer_t *ly, int l, int n, int xdim) {
    int P = m->n_embd_ple, n_embd = m->n_embd;
    enc_mv_n(g, e, m, ly->ple_gate, g->x, 0, g->ple_tmp, 0,
             n_embd, P, nil, n, n_embd, P);
    // gate *= gelu-gated slice: p_gelu computes g[i] = gelu(g[i]) * u[i],
    // which is exactly gated_act(ACT_GELU, gate, slice)
    // ple is [token][layer][P], so this layer's slice starts at l*P and the
    // per-column stride is the whole layer row.
    enc_elem_n(g, e, g->p_gelu, g->ple_tmp, 0,
               g->ple, foff((size_t)l * P), P, n, P, m->n_layer * P);
    enc_mv_n(g, e, m, ly->ple_proj, g->ple_tmp, 0, g->xb, 0,
             P, n_embd, nil, n, P, xdim);
    enc_rmsnorm_n(g, e, g->xb, 0, g->xb, 0, g->ppn[l],
                  n_embd, m->rms_eps, n, xdim, xdim);
    enc_elem_n(g, e, g->p_add, g->x, 0, g->xb, 0, n_embd, n, n_embd, xdim);
}

// RUNNER_METAL_NAN_TRACE=1: submit after every layer and report the first one
// whose residual carries a NaN/Inf. The GPU path has no equivalent of
// RUNNER_DEBUG_ACT — without this, a backend that silently produces NaN logits
// can only be bisected by guesswork. Costs one command buffer per layer, so it
// is opt-in and read once.
static bool metal_nan_trace(void) {
    static _Atomic int on = -1;
    if (on < 0) { const char *v = getenv("RUNNER_METAL_NAN_TRACE"); on = v && *v && strcmp(v, "0"); }
    return on > 0;
}

// RUNNER_METAL_NAN_TRACE=2 additionally probes INSIDE the layer. The
// per-layer form names the layer that first carries a NaN; it cannot say which
// stage of that layer produced it, which is where a wrong op actually hides.
// Costs one command buffer per probe, so it is strictly opt-in.
static int metal_nan_stage(void) {
    static _Atomic int lvl = -1;
    if (lvl < 0) { const char *v = getenv("RUNNER_METAL_NAN_TRACE"); lvl = v && *v ? atoi(v) : 0; }
    return lvl;
}

static bool metal_scan_bad(const float *p, int n, const char *what, int layer) {
    for (int i = 0; i < n; i++) {
        uint32_t u; memcpy(&u, &p[i], 4);
        if ((u & 0x7f800000u) == 0x7f800000u) {   // NaN or Inf, -ffast-math safe
            fprintf(stderr, "metal-nan: L%d %s[%d] = %s\n", layer, what, i,
                    (u & 0x7fffffu) ? "NaN" : "Inf");
            return true;
        }
    }
    return false;
}

static void metal_moe_route_trace(gpu_t *g, model_t *m, int n) {
    if (!metal_env_on("RUNNER_METAL_MOE_ROUTE_TRACE") || m->n_expert <= 0)
        return;
    const int *sel = (const int *)g->moe_sel.contents;
    const float *selw = (const float *)g->moe_selw.contents;
    int used = m->n_expert_used;
    for (int l = 0; l < m->gpu_layers; l++) {
        if (!m->layers[l].is_moe && !m->layers[l].moe_gemma) continue;
        size_t layer = (size_t)l * (size_t)n * (size_t)used;
        for (int t = 0; t < n; t++) {
            size_t row = layer + (size_t)t * (size_t)used;
            fprintf(stderr, "metal-moe-route l=%d t=%d", l, t);
            for (int s = 0; s < used; s++) {
                uint32_t bits;
                memcpy(&bits, &selw[row + (size_t)s], sizeof(bits));
                fprintf(stderr, " %d:%08x", sel[row + (size_t)s], bits);
            }
            fputc('\n', stderr);
        }
    }
}

static FILE *metal_moe_trace_file(void) {
    static plat_env_file f;   // any slot may ask first (compat.h)
    return plat_env_file_get(&f, "RUNNER_MOE_TRACE");
}

static void metal_moe_full_trace(gpu_t *g, model_t *m, int n, int pos) {
    FILE *fp = metal_moe_trace_file();
    if (!fp || !g->moe_trace_logits || m->n_expert <= 0) return;
    const float *logits = (const float *)g->moe_trace_logits.contents;
    const int *sel = (const int *)g->moe_sel.contents;
    const float *selw = (const float *)g->moe_selw.contents;
    int ne_max = m->n_expert, used = m->n_expert_used;
    for (int l = 0; l < m->gpu_layers; l++) {
        if (!m->layers[l].is_moe && !m->layers[l].moe_gemma) continue;
        const int ne = m->layers[l].n_expert;   // the layer's logits, in a block of the model's count
        for (int t = 0; t < n; t++) {
            size_t lr = (size_t)l * n * ne_max + (size_t)t * ne;
            size_t sr = ((size_t)l * n + t) * used;
            fprintf(fp, "{\"pos\":%d,\"layer\":%d,\"experts\":[", pos + t, l);
            for (int s = 0; s < used; s++) fprintf(fp, "%s%d", s ? "," : "", sel[sr + s]);
            fprintf(fp, "],\"gates\":[");
            for (int s = 0; s < used; s++) fprintf(fp, "%s%.9g", s ? "," : "", selw[sr + s]);
            fprintf(fp, "],\"norms\":[],\"logits\":[");
            for (int x = 0; x < ne; x++) fprintf(fp, "%s%.9g", x ? "," : "", logits[lr + x]);
            fputs("]}\n", fp);
        }
    }
    fflush(fp);
}

// One native forward's encoding state. The encoder and its command buffer
// are replaced whenever results are read back mid-forward (the NaN probes,
// the Gemma MoE's host routing), so stages reach them only through here.
typedef struct {
    model_t *m;
    gpu_t *g;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> e;
    int n, pos;
    int n_embd, q_dim, kv_dim, xdim;
    int n_gpu_layers;
    bool nantrace;
    int nanstage;
    int timing;
    bool fuse_pending_add;   // F2b: post-FFN add deferred into the
                             // next layer's attention norm
} metal_fwd;

// One layer's shape and fusion decisions, made before any of its dispatches.
typedef struct {
    int hd, n_kv, q_dim_l, kv_dim_l, window;
    bool owns_kv;
    id<MTLComputePipelineState> fpipe;   // the attention-front megakernel
    bool front;
    uint64_t qw, kw, vw;                 // Q/K/V offsets in qb
    id<MTLBuffer> qb;
    bool f2a, f2b, sum_add;
} metal_layer_plan;

// RUNNER_METAL_NAN_TRACE=2: end the encoder, wait, and scan a buffer for a
// non-finite value; false when one was found.
static bool metal_nan_probe(metal_fwd *F, id<MTLBuffer> buf, size_t cnt,
                            const char *what, int l) {
    if (!F->nanstage) return true;
    [F->e endEncoding]; [F->cb commit]; [F->cb waitUntilCompleted];
    if (metal_scan_bad((const float *)buf.contents, (int)cnt, what, l)) return false;
    F->cb = [F->g->queue commandBuffer]; F->e = [F->cb computeCommandEncoder];
    return true;
}

static int metal_timing_on(void) {
    static _Atomic int timing = -1;
    if (timing < 0) {
        // 1: each forward's encode and GPU time; 2: also the decode
        // microbatch's GPU time per stage (metal_mb_prof, R3.24)
        const char *t = getenv("RUNNER_METAL_TIMING");
        timing = !t || !*t || !strcmp(t, "0") ? 0 : atoi(t) >= 2 ? 2 : 1;
    }
    return timing;
}

// The batch's embeddings into the device's x buffer, and the E-series
// per-layer embedding table beside them.
static void metal_fwd_embed(model_t *m, gpu_t *g, const int32_t *tokens, int n) {
    int n_embd = m->n_embd;
    size_t ers = ggml_row_size(m->tok_embd->type, n_embd);
    for (int b = 0; b < n; b++) {
        float *xp = (float *)g->x.contents + (size_t)b * n_embd;
        dequant_row(m->tok_embd->type,
                    (uint8_t *)m->tok_embd->data + (size_t)tokens[b] * ers,
                    xp, n_embd);
        model_embd_transform(m, xp);
    }
    // E-series per-layer embedding table. model_forward_batch deliberately
    // skips its own prepass under full offload (CUDA stages the table on the
    // device), so Metal builds it here from the scaled embeddings it just
    // wrote, then hands it over — shared storage, so a copy into unified
    // memory rather than a transfer.
    if (m->n_embd_ple > 0 && m->ple && g->ple) {
        model_ple_prepass(m, tokens, n, (const float *)g->x.contents,
                          m->ple, m->ple_tmp);
        memcpy(g->ple.contents, m->ple,
               sizeof(float) * (size_t)n * m->n_layer * m->n_embd_ple);
    }
}

static void enc_mla_mv(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                       gguf_tensor *w, id<MTLBuffer> x, NSUInteger xo, id<MTLBuffer> y, NSUInteger yo,
                       int ni, int no, int n, int xs, int ys) {
    if (w->type != T_F32 || ni % 16 || xs % 4 || xo % 16 || (uintptr_t)w->data % 16 || !g->p_mla_mv_f32) {
        enc_mv_n(g, e, m, w, x, xo, y, yo, ni, no, nil, n, xs, ys);
        return;
    }
    [e setComputePipelineState:g->p_mla_mv_f32];
    kd_count(g, g->p_mla_mv_f32);
    mv_args a = { ni, no, metal_bind_weights(g, e, (uint64_t)(uintptr_t)w->data, w->nbytes), 0, n, xs, ys, 1 };
    [e setBuffer:x offset:xo atIndex:1];
    [e setBuffer:y offset:yo atIndex:2];
    [e setBytes:&a length:sizeof a atIndex:3];
    [e dispatchThreads:MTLSizeMake((NSUInteger)no, (NSUInteger)n, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    g_disp.mv++;
}

// deepseek2's Q, K and V for every column (model.c mla_project), into q, kt and vt as the CPU lays them out before
// rope: the naive form's [pe | nope] Q and K and [v | 0] V in head_dim-wide heads, or the absorbed form's Q per head
// [q_pe | k_b^T q_nope] and its one KV head [k_pe | latent] (V the same row). Admission refuses a q-lora.
static void metal_enc_mla_project(metal_fwd *F, int l, id<MTLBuffer> attn_in, int attn_stride) {
    gpu_t *g = F->g;
    model_t *m = F->m;
    layer_t *ly = &m->layers[l];
    id<MTLComputeCommandEncoder> e = F->e;
    const int n = F->n, n_embd = F->n_embd;
    const int H = m->n_head, r = m->mla_kv_lora, rd = m->rope_dim, qk = m->mla_qk, qn = qk - rd;
    const int vd = m->mla_v_dim, kvw = qn + vd, hd = model_head_dim(m, l);
    const mla_args a = { n, H, r, rd, hd, qk, qn, vd, F->q_dim, F->kv_dim, F->xdim };
    const NSUInteger o_kva = foff(metal_mla_off(m, n, MLA_KVA)), o_lat = foff(metal_mla_off(m, n, MLA_LAT));
    const NSUInteger o_kvo = foff(metal_mla_off(m, n, MLA_KVO)), o_qr = foff(metal_mla_off(m, n, MLA_QR));
    // the latent and the shared rope key, the latent normed
    enc_mla_mv(g, e, m, ly->wkv_a, attn_in, 0, g->mla, o_kva, n_embd, r + rd, n, attn_stride, r + rd);
    // the adapters (naive form only: model_lora_serve_supported refuses them on the absorbed one)
    enc_lora_at(g, e, l, LW_KVA, attn_in, 0, g->mla, o_kva, n_embd, r + rd, n, attn_stride, r + rd);
    enc_rmsnorm_n(g, e, g->mla, o_kva, g->mla, o_lat, g->mla_kvn[l], r, m->rms_eps, n, r + rd, r);
    if (m->mla_absorb) {
        enc_mv_n(g, e, m, ly->wq, attn_in, 0, g->mla, o_qr, n_embd, H * qk, nil, n, attn_stride, H * qk);
        [e setComputePipelineState:g->p_mla_q_absorb];
        [e setBuffer:g->mla offset:o_qr atIndex:0];
        [e setBuffer:g->mla_kvb[l] offset:0 atIndex:1];
        [e setBuffer:g->q offset:0 atIndex:2];
        [e setBytes:&a length:sizeof a atIndex:3];
        [e dispatchThreads:MTLSizeMake((NSUInteger)H * hd, (NSUInteger)n, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e setComputePipelineState:g->p_mla_k_absorb];
        [e setBuffer:g->mla offset:o_kva atIndex:0];
        [e setBuffer:g->mla offset:o_lat atIndex:1];
        [e setBuffer:g->kt offset:0 atIndex:2];
        [e setBuffer:g->vt offset:0 atIndex:3];
        [e setBytes:&a length:sizeof a atIndex:4];
        [e dispatchThreads:MTLSizeMake((NSUInteger)hd, (NSUInteger)n, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        g_disp.elem += 2;
        return;
    }
    // the raw Q (each head [nope | pe]) into kt first, then laid out [pe | nope] into q (q_dim == kv_dim here)
    enc_mv_n(g, e, m, ly->wq, attn_in, 0, g->kt, 0, n_embd, H * hd, nil, n, attn_stride, F->kv_dim);
    enc_lora(g, e, l, LW_Q, attn_in, g->kt, n_embd, H * hd, n, attn_stride, F->kv_dim);
    [e setComputePipelineState:g->p_mla_q_naive];
    [e setBuffer:g->kt offset:0 atIndex:0];
    [e setBuffer:g->q offset:0 atIndex:1];
    [e setBytes:&a length:sizeof a atIndex:2];
    [e dispatchThreads:MTLSizeMake((NSUInteger)H * hd, (NSUInteger)n, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    // kv_b decompresses the latent per head into [k_nope | v]
    enc_mla_mv(g, e, m, ly->wkv_b, g->mla, o_lat, g->mla, o_kvo, r, H * kvw, n, r, H * kvw);
    enc_lora_at(g, e, l, LW_KVB, g->mla, o_lat, g->mla, o_kvo, r, H * kvw, n, r, H * kvw);
    [e setComputePipelineState:g->p_mla_kv_naive];
    [e setBuffer:g->mla offset:o_kva atIndex:0];
    [e setBuffer:g->mla offset:o_kvo atIndex:1];
    [e setBuffer:g->kt offset:0 atIndex:2];
    [e setBuffer:g->vt offset:0 atIndex:3];
    [e setBytes:&a length:sizeof a atIndex:4];
    [e dispatchThreads:MTLSizeMake((NSUInteger)H * hd, (NSUInteger)n, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    g_disp.elem += 2;
}

// The attention input: the norm (or the previous layer's deferred add), then
// Q, K and V, through the megakernel or one projection at a time, with
// any adapter's deltas, and the Q/K/V norms.
static void metal_enc_attn_in(metal_fwd *F, int l, const metal_layer_plan *P) {
    gpu_t *g = F->g;
    model_t *m = F->m;
    int n = F->n;
    int pos = F->pos;
    int n_embd = F->n_embd;
    int q_dim = F->q_dim;
    int kv_dim = F->kv_dim;
    int xdim = F->xdim;
    layer_t *ly = &m->layers[l];
    int hd = P->hd;
    int n_kv = P->n_kv;
    int q_dim_l = P->q_dim_l;
    int kv_dim_l = P->kv_dim_l;
    bool owns_kv = P->owns_kv;
    id<MTLComputePipelineState> fpipe = P->fpipe;
    bool front = P->front;
    uint64_t qw = P->qw;
    uint64_t kw = P->kw;
    uint64_t vw = P->vw;
    id<MTLBuffer> qb = P->qb;
    if (F->fuse_pending_add) {
        // Fusion F2b: the previous layer deferred its post-FFN residual
        // add into this layer's attention norm (one dispatch, not two).
        // F2b never defers INTO a front-capable layer, so front and
        // pending are mutually exclusive here by construction.
        enc_add_xnorm(g, F->e, g->x, g->xb, g->xb, g->attn_norm[l],
                        n_embd, m->rms_eps);
        F->fuse_pending_add = false;
    } else if (!front && g->attn_norm[l])
        enc_xnorm_n(g, F->e, g->x, 0, g->xb, 0, g->attn_norm[l],
                      n_embd, m->rms_eps, n, n_embd, xdim);
    id<MTLBuffer> attn_in = g->attn_norm[l] ? g->xb : g->x;
    int attn_stride = g->attn_norm[l] ? xdim : n_embd;
    if (m->deepseek2) {   // no QK norms, no gate; adapters at MLA's own sites (naive form)
        metal_enc_mla_project(F, l, attn_in, attn_stride);
        return;
    }
    if (front) {
        metal_fuse_announce();
        metal_front_announce(fpipe, g);
        // the megakernel is f16-only, so K and V rows are the same size
        uint64_t roff = metal_koff(g, m, l) +
            (uint64_t)model_kv_row_at(m, l, pos) * model_k_row_bytes(m, l);
        uint64_t roff_v = metal_voff(g, m, l) +
            (uint64_t)model_kv_row_at(m, l, pos) * model_v_row_bytes(m, l);
        attn_front_args fa = {
            n_embd, m->n_head, n_kv, hd, model_rope_dim(m, l) / 2,
            pos, m->rope_neox, model_rope_mscale(m, l), m->rms_eps,
            qw, kw, vw,
            g->bq[l] != nil, g->bk[l] != nil, g->bv[l] != nil,
            roff, roff_v,
            g->qn[l] != nil, g->kn[l] != nil };
        bool local = model_is_swa(m, l);
        [F->e setComputePipelineState:fpipe];
        [F->e setBuffer:qb offset:0 atIndex:0];
        [F->e setBuffer:g->x  offset:0 atIndex:1];
        [F->e setBuffer:g->attn_norm[l] offset:0 atIndex:2];
        [F->e setBuffer:g->q  offset:0 atIndex:3];
        [F->e setBuffer:g->kt offset:0 atIndex:4];
        [F->e setBuffer:g->vt offset:0 atIndex:5];
        [F->e setBuffer:metal_kbuf(g, m, l) offset:0 atIndex:6];
        [F->e setBuffer:metal_vbuf(g, m, l) offset:0 atIndex:7];
        [F->e setBuffer:(local && g->inv_freq_local) ? g->inv_freq_local
                                                  : g->inv_freq
              offset:0 atIndex:8];
        [F->e setBuffer:g->bq[l] ? g->bq[l] : g->dummy offset:0 atIndex:9];
        [F->e setBuffer:g->bk[l] ? g->bk[l] : g->dummy offset:0 atIndex:10];
        [F->e setBuffer:g->bv[l] ? g->bv[l] : g->dummy offset:0 atIndex:11];
        [F->e setBytes:&fa length:sizeof(fa) atIndex:12];
        [F->e setBuffer:g->qn[l] ? g->qn[l] : g->dummy offset:0 atIndex:13];
        [F->e setBuffer:g->kn[l] ? g->kn[l] : g->dummy offset:0 atIndex:14];
        g_disp.mv++;
        [F->e dispatchThreadgroups:MTLSizeMake(m->n_head + 2 * n_kv, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
    if (m->qwen35) {
        // Q and the output gate share one projection, interleaved per head (admission refuses a Q bias); an
        // adapter's attn_q delta lands on the fused output before the split, as model.c's LORA_HOOK does
        enc_mv_n(g, F->e, m, ly->wq, attn_in, 0, g->dn_qkv, 0,
                 n_embd, 2 * q_dim_l, nil, n, attn_stride, 2 * q_dim_l);
        enc_lora(g, F->e, l, LW_Q, attn_in, g->dn_qkv, n_embd, 2 * q_dim_l, n, attn_stride, 2 * q_dim_l);
        [F->e setComputePipelineState:g->p_q35_split];
        [F->e setBuffer:g->dn_qkv offset:0 atIndex:0];
        [F->e setBuffer:g->q offset:0 atIndex:1];
        [F->e setBuffer:g->agate offset:0 atIndex:2];
        [F->e setBytes:&q_dim_l length:4 atIndex:3];
        [F->e setBytes:&hd length:4 atIndex:4];
        [F->e setBytes:&q_dim length:4 atIndex:5];
        g_disp.elem++;
        [F->e dispatchThreads:MTLSizeMake(q_dim_l, n, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
    enc_mv_n(g, F->e, m, ly->wq, attn_in, 0, g->q,  0,
             n_embd, q_dim_l,  g->bq[l], n, attn_stride, q_dim);
    enc_lora(g, F->e, l, LW_Q, attn_in, g->q, n_embd, q_dim_l, n, attn_stride, q_dim);
    }
    // the output gate projects the same normed input as Q; xb is
    // overwritten by the wo matvec below, so project it here
    // spark2_5's gate projects to one value per head, not per output
    if (m->attn_out_gate && ly->wq_gate)
        enc_mv_n(g, F->e, m, ly->wq_gate, attn_in, 0, g->agate, 0,
                 n_embd, m->attn_gate_heads ? m->n_head : q_dim_l, nil, n, attn_stride, q_dim);
    if (owns_kv) {
        enc_mv_n(g, F->e, m, ly->wk, attn_in, 0, g->kt, 0,
                 n_embd, kv_dim_l, g->bk[l], n, attn_stride, kv_dim);
        enc_lora(g, F->e, l, LW_K, attn_in, g->kt, n_embd, kv_dim_l, n, attn_stride, kv_dim);
        // gemma-4 global layers publish no V projection: V is the raw K
        // projection, taken before K is normed/roped (as on the CPU path).
        if (ly->wv) {
            enc_mv_n(g, F->e, m, ly->wv, attn_in, 0, g->vt, 0,
                     n_embd, kv_dim_l, g->bv[l], n, attn_stride, kv_dim);
            enc_lora(g, F->e, l, LW_V, attn_in, g->vt, n_embd, kv_dim_l, n, attn_stride, kv_dim);
        }
    }
    }

    // Batched in grid.y rather than encoded once per token. Bit-identical:
    // each (head, column) pair was always an independent reduction, so
    // only the encoding changes. This was 65n of the 240n per-token
    // dispatches the census measured; the elementwise ops are the rest.
    // olmo2 (qk_norm_full) normalises across the whole projection width
    // (q_dim_l / kv_dim_l) rather than per head, via in-place k_rmsnorm.
    if (g->qn[l] && !front) {
        if (m->qk_norm_full)
            enc_rmsnorm_n(g, F->e, g->q, 0, g->q, 0, g->qn[l],
                          q_dim_l, m->rms_eps, n, q_dim, q_dim);
        else
            enc_qknorm_n(g, F->e, m, g->q, 0, g->qn[l], m->n_head, hd, n, q_dim);
    }
    if (owns_kv) {
        if (m->v_rmsnorm)
            enc_headnorm_n(g, F->e, m, ly->wv ? g->vt : g->kt, 0,
                           g->vt, 0, nil, n_kv, hd, n, kv_dim);
        if (g->kn[l] && !front) {
            if (m->qk_norm_full)
                enc_rmsnorm_n(g, F->e, g->kt, 0, g->kt, 0, g->kn[l],
                              kv_dim_l, m->rms_eps, n, kv_dim, kv_dim);
            else
                enc_qknorm_n(g, F->e, m, g->kt, 0, g->kn[l], n_kv, hd, n, kv_dim);
        }
    }
}

// Rotation and the KV store: nothing when the megakernel did both, one fused
// dispatch at decode where it is exact, else rope then store.
static void metal_enc_rope_store(metal_fwd *F, int l, const metal_layer_plan *P) {
    gpu_t *g = F->g;
    model_t *m = F->m;
    int n = F->n;
    int pos = F->pos;
    int q_dim = F->q_dim;
    int kv_dim = F->kv_dim;
    int hd = P->hd;
    int n_kv = P->n_kv;
    int q_dim_l = P->q_dim_l;
    int kv_dim_l = P->kv_dim_l;
    bool owns_kv = P->owns_kv;
    bool front = P->front;
    size_t row_b = model_k_row_bytes(m, l), vrow_b = model_v_row_bytes(m, l);
    int q8 = model_kv_kind_k(m), vq8 = model_kv_kind_v(m);   // cache KINDS
    int ku = q8 == 2 ? kv_dim_l / 16 : q8 ? kv_dim_l / 32 : kv_dim_l;
    int vu = vq8 == 2 ? kv_dim_l / 16 : vq8 ? kv_dim_l / 32 : kv_dim_l;
    int kv_units = ku > vu ? ku : vu;

    // rope/store/attention each take the batch in one dispatch: the
    // kernels derive their column's position from pos + col, so every
    // token still rotates at, writes to, and attends over exactly the
    // range a per-token submit gave it.
    if (front) return;   // the megakernel already did it
    // Decode fusion F1: rope(q)+rope(k)+f16 store in ONE dispatch
    // (budget: -2 dispatches x n_layer per token). q8 caches and
    // prefill keep the split path; byte identity is the gate.
    // (not on the one table: the fused kernel stores V from vt, the unrotated row, over the rotated K)
    bool fused_rs = n == 1 && !q8 && !vq8 && owns_kv && metal_fuse_on() &&
                    g->p_rope_store && model_layer_ropes(m, l) && !m->attn_temp_all && !g->kv_v_shared;
    if (fused_rs) {
        metal_fuse_announce();
        int half = model_rope_dim(m, l) / 2;
        uint64_t roff = metal_koff(g, m, l) +
                        (uint64_t)model_kv_row_at(m, l, pos) * row_b;
        uint64_t roff_v = metal_voff(g, m, l) +
                          (uint64_t)model_kv_row_at(m, l, pos) * vrow_b;
        rope_store_args ra = {
            m->n_head, n_kv, hd, half, pos, m->rope_neox,
            model_rope_mscale(m, l), 0, 0, 0, roff, roff_v, METAL_TAP_FIELDS(g, m, l) };
        bool local = model_is_swa(m, l);
        [F->e setComputePipelineState:g->p_rope_store];
        [F->e setBuffer:g->q  offset:0 atIndex:0];
        [F->e setBuffer:g->kt offset:0 atIndex:1];
        [F->e setBuffer:g->vt offset:0 atIndex:2];
        [F->e setBuffer:metal_kbuf(g, m, l) offset:0 atIndex:3];
        [F->e setBuffer:metal_vbuf(g, m, l) offset:0 atIndex:4];
        [F->e setBuffer:(local && g->inv_freq_local) ? g->inv_freq_local
                                                  : g->inv_freq
              offset:0 atIndex:5];
        [F->e setBytes:&ra length:sizeof(ra) atIndex:6];
        [F->e setBuffer:g->tapbuf ? g->tapbuf : g->dummy offset:0 atIndex:7];
        int threads = m->n_head * half + n_kv * half +
                      n_kv * (hd - 2 * half) + (kv_dim_l + 1) / 2;
        g_disp.rope++;
        [F->e dispatchThreads:MTLSizeMake(threads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    if (model_layer_ropes(m, l))
        enc_rope_n(g, F->e, m, g->q,  0, m->n_head, pos, l, n, q_dim);
    if (model_temp_applies(m, l)) {
        // The attention temperature: llama 4 applies it on the layers that
        // skipped rope (and only there), mistral3 on every layer after its
        // rotation (model_temp_applies, matching the CPU path and
        // llama.cpp). The factor is per POSITION, so unlike everything
        // else here it cannot be one batched dispatch; it is one scale
        // per column, the same shape the CUDA backend uses.
        for (int b = 0; b < n; b++) {
            float ts = model_attn_temp(m, pos + b);
            if (ts != 1.0f)
                enc_scale(g, F->e, g->q, foff((size_t)b * q_dim),
                          q_dim_l, ts);
        }
    }
    if (owns_kv) {
        if (model_layer_ropes(m, l))
            enc_rope_n(g, F->e, m, g->kt, 0, n_kv, pos, l, n, kv_dim);

        store_args sa = { kv_dim_l, q8, kv_dim, pos,
                          model_kv_is_ring(m, l) ? m->kv_ring : 0,
                          metal_koff(g, m, l), (uint64_t)row_b,
                          vq8, metal_voff(g, m, l), (uint64_t)vrow_b, METAL_TAP_FIELDS(g, m, l) };
        [F->e setComputePipelineState:g->p_store];
        [F->e setBuffer:g->kt offset:0 atIndex:0];
        // When V aliases K, store K once. The diagnostic tap still sees the rotated K in both slots.
        if (g->kv_v_shared) sa.vrow_b = 0;
        [F->e setBuffer:(g->kv_v_shared ? g->kt : g->vt) offset:0 atIndex:1];
        [F->e setBuffer:metal_kbuf(g, m, l) offset:0 atIndex:2];
        [F->e setBuffer:metal_vbuf(g, m, l) offset:0 atIndex:3];
        [F->e setBytes:&sa length:sizeof(sa) atIndex:4];
        [F->e setBuffer:g->tapbuf ? g->tapbuf : g->dummy offset:0 atIndex:5];
        g_disp.store++;
        [F->e dispatchThreads:MTLSizeMake(kv_units, n, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

// Attention over the cache: the chunked decode kernels when the span is long
// enough, else the single-pass (decode) or tiled (prefill) kernel. q, the
// cache and the output are arguments so the decode microbatch encodes each of
// its columns through the very selection a decode step makes (it ran the
// single-pass kernel for every column until 2026-10-21, so past the first
// chunk boundary, 128 positions, a slot's step differed from its sequential
// step in the last bits).
static void metal_enc_attn_core(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                                int l, int n, int pos, int q_dim, int xdim, int hd,
                                int n_kv, int window, id<MTLBuffer> q, NSUInteger q_off,
                                const gpu_t *kvg,
                                id<MTLBuffer> out, NSUInteger out_off, bool timing) {
    int q8 = model_kv_kind_k(m), vq8 = model_kv_kind_v(m);   // cache KINDS
    // R3.68: layer l's own K and V region buffers, from the gpu_t that holds
    // this sequence's cache (the lead's, or a microbatch column's)
    id<MTLBuffer> kc = metal_kbuf(kvg, m, l), vc = metal_vbuf(kvg, m, l);
    uint64_t koff = metal_koff(kvg, m, l), voff = metal_voff(kvg, m, l);

    // Chunked path: decode only (n == 1), long enough range to be
    // worth splitting, and a head_dim the partial buffer was sized
    // for. Everything else keeps the single-pass kernel, including
    // all of prefill -- which already has grid.y parallelism from the
    // batch and is the validated fast path.
    int a_t0 = (window > 0 && pos - window + 1 > 0) ? pos - window + 1 : 0;
    int a_span = pos - a_t0 + 1;
    if (n == 1) {
        // K and V, both read across the span this layer attends over.
        unsigned long long b = (unsigned long long)a_span
                             * (unsigned long long)model_kv_row_bytes_sum(m, l);
        if (window > 0) { g_disp.kv_swa += b; g_disp.kv_layers_swa++; }
        else            { g_disp.kv_global += b; g_disp.kv_layers_global++; }
        // ~4 device round-trips of the scores over the span, per head.
        g_disp.scores_bytes += 4ull * (unsigned long long)m->n_head
                             * (unsigned long long)a_span * sizeof(float);
    }
    int a_ov = metal_attn_chunk_override();
    int a_chunk, a_nch;
    // one group per KV head when several query heads share it
    int gqa_g = n_kv > 0 ? m->n_head / n_kv : 1;
    bool gqa = n == 1 && gqa_g > 1 && gqa_g <= 8 && m->n_head % n_kv == 0 &&
               !q8 && !vq8 && metal_attn_coop_on() && metal_attn_gqa_on() &&
               g->p_attn_chunk_gqa;
    if (a_ov == 0) { a_chunk = 0; a_nch = 0; }        // path disabled
    else if (a_ov > 0) {
        a_chunk = a_ov;
        a_nch = (a_span + a_chunk - 1) / a_chunk;
    } else {
        int want = METAL_ATTN_TARGET_GROUPS /
                   (gqa ? n_kv : m->n_head > 0 ? m->n_head : 1);
        if (want < 1) want = 1;
        if (want > METAL_ATTN_MAX_CHUNKS) want = METAL_ATTN_MAX_CHUNKS;
        a_chunk = (a_span + want - 1) / want;
        // floor, not veto: a target implying tiny chunks means "use the
        // smallest chunk worth having", and short context then drops to
        // the single-pass kernel through the n_chunks < 2 test below
        if (a_chunk < METAL_ATTN_MIN_CHUNK) a_chunk = METAL_ATTN_MIN_CHUNK;
        a_nch = (a_span + a_chunk - 1) / a_chunk;
    }
    if (n == 1 && a_nch >= 2 && a_nch <= METAL_ATTN_MAX_CHUNKS &&
        hd == model_head_dim(m, 0)) {
        attn_chunk_args ca = { hd, m->n_head, n_kv, m->n_ctx, pos,
                               koff,
                               model_attn_scale(m, l), q8, window,
                               a_chunk, a_nch,
                               model_kv_is_ring(m, l) ? m->kv_ring : 0,
                               voff, vq8 };
        bool coopc = metal_attn_coop_on() && g->p_attn_chunk_coop;
        // the grouped-head kernel is not a cooperative one: it ran under this
        // count until R6.149, so the cooperative gate read its dispatches
        if (coopc && !gqa) g_coop_dispatches++;
        if (gqa) g_gqa_dispatches++;
        id<MTLComputePipelineState> ap = gqa ? g->p_attn_chunk_gqa
                                       : coopc ? g->p_attn_chunk_coop
                                               : g->p_attn_chunk;
        [e setComputePipelineState:ap];
        kd_count(g, ap);
        [e setBuffer:q          offset:q_off atIndex:0];
        [e setBuffer:kc         offset:0 atIndex:1];
        [e setBuffer:vc         offset:0 atIndex:2];
        [e setBuffer:g->att     offset:0 atIndex:3];
        [e setBuffer:g->att_acc offset:0 atIndex:4];
        [e setBuffer:g->att_ms  offset:0 atIndex:5];
        [e setBytes:&ca length:sizeof(ca) atIndex:6];
        g_disp.attn_chunk++;
        [e dispatchThreadgroups:MTLSizeMake(gqa ? n_kv : m->n_head, a_nch, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        attn_comb_args cb = { hd, m->n_head, a_nch,
                              g->sinks[l] != nil };
        [e setComputePipelineState:g->p_attn_comb];
        [e setBuffer:g->att_acc offset:0 atIndex:0];
        [e setBuffer:g->att_ms  offset:0 atIndex:1];
        [e setBuffer:out        offset:out_off atIndex:2];
        [e setBytes:&cb length:sizeof(cb) atIndex:3];
        [e setBuffer:g->sinks[l] ? g->sinks[l] : g->dummy offset:0 atIndex:4];
        g_disp.attn_chunk++;
        [e dispatchThreadgroups:MTLSizeMake(m->n_head, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    attn_args aa = { hd, m->n_head, n_kv, m->n_ctx, pos,
                     koff,
                     model_attn_scale(m, l), q8, window,
                     g->sinks[l] != nil,
                     q_dim, m->n_head * m->n_ctx, xdim,
                     model_kv_is_ring(m, l) ? m->kv_ring : 0,
                     voff, vq8 };
    // Cooperative twin at decode only: the score loop is what
    // scatters, and at n > 1 each column has its own KV range, which
    // the coop form's simdgroup-per-row split does not describe.
    bool coop = (n == 1) && metal_attn_coop_on() && g->p_attn_coop;
    if (coop) g_coop_dispatches++;
    // Prefill: the tiled kernel, same arithmetic, shared KV reads.
    // Must agree with ATTN_TILE in kernels.metal.
    enum { ATTN_TILE = 8 };
    // Up to 512-wide heads under metal_attn_wide_on (R3.6.3.2): gemma-4's
    // 512-wide global layers took k_attn, one column a threadgroup over the
    // whole history, which was 66% of an 8K Bolt E4B prefill on the 8 GB
    // laptop; on the tile one such layer's attention runs about 7x faster,
    // with k_attn's bits.
    bool tile = (n > 1) && (hd <= 256 || (hd <= 512 && metal_attn_wide_on(m))) &&
                metal_attn_tile_on() && g->p_attn_tile;
    [e setComputePipelineState:tile ? g->p_attn_tile
                          : coop ? g->p_attn_coop : g->p_attn];
    kd_count(g, tile ? g->p_attn_tile : coop ? g->p_attn_coop : g->p_attn);
    [e setBuffer:kc     offset:0 atIndex:1];
    [e setBuffer:vc     offset:0 atIndex:2];
    [e setBuffer:g->att offset:0 atIndex:3];
    [e setBuffer:g->sinks[l] ? g->sinks[l] : g->dummy offset:0 atIndex:6];
    // Widest power-of-two threadgroup this pipeline allows, capped
    // at the red[] scratch in the kernel. The reduction halves tpg
    // each step, so a non-power-of-two would drop lanes silently.
    if (tile)
        // the tile's query staging, two float4 an element of the head;
        // never under the 256 elements it was a fixed array of, so a head
        // up to 256 wide keeps the threadgroup it had (8 KB of queries)
        [e setThreadgroupMemoryLength:(NSUInteger)(hd > 256 ? hd : 256) * 2 * 16 atIndex:0];
    NSUInteger amax = (tile ? g->p_attn_tile
                            : coop ? g->p_attn_coop : g->p_attn)
                          .maxTotalThreadsPerThreadgroup;
    if (amax > 256) amax = 256;   // measured optimum; red[] is sized to match
    NSUInteger atpg = 1;
    while (atpg * 2 <= amax) atpg *= 2;
    if (timing) {
        static _Atomic bool told;   // any slot may get here first (compat.h)
        if (plat_once(&told)) {
            fprintf(stderr, "metal-timing attn threadgroups=%d x %llu "
                    "threads (pipeline max %llu)\n", m->n_head,
                    (unsigned long long)atpg,
                    (unsigned long long)g->p_attn.maxTotalThreadsPerThreadgroup);
        }
    }
    // As many columns a dispatch as the score scratch holds (usually the
    // whole batch): a column's position, query and output are the kernel's
    // pos + col and col * stride, so a later dispatch is the same columns at
    // a later origin
    int sub = g->att_cols > 0 ? g->att_cols : 1;
    for (int c0 = 0; c0 < n; c0 += sub) {
        int32_t ns = n - c0 < sub ? n - c0 : sub;
        aa.pos = pos + c0;
        [e setBuffer:q   offset:q_off + foff((size_t)c0 * q_dim) atIndex:0];
        [e setBuffer:out offset:out_off + foff((size_t)c0 * xdim) atIndex:4];
        [e setBytes:&aa length:sizeof(aa) atIndex:5];
        g_disp.attn++;
        if (tile) {
            [e setBytes:&ns length:sizeof(ns) atIndex:7];
            g_tile_dispatches++;
            [e dispatchThreadgroups:MTLSizeMake(m->n_head,
                                             (ns + ATTN_TILE - 1) / ATTN_TILE, 1)
              threadsPerThreadgroup:MTLSizeMake(atpg, 1, 1)];
        } else {
            [e dispatchThreadgroups:MTLSizeMake(m->n_head, ns, 1)
              threadsPerThreadgroup:MTLSizeMake(atpg, 1, 1)];
        }
    }
}

static void metal_enc_attention(metal_fwd *F, int l, const metal_layer_plan *P) {
    gpu_t *g = F->g;
    metal_enc_attn_core(g, F->e, F->m, l, F->n, F->pos, F->q_dim, F->xdim, P->hd,
                        P->n_kv, P->window, g->q, 0, g, g->xb2, 0,
                        F->timing);
}

// The attention output: gate, output projection, post-norm, scale and the
// residual add (or F2a's fused add + FFN norm, which the FFN stage encodes).
static bool metal_enc_attn_out(metal_fwd *F, int l, const metal_layer_plan *P) {
    gpu_t *g = F->g;
    model_t *m = F->m;
    int n = F->n;
    int n_embd = F->n_embd;
    int q_dim = F->q_dim;
    int xdim = F->xdim;
    layer_t *ly = &m->layers[l];
    int q_dim_l = P->q_dim_l;
    bool f2a = P->f2a;
    if (!metal_nan_probe(F, g->xb2, (size_t)n * xdim, "attn-out", l)) return false;
    if (m->attn_gate_heads && ly->wq_gate)
        enc_head_sigmul_n(g, F->e, g->xb2, g->agate, q_dim_l, model_head_dim(m, l),
                          n, xdim, q_dim);
    else if ((m->attn_out_gate && ly->wq_gate) || m->qwen35)
        enc_elem_n(g, F->e, g->p_sigmul, g->xb2, 0, g->agate, 0,
                   q_dim_l, n, xdim, q_dim);
    if (m->deepseek2) {
        // the heads' values packed [H * vd] (model.c attn_output): the naive form's first vd of each head, or the
        // absorbed form's latent slice through kv_b's v-rows; then attn_output
        const int H = m->n_head, r = m->mla_kv_lora, rd = m->rope_dim, qk = m->mla_qk, vd = m->mla_v_dim;
        const mla_args a = { n, H, r, rd, model_head_dim(m, l), qk, qk - rd, vd, q_dim, F->kv_dim, xdim };
        const NSUInteger o_out = foff(metal_mla_off(m, n, MLA_OUT));
        if (m->mla_absorb) {
            [F->e setComputePipelineState:g->p_mla_out_absorb];
            [F->e setBuffer:g->xb2 offset:0 atIndex:0];
            [F->e setBuffer:g->mla_kvb[l] offset:0 atIndex:1];
            [F->e setBuffer:g->mla offset:o_out atIndex:2];
            [F->e setBytes:&a length:sizeof a atIndex:3];
        } else {
            [F->e setComputePipelineState:g->p_mla_pack];
            [F->e setBuffer:g->xb2 offset:0 atIndex:0];
            [F->e setBuffer:g->mla offset:o_out atIndex:1];
            [F->e setBytes:&a length:sizeof a atIndex:2];
        }
        [F->e dispatchThreads:MTLSizeMake((NSUInteger)H * vd, (NSUInteger)n, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        g_disp.elem++;
        enc_mv_n(g, F->e, m, ly->wo, g->mla, o_out, g->xb, 0, H * vd, n_embd, g->bo[l], n, H * vd, xdim);
        enc_lora_at(g, F->e, l, LW_O, g->mla, o_out, g->xb, 0, H * vd, n_embd, n, H * vd, xdim);
    } else {
    enc_mv_n(g, F->e, m, ly->wo, g->xb2, 0, g->xb, 0,
             q_dim_l, n_embd, g->bo[l], n, xdim, xdim);
    enc_lora(g, F->e, l, LW_O, g->xb2, g->xb, q_dim_l, n_embd, n, xdim, xdim);
    }
    if (!metal_nan_probe(F, g->xb, (size_t)n * xdim, "attn-wo", l)) return false;
    if (g->pan[l])
        enc_rmsnorm_n(g, F->e, g->xb, 0, g->xb, 0, g->pan[l],
                      n_embd, m->post_norm_eps, n, xdim, xdim);
    if (m->resid_scale != 1.0f)  // granite muP branch scale
        enc_scale_n(g, F->e, g->xb, 0, n_embd, m->resid_scale, n, xdim);
    // Fusion F2a: post-attention add + the FFN's leading norm, one
    // dispatch. Guarded off wherever anything sits between the two
    // (sandwich norm, muP scale, gemma dual-branch, debug probes).
    if (!f2a)
        enc_elem_n(g, F->e, g->p_add, g->x, 0, g->xb, 0, n_embd, n, n_embd, xdim);
    if (!metal_nan_probe(F, g->x, (size_t)n * n_embd, "post-attn-resid", l)) return false;
    return true;
}

// The FFN: MoE or dense, its post-norm and scale, and the residual add (or
// F2b's deferral into the next layer's attention norm).
static bool metal_enc_ffn(metal_fwd *F, int l, const metal_layer_plan *P) {
    gpu_t *g = F->g;
    model_t *m = F->m;
    int n = F->n;
    int n_embd = F->n_embd;
    int xdim = F->xdim;
    layer_t *ly = &m->layers[l];
    bool f2a = P->f2a;
    bool f2b = P->f2b;
    bool sum_add = P->sum_add;
    if (ly->moe_gemma || ly->is_moe) {
        if (f2a) {
            metal_fuse_announce();
            enc_add_xnorm(g, F->e, g->x, g->xb, g->xb, g->ffn_norm[l],
                            n_embd, m->rms_eps);
        }
        if (ly->moe_gemma)
            enc_gemma_moe_ffn_batch(g, F->e, m, ly, l, n, xdim, &F->cb, &F->e);
        else
            enc_moe_ffn_batch(g, F->e, m, ly, l, n, xdim, f2a, sum_add);
    } else {
        // gemma-4 E2B varies the FFN width per layer; hb/hb2 are sized
        // for the max, so pack the batch at THIS layer's width.
        int nff_l = ly->n_ff;
        if (f2a) {
            metal_fuse_announce();
            enc_add_xnorm(g, F->e, g->x, g->xb, g->xb, g->ffn_norm[l],
                            n_embd, m->rms_eps);
        } else if (g->ffn_norm[l])
        enc_xnorm_n(g, F->e, g->x, 0, g->xb, 0, g->ffn_norm[l],
                      n_embd, m->rms_eps, n, n_embd, xdim);
        id<MTLBuffer> ffn_in = g->ffn_norm[l] ? g->xb : g->x;
        int ffn_stride = g->ffn_norm[l] ? xdim : n_embd;
        if (!ly->w_gate && m->ffn_relu2) {
            // nemotron_h's gate-less MLP: down(relu(up(x))^2), the up adapter on the up output as the CPU's
            // LORA_HOOK puts it
            enc_mv_n(g, F->e, m, ly->w_up, ffn_in, 0, g->hb, 0,
                     n_embd, nff_l, nil, n, ffn_stride, nff_l);
            enc_lora(g, F->e, l, LW_UP, ffn_in, g->hb, n_embd, nff_l, n, ffn_stride, nff_l);
            int cnt = n * nff_l;
            [F->e setComputePipelineState:g->p_relu2];
            [F->e setBuffer:g->hb offset:0 atIndex:0];
            [F->e setBytes:&cnt length:4 atIndex:1];
            g_disp.elem++;
            [F->e dispatchThreads:MTLSizeMake(cnt, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (!ly->w_gate && m->ffn_act == ACT_XIELU) {
            // Apertus's gate-less MLP: down(xielu(up(x))), the up adapter on
            // the up output as the CPU's LORA_HOOK puts it, then xIELU in
            // place at this layer's effective parameters
            enc_mv_n(g, F->e, m, ly->w_up, ffn_in, 0, g->hb, 0,
                     n_embd, nff_l, nil, n, ffn_stride, nff_l);
            enc_lora(g, F->e, l, LW_UP, ffn_in, g->hb, n_embd, nff_l, n, ffn_stride, nff_l);
            int cnt = n * nff_l;
            float p4[4] = { m->xielu_an[l], m->xielu_ap[l], m->xielu_b[l], m->xielu_eps[l] };
            [F->e setComputePipelineState:g->p_xielu];
            [F->e setBuffer:g->hb offset:0 atIndex:0];
            [F->e setBytes:&cnt length:4 atIndex:1];
            [F->e setBytes:p4 length:sizeof p4 atIndex:2];
            g_disp.elem++;
            [F->e dispatchThreads:MTLSizeMake(cnt, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
        enc_mv_n(g, F->e, m, ly->w_gate, ffn_in, 0, g->hb,  0,
                 n_embd, nff_l, nil, n, ffn_stride, nff_l);
        enc_lora(g, F->e, l, LW_GATE, ffn_in, g->hb, n_embd, nff_l, n, ffn_stride, nff_l);
        enc_mv_n(g, F->e, m, ly->w_up,   ffn_in, 0, g->hb2, 0,
                 n_embd, nff_l, nil, n, ffn_stride, nff_l);
        enc_lora(g, F->e, l, LW_UP, ffn_in, g->hb2, n_embd, nff_l, n, ffn_stride, nff_l);
        // hb/hb2 are contiguous across the batch, so the activation is one
        // dispatch over the whole batch rather than n
        enc_elem(g, F->e, metal_act_pipeline(g, m), g->hb, 0, g->hb2, 0, n * nff_l);
        }
        enc_mv_n(g, F->e, m, ly->w_down, g->hb, 0, g->xb, 0,
                 nff_l, n_embd, nil, n, nff_l, xdim);
        enc_lora(g, F->e, l, LW_DOWN, g->hb, g->xb, nff_l, n_embd, n, nff_l, xdim);
    }
    if (!metal_nan_probe(F, g->xb, (size_t)n * xdim, "ffn-out", l)) return false;
    if (g->pfn[l])
        enc_rmsnorm_n(g, F->e, g->xb, 0, g->xb, 0, g->pfn[l],
                      n_embd, m->post_norm_eps, n, xdim, xdim);
    if (m->resid_scale != 1.0f)
        enc_scale_n(g, F->e, g->xb, 0, n_embd, m->resid_scale, n, xdim);
    // Fusion F2b (decided in metal_fwd_layer): defer this add into the next layer's
    // attention norm; F5 already folded it into the expert sum on the
    // layers it took.
    if (f2b)
        F->fuse_pending_add = true;
    else if (!sum_add)
    enc_elem_n(g, F->e, g->p_add, g->x, 0, g->xb, 0, n_embd, n, n_embd, xdim);
    return true;
}

// The layer's tail: the E-series branch, the output scale, the NaN trace,
// and on the last layer the head.
static bool metal_enc_layer_tail(metal_fwd *F, int l) {
    gpu_t *g = F->g;
    model_t *m = F->m;
    int n = F->n;
    int n_embd = F->n_embd;
    int xdim = F->xdim;
    int n_gpu_layers = F->n_gpu_layers;
    bool nantrace = F->nantrace;
    layer_t *ly = &m->layers[l];
    // Order matters: the E-series branch reads the post-FFN residual of
    // EVERY token, so it has to run before any token's output scale.
    if (ly->ple_gate) enc_ple(g, F->e, m, ly, l, n, xdim);
    if (ly->out_scale != 1.0f && ly->out_scale != 0.0f)
        enc_scale_n(g, F->e, g->x, 0, n_embd, ly->out_scale, n, n_embd);
    if (nantrace) {
        [F->e endEncoding];
        [F->cb commit];
        [F->cb waitUntilCompleted];
        if (metal_scan_bad((const float *)g->x.contents,
                           n * n_embd, "resid", l))
            return false;
        F->cb = [g->queue commandBuffer];
        F->e = [F->cb computeCommandEncoder];
    }
    // Only the last position's logits are ever read (see the return
    // below), and the vocab matmul is the widest in the model — doing it
    // for every prompt token was pure waste.
    if (l == m->n_layer - 1 && n_gpu_layers == m->n_layer) {
        // Speculative verify (model_forward_batch_keep) needs EVERY
        // column's logits — the head runs per column then. The normal
        // path keeps the last-column-only economy.
        int c0 = m->spec_want_all >= n ? 0 : n - 1;
        for (int c = c0; c < n; c++) {
            NSUInteger xo = foff((size_t)c * n_embd);
            NSUInteger xbo = foff((size_t)c * xdim);
            enc_xnorm(g, F->e, g->x, xo, g->xb, xbo, g->out_norm,
                        n_embd, m->rms_eps);
            enc_mv(g, F->e, m, m->output, g->xb, xbo, g->logits,
                   foff((size_t)c * m->n_vocab),
                   n_embd, m->n_vocab, nil);
        }
    }
    return true;
}

// A qwen35 Gated DeltaNet layer's mixer (R4.10): model.c's qwen35_linear on
// the device. The attention norm (or the previous layer's deferred add), the
// four projections, the conv over the layer's window and the window's slide,
// the q/k L2 norms, the recurrence over the n columns in order, the gated
// output norm, ssm_out, then the residual add (or F2a's fused add in the
// FFN's norm). An adapter's deltas follow each projection on its own output, in qwen35_linear's order, before
// the conv and the recurrence read any of them (enc_lora: LW_QKV, LW_ZGATE, LW_BETA, LW_ALPHA, LW_SSMO).
static bool metal_enc_dn(metal_fwd *F, int l, const metal_layer_plan *P) {
    gpu_t *g = F->g;
    model_t *m = F->m;
    layer_t *ly = &m->layers[l];
    int n = F->n, n_embd = F->n_embd, xdim = F->xdim;
    int sk = m->ssm.state, ng = m->ssm.groups, nh = m->ssm.v_heads;
    int inner = m->ssm.inner, hv = inner / nh, keydim = sk * ng;
    int convdim = 2 * keydim + inner, histn = m->ssm.conv_kernel - 1;
    if (F->fuse_pending_add) {
        enc_add_xnorm(g, F->e, g->x, g->xb, g->xb, g->attn_norm[l],
                        n_embd, m->rms_eps);
        F->fuse_pending_add = false;
    } else
        enc_xnorm_n(g, F->e, g->x, 0, g->xb, 0, g->attn_norm[l],
                      n_embd, m->rms_eps, n, n_embd, xdim);
    enc_mv_n(g, F->e, m, ly->wqkv, g->xb, 0, g->dn_qkv, 0,
             n_embd, convdim, nil, n, xdim, convdim);
    enc_lora(g, F->e, l, LW_QKV, g->xb, g->dn_qkv, n_embd, convdim, n, xdim, convdim);
    enc_mv_n(g, F->e, m, ly->wq_gate, g->xb, 0, g->dn_z, 0,
             n_embd, inner, nil, n, xdim, inner);
    enc_lora(g, F->e, l, LW_ZGATE, g->xb, g->dn_z, n_embd, inner, n, xdim, inner);
    enc_mv_n(g, F->e, m, ly->ssm_beta, g->xb, 0, g->dn_braw, 0,
             n_embd, nh, nil, n, xdim, nh);
    enc_lora(g, F->e, l, LW_BETA, g->xb, g->dn_braw, n_embd, nh, n, xdim, nh);
    enc_mv_n(g, F->e, m, ly->ssm_alpha, g->xb, 0, g->dn_araw, 0,
             n_embd, nh, nil, n, xdim, nh);
    enc_lora(g, F->e, l, LW_ALPHA, g->xb, g->dn_araw, n_embd, nh, n, xdim, nh);
    dn_args a = { n, convdim, histn, m->ssm.conv_kernel, convdim,
                  sk, ng, nh, hv, keydim, inner, DN_L2_EPS, m->rms_eps };
    NSUInteger co = sizeof(float) * (NSUInteger)model_rec_slot(m, l) * histn * convdim;
    NSUInteger so = sizeof(float) * (NSUInteger)model_rec_slot(m, l) * nh * hv * hv;
    id<MTLComputeCommandEncoder> e = F->e;
    [e setComputePipelineState:g->p_dn_conv];
    [e setBuffer:g->dn_qkv offset:0 atIndex:0];
    [e setBuffer:g->dn_conv offset:co atIndex:1];
    [e setBuffer:g->dn_cw[l] offset:0 atIndex:2];
    [e setBuffer:g->dn_aux offset:0 atIndex:3];
    [e setBytes:&a length:sizeof(a) atIndex:4];
    [e dispatchThreads:MTLSizeMake(convdim, n, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    if (histn) {
        [e setComputePipelineState:g->p_dn_ring];
        [e setBuffer:g->dn_qkv offset:0 atIndex:0];
        [e setBuffer:g->dn_conv offset:co atIndex:1];
        [e setBytes:&a length:sizeof(a) atIndex:2];
        [e dispatchThreads:MTLSizeMake(convdim, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    [e setComputePipelineState:g->p_dn_l2norm];
    [e setBuffer:g->dn_aux offset:0 atIndex:0];
    [e setBytes:&a length:sizeof(a) atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake(2 * ng, n, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e setComputePipelineState:g->p_dn_recur];
    [e setBuffer:g->dn_aux offset:0 atIndex:0];
    [e setBuffer:g->dn_braw offset:0 atIndex:1];
    [e setBuffer:g->dn_araw offset:0 atIndex:2];
    [e setBuffer:g->dn_dt[l] offset:0 atIndex:3];
    [e setBuffer:g->dn_A[l] offset:0 atIndex:4];
    [e setBuffer:g->dn_state offset:so atIndex:5];
    [e setBuffer:g->dn_y offset:0 atIndex:6];
    [e setBytes:&a length:sizeof(a) atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(hv, nh, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e setComputePipelineState:g->p_dn_gnorm];
    [e setBuffer:g->dn_y offset:0 atIndex:0];
    [e setBuffer:g->dn_z offset:0 atIndex:1];
    [e setBuffer:g->dn_nw[l] offset:0 atIndex:2];
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(nh, n, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    g_disp.elem += 3 + (histn ? 1 : 0);
    g_disp.rmsnorm += 2;
    enc_mv_n(g, e, m, ly->ssm_out, g->dn_y, 0, g->xb, 0,
             inner, n_embd, nil, n, inner, xdim);
    enc_lora(g, e, l, LW_SSMO, g->dn_y, g->xb, inner, n_embd, n, inner, xdim);
    if (!metal_nan_probe(F, g->xb, (size_t)n * xdim, "dn-out", l)) return false;
    if (m->resid_scale != 1.0f)  // granite muP branch scale (F2a stands down for it)
        enc_scale_n(g, F->e, g->xb, 0, n_embd, m->resid_scale, n, xdim);
    if (!P->f2a)
        enc_elem_n(g, F->e, g->p_add, g->x, 0, g->xb, 0, n_embd, n, n_embd, xdim);
    return metal_nan_probe(F, g->x, (size_t)n * n_embd, "post-dn-resid", l);
}

// A Mamba-2 hybrid layer's mixer (R4.10): model.c's mamba2_ssd_step on the
// device. The attention norm (or the deferred add), in_proj into
// [z | xBC | dt], the conv with its bias and silu over the layer's window and
// the window's slide, the selective scan, the silu(z) gate with the grouped
// RMS norm, ssm_out, the muP branch scale, then the residual add.
static bool metal_enc_m2(metal_fwd *F, int l, const metal_layer_plan *P) {
    gpu_t *g = F->g;
    model_t *m = F->m;
    layer_t *ly = &m->layers[l];
    int n = F->n, n_embd = F->n_embd, xdim = F->xdim;
    // an adapter's ssm_in and ssm_out deltas are encoded below (enc_lora); its other sites are the attention's
    // and the FFN's own
    int nh = m->ssm.v_heads, inner = m->ssm.inner, ds = m->ssm.state, ng = m->ssm.groups;
    int conv_dim = inner + 2 * ng * ds, d_in_proj = 2 * inner + 2 * ng * ds + nh;
    int histn = m->ssm.conv_kernel - 1;
    if (F->fuse_pending_add) {
        enc_add_xnorm(g, F->e, g->x, g->xb, g->xb, g->attn_norm[l],
                        n_embd, m->rms_eps);
        F->fuse_pending_add = false;
    } else
        enc_xnorm_n(g, F->e, g->x, 0, g->xb, 0, g->attn_norm[l],
                      n_embd, m->rms_eps, n, n_embd, xdim);
    enc_mv_n(g, F->e, m, ly->ssm_in, g->xb, 0, g->dn_qkv, 0,
             n_embd, d_in_proj, nil, n, xdim, d_in_proj);
    enc_lora(g, F->e, l, LW_SSMI, g->xb, g->dn_qkv, n_embd, d_in_proj, n, xdim, d_in_proj);
    m2_args a = { n, conv_dim, histn, m->ssm.conv_kernel, d_in_proj,
                  inner, ng, nh, inner / nh, ds, m->rms_eps };
    // k_dn_ring slides the window from the projection's xBC
    dn_args r = { n, conv_dim, histn, m->ssm.conv_kernel, d_in_proj,
                  0, 0, 0, 0, 0, 0, 0.0f, 0.0f };
    NSUInteger co = sizeof(float) * (NSUInteger)model_rec_slot(m, l) * histn * conv_dim;
    NSUInteger so = sizeof(float) * (NSUInteger)model_rec_slot(m, l) * nh * (inner / nh) * ds;
    id<MTLComputeCommandEncoder> e = F->e;
    [e setComputePipelineState:g->p_m2_conv];
    [e setBuffer:g->dn_qkv offset:0 atIndex:0];
    [e setBuffer:g->dn_conv offset:co atIndex:1];
    [e setBuffer:g->dn_cw[l] offset:0 atIndex:2];
    [e setBuffer:g->dn_cb[l] offset:0 atIndex:3];
    [e setBuffer:g->dn_aux offset:0 atIndex:4];
    [e setBytes:&a length:sizeof(a) atIndex:5];
    [e dispatchThreads:MTLSizeMake(conv_dim, n, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    if (histn) {
        [e setComputePipelineState:g->p_dn_ring];
        [e setBuffer:g->dn_qkv offset:sizeof(float) * (NSUInteger)inner atIndex:0];
        [e setBuffer:g->dn_conv offset:co atIndex:1];
        [e setBytes:&r length:sizeof(r) atIndex:2];
        [e dispatchThreads:MTLSizeMake(conv_dim, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    [e setComputePipelineState:g->p_m2_scan];
    [e setBuffer:g->dn_aux offset:0 atIndex:0];
    [e setBuffer:g->dn_qkv offset:0 atIndex:1];
    [e setBuffer:g->dn_dt[l] offset:0 atIndex:2];
    [e setBuffer:g->dn_A[l] offset:0 atIndex:3];
    [e setBuffer:g->dn_D[l] offset:0 atIndex:4];
    [e setBuffer:g->dn_state offset:so atIndex:5];
    [e setBuffer:g->dn_y offset:0 atIndex:6];
    [e setBytes:&a length:sizeof(a) atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(inner / nh, nh, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e setComputePipelineState:g->p_m2_gnorm];
    [e setBuffer:g->dn_y offset:0 atIndex:0];
    [e setBuffer:g->dn_qkv offset:0 atIndex:1];
    [e setBuffer:g->dn_nw[l] offset:0 atIndex:2];
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(ng, n, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    g_disp.elem += 2 + (histn ? 1 : 0);
    g_disp.rmsnorm += 2;
    enc_mv_n(g, e, m, ly->ssm_out, g->dn_y, 0, g->xb, 0,
             inner, n_embd, nil, n, inner, xdim);
    enc_lora(g, e, l, LW_SSMO, g->dn_y, g->xb, inner, n_embd, n, inner, xdim);
    if (!metal_nan_probe(F, g->xb, (size_t)n * xdim, "m2-out", l)) return false;
    if (m->resid_scale != 1.0f)  // granite muP branch scale (F2a stands down for it)
        enc_scale_n(g, F->e, g->xb, 0, n_embd, m->resid_scale, n, xdim);
    if (!P->f2a)
        enc_elem_n(g, F->e, g->p_add, g->x, 0, g->xb, 0, n_embd, n, n_embd, xdim);
    return metal_nan_probe(F, g->x, (size_t)n * n_embd, "post-m2-resid", l);
}

// An LFM2 short-convolution layer's mixer (R3.42): model.c's lfm2_shortconv
// on the device. The operator norm (or the deferred add), in_proj into
// [B | C | x], the FIR over the layer's window and the columns (B*x, gated by
// C) and the window's slide, out_proj, then the residual add.
static bool metal_enc_lfm2(metal_fwd *F, int l, const metal_layer_plan *P) {
    gpu_t *g = F->g;
    model_t *m = F->m;
    layer_t *ly = &m->layers[l];
    int n = F->n, n_embd = F->n_embd, xdim = F->xdim;
    // an adapter's shortconv.in_proj and shortconv.out_proj deltas follow their products (enc_lora, as model.c's hooks)
    int E = m->ssm.inner, histn = m->ssm.conv_kernel - 1;
    if (F->fuse_pending_add) {
        enc_add_xnorm(g, F->e, g->x, g->xb, g->xb, g->attn_norm[l],
                        n_embd, m->rms_eps);
        F->fuse_pending_add = false;
    } else
        enc_xnorm_n(g, F->e, g->x, 0, g->xb, 0, g->attn_norm[l],
                      n_embd, m->rms_eps, n, n_embd, xdim);
    enc_mv_n(g, F->e, m, ly->ssm_in, g->xb, 0, g->dn_qkv, 0,
             n_embd, 3 * E, nil, n, xdim, 3 * E);
    enc_lora(g, F->e, l, LW_SSMI, g->xb, g->dn_qkv, n_embd, 3 * E, n, xdim, 3 * E);
    lf_args a = { n, E, histn, m->ssm.conv_kernel, 3 * E };
    NSUInteger co = sizeof(float) * (NSUInteger)model_rec_slot(m, l) * histn * E;
    id<MTLComputeCommandEncoder> e = F->e;
    [e setComputePipelineState:g->p_lf_conv];
    [e setBuffer:g->dn_qkv offset:0 atIndex:0];
    [e setBuffer:g->dn_conv offset:co atIndex:1];
    [e setBuffer:g->dn_cw[l] offset:0 atIndex:2];
    [e setBuffer:g->dn_y offset:0 atIndex:3];
    [e setBytes:&a length:sizeof(a) atIndex:4];
    [e dispatchThreads:MTLSizeMake(E, n, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    if (histn) {
        [e setComputePipelineState:g->p_lf_ring];
        [e setBuffer:g->dn_qkv offset:0 atIndex:0];
        [e setBuffer:g->dn_conv offset:co atIndex:1];
        [e setBytes:&a length:sizeof(a) atIndex:2];
        [e dispatchThreads:MTLSizeMake(E, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    g_disp.elem += 1 + (histn ? 1 : 0);
    g_disp.rmsnorm += 1;
    enc_mv_n(g, e, m, ly->ssm_out, g->dn_y, 0, g->xb, 0,
             E, n_embd, nil, n, E, xdim);
    enc_lora(g, e, l, LW_SSMO, g->dn_y, g->xb, E, n_embd, n, E, xdim);
    if (!metal_nan_probe(F, g->xb, (size_t)n * xdim, "lfm2-out", l)) return false;
    if (!P->f2a)
        enc_elem_n(g, F->e, g->p_add, g->x, 0, g->xb, 0, n_embd, n, n_embd, xdim);
    return metal_nan_probe(F, g->x, (size_t)n * n_embd, "post-lfm2-resid", l);
}

// One layer: its fusion decisions, then its stages in order.
static bool metal_fwd_layer(metal_fwd *F, int l) {
    gpu_t *g = F->g;
    model_t *m = F->m;
    int n = F->n;
    int n_gpu_layers = F->n_gpu_layers;
    bool nantrace = F->nantrace;
    int nanstage = F->nanstage;
    layer_t *ly = &m->layers[l];
    int hd = model_head_dim(m, l);
    int n_kv = model_n_head_kv(m, l);
    int q_dim_l = model_q_dim(m, l);
    int kv_dim_l = model_kv_dim(m, l);
    int window = model_is_swa(m, l) ? m->swa_window : 0;
    // Weight-heavy projections run ONCE for the whole batch: the simdgroup
    // walks its weight row per column, so the row is fetched from device
    // memory on the first token and cached for the rest. Per-token submits
    // instead re-streamed every weight matrix n times, which is why Metal
    // prefill used to run at decode speed. Bit-identical either way.
    bool owns_kv = model_kv_owner(m, l) == l;
    // The attention-front megakernel: norm + q/k/v + rope + store in ONE
    // dispatch (kernels.metal explains why the walk is cut exactly
    // here). Models it cannot serve byte-exactly stay on the split path.
    // An adapter adds its delta after each projection, so a block that
    // carries one keeps the split path the delta can be encoded into.
    // mistral3's attention temperature scales Q after its rope, which
    // neither fused kernel carries: it keeps the split path too.
    id<MTLComputePipelineState> fpipe =
        n == 1 && metal_fuse_on() && !g->lora_a && !ly->skip_mixer && !m->attn_temp_all && !m->deepseek2
            ? metal_front_pipe(g, m, l) : nil;
    bool front = fpipe != nil;
    uint64_t qw = 0, kw = 0, vw = 0;
    id<MTLBuffer> qb = nil;
    if (front) {
        uint64_t kwo = 0, vwo = 0;
        qb = metal_wbuf_for(g, (uint64_t)(uintptr_t)ly->wq->data,
                            ly->wq->nbytes, &qw);
        id<MTLBuffer> kb = metal_wbuf_for(g,
            (uint64_t)(uintptr_t)ly->wk->data, ly->wk->nbytes, &kwo);
        id<MTLBuffer> vb = metal_wbuf_for(g,
            (uint64_t)(uintptr_t)ly->wv->data, ly->wv->nbytes, &vwo);
        kw = kwo; vw = vwo;
        if (!(qb && qb == kb && qb == vb)) front = false;
    }
    // A removed sublayer (--remove-sublayer) is not encoded at all: the
    // residual stream passes the branch untouched, as on the CPU. The
    // fusions that fold a branch's residual add into a neighbouring norm
    // have nothing to fold where the branch is gone, so they stand down
    // around it: F2a needs this block's attention AND its FFN norm, F2b
    // needs this block's FFN and the next block's attention norm.
    bool f2a = n == 1 && metal_fuse_on() && g->p_add_rmsnorm &&
               !g->pan[l] && g->ffn_norm[l] && m->resid_scale == 1.0f && !nanstage &&
               !ly->moe_gemma && !ly->skip_mixer && !ly->skip_ffn;
    bool f2b = n == 1 && metal_fuse_on() && g->p_add_rmsnorm &&
               !g->pfn[l] && m->resid_scale == 1.0f && !ly->ple_gate &&
               (ly->out_scale == 1.0f || ly->out_scale == 0.0f) &&
               !nantrace && !nanstage && l + 1 < n_gpu_layers &&
               n_gpu_layers == m->n_layer &&
               g->attn_norm[l + 1] &&
               !ly->skip_ffn && !m->layers[l + 1].skip_mixer &&
               !metal_front_capable(g, m, l + 1);
    bool sum_add = n == 1 && metal_fuse_on() && !f2b && ly->is_moe &&
                   !ly->moe_gemma && !ly->w_up_shexp && !ly->ffn_latent_down && !g->pfn[l] &&
                   m->resid_scale == 1.0f && !ly->ple_gate &&
                   !nantrace && !nanstage;
    metal_layer_plan P = { hd, n_kv, q_dim_l, kv_dim_l, window, owns_kv, fpipe, front, qw, kw, vw, qb, f2a, f2b, sum_add };
    if (m->qwen35 && ly->recurrent) {
        if (!metal_enc_dn(F, l, &P)) return false;
    } else if ((m->granite_hybrid || m->nemotron_h) && ly->recurrent) {
        if (!metal_enc_m2(F, l, &P)) return false;
    } else if (m->lfm2 && ly->recurrent) {
        if (!metal_enc_lfm2(F, l, &P)) return false;
    } else if (!ly->skip_mixer) {
        metal_enc_attn_in(F, l, &P);
        metal_enc_rope_store(F, l, &P);
        metal_enc_attention(F, l, &P);
        if (!metal_enc_attn_out(F, l, &P)) return false;
    }
    if (!ly->skip_ffn && !metal_enc_ffn(F, l, &P)) return false;
    return metal_enc_layer_tail(F, l);
}

// The command buffer committed and waited on, its failure checked, the
// traces and the census written, the last column's logits returned.
static float *metal_fwd_submit(metal_fwd *F, double t_enc0) {
    gpu_t *g = F->g;
    model_t *m = F->m;
    int n = F->n;
    int pos = F->pos;
    [F->e endEncoding];
    double t_enc1 = F->timing ? CFAbsoluteTimeGetCurrent() : 0;
    [F->cb commit];
    [F->cb waitUntilCompleted];
    if (F->timing) {
        double now = CFAbsoluteTimeGetCurrent();
        double gpu = [F->cb GPUEndTime] - [F->cb GPUStartTime];
        fprintf(stderr, "metal-timing n=%d encode=%.2fms submit+wait=%.2fms "
                "gpu=%.2fms total=%.2fms\n", n,
                (t_enc1 - t_enc0) * 1e3, (now - t_enc1) * 1e3, gpu * 1e3,
                (now - t_enc0) * 1e3);
    }
    if (metal_command_failed(F->cb)) {
        metal_format_cb_error(g->last_error, sizeof g->last_error,
                              "command buffer failed", F->cb);
        metal_report_cb_error("command buffer failed", "falling back to CPU", F->cb);
        return NULL;
    }
    // A binding this encoder could not place makes every number it produced
    // meaningless, including the ones written before the bad dispatch.
    if (g->bind_failed) return NULL;
    metal_moe_route_trace(g, m, n);
    metal_moe_full_trace(g, m, n, pos);
    if (metal_env_on("RUNNER_METAL_STATS")) {
        unsigned long tot = g_disp.mm + g_disp.mv + g_disp.mvf +
                            g_disp.rmsnorm + g_disp.qknorm + g_disp.headnorm +
                            g_disp.rope + g_disp.store + g_disp.attn +
                            g_disp.attn_chunk + g_disp.elem + g_disp.moe;
        fprintf(stderr, "metal: native prompt batch n=%d command_buffers=1\n", n);
        // Per-kind census for this forward, so "which kinds scale with n"
        // can be read straight off two runs at different batch sizes rather
        // than inferred from throughput. Counters are cumulative over the
        // process; take differences across forwards.
        if (g_disp.kv_global || g_disp.kv_swa)
            fprintf(stderr, "metal-kv decode-cumulative: global %llu B over %lu "
                    "layer-dispatches | sliding %llu B over %lu | sliding share "
                    "%.1f%%\n",
                    g_disp.kv_global, g_disp.kv_layers_global,
                    g_disp.kv_swa, g_disp.kv_layers_swa,
                    100.0 * (double)g_disp.kv_swa
                        / (double)(g_disp.kv_swa + g_disp.kv_global));
        if (g_disp.scores_bytes)
            fprintf(stderr, "metal-scores decode-cumulative: %llu B (ah "
                    "round-trips) = %.1f%% of KV read\n", g_disp.scores_bytes,
                    100.0 * (double)g_disp.scores_bytes
                        / (double)(g_disp.kv_swa + g_disp.kv_global));
        fprintf(stderr, "metal-census n=%d total=%lu | mm=%lu mv=%lu mvf=%lu "
                "rmsnorm=%lu qknorm=%lu headnorm=%lu rope=%lu store=%lu "
                "attn=%lu(tile %lu) attn_chunk=%lu(coop %lu, gqa %lu) elem=%lu moe=%lu\n",
                n, tot, g_disp.mm, g_disp.mv, g_disp.mvf, g_disp.rmsnorm,
                g_disp.qknorm, g_disp.headnorm, g_disp.rope, g_disp.store,
                g_disp.attn, g_tile_dispatches, g_disp.attn_chunk, g_coop_dispatches,
                g_gqa_dispatches,
                g_disp.elem, g_disp.moe);
    }
    return (float *)g->logits.contents + (size_t)(n - 1) * m->n_vocab;
}

static float *gpu_forward_native_batch(model_t *m, const int32_t *tokens,
                                       int n, int pos) {
    gpu_t *g = m->gpu;
    if (!metal_kv_covers(g, pos + n)) return NULL;
    g->route_pos = pos;
    int n_embd = m->n_embd;
    int q_dim  = m->n_head * m->head_dim;
    int kv_dim = m->n_head_kv * m->head_dim;
    int xdim   = q_dim > n_embd ? q_dim : n_embd;

    metal_fwd_embed(m, g, tokens, n);

    bool nantrace = metal_nan_trace();
    int  nanstage = metal_nan_stage() >= 2;
    // RUNNER_METAL_TIMING=1: split a forward into the CPU time spent encoding
    // dispatches and the GPU time actually executing them. Decode on Metal is
    // slower than CPU on an M1 and the two candidate explanations -- encode
    // overhead at ~420 dispatches per token, versus the kernels themselves --
    // are indistinguishable from throughput alone.
    int timing = metal_timing_on();
    double t_enc0 = timing ? CFAbsoluteTimeGetCurrent() : 0;
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];

    // Partial split: only the leading gpu_layers run here.
    int n_gpu_layers = m->gpu_layers > 0 && m->gpu_layers < m->n_layer
                     ? m->gpu_layers : m->n_layer;
    metal_fwd F = { m, g, cb, e, n, pos, n_embd, q_dim, kv_dim, xdim, n_gpu_layers,
                    nantrace, nanstage, timing, false };
    for (int l = 0; l < n_gpu_layers; l++)
        if (!metal_fwd_layer(&F, l)) return NULL;
    return metal_fwd_submit(&F, t_enc0);
}


// n queued pairs (h from model.c's queue at slot0, or the chained hidden m->mtp_hid when `chained`) at positions
// pos..pos+n-1: the block's KV rows written, and with want_logits the last row's head logits in m->mtp_logits and its
// head-normed hidden in m->mtp_hid. The router's replay table and the adapter's deltas index the backbone's layers,
// so neither is bound for the block (the CPU head reads neither for it). Counted per run and row.
static _Atomic unsigned long metal_mtp_runs, metal_mtp_rows, metal_mtp_failed;
unsigned long gpu_metal_mtp_runs(unsigned long *rows, unsigned long *failed) {
    if (rows) *rows = metal_mtp_rows;
    if (failed) *failed = metal_mtp_failed;
    return metal_mtp_runs;
}

bool gpu_mtp_run(model_t *m, bool chained, int slot0, const int32_t *tok, int n, int pos, bool want_logits) {
    @autoreleasepool {
    gpu_t *g = (gpu_t *)m->gpu;
    if (!gpu_mtp_bound(m) || n < 1 || n > 64 || (chained && n != 1) || pos < 0 || pos > m->n_ctx - n ||
        slot0 < 0 || slot0 > m->n_batch - n || !tok || (chained ? !m->mtp_hid : !m->mtp_h))
        return false;
    char why[256];
    if (model_test_mtp_head_fail() || !gpu_kv_reserve(m, pos + n, why, sizeof why) ||
        !metal_kv_covers(g, pos + n) || !metal_ensure_batch(g, m, n)) {
        metal_mtp_failed++;
        return false;
    }
    if (m->layers[m->n_layer].is_moe) {
        // Both the selected experts and the optional trace are indexed by absolute layer.
        size_t rows = (size_t)n * (size_t)(m->n_layer + 1);
        size_t slots = rows * m->n_expert_used;
        if (g->moe_sel.length < slots * sizeof(int) || g->moe_selw.length < slots * sizeof(float) ||
            (g->moe_trace_logits && g->moe_trace_logits.length < rows * m->n_expert * sizeof(float))) {
            fprintf(stderr, "gpu: MTP router buffers do not cover the predictor block\n");
            metal_mtp_failed++;
            return false;
        }
    }
    const int E = m->n_embd, nv = m->n_vocab;
    float *in = (float *)g->mtp_in.contents;
    const size_t ers = ggml_row_size(m->mtp_embd->type, E);
    for (int b = 0; b < n; b++) {
        int32_t id = tok[b] < 0 || tok[b] >= nv ? 0 : tok[b];
        float *er = in + (size_t)b * E;
        dequant_row(m->mtp_embd->type, (const uint8_t *)m->mtp_embd->data + (size_t)id * ers, er, E);
        if (m->mtp_embd->scale != 1.0f)
            for (int i = 0; i < E; i++) er[i] *= m->mtp_embd->scale;
    }
    const float *h = chained ? m->mtp_hid : m->mtp_h + (size_t)slot0 * m->mtp_hw;
    memcpy(in + (size_t)64 * E, h, sizeof(float) * (size_t)n * E);
    int q_dim = m->n_head * m->head_dim, kv_dim = m->n_head_kv * m->head_dim;
    int xdim = q_dim > E ? q_dim : E;
    // A KV tap is sized for the trunk only, as are replay and LoRA.
    id<MTLBuffer> tap = g->tapbuf;
    g->tapbuf = nil;
    id<MTLBuffer> replay = g->replay_tab;
    id<MTLBuffer> *lora_a = g->lora_a;
    g->replay_tab = nil;
    g->lora_a = NULL;
    g->route_pos = pos;
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    // [enorm(e) ; hnorm(h)] per pair, then eh_proj over the pairs into the block's residual rows
    enc_rmsnorm_n(g, e, g->mtp_in, 0, g->mtp_cat, 0, g->mtp_enorm, E, m->rms_eps, n, E, 2 * E);
    enc_rmsnorm_n(g, e, g->mtp_in, foff((size_t)64 * E), g->mtp_cat, foff((size_t)E), g->mtp_hnorm, E,
                  m->rms_eps, n, E, 2 * E);
    enc_mv_n(g, e, m, m->mtp_eh_proj, g->mtp_cat, 0, g->x, 0, 2 * E, E, nil, n, 2 * E, E);
    metal_fwd F = { m, g, cb, e, n, pos, E, q_dim, kv_dim, xdim, m->n_layer, false, 0, 0, false };
    bool ok = metal_fwd_layer(&F, m->n_layer);
    if (ok && want_logits) {
        enc_rmsnorm_n(g, F.e, g->x, foff((size_t)(n - 1) * E), g->xb, 0, g->mtp_hdnorm, E, m->rms_eps, 1, E, E);
        enc_mv(g, F.e, m, m->mtp_head, g->xb, 0, g->mtp_logits, 0, E, nv, nil);
    }
    [F.e endEncoding];
    [F.cb commit];
    [F.cb waitUntilCompleted];
    g->tapbuf = tap;
    g->replay_tab = replay;
    g->lora_a = lora_a;
    if (!ok || metal_command_failed(F.cb) || g->bind_failed) {
        fprintf(stderr, "gpu: the MTP head's device run failed; drafts from it stop\n");
        metal_mtp_failed++;
        return false;
    }
    if (want_logits) {
        memcpy(m->mtp_logits, g->mtp_logits.contents, sizeof(float) * (size_t)nv);
        memcpy(m->mtp_hid, g->xb.contents, sizeof(float) * (size_t)E);
    }
    metal_mtp_runs++;
    metal_mtp_rows += (unsigned long)n;
    return true;
    }
}

// default-ON env switch: unset means on; "0"/"off" disables.
static bool metal_env_default_on(const char *name) {
    const char *v = getenv(name);
    return !v || !*v || (strcmp(v, "0") && strcmp(v, "off"));
}

// ---------------------------------------------------- Metal microbatch decode
//
// N slots share one weight sweep per decode step: projections as multi-column
// identity matvecs (enc_mv_cols, BIT-IDENTICAL to sequential decode); rope, KV
// store and attention one dispatch per column (own position, own slot's KV),
// the solo kernels on the solo data. CUDA's fwd_batch keeps the same twin rule.
struct gpu_batch {
    model_t     **seqs;    // borrowed
    int           n;
    gpu_t        *lead;    // whose queue/scratch encode the step
    int           n_vocab, n_embd, xdim;
    bool          last_tiles; // actual dispatches, not the configured policy
    id<MTLBuffer> logits_n;   // [MODEL_BATCH_MAX][n_vocab]
};

static void metal_batch_miss_add(int *arr, int *cnt, int cap, int type) {
    for (int i = 0; i < *cnt; i++)
        if (arr[i] == type) return;
    if (*cnt < cap) arr[(*cnt)++] = type;
}

// Dense gated transformers only, full offload, uniform engine config across
// the slots. Everything else decodes sequentially — correctness first, and
// the decline list mirrors CUDA's for the same reasons (no MoE/dual-branch
// path here, no recurrent mixer, no output gate, no per-layer embeddings).
static bool metal_batch_eligible(model_t **seqs, int n, gpu_t **lead_out,
                                 char *why, size_t why_cap) {
    if (why && why_cap) why[0] = '\0';
    if (n < 2) {
        if (why && why_cap) snprintf(why, why_cap, "single slot (--parallel 1)");
        return false;
    }
    if (!metal_env_default_on("RUNNER_METAL_BATCH")) {
        if (why && why_cap) snprintf(why, why_cap, "disabled by RUNNER_METAL_BATCH=0");
        return false;
    }
    model_t *m0 = seqs[0];
    if (m0 && m0->ink2) {
        if (why && why_cap)
            snprintf(why, why_cap, "Inkling 2 runs one stream at a time (no decode microbatch)");
        return false;
    }
    gpu_t *lead = NULL;
    for (int i = 0; i < n; i++) {
        model_t *m = seqs[i];
        if (!m || !m->gpu) {
            if (why && why_cap) snprintf(why, why_cap, "no GPU offload (CPU route)");
            return false;
        }
        gpu_t *g = (gpu_t *)m->gpu;
        if (m->gpu_layers < m->n_layer) {
            if (why && why_cap)
                snprintf(why, why_cap,
                         "partial GPU offload (%d/%d layers on GPU; microbatch requires full offload)",
                         m->gpu_layers, m->n_layer);
            return false;
        }
        if (g->lora_a || m->lora) {
            if (why && why_cap)
                snprintf(why, why_cap, "LoRA adapter loaded (microbatch does not apply adapters yet)");
            return false;
        }
        if (m->n_expert > 0) {
            if (why && why_cap)
                snprintf(why, why_cap, "MoE model (%d experts; sparse experts have no microbatch path yet)",
                         m->n_expert);
            return false;
        }
        if (m->qwen35 || m->granite_hybrid || m->nemotron_h) {
            if (why && why_cap)
                snprintf(why, why_cap, "recurrent/hybrid architecture has no Metal microbatch path");
            return false;
        }
        if (m->attn_out_gate) {
            if (why && why_cap)
                snprintf(why, why_cap, "attention output gate has no Metal microbatch path");
            return false;
        }
        if (m->n_embd_ple > 0) {
            if (why && why_cap)
                snprintf(why, why_cap, "per-layer embeddings have no Metal microbatch path");
            return false;
        }
        for (int l = 0; l < m->n_layer; l++) {
            if (m->layers[l].moe_gemma) {
                if (why && why_cap)
                    snprintf(why, why_cap, "MoE model (Gemma-4 dual-branch FFN has no microbatch path yet)");
                return false;
            }
            if (m->layers[l].is_moe) {
                if (why && why_cap)
                    snprintf(why, why_cap, "MoE model (sparse experts have no microbatch path yet)");
                return false;
            }
            if (m->layers[l].recurrent) {
                if (why && why_cap)
                    snprintf(why, why_cap, "recurrent architecture has no Metal microbatch path");
                return false;
            }
            if (m->layers[l].skip_mixer || m->layers[l].skip_ffn) {
                if (why && why_cap)
                    snprintf(why, why_cap, "skipped-layer architecture has no Metal microbatch path");
                return false;
            }
        }
        if (model_kv_ring_active(m)) {
            if (why && why_cap)
                snprintf(why, why_cap, "sliding-window KV ring has no Metal microbatch path");
            return false;
        }
        if (m->n_vocab != m0->n_vocab || m->n_embd != m0->n_embd ||
            m->n_ctx != m0->n_ctx || m->kv_q8 != m0->kv_q8 ||
            m->kv_fp4 != m0->kv_fp4 || m->kv_split != m0->kv_split ||
            m->n_layer != m0->n_layer) {
            if (why && why_cap)
                snprintf(why, why_cap, "slots differ in model geometry or KV cache type");
            return false;
        }
        // every projection this walk will hand to enc_mv_cols needs the
        // identity matvec kernel for its type; collect all missing types
        int miss_types[64];
        int n_miss = 0;
        const gguf_tensor *ws0[] = { m->output, m->tok_embd };
        for (size_t k = 0; k < sizeof(ws0) / sizeof(*ws0); k++)
            if (ws0[k] && !g->p_mv[ws0[k]->type])
                metal_batch_miss_add(miss_types, &n_miss, 64, ws0[k]->type);
        for (int l = 0; l < m->n_layer; l++) {
            const layer_t *ly = &m->layers[l];
            if (m->deepseek2 || !ly->wq || !ly->wo || !ly->w_gate || !ly->w_up || !ly->w_down) {
                if (why && why_cap)
                    snprintf(why, why_cap, "ungated or non-standard transformer layer has no microbatch path");
                return false;
            }
            const gguf_tensor *ws[] = { ly->wq, ly->wk, ly->wv, ly->wo,
                                        ly->w_gate, ly->w_up, ly->w_down };
            for (size_t k = 0; k < sizeof(ws) / sizeof(*ws); k++)
                if (ws[k] && !g->p_mv[ws[k]->type])
                    metal_batch_miss_add(miss_types, &n_miss, 64, ws[k]->type);
        }
        if (n_miss > 0) {
            if (why && why_cap) {
                size_t pos = 0;
                int w = snprintf(why, why_cap, "tensor types lack batched kernels: ");
                if (w > 0) pos = (size_t)w < why_cap ? (size_t)w : why_cap - 1;
                for (int mi = 0; mi < n_miss && pos + 1 < why_cap; mi++) {
                    w = snprintf(why + pos, why_cap - pos, "%s%s",
                                 mi ? ", " : "", ggml_type_name(miss_types[mi]));
                    if (w > 0) pos += (size_t)w < why_cap - pos ? (size_t)w : why_cap - pos - 1;
                }
            }
            return false;
        }
        if (!lead) lead = g;
    }
    *lead_out = lead;
    return true;
}

// Unified memory: g->x and g->logits contents are host pointers, so the
// speculative verify walk can read the batch's hidden work directly. The
// forward emits per-column heads when model_forward_batch_keep asked for
// them (m->spec_want_all), and row logits are just offsets into g->logits.
bool gpu_spec_keep_ok(const model_t *m) {
    (void)m;
    return true;
}

// The KV buffer is the host cache: a host write is already the device's.
void gpu_kv_host_wrote(model_t *m, int lo) { (void)m; (void)lo; }
bool gpu_kv_sync_host(model_t *m, int upto) { (void)m; (void)upto; return true; }
void gpu_kv_dirty_range(const model_t *m, int *lo, int *hi) { (void)m; if (lo) *lo = 0; if (hi) *hi = 0; }
void gpu_test_set_kv_sync_fail(bool on) { (void)on; }

// g->x holds every column's residual after the last layer (the head norms
// into xb), and the buffer is host-visible: the same copy a partial split
// makes at its boundary. The wide hyper-connection residual is not handed.
bool gpu_hidden_rows_ok(const model_t *m) {
    return m && !m->hyper_conn;
}

// The selections enc_mv_n, attention and the MoE prefill make (plan P1;
// docs/kernel-routes.md has each one's obligation): decode fusion, the
// simdgroup prefill GEMM, the fast or identity decode matvec, the
// cooperative or identity attention read, grouped-MMA MoE prefill and its
// staging, and the decode microbatch's opt-in tiles (micro=tiles, named only
// when on), and " attn_wide=on" where the prefill tile takes a head wider than
// 256. tensor=off stays in the formatted string so existing Metal receipts
// still match under --verify after R3.84 retired RUNNER_METAL_TENSOR.
const char *gpu_route_detail(const model_t *m) {
    const gpu_t *g = m ? (const gpu_t *)m->gpu : NULL;
    static _Thread_local char buf[176];
    bool wide = false;
    if (m && metal_attn_tile_on() && metal_attn_wide_on(m))
        for (int l = 0; l < m->n_layer && !wide; l++) {
            int hd = model_head_dim(m, l);
            wide = hd > 256 && hd <= 512;
        }
    int moe = metal_moe_mm_on();
    snprintf(buf, sizeof buf, "fusion=%s mm=%s mv=%s attn=%s%s%s%s tensor=off%s",
             metal_fuse_on() ? "on" : "off", metal_mm_on() ? "on" : "off",
             metal_mv_state() == MV_ALL ? "fast"
             : metal_mv_state() == MV_Q4_K && g && g->mv_q4k_default
                 ? (metal_mvg_on() ? "mvg-q4_K>=" MV_STR(MV_Q4K_FAST_MIN) "+q6_K>=" MV_STR(MV_Q6K_FAST_MIN) "|rows>=" MV_STR(MV_Q6K_TALL_MIN)
                                   : "fast-q4_K>=" MV_STR(MV_Q4K_FAST_MIN)) : "identity",
             metal_attn_coop_on() ? "coop" : "identity",
             wide ? " attn_wide=on" : "",
             m && m->n_expert > 0 ? " moe_mm=" : "",
             m && m->n_expert > 0 ? (moe == 2 ? "half" : moe ? "f32" : "off") : "",
             metal_batch_tiles_on() ? " micro=tiles" : "");
    return buf;
}

float *gpu_spec_logits(model_t *mm, int row) {
    gpu_t *g = (gpu_t *)mm->gpu;
    if (!g || !g->logits) return NULL;
    return (float *)g->logits.contents + (size_t)row * mm->n_vocab;
}

gpu_batch *gpu_batch_create(model_t **seqs, int n, char *why, size_t why_cap) {
    @autoreleasepool {
    gpu_t *lead = NULL;
    if (!metal_batch_eligible(seqs, n, &lead, why, why_cap)) return NULL;
    model_t *m0 = seqs[0];
    // The lead's scratch for every width the batch can take, now, before any
    // request exists. Growing it per step replaced g->logits while the lead's
    // own slot, between its prefill and its first pick, still pointed into it.
    if (!metal_ensure_batch(lead, m0, n < MODEL_BATCH_MAX ? n : MODEL_BATCH_MAX)) {
        fprintf(stderr, "gpu: Metal batch scratch allocation failed, using "
                "sequential GPU forwards\n");
        if (why && why_cap) snprintf(why, why_cap, "Metal batch scratch allocation failed");
        return NULL;
    }
    gpu_batch *b = calloc(1, sizeof(gpu_batch));
    if (!b) {
        if (why && why_cap) snprintf(why, why_cap, "Metal batch host allocation failed");
        return NULL;
    }
    b->seqs = malloc(sizeof(model_t *) * (size_t)n);
    if (!b->seqs) {
        free(b);
        if (why && why_cap) snprintf(why, why_cap, "Metal batch sequence-table allocation failed");
        return NULL;
    }
    memcpy(b->seqs, seqs, sizeof(model_t *) * (size_t)n);
    b->n = n;
    b->lead = lead;
    b->n_vocab = m0->n_vocab;
    b->n_embd = m0->n_embd;
    b->xdim = m0->n_embd;
    for (int l = 0; l < m0->n_layer; l++)
        if (model_q_dim(m0, l) > b->xdim) b->xdim = model_q_dim(m0, l);
    b->logits_n = new_f32_scratch(lead->dev,
                                  (size_t)MODEL_BATCH_MAX * b->n_vocab);
    if (!metal_buffer_ok(b->logits_n)) {
        fprintf(stderr, "gpu: Metal batch logits allocation failed — using "
                "sequential GPU forwards\n");
        if (why && why_cap) snprintf(why, why_cap, "Metal batch logits allocation failed");
        gpu_batch_free(b);
        return NULL;
    }
    if (metal_batch_tiles_on())
        fprintf(stderr, "gpu: Metal microbatch decode on for %d slots, GEMM "
                "tiles (RUNNER_METAL_BATCH_TILES: tolerance-class, not "
                "bit-identical to sequential)\n", n);
    else
        fprintf(stderr, "gpu: Metal microbatch decode on for %d slots "
                "(bit-identical to sequential; RUNNER_METAL_BATCH=0 disables)\n",
                n);
    return b;
    }
}

void gpu_batch_free(gpu_batch *b) {
    @autoreleasepool {
    if (!b) return;
    [b->logits_n release];
    free(b->seqs);
    free(b);
    }
}

// One weight product of the microbatch: the identity matvec (each column its
// solo decode's bits), or under RUNNER_METAL_BATCH_TILES the GEMM tiles where
// they take the weight. Tiles cost about the same up to 32 columns while the
// matvec grows per column, so they start at MB_TILES_MIN (docs/metal-tuning-evidence.md).
enum { MB_TILES_MIN = MICRO_SCHED_TILES_MIN };

static bool enc_mb_mv(gpu_t *g, id<MTLComputeCommandEncoder> e,
                      gguf_tensor *w, id<MTLBuffer> x, NSUInteger x_off,
                      id<MTLBuffer> y, NSUInteger y_off,
                      int n_in, int n_out, id<MTLBuffer> bias,
                      int n_col, int x_stride, int y_stride) {
    if (n_col >= MB_TILES_MIN && metal_batch_tiles_on() &&
        enc_mm_tiles(g, e, w, x, x_off, y, y_off, n_in, n_out, bias,
                     n_col, x_stride, y_stride))
        return true;
    enc_mv_cols(g, e, w, x, x_off, y, y_off, n_in, n_out, bias,
                n_col, x_stride, y_stride, true);
    return false;
}

// R3.82: this backend has no stepped-failure report (its batch keeps the
// refusal contract) and no device fold to rescue
bool gpu_batch_failed_stepped(const gpu_batch *b) { (void)b; return false; }
bool gpu_recurrent_rescue(model_t *m) { (void)m; return true; }
void gpu_batch_release_orphaned(gpu_batch *b) { (void)b; }
bool gpu_batch_is_orphaned(const gpu_batch *b) {
    if (!b || !b->lead) return true;
    for (int i = 0; i < b->n; i++)
        if (b->seqs[i]->gpu == (void *)b->lead) return false;
    return true;
}
bool gpu_batch_tiles_used(const gpu_batch *b) { return b && b->last_tiles; }

// RUNNER_METAL_TIMING=2 (R3.24): the decode microbatch commits and waits at
// each stage boundary, so every stage's GPU time is its own command buffer's.
// Slow by construction (a sync per stage) and off otherwise; the GPU spans are
// exact. One column takes this encoder too under the profile, so a single
// slot's stages are measured at the same boundaries as N slots'.
enum { MB_QKV, MB_ATTN, MB_O, MB_UP, MB_DOWN, MB_HEAD, MB_STAGES };
static const char *const mb_stage_name[MB_STAGES] =
    { "qkv", "attn", "o", "gate_up", "down", "head" };

// Close a profiled stage of gpu_batch_decode (timing level 2): run what was
// encoded, add its command buffer's GPU span to the stage, and go on in a
// fresh command buffer. Without profiling it does nothing.
static void metal_prof_cut(gpu_t *g, bool prof, id<MTLCommandBuffer> *cb,
                           id<MTLComputeCommandEncoder> *e, double *stage_ms, int stage) {
    if (!prof) return;
    [*e endEncoding]; [*cb commit]; [*cb waitUntilCompleted];
    stage_ms[stage] += 1e3 * ([*cb GPUEndTime] - [*cb GPUStartTime]);
    *cb = [g->queue commandBuffer];
    *e = [*cb computeCommandEncoder];
}

// R3.68: rows [0, rows) mapped for the device before a forward encodes them,
// grown by whole steps. false: the grow would not fit in the RAM available
// (or the working set), why says so, the region buffers are released (the
// CPU reads the same rows from host memory) and the caller continues on the
// CPU. RUNNER_TEST_METAL_KV_GROW_FAILS_AT makes a grow to that many rows not
// fit (a gate arm for the fallback).
bool gpu_kv_reserve(model_t *m, int rows, char *why, size_t cap) {
    @autoreleasepool {
    gpu_t *g = (gpu_t *)m->gpu;
    if (g && g->kv_refused) {        // the same answer for every later forward on this cache
        snprintf(why, cap, "%s", g->kv_why);
        return false;
    }
    if (!g || !g->kreg || rows <= g->kv_mapped) return true;
    if (g->kv_skip_grow) {           // RUNNER_TEST_METAL_KV_SKIP_GROW: metal_kv_covers must catch it
        g->kv_skip_grow = false;
        return true;
    }
    long long want = ((long long)rows + g->kv_step - 1) / g->kv_step * g->kv_step;
    if (want > m->n_ctx) want = m->n_ctx;
    uint64_t now = metal_kv_bytes_at(m, g->kv_layers, g->kv_mapped);
    uint64_t next = metal_kv_bytes_at(m, g->kv_layers, (int)want);
    uint64_t add = next > now ? next - now : 0;
    uint64_t have = metal_test_seam("RUNNER_TEST_RAM_AVAILABLE_MB", plat_ram_available_bytes(),
                                    "available RAM");
    uint64_t ws = g->kv_wlen + metal_other_bytes(next, m->n_batch, m->n_head, m->n_ctx);
    if (g->mtp) ws += gpu_metal_mtp_workspace_bytes(m->n_embd, m->n_vocab, m->n_batch);
    const char *fa = getenv("RUNNER_TEST_METAL_KV_GROW_FAILS_AT");
    bool forced = fa && *fa && want >= strtoll(fa, NULL, 10);
    bool ram = !have || add + have / 16 > have, wset = ws > g->kv_ws_limit;
    if (forced || ram || wset || !metal_kv_map(g, m, (int)want)) {
        if (forced || ram || wset)
            snprintf(why, cap, "the KV cache for %lld rows does not fit (%.2f GB more against "
                     "%.2f GB of RAM available%s%s)", want, (double)add / 1e9, (double)have / 1e9,
                     wset ? ", past the Metal working set" : "",
                     forced ? ", RUNNER_TEST_METAL_KV_GROW_FAILS_AT" : "");
        else
            snprintf(why, cap, "the KV buffers for %lld rows could not be made", want);
        snprintf(g->kv_why, sizeof g->kv_why, "%s", why);
        g->kv_refused = true;
        g->kv_refused_rows = (int)want;
        metal_kv_unmap(g, metal_nl(m));
        return false;
    }
    g->kv_grows++;
    return true;
    }
}

bool gpu_kv_rows(const model_t *m, int *mapped, int *step) {
    @autoreleasepool {
    const gpu_t *g = (const gpu_t *)m->gpu;
    if (!g || !g->kreg) return false;
    *mapped = g->kv_mapped;
    *step = g->kv_step;
    return true;
    }
}

bool gpu_partial_ran_all(const model_t *m) {
    (void)m;
    return false;
}

const char *gpu_last_error(const model_t *m) {
    const gpu_t *g = m ? (const gpu_t *)m->gpu : NULL;
    return (g && g->last_error[0]) ? g->last_error : "";
}

bool gpu_batch_decode(gpu_batch *b, const int *idx, const int32_t *tok,
                      const int *pos, int n, float **out) {
    @autoreleasepool {
    if (!b || n < 1 || n > MODEL_BATCH_MAX) return false;
    bool prof = metal_timing_on() >= 2;
    if (n < 2 && !prof) return false;   // one column is just a solo forward
    gpu_t *g = b->lead;
    // the lead's queue and scratch encode the step: a lead slot that gave up
    // its backend (gpu_disable) no longer lends them, and a column's slot
    // without one has no cache to store into (model_batch_decode holds the
    // second for every backend; held here too, where the pointer is read)
    bool lead_live = false;
    for (int i = 0; i < b->n; i++) lead_live |= b->seqs[i]->gpu == (void *)g;
    if (!lead_live) return false;
    for (int c = 0; c < n; c++)
        if (!b->seqs[idx[c]]->gpu) return false;
    // R3.68: each column's rows mapped before the encode; a column whose grow
    // does not fit sends the step back to model_batch_decode, which runs the
    // sequences one at a time, where that one continues on the CPU
    for (int c = 0; c < n; c++) {
        model_t *ms = b->seqs[idx[c]];
        gpu_t *gs = (gpu_t *)ms->gpu;
        char why[256];
        if (!gpu_kv_reserve(ms, pos[c] + 1, why, sizeof why)) return false;
        if (!metal_kv_covers(gs, pos[c] + 1)) return false;
    }
    model_t *m0 = b->seqs[0];
    int n_embd = b->n_embd;
    int xdim   = b->xdim;
    bool used_tiles = false;

    // gpu_batch_create sized the lead's scratch. Writing column 1 into
    // one-column buffers lands in whichever allocation the heap put next (found
    // exactly that way: x's column 1 aliased xb), and growing here would free
    // logits a slot still holds. So a width past the scratch is refused, which no
    // caller can reach today, and model_batch_decode then runs the sequences one
    // at a time: the same tokens, more slowly, and no request is dropped.
    if (n > g->batch_cap) return false;

    // per-column embeds (CPU-side, exactly as the solo path does)
    size_t ers = ggml_row_size(m0->tok_embd->type, n_embd);
    for (int c = 0; c < n; c++) {
        model_t *ms = b->seqs[idx[c]];
        float *xp = (float *)g->x.contents + (size_t)c * n_embd;
        dequant_row(ms->tok_embd->type,
                    (uint8_t *)ms->tok_embd->data + (size_t)tok[c] * ers,
                    xp, n_embd);
        model_embd_transform(ms, xp);
    }

    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    double mb_ms[MB_STAGES] = { 0 };

    for (int l = 0; l < m0->n_layer; l++) {
        layer_t *ly = &m0->layers[l];
        int hd = model_head_dim(m0, l);
        int n_kv = model_n_head_kv(m0, l);
        int q_dim_l = model_q_dim(m0, l);
        int kv_dim_l = model_kv_dim(m0, l);
        int q_dim = m0->n_head * m0->head_dim;
        int kv_dim = m0->n_head_kv * m0->head_dim;
        int window = model_is_swa(m0, l) ? m0->swa_window : 0;
        size_t row_b = model_k_row_bytes(m0, l), vrow_b = model_v_row_bytes(m0, l);
        int q8 = model_kv_kind_k(m0), vq8 = model_kv_kind_v(m0);   // cache KINDS
        int ku = q8 == 2 ? kv_dim_l / 16 : q8 ? kv_dim_l / 32 : kv_dim_l;
        int vu = vq8 == 2 ? kv_dim_l / 16 : vq8 ? kv_dim_l / 32 : kv_dim_l;
        int kv_units = ku > vu ? ku : vu;
        bool owns_kv = model_kv_owner(m0, l) == l;

        if (g->attn_norm[l])
            enc_xnorm_n(g, e, g->x, 0, g->xb, 0, g->attn_norm[l],
                          n_embd, m0->rms_eps, n, n_embd, xdim);
        id<MTLBuffer> attn_in = g->attn_norm[l] ? g->xb : g->x;
        int attn_stride = g->attn_norm[l] ? xdim : n_embd;
        used_tiles |= enc_mb_mv(g, e, ly->wq, attn_in, 0, g->q, 0,
                  n_embd, q_dim_l, g->bq[l], n, attn_stride, q_dim);
        if (owns_kv) {
            used_tiles |= enc_mb_mv(g, e, ly->wk, attn_in, 0, g->kt, 0,
                      n_embd, kv_dim_l, g->bk[l], n, attn_stride, kv_dim);
            if (ly->wv)
                used_tiles |= enc_mb_mv(g, e, ly->wv, attn_in, 0, g->vt, 0,
                          n_embd, kv_dim_l, g->bv[l], n, attn_stride, kv_dim);
        }
        if (g->qn[l]) {
            if (m0->qk_norm_full)
                enc_rmsnorm_n(g, e, g->q, 0, g->q, 0, g->qn[l],
                              q_dim_l, m0->rms_eps, n, q_dim, q_dim);
            else
                enc_qknorm_n(g, e, m0, g->q, 0, g->qn[l], m0->n_head, hd, n, q_dim);
        }
        if (owns_kv) {
            if (m0->v_rmsnorm)
                enc_headnorm_n(g, e, m0, ly->wv ? g->vt : g->kt, 0,
                               g->vt, 0, nil, n_kv, hd, n, kv_dim);
            if (g->kn[l]) {
                if (m0->qk_norm_full)
                    enc_rmsnorm_n(g, e, g->kt, 0, g->kt, 0, g->kn[l],
                                  kv_dim_l, m0->rms_eps, n, kv_dim, kv_dim);
                else
                    enc_qknorm_n(g, e, m0, g->kt, 0, g->kn[l], n_kv, hd, n, kv_dim);
            }
        }
        metal_prof_cut(g, prof, &cb, &e, mb_ms, MB_QKV);

        // per column: rope at ITS position, store into ITS slot's cache,
        // attend over ITS span — the solo kernels on the solo data
        for (int c = 0; c < n; c++) {
            model_t *ms = b->seqs[idx[c]];
            gpu_t *gs = (gpu_t *)ms->gpu;
            int p = pos[c];
            if (model_layer_ropes(m0, l)) {
                enc_rope_n(g, e, m0, g->q, foff((size_t)c * q_dim),
                           m0->n_head, p, l, 1, q_dim);
                if (owns_kv)
                    enc_rope_n(g, e, m0, g->kt, foff((size_t)c * kv_dim),
                               n_kv, p, l, 1, kv_dim);
            }
            if (model_temp_applies(m0, l)) {
                float ts = model_attn_temp(m0, p);
                if (ts != 1.0f)
                    enc_scale(g, e, g->q, foff((size_t)c * q_dim), q_dim_l, ts);
            }
            if (owns_kv) {
                store_args sa = { kv_dim_l, q8, kv_dim, p, 0,
                                  metal_koff(gs, ms, l), (uint64_t)row_b,
                                  vq8, metal_voff(gs, ms, l), (uint64_t)vrow_b, METAL_TAP_FIELDS(gs, ms, l) };
                [e setComputePipelineState:g->p_store];
                [e setBuffer:g->kt offset:foff((size_t)c * kv_dim) atIndex:0];
                [e setBuffer:g->vt offset:foff((size_t)c * kv_dim) atIndex:1];
                [e setBuffer:metal_kbuf(gs, ms, l) offset:0 atIndex:2];
                [e setBuffer:metal_vbuf(gs, ms, l) offset:0 atIndex:3];
                [e setBytes:&sa length:sizeof(sa) atIndex:4];
                [e setBuffer:gs->tapbuf ? gs->tapbuf : g->dummy offset:0 atIndex:5];
                g_disp.store++;
                [e dispatchThreads:MTLSizeMake(kv_units, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            // the decode step's own selection (chunked past the first
            // chunk boundary, grouped or cooperative where it would be)
            metal_enc_attn_core(g, e, ms, l, 1, p, q_dim, xdim, hd, n_kv, window,
                                g->q, foff((size_t)c * q_dim), gs,
                                g->xb2, foff((size_t)c * xdim), false);
        }
        metal_prof_cut(g, prof, &cb, &e, mb_ms, MB_ATTN);

        used_tiles |= enc_mb_mv(g, e, ly->wo, g->xb2, 0, g->xb, 0,
                  q_dim_l, n_embd, g->bo[l], n, xdim, xdim);
        if (g->pan[l])
            enc_rmsnorm_n(g, e, g->xb, 0, g->xb, 0, g->pan[l],
                          n_embd, m0->post_norm_eps, n, xdim, xdim);
        if (m0->resid_scale != 1.0f)
            enc_scale_n(g, e, g->xb, 0, n_embd, m0->resid_scale, n, xdim);
        enc_elem_n(g, e, g->p_add, g->x, 0, g->xb, 0, n_embd, n, n_embd, xdim);
        metal_prof_cut(g, prof, &cb, &e, mb_ms, MB_O);

        int nff_l = ly->n_ff;
        if (g->ffn_norm[l])
            enc_xnorm_n(g, e, g->x, 0, g->xb, 0, g->ffn_norm[l],
                          n_embd, m0->rms_eps, n, n_embd, xdim);
        id<MTLBuffer> ffn_in = g->ffn_norm[l] ? g->xb : g->x;
        int ffn_stride = g->ffn_norm[l] ? xdim : n_embd;
        used_tiles |= enc_mb_mv(g, e, ly->w_gate, ffn_in, 0, g->hb, 0,
                  n_embd, nff_l, nil, n, ffn_stride, nff_l);
        used_tiles |= enc_mb_mv(g, e, ly->w_up, ffn_in, 0, g->hb2, 0,
                  n_embd, nff_l, nil, n, ffn_stride, nff_l);
        enc_elem(g, e, metal_act_pipeline(g, m0), g->hb, 0, g->hb2, 0, n * nff_l);
        metal_prof_cut(g, prof, &cb, &e, mb_ms, MB_UP);
        used_tiles |= enc_mb_mv(g, e, ly->w_down, g->hb, 0, g->xb, 0,
                  nff_l, n_embd, nil, n, nff_l, xdim);
        if (g->pfn[l])
            enc_rmsnorm_n(g, e, g->xb, 0, g->xb, 0, g->pfn[l],
                          n_embd, m0->post_norm_eps, n, xdim, xdim);
        if (m0->resid_scale != 1.0f)
            enc_scale_n(g, e, g->xb, 0, n_embd, m0->resid_scale, n, xdim);
        enc_elem_n(g, e, g->p_add, g->x, 0, g->xb, 0, n_embd, n, n_embd, xdim);
        if (ly->out_scale != 1.0f && ly->out_scale != 0.0f)
            enc_scale_n(g, e, g->x, 0, n_embd, ly->out_scale, n, n_embd);
        metal_prof_cut(g, prof, &cb, &e, mb_ms, MB_DOWN);
    }

    // head: every sequence needs its own logits, the head's weights read
    // once for all of them (a column's bits are its solo head's: the
    // one-column kernels and their twins agree, by their self-tests)
    for (int c = 0; c < n; c++)
        enc_xnorm(g, e, g->x, foff((size_t)c * n_embd),
                    g->xb, foff((size_t)c * xdim), g->out_norm,
                    n_embd, m0->rms_eps);
    used_tiles |= enc_mb_mv(g, e, m0->output, g->xb, 0, b->logits_n, 0,
              n_embd, b->n_vocab, nil, n, xdim, b->n_vocab);

    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (prof) {
        mb_ms[MB_HEAD] = 1e3 * ([cb GPUEndTime] - [cb GPUStartTime]);
        double tot = 0;
        for (int s = 0; s < MB_STAGES; s++) tot += mb_ms[s];
        fprintf(stderr, "metal-microbatch n=%d gpu=%.3fms", n, tot);
        for (int s = 0; s < MB_STAGES; s++)
            fprintf(stderr, " %s=%.3f", mb_stage_name[s], mb_ms[s]);
        fprintf(stderr, "\n");
    }
    if (metal_command_failed(cb)) {
        metal_report_cb_error("Metal microbatch command buffer failed",
                              "falling back to sequential decode", cb);
        return false;
    }
    b->last_tiles = used_tiles;
    for (int c = 0; c < n; c++)
        out[c] = (float *)b->logits_n.contents + (size_t)c * b->n_vocab;
    return true;
    }
}

// R4.48.71 (S2 step 1): Inkling 2 Mini's weights on the Apple GPU (gpu.h). The handle owns the device, a queue, the
// Inkling library (ink2_library) and its tensors, each in a shared MTLBuffer: put copies the rows, and an expert stack's
// per-expert factors, in as the file stores them; get copies them back. This
// handle serializes its activation buffers across slots sharing the weights.
typedef struct { id<MTLBuffer> rows, scale; size_t bytes, off; int n_scale; } ink2_mtl_tensor;
struct gpu_ink2 {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLLibrary> lib;            // the Inkling library (ink2_library)
    ink2_mtl_tensor *t;            // off: TEST-ONLY, the rows that many bytes into their buffer (gpu_ink2_test_put_offset)
    int n, cap;
    size_t bytes;
    int test_put_off;
    pthread_mutex_t lock;
    id<MTLComputePipelineState> mv[T_Q2_0 + 1];
    id<MTLBuffer> x, y;
    gpu_t *wraps;                 // Qwen4's shared-memory views of the GGUF mappings
    id<MTLComputePipelineState> attn_logits, attn_values;
    id<MTLComputePipelineState> moe_iq3_xxs, moe_nvfp4, moe_iq4_nl;
    id<MTLBuffer> moe_tiles;
    id<MTLBuffer> attn_relative, attn_sink, attn_scores;
    id<MTLComputePipelineState> qwen_attn;
    id<MTLComputePipelineState> qa_scores, qa_values;   // the exact attention's (gpu_qwen4_metal_attn_exact)
    id<MTLBuffer> qwen_k, qwen_v, qwen_rows;
    id<MTLComputePipelineState> qwen_dn;
    bool qwen_ordered;
    id<MTLBuffer> qwen_state;
    id<MTLComputePipelineState> lora_a, lora_b;   // Inkling's adapter deltas (gpu_ink2_lora), built on first use
    id<MTLBuffer> lora_x, lora_y, lora_t;
    // RUNNER_QWEN4_METAL_CPU_ORDER: the products in the CPU's own orders (gpu_qwen4_metal_mm_ordered), the native
    // twin and the batched twin per type, each built on first use (co_tried: attempted, so a missing one stays nil)
    id<MTLComputePipelineState> co_native[T_Q2_0 + 1], co_batched[T_Q2_0 + 1];
    bool co_tried[2][T_Q2_0 + 1];
};


gpu_ink2 *gpu_ink2_bind(void) {
    @autoreleasepool {
    // the pragma must be the source's first line (kernels_ink2.metal's own comment says why): a source that lost it
    // binds no handle
    if (strncmp(k_metal_ink2_src, INK2_PRAGMA, strlen(INK2_PRAGMA)) != 0) {
        fprintf(stderr, "gpu: kernels_ink2.metal does not open with #pragma METAL fp contract(off); no Inkling 2 "
                "device route\n");
        return NULL;
    }
    id<MTLDevice> dev = metal_device_create();
    if (!dev) return NULL;
    char why[512] = "";
    id<MTLLibrary> lib = ink2_library(dev, false, why, sizeof why);
    if (!lib) {
        fprintf(stderr, "gpu: the Inkling 2 Metal library does not compile: %s\n", why);
        [dev release];
        return NULL;
    }
    gpu_ink2 *h = calloc(1, sizeof *h);
    if (!h) { [lib release]; [dev release]; return NULL; }
    if (pthread_mutex_init(&h->lock, NULL) != 0) {
        free(h); [lib release]; [dev release]; return NULL;
    }
    h->dev = dev;
    h->lib = lib;
    h->q = [dev newCommandQueue];
    if (!h->q) { gpu_ink2_free(h); return NULL; }
    for (size_t i = 0; i < sizeof(MV_KERNELS) / sizeof(*MV_KERNELS); i++)
        h->mv[MV_KERNELS[i].type] =
            mk_pipeline(dev, lib, [NSString stringWithUTF8String:MV_KERNELS[i].name]);
    h->mv[T_Q2_0] = mk_pipeline(h->dev, h->lib, @"k_mv_q2_0");
    h->attn_logits = mk_pipeline(h->dev, h->lib, @"k_ink2_logits");
    h->attn_values = mk_pipeline(h->dev, h->lib, @"k_ink2_weighted_values");
    h->moe_iq3_xxs = mk_pipeline(h->dev, h->lib, @"k_ink2_moe_iq3_xxs");
    h->moe_nvfp4   = mk_pipeline(h->dev, h->lib, @"k_ink2_moe_nvfp4");
    h->moe_iq4_nl  = mk_pipeline(h->dev, h->lib, @"k_ink2_moe_iq4_nl");
    h->moe_tiles   = [h->dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
    return h;
    }
}

int gpu_ink2_put(gpu_ink2 *h, const void *rows, size_t bytes, const float *scale, int n_scale) {
    @autoreleasepool {
    if (!h || !rows || !bytes || n_scale < 0 || (n_scale && !scale)) return -1;
    if (h->n == h->cap) {
        const int cap = h->cap ? 2 * h->cap : 256;
        ink2_mtl_tensor *nt = realloc(h->t, sizeof *nt * (size_t)cap);
        if (!nt) return -1;
        h->t = nt;
        h->cap = cap;
    }
    ink2_mtl_tensor d = { nil, nil, bytes, h->test_put_off > 0 ? (size_t)h->test_put_off : 0, n_scale };
    d.rows = [h->dev newBufferWithLength:bytes + d.off options:MTLResourceStorageModeShared];
    if (!d.rows) return -1;
    memcpy((char *)d.rows.contents + d.off, rows, bytes);
    if (n_scale) {
        d.scale = [h->dev newBufferWithBytes:scale length:sizeof(float) * (size_t)n_scale
                                     options:MTLResourceStorageModeShared];
        if (!d.scale) { [d.rows release]; return -1; }
    }
    h->t[h->n] = d;
    h->bytes += bytes + sizeof(float) * (size_t)n_scale;
    return h->n++;
    }
}
bool gpu_ink2_get(gpu_ink2 *h, int i, void *rows, size_t bytes, float *scale, int n_scale) {
    if (!h || i < 0 || i >= h->n || !h->t[i].rows || !rows || bytes != h->t[i].bytes ||
        (scale && n_scale != h->t[i].n_scale))
        return false;
    memcpy(rows, (const char *)h->t[i].rows.contents + h->t[i].off, bytes);
    if (scale && n_scale) memcpy(scale, h->t[i].scale.contents, sizeof(float) * (size_t)n_scale);
    return true;
}
size_t gpu_ink2_bytes(const gpu_ink2 *h) { return h ? h->bytes : 0; }
int gpu_ink2_count(const gpu_ink2 *h) { return h ? h->n : 0; }
bool gpu_ink2_runs(const gpu_ink2 *h, int type) {
    return h && type >= 0 && (size_t)type < sizeof h->mv / sizeof *h->mv && h->mv[type] != nil;
}
bool gpu_ink2_seg_runs(const gpu_ink2 *h, int type) { return gpu_ink2_runs(h, type); }
bool gpu_ink2_seg_scaled(const gpu_ink2 *h, int type) { return gpu_ink2_runs(h, type); }
// TEST-ONLY (R4.48.71): the contraction check's probe, k_ink2_contract_probe, through the Inkling library, or with
// control through a library built from the same source without its first line (the pragma). The caller computes the
// host's references (unfused y0, y1; fmaf y2) in a strictly compiled file; this file is built with fast math.
bool gpu_ink2_test_contract(gpu_ink2 *h, bool control, const float *a, const float *b, const float *c, const float *d,
                            float *y0, float *y1, float *y2, int n) {
    @autoreleasepool {
    if (!h || n <= 0) return false;
    char why[512] = "";
    id<MTLLibrary> lib = control ? ink2_library(h->dev, true, why, sizeof why) : [h->lib retain];
    if (!lib) { fprintf(stderr, "gpu: the contraction check's control library does not compile: %s\n", why); return false; }
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@"k_ink2_contract_probe"];
    id<MTLComputePipelineState> ps = fn ? [h->dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    const size_t B = sizeof(float) * (size_t)n;
    const float *in[4] = { a, b, c, d };
    float *out[3] = { y0, y1, y2 };
    id<MTLBuffer> buf[7] = { nil };
    bool ok = ps != nil;
    for (int k = 0; ok && k < 4; k++)
        ok = (buf[k] = [h->dev newBufferWithBytes:in[k] length:B options:MTLResourceStorageModeShared]) != nil;
    for (int k = 4; ok && k < 7; k++)
        ok = (buf[k] = [h->dev newBufferWithLength:B options:MTLResourceStorageModeShared]) != nil;
    if (ok) {
        const uint32_t un = (uint32_t)n;
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:ps];
        for (int k = 0; k < 7; k++) [ce setBuffer:buf[k] offset:0 atIndex:k];
        [ce setBytes:&un length:sizeof un atIndex:7];
        [ce dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted;
        for (int k = 0; ok && k < 3; k++) memcpy(out[k], buf[4 + k].contents, B);
    }
    for (int k = 0; k < 7; k++) [buf[k] release];
    [ps release];
    [fn release];
    [lib release];
    return ok;
    }
}
// Reserve both buffers transactionally. Callers hold the handle lock during
// compute; placement reserves before it publishes the handle to other slots.
static bool metal_product_reserve(gpu_ink2 *h, size_t x_bytes, size_t y_bytes) {
    id<MTLBuffer> x = h->x, y = h->y;
    if (x_bytes > x.length)
        x = [h->dev newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
    if (y_bytes > y.length)
        y = [h->dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];
    if (!x || !y) {
        if (x != h->x) [x release];
        if (y != h->y) [y release];
        return false;
    }
    if (x != h->x) { [h->x release]; h->x = x; }
    if (y != h->y) { [h->y release]; h->y = y; }
    return true;
}
bool gpu_ink2_reserve(gpu_ink2 *h, size_t x_bytes, size_t y_bytes) {
    @autoreleasepool {
        return h && x_bytes && y_bytes && metal_product_reserve(h, x_bytes, y_bytes);
    }
}
size_t gpu_ink2_lin_out_bytes(gpu_ink2 *h) { return h ? h->y.length : 0; }
void gpu_ink2_free(gpu_ink2 *h) {
    @autoreleasepool {
    if (!h) return;
    for (int i = 0; i < h->n; i++) {
        [h->t[i].rows release];
        [h->t[i].scale release];
    }
    free(h->t);
    if (h->wraps) {
        for (int i = 0; i < h->wraps->n_wbuf; i++) [h->wraps->wbuf[i] release];
        free(h->wraps);
    }
    for (size_t i = 0; i < sizeof h->mv / sizeof *h->mv; i++) [h->mv[i] release];
    // RUNNER_QWEN4_METAL_CPU_ORDER's twins, each retained when it was built (q4co_product_locked)
    int co_released[2] = { 0, 0 };
    for (size_t i = 0; i < sizeof h->co_native / sizeof *h->co_native; i++) {
        if (h->co_native[i]) { [h->co_native[i] release]; h->co_native[i] = nil; co_released[0]++; }
        if (h->co_batched[i]) { [h->co_batched[i] release]; h->co_batched[i] = nil; co_released[1]++; }
    }
    if (getenv("RUNNER_TEST_METAL_HELD_AFTER_FREE") && (co_released[0] || co_released[1]))
        fprintf(stderr, "test: the CPU-order products released %d native and %d batched pipelines\n",
                co_released[0], co_released[1]);
    [h->x release];
    [h->y release];
    [h->attn_logits release];
    [h->attn_values release];
    [h->moe_iq3_xxs release];
    [h->moe_nvfp4 release];
    [h->moe_iq4_nl release];
    [h->moe_tiles release];
    [h->lora_a release]; [h->lora_b release];
    [h->lora_x release]; [h->lora_y release]; [h->lora_t release];
    [h->attn_relative release];
    [h->attn_sink release];
    [h->attn_scores release];
    [h->qwen_attn release];
    [h->qa_scores release];
    [h->qa_values release];
    [h->qwen_k release];
    [h->qwen_v release];
    [h->qwen_rows release];
    [h->qwen_dn release];
    [h->qwen_state release];
    pthread_mutex_destroy(&h->lock);
    [h->q release];
    [h->lib release];
    if (getenv("RUNNER_TEST_METAL_HELD_AFTER_FREE"))
        fprintf(stderr, "test: hybrid Metal device %s holds %llu bytes after release\n",
                h->dev.name.UTF8String, (unsigned long long)h->dev.currentAllocatedSize);
    if (getenv("RUNNER_TEST_METAL_PRODUCT_BUFFERS"))
        fprintf(stderr, "test: metal product dispatches=%lu buffers=%lu\n",
                gpu_metal_product_dispatches(), gpu_metal_product_buffers());
    [h->dev release];
    free(h);
    }
}
// Both hybrid graphs use the same projections. Scratch can be bounded to
// one column, and larger batches preserve the single-column reduction.
static _Atomic unsigned long metal_product_dispatches, metal_qwen_attn_dispatches;

unsigned long gpu_metal_product_dispatches(void) { return metal_product_dispatches; }
static _Atomic unsigned long metal_product_buffers;
unsigned long gpu_metal_product_buffers(void) { return metal_product_buffers; }
unsigned long gpu_metal_qwen4_attn_dispatches(void) { return metal_qwen_attn_dispatches; }

static void metal_product_encode_bufs(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce, id<MTLBuffer> weights,
                                      size_t off, int type, int ni, int no, int n,
                                      id<MTLBuffer> xbuf, size_t xo, id<MTLBuffer> ybuf, size_t yo) {
    const int tile = n < 4 ? n : 4;
    const mv_args args = { ni, no, off, 0, n, ni, no, tile };
    [ce setComputePipelineState:h->mv[type]];
    [ce setBuffer:weights offset:0 atIndex:0];
    [ce setBuffer:xbuf offset:xo atIndex:1];
    [ce setBuffer:ybuf offset:yo atIndex:2];
    [ce setBytes:&args length:sizeof args atIndex:3];
    [ce setBuffer:xbuf offset:xo atIndex:4];
    [ce dispatchThreadgroups:MTLSizeMake(((size_t)no + 3) / 4, ((size_t)n + tile - 1) / tile, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void metal_product_encode(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce, id<MTLBuffer> weights,
                                 size_t off, int type, int ni, int no, int n, size_t xo, size_t yo) {
    metal_product_encode_bufs(h, ce, weights, off, type, ni, no, n, h->x, xo, h->y, yo);
}

static bool metal_group_part_ok(const gpu_ink2 *h, const ink2_lin_ctx *p, size_t *xb_out, size_t *yb_out) {
    const ink2_tensor *w = p->W;
    if (!w || !p->x || !p->y || p->T <= 0 || p->n_in <= 0 || p->n_out <= 0 || p->row0 < 0 ||
        p->xs < (size_t)p->n_in || p->ys < (size_t)p->n_out ||
        !gpu_ink2_runs(h, w->qtype) || h->mv[w->qtype].threadExecutionWidth != 32 ||
        w->dev_i < 0 || w->dev_i >= h->n || !w->q_row_bytes ||
        p->n_in % ggml_block_size(w->qtype) || w->q_row_bytes != ggml_row_size(w->qtype, p->n_in))
        return false;
    size_t rows = h->t[w->dev_i].bytes / w->q_row_bytes;
    if ((uint64_t)p->row0 > rows || (size_t)p->n_out > rows - (size_t)p->row0) return false;
    if ((size_t)p->T > SIZE_MAX / (sizeof(float) * (size_t)p->n_in) ||
        (size_t)p->T > SIZE_MAX / (sizeof(float) * (size_t)p->n_out))
        return false;
    *xb_out = sizeof(float) * (size_t)p->T * (size_t)p->n_in;
    *yb_out = sizeof(float) * (size_t)p->T * (size_t)p->n_out;
    return true;
}

static void metal_group_copy_in(id<MTLBuffer> xbuf, size_t xo, const ink2_lin_ctx *p, size_t xb) {
    float *dst = (float *)((char *)xbuf.contents + xo);
    if (p->xs == (size_t)p->n_in) {
        memcpy(dst, p->x, xb);
    } else {
        const size_t row_b = sizeof(float) * (size_t)p->n_in;
        for (int r = 0; r < p->T; r++)
            memcpy(dst + (size_t)r * p->n_in, p->x + (size_t)r * p->xs, row_b);
    }
}

static void metal_group_copy_out(id<MTLBuffer> ybuf, size_t yo, const ink2_lin_ctx *p, size_t yb) {
    const float *src = (const float *)((const char *)ybuf.contents + yo);
    if (p->ys == (size_t)p->n_out && p->scale == 1.0f) {
        memcpy(p->y, src, yb);
    } else {
        const size_t row_b = sizeof(float) * (size_t)p->n_out;
        for (int r = 0; r < p->T; r++) {
            const float *sr = src + (size_t)r * p->n_out;
            float *dr = p->y + (size_t)r * p->ys;
            if (p->scale == 1.0f) memcpy(dr, sr, row_b);
            else for (int j = 0; j < p->n_out; j++) dr[j] = sr[j] * p->scale;
        }
    }
}

typedef struct {
    uint64_t w_off;
    uint32_t x_off;
    uint32_t y_off;
    uint32_t n_col;
    uint32_t pad;
} ink2_moe_tile;
_Static_assert(sizeof(ink2_moe_tile) == 24, "ink2_moe_tile layout");

typedef struct {
    int n_in;
    int n_out;
    int n_tiles;
    int pad;
} ink2_moe_args;

static id<MTLComputePipelineState> metal_ink2_moe_ps(const gpu_ink2 *h, int qtype) {
    if (qtype == T_IQ3_XXS) return h->moe_iq3_xxs;
    if (qtype == T_NVFP4)   return h->moe_nvfp4;
    if (qtype == T_IQ4_NL)  return h->moe_iq4_nl;
    return nil;
}

static bool metal_group_encode_moe(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                                   const ink2_lin_ctx *parts, int i0, int i1,
                                   const size_t *xo, const size_t *yo) {
    if (i1 - i0 < 2 || !h->moe_tiles) return false;
    const ink2_lin_ctx *p0 = &parts[i0];
    const ink2_tensor *w0 = p0->W;
    id<MTLComputePipelineState> ps = metal_ink2_moe_ps(h, w0->qtype);
    if (!ps || ps.threadExecutionWidth != 32) return false;
    const int dev_i = w0->dev_i, ni = p0->n_in, no = p0->n_out, qtype = w0->qtype;
    const size_t qrb = w0->q_row_bytes;
    int n_tiles = 0;
    const int max_tiles = (int)(h->moe_tiles.length / sizeof(ink2_moe_tile));
    for (int i = i0; i < i1; i++) {
        const ink2_lin_ctx *p = &parts[i];
        if (p->W->dev_i != dev_i || p->W->qtype != qtype || p->W->q_row_bytes != qrb ||
            p->n_in != ni || p->n_out != no)
            return false;
        if ((xo[i] & 3) || (yo[i] & 3)) return false;
        const size_t x_end = (xo[i] >> 2) + (size_t)p->T * (size_t)ni;
        const size_t y_end = (yo[i] >> 2) + (size_t)p->T * (size_t)no;
        if (x_end > UINT32_MAX || y_end > UINT32_MAX) return false;
        n_tiles += (p->T + 3) / 4;
        if (n_tiles > max_tiles) return false;
    }
    const ink2_mtl_tensor *t = &h->t[dev_i];
    ink2_moe_tile *td = (ink2_moe_tile *)h->moe_tiles.contents;
    int ti = 0;
    for (int i = i0; i < i1; i++) {
        const ink2_lin_ctx *p = &parts[i];
        const uint64_t w_off = (uint64_t)(t->off + (size_t)p->row0 * qrb);
        for (int c0 = 0; c0 < p->T; c0 += 4) {
            const int ncol = p->T - c0 < 4 ? p->T - c0 : 4;
            td[ti++] = (ink2_moe_tile){
                w_off,
                (uint32_t)((xo[i] >> 2) + (size_t)c0 * (size_t)ni),
                (uint32_t)((yo[i] >> 2) + (size_t)c0 * (size_t)no),
                (uint32_t)ncol,
                0u,
            };
        }
    }
    const ink2_moe_args args = { ni, no, ti, 0 };
    [ce setComputePipelineState:ps];
    [ce setBuffer:t->rows offset:0 atIndex:0];
    [ce setBuffer:h->x offset:0 atIndex:1];
    [ce setBuffer:h->y offset:0 atIndex:2];
    [ce setBuffer:h->moe_tiles offset:0 atIndex:3];
    [ce setBytes:&args length:sizeof args atIndex:4];
    [ce dispatchThreadgroups:MTLSizeMake(((size_t)no + 3) / 4, (size_t)ti, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

// The handle's staging buffers are shared by slots. Check the complete group under the same lock
// as metal_product, then pack consecutive parts into waves using disjoint ranges until outputs are
// copied back. Never grow scratch for a group or retry an unsuccessful submission.
int gpu_ink2_lin_group(gpu_ink2 *h, const ink2_lin_ctx *parts, int n) {
    @autoreleasepool {
    if (!h || !parts || n < 1) return -1;
    if (n > INK2_LIN_PARTS_MAX) return 1;
    // A tensor index is local to its binder. Check the entire group before using any index.
    const void *binder = parts[0].W ? parts[0].W->dev : NULL;
    if (!binder) return 1;
    for (int i = 1; i < n; i++)
        if (!parts[i].W || parts[i].W->dev != binder) return 1;

    size_t xb[INK2_LIN_PARTS_MAX], yb[INK2_LIN_PARTS_MAX];
    size_t xo[INK2_LIN_PARTS_MAX], yo[INK2_LIN_PARTS_MAX];
    bool x_copy[INK2_LIN_PARTS_MAX];
    int wave_end[INK2_LIN_PARTS_MAX], n_waves = 0;
    int rc = -1;
    pthread_mutex_lock(&h->lock);
    const size_t xlen = h->x.length, ylen = h->y.length;
    for (int i = 0; i < n; i++) {
        if (!metal_group_part_ok(h, &parts[i], &xb[i], &yb[i])) goto done;
        if (xb[i] > xlen || yb[i] > ylen) { rc = 1; goto done; }
    }
    for (int i0 = 0; i0 < n;) {
        size_t nx = 0, ny = 0;
        int i1 = i0;
        while (i1 < n) {
            const ink2_lin_ctx *p = &parts[i1];
            bool reuse = false;
            size_t pxo = nx;
            for (int k = i0; k < i1; k++) {
                if (parts[k].x == p->x && parts[k].xs == p->xs &&
                    parts[k].n_in == p->n_in && parts[k].T == p->T) {
                    reuse = true;
                    pxo = xo[k];
                    break;
                }
            }
            if ((!reuse && (nx > xlen || xb[i1] > xlen - nx)) || ny > ylen || yb[i1] > ylen - ny) break;
            xo[i1] = pxo;
            yo[i1] = ny;
            x_copy[i1] = !reuse;
            if (!reuse) nx = (nx + xb[i1] + 15) & ~(size_t)15;
            ny = (ny + yb[i1] + 15) & ~(size_t)15;
            i1++;
        }
        if (i1 == i0) { rc = 1; goto done; }
        wave_end[n_waves++] = i1;
        i0 = i1;
    }
    if (n > 1 && n_waves >= n) { rc = 1; goto done; }

    for (int w = 0, i0 = 0; w < n_waves; w++) {
        const int i1 = wave_end[w];
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        const bool conc = (parts[i0].T == 1 && i1 - i0 >= 2);
        id<MTLComputeCommandEncoder> ce = conc ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
        if (!ce) goto done;
        for (int i = i0; i < i1; i++) {
            if (x_copy[i]) metal_group_copy_in(h->x, xo[i], &parts[i], xb[i]);
        }
        if (!metal_group_encode_moe(h, ce, parts, i0, i1, xo, yo)) {
            for (int i = i0; i < i1; i++) {
                const ink2_lin_ctx *p = &parts[i];
                const ink2_tensor *wt = p->W;
                const ink2_mtl_tensor *t = &h->t[wt->dev_i];
                metal_product_encode(h, ce, t->rows, t->off + (size_t)p->row0 * wt->q_row_bytes,
                                     wt->qtype, p->n_in, p->n_out, p->T, xo[i], yo[i]);
            }
        }
        [ce endEncoding];
        metal_product_buffers++;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || metal_command_failed(cb)) goto done;
        for (int i = i0; i < i1; i++) metal_group_copy_out(h->y, yo[i], &parts[i], yb[i]);
        metal_product_dispatches += (unsigned long)(i1 - i0);
        i0 = i1;
    }
    rc = 0;
done:
    pthread_mutex_unlock(&h->lock);
    return rc;
    }
}

// Two-stage dependent projection chain on one binder in a single command buffer: stage a[0..na-1]
// followed by a buffer barrier and stage b[0..nb-1]. Every b[i] MUST match a packed, unscaled a[j]
// output (x == a[j].y, scale == 1.0f, matching T, contiguous n_in == a[j].n_out) and reads directly
// from a[j]'s device output offset in h->y without a host round-trip. Never grows scratch; returns 1
// cleanly before encoding if any b[i] lacks an exact stage-A match or the combined stages do not fit,
// or -1 on error (no retry).
int gpu_ink2_lin_chain(gpu_ink2 *h, const ink2_lin_ctx *a, int na, const ink2_lin_ctx *b, int nb) {
    @autoreleasepool {
    if (!h || !a || !b || na < 1 || nb < 1) return -1;
    if (na > INK2_LIN_PARTS_MAX || nb > INK2_LIN_PARTS_MAX) return 1;
    const void *binder = a[0].W ? a[0].W->dev : NULL;
    if (!binder) return 1;
    for (int i = 1; i < na; i++)
        if (!a[i].W || a[i].W->dev != binder) return 1;
    for (int i = 0; i < nb; i++)
        if (!b[i].W || b[i].W->dev != binder) return 1;

    size_t ax_b[INK2_LIN_PARTS_MAX], ay_b[INK2_LIN_PARTS_MAX];
    size_t bx_b[INK2_LIN_PARTS_MAX], by_b[INK2_LIN_PARTS_MAX];
    size_t ax_o[INK2_LIN_PARTS_MAX], ay_o[INK2_LIN_PARTS_MAX];
    size_t bx_o[INK2_LIN_PARTS_MAX], by_o[INK2_LIN_PARTS_MAX];
    bool ax_copy[INK2_LIN_PARTS_MAX];
    int rc = -1;
    pthread_mutex_lock(&h->lock);
    const size_t xlen = h->x.length, ylen = h->y.length;
    size_t nx = 0, ny = 0;
    for (int i = 0; i < na; i++) {
        if (!metal_group_part_ok(h, &a[i], &ax_b[i], &ay_b[i])) goto done;
        bool reuse = false;
        size_t pxo = nx;
        for (int k = 0; k < i; k++) {
            if (a[k].y == a[i].y) { rc = 1; goto done; }
            if (a[k].x == a[i].x && a[k].xs == a[i].xs &&
                a[k].n_in == a[i].n_in && a[k].T == a[i].T) {
                reuse = true;
                pxo = ax_o[k];
            }
        }
        if ((!reuse && (nx > xlen || ax_b[i] > xlen - nx)) || ny > ylen || ay_b[i] > ylen - ny) {
            rc = 1;
            goto done;
        }
        ax_o[i] = pxo;
        ay_o[i] = ny;
        ax_copy[i] = !reuse;
        if (!reuse) nx = (nx + ax_b[i] + 15) & ~(size_t)15;
        ny = (ny + ay_b[i] + 15) & ~(size_t)15;
    }
    for (int i = 0; i < nb; i++) {
        if (!metal_group_part_ok(h, &b[i], &bx_b[i], &by_b[i])) goto done;
        int src_a = -1;
        for (int j = 0; j < na; j++) {
            if (b[i].x == a[j].y && a[j].scale == 1.0f &&
                a[j].T == b[i].T && a[j].n_out == b[i].n_in &&
                a[j].ys == (size_t)a[j].n_out && b[i].xs == (size_t)b[i].n_in) {
                src_a = j;
                break;
            }
        }
        if (src_a < 0) { rc = 1; goto done; }
        bx_o[i] = ay_o[src_a];
        if (ny > ylen || by_b[i] > ylen - ny) { rc = 1; goto done; }
        by_o[i] = ny;
        ny = (ny + by_b[i] + 15) & ~(size_t)15;
    }
    id<MTLCommandBuffer> cb = [h->q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    if (!ce) goto done;
    for (int i = 0; i < na; i++) {
        const ink2_lin_ctx *p = &a[i];
        const ink2_tensor *wt = p->W;
        const ink2_mtl_tensor *t = &h->t[wt->dev_i];
        if (ax_copy[i]) metal_group_copy_in(h->x, ax_o[i], p, ax_b[i]);
        metal_product_encode_bufs(h, ce, t->rows, t->off + (size_t)p->row0 * wt->q_row_bytes,
                                  wt->qtype, p->n_in, p->n_out, p->T, h->x, ax_o[i], h->y, ay_o[i]);
    }
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    for (int i = 0; i < nb; i++) {
        const ink2_lin_ctx *p = &b[i];
        const ink2_tensor *wt = p->W;
        const ink2_mtl_tensor *t = &h->t[wt->dev_i];
        metal_product_encode_bufs(h, ce, t->rows, t->off + (size_t)p->row0 * wt->q_row_bytes,
                                  wt->qtype, p->n_in, p->n_out, p->T, h->y, bx_o[i], h->y, by_o[i]);
    }
    [ce endEncoding];
    metal_product_buffers++;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted || metal_command_failed(cb)) goto done;
    for (int i = 0; i < na; i++) metal_group_copy_out(h->y, ay_o[i], &a[i], ay_b[i]);
    for (int i = 0; i < nb; i++) metal_group_copy_out(h->y, by_o[i], &b[i], by_b[i]);
    metal_product_dispatches += (unsigned long)(na + nb);
    rc = 0;
done:
    pthread_mutex_unlock(&h->lock);
    return rc;
    }
}

static bool metal_product(gpu_ink2 *h, id<MTLBuffer> weights, size_t off, int type,
                          const float *x, int xs, float *y, int ys,
                          int ni, int no, int cols, const float *bias, float scale) {
    @autoreleasepool {
    if (!gpu_ink2_runs(h, type) || !weights || !x || !y || ni <= 0 || no <= 0 || cols <= 0 ||
        xs < ni || ys < no || h->mv[type].threadExecutionWidth != 32)
        return false;
    const size_t xi = sizeof(float) * (size_t)ni, yi = sizeof(float) * (size_t)no;
    pthread_mutex_lock(&h->lock);
    bool ok = metal_product_reserve(h, xi, yi);
    size_t cap = ok ? (size_t)h->x.length / xi : 0;
    if (ok && cap > (size_t)h->y.length / yi) cap = (size_t)h->y.length / yi;
    for (int i = 0; ok && i < cols;) {
        const int n = (size_t)(cols - i) < cap ? cols - i : (int)cap;
        float *xb = h->x.contents;
        for (int t = 0; t < n; t++)
            memcpy(xb + (size_t)t * ni, x + (size_t)(i + t) * xs, xi);
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        if (!ce) { ok = false; break; }
        metal_product_encode(h, ce, weights, off, type, ni, no, n, 0, 0);
        [ce endEncoding];
        metal_product_buffers++;
        [cb commit];
        [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted && !metal_command_failed(cb);
        if (ok) {
            const float *yb = h->y.contents;
            for (int t = 0; t < n; t++) {
                float *dst = y + (size_t)(i + t) * ys;
                if (!bias && scale == 1.0f) memcpy(dst, yb + (size_t)t * no, yi);
                else for (int o = 0; o < no; o++) {
                    const float v = yb[(size_t)t * no + o] * scale;
                    dst[o] = bias ? v + bias[o] : v;
                }
            }
            metal_product_dispatches++;
        }
        i += n;
    }
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

// Inkling's adapter matrices on the device: one instance's A and B for one projection, each its own buffer, owned by
// the pair (never a tensor of the handle, whose table every slot sharing it reads). Both made or neither: a failure
// releases what was made. TEST-ONLY RUNNER_TEST_INK2_LORA_PAIR_FAIL=a or =b: that buffer cannot be made.
struct gpu_ink2_lora_pair { id<MTLBuffer> a, b; size_t bytes; };
static _Atomic long ink2_pairs_live;
long gpu_ink2_lora_pairs_live(void) { return ink2_pairs_live; }
gpu_ink2_lora_pair *gpu_ink2_lora_pair_new(gpu_ink2 *h, const float *a, size_t na, const float *b, size_t nb) {
    @autoreleasepool {
    if (!h || !a || !b || !na || !nb || na > SIZE_MAX - nb) return NULL;
    const char *fail = getenv("RUNNER_TEST_INK2_LORA_PAIR_FAIL");
    gpu_ink2_lora_pair *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->a = fail && !strcmp(fail, "a") ? nil
         : [h->dev newBufferWithBytes:a length:na options:MTLResourceStorageModeShared];
    p->b = !p->a || (fail && !strcmp(fail, "b")) ? nil
         : [h->dev newBufferWithBytes:b length:nb options:MTLResourceStorageModeShared];
    if (!p->a || !p->b) {
        [p->a release];
        [p->b release];
        free(p);
        return NULL;
    }
    p->bytes = na + nb;
    ink2_pairs_live++;
    return p;
    }
}
void gpu_ink2_lora_pair_free(gpu_ink2_lora_pair *p) {
    @autoreleasepool {
    if (!p) return;
    [p->a release];
    [p->b release];
    free(p);
    ink2_pairs_live--;
    }
}
size_t gpu_ink2_lora_pair_bytes(const gpu_ink2_lora_pair *p) { return p ? p->bytes : 0; }

static bool metal_ink2_attn_buffer(gpu_ink2 *h, id<MTLBuffer> *dst, size_t bytes);
// Inkling's adapter delta on the device: y [T][n_out] += scale * B (A x) with the pair's A ([r][n_in]) and B
// ([n_out][r]), in ink2_lora_apply's chains (k_ink2_lora_a, k_ink2_lora_b). The handle's staging and pipelines under
// its lock; its tensor table is not touched. y is read and written whole; false (nothing written) on any failure.
bool gpu_ink2_lora_ok(const gpu_ink2 *h) { return h != NULL; }
// x is T rows xs apart and y T rows ys apart (the staging holds them packed, n_in and n_out apart); its callers
// drain the pool
static bool ink2_lora_rows(gpu_ink2 *h, const gpu_ink2_lora_pair *p, int r, float scale, int n_out, int n_in, int T,
                           const float *x, int xs, float *y, int ys) {
    if (!h || !p || !x || !y || r < 1 || n_in < 1 || n_out < 1 || T < 1 || xs < n_in || ys < n_out) return false;
    const size_t na = sizeof(float) * (size_t)r * (size_t)n_in, nb = sizeof(float) * (size_t)n_out * (size_t)r;
    if (p->a.length < na || p->b.length < nb) return false;
    pthread_mutex_lock(&h->lock);
    if (!h->lora_a) h->lora_a = mk_pipeline(h->dev, h->lib, @"k_ink2_lora_a");
    if (!h->lora_b) h->lora_b = mk_pipeline(h->dev, h->lib, @"k_ink2_lora_b");
    const size_t nx = sizeof(float) * (size_t)T * n_in, ny = sizeof(float) * (size_t)T * n_out,
                 nt = sizeof(float) * (size_t)T * r;
    bool ok = h->lora_a && h->lora_b && metal_ink2_attn_buffer(h, &h->lora_x, nx) &&
              metal_ink2_attn_buffer(h, &h->lora_y, ny) && metal_ink2_attn_buffer(h, &h->lora_t, nt);
    if (ok) {
        float *sx = h->lora_x.contents, *sy = h->lora_y.contents;
        if (xs == n_in) memcpy(sx, x, nx);
        else for (int t = 0; t < T; t++) memcpy(sx + (size_t)t * n_in, x + (size_t)t * xs, sizeof(float) * n_in);
        if (ys == n_out) memcpy(sy, y, ny);
        else for (int t = 0; t < T; t++) memcpy(sy + (size_t)t * n_out, y + (size_t)t * ys, sizeof(float) * n_out);
        const struct { uint32_t r, n_in, n_out, T; float scale; } d =
            { (uint32_t)r, (uint32_t)n_in, (uint32_t)n_out, (uint32_t)T, scale };
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        ok = e != nil;
        if (ok) {
            [e setComputePipelineState:h->lora_a];
            [e setBuffer:p->a offset:0 atIndex:0];
            [e setBuffer:h->lora_x offset:0 atIndex:1];
            [e setBuffer:h->lora_t offset:0 atIndex:2];
            [e setBytes:&d length:sizeof d atIndex:3];
            [e dispatchThreads:MTLSizeMake((NSUInteger)r, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [e setComputePipelineState:h->lora_b];
            [e setBuffer:p->b offset:0 atIndex:0];
            [e setBuffer:h->lora_t offset:0 atIndex:1];
            [e setBuffer:h->lora_y offset:0 atIndex:2];
            [e setBytes:&d length:sizeof d atIndex:3];
            [e dispatchThreads:MTLSizeMake((NSUInteger)n_out, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ok = !metal_command_failed(cb);
        }
        if (ok && ys == n_out) memcpy(y, h->lora_y.contents, ny);
        else if (ok)
            for (int t = 0; t < T; t++)
                memcpy(y + (size_t)t * ys, (const float *)h->lora_y.contents + (size_t)t * n_out, sizeof(float) * n_out);
    }
    pthread_mutex_unlock(&h->lock);
    return ok;
}
bool gpu_ink2_lora(gpu_ink2 *h, const gpu_ink2_lora_pair *p, int r, float scale, int n_out, int n_in, int T,
                   const float *x, float *y) {
    @autoreleasepool {
    return ink2_lora_rows(h, p, r, scale, n_out, n_in, T, x, n_in, y, n_out);
    }
}
// Qwen4's adapter delta beside the products route's device products: the same kernels and chains (lora_apply's,
// output for output), on this instance's handle; x and y are the host graph's strided rows
bool gpu_qwen4_metal_lora(model_t *m, const gpu_ink2_lora_pair *p, int r, float scale, int n_out, int n_in, int T,
                          const float *x, int xs, float *y, int ys) {
    @autoreleasepool {
    return m && m->metal_products && ink2_lora_rows(m->metal_products, p, r, scale, n_out, n_in, T, x, xs, y, ys);
    }
}

bool gpu_ink2_lin(gpu_ink2 *h, int i, int type, size_t row_bytes, int64_t row0, int n_out, int n_in, int T,
                  const float *x, float *y, float scale) {
    if (!gpu_ink2_runs(h, type) || i < 0 || i >= h->n || n_in <= 0 || n_out <= 0 || row0 < 0 ||
        !row_bytes || n_in % ggml_block_size(type) != 0 || row_bytes != ggml_row_size(type, n_in))
        return false;
    const ink2_mtl_tensor *t = &h->t[i];
    const size_t rows = t->bytes / row_bytes;
    if ((uint64_t)row0 > rows || (size_t)n_out > rows - (size_t)row0) return false;
    return metal_product(h, t->rows, t->off + (size_t)row0 * row_bytes, type, x, n_in, y, n_out,
                         n_in, n_out, T, NULL, scale);
}
static bool metal_ink2_attn_buffer(gpu_ink2 *h, id<MTLBuffer> *dst, size_t bytes) {
    if ((*dst).length >= bytes) return true;
    id<MTLBuffer> buf = [h->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf) return false;
    [*dst release];
    *dst = buf;
    return true;
}

// Shared by the dry fit and the load. The mapped weights and the host-visible
// KV and DeltaNet state are already billed by the host. These four buffers
// are private to each Metal sequence.
#define QWEN4_METAL_SCORE_TILE_BYTES ((size_t)16 << 20)
typedef struct { size_t x, y, scores, rows; } qwen4_scratch;

gpu_qwen4_scratch_shape gpu_qwen4_metal_scratch_shape(const model_t *m, const gguf_file *g) {
    gpu_qwen4_scratch_shape s = {
        .project_x = 16 * sizeof(float) * (size_t)m->n_embd,
        .project_y = 16 * sizeof(float) * (size_t)m->n_vocab,
        .heads = m->n_head,
    };
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const gguf_tensor *t = &g->tensors[i];
        if (t->n_dims < 2 || t->ne[0] > INT_MAX || t->ne[1] > INT_MAX) continue;
        size_t in = sizeof(float) * (size_t)t->ne[0], out = sizeof(float) * (size_t)t->ne[1];
        if (s.project_x < in) s.project_x = in;
        if (s.project_y < out) s.project_y = out;
    }
    for (int l = 0; l < m->n_layer + m->mtp_ready; l++) {
        const layer_t *ly = &m->layers[l];
        if (ly->skip_mixer) continue;
        if (ly->recurrent) {
            s.dn_x = sizeof(float) * ((size_t)2 * m->ssm.state * m->ssm.groups +
                                     m->ssm.inner + 2 * (size_t)m->ssm.v_heads);
            s.dn_y = sizeof(float) * (size_t)m->ssm.inner;
        } else if (!ly->attn_sinks && !model_kv_v_shared(m)) {
            size_t row = sizeof(float) * (size_t)model_q_dim(m, l);
            if (s.query_row < row) s.query_row = row;
        }
    }
    return s;
}

static qwen4_scratch qwen4_metal_scratch(gpu_qwen4_scratch_shape s, int ctx, int batch) {
    qwen4_scratch r = { .x = s.project_x, .y = s.project_y };
    size_t x = s.dn_x * (size_t)batch, y = s.dn_y * (size_t)batch;
    if (r.x < x) r.x = x;
    if (r.y < y) r.y = y;
    if (!s.query_row) return r;
    size_t q = s.query_row * (size_t)batch;
    if (r.x < q) r.x = q;
    if (r.y < q) r.y = q;
    size_t score_row = sizeof(float) * s.heads * (size_t)ctx;
    r.scores = score_row * (size_t)batch;
    if (r.scores > QWEN4_METAL_SCORE_TILE_BYTES)
        r.scores = score_row > QWEN4_METAL_SCORE_TILE_BYTES ? score_row : QWEN4_METAL_SCORE_TILE_BYTES;
    // The row map stores one index per scored key plus one count per query.
    r.rows = r.scores / s.heads + sizeof(uint32_t) * (size_t)batch;
    return r;
}

static size_t qwen4_metal_scratch_bytes(qwen4_scratch r) {
    return r.x + r.y + r.scores + r.rows;
}

size_t gpu_qwen4_metal_scratch_bytes(gpu_qwen4_scratch_shape shape, int ctx, int batch) {
    return qwen4_metal_scratch_bytes(qwen4_metal_scratch(shape, ctx, batch));
}

bool gpu_qwen4_metal_requested(const model_t *m) {
    if (!m->hyper_conn || !m->ad || m->ad->id != ARCH_QWEN4EXP) return false;
    if (@available(macOS 15.0, *)) {
        // Keep explicit settings during the transition to auto; retire the
        // override once existing deployments have migrated to --gpu off.
        const char *on = getenv("RUNNER_QWEN4_METAL");
        return on ? !strcmp(on, "1") : m->qwen4_text_export;
    }
    return false;
}

// Keep the fold host-readable for prefix and speculative checkpoints. The
// runtime still owns and frees the aligned allocation after the Metal view.
static void qwen4_metal_bind_recurrence(model_t *m, gpu_ink2 *h) {
    if (!m->ssm_state_floats || m->ssm.v_heads <= 0) return;
    const int hv = m->ssm.inner / m->ssm.v_heads;
    if (hv != m->ssm.state || hv <= 0 || hv > 256 || m->ssm.v_heads > 1024) return;
    h->qwen_dn = mk_pipeline(h->dev, h->lib, h->qwen_ordered ? @"k_dn_recur_cpu" : @"k_dn_recur");
    if (!h->qwen_dn || (!h->qwen_ordered && h->qwen_dn.threadExecutionWidth != 32)) return;
    const size_t page = (size_t)vm_page_size, bytes = sizeof(float) * m->ssm_state_floats;
    const size_t rounded = (bytes + page - 1) / page * page;
    void *state = NULL;
    if (posix_memalign(&state, page, rounded) != 0) return; // portability: ok (Darwin-only Metal source)
    h->qwen_state = [h->dev newBufferWithBytesNoCopy:state length:rounded
                                           options:MTLResourceStorageModeShared deallocator:nil];
    if (!h->qwen_state) { free(state); return; }
    memcpy(state, m->ssm_state_mem, bytes);
    free(m->ssm_state_mem);
    m->ssm_state_mem = state;
}

bool gpu_qwen4_metal_bind(model_t *m, bool ordered) {
    @autoreleasepool {
    if (metal_init_injected("device")) return false;
    gpu_qwen4_scratch_shape shape = gpu_qwen4_metal_scratch_shape(m, &m->gf);
    const qwen4_scratch scratch = qwen4_metal_scratch(shape, m->n_ctx, m->n_batch);
    const size_t workspace = qwen4_metal_scratch_bytes(scratch);
    const uint64_t ram = plat_ram_available_bytes();
    if (ram && workspace > ram) return false;
    gpu_ink2 *h = gpu_ink2_bind();
    if (!h) return false;
    h->wraps = calloc(1, sizeof(*h->wraps));
    if (!h->wraps || !metal_wrap_weights(h->wraps, m, h->dev, m->gf.map_size, (size_t)vm_page_size)) {
        gpu_ink2_free(h);
        return false;
    }
    uint64_t off;
    if (!gpu_ink2_runs(h, m->output->type) ||
        !metal_wbuf_for(h->wraps, (uint64_t)(uintptr_t)m->output->data, m->output->nbytes, &off) ||
        !gpu_ink2_reserve(h, scratch.x, scratch.y) ||
        !metal_ink2_attn_buffer(h, &h->attn_scores, scratch.scores) ||
        !metal_ink2_attn_buffer(h, &h->qwen_rows, scratch.rows)) {
        gpu_ink2_free(h);
        return false;
    }
    h->qwen_attn = mk_pipeline(h->dev, h->lib, @"k_qwen4_sparse_attention");
    // the exact attention's scores and values, in the CPU's order (kernels_ink2.metal)
    if (ordered) {
        h->qa_scores = mk_pipeline(h->dev, h->lib, @"k_qwen4_attn_scores_cpu");
        h->qa_values = mk_pipeline(h->dev, h->lib, @"k_qwen4_attn_values_cpu");
    }
    if (h->qwen_attn && h->qwen_attn.threadExecutionWidth == 32 && !model_kv_v_shared(m)) {
        const size_t kbytes = model_k_boundary_bytes(m, m->n_layer + 1);
        const size_t vbytes = model_v_boundary_bytes(m, m->n_layer + 1);
        h->qwen_k = [h->dev newBufferWithLength:kbytes options:MTLResourceStorageModeShared];
        h->qwen_v = [h->dev newBufferWithLength:vbytes options:MTLResourceStorageModeShared];
        if (h->qwen_k && h->qwen_v) {
            // The host and Metal now address the same storage. Snapshot,
            // rollback and cached-prefix operations still use host pointers.
            free(m->kcache);
            free(m->vcache);
            m->kcache = h->qwen_k.contents;
            m->vcache = h->qwen_v.contents;
            m->kv_owner = KV_OWNER_GPU_BACKEND;
        } else {
            [h->qwen_k release]; h->qwen_k = nil;
            [h->qwen_v release]; h->qwen_v = nil;
        }
    }
    h->qwen_ordered = ordered;
    qwen4_metal_bind_recurrence(m, h);
    m->metal_products = h;
    if (getenv("RUNNER_DEBUG_VRAM"))
        fprintf(stderr, "Qwen4 Metal workspace: %zu bytes per slot\n", workspace);
    fprintf(stderr, "gpu: Qwen4 Metal projections active; %s attention and %s DeltaNet recurrence\n",
            h->qwen_k ? "Metal" : "host", h->qwen_state ? "Metal" : "host");
    return true;
    }
}

bool gpu_qwen4_metal_dn_ready(const model_t *m) {
    return m->metal_products && m->metal_products->qwen_state;
}

const char *gpu_qwen4_metal_detail(const model_t *m) {
    const gpu_ink2 *h = m->metal_products;
    if (h->qwen_k && h->qwen_state) return "host-graph,metal-projections,metal-attention,metal-deltanet,f32";
    if (h->qwen_k) return "host-graph,metal-projections,metal-attention,f32";
    if (h->qwen_state) return "host-graph,metal-projections,metal-deltanet,f32";
    return "host-graph,metal-projections,f32";
}

static _Atomic unsigned long metal_qwen_dn_dispatches;
unsigned long gpu_metal_qwen4_dn_dispatches(void) { return metal_qwen_dn_dispatches; }

// The inputs are already convolved and L2-normalized by the host. The
// Qwen4-specific sigmoid output gate is applied by the host after readout.
typedef struct { int32_t n, cd, sk, ng, nh, hv, kd, inner; float rcp; } dn_cpu_args;   // kernels_ink2.metal's
_Static_assert(sizeof(dn_cpu_args) == 36, "dn_cpu_args mirrors kernels_ink2.metal");

const float *gpu_qwen4_metal_dn(model_t *m, int layer, int first, int n, const float *beta, const float *decay,
                                float rcp) {
    @autoreleasepool {
    gpu_ink2 *h = m->metal_products;
    const int sk = m->ssm.state, ng = m->ssm.groups, nh = m->ssm.v_heads;
    const int inner = m->ssm.inner, hv = inner / nh, kd = sk * ng, cd = 2 * kd + inner;
    const size_t cv_bytes = sizeof(float) * (size_t)n * cd;
    const size_t gate_bytes = sizeof(float) * (size_t)n * nh;
    const size_t state_off = sizeof(float) * (size_t)model_rec_slot(m, layer) * nh * hv * hv;
    const dn_cpu_args args = { n, cd, sk, ng, nh, hv, kd, inner, rcp };
    if (h->x.length < cv_bytes + 2 * gate_bytes || h->y.length < sizeof(float) * (size_t)n * inner)
        return NULL;
    unsigned char *stage = h->x.contents;
    memcpy(stage, m->ssm_aux + (size_t)first * cd, cv_bytes);
    memcpy(stage + cv_bytes, beta, gate_bytes);
    memcpy(stage + cv_bytes + gate_bytes, decay, gate_bytes);
    id<MTLCommandBuffer> cb = [h->q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    if (!ce) return NULL;
    [ce setComputePipelineState:h->qwen_dn];
    [ce setBuffer:h->x offset:0 atIndex:0];
    [ce setBuffer:h->x offset:cv_bytes atIndex:1];
    [ce setBuffer:h->x offset:cv_bytes + gate_bytes atIndex:2];
    if (h->qwen_ordered) {
        [ce setBuffer:h->qwen_state offset:state_off atIndex:3];
        [ce setBuffer:h->y offset:0 atIndex:4];
        [ce setBytes:&args length:sizeof args atIndex:5];
        const NSUInteger tg = hv < 64 ? (NSUInteger)hv : 64;
        [ce dispatchThreads:MTLSizeMake((NSUInteger)hv, (NSUInteger)nh, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else {
        const layer_t *ly = &m->layers[layer];
        const dn_args normal = { n, cd, 0, 0, cd, sk, ng, nh, hv, kd, inner, DN_L2_EPS, m->rms_eps };
        [ce setBytes:ly->ssm_dt length:sizeof(float) * (size_t)nh atIndex:3];
        [ce setBytes:ly->ssm_a length:sizeof(float) * (size_t)nh atIndex:4];
        [ce setBuffer:h->qwen_state offset:state_off atIndex:5];
        [ce setBuffer:h->y offset:0 atIndex:6];
        [ce setBytes:&normal length:sizeof normal atIndex:7];
        [ce dispatchThreadgroups:MTLSizeMake(hv, nh, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return NULL;
    metal_qwen_dn_dispatches++;
    return h->y.contents;
    }
}

static bool qwen4_metal_host_expert(const model_t *m, const gguf_tensor *w) {
    if (!m->moe_host) return false;
    int layer = -1, suffix = 0;
    if (sscanf(w->name, "blk.%d.%n", &layer, &suffix) != 1 || !suffix ||
        layer < 0 || layer > m->n_layer || !m->moe_host[layer])
        return false;
    const char *name = w->name + suffix;
    return strstr(name, "_exps.") || !strncmp(name, "ffn_gate.", 9) ||
           !strncmp(name, "ffn_up.", 7) || !strncmp(name, "ffn_down.", 9);
}

int gpu_qwen4_metal_mm(model_t *m, const gguf_tensor *w, const float *x, int xs, float *y, int ys,
                       int ni, int no, const float *bias, int cols) {
    gpu_ink2 *h = m->metal_products;
    if (!gpu_ink2_runs(h, w->type) || !w->data || ni <= 0 || no <= 0 ||
        ni % ggml_block_size(w->type) != 0 || w->ne[0] != (uint64_t)ni ||
        qwen4_metal_host_expert(m, w) || metal_inject_no_kernel(w->type))
        return 0;
    const size_t rb = ggml_row_size(w->type, ni);
    if ((size_t)no > w->nbytes / rb) return 0;
    uint64_t off;
    id<MTLBuffer> weights = metal_wbuf_for(h->wraps, (uint64_t)(uintptr_t)w->data, rb * (size_t)no, &off);
    if (!weights) return 0;  // generated or converted host tensor
    if (h->x.length < sizeof(float) * (size_t)ni || h->y.length < sizeof(float) * (size_t)no)
        return -1;  // the admitted private workspace is fixed for this slot
    return metal_product(h, weights, off, w->type, x, xs, y, ys, ni, no, cols, bias, w->scale) ? 1 : -1;
}

int gpu_qwen4_metal_mm_parts(model_t *m, const qwen4_metal_mm_part *parts, int np) {
    @autoreleasepool {
    if (!m || !parts || np < 2 || np > 512) return 0;
    gpu_ink2 *h = m->metal_products;
    if (!h) return 0;

    id<MTLBuffer> wbufs[512];
    uint64_t woffs[512];
    size_t xb[512], yb[512];
    size_t xo[512], yo[512];
    bool x_copy[512];
    int wave_end[512], n_waves = 0;
    int rc = 0;

    pthread_mutex_lock(&h->lock);
    const size_t xlen = h->x.length, ylen = h->y.length;
    for (int i = 0; i < np; i++) {
        const qwen4_metal_mm_part *p = &parts[i];
        const gguf_tensor *w = p->w;
        if (!w || !w->data || !p->x || !p->y || p->ni <= 0 || p->no <= 0 || p->cols <= 0 ||
            p->xs < p->ni || p->ys < p->no ||
            !gpu_ink2_runs(h, w->type) || h->mv[w->type].threadExecutionWidth != 32 ||
            p->ni % ggml_block_size(w->type) != 0 || w->ne[0] != (uint64_t)p->ni ||
            qwen4_metal_host_expert(m, w) || metal_inject_no_kernel(w->type)) {
            rc = 0;
            goto done;
        }
        const size_t rb = ggml_row_size(w->type, p->ni);
        if (!rb || (size_t)p->no > w->nbytes / rb) { rc = 0; goto done; }
        uint64_t off = 0;
        id<MTLBuffer> weights = metal_wbuf_for(h->wraps, (uint64_t)(uintptr_t)w->data, rb * (size_t)p->no, &off);
        if (!weights) { rc = 0; goto done; }
        if (xlen < sizeof(float) * (size_t)p->ni || ylen < sizeof(float) * (size_t)p->no) {
            rc = -1;
            goto done;
        }
        if ((size_t)p->cols > SIZE_MAX / (sizeof(float) * (size_t)p->ni) ||
            (size_t)p->cols > SIZE_MAX / (sizeof(float) * (size_t)p->no)) {
            rc = 0;
            goto done;
        }
        xb[i] = sizeof(float) * (size_t)p->cols * (size_t)p->ni;
        yb[i] = sizeof(float) * (size_t)p->cols * (size_t)p->no;
        if (xb[i] > xlen || yb[i] > ylen) { rc = 0; goto done; }
        wbufs[i] = weights;
        woffs[i] = off;
    }

    for (int i0 = 0; i0 < np;) {
        size_t nx = 0, ny = 0;
        int i1 = i0;
        while (i1 < np) {
            const qwen4_metal_mm_part *p = &parts[i1];
            bool reuse = false;
            size_t pxo = nx;
            for (int k = i0; k < i1; k++) {
                if (parts[k].x == p->x && parts[k].xs == p->xs &&
                    parts[k].ni == p->ni && parts[k].cols == p->cols) {
                    reuse = true;
                    pxo = xo[k];
                    break;
                }
            }
            if ((!reuse && (nx > xlen || xb[i1] > xlen - nx)) || ny > ylen || yb[i1] > ylen - ny) break;
            xo[i1] = pxo;
            yo[i1] = ny;
            x_copy[i1] = !reuse;
            if (!reuse) nx = (nx + xb[i1] + 15) & ~(size_t)15;
            ny = (ny + yb[i1] + 15) & ~(size_t)15;
            i1++;
        }
        if (i1 == i0) { rc = 0; goto done; }
        wave_end[n_waves++] = i1;
        i0 = i1;
    }
    if (n_waves >= np) { rc = 0; goto done; }

    for (int wv = 0, i0 = 0; wv < n_waves; wv++) {
        const int i1 = wave_end[wv];
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        if (!ce) { rc = -1; goto done; }
        for (int i = i0; i < i1; i++) {
            const qwen4_metal_mm_part *p = &parts[i];
            if (x_copy[i]) {
                float *dst = (float *)((char *)h->x.contents + xo[i]);
                if (p->xs == p->ni) {
                    memcpy(dst, p->x, xb[i]);
                } else {
                    const size_t row_b = sizeof(float) * (size_t)p->ni;
                    for (int t = 0; t < p->cols; t++)
                        memcpy(dst + (size_t)t * p->ni, p->x + (size_t)t * p->xs, row_b);
                }
            }
            metal_product_encode(h, ce, wbufs[i], (size_t)woffs[i], p->w->type,
                                 p->ni, p->no, p->cols, xo[i], yo[i]);
        }
        [ce endEncoding];
        metal_product_buffers++;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || metal_command_failed(cb)) {
            rc = -1;
            goto done;
        }
        for (int i = i0; i < i1; i++) {
            const qwen4_metal_mm_part *p = &parts[i];
            const float *yb_src = (const float *)((const char *)h->y.contents + yo[i]);
            const float scale = p->w->scale;
            const float *bias = p->bias;
            const size_t yi = sizeof(float) * (size_t)p->no;
            for (int t = 0; t < p->cols; t++) {
                float *dst = p->y + (size_t)t * p->ys;
                if (!bias && scale == 1.0f) {
                    memcpy(dst, yb_src + (size_t)t * p->no, yi);
                } else {
                    for (int o = 0; o < p->no; o++) {
                        const float v = yb_src[(size_t)t * p->no + o] * scale;
                        dst[o] = bias ? v + bias[o] : v;
                    }
                }
            }
        }
        metal_product_dispatches += (unsigned long)(i1 - i0);
        i0 = i1;
    }
    rc = 1;
done:
    pthread_mutex_unlock(&h->lock);
    return rc;
    }
}

// ---------------------------------------------------------------- --train-gpu on Metal
// The training context of `runner train --train-gpu` on the Apple GPU (Metal training, first slice): the weight
// products of a step, the forward's, the head's and the recompute's (gpu_train_mm, k_tmm_neon_* or the
// dedicated NemoChonk kernels) and the backward's transposed ones (gpu_train_mvt, k_tmvt_*), on the
// device; everything else (the DeltaNet recurrence, the attention backward, the resident step, the optimizer) stays
// on the CPU, and its stubs above say so by declining. The weights are read where the model file is mapped (zero
// copy, the Qwen4 route's wraps); a tensor outside the mapping (a test's) is copied once. The budget (the device's
// working set, or --train-gpu-budget) bounds the bytes the device takes; a tensor past it, or of a type with no
// kernel here, stays on the CPU for the whole run and the record counts it there. Device mode only: the assist
// (RUNNER_TRAIN_GPU without --train-gpu) promises the CPU chain's bytes, and no kernel here is held to them, so
// gpu_train_mvt declines outside device mode and main.c does not start the assist on a Metal build.
typedef struct { int32_t n_in, n_out, nb, row_bytes; uint64_t w_off; } tmvt_args;   // kernels_ink2.metal's
_Static_assert(sizeof(tmvt_args) == 24, "tmvt_args mirrors kernels_ink2.metal");
enum { TMVT_COLS = 8 };
// the forward products in the CPU's own order (kernels_ink2.metal k_tmm_neon_*): a missing kernel leaves its tensor on CPU
typedef struct { int32_t n_in, n_out, nb, row_bytes; uint64_t w_off; } tmm_args;
_Static_assert(sizeof(tmm_args) == 24, "tmm_args mirrors kernels_ink2.metal");
static const struct { int type; const char *name; } TMM_NEON_KERNELS[] = {
    { T_F32, "k_tmm_neon_f32" }, { T_F16, "k_tmm_neon_f16" }, { T_BF16, "k_tmm_neon_bf16" },
    { T_Q8_0, "k_tmm_neon_q8_0" }, { T_Q4_0, "k_tmm_neon_q4_0" }, { T_Q4_1, "k_tmm_neon_q4_1" },
    { T_Q5_0, "k_tmm_neon_q5_0" }, { T_Q5_1, "k_tmm_neon_q5_1" },
    { T_Q4_K, "k_tmm_neon_q4_K" }, { T_Q5_K, "k_tmm_neon_q5_K" }, { T_Q6_K, "k_tmm_neon_q6_K" },
    { T_IQ3_S, "k_tmm_neon_iq3_s" },
    { T_IQ2_XXS, "k_tmm_neon_iq2_xxs" }, { T_NVFP4, "k_tmm_neon_nvfp4" },   // Nemotron 3.5 Bolt
    // vec_dot's generic branch (decode, then dot_f32_row a block at a time): the Qwen 3.8 and Qwen4 mixes
    { T_Q2_K, "k_tmm_neon_q2_K" }, { T_Q3_K, "k_tmm_neon_q3_K" }, { T_IQ2_XS, "k_tmm_neon_iq2_xs" },
    { T_IQ2_S, "k_tmm_neon_iq2_s" }, { T_IQ1_S, "k_tmm_neon_iq1_s" }, { T_IQ1_M, "k_tmm_neon_iq1_m" },
    // each its own NEON dot's order (dot_iq4_nl_neon, dot_iq4_xs_neon, dot_iq3_xxs_neon, dot_q2_0_neon)
    { T_IQ4_NL, "k_tmm_neon_iq4_nl" }, { T_IQ4_XS, "k_tmm_neon_iq4_xs" }, { T_IQ3_XXS, "k_tmm_neon_iq3_xxs" },
    { T_Q2_0, "k_tmm_neon_q2_0" },
    { T_MXFP4, "k_tmm_neon_mxfp4" },   // the generic route (NemoChonk takes nc_tr_mxfp4_q8)
};
static const struct { int type; const char *name, *ple; } TMVT_KERNELS[] = {
    { T_F32, "k_tmvt_f32", "k_tmm_ple_f32" },
    { T_F16, "k_tmvt_f16", "k_tmm_ple_f16" },
    { T_BF16, "k_tmvt_bf16", "k_tmm_ple_bf16" },
    { T_Q8_0, "k_tmvt_q8_0", "k_tmm_ple_q8_0" },
    { T_Q4_0, "k_tmvt_q4_0", "k_tmm_ple_q4_0" },
    { T_Q4_1, "k_tmvt_q4_1", "k_tmm_ple_q4_1" },
    { T_Q5_0, "k_tmvt_q5_0", "k_tmm_ple_q5_0" },
    { T_Q5_1, "k_tmvt_q5_1", "k_tmm_ple_q5_1" },
    { T_Q4_K, "k_tmvt_q4_K", "k_tmm_ple_q4_K" },
    { T_Q5_K, "k_tmvt_q5_K", "k_tmm_ple_q5_K" },
    { T_Q6_K, "k_tmvt_q6_K", "k_tmm_ple_q6_K" },
    { T_IQ3_S, "k_tmvt_iq3_s", "k_tmm_ple_iq3_s" },
    { T_IQ2_XXS, "k_tmvt_iq2_xxs", "k_tmm_ple_iq2_xxs" },
    { T_NVFP4, "k_tmvt_nvfp4", NULL },   // no PLE product
    { T_Q2_K, "k_tmvt_q2_K", "k_tmm_ple_q2_K" },
    { T_Q3_K, "k_tmvt_q3_K", "k_tmm_ple_q3_K" },
    { T_IQ2_XS, "k_tmvt_iq2_xs", "k_tmm_ple_iq2_xs" },
    { T_IQ2_S, "k_tmvt_iq2_s", "k_tmm_ple_iq2_s" },
    { T_IQ1_S, "k_tmvt_iq1_s", "k_tmm_ple_iq1_s" },
    { T_IQ1_M, "k_tmvt_iq1_m", "k_tmm_ple_iq1_m" },
    { T_IQ4_NL, "k_tmvt_iq4_nl", "k_tmm_ple_iq4_nl" },
    { T_IQ4_XS, "k_tmvt_iq4_xs", "k_tmm_ple_iq4_xs" },
    { T_IQ3_XXS, "k_tmvt_iq3_xxs", "k_tmm_ple_iq3_xxs" },
    { T_Q2_0, "k_tmvt_q2_0", "k_tmm_ple_q2_0" },
    { T_MXFP4, "k_tmvt_mxfp4", "k_tmm_ple_mxfp4" },
};

// RUNNER_QWEN4_METAL_CPU_ORDER: one of the route's products in the order the CPU takes for the same call (model.c
// chooses, as mv_rows does): `batched` is the dequantize-then-f32 order (mv_rows' tile and row paths: four FMA lanes,
// their pairwise sum, an fmaf tail; k_tmm_ple_*, the twin the PLE recompute already holds to it), otherwise the
// native dot (vec_dot, byte-equal to vec_dot_multi and vec_dot_xs; k_tmm_neon_*). Both are the training library's,
// built here in the route's own context. The weights are the route's zero-copy views, as metal_product reads them.
// 1 computed; 0 declined before dispatch for the reasons gpu_qwen4_metal_mm declines (a host-resident expert, a
// tensor outside every view), which the host then computes and counts; -1 an execution error; -2 no twin for this
// type and order (or a batched product with a scale companion, which mv_rows applies to the weights before the dot);
// -4 a row wider than the twins' int32 row stride: the caller fails the run rather than compute it some other way.
// The locked part of gpu_qwen4_metal_mm_ordered: the twin for this order (built on first use), then the dispatches.
// No pool of its own and no lock operation: the caller takes h->lock around it, inside its pool, and releases it before
// that pool drains.
static int q4co_product_locked(gpu_ink2 *h, const gguf_tensor *w, id<MTLBuffer> weights, uint64_t off, size_t rb,
                               const float *x, int xs, float *y, int ys, int ni, int no, const float *bias, int cols,
                               bool batched) {
    const int type = w->type;
    if (!h->co_tried[batched][type]) {
        h->co_tried[batched][type] = true;
        const char *name = NULL;
        if (batched) {
            for (size_t i = 0; i < sizeof TMVT_KERNELS / sizeof *TMVT_KERNELS; i++)
                if (TMVT_KERNELS[i].type == type) name = TMVT_KERNELS[i].ple;
        } else {
            for (size_t i = 0; i < sizeof TMM_NEON_KERNELS / sizeof *TMM_NEON_KERNELS; i++)
                if (TMM_NEON_KERNELS[i].type == type) name = TMM_NEON_KERNELS[i].name;
        }
        if (name && !metal_inject_no_kernel(type)) {
            // retained (mk_pipeline: newComputePipelineStateWithFunction); gpu_ink2_free releases both tables
            id<MTLComputePipelineState> p = mk_pipeline(h->dev, h->lib, [NSString stringWithUTF8String:name]);
            if (batched) h->co_batched[type] = p; else h->co_native[type] = p;
        }
    }
    id<MTLComputePipelineState> pipeline = batched ? h->co_batched[type] : h->co_native[type];
    if (!pipeline) return -2;
    const size_t xi = sizeof(float) * (size_t)ni, yi = sizeof(float) * (size_t)no;
    if (!metal_product_reserve(h, xi, yi)) return -1;
    size_t cap = (size_t)h->x.length / xi;
    if (cap > (size_t)h->y.length / yi) cap = (size_t)h->y.length / yi;
    if (cap == 0) return -1;   // the reserve grew both to one column at least; a workspace that did not is an error
    const float sc = w->scale;
    for (int i = 0; i < cols;) {
        // each column's value is its own (one thread an output), so the chunking does not reach the bytes
        const int n = (size_t)(cols - i) < cap ? cols - i : (int)cap;
        float *xb = h->x.contents;
        for (int t = 0; t < n; t++) memcpy(xb + (size_t)t * ni, x + (size_t)(i + t) * xs, xi);
        const tmm_args a = { ni, no, n, (int32_t)rb, off };
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        if (!ce) return -1;
        [ce setComputePipelineState:pipeline];
        [ce setBuffer:weights offset:0 atIndex:0];
        [ce setBuffer:h->x offset:0 atIndex:1];
        [ce setBuffer:h->y offset:0 atIndex:2];
        [ce setBytes:&a length:sizeof a atIndex:3];
        [ce dispatchThreads:MTLSizeMake((NSUInteger)no, (NSUInteger)n, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (metal_command_failed(cb)) return -1;
        const float *yb = h->y.contents;
        for (int t = 0; t < n; t++) {
            float *dst = y + (size_t)(i + t) * ys;
            const float *src = yb + (size_t)t * no;
            if (sc != 1.0f)   // native only (the caller declines batched with a scale): mv_rows' dot * scale + bias
                for (int o = 0; o < no; o++) dst[o] = src[o] * sc + (bias ? bias[o] : 0.0f);
            else if (!bias) memcpy(dst, src, yi);
            else for (int o = 0; o < no; o++) dst[o] = src[o] + bias[o];
        }
        metal_product_dispatches++;
        i += n;
    }
    return 1;
}

int gpu_qwen4_metal_mm_ordered(model_t *m, const gguf_tensor *w, const float *x, int xs, float *y, int ys,
                               int ni, int no, const float *bias, int cols, bool batched) {
    @autoreleasepool {
    gpu_ink2 *h = m->metal_products;
    if (!h || !w->data || ni <= 0 || no <= 0 || cols <= 0 || xs < ni || ys < no || w->type < 0 ||
        w->type > T_Q2_0 || ni % ggml_block_size(w->type) != 0 || w->ne[0] != (uint64_t)ni ||
        qwen4_metal_host_expert(m, w))
        return 0;
    const size_t rb = ggml_row_size(w->type, ni);
    if (!rb || (size_t)no > w->nbytes / rb) return 0;
    uint64_t off;
    id<MTLBuffer> weights = metal_wbuf_for(h->wraps, (uint64_t)(uintptr_t)w->data, rb * (size_t)no, &off);
    if (!weights) return 0;  // generated or converted host tensor
    if (batched && w->scale != 1.0f) return -2;
    if (rb > (size_t)INT32_MAX) return -4;   // the twins' row stride is an int32 (tmm_args.row_bytes)
    // one straight locked region, released before this pool drains what the dispatches autoreleased
    pthread_mutex_lock(&h->lock);
    const int r = q4co_product_locked(h, w, weights, off, rb, x, xs, y, ys, ni, no, bias, cols, batched);
    pthread_mutex_unlock(&h->lock);
    return r;
    }
}

typedef struct {
    const void *data;
    uint64_t nbytes;
    id<MTLBuffer> buf;            // a wrap of the mapping (not owned) or the tensor's own copy (owned)
    uint64_t off;
    bool dev, owned;
} tm_slot;

typedef struct {
    gpu_ink2 *h;                  // device, queue, the Inkling library (strict math), the weight wraps
    id<MTLComputePipelineState> mvt[T_Q2_0 + 1], ple[T_Q2_0 + 1];
    bool nc;                      // NemoChonk has its own forward reduction order
    id<MTLComputePipelineState> mmn[T_Q2_0 + 1];   // the forward in the CPU's order, where there is one
    id<MTLBuffer> dy, dx;         // the transposed product's staging (and the CPU-order forward's x, y)
    pthread_mutex_t lock;
    tm_slot *seen;
    int n_seen, cap_seen;
    uint64_t budget, dev_bytes, cpu_bytes;
    int on_dev, on_cpu;
    bool budget_set, budget_noted, kernel_noted, range_noted, fail_noted;
    double t_mm, t_mvt, k_mm, k_mvt;
    long n_mm, n_mvt;
    size_t live;                  // the staging bytes this context has counted in tm_live
    // Inkling 2 Mini (gpu_train_ink2_*): the reference route's exact products, their flags and the transposed
    // product's own output (the caller's dx stays its input until the call succeeds)
    id<MTLComputePipelineState> ink2_rows, ink2_mvT;
    id<MTLBuffer> ink2_fl, ink2_out;
    long ink2_calls, ink2_fail_at;   // TEST-ONLY RUNNER_TEST_INK2_TRAIN_FAIL=k: the k-th device call fails
    long ink2_mvt_nz, ink2_fail_mvt_nz_at;   // TEST-ONLY RUNNER_TEST_INK2_TRAIN_FAIL_MVT_NZ=k: the k-th transposed call
                                             // whose dx already holds a nonzero value fails
    bool ink2_flag_all;              // TEST-ONLY RUNNER_TEST_INK2_TRAIN_FLAG_ALL=1: every output flagged
    // Inkling's experts (gpu_train_ink2_expert_*): their decoded float32 rows copied into slots this context owns,
    // keyed by (layer, stack, expert), an LRU bounded by es_cap (the budget left after the matrices, and the host
    // expert cache's own bound); a failure turns them off for the run (es_off) and frees every slot
    struct ink2_eslot { int layer, stack, e; id<MTLBuffer> buf; uint64_t bytes, used; } *es;
    int n_es, cap_es;
    uint64_t es_cap, es_bytes, es_peak, es_clock;
    long es_uploads, es_evictions, es_calls, es_ups;
    long es_fail_at, es_up_fail_at;  // TEST-ONLY RUNNER_TEST_INK2_TRAIN_EXP_FAIL=k / _EXP_UPLOAD_FAIL=k: the k-th
                                     // expert device call / upload fails
    bool es_off;
    // NemoChonk's routed experts (gpu_train_nc_mxfp4): the forward on canonical Q8 rows in the engine's own order, from
    // its library; the calls the device ran
    id<MTLComputePipelineState> nc_mx;
    long n_mvt_done;   // the generic transposed products completed on the device, the run's (no profile resets it)
} train_mtl;

// The training contexts' device staging (the transposed product's dy and dx, the forward's x and y), process-wide:
// what gpu_train_scratch_bytes reports, as CUDA's count of its planes. A freed context counts nothing (#935).
static _Atomic size_t tm_live;
size_t gpu_train_scratch_bytes(void) { return tm_live; }
static void tm_account(train_mtl *t) {   // under t->lock; takes h->lock (metal_product's) after it, never before
    pthread_mutex_lock(&t->h->lock);
    size_t now = (size_t)t->dy.length + (size_t)t->dx.length + (size_t)t->h->x.length + (size_t)t->h->y.length +
                 (size_t)t->ink2_fl.length + (size_t)t->ink2_out.length;
    pthread_mutex_unlock(&t->h->lock);
    if (now >= t->live) tm_live += now - t->live;
    else tm_live -= t->live - now;
    t->live = now;
}

static void train_mtl_free(train_mtl *t) {
    if (!t) return;
    tm_live -= t->live;
    for (int i = 0; i < t->n_seen; i++)
        if (t->seen[i].owned) [t->seen[i].buf release];
    free(t->seen);
    for (size_t i = 0; i < sizeof t->mvt / sizeof *t->mvt; i++) {
        [t->mvt[i] release]; [t->mmn[i] release]; [t->ple[i] release];
    }
    [t->dy release];
    [t->dx release];
    [t->ink2_rows release]; [t->ink2_mvT release];
    [t->nc_mx release];
    [t->ink2_fl release]; [t->ink2_out release];
    for (int i = 0; i < t->n_es; i++) [t->es[i].buf release];
    free(t->es);
    if (t->h) gpu_ink2_free(t->h);
    pthread_mutex_destroy(&t->lock);
    free(t);
}

bool gpu_train_init(model_t *m) {
    @autoreleasepool {
    if (m->train_gpu) return true;
    m->train_gpu_err = 1;   // until a device is up: none usable
    if (metal_init_injected("device")) return false;
    gpu_ink2 *h = gpu_ink2_bind();
    if (!h) return false;
    train_mtl *t = calloc(1, sizeof *t);
    if (!t || pthread_mutex_init(&t->lock, NULL) != 0) { free(t); gpu_ink2_free(h); return false; }
    t->h = h;
    t->nc = m->nemochonk != NULL;
    if (t->nc) {
        char why[256] = {0};
        id<MTLLibrary> lib = nc_library(h->dev, why, sizeof why);
        if (lib) {
            t->nc_mx = mk_pipeline(h->dev, lib, @"nc_tr_mxfp4_q8");
            t->mvt[T_MXFP4] = mk_pipeline(h->dev, lib, @"nc_tr_tmvt_mxfp4");
            t->mvt[T_Q8_0] = mk_pipeline(h->dev, lib, @"nc_grad_q8_0");
            t->mvt[T_BF16] = mk_pipeline(h->dev, lib, @"nc_grad_bf16");
            t->mmn[T_Q8_0] = mk_pipeline(h->dev, lib, @"nc_matvec_q8_0");
            t->mmn[T_BF16] = mk_pipeline(h->dev, lib, @"nc_matvec_bf16");
            [lib release];
        }
        const int types[] = { T_Q8_0, T_BF16, T_MXFP4 };
        for (size_t i = 0; i < sizeof types / sizeof *types; i++) {
            id<MTLComputePipelineState> ps = types[i] == T_MXFP4 ? t->nc_mx : t->mmn[types[i]];
            if (!ps || ps.threadExecutionWidth != 32 || ps.maxTotalThreadsPerThreadgroup < 256 ||
                !t->mvt[types[i]] || t->mvt[types[i]].maxTotalThreadsPerThreadgroup < 64) {
                fprintf(stderr, "train-gpu: cannot run NemoChonk %s products on Metal%s%s\n",
                        ggml_type_name(types[i]), *why ? ": " : "", why);
                train_mtl_free(t);
                return false;
            }
        }
    } else {
        for (size_t i = 0; i < sizeof TMVT_KERNELS / sizeof *TMVT_KERNELS; i++)
            t->mvt[TMVT_KERNELS[i].type] =
                mk_pipeline(h->dev, h->lib, [NSString stringWithUTF8String:TMVT_KERNELS[i].name]);
        for (size_t i = 0; i < sizeof TMM_NEON_KERNELS / sizeof *TMM_NEON_KERNELS; i++) {
            const int type = TMM_NEON_KERNELS[i].type;
            if (!metal_inject_no_kernel(type))
                t->mmn[type] = mk_pipeline(h->dev, h->lib, [NSString stringWithUTF8String:TMM_NEON_KERNELS[i].name]);
        }
    }
    if (m->ink2) {   // Inkling 2 Mini's reference products (gpu_train_ink2_*)
        t->ink2_rows = mk_pipeline(h->dev, h->lib, @"k_ink2_tr_rows");
        t->ink2_mvT = mk_pipeline(h->dev, h->lib, @"k_ink2_tr_mvT");
        const char *fa = getenv("RUNNER_TEST_INK2_TRAIN_FAIL");
        t->ink2_fail_at = fa && *fa ? atol(fa) : 0;
        const char *fz = getenv("RUNNER_TEST_INK2_TRAIN_FAIL_MVT_NZ");
        t->ink2_fail_mvt_nz_at = fz && *fz ? atol(fz) : 0;
        const char *ef = getenv("RUNNER_TEST_INK2_TRAIN_EXP_FAIL");
        t->es_fail_at = ef && *ef ? atol(ef) : 0;
        const char *eu = getenv("RUNNER_TEST_INK2_TRAIN_EXP_UPLOAD_FAIL");
        t->es_up_fail_at = eu && *eu ? atol(eu) : 0;
        const char *fl = getenv("RUNNER_TEST_INK2_TRAIN_FLAG_ALL");
        t->ink2_flag_all = fl && !strcmp(fl, "1");
    }
    // the weights where the file maps them; a model with no file (a test's) copies its tensors instead, and Inkling's
    // reference route places its decoded float32 matrices (gpu_train_ink2_place), never the file's rows
    if (m->gf.n_tensors && m->gf.map_size && !m->ink2) {
        h->wraps = calloc(1, sizeof(*h->wraps));
        if (h->wraps && !metal_wrap_weights(h->wraps, m, h->dev, m->gf.map_size, (size_t)vm_page_size)) {
            free(h->wraps);
            h->wraps = NULL;   // each tensor is copied on first use instead
        }
    }
    const uint64_t avail = (uint64_t)h->dev.recommendedMaxWorkingSetSize;
    if (m->train_gpu_budget) {
        if (m->train_gpu_budget > avail) {
            fprintf(stderr, "error: --train-gpu-budget %llu is more than the Metal device's working set "
                    "(%llu bytes)\n", (unsigned long long)m->train_gpu_budget, (unsigned long long)avail);
            m->train_gpu_err = 2;
            train_mtl_free(t);
            return false;
        }
        t->budget = m->train_gpu_budget;
        t->budget_set = true;
    } else {
        t->budget = avail;
    }
    fprintf(stderr, "train-gpu: Metal on %s, weights %s (budget %.1f GB%s); the weight products of a step on "
            "the device, the rest of it on the CPU\n", h->dev.name.UTF8String,
            m->ink2 ? "the reference route's float32 matrices, copied in file order"
                    : h->wraps ? "read where the file maps them" : "copied on first use", t->budget / 1e9,
            t->budget_set ? ", --train-gpu-budget" : ", the device's working set");
    m->train_gpu = t;
    m->train_gpu_err = 0;
    return true;
    }
}

void gpu_train_free(model_t *m) {
    @autoreleasepool {
    if (!m || !m->train_gpu) return;
    train_mtl_free(m->train_gpu);
    m->train_gpu = NULL;
    }
}

// MXFP4's halved block scale, 2^(e - 128), is a float32 subnormal at e 0 and 1, which the device flushes, and inf at
// e 255: a block there with a nonzero code (codes 0 and 8 are zero on both sides whatever the scale, as in the
// quantizer's empty block, e 0) or any block at e 255 keeps the tensor off the generic MXFP4 kernels, so their bits
// stay the CPU's. Every other scale gives normal weights, and the range left is the library's (a product or sum
// below the normals is flushed, for every type alike).
static bool tm_mxfp4_in_range(const uint8_t *p, uint64_t nbytes) {
    for (uint64_t b = 0; b + 17 <= nbytes; b += 17) {
        const uint8_t e = p[b];
        if (e > 1 && e < 255) continue;
        if (e == 255) return false;
        for (int k = 1; k <= 16; k++)
            if (p[b + k] & 0x77u) return false;
    }
    return true;
}

// The tensor's place for the run, decided at its first use: the device (its wrap, or a copy) when its type has both
// kernels, its scale is supported, its values are in the device's range and it fits the budget; else the CPU, counted
// and said once. NULL: this call's shape is
// not the tensor's rows (the call runs on the CPU; the same site declines the same way every time).
static tm_slot *tm_take(train_mtl *t, const gguf_tensor *w, int n_in, int n_out) {
    if (!w->data || n_in <= 0 || n_out <= 0 || w->ne[0] != (uint64_t)n_in || w->type > T_Q2_0) return NULL;
    const int bs = ggml_block_size(w->type);
    if (bs <= 0 || n_in % bs != 0) return NULL;
    const size_t rb = ggml_row_size(w->type, n_in);
    if (!rb || (uint64_t)n_out > w->nbytes / rb) return NULL;
    for (int i = 0; i < t->n_seen; i++)
        if (t->seen[i].data == w->data && t->seen[i].nbytes == w->nbytes) return &t->seen[i];
    if (t->n_seen == t->cap_seen) {
        int cap = t->cap_seen ? 2 * t->cap_seen : 64;
        tm_slot *ns = realloc(t->seen, sizeof *ns * (size_t)cap);
        if (!ns) return NULL;
        t->seen = ns;
        t->cap_seen = cap;
    }
    tm_slot s = { w->data, w->nbytes, nil, 0, false, false };
    // A missing training pipeline must demote the whole tensor. The inference
    // kernel can use a different reduction order and change the adapter.
    const bool forward = (!t->nc || n_in % 32 == 0) &&
                         (t->nc && w->type == T_MXFP4 ? t->nc_mx : t->mmn[w->type]) != nil;
    const bool kernels = forward && t->mvt[w->type] && !(t->nc && metal_inject_no_kernel(w->type));
    // a scale companion where both products apply it in the CPU's order: NVFP4 (the forward's dot * scale + bias on
    // the host after k_tmm_neon_nvfp4, as mv_rows; k_tmvt_nvfp4 scales each decoded weight, as matvec_t)
    const bool scaled_ok = w->type == T_NVFP4 && !t->nc && t->mmn[T_NVFP4] != nil;
    if (!kernels || (w->scale != 1.0f && !scaled_ok)) {
        if (!t->kernel_noted) {
            t->kernel_noted = true;
            fprintf(stderr, "train-gpu: %s (%s%s) has no Metal training product here; it and any other such "
                    "tensor train on the CPU (the record counts them)\n", w->name, ggml_type_name(w->type),
                    kernels ? ", scaled" : "");
        }
    } else if (!t->nc && w->type == T_MXFP4 && !tm_mxfp4_in_range(w->data, w->nbytes)) {
        if (!t->range_noted) {
            t->range_noted = true;
            fprintf(stderr, "train-gpu: %s (MXFP4) has block scales outside the device's float range (subnormal "
                    "or infinite); it and any other such tensor train on the CPU (the record counts them)\n",
                    w->name);
        }
    } else if (t->dev_bytes + w->nbytes > t->budget) {
        if (!t->budget_noted) {
            t->budget_noted = true;
            fprintf(stderr, "train-gpu: the device budget is reached after %.1f GB, remaining tensors train on "
                    "the CPU (the adapter's bits depend on this split; the record names it)\n", t->dev_bytes / 1e9);
        }
    } else {
        uint64_t off = 0;
        id<MTLBuffer> b = t->h->wraps
            ? metal_wbuf_for(t->h->wraps, (uint64_t)(uintptr_t)w->data, w->nbytes, &off) : nil;
        if (!b) {
            b = [t->h->dev newBufferWithBytes:w->data length:w->nbytes options:MTLResourceStorageModeShared];
            off = 0;
            s.owned = b != nil;
        }
        if (b) { s.buf = b; s.off = off; s.dev = true; }
    }
    if (s.dev) { t->on_dev++; t->dev_bytes += w->nbytes; }
    else { t->on_cpu++; t->cpu_bytes += w->nbytes; }
    t->seen[t->n_seen] = s;
    return &t->seen[t->n_seen++];
}

// A device product of the tensor failed (an allocation, a command buffer): the call returns false and the caller
// computes it on the CPU, rewriting its whole output (a forward's y, a transposed product's dx, which the device
// wrote only on success). The tensor then stays on the CPU for the rest of the run and the record counts it there:
// no call the CPU computed is counted as the device's (n_mm and n_mvt count successful calls only). Under t->lock.
static void tm_demote(train_mtl *t, const void *data, uint64_t nbytes, const char *name, const char *why) {
    for (int i = 0; i < t->n_seen; i++) {
        tm_slot *s = &t->seen[i];
        if (s->data != data || s->nbytes != nbytes || !s->dev) continue;
        s->dev = false;
        if (s->owned) [s->buf release];   // a caller still using it holds its own reference
        s->buf = nil;
        s->owned = false;
        t->on_dev--;
        t->dev_bytes -= nbytes;
        t->on_cpu++;
        t->cpu_bytes += nbytes;
        if (!t->fail_noted) {
            t->fail_noted = true;
            fprintf(stderr, "train-gpu: a Metal product of %s failed (%s); it trains on the CPU for the rest of "
                    "the run (the record counts it there)\n", name, why);
        }
        return;
    }
}

static bool tm_grow(train_mtl *t, id<MTLBuffer> *b, size_t bytes);
// The forward in the CPU's own order: x's columns staged packed, one thread a row and column, y scattered back with
// the bias added on the host after the product, as mv_rows adds it (dot * scale + bias).
static bool tm_mm_neon(train_mtl *t, id<MTLBuffer> w, uint64_t off, int type, const float *x, int xs, float *y, int ys,
                       int n_in, int n_out, const float *bias, int nb, bool ple, double *gpu_s, float sc) {
    @autoreleasepool {
    if (t->nc && (ple || (off & 3u))) return false;
    pthread_mutex_lock(&t->lock);   // the staging is the transposed product's, under the same lock
    const size_t nx = sizeof(float) * (size_t)nb * n_in, ny = sizeof(float) * (size_t)nb * n_out;
    // Only a model with a wide PLE recompute needs this extra pipeline.
    if (ple && !t->ple[type]) {
        for (size_t i = 0; i < sizeof TMVT_KERNELS / sizeof *TMVT_KERNELS; i++)
            if (TMVT_KERNELS[i].type == type) {
                if (TMVT_KERNELS[i].ple)
                    t->ple[type] = mk_pipeline(t->h->dev, t->h->lib, [NSString stringWithUTF8String:TMVT_KERNELS[i].ple]);
                break;
            }
    }
    id<MTLComputePipelineState> pipeline = ple ? t->ple[type] : t->mmn[type];
    bool ok = pipeline && tm_grow(t, &t->dx, nx) && tm_grow(t, &t->dy, ny);
    if (ok) {
        float *xb = t->dx.contents;
        for (int c = 0; c < nb; c++) memcpy(xb + (size_t)c * n_in, x + (size_t)c * xs, sizeof(float) * (size_t)n_in);
        const tmm_args a = { n_in, n_out, nb, (int32_t)ggml_row_size(type, n_in), off };
        id<MTLCommandBuffer> cb = [t->h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        ok = ce != nil;
        if (ok) {
            [ce setComputePipelineState:pipeline];
            [ce setBuffer:w offset:t->nc ? (NSUInteger)off : 0 atIndex:0];
            [ce setBuffer:t->dx offset:0 atIndex:1];
            [ce setBuffer:t->dy offset:0 atIndex:2];
            if (t->nc) {
                // Same 32 rows x 8 columns and 8-lane reduction as the engine's forward.
                [ce setBytes:&n_in length:sizeof n_in atIndex:3];
                [ce setBytes:&n_out length:sizeof n_out atIndex:4];
                [ce setBytes:&nb length:sizeof nb atIndex:5];
                [ce dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_out + 31) / 32, ((NSUInteger)nb + 7) / 8, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [ce setBytes:&a length:sizeof a atIndex:3];
                [ce dispatchThreads:MTLSizeMake((NSUInteger)n_out, (NSUInteger)nb, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ok = !metal_command_failed(cb);
            if (ok && gpu_s) *gpu_s += cb.GPUEndTime - cb.GPUStartTime;
        }
        if (ok) {
            const float *yb = t->dy.contents;
            for (int c = 0; c < nb; c++) {
                float *dst = y + (size_t)c * ys;
                const float *src = yb + (size_t)c * n_out;
                if (sc != 1.0f)   // a scale companion (NVFP4): mv_rows' own expression, dot * scale + bias
                    for (int o = 0; o < n_out; o++) dst[o] = src[o] * sc + (bias ? bias[o] : 0.0f);
                else if (!bias) memcpy(dst, src, sizeof(float) * (size_t)n_out);
                else for (int o = 0; o < n_out; o++) dst[o] = src[o] + bias[o];
            }
        }
    }
    pthread_mutex_unlock(&t->lock);
    return ok;
    }
}

static bool tm_forward(model_t *m, const gguf_tensor *w, const float *x, int x_stride, float *y, int y_stride,
                       int n_in, int n_out, const float *bias, int nb, bool ple) {
    train_mtl *t = m ? m->train_gpu : NULL;
    if (!t || !m->train_dev || !w || !x || !y || nb < 1 || x_stride < n_in || y_stride < n_out) return false;
    if (t->nc && w->type == T_MXFP4) return false;   // canonical Q8 input only, via gpu_train_nc_mxfp4
    // the slot is copied under the lock (another call's tm_take may move t->seen) and its buffer held for the call
    pthread_mutex_lock(&t->lock);
    tm_slot *s = tm_take(t, w, n_in, n_out);
    const bool dev = s && s->dev;
    id<MTLBuffer> buf = dev ? [s->buf retain] : nil;
    const uint64_t off = dev ? s->off : 0;
    pthread_mutex_unlock(&t->lock);
    if (!dev) return false;
    double t0 = plat_now(), k = 0;
    bool ok = tm_mm_neon(t, buf, off, w->type, x, x_stride, y, y_stride, n_in, n_out, bias, nb, ple, &k, w->scale);
    [buf release];
    pthread_mutex_lock(&t->lock);
    t->t_mm += plat_now() - t0;
    if (ok) { t->k_mm += k; t->n_mm++; }
    else tm_demote(t, w->data, w->nbytes, w->name, "the forward product");
    tm_account(t);
    pthread_mutex_unlock(&t->lock);
    return ok;
}

bool gpu_train_mm(model_t *m, const gguf_tensor *w, const float *x, int xs, float *y, int ys,
                  int n_in, int n_out, const float *bias, int nb) {
    @autoreleasepool {
        return tm_forward(m, w, x, xs, y, ys, n_in, n_out, bias, nb, false);
    }
}

bool gpu_train_ple_mm(model_t *m, const gguf_tensor *w, const float *x, int xs, float *y, int ys,
                      int n_in, int n_out, const float *bias, int nb) {
    @autoreleasepool {
        return tm_forward(m, w, x, xs, y, ys, n_in, n_out, bias, nb, true);
    }
}

unsigned gpu_train_mm_parts(model_t *m, const gpu_mm_part *p, int np, const float *x, int x_stride, int n_in,
                            int nb) {
    unsigned done = 0;
    for (int s = 0; s < np && s < GPU_MM_PARTS; s++)
        if (gpu_train_mm(m, p[s].w, x, x_stride, p[s].y, p[s].y_stride, n_in, p[s].n_out, p[s].bias, nb))
            done |= 1u << s;
    return done;
}

static bool tm_grow(train_mtl *t, id<MTLBuffer> *b, size_t bytes) {
    if (*b && (*b).length >= bytes) return true;
    id<MTLBuffer> nb = [t->h->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!nb) return false;
    [*b release];
    *b = nb;
    return true;
}

static bool tm_mvt(model_t *m, const gguf_tensor *w, const float *dy, float *dx, int n_in, int n_out, int nb,
                   bool zero) {
    @autoreleasepool {
    train_mtl *t = m ? m->train_gpu : NULL;
    // device mode only: the assist promises the CPU chain's bytes
    if (!t || !m->train_dev || !w || !dy || !dx || nb < 1) return false;
    pthread_mutex_lock(&t->lock);
    tm_slot *s = tm_take(t, w, n_in, n_out);
    const bool dev = s && s->dev;
    bool ok = dev;
    double t0 = plat_now();
    const size_t ny = sizeof(float) * (size_t)nb * n_out, nx = sizeof(float) * (size_t)nb * n_in;
    ok = ok && tm_grow(t, &t->dy, ny) && tm_grow(t, &t->dx, nx);
    id<MTLCommandBuffer> cb = nil;
    if (ok) {
        memcpy(t->dy.contents, dy, ny);
        if (zero) memset(t->dx.contents, 0, nx);   // +0.0f, what the caller holds
        else memcpy(t->dx.contents, dx, nx);
        const tmvt_args a = { n_in, n_out, nb, (int32_t)ggml_row_size(w->type, n_in), s->off };
        cb = [t->h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        ok = ce != nil;
        if (ok) {
            [ce setComputePipelineState:t->mvt[w->type]];
            if (w->type == T_NVFP4) {   // k_tmvt_nvfp4: the companion scales each decoded weight
                const float sc = w->scale;
                [ce setBytes:&sc length:sizeof sc atIndex:4];
            }
            [ce setBuffer:s->buf offset:0 atIndex:0];
            [ce setBuffer:t->dy offset:0 atIndex:1];
            [ce setBuffer:t->dx offset:0 atIndex:2];
            [ce setBytes:&a length:sizeof a atIndex:3];
            [ce dispatchThreads:MTLSizeMake((NSUInteger)n_in, (NSUInteger)((nb + TMVT_COLS - 1) / TMVT_COLS), 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ok = !metal_command_failed(cb);
        }
    }
    if (ok) {
        memcpy(dx, t->dx.contents, nx);
        t->k_mvt += cb.GPUEndTime - cb.GPUStartTime;
    }
    if (dev) {   // the whole call under t->lock: s still points into t->seen
        t->t_mvt += plat_now() - t0;
        if (ok) { t->n_mvt++; t->n_mvt_done++; }
        else tm_demote(t, w->data, w->nbytes, w->name, "the transposed product");
    }
    tm_account(t);
    pthread_mutex_unlock(&t->lock);
    return ok;
    }
}

// NemoChonk's expert forward on the device (--train-gpu): y[r][o] = W[o] . xq[r] for the MXFP4 slice w (its own slot:
// tm_take, under the budget) on rows of canonical Q8 blocks (40 bytes each, n_in / 32 a row), the engine's CPU order
// to the bit (nc_tr_mxfp4_q8), the clamped ReLU^2 applied when act. false: not here or failed (the caller computes it on
// the CPU; a failure leaves the slice there for the run, as tm_demote does)
bool gpu_train_nc_mxfp4(model_t *m, const gguf_tensor *w, const void *xq, int rows, float *y, int n_in, int n_out,
                        bool act) {
    @autoreleasepool {
    train_mtl *t = m ? m->train_gpu : NULL;
    if (!t || !m->train_dev || !t->nc_mx || !w || w->type != T_MXFP4 || !xq || !y ||
        rows < 1 || n_in < 1 || n_out < 1 || n_in % 32)
        return false;
    pthread_mutex_lock(&t->lock);
    tm_slot *s = tm_take(t, w, n_in, n_out);
    const bool dev = s && s->dev;
    bool ok = dev;
    double t0 = plat_now();
    const size_t nx = (size_t)rows * (size_t)(n_in / 32) * 40u, ny = sizeof(float) * (size_t)rows * n_out;
    ok = ok && tm_grow(t, &t->dx, nx) && tm_grow(t, &t->dy, ny);
    id<MTLCommandBuffer> cb = nil;
    if (ok) {
        memcpy(t->dx.contents, xq, nx);
        struct { int n_in, n_out, rows, act; uint64_t w_off; } a = { n_in, n_out, rows, act ? 1 : 0, s->off };
        cb = [t->h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        ok = ce != nil;
        if (ok) {
            [ce setComputePipelineState:t->nc_mx];
            [ce setBuffer:s->buf offset:0 atIndex:0];
            [ce setBuffer:t->dx offset:0 atIndex:1];
            [ce setBuffer:t->dy offset:0 atIndex:2];
            [ce setBytes:&a length:sizeof a atIndex:3];
            [ce dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_out + 31) / 32, (NSUInteger)rows, 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ok = !metal_command_failed(cb);
        }
    }
    if (ok) {
        memcpy(y, t->dy.contents, ny);
        t->k_mm += cb.GPUEndTime - cb.GPUStartTime;
    }
    if (dev) {
        t->t_mm += plat_now() - t0;
        if (ok) t->n_mm++;
        else tm_demote(t, w->data, w->nbytes, w->name, "the expert forward");
    }
    tm_account(t);
    pthread_mutex_unlock(&t->lock);
    return ok;
    }
}

// the generic transposed products the device has completed in this run (gpu_train_mvt / _mvt0; failures excluded):
// never reset, so a caller tells where one call ran from the difference across it
long gpu_train_mvt_done(model_t *m) {
    train_mtl *t = m ? m->train_gpu : NULL;
    if (!t) return 0;
    pthread_mutex_lock(&t->lock);
    const long done = t->n_mvt_done;
    pthread_mutex_unlock(&t->lock);
    return done;
}

bool gpu_train_mvt(model_t *m, const gguf_tensor *w, const float *dy, float *dx, int n_in, int n_out, int nb) {
    return tm_mvt(m, w, dy, dx, n_in, n_out, nb, false);
}

bool gpu_train_mvt0(model_t *m, const gguf_tensor *w, const float *dy, float *dx, int n_in, int n_out, int nb) {
    return tm_mvt(m, w, dy, dx, n_in, n_out, nb, true);
}

void gpu_train_prof(model_t *m, double *t_mm, long *n_mm, double *t_mvt, long *n_mvt, double *k_mm,
                    double *k_mvt) {
    train_mtl *t = m ? m->train_gpu : NULL;
    *t_mm = t ? t->t_mm : 0;
    *n_mm = t ? t->n_mm : 0;
    *t_mvt = t ? t->t_mvt : 0;
    *n_mvt = t ? t->n_mvt : 0;
    *k_mm = t ? t->k_mm : 0;
    *k_mvt = t ? t->k_mvt : 0;
    if (t) {
        t->t_mm = t->t_mvt = t->k_mm = t->k_mvt = 0;
        t->n_mm = t->n_mvt = 0;
    }
}

double gpu_train_dev_wall(model_t *m) {
    train_mtl *t = m ? m->train_gpu : NULL;
    return t ? t->t_mm + t->t_mvt : 0;
}

// ---- Inkling 2 Mini (--train-gpu on the reference route): its float32 matrices placed once, in the caller's order
// (the file's), each copied whole or left on the CPU when the budget cannot take it (then the next is tried); its two
// products in the host loops' exact arithmetic (k_ink2_tr_rows, k_ink2_tr_mvT) with a flag per output the caller
// recomputes on the host. A failed call writes nothing the caller reads, demotes the tensor and returns -1.
int gpu_train_ink2_place(model_t *m, const float *data, size_t floats, const char *name) {
    @autoreleasepool {
    train_mtl *t = m ? m->train_gpu : NULL;
    if (!t || !data || !floats || floats > SIZE_MAX / sizeof(float)) return -1;
    const uint64_t nbytes = sizeof(float) * (uint64_t)floats;
    pthread_mutex_lock(&t->lock);
    int idx = -1;
    for (int i = 0; i < t->n_seen; i++)   // the same rows twice (a tied view) are held and charged once
        if (t->seen[i].data == data && t->seen[i].nbytes == nbytes) { idx = t->seen[i].dev ? i : -2; break; }
    if (idx == -1) {
        bool grown = true;
        if (t->n_seen == t->cap_seen) {
            int cap = t->cap_seen ? 2 * t->cap_seen : 64;
            tm_slot *ns = realloc(t->seen, sizeof *ns * (size_t)cap);
            if (ns) { t->seen = ns; t->cap_seen = cap; } else grown = false;
        }
        tm_slot sl = { data, nbytes, nil, 0, false, false };
        if (!t->ink2_rows || !t->ink2_mvT) {
            if (!t->kernel_noted) {
                t->kernel_noted = true;
                fprintf(stderr, "train-gpu: the Inkling 2 training kernels did not build; every product trains on "
                        "the CPU (the record counts them)\n");
            }
        } else if (t->dev_bytes > t->budget || nbytes > t->budget - t->dev_bytes) {
            if (!t->budget_noted) {
                t->budget_noted = true;
                fprintf(stderr, "train-gpu: %s does not fit the device budget (%.1f GB placed); it and any other "
                        "matrix that does not fit train on the CPU, the rest is still placed in file order (the "
                        "record names the split)\n", name ? name : "a matrix", t->dev_bytes / 1e9);
            }
        } else if (grown) {
            id<MTLBuffer> b = [t->h->dev newBufferWithBytes:data length:nbytes options:MTLResourceStorageModeShared];
            if (b) { sl.buf = b; sl.owned = true; sl.dev = true; }
        }
        if (grown) {
            if (sl.dev) { t->on_dev++; t->dev_bytes += nbytes; }
            else { t->on_cpu++; t->cpu_bytes += nbytes; }
            t->seen[t->n_seen] = sl;
            idx = sl.dev ? t->n_seen : -1;
            t->n_seen++;
        }
    }
    pthread_mutex_unlock(&t->lock);
    return idx < 0 ? -1 : idx;
    }
}

// The caller could not run a device call it meant to (its own staging failed): the tensor is the CPU's from now on,
// as after a failed device call, so the record never counts a matrix the run did not use on the device.
void gpu_train_ink2_demote(model_t *m, int slot) {
    @autoreleasepool {
    train_mtl *t = m ? m->train_gpu : NULL;
    if (!t) return;
    pthread_mutex_lock(&t->lock);
    if (slot >= 0 && slot < t->n_seen && t->seen[slot].dev)
        tm_demote(t, t->seen[slot].data, t->seen[slot].nbytes, "an Inkling matrix", "its host staging");
    tm_account(t);
    pthread_mutex_unlock(&t->lock);
    }
}

// Tensors that train on the CPU by design (Inkling's experts, this slice): counted so the record shows the mix.
void gpu_train_count_cpu(model_t *m, int n, size_t bytes) {
    train_mtl *t = m ? m->train_gpu : NULL;
    if (!t || n <= 0) return;
    pthread_mutex_lock(&t->lock);
    t->on_cpu += n;
    t->cpu_bytes += bytes;
    pthread_mutex_unlock(&t->lock);
}

// The slot's buffer and the byte offset of row row0 of an n_out x n_in block inside it, or nil (not on the device,
// or the block outside the tensor). Under t->lock.
static id<MTLBuffer> ink2_slot_rows(train_mtl *t, int slot, size_t row0, int n_out, int n_in, uint64_t *off) {
    if (slot < 0 || slot >= t->n_seen || n_out <= 0 || n_in <= 0) return nil;
    tm_slot *s = &t->seen[slot];
    if (!s->dev || !s->buf) return nil;
    // the tensor's rows by division, then the block inside them by subtraction: no product here can wrap
    const uint64_t rows = s->nbytes / (sizeof(float) * (uint64_t)n_in);
    if ((uint64_t)row0 > rows || (uint64_t)n_out > rows - (uint64_t)row0) return nil;
    *off = s->off + sizeof(float) * (uint64_t)row0 * (uint64_t)n_in;
    return s->buf;
}

static bool ink2_inject_fail(train_mtl *t) {
    t->ink2_calls++;
    return t->ink2_fail_at > 0 && t->ink2_calls == t->ink2_fail_at;
}

// The two products on weight rows w (from byte off), under t->lock: the staging, the kernel, the outputs and the
// flags back on success (nothing the caller reads on failure), the context's timing and call counts. skip: the
// transposed chain skips a zero dy (the dense backward's) or takes every term (the experts').
typedef struct { uint32_t n_out, n_in, T, x_stride, y_stride, skip; } ink2_tr_args;
static bool ink2_run_rows(train_mtl *t, id<MTLBuffer> w, uint64_t off, int n_out, int n_in, int T, const float *x,
                          size_t xs, float *y, size_t ys, unsigned char *flags) {
    const double t0 = plat_now();
    const size_t nx = sizeof(float) * (size_t)T * n_in, ny = sizeof(float) * (size_t)T * n_out, nf = (size_t)T * n_out;
    bool ok = tm_grow(t, &t->dx, nx) && tm_grow(t, &t->dy, ny) && tm_grow(t, &t->ink2_fl, nf);
    id<MTLCommandBuffer> cb = nil;
    if (ok) {
        float *xb = t->dx.contents;
        for (int c = 0; c < T; c++) memcpy(xb + (size_t)c * n_in, x + (size_t)c * xs, sizeof(float) * (size_t)n_in);
        const ink2_tr_args a = { (uint32_t)n_out, (uint32_t)n_in, (uint32_t)T, (uint32_t)n_in, (uint32_t)n_out, 1 };
        cb = [t->h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        ok = ce != nil;
        if (ok) {
            [ce setComputePipelineState:t->ink2_rows];
            [ce setBuffer:w offset:off atIndex:0];
            [ce setBuffer:t->dx offset:0 atIndex:1];
            [ce setBuffer:t->dy offset:0 atIndex:2];
            [ce setBuffer:t->ink2_fl offset:0 atIndex:3];
            [ce setBytes:&a length:sizeof a atIndex:4];
            [ce dispatchThreads:MTLSizeMake((NSUInteger)n_out, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ok = !metal_command_failed(cb);
        }
    }
    if (ok) {
        const float *yb = t->dy.contents;
        for (int c = 0; c < T; c++) memcpy(y + (size_t)c * ys, yb + (size_t)c * n_out, sizeof(float) * (size_t)n_out);
        if (t->ink2_flag_all) memset(flags, 1, nf);
        else memcpy(flags, t->ink2_fl.contents, nf);
        t->k_mm += cb.GPUEndTime - cb.GPUStartTime;
        t->n_mm++;
    }
    t->t_mm += plat_now() - t0;
    tm_account(t);
    return ok;
}
static bool ink2_run_mvT(train_mtl *t, id<MTLBuffer> w, uint64_t off, int n_out, int n_in, int T, const float *dy,
                         const float *dx_in, float *dx_out, unsigned char *flags, bool skip) {
    const double t0 = plat_now();
    const size_t ny = sizeof(float) * (size_t)T * n_out, nx = sizeof(float) * (size_t)T * n_in, nf = (size_t)T * n_in;
    bool ok = tm_grow(t, &t->dy, ny) && tm_grow(t, &t->dx, nx) && tm_grow(t, &t->ink2_out, nx) &&
              tm_grow(t, &t->ink2_fl, nf);
    id<MTLCommandBuffer> cb = nil;
    if (ok) {
        memcpy(t->dy.contents, dy, ny);
        memcpy(t->dx.contents, dx_in, nx);
        const ink2_tr_args a = { (uint32_t)n_out, (uint32_t)n_in, (uint32_t)T, (uint32_t)n_in, (uint32_t)n_out,
                                 skip ? 1u : 0u };
        cb = [t->h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        ok = ce != nil;
        if (ok) {
            [ce setComputePipelineState:t->ink2_mvT];
            [ce setBuffer:w offset:off atIndex:0];
            [ce setBuffer:t->dy offset:0 atIndex:1];
            [ce setBuffer:t->dx offset:0 atIndex:2];
            [ce setBuffer:t->ink2_out offset:0 atIndex:3];
            [ce setBuffer:t->ink2_fl offset:0 atIndex:4];
            [ce setBytes:&a length:sizeof a atIndex:5];
            [ce dispatchThreads:MTLSizeMake((NSUInteger)n_in, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ok = !metal_command_failed(cb);
        }
    }
    if (ok) {
        memcpy(dx_out, t->ink2_out.contents, nx);
        if (t->ink2_flag_all) memset(flags, 1, nf);
        else memcpy(flags, t->ink2_fl.contents, nf);
        t->k_mvt += cb.GPUEndTime - cb.GPUStartTime;
        t->n_mvt++;
    }
    t->t_mvt += plat_now() - t0;
    tm_account(t);
    return ok;
}

int gpu_train_ink2_rows(model_t *m, int slot, size_t row0, int n_out, int n_in, int T, const float *x, size_t xs,
                        float *y, size_t ys, unsigned char *flags) {
    @autoreleasepool {
    train_mtl *t = m ? m->train_gpu : NULL;
    if (!t || !x || !y || !flags || T < 1 || n_in < 1 || n_out < 1 || xs < (size_t)n_in || ys < (size_t)n_out)
        return -1;
    pthread_mutex_lock(&t->lock);
    uint64_t off = 0;
    id<MTLBuffer> w = ink2_slot_rows(t, slot, row0, n_out, n_in, &off);
    if (!w) { pthread_mutex_unlock(&t->lock); return -1; }
    const bool ok = !ink2_inject_fail(t) && ink2_run_rows(t, w, off, n_out, n_in, T, x, xs, y, ys, flags);
    if (!ok) tm_demote(t, t->seen[slot].data, t->seen[slot].nbytes, "an Inkling matrix", "the forward product");
    pthread_mutex_unlock(&t->lock);
    return ok ? 0 : -1;
    }
}

int gpu_train_ink2_mvT(model_t *m, int slot, size_t row0, int n_out, int n_in, int T, const float *dy,
                       const float *dx_in, float *dx_out, unsigned char *flags) {
    @autoreleasepool {
    train_mtl *t = m ? m->train_gpu : NULL;
    if (!t || !dy || !dx_in || !dx_out || !flags || T < 1 || n_in < 1 || n_out < 1) return -1;
    pthread_mutex_lock(&t->lock);
    uint64_t off = 0;
    id<MTLBuffer> w = ink2_slot_rows(t, slot, row0, n_out, n_in, &off);
    if (!w) { pthread_mutex_unlock(&t->lock); return -1; }
    const size_t nf = (size_t)T * n_in;
    bool nz_fail = false;
    if (t->ink2_fail_mvt_nz_at > 0) {
        bool nz = false;
        for (size_t e = 0; e < nf && !nz; e++) {
            uint32_t b;
            memcpy(&b, dx_in + e, 4);
            nz = (b & 0x7fffffffu) != 0;
        }
        nz_fail = nz && ++t->ink2_mvt_nz == t->ink2_fail_mvt_nz_at;
    }
    const bool ok = !nz_fail && !ink2_inject_fail(t) &&
                    ink2_run_mvT(t, w, off, n_out, n_in, T, dy, dx_in, dx_out, flags, true);
    if (!ok) tm_demote(t, t->seen[slot].data, t->seen[slot].nbytes, "an Inkling matrix", "the transposed product");
    pthread_mutex_unlock(&t->lock);
    return ok ? 0 : -1;
    }
}

// ---- Inkling's experts on the device (--train-gpu): slots keyed by (layer, stack, expert), each the copy of the
// rows get_expert handed over at its upload (never an alias of the host cache's entry or bypass buffer, so neither
// one's reuse can stale it; the decode is deterministic and the weights do not train), evicted least recently used
// within es_cap. Under t->lock.
static void ink2_experts_off(train_mtl *t) {
    for (int i = 0; i < t->n_es; i++) [t->es[i].buf release];
    t->n_es = 0;
    t->es_bytes = 0;
    if (!t->es_off) {
        t->es_off = true;
        fprintf(stderr, "train-gpu: an Inkling expert product failed on the device; every expert product trains on "
                "the CPU for the rest of the run (the record counts it)\n");
    }
}
// the slot, or NULL: declined (*failed false: off, too large or no room) or a failed upload (*failed true)
static struct ink2_eslot *ink2_eslot_get(train_mtl *t, int layer, int stack, int e, const float *W, size_t floats,
                                         bool *failed) {
    *failed = false;
    if (t->es_off || !W || !floats || floats > SIZE_MAX / sizeof(float)) return NULL;
    const uint64_t bytes = sizeof(float) * (uint64_t)floats;
    for (int i = 0; i < t->n_es; i++)
        if (t->es[i].layer == layer && t->es[i].stack == stack && t->es[i].e == e) {
            if (t->es[i].bytes != bytes) return NULL;   // never for one expert; decline rather than guess
            t->es[i].used = ++t->es_clock;
            return &t->es[i];
        }
    if (bytes > t->es_cap) return NULL;
    while (t->n_es && t->es_bytes + bytes > t->es_cap) {   // the least recently used slot out
        int lru = 0;
        for (int i = 1; i < t->n_es; i++) if (t->es[i].used < t->es[lru].used) lru = i;
        [t->es[lru].buf release];
        t->es_bytes -= t->es[lru].bytes;
        t->es[lru] = t->es[--t->n_es];
        t->es_evictions++;
    }
    if (t->n_es == t->cap_es) {
        const int cap = t->cap_es ? 2 * t->cap_es : 64;
        struct ink2_eslot *ns = realloc(t->es, sizeof *ns * (size_t)cap);
        if (!ns) { *failed = true; return NULL; }
        t->es = ns;
        t->cap_es = cap;
    }
    const bool inj = t->es_up_fail_at > 0 && ++t->es_ups == t->es_up_fail_at;
    id<MTLBuffer> b = inj ? nil : [t->h->dev newBufferWithBytes:W length:bytes options:MTLResourceStorageModeShared];
    if (!b) { *failed = true; return NULL; }
    t->es[t->n_es] = (struct ink2_eslot){ layer, stack, e, b, bytes, ++t->es_clock };
    t->es_bytes += bytes;
    if (t->es_bytes > t->es_peak) t->es_peak = t->es_bytes;
    t->es_uploads++;
    return &t->es[t->n_es++];
}

void gpu_train_ink2_expert_cap(model_t *m, size_t bound) {
    train_mtl *t = m ? m->train_gpu : NULL;
    if (!t) return;
    pthread_mutex_lock(&t->lock);
    const uint64_t left = t->budget > t->dev_bytes ? t->budget - t->dev_bytes : 0;
    t->es_cap = left < (uint64_t)bound ? left : (uint64_t)bound;
    pthread_mutex_unlock(&t->lock);
}

static int ink2_expert_call(model_t *m, int layer, int stack, int e, const float *W, size_t floats, bool mvT, int n_out,
                            int n_in, int T, const float *in, const float *dx_in, float *out, unsigned char *flags) {
    @autoreleasepool {
    train_mtl *t = m ? m->train_gpu : NULL;
    if (!t || !W || !in || !out || !flags || T < 1 || n_in < 1 || n_out < 1 || (mvT && !dx_in) ||
        floats != (size_t)n_out * (size_t)n_in || !t->ink2_rows || !t->ink2_mvT)
        return 1;
    pthread_mutex_lock(&t->lock);
    bool failed = false;
    struct ink2_eslot *sl = ink2_eslot_get(t, layer, stack, e, W, floats, &failed);
    int rc;
    if (!sl) {
        rc = failed ? -1 : 1;
    } else {
        const bool inj = t->es_fail_at > 0 && ++t->es_calls == t->es_fail_at;
        const bool ok = !inj && (mvT ? ink2_run_mvT(t, sl->buf, 0, n_out, n_in, T, in, dx_in, out, flags, false)
                                     : ink2_run_rows(t, sl->buf, 0, n_out, n_in, T, in, (size_t)n_in, out,
                                                     (size_t)n_out, flags));
        rc = ok ? 0 : -1;
    }
    if (rc < 0) ink2_experts_off(t);
    pthread_mutex_unlock(&t->lock);
    return rc;
    }
}
int gpu_train_ink2_expert_rows(model_t *m, int layer, int stack, int e, const float *W, int n_out, int n_in, int T,
                               const float *x, float *y, unsigned char *flags) {
    return ink2_expert_call(m, layer, stack, e, W, (size_t)n_out * (size_t)n_in, false, n_out, n_in, T, x, NULL, y,
                            flags);
}
int gpu_train_ink2_expert_mvT(model_t *m, int layer, int stack, int e, const float *W, int n_out, int n_in, int T,
                              const float *dy, const float *dx_in, float *dx_out, unsigned char *flags) {
    return ink2_expert_call(m, layer, stack, e, W, (size_t)n_out * (size_t)n_in, true, n_out, n_in, T, dy, dx_in,
                            dx_out, flags);
}
// the caller could not stage a call (its own buffers): the same as a failed one, the experts off for the run
void gpu_train_ink2_experts_off(model_t *m) {
    @autoreleasepool {
    train_mtl *t = m ? m->train_gpu : NULL;
    if (!t) return;
    pthread_mutex_lock(&t->lock);
    ink2_experts_off(t);
    pthread_mutex_unlock(&t->lock);
    }
}
void gpu_train_ink2_expert_stats(model_t *m, long *uploads, long *evictions, size_t *peak, size_t *cap, bool *off) {
    train_mtl *t = m ? m->train_gpu : NULL;
    *uploads = t ? t->es_uploads : 0;
    *evictions = t ? t->es_evictions : 0;
    *peak = t ? (size_t)t->es_peak : 0;
    *cap = t ? (size_t)t->es_cap : 0;
    *off = t && t->es_off;
}

void gpu_train_placement(model_t *m, int *on_dev, size_t *dev_bytes, int *on_cpu, size_t *cpu_bytes,
                         size_t *budget, bool *budget_set) {
    train_mtl *t = m ? m->train_gpu : NULL;
    *on_dev = t ? t->on_dev : 0;
    *on_cpu = t ? t->on_cpu : 0;
    *dev_bytes = t ? (size_t)t->dev_bytes : 0;
    *cpu_bytes = t ? (size_t)t->cpu_bytes : 0;
    *budget = t ? (size_t)t->budget : 0;
    *budget_set = t && t->budget_set;
}

bool gpu_ink2_experts(gpu_ink2 *h, int i13, int i2, int type13, int type2, size_t rb13, size_t rb2, int H, int F,
                      int E, int T, const float *x, const unsigned char *chosen, const float *wt, const float *s13,
                      const float *s2, float gate_cap, float up_cap, float *out) {
    (void)h; (void)i13; (void)i2; (void)type13; (void)type2; (void)rb13; (void)rb2; (void)H; (void)F; (void)E; (void)T;
    (void)x; (void)chosen; (void)wt; (void)s13; (void)s2; (void)gate_cap; (void)up_cap; (void)out;
    return false;
}
bool gpu_ink2_experts_ok(const gpu_ink2 *h) { (void)h; return false; }
bool gpu_ink2_reserve_experts(gpu_ink2 *h, int T, int H, int F, int E, int U) {
    (void)h; (void)T; (void)H; (void)F; (void)E; (void)U;
    return false;
}
void gpu_ink2_test_experts_ref(gpu_ink2 *h, int on) { (void)h; (void)on; }
void gpu_ink2_test_mv_ref(gpu_ink2 *h, int on) { (void)h; (void)on; }
long gpu_ink2_test_stats(gpu_ink2 *h, size_t caps[5]) { (void)h; (void)caps; return -1; }
int gpu_ink2_test_devform(gpu_ink2 *h, long calls[3]) { (void)h; (void)calls; return -1; }
void gpu_ink2_test_bounded(gpu_ink2 *h, int on) { (void)h; (void)on; }
long gpu_ink2_test_body_readbacks(gpu_ink2 *h) { (void)h; return -1; }
bool gpu_ink2_test_poison_body(gpu_ink2 *h) { (void)h; return false; }
bool gpu_ink2_msg_steps(gpu_ink2 *h, int n_roles, int T, int H, int r, float eps, const gpu_ink2_msg_role *roles,
                        const float *const *xs, const float *const *ms, size_t ms_stride, float *const *outs) {
    (void)h; (void)n_roles; (void)T; (void)H; (void)r; (void)eps; (void)roles; (void)xs; (void)ms; (void)ms_stride; (void)outs;
    return false;
}
bool gpu_ink2_msg_ok(const gpu_ink2 *h) { (void)h; return false; }
bool gpu_ink2_test_ptanh(gpu_ink2 *h, const float *x, float *y, int n) { (void)h; (void)x; (void)y; (void)n; return false; }
bool gpu_ink2_test_swiglu(gpu_ink2 *h, float *act, int F, int cols, float gate_cap, float up_cap, int bounded) {
    (void)h; (void)act; (void)F; (void)cols; (void)gate_cap; (void)up_cap; (void)bounded; return false;
}
bool gpu_ink2_route_experts(gpu_ink2 *h, int ir, const float *br, float scale, int K, int i13, int i2, int type13,
                            int type2, size_t rb13, size_t rb2, int H, int F, int E, int T, const float *x,
                            const float *s13, const float *s2, float gate_cap, float up_cap, float *out,
                            unsigned char *chosen_out, float *margin_out) {
    (void)h; (void)ir; (void)br; (void)scale; (void)K; (void)i13; (void)i2; (void)type13; (void)type2; (void)rb13;
    (void)rb2; (void)H; (void)F; (void)E; (void)T; (void)x; (void)s13; (void)s2; (void)gate_cap; (void)up_cap;
    (void)out; (void)chosen_out; (void)margin_out;
    return false;
}
bool gpu_ink2_route_ok(const gpu_ink2 *h) { (void)h; return false; }
bool gpu_ink2_test_route(gpu_ink2 *h, int ir, const float *br, float scale, int K, int E, int H, int T,
                         const float *x, float *sc, unsigned char *chosen, float *wt) {
    (void)h; (void)ir; (void)br; (void)scale; (void)K; (void)E; (void)H; (void)T; (void)x; (void)sc; (void)chosen; (void)wt;
    return false;
}
bool gpu_ink2_test_pexpf(gpu_ink2 *h, const float *x, float *y, int n) { (void)h; (void)x; (void)y; (void)n; return false; }
// R4.48.47.4: no Inkling device handle on Metal; these answer for the CUDA route's
// R4.48.71: a tensor's buffer starts page-aligned, so its rows' alignment is their offset's (TEST-ONLY offsets only)
bool gpu_ink2_even(const gpu_ink2 *h, int i) {
    return h && i >= 0 && i < h->n && h->t[i].rows && h->t[i].off % 2 == 0;   // a released tensor (nil) is not
}
bool gpu_ink2_nvfp4_words_ok(const gpu_ink2 *h, int i) {
    return h && i >= 0 && i < h->n && h->t[i].rows && h->t[i].off % 4 == 0;   // no byte kernel on Metal: 4-aligned only
}
// device tensor i's memory released at load (its index stays, holding nothing), as on CUDA
void gpu_ink2_release_view(gpu_ink2 *h, int i) {
    if (!h || i < 0 || i >= h->n || !h->t[i].rows) return;
    [h->t[i].rows release];
    [h->t[i].scale release];
    h->t[i].rows = h->t[i].scale = nil;
    h->t[i].bytes = 0;
}
void gpu_ink2_test_put_offset(gpu_ink2 *h, int off) { if (h) h->test_put_off = off; }
// R4.48.71: test hooks gpu.h declares that had no Metal definition (the suite never linked on Metal before): each
// answers "not run here" as gpu_none.c does, and the suite's checks that need them SKIP
bool gpu_ink2_test_seg_misaligned(gpu_ink2 *h, const void *w, int n_in, int n_out, int E, const float *esc,
                                  const int *cnt, const float *x, int off, float *y_route, float *y_shipped) {
    (void)h; (void)w; (void)n_in; (void)n_out; (void)E; (void)esc; (void)cnt; (void)x; (void)off; (void)y_route;
    (void)y_shipped;
    return false;
}
bool gpu_ink2_test_scaled_clip(gpu_ink2 *h, float *y, const float *scale, int T, int n, int d, int rs,
                               float thr, int full, float alpha, float floor_, const int *pos) {
    (void)h; (void)y; (void)scale; (void)T; (void)n; (void)d; (void)rs; (void)thr; (void)full; (void)alpha;
    (void)floor_; (void)pos;
    return false;
}
bool gpu_ink2_test_seg_vs_shipped(gpu_ink2 *h, const void *w, int n_in, int n_out, int E, const float *esc,
                                  const int *cnt, const float *x, float *y_route, float *y_shipped) {
    (void)h; (void)w; (void)n_in; (void)n_out; (void)E; (void)esc; (void)cnt; (void)x; (void)y_route; (void)y_shipped;
    return false;
}
long gpu_ink2_test_attn_pcores(gpu_ink2 *h) { (void)h; return -1; }
long gpu_ink2_test_dense_rb(gpu_ink2 *h, int on) { (void)h; (void)on; return -1; }
bool gpu_ink2_test_tiles(const gpu_ink2 *h, int type, bool scaled) { (void)h; (void)type; (void)scaled; return false; }
// R4.48.53.1: no Inkling device handle on Metal; the CUDA route's TEST-ONLY allocation refusal has nothing to arm
void gpu_ink2_test_refuse_alloc(int mode) { (void)mode; }
bool gpu_ink2_test_segt(gpu_ink2 *h, int type, const void *w, int n_in, int n_out, int E, const float *esc,
                        const int *cnt, const float *x, float *y_tile, float *y_ref, long *tile_cols) {
    (void)h; (void)type; (void)w; (void)n_in; (void)n_out; (void)E; (void)esc; (void)cnt; (void)x; (void)y_tile;
    (void)y_ref; (void)tile_cols;
    return false;
}
bool gpu_ink2_test_rms_rows(gpu_ink2 *h, const float *x, const float *wt, float *y, int n_rows, int H, float eps) {
    (void)h; (void)x; (void)wt; (void)y; (void)n_rows; (void)H; (void)eps; return false;
}
bool gpu_ink2_test_depth_attn(gpu_ink2 *h, const float *q, int nq, const float *states, int n_kv, int H, int T,
                              float scale, float *out, int ois, int ots) {
    (void)h; (void)q; (void)nq; (void)states; (void)n_kv; (void)H; (void)T; (void)scale; (void)out; (void)ois; (void)ots;
    return false;
}
bool gpu_ink2_test_depth_attn_ix(gpu_ink2 *h, const float *q, int nq, const float *states, int n_pool, const int *ix,
                                 int n_kv, int H, float scale, float *out) {
    (void)h; (void)q; (void)nq; (void)states; (void)n_pool; (void)ix; (void)n_kv; (void)H; (void)scale; (void)out;
    return false;
}
bool gpu_ink2_test_short_conv(gpu_ink2 *h, const float *cw, int C, int K, int T, const float *lin, float *out,
                              int p0, float *hist, float div) {
    (void)h; (void)cw; (void)C; (void)K; (void)T; (void)lin; (void)out; (void)p0; (void)hist; (void)div; return false;
}
bool gpu_ink2_test_add_softcap(gpu_ink2 *h, const float *a, const float *b, float *sum, float *v, int n, float cap) {
    (void)h; (void)a; (void)b; (void)sum; (void)v; (void)n; (void)cap; return false;
}
void gpu_ink2_release_experts(gpu_ink2 *h) { (void)h; }
typedef struct {
    id<MTLBuffer> stores[2];
    size_t off, rb;
    int rows, width;
} ink2_metal_ring;

struct gpu_ink2_kv {
    gpu_ink2 *owner;
    size_t bytes;
    int apps;
    bool q8;
    ink2_metal_ring ring[];
};

static size_t ink2_metal_ring_align(size_t bytes) {
    return (bytes + GPU_INK2_RING_ALIGN - 1) / GPU_INK2_RING_ALIGN * GPU_INK2_RING_ALIGN;
}

gpu_ink2_kv *gpu_ink2_kv_new(gpu_ink2 *h, int n_app, const int *rows, const int *C, int hist_rows, int kind,
                             const unsigned char *pack) {
    @autoreleasepool {
    if (!gpu_ink2_attn_ok(h) || n_app <= 0 || !rows || !C || hist_rows || (kind != 0 && kind != 1))
        return NULL;
    gpu_ink2_kv *kv = calloc(1, sizeof(*kv) + (size_t)n_app * sizeof(kv->ring[0]));
    if (!kv) return NULL;
    kv->apps = n_app;
    kv->owner = h;
    kv->q8 = kind == 1;
    size_t packed_bytes = 0;
    for (int a = 0; a < n_app; a++) {
        if (C[a] <= 0 || rows[a] <= 0 || (kv->q8 && C[a] % 32)) {
            gpu_ink2_kv_free(kv);
            return NULL;
        }
        ink2_metal_ring *r = &kv->ring[a];
        r->rows = rows[a];
        r->width = C[a];
        r->rb = kv->q8 ? ggml_row_size(T_Q8_0, C[a]) : sizeof(float) * (size_t)C[a];
        if (pack && pack[a]) {
            r->off = ink2_metal_ring_align(packed_bytes);
            packed_bytes = r->off + (size_t)r->rows * r->rb;
        } else {
            kv->bytes += 2 * (size_t)r->rows * r->rb;
        }
    }
    kv->bytes += 2 * packed_bytes;
    bool ok = true;
    for (int side = 0; ok && side < 2; side++) {
        id<MTLBuffer> packed = packed_bytes ? [h->dev newBufferWithLength:packed_bytes
                                                   options:MTLResourceStorageModeShared] : nil;
        ok = !packed_bytes || packed != nil;
        for (int a = 0; ok && a < n_app; a++) {
            ink2_metal_ring *r = &kv->ring[a];
            r->stores[side] = pack && pack[a] ? [packed retain] :
                [h->dev newBufferWithLength:(size_t)r->rows * r->rb options:MTLResourceStorageModeShared];
            ok = r->stores[side] != nil;
        }
        [packed release];
    }
    if (!ok) { gpu_ink2_kv_free(kv); return NULL; }
    return kv;
    }
}
bool gpu_ink2_block_ok(const gpu_ink2 *h) { (void)h; return false; }
bool gpu_ink2_attn_block(gpu_ink2 *h, gpu_ink2_kv *kv, int app, const gpu_ink2_block *b, int T, const int *pos,
                         const float *xq, const float *xk, const float *xv, float *out) {
    (void)h; (void)kv; (void)app; (void)b; (void)T; (void)pos; (void)xq; (void)xk; (void)xv; (void)out;
    return false;
}
size_t gpu_ink2_kv_bytes(const gpu_ink2_kv *kv) { return kv ? kv->bytes : 0; }
void gpu_ink2_kv_free(gpu_ink2_kv *kv) {
    @autoreleasepool {
    if (!kv) return;
    for (int a = 0; a < kv->apps; a++)
        for (int side = 0; side < 2; side++) [kv->ring[a].stores[side] release];
    free(kv);
    }
}

static int ink2_journal_rows(const ink2_metal_ring *r, int n) {
    return n == 0 || n > r->rows ? r->rows : n;
}
size_t gpu_ink2_kv_journal_bytes(const gpu_ink2_kv *kv, int n) {
    if (!kv || n < 0) return 0;
    size_t bytes = 0;
    for (int a = 0; a < kv->apps; a++)
        bytes += 2 * (size_t)ink2_journal_rows(&kv->ring[a], n) * kv->ring[a].rb;
    return bytes;
}
bool gpu_ink2_kv_journal(gpu_ink2_kv *kv, int pos, int n, void *buf, bool restore) {
    if (!kv || !buf || pos < 0 || n < 0) return false;
    unsigned char *dst = buf;
    pthread_mutex_lock(&kv->owner->lock);
    for (int a = 0; a < kv->apps; a++) {
        const ink2_metal_ring *r = &kv->ring[a];
        const int first = n == 0 ? 0 : pos % r->rows;
        int count = ink2_journal_rows(r, n);
        for (int side = 0; side < 2; side++) {
            unsigned char *base = (unsigned char *)r->stores[side].contents + r->off;
            for (int j = 0; j < count; j++) {
                unsigned char *row = base + (size_t)((first + j) % r->rows) * r->rb;
                if (restore) memcpy(row, dst, r->rb);
                else memcpy(dst, row, r->rb);
                dst += r->rb;
            }
        }
    }
    pthread_mutex_unlock(&kv->owner->lock);
    return true;
}

bool gpu_ink2_kv_post_init(gpu_ink2_kv *kv, int H, int hist_rows) { (void)kv; (void)H; (void)hist_rows; return false; }
bool gpu_ink2_kv_post_sync(gpu_ink2_kv *kv, float *host, int up) { (void)kv; (void)host; (void)up; return false; }
size_t gpu_ink2_kv_post_bytes(const gpu_ink2_kv *kv) { (void)kv; return 0; }
bool gpu_ink2_step_set(gpu_ink2 *h, const gpu_ink2_step_plan *plan) { (void)h; (void)plan; return false; }
bool gpu_ink2_step_ready(const gpu_ink2 *h) { (void)h; return false; }
int gpu_ink2_step_sizes(int n_app, int H, int V, size_t out[16]) { (void)n_app; (void)H; (void)V; (void)out; return 0; }
bool gpu_ink2_prompt_ok(const gpu_ink2 *h) { (void)h; return false; }
bool gpu_ink2_prompt_set(gpu_ink2 *h, const gpu_ink2_step_plan *plan, int Tp) { (void)h; (void)plan; (void)Tp; return false; }
bool gpu_ink2_prompt(gpu_ink2 *h, gpu_ink2_kv *kv, int p0, int T, const float *emb_rows, float *logits, int last_only) {
    (void)h; (void)kv; (void)p0; (void)T; (void)emb_rows; (void)logits; (void)last_only;
    return false;
}
int gpu_ink2_test_prompt_allocs(gpu_ink2 *h, size_t out[4]) { (void)h; (void)out; return -1; }
void gpu_ink2_test_prompt_stats(gpu_ink2 *h, long out[3]) { (void)h; (void)out; }
long gpu_ink2_test_attn_tiles(gpu_ink2 *h) { (void)h; return -1; }
long gpu_ink2_test_attn_dcores(gpu_ink2 *h) { (void)h; return -1; }
long gpu_ink2_test_attn_dcws(gpu_ink2 *h) { (void)h; return -1; }
long gpu_ink2_test_dense_rbs(gpu_ink2 *h) { (void)h; return -1; }
long gpu_ink2_test_dense_groups(gpu_ink2 *h) { (void)h; return -1; }
void gpu_ink2_test_upload_merges(gpu_ink2 *h, long out[3]) { (void)h; for (int k = 0; out && k < 3; k++) out[k] = -1; }
int gpu_ink2_prompt_sizes(const gpu_ink2 *h, const gpu_ink2_step_app *app, int n_app, int loop_start, int H, int V,
                          int Tp, size_t out[4]) {
    (void)h; (void)app; (void)n_app; (void)loop_start; (void)H; (void)V; (void)Tp; (void)out;
    return 0;
}
int gpu_ink2_test_step_allocs(gpu_ink2 *h, size_t out[16]) { (void)h; (void)out; return -1; }
size_t gpu_ink2_test_tensor_bytes(gpu_ink2 *h, int i) { (void)h; (void)i; return 0; }
bool gpu_ink2_step(gpu_ink2 *h, gpu_ink2_kv *kv, int p0, const float *emb_row, float *logits) {
    (void)h; (void)kv; (void)p0; (void)emb_row; (void)logits; return false;
}
void gpu_ink2_test_step_stats(gpu_ink2 *h, long out[3]) { (void)h; if (out) out[0] = out[1] = out[2] = -1; }
bool gpu_ink2_attn_ok(const gpu_ink2 *h) {
    return h && h->attn_logits && h->attn_values &&
           h->attn_values.threadExecutionWidth == 32 &&
           h->attn_values.maxTotalThreadsPerThreadgroup >= 128;
}
bool gpu_ink2_kvq8_ok(const gpu_ink2 *h) { return gpu_ink2_attn_ok(h); }
int gpu_ink2_reserved_caps(gpu_ink2 *h, size_t *caps, int max) {
    if (!h || max <= 0) return 0;
    const size_t lengths[] = { h->x.length, h->y.length, h->attn_relative.length,
                               h->attn_sink.length, h->attn_scores.length };
    int n = (int)(sizeof lengths / sizeof *lengths);
    if (max < n) n = max;
    memcpy(caps, lengths, (size_t)n * sizeof *caps);
    return n;
}
unsigned long gpu_ink2_test_grow_count(void) { return 0; }
bool gpu_ink2_reserve_msg(gpu_ink2 *h, int T, int H, int r) { (void)h; (void)T; (void)H; (void)r; return false; }
bool gpu_ink2_test_kv_store_q8(gpu_ink2 *h, const float *x, int T, int C, int R, int s0, unsigned char *ring_out) {
    (void)h; (void)x; (void)T; (void)C; (void)R; (void)s0; (void)ring_out; return false;
}
bool gpu_ink2_reserve_block(gpu_ink2 *h, int T, int H, int C, int R, int nhdr, int Q) {
    (void)h; (void)T; (void)H; (void)C; (void)R; (void)nhdr; (void)Q;
    return false;
}
size_t gpu_ink2_block_bytes(gpu_ink2 *h) { (void)h; return 0; }
bool gpu_ink2_reserve_attn(gpu_ink2 *h, int T, int Q, int nh, int ext, int nk_max) {
    @autoreleasepool {
    if (!gpu_ink2_attn_ok(h) || T <= 0 || Q <= 0 || nh <= 0 || ext <= 0 || nk_max <= 0) return false;
    const size_t states = sizeof(float) * (size_t)T * Q;
    const size_t heads = sizeof(float) * (size_t)T * nh;
    const size_t query_scores = sizeof(float) * (size_t)nh * nk_max;
    const size_t budget = (size_t)16 << 20;
    size_t cols = budget / query_scores;
    if (cols == 0) cols = 1;
    if (cols > (size_t)T) cols = (size_t)T;
    return metal_product_reserve(h, states, states) &&
           metal_ink2_attn_buffer(h, &h->attn_relative, heads * (size_t)ext) &&
           metal_ink2_attn_buffer(h, &h->attn_sink, heads) &&
           metal_ink2_attn_buffer(h, &h->attn_scores, query_scores * cols);
    }
}
typedef struct {
    uint32_t dim, heads, kv_heads, map_stride;
    int k_kind, v_kind;
    uint64_t k_offset, v_offset, k_stride, v_stride;
    float scale;
} qwen4_metal_attn_args;

static int qwen4_metal_attn_error(int layer, const char *stage) {
    fprintf(stderr, "error: Qwen4 Metal attention failed at %s in layer %d\n", stage, layer);
    return -1;
}

int gpu_qwen4_metal_attn(model_t *m, int layer, int pos, int n, int out_stride, float scale) {
    @autoreleasepool {
    gpu_ink2 *h = m->metal_products;
    const layer_t *ly = &m->layers[layer];
    if (!h || !h->qwen_k || ly->attn_sinks || n <= 0 ||
        model_kv_is_ring(m, layer))
        return 0;
    const int dim = model_head_dim(m, layer), kv_heads = model_n_head_kv(m, layer);
    const int heads = m->n_head, width = heads * dim;
    if (dim <= 0 || kv_heads <= 0 || heads % kv_heads || out_stride < width) return 0;
    const int window = model_is_swa(m, layer) ? m->swa_window : 0;
    const bool indexed = ly->idx_wq && m->qsa_kraw;
    const int ratio = indexed ? m->qsa_ratio : 1;
    int max_keys = 0;
    for (int b = 0; b < n; b++) {
        int keys = pos + b + 1;
        if (indexed && m->qsa_masked[b]) keys = m->qsa_budget + ratio - 1;
        if (window && keys > window) keys = window;
        if (keys > max_keys) max_keys = keys;
    }
    if (!max_keys) return 0;
    const int stride = max_keys + 1;
    const size_t map_bytes = sizeof(uint32_t) * (size_t)stride;
    const size_t score_bytes = sizeof(float) * (size_t)heads * max_keys;
    const size_t row_bytes = sizeof(float) * (size_t)width;
    size_t cols = QWEN4_METAL_SCORE_TILE_BYTES / score_bytes;
    if (cols == 0) cols = 1;
    if (cols > (size_t)n) cols = (size_t)n;
    const qwen4_metal_attn_args args = { dim, heads, kv_heads, stride, model_kv_kind_k(m), model_kv_kind_v(m),
        model_k_byte_off(m, layer), model_v_byte_off(m, layer), model_k_row_bytes(m, layer),
        model_v_row_bytes(m, layer), scale };
    const char *fault = getenv("RUNNER_TEST_METAL_QWEN4_ATTN_FAILURE");
    if (!fault) fault = "";
    if (!strcmp(fault, "workspace") ||
        h->x.length < row_bytes * cols || h->y.length < row_bytes * cols ||
        h->attn_scores.length < score_bytes * cols || h->qwen_rows.length < map_bytes * cols)
        return qwen4_metal_attn_error(layer, "workspace");
    for (int b0 = 0; b0 < n;) {
        const int rows = (size_t)(n - b0) < cols ? n - b0 : (int)cols;
        memcpy(h->x.contents, m->q + (size_t)b0 * width, (size_t)rows * row_bytes);
        for (int t = 0; t < rows; t++) {
            const int b = b0 + t, at = pos + b + 1;
            const int full = at / ratio * ratio;
            const uint8_t *keep = indexed && m->qsa_masked[b] ?
                m->qsa_keep + (size_t)b * m->qsa_groups : NULL;
            uint32_t *map = (uint32_t *)h->qwen_rows.contents + (size_t)t * stride;
            int first = window && at > window ? at - window : 0, count = 0;
            for (int p = first; p < at; p++) {
                if (keep && p < full && !keep[p / ratio]) continue;
                if (count == max_keys) return qwen4_metal_attn_error(layer, "row map");
                map[++count] = (uint32_t)p;
            }
            if (!count) return qwen4_metal_attn_error(layer, "row map");
            map[0] = (uint32_t)count;
        }
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = !strcmp(fault, "encoder") ? nil : [cb computeCommandEncoder];
        if (!ce) return qwen4_metal_attn_error(layer, "encoder");
        [ce setComputePipelineState:h->qwen_attn];
        [ce setBuffer:h->x offset:0 atIndex:0];
        [ce setBuffer:h->qwen_k offset:0 atIndex:1];
        [ce setBuffer:h->qwen_v offset:0 atIndex:2];
        [ce setBuffer:h->qwen_rows offset:0 atIndex:3];
        [ce setBuffer:h->attn_scores offset:0 atIndex:4];
        [ce setBuffer:h->y offset:0 atIndex:5];
        [ce setBytes:&args length:sizeof args atIndex:6];
        [ce dispatchThreadgroups:MTLSizeMake(heads, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || !strcmp(fault, "command"))
            return qwen4_metal_attn_error(layer, "command");
        const float *result = h->y.contents;
        for (int b = 0; b < rows; b++)
            memcpy(m->xb2 + (size_t)(b0 + b) * out_stride, result + (size_t)b * width, row_bytes);
        metal_qwen_attn_dispatches++;
        b0 += rows;
    }
    return 1;
    }
}
// The exact attention: gpu_qwen4_metal_attn's rows, tiles, row maps and workspace (so --info fit's figure is this
// route's too), with the scores computed in the CPU's order (k_qwen4_attn_scores_cpu), each row's softmax by the
// host's callback in place on the tile (the CPU's own attn_softmax, model.c), and the values in the CPU's order
// (k_qwen4_attn_values_cpu). 1 computed, 0 declined before any work for gpu_qwen4_metal_attn's reasons (the host then
// computes the layer and counts it), -1 a failure, which fails the step: nothing is computed another way. A K/V kind
// with no CPU-order twin here (q8_0, fp4) is -1 too.
static _Atomic unsigned long metal_qwen_attn_exact_tiles;
unsigned long gpu_metal_qwen4_attn_exact_tiles(void) { return metal_qwen_attn_exact_tiles; }
int gpu_qwen4_metal_attn_exact(model_t *m, int layer, int pos, int n, int out_stride, float scale,
                               void (*softmax_row)(void *ctx, int b, const uint32_t *map, float *probs, int keys),
                               void *ctx) {
    @autoreleasepool {
    gpu_ink2 *h = m->metal_products;
    const layer_t *ly = &m->layers[layer];
    if (!h || !h->qwen_k || ly->attn_sinks || n <= 0 || model_kv_is_ring(m, layer))
        return 0;
    const int dim = model_head_dim(m, layer), kv_heads = model_n_head_kv(m, layer);
    const int heads = m->n_head, width = heads * dim;
    if (dim <= 0 || kv_heads <= 0 || heads % kv_heads || out_stride < width) return 0;
    const int kk = model_kv_kind_k(m), vk = model_kv_kind_v(m);
    if (!h->qa_scores || !h->qa_values) return qwen4_metal_attn_error(layer, "exact kernels");
    if ((kk != 0 && kk != 3) || (vk != 0 && vk != 3))
        return qwen4_metal_attn_error(layer, "exact K/V kind (f16 or f32 only)");
    const int window = model_is_swa(m, layer) ? m->swa_window : 0;
    const bool indexed = ly->idx_wq && m->qsa_kraw;
    const int ratio = indexed ? m->qsa_ratio : 1;
    int max_keys = 0;
    for (int b = 0; b < n; b++) {
        int keys = pos + b + 1;
        if (indexed && m->qsa_masked[b]) keys = m->qsa_budget + ratio - 1;
        if (window && keys > window) keys = window;
        if (keys > max_keys) max_keys = keys;
    }
    if (!max_keys) return 0;
    const int stride = max_keys + 1;
    const size_t map_bytes = sizeof(uint32_t) * (size_t)stride;
    const size_t score_bytes = sizeof(float) * (size_t)heads * max_keys;
    const size_t row_bytes = sizeof(float) * (size_t)width;
    size_t cols = QWEN4_METAL_SCORE_TILE_BYTES / score_bytes;
    if (cols == 0) cols = 1;
    if (cols > (size_t)n) cols = (size_t)n;
    const qwen4_metal_attn_args args = { dim, heads, kv_heads, stride, kk, vk, model_k_byte_off(m, layer),
        model_v_byte_off(m, layer), model_k_row_bytes(m, layer), model_v_row_bytes(m, layer), scale };
    const char *fault = getenv("RUNNER_TEST_METAL_QWEN4_ATTN_FAILURE");
    if (!fault) fault = "";
    if (!strcmp(fault, "workspace") ||
        h->x.length < row_bytes * cols || h->y.length < row_bytes * cols ||
        h->attn_scores.length < score_bytes * cols || h->qwen_rows.length < map_bytes * cols)
        return qwen4_metal_attn_error(layer, "workspace");
    for (int b0 = 0; b0 < n;) {
        const int rows = (size_t)(n - b0) < cols ? n - b0 : (int)cols;
        memcpy(h->x.contents, m->q + (size_t)b0 * width, (size_t)rows * row_bytes);
        for (int t = 0; t < rows; t++) {
            const int b = b0 + t, at = pos + b + 1;
            const int full = at / ratio * ratio;
            const uint8_t *keep = indexed && m->qsa_masked[b] ?
                m->qsa_keep + (size_t)b * m->qsa_groups : NULL;
            uint32_t *map = (uint32_t *)h->qwen_rows.contents + (size_t)t * stride;
            int first = window && at > window ? at - window : 0, count = 0;
            for (int p = first; p < at; p++) {
                if (keep && p < full && !keep[p / ratio]) continue;
                if (count == max_keys) return qwen4_metal_attn_error(layer, "row map");
                map[++count] = (uint32_t)p;
            }
            if (!count) return qwen4_metal_attn_error(layer, "row map");
            map[0] = (uint32_t)count;
        }
        for (int stage = 0; stage < 2; stage++) {
            id<MTLCommandBuffer> cb = [h->q commandBuffer];
            id<MTLComputeCommandEncoder> ce = !strcmp(fault, "encoder") ? nil : [cb computeCommandEncoder];
            if (!ce) return qwen4_metal_attn_error(layer, "encoder");
            [ce setComputePipelineState:stage ? h->qa_values : h->qa_scores];
            [ce setBuffer:stage ? h->attn_scores : h->x offset:0 atIndex:0];
            [ce setBuffer:stage ? h->qwen_v : h->qwen_k offset:0 atIndex:1];
            [ce setBuffer:h->qwen_rows offset:0 atIndex:2];
            [ce setBuffer:stage ? h->y : h->attn_scores offset:0 atIndex:3];
            [ce setBytes:&args length:sizeof args atIndex:4];
            [ce dispatchThreads:MTLSizeMake(stage ? (NSUInteger)dim : (NSUInteger)max_keys, (NSUInteger)heads,
                                            (NSUInteger)rows)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted || !strcmp(fault, "command"))
                return qwen4_metal_attn_error(layer, "command");
            // TEST-ONLY RUNNER_TEST_METAL_QWEN4_ATTN_FAILURE=exact: this path alone fails, after its scores, so a
            // caller that fell back to the device-only kernel would be seen to succeed
            if (!stage && !strcmp(fault, "exact")) return qwen4_metal_attn_error(layer, "exact");
            if (!stage)   // each row's softmax on the host, in place on the tile's scores
                for (int t = 0; t < rows; t++)
                    softmax_row(ctx, b0 + t, (const uint32_t *)h->qwen_rows.contents + (size_t)t * stride,
                                (float *)h->attn_scores.contents + (size_t)t * heads * max_keys, max_keys);
        }
        const float *result = h->y.contents;
        for (int b = 0; b < rows; b++)
            memcpy(m->xb2 + (size_t)(b0 + b) * out_stride, result + (size_t)b * width, row_bytes);
        metal_qwen_attn_dispatches++;   // device attention work, in either mode
        metal_qwen_attn_exact_tiles++;
        b0 += rows;
    }
    return 1;
    }
}
const char *gpu_ink2_prompt_core_why(gpu_ink2 *h) { (void)h; return "Metal uses the stored-logit attention kernels"; }
void gpu_ink2_test_attn_ref(gpu_ink2 *h, int on) { (void)h; (void)on; }
void gpu_ink2_test_attn_wide_dcore(gpu_ink2 *h, int on) { (void)h; (void)on; }
void gpu_ink2_test_upload_merge(gpu_ink2 *h, int on) { (void)h; (void)on; }
typedef struct {
    uint32_t pos, heads, kv_heads, dim;
    uint32_t capacity, row_bytes, window, extent, keys, q8;
    float scale;
} ink2_metal_attn_args;

bool gpu_ink2_attn(gpu_ink2 *h, gpu_ink2_kv *kv, int app, int T, const int *pos, const float *q, const float *k,
                   const float *v, const float *rl, const float *sk, float *att, int nh, int nkv, int hd, int window,
                   int global, int ext, float scale) {
    @autoreleasepool {
    if (!gpu_ink2_attn_ok(h) || !kv || kv->owner != h || app < 0 || app >= kv->apps ||
        !pos || !q || !k || !v || !rl || !sk || !att || T <= 0 || nh <= 0 || nkv <= 0 || nh % nkv ||
        hd <= 0 || hd > 256 || ext <= 0 || (!global && window <= 0) || pos[0] < 0 || pos[0] > INT_MAX - T)
        return false;
    const ink2_metal_ring *r = &kv->ring[app];
    if (r->width != nkv * hd) return false;
    for (int t = 0; t < T; t++)
        if (pos[t] != pos[0] + t) return false;
    const int first = !global && pos[0] >= window ? pos[0] - window + 1 : 0;
    const int nk = pos[0] + T - first;
    if (nk > r->rows) return false;

    const int Q = nh * hd, last = pos[0] + T;
    const int max_keys = !global && window < last ? window : last;
    const size_t qrow = sizeof(float) * (size_t)Q, relrow = sizeof(float) * (size_t)nh * ext;
    const size_t skrow = sizeof(float) * (size_t)nh;
    pthread_mutex_lock(&h->lock);
    bool ok = gpu_ink2_reserve_attn(h, T, Q, nh, ext, max_keys);
    for (int side = 0; ok && side < 2; side++) {
        unsigned char *dst = (unsigned char *)r->stores[side].contents + r->off;
        const float *src = side ? v : k;
        for (int t = 0; t < T; t++) {
            unsigned char *row = dst + (size_t)(pos[t] % r->rows) * r->rb;
            const float *input = src + (size_t)t * r->width;
            if (kv->q8) q8_quant_row(input, row, r->width);
            else memcpy(row, input, r->rb);
        }
    }
    if (ok) {
        memcpy(h->x.contents, q, (size_t)T * qrow);
        memcpy(h->attn_relative.contents, rl, (size_t)T * relrow);
        memcpy(h->attn_sink.contents, sk, (size_t)T * skrow);
    }
    const size_t cols = ok ? h->attn_scores.length / (sizeof(float) * (size_t)nh * max_keys) : 0;
    id<MTLCommandBuffer> cb = ok ? [h->q commandBuffer] : nil;
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    ok = ce != nil;
    for (int t = 0; ok && t < T;) {
        const int n = (size_t)(T - t) < cols ? T - t : (int)cols;
        const int keys = !global && window < pos[t] + n ? window : pos[t] + n;
        const ink2_metal_attn_args args = { pos[t], nh, nkv, hd, r->rows, (uint32_t)r->rb,
                                           global ? 0 : (uint32_t)window, ext, keys, kv->q8, scale };
        [ce setComputePipelineState:h->attn_logits];
        [ce setBuffer:h->x offset:(size_t)t * qrow atIndex:0];
        [ce setBuffer:r->stores[0] offset:r->off atIndex:1];
        [ce setBuffer:h->attn_relative offset:(size_t)t * relrow atIndex:2];
        [ce setBuffer:h->attn_scores offset:0 atIndex:3];
        [ce setBytes:&args length:sizeof args atIndex:4];
        [ce dispatchThreads:MTLSizeMake(keys, nh, n) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [ce setComputePipelineState:h->attn_values];
        [ce setBuffer:r->stores[1] offset:r->off atIndex:0];
        [ce setBuffer:h->attn_sink offset:(size_t)t * skrow atIndex:1];
        [ce setBuffer:h->attn_scores offset:0 atIndex:2];
        [ce setBuffer:h->y offset:(size_t)t * qrow atIndex:3];
        [ce dispatchThreadgroups:MTLSizeMake(nh, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        t += n;
        if (t < T) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    if (ok) {
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted;
        if (ok) memcpy(att, h->y.contents, (size_t)T * qrow);
    }
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

// NemoChonk's device interface (gpu.h gpu_nc_*) on the Apple GPU: kernels_nc.metal's kernels, each its CUDA twin's
// arithmetic to the bit, behind the same driver-style calls cuda.c serves, so nemochonk_model.c runs one engine on
// either device. gpu_nc_open requires every kernel the engine launches (as CUDA's requires its functions), so a load
// either takes the whole device path or none of it, and says which. Memory: every gpu_nc_alloc is one shared buffer, retained until
// gpu_nc_free_ptr, named by a handle in a private address range; a kernel argument or a copy resolves its handle to
// the buffer that holds it with the offset and length checked, and is bound as that buffer at that offset, so no raw
// device address is ever formed. Launches queue in one serial compute encoder; any copy, memset, free or sync first
// commits and waits for the queued work (both streams share that order, which is stricter than CUDA's).
typedef struct { uint64_t base; size_t len; id<MTLBuffer> buf; } nc_mbuf;
struct gpu_nc {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> ps[GPU_NC_K_COUNT];
    id<MTLComputePipelineState> ps_lora_t, ps_lora_y;   // an adapter's delta (gpu_nc_lora_apply)
    id<MTLBuffer> zero;                      // bound for a NULL nullable pointer argument
    id<MTLBuffer> err;                       // a kernel's report of data outside its range (read at each drain)
    bool runtime_counted;                    // zero and err are in g_nc_live_bytes
    nc_mbuf *bufs;
    int n_bufs, cap_bufs;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
    struct { uint64_t lo, hi; } *dirty;      // the spans queued kernels write, since the last drain
    int n_dirty, cap_dirty;
    bool dirty_all;                          // more spans than recorded: any host read drains first
    bool failed;
    pthread_mutex_t mu;
};

// kernel name and arguments per id, in the CUDA kernel's parameter order: p pointer the kernel reads, w pointer it
// writes (or reads and writes), n nullable pointer it reads (a zeroed buffer for NULL), i int, f float, u uint64,
// e (after the CUDA parameters, no argument of its own) the handle's device error word;
// NULL name: no Metal kernel yet
static const struct { const char *name, *args; } NC_MTL_K[GPU_NC_K_COUNT] = {
    [GPU_NC_K_EMBED]          = { "nc_embed_init_streams", "ppiwii" },
    [GPU_NC_K_HC_READ]        = { "nc_hc_read_rmsnorm", "pppwfii" },
    [GPU_NC_K_RMSNORM]        = { "nc_rmsnorm_rows", "ppwfii" },
    [GPU_NC_K_HC_WRITE]       = { "nc_hc_write", "wpppii" },
    [GPU_NC_K_ADD]            = { "nc_add_inplace", "wpi" },
    [GPU_NC_K_CRELU2]         = { "nc_clamped_relu2", "pwi" },
    [GPU_NC_K_MV_Q8]          = { "nc_matvec_q8_0", "ppwiii" },
    [GPU_NC_K_MV_BF16]        = { "nc_matvec_bf16", "ppwiii" },
    [GPU_NC_K_GDP_CONV]       = { "nc_gdp_conv_silu", "ppppwuiiwiiiii" },
    [GPU_NC_K_GDP_PREP]       = { "nc_gdp_prep_qkv_gates", "pppppwwwwwiiii" },
    [GPU_NC_K_GDP_RECUR]      = { "nc_gdp_recur_fused", "pppppppwuiiwfiiiii" },
    [GPU_NC_K_MQA_STORE]      = { NULL, "ppppiii" },
    [GPU_NC_K_MQA_DENSE]      = { NULL, "ppppiiii" },
    [GPU_NC_K_MOE_ROUTE]      = { "nc_moe_route_and_quant", "pnppwwwfiiiie" },
    [GPU_NC_K_QUANT_Q8]       = { "nc_quantize_q8_rows", "pwii" },
    [GPU_NC_K_MXFP4_W1]       = { "nc_mxfp4_hot_w1_act", "pppwiii" },
    [GPU_NC_K_MXFP4_W2]       = { "nc_mxfp4_hot_w2", "pppwiiii" },
    [GPU_NC_K_MOE_COMB]       = { "nc_moe_combine_topk", "ppwiii" },
    [GPU_NC_K_LAYERNORM]      = { "nc_layernorm_rows", "pppwfii" },
    [GPU_NC_K_MQA_STORE_FP8]  = { "nc_mqa_store_fp8", "pppwwwwwiiii" },
    [GPU_NC_K_DSA_PREP_Q]     = { "nc_dsa_prep_q_fp8", "ppwwiii" },
    [GPU_NC_K_DSA_SCORE]      = { "nc_dsa_score_keys", "ppppwiiiii" },
    [GPU_NC_K_DSA_TOPK]       = { "nc_dsa_topk_select", "pwiii" },
    [GPU_NC_K_MQA_SPARSE]     = { "nc_mqa_sparse_attn", "pppppwiiiiie" },
    [GPU_NC_K_MTP_PREP]       = { "nc_mtp_prep_concat", "pppipppppwfii" },
    [GPU_NC_K_MTP_STORE_BF16] = { "nc_mtp_mqa_store_bf16", "pppwwwwiiii" },
    [GPU_NC_K_MTP_ATTN_BF16]  = { "nc_mtp_mqa_attn_bf16", "ppppwiiiiie" },
};

// All contexts share one monotonically increasing handle space. This
// makes a stale handle invalid even after another model loads. Leave a
// gap between allocations to reject small overruns at the next boundary.
static bool nc_reserve_handle(size_t len, uint64_t *base) {
    static _Atomic uint64_t next = 1ull << 40;
    const uint64_t gap = 1ull << 20;
    if (len > UINT64_MAX - 2 * gap) return false;
    const uint64_t step = ((len + gap - 1) & ~(gap - 1)) + gap;
    uint64_t at = atomic_load(&next);
    do {
        if (at > UINT64_MAX - step) return false;
    } while (!atomic_compare_exchange_weak(&next, &at, at + step));
    *base = at;
    return true;
}

// the buffer holding [h, h + len) and the offset of h in it; false for a handle no live buffer holds
static bool nc_resolve(const gpu_nc *g, uint64_t h, size_t len, id<MTLBuffer> *buf, size_t *off) {
    for (int i = 0; i < g->n_bufs; i++) {
        const nc_mbuf *b = &g->bufs[i];
        if (h >= b->base && h - b->base < b->len && len <= b->len - (size_t)(h - b->base)) {
            *buf = b->buf;
            *off = (size_t)(h - b->base);
            return true;
        }
    }
    return false;
}

static bool nc_flush(gpu_nc *g);

// Each kernel's launch contract, checked before anything is encoded: the threadgroup shape it is written for, a grid
// that covers its work, its scalars' domain (sizes non-negative, the widths its shared arrays and register tiles
// hold), and for every pointer argument the bytes the kernel reads or writes from it, computed from the scalars with
// every product and sum overflow-checked. Where that extent depends on data (the token ids an embedding gathers, the
// slots and rows an expert task names), the data is read from its buffer once the queued work has finished (the host
// wrote it there). gpu_nc_launch then resolves each pointer to a live buffer holding that whole extent.
typedef struct { bool bad; char why[160]; } nc_chk;
static uint64_t nc_m(nc_chk *c, uint64_t a, uint64_t b) {
    uint64_t r;
    if (__builtin_mul_overflow(a, b, &r)) { c->bad = true; snprintf(c->why, sizeof c->why, "an extent overflows"); return 0; }
    return r;
}
static uint64_t nc_a(nc_chk *c, uint64_t a, uint64_t b) {
    uint64_t r;
    if (__builtin_add_overflow(a, b, &r)) { c->bad = true; snprintf(c->why, sizeof c->why, "an extent overflows"); return 0; }
    return r;
}
static void nc_fail(nc_chk *c, const char *why) { if (!c->bad) { c->bad = true; snprintf(c->why, sizeof c->why, "%s", why); } }
#define NC_I(k) ((int64_t)*(const int32_t *)args[k])
#define NC_U(k) (*(const uint64_t *)args[k])
#define NC_POS(...) do { const int64_t v_[] = { __VA_ARGS__ }; \
    for (size_t i_ = 0; i_ < sizeof v_ / sizeof *v_; i_++) if (v_[i_] <= 0) nc_fail(&c, "a size argument is zero or negative"); \
} while (0)
#define NC_NONNEG(...) do { const int64_t v_[] = { __VA_ARGS__ }; \
    for (size_t i_ = 0; i_ < sizeof v_ / sizeof *v_; i_++) if (v_[i_] < 0) nc_fail(&c, "a size argument is negative"); \
} while (0)

// the host-written words at handle h (n of them, 4 bytes each); NULL if no live buffer holds them. The queue drains
// first only when a queued kernel writes into that range (the host builders' arrays, the token ids and the expert
// tasks, are written by gpu_nc_htod alone, so reading them costs no wait)
static const int32_t *nc_host_words(gpu_nc *g, uint64_t h, uint64_t n) {
    id<MTLBuffer> b = nil; size_t off = 0;
    if (n > SIZE_MAX / 4 || (h & 3u) != 0 || !nc_resolve(g, h, (size_t)(n * 4u), &b, &off) || (off & 3u) != 0)
        return NULL;
    bool overlap = g->dirty_all;
    for (int i = 0; !overlap && i < g->n_dirty; i++)
        overlap = h < g->dirty[i].hi && g->dirty[i].lo < h + n * 4u;
    if (overlap && !nc_flush(g)) return NULL;
    return (const int32_t *)((const uint8_t *)b.contents + off);
}

static bool nc_launch_contract(gpu_nc *g, int kid, void **args, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                               unsigned by, unsigned bz, unsigned smem, uint64_t need[32], char *why, size_t cap) {
    nc_chk c = { false, "" };
    unsigned wx = 256, wy = 1;   // the threadgroup shape the kernel is written for
    uint64_t cover_x = 1, cover_y = 1, cover_per_x = 1, cover_per_y = 1;   // work the grid must cover, per group
    uint64_t dyn_need = 0;
    bool ydim = false;   // the kernel reads tgp.y (and bounds it); any other takes one row of groups
    const uint64_t F = 4, B16 = 2;
    switch (kid) {
    case GPU_NC_K_EMBED: {   // tokens, emb, emb_type, H_out, D, T
        const int64_t et = NC_I(2), D = NC_I(4), T = NC_I(5);
        NC_POS(D, T);
        if (et != 0 && et != 8 && et != 30) nc_fail(&c, "expected F32, Q8_0 or BF16 embeddings");
        if (et == 8 && D % 32) nc_fail(&c, "a Q8_0 embedding row is not whole blocks");
        if (c.bad) break;
        const uint64_t row = et == 8 ? nc_m(&c, (uint64_t)D / 32, 34) : nc_m(&c, (uint64_t)D, et == 30 ? B16 : F);
        need[0] = nc_m(&c, (uint64_t)T, F);
        need[3] = nc_m(&c, nc_m(&c, (uint64_t)T, 3), nc_m(&c, (uint64_t)D, F));
        int64_t max_tok = -1;
        const int32_t *tok = T > 0 ? nc_host_words(g, NC_U(0), (uint64_t)T) : NULL;
        if (T > 0 && !tok) nc_fail(&c, "the token ids are not in a live buffer");
        for (int64_t t = 0; tok && t < T; t++) {
            if (tok[t] < 0) nc_fail(&c, "a token id is negative");
            if (tok[t] > max_tok) max_tok = tok[t];
        }
        need[1] = max_tok >= 0 ? nc_m(&c, (uint64_t)max_tok + 1, row) : 0;
        cover_x = (uint64_t)D; cover_per_x = 256; cover_y = (uint64_t)T;
        ydim = true;
        break;
    }
    case GPU_NC_K_HC_READ: {   // H, hc_read, norm, x_out, eps, D, T
        const int64_t D = NC_I(5), T = NC_I(6);
        NC_POS(D, T);
        need[0] = nc_m(&c, nc_m(&c, (uint64_t)T, 3), nc_m(&c, (uint64_t)D, F));
        need[1] = 3 * B16;
        need[2] = nc_m(&c, (uint64_t)D, B16);
        need[3] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)D, F));
        cover_x = (uint64_t)T;
        break;
    }
    case GPU_NC_K_RMSNORM: {   // x_in, norm, x_out, eps, C, T
        const int64_t C = NC_I(4), T = NC_I(5);
        NC_POS(C, T);
        need[0] = need[2] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)C, F));
        need[1] = nc_m(&c, (uint64_t)C, B16);
        cover_x = (uint64_t)T;
        break;
    }
    case GPU_NC_K_HC_WRITE: {   // H, delta, mix, write, D, T
        const int64_t D = NC_I(4), T = NC_I(5);
        NC_POS(D, T);
        need[0] = nc_m(&c, nc_m(&c, (uint64_t)T, 3), nc_m(&c, (uint64_t)D, F));
        need[1] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)D, F));
        need[2] = 9 * F;
        need[3] = 3 * B16;
        cover_x = nc_m(&c, (uint64_t)T, (uint64_t)D); cover_per_x = 256;
        break;
    }
    case GPU_NC_K_ADD: case GPU_NC_K_CRELU2: {   // a, b, n
        const int64_t n = NC_I(2);
        NC_POS(n);
        need[0] = need[1] = nc_m(&c, (uint64_t)n, F);
        cover_x = (uint64_t)n; cover_per_x = 256;
        break;
    }
    case GPU_NC_K_MV_Q8: case GPU_NC_K_MV_BF16: {   // W, X, Y, n_in, n_out, T
        const int64_t ni = NC_I(3), no = NC_I(4), T = NC_I(5);
        NC_POS(ni, no, T);
        if (ni % 32) nc_fail(&c, "the input width is not whole 32-blocks");
        need[0] = kid == GPU_NC_K_MV_Q8 ? nc_m(&c, (uint64_t)no, nc_m(&c, (uint64_t)ni / 32, 34))
                                        : nc_m(&c, (uint64_t)no, nc_m(&c, (uint64_t)ni, B16));
        need[1] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)ni, F));
        need[2] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)no, F));
        cover_x = (uint64_t)no; cover_per_x = 32; cover_y = (uint64_t)T; cover_per_y = 8;
        ydim = true;
        break;
    }
    case GPU_NC_K_GDP_CONV: {   // q, k, v, conv_w, ring, stride, slot_in, verify, conv_out, qdim, kdim, vdim, T, reset
        const int64_t slot = NC_I(6), qd = NC_I(9), kd = NC_I(10), vd = NC_I(11), T = NC_I(12);
        const uint64_t stride = NC_U(5);
        NC_NONNEG(slot);
        NC_POS(qd, kd, vd, T);
        if (slot > 4) nc_fail(&c, "the ring slot is outside 0..4");
        if (c.bad) break;
        const uint64_t cd = (uint64_t)qd + (uint64_t)kd + (uint64_t)vd, slot_b = nc_m(&c, nc_m(&c, cd, 3), F);
        int64_t max_slot = slot;
        if (NC_I(7)) for (int64_t t = 0; t < T && t < 5; t++) max_slot = (slot + 1 + t) % 5 > max_slot ? (slot + 1 + t) % 5 : max_slot;
        if (max_slot > 0 && stride < slot_b) nc_fail(&c, "the ring's slot stride is smaller than a slot");   // slots would overlap
        need[0] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)qd, F));
        need[1] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)kd, F));
        need[2] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)vd, F));
        need[3] = nc_m(&c, cd, 4 * B16);
        need[4] = nc_a(&c, nc_m(&c, (uint64_t)max_slot, stride), slot_b);
        need[8] = nc_m(&c, (uint64_t)T, nc_m(&c, cd, F));
        cover_x = cd; cover_per_x = 256;
        break;
    }
    case GPU_NC_K_GDP_PREP: {   // conv_out, alpha, beta, ssm_a, ssm_dt, q, k, v, decay, beta_out, H, K, V, T
        const int64_t H = NC_I(10), K = NC_I(11), V = NC_I(12), T = NC_I(13);
        NC_POS(H, K, V, T);
        if (c.bad) break;
        const uint64_t hk = nc_m(&c, (uint64_t)H, (uint64_t)K), hv = nc_m(&c, (uint64_t)H, (uint64_t)V);
        const uint64_t cd = nc_a(&c, nc_m(&c, hk, 4), nc_m(&c, hv, 3));
        need[0] = nc_m(&c, (uint64_t)T, nc_m(&c, cd, F));
        need[1] = need[8] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)H, F));
        need[2] = need[9] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)H, 3 * F));
        need[3] = nc_m(&c, (uint64_t)H, F);
        need[4] = nc_m(&c, (uint64_t)H, B16);
        need[5] = nc_m(&c, (uint64_t)T, nc_m(&c, hk, F));
        need[6] = nc_m(&c, (uint64_t)T, nc_m(&c, hk, 3 * F));
        need[7] = nc_m(&c, (uint64_t)T, nc_m(&c, hv, 3 * F));
        wx = 32;
        cover_x = (uint64_t)H; cover_y = (uint64_t)T;
        ydim = true;
        break;
    }
    case GPU_NC_K_GDP_RECUR: {   // q, k, v, decay, beta, gate, norm, ring, stride, slot_in, verify, out, eps, H, K, V, T, reset
        const int64_t slot = NC_I(9), H = NC_I(13), K = NC_I(14), V = NC_I(15), T = NC_I(16);
        const uint64_t stride = NC_U(8);
        NC_NONNEG(slot);
        NC_POS(H, K, V, T);
        if (slot > 4) nc_fail(&c, "the ring slot is outside 0..4");
        if (K % 32 || K > 128 || V > 64) nc_fail(&c, "the state is wider than the kernel's register tile (K <= 128 in 32s, V <= 64)");
        if (c.bad) break;
        const uint64_t hk = nc_m(&c, (uint64_t)H, (uint64_t)K), hv = nc_m(&c, (uint64_t)H, (uint64_t)V);
        const uint64_t slot_b = nc_m(&c, nc_m(&c, hv, (uint64_t)K), F);
        int64_t max_slot = slot;
        if (NC_I(10)) for (int64_t t = 0; t < T && t < 5; t++) max_slot = (slot + 1 + t) % 5 > max_slot ? (slot + 1 + t) % 5 : max_slot;
        if (max_slot > 0 && stride < slot_b) nc_fail(&c, "the ring's slot stride is smaller than a slot");   // slots would overlap
        need[0] = nc_m(&c, (uint64_t)T, nc_m(&c, hk, F));
        need[1] = nc_m(&c, (uint64_t)T, nc_m(&c, hk, 3 * F));
        need[2] = nc_m(&c, (uint64_t)T, nc_m(&c, hv, 3 * F));
        need[3] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)H, F));
        need[4] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)H, 3 * F));
        need[5] = need[11] = nc_m(&c, (uint64_t)T, nc_m(&c, hv, F));
        need[6] = nc_m(&c, hv, B16);
        need[7] = nc_a(&c, nc_m(&c, (uint64_t)max_slot, stride), slot_b);
        wx = 32; wy = 8;
        cover_x = (uint64_t)H;
        break;
    }
    case GPU_NC_K_MOE_ROUTE: {   // gate, bias?, perm, z, slots, weights, zq, scale, E, K, lat, T
        const int64_t E = NC_I(8), K = NC_I(9), L = NC_I(10), T = NC_I(11);
        NC_POS(E, K, L, T);
        if (E > 512 || K < 1 || K > 32 || K > E) nc_fail(&c, "the router is outside the kernel's tables (E <= 512, 1 <= K <= 32, K <= E)");
        if (L % 32) nc_fail(&c, "the latent width is not whole 32-blocks");
        need[0] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)E, F));
        need[1] = nc_m(&c, (uint64_t)E, F);   // a NULL bias binds the zeroed buffer, which must hold as much
        need[2] = nc_m(&c, (uint64_t)E, B16);
        need[3] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)L, F));
        need[4] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)K, B16));
        need[5] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)K, F));
        need[6] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)L / 32, 40));
        cover_x = (uint64_t)T;
        break;
    }
    case GPU_NC_K_QUANT_Q8: {   // x, xq, n_cols, n_rows
        const int64_t nc = NC_I(2), nr = NC_I(3);
        NC_POS(nc, nr);
        if (nc % 32) nc_fail(&c, "the row width is not whole 32-blocks");
        need[0] = nc_m(&c, (uint64_t)nr, nc_m(&c, (uint64_t)nc, F));
        need[1] = nc_m(&c, (uint64_t)nr, nc_m(&c, (uint64_t)nc / 32, 40));
        wx = 64;
        cover_x = nc_m(&c, (uint64_t)nr, (uint64_t)nc / 32); cover_per_x = 64;
        break;
    }
    case GPU_NC_K_MXFP4_W1: case GPU_NC_K_MXFP4_W2: {
        // W1: w1, zq, tasks, h_out, lat, n_ff, n_tasks; W2: w2, hq, tasks, exp_out, n_ff, lat, K_used, n_tasks
        const bool w1 = kid == GPU_NC_K_MXFP4_W1;
        const int64_t width = NC_I(4), rows = NC_I(5), nt = w1 ? NC_I(6) : NC_I(7);
        const int64_t Ku = w1 ? 0 : NC_I(6);
        NC_POS(width, rows, nt);
        if (!w1) NC_POS(Ku);
        // W1 reads lat-wide rows into n_ff outputs; W2 reads n_ff-wide rows into lat outputs
        if (width % 32) nc_fail(&c, "the input width is not whole 32-blocks");
        if (c.bad) break;
        const uint64_t row_b = nc_m(&c, (uint64_t)width / 32, 17), slice_b = nc_m(&c, (uint64_t)rows, row_b);
        need[2] = nc_m(&c, (uint64_t)nt, 16);
        const int32_t *tk = nt > 0 ? nc_host_words(g, NC_U(2), (uint64_t)nt * 4) : NULL;
        if (nt > 0 && !tk) nc_fail(&c, "the expert tasks are not in a live buffer");
        int64_t max_slot = -1, max_tok = -1, max_dst = -1;
        for (int64_t i = 0; tk && i < nt; i++) {
            const int64_t tok = tk[4 * i], pk = tk[4 * i + 1], sl = tk[4 * i + 2];
            if (tok < 0 || pk < 0 || sl < 0 || (!w1 && pk >= Ku)) nc_fail(&c, "an expert task names a negative row, slot or pick");
            if (sl > max_slot) max_slot = sl;
            if (tok > max_tok) max_tok = tok;
            if (!w1 && tok * Ku + pk > max_dst) max_dst = tok * Ku + pk;
        }
        need[0] = max_slot >= 0 ? nc_m(&c, (uint64_t)max_slot + 1, slice_b) : 0;
        if (w1) {
            need[1] = max_tok >= 0 ? nc_m(&c, (uint64_t)max_tok + 1, nc_m(&c, (uint64_t)width / 32, 40)) : 0;
            need[3] = nc_m(&c, (uint64_t)nt, nc_m(&c, (uint64_t)rows, F));
        } else {
            need[1] = nc_m(&c, (uint64_t)nt, nc_m(&c, (uint64_t)width / 32, 40));
            need[3] = max_dst >= 0 ? nc_m(&c, (uint64_t)max_dst + 1, nc_m(&c, (uint64_t)rows, F)) : 0;
        }
        cover_x = (uint64_t)rows; cover_per_x = 32; cover_y = (uint64_t)nt;
        ydim = true;
        break;
    }
    case GPU_NC_K_MOE_COMB: {   // exp_out, weights, out, K, lat, T
        const int64_t K = NC_I(3), L = NC_I(4), T = NC_I(5);
        NC_POS(K, L, T);
        need[0] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)K, nc_m(&c, (uint64_t)L, F)));
        need[1] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)K, F));
        need[2] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)L, F));
        cover_x = nc_m(&c, (uint64_t)T, (uint64_t)L); cover_per_x = 256;
        break;
    }
    case GPU_NC_K_LAYERNORM: {   // x, w, b, out, eps, C, T
        const int64_t C = NC_I(5), T = NC_I(6);
        NC_POS(C, T);
        need[0] = need[3] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)C, F));
        need[1] = need[2] = nc_m(&c, (uint64_t)C, B16);
        cover_x = (uint64_t)T;
        break;
    }
    case GPU_NC_K_MQA_STORE_FP8: {   // k, v, idx_k, k8, v8, kv_scales, ik8, ik_scale, hd, idd, pos, T
        const int64_t hd = NC_I(8), idd = NC_I(9), pos = NC_I(10), T = NC_I(11);
        NC_NONNEG(pos);
        NC_POS(hd, idd, T);
        if (hd > 256 || idd > 256) nc_fail(&c, "a head is wider than the kernel's 256 lanes");
        const uint64_t rows = nc_a(&c, (uint64_t)pos, (uint64_t)T);
        if (rows > INT_MAX) nc_fail(&c, "the last position exceeds the signed kernel index");
        need[0] = need[1] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)hd, F));
        need[2] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)idd, F));
        need[3] = need[4] = nc_m(&c, rows, (uint64_t)hd);
        need[5] = nc_m(&c, rows, 4 * F);
        need[6] = nc_m(&c, rows, (uint64_t)idd);
        need[7] = nc_m(&c, rows, F);
        cover_x = (uint64_t)T;
        break;
    }
    case GPU_NC_K_DSA_PREP_Q: {   // q_raw, w_raw, q_out, w_out, heads, dim, n_q
        const int64_t hs = NC_I(4), dm = NC_I(5), nq = NC_I(6);
        NC_POS(hs, dm, nq);
        if (dm > 256) nc_fail(&c, "an indexer head is wider than the kernel's 256 lanes");
        need[0] = need[2] = nc_m(&c, (uint64_t)nq, nc_m(&c, (uint64_t)hs, nc_m(&c, (uint64_t)dm, F)));
        need[1] = need[3] = nc_m(&c, (uint64_t)nq, nc_m(&c, (uint64_t)hs, F));
        cover_x = (uint64_t)nq;
        break;
    }
    case GPU_NC_K_DSA_SCORE: {   // q, w, k8, kscale, scores, heads, dim, base_slen, stride, nbq
        const int64_t hs = NC_I(5), dm = NC_I(6), base = NC_I(7), st = NC_I(8), nbq = NC_I(9);
        NC_POS(hs, dm, base, st, nbq);
        if (dm > 128) nc_fail(&c, "an indexer head is wider than the kernel's 4 x 32 lanes");
        if (nbq < 1) nc_fail(&c, "no query to score");
        if (c.bad) break;
        const uint64_t max_slen = (uint64_t)base + (uint64_t)nbq - 1;
        if ((uint64_t)st < max_slen) nc_fail(&c, "the score rows' stride is shorter than the longest row");
        need[0] = nc_m(&c, (uint64_t)nbq, nc_m(&c, (uint64_t)hs, nc_m(&c, (uint64_t)dm, F)));
        need[1] = nc_m(&c, (uint64_t)nbq, nc_m(&c, (uint64_t)hs, F));
        need[2] = nc_m(&c, max_slen, (uint64_t)dm);
        need[3] = nc_m(&c, max_slen, F);
        need[4] = max_slen ? nc_m(&c, nc_a(&c, nc_m(&c, (uint64_t)nbq - 1, (uint64_t)st), max_slen), F) : 0;
        wx = 32; wy = 8;
        cover_x = max_slen; cover_per_x = 8;
        break;
    }
    case GPU_NC_K_DSA_TOPK: {   // scores, sel, base_slen, stride, K_top; one group per query
        const int64_t base = NC_I(2), st = NC_I(3), kt = NC_I(4);
        NC_POS(base, st, kt);
        if (c.bad) break;
        const uint64_t nbq = gx, max_slen = (uint64_t)base + nbq - 1;
        cover_x = nbq;   // the query count comes from the grid itself   // the grid is the query count (no guard)
        if ((uint64_t)st < max_slen) nc_fail(&c, "the score rows' stride is shorter than the longest row");
        need[0] = nc_m(&c, nc_a(&c, nc_m(&c, nbq - 1, (uint64_t)st), max_slen), F);
        need[1] = nc_m(&c, nbq, nc_m(&c, (uint64_t)kt, F));
        break;
    }
    case GPU_NC_K_MQA_SPARSE: {   // q, k8, v8, scales, sel, out, n_head, hd, topk, pos, T; scores in group memory 0
        const int64_t nh = NC_I(6), hd = NC_I(7), tk = NC_I(8), pos = NC_I(9), T = NC_I(10);
        NC_NONNEG(pos);
        NC_POS(nh, hd, tk, T);
        if (hd > 256) nc_fail(&c, "a head is wider than the kernel's two scale groups of 128");
        if (c.bad) break;
        const uint64_t rows = nc_a(&c, (uint64_t)pos, (uint64_t)T);
        if (rows > INT_MAX) nc_fail(&c, "the last position exceeds the signed kernel index");
        need[0] = need[5] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)nh, nc_m(&c, (uint64_t)hd, F)));
        need[1] = need[2] = nc_m(&c, rows, (uint64_t)hd);
        need[3] = nc_m(&c, rows, 4 * F);
        need[4] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)tk, F));
        dyn_need = nc_m(&c, rows < (uint64_t)tk ? rows : (uint64_t)tk, F);
        cover_x = (uint64_t)nh; cover_y = (uint64_t)T;
        ydim = true;
        break;
    }
    case GPU_NC_K_MTP_PREP: {   // toks, h_rows, emb, emb_type, target_h, pend_h, chain_h, enorm, hnorm, cat, eps, D, T
        const int64_t et = NC_I(3), D = NC_I(11), T = NC_I(12);
        NC_POS(D, T);
        if (et != 0 && et != 8 && et != 30) nc_fail(&c, "expected F32, Q8_0 or BF16 embeddings");
        if (et == 8 && D % 32) nc_fail(&c, "a Q8_0 embedding row is not whole blocks");
        if (c.bad) break;
        const uint64_t row = et == 8 ? nc_m(&c, (uint64_t)D / 32, 34) : nc_m(&c, (uint64_t)D, et == 30 ? B16 : F);
        const uint64_t hrow = nc_m(&c, (uint64_t)D, F);
        need[0] = need[1] = nc_m(&c, (uint64_t)T, F);
        need[7] = need[8] = nc_m(&c, (uint64_t)D, B16);
        need[9] = nc_m(&c, (uint64_t)T, nc_m(&c, 2, hrow));
        // the token ids and the hidden-row selectors (a target row, -1 the pending hidden, below -1 the chain's), as
        // the host wrote them
        const int32_t *tok = nc_host_words(g, NC_U(0), (uint64_t)T), *hr = nc_host_words(g, NC_U(1), (uint64_t)T);
        if (!tok || !hr) { nc_fail(&c, "the token ids or hidden rows are not in a live buffer"); break; }
        int64_t max_tok = -1, max_hr = -1;
        bool pend = false, chain = false;
        for (int64_t t = 0; t < T; t++) {
            if (tok[t] < 0) nc_fail(&c, "a token id is negative");
            if (tok[t] > max_tok) max_tok = tok[t];
            if (hr[t] >= 0) { if (hr[t] > max_hr) max_hr = hr[t]; }
            else if (hr[t] == -1) pend = true;
            else chain = true;
        }
        need[2] = max_tok >= 0 ? nc_m(&c, (uint64_t)max_tok + 1, row) : 0;
        need[4] = max_hr >= 0 ? nc_m(&c, (uint64_t)max_hr + 1, hrow) : 0;
        need[5] = pend ? hrow : 0;
        need[6] = chain ? hrow : 0;
        cover_x = (uint64_t)T;
        break;
    }
    case GPU_NC_K_MTP_STORE_BF16: {   // k, v, idx_k_ln, k_cache, v_cache, ik8, ik_scale, hd, idd, pos, T
        const int64_t hd = NC_I(7), idd = NC_I(8), pos = NC_I(9), T = NC_I(10);
        NC_NONNEG(pos);
        NC_POS(hd, idd, T);
        if (idd > 256) nc_fail(&c, "the indexer key is wider than the kernel's 256 lanes");
        if (c.bad) break;
        const uint64_t rows = nc_a(&c, (uint64_t)pos, (uint64_t)T);
        if (rows > INT_MAX) nc_fail(&c, "the last position exceeds the signed kernel index");
        need[0] = need[1] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)hd, F));
        need[2] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)idd, F));
        need[3] = need[4] = nc_m(&c, rows, nc_m(&c, (uint64_t)hd, B16));
        need[5] = nc_m(&c, rows, (uint64_t)idd);
        need[6] = nc_m(&c, rows, F);
        cover_x = (uint64_t)T;
        break;
    }
    case GPU_NC_K_MTP_ATTN_BF16: {   // q, k_cache, v_cache, sel, out, n_head, hd, topk, pos, T; scores in group memory 0
        const int64_t nh = NC_I(5), hd = NC_I(6), tk = NC_I(7), pos = NC_I(8), T = NC_I(9);
        NC_NONNEG(pos);
        NC_POS(nh, hd, tk, T);
        if (c.bad) break;
        const uint64_t rows = nc_a(&c, (uint64_t)pos, (uint64_t)T);
        if (rows > INT_MAX) nc_fail(&c, "the last position exceeds the signed kernel index");
        need[0] = need[4] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)nh, nc_m(&c, (uint64_t)hd, F)));
        need[1] = need[2] = nc_m(&c, rows, nc_m(&c, (uint64_t)hd, B16));
        need[3] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)tk, F));
        dyn_need = nc_m(&c, rows < (uint64_t)tk ? rows : (uint64_t)tk, F);
        cover_x = (uint64_t)nh; cover_y = (uint64_t)T;
        ydim = true;
        break;
    }
    default:
        nc_fail(&c, "no launch contract for this kernel");
        break;
    }
    if (!c.bad && (bx != wx || by != wy || bz != 1)) nc_fail(&c, "the threadgroup is not the shape the kernel is written for");
    if (!c.bad && gz != 1) nc_fail(&c, "a third grid dimension");
    if (!c.bad && !ydim && gy != 1) nc_fail(&c, "a second grid dimension for a kernel that has none");
    // The shaders narrow thread indices to signed int. Only allow the
    // requested tiles, including padding in the two final partial tiles.
    if (!c.bad && (cover_x > INT_MAX || cover_y > INT_MAX))
        nc_fail(&c, "the work exceeds the signed kernel index");
    if (!c.bad && (gx != (cover_x + cover_per_x - 1) / cover_per_x ||
                   gy != (cover_y + cover_per_y - 1) / cover_per_y))
        nc_fail(&c, "the grid does not match the work");
    if (!c.bad && (uint64_t)smem < dyn_need) nc_fail(&c, "the group memory is smaller than the kernel's scores");
    if (!c.bad && kid != GPU_NC_K_MQA_SPARSE && kid != GPU_NC_K_MTP_ATTN_BF16 && smem)
        nc_fail(&c, "group memory for a kernel that takes none");
    if (c.bad) snprintf(why, cap, "%s", c.why);
    return !c.bad;
}

#undef NC_I
#undef NC_U
#undef NC_POS
#undef NC_NONNEG

// commit and wait for the queued launches; false (and the handle failed) when the device reported an error
static bool nc_flush(gpu_nc *g) {
    if (!g->cb) return !g->failed;
    [g->enc endEncoding];
    [g->cb commit];
    [g->cb waitUntilCompleted];
    if (g->cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "gpu: a NemoChonk Metal command buffer failed: %s\n",
                g->cb.error ? g->cb.error.localizedDescription.UTF8String : "(no diagnostic)");
        g->failed = true;
    }
    uint32_t *err = (uint32_t *)g->err.contents;
    if (*err) {
        fprintf(stderr, "gpu: a NemoChonk kernel met data outside its range (%s%s); the queued results are void\n",
                (*err & 1u) ? "an attention's selected key past its causal window" : "",
                (*err & 2u) ? ((*err & 1u) ? "; a router token with no expert above -1e38" : "a router token with no expert above -1e38") : "");
        *err = 0;
        g->failed = true;
    }
    [g->enc release];
    [g->cb release];
    g->enc = nil;
    g->cb = nil;
    g->n_dirty = 0;
    g->dirty_all = false;
    return !g->failed;
}

gpu_nc *gpu_nc_open(void) {
    @autoreleasepool {
    if (metal_init_injected("device")) return NULL;
    id<MTLDevice> dev = metal_device_create();
    if (!dev) {
        fprintf(stderr, "gpu: no Metal device for NemoChonk\n");
        return NULL;
    }
    char why[512] = "";
    id<MTLLibrary> lib = nc_library(dev, why, sizeof why);
    if (!lib) {
        fprintf(stderr, "gpu: NemoChonk's Metal library does not compile: %s\n", why);
        [dev release];
        return NULL;
    }
    gpu_nc *g = calloc(1, sizeof *g);
    if (!g) { [lib release]; [dev release]; return NULL; }
    if (pthread_mutex_init(&g->mu, NULL) != 0) {
        free(g); [lib release]; [dev release];
        return NULL;
    }
    g->dev = dev;
    g->lib = lib;
    g->q = [dev newCommandQueue];
    g->zero = [dev newBufferWithLength:GPU_NC_METAL_ZERO_BYTES options:MTLResourceStorageModeShared];
    if (g->zero) {
        memset(g->zero.contents, 0, GPU_NC_METAL_ZERO_BYTES);
        g_nc_live++;
    }
    g->err = [dev newBufferWithLength:GPU_NC_METAL_ERR_BYTES options:MTLResourceStorageModeShared];
    if (g->err) {
        memset(g->err.contents, 0, GPU_NC_METAL_ERR_BYTES);
        g_nc_live++;
    }
    bool ok = g->q && g->zero && g->err;
    // the whole set the engine launches is required (as CUDA's open requires its functions): MQA_STORE and MQA_DENSE,
    // the dense-attention variants, are never launched by the engine and have no Metal kernel
    for (int k = 0; ok && k < GPU_NC_K_COUNT; k++) {
        if (!NC_MTL_K[k].name && (k == GPU_NC_K_MQA_STORE || k == GPU_NC_K_MQA_DENSE)) continue;
        if (!NC_MTL_K[k].name) {
            fprintf(stderr, "gpu: NemoChonk kernel %d has no Metal kernel\n", k);
            ok = false;
            break;
        }
        NSError *err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:NC_MTL_K[k].name]];
        g->ps[k] = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
        [fn release];
        if (!g->ps[k]) {
            fprintf(stderr, "gpu: no Metal pipeline for NemoChonk kernel %s\n", NC_MTL_K[k].name);
            ok = false;
        }
    }
    for (int k = 0; ok && k < 2; k++) {
        NSError *err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:k ? @"nc_lora_y" : @"nc_lora_t"];
        id<MTLComputePipelineState> pl = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
        [fn release];
        if (!pl) {
            fprintf(stderr, "gpu: no Metal pipeline for NemoChonk's adapter delta\n");
            ok = false;
        }
        if (k) g->ps_lora_y = pl; else g->ps_lora_t = pl;
    }
    if (!ok) { gpu_nc_close(g); return NULL; }
    g_nc_tracked = true;
    g_nc_live_bytes += (long long)(GPU_NC_METAL_ZERO_BYTES + GPU_NC_METAL_ERR_BYTES);
    g->runtime_counted = true;
    return g;
    }
}

void gpu_nc_close(gpu_nc *g) {
    @autoreleasepool {
    if (!g) return;
    pthread_mutex_lock(&g->mu);
    nc_flush(g);
    for (int i = 0; i < g->n_bufs; i++) {
        [g->bufs[i].buf release];
        g_nc_live--;
        g_nc_live_bytes -= (long long)g->bufs[i].len;
    }
    if (g->runtime_counted) g_nc_live_bytes -= (long long)(GPU_NC_METAL_ZERO_BYTES + GPU_NC_METAL_ERR_BYTES);
    free(g->bufs);
    free(g->dirty);
    for (int k = 0; k < GPU_NC_K_COUNT; k++) [g->ps[k] release];
    [g->ps_lora_t release];
    [g->ps_lora_y release];
    if (g->zero) { [g->zero release]; g_nc_live--; }
    if (g->err) { [g->err release]; g_nc_live--; }
    [g->q release];
    [g->lib release];
    [g->dev release];
    pthread_mutex_unlock(&g->mu);
    pthread_mutex_destroy(&g->mu);
    free(g);
    }
}

bool gpu_nc_activate(gpu_nc *g) {
    if (!g) return false;
    pthread_mutex_lock(&g->mu);
    bool ok = !g->failed;
    pthread_mutex_unlock(&g->mu);
    return ok;
}

bool gpu_nc_fast_ok(const gpu_nc *g) {
    (void)g;
    return false;
}

// A fresh slot needs the same handles in its private table. Storage and
// live-byte charges stay with the shared arenas until their last slot closes.
bool gpu_nc_attach_weights(gpu_nc *dst, gpu_nc *src, uint64_t dense, uint64_t hot) {
    @autoreleasepool {
    if (!dst || !src || !dense || dst->bufs || dst->dev != src->dev) return false;
    nc_mbuf *views = calloc(2, sizeof *views);
    if (!views) return false;
    pthread_mutex_lock(&src->mu);
    for (int i = 0; i < src->n_bufs; i++) {
        if (src->bufs[i].base == dense) views[0] = src->bufs[i];
        if (hot && src->bufs[i].base == hot) views[1] = src->bufs[i];
    }
    bool ok = !src->failed && views[0].buf && (!hot || views[1].buf);
    pthread_mutex_unlock(&src->mu);
    if (!ok) { free(views); return false; }
    dst->bufs = views;
    dst->cap_bufs = 2;
    dst->n_bufs = hot ? 2 : 1;
    return true;
    }
}

// Non-last slots relinquish their views without releasing the shared buffers.
void gpu_nc_detach_weights(gpu_nc *g, uint64_t dense, uint64_t hot) {
    @autoreleasepool {
    pthread_mutex_lock(&g->mu);
    nc_flush(g);
    for (int i = g->n_bufs - 1; i >= 0; i--) {
        if (g->bufs[i].base == dense || g->bufs[i].base == hot)
            g->bufs[i] = g->bufs[--g->n_bufs];
    }
    pthread_mutex_unlock(&g->mu);
    }
}

bool gpu_nc_alloc(gpu_nc *g, uint64_t *dptr, size_t nbytes) {
    @autoreleasepool {
    if (dptr) *dptr = 0;
    if (!g || !dptr || nbytes == 0) return false;
    if (nbytes > g->dev.maxBufferLength) {
        fprintf(stderr, "gpu: a NemoChonk device buffer of %zu bytes exceeds this device's largest buffer (%lu bytes)\n",
                nbytes, (unsigned long)g->dev.maxBufferLength);
        return false;
    }
    pthread_mutex_lock(&g->mu);
    bool ok = false;
    if (!g->failed && g->n_bufs == g->cap_bufs && g->cap_bufs <= INT_MAX / 2) {
        int cap = g->cap_bufs ? g->cap_bufs * 2 : 16;
        nc_mbuf *nb = realloc(g->bufs, sizeof *nb * (size_t)cap);
        if (nb) { g->bufs = nb; g->cap_bufs = cap; }
    }
    bool inject = g->n_bufs == 1 && metal_init_injected("state");
    id<MTLBuffer> b = !inject && !g->failed && g->n_bufs < g->cap_bufs
                       ? [g->dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared] : nil;
    uint64_t base;
    if (b && nc_reserve_handle(nbytes, &base)) {
        g->bufs[g->n_bufs++] = (nc_mbuf){ base, nbytes, b };
        g_nc_live++;
        g_nc_live_bytes += (long long)nbytes;
        *dptr = base;
        ok = true;
    } else {
        [b release];
        fprintf(stderr, "gpu: a NemoChonk device buffer of %zu bytes could not be allocated\n", nbytes);
    }
    pthread_mutex_unlock(&g->mu);
    return ok;
    }
}

void gpu_nc_free_ptr(gpu_nc *g, uint64_t dptr) {
    @autoreleasepool {
    if (!g || !dptr) return;
    pthread_mutex_lock(&g->mu);
    nc_flush(g);
    for (int i = 0; i < g->n_bufs; i++) {
        if (g->bufs[i].base != dptr) continue;
        [g->bufs[i].buf release];
        g_nc_live_bytes -= (long long)g->bufs[i].len;
        g->bufs[i] = g->bufs[--g->n_bufs];
        g_nc_live--;
        break;
    }
    pthread_mutex_unlock(&g->mu);
    }
}

void *gpu_nc_host_alloc(gpu_nc *g, size_t nbytes, bool *pinned_out) {
    (void)g;
    if (pinned_out) *pinned_out = false;
    return nbytes ? malloc(nbytes) : NULL;
}
void gpu_nc_host_free(gpu_nc *g, void *ptr, bool pinned) { (void)g; (void)pinned; free(ptr); }

// copies: after the queued work, on the shared contents, with the device range checked
bool gpu_nc_htod(gpu_nc *g, uint64_t dst, const void *src, size_t nbytes) {
    @autoreleasepool {
    if (!g) return false;
    if (nbytes == 0) return true;
    pthread_mutex_lock(&g->mu);
    id<MTLBuffer> b = nil; size_t off = 0;
    bool ok = nc_flush(g) && src && nc_resolve(g, dst, nbytes, &b, &off);
    if (ok) memcpy((uint8_t *)b.contents + off, src, nbytes);
    pthread_mutex_unlock(&g->mu);
    return ok;
    }
}
bool gpu_nc_htod_async(gpu_nc *g, uint64_t dst, const void *src, size_t nbytes, int stream_id) {
    (void)stream_id;
    return gpu_nc_htod(g, dst, src, nbytes);
}
bool gpu_nc_dtoh(gpu_nc *g, void *dst, uint64_t src, size_t nbytes) {
    @autoreleasepool {
    if (!g) return false;
    if (nbytes == 0) return true;
    pthread_mutex_lock(&g->mu);
    id<MTLBuffer> b = nil; size_t off = 0;
    bool ok = nc_flush(g) && dst && nc_resolve(g, src, nbytes, &b, &off);
    if (ok) memcpy(dst, (const uint8_t *)b.contents + off, nbytes);
    pthread_mutex_unlock(&g->mu);
    return ok;
    }
}
bool gpu_nc_dtoh_async(gpu_nc *g, void *dst, uint64_t src, size_t nbytes, int stream_id) {
    (void)stream_id;
    return gpu_nc_dtoh(g, dst, src, nbytes);
}
bool gpu_nc_dtod_async(gpu_nc *g, uint64_t dst, uint64_t src, size_t nbytes, int stream_id) {
    @autoreleasepool {
    (void)stream_id;
    if (!g) return false;
    if (nbytes == 0) return true;
    pthread_mutex_lock(&g->mu);
    id<MTLBuffer> bd = nil, bs = nil; size_t od = 0, os = 0;
    bool ok = nc_flush(g) && nc_resolve(g, dst, nbytes, &bd, &od) && nc_resolve(g, src, nbytes, &bs, &os);
    if (ok) memmove((uint8_t *)bd.contents + od, (const uint8_t *)bs.contents + os, nbytes);
    pthread_mutex_unlock(&g->mu);
    return ok;
    }
}
bool gpu_nc_memset_zero(gpu_nc *g, uint64_t dst, size_t nbytes) {
    @autoreleasepool {
    if (!g) return false;
    if (nbytes == 0) return true;
    pthread_mutex_lock(&g->mu);
    id<MTLBuffer> b = nil; size_t off = 0;
    bool ok = nc_flush(g) && nc_resolve(g, dst, nbytes, &b, &off);
    if (ok) memset((uint8_t *)b.contents + off, 0, nbytes);
    pthread_mutex_unlock(&g->mu);
    return ok;
    }
}

// the span a queued kernel writes, until the next drain (nc_host_words reads past it only after one)
static void nc_mark_written(gpu_nc *g, uint64_t h, uint64_t len) {
    if (g->dirty_all) return;
    if (g->n_dirty == g->cap_dirty) {
        const int cap = g->cap_dirty ? g->cap_dirty * 2 : 64;
        void *nd = cap <= 4096 ? realloc(g->dirty, sizeof *g->dirty * (size_t)cap) : NULL;
        if (nd) { g->dirty = nd; g->cap_dirty = cap; }
    }
    if (g->n_dirty < g->cap_dirty) {
        g->dirty[g->n_dirty].lo = h;
        g->dirty[g->n_dirty].hi = h + (len ? len : 1);
        g->n_dirty++;
    } else {
        g->dirty_all = true;
    }
}

// An adapter's delta on the device: y[T][n_out] += s * B (A x[T][n_in]) through scratch t[T][r], model.c lora_apply's
// fmaf chains (nc_lora_t, nc_lora_y), queued in order with the engine's kernels. Every span is checked against a live
// buffer (x T*n_in, A r*n_in, B n_out*r, t T*r, y T*n_out floats, each product overflow-checked) before anything is
// encoded; r within 1..512.
bool gpu_nc_lora_apply(gpu_nc *g, uint64_t dx, uint64_t dy, uint64_t dA, uint64_t dB, uint64_t dt, int r, int n_in,
                       int n_out, int T, float s) {
    @autoreleasepool {
    if (!g || r < 1 || r > 512 || n_in < 1 || n_out < 1 || T < 1) return false;
    pthread_mutex_lock(&g->mu);
    bool ok = !g->failed && g->ps_lora_t && g->ps_lora_y;
    const uint64_t h[5] = { dx, dA, dt, dB, dy };
    uint64_t len[5];
    bool ovf = false;   // every product checked (all five evaluated)
    ovf = __builtin_mul_overflow((uint64_t)T, (uint64_t)n_in * 4u, &len[0]) || ovf;
    ovf = __builtin_mul_overflow((uint64_t)r, (uint64_t)n_in * 4u, &len[1]) || ovf;
    ovf = __builtin_mul_overflow((uint64_t)T, (uint64_t)r * 4u, &len[2]) || ovf;
    ovf = __builtin_mul_overflow((uint64_t)n_out, (uint64_t)r * 4u, &len[3]) || ovf;
    ovf = __builtin_mul_overflow((uint64_t)T, (uint64_t)n_out * 4u, &len[4]) || ovf;
    id<MTLBuffer> b[5] = { nil, nil, nil, nil, nil };
    size_t off[5] = { 0, 0, 0, 0, 0 };
    if (ovf) ok = false;
    for (int i = 0; ok && i < 5; i++)
        if (len[i] > SIZE_MAX || !nc_resolve(g, h[i], (size_t)len[i], &b[i], &off[i]) || (off[i] & 3u)) {
            fprintf(stderr, "gpu: NemoChonk adapter delta: operand %d needs %llu bytes no live buffer holds\n", i,
                    (unsigned long long)len[i]);
            ok = false;
        }
    if (ok && !g->cb) {
        g->cb = [[g->q commandBuffer] retain];
        g->enc = [[g->cb computeCommandEncoder] retain];
        ok = g->cb && g->enc;
        if (!ok) { [g->cb release]; g->cb = nil; g->failed = true; }
    }
    if (ok) {
        [g->enc setComputePipelineState:g->ps_lora_t];
        [g->enc setBuffer:b[0] offset:off[0] atIndex:0];
        [g->enc setBuffer:b[1] offset:off[1] atIndex:1];
        [g->enc setBuffer:b[2] offset:off[2] atIndex:2];
        [g->enc setBytes:&n_in length:4 atIndex:3];
        [g->enc setBytes:&r length:4 atIndex:4];
        [g->enc setBytes:&T length:4 atIndex:5];
        [g->enc dispatchThreads:MTLSizeMake((NSUInteger)r, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [g->enc setComputePipelineState:g->ps_lora_y];
        [g->enc setBuffer:b[2] offset:off[2] atIndex:0];
        [g->enc setBuffer:b[3] offset:off[3] atIndex:1];
        [g->enc setBuffer:b[4] offset:off[4] atIndex:2];
        [g->enc setBytes:&r length:4 atIndex:3];
        [g->enc setBytes:&n_out length:4 atIndex:4];
        [g->enc setBytes:&T length:4 atIndex:5];
        [g->enc setBytes:&s length:4 atIndex:6];
        [g->enc dispatchThreads:MTLSizeMake((NSUInteger)n_out, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        nc_mark_written(g, dt, len[2]);
        nc_mark_written(g, dy, len[4]);
    }
    pthread_mutex_unlock(&g->mu);
    return ok;
    }
}

bool gpu_nc_launch(gpu_nc *g, int kid, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz, unsigned smem,
                   int stream_id, void **args) {
    @autoreleasepool {
    (void)stream_id;
    if (!g || kid < 0 || kid >= GPU_NC_K_COUNT || !args) return false;
    if (!g->ps[kid]) {
        fprintf(stderr, "gpu: NemoChonk kernel %d has no Metal kernel yet\n", kid);
        return false;
    }
    if (gx == 0 || gy == 0 || gz == 0) return true;   // an empty grid launches nothing, as on CUDA
    pthread_mutex_lock(&g->mu);
    bool ok = !g->failed;
    uint64_t need[32] = { 0 };
    char why[200] = "";
    const char *a = NC_MTL_K[kid].args;
    id<MTLComputePipelineState> ps = g->ps[kid];
    if (ok && strlen(a) > 32) ok = false;
    for (int i = 0; ok && a[i]; i++)
        if (a[i] != 'e' && !args[i]) {
            snprintf(why, sizeof why, "argument %d has no value", i);
            ok = false;
        }
    if (ok && !nc_launch_contract(g, kid, args, gx, gy, gz, bx, by, bz, smem, need, why, sizeof why)) ok = false;
    if (ok && (ps.threadExecutionWidth != 32 || (NSUInteger)bx * by * bz > ps.maxTotalThreadsPerThreadgroup ||
               ps.staticThreadgroupMemoryLength + (((NSUInteger)smem + 15u) & ~(NSUInteger)15u) >
                   g->dev.maxThreadgroupMemoryLength)) {
        snprintf(why, sizeof why, "outside the device's limits (execution width %lu, %lu threads, %lu + %u bytes of "
                 "group memory against %lu)", (unsigned long)ps.threadExecutionWidth,
                 (unsigned long)ps.maxTotalThreadsPerThreadgroup, (unsigned long)ps.staticThreadgroupMemoryLength, smem,
                 (unsigned long)g->dev.maxThreadgroupMemoryLength);
        ok = false;
    }
    if (!ok && why[0]) fprintf(stderr, "gpu: NemoChonk kernel %s refused: %s\n", NC_MTL_K[kid].name, why);
    if (ok && !g->cb) {
        g->cb = [[g->q commandBuffer] retain];
        g->enc = [[g->cb computeCommandEncoder] retain];
        ok = g->cb && g->enc;
        if (!ok) {
            [g->cb release];
            g->cb = nil;
            g->failed = true;
        }
    }
    if (ok) [g->enc setComputePipelineState:ps];
    for (int i = 0; ok && a[i]; i++) {
        switch (a[i]) {
        case 'p': case 'n': case 'w': {
            const uint64_t h = *(const uint64_t *)args[i];
            if (h == 0) {
                if (a[i] == 'n' && need[i] <= g->zero.length) [g->enc setBuffer:g->zero offset:0 atIndex:(NSUInteger)i];
                else if (a[i] == 'n') {
                    fprintf(stderr, "gpu: NemoChonk kernel %s: argument %d's zeroed stand-in holds %lu bytes, %llu "
                            "needed\n", NC_MTL_K[kid].name, i, (unsigned long)g->zero.length,
                            (unsigned long long)need[i]);
                    ok = false;
                } else {
                    fprintf(stderr, "gpu: NemoChonk kernel %s: argument %d is NULL\n", NC_MTL_K[kid].name, i);
                    ok = false;
                }
                break;
            }
            id<MTLBuffer> b = nil; size_t off = 0;
            if (need[i] > SIZE_MAX || !nc_resolve(g, h, (size_t)need[i], &b, &off) || (off & 3u) != 0) {
                fprintf(stderr, "gpu: NemoChonk kernel %s: argument %d needs %llu bytes from its address, which no "
                        "live buffer holds (or not 4-aligned)\n", NC_MTL_K[kid].name, i, (unsigned long long)need[i]);
                ok = false;
                break;
            }
            [g->enc setBuffer:b offset:off atIndex:(NSUInteger)i];
            if (a[i] == 'w' && !g->dirty_all) {   // the span this launch writes, until the next drain
                if (g->n_dirty == g->cap_dirty) {
                    const int cap = g->cap_dirty ? g->cap_dirty * 2 : 64;
                    void *nd = cap <= 4096 ? realloc(g->dirty, sizeof *g->dirty * (size_t)cap) : NULL;
                    if (nd) { g->dirty = nd; g->cap_dirty = cap; }
                }
                if (g->n_dirty < g->cap_dirty) {
                    g->dirty[g->n_dirty].lo = h;
                    g->dirty[g->n_dirty].hi = h + (need[i] ? need[i] : 1);
                    g->n_dirty++;
                } else {
                    g->dirty_all = true;
                }
            }
            break;
        }
        case 'e': [g->enc setBuffer:g->err offset:0 atIndex:(NSUInteger)i]; break;
        case 'i': { int32_t v = *(const int32_t *)args[i]; [g->enc setBytes:&v length:4 atIndex:(NSUInteger)i]; break; }
        case 'f': { float v = *(const float *)args[i]; [g->enc setBytes:&v length:4 atIndex:(NSUInteger)i]; break; }
        case 'u': { uint64_t v = *(const uint64_t *)args[i]; [g->enc setBytes:&v length:8 atIndex:(NSUInteger)i]; break; }
        default: ok = false; break;
        }
    }
    if (ok && smem) [g->enc setThreadgroupMemoryLength:((NSUInteger)smem + 15u) & ~(NSUInteger)15u atIndex:0];
    if (ok)
        [g->enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(bx, by, bz)];
    pthread_mutex_unlock(&g->mu);
    return ok;
    }
}

bool gpu_nc_sync_stream(gpu_nc *g, int stream_id) { (void)stream_id; return gpu_nc_sync(g); }
bool gpu_nc_sync(gpu_nc *g) {
    @autoreleasepool {
    if (!g) return false;
    pthread_mutex_lock(&g->mu);
    bool ok = nc_flush(g);
    pthread_mutex_unlock(&g->mu);
    return ok;
    }
}
