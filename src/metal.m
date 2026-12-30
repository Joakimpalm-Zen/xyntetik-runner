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
#include "dflash.h"
#include "inkling2_model.h"
#if __has_include("vision.h")
#include "vision.h"
#define METAL_HAS_VISION 1
#endif

#include <mach/mach.h>   // vm_allocate: the KV cache's host allocation (R3.68)
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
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
    id<MTLLibrary>      mpp_lib;   // Metal 4 MPP TensorOps library (nil prior to Apple M5 or RUNNER_TEST_METAL_NO_MPP)
    id<MTLComputePipelineState> p_rmsnorm, p_qknorm, p_headnorm, p_rope, p_store, p_attn;
    id<MTLComputePipelineState> p_attn_chunk, p_attn_comb;
    id<MTLComputePipelineState> p_attn_coop, p_attn_chunk_coop;  // cooperative KV score read
    id<MTLComputePipelineState> p_attn_chunk_gqa;   // one group per KV head (grouped-query)
    id<MTLComputePipelineState> p_attn_tile;   // prefill: several columns share each KV read
    id<MTLComputePipelineState> p_mpp_pack_xh;
    id<MTLComputePipelineState> p_mpp_mm128[METAL_TYPE_SLOTS];
    id<MTLComputePipelineState> p_mpp_mm[METAL_TYPE_SLOTS];
    id<MTLComputePipelineState> p_mpp_mm16[METAL_TYPE_SLOTS];
    id<MTLComputePipelineState> p_mpp_mm128_f16_dir;
    id<MTLComputePipelineState> p_mpp_mm_f16_dir;
    id<MTLComputePipelineState> p_mpp_moe_tiles;
    id<MTLComputePipelineState> p_mpp_moe_mm[METAL_TYPE_SLOTS];
    id<MTLComputePipelineState> p_mpp_fa[3];   // 0: dk64, 1: dk128, 2: dk256
    id                          rset;          // MTLResidencySet pre-wiring weight mmaps (macOS 15+)
    bool                        conc_enc;      // active encoder uses MTLDispatchTypeConcurrent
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
    id<MTLComputePipelineState> p_moe_route, p_moe_route_sg, p_moe_actmul, p_moe_sum, p_trace_copy;
    id<MTLComputePipelineState> p_moe_route_replay;
    int           moe_renorm;   // the router's renormalisation (expert_weights_norm), k_moe_route's flag
    int           moe_gating;   // 0 softmax, 1 sigmoid (moe_route_opts.gating)
    float         moe_wscale;   // expert_weights_scale (0 or 1: none)
    id<MTLComputePipelineState> p_mv[METAL_TYPE_SLOTS];       // indexed by ggml type
    id<MTLComputePipelineState> p_mm[METAL_TYPE_SLOTS];       // tiled prefill GEMM
    id<MTLComputePipelineState> p_mvf[METAL_TYPE_SLOTS];      // fast decode matvec
    id<MTLComputePipelineState> p_mvfc_q4k;   // its Q4_K twin, columns inside the block walk
    id<MTLComputePipelineState> p_mvg[METAL_TYPE_SLOTS];      // 4-row narrow-slice decode matvecs
    id<MTLComputePipelineState> p_mvc[METAL_TYPE_SLOTS];      // identity matvec twins, columns inside
    id<MTLComputePipelineState> p_mv2[METAL_TYPE_SLOTS];      // two-row identity decode matvec
    id<MTLComputePipelineState> p_moe_mv[METAL_TYPE_SLOTS];   // indexed by ggml type
    id<MTLComputePipelineState> p_moe_gua[METAL_TYPE_SLOTS];  // fused gate+up+act
    id<MTLComputePipelineState> p_moe_mvg[METAL_TYPE_SLOTS];  // 4-row coalesced MoE decode
    id<MTLComputePipelineState> p_moe_guag[METAL_TYPE_SLOTS]; // 4+4-row coalesced fused gate+up+act
    id<MTLComputePipelineState> p_moe_mvg_grp[METAL_TYPE_SLOTS];  // 0-ULP grouped multi-col MoE decode/verify
    id<MTLComputePipelineState> p_moe_guag_grp[METAL_TYPE_SLOTS]; // 0-ULP grouped multi-col fused gate+up+act
    id<MTLComputePipelineState> p_moe_guag_q2k_q4k;           // mixed Q2_K gate + Q4_K up MoE decode
    id<MTLComputePipelineState> p_mvg_f32;                    // vectorized F32 decode matvec
    id<MTLComputePipelineState> p_dn_recur4, p_dn_conv_ring_l2, p_moe_sum_sh;
    id<MTLComputePipelineState> p_dn_conv_keep, p_dn_recur4_keep;
    id<MTLComputePipelineState> p_hc_embed_init, p_silu_scale, p_hc_gate_mean, p_hc_combine, p_hc_combine_rmsnorm;
    id<MTLComputePipelineState> p_hc_up_q6k, p_hc_up_q8_0;
    id<MTLComputePipelineState> p_ple4_gate, p_ple4_conv, p_ple4_slide;
    id<MTLComputePipelineState> p_qsa_store, p_qsa_kgroup, p_qsa_score, p_qsa_select, p_attn_qsa;
    bool                        q4_fast;
    id<MTLComputePipelineState> p_rope_store, p_add_rmsnorm; // decode fusion
    id<MTLComputePipelineState> p_post_add_rmsnorm;          // sandwich norm + add + next norm
    id<MTLComputePipelineState> p_ffn_gua_q5k, p_ffn_gua_q6k, p_ffn_gua_q5k_q6k, p_ffn_gua_q6k_q5k, p_ffn_gua_q4k;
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
    id<MTLBuffer> xh;               // contiguous half activation staging for MPP TensorOps
    size_t        xh_cap;           // half elements it holds
    id<MTLBuffer> xh_src;           // cached source buffer last packed into xh (nil = invalid)
    NSUInteger    xh_off;
    int           xh_nin, xh_ncol, xh_xs;
    id<MTLBuffer> moe_tiles;        // compact 32-col expert tile descriptors for MPP MoE GEMM
    size_t        moe_tiles_cap;    // uint32 elements it holds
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
                 float l2_eps, rms_eps; int gate_sigmoid, z_stride, ba_stride; } dn_args;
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

static void metal_kv_rset_sync(gpu_t *g, id<MTLBuffer> *old_k, id<MTLBuffer> *old_v,
                               id<MTLBuffer> *new_k, id<MTLBuffer> *new_v, int n_layer) {
    if (@available(macOS 15.0, *)) {
        if (!g || !g->rset) return;
        id<MTLResidencySet> rs = (id<MTLResidencySet>)g->rset;
        bool changed = false;
        if (old_k || old_v) {
            for (int l = 0; l < n_layer; l++) {
                if (old_k && old_k[l]) { [rs removeAllocation:old_k[l]]; changed = true; }
                if (!g->kv_v_shared && old_v && old_v[l]) { [rs removeAllocation:old_v[l]]; changed = true; }
            }
        }
        if (new_k || new_v) {
            for (int l = 0; l < n_layer; l++) {
                if (new_k && new_k[l]) { [rs addAllocation:new_k[l]]; changed = true; }
                if (!g->kv_v_shared && new_v && new_v[l]) { [rs addAllocation:new_v[l]]; changed = true; }
            }
        }
        if (changed) {
            [rs commit];
            [rs requestResidency];
        }
    }
}

static void metal_kv_unmap(gpu_t *g, int n_layer) {
    if (!g) return;
    metal_kv_rset_sync(g, g->kreg, g->vreg, NULL, NULL, n_layer);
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
    metal_kv_rset_sync(g, g->kreg, g->vreg, nk, nv, nl);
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
    [g->p_dn_conv_ring_l2 release]; [g->p_moe_sum_sh release];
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
    if (@available(macOS 15.0, *)) {
        if (g->rset) {
            id<MTLResidencySet> rs = (id<MTLResidencySet>)g->rset;
            [g->queue removeResidencySet:rs];
            [rs endResidency];
            [rs release];
            g->rset = nil;
        }
    }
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
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_mvg[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_mvc[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_mv2[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_moe_mv[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_moe_gua[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_moe_mvg[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_moe_guag[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_moe_mvg_grp[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_moe_guag_grp[i] release];
    [g->p_moe_guag_q2k_q4k release];
    [g->p_mvg_f32 release];
    [g->p_dn_recur4 release];
    [g->p_dn_conv_keep release]; [g->p_dn_recur4_keep release];
    [g->p_hc_embed_init release]; [g->p_silu_scale release];
    [g->p_hc_gate_mean release]; [g->p_hc_combine release]; [g->p_hc_combine_rmsnorm release];
    [g->p_hc_up_q6k release]; [g->p_hc_up_q8_0 release];
    [g->p_ple4_gate release]; [g->p_ple4_conv release]; [g->p_ple4_slide release];
    [g->p_qsa_store release]; [g->p_qsa_kgroup release];
    [g->p_qsa_score release]; [g->p_qsa_select release]; [g->p_attn_qsa release];
    [g->p_mpp_pack_xh release];
    [g->p_mpp_mm128_f16_dir release];
    [g->p_mpp_mm_f16_dir release];
    [g->p_mpp_moe_tiles release];
    for (int i = 0; i < 3; i++) [g->p_mpp_fa[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_mpp_mm128[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_mpp_mm[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_mpp_mm16[i] release];
    for (int i = 0; i < METAL_TYPE_SLOTS; i++) [g->p_mpp_moe_mm[i] release];
    [g->p_rope_store release]; [g->p_add_rmsnorm release]; [g->p_post_add_rmsnorm release];
    [g->p_ffn_gua_q5k release]; [g->p_ffn_gua_q6k release];
    [g->p_ffn_gua_q5k_q6k release]; [g->p_ffn_gua_q6k_q5k release]; [g->p_ffn_gua_q4k release];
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
    [g->p_moe_route release]; [g->p_moe_route_sg release]; [g->p_moe_actmul release];
    [g->p_moe_sum release]; [g->p_trace_copy release];
    [g->p_moe_route_replay release];
    if (g->xsc) [g->xsc release];
    if (g->xh) [g->xh release];
    if (g->moe_tiles) [g->moe_tiles release];
    if (g->p_colabsmax) [g->p_colabsmax release];
    if (g->mpp_lib) [g->mpp_lib release];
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
    int bs = (int)ggml_block_size(type);
    return n_in % 32 == 0 && (bs <= 32 || n_in % bs == 0);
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
    if (m->hyper_conn && convdim + m->ssm.inner > qkv) qkv = convdim + m->ssm.inner;
    if (m->lfm2 && 3 * m->ssm.inner > qkv) qkv = 3 * m->ssm.inner;   // LFM2's [B | C | x]
    // LFM2 has no SSD heads (v_heads 0): its raw beta and alpha scratch is
    // unused, and a zero-length buffer is nil, so it takes one float
    size_t vh = m->ssm.v_heads > 0 ? (size_t)m->ssm.v_heads : 1;
    size_t vh_b = m->hyper_conn ? 2 * vh : vh;
    id<MTLBuffer> b[6] = {
        new_f32_scratch(g->dev, nb * (size_t)qkv),
        new_f32_scratch(g->dev, nb * (size_t)m->ssm.inner),
        new_f32_scratch(g->dev, nb * vh_b),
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

static bool metal_ensure_xh(gpu_t *g, int n_in, int n_col);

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
    if (m->xdim > xdim) xdim = m->xdim;
    size_t xdim_scr = (size_t)xdim + (((xdim & 511) == 0) ? 64u : 0u);
    size_t nb = (size_t)n;

    id<MTLBuffer> x      = new_f32_scratch(g->dev, nb * (size_t)m->n_embd);
    id<MTLBuffer> xb     = new_f32_scratch(g->dev, nb * xdim_scr);
    id<MTLBuffer> xb2    = new_f32_scratch(g->dev, nb * xdim_scr);
    // xdim, not q_dim: the gemma-4 MoE branch reuses q as its routed-branch
    // scratch and writes n_embd floats at offset 0 (enc_gemma_moe_ffn), and
    // gemma geometries decouple head_dim from n_embd in the direction that
    // makes q the SMALLER of the two -- gemma-3-4b is n_embd 2560 against
    // n_head 8 x head_dim 256 = 2048. At decode (nb == 1) the difference is
    // written straight past the end of the buffer.
    id<MTLBuffer> q      = new_f32_scratch(g->dev, nb * xdim_scr);
    id<MTLBuffer> kt     = new_f32_scratch(g->dev, nb * (size_t)kv_dim);
    id<MTLBuffer> vt     = new_f32_scratch(g->dev, nb * (size_t)kv_dim);
    size_t nff_scr       = m->n_ff > 0 ? (size_t)m->n_ff : 1;
    size_t hb_scr        = nff_scr + 64u;
    id<MTLBuffer> hb     = new_f32_scratch(g->dev, nb * hb_scr);
    id<MTLBuffer> hb2    = new_f32_scratch(g->dev, nb * hb_scr);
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
        moe_eoff   = [g->dev newBufferWithLength:sizeof(int) * 2u *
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
    if (n > 1 && g->p_mpp_pack_xh) {
        int dense_nin = xdim > (int)nff_scr ? xdim : (int)nff_scr;
        if (m->hc_count > 1 && m->hc_count * m->n_embd > dense_nin)
            dense_nin = m->hc_count * m->n_embd;
        (void)metal_ensure_xh(g, dense_nin, n);
        if (m->n_expert > 0) {
            int used = m->n_expert_used > 1 ? m->n_expert_used : 1;
            int moe_nin = m->n_ff_exp * (m->moe_gemma ? 2 : 1);
            if (m->n_embd > moe_nin) moe_nin = m->n_embd;
            (void)metal_ensure_xh(g, moe_nin, n * used);
        }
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
        case T_F32: case T_F16: case T_BF16:
        case T_Q8_0: case T_Q4_0: case T_Q4_1:
        case T_Q5_0: case T_Q5_1:   // Mellum's down banks (k_moe_mv_q5_0 / _q5_1, their gate-up and GEMM twins)
        case T_Q2_K: case T_Q3_K: case T_Q4_K: case T_Q5_K: case T_Q6_K:
        case T_IQ4_NL: case T_IQ4_XS:
        case T_MXFP4: case T_NVFP4:
        case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S:
        case T_IQ3_XXS: case T_IQ3_S:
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
static _Atomic unsigned long g_exact_verify_tiles = 0;
unsigned long gpu_exact_verify_tiles(void) { return g_exact_verify_tiles; }  // exact single-CB verify rows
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
    { T_Q6_K,   "k_mm_q6_K" },   { T_MXFP4,  "k_mm_mxfp4" },  { T_NVFP4,  "k_mm_nvfp4" },
    { T_IQ1_S,  "k_mm_iq1_s" },  { T_IQ1_M,  "k_mm_iq1_m" },
    { T_IQ2_XXS, "k_mm_iq2_xxs" }, { T_IQ2_XS, "k_mm_iq2_xs" },
    { T_IQ2_S,  "k_mm_iq2_s" },  { T_IQ3_XXS, "k_mm_iq3_xxs" },
    { T_IQ3_S,  "k_mm_iq3_s" },
    { T_Q5_K,   "k_mm_q5_K" },   { T_Q4_1,   "k_mm_q4_1" },
    { T_Q5_0,   "k_mm_q5_0" },   { T_Q5_1,   "k_mm_q5_1" },
};

static const struct { int type; const char *name; } MVG_KERNELS[] = {
    { T_Q4_K,   "k_mvg_q4_K" },   { T_Q6_K,   "k_mvg_q6_K" },
    { T_Q5_K,   "k_mvg_q5_K" },   { T_Q8_0,   "k_mvg_q8_0" },
    { T_Q4_0,   "k_mvg_q4_0" },   { T_Q2_K,   "k_mvg_q2_K" },
    { T_Q3_K,   "k_mvg_q3_K" },   { T_IQ4_NL, "k_mvg_iq4_nl" },
    { T_IQ4_XS, "k_mvg_iq4_xs" }, { T_IQ2_XXS, "k_mvg_iq2_xxs" },
    { T_IQ2_XS, "k_mvg_iq2_xs" }, { T_IQ2_S,  "k_mvg_iq2_s" },
    { T_IQ3_XXS, "k_mvg_iq3_xxs" }, { T_IQ3_S, "k_mvg_iq3_s" },
    { T_MXFP4,  "k_mvg_mxfp4" },  { T_NVFP4,  "k_mvg_nvfp4" },
    { T_BF16,   "k_mvg_bf16" },   { T_F16,    "k_mvg_f16" },
};

static const struct { int type; const char *name; } MOE_MV_KERNELS[] = {
    { T_F32,    "k_moe_mv_f32" },    { T_F16,    "k_moe_mv_f16" },
    { T_BF16,   "k_moe_mv_bf16" },   { T_Q8_0,   "k_moe_mv_q8_0" },
    { T_Q4_0,   "k_moe_mv_q4_0" },   { T_Q4_1,   "k_moe_mv_q4_1" },
    { T_Q5_0,   "k_moe_mv_q5_0" },   { T_Q5_1,   "k_moe_mv_q5_1" },
    { T_Q2_K,   "k_moe_mv_q2_K" },   { T_Q3_K,   "k_moe_mv_q3_K" },
    { T_Q4_K,   "k_moe_mv_q4_K" },   { T_Q5_K,   "k_moe_mv_q5_K" },
    { T_Q6_K,   "k_moe_mv_q6_K" },   { T_IQ4_NL, "k_moe_mv_iq4_nl" },
    { T_IQ4_XS, "k_moe_mv_iq4_xs" }, { T_MXFP4,  "k_moe_mv_mxfp4" },
    { T_NVFP4,  "k_moe_mv_nvfp4" },  { T_IQ2_XXS, "k_moe_mv_iq2_xxs" },
    { T_IQ2_XS, "k_moe_mv_iq2_xs" }, { T_IQ2_S,  "k_moe_mv_iq2_s" },
    { T_IQ3_XXS, "k_moe_mv_iq3_xxs" }, { T_IQ3_S, "k_moe_mv_iq3_s" },
};

static const struct { int type; const char *name; } MOE_GUA_KERNELS[] = {
    { T_F32,    "k_moe_gua_f32" },    { T_F16,    "k_moe_gua_f16" },
    { T_BF16,   "k_moe_gua_bf16" },   { T_Q8_0,   "k_moe_gua_q8_0" },
    { T_Q4_0,   "k_moe_gua_q4_0" },   { T_Q4_1,   "k_moe_gua_q4_1" },
    { T_Q5_0,   "k_moe_gua_q5_0" },   { T_Q5_1,   "k_moe_gua_q5_1" },
    { T_Q2_K,   "k_moe_gua_q2_K" },   { T_Q3_K,   "k_moe_gua_q3_K" },
    { T_Q4_K,   "k_moe_gua_q4_K" },   { T_Q5_K,   "k_moe_gua_q5_K" },
    { T_Q6_K,   "k_moe_gua_q6_K" },   { T_IQ4_NL, "k_moe_gua_iq4_nl" },
    { T_IQ4_XS, "k_moe_gua_iq4_xs" }, { T_MXFP4,  "k_moe_gua_mxfp4" },
    { T_NVFP4,  "k_moe_gua_nvfp4" },  { T_IQ2_XXS, "k_moe_gua_iq2_xxs" },
    { T_IQ2_XS, "k_moe_gua_iq2_xs" }, { T_IQ2_S,  "k_moe_gua_iq2_s" },
    { T_IQ3_XXS, "k_moe_gua_iq3_xxs" }, { T_IQ3_S, "k_moe_gua_iq3_s" },
};

static const struct { int type; const char *name; } MOE_MVG_KERNELS[] = {
    { T_Q4_0,   "k_moe_mvg_q4_0" },   { T_BF16,   "k_moe_mvg_bf16" },
    { T_Q8_0,   "k_moe_mvg_q8_0" },   { T_Q2_K,   "k_moe_mvg_q2_K" },
    { T_Q3_K,   "k_moe_mvg_q3_K" },   { T_Q4_K,   "k_moe_mvg_q4_K" },
    { T_Q5_K,   "k_moe_mvg_q5_K" },   { T_Q6_K,   "k_moe_mvg_q6_K" },
    { T_IQ4_NL, "k_moe_mvg_iq4_nl" }, { T_NVFP4,  "k_moe_mvg_nvfp4" },
    { T_IQ2_XXS, "k_moe_mvg_iq2_xxs" }, { T_IQ2_XS, "k_moe_mvg_iq2_xs" },
    { T_IQ2_S,  "k_moe_mvg_iq2_s" },  { T_IQ3_XXS, "k_moe_mvg_iq3_xxs" },
    { T_IQ3_S,  "k_moe_mvg_iq3_s" },
};

static const struct { int type; const char *name; } MOE_GUAG_KERNELS[] = {
    { T_Q4_0,   "k_moe_guag_q4_0" },   { T_BF16,   "k_moe_guag_bf16" },
    { T_Q8_0,   "k_moe_guag_q8_0" },   { T_Q2_K,   "k_moe_guag_q2_K" },
    { T_Q3_K,   "k_moe_guag_q3_K" },   { T_Q4_K,   "k_moe_guag_q4_K" },
    { T_Q5_K,   "k_moe_guag_q5_K" },   { T_Q6_K,   "k_moe_guag_q6_K" },
    { T_IQ4_NL, "k_moe_guag_iq4_nl" }, { T_NVFP4,  "k_moe_guag_nvfp4" },
    { T_IQ2_XXS, "k_moe_guag_iq2_xxs" }, { T_IQ2_XS, "k_moe_guag_iq2_xs" },
    { T_IQ2_S,  "k_moe_guag_iq2_s" },  { T_IQ3_XXS, "k_moe_guag_iq3_xxs" },
    { T_IQ3_S,  "k_moe_guag_iq3_s" },
};

static const struct { int type; const char *name; } MOE_MVG_GRP_KERNELS[] = {
    { T_NVFP4,   "k_moe_mvg_grp_nvfp4" },
    { T_IQ3_XXS, "k_moe_mvg_grp_iq3_xxs" },
    { T_IQ3_S,   "k_moe_mvg_grp_iq3_s" },
};

static const struct { int type; const char *name; } MOE_GUAG_GRP_KERNELS[] = {
    { T_NVFP4,   "k_moe_guag_grp_nvfp4" },
    { T_IQ3_XXS, "k_moe_guag_grp_iq3_xxs" },
    { T_IQ3_S,   "k_moe_guag_grp_iq3_s" },
};

static const struct { int type; const char *name; } MPP_MM128_KERNELS[] = {
    { T_F32,    "k_mpp_mm128_f32" },     { T_F16,    "k_mpp_mm128_f16" },
    { T_BF16,   "k_mpp_mm128_bf16" },    { T_Q8_0,   "k_mpp_mm128_q8_0" },
    { T_Q4_0,   "k_mpp_mm128_q4_0" },    { T_Q4_1,   "k_mpp_mm128_q4_1" },
    { T_Q5_0,   "k_mpp_mm128_q5_0" },    { T_Q5_1,   "k_mpp_mm128_q5_1" },
    { T_Q2_K,   "k_mpp_mm128_q2_K" },    { T_Q3_K,   "k_mpp_mm128_q3_K" },
    { T_Q4_K,   "k_mpp_mm128_q4_K" },    { T_Q5_K,   "k_mpp_mm128_q5_K" },
    { T_Q6_K,   "k_mpp_mm128_q6_K" },    { T_IQ4_NL, "k_mpp_mm128_iq4_nl" },
    { T_IQ4_XS, "k_mpp_mm128_iq4_xs" },  { T_MXFP4,  "k_mpp_mm128_mxfp4" },
    { T_NVFP4,  "k_mpp_mm128_nvfp4" },   { T_IQ1_S,  "k_mpp_mm128_iq1_s" },
    { T_IQ1_M,  "k_mpp_mm128_iq1_m" },   { T_IQ2_XXS, "k_mpp_mm128_iq2_xxs" },
    { T_IQ2_XS, "k_mpp_mm128_iq2_xs" },  { T_IQ2_S,  "k_mpp_mm128_iq2_s" },
    { T_IQ3_XXS, "k_mpp_mm128_iq3_xxs" }, { T_IQ3_S, "k_mpp_mm128_iq3_s" },
};

static const struct { int type; const char *name; } MPP_MM_KERNELS[] = {
    { T_F32,    "k_mpp_mm_f32" },     { T_F16,    "k_mpp_mm_f16" },
    { T_BF16,   "k_mpp_mm_bf16" },    { T_Q8_0,   "k_mpp_mm_q8_0" },
    { T_Q4_0,   "k_mpp_mm_q4_0" },    { T_Q4_1,   "k_mpp_mm_q4_1" },
    { T_Q5_0,   "k_mpp_mm_q5_0" },    { T_Q5_1,   "k_mpp_mm_q5_1" },
    { T_Q2_K,   "k_mpp_mm_q2_K" },    { T_Q3_K,   "k_mpp_mm_q3_K" },
    { T_Q4_K,   "k_mpp_mm_q4_K" },    { T_Q5_K,   "k_mpp_mm_q5_K" },
    { T_Q6_K,   "k_mpp_mm_q6_K" },    { T_IQ4_NL, "k_mpp_mm_iq4_nl" },
    { T_IQ4_XS, "k_mpp_mm_iq4_xs" },  { T_MXFP4,  "k_mpp_mm_mxfp4" },
    { T_NVFP4,  "k_mpp_mm_nvfp4" },   { T_IQ1_S,  "k_mpp_mm_iq1_s" },
    { T_IQ1_M,  "k_mpp_mm_iq1_m" },   { T_IQ2_XXS, "k_mpp_mm_iq2_xxs" },
    { T_IQ2_XS, "k_mpp_mm_iq2_xs" },  { T_IQ2_S,  "k_mpp_mm_iq2_s" },
    { T_IQ3_XXS, "k_mpp_mm_iq3_xxs" }, { T_IQ3_S, "k_mpp_mm_iq3_s" },
};

static const struct { int type; const char *name; } MPP_MM16_KERNELS[] = {
    { T_F32,    "k_mpp_mm16_f32" },     { T_F16,    "k_mpp_mm16_f16" },
    { T_BF16,   "k_mpp_mm16_bf16" },    { T_Q8_0,   "k_mpp_mm16_q8_0" },
    { T_Q4_0,   "k_mpp_mm16_q4_0" },    { T_Q4_1,   "k_mpp_mm16_q4_1" },
    { T_Q5_0,   "k_mpp_mm16_q5_0" },    { T_Q5_1,   "k_mpp_mm16_q5_1" },
    { T_Q2_K,   "k_mpp_mm16_q2_K" },    { T_Q3_K,   "k_mpp_mm16_q3_K" },
    { T_Q4_K,   "k_mpp_mm16_q4_K" },    { T_Q5_K,   "k_mpp_mm16_q5_K" },
    { T_Q6_K,   "k_mpp_mm16_q6_K" },    { T_IQ4_NL, "k_mpp_mm16_iq4_nl" },
    { T_IQ4_XS, "k_mpp_mm16_iq4_xs" },  { T_MXFP4,  "k_mpp_mm16_mxfp4" },
    { T_NVFP4,  "k_mpp_mm16_nvfp4" },   { T_IQ1_S,  "k_mpp_mm16_iq1_s" },
    { T_IQ1_M,  "k_mpp_mm16_iq1_m" },   { T_IQ2_XXS, "k_mpp_mm16_iq2_xxs" },
    { T_IQ2_XS, "k_mpp_mm16_iq2_xs" },  { T_IQ2_S,  "k_mpp_mm16_iq2_s" },
    { T_IQ3_XXS, "k_mpp_mm16_iq3_xxs" }, { T_IQ3_S, "k_mpp_mm16_iq3_s" },
};

static const struct { int type; const char *name; } MPP_MOE_KERNELS[] = {
    { T_F32,    "k_mpp_moe_mm_f32" },     { T_F16,    "k_mpp_moe_mm_f16" },
    { T_BF16,   "k_mpp_moe_mm_bf16" },    { T_Q8_0,   "k_mpp_moe_mm_q8_0" },
    { T_Q4_0,   "k_mpp_moe_mm_q4_0" },    { T_Q4_1,   "k_mpp_moe_mm_q4_1" },
    { T_Q5_0,   "k_mpp_moe_mm_q5_0" },    { T_Q5_1,   "k_mpp_moe_mm_q5_1" },
    { T_Q2_K,   "k_mpp_moe_mm_q2_K" },    { T_Q3_K,   "k_mpp_moe_mm_q3_K" },
    { T_Q4_K,   "k_mpp_moe_mm_q4_K" },    { T_Q5_K,   "k_mpp_moe_mm_q5_K" },
    { T_Q6_K,   "k_mpp_moe_mm_q6_K" },    { T_IQ4_NL, "k_mpp_moe_mm_iq4_nl" },
    { T_IQ4_XS, "k_mpp_moe_mm_iq4_xs" },  { T_MXFP4,  "k_mpp_moe_mm_mxfp4" },
    { T_NVFP4,  "k_mpp_moe_mm_nvfp4" },   { T_IQ2_XXS, "k_mpp_moe_mm_iq2_xxs" },
    { T_IQ2_XS, "k_mpp_moe_mm_iq2_xs" },  { T_IQ2_S,  "k_mpp_moe_mm_iq2_s" },
    { T_IQ3_XXS, "k_mpp_moe_mm_iq3_xxs" }, { T_IQ3_S, "k_mpp_moe_mm_iq3_s" },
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
       KD_MVG_Q5_K, KD_MVG_Q8_0, KD_MVG_Q4_0, KD_MVG_Q2_K, KD_MVG_Q3_K,
       KD_MVG_IQ4_NL, KD_MVG_IQ4_XS, KD_MVG_IQ2_XXS, KD_MVG_IQ2_XS, KD_MVG_IQ2_S,
       KD_MVG_IQ3_XXS, KD_MVG_IQ3_S, KD_MVG_MXFP4, KD_MVG_NVFP4, KD_MVG_BF16, KD_MVG_F16,
       KD_ATTN, KD_ATTN_COOP, KD_ATTN_TILE, KD_ATTN_CHUNK, KD_ATTN_CHUNK_COOP,
       KD_ATTN_CHUNK_GQA, KD_N };
static const char *const kd_name[KD_N] = {
    "k_mvf_q4_0", "k_mvf_q8_0", "k_mvf_q4_K", "k_mvfc_q4_K", "k_mvg_q4_K", "k_mvg_q6_K",
    "k_mvg_q5_K", "k_mvg_q8_0", "k_mvg_q4_0", "k_mvg_q2_K", "k_mvg_q3_K",
    "k_mvg_iq4_nl", "k_mvg_iq4_xs", "k_mvg_iq2_xxs", "k_mvg_iq2_xs", "k_mvg_iq2_s",
    "k_mvg_iq3_xxs", "k_mvg_iq3_s", "k_mvg_mxfp4", "k_mvg_nvfp4", "k_mvg_bf16", "k_mvg_f16",
    "k_attn", "k_attn_coop", "k_attn_tile", "k_attn_chunk", "k_attn_chunk_coop",
    "k_attn_chunk_gqa",
};
static _Atomic unsigned long g_kd[KD_N];
static void kd_count(const gpu_t *g, id<MTLComputePipelineState> p) {
    if (!p) return;
    const id<MTLComputePipelineState> map[KD_N] = {
        g->p_mvf[T_Q4_0], g->p_mvf[T_Q8_0], g->p_mvf[T_Q4_K], g->p_mvfc_q4k,
        g->p_mvg[T_Q4_K], g->p_mvg[T_Q6_K],
        g->p_mvg[T_Q5_K], g->p_mvg[T_Q8_0], g->p_mvg[T_Q4_0], g->p_mvg[T_Q2_K], g->p_mvg[T_Q3_K],
        g->p_mvg[T_IQ4_NL], g->p_mvg[T_IQ4_XS], g->p_mvg[T_IQ2_XXS], g->p_mvg[T_IQ2_XS], g->p_mvg[T_IQ2_S],
        g->p_mvg[T_IQ3_XXS], g->p_mvg[T_IQ3_S], g->p_mvg[T_MXFP4], g->p_mvg[T_NVFP4],
        g->p_mvg[T_BF16], g->p_mvg[T_F16],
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
    if (g->xh_src == y) g->xh_src = nil;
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
#define MV_Q6K_FAST_MIN 1536
// R3.42: a tall Q6_K matrix (an output head: one row per token of
// the vocabulary) takes the narrow-slice kernel below MV_Q6K_FAST_MIN too. The
// 1536 floor was measured on layer matrices; LFM2.5-350M's tied head
// (65,536 x 1,024) spends 6.8 of a token's 10.4 ms on the identity matvec.
#define MV_Q6K_TALL_MIN 32768
#define MV_LEGACY_MVG_MIN 2560
#define MV_LEGACY_TALL_MIN 65536
static bool metal_mvg_for(const gpu_t *g, int type, int n_in, int n_out) {
    if (!metal_mvg_on() || !g->p_mvg[type]) return false;
    int st = metal_mv_state();
    if (st == MV_OFF) return false;
    if (g->q4_fast) return n_in >= 256 && metal_mm_width_ok(type, n_in);
    // Q8_0 and Q4_0 have existing k_mvf_* fast kernels pinned below 2560-wide / 65536-tall
    // (test-q8, test-q40, SmolLM2-135M, test_metal_mv_default); wider flagship shapes take k_mvg_*.
    if (type == T_Q8_0 || type == T_Q4_0) {
        if (n_in < MV_LEGACY_MVG_MIN && n_out < MV_LEGACY_TALL_MIN) return false;
        return st == MV_ALL || (st == MV_Q4_K && g->mv_q4k_default);
    }
    if (type == T_Q4_K) return metal_mv_fast_for(g, T_Q4_K, n_in);
    if (type == T_Q5_K || type == T_Q6_K || type == T_IQ4_XS)
        return st == MV_ALL ||
               (st == MV_Q4_K && g->mv_q4k_default &&
                (n_in >= MV_Q6K_FAST_MIN || n_out >= MV_Q6K_TALL_MIN));
    return st == MV_ALL;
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
    if (metal_device_supports_mpp(dev)) {
        char mpp_why[512] = "";
        g->mpp_lib = mpp_library(dev, mpp_why, sizeof mpp_why);
        if (!g->mpp_lib)
            fprintf(stderr, "gpu: Metal 4 MPP TensorOps library failed (%s) — using Metal 3 fallback\n",
                    mpp_why[0] ? mpp_why : "compile error");
    }
    *lib_out = lib;
    return g;
}

// Mark the tensor storage types present in `m` (plus F32/F16/BF16, which host
// upcasts and adapters may produce) so `metal_make_pipelines` only compiles
// compute pipelines that this model can actually dispatch.
static void metal_collect_used_types(const model_t *m, bool used[METAL_TYPE_SLOTS]) {
    memset(used, 0, sizeof(bool) * METAL_TYPE_SLOTS);
    if (!m || m->gf.n_tensors == 0) {
        for (int t = 0; t < METAL_TYPE_SLOTS; t++) used[t] = true;
        return;
    }
    used[T_F32]  = true;
    used[T_F16]  = true;
    used[T_BF16] = true;
    for (uint64_t i = 0; i < m->gf.n_tensors; i++) {
        uint32_t t = m->gf.tensors[i].type;
        if (t < METAL_TYPE_SLOTS) used[t] = true;
    }
}

// Every compute pipeline the encoders index for `m`, by kernel name.
static void metal_make_pipelines(const model_t *m, gpu_t *g, id<MTLDevice> dev, id<MTLLibrary> lib) {
    bool used[METAL_TYPE_SLOTS];
    metal_collect_used_types(m, used);
    const bool has_moe = !m || m->n_expert > 0;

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
    if (!m || m->deepseek2) {
        g->p_mla_q_naive  = mk_pipeline(dev, lib, @"k_mla_q_naive");
        g->p_mla_kv_naive = mk_pipeline(dev, lib, @"k_mla_kv_naive");
        g->p_mla_pack     = mk_pipeline(dev, lib, @"k_mla_pack");
        g->p_mla_q_absorb = mk_pipeline(dev, lib, @"k_mla_q_absorb");
        g->p_mla_k_absorb = mk_pipeline(dev, lib, @"k_mla_k_absorb");
        g->p_mla_mv_f32 = mk_pipeline(dev, lib, @"k_mla_mv_f32");
        g->p_mla_out_absorb = mk_pipeline(dev, lib, @"k_mla_out_absorb");
    }
    g->p_attn_chunk_gqa = mk_pipeline(dev, lib, @"k_attn_chunk_gqa");
    g->p_attn_chunk   = mk_pipeline(dev, lib, @"k_attn_chunk");
    g->p_attn_comb    = mk_pipeline(dev, lib, @"k_attn_combine");
    g->p_silu         = mk_pipeline(dev, lib, @"k_silu_mul");
    g->p_gelu         = mk_pipeline(dev, lib, @"k_gelu_mul");
    g->p_add          = mk_pipeline(dev, lib, @"k_add");
    g->p_sigmul       = mk_pipeline(dev, lib, @"k_sigmoid_mul");
    g->p_head_sigmul  = mk_pipeline(dev, lib, @"k_head_sigmoid_mul");
    if (!m || m->qwen35 || m->granite_hybrid || m->nemotron_h || g->q4_fast)
        g->p_dn_ring  = mk_pipeline(dev, lib, @"k_dn_ring");
    if (!m || m->qwen35 || g->q4_fast) {
        g->p_dn_conv   = mk_pipeline(dev, lib, @"k_dn_conv");
        g->p_dn_l2norm = mk_pipeline(dev, lib, @"k_dn_l2norm");
        g->p_dn_recur  = mk_pipeline(dev, lib, @"k_dn_recur");
        g->p_dn_gnorm  = mk_pipeline(dev, lib, @"k_dn_gnorm");
        g->p_q35_split = mk_pipeline(dev, lib, @"k_q35_split");
    }
    if (!m || m->granite_hybrid || m->nemotron_h) {
        g->p_m2_conv  = mk_pipeline(dev, lib, @"k_m2_conv");
        g->p_m2_scan  = mk_pipeline(dev, lib, @"k_m2_scan");
        g->p_m2_gnorm = mk_pipeline(dev, lib, @"k_m2_gnorm");
    }
    if (!m || m->lfm2) {
        g->p_lf_conv  = mk_pipeline(dev, lib, @"k_lfm2_conv");
        g->p_lf_ring  = mk_pipeline(dev, lib, @"k_lfm2_ring");
    }
    g->p_relu2        = mk_pipeline(dev, lib, @"k_relu2");
    g->p_xielu        = mk_pipeline(dev, lib, @"k_xielu");
    g->p_gelu_erf     = mk_pipeline(dev, lib, @"k_gelu_erf_mul");
    g->p_scale        = mk_pipeline(dev, lib, @"k_scale");
    g->p_moe_route    = mk_pipeline(dev, lib, @"k_moe_route");
    if (has_moe)
        g->p_moe_route_sg = mk_pipeline(dev, lib, @"k_moe_route_sg");
    g->p_moe_route_replay = mk_pipeline(dev, lib, @"k_moe_route_replay");
    g->p_moe_actmul   = mk_pipeline(dev, lib, @"k_moe_actmul");
    g->p_moe_sum      = mk_pipeline(dev, lib, @"k_moe_sum");
    g->p_trace_copy   = mk_pipeline(dev, lib, @"k_trace_copy_f32");
    g->p_colabsmax    = mk_pipeline(dev, lib, @"k_colabsmax");
    for (size_t i = 0; i < sizeof MM_KERNELS / sizeof *MM_KERNELS; i++)
        if (used[MM_KERNELS[i].type])
            g->p_mm[MM_KERNELS[i].type] =
                mk_pipeline(dev, lib, [NSString stringWithUTF8String:MM_KERNELS[i].name]);
    for (size_t i = 0; i < sizeof(MV_KERNELS) / sizeof(*MV_KERNELS); i++)
        if (used[MV_KERNELS[i].type])
            g->p_mv[MV_KERNELS[i].type] =
                mk_pipeline(dev, lib, [NSString stringWithUTF8String:MV_KERNELS[i].name]);

    // Fast (reassociating) decode matvec, gated by RUNNER_METAL_MV. Only the
    // two types that carry real decode traffic on the models this was measured
    // against; a type with no entry here simply keeps the identity kernel, so
    // the coverage can grow one measured format at a time.
    if (used[T_Q4_0]) g->p_mvf[T_Q4_0]  = mk_pipeline(dev, lib, @"k_mvf_q4_0");
    if (used[T_Q8_0]) g->p_mvf[T_Q8_0]  = mk_pipeline(dev, lib, @"k_mvf_q8_0");
    if (used[T_Q4_K]) g->p_mvf[T_Q4_K]  = mk_pipeline(dev, lib, @"k_mvf_q4_K");
    // the column-inner twins (R3.24 (a)), each admitted only where it gives
    // its one-column kernel's bits on this device
    if (used[T_Q4_K]) g->p_mvfc_q4k     = mk_pipeline(dev, lib, @"k_mvfc_q4_K");
    for (size_t i = 0; i < sizeof MVG_KERNELS / sizeof *MVG_KERNELS; i++)
        if (used[MVG_KERNELS[i].type])
            g->p_mvg[MVG_KERNELS[i].type] =
                mk_pipeline(dev, lib, [NSString stringWithUTF8String:MVG_KERNELS[i].name]);
    if (g->p_mvfc_q4k && !metal_mvc_self_test(dev, g->p_mvf[T_Q4_K], g->p_mvfc_q4k, T_Q4_K, 2, TW_MVFC_Q4K)) {
        [g->p_mvfc_q4k release];
        g->p_mvfc_q4k = nil;
    }
    if (used[T_Q8_0]) g->p_mvc[T_Q8_0]  = mk_pipeline(dev, lib, @"k_mvc_q8_0");
    if (used[T_Q6_K]) g->p_mvc[T_Q6_K]  = mk_pipeline(dev, lib, @"k_mvc_q6_K");
    for (int t = 0; t < METAL_TYPE_SLOTS; t++)
        if (g->p_mvc[t] && !metal_mvc_self_test(dev, g->p_mv[t], g->p_mvc[t], t, 1,
                                                t == T_Q8_0 ? TW_MVC_Q8_0 : TW_MVC_Q6K)) {
            [g->p_mvc[t] release];
            g->p_mvc[t] = nil;
        }
    if (used[T_Q6_K]) g->p_mv2[T_Q6_K]  = mk_pipeline(dev, lib, @"k_mv2_q6_K");
    if (g->p_mv2[T_Q6_K] && !metal_mv2_self_test(dev, g->p_mv[T_Q6_K], g->p_mv2[T_Q6_K])) {
        [g->p_mv2[T_Q6_K] release];
        g->p_mv2[T_Q6_K] = nil;
    }
    if (has_moe) {
        for (size_t i = 0; i < sizeof MOE_MV_KERNELS / sizeof *MOE_MV_KERNELS; i++)
            if (used[MOE_MV_KERNELS[i].type])
                g->p_moe_mv[MOE_MV_KERNELS[i].type] =
                    mk_pipeline(dev, lib, [NSString stringWithUTF8String:MOE_MV_KERNELS[i].name]);
    }
    g->p_rope_store       = mk_pipeline(dev, lib, @"k_rope_store");
    if (used[T_Q8_0]) g->p_attn_front_q8    = mk_pipeline(dev, lib, @"k_attn_front_q8_0");
    if (used[T_Q4_0]) g->p_attn_front_q40   = mk_pipeline(dev, lib, @"k_attn_front_q4_0");
    if (used[T_Q4_K]) g->p_attn_front_q4k   = mk_pipeline(dev, lib, @"k_attn_front_q4_k");
    if (used[T_Q6_K]) g->p_attn_front_q6k   = mk_pipeline(dev, lib, @"k_attn_front_q6_k");
    if (used[T_Q4_K] && used[T_Q6_K]) g->p_attn_front_q4k6 = mk_pipeline(dev, lib, @"k_attn_front_q4k_q6k");
    g->p_add_rmsnorm      = mk_pipeline(dev, lib, @"k_add_rmsnorm");
    g->p_post_add_rmsnorm = mk_pipeline(dev, lib, @"k_postnorm_add_rmsnorm");
    if (used[T_Q5_K]) g->p_ffn_gua_q5k      = mk_pipeline(dev, lib, @"k_ffn_gua_q5_K");
    if (used[T_Q6_K]) g->p_ffn_gua_q6k      = mk_pipeline(dev, lib, @"k_ffn_gua_q6_K");
    if (used[T_Q5_K] && used[T_Q6_K]) {
        g->p_ffn_gua_q5k_q6k  = mk_pipeline(dev, lib, @"k_ffn_gua_q5k_q6k");
        g->p_ffn_gua_q6k_q5k  = mk_pipeline(dev, lib, @"k_ffn_gua_q6k_q5k");
    }
    if (used[T_Q4_K]) g->p_ffn_gua_q4k      = mk_pipeline(dev, lib, @"k_ffn_gua_q4_K");
    g->p_layernorm        = mk_pipeline(dev, lib, @"k_layernorm");
    g->p_add_layernorm    = mk_pipeline(dev, lib, @"k_add_layernorm");
    if (has_moe) {
        for (size_t i = 0; i < sizeof MOE_GUA_KERNELS / sizeof *MOE_GUA_KERNELS; i++)
            if (used[MOE_GUA_KERNELS[i].type])
                g->p_moe_gua[MOE_GUA_KERNELS[i].type] =
                    mk_pipeline(dev, lib, [NSString stringWithUTF8String:MOE_GUA_KERNELS[i].name]);
        for (size_t i = 0; i < sizeof MOE_MVG_KERNELS / sizeof *MOE_MVG_KERNELS; i++)
            if (used[MOE_MVG_KERNELS[i].type])
                g->p_moe_mvg[MOE_MVG_KERNELS[i].type] =
                    mk_pipeline(dev, lib, [NSString stringWithUTF8String:MOE_MVG_KERNELS[i].name]);
        for (size_t i = 0; i < sizeof MOE_GUAG_KERNELS / sizeof *MOE_GUAG_KERNELS; i++)
            if (used[MOE_GUAG_KERNELS[i].type])
                g->p_moe_guag[MOE_GUAG_KERNELS[i].type] =
                    mk_pipeline(dev, lib, [NSString stringWithUTF8String:MOE_GUAG_KERNELS[i].name]);
        for (size_t i = 0; i < sizeof MOE_MVG_GRP_KERNELS / sizeof *MOE_MVG_GRP_KERNELS; i++)
            if (used[MOE_MVG_GRP_KERNELS[i].type])
                g->p_moe_mvg_grp[MOE_MVG_GRP_KERNELS[i].type] =
                    mk_pipeline(dev, lib, [NSString stringWithUTF8String:MOE_MVG_GRP_KERNELS[i].name]);
        for (size_t i = 0; i < sizeof MOE_GUAG_GRP_KERNELS / sizeof *MOE_GUAG_GRP_KERNELS; i++)
            if (used[MOE_GUAG_GRP_KERNELS[i].type])
                g->p_moe_guag_grp[MOE_GUAG_GRP_KERNELS[i].type] =
                    mk_pipeline(dev, lib, [NSString stringWithUTF8String:MOE_GUAG_GRP_KERNELS[i].name]);
        if (used[T_Q2_K] && used[T_Q4_K])
            g->p_moe_guag_q2k_q4k = mk_pipeline(dev, lib, @"k_moe_guag_q2k_q4k");
    }
    g->p_mvg_f32          = mk_pipeline(dev, lib, @"k_mvg_f32");
    if (!m || m->qwen35 || g->q4_fast) {
        g->p_dn_recur4        = mk_pipeline(dev, lib, @"k_dn_recur4");
        g->p_dn_conv_ring_l2  = mk_pipeline(dev, lib, @"k_dn_conv_ring_l2");
        g->p_dn_conv_keep     = mk_pipeline(dev, lib, @"k_dn_conv_keep");
        g->p_dn_recur4_keep   = mk_pipeline(dev, lib, @"k_dn_recur4_keep");
    }
    if (has_moe)
        g->p_moe_sum_sh       = mk_pipeline(dev, lib, @"k_moe_sum_sh");
    if (!m || g->q4_fast) {
        g->p_hc_embed_init    = mk_pipeline(dev, lib, @"k_hc_embed_init");
        g->p_silu_scale       = mk_pipeline(dev, lib, @"k_silu_scale");
        g->p_hc_gate_mean     = mk_pipeline(dev, lib, @"k_hc_gate_mean");
        g->p_hc_combine       = mk_pipeline(dev, lib, @"k_hc_combine");
        g->p_hc_combine_rmsnorm = mk_pipeline(dev, lib, @"k_hc_combine_rmsnorm");
        if (!m || used[T_Q6_K]) g->p_hc_up_q6k  = mk_pipeline(dev, lib, @"k_hc_up_gate_mean_q6_K");
        if (!m || used[T_Q8_0]) g->p_hc_up_q8_0 = mk_pipeline(dev, lib, @"k_hc_up_gate_mean_q8_0");
        g->p_ple4_gate        = mk_pipeline(dev, lib, @"k_ple4_gate_bcast");
        g->p_ple4_conv        = mk_pipeline(dev, lib, @"k_ple4_conv_add");
        g->p_ple4_slide       = mk_pipeline(dev, lib, @"k_ple4_hist_slide");
        g->p_qsa_store        = mk_pipeline(dev, lib, @"k_qsa_store_kraw");
        g->p_qsa_kgroup       = mk_pipeline(dev, lib, @"k_qsa_kgroup");
        g->p_qsa_score        = mk_pipeline(dev, lib, @"k_qsa_score");
        g->p_qsa_select       = mk_pipeline(dev, lib, @"k_qsa_select");
        g->p_attn_qsa         = mk_pipeline(dev, lib, @"k_attn_qsa");
    }
    if (has_moe) {
        g->p_moe_group                                = mk_pipeline(dev, lib, @"k_moe_group");
        if (used[T_Q8_0])  g->p_moe_mm[T_Q8_0]        = mk_pipeline(dev, lib, @"k_moe_mm_q8_0");
        if (used[T_MXFP4]) g->p_moe_mm[T_MXFP4]       = mk_pipeline(dev, lib, @"k_moe_mm_mxfp4");
        if (used[T_F32])   g->p_moe_mm[T_F32]         = mk_pipeline(dev, lib, @"k_moe_mm_f32");
        if (used[T_F16])   g->p_moe_mm[T_F16]         = mk_pipeline(dev, lib, @"k_moe_mm_f16");
        if (used[T_Q4_0])  g->p_moe_mm[T_Q4_0]        = mk_pipeline(dev, lib, @"k_moe_mm_q4_0");
        if (used[T_Q4_1])  g->p_moe_mm[T_Q4_1]        = mk_pipeline(dev, lib, @"k_moe_mm_q4_1");
        if (used[T_Q5_0])  g->p_moe_mm[T_Q5_0]        = mk_pipeline(dev, lib, @"k_moe_mm_q5_0");
        if (used[T_Q5_1])  g->p_moe_mm[T_Q5_1]        = mk_pipeline(dev, lib, @"k_moe_mm_q5_1");
        if (used[T_Q2_K])  g->p_moe_mm[T_Q2_K]        = mk_pipeline(dev, lib, @"k_moe_mm_q2_K");
        if (used[T_Q3_K])  g->p_moe_mm[T_Q3_K]        = mk_pipeline(dev, lib, @"k_moe_mm_q3_K");
        if (used[T_Q4_K])  g->p_moe_mm[T_Q4_K]        = mk_pipeline(dev, lib, @"k_moe_mm_q4_K");
        if (used[T_Q6_K])  g->p_moe_mm[T_Q6_K]        = mk_pipeline(dev, lib, @"k_moe_mm_q6_K");
        if (used[T_Q8_0])  g->p_moe_mmh[T_Q8_0]       = mk_pipeline(dev, lib, @"k_moe_mmh_q8_0");
        if (used[T_MXFP4]) g->p_moe_mmh[T_MXFP4]      = mk_pipeline(dev, lib, @"k_moe_mmh_mxfp4");
    }
    if (g->mpp_lib) {
        g->p_mpp_pack_xh        = mk_pipeline(dev, g->mpp_lib, @"k_mpp_pack_xh");
        g->p_mpp_mm128_f16_dir  = mk_pipeline(dev, g->mpp_lib, @"k_mpp_mm128_f16_direct");
        g->p_mpp_mm_f16_dir     = mk_pipeline(dev, g->mpp_lib, @"k_mpp_mm_f16_direct");
        if (has_moe)
            g->p_mpp_moe_tiles  = mk_pipeline(dev, g->mpp_lib, @"k_mpp_moe_tiles");
        g->p_mpp_fa[0]          = mk_pipeline(dev, g->mpp_lib, @"k_mpp_fa_dk64");
        g->p_mpp_fa[1]          = mk_pipeline(dev, g->mpp_lib, @"k_mpp_fa_dk128");
        g->p_mpp_fa[2]          = mk_pipeline(dev, g->mpp_lib, @"k_mpp_fa_dk256");
        for (size_t i = 0; i < sizeof MPP_MM128_KERNELS / sizeof *MPP_MM128_KERNELS; i++)
            if (used[MPP_MM128_KERNELS[i].type])
                g->p_mpp_mm128[MPP_MM128_KERNELS[i].type] =
                    mk_pipeline(dev, g->mpp_lib, [NSString stringWithUTF8String:MPP_MM128_KERNELS[i].name]);
        for (size_t i = 0; i < sizeof MPP_MM_KERNELS / sizeof *MPP_MM_KERNELS; i++)
            if (used[MPP_MM_KERNELS[i].type])
                g->p_mpp_mm[MPP_MM_KERNELS[i].type] =
                    mk_pipeline(dev, g->mpp_lib, [NSString stringWithUTF8String:MPP_MM_KERNELS[i].name]);
        for (size_t i = 0; i < sizeof MPP_MM16_KERNELS / sizeof *MPP_MM16_KERNELS; i++)
            if (used[MPP_MM16_KERNELS[i].type])
                g->p_mpp_mm16[MPP_MM16_KERNELS[i].type] =
                    mk_pipeline(dev, g->mpp_lib, [NSString stringWithUTF8String:MPP_MM16_KERNELS[i].name]);
        if (has_moe) {
            for (size_t i = 0; i < sizeof MPP_MOE_KERNELS / sizeof *MPP_MOE_KERNELS; i++)
                if (used[MPP_MOE_KERNELS[i].type])
                    g->p_mpp_moe_mm[MPP_MOE_KERNELS[i].type] =
                        mk_pipeline(dev, g->mpp_lib, [NSString stringWithUTF8String:MPP_MOE_KERNELS[i].name]);
        }
    }
}

// Every pipeline the admitted types in `m` need exists.
static bool metal_check_pipelines(model_t *m, gpu_t *g) {
    bool used[METAL_TYPE_SLOTS];
    metal_collect_used_types(m, used);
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
        if (!used[t]) continue;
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
    g->out_norm = m->hyper_conn ? new_shared_buf(dev, 4)
                : g->layernorm  ? norm_pair_buf(dev, m->out_norm_w, m->out_norm_b, m->n_embd)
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
                    (ly->skip_mixer || m->post_norm_only || m->hyper_conn) ? LC_IF_PRESENT : LC_REQUIRED) &&
                 LC(ffn_norm, ly->ffn_norm_w, m->n_embd,
                    (ly->skip_ffn || m->post_norm_only || m->hyper_conn) ? LC_IF_PRESENT : LC_REQUIRED);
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
    metal_make_pipelines(m, g, dev, lib);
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
    if (@available(macOS 15.0, *)) {
        if (g->n_wbuf > 0 && [dev respondsToSelector:@selector(newResidencySetWithDescriptor:error:)]) {
            MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
            rsd.initialCapacity = (NSUInteger)g->n_wbuf;
            NSError *rerr = nil;
            id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsd error:&rerr];
            [rsd release];
            if (rs) {
                for (int i = 0; i < g->n_wbuf; i++) [rs addAllocation:g->wbuf[i]];
                [rs commit];
                [rs requestResidency];
                [g->queue addResidencySet:rs];
                g->rset = rs;
            }
        }
    }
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
    if (g->xh_src == y) g->xh_src = nil;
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
    if (g->xh_src == x || g->xh_src == y) g->xh_src = nil;
}

static void enc_post_add_xnorm(gpu_t *g, id<MTLComputeCommandEncoder> e,
                               id<MTLBuffer> x, id<MTLBuffer> d,
                               id<MTLBuffer> y, id<MTLBuffer> pw, id<MTLBuffer> nw,
                               int n, float post_eps, float next_eps) {
    struct { int n; float post_eps, next_eps; } a = { n, post_eps, next_eps };
    [e setComputePipelineState:g->p_post_add_rmsnorm];
    [e setBuffer:x offset:0 atIndex:0];
    [e setBuffer:d offset:0 atIndex:1];
    [e setBuffer:y offset:0 atIndex:2];
    [e setBuffer:pw offset:0 atIndex:3];
    [e setBuffer:nw offset:0 atIndex:4];
    [e setBytes:&a length:sizeof(a) atIndex:5];
    g_disp.rmsnorm++;
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (g->xh_src == x || g->xh_src == y) g->xh_src = nil;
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
    g->xh_src = nil;
    return true;
}

static bool metal_ensure_xh(gpu_t *g, int n_in, int n_col) {
    if (!metal_ensure_xsc(g, n_col)) return false;
    size_t need = (size_t)n_col * (size_t)n_in;
    if (need < 4096) need = 4096;
    if (g->xh && need <= g->xh_cap) return true;
    if (need > SIZE_MAX / sizeof(uint16_t)) return false;
    id<MTLBuffer> nb = [g->dev newBufferWithLength:need * sizeof(uint16_t)
                                           options:MTLResourceStorageModeShared];
    if (!metal_buffer_ok(nb)) { [nb release]; return false; }
    if (g->xh) [g->xh release];
    g->xh = nb;
    g->xh_cap = need;
    g->xh_src = nil;
    return true;
}

static inline void enc_mem_barrier(const gpu_t *g, id<MTLComputeCommandEncoder> e) {
    if (g->conc_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static bool enc_mpp_pack_xh(gpu_t *g, id<MTLComputeCommandEncoder> e,
                            id<MTLBuffer> x, NSUInteger x_off,
                            int n_in, int n_col, int x_stride) {
    if (!g->p_mpp_pack_xh || !metal_ensure_xh(g, n_in, n_col)) return false;
    if (g->xh_src == x && g->xh_off == x_off && g->xh_nin == n_in &&
        g->xh_ncol == n_col && g->xh_xs == x_stride)
        return true;
    [e setComputePipelineState:g->p_mpp_pack_xh];
    [e setBuffer:x offset:x_off atIndex:0];
    [e setBuffer:g->xh offset:0 atIndex:1];
    [e setBuffer:g->xsc offset:0 atIndex:2];
    [e setBytes:&n_in length:sizeof n_in atIndex:3];
    [e setBytes:&x_stride length:sizeof x_stride atIndex:4];
    [e setBytes:&n_col length:sizeof n_col atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n_col, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_mem_barrier(g, e);
    g->xh_src = x;
    g->xh_off = x_off;
    g->xh_nin = n_in;
    g->xh_ncol = n_col;
    g->xh_xs = x_stride;
    return true;
}

static bool enc_mm_tiles_scaled(gpu_t *g, id<MTLComputeCommandEncoder> e,
                                gguf_tensor *w, id<MTLBuffer> x, NSUInteger x_off,
                                id<MTLBuffer> y, NSUInteger y_off,
                                int n_in, int n_out, id<MTLBuffer> bias,
                                int n_col, int x_stride, int y_stride, float w_scale);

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
    if (n_col > 3 && !(m && m->spec_exact) && g->mpp_lib &&
        enc_mm_tiles_scaled(g, e, w, x, x_off, y, y_off, n_in, n_out, bias,
                            n_col, x_stride, y_stride, w->scale))
        return;
    enc_mv_n_raw(g, e, m, w, x, x_off, y, y_off, n_in, n_out, nil, n_col, x_stride, y_stride);
    enc_mem_barrier(g, e);
    enc_scale_n(g, e, y, y_off, n_out, w->scale, n_col, y_stride);
    if (bias) {
        enc_mem_barrier(g, e);
        enc_elem_n(g, e, g->p_add, y, y_off, bias, 0, n_out, n_col, y_stride, 0);
    }
}

static void enc_mv_n_raw(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                         gguf_tensor *w, id<MTLBuffer> x, NSUInteger x_off,
                         id<MTLBuffer> y, NSUInteger y_off,
                         int n_in, int n_out, id<MTLBuffer> bias,
                         int n_col, int x_stride, int y_stride) {
    if (m && m->spec_exact) {
        enc_mv_cols(g, e, w, x, x_off, y, y_off, n_in, n_out, bias,
                    n_col, x_stride, y_stride, g_mm_state != 0);
        return;
    }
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
                n_col, x_stride, y_stride, n_col == 1 && g_mm_state != 0);
}

// The GEMM tiles of enc_mv_n: the Metal 4 tensor GEMM where it admitted the
// weight type, else the simdgroup tile. Returns false, encoding nothing, when
// neither takes this weight and shape. Tolerance-class against the matvec (a
// different summation order), so the decode microbatch reaches it only under
// its opt-in (metal_batch_tiles_on).
typedef struct {
    int      n_in, n_out, n_col;
    uint64_t w_off;
    int      has_bias, y_stride;
    float    w_scale;
    int      pad0;
} mpp_mm_args;

static bool enc_mm_tiles_scaled(gpu_t *g, id<MTLComputeCommandEncoder> e,
                                gguf_tensor *w, id<MTLBuffer> x, NSUInteger x_off,
                                id<MTLBuffer> y, NSUInteger y_off,
                                int n_in, int n_out, id<MTLBuffer> bias,
                                int n_col, int x_stride, int y_stride, float w_scale) {
    if (metal_mm_on() && metal_mm_width_ok(w->type, n_in)) {
        bool small_n = n_col < 24;
        bool wide_n  = n_col >= 64;
        id<MTLComputePipelineState> mp = small_n ? g->p_mpp_mm16[w->type]
                                       : wide_n  ? ((w->type == T_F16 && g->p_mpp_mm128_f16_dir)
                                                       ? g->p_mpp_mm128_f16_dir : g->p_mpp_mm128[w->type])
                                                 : ((w->type == T_F16 && g->p_mpp_mm_f16_dir)
                                                       ? g->p_mpp_mm_f16_dir : g->p_mpp_mm[w->type]);
        if (mp && enc_mpp_pack_xh(g, e, x, x_off, n_in, n_col, x_stride)) {
            [e setComputePipelineState:mp];
            mpp_mm_args ma = { n_in, n_out, n_col,
                               metal_bind_weights(g, e, (uint64_t)(uintptr_t)w->data, w->nbytes),
                               bias != nil, y_stride, w_scale, 0 };
            [e setBuffer:g->xh offset:0 atIndex:1];
            [e setBuffer:y offset:y_off atIndex:2];
            [e setBytes:&ma length:sizeof(ma) atIndex:3];
            [e setBuffer:bias ? bias : g->dummy offset:0 atIndex:4];
            [e setBuffer:g->xsc offset:0 atIndex:5];
            int tm = (small_n || wide_n) ? 32 : 64;
            int tn = small_n ? 16 : (wide_n ? 128 : 32);
            int nt = small_n ? 64 : 128;
            g_disp.mm++;
            count_tc_dispatch(w->type);
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + tm - 1) / tm),
                                                (NSUInteger)((n_col + tn - 1) / tn), 1)
              threadsPerThreadgroup:MTLSizeMake((NSUInteger)nt, 1, 1)];
            if (g->xh_src == y) g->xh_src = nil;
            return true;
        }
    }
    if (w_scale != 1.0f) return false;
    // Tiled GEMM when this is a real batch, a kernel exists for the weight
    // type and the input is a width the tile steps whole (metal_mm_width_ok).
    if (!g->conc_enc && metal_mm_on() && g->p_mm[w->type] && metal_mm_width_ok(w->type, n_in) &&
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
        enum { MM_TILE_M = 64, MM_TILE_N = 32 };
        g_disp.mm++;
        count_tc_dispatch(w->type);
        [e dispatchThreadgroups:MTLSizeMake((n_out + MM_TILE_M - 1) / MM_TILE_M,
                                            (n_col + MM_TILE_N - 1) / MM_TILE_N, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (g->xh_src == y) g->xh_src = nil;
        return true;
    }
    return false;
}

static bool enc_mm_tiles(gpu_t *g, id<MTLComputeCommandEncoder> e,
                         gguf_tensor *w, id<MTLBuffer> x, NSUInteger x_off,
                         id<MTLBuffer> y, NSUInteger y_off,
                         int n_in, int n_out, id<MTLBuffer> bias,
                         int n_col, int x_stride, int y_stride) {
    return enc_mm_tiles_scaled(g, e, w, x, x_off, y, y_off, n_in, n_out,
                               bias, n_col, x_stride, y_stride, 1.0f);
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
    int nt_mv = 128;
    int tg_rows_override = 0;
    if (decode && g->q4_fast && w->type == T_F32 && g->p_mvg_f32 &&
        metal_mvg_on() && metal_mv_state() != MV_OFF && (n_in & 7) == 0 && n_in >= 256) {
        mv = g->p_mvg_f32;
        if (n_out >= 1024) {
            rows_sg = 4;
            nt_mv = 128;
        } else {
            tg_rows_override = 2;
            nt_mv = 128;
        }
        g_mv_dispatches++;
        g_disp.mvf++;
    } else if (decode && metal_mvg_for(g, w->type, n_in, n_out)) {
        mv = g->p_mvg[w->type];
        if (w->type == T_Q4_K || w->type == T_Q5_K || w->type == T_Q6_K) {
            if (n_col > 1 && a.col_tile > 8) a.col_tile = col_tile = 8;
            rows_sg = 2;
            nt_mv = (n_out < 1024) ? 32 : 64;
        } else if (w->type == T_Q8_0 || (w->type == T_BF16 && (n_in & 3) == 0)) {
            if (n_out >= 1024) {
                rows_sg = 4;
                nt_mv = 128;
                if (w->type == T_Q8_0 && n_col > 1 && a.col_tile > 8) a.col_tile = col_tile = 8;
            } else {
                tg_rows_override = 2;
                nt_mv = 128;
            }
        } else {
            rows_sg = 4;   // MVG_NR; several columns walk the one-column arithmetic
        }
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
    int tg_rows = tg_rows_override > 0 ? tg_rows_override : (nt_mv / 32) * rows_sg;
    [e dispatchThreadgroups:MTLSizeMake((n_out + tg_rows - 1) / tg_rows,
                                        (n_col + col_tile - 1) / col_tile, 1)
      threadsPerThreadgroup:MTLSizeMake((NSUInteger)nt_mv, 1, 1)];
    if (g->xh_src == y) g->xh_src = nil;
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
    if (g->xh_src == a) g->xh_src = nil;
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
    if (g->xh_src == x) g->xh_src = nil;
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
    if (g->xh_src == x) g->xh_src = nil;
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
    bool use_sg = !g->replay_tab && g->p_moe_route_sg && ne <= 512 &&
                  (g->moe_gating == 1 || metal_mm_on() || metal_mv_state() != MV_OFF);
    [e setComputePipelineState:g->replay_tab ? g->p_moe_route_replay
                             : use_sg ? g->p_moe_route_sg : g->p_moe_route];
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
    if (use_sg)
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)tokens, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    else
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
    bool use_mvg = g->p_moe_mvg[base->type] && metal_mvg_on() &&
                   metal_mm_width_ok(base->type, n_in) &&
                   (metal_mv_state() == MV_ALL ||
                    (metal_mv_state() == MV_Q4_K && n_in >= 512));
    [e setComputePipelineState:use_mvg ? g->p_moe_mvg[base->type] : g->p_moe_mv[base->type]];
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
    int tg_rows = use_mvg ? 16 : 4;
    [e dispatchThreadgroups:MTLSizeMake((n_out + tg_rows - 1) / tg_rows, nslots, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (g->xh_src == y) g->xh_src = nil;
}

static void enc_moe_mv_grp(gpu_t *g, id<MTLComputeCommandEncoder> e,
                           gguf_tensor *base, uint64_t estride,
                           id<MTLBuffer> x, NSUInteger x_off,
                           id<MTLBuffer> y, NSUInteger y_off,
                           int n_in, int n_out, int nslots, int xs, int ys,
                           id<MTLBuffer> bias, int bias_stride,
                           int slots_per_token, int ne) {
    [e setComputePipelineState:g->p_moe_mvg_grp[base->type]];
    moe_args a = { n_in, n_out,
                   metal_bind_weights(g, e,
                       (uint64_t)(uintptr_t)base->data,
                       base->nbytes),
                   estride, xs, ys, bias != nil, bias_stride,
                   slots_per_token, nslots };
    NSUInteger act_off = (NSUInteger)(ne + 1) * sizeof(int);
    int max_act = nslots < ne ? nslots : ne;
    [e setBuffer:x offset:x_off atIndex:1];
    [e setBuffer:y offset:y_off atIndex:2];
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:g->moe_eoff offset:0 atIndex:4];
    [e setBuffer:g->moe_colmap offset:0 atIndex:5];
    [e setBuffer:bias ? bias : g->dummy offset:0 atIndex:6];
    [e setBuffer:g->moe_eoff offset:act_off atIndex:7];
    g_disp.moe++;
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + 7) / 8), (NSUInteger)max_act, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    if (g->xh_src == y) g->xh_src = nil;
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
static bool metal_ensure_moe_tiles(gpu_t *g, int ne, int nslots) {
    size_t need = 1 + 3 * ((size_t)(nslots / 32) + (size_t)ne + 2);
    if (need < 1024) need = 1024;
    if (g->moe_tiles && need <= g->moe_tiles_cap) return true;
    id<MTLBuffer> nb = [g->dev newBufferWithLength:need * sizeof(uint32_t)
                                           options:MTLResourceStorageModeShared];
    if (!metal_buffer_ok(nb)) { [nb release]; return false; }
    if (g->moe_tiles) [g->moe_tiles release];
    g->moe_tiles = nb;
    g->moe_tiles_cap = need;
    return true;
}

typedef struct { id<MTLComputePipelineState> pso; bool half; bool mpp; } moe_mm_route;

static moe_mm_route moe_mm_pick(gpu_t *g, int mm_mode, uint32_t type, int n_in,
                                int nslots, int slots_per_token, int ne) {
    moe_mm_route r = { nil, false, false };
    if (!mm_mode || !metal_mm_width_ok(type, n_in)) return r;
    int xrows = moe_xrows(nslots, slots_per_token);
    if (metal_mm_on() && g->p_mpp_moe_mm[type] && g->p_mpp_moe_tiles && ne <= 512 &&
        metal_ensure_xh(g, n_in, xrows) && metal_ensure_moe_tiles(g, ne, nslots)) {
        r.pso = g->p_mpp_moe_mm[type];
        r.half = true;
        r.mpp = true;
        return r;
    }
    if (mm_mode == 2) {
        if (!g->p_moe_mmh[type]) return r;
        if (metal_ensure_xsc(g, xrows)) {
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
    (void)m;
    enum { MM_TILE_M = 64, MM_TILE_N = 32 };   // mirrors MM_TM/MM_TN
    int xrows = moe_xrows(nslots, slots_per_token);
    if (r.mpp && enc_mpp_pack_xh(g, e, x, 0, n_in, xrows, xs)) {
        struct {
            int      n_in, n_out;
            uint64_t w_off, estride;
            int      y_stride, has_bias, bias_stride, slots_per_token;
            int      has_escale;
            float    w_scale;
        } ma = {
            n_in, n_out,
            0, estride, ys, bias != nil, bias_stride, slots_per_token,
            0, base->scale };
        [e setComputePipelineState:r.pso];
        ma.w_off = metal_bind_weights(g, e, (uint64_t)(uintptr_t)base->data, base->nbytes);
        [e setBuffer:g->xh offset:0 atIndex:1];
        [e setBuffer:y offset:0 atIndex:2];
        [e setBytes:&ma length:sizeof(ma) atIndex:3];
        [e setBuffer:bias ? bias : g->dummy offset:0 atIndex:4];
        [e setBuffer:g->moe_colmap offset:0 atIndex:5];
        [e setBuffer:g->moe_tiles offset:0 atIndex:6];
        [e setBuffer:g->xsc offset:0 atIndex:7];
        [e setBuffer:g->dummy offset:0 atIndex:8];
        int max_active_ex = ne < nslots ? ne : nslots;
        int tiles_max = (nslots + 31 * max_active_ex) / MM_TILE_N;
        if (tiles_max < 1) tiles_max = 1;
        g_disp.moe++;
        count_tc_dispatch(base->type);
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)tiles_max,
                                            (NSUInteger)((n_out + MM_TILE_M - 1) / MM_TILE_M), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (g->xh_src == y) g->xh_src = nil;
        return;
    }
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
    if (g->xh_src == y) g->xh_src = nil;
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
    if (g->xh_src == gbuf) g->xh_src = nil;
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
    if (g->xh_src == out) g->xh_src = nil;
}

static void enc_moe_sum_sh(gpu_t *g, id<MTLComputeCommandEncoder> e,
                           id<MTLBuffer> out, NSUInteger out_off,
                           id<MTLBuffer> sh, NSUInteger sh_off,
                           int n, int nslots, int es, id<MTLBuffer> dscale,
                           NSUInteger sel_off, int tokens, int out_stride,
                           int fuse_add) {
    int has_dscale = dscale != nil;
    [e setComputePipelineState:g->p_moe_sum_sh];
    [e setBuffer:out offset:out_off atIndex:0];
    [e setBuffer:g->moe_eout offset:0 atIndex:1];
    [e setBuffer:g->moe_selw offset:sel_off atIndex:2];
    [e setBuffer:dscale ? dscale : g->dummy offset:0 atIndex:3];
    [e setBuffer:g->moe_sel offset:sel_off atIndex:4];
    [e setBuffer:sh offset:sh_off atIndex:5];
    [e setBytes:&n length:4 atIndex:6];
    [e setBytes:&nslots length:4 atIndex:7];
    [e setBytes:&es length:4 atIndex:8];
    [e setBytes:&has_dscale length:4 atIndex:9];
    [e setBytes:&tokens length:4 atIndex:10];
    [e setBytes:&out_stride length:4 atIndex:11];
    [e setBytes:&fuse_add length:4 atIndex:12];
    g_disp.moe++;
    [e dispatchThreads:MTLSizeMake(n, tokens, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (g->xh_src == out) g->xh_src = nil;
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
bool gpu_train_res_dx_pull(model_t *mm, float *dx, int T) { (void)mm; (void)dx; (void)T; return false; }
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

static bool metal_nan_trace(void);
static int  metal_nan_stage(void);
static void dflash_enc_model_capture(model_t *m, id<MTLComputeCommandEncoder> e,
                                     id<MTLBuffer> src, NSUInteger src_off,
                                     int layer_id, int pos, int n_rows, int src_stride);

static bool metal_verify_exact_ok(gpu_t *g, model_t *m, int n, bool partial) {
    if (!g || !m || !m->spec_exact || n <= 1) return false;
    if (g->lora_a || m->lora || metal_nan_trace() || metal_nan_stage() > 0) return false;
    if (model_kv_ring_active(m)) return false;
    int n_gpu_layers = partial ? m->gpu_layers : m->n_layer;
    for (int l = 0; l < n_gpu_layers; l++) {
        const layer_t *ly = &m->layers[l];
        if (ly->recurrent || ly->moe_gemma) return false;
        if (metal_fuse_on() && !ly->skip_mixer && !m->attn_temp_all && !m->deepseek2 &&
            metal_front_pipe(g, m, l) != nil)
            return false;
    }
    return true;
}

static float *metal_forward_rows(model_t *m, const int32_t *tokens, int n, int pos,
                                 bool partial) {
    gpu_t *g = (gpu_t *)m->gpu;
    if (metal_verify_exact_ok(g, m, n, partial)) {
        float *lg = gpu_forward_native_batch(m, tokens, n, pos);
        if (!lg) return NULL;
        g_exact_verify_tiles += (unsigned long)n;
        metal_mtp_save_rows(g, m, 0, n);
        if (partial || (m->want_hidden && !m->hyper_conn))
            metal_handoff_boundary(m, n);
        return lg;
    }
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
    int mm_mode = (n > 1 && !m->spec_exact) ? metal_moe_mm_on() : 0;
    // per tensor (moe_mm_pick): its type has a kernel, its input is a width
    // the tile steps whole (gate and up read n_embd, down reads the expert
    // width), and a half-staged tile has its scale buffer
    moe_mm_route gate_mm = gateless ? (moe_mm_route){ 0 }
                                    : moe_mm_pick(g, mm_mode, ly->ffn_gate_exps->type, n_embd, slots, used, ly->n_expert),
                 up_mm   = moe_mm_pick(g, mm_mode, ly->ffn_up_exps->type, n_embd,
                                       slots, used, ly->n_expert),
                 down_mm = moe_mm_pick(g, mm_mode, ly->ffn_down_exps->type, nff,
                                       slots, 0, ly->n_expert);
    bool mm = gate_mm.pso || up_mm.pso || down_mm.pso;
    if (mm) {
        static _Atomic bool announced;   // any slot may get here first (compat.h)
        if (plat_once(&announced)) {
            fprintf(stderr, "gpu: MoE grouped-MMA prefill kernels on "
                    "(%s-staged, RUNNER_METAL_MOE_MM)\n",
                    gate_mm.half || up_mm.half || down_mm.half ? "half" : "f32");
        }
        enc_moe_group(g, e, ly->n_expert, slots, sel_off);
        enc_mem_barrier(g, e);
        if (gate_mm.mpp || up_mm.mpp || down_mm.mpp) {
            int ne_l = ly->n_expert;
            [e setComputePipelineState:g->p_mpp_moe_tiles];
            [e setBuffer:g->moe_eoff offset:0 atIndex:0];
            [e setBuffer:g->moe_tiles offset:0 atIndex:1];
            [e setBytes:&ne_l length:4 atIndex:2];
            g_disp.moe++;
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_mem_barrier(g, e);
        }
    }
    // Decode fusion F3: gate-mv + up-mv + actmul in ONE dispatch per layer
    // (budget: -2 x n_layer per token). Same dot bodies, same bias points,
    // same activation code — byte identity is the gate. Needs gate and up
    // to share a quant type and to resolve inside one weight wrap.
    bool same_gu = ly->ffn_gate_exps && ly->ffn_gate_exps->type == ly->ffn_up_exps->type;
    bool mix_q2k_q4k = ly->ffn_gate_exps &&
                       ly->ffn_gate_exps->type == T_Q2_K && ly->ffn_up_exps->type == T_Q4_K &&
                       g->p_moe_guag_q2k_q4k && metal_mvg_on() &&
                       metal_mm_width_ok(T_Q2_K, n_embd) &&
                       (metal_mv_state() == MV_ALL || (metal_mv_state() == MV_Q4_K && n_embd >= 512));
    bool can_grp_exact = !mm && n >= 2 && m->spec_exact && ly->n_expert <= 512 &&
                         g->p_moe_group && g->moe_eoff && g->moe_colmap &&
                         metal_mvg_on() &&
                         (metal_mv_state() == MV_ALL || (metal_mv_state() == MV_Q4_K && n_embd >= 512));
    bool grp_guag = can_grp_exact && !gateless && same_gu && metal_fuse_on() &&
                    g->p_moe_guag_grp[ly->ffn_gate_exps->type] &&
                    metal_mm_width_ok(ly->ffn_gate_exps->type, n_embd) &&
                    (g->geb[l] != nil) == (g->ueb[l] != nil);
    bool grp_down = can_grp_exact && g->p_moe_mvg_grp[ly->ffn_down_exps->type] &&
                    metal_mm_width_ok(ly->ffn_down_exps->type, nff) &&
                    (metal_mv_state() == MV_ALL || (metal_mv_state() == MV_Q4_K && nff >= 512));
    if (grp_guag || grp_down) {
        enc_moe_group(g, e, ly->n_expert, slots, sel_off);
        enc_mem_barrier(g, e);
    }
    bool gua = !gateless && (n == 1 || m->spec_exact) && metal_fuse_on() && !mm &&
               ((same_gu && g->p_moe_gua[ly->ffn_gate_exps->type]) || mix_q2k_q4k) &&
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
            if (grp_guag) {
                NSUInteger act_off = (NSUInteger)(ly->n_expert + 1) * sizeof(int);
                int max_act = slots < ly->n_expert ? slots : ly->n_expert;
                [e setComputePipelineState:g->p_moe_guag_grp[ly->ffn_gate_exps->type]];
                [e setBuffer:gb offset:0 atIndex:0];
                [e setBuffer:xin offset:0 atIndex:1];
                [e setBuffer:g->moe_hb offset:0 atIndex:2];
                [e setBytes:&a length:sizeof(a) atIndex:3];
                [e setBuffer:g->moe_eoff offset:0 atIndex:4];
                [e setBuffer:g->moe_colmap offset:0 atIndex:5];
                [e setBuffer:g->geb[l] ? g->geb[l] : g->dummy offset:0 atIndex:6];
                [e setBuffer:g->ueb[l] ? g->ueb[l] : g->dummy offset:0 atIndex:7];
                [e setBuffer:g->moe_eoff offset:act_off atIndex:8];
                g_disp.moe++;
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((nff + 3) / 4), (NSUInteger)max_act, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                bool use_guag = mix_q2k_q4k ||
                                (g->p_moe_guag[ly->ffn_gate_exps->type] && metal_mvg_on() &&
                                 metal_mm_width_ok(ly->ffn_gate_exps->type, n_embd) &&
                                 (metal_mv_state() == MV_ALL ||
                                  (metal_mv_state() == MV_Q4_K && n_embd >= 512)));
                id<MTLComputePipelineState> gp = mix_q2k_q4k ? g->p_moe_guag_q2k_q4k
                                               : use_guag    ? g->p_moe_guag[ly->ffn_gate_exps->type]
                                                             : g->p_moe_gua[ly->ffn_gate_exps->type];
                [e setComputePipelineState:gp];
                [e setBuffer:gb offset:0 atIndex:0];
                [e setBuffer:xin offset:0 atIndex:1];
                [e setBuffer:g->moe_hb offset:0 atIndex:2];
                [e setBytes:&a length:sizeof(a) atIndex:3];
                [e setBuffer:g->moe_sel offset:sel_off atIndex:4];
                [e setBuffer:g->geb[l] ? g->geb[l] : g->dummy offset:0 atIndex:5];
                [e setBuffer:g->ueb[l] ? g->ueb[l] : g->dummy offset:0 atIndex:6];
                g_disp.moe++;
                int tg_rows = use_guag ? 16 : 4;
                [e dispatchThreadgroups:MTLSizeMake((nff + tg_rows - 1) / tg_rows, slots, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (g->xh_src == g->moe_hb) g->xh_src = nil;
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
        enc_mem_barrier(g, e);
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
    enc_mem_barrier(g, e);
    enc_moe_actmul(g, e, g->moe_hb, 0, g->moe_hb2, 0,
                   nff, slots, nff, nff, m->ffn_act);
    gua_done: ;
    enc_mem_barrier(g, e);
    if (down_mm.pso)
        enc_moe_mm(g, e, m, down_mm,
                   ly->ffn_down_exps, dstride, g->moe_hb,
                   g->moe_eout, nff, n_embd, slots, nff, n_embd,
                   g->deb[l], n_embd, 0, ly->n_expert);
    else if (grp_down)
        enc_moe_mv_grp(g, e, ly->ffn_down_exps, dstride, g->moe_hb, 0,
                       g->moe_eout, 0, nff, n_embd, slots, nff, n_embd,
                       g->deb[l], n_embd, 0, ly->n_expert);
    else
        enc_moe_mv(g, e, m, ly->ffn_down_exps, dstride, g->moe_hb, 0,
                   g->moe_eout, 0, nff, n_embd, slots, nff, n_embd,
                   g->deb[l], n_embd, sel_off, 0);
    enc_mem_barrier(g, e);
    // Decode fusion F5: fold the post-FFN residual add into the sum —
    // write the residual stream directly (x[i] + s, k_add's expression).
    if (sum_add) {
        metal_fuse_announce();
        enc_moe_sum(g, e, g->x, 0, n_embd, used, n_embd, nil,
                    sel_off, n, n_embd, 1);
    } else
        enc_moe_sum(g, e, sum_out, sum_off, n_embd, used, n_embd, nil,
                    sel_off, n, sum_stride, 0);
    enc_mem_barrier(g, e);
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
    if (g->xh_src == buf) g->xh_src = nil;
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
        enc_mem_barrier(g, e);
        enc_relu2(g, e, g->moe_sh, g_off, n * nf);
        enc_mem_barrier(g, e);
        enc_mv_n(g, e, m, ly->w_down_shexp, g->moe_sh, g_off, g->moe_sh, o_off, nf, ne, nil, n, nf, ne);
        enc_mem_barrier(g, e);
        return;
    }
    enc_mv_n(g, e, m, ly->w_up_shexp, g->xb, 0, g->moe_sh, u_off,
             ne, nf, nil, n, xdim, nf);
    enc_mv_n(g, e, m, ly->w_gate_shexp, g->xb, 0, g->moe_sh, g_off,
             ne, nf, nil, n, xdim, nf);
    if (ly->ffn_gate_inp_shexp)
        enc_mv_n(g, e, m, ly->ffn_gate_inp_shexp, g->xb, 0, g->moe_shl, 0,
                 ne, 1, nil, n, xdim, 1);
    enc_mem_barrier(g, e);
    enc_elem(g, e, metal_act_pipeline(g, m), g->moe_sh, g_off,
             g->moe_sh, u_off, n * nf);
    enc_mem_barrier(g, e);
    enc_mv_n(g, e, m, ly->w_down_shexp, g->moe_sh, g_off, g->moe_sh, o_off,
             nf, ne, nil, n, nf, ne);
    enc_mem_barrier(g, e);
    if (ly->ffn_gate_inp_shexp) {
        // one logit per column: the "head" is the whole row
        enc_head_sigmul_n(g, e, g->moe_sh, g->moe_shl, ne, ne, n, ne, 1);
        enc_mem_barrier(g, e);
    }
}

static void enc_moe_ffn_batch(gpu_t *g, id<MTLComputeCommandEncoder> e,
                              model_t *m, layer_t *ly, int l,
                              int n, int xdim, bool norm_done,
                              bool sum_add) {
    int ne = ly->n_expert, used = m->n_expert_used;   // the layer's own experts (a pruned file's differ)
    if (!norm_done) {
        enc_xnorm_n(g, e, g->x, 0, g->xb, 0, g->ffn_norm[l],
                      m->n_embd, m->rms_eps, n, m->n_embd, xdim);
        enc_mem_barrier(g, e);
    }
    NSUInteger sel_off = foff((size_t)l * n * used);
    // Concurrent interleaved MoE + Shared-Expert schedule: overlaps the Shared
    // Expert projections and activations behind the Router + Routed Experts
    // without extra barriers, and keeps g->xh (g->xb) packed once across all
    // six projections during prefill.
    if (g->conc_enc && ly->w_up_shexp && ly->w_gate_shexp && !ly->ffn_latent_down && !g->moe_trace_logits) {
        int n_embd = m->n_embd, nf = m->n_ff_shexp;
        int slots = n * used;
        int nff = ly->n_ff_exp > 0 ? ly->n_ff_exp : m->n_ff_exp;
        NSUInteger o_off = 0;
        NSUInteger g_off = foff((size_t)n * n_embd);
        NSUInteger u_off = foff((size_t)n * n_embd + (size_t)n * nf);
        // Wave 1: Router + Shared Expert up/gate/gate_inp (all read g->xb, sharing g->xh on prefill!)
        if (g->q4_fast && n > 3 && !m->spec_exact)
            enc_mv_n(g, e, m, ly->ffn_gate_inp, g->xb, 0, g->moe_logits, 0,
                     n_embd, ne, g->gib[l], n, xdim, ne);
        else
            enc_mv_decode_cols(g, e, ly->ffn_gate_inp, g->xb, g->moe_logits,
                               n_embd, ne, g->gib[l], n, xdim, ne);
        enc_mv_n(g, e, m, ly->w_up_shexp, g->xb, 0, g->moe_sh, u_off,
                 n_embd, nf, nil, n, xdim, nf);
        enc_mv_n(g, e, m, ly->w_gate_shexp, g->xb, 0, g->moe_sh, g_off,
                 n_embd, nf, nil, n, xdim, nf);
        if (ly->ffn_gate_inp_shexp)
            enc_mv_n(g, e, m, ly->ffn_gate_inp_shexp, g->xb, 0, g->moe_shl, 0,
                     n_embd, 1, nil, n, xdim, 1);
        enc_mem_barrier(g, e);

        // Wave 2: Top-K Router + Shared Expert activation
        if (metal_moe_batch_on()) {
            enc_moe_route(g, e, ne, used, n, 0, sel_off, l, 0);
        } else {
            for (int b = 0; b < n; b++)
                enc_moe_route(g, e, ne, used, 1,
                              foff((size_t)b * ne),
                              sel_off + foff((size_t)b * used), l, b);
        }
        enc_elem(g, e, metal_act_pipeline(g, m), g->moe_sh, g_off,
                 g->moe_sh, u_off, n * nf);
        enc_mem_barrier(g, e);

        uint64_t gstride = (uint64_t)nff * ggml_row_size(ly->ffn_gate_exps->type, n_embd);
        uint64_t ustride = (uint64_t)nff * ggml_row_size(ly->ffn_up_exps->type, n_embd);
        uint64_t dstride = (uint64_t)n_embd * ggml_row_size(ly->ffn_down_exps->type, nff);
        int mm_mode = (n > 1 && !m->spec_exact) ? metal_moe_mm_on() : 0;
        moe_mm_route gate_mm = moe_mm_pick(g, mm_mode, ly->ffn_gate_exps->type, n_embd, slots, used, ne);
        moe_mm_route up_mm   = moe_mm_pick(g, mm_mode, ly->ffn_up_exps->type,   n_embd, slots, used, ne);
        moe_mm_route down_mm = moe_mm_pick(g, mm_mode, ly->ffn_down_exps->type, nff,    slots, 0,    ne);
        bool mm = gate_mm.pso || up_mm.pso || down_mm.pso;
        if (mm) {
            enc_moe_group(g, e, ne, slots, sel_off);
            enc_mem_barrier(g, e);
            if (gate_mm.mpp || up_mm.mpp || down_mm.mpp) {
                [e setComputePipelineState:g->p_mpp_moe_tiles];
                [e setBuffer:g->moe_eoff offset:0 atIndex:0];
                [e setBuffer:g->moe_tiles offset:0 atIndex:1];
                [e setBytes:&ne length:4 atIndex:2];
                g_disp.moe++;
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                enc_mem_barrier(g, e);
            }
            // Wave 3 (prefill): gate_mm + up_mm reuse g->xh from Wave 1!
            if (gate_mm.pso)
                enc_moe_mm(g, e, m, gate_mm, ly->ffn_gate_exps, gstride, g->xb, g->moe_hb,
                           n_embd, nff, slots, xdim, nff, g->geb[l], nff, used, ne);
            else
                enc_moe_mv(g, e, m, ly->ffn_gate_exps, gstride, g->xb, 0, g->moe_hb, 0,
                           n_embd, nff, slots, xdim, nff, g->geb[l], nff, sel_off, used);
            if (up_mm.pso)
                enc_moe_mm(g, e, m, up_mm, ly->ffn_up_exps, ustride, g->xb, g->moe_hb2,
                           n_embd, nff, slots, xdim, nff, g->ueb[l], nff, used, ne);
            else
                enc_moe_mv(g, e, m, ly->ffn_up_exps, ustride, g->xb, 0, g->moe_hb2, 0,
                           n_embd, nff, slots, xdim, nff, g->ueb[l], nff, sel_off, used);
            enc_mem_barrier(g, e);
            // Wave 4 (prefill): expert actmul + w_down_shexp run concurrently!
            enc_moe_actmul(g, e, g->moe_hb, 0, g->moe_hb2, 0, nff, slots, nff, nff, m->ffn_act);
            enc_mv_n(g, e, m, ly->w_down_shexp, g->moe_sh, g_off, g->moe_sh, o_off,
                     nf, n_embd, nil, n, nf, n_embd);
            enc_mem_barrier(g, e);
            // Wave 5 (prefill): down_mm + shared expert sigmoid gate run concurrently!
            if (down_mm.pso)
                enc_moe_mm(g, e, m, down_mm, ly->ffn_down_exps, dstride, g->moe_hb, g->moe_eout,
                           nff, n_embd, slots, nff, n_embd, g->deb[l], n_embd, 0, ne);
            else
                enc_moe_mv(g, e, m, ly->ffn_down_exps, dstride, g->moe_hb, 0, g->moe_eout, 0,
                           nff, n_embd, slots, nff, n_embd, g->deb[l], n_embd, sel_off, 0);
            if (ly->ffn_gate_inp_shexp)
                enc_head_sigmul_n(g, e, g->moe_sh, g->moe_shl, n_embd, n_embd, n, n_embd, 1);
            enc_mem_barrier(g, e);
        } else {
            // Decode (n == 1) & 0-ULP spec_exact verify: overlap w_down_shexp with k_moe_guag(_grp), and head_sigmul with k_moe_mvg(_grp)!
            bool same_gu = ly->ffn_gate_exps->type == ly->ffn_up_exps->type;
            bool mix_q2k_q4k = ly->ffn_gate_exps->type == T_Q2_K && ly->ffn_up_exps->type == T_Q4_K &&
                               g->p_moe_guag_q2k_q4k && metal_mvg_on() &&
                               metal_mm_width_ok(T_Q2_K, n_embd) &&
                               (metal_mv_state() == MV_ALL || (metal_mv_state() == MV_Q4_K && n_embd >= 512));
            bool can_grp_exact = n >= 2 && m->spec_exact && ne <= 512 &&
                                 g->p_moe_group && g->moe_eoff && g->moe_colmap &&
                                 metal_mvg_on();
            bool grp_guag = can_grp_exact && same_gu && metal_fuse_on() &&
                            g->p_moe_guag_grp[ly->ffn_gate_exps->type] &&
                            metal_mm_width_ok(ly->ffn_gate_exps->type, n_embd) &&
                            (metal_mv_state() == MV_ALL || (metal_mv_state() == MV_Q4_K && n_embd >= 512)) &&
                            (g->geb[l] != nil) == (g->ueb[l] != nil);
            bool grp_down = can_grp_exact && g->p_moe_mvg_grp[ly->ffn_down_exps->type] &&
                            metal_mm_width_ok(ly->ffn_down_exps->type, nff) &&
                            (metal_mv_state() == MV_ALL || (metal_mv_state() == MV_Q4_K && nff >= 512));
            if (grp_guag || grp_down) {
                // Overlap enc_moe_group with w_down_shexp before launching grouped routed experts!
                enc_moe_group(g, e, ne, slots, sel_off);
                enc_mv_n(g, e, m, ly->w_down_shexp, g->moe_sh, g_off, g->moe_sh, o_off,
                         nf, n_embd, nil, n, nf, n_embd);
                enc_mem_barrier(g, e);
            }
            bool did_gua = false;
            if ((n == 1 || m->spec_exact) && metal_fuse_on() &&
                ((same_gu && g->p_moe_gua[ly->ffn_gate_exps->type]) || mix_q2k_q4k) &&
                (g->geb[l] != nil) == (g->ueb[l] != nil)) {
                uint64_t gw = 0, uw = 0;
                id<MTLBuffer> gb = metal_wbuf_for(g, (uint64_t)(uintptr_t)ly->ffn_gate_exps->data,
                                                  ly->ffn_gate_exps->nbytes, &gw);
                id<MTLBuffer> ub = metal_wbuf_for(g, (uint64_t)(uintptr_t)ly->ffn_up_exps->data,
                                                  ly->ffn_up_exps->nbytes, &uw);
                if (gb && gb == ub) {
                    metal_fuse_announce();
                    moe_gua_args a = { n_embd, nff, gw, uw, gstride, ustride,
                                       xdim, g->geb[l] != nil, m->ffn_act, used, nff };
                    if (grp_guag) {
                        NSUInteger act_off = (NSUInteger)(ne + 1) * sizeof(int);
                        int max_act = slots < ne ? slots : ne;
                        [e setComputePipelineState:g->p_moe_guag_grp[ly->ffn_gate_exps->type]];
                        [e setBuffer:gb offset:0 atIndex:0];
                        [e setBuffer:g->xb offset:0 atIndex:1];
                        [e setBuffer:g->moe_hb offset:0 atIndex:2];
                        [e setBytes:&a length:sizeof(a) atIndex:3];
                        [e setBuffer:g->moe_eoff offset:0 atIndex:4];
                        [e setBuffer:g->moe_colmap offset:0 atIndex:5];
                        [e setBuffer:g->geb[l] ? g->geb[l] : g->dummy offset:0 atIndex:6];
                        [e setBuffer:g->ueb[l] ? g->ueb[l] : g->dummy offset:0 atIndex:7];
                        [e setBuffer:g->moe_eoff offset:act_off atIndex:8];
                        g_disp.moe++;
                        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((nff + 3) / 4), (NSUInteger)max_act, 1)
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
                        bool use_guag = mix_q2k_q4k ||
                                        (g->p_moe_guag[ly->ffn_gate_exps->type] && metal_mvg_on() &&
                                         metal_mm_width_ok(ly->ffn_gate_exps->type, n_embd) &&
                                         (metal_mv_state() == MV_ALL ||
                                          (metal_mv_state() == MV_Q4_K && n_embd >= 512)));
                        id<MTLComputePipelineState> gp = mix_q2k_q4k ? g->p_moe_guag_q2k_q4k
                                                       : use_guag    ? g->p_moe_guag[ly->ffn_gate_exps->type]
                                                                     : g->p_moe_gua[ly->ffn_gate_exps->type];
                        [e setComputePipelineState:gp];
                        [e setBuffer:gb offset:0 atIndex:0];
                        [e setBuffer:g->xb offset:0 atIndex:1];
                        [e setBuffer:g->moe_hb offset:0 atIndex:2];
                        [e setBytes:&a length:sizeof(a) atIndex:3];
                        [e setBuffer:g->moe_sel offset:sel_off atIndex:4];
                        [e setBuffer:g->geb[l] ? g->geb[l] : g->dummy offset:0 atIndex:5];
                        [e setBuffer:g->ueb[l] ? g->ueb[l] : g->dummy offset:0 atIndex:6];
                        g_disp.moe++;
                        int tg_rows = use_guag ? 16 : 4;
                        [e dispatchThreadgroups:MTLSizeMake((nff + tg_rows - 1) / tg_rows, slots, 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    if (g->xh_src == g->moe_hb) g->xh_src = nil;
                    did_gua = true;
                }
            }
            if (!did_gua) {
                enc_moe_mv(g, e, m, ly->ffn_gate_exps, gstride, g->xb, 0,
                           g->moe_hb, 0, n_embd, nff, slots, xdim, nff, g->geb[l], nff, sel_off, used);
                enc_moe_mv(g, e, m, ly->ffn_up_exps, ustride, g->xb, 0,
                           g->moe_hb2, 0, n_embd, nff, slots, xdim, nff, g->ueb[l], nff, sel_off, used);
                if (!(grp_guag || grp_down))
                    enc_mv_n(g, e, m, ly->w_down_shexp, g->moe_sh, g_off, g->moe_sh, o_off,
                             nf, n_embd, nil, n, nf, n_embd);
                enc_mem_barrier(g, e);
                enc_moe_actmul(g, e, g->moe_hb, 0, g->moe_hb2, 0, nff, slots, nff, nff, m->ffn_act);
                if (ly->ffn_gate_inp_shexp)
                    enc_head_sigmul_n(g, e, g->moe_sh, g->moe_shl, n_embd, n_embd, n, n_embd, 1);
                enc_mem_barrier(g, e);
                if (grp_down)
                    enc_moe_mv_grp(g, e, ly->ffn_down_exps, dstride, g->moe_hb, 0,
                                   g->moe_eout, 0, nff, n_embd, slots, nff, n_embd, g->deb[l], n_embd, 0, ne);
                else
                    enc_moe_mv(g, e, m, ly->ffn_down_exps, dstride, g->moe_hb, 0,
                               g->moe_eout, 0, nff, n_embd, slots, nff, n_embd, g->deb[l], n_embd, sel_off, 0);
                enc_mem_barrier(g, e);
            } else {
                if (!(grp_guag || grp_down))
                    enc_mv_n(g, e, m, ly->w_down_shexp, g->moe_sh, g_off, g->moe_sh, o_off,
                             nf, n_embd, nil, n, nf, n_embd);
                else if (ly->ffn_gate_inp_shexp)
                    enc_head_sigmul_n(g, e, g->moe_sh, g->moe_shl, n_embd, n_embd, n, n_embd, 1);
                enc_mem_barrier(g, e);
                if (grp_down)
                    enc_moe_mv_grp(g, e, ly->ffn_down_exps, dstride, g->moe_hb, 0,
                                   g->moe_eout, 0, nff, n_embd, slots, nff, n_embd, g->deb[l], n_embd, 0, ne);
                else
                    enc_moe_mv(g, e, m, ly->ffn_down_exps, dstride, g->moe_hb, 0,
                               g->moe_eout, 0, nff, n_embd, slots, nff, n_embd, g->deb[l], n_embd, sel_off, 0);
                if (!(grp_guag || grp_down) && ly->ffn_gate_inp_shexp)
                    enc_head_sigmul_n(g, e, g->moe_sh, g->moe_shl, n_embd, n_embd, n, n_embd, 1);
                enc_mem_barrier(g, e);
            }
        }
        if (metal_fuse_on() && g->p_moe_sum_sh) {
            metal_fuse_announce();
            enc_moe_sum_sh(g, e, sum_add ? g->x : g->xb, 0, g->moe_sh, 0,
                           n_embd, used, n_embd, nil, sel_off, n,
                           sum_add ? n_embd : xdim, sum_add ? 1 : 0);
            enc_mem_barrier(g, e);
            return;
        }
        if (sum_add) {
            metal_fuse_announce();
            enc_moe_sum(g, e, g->x, 0, n_embd, used, n_embd, nil, sel_off, n, n_embd, 1);
        } else {
            enc_moe_sum(g, e, g->xb, 0, n_embd, used, n_embd, nil, sel_off, n, xdim, 0);
        }
        enc_mem_barrier(g, e);
        enc_elem_n(g, e, g->p_add, sum_add ? g->x : g->xb, 0, g->moe_sh, 0,
                   n_embd, n, sum_add ? n_embd : xdim, n_embd);
        enc_mem_barrier(g, e);
        return;
    }
    if (g->q4_fast && n > 3 && !m->spec_exact)
        enc_mv_n(g, e, m, ly->ffn_gate_inp, g->xb, 0, g->moe_logits, 0,
                 m->n_embd, ne, g->gib[l], n, xdim, ne);
    else
        enc_mv_decode_cols(g, e, ly->ffn_gate_inp, g->xb, g->moe_logits,
                           m->n_embd, ne, g->gib[l], n, xdim, ne);
    enc_mem_barrier(g, e);
    enc_moe_trace_logits(g, e, l, n, ne, m->n_expert);
    if (g->moe_trace_logits) enc_mem_barrier(g, e);
    if (metal_moe_batch_on()) {
        enc_moe_route(g, e, ne, used, n, 0, sel_off, l, 0);
    } else {
        for (int b = 0; b < n; b++)
            enc_moe_route(g, e, ne, used, 1,
                          foff((size_t)b * ne),
                          sel_off + foff((size_t)b * used), l, b);
    }
    enc_mem_barrier(g, e);
    // the shared expert reads g->xb before the routed sum overwrites it
    if (ly->w_up_shexp) enc_shexp(g, e, m, ly, n, xdim);
    if (ly->ffn_latent_down) {
        // LatentMoE (model.c moe_ffn): the experts read the normed input projected to the latent width, and their
        // weighted sum comes back to n_embd through ffn_latent_up; the router and the shared expert stay at n_embd
        const int L = m->moe_latent;
        const NSUInteger sum_off = foff((size_t)n * L);
        enc_mv_n(g, e, m, ly->ffn_latent_down, g->xb, 0, g->moe_lat, 0, m->n_embd, L, nil, n, xdim, L);
        enc_mem_barrier(g, e);
        enc_moe_experts_batch(g, e, m, ly, n, g->moe_lat, L, L, g->moe_lat, sum_off, L, sel_off, false);
        enc_mv_n(g, e, m, ly->ffn_latent_up, g->moe_lat, sum_off, g->xb, 0, L, m->n_embd, nil, n, L, xdim);
        enc_mem_barrier(g, e);
    } else
        enc_moe_experts_batch(g, e, m, ly, n, g->xb, m->n_embd, xdim, g->xb, 0, xdim, sel_off, sum_add);
    if (ly->w_up_shexp) {
        enc_elem_n(g, e, g->p_add, g->xb, 0, g->moe_sh, 0,
                   m->n_embd, n, xdim, m->n_embd);
        enc_mem_barrier(g, e);
    }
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
    id<MTLBuffer> fuse_pending_pfn; // F2b with sandwich norm pfn[l-1]
} metal_fwd;

// One layer's shape and fusion decisions, made before any of its dispatches.
typedef struct {
    int hd, n_kv, q_dim_l, kv_dim_l, window;
    bool owns_kv;
    id<MTLComputePipelineState> fpipe;   // the attention-front megakernel
    bool front;
    uint64_t qw, kw, vw;                 // Q/K/V offsets in qb
    id<MTLBuffer> qb;
    bool f2a, f2b, sum_add, f2a_pan, f2b_pfn;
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
static void metal_fwd_embed(model_t *m, gpu_t *g, const int32_t *tokens, int n, int pos) {
    (void)pos;
    int n_embd = m->n_embd;
    size_t ers = ggml_row_size(m->tok_embd->type, n_embd);
    for (int b = 0; b < n; b++) {
        float *xp = (float *)g->x.contents + (size_t)b * n_embd;
#ifdef METAL_HAS_VISION
        const float *mm_e = runner_mm_emb_at(m->mm_turn, pos + b);
        if (mm_e) {
            memcpy(xp, mm_e, sizeof(float) * (size_t)n_embd);
            continue;
        }
#endif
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
        // add into this layer's attention norm (one dispatch, not two/three).
        // F2b never defers INTO a front-capable layer, so front and
        // pending are mutually exclusive here by construction.
        if (F->fuse_pending_pfn) {
            enc_post_add_xnorm(g, F->e, g->x, g->xb, g->xb, F->fuse_pending_pfn, g->attn_norm[l],
                               n_embd, m->post_norm_eps, m->rms_eps);
            F->fuse_pending_pfn = nil;
        } else {
            enc_add_xnorm(g, F->e, g->x, g->xb, g->xb, g->attn_norm[l],
                            n_embd, m->rms_eps);
        }
        F->fuse_pending_add = false;
        enc_mem_barrier(g, F->e);
    } else if (!front && g->attn_norm[l]) {
        enc_xnorm_n(g, F->e, g->x, 0, g->xb, 0, g->attn_norm[l],
                      n_embd, m->rms_eps, n, n_embd, xdim);
        enc_mem_barrier(g, F->e);
    }
    if (l > 0 && m->dflash_tap)
        dflash_enc_model_capture(m, F->e, g->x, 0, l - 1, pos, n, n_embd);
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
        enc_mem_barrier(g, F->e);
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
    // the output gate projects the same normed input as Q; xb is
    // overwritten by the wo matvec below, so project it here
    // spark2_5's gate projects to one value per head, not per output
    if (m->attn_out_gate && ly->wq_gate)
        enc_mv_n(g, F->e, m, ly->wq_gate, attn_in, 0, g->agate, 0,
                 n_embd, m->attn_gate_heads ? m->n_head : q_dim_l, nil, n, attn_stride, q_dim);
    }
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
    enc_mem_barrier(g, F->e);
    }

    // Batched in grid.y rather than encoded once per token. Bit-identical:
    // each (head, column) pair was always an independent reduction, so
    // only the encoding changes. This was 65n of the 240n per-token
    // dispatches the census measured; the elementwise ops are the rest.
    // olmo2 (qk_norm_full) normalises across the whole projection width
    // (q_dim_l / kv_dim_l) rather than per head, via in-place k_rmsnorm.
    bool normed_qk = false;
    if (g->qn[l] && !front) {
        if (m->qk_norm_full)
            enc_rmsnorm_n(g, F->e, g->q, 0, g->q, 0, g->qn[l],
                          q_dim_l, m->rms_eps, n, q_dim, q_dim);
        else
            enc_qknorm_n(g, F->e, m, g->q, 0, g->qn[l], m->n_head, hd, n, q_dim);
        normed_qk = true;
    }
    if (owns_kv) {
        if (m->v_rmsnorm) {
            enc_headnorm_n(g, F->e, m, ly->wv ? g->vt : g->kt, 0,
                           g->vt, 0, nil, n_kv, hd, n, kv_dim);
            normed_qk = true;
            if (!ly->wv && g->kn[l] && !front) enc_mem_barrier(g, F->e);
        }
        if (g->kn[l] && !front) {
            if (m->qk_norm_full)
                enc_rmsnorm_n(g, F->e, g->kt, 0, g->kt, 0, g->kn[l],
                              kv_dim_l, m->rms_eps, n, kv_dim, kv_dim);
            else
                enc_qknorm_n(g, F->e, m, g->kt, 0, g->kn[l], n_kv, hd, n, kv_dim);
            normed_qk = true;
        }
    }
    if (normed_qk) enc_mem_barrier(g, F->e);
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
        enc_mem_barrier(g, F->e);
        return;
    }
    if (model_layer_ropes(m, l))
        enc_rope_n(g, F->e, m, g->q,  0, m->n_head, pos, l, n, q_dim);
    if (model_temp_applies(m, l)) {
        if (model_layer_ropes(m, l)) enc_mem_barrier(g, F->e);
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
        enc_mem_barrier(g, F->e);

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
        enc_mem_barrier(g, F->e);
    } else if (model_layer_ropes(m, l) || model_temp_applies(m, l)) {
        enc_mem_barrier(g, F->e);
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
    // one group per KV head when several query heads share it (up to ATTN_GQA_MAX = 16)
    int gqa_g = n_kv > 0 ? m->n_head / n_kv : 1;
    bool gqa = n == 1 && gqa_g > 1 && gqa_g <= 16 && m->n_head % n_kv == 0 &&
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
        int min_chunk = (gqa && gqa_g >= 8) ? 32 : METAL_ATTN_MIN_CHUNK;
        if (a_chunk < min_chunk) a_chunk = min_chunk;
        a_nch = (a_span + a_chunk - 1) / a_chunk;
        if (gqa && gqa_g >= 8 && a_span < 96) a_nch = 1;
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
        enc_mem_barrier(g, e);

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
        enc_mem_barrier(g, e);
        return;
    }

    // Metal 4 MPP TensorOps FlashAttention-2 (Apple M5+): eliminates att_all global score
    // traffic completely during prefill for f16 KV caches at head_dim 64, 128, or 256.
    int fa_idx = hd == 64 ? 0 : hd == 128 ? 1 : hd == 256 ? 2 : -1;
    if (n >= 8 && fa_idx >= 0 && g->p_mpp_fa[fa_idx] && metal_mm_on() &&
        !q8 && !vq8 && !m->deepseek2 && m->n_head > 0 && n_kv > 0 && m->n_head % n_kv == 0) {
        int fa_q = hd == 256 ? 16 : 32;
        int kv_lim = metal_kv_region_rows(m, model_kv_owner(m, l), kvg->kv_mapped);
        struct {
            int      head_dim, n_head, n_head_kv, n_col, pos;
            uint64_t l_off, v_off;
            float    scale, softcap;
            int      window, has_sinks, q_stride, out_stride, kv_rows, kv_limit;
        } fa = {
            hd, m->n_head, n_kv, n, pos,
            koff, voff,
            model_attn_scale(m, l), 0.0f,
            window, g->sinks[l] != nil, q_dim, xdim,
            model_kv_is_ring(m, l) ? m->kv_ring : 0, kv_lim
        };
        [e setComputePipelineState:g->p_mpp_fa[fa_idx]];
        [e setBuffer:q offset:q_off atIndex:0];
        [e setBuffer:kc offset:0 atIndex:1];
        [e setBuffer:vc offset:0 atIndex:2];
        [e setBuffer:out offset:out_off atIndex:3];
        [e setBytes:&fa length:sizeof(fa) atIndex:4];
        [e setBuffer:g->sinks[l] ? g->sinks[l] : g->dummy offset:0 atIndex:5];
        g_disp.attn++;
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)m->n_head,
                                            (NSUInteger)((n + fa_q - 1) / fa_q), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (g->xh_src == out) g->xh_src = nil;
        enc_mem_barrier(g, e);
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
        enc_mem_barrier(g, e);
    }
}

static void metal_enc_attention(metal_fwd *F, int l, const metal_layer_plan *P) {
    gpu_t *g = F->g;
    if (F->m->spec_exact && F->n > 1) {
        for (int c = 0; c < F->n; c++)
            metal_enc_attn_core(g, F->e, F->m, l, 1, F->pos + c, F->q_dim, F->xdim,
                                P->hd, P->n_kv, P->window,
                                g->q, foff((size_t)c * F->q_dim), g,
                                g->xb2, foff((size_t)c * F->xdim), F->timing);
        return;
    }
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
    if (m->attn_gate_heads && ly->wq_gate) {
        enc_head_sigmul_n(g, F->e, g->xb2, g->agate, q_dim_l, model_head_dim(m, l),
                          n, xdim, q_dim);
        enc_mem_barrier(g, F->e);
    } else if ((m->attn_out_gate && ly->wq_gate) || m->qwen35) {
        enc_elem_n(g, F->e, g->p_sigmul, g->xb2, 0, g->agate, 0,
                   q_dim_l, n, xdim, q_dim);
        enc_mem_barrier(g, F->e);
    }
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
    enc_mem_barrier(g, F->e);
    }
    if (!metal_nan_probe(F, g->xb, (size_t)n * xdim, "attn-wo", l)) return false;
    if (g->pan[l] && !P->f2a_pan) {
        enc_rmsnorm_n(g, F->e, g->xb, 0, g->xb, 0, g->pan[l],
                      n_embd, m->post_norm_eps, n, xdim, xdim);
        enc_mem_barrier(g, F->e);
    }
    if (m->resid_scale != 1.0f) {  // granite muP branch scale
        enc_scale_n(g, F->e, g->xb, 0, n_embd, m->resid_scale, n, xdim);
        enc_mem_barrier(g, F->e);
    }
    // Fusion F2a: post-attention add + the FFN's leading norm, one
    // dispatch. Guarded off wherever anything sits between the two
    // (muP scale, gemma dual-branch, debug probes).
    if (!f2a && !P->f2a_pan) {
        enc_elem_n(g, F->e, g->p_add, g->x, 0, g->xb, 0, n_embd, n, n_embd, xdim);
        enc_mem_barrier(g, F->e);
    }
    if (!metal_nan_probe(F, g->x, (size_t)n * n_embd, "post-attn-resid", l)) return false;
    return true;
}

static bool enc_ffn_gua_decode(gpu_t *g, id<MTLComputeCommandEncoder> e, model_t *m,
                               layer_t *ly, id<MTLBuffer> ffn_in, int n_embd, int nff_l,
                               int n_col, int x_stride, int y_stride) {
    if (g_mm_state == 0 || n_col < 1 || n_col > 8) return false;
    if (n_col > 1 && metal_col_tile() < n_col) return false;
    if (!ly->w_gate || !ly->w_up || ly->w_gate->scale != 1.0f || ly->w_up->scale != 1.0f) return false;
    if ((n_embd & 255) != 0) return false;
    int tg = (int)ly->w_gate->type, tu = (int)ly->w_up->type;
    if (!metal_mvg_for(g, tg, n_embd, nff_l) || !metal_mvg_for(g, tu, n_embd, nff_l)) return false;
    id<MTLComputePipelineState> p = nil;
    int tg_rows = n_col > 1 ? 2 : 4, nt = 64;
    if (tg == T_Q5_K && tu == T_Q5_K)      p = g->p_ffn_gua_q5k;
    else if (tg == T_Q6_K && tu == T_Q6_K) p = g->p_ffn_gua_q6k;
    else if (tg == T_Q5_K && tu == T_Q6_K) p = g->p_ffn_gua_q5k_q6k;
    else if (tg == T_Q6_K && tu == T_Q5_K) p = g->p_ffn_gua_q6k_q5k;
    else if (tg == T_Q4_K && tu == T_Q4_K) p = g->p_ffn_gua_q4k;
    if (!p) return false;
    uint64_t wg_off = 0, wu_off = 0;
    id<MTLBuffer> wbg = metal_wbuf_for(g, (uint64_t)(uintptr_t)ly->w_gate->data, ly->w_gate->nbytes, &wg_off);
    id<MTLBuffer> wbu = metal_wbuf_for(g, (uint64_t)(uintptr_t)ly->w_up->data, ly->w_up->nbytes, &wu_off);
    if (!wbg || !wbu) return false;
    int act = m->ffn_act == ACT_GELU ? 1 : m->ffn_act == ACT_GELU_ERF ? 2 : 0;
    struct { int n_in, n_out; uint64_t wg_off, wu_off; int act, n_col, x_stride, y_stride; } a = {
        n_embd, nff_l, wg_off, wu_off, act, n_col, x_stride, y_stride
    };
    metal_fuse_announce();
    [e setComputePipelineState:p];
    kd_count(g, g->p_mvg[tg]);
    kd_count(g, g->p_mvg[tu]);
    g_mv_dispatches += 2;
    g_disp.mvf += 2;
    [e setBuffer:wbg offset:0 atIndex:0];
    [e setBuffer:wbu offset:0 atIndex:1];
    [e setBuffer:ffn_in offset:0 atIndex:2];
    [e setBuffer:g->hb offset:0 atIndex:3];
    [e setBytes:&a length:sizeof(a) atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((nff_l + tg_rows - 1) / tg_rows), 1, 1)
      threadsPerThreadgroup:MTLSizeMake((NSUInteger)nt, 1, 1)];
    if (g->xh_src == g->hb) g->xh_src = nil;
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
        if (P->f2a_pan) {
            metal_fuse_announce();
            enc_post_add_xnorm(g, F->e, g->x, g->xb, g->xb, g->pan[l], g->ffn_norm[l],
                               n_embd, m->post_norm_eps, m->rms_eps);
        } else if (f2a) {
            metal_fuse_announce();
            enc_add_xnorm(g, F->e, g->x, g->xb, g->xb, g->ffn_norm[l],
                            n_embd, m->rms_eps);
        }
        if (ly->moe_gemma)
            enc_gemma_moe_ffn_batch(g, F->e, m, ly, l, n, xdim, &F->cb, &F->e);
        else
            enc_moe_ffn_batch(g, F->e, m, ly, l, n, xdim, f2a || P->f2a_pan, sum_add);
    } else {
        // gemma-4 E2B varies the FFN width per layer; hb/hb2 are sized
        // for the max, so pack the batch at THIS layer's width.
        int nff_l = ly->n_ff;
        if (P->f2a_pan) {
            metal_fuse_announce();
            enc_post_add_xnorm(g, F->e, g->x, g->xb, g->xb, g->pan[l], g->ffn_norm[l],
                               n_embd, m->post_norm_eps, m->rms_eps);
            enc_mem_barrier(g, F->e);
        } else if (f2a) {
            metal_fuse_announce();
            enc_add_xnorm(g, F->e, g->x, g->xb, g->xb, g->ffn_norm[l],
                            n_embd, m->rms_eps);
            enc_mem_barrier(g, F->e);
        } else if (g->ffn_norm[l]) {
            enc_xnorm_n(g, F->e, g->x, 0, g->xb, 0, g->ffn_norm[l],
                          n_embd, m->rms_eps, n, n_embd, xdim);
            enc_mem_barrier(g, F->e);
        }
        id<MTLBuffer> ffn_in = g->ffn_norm[l] ? g->xb : g->x;
        int ffn_stride = g->ffn_norm[l] ? xdim : n_embd;
        if (!ly->w_gate && m->ffn_relu2) {
            // nemotron_h's gate-less MLP: down(relu(up(x))^2), the up adapter on the up output as the CPU's
            // LORA_HOOK puts it
            enc_mv_n(g, F->e, m, ly->w_up, ffn_in, 0, g->hb, 0,
                     n_embd, nff_l, nil, n, ffn_stride, nff_l);
            enc_lora(g, F->e, l, LW_UP, ffn_in, g->hb, n_embd, nff_l, n, ffn_stride, nff_l);
            enc_mem_barrier(g, F->e);
            int cnt = n * nff_l;
            [F->e setComputePipelineState:g->p_relu2];
            [F->e setBuffer:g->hb offset:0 atIndex:0];
            [F->e setBytes:&cnt length:4 atIndex:1];
            g_disp.elem++;
            [F->e dispatchThreads:MTLSizeMake(cnt, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_mem_barrier(g, F->e);
        } else if (!ly->w_gate && m->ffn_act == ACT_XIELU) {
            // Apertus's gate-less MLP: down(xielu(up(x))), the up adapter on
            // the up output as the CPU's LORA_HOOK puts it, then xIELU in
            // place at this layer's effective parameters
            enc_mv_n(g, F->e, m, ly->w_up, ffn_in, 0, g->hb, 0,
                     n_embd, nff_l, nil, n, ffn_stride, nff_l);
            enc_lora(g, F->e, l, LW_UP, ffn_in, g->hb, n_embd, nff_l, n, ffn_stride, nff_l);
            enc_mem_barrier(g, F->e);
            int cnt = n * nff_l;
            float p4[4] = { m->xielu_an[l], m->xielu_ap[l], m->xielu_b[l], m->xielu_eps[l] };
            [F->e setComputePipelineState:g->p_xielu];
            [F->e setBuffer:g->hb offset:0 atIndex:0];
            [F->e setBytes:&cnt length:4 atIndex:1];
            [F->e setBytes:p4 length:sizeof p4 atIndex:2];
            g_disp.elem++;
            [F->e dispatchThreads:MTLSizeMake(cnt, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (g->xh_src == g->hb) g->xh_src = nil;
            enc_mem_barrier(g, F->e);
        } else {
            int hb_stride = nff_l;
            if (n > 1 && (nff_l & 511) == 0 && nff_l <= m->n_ff &&
                (size_t)n * (size_t)(nff_l + 64) * sizeof(float) <= g->hb.length &&
                (size_t)n * (size_t)(nff_l + 64) * sizeof(float) <= g->hb2.length)
                hb_stride = nff_l + 64;
            if ((n == 1 || (m->spec_exact && n <= 8)) && metal_fuse_on() && !g->lora_a &&
                enc_ffn_gua_decode(g, F->e, m, ly, ffn_in, n_embd, nff_l, n, ffn_stride, hb_stride)) {
                enc_mem_barrier(g, F->e);
            } else {
                enc_mv_n(g, F->e, m, ly->w_gate, ffn_in, 0, g->hb,  0,
                         n_embd, nff_l, nil, n, ffn_stride, hb_stride);
                enc_lora(g, F->e, l, LW_GATE, ffn_in, g->hb, n_embd, nff_l, n, ffn_stride, hb_stride);
                enc_mv_n(g, F->e, m, ly->w_up,   ffn_in, 0, g->hb2, 0,
                         n_embd, nff_l, nil, n, ffn_stride, hb_stride);
                enc_lora(g, F->e, l, LW_UP, ffn_in, g->hb2, n_embd, nff_l, n, ffn_stride, hb_stride);
                enc_mem_barrier(g, F->e);
                enc_elem_n(g, F->e, metal_act_pipeline(g, m), g->hb, 0, g->hb2, 0, nff_l, n, hb_stride, hb_stride);
                enc_mem_barrier(g, F->e);
            }
            enc_mv_n(g, F->e, m, ly->w_down, g->hb, 0, g->xb, 0,
                     nff_l, n_embd, nil, n, hb_stride, xdim);
            enc_lora(g, F->e, l, LW_DOWN, g->hb, g->xb, nff_l, n_embd, n, hb_stride, xdim);
            enc_mem_barrier(g, F->e);
            goto dense_ffn_done;
        }
        enc_mv_n(g, F->e, m, ly->w_down, g->hb, 0, g->xb, 0,
                 nff_l, n_embd, nil, n, nff_l, xdim);
        enc_lora(g, F->e, l, LW_DOWN, g->hb, g->xb, nff_l, n_embd, n, nff_l, xdim);
        enc_mem_barrier(g, F->e);
        dense_ffn_done: ;
    }
    if (!metal_nan_probe(F, g->xb, (size_t)n * xdim, "ffn-out", l)) return false;
    if (g->pfn[l] && !P->f2b_pfn) {
        enc_rmsnorm_n(g, F->e, g->xb, 0, g->xb, 0, g->pfn[l],
                      n_embd, m->post_norm_eps, n, xdim, xdim);
        enc_mem_barrier(g, F->e);
    }
    if (m->resid_scale != 1.0f) {
        enc_scale_n(g, F->e, g->xb, 0, n_embd, m->resid_scale, n, xdim);
        enc_mem_barrier(g, F->e);
    }
    // Fusion F2b (decided in metal_fwd_layer): defer this add into the next layer's
    // attention norm; F5 already folded it into the expert sum on the
    // layers it took.
    if (P->f2b_pfn) {
        F->fuse_pending_pfn = g->pfn[l];
        F->fuse_pending_add = true;
    } else if (f2b)
        F->fuse_pending_add = true;
    else if (!sum_add) {
        enc_elem_n(g, F->e, g->p_add, g->x, 0, g->xb, 0, n_embd, n, n_embd, xdim);
        enc_mem_barrier(g, F->e);
    }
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
    if (ly->out_scale != 1.0f && ly->out_scale != 0.0f) {
        enc_scale_n(g, F->e, g->x, 0, n_embd, ly->out_scale, n, n_embd);
        enc_mem_barrier(g, F->e);
    }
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
        if (m->dflash_tap)
            dflash_enc_model_capture(m, F->e, g->x, 0, l, F->pos, n, n_embd);
        // Speculative verify (model_forward_batch_keep) needs EVERY
        // column's logits — encode all columns in one multi-column pass so
        // the LM head weights stream once across the tile.
        if (m->spec_exact && m->spec_want_all >= n && n > 1) {
            enc_xnorm_n(g, F->e, g->x, 0, g->xb, 0, g->out_norm,
                        n_embd, m->rms_eps, n, n_embd, xdim);
            enc_mem_barrier(g, F->e);
            enc_mv_n(g, F->e, m, m->output, g->xb, 0, g->logits, 0,
                     n_embd, m->n_vocab, nil, n, xdim, m->n_vocab);
        } else {
            int c0 = m->spec_want_all >= n ? 0 : n - 1;
            for (int c = c0; c < n; c++) {
                if (c > c0) enc_mem_barrier(g, F->e);
                NSUInteger xo = foff((size_t)c * n_embd);
                NSUInteger xbo = foff((size_t)c * xdim);
                enc_xnorm(g, F->e, g->x, xo, g->xb, xbo, g->out_norm,
                          n_embd, m->rms_eps);
                enc_mem_barrier(g, F->e);
                enc_mv(g, F->e, m, m->output, g->xb, xbo, g->logits,
                       foff((size_t)c * m->n_vocab),
                       n_embd, m->n_vocab, nil);
            }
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
                  sk, ng, nh, hv, keydim, inner, DN_L2_EPS, m->rms_eps, 0, 0, 0 };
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
                  0, 0, 0, 0, 0, 0, 0.0f, 0.0f, 0, 0, 0 };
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
    bool can_post_fuse = n == 1 && metal_fuse_on() && g->p_post_add_rmsnorm &&
                         !g->layernorm && g->norm_groups == 1 &&
                         m->resid_scale == 1.0f && !nanstage;
    bool f2a = n == 1 && metal_fuse_on() && g->p_add_rmsnorm &&
               !g->pan[l] && g->ffn_norm[l] && m->resid_scale == 1.0f && !nanstage &&
               !ly->moe_gemma && !ly->skip_mixer && !ly->skip_ffn;
    bool f2a_pan = can_post_fuse && g->pan[l] && g->ffn_norm[l] &&
                   !ly->moe_gemma && !ly->skip_mixer && !ly->skip_ffn &&
                   !(m->qwen35 && ly->recurrent) && !((m->granite_hybrid || m->nemotron_h) && ly->recurrent) &&
                   !(m->lfm2 && ly->recurrent);
    bool f2b_common = m->resid_scale == 1.0f && !ly->ple_gate &&
                      (ly->out_scale == 1.0f || ly->out_scale == 0.0f) &&
                      !nantrace && !nanstage && l + 1 < n_gpu_layers &&
                      n_gpu_layers == m->n_layer &&
                      g->attn_norm[l + 1] &&
                      !ly->skip_ffn && !m->layers[l + 1].skip_mixer &&
                      !metal_front_capable(g, m, l + 1);
    bool f2b = n == 1 && metal_fuse_on() && g->p_add_rmsnorm && !g->pfn[l] && f2b_common;
    bool f2b_pfn = can_post_fuse && g->pfn[l] && f2b_common &&
                   !(m->qwen35 && m->layers[l + 1].recurrent) &&
                   !((m->granite_hybrid || m->nemotron_h) && m->layers[l + 1].recurrent) &&
                   !(m->lfm2 && m->layers[l + 1].recurrent);
    bool sum_add = (n == 1 || m->spec_exact) && metal_fuse_on() && !f2b && !f2b_pfn && ly->is_moe &&
                   !ly->moe_gemma && !ly->w_up_shexp && !ly->ffn_latent_down && !g->pfn[l] &&
                   m->resid_scale == 1.0f && !ly->ple_gate &&
                   !nantrace && !nanstage;
    metal_layer_plan P = { hd, n_kv, q_dim_l, kv_dim_l, window, owns_kv, fpipe, front, qw, kw, vw, qb, f2a, f2b, sum_add, f2a_pan, f2b_pfn };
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
    g->xh_src = nil;
    int n_embd = m->n_embd;
    int q_dim  = m->n_head * m->head_dim;
    int kv_dim = m->n_head_kv * m->head_dim;
    int xdim   = q_dim > n_embd ? q_dim : n_embd;

    metal_fwd_embed(m, g, tokens, n, pos);

    bool nantrace = metal_nan_trace();
    int  nanstage = metal_nan_stage() >= 2;
    if (n > 1 && !nantrace && !nanstage && (xdim & 511) == 0)
        xdim += 64;
    // RUNNER_METAL_TIMING=1: split a forward into the CPU time spent encoding
    // dispatches and the GPU time actually executing them. Decode on Metal is
    // slower than CPU on an M1 and the two candidate explanations -- encode
    // overhead at ~420 dispatches per token, versus the kernels themselves --
    // are indistinguishable from throughput alone.
    int timing = metal_timing_on();
    double t_enc0 = timing ? CFAbsoluteTimeGetCurrent() : 0;
    // Partial split: only the leading gpu_layers run here.
    int n_gpu_layers = m->gpu_layers > 0 && m->gpu_layers < m->n_layer
                     ? m->gpu_layers : m->n_layer;
    bool conc_ok = (n == 1 || g->mpp_lib != nil) &&
                   !m->deepseek2 && !g->lora_a && !m->lora && !nantrace && !nanstage &&
                   !g->tapbuf && m->n_expert == 0 && !m->qwen35 && !m->granite_hybrid &&
                   !m->nemotron_h && !m->lfm2 && m->n_embd_ple == 0 && !m->hyper_conn;
    for (int l = 0; conc_ok && l < n_gpu_layers; l++) {
        const layer_t *ly = &m->layers[l];
        if (ly->is_moe || ly->moe_gemma || ly->recurrent || ly->ple_gate) conc_ok = false;
    }
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = conc_ok
        ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
        : [cb computeCommandEncoder];
    g->conc_enc = conc_ok;

    metal_fwd F = { m, g, cb, e, n, pos, n_embd, q_dim, kv_dim, xdim, n_gpu_layers,
                    nantrace, nanstage, timing, false, nil };
    for (int l = 0; l < n_gpu_layers; l++)
        if (!metal_fwd_layer(&F, l)) { g->conc_enc = false; return NULL; }
    g->conc_enc = false;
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
    g->xh_src = nil;
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    // [enorm(e) ; hnorm(h)] per pair, then eh_proj over the pairs into the block's residual rows
    enc_rmsnorm_n(g, e, g->mtp_in, 0, g->mtp_cat, 0, g->mtp_enorm, E, m->rms_eps, n, E, 2 * E);
    enc_rmsnorm_n(g, e, g->mtp_in, foff((size_t)64 * E), g->mtp_cat, foff((size_t)E), g->mtp_hnorm, E,
                  m->rms_eps, n, E, 2 * E);
    enc_mv_n(g, e, m, m->mtp_eh_proj, g->mtp_cat, 0, g->x, 0, 2 * E, E, nil, n, 2 * E, E);
    metal_fwd F = { m, g, cb, e, n, pos, E, q_dim, kv_dim, xdim, m->n_layer, false, 0, 0, false, nil };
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
    g->xh_src = nil;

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
#ifdef METAL_HAS_VISION
        const float *mm_e = runner_mm_emb_at(ms->mm_turn, pos[c]);
        if (mm_e) {
            memcpy(xp, mm_e, sizeof(float) * (size_t)n_embd);
            continue;
        }
#endif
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
struct ink2_mtl_step_prog;
struct ink2_mtl_prompt_prog;

typedef struct { id<MTLBuffer> rows, scale; size_t bytes, off; int n_scale; } ink2_mtl_tensor;
struct gpu_ink2 {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLLibrary> lib;            // the Inkling library (ink2_library)
    id<MTLLibrary> mpp_lib;        // Metal 4 MPP TensorOps library (Apple10 / Apple M5+, built lazily at T >= 16)
    bool mpp_capable, mpp_tried;
    id<MTLResidencySet> rset;
    bool rset_dirty;
    ink2_mtl_tensor *t;            // off: TEST-ONLY, the rows that many bytes into their buffer (gpu_ink2_test_put_offset)
    int n, cap;
    size_t bytes;
    int test_put_off;
    pthread_mutex_t lock;
    id<MTLComputePipelineState> mv[T_Q2_0 + 1];
    id<MTLComputePipelineState> mvg[T_Q2_0 + 1], mvg_f32;
    id<MTLComputePipelineState> moe_mv[T_Q2_0 + 1], moe_gua[T_Q2_0 + 1];
    id<MTLComputePipelineState> moe_mvg[T_Q2_0 + 1], moe_guag[T_Q2_0 + 1];
    id<MTLComputePipelineState> moe_mvg_grp[T_Q2_0 + 1], moe_guag_grp[T_Q2_0 + 1];
    id<MTLComputePipelineState> mpp_pack_xh, mpp_moe_tiles, mpp_ink2_fa;
    id<MTLComputePipelineState> mpp_mm16[T_Q2_0 + 1], mpp_mm[T_Q2_0 + 1], mpp_mm128[T_Q2_0 + 1], mpp_moe[T_Q2_0 + 1];
    id<MTLComputePipelineState> p_rms, p_msgnorm, p_msgcomb, p_add, p_copy, p_softcap;
    id<MTLComputePipelineState> p_dattn_ix_t, p_dattn, p_step_read_t1;
    id<MTLComputePipelineState> p_sclip, p_kv_prep, p_kvst_q8_test, p_sconv, p_cstore, p_sconv_t1, p_bank_t, p_gate;
    id<MTLComputePipelineState> p_gqa_chunk, p_gqa_reduce, p_gqa_reduce_gate;
    id<MTLComputePipelineState> p_rscores_exact, p_rscores_fast, p_rscores_t1, p_rtopk_slots, p_hroute_slots, p_moe_eoff;
    id<MTLComputePipelineState> p_swiglu_slots, p_msum_slots;
    id<MTLComputePipelineState> p_test_ptanh, p_test_pexpf;
    id<MTLBuffer> dummy;
    id<MTLBuffer> x, y;
    gpu_t *wraps;                 // Qwen4's shared-memory views of the GGUF mappings
    id<MTLComputePipelineState> attn_logits, attn_values;
    id<MTLComputePipelineState> moe_iq3_xxs, moe_nvfp4, moe_iq4_nl;
    id<MTLBuffer> moe_tiles;
    id<MTLBuffer> attn_relative, attn_sink, attn_scores;
    id<MTLBuffer> aq, aatt, apos, gqa_ml, gqa_o;
    id<MTLBuffer> bxq, bxk, bxv, blin_k, blin_v, bdyn_k, bdyn_v, brs, bga, bout;
    id<MTLBuffer> mx, mm, mout, mgh, md, mfa, mga;
    id<MTLBuffer> ex, eo, eact, eswiglu, edn, rsc, rwt, rch, rmg, rbr, slot_ex, slot_wt;
    id<MTLBuffer> moe_colmap, moe_eoff, esc_buf, cap_buf;
    id<MTLBuffer> mpp_xh, mpp_xsc, mpp_tiles;
    struct ink2_mtl_step_prog *step;
    struct ink2_mtl_prompt_prog *prompt;
    long n_steps, n_step_xfer, n_step_app_xfer;
    long n_prompts, n_prompt_copies, n_prompt_app_xfer;
    bool test_mv_ref, test_attn_ref;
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
    bool moe_grp_tried[2][T_Q2_0 + 1];
    bool step_t1_tried, rscores_t1_tried, gqa_gate_tried, moe_eoff_tried;
    struct qwen4_fast_graph *q4_graph;
};
static void qwen4_fast_graph_free(struct qwen4_fast_graph *q4);
static void ink2_mtl_step_free(gpu_ink2 *h);
static void ink2_mtl_prompt_free(gpu_ink2 *h);
static _Atomic unsigned long g_ink2_mtl_grows;
static _Atomic unsigned long g_ink2_mpp_moe_dispatches;
static _Atomic int g_ink2_last_mpp_capable;
unsigned long gpu_ink2_mpp_moe_dispatches(void) { return g_ink2_mpp_moe_dispatches; }
bool gpu_ink2_mpp_available(void) {
    return atomic_load(&g_ink2_last_mpp_capable) != 0 && metal_mm_on() && metal_moe_mm_on();
}

static void ink2_rset_add(gpu_ink2 *h, id<MTLBuffer> buf) {
    if (!h || !h->rset || !buf) return;
    if (@available(macOS 15.0, *)) {
        [h->rset addAllocation:buf];
        h->rset_dirty = true;
    }
}
static void ink2_rset_remove(gpu_ink2 *h, id<MTLBuffer> buf) {
    if (!h || !h->rset || !buf) return;
    if (@available(macOS 15.0, *)) {
        [h->rset removeAllocation:buf];
        h->rset_dirty = true;
    }
}
static void ink2_rset_commit(gpu_ink2 *h) {
    if (!h || !h->rset || !h->rset_dirty) return;
    if (@available(macOS 15.0, *)) {
        [h->rset commit];
        h->rset_dirty = false;
    }
}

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
    if (@available(macOS 15.0, *)) {
        const char *no_rs = getenv("RUNNER_METAL_RESIDENCY");
        if (!no_rs || strcmp(no_rs, "0") != 0) {
            MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
            rsd.initialCapacity = 1024;
            NSError *rerr = nil;
            h->rset = [dev newResidencySetWithDescriptor:rsd error:&rerr];
            [rsd release];
            if (h->rset) [h->q addResidencySet:h->rset];
        }
    }
    h->dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    if (!h->dummy) { gpu_ink2_free(h); return NULL; }
    memset(h->dummy.contents, 0, 64);
    ink2_rset_add(h, h->dummy);

    for (size_t i = 0; i < sizeof(MV_KERNELS) / sizeof(*MV_KERNELS); i++)
        h->mv[MV_KERNELS[i].type] =
            mk_pipeline(dev, lib, [NSString stringWithUTF8String:MV_KERNELS[i].name]);
    h->mv[T_Q2_0] = mk_pipeline(h->dev, h->lib, @"k_mv_q2_0");
    for (size_t i = 0; i < sizeof(MVG_KERNELS) / sizeof(*MVG_KERNELS); i++)
        h->mvg[MVG_KERNELS[i].type] =
            mk_pipeline(dev, lib, [NSString stringWithUTF8String:MVG_KERNELS[i].name]);
    h->mvg_f32 = mk_pipeline(dev, lib, @"k_mvg_f32");
    for (size_t i = 0; i < sizeof(MOE_MV_KERNELS) / sizeof(*MOE_MV_KERNELS); i++)
        h->moe_mv[MOE_MV_KERNELS[i].type] =
            mk_pipeline(dev, lib, [NSString stringWithUTF8String:MOE_MV_KERNELS[i].name]);
    h->moe_mv[T_Q2_0] = mk_pipeline(h->dev, h->lib, @"k_moe_mv_q2_0");
    for (size_t i = 0; i < sizeof(MOE_GUA_KERNELS) / sizeof(*MOE_GUA_KERNELS); i++)
        h->moe_gua[MOE_GUA_KERNELS[i].type] =
            mk_pipeline(dev, lib, [NSString stringWithUTF8String:MOE_GUA_KERNELS[i].name]);
    for (size_t i = 0; i < sizeof(MOE_MVG_KERNELS) / sizeof(*MOE_MVG_KERNELS); i++)
        h->moe_mvg[MOE_MVG_KERNELS[i].type] =
            mk_pipeline(dev, lib, [NSString stringWithUTF8String:MOE_MVG_KERNELS[i].name]);
    for (size_t i = 0; i < sizeof(MOE_GUAG_KERNELS) / sizeof(*MOE_GUAG_KERNELS); i++)
        h->moe_guag[MOE_GUAG_KERNELS[i].type] =
            mk_pipeline(dev, lib, [NSString stringWithUTF8String:MOE_GUAG_KERNELS[i].name]);

    h->mpp_capable = metal_device_supports_mpp(dev);
    atomic_store(&g_ink2_last_mpp_capable, h->mpp_capable ? 1 : 0);

    h->p_rms           = mk_pipeline(h->dev, h->lib, @"k_ink2_rms_rows");
    h->p_msgnorm       = mk_pipeline(h->dev, h->lib, @"k_ink2_msg_norm");
    h->p_msgcomb       = mk_pipeline(h->dev, h->lib, @"k_ink2_msg_comb");
    h->p_add           = mk_pipeline(h->dev, h->lib, @"k_ink2_add");
    h->p_copy          = mk_pipeline(h->dev, h->lib, @"k_ink2_copy");
    h->p_softcap       = mk_pipeline(h->dev, h->lib, @"k_ink2_softcap");
    h->p_dattn_ix_t    = mk_pipeline(h->dev, h->lib, @"k_ink2_depth_attn_ix_t");
    h->p_dattn         = mk_pipeline(h->dev, h->lib, @"k_ink2_depth_attn");
    h->p_sclip         = mk_pipeline(h->dev, h->lib, @"k_ink2_scaled_clip");
    h->p_kv_prep       = mk_pipeline(h->dev, h->lib, @"k_ink2_kv_prep");
    h->p_kvst_q8_test  = mk_pipeline(h->dev, h->lib, @"k_ink2_kv_store_q8_test");
    h->p_sconv         = mk_pipeline(h->dev, h->lib, @"k_ink2_short_conv");
    h->p_cstore        = mk_pipeline(h->dev, h->lib, @"k_ink2_conv_store");
    h->p_bank_t        = mk_pipeline(h->dev, h->lib, @"k_ink2_bank_t");
    h->p_gate          = mk_pipeline(h->dev, h->lib, @"k_ink2_gate");
    h->p_gqa_chunk     = mk_pipeline(h->dev, h->lib, @"k_ink2_gqa_chunk");
    h->p_gqa_reduce    = mk_pipeline(h->dev, h->lib, @"k_ink2_gqa_reduce");
    h->p_rscores_exact = mk_pipeline(h->dev, h->lib, @"k_ink2_route_scores_exact");
    h->p_rscores_fast  = mk_pipeline(h->dev, h->lib, @"k_ink2_route_scores_fast");
    h->p_rtopk_slots   = mk_pipeline(h->dev, h->lib, @"k_ink2_route_topk_slots");
    h->p_hroute_slots  = mk_pipeline(h->dev, h->lib, @"k_ink2_host_route_slots");
    h->p_swiglu_slots  = mk_pipeline(h->dev, h->lib, @"k_ink2_swiglu_slots");
    h->p_msum_slots    = mk_pipeline(h->dev, h->lib, @"k_ink2_moe_sum_slots");
    h->p_test_ptanh    = mk_pipeline(h->dev, h->lib, @"k_ink2_test_ptanh");
    h->p_test_pexpf    = mk_pipeline(h->dev, h->lib, @"k_ink2_test_pexpf");

    h->attn_logits = mk_pipeline(h->dev, h->lib, @"k_ink2_logits");
    h->attn_values = mk_pipeline(h->dev, h->lib, @"k_ink2_weighted_values");
    h->moe_iq3_xxs = mk_pipeline(h->dev, h->lib, @"k_ink2_moe_iq3_xxs");
    h->moe_nvfp4   = mk_pipeline(h->dev, h->lib, @"k_ink2_moe_nvfp4");
    h->moe_iq4_nl  = mk_pipeline(h->dev, h->lib, @"k_ink2_moe_iq4_nl");
    h->moe_tiles   = [h->dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
    ink2_rset_add(h, h->moe_tiles);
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
    ink2_rset_add(h, d.rows);
    ink2_rset_add(h, d.scale);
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
    bool gx = false, gy = false;
    if (x_bytes > x.length) {
        x = [h->dev newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
        gx = true;
    }
    if (y_bytes > y.length) {
        y = [h->dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];
        gy = true;
    }
    if (!x || !y) {
        if (x != h->x) [x release];
        if (y != h->y) [y release];
        return false;
    }
    if (x != h->x) {
        ink2_rset_remove(h, h->x);
        [h->x release];
        h->x = x;
        ink2_rset_add(h, h->x);
        if (gx) atomic_fetch_add(&g_ink2_mtl_grows, 1);
    }
    if (y != h->y) {
        ink2_rset_remove(h, h->y);
        [h->y release];
        h->y = y;
        ink2_rset_add(h, h->y);
        if (gy) atomic_fetch_add(&g_ink2_mtl_grows, 1);
    }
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
    if (h->q4_graph) {
        qwen4_fast_graph_free(h->q4_graph);
        h->q4_graph = NULL;
    }
    ink2_mtl_step_free(h);
    ink2_mtl_prompt_free(h);
    if (@available(macOS 15.0, *)) {
        if (h->rset) {
            if (h->q) [h->q removeResidencySet:h->rset];
            [h->rset endResidency];
            [h->rset release];
            h->rset = nil;
        }
    }
    for (int i = 0; i < h->n; i++) {
        [h->t[i].rows release];
        [h->t[i].scale release];
    }
    free(h->t);
    if (h->wraps) {
        for (int i = 0; i < h->wraps->n_wbuf; i++) [h->wraps->wbuf[i] release];
        free(h->wraps);
    }
    for (size_t i = 0; i < sizeof h->mv / sizeof *h->mv; i++) {
        [h->mv[i] release];
        [h->mvg[i] release];
        [h->moe_mv[i] release];
        [h->moe_gua[i] release];
        [h->moe_mvg[i] release];
        [h->moe_guag[i] release];
        [h->moe_mvg_grp[i] release];
        [h->moe_guag_grp[i] release];
        [h->mpp_mm16[i] release];
        [h->mpp_mm[i] release];
        [h->mpp_mm128[i] release];
        [h->mpp_moe[i] release];
    }
    [h->mvg_f32 release];
    [h->mpp_pack_xh release]; [h->mpp_moe_tiles release]; [h->mpp_ink2_fa release];
    [h->p_rms release]; [h->p_msgnorm release]; [h->p_msgcomb release];
    [h->p_add release]; [h->p_copy release]; [h->p_softcap release];
    [h->p_dattn_ix_t release]; [h->p_dattn release]; [h->p_step_read_t1 release];
    [h->p_sclip release]; [h->p_kv_prep release]; [h->p_kvst_q8_test release];
    [h->p_sconv release]; [h->p_cstore release]; [h->p_sconv_t1 release]; [h->p_bank_t release]; [h->p_gate release];
    [h->p_gqa_chunk release]; [h->p_gqa_reduce release]; [h->p_gqa_reduce_gate release];
    [h->p_rscores_exact release]; [h->p_rscores_fast release]; [h->p_rscores_t1 release]; [h->p_rtopk_slots release];
    [h->p_hroute_slots release]; [h->p_moe_eoff release];
    [h->p_swiglu_slots release]; [h->p_msum_slots release];
    [h->p_test_ptanh release]; [h->p_test_pexpf release];
    // RUNNER_QWEN4_METAL_CPU_ORDER's twins, each retained when it was built (q4co_product_locked)
    int co_released[2] = { 0, 0 };
    for (size_t i = 0; i < sizeof h->co_native / sizeof *h->co_native; i++) {
        if (h->co_native[i]) { [h->co_native[i] release]; h->co_native[i] = nil; co_released[0]++; }
        if (h->co_batched[i]) { [h->co_batched[i] release]; h->co_batched[i] = nil; co_released[1]++; }
    }
    if (getenv("RUNNER_TEST_METAL_HELD_AFTER_FREE") && (co_released[0] || co_released[1]))
        fprintf(stderr, "test: the CPU-order products released %d native and %d batched pipelines\n",
                co_released[0], co_released[1]);
    id<MTLBuffer> sbufs[] = {
        h->dummy, h->x, h->y, h->moe_tiles,
        h->attn_relative, h->attn_sink, h->attn_scores,
        h->aq, h->aatt, h->apos, h->gqa_ml, h->gqa_o,
        h->bxq, h->bxk, h->bxv, h->blin_k, h->blin_v, h->bdyn_k, h->bdyn_v, h->brs, h->bga, h->bout,
        h->mx, h->mm, h->mout, h->mgh, h->md, h->mfa, h->mga,
        h->ex, h->eo, h->eact, h->eswiglu, h->edn, h->rsc, h->rwt, h->rch, h->rmg, h->rbr,
        h->slot_ex, h->slot_wt, h->moe_colmap, h->moe_eoff, h->esc_buf, h->cap_buf,
        h->mpp_xh, h->mpp_xsc, h->mpp_tiles,
        h->lora_x, h->lora_y, h->lora_t,
        h->qwen_k, h->qwen_v, h->qwen_rows, h->qwen_state
    };
    for (size_t i = 0; i < sizeof sbufs / sizeof *sbufs; i++) [sbufs[i] release];
    [h->attn_logits release];
    [h->attn_values release];
    [h->moe_iq3_xxs release];
    [h->moe_nvfp4 release];
    [h->moe_iq4_nl release];
    [h->lora_a release]; [h->lora_b release];
    [h->qwen_attn release];
    [h->qa_scores release];
    [h->qa_values release];
    [h->qwen_dn release];
    pthread_mutex_destroy(&h->lock);
    [h->q release];
    [h->mpp_lib release];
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
    if (bytes == 0) bytes = 16;
    if ((*dst).length >= bytes) return true;
    id<MTLBuffer> buf = [h->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf) return false;
    ink2_rset_remove(h, *dst);
    [*dst release];
    *dst = buf;
    ink2_rset_add(h, buf);
    atomic_fetch_add(&g_ink2_mtl_grows, 1);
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

static bool q4_fast_eligible(const model_t *m, int n, int pos);
static struct qwen4_fast_graph *q4_fast_get(model_t *m);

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
    if (!ordered && q4_fast_eligible(m, 1, 0))
        (void)q4_fast_get(m);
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

static _Atomic unsigned long metal_qwen_dn_dispatches;
unsigned long gpu_metal_qwen4_dn_dispatches(void) { return metal_qwen_dn_dispatches; }
static _Atomic unsigned long metal_qwen_qsa_dispatches;
unsigned long gpu_metal_qwen4_qsa_dispatches(void) { return metal_qwen_qsa_dispatches; }

// ---- Single-Command-Buffer 40-Layer Qwen4 Metal Graph ------------------------

typedef struct { int E, hc, xs, ms, is, n_col; } hc_args_m;
typedef struct { int E, hc, hcd, K, dil, hist, n; } ple4_args_m;
typedef struct {
    int pos, n_rows, H, D, R, gb, G, kraw_cap, g0;
    float eps;
} qsa_args_m;

struct qwen4_fast_graph {
    gpu_t        *g;
    int           n_layer;
    bool          init_failed;
    id<MTLBuffer> x_hc, dn_conv, ple4_hist, qsa_kraw, qsa_kgrp, logits_view;
    id<MTLBuffer> *hc_anorm, *hc_fnorm;
    id<MTLBuffer> hc_hnorm;
    id<MTLBuffer> ple4_nk, ple4_nq, ple4_nc, ple4_cw;
    id<MTLBuffer> *idx_qn, *idx_kn;
    int           batch_cap;
    id<MTLBuffer> hc_xn, hc_lo, hc_gate;
    id<MTLBuffer> ple4_emb, ple4_key, ple4_qry, ple4_gated, ple4_val;
    id<MTLBuffer> qsa_q, qsa_k, qsa_sc, qsa_keep, qsa_masked;
    id<MTLComputePipelineState> p_mrope_3d;
    id<MTLBuffer> mrope_pos3, mrope_gpos3;
    int           pos_base, g0_base;
    id<MTLBuffer> head_out;
    size_t        head_out_cap;
    int           head_ready_n;
    id<MTLBuffer> dn_conv_keep, dn_state_keep, ple4_hist_keep_buf;
    int           keep_cap;
};

static void qwen4_fast_graph_free(struct qwen4_fast_graph *q4) {
    if (!q4) return;
    for (int l = 0; l < q4->n_layer; l++) {
        if (q4->hc_anorm) [q4->hc_anorm[l] release];
        if (q4->hc_fnorm) [q4->hc_fnorm[l] release];
        if (q4->idx_qn)   [q4->idx_qn[l] release];
        if (q4->idx_kn)   [q4->idx_kn[l] release];
    }
    free(q4->hc_anorm); free(q4->hc_fnorm);
    free(q4->idx_qn);   free(q4->idx_kn);
    [q4->p_mrope_3d release];
    id<MTLBuffer> bufs[] = {
        q4->x_hc, q4->dn_conv, q4->ple4_hist, q4->qsa_kraw, q4->qsa_kgrp, q4->logits_view,
        q4->hc_hnorm, q4->ple4_nk, q4->ple4_nq, q4->ple4_nc, q4->ple4_cw,
        q4->hc_xn, q4->hc_lo, q4->hc_gate,
        q4->ple4_emb, q4->ple4_key, q4->ple4_qry, q4->ple4_gated, q4->ple4_val,
        q4->qsa_q, q4->qsa_k, q4->qsa_sc, q4->qsa_keep, q4->qsa_masked,
        q4->mrope_pos3, q4->mrope_gpos3, q4->head_out,
        q4->dn_conv_keep, q4->dn_state_keep, q4->ple4_hist_keep_buf
    };
    for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) [bufs[i] release];
    if (q4->g) gpu_release_state(q4->g, q4->n_layer);
    free(q4);
}

static id<MTLBuffer> q4_rebind_host_f32(id<MTLDevice> dev, float **host_p, size_t n_floats) {
    if (!host_p || !*host_p || !n_floats) return nil;
    const size_t page = (size_t)vm_page_size;
    const size_t bytes = sizeof(float) * n_floats;
    const size_t rounded = (bytes + page - 1) / page * page;
    void *mem = NULL;
    if (posix_memalign(&mem, page, rounded) != 0 || !mem) return nil; // portability: ok (Darwin-only Metal source)
    memset(mem, 0, rounded);
    memcpy(mem, *host_p, bytes);
    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:mem length:rounded
                                            options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) { free(mem); return nil; }
    free(*host_p);
    *host_p = (float *)mem;
    return b;
}

static id<MTLBuffer> q4_alloc_keep_f32(id<MTLDevice> dev, const float *existing,
                                       size_t n_floats, float **mem_out) {
    *mem_out = NULL;
    if (!n_floats) return nil;
    const size_t page = (size_t)vm_page_size;
    const size_t bytes = sizeof(float) * n_floats;
    const size_t rounded = (bytes + page - 1) / page * page;
    void *mem = NULL;
    if (posix_memalign(&mem, page, rounded) != 0 || !mem) return nil; // portability: ok (Darwin-only Metal source)
    memset(mem, 0, rounded);
    if (existing) memcpy(mem, existing, bytes);
    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:mem length:rounded
                                            options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) { free(mem); return nil; }
    *mem_out = (float *)mem;
    return b;
}

static bool q4_ensure_keep(struct qwen4_fast_graph *q4, model_t *m, int n) {
    if (n <= 1 || n > m->spec_batch) return false;
    if (m->ssm.state != 128 || m->ssm.v_heads <= 0 || (m->ssm.inner / m->ssm.v_heads) % 16 != 0)
        return false;
    if (q4->keep_cap >= m->spec_batch && q4->dn_conv_keep && q4->dn_state_keep &&
        (m->ple4_layer < 0 || q4->ple4_hist_keep_buf))
        return true;
    if (!q4->g->p_dn_conv_keep || !q4->g->p_dn_recur4_keep || !q4->g->p_trace_copy)
        return false;
    id<MTLDevice> dev = q4->g->dev;
    size_t sb = (size_t)m->spec_batch;
    size_t n_rec = (size_t)model_rec_count(m);
    size_t convdim = (size_t)(2 * m->ssm.state * m->ssm.groups + m->ssm.inner);
    size_t histn = (size_t)(m->ssm.conv_kernel > 0 ? m->ssm.conv_kernel - 1 : 0);
    size_t hv = (size_t)(m->ssm.inner / m->ssm.v_heads);
    size_t conv_fl = sb * n_rec * (histn > 0 ? histn : 1) * convdim;
    size_t state_fl = sb * n_rec * (size_t)m->ssm.v_heads * hv * hv;
    float *mc = NULL, *ms = NULL, *mp = NULL;
    id<MTLBuffer> ck = q4->dn_conv_keep ? q4->dn_conv_keep : q4_alloc_keep_f32(dev, m->ssm_conv_keep, conv_fl, &mc);
    id<MTLBuffer> sk = q4->dn_state_keep ? q4->dn_state_keep : q4_alloc_keep_f32(dev, m->ssm_state_keep, state_fl, &ms);
    id<MTLBuffer> pk = q4->ple4_hist_keep_buf;
    if (m->ple4_layer >= 0 && !pk) {
        size_t hist = (size_t)(m->ple4_conv_kernel - 1) * (size_t)m->ple4_ngram;
        size_t hcd = (size_t)m->hc_count * (size_t)m->n_embd;
        pk = q4_alloc_keep_f32(dev, m->ple4_hist_keep, (hist + sb) * hcd, &mp);
    }
    if (!ck || !sk || (m->ple4_layer >= 0 && !pk)) {
        if (mc) { release_buf(ck); free(mc); }
        if (ms) { release_buf(sk); free(ms); }
        if (mp) { release_buf(pk); free(mp); }
        return false;
    }
    if (mc) { free(m->ssm_conv_keep); m->ssm_conv_keep = mc; q4->dn_conv_keep = ck; }
    if (ms) { free(m->ssm_state_keep); m->ssm_state_keep = ms; q4->dn_state_keep = sk; }
    if (mp) { free(m->ple4_hist_keep); m->ple4_hist_keep = mp; q4->ple4_hist_keep_buf = pk; }
    q4->keep_cap = m->spec_batch;
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> rs = (id<MTLResidencySet>)q4->g->rset;
        if (rs) {
            [rs addAllocation:q4->dn_conv_keep];
            [rs addAllocation:q4->dn_state_keep];
            if (q4->ple4_hist_keep_buf) [rs addAllocation:q4->ple4_hist_keep_buf];
            [rs commit];
            [rs requestResidency];
        }
    }
    return true;
}

static bool q4_fast_eligible(const model_t *m, int n, int pos) {
    const gpu_ink2 *h = m ? m->metal_products : NULL;
    if (!h || !m->qwen4_text_export || m->n_embd < 256 || !h->wraps || !h->qwen_k || !h->qwen_v || !h->qwen_state || h->qwen_ordered)
        return false;
    if (n < 1 || n > m->n_batch || pos < 0 || pos + n > m->n_ctx) return false;
    if (!metal_mm_on() && metal_mv_state() == MV_OFF) return false;
    if (m->tape || m->ple4_tape || m->qsa_tape || m->lora || m->full || m->want_hidden) return false;
    if (m->moe_host || m->moe_hot_slot || m->clef || m->kv_tap) return false;
    int kk = model_kv_kind_k(m), vk = model_kv_kind_v(m);
    if (kk < 0 || kk > 2 || vk < 0 || vk > 2) return false;
    if (m->ple4_layer >= 0 && (m->ple4_conv_kernel - 1) * m->ple4_ngram > 32) return false;
    if (m->qsa_kraw && m->qsa_budget + m->qsa_ratio > 2056) return false;
    if (model_moe_replay_on() || model_qsa_replay_on() || model_qsa_trace_on()) return false;
    const char * const guards[] = {
        "RUNNER_DEBUG_ACT", "RUNNER_ACT_TRACE", "RUNNER_LAYER_SIM",
        "RUNNER_METAL_NAN_TRACE",
        "RUNNER_TEST_QWEN4_ATTN_CHECK", "RUNNER_TEST_QWEN4_DN_CHECK",
        "RUNNER_TEST_METAL_QWEN4_ATTN_FAILURE", "RUNNER_TEST_METAL_PRODUCT_BUFFERS",
        "RUNNER_METAL_INJECT_FAILURE", "RUNNER_METAL_INIT_INJECT_FAILURE"
    };
    for (size_t i = 0; i < sizeof guards / sizeof *guards; i++) {
        const char *v = getenv(guards[i]);
        if (v && *v && strcmp(v, "0")) return false;
    }
    for (int l = 0; l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        if (!metal_tensor_type_ok_as(ly->hc_attn_down, false, true) ||
            !metal_tensor_type_ok_as(ly->hc_attn_inject, false, true) ||
            !metal_tensor_type_ok_as(ly->hc_attn_up, false, true) ||
            !metal_tensor_type_ok_as(ly->hc_ffn_down, false, true) ||
            !metal_tensor_type_ok_as(ly->hc_ffn_inject, false, true) ||
            !metal_tensor_type_ok_as(ly->hc_ffn_up, false, true))
            return false;
        if (ly->ple4 &&
            (!metal_tensor_type_ok_as(ly->ple4_key, false, true) ||
             !metal_tensor_type_ok_as(ly->ple4_value, false, true)))
            return false;
        if (ly->idx_wq && m->qsa_kraw &&
            (!metal_tensor_type_ok_as(ly->idx_wq, false, true) ||
             !metal_tensor_type_ok_as(ly->idx_wk, false, true)))
            return false;
        if (ly->is_moe) {
            if (!ly->ffn_gate_inp || !ly->ffn_up_exps || !ly->ffn_down_exps) return false;
            if (!metal_tensor_type_ok(ly->ffn_gate_inp, false) ||
                (ly->ffn_gate_exps && !metal_tensor_type_ok(ly->ffn_gate_exps, true)) ||
                !metal_tensor_type_ok(ly->ffn_up_exps, true) ||
                !metal_tensor_type_ok(ly->ffn_down_exps, true))
                return false;
            if (ly->w_up_shexp &&
                (!metal_tensor_type_ok_as(ly->w_up_shexp, false, true) ||
                 !metal_tensor_type_ok_as(ly->w_down_shexp, false, true) ||
                 (ly->w_gate_shexp && !metal_tensor_type_ok_as(ly->w_gate_shexp, false, true)) ||
                 (ly->ffn_gate_inp_shexp && !metal_tensor_type_ok_as(ly->ffn_gate_inp_shexp, false, true))))
                return false;
        }
    }
    return metal_tensor_type_ok_as(m->hc_head_down, false, true) &&
           metal_tensor_type_ok_as(m->hc_head_up, false, true) &&
           metal_tensor_type_ok_as(m->output, false, true);
}

static bool q4_ensure_batch(struct qwen4_fast_graph *q4, model_t *m, int n) {
    if (!metal_ensure_batch(q4->g, m, n)) return false;
    if (n <= q4->batch_cap) return true;
    id<MTLDevice> dev = q4->g->dev;
    size_t nb = (size_t)n;
    size_t E = (size_t)m->n_embd, hc = (size_t)m->hc_count, hcd = hc * E;
    size_t lr = (size_t)m->hc_low_rank;
    id<MTLBuffer> xn   = new_f32_scratch(dev, nb * hcd);
    id<MTLBuffer> lo   = new_f32_scratch(dev, nb * (lr + hc));
    id<MTLBuffer> gate = new_f32_scratch(dev, nb * hcd);
    if (!metal_buffer_ok(xn) || !metal_buffer_ok(lo) || !metal_buffer_ok(gate)) {
        release_buf(xn); release_buf(lo); release_buf(gate);
        return false;
    }
    id<MTLBuffer> pemb = nil, pkey = nil, pqry = nil, pgat = nil, pval = nil;
    if (m->ple4_layer >= 0) {
        size_t ed = (size_t)(m->ple4_n_heads * m->ple4_head_dim);
        pemb = new_f32_scratch(dev, nb * ed);
        pkey = new_f32_scratch(dev, nb * hcd);
        pqry = new_f32_scratch(dev, nb * hcd);
        pgat = new_f32_scratch(dev, nb * hcd);
        pval = new_f32_scratch(dev, nb * E);
        if (!metal_buffer_ok(pemb) || !metal_buffer_ok(pkey) || !metal_buffer_ok(pqry) ||
            !metal_buffer_ok(pgat) || !metal_buffer_ok(pval)) {
            release_buf(xn); release_buf(lo); release_buf(gate);
            release_buf(pemb); release_buf(pkey); release_buf(pqry); release_buf(pgat); release_buf(pval);
            return false;
        }
    }
    id<MTLBuffer> qq = nil, qk = nil, qsc = nil, qkp = nil, qmk = nil;
    if (m->qsa_kraw) {
        size_t H = (size_t)m->qwen4_index_heads, D = (size_t)m->qwen4_index_dim;
        size_t G = (size_t)(m->qsa_groups > 0 ? m->qsa_groups : 1);
        qq  = new_f32_scratch(dev, nb * H * D);
        qk  = new_f32_scratch(dev, nb * D);
        qsc = new_f32_scratch(dev, nb * G);
        qkp = [dev newBufferWithLength:nb * G options:MTLResourceStorageModeShared];
        qmk = [dev newBufferWithLength:nb * sizeof(int) options:MTLResourceStorageModeShared];
        if (!metal_buffer_ok(qq) || !metal_buffer_ok(qk) || !metal_buffer_ok(qsc) ||
            !metal_buffer_ok(qkp) || !metal_buffer_ok(qmk)) {
            release_buf(xn); release_buf(lo); release_buf(gate);
            release_buf(pemb); release_buf(pkey); release_buf(pqry); release_buf(pgat); release_buf(pval);
            release_buf(qq); release_buf(qk); release_buf(qsc); release_buf(qkp); release_buf(qmk);
            return false;
        }
    }
    id<MTLBuffer> mp3  = new_shared_buf(dev, nb * 3u * sizeof(int32_t));
    id<MTLBuffer> mgp3 = new_shared_buf(dev, (nb + 4u) * 3u * sizeof(int32_t));
    if (!metal_buffer_ok(mp3) || !metal_buffer_ok(mgp3)) {
        release_buf(xn); release_buf(lo); release_buf(gate);
        release_buf(pemb); release_buf(pkey); release_buf(pqry); release_buf(pgat); release_buf(pval);
        release_buf(qq); release_buf(qk); release_buf(qsc); release_buf(qkp); release_buf(qmk);
        release_buf(mp3); release_buf(mgp3);
        return false;
    }
    release_buf(q4->hc_xn); release_buf(q4->hc_lo); release_buf(q4->hc_gate);
    release_buf(q4->mrope_pos3); release_buf(q4->mrope_gpos3);
    q4->hc_xn = xn; q4->hc_lo = lo; q4->hc_gate = gate;
    q4->mrope_pos3 = mp3; q4->mrope_gpos3 = mgp3;
    if (m->ple4_layer >= 0) {
        release_buf(q4->ple4_emb); release_buf(q4->ple4_key); release_buf(q4->ple4_qry);
        release_buf(q4->ple4_gated); release_buf(q4->ple4_val);
        q4->ple4_emb = pemb; q4->ple4_key = pkey; q4->ple4_qry = pqry;
        q4->ple4_gated = pgat; q4->ple4_val = pval;
    }
    if (m->qsa_kraw) {
        release_buf(q4->qsa_q); release_buf(q4->qsa_k); release_buf(q4->qsa_sc);
        release_buf(q4->qsa_keep); release_buf(q4->qsa_masked);
        q4->qsa_q = qq; q4->qsa_k = qk; q4->qsa_sc = qsc;
        q4->qsa_keep = qkp; q4->qsa_masked = qmk;
    }
    q4->batch_cap = n;
    return true;
}

static struct qwen4_fast_graph *q4_fast_get(model_t *m) {
    gpu_ink2 *h = m->metal_products;
    if (h->q4_graph) return h->q4_graph->init_failed ? NULL : h->q4_graph;
    struct qwen4_fast_graph *q4 = calloc(1, sizeof *q4);
    if (!q4) return NULL;
    h->q4_graph = q4;
    q4->n_layer = m->n_layer;
    q4->init_failed = true;

    id<MTLDevice> dev = h->dev;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:k_metal_src]
                                           options:nil error:&err];
    if (!lib) return NULL;
    gpu_t *g = calloc(1, sizeof *g);
    if (!g) { [lib release]; return NULL; }
    q4->g = g;
    g->dev = [dev retain];
    g->queue = [h->q retain];
    g->q4_fast = true;
    g->mv_q4k_default = true;
    if (m->n_batch >= 16 && m->n_embd >= 256 && metal_device_supports_mpp(dev)) {
        char mwhy[256] = "";
        g->mpp_lib = mpp_library(dev, mwhy, sizeof mwhy);
    }
    metal_make_pipelines(m, g, dev, lib);
    [lib release];
    if (!metal_check_pipelines(m, g)) { q4->g = NULL; return NULL; }
    if (!g->p_hc_embed_init || !g->p_silu_scale || !g->p_hc_gate_mean || !g->p_hc_combine ||
        !g->p_hc_combine_rmsnorm || !g->p_dn_recur4 ||
        !g->p_ple4_gate || !g->p_ple4_conv || !g->p_ple4_slide ||
        !g->p_qsa_store || !g->p_qsa_kgroup || !g->p_qsa_score || !g->p_qsa_select || !g->p_attn_qsa)
        return NULL;

    {
        char ncwhy[256] = "";
        id<MTLLibrary> nclib = nc_library(dev, ncwhy, sizeof ncwhy);
        if (!nclib) return NULL;
        q4->p_mrope_3d = mk_pipeline(dev, nclib, @"nc_q4_mrope_3d");
        [nclib release];
        if (!q4->p_mrope_3d) return NULL;
    }

    for (int i = 0; i < h->wraps->n_wbuf; i++) {
        g->wbuf[i] = [h->wraps->wbuf[i] retain];
        g->wbuf_base[i] = h->wraps->wbuf_base[i];
        g->wbuf_end[i] = h->wraps->wbuf_end[i];
    }
    g->n_wbuf = h->wraps->n_wbuf;

    g->dummy = new_shared_buf(dev, 64);
    g->att_acc = new_shared_buf(dev, sizeof(float) * (size_t)m->n_head *
                                METAL_ATTN_MAX_CHUNKS * (size_t)model_head_dim(m, 0));
    g->att_ms = new_shared_buf(dev, sizeof(float) * (size_t)m->n_head *
                               METAL_ATTN_MAX_CHUNKS * 2);
    if (!metal_buffer_ok(g->dummy) || !metal_buffer_ok(g->att_acc) || !metal_buffer_ok(g->att_ms))
        return NULL;
    if (!metal_upload_constants(m, g, dev)) { q4->g = NULL; return NULL; }

    g->kreg = calloc((size_t)m->n_layer, sizeof(id));
    g->vreg = calloc((size_t)m->n_layer, sizeof(id));
    g->kreg_in = calloc((size_t)m->n_layer, sizeof(uint64_t));
    g->vreg_in = calloc((size_t)m->n_layer, sizeof(uint64_t));
    if (!g->kreg || !g->vreg || !g->kreg_in || !g->vreg_in) return NULL;
    for (int l = 0; l < m->n_layer; l++) {
        if (model_kv_owner(m, l) != l) continue;
        g->kreg[l] = [h->qwen_k retain];
        g->vreg[l] = [h->qwen_v retain];
        g->kreg_in[l] = model_k_byte_off(m, l);
        g->vreg_in[l] = model_v_byte_off(m, l);
    }
    g->kv_layers = m->n_layer;
    g->kv_mapped = m->n_ctx;
    g->kv_high = m->n_ctx;

    const int E = m->n_embd, hc = m->hc_count, hcd = hc * E;
    q4->x_hc = q4_rebind_host_f32(dev, &m->x_hc, (size_t)m->n_batch * (size_t)hcd);
    q4->logits_view = q4_rebind_host_f32(dev, &m->logits, (size_t)m->n_vocab);
    size_t conv_fl = m->ssm_conv_floats;
    if (!conv_fl) {
        size_t convdim = (size_t)(2 * m->ssm.state * m->ssm.groups + m->ssm.inner);
        conv_fl = (size_t)model_rec_count(m) * (size_t)(m->ssm.conv_kernel - 1) * convdim;
    }
    q4->dn_conv = q4_rebind_host_f32(dev, &m->ssm_conv_state, conv_fl);
    if (!q4->x_hc || !q4->logits_view || !q4->dn_conv) return NULL;
    g->dn_conv = [q4->dn_conv retain];
    g->dn_state = [h->qwen_state retain];

    if (m->ple4_layer >= 0) {
        int hist = (m->ple4_conv_kernel - 1) * m->ple4_ngram;
        q4->ple4_hist = q4_rebind_host_f32(dev, &m->ple4_conv_hist,
                                           (size_t)(hist + m->n_batch) * (size_t)hcd);
        const layer_t *ply = &m->layers[m->ple4_layer];
        q4->ple4_nk = f32_buf(dev, ply->ple4_norm_key, hcd);
        q4->ple4_nq = f32_buf(dev, ply->ple4_norm_query, hcd);
        q4->ple4_nc = f32_buf(dev, ply->ple4_norm_conv, hcd);
        q4->ple4_cw = f32_buf(dev, ply->ple4_conv_w, m->ple4_conv_kernel * hcd);
        if (!q4->ple4_hist || !metal_buffer_ok(q4->ple4_nk) || !metal_buffer_ok(q4->ple4_nq) ||
            !metal_buffer_ok(q4->ple4_nc) || !metal_buffer_ok(q4->ple4_cw))
            return NULL;
    }

    if (m->qsa_kraw) {
        size_t ns = (size_t)m->qsa_n_slots, D = (size_t)m->qwen4_index_dim;
        q4->qsa_kraw = q4_rebind_host_f32(dev, &m->qsa_kraw, ns * (size_t)m->qsa_kraw_cap * D);
        q4->qsa_kgrp = q4_rebind_host_f32(dev, &m->qsa_kgrp, ns * (size_t)m->qsa_groups * D);
        if (!q4->qsa_kraw || !q4->qsa_kgrp) return NULL;
    }

    q4->hc_anorm = calloc((size_t)m->n_layer, sizeof(id));
    q4->hc_fnorm = calloc((size_t)m->n_layer, sizeof(id));
    q4->idx_qn   = calloc((size_t)m->n_layer, sizeof(id));
    q4->idx_kn   = calloc((size_t)m->n_layer, sizeof(id));
    q4->hc_hnorm = f32_buf(dev, m->hc_head_norm, hcd);
    if (!q4->hc_anorm || !q4->hc_fnorm || !q4->idx_qn || !q4->idx_kn ||
        !metal_buffer_ok(q4->hc_hnorm))
        return NULL;
    for (int l = 0; l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        q4->hc_anorm[l] = f32_buf(dev, ly->hc_attn_norm, hcd);
        q4->hc_fnorm[l] = f32_buf(dev, ly->hc_ffn_norm, hcd);
        if (!metal_buffer_ok(q4->hc_anorm[l]) || !metal_buffer_ok(q4->hc_fnorm[l])) return NULL;
        if (ly->idx_wq && ly->idx_qnorm && ly->idx_knorm) {
            q4->idx_qn[l] = f32_buf(dev, ly->idx_qnorm, m->qwen4_index_dim);
            q4->idx_kn[l] = f32_buf(dev, ly->idx_knorm, m->qwen4_index_dim);
            if (!metal_buffer_ok(q4->idx_qn[l]) || !metal_buffer_ok(q4->idx_kn[l])) return NULL;
        }
    }

    if (!q4_ensure_batch(q4, m, 1)) return NULL;

    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> rs = (id<MTLResidencySet>)g->rset;
        bool created = false;
        if (!rs && [dev respondsToSelector:@selector(newResidencySetWithDescriptor:error:)]) {
            MTLResidencySetDescriptor *rd = [[MTLResidencySetDescriptor alloc] init];
            rd.initialCapacity = (NSUInteger)(g->n_wbuf + 8);
            NSError *rerr = nil;
            rs = [dev newResidencySetWithDescriptor:rd error:&rerr];
            [rd release];
            if (rs) {
                for (int i = 0; i < g->n_wbuf; i++) [rs addAllocation:g->wbuf[i]];
                created = true;
            }
        }
        if (rs) {
            if (h->qwen_k)     [rs addAllocation:h->qwen_k];
            if (h->qwen_v)     [rs addAllocation:h->qwen_v];
            if (h->qwen_state) [rs addAllocation:h->qwen_state];
            if (q4->dn_conv)   [rs addAllocation:q4->dn_conv];
            if (q4->x_hc)      [rs addAllocation:q4->x_hc];
            if (q4->ple4_hist) [rs addAllocation:q4->ple4_hist];
            if (q4->qsa_kraw)  [rs addAllocation:q4->qsa_kraw];
            if (q4->qsa_kgrp)  [rs addAllocation:q4->qsa_kgrp];
            [rs commit];
            if (created) [g->queue addResidencySet:rs];
            [rs requestResidency];
            g->rset = rs;
        }
    }

    q4->init_failed = false;
    return q4;
}

static void q4_enc_rmsnorm_grouped(gpu_t *g, id<MTLComputeCommandEncoder> e,
                                   id<MTLBuffer> x, NSUInteger x_off,
                                   id<MTLBuffer> y, NSUInteger y_off,
                                   id<MTLBuffer> w, int E, int groups, float eps,
                                   int n_col, int x_stride, int y_stride) {
    norm_args a = { E, x_stride, y_stride, eps };
    [e setComputePipelineState:g->p_rmsnorm];
    [e setBuffer:x offset:x_off atIndex:0];
    [e setBuffer:y offset:y_off atIndex:1];
    [e setBuffer:w offset:0 atIndex:2];
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n_col, (NSUInteger)groups, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (g->xh_src == y) g->xh_src = nil;
}

static bool q4_tensors_contiguous(const gguf_tensor *a, const gguf_tensor *b) {
    return a && b && a->data && b->data &&
           a->type == b->type && a->scale == 1.0f && b->scale == 1.0f &&
           (const uint8_t *)a->data + a->nbytes == (const uint8_t *)b->data;
}

static void q4_enc_hc_mix(struct qwen4_fast_graph *q4, id<MTLComputeCommandEncoder> e,
                          model_t *m, id<MTLBuffer> x_hc, NSUInteger x_off,
                          id<MTLBuffer> norm_w, bool norm_done, gguf_tensor *w_down,
                          gguf_tensor *w_up, gguf_tensor *w_inject,
                          id<MTLBuffer> out, NSUInteger out_off, int out_stride,
                          int n, unsigned long *n_proj) {
    gpu_t *g = q4->g;
    const int E = m->n_embd, hc = m->hc_count, hcd = hc * E, lr = m->hc_low_rank;
    const int lo_stride = lr + hc;
    if (!norm_done) {
        q4_enc_rmsnorm_grouped(g, e, x_hc, x_off, q4->hc_xn, 0, norm_w, E, hc, m->rms_eps, n, hcd, hcd);
        enc_mem_barrier(g, e);
    }
    if (w_inject && q4_tensors_contiguous(w_down, w_inject)) {
        gguf_tensor wf = *w_down;
        wf.ne[1] = (uint64_t)(lr + hc);
        wf.nbytes = w_down->nbytes + w_inject->nbytes;
        enc_mv_n(g, e, m, &wf, q4->hc_xn, 0, q4->hc_lo, 0, hcd, lr + hc, nil, n, hcd, lo_stride);
        (*n_proj)++;
    } else {
        enc_mv_n(g, e, m, w_down, q4->hc_xn, 0, q4->hc_lo, 0, hcd, lr, nil, n, hcd, lo_stride);
        (*n_proj)++;
        if (w_inject) {
            enc_mv_n(g, e, m, w_inject, q4->hc_xn, 0, q4->hc_lo, foff((size_t)lr),
                     hcd, hc, nil, n, hcd, lo_stride);
            (*n_proj)++;
        }
    }
    enc_mem_barrier(g, e);

    float inv_hc = 1.0f / (float)hc;
    if ((n == 1 || m->spec_exact) && g_mm_state != 0 && metal_fuse_on() && !g->lora_a &&
        hc == 4 && lr == 256 && hcd >= 1024 &&
        w_up && w_up->scale == 1.0f && metal_mvg_for(g, (int)w_up->type, lr, hcd)) {
        id<MTLComputePipelineState> p_up = (w_up->type == T_Q6_K) ? g->p_hc_up_q6k
                                         : (w_up->type == T_Q8_0) ? g->p_hc_up_q8_0 : nil;
        uint64_t wu_off = 0;
        id<MTLBuffer> wbu = p_up ? metal_wbuf_for(g, (uint64_t)(uintptr_t)w_up->data, w_up->nbytes, &wu_off) : nil;
        if (p_up && wbu) {
            struct { int E; uint64_t w_off; float inv_hc; int lo_stride; int out_stride; int pad; } ua = {
                E, wu_off, inv_hc, lo_stride, out_stride, 0
            };
            metal_fuse_announce();
            [e setComputePipelineState:p_up];
            kd_count(g, p_up);
            g_mv_dispatches++;
            g_disp.mvf++;
            [e setBuffer:wbu offset:0 atIndex:0];
            [e setBuffer:q4->hc_lo offset:0 atIndex:1];
            [e setBuffer:q4->hc_xn offset:0 atIndex:2];
            [e setBuffer:out offset:out_off atIndex:3];
            [e setBytes:&ua length:sizeof(ua) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((E + 1) / 2), (NSUInteger)n, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            (*n_proj)++;
            if (g->xh_src == out) g->xh_src = nil;
            enc_mem_barrier(g, e);
            return;
        }
    }

    [e setComputePipelineState:g->p_silu_scale];
    [e setBuffer:q4->hc_lo offset:0 atIndex:0];
    [e setBytes:&lr length:4 atIndex:1];
    [e setBytes:&lo_stride length:4 atIndex:2];
    [e setBytes:&inv_hc length:4 atIndex:3];
    [e setBytes:&n length:4 atIndex:4];
    [e dispatchThreads:MTLSizeMake((NSUInteger)lr, (NSUInteger)n, 1)
      threadsPerThreadgroup:MTLSizeMake(lr < 256 ? (NSUInteger)lr : 256, 1, 1)];
    if (g->xh_src == q4->hc_lo) g->xh_src = nil;
    enc_mem_barrier(g, e);

    enc_mv_n(g, e, m, w_up, q4->hc_lo, 0, q4->hc_gate, 0, lr, hcd, nil, n, lo_stride, hcd);
    (*n_proj)++;
    enc_mem_barrier(g, e);

    hc_args_m ha = { E, hc, hcd, out_stride, lo_stride, n };
    [e setComputePipelineState:g->p_hc_gate_mean];
    [e setBuffer:q4->hc_xn offset:0 atIndex:0];
    [e setBuffer:q4->hc_gate offset:0 atIndex:1];
    [e setBuffer:out offset:out_off atIndex:2];
    [e setBytes:&ha length:sizeof(ha) atIndex:3];
    [e dispatchThreads:MTLSizeMake((NSUInteger)E, (NSUInteger)n, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (g->xh_src == out) g->xh_src = nil;
    enc_mem_barrier(g, e);
}

static void q4_enc_hc_combine(struct qwen4_fast_graph *q4, id<MTLComputeCommandEncoder> e,
                              model_t *m, id<MTLBuffer> x_hc, NSUInteger x_off,
                              id<MTLBuffer> out, NSUInteger out_off, int out_stride,
                              id<MTLBuffer> next_norm_w, int n) {
    gpu_t *g = q4->g;
    const int E = m->n_embd, hc = m->hc_count, hcd = hc * E, lr = m->hc_low_rank;
    hc_args_m ha = { E, hc, hcd, out_stride, lr + hc, n };
    if (next_norm_w && metal_fuse_on()) {
        float eps = m->rms_eps;
        [e setComputePipelineState:g->p_hc_combine_rmsnorm];
        [e setBuffer:x_hc offset:x_off atIndex:0];
        [e setBuffer:out offset:out_off atIndex:1];
        [e setBuffer:q4->hc_lo offset:foff((size_t)lr) atIndex:2];
        [e setBuffer:q4->hc_xn offset:0 atIndex:3];
        [e setBuffer:next_norm_w offset:0 atIndex:4];
        [e setBytes:&ha length:sizeof(ha) atIndex:5];
        [e setBytes:&eps length:sizeof(eps) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n, (NSUInteger)hc, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (g->xh_src == x_hc || g->xh_src == q4->hc_xn) g->xh_src = nil;
        enc_mem_barrier(g, e);
        return;
    }
    [e setComputePipelineState:g->p_hc_combine];
    [e setBuffer:x_hc offset:x_off atIndex:0];
    [e setBuffer:out offset:out_off atIndex:1];
    [e setBuffer:q4->hc_lo offset:foff((size_t)lr) atIndex:2];
    [e setBytes:&ha length:sizeof(ha) atIndex:3];
    [e dispatchThreads:MTLSizeMake((NSUInteger)E, (NSUInteger)n, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (g->xh_src == x_hc) g->xh_src = nil;
    enc_mem_barrier(g, e);
}

static void q4_enc_ple4(struct qwen4_fast_graph *q4, id<MTLComputeCommandEncoder> e,
                        model_t *m, layer_t *ly, NSUInteger x_off, NSUInteger emb_off,
                        int n, bool keep_rows, unsigned long *n_proj) {
    gpu_t *g = q4->g;
    const int E = m->n_embd, hc = m->hc_count, hcd = hc * E;
    const int ed = m->ple4_n_heads * m->ple4_head_dim;
    const int K = m->ple4_conv_kernel, dil = m->ple4_ngram, hist = (K - 1) * dil;

    enc_mv_n(g, e, m, ly->ple4_key, q4->ple4_emb, emb_off, q4->ple4_key, 0, ed, hcd, nil, n, ed, hcd);
    enc_mv_n(g, e, m, ly->ple4_value, q4->ple4_emb, emb_off, q4->ple4_val, 0, ed, E, nil, n, ed, E);
    q4_enc_rmsnorm_grouped(g, e, q4->x_hc, x_off, q4->ple4_qry, 0, q4->ple4_nq, E, hc, m->rms_eps, n, hcd, hcd);
    *n_proj += 2;
    enc_mem_barrier(g, e);

    q4_enc_rmsnorm_grouped(g, e, q4->ple4_key, 0, q4->ple4_key, 0, q4->ple4_nk, E, hc, m->rms_eps, n, hcd, hcd);
    enc_mem_barrier(g, e);

    ple4_args_m pa = { E, hc, hcd, K, dil, hist, n };
    [e setComputePipelineState:g->p_ple4_gate];
    [e setBuffer:q4->ple4_key offset:0 atIndex:0];
    [e setBuffer:q4->ple4_qry offset:0 atIndex:1];
    [e setBuffer:q4->ple4_val offset:0 atIndex:2];
    [e setBuffer:q4->ple4_gated offset:0 atIndex:3];
    [e setBytes:&pa length:sizeof(pa) atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)hc, (NSUInteger)n, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (g->xh_src == q4->ple4_gated) g->xh_src = nil;
    enc_mem_barrier(g, e);

    q4_enc_rmsnorm_grouped(g, e, q4->ple4_gated, 0, q4->ple4_hist, foff((size_t)hist * (size_t)hcd),
                           q4->ple4_nc, E, hc, m->rms_eps, n, hcd, hcd);
    enc_mem_barrier(g, e);

    [e setComputePipelineState:g->p_ple4_conv];
    [e setBuffer:q4->x_hc offset:x_off atIndex:0];
    [e setBuffer:q4->ple4_gated offset:0 atIndex:1];
    [e setBuffer:q4->ple4_hist offset:0 atIndex:2];
    [e setBuffer:q4->ple4_cw offset:0 atIndex:3];
    [e setBytes:&pa length:sizeof(pa) atIndex:4];
    [e dispatchThreads:MTLSizeMake((NSUInteger)hcd, (NSUInteger)n, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (g->xh_src == q4->x_hc) g->xh_src = nil;
    if (keep_rows && q4->ple4_hist_keep_buf) {
        int copy_n = (hist + n) * hcd;
        [e setComputePipelineState:g->p_trace_copy];
        [e setBuffer:q4->ple4_hist offset:0 atIndex:0];
        [e setBuffer:q4->ple4_hist_keep_buf offset:0 atIndex:1];
        [e setBytes:&copy_n length:sizeof(copy_n) atIndex:2];
        [e dispatchThreads:MTLSizeMake((NSUInteger)copy_n, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    enc_mem_barrier(g, e);

    [e setComputePipelineState:g->p_ple4_slide];
    [e setBuffer:q4->ple4_hist offset:0 atIndex:0];
    [e setBytes:&pa length:sizeof(pa) atIndex:1];
    [e dispatchThreads:MTLSizeMake((NSUInteger)hcd, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_mem_barrier(g, e);
}

static void q4_enc_dn(struct qwen4_fast_graph *q4, id<MTLComputeCommandEncoder> e,
                      model_t *m, layer_t *ly, int l, int n, int xdim, bool keep_rows,
                      unsigned long *n_proj, unsigned long *n_dn) {
    gpu_t *g = q4->g;
    const int n_embd = m->n_embd;
    const int sk = m->ssm.state, ng = m->ssm.groups, nh = m->ssm.v_heads;
    const int inner = m->ssm.inner, hv = inner / nh, keydim = sk * ng;
    const int convdim = 2 * keydim + inner, histn = m->ssm.conv_kernel - 1;

    int qkv_stride = convdim;
    id<MTLBuffer> z_buf = g->dn_z;
    NSUInteger z_off = 0;
    int z_stride = inner;
    if (q4_tensors_contiguous(ly->wqkv, ly->wq_gate)) {
        gguf_tensor wf = *ly->wqkv;
        wf.ne[1] = (uint64_t)(convdim + inner);
        wf.nbytes = ly->wqkv->nbytes + ly->wq_gate->nbytes;
        qkv_stride = convdim + inner;
        enc_mv_n(g, e, m, &wf, g->xb, 0, g->dn_qkv, 0, n_embd, convdim + inner, nil, n, xdim, qkv_stride);
        z_buf = g->dn_qkv;
        z_off = foff((size_t)convdim);
        z_stride = qkv_stride;
        (*n_proj)++;
    } else {
        enc_mv_n(g, e, m, ly->wqkv, g->xb, 0, g->dn_qkv, 0, n_embd, convdim, nil, n, xdim, convdim);
        enc_mv_n(g, e, m, ly->wq_gate, g->xb, 0, g->dn_z, 0, n_embd, inner, nil, n, xdim, inner);
        *n_proj += 2;
    }

    id<MTLBuffer> a_buf = g->dn_araw;
    NSUInteger a_off = 0;
    int ba_stride = nh;
    if (q4_tensors_contiguous(ly->ssm_beta, ly->ssm_alpha)) {
        gguf_tensor wf = *ly->ssm_beta;
        wf.ne[1] = (uint64_t)(2 * nh);
        wf.nbytes = ly->ssm_beta->nbytes + ly->ssm_alpha->nbytes;
        ba_stride = 2 * nh;
        enc_mv_n(g, e, m, &wf, g->xb, 0, g->dn_braw, 0, n_embd, 2 * nh, nil, n, xdim, ba_stride);
        a_buf = g->dn_braw;
        a_off = foff((size_t)nh);
        (*n_proj)++;
    } else {
        enc_mv_n(g, e, m, ly->ssm_beta, g->xb, 0, g->dn_braw, 0, n_embd, nh, nil, n, xdim, nh);
        enc_mv_n(g, e, m, ly->ssm_alpha, g->xb, 0, g->dn_araw, 0, n_embd, nh, nil, n, xdim, nh);
        *n_proj += 2;
    }
    enc_mem_barrier(g, e);

    dn_args a = { n, convdim, histn, m->ssm.conv_kernel, qkv_stride,
                  sk, ng, nh, hv, keydim, inner, DN_L2_EPS, m->rms_eps,
                  1, z_stride, ba_stride };
    NSUInteger co = sizeof(float) * (NSUInteger)model_rec_slot(m, l) * (NSUInteger)histn * (NSUInteger)convdim;
    NSUInteger so = sizeof(float) * (NSUInteger)model_rec_slot(m, l) * (NSUInteger)nh * (NSUInteger)hv * (NSUInteger)hv;

    if (n == 1 && sk == 128 && (convdim % 128) == 0 && histn >= 0 && histn <= 8 &&
        metal_fuse_on() && g->p_dn_conv_ring_l2) {
        [e setComputePipelineState:g->p_dn_conv_ring_l2];
        [e setBuffer:g->dn_qkv offset:0 atIndex:0];
        [e setBuffer:g->dn_conv offset:co atIndex:1];
        [e setBuffer:g->dn_cw[l] offset:0 atIndex:2];
        [e setBuffer:g->dn_aux offset:0 atIndex:3];
        [e setBytes:&a length:sizeof(a) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((convdim / 128 + 3) / 4), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_mem_barrier(g, e);
    } else {
        [e setComputePipelineState:g->p_dn_conv];
        [e setBuffer:g->dn_qkv offset:0 atIndex:0];
        [e setBuffer:g->dn_conv offset:co atIndex:1];
        [e setBuffer:g->dn_cw[l] offset:0 atIndex:2];
        [e setBuffer:g->dn_aux offset:0 atIndex:3];
        [e setBytes:&a length:sizeof(a) atIndex:4];
        [e dispatchThreads:MTLSizeMake((NSUInteger)convdim, (NSUInteger)n, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_mem_barrier(g, e);

        if (histn) {
            if (keep_rows && q4->dn_conv_keep && g->p_dn_conv_keep) {
                struct { uint64_t row_stride; uint64_t slot_off; } ka = {
                    (uint64_t)model_rec_count(m) * (uint64_t)histn * (uint64_t)convdim,
                    (uint64_t)model_rec_slot(m, l) * (uint64_t)histn * (uint64_t)convdim
                };
                [e setComputePipelineState:g->p_dn_conv_keep];
                [e setBuffer:g->dn_qkv offset:0 atIndex:0];
                [e setBuffer:g->dn_conv offset:co atIndex:1];
                [e setBuffer:q4->dn_conv_keep offset:0 atIndex:2];
                [e setBytes:&a length:sizeof(a) atIndex:3];
                [e setBytes:&ka length:sizeof(ka) atIndex:4];
                [e dispatchThreads:MTLSizeMake((NSUInteger)convdim, (NSUInteger)n, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                enc_mem_barrier(g, e);
            }
            [e setComputePipelineState:g->p_dn_ring];
            [e setBuffer:g->dn_qkv offset:0 atIndex:0];
            [e setBuffer:g->dn_conv offset:co atIndex:1];
            [e setBytes:&a length:sizeof(a) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)convdim, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [e setComputePipelineState:g->p_dn_l2norm];
        [e setBuffer:g->dn_aux offset:0 atIndex:0];
        [e setBytes:&a length:sizeof(a) atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(2 * ng), (NSUInteger)n, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        enc_mem_barrier(g, e);
    }

    bool use_r4 = g->p_dn_recur4 && hv == 128 && sk == 128;
    bool use_r4_keep = use_r4 && keep_rows && q4->dn_state_keep && g->p_dn_recur4_keep;
    [e setComputePipelineState:use_r4_keep ? g->p_dn_recur4_keep : (use_r4 ? g->p_dn_recur4 : g->p_dn_recur)];
    [e setBuffer:g->dn_aux offset:0 atIndex:0];
    [e setBuffer:g->dn_braw offset:0 atIndex:1];
    [e setBuffer:a_buf offset:a_off atIndex:2];
    [e setBuffer:g->dn_dt[l] offset:0 atIndex:3];
    [e setBuffer:g->dn_A[l] offset:0 atIndex:4];
    [e setBuffer:g->dn_state offset:so atIndex:5];
    [e setBuffer:g->dn_y offset:0 atIndex:6];
    [e setBytes:&a length:sizeof(a) atIndex:7];
    if (use_r4_keep) {
        struct { uint64_t row_stride; uint64_t slot_off; } ka = {
            (uint64_t)model_rec_count(m) * (uint64_t)nh * (uint64_t)hv * (uint64_t)hv,
            (uint64_t)model_rec_slot(m, l) * (uint64_t)nh * (uint64_t)hv * (uint64_t)hv
        };
        [e setBuffer:q4->dn_state_keep offset:0 atIndex:8];
        [e setBytes:&ka length:sizeof(ka) atIndex:9];
    }
    if (use_r4)
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(hv / 16), (NSUInteger)nh, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    else
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)hv, (NSUInteger)nh, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    enc_mem_barrier(g, e);

    [e setComputePipelineState:g->p_dn_gnorm];
    [e setBuffer:g->dn_y offset:0 atIndex:0];
    [e setBuffer:z_buf offset:z_off atIndex:1];
    [e setBuffer:g->dn_nw[l] offset:0 atIndex:2];
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)nh, (NSUInteger)n, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    if (g->xh_src == g->dn_y) g->xh_src = nil;
    (*n_dn)++;
    enc_mem_barrier(g, e);

    enc_mv_n(g, e, m, ly->ssm_out, g->dn_y, 0, g->xb, 0, inner, n_embd, nil, n, inner, xdim);
    (*n_proj)++;
    enc_mem_barrier(g, e);
}

static void q4_enc_mrope_n(struct qwen4_fast_graph *q4, id<MTLComputeCommandEncoder> e,
                           model_t *m, id<MTLBuffer> buf, NSUInteger buf_off,
                           id<MTLBuffer> pos3_buf, NSUInteger pos3_off,
                           int n_heads, int head_dim, int rope_dim, int layer,
                           int cols, int stride) {
    gpu_t *g = q4->g;
    int half = rope_dim / 2;
    if (half <= 0 || cols <= 0 || n_heads <= 0) return;
    bool local = model_is_swa(m, layer);
    id<MTLBuffer> fr = (local && g->inv_freq_local) ? g->inv_freq_local : g->inv_freq;
    rope_args a = { head_dim, n_heads, half, 0, m->rope_neox, model_rope_mscale(m, layer), stride };
    [e setComputePipelineState:q4->p_mrope_3d];
    [e setBuffer:buf offset:buf_off atIndex:0];
    [e setBuffer:fr offset:0 atIndex:1];
    [e setBuffer:pos3_buf offset:pos3_off atIndex:2];
    [e setBytes:&a length:sizeof(a) atIndex:3];
    NSUInteger tg = half < 32 ? (NSUInteger)half : 32;
    [e dispatchThreads:MTLSizeMake((NSUInteger)half, (NSUInteger)n_heads, (NSUInteger)cols)
      threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    if (g->xh_src == buf) g->xh_src = nil;
    g_disp.rope++;
}

static void q4_enc_attn(struct qwen4_fast_graph *q4, id<MTLComputeCommandEncoder> e,
                        model_t *m, layer_t *ly, int l, int n, int pos, int xdim,
                        unsigned long *n_proj, unsigned long *n_attn) {
    gpu_t *g = q4->g;
    const int n_embd = m->n_embd;
    const int hd = model_head_dim(m, l), n_kv = model_n_head_kv(m, l);
    const int q_dim = model_q_dim(m, l), kv_dim = model_kv_dim(m, l);
    const int window = model_is_swa(m, l) ? m->swa_window : 0;
    const bool owns_kv = model_kv_owner(m, l) == l;

    // Wave 1: All 5 Q/K/V/QSA projections read g->xb concurrently (sharing g->xh on prefill!)
    enc_mv_n(g, e, m, ly->wq, g->xb, 0, g->dn_qkv, 0, n_embd, 2 * q_dim, g->bq[l], n, xdim, 2 * q_dim);
    (*n_proj)++;
    if (owns_kv) {
        enc_mv_n(g, e, m, ly->wk, g->xb, 0, g->kt, 0, n_embd, kv_dim, g->bk[l], n, xdim, kv_dim);
        enc_mv_n(g, e, m, ly->wv, g->xb, 0, g->vt, 0, n_embd, kv_dim, g->bv[l], n, xdim, kv_dim);
        *n_proj += 2;
    }
    bool qsa_live = ly->idx_wq && m->qsa_kraw != NULL;
    if (qsa_live) {
        int H_idx = m->qwen4_index_heads, D_idx = m->qwen4_index_dim;
        enc_mv_n(g, e, m, ly->idx_wq, g->xb, 0, q4->qsa_q, 0, n_embd, H_idx * D_idx, nil, n, xdim, H_idx * D_idx);
        enc_mv_n(g, e, m, ly->idx_wk, g->xb, 0, q4->qsa_k, 0, n_embd, D_idx, nil, n, xdim, D_idx);
        *n_proj += 2;
    }
    enc_mem_barrier(g, e);

    // Wave 2: Q/gate split + V norm + K norm + QSA Q norm + QSA kraw store (disjoint buffers!)
    [e setComputePipelineState:g->p_q35_split];
    [e setBuffer:g->dn_qkv offset:0 atIndex:0];
    [e setBuffer:g->q offset:0 atIndex:1];
    [e setBuffer:g->agate offset:0 atIndex:2];
    [e setBytes:&q_dim length:4 atIndex:3];
    [e setBytes:&hd length:4 atIndex:4];
    [e setBytes:&q_dim length:4 atIndex:5];
    [e dispatchThreads:MTLSizeMake((NSUInteger)q_dim, (NSUInteger)n, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (g->xh_src == g->q) g->xh_src = nil;
    if (g->xh_src == g->agate) g->xh_src = nil;

    if (owns_kv) {
        if (m->v_rmsnorm)
            enc_headnorm_n(g, e, m, g->vt, 0, g->vt, 0, nil, n_kv, hd, n, kv_dim);
        if (g->kn[l]) {
            int kng = m->qk_norm_full ? 1 : n_kv, knw = m->qk_norm_full ? kv_dim : hd;
            enc_qknorm_n(g, e, m, g->kt, 0, g->kn[l], kng, knw, n, kv_dim);
        }
    }

    int H_idx = 0, D_idx = 0, R = 0, gb = 0, G = 0, cap = 0, slot = 0, rd = 0, g0 = 0, g1 = 0;
    id<MTLBuffer> fr = nil;
    NSUInteger kraw_off = 0, kgrp_off = 0;
    qsa_args_m qa = {0};
    if (qsa_live) {
        H_idx = m->qwen4_index_heads; D_idx = m->qwen4_index_dim;
        R = m->qsa_ratio; gb = m->qsa_budget / R; G = m->qsa_groups;
        cap = m->qsa_kraw_cap; slot = m->qsa_slot[l];
        rd = model_qsa_rope_dim(m, l);
        bool local = model_is_swa(m, l);
        fr = (local && g->inv_freq_local) ? g->inv_freq_local : g->inv_freq;
        kraw_off = foff((size_t)slot * (size_t)cap * (size_t)D_idx);
        kgrp_off = foff((size_t)slot * (size_t)G * (size_t)D_idx);
        g0 = pos / R; g1 = (pos + n) / R;
        qa = (qsa_args_m){ pos, n, H_idx, D_idx, R, gb, G, cap, g0, m->rms_eps };

        enc_qknorm_n(g, e, m, q4->qsa_q, 0, q4->idx_qn[l], H_idx, D_idx, n, H_idx * D_idx);
        [e setComputePipelineState:g->p_qsa_store];
        [e setBuffer:q4->qsa_k offset:0 atIndex:0];
        [e setBuffer:q4->qsa_kraw offset:kraw_off atIndex:1];
        [e setBytes:&qa length:sizeof(qa) atIndex:2];
        [e dispatchThreads:MTLSizeMake((NSUInteger)D_idx, (NSUInteger)n, 1)
          threadsPerThreadgroup:MTLSizeMake(D_idx < 64 ? (NSUInteger)D_idx : 64, 1, 1)];
    }
    enc_mem_barrier(g, e);

    // Wave 3: Q norm + K RoPE (or KV store if !ropes) + QSA Q RoPE + QSA kgroup (disjoint buffers!)
    bool ropes = model_layer_ropes(m, l);
    bool mrope_on = false;
#ifdef METAL_HAS_VISION
    mrope_on = (m->mm_turn != NULL && m->mm_turn->mrope_active);
#endif
    NSUInteger pos3_off = (NSUInteger)(pos - q4->pos_base) * 3u * sizeof(int32_t);
    if (g->qn[l]) {
        int qng = m->qk_norm_full ? 1 : m->n_head, qnw = m->qk_norm_full ? q_dim : hd;
        enc_qknorm_n(g, e, m, g->q, 0, g->qn[l], qng, qnw, n, q_dim);
    }
    if (owns_kv && ropes) {
        if (mrope_on)
            q4_enc_mrope_n(q4, e, m, g->kt, 0, q4->mrope_pos3, pos3_off,
                           n_kv, hd, model_rope_dim(m, l), l, n, kv_dim);
        else
            enc_rope_n(g, e, m, g->kt, 0, n_kv, pos, l, n, kv_dim);
    }
    if (qsa_live) {
        if (rd > 0) {
            if (mrope_on) {
                q4_enc_mrope_n(q4, e, m, q4->qsa_q, 0, q4->mrope_pos3, pos3_off,
                               H_idx, D_idx, rd, l, n, H_idx * D_idx);
            } else {
                rope_args qra = { D_idx, H_idx, rd / 2, pos, m->rope_neox,
                                  model_rope_mscale(m, l), H_idx * D_idx };
                [e setComputePipelineState:g->p_rope];
                [e setBuffer:q4->qsa_q offset:0 atIndex:0];
                [e setBuffer:fr offset:0 atIndex:1];
                [e setBytes:&qra length:sizeof(qra) atIndex:2];
                [e dispatchThreads:MTLSizeMake((NSUInteger)qra.half_dim, (NSUInteger)H_idx, (NSUInteger)n)
                  threadsPerThreadgroup:MTLSizeMake(qra.half_dim < 32 ? (NSUInteger)qra.half_dim : 32, 1, 1)];
            }
        }
        if (g1 > g0) {
            rope_args kra = { D_idx, 1, (!mrope_on && rd > 0) ? rd / 2 : 0, 0, m->rope_neox,
                              model_rope_mscale(m, l), D_idx };
            [e setComputePipelineState:g->p_qsa_kgroup];
            [e setBuffer:q4->qsa_kraw offset:kraw_off atIndex:0];
            [e setBuffer:q4->qsa_kgrp offset:kgrp_off atIndex:1];
            [e setBuffer:q4->idx_kn[l] offset:0 atIndex:2];
            [e setBuffer:fr offset:0 atIndex:3];
            [e setBytes:&qa length:sizeof(qa) atIndex:4];
            [e setBytes:&kra length:sizeof(kra) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(g1 - g0), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }
    enc_mem_barrier(g, e);
    if (qsa_live && mrope_on && rd > 0 && g1 > g0) {
        NSUInteger kg_off  = kgrp_off + (NSUInteger)g0 * (NSUInteger)D_idx * sizeof(float);
        NSUInteger gp3_off = (NSUInteger)(g0 - q4->g0_base) * 3u * sizeof(int32_t);
        q4_enc_mrope_n(q4, e, m, q4->qsa_kgrp, kg_off, q4->mrope_gpos3, gp3_off,
                       1, D_idx, rd, l, g1 - g0, D_idx);
        enc_mem_barrier(g, e);
    }

    // Wave 4: Q RoPE + KV Store + QSA Score (disjoint buffers!)
    if (ropes) {
        if (mrope_on)
            q4_enc_mrope_n(q4, e, m, g->q, 0, q4->mrope_pos3, pos3_off,
                           m->n_head, hd, model_rope_dim(m, l), l, n, q_dim);
        else
            enc_rope_n(g, e, m, g->q, 0, m->n_head, pos, l, n, q_dim);
    }
    if (owns_kv) {
        int q8 = model_kv_kind_k(m), vq8 = model_kv_kind_v(m);
        size_t row_b = model_k_row_bytes(m, l), vrow_b = model_v_row_bytes(m, l);
        int kv_units = (q8 == 1 || vq8 == 1) ? kv_dim / 32
                     : (q8 == 2 || vq8 == 2) ? kv_dim / 16 : kv_dim;
        store_args sa = { kv_dim, q8, kv_dim, pos,
                          model_kv_is_ring(m, l) ? m->kv_ring : 0,
                          metal_koff(g, m, l), (uint64_t)row_b,
                          vq8, metal_voff(g, m, l), (uint64_t)vrow_b, 0, 0, 0, 0, 0 };
        [e setComputePipelineState:g->p_store];
        [e setBuffer:g->kt offset:0 atIndex:0];
        [e setBuffer:g->vt offset:0 atIndex:1];
        [e setBuffer:metal_kbuf(g, m, l) offset:0 atIndex:2];
        [e setBuffer:metal_vbuf(g, m, l) offset:0 atIndex:3];
        [e setBytes:&sa length:sizeof(sa) atIndex:4];
        [e setBuffer:g->dummy offset:0 atIndex:5];
        [e dispatchThreads:MTLSizeMake((NSUInteger)kv_units, (NSUInteger)n, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    int c_sp = (qsa_live && g1 > gb) ? 0 : n;
    if (m->spec_exact && n > 1 && qsa_live) {
        c_sp = n;
        for (int c = 0; c < n; c++) {
            if ((pos + c + 1) / R > gb) { c_sp = c; break; }
        }
    }
    int n_sp = n - c_sp;
    qsa_args_m qa_sp = qa;
    if (n_sp > 0) {
        qa_sp.pos = pos + c_sp;
        qa_sp.n_rows = n_sp;
        int max_cg = g1;
        [e setComputePipelineState:g->p_qsa_score];
        [e setBuffer:q4->qsa_q offset:foff((size_t)c_sp * (size_t)H_idx * (size_t)D_idx) atIndex:0];
        [e setBuffer:q4->qsa_kgrp offset:kgrp_off atIndex:1];
        [e setBuffer:q4->qsa_sc offset:0 atIndex:2];
        [e setBytes:&qa_sp length:sizeof(qa_sp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((max_cg + 3) / 4), (NSUInteger)n_sp, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    enc_mem_barrier(g, e);

    if (c_sp > 0) {
        if (m->spec_exact && n > 1) {
            for (int c = 0; c < c_sp; c++)
                metal_enc_attn_core(g, e, m, l, 1, pos + c, q_dim, xdim, hd, n_kv, window,
                                    g->q, foff((size_t)c * (size_t)q_dim), g,
                                    g->xb2, foff((size_t)c * (size_t)xdim), false);
        } else {
            metal_enc_attn_core(g, e, m, l, c_sp, pos, q_dim, xdim, hd, n_kv, window,
                                g->q, 0, g, g->xb2, 0, false);
        }
        if (g->xh_src == g->xb2) g->xh_src = nil;
    }
    if (n_sp > 0) {
        [e setComputePipelineState:g->p_qsa_select];
        [e setBuffer:q4->qsa_sc offset:0 atIndex:0];
        [e setBuffer:q4->qsa_keep offset:0 atIndex:1];
        [e setBuffer:q4->qsa_masked offset:0 atIndex:2];
        [e setBytes:&qa_sp length:sizeof(qa_sp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n_sp, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_mem_barrier(g, e);

        attn_args aa = { hd, m->n_head, n_kv, m->n_ctx, pos + c_sp,
                         metal_koff(g, m, l), model_attn_scale(m, l),
                         model_kv_kind_k(m), window, g->sinks[l] != nil,
                         q_dim, m->n_head * m->n_ctx, xdim,
                         model_kv_is_ring(m, l) ? m->kv_ring : 0,
                         metal_voff(g, m, l), model_kv_kind_v(m) };
        [e setComputePipelineState:g->p_attn_qsa];
        metal_qwen_qsa_dispatches += (unsigned long)n_sp;
        [e setBuffer:g->q offset:foff((size_t)c_sp * (size_t)q_dim) atIndex:0];
        [e setBuffer:metal_kbuf(g, m, l) offset:0 atIndex:1];
        [e setBuffer:metal_vbuf(g, m, l) offset:0 atIndex:2];
        [e setBuffer:g->xb2 offset:foff((size_t)c_sp * (size_t)xdim) atIndex:4];
        [e setBytes:&aa length:sizeof(aa) atIndex:5];
        [e setBuffer:g->sinks[l] ? g->sinks[l] : g->dummy offset:0 atIndex:6];
        [e setBuffer:q4->qsa_keep offset:0 atIndex:7];
        [e setBuffer:q4->qsa_masked offset:0 atIndex:8];
        [e setBytes:&qa_sp length:sizeof(qa_sp) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)m->n_head, (NSUInteger)n_sp, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (g->xh_src == g->xb2) g->xh_src = nil;
        enc_mem_barrier(g, e);
    }
    (*n_attn)++;

    enc_elem_n(g, e, g->p_sigmul, g->xb2, 0, g->agate, 0, q_dim, n, xdim, q_dim);
    enc_mem_barrier(g, e);
    enc_mv_n(g, e, m, ly->wo, g->xb2, 0, g->xb, 0, q_dim, n_embd, g->bo[l], n, xdim, xdim);
    (*n_proj)++;
    enc_mem_barrier(g, e);
}

static id<MTLBuffer> q4_next_stage_norm(struct qwen4_fast_graph *q4, model_t *m,
                                        int l_from, bool after_mixer,
                                        id<MTLBuffer> tail_norm, int n) {
    (void)n;
    if (!metal_fuse_on()) return nil;
    if (after_mixer && !m->layers[l_from].skip_ffn)
        return q4->hc_fnorm[l_from];
    for (int l = l_from + 1; l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        if (!ly->skip_mixer)
            return ly->ple4 ? nil : q4->hc_anorm[l];
        if (!ly->skip_ffn)
            return q4->hc_fnorm[l];
    }
    return tail_norm;
}

static void q4_enc_trunk_step(struct qwen4_fast_graph *q4, id<MTLComputeCommandEncoder> e,
                              model_t *m, int n, int pos,
                              NSUInteger x_in_off, NSUInteger xhc_off, NSUInteger ple_emb_off,
                              id<MTLBuffer> tail_norm, bool *tail_normed, bool keep_rows,
                              unsigned long *n_proj, unsigned long *n_attn, unsigned long *n_dn) {
    gpu_t *g = q4->g;
    const int E = m->n_embd, hc = m->hc_count, xdim = m->xdim;
    [e setComputePipelineState:g->p_hc_embed_init];
    [e setBuffer:g->x offset:x_in_off atIndex:0];
    [e setBuffer:q4->x_hc offset:xhc_off atIndex:1];
    [e setBytes:&E length:4 atIndex:2];
    [e setBytes:&hc length:4 atIndex:3];
    [e setBytes:&n length:4 atIndex:4];
    [e dispatchThreads:MTLSizeMake((NSUInteger)(hc * E), (NSUInteger)n, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (g->xh_src == q4->x_hc) g->xh_src = nil;
    enc_mem_barrier(g, e);

    bool xn_ready = false;
    for (int l = 0; l < m->n_layer; l++) {
        layer_t *ly = &m->layers[l];
        if (!ly->skip_mixer) {
            if (ly->ple4) {
                q4_enc_ple4(q4, e, m, ly, xhc_off, ple_emb_off, n, keep_rows, n_proj);
                xn_ready = false;
            }
            q4_enc_hc_mix(q4, e, m, q4->x_hc, xhc_off, q4->hc_anorm[l], xn_ready,
                          ly->hc_attn_down, ly->hc_attn_up, ly->hc_attn_inject,
                          g->xb, 0, xdim, n, n_proj);
            if (l > 0 && m->dflash_tap)
                dflash_enc_model_capture(m, e, g->xb, 0, l - 1, pos, n, xdim);
            if (ly->recurrent)
                q4_enc_dn(q4, e, m, ly, l, n, xdim, keep_rows, n_proj, n_dn);
            else
                q4_enc_attn(q4, e, m, ly, l, n, pos, xdim, n_proj, n_attn);
            id<MTLBuffer> nn = q4_next_stage_norm(q4, m, l, true, tail_norm, n);
            q4_enc_hc_combine(q4, e, m, q4->x_hc, xhc_off, g->xb, 0, xdim, nn, n);
            xn_ready = (nn != nil);
        }
        if (!ly->skip_ffn) {
            q4_enc_hc_mix(q4, e, m, q4->x_hc, xhc_off, q4->hc_fnorm[l], xn_ready,
                          ly->hc_ffn_down, ly->hc_ffn_up, ly->hc_ffn_inject,
                          g->xb, 0, xdim, n, n_proj);
            if (ly->is_moe) {
                enc_moe_ffn_batch(g, e, m, ly, l, n, xdim, true, false);
                *n_proj += 4 + (ly->w_up_shexp ? 3 : 0) + (ly->ffn_gate_inp_shexp ? 1 : 0);
            } else {
                int nff_l = ly->n_ff;
                enc_mv_n(g, e, m, ly->w_gate, g->xb, 0, g->hb, 0, E, nff_l, nil, n, xdim, nff_l);
                enc_mv_n(g, e, m, ly->w_up, g->xb, 0, g->hb2, 0, E, nff_l, nil, n, xdim, nff_l);
                enc_mem_barrier(g, e);
                enc_elem(g, e, metal_act_pipeline(g, m), g->hb, 0, g->hb2, 0, n * nff_l);
                enc_mem_barrier(g, e);
                enc_mv_n(g, e, m, ly->w_down, g->hb, 0, g->xb, 0, nff_l, E, nil, n, nff_l, xdim);
                enc_mem_barrier(g, e);
                *n_proj += 3;
            }
            id<MTLBuffer> nn = q4_next_stage_norm(q4, m, l, false, tail_norm, n);
            q4_enc_hc_combine(q4, e, m, q4->x_hc, xhc_off, g->xb, 0, xdim, nn, n);
            xn_ready = (nn != nil);
        }
    }
    if (tail_normed) *tail_normed = (xn_ready && tail_norm != nil);
}

int gpu_qwen4_metal_forward_batch(model_t *m, const int32_t *tokens, int n, int pos,
                                  bool want_logits, float **logits_out) {
    @autoreleasepool {
    gpu_ink2 *h = m ? m->metal_products : NULL;
    if (h && h->q4_graph) h->q4_graph->head_ready_n = 0;
    if (!q4_fast_eligible(m, n, pos)) return 0;
    pthread_mutex_lock(&h->lock);
    struct qwen4_fast_graph *q4 = q4_fast_get(m);
    if (!q4 || !q4_ensure_batch(q4, m, n)) {
        pthread_mutex_unlock(&h->lock);
        return 0;
    }
    q4->head_ready_n = 0;
    gpu_t *g = q4->g;
    g->xh_src = nil;
    m->ssm_keep_n = 0;
    m->ple4_keep_n = 0;

    bool keep_rows = (m->spec_exact && m->spec_want_all >= n && n > 1 && n <= m->spec_batch) &&
                     q4_ensure_keep(q4, m, n);
    bool want_all_head = (m->spec_exact && m->spec_want_all >= n && n > 1);
    if (want_all_head) {
        size_t need = (size_t)n * (size_t)m->n_vocab;
        if (!q4->head_out || q4->head_out_cap < need) {
            id<MTLBuffer> nb = new_f32_scratch(g->dev, need);
            if (metal_buffer_ok(nb)) {
                release_buf(q4->head_out);
                q4->head_out = nb;
                q4->head_out_cap = need;
            } else {
                release_buf(nb);
                want_all_head = false;
            }
        }
    }

    const int E = m->n_embd, hcd = m->hc_count * E, xdim = m->xdim;
    float *xin = (float *)g->x.contents;
    size_t ers = ggml_row_size(m->tok_embd->type, E);
    for (int b = 0; b < n; b++) {
        float *dst = xin + (size_t)b * (size_t)E;
#ifdef METAL_HAS_VISION
        const float *mm_e = runner_mm_emb_at(m->mm_turn, pos + b);
        if (mm_e) {
            memcpy(dst, mm_e, sizeof(float) * (size_t)E);
            continue;
        }
#endif
        int32_t id = tokens[b];
        if (id < 0 || id >= m->n_vocab) id = 0;
        dequant_row(m->tok_embd->type, (const uint8_t *)m->tok_embd->data + (size_t)id * ers, dst, E);
        if (m->tok_embd->scale != 1.0f)
            for (int i = 0; i < E; i++) dst[i] *= m->tok_embd->scale;
        model_embd_transform(m, dst);
    }
    q4->pos_base = pos;
    q4->g0_base  = (m->qsa_ratio > 0) ? (pos / m->qsa_ratio) : 0;
#ifdef METAL_HAS_VISION
    if (m->mm_turn && m->mm_turn->mrope_active) {
        const runner_mm_turn *mm = m->mm_turn;
        int32_t *p3 = (int32_t *)q4->mrope_pos3.contents;
        for (int b = 0; b < n; b++) {
            int p = pos + b;
            for (int ax = 0; ax < 3; ax++)
                p3[3 * b + ax] = (p < mm->mrope_n) ? mm->mrope_pos[3 * p + ax] : (p + mm->mrope_delta);
        }
        if (m->qsa_ratio > 0) {
            int R = m->qsa_ratio;
            int g0_all = pos / R, g1_all = (pos + n) / R;
            int32_t *gp3 = (int32_t *)q4->mrope_gpos3.contents;
            for (int gi = g0_all; gi < g1_all; gi++) {
                int p_grp = gi * R;
                int c = gi - g0_all;
                for (int ax = 0; ax < 3; ax++)
                    gp3[3 * c + ax] = (p_grp < mm->mrope_n) ? mm->mrope_pos[3 * p_grp + ax] : (p_grp + mm->mrope_delta);
            }
        }
    }
#endif
    if (m->ple4_layer >= 0)
        model_ple4_gather_rows(m, tokens, n, pos, (float *)q4->ple4_emb.contents);

    bool conc_ok = (n == 1 || g->mpp_lib != nil);
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = cb
        ? (conc_ok ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                   : [cb computeCommandEncoder])
        : nil;
    if (!e) {
        pthread_mutex_unlock(&h->lock);
        return -1;
    }
    g->conc_enc = conc_ok;

    unsigned long n_proj = 0, n_attn = 0, n_dn = 0;
    bool head_normed = false;
    id<MTLBuffer> tn = (want_all_head || (want_logits && n == 1)) ? q4->hc_hnorm : nil;
    q4_enc_trunk_step(q4, e, m, n, pos, 0, 0, 0, tn, &head_normed, keep_rows, &n_proj, &n_attn, &n_dn);

    if (want_all_head) {
        q4_enc_hc_mix(q4, e, m, q4->x_hc, 0, q4->hc_hnorm, head_normed,
                      m->hc_head_down, m->hc_head_up, NULL,
                      g->xb, 0, xdim, n, &n_proj);
        enc_mv_n(g, e, m, m->output, g->xb, 0, q4->head_out, 0, E, m->n_vocab, nil, n, xdim, m->n_vocab);
        n_proj++;
        if (want_logits) {
            enc_mem_barrier(g, e);
            int copy_v = m->n_vocab;
            [e setComputePipelineState:g->p_trace_copy];
            [e setBuffer:q4->head_out offset:foff((size_t)(n - 1) * (size_t)m->n_vocab) atIndex:0];
            [e setBuffer:q4->logits_view offset:0 atIndex:1];
            [e setBytes:&copy_v length:sizeof(copy_v) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)copy_v, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else if (want_logits) {
        NSUInteger last_off = foff((size_t)(n - 1) * (size_t)hcd);
        q4_enc_hc_mix(q4, e, m, q4->x_hc, last_off, q4->hc_hnorm, head_normed,
                      m->hc_head_down, m->hc_head_up, NULL,
                      g->xb, 0, xdim, 1, &n_proj);
        enc_mv(g, e, m, m->output, g->xb, 0, q4->logits_view, 0, E, m->n_vocab, nil);
        n_proj++;
    }

    [e endEncoding];
    g->conc_enc = false;
    [cb commit];
    [cb waitUntilCompleted];
    bool ok = cb.status == MTLCommandBufferStatusCompleted && !metal_command_failed(cb);
    if (ok) {
        if (keep_rows) {
            m->ssm_keep_n = n;
            if (m->ple4_layer >= 0) m->ple4_keep_n = n;
        }
        if (want_all_head) q4->head_ready_n = n;
        if (m->spec_exact && n > 1) g_exact_verify_tiles += (unsigned long)n;
        metal_product_buffers++;
        metal_product_dispatches += n_proj;
        metal_qwen_attn_dispatches += n_attn;
        metal_qwen_dn_dispatches += n_dn;
        if (logits_out) *logits_out = want_logits ? m->logits : NULL;
    }
    pthread_mutex_unlock(&h->lock);
    return ok ? 1 : -1;
    }
}

bool gpu_qwen4_metal_head_rows(model_t *m, int row0, int nrows, float *out) {
    @autoreleasepool {
    if (!m || !out || row0 < 0 || nrows < 1 || row0 + nrows > m->n_batch) return false;
    gpu_ink2 *h = m->metal_products;
    if (!h || !h->q4_graph || h->q4_graph->init_failed || h->qwen_ordered) return false;

    pthread_mutex_lock(&h->lock);
    struct qwen4_fast_graph *q4 = h->q4_graph;
    const int E = m->n_embd, hcd = m->hc_count * E, xdim = m->xdim, V = m->n_vocab;
    if (row0 + nrows <= q4->head_ready_n && q4->head_out) {
        memcpy(out, (const float *)q4->head_out.contents + (size_t)row0 * (size_t)V,
               sizeof(float) * (size_t)nrows * (size_t)V);
        pthread_mutex_unlock(&h->lock);
        return true;
    }
    if (!q4_fast_eligible(m, nrows, 0) || !q4_ensure_batch(q4, m, nrows)) {
        pthread_mutex_unlock(&h->lock);
        return false;
    }
    gpu_t *g = q4->g;
    g->xh_src = nil;
    bool direct = (nrows == 1 && out == m->logits);
    if (!direct) {
        size_t need = (size_t)nrows * (size_t)V;
        if (!q4->head_out || q4->head_out_cap < need) {
            id<MTLBuffer> nb = new_f32_scratch(g->dev, need);
            if (!metal_buffer_ok(nb)) {
                release_buf(nb);
                pthread_mutex_unlock(&h->lock);
                return false;
            }
            release_buf(q4->head_out);
            q4->head_out = nb;
            q4->head_out_cap = need;
        }
    }
    id<MTLBuffer> dst = direct ? q4->logits_view : q4->head_out;
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = cb
        ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
        : nil;
    if (!e) {
        pthread_mutex_unlock(&h->lock);
        return false;
    }
    g->conc_enc = true;
    unsigned long n_proj = 0;
    q4_enc_hc_mix(q4, e, m, q4->x_hc, foff((size_t)row0 * (size_t)hcd), q4->hc_hnorm, false,
                  m->hc_head_down, m->hc_head_up, NULL,
                  g->xb, 0, xdim, nrows, &n_proj);
    enc_mv_cols(g, e, m->output, g->xb, 0, dst, 0, E, V, nil, nrows, xdim, V, g_mm_state != 0);
    n_proj++;
    [e endEncoding];
    g->conc_enc = false;
    [cb commit];
    [cb waitUntilCompleted];
    bool ok = cb.status == MTLCommandBufferStatusCompleted && !metal_command_failed(cb);
    if (ok) {
        if (!direct)
            memcpy(out, q4->head_out.contents, sizeof(float) * (size_t)nrows * (size_t)V);
        metal_product_buffers++;
        metal_product_dispatches += n_proj;
    }
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

const char *gpu_qwen4_metal_detail(const model_t *m) {
    const gpu_ink2 *h = m->metal_products;
    if (h->qwen_k && h->qwen_state) return "host-graph,metal-projections,metal-attention,metal-deltanet,f32";
    if (h->qwen_k) return "host-graph,metal-projections,metal-attention,f32";
    if (h->qwen_state) return "host-graph,metal-projections,metal-deltanet,f32";
    return "host-graph,metal-projections,f32";
}

// The inputs are already convolved and L2-normalized by the host. The
// Qwen4-specific sigmoid output gate is applied by the host after readout.
typedef struct { int32_t n, cd, sk, ng, nh, hv, kd, inner; float rcp; } dn_cpu_args;   // kernels_ink2.metal's
_Static_assert(sizeof(dn_cpu_args) == 36, "dn_cpu_args mirrors kernels_ink2.metal");

const float *gpu_qwen4_metal_dn(model_t *m, int layer, int first, int n, const float *beta, const float *decay,
                                float rcp) {
    @autoreleasepool {
    gpu_ink2 *h = m->metal_products;
    if (h && h->q4_graph) h->q4_graph->head_ready_n = 0;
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
        const dn_args normal = { n, cd, 0, 0, cd, sk, ng, nh, hv, kd, inner, DN_L2_EPS, m->rms_eps, 0, 0, 0 };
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
    if (h && h->q4_graph) h->q4_graph->head_ready_n = 0;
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
    if (h->q4_graph) h->q4_graph->head_ready_n = 0;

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

// =============================================================================
// Resident Inkling 2 Mini (inkling2_loop) Metal Engine (Step, Prompt & Cores)
// =============================================================================

#define INK2_MTL_XPAD 16
#define INK2_MTL_MAX_APP 256
enum { INK2_ST_H0 = 0, INK2_ST_H1 = 1, INK2_ST_PRE = 2, INK2_ST_PRE2 = 3, INK2_ST_LAST = 4, INK2_ST_NRAW = 5 };
#define INK2_MTL_PROMPT_RAW 4

typedef struct {
    int x, y;
    int attn_off, attn_n, mlp_off, mlp_n, msg_off, msg_n;
    int append;
    int restart;
    int pre2_after;
} ink2_mtl_app_prog;

struct ink2_mtl_step_prog {
    gpu_ink2_step_plan P;
    gpu_ink2_step_app *app;
    ink2_mtl_app_prog *ap;
    int final_off, final_n, final_x, n_norm;
    id<MTLBuffer> ix, raw, normed, qkv, rd, gt, msgs;
    id<MTLBuffer> att, res, mi, g2, mo, g3, fin, hn, logits;
    size_t SR;
    size_t alloc[16];
    int n_alloc;
};

typedef struct {
    size_t raw, normed, act, rdp;
    int nix, n_rows, max_list, head_cols;
    bool act_own, rdp_own;
} ink2_mtl_prompt_layout;

struct ink2_mtl_prompt_prog {
    gpu_ink2_step_plan P;
    gpu_ink2_step_app *app;
    ink2_mtl_app_prog *ap;
    int *hix;
    int Tp, fin[3];
    ink2_mtl_prompt_layout L;
    id<MTLBuffer> raw, normed, act_buf, rdp_buf;
    size_t dix_off;
    size_t alloc[4];
    int n_alloc;
    bool poison;
};

typedef struct {
    id<MTLBuffer> stores[2];
    id<MTLBuffer> hk, hv;
    size_t off, rb;
    int rows, width;
} ink2_metal_ring;

struct gpu_ink2_kv {
    gpu_ink2 *owner;
    size_t bytes;
    int apps;
    int hist_rows;
    bool q8;
    id<MTLBuffer> post;
    int post_H, post_rows;
    size_t post_bytes;
    id<MTLBuffer> verify_lin;
    size_t *vlin_k_off, *vlin_v_off, *vlin_p0_off, *vlin_p1_off;
    int vlin_pos, vlin_n;
    bool vlin_recording;
    struct dflash_rt *dflash_tap;
    ink2_metal_ring ring[];
};

static bool dflash_ink2_wants_final(const gpu_ink2_kv *kv);
static void dflash_ink2_detach(gpu_ink2_kv *kv);
static void dflash_enc_ink2_capture(const gpu_ink2_kv *kv, id<MTLComputeCommandEncoder> ce,
                                    id<MTLBuffer> src, NSUInteger src_off,
                                    int H, int app_id, int pos, int n_rows);

static void ink2_mtl_step_free(gpu_ink2 *h) {
    struct ink2_mtl_step_prog *S = h ? h->step : NULL;
    if (!S) return;
    id<MTLBuffer> bufs[] = { S->ix, S->raw, S->normed, S->qkv, S->rd, S->gt, S->msgs,
                             S->att, S->res, S->mi, S->g2, S->mo, S->g3, S->fin, S->hn, S->logits };
    for (size_t k = 0; k < sizeof bufs / sizeof *bufs; k++) {
        ink2_rset_remove(h, bufs[k]);
        [bufs[k] release];
    }
    free(S->app);
    free(S->ap);
    free(S);
    h->step = NULL;
}

static void ink2_mtl_prompt_free(gpu_ink2 *h) {
    struct ink2_mtl_prompt_prog *S = h ? h->prompt : NULL;
    if (!S) return;
    ink2_rset_remove(h, S->raw);     [S->raw release];
    ink2_rset_remove(h, S->normed);  [S->normed release];
    if (S->L.act_own) { ink2_rset_remove(h, S->act_buf); [S->act_buf release]; }
    if (S->L.rdp_own) { ink2_rset_remove(h, S->rdp_buf); [S->rdp_buf release]; }
    free(S->app);
    free(S->ap);
    free(S->hix);
    free(S);
    h->prompt = NULL;
}

static void ink2_mtl_ensure_mpp_locked(gpu_ink2 *h) {
    if (!h || !h->mpp_capable || h->mpp_tried) return;
    h->mpp_tried = true;
    char mpp_why[256] = "";
    h->mpp_lib = mpp_library(h->dev, mpp_why, sizeof mpp_why);
    if (h->mpp_lib) {
        h->mpp_pack_xh   = mk_pipeline(h->dev, h->mpp_lib, @"k_mpp_pack_xh");
        h->mpp_moe_tiles = mk_pipeline(h->dev, h->mpp_lib, @"k_mpp_moe_tiles");
        h->mpp_ink2_fa   = mk_pipeline(h->dev, h->mpp_lib, @"k_mpp_ink2_fa");
        for (size_t i = 0; i < sizeof(MPP_MM16_KERNELS) / sizeof(*MPP_MM16_KERNELS); i++)
            h->mpp_mm16[MPP_MM16_KERNELS[i].type] =
                mk_pipeline(h->dev, h->mpp_lib, [NSString stringWithUTF8String:MPP_MM16_KERNELS[i].name]);
        for (size_t i = 0; i < sizeof(MPP_MM_KERNELS) / sizeof(*MPP_MM_KERNELS); i++)
            h->mpp_mm[MPP_MM_KERNELS[i].type] =
                mk_pipeline(h->dev, h->mpp_lib, [NSString stringWithUTF8String:MPP_MM_KERNELS[i].name]);
        for (size_t i = 0; i < sizeof(MPP_MM128_KERNELS) / sizeof(*MPP_MM128_KERNELS); i++)
            h->mpp_mm128[MPP_MM128_KERNELS[i].type] =
                mk_pipeline(h->dev, h->mpp_lib, [NSString stringWithUTF8String:MPP_MM128_KERNELS[i].name]);
        for (size_t i = 0; i < sizeof(MPP_MOE_KERNELS) / sizeof(*MPP_MOE_KERNELS); i++)
            h->mpp_moe[MPP_MOE_KERNELS[i].type] =
                mk_pipeline(h->dev, h->mpp_lib, [NSString stringWithUTF8String:MPP_MOE_KERNELS[i].name]);
    }
}

static bool ink2_mtl_fast_wanted(const gpu_ink2 *h, int E) {
    if (!h || h->test_mv_ref || E < 32) return false;
    if (!metal_mvg_on() || metal_mv_state() == MV_OFF) return false;
    return true;
}

static bool ink2_mtl_mvg_ok(const gpu_ink2 *h, int type, int n_in) {
    if (!h || type < 0 || type > T_Q2_0) return false;
    if (type == T_F32) return h->mvg_f32 != nil && (n_in & 7) == 0 && n_in >= 64;
    if (!h->mvg[type]) return false;
    if (type == T_BF16 || type == T_F16) return (n_in & 3) == 0 && n_in >= 64;
    if (type == T_Q8_0 || type == T_Q4_0 || type == T_IQ4_NL) return (n_in % 32 == 0) && n_in >= 64;
    if (type == T_NVFP4 || type == T_MXFP4) return (n_in % 64 == 0) && n_in >= 64;
    return (n_in % 256 == 0) && n_in >= 256;
}

static bool ink2_mtl_mpp_dense_ok(const gpu_ink2 *h, int type, int n_in, int T, bool fast_mode) {
    if (!fast_mode || T < 16 || !metal_mm_on() || !h->mpp_lib || !h->mpp_pack_xh) return false;
    if (type < 0 || type > T_Q2_0 || !h->mpp_mm[type]) return false;
    const int bs = ggml_block_size(type);
    if (bs <= 0 || n_in % 64 != 0 || n_in % bs != 0) return false;
    if (!h->mpp_xh || !h->mpp_xsc) return false;
    return true;
}

static bool ink2_mtl_pack_xh_slot(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                                  id<MTLBuffer> xbuf, size_t xoff, int n_in, int xs, int T, int slot) {
    const size_t xh_need = (size_t)(slot + 1) * (size_t)T * (size_t)n_in * sizeof(uint16_t);
    const size_t sc_need = (size_t)(slot + 1) * (size_t)T * sizeof(float);
    if (!h->mpp_pack_xh || h->mpp_xh.length < xh_need || h->mpp_xsc.length < sc_need) return false;
    const size_t xh_off = (size_t)slot * (size_t)T * (size_t)n_in * sizeof(uint16_t);
    const size_t sc_off = (size_t)slot * (size_t)T * sizeof(float);
    [ce setComputePipelineState:h->mpp_pack_xh];
    [ce setBuffer:xbuf offset:xoff atIndex:0];
    [ce setBuffer:h->mpp_xh offset:xh_off atIndex:1];
    [ce setBuffer:h->mpp_xsc offset:sc_off atIndex:2];
    [ce setBytes:&n_in length:sizeof n_in atIndex:3];
    [ce setBytes:&xs length:sizeof xs atIndex:4];
    [ce setBytes:&T length:sizeof T atIndex:5];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

typedef struct {
    int n_in, n_out, n_col;
    uint64_t w_off;
    int has_bias, y_stride;
    float w_scale;
    int pad0;
} ink2_mpp_mm_args;

typedef struct {
    int n_in, n_out;
    uint64_t w_off, estride;
    int y_stride, has_bias, bias_stride, slots_per_token;
    int has_escale;
    float w_scale;
} ink2_mpp_moe_args;

typedef struct {
    uint32_t pos, T, heads, kv_heads, dim;
    uint32_t capacity, row_bytes, window, extent, q8;
    float scale;
} ink2_mpp_fa_args;

typedef struct {
    int n_rows, H, has_wt, fast;
    float eps;
} ink2_rms_kargs;

typedef struct {
    int n, fast;
    float cap;
} ink2_elem_kargs;

typedef struct {
    int nq, n_kv, H, T, slab, ois, ots, ix_off, fast;
    float scale;
} ink2_dattn_kargs;

typedef struct {
    int n, d, rs, full, p0, fast;
    float thr, alpha, floor_val;
} ink2_sclip_kargs;

typedef struct {
    int C, K, hd, nkv, R_ring, p0, full, q8, fast;
    uint32_t rb;
    float div, thr, eps;
} ink2_kv_prep_kargs;

typedef struct {
    int C, K, T, p0, has_hist;
    float div;
} ink2_sconv_kargs;

typedef struct {
    int total_rows, dr, ext;
} ink2_bank_kargs;

typedef struct {
    int E, H, K, T, want_mg, fast;
    float scale;
} ink2_route_kargs;

typedef struct {
    int F, in_stride, out_stride, nslots, fast;
    float gc, uc;
} ink2_swiglu_kargs;

typedef struct {
    int H, K, T;
} ink2_msum_kargs;

static bool ink2_mtl_lin(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce, int dev_i, int type,
                         int n_in, int n_out, int T,
                         id<MTLBuffer> xbuf, size_t xoff, int x_stride,
                         id<MTLBuffer> ybuf, size_t yoff, int y_stride,
                         float scale, bool fast_mode, int mpp_slot) {
    if (dev_i < 0 || dev_i >= h->n || !h->t[dev_i].rows || type < 0 || type > T_Q2_0 || !gpu_ink2_runs(h, type))
        return false;
    const ink2_mtl_tensor *wt = &h->t[dev_i];
    if (ink2_mtl_mpp_dense_ok(h, type, n_in, T, fast_mode)) {
        int slot = mpp_slot;
        if (slot < 0) {
            slot = 0;
            if (!ink2_mtl_pack_xh_slot(h, ce, xbuf, xoff, n_in, x_stride, T, 0)) goto fallback_mv;
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        const size_t xh_off = (size_t)slot * (size_t)T * (size_t)n_in * sizeof(uint16_t);
        const size_t sc_off = (size_t)slot * (size_t)T * sizeof(float);
        id<MTLComputePipelineState> ps = h->mpp_mm[type];
        int tile_m = 64, tile_n = 32, ntg = 128;
        if (T >= 96 && n_out >= 128 && h->mpp_mm128[type]) {
            ps = h->mpp_mm128[type];
            tile_m = 32; tile_n = 128; ntg = 128;
        } else if (T <= 16 && h->mpp_mm16[type]) {
            ps = h->mpp_mm16[type];
            tile_m = 32; tile_n = 16; ntg = 64;
        }
        const ink2_mpp_mm_args ma = { n_in, n_out, T, (uint64_t)wt->off, 0, y_stride, scale, 0 };
        [ce setComputePipelineState:ps];
        [ce setBuffer:wt->rows offset:0 atIndex:0];
        [ce setBuffer:h->mpp_xh offset:xh_off atIndex:1];
        [ce setBuffer:ybuf offset:yoff atIndex:2];
        [ce setBytes:&ma length:sizeof ma atIndex:3];
        [ce setBuffer:h->dummy offset:0 atIndex:4];
        [ce setBuffer:h->mpp_xsc offset:sc_off atIndex:5];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + tile_m - 1) / tile_m),
                                             (NSUInteger)((T + tile_n - 1) / tile_n), 1)
          threadsPerThreadgroup:MTLSizeMake((NSUInteger)ntg, 1, 1)];
        return true;
    }
fallback_mv:
    if (fast_mode && scale == 1.0f && ink2_mtl_mvg_ok(h, type, n_in)) {
        id<MTLComputePipelineState> ps = (type == T_F32) ? h->mvg_f32 : h->mvg[type];
        int nt_mv = 128, tg_rows = 16, col_tile = 1;
        if (type == T_Q4_K || type == T_Q5_K || type == T_Q6_K) {
            col_tile = T < 8 ? T : 8;
            nt_mv   = (n_out < 1024) ? 32 : 64;
            tg_rows = (n_out < 1024) ? 2  : 4;
        } else if (type == T_F32 || type == T_Q8_0 || type == T_BF16) {
            nt_mv = 128;
            tg_rows = (n_out >= 1024) ? 16 : 2;
            if ((type == T_BF16 || (type == T_Q8_0 && n_out >= 1024)) && T > 1)
                col_tile = T < 8 ? T : 8;
        }
        const mv_args a = { n_in, n_out, wt->off, 0, T, x_stride, y_stride, col_tile };
        [ce setComputePipelineState:ps];
        [ce setBuffer:wt->rows offset:0 atIndex:0];
        [ce setBuffer:xbuf offset:xoff atIndex:1];
        [ce setBuffer:ybuf offset:yoff atIndex:2];
        [ce setBytes:&a length:sizeof a atIndex:3];
        [ce setBuffer:h->dummy offset:0 atIndex:4];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + tg_rows - 1) / tg_rows),
                                             (NSUInteger)((T + col_tile - 1) / col_tile), 1)
          threadsPerThreadgroup:MTLSizeMake((NSUInteger)nt_mv, 1, 1)];
        return true;
    }
    const mv_args a = { n_in, n_out, wt->off, 0, T, x_stride, y_stride, 1 };
    [ce setComputePipelineState:h->mv[type]];
    [ce setBuffer:wt->rows offset:0 atIndex:0];
    [ce setBuffer:xbuf offset:xoff atIndex:1];
    [ce setBuffer:ybuf offset:yoff atIndex:2];
    [ce setBytes:&a length:sizeof a atIndex:3];
    [ce setBuffer:h->dummy offset:0 atIndex:4];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + 3) / 4), (NSUInteger)T, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (scale != 1.0f) {
        return false;
    }
    return true;
}

static void ink2_mtl_enc_rms(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                             id<MTLBuffer> xbuf, size_t xoff,
                             id<MTLBuffer> wbuf, size_t woff,
                             id<MTLBuffer> ybuf, size_t yoff,
                             int rows, int H, float eps, bool fast_mode) {
    const ink2_rms_kargs a = { rows, H, wbuf != nil ? 1 : 0, fast_mode ? 1 : 0, eps };
    [ce setComputePipelineState:h->p_rms];
    [ce setBuffer:xbuf offset:xoff atIndex:0];
    [ce setBuffer:wbuf ? wbuf : h->dummy offset:wbuf ? woff : 0 atIndex:1];
    [ce setBuffer:ybuf offset:yoff atIndex:2];
    [ce setBytes:&a length:sizeof a atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void ink2_mtl_enc_add(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                             id<MTLBuffer> abuf, size_t aoff,
                             id<MTLBuffer> bbuf, size_t boff,
                             id<MTLBuffer> obuf, size_t ooff, int n) {
    [ce setComputePipelineState:h->p_add];
    [ce setBuffer:abuf offset:aoff atIndex:0];
    [ce setBuffer:bbuf offset:boff atIndex:1];
    [ce setBuffer:obuf offset:ooff atIndex:2];
    [ce setBytes:&n length:sizeof n atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 255) / 256), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void ink2_mtl_enc_copy(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                              id<MTLBuffer> dbuf, size_t doff,
                              id<MTLBuffer> sbuf, size_t soff, int n) {
    [ce setComputePipelineState:h->p_copy];
    [ce setBuffer:dbuf offset:doff atIndex:0];
    [ce setBuffer:sbuf offset:soff atIndex:1];
    [ce setBytes:&n length:sizeof n atIndex:2];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 255) / 256), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void ink2_mtl_enc_softcap(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                                 id<MTLBuffer> vbuf, size_t voff, int n, float cap, bool fast_mode) {
    const ink2_elem_kargs a = { n, fast_mode ? 1 : 0, cap };
    [ce setComputePipelineState:h->p_softcap];
    [ce setBuffer:vbuf offset:voff atIndex:0];
    [ce setBytes:&a length:sizeof a atIndex:1];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 255) / 256), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void ink2_mtl_enc_sconv(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                               id<MTLBuffer> cwbuf, size_t cwoff,
                               id<MTLBuffer> xbuf, size_t xoff,
                               id<MTLBuffer> ybuf, size_t yoff,
                               id<MTLBuffer> hbuf, size_t hoff,
                               int C, int K, int T, int p0) {
    const float div_v = (float)sqrt((double)(K + 1));
    const ink2_sconv_kargs a = { C, K, T, p0, hbuf != nil ? 1 : 0, div_v };
    [ce setComputePipelineState:h->p_sconv];
    [ce setBuffer:cwbuf offset:cwoff atIndex:0];
    [ce setBuffer:xbuf offset:xoff atIndex:1];
    [ce setBuffer:ybuf offset:yoff atIndex:2];
    [ce setBuffer:hbuf ? hbuf : h->dummy offset:hbuf ? hoff : 0 atIndex:3];
    [ce setBytes:&a length:sizeof a atIndex:4];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((C + 127) / 128), (NSUInteger)T, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (hbuf && K > 1) {
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        const int ns = T < K - 1 ? T : K - 1;
        [ce setComputePipelineState:h->p_cstore];
        [ce setBuffer:hbuf offset:hoff atIndex:0];
        [ce setBuffer:xbuf offset:xoff atIndex:1];
        [ce setBytes:&a length:sizeof a atIndex:2];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((C + 127) / 128), (NSUInteger)ns, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void ink2_mtl_enc_sconv_t1(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                                  id<MTLBuffer> cwbuf, size_t cwoff,
                                  id<MTLBuffer> xbuf, size_t xoff,
                                  id<MTLBuffer> hbuf, size_t hoff,
                                  id<MTLBuffer> addbuf, size_t addoff,
                                  id<MTLBuffer> ybuf, size_t yoff,
                                  int C, int K, int p0) {
    const float div_v = (float)sqrt((double)(K + 1));
    const struct { int C, K, p0, has_add; float div; } a = { C, K, p0, addbuf != nil ? 1 : 0, div_v };
    [ce setComputePipelineState:h->p_sconv_t1];
    [ce setBuffer:cwbuf offset:cwoff atIndex:0];
    [ce setBuffer:xbuf offset:xoff atIndex:1];
    [ce setBuffer:hbuf offset:hoff atIndex:2];
    [ce setBuffer:addbuf ? addbuf : h->dummy offset:addbuf ? addoff : 0 atIndex:3];
    [ce setBuffer:ybuf offset:yoff atIndex:4];
    [ce setBytes:&a length:sizeof a atIndex:5];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((C + 127) / 128), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static bool ink2_mtl_msg_core(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                              int n_roles, int T, int H, int rk, float eps,
                              const gpu_ink2_msg_role *roles,
                              id<MTLBuffer> dx, size_t dx_off,
                              id<MTLBuffer> dm, size_t dm_off,
                              id<MTLBuffer> dout, size_t dout_off,
                              bool fast_mode) {
    const size_t fb = sizeof(float), rows = (size_t)n_roles * (size_t)T, TH = (size_t)T * (size_t)H;
    if (!h->p_msgnorm || !h->p_msgcomb ||
        h->mgh.length < fb * rows * 2 * (size_t)H || h->md.length < fb * rows * (size_t)rk ||
        h->mfa.length < fb * rows * (size_t)H || h->mga.length < fb * rows * (size_t)H)
        return false;

    const ink2_rms_kargs na = { (int)rows, H, 0, fast_mode ? 1 : 0, eps };
    [ce setComputePipelineState:h->p_msgnorm];
    [ce setBuffer:dx offset:dx_off atIndex:0];
    [ce setBuffer:dm offset:dm_off atIndex:1];
    [ce setBuffer:h->mgh offset:0 atIndex:2];
    [ce setBytes:&na length:sizeof na atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)(2 * rows), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    bool use_mpp_wd = h->mpp_xh.length >= sizeof(uint16_t) * (size_t)n_roles * (size_t)T * (size_t)(2 * H) &&
                      h->mpp_xsc.length >= fb * (size_t)n_roles * (size_t)T;
    for (int k = 0; use_mpp_wd && k < n_roles; k++)
        if (!ink2_mtl_mpp_dense_ok(h, roles[k].t_d, 2 * H, T, fast_mode)) use_mpp_wd = false;
    if (use_mpp_wd) {
        for (int k = 0; k < n_roles; k++)
            if (!ink2_mtl_pack_xh_slot(h, ce, h->mgh, fb * (size_t)k * (size_t)T * 2 * (size_t)H, 2 * H, 2 * H, T, k))
                return false;
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    for (int k = 0; k < n_roles; k++) {
        if (!ink2_mtl_lin(h, ce, roles[k].i_d, roles[k].t_d, 2 * H, rk, T,
                          h->mgh, fb * (size_t)k * (size_t)T * 2 * (size_t)H, 2 * H,
                          h->md, fb * (size_t)k * (size_t)T * (size_t)rk, rk,
                          roles[k].s_d, fast_mode, use_mpp_wd ? k : -1))
            return false;
    }
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    bool use_mpp_fg = h->mpp_xh.length >= sizeof(uint16_t) * (size_t)n_roles * (size_t)T * (size_t)rk &&
                      h->mpp_xsc.length >= fb * (size_t)n_roles * (size_t)T;
    for (int k = 0; use_mpp_fg && k < n_roles; k++)
        if (!ink2_mtl_mpp_dense_ok(h, roles[k].t_f, rk, T, fast_mode) ||
            !ink2_mtl_mpp_dense_ok(h, roles[k].t_g, rk, T, fast_mode))
            use_mpp_fg = false;
    if (use_mpp_fg) {
        for (int k = 0; k < n_roles; k++)
            if (!ink2_mtl_pack_xh_slot(h, ce, h->md, fb * (size_t)k * (size_t)T * (size_t)rk, rk, rk, T, k))
                return false;
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    for (int k = 0; k < n_roles; k++) {
        if (!ink2_mtl_lin(h, ce, roles[k].i_f, roles[k].t_f, rk, H, T,
                          h->md, fb * (size_t)k * (size_t)T * (size_t)rk, rk,
                          h->mfa, fb * (size_t)k * TH, H,
                          roles[k].s_f, fast_mode, use_mpp_fg ? k : -1) ||
            !ink2_mtl_lin(h, ce, roles[k].i_g, roles[k].t_g, rk, H, T,
                          h->md, fb * (size_t)k * (size_t)T * (size_t)rk, rk,
                          h->mga, fb * (size_t)k * TH, H,
                          roles[k].s_g, fast_mode, use_mpp_fg ? k : -1))
            return false;
    }
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    const ink2_elem_kargs ca = { (int)(rows * (size_t)H), fast_mode ? 1 : 0, 0.0f };
    [ce setComputePipelineState:h->p_msgcomb];
    [ce setBuffer:h->mfa offset:0 atIndex:0];
    [ce setBuffer:h->mga offset:0 atIndex:1];
    [ce setBuffer:dx offset:dx_off atIndex:2];
    [ce setBuffer:dm offset:dm_off atIndex:3];
    [ce setBuffer:dout offset:dout_off atIndex:4];
    [ce setBytes:&ca length:sizeof ca atIndex:5];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows * (size_t)H + 255) / 256), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

typedef struct {
    uint32_t pos, heads, kv_heads, dim;
    uint32_t capacity, row_bytes, window, extent, keys, q8;
    float scale;
} ink2_metal_attn_args;

static bool ink2_mtl_attn_core(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                               gpu_ink2_kv *kv, int app, int T, int p0,
                               int nh, int nkv, int hd, int window, int global, int ext,
                               float scale, bool fast_mode, bool *fused_gate_out) {
    if (fused_gate_out) *fused_gate_out = false;
    const ink2_metal_ring *r = &kv->ring[app];
    const int Q = nh * hd;
    const size_t qrow = sizeof(float) * (size_t)Q;
    const size_t relrow = sizeof(float) * (size_t)nh * (size_t)ext;
    const size_t skrow = sizeof(float) * (size_t)nh;

    // 1. Apple M5 Metal 4 TensorOps Ring FlashAttention for T >= 16 at hd == 128
    if (fast_mode && !h->test_attn_ref && T >= 16 && hd == 128 && metal_mm_on() && h->mpp_ink2_fa) {
        const ink2_mpp_fa_args fa = {
            (uint32_t)p0, (uint32_t)T, (uint32_t)nh, (uint32_t)nkv, (uint32_t)hd,
            (uint32_t)r->rows, (uint32_t)r->rb, global ? 0u : (uint32_t)window,
            (uint32_t)ext, kv->q8 ? 1u : 0u, scale
        };
        [ce setComputePipelineState:h->mpp_ink2_fa];
        [ce setBuffer:h->aq offset:0 atIndex:0];
        [ce setBuffer:r->stores[0] offset:r->off atIndex:1];
        [ce setBuffer:r->stores[1] offset:r->off atIndex:2];
        [ce setBuffer:h->attn_relative offset:0 atIndex:3];
        [ce setBuffer:h->attn_sink offset:0 atIndex:4];
        [ce setBuffer:h->aatt offset:0 atIndex:5];
        [ce setBytes:&fa length:sizeof fa atIndex:6];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)nh, (NSUInteger)((T + 31) / 32), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    // 2. Fast 3:1 GQA 8-Chunk Ring Attention for 1 <= T < 16 (0-ULP identical T=1 vs T=2..15)
    if (fast_mode && !h->test_attn_ref && hd == 128 && (nh % nkv == 0) && (nh / nkv <= 4) &&
        h->p_gqa_chunk && h->p_gqa_reduce) {
        const size_t ml_per_tok = sizeof(float) * 2 * (size_t)nh * 8;
        const size_t o_per_tok  = sizeof(float) * (size_t)nh * 8 * 128;
        int slice_cap = (int)(h->gqa_o.length / o_per_tok);
        const int ml_cap = (int)(h->gqa_ml.length / ml_per_tok);
        if (ml_cap < slice_cap) slice_cap = ml_cap;
        if (slice_cap >= 1) {
            if (fused_gate_out && !h->gqa_gate_tried) {
                h->gqa_gate_tried = true;
                h->p_gqa_reduce_gate = mk_pipeline(h->dev, h->lib, @"k_ink2_gqa_reduce_gate");
            }
            const bool fuse_gate = fused_gate_out && h->p_gqa_reduce_gate != nil;
            const int fast_i = fast_mode ? 1 : 0;
            for (int t0 = 0; t0 < T;) {
                const int nt = (T - t0 < slice_cap) ? (T - t0) : slice_cap;
                const ink2_metal_attn_args aa = {
                    (uint32_t)(p0 + t0), (uint32_t)nh, (uint32_t)nkv, (uint32_t)hd,
                    (uint32_t)r->rows, (uint32_t)r->rb, global ? 0u : (uint32_t)window,
                    (uint32_t)ext, 0u, kv->q8 ? 1u : 0u, scale
                };
                [ce setComputePipelineState:h->p_gqa_chunk];
                [ce setBuffer:h->aq offset:(size_t)t0 * qrow atIndex:0];
                [ce setBuffer:r->stores[0] offset:r->off atIndex:1];
                [ce setBuffer:r->stores[1] offset:r->off atIndex:2];
                [ce setBuffer:h->attn_relative offset:(size_t)t0 * relrow atIndex:3];
                [ce setBuffer:h->gqa_ml offset:0 atIndex:4];
                [ce setBuffer:h->gqa_o offset:0 atIndex:5];
                [ce setBytes:&aa length:sizeof aa atIndex:6];
                [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)nkv, (NSUInteger)nt, 8)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (fuse_gate) {
                    [ce setComputePipelineState:h->p_gqa_reduce_gate];
                    [ce setBuffer:h->gqa_ml offset:0 atIndex:0];
                    [ce setBuffer:h->gqa_o offset:0 atIndex:1];
                    [ce setBuffer:h->attn_sink offset:(size_t)t0 * skrow atIndex:2];
                    [ce setBuffer:h->bga offset:(size_t)t0 * qrow atIndex:3];
                    [ce setBuffer:h->aatt offset:(size_t)t0 * qrow atIndex:4];
                    [ce setBytes:&aa length:sizeof aa atIndex:5];
                    [ce setBytes:&fast_i length:sizeof fast_i atIndex:6];
                } else {
                    [ce setComputePipelineState:h->p_gqa_reduce];
                    [ce setBuffer:h->gqa_ml offset:0 atIndex:0];
                    [ce setBuffer:h->gqa_o offset:0 atIndex:1];
                    [ce setBuffer:h->attn_sink offset:(size_t)t0 * skrow atIndex:2];
                    [ce setBuffer:h->aatt offset:(size_t)t0 * qrow atIndex:3];
                    [ce setBytes:&aa length:sizeof aa atIndex:4];
                }
                [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)nh, (NSUInteger)nt, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                t0 += nt;
                if (t0 < T) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            if (fuse_gate) *fused_gate_out = true;
            return true;
        }
    }

    // 3. Exact stored-logit attention pair (arbitrary hd <= 256, 0-ULP T=1 vs T>1)
    const int last = p0 + T;
    const int max_keys = (!global && window < last) ? window : last;
    size_t cols = h->attn_scores.length / (sizeof(float) * (size_t)nh * (size_t)(max_keys > 0 ? max_keys : 1));
    if (cols == 0) return false;
    for (int t0 = 0; t0 < T;) {
        const int nt = (size_t)(T - t0) < cols ? (T - t0) : (int)cols;
        const int keys = (!global && window < p0 + t0 + nt) ? window : (p0 + t0 + nt);
        const ink2_metal_attn_args aa = {
            (uint32_t)(p0 + t0), (uint32_t)nh, (uint32_t)nkv, (uint32_t)hd,
            (uint32_t)r->rows, (uint32_t)r->rb, global ? 0u : (uint32_t)window,
            (uint32_t)ext, (uint32_t)keys, kv->q8 ? 1u : 0u, scale
        };
        [ce setComputePipelineState:h->attn_logits];
        [ce setBuffer:h->aq offset:(size_t)t0 * qrow atIndex:0];
        [ce setBuffer:r->stores[0] offset:r->off atIndex:1];
        [ce setBuffer:h->attn_relative offset:(size_t)t0 * relrow atIndex:2];
        [ce setBuffer:h->attn_scores offset:0 atIndex:3];
        [ce setBytes:&aa length:sizeof aa atIndex:4];
        [ce dispatchThreads:MTLSizeMake((NSUInteger)keys, (NSUInteger)nh, (NSUInteger)nt)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [ce setComputePipelineState:h->attn_values];
        [ce setBuffer:r->stores[1] offset:r->off atIndex:0];
        [ce setBuffer:h->attn_sink offset:(size_t)t0 * skrow atIndex:1];
        [ce setBuffer:h->attn_scores offset:0 atIndex:2];
        [ce setBuffer:h->aatt offset:(size_t)t0 * qrow atIndex:3];
        [ce setBytes:&aa length:sizeof aa atIndex:4];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)nh, (NSUInteger)nt, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        t0 += nt;
        if (t0 < T) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    return true;
}

static bool ink2_mtl_block_args_ok(const gpu_ink2 *h, const gpu_ink2_kv *kv, int app, const gpu_ink2_block *b, int T) {
    if (!h || !kv || kv->owner != h || !b || !gpu_ink2_block_ok(h) || app < 0 || app >= kv->apps || T <= 0 ||
        kv->hist_rows != b->K - 1 || b->K < 2 || b->nh <= 0 || b->nkv <= 0 || b->nh % b->nkv ||
        b->hd <= 0 || b->hd > 256 || kv->ring[app].width != b->nkv * b->hd || T > kv->ring[app].rows)
        return false;
    for (int k = 0; k < GI2_NF; k++)
        if (b->fi[k] < 0 || b->fi[k] >= h->n || !h->t[b->fi[k]].rows) return false;
    return true;
}

static bool ink2_mtl_block_core(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                                gpu_ink2_kv *kv, int app, const gpu_ink2_block *b, int T, int p0,
                                id<MTLBuffer> dxq, size_t dxq_off,
                                id<MTLBuffer> dxk, size_t dxk_off,
                                id<MTLBuffer> dxv, size_t dxv_off,
                                id<MTLBuffer> dout, size_t dout_off,
                                bool fast_mode) {
    if (!ink2_mtl_block_args_ok(h, kv, app, b, T) || p0 < 0 || !dxq || !dxk || !dxv || !dout) return false;
    const int H = b->H, nh = b->nh, nkv = b->nkv, hd = b->hd, K = b->K;
    const int C = nkv * hd, Q = nh * hd, dr = b->dr, ext = b->ext, R_dyn = nkv * K;
    const size_t fb = sizeof(float), t = (size_t)T;
    if (h->blin_k.length < fb * t * (size_t)C || h->blin_v.length < fb * t * (size_t)C ||
        h->bdyn_k.length < fb * t * (size_t)R_dyn || h->bdyn_v.length < fb * t * (size_t)R_dyn ||
        h->brs.length < fb * t * (size_t)(nh * dr) || h->bga.length < fb * t * (size_t)Q ||
        h->aq.length < fb * t * (size_t)Q || h->aatt.length < fb * t * (size_t)Q ||
        h->attn_relative.length < fb * t * (size_t)(nh * ext) || h->attn_sink.length < fb * t * (size_t)nh)
        return false;

    const int full = b->global ? 1 : 0;
    const ink2_metal_ring *ring = &kv->ring[app];

    // Pre-pack distinct inputs (dxq, dxk, dxv) once for Apple M5 MPP TensorOps prefill so all 6 or 8 projections run concurrently!
    int sq = -1, sk = -1, sv = -1;
    if (fast_mode && T >= 16 && metal_mm_on() && h->mpp_lib && (H % 64 == 0)) {
        if (ink2_mtl_pack_xh_slot(h, ce, dxq, dxq_off, H, H, T, 0)) {
            sq = 0;
            if (dxk == dxq && dxk_off == dxq_off) {
                sk = 0;
            } else if (ink2_mtl_pack_xh_slot(h, ce, dxk, dxk_off, H, H, T, 1)) {
                sk = 1;
            }
            if (dxv == dxq && dxv_off == dxq_off) {
                sv = 0;
            } else if (dxv == dxk && dxv_off == dxk_off) {
                sv = sk;
            } else if (sk >= 0 && ink2_mtl_pack_xh_slot(h, ce, dxv, dxv_off, H, H, T, 2)) {
                sv = 2;
            }
            if (sk < 0 || sv < 0) { sq = sk = sv = -1; }
            else [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }

    // Stage 1: All 6 (sliding) or 8 (full) independent projections encoded concurrently!
    if (!ink2_mtl_lin(h, ce, b->vi[GI2_Q], b->vtype[GI2_Q], H, Q, T, dxq, dxq_off, H, h->aq, 0, Q, 1.0f, fast_mode, sq) ||
        !ink2_mtl_lin(h, ce, b->vi[GI2_K], b->vtype[GI2_K], H, C, T, dxk, dxk_off, H, h->blin_k, 0, C, 1.0f, fast_mode, sk) ||
        !ink2_mtl_lin(h, ce, b->vi[GI2_V], b->vtype[GI2_V], H, C, T, dxv, dxv_off, H, h->blin_v, 0, C, 1.0f, fast_mode, sv) ||
        (full && (!ink2_mtl_lin(h, ce, b->vi[GI2_KD], b->vtype[GI2_KD], H, R_dyn, T, dxk, dxk_off, H, h->bdyn_k, 0, R_dyn, 1.0f, fast_mode, sk) ||
                  !ink2_mtl_lin(h, ce, b->vi[GI2_VD], b->vtype[GI2_VD], H, R_dyn, T, dxv, dxv_off, H, h->bdyn_v, 0, R_dyn, 1.0f, fast_mode, sv))) ||
        !ink2_mtl_lin(h, ce, b->vi[GI2_R], b->vtype[GI2_R], H, nh * dr, T, dxq, dxq_off, H, h->brs, 0, nh * dr, 1.0f, fast_mode, sq) ||
        !ink2_mtl_lin(h, ce, b->vi[GI2_S], b->vtype[GI2_S], H, nh, T, dxq, dxq_off, H, h->attn_sink, 0, nh, 1.0f, fast_mode, sq) ||
        !ink2_mtl_lin(h, ce, b->vi[GI2_G], b->vtype[GI2_G], H, Q, T, dxq, dxq_off, H, h->bga, 0, Q, 1.0f, fast_mode, sq))
        return false;
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Stage 2: Q scaled_clip, R scaled_clip, and fused K+V kv_prep (shortconv + dynamic taps + norm + ring store) concurrently!
    const ink2_sclip_kargs sc_q = { nh, hd, Q, full, p0, fast_mode ? 1 : 0, b->qk_clip, b->log_alpha, b->log_floor };
    [ce setComputePipelineState:h->p_sclip];
    [ce setBuffer:h->aq offset:0 atIndex:0];
    [ce setBuffer:h->t[b->fi[GI2_QS]].rows offset:h->t[b->fi[GI2_QS]].off atIndex:1];
    [ce setBuffer:h->apos offset:0 atIndex:2];
    [ce setBytes:&sc_q length:sizeof sc_q atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)nh, (NSUInteger)T, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    const ink2_sclip_kargs sc_r = { nh, dr, nh * dr, full, p0, fast_mode ? 1 : 0, b->rel_clip, b->log_alpha, b->log_floor };
    [ce setComputePipelineState:h->p_sclip];
    [ce setBuffer:h->brs offset:0 atIndex:0];
    [ce setBuffer:h->t[b->fi[GI2_RS]].rows offset:h->t[b->fi[GI2_RS]].off atIndex:1];
    [ce setBuffer:h->apos offset:0 atIndex:2];
    [ce setBytes:&sc_r length:sizeof sc_r atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)nh, (NSUInteger)T, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    const float kv_div = (float)sqrt((double)(full ? 2 * K + 1 : K + 1));
    const ink2_kv_prep_kargs kp = {
        C, K, hd, nkv, ring->rows, p0, full, kv->q8 ? 1 : 0, fast_mode ? 1 : 0,
        (uint32_t)ring->rb, kv_div, b->qk_clip, b->eps
    };
    [ce setComputePipelineState:h->p_kv_prep];
    [ce setBuffer:h->blin_k offset:0 atIndex:0];
    [ce setBuffer:h->blin_v offset:0 atIndex:1];
    [ce setBuffer:ring->hk offset:0 atIndex:2];
    [ce setBuffer:ring->hv offset:0 atIndex:3];
    [ce setBuffer:h->bdyn_k offset:0 atIndex:4];
    [ce setBuffer:h->bdyn_v offset:0 atIndex:5];
    [ce setBuffer:h->t[b->fi[GI2_KC]].rows offset:h->t[b->fi[GI2_KC]].off atIndex:6];
    [ce setBuffer:h->t[b->fi[GI2_VC]].rows offset:h->t[b->fi[GI2_VC]].off atIndex:7];
    [ce setBuffer:ring->stores[0] offset:ring->off atIndex:8];
    [ce setBuffer:ring->stores[1] offset:ring->off atIndex:9];
    [ce setBytes:&kp length:sizeof kp atIndex:10];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)nkv, (NSUInteger)T, 2)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Stage 3: Relative bank projection + K/V conv history stores concurrently!
    const ink2_bank_kargs ba = { T * nh, dr, ext };
    [ce setComputePipelineState:h->p_bank_t];
    [ce setBuffer:h->brs offset:0 atIndex:0];
    [ce setBuffer:h->t[b->fi[GI2_RP]].rows offset:h->t[b->fi[GI2_RP]].off atIndex:1];
    [ce setBuffer:h->attn_relative offset:0 atIndex:2];
    [ce setBytes:&ba length:sizeof ba atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((ext + 127) / 128), (NSUInteger)((T * nh + 7) / 8), 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (K > 1) {
        const int ns = T < K - 1 ? T : K - 1;
        const ink2_sconv_kargs ca = { C, K, T, p0, 1, kv_div };
        [ce setComputePipelineState:h->p_cstore];
        [ce setBuffer:ring->hk offset:0 atIndex:0];
        [ce setBuffer:h->blin_k offset:0 atIndex:1];
        [ce setBytes:&ca length:sizeof ca atIndex:2];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((C + 127) / 128), (NSUInteger)ns, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [ce setComputePipelineState:h->p_cstore];
        [ce setBuffer:ring->hv offset:0 atIndex:0];
        [ce setBuffer:h->blin_v offset:0 atIndex:1];
        [ce setBytes:&ca length:sizeof ca atIndex:2];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((C + 127) / 128), (NSUInteger)ns, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (kv->vlin_recording && kv->verify_lin) {
            ink2_mtl_enc_copy(h, ce, kv->verify_lin, kv->vlin_k_off[app], h->blin_k, 0, T * C);
            ink2_mtl_enc_copy(h, ce, kv->verify_lin, kv->vlin_v_off[app], h->blin_v, 0, T * C);
        }
    }
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Stage 4: Ring attention core -> sigmoid output gate -> O projection
    bool fused_gate = false;
    if (!ink2_mtl_attn_core(h, ce, kv, app, T, p0, nh, nkv, hd, b->window, full, ext, b->scale, fast_mode, &fused_gate))
        return false;
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (!fused_gate) {
        const ink2_elem_kargs ga = { T * Q, fast_mode ? 1 : 0, 0.0f };
        [ce setComputePipelineState:h->p_gate];
        [ce setBuffer:h->aatt offset:0 atIndex:0];
        [ce setBuffer:h->bga offset:0 atIndex:1];
        [ce setBytes:&ga length:sizeof ga atIndex:2];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((T * Q + 255) / 256), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    return ink2_mtl_lin(h, ce, b->vi[GI2_O], b->vtype[GI2_O], Q, H, T, h->aatt, 0, Q, dout, dout_off, H, 1.0f, fast_mode, -1);
}

static void ink2_ensure_moe_eoff_locked(gpu_ink2 *h) {
    if (!h->moe_eoff_tried) {
        h->moe_eoff_tried = true;
        h->p_moe_eoff = mk_pipeline(h->dev, h->lib, @"k_ink2_moe_build_eoff");
    }
}

static void ink2_ensure_moe_grp_locked(gpu_ink2 *h, int type13, int type2) {
    ink2_ensure_moe_eoff_locked(h);
    if (type13 >= 0 && type13 <= T_Q2_0 && !h->moe_grp_tried[0][type13]) {
        h->moe_grp_tried[0][type13] = true;
        for (size_t i = 0; i < sizeof(MOE_GUAG_GRP_KERNELS) / sizeof(*MOE_GUAG_GRP_KERNELS); i++)
            if (MOE_GUAG_GRP_KERNELS[i].type == type13) {
                h->moe_guag_grp[type13] =
                    mk_pipeline(h->dev, h->lib, [NSString stringWithUTF8String:MOE_GUAG_GRP_KERNELS[i].name]);
                break;
            }
    }
    if (type2 >= 0 && type2 <= T_Q2_0 && !h->moe_grp_tried[1][type2]) {
        h->moe_grp_tried[1][type2] = true;
        for (size_t i = 0; i < sizeof(MOE_MVG_GRP_KERNELS) / sizeof(*MOE_MVG_GRP_KERNELS); i++)
            if (MOE_MVG_GRP_KERNELS[i].type == type2) {
                h->moe_mvg_grp[type2] =
                    mk_pipeline(h->dev, h->lib, [NSString stringWithUTF8String:MOE_MVG_GRP_KERNELS[i].name]);
                break;
            }
    }
}

static bool ink2_mtl_experts_slots(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                                   int i13, int i2, int type13, int type2, size_t rb13, size_t rb2,
                                   int H, int F, int E, int K, int T,
                                   id<MTLBuffer> dx, size_t dx_off,
                                   id<MTLBuffer> s13_buf, size_t s13_off,
                                   id<MTLBuffer> s2_buf, size_t s2_off,
                                   float gate_cap, float up_cap,
                                   id<MTLBuffer> dout, size_t dout_off,
                                   bool fast_mode) {
    if (i13 < 0 || i13 >= h->n || i2 < 0 || i2 >= h->n || type13 < 0 || type13 > T_Q2_0 || type2 < 0 || type2 > T_Q2_0)
        return false;
    const ink2_mtl_tensor *w13 = &h->t[i13], *w2 = &h->t[i2];
    if (!w13->rows || !w2->rows) return false;
    const int nslots = T * K;
    const size_t fb = sizeof(float);
    if (h->eswiglu.length < fb * (size_t)nslots * (size_t)F ||
        h->edn.length < fb * (size_t)nslots * (size_t)H ||
        h->slot_ex.length < sizeof(int) * (size_t)nslots ||
        h->slot_wt.length < fb * (size_t)nslots)
        return false;

    const uint64_t est13 = (uint64_t)(2 * F) * (uint64_t)rb13;
    const uint64_t est2  = (uint64_t)H * (uint64_t)rb2;

    // Regime 3: Apple M5 Metal 4 TensorOps Grouped MoE GEMM for prefill (T >= 16)
    const int bs13 = ggml_block_size(type13), bs2 = ggml_block_size(type2);
    const size_t max_tiles = (size_t)(nslots / 32 + E + 4);
    if (fast_mode && T >= 16 && E <= 512 && metal_moe_mm_on() && metal_mm_on() && h->mpp_lib &&
        h->mpp_moe[type13] && h->mpp_moe[type2] && h->mpp_moe_tiles && h->mpp_pack_xh)
        ink2_ensure_moe_eoff_locked(h);
    if (fast_mode && T >= 16 && E <= 512 && metal_moe_mm_on() && metal_mm_on() && h->mpp_lib &&
        h->mpp_moe[type13] && h->mpp_moe[type2] && h->mpp_moe_tiles && h->mpp_pack_xh && h->p_moe_eoff &&
        (H % 64 == 0) && (F % 64 == 0) && bs13 > 0 && bs2 > 0 && (H % bs13 == 0) && (F % bs2 == 0) &&
        h->eact.length >= fb * (size_t)nslots * (size_t)(2 * F) &&
        h->moe_colmap.length >= sizeof(int) * (size_t)nslots &&
        h->moe_eoff.length >= 2u * sizeof(int) * (size_t)(E + 1) &&
        h->mpp_tiles.length >= sizeof(uint32_t) * (1 + 3 * max_tiles) &&
        h->mpp_xh.length >= sizeof(uint16_t) * (size_t)(T * H > nslots * F ? T * H : nslots * F) &&
        h->mpp_xsc.length >= fb * (size_t)nslots) {
        atomic_fetch_add(&g_ink2_mpp_moe_dispatches, 1);

        [ce setComputePipelineState:h->p_moe_eoff];
        [ce setBuffer:h->slot_ex offset:0 atIndex:0];
        [ce setBuffer:h->moe_colmap offset:0 atIndex:1];
        [ce setBuffer:h->moe_eoff offset:0 atIndex:2];
        [ce setBytes:&E length:sizeof E atIndex:3];
        [ce setBytes:&nslots length:sizeof nslots atIndex:4];
        [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [ce setComputePipelineState:h->mpp_pack_xh];
        [ce setBuffer:dx offset:dx_off atIndex:0];
        [ce setBuffer:h->mpp_xh offset:0 atIndex:1];
        [ce setBuffer:h->mpp_xsc offset:0 atIndex:2];
        [ce setBytes:&H length:sizeof H atIndex:3];
        [ce setBytes:&H length:sizeof H atIndex:4];
        [ce setBytes:&T length:sizeof T atIndex:5];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [ce setComputePipelineState:h->mpp_moe_tiles];
        [ce setBuffer:h->moe_eoff offset:0 atIndex:0];
        [ce setBuffer:h->mpp_tiles offset:0 atIndex:1];
        [ce setBytes:&E length:sizeof E atIndex:2];
        [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

        const NSUInteger tile_bound = (NSUInteger)(nslots / 32 + E);
        const ink2_mpp_moe_args ma13 = { H, 2 * F, (uint64_t)w13->off, est13, 2 * F, 0, 0, K, s13_buf != nil ? 1 : 0, 1.0f };
        [ce setComputePipelineState:h->mpp_moe[type13]];
        [ce setBuffer:w13->rows offset:0 atIndex:0];
        [ce setBuffer:h->mpp_xh offset:0 atIndex:1];
        [ce setBuffer:h->eact offset:0 atIndex:2];
        [ce setBytes:&ma13 length:sizeof ma13 atIndex:3];
        [ce setBuffer:h->dummy offset:0 atIndex:4];
        [ce setBuffer:h->moe_colmap offset:0 atIndex:5];
        [ce setBuffer:h->mpp_tiles offset:0 atIndex:6];
        [ce setBuffer:h->mpp_xsc offset:0 atIndex:7];
        [ce setBuffer:s13_buf ? s13_buf : h->dummy offset:s13_buf ? s13_off : 0 atIndex:8];
        [ce dispatchThreadgroups:MTLSizeMake(tile_bound, (NSUInteger)((2 * F + 63) / 64), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

        const ink2_swiglu_kargs swa = { F, 2 * F, F, nslots, 1, gate_cap, up_cap };
        [ce setComputePipelineState:h->p_swiglu_slots];
        [ce setBuffer:h->eact offset:0 atIndex:0];
        [ce setBuffer:h->eswiglu offset:0 atIndex:1];
        [ce setBytes:&swa length:sizeof swa atIndex:2];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((F + 255) / 256), (NSUInteger)nslots, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [ce setComputePipelineState:h->mpp_pack_xh];
        [ce setBuffer:h->eswiglu offset:0 atIndex:0];
        [ce setBuffer:h->mpp_xh offset:0 atIndex:1];
        [ce setBuffer:h->mpp_xsc offset:0 atIndex:2];
        [ce setBytes:&F length:sizeof F atIndex:3];
        [ce setBytes:&F length:sizeof F atIndex:4];
        [ce setBytes:&nslots length:sizeof nslots atIndex:5];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)nslots, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

        const ink2_mpp_moe_args ma2 = { F, H, (uint64_t)w2->off, est2, H, 0, 0, 0, s2_buf != nil ? 1 : 0, 1.0f };
        [ce setComputePipelineState:h->mpp_moe[type2]];
        [ce setBuffer:w2->rows offset:0 atIndex:0];
        [ce setBuffer:h->mpp_xh offset:0 atIndex:1];
        [ce setBuffer:h->edn offset:0 atIndex:2];
        [ce setBytes:&ma2 length:sizeof ma2 atIndex:3];
        [ce setBuffer:h->dummy offset:0 atIndex:4];
        [ce setBuffer:h->moe_colmap offset:0 atIndex:5];
        [ce setBuffer:h->mpp_tiles offset:0 atIndex:6];
        [ce setBuffer:h->mpp_xsc offset:0 atIndex:7];
        [ce setBuffer:s2_buf ? s2_buf : h->dummy offset:s2_buf ? s2_off : 0 atIndex:8];
        [ce dispatchThreadgroups:MTLSizeMake(tile_bound, (NSUInteger)((H + 63) / 64), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

        const ink2_msum_kargs msa = { H, K, T };
        [ce setComputePipelineState:h->p_msum_slots];
        [ce setBuffer:h->edn offset:0 atIndex:0];
        [ce setBuffer:h->slot_wt offset:0 atIndex:1];
        [ce setBuffer:dout offset:dout_off atIndex:2];
        [ce setBytes:&msa length:sizeof msa atIndex:3];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 255) / 256), (NSUInteger)T, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    // Regime 1: Fast Decode & Speculative Verify (1 <= T < 16) via 4+4-row coalesced fused k_moe_guag(_grp)_* + k_moe_mvg(_grp)_*
    if (fast_mode && h->cap_buf && (h->moe_guag[type13] || h->moe_gua[type13]) && (h->moe_mvg[type2] || h->moe_mv[type2])) {
        float *caps = (float *)h->cap_buf.contents;
        caps[0] = gate_cap;
        caps[1] = up_cap;
        const moe_gua_args ga = {
            .n_in = H, .n_out = F,
            .g_off = (uint64_t)w13->off, .u_off = (uint64_t)(w13->off + (size_t)F * rb13),
            .estride_g = est13, .estride_u = est13,
            .xs = H, .has_bias = s13_buf != nil ? 2 : 0, .act = 3, .slots_per_token = K, .ys = F
        };
        if (T >= 2 && E <= 512 &&
            h->moe_colmap.length >= sizeof(int) * (size_t)nslots &&
            h->moe_eoff.length >= sizeof(int) * 2u * (size_t)(E + 1))
            ink2_ensure_moe_grp_locked(h, type13, type2);
        const bool can_grp = T >= 2 && E <= 512 && h->p_moe_eoff &&
                             h->moe_colmap.length >= sizeof(int) * (size_t)nslots &&
                             h->moe_eoff.length >= sizeof(int) * 2u * (size_t)(E + 1) &&
                             h->moe_guag_grp[type13] != nil && h->moe_mvg_grp[type2] != nil;
        if (can_grp) {
            NSUInteger act_off = (NSUInteger)(E + 1) * sizeof(int);
            int max_act = nslots < E ? nslots : E;
            [ce setComputePipelineState:h->p_moe_eoff];
            [ce setBuffer:h->slot_ex offset:0 atIndex:0];
            [ce setBuffer:h->moe_colmap offset:0 atIndex:1];
            [ce setBuffer:h->moe_eoff offset:0 atIndex:2];
            [ce setBytes:&E length:sizeof E atIndex:3];
            [ce setBytes:&nslots length:sizeof nslots atIndex:4];
            [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [ce setComputePipelineState:h->moe_guag_grp[type13]];
            [ce setBuffer:w13->rows offset:0 atIndex:0];
            [ce setBuffer:dx offset:dx_off atIndex:1];
            [ce setBuffer:h->eswiglu offset:0 atIndex:2];
            [ce setBytes:&ga length:sizeof ga atIndex:3];
            [ce setBuffer:h->moe_eoff offset:0 atIndex:4];
            [ce setBuffer:h->moe_colmap offset:0 atIndex:5];
            [ce setBuffer:s13_buf ? s13_buf : h->dummy offset:s13_buf ? s13_off : 0 atIndex:6];
            [ce setBuffer:h->cap_buf offset:0 atIndex:7];
            [ce setBuffer:h->moe_eoff offset:act_off atIndex:8];
            [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((F + 3) / 4), (NSUInteger)max_act, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

            const moe_args da = { F, H, (uint64_t)w2->off, est2, F, H, s2_buf != nil ? 2 : 0, 0, 0, nslots };
            [ce setComputePipelineState:h->moe_mvg_grp[type2]];
            [ce setBuffer:w2->rows offset:0 atIndex:0];
            [ce setBuffer:h->eswiglu offset:0 atIndex:1];
            [ce setBuffer:h->edn offset:0 atIndex:2];
            [ce setBytes:&da length:sizeof da atIndex:3];
            [ce setBuffer:h->moe_eoff offset:0 atIndex:4];
            [ce setBuffer:h->moe_colmap offset:0 atIndex:5];
            [ce setBuffer:s2_buf ? s2_buf : h->dummy offset:s2_buf ? s2_off : 0 atIndex:6];
            [ce setBuffer:h->moe_eoff offset:act_off atIndex:7];
            [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 7) / 8), (NSUInteger)max_act, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            const bool guag = h->moe_guag[type13] != nil && (type13 != T_BF16 || (H & 3) == 0);
            id<MTLComputePipelineState> p13 = guag ? h->moe_guag[type13] : h->moe_gua[type13];
            const int rpb13 = guag ? 16 : 4;
            [ce setComputePipelineState:p13];
            [ce setBuffer:w13->rows offset:0 atIndex:0];
            [ce setBuffer:dx offset:dx_off atIndex:1];
            [ce setBuffer:h->eswiglu offset:0 atIndex:2];
            [ce setBytes:&ga length:sizeof ga atIndex:3];
            [ce setBuffer:h->slot_ex offset:0 atIndex:4];
            [ce setBuffer:s13_buf ? s13_buf : h->dummy offset:s13_buf ? s13_off : 0 atIndex:5];
            [ce setBuffer:h->cap_buf offset:0 atIndex:6];
            [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((F + rpb13 - 1) / rpb13), (NSUInteger)nslots, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

            const moe_args da = { F, H, (uint64_t)w2->off, est2, F, H, s2_buf != nil ? 2 : 0, 0, 0, nslots };
            const bool mvg2 = h->moe_mvg[type2] != nil && (type2 != T_BF16 || (F & 3) == 0);
            id<MTLComputePipelineState> p2 = mvg2 ? h->moe_mvg[type2] : h->moe_mv[type2];
            const int rpb2 = mvg2 ? 16 : 4;
            [ce setComputePipelineState:p2];
            [ce setBuffer:w2->rows offset:0 atIndex:0];
            [ce setBuffer:h->eswiglu offset:0 atIndex:1];
            [ce setBuffer:h->edn offset:0 atIndex:2];
            [ce setBytes:&da length:sizeof da atIndex:3];
            [ce setBuffer:h->slot_ex offset:0 atIndex:4];
            [ce setBuffer:s2_buf ? s2_buf : h->dummy offset:s2_buf ? s2_off : 0 atIndex:5];
            [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + rpb2 - 1) / rpb2), (NSUInteger)nslots, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        const ink2_msum_kargs msa = { H, K, T };
        [ce setComputePipelineState:h->p_msum_slots];
        [ce setBuffer:h->edn offset:0 atIndex:0];
        [ce setBuffer:h->slot_wt offset:0 atIndex:1];
        [ce setBuffer:dout offset:dout_off atIndex:2];
        [ce setBytes:&msa length:sizeof msa atIndex:3];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 255) / 256), (NSUInteger)T, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    // Regime 2: Exact Reference (!fast_mode) via k_moe_mv_* + exact nc_f64 k_ink2_swiglu_slots + k_moe_mv_*
    if (!h->moe_mv[type13] || !h->moe_mv[type2] || h->eact.length < fb * (size_t)nslots * (size_t)(2 * F))
        return false;
    const moe_args ga = { H, 2 * F, (uint64_t)w13->off, est13, H, 2 * F, s13_buf != nil ? 2 : 0, 0, K, nslots };
    [ce setComputePipelineState:h->moe_mv[type13]];
    [ce setBuffer:w13->rows offset:0 atIndex:0];
    [ce setBuffer:dx offset:dx_off atIndex:1];
    [ce setBuffer:h->eact offset:0 atIndex:2];
    [ce setBytes:&ga length:sizeof ga atIndex:3];
    [ce setBuffer:h->slot_ex offset:0 atIndex:4];
    [ce setBuffer:s13_buf ? s13_buf : h->dummy offset:s13_buf ? s13_off : 0 atIndex:5];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * F + 3) / 4), (NSUInteger)nslots, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    const ink2_swiglu_kargs swa = { F, 2 * F, F, nslots, 0, gate_cap, up_cap };
    [ce setComputePipelineState:h->p_swiglu_slots];
    [ce setBuffer:h->eact offset:0 atIndex:0];
    [ce setBuffer:h->eswiglu offset:0 atIndex:1];
    [ce setBytes:&swa length:sizeof swa atIndex:2];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((F + 255) / 256), (NSUInteger)nslots, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    const moe_args da = { F, H, (uint64_t)w2->off, est2, F, H, s2_buf != nil ? 2 : 0, 0, 0, nslots };
    [ce setComputePipelineState:h->moe_mv[type2]];
    [ce setBuffer:w2->rows offset:0 atIndex:0];
    [ce setBuffer:h->eswiglu offset:0 atIndex:1];
    [ce setBuffer:h->edn offset:0 atIndex:2];
    [ce setBytes:&da length:sizeof da atIndex:3];
    [ce setBuffer:h->slot_ex offset:0 atIndex:4];
    [ce setBuffer:s2_buf ? s2_buf : h->dummy offset:s2_buf ? s2_off : 0 atIndex:5];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), (NSUInteger)nslots, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    const ink2_msum_kargs msa = { H, K, T };
    [ce setComputePipelineState:h->p_msum_slots];
    [ce setBuffer:h->edn offset:0 atIndex:0];
    [ce setBuffer:h->slot_wt offset:0 atIndex:1];
    [ce setBuffer:dout offset:dout_off atIndex:2];
    [ce setBytes:&msa length:sizeof msa atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 255) / 256), (NSUInteger)T, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

static bool ink2_mtl_route_launch(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                                  int ir, int E, int H, int K, int T, float scale, bool want_mg,
                                  id<MTLBuffer> dx, size_t dx_off,
                                  id<MTLBuffer> dbr, size_t dbr_off,
                                  bool fast_mode) {
    if (ir < 0 || ir >= h->n || !h->t[ir].rows) return false;
    const size_t te = (size_t)T * (size_t)E, nslots = (size_t)T * (size_t)K;
    if (h->rsc.length < sizeof(float) * te || h->rwt.length < sizeof(float) * te ||
        h->rch.length < te || (want_mg && h->rmg.length < sizeof(float) * (size_t)T) ||
        h->slot_ex.length < sizeof(int) * nslots || h->slot_wt.length < sizeof(float) * nslots)
        return false;

    const ink2_route_kargs ra = { E, H, K, T, want_mg ? 1 : 0, fast_mode ? 1 : 0, scale };
    if (fast_mode) {
        if (T == 1 && H <= 4096 && (H & 3) == 0 && !h->rscores_t1_tried) {
            h->rscores_t1_tried = true;
            h->p_rscores_t1 = mk_pipeline(h->dev, h->lib, @"k_ink2_route_scores_fast_t1");
        }
        const bool use_t1 = (T == 1 && H <= 4096 && (H & 3) == 0 && h->p_rscores_t1 != nil);
        [ce setComputePipelineState:use_t1 ? h->p_rscores_t1 : h->p_rscores_fast];
        [ce setBuffer:h->t[ir].rows offset:h->t[ir].off atIndex:0];
        [ce setBuffer:dx offset:dx_off atIndex:1];
        [ce setBuffer:h->rsc offset:0 atIndex:2];
        [ce setBytes:&ra length:sizeof ra atIndex:3];
        if (use_t1)
            [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((E + 3) / 4), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        else
            [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((E + 7) / 8), (NSUInteger)T, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        const NSUInteger nsb = (NSUInteger)((E + 31) / 32) * (NSUInteger)((T + 7) / 8);
        [ce setComputePipelineState:h->p_rscores_exact];
        [ce setBuffer:h->t[ir].rows offset:h->t[ir].off atIndex:0];
        [ce setBuffer:dx offset:dx_off atIndex:1];
        [ce setBuffer:h->rsc offset:0 atIndex:2];
        [ce setBytes:&ra length:sizeof ra atIndex:3];
        [ce dispatchThreadgroups:MTLSizeMake(nsb, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [ce setComputePipelineState:h->p_rtopk_slots];
    [ce setBuffer:h->rsc offset:0 atIndex:0];
    [ce setBuffer:dbr offset:dbr_off atIndex:1];
    [ce setBuffer:h->rch offset:0 atIndex:2];
    [ce setBuffer:h->rwt offset:0 atIndex:3];
    [ce setBuffer:want_mg ? h->rmg : h->dummy offset:0 atIndex:4];
    [ce setBuffer:h->slot_ex offset:0 atIndex:5];
    [ce setBuffer:h->slot_wt offset:0 atIndex:6];
    [ce setBytes:&ra length:sizeof ra atIndex:7];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((T + 3) / 4), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return true;
}

static bool ink2_mtl_route_experts_core(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                                        int ir, float scale, int K,
                                        int i13, int i2, int type13, int type2, size_t rb13, size_t rb2,
                                        int H, int F, int E, int T,
                                        id<MTLBuffer> dx, size_t dx_off,
                                        id<MTLBuffer> dbr, size_t dbr_off,
                                        id<MTLBuffer> s13_buf, size_t s13_off,
                                        id<MTLBuffer> s2_buf, size_t s2_off,
                                        float gate_cap, float up_cap, bool want_mg,
                                        id<MTLBuffer> dout, size_t dout_off,
                                        bool fast_mode) {
    return ink2_mtl_route_launch(h, ce, ir, E, H, K, T, scale, want_mg, dx, dx_off, dbr, dbr_off, fast_mode) &&
           ink2_mtl_experts_slots(h, ce, i13, i2, type13, type2, rb13, rb2, H, F, E, K, T,
                                  dx, dx_off, s13_buf, s13_off, s2_buf, s2_off, gate_cap, up_cap,
                                  dout, dout_off, fast_mode);
}

bool gpu_ink2_experts_ok(const gpu_ink2 *h) {
    return h && h->p_hroute_slots && h->p_swiglu_slots && h->p_msum_slots;
}

bool gpu_ink2_reserve_experts(gpu_ink2 *h, int T, int H, int F, int E, int U) {
    @autoreleasepool {
    if (!gpu_ink2_experts_ok(h) || T <= 0 || H <= 0 || F <= 0 || E <= 0 || U <= 0) return false;
    const size_t fb = sizeof(float), nslots = (size_t)T * (size_t)U, te = (size_t)T * (size_t)E;
    const size_t max_tiles = nslots / 32 + (size_t)E + 4;
    const size_t xh_elems_dense = 8 * (size_t)T * (size_t)H;
    const size_t xh_elems_moe   = nslots * (size_t)F;
    const size_t xh_elems = xh_elems_dense > xh_elems_moe ? xh_elems_dense : xh_elems_moe;
    const size_t xsc_elems = (3 * (size_t)T) > nslots ? (3 * (size_t)T) : nslots;
    pthread_mutex_lock(&h->lock);
    bool ok = metal_ink2_attn_buffer(h, &h->ex, fb * (size_t)T * (size_t)H) &&
              metal_ink2_attn_buffer(h, &h->eo, fb * (size_t)T * (size_t)H) &&
              metal_ink2_attn_buffer(h, &h->eact, fb * nslots * 2 * (size_t)F) &&
              metal_ink2_attn_buffer(h, &h->eswiglu, fb * nslots * (size_t)F) &&
              metal_ink2_attn_buffer(h, &h->edn, fb * nslots * (size_t)H) &&
              metal_ink2_attn_buffer(h, &h->rsc, fb * te) &&
              metal_ink2_attn_buffer(h, &h->rwt, fb * te) &&
              metal_ink2_attn_buffer(h, &h->rch, te) &&
              metal_ink2_attn_buffer(h, &h->rmg, fb * (size_t)T) &&
              metal_ink2_attn_buffer(h, &h->rbr, fb * (size_t)E) &&
              metal_ink2_attn_buffer(h, &h->slot_ex, sizeof(int) * nslots) &&
              metal_ink2_attn_buffer(h, &h->slot_wt, fb * nslots) &&
              metal_ink2_attn_buffer(h, &h->moe_colmap, sizeof(int) * nslots) &&
              metal_ink2_attn_buffer(h, &h->moe_eoff, sizeof(int) * 2u * (size_t)(E + 1)) &&
              metal_ink2_attn_buffer(h, &h->esc_buf, fb * 2 * (size_t)E) &&
              metal_ink2_attn_buffer(h, &h->cap_buf, fb * 4);
    if (ok && h->mpp_capable && T >= 16 && (H % 64 == 0)) {
        ink2_mtl_ensure_mpp_locked(h);
    }
    if (ok && h->mpp_lib) {
        ok = metal_ink2_attn_buffer(h, &h->mpp_xh, sizeof(uint16_t) * xh_elems) &&
             metal_ink2_attn_buffer(h, &h->mpp_xsc, fb * xsc_elems) &&
             metal_ink2_attn_buffer(h, &h->mpp_tiles, sizeof(uint32_t) * (1 + 3 * max_tiles));
    }
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

void gpu_ink2_release_experts(gpu_ink2 *h) {
    @autoreleasepool {
    if (!h) return;
    pthread_mutex_lock(&h->lock);
    id<MTLBuffer> *ptrs[] = {
        &h->ex, &h->eo, &h->eact, &h->eswiglu, &h->edn,
        &h->rsc, &h->rwt, &h->rch, &h->rmg, &h->rbr,
        &h->slot_ex, &h->slot_wt, &h->moe_colmap, &h->moe_eoff, &h->esc_buf, &h->cap_buf,
        &h->mpp_xh, &h->mpp_xsc, &h->mpp_tiles
    };
    for (size_t k = 0; k < sizeof ptrs / sizeof *ptrs; k++) {
        if (*ptrs[k]) {
            ink2_rset_remove(h, *ptrs[k]);
            [*ptrs[k] release];
            *ptrs[k] = nil;
        }
    }
    pthread_mutex_unlock(&h->lock);
    }
}

bool gpu_ink2_experts(gpu_ink2 *h, int i13, int i2, int type13, int type2, size_t rb13, size_t rb2, int H, int F,
                      int E, int T, const float *x, const unsigned char *chosen, const float *wt, const float *s13,
                      const float *s2, float gate_cap, float up_cap, float *out) {
    @autoreleasepool {
    if (!gpu_ink2_experts_ok(h) || !x || !chosen || !wt || !out || T <= 0 || H <= 0 || F <= 0 || E <= 0)
        return false;
    int max_k = 0;
    for (int t = 0; t < T; t++) {
        int c = 0;
        for (int e = 0; e < E; e++) c += chosen[(size_t)t * (size_t)E + (size_t)e] != 0;
        if (c > max_k) max_k = c;
    }
    if (max_k == 0) {
        memset(out, 0, sizeof(float) * (size_t)T * (size_t)H);
        return true;
    }
    const size_t fb = sizeof(float), TH = (size_t)T * (size_t)H, te = (size_t)T * (size_t)E;
    pthread_mutex_lock(&h->lock);
    bool ok = h->ex.length >= fb * TH && h->eo.length >= fb * TH &&
              h->rch.length >= te && h->rwt.length >= fb * te &&
              h->slot_ex.length >= sizeof(int) * (size_t)T * (size_t)max_k &&
              h->slot_wt.length >= fb * (size_t)T * (size_t)max_k &&
              (!s13 || h->esc_buf.length >= fb * (size_t)E) &&
              (!s2 || h->esc_buf.length >= fb * 2 * (size_t)E);
    if (!ok) {
        pthread_mutex_unlock(&h->lock);
        if (!gpu_ink2_reserve_experts(h, T, H, F, E, max_k)) return false;
        pthread_mutex_lock(&h->lock);
        ok = true;
    }
    memcpy(h->ex.contents, x, fb * TH);
    memcpy(h->rch.contents, chosen, te);
    memcpy(h->rwt.contents, wt, fb * te);
    if (s13) memcpy(h->esc_buf.contents, s13, fb * (size_t)E);
    if (s2)  memcpy((float *)h->esc_buf.contents + E, s2, fb * (size_t)E);

    const bool fast_mode = ink2_mtl_fast_wanted(h, E);
    id<MTLCommandBuffer> cb = [h->q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    ok = ce != nil;
    if (ok) {
        const ink2_route_kargs ra = { E, H, max_k, T, 0, fast_mode ? 1 : 0, 1.0f };
        [ce setComputePipelineState:h->p_hroute_slots];
        [ce setBuffer:h->rch offset:0 atIndex:0];
        [ce setBuffer:h->rwt offset:0 atIndex:1];
        [ce setBuffer:h->slot_ex offset:0 atIndex:2];
        [ce setBuffer:h->slot_wt offset:0 atIndex:3];
        [ce setBytes:&ra length:sizeof ra atIndex:4];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((T + 63) / 64), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

        ok = ink2_mtl_experts_slots(h, ce, i13, i2, type13, type2, rb13, rb2, H, F, E, max_k, T,
                                    h->ex, 0, s13 ? h->esc_buf : nil, 0,
                                    s2 ? h->esc_buf : nil, fb * (size_t)E,
                                    gate_cap, up_cap, h->eo, 0, fast_mode);
        [ce endEncoding];
        if (ok) {
            ink2_rset_commit(h);
            [cb commit];
            [cb waitUntilCompleted];
            ok = cb.status == MTLCommandBufferStatusCompleted && !metal_command_failed(cb);
            if (ok) memcpy(out, h->eo.contents, fb * TH);
        }
    }
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

void gpu_ink2_test_experts_ref(gpu_ink2 *h, int on) { (void)h; (void)on; }
void gpu_ink2_test_mv_ref(gpu_ink2 *h, int on) {
    if (!h) return;
    pthread_mutex_lock(&h->lock);
    h->test_mv_ref = on != 0;
    pthread_mutex_unlock(&h->lock);
}
long gpu_ink2_test_stats(gpu_ink2 *h, size_t caps[5]) { (void)h; (void)caps; return -1; }
int gpu_ink2_test_devform(gpu_ink2 *h, long calls[3]) { (void)h; (void)calls; return -1; }
void gpu_ink2_test_bounded(gpu_ink2 *h, int on) { (void)h; (void)on; }
long gpu_ink2_test_body_readbacks(gpu_ink2 *h) { (void)h; return 0; }
bool gpu_ink2_test_poison_body(gpu_ink2 *h) { (void)h; return false; }

bool gpu_ink2_msg_ok(const gpu_ink2 *h) {
    return h && h->p_msgnorm && h->p_msgcomb;
}

bool gpu_ink2_reserve_msg(gpu_ink2 *h, int T, int H, int rk) {
    @autoreleasepool {
    if (!gpu_ink2_msg_ok(h) || T <= 0 || H <= 0 || rk <= 0) return false;
    const size_t fb = sizeof(float), rows = 3 * (size_t)T;
    pthread_mutex_lock(&h->lock);
    bool ok = metal_ink2_attn_buffer(h, &h->mx, fb * rows * (size_t)H) &&
              metal_ink2_attn_buffer(h, &h->mm, fb * rows * (size_t)H) &&
              metal_ink2_attn_buffer(h, &h->mout, fb * rows * (size_t)H) &&
              metal_ink2_attn_buffer(h, &h->mgh, fb * rows * 2 * (size_t)H) &&
              metal_ink2_attn_buffer(h, &h->md, fb * rows * (size_t)rk) &&
              metal_ink2_attn_buffer(h, &h->mfa, fb * rows * (size_t)H) &&
              metal_ink2_attn_buffer(h, &h->mga, fb * rows * (size_t)H);
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

bool gpu_ink2_msg_steps(gpu_ink2 *h, int n_roles, int T, int H, int rk, float eps, const gpu_ink2_msg_role *roles,
                        const float *const *xs, const float *const *ms, size_t ms_stride, float *const *outs) {
    @autoreleasepool {
    if (!gpu_ink2_msg_ok(h) || n_roles < 1 || n_roles > 3 || T <= 0 || H <= 0 || rk <= 0 || !roles ||
        !xs || !ms || !outs || ms_stride < (size_t)H)
        return false;
    for (int k = 0; k < n_roles; k++)
        if (!xs[k] || !ms[k] || !outs[k]) return false;
    const size_t fb = sizeof(float), rows = (size_t)n_roles * (size_t)T, TH = (size_t)T * (size_t)H;
    pthread_mutex_lock(&h->lock);
    if (h->mx.length < fb * rows * (size_t)H || h->mm.length < fb * rows * (size_t)H ||
        h->mout.length < fb * rows * (size_t)H || h->mgh.length < fb * rows * 2 * (size_t)H ||
        h->md.length < fb * rows * (size_t)rk || h->mfa.length < fb * rows * (size_t)H ||
        h->mga.length < fb * rows * (size_t)H) {
        pthread_mutex_unlock(&h->lock);
        if (!gpu_ink2_reserve_msg(h, T, H, rk)) return false;
        pthread_mutex_lock(&h->lock);
    }
    float *dx = (float *)h->mx.contents, *dm = (float *)h->mm.contents;
    for (int k = 0; k < n_roles; k++) {
        memcpy(dx + (size_t)k * TH, xs[k], fb * TH);
        for (int t = 0; t < T; t++)
            memcpy(dm + (size_t)k * TH + (size_t)t * (size_t)H, ms[k] + (size_t)t * ms_stride, fb * (size_t)H);
    }
    const bool fast_mode = !h->test_mv_ref && H >= 1024 && metal_mvg_on() && metal_mv_state() != MV_OFF;
    id<MTLCommandBuffer> cb = [h->q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    bool ok = ce != nil && ink2_mtl_msg_core(h, ce, n_roles, T, H, rk, eps, roles, h->mx, 0, h->mm, 0, h->mout, 0, fast_mode);
    if (ce) [ce endEncoding];
    if (ok) {
        ink2_rset_commit(h);
        [cb commit];
        [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted && !metal_command_failed(cb);
        const float *res = (const float *)h->mout.contents;
        for (int k = 0; ok && k < n_roles; k++)
            memcpy(outs[k], res + (size_t)k * TH, fb * TH);
    }
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

bool gpu_ink2_route_ok(const gpu_ink2 *h) {
    return h && h->p_rscores_exact && h->p_rscores_fast && h->p_rtopk_slots;
}

bool gpu_ink2_route_experts(gpu_ink2 *h, int ir, const float *br, float scale, int K, int i13, int i2, int type13,
                            int type2, size_t rb13, size_t rb2, int H, int F, int E, int T, const float *x,
                            const float *s13, const float *s2, float gate_cap, float up_cap, float *out,
                            unsigned char *chosen_out, float *margin_out) {
    @autoreleasepool {
    if (!gpu_ink2_route_ok(h) || !gpu_ink2_experts_ok(h) || !br || !x || !out ||
        T <= 0 || H <= 0 || F <= 0 || E <= 0 || K < 1 || K > E)
        return false;
    const size_t fb = sizeof(float), TH = (size_t)T * (size_t)H, te = (size_t)T * (size_t)E;
    pthread_mutex_lock(&h->lock);
    if (h->ex.length < fb * TH || h->eo.length < fb * TH || h->rbr.length < fb * (size_t)E ||
        h->rsc.length < fb * te || h->rwt.length < fb * te || h->rch.length < te ||
        h->slot_ex.length < sizeof(int) * (size_t)T * (size_t)K) {
        pthread_mutex_unlock(&h->lock);
        if (!gpu_ink2_reserve_experts(h, T, H, F, E, K)) return false;
        pthread_mutex_lock(&h->lock);
    }
    memcpy(h->ex.contents, x, fb * TH);
    memcpy(h->rbr.contents, br, fb * (size_t)E);
    if (s13) memcpy(h->esc_buf.contents, s13, fb * (size_t)E);
    if (s2)  memcpy((float *)h->esc_buf.contents + E, s2, fb * (size_t)E);

    const bool fast_mode = ink2_mtl_fast_wanted(h, E);
    id<MTLCommandBuffer> cb = [h->q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    bool ok = ce != nil &&
              ink2_mtl_route_experts_core(h, ce, ir, scale, K, i13, i2, type13, type2, rb13, rb2, H, F, E, T,
                                          h->ex, 0, h->rbr, 0,
                                          s13 ? h->esc_buf : nil, 0,
                                          s2 ? h->esc_buf : nil, fb * (size_t)E,
                                          gate_cap, up_cap, margin_out != NULL, h->eo, 0, fast_mode);
    if (ce) [ce endEncoding];
    if (ok) {
        ink2_rset_commit(h);
        [cb commit];
        [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted && !metal_command_failed(cb);
        if (ok) {
            memcpy(out, h->eo.contents, fb * TH);
            if (chosen_out) memcpy(chosen_out, h->rch.contents, te);
            if (margin_out) memcpy(margin_out, h->rmg.contents, fb * (size_t)T);
        }
    }
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

bool gpu_ink2_test_route(gpu_ink2 *h, int ir, const float *br, float scale, int K, int E, int H, int T,
                         const float *x, float *sc, unsigned char *chosen, float *wt) {
    @autoreleasepool {
    if (!gpu_ink2_route_ok(h) || ir < 0 || ir >= h->n || T <= 0 || E <= 0 || H <= 0 || K < 1 || K > E ||
        !br || !x || !sc || !chosen || !wt)
        return false;
    if (!gpu_ink2_reserve_experts(h, T, H, 16, E, K)) return false;
    const size_t fb = sizeof(float), te = (size_t)T * (size_t)E;
    pthread_mutex_lock(&h->lock);
    memcpy(h->ex.contents, x, fb * (size_t)T * (size_t)H);
    memcpy(h->rbr.contents, br, fb * (size_t)E);
    id<MTLCommandBuffer> cb = [h->q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    bool ok = ce != nil && ink2_mtl_route_launch(h, ce, ir, E, H, K, T, scale, false, h->ex, 0, h->rbr, 0, false);
    if (ce) [ce endEncoding];
    if (ok) {
        ink2_rset_commit(h);
        [cb commit];
        [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted && !metal_command_failed(cb);
        if (ok) {
            memcpy(sc, h->rsc.contents, fb * te);
            memcpy(chosen, h->rch.contents, te);
            memcpy(wt, h->rwt.contents, fb * te);
        }
    }
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

bool gpu_ink2_test_ptanh(gpu_ink2 *h, const float *x, float *y, int n) {
    @autoreleasepool {
    if (!h || !h->p_test_ptanh || n <= 0 || !x || !y) return false;
    const size_t b = sizeof(float) * (size_t)n;
    id<MTLBuffer> bx = [h->dev newBufferWithBytes:x length:b options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [h->dev newBufferWithLength:b options:MTLResourceStorageModeShared];
    bool ok = bx && by;
    if (ok) {
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:h->p_test_ptanh];
        [ce setBuffer:bx offset:0 atIndex:0];
        [ce setBuffer:by offset:0 atIndex:1];
        [ce setBytes:&n length:sizeof n atIndex:2];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted;
        if (ok) memcpy(y, by.contents, b);
    }
    [bx release]; [by release];
    return ok;
    }
}

bool gpu_ink2_test_pexpf(gpu_ink2 *h, const float *x, float *y, int n) {
    @autoreleasepool {
    if (!h || !h->p_test_pexpf || n <= 0 || !x || !y) return false;
    const size_t b = sizeof(float) * (size_t)n;
    id<MTLBuffer> bx = [h->dev newBufferWithBytes:x length:b options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [h->dev newBufferWithLength:b options:MTLResourceStorageModeShared];
    bool ok = bx && by;
    if (ok) {
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:h->p_test_pexpf];
        [ce setBuffer:bx offset:0 atIndex:0];
        [ce setBuffer:by offset:0 atIndex:1];
        [ce setBytes:&n length:sizeof n atIndex:2];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted;
        if (ok) memcpy(y, by.contents, b);
    }
    [bx release]; [by release];
    return ok;
    }
}

bool gpu_ink2_test_swiglu(gpu_ink2 *h, float *act, int F, int cols, float gate_cap, float up_cap, int bounded) {
    @autoreleasepool {
    (void)bounded;
    if (!h || !h->p_swiglu_slots || !act || F <= 0 || cols <= 0) return false;
    const size_t b = sizeof(float) * (size_t)cols * 2 * (size_t)F;
    id<MTLBuffer> ba = [h->dev newBufferWithBytes:act length:b options:MTLResourceStorageModeShared];
    if (!ba) return false;
    const ink2_swiglu_kargs swa = { F, 2 * F, 2 * F, cols, 0, gate_cap, up_cap };
    id<MTLCommandBuffer> cb = [h->q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:h->p_swiglu_slots];
    [ce setBuffer:ba offset:0 atIndex:0];
    [ce setBuffer:ba offset:0 atIndex:1];
    [ce setBytes:&swa length:sizeof swa atIndex:2];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)((F + 255) / 256), (NSUInteger)cols, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [ce endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    bool ok = cb.status == MTLCommandBufferStatusCompleted;
    if (ok) memcpy(act, ba.contents, b);
    [ba release];
    return ok;
    }
}

bool gpu_ink2_even(const gpu_ink2 *h, int i) {
    return h && i >= 0 && i < h->n && h->t[i].rows && h->t[i].off % 2 == 0;
}
bool gpu_ink2_nvfp4_words_ok(const gpu_ink2 *h, int i) {
    return h && i >= 0 && i < h->n && h->t[i].rows && h->t[i].off % 4 == 0;
}
void gpu_ink2_release_view(gpu_ink2 *h, int i) {
    if (!h || i < 0 || i >= h->n || !h->t[i].rows) return;
    ink2_rset_remove(h, h->t[i].rows);
    ink2_rset_remove(h, h->t[i].scale);
    [h->t[i].rows release];
    [h->t[i].scale release];
    h->t[i].rows = h->t[i].scale = nil;
    h->t[i].bytes = 0;
}
void gpu_ink2_test_put_offset(gpu_ink2 *h, int off) { if (h) h->test_put_off = off; }

bool gpu_ink2_test_seg_misaligned(gpu_ink2 *h, const void *w, int n_in, int n_out, int E, const float *esc,
                                  const int *cnt, const float *x, int off, float *y_route, float *y_shipped) {
    (void)h; (void)w; (void)n_in; (void)n_out; (void)E; (void)esc; (void)cnt; (void)x; (void)off; (void)y_route;
    (void)y_shipped;
    return false;
}
bool gpu_ink2_test_scaled_clip(gpu_ink2 *h, float *y, const float *scale, int T, int n, int d, int rs,
                               float thr, int full, float alpha, float floor_, const int *pos) {
    @autoreleasepool {
    if (!h || !h->p_sclip || !y || !scale || !pos || T <= 0 || n <= 0 || d <= 0 || rs < n * d) return false;
    const size_t yb = sizeof(float) * (size_t)T * (size_t)rs, sb = sizeof(float) * (size_t)n * (size_t)d,
                 pb = sizeof(int) * (size_t)T;
    id<MTLBuffer> by = [h->dev newBufferWithBytes:y length:yb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bs = [h->dev newBufferWithBytes:scale length:sb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bp = [h->dev newBufferWithBytes:pos length:pb options:MTLResourceStorageModeShared];
    bool ok = by && bs && bp;
    if (ok) {
        const ink2_sclip_kargs a = { n, d, rs, full, pos[0], 0, thr, alpha, floor_ };
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:h->p_sclip];
        [ce setBuffer:by offset:0 atIndex:0];
        [ce setBuffer:bs offset:0 atIndex:1];
        [ce setBuffer:bp offset:0 atIndex:2];
        [ce setBytes:&a length:sizeof a atIndex:3];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)n, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [ce endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted;
        if (ok) memcpy(y, by.contents, yb);
    }
    [by release]; [bs release]; [bp release];
    return ok;
    }
}
bool gpu_ink2_test_seg_vs_shipped(gpu_ink2 *h, const void *w, int n_in, int n_out, int E, const float *esc,
                                  const int *cnt, const float *x, float *y_route, float *y_shipped) {
    (void)h; (void)w; (void)n_in; (void)n_out; (void)E; (void)esc; (void)cnt; (void)x; (void)y_route; (void)y_shipped;
    return false;
}
long gpu_ink2_test_attn_pcores(gpu_ink2 *h) { (void)h; return -1; }
long gpu_ink2_test_dense_rb(gpu_ink2 *h, int on) { (void)h; (void)on; return -1; }
bool gpu_ink2_test_tiles(const gpu_ink2 *h, int type, bool scaled) { (void)h; (void)type; (void)scaled; return false; }
void gpu_ink2_test_refuse_alloc(int mode) { (void)mode; }
bool gpu_ink2_test_segt(gpu_ink2 *h, int type, const void *w, int n_in, int n_out, int E, const float *esc,
                        const int *cnt, const float *x, float *y_tile, float *y_ref, long *tile_cols) {
    (void)h; (void)type; (void)w; (void)n_in; (void)n_out; (void)E; (void)esc; (void)cnt; (void)x; (void)y_tile;
    (void)y_ref; (void)tile_cols;
    return false;
}
bool gpu_ink2_test_rms_rows(gpu_ink2 *h, const float *x, const float *wt, float *y, int n_rows, int H, float eps) {
    @autoreleasepool {
    if (!h || !h->p_rms || !x || !y || n_rows <= 0 || H <= 0) return false;
    const size_t xb = sizeof(float) * (size_t)n_rows * (size_t)H;
    id<MTLBuffer> bx = [h->dev newBufferWithBytes:x length:xb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw = wt ? [h->dev newBufferWithBytes:wt length:sizeof(float) * (size_t)H options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> by = [h->dev newBufferWithLength:xb options:MTLResourceStorageModeShared];
    bool ok = bx && by && (!wt || bw);
    if (ok) {
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        ink2_mtl_enc_rms(h, ce, bx, 0, bw, 0, by, 0, n_rows, H, eps, false);
        [ce endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted;
        if (ok) memcpy(y, by.contents, xb);
    }
    [bx release]; [bw release]; [by release];
    return ok;
    }
}
bool gpu_ink2_test_depth_attn(gpu_ink2 *h, const float *q, int nq, const float *states, int n_kv, int H, int T,
                              float scale, float *out, int ois, int ots) {
    @autoreleasepool {
    if (!h || !h->p_rms || !h->p_dattn || !q || !states || !out || nq <= 0 || n_kv <= 0 || n_kv > 257 || H <= 0 || T <= 0)
        return false;
    const size_t qb = sizeof(float) * (size_t)nq * (size_t)H;
    const size_t sb = sizeof(float) * (size_t)T * (size_t)n_kv * (size_t)H;
    const size_t ob = sizeof(float) * ((size_t)(nq - 1) * (size_t)ois + (size_t)(T - 1) * (size_t)ots + (size_t)H);
    id<MTLBuffer> bq = [h->dev newBufferWithBytes:q length:qb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bs = [h->dev newBufferWithBytes:states length:sb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bn = [h->dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [h->dev newBufferWithBytes:out length:ob options:MTLResourceStorageModeShared];
    bool ok = bq && bs && bn && bo;
    if (ok) {
        const ink2_dattn_kargs a = { nq, n_kv, H, T, H, ois, ots, 0, 0, scale };
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        ink2_mtl_enc_rms(h, ce, bs, 0, nil, 0, bn, 0, T * n_kv, H, 1e-6f, false);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [ce setComputePipelineState:h->p_dattn];
        [ce setBuffer:bq offset:0 atIndex:0];
        [ce setBuffer:bn offset:0 atIndex:1];
        [ce setBuffer:bo offset:0 atIndex:2];
        [ce setBytes:&a length:sizeof a atIndex:3];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)nq, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted;
        if (ok) memcpy(out, bo.contents, ob);
    }
    [bq release]; [bs release]; [bn release]; [bo release];
    return ok;
    }
}
bool gpu_ink2_test_depth_attn_ix(gpu_ink2 *h, const float *q, int nq, const float *states, int n_pool, const int *ix,
                                 int n_kv, int H, float scale, float *out) {
    @autoreleasepool {
    if (!h || !h->p_rms || !h->p_dattn_ix_t || !q || !states || !ix || !out ||
        nq <= 0 || n_pool <= 0 || n_kv <= 0 || n_kv > 257 || H <= 0)
        return false;
    for (int j = 0; j < n_kv; j++) if (ix[j] < 0 || ix[j] >= n_pool) return false;
    const size_t qb = sizeof(float) * (size_t)nq * (size_t)H;
    const size_t sb = sizeof(float) * (size_t)n_pool * (size_t)H;
    id<MTLBuffer> bq = [h->dev newBufferWithBytes:q length:qb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bs = [h->dev newBufferWithBytes:states length:sb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bn = [h->dev newBufferWithLength:sb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bi = [h->dev newBufferWithBytes:ix length:sizeof(int) * (size_t)n_kv options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [h->dev newBufferWithLength:qb options:MTLResourceStorageModeShared];
    bool ok = bq && bs && bn && bi && bo;
    if (ok) {
        const ink2_dattn_kargs a = { nq, n_kv, H, 1, H, H, H, 0, 0, scale };
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        ink2_mtl_enc_rms(h, ce, bs, 0, nil, 0, bn, 0, n_pool, H, 1e-6f, false);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [ce setComputePipelineState:h->p_dattn_ix_t];
        [ce setBuffer:bq offset:0 atIndex:0];
        [ce setBuffer:bn offset:0 atIndex:1];
        [ce setBuffer:bi offset:0 atIndex:2];
        [ce setBuffer:bo offset:0 atIndex:3];
        [ce setBytes:&a length:sizeof a atIndex:4];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted;
        if (ok) memcpy(out, bo.contents, qb);
    }
    [bq release]; [bs release]; [bn release]; [bi release]; [bo release];
    return ok;
    }
}
bool gpu_ink2_test_short_conv(gpu_ink2 *h, const float *cw, int C, int K, int T, const float *lin, float *out,
                              int p0, float *hist, float div) {
    @autoreleasepool {
    (void)div;
    if (!h || !h->p_sconv || !h->p_cstore || !cw || !lin || !out || C <= 0 || K < 2 || T <= 0) return false;
    const size_t cb_sz = sizeof(float) * (size_t)C * (size_t)K;
    const size_t lb_sz = sizeof(float) * (size_t)T * (size_t)C;
    const size_t hb_sz = sizeof(float) * (size_t)(K - 1) * (size_t)C;
    id<MTLBuffer> bc = [h->dev newBufferWithBytes:cw length:cb_sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> bl = [h->dev newBufferWithBytes:lin length:lb_sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [h->dev newBufferWithLength:lb_sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> bh = hist ? [h->dev newBufferWithBytes:hist length:hb_sz options:MTLResourceStorageModeShared] : nil;
    bool ok = bc && bl && bo && (!hist || bh);
    if (ok) {
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        ink2_mtl_enc_sconv(h, ce, bc, 0, bl, 0, bo, 0, bh, 0, C, K, T, p0);
        [ce endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted;
        if (ok) {
            memcpy(out, bo.contents, lb_sz);
            if (hist) memcpy(hist, bh.contents, hb_sz);
        }
    }
    [bc release]; [bl release]; [bo release]; [bh release];
    return ok;
    }
}
bool gpu_ink2_test_add_softcap(gpu_ink2 *h, const float *a, const float *b, float *sum, float *v, int n, float cap) {
    @autoreleasepool {
    if (!h || !h->p_add || !h->p_softcap || !a || !b || !sum || !v || n <= 0) return false;
    const size_t nb = sizeof(float) * (size_t)n;
    id<MTLBuffer> ba = [h->dev newBufferWithBytes:a length:nb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [h->dev newBufferWithBytes:b length:nb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bs = [h->dev newBufferWithLength:nb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bv = [h->dev newBufferWithBytes:v length:nb options:MTLResourceStorageModeShared];
    bool ok = ba && bb && bs && bv;
    if (ok) {
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        ink2_mtl_enc_add(h, ce, ba, 0, bb, 0, bs, 0, n);
        ink2_mtl_enc_softcap(h, ce, bv, 0, n, cap, false);
        [ce endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted;
        if (ok) { memcpy(sum, bs.contents, nb); memcpy(v, bv.contents, nb); }
    }
    [ba release]; [bb release]; [bs release]; [bv release];
    return ok;
    }
}

static size_t ink2_metal_ring_align(size_t bytes) {
    return (bytes + GPU_INK2_RING_ALIGN - 1) / GPU_INK2_RING_ALIGN * GPU_INK2_RING_ALIGN;
}

gpu_ink2_kv *gpu_ink2_kv_new(gpu_ink2 *h, int n_app, const int *rows, const int *C, int hist_rows, int kind,
                             const unsigned char *pack);

gpu_ink2_kv *gpu_ink2_kv_new_tiered(gpu_ink2 *h, int n_app, const int *rows, const int *C, int hist_rows, int kind,
                                    const unsigned char *pack, const int *dev_rows) {
    (void)dev_rows;
    return gpu_ink2_kv_new(h, n_app, rows, C, hist_rows, kind, pack);
}

gpu_ink2_kv *gpu_ink2_kv_new(gpu_ink2 *h, int n_app, const int *rows, const int *C, int hist_rows, int kind,
                             const unsigned char *pack) {
    @autoreleasepool {
    if (!gpu_ink2_attn_ok(h) || n_app <= 0 || !rows || !C || hist_rows < 0 || (kind != 0 && kind != 1))
        return NULL;
    gpu_ink2_kv *kv = calloc(1, sizeof(*kv) + (size_t)n_app * sizeof(kv->ring[0]));
    if (!kv) return NULL;
    kv->apps = n_app;
    kv->owner = h;
    kv->hist_rows = hist_rows;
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
        if (hist_rows > 0) {
            kv->bytes += 2 * sizeof(float) * (size_t)hist_rows * (size_t)C[a];
        }
    }
    kv->bytes += 2 * packed_bytes;
    bool ok = true;
    for (int side = 0; ok && side < 2; side++) {
        id<MTLBuffer> packed = packed_bytes ? [h->dev newBufferWithLength:packed_bytes
                                                   options:MTLResourceStorageModeShared] : nil;
        ok = !packed_bytes || packed != nil;
        if (packed) ink2_rset_add(h, packed);
        for (int a = 0; ok && a < n_app; a++) {
            ink2_metal_ring *r = &kv->ring[a];
            if (pack && pack[a]) {
                r->stores[side] = [packed retain];
            } else {
                r->stores[side] = [h->dev newBufferWithLength:(size_t)r->rows * r->rb options:MTLResourceStorageModeShared];
                if (r->stores[side]) ink2_rset_add(h, r->stores[side]);
            }
            ok = r->stores[side] != nil;
        }
        [packed release];
    }
    if (ok && hist_rows > 0) {
        for (int a = 0; ok && a < n_app; a++) {
            ink2_metal_ring *r = &kv->ring[a];
            const size_t hb = sizeof(float) * (size_t)hist_rows * (size_t)C[a];
            r->hk = [h->dev newBufferWithLength:hb options:MTLResourceStorageModeShared];
            r->hv = [h->dev newBufferWithLength:hb options:MTLResourceStorageModeShared];
            ok = r->hk != nil && r->hv != nil;
            if (ok) {
                memset(r->hk.contents, 0, hb);
                memset(r->hv.contents, 0, hb);
                ink2_rset_add(h, r->hk);
                ink2_rset_add(h, r->hv);
            }
        }
    }
    if (!ok) { gpu_ink2_kv_free(kv); return NULL; }
    return kv;
    }
}

bool gpu_ink2_block_ok(const gpu_ink2 *h) {
    return gpu_ink2_attn_ok(h) && h->p_sclip && h->p_kv_prep && h->p_cstore && h->p_bank_t && h->p_gate;
}

bool gpu_ink2_reserve_block(gpu_ink2 *h, int T, int H, int C, int R, int nhdr, int Q) {
    @autoreleasepool {
    if (!gpu_ink2_block_ok(h) || T <= 0 || H <= 0 || C <= 0 || R <= 0 || nhdr <= 0 || Q <= 0) return false;
    const size_t fb = sizeof(float), t = (size_t)T, xp = INK2_MTL_XPAD;
    pthread_mutex_lock(&h->lock);
    bool ok = metal_ink2_attn_buffer(h, &h->bxq, fb * (t + xp) * (size_t)H) &&
              metal_ink2_attn_buffer(h, &h->bxk, fb * (t + xp) * (size_t)H) &&
              metal_ink2_attn_buffer(h, &h->bxv, fb * (t + xp) * (size_t)H) &&
              metal_ink2_attn_buffer(h, &h->blin_k, fb * t * (size_t)C) &&
              metal_ink2_attn_buffer(h, &h->blin_v, fb * t * (size_t)C) &&
              metal_ink2_attn_buffer(h, &h->bdyn_k, fb * t * (size_t)R) &&
              metal_ink2_attn_buffer(h, &h->bdyn_v, fb * t * (size_t)R) &&
              metal_ink2_attn_buffer(h, &h->brs, fb * t * (size_t)nhdr) &&
              metal_ink2_attn_buffer(h, &h->bga, fb * t * (size_t)Q) &&
              metal_ink2_attn_buffer(h, &h->bout, fb * t * (size_t)H);
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

size_t gpu_ink2_block_bytes(gpu_ink2 *h) {
    if (!h) return 0;
    pthread_mutex_lock(&h->lock);
    const size_t b = h->bxq.length + h->bxk.length + h->bxv.length + h->blin_k.length + h->blin_v.length +
                     h->bdyn_k.length + h->bdyn_v.length + h->brs.length + h->bga.length + h->bout.length;
    pthread_mutex_unlock(&h->lock);
    return b;
}

bool gpu_ink2_attn_block(gpu_ink2 *h, gpu_ink2_kv *kv, int app, const gpu_ink2_block *b, int T, const int *pos,
                         const float *xq, const float *xk, const float *xv, float *out) {
    @autoreleasepool {
    if (!ink2_mtl_block_args_ok(h, kv, app, b, T) || !pos || !xq || !xk || !xv || !out) return false;
    for (int t = 0; t < T; t++) if (pos[t] != pos[0] + t || pos[t] < 0) return false;
    const int H = b->H, nh = b->nh, C = b->nkv * b->hd, Q = nh * b->hd, dr = b->dr, ext = b->ext, R = b->nkv * b->K;
    const size_t fb = sizeof(float), TH = fb * (size_t)T * (size_t)H;
    pthread_mutex_lock(&h->lock);
    if (h->bxq.length < TH || h->bxk.length < TH || h->bxv.length < TH || h->bout.length < TH ||
        h->blin_k.length < fb * (size_t)T * (size_t)C || h->blin_v.length < fb * (size_t)T * (size_t)C ||
        h->bdyn_k.length < fb * (size_t)T * (size_t)R || h->bdyn_v.length < fb * (size_t)T * (size_t)R ||
        h->brs.length < fb * (size_t)T * (size_t)(nh * dr) || h->bga.length < fb * (size_t)T * (size_t)Q ||
        h->aq.length < fb * (size_t)T * (size_t)Q || h->aatt.length < fb * (size_t)T * (size_t)Q ||
        h->attn_relative.length < fb * (size_t)T * (size_t)(nh * ext) ||
        h->attn_sink.length < fb * (size_t)T * (size_t)nh || h->apos.length < sizeof(int) * (size_t)T) {
        pthread_mutex_unlock(&h->lock);
        const int nk_max = !b->global && b->window < pos[0] + T ? b->window : pos[0] + T;
        if (!gpu_ink2_reserve_attn(h, T, Q, nh, ext, nk_max > 0 ? nk_max : 1) ||
            !gpu_ink2_reserve_block(h, T, H, C, R, nh * dr, Q))
            return false;
        pthread_mutex_lock(&h->lock);
    }
    memcpy(h->bxq.contents, xq, TH);
    id<MTLBuffer> dxk = h->bxq, dxv = h->bxq;
    if (xk != xq) { memcpy(h->bxk.contents, xk, TH); dxk = h->bxk; }
    if (xv != xq) {
        if (xv == xk) dxv = dxk;
        else { memcpy(h->bxv.contents, xv, TH); dxv = h->bxv; }
    }
    memcpy(h->apos.contents, pos, sizeof(int) * (size_t)T);
    const bool fast_mode = !h->test_mv_ref && H >= 1024 && metal_mvg_on() && metal_mv_state() != MV_OFF;
    id<MTLCommandBuffer> cb = [h->q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    bool ok = ce != nil && ink2_mtl_block_core(h, ce, kv, app, b, T, pos[0], h->bxq, 0, dxk, 0, dxv, 0, h->bout, 0, fast_mode);
    if (ce) [ce endEncoding];
    if (ok) {
        ink2_rset_commit(h);
        [cb commit];
        [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted && !metal_command_failed(cb);
        if (ok) memcpy(out, h->bout.contents, TH);
    }
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

size_t gpu_ink2_kv_bytes(const gpu_ink2_kv *kv) { return kv ? kv->bytes : 0; }
void gpu_ink2_kv_free(gpu_ink2_kv *kv) {
    @autoreleasepool {
    if (!kv) return;
    gpu_ink2 *h = kv->owner;
    for (int a = 0; a < kv->apps; a++) {
        for (int side = 0; side < 2; side++) {
            ink2_rset_remove(h, kv->ring[a].stores[side]);
            [kv->ring[a].stores[side] release];
        }
        ink2_rset_remove(h, kv->ring[a].hk);
        ink2_rset_remove(h, kv->ring[a].hv);
        [kv->ring[a].hk release];
        [kv->ring[a].hv release];
    }
    ink2_rset_remove(h, kv->post);
    [kv->post release];
    if (kv->dflash_tap) dflash_ink2_detach(kv);
    if (kv->verify_lin) {
        ink2_rset_remove(h, kv->verify_lin);
        [kv->verify_lin release];
    }
    free(kv->vlin_k_off);
    free(kv->vlin_v_off);
    free(kv->vlin_p0_off);
    free(kv->vlin_p1_off);
    free(kv);
    }
}

bool gpu_ink2_kv_verify_enable(gpu_ink2_kv *kv, int H) {
    @autoreleasepool {
    if (!kv || !kv->owner || H <= 0 || kv->apps <= 0) return false;
    if (kv->verify_lin) return true;
    enum { VLIN_MAX_W = 8 };
    const size_t n_app = (size_t)kv->apps;
    size_t *ko = calloc(n_app, sizeof(size_t));
    size_t *vo = calloc(n_app, sizeof(size_t));
    size_t *p0 = calloc(n_app, sizeof(size_t));
    size_t *p1 = calloc(n_app, sizeof(size_t));
    if (!ko || !vo || !p0 || !p1) {
        free(ko); free(vo); free(p0); free(p1);
        return false;
    }
    size_t cur = 0;
    for (int a = 0; a < kv->apps; a++) {
        const size_t cb = sizeof(float) * VLIN_MAX_W * (size_t)kv->ring[a].width;
        const size_t hb = sizeof(float) * VLIN_MAX_W * (size_t)H;
        ko[a] = cur; cur += cb;
        vo[a] = cur; cur += cb;
        p0[a] = cur; cur += hb;
        p1[a] = cur; cur += hb;
    }
    pthread_mutex_lock(&kv->owner->lock);
    id<MTLBuffer> buf = [kv->owner->dev newBufferWithLength:cur options:MTLResourceStorageModeShared];
    if (!buf) {
        pthread_mutex_unlock(&kv->owner->lock);
        free(ko); free(vo); free(p0); free(p1);
        return false;
    }
    ink2_rset_add(kv->owner, buf);
    kv->verify_lin  = buf;
    kv->vlin_k_off  = ko;
    kv->vlin_v_off  = vo;
    kv->vlin_p0_off = p0;
    kv->vlin_p1_off = p1;
    kv->vlin_pos    = -1;
    kv->vlin_n      = 0;
    pthread_mutex_unlock(&kv->owner->lock);
    return true;
    }
}

static size_t ink2_mtl_kv_post_off(const gpu_ink2_kv *kv, int app, int k);

bool gpu_ink2_kv_verify_commit(gpu_ink2_kv *kv, int pos, int n, int accepted, const void *journal_buf) {
    if (!kv || !journal_buf || !kv->verify_lin || !kv->post || kv->hist_rows <= 0 ||
        kv->post_rows != kv->hist_rows || pos < 0 || n < 2 || n > 8 ||
        accepted < 1 || accepted >= n)
        return false;
    pthread_mutex_lock(&kv->owner->lock);
    if (kv->vlin_pos != pos || kv->vlin_n != n) {
        pthread_mutex_unlock(&kv->owner->lock);
        return false;
    }
    for (int a = 0; a < kv->apps; a++) {
        if (n > kv->ring[a].rows) {
            pthread_mutex_unlock(&kv->owner->lock);
            return false;
        }
    }
    const unsigned char *src = (const unsigned char *)journal_buf;
    const unsigned char *vl  = (const unsigned char *)kv->verify_lin.contents;
    const int K1 = kv->hist_rows;
    const int u0 = accepted > K1 ? (accepted - K1) : 0;
    for (int a = 0; a < kv->apps; a++) {
        const ink2_metal_ring *r = &kv->ring[a];
        const int first = pos % r->rows;
        for (int side = 0; side < 2; side++) {
            unsigned char *base = (unsigned char *)r->stores[side].contents + r->off;
            for (int j = 0; j < n; j++) {
                if (j >= accepted) {
                    unsigned char *row = base + (size_t)((first + j) % r->rows) * r->rb;
                    memcpy(row, src, r->rb);
                }
                src += r->rb;
            }
        }
        const size_t hb = sizeof(float) * (size_t)K1 * (size_t)r->width;
        memcpy(r->hk.contents, src, hb); src += hb;
        memcpy(r->hv.contents, src, hb); src += hb;
        const float *lk = (const float *)(vl + kv->vlin_k_off[a]);
        const float *lv = (const float *)(vl + kv->vlin_v_off[a]);
        float *hk = (float *)r->hk.contents;
        float *hv = (float *)r->hv.contents;
        for (int u = u0; u < accepted; u++) {
            const size_t slot = (size_t)((pos + u) % K1) * (size_t)r->width;
            memcpy(hk + slot, lk + (size_t)u * (size_t)r->width, sizeof(float) * (size_t)r->width);
            memcpy(hv + slot, lv + (size_t)u * (size_t)r->width, sizeof(float) * (size_t)r->width);
        }
    }
    memcpy(kv->post.contents, src, kv->post_bytes);
    const int H = kv->post_H;
    for (int a = 0; a < kv->apps; a++) {
        const float *lp0 = (const float *)(vl + kv->vlin_p0_off[a]);
        const float *lp1 = (const float *)(vl + kv->vlin_p1_off[a]);
        float *hp0 = (float *)((unsigned char *)kv->post.contents + ink2_mtl_kv_post_off(kv, a, 0));
        float *hp1 = (float *)((unsigned char *)kv->post.contents + ink2_mtl_kv_post_off(kv, a, 1));
        for (int u = u0; u < accepted; u++) {
            const size_t slot = (size_t)((pos + u) % K1) * (size_t)H;
            memcpy(hp0 + slot, lp0 + (size_t)u * (size_t)H, sizeof(float) * (size_t)H);
            memcpy(hp1 + slot, lp1 + (size_t)u * (size_t)H, sizeof(float) * (size_t)H);
        }
    }
    kv->vlin_n = 0;
    pthread_mutex_unlock(&kv->owner->lock);
    return true;
}

static int ink2_journal_rows(const ink2_metal_ring *r, int n) {
    if (n == GPU_INK2_HISTORY_ONLY) return 0;
    return n == 0 || n > r->rows ? r->rows : n;
}
size_t gpu_ink2_kv_journal_bytes(const gpu_ink2_kv *kv, int n) {
    if (!kv || n < GPU_INK2_HISTORY_ONLY) return 0;
    size_t bytes = kv->post_bytes;
    for (int a = 0; a < kv->apps; a++) {
        bytes += 2 * (size_t)ink2_journal_rows(&kv->ring[a], n) * kv->ring[a].rb;
        if (kv->hist_rows > 0)
            bytes += 2 * sizeof(float) * (size_t)kv->hist_rows * (size_t)kv->ring[a].width;
    }
    return bytes;
}
bool gpu_ink2_kv_journal(gpu_ink2_kv *kv, int pos, int n, void *buf, bool restore) {
    if (!kv || !buf || pos < 0 || n < GPU_INK2_HISTORY_ONLY) return false;
    unsigned char *dst = buf;
    pthread_mutex_lock(&kv->owner->lock);
    for (int a = 0; a < kv->apps; a++) {
        const ink2_metal_ring *r = &kv->ring[a];
        const int first = n == 0 ? 0 : pos % r->rows;
        const int count = ink2_journal_rows(r, n);
        for (int side = 0; side < 2; side++) {
            unsigned char *base = (unsigned char *)r->stores[side].contents + r->off;
            for (int j = 0; j < count; j++) {
                unsigned char *row = base + (size_t)((first + j) % r->rows) * r->rb;
                if (restore) memcpy(row, dst, r->rb);
                else memcpy(dst, row, r->rb);
                dst += r->rb;
            }
        }
        if (kv->hist_rows > 0) {
            const size_t hb = sizeof(float) * (size_t)kv->hist_rows * (size_t)r->width;
            if (restore) {
                memcpy(r->hk.contents, dst, hb); dst += hb;
                memcpy(r->hv.contents, dst, hb); dst += hb;
            } else {
                memcpy(dst, r->hk.contents, hb); dst += hb;
                memcpy(dst, r->hv.contents, hb); dst += hb;
            }
        }
    }
    if (kv->post && kv->post_bytes > 0) {
        if (restore) memcpy(kv->post.contents, dst, kv->post_bytes);
        else memcpy(dst, kv->post.contents, kv->post_bytes);
        dst += kv->post_bytes;
    }
    pthread_mutex_unlock(&kv->owner->lock);
    return true;
}

bool gpu_ink2_kv_post_init(gpu_ink2_kv *kv, int H, int hist_rows) {
    @autoreleasepool {
    if (!kv || !kv->owner || H <= 0 || hist_rows <= 0) return false;
    if (kv->post) return kv->post_H == H && kv->post_rows == hist_rows;
    const size_t b = sizeof(float) * (size_t)kv->apps * 2 * (size_t)hist_rows * (size_t)H;
    id<MTLBuffer> p = [kv->owner->dev newBufferWithLength:b options:MTLResourceStorageModeShared];
    if (!p) return false;
    memset(p.contents, 0, b);
    ink2_rset_add(kv->owner, p);
    kv->post = p;
    kv->post_H = H;
    kv->post_rows = hist_rows;
    kv->post_bytes = b;
    kv->bytes += b;
    return true;
    }
}
bool gpu_ink2_kv_post_sync(gpu_ink2_kv *kv, float *host, int up) {
    if (!kv || !kv->post || !host) return false;
    pthread_mutex_lock(&kv->owner->lock);
    if (up) memcpy(kv->post.contents, host, kv->post_bytes);
    else memcpy(host, kv->post.contents, kv->post_bytes);
    pthread_mutex_unlock(&kv->owner->lock);
    return true;
}
size_t gpu_ink2_kv_post_bytes(const gpu_ink2_kv *kv) { return kv ? kv->post_bytes : 0; }

static size_t ink2_mtl_kv_post_off(const gpu_ink2_kv *kv, int app, int k) {
    return sizeof(float) * ((size_t)app * 2 + (size_t)k) * (size_t)kv->post_rows * (size_t)kv->post_H;
}

static int ink2_mtl_walk(const gpu_ink2_step_app *app, int n, int loop_start, int part, int *ix,
                         ink2_mtl_app_prog *ap, int fin[3], int *n_rows) {
    int cur[INK2_MTL_MAX_APP], prev[INK2_MTL_MAX_APP], nb = 0, n_prev = 0, pre_nb = 0, n_app_rows = 0, nix = 0;
    int hs = INK2_ST_H1, hns = INK2_ST_H0;
    if (n + 1 > INK2_MTL_MAX_APP) return -1;
    for (int a = 0; a < n; a++) {
        const gpu_ink2_step_app *A = &app[a];
        ink2_mtl_app_prog *Q = &ap[a];
        Q->append = -1; Q->msg_n = 0; Q->restart = 0;
        if (A->loop && A->block == loop_start) {
            if (A->pass == 0) { Q->restart = 1; pre_nb = nb; }
            else {
                n_prev = nb - pre_nb - 1;
                if (n_prev < 0) return -1;
                for (int j = 0; j < n_prev; j++) prev[j] = cur[pre_nb + 1 + j];
                Q->restart = 2;
                nb = pre_nb;
            }
        }
        if (A->loop && A->pass > 0) {
            Q->msg_off = nix; Q->msg_n = n_prev + 1;
            for (int j = 0; j < n_prev; j++) ix[nix++] = prev[j];
            ix[nix++] = part;
        }
        Q->x = hs; Q->y = hns;
        Q->attn_off = nix; Q->attn_n = A->block > 0 ? nb + 1 : 0;
        if (A->block > 0) { for (int j = 0; j < nb; j++) ix[nix++] = cur[j]; ix[nix++] = part; }
        Q->mlp_off = nix;
        for (int j = 0; j < nb; j++) ix[nix++] = cur[j];
        if (A->boundary) { Q->append = n_app_rows; ix[nix++] = n_app_rows; }
        ix[nix++] = part;
        Q->mlp_n = nix - Q->mlp_off;
        if (A->boundary) {
            if (nb >= INK2_MTL_MAX_APP) return -1;
            cur[nb++] = n_app_rows++;
        }
        Q->pre2_after = a + 2 == loop_start;
        const int tmp = hs; hs = hns; hns = tmp;
    }
    fin[0] = nix; fin[1] = nb + 1; fin[2] = hs;
    for (int j = 0; j < nb; j++) ix[nix++] = cur[j];
    ix[nix++] = part;
    *n_rows = n_app_rows;
    return nix;
}

static bool st_mtl_alloc(gpu_ink2 *h, struct ink2_mtl_step_prog *S, id<MTLBuffer> *dst, size_t bytes) {
    id<MTLBuffer> b = [h->dev newBufferWithLength:(bytes ? bytes : 16) options:MTLResourceStorageModeShared];
    if (!b) { *dst = nil; return false; }
    memset(b.contents, 0, b.length);
    ink2_rset_add(h, b);
    *dst = b;
    if (S->n_alloc < 16) S->alloc[S->n_alloc++] = bytes;
    return true;
}

int gpu_ink2_step_sizes(int n_app, int H, int V, size_t out[16]) {
    if (n_app <= 0 || H <= 0 || V <= 0 || !out) return 0;
    const size_t fb = sizeof(float), SR = (size_t)(1 + INK2_MTL_XPAD) * (size_t)H, n = (size_t)n_app, hh = (size_t)H;
    const size_t s[16] = {
        sizeof(int) * (n + 2) * (3 * (n + 2) + 1), fb * SR * INK2_ST_NRAW, fb * (n + 2) * hh, fb * 3 * SR,
        fb * 3 * hh, fb * 3 * hh, fb * 4 * hh, fb * hh, fb * hh, fb * hh, fb * hh, fb * hh, fb * hh, fb * hh,
        fb * SR, fb * (size_t)V
    };
    memcpy(out, s, sizeof s);
    return 16;
}

bool gpu_ink2_step_set(gpu_ink2 *h, const gpu_ink2_step_plan *P) {
    @autoreleasepool {
    if (!h || !P || !P->app || P->n_app <= 0 || P->H <= 0 || P->V <= 0 || P->conv_k < 2 ||
        !h->p_dattn_ix_t || !h->p_rms || !h->p_sconv || !h->p_cstore || !h->p_add || !h->p_copy || !h->p_softcap ||
        !gpu_ink2_block_ok(h) || !gpu_ink2_route_ok(h) || !gpu_ink2_experts_ok(h) || !gpu_ink2_msg_ok(h))
        return false;
    pthread_mutex_lock(&h->lock);
    if (h->step) {
        const bool same = h->step->P.n_app == P->n_app && h->step->P.H == P->H && h->step->P.V == P->V;
        pthread_mutex_unlock(&h->lock);
        return same;
    }
    const int n = P->n_app, H = P->H;
    struct ink2_mtl_step_prog *S = calloc(1, sizeof *S);
    int *ix = malloc(sizeof(int) * (size_t)(n + 2) * (size_t)(3 * (n + 2) + 1));
    int nix = 0;
    bool ok = S && ix;
    if (ok) {
        S->P = *P;
        S->app = malloc(sizeof *S->app * (size_t)n);
        S->ap = calloc((size_t)n, sizeof *S->ap);
        ok = S->app && S->ap;
    }
    if (ok) {
        memcpy(S->app, P->app, sizeof *S->app * (size_t)n);
        S->P.app = S->app;
        int fin[3], n_rows = 0;
        nix = ink2_mtl_walk(S->app, n, P->loop_start, n + 1, ix, S->ap, fin, &n_rows);
        ok = nix >= 0;
        if (ok) { S->final_off = fin[0]; S->final_n = fin[1]; S->final_x = fin[2]; S->n_norm = n + 2; }
    }
    if (!ok) {
        free(ix);
        if (S) { free(S->app); free(S->ap); free(S); }
        pthread_mutex_unlock(&h->lock);
        return false;
    }
    const size_t fb = sizeof(float);
    S->SR = (size_t)(1 + INK2_MTL_XPAD) * (size_t)H;
    ok = st_mtl_alloc(h, S, &S->ix, sizeof(int) * (size_t)nix);
    if (ok) memcpy(S->ix.contents, ix, sizeof(int) * (size_t)nix);
    ok = ok && st_mtl_alloc(h, S, &S->raw, fb * S->SR * INK2_ST_NRAW) &&
         st_mtl_alloc(h, S, &S->normed, fb * (size_t)S->n_norm * (size_t)H) &&
         st_mtl_alloc(h, S, &S->qkv, fb * 3 * S->SR) &&
         st_mtl_alloc(h, S, &S->rd, fb * 3 * (size_t)H) &&
         st_mtl_alloc(h, S, &S->gt, fb * 3 * (size_t)H) &&
         st_mtl_alloc(h, S, &S->msgs, fb * 4 * (size_t)H);
    id<MTLBuffer> *one[] = { &S->att, &S->res, &S->mi, &S->g2, &S->mo, &S->g3, &S->fin };
    for (size_t k = 0; ok && k < sizeof one / sizeof *one; k++)
        ok = st_mtl_alloc(h, S, one[k], fb * (size_t)H);
    ok = ok && st_mtl_alloc(h, S, &S->hn, fb * S->SR) &&
         st_mtl_alloc(h, S, &S->logits, fb * (size_t)P->V);

    int maxC = 0, maxR = 0, maxQ = 0, maxnh = 0, maxdr = 0, maxext = 0;
    for (int a = 0; a < n; a++) {
        const gpu_ink2_block *b = &S->app[a].blk;
        const int C = b->nkv * b->hd, R = b->nkv * b->K, Q = b->nh * b->hd;
        if (C > maxC) maxC = C;
        if (R > maxR) maxR = R;
        if (Q > maxQ) maxQ = Q;
        if (b->nh > maxnh) maxnh = b->nh;
        if (b->nh * b->dr > maxdr) maxdr = b->nh * b->dr;
        if (b->ext > maxext) maxext = b->ext;
    }
    ok = ok &&
         metal_ink2_attn_buffer(h, &h->blin_k, fb * (size_t)maxC) &&
         metal_ink2_attn_buffer(h, &h->blin_v, fb * (size_t)maxC) &&
         metal_ink2_attn_buffer(h, &h->bdyn_k, fb * (size_t)maxR) &&
         metal_ink2_attn_buffer(h, &h->bdyn_v, fb * (size_t)maxR) &&
         metal_ink2_attn_buffer(h, &h->brs, fb * (size_t)maxdr) &&
         metal_ink2_attn_buffer(h, &h->bga, fb * (size_t)maxQ) &&
         metal_ink2_attn_buffer(h, &h->aq, fb * (size_t)maxQ) &&
         metal_ink2_attn_buffer(h, &h->aatt, fb * (1 + INK2_MTL_XPAD) * (size_t)maxQ) &&
         metal_ink2_attn_buffer(h, &h->attn_relative, fb * (size_t)maxnh * (size_t)maxext) &&
         metal_ink2_attn_buffer(h, &h->attn_sink, fb * (size_t)maxnh) &&
         metal_ink2_attn_buffer(h, &h->apos, sizeof(int)) &&
         metal_ink2_attn_buffer(h, &h->gqa_ml, fb * 2 * (size_t)maxnh * 8) &&
         metal_ink2_attn_buffer(h, &h->gqa_o, fb * (size_t)maxnh * 8 * 128);
    if (ok && P->rank > 0) {
        const size_t mrows = 3;
        ok = metal_ink2_attn_buffer(h, &h->mgh, fb * mrows * 2 * (size_t)H) &&
             metal_ink2_attn_buffer(h, &h->md, fb * mrows * (size_t)P->rank) &&
             metal_ink2_attn_buffer(h, &h->mfa, fb * mrows * (size_t)H) &&
             metal_ink2_attn_buffer(h, &h->mga, fb * mrows * (size_t)H);
    }
    if (ok) {
        const size_t nslots = (size_t)P->K, te = (size_t)P->E;
        ok = metal_ink2_attn_buffer(h, &h->eact, fb * nslots * 2 * (size_t)P->F) &&
             metal_ink2_attn_buffer(h, &h->eswiglu, fb * nslots * (size_t)P->F) &&
             metal_ink2_attn_buffer(h, &h->edn, fb * nslots * (size_t)H) &&
             metal_ink2_attn_buffer(h, &h->rsc, fb * te) &&
             metal_ink2_attn_buffer(h, &h->rwt, fb * te) &&
             metal_ink2_attn_buffer(h, &h->rch, te) &&
             metal_ink2_attn_buffer(h, &h->slot_ex, sizeof(int) * nslots) &&
             metal_ink2_attn_buffer(h, &h->slot_wt, fb * nslots) &&
             metal_ink2_attn_buffer(h, &h->cap_buf, fb * 4);
    }
    free(ix);
    if (ok && !h->step_t1_tried) {
        h->step_t1_tried = true;
        h->p_step_read_t1 = mk_pipeline(h->dev, h->lib, @"k_ink2_step_read_t1");
        h->p_sconv_t1     = mk_pipeline(h->dev, h->lib, @"k_ink2_sconv_store_add_t1");
    }
    if (ok) h->step = S;
    else { h->step = S; ink2_mtl_step_free(h); }
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

bool gpu_ink2_step_ready(const gpu_ink2 *h) { return h && h->step != NULL; }

static void ink2_mtl_step_read(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                               const struct ink2_mtl_step_prog *S,
                               id<MTLBuffer> qbuf, size_t qoff, int nq,
                               id<MTLBuffer> pbuf, size_t poff,
                               int ix_off, int nkv,
                               id<MTLBuffer> obuf, size_t ooff, bool fast_mode) {
    const int H = S->P.H;
    const size_t fb = sizeof(float);
    if (h->p_step_read_t1) {
        const struct { int nq, n_kv, H, part_idx, ix_off, fast; float scale; } ra = {
            nq, nkv, H, S->n_norm - 1, ix_off, fast_mode ? 1 : 0, S->P.read_scale
        };
        [ce setComputePipelineState:h->p_step_read_t1];
        [ce setBuffer:qbuf offset:qoff atIndex:0];
        [ce setBuffer:pbuf offset:poff atIndex:1];
        [ce setBuffer:S->normed offset:0 atIndex:2];
        [ce setBuffer:S->ix offset:0 atIndex:3];
        [ce setBuffer:obuf offset:ooff atIndex:4];
        [ce setBytes:&ra length:sizeof ra atIndex:5];
        [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)nq, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return;
    }
    ink2_mtl_enc_rms(h, ce, pbuf, poff, nil, 0, S->normed, fb * (size_t)(S->n_norm - 1) * (size_t)H, 1, H, 1e-6f, fast_mode);
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    const ink2_dattn_kargs da = { nq, nkv, H, 1, H, H, H, ix_off, fast_mode ? 1 : 0, S->P.read_scale };
    [ce setComputePipelineState:h->p_dattn_ix_t];
    [ce setBuffer:qbuf offset:qoff atIndex:0];
    [ce setBuffer:S->normed offset:0 atIndex:1];
    [ce setBuffer:S->ix offset:0 atIndex:2];
    [ce setBuffer:obuf offset:ooff atIndex:3];
    [ce setBytes:&da length:sizeof da atIndex:4];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)nq, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

bool gpu_ink2_step(gpu_ink2 *h, gpu_ink2_kv *kv, int p0, const float *emb_row, float *logits) {
    @autoreleasepool {
    if (!h || !h->step || !kv || kv->owner != h || !kv->post || p0 < 0 || !emb_row || !logits) return false;
    const struct ink2_mtl_step_prog *S = h->step;
    const gpu_ink2_step_plan *P = &S->P;
    const int H = P->H, n = P->n_app;
    if (kv->apps != n || kv->post_H != H || kv->post_rows != P->conv_k - 1) return false;
    const size_t fb = sizeof(float);

    pthread_mutex_lock(&h->lock);
    const size_t max_alg_need = ({
        size_t m = 0;
        for (int a = 0; a < n; a++) {
            const size_t one = fb * (size_t)S->app[a].blk.nh * (size_t)kv->ring[a].rows;
            if (one > m) m = one;
        }
        m;
    });
    const bool fast_mode = ink2_mtl_fast_wanted(h, P->E);
    if ((!fast_mode || h->test_attn_ref) && h->attn_scores.length < max_alg_need) {
        if (!metal_ink2_attn_buffer(h, &h->attn_scores, max_alg_need)) {
            pthread_mutex_unlock(&h->lock);
            return false;
        }
    }

    memcpy((char *)S->raw.contents + fb * S->SR * INK2_ST_H0, emb_row, fb * (size_t)H);
    memcpy(h->apos.contents, &p0, sizeof(int));
    h->n_step_xfer += 2;

    id<MTLCommandBuffer> cb = [h->q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    bool ok = ce != nil;

#define ST_RAW_OFF(s_) (fb * S->SR * (size_t)(s_))
#define ST_TB(i_)      (h->t[(i_)].rows)
#define ST_TO(i_)      (h->t[(i_)].off)

    if (ok) {
        ink2_mtl_enc_rms(h, ce, S->raw, ST_RAW_OFF(INK2_ST_H0), ST_TB(P->i_embed_norm), ST_TO(P->i_embed_norm),
                         S->raw, ST_RAW_OFF(INK2_ST_H1), 1, H, P->eps, fast_mode);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        ink2_mtl_enc_copy(h, ce, S->raw, ST_RAW_OFF(INK2_ST_PRE2), S->raw, ST_RAW_OFF(INK2_ST_H1), H);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    for (int a = 0; ok && a < n; a++) {
        const gpu_ink2_step_app *A = &S->app[a];
        const ink2_mtl_app_prog *Q = &S->ap[a];
        if (Q->restart == 1) {
            ink2_mtl_enc_copy(h, ce, S->raw, ST_RAW_OFF(INK2_ST_PRE), S->raw, ST_RAW_OFF(Q->x), H);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else if (Q->restart == 2) {
            ink2_mtl_enc_copy(h, ce, S->raw, ST_RAW_OFF(INK2_ST_LAST), S->raw, ST_RAW_OFF(Q->x), H);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            ink2_mtl_enc_copy(h, ce, S->raw, ST_RAW_OFF(Q->x), S->raw, ST_RAW_OFF(INK2_ST_PRE), H);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        const bool msg = A->loop && A->pass > 0;
        if (msg) {
            const size_t mq_off = ST_TO(P->i_msg_q) + fb * (size_t)(A->block - P->loop_start) * 4 * (size_t)H;
            ink2_mtl_step_read(h, ce, S, ST_TB(P->i_msg_q), mq_off, 4, S->raw, ST_RAW_OFF(INK2_ST_LAST),
                               Q->msg_off, Q->msg_n, S->msgs, 0, fast_mode);
        }
        const size_t x_off = ST_RAW_OFF(Q->x), y_off = ST_RAW_OFF(Q->y);
        if (kv->dflash_tap) dflash_enc_ink2_capture(kv, ce, S->raw, x_off, H, a, p0, 1);
        if (A->block > 0) {
            ink2_mtl_step_read(h, ce, S, ST_TB(A->i_read_q), ST_TO(A->i_read_q), A->n_read, S->raw, x_off,
                               Q->attn_off, Q->attn_n, S->rd, 0, fast_mode);
        } else {
            for (int r = 0; r < A->n_read; r++)
                ink2_mtl_enc_copy(h, ce, S->rd, fb * (size_t)r * (size_t)H, S->raw, x_off, H);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        if (msg) {
            if (A->n_read < 3) {
                for (int r = A->n_read; r < 3; r++)
                    ink2_mtl_enc_copy(h, ce, S->rd, fb * (size_t)r * (size_t)H, S->rd, 0, H);
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            ok = ink2_mtl_msg_core(h, ce, 3, 1, H, P->rank, P->eps, A->gate, S->rd, 0, S->msgs, 0, S->gt, 0, fast_mode);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            for (int r = 0; ok && r < 3; r++) {
                const int ni = A->i_norm[A->global ? r : 0];
                ink2_mtl_enc_rms(h, ce, S->gt, fb * (size_t)r * (size_t)H, ST_TB(ni), ST_TO(ni),
                                 S->qkv, fb * S->SR * (size_t)r, 1, H, P->eps, fast_mode);
            }
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            for (int r = 0; r < (A->global ? 3 : 1); r++) {
                const int ni = A->i_norm[r];
                ink2_mtl_enc_rms(h, ce, S->rd, fb * (size_t)r * (size_t)H, ST_TB(ni), ST_TO(ni),
                                 S->qkv, fb * S->SR * (size_t)r, 1, H, P->eps, fast_mode);
            }
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        const bool three = A->global || msg;
        ok = ok && ink2_mtl_block_core(h, ce, kv, a, &A->blk, 1, p0,
                                       S->qkv, 0, S->qkv, three ? fb * S->SR : 0, S->qkv, three ? fb * 2 * S->SR : 0,
                                       S->att, 0, fast_mode);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (ok) {
            if (h->p_sconv_t1 && P->conv_k > 1) {
                if (Q->append >= 0) {
                    ink2_mtl_enc_sconv_t1(h, ce, ST_TB(A->i_conv[0]), ST_TO(A->i_conv[0]), S->att, 0,
                                          kv->post, ink2_mtl_kv_post_off(kv, a, 0), nil, 0, S->res, 0,
                                          H, P->conv_k, p0);
                    ink2_mtl_enc_rms(h, ce, S->raw, x_off, nil, 0, S->normed, fb * (size_t)Q->append * (size_t)H,
                                     1, H, 1e-6f, fast_mode);
                    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    ink2_mtl_enc_sconv_t1(h, ce, ST_TB(A->i_conv[0]), ST_TO(A->i_conv[0]), S->att, 0,
                                          kv->post, ink2_mtl_kv_post_off(kv, a, 0), S->raw, x_off, S->res, 0,
                                          H, P->conv_k, p0);
                    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            } else {
                ink2_mtl_enc_sconv(h, ce, ST_TB(A->i_conv[0]), ST_TO(A->i_conv[0]), S->att, 0, S->res, 0,
                                   kv->post, ink2_mtl_kv_post_off(kv, a, 0), H, P->conv_k, 1, p0);
                if (Q->append >= 0) {
                    ink2_mtl_enc_rms(h, ce, S->raw, x_off, nil, 0, S->normed, fb * (size_t)Q->append * (size_t)H,
                                     1, H, 1e-6f, fast_mode);
                    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    ink2_mtl_enc_add(h, ce, S->raw, x_off, S->res, 0, S->res, 0, H);
                    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
            ink2_mtl_step_read(h, ce, S, ST_TB(A->i_mlp_q), ST_TO(A->i_mlp_q), 1, S->res, 0,
                               Q->mlp_off, Q->mlp_n, S->mi, 0, fast_mode);
        }

        id<MTLBuffer> mi_buf = S->mi;
        if (ok && msg) {
            ok = ink2_mtl_msg_core(h, ce, 1, 1, H, P->rank, P->eps, &A->gate[3],
                                   S->mi, 0, S->msgs, fb * 3 * (size_t)H, S->gt, 0, fast_mode);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            mi_buf = S->gt;
        }
        if (ok) {
            ink2_mtl_enc_rms(h, ce, mi_buf, 0, ST_TB(A->i_post_norm), ST_TO(A->i_post_norm), S->g2, 0, 1, H, P->eps, fast_mode);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            ok = ink2_mtl_route_experts_core(h, ce, A->ir, P->route_scale, P->K,
                                             A->i13, A->i2, A->t13, A->t2, A->rb13, A->rb2,
                                             H, P->F, P->E, 1, S->g2, 0, ST_TB(A->i_br), ST_TO(A->i_br),
                                             A->f13 ? h->t[A->i13].scale : nil, 0,
                                             A->f2  ? h->t[A->i2].scale  : nil, 0,
                                             P->gate_cap, P->up_cap, false, S->mo, 0, fast_mode);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        if (ok) {
            if (h->p_sconv_t1 && P->conv_k > 1) {
                ink2_mtl_enc_sconv_t1(h, ce, ST_TB(A->i_conv[1]), ST_TO(A->i_conv[1]), S->mo, 0,
                                      kv->post, ink2_mtl_kv_post_off(kv, a, 1), S->res, 0, S->raw, y_off,
                                      H, P->conv_k, p0);
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                ink2_mtl_enc_sconv(h, ce, ST_TB(A->i_conv[1]), ST_TO(A->i_conv[1]), S->mo, 0, S->g3, 0,
                                   kv->post, ink2_mtl_kv_post_off(kv, a, 1), H, P->conv_k, 1, p0);
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                ink2_mtl_enc_add(h, ce, S->res, 0, S->g3, 0, S->raw, y_off, H);
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            if (Q->pre2_after) {
                ink2_mtl_enc_copy(h, ce, S->raw, ST_RAW_OFF(INK2_ST_PRE2), S->raw, y_off, H);
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
    }

    if (ok) {
        ink2_mtl_step_read(h, ce, S, ST_TB(P->i_final_q), ST_TO(P->i_final_q), 1, S->raw, ST_RAW_OFF(S->final_x),
                           S->final_off, S->final_n, S->fin, 0, fast_mode);
        ink2_mtl_enc_rms(h, ce, S->fin, 0, ST_TB(P->i_norm), ST_TO(P->i_norm), S->hn, 0, 1, H, P->eps, fast_mode);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (kv->dflash_tap) dflash_enc_ink2_capture(kv, ce, S->hn, 0, H, n, p0, 1);
        ok = ink2_mtl_lin(h, ce, P->i_head, P->t_head, H, P->V, 1, S->hn, 0, H, S->logits, 0, P->V, 1.0f, fast_mode, -1);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        ink2_mtl_enc_softcap(h, ce, S->logits, 0, P->V, P->final_cap, fast_mode);
    }

#undef ST_RAW_OFF
#undef ST_TB
#undef ST_TO

    if (ce) [ce endEncoding];
    if (ok) {
        ink2_rset_commit(h);
        [cb commit];
        [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted && !metal_command_failed(cb);
        if (ok) {
            memcpy(logits, S->logits.contents, fb * (size_t)P->V);
            h->n_step_xfer++;
            h->n_steps++;
        }
    }
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

static int ink2_mtl_prompt_head_cols(int Tp) {
    const char *v = getenv("RUNNER_INKLING2_CUDA_TEST_PROMPT_HEAD_COLS");
    int c = v && *v ? atoi(v) : 16;
    if (c < 1) c = 1;
    return c < Tp ? c : Tp;
}

static bool ink2_mtl_prompt_layout_of(const gpu_ink2 *h, const gpu_ink2_step_app *app, int n, int loop_start, int H, int V,
                                      int Tp, int *ix, ink2_mtl_app_prog *ap, int fin[3], ink2_mtl_prompt_layout *L) {
    int n_rows = 0;
    if (n <= 0 || H <= 0 || V <= 0 || Tp <= 0 || ink2_mtl_walk(app, n, loop_start, n + 1, ix, ap, fin, &n_rows) < 0)
        return false;
    const int nix = ink2_mtl_walk(app, n, loop_start, n_rows, ix, ap, fin, &n_rows);
    if (nix < 0) return false;
    int ml = fin[1];
    for (int a = 0; a < n; a++) {
        if (ap[a].attn_n > ml) ml = ap[a].attn_n;
        if (ap[a].mlp_n > ml) ml = ap[a].mlp_n;
        if (ap[a].msg_n > ml) ml = ap[a].msg_n;
    }
    const size_t tp = (size_t)Tp, hh = (size_t)H, xp = INK2_MTL_XPAD, nix_f = ((size_t)nix + 3) & ~(size_t)3;
    L->nix = nix; L->n_rows = n_rows; L->max_list = ml; L->head_cols = ink2_mtl_prompt_head_cols(Tp);
    L->raw = (size_t)INK2_MTL_PROMPT_RAW * tp * hh;
    L->normed = ((size_t)n_rows + 1) * tp * hh + nix_f;
    const size_t act_app = (5 * tp + xp) * hh, act_head = (2 * tp + xp) * hh + (size_t)L->head_cols * (size_t)V;
    L->act = act_app > act_head ? act_app : act_head;
    L->rdp = tp * hh;
    L->act_own = !h || h->attn_relative.length < sizeof(float) * L->act;
    L->rdp_own = !h || h->ex.length < sizeof(float) * L->rdp;
    return true;
}

bool gpu_ink2_prompt_ok(const gpu_ink2 *h) {
    return h && h->p_dattn_ix_t && h->p_rms && h->p_sconv && h->p_cstore && h->p_add && h->p_copy && h->p_softcap &&
           gpu_ink2_block_ok(h) && gpu_ink2_route_ok(h) && gpu_ink2_msg_ok(h) && gpu_ink2_experts_ok(h);
}

int gpu_ink2_prompt_sizes(const gpu_ink2 *h, const gpu_ink2_step_app *app, int n_app, int loop_start, int H, int V,
                          int Tp, size_t out[4]) {
    if (!app || !out || n_app <= 0 || n_app + 1 > INK2_MTL_MAX_APP) return 0;
    int *ix = malloc(sizeof(int) * (size_t)(n_app + 2) * (size_t)(3 * (n_app + 2) + 1)), fin[3];
    ink2_mtl_app_prog *ap = calloc((size_t)n_app, sizeof *ap);
    ink2_mtl_prompt_layout L;
    const bool ok = ix && ap && ink2_mtl_prompt_layout_of(h, app, n_app, loop_start, H, V, Tp, ix, ap, fin, &L);
    free(ix); free(ap);
    if (!ok) return 0;
    const size_t fb = sizeof(float);
    int k = 0;
    out[k++] = fb * L.raw;
    out[k++] = fb * L.normed;
    if (L.act_own) out[k++] = fb * L.act;
    if (L.rdp_own) out[k++] = fb * L.rdp;
    return k;
}

static bool pr_mtl_alloc(gpu_ink2 *h, struct ink2_mtl_prompt_prog *S, id<MTLBuffer> *dst, size_t bytes) {
    id<MTLBuffer> b = [h->dev newBufferWithLength:(bytes ? bytes : 16) options:MTLResourceStorageModeShared];
    if (!b) { *dst = nil; return false; }
    memset(b.contents, 0, b.length);
    ink2_rset_add(h, b);
    *dst = b;
    if (S->n_alloc < 4) S->alloc[S->n_alloc++] = bytes;
    return true;
}

bool gpu_ink2_prompt_set(gpu_ink2 *h, const gpu_ink2_step_plan *P, int Tp) {
    @autoreleasepool {
    if (!h || !P || !P->app || P->n_app <= 0 || P->H <= 0 || P->V <= 0 || P->conv_k < 2 || Tp < 2 || !gpu_ink2_prompt_ok(h))
        return false;
    pthread_mutex_lock(&h->lock);
    if (h->prompt) {
        const bool same = h->prompt->P.n_app == P->n_app && h->prompt->P.H == P->H && h->prompt->P.V == P->V &&
                          h->prompt->Tp == Tp;
        pthread_mutex_unlock(&h->lock);
        return same;
    }
    const int n = P->n_app, H = P->H;
    const size_t fb = sizeof(float), tp = (size_t)Tp, hh = (size_t)H, xp = INK2_MTL_XPAD;
    struct ink2_mtl_prompt_prog *S = calloc(1, sizeof *S);
    bool ok = S != NULL;
    if (ok) {
        S->P = *P;
        S->Tp = Tp;
        S->app = malloc(sizeof *S->app * (size_t)n);
        S->ap = calloc((size_t)n, sizeof *S->ap);
        S->hix = malloc(sizeof(int) * (size_t)(n + 2) * (size_t)(3 * (n + 2) + 1));
        ok = S->app && S->ap && S->hix;
    }
    if (ok) {
        memcpy(S->app, P->app, sizeof *S->app * (size_t)n);
        S->P.app = S->app;
        ok = ink2_mtl_prompt_layout_of(h, S->app, n, P->loop_start, H, P->V, Tp, S->hix, S->ap, S->fin, &S->L);
    }
    ok = ok && h->bxq.length >= fb * (tp + xp) * hh && h->bxk.length >= fb * (tp + xp) * hh &&
         h->bxv.length >= fb * (tp + xp) * hh && h->bout.length >= fb * tp * hh &&
         h->mx.length >= fb * 3 * tp * hh && h->mm.length >= fb * 3 * tp * hh &&
         h->mout.length >= fb * 3 * tp * hh && h->apos.length >= sizeof(int) * tp;
    ok = ok && pr_mtl_alloc(h, S, &S->raw, fb * S->L.raw) && pr_mtl_alloc(h, S, &S->normed, fb * S->L.normed);
    if (ok && S->L.nix > 0) {
        S->dix_off = fb * ((size_t)S->L.n_rows + 1) * tp * hh;
        memcpy((char *)S->normed.contents + S->dix_off, S->hix, sizeof(int) * (size_t)S->L.nix);
    }
    ok = ok && (S->L.act_own ? pr_mtl_alloc(h, S, &S->act_buf, fb * S->L.act) : (S->act_buf = h->attn_relative) != nil);
    ok = ok && (S->L.rdp_own ? pr_mtl_alloc(h, S, &S->rdp_buf, fb * S->L.rdp) : (S->rdp_buf = h->ex) != nil);
    if (S) {
        const char *pv = getenv("RUNNER_INKLING2_CUDA_TEST_PROMPT_POISON");
        S->poison = pv && !strcmp(pv, "1");
    }
    if (ok) h->prompt = S;
    else if (S) { h->prompt = S; ink2_mtl_prompt_free(h); }
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

static void ink2_mtl_prompt_read(gpu_ink2 *h, id<MTLComputeCommandEncoder> ce,
                                 const struct ink2_mtl_prompt_prog *S, int T,
                                 id<MTLBuffer> qbuf, size_t qoff, int nq,
                                 id<MTLBuffer> pbuf, size_t poff,
                                 int ix_off, int nkv,
                                 id<MTLBuffer> obuf, size_t ooff, int ois,
                                 bool norm_partial, bool fast_mode) {
    const int H = S->P.H, slab = S->Tp * H;
    const size_t fb = sizeof(float);
    if (norm_partial) {
        ink2_mtl_enc_rms(h, ce, pbuf, poff, nil, 0, S->normed, fb * (size_t)slab * (size_t)S->L.n_rows, T, H, 1e-6f, fast_mode);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    const ink2_dattn_kargs da = { nq, nkv, H, T, slab, ois, H, ix_off, fast_mode ? 1 : 0, S->P.read_scale };
    [ce setComputePipelineState:h->p_dattn_ix_t];
    [ce setBuffer:qbuf offset:qoff atIndex:0];
    [ce setBuffer:S->normed offset:0 atIndex:1];
    [ce setBuffer:S->normed offset:S->dix_off atIndex:2];
    [ce setBuffer:obuf offset:ooff atIndex:3];
    [ce setBytes:&da length:sizeof da atIndex:4];
    [ce dispatchThreadgroups:MTLSizeMake((NSUInteger)nq, (NSUInteger)T, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

bool gpu_ink2_prompt(gpu_ink2 *h, gpu_ink2_kv *kv, int p0, int T, const float *emb_rows, float *logits, int last_only) {
    @autoreleasepool {
    if (!h || !h->prompt || !kv || kv->owner != h || !kv->post || p0 < 0 || T < 2 || !emb_rows) return false;
    struct ink2_mtl_prompt_prog *S = h->prompt;
    const gpu_ink2_step_plan *P = &S->P;
    const int H = P->H, n = P->n_app;
    if (T > S->Tp || kv->apps != n || kv->post_H != H || kv->post_rows != P->conv_k - 1) return false;
    const size_t fb = sizeof(float), TH = (size_t)T * (size_t)H, slab = (size_t)S->Tp * (size_t)H, xp = INK2_MTL_XPAD;

    pthread_mutex_lock(&h->lock);
    int *pos = (int *)h->apos.contents;
    for (int t = 0; t < T; t++) pos[t] = p0 + t;

#define PR_RAW_OFF(s_) (fb * slab * (size_t)((s_) == INK2_ST_LAST ? INK2_ST_PRE2 : (s_)))
#define PR_TB(i_)      (h->t[(i_)].rows)
#define PR_TO(i_)      (h->t[(i_)].off)

    memcpy((char *)S->raw.contents + PR_RAW_OFF(INK2_ST_H0), emb_rows, fb * TH);
    const bool fast_mode = ink2_mtl_fast_wanted(h, P->E);

    const size_t res_off = 0, mi_off = fb * slab, mo_off = fb * 2 * slab, g3_off = fb * 3 * slab, g2_off = fb * 4 * slab;
    id<MTLBuffer> qkv_buf[3] = { h->bxq, h->bxk, h->bxv };

    id<MTLCommandBuffer> cb = [h->q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    bool ok = ce != nil;

    if (ok) {
        ink2_mtl_enc_rms(h, ce, S->raw, PR_RAW_OFF(INK2_ST_H0), PR_TB(P->i_embed_norm), PR_TO(P->i_embed_norm),
                         S->raw, PR_RAW_OFF(INK2_ST_H1), T, H, P->eps, fast_mode);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    const bool rec_vlin = (kv->verify_lin != nil && T > 1 && T <= 8 && logits != NULL && !last_only);
    kv->vlin_recording = rec_vlin;
    if (!rec_vlin) kv->vlin_n = 0;

    for (int a = 0; ok && a < n; a++) {
        const gpu_ink2_step_app *A = &S->app[a];
        const ink2_mtl_app_prog *Q = &S->ap[a];
        if (Q->restart == 1) {
            ink2_mtl_enc_copy(h, ce, S->raw, PR_RAW_OFF(INK2_ST_PRE), S->raw, PR_RAW_OFF(Q->x), (int)TH);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else if (Q->restart == 2) {
            ink2_mtl_enc_copy(h, ce, S->raw, PR_RAW_OFF(INK2_ST_LAST), S->raw, PR_RAW_OFF(Q->x), (int)TH);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            ink2_mtl_enc_copy(h, ce, S->raw, PR_RAW_OFF(Q->x), S->raw, PR_RAW_OFF(INK2_ST_PRE), (int)TH);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        const bool msg = A->loop && A->pass > 0;
        if (msg) {
            const size_t mq_off = PR_TO(P->i_msg_q) + fb * (size_t)(A->block - P->loop_start) * 4 * (size_t)H;
            ink2_mtl_prompt_read(h, ce, S, T, PR_TB(P->i_msg_q), mq_off, 3, S->raw, PR_RAW_OFF(INK2_ST_LAST),
                                 Q->msg_off, Q->msg_n, h->mm, 0, (int)TH, true, fast_mode);
            ink2_mtl_prompt_read(h, ce, S, T, PR_TB(P->i_msg_q), mq_off + fb * 3 * (size_t)H, 1, S->raw, PR_RAW_OFF(INK2_ST_LAST),
                                 Q->msg_off, Q->msg_n, S->rdp_buf, 0, (int)TH, false, fast_mode);
        }
        const size_t x_off = PR_RAW_OFF(Q->x), y_off = PR_RAW_OFF(Q->y);
        if (kv->dflash_tap) dflash_enc_ink2_capture(kv, ce, S->raw, x_off, H, a, p0, T);
        if (A->block > 0) {
            ink2_mtl_prompt_read(h, ce, S, T, PR_TB(A->i_read_q), PR_TO(A->i_read_q), A->n_read, S->raw, x_off,
                                 Q->attn_off, Q->attn_n, h->mx, 0, (int)TH, true, fast_mode);
        } else {
            for (int r = 0; r < A->n_read; r++)
                ink2_mtl_enc_copy(h, ce, h->mx, fb * (size_t)r * TH, S->raw, x_off, (int)TH);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        if (msg) {
            if (A->n_read < 3) {
                for (int r = A->n_read; r < 3; r++)
                    ink2_mtl_enc_copy(h, ce, h->mx, fb * (size_t)r * TH, h->mx, 0, (int)TH);
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            ok = ink2_mtl_msg_core(h, ce, 3, T, H, P->rank, P->eps, A->gate, h->mx, 0, h->mm, 0, h->mout, 0, fast_mode);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            for (int r = 0; ok && r < 3; r++) {
                const int ni = A->i_norm[A->global ? r : 0];
                ink2_mtl_enc_rms(h, ce, h->mout, fb * (size_t)r * TH, PR_TB(ni), PR_TO(ni), qkv_buf[r], 0, T, H, P->eps, fast_mode);
            }
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            for (int r = 0; r < (A->global ? 3 : 1); r++) {
                const int ni = A->i_norm[r];
                ink2_mtl_enc_rms(h, ce, h->mx, fb * (size_t)r * TH, PR_TB(ni), PR_TO(ni), qkv_buf[r], 0, T, H, P->eps, fast_mode);
            }
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        const bool three = A->global || msg;
        ok = ok && ink2_mtl_block_core(h, ce, kv, a, &A->blk, T, p0,
                                       qkv_buf[0], 0, three ? qkv_buf[1] : qkv_buf[0], 0, three ? qkv_buf[2] : qkv_buf[0], 0,
                                       h->bout, 0, fast_mode);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (ok) {
            ink2_mtl_enc_sconv(h, ce, PR_TB(A->i_conv[0]), PR_TO(A->i_conv[0]), h->bout, 0, S->act_buf, res_off,
                               kv->post, ink2_mtl_kv_post_off(kv, a, 0), H, P->conv_k, T, p0);
            if (rec_vlin) ink2_mtl_enc_copy(h, ce, kv->verify_lin, kv->vlin_p0_off[a], h->bout, 0, (int)TH);
            if (Q->append >= 0) {
                ink2_mtl_enc_rms(h, ce, S->raw, x_off, nil, 0, S->normed, fb * slab * (size_t)Q->append, T, H, 1e-6f, fast_mode);
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                ink2_mtl_enc_add(h, ce, S->raw, x_off, S->act_buf, res_off, S->act_buf, res_off, (int)TH);
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            ink2_mtl_prompt_read(h, ce, S, T, PR_TB(A->i_mlp_q), PR_TO(A->i_mlp_q), 1, S->act_buf, res_off,
                                 Q->mlp_off, Q->mlp_n, S->act_buf, mi_off, (int)TH, true, fast_mode);
        }

        id<MTLBuffer> mx2_buf = S->act_buf;
        size_t mx2_off = mi_off;
        if (ok && msg) {
            ok = ink2_mtl_msg_core(h, ce, 1, T, H, P->rank, P->eps, &A->gate[3],
                                   S->act_buf, mi_off, S->rdp_buf, 0, h->mout, 0, fast_mode);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            mx2_buf = h->mout;
            mx2_off = 0;
        }
        if (ok) {
            ink2_mtl_enc_rms(h, ce, mx2_buf, mx2_off, PR_TB(A->i_post_norm), PR_TO(A->i_post_norm),
                             S->act_buf, g2_off, T, H, P->eps, fast_mode);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            ok = ink2_mtl_route_experts_core(h, ce, A->ir, P->route_scale, P->K,
                                             A->i13, A->i2, A->t13, A->t2, A->rb13, A->rb2,
                                             H, P->F, P->E, T, S->act_buf, g2_off, PR_TB(A->i_br), PR_TO(A->i_br),
                                             A->f13 ? h->t[A->i13].scale : nil, 0,
                                             A->f2  ? h->t[A->i2].scale  : nil, 0,
                                             P->gate_cap, P->up_cap, false, S->act_buf, mo_off, fast_mode);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        if (ok) {
            ink2_mtl_enc_sconv(h, ce, PR_TB(A->i_conv[1]), PR_TO(A->i_conv[1]), S->act_buf, mo_off, S->act_buf, g3_off,
                               kv->post, ink2_mtl_kv_post_off(kv, a, 1), H, P->conv_k, T, p0);
            if (rec_vlin) ink2_mtl_enc_copy(h, ce, kv->verify_lin, kv->vlin_p1_off[a], S->act_buf, mo_off, (int)TH);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            ink2_mtl_enc_add(h, ce, S->act_buf, res_off, S->act_buf, g3_off, S->raw, y_off, (int)TH);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
    kv->vlin_recording = false;

    const size_t fin_off = 0, hn_off = fb * slab, lg_off = fb * (2 * slab + xp * (size_t)H);
    if (ok) {
        ink2_mtl_prompt_read(h, ce, S, T, PR_TB(P->i_final_q), PR_TO(P->i_final_q), 1, S->raw, PR_RAW_OFF(S->fin[2]),
                             S->fin[0], S->fin[1], S->act_buf, fin_off, (int)TH, true, fast_mode);
    }

    const int rows = logits ? (last_only ? 1 : T) : 0;
    const bool df_cap_end = dflash_ink2_wants_final(kv);
    const int norm_rows = df_cap_end ? T : rows;
    if (ok && norm_rows > 0) {
        const size_t src_off = (!df_cap_end && last_only) ? (fin_off + fb * (TH - (size_t)H)) : fin_off;
        ink2_mtl_enc_rms(h, ce, S->act_buf, src_off, PR_TB(P->i_norm), PR_TO(P->i_norm),
                         S->act_buf, hn_off, norm_rows, H, P->eps, fast_mode);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (df_cap_end) dflash_enc_ink2_capture(kv, ce, S->act_buf, hn_off, H, n, p0, T);
    }
    const size_t head_in_off = (df_cap_end && rows == 1 && T > 1) ? (hn_off + fb * (TH - (size_t)H)) : hn_off;

    // Fast path: 1 single command buffer when !logits or rows <= head_cols (all --serve / CLI / verify forwards!)
    if (ok && rows > 0 && rows <= S->L.head_cols) {
        ok = ink2_mtl_lin(h, ce, P->i_head, P->t_head, H, P->V, rows,
                          S->act_buf, head_in_off, H, S->act_buf, lg_off, P->V, 1.0f, fast_mode, -1);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        ink2_mtl_enc_softcap(h, ce, S->act_buf, lg_off, rows * P->V, P->final_cap, fast_mode);
    }

    if (ce) [ce endEncoding];
    if (ok) {
        ink2_rset_commit(h);
        [cb commit];
        [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted && !metal_command_failed(cb);
    }
    if (ok && rec_vlin) {
        kv->vlin_pos = p0;
        kv->vlin_n   = T;
    }

    if (ok && rows > 0 && rows <= S->L.head_cols) {
        memcpy(logits, (const char *)S->act_buf.contents + lg_off, fb * (size_t)rows * (size_t)P->V);
    } else if (ok && rows > S->L.head_cols) {
        for (int c0 = 0; ok && c0 < rows; c0 += S->L.head_cols) {
            const int nc = rows - c0 < S->L.head_cols ? rows - c0 : S->L.head_cols;
            id<MTLCommandBuffer> hcb = [h->q commandBuffer];
            id<MTLComputeCommandEncoder> hce = [hcb computeCommandEncoder];
            ok = hce != nil &&
                 ink2_mtl_lin(h, hce, P->i_head, P->t_head, H, P->V, nc,
                              S->act_buf, head_in_off + fb * (size_t)c0 * (size_t)H, H,
                              S->act_buf, lg_off, P->V, 1.0f, fast_mode, -1);
            if (ok) {
                [hce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                ink2_mtl_enc_softcap(h, hce, S->act_buf, lg_off, nc * P->V, P->final_cap, fast_mode);
            }
            if (hce) [hce endEncoding];
            if (ok) {
                [hcb commit];
                [hcb waitUntilCompleted];
                ok = hcb.status == MTLCommandBufferStatusCompleted && !metal_command_failed(hcb);
                if (ok) memcpy(logits + (size_t)c0 * (size_t)P->V, (const char *)S->act_buf.contents + lg_off,
                               fb * (size_t)nc * (size_t)P->V);
            }
        }
    }

#undef PR_RAW_OFF
#undef PR_TB
#undef PR_TO

    if (ok) h->n_prompts++;
    pthread_mutex_unlock(&h->lock);
    return ok;
    }
}

int gpu_ink2_test_prompt_allocs(gpu_ink2 *h, size_t out[4]) {
    if (!h || !out) return -1;
    pthread_mutex_lock(&h->lock);
    const int n = h->prompt ? h->prompt->n_alloc : 0;
    if (h->prompt) memcpy(out, h->prompt->alloc, sizeof(size_t) * (size_t)n);
    pthread_mutex_unlock(&h->lock);
    return n;
}
void gpu_ink2_test_prompt_stats(gpu_ink2 *h, long out[3]) {
    if (!h || !out) return;
    pthread_mutex_lock(&h->lock);
    out[0] = h->n_prompts; out[1] = h->n_prompt_copies; out[2] = h->n_prompt_app_xfer;
    pthread_mutex_unlock(&h->lock);
}
long gpu_ink2_test_attn_tiles(gpu_ink2 *h) { (void)h; return -1; }
long gpu_ink2_test_attn_dcores(gpu_ink2 *h) { (void)h; return -1; }
long gpu_ink2_test_attn_dcws(gpu_ink2 *h) { (void)h; return -1; }
long gpu_ink2_test_dense_rbs(gpu_ink2 *h) { (void)h; return -1; }
long gpu_ink2_test_dense_groups(gpu_ink2 *h) { (void)h; return -1; }
void gpu_ink2_test_upload_merges(gpu_ink2 *h, long out[3]) { (void)h; for (int k = 0; out && k < 3; k++) out[k] = -1; }

int gpu_ink2_test_step_allocs(gpu_ink2 *h, size_t out[16]) {
    if (!h || !out) return -1;
    pthread_mutex_lock(&h->lock);
    const int n = h->step ? h->step->n_alloc : 0;
    if (h->step) memcpy(out, h->step->alloc, sizeof(size_t) * (size_t)n);
    pthread_mutex_unlock(&h->lock);
    return n;
}
size_t gpu_ink2_test_tensor_bytes(gpu_ink2 *h, int i) {
    if (!h || i < 0 || i >= h->n) return 0;
    return h->t[i].bytes + sizeof(float) * (size_t)h->t[i].n_scale;
}
void gpu_ink2_test_step_stats(gpu_ink2 *h, long out[3]) {
    if (!h || !out) return;
    pthread_mutex_lock(&h->lock);
    out[0] = h->n_steps; out[1] = h->n_step_xfer; out[2] = h->n_step_app_xfer;
    pthread_mutex_unlock(&h->lock);
}
bool gpu_ink2_attn_ok(const gpu_ink2 *h) {
    return h && h->attn_logits && h->attn_values &&
           h->attn_values.threadExecutionWidth == 32 &&
           h->attn_values.maxTotalThreadsPerThreadgroup >= 128;
}
bool gpu_ink2_kvq8_ok(const gpu_ink2 *h) { return gpu_ink2_attn_ok(h); }
int gpu_ink2_reserved_caps(gpu_ink2 *h, size_t *caps, int max) {
    if (!h || max <= 0) return 0;
    id<MTLBuffer> all[] = {
        h->x, h->y,
        h->attn_relative, h->attn_sink, h->attn_scores,
        h->aq, h->aatt, h->apos, h->gqa_ml, h->gqa_o,
        h->bxq, h->bxk, h->bxv, h->blin_k, h->blin_v, h->bdyn_k, h->bdyn_v, h->brs, h->bga, h->bout,
        h->mx, h->mm, h->mout, h->mgh, h->md, h->mfa, h->mga,
        h->ex, h->eo, h->eact, h->eswiglu, h->edn, h->rsc, h->rwt, h->rch, h->rmg, h->rbr,
        h->slot_ex, h->slot_wt, h->moe_colmap, h->moe_eoff, h->esc_buf, h->cap_buf,
        h->mpp_xh, h->mpp_xsc, h->mpp_tiles
    };
    int count = 0;
    for (size_t k = 0; k < sizeof all / sizeof *all && count < max; k++) {
        if (all[k] && all[k].length > 0) caps[count++] = all[k].length;
    }
    return count;
}
unsigned long gpu_ink2_test_grow_count(void) { return atomic_load(&g_ink2_mtl_grows); }

bool gpu_ink2_test_kv_store_q8(gpu_ink2 *h, const float *x, int T, int C, int R, int s0, unsigned char *ring_out) {
    @autoreleasepool {
    if (!h || !h->p_kvst_q8_test || !x || !ring_out || T <= 0 || T > R || C <= 0 || C % 32 || s0 < 0 || s0 >= R)
        return false;
    const size_t xb = sizeof(float) * (size_t)T * (size_t)C, rb = ggml_row_size(T_Q8_0, C) * (size_t)R;
    id<MTLBuffer> bx = [h->dev newBufferWithBytes:x length:xb options:MTLResourceStorageModeShared];
    id<MTLBuffer> br = [h->dev newBufferWithLength:rb options:MTLResourceStorageModeShared];
    bool ok = bx && br;
    if (ok) {
        memset(br.contents, 0, rb);
        const struct { int T, C, R, s0; } a = { T, C, R, s0 };
        id<MTLCommandBuffer> cb = [h->q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:h->p_kvst_q8_test];
        [ce setBuffer:bx offset:0 atIndex:0];
        [ce setBuffer:br offset:0 atIndex:1];
        [ce setBytes:&a length:sizeof a atIndex:2];
        [ce dispatchThreads:MTLSizeMake((NSUInteger)(C / 32), (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted;
        if (ok) memcpy(ring_out, br.contents, rb);
    }
    [bx release]; [br release];
    return ok;
    }
}

bool gpu_ink2_reserve_attn(gpu_ink2 *h, int T, int Q, int nh, int ext, int nk_max) {
    @autoreleasepool {
    if (!gpu_ink2_attn_ok(h) || T <= 0 || Q <= 0 || nh <= 0 || ext <= 0 || nk_max <= 0) return false;
    const size_t states = sizeof(float) * (size_t)T * (size_t)Q;
    const size_t heads = sizeof(float) * (size_t)T * (size_t)nh;
    const size_t query_scores = sizeof(float) * (size_t)nh * (size_t)nk_max;
    const size_t budget = (size_t)16 << 20;
    size_t cols = budget / query_scores;
    if (cols == 0) cols = 1;
    if (cols > (size_t)T) cols = (size_t)T;
    const size_t gqa_t = (size_t)(T < 16 ? T : 16);
    pthread_mutex_lock(&h->lock);
    bool ok = metal_product_reserve(h, states, states) &&
              metal_ink2_attn_buffer(h, &h->attn_relative, heads * (size_t)ext) &&
              metal_ink2_attn_buffer(h, &h->attn_sink, heads) &&
              metal_ink2_attn_buffer(h, &h->attn_scores, query_scores * cols) &&
              metal_ink2_attn_buffer(h, &h->aq, states) &&
              metal_ink2_attn_buffer(h, &h->aatt, sizeof(float) * ((size_t)T + INK2_MTL_XPAD) * (size_t)Q) &&
              metal_ink2_attn_buffer(h, &h->apos, sizeof(int) * (size_t)T) &&
              metal_ink2_attn_buffer(h, &h->gqa_ml, sizeof(float) * 2 * gqa_t * (size_t)nh * 8) &&
              metal_ink2_attn_buffer(h, &h->gqa_o, sizeof(float) * gqa_t * (size_t)nh * 8 * 128);
    pthread_mutex_unlock(&h->lock);
    return ok;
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
const char *gpu_ink2_prompt_core_why(gpu_ink2 *h) {
    if (h && h->mpp_capable && metal_mm_on() && !h->test_attn_ref) return NULL;
    return "Metal uses the stored-logit attention kernels";
}
void gpu_ink2_test_attn_ref(gpu_ink2 *h, int on) {
    if (!h) return;
    pthread_mutex_lock(&h->lock);
    h->test_attn_ref = on != 0;
    pthread_mutex_unlock(&h->lock);
}
void gpu_ink2_test_attn_wide_dcore(gpu_ink2 *h, int on) { (void)h; (void)on; }
void gpu_ink2_test_upload_merge(gpu_ink2 *h, int on) { (void)h; (void)on; }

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
    if (!gpu_ink2_reserve_attn(h, T, Q, nh, ext, max_keys)) return false;
    pthread_mutex_lock(&h->lock);
    bool ok = true;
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
typedef struct { uint64_t lo, hi; } nc_span;
enum { GPU_NC_FAST_COUNT = GPU_NC_K_CUDA_COUNT - GPU_NC_K_COUNT };
struct gpu_nc {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLLibrary> lib;
    id<MTLLibrary> mpp_lib;
    id<MTLComputePipelineState> ps[GPU_NC_K_COUNT];
    id<MTLComputePipelineState> ps_fast[GPU_NC_FAST_COUNT];
    id<MTLComputePipelineState> ps_fast_aux[GPU_NC_K_COUNT];
    id<MTLComputePipelineState> ps_fast_q8_t1, ps_fast_q8_t4;
    id<MTLComputePipelineState> ps_fast_mxfp4_grp_w1, ps_fast_mxfp4_grp_w2;
    id<MTLComputePipelineState> ps_lora_t, ps_lora_y;   // an adapter's delta (gpu_nc_lora_apply)
    bool fast_ok;
    bool fast_active;                        // engaged once the fast Metal 4 route dispatches
    bool enc_concurrent;                     // current command encoder uses MTLDispatchTypeConcurrent
    bool need_post_barrier;                  // previous launch had conservative spans and needs a buffer barrier
    int moe_grp_tasks, moe_grp_tiles;        // T < 16 device-tiled MoE redirect to 4-col grouped subwarp GEMV
    nc_span conc_r[64];                      // read spans since the last buffer barrier on enc_concurrent
    nc_span conc_w[32];                      // write spans since the last buffer barrier on enc_concurrent
    int n_conc_r, n_conc_w;
    id<MTLBuffer> zero;                      // bound for a NULL nullable pointer argument
    id<MTLBuffer> err;                       // a kernel's report of data outside its range (read at each drain)
    bool runtime_counted;                    // zero and err are in g_nc_live_bytes
    nc_mbuf *bufs;
    int n_bufs, cap_bufs;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
    bool cb_committed;
    struct { uint64_t lo, hi; } *dirty;      // the spans queued kernels write, since the last drain
    int n_dirty, cap_dirty;
    bool dirty_all;                          // more spans than recorded: any host read drains first
    bool failed;
    pthread_mutex_t mu;
};

static const char * const NC_MTL_FAST_AUX_K[GPU_NC_K_COUNT] = {
    [GPU_NC_K_EMBED]          = "k_mpp_nc_embed_fast",
    [GPU_NC_K_HC_WRITE]       = "k_mpp_nc_hc_write_fast",
    [GPU_NC_K_ADD]            = "k_mpp_nc_add_fast",
    [GPU_NC_K_MOE_COMB]       = "k_mpp_nc_moe_comb_fast",
    [GPU_NC_K_MQA_STORE_FP8]  = "k_mpp_nc_mqa_store_fp8_fast",
    [GPU_NC_K_MTP_PREP]       = "k_mpp_nc_mtp_prep_fast",
    [GPU_NC_K_MTP_STORE_BF16] = "k_mpp_nc_mtp_store_bf16_fast",
    [GPU_NC_K_MTP_ATTN_BF16]  = "k_mpp_nc_mtp_attn_bf16_fast",
};

static const struct { const char *name, *args; } NC_MTL_FAST_K[GPU_NC_FAST_COUNT] = {
    [GPU_NC_K_QUANT_Q8_FAST  - GPU_NC_K_COUNT] = { "k_mpp_nc_quant_q8_fast",  "pwii" },
    [GPU_NC_K_GEMV_Q8_DP4A   - GPU_NC_K_COUNT] = { "k_mpp_nc_gemv_q8_dp4a",   "ppwiii" },
    [GPU_NC_K_GEMM_I8_Q8     - GPU_NC_K_COUNT] = { "k_mpp_nc_gemm_i8_q8",     "ppwiii" },
    [GPU_NC_K_GEMV_BF16_FAST - GPU_NC_K_COUNT] = { "k_mpp_nc_gemv_bf16_fast", "ppwiii" },
    [GPU_NC_K_GEMM_BF16_FAST - GPU_NC_K_COUNT] = { "k_mpp_nc_gemm_bf16_fast", "ppwiii" },
    [GPU_NC_K_HC_READ_FAST   - GPU_NC_K_COUNT] = { "k_mpp_nc_hc_read_fast",   "pppwfii" },
    [GPU_NC_K_RMSNORM_FAST   - GPU_NC_K_COUNT] = { "k_mpp_nc_rmsnorm_fast",   "ppwfii" },
    [GPU_NC_K_LAYERNORM_FAST - GPU_NC_K_COUNT] = { "k_mpp_nc_layernorm_fast", "pppwfii" },
    [GPU_NC_K_CRELU2_FAST    - GPU_NC_K_COUNT] = { "k_mpp_nc_crelu2_fast",    "pwi" },
    [GPU_NC_K_GDP_CONV_FAST  - GPU_NC_K_COUNT] = { "k_mpp_nc_gdp_conv_fast",  "ppppwuiiwiiiii" },
    [GPU_NC_K_GDP_PREP_FAST  - GPU_NC_K_COUNT] = { "k_mpp_nc_gdp_prep_fast",  "pppppwwwwwiiii" },
    [GPU_NC_K_GDP_RECUR_FAST - GPU_NC_K_COUNT] = { "k_mpp_nc_gdp_recur_fast", "pppppppwuiiwfiiiii" },
    [GPU_NC_K_MOE_ROUTE_FAST - GPU_NC_K_COUNT] = { "k_mpp_nc_moe_route_fast", "pnppwwwfiiii" },
    [GPU_NC_K_MQA_SPARSE_FAST- GPU_NC_K_COUNT] = { "k_mpp_nc_mqa_sparse_fast","pppppwiiiii" },
    [GPU_NC_K_MXFP4_W1_FAST  - GPU_NC_K_COUNT] = { "k_mpp_nc_mxfp4_w1_fast",  "pppwiii" },
    [GPU_NC_K_MXFP4_W2_FAST  - GPU_NC_K_COUNT] = { "k_mpp_nc_mxfp4_w2_fast",  "pppwiiii" },
    [GPU_NC_K_MXFP4_TC_W1    - GPU_NC_K_COUNT] = { "k_mpp_nc_mxfp4_tc_w1",    "ppppwiii" },
    [GPU_NC_K_MXFP4_TC_W2    - GPU_NC_K_COUNT] = { "k_mpp_nc_mxfp4_tc_w2",    "ppppwiiii" },
    [GPU_NC_K_SCATTER_WARM   - GPU_NC_K_COUNT] = { "k_mpp_nc_scatter_warm",   "ppwii" },
    [GPU_NC_K_MOE_TILE_DEV   - GPU_NC_K_COUNT] = { "k_mpp_nc_moe_tile_dev",   "pwwiiii" },
#ifdef GPU_NC_HAS_MIXED_QUANTS
    [GPU_NC_K_GEMV_Q4K_FAST  - GPU_NC_K_COUNT] = { "k_mpp_nc_gemv_q4k_fast",  "ppwiii" },
    [GPU_NC_K_GEMM_Q4K_FAST  - GPU_NC_K_COUNT] = { "k_mpp_nc_gemm_q4k_fast",  "ppwiii" },
    [GPU_NC_K_GEMV_Q5K_FAST  - GPU_NC_K_COUNT] = { "k_mpp_nc_gemv_q5k_fast",  "ppwiii" },
    [GPU_NC_K_GEMM_Q5K_FAST  - GPU_NC_K_COUNT] = { "k_mpp_nc_gemm_q5k_fast",  "ppwiii" },
    [GPU_NC_K_GEMV_Q6K_FAST  - GPU_NC_K_COUNT] = { "k_mpp_nc_gemv_q6k_fast",  "ppwiii" },
    [GPU_NC_K_GEMM_Q6K_FAST  - GPU_NC_K_COUNT] = { "k_mpp_nc_gemm_q6k_fast",  "ppwiii" },
    [GPU_NC_K_IQ3XXS_W1_FAST - GPU_NC_K_COUNT] = { "k_mpp_nc_iq3_xxs_w1_fast","pppwiii" },
    [GPU_NC_K_IQ3XXS_W2_FAST - GPU_NC_K_COUNT] = { "k_mpp_nc_iq3_xxs_w2_fast","pppwiiii" },
    [GPU_NC_K_IQ3XXS_TC_W1   - GPU_NC_K_COUNT] = { "k_mpp_nc_iq3_xxs_tc_w1",  "ppppwiii" },
    [GPU_NC_K_IQ3XXS_TC_W2   - GPU_NC_K_COUNT] = { "k_mpp_nc_iq3_xxs_tc_w2",  "ppppwiiii" },
    [GPU_NC_K_IQ3S_W1_FAST   - GPU_NC_K_COUNT] = { "k_mpp_nc_iq3_s_w1_fast",  "pppwiii" },
    [GPU_NC_K_IQ3S_W2_FAST   - GPU_NC_K_COUNT] = { "k_mpp_nc_iq3_s_w2_fast",  "pppwiiii" },
    [GPU_NC_K_IQ3S_TC_W1     - GPU_NC_K_COUNT] = { "k_mpp_nc_iq3_s_tc_w1",    "ppppwiii" },
    [GPU_NC_K_IQ3S_TC_W2     - GPU_NC_K_COUNT] = { "k_mpp_nc_iq3_s_tc_w2",    "ppppwiiii" },
#endif
};

size_t gpu_nc_max_buffer_bytes(void) {
    @autoreleasepool {
    id<MTLDevice> dev = metal_device_create();
    if (!dev) return 0;
    size_t mb = (size_t)metal_wbuf_cap(dev);
    [dev release];
    return mb;
    }
}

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
#ifdef GPU_NC_HAS_MIXED_QUANTS
    [GPU_NC_K_MV_Q4K]         = { "nc_matvec_q4_K", "ppwiii" },
    [GPU_NC_K_MV_Q5K]         = { "nc_matvec_q5_K", "ppwiii" },
    [GPU_NC_K_MV_Q6K]         = { "nc_matvec_q6_K", "ppwiii" },
    [GPU_NC_K_IQ3XXS_W1]      = { "nc_iq3_xxs_hot_w1_act", "pppwiii" },
    [GPU_NC_K_IQ3XXS_W2]      = { "nc_iq3_xxs_hot_w2", "pppwiiii" },
    [GPU_NC_K_IQ3S_W1]        = { "nc_iq3_s_hot_w1_act", "pppwiii" },
    [GPU_NC_K_IQ3S_W2]        = { "nc_iq3_s_hot_w2", "pppwiiii" },
#endif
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
        if (et != 0 && et != 8 && et != 12 && et != 13 && et != 14 && et != 30)
            nc_fail(&c, "expected F32, Q8_0, Q4_K, Q5_K, Q6_K or BF16 embeddings");
        if (et == 8 && D % 32) nc_fail(&c, "a Q8_0 embedding row is not whole blocks");
        if ((et == 12 || et == 13 || et == 14) && D % 256)
            nc_fail(&c, "a K-quant embedding row is not whole 256-blocks");
        if (c.bad) break;
        const uint64_t row = et == 8  ? nc_m(&c, (uint64_t)D / 32, 34)
                           : et == 12 ? nc_m(&c, (uint64_t)D / 256, 144)
                           : et == 13 ? nc_m(&c, (uint64_t)D / 256, 176)
                           : et == 14 ? nc_m(&c, (uint64_t)D / 256, 210)
                                      : nc_m(&c, (uint64_t)D, et == 30 ? B16 : F);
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
#ifdef GPU_NC_HAS_MIXED_QUANTS
    case GPU_NC_K_MV_Q4K: case GPU_NC_K_MV_Q5K: case GPU_NC_K_MV_Q6K: {   // W, X, Y, n_in, n_out, T
        const int64_t ni = NC_I(3), no = NC_I(4), T = NC_I(5);
        NC_POS(ni, no, T);
        if (ni % 256) nc_fail(&c, "the input width is not whole 256-blocks");
        const uint64_t sbb = kid == GPU_NC_K_MV_Q4K ? 144 : (kid == GPU_NC_K_MV_Q5K ? 176 : 210);
        need[0] = nc_m(&c, (uint64_t)no, nc_m(&c, (uint64_t)ni / 256, sbb));
        need[1] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)ni, F));
        need[2] = nc_m(&c, (uint64_t)T, nc_m(&c, (uint64_t)no, F));
        cover_x = (uint64_t)no; cover_per_x = 32; cover_y = (uint64_t)T; cover_per_y = 8;
        ydim = true;
        break;
    }
#endif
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
    case GPU_NC_K_MXFP4_W1: case GPU_NC_K_MXFP4_W2:
#ifdef GPU_NC_HAS_MIXED_QUANTS
    case GPU_NC_K_IQ3XXS_W1: case GPU_NC_K_IQ3XXS_W2:
    case GPU_NC_K_IQ3S_W1:   case GPU_NC_K_IQ3S_W2:
#endif
    {
        // W1: w1, zq, tasks, h_out, lat, n_ff, n_tasks; W2: w2, hq, tasks, exp_out, n_ff, lat, K_used, n_tasks
        const bool is_mxfp4 = (kid == GPU_NC_K_MXFP4_W1 || kid == GPU_NC_K_MXFP4_W2);
#ifdef GPU_NC_HAS_MIXED_QUANTS
        const bool w1 = (kid == GPU_NC_K_MXFP4_W1 || kid == GPU_NC_K_IQ3XXS_W1 || kid == GPU_NC_K_IQ3S_W1);
        const bool is_iq3xxs = (kid == GPU_NC_K_IQ3XXS_W1 || kid == GPU_NC_K_IQ3XXS_W2);
#else
        const bool w1 = (kid == GPU_NC_K_MXFP4_W1);
        const bool is_iq3xxs = false;
#endif
        const int64_t width = NC_I(4), rows = NC_I(5), nt = w1 ? NC_I(6) : NC_I(7);
        const int64_t Ku = w1 ? 0 : NC_I(6);
        NC_POS(width, rows, nt);
        if (!w1) NC_POS(Ku);
        // W1 reads lat-wide rows into n_ff outputs; W2 reads n_ff-wide rows into lat outputs
        if (is_mxfp4 ? (width % 32 != 0) : (width % 256 != 0))
            nc_fail(&c, is_mxfp4 ? "the input width is not whole 32-blocks" : "the input width is not whole 256-blocks");
        if (c.bad) break;
        const uint64_t row_b = is_mxfp4 ? nc_m(&c, (uint64_t)width / 32, 17)
                                        : nc_m(&c, (uint64_t)width / 256, is_iq3xxs ? 98 : 110);
        const uint64_t slice_b = nc_m(&c, (uint64_t)rows, row_b);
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
        if (et != 0 && et != 8 && et != 12 && et != 13 && et != 14 && et != 30)
            nc_fail(&c, "expected F32, Q8_0, Q4_K, Q5_K, Q6_K or BF16 embeddings");
        if (et == 8 && D % 32) nc_fail(&c, "a Q8_0 embedding row is not whole blocks");
        if ((et == 12 || et == 13 || et == 14) && D % 256)
            nc_fail(&c, "a K-quant embedding row is not whole 256-blocks");
        if (c.bad) break;
        const uint64_t row = et == 8  ? nc_m(&c, (uint64_t)D / 32, 34)
                           : et == 12 ? nc_m(&c, (uint64_t)D / 256, 144)
                           : et == 13 ? nc_m(&c, (uint64_t)D / 256, 176)
                           : et == 14 ? nc_m(&c, (uint64_t)D / 256, 210)
                                      : nc_m(&c, (uint64_t)D, et == 30 ? B16 : F);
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
    if (!g->cb_committed) {
        [g->enc endEncoding];
        [g->cb commit];
    }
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
    g->cb_committed = false;
    g->enc_concurrent = false;
    g->need_post_barrier = false;
    g->n_conc_r = g->n_conc_w = 0;
    g->moe_grp_tasks = g->moe_grp_tiles = 0;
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
    if (ok && metal_device_supports_mpp(dev)) {
        char mwhy[512] = "";
        g->mpp_lib = mpp_library(dev, mwhy, sizeof mwhy);
        if (g->mpp_lib) {
            bool fok = true;
            for (int k = 0; fok && k < GPU_NC_FAST_COUNT; k++) {
                if (!NC_MTL_FAST_K[k].name) continue;
                NSError *err = nil;
                id<MTLFunction> fn = [g->mpp_lib newFunctionWithName:
                                          [NSString stringWithUTF8String:NC_MTL_FAST_K[k].name]];
                g->ps_fast[k] = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
                [fn release];
                if (!g->ps_fast[k]) fok = false;
            }
            for (int k = 0; fok && k < GPU_NC_K_COUNT; k++) {
                if (!NC_MTL_FAST_AUX_K[k]) continue;
                NSError *err = nil;
                id<MTLFunction> fn = [g->mpp_lib newFunctionWithName:
                                          [NSString stringWithUTF8String:NC_MTL_FAST_AUX_K[k]]];
                g->ps_fast_aux[k] = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
                [fn release];
                if (!g->ps_fast_aux[k]) fok = false;
            }
            const struct { const char *fn; id<MTLComputePipelineState> *dst; } spec_ps[4] = {
                { "k_mpp_nc_gemv_q8_t1",         &g->ps_fast_q8_t1 },
                { "k_mpp_nc_gemv_q8_t4",         &g->ps_fast_q8_t4 },
                { "k_mpp_nc_mxfp4_grp_w1_fast",  &g->ps_fast_mxfp4_grp_w1 },
                { "k_mpp_nc_mxfp4_grp_w2_fast",  &g->ps_fast_mxfp4_grp_w2 },
            };
            for (int k = 0; fok && k < 4; k++) {
                NSError *err = nil;
                id<MTLFunction> fn = [g->mpp_lib newFunctionWithName:
                                          [NSString stringWithUTF8String:spec_ps[k].fn]];
                *spec_ps[k].dst = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
                [fn release];
                if (!*spec_ps[k].dst) fok = false;
            }
            g->fast_ok = fok;
        }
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
    for (int k = 0; k < GPU_NC_FAST_COUNT; k++) [g->ps_fast[k] release];
    for (int k = 0; k < GPU_NC_K_COUNT; k++) [g->ps_fast_aux[k] release];
    [g->ps_fast_q8_t1 release];
    [g->ps_fast_q8_t4 release];
    [g->ps_fast_mxfp4_grp_w1 release];
    [g->ps_fast_mxfp4_grp_w2 release];
    [g->ps_lora_t release];
    [g->ps_lora_y release];
    if (g->zero) { [g->zero release]; g_nc_live--; }
    if (g->err) { [g->err release]; g_nc_live--; }
    [g->q release];
    [g->mpp_lib release];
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
    return g && g->fast_ok && metal_mm_on();
}

bool gpu_nc_fast_route_ok(void) {
    return metal_mm_on();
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
    if (ok && g->cb_committed && !nc_flush(g)) ok = false;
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
        g->enc_concurrent = g->fast_active;
        g->enc = g->enc_concurrent
               ? [[g->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] retain]
               : [[g->cb computeCommandEncoder] retain];
        ok = g->cb && g->enc;
        if (!ok) { [g->cb release]; g->cb = nil; g->enc_concurrent = false; g->failed = true; }
    }
    if (ok) {
        if (g->enc_concurrent && (g->need_post_barrier || g->n_conc_r > 0 || g->n_conc_w > 0)) {
            [g->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            g->n_conc_r = g->n_conc_w = 0;
            g->need_post_barrier = false;
        }
        [g->enc setComputePipelineState:g->ps_lora_t];
        [g->enc setBuffer:b[0] offset:off[0] atIndex:0];
        [g->enc setBuffer:b[1] offset:off[1] atIndex:1];
        [g->enc setBuffer:b[2] offset:off[2] atIndex:2];
        [g->enc setBytes:&n_in length:4 atIndex:3];
        [g->enc setBytes:&r length:4 atIndex:4];
        [g->enc setBytes:&T length:4 atIndex:5];
        [g->enc dispatchThreads:MTLSizeMake((NSUInteger)r, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (g->enc_concurrent) [g->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [g->enc setComputePipelineState:g->ps_lora_y];
        [g->enc setBuffer:b[2] offset:off[2] atIndex:0];
        [g->enc setBuffer:b[3] offset:off[3] atIndex:1];
        [g->enc setBuffer:b[4] offset:off[4] atIndex:2];
        [g->enc setBytes:&r length:4 atIndex:3];
        [g->enc setBytes:&n_out length:4 atIndex:4];
        [g->enc setBytes:&T length:4 atIndex:5];
        [g->enc setBytes:&s length:4 atIndex:6];
        [g->enc dispatchThreads:MTLSizeMake((NSUInteger)n_out, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (g->enc_concurrent) g->need_post_barrier = true;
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
    if (!g || kid < 0 || kid >= GPU_NC_K_CUDA_COUNT || !args) return false;
    if (gx == 0 || gy == 0 || gz == 0) return true;   // an empty grid launches nothing, as on CUDA
    pthread_mutex_lock(&g->mu);
    bool ok = !g->failed;
    if (ok && g->cb_committed && !nc_flush(g)) ok = false;
    bool use_grp_moe = false;
    int32_t zero_tile = 0, redir_tasks = 0;
    void *redir_args[16];
    if (ok && kid >= GPU_NC_K_COUNT) {
        if (kid == GPU_NC_K_MOE_TILE_DEV && args[4] && args[5] && args[6]) {
            const int32_t K_u = *(const int32_t *)args[4];
            const int32_t T   = *(const int32_t *)args[5];
            const int32_t mt  = *(const int32_t *)args[6];
            if (mt > 0 && T > 0 && T < 32 && K_u > 0) {
                g->moe_grp_tasks = T * K_u;
                g->moe_grp_tiles = mt;
                for (int i = 0; i < 6; i++) redir_args[i] = args[i];
                redir_args[6] = &zero_tile;
                args = redir_args;
            } else {
                g->moe_grp_tasks = g->moe_grp_tiles = 0;
            }
        } else if (kid == GPU_NC_K_MXFP4_TC_W1 && args[6] && args[7]) {
            const int32_t n_ff_e = *(const int32_t *)args[6];
            const int32_t nt_arg = *(const int32_t *)args[7];
            if (g->moe_grp_tasks > 0 && nt_arg == g->moe_grp_tiles) {
                redir_tasks = g->moe_grp_tasks;
                redir_args[0] = args[0]; redir_args[1] = args[1]; redir_args[2] = args[2];
                redir_args[3] = args[4]; redir_args[4] = args[5]; redir_args[5] = args[6];
                redir_args[6] = &redir_tasks;
                args = redir_args;
                kid = GPU_NC_K_MXFP4_W1_FAST;
                gx = (unsigned)((n_ff_e + 31) / 32);
                gy = (unsigned)redir_tasks;
                bx = 64;
            } else if (g->ps_fast_mxfp4_grp_w1 && nt_arg > 0 && nt_arg <= 96) {
                use_grp_moe = true;
                gx = (unsigned)((n_ff_e + 31) / 32);
                gy = (unsigned)nt_arg;
                bx = 64;
            }
        } else if (kid == GPU_NC_K_MXFP4_TC_W2 && args[6] && args[8]) {
            const int32_t lat    = *(const int32_t *)args[6];
            const int32_t nt_arg = *(const int32_t *)args[8];
            if (g->moe_grp_tasks > 0 && nt_arg == g->moe_grp_tiles) {
                redir_tasks = g->moe_grp_tasks;
                redir_args[0] = args[0]; redir_args[1] = args[1]; redir_args[2] = args[2];
                redir_args[3] = args[4]; redir_args[4] = args[5]; redir_args[5] = args[6];
                redir_args[6] = args[7]; redir_args[7] = &redir_tasks;
                args = redir_args;
                kid = GPU_NC_K_MXFP4_W2_FAST;
                gx = (unsigned)((lat + 31) / 32);
                gy = (unsigned)redir_tasks;
                bx = 64;
                g->moe_grp_tasks = g->moe_grp_tiles = 0;
            } else if (g->ps_fast_mxfp4_grp_w2 && nt_arg > 0 && nt_arg <= 96) {
                use_grp_moe = true;
                gx = (unsigned)((lat + 31) / 32);
                gy = (unsigned)nt_arg;
                bx = 64;
            }
        }
#ifdef GPU_NC_HAS_MIXED_QUANTS
        else if ((kid == GPU_NC_K_IQ3XXS_TC_W1 || kid == GPU_NC_K_IQ3S_TC_W1) && args[6] && args[7]) {
            const int32_t n_ff_e = *(const int32_t *)args[6];
            const int32_t nt_arg = *(const int32_t *)args[7];
            if (g->moe_grp_tasks > 0 && nt_arg == g->moe_grp_tiles) {
                redir_tasks = g->moe_grp_tasks;
                redir_args[0] = args[0]; redir_args[1] = args[1]; redir_args[2] = args[2];
                redir_args[3] = args[4]; redir_args[4] = args[5]; redir_args[5] = args[6];
                redir_args[6] = &redir_tasks;
                args = redir_args;
                kid = (kid == GPU_NC_K_IQ3XXS_TC_W1) ? GPU_NC_K_IQ3XXS_W1_FAST : GPU_NC_K_IQ3S_W1_FAST;
                gx = (unsigned)((n_ff_e + 31) / 32);
                gy = (unsigned)redir_tasks;
                bx = 64;
            }
        } else if ((kid == GPU_NC_K_IQ3XXS_TC_W2 || kid == GPU_NC_K_IQ3S_TC_W2) && args[6] && args[8]) {
            const int32_t lat    = *(const int32_t *)args[6];
            const int32_t nt_arg = *(const int32_t *)args[8];
            if (g->moe_grp_tasks > 0 && nt_arg == g->moe_grp_tiles) {
                redir_tasks = g->moe_grp_tasks;
                redir_args[0] = args[0]; redir_args[1] = args[1]; redir_args[2] = args[2];
                redir_args[3] = args[4]; redir_args[4] = args[5]; redir_args[5] = args[6];
                redir_args[6] = args[7]; redir_args[7] = &redir_tasks;
                args = redir_args;
                kid = (kid == GPU_NC_K_IQ3XXS_TC_W2) ? GPU_NC_K_IQ3XXS_W2_FAST : GPU_NC_K_IQ3S_W2_FAST;
                gx = (unsigned)((lat + 31) / 32);
                gy = (unsigned)redir_tasks;
                bx = 64;
                g->moe_grp_tasks = g->moe_grp_tiles = 0;
            }
        } else if ((kid == GPU_NC_K_GEMV_Q4K_FAST || kid == GPU_NC_K_GEMV_Q5K_FAST ||
                    kid == GPU_NC_K_GEMV_Q6K_FAST) && args[5]) {
            const int32_t T_kq = *(const int32_t *)args[5];
            if (T_kq > 8) {
                kid = (kid == GPU_NC_K_GEMV_Q4K_FAST) ? GPU_NC_K_GEMM_Q4K_FAST
                    : (kid == GPU_NC_K_GEMV_Q5K_FAST) ? GPU_NC_K_GEMM_Q5K_FAST
                                                      : GPU_NC_K_GEMM_Q6K_FAST;
            }
        }
#endif
    }
    const bool is_fast = kid >= GPU_NC_K_COUNT;
    if (ok && is_fast && g->fast_ok) g->fast_active = true;
    const bool use_aux_fast = !is_fast && g->fast_active && g->ps_fast_aux[kid] != nil;
    id<MTLComputePipelineState> ps = is_fast ? g->ps_fast[kid - GPU_NC_K_COUNT]
                                   : (use_aux_fast ? g->ps_fast_aux[kid] : g->ps[kid]);
    const char *spec_kname = NULL;
    if (ok && is_fast) {
        if (use_grp_moe) {
            if (kid == GPU_NC_K_MXFP4_TC_W1) {
                ps = g->ps_fast_mxfp4_grp_w1;
                spec_kname = "k_mpp_nc_mxfp4_grp_w1_fast";
            } else {
                ps = g->ps_fast_mxfp4_grp_w2;
                spec_kname = "k_mpp_nc_mxfp4_grp_w2_fast";
            }
        } else if (kid == GPU_NC_K_GEMV_Q8_DP4A && args[5]) {
            const int32_t T_q8 = *(const int32_t *)args[5];
            if (T_q8 == 1 && g->ps_fast_q8_t1) {
                ps = g->ps_fast_q8_t1;
                spec_kname = "k_mpp_nc_gemv_q8_t1";
            } else if (T_q8 == 4 && g->ps_fast_q8_t4) {
                ps = g->ps_fast_q8_t4;
                spec_kname = "k_mpp_nc_gemv_q8_t4";
            }
        }
    }
    if (!ps) {
        pthread_mutex_unlock(&g->mu);
        fprintf(stderr, "gpu: NemoChonk kernel %d has no Metal kernel yet\n", kid);
        return false;
    }
    uint64_t need[32] = { 0 };
    uint64_t hspan[32] = { 0 };
    bool exact_spans = false;
    char why[200] = "";
    const char *kname = spec_kname ? spec_kname
                      : (is_fast ? NC_MTL_FAST_K[kid - GPU_NC_K_COUNT].name
                                 : (use_aux_fast ? NC_MTL_FAST_AUX_K[kid] : NC_MTL_K[kid].name));
    const char *a     = is_fast ? NC_MTL_FAST_K[kid - GPU_NC_K_COUNT].args : NC_MTL_K[kid].args;
    if (ok && strlen(a) > 32) ok = false;
    for (int i = 0; ok && a[i]; i++)
        if (a[i] != 'e' && !args[i]) {
            snprintf(why, sizeof why, "argument %d has no value", i);
            ok = false;
        }
    if (ok && is_fast) {
        if (kid == GPU_NC_K_GEMV_Q8_DP4A || kid == GPU_NC_K_GEMV_BF16_FAST ||
            kid == GPU_NC_K_MXFP4_W1_FAST || kid == GPU_NC_K_MXFP4_W2_FAST) {
            bx = 64;
        } else if (kid == GPU_NC_K_GEMM_I8_Q8) {
            int32_t n_out = *(const int32_t *)args[4];
            int32_t T     = *(const int32_t *)args[5];
            gx = (unsigned)((n_out + 63) / 64);
            gy = (unsigned)((T + 31) / 32);
            bx = 128;
        }
#ifdef GPU_NC_HAS_MIXED_QUANTS
        else if (kid == GPU_NC_K_IQ3XXS_W1_FAST || kid == GPU_NC_K_IQ3XXS_W2_FAST ||
                 kid == GPU_NC_K_IQ3S_W1_FAST   || kid == GPU_NC_K_IQ3S_W2_FAST) {
            bx = 64;
        } else if (kid == GPU_NC_K_GEMV_Q4K_FAST || kid == GPU_NC_K_GEMV_Q5K_FAST ||
                   kid == GPU_NC_K_GEMV_Q6K_FAST) {
            int32_t n_out = *(const int32_t *)args[4];
            gx = (unsigned)((n_out + 3) / 4);
            gy = 1;
            bx = 64;
        } else if (kid == GPU_NC_K_GEMM_Q4K_FAST || kid == GPU_NC_K_GEMM_Q5K_FAST ||
                   kid == GPU_NC_K_GEMM_Q6K_FAST) {
            int32_t n_out = *(const int32_t *)args[4];
            int32_t T     = *(const int32_t *)args[5];
            gx = (unsigned)((n_out + 63) / 64);
            gy = (unsigned)((T + 31) / 32);
            bx = 128;
        } else if (kid == GPU_NC_K_IQ3XXS_TC_W1 || kid == GPU_NC_K_IQ3S_TC_W1) {
            int32_t n_ff_e = *(const int32_t *)args[6];
            int32_t n_tl   = *(const int32_t *)args[7];
            gx = (unsigned)((n_ff_e + 63) / 64);
            gy = (unsigned)n_tl;
            bx = 128;
        } else if (kid == GPU_NC_K_IQ3XXS_TC_W2 || kid == GPU_NC_K_IQ3S_TC_W2) {
            int32_t lat  = *(const int32_t *)args[6];
            int32_t n_tl = *(const int32_t *)args[8];
            gx = (unsigned)((lat + 63) / 64);
            gy = (unsigned)n_tl;
            bx = 128;
        }
#endif
        for (int i = 0; a[i]; i++)
            if (a[i] == 'p' || a[i] == 'n' || a[i] == 'w') need[i] = 4;
        switch (kid) {
        case GPU_NC_K_QUANT_Q8_FAST: {
            const int64_t nc = *(const int32_t *)args[2], nr = *(const int32_t *)args[3];
            if (nc > 0 && nr > 0 && (nc % 32) == 0) {
                hspan[0] = (uint64_t)nr * (uint64_t)nc * 4u;
                hspan[1] = (uint64_t)nr * (uint64_t)(nc / 32) * 40u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_GEMV_Q8_DP4A: case GPU_NC_K_GEMM_I8_Q8: {
            const int64_t ni = *(const int32_t *)args[3], no = *(const int32_t *)args[4], tt = *(const int32_t *)args[5];
            if (ni > 0 && no > 0 && tt > 0 && (ni % 32) == 0) {
                hspan[0] = (uint64_t)no * (uint64_t)(ni / 32) * 34u;
                hspan[1] = (uint64_t)tt * (uint64_t)(ni / 32) * 40u;
                hspan[2] = (uint64_t)tt * (uint64_t)no * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_GEMV_BF16_FAST: case GPU_NC_K_GEMM_BF16_FAST: {
            const int64_t ni = *(const int32_t *)args[3], no = *(const int32_t *)args[4], tt = *(const int32_t *)args[5];
            if (ni > 0 && no > 0 && tt > 0) {
                hspan[0] = (uint64_t)no * (uint64_t)ni * 2u;
                hspan[1] = (uint64_t)tt * (uint64_t)ni * 4u;
                hspan[2] = (uint64_t)tt * (uint64_t)no * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_HC_READ_FAST: {
            const int64_t D = *(const int32_t *)args[5], tt = *(const int32_t *)args[6];
            if (D > 0 && tt > 0) {
                hspan[0] = (uint64_t)tt * 3u * (uint64_t)D * 4u;
                hspan[1] = 6u;
                hspan[2] = (uint64_t)D * 2u;
                hspan[3] = (uint64_t)tt * (uint64_t)D * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_RMSNORM_FAST: {
            const int64_t C = *(const int32_t *)args[4], tt = *(const int32_t *)args[5];
            if (C > 0 && tt > 0) {
                hspan[0] = hspan[2] = (uint64_t)tt * (uint64_t)C * 4u;
                hspan[1] = (uint64_t)C * 2u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_LAYERNORM_FAST: {
            const int64_t C = *(const int32_t *)args[5], tt = *(const int32_t *)args[6];
            if (C > 0 && tt > 0) {
                hspan[0] = hspan[3] = (uint64_t)tt * (uint64_t)C * 4u;
                hspan[1] = hspan[2] = (uint64_t)C * 2u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_CRELU2_FAST: {
            const int64_t n = *(const int32_t *)args[2];
            if (n > 0) {
                hspan[0] = hspan[1] = (uint64_t)n * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_GDP_CONV_FAST: {
            const int64_t qd = *(const int32_t *)args[9], kd = *(const int32_t *)args[10];
            const int64_t vd = *(const int32_t *)args[11], tt = *(const int32_t *)args[12];
            if (qd > 0 && kd > 0 && vd > 0 && tt > 0) {
                const uint64_t cd = (uint64_t)qd + (uint64_t)kd + (uint64_t)vd;
                hspan[0] = (uint64_t)tt * (uint64_t)qd * 4u;
                hspan[1] = (uint64_t)tt * (uint64_t)kd * 4u;
                hspan[2] = (uint64_t)tt * (uint64_t)vd * 4u;
                hspan[3] = cd * 8u;
                hspan[4] = UINT64_MAX;
                hspan[8] = (uint64_t)tt * cd * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_GDP_PREP_FAST: {
            const int64_t H = *(const int32_t *)args[10], K = *(const int32_t *)args[11];
            const int64_t V = *(const int32_t *)args[12], tt = *(const int32_t *)args[13];
            if (H > 0 && K > 0 && V > 0 && tt > 0) {
                const uint64_t hk = (uint64_t)H * (uint64_t)K, hv = (uint64_t)H * (uint64_t)V;
                hspan[0] = (uint64_t)tt * (4u * hk + 3u * hv) * 4u;
                hspan[1] = hspan[8] = (uint64_t)tt * (uint64_t)H * 4u;
                hspan[2] = hspan[9] = (uint64_t)tt * 3u * (uint64_t)H * 4u;
                hspan[3] = (uint64_t)H * 4u;
                hspan[4] = (uint64_t)H * 2u;
                hspan[5] = (uint64_t)tt * hk * 4u;
                hspan[6] = (uint64_t)tt * 3u * hk * 4u;
                hspan[7] = (uint64_t)tt * 3u * hv * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_GDP_RECUR_FAST: {
            const int64_t H = *(const int32_t *)args[13], K = *(const int32_t *)args[14];
            const int64_t V = *(const int32_t *)args[15], tt = *(const int32_t *)args[16];
            if (H > 0 && K > 0 && V > 0 && tt > 0) {
                const uint64_t hk = (uint64_t)H * (uint64_t)K, hv = (uint64_t)H * (uint64_t)V;
                hspan[0] = (uint64_t)tt * hk * 4u;
                hspan[1] = (uint64_t)tt * 3u * hk * 4u;
                hspan[2] = (uint64_t)tt * 3u * hv * 4u;
                hspan[3] = (uint64_t)tt * (uint64_t)H * 4u;
                hspan[4] = (uint64_t)tt * 3u * (uint64_t)H * 4u;
                hspan[5] = hspan[11] = (uint64_t)tt * hv * 4u;
                hspan[6] = hv * 2u;
                hspan[7] = UINT64_MAX;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_MOE_ROUTE_FAST: {
            const int64_t E = *(const int32_t *)args[8], K = *(const int32_t *)args[9];
            const int64_t L = *(const int32_t *)args[10], tt = *(const int32_t *)args[11];
            if (E > 0 && K > 0 && L > 0 && tt > 0 && (L % 32) == 0) {
                hspan[0] = (uint64_t)tt * (uint64_t)E * 4u;
                hspan[1] = (uint64_t)E * 4u;
                hspan[2] = (uint64_t)E * 2u;
                hspan[3] = (uint64_t)tt * (uint64_t)L * 4u;
                hspan[4] = (uint64_t)tt * (uint64_t)K * 2u;
                hspan[5] = (uint64_t)tt * (uint64_t)K * 4u;
                hspan[6] = (uint64_t)tt * (uint64_t)(L / 32) * 40u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_MQA_SPARSE_FAST: {
            const int64_t nh = *(const int32_t *)args[6], hd = *(const int32_t *)args[7];
            const int64_t tk = *(const int32_t *)args[8], pos = *(const int32_t *)args[9];
            const int64_t tt = *(const int32_t *)args[10];
            if (nh > 0 && hd > 0 && tk > 0 && pos >= 0 && tt > 0) {
                const uint64_t rows = (uint64_t)pos + (uint64_t)tt;
                hspan[0] = hspan[5] = (uint64_t)tt * (uint64_t)nh * (uint64_t)hd * 4u;
                hspan[1] = hspan[2] = rows * (uint64_t)hd;
                hspan[3] = rows * 16u;
                hspan[4] = (uint64_t)tt * (uint64_t)tk * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_MXFP4_W1_FAST: {
            const int64_t lat = *(const int32_t *)args[4], nff = *(const int32_t *)args[5], nt = *(const int32_t *)args[6];
            if (lat > 0 && nff > 0 && nt > 0 && (lat % 32) == 0) {
                const uint64_t zrows = (uint64_t)(nt < 64 ? 64 : nt);
                hspan[0] = UINT64_MAX;
                hspan[1] = zrows * (uint64_t)(lat / 32) * 40u;
                hspan[2] = (uint64_t)nt * 16u;
                hspan[3] = (uint64_t)nt * (uint64_t)nff * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_MXFP4_W2_FAST: {
            const int64_t nff = *(const int32_t *)args[4], lat = *(const int32_t *)args[5];
            const int64_t Ku  = *(const int32_t *)args[6], nt  = *(const int32_t *)args[7];
            if (nff > 0 && lat > 0 && Ku > 0 && nt > 0 && (nff % 32) == 0) {
                const uint64_t erows = (uint64_t)nt > (uint64_t)(64 * Ku) ? (uint64_t)nt : (uint64_t)(64 * Ku);
                hspan[0] = UINT64_MAX;
                hspan[1] = (uint64_t)nt * (uint64_t)(nff / 32) * 40u;
                hspan[2] = (uint64_t)nt * 16u;
                hspan[3] = erows * (uint64_t)lat * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_MXFP4_TC_W1: {
            const int64_t lat = *(const int32_t *)args[5], nff = *(const int32_t *)args[6], ntl = *(const int32_t *)args[7];
            if (lat > 0 && nff > 0 && ntl > 0 && (lat % 32) == 0) {
                const uint64_t nt = (g->moe_grp_tiles == ntl && g->moe_grp_tasks > 0)
                                  ? (uint64_t)g->moe_grp_tasks : (uint64_t)ntl * 16u;
                const uint64_t zrows = nt > 64u ? nt : 64u;
                hspan[0] = UINT64_MAX;
                hspan[1] = zrows * (uint64_t)(lat / 32) * 40u;
                hspan[2] = nt * 16u;
                hspan[3] = (uint64_t)ntl * 16u;
                hspan[4] = nt * (uint64_t)nff * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_MXFP4_TC_W2: {
            const int64_t nff = *(const int32_t *)args[5], lat = *(const int32_t *)args[6];
            const int64_t Ku  = *(const int32_t *)args[7], ntl = *(const int32_t *)args[8];
            if (nff > 0 && lat > 0 && Ku > 0 && ntl > 0 && (nff % 32) == 0) {
                const uint64_t nt = (g->moe_grp_tiles == ntl && g->moe_grp_tasks > 0)
                                  ? (uint64_t)g->moe_grp_tasks : (uint64_t)ntl * 16u;
                const uint64_t erows = nt > (uint64_t)(64 * Ku) ? nt : (uint64_t)(64 * Ku);
                hspan[0] = UINT64_MAX;
                hspan[1] = nt * (uint64_t)(nff / 32) * 40u;
                hspan[2] = nt * 16u;
                hspan[3] = (uint64_t)ntl * 16u;
                hspan[4] = erows * (uint64_t)lat * 4u;
                exact_spans = true;
            }
            if (g->moe_grp_tiles == ntl) g->moe_grp_tasks = g->moe_grp_tiles = 0;
            break;
        }
        case GPU_NC_K_MOE_TILE_DEV: {
            const int64_t Ku = *(const int32_t *)args[4], tt = *(const int32_t *)args[5], mt = *(const int32_t *)args[6];
            if (Ku > 0 && tt > 0) {
                hspan[0] = (uint64_t)tt * (uint64_t)Ku * 2u;
                hspan[1] = (uint64_t)tt * (uint64_t)Ku * 16u;
                hspan[2] = mt > 0 ? (uint64_t)mt * 16u : 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_SCATTER_WARM: {
            const int64_t lat = *(const int32_t *)args[3], nw_arg = *(const int32_t *)args[4];
            if (lat > 0 && nw_arg > 0) {
                const uint64_t erows = (uint64_t)nw_arg > 1408u ? (uint64_t)nw_arg : 1408u;
                hspan[0] = (uint64_t)nw_arg * (uint64_t)lat * 4u;
                hspan[1] = (uint64_t)nw_arg * 2u;
                hspan[2] = erows * (uint64_t)lat * 4u;
                exact_spans = true;
            }
            break;
        }
#ifdef GPU_NC_HAS_MIXED_QUANTS
        case GPU_NC_K_GEMV_Q4K_FAST: case GPU_NC_K_GEMM_Q4K_FAST:
        case GPU_NC_K_GEMV_Q5K_FAST: case GPU_NC_K_GEMM_Q5K_FAST:
        case GPU_NC_K_GEMV_Q6K_FAST: case GPU_NC_K_GEMM_Q6K_FAST: {
            const int64_t ni = *(const int32_t *)args[3], no = *(const int32_t *)args[4], tt = *(const int32_t *)args[5];
            if (ni > 0 && no > 0 && tt > 0 && (ni % 256) == 0) {
                const uint64_t sbb = (kid == GPU_NC_K_GEMV_Q4K_FAST || kid == GPU_NC_K_GEMM_Q4K_FAST) ? 144u
                                   : (kid == GPU_NC_K_GEMV_Q5K_FAST || kid == GPU_NC_K_GEMM_Q5K_FAST) ? 176u : 210u;
                hspan[0] = (uint64_t)no * (uint64_t)(ni / 256) * sbb;
                hspan[1] = (uint64_t)tt * (uint64_t)ni * 4u;
                hspan[2] = (uint64_t)tt * (uint64_t)no * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_IQ3XXS_W1_FAST: case GPU_NC_K_IQ3S_W1_FAST: {
            const int64_t lat = *(const int32_t *)args[4], nff = *(const int32_t *)args[5], nt = *(const int32_t *)args[6];
            if (lat > 0 && nff > 0 && nt > 0 && (lat % 256) == 0) {
                const uint64_t zrows = (uint64_t)(nt < 64 ? 64 : nt);
                hspan[0] = UINT64_MAX;
                hspan[1] = zrows * (uint64_t)(lat / 32) * 40u;
                hspan[2] = (uint64_t)nt * 16u;
                hspan[3] = (uint64_t)nt * (uint64_t)nff * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_IQ3XXS_W2_FAST: case GPU_NC_K_IQ3S_W2_FAST: {
            const int64_t nff = *(const int32_t *)args[4], lat = *(const int32_t *)args[5];
            const int64_t Ku  = *(const int32_t *)args[6], nt  = *(const int32_t *)args[7];
            if (nff > 0 && lat > 0 && Ku > 0 && nt > 0 && (nff % 256) == 0) {
                const uint64_t erows = (uint64_t)nt > (uint64_t)(64 * Ku) ? (uint64_t)nt : (uint64_t)(64 * Ku);
                hspan[0] = UINT64_MAX;
                hspan[1] = (uint64_t)nt * (uint64_t)(nff / 32) * 40u;
                hspan[2] = (uint64_t)nt * 16u;
                hspan[3] = erows * (uint64_t)lat * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_IQ3XXS_TC_W1: case GPU_NC_K_IQ3S_TC_W1: {
            const int64_t lat = *(const int32_t *)args[5], nff = *(const int32_t *)args[6], ntl = *(const int32_t *)args[7];
            if (lat > 0 && nff > 0 && ntl > 0 && (lat % 256) == 0) {
                const uint64_t nt = (g->moe_grp_tiles == ntl && g->moe_grp_tasks > 0)
                                  ? (uint64_t)g->moe_grp_tasks : (uint64_t)ntl * 16u;
                const uint64_t zrows = nt > 64u ? nt : 64u;
                hspan[0] = UINT64_MAX;
                hspan[1] = zrows * (uint64_t)(lat / 32) * 40u;
                hspan[2] = nt * 16u;
                hspan[3] = (uint64_t)ntl * 16u;
                hspan[4] = nt * (uint64_t)nff * 4u;
                exact_spans = true;
            }
            break;
        }
        case GPU_NC_K_IQ3XXS_TC_W2: case GPU_NC_K_IQ3S_TC_W2: {
            const int64_t nff = *(const int32_t *)args[5], lat = *(const int32_t *)args[6];
            const int64_t Ku  = *(const int32_t *)args[7], ntl = *(const int32_t *)args[8];
            if (nff > 0 && lat > 0 && Ku > 0 && ntl > 0 && (nff % 256) == 0) {
                const uint64_t nt = (g->moe_grp_tiles == ntl && g->moe_grp_tasks > 0)
                                  ? (uint64_t)g->moe_grp_tasks : (uint64_t)ntl * 16u;
                const uint64_t erows = nt > (uint64_t)(64 * Ku) ? nt : (uint64_t)(64 * Ku);
                hspan[0] = UINT64_MAX;
                hspan[1] = nt * (uint64_t)(nff / 32) * 40u;
                hspan[2] = nt * 16u;
                hspan[3] = (uint64_t)ntl * 16u;
                hspan[4] = erows * (uint64_t)lat * 4u;
                exact_spans = true;
            }
            if (g->moe_grp_tiles == ntl) g->moe_grp_tasks = g->moe_grp_tiles = 0;
            break;
        }
#endif
        default:
            break;
        }
    } else if (ok && !nc_launch_contract(g, kid, args, gx, gy, gz, bx, by, bz, smem, need, why, sizeof why)) {
        ok = false;
    } else if (ok) {
        for (int i = 0; a[i]; i++) hspan[i] = need[i];
        exact_spans = true;
    }
    if (ok && (ps.threadExecutionWidth != 32 || (NSUInteger)bx * by * bz > ps.maxTotalThreadsPerThreadgroup ||
               ps.staticThreadgroupMemoryLength + (((NSUInteger)smem + 15u) & ~(NSUInteger)15u) >
                   g->dev.maxThreadgroupMemoryLength)) {
        snprintf(why, sizeof why, "outside the device's limits (execution width %lu, %lu threads, %lu + %u bytes of "
                 "group memory against %lu)", (unsigned long)ps.threadExecutionWidth,
                 (unsigned long)ps.maxTotalThreadsPerThreadgroup, (unsigned long)ps.staticThreadgroupMemoryLength, smem,
                 (unsigned long)g->dev.maxThreadgroupMemoryLength);
        ok = false;
    }
    if (!ok && why[0]) fprintf(stderr, "gpu: NemoChonk kernel %s refused: %s\n", kname, why);
    if (ok && !g->cb) {
        g->cb = [[g->q commandBuffer] retain];
        g->enc_concurrent = g->fast_active;
        g->enc = g->enc_concurrent
               ? [[g->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] retain]
               : [[g->cb computeCommandEncoder] retain];
        ok = g->cb && g->enc;
        if (!ok) {
            [g->cb release];
            g->cb = nil;
            g->enc_concurrent = false;
            g->failed = true;
        }
    }
    nc_span cur_r[16], cur_w[8];
    int nr = 0, nw = 0;
    for (int i = 0; ok && a[i]; i++) {
        switch (a[i]) {
        case 'p': case 'n': case 'w': {
            const uint64_t h = *(const uint64_t *)args[i];
            if (h == 0) {
                if (a[i] == 'n' && need[i] <= g->zero.length) break;
                if (a[i] == 'n')
                    fprintf(stderr, "gpu: NemoChonk kernel %s: argument %d's zeroed stand-in holds %lu bytes, %llu "
                            "needed\n", kname, i, (unsigned long)g->zero.length, (unsigned long long)need[i]);
                else
                    fprintf(stderr, "gpu: NemoChonk kernel %s: argument %d is NULL\n", kname, i);
                ok = false;
                break;
            }
            id<MTLBuffer> b = nil; size_t off = 0;
            if (need[i] > SIZE_MAX || !nc_resolve(g, h, (size_t)need[i], &b, &off) || (off & 3u) != 0) {
                fprintf(stderr, "gpu: NemoChonk kernel %s: argument %d needs %llu bytes from its address, which no "
                        "live buffer holds (or not 4-aligned)\n", kname, i, (unsigned long long)need[i]);
                ok = false;
                break;
            }
            if (exact_spans) {
                const uint64_t rem = (uint64_t)(b.length - off);
                const uint64_t sp = (hspan[i] == UINT64_MAX || hspan[i] > rem) ? rem : (hspan[i] ? hspan[i] : 1u);
                if (a[i] == 'w') cur_w[nw++] = (nc_span){ h, h + sp };
                else             cur_r[nr++] = (nc_span){ h, h + sp };
            }
            break;
        }
        case 'e': case 'i': case 'f': case 'u': break;
        default: ok = false; break;
        }
    }
    if (ok && g->enc_concurrent) {
        bool emit_barrier = g->need_post_barrier || !exact_spans;
        for (int i = 0; !emit_barrier && i < nr; i++)
            for (int j = 0; !emit_barrier && j < g->n_conc_w; j++)
                if (cur_r[i].lo < g->conc_w[j].hi && g->conc_w[j].lo < cur_r[i].hi) emit_barrier = true;
        for (int i = 0; !emit_barrier && i < nw; i++) {
            for (int j = 0; !emit_barrier && j < g->n_conc_w; j++)
                if (cur_w[i].lo < g->conc_w[j].hi && g->conc_w[j].lo < cur_w[i].hi) emit_barrier = true;
            for (int j = 0; !emit_barrier && j < g->n_conc_r; j++)
                if (cur_w[i].lo < g->conc_r[j].hi && g->conc_r[j].lo < cur_w[i].hi) emit_barrier = true;
        }
        if (!emit_barrier && (g->n_conc_r + nr > 64 || g->n_conc_w + nw > 32)) emit_barrier = true;
        if (emit_barrier && (g->need_post_barrier || g->n_conc_r > 0 || g->n_conc_w > 0)) {
            [g->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            g->n_conc_r = g->n_conc_w = 0;
            g->need_post_barrier = false;
        }
        if (exact_spans) {
            for (int i = 0; i < nr; i++) g->conc_r[g->n_conc_r++] = cur_r[i];
            for (int i = 0; i < nw; i++) g->conc_w[g->n_conc_w++] = cur_w[i];
        } else {
            g->need_post_barrier = true;
        }
    }
    if (ok) [g->enc setComputePipelineState:ps];
    for (int i = 0; ok && a[i]; i++) {
        switch (a[i]) {
        case 'p': case 'n': case 'w': {
            const uint64_t h = *(const uint64_t *)args[i];
            if (h == 0) {
                [g->enc setBuffer:g->zero offset:0 atIndex:(NSUInteger)i];
                break;
            }
            id<MTLBuffer> b = nil; size_t off = 0;
            (void)nc_resolve(g, h, (size_t)need[i], &b, &off);
            [g->enc setBuffer:b offset:off atIndex:(NSUInteger)i];
            if (a[i] == 'w' && !g->dirty_all) {   // the span this launch writes, until the next drain
                uint64_t wlen = is_fast ? (uint64_t)(b.length - off) : (need[i] ? need[i] : 1);
                nc_mark_written(g, h, wlen);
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
void gpu_nc_submit(gpu_nc *g) {
    @autoreleasepool {
    if (!g) return;
    pthread_mutex_lock(&g->mu);
    if (g->cb && !g->cb_committed) {
        [g->enc endEncoding];
        [g->cb commit];
        g->cb_committed = true;
    }
    pthread_mutex_unlock(&g->mu);
    }
}
bool gpu_nc_has_async_streams(const gpu_nc *g) { (void)g; return false; }
bool gpu_nc_record_event(gpu_nc *g, int event_id, int stream_id) {
    (void)event_id; (void)stream_id;
    return g != NULL;
}
bool gpu_nc_stream_wait_event(gpu_nc *g, int stream_id, int event_id) {
    (void)stream_id; (void)event_id;
    return g != NULL;
}
bool gpu_nc_sync_event(gpu_nc *g, int event_id) {
    (void)event_id;
    return gpu_nc_sync(g);
}

bool gpu_head_readout_ok(const model_t *m) { (void)m; return false; }
float *gpu_head_fetch_full_row(model_t *m, int row) { (void)m; (void)row; return NULL; }
bool gpu_mtp_run_argmax(model_t *m, bool use_hid, int q0, const int32_t *tok,
                        int n, int pos, int vocab_cap, int *out_tok) {
    (void)m; (void)use_hid; (void)q0; (void)tok; (void)n; (void)pos; (void)vocab_cap; (void)out_tok;
    return false;
}
bool gpu_ink2_step_readout(gpu_ink2 *h, gpu_ink2_kv *kv, int p0,
                           const float *emb_row, float *logits, model_t *m) {
    (void)m;
    return gpu_ink2_step(h, kv, p0, emb_row, logits);
}
bool gpu_ink2_fetch_last_logits(gpu_ink2 *h, gpu_ink2_kv *kv, float *logits, int n_vocab) {
    (void)h; (void)kv; (void)logits; (void)n_vocab;
    return false;
}

bool gpu_spec_tree_ok(const model_t *m) { (void)m; return false; }
int  gpu_verify_max_rows(const model_t *m) { (void)m; return 16; }
bool gpu_kv_compact_tree(model_t *m, int pos_base, const int *idx, int n_keep) {
    (void)m; (void)pos_base; (void)idx; (void)n_keep;
    return true;
}

float gpu_moe_warm_share_frac(void) { return 0.0f; }
bool  gpu_nc_cc(const gpu_nc *g, int *maj_out, int *min_out) {
    (void)g; if (maj_out) *maj_out = 0; if (min_out) *min_out = 0; return false;
}
bool  gpu_nc_rans_decode_capsule(gpu_nc *g, const uint8_t *pkt_host_hdr, uint64_t d_pkt,
                                 size_t pkt_cap, size_t expect_raw_bytes,
                                 uint64_t d_dst_raw, int stream_id) {
    (void)g; (void)pkt_host_hdr; (void)d_pkt; (void)pkt_cap; (void)expect_raw_bytes;
    (void)d_dst_raw; (void)stream_id;
    return false;
}
bool  gpu_nc_matvec_sX_tiled(gpu_nc *g, uint64_t d_W, int wtype, uint64_t d_X, int x_stride,
                             uint64_t d_Y, int y_stride, int n_in, int n_out, int T,
                             float beta_dst, int stream_id) {
    (void)g; (void)d_W; (void)wtype; (void)d_X; (void)x_stride; (void)d_Y; (void)y_stride;
    (void)n_in; (void)n_out; (void)T; (void)beta_dst; (void)stream_id;
    return false;
}
float gpu_moe_warm_share_qstar(double pcie_gbs, double host_gbs) {
    if (!(pcie_gbs > 0.0 && host_gbs > 0.0)) return 0.20f;
    double q = pcie_gbs / (pcie_gbs + host_gbs);
    if (q < 0.05) q = 0.05;
    if (q > 0.85) q = 0.85;
    return (float)q;
}
bool  gpu_moe_warm_share_inject_fail(void) { return false; }
void  gpu_moe_warm_share_test_reset_seq(void) {}
unsigned long gpu_seg_graph_launches(const model_t *m) { (void)m; return 0; }

bool gpu_cuda_vmm_requested(void) { return false; }
bool gpu_cuda_vmm_granularity(size_t *gran_out) { if (gran_out) *gran_out = 0; return false; }
void gpu_cuda_vmm_test_reset_seq(void) {}
bool gpu_cuda_vmm_instance_info(const model_t *m, size_t *gran_out,
                                size_t *phys_bytes_out, size_t *va_bytes_out,
                                uint64_t *kc_va_out, uint64_t *moe_va_out) {
    (void)m;
    if (gran_out) *gran_out = 0;
    if (phys_bytes_out) *phys_bytes_out = 0;
    if (va_bytes_out) *va_bytes_out = 0;
    if (kc_va_out) *kc_va_out = 0;
    if (moe_va_out) *moe_va_out = 0;
    return false;
}
bool gpu_cuda_vmm_fit_estimate(const model_t *pm, int n_ctx, int gpu_layers,
                               bool mtp_bound, bool ring, int ring_rows,
                               const bool *is_swa, bool qsa_paged, bool kv_mapped,
                               bool v_shared, bool host_experts, bool has_lora,
                               const uint64_t *k_row_b, const uint64_t *v_row_b,
                               size_t *gran_out, uint64_t *phys_one_out,
                               uint64_t *va_one_out) {
    (void)pm; (void)n_ctx; (void)gpu_layers; (void)mtp_bound; (void)ring;
    (void)ring_rows; (void)is_swa; (void)qsa_paged; (void)kv_mapped;
    (void)v_shared; (void)host_experts; (void)has_lora;
    (void)k_row_b; (void)v_row_b;
    if (gran_out) *gran_out = 0;
    if (phys_one_out) *phys_one_out = 0;
    if (va_one_out) *va_one_out = 0;
    return false;
}
gpu_vmm_pool *gpu_nc_vmm_pool_create(gpu_nc *g, int n_pages, size_t *gran_out) {
    (void)g; (void)n_pages;
    if (gran_out) *gran_out = 0;
    return NULL;
}
void gpu_nc_vmm_pool_destroy(gpu_nc *g, gpu_vmm_pool *vp) { (void)g; (void)vp; }
bool gpu_nc_vmm_reserve_va(gpu_nc *g, gpu_vmm_pool *vp, size_t bytes, uint64_t *va_out) {
    (void)g; (void)vp; (void)bytes;
    if (va_out) *va_out = 0;
    return false;
}
void gpu_nc_vmm_free_va(gpu_nc *g, gpu_vmm_pool *vp, uint64_t va, size_t bytes) {
    (void)g; (void)vp; (void)va; (void)bytes;
}
int    gpu_nc_vmm_free_pages(const gpu_vmm_pool *vp) { (void)vp; return 0; }
size_t gpu_nc_vmm_phys_bytes(const gpu_vmm_pool *vp) { (void)vp; return 0; }
size_t gpu_nc_vmm_va_bytes(const gpu_vmm_pool *vp) { (void)vp; return 0; }
bool gpu_nc_vmm_map_range(gpu_nc *g, gpu_vmm_pool *vp, uint64_t va_base, int count,
                          int owner_kind, int slot_tag, int base_idx, int *out_page_ids) {
    (void)g; (void)vp; (void)va_base; (void)count; (void)owner_kind;
    (void)slot_tag; (void)base_idx; (void)out_page_ids;
    return false;
}
bool gpu_nc_vmm_unmap_range(gpu_nc *g, gpu_vmm_pool *vp, uint64_t va_base, int count,
                            int *page_ids, int expected_owner, int expected_slot) {
    (void)g; (void)vp; (void)va_base; (void)count; (void)page_ids;
    (void)expected_owner; (void)expected_slot;
    return false;
}
bool gpu_nc_vmm_check_invariants(const gpu_vmm_pool *vp, int *out_kv_pages, int *out_moe_pages) {
    (void)vp;
    if (out_kv_pages) *out_kv_pages = 0;
    if (out_moe_pages) *out_moe_pages = 0;
    return false;
}

// ---- DFlash2 parallel block-diffusion speculative drafting on Metal ---------

enum {
    DFLASH_MAX_LAYERS  = 8,
    DFLASH_MAX_TARGETS = 8,
    DFLASH_MAX_BLOCK   = 16,
    DFLASH_RING_CAP    = 2048,
    DFLASH_TOP_SHARDS  = 16,
    DFLASH_SEL_RANK    = 256
};

typedef struct {
    uint64_t in_norm, post_norm;
    uint64_t aconv_base, aconv_proj;
    uint64_t mconv_base, mconv_proj;
    uint64_t q_proj, k_proj, v_proj, o_proj;
    uint64_t q_norm, k_norm;
    uint64_t gate_proj, up_proj, down_proj;
} dflash_layer_offs;

typedef struct dflash_shared_weights {
    struct dflash_shared_weights *next;
    int      refs;
    dev_t    file_dev;
    ino_t    file_ino;
    uint64_t file_size;
    int64_t  file_mtime;
    dev_t    cfg_dev;
    ino_t    cfg_ino;
    uint64_t cfg_size;
    int64_t  cfg_mtime;
    id<MTLDevice> dev;
    id<MTLBuffer> wbuf;
    size_t   payload_bytes;
    int      hidden_size, intermediate_size, n_layers;
    int      n_head, n_kv, head_dim, vocab_size;
    int      block_size, mask_token_id, n_targets;
    int      target_ids[DFLASH_MAX_TARGETS];
    bool     is_causal, softcap_after;
    float    rms_eps, rope_theta, softcap;
    uint64_t fc_w, hidden_norm_w, final_norm_w;
    uint64_t sel_proj_w, pred_cb_w, succ_cb_w;
    bool     has_mask_emb;
    uint64_t mask_emb_w;
    dflash_layer_offs ly[DFLASH_MAX_LAYERS];
} dflash_shared_weights;

struct dflash_rt {
    dflash_shared_weights *sw;
    model_t               *target;
    gpu_t                 *g;
    bool                   owns_g;
    gpu_ink2              *ink_h;
    gpu_ink2_kv           *ink_kv;
    int                    valid_vocab;
    int                    logit_stride;
    int                    kv_pos;
    int                    ring_lo;
    int                    feat_lo;
    int                    feat_hi;
    int                    commit_cap;
    id<MTLComputePipelineState> p_cap, p_gather, p_rms, p_conv;
    id<MTLComputePipelineState> p_ctx_kv, p_qkv_prep, p_attn;
    id<MTLComputePipelineState> p_top16, p_select;
    id<MTLBuffer> feat_ring;     // [2048, n_targets * H] float
    id<MTLBuffer> k_ring;        // [n_layers, 2048, n_kv * 128] half
    id<MTLBuffer> v_ring;        // [n_layers, 2048, n_kv * 128] half
    id<MTLBuffer> ctx_feat;      // [commit_cap, n_targets * H] float
    id<MTLBuffer> ctx_proj;      // [commit_cap, H] float
    id<MTLBuffer> ctx_h;         // [commit_cap, H] float
    id<MTLBuffer> ctx_k;         // [commit_cap, n_kv * 128] float
    id<MTLBuffer> ctx_v;         // [commit_cap, n_kv * 128] float
    id<MTLBuffer> blk_h[2];      // [block_size, H] float
    id<MTLBuffer> blk_norm;      // [block_size, H] float
    id<MTLBuffer> blk_conv;      // [block_size, H] float
    id<MTLBuffer> blk_res;       // [block_size, H] float
    id<MTLBuffer> blk_dyn;       // [block_size, 4 * (H / 16)] float
    id<MTLBuffer> blk_q;         // [block_size, n_head * 128] float
    id<MTLBuffer> blk_k;         // [block_size, n_kv * 128] float
    id<MTLBuffer> blk_v;         // [block_size, n_kv * 128] float
    id<MTLBuffer> blk_attn;      // [block_size, n_head * 128] float
    id<MTLBuffer> blk_gate;      // [block_size, intermediate_size] float
    id<MTLBuffer> blk_up;        // [block_size, intermediate_size] float
    id<MTLBuffer> final_h;       // [block_size - 1, H] float
    id<MTLBuffer> sel_h;         // [block_size - 1, 256] float
    id<MTLBuffer> unary_logits;  // [block_size - 1, logit_stride] float
    id<MTLBuffer> part_val;      // [block_size - 1, 16 * 16] float
    id<MTLBuffer> part_id;       // [block_size - 1, 16 * 16] int32
    id<MTLBuffer> out_toks;      // [block_size] int32
    float        *mask_emb_host; // [H] cached mask token embedding
    bool          mask_emb_ready;
};

static pthread_mutex_t g_dflash_mu = PTHREAD_MUTEX_INITIALIZER;
static dflash_shared_weights *g_dflash_cache = NULL;

static bool dflash_resolve_files(const char *path, char *cfg_out, size_t cfg_cap,
                                 char *st_out, size_t st_cap) {
    if (!path || !*path) return false;
    plat_stat_t st;
    if (plat_stat(path, &st) != 0) return false;
    if (S_ISDIR(st.st_mode)) {
        size_t n = strlen(path);
        while (n > 1 && path[n - 1] == '/') n--;
        if ((size_t)snprintf(cfg_out, cfg_cap, "%.*s/config.json", (int)n, path) >= cfg_cap) return false;
        if ((size_t)snprintf(st_out, st_cap, "%.*s/model.safetensors", (int)n, path) >= st_cap) return false;
        return plat_file_readable(cfg_out) && plat_file_readable(st_out);
    }
    const char *slash = strrchr(path, '/');
    const char *ext   = strrchr(path, '.');
    if (!ext || strcmp(ext, ".safetensors") != 0) return false;
    if (slash) {
        int dn = (int)(slash - path);
        if (dn == 0) dn = 1;
        if ((size_t)snprintf(cfg_out, cfg_cap, "%.*s/config.json", dn, path) >= cfg_cap) return false;
    } else {
        if ((size_t)snprintf(cfg_out, cfg_cap, "config.json") >= cfg_cap) return false;
    }
    if ((size_t)snprintf(st_out, st_cap, "%s", path) >= st_cap) return false;
    return plat_file_readable(cfg_out) && plat_file_readable(st_out);
}

static char *dflash_slurp_small(const char *path, size_t max_bytes, size_t *len_out) {
    int fd = plat_open(path, O_RDONLY, 0);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0 || (size_t)st.st_size > max_bytes) {
        close(fd);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    char *buf = malloc(sz + 1);
    if (!buf) { close(fd); return NULL; }
    size_t got = 0;
    while (got < sz) {
        ssize_t r = read(fd, buf + got, sz - got);
        if (r <= 0) { free(buf); close(fd); return NULL; }
        got += (size_t)r;
    }
    close(fd);
    buf[sz] = '\0';
    if (len_out) *len_out = sz;
    return buf;
}

bool dflash_is_checkpoint_path(const char *path) {
    char cfg[4096], stf[4096];
    if (!dflash_resolve_files(path, cfg, sizeof cfg, stf, sizeof stf)) return false;
    char *txt = dflash_slurp_small(cfg, 1024 * 1024, NULL);
    if (!txt) return false;
    bool ok = strstr(txt, "DFlash2DraftModel") != NULL;
    free(txt);
    return ok;
}

static const char *df_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *df_skip_str(const char *p, const char *end) {
    if (p >= end || *p != '"') return end;
    p++;
    while (p < end) {
        if (*p == '\\') { p += 2; continue; }
        if (*p == '"') return p + 1;
        p++;
    }
    return end;
}

static const char *df_skip_val(const char *p, const char *end) {
    p = df_skip_ws(p, end);
    if (p >= end) return end;
    if (*p == '"') return df_skip_str(p, end);
    if (*p == '{' || *p == '[') {
        char open_c = *p, close_c = (*p == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') { p = df_skip_str(p, end); continue; }
            if (*p == open_c) depth++;
            else if (*p == close_c) depth--;
            p++;
        }
        return p;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n')
        p++;
    return p;
}

// Find a direct member `key` inside a JSON object starting at `obj` ('{').
static const char *df_obj_get(const char *obj, const char *end, const char *key) {
    const char *p = df_skip_ws(obj, end);
    if (p >= end || *p != '{') return NULL;
    p++;
    size_t klen = strlen(key);
    for (;;) {
        p = df_skip_ws(p, end);
        if (p >= end || *p == '}') return NULL;
        if (*p != '"') return NULL;
        const char *ks = p + 1;
        const char *ke = df_skip_str(p, end);
        if (ke >= end) return NULL;
        size_t slen = (size_t)(ke - 1 - ks);
        p = df_skip_ws(ke, end);
        if (p >= end || *p != ':') return NULL;
        p = df_skip_ws(p + 1, end);
        if (slen == klen && memcmp(ks, key, klen) == 0) return p;
        p = df_skip_val(p, end);
        p = df_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
}

static bool df_read_int(const char *obj, const char *end, const char *key, int *out) {
    const char *v = df_obj_get(obj, end, key);
    if (!v || v >= end || (*v != '-' && (*v < '0' || *v > '9'))) return false;
    char *ep = NULL;
    long x = strtol(v, &ep, 10);
    if (ep == v || x < -2147483647L || x > 2147483647L) return false;
    *out = (int)x;
    return true;
}

static bool df_read_float(const char *obj, const char *end, const char *key, float *out) {
    const char *v = df_obj_get(obj, end, key);
    if (!v || v >= end || (*v != '-' && *v != '+' && (*v < '0' || *v > '9'))) return false;
    char *ep = NULL;
    double x = strtod(v, &ep);
    if (ep == v || !fp_finite_f64(x)) return false;
    *out = (float)x;
    return true;
}

static bool df_read_bool(const char *obj, const char *end, const char *key, bool *out) {
    const char *v = df_obj_get(obj, end, key);
    if (!v) return false;
    if ((size_t)(end - v) >= 4 && memcmp(v, "true", 4) == 0) { *out = true; return true; }
    if ((size_t)(end - v) >= 5 && memcmp(v, "false", 5) == 0) { *out = false; return true; }
    return false;
}

static bool df_parse_config(const char *cfg_path, dflash_shared_weights *sw) {
    size_t len = 0;
    char *txt = dflash_slurp_small(cfg_path, 1024 * 1024, &len);
    if (!txt) return false;
    const char *end = txt + len;
    bool ok = false;
    if (!df_read_int(txt, end, "hidden_size", &sw->hidden_size) ||
        !df_read_int(txt, end, "intermediate_size", &sw->intermediate_size) ||
        !df_read_int(txt, end, "num_hidden_layers", &sw->n_layers) ||
        !df_read_int(txt, end, "num_attention_heads", &sw->n_head) ||
        !df_read_int(txt, end, "num_key_value_heads", &sw->n_kv) ||
        !df_read_int(txt, end, "vocab_size", &sw->vocab_size) ||
        !df_read_float(txt, end, "rms_norm_eps", &sw->rms_eps))
        goto done;
    if (!df_read_int(txt, end, "head_dim", &sw->head_dim))
        sw->head_dim = sw->n_head > 0 ? sw->hidden_size / sw->n_head : 0;
    sw->is_causal = true;
    (void)df_read_bool(txt, end, "is_causal", &sw->is_causal);
    if (!df_read_float(txt, end, "rope_theta", &sw->rope_theta)) {
        const char *rp = df_obj_get(txt, end, "rope_parameters");
        if (!rp) rp = df_obj_get(txt, end, "rope_scaling");
        if (!rp || !df_read_float(rp, end, "rope_theta", &sw->rope_theta))
            goto done;
    }
    const char *dfc = df_obj_get(txt, end, "dflash_config");
    if (!dfc) goto done;
    if (!df_read_int(dfc, end, "block_size", &sw->block_size))
        if (!df_read_int(txt, end, "block_size", &sw->block_size))
            goto done;
    if (!df_read_int(dfc, end, "mask_token_id", &sw->mask_token_id)) goto done;
    int conv_k = 2, conv_g = 16, sel_r = 256, sel_k = 16;
    (void)df_read_int(dfc, end, "conv_kernel_size", &conv_k);
    (void)df_read_int(dfc, end, "conv_group_size", &conv_g);
    (void)df_read_int(dfc, end, "selector_rank", &sel_r);
    (void)df_read_int(dfc, end, "selector_top_k", &sel_k);
    if (conv_k != 2 || conv_g != 16 || sel_r != 256 || sel_k != 16) goto done;

    sw->softcap = 0.0f;
    (void)df_read_float(dfc, end, "final_logit_softcapping", &sw->softcap);
    sw->softcap_after = false;
    const char *scm = df_obj_get(dfc, end, "selector_softcap_mode");
    if (scm && *scm == '"') {
        const char *se = df_skip_str(scm, end);
        size_t sl = se > scm + 1 ? (size_t)(se - 1 - (scm + 1)) : 0;
        if (sl == 16 && memcmp(scm + 1, "after_correction", 16) == 0)
            sw->softcap_after = true;
    }

    const char *arr = df_obj_get(dfc, end, "target_layer_ids");
    if (!arr || *arr != '[') goto done;
    const char *p = arr + 1;
    sw->n_targets = 0;
    for (;;) {
        p = df_skip_ws(p, end);
        if (p >= end) goto done;
        if (*p == ']') break;
        if (sw->n_targets >= DFLASH_MAX_TARGETS) goto done;
        char *ep = NULL;
        long tid = strtol(p, &ep, 10);
        if (ep == p || tid < 0 || tid > 4096) goto done;
        if (sw->n_targets > 0 && (int)tid <= sw->target_ids[sw->n_targets - 1]) goto done;
        sw->target_ids[sw->n_targets++] = (int)tid;
        p = df_skip_ws(ep, end);
        if (p < end && *p == ',') p++;
    }
    ok = (sw->hidden_size >= 256 && (sw->hidden_size % 64) == 0 &&
          sw->intermediate_size >= 64 && (sw->intermediate_size % 64) == 0 &&
          sw->n_layers >= 1 && sw->n_layers <= DFLASH_MAX_LAYERS &&
          sw->head_dim == 128 && sw->n_head >= sw->n_kv && sw->n_kv >= 1 &&
          (sw->n_head % sw->n_kv) == 0 &&
          sw->block_size >= 2 && sw->block_size <= DFLASH_MAX_BLOCK &&
          sw->n_targets >= 1 && sw->vocab_size > 0 &&
          sw->rope_theta > 0.0f && sw->rms_eps > 0.0f);
done:
    free(txt);
    return ok;
}

static bool df_st_require_bf16(const char *hdr, const char *end, const char *name,
                               int ndims, const uint64_t dims[3],
                               uint64_t payload_bytes, uint64_t *off_out) {
    const char *obj = df_obj_get(hdr, end, name);
    if (!obj || *obj != '{') return false;
    const char *dt = df_obj_get(obj, end, "dtype");
    if (!dt || (size_t)(end - dt) < 6 || memcmp(dt, "\"BF16\"", 6) != 0) return false;
    const char *sh = df_obj_get(obj, end, "shape");
    if (!sh || *sh != '[') return false;
    const char *p = sh + 1;
    uint64_t elems = 1;
    for (int d = 0; d < ndims; d++) {
        p = df_skip_ws(p, end);
        char *ep = NULL;
        unsigned long long v = strtoull(p, &ep, 10);
        if (ep == p || (uint64_t)v != dims[d]) return false;
        elems *= dims[d];
        p = df_skip_ws(ep, end);
        if (d + 1 < ndims) {
            if (p >= end || *p != ',') return false;
            p++;
        }
    }
    p = df_skip_ws(p, end);
    if (p >= end || *p != ']') return false;
    const char *doff = df_obj_get(obj, end, "data_offsets");
    if (!doff || *doff != '[') return false;
    p = df_skip_ws(doff + 1, end);
    char *ep = NULL;
    uint64_t o0 = (uint64_t)strtoull(p, &ep, 10);
    if (ep == p) return false;
    p = df_skip_ws(ep, end);
    if (p >= end || *p != ',') return false;
    p = df_skip_ws(p + 1, end);
    uint64_t o1 = (uint64_t)strtoull(p, &ep, 10);
    if (ep == p) return false;
    if (o1 < o0 || (o1 - o0) != elems * 2ull || o1 > payload_bytes || (o0 & 15ull) != 0)
        return false;
    *off_out = o0;
    return true;
}

static dflash_shared_weights *dflash_weights_acquire(id<MTLDevice> dev,
                                                     const char *cfg_path,
                                                     const char *st_path) {
    plat_stat_t st, cst;
    if (plat_stat(st_path, &st) != 0 || st.st_size <= 16) return NULL;
    if (plat_stat(cfg_path, &cst) != 0 || cst.st_size <= 2) return NULL;
    pthread_mutex_lock(&g_dflash_mu);
    for (dflash_shared_weights *it = g_dflash_cache; it; it = it->next) {
        if (it->dev == dev &&
            it->file_dev == st.st_dev && it->file_ino == st.st_ino &&
            it->file_size == (uint64_t)st.st_size && it->file_mtime == (int64_t)st.st_mtime &&
            it->cfg_dev == cst.st_dev && it->cfg_ino == cst.st_ino &&
            it->cfg_size == (uint64_t)cst.st_size && it->cfg_mtime == (int64_t)cst.st_mtime) {
            it->refs++;
            pthread_mutex_unlock(&g_dflash_mu);
            return it;
        }
    }
    pthread_mutex_unlock(&g_dflash_mu);

    dflash_shared_weights *sw = calloc(1, sizeof(*sw));
    if (!sw) return NULL;
    if (!df_parse_config(cfg_path, sw)) {
        fprintf(stderr, "draft: unsupported or malformed DFlash2 config %s\n", cfg_path);
        free(sw);
        return NULL;
    }

    int fd = plat_open(st_path, O_RDONLY, 0);
    if (fd < 0) { free(sw); return NULL; }
    uint8_t h8[8];
    if (pread(fd, h8, 8, 0) != 8) { close(fd); free(sw); return NULL; }
    uint64_t hdr_len = (uint64_t)h8[0] | ((uint64_t)h8[1] << 8) | ((uint64_t)h8[2] << 16) |
                       ((uint64_t)h8[3] << 24) | ((uint64_t)h8[4] << 32) | ((uint64_t)h8[5] << 40) |
                       ((uint64_t)h8[6] << 48) | ((uint64_t)h8[7] << 56);
    uint64_t fsize = (uint64_t)st.st_size;
    if (hdr_len == 0 || hdr_len > (16ull << 20) || 8ull + hdr_len >= fsize) {
        close(fd); free(sw); return NULL;
    }
    uint64_t payload = fsize - (8ull + hdr_len);
    if (payload > (uint64_t)[dev maxBufferLength]) {
        fprintf(stderr, "draft: DFlash2 weights (%.2f GB) exceed Metal buffer limit\n",
                (double)payload / 1e9);
        close(fd); free(sw); return NULL;
    }
    uint64_t ram_avail = plat_ram_available_bytes();
    if (ram_avail > 0 && payload + (256ull << 20) > ram_avail) {
        fprintf(stderr, "draft: DFlash2 weights (%.2f GB) do not fit available memory (%.2f GB)\n",
                (double)payload / 1e9, (double)ram_avail / 1e9);
        close(fd); free(sw); return NULL;
    }

    char *hdr = malloc((size_t)hdr_len + 1);
    if (!hdr) { close(fd); free(sw); return NULL; }
    if (pread(fd, hdr, (size_t)hdr_len, 8) != (ssize_t)hdr_len) {
        free(hdr); close(fd); free(sw); return NULL;
    }
    hdr[hdr_len] = '\0';
    const char *hend = hdr + hdr_len;

    const uint64_t H   = (uint64_t)sw->hidden_size;
    const uint64_t F   = (uint64_t)sw->intermediate_size;
    const uint64_t Q   = (uint64_t)sw->n_head * 128ull;
    const uint64_t KV  = (uint64_t)sw->n_kv * 128ull;
    const uint64_t DYN = 4ull * (H / 16ull);
    const uint64_t V   = (uint64_t)sw->vocab_size;

    uint64_t d_fc[3]   = { H, (uint64_t)sw->n_targets * H, 0 };
    uint64_t d_h1[3]   = { H, 0, 0 };
    uint64_t d_sel[3]  = { DFLASH_SEL_RANK, H, 0 };
    uint64_t d_cb[3]   = { V, DFLASH_SEL_RANK, 0 };
    uint64_t d_conv[3] = { 2, 2, H };
    uint64_t d_cprj[3] = { DYN, H, 0 };
    uint64_t d_qp[3]   = { Q, H, 0 };
    uint64_t d_kvp[3]  = { KV, H, 0 };
    uint64_t d_op[3]   = { H, Q, 0 };
    uint64_t d_hd[3]   = { 128, 0, 0 };
    uint64_t d_gu[3]   = { F, H, 0 };
    uint64_t d_dn[3]   = { H, F, 0 };

    bool tok = df_st_require_bf16(hdr, hend, "fc.weight", 2, d_fc, payload, &sw->fc_w) &&
               df_st_require_bf16(hdr, hend, "hidden_norm.weight", 1, d_h1, payload, &sw->hidden_norm_w) &&
               df_st_require_bf16(hdr, hend, "norm.weight", 1, d_h1, payload, &sw->final_norm_w) &&
               df_st_require_bf16(hdr, hend, "candidate_selector.hidden_projection.weight", 2, d_sel, payload, &sw->sel_proj_w) &&
               df_st_require_bf16(hdr, hend, "candidate_selector.predecessor_codebook", 2, d_cb, payload, &sw->pred_cb_w) &&
               df_st_require_bf16(hdr, hend, "candidate_selector.successor_codebook", 2, d_cb, payload, &sw->succ_cb_w);
    sw->has_mask_emb = df_st_require_bf16(hdr, hend, "mask_embedding", 1, d_h1, payload, &sw->mask_emb_w) ||
                       df_st_require_bf16(hdr, hend, "mask_embedding.weight", 1, d_h1, payload, &sw->mask_emb_w);

    for (int l = 0; tok && l < sw->n_layers; l++) {
        char nm[128];
        dflash_layer_offs *lo = &sw->ly[l];
        snprintf(nm, sizeof nm, "layers.%d.input_layernorm.weight", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 1, d_h1, payload, &lo->in_norm);
        snprintf(nm, sizeof nm, "layers.%d.attention_conv.base_kernel", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 3, d_conv, payload, &lo->aconv_base);
        snprintf(nm, sizeof nm, "layers.%d.attention_conv.kernel_projection.weight", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 2, d_cprj, payload, &lo->aconv_proj);
        snprintf(nm, sizeof nm, "layers.%d.self_attn.q_proj.weight", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 2, d_qp, payload, &lo->q_proj);
        snprintf(nm, sizeof nm, "layers.%d.self_attn.k_proj.weight", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 2, d_kvp, payload, &lo->k_proj);
        snprintf(nm, sizeof nm, "layers.%d.self_attn.v_proj.weight", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 2, d_kvp, payload, &lo->v_proj);
        snprintf(nm, sizeof nm, "layers.%d.self_attn.q_norm.weight", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 1, d_hd, payload, &lo->q_norm);
        snprintf(nm, sizeof nm, "layers.%d.self_attn.k_norm.weight", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 1, d_hd, payload, &lo->k_norm);
        snprintf(nm, sizeof nm, "layers.%d.self_attn.o_proj.weight", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 2, d_op, payload, &lo->o_proj);
        snprintf(nm, sizeof nm, "layers.%d.post_attention_layernorm.weight", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 1, d_h1, payload, &lo->post_norm);
        snprintf(nm, sizeof nm, "layers.%d.mlp_conv.base_kernel", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 3, d_conv, payload, &lo->mconv_base);
        snprintf(nm, sizeof nm, "layers.%d.mlp_conv.kernel_projection.weight", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 2, d_cprj, payload, &lo->mconv_proj);
        snprintf(nm, sizeof nm, "layers.%d.mlp.gate_proj.weight", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 2, d_gu, payload, &lo->gate_proj);
        snprintf(nm, sizeof nm, "layers.%d.mlp.up_proj.weight", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 2, d_gu, payload, &lo->up_proj);
        snprintf(nm, sizeof nm, "layers.%d.mlp.down_proj.weight", l);
        tok = tok && df_st_require_bf16(hdr, hend, nm, 2, d_dn, payload, &lo->down_proj);
    }
    free(hdr);
    if (!tok) {
        fprintf(stderr, "draft: DFlash2 safetensors schema mismatch in %s\n", st_path);
        close(fd); free(sw); return NULL;
    }

    id<MTLBuffer> wbuf = [dev newBufferWithLength:(NSUInteger)payload options:MTLResourceStorageModeShared];
    if (!metal_buffer_ok(wbuf)) {
        release_buf(wbuf);
        close(fd); free(sw); return NULL;
    }
    uint8_t *dst = (uint8_t *)wbuf.contents;
    uint64_t done = 0, file_off = 8ull + hdr_len;
    while (done < payload) {
        size_t chunk = (payload - done) > (64ull << 20) ? (size_t)(64ull << 20) : (size_t)(payload - done);
        ssize_t r = pread(fd, dst + done, chunk, (off_t)(file_off + done));
        if (r <= 0) {
            release_buf(wbuf);
            close(fd); free(sw); return NULL;
        }
        done += (uint64_t)r;
    }
    close(fd);

    sw->refs          = 1;
    sw->file_dev      = st.st_dev;
    sw->file_ino      = st.st_ino;
    sw->file_size     = (uint64_t)st.st_size;
    sw->file_mtime    = (int64_t)st.st_mtime;
    sw->cfg_dev       = cst.st_dev;
    sw->cfg_ino       = cst.st_ino;
    sw->cfg_size      = (uint64_t)cst.st_size;
    sw->cfg_mtime     = (int64_t)cst.st_mtime;
    sw->dev           = [dev retain];
    sw->wbuf          = wbuf;
    sw->payload_bytes = (size_t)payload;

    pthread_mutex_lock(&g_dflash_mu);
    sw->next = g_dflash_cache;
    g_dflash_cache = sw;
    pthread_mutex_unlock(&g_dflash_mu);
    return sw;
}

static void dflash_weights_release(dflash_shared_weights *sw) {
    if (!sw) return;
    pthread_mutex_lock(&g_dflash_mu);
    if (--sw->refs > 0) {
        pthread_mutex_unlock(&g_dflash_mu);
        return;
    }
    dflash_shared_weights **pp = &g_dflash_cache;
    while (*pp) {
        if (*pp == sw) { *pp = sw->next; break; }
        pp = &(*pp)->next;
    }
    pthread_mutex_unlock(&g_dflash_mu);
    release_buf(sw->wbuf);
    if (sw->dev) [sw->dev release];
    free(sw);
}

static void dflash_enc_capture_raw(dflash_rt *df, id<MTLComputeCommandEncoder> e,
                                   id<MTLBuffer> src, NSUInteger src_off,
                                   int target_id, int pos, int n_rows, int src_stride) {
    if (!df || !df->sw || !df->p_cap || !df->feat_ring || !e || !src || n_rows <= 0) return;
    const dflash_shared_weights *sw = df->sw;
    int slot = -1;
    for (int s = 0; s < sw->n_targets; s++) {
        if (sw->target_ids[s] == target_id) { slot = s; break; }
    }
    if (slot < 0) return;
    bool is_first = true, is_last = true;
    for (int s = 0; s < sw->n_targets; s++) {
        if (sw->target_ids[s] < target_id) is_first = false;
        if (sw->target_ids[s] > target_id) is_last = false;
    }
    if (is_first) {
        if (pos <= 0) {
            dflash_reset(df);
        } else if (pos < df->feat_hi || pos < df->kv_pos) {
            dflash_rewind(df, pos);
        } else if (pos > df->feat_hi) {
            df->ring_lo = pos;
            df->kv_pos  = pos;
            df->feat_lo = pos;
            df->feat_hi = pos;
        }
    }
    int r_skip = n_rows > DFLASH_RING_CAP ? (n_rows - DFLASH_RING_CAP) : 0;
    int n_keep = n_rows - r_skip;
    int phys_flo = pos + n_rows - DFLASH_RING_CAP;
    if (phys_flo > df->feat_lo) df->feat_lo = phys_flo;
    struct { int H, n_slots, slot, pos, n_rows, src_stride, r_skip; } ca = {
        sw->hidden_size, sw->n_targets, slot, pos, n_rows, src_stride, r_skip
    };
    [e setComputePipelineState:df->p_cap];
    [e setBuffer:src offset:src_off atIndex:0];
    [e setBuffer:df->feat_ring offset:0 atIndex:1];
    [e setBytes:&ca length:sizeof ca atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((sw->hidden_size + 255) / 256), (NSUInteger)n_keep, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (is_last && pos + n_rows > df->feat_hi) df->feat_hi = pos + n_rows;
}

static void dflash_enc_model_capture(model_t *m, id<MTLComputeCommandEncoder> e,
                                     id<MTLBuffer> src, NSUInteger src_off,
                                     int layer_id, int pos, int n_rows, int src_stride) {
    if (!m || !m->dflash_tap) return;
    dflash_enc_capture_raw(m->dflash_tap, e, src, src_off, layer_id, pos, n_rows, src_stride);
}

static void dflash_ink2_detach(gpu_ink2_kv *kv) {
    if (!kv || !kv->dflash_tap) return;
    kv->dflash_tap->ink_kv = NULL;
    kv->dflash_tap->ink_h  = NULL;
    kv->dflash_tap = NULL;
}

static bool dflash_ink2_wants_final(const gpu_ink2_kv *kv) {
    if (!kv || !kv->dflash_tap || !kv->dflash_tap->sw) return false;
    const dflash_shared_weights *sw = kv->dflash_tap->sw;
    return sw->n_targets > 0 && sw->target_ids[sw->n_targets - 1] == kv->apps;
}

static void dflash_enc_ink2_capture(const gpu_ink2_kv *kv, id<MTLComputeCommandEncoder> ce,
                                    id<MTLBuffer> src, NSUInteger src_off,
                                    int H, int app_id, int pos, int n_rows) {
    if (!kv || !kv->dflash_tap) return;
    dflash_enc_capture_raw(kv->dflash_tap, ce, src, src_off, app_id, pos, n_rows, H);
}

static void dflash_free_rt(dflash_rt *df) {
    if (!df) return;
    @autoreleasepool {
    if (df->target && df->target->dflash_tap == df) df->target->dflash_tap = NULL;
    if (df->ink_kv && df->ink_kv->dflash_tap == df) df->ink_kv->dflash_tap = NULL;
    if (df->p_cap)      [df->p_cap release];
    if (df->p_gather)   [df->p_gather release];
    if (df->p_rms)      [df->p_rms release];
    if (df->p_conv)     [df->p_conv release];
    if (df->p_ctx_kv)   [df->p_ctx_kv release];
    if (df->p_qkv_prep) [df->p_qkv_prep release];
    if (df->p_attn)     [df->p_attn release];
    if (df->p_top16)    [df->p_top16 release];
    if (df->p_select)   [df->p_select release];
    release_buf(df->feat_ring);
    release_buf(df->k_ring);
    release_buf(df->v_ring);
    release_buf(df->ctx_feat);
    release_buf(df->ctx_proj);
    release_buf(df->ctx_h);
    release_buf(df->ctx_k);
    release_buf(df->ctx_v);
    release_buf(df->blk_h[0]);
    release_buf(df->blk_h[1]);
    release_buf(df->blk_norm);
    release_buf(df->blk_conv);
    release_buf(df->blk_res);
    release_buf(df->blk_dyn);
    release_buf(df->blk_q);
    release_buf(df->blk_k);
    release_buf(df->blk_v);
    release_buf(df->blk_attn);
    release_buf(df->blk_gate);
    release_buf(df->blk_up);
    release_buf(df->final_h);
    release_buf(df->sel_h);
    release_buf(df->unary_logits);
    release_buf(df->part_val);
    release_buf(df->part_id);
    release_buf(df->out_toks);
    free(df->mask_emb_host);
    if (df->owns_g && df->g) {
        gpu_release_state(df->g, 0); // gpu_release_state frees df->g
        df->g = NULL;
    }
    dflash_weights_release(df->sw);
    free(df);
    }
}

void dflash_model_free(model_t *m) {
    if (!m) return;
    if (m->dflash) {
        dflash_rt *df = m->dflash;
        m->dflash = NULL;
        dflash_free_rt(df);
    }
    if (m->dflash_tap) {
        dflash_rt *df = m->dflash_tap;
        m->dflash_tap = NULL;
        df->target = NULL;
        if (df->ink_kv && df->ink_kv->dflash_tap == df) df->ink_kv->dflash_tap = NULL;
        df->ink_kv = NULL;
        df->ink_h  = NULL;
    }
}

int dflash_max_k(const dflash_rt *df) {
    if (!df || !df->sw) return 15;
    int max_k = df->sw->block_size - 1;
    if (df->target && df->target->ink2 && max_k > 7) max_k = 7;
    if (max_k > 15) max_k = 15;
    return max_k < 1 ? 1 : max_k;
}

int dflash_default_k(const dflash_rt *df) {
    if (!df || !df->sw) return 4;
    const int max_k = dflash_max_k(df);
    // Calibrated for 0-ULP spec_exact verify: Qwen4 (256 experts, top-8) peaks
    // at k=5; Inkling-2 (32 experts, top-4, 4-column grouped verify pass) and
    // dense 30B targets peak at k=3 (4 verify rows). --draft-k overrides.
    if (df->target && df->target->qwen4_text_export)
        return max_k < 5 ? max_k : 5;
    if ((df->target && df->target->ink2) || df->sw->block_size > 8 ||
        (df->target && df->target->n_expert == 0 && df->sw->hidden_size >= 4096))
        return max_k < 3 ? max_k : 3;
    return max_k < 5 ? max_k : 5;
}

void dflash_reset(dflash_rt *df) {
    if (!df) return;
    df->kv_pos  = 0;
    df->ring_lo = 0;
    df->feat_lo = 0;
    df->feat_hi = 0;
}

void dflash_rewind(dflash_rt *df, int target_pos) {
    if (!df) return;
    if (target_pos <= 0) {
        dflash_reset(df);
        return;
    }
    if (target_pos < df->feat_lo) {
        df->feat_lo = target_pos;
        df->feat_hi = target_pos;
        df->ring_lo = target_pos;
        df->kv_pos  = target_pos;
        return;
    }
    if (target_pos < df->feat_hi) df->feat_hi = target_pos;
    if (target_pos < df->ring_lo) {
        df->ring_lo = target_pos;
        df->kv_pos  = target_pos;
    } else if (target_pos < df->kv_pos) {
        df->kv_pos = target_pos;
    }
}

void dflash_get_bounds(const dflash_rt *df, int *kv_pos, int *ring_lo,
                       int *feat_lo, int *feat_hi) {
    if (kv_pos)  *kv_pos  = df ? df->kv_pos  : 0;
    if (ring_lo) *ring_lo = df ? df->ring_lo : 0;
    if (feat_lo) *feat_lo = df ? df->feat_lo : 0;
    if (feat_hi) *feat_hi = df ? df->feat_hi : 0;
}

static bool dflash_ensure_commit_cap(dflash_rt *df, int need) {
    if (need <= df->commit_cap) return true;
    int cap = df->commit_cap > 0 ? df->commit_cap : 64;
    while (cap < need) cap *= 2;
    if (cap > DFLASH_RING_CAP) cap = DFLASH_RING_CAP;
    const dflash_shared_weights *sw = df->sw;
    id<MTLDevice> dev = df->g->dev;
    const size_t H  = (size_t)sw->hidden_size;
    const size_t KV = (size_t)sw->n_kv * 128u;
    id<MTLBuffer> cf = new_f32_scratch(dev, (size_t)cap * (size_t)sw->n_targets * H);
    id<MTLBuffer> cp = new_f32_scratch(dev, (size_t)cap * H);
    id<MTLBuffer> ch = new_f32_scratch(dev, (size_t)cap * H);
    id<MTLBuffer> ck = new_f32_scratch(dev, (size_t)cap * KV);
    id<MTLBuffer> cv = new_f32_scratch(dev, (size_t)cap * KV);
    if (!metal_buffer_ok(cf) || !metal_buffer_ok(cp) || !metal_buffer_ok(ch) ||
        !metal_buffer_ok(ck) || !metal_buffer_ok(cv)) {
        release_buf(cf); release_buf(cp); release_buf(ch); release_buf(ck); release_buf(cv);
        return false;
    }
    release_buf(df->ctx_feat); release_buf(df->ctx_proj); release_buf(df->ctx_h);
    release_buf(df->ctx_k); release_buf(df->ctx_v);
    df->ctx_feat   = cf;
    df->ctx_proj   = cp;
    df->ctx_h      = ch;
    df->ctx_k      = ck;
    df->ctx_v      = cv;
    df->commit_cap = cap;
    return true;
}

static bool dflash_enc_bf16_proj(dflash_rt *df, id<MTLComputeCommandEncoder> e,
                                 uint64_t w_off, int n_in, int n_out,
                                 id<MTLBuffer> x, NSUInteger x_off, int x_stride,
                                 id<MTLBuffer> y, NSUInteger y_off, int y_stride,
                                 int n_col) {
    gpu_t *g = df->g;
    id<MTLBuffer> wb = df->sw->wbuf;
    if (n_col >= 2 && metal_mm_on() && metal_mm_width_ok(T_BF16, n_in)) {
        bool small_n = n_col < 24;
        bool wide_n  = n_col >= 64;
        id<MTLComputePipelineState> mp = small_n ? g->p_mpp_mm16[T_BF16]
                                       : wide_n  ? g->p_mpp_mm128[T_BF16]
                                                 : g->p_mpp_mm[T_BF16];
        if (mp && enc_mpp_pack_xh(g, e, x, x_off, n_in, n_col, x_stride)) {
            mpp_mm_args ma = { n_in, n_out, n_col, w_off, 0, y_stride, 1.0f, 0 };
            [e setComputePipelineState:mp];
            [e setBuffer:wb offset:0 atIndex:0];
            [e setBuffer:g->xh offset:0 atIndex:1];
            [e setBuffer:y offset:y_off atIndex:2];
            [e setBytes:&ma length:sizeof ma atIndex:3];
            [e setBuffer:g->dummy offset:0 atIndex:4];
            [e setBuffer:g->xsc offset:0 atIndex:5];
            int tm = (small_n || wide_n) ? 32 : 64;
            int tn = small_n ? 16 : (wide_n ? 128 : 32);
            int nt = small_n ? 64 : 128;
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + tm - 1) / tm),
                                                (NSUInteger)((n_col + tn - 1) / tn), 1)
              threadsPerThreadgroup:MTLSizeMake((NSUInteger)nt, 1, 1)];
            if (g->xh_src == y) g->xh_src = nil;
            return true;
        }
    }
    if (n_col >= 2 && !g->conc_enc && metal_mm_on() && g->p_mm[T_BF16] &&
        metal_mm_width_ok(T_BF16, n_in) && metal_ensure_xsc(g, n_col)) {
        [e setComputePipelineState:g->p_colabsmax];
        [e setBuffer:x offset:x_off atIndex:0];
        [e setBuffer:g->xsc offset:0 atIndex:1];
        [e setBytes:&n_in length:sizeof n_in atIndex:2];
        [e setBytes:&x_stride length:sizeof x_stride atIndex:3];
        [e setBytes:&n_col length:sizeof n_col atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n_col, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        mm_args ma = { n_in, n_out, n_col, w_off, 0, x_stride, y_stride };
        [e setComputePipelineState:g->p_mm[T_BF16]];
        [e setBuffer:wb offset:0 atIndex:0];
        [e setBuffer:x offset:x_off atIndex:1];
        [e setBuffer:y offset:y_off atIndex:2];
        [e setBytes:&ma length:sizeof ma atIndex:3];
        [e setBuffer:g->dummy offset:0 atIndex:4];
        [e setBuffer:g->xsc offset:0 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + 63) / 64),
                                            (NSUInteger)((n_col + 31) / 32), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (g->xh_src == y) g->xh_src = nil;
        return true;
    }
    id<MTLComputePipelineState> mv = g->p_mvg[T_BF16] && (n_in & 3) == 0
                                   ? g->p_mvg[T_BF16] : g->p_mv[T_BF16];
    if (!mv) return false;
    int col_tile = n_col < 8 ? n_col : 8;
    mv_args ma = { n_in, n_out, w_off, 0, n_col, x_stride, y_stride, col_tile };
    [e setComputePipelineState:mv];
    [e setBuffer:wb offset:0 atIndex:0];
    [e setBuffer:x offset:x_off atIndex:1];
    [e setBuffer:y offset:y_off atIndex:2];
    [e setBytes:&ma length:sizeof ma atIndex:3];
    [e setBuffer:g->dummy offset:0 atIndex:4];
    int tg_rows = (mv == g->p_mvg[T_BF16]) ? (n_out >= 1024 ? 16 : 2) : 4;
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + tg_rows - 1) / tg_rows),
                                        (NSUInteger)((n_col + col_tile - 1) / col_tile), 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (g->xh_src == y) g->xh_src = nil;
    return true;
}

static void dflash_enc_rms(dflash_rt *df, id<MTLComputeCommandEncoder> e,
                           uint64_t w_off, id<MTLBuffer> x, int x_stride,
                           id<MTLBuffer> y, int y_stride, int H, int n_rows, float eps) {
    struct { int H, n_rows, x_stride, y_stride; float eps; uint64_t w_off; } ra = {
        H, n_rows, x_stride, y_stride, eps, w_off
    };
    [e setComputePipelineState:df->p_rms];
    [e setBuffer:df->sw->wbuf offset:0 atIndex:0];
    [e setBuffer:x offset:0 atIndex:1];
    [e setBuffer:y offset:0 atIndex:2];
    [e setBytes:&ra length:sizeof ra atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (df->g->xh_src == y) df->g->xh_src = nil;
}

static void dflash_enc_conv(dflash_rt *df, id<MTLComputeCommandEncoder> e,
                            uint64_t base_off, id<MTLBuffer> input, id<MTLBuffer> dynamic,
                            id<MTLBuffer> residual, id<MTLBuffer> output,
                            int H, int n_rows, bool finish) {
    struct { int H, n_rows, finish, pad0; uint64_t base_off; } ca = {
        H, n_rows, finish ? 1 : 0, 0, base_off
    };
    [e setComputePipelineState:df->p_conv];
    [e setBuffer:df->sw->wbuf offset:0 atIndex:0];
    [e setBuffer:input offset:0 atIndex:1];
    [e setBuffer:dynamic offset:0 atIndex:2];
    [e setBuffer:residual ? residual : df->g->dummy offset:0 atIndex:3];
    [e setBuffer:output offset:0 atIndex:4];
    [e setBytes:&ca length:sizeof ca atIndex:5];
    NSUInteger tot = (NSUInteger)n_rows * (NSUInteger)H;
    [e dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (df->g->xh_src == output) df->g->xh_src = nil;
}

static bool dflash_embed_token(dflash_rt *df, const model_t *target, int32_t id, float *dst) {
    const int H = df->sw->hidden_size;
    if (target->ink2) return model_inkling2_dflash_embed(target, id, dst);
    if (!target->tok_embd) return false;
    int64_t max_rows = target->tok_embd->ne[1];
    if (id < 0 || (int64_t)id >= max_rows) return false;
    size_t ers = ggml_row_size(target->tok_embd->type, H);
    dequant_row(target->tok_embd->type,
                (const uint8_t *)target->tok_embd->data + (size_t)id * ers, dst, H);
    float sc = target->tok_embd->scale * target->embd_scale;
    if (sc != 1.0f) {
        for (int i = 0; i < H; i++) dst[i] *= sc;
    }
    return true;
}

dflash_rt *dflash_load(const char *path, model_t *target, const model_params *mp) {
    @autoreleasepool {
    if (!path || !target || (mp && mp->gpu_mode == GPU_OFF)) return NULL;
    char cfg_path[4096], st_path[4096];
    if (!dflash_resolve_files(path, cfg_path, sizeof cfg_path, st_path, sizeof st_path))
        return NULL;
    if (target->dflash_tap) {
        fprintf(stderr, "draft: target already has a DFlash2 draft attached\n");
        return NULL;
    }

    gpu_t       *g      = NULL;
    bool         owns_g = false;
    gpu_ink2    *ink_h  = NULL;
    gpu_ink2_kv *ink_kv = NULL;
    int          target_max_id = 0;
    int          target_embed_rows = 0;
    int          valid_vocab = target->n_vocab;
    int          logit_stride = target->n_vocab;

    if (target->ink2) {
        void *gp = NULL, *kp = NULL;
        int n_app = 0, vfull = 0;
        float ieps = 0.0f;
        if (!model_inkling2_dflash_bind(target, &gp, &kp, &n_app, &vfull, &ieps)) {
            fprintf(stderr, "draft: Inkling-2 target must run resident on Metal for DFlash2 drafting\n");
            return NULL;
        }
        if (!model_inkling2_verify_enabled(target) && !model_inkling2_verify_enable(target)) {
            fprintf(stderr, "draft: Inkling-2 verify transaction could not be armed — ignoring --draft\n");
            return NULL;
        }
        ink_h  = (gpu_ink2 *)gp;
        ink_kv = (gpu_ink2_kv *)kp;
        target_max_id = n_app; // Inkling-2 allows post-final-norm slot == n_app (48)
        target_embed_rows = vfull;
        g = calloc(1, sizeof(*g));
        if (!g) return NULL;
        owns_g = true;
        g->dev   = [ink_h->dev retain];
        g->queue = [ink_h->q retain];
        g->dummy = [ink_h->dummy retain];
        if (metal_device_supports_mpp(g->dev)) {
            pthread_mutex_lock(&ink_h->lock);
            ink2_mtl_ensure_mpp_locked(ink_h);
            if (ink_h->mpp_lib) g->mpp_lib = [ink_h->mpp_lib retain];
            pthread_mutex_unlock(&ink_h->lock);
            if (!g->mpp_lib) {
                char mwhy[256] = "";
                g->mpp_lib = mpp_library(g->dev, mwhy, sizeof mwhy);
            }
        }
    } else if (target->qwen4_text_export && target->metal_products) {
        if (!q4_fast_eligible(target, 1, 0)) {
            fprintf(stderr, "draft: Qwen4 target fast Metal graph is ineligible — ignoring --draft\n");
            return NULL;
        }
        struct qwen4_fast_graph *q4 = q4_fast_get(target);
        if (!q4 || !q4->g || !model_spec_verify_ok(target)) {
            fprintf(stderr, "draft: Qwen4 target Metal graph is not active — ignoring --draft\n");
            return NULL;
        }
        g = q4->g;
        target_max_id = target->hyper_conn ? (target->n_layer - 2) : (target->n_layer - 1);
        target_embed_rows = target->tok_embd ? (int)target->tok_embd->ne[1] : target->n_vocab;
    } else if (target->gpu && target->gpu_layers >= target->n_layer &&
               !target->deepseek2 && !target->nemochonk && !target->hyper_conn &&
               model_spec_verify_ok(target)) {
        g = (gpu_t *)target->gpu;
        target_max_id = target->n_layer - 1;
        target_embed_rows = target->tok_embd ? (int)target->tok_embd->ne[1] : target->n_vocab;
    } else {
        fprintf(stderr, "draft: DFlash2 requires full Metal offload on the target model — ignoring --draft\n");
        return NULL;
    }

    dflash_shared_weights *sw = dflash_weights_acquire(g->dev, cfg_path, st_path);
    if (!sw) {
        if (owns_g) gpu_release_state(g, 0);
        return NULL;
    }
    if (sw->hidden_size != target->n_embd) {
        fprintf(stderr, "draft: DFlash2 hidden_size %d does not match target %d — ignoring --draft\n",
                sw->hidden_size, target->n_embd);
        dflash_weights_release(sw);
        if (owns_g) gpu_release_state(g, 0);
        return NULL;
    }
    if (abs(sw->vocab_size - target->n_vocab) > 2048) {
        fprintf(stderr, "draft: DFlash2 vocab_size %d does not match target %d — ignoring --draft\n",
                sw->vocab_size, target->n_vocab);
        dflash_weights_release(sw);
        if (owns_g) gpu_release_state(g, 0);
        return NULL;
    }
    if (!sw->has_mask_emb && (sw->mask_token_id < 0 || sw->mask_token_id >= target_embed_rows)) {
        fprintf(stderr, "draft: DFlash2 mask_token_id %d out of range [0, %d) — ignoring --draft\n",
                sw->mask_token_id, target_embed_rows);
        dflash_weights_release(sw);
        if (owns_g) gpu_release_state(g, 0);
        return NULL;
    }
    for (int s = 0; s < sw->n_targets; s++) {
        if (sw->target_ids[s] < 0 || sw->target_ids[s] > target_max_id) {
            fprintf(stderr, "draft: DFlash2 target_layer_id %d out of range [0, %d] — ignoring --draft\n",
                    sw->target_ids[s], target_max_id);
            dflash_weights_release(sw);
            if (owns_g) gpu_release_state(g, 0);
            return NULL;
        }
    }

    NSError *err = nil;
    id<MTLLibrary> lib = [g->dev newLibraryWithSource:[NSString stringWithUTF8String:k_metal_src]
                                              options:nil error:&err];
    if (!lib) {
        dflash_weights_release(sw);
        if (owns_g) gpu_release_state(g, 0);
        return NULL;
    }
    if (owns_g) {
        metal_make_pipelines(NULL, g, g->dev, lib);
    }

    dflash_rt *df = calloc(1, sizeof(*df));
    if (!df) {
        [lib release];
        dflash_weights_release(sw);
        if (owns_g) gpu_release_state(g, 0);
        return NULL;
    }
    df->sw           = sw;
    df->target       = target;
    df->g            = g;
    df->owns_g       = owns_g;
    df->ink_h        = ink_h;
    df->ink_kv       = ink_kv;
    df->valid_vocab  = valid_vocab < sw->vocab_size ? valid_vocab : sw->vocab_size;
    df->logit_stride = logit_stride;

    df->p_cap      = mk_pipeline(g->dev, lib, @"k_dflash_capture_slot");
    df->p_gather   = mk_pipeline(g->dev, lib, @"k_dflash_gather_feat");
    df->p_rms      = mk_pipeline(g->dev, lib, @"k_dflash_rmsnorm_bf16w");
    df->p_conv     = mk_pipeline(g->dev, lib, @"k_dflash_conv_phase");
    df->p_ctx_kv   = mk_pipeline(g->dev, lib, @"k_dflash_ctx_kv_store");
    df->p_qkv_prep = mk_pipeline(g->dev, lib, @"k_dflash_qkv_prep");
    df->p_attn     = mk_pipeline(g->dev, lib, @"k_dflash_attn");
    df->p_top16    = mk_pipeline(g->dev, lib, @"k_dflash_top16_part");
    df->p_select   = mk_pipeline(g->dev, lib, @"k_dflash_select_chain");
    [lib release];

    const size_t H   = (size_t)sw->hidden_size;
    const size_t F   = (size_t)sw->intermediate_size;
    const size_t B   = (size_t)sw->block_size;
    const size_t P   = B - 1u;
    const size_t Q   = (size_t)sw->n_head * 128u;
    const size_t KV  = (size_t)sw->n_kv * 128u;
    const size_t DYN = 4u * (H / 16u);
    const size_t kv_ring_bytes = (size_t)sw->n_layers * DFLASH_RING_CAP * KV * sizeof(uint16_t);

    df->feat_ring    = new_f32_scratch(g->dev, (size_t)DFLASH_RING_CAP * (size_t)sw->n_targets * H);
    df->k_ring       = [g->dev newBufferWithLength:kv_ring_bytes options:MTLResourceStorageModeShared];
    df->v_ring       = [g->dev newBufferWithLength:kv_ring_bytes options:MTLResourceStorageModeShared];
    df->blk_h[0]     = new_shared_buf(g->dev, B * H * sizeof(float));
    df->blk_h[1]     = new_f32_scratch(g->dev, B * H);
    df->blk_norm     = new_f32_scratch(g->dev, B * H);
    df->blk_conv     = new_f32_scratch(g->dev, B * H);
    df->blk_res      = new_f32_scratch(g->dev, B * H);
    df->blk_dyn      = new_f32_scratch(g->dev, B * DYN);
    df->blk_q        = new_f32_scratch(g->dev, B * Q);
    df->blk_k        = new_f32_scratch(g->dev, B * KV);
    df->blk_v        = new_f32_scratch(g->dev, B * KV);
    df->blk_attn     = new_f32_scratch(g->dev, B * Q);
    df->blk_gate     = new_f32_scratch(g->dev, B * F);
    df->blk_up       = new_f32_scratch(g->dev, B * F);
    df->final_h      = new_f32_scratch(g->dev, P * H);
    df->sel_h        = new_f32_scratch(g->dev, P * DFLASH_SEL_RANK);
    df->unary_logits = new_f32_scratch(g->dev, P * (size_t)df->logit_stride);
    df->part_val     = new_f32_scratch(g->dev, P * DFLASH_TOP_SHARDS * 16u);
    df->part_id      = new_shared_buf(g->dev, P * DFLASH_TOP_SHARDS * 16u * sizeof(int32_t));
    df->out_toks     = new_shared_buf(g->dev, B * sizeof(int32_t));
    df->mask_emb_host = malloc(sizeof(float) * H);

    bool ok = df->p_cap && df->p_gather && df->p_rms && df->p_conv &&
              df->p_ctx_kv && df->p_qkv_prep && df->p_attn &&
              df->p_top16 && df->p_select && df->mask_emb_host &&
              metal_buffer_ok(df->feat_ring) && metal_buffer_ok(df->k_ring) &&
              metal_buffer_ok(df->v_ring) && metal_buffer_ok(df->blk_h[0]) &&
              metal_buffer_ok(df->blk_h[1]) && metal_buffer_ok(df->blk_norm) &&
              metal_buffer_ok(df->blk_conv) && metal_buffer_ok(df->blk_res) &&
              metal_buffer_ok(df->blk_dyn) && metal_buffer_ok(df->blk_q) &&
              metal_buffer_ok(df->blk_k) && metal_buffer_ok(df->blk_v) &&
              metal_buffer_ok(df->blk_attn) && metal_buffer_ok(df->blk_gate) &&
              metal_buffer_ok(df->blk_up) && metal_buffer_ok(df->final_h) &&
              metal_buffer_ok(df->sel_h) && metal_buffer_ok(df->unary_logits) &&
              metal_buffer_ok(df->part_val) && metal_buffer_ok(df->part_id) &&
              metal_buffer_ok(df->out_toks) && dflash_ensure_commit_cap(df, 256);
    if (ok) {
        if (sw->has_mask_emb) {
            const uint16_t *mw = (const uint16_t *)((const uint8_t *)sw->wbuf.contents + sw->mask_emb_w);
            for (size_t i = 0; i < H; i++) {
                uint32_t bits = (uint32_t)mw[i] << 16;
                memcpy(&df->mask_emb_host[i], &bits, sizeof(float));
            }
            df->mask_emb_ready = true;
        } else {
            df->mask_emb_ready = dflash_embed_token(df, target, sw->mask_token_id, df->mask_emb_host);
            ok = df->mask_emb_ready;
        }
    }
    if (!ok) {
        dflash_free_rt(df);
        return NULL;
    }

    target->dflash_tap = df;
    if (ink_kv) ink_kv->dflash_tap = df;
    return df;
    }
}

static bool dflash_is_stop_tok(int tok, const int *s0, int n0, const int *s1, int n1) {
    for (int i = 0; i < n0; i++) if (s0[i] == tok) return true;
    for (int i = 0; i < n1; i++) if (s1[i] == tok) return true;
    return false;
}

int dflash_propose(dflash_rt *df, model_t *target, int32_t cur_tok, int cur_pos,
                   int k_cap, int lim, const int *stop_ids, int n_stop,
                   const int *req_stop_ids, int n_req_stop, bool ignore_eos,
                   int32_t *out_drafts) {
    @autoreleasepool {
    if (!df || !df->sw || !target || !out_drafts || k_cap <= 0 || cur_pos <= 0) return 0;
    const dflash_shared_weights *sw = df->sw;
    int max_p = sw->block_size - 1;
    if (target->ink2 && max_p > 7) max_p = 7; // Inkling-2 verify max width is 8 (1 + 7 drafts)
    if (max_p > k_cap) max_p = k_cap;
    if (cur_pos + 1 >= lim) return 0;
    if (max_p > lim - cur_pos - 1) max_p = lim - cur_pos - 1;
    if (max_p <= 0) return 0;

    // Require target features covering the uncommitted accepted span.
    if (df->feat_hi < cur_pos || df->feat_lo >= cur_pos) return 0;

    gpu_ink2 *lock_owner = df->ink_h ? df->ink_h : (gpu_ink2 *)target->metal_products;
    if (lock_owner) pthread_mutex_lock(&lock_owner->lock);

    const int H   = sw->hidden_size;
    const int F   = sw->intermediate_size;
    const int B   = max_p + 1;
    const int P   = max_p;
    const int Q   = sw->n_head * 128;
    const int KV  = sw->n_kv * 128;
    const int DYN = 4 * (H / 16);

    int commit_start = df->kv_pos;
    int min_window   = cur_pos > DFLASH_RING_CAP ? (cur_pos - DFLASH_RING_CAP) : 0;
    if (df->feat_lo > min_window) min_window = df->feat_lo;
    if (commit_start < min_window) commit_start = min_window;
    if (df->ring_lo < min_window) df->ring_lo = min_window;
    int commit_rows = cur_pos - commit_start;
    if (commit_rows > 0 && !dflash_ensure_commit_cap(df, commit_rows)) {
        if (lock_owner) pthread_mutex_unlock(&lock_owner->lock);
        return 0;
    }

    // Prepare input block [B, H]: row 0 = embed(cur_tok), rows 1..B-1 = embed(mask_token_id).
    float *hin = (float *)df->blk_h[0].contents;
    if (!dflash_embed_token(df, target, cur_tok, hin) || !df->mask_emb_ready) {
        if (lock_owner) pthread_mutex_unlock(&lock_owner->lock);
        return 0;
    }
    for (int r = 1; r < B; r++)
        memcpy(hin + (size_t)r * (size_t)H, df->mask_emb_host, sizeof(float) * (size_t)H);

    gpu_t *g = df->g;
    g->xh_src   = nil;
    g->conc_enc = true;

    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!cb || !e) {
        g->conc_enc = false;
        if (e) [e endEncoding];
        if (lock_owner) pthread_mutex_unlock(&lock_owner->lock);
        return 0;
    }

    bool ok = true;

    // 1. Commit uncommitted accepted target positions [commit_start .. cur_pos - 1] into draft KV ring.
    if (commit_rows > 0) {
        int feat_w = sw->n_targets * H;
        struct { int width, start_pos, n_rows, pad0; } ga = { feat_w, commit_start, commit_rows, 0 };
        [e setComputePipelineState:df->p_gather];
        [e setBuffer:df->feat_ring offset:0 atIndex:0];
        [e setBuffer:df->ctx_feat offset:0 atIndex:1];
        [e setBytes:&ga length:sizeof ga atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((feat_w + 255) / 256), (NSUInteger)commit_rows, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_mem_barrier(g, e);

        ok = dflash_enc_bf16_proj(df, e, sw->fc_w, feat_w, H,
                                  df->ctx_feat, 0, feat_w, df->ctx_proj, 0, H, commit_rows);
        if (ok) {
            enc_mem_barrier(g, e);
            dflash_enc_rms(df, e, sw->hidden_norm_w, df->ctx_proj, H, df->ctx_h, H, H, commit_rows, sw->rms_eps);
            enc_mem_barrier(g, e);
        }
        for (int l = 0; ok && l < sw->n_layers; l++) {
            const dflash_layer_offs *lo = &sw->ly[l];
            ok = dflash_enc_bf16_proj(df, e, lo->k_proj, H, KV, df->ctx_h, 0, H, df->ctx_k, 0, KV, commit_rows) &&
                 dflash_enc_bf16_proj(df, e, lo->v_proj, H, KV, df->ctx_h, 0, H, df->ctx_v, 0, KV, commit_rows);
            if (!ok) break;
            enc_mem_barrier(g, e);
            struct { int n_kv, n_rows, start_pos, layer; float eps, rope_theta; uint64_t knorm_off; } ka = {
                sw->n_kv, commit_rows, commit_start, l, sw->rms_eps, sw->rope_theta, lo->k_norm
            };
            [e setComputePipelineState:df->p_ctx_kv];
            [e setBuffer:sw->wbuf offset:0 atIndex:0];
            [e setBuffer:df->ctx_k offset:0 atIndex:1];
            [e setBuffer:df->ctx_v offset:0 atIndex:2];
            [e setBuffer:df->k_ring offset:0 atIndex:3];
            [e setBuffer:df->v_ring offset:0 atIndex:4];
            [e setBytes:&ka length:sizeof ka atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)sw->n_kv, (NSUInteger)commit_rows, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            enc_mem_barrier(g, e);
        }
    }

    // 2. Run 5-layer parallel block-diffusion transformer over B = 1 + P rows.
    for (int l = 0; ok && l < sw->n_layers; l++) {
        const dflash_layer_offs *lo = &sw->ly[l];
        id<MTLBuffer> h_cur  = df->blk_h[l & 1];
        id<MTLBuffer> h_next = df->blk_h[(l & 1) ^ 1];

        dflash_enc_rms(df, e, lo->in_norm, h_cur, H, df->blk_norm, H, H, B, sw->rms_eps);
        enc_mem_barrier(g, e);
        ok = dflash_enc_bf16_proj(df, e, lo->aconv_proj, H, DYN, df->blk_norm, 0, H, df->blk_dyn, 0, DYN, B);
        if (!ok) break;
        enc_mem_barrier(g, e);
        dflash_enc_conv(df, e, lo->aconv_base, df->blk_norm, df->blk_dyn, nil, df->blk_conv, H, B, false);
        enc_mem_barrier(g, e);

        ok = dflash_enc_bf16_proj(df, e, lo->q_proj, H, Q,  df->blk_conv, 0, H, df->blk_q, 0, Q,  B) &&
             dflash_enc_bf16_proj(df, e, lo->k_proj, H, KV, df->blk_conv, 0, H, df->blk_k, 0, KV, B) &&
             dflash_enc_bf16_proj(df, e, lo->v_proj, H, KV, df->blk_conv, 0, H, df->blk_v, 0, KV, B);
        if (!ok) break;
        enc_mem_barrier(g, e);

        struct { int n_head, n_kv, n_rows, cur_pos; float eps, rope_theta; uint64_t qnorm_off, knorm_off; } qa = {
            sw->n_head, sw->n_kv, B, cur_pos, sw->rms_eps, sw->rope_theta, lo->q_norm, lo->k_norm
        };
        [e setComputePipelineState:df->p_qkv_prep];
        [e setBuffer:sw->wbuf offset:0 atIndex:0];
        [e setBuffer:df->blk_q offset:0 atIndex:1];
        [e setBuffer:df->blk_k offset:0 atIndex:2];
        [e setBytes:&qa length:sizeof qa atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(sw->n_head + sw->n_kv), (NSUInteger)B, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_mem_barrier(g, e);

        struct { int n_head, n_kv, n_rows, cur_pos, ring_lo, layer, is_causal, pad0; } aa = {
            sw->n_head, sw->n_kv, B, cur_pos, df->ring_lo, l, sw->is_causal ? 1 : 0, 0
        };
        [e setComputePipelineState:df->p_attn];
        [e setBuffer:df->blk_q offset:0 atIndex:0];
        [e setBuffer:df->blk_k offset:0 atIndex:1];
        [e setBuffer:df->blk_v offset:0 atIndex:2];
        [e setBuffer:df->k_ring offset:0 atIndex:3];
        [e setBuffer:df->v_ring offset:0 atIndex:4];
        [e setBuffer:df->blk_attn offset:0 atIndex:5];
        [e setBytes:&aa length:sizeof aa atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)sw->n_head, (NSUInteger)B, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (g->xh_src == df->blk_attn) g->xh_src = nil;
        enc_mem_barrier(g, e);

        ok = dflash_enc_bf16_proj(df, e, lo->o_proj, Q, H, df->blk_attn, 0, Q, df->blk_norm, 0, H, B);
        if (!ok) break;
        enc_mem_barrier(g, e);
        dflash_enc_conv(df, e, lo->aconv_base, df->blk_norm, df->blk_dyn, h_cur, df->blk_res, H, B, true);
        enc_mem_barrier(g, e);

        dflash_enc_rms(df, e, lo->post_norm, df->blk_res, H, df->blk_norm, H, H, B, sw->rms_eps);
        enc_mem_barrier(g, e);
        ok = dflash_enc_bf16_proj(df, e, lo->mconv_proj, H, DYN, df->blk_norm, 0, H, df->blk_dyn, 0, DYN, B);
        if (!ok) break;
        enc_mem_barrier(g, e);
        dflash_enc_conv(df, e, lo->mconv_base, df->blk_norm, df->blk_dyn, nil, df->blk_conv, H, B, false);
        enc_mem_barrier(g, e);

        ok = dflash_enc_bf16_proj(df, e, lo->gate_proj, H, F, df->blk_conv, 0, H, df->blk_gate, 0, F, B) &&
             dflash_enc_bf16_proj(df, e, lo->up_proj,   H, F, df->blk_conv, 0, H, df->blk_up,   0, F, B);
        if (!ok) break;
        enc_mem_barrier(g, e);
        enc_elem(g, e, g->p_silu, df->blk_gate, 0, df->blk_up, 0, B * F);
        enc_mem_barrier(g, e);
        ok = dflash_enc_bf16_proj(df, e, lo->down_proj, F, H, df->blk_gate, 0, F, df->blk_norm, 0, H, B);
        if (!ok) break;
        enc_mem_barrier(g, e);
        dflash_enc_conv(df, e, lo->mconv_base, df->blk_norm, df->blk_dyn, df->blk_res, h_next, H, B, true);
        enc_mem_barrier(g, e);
    }

    // 3. Final norm over proposal rows 1..B-1 -> target LM head + selector projection -> top-16 + codebook chain.
    if (ok) {
        id<MTLBuffer> h_out = df->blk_h[sw->n_layers & 1];
        struct { int H, n_rows, x_stride, y_stride; float eps; uint64_t w_off; } fra = {
            H, P, H, H, sw->rms_eps, sw->final_norm_w
        };
        [e setComputePipelineState:df->p_rms];
        [e setBuffer:sw->wbuf offset:0 atIndex:0];
        [e setBuffer:h_out offset:(NSUInteger)H * sizeof(float) atIndex:1];
        [e setBuffer:df->final_h offset:0 atIndex:2];
        [e setBytes:&fra length:sizeof fra atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)P, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (g->xh_src == df->final_h) g->xh_src = nil;
        enc_mem_barrier(g, e);

        // Pre-pack final_h once into g->xh so target->output and sel_proj_w overlap concurrently!
        if (P >= 2 && metal_mm_on() && g->p_mpp_pack_xh)
            (void)enc_mpp_pack_xh(g, e, df->final_h, 0, H, P, H);

        if (target->ink2) {
            if (!df->ink_h || !df->ink_h->step) {
                ok = false;
            } else {
                const gpu_ink2_step_plan *IP = &df->ink_h->step->P;
                gpu_ink2 *ih = df->ink_h;
                int bs = ggml_block_size(IP->t_head);
                if (P >= 2 && P <= 16 && metal_mm_on() && ih->mpp_lib && ih->mpp_mm16[IP->t_head] &&
                    bs > 0 && (H % 64 == 0) && (H % bs == 0) &&
                    g->xh_src == df->final_h && g->xh && g->xsc) {
                    const ink2_mtl_tensor *wt = &ih->t[IP->i_head];
                    const ink2_mpp_mm_args ma = { H, IP->V, P, (uint64_t)wt->off, 0, df->logit_stride, 1.0f, 0 };
                    [e setComputePipelineState:ih->mpp_mm16[IP->t_head]];
                    [e setBuffer:wt->rows offset:0 atIndex:0];
                    [e setBuffer:g->xh offset:0 atIndex:1];
                    [e setBuffer:df->unary_logits offset:0 atIndex:2];
                    [e setBytes:&ma length:sizeof ma atIndex:3];
                    [e setBuffer:ih->dummy offset:0 atIndex:4];
                    [e setBuffer:g->xsc offset:0 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((IP->V + 31) / 32), 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    ok = ink2_mtl_lin(ih, e, IP->i_head, IP->t_head, H, IP->V, P,
                                      df->final_h, 0, H, df->unary_logits, 0, df->logit_stride, 1.0f, true, -1);
                }
            }
        } else {
            if (!(P >= 2 && enc_mm_tiles(g, e, target->output, df->final_h, 0, df->unary_logits, 0,
                                         H, target->n_vocab, nil, P, H, df->logit_stride))) {
                enc_mv_cols(g, e, target->output, df->final_h, 0, df->unary_logits, 0,
                            H, target->n_vocab, nil, P, H, df->logit_stride, true);
            }
            if (target->output->scale != 1.0f) {
                enc_mem_barrier(g, e);
                enc_scale_n(g, e, df->unary_logits, 0, target->n_vocab, target->output->scale, P, df->logit_stride);
            }
        }
    }

    if (ok) {
        ok = dflash_enc_bf16_proj(df, e, sw->sel_proj_w, H, DFLASH_SEL_RANK,
                                  df->final_h, 0, H, df->sel_h, 0, DFLASH_SEL_RANK, P);
    }
    if (ok) {
        enc_mem_barrier(g, e);
        struct {
            int n_prop, valid_vocab, logit_stride, n_shards;
            int anchor_tok, softcap_after, draft_vocab, pad0;
            float softcap, pad1;
            uint64_t pred_cb_off, succ_cb_off;
        } sa = {
            P, df->valid_vocab, df->logit_stride, DFLASH_TOP_SHARDS,
            (int)cur_tok, sw->softcap_after ? 1 : 0, sw->vocab_size, 0,
            sw->softcap, 0.0f,
            sw->pred_cb_w, sw->succ_cb_w
        };
        [e setComputePipelineState:df->p_top16];
        [e setBuffer:df->unary_logits offset:0 atIndex:0];
        [e setBuffer:df->part_val offset:0 atIndex:1];
        [e setBuffer:df->part_id offset:0 atIndex:2];
        [e setBytes:&sa length:sizeof sa atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)DFLASH_TOP_SHARDS, (NSUInteger)P, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_mem_barrier(g, e);

        [e setComputePipelineState:df->p_select];
        [e setBuffer:sw->wbuf offset:0 atIndex:0];
        [e setBuffer:df->part_val offset:0 atIndex:1];
        [e setBuffer:df->part_id offset:0 atIndex:2];
        [e setBuffer:df->sel_h offset:0 atIndex:3];
        [e setBuffer:df->out_toks offset:0 atIndex:4];
        [e setBytes:&sa length:sizeof sa atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    g->conc_enc = false;
    [e endEncoding];
    if (ok) {
        if (commit_rows > 0) {
            int phys_klo = cur_pos - DFLASH_RING_CAP;
            if (phys_klo > df->ring_lo) df->ring_lo = phys_klo;
        }
        if (df->ink_h) ink2_rset_commit(df->ink_h);
        [cb commit];
        [cb waitUntilCompleted];
        ok = (cb.status == MTLCommandBufferStatusCompleted && !metal_command_failed(cb));
        if (!ok && commit_rows > 0) {
            df->ring_lo = cur_pos;
            df->kv_pos  = cur_pos;
        }
    }
    if (ok && commit_rows > 0) df->kv_pos = cur_pos;
    if (lock_owner) pthread_mutex_unlock(&lock_owner->lock);
    if (!ok) return 0;

    const int32_t *raw_out = (const int32_t *)df->out_toks.contents;
    const float *ulog = (const float *)df->unary_logits.contents;
    const float conf_min = target->draft_conf_min;
    const bool pre_cap = (sw->softcap > 0.0f && !sw->softcap_after);
    int nd = 0;
    for (int p = 0; p < P; p++) {
        int32_t tok = raw_out[p];
        if (tok < 0 || tok >= target->n_vocab) break;
        if (!ignore_eos && dflash_is_stop_tok(tok, stop_ids, n_stop, req_stop_ids, n_req_stop))
            break;
        bool conf_ok = true;
        if (conf_min > 0.0f) {
            if (!ulog || df->valid_vocab <= 0 || tok >= df->valid_vocab ||
                fp_nan_f32(conf_min) || conf_min > 1.0f) {
                conf_ok = false;
            } else {
                const float *row = ulog + (size_t)p * (size_t)df->logit_stride;
                float zf = row[tok];
                if (!fp_finite_f32(zf)) {
                    conf_ok = false;
                } else {
                    if (pre_cap) zf = sw->softcap * tanhf(zf / sw->softcap);
                    const double z_tok = (double)zf;
                    const double inv_p = 1.0 / (double)conf_min;
                    double denom = 0.0;
                    for (int v = 0; v < df->valid_vocab; v++) {
                        float lv = row[v];
                        if (fp_nan_f32(lv)) { conf_ok = false; break; }
                        if (!fp_finite_f32(lv)) {
                            if (lv > 0.0f) { conf_ok = false; break; }
                            continue;
                        }
                        if (pre_cap) lv = sw->softcap * tanhf(lv / sw->softcap);
                        double d = (double)lv - z_tok;
                        if (d >= 88.0) { conf_ok = false; break; }
                        denom += exp(d);
                        if (denom > inv_p) { conf_ok = false; break; }
                    }
                    if (conf_ok) conf_ok = (denom <= inv_p);
                }
            }
        }
        if (nd > 0 && !conf_ok) break;
        out_drafts[nd++] = tok;
        if (conf_min > 0.0f && !conf_ok) break;
    }
    return nd;
    }
}
