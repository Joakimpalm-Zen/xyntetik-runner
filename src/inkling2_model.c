// R4.48.6: Inkling 2 Mini on Runner's normal path (see inkling2_model.h).
#include "inkling2_model.h"
#include "fitjson.h"
#include "inkling2.h"
#include "inkling2_ecache.h"
#include "inkling2_gguf.h"
#include "gpu.h"
#include "quants.h"
#include "compat.h"
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef RUNNER_GPU_METAL
#define INK2_DEV "Metal"
#define INK2_BACKEND "metal"
#define INK2_METAL 1
#define INK2_HAS_DEV 1
#define INK2_DEVICE_HELP "Metal requires macOS 15 or later; RUNNER_INKLING2_METAL=0 selects CPU"
#elif defined(RUNNER_GPU_CUDA)
#define INK2_DEV "CUDA"
#define INK2_BACKEND "cuda"
#define INK2_METAL 0
#define INK2_HAS_DEV 1
#define INK2_DEVICE_HELP "RUNNER_INKLING2_CUDA=0 selects CPU"
#else
#define INK2_DEV "CUDA"
#define INK2_BACKEND "cuda"
#define INK2_METAL 0
#define INK2_HAS_DEV 0
#define INK2_DEVICE_HELP "built without GPU offload"
#endif

static bool ink2_device_requested(void) {
#ifdef RUNNER_GPU_METAL
    if (__builtin_available(macOS 15.0, *)) {
        // Keep explicit settings during the transition to auto; retire the
        // override once existing deployments have migrated to --gpu off.
        const char *on = getenv("RUNNER_INKLING2_METAL");
        if (on && *on) return !strcmp(on, "1");
        const char *cuda = getenv("RUNNER_INKLING2_CUDA");
        return !cuda || strcmp(cuda, "1") != 0;
    }
    return false;
#elif defined(RUNNER_GPU_CUDA)
    const char *on = getenv("RUNNER_INKLING2_CUDA");
    if (on && *on) return !strcmp(on, "1");
    const char *metal = getenv("RUNNER_INKLING2_METAL");
    return !metal || strcmp(metal, "1") != 0;
#else
    return false;
#endif
}

static bool ink2_device_budget(int reserve_pct, size_t held, model_gpu_budget_info *out) {
#ifdef RUNNER_GPU_METAL
    size_t working_set;
    uint64_t ram = plat_ram_available_bytes();
    if (!gpu_max_working_set(&working_set) || !ram) return false;
    *out = (model_gpu_budget_info){0};
    out->driver_total = working_set;
    out->reserve_cap = (uint64_t)working_set * (100 - reserve_pct) / 100;
    uint64_t usable = ram < out->reserve_cap ? ram : out->reserve_cap;
    out->budget = usable > held ? usable - held : 0;
    return true;
#else
    return gpu_device_budget(reserve_pct, held, true, out);
#endif
}

typedef struct {
    ink2_dev_hdr hdr;   // FIRST: the device functions the engine calls through this instance (its views' and cache's dev)
    ink2g *g;
    ink2_shape s;
    ink2_weights inner, w;
    ink2_ecache *ec;
    ink2_cache c;
    bool cache_ok;
    float *rows;        // [n_batch][n_vocab]: the last chunk's rows (the keep path reads row b of the last forward)
    int rows_cap;       // rows the buffer holds
    int kept_from;      // the first position the buffer's row 0 is, for model_inkling2_row
    int kept_n;         // rows kept by the last keep_all forward
    // Stage 2a only. A bounded host journal, lazy and never allocated on a
    // public decode route. No extra VRAM in the device slot's fit table.
    bool verify_enabled;
    bool verify_broken;
    unsigned long verify_fast_commits;
    int verify_pos, verify_n;
    int32_t verify_ids[8];
    unsigned char *verify_save;
    unsigned char *mark_save;   // convolution histories at the last prompt boundary
    size_t verify_bytes, verify_used;
    int *last_sel;      // [n_app][T][n_used] expert selections from last backward
    int last_sel_n;     // element count of last_sel
    int n_threads;      // thread count configured at runtime init (when m->tp is NULL)
    size_t dense_bytes;   // float32 copies of the matrices (the projections, the head, the embedding): 0 on the fast route
    size_t small_bytes;   // the small tensors decoded to float32 on either route (norms, taps, queries, the router)
    size_t ec_budget;
    char route;           // 'F' the fast route, 'R' the reference (RUNNER_INKLING2_ROUTE=reference)
    bool act8;            // RUNNER_INKLING2_ACT8 active on the fast route
    bool last_ok;         // last model_inkling2_forward succeeded (distinguishes !want_logits from error)
    gpu_ink2 *gpu;        // R4.48.9: the weights on CUDA (the fast route's views, stored rows), or NULL
    const ink2_tensor **dev_of;   // [n_dev]: the view each device tensor holds, in gpu_ink2_put's order
    int n_dev;
    bool gpu_err;         // a device product failed: this instance refuses every forward from then on
    bool no_factor;       // TEST-ONLY (RUNNER_INKLING2_CUDA_TEST_NO_FACTOR=1): the device leaves out the expert factor
    int lin_fail_at;      // TEST-ONLY (RUNNER_INKLING2_CUDA_TEST_LIN_FAIL=k): the k-th device product fails; -1 none
    int n_lin;            // device products run so far (for lin_fail_at)
    long n_exp;           // G2b step 1: device expert-body calls run so far (one per application per forward)
    long exp_fail_at;     // TEST-ONLY (RUNNER_INKLING2_CUDA_TEST_EXP_FAIL=k): the k-th expert-body call fails; -1 none
    bool exp_on;          // this instance runs the expert body on the device (the hook is process-wide)
    char placed;          // the bind's decision: 'W' every view the device computes, 'M' the expert stacks on the
                          // host (--cpu-moe), 'C' the CPU; 0 when no bind was asked for
    size_t need;          // the weights' device bytes the fit counted for that placement
    // R4.48.59: the expert stacks the ladder left on the host (layer b's gate_up stack: bit b of lad[0][b >> 6], its
    // down stack: lad[1]) and their count; view_wanted keeps them there. Set by the fit that chose them, or copied
    // from the shared copy an instance joins
    uint64_t lad[2][4]; int lad_n;
    struct ink2_share *share;   // the file's shared device copy this instance holds a reference to
    gpu_ink2_kv *kv;      // G2b step 2a: this instance's K/V rings on the device (the host rings then freed), or NULL
    bool attn_on;         // this instance runs the attention core on the device
    long n_attn;          // device core calls run so far (one per application per forward)
    long attn_fail_at;    // TEST-ONLY (RUNNER_INKLING2_CUDA_TEST_ATTN_FAIL=k): the k-th device core call fails; -1 none
    bool block_on;        // G2b step 2b: this instance runs each attention block whole on the device
    bool seq_block;       // the current sequence's blocks run on the device (its K/V histories are the device's)
    long n_block_calls;   // device block calls run so far (one per application per forward)
    bool msg_on;          // D1a: this instance runs the loop's message steps on the device
    long n_msg_calls;     // device message steps run so far
    long msg_fail_at;     // TEST-ONLY (RUNNER_INKLING2_CUDA_TEST_MSG_FAIL=k): the k-th device message step fails; -1 none
    bool route_on;        // D1b: this instance runs the router on the device with the expert body
    long n_route;         // device router calls run so far
    // D1d.3b: the resident decode step (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_STEP=1), its post convolutions'
    // device copies (post_dev_newer: they are newer than the host's, a step ran last; the sync's staging)
    bool step_on;
    // R4.48.47 stage A (condition 2): the resident prompt is requested unless TEST-ONLY
    // RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV=1 keeps today's prompt route. Its own switch: the decode-step switch does not control it,
    // and the decode step's default is a separate pick the prompt path does not read
    bool prompt_req;
    // R4.48.47 stage A: the resident prompt on for this instance (its program at the fit's width prompt_T), its calls
    bool prompt_on;
    int prompt_T;
    long n_prompt;
    int min_piece;   // TEST-ONLY: the fewest positions a program call took
    long n_post_up;  // TEST-ONLY: the post histories' host-to-device syncs (post_sync up)
    bool post_host_newer;   // the host's histories are newer than the device's copies (a chunk ran on the host since)
    bool post_dev_newer;
    bool last_was_step;
    float *post_stage;
    long n_step;
    long n_step_try;      // steps attempted so far (for step_fail_at)
    long n_fwd_try;       // forwards attempted so far (TEST-ONLY RUNNER_INKLING2_TEST_FWD_FAIL)
    long step_fail_at;    // TEST-ONLY (RUNNER_INKLING2_CUDA_TEST_STEP_FAIL=k): the k-th step attempt fails; -1 none
    // a LoRA adapter's deltas on the device (dev_lora): on unless the handle has no delta kernels or the TEST-ONLY
    // host-delta control (RUNNER_TEST_INK2_HOST_DELTA=1) holds them on the host. This instance's own device copies,
    // one pair per adapted projection (keyed by its view), all of one adapter identity (lora_pairs_id, the model's
    // lora_id when they were made: a new one, or the adapter's release, drops them all), never the shared handle's
    // table; a pair that could not be made leaves that projection to the host for the identity. The deltas the
    // device added and the ones the host did, and the pairs' bytes, for the route record
    bool lora_on;
    bool lora_active;
    struct ink2_lora_pair_ent { const ink2_tensor *W; int rk, n_in, n_out; gpu_ink2_lora_pair *p; } *lora_pairs;
    int n_lora_pairs;
    uint64_t lora_pairs_id;
    size_t lora_pair_bytes;
    long n_lora_dev, n_lora_host, n_lora_pair_fail;
    bool kv_explicit;
    bool kv_auto_q8;
    bool kv_auto_step;
    // --train-gpu (Metal, the reference route; model_inkling2_train_gpu): the model whose training context runs the
    // products, the instance's own ops while it trains (lin only: the matrices the device holds are marked with this
    // instance), the backward's products (model_inkling2_train_dev), the placed matrices by address (the backward's
    // lookup; slot -1 once demoted) and the counts the record reads
    model_t *tm;
    ink2_dev_ops tops;
    ink2_train_dev tdev;
    struct ink2_tplace { uintptr_t addr; size_t bytes; int slot; const ink2_tensor *t; } *tplace;
    int n_tplace;
    const ink2_tensor **talias;   // views whose rows another placed view already holds (charged and counted once)
    int n_talias;
    const float **tseen;          // every matrix offered, by its rows: the unique count
    int n_tseen;
    long t_dev_out;         // outputs the device computed (rows: T * n_out a call; transposes: T * n_in)
    long t_guard;           // of those, the outputs the guard handed to the host (recomputed with the CPU's loop)
    long t_fallback;        // device calls that failed or could not be staged, each recomputed whole on the host
    int t_experts;          // the expert stacks: resident on the CPU (decoded on use), counted there
    size_t t_expert_bytes;
    // the expert products' device path (ink2_train_experts, model_inkling2_train_experts): the calls the device ran
    // and the ones the host did, the failures (one turns the device experts off for the run: t_exp_off)
    ink2_train_experts texp;
    bool t_exp_off;
    long t_exp_dev, t_exp_host, t_exp_fail;
    long t_exp_stage_at, t_exp_stage_n;   // TEST-ONLY RUNNER_TEST_INK2_TRAIN_EXP_STAGE_FAIL=k: the k-th call's staging fails
    model_t *cur_m;         // live model_t during model_inkling2_forward for optional GPU head readout
} ink2_rt;

static ink2_rt *rt_of(model_t *m) { return (ink2_rt *)m->ink2; }

// R4.48.9: a view's rows (a stack's experts one after another) and its factors
static int64_t view_rows(const ink2_tensor *t) { return t->ne[1] * t->ne[2] * t->ne[3]; }
// D1b: a view's bytes on the device and their source: the file's rows (t->q), or for a router its decoded float32 rows
// (t->data, no q; ink2g_each_view's last views), uploaded as F32
static const void *view_src(const ink2_tensor *t) { return t->q ? t->q : (const void *)t->data; }
static size_t view_row_bytes(const ink2_tensor *t) { return t->q ? t->q_row_bytes : sizeof(float) * (size_t)t->ne[0]; }
static int view_qtype(const ink2_tensor *t) { return t->q ? t->qtype : T_F32; }
// R4.48.37: a set of ggml types (bit t: type t) as "IQ3_S, IQ4_NL", in type order
static void type_list(uint64_t m, char *out, size_t n) {
    size_t o = 0;
    out[0] = 0;
    for (int ty = 0; ty < 64 && o + 1 < n; ty++)
        if (m >> ty & 1) {
            const int w = snprintf(out + o, n - o, "%s%s", o ? ", " : "", ggml_type_name(ty));
            o = w < 0 ? n : o + (size_t)w;
        }
}
static int view_scales(const ink2_tensor *t) { return t->q_scale ? (int)t->ne[2] : 0; }
typedef struct {
    ink2_rt *r; bool cpu_moe; size_t need; int n; int fail_at;
    int64_t max_in, max_out, max_out_body;   // max_out_body: the widest product but the head's (its vocabulary rows)
    bool attach;
    // R4.48.37: the product views the device holds (raw bytes) and those left on the host for their type (a type the
    // handle's products do not run, or a factor on a type that cannot apply it), their bytes, count, expert stacks and
    // types (bit t: ggml type t). The token embedding (never a product) and --cpu-moe's stacks are not counted here.
    size_t dev_raw, host_b; int host_n, host_exp; uint64_t host_types;
    uint64_t host_exp_types;   // the types of the expert stacks among them alone
    int exp_all;   // R4.48.41: every expert stack view the walk saw, on the device or not
    // R4.48.52: the layers with a stack on the host (bit b: layer b; such a layer's expert body runs on the CPU), and
    // the stacks among host_exp left there for their factor alone (a scaled stack in a type the body runs, not NVFP4)
    uint64_t host_exp_layers[4]; int host_scaled;
    int lad_n; size_t lad_b;   // R4.48.59: the stacks the ladder left on the host, and their raw bytes
} dev_walk;
// R4.48.52: a stack view's layer, from its name (model.layers.<b>.mlp.experts.*); -1 for any other view
static int exp_layer(const char *name) {
    int b = -1;
    return sscanf(name, "model.layers.%d.mlp.experts.", &b) == 1 && b >= 0 && b < 256 ? b : -1;
}
static int mask_count(const uint64_t m[4]) {
    int n = 0;
    for (int k = 0; k < 4; k++) n += __builtin_popcountll(m[k]);
    return n;
}
// what goes up is what the device computes (the second read's P1): a view the handle's products take (its type's
// kernel; a factor where its kernel applies it: NVFP4, and an IQ3_XXS expert stack), not the token embedding (read row
// by row on the host, never a product), and no expert stack under --cpu-moe. A view left on the host runs its products
// on the CPU.
// R4.48.56: TEST-ONLY RUNNER_INKLING2_CUDA_TEST_HOST_VIEWS, a comma list of name fragments (".mlp.experts." holds
// every expert stack, "model.layers.0.mlp.experts." one layer's): a view whose name contains one stays on the host, as
// a view with no device product does. The tests' host-only cases name what they hold, so they do not depend on which
// types the device happens not to run today
static bool test_host_view(const char *name) {
    const char *e = getenv("RUNNER_INKLING2_CUDA_TEST_HOST_VIEWS");
    while (e && *e) {
        const char *c = strchr(e, ',');
        const size_t n = c ? (size_t)(c - e) : strlen(e);
        char frag[128];
        if (n > 0 && n < sizeof frag) {
            memcpy(frag, e, n);
            frag[n] = 0;
            if (strstr(name, frag)) return true;
        }
        e = c ? c + 1 : NULL;
    }
    return false;
}
// R4.48.59: an expert stack view's layer and kind (0 gate_up_proj, 1 down_proj) from its name; -1 for any other view
static int stack_kind(const char *name, int *b) {
    int n = 0;
    if (sscanf(name, "model.layers.%d.mlp.experts.%n", b, &n) != 1 || !n || *b < 0 || *b >= 256) return -1;
    return !strncmp(name + n, "gate_up_proj", 12) ? 0 : !strncmp(name + n, "down_proj", 9) ? 1 : -1;
}
static bool lad_has(const ink2_rt *r, const char *name) {
    int b = -1;
    const int k = r && r->lad_n > 0 ? stack_kind(name, &b) : -1;
    return k >= 0 && ((r->lad[k][b >> 6] >> (b & 63)) & 1u);
}
static bool view_wanted(const ink2_rt *r, gpu_ink2 *h, bool cpu_moe, const ink2_tensor *t) {
    if (!strcmp(t->name, "model.embed_tokens.weight")) return false;
    if (test_host_view(t->name)) return false;
    if (cpu_moe && strstr(t->name, ".mlp.experts.")) return false;
    if (lad_has(r, t->name)) return false;   // R4.48.59: a stack the ladder left on the host
    // a view with per-expert factors goes up where its kernel applies them: NVFP4 as before; R4.48.39 stage 2, an
    // expert stack of a type whose segmented kernel has a scaled twin (IQ3_XXS). A scaled dense view stays on the
    // host: the dense products take no factor
    if (t->q_scale && t->qtype != T_NVFP4 &&
        !(strstr(t->name, ".mlp.experts.") && gpu_ink2_seg_scaled(h, view_qtype(t))))
        return false;
    // D1b: a router goes up whenever the handle has the device router, whatever this instance's TEST-ONLY NO_ROUTER
    // says (that switch is no part of the share key: every instance on one copy walks the same views)
    if (!t->q && !gpu_ink2_route_ok(h)) return false;
    // R4.48.39 stage 2: an expert stack goes up only when the expert body runs its type (its segmented kernel too). The
    // K rungs are dense products only (k_gemv_*), so a K-rung stack stays on the host instead of being refused there
    if (strstr(t->name, ".mlp.experts.")) return gpu_ink2_seg_runs(h, view_qtype(t));
    return gpu_ink2_runs(h, view_qtype(t));
}
static bool dev_wanted(const dev_walk *c, const ink2_tensor *t) { return view_wanted(c->r, c->r->gpu, c->cpu_moe, t); }
// R4.48.45 (R4.48.39's (b)): whether the resident step can run, ONE predicate for its setup (step_plan_make:
// placed, so from where the views are) and for what the fit and the bind charge for it (share_place, cuda_bind: not
// placed, so from view_wanted, the placement's own rule). The step needs the head on the device and no factor left
// out, and for every application its loop gates quantized (not act8) and on the device, its router F32 on the
// device, and both stacks on the device in a type with a bounded kernel (step_stack_type). The block's views are
// block_desc's, checked where the descriptor is built.
// the stack types the step's bounded expert kernels take (every expert stack type gpu_ink2_seg_runs supports)
static bool step_stack_type(int type) {
    return type == T_NVFP4 || type == T_BF16 || type == T_F32 || type == T_Q8_0 ||
           type == T_Q4_K || type == T_Q5_0 || type == T_IQ3_XXS || type == T_IQ3_S ||
           type == T_IQ4_NL || type == T_IQ4_XS;
}
static bool step_view_up(const ink2_rt *r, gpu_ink2 *h, const ink2_tensor *t, bool placed) {
    return t && (placed ? t->dev == r : view_wanted(r, h, false, t));
}
// R4.48.47 stage A (condition 1): ONE predicate, with a mode. STEP_DECODE is the resident decode step's; STEP_PROMPT
// (the resident prompt, T > 1) skips the stack test and nothing else: its expert stage is the T > 1 moe body (the
// segment tiles every stack type the device holds has), not the step's bounded T = 1 kernels
typedef enum { STEP_DECODE = 0, STEP_PROMPT = 1 } ink2_step_mode;
static bool step_plan_ok(const ink2_rt *r, gpu_ink2 *h, const ink2_step_plan *P, bool placed, ink2_step_mode mode) {
    if (!step_view_up(r, h, P->head, placed) || r->no_factor) return false;
    for (int a = 0; a < r->s.n_app; a++) {
        const ink2_step_app *A = &P->app[a];
        for (int rr = 0; A->loop && rr < 4; rr++)
            for (int u = 0; u < 3; u++) {
                const ink2_tensor *t = A->gate[rr][u];
                if (!t || !t->q || t->q_act8 || !step_view_up(r, h, t, placed)) return false;
            }
        if (!step_view_up(r, h, A->router, placed) || A->router->qtype != T_F32 || !step_view_up(r, h, A->t13, placed) ||
            !step_view_up(r, h, A->t2, placed))
            return false;
        if (mode == STEP_DECODE && (!step_stack_type(A->t13->qtype) || !step_stack_type(A->t2->qtype))) return false;
    }
    return true;
}
// the predicate before placement, from the file's own plan
static bool step_can_run(ink2_rt *r, gpu_ink2 *h, ink2_step_mode mode) {
    ink2_step_app *apps = calloc((size_t)r->s.n_app, sizeof *apps);
    ink2_step_plan P = { 0 };
    P.app = apps;
    const bool ok = apps && ink2_step_plan_build(&r->s, &r->w, &P) == INK2_OK && step_plan_ok(r, h, &P, false, mode);
    free(apps);
    return ok;
}
static pthread_once_t retired_step_warning_once = PTHREAD_ONCE_INIT;
static void warn_retired_step_switch(void) {
    fprintf(stderr, "note: RUNNER_INKLING2_CUDA_TEST_NO_STEP=1 selects per-op decode; "
                    "RUNNER_INKLING2_CUDA_TEST_STEP=0 is the current switch\n");
}
// Resident decode step (+ CUDA Graph on CUDA, 1-CB resident graph on Metal) is the default whenever all views run on
// the device; RUNNER_INKLING2_CUDA_TEST_STEP=0 (or legacy RUNNER_INKLING2_CUDA_TEST_NO_STEP=1) selects per-op decode.
static bool step_requested(void) {
    const char *retired = getenv("RUNNER_INKLING2_CUDA_TEST_NO_STEP");
    if (retired && !strcmp(retired, "1")) {
        pthread_once(&retired_step_warning_once, warn_retired_step_switch);
        return false;
    }
    const char *v = getenv("RUNNER_INKLING2_CUDA_TEST_STEP");
    if (v && *v) return strcmp(v, "0") != 0;
    static const char *const per_op_inj[] = {
        "RUNNER_INKLING2_CUDA_TEST_LIN_FAIL",
        "RUNNER_INKLING2_CUDA_TEST_EXP_FAIL",
        "RUNNER_INKLING2_CUDA_TEST_ATTN_FAIL",
        "RUNNER_INKLING2_CUDA_TEST_MSG_FAIL",
    };
    for (size_t k = 0; k < sizeof per_op_inj / sizeof *per_op_inj; k++) {
        const char *iv = getenv(per_op_inj[k]);
        if (iv && *iv) return false;
    }
    return true;
}
// R4.48.64.22.6: an Inkling CUDA switch's effective state for the share key, "1" (on, the default) or "0" (the value
// "0" turns it off), as src/cuda.c reads it when the handle binds
static const char *ink2_switch_state(const char *v) {   // v: the switch's getenv value
    return v && !strcmp(v, "0") ? "0" : "1";
}
// R4.48.47 stage A (condition 2): TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV=1, today's prompt route
static bool prompt_dev_requested(void) {
    const char *v = getenv("RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV");
    return !(v && !strcmp(v, "1"));
}
// R4.48.47 stage A: TEST-ONLY RUNNER_INKLING2_CUDA_TEST_PROMPT_T=N caps the resident prompt's program width at N (at
// least 4), so a chunk runs in pieces; 0 when unset. In the share key beside the other switches; not a user knob.
static int prompt_t_cap(void) {
    const char *v = getenv("RUNNER_INKLING2_CUDA_TEST_PROMPT_T");
    const int n = v && *v ? atoi(v) : 0;
    return n <= 0 ? 0 : n < 4 ? 4 : n;
}
// a device allocation's bytes as the driver takes them: large ones in 2 MiB pages, small ones 512-byte aligned
static size_t dev_alloc_bytes(size_t b) {
    const size_t g = b >= ((size_t)1 << 20) ? (size_t)2 << 20 : 512;
    return (b + g - 1) / g * g;
}
// R4.48.45: what the fit counts for the handle's reserved buffers ('dev buffers'): each buffer as the driver takes it
// (dev_alloc_bytes), as the weights are counted; one function, so a test reads the fit's own term. It was their sum
// as asked, 21.3 MB under what the 16 GB file's buffers take at 64K
static size_t fit_reserved_bytes(gpu_ink2 *h) {
    size_t c[64], b = 0;
    const int n = gpu_ink2_reserved_caps(h, c, 64);
    for (int k = 0; k < n; k++) b += dev_alloc_bytes(c[k]);
    return b;
}
static int dev_count(void *c_, const ink2_tensor *t) {
    dev_walk *c = c_;
    const size_t vb = view_row_bytes(t) * (size_t)view_rows(t);
    c->exp_all += strstr(t->name, ".mlp.experts.") != NULL;
    if (!dev_wanted(c, t)) {
        const bool expert = strstr(t->name, ".mlp.experts.") != NULL;
        if (expert && !c->cpu_moe && lad_has(c->r, t->name)) {   // R4.48.59: counted apart from the type's host views
            const int b = exp_layer(t->name);
            c->lad_n++; c->lad_b += vb;
            if (b >= 0) c->host_exp_layers[b >> 6] |= 1ull << (b & 63);
            return 0;
        }
        if (strcmp(t->name, "model.embed_tokens.weight") && !(c->cpu_moe && expert)) {
            const int ty = view_qtype(t);
            c->host_b += vb; c->host_n++; c->host_exp += expert;
            c->host_types |= 1ull << (ty >= 0 && ty < 64 ? ty : 63);
            if (expert) {
                c->host_exp_types |= 1ull << (ty >= 0 && ty < 64 ? ty : 63);
                const int b = exp_layer(t->name);
                if (b >= 0) c->host_exp_layers[b >> 6] |= 1ull << (b & 63);
                c->host_scaled += t->q_scale && ty != T_NVFP4 && gpu_ink2_seg_runs(c->r->gpu, ty);
            }
        }
        return 0;
    }
    c->dev_raw += vb;
    c->need += dev_alloc_bytes(vb);
    if (view_scales(t)) c->need += dev_alloc_bytes(sizeof(float) * (size_t)view_scales(t));
    if (t->ne[0] > c->max_in) c->max_in = t->ne[0];
    if (t->ne[1] > c->max_out) c->max_out = t->ne[1];   // a product's rows: at most one matrix's (one expert's)
    if (strcmp(t->name, "lm_head.weight") && t->ne[1] > c->max_out_body) c->max_out_body = t->ne[1];
    c->n++;
    return 0;
}
static int dev_put(void *c_, const ink2_tensor *t) {
    dev_walk *c = c_;
    if (!dev_wanted(c, t)) return 0;
    // attach (an instance joining the file's shared device copy): the views in the same walk order as the upload that
    // made the copy (the file's order), so view k is device tensor k; nothing goes up
    if (c->attach) { if (c->r->n_dev >= c->n) return -1; c->r->dev_of[c->r->n_dev++] = t; return 0; }
    if (c->r->n_dev == c->fail_at) return -1;   // TEST-ONLY (RUNNER_INKLING2_CUDA_TEST_PUT_FAIL=k): the k-th put fails
    // TEST-ONLY (R4.48.47.4, RUNNER_INKLING2_CUDA_TEST_ODD_IQ4NL=1): an IQ4_NL view's rows one byte off an even address
    const char *odd = getenv("RUNNER_INKLING2_CUDA_TEST_ODD_IQ4NL");
    const bool off1 = odd && !strcmp(odd, "1") && view_qtype(t) == T_IQ4_NL;
    if (off1) gpu_ink2_test_put_offset(c->r->gpu, 1);
    const int got = gpu_ink2_put(c->r->gpu, view_src(t), view_row_bytes(t) * (size_t)view_rows(t), t->q_scale,
                                 view_scales(t));
    if (off1) gpu_ink2_test_put_offset(c->r->gpu, 0);
    if (got != c->r->n_dev) return -1;
    c->r->dev_of[c->r->n_dev++] = t;   // not marked on the device yet: dev_mark, once every put succeeded
    return 0;
}
// the views put marked as held on the device (ink2_tensor.dev), all or none: a view marked while its instance has no
// device would send the engine's products to a device that is not there (the second read's P0)
static void dev_unmark(ink2_rt *r) {
    for (int i = 0; i < r->n_dev; i++) ink2g_set_dev(r->g, r->dev_of[i], NULL, 0);
}
// R4.48.47.4: an IQ4_NL view whose device rows start at an odd address is not marked: every device read of an IQ4_NL
// block (the decode body's, the tile's, the dense product's) takes its f16 scale as one 2-byte load, which an odd
// address faults. So the view stays the host's, and its products, its expert body and its routing run there before
// any kernel would read it. Its device memory is freed here, at load, so the route holds nothing it does not use (the
// index stays; an instance joining the copy finds it holding nothing and keeps the view on the host too).
// cuMemAlloc's addresses are even, so only a TEST-ONLY placement reaches this (RUNNER_INKLING2_CUDA_TEST_ODD_IQ4NL=1).
static bool dev_mark(ink2_rt *r) {
    int odd = 0, nv = 0;
    for (int i = 0; i < r->n_dev; i++) {
        const int qt = view_qtype(r->dev_of[i]);
        const bool iq_odd = qt == T_IQ4_NL && (!gpu_ink2_even(r->gpu, i) || r->dev_of[i]->q_row_bytes % 2);
        // R4.48.33 (oracle's corner): an NVFP4 stack its decode body cannot read (rows off a 4-byte boundary and no
        // shipped byte kernel in the module) stays the host's the same way
        const bool nv_off = qt == T_NVFP4 && !gpu_ink2_nvfp4_words_ok(r->gpu, i);
        if (iq_odd || nv_off) {
            gpu_ink2_release_view(r->gpu, i);
            odd += iq_odd;
            nv += nv_off;
            continue;
        }
        if (ink2g_set_dev(r->g, r->dev_of[i], r, i)) { dev_unmark(r); return false; }
    }
    if (odd)
        fprintf(stderr, "note: inkling2_loop: %d IQ4_NL tensor%s at an odd device address stay on the host (the device "
                        "reads their blocks' scales as 2-byte loads)\n", odd, odd > 1 ? "s" : "");
    if (nv)
        fprintf(stderr, "note: inkling2_loop: %d NVFP4 tensor%s off a 4-byte boundary stay on the host (no shipped byte "
                        "kernel in the module to read them)\n", nv, nv > 1 ? "s" : "");
    return true;
}
// G2a: the engine's product of a device-held view, on the device (gpu_ink2_lin); x gathered and y scattered here
static int dev_lin_scaled(const ink2_tensor *W, int64_t row0, int n_out, int n_in, int T, const float *x, size_t xs,
                          float *y, size_t ys, float scale) {
    ink2_rt *r = W->dev;
    if (!r->gpu) r->gpu_err = true;   // never reached while views are marked all or none; refused if it were
    if (r->gpu_err) return -1;
    if (r->no_factor && W->q_scale) scale = 1.0f;
    float *xc = (float *)x, *yc = y;
    if (xs != (size_t)n_in) {
        xc = malloc(sizeof(float) * (size_t)T * (size_t)n_in);
        if (!xc) { r->gpu_err = true; return -1; }
        for (int t = 0; t < T; t++) memcpy(xc + (size_t)t * n_in, x + (size_t)t * xs, sizeof(float) * (size_t)n_in);
    }
    if (ys != (size_t)n_out) {
        yc = malloc(sizeof(float) * (size_t)T * (size_t)n_out);
        if (!yc) { if (xc != x) free(xc); r->gpu_err = true; return -1; }
    }
    const bool ok = r->n_lin++ != r->lin_fail_at &&
                    gpu_ink2_lin(r->gpu, W->dev_i, W->qtype, W->q_row_bytes, row0, n_out, n_in, T, xc, yc, scale);
    if (ok && yc != y)
        for (int t = 0; t < T; t++) memcpy(y + (size_t)t * ys, yc + (size_t)t * n_out, sizeof(float) * (size_t)n_out);
    if (xc != x) free(xc);
    if (yc != y) free(yc);
    if (!ok) {
        if (!r->gpu_err) fprintf(stderr, "error: inkling2_loop: a product of %s failed on the device\n", W->name);
        r->gpu_err = true;
        return -1;
    }
    return 0;
}
#ifdef RUNNER_GPU_METAL
static int dev_lin_group(const ink2_lin_ctx *parts, int n) {
    ink2_rt *r = parts[0].W->dev;
    if (r->gpu_err || !r->gpu) return -1;
    if (r->no_factor || r->lin_fail_at >= 0) return 1;   // keep the per-product test controls
    int rc = gpu_ink2_lin_group(r->gpu, parts, n);
    if (rc <= 0) r->n_lin += n;
    if (rc < 0) {
        fprintf(stderr, "error: inkling2_loop: grouped products of %s failed on the device\n", parts[0].W->name);
        r->gpu_err = true;
    }
    return rc;
}
static int dev_lin_chain(const ink2_lin_ctx *a, int na, const ink2_lin_ctx *b, int nb) {
    ink2_rt *r = a[0].W->dev;
    if (r->gpu_err || !r->gpu) return -1;
    if (r->no_factor || r->lin_fail_at >= 0) return 1;   // keep the per-product test controls
    int rc = gpu_ink2_lin_chain(r->gpu, a, na, b, nb);
    if (rc <= 0) r->n_lin += na + nb;
    if (rc < 0) {
        fprintf(stderr, "error: inkling2_loop: chained products of %s failed on the device\n", a[0].W->name);
        r->gpu_err = true;
    }
    return rc;
}
#endif

// G2b step 1: one application's expert body on the device (gpu_ink2_experts), the host router's choice handed over
static int dev_experts(const ink2_shape *s, const ink2_tensor *t13, const ink2_tensor *t2, int T, const float *x,
                       const unsigned char *chosen, const float *wt, float *out) {
    ink2_rt *r = t13->dev;
    if (!r->gpu || t2->dev != r) r->gpu_err = true;
    if (r->gpu_err) return -1;
    if (!r->exp_on || (INK2_METAL && r->lora_active)) return 1;   // this instance keeps the per-product body
    const bool inj = r->n_exp++ == r->exp_fail_at;   // TEST-ONLY: an injected failure inside the expert call
    const bool nf = r->no_factor;   // TEST-ONLY: the control leaves the expert factors out here too
    const bool ok = !inj && gpu_ink2_experts(r->gpu, t13->dev_i, t2->dev_i, t13->qtype, t2->qtype, t13->q_row_bytes,
                                     t2->q_row_bytes, s->hidden, s->ff, s->n_expert, T, x, chosen, wt,
                                     nf ? NULL : t13->q_scale, nf ? NULL : t2->q_scale, s->gate_cap, s->up_cap, out);
    if (!ok) {
        if (!r->gpu_err) fprintf(stderr, "error: inkling2_loop: the expert body of %s failed on the device\n", t13->name);
        r->gpu_err = true;
        return -1;
    }
    return 0;
}
// D1b: one application's expert layer whole on the device, the router then the body, when the router's F32 view and
// both stacks are this instance's (else the host router and dev_experts).
// D1b.1: ONLY FOR T > 1. At T == 1 (a decode step) the host router runs and dev_experts takes the body, as before D1b:
// the device router's fixed costs (two kernels, the tables' launch, the uploads, one sync) measured 0.114 ms a call
// against the host router's ~0.05-0.07 at one position, while from a chunk of positions up the device router wins
// (prefill +11%). The two routers give the same bits (B1, B2, B3), so the split changes no row.
static int dev_moe(void *dev, const ink2_moe_call *m) {
    ink2_rt *r = dev;
    if (!r->route_on || !r->exp_on || m->T == 1 || (INK2_METAL && r->lora_active)) return 1;
    if (r->gpu_err) return -1;
    if (!m->wr || m->wr->dev != r || m->wr->qtype != T_F32 || !m->t13 || m->t13->dev != r || !m->t2 || m->t2->dev != r)
        return 1;
    const ink2_shape *s = m->s;
    r->n_route++;
    const bool inj = r->n_exp++ == r->exp_fail_at;   // TEST-ONLY: the expert call's injected failure, as dev_experts'
    const bool nf = r->no_factor;
    const bool ok = !inj && gpu_ink2_route_experts(r->gpu, m->wr->dev_i, m->br, s->route_scale, s->n_used, m->t13->dev_i,
                                                   m->t2->dev_i, m->t13->qtype, m->t2->qtype, m->t13->q_row_bytes,
                                                   m->t2->q_row_bytes, s->hidden, s->ff, s->n_expert, m->T, m->x,
                                                   nf ? NULL : m->t13->q_scale, nf ? NULL : m->t2->q_scale, s->gate_cap,
                                                   s->up_cap, m->out, m->chosen, m->margin);
    if (!ok) {
        if (!r->gpu_err) fprintf(stderr, "error: inkling2_loop: the expert layer of %s failed on the device\n", m->t13->name);
        r->gpu_err = true;
        return -1;
    }
    return 0;
}
// G2b step 2a: one application's attention core on the device, over this instance's ring
static int dev_attn(void *dev, int app, const ink2_attn_dims *d, int T, const int *pos, const float *q,
                    const float *k, const float *v, const float *rl, const float *sk, float *att) {
    ink2_rt *r = dev;
    if (!r->attn_on) return 1;   // this instance keeps the host core (the hook is process-wide)
    if (!r->gpu || !r->kv) r->gpu_err = true;
    if (r->gpu_err) return -1;
    const bool inj = r->n_attn++ == r->attn_fail_at;   // TEST-ONLY: an injected failure inside the core's call
    const bool ok = !inj && gpu_ink2_attn(r->gpu, r->kv, app, T, pos, q, k, v, rl, sk, att, d->nh, d->nkv, d->hd,
                                          d->window, d->global, d->ext, d->scale);
    if (!ok) {
        if (!r->gpu_err) fprintf(stderr, "error: inkling2_loop: the attention core of application %d failed on the device\n", app);
        r->gpu_err = true;
        return -1;
    }
    return 0;
}
// this instance's adapter copies, all of them (a new adapter identity, the adapter's release, the instance's free)
static void lora_pairs_drop(ink2_rt *r) {
    for (int i = 0; i < r->n_lora_pairs; i++) gpu_ink2_lora_pair_free(r->lora_pairs[i].p);
    free(r->lora_pairs);
    r->lora_pairs = NULL;
    r->n_lora_pairs = 0;
    r->lora_pair_bytes = 0;
}
// An adapter's delta on a projection this instance holds: the pair for it (made on its first use under this adapter
// identity), then gpu_ink2_lora in the host's chains. Declined (the host adds it) when the deltas are held on the
// host, the view is not this instance's, or its pair could not be made; a device failure makes the output NaN and
// the instance refuse further forwards, as a product's.
static int dev_lora(void *dev, const ink2_tensor *W, const float *a, const float *b, int rk, float scale, int n_out,
                    int n_in, int T, const float *x, float *y) {
    ink2_rt *r = dev;
    if (!r->lora_on || !W || W->dev != r || !r->gpu) return 1;
    if (r->gpu_err) return -1;
    struct ink2_lora_pair_ent *ent = NULL;
    for (int i = 0; i < r->n_lora_pairs; i++)
        if (r->lora_pairs[i].W == W) { ent = &r->lora_pairs[i]; break; }
    if (ent && (ent->rk != rk || ent->n_in != n_in || ent->n_out != n_out)) {   // never under one identity; refuse
        return 1;
    }
    if (!ent) {
        struct ink2_lora_pair_ent *grown = realloc(r->lora_pairs, sizeof *grown * (size_t)(r->n_lora_pairs + 1));
        if (!grown) return 1;
        r->lora_pairs = grown;
        ent = &r->lora_pairs[r->n_lora_pairs++];
        *ent = (struct ink2_lora_pair_ent){ W, rk, n_in, n_out,
                                            gpu_ink2_lora_pair_new(r->gpu, a, sizeof(float) * (size_t)rk * n_in,
                                                                   b, sizeof(float) * (size_t)n_out * rk) };
        if (ent->p) r->lora_pair_bytes += gpu_ink2_lora_pair_bytes(ent->p);
        else r->n_lora_pair_fail++;
    }
    if (!ent->p) return 1;   // its pair could not be made: the host, for this identity
    if (!gpu_ink2_lora(r->gpu, ent->p, rk, scale, n_out, n_in, T, x, y)) {
        if (!r->gpu_err) fprintf(stderr, "error: inkling2_loop: an adapter delta failed on the device\n");
        r->gpu_err = true;
        return -1;
    }
    r->n_lora_dev++;
    return 0;
}
// G2b step 2b: one application's whole attention block on the device (gpu_ink2_attn_block). A sequence that begins
// with a LoRA adapter active runs 2a's path to its end (the adapter's terms are host code, and its K/V histories are
// then the host's); an adapter appearing in the middle of a sequence the device began is refused, since the host
// holds no history for it.
// D1a: one message step on the device when every view is this instance's (a view left on the host: the host path)
static int dev_msg(void *dev, const ink2_msg_call *m) {
    ink2_rt *r = dev;
    if (!r->msg_on || (INK2_METAL && r->lora_active)) return 1;
    if (r->gpu_err) return -1;
    gpu_ink2_msg_role ro[3];
    for (int k = 0; k < m->n_roles; k++) {
        const ink2_tensor *t[3] = { m->wd[k], m->wf[k], m->wg[k] };
        for (int u = 0; u < 3; u++) if (!t[u] || t[u]->dev != r) return 1;
        ro[k] = (gpu_ink2_msg_role){ t[0]->dev_i, t[1]->dev_i, t[2]->dev_i, t[0]->qtype, t[1]->qtype, t[2]->qtype,
                                     1.0f, 1.0f, 1.0f };
    }
    const bool inj = r->n_msg_calls++ == r->msg_fail_at;   // TEST-ONLY: an injected failure
    if (inj || !gpu_ink2_msg_steps(r->gpu, m->n_roles, m->T, m->H, m->r, m->eps, ro, m->xs, m->msgs, m->msg_stride, m->outs)) {
        if (!r->gpu_err) fprintf(stderr, "error: inkling2_loop: a message step failed on the device\n");
        r->gpu_err = true;
        return -1;
    }
    return 0;
}
// the attention block's device descriptor from the engine's block call (its views and small tensors this instance's
// device tensors); false: one is not
static bool block_desc(ink2_rt *r, const ink2_block_call *bc, gpu_ink2_block *gb) {
    *gb = (gpu_ink2_block){ bc->H, bc->nh, bc->nkv, bc->hd, bc->K, bc->dr, bc->ext, bc->window, bc->global, bc->scale,
                            bc->qk_clip, bc->rel_clip, bc->eps, bc->log_alpha, bc->log_floor, { 0 }, { 0 }, { 0 }, { 0 } };
    for (int k = 0; k < GI2_NV; k++) {
        const ink2_tensor *t = bc->v[k];
        if (!t) { gb->vi[k] = -1; gb->vtype[k] = -1; continue; }
        if (t->dev != r) return false;
        gb->vi[k] = t->dev_i; gb->vtype[k] = t->qtype; gb->vrb[k] = t->q_row_bytes;
    }
    for (int k = 0; k < GI2_NF; k++) {
        const ink2_tensor *t = bc->f[k];
        if (!t || t->dev != r) return false;
        gb->fi[k] = t->dev_i;
    }
    return true;
}
static int dev_block(void *dev, const ink2_block_call *bc) {
    ink2_rt *r = dev;
    if (!r->block_on) return 1;
    if (r->gpu_err) return -1;
    const int p0 = bc->pos[0];
    if (bc->lora) {
        if (p0 > 0 && r->seq_block) {
            fprintf(stderr, "error: inkling2_loop: a LoRA adapter in the middle of a sequence its device began; start it "
                            "again from position 0\n");
            return -2;
        }
        r->seq_block = false;
        return 1;
    }
    if (p0 > 0 && !r->seq_block) return 1;   // a sequence begun on 2a's path continues there
    r->seq_block = true;
    gpu_ink2_block gb;
    if (!block_desc(r, bc, &gb)) { r->gpu_err = true; return -1; }   // block_on said every view is there
    r->n_block_calls++;
    const bool inj = r->n_attn++ == r->attn_fail_at;   // TEST-ONLY: the same injected failure as the core's
    const bool ok = !inj && gpu_ink2_attn_block(r->gpu, r->kv, bc->app, &gb, bc->T, bc->pos, bc->xq, bc->xk, bc->xv,
                                                bc->out);
    if (!ok) {
        if (!r->gpu_err) fprintf(stderr, "error: inkling2_loop: the attention block of application %d failed on the device\n",
                                 bc->app);
        r->gpu_err = true;
        return -1;
    }
    return 0;
}
// an application's K/V row width (its ring's rows are the host cache's: n_ctx on a full layer, window - 1 + the chunk
// on a sliding one)
static int app_c(const ink2_shape *s, int a) {
    return ink2_app_global(s, a) ? s->n_kv * s->head_dim : s->swa_n_kv * s->swa_head_dim;
}
// G2b step 2's B1: ONE device copy of the weights per file and placement per process, shared by every instance that
// asks for the same (the server loads each of its --parallel slots as its own instance). The key is the file's
// identity (path, size, index, modification time) and the placement's inputs (the --cpu-moe request, the device, -c,
// -b, the slot count, and the test-only switches that change what goes up), so two instances with different
// placements never share. The entry holds the fit's decision for all of them ('W' every view the device computes,
// 'M' the expert stacks on the host, 'C' the CPU): never a mixed server. Attach and release under g_share_mu; the
// last release (model_inkling2_free) frees the copy.
typedef struct ink2_share {
    char key[1280];
    gpu_ink2 *gpu;
    char placed;
    size_t need;
    bool exp_dev;
    bool attn_dev;   // step 2a: each instance's attention core (and its K/V rings) on the device
    size_t fit_free; // the free memory the deciding fit read (after its context, module and buffers; test-only cap)
    bool block_dev;  // step 2b: the whole attention block; its small tensors follow the views in the copy
    int n_views;     // the views in the copy (the small tensors are device tensors n_views..)
    int step_base;   // D1d.3b: the resident step's small tensors are device tensors step_base.. (-1: none up)
    int prompt_T;    // R4.48.47 stage A: the resident prompt's program width the fit chose (0: today's prompt route)
    size_t prompt_b; // and its bytes (prompt_dev_bytes at prompt_T)
    const char *prompt_why;   // why prompt_T is 0 (a fixed sentence), for the load line
    int host_n; uint64_t host_types;   // R4.48.37: the product views left on the host for their type (dev_walk)
    int host_exp, exp_all;   // R4.48.41: the expert stacks among them, and every expert stack of the file
    int host_exp_layers;     // R4.48.52: the layers whose expert body runs on the host (a stack of theirs is there)
    size_t fit_buffers;      // R4.48.54: the 'dev buffers' term the placement counted (fit_reserved_bytes at its fit)
    int reserve_pct; size_t reserve_b;   // R6.139: --reserve vram=P and the bytes it caps the placement at (0: none)
    bool os_known, os_bound; size_t os_budget, os_usage, os_avail;   // R6.141: OS video-memory budget (WDDM / seam)
    uint64_t lad[2][4]; int lad_n;   // R4.48.59: the ladder's stacks on the host (ink2_rt.lad) and their count,
    size_t lad_b, lad_short;         // their raw bytes, and how many bytes short the whole placement was
    uint64_t host_kv_mask;           // global applications with whole or tail K/V rings in UVA zero-copy pinned host RAM
    size_t host_kv_b; int host_kv_n;
    int kv_dev_rows[64];             // >= 0: GDDR7 head rows for global application a (< rows[a] when tiered/spilled)
    int kv_head_min;                 // > 0 when global rings are tiered with kv_head_min.. head rows in VRAM
    bool kv_explicit, kv_auto_q8, kv_auto_step;
    int refs;
    // 'C': the sentence each instance says. Sized for the longest: share_place's do-not-fit sentence, 182 fixed bytes
    // with a device name of up to 159 (cuda_bind's dev[160]) and its numbers, at most 363 bytes with the NUL, and 26 more
    // when it names a --reserve vram=P (R6.139)
    char why[512];
    struct ink2_share *next;
} ink2_share;
static pthread_mutex_t g_share_mu = PTHREAD_MUTEX_INITIALIZER;
static ink2_share *g_shares;
// the device bytes ONE instance holds beyond the shared weights: its K/V rings (step 2a: every application's ring at
// the host cache's rows, K and V, at the allocation granularity), when the core runs on the device. The products',
// the expert body's and the core's scratch belong to the shared copy (used under its lock).
// one slot's own device bytes: per application its K and V rings and, on the block path (hist_rows = conv_k - 1),
// its K and V convolution histories, each as the driver allocates it
static size_t dev_instance_bytes(const ink2_rt *r, bool attn_dev, int hist_rows, bool step);
// D1d.3b: the resident step's bytes on the COPY: its small F32 tensors (step_smalls' list) and its program's scratch
// (gpu_ink2_step_set's allocations: the raw rows, the normed rows, the block's inputs, the reads' rows, the logits, the
// lists), each as the driver allocates it; 0 when the plan cannot be built (the step then stays off)
static size_t step_dev_bytes(const ink2_rt *r);
// R4.48.47 stage A: the resident prompt's bytes at a program width, and the fit's pick of that width (below)
static size_t prompt_dev_bytes(const ink2_rt *r, const gpu_ink2 *h, int Tp, bool step_charged, int n_slots);
static int prompt_pick(const ink2_rt *r, const gpu_ink2 *h, size_t T, size_t base, size_t fr, bool step_charged,
                       int n_slots, size_t *pb);
// R4.48.8.5: one slot's device layout, from the shape alone, as gpu_ink2_kv_new and gpu_ink2_kv_post_init allocate
// it: the K/V rings in the cache's kind, the full applications' each its own allocation, the sliding ones packed into
// one allocation per side at GPU_INK2_RING_ALIGN-byte offsets; on the block path each application's two convolution
// histories; with the step, the post convolutions' copies (one allocation). Each allocation's bytes go through
// `round` once: the driver's rounding (dev_alloc_bytes) for what the slot takes on the device, which the load's fit
// (share_place) and --info fit count, or none for the bytes asked of the driver, which the slot's own count holds.
static size_t no_rounding(size_t b) { return b; }
static uint64_t dev_slot_layout_masked(const ink2_shape *s, int n_ctx, int max_chunk, int kind, bool attn_dev,
                                       int hist_rows, bool step, uint64_t host_kv_mask, const int *kv_dev_rows,
                                       size_t (*round)(size_t)) {
    uint64_t b = step && hist_rows > 0 ? round(sizeof(float) * (size_t)s->n_app * 2 * (size_t)hist_rows * (size_t)s->hidden) : 0;
    if (!attn_dev) return b;
    size_t packed = 0;
    for (int a = 0; a < s->n_app; a++) {
        const size_t C = (size_t)ink2_app_kv_width(s, a);
        const int ra = ink2_kv_app_rows(s, a, n_ctx, max_chunk);
        const size_t rb = ink2_kv_row_bytes((int)C, kind);
        const size_t ring = rb * (size_t)ra;
        if (ink2_app_global(s, a)) {
            if (kv_dev_rows && a < 64 && kv_dev_rows[a] >= 0) {
                if (kv_dev_rows[a] > 0) {
                    const int hr = kv_dev_rows[a] < ra ? kv_dev_rows[a] : ra;
                    b += 2 * round(rb * (size_t)hr);
                }
            } else if (!(a < 64 && ((host_kv_mask >> a) & 1ULL))) {
                b += 2 * round(ring);
            }
        } else {
            packed = (packed + GPU_INK2_RING_ALIGN - 1) / GPU_INK2_RING_ALIGN * GPU_INK2_RING_ALIGN + ring;
        }
        if (hist_rows > 0) b += 2 * round(sizeof(float) * (size_t)hist_rows * C);
    }
    if (packed) b += 2 * round(packed);
    return b;
}
static uint64_t dev_slot_layout(const ink2_shape *s, int n_ctx, int max_chunk, int kind, bool attn_dev, int hist_rows,
                                bool step, size_t (*round)(size_t)) {
    return dev_slot_layout_masked(s, n_ctx, max_chunk, kind, attn_dev, hist_rows, step, 0, NULL, round);
}
uint64_t model_inkling2_dev_slot_bytes(const ink2_shape *s, int n_ctx, int max_chunk, int kind, bool attn_dev,
                                       int hist_rows, bool step) {
    return dev_slot_layout(s, n_ctx, max_chunk, kind, attn_dev, hist_rows, step, dev_alloc_bytes);
}
uint64_t model_inkling2_dev_slot_alloc_bytes(const ink2_shape *s, int n_ctx, int max_chunk, int kind, bool attn_dev,
                                             int hist_rows, bool step) {
    return dev_slot_layout(s, n_ctx, max_chunk, kind, attn_dev, hist_rows, step, no_rounding);
}
static size_t dev_instance_bytes(const ink2_rt *r, bool attn_dev, int hist_rows, bool step) {
    return model_inkling2_dev_slot_bytes(&r->s, r->c.n_ctx, r->c.max_chunk, r->c.kv == INK2_KV_Q8 ? INK2_KV_Q8 : INK2_KV_F32,
                                         attn_dev, hist_rows, step);
}
static void share_release(ink2_rt *r) {
    if (!r->share) return;
    pthread_mutex_lock(&g_share_mu);
    ink2_share *sh = r->share;
    if (--sh->refs == 0) {
        for (ink2_share **pp = &g_shares; *pp; pp = &(*pp)->next)
            if (*pp == sh) { *pp = sh->next; break; }
        gpu_ink2_free(sh->gpu);
        free(sh);
    }
    pthread_mutex_unlock(&g_share_mu);
    r->share = NULL;
    r->gpu = NULL;
}
// G2b step 2b: each layer's small F32 attention tensors, by role (gpu.h's GI2_QS..GI2_RP), in the order the block
// needs them on the device: layer by layer, role by role (the order an attaching instance finds them in)
static const ink2_tensor *small_get(ink2_rt *r, int b, int role) {
    static const char *const nm_s[GI2_NF] = { "q_proj.norm.scale", "k_proj.sconv.conv1d.weight", "v_proj.sconv.conv1d.weight",
                                              "relative_position_bias.norm.scale", "relative_position_bias.proj" };
    static const char *const nm_g[GI2_NF] = { "q_proj.norm.scale", "k_proj.sconv.static_weight", "v_proj.sconv.static_weight",
                                              "relative_position_bias.norm.scale", "relative_position_bias.proj" };
    char name[192];
    snprintf(name, sizeof name, "model.layers.%d.self_attn.%s", b, r->s.block_global[b] ? nm_g[role] : nm_s[role]);
    const ink2_tensor *t = ink2g_get(r->g, name);
    return t && t->data ? t : NULL;
}
static size_t small_bytes(const ink2_tensor *t) { return sizeof(float) * (size_t)(t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]); }
// the block's large views by role (gpu.h's GI2_Q..GI2_O; the dynamic taps only on a full layer), for the bind's
// check that a layer's whole block is on the device
static const ink2_tensor *block_view(ink2_rt *r, int b, int role) {
    static const char *const nm[GI2_NV] = { "q_proj.linear.weight", "k_proj.linear.weight", "v_proj.linear.weight",
                                            "k_proj.sconv.weight_proj.weight", "v_proj.sconv.weight_proj.weight",
                                            "relative_position_bias.linear.weight", "sink_proj.weight",
                                            "o_proj.gate_proj.weight", "o_proj.linear.weight" };
    if ((role == GI2_KD || role == GI2_VD) && !r->s.block_global[b]) return NULL;
    char name[192];
    snprintf(name, sizeof name, "model.layers.%d.self_attn.%s", b, nm[role]);
    return ink2g_get(r->g, name);
}
// the fit and the upload for a new entry (under g_share_mu): the context, the module and the products' buffers first,
// so the free memory read counts them; then the weights the placement puts up, counted as the driver allocates them,
// plus N slots' own bytes, against the free memory with the kept memory left (model_inkling2_cuda_kept). Whole first (unless --cpu-moe was asked), then
// the expert stacks on the host, then the CPU.
// R4.48.8.5: a placement's terms, as share_place checks them against the free memory it reads after its context,
// module and reservations: the weights it would put up, the small tensors and the step's, every slot's own bytes, the
// kept memory, the reservations, and the device's free and total memory; placed 'W' whole, 'M' experts on the host,
// 'C' the CPU. A dry run (--info fit) records them and uploads nothing.
typedef struct {
    char placed;
    size_t weights, small, slots, kept, reserved, free_b, total_b;   // the last placement tried
    // the whole placement's own terms (every weight on the device), kept when a later placement is tried: what a
    // device that holds it would need besides the weights, whether or not this one does
    bool whole; size_t w_weights, w_small, w_slots, w_reserved;
    // R4.48.37: the last placement tried, its product views' raw bytes on the device and on the host (dev_walk)
    size_t dev_raw, host_b; int host_n, host_exp; uint64_t host_types, host_exp_types;
    int host_scaled;   // R4.48.52: the stacks among host_exp left on the host for their factor alone (dev_walk)
    int w_host_n;   // the whole placement's own count of them
    size_t step_b;   // R4.48.45: the resident step's bytes in 'small' (0 when the step cannot run: step_can_run)
    // R4.48.47 stage A: the resident prompt: its program width (0: today's route), its bytes, and why it is off
    int prompt_T; size_t prompt_b; const char *prompt_why;
    int lad_n; size_t lad_b, lad_short;   // R4.48.59: the ladder's stacks on the host, their raw bytes, the shortfall
    int host_kv_n; size_t host_kv_b;      // global K/V rings mapped in UVA zero-copy pinned host RAM
    int reserve_pct; size_t reserve_b;   // R6.139: --reserve vram=P and P% of the device's total (0: none)
    bool os_known, os_bound; size_t os_budget, os_usage, os_avail;   // R6.141: OS video-memory budget (WDDM / seam)
} ink2_dev_terms;
// R4.48.59: give up the least. When the whole placement does not fit, the expert stacks go to the host one at a time
// in a fixed order (oracle's O1) until the rest fits, and --cpu-moe's placement only when every stack would have to
// go. The order: the stacks outside the loop (read once a token) before those in it (the loop's layers, [loop_start,
// loop_end) from the file's header, are read once a pass); then the larger first (its bytes on the device); then the
// later layer; gate_up before down
typedef struct { int b, k; size_t dev_b; } lad_stack;
typedef struct { ink2_rt *r; lad_stack s[512]; int n; } lad_walk;
static int lad_collect(void *c_, const ink2_tensor *t) {
    lad_walk *c = c_;
    int b = -1;
    const int k = stack_kind(t->name, &b);
    if (k < 0 || c->n >= 512 || !view_wanted(c->r, c->r->gpu, false, t)) return 0;
    size_t db = dev_alloc_bytes(view_row_bytes(t) * (size_t)view_rows(t));   // as dev_count counts it
    if (view_scales(t)) db += dev_alloc_bytes(sizeof(float) * (size_t)view_scales(t));
    c->s[c->n++] = (lad_stack){ b, k, db };
    return 0;
}
static bool lad_before(const ink2_shape *s, const lad_stack *a, const lad_stack *b) {
    const bool la = a->b >= s->loop_start && a->b < s->loop_end, lb = b->b >= s->loop_start && b->b < s->loop_end;
    if (la != lb) return !la;
    if (a->dev_b != b->dev_b) return a->dev_b > b->dev_b;
    if (a->b != b->b) return a->b > b->b;
    return a->k < b->k;
}
// the fewest stacks, in the ladder's order, whose leaving lets need (the whole placement's terms as share_place counts
// them) fit fr; they are marked in r->lad. False, with r->lad empty, when there is no stack to leave or every one would
// have to go (that is --cpu-moe's placement)
static bool lad_pick(ink2_rt *r, size_t need, size_t fr) {
    memset(r->lad, 0, sizeof r->lad);
    r->lad_n = 0;
    lad_walk *c = calloc(1, sizeof *c);
    if (!c) return false;
    c->r = r;
    if (ink2g_each_view(r->g, lad_collect, c)) { free(c); return false; }
    for (int i = 1; i < c->n; i++) {   // insertion sort, stable: at most 512 stacks
        const lad_stack x = c->s[i];
        int j = i - 1;
        while (j >= 0 && lad_before(&r->s, &x, &c->s[j])) { c->s[j + 1] = c->s[j]; j--; }
        c->s[j + 1] = x;
    }
    size_t m = 0;
    int n = 0;
    while (n < c->n && (n == 0 || need - m > fr)) m += c->s[n++].dev_b;   // the whole did not fit: one at least
    const bool ok = n > 0 && n < c->n && need - m <= fr;
    for (int i = 0; ok && i < n; i++) r->lad[c->s[i].k][c->s[i].b >> 6] |= 1ull << (c->s[i].b & 63);
    r->lad_n = ok ? n : 0;
    free(c);
    return ok;
}
size_t model_inkling2_cuda_kept(void) {
#if defined(__linux__)
    return INKLING2_CUDA_KEPT_LINUX;
#else
    return INKLING2_CUDA_KEPT_WINDOWS;
#endif
}
// R4.48.64.19's logits rung is retired: at two or more queries the two-pass prompt core (R4.48.64.21) stores no logits,
// and the buffer is the floor (one query's row up to 16 MiB). Its test switch only says so, once.
static pthread_once_t retired_logits_warning_once = PTHREAD_ONCE_INIT;
static void warn_retired_logits_switch(void) {
    fprintf(stderr, "note: RUNNER_INKLING2_CUDA_TEST_LOGITS_G retired: the prompt's attention stores no logits at two or "
                    "more queries, and the stored-logits buffer is the one-query floor\n");
}
static void share_place(ink2_share *sh, ink2_rt *r, bool cpu_moe_req, int n_batch, int n_ctx, int n_slots,
                        const char *dev, bool step_req, bool prompt_req, int reserve_pct, ink2_dev_terms *dry) {
    sh->placed = 'C';
    gpu_ink2 *h = gpu_ink2_bind();
    if (!h) { snprintf(sh->why, sizeof sh->why, "no " INK2_DEV " device for inkling2_loop"); return; }
    r->gpu = h;   // dev_wanted asks the handle which types its products take
    const size_t T = n_batch > 0 ? (size_t)n_batch : 1, RES = model_inkling2_cuda_kept();
    // step 2a: the attention core on the device when the module has it (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_ATTN=1
    // keeps it on the host, a baseline); then every slot holds its own K/V rings, counted N times
    const char *na = getenv("RUNNER_INKLING2_CUDA_TEST_NO_ATTN");
    const bool attn_dev = gpu_ink2_attn_ok(h) && !(na && !strcmp(na, "1"));
    const ink2_shape *sp = &r->s;
    const int q_max = sp->n_head * sp->head_dim > sp->swa_n_head * sp->swa_head_dim ? sp->n_head * sp->head_dim
                                                                                       : sp->swa_n_head * sp->swa_head_dim;
    const int nh_max = sp->n_head > sp->swa_n_head ? sp->n_head : sp->swa_n_head;
    const int ext_max = sp->rel_extent > sp->window ? sp->rel_extent : sp->window;
    // step 2b: the whole attention block on the device when the module has its kernels (TEST-ONLY
    // RUNNER_INKLING2_CUDA_TEST_NO_BLOCK=1 keeps 2a's path, a baseline); its small F32 tensors then go up too. A
    // convolution of one tap keeps no history (the block's kernels want conv_k - 1 >= 1 rows): 2a's path
    const char *nb = getenv("RUNNER_INKLING2_CUDA_TEST_NO_BLOCK");
    const bool per_op_groups = INK2_METAL && !step_req && !prompt_req;
    bool block_dev = !per_op_groups && attn_dev && sp->conv_k >= 2 && gpu_ink2_block_ok(h) && !(nb && !strcmp(nb, "1"));
    size_t small = 0;
    for (int b = 0; block_dev && b < sp->n_block; b++)
        for (int k = 0; k < GI2_NF; k++) {
            const ink2_tensor *t = small_get(r, b, k);
            if (!t) { block_dev = false; break; }
            small += dev_alloc_bytes(small_bytes(t));
        }
    if (!block_dev) small = 0;
    // D1d.3b: the resident step's small tensors and program on the copy, and per slot its post convolutions' copies
    const size_t step_b = step_req && block_dev && step_can_run(r, h, STEP_DECODE) ? step_dev_bytes(r) : 0;
    const bool step_fit = step_b > 0;
    small += step_b;
    // every slot's own rings (and on the block path its convolution histories), counted N times
    size_t inst = (size_t)n_slots * dev_instance_bytes(r, attn_dev, block_dev ? sp->conv_k - 1 : 0, step_fit);
    // R4.48.59: a placement with an expert stack on the host (the ladder's, or --cpu-moe's) runs no resident step (it
    // needs every stack on the device), so it counts the small tensors and the slots without the step's bytes
    const size_t small_all = small, inst_all = inst;
    const size_t small_lad = small - step_b,
                 inst_lad = (size_t)n_slots * dev_instance_bytes(r, attn_dev, block_dev ? sp->conv_k - 1 : 0, false);
    // the block's buffers at a chunk of T, by the largest layer's widths
    const int c_max = sp->n_kv * sp->head_dim > sp->swa_n_kv * sp->swa_head_dim ? sp->n_kv * sp->head_dim
                                                                                   : sp->swa_n_kv * sp->swa_head_dim;
    const int nkv_max = sp->n_kv > sp->swa_n_kv ? sp->n_kv : sp->swa_n_kv;
    const char *ne = getenv("RUNNER_INKLING2_CUDA_TEST_NO_EXP");
    const char *capv = getenv("RUNNER_INKLING2_CUDA_TEST_FREE");   // TEST-ONLY: the free figure the fit reads, capped
    const char *pf = getenv("RUNNER_INKLING2_CUDA_TEST_PUT_FAIL");
    size_t need_w = 0, fr = 0, lad_short = 0;
    char rw[96] = "";   // R6.139 / R6.141: name the binding cap (OS video-memory budget or --reserve vram=P)
    memset(r->lad, 0, sizeof r->lad);
    r->lad_n = 0;
    bool lad_ok = false;
    // R4.48.59: every weight on the device (k 0); else the ladder's fewest expert stacks on the host (k 1, when it found
    // a count); else every stack on the host, as --cpu-moe (k 2)
    for (int k = cpu_moe_req ? 2 : 0; k < 3; k++) {
        if (k == 1 && !lad_ok) continue;
        const bool cm = k == 2;
        small = k >= 1 ? small_lad : small_all;
        inst = k >= 1 ? inst_lad : inst_all;
        if (cm) { memset(r->lad, 0, sizeof r->lad); r->lad_n = 0; }
        const bool exp_dev = !per_op_groups && !cm && gpu_ink2_experts_ok(h) && !(ne && !strcmp(ne, "1"));
        dev_walk c = { r, cm, 0, 0, -1, 0, 0, 0, false, 0, 0, 0, 0, 0, 0, 0, { 0 }, 0, 0, 0 };
        size_t tot = 0;
        model_gpu_budget_info bi;
        // the output buffer holds T rows of every product but the head, and at least one head row: a forward asks for
        // its last row only (INK2_LOGITS_LAST); a keep-all forward's head runs its columns in groups (gpu_ink2_lin)
        size_t y_rows = 0;
        if (!ink2g_each_view(r->g, dev_count, &c) && c.n > 0) {
            y_rows = T * (size_t)c.max_out_body;
            if ((size_t)c.max_out > y_rows) y_rows = (size_t)c.max_out;
        }
        size_t x_bytes = sizeof(float) * (T + 16) * (size_t)c.max_in;   // + the 16 columns of padding the batched BF16 product reads
        size_t y_bytes = sizeof(float) * y_rows;
#ifdef RUNNER_GPU_METAL
        // Pre-reserve disjoint staging for all K*T active expert routes of one T-token application so
        // gpu_ink2_lin_group packs all <=128 active experts into 1 gate_up CB and 1 down CB (0-ULP, zero realloc).
        if (!cm && T > 1 && sp->n_used > 0 && sp->n_expert > 0 && sp->hidden > 0 && sp->ff > 0) {
            const size_t slots = (size_t)sp->n_used * T;
            const size_t nparts = (size_t)(sp->n_expert < INK2_LIN_PARTS_MAX ? sp->n_expert : INK2_LIN_PARTS_MAX);
            const size_t pad = nparts * 16;
            const size_t xw = (size_t)(sp->hidden > sp->ff ? sp->hidden : sp->ff);
            const size_t yw = (size_t)(sp->hidden > 2 * sp->ff ? sp->hidden : 2 * sp->ff);
            if (slots <= (SIZE_MAX - pad) / (sizeof(float) * xw)) {
                const size_t ex_b = sizeof(float) * slots * xw + pad;
                if (ex_b > x_bytes) x_bytes = ex_b;
            }
            if (slots <= (SIZE_MAX - pad) / (sizeof(float) * yw)) {
                const size_t ey_b = sizeof(float) * slots * yw + pad;
                if (ey_b > y_bytes) y_bytes = ey_b;
            }
        }
#endif
        if (c.n == 0 || y_rows == 0 ||
            !gpu_ink2_reserve(h, x_bytes, y_bytes) ||
            (exp_dev && !gpu_ink2_reserve_experts(h, (int)T, r->s.hidden, r->s.ff, r->s.n_expert, r->s.n_used)) ||
            (attn_dev && !gpu_ink2_reserve_attn(h, (int)T, q_max, nh_max, ext_max, n_ctx)) ||
            // R4.48.54: the loop's message step at the same chunk (its seven buffers for 3 roles x T rows), so it never
            // grows them in a forward and the fit counts them ('dev buffers', fit_reserved_bytes)
            (gpu_ink2_msg_ok(h) && !per_op_groups && sp->loop_gate_rank > 0 && !gpu_ink2_reserve_msg(h, (int)T, sp->hidden, sp->loop_gate_rank)) ||
            (block_dev && !gpu_ink2_reserve_block(h, (int)T, sp->hidden, c_max, nkv_max * sp->conv_k,
                                                  nh_max * sp->d_rel, q_max)) ||
            !ink2_device_budget(reserve_pct, fit_reserved_bytes(h), &bi)) {
            snprintf(sh->why, sizeof sh->why, "inkling2_loop has no weights the device computes, or no room for its "
                     "products' buffers, on %s", dev);
            break;
        }
        // R6.139 / R6.141: one budget function (gpu_device_budget -> model_gpu_budget_plan) bounds the driver's free
        // figure by the OS video-memory budget (WDDM / RUNNER_TEST_GPU_OS_BUDGET) and --reserve vram=P less buffers.
        tot = (size_t)bi.driver_total;
        fr = (size_t)bi.budget;
        if (capv && *capv) { const size_t cv = (size_t)strtoull(capv, NULL, 10); if (cv < fr) fr = cv; }
        const size_t rsv = (size_t)bi.reserve_cap;
        sh->reserve_pct = reserve_pct; sh->reserve_b = rsv;
        sh->os_known = bi.os_known; sh->os_bound = bi.os_bound;
        sh->os_budget = (size_t)bi.os_budget; sh->os_usage = (size_t)bi.os_usage; sh->os_avail = (size_t)bi.os_avail;
        if (bi.os_bound)
            snprintf(rw, sizeof rw, " within the OS video-memory budget (%.2f GB)", bi.os_avail / 1e9);
        else if (reserve_pct > 0)
            snprintf(rw, sizeof rw, " within --reserve vram=%d", reserve_pct);
        else
            rw[0] = 0;
        if (k == 0) need_w = c.need;
        size_t global_kv_vram = 0;
        if (!INK2_METAL && attn_dev) {
            const int kv_kind = r->c.kv == INK2_KV_Q8 ? INK2_KV_Q8 : INK2_KV_F32;
            for (int a = 0; a < sp->n_app && a < 64; a++) {
                if (!ink2_app_global(sp, a)) continue;
                const size_t Cw = (size_t)ink2_app_kv_width(sp, a);
                const size_t ring = ink2_kv_row_bytes((int)Cw, kv_kind) *
                                    (size_t)ink2_kv_app_rows(sp, a, r->c.n_ctx, r->c.max_chunk);
                global_kv_vram += (size_t)n_slots * 2u * dev_alloc_bytes(ring);
            }
        }
        uint64_t kv_mask = 0;
        size_t kv_host_b = 0;
        int kv_host_n = 0;
        int kv_dev_rows[64];
        for (int a = 0; a < 64; a++) kv_dev_rows[a] = -1;
        int kv_head_min = 0;
        size_t lad_spill_red = 0;
        const char *trv = getenv("RUNNER_TEST_INK2_TIER_ROWS");
        const int tier_force = (!INK2_METAL && attn_dev && !cm && trv && *trv) ? atoi(trv) : 0;
        // Tiered GDDR7-head + pinned-UVA-tail global K/V rings on discrete CUDA:
        // keep all weights, sliding rings, and the resident prompt workspace in VRAM first, then
        // assign every residual GDDR7 MiB to leading global-ring rows [0 .. hr) across all global
        // layers and spill only the tail [hr .. R) to zero-copy pinned host RAM.
        if (tier_force > 0) {
            const int kv_kind = r->c.kv == INK2_KV_Q8 ? INK2_KV_Q8 : INK2_KV_F32;
            size_t try_host_b = 0;
            uint64_t try_mask = 0;
            int try_n = 0;
            for (int a = 0; a < sp->n_app && a < 64; a++) {
                if (!ink2_app_global(sp, a)) continue;
                const int ra = ink2_kv_app_rows(sp, a, r->c.n_ctx, r->c.max_chunk);
                const int hr = tier_force < ra ? tier_force : ra;
                kv_dev_rows[a] = hr;
                if (hr < ra) {
                    const size_t Cw = (size_t)ink2_app_kv_width(sp, a);
                    const size_t rb = ink2_kv_row_bytes((int)Cw, kv_kind);
                    try_host_b += (size_t)n_slots * 2u * rb * (size_t)(ra - hr);
                    try_mask |= 1ULL << a;
                    try_n++;
                }
            }
            if (try_n > 0) {
                inst = (size_t)n_slots * (size_t)dev_slot_layout_masked(
                    sp, r->c.n_ctx, r->c.max_chunk, kv_kind, attn_dev,
                    block_dev ? sp->conv_k - 1 : 0, k == 0 ? step_fit : false,
                    try_mask, kv_dev_rows, dev_alloc_bytes);
                kv_mask = try_mask;
                kv_host_b = try_host_b;
                kv_host_n = try_n;
                kv_head_min = tier_force;
            }
        } else if (!INK2_METAL && attn_dev && global_kv_vram >= (64ULL << 20)) {
            const int kv_kind = r->c.kv == INK2_KV_Q8 ? INK2_KV_Q8 : INK2_KV_F32;
            const bool want_prompt = !cm && prompt_req && r->lad_n == 0 && block_dev && exp_dev &&
                                     gpu_ink2_prompt_ok(h) && step_can_run(r, h, STEP_PROMPT);
            size_t pb_full = 0;
            const int pt_full = (c.need + small + inst + RES <= fr && want_prompt)
                              ? prompt_pick(r, h, T, c.need + small + inst + RES, fr, step_fit, n_slots, &pb_full)
                              : 0;
            const int pt_goal = (prompt_t_cap() > 0 && (size_t)prompt_t_cap() < T) ? prompt_t_cap() : (int)T;
            const bool already_ideal = (c.need + small + inst + RES <= fr) &&
                                       (!want_prompt || pt_full >= pt_goal);
            if (!already_ideal) {
                int zero_rows[64];
                for (int a = 0; a < 64; a++)
                    zero_rows[a] = (a < sp->n_app && ink2_app_global(sp, a)) ? 0 : -1;
                const size_t sliding_inst = (size_t)n_slots * (size_t)dev_slot_layout_masked(
                    sp, r->c.n_ctx, r->c.max_chunk, kv_kind, attn_dev,
                    block_dev ? sp->conv_k - 1 : 0, k == 0 ? step_fit : false,
                    ~0ULL, zero_rows, dev_alloc_bytes);
                const uint64_t avail_ram = plat_ram_available_bytes();
                const uint64_t base_file = (uint64_t)c.dev_raw + (uint64_t)c.host_b + (uint64_t)c.lad_b;
                if (inst > sliding_inst) lad_spill_red = inst - sliding_inst;
                if (c.need + small + sliding_inst + RES <= fr) {
                    size_t pb_pre = 0;
                    if (want_prompt)
                        (void)prompt_pick(r, h, T, c.need + small + sliding_inst + RES, fr, step_fit, n_slots, &pb_pre);
                    int max_ra = 0;
                    for (int a = 0; a < sp->n_app && a < 64; a++) {
                        if (!ink2_app_global(sp, a)) continue;
                        const int ra = ink2_kv_app_rows(sp, a, r->c.n_ctx, r->c.max_chunk);
                        if (ra > max_ra) max_ra = ra;
                    }
                    int lo_u = 0, hi_u = max_ra / 256, best_hr = 0;
                    while (lo_u <= hi_u) {
                        const int mid_u = lo_u + (hi_u - lo_u) / 2;
                        const int hr = mid_u * 256;
                        int cand_rows[64];
                        for (int a = 0; a < 64; a++) {
                            if (a < sp->n_app && ink2_app_global(sp, a)) {
                                const int ra = ink2_kv_app_rows(sp, a, r->c.n_ctx, r->c.max_chunk);
                                cand_rows[a] = hr < ra ? hr : ra;
                            } else {
                                cand_rows[a] = -1;
                            }
                        }
                        const size_t cand_inst = (size_t)n_slots * (size_t)dev_slot_layout_masked(
                            sp, r->c.n_ctx, r->c.max_chunk, kv_kind, attn_dev,
                            block_dev ? sp->conv_k - 1 : 0, k == 0 ? step_fit : false,
                            0, cand_rows, dev_alloc_bytes);
                        if (c.need + small + cand_inst + pb_pre + RES <= fr) {
                            best_hr = hr;
                            lo_u = mid_u + 1;
                        } else {
                            hi_u = mid_u - 1;
                        }
                    }
                    int try_rows[64];
                    size_t try_host_b = 0;
                    uint64_t try_mask = 0;
                    int try_n = 0;
                    for (int a = 0; a < 64; a++) {
                        if (a < sp->n_app && ink2_app_global(sp, a)) {
                            const int ra = ink2_kv_app_rows(sp, a, r->c.n_ctx, r->c.max_chunk);
                            const int hr = best_hr < ra ? best_hr : ra;
                            try_rows[a] = hr;
                            if (hr < ra) {
                                const size_t Cw = (size_t)ink2_app_kv_width(sp, a);
                                const size_t rb = ink2_kv_row_bytes((int)Cw, kv_kind);
                                try_host_b += (size_t)n_slots * 2u * rb * (size_t)(ra - hr);
                                try_mask |= 1ULL << a;
                                try_n++;
                            }
                        } else {
                            try_rows[a] = -1;
                        }
                    }
                    const size_t try_inst = (size_t)n_slots * (size_t)dev_slot_layout_masked(
                        sp, r->c.n_ctx, r->c.max_chunk, kv_kind, attn_dev,
                        block_dev ? sp->conv_k - 1 : 0, k == 0 ? step_fit : false,
                        try_mask, try_rows, dev_alloc_bytes);
                    if (try_n > 0 &&
                        c.need + small + try_inst + pb_pre + RES <= fr &&
                        (!avail_ram || base_file + (uint64_t)try_host_b + (2ULL << 30) <= avail_ram)) {
                        inst = try_inst;
                        kv_mask = try_mask;
                        kv_host_b = try_host_b;
                        kv_host_n = try_n;
                        memcpy(kv_dev_rows, try_rows, sizeof kv_dev_rows);
                        kv_head_min = best_hr;
                    }
                }
            }
        }
        sh->fit_free = fr;
        if (dry) {   // field by field: a later placement's terms must not wipe the whole placement's
            dry->placed = 'C'; dry->weights = c.need; dry->small = small; dry->slots = inst; dry->kept = RES;
            dry->step_b = k >= 1 ? 0 : step_b;
            dry->prompt_T = 0; dry->prompt_b = 0;
            dry->prompt_why = cm ? "its expert stacks are on the host" : "the whole placement does not fit";
            dry->reserved = fit_reserved_bytes(h); dry->free_b = fr; dry->total_b = tot;
            dry->dev_raw = c.dev_raw; dry->host_b = c.host_b; dry->host_n = c.host_n; dry->host_exp = c.host_exp;
            dry->host_types = c.host_types; dry->host_exp_types = c.host_exp_types; dry->host_scaled = c.host_scaled;
            dry->lad_n = c.lad_n; dry->lad_b = c.lad_b; dry->lad_short = lad_short;
            dry->host_kv_n = kv_host_n; dry->host_kv_b = kv_host_b;
            dry->reserve_pct = reserve_pct; dry->reserve_b = rsv;
            dry->os_known = bi.os_known; dry->os_bound = bi.os_bound;
            dry->os_budget = (size_t)bi.os_budget; dry->os_usage = (size_t)bi.os_usage; dry->os_avail = (size_t)bi.os_avail;
            if (k == 0) { dry->whole = true; dry->w_weights = c.need; dry->w_small = small; dry->w_slots = inst; dry->w_reserved = dry->reserved;
                       dry->w_host_n = c.host_n; }
        }
        // R4.48.47 stage A (condition 1): the resident prompt's term, once the whole placement fits without it
        int ptT = 0;
        size_t pb = 0;
        const char *pwhy = NULL;
        if (!cm && c.need + small + inst + RES <= fr) {
            if (!prompt_req) pwhy = "RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV=1";
            else if (r->lad_n > 0) pwhy = "the ladder left some of its expert stacks on the host";
            else if (!block_dev || !exp_dev || !gpu_ink2_prompt_ok(h) || !step_can_run(r, h, STEP_PROMPT))
                pwhy = "its plan does not run whole on the device";
            else if (!(ptT = prompt_pick(r, h, T, c.need + small + inst + RES, fr, step_fit, n_slots, &pb)))
                pwhy = "no program fits beside every weight on the device (the chunk's width, then halved down to 64)";
        }
        if (dry && pwhy) dry->prompt_why = pwhy;
        if (dry) { dry->prompt_T = ptT; dry->prompt_b = pb; }
        if (dry && c.need + small + inst + RES <= fr) {   // the dry run: this placement fits; nothing goes up
            dry->placed = cm ? 'M' : 'W';
            sh->placed = dry->placed;
            gpu_ink2_free(h);
            r->gpu = NULL;
            return;
        }
        if (c.need + small + inst + RES > fr) {   // this placement does not fit: the next, or the CPU
            // R4.48.59: the whole placement's shortfall, and the ladder's count of stacks to leave on the host
            if (k == 0 && exp_dev) {
                size_t eff_lad_inst = inst_lad > lad_spill_red ? inst_lad - lad_spill_red : 0;
                lad_short = c.need + small + inst + RES - fr;
                lad_ok = lad_pick(r, c.need + small_lad + eff_lad_inst + RES, fr);
            }
            // the whole-device attempt's expert-body buffers go before the retry, so it reads the memory it has
            if (exp_dev) gpu_ink2_release_experts(h);
            continue;
        }
        // fits: up it goes (the views in the file's walk order; a failed put leaves the CPU, P0)
        r->dev_of = calloc((size_t)c.n, sizeof *r->dev_of);
        r->n_dev = 0;
        dev_walk u = { r, cm, 0, c.n, pf && *pf ? atoi(pf) : -1, 0, 0, 0, false, 0, 0, 0, 0, 0, 0, 0, { 0 }, 0, 0, 0 };
        if (!r->dev_of || ink2g_each_view(r->g, dev_put, &u) || r->n_dev != c.n) {
            snprintf(sh->why, sizeof sh->why, "inkling2_loop's weights could not be put on %s", dev);
            free(r->dev_of); r->dev_of = NULL; r->n_dev = 0;
            break;
        }
        bool small_ok = true;   // the block's small tensors after the views, layer by layer, role by role
        for (int b = 0; block_dev && small_ok && b < sp->n_block; b++)
            for (int role = 0; small_ok && role < GI2_NF; role++) {
                const ink2_tensor *t = small_get(r, b, role);
                small_ok = t && gpu_ink2_put(h, t->data, small_bytes(t), NULL, 0) == c.n + b * GI2_NF + role;
            }
        if (!small_ok) {
            snprintf(sh->why, sizeof sh->why, "inkling2_loop's attention tensors could not be put on %s", dev);
            free(r->dev_of); r->dev_of = NULL; r->n_dev = 0;
            break;
        }
        sh->gpu = h; sh->placed = cm ? 'M' : 'W'; sh->need = c.need + small; sh->exp_dev = exp_dev; sh->attn_dev = attn_dev;
        sh->prompt_T = ptT; sh->prompt_b = pb; sh->prompt_why = pwhy ? pwhy : (cm ? "its expert stacks are on the host" : NULL);
        sh->fit_buffers = fit_reserved_bytes(h);
        sh->block_dev = block_dev; sh->n_views = c.n; sh->host_n = c.host_n; sh->host_types = c.host_types;
        sh->host_exp = c.host_exp; sh->exp_all = c.exp_all; sh->host_exp_layers = mask_count(c.host_exp_layers);
        memcpy(sh->lad, r->lad, sizeof sh->lad);
        sh->lad_n = r->lad_n; sh->lad_b = c.lad_b; sh->lad_short = lad_short;
        sh->host_kv_mask = kv_mask; sh->host_kv_b = kv_host_b; sh->host_kv_n = kv_host_n;
        memcpy(sh->kv_dev_rows, kv_dev_rows, sizeof sh->kv_dev_rows);
        sh->kv_head_min = kv_head_min;
        if (kv_host_n > 0) {
            if (kv_head_min > 0)
                fprintf(stderr, "note: inkling2_loop: %d global K/V ring%s tiered (%d head rows/ring in VRAM, %.2f GiB "
                                "tail mapped in zero-copy pinned host RAM) so weights, prompt workspace and hot keys "
                                "stay in VRAM at -c %d\n",
                        kv_host_n, kv_host_n > 1 ? "s" : "", kv_head_min, kv_host_b / 1073741824.0, n_ctx);
            else
                fprintf(stderr, "note: inkling2_loop: %d global K/V ring%s (%.2f GiB) mapped in zero-copy pinned host RAM "
                                "so weights and sliding rings stay in VRAM at -c %d\n",
                        kv_host_n, kv_host_n > 1 ? "s" : "", kv_host_b / 1073741824.0, n_ctx);
        }
        if (k == 1)
            fprintf(stderr, "note: inkling2_loop's %.2f GB of weights do not fit the %.2f GB free%s on %s for %d slot%s at "
                            "a chunk of %zu (-b), %.0f MiB short; %d of its %d expert stacks stay on the host, the ones "
                            "outside the loop first and the larger first (a smaller -c or -b that frees as much puts "
                            "every weight on the device)\n", need_w / 1e9, fr / 1e9, rw, dev, n_slots, n_slots > 1 ? "s" : "",
                    T, lad_short / 1048576.0, r->lad_n, c.exp_all);
        if (cm && !cpu_moe_req)
            fprintf(stderr, "note: inkling2_loop's %.2f GB of weights do not fit the %.2f GB free%s on %s for %d slot%s "
                            "at a chunk of %zu (-b); its expert stacks stay on the host (as --cpu-moe)\n", need_w / 1e9,
                    fr / 1e9, rw, dev, n_slots, n_slots > 1 ? "s" : "", T);
        r->gpu = NULL;
        return;
    }
    memset(r->lad, 0, sizeof r->lad);
    r->lad_n = 0;
    if (!sh->why[0])
        snprintf(sh->why, sizeof sh->why, "inkling2_loop's weights for the device do not fit the %.2f GB free%s on %s "
                 "for %d slot%s (after its context, module and buffers, with %.2f GB kept), not with its expert stacks "
                 "on the host either", fr / 1e9, rw, dev, n_slots, n_slots > 1 ? "s" : "", RES / 1e9);
    gpu_ink2_free(h);
    r->gpu = NULL;
}
// The weights the device computes on it (their stored rows), shared with the file's other instances of the same
// placement; or a sentence why not and the CPU route for every such instance. 1: on CUDA; 0: on the CPU; -1: this
// instance refuses its load (it could not join a copy its placement holds: never a CPU slot beside CUDA ones).
// ---- R4.48.9 D1d.3b: the resident decode step's model side ----
// the step's small F32 tensors in their device order: the globals (embed_norm, final_input.query, model.norm, and on a
// loop the message_input.query), then per block at its first application: its input norms (3 full, 1 sliding),
// attention_input.query (block > 0), mlp_input.query, post_attention_layernorm, the two post convolutions' conv1d, the
// router's bias. out NULL: count only; blk_at[b] (when given) the block's first index in that order (-1: no
// application). Returns the count, -1 when a tensor has no float data.
typedef struct { const float *src; size_t n; } step_small;
static int step_smalls(const ink2_rt *r, const ink2_step_plan *P, step_small *out, int *blk_at) {
    const int H = r->s.hidden;
    int k = 0;
    bool ok = true;
#define ADD(p_, n_) do { const float *p__ = (p_); if (!p__) ok = false; if (out) { out[k].src = p__; out[k].n = (n_); } k++; } while (0)
    ADD(P->embed_norm->data, (size_t)H);
    ADD(P->final_q->data, (size_t)H);
    ADD(P->norm->data, (size_t)H);
    if (P->msg_q) ADD(P->msg_q->data, (size_t)4 * H * (size_t)(r->s.loop_end - r->s.loop_start));
    for (int b = 0; b < r->s.n_block; b++) {
        int a = 0;
        while (a < P->n_app && P->app[a].block != b) a++;
        if (blk_at) blk_at[b] = a < P->n_app ? k : -1;
        if (a == P->n_app) continue;
        const ink2_step_app *A = &P->app[a];
        for (int rr = 0; rr < (A->global ? 3 : 1); rr++) ADD(A->norm[rr]->data, (size_t)H);
        if (A->read_q) ADD(A->read_q->data, (size_t)A->n_read * H);
        ADD(A->mlp_q->data, (size_t)H);
        ADD(A->post_norm->data, (size_t)H);
        ADD(A->conv[0]->data, (size_t)H * (size_t)r->s.conv_k);
        ADD(A->conv[1]->data, (size_t)H * (size_t)r->s.conv_k);
        ADD(A->br, (size_t)r->s.n_expert);
    }
#undef ADD
    return ok ? k : -1;
}
static size_t step_dev_bytes(const ink2_rt *r) {
    ink2_step_app *apps = calloc((size_t)r->s.n_app, sizeof *apps);
    ink2_step_plan P = { 0 };
    P.app = apps;
    size_t b = 0;
    if (apps && ink2_step_plan_build(&r->s, &r->w, &P) == INK2_OK) {
        const int n = step_smalls(r, &P, NULL, NULL);
        step_small *ss = n > 0 ? malloc(sizeof *ss * (size_t)n) : NULL;
        if (ss && step_smalls(r, &P, ss, NULL) == n) {
            for (int k = 0; k < n; k++) b += dev_alloc_bytes(sizeof(float) * ss[k].n);
            // the program's own allocations, as gpu_ink2_step_set makes them, EACH rounded by the driver's rule (the
            // stage-3 read's F1: a flat allowance holds only while every allocation is under the rounding unit)
            size_t sz[16];
            const int na = gpu_ink2_step_sizes(r->s.n_app, r->s.hidden, r->s.vocab_used, sz);
            for (int k = 0; k < na; k++) b += dev_alloc_bytes(sz[k]);
        }
        free(ss);
    }
    free(apps);
    return b;
}
// R4.48.47 stage A (condition 1): the resident prompt's NEW device bytes at program width Tp, each as the driver allocates
// it: its program's own allocations (gpu_ink2_prompt_sizes, against this handle's scratch: what an alias cannot hold),
// and, when the decode step is not charged, the step's small tensors (the prompt reads them too) and every slot's post
// convolutions' copies. 0 when the walk does not build.
static size_t prompt_dev_bytes(const ink2_rt *r, const gpu_ink2 *h, int Tp, bool step_charged, int n_slots) {
    const ink2_shape *s = &r->s;
    ink2_step_app *apps = calloc((size_t)s->n_app, sizeof *apps);
    gpu_ink2_step_app *ga = calloc((size_t)s->n_app, sizeof *ga);
    ink2_step_plan P = { 0 };
    P.app = apps;
    size_t b = 0;
    if (apps && ga && ink2_step_plan_build(s, &r->w, &P) == INK2_OK) {
        for (int a = 0; a < s->n_app; a++) {
            ga[a].block = apps[a].block; ga[a].loop = apps[a].loop; ga[a].pass = s->app_pass[a];
            ga[a].boundary = apps[a].boundary;
        }
        size_t sz[4];
        const int n = gpu_ink2_prompt_sizes(h, ga, s->n_app, s->loop_start, s->hidden, s->vocab_used, Tp, sz);
        for (int k = 0; k < n; k++) b += dev_alloc_bytes(sz[k]);
        if (n > 0 && !step_charged) {
            const int ns = step_smalls(r, &P, NULL, NULL);
            step_small *ss = ns > 0 ? malloc(sizeof *ss * (size_t)ns) : NULL;
            if (ss && step_smalls(r, &P, ss, NULL) == ns) {
                for (int k = 0; k < ns; k++) b += dev_alloc_bytes(sizeof(float) * ss[k].n);
                b += (size_t)n_slots * dev_alloc_bytes(sizeof(float) * (size_t)s->n_app * 2 * (size_t)(s->conv_k - 1) *
                                                       (size_t)s->hidden);
            } else {
                b = 0;
            }
            free(ss);
        }
        if (n <= 0) b = 0;
    }
    free(apps); free(ga);
    return b;
}
// R4.48.47 stage A (condition 1, the weights-first rule): after a whole placement fits (base bytes against fr), the
// resident prompt's program at the widest width whose bytes also fit: the chunk's (or the TEST-ONLY cap), then halved
// while it stays at least 64. 0: none fits, and the prompt keeps today's route. The placement is decided without it,
// so a prompt buffer never takes a weight off the device.
static int prompt_pick(const ink2_rt *r, const gpu_ink2 *h, size_t T, size_t base, size_t fr, bool step_charged,
                       int n_slots, size_t *pb) {
    *pb = 0;
    const int cap = prompt_t_cap();
    int t = T > (size_t)INT_MAX ? INT_MAX : (int)T;
    if (cap > 0 && cap < t) t = cap;
    for (; t >= 2; t = t / 2 >= 64 ? t / 2 : 0) {
        const size_t b = prompt_dev_bytes(r, h, t, step_charged, n_slots);
        if (b > 0 && base + b <= fr) { *pb = b; return t; }
    }
    return 0;
}
// the step's small tensors up, as device tensors base.. (the copy new, under g_share_mu: no instance reads h->t yet)
static bool step_put(ink2_rt *r, gpu_ink2 *h, int base) {
    ink2_step_app *apps = calloc((size_t)r->s.n_app, sizeof *apps);
    ink2_step_plan P = { 0 };
    P.app = apps;
    bool ok = apps && ink2_step_plan_build(&r->s, &r->w, &P) == INK2_OK;
    const int n = ok ? step_smalls(r, &P, NULL, NULL) : -1;
    step_small *ss = n > 0 ? malloc(sizeof *ss * (size_t)n) : NULL;
    ok = ok && ss && step_smalls(r, &P, ss, NULL) == n;
    for (int k = 0; ok && k < n; k++) ok = gpu_ink2_put(h, ss[k].src, sizeof(float) * ss[k].n, NULL, 0) == base + k;
    free(ss); free(apps);
    return ok;
}
// this instance's device plan: the engine's plan by device index; false (the step declined) when any tensor it needs
// is not this instance's on the device, or a stack's type has no bounded kernel
static bool step_plan_make(ink2_rt *r, int base, gpu_ink2_step_plan *G, gpu_ink2_step_app *GA, ink2_step_mode mode) {
    const ink2_shape *s = &r->s;
    ink2_step_app *apps = calloc((size_t)s->n_app, sizeof *apps);
    int *blk_at = malloc(sizeof(int) * (size_t)s->n_block);
    ink2_step_plan P = { 0 };
    P.app = apps;
    bool ok = apps && blk_at && ink2_step_plan_build(s, &r->w, &P) == INK2_OK && step_smalls(r, &P, NULL, blk_at) > 0;
    ok = ok && step_plan_ok(r, r->gpu, &P, true, mode);
    const int nglob = P.msg_q ? 4 : 3;
    for (int a = 0; ok && a < s->n_app; a++) {
        const ink2_step_app *A = &P.app[a];
        gpu_ink2_step_app *g = &GA[a];
        memset(g, 0, sizeof *g);
        int i = base + blk_at[A->block];
        g->block = A->block; g->global = A->global; g->loop = A->loop; g->pass = s->app_pass[a];
        g->boundary = A->boundary; g->n_read = A->n_read;
        g->i_norm[0] = g->i_norm[1] = g->i_norm[2] = -1;
        for (int rr = 0; rr < (A->global ? 3 : 1); rr++) g->i_norm[rr] = i++;
        g->i_read_q = A->read_q ? i++ : -1;
        g->i_mlp_q = i++; g->i_post_norm = i++; g->i_conv[0] = i++; g->i_conv[1] = i++; g->i_br = i++;
        for (int rr = 0; A->loop && rr < 4; rr++) {
            const ink2_tensor *t[3] = { A->gate[rr][0], A->gate[rr][1], A->gate[rr][2] };   // step_plan_ok checked them
            if (ok) g->gate[rr] = (gpu_ink2_msg_role){ t[0]->dev_i, t[1]->dev_i, t[2]->dev_i, t[0]->qtype, t[1]->qtype,
                                                       t[2]->qtype, 1.0f, 1.0f, 1.0f };
        }
        ok = ok && block_desc(r, &A->blk, &g->blk);
        // the router and the stacks passed step_plan_ok above (the step's: BF16 or NVFP4, the types its bounded kernels
        // take; the prompt's: any the device's T > 1 expert body runs)
        if (ok) {
            g->ir = A->router->dev_i; g->i13 = A->t13->dev_i; g->i2 = A->t2->dev_i;
            g->t13 = A->t13->qtype; g->t2 = A->t2->qtype; g->rb13 = A->t13->q_row_bytes; g->rb2 = A->t2->q_row_bytes;
            g->f13 = A->t13->q_scale != NULL; g->f2 = A->t2->q_scale != NULL;
        }
    }
    if (ok) {
        *G = (gpu_ink2_step_plan){ s->n_app, s->hidden, s->vocab_used, s->n_expert, s->n_used, s->ff, s->conv_k,
                                   s->loop_start, s->loop_end, s->loop_gate_rank, s->eps, s->route_scale, s->gate_cap,
                                   s->up_cap, s->final_cap, ink2_inv_sqrt(s->hidden), base, base + 1, base + 2,
                                   P.msg_q ? base + 3 : -1, P.head->dev_i, P.head->qtype, P.head->q_row_bytes, GA };
        (void)nglob;
    }
    free(apps); free(blk_at);
    return ok;
}
// the post convolutions' copies: up (the host's to the device, after a forward the step did not take) or down (the
// device's to the host, before one, when a step ran last); one transfer each way
static bool post_sync(ink2_rt *r, int up) {
    const int K1 = r->s.conv_k - 1, H = r->s.hidden;
    const size_t one = (size_t)K1 * (size_t)H;
    if (!r->post_stage || !r->kv) return false;
    if (!up && !gpu_ink2_kv_post_sync(r->kv, r->post_stage, 0)) return false;
    for (int a = 0; a < r->s.n_app; a++)
        for (int k = 0; k < 2; k++) {
            float *hs = ink2_cache_post_hist(&r->s, &r->c, a, k), *st = r->post_stage + ((size_t)a * 2 + (size_t)k) * one;
            if (!hs) return false;
            if (up) memcpy(st, hs, sizeof(float) * one); else memcpy(hs, st, sizeof(float) * one);
        }
    if (up) r->n_post_up++;
    return !up || gpu_ink2_kv_post_sync(r->kv, r->post_stage, 1);
}
// the engine's step op: declines (1) unless this instance's step is on and its sequence's blocks are the device's; a
// decline with the device's histories newer brings them down first (the forward that runs instead reads the host's)
static int dev_step(void *dev, int p0, const float *emb_row, float *logits) {
    ink2_rt *r = dev;
    if (!r->step_on && !r->prompt_on) return 1;
    if (r->gpu_err) return -1;
    // R4.48.47 stage A: the prepare call brings the device's histories down after a resident prompt too, when the
    // instance runs no decode step (the forward that runs instead reads the host's)
    if (p0 < 0 || (p0 > 0 && !r->seq_block) || !r->step_on) {   // the prepare call, or a sequence begun on 2a's path: the host's turn
        if (r->post_dev_newer) {
            if (!post_sync(r, 0)) { r->gpu_err = true; return -1; }
            r->post_dev_newer = false;
        }
        return 1;
    }
    r->seq_block = true;
    const bool inj = r->n_step_try++ == r->step_fail_at;   // TEST-ONLY: an injected failure, as the other device ops'
    if (inj || !gpu_ink2_step_readout(r->gpu, r->kv, p0, emb_row, logits, r->cur_m)) {
        if (!r->gpu_err) fprintf(stderr, "error: inkling2_loop: the decode step at position %d failed on the device\n", p0);
        r->gpu_err = true;
        return -1;
    }
    r->post_dev_newer = true;
    r->last_was_step = true;
    r->n_step++;
    return 0;
}
// R4.48.47 stage A: the engine's prompt op: a chunk of T > 1 positions through the resident prompt, in pieces of at
// most the program's width, as equal as they come (ceil(T / width) of them: never a piece of one row while the width
// is at least 4, which the fit and the TEST-ONLY cap keep). Declines (1) unless this instance's program is on and its
// sequence's blocks are the device's.
static int dev_prompt(void *dev, int p0, int T, const float *emb_rows, float *logits, int last_only) {
    ink2_rt *r = dev;
    if (!r->prompt_on || T < 2) return 1;
    if (r->gpu_err) return -1;
    if (p0 > 0 && !r->seq_block) return 1;   // a sequence begun on 2a's path continues there
    r->seq_block = true;
    if (r->post_host_newer) {   // the host ran a chunk since the last program: its histories go up first, once
        if (!post_sync(r, 1)) { r->gpu_err = true; return -1; }
        r->post_host_newer = false;
    }
    const int H = r->s.hidden, V = r->s.vocab_used, np = (T + r->prompt_T - 1) / r->prompt_T;
    for (int k = 0, done = 0; k < np; k++) {
        const int n = (T - done) / (np - k);
        float *lg = !logits ? NULL : last_only ? (k == np - 1 ? logits : NULL) : logits + (size_t)done * (size_t)V;
        // a program call runs one expert body an application: they count as the per-op route's do, and the TEST-ONLY
        // RUNNER_INKLING2_CUDA_TEST_EXP_FAIL=k fails the call that holds the k-th (a device failure, as dev_moe's)
        const bool inj = r->exp_fail_at >= r->n_exp && r->exp_fail_at < r->n_exp + r->s.n_app;
        r->n_exp += r->s.n_app;
        if (inj || !gpu_ink2_prompt(r->gpu, r->kv, p0 + done, n, emb_rows + (size_t)done * (size_t)H, lg, last_only)) {
            if (!r->gpu_err) fprintf(stderr, "error: inkling2_loop: the prompt at positions %d..%d failed on the device\n",
                                     p0 + done, p0 + done + n - 1);
            r->gpu_err = true;
            return -1;
        }
        if (n < r->min_piece) r->min_piece = n;
        done += n;
    }
    r->post_dev_newer = true;
    r->last_was_step = true;   // a chunk the device took: its histories are the newer
    r->n_prompt++;
    return 0;
}
static void ink2_format_share_key(char *key, size_t cap, const char *path, uint64_t fsize, uint64_t fino, int64_t fmt,
                                  bool cpu_moe, const char *dev, int n_ctx, int n_batch, int kv_kind, int n_slots,
                                  int reserve_vram_pct) {
    const char *pf = getenv("RUNNER_INKLING2_CUDA_TEST_PUT_FAIL"), *ne = getenv("RUNNER_INKLING2_CUDA_TEST_NO_EXP");
    const char *capv = getenv("RUNNER_INKLING2_CUDA_TEST_FREE"), *nav = getenv("RUNNER_INKLING2_CUDA_TEST_NO_ATTN");
    const char *nbv = getenv("RUNNER_INKLING2_CUDA_TEST_NO_BLOCK"), *osbv = getenv("RUNNER_TEST_GPU_OS_BUDGET");
    const bool step_req = step_requested();
    const bool prompt_req = prompt_dev_requested();
    const char *phv = getenv("RUNNER_INKLING2_CUDA_TEST_PROMPT_HEAD_COLS"),
               *ppv = getenv("RUNNER_INKLING2_CUDA_TEST_PROMPT_POISON"),
               *atv = getenv("RUNNER_INKLING2_CUDA_TEST_NO_ATTN_TILE"),
               *dcv = getenv("RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE"),
               *dwv = ink2_switch_state(getenv("RUNNER_INKLING2_CUDA_DECODE_WIDE")),
               *dgv = ink2_switch_state(getenv("RUNNER_INKLING2_CUDA_DENSE_GROUP")),
               *umv = ink2_switch_state(getenv("RUNNER_INKLING2_CUDA_UPLOAD_MERGE")),
               *rbv = ink2_switch_state(getenv("RUNNER_INKLING2_CUDA_DENSE_RB")),
               *trv = getenv("RUNNER_TEST_INK2_TIER_ROWS");
    snprintf(key, cap,
             "%s|%llu|%llu|%lld|moe %d|%s|c %d|b %d|kv %d|slots %d|rsv %d|osb %s|pf %s|ne %s|cap %s|na %s|nb %s|"
             "st %d|pd %d|pt %d|ph %s|pp %s|at %s|dc %s|dw %s|dg %s|um %s|rb %s|tr %s",
             path, (unsigned long long)fsize, (unsigned long long)fino, (long long)fmt, cpu_moe ? 1 : 0, dev,
             n_ctx, n_batch, kv_kind, n_slots, reserve_vram_pct, osbv ? osbv : "", pf ? pf : "", ne ? ne : "",
             capv ? capv : "", nav ? nav : "", nbv ? nbv : "", step_req ? 1 : 0, prompt_req ? 1 : 0, prompt_t_cap(),
             phv ? phv : "", ppv ? ppv : "", atv ? atv : "", dcv ? dcv : "", dwv, dgv, umv, rbv, trv ? trv : "");
}
static int cuda_bind(ink2_rt *r, model_t *m, const model_params *p) {
    if (r->c.kv == INK2_KV_RT) {   // TEST-ONLY: the round trip is the CPU routes' reference, never a device ring's
        fprintf(stderr, "note: RUNNER_INKLING2_TEST_KV_RT is the CPU routes' alone; running on the CPU\n");
        return 0;
    }
    if (!ink2_device_requested()) {
#ifdef RUNNER_GPU_METAL
        const char *cuda = getenv("RUNNER_INKLING2_CUDA");
        if (cuda && !strcmp(cuda, "1")) {
            snprintf(m->route_fallback, sizeof m->route_fallback, "no CUDA device for inkling2_loop");
            fprintf(stderr, "note: no CUDA device for inkling2_loop; running on the CPU\n");
            return 0;
        }
        fprintf(stderr, "note: inkling2_loop is running on the CPU; " INK2_DEVICE_HELP "\n");
#elif defined(RUNNER_GPU_CUDA)
        const char *metal = getenv("RUNNER_INKLING2_METAL");
        if (metal && !strcmp(metal, "1")) {
            snprintf(m->route_fallback, sizeof m->route_fallback, "no Metal device for inkling2_loop");
            fprintf(stderr, "note: no Metal device for inkling2_loop; running on the CPU\n");
            return 0;
        }
        fprintf(stderr, "note: inkling2_loop is running on the CPU; " INK2_DEVICE_HELP "\n");
#else
        fprintf(stderr, "note: inkling2_loop is running on the CPU; " INK2_DEVICE_HELP "\n");
#endif
        return 0;
    }
    if (r->route != 'F') {
        snprintf(m->route_fallback, sizeof m->route_fallback, "reference route runs on CPU");
        fprintf(stderr, "note: inkling2_loop runs on " INK2_DEV " from the fast route's stored rows only; the reference route "
                        "runs on the CPU\n");
        return 0;
    }
    const char *a8 = getenv("RUNNER_INKLING2_ACT8");
    if (a8 && *a8 && strcmp(a8, "0")) {
        snprintf(m->route_fallback, sizeof m->route_fallback, "RUNNER_INKLING2_ACT8 runs on CPU");
        fprintf(stderr, "note: the 8-bit control (RUNNER_INKLING2_ACT8) is the CPU's; running on the CPU\n");
        return 0;
    }
    char dev[160] = "";
    if (!gpu_available(dev, sizeof dev)) {
        snprintf(m->route_fallback, sizeof m->route_fallback, "no " INK2_DEV " device for inkling2_loop");
        fprintf(stderr, "note: no " INK2_DEV " device for inkling2_loop; running on the CPU\n");
        return 0;
    }
    const int n_slots = p->n_seq > 1 ? p->n_seq : 1;
    uint64_t fsize = 0, fino = 0;
    int64_t fmt = 0, fct = 0;
    int ferr = 0;
    if (!m->path || !plat_file_identity(m->path, &fsize, &fino, &fmt, &fct, &ferr)) {
        snprintf(m->route_fallback, sizeof m->route_fallback, "file identity unknown");
        fprintf(stderr, "note: inkling2_loop's file identity is unknown; running on the CPU\n");
        return 0;
    }
    // The test request changes the device allocations, so it is part of the share key.
    const bool step_req = step_requested();
    // R4.48.47 stage A (condition 2): the resident prompt's request, in the key beside the step's, read on its own
    const bool prompt_req = prompt_dev_requested();
    char key[1280];
    ink2_format_share_key(key, sizeof key, m->path, fsize, fino, fmt, p->cpu_moe, dev, m->n_ctx, m->n_batch,
                          r->c.kv, n_slots, p->reserve_vram_pct);
    pthread_mutex_lock(&g_share_mu);
    ink2_share *sh = NULL;
    for (ink2_share *q = g_shares; q; q = q->next)
        if (!strcmp(q->key, key)) { sh = q; break; }
    bool made = false;
    if (!sh) {
        sh = calloc(1, sizeof *sh);
        if (!sh) {
            pthread_mutex_unlock(&g_share_mu);
            snprintf(m->route_fallback, sizeof m->route_fallback, "out of memory binding inkling2_loop");
            fprintf(stderr, "note: out of memory binding inkling2_loop; running on the CPU\n");
            return 0;
        }
        snprintf(sh->key, sizeof sh->key, "%s", key);
        sh->kv_explicit  = r->kv_explicit;
        sh->kv_auto_q8   = r->kv_auto_q8;
        sh->kv_auto_step = r->kv_auto_step;
        share_place(sh, r, p->cpu_moe, m->n_batch, m->n_ctx, n_slots, dev, step_req, prompt_req, p->reserve_vram_pct, NULL);
        // D1d.3b: the step's small tensors after the block's, while the copy is new (no instance reads it yet)
        sh->step_base = -1;
        // R4.48.47 stage A: and when the resident prompt's program was fitted (it reads the same small tensors)
        if (sh->placed == 'W' && sh->block_dev && sh->gpu &&
            ((step_req && step_can_run(r, sh->gpu, STEP_DECODE)) || sh->prompt_T > 0)) {
            const int base = sh->n_views + r->s.n_block * GI2_NF;
            if (step_put(r, sh->gpu, base)) sh->step_base = base;
        }
        sh->next = g_shares;
        g_shares = sh;
        made = true;
    }
    sh->refs++;
    r->share = sh;
    r->placed = sh->placed;
    r->need = sh->need;
    if (sh->placed == 'C') {
        pthread_mutex_unlock(&g_share_mu);
        snprintf(m->route_fallback, sizeof m->route_fallback, "%s", sh->why[0] ? sh->why : "no CUDA placement fits");
        fprintf(stderr, "note: %s; running on the CPU%s\n", sh->why, n_slots > 1 ? " (every slot)" : "");
        return 0;
    }
    r->gpu = sh->gpu;
    if (!made) {   // join the copy: this instance's views, in the file's walk order, as device tensors 0..n-1
        const int n = sh->n_views;
        r->dev_of = calloc((size_t)n, sizeof *r->dev_of);
        r->n_dev = 0;
        memcpy(r->lad, sh->lad, sizeof r->lad);   // R4.48.59: the copy's ladder, so the walk sees its views
        r->lad_n = sh->lad_n;
        dev_walk a = { r, sh->placed == 'M', 0, n, -1, 0, 0, 0, true, 0, 0, 0, 0, 0, 0, 0, { 0 }, 0, 0, 0 };
        if (!r->dev_of || ink2g_each_view(r->g, dev_put, &a) || r->n_dev != n) {
            free(r->dev_of); r->dev_of = NULL; r->n_dev = 0;
            pthread_mutex_unlock(&g_share_mu);
            fprintf(stderr, "error: inkling2_loop: this instance's views do not match the device copy its placement holds "
                            "on %s; the load is refused (never a CPU instance beside device ones)\n", dev);
            return -1;
        }
    }
    // the instance's own device functions, read-only, in place before any of its views is marked: a forward reads
    // them through its own views and cache only, so no other instance's bind writes what it reads
    static const ink2_dev_ops ops = { dev_lin_scaled, dev_experts, dev_attn, dev_block, dev_msg, dev_moe, dev_step,
                                      dev_prompt, .lora = dev_lora,
#ifdef RUNNER_GPU_METAL
                                      .lin_group = dev_lin_group,
                                      .lin_chain = dev_lin_chain,
#endif
                                    };
    r->hdr.ops = &ops;
    const char *hd = getenv("RUNNER_TEST_INK2_HOST_DELTA");
    r->lora_on = gpu_ink2_lora_ok(r->gpu) && !(hd && !strcmp(hd, "1"));
    if (!dev_mark(r)) {
        pthread_mutex_unlock(&g_share_mu);
        fprintf(stderr, "error: inkling2_loop: this instance's views could not be marked for the device; the load is "
                        "refused\n");
        return -1;
    }
    pthread_mutex_unlock(&g_share_mu);
    // step 2a: this instance's K/V rings on the device (the fit counted them for every slot), the host rings freed:
    // the device holds the only copy, so a device failure refuses (never a host core with a missing cache)
    if (sh->attn_dev) {
        int *rows = malloc(sizeof(int) * (size_t)r->s.n_app), *cw = malloc(sizeof(int) * (size_t)r->s.n_app);
        // R4.48.8.5: the rings in the cache's kind, each slot's sliding ones packed into one allocation per side,
        // and any spilled global rings mapped in UVA zero-copy pinned host RAM (pack == 2); free the host cache rings
        // first so long-context pinned allocations never double-hold 17 GiB transiently.
        for (int a = 0; a < r->s.n_app; a++) {
            free(r->c.k[a]); r->c.k[a] = NULL;
            free(r->c.v[a]); r->c.v[a] = NULL;
        }
        unsigned char *pack = malloc((size_t)r->s.n_app);
        int *drows = malloc(sizeof(int) * (size_t)r->s.n_app);
        for (int a = 0; rows && cw && pack && drows && a < r->s.n_app; a++) {
            rows[a] = r->c.rows[a]; cw[a] = app_c(&r->s, a);
            drows[a] = rows[a];
            if (!ink2_app_global(&r->s, a)) {
                pack[a] = 1;
            } else if (a < 64 && sh->kv_dev_rows[a] >= 0 && sh->kv_dev_rows[a] < rows[a]) {
                drows[a] = sh->kv_dev_rows[a];
                pack[a] = sh->kv_dev_rows[a] > 0 ? 3 : 2;
            } else {
                pack[a] = (a < 64 && ((sh->host_kv_mask >> a) & 1ULL)) ? 2 : 0;
                if (pack[a] == 2) drows[a] = 0;
            }
        }
        if (r->c.kv == INK2_KV_Q8 && !gpu_ink2_kvq8_ok(r->gpu))
            fprintf(stderr, "error: inkling2_loop --kv q8: this build's " INK2_DEV " library has no q8 ring kernels\n");
        r->kv = rows && cw && pack && drows
              ? gpu_ink2_kv_new_tiered(r->gpu, r->s.n_app, rows, cw, sh->block_dev ? r->s.conv_k - 1 : 0,
                                       r->c.kv == INK2_KV_Q8 ? 1 : 0, pack, drows)
              : NULL;
        free(rows); free(cw); free(pack); free(drows);
        if (!r->kv) {
            fprintf(stderr, "error: inkling2_loop: this instance's K/V rings could not be put on %s after the fit "
                            "counted them; the load is refused (never a CPU instance beside device ones)\n", dev);
            return -1;
        }
        const char *af = getenv("RUNNER_INKLING2_CUDA_TEST_ATTN_FAIL");
        r->attn_fail_at = af && *af ? atol(af) : -1;
        r->n_attn = 0;
        r->attn_on = true;
        r->c.dev = r;   // the engine hands this cache's core to dev_attn with this instance
        // step 2b: this instance's small tensors marked as the copy's device tensors n_views.., then the whole block
        // on the device when every layer's block views are on it too (an F16 file's are not: 2a's path)
        bool all = sh->block_dev;
        for (int b = 0; all && b < r->s.n_block; b++) {
            for (int k = 0; all && k < GI2_NF; k++) {
                const ink2_tensor *t = small_get(r, b, k);
                all = t && !ink2g_set_dev(r->g, t, r, sh->n_views + b * GI2_NF + k);
            }
            for (int k = 0; all && k < GI2_NV; k++) {
                const ink2_tensor *t = block_view(r, b, k);
                if ((k == GI2_KD || k == GI2_VD) && !r->s.block_global[b]) continue;
                all = t && t->dev == r;
            }
        }
        r->block_on = all;
        r->n_block_calls = 0;
        // D1a: the loop's message steps on the device (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_MSG=1 keeps them on the
        // host, the baseline; an instance's own choice, not the copy's: no part of the share key)
        const char *nm = getenv("RUNNER_INKLING2_CUDA_TEST_NO_MSG");
        const bool per_op_groups = INK2_METAL && !step_req && !prompt_req;
        r->msg_on = !per_op_groups && gpu_ink2_msg_ok(r->gpu) && !(nm && !strcmp(nm, "1"));
        r->n_msg_calls = 0;
        const char *mf = getenv("RUNNER_INKLING2_CUDA_TEST_MSG_FAIL");
        r->msg_fail_at = mf && *mf ? atol(mf) : -1;
        // D1b: the router on the device (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_ROUTER=1 keeps it on the host, the
        // baseline: an instance's own choice, no part of the share key)
        const char *nr = getenv("RUNNER_INKLING2_CUDA_TEST_NO_ROUTER");
        r->route_on = !per_op_groups && gpu_ink2_route_ok(r->gpu) && !(nr && !strcmp(nr, "1"));
        r->n_route = 0;
    }
    const char *nf = getenv("RUNNER_INKLING2_CUDA_TEST_NO_FACTOR");
    r->no_factor = nf && !strcmp(nf, "1");
    const char *lf = getenv("RUNNER_INKLING2_CUDA_TEST_LIN_FAIL");
    r->lin_fail_at = lf && *lf ? atoi(lf) : -1;
    r->n_lin = 0;
    r->n_exp = 0;
    const char *xf = getenv("RUNNER_INKLING2_CUDA_TEST_EXP_FAIL");
    r->exp_fail_at = xf && *xf ? atol(xf) : -1;
    r->exp_on = sh->exp_dev;
    r->prompt_req = prompt_req;   // R4.48.47 stage A (condition 2)
    // D1d.3b (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_STEP=1): the resident decode step, when every op of the
    // chain is this instance's on the device and the copy holds the step's small tensors
    if (step_req && sh->step_base >= 0 && r->kv && r->block_on && r->msg_on && r->route_on && r->exp_on) {
        gpu_ink2_step_app *ga = malloc(sizeof *ga * (size_t)r->s.n_app);
        gpu_ink2_step_plan gp;
        const size_t one = (size_t)(r->s.conv_k - 1) * (size_t)r->s.hidden;
        r->post_stage = malloc(sizeof(float) * one * 2 * (size_t)r->s.n_app);
        r->step_on = ga && r->post_stage && step_plan_make(r, sh->step_base, &gp, ga, STEP_DECODE) && gpu_ink2_step_set(r->gpu, &gp) &&
                     gpu_ink2_kv_post_init(r->kv, r->s.hidden, r->s.conv_k - 1);
        free(ga);
        if (!r->step_on) { free(r->post_stage); r->post_stage = NULL; }
        r->post_dev_newer = false;
        r->n_step = 0;
        r->n_step_try = 0;
        const char *sf = getenv("RUNNER_INKLING2_CUDA_TEST_STEP_FAIL");
        r->step_fail_at = sf && *sf ? atol(sf) : -1;
    }
    // R4.48.47 stage A: the resident prompt, when the fit chose a width for it and every op of the chain is this
    // instance's on the device; the post convolutions' copies are set up here when no decode step did it
    r->prompt_on = false;
    r->n_prompt = 0;
    r->min_piece = INT_MAX;
    r->n_post_up = 0;
    r->post_host_newer = false;
    if (prompt_req && sh->prompt_T > 0 && sh->step_base >= 0 && r->kv && r->block_on && r->msg_on && r->route_on &&
        r->exp_on) {
        gpu_ink2_step_app *ga = malloc(sizeof *ga * (size_t)r->s.n_app);
        gpu_ink2_step_plan gp;
        bool ok = ga && step_plan_make(r, sh->step_base, &gp, ga, STEP_PROMPT) && gpu_ink2_prompt_set(r->gpu, &gp, sh->prompt_T);
        if (ok && !r->step_on) {
            const size_t one = (size_t)(r->s.conv_k - 1) * (size_t)r->s.hidden;
            r->post_stage = malloc(sizeof(float) * one * 2 * (size_t)r->s.n_app);
            ok = r->post_stage && gpu_ink2_kv_post_init(r->kv, r->s.hidden, r->s.conv_k - 1);
            if (!ok) { free(r->post_stage); r->post_stage = NULL; }
            r->post_dev_newer = false;
        }
        free(ga);
        r->prompt_on = ok;
        r->prompt_T = ok ? sh->prompt_T : 0;
    }
    char hosted[640] = "";
    if (sh->host_n > 0) {   // R4.48.37: say which weights the device does not hold
        char tl[200];
        type_list(sh->host_types, tl, sizeof tl);
        snprintf(hosted, sizeof hosted, "; %d tensors (%s) stay on the host, their products on the CPU", sh->host_n, tl);
    }
    if (sh->lad_n > 0) {   // R4.48.59: how many, the rule, and what would bring them back
        const size_t o = strlen(hosted);
        snprintf(hosted + o, sizeof hosted - o, "; %d expert stacks stay on the host by the ladder (outside the loop "
                 "first, the larger first: every weight on the device is %.0f MiB short; a smaller -c or -b that frees as "
                 "much puts them on the device)", sh->lad_n, sh->lad_short / 1048576.0);
    }
    char rsv_note[224] = "";   // R6.139 / R6.141: reservation and/or binding OS budget, beside what it keeps free
    if (sh->reserve_pct > 0)
        snprintf(rsv_note, sizeof rsv_note, "; within --reserve vram=%d (%.2f GB)", sh->reserve_pct, sh->reserve_b / 1e9);
    if (sh->os_bound) {
        const size_t o = strlen(rsv_note);
        snprintf(rsv_note + o, sizeof rsv_note - o,
                 "; bounded by OS video-memory budget (%.2f GB of %.2f GB in use, %.2f GB available)",
                 sh->os_usage / 1e9, sh->os_budget / 1e9, sh->os_avail / 1e9);
    }
    fprintf(stderr, "inkling2_loop: the weights on " INK2_DEV " (%s): %d tensors, %.3f GB, their stored rows%s; their products "
                    "on the device%s; %s%s%s%s; %zu MiB of the device "
                    "kept free%s\n", dev, r->n_dev,
            gpu_ink2_bytes(r->gpu) / 1e9, made ? "" : ", shared with this file's other instances",
            sh->exp_dev ? " and each layer's expert body whole" : "",
            r->block_on ? "device attention blocks" : r->attn_on ? "device attention core" : "host attention",
            sh->placed == 'M' ? "; the expert stacks on the host" : "", hosted,
            r->no_factor ? "; TEST-ONLY: the expert factor left out" : "", model_inkling2_cuda_kept() >> 20, rsv_note);
    if (made && p->cpu_moe && p->cpu_moe_layers != CPU_MOE_ALL) {
        // R4.48.67: the route reads only the bare flag; say so, once per copy, with the value as given
        if (p->cpu_moe_layers == CPU_MOE_AUTO)
            fprintf(stderr, "inkling2_loop: --cpu-moe auto is not read on this route; every expert stack stays on the host, as a bare --cpu-moe\n");
        else
            fprintf(stderr, "inkling2_loop: --cpu-moe %d is not read on this route; every expert stack stays on the host, as a bare --cpu-moe\n", p->cpu_moe_layers);
    }
    {
        const char *lg_ = getenv("RUNNER_INKLING2_CUDA_TEST_LOGITS_G");
        if (lg_ && *lg_) pthread_once(&retired_logits_warning_once, warn_retired_logits_switch);
    }
    // R4.48.64.21: a prompt chunk's attention takes the two-pass core only at head_dim 128 with 3 heads a K/V head, and
    // only where the card gives its kernels their shared memory; otherwise the pair over the stored logits, whose floor
    // holds one query's row at this context (a deep prompt runs in groups of few queries), and the load says why
    if (made && sh->attn_dev) {
        const ink2_shape *sp_ = &r->s;
        const bool shape_ok = INK2_METAL ||
                              (sp_->head_dim == 128 && sp_->n_head == 3 * sp_->n_kv && sp_->swa_head_dim == 128 &&
                               sp_->swa_n_head == 3 * sp_->swa_n_kv);
        const char *why = shape_ok ? gpu_ink2_prompt_core_why(r->gpu)
                                   : "this file's attention is not head_dim 128 with 3 heads a K/V head";
        if (why)
            fprintf(stderr, "inkling2_loop: the prompt's attention runs the pair over stored logits, not the two-pass core "
                            "(%s): the logits hold one query's row at %d keys, so a deep prompt runs a few queries at a "
                            "time\n", why, m->n_ctx);
    }
    // R4.48.47 stage A: the load line says which program width the loader chose for the resident prompt, or why the
    // prompt keeps today's route
    if (r->prompt_on)
        fprintf(stderr, "inkling2_loop: the resident prompt on the device, a program of %d positions a call (%.3f GB)\n",
                r->prompt_T, sh->prompt_b / 1e9);
    else
        fprintf(stderr, "inkling2_loop: the prompt keeps today's route (%s)\n",
                !prompt_req ? "RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV=1" : sh->prompt_T > 0 ? "its chain is not all on the device"
                : sh->prompt_why ? sh->prompt_why : "no program was fitted");
    // TEST-ONLY RUNNER_INKLING2_CUDA_TEST_PLACEMENT=FILE: the views this instance holds on the device, one name a line in
    // the copy's order (a placement compared by tensor list: the resident prompt never moves a weight)
    {
        const char *pf_ = getenv("RUNNER_INKLING2_CUDA_TEST_PLACEMENT");
        FILE *f = pf_ && *pf_ ? plat_fopen(pf_, "w") : NULL;
        for (int i = 0; f && i < r->n_dev; i++) fprintf(f, "%s\n", r->dev_of[i]->name);
        if (f) fclose(f);
    }
    return 1;
}

// the host's cache bytes, one figure for the runtime's line and the fit (the second read of 2a): ink2_cache_bytes,
// less the K/V rings an instance holds on the device (G2b step 2a; the host keeps the convolution histories)
static size_t host_cache_bytes(const ink2_rt *r) {
    size_t b = r->cache_ok ? ink2_cache_bytes(&r->c, &r->s) : 0;
    if (r->kv)
        for (int a = 0; a < r->s.n_app && b; a++) {
            const size_t kvb = 2 * sizeof(float) * (size_t)r->c.rows[a] * (size_t)app_c(&r->s, a);
            b = b > kvb ? b - kvb : 0;
        }
    return b;
}
// R4.48.17: the most the decoded-expert cache can hold: every expert of every layer decoded to float32 (gate_up
// [2F][H] and down [H][F] each). The cache maps its budget lazily, so it holds at most this, whatever the budget.
static uint64_t experts_decoded_bytes(const ink2_shape *s) {
    return 4ull * (uint64_t)s->n_block * (uint64_t)s->n_expert * (3ull * (uint64_t)s->ff * (uint64_t)s->hidden);
}
static uint64_t expert_cache_held(const ink2_shape *s, uint64_t budget) {
    const uint64_t cap = experts_decoded_bytes(s);
    return budget < cap ? budget : cap;
}
// RUNNER_INKLING2_ROUTE, read at each load: unset, empty or "fast" the fast route; "reference" the reference; 0 for
// anything else (refused with a sentence)
static char route_of_env(void) {
    const char *v = getenv("RUNNER_INKLING2_ROUTE");
    if (!v || !*v || !strcmp(v, "fast")) return 'F';
    if (!strcmp(v, "reference")) return 'R';
    return 0;
}
static const char *route_words(char route) {
    return route == 'F' ? "the fast CPU route (the weights in their file formats, decoded at use; float32 activations; "
                          "vectorized sums)"
                        : "the serial float32 engine on the CPU (RUNNER_INKLING2_ROUTE=reference)";
}

bool model_inkling2_bind(model_t *m, const model_params *p) {
    char why[512] = { 0 };
    ink2_rt *r = calloc(1, sizeof *r);
    if (!r) { fprintf(stderr, "error: out of memory loading an inkling2_loop model\n"); return false; }
    r->route = route_of_env();
    if (r->route && p && p->train && r->route != 'R') {
        // the LoRA backward (src/inkling2_bwd.c) reads the matrices as float32: a training load takes the reference route
        fprintf(stderr, "inkling2_loop: training runs on the reference route (the serial float32 engine), whose float32 "
                        "matrices the backward reads\n");
        r->route = 'R';
    }
    if (!r->route) {
        fprintf(stderr, "error: RUNNER_INKLING2_ROUTE is \"%s\"; it takes \"fast\" (the default) or \"reference\"\n",
                getenv("RUNNER_INKLING2_ROUTE"));
        free(r);
        return false;
    }
    r->g = ink2g_attach(&m->gf, &r->s, why, sizeof why);
    if (!r->g) {
        fprintf(stderr, "error: this inkling2_loop file is refused: %s\n", why);
        free(r);
        return false;
    }
    // RUNNER_INKLING2_ACT8=1 (TEST-ONLY, the fast route's control): every activation through 8 bits before a product
    const char *a8 = getenv("RUNNER_INKLING2_ACT8");
    r->act8 = r->route == 'F' && a8 && *a8 && strcmp(a8, "0");
    ink2g_set_route(r->g, r->route == 'F', r->act8);
    size_t decoded = 0;
    if (ink2g_decode_all(r->g, &decoded)) {
        fprintf(stderr, "error: an inkling2_loop tensor could not be decoded to float32\n");
        ink2g_close(r->g);
        free(r);
        return false;
    }
    r->dense_bytes = ink2g_matrix_bytes(r->g);
    r->small_bytes = decoded - r->dense_bytes;
    ink2g_weights(r->g, &r->inner);
    m->ink2 = r;
    snprintf(m->arch, sizeof m->arch, "inkling2_loop");
    m->ad = arch_find("inkling2_loop");
    // what the engine, the sampler and the server read from model_t; no llama-style layer is bound (n_layer 0)
    m->n_layer = 0;
    m->n_embd = r->s.hidden;
    m->n_head = r->s.n_head;
    m->n_head_kv = r->s.n_kv;
    m->head_dim = r->s.head_dim;
    m->n_ff = r->s.ff;
    m->n_vocab = r->s.vocab_used;
    m->n_ctx_train = (int)gguf_get_u32(&m->gf, "inkling2_loop.context_length", 0);
    if (m->n_ctx_train <= 0) m->n_ctx_train = 4096;
    m->n_expert = r->s.n_expert;
    m->n_expert_used = r->s.n_used;
    fprintf(stderr, "inkling2_loop: %d layers, %d applications (loop %d..%d x %d passes), %d experts (%d used), "
                    "%s; %.2f GB of float32 matrices and %.3f GB of small float32 tensors decoded\n",
            r->s.n_block, r->s.n_app, r->s.loop_start, r->s.loop_end, r->s.loop_passes, r->s.n_expert, r->s.n_used,
            route_words(r->route), r->dense_bytes / 1e9, r->small_bytes / 1e9);
    return true;
}

static size_t env_bytes(const char *k, size_t dflt) {
    const char *v = getenv(k);
    if (!v || !*v) return dflt;
    char *end = NULL;
    double x = strtod(v, &end);
    size_t mul = 1;
    if (end && (*end == 'K' || *end == 'k')) mul = 1024;
    else if (end && (*end == 'M' || *end == 'm')) mul = 1024 * 1024;
    else if (end && (*end == 'G' || *end == 'g')) mul = 1024ull * 1024 * 1024;
    return (size_t)(x * (double)mul);
}

// R4.48.20: runtime and --info fit share the batch default (clamped to n_ctx) so they cannot disagree;
// on CUDA with full-scale MoE (>= 32 experts) the default takes the GPU rule (512 on >= 12 GB RAM), else 256.
static int ink2_batch_default(int n_batch, int n_ctx, int n_expert, const model_params *p) {
    if (n_batch <= 0) {
#if defined(RUNNER_GPU_CUDA) || defined(RUNNER_GPU_METAL)
        const bool dev = n_expert >= 32 && route_of_env() == 'F' && p && p->gpu_mode != GPU_OFF && ink2_device_requested();
#else
        const bool dev = false; (void)n_expert; (void)p;
#endif
        n_batch = dev ? model_batch_default(GPU_AUTO, plat_ram_bytes()) : 256;
    }
    if (n_batch > n_ctx) n_batch = n_ctx;
    return n_batch;
}

// R4.48.8.5: the K/V cache's storage from --kv. f32 is this engine's own (the default, and --kv f32); --kv q8 stores
// q8_0 rows when every head_dim is a multiple of 32. The house's other formats (f16, k8v4, fp4) are not this engine's,
// and an asked one keeps f32 with a note, as an incompatible format does elsewhere. q8 holds on the CUDA route too: its
// rings are held to the CPU's q8 cache by gate (c) (tests/test_inkling2_cuda.c). TEST-ONLY RUNNER_INKLING2_TEST_KV_RT=1:
// float32 rows holding each row's q8 round trip (gate (a)).
static const char *kv_kind_name(int kind) { return kind == INK2_KV_Q8 ? "q8" : kind == INK2_KV_RT ? "f32 round trip" : "f32"; }
// the kind for a shape, a route and the asked --kv, with the sentence a load prints as a note and the fit as a line
// (empty when there is none to say). The TEST-ONLY round trip is the runtime's alone.
static int kv_kind_pick(const ink2_shape *s, char route, int n_ctx, const model_params *p, char *note, size_t nn) {
    note[0] = 0;
    if (p->kv_fp4 || p->kv_split || p->kv_f16) {
        snprintf(note, nn, "inkling2_loop's K/V cache is f32 or q8; --kv %s is not one of its formats, so it keeps f32",
                 p->kv_fp4 ? "fp4" : p->kv_split ? "k8v4" : "f16");
        return INK2_KV_F32;
    }
    if (!p->kv_q8) {
        if (!p->kv_given && !p->kv_f32 && !p->train && route == 'F' && n_ctx >= 32768 &&
            ink2_kv_kind_ok(s, INK2_KV_Q8)) {
            snprintf(note, nn, "inkling2_loop auto-selected q8 K/V for -c %d (pass --kv f32 for unquantized f32 K/V)",
                     n_ctx);
            return INK2_KV_Q8;
        }
        return INK2_KV_F32;
    }
    if (!ink2_kv_kind_ok(s, INK2_KV_Q8)) {
        snprintf(note, nn, "inkling2_loop --kv q8 needs every head_dim to be a multiple of 32 (this file's are %d and %d); "
                 "it keeps f32", s->head_dim, s->swa_head_dim);
        return INK2_KV_F32;
    }
    return INK2_KV_Q8;
}
static const char RING_NOTE[] = "inkling2_loop's sliding applications always keep a window ring (window - 1 + batch "
                                "rows); --kv-ring off changes nothing";
// a cache's K/V and convolution bytes: the figure --info fit predicts (ink2_cache_plan_bytes), from the live rows
static uint64_t cache_kv_bytes(const ink2_cache *c) {
    uint64_t n = 0;
    for (int a = 0; a < c->n_app; a++) n += 2 * (uint64_t)c->rows[a] * c->rb[a] + (uint64_t)c->conv_floats[a] * sizeof(float);
    return n;
}

static bool fit_device(const char *path, const char *dev, int n_ctx, int n_batch, int slots, const model_params *mp, int kind,
                       ink2_dev_terms *t, char *why, size_t wn);

#if defined(RUNNER_GPU_CUDA)
static void ink2_auto_q8_note(char *note, size_t nn, int n_ctx, bool with_step) {
    snprintf(note, nn, "inkling2_loop auto-selected q8 K/V for -c %d so every weight%s fit%s in VRAM "
             "(pass --kv f32 for unquantized f32 K/V)",
             n_ctx, with_step ? " and the resident step" : "", with_step ? "" : "s");
}
#endif

// Auto-select q8 K/V at short context (< 32K) on discrete CUDA when --kv is unspecified and f32 K/V
// spills expert stacks off the GPU while q8 K/V fits every weight in VRAM.
static int kv_kind_pick_for_file(const char *path, const ink2_shape *s, char route, int n_ctx, int n_batch,
                                 int slots, const model_params *p, bool is_runtime_load,
                                 bool *auto_q8_out, bool *auto_step_out, char *note, size_t nn) {
    if (auto_q8_out)   *auto_q8_out = false;
    if (auto_step_out) *auto_step_out = false;
    int kind = kv_kind_pick(s, route, n_ctx, p, note, nn);
#if defined(RUNNER_GPU_CUDA)
    if (kind == INK2_KV_F32 && path && *path && p && !p->kv_given && !p->kv_f32 && !p->kv_q8 &&
        !p->kv_fp4 && !p->kv_split && !p->kv_f16 && !p->train && !p->cpu_moe &&
        route == 'F' && n_ctx < 32768 && s->n_expert >= 32 &&
        p->gpu_mode != GPU_OFF && ink2_device_requested() && ink2_kv_kind_ok(s, INK2_KV_Q8)) {
        const char *capv = getenv("RUNNER_INKLING2_CUDA_TEST_FREE");
        if (!capv || !*capv) {
            char dev[160] = "";
            if (gpu_available(dev, sizeof dev)) {
                // Only inherit from a true automatic sibling sharing the exact full share key
                // (same file, slots, reserve, switches, and !kv_explicit) whose slot group is still filling.
                uint64_t fsize = 0, fino = 0;
                int64_t fmt = 0, fct = 0;
                int ferr = 0;
                if (is_runtime_load && (p->vram_sibling_slot || slots > 1) &&
                    plat_file_identity(path, &fsize, &fino, &fmt, &fct, &ferr)) {
                    char kf[1280], kq[1280];
                    ink2_format_share_key(kf, sizeof kf, path, fsize, fino, fmt, p->cpu_moe, dev,
                                          n_ctx, n_batch, INK2_KV_F32, slots, p->reserve_vram_pct);
                    ink2_format_share_key(kq, sizeof kq, path, fsize, fino, fmt, p->cpu_moe, dev,
                                          n_ctx, n_batch, INK2_KV_Q8, slots, p->reserve_vram_pct);
                    int live_kv = -1;
                    bool live_step = false;
                    pthread_mutex_lock(&g_share_mu);
                    for (ink2_share *q = g_shares; q; q = q->next) {
                        if (q->kv_explicit) continue;
                        if (!p->vram_sibling_slot && q->refs >= slots) continue;
                        if (!strcmp(q->key, kf)) {
                            live_kv = INK2_KV_F32;
                            break;
                        }
                        if (q->kv_auto_q8 && !strcmp(q->key, kq)) {
                            live_kv = INK2_KV_Q8;
                            live_step = q->kv_auto_step;
                            break;
                        }
                    }
                    pthread_mutex_unlock(&g_share_mu);
                    if (live_kv == INK2_KV_Q8) {
                        if (auto_q8_out)   *auto_q8_out = true;
                        if (auto_step_out) *auto_step_out = live_step;
                        ink2_auto_q8_note(note, nn, n_ctx, live_step);
                        return INK2_KV_Q8;
                    }
                    if (live_kv == INK2_KV_F32)
                        return INK2_KV_F32;
                }
                ink2_dev_terms tf, tq;
                char why[512] = "";
                if (fit_device(path, dev, n_ctx, n_batch, slots, p, INK2_KV_F32, &tf, why, sizeof why) &&
                    !(tf.placed == 'W' && tf.lad_n == 0) &&
                    fit_device(path, dev, n_ctx, n_batch, slots, p, INK2_KV_Q8, &tq, why, sizeof why) &&
                    (tq.placed == 'W' && tq.lad_n == 0)) {
                    bool with_step = tq.step_b > 0;
                    if (auto_q8_out)   *auto_q8_out = true;
                    if (auto_step_out) *auto_step_out = with_step;
                    ink2_auto_q8_note(note, nn, n_ctx, with_step);
                    return INK2_KV_Q8;
                }
            }
        }
    }
#else
    (void)path; (void)n_batch; (void)slots; (void)is_runtime_load;
#endif
    return kind;
}

bool model_inkling2_runtime(model_t *m, const model_params *p) {
    ink2_rt *r = rt_of(m);
    if (!r) return false;
    int n_ctx = p->n_ctx > 0 ? p->n_ctx : (m->n_ctx_train < 4096 ? m->n_ctx_train : 4096);
    if (n_ctx > m->n_ctx_train) {
        fprintf(stderr, "error: -c %d is past this model's training context %d\n", n_ctx, m->n_ctx_train);
        return false;
    }
    m->n_ctx = n_ctx;
    m->n_batch = ink2_batch_default(p->n_batch, n_ctx, r->s.n_expert, p);
    m->spec_batch = m->n_batch;
    r->n_threads = p->n_threads > 0 ? p->n_threads : 1;
    char note[256];
    const int n_slots = p->n_seq > 1 ? p->n_seq : 1;
    r->kv_explicit = p->kv_given || p->kv_f32 || p->kv_q8 || p->kv_fp4 || p->kv_split || p->kv_f16;
    int kind = kv_kind_pick_for_file(m->path, &r->s, r->route, n_ctx, m->n_batch, n_slots, p, true,
                                     &r->kv_auto_q8, &r->kv_auto_step, note, sizeof note);
    if (note[0]) fprintf(stderr, "note: %s\n", note);
    const char *rt = getenv("RUNNER_INKLING2_TEST_KV_RT");
    if (rt && !strcmp(rt, "1") && ink2_kv_kind_ok(&r->s, INK2_KV_RT)) kind = INK2_KV_RT;
    if (p->kv_ring == KV_RING_OFF) fprintf(stderr, "note: %s\n", RING_NOTE);
    // R6.139: --reserve's RAM budget and its context auto-fit belong to the generic loader (model.c), which this
    // architecture binds before; it says so rather than ignore them (its CUDA fit honours vram=P: share_place)
    if (p->reserve_ram_pct > 0)
        fprintf(stderr, "note: inkling2_loop: --reserve ram=%d does not apply to this architecture; its weights are "
                        "read from the mapped file and its fit reads the available RAM\n", p->reserve_ram_pct);
    if (p->n_ctx <= 0 && (p->reserve_ram_pct > 0 || p->reserve_vram_pct > 0))
        fprintf(stderr, "note: inkling2_loop: the context is not auto-fit to --reserve; it is %d (-c sets another)\n",
                n_ctx);
    if (ink2_cache_init_kind(&r->c, &r->s, n_ctx, m->n_batch, kind)) {
        fprintf(stderr, "error: the inkling2_loop cache for -c %d does not fit in memory\n", n_ctx);
        return false;
    }
    r->cache_ok = true;
    m->ssm_mark_pos = -1;
    // R4.48.32: reflect the cache format this runtime actually initialized onto
    // model_t so route_collect, model_kv_name, receipts, --verify, --doctor,
    // /v1/runner/provenance, and engine model keys all read the real K/V type
    // (f32 or q8) instead of model_t's zero-initialized f16 default.
    m->kv_q8 = (r->c.kv == INK2_KV_Q8);
    m->kv_f32 = (r->c.kv != INK2_KV_Q8);
    m->kv_fp4 = false;
    m->kv_split = false;
    r->rows_cap = m->n_batch;
    // r->rows [n_batch][n_vocab] is allocated lazily on the first keep_all or RUNNER_INKLING2_ROWS forward; normal
    // prefill/decode asks only for the last row via m->logits (INK2_LOGITS_LAST).
    r->rows = NULL;
    m->logits = malloc(sizeof(float) * (size_t)m->n_vocab);
    if (!m->logits) { fprintf(stderr, "error: out of memory for the logits rows\n"); return false; }
    // the decoded-expert cache (the reference route only: the fast route reads the experts in place):
    // RUNNER_INKLING2_EXPERT_CACHE bytes (default 4 GiB; 0 decodes every expert on use)
    r->ec_budget = r->route == 'R' ? env_bytes("RUNNER_INKLING2_EXPERT_CACHE", (size_t)4 << 30) : 0;
    if (r->ec_budget) {
        ink2_ec_cfg cfg = { 1, r->ec_budget, 0, 64 };
        r->ec = ink2_ec_new(&r->inner, ink2g_fill_expert, r->g, cfg);
        if (!r->ec) { fprintf(stderr, "error: out of memory for the expert cache\n"); return false; }
        ink2_ec_weights(r->ec, &r->w);
    } else {
        r->w = r->inner;
    }
    m->tp = tpool_create(r->n_threads);
    if (!m->tp) {
        fprintf(stderr, "error: cannot create thread pool\n");
        return false;
    }
    // the device last, once -c and the host buffers are known good (a refused -c uploads nothing)
    if (p->gpu_mode != GPU_OFF && cuda_bind(r, m, p) < 0) return false;   // < 0: this slot refuses (never mixed)
    fprintf(stderr, "inkling2_loop: -c %d -b %d; cache %.2f GB (%llu bytes; K/V %s; sliding K/V for the window only), "
                    "expert cache up to %.2f GiB (the budget, RUNNER_INKLING2_EXPERT_CACHE)\n", n_ctx, m->n_batch,
            host_cache_bytes(r) / 1e9, (unsigned long long)cache_kv_bytes(&r->c), kv_kind_name(r->c.kv),
            expert_cache_held(&r->s, r->ec_budget) / 1073741824.0);
    return true;
}

// RUNNER_INKLING2_ROWS, read once for every slot
static const char *rows_dump;
static pthread_once_t rows_dump_once = PTHREAD_ONCE_INIT;
static void rows_dump_read(void) { rows_dump = getenv("RUNNER_INKLING2_ROWS"); }

static int ink2_lora_slot_cb(void *ctx, int block, int slot, const float **a, const float **b,
                             int *r, float *scale, int *n_in, int *n_out) {
    return model_lora_slot((const model_t *)ctx, block, slot, a, b, r, scale, n_in, n_out) ? 1 : 0;
}

int model_inkling2_n_block(const model_t *m) {
    const ink2_rt *r = m && m->ink2 ? (const ink2_rt *)m->ink2 : NULL;
    return r ? r->s.n_block : 0;
}

bool model_inkling2_slot_dims(const model_t *m, int layer, int slot, int *n_in, int *n_out, char *name, size_t cap) {
    const ink2_rt *r = m && m->ink2 ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || layer < 0 || layer >= r->s.n_block) return false;
    if (slot < LW_Q || slot > LW_O) return false;
    int g = r->s.block_global[layer];
    int H = r->s.hidden;
    int Q = (g ? r->s.n_head : r->s.swa_n_head) * (g ? r->s.head_dim : r->s.swa_head_dim);
    int KV = (g ? r->s.n_kv : r->s.swa_n_kv) * (g ? r->s.head_dim : r->s.swa_head_dim);
    int ni = 0, no = 0;
    const char *sname = NULL;
    switch (slot) {
        case LW_Q: ni = H; no = Q;  sname = "attn_q"; break;
        case LW_K: ni = H; no = KV; sname = "attn_k"; break;
        case LW_V: ni = H; no = KV; sname = "attn_v"; break;
        case LW_O: ni = Q; no = H;  sname = "attn_output"; break;
        default: return false;
    }
    if (n_in) *n_in = ni;
    if (n_out) *n_out = no;
    if (name && cap) {
        int wn = snprintf(name, cap, "blk.%d.%s.weight", layer, sname);
        if (wn < 0 || (size_t)wn >= cap) {
            fprintf(stderr, "error: inkling2_loop tensor name 'blk.%d.%s.weight' "
                    "exceeds %zu-byte destination\n", layer, sname, cap);
            return false;
        }
    }
    return true;
}

bool model_inkling2_parts(model_t *m, const void **s_out, const void **w_out) {
    ink2_rt *r = m ? rt_of(m) : NULL;
    if (!r) return false;
    if (s_out) *s_out = &r->s;
    if (w_out) *w_out = &r->w;
    return true;
}

int model_inkling2_threads(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (m && m->tp) return tpool_size(m->tp);
    return r && r->n_threads > 0 ? r->n_threads : 1;
}

bool model_inkling2_save_sel(model_t *m, const int *sel, int n) {
    ink2_rt *r = m ? rt_of(m) : NULL;
    if (!r || !sel || n <= 0) return false;
    if (r->last_sel_n < n) {
        int *nb = realloc(r->last_sel, sizeof(int) * (size_t)n);
        if (!nb) {
            fprintf(stderr, "error: inkling2_loop: out of memory saving expert selections\n");
            return false;
        }
        r->last_sel = nb;
        r->last_sel_n = n;
    }
    memcpy(r->last_sel, sel, sizeof(int) * (size_t)n);
    return true;
}

bool model_inkling2_last_sel(const model_t *m, const int **sel_out, int *n_out) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || !r->last_sel || r->last_sel_n <= 0) return false;
    if (sel_out) *sel_out = r->last_sel;
    if (n_out) *n_out = r->last_sel_n;
    return true;
}

// R4.48.53.1 TEST-ONLY: RUNNER_INKLING2_CUDA_TEST_ALLOC_FAIL=1 refuses every device allocation the CUDA route asks
// for after the load, =2 every buffer check as one too (gpu_ink2_test_refuse_alloc); armed at the process's first
// forward, when every instance has loaded (a server loads all its slots at startup)
static pthread_once_t alloc_fail_once = PTHREAD_ONCE_INIT;
static void alloc_fail_arm(void) {
    const char *v = getenv("RUNNER_INKLING2_CUDA_TEST_ALLOC_FAIL");
    if (v && (!strcmp(v, "1") || !strcmp(v, "2"))) gpu_ink2_test_refuse_alloc(v[0] - '0');
}
static bool ink2_lora_has_nonzero_scale(const model_t *m, int n_block) {
    if (!m || !m->lora) return false;
    for (int l = 0; l < n_block; l++) {
        for (int slot = LW_Q; slot <= LW_O; slot++) {
            const float *a = NULL, *b = NULL;
            int lr = 0, ni = 0, no = 0;
            float sc = 0.0f;
            if (model_lora_slot(m, l, slot, &a, &b, &lr, &sc, &ni, &no) && sc != 0.0f) return true;
        }
    }
    return false;
}

float *model_inkling2_forward(model_t *m, const int32_t *tokens, int n, int pos, bool want_logits, bool keep_all) {
    ink2_rt *r = rt_of(m);
    if (r && (r->verify_n || r->verify_broken)) return NULL;
    if (pos == 0) m->ssm_mark_pos = -1;   // fresh sequence
    if (r) r->last_ok = false;
    pthread_once(&alloc_fail_once, alloc_fail_arm);
    // TEST-ONLY: RUNNER_INKLING2_TEST_FWD_FAIL=k refuses this instance's k-th forward (from 0) on ANY route, as an
    // allocation failure would: not a device failure (gpu_err stays clear), so a caller must not report one
    if (r) {
        const char *ff = getenv("RUNNER_INKLING2_TEST_FWD_FAIL");
        const long k = r->n_fwd_try++;   // every forward counts, set or not
        if (ff && *ff && k == atol(ff)) {
            fprintf(stderr, "error: inkling2_loop: the forward at position %d refused (test injection)\n", pos);
            return NULL;
        }
    }
    if (!r || !r->cache_ok || n <= 0 || pos < 0 || pos + n > m->n_ctx) {
        fprintf(stderr, "error: inkling2_loop: %d tokens at %d do not fit -c %d\n", n, pos, m->n_ctx);
        return NULL;
    }
    if (keep_all && n > r->rows_cap) return NULL;
    if (r->gpu_err) {   // a device product failed earlier: its cache holds NaN states, never CPU rows
        fprintf(stderr, "error: inkling2_loop: this instance's device failed; it computes no more rows\n");
        return NULL;
    }
    // Bind this instance's house pool (CLI's own tpool or the server's shared_pool) onto TLS for the forward.
    // Two server slots run safely without a global thread-count lock: tpool_run serializes on shared_pool, and
    // distinct pools run concurrently on their own threads with identical bit outputs.
    tpool *prev_tp = ink2_set_tpool(m->tp);
    tpool_forward_begin(m->tp);
    r->c.mm_turn = m->mm_turn;
    ink2_lora lcb = { m, ink2_lora_slot_cb, &r->n_lora_host };
    const ink2_lora *lora = (m->lora && ink2_lora_has_nonzero_scale(m, r->s.n_block)) ? &lcb : NULL;
    r->lora_active = (lora != NULL);
    // Drop the previous adapter even when the new one has scale zero
    // or all its projections run on the host and never enter dev_lora.
    if (r->lora_pairs_id != m->lora_id || (!m->lora && r->n_lora_pairs)) {
        lora_pairs_drop(r);
        r->lora_pairs_id = m->lora_id;
        r->n_lora_dev = r->n_lora_host = r->n_lora_pair_fail = 0;
    }
    // RUNNER_INKLING2_ROWS=FILE (TEST-ONLY, the wired path's bit-for-bit check): every forward's rows, appended
    // in call order, raw float32 [T][n_vocab], as the read harness writes them
    pthread_once(&rows_dump_once, rows_dump_read);
    const char *dump = rows_dump;
    const bool dump_on = dump && *dump;
    const bool need_all = keep_all || dump_on;
    m->head_fast_rows = 0;
    m->head_fetch_failed = false;
    m->head_fast_fetched_mask = 0;
    r->cur_m = (!need_all && want_logits && n == 1) ? m : NULL;
    if (need_all && !r->rows) {
        r->rows = malloc(sizeof(float) * (size_t)r->rows_cap * (size_t)m->n_vocab);
        if (!r->rows) {
            r->cur_m = NULL;
            tpool_forward_end(m->tp);
            ink2_set_tpool(prev_tp);
            fprintf(stderr, "error: out of memory for the logits rows\n");
            return NULL;
        }
    }
    int last_T = 0;
    // chunks of n_batch: the engine's rows do not depend on the split (measured bit for bit)
    for (int done = 0; done < n;) {
        const int T = n - done < r->rows_cap ? n - done : r->rows_cap;
        const bool last_chunk = done + T == n;
        float *chunk_out = need_all ? r->rows
                         : (want_logits && last_chunk) ? m->logits
                         : NULL;
        const int chunk_flags = (!need_all && want_logits && last_chunk) ? INK2_LOGITS_LAST : 0;
        r->last_was_step = false;   // D1d.3b: dev_step sets it when the engine hands it this chunk
        ink2_status st = ink2_forward_chunk_lora(&r->s, &r->w, lora, &r->c, pos + done, T,
                                                 (const int *)(tokens + done), chunk_out, chunk_flags,
                                                 NULL, NULL);   // int32_t is int on every target Runner builds for
        // D1d.3b: a chunk the step did not take ran on the host's post-convolution histories: the device copies follow
        // R4.48.47 stage A: with only the resident prompt on, the copies go up when a program is about to read them
        // (dev_prompt), not after every chunk: a per-op decode token would pay a transfer no device op reads
        if (st == INK2_OK && !r->gpu_err && !r->last_was_step) {
            if (r->step_on) { if (!post_sync(r, 1)) r->gpu_err = true; }
            else if (r->prompt_on) r->post_host_newer = true;
        }
        if (st == INK2_OK && r->gpu_err) {   // on the flag alone: it does not depend on r->gpu
            r->cur_m = NULL;
            tpool_forward_end(m->tp);
            ink2_set_tpool(prev_tp);
            fprintf(stderr, "error: inkling2_loop: the forward at position %d failed on the device\n", pos + done);
            return NULL;
        }
        if (st != INK2_OK) {
            r->cur_m = NULL;
            tpool_forward_end(m->tp);
            ink2_set_tpool(prev_tp);
            fprintf(stderr, "error: inkling2_loop: the forward at position %d refused (status %d%s)\n", pos + done, (int)st,
                    st == INK2_REWIND ? ": not where the sequence ends, and this model does not rewind" : "");
            return NULL;
        }
        if (dump_on) {
            FILE *f = plat_fopen(dump, "ab");
            if (f) {
                fwrite(r->rows, sizeof(float), (size_t)T * (size_t)m->n_vocab, f);
                fclose(f);
            }
            // beside it, FILE.threads: what the pool really did for this chunk (one line a chunk)
            char side[4096];
            snprintf(side, sizeof side, "%s.threads", dump);
            FILE *ft = plat_fopen(side, "a");
            if (ft) {
                long split = 0;
                int last = 1;
                ink2_par_stats(&split, &last);
                fprintf(ft, "pos %d T %d count %d split_loops %ld last_pool %d\n", pos + done, T, ink2_get_threads(), split,
                        last);
                fclose(ft);
            }
        }
        last_T = T;
        done += T;
        if (done == n) {
            r->kept_from = keep_all ? pos + done - T : 0;
            r->kept_n = keep_all ? T : 0;
        }
    }
    r->cur_m = NULL;
    tpool_forward_end(m->tp);
    ink2_set_tpool(prev_tp);
    r->last_ok = true;
    if (!want_logits) return NULL;
    if (need_all)
        memcpy(m->logits, r->rows + (size_t)(last_T - 1) * (size_t)m->n_vocab, sizeof(float) * (size_t)m->n_vocab);
    return m->logits;
}

bool model_inkling2_head_readout_ok(const model_t *m, model_head_readout_mode mode) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || !r->gpu || !r->kv || !r->step_on || mode != HEAD_READOUT_ARGMAX)
        return false;
    return gpu_head_readout_ok(m);
}

float *model_inkling2_fetch_full_row(model_t *m, int row) {
    ink2_rt *r = m ? rt_of(m) : NULL;
    if (!r || !r->gpu || !r->kv || row != 0 || !m->logits) return NULL;
    if (!gpu_ink2_fetch_last_logits(r->gpu, r->kv, m->logits, m->n_vocab))
        return NULL;
    size_t full_b = sizeof(float) * (size_t)m->n_vocab;
    size_t sent_b = sizeof(int32_t);
    uint64_t delta = full_b > sent_b ? (uint64_t)(full_b - sent_b) : 0;
    if (m->head_bytes_avoided >= delta) m->head_bytes_avoided -= delta;
    else m->head_bytes_avoided = 0;
    return m->logits;
}

float *model_inkling2_row(model_t *m, int b) {
    ink2_rt *r = rt_of(m);
    if (!r || !r->rows || b < 0 || b >= r->kept_n) return NULL;
    return r->rows + (size_t)b * (size_t)m->n_vocab;
}

// Cross-pass gates/messages hold token-local activations in the forward
// scratch (work_fwd/work_dl/work_op or the resident program). They are
// rebuilt on every call, not a temporal fold. The only persistent inputs to
// subsequent calls are the physical KV rows, short convolution histories,
// application cursors and the host/device history ownership flags.
typedef struct {
    unsigned char *buf;
    size_t bytes;
    bool restore;
} ink2_journal;

static void journal_span(ink2_journal *j, void *data, size_t bytes) {
    if (j->buf && bytes) {
        if (j->restore) memcpy(data, j->buf + j->bytes, bytes);
        else memcpy(j->buf + j->bytes, data, bytes);
    }
    j->bytes += bytes;
}

// n == 0 is the complete physical state used only by the test gate. CPU
// sliding buffers compact via memmove instead of modulo writes: journal
// their whole bounded window only when a compact can happen. Otherwise just
// copy the written interval. Restore reads the saved k0 before these spans.
static size_t ink2_state(model_t *m, int pos, int n, void *buf, bool restore) {
    ink2_rt *r = rt_of(m);
    ink2_cache *c = &r->c;
    ink2_journal j = {buf, 0, restore};
    const bool mark = n == GPU_INK2_HISTORY_ONLY;
    journal_span(&j, c->n_past, sizeof(int) * (size_t)c->n_app);
    if (!mark) journal_span(&j, c->k0, sizeof(int) * (size_t)c->n_app);
    journal_span(&j, &r->seq_block, sizeof r->seq_block);
    journal_span(&j, &r->post_host_newer, sizeof r->post_host_newer);
    journal_span(&j, &r->post_dev_newer, sizeof r->post_dev_newer);
    journal_span(&j, &r->last_was_step, sizeof r->last_was_step);
    if (!mark) journal_span(&j, m->logits, sizeof(float) * (size_t)m->n_vocab);
    for (int a = 0; a < c->n_app; a++) {
        journal_span(&j, c->conv[a], sizeof(float) * c->conv_floats[a]);
        if (!mark && c->k[a]) {
            const int first = pos - c->k0[a];
            const bool whole = !n || first + n > c->rows[a];
            const size_t off = whole ? 0 : (size_t)first * c->rb[a];
            const size_t bytes = (size_t)(whole ? c->rows[a] : n) * c->rb[a];
            journal_span(&j, c->k[a] + off, bytes);
            journal_span(&j, c->v[a] + off, bytes);
        }
    }
    if (r->kv && (!mark || r->block_on)) {
        const size_t bytes = gpu_ink2_kv_journal_bytes(r->kv, n);
        if (!bytes || (buf && !gpu_ink2_kv_journal(r->kv, pos, n, j.buf + j.bytes, restore))) return 0;
        j.bytes += bytes;
    }
    return j.bytes;
}

// Save only the fold. A device ring wraps one row at a time, while a
// host window compacts in chunks. Its current base must stay with its
// physical rows, even when the convolution cursors go back to the mark.
bool model_inkling2_recurrent_mark(model_t *m, int pos, bool restore) {
    ink2_rt *r = rt_of(m);
    if (!r || !r->cache_ok || !r->last_ok || r->gpu_err || r->verify_broken ||
        r->verify_n || m->lora || pos <= 0 ||
        (restore && (pos != m->ssm_mark_pos || !r->mark_save))) return false;
    m->ssm_mark_pos = -1;
    const ink2_cache *c = &r->c;
    for (int a = 0; a < c->n_app; ++a) {
        if (!restore && c->n_past[a] != pos) return false;
        int first = !c->max_chunk || ink2_app_global(&r->s, a) || pos < r->s.window
                  ? 0 : pos - r->s.window + 1;
        int oldest = c->k[a] ? c->k0[a] : c->n_past[a] - c->rows[a];
        if (c->n_past[a] < pos || oldest > first) return false;
    }
    const size_t bytes = ink2_state(m, pos, GPU_INK2_HISTORY_ONLY, NULL, false);
    if (!bytes) return false;
    // The shape and device ownership are fixed for the life of this slot.
    if (!r->mark_save && !(r->mark_save = malloc(bytes))) return false;
    if (ink2_state(m, pos, GPU_INK2_HISTORY_ONLY, r->mark_save, restore) != bytes) return false;
    if (restore) r->kept_n = 0;
    m->ssm_mark_pos = pos;
    return true;
}

static size_t ink2_prefix_state(model_t *m, int n, void *buf, bool restore) {
    ink2_rt *r = rt_of(m);
    if (!r || !r->cache_ok || n <= 0 || n > m->n_ctx) return 0;
    ink2_cache *c = &r->c;
    ink2_journal j = {buf, 0, restore};
    journal_span(&j, c->n_past, sizeof(int) * (size_t)c->n_app);
    journal_span(&j, c->k0, sizeof(int) * (size_t)c->n_app);
    journal_span(&j, &r->seq_block, sizeof r->seq_block);
    journal_span(&j, &r->post_host_newer, sizeof r->post_host_newer);
    journal_span(&j, &r->post_dev_newer, sizeof r->post_dev_newer);
    journal_span(&j, &r->last_was_step, sizeof r->last_was_step);
    for (int a = 0; a < c->n_app; a++) {
        journal_span(&j, c->conv[a], sizeof(float) * c->conv_floats[a]);
        if (c->k[a]) {
            const int count = (ink2_app_global(&r->s, a) && n < c->rows[a]) ? n : c->rows[a];
            const size_t bytes = (size_t)count * c->rb[a];
            journal_span(&j, c->k[a], bytes);
            journal_span(&j, c->v[a], bytes);
        }
    }
    if (r->kv) {
        const size_t bytes = gpu_ink2_kv_journal_bytes(r->kv, n);
        if (!bytes || (buf && !gpu_ink2_kv_journal(r->kv, 0, n, j.buf + j.bytes, restore))) return 0;
        j.bytes += bytes;
    }
    return j.bytes;
}

bool model_inkling2_prefix_serves(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->cache_ok && !r->gpu_err && !r->verify_broken;
}

size_t model_inkling2_prefix_bytes(const model_t *m, int n) {
    if (!model_inkling2_prefix_serves(m) || n <= 0 || n > m->n_ctx) return 0;
    return ink2_prefix_state((model_t *)m, n, NULL, false);
}

bool model_inkling2_prefix_save(model_t *m, uint8_t *dst, int n) {
    ink2_rt *r = rt_of(m);
    if (!dst || !r || !r->cache_ok || !r->last_ok || r->gpu_err || r->verify_broken ||
        r->verify_n || n <= 0 || n > m->n_ctx)
        return false;
    const ink2_cache *c = &r->c;
    for (int a = 0; a < c->n_app; a++) {
        if (c->n_past[a] != n) return false;
        int first = !c->max_chunk || ink2_app_global(&r->s, a) || n < r->s.window
                  ? 0 : n - r->s.window + 1;
        int oldest = c->k[a] ? c->k0[a] : c->n_past[a] - c->rows[a];
        if (oldest > first) return false;
    }
    const size_t bytes = ink2_prefix_state(m, n, NULL, false);
    return bytes > 0 && ink2_prefix_state(m, n, dst, false) == bytes;
}

bool model_inkling2_prefix_load(model_t *m, const uint8_t *src, int n) {
    ink2_rt *r = rt_of(m);
    if (!src || !r || !r->cache_ok || r->gpu_err || r->verify_broken ||
        r->verify_n || n <= 0 || n > m->n_ctx)
        return false;
    const size_t bytes = ink2_prefix_state(m, n, NULL, false);
    if (!bytes) return false;
    m->ssm_mark_pos = -1;
    r->kept_n = 0;
    bool ok = ink2_prefix_state(m, n, (void *)src, true) == bytes;
    r->last_ok = ok;
    if (!ok && r->kv) r->gpu_err = true;
    return ok;
}

bool model_inkling2_verify_enabled(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->verify_enabled;
}

bool model_inkling2_verify_enable(model_t *m) {
    ink2_rt *r = m ? rt_of(m) : NULL;
    if (!r || !r->cache_ok || r->gpu_err || r->verify_broken || m->lora) return false;
    // The older row-dump instrument owns the keep buffer on every forward,
    // including solo rows. The C gate reads those rows itself.
    pthread_once(&rows_dump_once, rows_dump_read);
    if (rows_dump && *rows_dump) return false;
    if (r->kv) (void)gpu_ink2_kv_verify_enable(r->kv, r->s.hidden);
    r->verify_enabled = true;
    return true;
}

size_t model_inkling2_verify_journal_bytes(const model_t *m) {
    return model_inkling2_verify_enabled(m) ? ((const ink2_rt *)m->ink2)->verify_bytes : 0;
}

unsigned long model_inkling2_verify_fast_commits(const model_t *m) {
    return model_inkling2_verify_enabled(m) ? ((const ink2_rt *)m->ink2)->verify_fast_commits : 0;
}

size_t model_inkling2_test_state_bytes(model_t *m) {
    return model_inkling2_verify_enabled(m) ? ink2_state(m, 0, 0, NULL, false) : 0;
}

bool model_inkling2_test_state(model_t *m, void *buf, size_t bytes, bool restore) {
    if (!model_inkling2_verify_enabled(m) || !buf || !bytes || bytes != model_inkling2_test_state_bytes(m)) return false;
    ink2_rt *r = rt_of(m);
    if (r->verify_n || r->gpu_err || r->verify_broken) return false;
    if (restore) m->ssm_mark_pos = -1;
    bool ok = ink2_state(m, 0, 0, buf, restore) == bytes;
    if (restore) {
        r->kept_n = 0;
        r->last_ok = ok;
        if (!ok) r->verify_broken = true;
    }
    return ok;
}

bool model_inkling2_verify_begin(model_t *m, const int32_t *tokens, int n, int pos) {
    if (!model_inkling2_verify_enabled(m)) return false;
    ink2_rt *r = rt_of(m);
    if (r->verify_n || r->verify_broken || r->gpu_err || m->lora || !tokens ||
        n < 1 || n > 8 || n > r->rows_cap || pos < 0 || pos > m->n_ctx - n) return false;
    for (int a = 0; a < r->c.n_app; a++) if (r->c.n_past[a] != pos) return false;
    for (int k = 0; k < n; k++) if (tokens[k] < 0 || tokens[k] >= r->s.vocab_used) return false;
    const size_t bytes = ink2_state(m, pos, n, NULL, false);
    if (!bytes) return false;
    if (r->verify_bytes < bytes) {
        unsigned char *save = realloc(r->verify_save, bytes);
        if (!save) return false;
        r->verify_save = save;
        r->verify_bytes = bytes;
    }
    if (ink2_state(m, pos, n, r->verify_save, false) != bytes) return false;
    r->verify_used = bytes;
    if (!r->rows) {
        r->rows = malloc(sizeof(float) * (size_t)r->rows_cap * (size_t)m->n_vocab);
        if (!r->rows) return false;
    }
    memcpy(r->verify_ids, tokens, (size_t)n * sizeof *tokens);
    bool ok = true;
    // CPU compacted windows need the solo slide schedule to preserve every
    // physical byte, even if a multi-row chunk's logits agree. CUDA's
    // resident prompt has modulo rings and the same operation order at T>1.
    // Gate its row/state identity on the actual card before Stage 2b.
    if (n > 1 && pos > 0 && r->prompt_on && r->seq_block) {
        ok = model_inkling2_forward(m, tokens, n, pos, true, true) != NULL;
        if (ok && !r->step_on) {
            // Some resident expert formats have a prompt program but no
            // resident T1 program. Their solo per-op path updates the host
            // post histories and leaves the device's old copy untouched.
            // Canonicalize both copies and ownership to that exact image.
            // Device post histories are the last span of the journal.
            const size_t post = gpu_ink2_kv_post_bytes(r->kv);
            ok = post && post <= bytes && r->last_was_step && post_sync(r, 0) &&
                 gpu_ink2_kv_post_sync(r->kv, (float *)(r->verify_save + bytes - post), 1);
            if (ok) {
                r->post_host_newer = true;
                r->post_dev_newer = false;
                r->last_was_step = false;
            }
        }
    } else {
        for (int k = 0; ok && k < n; k++) {
            float *lg = model_inkling2_forward(m, tokens + k, 1, pos + k, true, false);
            ok = lg != NULL;
            if (ok) memcpy(r->rows + (size_t)k * m->n_vocab, lg, sizeof(float) * (size_t)m->n_vocab);
        }
    }
    if (!ok) {
        if (ink2_state(m, pos, n, r->verify_save, true) != bytes) r->verify_broken = true;
        r->kept_n = 0;
        return false;
    }
    r->kept_from = pos;
    r->kept_n = n;
    r->verify_pos = pos;
    r->verify_n = n;
    return true;
}

bool model_inkling2_verify_commit(model_t *m, int accepted) {
    if (!model_inkling2_verify_enabled(m)) return false;
    ink2_rt *r = rt_of(m);
    const int n = r->verify_n, pos = r->verify_pos;
    if (!n || accepted < 0 || accepted > n || r->verify_broken || r->gpu_err) return false;
    r->verify_n = 0;
    r->kept_n = 0;
    if (accepted == n) return true;
    if (accepted > 0 && pos > 0 && r->prompt_on && r->step_on && r->seq_block &&
        r->kv && !r->c.k[0] && r->rows) {
        const size_t dev_b = gpu_ink2_kv_journal_bytes(r->kv, n);
        if (dev_b > 0 && dev_b <= r->verify_used &&
            gpu_ink2_kv_verify_commit(r->kv, pos, n, accepted,
                                      r->verify_save + (r->verify_used - dev_b))) {
            for (int a = 0; a < r->c.n_app; a++) r->c.n_past[a] = pos + accepted;
            memcpy(m->logits, r->rows + (size_t)(accepted - 1) * (size_t)m->n_vocab,
                   sizeof(float) * (size_t)m->n_vocab);
            r->verify_fast_commits++;
            r->last_ok = true;
            return true;
        }
    }
    // Restore the pre-round state (including rejected tail bytes), then
    // refold only the accepted rows with ordinary solo arithmetic. Never
    // advance a cursor without restoring the associated histories and rows.
    if (ink2_state(m, pos, n, r->verify_save, true) != r->verify_used) {
        r->verify_broken = true;
        return false;
    }
    for (int k = 0; k < accepted; k++) {
        if (!model_inkling2_forward(m, r->verify_ids + k, 1, pos + k, true, false)) {
            r->verify_broken = true;
            return false;
        }
    }
    r->last_ok = true;
    return true;
}

bool model_inkling2_dflash_bind(model_t *m, void **gpu_out, void **kv_out,
                                int *n_app_out, int *vocab_full_out, float *eps_out) {
    ink2_rt *r = m ? rt_of(m) : NULL;
    if (!r || !r->gpu || !r->kv || !r->step_on || !r->prompt_on) return false;
    const ink2_tensor *emb = r->w.get(r->w.ctx, "model.embed_tokens.weight");
    if (!emb || emb->ne[0] != r->s.hidden) return false;
    if (gpu_out) *gpu_out = r->gpu;
    if (kv_out) *kv_out = r->kv;
    if (n_app_out) *n_app_out = r->s.n_app;
    if (vocab_full_out) *vocab_full_out = (int)emb->ne[1];
    if (eps_out) *eps_out = r->s.eps;
    return true;
}

bool model_inkling2_dflash_embed(const model_t *m, int32_t id, float *dst) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || !dst) return false;
    const int H = r->s.hidden;
    const ink2_tensor *emb = r->w.get(r->w.ctx, "model.embed_tokens.weight");
    const ink2_tensor *en  = r->w.get(r->w.ctx, "model.embed_tokens.embed_norm.weight");
    if (!emb || !en || !en->data || emb->ne[0] != H || id < 0 || id >= emb->ne[1]) return false;
    if (emb->q)
        dequant_row(emb->qtype, (const unsigned char *)emb->q + (size_t)id * emb->q_row_bytes, dst, H);
    else if (emb->data)
        memcpy(dst, emb->data + (size_t)id * (size_t)H, sizeof(float) * (size_t)H);
    else
        return false;
    if (en && en->data) {
        double ss = 0.0;
        for (int i = 0; i < H; i++) ss += (double)dst[i] * (double)dst[i];
        float inv = 1.0f / sqrtf((float)(ss / (double)H) + r->s.eps);
        for (int i = 0; i < H; i++) dst[i] = dst[i] * inv * en->data[i];
    }
    return true;
}

bool model_inkling2_fit(model_t *m, inkling2_fit *f) {
    ink2_rt *r = rt_of(m);
    memset(f, 0, sizeof *f);
    if (!r) return false;
    f->dense_f32 = r->dense_bytes;
    f->small_f32 = r->small_bytes;
    f->cache = host_cache_bytes(r) + r->verify_bytes;   // lazy host-only C gate journal
    f->expert_cache = expert_cache_held(&r->s, r->ec_budget);
    f->mapped = gguf_mapped_size(&m->gf);
    f->logits = sizeof(float) * (uint64_t)m->n_vocab * (uint64_t)((r->rows ? r->rows_cap : 0) + 1);
    return true;
}

// ---- --train-gpu (Metal) on the reference route: the float32 matrices on the device in the file's order within the
// budget, their products in the host loops' exact arithmetic with a guard (src/kernels_ink2.metal), every flagged
// output and every failed call recomputed with the CPU's own loop (src/inkling2.c's references), the experts on the
// CPU reference path. The CPU route is untouched when --train-gpu is not given: nothing here runs, no view is marked.
// The placement holding W's n_out x n_in block, by address (an integer: W may be another allocation's, a matrix the
// device does not hold), and the block's first row: the byte offset checked for whole rows, then divided. -1 none.
static int tplace_find(const ink2_rt *r, const float *W, int n_out, int n_in, size_t *row0) {
    if (n_in < 1 || n_out < 1 || !r->n_tplace) return -1;
    const uintptr_t a = (uintptr_t)W;
    int lo = 0, hi = r->n_tplace - 1, k = -1;
    while (lo <= hi) {   // the last placement starting at or before W
        const int mid = lo + (hi - lo) / 2;
        if (r->tplace[mid].addr <= a) { k = mid; lo = mid + 1; }
        else hi = mid - 1;
    }
    if (k < 0 || r->tplace[k].slot < 0) return -1;
    const uintptr_t off = a - r->tplace[k].addr;
    if (off >= r->tplace[k].bytes) return -1;
    const size_t row_b = sizeof(float) * (size_t)n_in;
    if (off % row_b) return -1;
    const size_t rows = r->tplace[k].bytes / row_b, first = (size_t)(off / row_b);
    if ((size_t)n_out > rows - first) return -1;
    *row0 = first;
    return k;
}

// a device call failed or could not be staged: the matrix is the CPU's from now on, on both sides (unmarked for the
// forward with any view sharing its rows, out of the backward's lookup, demoted in the training context's record)
static void tplace_demote(ink2_rt *r, int k) {
    const int slot = r->tplace[k].slot;
    if (slot < 0) return;
    r->tplace[k].slot = -1;
    ink2g_set_dev(r->g, r->tplace[k].t, NULL, 0);
    for (int i = 0; i < r->n_talias; i++)
        if (r->talias[i]->dev_i == slot && r->talias[i]->dev) ink2g_set_dev(r->g, r->talias[i], NULL, 0);
    gpu_train_ink2_demote(r->tm, slot);   // no-op when the failed device call has demoted it already
    r->t_fallback++;
}
static int tplace_of_view(const ink2_rt *r, const ink2_tensor *W) {
    for (int k = 0; k < r->n_tplace; k++)
        if (r->tplace[k].slot >= 0 && r->tplace[k].slot == W->dev_i) return k;
    return -1;
}

static void guard_rows(ink2_rt *r, const float *base, int n_out, int n_in, int T, const float *x, size_t xs, float *y,
                       size_t ys, const unsigned char *fl) {
    for (int t = 0; t < T; t++)
        for (int o = 0; o < n_out; o++)
            if (fl[(size_t)t * n_out + o]) {
                y[(size_t)t * ys + o] = ink2_ref_dot(base + (size_t)o * n_in, x + (size_t)t * xs, n_in);
                r->t_guard++;
            }
}

// the forward's products (ops->lin of a view this instance marked; dev_i is its training slot)
static int ink2_train_lin(const ink2_tensor *W, int64_t row0, int n_out, int n_in, int T, const float *x,
                          size_t x_stride, float *y, size_t y_stride, float scale) {
    (void)scale;   // the reference route's host product reads no scale either (ink2_lin's float32 branch)
    ink2_rt *r = (ink2_rt *)W->dev;
    const float *base = W->data + (size_t)row0 * (size_t)n_in;
    unsigned char *fl = malloc((size_t)T * (size_t)n_out);
    if (fl && gpu_train_ink2_rows(r->tm, W->dev_i, (size_t)row0, n_out, n_in, T, x, x_stride, y, y_stride, fl) == 0) {
        r->t_dev_out += (long)T * n_out;
        guard_rows(r, base, n_out, n_in, T, x, x_stride, y, y_stride, fl);
        free(fl);
        return 0;
    }
    free(fl);   // the device call failed, or its flags could not be staged: demoted and counted alike
    const int k = tplace_of_view(r, W);
    if (k >= 0) tplace_demote(r, k);
    ink2_ref_rows(base, n_out, n_in, T, x, x_stride, y, y_stride);
    return 0;
}

// the backward's products (inkling2_bwd.c's f_rows, f_matvec_d, b_matvec_T_add), by the weight's address
static int ink2_train_rows_cb(void *ctx, const float *W, int n_out, int n_in, int T, const float *x, float *y) {
    ink2_rt *r = ctx;
    size_t row0 = 0;
    const int k = tplace_find(r, W, n_out, n_in, &row0);
    if (k < 0) return 0;
    unsigned char *fl = malloc((size_t)T * (size_t)n_out);
    if (!fl || gpu_train_ink2_rows(r->tm, r->tplace[k].slot, row0, n_out, n_in, T, x, (size_t)n_in, y, (size_t)n_out,
                                   fl)) {
        free(fl);
        tplace_demote(r, k);   // the device call failed, or its flags could not be staged: demoted and counted alike
        return 0;              // y unwritten: the caller's loop computes it whole
    }
    r->t_dev_out += (long)T * n_out;
    guard_rows(r, W, n_out, n_in, T, x, (size_t)n_in, y, (size_t)n_out, fl);
    free(fl);
    return 1;
}

static int ink2_train_mvT_cb(void *ctx, const float *W, int n_out, int n_in, int T, const float *dy, float *dx) {
    ink2_rt *r = ctx;
    size_t row0 = 0;
    const int k = tplace_find(r, W, n_out, n_in, &row0);
    if (k < 0) return 0;
    const size_t n = (size_t)T * (size_t)n_in;
    float *out = malloc(sizeof(float) * n);
    unsigned char *fl = malloc(n);
    if (!out || !fl || gpu_train_ink2_mvT(r->tm, r->tplace[k].slot, row0, n_out, n_in, T, dy, dx, out, fl)) {
        free(out);
        free(fl);
        tplace_demote(r, k);   // the device call failed, or its output could not be staged: demoted and counted alike
        return 0;              // dx untouched: the caller's chain runs from it
    }
    r->t_dev_out += (long)n;
    // each input's own value: the device's, or (flagged) the host chain from the caller's dx, which nothing has
    // written yet (every element reads only its own dx)
    for (int t = 0; t < T; t++)
        for (int i = 0; i < n_in; i++) {
            const size_t e = (size_t)t * n_in + (size_t)i;
            if (fl[e]) {
                dx[e] = ink2_ref_mvT_one(W, n_out, n_in, i, dy + (size_t)t * n_out, dx[e]);
                r->t_guard++;
            } else {
                dx[e] = out[e];
            }
        }
    free(out);
    free(fl);
    return 1;
}

// the expert products on the device (the layers' hook): a call's host staging, the device call, the guard's host
// recomputes; a decline is the host's call, counted; a failure (the device's or the staging's) turns the device experts
// off for the run, counted, and the call is the host's
static int texp_fail(ink2_rt *r) {
    if (!r->t_exp_off) gpu_train_ink2_experts_off(r->tm);
    r->t_exp_off = true;
    r->t_exp_fail++;
    r->t_exp_host++;
    return 0;
}
static bool texp_stage_fails(ink2_rt *r) { return r->t_exp_stage_at > 0 && ++r->t_exp_stage_n == r->t_exp_stage_at; }
static int ink2_texp_rows(void *ctx, int layer, int stack, int e, const float *W, int n_out, int n_in, int T,
                          const float *x, float *y) {
    ink2_rt *r = ctx;
    if (r->t_exp_off) { r->t_exp_host++; return 0; }
    unsigned char *fl = texp_stage_fails(r) ? NULL : malloc((size_t)T * (size_t)n_out);
    if (!fl) return texp_fail(r);
    const int rc = gpu_train_ink2_expert_rows(r->tm, layer, stack, e, W, n_out, n_in, T, x, y, fl);
    if (rc != 0) {
        free(fl);
        if (rc < 0) return texp_fail(r);
        r->t_exp_host++;
        return 0;
    }
    r->t_dev_out += (long)T * n_out;
    guard_rows(r, W, n_out, n_in, T, x, (size_t)n_in, y, (size_t)n_out, fl);
    free(fl);
    r->t_exp_dev++;
    return 1;
}
static int ink2_texp_mvT(void *ctx, int layer, int stack, int e, const float *W, int n_out, int n_in, int T,
                         const float *dy, float *dx) {
    ink2_rt *r = ctx;
    if (r->t_exp_off) { r->t_exp_host++; return 0; }
    const size_t n = (size_t)T * (size_t)n_in;
    const bool inj = texp_stage_fails(r);
    float *out = inj ? NULL : malloc(sizeof(float) * n);
    unsigned char *fl = inj ? NULL : malloc(n);
    if (!out || !fl) { free(out); free(fl); return texp_fail(r); }
    const int rc = gpu_train_ink2_expert_mvT(r->tm, layer, stack, e, W, n_out, n_in, T, dy, dx, out, fl);
    if (rc != 0) {
        free(out); free(fl);
        if (rc < 0) return texp_fail(r);
        r->t_exp_host++;
        return 0;
    }
    r->t_dev_out += (long)n;
    for (int t = 0; t < T; t++)   // each input's own value: the device's, or (flagged) the host chain from its dx
        for (int i = 0; i < n_in; i++) {
            const size_t k = (size_t)t * n_in + (size_t)i;
            if (fl[k]) {
                dx[k] = ink2_ref_mvT_one_all(W, n_out, n_in, i, dy + (size_t)t * n_out, dx[k]);
                r->t_guard++;
            } else {
                dx[k] = out[k];
            }
        }
    free(out); free(fl);
    r->t_exp_dev++;
    return 1;
}
const ink2_train_experts *model_inkling2_train_experts(model_t *m) {
    ink2_rt *r = rt_of(m);
    return r && r->tm ? &r->texp : NULL;
}

const ink2_train_dev *model_inkling2_train_dev(model_t *m) {
    ink2_rt *r = rt_of(m);
    return r && r->tm && r->n_tplace ? &r->tdev : NULL;
}

typedef struct { ink2_rt *r; model_t *m; bool oom; } tplace_ctx;
static int tplace_one(void *c_, const ink2_tensor *t) {
    tplace_ctx *c = c_;
    ink2_rt *r = c->r;
    const size_t floats = (size_t)(t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]);
    // a view whose rows another view already offered (a tied matrix): placed, charged and counted once; it shares the
    // first view's slot (or its place on the CPU)
    for (int i = 0; i < r->n_tseen; i++)
        if (r->tseen[i] == t->data) {
            for (int k = 0; k < r->n_tplace; k++)
                if (r->tplace[k].addr == (uintptr_t)t->data && r->tplace[k].slot >= 0) {
                    const ink2_tensor **na = realloc(r->talias, sizeof *na * (size_t)(r->n_talias + 1));
                    if (!na) { c->oom = true; return 1; }
                    r->talias = na;
                    r->talias[r->n_talias++] = t;
                    return ink2g_set_dev(r->g, t, r, r->tplace[k].slot) ? 1 : 0;
                }
            return 0;
        }
    const float **ns = realloc(r->tseen, sizeof *ns * (size_t)(r->n_tseen + 1));
    if (!ns) { c->oom = true; return 1; }
    r->tseen = ns;
    r->tseen[r->n_tseen++] = t->data;
    const int slot = gpu_train_ink2_place(c->m, t->data, floats, t->name);
    if (slot < 0) return 0;   // left on the CPU (the training context counts it)
    struct ink2_tplace *np = realloc(r->tplace, sizeof *np * (size_t)(r->n_tplace + 1));
    if (!np) { c->oom = true; return 1; }
    r->tplace = np;
    r->tplace[r->n_tplace++] = (struct ink2_tplace){ (uintptr_t)t->data, sizeof(float) * floats, slot, t };
    return ink2g_set_dev(r->g, t, r, slot) ? 1 : 0;
}

bool model_inkling2_train_gpu(model_t *m) {
    ink2_rt *r = rt_of(m);
    if (!r || r->route != 'R' || !m->train_gpu) {
        fprintf(stderr, "error: --train-gpu: inkling2_loop trains on the reference route with a Metal training "
                "context; neither is here\n");
        return false;
    }
    r->tm = m;
    r->tops = (ink2_dev_ops){ 0 };
    r->tops.lin = ink2_train_lin;
    r->hdr.ops = &r->tops;
    r->tdev = (ink2_train_dev){ r, ink2_train_rows_cb, ink2_train_mvT_cb };
    tplace_ctx c = { r, m, false };
    if (ink2g_each_matrix(r->g, tplace_one, &c)) {
        fprintf(stderr, "error: --train-gpu: %s placing inkling2_loop's float32 matrices on the device\n",
                c.oom ? "out of memory" : "a matrix could not be marked");
        return false;
    }
    for (int i = 1; i < r->n_tplace; i++)   // by address (as integers), for the backward's lookup
        for (int j = i; j > 0 && r->tplace[j - 1].addr > r->tplace[j].addr; j--) {
            struct ink2_tplace x = r->tplace[j]; r->tplace[j] = r->tplace[j - 1]; r->tplace[j - 1] = x;
        }
    // the experts: every stack resident on the CPU (decoded to float32 on use), counted there; their products on the
    // device in slots bounded by the budget left after the matrices and the host expert cache's own bound
    r->texp = (ink2_train_experts){ r, ink2_texp_rows, ink2_texp_mvT };
    const char *esf = getenv("RUNNER_TEST_INK2_TRAIN_EXP_STAGE_FAIL");
    r->t_exp_stage_at = esf && *esf ? atol(esf) : 0;
    gpu_train_ink2_expert_cap(m, r->ec_budget);
    const ink2_shape *s = &r->s;
    r->t_experts = 2 * s->n_block;
    r->t_expert_bytes = sizeof(float) * (size_t)s->n_block * (size_t)s->n_expert * (size_t)3 * (size_t)s->ff *
                        (size_t)s->hidden;
    gpu_train_count_cpu(m, r->t_experts, r->t_expert_bytes);
    fprintf(stderr, "train-gpu: inkling2_loop: %d of %d float32 matrices on the device; the %d expert stacks reside "
            "on the CPU with decoded rows cached on the device within budget. A guarded "
            "output is recomputed on the host.\n", r->n_tplace, r->n_tseen, r->t_experts);
    return true;
}

void model_inkling2_train_expert_counts(const model_t *m, long *dev_calls, long *host_calls, long *failed) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    *dev_calls = r ? r->t_exp_dev : 0;
    *host_calls = r ? r->t_exp_host : 0;
    *failed = r ? r->t_exp_fail : 0;
}
void model_inkling2_train_counts(const model_t *m, int *placed, int *matrices, int *experts, size_t *expert_bytes,
                                 long *dev_outputs, long *guard, long *fallback) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    int live = 0;
    for (int k = 0; r && k < r->n_tplace; k++) live += r->tplace[k].slot >= 0;
    *placed = live;
    *matrices = r ? r->n_tseen : 0;
    *dev_outputs = r ? r->t_dev_out : 0;
    *experts = r ? r->t_experts : 0;
    *expert_bytes = r ? r->t_expert_bytes : 0;
    *guard = r ? r->t_guard : 0;
    *fallback = r ? r->t_fallback : 0;
}

void model_inkling2_free(model_t *m) {
    ink2_rt *r = rt_of(m);
    if (!r) return;
    if (r->cache_ok) ink2_cache_free(&r->c);
    if (r->ec) ink2_ec_free(r->ec);
    gpu_ink2_kv_free(r->kv);   // this instance's rings, before the copy whose context they live in
    r->kv = NULL;
    lora_pairs_drop(r);    // this instance's adapter copies, before the shared handle releases its context
    share_release(r);      // the file's shared device copy: freed with its last instance
    free(r->dev_of);
    if (getenv("RUNNER_TEST_INK2_LORA_LIVE"))   // TEST-ONLY: the cleanup check
        fprintf(stderr, "inkling2_loop: adapter device pairs alive after this instance's free: %ld\n",
                gpu_ink2_lora_pairs_live());
    free(r->tplace);       // --train-gpu's placements (the device copies are the training context's)
    free(r->talias);
    free(r->tseen);
    free(r->post_stage);   // D1d.3b
    if (r->g) ink2g_close(r->g);
    free(r->last_sel);
    free(r->rows);
    free(r->verify_save);
    free(r->mark_save);
    free(r);
    m->ink2 = NULL;
}

// the stored names of the matrices (src/inkling2_gguf.c's is_matrix, by their GGUF names): what the reference route
// decodes to float32 and the fast route reads in place
static int gguf_matrix_name(const char *name) {
    if (!strcmp(name, "output.weight") || !strcmp(name, "token_embd.weight")) return 1;
    static const char *const suffix[] = { ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_k_conv_proj.weight",
        ".attn_v_conv_proj.weight", ".attn_gate.weight", ".attn_output.weight", ".attn_sink_proj.weight",
        ".attn_rel.weight", "_ctrl_down.weight", "_ctrl_forget.weight", "_ctrl_gain.weight" };
    const size_t n = strlen(name);
    for (size_t i = 0; i < sizeof suffix / sizeof *suffix; i++) {
        const size_t m = strlen(suffix[i]);
        if (n > m && !strcmp(name + n - m, suffix[i])) return 1;
    }
    return 0;
}
// R4.48.8.5: the CUDA route's placement for --info fit, as the load makes it: the file's views (ink2g_attach, the fast
// route, the small tensors decoded) in a runtime that holds no cache, then share_place's own count as a dry run (the
// device bound, its buffers reserved, the free memory read; no weight goes up). False when the file or the device
// could not be read (why says which); t->placed 'C' with why when no placement fits.
static bool fit_device(const char *path, const char *dev, int n_ctx, int n_batch, int slots, const model_params *mp, int kind,
                       ink2_dev_terms *t, char *why, size_t wn) {
    memset(t, 0, sizeof *t);
    t->placed = 'C';
    if (!dev) { snprintf(why, wn, "no " INK2_DEV " device for inkling2_loop"); return true; }
    gguf_file gf;
    if (!gguf_open(&gf, path)) { snprintf(why, wn, "the file could not be opened"); return false; }
    ink2_rt *r = calloc(1, sizeof *r);
    bool ok = r != NULL;
    if (ok) {
        r->route = 'F';
        r->g = ink2g_attach(&gf, &r->s, why, wn);
        ok = r->g != NULL;
    }
    size_t decoded = 0;
    if (ok) {
        ink2g_set_route(r->g, 1, 0);
        ok = ink2g_decode_all(r->g, &decoded) == 0;
        if (!ok) snprintf(why, wn, "an inkling2_loop tensor could not be decoded to float32");
    }
    if (ok) {
        ink2g_weights(r->g, &r->inner);
        r->w = r->inner;
        r->c.n_ctx = n_ctx; r->c.max_chunk = n_batch; r->c.kv = kind;   // the slot bytes' inputs (dev_instance_bytes)
        ink2_share sh;
        memset(&sh, 0, sizeof sh);
        share_place(&sh, r, mp->cpu_moe, n_batch, n_ctx, slots, dev, step_requested(), prompt_dev_requested(),
                    mp->reserve_vram_pct, t);
        if (t->placed == 'C') snprintf(why, wn, "%s", sh.why[0] ? sh.why : "no placement fits");
    }
    if (r && r->g) ink2g_close(r->g);
    free(r);
    gguf_close(&gf);
    return ok;
}
static const char *placed_words(char p) {
    return p == 'W' ? "every weight on the device" : p == 'M' ? "the expert stacks on the host (--cpu-moe)" : "the CPU";
}

// ---- the JSON fit (R10.32; MANUAL "Fit check as JSON") ----
// The figures the text report prints, kept for the JSON object, which is
// written from them and not recomputed.
typedef struct {
    char route;
    int n_app, n_batch, n_sliding, window, kind;
    uint64_t mapped, dense, small, cache, ec, logits, total, avail;
    const char *gpu;
    const char *kv_note;   // kv_kind_pick's sentence, "" for none
    bool ring_note;        // --kv-ring off, which this engine does not honour
} ink2_json_host;

static const char *kv_kind_code(int kind) {
    return kind == INK2_KV_Q8 ? "q8" : kind == INK2_KV_RT ? "f32_round_trip" : "f32";
}

static void ink2_json_head(fj *w, gguf_file *g, const ink2_shape *s, int n_ctx_want, int n_ctx, int train,
                           int slots, const ink2_json_host *h) {
    fj_obj(w, "model");
    fj_str(w, "architecture", "inkling2_loop");
    fj_i64(w, "layers", s->n_block);
    fj_i64(w, "experts", s->n_expert);
    fj_i64(w, "experts_used", s->n_used);
    fj_bool(w, "sparse", s->n_used < s->n_expert);
    fj_i64(w, "nextn_blocks_declared", 0);
    fj_bool(w, "nextn_blocks_charged", false);
    const uint32_t parts = gguf_get_u32(g, "split.count", 0);
    fj_u64(w, "split_parts", parts > 1 ? parts : 1);
    fj_end(w);
    fj_obj(w, "context");
    fj_i64_or_null(w, "requested", n_ctx_want > 0, n_ctx_want);
    fj_i64(w, "effective", n_ctx);
    fj_i64(w, "trained", train);
    fj_null(w, "cap");
    fj_end(w);
    fj_obj(w, "estimate");
    fj_u64(w, "weights_bytes", h->mapped);
    fj_null(w, "hot_set_bytes");
    fj_null(w, "row_gathered_bytes");
    fj_u64(w, "slots", (uint64_t)slots);
    fj_obj(w, "kv_flat_bytes");
    fj_u64(w, kv_kind_code(h->kind), h->cache);
    fj_end(w);
    fj_end(w);
    fj_obj(w, "machine");
    fj_u64_or_null(w, "available_ram_bytes", h->avail > 0, h->avail);
    fj_str(w, "gpu", h->gpu);
    fj_end(w);
    fj_arr(w, "gates");
    fj_end_arr(w);
}

// the rest: the breakdown, the host plan, the device plan when one was made
// (t; dev_code alone for a plan that could not be sized), the verdict of the
// plan the load takes, and the notes (nodev_code: why there is no device plan)
static void ink2_json_tail(fj *w, const ink2_json_host *h, const ink2_dev_terms *t, const char *dev_code,
                           const char *nodev_code, const char *nodev_msg_or_kv) {
    const bool sized = h->avail > 0;
    const char *host_code = !sized ? "unknown" : h->total <= h->avail ? "fits" : "does_not_fit";
    const bool dev = t || dev_code;
    // A constrained Metal placement falls back to CPU in cuda_bind. Keep
    // the device estimate as a diagnostic and report the host verdict.
    const bool use_dev = dev && !(INK2_METAL && t && t->placed == 'C');
    const char *dev_kv = t ? nodev_msg_or_kv : NULL;
    fj_obj(w, "detail");
    fj_obj(w, "inkling2_loop");
    fj_i64(w, "applications", h->n_app);
    fj_str(w, "route", h->route == 'F' ? "fast" : "reference");
    fj_i64(w, "batch", h->n_batch);
    fj_u64(w, "mapped_bytes", h->mapped);
    fj_u64_or_null(w, "dense_f32_bytes", h->route == 'R', h->dense);
    fj_u64(w, "small_f32_bytes", h->small);
    fj_u64(w, "cache_bytes", h->cache);
    fj_str(w, "cache_kv_format", kv_kind_code(h->kind));
    fj_i64(w, "sliding_applications", h->n_sliding);
    fj_i64(w, "window", h->window);
    fj_u64_or_null(w, "expert_cache_bytes", h->route == 'R', h->ec);
    fj_u64(w, "logits_bytes", h->logits);
    fj_u64(w, "total_bytes", h->total);
    if (!t) {
        fj_null(w, "device");
    } else {
        const size_t rest = t->reserved + t->small + t->slots + t->kept + t->prompt_b;
        fj_obj(w, "device");
        fj_str(w, "placed", t->placed == 'W' ? "all_weights" : t->placed == 'M' ? "experts_on_host" : "cpu");
        fj_u64(w, "device_weight_bytes", t->weights);
        fj_u64(w, "host_weight_bytes", t->host_b);
        fj_i64(w, "host_tensors", t->host_n);
        fj_u64(w, "ladder_bytes", t->lad_b);
        fj_i64(w, "ladder_stacks", t->lad_n);
        fj_u64(w, "buffer_bytes", t->reserved);
        fj_u64(w, "small_bytes", t->small);
        fj_u64(w, "prompt_bytes", t->prompt_b);
        fj_u64(w, "slot_bytes", t->slots);
        fj_i64(w, "host_kv_rings", t->host_kv_n);
        fj_u64(w, "host_kv_bytes", t->host_kv_b);
        fj_u64(w, "kept_bytes", t->kept);
        fj_u64(w, "reserve_bytes", t->reserve_b);
        fj_u64(w, "non_weight_bytes", rest);
        fj_u64(w, "free_bytes", t->free_b);
        fj_u64(w, "total_bytes", t->total_b);
        fj_u64_or_null(w, "os_budget_bytes", t->os_known, t->os_budget);
        fj_u64_or_null(w, "os_usage_bytes", t->os_known, t->os_usage);
        fj_bool(w, "os_budget_bound", t->os_bound);
        fj_end(w);
    }
    fj_end(w);
    fj_end(w);

    fj_obj(w, "plans");
    fj_obj(w, "host");
    fj_str(w, "code", host_code);
    fj_str(w, "kv_format", kv_kind_code(h->kind));
    fj_u64(w, "required_host_bytes", h->total);
    fj_u64_or_null(w, "available_host_bytes", sized, h->avail);
    fj_i64_or_null(w, "spare_host_bytes", sized, fj_spare(h->avail, h->total));
    fj_end(w);
    if (!dev) {
        fj_null(w, "device");
    } else {
        fj_obj(w, "device");
        fj_str(w, "code", t ? dev_code : "unknown");
        fj_str(w, "kv_format", dev_kv);
        fj_null(w, "required_host_bytes");
        fj_null(w, "available_host_bytes");
        fj_null(w, "spare_host_bytes");
        if (!t) {
            fj_null(w, "placement");
        } else {
            fj_obj(w, "placement");
            fj_str(w, "backend", INK2_BACKEND);
            fj_str(w, "device", h->gpu);
            fj_str(w, "memory", INK2_METAL ? "unified" : "discrete");
            // placed names the v1 strategy. Some products can still be host-only.
            fj_str(w, "mode", t->placed == 'C' ? "cpu" :
                   t->placed == 'M' || t->host_n || t->lad_n ? "mixed" : "full");
            fj_u64(w, "budget_bytes", t->free_b);
            fj_null(w, "scratch_and_headroom_bytes");
            fj_null(w, "headroom_bytes");
            fj_null(w, "per_kv_format");
            fj_null(w, "full_offload_kv_format");
            fj_str(w, "experts_on_host", t->placed == 'M' ? "cpu_moe" : NULL);
            fj_end(w);
        }
        fj_end(w);
    }
    fj_end(w);

    fj_obj(w, "verdict");
    fj_str(w, "code", use_dev ? (t ? dev_code : "unknown") : host_code);
    fj_str(w, "plan", use_dev ? "device" : "host");
    fj_str(w, "kv_format", use_dev ? dev_kv : kv_kind_code(h->kind));
    fj_i64_or_null(w, "spare_bytes", !use_dev && sized, fj_spare(h->avail, h->total));
    fj_end(w);

    fj_arr(w, "notes");
    if (!sized) fj_note(w, "available_ram_unknown", "available RAM could not be read, so this is sizes only");
    if (h->kv_note && h->kv_note[0]) fj_note(w, "kv_format_fallback", h->kv_note);
    if (h->ring_note) fj_note(w, "kv_ring_always", RING_NOTE);
    if (nodev_code) fj_note(w, nodev_code, nodev_msg_or_kv);
    fj_end_arr(w);
}

#define TXT(...) do { if (!w) printf(__VA_ARGS__); } while (0)
int model_inkling2_fit_print(gguf_file *g, const char *path, int n_ctx_want, const model_params *mp, int n_seq,
                             fj *w) {
    int n_batch = mp->n_batch;
    const int slots = n_seq > 1 ? n_seq : 1;
    ink2_shape s;
    char why[512] = { 0 };
    if (ink2g_shape(g, &s, why, sizeof why)) {
        if (w) fj_refusal(w, "will_not_load", "loader_refuses", why, 0, 0);
        TXT("fit: %s\n  verdict       WILL NOT LOAD: %s\n", path, why);
        return 1;
    }
    int train = (int)gguf_get_u32(g, "inkling2_loop.context_length", 4096);
    int n_ctx = n_ctx_want > 0 ? n_ctx_want : (train < 4096 ? train : 4096);
    n_batch = ink2_batch_default(n_batch, n_ctx, s.n_expert, mp);
    // the dense float32 tensors the load decodes: every tensor but the expert stacks and their factors, the head at
    // its unpadded rows
    const char route = route_of_env();
    if (!route) {
        if (w) fj_refusal(w, "will_not_load", "invalid_setting", "RUNNER_INKLING2_ROUTE takes \"fast\" or \"reference\"", 0, 0);
        TXT("fit: %s\n  verdict       WILL NOT LOAD: RUNNER_INKLING2_ROUTE takes \"fast\" or \"reference\"\n", path);
        return 1;
    }
    uint64_t dense = 0, small = 0;   // the matrices' float32 (the reference route), the small tensors' (both)
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const gguf_tensor *t = &g->tensors[i];
        if (strstr(t->name, "_exps.")) continue;
        uint64_t n = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
        if (!strcmp(t->name, "output.weight") && t->ne[1] > (uint64_t)s.vocab_used) n = t->ne[0] * (uint64_t)s.vocab_used;
        if (gguf_matrix_name(t->name)) dense += 4 * n;
        else small += 4 * n;
    }
    if (route == 'F') dense = 0;
    // the engine's cache (ink2_cache_init_kind): K and V per application in the kind --kv asks, the sliding ones for
    // the window and the batch, plus each application's four convolution histories; one per slot
    char note[256];
    const int kind = kv_kind_pick_for_file(path, &s, route, n_ctx, n_batch, slots, mp, false,
                                           NULL, NULL, note, sizeof note);
    const uint64_t cache = (uint64_t)slots * ink2_cache_plan_bytes(&s, n_ctx, n_batch, kind);
    int n_sliding = 0;
    for (int a = 0; a < s.n_app; a++) n_sliding += !ink2_app_global(&s, a);
    const uint64_t ec = route == 'R' ? expert_cache_held(&s, env_bytes("RUNNER_INKLING2_EXPERT_CACHE", (size_t)4 << 30)) : 0;
    uint64_t logits = 4ull * (uint64_t)s.vocab_used * (uint64_t)(n_batch + 1);
    uint64_t mapped = gguf_mapped_size(g);
    if (!mapped) for (uint64_t i = 0; i < g->n_tensors; i++) mapped += g->tensors[i].nbytes;
    uint64_t total = dense + small + cache + ec + logits + mapped;
    uint64_t avail = plat_ram_available_bytes();
    // R10.32: the JSON fit's figures are these, the text's own
    char name[160] = "";
    const bool ask = mp->gpu_mode != GPU_OFF && ink2_device_requested();
    const ink2_json_host jh = {
        .gpu = ask && route == 'F' && gpu_available(name, sizeof name) ? name : NULL,
        .route = route, .n_app = s.n_app, .n_batch = n_batch, .n_sliding = n_sliding, .window = s.window,
        .kind = kind, .mapped = mapped, .dense = dense, .small = small, .cache = cache, .ec = ec, .logits = logits,
        .total = total, .avail = avail, .kv_note = note, .ring_note = mp->kv_ring == KV_RING_OFF,
    };
    if (w) ink2_json_head(w, g, &s, n_ctx_want, n_ctx, train, slots, &jh);
    TXT("fit: %s\n", path);
    TXT("  arch          inkling2_loop, %d layers, %d applications, %d experts (%d used)\n",
           s.n_block, s.n_app, s.n_expert, s.n_used);
    TXT("  route         %s\n", route_words(route));
    TXT("  context       %d (trained %d), batch %d\n", n_ctx, train, n_batch);
    TXT("  file mapped   %.2f GiB (%s)\n", mapped / 1073741824.0,
           route == 'F' ? "every weight is read from it" : "the experts are read from it");
    if (route == 'R') TXT("  dense f32     %.2f GiB (the matrices, decoded once)\n", dense / 1073741824.0);
    TXT("  small f32     %.3f GiB (norms, convolution taps, queries, scales, the router; decoded once)\n",
           small / 1073741824.0);
    TXT("  cache         %.2f GiB (%llu bytes; K/V %s per application, the %d sliding ones for window %d + batch; "
           "convolutions%s)\n", cache / 1073741824.0, (unsigned long long)cache, kv_kind_name(kind), n_sliding, s.window,
           slots > 1 ? "; every slot's" : "");
    if (slots > 1) TXT("  slots         %d, each its own cache\n", slots);
    if (note[0]) TXT("  note          %s\n", note);
    if (mp->kv_ring == KV_RING_OFF) TXT("  note          %s\n", RING_NOTE);
    if (route == 'R') TXT("  expert cache  up to %.2f GiB (the budget, RUNNER_INKLING2_EXPERT_CACHE)\n", ec / 1073741824.0);
    TXT("  logits        %.2f GiB\n", logits / 1073741824.0);
    TXT("  total         %.2f GiB of RAM (%.2f GB)\n", total / 1073741824.0, total / 1e9);
    if (avail)
        TXT("  verdict       %s (%.2f GiB available)\n", total <= avail ? "FITS" : "DOES NOT FIT", avail / 1073741824.0);
    else
        TXT("  verdict       unknown (available RAM unreadable)\n");
    // R4.48.8.5: the CUDA route, as its load would place it (a dry run of share_place), with every term the load
    // checks; the non-weight line is everything on the device but the weights
    if (!ask) {
        if (mp->gpu_mode != GPU_OFF) TXT("  device        the CPU (" INK2_DEVICE_HELP ")\n");
        if (w) ink2_json_tail(w, &jh, NULL, NULL, mp->gpu_mode != GPU_OFF ? "device_not_requested" : NULL,
                              INK2_DEVICE_HELP);
        return avail && total > avail ? 1 : 0;
    }
    if (route != 'F') {
        TXT("  device        the CPU (the " INK2_DEV " route takes the fast route's rows only)\n");
        if (w) ink2_json_tail(w, &jh, NULL, NULL, "device_route_cpu_only", "the " INK2_DEV " route takes the fast route's rows only");
        return 0;
    }
    ink2_dev_terms t;
    char dwhy[512] = "";
    if (!fit_device(path, jh.gpu, n_ctx, n_batch, slots, mp, kind, &t, dwhy, sizeof dwhy)) {
        TXT("  device        unknown: %s\n", dwhy);
        if (w) ink2_json_tail(w, &jh, NULL, "unknown", "device_unknown", dwhy);
        return 1;
    }
    if (t.placed == 'C' && !t.total_b) {
        TXT("  device        the CPU: %s\n", dwhy);
        if (w) ink2_json_tail(w, &jh, NULL, NULL, "runs_on_cpu", dwhy);
        return avail && total > avail ? 1 : 0;
    }
    const size_t rest = t.reserved + t.small + t.slots + t.kept + t.prompt_b;
    char tl[200] = "";
    type_list(t.host_types, tl, sizeof tl);
    // R4.48.52: a scaled stack in a type the expert body runs stays on the host for its per-expert factor, not its
    // type: the host-weights line counts the two reasons apart
    if (t.placed != 'C' && (t.host_n > 0 || t.lad_n > 0)) {
        // R4.48.37: some product views stay on the host (their type has no CUDA product kernel), so the placement is
        // stated in bytes, not as "every weight on the device"
        // under --cpu-moe the stacks are on the host by the placement, and the bytes are the other product weights'
        // R4.48.59: and the stacks the ladder left there, counted apart
        char hn[256] = "", ln[160] = "";   // hn holds tl (up to 199 bytes) and its 46 bytes of words
        if (t.host_n > 0) snprintf(hn, sizeof hn, "; %d tensors (types %s) run on the host", t.host_n, tl);
        if (t.lad_n > 0) snprintf(ln, sizeof ln, "; %d expert stacks on the host by the ladder", t.lad_n);
        TXT("  device        " INK2_DEV " route: %s%zu of %zu %s bytes on the device%s%s\n",
               t.placed == 'M' ? "the expert stacks on the host (--cpu-moe); of the other product weights, " : "",
               t.dev_raw, t.dev_raw + t.host_b + t.lad_b, t.placed == 'M' ? "weight" : "product weight", hn, ln);
    } else {
        TXT("  device        " INK2_DEV " route: %s%s%s\n", placed_words(t.placed), t.placed == 'C' ? ": " : "", t.placed == 'C' ? dwhy : "");
    }
    TXT("  dev weights   %.2f GiB (%zu bytes, as the driver allocates them)\n", t.weights / 1073741824.0, t.weights);
    if (t.placed != 'C' && t.host_n > 0 && t.host_scaled > 0)
        TXT("  host weights  %.2f GiB (%zu bytes: %d tensors the " INK2_DEV " products do not run (%s): %d for their type, %d "
               "for a per-expert factor, which the device applies on NVFP4 stacks only; their products run on the "
               "CPU)\n", t.host_b / 1073741824.0, t.host_b, t.host_n, tl, t.host_n - t.host_scaled, t.host_scaled);
    else if (t.placed != 'C' && t.host_n > 0)
        TXT("  host weights  %.2f GiB (%zu bytes: %d tensors whose types the " INK2_DEV " products do not run (%s); their "
               "products run on the CPU)\n", t.host_b / 1073741824.0, t.host_b, t.host_n, tl);
    if (t.placed != 'C' && t.lad_n > 0)   // R4.48.59: why, which rule, and what would bring them back
        TXT("  ladder        %.2f GiB (%zu bytes: %d expert stacks left on the host because every weight on the "
               "device is %zu bytes (%.0f MiB) short; the ladder leaves the stacks outside the loop first, the larger "
               "first, one at a time until the rest fits; a smaller context (-c) or chunk (-b) that frees as much puts "
               "every weight on the device)\n", t.lad_b / 1073741824.0, t.lad_b, t.lad_n, t.lad_short,
               t.lad_short / 1048576.0);
    TXT("  dev buffers   %.2f GiB (%zu bytes: the products', experts', attention's, block's and message step's "
           "reservations at a chunk of %zu)\n",
           t.reserved / 1073741824.0, t.reserved, (size_t)n_batch);
    TXT("  dev small     %.2f GiB (%zu bytes: the attention's small tensors%s)\n", t.small / 1073741824.0, t.small,
           t.step_b > 0 ? " and the resident step's" : "");
    // R4.48.47 stage A (condition 1): the resident prompt's program, at the width the fit chose, or why it is off
    if (t.prompt_T > 0)
        TXT("  dev prompt    %.2f GiB (%zu bytes: the resident prompt's program at T %d; its other rows in the "
               "buffers above)\n", t.prompt_b / 1073741824.0, t.prompt_b, t.prompt_T);
    else
        TXT("  dev prompt    none (%s): the prompt keeps today's route\n", t.prompt_why ? t.prompt_why : "no placement");
    if (t.host_kv_n > 0)
        TXT("  dev slots     %.2f GiB (%zu bytes: %d %s sliding K/V rings in %s and histories; %d global K/V rings, %.2f GiB, in zero-copy pinned host RAM)\n",
            t.slots / 1073741824.0, t.slots, slots, inkling2_slots_possessive(slots), kv_kind_name(kind),
            t.host_kv_n, t.host_kv_b / 1073741824.0);
    else
        TXT("  dev slots     %.2f GiB (%zu bytes: %d %s K/V rings in %s and histories)\n", t.slots / 1073741824.0,
            t.slots, slots, inkling2_slots_possessive(slots), kv_kind_name(kind));
    TXT("  dev kept      %.2f GiB (%zu bytes)\n", t.kept / 1073741824.0, t.kept);
    if (t.reserve_pct > 0)
        TXT("  dev reserve   %.2f GiB (%zu bytes: --reserve vram=%d, %d%% of the device's %zu bytes; the placement, its "
               "buffers included, stays within it)\n", t.reserve_b / 1073741824.0, t.reserve_b, t.reserve_pct, t.reserve_pct,
               t.total_b);
    if (t.os_known)
        TXT("  dev os budget %.2f GiB (%zu bytes: OS video memory budget %.2f GiB, %.2f GiB in use%s)\n",
            t.os_avail / 1073741824.0, t.os_avail, t.os_budget / 1073741824.0,
            t.os_usage / 1073741824.0, t.os_bound ? "; bounds the fit" : "");
    TXT("  non-weight    %.2f GiB (%zu bytes: everything above but the weights)\n", rest / 1073741824.0, rest);
    if (t.whole) {
        const size_t wrest = t.w_reserved + t.w_small + t.w_slots + t.kept;
        TXT("  whole         %.2f GiB of weights (%zu bytes) and %.2f GiB besides them (non-weight %zu bytes): %s, %s\n",
               t.w_weights / 1073741824.0, t.w_weights, wrest / 1073741824.0, wrest,
               t.w_host_n > 0 ? "every weight the " INK2_DEV " products run on the device" : "every weight on the device",
               t.placed == 'W' && !t.lad_n ? "the placement above" : "what a device holding it would need");
    }
    const char *cap_note = t.os_bound ? "; bounded by the OS video-memory budget"
                         : t.reserve_pct > 0 ? "; at most the reserve less the buffers" : "";
    TXT("  dev free      %.2f GiB of %.2f GiB (after the context, the module and the buffers%s)\n",
        t.free_b / 1073741824.0, t.total_b / 1073741824.0, cap_note);
    const char *dv = t.placed == 'W' ? "FITS" : "DOES NOT FIT";
    int dv_kind = kind;   // the cache the device verdict names
    // the generic vocabulary: FITS WITH --kv q8 when the f32 cache leaves the weights off the device and q8 does not
    model_params alt = *mp;
    char anote[256];
    alt.kv_given = true;
    alt.kv_q8 = kind != INK2_KV_Q8;
    alt.kv_fp4 = alt.kv_split = alt.kv_f16 = false;
    const int akind = kv_kind_pick(&s, route, n_ctx, &alt, anote, sizeof anote);
    if (akind != kind) {
        ink2_dev_terms ta;
        char awhy[512] = "";
        if (fit_device(path, jh.gpu, n_ctx, n_batch, slots, mp, akind, &ta, awhy, sizeof awhy)) {
            // R4.48.59: the other cache's fit counts only when every weight goes up (a ladder's partial placement is 'W')
            const bool tw = t.placed == 'W' && !t.lad_n, aw = ta.placed == 'W' && !ta.lad_n;
            if (kind == INK2_KV_Q8 && tw) dv = aw ? "FITS" : "FITS WITH --kv q8";
            if (kind == INK2_KV_Q8 && tw && aw) dv_kind = akind;
            if (kind == INK2_KV_F32 && !tw && aw) { dv = "FITS WITH --kv q8"; dv_kind = akind; }
        }
    }
    // R4.48.37: a fit with weights left on the host says so; the verdict's first word is the generic vocabulary's
    char dvx[320] = "", tle[200] = "";
    type_list(t.host_exp_types, tle, sizeof tle);   // the stacks' own types: the count and the list name the same tensors
    if (t.placed != 'C' && t.host_exp > 0)
        snprintf(dvx, sizeof dvx, "; %d expert stack tensors run on the host (%s)", t.host_exp, tle);
    else if (t.placed != 'C' && t.host_n > 0)
        snprintf(dvx, sizeof dvx, "; %d tensors run on the host (%s)", t.host_n, tl);
    if (t.placed != 'C' && t.lad_n > 0) {   // R4.48.59
        const size_t o = strlen(dvx);
        snprintf(dvx + o, sizeof dvx - o, "; %d expert stacks on the host by the ladder", t.lad_n);
    }
    TXT("  dev verdict   %s%s\n", dv, dvx);
    if (w) ink2_json_tail(w, &jh, &t, !strcmp(dv, "FITS") ? "fits" : strcmp(dv, "DOES NOT FIT") ? "fits_with_kv" : "does_not_fit",
                          NULL, dv_kind == INK2_KV_Q8 ? "q8" : dv_kind == INK2_KV_RT ? "f32_round_trip" : "f32");
    return (avail && total > avail) || (!INK2_METAL && t.placed == 'C') ||
           (t.placed == 'M' && !mp->cpu_moe) ? 1 : 0;
}
#undef TXT

char model_inkling2_route(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r ? r->route : 0;
}

// R4.48.9: the instance's weights are on CUDA
bool model_inkling2_cuda(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->gpu;
}
// R4.48.41: on the CUDA route, how many expert stacks run on the host (their products on the CPU) and, in *total, how
// many the file has: every one under --cpu-moe ('M'), else those whose type the device does not run. -1 off CUDA.
// R4.48.52: the layers whose expert body runs on the host: every layer under 'M', else those with a stack left there
int model_inkling2_cuda_host_layers(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || !r->gpu || !r->share) return 0;
    return r->placed == 'M' ? r->s.n_block : r->share->host_exp_layers;
}
int model_inkling2_cuda_host_stacks(const model_t *m, int *total) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || !r->gpu || !r->share) return -1;
    if (total) *total = r->share->exp_all;
    return r->placed == 'M' ? r->share->exp_all : r->share->host_exp + r->share->lad_n;
}
bool model_inkling2_act8(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->act8 && !r->gpu;
}
bool model_inkling2_last_ok(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->last_ok;
}
// --info adapter: whether a load of this file adds an adapter's deltas on the device (the fast route on Metal, its
// device route requested); the answer --info gives before any load, as gpu_qwen35_ok's
bool model_inkling2_lora_device(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    const char *hd = getenv("RUNNER_TEST_INK2_HOST_DELTA");
    return INK2_HAS_DEV && r && r->route == 'F' && ink2_device_requested() && !(hd && !strcmp(hd, "1"));
}
// the device failed under this instance (gpu_err): it refuses every forward from then on
bool model_inkling2_device_failed(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->gpu_err;
}
const char *model_inkling2_route_detail(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || !r->gpu) return "";
    static _Thread_local char buf[192];
    // R4.48.52: placed=P when the whole placement left product weights on the host (the load line's count), and exp
    // by the layers whose expert body the device runs: on (every layer), part (some), off (none)
    const char p = r->placed ? r->placed : 'W';
    const int hl = r->share ? r->share->host_exp_layers : 0;
    int k = snprintf(buf, sizeof buf, "placed=%c attn=%s exp=%s msg=%s router=%s step=%s",
                     p == 'W' && r->share && r->share->host_n > 0 ? 'P' : p,
                     r->block_on ? "block" : r->attn_on ? "core" : "host",
                     !r->exp_on || hl >= r->s.n_block ? "off" : hl > 0 ? "part" : "on",
                     r->msg_on ? "on" : "off",
                     r->route_on ? "on" : "off",
                     r->step_on ? "on" : "off");
    // a loaded adapter: its deltas the device added and the ones the host did, so far
    if (m->lora && k > 0 && (size_t)k < sizeof buf)
        snprintf(buf + k, sizeof buf - (size_t)k, " lora=dev:%ld,host:%ld,pairs:%d,bytes:%zu,fail:%ld", r->n_lora_dev,
                 r->n_lora_host, r->n_lora_pairs, r->lora_pair_bytes, r->n_lora_pair_fail);
    return buf;
}
// R4.48.54: TEST-ONLY, the 'dev buffers' term the placement counted, and the same term over the handle's buffers now
bool model_inkling2_cuda_test_buffers(const model_t *m, size_t *counted, size_t *now) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || !r->gpu || !r->share) return false;
    *counted = r->share->fit_buffers;
    *now = fit_reserved_bytes(r->gpu);
    return true;
}
size_t model_inkling2_cuda_fit_free(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->share ? r->share->fit_free : 0;
}
size_t model_inkling2_cuda_lin_out_bytes(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->gpu ? gpu_ink2_lin_out_bytes(r->gpu) : 0;
}
size_t model_inkling2_cuda_slot_fit_bytes(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || !r->share || !r->gpu) return 0;
    return dev_slot_layout_masked(&r->s, r->c.n_ctx, r->c.max_chunk,
                                  r->c.kv == INK2_KV_Q8 ? INK2_KV_Q8 : INK2_KV_F32,
                                  r->share->attn_dev, r->share->block_dev ? r->s.conv_k - 1 : 0,
                                  r->share->step_base >= 0, r->share->host_kv_mask,
                                  r->share->kv_dev_rows, dev_alloc_bytes);
}
size_t model_inkling2_cuda_block_buf_bytes(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->gpu ? gpu_ink2_block_bytes(r->gpu) : 0;
}
long model_inkling2_cuda_block_calls(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->block_on ? r->n_block_calls : -1;
}
long model_inkling2_cuda_msg_calls(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->msg_on ? r->n_msg_calls : -1;
}
long model_inkling2_cuda_route_calls(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->route_on ? r->n_route : -1;
}
long model_inkling2_cuda_step_calls(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->step_on ? r->n_step : -1;
}
bool model_inkling2_cuda_step_bytes(const model_t *m, size_t out[5]) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || !r->step_on || !r->share || r->share->step_base < 0 || !out) return false;
    out[0] = step_dev_bytes(r);
    // as allocated: the small tensors from step_base (their count by the same list), then the program's allocations
    ink2_step_app *apps = calloc((size_t)r->s.n_app, sizeof *apps);
    ink2_step_plan P = { 0 };
    P.app = apps;
    const int ns = apps && ink2_step_plan_build(&r->s, &r->w, &P) == INK2_OK ? step_smalls(r, &P, NULL, NULL) : -1;
    free(apps);
    if (ns <= 0) return false;
    size_t real = 0;
    for (int k = 0; k < ns; k++) real += dev_alloc_bytes(gpu_ink2_test_tensor_bytes(r->share->gpu, r->share->step_base + k));
    size_t got[16], sz[16];
    const int na = gpu_ink2_test_step_allocs(r->gpu, got), nf = gpu_ink2_step_sizes(r->s.n_app, r->s.hidden, r->s.vocab_used, sz);
    bool same = na == nf && na > 0;
    for (int k = 0; k < na; k++) {
        real += dev_alloc_bytes(got[k]);
        if (k < nf) same = same && (k == 0 ? got[k] <= sz[k] : got[k] == sz[k]);
    }
    out[1] = real;
    const int hist = r->share->block_dev ? r->s.conv_k - 1 : 0;
    out[2] = dev_instance_bytes(r, r->share->attn_dev, hist, true) - dev_instance_bytes(r, r->share->attn_dev, hist, false);
    out[3] = dev_alloc_bytes(gpu_ink2_kv_post_bytes(r->kv));
    out[4] = same;
    return true;
}
long model_inkling2_cuda_post_ups(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r ? r->n_post_up : -1;
}
long model_inkling2_cuda_prompt_calls(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->prompt_on ? r->n_prompt : -1;
}
int model_inkling2_cuda_prompt_width(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r && r->prompt_on ? r->prompt_T : 0;
}
int model_inkling2_cuda_prompt_min_piece(const model_t *m) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    return r ? r->min_piece : 0;
}
bool model_inkling2_cuda_prompt_bytes(const model_t *m, size_t out[2]) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || !r->prompt_on || !r->share || r->share->step_base < 0 || !out) return false;
    out[0] = r->share->prompt_b;
    size_t got[4], real = 0;
    const int na = gpu_ink2_test_prompt_allocs(r->gpu, got);
    for (int k = 0; k < na; k++) real += dev_alloc_bytes(got[k]);
    if (!r->step_on) {   // the step's small tensors and this slot's post convolutions' copies, which the prompt set up
        ink2_step_app *apps = calloc((size_t)r->s.n_app, sizeof *apps);
        ink2_step_plan P = { 0 };
        P.app = apps;
        const int ns = apps && ink2_step_plan_build(&r->s, &r->w, &P) == INK2_OK ? step_smalls(r, &P, NULL, NULL) : -1;
        free(apps);
        if (ns <= 0) return false;
        for (int k = 0; k < ns; k++) real += dev_alloc_bytes(gpu_ink2_test_tensor_bytes(r->share->gpu, r->share->step_base + k));
        real += dev_alloc_bytes(gpu_ink2_kv_post_bytes(r->kv));
    }
    out[1] = real;
    return na > 0;
}
// TEST-ONLY (R4.48.45): the fit's buffers term for the loaded handle's reservations (out[0], the fit's own
// function) and what the driver takes for them (out[1]: each buffer through dev_alloc_bytes, as the weights)
bool model_inkling2_cuda_buffer_bytes(const model_t *m, size_t out[2]) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || !r->gpu || !out) return false;
    size_t c[64];
    const int n = gpu_ink2_reserved_caps(r->gpu, c, 64);
    out[0] = fit_reserved_bytes(r->gpu);
    out[1] = 0;
    for (int k = 0; k < n; k++) out[1] += dev_alloc_bytes(c[k]);
    return n > 0;
}
long model_inkling2_cuda_attn_calls(const model_t *m, size_t *kv_bytes) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (kv_bytes) *kv_bytes = r ? gpu_ink2_kv_bytes(r->kv) : 0;
    return r && r->attn_on ? r->n_attn : -1;
}
bool model_inkling2_cuda_placement(const model_t *m, char *placed, size_t *need, const void **handle) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (placed) *placed = r ? r->placed : 0;
    if (need) *need = r ? r->need : 0;
    if (handle) *handle = r ? (const void *)r->gpu : NULL;
    return r && r->gpu;
}
void model_inkling2_cuda_calls(const model_t *m, long *n_products, long *n_expert_bodies) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (n_products) *n_products = r ? r->n_lin : 0;
    if (n_expert_bodies) *n_expert_bodies = r ? r->n_exp : 0;
}
bool model_inkling2_cuda_holds(const model_t *m, const char *name) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || !r->gpu || !name) return false;
    for (int i = 0; i < r->n_dev; i++)
        if (!strcmp(r->dev_of[i]->name, name)) return true;
    return false;
}
// TEST-ONLY: every device tensor copied back and decoded (dequant_row, row by row) against the host's decode of the
// view it was put from, bit for bit; a stack's factors compared apart. False: no device, or a copy failed.
bool model_inkling2_cuda_readback(model_t *m, int *n_tensors, int *n_differ, char *first, size_t first_cap) {
    ink2_rt *r = m ? rt_of(m) : NULL;
    if (n_tensors) *n_tensors = 0;
    if (n_differ) *n_differ = 0;
    if (first && first_cap) first[0] = 0;
    if (!r || !r->gpu) return false;
    int bad = 0;
    for (int i = 0; i < r->n_dev; i++) {
        const ink2_tensor *t = r->dev_of[i];
        const int64_t nr = view_rows(t), nc = t->ne[0];
        const size_t rb = view_row_bytes(t), bytes = rb * (size_t)nr;   // D1b: a router's float32 rows too
        const int qt = view_qtype(t);
        const unsigned char *src = view_src(t);
        const int ns = view_scales(t);
        unsigned char *q = malloc(bytes);
        float *sc = ns ? malloc(sizeof(float) * (size_t)ns) : NULL, *a = malloc(sizeof(float) * (size_t)nc),
              *b = malloc(sizeof(float) * (size_t)nc);
        bool ok = q && a && b && (!ns || sc) && gpu_ink2_get(r->gpu, i, q, bytes, sc, ns);
        if (!ok) { free(q); free(sc); free(a); free(b); return false; }
        bool same = !ns || !memcmp(sc, t->q_scale, sizeof(float) * (size_t)ns);
        for (int64_t row = 0; same && row < nr; row++) {
            dequant_row(qt, q + rb * (size_t)row, a, (int)nc);
            dequant_row(qt, src + rb * (size_t)row, b, (int)nc);
            same = !memcmp(a, b, sizeof(float) * (size_t)nc);
        }
        if (!same && !bad++ && first && first_cap) snprintf(first, first_cap, "%s", t->name);
        free(q); free(sc); free(a); free(b);
    }
    if (n_tensors) *n_tensors = r->n_dev;
    if (n_differ) *n_differ = bad;
    return true;
}

// R4.48.47.3 (a1) TEST-ONLY: the device tensors that carry per-expert factors (the expert body reads them on the
// device since (a1)), and how many of those copies differ from the host's array byte for byte
bool model_inkling2_cuda_test_factors(model_t *m, int *n_stacks, int *n_differ) {
    ink2_rt *r = m ? rt_of(m) : NULL;
    if (n_stacks) *n_stacks = 0;
    if (n_differ) *n_differ = 0;
    if (!r || !r->gpu) return false;
    int n = 0, bad = 0;
    for (int i = 0; i < r->n_dev; i++) {
        const ink2_tensor *t = r->dev_of[i];
        const int ns = view_scales(t);
        if (!ns) continue;
        const size_t bytes = view_row_bytes(t) * (size_t)view_rows(t);
        unsigned char *q = malloc(bytes);
        float *sc = malloc(sizeof(float) * (size_t)ns);
        const bool ok = q && sc && gpu_ink2_get(r->gpu, i, q, bytes, sc, ns);
        if (ok) { n++; bad += memcmp(sc, t->q_scale, sizeof(float) * (size_t)ns) != 0; }
        free(q); free(sc);
        if (!ok) return false;
    }
    if (n_stacks) *n_stacks = n;
    if (n_differ) *n_differ = bad;
    return true;
}

typedef struct {
    void (*fn)(const void *addr, size_t len, void *ctx);
    void  *ctx;
} ink2_host_each_ctx;

static int ink2_host_exp_cb(void *ctx, const ink2_tensor *t) {
    ink2_host_each_ctx *c = ctx;
    if (!t || !t->q || t->dev != NULL) return 0;
    if (!strstr(t->name, ".mlp.experts.")) return 0;
    int64_t nr = view_rows(t);
    size_t rb = view_row_bytes(t);
    if (nr > 0 && rb > 0) c->fn(t->q, rb * (size_t)nr, c->ctx);
    int ns = view_scales(t);
    if (t->q_scale && ns > 0) c->fn(t->q_scale, sizeof(float) * (size_t)ns, c->ctx);
    return 0;
}

void model_inkling2_each_host_range(const model_t *m,
                                    void (*fn)(const void *addr, size_t len, void *ctx),
                                    void *ctx) {
    const ink2_rt *r = m ? (const ink2_rt *)m->ink2 : NULL;
    if (!r || !fn || m->gf.header_only) return;
    if (r->gpu) {
        // Whole model on CUDA ('W'): device-resident, populate nothing on host.
        if (r->placed != 'M') return;
        // --cpu-moe CUDA ('M'): populate only the host-computed expert stacks.
        ink2_host_each_ctx c = { fn, ctx };
        if (r->g) (void)ink2g_each_view(r->g, ink2_host_exp_cb, &c);
        return;
    }
    // Pure CPU Inkling 2: populate every GGUF part's tensor data section,
    // skipping the GGUF header prefix.
    uint32_t np = gguf_map_count(&m->gf);
    for (uint32_t i = 0; i < np; i++) {
        size_t sz = 0;
        const uint8_t *mp = gguf_map_part(&m->gf, i, &sz);
        size_t off = gguf_map_data_offset(&m->gf, i);
        if (mp && sz > off) fn(mp + off, sz - off, ctx);
    }
}

typedef struct {
    model_mem_range *out;
    size_t           max;
    size_t           n;
    uint64_t         total;
} ink2_host_walk;

static void ink2_host_collect_cb(const void *addr, size_t len, void *ctx) {
    ink2_host_walk *w = ctx;
    if (!addr || !len) return;
    if (w->out && w->n < w->max) w->out[w->n] = (model_mem_range){ addr, len };
    w->n++;
    w->total += (uint64_t)len;
}

size_t model_inkling2_host_ranges(const model_t *m, model_mem_range *out, size_t max, uint64_t *total_bytes) {
    if (total_bytes) *total_bytes = 0;
    ink2_host_walk w = { out, max, 0, 0 };
    model_inkling2_each_host_range(m, ink2_host_collect_cb, &w);
    if (total_bytes) *total_bytes = w.total;
    return w.n;
}
