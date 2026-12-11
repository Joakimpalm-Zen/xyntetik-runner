// Llama-family transformer: weight wiring + batched forward pass.
#include "model.h"
#include "inkling2_model.h"
#include "micro_sched.h"   // R3.72: a tiled turn's decode schedule

#include <errno.h>
#include "gpu.h"
#include "vramreg.h"
#include "compat.h"
#include "template.h"   // HARMONY_THINK_OPEN/CLOSE for the gpt-oss channel split
#include "build_arch.h" // RUNNER_BUILD_ARCH for the route record
#include "clef.h"       // the joint schema head bound below (struct only)
#include "fpclass.h"    // the teacher's log-probabilities, under fast math
#include "json.h"       // json_numg: a trace's numbers, null when not finite
#include "kernel_args.h" // DN_L2_EPS, the DeltaNet q/k L2 norm's epsilon
#include "gpu_tables.h"  // the device's per-layer tables, priced by the fit

#include <math.h>
#include "act.h"     // sigmoid_f, silu_f: safe under fast math
#include "pmath.h"
#include "softmax.h"   // softmax, softmax_sink: one copy, tests/test_pmath_callers.c reads it too
#include "pm_order.h"   // PM_IN_ORDER: sums a portable build keeps in order (R6.86)
#include "qsa_score.h"  // Qwen4's indexer scores and selection, a strict object (R22.11 PR 3b)
#include <float.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Generous per-axis ceiling for geometry read out of an untrusted GGUF: real
// models are orders of magnitude smaller, and every axis below this bound
// keeps the int products the loader and forward pass compute from it
// (n_head*head_dim, 2*n_ff_exp, batch*width) far inside their type.
#define MDL_DIM_MAX 1048576   /* 2^20 elements per axis */
// Routed-expert count ceiling. Mixtral 8, Qwen3-MoE 128, gpt-oss 128, gemma-4
// 128, Qwen3.8-Flash-Next 512 per block; this bounds the per-expert arrays.
#define MOE_EXPERTS_MAX 1024
// The experts a token picks (expert_used_count): the per-token selection
// arrays hold this many, and moe_router_ok refuses a router past it for
// every MoE binder (R6.68.89). Real routers pick 1 to 16.
#define MOE_USED_MAX 256

// `{arch}.KEY`: the metadata name an architecture's value is read under,
// spelled into buf and returned. AK(KEY) is the one spelling of it in this
// file, over the caller's `char key[]` and `arch`: the binders, the fit and
// the rope setup all read through it (R6.68.28; FK, SK and RK were three
// function-local copies, defined and undefined six times).
static const char *meta_key(char *buf, size_t n, const char *arch, const char *k) {
    snprintf(buf, n, "%s.%s", arch, k);
    return buf;
}
#define AK(k) meta_key(key, sizeof key, arch, (k))

// The plan the fit's dry bind runs over (R6.68.45), NULL at every other
// moment. --info fit reads a header-only handle (gguf_open_header: no tensor
// has data) and plans it with the load's own binders, the tensor ones too:
// while this points at that plan they find, type and shape-check every tensor
// exactly as for a load and read none, and their refusals become the fit's
// reason. Only fit_plan sets it, around one bind_tensors call that loads
// nothing, and model_bind_weights refuses to start while it is set.
static _Thread_local model_t *t_bind_dry;

// Keeps a plan's first refusal, without its "error: " and line end, as the
// reason the fit reports.
__attribute__((format(printf, 2, 0)))
static void plan_keep(model_t *m, const char *fmt, va_list ap) {
    if (m->plan_why[0]) return;
    char buf[sizeof m->plan_why + 8];
    vsnprintf(buf, sizeof buf, fmt, ap);
    const char *t = strncmp(buf, "error: ", 7) ? buf : buf + 7;
    size_t n = strlen(t);
    while (n && (t[n - 1] == '\n' || t[n - 1] == ' ')) n--;
    snprintf(m->plan_why, sizeof m->plan_why, "%.*s", (int)n, t);
}

// The plan binders' messages (R6.68.29). On a load they go to stderr as they
// always did. On a plan made for --info fit (m->plan_only) a refusal is kept,
// the first one, as the reason the fit reports, and the informational lines a
// load prints about a family are not printed. Only model_fit's own plan sets
// plan_only; model_bind_weights clears it, so it cannot quiet a load.
__attribute__((format(printf, 2, 3)))
static void bind_err(model_t *m, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    if (!m->plan_only) vfprintf(stderr, fmt, ap);
    else plan_keep(m, fmt, ap);
    va_end(ap);
}
__attribute__((format(printf, 2, 3)))
static void bind_note(model_t *m, const char *fmt, ...) {
    if (m->plan_only) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
}

// The tensor helpers' refusals (need_tensor, the shape and type checks,
// tensor_to_f32, the expert-count and Clef matrix checks), which have no
// model to hand: to stderr, as bind_err's are on a load, and kept as the
// fit's reason in the dry bind (R6.68.45).
__attribute__((format(printf, 1, 2)))
static void tensor_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    if (t_bind_dry) plan_keep(t_bind_dry, fmt, ap);
    else vfprintf(stderr, fmt, ap);
    va_end(ap);
}

// A model's architecture row (arch.h): the one admission looked up, or the
// unknown row for a model_t built without a load.
static const arch_desc *model_ad(const model_t *m) {
    return m->ad ? m->ad : arch_find(NULL);
}

// ---------------------------------------------------------------- helpers

static void model_record_file_id(model_t *m, const char *path) {
    // One notion of what a file *is*, shared with the weight registries: the
    // prefix-cache key and the sharing key deciding identity differently is
    // how the 2026-08-04 defect stayed invisible (the cache keyed real
    // checkpoints fine while the sharing lookup silently missed on them).
    // registry=NULL keeps this call quiet — on this same load path the loss
    // has already been reported by the host-weights lookup.
    uint64_t size = 0, ino = 0;
    int64_t mtime = 0, fctime = 0;
    if (m->gf.n_maps > 1) {
        // A stat tuple for one shard is not the identity of the set. Until a
        // whole-set key exists, disable persistent-prefix identity rather than
        // reusing state after an unselected shard changed on disk.
        m->file_id_ok = false;
        m->file_size = gguf_mapped_size(&m->gf);
        m->file_ino = 0;
        m->file_mtime_ns = 0;
        m->file_ctime_ns = 0;
    } else if (model_file_identity(path, NULL, &size, &ino, &mtime, &fctime)) {
        m->file_id_ok = true;
        m->file_size = size;
        m->file_ino = ino;
        m->file_mtime_ns = mtime;
        m->file_ctime_ns = fctime;
    } else {
        // Still include the mapped length in identities on platforms where
        // stat failed, rather than falling back to path alone.
        m->file_id_ok = false;
        m->file_size = gguf_mapped_size(&m->gf);
        m->file_ino = 0;
        m->file_mtime_ns = 0;
        m->file_ctime_ns = 0;
    }
}

// Materialize a tensor into a freshly-allocated f32 buffer holding at least
// `need` elements. Returns NULL when t is absent (a legitimate result for
// optional tensors). If t is present but the allocation fails, sets *ok =
// false and returns NULL, so an out-of-memory condition is never silently
// mistaken for an absent optional tensor (which would change the forward-pass
// math without any error).
//
// `need` is what the FORWARD PASS will index this vector with, and it is
// mandatory because the two are otherwise unrelated: every consumer of these
// buffers (norms over n_embd or a head, biases over q_dim/kv_dim, sinks over
// n_head, expert scales over n_expert) reads a count derived from geometry
// metadata, never from the tensor's own length. A file whose vector is
// shorter than the geometry that indexes it read past the buffer — so the
// count is stated here, once, at the point the buffer is created.
static float *tensor_to_f32(gguf_tensor *t, int64_t need, bool *ok) {
    if (!t) return NULL;
    // The element count comes from untrusted GGUF dimensions. Compute it with
    // overflow checks (a raw ne[0]*ne[1]*ne[2]*ne[3] can wrap) and make sure the
    // f32 allocation size cannot overflow either. gguf_open already bounded
    // t->nbytes to the mapping; cross-check that the bytes this dequant/copy
    // will touch (rows * row_size) actually fit inside that mapped extent so a
    // shape larger than the stored data can never be read past.
    uint64_t n64, rows;
    if (!checked_u64_mul(t->ne[0], t->ne[1], &n64) ||
        !checked_u64_mul(n64, t->ne[2], &n64) ||
        !checked_u64_mul(n64, t->ne[3], &n64) ||
        n64 == 0 || n64 > SIZE_MAX / sizeof(float)) {
        *ok = false; return NULL;
    }
    size_t rs = ggml_row_size(t->type, (int64_t)t->ne[0]);
    rows = n64 / t->ne[0];
    if (rs == 0 || rows > t->nbytes / rs) { *ok = false; return NULL; }
    if (need > 0 && n64 < (uint64_t)need) {
        tensor_err("error: tensor %s holds %llu values but this model "
                   "geometry indexes %lld of them\n", t->name,
                   (unsigned long long)n64, (long long)need);
        *ok = false; return NULL;
    }
    // The fit's dry bind (t_bind_dry): every check above is the load's, and
    // the handle holds no data to convert. One value stands in for the vector,
    // so the bind's answer (absent, present, refused) is the load's; no binder
    // reads a converted vector, and model_free_weights releases it with the
    // plan (R6.68.45).
    if (t_bind_dry) {
        float *held = calloc(1, sizeof(float));
        if (!held) *ok = false;
        return held;
    }
    int64_t n = (int64_t)n64;
    float *out = malloc(sizeof(float) * (size_t)n);
    if (!out) { *ok = false; return NULL; }
    if (t->type == T_F32) {
        memcpy(out, t->data, sizeof(float) * (size_t)n);
    } else {
        for (uint64_t r = 0; r < rows; r++)
            dequant_row(t->type, (uint8_t *)t->data + r * rs,
                        out + r * t->ne[0], (int)t->ne[0]);
    }
    if (t->scale != 1.0f)
        for (int64_t i = 0; i < n; i++) out[i] *= t->scale;
    return out;
}

static gguf_tensor *need_tensor(gguf_file *g, const char *fmt, int i, bool *ok) {
    char name[128];
    snprintf(name, sizeof(name), fmt, i);
    gguf_tensor *t = gguf_find_tensor(g, name);
    if (!t) { tensor_err("error: missing tensor %s\n", name); *ok = false; return NULL; }
    if (!ggml_type_supported(t->type)) {
        tensor_err("error: tensor %s has unsupported type %d (%s)\n",
                   name, t->type, ggml_type_name(t->type));
        *ok = false;
        return NULL;
    }
    return t;
}

// A weight whose ggml type this build cannot decode. need_tensor already
// refuses one; the OPTIONAL weights (gemma4's V, apertus's ffn_gate, the fused
// expert banks) arrive through opt_tensor, which cannot report and must not
// silently drop a tensor that IS present. dequant_block ignores a type it does
// not know, so an unchecked one leaves the scratch buffer at whatever it
// already held and the model runs on uninitialized memory — plausible output,
// silently wrong. Every weight the forward pass drives goes through the shape
// checks below, so the type check belongs with them.
static bool check_type(const gguf_tensor *t, const char *what, int layer) {
    if (!t || ggml_type_supported(t->type)) return true;
    tensor_err("error: tensor %s in blk.%d has unsupported type %d (%s)\n",
               what, layer, t->type, ggml_type_name(t->type));
    return false;
}

// Reject a weight tensor whose dimensions do not match the geometry the forward
// pass will drive it with. matvec reads n_out rows of n_in elements each, at a
// stride derived from n_in, so ne[0] must equal n_in exactly (a wrong row length
// mis-strides every row) and ne[1] must cover the n_out rows that will be read
// (a shorter tensor would be read past its mapped bytes). A NULL tensor is a
// legitimately-absent optional weight (e.g. gemma4 V) and is accepted here.
static bool check_shape(gguf_tensor *t, int n_in, int n_out,
                        const char *what, int layer) {
    if (!t) return true;
    if (!check_type(t, what, layer)) return false;
    if ((int64_t)t->ne[0] != n_in || (int64_t)t->ne[1] < n_out) {
        tensor_err("error: tensor %s in blk.%d has shape [%llu,%llu], "
                   "expected [%d,>=%d] for this model geometry\n",
                   what, layer, (unsigned long long)t->ne[0],
                   (unsigned long long)t->ne[1], n_in, n_out);
        return false;
    }
    return true;
}

// A fused 3D MoE expert tensor: ne[0]/ne[1] must be EXACT (they are the row
// length and per-expert row count the forward pass slices with — see
// moe_expert_weight — so a mismatch drifts every expert's offset, not just the
// last), and ne[2] must hold EXACTLY n_expert expert blocks — the caller
// passes the layer's own n_expert (from its router tensor, possibly smaller
// than the model's declared expert_count when --prune-experts wrote this
// layer), and every one of a layer's expert tensors must agree on it exactly:
// a mismatch between, say, ffn_gate_exps and ffn_down_exps silently drifts
// one of them out of alignment with the router's selection indices. Without
// this a crafted (or partially-pruned) GGUF whose expert tensors disagree
// with the declared geometry loads clean and is then read out of bounds or
// misaligned at decode time (RNC-1).
static bool check_shape3(gguf_tensor *t, int ne0, int ne1, int n_expert,
                         const char *what, int layer) {
    if (!t) return true;
    if (!check_type(t, what, layer)) return false;
    if ((int64_t)t->ne[0] != ne0 || (int64_t)t->ne[1] != ne1 ||
        (int64_t)t->ne[2] != n_expert) {
        tensor_err("error: MoE tensor %s in blk.%d has shape "
                   "[%llu,%llu,%llu], expected [%d,%d,%d]\n",
                   what, layer, (unsigned long long)t->ne[0],
                   (unsigned long long)t->ne[1], (unsigned long long)t->ne[2],
                   ne0, ne1, n_expert);
        return false;
    }
    return true;
}

// Carve a row range out of a tensor without copying. A row is a whole number
// of quantization blocks (row length is always a multiple of the block size),
// so the slice starts at an exact byte offset into the same mmapped data.
static gguf_tensor *slice_rows(gguf_tensor *src, gguf_tensor *dst,
                               int64_t row0, int64_t nrows) {
    if (!src) return NULL;
    size_t rs = ggml_row_size(src->type, (int64_t)src->ne[0]);
    *dst = *src;
    dst->ne[1] = (uint64_t)nrows;
    dst->ne[2] = dst->ne[3] = 1;
    // a header-only handle (the fit's dry bind) has no data to point into
    dst->data  = src->data ? (uint8_t *)src->data + (size_t)row0 * rs : NULL;
    dst->nbytes = (uint64_t)nrows * rs;
    return dst;
}

// <arch>.expert_count_per_layer: written by --prune-experts (one u32 per
// block, 0 for a non-MoE block). When present it must agree with every
// router tensor; a header that says one thing while the tensors say another
// is exactly the silent mis-sizing this key exists to prevent, so a
// disagreement refuses the load by name. Absent means the file predates the
// key and each layer's count comes from its router alone, as before.
static bool declared_layer_experts_ok(gguf_file *g, int layer, int have) {
    const char *arch = gguf_get_str(g, "general.architecture", "");
    char key[128];
    gguf_kv *kv = gguf_get(g, AK("expert_count_per_layer"));
    if (!kv) return true;
    if (kv->type != GGUF_T_ARR || kv->arr_type != GGUF_T_U32 || !kv->arr_raw) {
        tensor_err("error: %s must be an array of u32\n", key);
        return false;
    }
    if ((uint64_t)layer >= kv->arr_n) {
        tensor_err("error: %s has %llu entries but blk.%d is a MoE layer\n",
                   key, (unsigned long long)kv->arr_n, layer);
        return false;
    }
    uint32_t declared;
    memcpy(&declared, (const uint8_t *)kv->arr_raw + 4u * (uint64_t)layer, 4);
    if ((int)declared != have) {
        tensor_err("error: %s declares %u experts for blk.%d but its "
                   "router tensor carries %d; the header and the tensors "
                   "disagree\n", key, declared, layer, have);
        return false;
    }
    return true;
}

static gguf_tensor *opt_tensor(gguf_file *g, const char *fmt, int i) {
    char name[128];
    snprintf(name, sizeof(name), fmt, i);
    return gguf_find_tensor(g, name);
}

// Two row ranges in Qwen4's fused projections, in exporter order. The
// views borrow the tensor's backing mapping, including on a split GGUF.
enum {
    QWEN4_HC_ATTN = 0, QWEN4_HC_FFN = 2,
    QWEN4_QKV_GATE = 4, QWEN4_BETA_ALPHA = 6, QWEN4_FUSED_VIEWS = 8,
};

static bool bind_qwen4_pair(gguf_file *g, int i, int width, const char *fused,
                            const char *left, int left_rows, gguf_tensor **a,
                            const char *right, int right_rows, gguf_tensor **b,
                            gguf_tensor *views) {
    gguf_tensor *t = opt_tensor(g, fused, i);
    if (!t) {
        bool ok = true;
        *a = need_tensor(g, left, i, &ok);
        *b = need_tensor(g, right, i, &ok);
        return ok;
    }
    if (opt_tensor(g, left, i) || opt_tensor(g, right, i)) {
        tensor_err("error: tensor %s also has separate projections\n", t->name);
        return false;
    }
    if (!check_type(t, t->name, i)) return false;
    uint64_t rows = (uint64_t)left_rows + right_rows;
    if (t->n_dims != 2 || t->ne[0] != (uint64_t)width || t->ne[1] != rows) {
        tensor_err("error: tensor %s must have shape [%d,%llu]\n",
                   t->name, width, (unsigned long long)rows);
        return false;
    }
    *a = slice_rows(t, &views[0], 0, left_rows);
    *b = slice_rows(t, &views[1], left_rows, right_rows);
    snprintf(views[0].name, sizeof views[0].name, left, i);
    snprintf(views[1].name, sizeof views[1].name, right, i);
    return true;
}

// qwen4exp hyper-connection tensors of one block (both mixers), and its
// PLE block when this is the one. Shapes per llama.cpp b11433
// qwen4exp.cpp::load_arch_tensors: norms [n_embd, hc] (read flat as
// hc*n_embd F32), down [hc*n_embd, low_rank], up [low_rank, hc*n_embd],
// inject [hc*n_embd, hc]. The indexer tensors on a full-attention block are
// checked present here; the CPU route reads them for the sparse attention
// (attn_qsa), and the device route, which has no sparse attention yet, runs
// attention dense under the indexer's top_k (runtime_context holds it there).
static bool bind_hc_block(model_t *m, gguf_file *g, layer_t *l, int i) {
    bool ok = true;
    int hcd = m->hc_count * m->n_embd, lr = m->hc_low_rank;
    gguf_tensor *an = need_tensor(g, "blk.%d.hc_attn_norm.weight", i, &ok);
    gguf_tensor *fn = need_tensor(g, "blk.%d.hc_ffn_norm.weight",  i, &ok);
    l->hc_attn_up     = need_tensor(g, "blk.%d.hc_attn_up.weight",     i, &ok);
    l->hc_ffn_up      = need_tensor(g, "blk.%d.hc_ffn_up.weight",      i, &ok);
    gguf_tensor *v = &m->fused_splits[(size_t)i * QWEN4_FUSED_VIEWS];
    if (!ok ||
        !bind_qwen4_pair(g, i, hcd, "blk.%d.hc_attn_down_inject.weight",
                        "blk.%d.hc_attn_down.weight", lr, &l->hc_attn_down,
                        "blk.%d.hc_attn_inject.weight", m->hc_count, &l->hc_attn_inject,
                        v + QWEN4_HC_ATTN) ||
        !bind_qwen4_pair(g, i, hcd, "blk.%d.hc_ffn_down_inject.weight",
                        "blk.%d.hc_ffn_down.weight", lr, &l->hc_ffn_down,
                        "blk.%d.hc_ffn_inject.weight", m->hc_count, &l->hc_ffn_inject,
                        v + QWEN4_HC_FFN))
        return false;
    if (!check_shape(l->hc_attn_down, hcd, lr, "hc_attn_down", i) ||
        !check_shape(l->hc_attn_up, lr, hcd, "hc_attn_up", i) ||
        !check_shape(l->hc_attn_inject, hcd, m->hc_count, "hc_attn_inject", i) ||
        !check_shape(l->hc_ffn_down, hcd, lr, "hc_ffn_down", i) ||
        !check_shape(l->hc_ffn_up, lr, hcd, "hc_ffn_up", i) ||
        !check_shape(l->hc_ffn_inject, hcd, m->hc_count, "hc_ffn_inject", i))
        return false;
    l->hc_attn_norm = tensor_to_f32(an, hcd, &ok);
    l->hc_ffn_norm  = tensor_to_f32(fn, hcd, &ok);
    if (!ok) return false;
    // Older external heads omit the indexer entirely. The trunk and a head
    // declaring it use the same four tensors, even off the trunk interval.
    bool full_attn = i < m->n_layer ? !l->recurrent
                    : (i + 1) % m->full_attn_interval == 0 ||
                      opt_tensor(g, "blk.%d.indexer.q_proj.weight", i) != NULL ||
                      m->qwen4_text_export;
    if (full_attn) {
        static const char *const idx[] = { "blk.%d.indexer.q_proj.weight",
            "blk.%d.indexer.k_proj.weight", "blk.%d.indexer.q_norm.weight",
            "blk.%d.indexer.k_norm.weight" };
        gguf_tensor *w[4];
        for (size_t k = 0; k < sizeof idx / sizeof idx[0]; k++)
            w[k] = need_tensor(g, idx[k], i, &ok);
        if (!ok ||
            (m->qwen4_index_dim &&
             (!check_shape(w[0], m->n_embd, m->qwen4_index_dim * m->qwen4_index_heads, w[0]->name, i) ||
              !check_shape(w[1], m->n_embd, m->qwen4_index_dim, w[1]->name, i) ||
              !check_shape(w[2], m->qwen4_index_dim, 1, w[2]->name, i) ||
              !check_shape(w[3], m->qwen4_index_dim, 1, w[3]->name, i))))
            return false;
        // the indexer runs on a text export's trunk (qsa_select) and on its
        // MTP head's block (R22.15: the publisher's configuration makes every
        // MTP layer indexed_attention, with the trunk's one budget and ratio);
        // its norms are read whole per row, so they are kept as F32
        if (m->qwen4_text_export && m->qwen4_index_dim) {
            l->idx_wq = w[0];
            l->idx_wk = w[1];
            l->idx_qnorm = tensor_to_f32(w[2], m->qwen4_index_dim, &ok);
            l->idx_knorm = tensor_to_f32(w[3], m->qwen4_index_dim, &ok);
            if (!ok) return false;
        }
    }
    if (i == m->ple4_layer) {
        l->ple4 = true;
        l->ple4_key    = need_tensor(g, "blk.%d.ple_key.weight",    i, &ok);
        l->ple4_value  = need_tensor(g, "blk.%d.ple_value.weight",  i, &ok);
        l->ple4_conv1d = need_tensor(g, "blk.%d.ple_conv1d.weight", i, &ok);
        gguf_tensor *nk = need_tensor(g, "blk.%d.ple_norm_key.weight",   i, &ok);
        gguf_tensor *nq = need_tensor(g, "blk.%d.ple_norm_query.weight", i, &ok);
        gguf_tensor *nc = need_tensor(g, "blk.%d.ple_norm_conv.weight",  i, &ok);
        if (!ok) return false;
        // key reads the gathered embedding (ple4_n_heads * head_dim) into
        // every stream; value reads it into one n_embd
        int ed = m->ple4_n_heads * m->ple4_head_dim;
        if (!check_shape(l->ple4_key, ed, hcd, "ple_key", i) ||
            !check_shape(l->ple4_value, ed, m->n_embd, "ple_value", i) ||
            !check_shape(l->ple4_conv1d, m->ple4_conv_kernel, hcd, "ple_conv1d", i))
            return false;
        l->ple4_norm_key   = tensor_to_f32(nk, hcd, &ok);
        l->ple4_norm_query = tensor_to_f32(nq, hcd, &ok);
        l->ple4_norm_conv  = tensor_to_f32(nc, hcd, &ok);
        // the conv kernel is tiny ([K, hcd]); dequantize it once here rather
        // than per forward into activation scratch
        l->ple4_conv_w     = tensor_to_f32(l->ple4_conv1d, (int64_t)m->ple4_conv_kernel * hcd, &ok);
        if (!ok) return false;
    }
    return true;
}

// ---------------------------------------------------------------- rope setup

// YaRN correction dimension (llama.cpp rope_yarn_corr_dim)
static float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * logf(n_ctx_orig / (n_rot * 2 * (float)M_PI)) / (2 * logf(base));
}

// `attention.sliding_window_pattern` is published two ways. Dense gemma3/4
// give an integer PERIOD (every period-th layer is full attention); the
// Gemma-4 E-series instead gives a BOOLEAN ARRAY, one entry per layer. Read
// as a u32 an array key yields the default, which would silently mis-mark
// every layer, so both forms are handled here and the array wins when present.
// Returns true when an array form was consumed into out[].
static bool swa_pattern_array(gguf_file *g, const char *key, bool *out, int n) {
    gguf_kv *kv = gguf_get(g, key);
    if (!kv || kv->type != GGUF_T_ARR || kv->arr_type != GGUF_T_BOOL) return false;
    if ((int64_t)kv->arr_n != n || !kv->arr_raw) return false;
    const uint8_t *raw = kv->arr_raw;
    for (int i = 0; i < n; i++) out[i] = raw[i] != 0;
    return true;
}

// A frequency table over a publisher's per-dimension factors: dst = num / den,
// each quotient ONE scalar division, so it is the correctly rounded one for
// every caller. Left to the loop it stood in, it was not: under -ffast-math
// gcc vectorizes a float division as a reciprocal estimate with a Newton
// step, which can land an ulp off, and whether a loop is vectorized depends
// on its shape. The loop that built a two-set load's short table and the loop
// that builds a one-set load's were different loops, so on some x86 hosts the
// same file's short table differed by an ulp between a load past its original
// context and a load at it, and the logits with it (R6.78). The volatile
// keeps the division out of a vector; noinline keeps one copy. This holds
// under the flags the Makefile builds with; a build that asks for reciprocal
// estimates on scalars too (-mrecip) gets them here as everywhere, and the
// LongRoPE gate, which checks every quotient of this function exactly, fails
// on it. Not static so that gate can call it.
__attribute__((noinline))
void model_rope_div_factors(float *dst, const float *num, const float *den, int n) {
    for (int j = 0; j < n; j++) {
        volatile float q = num[j] / den[j];
        dst[j] = q;
    }
}

static bool rope_setup(model_t *m, gguf_file *g, const char *arch,
                       float base_ovr, float scale_ovr, float yarn_ovr) {
    char key[128];
    if (base_ovr > 0) m->rope_base = base_ovr;
    m->rope_mscale = 1.0f;

    int half = m->rope_dim / 2;
    m->rope_inv_freq = malloc(sizeof(float) * half);
    if (!m->rope_inv_freq) return false;
    model_rope_inv_freq_fill(m->rope_inv_freq, half, m->rope_base, m->rope_dim);
    // R22.11: a Qwen4 text export's table is the publisher's own constants,
    // 1 / float32(base ** float32(2j / dim)) as its code computes them (two
    // roundings; 15 of Qwen4-35B-A3B's 32 entries are one ulp from the
    // once-rounded table above). The weights were trained against these
    // values. Every other family, the qwen4exp preview included, keeps its
    // table: a released surface.
    if (m->qwen4_text_export)
        model_rope_inv_freq_fill_pub(m->rope_inv_freq, half, m->rope_base, m->rope_dim);

    // per-dimension frequency factors (llama 3.x long-context models)
    gguf_tensor *ff = gguf_find_tensor(g, "rope_freqs.weight");
    if (ff && ff->type == T_F32 && (int)ff->ne[0] >= half) {
        model_rope_div_factors(m->rope_inv_freq, m->rope_inv_freq, ff->data, half);
        fprintf(stderr, "rope: using model frequency factors (rope_freqs.weight)\n");
    }

    // phi3 LongRoPE ships two factor sets and which applies depends on the
    // context in use, not on the model: short factors are not identity, so
    // ignoring them mis-rotates even well inside the original window
    // Which of the two applies to a sequence is the publisher's rule: the
    // long set once the sequence is longer than the original context, the
    // short set until then. With a context that can hold such a sequence
    // both are built here, each through the same steps as a single table
    // (`lng` below), and the engine moves an instance between them
    // (model_rope_for_len, R4.40).
    float *lng = NULL;
    if (model_ad(m)->id == ARCH_PHI3) {
        int orig_ctx = (int)gguf_get_u32(g, AK("rope.scaling.original_context_length"),
                                         m->n_ctx_train);
        bool use_long = orig_ctx > 0 && m->n_ctx > orig_ctx;
        gguf_tensor *fs = gguf_find_tensor(g, "rope_factors_short.weight");
        gguf_tensor *fl = gguf_find_tensor(g, "rope_factors_long.weight");
        gguf_tensor *rf = use_long ? fl : fs;
        if (use_long && fs && fs->type == T_F32 && (int)fs->ne[0] >= half &&
            fl && fl->type == T_F32 && (int)fl->ne[0] >= half) {
            lng = m->rope_freq_long = malloc(sizeof(float) * half);
            if (!lng) return false;
            // each set through the call a single table takes
            model_rope_div_factors(lng, m->rope_inv_freq, fl->data, half);
            model_rope_div_factors(m->rope_inv_freq, m->rope_inv_freq, fs->data, half);
            m->rope_mscale = gguf_get_f32(g, AK("rope.scaling.attn_factor"), 1.0f);
            m->rope_long_from = orig_ctx;
            fprintf(stderr, "rope: phi3 LongRoPE, short factors for a sequence of up to %d tokens and "
                    "long factors for a longer one, mscale %.4f\n", orig_ctx, (double)m->rope_mscale);
        } else if (rf && rf->type == T_F32 && (int)rf->ne[0] >= half) {
            model_rope_div_factors(m->rope_inv_freq, m->rope_inv_freq, rf->data, half);
            m->rope_mscale = gguf_get_f32(g, AK("rope.scaling.attn_factor"), 1.0f);
            fprintf(stderr, "rope: phi3 LongRoPE %s factors, mscale %.4f\n",
                    use_long ? "long" : "short", (double)m->rope_mscale);
            // The publisher's code picks the set per sequence; here, as in llama.cpp, the context picks it.
            if (use_long)
                fprintf(stderr, "warning: -c %d is over this model's original context of %d, so its LongRoPE "
                        "long factors apply from the first token; the publisher's code applies them only to a "
                        "sequence longer than that, and a shorter prompt reads further from the publisher's "
                        "model than it does at -c %d\n", m->n_ctx, orig_ctx, orig_ctx);
        }
    }

    const char *sct = gguf_get_str(g, AK("rope.scaling.type"), "");
    float factor  = gguf_get_f32(g, AK("rope.scaling.factor"), 0.0f);
    int   orig    = (int)gguf_get_u32(g, AK("rope.scaling.original_context_length"),
                                      m->n_ctx_train);
    if (orig <= 0) orig = m->n_ctx_train;

    enum { RS_NONE, RS_LINEAR, RS_YARN } mode = RS_NONE;
    bool yarn_meta = false;   // the factor in use is the file's own
    if (yarn_ovr > 0 && strcmp(sct, "yarn") != 0) {
        fprintf(stderr, "error: --yarn-factor requires model YaRN metadata "
                        "(%s.rope.scaling.type=yarn)\n", arch);
        return false;
    }
    if (yarn_ovr > 0) {
        mode = RS_YARN; factor = yarn_ovr;
        fprintf(stderr, "rope: forced YaRN scaling x%.2f\n", factor);
    } else if (scale_ovr > 0) {
        mode = RS_LINEAR; factor = scale_ovr;
        fprintf(stderr, "rope: forced linear scaling x%.2f\n", factor);
    } else if (strcmp(sct, "linear") == 0 && factor > 1.0f) {
        mode = RS_LINEAR;
        fprintf(stderr, "rope: linear scaling x%.2f (model metadata)\n", factor);
    } else if (strcmp(sct, "yarn") == 0 && factor > 1.0f) {
        mode = RS_YARN;
        yarn_meta = true;
        fprintf(stderr, "rope: YaRN scaling x%.2f (model metadata)\n", factor);
    } else if (m->n_ctx > m->n_ctx_train) {
        // automatic context extension for models trained on short contexts
        mode = RS_YARN;
        factor = (float)m->n_ctx / m->n_ctx_train;
        orig = m->n_ctx_train;
        fprintf(stderr,
                "rope: requested ctx %d > training ctx %d — applying YaRN x%.2f\n",
                m->n_ctx, m->n_ctx_train, factor);
    }

    if (m->swa_window > 0) {
        // sliding-window layers rope at their own (short-context) base with
        // no scaling — gemma locals use 10k while globals run 1M + scaling;
        // gemma4 locals also rotate fewer dims (rope_dim_local)
        // gemma locals rope at 10k while globals run 1M; gpt-oss instead
        // inherits the GLOBAL base for its sliding layers (llama.cpp seeds
        // rope_freq_base_train_swa = rope_freq_base_train), so the 10k
        // default must not apply there.
        // One read at a time: AK spells into the one `key` buffer, so two
        // reads in one argument list left the key to the compiler's order of
        // evaluation (clang read rope.freq_base_swa for both).
        // olmo2 too: its sliding layers are the publisher's rope_type "default" at the global theta
        float swa_base = gguf_get_f32(g, AK("rope.freq_base_swa"),
                                      m->gptoss || m->swa_base_global ? m->rope_base : 10000.0f);
        float local_base = gguf_get_f32(g, AK("rope.local.freq_base"), swa_base);
        int lhalf = m->rope_dim_local / 2;
        m->rope_inv_freq_local = malloc(sizeof(float) * lhalf);
        if (!m->rope_inv_freq_local) return false;
        model_rope_inv_freq_fill(m->rope_inv_freq_local, lhalf, local_base, m->rope_dim_local);
    }

    if (mode == RS_LINEAR) {
        for (int j = 0; j < half; j++) m->rope_inv_freq[j] /= factor;
        for (int j = 0; lng && j < half; j++) lng[j] /= factor;
    } else if (mode == RS_YARN) {
        // NTK-by-parts: interpolate long wavelengths, keep short ones intact.
        // The ramp's correction range is rounded outward by transformers'
        // default (truncate=True) and by llama.cpp, but NOT by gpt-oss: its
        // reference (gpt_oss/torch/model.py) uses the bounds as computed and
        // its config.json says `"truncate": false`. Rounding there moved every
        // frequency inside the ramp at every position (1.75x at dimension 17
        // of the real heads) -- invisible against llama.cpp, which rounds too.
        // The ramp's ends are the file's beta_fast / beta_slow when it
        // declares them (transformers' rope_parameters, which llama.cpp's
        // converter writes as rope.scaling.yarn_beta_fast/_slow), 32 and 1
        // otherwise. A hardcoded 32/1 put the ramp in the wrong place for a
        // file that declares others: K2-Horizon-0.9B carries 128 and 4.
        float beta_fast = gguf_get_f32(g, AK("rope.scaling.yarn_beta_fast"), 32.0f);
        float beta_slow = gguf_get_f32(g, AK("rope.scaling.yarn_beta_slow"), 1.0f);
        if (!(beta_fast > 0.0f) || !(beta_slow > 0.0f) || beta_slow > beta_fast) {
            fprintf(stderr, "error: YaRN betas fast %g / slow %g are not a ramp\n",
                    (double)beta_fast, (double)beta_slow);
            return false;
        }
        float lo = yarn_corr_dim(m->rope_dim, orig, beta_fast, m->rope_base);
        float hi = yarn_corr_dim(m->rope_dim, orig, beta_slow, m->rope_base);
        if (!m->gptoss) { lo = floorf(lo); hi = ceilf(hi); }
        if (lo < 0) lo = 0;
        if (hi > m->rope_dim - 1) hi = m->rope_dim - 1;
        for (int j = 0; j < half; j++) {
            float y = (j - lo) / (hi - lo > 0.001f ? hi - lo : 0.001f);
            float keep = 1.0f - fminf(1.0f, fmaxf(0.0f, y)); // 1 = extrapolate (keep)
            float s = keep + (1.0f - keep) / factor;
            m->rope_inv_freq[j] *= s;
            if (lng) lng[j] *= s;
        }
        // transformers' attention_factor when the file carries it (written
        // as rope.scaling.yarn_attn_factor), else its own default. The key
        // REPLACES the default there (modeling_rope_utils), unlike ggml's
        // attn_factor, which multiplies it; llama.cpp recomputes the default
        // and cancels its own multiplier (llama-context.cpp), so a file's
        // value and the default are the same number on every roster file
        // that carries the key (2026-10-30 header scan). The value belongs
        // to the file's own factor: a forced --yarn-factor or an automatic
        // extension takes the default for the factor in use.
        m->rope_mscale = yarn_meta
            ? gguf_get_f32(g, AK("rope.scaling.yarn_attn_factor"),
                           1.0f + 0.1f * logf(factor))
            : 1.0f + 0.1f * logf(factor);
        // A file that carries transformers' mscale_all_dim (written as
        // rope.scaling.yarn_log_multiplier, mistral3's converter) and no
        // attention factor of its own: transformers' attention_factor is
        // get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim),
        // which llama.cpp computes with mscale = 1 (llama-context.cpp). For
        // Ministral 3 (both 1) that is 1, not the default 1 + 0.1 ln(factor).
        float log_mul = gguf_get_f32(g, AK("rope.scaling.yarn_log_multiplier"), 0.0f);
        if (yarn_meta && log_mul != 0.0f &&
            !gguf_get(g, AK("rope.scaling.yarn_attn_factor"))) {
            float lf = logf(factor);
            m->rope_mscale = (0.1f * lf + 1.0f) / (0.1f * log_mul * lf + 1.0f);
        }
        // deepseek2's converter writes yarn_log_multiplier as 0.1 x
        // mscale_all_dim (0.0707 on V2-Lite), not mistral3's mscale_all_dim.
        // The publisher multiplies the softmax scale by yarn_get_mscale(factor,
        // mscale_all_dim)^2 = (1 + log_mul ln factor)^2 (1.5896 at factor 40)
        // and the cos/sin by mscale / mscale_all_dim, which is 1 on every file
        // the GGUF can describe: it stores no separate mscale.
        if (m->deepseek2) {
            float mla_ms = 1.0f + log_mul * logf(factor);
            m->rope_mscale = 1.0f;
            m->attn_scale  = model_scale_mla(mla_ms, m->mla_qk);
        }
    }
    // The local table above was built from the raw base, BEFORE the block that
    // scales the global frequencies. For an arch whose sliding layers share
    // the global rope regime that is wrong twice over — unscaled frequencies
    // and, via model_rope_mscale, a dropped YaRN magnitude factor. Copy the
    // scaled table across so the two regimes are genuinely identical.
    if (m->swa_window > 0 && m->swa_rope_global && m->rope_inv_freq_local) {
        if (m->rope_dim_local != m->rope_dim) {
            fprintf(stderr, "error: swa_rope_global needs matching rope dims "
                    "(local %d, global %d)\n", m->rope_dim_local, m->rope_dim);
            return false;
        }
        memcpy(m->rope_inv_freq_local, m->rope_inv_freq,
               sizeof(float) * (size_t)(m->rope_dim / 2));
    }
    // the short set as finished above; an instance starts on it
    if (lng) {
        m->rope_freq_short = malloc(sizeof(float) * half);
        if (!m->rope_freq_short) return false;
        memcpy(m->rope_freq_short, m->rope_inv_freq, sizeof(float) * half);
        m->rope_long = false;
    }
    return true;
}

static void rope_put_set(model_t *m, bool lng) {
    size_t nb = sizeof(float) * (size_t)(m->rope_dim / 2);
    memcpy(m->rope_inv_freq, lng ? m->rope_freq_long : m->rope_freq_short, nb);
    // sliding layers that rope like the global ones read a copy of the table
    if (m->swa_window > 0 && m->swa_rope_global && m->rope_inv_freq_local)
        memcpy(m->rope_inv_freq_local, m->rope_inv_freq, nb);
    m->rope_long = lng;
    if (m->gpu) gpu_rope_changed(m);
}

bool model_rope_for_len(model_t *m, int seq_len) {
    bool lng = model_rope_wants_long(m, seq_len);
    if (m->rope_long_from <= 0 || lng == m->rope_long) return false;
    rope_put_set(m, lng);
    return true;
}

void model_rope_one_set(model_t *m, const char *who) {
    if (m->rope_long_from <= 0) return;
    fprintf(stderr, "warning: -c %d is over this model's original context of %d, and %s keeps one "
            "LongRoPE factor set for every sequence: the long factors apply from the first token; the "
            "publisher's code applies them only to a sequence longer than that, and a shorter prompt reads "
            "further from the publisher's model than it does at -c %d\n",
            m->n_ctx, m->rope_long_from, who, m->rope_long_from);
    rope_put_set(m, true);
    // one set from here on: no length asks for another (model_rope_wants_long
    // is false for all), and rope_long must agree or every comparison of the
    // two reads the instance as being on the wrong set
    m->rope_long_from = 0;
    m->rope_long = false;
}

// ---------------------------------------------------------------- load

// ------------------------------------------------- vram registry integration
//
// The registry needs three things this file already knows: which GPU, how much
// this instance intends to hold, and what it ended up holding.

// Deliberate test hook: the --wait-for-vram queue exists only where the device
// reports its free memory, which is CUDA, so nothing else could reach it. This
// stands in for that device and leaves the ledger and the wait real. Same role
// as RUNNER_TEST_GPU_OFF. A seam that stands in for a measurement says so at
// every load that consults it (model_vram_claim; `say`), and only lowers what
// a device measures: where gpu_mem_info reports free memory (CUDA) the lower
// of the two is used, and where nothing does (Metal, the CPU) the seam stands
// in for that device, which is what it is for (fable, 2026-11-14).
static bool test_vram_free(uint64_t *free_bytes, bool say) {
    const char *v = getenv("RUNNER_TEST_VRAM_FREE_MB");
    if (!v) return false;
    uint64_t seam = strtoull(v, NULL, 10) << 20;
    size_t f = 0, t = 0;
    bool measured = gpu_mem_info(&f, &t);
    *free_bytes = measured && (uint64_t)f < seam ? (uint64_t)f : seam;
    if (!say) return true;
    if (!measured)
        fprintf(stderr, "test seam: RUNNER_TEST_VRAM_FREE_MB=%s stands in for a device that "
                "reports its free memory (this host has none)\n", v);
    else if ((uint64_t)f < seam)
        fprintf(stderr, "test seam: RUNNER_TEST_VRAM_FREE_MB=%s is above the measured free VRAM "
                "(%llu MB), so the measured value is kept: a seam only lowers a limit\n", v,
                (unsigned long long)(f >> 20));
    else
        fprintf(stderr, "test seam: RUNNER_TEST_VRAM_FREE_MB=%s in place of the measured free "
                "VRAM (%llu MB)\n", v, (unsigned long long)(f >> 20));
    return true;
}

static uint64_t vram_free_now(void *ud) {
    (void)ud;
    uint64_t test_free = 0;
    if (test_vram_free(&test_free, false)) return test_free;
    size_t f = 0, t = 0;
    return gpu_mem_info(&f, &t) ? (uint64_t)f : 0;
}

// Expert-granular prefetch.
//
// On a model larger than RAM the engine's cost is not bandwidth and not
// arithmetic — it is the NUMBER of I/O operations. Reaching an expert through
// the mmap costs ~200 synchronous 16 KB faults; measured on gemma-4-26B on an
// 8 GB M1 that is ~17,000 faults per token at ~45-60 us each, which is the
// whole token budget (thread scaling 1.32x for 4x threads, and warming the
// page cache halved the faults without moving throughput at all).
//
// The router has just named the 8 experts this layer will read. Handing those
// byte ranges to the OS as whole blocks turns ~200 faults per expert into one
// readahead. A standalone probe replaying real routing traces against the real
// GGUF measured the difference as 0.70 s/token of fault stall against
// 0.20-0.25 s/token of expert-granular reads.
//
// This is deliberately NOT a cache: no residency set, no eviction, no hit-rate
// policy. The same probe showed caching contributes little and does not
// generalize across workloads (13.7% cross-workload hit rate at top-8), while
// granularity alone captures most of the win. It also keeps the feature
// architecture-agnostic: the ONLY thing it takes from the model is the list of
// expert ids a router just produced, which every MoE arch has. The rejected
// expert-cache tier hooked one specific FFN path and therefore never engaged on
// gemma-4 at all (docs/performance.md); this hook is fed by
// whichever router ran.
//
// Advisory throughout: it cannot change a single output bit, only how long the
// read that follows takes.
static bool moe_prefetch_enabled(const model_t *m) {
    if (!m->moe_prefetch) return false;
    if (m->gpu && m->gpu_layers >= m->n_layer) return false;  // weights on device
    return true;
}

void model_moe_prefetch(const model_t *m, const layer_t *ly,
                        const int *sel, int used) {
    if (!moe_prefetch_enabled(m) || !ly->is_moe) return;
    int ne = ly->n_expert;
    for (int i = 0; i < used; i++) {
        int e = sel[i];
        if (e < 0 || e >= ne) continue;
        if (ly->moe_split) {           // legacy: one tensor per expert
            if (ly->moe_g[e]) plat_willneed(ly->moe_g[e]->data, ly->moe_g[e]->nbytes);
            if (ly->moe_u[e]) plat_willneed(ly->moe_u[e]->data, ly->moe_u[e]->nbytes);
            if (ly->moe_d[e]) plat_willneed(ly->moe_d[e]->data, ly->moe_d[e]->nbytes);
            continue;
        }
        // fused 3D {.., .., n_expert}: expert e is one contiguous stride in
        gguf_tensor *fused[3] = { ly->ffn_gate_up_exps ? ly->ffn_gate_up_exps
                                                       : ly->ffn_gate_exps,
                                  ly->ffn_gate_up_exps ? NULL : ly->ffn_up_exps,
                                  ly->ffn_down_exps };
        for (int t = 0; t < 3; t++) {
            gguf_tensor *w = fused[t];
            if (!w || ne <= 0) continue;
            size_t stride = (size_t)(w->nbytes / (uint64_t)ne);
            plat_willneed((const uint8_t *)w->data + stride * (size_t)e, stride);
        }
    }
}

// The routed expert banks alone — the only part of a layer that sparsity
// applies to. The router and any always-on shared expert are deliberately not
// counted here: every token touches those, so they belong to the hot set.
static uint64_t layer_routed_expert_bytes(const layer_t *ly, int n_expert) {
    uint64_t wb = 0;
    if (!ly->is_moe) return 0;
    if (ly->ffn_gate_up_exps) wb += ly->ffn_gate_up_exps->nbytes;  // gemma-4 fused
    if (ly->moe_split) {
        for (int e = 0; e < n_expert; e++)
            wb += ly->moe_g[e]->nbytes + ly->moe_u[e]->nbytes + ly->moe_d[e]->nbytes;
    } else {
        if (ly->ffn_gate_exps) wb += ly->ffn_gate_exps->nbytes;
        if (ly->ffn_up_exps)   wb += ly->ffn_up_exps->nbytes;
        if (ly->ffn_down_exps) wb += ly->ffn_down_exps->nbytes;
    }
    return wb;
}

// The trunk's routed expert banks, in either layout (R6.68.53): what a sparse
// MoE's hot set discounts. One function over a bound model or the fit's
// dry-bound plan, so the load's hot set and --info fit's cannot differ (the
// fit matched `_exps.weight` by name, which the legacy split layout of one
// tensor per expert never matched: it priced such a file as dense).
static uint64_t model_routed_expert_bytes(const model_t *m) {
    uint64_t routed = 0;
    for (int l = 0; m->layers && l < m->n_layer; l++)
        routed += layer_routed_expert_bytes(&m->layers[l], m->n_expert);
    return routed;
}

// Byte cost of one MoE layer's expert half: router, routed expert tensors in
// either layout, and gemma-4's coupled dense shared branch.
uint64_t model_layer_expert_bytes(const layer_t *ly, int n_expert) {
    if (!ly->is_moe) return 0;
    uint64_t wb = layer_routed_expert_bytes(ly, n_expert);
    if (ly->ffn_gate_inp) wb += ly->ffn_gate_inp->nbytes;
    if (ly->moe_gemma) {   // dense GELU shared expert, evaluated with the layer
        if (ly->w_gate) wb += ly->w_gate->nbytes;
        if (ly->w_up)   wb += ly->w_up->nbytes;
        if (ly->w_down) wb += ly->w_down->nbytes;
    }
    return wb;
}

// ------------------------------------------------- pre-download fit check
//
// "Will this model run on this machine?" answered from a GGUF HEADER, before
// the weights exist locally. The header holds every tensor's descriptor, so
// the fit runs the loader's own plan over it (fit_plan: the metadata binders,
// then the tensor binders dry, R6.68.29/R6.68.45) and charges what that plan
// lays out: the KV per layer, the routed expert banks (the load's hot-set
// rule, R6.68.53), the device's per-layer tables.
//
// Deliberately NOT in this file's job: fetching anything. The runner does not
// speak HTTP, and a fit check is not a reason to teach it. `--fit` reads a
// local path; the README documents the one-line ranged read that produces a
// header-only file from a URL.

// A metadata string, made safe to PRINT. Values like general.architecture are
// attacker-chosen bytes of unbounded length, and the first thing a hostile file
// reaches is a message that echoes one back -- a refusal, or --fit, which runs
// before any admission gate at all. An escape sequence there retitles the
// terminal, clears the screen and forges output that reads as the runner's own.
// Comparisons stay on the raw string; only messages use the copy.
static char *meta_printable(char *dst, size_t cap, const char *src) {
    size_t n = 0;
    for (; src && *src && n + 1 < cap; src++)
        dst[n++] = (*src >= 0x20 && *src < 0x7F) ? *src : '?';
    dst[n] = 0;
    return dst;
}

// How much of the allocated KV a run can ever READ back.
//
// Every layer is given n_ctx rows (see the kv_off loop), but a sliding layer
// clamps its attention start to p - swa_window + 1, so rows older than the
// window are written once and never read again. On a model whose sliding
// layers are both more numerous and wider in KV than its full ones, that is
// most of the cache: measured on gemma-4-31B, 91% of the KV budget serving a
// 1024-token window, and 29.53 GB wanted at ctx 32k against 3.52 GB reachable.
//
// This is a CEILING, not a correctness bug: every answer is right, the run
// just cannot reach a context the hardware could otherwise hold. Reporting it
// is deliberately separate from opting into the ring layout; the prefix cache
// and partial rewind still assume flat absolute rows (see model_kv_byte_off).
size_t model_kv_reachable_bytes(const model_t *m) {
    size_t total = 0;
    for (int l = 0; l < m->n_layer; l++) {
        if (model_kv_owner(m, l) != l) continue;   // shared-KV owns no rows
        int rows = m->n_ctx;
        if (m->l_is_swa && m->l_is_swa[l] && m->swa_window > 0 &&
            m->swa_window < rows)
            rows = m->swa_window;
        total += (size_t)rows * model_kv_row_bytes_sum(m, l);
    }
    return total;
}

int model_kv_swa_layers(const model_t *m) {
    int n = 0;
    if (!m->l_is_swa || m->swa_window <= 0) return 0;
    for (int l = 0; l < m->n_layer; l++)
        if (m->l_is_swa[l] && model_kv_owner(m, l) == l) n++;
    return n;
}

int model_kv_ring_rows(int window, int batch, int n_ctx) {
    if (window <= 0 || batch <= 0 || n_ctx <= 0 || window >= n_ctx)
        return n_ctx;
    // Compare before adding: all three inputs are public int-range geometry,
    // so `window + batch` itself is not safe at the upper boundary.
    if (batch >= n_ctx - window) return n_ctx;
    return window + batch;
}

int model_kv_ring_resolve(int mode, const char **src) {
    const char *e = getenv("RUNNER_KV_RING");
    if (e && *e) {
        if (src) *src = "RUNNER_KV_RING";
        return !strcmp(e, "auto") ? KV_RING_AUTO
             : !strcmp(e, "0") || !strcmp(e, "off") ? KV_RING_OFF : KV_RING_ON;
    }
    if (src) *src = "--kv-ring";
    return mode;
}

// The KV width a load gives each layer, from the header alone, by the
// loader's own rules: a layer's KV heads come from head_count_kv, scalar or
// per layer (bind_hparams; 0 for a block whose attention --remove-sublayer
// took out, whose head_count entry is 0 too); gemma-4 picks the sliding
// layers' head width (key_length_swa) on the raw pattern bit
// (bind_meta_gemma4), and its E-series layers past n_layer -
// shared_kv_layers read an earlier layer's cache and own none. The fit used
// to charge every layer the scalar heads times the scalar width, which put
// gemma-4-31B's cache at about four times what a load allocates and refused
// a removed file outright (no scalar head_count left to read).
// tests/test_fit_check.py holds the sum to the loader's allocation.
// R3.45: kv_dim covers every block the header declares; `trunk` is the
// loader's n_layer (block_count less nextn_predict_layers), and a block
// past it owns rows only when --mtp binds it.
// R3.48: v_shared, deepseek2's absorbed MLA: V reads the K row (in a format
// K and V share), so a layer's row is K alone.
// R6.68.40: kv_formats, the KV formats the trunk's heads take (model_kv_formats,
// the loader's own rule).
// R6.68.53: routed, n_expert and n_expert_used, the plan's routed expert banks
// and expert counts (model_routed_expert_bytes, the load's hot-set rule).
// R6.68.112: head_why, an odd attention head width's CPU reason on a CUDA
// build, or "" (model_gpu_odd_head_why, the load's own rule).
typedef struct { uint64_t *kv_dim; uint64_t n_head, head_dim_max, kv_dim_max; int trunk; bool v_shared;
                 unsigned kv_formats; uint64_t routed; int n_expert, n_expert_used;
                 int ctx_cap, n_ctx_train, qsa_budget, qsa_ratio; bool qsa;
                 bool moe_host_default, inference_gated, geometry_unchecked, device_admits; char head_why[200]; } fit_geom;

static bool qwen4_dev_switch_on(void) {
    const char *allow = getenv("RUNNER_ALLOW_UNVERIFIED_QWEN4");
    return allow && strcmp(allow, "1") == 0;
}

// R3.44: the qwen35 family's Gated DeltaNet layers own no KV rows
// (bind_meta_qwen35) unless RUNNER_KV_RECURRENT_ROWS=1 keeps the layout that
// gave them the attention shape. One rule for the loader and the fit.
// RUNNER_KV_RECURRENT_ROWS=1: the 1.15.0 recurrent layout, KV rows of the
// attention shape on a qwen35-family DeltaNet layer (R3.44) and a fold slot
// for every layer of any hybrid (R3.47), to read a state saved under it
static bool recurrent_layout_1150(void) {
    const char *rows = getenv("RUNNER_KV_RECURRENT_ROWS");
    return rows && *rows && strcmp(rows, "0") != 0;
}

static bool qwen35_kv_rows_typed(const arch_desc *ad) {
    if (recurrent_layout_1150()) return false;
    return ad->kv_rows_typed;
}

static bool model_plan(model_t *m, gguf_file *g, const model_params *p);
static bool bind_tensors(model_t *m, gguf_file *g, const model_params *p);
static int model_ctx_default(int n_ctx_train);
static bool model_ctx_admit(int cap, const char *arch, int asked, int *n_ctx,
                            char *why, size_t why_n, int qsa_cpu);
static bool qsa_device_route_possible(int gpu_mode, bool admits);
static bool qsa_device_route_for(const model_t *m, int gpu_mode);
static bool model_device_admits(const model_t *m);
static void model_free_weights(model_t *m);

// The loader's plan of the header for --info fit: its metadata binders
// (model_plan), then its tensor binders dry (t_bind_dry, R6.68.45): every
// tensor a load of the trunk would find, type and shape-check, none read.
// Quiet (plan_only), with the first refusal in pm->plan_why. On false it is
// already released and zeroed but for plan_why, so releasing it again is
// harmless.
static bool fit_plan(gguf_file *g, model_t *pm) {
    memset(pm, 0, sizeof *pm);
    pm->plan_only = true;
    model_params pp;
    memset(&pp, 0, sizeof pp);
    if (model_plan(pm, g, &pp)) {
        t_bind_dry = pm;
        bool bound = bind_tensors(pm, g, &pp);
        t_bind_dry = NULL;
        if (bound) return true;
    }
    char why[sizeof pm->plan_why];
    memcpy(why, pm->plan_why, sizeof why);
    model_free_weights(pm);
    memset(pm, 0, sizeof *pm);
    memcpy(pm->plan_why, why, sizeof why);
    return false;
}

// Whether block i carries recurrent state, as its binder types it from the
// metadata: a qwen35-family layer off the full-attention interval, a
// granitehybrid or lfm2 layer with no KV heads, a nemotron_h block with
// neither KV heads nor an FFN. bind_layer, nemotron_bind_layer and --info fit
// ask this one rule (R6.68.29).
static bool layer_is_recurrent(const model_t *m, gguf_file *g, int i) {
    if (i >= m->n_layer) return false;
    if (m->qwen35) return (i + 1) % m->full_attn_interval != 0;
    if (m->granite_hybrid || m->lfm2) return m->l_head_kv && m->l_head_kv[i] == 0;
    if (m->nemotron_h) {
        char ffkey[64];
        meta_key(ffkey, sizeof ffkey, gguf_get_str(g, "general.architecture", "nemotron_h"),
                 "feed_forward_length");
        return m->l_head_kv && m->l_head_kv[i] == 0 &&
               gguf_get_u32_idx(g, ffkey, (uint64_t)i, 0) == 0;
    }
    return false;
}

// The geometry --info fit charges, from the loader's own plan of the file
// (model_plan, R6.68.29): the trunk and each block's KV width as the binders
// lay them out, the widest head, the head count, MLA's shared V row and the
// KV formats the heads take. A header the loader would refuse plans nothing:
// false, with the loader's reason in `why`. `mtp` charges the declared
// NextN/MTP blocks past the trunk the attention shape a bound block has.
static bool fit_geometry(gguf_file *g, int n_layer, bool mtp, fit_geom *o,
                         char *why, size_t why_n) {
    memset(o, 0, sizeof *o);
    if (why && why_n) why[0] = 0;
    model_t pm;
    if (!fit_plan(g, &pm) || n_layer <= 0) {
        if (why && why_n)
            snprintf(why, why_n, "%s", pm.plan_why[0] ? pm.plan_why
                                       : "its header does not describe a model the loader can plan");
        if (n_layer <= 0) model_free_weights(&pm);
        return false;
    }
    o->kv_dim = calloc((size_t)n_layer, sizeof(uint64_t));
    if (!o->kv_dim) { model_free_weights(&pm); return false; }
    o->trunk = pm.n_layer;
    o->n_head = (uint64_t)pm.n_head;
    for (int l = 0; l < n_layer; l++) {
        // a trunk layer owns rows unless it reads another's (gemma4 shared
        // KV) or its binder typed it without (a DeltaNet layer, R3.44); a
        // block past the trunk owns the attention shape when --mtp binds it
        uint64_t kv = l < o->trunk ? (model_kv_owner(&pm, l) == l ? (uint64_t)model_kv_dim(&pm, l) : 0)
                    : mtp ? (uint64_t)model_kv_dim(&pm, l) : 0;
        uint64_t hd = (uint64_t)model_head_dim(&pm, l);
        if (hd > o->head_dim_max) o->head_dim_max = hd;
        o->kv_dim[l] = kv;
        if (kv > o->kv_dim_max) o->kv_dim_max = kv;
    }
    o->kv_formats = model_kv_formats(pm.l_head_dim, pm.n_layer, pm.head_dim);
    o->v_shared = pm.mla_absorb;
    o->routed = model_routed_expert_bytes(&pm);
    o->n_expert = pm.n_expert;
    o->n_expert_used = pm.n_expert_used;
    o->ctx_cap = pm.ctx_cap;
    o->qsa = pm.qsa;
    o->qsa_budget = pm.qsa_budget;
    o->qsa_ratio = pm.qsa_ratio;
    o->n_ctx_train = pm.n_ctx_train;
    o->moe_host_default = model_moe_router_host_default(&pm);
    o->inference_gated = pm.qwen4_text_export;
    o->geometry_unchecked = pm.qwen4_text_export && !qwen4_checked_geometry(&pm);
    // the backend's admission, asked of the plan as the load asks it of the bound model (R22.11 PR 3a)
    o->device_admits = (pm.qsa || pm.qwen4_text_export) && model_device_admits(&pm);   // read only for these
    o->head_why[0] = 0;
    model_gpu_odd_head_why(&pm, o->head_why, sizeof o->head_why);
    model_free_weights(&pm);
    return true;
}

// Bytes of one token's K and V row for one layer of width d, per KV format
// (0 = f16, 1 = q8, 2 = k8v4, 3 = fp4), as model_k/v_bytes_of lay them out.
static uint64_t fit_kv_row(uint64_t d, int kind, bool v_shared) {
    // absorbed MLA (model_kv_v_shared): V is the K row whenever K and V share
    // a format, so only k8v4 (q8 K, fp4 V) keeps a V row of its own
    if (v_shared && kind != 2) {
        switch (kind) {
        case 0:  return d * 2;
        case 1:  return (d / 32) * 34;
        default: return (d / 16) * 9;
        }
    }
    switch (kind) {
    case 0:  return 2 * d * 2;
    case 1:  return 2 * (d / 32) * 34;
    case 2:  return (d / 32) * 34 + (d / 16) * 9;
    default: return 2 * (d / 16) * 9;
    }
}

bool model_fit_report(gguf_file *g, int n_ctx_want, bool mtp, int gpu_mode, model_fit *out) {
    memset(out, 0, sizeof(*out));
    char key[128];
    const char *arch = gguf_get_str(g, "general.architecture", "");
    if (!arch || !*arch) return false;

    meta_printable(out->arch, sizeof(out->arch), arch);
    out->n_layer   = (int)gguf_get_u32(g, AK("block_count"), 0);
    out->swa           = gguf_get_u32(g, AK("attention.sliding_window"), 0) > 0;
    out->n_expert      = (int)gguf_get_u32(g, AK("expert_count"), 0);
    out->n_expert_used = (int)gguf_get_u32(g, AK("expert_used_count"), 0);

    fit_geom geo;
    if (!fit_geometry(g, out->n_layer, mtp, &geo, out->refused, sizeof out->refused))
        return false;
    int blocks = out->n_layer;
    out->n_layer = geo.trunk;
    out->n_mtp = blocks - geo.trunk;
    out->mtp = mtp && out->n_mtp > 0;

    // Context: what the caller asked for, else the loader's own default, both
    // held to the file's admitted cap as a load holds them (R6.68.55). The
    // trained context is the plan's (2048 when the header has none, as a load
    // reads it; the header's 0 put the fit's default at 4096)
    out->train_ctx = geo.n_ctx_train;
    out->ctx_cap = geo.ctx_cap;
    out->moe_host_default = geo.moe_host_default;
    // the load's own rule (qwen4_execution_allowed): an unchecked geometry on any
    // route, a checked one where a device route is possible
    out->inference_gated = geo.inference_gated &&
                           (geo.geometry_unchecked || qsa_device_route_possible(gpu_mode, geo.device_admits));
    out->inference_gated_geometry = geo.inference_gated && geo.geometry_unchecked;
    snprintf(out->head_why, sizeof out->head_why, "%s", geo.head_why);
    // the device's router caps, as the load applies them (R6.68.67)
    {
        int me = 0, mu = 0;
        if (geo.n_expert > 0 && gpu_moe_route_caps(&me, &mu))
            model_moe_route_why(geo.n_expert, geo.n_expert_used, me, mu,
                                out->route_why, sizeof out->route_why);
    }
    out->n_ctx = n_ctx_want > 0 ? n_ctx_want : model_ctx_default(geo.n_ctx_train);
    // the load's own rule (runtime_context): QSA holds the context to top_k
    // on a device route while unchecked; RUNNER_ALLOW_UNVERIFIED_QWEN4=1 lifts
    // the hold on a backend with a QSA path for developer/G3 runs
    bool fit_dev = geo.qsa && qsa_device_route_possible(gpu_mode, geo.device_admits) &&
                   !(gpu_qsa_ok() && qwen4_dev_switch_on());
    int fit_cap = fit_dev ? geo.qsa_budget : geo.ctx_cap;
    int fit_qsa = !geo.qsa ? 0 : fit_dev ? -1 : 1;
    if (!model_ctx_admit(fit_cap, out->arch, n_ctx_want, &out->n_ctx,
                         out->refused, sizeof out->refused, fit_qsa)) {
        free(geo.kv_dim);
        return false;
    }

    out->weights = gguf_mapped_size(g);

    // E-series gathers one row per token from this table on the host, even
    // under full GPU offload. The rest (including the tied output head and
    // PLE model projection) must stay resident. Require the declared shape:
    // --info fit runs before model admission and a name alone is not enough.
    uint32_t ple_width = gguf_get_u32(g, AK("embedding_length_per_layer_input"), 0);
    gguf_tensor *ple = gguf_find_tensor(g, "per_layer_token_embd.weight");
    if (arch_find(arch)->id == ARCH_GEMMA4 && ple_width > 0 && ple_width <= MDL_DIM_MAX &&
        ple && ple->n_dims == 2 &&
        ple->ne[0] == (uint64_t)out->n_layer * ple_width &&
        ple->nbytes <= out->weights)
        out->gathered = ple->nbytes;
    uint64_t resident = out->weights - out->gathered;

    // the load's hot-set rule over the plan's bound layers (R6.68.53)
    uint64_t routed = geo.routed;
    if (geo.n_expert > 0 && geo.n_expert_used > 0 &&
        geo.n_expert_used < geo.n_expert && routed && routed <= resident) {
        out->hot = resident - routed +
                   routed * (uint64_t)geo.n_expert_used / (uint64_t)geo.n_expert;
        out->sparse = true;
    } else {
        out->hot = resident;
    }

    // Same shape as model_kv_row_bytes: K and V, per layer, per token, each
    // layer at its own width (fit_geometry). A quantized KV format is legal
    // only where the load takes it, when every head is a whole number of its
    // blocks (model_kv_formats, R6.68.40: it used to be every row, and the fit
    // offered q8 to a file whose load kept f16), or the per-token figure is 0
    // and the line says why.
    for (int l = 0; l < blocks; l++) {   // an unbound block's width is 0
        uint64_t d = geo.kv_dim[l];
        out->kv_f16_per_tok  += fit_kv_row(d, 0, geo.v_shared);
        out->kv_q8_per_tok   += fit_kv_row(d, 1, geo.v_shared);
        out->kv_k8v4_per_tok += fit_kv_row(d, 2, geo.v_shared);
        out->kv_fp4_per_tok  += fit_kv_row(d, 3, geo.v_shared);
    }
    free(geo.kv_dim);
    if (!(geo.kv_formats & MODEL_KV_FMT_Q8)) out->kv_q8_per_tok = 0;
    if (!(geo.kv_formats & MODEL_KV_FMT_K8V4)) out->kv_k8v4_per_tok = 0;
    if (!(geo.kv_formats & MODEL_KV_FMT_FP4)) out->kv_fp4_per_tok = 0;
    out->kv_f16 = out->kv_f16_per_tok * (uint64_t)out->n_ctx;
    out->kv_q8  = out->kv_q8_per_tok  * (uint64_t)out->n_ctx;
    out->kv_fp4 = out->kv_fp4_per_tok * (uint64_t)out->n_ctx;
    out->kv_k8v4 = out->kv_k8v4_per_tok * (uint64_t)out->n_ctx;

    out->available = plat_ram_available_bytes();
    out->n_seq = 1;
    return true;
}

// The families no GPU backend here serves, by architecture: the loader runs
// them on the CPU with this line, and --fit reports the CPU for them (R3.47;
// it used to predict a device split the load never made, lfm2 and lfm2moe).
const char *model_gpu_cpu_only_why(const char *arch, int norm_groups) {
    if (!arch) return NULL;
    const arch_desc *ad = arch_find(arch);
    if (ad->cpu_only) return ad->cpu_only;
#if !defined(RUNNER_GPU_CUDA)
    if (ad->cpu_only_noncuda) return ad->cpu_only_noncuda;
#endif
#if !defined(RUNNER_GPU_METAL)
    if (ad->cpu_only_nonmetal) return ad->cpu_only_nonmetal;
#endif
    if (norm_groups > 1)
        return "this model normalises in groups (k2-horizon) and the "
               "GPU backends implement full-width RMSNorm only";
    return NULL;
}

// R3.42: lfm2's Apple GPU path is its default only where the layer weights
// are mostly Q4_K by bytes, the shape measured to pass its line (1.3x over
// the CPU on prompt and decode; LFM2.5-350M and 1.2B Q4_K_M, lowest 1.586x).
// On Q8_0 the Metal decode gained only 1.17x to 1.23x: the CPU's Q8_0 dot
// runs near the memory bandwidth the GPU decode also runs at, while its
// K-quant dequant holds it far below. Every other type is unmeasured and
// stays on the CPU, as before. The tensors named blk.* are the layer weights;
// the tied head and the embedding are not counted.
const char *model_gpu_weights_why(const char *arch, const gguf_file *g, char *why, size_t cap) {
#if defined(RUNNER_GPU_METAL)
    if (!arch || !g || strcmp(arch, "lfm2")) return NULL;
    uint64_t bytes[64] = {0};
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const gguf_tensor *t = &g->tensors[i];
        if (t->n_dims < 2 || t->type >= 64 || strncmp(t->name, "blk.", 4)) continue;
        bytes[t->type] += t->nbytes;
    }
    int best = -1;
    for (int k = 0; k < 64; k++)
        if (bytes[k] && (best < 0 || bytes[k] > bytes[best])) best = k;
    if (best == T_Q4_K) return NULL;
    snprintf(why, cap, "lfm2 takes the Apple GPU only where its layer weights are mostly Q4_K, "
             "measured; this file's are %s", best >= 0 ? ggml_type_name(best) : "none");
    return why;
#else
    (void)arch; (void)g; (void)why; (void)cap;
    return NULL;
#endif
}

// R6.68.112: k_attn (the prefill fallback), k_attn_dec with k_attn_merge, and
// k_attn_dec_seq (the microbatch) walk a head as hd/2 pairs, so at an odd
// width the last element is never written and the merge reads a partial the
// decode kernel never wrote; every other CUDA attention kernel tests hd % 2
// and declines to exactly those three. No published model has an odd head
// width; the loader admits any, and the CPU (and Metal) are right at one. A
// layer with attention rows of its own (a DeltaNet or Mamba block has none,
// R3.44) is held to the rule.
const char *model_gpu_odd_head_why(const model_t *m, char *buf, size_t n) {
#if defined(RUNNER_GPU_CUDA)
    for (int l = 0; l < m->n_layer; l++) {
        int hd = model_head_dim(m, l);
        if (model_kv_dim(m, l) > 0 && (hd & 1)) {
            snprintf(buf, n, "blk.%d's attention heads are %d wide, an odd width "
                     "the CUDA attention kernels do not take (they walk a head "
                     "in pairs)", l, hd);
            return buf;
        }
    }
#else
    (void)m; (void)buf; (void)n;
#endif
    return NULL;
}

uint64_t model_gpu_recurrent_cost(int kind, uint64_t n_rec, uint64_t conv_kernel,
                                  uint64_t inner, uint64_t state, uint64_t groups,
                                  uint64_t v_heads, uint64_t q_dim) {
    uint64_t taps = conv_kernel > 0 ? conv_kernel - 1 : 0;
    if (kind == MODEL_GPU_REC_DELTANET) {
        // q35_mix (max(convdim, 2 q_dim)), cv, z, beta, alpha and gate; the
        // conv window and the delta state, then their rollback copies
        uint64_t convdim = 2 * state * groups + inner;
        uint64_t mixdim = convdim > 2 * q_dim ? convdim : 2 * q_dim;
        uint64_t scratch = MODEL_GPU_MVB * (mixdim + convdim + inner + 2 * v_heads + q_dim);
        uint64_t fold = n_rec * taps * convdim + n_rec * v_heads * state * state;
        return 4 * (scratch + 2 * fold);
    }
    if (kind == MODEL_GPU_REC_MAMBA2) {
        // mamba_proj, xBC and y; the conv window (and its previous copy) and
        // the double-buffered SSM state
        uint64_t cd = inner + 2 * groups * state;
        uint64_t dip = 2 * inner + 2 * groups * state + v_heads;
        uint64_t scratch = MODEL_GPU_MVB * (dip + cd + inner);
        uint64_t per = n_rec * taps * cd + n_rec * inner * state;
        return 4 * (scratch + 2 * per);
    }
    return 0;
}

gpu_act_cost model_gpu_act_cost(uint64_t n_embd, uint64_t xdim, uint64_t q_dim,
                                uint64_t kv_dim, uint64_t n_ff, uint64_t n_head,
                                uint64_t n_ctx, uint64_t n_vocab) {
    gpu_act_cost c;
    // per column: x, the three xdim-wide buffers, q, k, v and the FFN pair
    c.per_col = 4ull * (n_embd + 3 * xdim + q_dim + 2 * kv_dim + 2 * n_ff);
    // the score sub-tile (cuda.c ATT_COLS) and one logits row
    c.fixed = 4ull * (64ull * n_head * n_ctx + n_vocab);
    return c;
}

// R3.82.6: the buffers one CUDA instance allocates, in cuda.c's order (see
// model.h). Every size is the expression the allocator used before the table
// existed, so the ordered list (name and bytes) is unchanged by construction
// of the same arithmetic; the fixtures behind each condition are named in the
// change that made it.
static const char *const MGB_NAMES[MGB_COUNT] = {
    "kc", "vc", "kvg_tab", "kvg_dev", "kvg_pos",
    "ple", "ple_g", "x", "xb", "xb2",
    "mtp_h", "mtp_pending", "mtp_cat", "mtp_hid", "mtp_en", "mtp_hn", "mtp_rows",
    "snap_state", "snap_hist",
    "x_hc", "hc_xn", "hc_gate", "hc_lo", "hc_inject", "splitk",
    "q", "kt", "vt", "mla_buf", "hb", "hb2", "q8x_q", "q8x_d",
    "shexp_in", "shexp_g", "shexp_u", "shexp_o", "shexp_gate",
    "att", "vcol_pos", "vcol_kcp", "vcol_vcp", "attn_part", "logits", "xsc",
    "xh", "i8_xq", "i8_xd", "i8_xs", "pos_dev",
    "q35_mix", "q35_cv", "q35_z", "q35_beta", "q35_alpha", "q35_gate",
    "q35_hist", "q35_state", "q35_hist_prev", "q35_state_prev",
    "mamba_proj", "mamba_xBC", "mamba_y", "mamba_conv", "mamba_state", "mamba_conv_prev",
    "moe_logits", "moe_eout", "moe_sel", "moe_selw", "moe_hb", "moe_hb2",
    "moe_gath", "moe_dout", "moe_gidx", "moe_gw", "moe_hot_sel",
    "replay_tab", "replay_cnt", "moe_gpos", "moe_gsel", "moe_slots",
    "moe_lq", "moe_lsc", "moe_lflag", "moe_lsel0", "g_scr",
    "qsa_kraw", "qsa_kgrp", "qsa_q", "qsa_k", "qsa_sc", "qsa_keep",
    "qsa_cg", "qsa_cut", "qsa_gap", "qsa_masked", "qsa_fault",
    "batch_logits", "batch_pos", "batch_kcp", "batch_vcp",
};

const char *model_gpu_buf_name(model_gpu_buf id) {
    return (unsigned)id < MGB_COUNT ? MGB_NAMES[id] : "?";
}

int model_gpu_inst_rows(const model_gpu_inst_shape *S, model_gpu_row *out) {
    int n = 0;
#define ROW(ID, BYTES) do { out[n].id = (ID); out[n].bytes = (uint64_t)(BYTES); n++; } while (0)
    const uint64_t F = sizeof(float), I = sizeof(int), W = S->win;
    // the KV cache (cuda_alloc_kv): a hybrid whose device layers all hold
    // state owns no rows, and cuMemAlloc refuses 0, so 256 bytes stand in
    ROW(MGB_KC, S->k_bytes ? S->k_bytes : 256);
    if (!S->v_shared) ROW(MGB_VC, S->v_bytes ? S->v_bytes : 256);
    if (S->kvg) {   // kv_gather_init: the table and kvg_rows rows of staging
        const uint64_t st = S->kvg_row * S->kvg_rows;
        ROW(MGB_KVG_TAB, S->kvg_entry * S->kvg_layers);
        ROW(MGB_KVG_DEV, st ? st : 1);
        ROW(MGB_KVG_POS, I * S->kvg_rows);
    }
    // the activations (cuda_alloc_activations)
    if (S->n_embd_ple > 0) {
        ROW(MGB_PLE,   F * W * (S->n_layer * S->n_embd_ple));
        ROW(MGB_PLE_G, F * W * S->n_embd_ple);
    }
    ROW(MGB_X,   F * W * S->n_embd);
    ROW(MGB_XB,  F * W * S->xdim);
    ROW(MGB_XB2, F * W * S->xdim);
    if (S->mtp) {
        const uint64_t hcd = S->mtp_hcd;
        ROW(MGB_MTP_H,       F * S->n_batch * hcd);
        ROW(MGB_MTP_PENDING, F * hcd);
        ROW(MGB_MTP_CAT,     F * W * hcd * 2);
        ROW(MGB_MTP_HID,     F * hcd);
        ROW(MGB_MTP_EN,      F * W * S->n_embd);
        ROW(MGB_MTP_HN,      F * W * hcd);
        ROW(MGB_MTP_ROWS,    F * S->n_batch * hcd);
        if (S->mtp_snap) {
            ROW(MGB_SNAP_STATE, F * S->q35_state * S->snap_rows);
            ROW(MGB_SNAP_HIST,  F * (S->q35_hist ? S->q35_hist : 1) * S->snap_rows);
        }
    }
    if (S->hyper_conn) {
        const uint64_t hcd = S->hc_count * S->n_embd;
        ROW(MGB_X_HC,      F * W * hcd);
        ROW(MGB_HC_XN,     F * W * hcd);
        ROW(MGB_HC_GATE,   F * W * hcd);
        ROW(MGB_HC_LO,     F * W * S->hc_low_rank);
        ROW(MGB_HC_INJECT, F * W * S->hc_count);
        ROW(MGB_SPLITK,    F * S->splitk_partials);
    }
    ROW(MGB_Q,  F * W * S->q_dim);
    ROW(MGB_KT, F * W * S->kv_dim);
    ROW(MGB_VT, F * W * S->kv_dim);
    if (S->mla) ROW(MGB_MLA_BUF, F * W * S->mla_cols);
    // hb/hb2 also hold gemma-4 MoE's fused gate_up for one token
    uint64_t hb = W * S->n_ff;
    if (S->moe_gemma && 2 * S->n_ff_exp > hb) hb = 2 * S->n_ff_exp;
    ROW(MGB_HB,  F * hb);
    ROW(MGB_HB2, F * hb);
    if (S->q8x) {
        ROW(MGB_Q8X_Q, S->mvb * S->q8x_cap);
        ROW(MGB_Q8X_D, F * S->mvb * (S->q8x_cap / 32 + 1));
    }
    if (S->shexp) {
        ROW(MGB_SHEXP_IN,   F * W * S->xdim);
        ROW(MGB_SHEXP_G,    F * W * S->n_ff_shexp);
        ROW(MGB_SHEXP_U,    F * W * S->n_ff_shexp);
        ROW(MGB_SHEXP_O,    F * W * S->n_embd);
        ROW(MGB_SHEXP_GATE, F * W);
    }
    ROW(MGB_ATT,       F * S->att_cols * S->n_head * S->n_ctx);
    ROW(MGB_VCOL_POS,  I * S->mvb);
    ROW(MGB_VCOL_KCP,  sizeof(uint64_t) * S->mvb);
    ROW(MGB_VCOL_VCP,  sizeof(uint64_t) * S->mvb);
    ROW(MGB_ATTN_PART, F * S->mvb * S->n_head * S->attn_splits * (S->max_hd + 2));
    ROW(MGB_LOGITS,    F * S->logit_rows * S->n_vocab);
    ROW(MGB_XSC,       F * (W > S->tc_n ? W : S->tc_n));
    if (S->tc2) {
        ROW(MGB_XH, 2 * W * S->xh_cap);
        if (S->i8) {
            const uint64_t nb = W * (S->xh_cap / 32);
            ROW(MGB_I8_XQ, W * S->xh_cap);
            ROW(MGB_I8_XD, F * nb);
            ROW(MGB_I8_XS, F * nb);
        }
    }
    ROW(MGB_POS_DEV, I * ((W + S->att_cols - 1) / S->att_cols));
    if (S->qsa_dev_slots > 0) {
        ROW(MGB_QSA_KRAW,   F * S->qsa_dev_slots * S->n_ctx * S->qsa_dim);
        ROW(MGB_QSA_KGRP,   F * S->qsa_dev_slots * S->qsa_groups * S->qsa_dim);
        ROW(MGB_QSA_Q,      F * W * S->qsa_heads * S->qsa_dim);
        ROW(MGB_QSA_K,      F * W * S->qsa_dim);
        ROW(MGB_QSA_SC,     F * S->att_cols * S->qsa_groups);
        ROW(MGB_QSA_KEEP,   S->att_cols * S->qsa_groups);
        ROW(MGB_QSA_CG,     I * S->att_cols);
        ROW(MGB_QSA_CUT,    F * S->att_cols);
        ROW(MGB_QSA_GAP,    F * S->att_cols);
        ROW(MGB_QSA_MASKED, I * S->att_cols);
        ROW(MGB_QSA_FAULT,  I * S->att_cols);
    }
    // the recurrent state and scratch (cuda_alloc_recurrent)
    if (S->qwen35) {
        const uint64_t hist = S->q35_hist ? S->q35_hist : 1;
        ROW(MGB_Q35_MIX,        F * W * S->q35_mixdim);
        ROW(MGB_Q35_CV,         F * W * S->q35_convdim);
        ROW(MGB_Q35_Z,          F * W * S->ssm_inner);
        ROW(MGB_Q35_BETA,       F * W * S->ssm_v_heads);
        ROW(MGB_Q35_ALPHA,      F * W * S->ssm_v_heads);
        ROW(MGB_Q35_GATE,       F * W * S->q_dim);
        ROW(MGB_Q35_HIST,       F * hist);
        ROW(MGB_Q35_STATE,      F * S->q35_state);
        ROW(MGB_Q35_HIST_PREV,  F * hist);
        ROW(MGB_Q35_STATE_PREV, F * S->q35_state);
    }
    if (S->mamba) {
        const uint64_t conv = S->mamba_conv ? S->mamba_conv : 1;
        ROW(MGB_MAMBA_PROJ,      F * W * S->mamba_dip);
        ROW(MGB_MAMBA_XBC,       F * W * S->mamba_cd);
        ROW(MGB_MAMBA_Y,         F * W * S->ssm_inner);
        ROW(MGB_MAMBA_CONV,      F * conv);
        ROW(MGB_MAMBA_STATE,     2 * F * S->mamba_state);
        ROW(MGB_MAMBA_CONV_PREV, F * conv);
    }
    if (S->attn_gate) ROW(MGB_Q35_GATE, F * W * S->q_dim);
    // sparse MoE (cuda_alloc_moe): both the fused indirect path and the eager
    // fallback's, then the routes this instance takes
    if (S->n_expert > 0) {
        const uint64_t used = S->moe_used, rows = used > W ? used : W;
        uint64_t gw = S->n_ff_exp * (S->moe_gemma ? 2 : 1);
        if (gw < 1) gw = 1;
        ROW(MGB_MOE_LOGITS, F * W * S->n_expert);
        ROW(MGB_MOE_EOUT,   F * rows * S->n_embd);
        ROW(MGB_MOE_SEL,    I * W * used);
        ROW(MGB_MOE_SELW,   F * W * used);
        ROW(MGB_MOE_HB,     F * rows * gw);
        ROW(MGB_MOE_HB2,    F * rows * gw);
        ROW(MGB_MOE_GATH,   F * W * S->n_embd);
        ROW(MGB_MOE_DOUT,   F * W * S->n_embd);
        ROW(MGB_MOE_GIDX,   I * W * used);
        ROW(MGB_MOE_GW,     F * W * used);
        if (S->moe_hot) ROW(MGB_MOE_HOT_SEL, I * W * used);
        if (S->replay) {
            ROW(MGB_REPLAY_TAB, I * (S->replay_cells ? S->replay_cells : 1));
            ROW(MGB_REPLAY_CNT, sizeof(unsigned) * 3);
        }
        if (S->twin) {
            ROW(MGB_MOE_GPOS,  I * W * used);
            ROW(MGB_MOE_GSEL,  I * W * used);
            ROW(MGB_MOE_SLOTS, F * W * used * S->n_embd);
        }
        if (S->limb) {
            const uint64_t lin = S->n_embd > S->n_ff_exp ? S->n_embd : S->n_ff_exp;
            const uint64_t lcols = W > used ? W : used;
            ROW(MGB_MOE_LQ,    lcols * lin * 3);
            ROW(MGB_MOE_LSC,   F * lcols * (lin / 32));
            ROW(MGB_MOE_LFLAG, I * lcols);
            ROW(MGB_MOE_LSEL0, I * lcols);
        }
    }
    // gemma-4 MoE's dual-branch scratch, five window columns of n_embd
    if (S->moe_gemma) ROW(MGB_G_SCR, F * 5 * W * S->n_embd);
#undef ROW
    return n;
}

uint64_t model_gpu_inst_bytes(const model_gpu_inst_shape *S) {
    model_gpu_row r[MGB_COUNT];
    const int n = model_gpu_inst_rows(S, r);
    uint64_t sum = 0;
    for (int i = 0; i < n; i++) sum += r[i].bytes;
    return sum;
}

int model_gpu_batch_rows(uint64_t mvb, uint64_t n_vocab, model_gpu_row *out) {
    out[0] = (model_gpu_row){ MGB_BATCH_LOGITS, sizeof(float) * mvb * n_vocab };
    out[1] = (model_gpu_row){ MGB_BATCH_POS,    sizeof(int) * mvb };
    out[2] = (model_gpu_row){ MGB_BATCH_KCP,    sizeof(uint64_t) * mvb };
    out[3] = (model_gpu_row){ MGB_BATCH_VCP,    sizeof(uint64_t) * mvb };
    return 4;
}

// R3.82.6 PR-B: an allowance for the driver's 2 MiB allocation rounding; on
// Linux driver 595 it matched the measured take to within the 2 MiB step the
// driver reports free memory in, over seven instances, with the load's
// headroom covering the rest; Windows uses the same form until measured.
// Large allocations (>= 1 MiB) round up to 2 MiB physical pages and small ones
// (< 1 MiB, 512 B aligned) pack into 2 MiB sub-allocator pages.
uint64_t model_gpu_inst_allowance(const model_gpu_row *rows, int n_rows) {
    if (!rows || n_rows <= 0) return 0;
    const uint64_t G2M = 2ull << 20;
    const uint64_t LARGE = 1ull << 20;
    const uint64_t SMALL_ALIGN = 512ull;
    uint64_t raw = 0, large_rounded = 0, small_sum = 0;
    for (int i = 0; i < n_rows; i++) {
        uint64_t b = rows[i].bytes;
        raw += b;
        if (b >= LARGE) {
            large_rounded += ((b + G2M - 1) / G2M) * G2M;
        } else if (b > 0) {
            small_sum += ((b + SMALL_ALIGN - 1) / SMALL_ALIGN) * SMALL_ALIGN;
        }
    }
    uint64_t small_pages = small_sum ? ((small_sum + G2M - 1) / G2M) * G2M : 0;
    uint64_t total = large_rounded + small_pages;
    return total > raw ? total - raw : 0;
}

uint64_t model_gpu_inst_charge(const model_gpu_inst_shape *S, uint64_t *raw_out,
                               uint64_t *allow_out) {
    model_gpu_row r[MGB_COUNT];
    const int n = model_gpu_inst_rows(S, r);
    uint64_t raw = 0;
    for (int i = 0; i < n; i++) raw += r[i].bytes;
    uint64_t allow = model_gpu_inst_allowance(r, n);
    if (raw_out) *raw_out = raw;
    if (allow_out) *allow_out = allow;
    return raw + allow;
}

uint64_t model_gpu_batch_charge(uint64_t mvb, uint64_t n_vocab, uint64_t *raw_out,
                                uint64_t *allow_out) {
    model_gpu_row b[4];
    int n = model_gpu_batch_rows(mvb, n_vocab, b);
    uint64_t raw = 0;
    for (int i = 0; i < n; i++) raw += b[i].bytes;
    uint64_t allow = model_gpu_inst_allowance(b, n);
    if (raw_out) *raw_out = raw;
    if (allow_out) *allow_out = allow;
    return raw + allow;
}

int model_default_spec_batch(void) {
    int sb = 16;
    const char *e = getenv("RUNNER_SPEC_BATCH");
    int v = e && *e ? atoi(e) : 0;
    if (v >= 1 && v <= 64) sb = v;
    return sb;
}

bool model_moe_twin_type_ok(int type) {
    switch (type) {
    case T_Q8_0: case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_MXFP4: case T_Q4_0:
        return true;
    default:
        return false;
    }
}

bool model_moe_twin_eligible_plan(const model_t *m, bool host_experts) {
    if (!m || m->n_expert <= 0 || m->n_expert > 512) return false;
    bool any_dev = false;
    for (int l = 0; l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        if (!ly->is_moe) continue;
        bool on_host = host_experts || (m->moe_host && m->moe_host[l]);
        if (on_host) continue;
        any_dev = true;
        if (ly->moe_split) return false;
        if (ly->moe_gemma) {
            if (!ly->ffn_gate_up_exps || !ly->ffn_down_exps ||
                !model_moe_twin_type_ok(ly->ffn_gate_up_exps->type) ||
                !model_moe_twin_type_ok(ly->ffn_down_exps->type))
                return false;
            continue;
        }
        if (!ly->ffn_gate_exps || !ly->ffn_up_exps || !ly->ffn_down_exps ||
            !model_moe_twin_type_ok(ly->ffn_gate_exps->type) ||
            !model_moe_twin_type_ok(ly->ffn_up_exps->type) ||
            !model_moe_twin_type_ok(ly->ffn_down_exps->type))
            return false;
    }
    return any_dev;
}

bool model_moe_limb_scope_ok(const model_t *m) {
    if (!m || !m->moe_gemma || m->n_expert <= 0) return false;
    for (int l = 0; l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        if (ly->n_expert <= 0) continue;
        if (ly->moe_split || !ly->ffn_gate_up_exps || !ly->ffn_down_exps) return false;
        if (ly->ffn_gate_up_exps->type != T_Q4_0 || ly->ffn_down_exps->type != T_Q4_0)
            return false;
    }
    return true;
}

void model_gpu_base_shape(const model_t *m, uint64_t rec_n, uint64_t win, uint64_t n_ctx,
                          uint64_t n_batch, bool mtp, bool mtp_snap, bool shexp,
                          bool tc2, bool i8, bool q8x, bool kvg, bool twin, bool limb,
                          bool moe_hot, bool replay, uint64_t replay_cells,
                          uint64_t k_bytes, uint64_t v_bytes,
                          uint64_t dev_layers, uint64_t kvg_row,
                          model_gpu_inst_shape *S) {
    memset(S, 0, sizeof *S);
    S->mvb = MODEL_GPU_MVB;
    S->att_cols = 64;
    S->tc_n = 64;
    S->attn_splits = 8;
    S->splitk_partials = 65536;
    S->kvg_rows = 16;
    S->kvg_entry = 32;
    S->win = win;
    int q_dim = 0, kv_dim = 0, max_hd = 0;
    for (int l = 0; l < m->n_layer; l++) {
        if (model_q_dim(m, l)    > q_dim)  q_dim  = model_q_dim(m, l);
        if (model_kv_dim(m, l)   > kv_dim) kv_dim = model_kv_dim(m, l);
        if (model_head_dim(m, l) > max_hd) max_hd = model_head_dim(m, l);
    }
    int xdim = q_dim > m->n_embd ? q_dim : m->n_embd;
    int q35_convdim = m->qwen35
                    ? 2 * m->ssm.state * m->ssm.groups + m->ssm.inner : 0;
    int q35_mixdim = q35_convdim > 2 * q_dim ? q35_convdim : 2 * q_dim;
    S->n_layer = (uint64_t)m->n_layer;
    S->n_embd = (uint64_t)m->n_embd;
    S->xdim = (uint64_t)xdim;
    S->q_dim = (uint64_t)q_dim;
    S->kv_dim = (uint64_t)kv_dim;
    S->max_hd = (uint64_t)max_hd;
    S->n_ff = (uint64_t)m->n_ff;
    S->n_head = (uint64_t)m->n_head;
    S->n_ctx = n_ctx;
    S->n_vocab = (uint64_t)m->n_vocab;
    int sb = m->spec_batch > 0 ? m->spec_batch : model_default_spec_batch();
    S->logit_rows = (uint64_t)sb;
    S->n_batch = n_batch;
    S->k_bytes = k_bytes;
    S->v_shared = model_kv_v_shared(m);
    S->v_bytes = S->v_shared ? 0 : v_bytes;
    if (kvg && dev_layers >= 1) {
        S->kvg = true;
        S->kvg_layers = dev_layers;
        S->kvg_row = kvg_row;
    }
    S->n_embd_ple = m->n_embd_ple > 0 ? (uint64_t)m->n_embd_ple : 0;
    if (m->qwen35) {
        S->qwen35 = true;
        S->q35_mixdim = (uint64_t)q35_mixdim;
        S->q35_convdim = (uint64_t)q35_convdim;
        S->ssm_inner = (uint64_t)m->ssm.inner;
        S->ssm_v_heads = (uint64_t)m->ssm.v_heads;
        S->q35_hist = rec_n * (uint64_t)(m->ssm.conv_kernel - 1) * (uint64_t)q35_convdim;
        S->q35_state = rec_n * (uint64_t)m->ssm.v_heads * (uint64_t)m->ssm.state * (uint64_t)m->ssm.state;
    }
    if (mtp) {
        S->mtp = true;
        uint64_t streams = m->hyper_conn ? (uint64_t)m->hc_count : 1ull;
        S->mtp_hcd = streams * (uint64_t)m->n_embd;
        if (m->qwen35 && mtp_snap) {
            S->mtp_snap = true;
            S->snap_rows = (uint64_t)(sb < 8 ? sb : 8);
        }
    }
    if (m->hyper_conn) {
        S->hyper_conn = true;
        S->hc_count = (uint64_t)m->hc_count;
        S->hc_low_rank = (uint64_t)m->hc_low_rank;
    }
    if (m->deepseek2) {
        uint64_t r = (uint64_t)m->mla_kv_lora, rd = (uint64_t)m->rope_dim;
        uint64_t H = (uint64_t)m->n_head;
        uint64_t nope = (uint64_t)(m->mla_qk - m->rope_dim), vd = (uint64_t)m->mla_v_dim;
        uint64_t mid = m->mla_absorb ? H * (uint64_t)m->mla_qk : H * (nope + vd);
        S->mla = true;
        S->mla_cols = (r + rd) + r + mid + H * vd;
    }
    S->moe_gemma = m->moe_gemma;
    S->n_ff_exp = (uint64_t)m->n_ff_exp;
    if (q8x) {
        int mi = xdim;
        if (m->n_ff > mi) mi = m->n_ff;
        if (q35_mixdim > mi) mi = q35_mixdim;
        if (2 * m->n_embd > mi) mi = 2 * m->n_embd;
        if (m->ssm.inner > mi) mi = m->ssm.inner;
        S->q8x = true;
        S->q8x_cap = (uint64_t)mi;
    }
    if (shexp && m->n_ff_shexp > 0) {
        S->shexp = true;
        S->n_ff_shexp = (uint64_t)m->n_ff_shexp;
    }
    if (tc2) {
        uint64_t xh = (uint64_t)xdim;
        if ((uint64_t)m->n_ff > xh) xh = (uint64_t)m->n_ff;
        if ((uint64_t)q35_mixdim > xh) xh = (uint64_t)q35_mixdim;
        if (2ull * (uint64_t)m->n_embd > xh) xh = 2ull * (uint64_t)m->n_embd;
        if ((uint64_t)m->ssm.inner > xh) xh = (uint64_t)m->ssm.inner;
        if ((uint64_t)m->n_ff_shexp > xh) xh = (uint64_t)m->n_ff_shexp;
        S->tc2 = true;
        S->xh_cap = xh;
        if (i8 && xh % 32 == 0) S->i8 = true;
    }
    if (m->granite_hybrid || m->nemotron_h) {
        uint64_t cd = (uint64_t)(m->ssm.inner + 2 * m->ssm.groups * m->ssm.state);
        uint64_t dip = (uint64_t)(2 * m->ssm.inner + 2 * m->ssm.groups * m->ssm.state + m->ssm.v_heads);
        S->mamba = true;
        S->mamba_dip = dip;
        S->mamba_cd = cd;
        S->ssm_inner = (uint64_t)m->ssm.inner;
        S->mamba_conv = rec_n * (uint64_t)(m->ssm.conv_kernel - 1) * cd;
        S->mamba_state = rec_n * (uint64_t)m->ssm.inner * (uint64_t)m->ssm.state;
    }
    S->attn_gate = m->attn_out_gate && !m->qwen35;
    if (m->n_expert > 0) {
        int used_c = m->n_expert_used;
        if (used_c < 1) used_c = 1;
        if (used_c > 256) used_c = 256;
        S->n_expert = (uint64_t)m->n_expert;
        S->moe_used = (uint64_t)used_c;
        S->moe_hot = moe_hot;
        S->replay = replay;
        S->replay_cells = replay_cells;
        S->twin = twin;
        S->limb = limb;
    }
    if (m->qsa && m->qsa_ratio > 0 && m->qwen4_index_dim > 0 &&
        n_ctx >= (uint64_t)(m->qsa_budget + m->qsa_ratio)) {
        int lim = (int)dev_layers;
        if (lim > m->n_layer) lim = m->n_layer;
        int ns_dev = 0;
        for (int l = 0; l < lim; l++)
            if (m->layers && m->layers[l].idx_wq) ns_dev++;
        if (ns_dev > 0) {
            S->qsa_dev_slots = (uint64_t)ns_dev;
            S->qsa_dim       = (uint64_t)m->qwen4_index_dim;
            S->qsa_heads     = (uint64_t)m->qwen4_index_heads;
            S->qsa_groups    = n_ctx / (uint64_t)m->qsa_ratio + 1ull;
        }
    }
}

void model_gpu_shape_print(const char *tag, const model_gpu_inst_shape *S) {
    uint64_t raw = 0, allow = 0;
    model_gpu_inst_charge(S, &raw, &allow);
    fprintf(stderr,
            "%s: (shape: win=%llu nl=%llu embd=%llu xdim=%llu q=%llu kv=%llu hd=%llu ff=%llu "
            "nh=%llu ctx=%llu vocab=%llu lrows=%llu batch=%llu kb=%llu vb=%llu vsh=%d "
            "kvg=%d/%llu/%llu ple=%llu mtp=%d/%llu/%d/%llu hc=%d/%llu/%llu mla=%d/%llu "
            "mg=%d/%llu q8x=%d/%llu sh=%d/%llu tc2=%d/%llu/%d q35=%d/%llu/%llu mb=%d/%llu/%llu "
            "ag=%d ne=%llu/%llu hot=%d rep=%d/%llu tw=%d lb=%d qsa=%llu/%llu/%llu/%llu raw=%llu allow=%llu)\n",
            tag,
            (unsigned long long)S->win, (unsigned long long)S->n_layer,
            (unsigned long long)S->n_embd, (unsigned long long)S->xdim,
            (unsigned long long)S->q_dim, (unsigned long long)S->kv_dim,
            (unsigned long long)S->max_hd, (unsigned long long)S->n_ff,
            (unsigned long long)S->n_head, (unsigned long long)S->n_ctx,
            (unsigned long long)S->n_vocab, (unsigned long long)S->logit_rows,
            (unsigned long long)S->n_batch, (unsigned long long)S->k_bytes,
            (unsigned long long)S->v_bytes, (int)S->v_shared,
            (int)S->kvg, (unsigned long long)S->kvg_layers, (unsigned long long)S->kvg_row,
            (unsigned long long)S->n_embd_ple,
            (int)S->mtp, (unsigned long long)S->mtp_hcd, (int)S->mtp_snap, (unsigned long long)S->snap_rows,
            (int)S->hyper_conn, (unsigned long long)S->hc_count, (unsigned long long)S->hc_low_rank,
            (int)S->mla, (unsigned long long)S->mla_cols,
            (int)S->moe_gemma, (unsigned long long)S->n_ff_exp,
            (int)S->q8x, (unsigned long long)S->q8x_cap,
            (int)S->shexp, (unsigned long long)S->n_ff_shexp,
            (int)S->tc2, (unsigned long long)S->xh_cap, (int)S->i8,
            (int)S->qwen35, (unsigned long long)S->q35_hist, (unsigned long long)S->q35_state,
            (int)S->mamba, (unsigned long long)S->mamba_conv, (unsigned long long)S->mamba_state,
            (int)S->attn_gate, (unsigned long long)S->n_expert, (unsigned long long)S->moe_used,
            (int)S->moe_hot, (int)S->replay, (unsigned long long)S->replay_cells,
            (int)S->twin, (int)S->limb,
            (unsigned long long)S->qsa_dev_slots, (unsigned long long)S->qsa_dim,
            (unsigned long long)S->qsa_heads, (unsigned long long)S->qsa_groups,
            (unsigned long long)raw, (unsigned long long)allow);
}

int model_gpu_window_for_shape(const model_gpu_inst_shape *S_min, uint64_t spare,
                               int instances, int n_batch, int force) {
    int cap = n_batch < GPU_WINDOW_MAX ? n_batch : GPU_WINDOW_MAX;
    if (force > 0 && force < cap) cap = force;
    uint64_t inst = instances > 1 ? (uint64_t)instances : 1;
    uint64_t base = model_gpu_inst_charge(S_min, NULL, NULL);
    for (int w = cap / GPU_WINDOW_MIN * GPU_WINDOW_MIN; w > GPU_WINDOW_MIN;
         w -= GPU_WINDOW_MIN) {
        model_gpu_inst_shape Sw = *S_min;
        Sw.win = (uint64_t)w;
        uint64_t cost = model_gpu_inst_charge(&Sw, NULL, NULL);
        uint64_t delta = cost > base ? cost - base : 0;
        if (delta <= spare / inst) return w;
    }
    return GPU_WINDOW_MIN;
}

int model_gpu_window(uint64_t spare, uint64_t per_col, int instances,
                     int n_batch, int force) {
    int cap = n_batch < GPU_WINDOW_MAX ? n_batch : GPU_WINDOW_MAX;
    if (force > 0 && force < cap) cap = force;
    uint64_t inst = instances > 1 ? (uint64_t)instances : 1;
    for (int w = cap / GPU_WINDOW_MIN * GPU_WINDOW_MIN; w > GPU_WINDOW_MIN;
         w -= GPU_WINDOW_MIN)
        if ((uint64_t)(w - GPU_WINDOW_MIN) * per_col * inst <= spare) return w;
    return GPU_WINDOW_MIN;
}

// The leading-layer split a CUDA load makes (cuda.c shared_build), from the
// header alone. Each layer costs its `blk.N.` tensors plus its share of the
// KV cache; the device first holds the token embedding, the activation
// scratch (model_gpu_act_cost at the narrowest window, the loader's own
// charge, with a hybrid's recurrent state and scratch, R3.46) and the
// headroom. A full split also owes the output projection, and when it does
// not fit the last layer goes
// back to the CPU, as the loader does. What stays on the host is the rest of
// the file (scaled to the hot set for a sparse MoE) and the whole KV cache:
// the host copy is the authoritative one on a CUDA load, allocated for every
// layer and written back after each device forward (cuda.c kv_copyback).
// With f->n_seq slots each pays its own KV, host and device, and its own
// activation scratch; the weights and the headroom are paid once, as the
// loader's split plans it (cuda.c shared_plan_budget).

// R3.50, R6.68.29: the layers a load types as sliding, and their window, as
// the loader's plan types them (the binders' own patterns and defaults: gemma3,
// gpt-oss, afmoe, spark2_5 and flint set the table, any other family with a
// window takes bind_swa_default, gemma4 and muse-glimmer rebuild it). Returns
// the window, 0 when no layer slides.
static int fit_swa_layers(gguf_file *g, int n_layer, bool *is_swa) {
    for (int i = 0; i < n_layer; i++) is_swa[i] = false;
    model_t pm;
    if (!fit_plan(g, &pm)) return 0;
    int n = 0;
    for (int i = 0; i < n_layer && i < pm.n_layer; i++) {
        is_swa[i] = pm.swa_window > 0 && pm.l_is_swa && pm.l_is_swa[i];
        n += is_swa[i];
    }
    int window = n > 0 ? pm.swa_window : 0;
    model_free_weights(&pm);
    return window;
}

// The ring decision a load makes (kv_ring_wanted): --kv-ring or RUNNER_KV_RING
// force it; auto turns it on when the weights plus the flat cache exceed the
// device budget less its headroom, and the ring is smaller.
static bool fit_kv_ring_on(int mode, uint64_t weights, uint64_t flat, uint64_t ring,
                           uint64_t budget, uint64_t headroom) {
    mode = model_kv_ring_resolve(mode, NULL);
    if (mode == KV_RING_ON) return true;
    if (mode == KV_RING_OFF) return false;
    uint64_t cap = budget > headroom ? budget - headroom : 0;
    return cap > 0 && ring < flat && weights + flat > cap;
}

// R3.53: one charge for the file bytes and the f32 buffers made by
// cuda.c shared_upload_layer_tables. Keep the roles in sync with that
// uploader, not with every float the CPU binder materializes (norm biases
// and MLA q_a_norm, for example, are not CUDA tables).
static void cuda_charge_add(uint64_t *sum, uint64_t n) {
    *sum = n > UINT64_MAX - *sum ? UINT64_MAX : *sum + n;
}

static uint64_t cuda_tensor_f32(const gguf_tensor *t) {
    uint64_t n = 1;
    if (!t) return 0;
    for (uint32_t d = 0; d < t->n_dims; d++) {
        if (t->ne[d] && n > UINT64_MAX / t->ne[d]) return UINT64_MAX;
        n *= t->ne[d];
    }
    return n > UINT64_MAX / 4 ? UINT64_MAX : 4 * n;
}

gpu_layer_charge model_cuda_layer_charge(gguf_file *g, int layer, bool host_experts) {
    gpu_layer_charge c = {0};
    const char *arch = gguf_get_str(g, "general.architecture", "");
    const arch_desc *ad = arch_find(arch);
    char prefix[40], name[128], key[128];
    snprintf(prefix, sizeof prefix, "blk.%d.", layer);
    size_t plen = strlen(prefix);
    for (uint64_t i = 0; i < g->n_tensors; i++)
        if (!strncmp(g->tensors[i].name, prefix, plen))
            cuda_charge_add(&c.file, g->tensors[i].nbytes);
    // the tables cuda.c shared_upload_layer_tables makes, by its own rows
    // (gpu_tables.h): each priced as the f32 copy of the tensor it is made
    // from. A MoE bank kept on the host makes no bias tables.
    const gpu_table_desc *rows = gpu_table_rows();
    for (int t = 0; t < GT_COUNT; t++) {
        const gpu_table_desc *d = &rows[t];
        if (!d->tensor) continue;
        if (d->need == GT_NEED_MOE_DEV && host_experts) continue;
        if (d->id == GT_MLA_KVB) continue;   // the absorbed form's only, below
        snprintf(name, sizeof name, "%s%s", prefix, d->tensor);
        const gguf_tensor *src = gguf_find_tensor(g, name);
        // DeltaNet accepts the old spelling too; the binder prefers .bias
        if (!src && d->id == GT_SSM_DT) {
            snprintf(name, sizeof name, "%sssm_dt", prefix);
            src = gguf_find_tensor(g, name);
        }
        uint64_t bytes = cuda_tensor_f32(src);
        // The DeltaNet binder keeps fused Q+gate bias on the CPU, but the
        // CUDA table upload copies only model_q_dim's Q half.
        if (d->id == GT_BQ && ad->rec == ARCH_REC_DELTANET) bytes /= 2;
        cuda_charge_add(&c.tables, bytes);
    }
    snprintf(name, sizeof name, "%sffn_gate_inp.weight", prefix);
    const gguf_tensor *router = gguf_find_tensor(g, name);
    if (ad->id == ARCH_GEMMA4 && router) {
        // Three branch norms, router input scale and per-expert down scale
        // allocate even when absent: the uploader synthesizes ones.
        uint64_t embd = gguf_get_u32(g, AK("embedding_length"), 0);
        cuda_charge_add(&c.tables, 16 * embd);
        cuda_charge_add(&c.tables, 4 * router->ne[1]);
    }
    if (arch_family(ad) == ARCH_NEMOTRON_H) {
        uint32_t kv = gguf_get_u32_idx(g, AK("attention.head_count_kv"), (uint64_t)layer, 0);
        uint32_t ff = gguf_get_u32_idx(g, AK("feed_forward_length"), (uint64_t)layer, 0);
        if (!kv && ff) { // the single pre-norm is uploaded again as ffn_norm
            snprintf(name, sizeof name, "%sattn_norm.weight", prefix);
            cuda_charge_add(&c.tables, cuda_tensor_f32(gguf_find_tensor(g, name)));
        }
    }
    const char *naive = getenv("RUNNER_MLA_NAIVE");
    if (ad->id == ARCH_DEEPSEEK2 && !(naive && *naive && strcmp(naive, "0"))) {
        snprintf(name, sizeof name, "%sattn_kv_b.weight", prefix);
        cuda_charge_add(&c.tables, cuda_tensor_f32(gguf_find_tensor(g, name)));
    }
    return c;
}

// R3.58: what cuda.c's layer_weight_bytes(bound) uploads for block l of a load
// that keeps every expert bank on the host (--cpu-moe, or nemotron_h_moe's
// CUDA default): the mixer tensors (layer_mixer_tensors) and, on a block with
// no router, its dense FFN, each rounded as a bound upload rounds it. The
// router, the experts, the shared expert and the latent pair stay on the host.
static uint64_t fit_layer_host_expert_bytes(gguf_file *g, int l) {
    static const char *const dense[] = { "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight" };
    char name[128];
    uint64_t wb = 0;
    // the uploader's own mixer rows (gpu_tables.h), every spelling a family binds
    const gpu_mixer_desc *mix = gpu_mixer_rows();
    for (int i = 0; i < GT_N_MIXER; i++)
        for (int k = 0; k < GT_MIXER_NAMES && mix[i].names[k]; k++) {
            snprintf(name, sizeof name, "blk.%d.%s", l, mix[i].names[k]);
            const gguf_tensor *t = gguf_find_tensor(g, name);
            if (t) wb += gpu_plan_binding_bytes(t->nbytes, true);
        }
    snprintf(name, sizeof name, "blk.%d.ffn_gate_inp.weight", l);
    if (!gguf_find_tensor(g, name))
        for (size_t i = 0; i < sizeof dense / sizeof *dense; i++) {
            snprintf(name, sizeof name, "blk.%d.%s", l, dense[i]);
            const gguf_tensor *t = gguf_find_tensor(g, name);
            if (t) wb += gpu_plan_binding_bytes(t->nbytes, true);
        }
    return wb;
}

// R3.46, R3.47, R6.68.29: a hybrid's recurrent state, by the plan's own rule
// (model_gpu_recurrent_cost). *kind is the MODEL_GPU_REC_* a device charges
// (lfm2's short convolution runs on the CPU only: none); the count is of the
// trunk's layers that hold that state, as the loader types them
// (layer_is_recurrent), or every trunk layer under the 1.15.0 layout, as
// model_rec_count counts them.
static uint64_t fit_rec_layers(gguf_file *g, int n_layer, int *kind) {
    *kind = MODEL_GPU_REC_NONE;
    model_t pm;
    if (!fit_plan(g, &pm)) return 0;
    int rec = pm.ad->rec == ARCH_REC_DELTANET ? MODEL_GPU_REC_DELTANET
            : pm.ad->rec == ARCH_REC_MAMBA2 ? MODEL_GPU_REC_MAMBA2
            : MODEL_GPU_REC_NONE;
    uint64_t rec_n = 0;
    if (rec != MODEL_GPU_REC_NONE && recurrent_layout_1150()) rec_n = (uint64_t)n_layer;
    else if (rec != MODEL_GPU_REC_NONE)
        for (int l = 0; l < n_layer; l++) rec_n += layer_is_recurrent(&pm, g, l);
    model_free_weights(&pm);
    *kind = rec;
    return rec_n;
}

// RUNNER_DEBUG_VRAM: the geometry this fit predicts, in the shape of the
// line a load prints from the model it built (model_debug_geometry), so
// tests/test_fit_matches_load.py can hold the two equal field by field.
void model_fit_print_geometry(gguf_file *g, const model_fit *f) {
    bool *is_swa = calloc((size_t)(f->n_layer > 0 ? f->n_layer : 1), sizeof(bool));
    int window = is_swa ? fit_swa_layers(g, f->n_layer, is_swa) : 0;
    int n_swa = 0;
    for (int l = 0; window > 0 && l < f->n_layer; l++) n_swa += is_swa[l];
    free(is_swa);
    int rec;
    uint64_t rec_n = fit_rec_layers(g, f->n_layer, &rec);
    fprintf(stderr, "fit: (geometry: layers %d, mtp %d, kv f16 %llu, q8 %llu, k8v4 %llu, "
            "fp4 %llu per token, sliding %d at window %d, recurrent %llu)\n",
            f->n_layer, f->mtp ? f->n_mtp : 0,
            (unsigned long long)f->kv_f16_per_tok, (unsigned long long)f->kv_q8_per_tok,
            (unsigned long long)f->kv_k8v4_per_tok, (unsigned long long)f->kv_fp4_per_tok,
            n_swa, n_swa ? window : 0, (unsigned long long)rec_n);
}

static void fit_kv_row_pair(uint64_t d, int k, bool v_shared, uint64_t *kr, uint64_t *vr) {
    if (k == 0) { *kr = d * 2; *vr = v_shared ? 0 : d * 2; }
    else if (k == 1) { *kr = (d / 32) * 34; *vr = v_shared ? 0 : *kr; }
    else if (k == 2) { *kr = (d / 32) * 34; *vr = v_shared ? 0 : (d / 16) * 9; }
    else { *kr = (d / 16) * 9; *vr = v_shared ? 0 : *kr; }
}

bool model_fit_gpu(gguf_file *g, model_fit *f, uint64_t budget,
                   uint64_t headroom, int max_layers, bool host_experts) {
    if (f->n_layer <= 0) return false;
    model_t pm;
    if (!fit_plan(g, &pm)) return false;
    int rec;
    uint64_t rec_n = fit_rec_layers(g, f->n_layer, &rec);
    fit_geom geo;
    const int blocks = f->n_layer + f->n_mtp;   // the trunk, then the declared NextN/MTP blocks
    if (!fit_geometry(g, blocks, f->mtp, &geo, NULL, 0)) {
        model_free_weights(&pm);
        return false;
    }
    uint64_t *lb = calloc((size_t)blocks, sizeof(uint64_t));
    uint64_t *cost = calloc((size_t)blocks, sizeof(uint64_t));
    uint64_t *c_inst = calloc((size_t)(f->n_layer + 1), sizeof(uint64_t));
    if (!lb || !cost || !c_inst) {
        free(lb); free(cost); free(c_inst); free(geo.kv_dim);
        model_free_weights(&pm);
        return false;
    }
    uint64_t tables = 0;
    for (int l = 0; l < blocks; l++) {
        gpu_layer_charge c = model_cuda_layer_charge(g, l, host_experts);
        lb[l] = host_experts ? fit_layer_host_expert_bytes(g, l) : c.file;
        if (l < f->n_layer || f->mtp) cuda_charge_add(&tables, c.tables);
    }
    // the once-made all-ones expert scale table (cuda.c moe_ones), made only
    // when a bank runs on the device
    if (f->n_expert > 0 && !host_experts) cuda_charge_add(&tables, 4 * (uint64_t)f->n_expert);
    uint64_t tok = 0, out = 0, n_vocab = 0;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const gguf_tensor *t = &g->tensors[i];
        if (!strcmp(t->name, "token_embd.weight")) {
            tok = t->nbytes;
            n_vocab = t->n_dims > 1 ? t->ne[1] : 0;
        } else if (!strcmp(t->name, "output.weight"))
            out = t->nbytes;
    }
    if (!out) out = tok;
    if (!pm.n_vocab) pm.n_vocab = (int)n_vocab;
    // R3.82.6 PR-B: read the route switches from the backend's own authoritative
    // readers (no duplicate getenv); without a queried card, assume CC >= 8.0 for TC2.
    bool tc2_f = false, tc2_off = false, sm80 = true, i8_on = false;
    bool q8x_on = false, kvg_on = true, eager = false;
    int limb_req = -1;
    gpu_cuda_plan_switches(&tc2_f, &tc2_off, &sm80, &i8_on, &q8x_on, &kvg_on, &eager, &limb_req);
    bool cc8 = (f->gpu_cc_major == 0) || (f->gpu_cc_major >= 8);
    f->gpu_tc2_assumed = (f->gpu_cc_major == 0);
    bool tc2_on = tc2_f || (!tc2_off && sm80 && cc8);
    bool twin_on = pm.n_expert > 0 && !host_experts && !eager &&
                   model_moe_twin_eligible_plan(&pm, host_experts);
    bool limb_scope = model_moe_limb_scope_ok(&pm) && !eager;
    bool limb_partial = (limb_req == 1) && limb_scope;
    bool limb_full = (limb_req != 0) && limb_scope && (limb_req == 1 || !host_experts);
    bool shexp_on = pm.n_ff_shexp > 0 && pm.n_expert > 0 && !host_experts;
    bool replay_on = false;
    uint64_t replay_cells = 0;
    if (pm.n_expert > 0 && model_moe_replay_on()) {
        int np = 0;
        int *tab = model_moe_replay_table(pm.n_layer, pm.n_expert_used, &np);
        if (tab) {
            replay_on = true;
            replay_cells = (uint64_t)np * (uint64_t)pm.n_layer * (uint64_t)pm.n_expert_used;
            free(tab);
        }
    }
    int batch = f->n_batch > 0 ? f->n_batch : 64;
    if (batch > f->n_ctx) batch = f->n_ctx;
    const uint64_t slots = f->n_seq > 1 ? (uint64_t)f->n_seq : 1;
    uint64_t batch_c = slots > 1 ? model_gpu_batch_charge(MODEL_GPU_MVB, n_vocab, NULL, NULL) : 0;
    model_gpu_inst_shape S0;
    model_gpu_base_shape(&pm, rec_n, GPU_WINDOW_MIN, (uint64_t)f->n_ctx, (uint64_t)batch,
                         false, false, shexp_on, tc2_on, i8_on, q8x_on,
                         false, twin_on, limb_partial, false, replay_on, replay_cells,
                         0, 0, 0, 0, &S0);
    uint64_t raw0 = 0, allow0 = 0;
    uint64_t C0 = model_gpu_inst_charge(&S0, &raw0, &allow0);
    f->gpu = true;
    f->gpu_budget = budget;
    f->gpu_batch_charge = batch_c;
    f->gpu_inst_raw = raw0;
    f->gpu_inst_allow = allow0;
    f->gpu_fixed = C0 * slots + batch_c + headroom;
    cuda_charge_add(&f->gpu_fixed, tables);
    const uint64_t per_tok[4] = { f->kv_f16_per_tok, f->kv_q8_per_tok,
                                  f->kv_k8v4_per_tok, f->kv_fp4_per_tok };
    // R3.45: a block --mtp binds rides with a full split: its tensors (plus
    // MTP projections), its KV rows, and its device buffers.
    uint64_t mtp_w = 0;
    if (f->mtp) {
        for (int l = f->n_layer; l < blocks; l++) mtp_w += lb[l];
        if (pm.mtp_eh_proj) mtp_w += pm.mtp_eh_proj->nbytes;
        if (pm.mtp_head && pm.mtp_head != pm.output) mtp_w += pm.mtp_head->nbytes;
        if (pm.mtp_hc_head_down) mtp_w += pm.mtp_hc_head_down->nbytes;
        if (pm.mtp_hc_head_up) mtp_w += pm.mtp_hc_head_up->nbytes;
    }
    bool *is_swa = calloc((size_t)f->n_layer, sizeof(bool));
    if (!is_swa) {
        free(lb); free(cost); free(c_inst); free(geo.kv_dim);
        model_free_weights(&pm);
        return false;
    }
    int window = fit_swa_layers(g, f->n_layer, is_swa);
    int rows = window > 0 ? model_kv_ring_rows(window, batch, f->n_ctx) : f->n_ctx;
    f->n_swa_layers = 0;
    for (int l = 0; window > 0 && l < f->n_layer; l++) f->n_swa_layers += is_swa[l];
    f->kv_ring_rows = rows < f->n_ctx ? rows : 0;
    const uint64_t weights_est = f->weights > f->gathered ? f->weights - f->gathered : f->weights;
    for (int k = 0; k < 4; k++) {
        f->gpu_layers[k] = -1;
        f->kv_ring[k] = false;
        if (!per_tok[k]) continue;
        uint64_t flat_kv = 0, ring_kv = 0;
        for (int l = 0; l < f->n_layer; l++) {
            uint64_t row = fit_kv_row(geo.kv_dim[l], k, geo.v_shared);
            flat_kv += row * (uint64_t)f->n_ctx;
            ring_kv += row * (uint64_t)(is_swa[l] ? rows : f->n_ctx);
        }
        flat_kv *= slots; ring_kv *= slots;
        bool ring = f->kv_ring_rows > 0 &&
                    fit_kv_ring_on(f->kv_ring_mode, weights_est, flat_kv, ring_kv, budget, headroom);
        f->kv_ring[k] = ring;
        // Per-prefix instance charges C[0..n_layer] directly from the table,
        // so KV, KV gather, and driver allowance telescope to the exact byte.
        uint64_t k_acc = 0, v_acc = 0, kvg_acc = 0;
        c_inst[0] = C0;
        for (int l = 0; l < f->n_layer; l++) {
            uint64_t kr = 0, vr = 0, gkr = 0, gvr = 0;
            fit_kv_row_pair(geo.kv_dim[l], k, geo.v_shared, &kr, &vr);
            uint64_t lrows = (uint64_t)(ring && is_swa[l] ? rows : f->n_ctx);
            k_acc += kr * lrows;
            v_acc += vr * lrows;
            fit_kv_row_pair((uint64_t)model_kv_dim(&pm, l), k, geo.v_shared, &gkr, &gvr);
            kvg_acc += gkr + gvr;
            model_gpu_inst_shape Sl;
            model_gpu_base_shape(&pm, rec_n, GPU_WINDOW_MIN, (uint64_t)f->n_ctx, (uint64_t)batch,
                                 false, false, shexp_on, tc2_on, i8_on, q8x_on,
                                 kvg_on, twin_on, limb_partial, false, replay_on, replay_cells,
                                 k_acc, v_acc, (uint64_t)(l + 1), kvg_acc, &Sl);
            c_inst[l + 1] = model_gpu_inst_charge(&Sl, NULL, NULL);
        }
        // Full-split candidate shape: includes limb (when full offload takes it)
        // and any bound MTP block's KV rows and scratch.
        uint64_t mtp_k = 0, mtp_v = 0;
        for (int l = f->n_layer; f->mtp && l < blocks; l++) {
            uint64_t kr = 0, vr = 0;
            fit_kv_row_pair(geo.kv_dim[l], k, geo.v_shared, &kr, &vr);
            mtp_k += kr * (uint64_t)f->n_ctx;
            mtp_v += vr * (uint64_t)f->n_ctx;
        }
        model_gpu_inst_shape Sfull;
        model_gpu_base_shape(&pm, rec_n, GPU_WINDOW_MIN, (uint64_t)f->n_ctx, (uint64_t)batch,
                             f->mtp, f->mtp && pm.qwen35, shexp_on, tc2_on, i8_on, q8x_on,
                             kvg_on, twin_on, limb_full, false, replay_on, replay_cells,
                             k_acc + mtp_k, v_acc + mtp_v, (uint64_t)f->n_layer, kvg_acc, &Sfull);
        uint64_t raw_full = 0, allow_full = 0;
        uint64_t C_full = model_gpu_inst_charge(&Sfull, &raw_full, &allow_full);
        uint64_t full_extra = out + mtp_w +
                              (C_full > c_inst[f->n_layer] ? (C_full - c_inst[f->n_layer]) * slots : 0);

        int G = 0;
        uint64_t used = f->gpu_fixed, dev_w = 0;
        bool is_full = false;
        if (used <= budget) {
            for (int l = 0; l < f->n_layer; l++) {
                uint64_t idelta = c_inst[l + 1] > c_inst[l] ? c_inst[l + 1] - c_inst[l] : 0;
                cost[l] = lb[l] + idelta * slots;
            }
            G = gpu_plan_prefix(cost, f->n_layer, max_layers, budget, &used);
            for (int l = 0; l < G; l++) dev_w += lb[l];
            bool gave_back;
            if (gpu_plan_full_split(&G, f->n_layer, &used, cost, full_extra, budget,
                                    &gave_back)) {
                is_full = true;
                used += full_extra; dev_w += out + mtp_w;
            } else if (gave_back) {
                dev_w -= lb[G];
            }
        } else {
            used = 0; dev_w = 0;   // not even the fixed charge fits: all CPU
        }
        if (k == 0) {
            if (is_full) {
                f->gpu_inst_raw = raw_full;
                f->gpu_inst_allow = allow_full;
                if (getenv("RUNNER_DEBUG_VRAM")) model_gpu_shape_print("fit", &Sfull);
            } else {
                uint64_t kg = 0, vg = 0, kvgg = 0;
                for (int l = 0; l < G; l++) {
                    uint64_t kr = 0, vr = 0, gkr = 0, gvr = 0;
                    fit_kv_row_pair(geo.kv_dim[l], k, geo.v_shared, &kr, &vr);
                    uint64_t lrows = (uint64_t)(ring && is_swa[l] ? rows : f->n_ctx);
                    kg += kr * lrows; vg += vr * lrows;
                    fit_kv_row_pair((uint64_t)model_kv_dim(&pm, l), k, geo.v_shared, &gkr, &gvr);
                    kvgg += gkr + gvr;
                }
                model_gpu_inst_shape Schosen;
                model_gpu_base_shape(&pm, rec_n, GPU_WINDOW_MIN, (uint64_t)f->n_ctx, (uint64_t)batch,
                                     false, false, shexp_on, tc2_on, i8_on, q8x_on,
                                     kvg_on && G >= 1, twin_on, limb_partial, false, replay_on, replay_cells,
                                     kg, vg, (uint64_t)G, kvgg, &Schosen);
                model_gpu_inst_charge(&Schosen, &f->gpu_inst_raw, &f->gpu_inst_allow);
                if (getenv("RUNNER_DEBUG_VRAM")) model_gpu_shape_print("fit", &Schosen);
            }
        }
        uint64_t resident = f->weights - f->gathered;
        uint64_t host_w = resident > dev_w ? resident - dev_w : 0;
        if (f->sparse && resident)   // the routed banks are touched sparsely
            host_w = (uint64_t)((double)host_w * (double)f->hot / (double)resident);
        f->gpu_layers[k] = G;
        f->gpu_used[k] = used;
        f->gpu_weights[k] = dev_w;
        f->host_need[k] = host_w + (ring ? ring_kv : per_tok[k] * (uint64_t)f->n_ctx * slots);
    }
    free(is_swa);
    free(lb);
    free(cost);
    free(c_inst);
    free(geo.kv_dim);
    model_free_weights(&pm);
    return true;
}

model_fit_decision model_fit_decide(const model_fit *f, bool device) {
    model_fit_decision d = { .code = FIT_UNKNOWN, .kv_format = -1, .budget_bytes = f->available };
    if (!f->available || (device && !f->gpu)) return d;

    uint64_t slots = f->n_seq > 1 ? (uint64_t)f->n_seq : 1;
    const uint64_t kv[] = { f->kv_f16, f->kv_q8, f->kv_k8v4, f->kv_fp4 };
    d.code = FIT_PAGES;
    for (int k = FIT_KV_F16; k <= FIT_KV_FP4; k++) {
        if (device ? f->gpu_layers[k] < 0 : k != FIT_KV_F16 && !kv[k]) continue;
        uint64_t need = device ? f->host_need[k] : f->hot + kv[k] * slots;
        if (need <= d.budget_bytes) {
            d.code = k == FIT_KV_F16 ? FIT_FITS : FIT_FITS_WITH_KV;
            d.kv_format = k;
            d.required_bytes = need;
            break;
        }
        if (d.kv_format < 0 || need < d.required_bytes) {
            d.kv_format = k;
            d.required_bytes = need;
        }
    }
    return d;
}

const char *model_fit_verdict_text(model_fit_decision d) {
    static const char *const words[] = {
        "FITS", "FITS WITH --kv q8", "FITS WITH --kv k8v4", "FITS WITH --kv fp4",
    };
    switch (d.code) {
    case FIT_FITS:
    case FIT_FITS_WITH_KV: return words[d.kv_format];
    case FIT_PAGES:        return "PAGES";
    case FIT_UNKNOWN:      return "UNKNOWN";
    }
    return "UNKNOWN";
}

// R3.63. A split is slower even one layer short of full offload (measured
// on a 31B dense model on CUDA: 1.6x on prompt reading and 1.26x on
// generation one layer short, 9x to 13x and 3x to 4x with half the layers on
// the CPU), and a compressed cache is often what the last layers lack. Six
// files of the support list miss an 8 or 12 GB card by less than q8 saves.
int model_fit_full_offload(const model_fit *f) {
    if (!f->gpu || f->n_layer <= 0) return -1;
    int g0 = f->gpu_layers[FIT_KV_F16];
    if (g0 < 0 || g0 >= f->n_layer) return -1;      // no split, or already whole
    for (int k = FIT_KV_Q8; k <= FIT_KV_FP4; k++)
        if (f->gpu_layers[k] == f->n_layer) return k;
    return -1;
}

uint64_t model_hot_set_bytes(const model_t *m) {
    if (m->n_expert <= 0 || m->n_expert_used <= 0 ||
        m->n_expert_used >= m->n_expert) return 0;      // dense, or not sparse
    uint64_t routed = model_routed_expert_bytes(m);
    uint64_t mapped = gguf_mapped_size(&m->gf);
    if (!routed || routed > mapped) return 0;   // nothing to discount
    uint64_t hot = routed * (uint64_t)m->n_expert_used / (uint64_t)m->n_expert;
    return mapped - routed + hot;
}

// Which residency warning to print, split out from the printing so both
// branches can be tested. Available RAM cannot be forced on a build machine;
// the choice between the wordings can.
//
// `hot` is the per-token hot set (0 for a dense model, where the file is the
// hot set). The distinction matters because the dense wording is wrong in
// degree for a sparse MoE: gemma-4-26B-A4B was measured at 8+ tok/s on a 16 GB
// Mac while being told every token would page, because only 8 of its 128
// experts per layer are ever touched.
// Whether a request's page-in count says the weights left RAM. On POSIX the
// counter is hard faults only; on Windows it counts soft faults too, and a
// request there shows a few hundred of them at full speed with the model
// plainly resident. Evicted weights fault in by the gigabyte per token; below
// 64 pages (256 KB) per token the disk was not what the time went to.
bool model_paging_note_wanted(uint64_t faults, int tokens) {
    if (faults == 0) return false;
    uint64_t floor = 64ull * (uint64_t)(tokens > 0 ? tokens : 1);
    return faults >= floor;
}

// cuda.c trims the host pages of every tensor the device holds right after
// the upload, so on a run whose weights all live in a discrete device's own
// memory the faults a request takes are not weight pages coming back: on
// Windows the counter is every fault the process takes, video memory paged
// between the card and system memory included. A unified-memory backend's
// device weights are the file mapping itself (Metal), so it never counts.
bool model_weights_on_device(const model_t *m) {
    if (!m) return false;
    if (m->ink2) {
        char placed = 0;
        return model_inkling2_cuda_placement(m, &placed, NULL, NULL) && placed == 'W';
    }
    if (!m->gpu || m->gpu_layers < m->n_layer) return false;
    if (m->cpu_moe && m->moe_host)
        for (int l = 0; l < m->n_layer; l++)
            if (m->moe_host[l]) return false;
    return !gpu_unified_memory();
}

// R3.49: a fully offloaded gpt-oss logged "[837210 page-ins ... weights not
// resident]" per request at a fifth of its normal speed, with every weight on
// the card. The count was real, the explanation was not: say only what is
// known when the weights cannot be the cause, and give the video memory
// figures that would show an eviction.
// Append s to out[0..cap), keeping it terminated; a full buffer truncates.
static void note_cat(char *out, size_t cap, size_t *n, const char *s) {
    if (*n + 1 >= cap) return;
    size_t l = strlen(s), room = cap - 1 - *n;
    if (l > room) l = room;
    memcpy(out + *n, s, l);
    *n += l;
    out[*n] = '\0';
}

size_t model_paging_note(char *out, size_t cap, uint64_t faults, int tokens,
                         bool on_device, const model_vidmem *vm) {
    if (!out || cap == 0) return 0;
    out[0] = '\0';
    if (!model_paging_note_wanted(faults, tokens)) return 0;
    size_t n = 0;
    char piece[128];   // each piece's longest form fits, so none is cut here
    if (on_device)
        snprintf(piece, sizeof piece, " [%llu page faults during the request",
                 (unsigned long long)faults);
    else   // the wording this note always had, byte for byte
        snprintf(piece, sizeof piece, " [%llu page-ins \u2014 weights not resident",
                 (unsigned long long)faults);
    note_cat(out, cap, &n, piece);
    if (vm && vm->known && vm->budget) {
        if (vm->usage > vm->budget)
            snprintf(piece, sizeof piece, "; video memory over budget by %.2f GB",
                     (double)(vm->usage - vm->budget) / 1e9);
        else
            snprintf(piece, sizeof piece, "; video memory %.2f of %.2f GB budget",
                     (double)vm->usage / 1e9, (double)vm->budget / 1e9);
        note_cat(out, cap, &n, piece);
        if (vm->nonlocal >= 1000000ull) {
            snprintf(piece, sizeof piece, ", %.0f MB in shared memory",
                     (double)vm->nonlocal / 1e6);
            note_cat(out, cap, &n, piece);
        }
    }
    note_cat(out, cap, &n, "]");
    return n;
}

bool model_residency_warning(uint64_t need, uint64_t hot, uint64_t have,
                             bool locked, char *buf, size_t n) {
    // Wired weights cannot be evicted, so every prediction below is
    // impossible for a locked model — and a successful mlock over the whole
    // map is itself proof the memory existed, whatever the instantaneous
    // "available" figure said (measured on a 128 GB Apple Silicon Mac: 85.7 GB wired while
    // plat_ram_available_bytes reported 43.9 GB free).
    if (!need || !have || need <= have || locked) return false;
    const char *fix = " --mlock pins them; a smaller model is the other fix.";
    if (!hot || hot >= need) {                          // dense, or not sparse
        snprintf(buf, n,
                 "warning: weights are %.1f GB but only %.1f GB of RAM is"
                 " available — expect the model to be evicted and every token"
                 " to page from disk.%s",
                 (double)need / 1e9, (double)have / 1e9, fix);
    } else if (hot > have) {                            // sparse, still too big
        snprintf(buf, n,
                 "warning: weights are %.1f GB but only %.1f GB of RAM is"
                 " available, and even the %.1f GB this sparse MoE touches per"
                 " token does not fit — expect every token to page from"
                 " disk.%s",
                 (double)need / 1e9, (double)have / 1e9, (double)hot / 1e9, fix);
    } else {                                            // sparse and it fits
        snprintf(buf, n,
                 "warning: weights are %.1f GB but only %.1f GB of RAM is"
                 " available. This is a sparse MoE and touches about %.1f GB"
                 " per token, which does fit — expect a slow start and disk"
                 " reads whenever routing reaches a cold expert, not a stall"
                 " on every token.",
                 (double)need / 1e9, (double)have / 1e9, (double)hot / 1e9);
        // Deliberately no --mlock hint here: pinning a file that does not fit
        // is not the fix for a hot set that does.
        (void)fix;
    }
    return true;
}

// Publish the per-layer expert placement for a requested host-layer count.
// CPU_MOE_ALL/CPU_MOE_AUTO and any count at or above the number of MoE layers
// host every expert FFN (the original all-or-nothing meaning); a smaller N
// hosts the *deepest* N, leaving the shallower banks device-resident so the
// GPU-resident run stays leading-aligned like the layer split. AUTO starts
// all-host and is narrowed by the CUDA upload once the budget is known.
void model_moe_place_host(model_t *m, int host_layers) {
    if (!m->moe_host) return;
    int n_moe = 0;
    for (int l = 0; l < m->n_layer; l++) if (m->layers[l].is_moe) n_moe++;
    bool all = host_layers < 0 || host_layers >= n_moe;
    int seen = 0;
    for (int l = 0; l < m->n_layer; l++) {
        if (!m->layers[l].is_moe) { m->moe_host[l] = false; continue; }
        seen++;
        m->moe_host[l] = all || seen > n_moe - host_layers;
    }
}

static uint64_t model_cuda_weight_estimate(const model_t *m,
                                           const model_params *p) {
    // gemma-4 E-series' per-layer token table is row-gathered on the host at
    // every split and never uploaded (--info fit's `gathered`); counting it
    // put E4B's device weights at the whole 5.2 GB file, which turned the KV
    // ring on and over-claimed VRAM on a card where the flat cache costs no
    // layer (RTX 3070, 32k: 42 of 42 layers either way, R5.5).
    uint64_t host_only = m->ple_tok_embd ? m->ple_tok_embd->nbytes : 0;
    // An explicit --gpu-layers N puts N leading layers on the device and
    // nothing else (the embeddings and output projection only when N is
    // every layer), so the ask is those layers' bytes. It was the whole file
    // until 2026-09-06, which refused every explicit split on a shared
    // device whose free memory was smaller than the model: a 27B under
    // --gpu-layers 28 beside a 15 GB neighbour asked for 17.5 GB of a 9.6 GB
    // remainder and never reached the placement that would have honoured
    // the split. Expert banks under --cpu-moe keep their own estimate below.
    if (p->gpu_layers_override > 0 && (!p->cpu_moe || m->n_expert <= 0)) {
        int G = p->gpu_layers_override;
        if (G > m->n_layer) G = m->n_layer;
        uint64_t total = 0;
        for (uint64_t i = 0; i < m->gf.n_tensors; i++) {
            const gguf_tensor *t = &m->gf.tensors[i];
            int l = -1;
            char c = 0;
            if (sscanf(t->name, "blk.%d.%c", &l, &c) == 2) {
                if (l < G) total += t->nbytes;
            } else if (G == m->n_layer && t != m->ple_tok_embd) {
                total += t->nbytes;
            }
        }
        return total;
    }
    if (!p->cpu_moe || m->n_expert <= 0) {
        uint64_t all = gguf_mapped_size(&m->gf);
        return all > host_only ? all - host_only : all;
    }
    // An explicit partial split leaves some expert banks device-resident, so
    // the estimate cannot assume every expert stays on the host. AUTO fits
    // into whatever is free, so it estimates as the all-host lower bound.
    int host_layers = p->cpu_moe_layers;
    int n_moe = 0;
    for (int l = 0; l < m->n_layer; l++) if (m->layers[l].is_moe) n_moe++;
    int device_moe = host_layers >= 0 && host_layers < n_moe
                       ? n_moe - host_layers : 0;
    uint64_t total = m->output ? m->output->nbytes : 0;
    int seen_moe = 0;
    for (int l = 0; l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        gguf_tensor *att[] = { ly->wq, ly->wk, ly->wv, ly->wo };
        for (int i = 0; i < 4; i++) if (att[i]) total += att[i]->nbytes;
        if (!ly->is_moe) {
            gguf_tensor *ffn[] = { ly->w_gate, ly->w_up, ly->w_down };
            for (int i = 0; i < 3; i++) if (ffn[i]) total += ffn[i]->nbytes;
        } else if (seen_moe++ < device_moe) {
            total += model_layer_expert_bytes(ly, m->n_expert);
        }
    }
    return total;
}

// Register the intended footprint before a byte of it is allocated.
//
// Returns false only to abort the load: that happens when the request does not
// fit AND the registry can name who is holding the memory. An unattributable
// shortfall is left to the backend's existing adaptive split, which trims
// layers onto the CPU — refusing there would regress every legitimate
// partial-offload run on a small GPU into a hard failure.
static bool model_vram_claim(model_t *m, const model_params *p, size_t kv_claim) {
    char gpu_id[128];
    uint64_t test_free = 0;
    bool test = test_vram_free(&test_free, true);
    // the real device's ledger whenever there is one, the seam or not, so
    // its pending claims stay in the sum (vram_ledger_device)
    char real_id[128] = "";
    bool real = gpu_device_id(real_id, sizeof real_id);
    if (!test && !real) return true;   // no GPU: nothing to account
    vram_ledger_device(real ? real_id : NULL, test, gpu_id, sizeof gpu_id);
    size_t vfree = 0, vtotal = 0;
    if (test) vfree = vtotal = (size_t)test_free;
    else if (!gpu_mem_info(&vfree, &vtotal)) return true;      // unified memory (Metal)

    // What a full offload would hold: the weights, this instance's KV cache,
    // and the same fixed margin cuda.c budgets for context + JIT + activations.
    // An estimate is the right resolution here — it decides fit, and the exact
    // figure replaces it at commit time.
    // A second instance of a file already on the device (another slot of
    // this server) shares that upload and slot 0's CUDA context, JIT and
    // server-wide 512 MiB headroom margin, so it claims only its own KV
    // cache here; model_vram_commit replaces the estimate with the measured
    // device delta right after gpu_init.
    bool shared = gpu_shared_weights_resident(m);
    uint64_t weights = shared ? 0 : model_cuda_weight_estimate(m, p);
    uint64_t margin  = shared ? 0 : (512ull << 20);
    uint64_t need = weights + (uint64_t)kv_claim + margin;
    if (p->reserve_vram_pct > 0) {
        uint64_t cap = (uint64_t)vtotal / 100 * (uint64_t)p->reserve_vram_pct;
        if (cap < need) need = cap;   // --reserve-vram already caps the ask
    }

    char err[1024];
    vram_status st = {0};
    // Startup sibling slots (and shared-weight slots loaded synchronously
    // alongside slot 0) still queue behind OTHER runner processes when
    // vram_wait_secs > 0, but never sit out 300 s waiting for this same PID's
    // already-loaded startup slots to release VRAM.
    m->vram = (shared || p->vram_sibling_slot)
            ? vram_claim_no_self_wait(gpu_id, m->path, need, p->vram_priority,
                                      vram_free_now, NULL,
                                      p->vram_wait_secs, p->load_cancel,
                                      &st, err, sizeof(err))
            : vram_claim(gpu_id, m->path, need, p->vram_priority,
                         vram_free_now, NULL,
                         p->vram_wait_secs, p->load_cancel,
                         &st, err, sizeof(err));
    if (m->vram) {
        // the moment after admission held open, for a test (RUNNER_TEST_STEP_DELAY_MS's role)
        const char *delay = getenv("RUNNER_TEST_LOAD_DELAY_MS");
        if (delay) {
            fprintf(stderr, "test: load admitted\n");
            plat_sleep_ms(atoi(delay));
        }
        return true;
    }
    // A wait that was stopped is over, whoever holds the memory: the fallback
    // below would carry on into a load the caller has already given up.
    if (p->load_cancel && p->load_cancel->stop(p->load_cancel->ud)) return false;

    if (st.holders > 0) {
        fprintf(stderr, "error: %s\n", err);
        return false;
    }
    // Nobody to blame: claim what is actually available so the next runner can
    // still see this instance, and let the adaptive split size itself down.
    m->vram = vram_claim(gpu_id, m->path, st.available, p->vram_priority,
                         vram_free_now, NULL, 0, NULL, NULL, NULL, 0);
    return true;
}

// The split is decided and uploaded: replace the estimate with what the device
// really lost, measured rather than predicted. `before` is the free figure from
// immediately before gpu_init.
//
// Measuring the delta is what keeps this honest across every path at once — a
// full offload, a partial offload that trimmed layers onto the CPU, a backend
// that declined the model entirely, and the shared-weights case where a second
// instance of the same file uploads nothing because the first already did. All
// four report the truth without this file knowing which one happened.
static void model_vram_commit(model_t *m, size_t before) {
    if (!m->vram) return;
    size_t vfree = 0, vtotal = 0;
    if (!gpu_mem_info(&vfree, &vtotal)) { vram_commit(m->vram, 0); return; }
    // A load that freed memory nets to zero rather than underflowing.
    vram_commit(m->vram, before > vfree ? (uint64_t)(before - vfree) : 0);
}

static bool model_load_inner(model_t *m, const char *path, const model_params *p);
static bool model_bind_weights(model_t *m, const char *path, const model_params *p);
static bool model_alloc_runtime(model_t *m, const model_params *p);
static void runtime_free(model_t *m);
static bool model_mtp_bind(model_t *m, gguf_file *g);
static bool model_clef_bind(model_t *m, gguf_file *g, const char *arch);

static bool profile_integer(const gguf_kv *kv) {
    if (!kv) return false;
    return kv->type == GGUF_T_U8 || kv->type == GGUF_T_I8 ||
           kv->type == GGUF_T_U16 || kv->type == GGUF_T_I16 ||
           kv->type == GGUF_T_U32 || kv->type == GGUF_T_I32 ||
           kv->type == GGUF_T_U64 || kv->type == GGUF_T_I64;
}

// ------------------------------------------------------ shared host weights
//
// Everything model_bind_weights produces is derived from the GGUF and never
// written again: the mmap and its parsed metadata, the layer array, the f32
// conversion of every norm and bias, the per-layer geometry. Two model_t
// values loaded from the same file with the same weight-side parameters hold
// bit-identical copies of all of it.
//
// Until now they held literal copies, and the bill was not the weights — those
// are mmap'd — but the parse. Measured on Qwen2.5-7B-Instruct-Q4_K_M,
// `--serve --parallel 4` cost 29.7 MB of touched host memory per extra slot,
// of which 15.3 MB is the tokenizer vocabulary and merge list: 303,454
// separate string allocations, remade per slot, for a vocabulary the slots
// never read — they share one tokenizer built from slot 0's file.
//
// src/cuda.c has done the device-side version of this since the MoE work: one
// upload, refcounted, keyed on file identity. This is that, on the host. The
// record owns the buffers and every model_t sharing it holds aliasing
// pointers, so field access is unchanged and only ownership moved — which is
// what keeps the change out of the backends.
typedef struct model_weights {
    int      refs;
    model_t  proto;         // the model exactly as the bind phase left it
    // What these buffers were derived from, compared rather than assumed from
    // the path: a model rebuilt on disk between two loads must not be served
    // out of the previous parse.
    uint64_t fsize, fino;
    int64_t  fmtime, fctime;
    // The bind phase's parameters two loads of one file may differ in: the
    // KV formats bind_kv_layout decides and the GPU mode. It also reads
    // kv_f32, mtp and mtp_path, unkeyed because every load in one process
    // passes the same ones (the slots, the registry's swaps, the micro-batch
    // models; a draft is another file): key them before that stops holding.
    // Everything else the load takes from `p` is consumed after the seam, by
    // the per-instance half, so two slots may differ on it and still share.
    bool     want_kv_q8;
    bool     want_kv_fp4;
    bool     want_kv_split;
    int      gpu_mode;
    struct model_weights *next;
} model_weights;

static model_weights *g_weights;
static pthread_mutex_t g_weights_mu = PTHREAD_MUTEX_INITIALIZER;

static bool path_looks_like_split_part(const char *path) {
    if (!path) return false;
    size_t n = strlen(path);
    if (n < 20 || strcmp(path + n - 5, ".gguf") != 0) return false;
    const char *of = path + n - 13; // "of-00000.gguf"
    if (memcmp(of, "of-", 3) != 0) return false;
    for (int i = 3; i < 8; i++) if (of[i] < '0' || of[i] > '9') return false;
    const char *part = of - 7;      // "-00000-of-00000.gguf"
    if (part[0] != '-' || part[6] != '-') return false;
    for (int i = 1; i < 6; i++) if (part[i] < '0' || part[i] > '9') return false;
    return true;
}

// Losing the identity is not fatal — the model still loads — so this is the
// only place it is ever reported. Keep it a warning on stderr rather than a
// verbose-only line: it means this instance stopped sharing weights and now
// picks its own CPU/GPU split, which two slots of one server must not do.
static void warn_no_file_id(const char *path, const char *registry,
                            const char *why) {
    fprintf(stderr,
            "warning: %s cannot be keyed by file identity (%s) — loading it "
            "privately: %s are not shared with another instance of this model, "
            "and it re-decides its own CPU/GPU split\n",
            path ? path : "(null path)", why, registry);
}

bool model_file_identity(const char *path, const char *registry,
                         uint64_t *size, uint64_t *ino,
                         int64_t *mtime, int64_t *ctime) {
    // Deliberate test hook: on a machine whose stat() works, nothing in a load
    // can provoke this branch, so the fallback would be untestable and the
    // sharing gate unfalsifiable. Same role as RUNNER_TEST_GPU_OFF.
    if (getenv("RUNNER_TEST_NO_FILE_ID")) {
        if (registry)
            warn_no_file_id(path, registry,
                            "injected by RUNNER_TEST_NO_FILE_ID");
        return false;
    }
    if (!path) {
        if (registry) warn_no_file_id(path, registry, "no path");
        return false;
    }
    // The platform's answer (compat.c plat_file_identity); the policy, a
    // warning when sharing is lost for a file that exists, stays here.
    int err = 0;
    if (plat_file_identity(path, size, ino, mtime, ctime, &err)) return true;
    // ENOENT is not a sharing problem. The load is about to fail with its
    // own, clearer error, and a warning about weight sharing and CPU/GPU
    // splits for a file that cannot load at all buries the real cause. Every
    // other stat failure still warrants it.
    if (registry && err != ENOENT) {
        char why[128];
        snprintf(why, sizeof(why), "stat: %s", strerror(err));
        warn_no_file_id(path, registry, why);
    }
    return false;
}

// Caller holds g_weights_mu.
static model_weights *mw_find(const char *path, const model_params *p,
                              uint64_t size, uint64_t ino,
                              int64_t mtime, int64_t ctime) {
    for (model_weights *w = g_weights; w; w = w->next) {
        if (!w->proto.path || strcmp(w->proto.path, path) != 0) continue;
        if (w->fsize != size || w->fino != ino ||
            w->fmtime != mtime || w->fctime != ctime) continue;
        if (w->want_kv_q8 != p->kv_q8 || w->want_kv_fp4 != p->kv_fp4 ||
            w->want_kv_split != p->kv_split || w->gpu_mode != p->gpu_mode) continue;
        return w;
    }
    return NULL;
}

// ---- --mlock: wire the hot ranges, leave row-gathered tables pageable.
//
// The gemma-4 E-series per-layer token embedding is read one row per token
// (model_ple_prepass), so locking it pins gigabytes a run never touches:
// 2.99 GB of a 6.18 GB E4B Q4_K_M file. Everything else, including the BF16
// projection that sits next to it and a tied output head, is streamed every
// token and is what the lock is for.
struct model_lock_span { uint32_t part; size_t off, len; };

size_t model_lock_plan(size_t size, size_t page, const model_lock_range *cold,
                       size_t n_cold, model_lock_range *out, size_t max) {
    if (!size || !page || (page & (page - 1))) return 0;
    // Each cold range shrinks to its whole pages; the hot ranges are the gaps
    // between them. Selection order, because n_cold is one or two.
    size_t n = 0, at = 0;
    for (;;) {
        size_t best_lo = size, best_hi = size;
        for (size_t i = 0; i < n_cold; i++) {
            if (cold[i].off >= size || !cold[i].len) continue;
            size_t end = cold[i].len > size - cold[i].off ? size : cold[i].off + cold[i].len;
            size_t lo = (cold[i].off + page - 1) & ~(page - 1);
            size_t hi = end == size ? size : end & ~(page - 1);
            if (lo >= hi || hi <= at) continue;
            if (lo < at) lo = at;
            if (lo < best_lo || (lo == best_lo && hi > best_hi)) { best_lo = lo; best_hi = hi; }
        }
        if (best_lo > at) {
            if (n < max) out[n] = (model_lock_range){ at, best_lo - at };
            n++;
        }
        if (best_lo >= size) break;
        at = best_hi;
        if (at >= size) break;
    }
    return n;
}

static void weights_unlock(const gguf_file *gf, const struct model_lock_span *s,
                           uint32_t n) {
    for (uint32_t i = n; i-- > 0;) {
        size_t size;
        uint8_t *map = gguf_map_part(gf, s[i].part, &size);
        if (map && s[i].off + s[i].len <= size) plat_munlock(map + s[i].off, s[i].len);
    }
}

// The hot spans of every mapping part. The row-gathered table is located by
// its validated tensor pointer, never by a position in the file, and a split
// GGUF may hold it in any part.
static struct model_lock_span *weights_lock_spans(const model_t *m, uint32_t *n_out,
                                                  uint64_t *hot, uint64_t *cold) {
    const gguf_tensor *gathered = m->ple_tok_embd;
    size_t page = plat_page_size();
    uint32_t parts = gguf_map_count(&m->gf), n = 0;
    struct model_lock_span *s = calloc((size_t)parts * 2 + 1, sizeof *s);
    *n_out = 0; *hot = *cold = 0;
    if (!s || !page) { free(s); return NULL; }
    for (uint32_t i = 0; i < parts; i++) {
        size_t size;
        uint8_t *map = gguf_map_part(&m->gf, i, &size);
        if (!map || !size) continue;
        model_lock_range c = { 0, 0 }, r[2];
        size_t n_cold = 0;
        if (gathered && gathered->data && (const uint8_t *)gathered->data >= map &&
            (const uint8_t *)gathered->data - map < (ptrdiff_t)size) {
            c.off = (size_t)((const uint8_t *)gathered->data - map);
            c.len = gathered->nbytes;
            n_cold = 1;
        }
        size_t k = model_lock_plan(size, page, &c, n_cold, r, 2);
        for (size_t j = 0; j < k && j < 2; j++) {
            s[n++] = (struct model_lock_span){ i, r[j].off, r[j].len };
            *hot += r[j].len;
        }
        // whatever the plan left out of this part is what stays pageable
        size_t locked = 0;
        for (size_t j = 0; j < k && j < 2; j++) locked += r[j].len;
        *cold += size - locked;
    }
    *n_out = n;
    return s;
}

// Lock once per mapping, on the owner. A shared record is locked under
// g_weights_mu by the first instance that asks and stays locked until its
// last holder frees it; a later instance sees the flag in the record and
// never locks or unlocks on its own, so a failed or freed slot cannot drop
// the pages a live one relies on. Returns 1 when this call wired the
// weights, 0 when the owner already had, -1 on failure with errno preserved.
static int weights_lock(model_t *m, uint64_t *hot, uint64_t *cold) {
    model_t *owner = m->W ? &m->W->proto : m;
    int rc = 0;
    *hot = *cold = 0;
    if (m->W) pthread_mutex_lock(&g_weights_mu);
    if (!owner->weights_locked) {
        uint32_t n = 0, done = 0;
        struct model_lock_span *s = weights_lock_spans(owner, &n, hot, cold);
        int err = s ? 0 : ENOMEM;
        for (; s && done < n; done++) {
            size_t size;
            uint8_t *map = gguf_map_part(&owner->gf, s[done].part, &size);
            errno = 0;
            if (!plat_mlock(map + s[done].off, s[done].len)) {
                err = errno ? errno : ENOMEM;
                break;
            }
        }
        if (s && done == n && n) {
            owner->lock_spans = s;
            owner->n_lock_spans = n;
            owner->weights_locked = true;
            rc = 1;
        } else {
            weights_unlock(&owner->gf, s, done);
            free(s);
            if (!err) err = EINVAL;   // nothing lockable in the mapping
            rc = -1;
            errno = err;
        }
    }
    if (owner->weights_locked) m->weights_locked = true;
    if (m->W) pthread_mutex_unlock(&g_weights_mu);
    return rc;
}

// ---- R18.13: Linux post-bind PTE population (MADV_POPULATE_READ) -----------
//
// Linux's folio_check_references() reclaims unmapped clean file folios
// (referenced_ptes == 0) on the first inactive_file pass even with
// PG_referenced set. Faulting the host-used weight ranges into process page
// tables once at load keeps them tracked alongside llama.cpp's MAP_POPULATE,
// without faulting header-only opens, device-uploaded weights, or models that
// exceed the tighter of host MemAvailable and the cgroup memory limit.

typedef void (*pop_range_fn)(const void *addr, size_t len, void *ctx);

static void pop_emit(pop_range_fn fn, void *ctx, const void *addr, size_t len) {
    if (fn && addr && len) fn(addr, len, ctx);
}

static void pop_emit_tensor(pop_range_fn fn, void *ctx, const gguf_tensor *t) {
    if (t && t->data && t->nbytes > 0) pop_emit(fn, ctx, t->data, (size_t)t->nbytes);
}

static void pop_layer_mixer(pop_range_fn fn, void *ctx, const layer_t *ly) {
    const gpu_mixer_desc *rows = gpu_mixer_rows();
    for (int i = 0; i < GT_N_MIXER; i++) {
        const gguf_tensor *t = *(gguf_tensor *const *)((const char *)ly + rows[i].field);
        pop_emit_tensor(fn, ctx, t);
    }
}

static void pop_layer_ffn(pop_range_fn fn, void *ctx, const model_t *m,
                          const layer_t *ly, int l, bool skip_hot_vram) {
    if (!ly->is_moe) {
        pop_emit_tensor(fn, ctx, ly->w_gate);
        pop_emit_tensor(fn, ctx, ly->w_up);
        pop_emit_tensor(fn, ctx, ly->w_down);
        return;
    }
    pop_emit_tensor(fn, ctx, ly->ffn_gate_inp);
    pop_emit_tensor(fn, ctx, ly->ffn_gate_up_exps);
    bool hot_active = skip_hot_vram && m->moe_hot_n && l >= 0 && l < m->n_layer &&
                      m->moe_hot_n[l] > 0 && m->moe_hot_slot &&
                      ly->ffn_gate_exps && ly->ffn_gate_exps->data &&
                      ly->ffn_up_exps && ly->ffn_up_exps->data &&
                      ly->ffn_down_exps && ly->ffn_down_exps->data &&
                      ly->n_expert > 0;
    if (hot_active) {
        int nff = ly->n_ff_exp > 0 ? ly->n_ff_exp : m->n_ff_exp;
        size_t gs = (size_t)nff * ggml_row_size(ly->ffn_gate_exps->type, m->n_embd);
        size_t us = (size_t)nff * ggml_row_size(ly->ffn_up_exps->type, m->n_embd);
        size_t ds = (size_t)m->n_embd * ggml_row_size(ly->ffn_down_exps->type, nff);
        const int *slot = m->moe_hot_slot + (size_t)l * (size_t)m->n_expert;
        const uint8_t *g = ly->ffn_gate_exps->data;
        const uint8_t *u = ly->ffn_up_exps->data;
        const uint8_t *dn = ly->ffn_down_exps->data;
        for (int e = 0; e < ly->n_expert; e++) {
            if (slot[e] >= 0) continue;   // resident in VRAM hot bank
            if ((uint64_t)(e + 1) * gs <= ly->ffn_gate_exps->nbytes)
                pop_emit(fn, ctx, g + (size_t)e * gs, gs);
            if ((uint64_t)(e + 1) * us <= ly->ffn_up_exps->nbytes)
                pop_emit(fn, ctx, u + (size_t)e * us, us);
            if ((uint64_t)(e + 1) * ds <= ly->ffn_down_exps->nbytes)
                pop_emit(fn, ctx, dn + (size_t)e * ds, ds);
        }
    } else {
        pop_emit_tensor(fn, ctx, ly->ffn_gate_exps);
        pop_emit_tensor(fn, ctx, ly->ffn_up_exps);
        pop_emit_tensor(fn, ctx, ly->ffn_down_exps);
    }
    pop_emit_tensor(fn, ctx, ly->w_gate_shexp);
    pop_emit_tensor(fn, ctx, ly->w_up_shexp);
    pop_emit_tensor(fn, ctx, ly->w_down_shexp);
    pop_emit_tensor(fn, ctx, ly->ffn_gate_inp_shexp);
    if (ly->moe_split) {
        for (int e = 0; e < ly->n_expert; e++) {
            if (ly->moe_g) pop_emit_tensor(fn, ctx, ly->moe_g[e]);
            if (ly->moe_u) pop_emit_tensor(fn, ctx, ly->moe_u[e]);
            if (ly->moe_d) pop_emit_tensor(fn, ctx, ly->moe_d[e]);
        }
    }
    if (ly->moe_gemma) {
        pop_emit_tensor(fn, ctx, ly->w_gate);
        pop_emit_tensor(fn, ctx, ly->w_up);
        pop_emit_tensor(fn, ctx, ly->w_down);
    }
}

static void pop_each_range(const model_t *m, pop_range_fn fn, void *ctx) {
    if (!m || !fn || m->gf.header_only || !gguf_mapped_size(&m->gf)) return;
    if (m->ink2) {
        model_inkling2_each_host_range(m, fn, ctx);
        return;
    }
    if (!m->gpu) {
        // Pure CPU: populate every GGUF mapping part past its header prefix.
        uint32_t np = gguf_map_count(&m->gf);
        for (uint32_t i = 0; i < np; i++) {
            size_t sz = 0;
            const uint8_t *mp = gguf_map_part(&m->gf, i, &sz);
            size_t off = gguf_map_data_offset(&m->gf, i);
            if (mp && sz > off) pop_emit(fn, ctx, mp + off, sz - off);
        }
        return;
    }
    // Unified-memory GPU (Metal): device-resident, populate nothing on host.
    if (gpu_unified_memory()) return;

    // Discrete GPU (CUDA): complement of cuda_release_host_weights().
    // Full offload with no host experts yields 0 ranges; partial splits and
    // --cpu-moe populate only the tensors the host actually computes with.
    int gl = m->gpu_layers;
    if (gl < 0) gl = 0;
    if (gl > m->n_layer) gl = m->n_layer;
    for (int l = 0; m->layers && l < gl; l++) {
        const layer_t *ly = &m->layers[l];
        if (ly->is_moe && m->cpu_moe && m->moe_host && m->moe_host[l])
            pop_layer_ffn(fn, ctx, m, ly, l, true);
    }
    for (int l = gl; m->layers && l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        pop_layer_mixer(fn, ctx, ly);
        pop_layer_ffn(fn, ctx, m, ly, l, false);
    }
    if (gl < m->n_layer) {
        pop_emit_tensor(fn, ctx, m->output);
        if (gl == 0) pop_emit_tensor(fn, ctx, m->tok_embd);
        if (m->mtp_ready && m->layers) {
            const layer_t *mtp = &m->layers[m->n_layer];
            pop_layer_mixer(fn, ctx, mtp);
            pop_layer_ffn(fn, ctx, m, mtp, m->n_layer, false);
        }
    }
}

typedef struct {
    model_mem_range *out;
    size_t           max;
    size_t           n;
    uint64_t         total;
} pop_walk;

static void pop_collect_cb(const void *addr, size_t len, void *ctx) {
    pop_walk *w = ctx;
    if (w->out && w->n < w->max) w->out[w->n] = (model_mem_range){ addr, len };
    w->n++;
    w->total += (uint64_t)len;
}

bool model_populate_wanted(uint64_t host_bytes, uint64_t available,
                           bool locked, bool moe_prefetch, bool opt_out) {
    if (opt_out) return false;       // RUNNER_POPULATE=0 / off
    if (locked) return false;        // --mlock already faults and pins
    if (moe_prefetch) return false;  // oversubscribed MoE: expert path owns paging
    if (!host_bytes || !available) return false;
    return host_bytes <= available;
}

size_t model_populate_ranges(const model_t *m, model_mem_range *out,
                             size_t max, uint64_t *total_bytes) {
    if (total_bytes) *total_bytes = 0;
    pop_walk w = { out, max, 0, 0 };
    pop_each_range(m, pop_collect_cb, &w);
    if (total_bytes) *total_bytes = w.total;
    return w.n;
}

// Fixed-size active populated-file registry for non-shared models (such as
// inkling2_loop under --parallel N), protected by g_weights_mu. Zero heap
// allocations so populate never fails or leaks under OOM sweeps.
typedef struct {
    bool           in_use;
    const model_t *owner;
    uint64_t       fsize, fino;
    int64_t        fmtime, fctime;
} pop_file_entry;

enum { POP_FILE_CAP = 64 };
static pop_file_entry g_pop_files[POP_FILE_CAP];

static bool pop_file_exists_locked(const model_t *m) {
    if (!m->file_id_ok) return false;
    for (int i = 0; i < POP_FILE_CAP; i++) {
        if (!g_pop_files[i].in_use) continue;
        if (g_pop_files[i].fsize == m->file_size && g_pop_files[i].fino == m->file_ino &&
            g_pop_files[i].fmtime == m->file_mtime_ns && g_pop_files[i].fctime == m->file_ctime_ns)
            return true;
    }
    return false;
}

static bool pop_file_register_locked(const model_t *m) {
    if (!m->file_id_ok) return false;
    for (int i = 0; i < POP_FILE_CAP; i++) {
        if (!g_pop_files[i].in_use) {
            g_pop_files[i].in_use = true;
            g_pop_files[i].owner  = m;
            g_pop_files[i].fsize  = m->file_size;
            g_pop_files[i].fino   = m->file_ino;
            g_pop_files[i].fmtime = m->file_mtime_ns;
            g_pop_files[i].fctime = m->file_ctime_ns;
            return true;
        }
    }
    return false;
}

static void pop_file_unregister(model_t *m) {
    if (!m || !m->pop_registered) return;
    pthread_mutex_lock(&g_weights_mu);
    for (int i = 0; i < POP_FILE_CAP; i++) {
        if (g_pop_files[i].in_use && g_pop_files[i].owner == m) {
            g_pop_files[i].in_use = false;
            g_pop_files[i].owner  = NULL;
            break;
        }
    }
    m->pop_registered = false;
    pthread_mutex_unlock(&g_weights_mu);
}

typedef struct {
    model_pop_mode mode;
    uint64_t       mapped;
    uint64_t       lazy;
} pop_exec_ctx;

static void pop_exec_cb(const void *addr, size_t len, void *ctx) {
    pop_exec_ctx *e = ctx;
    if (e->mode == MODEL_POP_CACHED) {
        uint64_t mb = 0, lb = 0;
        if (plat_populate_cached_ro(addr, len, &mb, &lb)) {
            e->mapped += mb;
            e->lazy += lb;
        } else {
            e->lazy += (uint64_t)len;
        }
    } else {
        if (plat_populate_ro(addr, len))
            e->mapped += (uint64_t)len;
        else
            e->lazy += (uint64_t)len;
    }
}

model_pop_mode model_populate_mode_parse(const char *env) {
    if (!env || !*env) return MODEL_POP_CACHED;
    if (!strcmp(env, "0") || !strcmp(env, "off") || !strcmp(env, "false"))
        return MODEL_POP_OFF;
    if (!strcmp(env, "full"))
        return MODEL_POP_FULL;
    return MODEL_POP_CACHED;
}

static const char *pop_mode_name(model_pop_mode mode) {
    switch (mode) {
    case MODEL_POP_OFF:    return "off";
    case MODEL_POP_FULL:   return "full";
    case MODEL_POP_CACHED:
    default:               return "cached";
    }
}

static void fmt_pop_bytes(uint64_t b, char *out, size_t cap) {
    if (b == 0)
        snprintf(out, cap, "0 B");
    else if (b >= 1000000000ull)
        snprintf(out, cap, "%.2f GB", (double)b / 1e9);
    else if (b >= 1000000ull)
        snprintf(out, cap, "%.2f MB", (double)b / 1e6);
    else if (b >= 1000ull)
        snprintf(out, cap, "%.1f KB", (double)b / 1e3);
    else
        snprintf(out, cap, "%llu B", (unsigned long long)b);
}

size_t model_populate_format_line(char *buf, size_t cap,
                                  const model_populate_result *res) {
    if (!buf || !cap || !res) return 0;
    char mb[32], lb[32], lru[32];
    fmt_pop_bytes(res->mapped_bytes, mb, sizeof mb);
    fmt_pop_bytes(res->lazy_bytes, lb, sizeof lb);
    if (res->lru_mode && res->lru_mode[0])
        snprintf(lru, sizeof lru, " [%s]", res->lru_mode);
    else
        lru[0] = '\0';
    int w;
    if (res->skip_reason && res->skip_reason[0])
        w = snprintf(buf, cap, "populate: %s%s (%s), %s mapped, %s lazy (%.3f s)",
                     pop_mode_name(res->mode), lru, res->skip_reason, mb, lb, res->seconds);
    else
        w = snprintf(buf, cap, "populate: %s%s, %s mapped, %s lazy (%.3f s)",
                     pop_mode_name(res->mode), lru, mb, lb, res->seconds);
    if (w < 0) { buf[0] = '\0'; return 0; }
    return (size_t)w >= cap ? cap - 1 : (size_t)w;
}

static void emit_pop_line(const model_populate_result *res) {
    char line[256];
    if (model_populate_format_line(line, sizeof line, res) > 0)
        fprintf(stderr, "%s\n", line);
}

uint64_t model_populated_bytes(const model_t *m) {
    return m ? m->weights_populated_bytes : 0;
}

uint64_t model_populated_lazy_bytes(const model_t *m) {
    return m ? m->weights_lazy_bytes : 0;
}

uint64_t model_populate_weights(model_t *m, bool locked) {
    if (!m) return 0;
    m->weights_populated_bytes = 0;
    m->weights_lazy_bytes = 0;
    if (!plat_populate_available()) return 0;
    uint64_t total = 0;
    size_t n = model_populate_ranges(m, NULL, 0, &total);
    if (!n || locked || m->moe_prefetch) return 0;

    const char *lru = plat_linux_lru_mode();
    model_pop_mode mode = model_populate_mode_parse(getenv("RUNNER_POPULATE"));
    if (mode == MODEL_POP_OFF) {
        m->weights_lazy_bytes = total;
        model_populate_result res = { mode, 0, total, 0.0, NULL, lru };
        emit_pop_line(&res);
        return 0;
    }
    if (!model_populate_wanted(total, plat_ram_available_bytes(),
                               false, false, false)) {
        m->weights_lazy_bytes = total;
        model_populate_result res = {
            mode, 0, total, 0.0, "skipped: over RAM/cgroup budget", lru
        };
        emit_pop_line(&res);
        return 0;
    }
    if (mode == MODEL_POP_CACHED && !m->gf.mincore_safe) {
        // Kernel 134fca9063ad (can_do_mincore): never turn cached into a
        // silent full blocking read on a non-owned read-only file.
        m->weights_lazy_bytes = total;
        model_populate_result res = {
            mode, 0, total, 0.0,
            "skipped: file not owned or writable; mincore untrusted", lru
        };
        emit_pop_line(&res);
        return 0;
    }

    // Claim populate-once ownership across --parallel N slots (zero malloc).
    pthread_mutex_lock(&g_weights_mu);
    if (m->W) {
        if (m->W->proto.weights_populated) {
            pthread_mutex_unlock(&g_weights_mu);
            return 0;
        }
        m->W->proto.weights_populated = true;
    } else {
        if (m->weights_populated || pop_file_exists_locked(m)) {
            pthread_mutex_unlock(&g_weights_mu);
            return 0;
        }
        m->pop_registered = pop_file_register_locked(m);
        m->weights_populated = true;
    }
    pthread_mutex_unlock(&g_weights_mu);

    // Zero-allocation range walk: never calls malloc/free during load.
    double t0 = plat_now();
    pop_exec_ctx exec = { mode, 0, 0 };
    pop_each_range(m, pop_exec_cb, &exec);
    double dt = plat_now() - t0;
    m->weights_populated_bytes = exec.mapped;
    m->weights_lazy_bytes = exec.lazy;
    model_populate_result res = { mode, exec.mapped, exec.lazy, dt, NULL, lru };
    emit_pop_line(&res);
    return exec.mapped;
}

// ---------------------------------------------------- what a model owns
//
// R6.68.30: the buffers model.c allocates for a model and frees with a plain
// free(), by lifetime, as rows: each layer's (LAYER_OWNED), the shared weights
// half's (MODEL_WEIGHTS_OWNED, model_free_weights) and the per-instance
// runtime half's (MODEL_RUNTIME_OWNED, runtime_free). The release walks the
// rows, so a buffer is freed by adding its row; tests/test_owned_fields.py
// fails a build whose model.c fills a field from an allocator that no row and
// no named free releases (two leaked on every load until R6.68.23 for want of
// exactly that). What is released some other way (a cache the GPU may own, a
// state a backend may hold, the clef head, the lock spans, the mapping) is
// written out where it is released.
static const size_t LAYER_OWNED[] = {
    offsetof(layer_t, attn_norm_w), offsetof(layer_t, ffn_norm_w),
    offsetof(layer_t, attn_norm_b), offsetof(layer_t, ffn_norm_b), offsetof(layer_t, bq),
    offsetof(layer_t, bk), offsetof(layer_t, bv), offsetof(layer_t, bo),
    offsetof(layer_t, qnorm_w), offsetof(layer_t, knorm_w), offsetof(layer_t, q_a_norm_w),
    offsetof(layer_t, kv_a_norm_w), offsetof(layer_t, mla_kvb),
    offsetof(layer_t, post_attn_norm_w), offsetof(layer_t, post_ffn_norm_w),
    offsetof(layer_t, down_exps_scale), offsetof(layer_t, gate_inp_scale),
    offsetof(layer_t, attn_sinks), offsetof(layer_t, ffn_gate_inp_b),
    offsetof(layer_t, ffn_gate_exps_b), offsetof(layer_t, exp_probs_b),
    offsetof(layer_t, ffn_up_exps_b), offsetof(layer_t, ffn_down_exps_b),
    offsetof(layer_t, hc_attn_norm), offsetof(layer_t, hc_ffn_norm),
    offsetof(layer_t, ple4_norm_key), offsetof(layer_t, ple4_norm_query),
    offsetof(layer_t, ple4_norm_conv), offsetof(layer_t, ple4_conv_w),
    offsetof(layer_t, idx_qnorm), offsetof(layer_t, idx_knorm),
    offsetof(layer_t, ffn_pre_norm2_w), offsetof(layer_t, ffn_post_norm1_w),
    offsetof(layer_t, ffn_post_norm2_w), offsetof(layer_t, ssm_dt), offsetof(layer_t, ssm_a),
    offsetof(layer_t, ssm_norm_w), offsetof(layer_t, ssm_conv_w),
    offsetof(layer_t, ssm_conv1d_b), offsetof(layer_t, ssm_d), offsetof(layer_t, moe_g),
    offsetof(layer_t, moe_u), offsetof(layer_t, moe_d), offsetof(layer_t, ple_post_norm),
};
static const size_t MODEL_WEIGHTS_OWNED[] = {
    offsetof(model_t, l_head_kv), offsetof(model_t, l_head_dim), offsetof(model_t, l_rope_dim),
    offsetof(model_t, l_is_swa), offsetof(model_t, suppress), offsetof(model_t, kv_src),
    offsetof(model_t, l_no_attn), offsetof(model_t, l_no_ffn), offsetof(model_t, ple_proj_norm),
    offsetof(model_t, xielu_an), offsetof(model_t, xielu_ap), offsetof(model_t, xielu_b),
    offsetof(model_t, xielu_eps), offsetof(model_t, layers), offsetof(model_t, path),
    offsetof(model_t, fused_splits), offsetof(model_t, out_norm_w),
    offsetof(model_t, out_norm_b), offsetof(model_t, hc_head_norm),
    offsetof(model_t, mtp_enorm_w), offsetof(model_t, mtp_hnorm_w),
    offsetof(model_t, mtp_head_norm_w),
};
static const size_t MODEL_RUNTIME_OWNED[] = {
    offsetof(model_t, kv_off), offsetof(model_t, ple),
    offsetof(model_t, ple_tmp), offsetof(model_t, rope_inv_freq),
    offsetof(model_t, rope_inv_freq_local), offsetof(model_t, rope_freq_short),
    offsetof(model_t, rope_freq_long), offsetof(model_t, x), offsetof(model_t, xb),
    offsetof(model_t, xb2), offsetof(model_t, q), offsetof(model_t, x_hc),
    offsetof(model_t, hc_inject), offsetof(model_t, hc_mix_lo), offsetof(model_t, ple4_emb),
    offsetof(model_t, ple4_tmp), offsetof(model_t, ple4_conv_hist),
    offsetof(model_t, ple4_prev), offsetof(model_t, ple4_hist_snap),
    offsetof(model_t, ple4_hist_mark), offsetof(model_t, ple4_hist_keep),
    offsetof(model_t, ple4_fwd_snap),
    offsetof(model_t, ssm_conv_keep), offsetof(model_t, ssm_state_keep),
    offsetof(model_t, k_tmp), offsetof(model_t, v_tmp), offsetof(model_t, q_gate),
    offsetof(model_t, ssm_qkv), offsetof(model_t, ssm_z), offsetof(model_t, ssm_aux),
    offsetof(model_t, mla_scratch), offsetof(model_t, ssm_cw), offsetof(model_t, ssm_conv_snap),
    offsetof(model_t, ssm_state_snap), offsetof(model_t, ssm_conv_mark),
    offsetof(model_t, ssm_state_mark), offsetof(model_t, seq),
    offsetof(model_t, hb), offsetof(model_t, hb2),
    offsetof(model_t, att), offsetof(model_t, logits), offsetof(model_t, all_logits),
    offsetof(model_t, mtp_h), offsetof(model_t, mtp_tok), offsetof(model_t, mtp_pending),
    offsetof(model_t, mtp_cat), offsetof(model_t, mtp_logits), offsetof(model_t, mtp_hid),
    offsetof(model_t, mtp_hmix), offsetof(model_t, mtp_res), offsetof(model_t, shexp_in),
    offsetof(model_t, shexp_o), offsetof(model_t, shexp_g), offsetof(model_t, shexp_u),
    offsetof(model_t, moe_logits), offsetof(model_t, moe_sel_scores),
    offsetof(model_t, moe_group_score), offsetof(model_t, moe_gate), offsetof(model_t, moe_up),
    offsetof(model_t, moe_dexp), offsetof(model_t, moe_out), offsetof(model_t, gemma_scr),
    offsetof(model_t, moe_out_b), offsetof(model_t, moe_lat), offsetof(model_t, moe_dall),
    offsetof(model_t, moe_gath), offsetof(model_t, moe_gate_b), offsetof(model_t, moe_up_b),
    offsetof(model_t, moe_dexp_b), offsetof(model_t, moe_sel), offsetof(model_t, moe_selw),
    offsetof(model_t, moe_trace_norms), offsetof(model_t, moe_gidx), offsetof(model_t, moe_gw),
    offsetof(model_t, moe_probe_hist), offsetof(model_t, qsa_slot),
    offsetof(model_t, qsa_kraw), offsetof(model_t, qsa_kgrp), offsetof(model_t, qsa_q),
    offsetof(model_t, qsa_k), offsetof(model_t, qsa_score), offsetof(model_t, qsa_gap),
    offsetof(model_t, qsa_keep), offsetof(model_t, qsa_masked),
};

// Frees each row's pointer in `base` and clears it. The rows are fields of
// several pointer types (float *, int *, layer_t *, ...), so each slot is read
// and cleared as bytes: a load or store through a void * lvalue would access a
// float * object through a type it is not compatible with, which the aliasing
// rules this build optimizes under leave undefined.
static void free_owned(void *base, const size_t *rows, size_t n) {
    for (size_t i = 0; i < n; i++) {
        char *slot = (char *)base + rows[i];
        void *p;
        memcpy(&p, slot, sizeof p);
        free(p);
        memset(slot, 0, sizeof p);
    }
}

// The immutable half. Freed by the last holder, or directly by model_free for
// a load that failed before it could publish.
static void model_free_weights(model_t *m) {
    // partial load: n_layer is read from GGUF metadata long before m->layers
    // is allocated, so a load that fails in between (unsupported tensor
    // type, missing token_embd/output_norm, etc.) reaches here with
    // m->layers still NULL — guard against dereferencing it.
    for (int i = 0; m->layers && i < m->n_layer + 1; i++) {
        layer_t *l = &m->layers[i];
        free_owned(l, LAYER_OWNED, sizeof LAYER_OWNED / sizeof *LAYER_OWNED);
    }
    free_owned(m, MODEL_WEIGHTS_OWNED, sizeof MODEL_WEIGHTS_OWNED / sizeof *MODEL_WEIGHTS_OWNED);
    free(m->rec_slot); m->rec_slot = NULL;
    clef_head_free(m->clef);
    m->clef = NULL;
    // Unlock before unmapping, and only the ranges this mapping's owner
    // locked: with shared weights several model_t alias one map, and only the
    // record's proto (freed by the last holder) or an unshared model reaches
    // here.
    pop_file_unregister(m);
    m->weights_populated = false;
    m->weights_populated_bytes = 0;
    m->weights_lazy_bytes = 0;
    weights_unlock(&m->gf, m->lock_spans, m->n_lock_spans);
    free(m->lock_spans);
    m->lock_spans = NULL;
    m->n_lock_spans = 0;
    m->weights_locked = false;
    gguf_close(&m->gf);
}

static void mw_release(model_weights *w) {
    if (!w) return;
    pthread_mutex_lock(&g_weights_mu);
    bool last = --w->refs == 0;
    if (last)
        for (model_weights **pp = &g_weights; *pp; pp = &(*pp)->next)
            if (*pp == w) { *pp = w->next; break; }
    pthread_mutex_unlock(&g_weights_mu);
    if (last) {
        model_free_weights(&w->proto);
        free(w);
    }
}

// The placement a load takes when the request names none (R3.43a.2). A
// nemotron_h_moe file's router (a sigmoid with a selection bias) has no CUDA
// kernel, so the device cannot run its expert banks; --cpu-moe keeps them and
// their routing on the host and runs the rest on the device, at 1.56x the
// CPU's decode on Nemotron-3.5-Lightning-30B-A3B Q4_0. So on a CUDA build a
// GPU load of such a file takes that split by default, as if --cpu-moe had
// been given. --gpu off, an explicit --cpu-moe, or RUNNER_CPU_MOE_DEFAULT=0
// (which runs it on the CPU, the earlier default) take precedence. The copy
// lives for the call that reads it.
// Experts whose width varies by layer (layer_t.n_ff_exp, Nemotron 3.5 Bolt)
static bool moe_widths_vary(const model_t *m) {
    for (int l = 0; m->layers && l < m->n_layer; l++)
        if (m->layers[l].is_moe && m->layers[l].n_ff_exp > 0 &&
            m->layers[l].n_ff_exp != m->n_ff_exp)
            return true;
    return false;
}

bool model_moe_router_host_default(const model_t *m) {
    // A LatentMoE file (Super, Bolt), or one whose expert widths vary by
    // layer, is refused by cuda_admit whatever the placement, so it takes
    // none: the split's line would say what never runs.
    if (!m->nemotron_h || m->n_expert <= 0 || m->moe_latent != 0 ||
        moe_widths_vary(m) || model_moe_router_is_plain_any_norm(m))
        return false;
    const char *e = getenv("RUNNER_CPU_MOE_DEFAULT");
    return !(e && !strcmp(e, "0"));
}

static const model_params *model_default_placement(const model_t *m, const model_params *p) {
#ifdef RUNNER_GPU_CUDA
    static _Thread_local model_params pd;
    // the rule --info fit asks too (model_moe_router_host_default, R6.68.78)
    if (p->gpu_mode != GPU_OFF && !p->cpu_moe && model_moe_router_host_default(m)) {
        pd = *p;
        pd.cpu_moe = true;
        pd.cpu_moe_layers = CPU_MOE_ALL;
        fprintf(stderr, "gpu: nemotron_h_moe's router has no device kernel: its experts "
                "and their routing stay on the host and the device runs the rest "
                "(the --cpu-moe split; RUNNER_CPU_MOE_DEFAULT=0 runs it on the CPU)\n");
        return &pd;
    }
#else
    (void)m;
#endif
    return p;
}

// R22.11: the Qwen4 geometries whose CPU route is checked against the
// publisher's reference (replayed and free runs on code and chat texts up to
// the admitted context). A text export whose structure equals a row loads on
// the CPU route unasked; fine-tunes and quantized files of a checked model
// share its geometry. The trunk is compared, not the NextN/MTP head, so a file
// that drops the head matches too. The next checked model is one more row.
typedef struct {
    const char *name;
    int n_layer, full_attn_interval;              // the trunk; attention every interval-th block
    int n_embd, n_head, n_head_kv, head_dim;
    int n_expert, n_expert_used, n_ff_exp, n_ff_shexp;
    int index_heads, index_dim, qsa_ratio, qsa_top_k;
    int hc_count, hc_low_rank;
    int ssm_conv_kernel, ssm_inner, ssm_state, ssm_v_heads, ssm_groups;
    int n_vocab;
} qwen4_geometry;
static const qwen4_geometry QWEN4_CHECKED[] = {
    { "Qwen4-35B-A3B", 40, 4, 2048, 16, 2, 256, 256, 8, 512, 512, 4, 128, 4, 2048, 4, 256,
      4, 4096, 128, 32, 16, 248320 },
};

// RUNNER_TEST_QWEN4_CHECKED_TOY=1 (a test seam) also counts this row, the
// sparse toy fixture's geometry (make-test-qwen4exp.py with QWEN4EXP_TEST_FUSED=1),
// as checked, so a suite reaches the checked route's LOAD path: its guard must
// see every field it compares already set
static const qwen4_geometry QWEN4_TEST_TOY = {
    "the sparse toy fixture (RUNNER_TEST_QWEN4_CHECKED_TOY)", 4, 4, 32, 4, 2, 8, 8, 2, 16, 16, 2, 8, 4, 8, 4, 16,
    4, 32, 8, 4, 2, 259 };

static bool qwen4_geometry_equal(const model_t *m, const qwen4_geometry *q) {
    return m->n_layer == q->n_layer && m->full_attn_interval == q->full_attn_interval &&
            m->n_embd == q->n_embd && m->n_head == q->n_head && m->n_head_kv == q->n_head_kv &&
            m->head_dim == q->head_dim && m->n_expert == q->n_expert &&
            m->n_expert_used == q->n_expert_used && m->n_ff_exp == q->n_ff_exp &&
            m->n_ff_shexp == q->n_ff_shexp && m->qwen4_index_heads == q->index_heads &&
            m->qwen4_index_dim == q->index_dim && m->qsa_ratio == q->qsa_ratio &&
            m->qsa_budget == q->qsa_top_k && m->hc_count == q->hc_count &&
            m->hc_low_rank == q->hc_low_rank && m->ssm.conv_kernel == q->ssm_conv_kernel &&
            m->ssm.inner == q->ssm_inner && m->ssm.state == q->ssm_state &&
            m->ssm.v_heads == q->ssm_v_heads && m->ssm.groups == q->ssm_groups &&
            m->n_vocab == q->n_vocab;
}

const char *qwen4_checked_geometry(const model_t *m) {
    if (!m || !m->qwen4_text_export || !m->qsa) return NULL;
    for (size_t i = 0; i < sizeof QWEN4_CHECKED / sizeof QWEN4_CHECKED[0]; i++)
        if (qwen4_geometry_equal(m, &QWEN4_CHECKED[i])) return QWEN4_CHECKED[i].name;
    const char *seam = getenv("RUNNER_TEST_QWEN4_CHECKED_TOY");
    if (seam && strcmp(seam, "1") == 0 && qwen4_geometry_equal(m, &QWEN4_TEST_TOY))
        return QWEN4_TEST_TOY.name;
    return NULL;
}

// R22.11: a Qwen4 text export of a checked geometry runs on the CPU route
// unasked. Its device route is not checked yet, and neither is any other
// geometry on any route: those loads are refused, short of the developer switch
static bool qwen4_execution_allowed(const model_t *m, const model_params *p) {
    if (!m->qwen4_text_export) return true;
    const bool checked = qwen4_checked_geometry(m) != NULL;
    if (checked && !qsa_device_route_for(m, p->gpu_mode)) return true;
    if (qwen4_dev_switch_on()) return true;
    if (!checked)
        fprintf(stderr, "error: Qwen4 text export: this file's geometry is not one checked "
                "against the publisher's reference (checked: %s); "
                "RUNNER_ALLOW_UNVERIFIED_QWEN4=1 runs it for developer tests\n", QWEN4_CHECKED[0].name);
    else
        fprintf(stderr, "error: Qwen4 text export: the CPU route is checked against the "
                "publisher's reference, the device route not yet; run it with --gpu off "
                "(RUNNER_ALLOW_UNVERIFIED_QWEN4=1 opens the device route for developer tests)\n");
    return false;
}

static bool model_load_inner(model_t *m, const char *path, const model_params *p) {
    uint64_t size = 0, ino = 0;
    int64_t  mtime = 0, ctime = 0;
    bool id_ok = model_file_identity(path, "host weights", &size, &ino,
                                     &mtime, &ctime);
    // Standard split names are the only multi-part layout gguf_open accepts.
    // One part's stat tuple cannot key buffers derived from every part.
    if (path_looks_like_split_part(path)) id_ok = false;

    // The lock is held across the whole bind, so two slots racing on one file
    // cannot both pay for the parse — the same reason cuda.c holds its
    // registry lock across the upload. It serializes concurrent *loads*, which
    // is all it can block: the server loads slots in sequence, and swap and
    // draft loads already hold their own locks.
    pthread_mutex_lock(&g_weights_mu);
    model_weights *w = id_ok ? mw_find(path, p, size, ino, mtime, ctime) : NULL;
    if (w) {
        if (!qwen4_execution_allowed(&w->proto, p)) {
            pthread_mutex_unlock(&g_weights_mu);
            return false;
        }
        w->refs++;
        *m = w->proto;      // scalars, plus aliases into the shared buffers
        m->W = w;
    } else {
        if (!model_bind_weights(m, path, p)) {
            pthread_mutex_unlock(&g_weights_mu);
            return false;
        }
        // A file that cannot be stat'd cannot be keyed, so it is loaded
        // privately rather than shared under an identity nothing can confirm.
        // Same if the record itself cannot be allocated: sharing is an
        // optimization and must never be the reason a load fails.
        // an inkling2_loop instance holds its engine's mutable caches: it is loaded per instance, never shared
        if (id_ok && !m->ink2 && (w = calloc(1, sizeof(*w))) != NULL) {
            w->refs       = 1;
            w->proto      = *m;   // the per-instance fields are all still zero
            w->fsize      = size;
            w->fino       = ino;
            w->fmtime     = mtime;
            w->fctime     = ctime;
            w->want_kv_q8 = p->kv_q8;
            w->want_kv_fp4 = p->kv_fp4;
            w->want_kv_split = p->kv_split;
            w->gpu_mode   = p->gpu_mode;
            w->next       = g_weights;
            g_weights     = w;
            m->W          = w;
        }
    }
    pthread_mutex_unlock(&g_weights_mu);
    if (m->ink2) return model_inkling2_runtime(m, p);
    return model_alloc_runtime(m, model_default_placement(m, p));
}

// Say so at load time when the weights cannot fit in what the machine has
// left, because every signal downstream stays green while they page: the tok/s
// counter, /health and --caps all look fine while a five-token reply takes a
// minute. Reported from a 16 GB Mac where a 1.2k-token prompt returned nothing
// in 300 s at 0% CPU. Advisory only -- the load continues either way, since
// the estimate can be wrong and a model that fits today may not fit at noon.
// Expert prefetch hands routed experts to the OS as whole blocks instead of
// letting them arrive as ~16 KB fault-by-fault reads. The default is decided
// PER MACHINE CLASS, because that is what the measurements decided:
//
// - Apple Silicon, weights over available RAM: ON. Two machines agree —
//   interleaved A/B measured decode 1.37 -> 1.96 tok/s (1.43x) on an 8 GB M1
//   at ~4x oversubscription, and 2.68 -> 3.37 (1.26x, arms fully disjoint
//   across three interleaved rounds) on a 16 GB M2 Pro at ~3.2x.
// - Everywhere else: OFF. On Linux with XFS at 425 MB/s the same feature
//   measured nothing at any oversubscription from 1.35x to 3.36x, against a
//   RAM cap verified to hold, replicated. The M2 Pro ran at HIGHER
//   oversubscription than that null, so the differentiator is fault cost on
//   the storage class, not the oversubscription ratio: many small synchronous
//   faults are expensive on Apple NVMe via mmap and absorbed on fast direct
//   storage. A win on one storage class does not set another's default.
//
// Precedence: --moe-prefetch flag, then RUNNER_MOE_PREFETCH env, then the
// per-class default above. The flag exists because env-only opt-in dies on
// GUI relaunch: a process a login LaunchAgent starts runs with launchd's
// environment, and a measured win that evaporates on reboot reads as a
// regression (workmac deployment report, 2026-08-07).
static bool moe_prefetch_default(const model_t *m, int flag) {
    if (flag > 0) return true;
    if (flag < 0) return false;
    const char *e = getenv("RUNNER_MOE_PREFETCH");
    if (e && *e) return strcmp(e, "0") && strcmp(e, "off");
#if defined(__APPLE__) && defined(__aarch64__)
    uint64_t need = gguf_mapped_size(&m->gf), have = plat_ram_available_bytes();
    return need && have && need > have;
#else
    // Windows gained a working prefetch primitive on 2026-08-07
    // (PrefetchVirtualMemory; it was a no-op before). That makes the feature
    // AVAILABLE there, not on: no Windows A/B has been run yet, and the whole
    // reason this default is per-class is that a win on one class does not
    // transfer to another. `--moe-prefetch on` is how you opt in and how the
    // A/B gets run.
    (void)m;
    return false;
#endif
}

static void warn_if_it_will_not_stay_resident(const model_t *m, bool locked) {
    char msg[512];
    // The gemma-4 E-series per-layer token embedding is gathered one row per
    // token, never streamed: 2.31 GB of the 5.15 GB E4B QAT file, of which a
    // run touches a few KB per distinct token. Counting it called a model
    // that decodes at 8 tok/s on an 8 GB M1 one that would page every token.
    uint64_t gathered = m->ple_tok_embd ? m->ple_tok_embd->nbytes : 0;
    uint64_t mapped = gguf_mapped_size(&m->gf), hot = model_hot_set_bytes(m);
    if (gathered < mapped) {
        mapped -= gathered;
        if (hot > gathered) hot -= gathered;
    }
    if (model_residency_warning(mapped, hot,
                                plat_ram_available_bytes(), locked,
                                msg, sizeof(msg)))
        fprintf(stderr, "%s\n", msg);
}

void model_sampling_file(gguf_file *gf, sampler_file *out) {
    memset(out, 0, sizeof *out);
    if (!gf) return;
    gguf_kv *kv;
    if ((kv = gguf_get(gf, "general.sampling.temp")) != NULL) {
        float v = gguf_get_f32(gf, "general.sampling.temp", -1.0f);
        if (v >= 0.0f && v <= 10.0f) { out->has_temp = true; out->temp = v; }
    }
    if ((kv = gguf_get(gf, "general.sampling.top_p")) != NULL) {
        float v = gguf_get_f32(gf, "general.sampling.top_p", -1.0f);
        if (v > 0.0f && v <= 1.0f) { out->has_top_p = true; out->top_p = v; }
    }
    if ((kv = gguf_get(gf, "general.sampling.min_p")) != NULL) {
        float v = gguf_get_f32(gf, "general.sampling.min_p", -1.0f);
        if (v >= 0.0f && v <= 1.0f) { out->has_min_p = true; out->min_p = v; }
    }
    if ((kv = gguf_get(gf, "general.sampling.top_k")) != NULL) {
        float v = gguf_get_f32(gf, "general.sampling.top_k", -1.0f);
        if (v >= 0.0f && v <= 1e6f && v == (float)(int)v) {
            out->has_top_k = true; out->top_k = (int)v;
        }
    }
}

// RUNNER_DEBUG_VRAM: the geometry this load laid out, from the model it built,
// in the shape of the fit's line (model_fit_print_geometry): the trunk, the
// NextN/MTP block bound, the KV bytes a token costs (every layer that owns its
// rows, and the bound block's), the sliding layers and their window, and the
// layers whose recurrent state a device charges (cuda.c's own count).
static void model_debug_geometry(const model_t *m) {
    if (!getenv("RUNNER_DEBUG_VRAM")) return;
    size_t kv = 0;
    for (int l = 0; l < m->n_layer; l++)
        if (model_kv_owner(m, l) == l) kv += model_kv_row_bytes_sum(m, l);
    if (m->mtp_ready) kv += model_kv_row_bytes_sum(m, m->n_layer);
    int n_swa = 0;
    for (int l = 0; m->swa_window > 0 && m->l_is_swa && l < m->n_layer; l++)
        n_swa += m->l_is_swa[l];
    bool device_rec = m->qwen35 || m->granite_hybrid || m->nemotron_h;
    fprintf(stderr, "load: (geometry: layers %d, mtp %d, kv %zu per token as %s, "
            "sliding %d at window %d, recurrent %zu)\n",
            model_layer_count(m), m->mtp_ready ? 1 : 0, kv, model_kv_name(m),
            n_swa, n_swa ? m->swa_window : 0, device_rec ? model_rec_count(m) : (size_t)0);
}

bool model_load(model_t *m, const char *path, const model_params *p) {
    if (!m) return false;
    memset(m, 0, sizeof(*m));
    // the f16 table every forward reads the KV cache through (fp16.h); the
    // load owns it, so no caller can run a model on a table of zeros
    f16_init();
    if (!path || !p) return false;
    m->kv_tap = p->kv_tap;   // R6.161.1 test seam, NULL unless a harness set it
    if (!model_load_inner(m, path, p) ||
        (p->lora_path && !model_lora_load(m, p->lora_path, p->lora_scale))) {
        model_free(m);
        return false;
    }
    model_debug_geometry(m);
    // R3.60: this model's own route, read now (its load-time facts, the
    // switches), after a shared load copied the prototype's cache and seam
    m->route_known = false;
    m->route_epoch = 0;
    m->test_route_flip_at = -1;
    {
        const char *f = getenv("RUNNER_TEST_ROUTE_FLIP_AT");
        if (f && *f) m->test_route_flip_at = atoi(f);
    }
    (void)model_route_hash(m);
    if (p->mlock && gguf_mapped_size(&m->gf)) {
        uint64_t hot = 0, cold = 0;
        int rc = weights_lock(m, &hot, &cold);
        int err = errno;
        if (rc > 0 && cold)
            fprintf(stderr, "mlock: %.2f GB of weights wired into RAM; the %.2f GB "
                    "row-gathered table stays pageable\n", (double)hot / 1e9,
                    (double)cold / 1e9);
        else if (rc > 0)
            fprintf(stderr, "mlock: %.2f GB of weights wired into RAM\n",
                    (double)hot / 1e9);
        else if (rc < 0)
            // Not fatal, and not silent. A refusal here usually means the
            // process cannot raise its locked-memory limit (RLIMIT_MEMLOCK),
            // which is the common case on a stock Linux box.
            fprintf(stderr,
                    "warning: --mlock could not wire %.2f GB (%s); continuing"
                    " without it, so the weights can still be evicted\n",
                    (double)hot / 1e9, strerror(err));
        // rc == 0: another instance sharing these weights already wired them
    }
    bool locked = m->weights_locked;
    warn_if_it_will_not_stay_resident(m, locked);
    m->moe_prefetch = m->n_expert > 0 && !locked &&
                      moe_prefetch_default(m, p->moe_prefetch);
    // Refuse to announce a prefetch the platform cannot perform. Without this
    // an A/B on such a machine compares the feature against itself and comes
    // back flat, which reads exactly like an honest negative result — the
    // same trap as a CPU-vs-CPU identity check that "passes".
    if (m->moe_prefetch && !plat_willneed_available()) {
        m->moe_prefetch = false;
        fprintf(stderr, "moe: expert prefetch requested but this platform has "
                "no prefetch primitive (Windows needs 8 or newer); running "
                "without it\n");
    }
    if (m->moe_prefetch)
        fprintf(stderr, "moe: prefetching routed experts as whole blocks "
                "(--moe-prefetch off disables)\n");
    // R18.13: on Linux, prefault host-used weight ranges into process PTEs
    // (MADV_POPULATE_READ) so the kernel's LRU tracks them as mapped rather
    // than evicting them on the first inactive_file reclaim pass. Skips
    // header-only opens, device-uploaded weights, oversubscribed/cgroup-tight
    // loads, and repeat --parallel slots. Opt out with RUNNER_POPULATE=0.
    (void)model_populate_weights(m, locked);
    return true;
}

// ---------------------------------------------------------- hybrid SSM admission
//
// Bind one Nemotron-H block. Each block is EXACTLY ONE of {SSM, attention,
// MLP} (mutually exclusive), typed off head_count_kv / feed_forward_length,
// with a single pre-norm (attn_norm) and a single residual add. Fail closed on
// any missing or mis-dimensioned tensor (the hostile-GGUF discipline).
static bool nemotron_bind_layer(model_t *m, gguf_file *g, layer_t *l, int i) {
    bool ok = true;
    gguf_tensor *an = need_tensor(g, "blk.%d.attn_norm.weight", i, &ok);
    if (!ok) return false;
    l->attn_norm_w = tensor_to_f32(an, m->n_embd, &ok);
    if (!ok) return false;
    l->out_scale = 1.0f;
    int kv = m->l_head_kv[i];
    char ffkey[64];
    meta_key(ffkey, sizeof ffkey, gguf_get_str(g, "general.architecture", "nemotron_h"),
             "feed_forward_length");
    int ff = (int)gguf_get_u32_idx(g, ffkey, (uint64_t)i, 0);
    if (layer_is_recurrent(m, g, i)) {
        // ---- recurrent (Mamba-2) block: mixer only, no FFN ----
        l->recurrent = true;
        l->skip_ffn  = true;
        int nh = m->ssm.v_heads, ds = m->ssm.state, ng = m->ssm.groups;
        int inner = m->ssm.inner;
        int conv_dim  = inner + 2 * ng * ds;
        int d_in_proj = 2 * inner + 2 * ng * ds + nh;
        l->ssm_in   = need_tensor(g, "blk.%d.ssm_in.weight", i, &ok);
        l->ssm_conv = need_tensor(g, "blk.%d.ssm_conv1d.weight", i, &ok);
        gguf_tensor *sconvb = need_tensor(g, "blk.%d.ssm_conv1d.bias", i, &ok);
        gguf_tensor *sdtb   = need_tensor(g, "blk.%d.ssm_dt.bias", i, &ok);
        gguf_tensor *sa     = need_tensor(g, "blk.%d.ssm_a", i, &ok);
        gguf_tensor *sd     = need_tensor(g, "blk.%d.ssm_d", i, &ok);
        gguf_tensor *sn     = need_tensor(g, "blk.%d.ssm_norm.weight", i, &ok);
        l->ssm_out  = need_tensor(g, "blk.%d.ssm_out.weight", i, &ok);
        if (!ok) return false;
        // ssm_norm is [d_inner/n_group, n_group] here (granite's is 1 group);
        // both flatten to `inner` contiguous floats the grouped RMS norm reads,
        // group g's weights at offset g*(inner/n_group).
        if (!check_shape(l->ssm_in, m->n_embd, d_in_proj, "ssm_in", i) ||
            !check_shape(l->ssm_conv, m->ssm.conv_kernel, conv_dim, "ssm_conv1d", i) ||
            !check_shape(sconvb, conv_dim, 1, "ssm_conv1d.bias", i) ||
            !check_shape(sdtb, nh, 1, "ssm_dt.bias", i) ||
            !check_shape(sa, 1, nh, "ssm_a", i) ||
            !check_shape(sd, 1, nh, "ssm_d", i) ||
            !check_shape(sn, inner / ng, ng, "ssm_norm", i) ||
            !check_shape(l->ssm_out, inner, m->n_embd, "ssm_out", i))
            return false;
        l->ssm_conv1d_b = tensor_to_f32(sconvb, conv_dim, &ok);
        l->ssm_dt       = tensor_to_f32(sdtb, nh, &ok);
        l->ssm_a        = tensor_to_f32(sa, nh, &ok);
        l->ssm_d        = tensor_to_f32(sd, nh, &ok);
        l->ssm_norm_w   = tensor_to_f32(sn, inner, &ok);
        if (!ok) return false;
        l->n_ff = m->n_ff;   // unused (skip_ffn); kept in-range for any bound
    } else if (kv > 0) {
        // ---- attention block: mixer only, no FFN. NoPE, no biases, no qk-norm ----
        l->skip_ffn = true;
        int hd = m->head_dim;
        l->wq = need_tensor(g, "blk.%d.attn_q.weight", i, &ok);
        l->wk = need_tensor(g, "blk.%d.attn_k.weight", i, &ok);
        l->wv = need_tensor(g, "blk.%d.attn_v.weight", i, &ok);
        l->wo = need_tensor(g, "blk.%d.attn_output.weight", i, &ok);
        if (!ok) return false;
        if (!check_shape(l->wq, m->n_embd, m->n_head * hd, "attn_q", i) ||
            !check_shape(l->wk, m->n_embd, kv * hd, "attn_k", i) ||
            !check_shape(l->wv, m->n_embd, kv * hd, "attn_v", i) ||
            !check_shape(l->wo, m->n_head * hd, m->n_embd, "attn_output", i))
            return false;
        l->n_ff = m->n_ff;   // unused (skip_ffn)
    } else {
        // ---- MLP block: no mixer. Dense gate-less squared-ReLU FFN, or — for
        //      nemotron_h_moe — a gate-less squared-ReLU MoE (router + routed
        //      experts + an always-on gate-less shared expert). ----
        l->skip_mixer = true;
        l->n_ff = ff;
        // The block's single pre-norm doubles as the FFN input norm. Convert a
        // SEPARATE copy (not an alias of attn_norm_w): model_free_weights frees
        // both fields, so sharing one pointer would double-free.
        l->ffn_norm_w = tensor_to_f32(an, m->n_embd, &ok);
        if (!ok) return false;
        if (m->n_expert > 0) {
            l->is_moe = true;
            // this block's expert width: Bolt's per-layer array, or the one
            // width every block shares (bind_meta_nemotron_h checked both)
            char efkey[64];
            meta_key(efkey, sizeof efkey, gguf_get_str(g, "general.architecture", "nemotron_h"),
                     "expert_feed_forward_length");
            l->n_ff_exp = (int)gguf_get_u32_idx(g, efkey, (uint64_t)i,
                                                (uint32_t)m->n_ff_exp);
            if (l->n_ff_exp <= 0 || l->n_ff_exp > m->n_ff_exp) {
                bind_err(m, "error: blk.%d expert width %d is outside [1, %d]\n",
                         i, l->n_ff_exp, m->n_ff_exp);
                return false;
            }
            l->ffn_gate_inp  = need_tensor(g, "blk.%d.ffn_gate_inp.weight", i, &ok);
            l->ffn_up_exps   = need_tensor(g, "blk.%d.ffn_up_exps.weight", i, &ok);
            l->ffn_down_exps = need_tensor(g, "blk.%d.ffn_down_exps.weight", i, &ok);
            if (!ok) return false;
            // Match the generic MoE binding: the router is this layer's source
            // of truth after --prune-experts shortens one layer independently.
            // Model metadata remains the upper bound and sizes shared scratch;
            // CUDA separately names and refuses non-uniform layer counts.
            if ((int64_t)l->ffn_gate_inp->ne[0] != m->n_embd) {
                bind_err(m, "error: blk.%d ffn_gate_inp has ne[0]=%lld, "
                         "expected %d\n", i,
                         (long long)l->ffn_gate_inp->ne[0], m->n_embd);
                return false;
            }
            l->n_expert = (int)l->ffn_gate_inp->ne[1];
            if (!declared_layer_experts_ok(g, i, l->n_expert)) return false;
            if (l->n_expert < m->n_expert_used || l->n_expert > m->n_expert) {
                bind_err(m, "error: blk.%d declares %d experts via "
                         "ffn_gate_inp, outside [n_expert_used=%d, "
                         "expert_count=%d]\n", i, l->n_expert,
                         m->n_expert_used, m->n_expert);
                return false;
            }
            // LatentMoE: both projections or neither, at the declared width.
            // A half pair, or a pair the metadata does not declare, would run
            // the experts at a width no tensor states.
            int ed = m->moe_latent > 0 ? m->moe_latent : m->n_embd;
            l->ffn_latent_down = opt_tensor(g, "blk.%d.ffn_latent_down.weight", i);
            l->ffn_latent_up   = opt_tensor(g, "blk.%d.ffn_latent_up.weight", i);
            if ((m->moe_latent > 0) != (l->ffn_latent_down != NULL) ||
                (m->moe_latent > 0) != (l->ffn_latent_up != NULL)) {
                bind_err(m, "error: blk.%d has %s ffn_latent_down and %s "
                         "ffn_latent_up, but moe_latent_size is %d\n", i,
                         l->ffn_latent_down ? "an" : "no",
                         l->ffn_latent_up ? "an" : "no", m->moe_latent);
                return false;
            }
            if (!check_shape(l->ffn_latent_down, m->n_embd, ed, "ffn_latent_down", i) ||
                !check_shape(l->ffn_latent_up, ed, m->n_embd, "ffn_latent_up", i))
                return false;
            // Nemotron's routed experts have no gate stack: up/down alone must
            // agree exactly with the layer-local router count. Selection bias
            // has two live GGUF spellings and is indexed by that same count.
            if (!check_shape3(l->ffn_up_exps, ed, l->n_ff_exp,
                              l->n_expert, "ffn_up_exps", i) ||
                !check_shape3(l->ffn_down_exps, l->n_ff_exp, ed,
                              l->n_expert, "ffn_down_exps", i))
                return false;
            gguf_tensor *epb = opt_tensor(g, "blk.%d.exp_probs_b.weight", i);
            if (!epb) epb = opt_tensor(g, "blk.%d.exp_probs_b.bias", i);
            l->exp_probs_b = tensor_to_f32(epb, l->n_expert, &ok);
            if (!ok) return false;
            if (m->n_ff_shexp > 0) {
                l->w_up_shexp   = need_tensor(g, "blk.%d.ffn_up_shexp.weight", i, &ok);
                l->w_down_shexp = need_tensor(g, "blk.%d.ffn_down_shexp.weight", i, &ok);
                if (!ok) return false;
                if (!check_shape(l->w_up_shexp, m->n_embd, m->n_ff_shexp,
                                 "ffn_up_shexp", i) ||
                    !check_shape(l->w_down_shexp, m->n_ff_shexp, m->n_embd,
                                 "ffn_down_shexp", i))
                    return false;
            }
        } else {
            l->w_gate = NULL;
            l->w_up   = need_tensor(g, "blk.%d.ffn_up.weight", i, &ok);
            l->w_down = need_tensor(g, "blk.%d.ffn_down.weight", i, &ok);
            if (!ok) return false;
            if (l->n_ff <= 0 || l->n_ff > m->n_ff ||
                !check_shape(l->w_up, m->n_embd, l->n_ff, "ffn_up", i) ||
                !check_shape(l->w_down, l->n_ff, m->n_embd, "ffn_down", i))
                return false;
        }
    }
    return true;
}


// The opt-in agent profile: atomic and fail-closed once any of its keys is
// present.
static bool bind_agent_profile(model_t *m, gguf_file *g) {
    // A profile is opt-in metadata: legacy/dense GGUFs remain admitted exactly
    // as before. Once any profile key is present, however, the contract is
    // atomic and fail-closed. Validated first in the plan (model_plan), so
    // --info fit refuses what the load refuses, and before the load allocates
    // its path, state or tensors.
    static const char *const profile_keys[] = {
        "gridcore.agent.protocol_version", "gridcore.agent.tokenizer_version",
        "gridcore.agent.schema_id", "gridcore.agent.schema_digest",
        "gridcore.agent.required_features",
    };
    bool profile = false;
    for (size_t i = 0; i < sizeof(profile_keys) / sizeof(*profile_keys); i++)
        profile |= gguf_get(g, profile_keys[i]) != NULL;
    if (profile) {
        gguf_kv *pv = gguf_get(g, profile_keys[0]);
        gguf_kv *tv = gguf_get(g, profile_keys[1]);
        gguf_kv *rf = gguf_get(g, profile_keys[4]);
        const char *sid = gguf_get_str(g, profile_keys[2], NULL);
        const char *dig = gguf_get_str(g, profile_keys[3], NULL);
        uint32_t protocol = gguf_get_u32(g, profile_keys[0], 0);
        uint32_t tokenizer_id = gguf_get_u32(g, profile_keys[1], 0);
        if (!profile_integer(pv) || !profile_integer(tv) ||
            !sid || !*sid || !dig || strlen(dig) != 64 ||
            !rf || rf->type != GGUF_T_ARR || rf->arr_type != GGUF_T_STR) {
            bind_err(m, "error: invalid gridcore agent profile metadata\n");
            return false;
        }
        for (int i = 0; i < 64; i++)
            if (!((dig[i] >= '0' && dig[i] <= '9') ||
                  (dig[i] >= 'a' && dig[i] <= 'f'))) {
                bind_err(m, "error: invalid gridcore agent schema digest\n");
                return false;
            }
        if (protocol != 1) {
            bind_err(m, "error: unsupported gridcore agent protocol version %u\n",
                     protocol);
            return false;
        }
        if (tokenizer_id != 1) {
            bind_err(m, "error: unsupported gridcore agent tokenizer version %u\n",
                     tokenizer_id);
            return false;
        }
        static const char *const features[] = {
            "dense", "json_schema", "continuous_batching", "prefix_cache",
            "spec_decode",
        };
        for (uint64_t i = 0; i < rf->arr_n; i++) {
            const char *want = rf->arr_str[i].s;
            bool known = false;
            for (size_t j = 0; j < sizeof(features) / sizeof(*features); j++)
                if (!strcmp(want, features[j])) { known = true; break; }
            // Named-but-unimplemented features get their own reason: a profile
            // that REQUIRES multi-token-prediction consumption is asking for a
            // verifier this build does not have, which is different from an
            // unrecognized string and must not read as a typo.
            if (!strcmp(want, "mtp")) {
                bind_err(m, "error: this profile requires MTP consumption, "
                         "which this build does not implement (MTP tensors are "
                         "admitted as training-only; see docs)\n");
                return false;
            }
            if (!known) {
                bind_err(m, "error: unsupported required agent feature '%s'\n", want);
                return false;
            }
        }
        m->agent_profile = true;
        m->agent_protocol_version = protocol;
        m->agent_tokenizer_version = tokenizer_id;
        m->agent_schema_id = sid;
        m->agent_schema_digest = dig;
        m->agent_required_features = rf->arr_str;
        m->n_agent_required_features = rf->arr_n;
    }
    return true;
}

// Admission by architecture: refused families, the allowlist and the
// experimental override.
static bool bind_admit_architecture(model_t *m, const char *arch) {
    // m->arch is what every message below prints; m->ad is what the rules
    // read, the architecture's row, looked up here once (arch.h).
    meta_printable(m->arch, sizeof(m->arch), arch);
    m->ad = arch_find(arch);
    // architectures whose weights load fine llama-style but whose math is
    // silently wrong without arch-specific handling (scalar multipliers,
    // logit softcapping): refuse instead of generating plausible gibberish
    if (m->ad->refused) {
        bind_err(m, "error: unsupported architecture '%s' — %s\n", m->arch, m->ad->refused);
        return false;
    }
    if (m->ad->id == ARCH_UNKNOWN) {
        // Admission is an allowlist: tensor-name compatibility is not proof of
        // mathematical compatibility (Q/K layout, norms, rope, activations,
        // softcapping all vary per family). Running an unknown architecture
        // through llama-style math produces plausible-looking WRONG output —
        // worse than a clear refusal, especially under an agent. Experimental
        // llama-style loading stays available behind an explicit opt-in that
        // is never represented as supported.
        if (!getenv("RUNNER_ALLOW_UNKNOWN_ARCH")) {
            bind_err(m, "error: unsupported architecture '%s' — refusing "
                    "to run it through llama-style math (set "
                    "RUNNER_ALLOW_UNKNOWN_ARCH=1 to try anyway, EXPERIMENTAL: "
                    "output may be silently wrong)\n", m->arch);
            return false;
        }
        bind_note(m, "warning: architecture '%s' is UNSUPPORTED; "
                "RUNNER_ALLOW_UNKNOWN_ARCH is set — attempting llama-style "
                "load, output may be silently wrong\n", m->arch);
    }
    if (m->ad->pending)
        bind_note(m, "note: architecture '%s' is not admitted yet: %s\n", m->arch, m->ad->pending);
    return true;
}

// Prism ML's ternary Bonsai files (prism-ml/Ternary-Bonsai-2-*-gguf) store
// every weight matrix in a Hadamard-rotated basis and declare it in
// `prism.hadamard.*`: the runtime must multiply each listed matrix's input by
// a sign vector and a blockwise Walsh-Hadamard transform, and invert it on
// the embedding rows. Their Q2_0 packing is an ordinary type this build reads
// and their architecture (qwen35) is admitted, so without this refusal the
// file loaded and answered with garbage at exit 0 (measured 2026-10-29 on
// Ternary-Bonsai-2-2B-Q2_0.gguf). Any key under the prefix refuses the file:
// a rotation this build does not apply is never ignored.
static bool bind_refuse_rotated_basis(model_t *m, gguf_file *g) {
    for (uint64_t i = 0; i < g->n_kv; i++) {
        if (strncmp(g->kv[i].key, "prism.hadamard.", 15) != 0) continue;
        bind_err(m, "error: this '%s' file stores its weights in a "
                "Hadamard-rotated basis (GGUF key %s, Prism ML's ternary "
                "Bonsai format) and needs the matching activation rotation at "
                "run time, which this build does not apply; it would load and "
                "answer with garbage, so it is refused\n", m->arch,
                g->kv[i].key);
        return false;
    }
    return true;
}

// The geometry and numerics every architecture shares, with their defaults and
// bounds.
static bool bind_hparams(model_t *m, gguf_file *g, const char *arch, bool hybrid_typed) {
    char key[128];
    m->n_layer     = (int)gguf_get_u32(g, AK("block_count"), 0);
    // Bounded HERE, not at the general geometry gate below: the architecture
    // blocks between the two allocate n_layer-length arrays (SWA patterns,
    // per-layer head geometry, the xIELU parameters), so the gate is too late
    // to keep a hostile count out of a size. Read as a u32 into an int, 2^31
    // arrives negative and calloc(negative, ...) asked for ~2^64 bytes — the
    // load then failed with no message at all.
    if (m->n_layer < 1 || m->n_layer > 100000) {
        bind_err(m, "error: '%s' declares an unusable block_count (%u)\n",
                arch, gguf_get_u32(g, AK("block_count"), 0));
        return false;
    }
    // "every layer owns its KV" is the default; only gemma4 E-series lowers it
    m->kv_from_start = m->n_layer;
    m->n_embd      = (int)gguf_get_u32(g, AK("embedding_length"), 0);
    // attention.head_count: a scalar in every export, or the per-layer
    // array llama.cpp's own Nemotron-51B ("deci") files use, where a 0
    // entry means "this block has no attention" (--remove-sublayer writes
    // exactly that). The heads are one width everywhere else: a non-zero
    // entry that differs from the rest is a geometry this engine has never
    // run and is refused, not averaged.
    m->n_head = (int)gguf_get_u32(g, AK("attention.head_count"), 0);
    {
        gguf_kv *hc = gguf_get(g, AK("attention.head_count"));
        if (hc && hc->type == GGUF_T_ARR) {
            if (hc->arr_n != (uint64_t)m->n_layer) {
                bind_err(m, "error: %s.attention.head_count has %llu "
                        "entries for %d blocks\n", arch,
                        (unsigned long long)hc->arr_n, m->n_layer);
                return false;
            }
            uint32_t mx = 0;
            for (int i = 0; i < m->n_layer; i++) {
                uint32_t v = gguf_get_u32_idx(g, AK("attention.head_count"),
                                              (uint64_t)i, 0);
                if (v > mx) mx = v;
            }
            for (int i = 0; i < m->n_layer; i++) {
                uint32_t v = gguf_get_u32_idx(g, AK("attention.head_count"),
                                              (uint64_t)i, 0);
                if (v != 0 && v != mx) {
                    bind_err(m, "error: %s.attention.head_count varies "
                            "per block (%u at blk.%d, %u elsewhere) — "
                            "heterogeneous head counts are not supported\n",
                            arch, v, i, mx);
                    return false;
                }
                if (v == 0) {
                    if (!m->l_no_attn) {
                        m->l_no_attn = calloc((size_t)m->n_layer, sizeof(bool));
                        if (!m->l_no_attn) return false;
                    }
                    m->l_no_attn[i] = true;
                    m->n_removed++;
                }
            }
            m->n_head = (int)mx;
        }
    }
    m->n_head_kv   = (int)gguf_get_u32(g, AK("attention.head_count_kv"), m->n_head);
    {
        // An ARRAY head_count_kv on a non-hybrid, non-gemma4 file is either
        // one width with zeros at the removed blocks (accepted) or a
        // geometry this path cannot run (refused below at the removal
        // gate). The scalar read above answered the default for an array;
        // take the width from the entries instead.
        gguf_kv *hk = gguf_get(g, AK("attention.head_count_kv"));
        if (hk && hk->type == GGUF_T_ARR && !hybrid_typed &&
            m->ad->id != ARCH_GEMMA4) {
            uint32_t mx = 0;
            for (int i = 0; i < m->n_layer; i++) {
                uint32_t v = gguf_get_u32_idx(g, AK("attention.head_count_kv"),
                                              (uint64_t)i, 0);
                if (v > mx) mx = v;
            }
            m->n_head_kv = (int)mx;
        }
    }
    // feed_forward_length is a scalar in almost every export, but gemma-4 E2B
    // publishes real per-layer width variation (6144/12288) as an ARRAY-typed
    // value. m->n_ff carries the MAX (scratch buffers size off it); the
    // per-layer widths land on each layer_t at bind time via the same
    // per-index getter, and heterogeneous widths mark ffn_var so the device
    // backends can refuse rather than compute with one global width.
    m->n_ff        = (int)gguf_get_u32(g, AK("feed_forward_length"), 0);
    // an experts-only file (qwen4exp) declares no dense FFN width; the
    // scratch that sizes off n_ff is then the expert width (llama.cpp:
    // n_ff_exp ? n_ff_exp : n_ff / n_expert_used)
    if (m->n_ff == 0)
        m->n_ff = (int)gguf_get_u32(g, AK("expert_feed_forward_length"), 0);
    m->ffn_var     = false;
    if (m->n_ff == 0 && m->n_layer > 0) {
        // A 0 entry on a non-hybrid file is a REMOVED FFN (--remove-sublayer,
        // the same reading llama.cpp's deci graph gives n_ff == 0); the
        // hybrids' own blocks below re-derive n_ff from their typed arrays.
        uint32_t mx = 0, mn = UINT32_MAX;
        for (int i = 0; i < m->n_layer; i++) {
            uint32_t w = gguf_get_u32_idx(g, AK("feed_forward_length"),
                                          (uint64_t)i, 0);
            if (w == 0) {
                if (hybrid_typed) { mx = 0; break; }   // typed, not removed
                gguf_kv *fk = gguf_get(g, AK("feed_forward_length"));
                if (!fk || fk->type != GGUF_T_ARR ||
                    fk->arr_n != (uint64_t)m->n_layer) { mx = 0; break; }
                if (!m->l_no_ffn) {
                    m->l_no_ffn = calloc((size_t)m->n_layer, sizeof(bool));
                    if (!m->l_no_ffn) return false;
                }
                m->l_no_ffn[i] = true;
                m->n_removed++;
                continue;
            }
            if (w > mx) mx = w;
            if (w < mn) mn = w;
        }
        if (mx > 0) { m->n_ff = (int)mx; m->ffn_var = mn != mx; }
    }
    m->n_ctx_train = (int)gguf_get_u32(g, AK("context_length"), 2048);
    m->pooling_type = gguf_get_u32(g, AK("pooling_type"), MODEL_POOL_NONE);
    m->head_dim    = (int)gguf_get_u32(g, AK("attention.key_length"),
                                       m->n_head ? m->n_embd / m->n_head : 0);
    m->rope_dim    = (int)gguf_get_u32(g, AK("rope.dimension_count"), m->head_dim);
    m->rms_eps     = gguf_get_f32(g, AK("attention.layer_norm_rms_epsilon"), 1e-5f);
    // stablelm normalises with LayerNorm, not RMSNorm, and says so twice: it
    // declares `attention.layer_norm_epsilon` instead of the `_rms_` key read
    // above, and it ships a bias beside every norm weight. Reading the wrong
    // key left the epsilon at the 1e-5 default (right by luck for this file,
    // wrong in principle) and applying the wrong norm left the model's output
    // measurably wrong: 0.6099 mean KL against the publisher's implementation
    // where llama.cpp on the same file read 0.0007 (2026-09-07, R4.23).
    m->norm_layernorm = m->ad->id == ARCH_STABLELM;
    if (m->norm_layernorm)
        m->rms_eps = gguf_get_f32(g, AK("attention.layer_norm_epsilon"), 1e-5f);
    m->rope_base   = gguf_get_f32(g, AK("rope.freq_base"), 10000.0f);
    // llama-arch GGUFs have Q/K permuted at conversion for adjacent-pair rope;
    // qwen2 (and other HF-layout archs) need NeoX-style half-split rotation
    m->rope_neox   = m->ad->rope_neox;
    m->embd_scale  = 1.0f;
    m->logit_scale = 1.0f;
    m->resid_scale = 1.0f;
    m->rope_dim_local = m->rope_dim;
    return true;
}

// Gemma 3: its attention and embedding scaling, activation, rope base and
// sliding pattern.
static bool bind_meta_gemma3(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    // gemma3: scaled embeddings, GELU ffn, sliding-window attention on 5
    // of every 6 layers (the 6th is global), locals rope at their own base
    m->embd_scale  = sqrtf((float)m->n_embd);
    m->ffn_act     = ACT_GELU;
    m->swa_window  = (int)gguf_get_u32(g, AK("attention.sliding_window"), 0);
    m->rms_eps     = gguf_get_f32(g, AK("attention.layer_norm_rms_epsilon"), 1e-6f);
    // gemma3 ropes global layers at 1M; some exports omit the key
    m->rope_base   = gguf_get_f32(g, AK("rope.freq_base"), 1000000.0f);
    int swa_pattern    = (int)gguf_get_u32(g, AK("attention.sliding_window_pattern"), 6);
    if (swa_pattern < 1) swa_pattern = 6;   // it is a divisor below (every other
                                    // arch block clamps its own period)
    m->l_is_swa    = calloc(m->n_layer, sizeof(bool));
    if (!m->l_is_swa) return false;
    if (!swa_pattern_array(g, AK("attention.sliding_window_pattern"),
                           m->l_is_swa, m->n_layer))
        for (int i = 0; i < m->n_layer; i++)
            m->l_is_swa[i] = m->swa_window > 0 && ((i + 1) % swa_pattern) != 0;
    else if (m->swa_window <= 0)
        for (int i = 0; i < m->n_layer; i++) m->l_is_swa[i] = false;
    // The reference scales attention by query_pre_attn_scalar ** -0.5,
    // and that scalar is the head width on every size but the 27B, where
    // it is hidden_size / num_attention_heads (168, over 128-wide heads).
    // The GGUF does not carry it; the 27B is the 62-block size, which is
    // how llama.cpp recovers the same rule (gemma_pytorch config.py).
    if (m->n_layer == 62 && m->n_head > 0)
        m->attn_scale = model_scale_inv_sqrt(m->n_embd / m->n_head);
    return true;
}

// gpt-oss: the Harmony reasoning channel, SWIGLU-OAI and the sliding layers.
static bool bind_meta_gptoss(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    // gpt-oss (OpenAI MoE). Transcribed from llama.cpp
    // src/models/openai-moe.cpp + build_moe_ffn, not inferred:
    //   * attn_norm pre-attention, post_attention_norm as the FFN norm
    //     (the qwen35 loading shape, not llama's ffn_norm);
    //   * per-head attention SINKS in the softmax denominator;
    //   * clamped alpha-sigmoid GLU (ACT_SWIGLU_OAI), not SwiGLU;
    //   * router bias + per-expert gate/up/down biases;
    //   * SWA period 2 with NO separate SWA rope base — llama.cpp seeds
    //     rope_freq_base_train_swa from the main base and only overrides
    //     it if the key exists, so the locals rope at 150k here. The
    //     runner's generic SWA path defaults that to 10k, which would be
    //     silently wrong, so it is pinned explicitly below.
    m->gptoss     = true;
    // Harmony's analysis channel, split out of content by think_feed the
    // same way muse's ` to=self` reasoning turn is. Suppressed from
    // content by default and surfaced as reasoning_content.
    m->think_open  = HARMONY_THINK_OPEN;
    m->think_close = HARMONY_THINK_CLOSE;
    m->swa_rope_global = true;   // sliding layers rope like the global ones
    m->ffn_act    = ACT_SWIGLU_OAI;
    m->swa_window = (int)gguf_get_u32(g, AK("attention.sliding_window"), 0);
    int swa_period = (int)gguf_get_u32(g, AK("attention.sliding_window_pattern"), 2);
    if (swa_period < 1) swa_period = 2;
    m->l_is_swa = calloc(m->n_layer, sizeof(bool));
    if (!m->l_is_swa) return false;
    // llama.cpp set_swa_pattern(p): is_swa[il] = il % p < p-1, which for
    // p=2 marks the EVEN layers — identical to the runner's existing
    // ((i + 1) % p) != 0 form used by gemma3.
    for (int i = 0; i < m->n_layer; i++)
        m->l_is_swa[i] = m->swa_window > 0 && ((i + 1) % swa_period) != 0;
    m->rms_eps = gguf_get_f32(g, AK("attention.layer_norm_rms_epsilon"), 1e-5f);
    return true;
}

// olmo2 (OLMo 2 and OLMo 3, R4.50.1), transcribed from the publisher's modeling_olmo3 (transformers 4.57.0, the
// version allenai/Olmo-3-7B-Think was published with, and main, which agree) and llama.cpp's olmo2.cpp:
//   * no pre-norms: a block is x + norm(attn(x)), then x + norm(mlp(x)) (post_attention_norm, post_ffw_norm);
//   * one RMS norm over the WHOLE q projection (n_head * head_dim wide) and one over the whole k projection,
//     before the rotation, not one per head;
//   * SwiGLU, no biases, NeoX rotation, an untied head.
// OLMo 3 adds a sliding window on 3 of every 4 layers (attention.sliding_window_pattern, one bool a layer, true
// sliding; absent, the publisher's own default (i + 1) % 4 != 0, which is llama.cpp's load_swa_pattern(ml, 4)),
// and YaRN on the FULL layers only: the sliding layers rotate at the global base with no scaling and a magnitude
// of 1 (rotary_embs["sliding_attention"] is rope_type "default"; llama.cpp's get_rope_params sets freq_scale 1,
// ext_factor 0, attn_factor 1 there). A file with no window key is OLMo 2: every layer full.
static bool bind_meta_olmo2(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    m->post_norm_only  = true;
    m->qk_norm_full    = true;
    m->swa_base_global = true;
    // olmo2 is dense (OLMoE is its own architecture). Its blocks feed the residual itself to the MLP, a path the MoE
    // layers take on neither backend: they norm the FFN input with a weight olmo2 does not have. So a file that
    // declares experts is refused by name rather than bound as a mixture with that norm missing.
    unsigned n_exp = gguf_get_u32(g, AK("expert_count"), 0);
    if (n_exp > 0) {
        bind_err(m, "error: olmo2: the file declares %u experts, and olmo2 is dense (its MLP reads the residual "
                 "itself, which no expert layer here does)\n", n_exp);
        return false;
    }
    m->rms_eps = gguf_get_f32(g, AK("attention.layer_norm_rms_epsilon"), 1e-6f);
    m->swa_window = (int)gguf_get_u32(g, AK("attention.sliding_window"), 0);
    if (m->swa_window > 0) {
        m->l_is_swa = calloc(m->n_layer, sizeof(bool));
        if (!m->l_is_swa) return false;
        if (!swa_pattern_array(g, AK("attention.sliding_window_pattern"), m->l_is_swa, m->n_layer)) {
            // a pattern key in another form (a period, or an array of another length) is not the publisher's
            if (gguf_get(g, AK("attention.sliding_window_pattern"))) {
                bind_err(m, "error: olmo2: %s.attention.sliding_window_pattern is not one bool for each of the %d "
                         "layers, the form the publisher's layer_types converts to\n", arch, m->n_layer);
                return false;
            }
            for (int i = 0; i < m->n_layer; i++) m->l_is_swa[i] = ((i + 1) % 4) != 0;
        }
    }
    // The YaRN magnitude: the rope setup takes 1 + 0.1 ln(factor), YaRN's default. This file family carries
    // rope.scaling.attn_factor, and a converter can mean either transformers' attention_factor by it (which
    // replaces the default) or ggml's multiplier (which scales it). The two readings coincide only when the value
    // IS the default, as on allenai/Olmo-3-7B-Think's files (1.2079441547 for factor 8), so any other value is
    // refused rather than guessed. Float32 rounding: the file stores the value as a float, and the default is
    // computed in float here, each a few ulp from the exact number; 4 ulp of the default covers both.
    if (!strcmp(gguf_get_str(g, AK("rope.scaling.type"), ""), "yarn") && gguf_get(g, AK("rope.scaling.attn_factor"))) {
        float factor = gguf_get_f32(g, AK("rope.scaling.factor"), 0.0f);
        float af = gguf_get_f32(g, AK("rope.scaling.attn_factor"), 0.0f);
        float def = factor > 1.0f ? 1.0f + 0.1f * logf(factor) : 1.0f;
        if (!(fabsf(af - def) <= 4.0f * FLT_EPSILON * def)) {
            bind_err(m, "error: olmo2: rope.scaling.attn_factor is %.9g where YaRN's default for factor %g is %.9g; "
                     "a converter may mean transformers' attention_factor (which replaces the default) or ggml's "
                     "multiplier (which scales it), the two readings differ for this file, and it is refused rather "
                     "than guessed\n", (double)af, (double)factor, (double)def);
            return false;
        }
    }
    return true;
}

// AFMoE: its dense lead, attention gate, sliding pattern and expert gating.
static bool bind_meta_afmoe(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    // afmoe (Arcee Trinity, AfmoeForCausalLM). Transcribed from llama.cpp
    // src/models/afmoe.cpp (PR #16477) + the Trinity GGUF headers:
    //   * muP embedding scale sqrt(n_embd), hardcoded exactly as llama.cpp
    //     does for this arch;
    //   * Qwen-G1 output-gated attention: a separate blk.N.attn_gate
    //     projection of the normed block input, sigmoid, elementwise on
    //     the concatenated heads before attn_output (the qwen35 gate math
    //     with a standalone tensor instead of a fused Q slice);
    //   * SWA 2048 at period 4 (3 local : 1 global); the global layers
    //     are NoPE — the Llama-4 no_rope knob with the SAME period, set
    //     after the generic key read below since the GGUF carries no key;
    //   * sigmoid routing with a DeepSeek-style selection-only bias
    //     (exp_probs_b.bias), renormalized weights, then x route_scale —
    //     all existing generalized-router behavior driven by keys;
    //   * the first leading_dense_block_count layers are plain dense FFN.
    m->attn_out_gate = true;
    m->embd_scale    = sqrtf((float)m->n_embd);
    m->swa_window    = (int)gguf_get_u32(g, AK("attention.sliding_window"), 2048);
    int period       = (int)gguf_get_u32(g, AK("attention.sliding_window_pattern"), 4);
    if (period < 1) period = 4;
    m->l_is_swa = calloc(m->n_layer, sizeof(bool));
    if (!m->l_is_swa) return false;
    for (int i = 0; i < m->n_layer; i++)
        m->l_is_swa[i] = m->swa_window > 0 && ((i + 1) % period) != 0;
    m->swa_rope_global = true;   // single 10k rope base; globals skip rope
    m->n_dense_lead  = (int)gguf_get_u32(g, AK("leading_dense_block_count"), 0);
    int gating = (int)gguf_get_u32(g, AK("expert_gating_func"), 2);
    m->expert_gating  = gating == 1 ? EXPERT_GATE_SOFTMAX : EXPERT_GATE_SIGMOID;
    m->expert_w_scale = gguf_get_f32(g, AK("expert_weights_scale"), 0.0f);
    m->expert_norm_w  = gguf_get_bool(g, AK("expert_weights_norm"), false);
    return true;
}

// DeepSeek-V2 (deepseek2: the publisher's modeling_deepseek.py and llama.cpp's
// src/models/deepseek2.cpp), R4.4.5 step b, the CPU path:
//   * multi-head latent attention: Q per head [q_nope | q_pe] from attn_q (or
//     attn_q_a -> RMS norm -> attn_q_b), one latent [kv_lora_rank] and one
//     rope key [rope_dim] per token from attn_kv_a_mqa, the latent RMS-normed
//     by attn_kv_a_norm, then per head [k_nope | v] from the legacy unsplit
//     attn_kv_b. Run in the publisher's naive form (the latent decompressed
//     every token) in key_length-wide heads: Q and K as [pe | nope], so
//     rope_apply's leading-dims rotation on consecutive pairs is the
//     publisher's (its view(d/2, 2).transpose then rotate_half is the same
//     rotation on adjacent pairs), and V as [v | 0];
//   * the softmax scale mscale^2 / sqrt(key_length) and cos/sin factor 1, set
//     in rope_setup, which runs after binding;
//   * the first leading_dense_block_count blocks dense, then softmax routing
//     without renormalisation (expert_weights_norm, absent, reads false: the
//     publisher's norm_topk_prob) and gated SwiGLU shared experts of
//     expert_shared_count routed widths (bind_meta_moe).
// What this path cannot serve is refused by name: the split attn_k_b /
// attn_v_b layout (step b covers the unsplit kv_b) and a geometry outside it.
static bool bind_meta_deepseek2(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    m->deepseek2    = true;
    m->rope_neox    = false;
    m->n_dense_lead = (int)gguf_get_u32(g, AK("leading_dense_block_count"), 0);
    m->mla_kv_lora  = (int)gguf_get_u32(g, AK("attention.kv_lora_rank"), 0);
    m->mla_q_lora   = (int)gguf_get_u32(g, AK("attention.q_lora_rank"), 0);
    m->mla_v_dim    = (int)gguf_get_u32(g, AK("attention.value_length"), 0);
    if (gguf_find_tensor(g, "blk.0.attn_k_b.weight") ||
        gguf_find_tensor(g, "blk.0.attn_v_b.weight")) {
        bind_err(m, "error: deepseek2: this file splits kv_b into attn_k_b "
                "and attn_v_b; the CPU path reads the unsplit attn_kv_b only\n");
        return false;
    }
    if (m->mla_kv_lora <= 0 || m->mla_kv_lora > MDL_DIM_MAX ||
        m->mla_q_lora < 0 || m->mla_q_lora > MDL_DIM_MAX ||
        m->mla_v_dim <= 0 || m->mla_v_dim > m->head_dim ||
        m->rope_dim <= 0 || m->rope_dim >= m->head_dim || m->rope_dim % 2 ||
        m->n_head_kv != m->n_head ||
        m->n_dense_lead < 0 || m->n_dense_lead > m->n_layer) {
        bind_err(m, "error: deepseek2 geometry not served (kv_lora %d, "
                "q_lora %d, key %d, value %d, rope %d, heads %d, kv heads %d, "
                "dense lead %d)\n", m->mla_kv_lora, m->mla_q_lora, m->head_dim,
                m->mla_v_dim, m->rope_dim, m->n_head, m->n_head_kv, m->n_dense_lead);
        return false;
    }
    // The absorbed form, the default: the cache holds one row per token and
    // layer, [k_pe | normed latent], read by every head (MQA); Q per head is
    // [q_pe | k_b^T q_nope], so q.k is the publisher's q_pe.k_pe +
    // q_nope.k_nope re-associated, and V is the same row (only its latent
    // slice reaches the output, through kv_b's v-rows). The naive form stays
    // behind RUNNER_MLA_NAIVE=1, the oracle the identity gate compares with.
    const char *naive = getenv("RUNNER_MLA_NAIVE");
    m->mla_absorb = !(naive && *naive && strcmp(naive, "0") != 0);
    m->mla_qk = m->head_dim;
    m->attn_scale = model_scale_inv_sqrt(m->mla_qk);   // rope_setup adds YaRN's mscale^2
    if (m->mla_absorb) {
        m->head_dim  = m->mla_kv_lora + m->rope_dim;
        m->n_head_kv = 1;
    }
    return true;
}

// RecursiveSI flint (FlintForCausalLM; transformers' models/flint and
// llama.cpp's src/models/flint.cpp, which agree):
//   * GQA with qwen3-style per-head QK RMSNorms before rope, and gpt-oss's
//     learned attention sinks (blk.N.attn_sinks, one logit per head that
//     joins the softmax denominator);
//   * a sliding window (513) on the layers the boolean pattern marks; rope
//     (NeoX, 10k) on exactly those layers, the full-attention layers NoPE.
//     The file carries the two patterns as separate arrays, and they agree
//     on every flint checkpoint; a file where they differ is refused rather
//     than roped by one of them;
//   * leading_dense_block_count dense SiLU blocks, then 256 routed experts,
//     top-6 by sigmoid score (an optional selection bias), renormalised,
//     plus an always-on shared expert -- bind_meta_moe's keys drive all of it;
//   * untied output, no embedding scale.
static bool bind_meta_flint(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    m->flint        = true;
    m->rope_neox    = true;
    m->nope_on_full = true;
    m->swa_rope_global = true;   // one 10k table; the full layers skip rope
    m->n_dense_lead = (int)gguf_get_u32(g, AK("leading_dense_block_count"), 0);
    m->swa_window   = (int)gguf_get_u32(g, AK("attention.sliding_window"), 0);
    if (m->swa_window <= 0 || m->n_dense_lead < 0 || m->n_dense_lead > m->n_layer) {
        bind_err(m, "error: flint requires %s and a leading dense count "
                        "within the block count\n", AK("attention.sliding_window"));
        return false;
    }
    free(m->l_is_swa);
    m->l_is_swa = calloc(m->n_layer, sizeof(bool));
    bool *ropes = calloc(m->n_layer, sizeof(bool));
    if (!m->l_is_swa || !ropes) { free(ropes); return false; }
    bool ok = swa_pattern_array(g, AK("attention.sliding_window_pattern"),
                                m->l_is_swa, m->n_layer) &&
              swa_pattern_array(g, AK("attention.rope_pattern"), ropes, m->n_layer);
    if (!ok) {
        free(ropes);
        bind_err(m, "error: flint requires the boolean %s.attention."
                        "sliding_window_pattern and rope_pattern arrays\n", arch);
        return false;
    }
    for (int i = 0; i < m->n_layer; i++)
        if (ropes[i] != m->l_is_swa[i]) {
            bind_err(m, "error: flint layer %d %s but is a %s layer; only "
                            "files that rope exactly their sliding layers are "
                            "supported\n", i, ropes[i] ? "ropes" : "does not rope",
                    m->l_is_swa[i] ? "sliding" : "full-attention");
            free(ropes);
            return false;
        }
    free(ropes);
    return true;
}

// XHToken Spark 2.5 / 2.6 (spark2_5). From the publisher's modeling_spark.py
// (identical in X2.5-4B and X2.6-4B) and llama.cpp's src/models/spark2-5.cpp:
//   * a dense pre-norm transformer: RMSNorm, GQA, no QK norm, no biases;
//   * a sliding window on the layers the boolean pattern marks (3 of 4), full
//     attention on the rest;
//   * NeoX rope (rotate_half on the first rotated dims) per layer TYPE: the
//     full layers rotate rope.dimension_count dims at rope.freq_base, the
//     sliding ones rope.dimension_count_swa at rope.freq_base_swa;
//   * a per-HEAD output gate: blk.N.attn_gate (n_embd x n_head) from the
//     normed input, sigmoid, multiplying every output of its head before
//     attn_output;
//   * a gated MLP with the EXACT erf GELU (ACT2FN["gelu"]), not the tanh one;
//   * tied embeddings (no output.weight).
static bool bind_meta_spark25(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    m->ffn_act        = ACT_GELU_ERF;
    m->rope_neox      = true;
    m->attn_out_gate  = true;
    m->attn_gate_heads = true;
    m->attn_qkv_split = true;    // the publisher's GGUFs fuse Q, K and V
    m->swa_window     = (int)gguf_get_u32(g, AK("attention.sliding_window"), 0);
    m->rope_dim       = (int)gguf_get_u32(g, AK("rope.dimension_count"), m->head_dim);
    m->rope_dim_local = (int)gguf_get_u32(g, AK("rope.dimension_count_swa"), m->rope_dim);
    if (m->swa_window <= 0) {
        bind_err(m, "error: spark2_5 requires %s\n", AK("attention.sliding_window"));
        return false;
    }
    free(m->l_is_swa);
    free(m->l_rope_dim);
    m->l_is_swa   = calloc(m->n_layer, sizeof(bool));
    m->l_rope_dim = calloc(m->n_layer, sizeof(int));
    if (!m->l_is_swa || !m->l_rope_dim) return false;
    if (!swa_pattern_array(g, AK("attention.sliding_window_pattern"),
                           m->l_is_swa, m->n_layer)) {
        // the layer types are the architecture, not a default to guess
        bind_err(m, "error: spark2_5 requires the boolean %s array\n",
                AK("attention.sliding_window_pattern"));
        return false;
    }
    for (int i = 0; i < m->n_layer; i++) {
        m->l_rope_dim[i] = m->l_is_swa[i] ? m->rope_dim_local : m->rope_dim;
        if (m->l_rope_dim[i] <= 0 || m->l_rope_dim[i] > m->head_dim ||
            m->l_rope_dim[i] % 2) {
            bind_err(m, "error: spark2_5 layer %d rotates %d of %d dims\n",
                    i, m->l_rope_dim[i], m->head_dim);
            return false;
        }
    }
    // the sliding layers rope at their own base (10k against 5M) AND over
    // their own width, so they always get their own table: even a file whose
    // two bases matched would still rotate a different number of dims
    m->swa_rope_global = false;
    return true;
}

// IFM K2-Horizon (k2-horizon), the dense members (0.9B, 3.7B, 7B). From the
// publisher's modeling_k2_horizon.py and llama.cpp's src/models/k2-horizon.cpp:
// a llama-shaped decoder (GQA, SiLU MLP, NeoX rope, untied head) whose
// RMSNorms normalise the hidden vector in attention.group_norm_groups equal
// slices before one full-width weight (7B: 4 groups, 0.9B: 1). The family's
// larger members add per-head QK norms, an attention output gate, routed
// experts and value experts (MoVA); none is implemented here, and a file
// carrying one is refused by name rather than run without it.
static bool bind_meta_k2h(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    int groups = (int)gguf_get_u32(g, AK("attention.group_norm_groups"), 1);
    if (groups < 1 || m->n_embd % groups != 0) {
        bind_err(m, "error: k2-horizon: %d norm groups do not divide "
                "n_embd %d\n", groups, m->n_embd);
        return false;
    }
    m->norm_groups = groups;
    const char *missing = NULL;
    if (gguf_get_u32(g, AK("expert_count"), 0) > 0) missing = "routed experts";
    else if (gguf_get_u32(g, AK("attention.value_expert_count"), 0) > 0)
        missing = "value experts (MoVA)";
    else if (gguf_find_tensor(g, "blk.0.attn_q_norm.weight")) missing = "per-head QK norms";
    else if (gguf_find_tensor(g, "blk.0.attn_gate.weight")) missing = "an attention output gate";
    if (missing) {
        bind_err(m, "error: this k2-horizon file uses %s, which Runner "
                "implements for the dense 0.9B, 3.7B and 7B shape only\n", missing);
        return false;
    }
    return true;
}

// Qwen3, dense and sparse: the think tags its responses wrap reasoning in.
static bool bind_meta_qwen3(model_t *m, gguf_file *g, const char *arch) {
    // Thinking-tuned Qwen3 (dense and sparse-MoE) responses wrap hidden
    // reasoning before the visible answer; shared CLI/server output
    // handling splits this pair. qwen3moe = qwen3 attention (qk-norm, GQA,
    // NeoX rope) with a sparse-MoE FFN, handled by the is_moe layer path.
    m->think_open  = "<think>";
    m->think_close = "</think>";
    // Qwen3's and Mellum2.1's templates read a turn back as
    // content.split('</think>')[0].rstrip('\n') for the reasoning and
    // .split('</think>')[-1].lstrip('\n') for the answer: the newlines at
    // the close are framing (Qwen/Qwen3-8B, Mellum2.1-12B-A2.5B-Thinking)
    m->think_trim_nl = true;
    return true;
}

// NextN/MTP predictor blocks: the trunk count, or the --mtp-file companion
// attached to it.
static bool bind_mtp_layers(model_t *m, gguf_file *g, const char *arch, const model_params *p) {
    char key[128];
    // Multi-token-prediction heads, admitted as training-only for EVERY
    // architecture that declares them. An export whose block_count includes
    // auxiliary NextN/MTP predictor blocks says so with
    // `<arch>.nextn_predict_layers`; those blocks have a different tensor
    // layout and take no part in ordinary autoregressive decoding, so the
    // backbone depth excludes them and dense decoding is bit-for-bit
    // unchanged. Consuming them (speculation off the MTP heads) is a separate,
    // unimplemented feature — a profile that *requires* it is rejected above.
    // This generalizes the qwen35-only handling; qwen35 exports read the same
    // key and behave exactly as before.
    m->mtp_layers = (int)gguf_get_u32(g, AK("nextn_predict_layers"), 0);
    if (m->mtp_layers < 0 || m->mtp_layers >= m->n_layer) {
        bind_err(m, "error: invalid NextN/MTP layer count %d for %d blocks\n",
                m->mtp_layers, m->n_layer);
        return false;
    }
    m->n_layer -= m->mtp_layers;
    // --mtp-file: the predictor block lives in a companion file (llama.cpp's
    // MTP-only export: block_count counts the block, nextn_predict_layers 1,
    // tensors at index n_layer). Checked against the trunk before its
    // tensors join the directory; the trunk's own copy of any shared tensor
    // (embeddings, LM head) is the one bound.
    if (p->mtp_path) {
        gguf_file ex;
        if (!gguf_open(&ex, p->mtp_path)) {
            bind_err(m, "error: --mtp-file: cannot open %s\n", p->mtp_path);
            return false;
        }
        const char *ex_arch = gguf_get_str(&ex, "general.architecture", "");
        int ex_n   = (int)gguf_get_u32(&ex, AK("nextn_predict_layers"), 0);
        int ex_blk = (int)gguf_get_u32(&ex, AK("block_count"), 0);
        const char *why = strcmp(ex_arch, arch) ? "architecture differs from the trunk"
                        : m->mtp_layers != 0 ? "the trunk already carries a predictor block"
                        : ex_n != 1 ? "the companion must declare exactly one predictor block"
                        : ex_blk - ex_n != m->n_layer ? "the companion's depth differs from the trunk"
                        : NULL;
        if (why || !gguf_attach(g, &ex)) {
            bind_err(m, "error: --mtp-file: %s\n", why ? why : "out of memory");
            gguf_close(&ex);
            return false;
        }
        m->mtp_layers = 1;
        m->mtp_external = true;
    }
    return true;
}

// The sliding window and its pattern, for an architecture whose block above
// set none. Without a pattern key the default alternates (gemma2's layout).
// phi3 is not alternating: its window covers every layer alike, under the
// one LongRoPE rotation, and Phi-3.5 publishes a 262144 window over a 131072
// context. Read as gemma2's, every other layer roped from the raw local table
// (no short factors, no attention factor) and Phi-3.5 sat at mean KL 0.275
// from its float32 reference, against 0.049 for another engine on the same
// file. A phi3 window at least the trained context masks nothing and binds
// no layer; a shorter one binds them all, sharing the global rope.
static bool bind_swa_default(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    int sw = (int)gguf_get_u32(g, AK("attention.sliding_window"), 0);
    bool uniform = m->ad->id == ARCH_PHI3;
    if (uniform && sw >= m->n_ctx_train) sw = 0;
    if (sw > 0) {
        int swa_pattern = (int)gguf_get_u32(g, AK("attention.sliding_window_pattern"), 2);
        if (swa_pattern < 1) swa_pattern = 2;
        m->swa_window = sw;
        m->l_is_swa = calloc(m->n_layer, sizeof(bool));
        if (!m->l_is_swa) return false;
        if (uniform) {
            for (int i = 0; i < m->n_layer; i++) m->l_is_swa[i] = true;
            m->swa_rope_global = true;
        } else if (!swa_pattern_array(g, AK("attention.sliding_window_pattern"),
                                      m->l_is_swa, m->n_layer))
            for (int i = 0; i < m->n_layer; i++)
                m->l_is_swa[i] = ((i + 1) % swa_pattern) != 0;
    }
    return true;
}

// Qwen 3.5 and qwen4exp: Gated DeltaNet geometry, the attention interval and
// the think tags.
static bool bind_meta_qwen35(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    // Qwen3.5 dense (the architecture used by Ornith-1.0-9B) alternates
    // three Gated DeltaNet layers with one conventional attention layer.
    // qwen4exp (Qwen3.8-Flash-Next, "a preview of the Qwen4
    // architecture") keeps that token mixer and adds routed experts
    // with a gated shared expert on every block, a hyper-connection
    // residual (hc parallel streams, mixers in place of the pre-norms),
    // a sparse-attention indexer on the full-attention blocks (dense
    // under the admission cap, see below) and an n-gram PLE block.
    m->qwen35            = true;
    m->think_open        = "<think>";
    m->think_close       = "</think>";
    // the newlines at the close are framing: Qwen 3.5 and 3.6 (and Ornith,
    // Clef-Flash) read a turn back with rstrip('\n') / lstrip('\n') around
    // '</think>', Qwen 3.8 and Flash-Next with |trim on both parts
    m->think_trim_nl     = true;
    m->full_attn_interval = (int)gguf_get_u32(g, AK("full_attention_interval"), 4);
    m->ssm.conv_kernel   = (int)gguf_get_u32(g, AK("ssm.conv_kernel"), 0);
    m->ssm.inner         = (int)gguf_get_u32(g, AK("ssm.inner_size"), 0);
    m->ssm.state         = (int)gguf_get_u32(g, AK("ssm.state_size"), 0);
    m->ssm.v_heads       = (int)gguf_get_u32(g, AK("ssm.time_step_rank"), 0);
    m->ssm.groups        = (int)gguf_get_u32(g, AK("ssm.group_count"), 0);
    // The ratio tests below say the fields agree with each other; the
    // range tests say they fit the `int` arithmetic that carries them.
    // Both sibling Mamba-style gates (granitehybrid, nemotron_h) have had
    // these ceilings all along and this one did not, so a file could
    // satisfy every ratio with values whose conv_dim
    // (2 * ssm.state * ssm.groups + ssm.inner) overflows a signed int --
    // UB, and a negative conv_dim then makes check_shape's row test
    // vacuous, admitting attn_qkv and ssm_conv1d at any row count.
    if (m->full_attn_interval <= 0 ||
        m->ssm.conv_kernel <= 0 || m->ssm.conv_kernel > 8 ||
        m->ssm.inner <= 0 || m->ssm.inner > MDL_DIM_MAX ||
        m->ssm.state <= 0 || m->ssm.state > MDL_DIM_MAX ||
        m->ssm.v_heads <= 0 || m->ssm.groups <= 0 ||
        m->ssm.inner % m->ssm.v_heads != 0 ||
        m->ssm.inner / m->ssm.v_heads != m->ssm.state ||
        m->ssm.v_heads % m->ssm.groups != 0) {
        bind_err(m, "error: invalid qwen35 Gated DeltaNet geometry\n");
        return false;
    }
    // R3.44: a Gated DeltaNet layer holds its state in the fold, never in a
    // KV row, so it gets 0 KV heads (granitehybrid's and lfm2's convention):
    // the host cache, the device caches, the placement plan, prefix entries
    // and session state all size from model_kv_dim. Without the table every
    // layer took the attention layers' rows, about 4x the KV of a 1-in-4
    // hybrid. The scalar n_head_kv stays the attention layers' (and the
    // NextN/MTP block's, which is read at index n_layer). The model key
    // hashes each layer's KV geometry, so a state saved under the old layout
    // is refused, never misread; RUNNER_KV_RECURRENT_ROWS=1 keeps that
    // layout, to resume such a state.
    if (!qwen35_kv_rows_typed(m->ad)) return true;
    m->l_head_kv = calloc((size_t)m->n_layer, sizeof(int));
    if (!m->l_head_kv) return false;
    for (int i = 0; i < m->n_layer; i++)
        m->l_head_kv[i] = (i + 1) % m->full_attn_interval == 0 ? m->n_head_kv : 0;
    return true;
}

// The published array and the preview's interval describe the same trunk
// layout. Refuse disagreements while recurrence and KV layout share the
// interval. The compressed attention path will consume the ratios directly.
// R22.11: the context a Qwen4 text export's sparse attention is admitted to on
// the CPU route: the longest context checked against the publisher's reference
// so far (the R22 gate's longest text, 33,215 tokens). It is lifted when the
// paging and placement evidence for longer contexts exists, not before.
#define QWEN4_CPU_CTX 33215

static bool check_qwen4_layer_keys(model_t *m, gguf_file *g, const char *arch,
                                   uint32_t topk) {
    char key[128];
    int blocks = m->n_layer + (m->mtp_external ? 0 : m->mtp_layers);
    gguf_kv *rec = gguf_get(g, AK("attention.recurrent_layers"));
    if (rec && (rec->type != GGUF_T_ARR || rec->arr_type != GGUF_T_BOOL ||
                rec->arr_n != (uint64_t)blocks || !rec->arr_raw)) {
        bind_err(m, "error: %s must have one boolean per block\n", key);
        return false;
    }
    gguf_kv *ratios = gguf_get(g, AK("attention.compress_ratios"));
    if (ratios && ratios->type == GGUF_T_ARR &&
        (ratios->arr_n != (uint64_t)blocks || !ratios->arr_raw)) {
        bind_err(m, "error: %s must have one ratio per block\n", key);
        return false;
    }
    uint32_t group = 0;
    for (int i = 0; i < blocks; i++) {
        bool recurrent = layer_is_recurrent(m, g, i);
        if (rec && ((const uint8_t *)rec->arr_raw)[i] != recurrent) {
            bind_err(m, "error: qwen4exp attention.recurrent_layers disagrees "
                        "with the layer layout at blk.%d\n", i);
            return false;
        }
        if (!ratios) continue;
        uint32_t ratio = gguf_get_u32_idx(g, key, (uint64_t)i, UINT32_MAX);
        // A scalar is shorthand for the same ratio on all attention blocks.
        if (ratios->type != GGUF_T_ARR && recurrent && ratio != UINT32_MAX) continue;
        if (ratio == UINT32_MAX || (ratio && (recurrent || ratio < 2 ||
            !topk || topk % ratio || (group && group != ratio)))) {
            bind_err(m, "error: invalid %s at blk.%d\n", key, i);
            return false;
        }
        if (ratio) group = ratio;
    }
    m->qsa_ratio = (int)group;   // 0: no block compresses (dense everywhere)
    return true;
}

// Qwen4 and the Qwen3.8 preview share qwen4exp. The tokenizer label can
// change on re-export, so also identify the Qwen4 layer map and fused weights.
static bool is_qwen4_text_export(gguf_file *g, const char *arch) {
    char key[128];
    if (strcmp(gguf_get_str(g, "tokenizer.ggml.pre", ""), "qwen4") == 0 ||
        gguf_get(g, AK("attention.recurrent_layers")))
        return true;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const char *name = g->tensors[i].name;
        if (strncmp(name, "blk.", 4) != 0) continue;
        const char *suffix = strchr(name + 4, '.');
        if (suffix && (strcmp(suffix, ".hc_attn_down_inject.weight") == 0 ||
                       strcmp(suffix, ".hc_ffn_down_inject.weight") == 0 ||
                       strcmp(suffix, ".attn_qkv_gate.weight") == 0 ||
                       strcmp(suffix, ".ssm_beta_alpha.weight") == 0))
            return true;
    }
    return false;
}

// qwen4exp: hyper-connections, the dense-prefix admission limit, and the
// per-layer n-gram embedding (PLE4) geometry.
static bool bind_meta_qwen4exp(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    m->hyper_conn  = true;
    m->hc_count    = (int)gguf_get_u32(g, AK("hyper_connection.count"), 0);
    m->hc_low_rank = (int)gguf_get_u32(g, AK("hyper_connection.low_rank"), 0);
    if (m->hc_count < 2 || m->hc_count > 8 || m->hc_low_rank <= 0 ||
        m->hc_low_rank > MDL_DIM_MAX) {
        bind_err(m, "error: invalid qwen4exp hyper-connection geometry "
                "(count %d, low rank %d)\n", m->hc_count, m->hc_low_rank);
        return false;
    }
    // QSA ranks groups of compress_ratio cells under a top_k token budget.
    // The CPU route selects them (attn_qsa, up to the checked context); the
    // device route runs attention dense up to top_k tokens, the cap
    // model_ctx_admit enforces where a device route is possible.
    uint32_t topk = gguf_get_u32(g, AK("attention.indexer.top_k"), 0);
    m->ctx_cap = topk > (uint32_t)INT_MAX ? INT_MAX : (int)topk;
    m->qwen4_text_export = is_qwen4_text_export(g, arch);
    m->qwen4_index_heads = (int)gguf_get_u32(g, AK("attention.indexer.head_count"), 0);
    m->qwen4_index_dim = (int)gguf_get_u32(g, AK("attention.indexer.key_length"), 0);
    if (m->qwen4_index_heads < 0 || m->qwen4_index_heads > MDL_DIM_MAX ||
        m->qwen4_index_dim < 0 || m->qwen4_index_dim > MDL_DIM_MAX ||
        (uint64_t)m->qwen4_index_heads * m->qwen4_index_dim > INT_MAX ||
        ((m->qwen4_index_dim == 0) != (m->qwen4_index_heads == 0)) ||
        (m->qwen4_text_export && (!topk || !m->qwen4_index_dim))) {
        bind_err(m, "error: invalid qwen4exp attention.indexer geometry\n");
        return false;
    }
    if (!check_qwen4_layer_keys(m, g, arch, topk)) return false;
    // R22.11: a text export's indexer runs on the CPU route (qsa_select), so its
    // context is admitted past top_k, up to the longest context checked against
    // the publisher's reference (QWEN4_CPU_CTX). The device route has no indexer yet and
    // stays at top_k (runtime_context). RUNNER_QWEN4_CTX_CAP is a developer
    // switch for tests: a row claims no context that was not run.
    if (m->qwen4_text_export && m->qsa_ratio > 0 && m->qwen4_index_dim > 0) {
        m->qsa = true;
        m->qsa_budget = m->ctx_cap;
        long cap = env_i64("RUNNER_QWEN4_CTX_CAP", 1, INT_MAX, QWEN4_CPU_CTX);
        m->ctx_cap = (int)cap;
    }

    // Qwen4 declares one required Engram block. Older qwen4exp variants
    // can omit it, but a table with no matching metadata cannot be used.
    gguf_kv *pl = gguf_get(g, AK("ple.layers"));
    if (!pl && (m->qwen4_text_export || gguf_find_tensor(g, "per_layer_token_embd.weight"))) {
        bind_err(m, "error: qwen4exp ple.layers is required for per_layer_token_embd.weight\n");
        return false;
    }
    if (pl) {
        if (pl->type != GGUF_T_ARR || pl->arr_n != 1) {
            bind_err(m, "error: qwen4exp ple.layers must name exactly one block\n");
            return false;
        }
        int li = (int)gguf_get_u32_idx(g, AK("ple.layers"), 0, UINT32_MAX);
        m->ple4_ngram          = (int)gguf_get_u32(g, AK("ple.ngram_size"), 0);
        m->ple4_heads_per_gram = (int)gguf_get_u32(g, AK("ple.heads_per_ngram"), 0);
        m->ple4_conv_kernel    = (int)gguf_get_u32(g, AK("ple.conv_kernel"), 0);
        m->ple4_head_dim       = (int)gguf_get_u32(g, AK("embedding_length_per_layer_input"), 0);
        m->ple4_eos            = (int32_t)gguf_get_u32(g, AK("ple.eos_token_id"), 0);
        if (li < 0 || li >= m->n_layer || m->ple4_ngram < 2 || m->ple4_ngram > 8 ||
            !layer_is_recurrent(m, g, li) || (m->qwen4_text_export && li != 1) ||
            m->ple4_heads_per_gram <= 0 || m->ple4_heads_per_gram > 64 / (m->ple4_ngram - 1) ||
            m->ple4_conv_kernel <= 0 || m->ple4_conv_kernel > 8 ||
            m->ple4_head_dim <= 0 || m->ple4_head_dim > MDL_DIM_MAX) {
            bind_err(m, "error: invalid qwen4exp PLE geometry\n");
            return false;
        }
        m->ple4_n_heads = (m->ple4_ngram - 1) * m->ple4_heads_per_gram;
        gguf_kv *mu = gguf_get(g, AK("ple.layer_multipliers"));
        gguf_kv *of = gguf_get(g, AK("ple.head_offsets"));
        gguf_kv *vs = gguf_get(g, AK("ple.head_vocab_sizes"));
        if (!mu || mu->type != GGUF_T_ARR || mu->arr_n != (uint64_t)m->ple4_ngram ||
            !of || of->type != GGUF_T_ARR || of->arr_n != (uint64_t)m->ple4_n_heads ||
            !vs || vs->type != GGUF_T_ARR || vs->arr_n != (uint64_t)m->ple4_n_heads) {
            bind_err(m, "error: qwen4exp PLE hash arrays are missing or the wrong length\n");
            return false;
        }
        for (int k = 0; k < m->ple4_ngram; k++) {
            m->ple4_mult[k] = gguf_get_u64_idx(g, AK("ple.layer_multipliers"), (uint64_t)k, 0);
            if (!m->ple4_mult[k]) {
                bind_err(m, "error: invalid qwen4exp ple.layer_multipliers[%d]\n", k);
                return false;
            }
        }
        for (int h = 0; h < m->ple4_n_heads; h++) {
            uint64_t o = gguf_get_u64_idx(g, AK("ple.head_offsets"), (uint64_t)h, UINT64_MAX);
            uint64_t v = gguf_get_u64_idx(g, AK("ple.head_vocab_sizes"), (uint64_t)h, 0);
            if (v == 0 || o > INT32_MAX || v > INT32_MAX || o + v > INT32_MAX) {
                bind_err(m, "error: qwen4exp PLE head %d range does not fit\n", h);
                return false;
            }
            m->ple4_off[h] = (uint32_t)o; m->ple4_vocab[h] = (uint32_t)v;
        }
        m->ple4_layer = li;
    }
    return true;
}

// Apertus: the xIELU activation parameters, per layer.
static bool bind_meta_apertus(model_t *m, gguf_file *g, const char *arch) {
    // Apertus: ungated MLP (no ffn_gate) with the xIELU activation, whose
    // four parameters are published per layer.
    m->ffn_act = ACT_XIELU;
    if (m->n_layer < 1 || m->n_layer > 100000) {
        bind_err(m, "error: apertus block_count %d out of range\n", m->n_layer);
        return false;
    }
    size_t nl = (size_t)(unsigned)m->n_layer;
    m->xielu_an  = malloc(sizeof(float) * nl);
    m->xielu_ap  = malloc(sizeof(float) * nl);
    m->xielu_b   = malloc(sizeof(float) * nl);
    m->xielu_eps = malloc(sizeof(float) * nl);
    if (!m->xielu_an || !m->xielu_ap || !m->xielu_b || !m->xielu_eps)
        return false;
    // The keys are NOT architecture-prefixed (llama.cpp spells them
    // "xielu.alpha_n", not "apertus.xielu.alpha_n") and may be a scalar
    // shared by every layer or a per-layer array.
    static const struct { const char *key; size_t off; float dflt; } XK[] = {
        { "xielu.alpha_n", 0, 0.8f }, { "xielu.alpha_p", 1, 0.8f },
        { "xielu.beta",    2, 0.5f }, { "xielu.eps",     3, -1e-6f },
    };
    float *dst[4] = { m->xielu_an, m->xielu_ap, m->xielu_b, m->xielu_eps };
    for (int k = 0; k < 4; k++) {
        gguf_kv *a = gguf_get(g, XK[k].key);
        float scalar = gguf_get_f32(g, XK[k].key, XK[k].dflt);
        for (int i = 0; i < m->n_layer; i++) {
            float v = scalar;
            // same alignment rule as every other array read here: the
            // elements are packed at the file's offset, not the type's
            if (a && a->arr_raw && a->arr_type == GGUF_T_F32 &&
                (uint64_t)i < a->arr_n)
                memcpy(&v, (const uint8_t *)a->arr_raw + (size_t)i * 4, 4);
            dst[XK[k].off][i] = v;
        }
    }
    // The file's alpha_n and alpha_p are NOT what the activation consumes.
    // ggml_xielu transforms them when it builds the node — alpha_p becomes
    // softplus(alpha_p) and alpha_n becomes beta + softplus(alpha_n) —
    // and only then does op_xielu see them. Transcribing op_xielu without
    // that step, which is what runner did, feeds the raw values straight
    // in. It is invisible wherever the raw value is large, because
    // softplus saturates to the identity above ~20 and most of Apertus-8B's
    // alphas are in the tens or hundreds; it is catastrophic in the middle
    // layers, where layer 15 has alpha_n 0.00296 against an effective
    // 1.19463 — a factor of 403. The model generated fluent-looking
    // gibberish.
    //
    // Folded here rather than in xielu() so the hot path is unchanged and
    // the transform happens once per layer instead of once per element.
    for (int i = 0; i < m->n_layer; i++) {
        m->xielu_ap[i] = softplus_f32(m->xielu_ap[i]);
        m->xielu_an[i] = m->xielu_b[i] + softplus_f32(m->xielu_an[i]);
    }
    return true;
}

// Gemma 4: per-layer head geometry, sliding layers, shared KV, the E-series
// embedding and the thought channel.
static bool bind_meta_gemma4(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    // gemma4 (reference: llama.cpp src/models/gemma4.cpp): heterogeneous
    // layers — per-layer kv heads and head dims (global 512 / sliding
    // 256), global layers may have no V projection (V reuses the raw K
    // projection), every V gets a weightless per-head RMS norm, attention
    // scale is fixed 1.0, each layer's output is scaled by a per-layer
    // scalar, and final logits are softcapped. Verified against llama.cpp
    // b9964: greedy raw completions are token-identical on the official
    // ggml-org gemma-4-12B-it Q4_K_M, and chat-formatted prompts answer
    // correctly. Note the model is thinking-tuned: raw untemplated
    // completions are legitimately degenerate, and llama.cpp additionally
    // biases tokenizer.ggml.suppress_tokens to -inf (not done here).
    // The general geometry validation runs after the arch blocks, but this
    // one sizes several per-layer arrays from block_count first.
    if (m->n_layer < 1 || m->n_layer > 100000) {
        bind_err(m, "error: gemma4 block_count %d out of range\n", m->n_layer);
        return false;
    }
    int shared_kv = (int)gguf_get_u32(g, AK("attention.shared_kv_layers"), 0);
    // Same rule as expert_count: above INT_MAX this lands negative, and a
    // negative width reads as "no per-layer embeddings" — the E-series
    // branch is skipped, its tensors are ignored, and the model answers as
    // a different architecture without saying so.
    uint32_t ple_raw = gguf_get_u32(g, AK("embedding_length_per_layer_input"), 0);
    if (ple_raw > MDL_DIM_MAX) {
        bind_err(m, "error: gemma4 per-layer embedding size %u is out "
                "of range\n", ple_raw);
        return false;
    }
    m->n_embd_ple    = (int)ple_raw;
    m->kv_from_start = m->n_layer;
    if (shared_kv > 0) {
        // llama-model.cpp's reuse callback: layers at or past
        // n_layer - shared_kv_layers own no cache and read the LAST KV
        // layer of their own sliding/full type, which is
        // (kv_from_start - 2) for sliding and (kv_from_start - 1) for full.
        m->kv_from_start = m->n_layer - shared_kv;
        if (m->kv_from_start < 2) {
            bind_err(m, "error: gemma4 shared_kv_layers=%d leaves no "
                    "KV-owning layers\n", shared_kv);
            return false;
        }
    }
    if (m->n_embd_ple > 0 || m->kv_from_start < m->n_layer)
        // E-series: per-layer embeddings and/or shared-KV layers. Verified
        // against llama.cpp b10076 on gemma-4-E4B-it Q4_K_M — greedy
        // agreement is at the quantisation noise floor (the same profile a
        // long-verified dense model shows), not exact token identity.
        // CPU and CUDA, byte-identical to each other.
        bind_note(m, "gemma4: E-series (per-layer embeddings%s); validated "
                "at the quantization noise floor, not token-identically "
                "(docs/model-support.md)\n",
                m->kv_from_start < m->n_layer ? " + shared KV" : "");
    else if (gguf_get_u32(g, AK("expert_count"), 0) > 0)
        // The MoE variant used to print the dense line below, which read as
        // a llama.cpp token-identity claim this file never earned (lab,
        // 2026-10-17, on gemma-4-26B-A4B-it). Its evidence is its own.
        // R3.83: that check ran on today's expert route; CUDA's default for
        // Q4_0 experts is now moe-limb, whose products are not those bits
        bind_note(m, "gemma4: MoE variant (dual-branch FFN): CUDA and CPU "
                "verified identical on gemma-4-26B-A4B-it on today's expert route "
                "(on CUDA, Q4_0 experts take moe-limb by default; RUNNER_MOE_LIMB=0 "
                "is that route); the dense variant's token-identity check does not "
                "cover it (docs/moe-support.md)\n");
    else
        bind_note(m, "gemma4: dense variant verified token-identical in greedy decoding on the official GGUF; unofficial dequant conversions may still produce garbage, prefer official files\n");
    m->embd_scale    = sqrtf((float)m->n_embd);
    m->ffn_act       = ACT_GELU;
    m->v_rmsnorm     = true;
    m->attn_scale    = 1.0f;
    // thinking-tuned: responses interleave <|channel>thought ... <channel|>
    // reasoning blocks with the answer text (split out by think_feed)
    m->think_open    = "<|channel>thought";
    m->think_close   = "<channel|>";
    m->logit_softcap = gguf_get_f32(g, AK("final_logit_softcapping"), 0.0f);
    m->swa_window    = (int)gguf_get_u32(g, AK("attention.sliding_window"), 0);
    m->rms_eps       = gguf_get_f32(g, AK("attention.layer_norm_rms_epsilon"), 1e-6f);
    m->rope_base     = gguf_get_f32(g, AK("rope.freq_base"), 1000000.0f);
    m->head_dim      = (int)gguf_get_u32(g, AK("attention.key_length"), 512);
    m->rope_dim      = (int)gguf_get_u32(g, AK("rope.dimension_count"), m->head_dim);
    m->rope_dim_local = (int)gguf_get_u32(g, AK("rope.dimension_count_swa"), m->rope_dim);
    int hd_swa       = (int)gguf_get_u32(g, AK("attention.key_length_swa"), m->head_dim);
    // The generic sliding-window block above already built a table from
    // the same keys; this branch rebuilds it with the family's rules, so
    // the first one is released rather than stranded (one leak per load,
    // including every swap reload in --serve).
    free(m->l_is_swa);
    m->l_is_swa   = calloc(m->n_layer, sizeof(bool));
    m->l_head_kv  = calloc(m->n_layer, sizeof(int));
    m->l_head_dim = calloc(m->n_layer, sizeof(int));
    m->l_rope_dim = calloc(m->n_layer, sizeof(int));
    if (!m->l_is_swa || !m->l_head_kv || !m->l_head_dim || !m->l_rope_dim)
        return false;
    gguf_kv *swa_arr = gguf_get(g, AK("attention.sliding_window_pattern"));
    // per-layer arrays must have the element width we index with — a
    // converter that writes e.g. I32 booleans would misparse every layer.
    // (head_count_kv goes through gguf_get_u32_idx below, which does its
    // own type validation and reads elements without assuming alignment.)
    if (swa_arr && swa_arr->arr_type != GGUF_T_BOOL &&
        swa_arr->arr_type != GGUF_T_U8 && swa_arr->arr_type != GGUF_T_I8)
        swa_arr = NULL;
    for (int i = 0; i < m->n_layer; i++) {
        bool swa = swa_arr && swa_arr->arr_raw && (uint64_t)i < swa_arr->arr_n
                   ? ((const uint8_t *)swa_arr->arr_raw)[i] != 0 : false;
        m->l_is_swa[i]   = swa && m->swa_window > 0;
        m->l_head_dim[i] = swa ? hd_swa : m->head_dim;
        // The rotated-dim count must come from the SAME choice that picks
        // the frequency table: rope_apply reads rope_inv_freq_local only
        // for a layer model_is_swa() says is sliding, and that predicate
        // is window-gated. Selecting on the raw pattern bit instead would
        // pair the local dim count with the global table on a file that
        // declares a sliding pattern and no window.
        m->l_rope_dim[i] = m->l_is_swa[i] ? m->rope_dim_local : m->rope_dim;
        // A GGUF array is packed at whatever offset it landed on, so it
        // is NOT aligned for the element type: casting arr_raw to
        // uint32_t* and indexing it is a misaligned load (UBSan flagged
        // exactly this on the committed gemma4-hetero fixture). The
        // per-index getter reads elements with memcpy and validates the
        // element type and range in one place, which is where that
        // knowledge belongs.
        m->l_head_kv[i]  = (int)gguf_get_u32_idx(
            g, AK("attention.head_count_kv"), (uint64_t)i,
            (uint32_t)m->n_head_kv);
        // Per-layer kv-head / head-dim / rope-dim come from untrusted
        // per-layer keys and feed the same attention divisors and index
        // arithmetic as the scalar path (kv_dim / hd, n_head / n_head_kv,
        // and the pair index inside a head). A zero or non-dividing value
        // would divide-by-zero on the first token; rope rotates
        // rope_dim/2 PAIRS inside each head, so a rope dim wider than the
        // head runs off the end of the last head's q/k row (the scalar
        // gate below bounds rope_dim against head_dim, but never saw
        // rope.dimension_count_swa against key_length_swa) — reject at
        // load instead.
        // A removed attention (head_count 0 at this block) legitimately
        // has head_count_kv 0 too; the removal gate below checks that
        // pairing. Every other zero is the malformed geometry this
        // rejects.
        bool attn_gone = m->l_no_attn && m->l_no_attn[i] && m->l_head_kv[i] == 0;
        if (!attn_gone &&
           (m->l_head_dim[i] < 1 || m->l_head_kv[i] < 1 ||
            m->n_head < 1 || m->l_head_kv[i] > m->n_head ||
            m->n_head % m->l_head_kv[i] != 0 ||
            m->l_rope_dim[i] < 0 || m->l_rope_dim[i] > m->l_head_dim[i] ||
            (int64_t)m->n_head * m->l_head_dim[i] > MDL_DIM_MAX)) {
            bind_err(m, "error: invalid gemma4 per-layer geometry at "
                    "blk.%d (head_dim=%d head_count_kv=%d rope_dim=%d, "
                    "n_head=%d)\n",
                    i, m->l_head_dim[i], m->l_head_kv[i], m->l_rope_dim[i],
                    m->n_head);
            return false;
        }
    }
    // Shared-KV map. Identity for the layers that own a cache; every
    // later layer points at the last KV-owning layer of its own type.
    // n_layer is bounded above; the local keeps that range visible to the
    // allocator call across the intervening stores to *m.
    size_t nl = (size_t)(unsigned)m->n_layer;
    m->kv_src = calloc(nl ? nl : 1, sizeof(int));
    if (!m->kv_src) return false;
    for (int i = 0; i < m->n_layer; i++) {
        m->kv_src[i] = i;
        if (i < m->kv_from_start) continue;
        int src = m->kv_from_start - (m->l_is_swa[i] ? 2 : 1);
        if (src < 0 || m->l_head_dim[src] != m->l_head_dim[i] ||
            m->l_head_kv[src] != m->l_head_kv[i]) {
            // a source whose KV geometry differs would be read with the
            // wrong row stride — refuse rather than reinterpret bytes
            bind_err(m, "error: gemma4 shared-KV layer %d maps to %d "
                    "with mismatched KV geometry\n", i, src);
            return false;
        }
        m->kv_src[i] = src;
    }
    return true;
}

// Granite: its embedding, residual, attention and logit multipliers.
static bool bind_meta_granite(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    // granite (IBM Granite dense, 3.x/4.1; reference: llama.cpp b10353
    // src/models/granite.cpp + build_inp_embd). The four muP scalars are
    // the whole family quirk — and running the arch llama-style without
    // them is exactly why it sat on the wrong-math refusal list:
    //   * embeddings x embedding_scale (build_inp_embd);
    //   * kq_scale is the FIXED attention.scale value, not 1/sqrt(hd);
    //   * BOTH branch outputs x residual_scale before their residual
    //     adds (granite.cpp:241/301);
    //   * final logits x 1/logit_scale — llama.cpp DIVIDES where the
    //     runner's knob multiplies, so store the reciprocal.
    // Rope is adjacent-pair (LLAMA_ROPE_TYPE_NORM, like llama), gated by
    // rope.scaling.finetuned which defaults ON; a NoPE granite export is
    // refused rather than mis-rotated. granitemoe is a different arch id and
    // stays unadmitted; granitehybrid has its own binder below.
    m->rope_neox   = false;
    m->embd_scale  = gguf_get_f32(g, AK("embedding_scale"), 1.0f);
    m->attn_scale  = gguf_get_f32(g, AK("attention.scale"), 0.0f);
    m->resid_scale = gguf_get_f32(g, AK("residual_scale"), 1.0f);
    float ls = gguf_get_f32(g, AK("logit_scale"), 0.0f);
    if (ls > 0.0f) m->logit_scale = 1.0f / ls;
    if (!gguf_get_bool(g, AK("rope.scaling.finetuned"), true)) {
        bind_err(m, "error: granite export disables rope "
                "(rope.scaling.finetuned=false) — unsupported layout\n");
        return false;
    }
    return true;
}

// Granite hybrid: the Granite multipliers, the Mamba-2 geometry and which
// blocks are recurrent.
static bool bind_meta_granitehybrid(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    // Granite-4 h-series (granitehybrid): Mamba-2 recurrent layers
    // interleaved with GQA attention, per-layer typed off the
    // attention.head_count_kv ARRAY (0 => recurrent). Reference: llama.cpp
    // b10353 src/models/granite-hybrid.cpp + mamba-base.cpp
    // build_mamba2_layer + ggml_ssm_scan (scalar-per-head branch). The four
    // granite muP scalars apply exactly as the dense arch
    // (embedding/attention/residual/logit); the MoE FFN (softmax top-k over
    // fused experts + an always-on shared expert) is configured by the
    // generic MoE block below. Rope is gated by rope.scaling.finetuned —
    // NoPE when false, which the certified granite-4.0-h-small sets; when
    // true the attention layers rope adjacent-pair like dense granite.
    m->granite_hybrid = true;
    m->rope_neox   = false;
    m->embd_scale  = gguf_get_f32(g, AK("embedding_scale"), 1.0f);
    m->attn_scale  = gguf_get_f32(g, AK("attention.scale"), 0.0f);
    m->resid_scale = gguf_get_f32(g, AK("residual_scale"), 1.0f);
    float ls = gguf_get_f32(g, AK("logit_scale"), 0.0f);
    if (ls > 0.0f) m->logit_scale = 1.0f / ls;
    // rope gate: llama.cpp builds no positions and applies no rope when
    // rope.scaling.finetuned is false (granite-4.0-h sets it false, so its
    // four attention layers are NoPE — position comes from the Mamba
    // layers). Express that with the NoPE-every-layer knob; attention
    // temperature stays off (attn_temp_scale == 0), so model_layer_ropes
    // returning false is the whole effect. Set AFTER a value the generic
    // Llama-4 no_rope read below would otherwise clobber (that read now
    // defaults to the current value, preserving this — see its comment).
    if (!gguf_get_bool(g, AK("rope.scaling.finetuned"), true))
        m->no_rope_layer_step = 1;
    // Mamba-2 geometry (NOT the Gated DeltaNet ratios qwen35 checks):
    // inner = 2*n_embd = n_head * head_dim, groups partition the heads and
    // evenly divide the inner dim.
    m->ssm.conv_kernel = (int)gguf_get_u32(g, AK("ssm.conv_kernel"), 0);
    m->ssm.inner       = (int)gguf_get_u32(g, AK("ssm.inner_size"), 0);
    m->ssm.state       = (int)gguf_get_u32(g, AK("ssm.state_size"), 0);
    m->ssm.v_heads     = (int)gguf_get_u32(g, AK("ssm.time_step_rank"), 0);
    m->ssm.groups      = (int)gguf_get_u32(g, AK("ssm.group_count"), 0);
    if (m->ssm.conv_kernel <= 0 || m->ssm.conv_kernel > 8 ||
        m->ssm.inner <= 0 || m->ssm.inner > MDL_DIM_MAX ||
        m->ssm.state <= 0 || m->ssm.state > MDL_DIM_MAX ||
        m->ssm.v_heads <= 0 || m->ssm.groups <= 0 ||
        m->ssm.inner % m->ssm.v_heads != 0 ||
        m->ssm.v_heads % m->ssm.groups != 0 ||
        m->ssm.inner % m->ssm.groups != 0 ||
        m->ssm.inner != 2 * m->n_embd) {
        bind_err(m, "error: invalid granitehybrid Mamba-2 geometry "
                "(conv_kernel=%d inner=%d state=%d heads=%d groups=%d, "
                "n_embd=%d)\n", m->ssm.conv_kernel, m->ssm.inner,
                m->ssm.state, m->ssm.v_heads, m->ssm.groups, m->n_embd);
        return false;
    }
    // Per-layer attention typing from the head_count_kv ARRAY. Recurrent
    // layers publish 0 (no KV rows); attention layers a real GQA count.
    // Build the per-layer geometry the KV allocator and attention path read
    // (identity head_dim, no shared KV), and set the scalar n_head_kv to a
    // representative attention value so the general geometry gate (which
    // predates the per-layer arrays) still passes.
    size_t nl = (size_t)(unsigned)m->n_layer;
    m->l_head_kv  = calloc(nl, sizeof(int));
    m->l_head_dim = calloc(nl, sizeof(int));
    m->l_rope_dim = calloc(nl, sizeof(int));
    if (!m->l_head_kv || !m->l_head_dim || !m->l_rope_dim) return false;
    int attn_kv = 0;
    for (int i = 0; i < m->n_layer; i++) {
        int kv = (int)gguf_get_u32_idx(g, AK("attention.head_count_kv"),
                                       (uint64_t)i, 0);
        m->l_head_kv[i]  = kv;
        m->l_head_dim[i] = m->head_dim;
        m->l_rope_dim[i] = m->rope_dim;
        if (kv > 0) {
            if (kv > m->n_head || m->n_head % kv != 0) {
                bind_err(m, "error: granitehybrid blk.%d head_count_kv "
                        "%d does not divide n_head %d\n", i, kv, m->n_head);
                return false;
            }
            if (attn_kv == 0) attn_kv = kv;
            else if (kv != attn_kv) {
                bind_err(m, "error: granitehybrid attention layers "
                        "disagree on head_count_kv (%d vs %d)\n",
                        attn_kv, kv);
                return false;
            }
        }
    }
    if (attn_kv == 0) {
        bind_err(m, "error: granitehybrid has no attention layers "
                "(every attention.head_count_kv entry is 0)\n");
        return false;
    }
    m->n_head_kv = attn_kv;
    int n_attn = 0;
    for (int i = 0; i < m->n_layer; i++) if (m->l_head_kv[i] > 0) n_attn++;
    bind_note(m, "granitehybrid: Mamba-2 hybrid (%d recurrent + %d "
            "attention layers); greedy output validated on "
            "granite-4.0-h-small at Q4_K and Q8_0: token-identical on "
            "high-confidence prompts, diverging only at genuine near-ties "
            "(docs/model-support.md)\n",
            m->n_layer - n_attn, n_attn);
    return true;
}

// Liquid LFM2 / LFM2.5 (lfm2) and their MoE siblings (lfm2moe): short-
// convolution layers interleaved with GQA attention, typed per layer off the
// attention.head_count_kv ARRAY (0 => short convolution). Attention layers
// carry per-head QK RMS norms and NeoX rope; every layer has the same gated
// SiLU FFN (or, in lfm2moe past the leading dense blocks, sigmoid-routed
// experts with a selection bias, configured by the generic MoE block). The
// final norm is stored as token_embd_norm and the output is tied. The
// recurrent state is the convolution ring alone: shortconv.l_cache - 1
// values of B*x per channel, kept in ssm_conv_state like the Mamba-2 ring
// with no SSD state beside it. Reference: transformers modeling_lfm2.py
// (Lfm2ShortConv) and llama.cpp src/models/lfm2.cpp.
static bool bind_meta_lfm2(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    m->lfm2 = true;
    m->rope_neox = true;
    m->ssm.conv_kernel = (int)gguf_get_u32(g, AK("shortconv.l_cache"), 0);
    m->ssm.inner = m->n_embd;     // the ring is one value per hidden channel
    m->ssm.state = m->ssm.groups = m->ssm.v_heads = 0;
    if (m->ssm.conv_kernel < 2 || m->ssm.conv_kernel > 8) {
        bind_err(m, "error: %s shortconv.l_cache %d outside [2, 8]\n",
                arch, m->ssm.conv_kernel);
        return false;
    }
    size_t nl = (size_t)(unsigned)m->n_layer;
    m->l_head_kv  = calloc(nl, sizeof(int));
    m->l_head_dim = calloc(nl, sizeof(int));
    m->l_rope_dim = calloc(nl, sizeof(int));
    if (!m->l_head_kv || !m->l_head_dim || !m->l_rope_dim) return false;
    int attn_kv = 0, n_attn = 0;
    for (int i = 0; i < m->n_layer; i++) {
        int kv = (int)gguf_get_u32_idx(g, AK("attention.head_count_kv"),
                                       (uint64_t)i, 0);
        m->l_head_kv[i]  = kv;
        m->l_head_dim[i] = m->head_dim;
        m->l_rope_dim[i] = m->rope_dim;
        if (kv == 0) continue;
        n_attn++;
        if (kv > m->n_head || m->n_head % kv != 0) {
            bind_err(m, "error: %s blk.%d head_count_kv %d does not "
                    "divide n_head %d\n", arch, i, kv, m->n_head);
            return false;
        }
        if (attn_kv == 0) attn_kv = kv;
        else if (kv != attn_kv) {
            bind_err(m, "error: %s attention layers disagree on "
                    "head_count_kv (%d vs %d)\n", arch, attn_kv, kv);
            return false;
        }
    }
    if (n_attn == 0 || n_attn == m->n_layer) {
        bind_err(m, "error: %s needs both attention and short-convolution "
                "layers (head_count_kv lists %d attention of %d)\n",
                arch, n_attn, m->n_layer);
        return false;
    }
    m->n_head_kv = attn_kv;
    // lfm2moe: the leading blocks keep a dense FFN (LFM2.5-24B-A2B and
    // 8B-A1B: two), the rest route over the experts
    m->n_dense_lead = (int)gguf_get_u32(g, AK("leading_dense_block_count"), 0);
    if (m->n_dense_lead < 0 || m->n_dense_lead > m->n_layer) {
        bind_err(m, "error: %s leading_dense_block_count %d outside [0, %d]\n",
                arch, m->n_dense_lead, m->n_layer);
        return false;
    }
    bind_note(m, "%s: short-convolution hybrid (%d convolution + %d "
            "attention layers)\n", arch, m->n_layer - n_attn, n_attn);
    return true;
}

// LFM2's short-convolution mixer. attn_norm (an) is the operator norm and
// ffn_norm (fn) the FFN input norm, both converted in the shared norm tail;
// this binds the three convolution tensors and, as the Mamba-2 binder does,
// the dense FFN a recurrent layer carries (the shared dense binding below
// reaches attention layers only).
static bool bind_lfm2_mixer(model_t *m, gguf_file *g, layer_t *l, int i, bool *okp) {
    bool ok = *okp;
    int E = m->n_embd, K = m->ssm.conv_kernel;
    l->ssm_in   = need_tensor(g, "blk.%d.shortconv.in_proj.weight", i, &ok);
    l->ssm_conv = need_tensor(g, "blk.%d.shortconv.conv.weight", i, &ok);
    l->ssm_out  = need_tensor(g, "blk.%d.shortconv.out_proj.weight", i, &ok);
    if (!ok) return false;
    if (opt_tensor(g, "blk.%d.shortconv.conv.bias", i) ||
        opt_tensor(g, "blk.%d.shortconv.in_proj.bias", i) ||
        opt_tensor(g, "blk.%d.shortconv.out_proj.bias", i)) {
        bind_err(m, "error: lfm2 blk.%d carries a short-convolution bias; "
                 "only conv_bias=false files are supported\n", i);
        return false;
    }
    if (!check_shape(l->ssm_in, E, 3 * E, "shortconv.in_proj", i) ||
        !check_shape(l->ssm_conv, K, E, "shortconv.conv", i) ||
        !check_shape(l->ssm_out, E, E, "shortconv.out_proj", i))
        return false;
    l->ssm_conv_w = tensor_to_f32(l->ssm_conv, (size_t)K * E, &ok);
    if (!ok) return false;
    if (m->n_expert == 0 || i < m->n_dense_lead) {
        l->w_gate = need_tensor(g, "blk.%d.ffn_gate.weight", i, &ok);
        l->w_up   = need_tensor(g, "blk.%d.ffn_up.weight", i, &ok);
        if (!ok) return false;
        if (!check_shape(l->w_gate, E, l->n_ff, "ffn_gate", i) ||
            !check_shape(l->w_up,   E, l->n_ff, "ffn_up",   i))
            return false;
    }
    *okp = ok;
    return true;
}

// Nemotron 3.5 Bolt publishes expert_used_count and expert_feed_forward_length
// as per-layer arrays, 0 on the blocks without experts; Nano, Lightning and
// Super publish one value each, which gguf_get_u32_idx reads the same at every
// index. The expert blocks are the ones feed_forward_length marks, as the block
// typing below reads them. Out: the top-k, which every expert block must agree
// on (no published file varies it, and no path here routes a per-layer top-k),
// and the widest and narrowest expert; the widest sizes scratch, as n_ff does
// for the dense width, and each block binds its own (layer_t.n_ff_exp). A zero
// on an expert block comes back as 0, for the expert config check to name.
static bool nh_moe_expert_arrays(const model_t *m, gguf_file *g, const char *arch,
                                 int *used, int *ff_max, int *ff_min) {
    char kff[128], kkv[128], kused[128], kexp[128];
    meta_key(kff, sizeof kff, arch, "feed_forward_length");
    meta_key(kkv, sizeof kkv, arch, "attention.head_count_kv");
    meta_key(kused, sizeof kused, arch, "expert_used_count");
    meta_key(kexp, sizeof kexp, arch, "expert_feed_forward_length");
    const char *keys[2] = { kused, kexp };
    bool arr[2];
    for (int k = 0; k < 2; k++) {
        gguf_kv *kv = gguf_get(g, keys[k]);
        arr[k] = kv && kv->type == GGUF_T_ARR;
        if (arr[k] && kv->arr_n != (uint64_t)m->n_layer) {
            fprintf(stderr, "error: nemotron_h_moe %s has %llu entries for %d "
                    "layers\n", keys[k], (unsigned long long)kv->arr_n, m->n_layer);
            return false;
        }
    }
    int u_lo = 0, u_hi = 0, f_lo = 0, f_hi = 0, n_moe = 0;
    for (int i = 0; i < m->n_layer; i++) {
        bool moe = gguf_get_u32_idx(g, kkv, (uint64_t)i, 0) == 0 &&
                   gguf_get_u32_idx(g, kff, (uint64_t)i, 0) > 0;
        uint32_t u = gguf_get_u32_idx(g, kused, (uint64_t)i, 0);
        uint32_t f = gguf_get_u32_idx(g, kexp, (uint64_t)i, 0);
        if (!moe) {
            if ((arr[0] && u != 0) || (arr[1] && f != 0)) {
                fprintf(stderr, "error: nemotron_h_moe blk.%d has no experts, but "
                        "expert_used_count %u and expert_feed_forward_length %u\n",
                        i, u, f);
                return false;
            }
            continue;
        }
        int ui = u > INT_MAX ? INT_MAX : (int)u, fi = f > INT_MAX ? INT_MAX : (int)f;
        if (n_moe++ == 0) { u_lo = u_hi = ui; f_lo = f_hi = fi; continue; }
        if (ui < u_lo) u_lo = ui;
        if (ui > u_hi) u_hi = ui;
        if (fi < f_lo) f_lo = fi;
        if (fi > f_hi) f_hi = fi;
    }
    if (u_lo != u_hi) {
        fprintf(stderr, "error: nemotron_h_moe expert_used_count differs between "
                "layers (%d to %d): a per-layer top-k has no path here\n", u_lo, u_hi);
        return false;
    }
    *used = u_lo;
    *ff_max = f_lo > 0 ? f_hi : 0;
    *ff_min = f_lo;
    return true;
}

// The routed-expert router's gating and grouping, for every MoE family
// (R6.68.62): a gating function this build implements, and group-limited
// top-k over groups that divide the experts evenly and keep enough groups to
// hold n_expert_used picks. bind_meta_moe checked these and skipped
// nemotron_h, whose binder read the same keys and checked neither.
static bool moe_router_ok(model_t *m) {
    if (m->expert_gating < EXPERT_GATE_NONE ||
        m->expert_gating > EXPERT_GATE_SQRT_SOFTPLUS) {
        bind_err(m, "error: unknown expert_gating_func %d\n", m->expert_gating);
        return false;
    }
    if (m->n_expert_used > MOE_USED_MAX) {
        bind_err(m, "error: the router picks %d experts a token, past the %d "
                "a token's selection holds\n", m->n_expert_used, MOE_USED_MAX);
        return false;
    }
    if (m->n_expert_groups < 1 || m->n_group_used < 1 ||
        m->n_group_used > m->n_expert_groups ||
        m->n_expert % m->n_expert_groups != 0 ||
        (long)m->n_group_used * (m->n_expert / m->n_expert_groups)
            < m->n_expert_used) {
        bind_err(m, "error: invalid MoE expert grouping "
                "(experts=%d groups=%d used_groups=%d used=%d)\n",
                m->n_expert, m->n_expert_groups, m->n_group_used,
                m->n_expert_used);
        return false;
    }
    return true;
}

// Nemotron-H, dense and MoE: the Mamba-2 geometry, the block types and the
// expert routing.
static bool bind_meta_nemotron_h(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    bool nh_moe = m->ad->id == ARCH_NEMOTRON_H_MOE;
    int ff_exp_min = 0;   // nemotron_h_moe: the narrowest expert (Bolt varies it)
    // Nemotron-H (NVIDIA Nemotron-Nano-9B-v2): a Mamba-2 / attention / MLP
    // hybrid. Each block is EXACTLY ONE of three kinds (mutually exclusive,
    // one pre-norm + one residual), typed off two per-layer arrays:
    //   recurrent (SSM) : head_count_kv[i] == 0 && feed_forward_length[i] == 0
    //   attention       : head_count_kv[i]  > 0  (feed_forward_length 0)
    //   MLP             : feed_forward_length[i] > 0
    // Unlike granitehybrid this family is NON-MoE (dense gate-less
    // squared-ReLU MLP) and carries NO muP scalars — embedding/attention/
    // residual/logit scales stay at their off defaults; attention kq_scale
    // is the plain 1/sqrt(head_dim). Reference: llama.cpp b10353
    // src/models/nemotron-h.cpp + mamba-base.cpp — the SAME ggml_ssm_scan
    // the granite path certifies, here exercising the n_group>1 grouped
    // B/C broadcast (Nano: n_group=8), which mamba2_ssd_step already
    // implements (g = h / (n_head/n_group)).
    m->nemotron_h = true;
    m->ffn_relu2  = true;      // gate-less MLP: down(relu(up(x))^2)
    m->rope_neox  = false;
    // NoPE: nemotron-h.cpp applies no rope to its attention layers (position
    // comes from the Mamba layers), and the export marks this with
    // rope.scaling.finetuned=false — the SAME gate llama.cpp's granite path
    // uses. A finetuned-rope export would rope the attention layers, a
    // layout this tracer has not certified: refuse rather than mis-rotate.
    if (gguf_get_bool(g, AK("rope.scaling.finetuned"), false)) {
        bind_err(m, "error: nemotron_h with rope.scaling.finetuned=true "
                "(rope on attention layers) is not certified\n");
        return false;
    }
    m->no_rope_layer_step = 1;   // NoPE every layer
    // Mamba-2 geometry. NOTE: nemotron does NOT satisfy granite's
    // inner==2*n_embd (Nano-9B-v2: inner=10240, n_embd=4480), so that
    // assertion is deliberately absent here.
    m->ssm.conv_kernel = (int)gguf_get_u32(g, AK("ssm.conv_kernel"), 0);
    m->ssm.inner       = (int)gguf_get_u32(g, AK("ssm.inner_size"), 0);
    m->ssm.state       = (int)gguf_get_u32(g, AK("ssm.state_size"), 0);
    m->ssm.v_heads     = (int)gguf_get_u32(g, AK("ssm.time_step_rank"), 0);
    m->ssm.groups      = (int)gguf_get_u32(g, AK("ssm.group_count"), 0);
    if (m->ssm.conv_kernel <= 0 || m->ssm.conv_kernel > 8 ||
        m->ssm.inner <= 0 || m->ssm.inner > MDL_DIM_MAX ||
        m->ssm.state <= 0 || m->ssm.state > MDL_DIM_MAX ||
        m->ssm.v_heads <= 0 || m->ssm.groups <= 0 ||
        m->ssm.inner % m->ssm.v_heads != 0 ||
        m->ssm.v_heads % m->ssm.groups != 0 ||
        m->ssm.inner % m->ssm.groups != 0) {
        bind_err(m, "error: invalid nemotron_h Mamba-2 geometry "
                "(conv_kernel=%d inner=%d state=%d heads=%d groups=%d)\n",
                m->ssm.conv_kernel, m->ssm.inner, m->ssm.state,
                m->ssm.v_heads, m->ssm.groups);
        return false;
    }
    // nemotron_h_moe (Nemotron-3.5 Lightning): the MLP blocks are a gate-less
    // squared-ReLU MoE — a router, gate-less routed experts (relu(up)^2, no
    // gate branch), and an always-on gate-less shared expert. Routing reuses
    // the general moe_route (group/scale/norm); only the activation differs.
    // The router is SIGMOID: the publisher's NemotronHTopkRouter is a sigmoid
    // over the router logits, selection adds e_score_correction_bias
    // (exp_probs_b), then the selected weights are normalized and scaled.
    // The published GGUFs carry no expert_gating_func key (llama.cpp's
    // nemotron-h-moe graph hardcodes sigmoid), and until 2026-11-03 this read
    // a missing key as softmax: on the real Q8_0 Runner scored a perplexity of
    // 18.31 where llama.cpp scored 11.73, top-1 agreement 63% (the lab's R4.29
    // row). A file that does declare the key keeps it.
    if (nh_moe) {
        m->n_expert        = (int)gguf_get_u32(g, AK("expert_count"), 0);
        if (!nh_moe_expert_arrays(m, g, arch, &m->n_expert_used, &m->n_ff_exp, &ff_exp_min))
            return false;
        m->n_ff_shexp      = (int)gguf_get_u32(g, AK("expert_shared_feed_forward_length"), 0);
        m->n_expert_groups = (int)gguf_get_u32(g, AK("expert_group_count"), 1);
        m->n_group_used    = (int)gguf_get_u32(g, AK("expert_group_used_count"), 1);
        m->expert_gating   = (int)gguf_get_u32(g, AK("expert_gating_func"),
                                               EXPERT_GATE_SIGMOID);
        if (m->expert_gating == EXPERT_GATE_NONE)
            m->expert_gating = EXPERT_GATE_SIGMOID;
        m->expert_w_scale  = gguf_get_f32(g, AK("expert_weights_scale"), 1.0f);
        m->expert_norm_w   = gguf_get_bool(g, AK("expert_weights_norm"), true);
        // Nemotron 3.5 Super and Bolt (LatentMoE): the routed experts run at
        // moe_latent_size, between ffn_latent_down and ffn_latent_up. Absent
        // (Nano, Lightning) it reads 0 and the experts run at n_embd as before.
        uint32_t lat = gguf_get_u32(g, AK("moe_latent_size"), 0);
        m->moe_latent = lat <= (uint32_t)m->n_embd ? (int)lat : -1;
        if (m->moe_latent < 0) {
            bind_err(m, "error: nemotron_h_moe moe_latent_size %u is wider "
                    "than n_embd %d\n", lat, m->n_embd);
            return false;
        }
        // The expert count only sizes heap scratch (Super routes over 512).
        // The selected count also fills the per-token selection arrays,
        // which moe_router_ok holds it to (MOE_USED_MAX).
        if (m->n_expert <= 0 || m->n_expert > MOE_EXPERTS_MAX ||
            m->n_expert_used <= 0 || m->n_expert_used > m->n_expert ||
            m->n_ff_exp <= 0 || m->n_ff_exp > MDL_DIM_MAX ||
            m->n_ff_shexp < 0 || m->n_ff_shexp > MDL_DIM_MAX ||
            m->expert_gating < EXPERT_GATE_NONE ||
            m->expert_gating > EXPERT_GATE_SQRT_SOFTPLUS) {
            bind_err(m, "error: invalid nemotron_h_moe expert config "
                    "(count=%d used=%d exp_ff=%d shexp_ff=%d gating=%d)\n",
                    m->n_expert, m->n_expert_used, m->n_ff_exp,
                    m->n_ff_shexp, m->expert_gating);
            return false;
        }
        if (!moe_router_ok(m)) return false;
    }
    // Per-layer typing off the head_count_kv ARRAY (0 => not attention).
    size_t nl = (size_t)(unsigned)m->n_layer;
    m->l_head_kv  = calloc(nl, sizeof(int));
    m->l_head_dim = calloc(nl, sizeof(int));
    m->l_rope_dim = calloc(nl, sizeof(int));
    if (!m->l_head_kv || !m->l_head_dim || !m->l_rope_dim) return false;
    int attn_kv = 0, n_attn = 0, n_rec = 0, n_mlp = 0, max_ff = 0;
    for (int i = 0; i < m->n_layer; i++) {
        int kv = (int)gguf_get_u32_idx(g, AK("attention.head_count_kv"),
                                       (uint64_t)i, 0);
        int ff = (int)gguf_get_u32_idx(g, AK("feed_forward_length"),
                                       (uint64_t)i, 0);
        m->l_head_kv[i]  = kv;
        m->l_head_dim[i] = m->head_dim;
        m->l_rope_dim[i] = m->rope_dim;
        if (kv > 0) {
            if (kv > m->n_head || m->n_head % kv != 0) {
                bind_err(m, "error: nemotron_h blk.%d head_count_kv %d "
                        "does not divide n_head %d\n", i, kv, m->n_head);
                return false;
            }
            if (attn_kv == 0) attn_kv = kv;
            else if (kv != attn_kv) {
                bind_err(m, "error: nemotron_h attention layers disagree "
                        "on head_count_kv (%d vs %d)\n", attn_kv, kv);
                return false;
            }
            n_attn++;
        } else if (ff > 0) { n_mlp++; if (ff > max_ff) max_ff = ff; }
        else n_rec++;
    }
    // feed_forward_length is a per-layer array with 0 on the SSM/attention
    // blocks; the generic array-max fallback bails on any 0 entry, so set
    // the model-wide FFN width (buffer sizing + the >0 hyperparam gate)
    // from the max over the MLP blocks here.
    m->n_ff = max_ff;
    m->ffn_var = true;
    if (attn_kv == 0) {
        bind_err(m, "error: nemotron_h has no attention layers\n");
        return false;
    }
    if (n_rec == 0) {
        bind_err(m, "error: nemotron_h has no recurrent (Mamba-2) "
                "layers — not a hybrid\n");
        return false;
    }
    m->n_head_kv = attn_kv;
    if (nh_moe)
        bind_note(m, "nemotron_h_moe: Mamba-2 hybrid (%d recurrent + %d "
                "attention + %d MoE layers, n_group=%d grouped scan) — %d/%d "
                "gate-less squared-ReLU experts + always-on shared expert, "
                "NoPE attention\n", n_rec, n_attn, n_mlp, m->ssm.groups,
                m->n_expert_used, m->n_expert);
    // Bolt's widths vary by layer (ff_exp_min below the widest)
    if (nh_moe && m->moe_latent > 0 && ff_exp_min == m->n_ff_exp)
        bind_note(m, "nemotron_h_moe: LatentMoE, the routed experts run at "
                "width %d (n_embd %d), %d wide\n", m->moe_latent, m->n_embd,
                m->n_ff_exp);
    else if (nh_moe && m->moe_latent > 0)
        bind_note(m, "nemotron_h_moe: LatentMoE, the routed experts run at "
                "width %d (n_embd %d), %d to %d wide by layer\n", m->moe_latent,
                m->n_embd, ff_exp_min, m->n_ff_exp);
    else if (nh_moe && ff_exp_min != m->n_ff_exp)
        bind_note(m, "nemotron_h_moe: the routed experts run %d to %d wide by "
                "layer\n", ff_exp_min, m->n_ff_exp);
    if (!nh_moe)
        bind_note(m, "nemotron_h: Mamba-2 hybrid (%d recurrent + %d attention "
                "+ %d MLP layers, n_group=%d grouped scan): NON-MoE, NoPE "
                "attention, gate-less squared-ReLU MLP; greedy output validated "
                "on Nemotron-Nano-9B-v2 Q8_0 (docs/model-support.md)\n",
                n_rec, n_attn, n_mlp, m->ssm.groups);
    return true;
}

// Muse-Glimmer: its norms, gates, sliding layers and the self-addressed
// reasoning turn.
static bool bind_meta_muse(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    // muse-glimmer (Meta Muse Glimmer 30B). Transcribed from llama.cpp
    // b10353 src/models/muse-glimmer.cpp, not inferred:
    //   * weightless RMS norm on the embedding row, no embedding scale;
    //   * afmoe's output-gated attention (blk.N.attn_gate, sigmoid
    //     between SDPA out and o_proj) plus qwen3-style per-head QK
    //     norms (conversion folds qk_scale_factor into attn_q_norm and
    //     ships attn_k_norm as identity);
    //   * sandwich norms at a FIXED 1e-8 eps (llama.cpp hardcodes
    //     post_norm_eps) while the pre-norms keep the declared epsilon;
    //   * SWA with a per-layer bool pattern array (30B: 3 local : 1
    //     global); rope runs ONLY on the sliding layers — llama.cpp maps
    //     this arch to LLAMA_ROPE_TYPE_NORM, i.e. adjacent-pair like
    //     llama — at freq_base_swa, seeded from the MAIN base exactly
    //     like gpt-oss; the full-attention layers are NoPE;
    //   * final logits: x logit_scale (a required key), then softcap.
    m->attn_out_gate = true;
    m->nope_on_full  = true;
    m->embd_norm     = true;
    m->rope_neox     = false;
    m->post_norm_eps = 1e-8f;
    m->logit_softcap = gguf_get_f32(g, AK("final_logit_softcapping"), 0.0f);
    m->logit_scale   = gguf_get_f32(g, AK("logit_scale"), 0.0f);
    if (m->logit_scale <= 0.0f) {
        // llama.cpp reads the key as required; a build that silently
        // defaulted it would emit uncapped-scale logits on every token
        bind_err(m, "error: muse-glimmer requires %s\n",
                AK("logit_scale"));
        return false;
    }
    m->swa_window = (int)gguf_get_u32(g, AK("attention.sliding_window"), 2048);
    int period = (int)gguf_get_u32(g, AK("attention.sliding_window_pattern"), 4);
    if (period < 1) period = 4;
    free(m->l_is_swa);   // the generic block's table, rebuilt here (see gemma4)
    m->l_is_swa = calloc(m->n_layer, sizeof(bool));
    if (!m->l_is_swa) return false;
    if (!swa_pattern_array(g, AK("attention.sliding_window_pattern"),
                           m->l_is_swa, m->n_layer))
        for (int i = 0; i < m->n_layer; i++)
            m->l_is_swa[i] = m->swa_window > 0 && ((i + 1) % period) != 0;
    // sliding layers share the global rope regime unless the export
    // declares a genuinely different local base
    float sbase = gguf_get_f32(g, AK("rope.freq_base_swa"), 0.0f);
    m->swa_rope_global = sbase <= 0.0f || sbase == m->rope_base;
    // Reasoning is a separate assistant turn addressed to the model
    // itself: ` to=self<|message|>THINKING<|eom|><|start|>assistant
    // to=RECIPIENT<|message|>ANSWER`. `<|eom|>`, `<|start|>` and
    // `<|message|>` decode to no bytes, so on an unconstrained byte
    // stream the pair below is exactly what brackets the thinking text
    // and nothing else marks where the answer begins. Narrowing the
    // close to ` to=` (to make tool recipients closable) leaked the
    // recipient word into content and `assistant` into reasoning on
    // plain thinking chats — measured live, content came back "user391".
    // Constrained runs never wait for these bytes: engine.c recognizes
    // the <|eom|> control id and feeds this close to the splitter
    // itself (constraint_finish_think), then the recipient-turn
    // automaton owns everything that follows.
    m->think_open  = " to=self";
    m->think_close = "assistant to=user";
    return true;
}

// Defaults settled once every architecture block has run: the sandwich-norm
// epsilon, sliding consistency and the Llama-4 attention knobs.
static bool bind_resolve_defaults(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    // The sandwich norms run at rms_eps everywhere except where an arch block
    // above pinned them (muse-glimmer's fixed 1e-8); resolve the default after
    // every block that can still change rms_eps has run.
    if (m->post_norm_eps <= 0.0f) m->post_norm_eps = m->rms_eps;
    // "This layer slides" and "the window is 0" cannot both hold, and the
    // forward pass cannot express the pair: a sliding layer selects the local
    // rope table, which rope_setup only builds when there IS a window (NULL,
    // dereferenced on the first token), and its attended range starts one past
    // its last position. The pattern and the window are separate keys and the
    // arch blocks above read them in several different orders, so resolve it
    // here, once, for all of them: no window means no sliding layers.
    if (m->l_is_swa && m->swa_window <= 0)
        for (int i = 0; i < m->n_layer; i++) m->l_is_swa[i] = false;
    // Llama-4 attention knobs, off unless the GGUF asks for them. The default
    // preserves any value an arch block above already set (granitehybrid marks
    // every layer NoPE via step 1 when rope.scaling.finetuned is false); every
    // other arch leaves the field at its zero-init, so behavior is unchanged.
    m->no_rope_layer_step   = (int)gguf_get_u32(g, AK("attention.no_rope_layer_step"),
                                                (uint32_t)m->no_rope_layer_step);
    // afmoe's GGUF carries no no_rope key; llama.cpp defaults the step to the
    // SWA period (4) for this arch, so the global layers are the NoPE layers.
    // muse-glimmer also gates its attention but derives NoPE from the pattern
    // array (nope_on_full) — the afmoe default must not stack onto it.
    if (m->attn_out_gate && !m->attn_gate_heads && !m->nope_on_full &&
        m->no_rope_layer_step == 0)
        m->no_rope_layer_step = 4;
    m->attn_temp_floor_scale = (int)gguf_get_u32(g, AK("attention.attn_temp_floor_scale"), 0);
    m->attn_temp_scale       = gguf_get_f32(g, AK("attention.attn_temp_scale"), 0.0f);
    m->attn_temp_offset      = gguf_get_f32(g, AK("attention.attn_temp_offset"), 1.0f);
    // mistral3 (Ministral 3, Devstral Small 2, Magistral Small 1.2): the
    // llama 4 temperature (transformers' llama_4_scaling_beta, written as
    // attention.temperature_scale) on every layer's Q after its rope, at
    // 1 + beta * ln(1 + floor(pos / original context)), the same floor as
    // llama.cpp's n_ctx_orig_yarn and offset 0 (llama_model_mistral3)
    if (m->ad->id == ARCH_MISTRAL3) {
        float beta = gguf_get_f32(g, AK("attention.temperature_scale"), 0.0f);
        if (beta != 0.0f) {
            int orig = (int)gguf_get_u32(g, AK("rope.scaling.original_context_length"), 0);
            if (orig <= 0) {
                bind_err(m, "error: mistral3 attention temperature without "
                        "rope.scaling.original_context_length\n");
                return false;
            }
            m->attn_temp_scale       = beta;
            m->attn_temp_floor_scale = orig;
            m->attn_temp_offset      = 0.0f;
            m->attn_temp_all         = true;
        }
    }
    if (m->no_rope_layer_step < 0) {
        bind_err(m, "error: negative no_rope_layer_step\n");
        return false;
    }
    return true;
}

// Routed experts: their count, routing, gating, grouping and shared-expert
// metadata, and the activations that refuse them.
static bool bind_meta_moe(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    // Bounded as a u32, before the cast: above INT_MAX this lands negative,
    // and a negative count is neither "> 0" (so the MoE block is skipped) nor
    // "== 0" (so the dense FFN is skipped too) — the layer then loaded no FFN
    // at all and the forward pass ran a matvec on a NULL tensor.
    uint32_t n_expert_raw = gguf_get_u32(g, AK("expert_count"), 0);
    if (n_expert_raw > MOE_EXPERTS_MAX) {
        bind_err(m, "error: expert_count %u is out of range (max %d)\n",
                n_expert_raw, MOE_EXPERTS_MAX);
        return false;
    }
    m->n_expert = (int)n_expert_raw;
    {
        gguf_kv *pl = gguf_get(g, AK("expert_count_per_layer"));
        if (pl && (pl->type != GGUF_T_ARR || pl->arr_type != GGUF_T_U32 ||
                   pl->arr_n != (uint64_t)m->n_layer)) {
            bind_err(m, "error: %s must be a u32 array with one entry per "
                    "block (%d), got %llu\n", key, m->n_layer,
                    (unsigned long long)(pl->type == GGUF_T_ARR ? pl->arr_n : 0));
            return false;
        }
    }
    if (m->n_expert > 0 && !m->nemotron_h) {
        // sparse-MoE (Mixtral / Qwen3-MoE): softmax-over-all router, top-k
        // selection, renormalized weights, per-expert SwiGLU, weighted sum.
        // nemotron_h_moe is EXCLUDED: its gate-less squared-ReLU MoE (routed +
        // an always-on gate-less shared expert) is configured wholly in the
        // nemotron_h loader above; this block's ffn_gate_shexp probe and the
        // SiLU-only guard below would wrongly reject it.
        m->n_expert_used = (int)gguf_get_u32(g, AK("expert_used_count"), 0);
        // Mixtral omits expert_feed_forward_length and uses feed_forward_length
        m->n_ff_exp = (int)gguf_get_u32(g, AK("expert_feed_forward_length"), m->n_ff);
        if (m->n_expert_used < 1 || m->n_expert_used > m->n_expert ||
            m->n_ff_exp <= 0 || m->n_ff_exp > MDL_DIM_MAX || m->n_expert > MOE_EXPERTS_MAX) {
            bind_err(m, "error: invalid MoE geometry (experts=%d used=%d ff_exp=%d)\n",
                    m->n_expert, m->n_expert_used, m->n_ff_exp);
            return false;
        }
        // Generalized router knobs. Every default below reproduces the
        // Mixtral/Qwen3 path exactly, so a GGUF that declares none of them
        // routes bit-for-bit as before.
        m->expert_gating   = (int)gguf_get_u32(g, AK("expert_gating_func"),
                                               EXPERT_GATE_SOFTMAX);
        if (m->expert_gating == EXPERT_GATE_NONE)
            m->expert_gating = EXPERT_GATE_SOFTMAX;
        m->n_expert_groups = (int)gguf_get_u32(g, AK("expert_group_count"), 1);
        m->n_group_used    = (int)gguf_get_u32(g, AK("expert_group_used_count"), 1);
        m->expert_w_scale  = gguf_get_f32(g, AK("expert_weights_scale"), 1.0f);
        m->expert_norm_w   = gguf_get_bool(g, AK("expert_weights_norm"), true);
        if (!moe_router_ok(m)) return false;

        // Shared always-on expert (Qwen2-MoE / DeepSeek): a dense FFN over the
        // same normed input, summed with the routed output. Supported when the
        // tensors are present; the width falls back to the routed expert width
        // exactly as llama.cpp does.
        char shexp_probe[64];
        // probe the first MoE layer: afmoe's leading blocks are dense and
        // carry no shared-expert tensors at all
        snprintf(shexp_probe, sizeof shexp_probe,
                 "blk.%d.ffn_gate_shexp.weight", m->n_dense_lead);
        if (gguf_find_tensor(g, shexp_probe)) {
            int nsh = (int)gguf_get_u32(g, AK("expert_shared_count"), 1);
            if (nsh < 1) nsh = 1;
            // afmoe publishes no shexp width key: the shared expert is
            // expert_shared_count routed-expert widths wide, per llama.cpp.
            // Both factors come from the file, so the product is computed wide
            // — as int it overflowed (UBSan: "signed integer overflow: 64 *
            // 1073741824") before the width could be judged out of range.
            int64_t dflt = (int64_t)m->n_ff_exp * nsh;
            if (dflt > MDL_DIM_MAX) dflt = MDL_DIM_MAX + 1;   // refused below
            m->n_ff_shexp = (int)gguf_get_u32(
                g, AK("expert_shared_feed_forward_length"), (uint32_t)dflt);
            // `< 0` and not only the ceiling: the read is a (int) cast of a
            // u32, so 0x80000000 lands on INT_MIN, which is not out of range
            // by the upper test. Every later use asks `n_ff_shexp > 0`, so the
            // shared expert's tensors were never bound and shexp_add returned
            // at its first line -- the always-on branch of the FFN silently
            // gone, the model answering as a different architecture with
            // nothing said. nemotron_h_moe's gate has tested this all along.
            if (m->n_ff_shexp < 0 || m->n_ff_shexp > MDL_DIM_MAX) {
                bind_err(m, "error: shared-expert FFN width %d is out of "
                        "range (expert_shared_count=%d, expert width=%d)\n",
                        m->n_ff_shexp, nsh, m->n_ff_exp);
                return false;
            }
        }
        else if (gguf_get_u32(g, AK("expert_shared_count"), 0) > 0) {
            bind_err(m, "error: expert_shared_count is set but the shared "
                    "expert tensors are absent\n");
            return false;
        }
        // GELU-gated MoE is implemented only for gemma-4's dual-branch layout
        // (fused gate_up experts + a dense shared FFN per layer). Any other
        // non-SiLU MoE is refused rather than run through SiLU math.
        bool gemma_moe = m->ad->id == ARCH_GEMMA4 &&
                         gguf_find_tensor(g, "blk.0.ffn_gate_up_exps.weight");
        // gpt-oss's ACT_SWIGLU_OAI is implemented in BOTH CPU MoE paths
        // (per-token and grouped prefill), so it is admitted here by name
        // rather than widening the guard to "any non-SiLU".
        if (m->ffn_act != ACT_SILU && !gemma_moe && !m->gptoss) {
            bind_err(m, "error: MoE is only supported with SiLU-gated "
                    "experts (this model uses a different activation)\n");
            return false;
        }
    }
    return true;
}

// The last metadata gates before any tensor: unsupported hybrids, removed
// sublayers (admitted on the dense path, with the per-layer KV-head table they
// need), missing or out-of-range geometry.
static bool bind_validate_geometry(model_t *m, gguf_file *g, const char *arch, bool hybrid_typed) {
    char key[128];
    if (!m->qwen35 && !m->granite_hybrid && !m->nemotron_h &&
        gguf_get(g, AK("ssm.conv_kernel"))) {
        bind_err(m, "error: '%s' is a hybrid SSM/attention architecture — "
                "only pure-transformer llama-family models are supported\n", m->arch);
        return false;
    }
    // A --remove-sublayer artifact with the sublayer gone from EVERY block
    // reads as a 0 head count or 0 FFN width; name that, not "missing".
    if (m->n_layer > 0 && (m->l_no_attn || m->l_no_ffn) &&
        (m->n_head <= 0 || m->n_ff <= 0)) {
        bind_err(m, "error: every block of this file has its %s removed "
                "(--remove-sublayer); there is no model left to run\n",
                m->n_head <= 0 ? "attention" : "FFN");
        return false;
    }
    if (m->n_layer <= 0 || m->n_embd <= 0 || m->n_head <= 0 || m->n_ff <= 0) {
        bind_err(m, "error: missing model hyperparameters for arch '%s'\n", m->arch);
        return false;
    }
    // Removed sublayers (--remove-sublayer). Admitted on the plain dense
    // transformer path only; every family whose per-layer arrays already
    // carry block typing, or whose blocks are coupled across layers, refuses
    // by name rather than reinterpreting a zero.
    {
        gguf_kv *hk = gguf_get(g, AK("attention.head_count_kv"));
        bool kv_arr = hk && hk->type == GGUF_T_ARR;
        bool gemma4 = m->ad->id == ARCH_GEMMA4;
        if (kv_arr && !hybrid_typed && !gemma4) {
            // The generic path runs one KV width. A zero entry is a removed
            // attention only when head_count says so as well; alone it is
            // llama.cpp's "linear attention" block, which this engine does
            // not run.
            for (int i = 0; i < m->n_layer; i++) {
                uint32_t v = gguf_get_u32_idx(g, AK("attention.head_count_kv"),
                                              (uint64_t)i, 0);
                bool gone = m->l_no_attn && m->l_no_attn[i];
                if (v == 0 && !gone) {
                    bind_err(m, "error: %s.attention.head_count_kv is 0 at "
                            "blk.%d but attention.head_count is not — linear "
                            "attention blocks are not supported\n", arch, i);
                    return false;
                }
                if (v != 0 && (int)v != m->n_head_kv) {
                    bind_err(m, "error: %s.attention.head_count_kv varies "
                            "per block (%u at blk.%d, %d elsewhere) — "
                            "heterogeneous kv heads are not supported\n",
                            arch, v, i, m->n_head_kv);
                    return false;
                }
            }
        }
        if (m->n_removed > 0) {
            const char *why = hybrid_typed || m->qwen35
                ? "hybrid or recurrent block typing"
                : (m->n_embd_ple > 0 || m->kv_from_start < m->n_layer)
                ? "gemma-4 E-series per-layer embeddings or shared KV"
                : NULL;
            if (why) {
                bind_err(m, "error: this file declares removed sublayers, "
                        "which the %s path does not support (%s)\n", arch, why);
                return false;
            }
            if (m->l_no_attn) {
                if (!m->l_head_kv) {
                    // scalar head_count_kv: per-layer table so the removed
                    // block reserves no KV rows (model_kv_dim reads it)
                    m->l_head_kv = calloc((size_t)m->n_layer, sizeof(int));
                    if (!m->l_head_kv) return false;
                    for (int i = 0; i < m->n_layer; i++)
                        m->l_head_kv[i] = m->n_head_kv;
                }
                for (int i = 0; i < m->n_layer; i++) {
                    if (!m->l_no_attn[i]) continue;
                    uint32_t v = gguf_get_u32_idx(g, AK("attention.head_count_kv"),
                                                  (uint64_t)i, 0);
                    if (kv_arr && v != 0) {
                        bind_err(m, "error: blk.%d declares head_count 0 "
                                "(attention removed) but head_count_kv %u\n",
                                i, v);
                        return false;
                    }
                    m->l_head_kv[i] = 0;
                }
            }
        }
    }
    // context_length is read as a u32 into an int, so anything above INT_MAX
    // arrives NEGATIVE — and it caps the default window, sizes the cache, and
    // seeds the YaRN extension ratio. The load did fail, but with "cannot
    // allocate buffers", which describes the machine rather than the file.
    if (m->n_ctx_train < 1) {
        bind_err(m, "error: '%s' declares an unusable context_length "
                "(%u)\n", arch, gguf_get_u32(g, AK("context_length"), 0));
        return false;
    }
    // Everything above is only checked for presence (> 0). These fields come
    // straight from an untrusted GGUF and go on to drive allocation sizes, loop
    // bounds and divisors in the forward pass, so bound them here — before any
    // size math — against a generous ceiling (real models are far smaller) and
    // enforce the GQA relationships attention divides by. head_dim == 0 or
    // n_head_kv == 0 would divide-by-zero on the first token (kv_dim / hd and
    // n_head / n_head_kv); n_head_kv > n_head makes kv_mul == 0; an oversized
    // dim would overflow the byte products below. This gate closes those.
    if (m->head_dim < 1        || m->head_dim > MDL_DIM_MAX ||
        m->n_embd   > MDL_DIM_MAX || m->n_ff  > MDL_DIM_MAX ||
        m->n_head   > MDL_DIM_MAX || m->n_layer > 100000 ||
        m->rope_dim < 0        || m->rope_dim > m->head_dim ||
        m->n_head_kv < 1       || m->n_head_kv > m->n_head ||
        m->n_head % m->n_head_kv != 0 ||
        (int64_t)m->n_head * m->head_dim > MDL_DIM_MAX) {
        bind_err(m, "error: invalid model geometry for arch '%s' "
                "(head_dim=%d rope_dim=%d n_head=%d n_head_kv=%d "
                "n_embd=%d n_ff=%d n_layer=%d)\n",
                arch, m->head_dim, m->rope_dim, m->n_head, m->n_head_kv,
                m->n_embd, m->n_ff, m->n_layer);
        return false;
    }
    return true;
}

// The tensors outside the blocks: token embedding and vocabulary, output norm
// and head, the hyper-connection head and the per-layer embedding tables.
static bool bind_global_tensors(model_t *m, gguf_file *g) {
    bool ok = true;
    m->tok_embd = need_tensor(g, "token_embd.weight", 0, &ok);
    if (!ok) return false;
    // The embedding table is [n_embd, n_vocab]; the forward pass dequantizes one
    // row of n_embd per token, so ne[0] must be exactly n_embd or every row
    // lands at the wrong offset. n_vocab is defined by this tensor and bounds
    // every token-id index below, so it must be present and sane.
    m->n_vocab = (int)m->tok_embd->ne[1];
    if ((int64_t)m->tok_embd->ne[0] != m->n_embd ||
        m->n_vocab < 1 || (int64_t)m->tok_embd->ne[1] > INT_MAX) {
        bind_err(m, "error: token_embd.weight shape [%llu,%llu] is "
                 "inconsistent with n_embd=%d / n_vocab\n",
                 (unsigned long long)m->tok_embd->ne[0],
                 (unsigned long long)m->tok_embd->ne[1], m->n_embd);
        return false;
    }
    // Token IDs come from the tokenizer, while the embedding and logits
    // buffers are sized by the weight table. Agreement between the input
    // and output weights alone does not bound those IDs: scoring indexes
    // logits directly with them. Extra padded weight rows are valid, but
    // every vocabulary entry must have a row. Tokenizer loading separately
    // validates the presence and type of this metadata.
    gguf_kv *vocab = gguf_get(g, "tokenizer.ggml.tokens");
    if (vocab && vocab->type == GGUF_T_ARR && vocab->arr_type == GGUF_T_STR &&
        vocab->arr_n > (uint64_t)m->n_vocab) {
        bind_err(m, "error: tokenizer vocabulary has %llu entries but "
                 "token_embd.weight has only %d rows\n",
                 (unsigned long long)vocab->arr_n, m->n_vocab);
        return false;
    }

    // qwen4exp carries no output_norm: the final hyper-connection mixer is
    // the output norm (llama.cpp: "there is no output_norm")
    // lfm2 stores its final norm as token_embd_norm (transformers'
    // embedding_norm, which runs after the last block)
    gguf_tensor *out_norm = m->hyper_conn ? gguf_find_tensor(g, "output_norm.weight")
                          : m->lfm2 ? need_tensor(g, "token_embd_norm.weight", 0, &ok)
                                    : need_tensor(g, "output_norm.weight", 0, &ok);
    if (!ok) return false;
    m->out_norm_w = tensor_to_f32(out_norm, m->n_embd, &ok);
    m->out_norm_b = tensor_to_f32(gguf_find_tensor(g, "output_norm.bias"),
                                  m->n_embd, &ok);
    if (!ok) return false;
    if (m->hyper_conn) {
        int hcd = m->hc_count * m->n_embd, lr = m->hc_low_rank;
        gguf_tensor *hn = need_tensor(g, "output_hc_norm.weight", 0, &ok);
        m->hc_head_down = need_tensor(g, "output_hc_down.weight", 0, &ok);
        m->hc_head_up   = need_tensor(g, "output_hc_up.weight",   0, &ok);
        if (!ok) return false;
        if (!check_shape(m->hc_head_down, hcd, lr, "output_hc_down", -1) ||
            !check_shape(m->hc_head_up, lr, hcd, "output_hc_up", -1))
            return false;
        m->hc_head_norm = tensor_to_f32(hn, hcd, &ok);
        if (!ok) return false;
        if (m->ple4_layer >= 0) {
            m->ple4_table = need_tensor(g, "per_layer_token_embd.weight", 0, &ok);
            if (!ok) return false;
            if (m->ple4_table->n_dims != 2 ||
                m->ple4_table->ne[0] != (uint64_t)m->ple4_head_dim) {
                bind_err(m, "error: per_layer_token_embd.weight must be a matrix "
                         "of row width %d\n",
                         m->ple4_head_dim);
                return false;
            }
            gguf_tensor *scale = gguf_find_tensor(g, "per_layer_token_embd.scale");
            if (scale) {
                if (scale->type != T_F32 || scale->nbytes != sizeof(float)) {
                    bind_err(m, "error: per_layer_token_embd.scale must be an F32 scalar\n");
                    return false;
                }
                if (scale->data) {
                    float value = *(const float *)scale->data;
                    if (!fp_isfinite(value) || !(value > 0.0f)) {
                        bind_err(m, "error: per_layer_token_embd.scale must be positive and finite\n");
                        return false;
                    }
                }
            }
            for (int h = 0; h < m->ple4_n_heads; h++)
                if ((uint64_t)m->ple4_off[h] + m->ple4_vocab[h] > m->ple4_table->ne[1]) {
                    bind_err(m, "error: PLE head %d range exceeds the table "
                             "(%llu rows)\n", h, (unsigned long long)m->ple4_table->ne[1]);
                    return false;
                }
        }
    }

    m->output = gguf_find_tensor(g, "output.weight");
    if (!m->output) m->output = m->tok_embd; // tied embeddings
    if (!ggml_type_supported(m->output->type)) {
        bind_err(m, "error: output tensor type %s unsupported\n", ggml_type_name(m->output->type));
        return false;
    }
    // The final projection reads n_vocab rows of n_embd from output.weight. A
    // distinct output tensor with fewer than n_vocab rows (or a wrong row
    // length) would be read past its mapped bytes at logit time. Tied
    // embeddings reuse tok_embd, already shape-checked above, so this only
    // needs to gate a separate output matrix.
    if (m->output != m->tok_embd &&
        !check_shape(m->output, m->n_embd, m->n_vocab, "output.weight", 0))
        return false;

    if (m->n_embd_ple > 0) {
        // Gemma-4 E-series per-layer embeddings. The table holds one
        // n_embd_ple slice per layer per token, concatenated along ne[0].
        // The bound comes FIRST: it used to sit one line below the
        // multiplication it guards, so the overflow had already happened by
        // the time it was tested (UBSan caught the int product).
        if (m->n_embd_ple > MDL_DIM_MAX ||
            m->n_embd_ple > INT_MAX / m->n_layer) {
            bind_err(m, "error: gemma4 per-layer embedding size (%d x %d "
                     "layers) is out of range\n", m->n_embd_ple, m->n_layer);
            return false;
        }
        int per_tok = m->n_layer * m->n_embd_ple;
        m->ple_tok_embd   = need_tensor(g, "per_layer_token_embd.weight", 0, &ok);
        m->ple_model_proj = need_tensor(g, "per_layer_model_proj.weight", 0, &ok);
        gguf_tensor *pn   = need_tensor(g, "per_layer_proj_norm.weight", 0, &ok);
        if (!ok) return false;
        if (!check_shape(m->ple_tok_embd, per_tok, m->n_vocab,
                         "per_layer_token_embd.weight", 0) ||
            !check_shape(m->ple_model_proj, m->n_embd, per_tok,
                         "per_layer_model_proj.weight", 0) ||
            !check_shape(pn, m->n_embd_ple, 1, "per_layer_proj_norm.weight", 0))
            return false;
        m->ple_proj_norm = tensor_to_f32(pn, m->n_embd_ple, &ok);
        if (!ok) return false;
    }
    return true;
}

// One block: its mixer (attention, a recurrent mixer, or none where the
// sublayer was removed), its FFN (dense, routed or removed), its norms and
// biases. Block n_layer is the NextN/MTP head when one is consumed.
// A Granite hybrid recurrent block: the Mamba-2 mixer, its shapes and f32
// vectors, and the dense FFN of a leading layer.
static bool bind_mamba2_mixer(model_t *m, gguf_file *g, layer_t *l, int i, bool *okp) {
    bool ok = *okp;
    // Granite-4 h-series Mamba-2 mixer. attn_norm (an) is bound above;
    // ffn_norm (fn) is this layer's MoE input norm and is converted in
    // the shared norm tail below, so this branch deliberately does NOT
    // continue — it binds only the mixer and falls through to the
    // shared FFN/MoE binding. Tensor shapes per llama.cpp b10353
    // granite-hybrid.cpp::load_arch_tensors.
    int nh = m->ssm.v_heads, ds = m->ssm.state, ng = m->ssm.groups;
    int inner = m->ssm.inner;
    int conv_dim  = inner + 2 * ng * ds;
    int d_in_proj = 2 * inner + 2 * ng * ds + nh;
    l->ssm_in   = need_tensor(g, "blk.%d.ssm_in.weight", i, &ok);
    l->ssm_conv = need_tensor(g, "blk.%d.ssm_conv1d.weight", i, &ok);
    gguf_tensor *sconvb = need_tensor(g, "blk.%d.ssm_conv1d.bias", i, &ok);
    gguf_tensor *sdtb   = need_tensor(g, "blk.%d.ssm_dt.bias", i, &ok);
    gguf_tensor *sa2    = need_tensor(g, "blk.%d.ssm_a", i, &ok);
    gguf_tensor *sd2    = need_tensor(g, "blk.%d.ssm_d", i, &ok);
    gguf_tensor *sn2    = need_tensor(g, "blk.%d.ssm_norm.weight", i, &ok);
    l->ssm_out  = need_tensor(g, "blk.%d.ssm_out.weight", i, &ok);
    if (!ok) return false;
    // Tie every mixer tensor to the ssm.* geometry so a mislabelled or
    // truncated hybrid fails closed here, not by reading past the map
    // in the scan (the hostile-GGUF discipline the admission stub kept).
    if (!check_shape(l->ssm_in, m->n_embd, d_in_proj, "ssm_in", i) ||
        !check_shape(l->ssm_conv, m->ssm.conv_kernel, conv_dim,
                     "ssm_conv1d", i) ||
        !check_shape(sconvb, conv_dim, 1, "ssm_conv1d.bias", i) ||
        !check_shape(sdtb, nh, 1, "ssm_dt.bias", i) ||
        !check_shape(sa2, 1, nh, "ssm_a", i) ||
        !check_shape(sd2, 1, nh, "ssm_d", i) ||
        !check_shape(sn2, inner, 1, "ssm_norm", i) ||
        !check_shape(l->ssm_out, inner, m->n_embd, "ssm_out", i))
        return false;
    l->ssm_conv1d_b = tensor_to_f32(sconvb, conv_dim, &ok);
    l->ssm_dt       = tensor_to_f32(sdtb, nh, &ok);
    l->ssm_a        = tensor_to_f32(sa2, nh, &ok);
    l->ssm_d        = tensor_to_f32(sd2, nh, &ok);
    l->ssm_norm_w   = tensor_to_f32(sn2, inner, &ok);
    if (!ok) return false;
    l->out_scale = 1.0f;
    // Dense h-models (granite-4.0-h-micro: expert_count 0) carry a
    // gated MLP on every recurrent layer, and no MoE binding below
    // will reach this layer — bind gate/up here or the FFN falls into
    // the ungated branch with NULL weights. MoE h-models (h-small)
    // still take the shared MoE binding, exactly as certified.
    if (m->n_expert == 0 || i < m->n_dense_lead) {
        l->w_gate = need_tensor(g, "blk.%d.ffn_gate.weight", i, &ok);
        l->w_up   = need_tensor(g, "blk.%d.ffn_up.weight", i, &ok);
        if (!ok) return false;
        if (!check_shape(l->w_gate, m->n_embd, l->n_ff, "ffn_gate", i) ||
            !check_shape(l->w_up,   m->n_embd, l->n_ff, "ffn_up",   i))
            return false;
    }
    *okp = ok;
    return true;
}

// A block whose attention was removed must carry none of its tensors.
static bool bind_removed_mixer(model_t *m, gguf_file *g, int i) {
    // Declared absent: the file must not carry the branch it says it
    // dropped. A projection that is present would run on the zeroed
    // reading of the declaration (nothing) while the bytes say
    // otherwise — refuse the contradiction by name.
    static const char *const attn_names[] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "attn_qkv.weight",
    };
    for (size_t k = 0; k < sizeof(attn_names) / sizeof(*attn_names); k++) {
        char nm[128];
        snprintf(nm, sizeof nm, "blk.%d.%s", i, attn_names[k]);
        if (gguf_find_tensor(g, nm)) {
            bind_err(m, "error: blk.%d is declared without attention "
                     "(attention.head_count 0) but the file carries %s\n",
                     i, nm);
            return false;
        }
    }
    return true;
}

// A block whose FFN was removed must carry none of its tensors.
static bool bind_removed_ffn(model_t *m, gguf_file *g, int i) {
    static const char *const ffn_names[] = {
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "ffn_gate_inp.weight", "ffn_gate_exps.weight",
        "ffn_up_exps.weight", "ffn_down_exps.weight",
        "ffn_gate_up_exps.weight",
    };
    for (size_t k = 0; k < sizeof(ffn_names) / sizeof(*ffn_names); k++) {
        char nm[128];
        snprintf(nm, sizeof nm, "blk.%d.%s", i, ffn_names[k]);
        if (gguf_find_tensor(g, nm)) {
            bind_err(m, "error: blk.%d is declared without an FFN "
                     "(feed_forward_length 0) but the file carries %s\n",
                     i, nm);
            return false;
        }
    }
    if (m->n_expert > 0 && i >= m->n_dense_lead) {
        bind_err(m, "error: blk.%d declares its FFN removed, but "
                 "MoE blocks are not supported for removal\n", i);
        return false;
    }
    return true;
}

// The Gemma 4 E-series per-layer embedding: this block's gate, projection and
// norm.
static bool bind_layer_ple(model_t *m, gguf_file *g, layer_t *l, int i, bool *okp) {
    bool ok = *okp;
    // blk.N.post_norm is the PLE branch's own norm — attention and FFN
    // carry post_attention_norm / post_ffw_norm separately.
    l->ple_gate = need_tensor(g, "blk.%d.inp_gate.weight", i, &ok);
    l->ple_proj = need_tensor(g, "blk.%d.proj.weight", i, &ok);
    gguf_tensor *pn = need_tensor(g, "blk.%d.post_norm.weight", i, &ok);
    if (!ok) return false;
    // check_shape prints "tensor <what> in blk.<n>", so `what` is the
    // bare role, not a name template — passing the format string put a
    // literal "blk.%d." in the error text.
    if (!check_shape(l->ple_gate, m->n_embd, m->n_embd_ple,
                     "inp_gate", i) ||
        !check_shape(l->ple_proj, m->n_embd_ple, m->n_embd,
                     "proj", i) ||
        !check_shape(pn, m->n_embd, 1, "post_norm", i))
        return false;
    l->ple_post_norm = tensor_to_f32(pn, m->n_embd, &ok);
    if (!ok) return false;
    *okp = ok;
    return true;
}

// A Qwen 3.5 or qwen4exp recurrent block: the Gated DeltaNet mixer, its
// shapes and f32 vectors, its norms, and a dense block's FFN.
static bool bind_deltanet_mixer(model_t *m, gguf_file *g, layer_t *l, int i,
                                gguf_tensor *an, gguf_tensor *fn, bool *okp) {
    bool ok = *okp;
    int keydim  = m->ssm.state * m->ssm.groups;
    int convdim = 2 * keydim + m->ssm.inner;
    if (m->hyper_conn) {
        gguf_tensor *v = &m->fused_splits[(size_t)i * QWEN4_FUSED_VIEWS];
        if (!bind_qwen4_pair(g, i, m->n_embd, "blk.%d.attn_qkv_gate.weight",
                            "blk.%d.attn_qkv.weight", convdim, &l->wqkv,
                            "blk.%d.attn_gate.weight", m->ssm.inner, &l->wq_gate,
                            v + QWEN4_QKV_GATE) ||
            !bind_qwen4_pair(g, i, m->n_embd, "blk.%d.ssm_beta_alpha.weight",
                            "blk.%d.ssm_beta.weight", m->ssm.v_heads, &l->ssm_beta,
                            "blk.%d.ssm_alpha.weight", m->ssm.v_heads, &l->ssm_alpha,
                            v + QWEN4_BETA_ALPHA))
            return false;
    } else {
        l->wqkv      = need_tensor(g, "blk.%d.attn_qkv.weight", i, &ok);
        l->wq_gate   = need_tensor(g, "blk.%d.attn_gate.weight", i, &ok);
        l->ssm_beta  = need_tensor(g, "blk.%d.ssm_beta.weight", i, &ok);
        l->ssm_alpha = need_tensor(g, "blk.%d.ssm_alpha.weight", i, &ok);
    }
    l->ssm_conv  = need_tensor(g, "blk.%d.ssm_conv1d.weight", i, &ok);
    l->ssm_out   = need_tensor(g, "blk.%d.ssm_out.weight", i, &ok);
    // llama.cpp-era Ornith exports used `ssm_dt`; current Qwen3.5
    // GGUFs use `ssm_dt.bias`. They carry the same per-head vector.
    gguf_tensor *dt = opt_tensor(g, "blk.%d.ssm_dt.bias", i);
    if (!dt) dt = need_tensor(g, "blk.%d.ssm_dt", i, &ok);
    gguf_tensor *sa = need_tensor(g, "blk.%d.ssm_a", i, &ok);
    gguf_tensor *sn = need_tensor(g, "blk.%d.ssm_norm.weight", i, &ok);
    // a dense Qwen3.5 block carries its FFN here; a qwen4exp block
    // routes experts instead and takes the shared MoE binding below
    bool dense_ffn = m->n_expert == 0;
    if (dense_ffn) {
        l->w_gate = need_tensor(g, "blk.%d.ffn_gate.weight", i, &ok);
        l->w_up   = need_tensor(g, "blk.%d.ffn_up.weight", i, &ok);
        l->w_down = need_tensor(g, "blk.%d.ffn_down.weight", i, &ok);
    }
    if (!ok) return false;
    // The DeltaNet geometry keys index every tensor above, and until
    // this check nothing tied the two together: ssm.inner_size,
    // state_size, group_count and time_step_rank passed only an
    // internal ratio test, so a file could declare a wider
    // convolution or more heads than its own tensors hold and the
    // recurrence would read past them.
    {
        int hv      = m->ssm.inner / m->ssm.v_heads;
        if (!check_shape(l->wqkv, m->n_embd, convdim, "attn_qkv", i) ||
            !check_shape(l->wq_gate, m->n_embd, m->ssm.inner,
                         "attn_gate", i) ||
            // read as convdim rows of conv_kernel, one per channel
            !check_shape(l->ssm_conv, m->ssm.conv_kernel, convdim,
                         "ssm_conv1d", i) ||
            !check_shape(l->ssm_beta, m->n_embd, m->ssm.v_heads,
                         "ssm_beta", i) ||
            !check_shape(l->ssm_alpha, m->n_embd, m->ssm.v_heads,
                         "ssm_alpha", i) ||
            !check_shape(l->ssm_out, m->ssm.inner, m->n_embd,
                         "ssm_out", i) ||
            !check_shape(dt, m->ssm.v_heads, 1, "ssm_dt", i) ||
            !check_shape(sa, m->ssm.v_heads, 1, "ssm_a", i) ||
            !check_shape(sn, hv, 1, "ssm_norm", i) ||
            (dense_ffn &&
             (!check_shape(l->w_gate, m->n_embd, l->n_ff, "ffn_gate", i) ||
              !check_shape(l->w_up, m->n_embd, l->n_ff, "ffn_up", i) ||
              !check_shape(l->w_down, l->n_ff, m->n_embd, "ffn_down", i))))
            return false;
    }
    l->ssm_dt     = tensor_to_f32(dt, m->ssm.v_heads, &ok);
    l->ssm_a      = tensor_to_f32(sa, m->ssm.v_heads, &ok);
    l->ssm_norm_w = tensor_to_f32(sn, m->ssm.inner / m->ssm.v_heads, &ok);
    if (!ok) return false;
    if (!t_bind_dry) {   // the fit's dry bind has no taps to read (R6.68.45)
        // the depthwise conv taps, dequantized once: the per-token
        // path used to dequantize every channel's kernel row on
        // every token (10,240 small calls a layer on Qwen3.8)
        int K = m->ssm.conv_kernel;
        int cd = 2 * m->ssm.state * m->ssm.groups + m->ssm.inner;
        l->ssm_conv_w = malloc(sizeof(float) * (size_t)cd * K);
        if (!l->ssm_conv_w) return false;
        size_t wrs = ggml_row_size(l->ssm_conv->type, K);
        for (int c = 0; c < cd; c++)
            dequant_row(l->ssm_conv->type,
                        (const uint8_t *)l->ssm_conv->data + (size_t)c * wrs,
                        l->ssm_conv_w + (size_t)c * K, K);
    }
    l->attn_norm_w = tensor_to_f32(an, m->n_embd, &ok);
    l->ffn_norm_w = tensor_to_f32(fn, m->n_embd, &ok);
    if (!ok) return false;
    *okp = ok;
    return true;
}

// A block's attention projections: fused Q/K/V (phi3) or separate, the
// output projection and its gate.
static bool bind_attention(model_t *m, gguf_file *g, layer_t *l, int i,
                           bool fused_qkv, bool *okp) {
    bool ok = *okp;
    if (fused_qkv) {
        // phi3: [Q rows | K rows | V rows] in attn_qkv, and the FFN's
        // gate and up halves stacked in ffn_up (HF's gate_up_proj)
        gguf_tensor *qkv = need_tensor(g, "blk.%d.attn_qkv.weight", i, &ok);
        gguf_tensor *gu  = need_tensor(g, "blk.%d.ffn_up.weight", i, &ok);
        if (!ok) return false;
        int64_t q_rows = (int64_t)m->n_head * m->head_dim;
        int64_t kv_rows = (int64_t)m->n_head_kv * m->head_dim;
        // Both fused tensors project from n_embd, so ne[0] must be n_embd;
        // the row counts must match the slice boundaries exactly (a short
        // tensor would let the slices below point past the mapped bytes)
        // and the gate/up half must be n_ff wide.
        if ((int64_t)qkv->ne[0] != m->n_embd || (int64_t)gu->ne[0] != m->n_embd ||
            (int64_t)qkv->ne[1] != q_rows + 2 * kv_rows ||
            (int64_t)gu->ne[1] != 2 * (int64_t)l->n_ff) {
            bind_err(m, "error: unexpected fused tensor shape in blk.%d\n", i);
            return false;
        }
        gguf_tensor *sl = &m->fused_splits[i * 5];
        l->wq     = slice_rows(qkv, &sl[0], 0, q_rows);
        l->wk     = slice_rows(qkv, &sl[1], q_rows, kv_rows);
        l->wv     = slice_rows(qkv, &sl[2], q_rows + kv_rows, kv_rows);
        l->w_gate = slice_rows(gu,  &sl[3], 0, (int64_t)gu->ne[1] / 2);
        l->w_up   = slice_rows(gu,  &sl[4], (int64_t)gu->ne[1] / 2,
                               (int64_t)gu->ne[1] / 2);
    } else {
        // A gemma-4 E-series shared-KV layer (i at or past kv_from_start)
        // computes no K and no V: it attends over the cache an earlier
        // layer filled, so attn_k, attn_v and attn_k_norm are unreachable
        // by construction. The BF16 export still carries them on every
        // layer (E4B: 720 tensors); every quantized export published since
        // leaves them out on exactly those layers (666), and demanding
        // them by name refused Google's own QAT Q4_0 release at load.
        // Optional here, required on every KV-OWNING layer: a file missing
        // the K a layer must compute is broken, not compact.
        bool shares_kv = i >= m->kv_from_start;
        // spark2_5: [Q rows | K rows | V rows] in attn_qkv with the FFN
        // left separate (phi3's branch above also fuses gate and up)
        gguf_tensor *qkv = m->attn_qkv_split && !opt_tensor(g, "blk.%d.attn_q.weight", i)
                           ? need_tensor(g, "blk.%d.attn_qkv.weight", i, &ok) : NULL;
        if (qkv) {
            int64_t q_rows = (int64_t)m->n_head * m->head_dim;
            int64_t kv_rows = (int64_t)m->n_head_kv * m->head_dim;
            if ((int64_t)qkv->ne[0] != m->n_embd ||
                (int64_t)qkv->ne[1] != q_rows + 2 * kv_rows) {
                bind_err(m, "error: unexpected fused attn_qkv shape in blk.%d\n", i);
                return false;
            }
            gguf_tensor *sl = &m->fused_splits[i * 5];
            l->wq = slice_rows(qkv, &sl[0], 0, q_rows);
            l->wk = slice_rows(qkv, &sl[1], q_rows, kv_rows);
            l->wv = slice_rows(qkv, &sl[2], q_rows + kv_rows, kv_rows);
            l->wo = need_tensor(g, "blk.%d.attn_output.weight", i, &ok);
            goto gate;
        }
        l->wq     = need_tensor(g, "blk.%d.attn_q.weight", i, &ok);
        l->wk     = shares_kv
                    ? opt_tensor(g, "blk.%d.attn_k.weight", i)
                    : need_tensor(g, "blk.%d.attn_k.weight", i, &ok);
        l->wv     = (shares_kv || m->v_rmsnorm)
                    ? opt_tensor(g, "blk.%d.attn_v.weight", i)
                    : need_tensor(g, "blk.%d.attn_v.weight", i, &ok);
    }
    l->wo     = need_tensor(g, "blk.%d.attn_output.weight", i, &ok);
gate:
    if (m->attn_out_gate) {
        l->wq_gate = need_tensor(g, "blk.%d.attn_gate.weight", i, &ok);
        // same shape as the plain Q projection (per-head: one row per
        // head); a mismatch means a conversion this code has never seen —
        // refuse, not garble
        if (l->wq_gate && l->wq &&
            (l->wq_gate->ne[0] != l->wq->ne[0] ||
             l->wq_gate->ne[1] != (m->attn_gate_heads ? (uint64_t)m->n_head
                                                     : l->wq->ne[1]))) {
            bind_err(m, "error: attn_gate shape differs from attn_q "
                     "in layer %d\n", i);
            ok = false;
        }
    }
    *okp = ok;
    return true;
}

// deepseek2's attention tensors, in the layout bind_meta_deepseek2 admitted.
static bool bind_mla(model_t *m, gguf_file *g, layer_t *l, int i, bool *okp) {
    bool ok = *okp;
    const int hd = m->mla_qk, r = m->mla_kv_lora, rd = m->rope_dim;
    const int H = m->n_head, ql = m->mla_q_lora;
    if (ql > 0) {
        l->wq_a = need_tensor(g, "blk.%d.attn_q_a.weight", i, &ok);
        l->wq   = need_tensor(g, "blk.%d.attn_q_b.weight", i, &ok);
        l->q_a_norm_w = tensor_to_f32(
            need_tensor(g, "blk.%d.attn_q_a_norm.weight", i, &ok), ql, &ok);
    } else
        l->wq = need_tensor(g, "blk.%d.attn_q.weight", i, &ok);
    l->wkv_a = need_tensor(g, "blk.%d.attn_kv_a_mqa.weight", i, &ok);
    l->wkv_b = need_tensor(g, "blk.%d.attn_kv_b.weight", i, &ok);
    l->kv_a_norm_w = tensor_to_f32(
        need_tensor(g, "blk.%d.attn_kv_a_norm.weight", i, &ok), r, &ok);
    l->wo = need_tensor(g, "blk.%d.attn_output.weight", i, &ok);
    *okp = ok;
    if (!ok) return true;   // the caller reports the missing tensor's layer
    if ((ql > 0 && (!check_shape(l->wq_a, m->n_embd, ql, "attn_q_a", i) ||
                    !check_shape(l->wq, ql, H * hd, "attn_q_b", i))) ||
        (ql == 0 && !check_shape(l->wq, m->n_embd, H * hd, "attn_q", i)) ||
        !check_shape(l->wkv_a, m->n_embd, r + rd, "attn_kv_a_mqa", i) ||
        !check_shape(l->wkv_b, r, H * (hd - rd + m->mla_v_dim), "attn_kv_b", i) ||
        !check_shape(l->wo, H * m->mla_v_dim, m->n_embd, "attn_output", i))
        return false;
    if (m->mla_absorb) {
        // dequantized once: the absorbed Q reads k-rows as a transposed product
        // (a weighted sum of rows), the output the v-rows (113 MB each on V2-Lite)
        l->mla_kvb = tensor_to_f32(l->wkv_b, (int64_t)r * H * (hd - rd + m->mla_v_dim), &ok);
        *okp = ok;
    }
    return true;
}

// A block's routed experts: router, expert banks (stacked or split),
// their biases and scales, the shared expert, and their shapes.
static bool bind_layer_moe(model_t *m, gguf_file *g, layer_t *l, int i, bool *okp) {
    bool ok = *okp;
    // sparse-MoE FFN: a router plus fused 3D expert tensors replace the
    // dense gate/up/down for this layer
    l->is_moe = true;
    if (m->n_ff_shexp > 0) {
        l->w_gate_shexp = need_tensor(g, "blk.%d.ffn_gate_shexp.weight", i, &ok);
        l->w_up_shexp   = need_tensor(g, "blk.%d.ffn_up_shexp.weight", i, &ok);
        l->w_down_shexp = need_tensor(g, "blk.%d.ffn_down_shexp.weight", i, &ok);
        // optional: Qwen2-MoE gates the branch, DeepSeek does not
        l->ffn_gate_inp_shexp =
            opt_tensor(g, "blk.%d.ffn_gate_inp_shexp.weight", i);
    }
    l->ffn_gate_inp  = need_tensor(g, "blk.%d.ffn_gate_inp.weight", i, &ok);
    if (!ok) return false;
    // THIS layer's expert count, resolved here because every
    // per-expert vector below is indexed with it and must therefore
    // state it. It comes from the layer's own router rather than the
    // model-wide expert_count: --prune-experts writes a shorter router
    // (and shorter expert tensors) for a pruned layer — same names,
    // same widths, fewer blocks.
    if ((int64_t)l->ffn_gate_inp->ne[0] != m->n_embd) {
        bind_err(m, "error: ffn_gate_inp in blk.%d has ne[0]=%llu, "
                 "expected %d\n", i,
                 (unsigned long long)l->ffn_gate_inp->ne[0], m->n_embd);
        return false;
    }
    l->n_expert = (int)l->ffn_gate_inp->ne[1];
    if (!declared_layer_experts_ok(g, i, l->n_expert)) return false;
    if (l->n_expert < m->n_expert_used || l->n_expert > m->n_expert) {
        bind_err(m, "error: blk.%d declares %d experts via "
                 "ffn_gate_inp, outside [n_expert_used=%d, "
                 "expert_count=%d]\n", i, l->n_expert,
                 m->n_expert_used, m->n_expert);
        return false;
    }
    // Optional selection-only bias; absent on every arch certified so
    // far. DeepSeek exports name it .weight; afmoe's converter renames
    // expert_bias so the GGUF carries a .bias suffix.
    gguf_tensor *epb = opt_tensor(g, "blk.%d.exp_probs_b.weight", i);
    if (!epb) epb = opt_tensor(g, "blk.%d.exp_probs_b.bias", i);
    l->exp_probs_b = tensor_to_f32(epb, l->n_expert, &ok);
    l->ffn_gate_up_exps = opt_tensor(g, "blk.%d.ffn_gate_up_exps.weight", i);
    if (l->ffn_gate_up_exps) {
        // gemma-4 dual-branch MoE: gate+up fused in one 3D tensor, a
        // per-expert down scale, and — every MoE layer ALSO runs a dense
        // GELU FFN as a shared expert, plus two branch sandwich norms.
        l->moe_gemma = true;
        m->moe_gemma = true;   // dual-branch: dense shared FFN + routed experts
        l->ffn_down_exps   = need_tensor(g, "blk.%d.ffn_down_exps.weight", i, &ok);
        l->down_exps_scale = tensor_to_f32(opt_tensor(g, "blk.%d.ffn_down_exps.scale", i),
                                           l->n_expert, &ok);
        l->gate_inp_scale  = tensor_to_f32(opt_tensor(g, "blk.%d.ffn_gate_inp.scale", i),
                                           m->n_embd, &ok);
        l->w_gate = need_tensor(g, "blk.%d.ffn_gate.weight", i, &ok);
        l->w_up   = need_tensor(g, "blk.%d.ffn_up.weight",   i, &ok);
        l->w_down = need_tensor(g, "blk.%d.ffn_down.weight", i, &ok);
        l->ffn_post_norm1_w = tensor_to_f32(opt_tensor(g, "blk.%d.post_ffw_norm_1.weight", i),
                                            m->n_embd, &ok);
        l->ffn_pre_norm2_w  = tensor_to_f32(opt_tensor(g, "blk.%d.pre_ffw_norm_2.weight",  i),
                                            m->n_embd, &ok);
        l->ffn_post_norm2_w = tensor_to_f32(opt_tensor(g, "blk.%d.post_ffw_norm_2.weight", i),
                                            m->n_embd, &ok);
    } else if ((l->ffn_gate_exps = opt_tensor(g, "blk.%d.ffn_gate_exps.weight", i))) {
        // modern fused 3D expert tensors
        l->ffn_up_exps   = need_tensor(g, "blk.%d.ffn_up_exps.weight", i, &ok);
        l->ffn_down_exps = need_tensor(g, "blk.%d.ffn_down_exps.weight", i, &ok);
        if (m->gptoss) {
            // gpt-oss router + per-expert FFN biases (all F32). The
            // expert biases are indexed as [expert][width], so they
            // must cover the whole rectangle, not just one expert.
            int64_t ne_l = l->n_expert;
            l->ffn_gate_inp_b  = tensor_to_f32(
                need_tensor(g, "blk.%d.ffn_gate_inp.bias", i, &ok),
                ne_l, &ok);
            l->ffn_gate_exps_b = tensor_to_f32(
                need_tensor(g, "blk.%d.ffn_gate_exps.bias", i, &ok),
                ne_l * m->n_ff_exp, &ok);
            l->ffn_up_exps_b   = tensor_to_f32(
                need_tensor(g, "blk.%d.ffn_up_exps.bias", i, &ok),
                ne_l * m->n_ff_exp, &ok);
            l->ffn_down_exps_b = tensor_to_f32(
                need_tensor(g, "blk.%d.ffn_down_exps.bias", i, &ok),
                ne_l * m->n_embd, &ok);
        }
    } else {
        // legacy split layout: one 2D tensor per expert (older Mixtral)
        l->moe_split = true;
        // This layout has no pruned form: the loop below wires exactly
        // expert_count tensors, so the router must have that many rows.
        if (l->n_expert != m->n_expert) {
            bind_err(m, "error: blk.%d has the split expert layout "
                     "with a %d-row router, but expert_count is %d\n",
                     i, l->n_expert, m->n_expert);
            return false;
        }
        l->moe_g = calloc((size_t)m->n_expert, sizeof(gguf_tensor *));
        l->moe_u = calloc((size_t)m->n_expert, sizeof(gguf_tensor *));
        l->moe_d = calloc((size_t)m->n_expert, sizeof(gguf_tensor *));
        if (!l->moe_g || !l->moe_u || !l->moe_d) return false;
        for (int e = 0; e < m->n_expert; e++) {
            char nm[128];
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.%d.weight", i, e);
            l->moe_g[e] = gguf_find_tensor(g, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_up.%d.weight", i, e);
            l->moe_u[e] = gguf_find_tensor(g, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_down.%d.weight", i, e);
            l->moe_d[e] = gguf_find_tensor(g, nm);
            if (!l->moe_g[e] || !l->moe_u[e] || !l->moe_d[e]) {
                bind_err(m, "error: missing MoE expert tensor "
                         "(neither fused ffn_gate_exps nor split "
                         "ffn_gate.%d) in blk.%d\n", e, i);
                return false;
            }
        }
    }
    *okp = ok;
    return true;
}

// The projection weights against the geometry the forward pass drives
// them with: attention, dense FFN and expert banks.
static bool bind_check_projections(const model_t *m, const layer_t *l, int i,
                                   bool fused_qkv) {
    int qd = model_q_dim(m, i);    // n_head * head_dim (per layer)
    int kd = model_kv_dim(m, i);   // n_head_kv * head_dim (per layer)
    // Recurrent (Mamba-2) layers carry no attention projections; their
    // mixer tensors were shape-checked at bind time. Only the MoE
    // checks below apply to them.
    if (!l->recurrent && m->deepseek2 && !l->is_moe &&
        (!check_shape(l->w_gate, m->n_embd, l->n_ff, "ffn_gate", i) ||
         !check_shape(l->w_up,   m->n_embd, l->n_ff, "ffn_up",   i)))
        return false;
    if (!l->recurrent && !m->deepseek2) {   // deepseek2: checked in bind_mla
    if (!check_shape(l->wo, qd, m->n_embd, "attn_output", i))
        return false;
    if (!fused_qkv && !m->qwen35) {
        if (!check_shape(l->wq, m->n_embd, qd, "attn_q", i) ||
            !check_shape(l->wk, m->n_embd, kd, "attn_k", i) ||
            !check_shape(l->wv, m->n_embd, kd, "attn_v", i))
            return false;
        if (!l->is_moe &&
            (!check_shape(l->w_gate, m->n_embd, l->n_ff, "ffn_gate", i) ||
             !check_shape(l->w_up,   m->n_embd, l->n_ff, "ffn_up",   i)))
            return false;
    }
    // qwen35's full-attention layers are the same layout with Q and its
    // output gate fused into one tensor of 2*q_dim rows — a different
    // width, not an unvalidated one.
    if (m->qwen35 &&
        (!check_shape(l->wq, m->n_embd, 2 * qd, "attn_q", i) ||
         !check_shape(l->wk, m->n_embd, kd, "attn_k", i) ||
         !check_shape(l->wv, m->n_embd, kd, "attn_v", i)))
        return false;
    }  // end !l->recurrent attention shape checks
    if (!l->is_moe &&
        !check_shape(l->w_down, l->n_ff, m->n_embd, "ffn_down", i))
        return false;
    if (l->is_moe) {
        // The MoE forward path slices each expert from the fused 3D
        // tensors (or the array of 2D split tensors) using offsets
        // computed from n_embd/n_ff_exp/n_expert metadata, NOT the
        // tensors' own ne[]. Validate that geometry here so the offsets
        // stay in bounds (RNC-1). The router reads n_expert rows of
        // length n_embd; each expert's gate/up is {n_embd, n_ff_exp}
        // and down is {n_ff_exp, n_embd}.
        //
        // l->n_expert is THIS layer's real count, resolved from its own
        // router tensor when it was loaded (above) rather than assumed
        // to equal the model-wide m->n_expert: --prune-experts writes a
        // shorter router (and shorter fused expert tensors) for a
        // pruned layer, same names, same n_embd/n_ff_exp, fewer expert
        // blocks. Every expert tensor in the layer must agree on this
        // count exactly (check_shape3 below requires ne[2] ==
        // l->n_expert, not merely >=).
        // The always-on shared branch is driven by n_ff_shexp, which
        // is metadata (expert_shared_feed_forward_length, else the
        // routed width times expert_shared_count) and decides how many
        // rows of gate/up the FFN reads and how long a down row is.
        // Nothing tied it to the tensors it indexes, so a width past
        // them read off the end of the mapping.
        if (m->n_ff_shexp > 0 &&
            (!check_shape(l->w_gate_shexp, m->n_embd, m->n_ff_shexp,
                          "ffn_gate_shexp", i) ||
             !check_shape(l->w_up_shexp, m->n_embd, m->n_ff_shexp,
                          "ffn_up_shexp", i) ||
             !check_shape(l->w_down_shexp, m->n_ff_shexp, m->n_embd,
                          "ffn_down_shexp", i) ||
             !check_shape(l->ffn_gate_inp_shexp, m->n_embd, 1,
                          "ffn_gate_inp_shexp", i)))
            return false;
        if (l->moe_gemma) {
            // gate and up are fused: {n_embd, 2*n_ff_exp, n_expert}.
            // The dual branch also runs an ORDINARY dense FFN at this
            // layer's feed_forward_length, and the dense shape checks
            // below are guarded by !is_moe — which this layer is not —
            // so its three tensors state their geometry here instead.
            if (!check_shape3(l->ffn_gate_up_exps, m->n_embd,
                              2 * m->n_ff_exp, l->n_expert,
                              "ffn_gate_up_exps", i) ||
                !check_shape3(l->ffn_down_exps, m->n_ff_exp, m->n_embd,
                              l->n_expert, "ffn_down_exps", i) ||
                !check_shape(l->w_gate, m->n_embd, l->n_ff, "ffn_gate", i) ||
                !check_shape(l->w_up, m->n_embd, l->n_ff, "ffn_up", i) ||
                !check_shape(l->w_down, l->n_ff, m->n_embd, "ffn_down", i))
                return false;
        } else if (l->moe_split) {
            for (int e = 0; e < m->n_expert; e++) {
                if (!check_shape(l->moe_g[e], m->n_embd, m->n_ff_exp,
                                 "ffn_gate.<e>", i) ||
                    !check_shape(l->moe_u[e], m->n_embd, m->n_ff_exp,
                                 "ffn_up.<e>", i) ||
                    !check_shape(l->moe_d[e], m->n_ff_exp, m->n_embd,
                                 "ffn_down.<e>", i))
                    return false;
            }
        } else {
            if (!check_shape3(l->ffn_gate_exps, m->n_embd, m->n_ff_exp,
                              l->n_expert, "ffn_gate_exps", i) ||
                !check_shape3(l->ffn_up_exps, m->n_embd, m->n_ff_exp,
                              l->n_expert, "ffn_up_exps", i) ||
                !check_shape3(l->ffn_down_exps, m->n_ff_exp, m->n_embd,
                              l->n_expert, "ffn_down_exps", i))
                return false;
        }
    }
    return true;
}

// A block's norms and projection biases, read at the counts the geometry
// fixes.
static bool bind_layer_norms(model_t *m, gguf_file *g, layer_t *l, int i,
                             gguf_tensor *an, gguf_tensor *fn, bool *okp) {
    bool ok = *okp;
    // Each of these is read at a count the geometry fixes, not at its
    // own length: the norms over n_embd or one head, the projection biases
    // over the rows of the matvec they ride (qwen35's Q bias covers the
    // fused Q+gate, so 2*q_dim).
    int qd_l = model_q_dim(m, i), kd_l = model_kv_dim(m, i);
    // A recurrent qwen35 block bound both norms with its mixer above. A
    // qwen4exp block of that kind falls through to here, and binding them
    // again overwrote the mixer's pair: two buffers leaked per such layer on
    // every load, so on every swap of such a model (R6.68.23, found by a run
    // of the whole suite under AddressSanitizer).
    if (!(l->recurrent && m->qwen35)) {
        l->attn_norm_w = tensor_to_f32(an, m->n_embd, &ok);
        l->ffn_norm_w  = tensor_to_f32(fn, m->n_embd, &ok);
    }
    // LayerNorm families (stablelm) carry a bias beside each norm weight.
    // opt_tensor returns NULL for an RMSNorm family, which is exactly what
    // xnorm() wants, so this is unconditional.
    l->attn_norm_b = tensor_to_f32(opt_tensor(g, "blk.%d.attn_norm.bias", i),
                                   m->n_embd, &ok);
    l->ffn_norm_b  = tensor_to_f32(opt_tensor(g, "blk.%d.ffn_norm.bias", i),
                                   m->n_embd, &ok);
    l->bq = tensor_to_f32(opt_tensor(g, "blk.%d.attn_q.bias", i),
                          m->qwen35 ? 2 * (int64_t)qd_l : qd_l, &ok);
    l->bk = tensor_to_f32(opt_tensor(g, "blk.%d.attn_k.bias", i), kd_l, &ok);
    l->bv = tensor_to_f32(opt_tensor(g, "blk.%d.attn_v.bias", i), kd_l, &ok);
    l->bo = tensor_to_f32(opt_tensor(g, "blk.%d.attn_output.bias", i),
                          m->n_embd, &ok);
    // olmo2's QK norms span the whole projection (q_dim, kv_dim), so they are bound at that width: read at one
    // head's, tensor_to_f32 (which checks only that the tensor holds enough values) would take the first head's
    // slice without a word. The file must carry them, and both post-norms, or it is not an OLMo 2 block.
    gguf_tensor *qn = m->qk_norm_full ? need_tensor(g, "blk.%d.attn_q_norm.weight", i, &ok)
                                      : opt_tensor(g, "blk.%d.attn_q_norm.weight", i);
    gguf_tensor *kn = m->qk_norm_full ? need_tensor(g, "blk.%d.attn_k_norm.weight", i, &ok)
                                      : opt_tensor(g, "blk.%d.attn_k_norm.weight", i);
    if (m->qk_norm_full && ok && (qn->ne[0] != (uint64_t)qd_l || kn->ne[0] != (uint64_t)kd_l)) {
        bind_err(m, "error: olmo2: blk.%d's QK norms are %llu and %llu wide where the q and k projections are %d "
                 "and %d\n", i, (unsigned long long)qn->ne[0], (unsigned long long)kn->ne[0], qd_l, kd_l);
        ok = false;
    }
    l->qnorm_w = tensor_to_f32(qn, m->qk_norm_full ? qd_l : model_head_dim(m, i), &ok);
    l->knorm_w = tensor_to_f32(kn, m->qk_norm_full ? kd_l : model_head_dim(m, i), &ok);
    // Qwen3.5's post_attention_norm is the FFN input norm (loaded as
    // ffn_norm_w above), not a sandwich norm on the attention projection.
    // qwen35 AND gpt-oss already consumed post_attention_norm as the FFN
    // input norm above; loading it here too would apply it a second time
    // to the attention output (the gemma-style placement) and quietly
    // corrupt every layer.
    l->post_attn_norm_w = (m->qwen35 || m->gptoss) ? NULL
        : tensor_to_f32(m->post_norm_only ? need_tensor(g, "blk.%d.post_attention_norm.weight", i, &ok)
                                          : opt_tensor(g, "blk.%d.post_attention_norm.weight", i),
                        m->n_embd, &ok);
    l->post_ffn_norm_w  = tensor_to_f32(m->post_norm_only ? need_tensor(g, "blk.%d.post_ffw_norm.weight", i, &ok)
                                                          : opt_tensor(g, "blk.%d.post_ffw_norm.weight", i),
                                        m->n_embd, &ok);
    *okp = ok;
    return true;
}

static bool bind_layer(model_t *m, gguf_file *g, const char *arch, int i,
                       bool fused_qkv) {
    bool ok = true;
    char key[128];
    layer_t *l = &m->layers[i];
    if (m->nemotron_h) {
        // Nemotron-H blocks are three mutually-exclusive kinds with a single
        // norm and no ffn_norm tensor; bind each fully and skip the shared
        // recurrent/attention/FFN binding below.
        if (!nemotron_bind_layer(m, g, l, i)) return false;
        return true;
    }
    // Removed sublayers (declared by the per-layer arrays, admitted at the
    // geometry gate): the branch's tensors are absent from the file and
    // its node is omitted from the forward pass. Norms stay in the file
    // (kilobytes; they keep the residual plumbing identical to the
    // zeroed form) and are bound as usual.
    const bool no_attn = m->l_no_attn && i < m->n_layer && m->l_no_attn[i];
    const bool no_ffn  = m->l_no_ffn  && i < m->n_layer && m->l_no_ffn[i];
    l->skip_mixer = no_attn;
    l->skip_ffn   = no_ffn;
    if ((no_attn || no_ffn) && fused_qkv) {
        bind_err(m, "error: blk.%d declares a removed sublayer, but "
                 "fused-QKV families are not supported for removal\n", i);
        return false;
    }
    // per-layer FFN width: the ARRAY form answers per index, the scalar
    // form (every other export) answers every index with m->n_ff
    l->n_ff = no_ffn ? m->n_ff
            : (int)gguf_get_u32_idx(g, AK("feed_forward_length"),
                                    (uint64_t)i, (uint32_t)m->n_ff);
    if (l->n_ff <= 0 || l->n_ff > m->n_ff) {
        bind_err(m, "error: layer %d FFN width %d outside (0, %d]\n",
                 i, l->n_ff, m->n_ff);
        return false;
    }
    // qwen4exp has no pre-norms: the hyper-connection mixers replace
    // them (bound by bind_hc_block below), so both reads are optional
    // there and tensor_to_f32(NULL) leaves the norm pointers NULL.
    // olmo2 has none either: its blocks norm only their branches' outputs (post_attention_norm and post_ffw_norm,
    // bound in bind_layer_norms), and a file that carries a pre-norm is not the publisher's model
    if (m->post_norm_only && (opt_tensor(g, "blk.%d.attn_norm.weight", i) || opt_tensor(g, "blk.%d.ffn_norm.weight", i))) {
        bind_err(m, "error: olmo2: blk.%d carries a pre-norm (attn_norm or ffn_norm); an OLMo 2 block normalises "
                 "only after attention and after the MLP\n", i);
        return false;
    }
    gguf_tensor *an = m->post_norm_only ? NULL
                    : m->hyper_conn ? opt_tensor(g, "blk.%d.attn_norm.weight", i)
                                    : need_tensor(g, "blk.%d.attn_norm.weight", i, &ok);
    // gpt-oss shares qwen35's shape here: post_attention_norm IS the FFN
    // input norm and there is no ffn_norm tensor at all.
    gguf_tensor *fn = m->post_norm_only ? NULL
                    : m->hyper_conn ? opt_tensor(g, "blk.%d.post_attention_norm.weight", i)
                    : (m->qwen35 || m->gptoss)
        ? need_tensor(g, "blk.%d.post_attention_norm.weight", i, &ok)
        : need_tensor(g, "blk.%d.ffn_norm.weight", i, &ok);
    l->recurrent = layer_is_recurrent(m, g, i);
    if (m->hyper_conn && !bind_hc_block(m, g, l, i)) return false;
    if ((m->gptoss || m->flint) && !no_attn)
        l->attn_sinks = tensor_to_f32(
            need_tensor(g, "blk.%d.attn_sinks.weight", i, &ok),
            m->n_head, &ok);
    if (l->recurrent && m->qwen35) {
        if (!bind_deltanet_mixer(m, g, l, i, an, fn, &ok)) return false;
        l->out_scale = 1.0f;
        // a dense Qwen 3.5 block bound its FFN with the mixer
        if (m->n_expert == 0) return true;
        // qwen4exp recurrent block: falls through to the shared MoE
        // binding below; every attention read there is behind
        // !l->recurrent already
    }
    if (l->recurrent && m->granite_hybrid && !bind_mamba2_mixer(m, g, l, i, &ok)) return false;
    if (l->recurrent && m->lfm2 && !bind_lfm2_mixer(m, g, l, i, &ok)) return false;
    if (!l->recurrent && !no_attn &&
        !(m->deepseek2 ? bind_mla(m, g, l, i, &ok)
                       : bind_attention(m, g, l, i, fused_qkv, &ok)))
        return false;
    if (no_attn && !bind_removed_mixer(m, g, i)) return false;
    if (!l->recurrent && !fused_qkv && !no_ffn &&
        (m->n_expert == 0 || i < m->n_dense_lead)) {
        // Apertus has no ffn_gate: its MLP is up -> xielu -> down.
        // Every other dense arch here is gated, so the tensor stays
        // required unless the activation is the ungated one.
        l->w_gate = m->ffn_act == ACT_XIELU
                    ? opt_tensor(g, "blk.%d.ffn_gate.weight", i)
                    : need_tensor(g, "blk.%d.ffn_gate.weight", i, &ok);
        l->w_up   = need_tensor(g, "blk.%d.ffn_up.weight", i, &ok);
    }
    if (no_ffn && !bind_removed_ffn(m, g, i)) return false;
    if (m->n_expert > 0 && i >= m->n_dense_lead) {
        if (!bind_layer_moe(m, g, l, i, &ok)) return false;
    } else if (!no_ffn) {
        l->w_down = need_tensor(g, "blk.%d.ffn_down.weight", i, &ok);
    }
    if (!ok) return false;
    // Validate the projection weights against the geometry the forward pass
    // will drive them with, so a tensor smaller than the declared shape is
    // rejected here rather than read past at decode time. attn_output and
    // ffn_down share their layout across every dense variant; Q/K/V and
    // gate/up are fused for phi3 (validated above) or doubled for qwen35,
    // so shape-check those only for the plain llama-family layout.
    if (!bind_check_projections(m, l, i, fused_qkv)) return false;
    if (!bind_layer_norms(m, g, l, i, an, fn, &ok)) return false;
    if (m->n_embd_ple > 0 && !bind_layer_ple(m, g, l, i, &ok)) return false;
    l->out_scale = 1.0f;
    gguf_tensor *osc = opt_tensor(g, "blk.%d.layer_output_scale.weight", i);
    // a stored value: the fit's dry bind has none to read and keeps 1
    if (osc && osc->type == T_F32 && osc->ne[0] >= 1 && !t_bind_dry)
        l->out_scale = ((const float *)osc->data)[0];
    if (!ok) return false;  // a norm/bias materialization OOMed this layer
    return true;
}

// The ids a checkpoint must never emit (tokenizer.ggml.suppress_tokens).
static bool bind_suppress_tokens(model_t *m, gguf_file *g) {
    // checkpoint workaround (gemma4 ships one): ids the model must never emit;
    // their logits are forced to -inf after every forward pass
    gguf_kv *sup = gguf_get(g, "tokenizer.ggml.suppress_tokens");
    if (sup && sup->arr_raw && sup->arr_type == GGUF_T_I32 && sup->arr_n > 0) {
        // memcpy per element: a GGUF array sits at whatever offset it landed
        // on, so indexing arr_raw as int32_t* is a misaligned load (UBSan
        // flagged it on the --suppress-all-but-eos fixture).
        const uint8_t *raw = sup->arr_raw;
        // A failed suppress list is not optional to skip: these ids are tokens
        // the checkpoint must never emit, so run without it would be silently
        // wrong. Fail the load instead.
        m->suppress = malloc(sizeof(int32_t) * sup->arr_n);
        if (!m->suppress) return false;
        for (uint64_t i = 0; i < sup->arr_n; i++) {
            int32_t id;
            memcpy(&id, raw + i * sizeof(int32_t), sizeof id);
            if (id >= 0 && id < m->n_vocab) m->suppress[m->n_suppress++] = id;
        }
    }
    return true;
}

// The KV cache format a request asked for (q8, k8v4, fp4), where the head
// geometry and the GPU backend allow it; f16 otherwise.
static void bind_kv_layout(model_t *m, const model_params *p) {
    // KV storage format. q8_0 halves the cache again and is supported by both
    // the CPU path and the CUDA kernels, so it is decided here — before the
    // reservation auto-fit — and the sizing below uses the real per-token cost.
    // Requires per-HEAD block alignment, not just per-row: attention slices the
    // row at kvh*head_dim, which must land on a q8 block boundary.
    // which formats the heads take: the one rule --info fit asks too
    const unsigned fmts = model_kv_formats(m->l_head_dim, m->n_layer, m->head_dim);
    if (p->kv_q8) {
        bool aligned = fmts & MODEL_KV_FMT_Q8;
        // a GPU backend without q8 attention kernels would read the blocks as
        // fp16, so fall back rather than corrupt
        char gname[128];
        bool gpu_path = p->gpu_mode == GPU_AUTO && gpu_available(gname, sizeof(gname));
        if (!aligned)
            fprintf(stderr, "kv: head_dim not a multiple of 32 — keeping f16\n");
        else if (gpu_path && !gpu_kv_q8_ok())
            fprintf(stderr, "kv: this GPU backend has no q8_0 attention kernels "
                            "— keeping f16 (use --gpu off for a q8 cache)\n");
        else
            m->kv_q8 = true;
    }
    // fp4 (16-value blocks, 9 bytes) sits below q8 on the same ladder and is
    // decided the same way; a request for both is a CLI error upstream.
    // k8v4: q8 rows for K (head_dim % 32) and fp4 rows for V (head_dim % 16),
    // so it needs both formats' kernels on a GPU backend
    if (p->kv_split && !m->kv_q8) {
        bool aligned = fmts & MODEL_KV_FMT_K8V4;
        char gname[128];
        bool gpu_path = p->gpu_mode == GPU_AUTO && gpu_available(gname, sizeof(gname));
        if (!aligned)
            fprintf(stderr, "kv: head_dim not a multiple of 32 — keeping f16\n");
        else if (gpu_path && !(gpu_kv_q8_ok() && gpu_kv_fp4_ok()))
            fprintf(stderr, "kv: this GPU backend lacks q8 or fp4 attention kernels "
                            "— keeping f16 (use --gpu off for a k8v4 cache)\n");
        else
            m->kv_split = true;
    }
    if (p->kv_fp4 && !m->kv_q8 && !m->kv_split) {
        bool aligned = fmts & MODEL_KV_FMT_FP4;
        char gname[128];
        bool gpu_path = p->gpu_mode == GPU_AUTO && gpu_available(gname, sizeof(gname));
        if (!aligned)
            fprintf(stderr, "kv: head_dim not a multiple of 16 — keeping f16\n");
        else if (gpu_path && !gpu_kv_fp4_ok())
            fprintf(stderr, "kv: this GPU backend has no fp4 attention kernels "
                            "— keeping f16 (use --gpu off for an fp4 cache)\n");
        else
            m->kv_fp4 = true;
    }
    // --kv f32 (R6.32) and --train-kv-f32 (R8.25.2): K and V rows kept f32, so
    // the forward (and a training run's backward) reads the projections
    // unrounded; on the CPU, and on a GPU backend whose attention reads f32
    // rows (CUDA since R6.33; Metal does not, and main.c refuses it there)
    if (p->kv_f32 && !m->kv_q8 && !m->kv_split && !m->kv_fp4) {
        char gname[128];
        bool gpu_path = p->gpu_mode == GPU_AUTO && gpu_available(gname, sizeof(gname));
        if (!gpu_path || gpu_kv_f32_ok())
            m->kv_f32 = true;
    }
}

// Each family's own metadata binders, in one place (R6.68.28). `late` false is
// the stage before the NextN and sliding-window defaults (bind_mtp_layers,
// bind_swa_default), which read what these set; true is the stage after them,
// where a binder may read the trunk's block count. No default case: -Wswitch
// (on under -Wall, an error under STRICT) refuses a row of arch.h whose
// family has no line here.
static bool bind_arch_meta(model_t *m, gguf_file *g, const char *arch, bool late) {
    switch (m->ad->id) {
    case ARCH_GEMMA3:       return late || bind_meta_gemma3(m, g, arch);
    case ARCH_GPT_OSS:      return late || bind_meta_gptoss(m, g, arch);
    case ARCH_OLMO2:        return late || bind_meta_olmo2(m, g, arch);
    case ARCH_AFMOE:        return late || bind_meta_afmoe(m, g, arch);
    case ARCH_SPARK2_5:     return late || bind_meta_spark25(m, g, arch);
    case ARCH_K2_HORIZON:   return late || bind_meta_k2h(m, g, arch);
    case ARCH_FLINT:        return late || bind_meta_flint(m, g, arch);
    case ARCH_DEEPSEEK2:    return late || bind_meta_deepseek2(m, g, arch);
    // mellum (JetBrains Mellum2.x) is qwen3moe's attention and router with a
    // 3:1 sliding/full layout: bind_swa_default reads its boolean pattern, the
    // local table ropes at rope.freq_base_swa unscaled, and YaRN with its
    // magnitude factor applies to the full layers only (model_rope_mscale).
    case ARCH_QWEN3: case ARCH_QWEN3MOE: case ARCH_MELLUM:
        return late || bind_meta_qwen3(m, g, arch);
    // clef is a Qwen3.5/Qwen3.8 backbone under its own key prefix, with a
    // decision head on top (bound after the layers, model_clef_bind)
    // qwen35moe (Qwen3.5/3.6-35B-A3B and their derivatives): the Qwen 3.5
    // token mixer with routed experts and a sigmoid-gated shared expert on
    // every block, the generic MoE reader's softmax/renormalize routing,
    // and none of qwen4exp's hyper-connections, PLE or indexer
    case ARCH_QWEN35: case ARCH_QWEN35MOE: case ARCH_CLEF:
        return !late || bind_meta_qwen35(m, g, arch);
    case ARCH_QWEN4EXP:
        return !late || (bind_meta_qwen35(m, g, arch) && bind_meta_qwen4exp(m, g, arch));
    case ARCH_APERTUS:      return !late || bind_meta_apertus(m, g, arch);
    case ARCH_GEMMA4:       return !late || bind_meta_gemma4(m, g, arch);
    case ARCH_GRANITE:      return !late || bind_meta_granite(m, g, arch);
    case ARCH_GRANITEHYBRID: return !late || bind_meta_granitehybrid(m, g, arch);
    case ARCH_NEMOTRON_H: case ARCH_NEMOTRON_H_MOE:
        return !late || bind_meta_nemotron_h(m, g, arch);
    case ARCH_MUSE_GLIMMER: return !late || bind_meta_muse(m, g, arch);
    case ARCH_LFM2: case ARCH_LFM2MOE:
        return !late || bind_meta_lfm2(m, g, arch);
    // the shared binders alone (an unknown name runs under
    // RUNNER_ALLOW_UNKNOWN_ARCH, llama-style)
    case ARCH_LLAMA: case ARCH_QWEN2: case ARCH_STABLELM: case ARCH_PHI3:
    case ARCH_MISTRAL3: case ARCH_UNKNOWN:
        return true;
    // inkling2_loop binds through its own source (model_inkling2_bind) before any plan, so it never reaches here
    case ARCH_INKLING2_LOOP:
        return false;
    // refused at admission, never bound
    case ARCH_GEMMA: case ARCH_GEMMA2: case ARCH_COUNT:
        return false;
    }
    return false;
}

// The plan step (R6.68.29): what a load decides about a file's geometry, from
// its header alone. The loader's own metadata binders in the loader's order:
// admission, the shared hyperparameters, each family's binders (bind_arch_meta)
// around the NextN and sliding-window defaults, the resolved defaults, the
// MoE geometry and the geometry gate. None reads a tensor's data, so a header
// without its data section (--info fit on a partial download) plans as the
// file it heads. It sets m->arch and m->ad and every scalar and per-layer
// table those binders fill (head widths and counts, the sliding pattern, the
// shared-KV map, the NextN count); model_bind_weights then binds the tensors
// over it, and a plan made for its own sake is released with
// model_free_weights.
static bool model_plan(model_t *m, gguf_file *g, const model_params *p) {
    // the agent profile before anything else, as the load always checked it
    // (R6.68.50: it sat in model_bind_weights, ahead of the plan, so --info
    // fit priced a file whose profile the load refuses)
    if (!bind_agent_profile(m, g)) return false;
    const char *arch = gguf_get_str(g, "general.architecture", "?");
    if (!bind_admit_architecture(m, arch)) return false;
    if (!bind_refuse_rotated_basis(m, g)) return false;
    // The hybrid families type their blocks with zeros in the per-layer
    // arrays (nemotron_h: head_count_kv / feed_forward_length; granitehybrid:
    // head_count_kv). Their own blocks below read those arrays; the removal
    // reading of a zero (this block's sublayer was dropped from the file)
    // applies to every other architecture.
    const bool hybrid_typed = m->ad->hybrid_typed;

    if (!bind_hparams(m, g, arch, hybrid_typed)) return false;
    if (!bind_arch_meta(m, g, arch, false)) return false;
    if (!bind_mtp_layers(m, g, arch, p)) return false;
    if (!m->l_is_swa && !bind_swa_default(m, g, arch)) return false;
    // (no qwen35-family binder reads it; qwen4exp's sets it)
    m->ple4_layer = -1;
    if (!bind_arch_meta(m, g, arch, true)) return false;
    if (!bind_resolve_defaults(m, g, arch)) return false;
    if (!bind_meta_moe(m, g, arch)) return false;
    if (m->deepseek2) {
        // the publisher's norm_topk_prob is false and the GGUF says so by
        // omission (llama.cpp reads expert_weights_norm with default false
        // for this arch); bind_meta_moe defaults it true for Qwen and Mixtral
        char key[128];
        m->expert_norm_w = gguf_get_bool(g, AK("expert_weights_norm"), false);
    }
    return bind_validate_geometry(m, g, arch, hybrid_typed);
}

// The load's tensor half, after model_plan: every tensor the plan's geometry
// names, found, typed and shape-checked against it and its f32 vectors
// converted, block by block (bind_layer), then the NextN/MTP head when p->mtp
// asks for one, the Clef head and the ids a checkpoint must never emit.
static bool bind_tensors(model_t *m, gguf_file *g, const model_params *p) {
    const char *arch = gguf_get_str(g, "general.architecture", "?");
    if (!bind_global_tensors(m, g)) return false;

    // one spare slot: block n_layer is the NextN/MTP head when consumed
    m->layers = calloc(m->n_layer + 1, sizeof(layer_t));
    if (!m->layers) return false;
    // phi3 fuses Q/K/V into attn_qkv and gate/up into ffn_up: five slice
    // descriptors per layer, pointing into the mmapped weights
    bool fused_qkv = m->ad->id == ARCH_PHI3;
    size_t views = m->hyper_conn ? ((size_t)m->n_layer + 1) * QWEN4_FUSED_VIEWS
                 : fused_qkv || m->attn_qkv_split ? (size_t)m->n_layer * 5 : 0;
    if (views) {
        m->fused_splits = calloc(views, sizeof(gguf_tensor));
        if (!m->fused_splits) return false;
    }
    // NextN/MTP head consumption (model_params.mtp): block n_layer has the
    // backbone's attention shape and is bound by this same loop, then the
    // head-only tensors by model_mtp_bind. Fail closed on an explicit
    // request the export or family cannot honour: a caller who asked for
    // drafts must not silently get plain decoding.
    bool bind_mtp = false;
    if (p->mtp) {
        const char *why = m->mtp_layers == 0 ? "the export declares no predictor block"
                        : m->mtp_layers != 1 ? "only a single predictor block is consumable"
                        : fused_qkv ? "fused-QKV families are not supported"
                        : ((m->n_expert > 0 && !m->hyper_conn && !m->qwen35) || m->nemotron_h ||
                           // qwen35's table only zeroes its DeltaNet layers (R3.44)
                           m->granite_hybrid || (m->l_head_kv && !m->qwen35) || m->l_head_dim ||
                           m->kv_src || m->n_embd_ple > 0)
                            ? "only dense attention, Gated DeltaNet or hyper-connection "
                              "MoE backbones are supported"
                        : NULL;
        if (why) {
            bind_err(m, "error: mtp: %s\n", why);
            return false;
        }
        bind_mtp = true;
    }
    for (int i = 0; i < m->n_layer + (bind_mtp ? 1 : 0); i++)
        if (!bind_layer(m, g, arch, i, fused_qkv)) return false;
    // R3.47: a fold slot for each layer that carries recurrent state; an
    // attention, MLP-only or NextN block holds none
    if ((m->qwen35 || m->granite_hybrid || m->nemotron_h || m->lfm2) &&
        !recurrent_layout_1150()) {
        m->rec_slot = malloc(sizeof(int) * (size_t)m->n_layer);
        if (!m->rec_slot) return false;
        m->n_rec = 0;
        for (int i = 0; i < m->n_layer; i++)
            m->rec_slot[i] = m->layers[i].recurrent ? m->n_rec++ : -1;
    }
    if (bind_mtp && !model_mtp_bind(m, g)) return false;
    if (m->ad->id == ARCH_CLEF && !model_clef_bind(m, g, arch)) return false;

    // gemma4 dropped the plus-one norm convention (unlike gemma1-3): its
    // RMSNorm is the standard x_normed * weight, so norm weights are used raw.

    if (!bind_suppress_tokens(m, g)) return false;
    return true;
}

static bool model_bind_weights(model_t *m, const char *path, const model_params *p) {
    // The fit's dry bind binds placeholders, never a load: fit_plan holds
    // t_bind_dry around one bind_tensors call and loads nothing, so this is
    // reached only by a defect, and then refuses rather than bind (R6.68.45).
    if (t_bind_dry) {
        fprintf(stderr, "error: a model load was started inside --info fit's "
                "dry bind; refused\n");
        return false;
    }
    if (!gguf_open(&m->gf, path)) return false;
    gguf_file *g = &m->gf;
    // inkling2_loop has its own engine and weight source: none of the llama-style plan or binding below applies
    if (!strcmp(gguf_get_str(g, "general.architecture", ""), "inkling2_loop")) {
        size_t n = strlen(path) + 1;
        m->path = malloc(n);
        if (!m->path) return false;
        memcpy(m->path, path, n);
        model_record_file_id(m, path);
        return model_inkling2_bind(m, p);
    }
    m->plan_only = false;   // a load's plan always speaks (bind_err, bind_note)
    // the plan first, its agent-profile check first of all (R6.68.50): a file
    // it refuses is refused before the load allocates its path or tensors
    if (!model_plan(m, g, p)) return false;
    // kept for the backend's shared-weight registry: two instances of the same
    // file are what let `--parallel N` upload the weights once
    size_t plen = strlen(path) + 1;
    m->path = malloc(plen);
    if (!m->path) return false;
    memcpy(m->path, path, plen);
    model_record_file_id(m, path);
    if (!bind_tensors(m, g, p)) return false;
    // R22.11: the Qwen4 guard after the binding, which sets the vocabulary
    // from token_embd's shape: the checked-geometry match reads every field it
    // compares only once all of them are set (before it, n_vocab is 0)
    if (!qwen4_execution_allowed(m, p)) return false;
    if (m->qwen4_text_export && !qwen4_checked_geometry(m))
        bind_note(m, "warning: RUNNER_ALLOW_UNVERIFIED_QWEN4=1 runs a Qwen4 text export whose "
                  "geometry is not checked against the publisher's reference\n");
    else if (m->qwen4_text_export && qsa_device_route_for(m, p->gpu_mode))
        bind_note(m, "warning: RUNNER_ALLOW_UNVERIFIED_QWEN4=1 opens Qwen4's device "
                  "route, which is not yet checked against the publisher's reference\n");

    bind_kv_layout(m, p);

    return true;
}

// The per-instance half: everything sized by this sequence's context, batch
// and thread count, allocated fresh for every model_t even when the weights
// above are shared. The split is at exactly the line where the load stops
// reading the file and starts sizing buffers -- `path` and the gguf handle are
// not referenced past here, which is what makes the seam a clean one.
// Reservation auto-fit arithmetic, split out from model_alloc_runtime so it can
// be tested at all. The regime it exists for -- a budget tight enough that the
// context has to shrink to fit -- is unreachable on a development machine with
// a fixture model: the per-slot head term alone is 256 MB, so on an 8 GB host
// even a 1% reservation leaves negative room and the branch never runs. Every
// number that matters here belongs to 7B-and-up models on 24 GB cards, so the
// only way to gate it is to feed those numbers in directly.
long long model_autofit_tokens(uint64_t budget, uint64_t weights,
                               uint64_t head_per_seq, uint64_t kv_per_tok,
                               int n_seq) {
    if (n_seq < 1) n_seq = 1;
    if (kv_per_tok == 0) return 0;
    // The reservation is a budget for the SERVER, not for one sequence, and the
    // two halves of the bill scale differently: weights are uploaded once and
    // shared by every slot, while the KV cache and the activation head are paid
    // per slot. Billing both once over-committed a multi-slot server by nearly
    // the slot count -- see the Qwen2.5-7B case in tests/test_autofit.c.
    long long head   = (long long)head_per_seq * n_seq;
    long long kv_all = (long long)kv_per_tok * n_seq;
    long long room   = (long long)budget - (long long)weights - head;
    return room > 0 ? room / kv_all : 0;
}

// Whether the KV-evicts-weights trade note applies. Split out for the same
// reason as the auto-fit above: the situation only arises on a partial GPU
// split caused by the KV cache rather than by the model simply being larger
// than the card, which takes a model bigger than any fixture here.
bool model_kv_trade_note(int gpu_layers, int n_layer, uint64_t kv_dev,
                         uint64_t weights) {
    // a full offload has made no trade, and neither has a load with nothing on
    // the device at all
    if (gpu_layers <= 0 || gpu_layers >= n_layer) return false;
    if (kv_dev == 0 || weights == 0) return false;
    // only when the KV is a big share of what is on the device: a split forced
    // by the model's own size is not a trade the user can take back with -c
    return kv_dev * 4 > weights;
}

static bool parse_u64_dec(const char *s, const char *end, uint64_t *out) {
    if (!s || s >= end) return false;
    uint64_t v = 0;
    for (const char *p = s; p < end; p++) {
        if (*p < '0' || *p > '9') return false;
        uint64_t d = (uint64_t)(*p - '0');
        if (v > (UINT64_MAX - d) / 10) return false;
        v = v * 10 + d;
    }
    *out = v;
    return true;
}

bool model_parse_os_budget_seam(const char *s, uint64_t *budget,
                                uint64_t *usage) {
    if (!s || !*s) return false;
    const char *comma = strchr(s, ',');
    uint64_t b = 0, u = 0;
    if (!comma) {
        if (!parse_u64_dec(s, s + strlen(s), &b)) return false;
    } else {
        if (!parse_u64_dec(s, comma, &b)) return false;
        const char *u_start = comma + 1;
        if (!parse_u64_dec(u_start, u_start + strlen(u_start), &u)) return false;
    }
    if (budget) *budget = b;
    if (usage) *usage = u;
    return true;
}

uint64_t model_gpu_budget_plan(uint64_t driver_free, uint64_t driver_total,
                               bool os_known, uint64_t os_budget, uint64_t os_usage,
                               int reserve_pct, uint64_t already_held,
                               model_gpu_budget_info *out) {
    uint64_t budget = driver_free;
    uint64_t os_avail = 0;
    bool os_bound = false;
    // The OS budget is what this process may keep resident before the OS
    // pages it (WDDM's QueryVideoMemoryInfo Budget); what it already holds
    // is counted against it. The driver's free view knows nothing of that
    // and over-promises on a card shared with the desktop.
    if (os_known) {
        os_avail = os_budget > os_usage ? os_budget - os_usage : 0;
        if (os_avail < budget) {
            budget = os_avail;
            os_bound = true;
        }
    }
    uint64_t rsv_cap = 0;
    bool reserve_bound = false;
    if (reserve_pct > 0) {
        rsv_cap = driver_total / 100 * (uint64_t)reserve_pct;
        uint64_t rsv_avail = rsv_cap > already_held ? rsv_cap - already_held : 0;
        if (rsv_avail < budget) {
            budget = rsv_avail;
            os_bound = false;
            reserve_bound = true;
        }
    }
    // A thirty-second of the budget, 512 MiB at least. It was a sixteenth
    // while the placement plan undercounted the device: on a 24 GB MIG slice
    // the plan missed ~2 GB (hyper-connection mixers, per-binding rounding)
    // and the 1.57 GB headroom was what absorbed it. With the plan counting
    // both (RUNNER_DEBUG_VRAM, 2026-10-08) it is within 0.1 GB of the
    // device's own figure on the RTX 3070 and the datacenter MIG slice, module
    // load and JIT cost 3 MB on either, and a sixteenth was margin on top of
    // margin: a pinned --cpu-moe 30 on Qwen3.8-Flash-Next lost its full split.
    uint64_t hr = budget / 32;
    if (hr < (512ull << 20)) hr = 512ull << 20;
    if (out) {
        *out = (model_gpu_budget_info){
            .budget = budget,
            .headroom = hr,
            .driver_free = driver_free,
            .driver_total = driver_total,
            .os_budget = os_known ? os_budget : 0,
            .os_usage = os_known ? os_usage : 0,
            .os_avail = os_avail,
            .reserve_cap = rsv_cap,
            .os_known = os_known,
            .os_bound = os_bound,
            .reserve_bound = reserve_bound,
        };
    }
    return budget;
}

uint64_t model_gpu_budget(uint64_t driver_free, uint64_t driver_total,
                          bool os_known, uint64_t os_budget, uint64_t os_usage,
                          int reserve_pct, uint64_t *headroom) {
    model_gpu_budget_info bi;
    model_gpu_budget_plan(driver_free, driver_total, os_known, os_budget,
                          os_usage, reserve_pct, 0, &bi);
    if (headroom) *headroom = bi.headroom;
    return bi.budget;
}

// The leading-layer fit every GPU backend makes, and the header estimate
// behind --fit with it: layers [0, K) go to the device in order while each
// one's cost still fits the budget, and the first that does not ends the
// run, so a later, smaller layer never jumps the queue. *used starts at what
// the device holds whatever the split and ends at the total with K layers;
// `cap` > 0 takes at most that many. The comparison is written so that a sum
// past 64 bits refuses rather than wraps; below that it is `used + cost >
// budget`, the test each backend made.
int gpu_plan_prefix(const uint64_t *cost, int n, int cap, uint64_t budget,
                    uint64_t *used) {
    int top = cap > 0 && cap < n ? cap : n;
    int k = 0;
    for (; k < top; k++) {
        if (*used > budget || cost[k] > budget - *used) break;
        *used += cost[k];
    }
    return k;
}

// A split that took every layer also owes `tail` (the output projection and,
// as the CUDA loader charges it, the token embedding a second time): it is
// full only if that fits too. Otherwise the last layer goes back to the host,
// so "the device holds every layer" and "the device holds the output" cannot
// disagree; a one-layer model keeps its layer. The layer handed back leaves
// *used here, by its cost[]: the accounting was each caller's own, and the
// CUDA loader's never did it, so its plan kept a host layer on the device
// and sized a narrower prompt window than --info fit predicted (R6.68.64).
bool gpu_plan_full_split(int *layers, int n_layer, uint64_t *used,
                         const uint64_t *cost, uint64_t tail, uint64_t budget,
                         bool *gave_back) {
    *gave_back = false;
    if (*layers != n_layer) return false;
    if (*used <= budget && tail <= budget - *used) return true;
    if (*layers > 1) {
        (*layers)--;
        *gave_back = true;
        uint64_t c = cost[*layers];
        *used = c < *used ? *used - c : 0;
    }
    return false;
}

// --cpu-moe auto: what survives the layer split buys whole expert banks,
// shallowest first among the device layers, while each fits with `owed`
// still held back; host[l] turns false for every bank placed. A retry after
// an out-of-memory init (trim > 0) then hands back the deepest of them until
// at most placed_before - trim stay. Returns the banks on the device; *used
// is updated by what was placed and handed back.
int gpu_plan_expert_banks(const bool *is_moe, const uint64_t *bank, int layers,
                          uint64_t owed, uint64_t budget, uint64_t *used,
                          bool *host, int trim, int placed_before) {
    int placed = 0;
    for (int l = 0; l < layers; l++) {
        if (!is_moe[l]) continue;
        if (*used > budget || bank[l] > budget - *used ||
            owed > budget - *used - bank[l]) break;
        *used += bank[l];
        host[l] = false;
        placed++;
    }
    for (int l = layers - 1; l >= 0 && trim > 0 && placed > 0; l--) {
        if (!is_moe[l] || host[l]) continue;
        if (placed <= placed_before - trim) break;
        host[l] = true;
        *used -= bank[l];
        placed--;
    }
    return placed;
}

// A tensor's device bytes in a plan. Uploaded on its own (bound: every
// --cpu-moe split, every spread file) it is a separate allocation, which the
// CUDA driver rounds up to its 2 MiB granularity; on Qwen3.8-Flash-Next's 707
// bindings that was 0.66 GB the plan never saw (RUNNER_DEBUG_VRAM,
// 2026-10-08). Inside one contiguous upload it costs its own bytes.
uint64_t gpu_plan_binding_bytes(uint64_t nbytes, bool bound) {
    return bound ? (nbytes + GPU_PLAN_GRAN - 1) / GPU_PLAN_GRAN * GPU_PLAN_GRAN
                 : nbytes;
}

// The stretches of the file a set of tensors occupies (the CUDA weights,
// cuda.c tensor_runs): the tensors sorted by offset (off[i], len[i]), a gap
// of up to `gap` bytes joined into the stretch around it, since a separate
// allocation would round up by as much. Writes each stretch to lo[k], hi[k]
// when they are not NULL; returns how many. One stretch is uploaded as the
// contiguous image, several as one binding each. (A device image once ran
// from the file's first tensor through its last device tensor, and a file
// with output.weight at its head overshot the plan by 8%, 1.9 GB on a 24 GB
// slice.)
int gpu_plan_runs(const uint64_t *off, const uint64_t *len, int n, uint64_t gap,
                  uint64_t *lo, uint64_t *hi) {
    int k = 0;
    uint64_t a = 0, e = 0;
    for (int i = 0; i < n; i++) {
        uint64_t o = off[i], end = off[i] + len[i];
        if (i > 0 && o <= e + gap) { if (end > e) e = end; continue; }
        if (i > 0) { if (lo) { lo[k] = a; hi[k] = e; } k++; }
        a = o; e = end;
    }
    if (n > 0) { if (lo) { lo[k] = a; hi[k] = e; } k++; }
    return k;
}

// An integrated device's "VRAM" is system RAM: its offload budget is also
// bounded by what the OS says is available (0: the OS could not tell).
uint64_t gpu_plan_unified_cap(uint64_t budget, uint64_t ram_available) {
    return ram_available && ram_available < budget ? ram_available : budget;
}

int model_autofit_clamp(long long best, int n_ctx_train) {
    int n = best > (long long)n_ctx_train ? n_ctx_train : (int)best;
    if (n < 512) n = 512;   // a floor: below this the window is not usable
    return n;
}

// Default prompt batch when no `-b` is given. The Metal tiled prefill GEMM
// (kernels.metal k_mm_*, MM_TN columns per threadgroup) gets more reuse out
// of every staged weight tile the more columns are in flight per dispatch, so
// a bigger batch is a real prefill win on the GPU path: measured on an M1
// (e2b-q40, -c 1024, pre-MM_TN-widening kernel), `-b 512` gave +9%
// prompt_tok_s over the old flat default of 64. CPU-only decode has no tiled
// kernel to feed, so a bigger default there would only cost scratch memory
// for nothing -- it stays at 64.
//
// That scratch is real, though: every B-scaled buffer below (x/xb/xb2/q/
// k_tmp/v_tmp/hb/hb2, and for MoE the grouped-prefill buffers) grows linearly
// with the batch, and measured peak process footprint on e2b-q40 went
// 250 MB (b=64) -> 524 MB (b=256) -> 897 MB (b=512). On the shared 8 GB M1
// this was measured on, free RAM alone swung from ~2.4 GB to ~470 MB just
// from other desktop activity between two `vm_stat` calls minutes apart, so
// unconditionally defaulting to 512 would be a real eviction risk exactly on
// the machine this lever targets. Scale the default down instead of ignoring
// the box's actual headroom.
// Prompt-batch default as a pure function of TOTAL RAM. It used to be sized
// from FREE RAM at launch, which made the sampled tokens of any reassociating
// prefill path depend on what else the machine was doing that day — an
// ambient input hiding inside "same executable and inputs". Total RAM is a
// fixed machine fact, so the same command now picks the same batch on the
// same machine, every day. The cost of determinism: a lightly-loaded small
// machine no longer opportunistically takes 512 (the measured M1 win at 512
// was +9% prompt tok/s over 64; a fixed 256 keeps most of it). -b overrides,
// as ever. Gated in test_thread_default.c.
int model_batch_default_for(uint64_t total_ram) {
    if (!total_ram) return 512;                       // unmeasurable: modern default
    if (total_ram < (uint64_t)6 << 30)  return 64;    // small machine, stay flat
    if (total_ram < (uint64_t)12 << 30) return 256;   // 8 GB class: fixed half-win
    return 512;
}

// R3.74: the default prompt batch of a load in this GPU mode on a machine of
// this much total RAM, the one rule both the load and main's preflight use.
// --gpu auto takes the RAM rule. The CPU route (GPU_OFF: --gpu off, -ngl 0,
// a session image's run) takes the same rule capped at 256: since R3.60 a
// prompt's rows are the same bytes at any width, -b 256 read about 9% faster
// than 64 on the CPU route, and 512 is not measured there.
int model_batch_default(int gpu_mode, uint64_t total_ram) {
    int b = model_batch_default_for(total_ram);
    return gpu_mode == GPU_AUTO ? b : (b > 256 ? 256 : b);
}

// What this instance asks of the GPU split: the VRAM cap, a forced layer
// count, and the per-layer expert placement under --cpu-moe.
// RUNNER_MOE_HOT (R3.30): which of a host layer's experts the CUDA upload
// keeps in a device hot bank. The file is "layer expert" pairs, one a line,
// '#' to the line's end a comment; a pair listed twice counts once. Slots
// follow ascending expert order within a layer, so a bank that holds a whole
// layer has that layer's own layout. v1 covers the plain top-k SiLU MoE
// (Mellum's shape); every other expert FFN, and the knob without --cpu-moe,
// is refused rather than half honoured, as is a layer of more than
// MOE_HOT_MAX_EXPERT experts (model_moe_hot_terms' miss list).
#define MOE_HOT_MAX_EXPERT 256
bool model_moe_hot_parse(model_t *m, const char *text) {
    const char *why = NULL;
    if (!m->cpu_moe)
        why = "it places a --cpu-moe host layer's experts, and --cpu-moe is off";
    else if (m->moe_gemma || m->n_ff_shexp > 0 || m->hyper_conn || m->ffn_relu2 ||
             m->ffn_act != ACT_SILU)
        why = "v1 covers the plain top-k SiLU expert FFN only (no shared expert, "
              "dual branch or hyper-connections)";
    else if (m->n_expert > MOE_HOT_MAX_EXPERT)
        why = "v1 covers at most 256 experts a layer";
    for (int l = 0; !why && l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        if (ly->is_moe && (ly->moe_split || ly->ffn_gate_inp_b || ly->ffn_gate_exps_b ||
                           ly->ffn_up_exps_b || ly->ffn_down_exps_b || ly->down_exps_scale ||
                           ly->n_expert != m->n_expert))
            why = "v1 covers the plain top-k SiLU expert FFN only (no expert biases, "
                  "scales or split expert tensors)";
    }
    if (why) {
        fprintf(stderr, "error: RUNNER_MOE_HOT: %s\n", why);
        return false;
    }
    int ne = m->n_expert, nl = m->n_layer;
    bool *in = calloc((size_t)nl * ne, sizeof(bool));
    int *slot = malloc(sizeof(int) * (size_t)nl * ne);
    int *cnt = calloc((size_t)nl, sizeof(int));
    if (!in || !slot || !cnt) {
        free(in); free(slot); free(cnt);
        fprintf(stderr, "error: RUNNER_MOE_HOT: out of memory\n");
        return false;
    }
    int line = 0;
    for (const char *p = text; p && *p; ) {
        const char *eol = strchr(p, '\n');
        size_t len = eol ? (size_t)(eol - p) : strlen(p);
        char buf[128];
        line++;
        if (len >= sizeof buf) len = sizeof buf - 1;
        memcpy(buf, p, len);
        buf[len] = 0;
        char *hash = strchr(buf, '#');
        if (hash) *hash = 0;
        int l, e, at = 0;
        char c;
        if (sscanf(buf, " %d %d %n", &l, &e, &at) == 2) {
            if (sscanf(buf + at, " %c", &c) == 1)
                why = "a line holds more than a layer and an expert";
            else if (l < 0 || l >= nl || !m->layers[l].is_moe)
                why = "the layer is not an MoE layer of this model";
            else if (e < 0 || e >= ne)
                why = "the expert is out of the layer's range";
            else
                in[(size_t)l * ne + e] = true;
        } else if (sscanf(buf, " %c", &c) == 1) {
            why = "a line is not \"layer expert\"";
        }
        if (why) break;
        p = eol ? eol + 1 : NULL;
    }
    if (why) {
        fprintf(stderr, "error: RUNNER_MOE_HOT: line %d: %s\n", line, why);
        free(in); free(slot); free(cnt);
        return false;
    }
    int total = 0;
    for (int l = 0; l < nl; l++)
        for (int e = 0; e < ne; e++) {
            size_t i = (size_t)l * ne + e;
            slot[i] = in[i] ? cnt[l]++ : -1;
            total += in[i];
        }
    free(in);
    free(m->moe_hot_slot);
    free(m->moe_hot_n);
    m->moe_hot_slot = slot;
    m->moe_hot_n = cnt;
    m->moe_hot_total = total;
    return true;
}

static bool moe_hot_load(model_t *m) {
    const char *path = getenv("RUNNER_MOE_HOT");
    if (!path || !*path) return true;
    FILE *f = plat_fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "error: RUNNER_MOE_HOT: cannot open %s\n", path);
        return false;
    }
    size_t cap = 1 << 16, n = 0;
    char *text = malloc(cap + 1);
    for (size_t r; text && (r = fread(text + n, 1, cap - n, f)) > 0; ) {
        n += r;
        if (n == cap) {
            char *t = realloc(text, cap * 2 + 1);
            if (!t) { free(text); text = NULL; break; }
            text = t;
            cap *= 2;
        }
    }
    fclose(f);
    if (!text) {
        fprintf(stderr, "error: RUNNER_MOE_HOT: out of memory reading %s\n", path);
        return false;
    }
    text[n] = 0;
    bool ok = model_moe_hot_parse(m, text);
    free(text);
    return ok;
}

static bool runtime_placement(model_t *m, const model_params *p) {
    m->reserve_vram_pct = p->reserve_vram_pct;
    m->gpu_layers_override = p->gpu_layers_override;
    m->gpu_window_req = p->gpu_window;
    m->gpu_instances = p->n_seq > 1 ? p->n_seq : 1;
    m->cpu_moe = p->cpu_moe && m->n_expert > 0;
    m->cpu_moe_layers = p->cpu_moe_layers;
    if (m->cpu_moe) {
        // Per-layer expert placement. The default (and every non-CUDA build)
        // is the original all-on-host meaning; a CUDA upload may narrow it to
        // the requested count or to what the VRAM budget actually fits, and
        // publishes the outcome here so the forward path reads one array.
        m->moe_host = calloc((size_t)m->n_layer + 1, sizeof(bool));
        if (!m->moe_host) return false;
        model_moe_place_host(m, m->cpu_moe_layers);
        m->moe_host[m->n_layer] = true;   // the NextN/MTP block's experts, if any, stay on the host
    }
    return moe_hot_load(m);
}

// The context a load takes when none is asked for and no reservation sizes
// one: the trained context, at most 4096. One rule for the load and the fit.
static int model_ctx_default(int n_ctx_train) {
    return n_ctx_train < 4096 ? n_ctx_train : 4096;
}

// The context against the file's admitted cap (model_t.ctx_cap, R6.68.55): a
// context the caller asked for past it is refused with the reason in `why`,
// one the load chose (the default, a reservation's auto-fit) is held to it.
// The load's own reasons a GPU backend here would serve this model wrongly (runtime_gpu_admit prints the one it
// finds and runs the model on the CPU): removed sublayers, a LayerNorm family, weights or a head width no device
// path takes. NULL when none applies; `buf` holds a formatted reason. Needs no driver.
static const char *model_gpu_decline_why(const model_t *m, char *buf, size_t n) {
    if (m->n_removed > 0 && !gpu_removed_sublayers_ok())
        return "this backend does not omit removed sublayers (--remove-sublayer) yet";
    const char *why = model_gpu_cpu_only_why(m->arch, m->norm_groups);
    if (!why) why = model_gpu_weights_why(m->arch, &m->gf, buf, n);
    if (!why) why = model_gpu_odd_head_why(m, buf, n);
    return why;
}

// R22.11 PR 3a: whether this build's device backend would take the model at all, by the checks the device start
// itself makes that need no driver: the load's (model_gpu_decline_why) and the backend's own admission (gpu_takes,
// the function gpu_init calls). Asked before the context is fixed, so a route held for a device is one the backend
// takes: Metal declines qwen4exp and runs it on the CPU, and a load there is no longer held for a device it never
// gets. Quiet: gpu_init and runtime_gpu_admit print the reason when the load reaches them.
static bool model_device_admits(const model_t *m) {
    char why[sizeof m->route_fallback];
    return !model_gpu_decline_why(m, why, sizeof why) && gpu_takes(m, false);
}

// R22.11: whether a load could put Qwen4's attention on a device, which has
// no sparse attention yet: not under --gpu off, not for a model the backend
// declines (`admits`, model_device_admits), and not on a machine with no
// device this build can use (there the route is the CPU's whatever -g says).
// RUNNER_TEST_QWEN4_DEVICE_ROUTE=1 (a test seam) stands in for the device on
// a machine without one, so a suite with no device still reaches the device
// route's refusal and its context hold; the backend's admission is asked all
// the same
static bool qsa_device_route_possible(int gpu_mode, bool admits) {
    if (gpu_mode == GPU_OFF || !admits) return false;
    const char *seam = getenv("RUNNER_TEST_QWEN4_DEVICE_ROUTE");
    if (seam && strcmp(seam, "1") == 0) return true;
    char name[256];
    return gpu_available(name, (int)sizeof name);
}

// the route for a bound model: its admission asked only when a device route is asked for at all
static bool qsa_device_route_for(const model_t *m, int gpu_mode) {
    return gpu_mode != GPU_OFF && qsa_device_route_possible(gpu_mode, model_device_admits(m));
}

static bool model_ctx_admit(int cap, const char *arch, int asked, int *n_ctx,
                            char *why, size_t why_n, int qsa_cpu) {
    if (cap <= 0 || *n_ctx <= cap) return true;
    if (asked > 0) {
        if (qsa_cpu > 0)
            snprintf(why, why_n, "%s sparse attention runs on the CPU route up to %d "
                     "tokens, the longest context checked against the publisher's "
                     "reference so far (asked %d)", arch, cap, asked);
        else if (qsa_cpu < 0)
            snprintf(why, why_n, "%s sparse attention runs on the CPU route only in "
                     "this build: with a GPU route possible the context is held to the "
                     "indexer's top_k, %d tokens (asked %d); --gpu off admits more", arch,
                     cap, asked);
        else
            snprintf(why, why_n, "%s sparse attention (indexer top_k %d) is not "
                     "implemented; this build runs it dense and admits contexts up "
                     "to %d tokens (asked %d)", arch, cap, cap, asked);
        return false;
    }
    *n_ctx = cap;
    return true;
}

// The context and the prompt batch: the request's, or the reservation auto-fit
// over the RAM and VRAM budgets, or the default; the batch never exceeds it.
// False when the file's admission refuses the context asked for.
static bool runtime_context(model_t *m, const model_params *p) {
    int n_ctx = p->n_ctx;
    if (n_ctx <= 0 && (p->reserve_vram_pct > 0 || p->reserve_ram_pct > 0)) {
        // Reservation auto-fit: size the context to fill whatever the
        // reservation leaves after the weights, so small models grow their
        // window into the reserved room instead of idling at the default.
        //
        // The reservation is a budget for the SERVER, not for one sequence,
        // and the two halves of the bill scale differently: the weights are
        // uploaded once and shared by every slot, while the KV cache and the
        // activation head are paid per slot. Billing both once — which is what
        // this did until Phase 5 — over-committed a multi-slot server by
        // nearly the slot count. Measured on Qwen2.5-7B with
        // `--reserve-vram 40 --parallel 4 -c 0`: every slot independently
        // auto-fit to 32768 and allocated its own 1.88 GB cache, for 12.47 GB
        // against a 10.15 GB reservation, and the only thing that kept it from
        // being far worse was the train context capping the window.
        int n_seq = p->n_seq > 0 ? p->n_seq : 1;
        size_t kv_per_tok = 0;
        for (int l = 0; l < m->n_layer; l++) {
            if (model_kv_owner(m, l) != l) continue;  // shared-KV: no rows here
            int d = model_kv_dim(m, l);
            kv_per_tok += model_k_bytes_of(m, (size_t)d) +
                          (model_kv_v_shared(m) ? 0 : model_v_bytes_of(m, (size_t)d));
        }
        long long best = -1;
        if (p->reserve_ram_pct > 0) {
            // host budget covers the mmap'd weights plus the host KV copies
            size_t budget = plat_ram_bytes() / 100 * p->reserve_ram_pct;
            best = model_autofit_tokens(budget, gguf_mapped_size(&m->gf),
                                        MODEL_AUTOFIT_HEAD, kv_per_tok, n_seq);
        }
        if (p->reserve_vram_pct > 0 && p->gpu_mode == GPU_AUTO) {
            model_gpu_budget_info bi;
            if (gpu_device_budget(p->reserve_vram_pct, 0, true, &bi)) {
                // device budget covers one weights copy plus every slot's KV,
                // bounded by driver free, the OS video-memory budget, and --reserve vram=P
                long long fit = model_autofit_tokens(
                    (size_t)bi.budget, model_cuda_weight_estimate(m, p),
                    MODEL_AUTOFIT_HEAD, kv_per_tok, n_seq);
                if (best < 0 || fit < best) best = fit;
            }
        }
        if (best > 0) {
            n_ctx = model_autofit_clamp(best, m->n_ctx_train);
            if (n_seq > 1)
                fprintf(stderr, "reservation: auto-fit context %d (train %d, "
                        "%d slots sharing the budget)\n",
                        n_ctx, m->n_ctx_train, n_seq);
            else
                fprintf(stderr, "reservation: auto-fit context %d (train %d)\n",
                        n_ctx, m->n_ctx_train);
        }
    }
    if (n_ctx <= 0) n_ctx = model_ctx_default(m->n_ctx_train);
    char why[256];
    int chosen = n_ctx;
    // QSA holds the context to top_k on a device route while unchecked;
    // RUNNER_ALLOW_UNVERIFIED_QWEN4=1 lifts the hold on a backend with a QSA path
    bool dev = m->qsa && qsa_device_route_for(m, p->gpu_mode) &&
               !(gpu_qsa_ok() && qwen4_dev_switch_on());
    m->qsa_device_held = dev;   // model_alloc_runtime decides again if the device then does not start
    int cap = dev ? m->qsa_budget : m->ctx_cap;
    int qsa_cpu = !m->qsa ? 0 : dev ? -1 : 1;
    if (!model_ctx_admit(cap, m->arch, p->n_ctx, &n_ctx, why, sizeof why, qsa_cpu)) {
        fprintf(stderr, "error: %s\n", why);
        return false;
    }
    if (n_ctx < chosen && !m->qsa)
        fprintf(stderr, "%s: context %d, the indexer's top_k (sparse attention runs "
                "dense, which is exact up to it)\n", m->arch, n_ctx);
    else if (n_ctx < chosen)
        fprintf(stderr, "%s: context %d, %s\n", m->arch, n_ctx, qsa_cpu > 0
                ? "the longest context its sparse attention is checked to on the CPU route"
                : "the indexer's top_k: the device route has no sparse attention yet "
                  "(--gpu off admits more)");
    m->n_ctx = n_ctx;
    int batch_default = model_batch_default(p->gpu_mode, plat_ram_bytes());
    m->n_batch = p->n_batch > 0 ? p->n_batch : batch_default;
    if (m->n_batch > n_ctx) m->n_batch = n_ctx;
    return true;
}

// Bytes of one instance's KV cache with sliding layers owning `swa_rows`
// rows and the rest n_ctx, as runtime_kv_layout would allocate it.
static uint64_t kv_cache_bytes(const model_t *m, int swa_rows, int n_ctx) {
    uint64_t t = 0;
    for (int l = 0; l < m->n_layer; l++)
        if (model_kv_owner(m, l) == l)
            t += (uint64_t)(model_is_swa(m, l) ? swa_rows : n_ctx) *
                 model_kv_row_bytes_sum(m, l);
    return t;
}

// --kv-ring / RUNNER_KV_RING (the override): on, off, or auto. Auto turns
// the ring on when the weights plus every slot's flat cache would not fit
// what the model is placed in: the device's offload budget on a discrete
// GPU (the loader's own arithmetic, gpu_offload_budget), the working-set
// limit on unified memory, available RAM on the CPU. There the flat cache is
// what pushes layers off the device (or the host into paging); otherwise the
// ring buys nothing and costs some prefix-cache hits. The reason either way
// is kept for -v.
static bool kv_ring_wanted(model_t *m, const model_params *p, int rows, int n_ctx) {
    const char *src = NULL;
    int mode = model_kv_ring_resolve(p->kv_ring, &src);
    char *why = m->kv_ring_why;
    size_t cap_why = sizeof m->kv_ring_why;
    if (mode == KV_RING_ON)  { snprintf(why, cap_why, "on (%s)", src); return true; }
    if (mode == KV_RING_OFF) { snprintf(why, cap_why, "off (%s)", src); return false; }
    uint64_t slots = p->n_seq > 1 ? (uint64_t)p->n_seq : 1;
    uint64_t flat = kv_cache_bytes(m, n_ctx, n_ctx) * slots;
    uint64_t ring = kv_cache_bytes(m, rows, n_ctx) * slots;
    uint64_t weights = model_cuda_weight_estimate(m, p), cap = 0, head = 0;
    size_t ws = 0;
    const char *where;
    if (p->gpu_mode != GPU_OFF && gpu_offload_budget(p->reserve_vram_pct, &cap, &head)) {
        cap = cap > head ? cap - head : 0;
        where = "the device budget";
    } else if (p->gpu_mode != GPU_OFF && gpu_max_working_set(&ws)) {
        cap = ws;
        where = "the GPU working set";
    } else {
        // --reserve-ram P: this process may use P% of RAM
        cap = plat_ram_available_bytes();
        uint64_t share = p->reserve_ram_pct > 0
                       ? plat_ram_bytes() / 100 * (uint64_t)p->reserve_ram_pct : 0;
        if (share && share < cap) cap = share;
        where = share && share == cap ? "--reserve-ram's share of RAM" : "available RAM";
    }
    bool on = cap > 0 && ring < flat && weights + flat > cap;
    snprintf(why, cap_why, "%s (auto: weights %.0f MB + flat cache %.0f MB %s %s %.0f MB%s)",
             on ? "on" : "off", weights / 1e6, flat / 1e6, on ? "exceed" : "fit",
             where, cap / 1e6, on ? "" : "; --kv-ring on forces it");
    return on;
}

typedef struct {
    bool     used;
    bool     file_id_ok;
    uint64_t size, ino;
    int64_t  mtime_ns, ctime_ns;
    char     path[512];
    int      window, batch, n_ctx;
} kv_ring_note_key;

static pthread_mutex_t g_kv_ring_note_mu = PTHREAD_MUTEX_INITIALIZER;
static kv_ring_note_key g_kv_ring_noted[64];
static size_t g_kv_ring_noted_next;

// Emit the forced-but-unformed ring notice once per model file and geometry so
// --parallel slots of one file stay quiet while distinct swap models still warn.
static void kv_ring_unformed_note_once(const model_t *m, int n_ctx, const char *src) {
    bool seen = false;
    if (m->file_id_ok || m->path) {
        kv_ring_note_key k = {0};
        k.used = true;
        k.file_id_ok = m->file_id_ok;
        k.size = m->file_size;
        k.ino = m->file_ino;
        k.mtime_ns = m->file_mtime_ns;
        k.ctime_ns = m->file_ctime_ns;
        if (m->path) snprintf(k.path, sizeof k.path, "%s", m->path);
        k.window = m->swa_window;
        k.batch = m->n_batch;
        k.n_ctx = n_ctx;

        pthread_mutex_lock(&g_kv_ring_note_mu);
        for (size_t i = 0; i < sizeof g_kv_ring_noted / sizeof g_kv_ring_noted[0]; i++) {
            const kv_ring_note_key *e = &g_kv_ring_noted[i];
            if (!e->used || e->window != k.window || e->batch != k.batch || e->n_ctx != k.n_ctx)
                continue;
            if (k.file_id_ok && e->file_id_ok) {
                if (e->size == k.size && e->ino == k.ino &&
                    e->mtime_ns == k.mtime_ns && e->ctime_ns == k.ctime_ns) {
                    seen = true;
                    break;
                }
            } else if (!k.file_id_ok && !e->file_id_ok && e->size == k.size &&
                       !strcmp(e->path, k.path)) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            g_kv_ring_noted[g_kv_ring_noted_next] = k;
            g_kv_ring_noted_next = (g_kv_ring_noted_next + 1) %
                (sizeof g_kv_ring_noted / sizeof g_kv_ring_noted[0]);
        }
        pthread_mutex_unlock(&g_kv_ring_note_mu);
    }
    if (!seen)
        fprintf(stderr, "kv ring: %s requested, but ring needs window %d + batch %d < ctx %d; "
                "keeping flat cache\n", src, m->swa_window, m->n_batch, n_ctx);
}

// The KV cache's layout: the sliding-window ring (opt-in), every layer's
// offset into the cache and the MTP head's region.
static bool runtime_kv_layout(model_t *m, const model_params *p, int n_ctx) {
    // A sliding layer clamps its attention start to p - swa_window + 1, so rows
    // older than the window are written once and never read. RUNNER_KV_RING=1
    // gives those layers only the rows they can reach and indexes them modulo
    // that count. Size: the batch writes up to pos + n_batch - 1 while its
    // first token still reads back to pos - swa_window + 1, so the live span is
    // swa_window + n_batch - 1; one spare row keeps the arithmetic obvious.
    //
    // Not free, which is why auto (the default) turns it on only when the
    // flat cache does not fit: rewind and the prefix cache resume from what
    // the ring still holds (docs/kv-ring.md), so a shared-prefix hit is lost
    // when the cached prompt runs past the shared part by more than n_batch + 1
    // tokens, and Metal's decode microbatch runs ring members one at a time.
    //
    // The device kernels must know the modulo too, or a ring layer on the GPU
    // reads a row holding a different token: on an RTX 3070 partial split
    // (2026-08-30) that produced nan for every scored position while the same
    // build on the CPU path was bit-identical to flat. CUDA's kernels take the
    // ring through attn_args and kv_slot(); Metal's do not, so a Metal build
    // refuses rather than returning wrong numbers.
    m->kv_ring = 0;
    m->kv_ring_lo = 0;
    m->kv_ring_why[0] = 0;
    if (m->swa_window > 0 && m->l_is_swa) {
        int rows = model_kv_ring_rows(m->swa_window, m->n_batch, n_ctx);
        const char *src = NULL;
        int mode = model_kv_ring_resolve(p->kv_ring, &src);
        // Metal joined the ring on 2026-09-01: its store and attention
        // kernels resolve rows through the same modulo the CPU and CUDA
        // paths use (kv_row_off / model_kv_row_at / kv_slot), so the
        // former refusal here is gone. The microbatch decode declines
        // ring members and falls back to sequential, which is ring-aware.
        if (rows < n_ctx) {
            if (kv_ring_wanted(m, p, rows, n_ctx)) m->kv_ring = rows;
        } else if (mode == KV_RING_ON) {
            snprintf(m->kv_ring_why, sizeof m->kv_ring_why,
                     "off (%s forced, but ring needs window %d + batch %d < ctx %d; keeping flat cache)",
                     src, m->swa_window, m->n_batch, n_ctx);
            kv_ring_unformed_note_once(m, n_ctx, src);
        }
    }
    // per-layer element offsets into the (possibly heterogeneous) KV cache
    m->kv_off = malloc(sizeof(size_t) * (m->n_layer + 2));
    if (!m->kv_off) return false;
    m->kv_off[0] = 0;
    for (int l = 0; l < m->n_layer; l++)
        // A shared-KV layer reserves nothing: model_kv_byte_off resolves it to
        // its owner's rows. Its own kv_off entry is never read as a start.
        m->kv_off[l + 1] = m->kv_off[l] +
            (model_kv_owner(m, l) == l
                 ? (size_t)model_kv_rows(m, l) * model_kv_dim(m, l) : 0);
    // The NextN/MTP head owns one more attention-shaped region right after
    // the backbone's. kv_off[n_layer] stays the backbone boundary every
    // backend sizes its upload by; only the host cache grows.
    m->kv_off[m->n_layer + 1] = m->kv_off[m->n_layer] +
        (m->mtp_ready ? (size_t)model_kv_rows(m, m->n_layer) *
                            model_kv_dim(m, m->n_layer) : 0);
    return true;
}

// hb/hb2's floats for B token columns (runtime_buffers says why)
static size_t model_ff_scratch(const model_t *m, int B) {
    size_t ff_scratch = (size_t)B * m->n_ff;
    if (m->moe_gemma && 2 * (size_t)m->n_ff_exp > ff_scratch)
        ff_scratch = 2 * (size_t)m->n_ff_exp;
    return ff_scratch;
}

// R8.24.1 A4: under --train-gpu the forward's batch scratch, which every
// device product of the forward reads from or writes into, is registered
// with the training context for the run (its sizes are runtime_buffers'
// for n_batch columns), so those copies run at pinned speed. A buffer the
// driver will not register stays pageable; no value depends on it.
void model_train_pin_scratch(model_t *m) {
    int q_dim = 0, kv_dim = 0;
    for (int l = 0; l < m->n_layer; l++) {
        if (model_q_dim(m, l) > q_dim)   q_dim  = model_q_dim(m, l);
        if (model_kv_dim(m, l) > kv_dim) kv_dim = model_kv_dim(m, l);
    }
    size_t B = (size_t)m->n_batch;
    struct { void *p; size_t n; } r[7] = {
        { m->xb, sizeof(float) * B * (size_t)m->xdim },
        { m->xb2, sizeof(float) * B * (size_t)m->xdim },
        { m->q, sizeof(float) * B * (size_t)q_dim },
        { m->k_tmp, sizeof(float) * B * (size_t)kv_dim },
        { m->v_tmp, sizeof(float) * B * (size_t)kv_dim },
        { m->hb, sizeof(float) * model_ff_scratch(m, m->n_batch) },
        { m->hb2, sizeof(float) * model_ff_scratch(m, m->n_batch) } };
    size_t pinned = 0;
    int refused = 0;
    for (int i = 0; i < 7; i++) {
        if (gpu_train_pin(m, r[i].p, r[i].n)) pinned += r[i].n;
        else refused++;
    }
    fprintf(stderr, "train-gpu: %.1f MB of the forward's host buffers pinned for the "
            "copies%s\n", pinned / 1e6, refused ? " (the driver refused some; they stay "
            "pageable, which changes only the copies' speed)" : "");
}

// This instance's buffers: the KV caches, the activations, every family's
// scratch and recurrent state, the expert scratch; refused together.
static bool runtime_buffers(model_t *m, int n_ctx, int B, int q_dim, int kv_dim,
                            int xdim, size_t kv_bytes, size_t k_bytes) {
    m->kcache = calloc(1, k_bytes ? k_bytes : 1);
    // the absorbed MLA form's V is its K row (model_kv_v_shared)
    m->vcache = model_kv_v_shared(m) ? m->kcache : calloc(1, kv_bytes);
    m->kv_owner = KV_OWNER_MALLOC;
    m->x      = malloc(sizeof(float) * (size_t)B * m->n_embd);
    if (m->hyper_conn) {
        // the wide residual, the per-token inject logits and the low-rank
        // mixer scratch; the PLE's gathered rows, its temporaries and the
        // dilated conv history ((K-1)*ngram rows per sequence position)
        int hcd = m->hc_count * m->n_embd;
        m->x_hc      = malloc(sizeof(float) * (size_t)B * hcd);
        m->hc_inject = malloc(sizeof(float) * (size_t)B * m->hc_count);
        m->hc_mix_lo = malloc(sizeof(float) * (size_t)B * (hcd + m->hc_low_rank + hcd));
        if (!m->x_hc || !m->hc_inject || !m->hc_mix_lo) return false;
        if (m->ple4_layer >= 0) {
            int ed = m->ple4_n_heads * m->ple4_head_dim;
            int hist = (m->ple4_conv_kernel - 1) * m->ple4_ngram;
            m->ple4_emb  = malloc(sizeof(float) * (size_t)B * ed);
            m->ple4_tmp  = malloc(sizeof(float) * (size_t)B * (3 * hcd + m->n_embd + m->hc_count));
            m->ple4_conv_hist = calloc((size_t)(hist + B) * hcd, sizeof(float));
            m->ple4_fwd_snap  = calloc((size_t)hist * hcd, sizeof(float));
            m->ple4_prev = malloc(sizeof(int32_t) * (size_t)(m->n_ctx + B));
            if (!m->ple4_emb || !m->ple4_tmp || !m->ple4_conv_hist || !m->ple4_fwd_snap || !m->ple4_prev) return false;
            for (int i = 0; i < m->n_ctx + B; i++) m->ple4_prev[i] = -1;
        }
    }
    if (m->qsa && n_ctx >= m->qsa_budget + m->qsa_ratio) {
        // R22.11: the indexer's state, only where a row can see more complete
        // groups than the budget (below that every row attends every position
        // and the selection is the whole causal span)
        int ns = 0;
        // the trunk's layers, then the MTP head's block at n_layer when it is bound (R22.15)
        m->qsa_slot = malloc(sizeof(int) * (size_t)(m->n_layer + 1));
        if (!m->qsa_slot) return false;
        for (int l = 0; l <= m->n_layer; l++) m->qsa_slot[l] = m->layers[l].idx_wq ? ns++ : -1;
        size_t D = (size_t)m->qwen4_index_dim, H = (size_t)m->qwen4_index_heads;
        m->qsa_n_slots = ns;
        m->qsa_groups  = n_ctx / m->qsa_ratio + 1;
        size_t G = (size_t)m->qsa_groups;
        m->qsa_kraw   = malloc(sizeof(float) * (size_t)ns * (size_t)n_ctx * D);
        m->qsa_kgrp   = malloc(sizeof(float) * (size_t)ns * G * D);
        m->qsa_q      = malloc(sizeof(float) * (size_t)B * H * D);
        m->qsa_k      = malloc(sizeof(float) * (size_t)B * D);
        m->qsa_score  = malloc(sizeof(float) * (size_t)B * 2 * G);
        m->qsa_gap    = calloc((size_t)B, sizeof(float));
        m->qsa_keep   = calloc((size_t)B * G, 1);
        m->qsa_masked = calloc((size_t)B, 1);
        if (!ns || !m->qsa_kraw || !m->qsa_kgrp || !m->qsa_q || !m->qsa_k || !m->qsa_score ||
            !m->qsa_gap || !m->qsa_keep || !m->qsa_masked)
            return false;
    }
    m->xb     = malloc(sizeof(float) * (size_t)B * xdim);
    m->xb2    = malloc(sizeof(float) * (size_t)B * xdim);
    m->q      = malloc(sizeof(float) * (size_t)B * q_dim);
    m->k_tmp  = malloc(sizeof(float) * (size_t)B * kv_dim);
    m->v_tmp  = malloc(sizeof(float) * (size_t)B * kv_dim);
    if (m->deepseek2) {
        // per row: kv_a [kv_lora + rope], the normed latent [kv_lora], kv_b's
        // output [heads x (nope + v)] and the q-lora activation (mla_project)
        size_t row = (size_t)(m->mla_kv_lora + m->rope_dim) + (size_t)m->mla_kv_lora +
                     (size_t)m->n_head * (m->mla_qk - m->rope_dim + m->mla_v_dim) +
                     (size_t)m->mla_q_lora + (m->mla_absorb ? (size_t)m->n_head * m->mla_qk : 0);
        m->mla_scratch = malloc(sizeof(float) * row * (size_t)B);
        if (!m->mla_scratch) return false;
    }
    if (m->n_embd_ple > 0) {
        // [token][layer][n_embd_ple] for the batch, plus one scratch of the
        // same width (the pre-pass dequantises a table row into it; the layer
        // loop reuses its first B*n_embd_ple as the gate output)
        size_t per_tok = (size_t)m->n_layer * m->n_embd_ple;
        m->ple     = malloc(sizeof(float) * (size_t)B * per_tok);
        m->ple_tmp = malloc(sizeof(float) * (size_t)B * per_tok);
        if (!m->ple || !m->ple_tmp) return false;
    }
    if (m->attn_out_gate && !m->q_gate) {
        m->q_gate = malloc(sizeof(float) * (size_t)B * q_dim);
        if (!m->q_gate) return false;
    }
    if (m->qwen35) {
        int conv_dim = 2 * m->ssm.state * m->ssm.groups + m->ssm.inner;
        int hv = m->ssm.inner / m->ssm.v_heads;
        // q_gate is shared the same way ssm_qkv is below: full-attention layers
        // write q_dim floats per token (the attention output gate), recurrent
        // ones write ssm.v_heads (the DeltaNet beta). Nothing relates the two.
        int gate_dim = q_dim > m->ssm.v_heads ? q_dim : m->ssm.v_heads;
        m->q_gate = malloc(sizeof(float) * (size_t)B * gate_dim);
        // ssm_qkv is shared by two uses: recurrent layers write conv_dim floats
        // per token, but full-attention layers write the fused Q/gate with stride
        // 2*q_dim (model.c qwen35 attention path). Nothing relates conv_dim to
        // 2*q_dim, so size for the larger of the two or the attention write
        // overflows the buffer.
        int qkv_dim = conv_dim > 2 * q_dim ? conv_dim : 2 * q_dim;
        m->ssm_qkv = malloc(sizeof(float) * (size_t)B * qkv_dim);
        m->ssm_z = malloc(sizeof(float) * (size_t)B * m->ssm.inner);
        m->ssm_aux = malloc(sizeof(float) * (size_t)B *
                            (conv_dim + m->ssm.v_heads));
        // one slot per DeltaNet layer (model_rec_count, R3.47)
        size_t nrec = model_rec_count(m);
        m->ssm_conv_state = calloc(nrec * (m->ssm.conv_kernel - 1) * conv_dim,
                                   sizeof(float));
        m->ssm_state_mem = calloc(nrec * m->ssm.v_heads * hv * hv, sizeof(float));
        m->ssm_conv_floats = nrec * (m->ssm.conv_kernel - 1) * conv_dim;
        m->ssm_state_floats = nrec * m->ssm.v_heads * hv * hv;
        // recurrent-state snapshot (tracer 4): same shape as the live buffers
        m->ssm_conv_snap = calloc(nrec * (m->ssm.conv_kernel - 1) * conv_dim,
                                  sizeof(float));
        m->ssm_state_snap = calloc(nrec * m->ssm.v_heads * hv * hv, sizeof(float));
        m->ssm_snap_pos = -1;
        m->ssm_mark_pos = -1;
        // one dequantized conv-kernel row, reused every conv step (the forward
        // pass is single-threaded here, so one buffer suffices) — preallocated
        // so the hot path never mallocs and an OOM fails the load, not a token
        m->ssm_cw = malloc(sizeof(float) * m->ssm.conv_kernel);
    }
    if (m->granite_hybrid || m->nemotron_h) {
        // Mamba-2 recurrent scratch. Per token: the in_proj output zxBCdt
        // (ssm_qkv, d_in_proj wide), the post-conv xBC (ssm_aux, conv_dim),
        // and the gated+normed inner y (ssm_z, inner). Per layer, held across
        // the whole sequence (no cache seam yet): the conv ring and the SSD
        // state. ssm_cw holds one dequantized conv-kernel row.
        int nh = m->ssm.v_heads, ds = m->ssm.state, ng = m->ssm.groups;
        int inner = m->ssm.inner, hd = inner / nh;
        int conv_dim  = inner + 2 * ng * ds;
        int d_in_proj = 2 * inner + 2 * ng * ds + nh;
        m->ssm_qkv = malloc(sizeof(float) * (size_t)B * d_in_proj);
        m->ssm_aux = malloc(sizeof(float) * (size_t)B * conv_dim);
        m->ssm_z   = malloc(sizeof(float) * (size_t)B * inner);
        // one slot per Mamba-2 layer (model_rec_count, R3.47)
        size_t nrec = model_rec_count(m);
        m->ssm_conv_state = calloc(nrec * (m->ssm.conv_kernel - 1) * conv_dim,
                                   sizeof(float));
        m->ssm_state_mem = calloc(nrec * nh * hd * ds, sizeof(float));
        m->ssm_conv_floats = nrec * (m->ssm.conv_kernel - 1) * conv_dim;
        m->ssm_state_floats = nrec * nh * hd * ds;
        // recurrent-state snapshot (tracer 4): same shape as the live buffers
        m->ssm_conv_snap = calloc(nrec * (m->ssm.conv_kernel - 1) * conv_dim,
                                  sizeof(float));
        m->ssm_state_snap = calloc(nrec * nh * hd * ds, sizeof(float));
        m->ssm_snap_pos = -1;
        m->ssm_mark_pos = -1;
        m->ssm_cw = malloc(sizeof(float) * m->ssm.conv_kernel);
        if (!m->ssm_qkv || !m->ssm_aux || !m->ssm_z ||
            !m->ssm_conv_state || !m->ssm_state_mem || !m->ssm_cw ||
            !m->ssm_conv_snap || !m->ssm_state_snap)
            return false;
    }
    if (m->lfm2) {
        // Short-convolution scratch: per token the in_proj output B|C|x
        // (ssm_qkv, 3*n_embd) and the gated conv output (ssm_z, n_embd).
        // Per layer, the conv ring (conv_kernel - 1 rows of n_embd); the SSD
        // state is the one-float stand-in recurrent_state_bytes names.
        int E = m->n_embd, histn = m->ssm.conv_kernel - 1;
        m->ssm_qkv = malloc(sizeof(float) * (size_t)B * 3 * E);
        m->ssm_z   = malloc(sizeof(float) * (size_t)B * E);
        // one ring per short-convolution layer (model_rec_count, R3.47)
        m->ssm_conv_state = calloc(model_rec_count(m) * histn * E, sizeof(float));
        m->ssm_conv_floats = model_rec_count(m) * histn * E;
        m->ssm_conv_snap  = calloc(model_rec_count(m) * histn * E, sizeof(float));
        m->ssm_state_mem  = calloc(1, sizeof(float));
        m->ssm_state_snap = calloc(1, sizeof(float));
        m->ssm_snap_pos = -1;
        m->ssm_mark_pos = -1;
        if (!m->ssm_qkv || !m->ssm_z || !m->ssm_conv_state ||
            !m->ssm_conv_snap || !m->ssm_state_mem || !m->ssm_state_snap)
            return false;
    }
    // hb/hb2 hold the dense FFN's n_ff-wide output for B token columns; gemma-4
    // MoE also reuses hb to hold one token's fused gate_up of width 2*n_ff_exp,
    // so the buffer must cover both — otherwise --batch 1 with 2*n_ff_exp > n_ff
    // overflows the heap.
    size_t ff_scratch = model_ff_scratch(m, B);
    m->hb     = malloc(sizeof(float) * ff_scratch);
    m->hb2    = malloc(sizeof(float) * ff_scratch);
    m->att    = malloc(sizeof(float) * (size_t)m->n_head * n_ctx);
    m->logits = malloc(sizeof(float) * m->n_vocab);
    m->spec_batch = 16; // all_logits rows, allocated lazily on first use
    // RUNNER_SPEC_BATCH (1-64): the rows a chunked --score forward carries
    // (a verify round stays inside the engine's 16-row draft window), for
    // scoring at a device's real prefill widths (a 16-row chunk
    // gives a 128-expert MoE about one column an expert, so expert paths
    // that take the batched GEMM from two or more columns never ran in a
    // fidelity run). A wider chunk changes which MoE paths a tile admits, as
    // the prompt window does; within a path a row's arithmetic does not
    // depend on the chunk. 64 is CUDA's keep limit (MVB).
    {
        const char *e = getenv("RUNNER_SPEC_BATCH");
        int v = e && *e ? atoi(e) : 0;
        if (v >= 1 && v <= 64) m->spec_batch = v;
    }
    if (m->n_expert > 0) {
        // per-token MoE scratch (decode routes each token independently)
        m->moe_logits = malloc(sizeof(float) * (size_t)m->n_expert);
        m->moe_sel_scores = malloc(sizeof(float) * (size_t)m->n_expert);
        if (m->n_ff_shexp > 0) {
            size_t nb = (size_t)m->n_batch;
            m->shexp_in = malloc(sizeof(float) * nb * (size_t)m->n_embd);
            m->shexp_o  = malloc(sizeof(float) * nb * (size_t)m->n_embd);
            m->shexp_g  = malloc(sizeof(float) * nb * (size_t)m->n_ff_shexp);
            m->shexp_u  = malloc(sizeof(float) * nb * (size_t)m->n_ff_shexp);
            if (!m->shexp_in || !m->shexp_o || !m->shexp_g || !m->shexp_u)
                return false;
        }
        m->moe_group_score = malloc(sizeof(float) * (size_t)m->n_expert_groups);
        if (!m->moe_sel_scores || !m->moe_group_score) return false;
        // one slice per used expert: the decode path runs every selected
        // expert's gate+up in one pool dispatch and every down in a second
        int used_cap = m->n_expert_used > 0 ? m->n_expert_used : 1;
        m->moe_gate   = malloc(sizeof(float) * (size_t)used_cap * m->n_ff_exp);
        m->moe_up     = malloc(sizeof(float) * (size_t)used_cap * m->n_ff_exp);
        m->moe_dexp   = malloc(sizeof(float) * (size_t)used_cap * m->n_embd);
        m->moe_out    = malloc(sizeof(float) * (size_t)m->n_embd);
        if (m->moe_gemma) {
            m->gemma_scr = malloc(sizeof(float) * 4 * (size_t)m->n_embd);
            if (!m->gemma_scr) return false;
        }
        // grouped-by-expert prefill scratch (a whole batch at once)
        size_t nb = (size_t)m->n_batch, ne = (size_t)m->n_embd;
        size_t nf = (size_t)m->n_ff_exp, nu = (size_t)m->n_expert_used;
        m->moe_out_b  = malloc(sizeof(float) * nb * ne);
        if (m->moe_latent > 0) {
            m->moe_lat = malloc(sizeof(float) * nb * (size_t)m->moe_latent);
            if (!m->moe_lat) return false;
        }
        m->moe_gath   = malloc(sizeof(float) * nb * ne);
        m->moe_gate_b = malloc(sizeof(float) * nb * nf);
        m->moe_up_b   = malloc(sizeof(float) * nb * nf);
        m->moe_dexp_b = malloc(sizeof(float) * nb * ne);
        m->moe_dall   = malloc(sizeof(float) * nb * nu * ne);
        m->moe_sel    = malloc(sizeof(int)   * nb * nu);
        m->moe_selw   = malloc(sizeof(float) * nb * nu);
        m->moe_trace_norms = malloc(sizeof(float) * nb * nu);
        m->moe_gidx   = malloc(sizeof(int)   * nb);
        m->moe_gw     = malloc(sizeof(float) * nb);
    }
    if (!m->kv_off || !m->kcache || !m->vcache || !m->x || !m->xb ||
        !m->xb2 || !m->q || !m->k_tmp || !m->v_tmp || !m->hb ||
        !m->hb2 || !m->att || !m->logits ||
        (m->n_expert > 0 && (!m->moe_logits || !m->moe_gate || !m->moe_up ||
                             !m->moe_dexp || !m->moe_out || !m->moe_out_b ||
                             !m->moe_gath || !m->moe_gate_b || !m->moe_up_b ||
                             !m->moe_dexp_b || !m->moe_dall || !m->moe_sel || !m->moe_selw ||
                             !m->moe_trace_norms || !m->moe_gidx || !m->moe_gw)) ||
        (m->qwen35 && (!m->q_gate || !m->ssm_qkv || !m->ssm_z ||
                       !m->ssm_aux || !m->ssm_conv_state ||
                       !m->ssm_state_mem || !m->ssm_cw ||
                       !m->ssm_conv_snap || !m->ssm_state_snap))) {
        fprintf(stderr, "error: cannot allocate buffers (ctx %d needs %.1f MB KV cache)\n",
                n_ctx, 2.0 * kv_bytes / 1e6);
        return false; // model_load unwinds the partial allocation before returning
    }
    return true;
}

// The worker pool, sized for the backend this model decodes on, and the
// rope tables for this instance's context.
static bool runtime_threads_rope(model_t *m, gguf_file *g, const char *arch,
                                 const model_params *p) {
    int pool_threads = p->n_threads > 0 ? p->n_threads : 1;
    if (m->qwen35 && p->cpu_fallback_threads > pool_threads) {
        // This architecture decodes on the CPU alone (no recurrent GPU
        // kernels, below); the defaulted thread count is sized for a
        // GPU-fed workload and starves it — measured on a 128-cpu host,
        // 8 threads gave 1.7 tok/s where 64 gave 5.1.
        pool_threads = p->cpu_fallback_threads;
    }
    // Sparse-MoE decode is bandwidth-bound, not compute-bound: measured on a
    // 128-cpu host (Lightning-30B-A3B Q4_0, 48-token greedy, two reps per
    // point), decode peaks at 24-32 threads (30-31 tok/s) and FALLS ~8% by
    // the 64-thread default cap (28.3); its 601-token prefill saturates by
    // t=32 too (147 tok/s; 64/96 within noise). The dense control
    // (Hermes-4-14B Q4_K_M) peaks at 48 and keeps the old cap. Applies only
    // to a DEFAULTED count (cpu_fallback_threads is 0 under a pinned -t or
    // --reserve-cpu); boxes at or below 32 cores are unaffected.
    if (p->cpu_fallback_threads > 0 && m->n_expert > 0 &&
        m->n_expert_used < m->n_expert && pool_threads > 32)
        pool_threads = 32;
    m->tp = tpool_create(pool_threads);
    if (!m->tp) {
        fprintf(stderr, "error: cannot create thread pool\n");
        return false;
    }
    if (!rope_setup(m, g, arch, p->rope_base, p->rope_scale,
                    p->yarn_factor)) return false;
    return true;
}

// A GPU backend for this instance, where it serves the model correctly: the
// VRAM claim, the device upload with --cpu-moe auto's retries, and the note
// when the KV cache is what pushed layers off the device.
static bool runtime_gpu_admit(model_t *m, const model_params *p, size_t kv_claim) {
    // Two kinds of model a GPU backend here would serve wrongly, so they
    // never reach one. A removed sublayer is omitted by the CPU forward
    // and the Metal walk, but the CUDA decode loops still drive every
    // block's attention and FFN and would read a NULL weight. And every
    // device norm kernel is an RMSNorm: a LayerNorm family offloaded onto
    // one would centre nothing and drop its bias, the defect this arch
    // carried on the CPU until 2026-09-07.
    //
    // Both used to end the run with an error, which made the DEFAULT
    // command fail (--gpu auto is the default, and it is the only GPU
    // setting there is): `runner -m stablelm.gguf` on any Mac or GPU box
    // printed "rerun with --gpu off" and stopped. `auto` means "on the GPU
    // where the GPU serves this model correctly", so they run on the CPU
    // with a line saying why, as every backend gap reported by gpu_init
    // already does.
    // head_why is the size of the route record's field it is copied into
    // below: the reason is about 120 bytes, and a larger buffer here is a
    // truncation GCC refuses to compile (-Werror=format-truncation)
    // R22.11 PR 3a: for the files whose route asked the backend (model_device_admits), its admission again
    // first, aloud (the function gpu_init calls, which prints only a refusal): a model it declines runs on the
    // CPU with its one reason printed, and no driver is loaded for it
    if ((m->qsa || m->qwen4_text_export) && !gpu_takes(m, true)) return true;
    char gname[128], head_why[sizeof m->route_fallback];
    const char *cpu_why = NULL;
    if (gpu_available(gname, sizeof(gname)))
        cpu_why = model_gpu_decline_why(m, head_why, sizeof head_why);
    if (cpu_why) {
        fprintf(stderr, "gpu: %s — using CPU\n", cpu_why);
        snprintf(m->route_fallback, sizeof m->route_fallback, "%s", cpu_why);
        return true;
    }
    // R4.40: a backend whose rope table is shared by every sequence on the
    // device keeps one LongRoPE set, decided before the table is uploaded
    if (m->rope_long_from > 0 && gpu_available(gname, sizeof(gname)) && !gpu_rope_sets_ok())
        model_rope_one_set(m, "this backend");
    // Register the intended VRAM footprint before allocating any of it, so
    // a concurrent runner sees this claim rather than discovering it as a
    // mysteriously shrunken free figure. CPU-only runs never get here, so
    // they are never accounted and never refused.
    if (!model_vram_claim(m, p, kv_claim)) return false;
    size_t vfree_before = 0, vtotal_before = 0;
    gpu_mem_info(&vfree_before, &vtotal_before);
    gpu_init(m);                        // sets m->gpu on success
    // --cpu-moe auto spends the budget on expert banks by an estimate; when
    // the device then runs out of memory during init, hold back one more
    // bank and try again before giving the model to the CPU
    while (!m->gpu && m->cpu_moe && m->cpu_moe_layers == CPU_MOE_AUTO &&
           m->moe_auto_trim < m->moe_auto_placed && m->moe_auto_trim < 4) {
        m->moe_auto_trim++;
        fprintf(stderr, "gpu: device init failed with %d expert layers on the GPU; "
                        "retrying with %d (--cpu-moe auto)\n",
                m->moe_auto_placed - m->moe_auto_trim + 1,
                m->moe_auto_placed - m->moe_auto_trim);
        gpu_init(m);
    }
    model_vram_commit(m, vfree_before);
    // A context that FITS but evicts weights is the silent case. Refusing
    // one that cannot fit is loud and correct — `-c 1000000` says it needs
    // 131072 MB of KV cache and exits non-zero. But a context that merely
    // costs layers is accepted without comment, and the bill arrives as
    // throughput: `-c 32768` on an 8B model takes decode from 66.5 to
    // 8.6 tok/s on an 8 GB card, because a 4.3 GB cache pushed layers onto
    // the host. The split line already reports the placement; nothing
    // connected it to the context that caused it.
    //
    // Only when the KV is actually a big share of what is on the device —
    // a partial split for any other reason (a model simply larger than the
    // card) is not a trade the user can take back by lowering -c.
    if (m->gpu) {
        size_t kv_dev = model_kv_boundary_bytes_sum(m, m->gpu_layers);
        uint64_t wb = model_cuda_weight_estimate(m, p);
        if (model_kv_trade_note(m->gpu_layers, m->n_layer, kv_dev, wb)) {
            fprintf(stderr,
                    "note: the KV cache for ctx %d is %.2f GB on the device"
                    " and %d of %d layers ran out of room because of it —"
                    " a smaller -c%s moves layers back\n",
                    m->n_ctx, kv_dev / 1e9, m->n_layer - m->gpu_layers,
                    m->n_layer, (m->kv_fp4 || m->kv_split) ? "" : m->kv_q8
                        ? " or --kv k8v4 (about a quarter less)"
                        : " or --kv q8 (about half)");
        }
    }
    return true;
}

// --verbose: the loaded geometry, the cache and the backend.
static size_t recurrent_conv_bytes(const model_t *m);
static size_t recurrent_state_bytes(const model_t *m);

static bool rec_fold(const model_t *m);   // the SSM fold (below, by model_has_recurrent)
static void runtime_report(const model_t *m, size_t kv_bytes, size_t k_bytes) {
    fprintf(stderr, "%-24s %s\n", "architecture", m->arch);
    fprintf(stderr, "%-24s %d\n", "layers", m->n_layer);
    fprintf(stderr, "%-24s %d\n", "embedding dim", m->n_embd);
    fprintf(stderr, "%-24s %d (%d kv)\n", "heads", m->n_head, m->n_head_kv);
    fprintf(stderr, "%-24s %d\n", "head dim", m->head_dim);
    fprintf(stderr, "%-24s %d\n", "ffn dim", m->n_ff);
    if (m->n_removed > 0) {
        // which blocks run without which sublayer (attn:N / mlp:N, the
        // --remove-sublayer spelling), so the banner says what the file is
        fprintf(stderr, "%-24s ", "sublayers removed");
        int shown = 0;
        for (int l = 0; l < m->n_layer; l++) {
            if (m->l_no_attn && m->l_no_attn[l])
                fprintf(stderr, "%sattn:%d", shown++ ? ", " : "", l);
            if (m->l_no_ffn && m->l_no_ffn[l])
                fprintf(stderr, "%smlp:%d", shown++ ? ", " : "", l);
        }
        fprintf(stderr, " (the removed attention reserves no KV rows)\n");
    }
    fprintf(stderr, "%-24s %d\n", "vocab", m->n_vocab);
    fprintf(stderr, "%-24s %d (train %d)\n", "context", m->n_ctx, m->n_ctx_train);
    fprintf(stderr, "%-24s %.1f MB (%s)\n", "kv cache", (kv_bytes + k_bytes) / 1e6,
            m->kv_f32 ? "f32" : m->kv_fp4 ? "fp4" : m->kv_split ? "q8_0 K, fp4 V"
            : m->kv_q8 ? "q8_0" : "fp16");
    // R3.47: a hybrid's per-sequence recurrent state, one slot per layer that holds it
    if (rec_fold(m))
        fprintf(stderr, "%-24s %.1f MB (%zu of %d layers)\n", "recurrent state",
                (recurrent_conv_bytes(m) + recurrent_state_bytes(m)) / 1e6,
                model_rec_count(m), m->n_layer);
    if (model_kv_v_shared(m))
        fprintf(stderr, "%-24s one table: V reads the K row (absorbed MLA)\n", "kv layout");
    int n_swa = model_kv_swa_layers(m);
    size_t reach = model_kv_reachable_bytes(m);
    // reach and the allocation both count K and V (per-side row bytes
    // differ under --kv k8v4, so neither is "one side times two")
    if (n_swa > 0 && reach < kv_bytes + k_bytes)
        fprintf(stderr, "%-24s %.1f MB (%d of %d layers slide a %d-token "
                "window; the rest is written and never read back)\n",
                "kv reachable", reach / 1e6, n_swa, m->n_layer,
                m->swa_window);
    if (model_kv_ring_active(m))
        fprintf(stderr, "%-24s %d rows on %d sliding layers, %s\n",
                "kv ring", m->kv_ring, n_swa, m->kv_ring_why);
    else if (m->kv_ring_why[0])
        fprintf(stderr, "%-24s %s\n", "kv ring", m->kv_ring_why);
    fprintf(stderr, "%-24s %d\n", "batch", m->n_batch);
    // block 0's first matrix: a recurrent block's fused qkv, an attention
    // block's wq, or a Mamba-2 block's in_proj, which has neither (a
    // Mamba-2-first layout read a null tensor here: Nemotron 3 Nano, R4.27.4.1)
    const layer_t *l0 = &m->layers[0];
    gguf_tensor *w0 = l0->recurrent && l0->wqkv ? l0->wqkv : l0->wq ? l0->wq : l0->ssm_in;
    fprintf(stderr, "%-24s %s\n", "weight type", w0 ? ggml_type_name(w0->type) : "(none in block 0)");
    fprintf(stderr, "%-24s %.1f\n", "rope base", m->rope_base);
}

static bool model_alloc_runtime(model_t *m, const model_params *p) {
    // The gguf handle and the architecture name come off the model rather than
    // out of the bind function's locals, because on a shared-weights hit the
    // bind function never ran for this instance.
    gguf_file *g = &m->gf;
    const char *arch = m->arch;
    // runtime buffers
    if (!runtime_placement(m, p)) return false;
    if (!runtime_context(m, p)) return false;
    int n_ctx = m->n_ctx;

    {
        m->attn_split = 0;   // attn_split_wanted decides per call
        const char *e = getenv("RUNNER_ATTN_BATCH");
        m->attn_batch = e && (!strcmp(e, "0") || !strcmp(e, "off")) ? -1 : 0;
    }
    if (!runtime_kv_layout(m, p, n_ctx)) return false;
    int q_dim = 0, kv_dim = 0;
    for (int l = 0; l < m->n_layer; l++) {
        if (model_q_dim(m, l) > q_dim)   q_dim  = model_q_dim(m, l);
        if (model_kv_dim(m, l) > kv_dim) kv_dim = model_kv_dim(m, l);
    }
    int xdim   = q_dim > m->n_embd ? q_dim : m->n_embd;
    m->xdim    = xdim;   // cached so the forward paths reuse it (RNC-3)
    int B      = m->n_batch;
    // both tables span the head's region too; kv_bytes is 0 when V is the K
    // table (the absorbed MLA form)
    size_t kv_bytes = model_kv_v_shared(m) ? 0 : model_v_boundary_bytes(m, m->n_layer + 1);
    size_t k_bytes  = model_k_boundary_bytes(m, m->n_layer + 1);
    if (!runtime_buffers(m, n_ctx, B, q_dim, kv_dim, xdim, kv_bytes, k_bytes))
        return false;

    if (!runtime_threads_rope(m, g, arch, p)) return false;

    // the claim was one side times two until R3.31; it stays that for every
    // layout but the shared one, whose single table is the whole cache
    size_t kv_claim = model_kv_v_shared(m) ? k_bytes : kv_bytes * 2;
    if (p->gpu_mode == GPU_AUTO && !runtime_gpu_admit(m, p, kv_claim)) return false;
    // R22.11 PR 3a: a context held for the device route whose device then did not start (its start failed after
    // the backend admitted the model) runs on the CPU: it is decided again as a --gpu off load decides it, so the
    // CPU run has the CPU's cap and not the device's hold. The runtime is released and made again; the VRAM claim
    // of the start that failed goes with it.
    if (m->qsa_device_held && !m->gpu) {
        fprintf(stderr, "gpu: the device did not start; the context is decided again for the CPU route\n");
        vram_release(m->vram);
        m->vram = NULL;
        runtime_free(m);
        model_params cpu = *p;
        cpu.gpu_mode = GPU_OFF;
        return model_alloc_runtime(m, &cpu);
    }

    if (p->verbose) runtime_report(m, kv_bytes, k_bytes);
    return true;
}

// The per-instance half's release, model_alloc_runtime()'s pair: the buffers
// its stages allocated and the ones the forward paths add lazily on first use
// (all_logits, the MTP queue, the recurrent and PLE keep rows, the MoE probe).
static void runtime_free(model_t *m) {
    // ---- the per-instance half. Everything below belongs to this sequence
    // alone and is freed unconditionally; the shared weights are released by
    // model_free after this, refcounted. The rope tables are per-instance and not shared: YaRN
    // auto-extension keys off the requested context and phi3 picks its
    // LongRoPE factor set the same way, so two slots of one file with
    // different -c legitimately want different tables.
    free_owned(m, MODEL_RUNTIME_OWNED, sizeof MODEL_RUNTIME_OWNED / sizeof *MODEL_RUNTIME_OWNED);
    if (m->kv_owner == KV_OWNER_MALLOC) {
        if (m->vcache != m->kcache) free(m->vcache);
        free(m->kcache);
    }
    m->kcache = NULL;
    m->vcache = NULL;
    m->kv_owner = KV_OWNER_MALLOC;
    if (!m->ssm_state_backend) { free(m->ssm_conv_state); free(m->ssm_state_mem); }
    m->ssm_state_backend = false;
    m->seq_n = 0;   // the fed-token record went with the table above (seq)
    tpool_destroy(m->tp);
}

void model_free(model_t *m) {
    if (m) { free(m->micro_steps); m->micro_steps = NULL; }   // R3.72
    gpu_free(m); // nulls kcache/vcache if the GPU owned them
    gpu_train_free(m);
    model_full_free(m);
    model_lora_free(m);
    if (m && m->ink2) model_inkling2_free(m);
    free(m->moe_host);
    m->moe_host = NULL;
    free(m->moe_hot_slot);
    free(m->moe_hot_n);
    m->moe_hot_slot = m->moe_hot_n = NULL;
    // Deregister on the clean path. The unclean paths (SIGKILL, crash) are
    // covered by dead-pid reaping in the next runner's claim, which is how the
    // orphans that motivated the registry would have been cleared.
    vram_release(m->vram);
    m->vram = NULL;
    runtime_free(m);
    // ---- the shared half. A published load hands its reference back and the
    // last holder frees the buffers; an unpublished one (stat failed, or the
    // load failed inside the bind phase) owns them outright and frees them
    // here. Nothing else may free them: every other model_t sharing this
    // record still holds aliasing pointers.
    if (m->W) mw_release(m->W);
    else      model_free_weights(m);
    memset(m, 0, sizeof(*m));
}

// ---------------------------------------------------------------- math ops

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / n + eps);
    if (w) for (int i = 0; i < n; i++) o[i] = x[i] * r * w[i];
    else   for (int i = 0; i < n; i++) o[i] = x[i] * r;      // weightless (gemma4 V)
}

// Standard LayerNorm: centre on the mean, divide by the standard deviation,
// scale, add a bias. Not the same operation as rmsnorm() above, which does
// neither the centring nor the bias.
//
// This exists because `stablelm` was admitted as if it were an RMSNorm family
// and it is not. StableLM 2's GGUF carries blk.N.attn_norm.bias,
// blk.N.ffn_norm.bias and output_norm.bias, and declares its epsilon under
// `attention.layer_norm_epsilon` rather than `attention.layer_norm_rms_epsilon`.
// The runner read none of that: it applied rmsnorm with a default epsilon and
// dropped the biases on the floor. Measured 2026-09-07 against
// stabilityai/stablelm-2-1_6b-chat in float32, that read mean KL 0.6099 with
// top-1 55% where llama.cpp on the same file read 0.0007 and 100%.
//
// The variance is the biased (population) one, /n not /(n-1), which is what
// torch.nn.LayerNorm computes. Accumulated in double: n_embd is a few thousand
// terms and the result is compared with a reference implementation at four
// decimal places.
static void layernorm(float *o, const float *x, const float *w,
                      const float *b, int n, float eps) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += x[i];
    float mean = (float)(sum / n);
    double var = 0;
    for (int i = 0; i < n; i++) { double d = x[i] - mean; var += d * d; }
    float r = 1.0f / sqrtf((float)(var / n) + eps);
    for (int i = 0; i < n; i++) {
        float v = (x[i] - mean) * r;
        if (w) v *= w[i];
        if (b) v += b[i];
        o[i] = v;
    }
}

// The norm this model's architecture actually uses. Every dense-path norm
// site goes through here so a family cannot silently get the wrong one.
static inline void xnorm(const model_t *m, float *o, const float *x,
                         const float *w, const float *b, int n, float eps) {
    if (m->norm_layernorm) { layernorm(o, x, w, b, n, eps); return; }
    if (m->norm_groups > 1 && n == m->n_embd) {
        // k2-horizon: each of the equal slices gets its own RMS, then the
        // full-width weight (a NULL w is the weightless form, as rmsnorm's)
        int gs = n / m->norm_groups;
        for (int k = 0; k < m->norm_groups; k++) {
            const float *xs = x + (size_t)k * gs;
            float *os = o + (size_t)k * gs;
            rmsnorm(os, xs, w ? w + (size_t)k * gs : NULL, gs, eps);
        }
        return;
    }
    rmsnorm(o, x, w, n, eps);
}

// softmax_sink and softmax: src/softmax.h (R6.86)

typedef struct {
    const gguf_tensor *w;
    const float *x, *bias;
    float *y;
    int n_in, n_batch, x_stride, y_stride;
    size_t rsz;
    const void *xq;   // int8-quantized activations, or NULL for the f32 route
    size_t xq_stride; // bytes between quantized columns (small batches)
    const float *xs;  // per-32 sums of x for vec_dot_xs (one column), or NULL
    bool exact;       // a verify round's columns: the per-column route up to
                      // VEC_DOT_MULTI_MAX wide (matvec_b, t_mv_exact)
    const void *xk;   // one column in 256-element int8 blocks (RUNNER_CPU_I8K)
    bool prefill;     // a CPU-only prompt's prefill (R3.60): the batch route at every width
} mv_job;

// Batches narrower than this take the per-column native dot (see mv_rows);
// wider ones the dequantized f32 tile, whose row reuse only pays off there.
// A CPU-only prompt's prefill takes the tile at every width instead (R3.60):
// its short chunk tails and its experts given a few of a chunk's rows would
// otherwise take the native dot, so the prompt's bits moved with -b. Measured
// on gpt-oss-120b at 26 threads, the route read 1.146x the native dot's
// prompt speed at -b 64 and 1.084x at -b 512 (with R3.73's SIMD MXFP4 decode).
enum { MV_SMALL_BATCH = 8 };

static void mv_rows(void *ctx, int i0, int i1) {
    mv_job *j = ctx;
    const uint8_t *base = j->w->data;
    int type = j->w->type, n_in = j->n_in;
    // A per-tensor scale companion (NVFP4's second level) is applied here, at
    // the one seam every CPU projection passes through: a dot is linear in
    // the weights, so dot(w * s, x) = s * dot(w, x), before the bias.
    const float sc = j->w->scale;

    if (!j->prefill &&
        (j->n_batch < MV_SMALL_BATCH || (j->exact && j->n_batch <= VEC_DOT_MULTI_MAX))) {
        // Solo step and small batches (the speculative verify, a few server
        // slots decoding together): every column takes the SAME native dot
        // the solo step takes, rows outer so a weight row is streamed from
        // memory once and re-read from cache per column. Two things follow:
        // a verify row's logits are bit-identical to the solo forward of
        // that token (the walk's target-exact contract holds by construction
        // on the CPU path, not by luck at near-ties), and a 2-row batch
        // costs one weight pass plus a dot, not the dequantize-to-f32 route
        // below, which at these widths cost about two solo forwards.
        // The f32 route takes all columns in one call: vec_dot_multi decodes
        // each weight block once and keeps every column's arithmetic the
        // single-column dot's, so y is byte-equal to the loop it replaces
        // while a codebook quant pays its decode once per tile, not per row.
        if (j->n_batch == 1) {
            // one column: the single-column kernel itself. The multi-column
            // twins keep their accumulators in runtime-indexed vector arrays,
            // which no compiler holds in registers, and a lone row paid for
            // that: Qwen3.8-27B IQ3_S decode fell from 1.45 to 0.83 tok/s at
            // four threads in 1.1.1 (same compiler both sides; bisected to
            // the vec_dot_multi commit). Two to seven rows stay on the multi
            // route, where it still wins (MTP verify tiles 4.57 vs 4.19 tok/s
            // at four threads against a per-column loop). Byte-equal either way.
            if (j->xk) {
                for (int r = i0; r < i1; r++) {
                    const void *row = base + (size_t)r * j->rsz;
                    j->y[r] = vec_dot_i8k(type, row, j->xk, n_in) * sc +
                              (j->bias ? j->bias[r] : 0.0f);
                }
                return;
            }
            if (j->xs) {
                for (int r = i0; r < i1; r++) {
                    const void *row = base + (size_t)r * j->rsz;
                    j->y[r] = vec_dot_xs(type, row, j->x, j->xs, n_in) * sc +
                              (j->bias ? j->bias[r] : 0.0f);
                }
                return;
            }
            for (int r = i0; r < i1; r++) {
                const void *row = base + (size_t)r * j->rsz;
                j->y[r] = vec_dot(type, row, j->x, n_in) * sc + (j->bias ? j->bias[r] : 0.0f);
            }
            return;
        }
        const float *xs[VEC_DOT_MULTI_MAX];
        float v[VEC_DOT_MULTI_MAX];
        for (int c = 0; c < j->n_batch; c++) xs[c] = j->x + (size_t)c * j->x_stride;
        for (int r = i0; r < i1; r++) {
            const void *row = base + (size_t)r * j->rsz;
            float b0 = j->bias ? j->bias[r] : 0.0f;
            vec_dot_multi(type, row, xs, j->n_batch, n_in, v);
            for (int c = 0; c < j->n_batch; c++)
                j->y[(size_t)c * j->y_stride + r] = v[c] * sc + b0;
        }
        return;
    }
    if (j->xq) {
        // int8 prefill (RUNNER_CPU_I8_PREFILL, R3.1.5 B): I8T_GROUPS groups of
        // I8_TILE_ROWS rows are repacked once (quants.c), then every chunk of
        // I8T_COLS activation columns runs against them while both sit in L1
        // (16 packed rows and 32 columns: about 24 + 48 KB at n_in 1,024). A
        // short last group repeats its last row and drops the extra outputs.
        enum { I8T_GROUPS = 4, I8T_COLS = 32 };
        size_t psz = i8_tile_size(n_in);
        uint8_t *packs = malloc(psz * I8T_GROUPS);
        float *tout = malloc(sizeof(float) * I8_TILE_ROWS * I8T_COLS);
        int tail = i1;   // first row the tiles did not write
        if (packs && tout) {
            for (int r0 = i0; r0 < i1; r0 += I8T_GROUPS * I8_TILE_ROWS) {
                int ng = 0;
                for (int g = 0; g < I8T_GROUPS; g++) {
                    int rg = r0 + g * I8_TILE_ROWS;
                    if (rg >= i1) break;
                    const void *rows[I8_TILE_ROWS];
                    for (int k = 0; k < I8_TILE_ROWS; k++)
                        rows[k] = base + (size_t)(rg + k < i1 ? rg + k : i1 - 1) * j->rsz;
                    // mv_takes_i8 admitted the type and length (i8_tile_ok,
                    // the pack's only refusal), so this always packs
                    if (!i8_tile_pack(type, rows, n_in, sc, packs + (size_t)g * psz)) break;
                    ng++;
                }
                for (int c0 = 0; c0 < j->n_batch; c0 += I8T_COLS) {
                    int nc = j->n_batch - c0 < I8T_COLS ? j->n_batch - c0 : I8T_COLS;
                    const uint8_t *xc = (const uint8_t *)j->xq + (size_t)c0 * j->xq_stride;
                    for (int g = 0; g < ng; g++) {
                        int rg = r0 + g * I8_TILE_ROWS;
                        i8_tile_dot(packs + (size_t)g * psz, n_in, xc, j->xq_stride,
                                    nc, tout, I8T_COLS);
                        for (int k = 0; k < I8_TILE_ROWS && rg + k < i1; k++) {
                            float b0 = j->bias ? j->bias[rg + k] : 0.0f;
                            for (int c = 0; c < nc; c++)
                                j->y[(size_t)(c0 + c) * j->y_stride + rg + k] =
                                    tout[k * I8T_COLS + c] + b0;
                        }
                    }
                }
                // unreachable (see above); were a pack refused, the f32
                // route would take every row from its group on
                if (r0 + ng * I8_TILE_ROWS < i1 && ng < I8T_GROUPS) {
                    tail = r0 + ng * I8_TILE_ROWS;
                    break;
                }
            }
            free(packs);
            free(tout);
            if (tail >= i1) return;
            i0 = tail;
        } else {
            free(packs);
            free(tout);
        }
        // no scratch (or a pack refused): the columns' f32 activations are
        // still here, so the f32 route below answers for the rows left
    }
    // batched: dequantize weight rows once, reuse for every token, and run
    // them against a few activation columns per register tile (quants.c's
    // vec_dot_f32_tile: 4 x 3 on AVX2, 8 x 3 and 4 x 4 on NEON) - the
    // arithmetic-intensity fix for a prefill inner loop that was issuing one
    // load per FMA. Bit-identical per output. Rows go in groups of
    // VEC_DOT_F32_TILE_ROWS (quants.h: 16 on AVX2, 8 on NEON), then halving
    // groups down to four for what is left of this thread's range.
    enum { TROWS = VEC_DOT_F32_TILE_ROWS };
    float *tbuf = NULL;
    const float *trow[TROWS];
    if ((j->n_batch >= 8 || j->prefill) && i1 - i0 >= 4)
        tbuf = malloc(sizeof(float) * (size_t)n_in * TROWS);
    if (tbuf) {
        int r = i0;
        for (int g = TROWS; g >= 4; g /= 2)
            for (; r + g <= i1; r += g) {
                for (int k = 0; k < g; k++) {
                    float *dst = tbuf + (size_t)k * n_in;
                    if (type == T_F32)
                        memcpy(dst, base + (size_t)(r + k) * j->rsz,
                               sizeof(float) * n_in);
                    else
                        dequant_row(type, base + (size_t)(r + k) * j->rsz, dst, n_in);
                    if (sc != 1.0f)
                        for (int i = 0; i < n_in; i++) dst[i] *= sc;
                    trow[k] = dst;
                }
                // one tile writes g x n_batch outputs; y is column-major in
                // slots of y_stride, so a row's outputs are strided by y_stride.
                // Activation chunks of TCOLS columns: 16 x n_in floats is 256
                // KB at n_in 4,096, an L2-sized block on every host measured
                // (L1 is 32-128 KB), served to the whole row group while it is
                // there. 32 columns read +2.5 to +4.2% over 16 on an M1 (three
                // files), and 8 and 32 within noise of 16 on Zen 5 and an
                // i7-7700K (2026-10-22), so NEON takes 32 and the rest 16.
#if defined(__aarch64__) && defined(__ARM_NEON) && \
    !(defined(__AVX2__) && defined(__FMA__) && defined(__F16C__))
                enum { TCOLS = 32 };
#else
                enum { TCOLS = 16 };
#endif
                for (int c = 0; c < j->n_batch; c += TCOLS) {
                    int nb = j->n_batch - c < TCOLS ? j->n_batch - c : TCOLS;
                    float tout[TROWS][TCOLS];
                    vec_dot_f32_tile(trow, g, j->x + (size_t)c * j->x_stride,
                                     j->x_stride, nb, n_in, &tout[0][0], TCOLS);
                    for (int k = 0; k < g; k++) {
                        float b0 = j->bias ? j->bias[r + k] : 0.0f;
                        for (int b = 0; b < nb; b++)
                            j->y[(size_t)(c + b) * j->y_stride + r + k] =
                                tout[k][b] + b0;
                    }
                }
            }
        i0 = r;   // tail rows fall through below
        free(tbuf);
        if (i0 >= i1) return;
    }
    float *buf = (type == T_F32 && sc == 1.0f) ? NULL : malloc(sizeof(float) * n_in);
    // If that scratch could not be allocated (OOM mid-inference), fall back to
    // the buffer-free fused dequant-and-dot used by the n_batch==1 path — one
    // column at a time. Slower, but never a NULL write and never silently
    // wrong output. This is the only in-band recovery a void thread-pool
    // worker has.
    bool no_scratch = (type != T_F32 || sc != 1.0f) && !buf;
    float outs[64];
    for (int r = i0; r < i1; r++) {
        float b0 = j->bias ? j->bias[r] : 0.0f;
        if (no_scratch) {
            for (int c = 0; c < j->n_batch; c++) {
                float v = vec_dot(type, base + (size_t)r * j->rsz,
                                  j->x + (size_t)c * j->x_stride, n_in) * sc;
                j->y[(size_t)c * j->y_stride + r] = v + b0;
            }
            continue;
        }
        const float *wrow;
        if (type == T_F32 && sc == 1.0f) {
            wrow = (const float *)(base + (size_t)r * j->rsz);
        } else {
            if (type == T_F32)
                memcpy(buf, base + (size_t)r * j->rsz, sizeof(float) * n_in);
            else
                dequant_row(type, base + (size_t)r * j->rsz, buf, n_in);
            if (sc != 1.0f)
                for (int i = 0; i < n_in; i++) buf[i] *= sc;
            wrow = buf;
        }
        for (int c = 0; c < j->n_batch; c += 64) {
            int nb = j->n_batch - c < 64 ? j->n_batch - c : 64;
            vec_dot_f32_multi(wrow, j->x + (size_t)c * j->x_stride,
                              j->x_stride, nb, n_in, outs);
            for (int b = 0; b < nb; b++)
                j->y[(size_t)(c + b) * j->y_stride + r] = outs[b] + b0;
        }
    }
    free(buf);
}

// Y[b] = W X[b] (+ bias) for b in [0, n_batch)

// A CPU-only prompt's prefill on this thread (forward_batch_run, from
// model_t.prefill_pass): every product of it takes the batch route, the int8
// one included when RUNNER_CPU_I8_PREFILL pins it on (R3.60).
static _Thread_local bool t_mv_prefill;
// A speculative verify round (model_forward_verify) on this thread: its rows
// are the walk's tokens only if each is the solo step's bits, and a batch of
// MV_SMALL_BATCH or more columns takes the dequantized f32 tile, whose sums
// run in another order. So the round's projections take the per-column route
// (every column the solo step's dot, each weight block decoded once for all
// of them), VEC_DOT_MULTI_MAX columns a pass.
static _Thread_local bool t_mv_exact;

static bool mv_takes_i8(const gguf_tensor *w, int n_in, int n_batch) {
    if (t_mv_exact) return false;
    return (n_batch >= MV_SMALL_BATCH || t_mv_prefill) &&
           i8_prefill_enabled() && i8_tile_ok(w->type, n_in);
}

// The int8 activation columns: the quantization depends on the activations
// alone, not on the weight type, so projections of one input can share it.
static void *mv_quant_act(const float *x, int x_stride, int n_in, int n_batch) {
    size_t asz = i8_act_size(n_in);
    void *xq = malloc(asz * (size_t)n_batch);
    if (xq)
        for (int c = 0; c < n_batch; c++)
            i8_quant_act(x + (size_t)c * x_stride,
                         (uint8_t *)xq + (size_t)c * asz, n_in);
    return xq;
}

// The per-32 sums vec_dot_xs takes, for a single column whose rows take the
// native dot: in `stack` when they fit, else allocated (*heap, freed by the
// caller); NULL leaves every row on vec_dot.
enum { MV_XS_STACK = 1024 };
static const float *mv_xsums(const gguf_tensor *w, const float *x, int n_in,
                             int n_batch, float *stack, float **heap) {
    *heap = NULL;
    if (n_batch != 1 || !vec_dot_xs_ok(w->type) || n_in % 32) return NULL;
    float *xs = n_in / 32 <= MV_XS_STACK ? stack
              : (*heap = malloc(sizeof(float) * (size_t)(n_in / 32)));
    if (xs) vec_dot_xsums(x, n_in, xs);
    return xs;
}

// R8.19 device mode on this thread (a training step or its eval with
// model_t.train_dev): every product below goes to the training context's
// batch-invariant product, a tensor it declines (no kernel, scaled, over the
// VRAM budget) staying on the CPU for the whole run. Column t's value does
// not depend on how the window is batched, so the taped forward (16-row
// rounds), the recompute (the whole window) and the head (16-position
// chunks) see the same values.
static _Thread_local model_t *t_mv_dev;
static int mv_exact_cols(void) { return VEC_DOT_MULTI_MAX; }

static void matvec_b(tpool *tp, float *y, int y_stride, const gguf_tensor *w,
                     const float *x, int x_stride, int n_in, int n_out,
                     const float *bias, int n_batch) {
    if (t_mv_dev && gpu_train_mm(t_mv_dev, w, x, x_stride, y, y_stride, n_in,
                                 n_out, bias, n_batch))
        return;
    int ec = mv_exact_cols();
    if (t_mv_exact && n_batch > ec) {
        for (int c = 0; c < n_batch; c += ec) {
            int cn = n_batch - c < ec ? n_batch - c : ec;
            matvec_b(tp, y + (size_t)c * y_stride, y_stride, w, x + (size_t)c * x_stride,
                     x_stride, n_in, n_out, bias, cn);
        }
        return;
    }
    mv_job j = { w, x, bias, y, n_in, n_batch, x_stride, y_stride,
                 ggml_row_size(w->type, n_in), NULL, 0, NULL, t_mv_exact, NULL, t_mv_prefill };
    void *xq = NULL;
    float xs_stack[MV_XS_STACK], *xs_heap = NULL;
    double tq = tprof_enabled() ? tprof_now() : 0;
    void *xk = NULL;
    if (n_batch == 1 && !t_mv_prefill && i8k_dot_enabled() && i8k_dot_ok(w->type, n_in) &&
        (xk = malloc(i8k_act_size(n_in)))) {
        i8k_quant_act(x, xk, n_in);
        j.xk = xk;
    } else if (mv_takes_i8(w, n_in, n_batch) &&
        (xq = mv_quant_act(x, x_stride, n_in, n_batch))) {
        j.xq = xq;
        j.xq_stride = i8_act_size(n_in);
    } else {
        j.xs = t_mv_prefill ? NULL : mv_xsums(w, x, n_in, n_batch, xs_stack, &xs_heap);
    }
    if (tq) {
        tprof_region(xq || xk ? "act-quant" : "xsums", tprof_now() - tq);
        tprof_set_tag((1ull << (w->type < 60 ? w->type : 59)) | (xq || xk ? 1ull << 63 : 0) |
                      (n_out >= 32768 ? 1ull << 61 : 0));
    }
    tpool_run(tp, mv_rows, &j, n_out);
    if (tq) tprof_set_tag(0);
    free(xk);
    free(xq);
    free(xs_heap);
}

// Several projections of ONE input in one pool dispatch (R3.1.6). Q, K and V
// (with afmoe's Q gate), and gate and up, read the same normed activations,
// and each was its own tpool_run, so its own barrier: three fewer a layer,
// measured at 0.9 to 1.4 ms a token at 32 to 64 threads. The parts' rows form
// one range, each worker's slice is cut at the part boundaries, and every row
// runs exactly the job matvec_b gives it (the same dot, the same activation
// quantization, the same order), so the output is byte-identical; the tests
// hold the two against each other. The weights are not concatenated at load:
// one layer's projections are often different quant types (Q4_K_M keeps V at
// Q6_K), which a single tensor could not hold without requantizing.
// RUNNER_MV_FUSE=0 dispatches the parts one by one, as before.
typedef struct {
    float *y;
    int y_stride;
    const gguf_tensor *w;
    int n_out;
    const float *bias;
} mv_part;

enum { MV_MAX_PARTS = 32 };

typedef struct {
    int n;
    mv_job job[MV_MAX_PARTS];
    int start[MV_MAX_PARTS + 1];
} mv_multi;

static void mv_multi_rows(void *ctx, int i0, int i1) {
    mv_multi *mm = ctx;
    for (int s = 0; s < mm->n; s++) {
        int a = i0 > mm->start[s] ? i0 : mm->start[s];
        int b = i1 < mm->start[s + 1] ? i1 : mm->start[s + 1];
        if (a < b) mv_rows(&mm->job[s], a - mm->start[s], b - mm->start[s]);
    }
}

static bool mv_fuse_enabled(void) {
    static _Atomic int on = -1;
    if (on < 0) {
        const char *e = getenv("RUNNER_MV_FUSE");
        on = !(e && e[0] == '0' && e[1] == 0);
    }
    return on;
}

static void matvec_b_parts(tpool *tp, const mv_part *p, int np, const float *x,
                           int x_stride, int n_in, int n_batch) {
    if (t_mv_dev) {   // device mode: each part its own product
        // R8.24.1: in one round trip (the input sent once, one sync), each
        // part gpu_train_mm's bits; a part the device declines runs below
        unsigned done = 0;
        if (np <= GPU_MM_PARTS) {
            gpu_mm_part gp[GPU_MM_PARTS] = { { 0 } };
            for (int s = 0; s < np; s++)
                gp[s] = (gpu_mm_part){ p[s].w, p[s].y, p[s].y_stride, p[s].n_out,
                                       p[s].bias };
            done = gpu_train_mm_parts(t_mv_dev, gp, np, x, x_stride, n_in, n_batch);
        }
        for (int s = 0; s < np; s++)
            if (!(done >> s & 1))
                matvec_b(tp, p[s].y, p[s].y_stride, p[s].w, x, x_stride, n_in,
                         p[s].n_out, p[s].bias, n_batch);
        return;
    }
    int ec = mv_exact_cols();
    if (t_mv_exact && n_batch > ec && np <= MV_MAX_PARTS) {
        // a verify round: in chunks the per-column route takes (matvec_b)
        for (int c = 0; c < n_batch; c += ec) {
            int cn = n_batch - c < ec ? n_batch - c : ec;
            mv_part pc[MV_MAX_PARTS];
            for (int s = 0; s < np; s++) {
                pc[s] = p[s];
                pc[s].y = p[s].y + (size_t)c * p[s].y_stride;
            }
            matvec_b_parts(tp, pc, np, x + (size_t)c * x_stride, x_stride, n_in, cn);
        }
        return;
    }
    if (np == 1 || !mv_fuse_enabled()) {
        for (int s = 0; s < np; s++)
            matvec_b(tp, p[s].y, p[s].y_stride, p[s].w, x, x_stride, n_in,
                     p[s].n_out, p[s].bias, n_batch);
        return;
    }
    mv_multi mm = { .n = np };
    void *xq = NULL;
    bool xq_tried = false;
    // the parts read one input, so its group sums serve every part that
    // takes them
    float xs_stack[MV_XS_STACK], *xs_heap = NULL;
    const float *xsum = NULL;
    bool xs_tried = false;
    double tq = tprof_enabled() ? tprof_now() : 0;
    uint64_t tag = 0;
    void *xk = NULL;
    bool xk_tried = false;
    for (int s = 0; s < np; s++) {
        tag |= 1ull << (p[s].w->type < 60 ? p[s].w->type : 59);
        mv_job j = { p[s].w, x, p[s].bias, p[s].y, n_in, n_batch, x_stride,
                     p[s].y_stride, ggml_row_size(p[s].w->type, n_in), NULL, 0, NULL,
                     t_mv_exact, NULL, t_mv_prefill };
        if (n_batch == 1 && !t_mv_prefill && i8k_dot_enabled() && i8k_dot_ok(p[s].w->type, n_in)) {
            if (!xk_tried) {
                xk_tried = true;
                if ((xk = malloc(i8k_act_size(n_in)))) i8k_quant_act(x, xk, n_in);
            }
            j.xk = xk;
        }
        if (!j.xk && mv_takes_i8(p[s].w, n_in, n_batch)) {
            if (!xq_tried) {
                xq = mv_quant_act(x, x_stride, n_in, n_batch);
                xq_tried = true;
            }
            if (xq) {
                j.xq = xq;
                j.xq_stride = i8_act_size(n_in);
            }
        }
        if (!j.xq && n_batch == 1 && !t_mv_prefill && vec_dot_xs_ok(p[s].w->type)) {
            if (!xs_tried) {
                xsum = mv_xsums(p[s].w, x, n_in, n_batch, xs_stack, &xs_heap);
                xs_tried = true;
            }
            j.xs = xsum;
        }
        mm.job[s] = j;
        mm.start[s + 1] = mm.start[s] + p[s].n_out;
    }
    if (tq) {
        tprof_region(xq || xk ? "act-quant" : "xsums", tprof_now() - tq);
        tprof_set_tag(tag | (xq || xk ? 1ull << 63 : 0) | 1ull << 62);
    }
    tpool_run(tp, mv_multi_rows, &mm, mm.start[np]);
    if (tq) tprof_set_tag(0);
    free(xk);
    free(xq);
    free(xs_heap);
}

// The same fusion for parts that each read their OWN input (the selected
// experts' down projections: one gated vector per expert). xs[s] is part s's
// input row; the activation quantization, when a part takes the int8 route,
// is done per part. Falls back to one dispatch per part under RUNNER_MV_FUSE=0.
static void matvec_b_parts_x(tpool *tp, const mv_part *p, const float *const *xs,
                             int np, int n_in) {
    if (np == 1 || !mv_fuse_enabled() || t_mv_dev) {
        for (int s = 0; s < np; s++)
            matvec_b(tp, p[s].y, p[s].y_stride, p[s].w, xs[s], n_in, n_in,
                     p[s].n_out, p[s].bias, 1);
        return;
    }
    mv_multi mm = { .n = np };
    void *xq[MV_MAX_PARTS] = {0};
    // each part's own group sums (vec_dot_xs), one block for all parts
    float *xsum = NULL;
    for (int s = 0; s < np && !xsum && !t_mv_prefill; s++)
        if (vec_dot_xs_ok(p[s].w->type) && n_in % 32 == 0)
            xsum = malloc(sizeof(float) * (size_t)np * (size_t)(n_in / 32));
    for (int s = 0; s < np; s++) {
        mv_job j = { p[s].w, xs[s], p[s].bias, p[s].y, n_in, 1, n_in,
                     p[s].y_stride, ggml_row_size(p[s].w->type, n_in), NULL, 0, NULL,
                     false, NULL, t_mv_prefill };
        if (mv_takes_i8(p[s].w, n_in, 1)) {
            xq[s] = mv_quant_act(xs[s], n_in, n_in, 1);
            if (xq[s]) { j.xq = xq[s]; j.xq_stride = i8_act_size(n_in); }
        }
        if (!j.xq && xsum && vec_dot_xs_ok(p[s].w->type)) {
            float *own = xsum + (size_t)s * (size_t)(n_in / 32);
            vec_dot_xsums(xs[s], n_in, own);
            j.xs = own;
        }
        mm.job[s] = j;
        mm.start[s + 1] = mm.start[s] + p[s].n_out;
    }
    tpool_run(tp, mv_multi_rows, &mm, mm.start[np]);
    for (int s = 0; s < np; s++) free(xq[s]);
    free(xsum);
}

// qwen3-style per-head RMSNorm on Q or K (weight is one head_dim vector)
static void qk_norm(float *v, const float *w, int n_heads, int head_dim, float eps) {
    for (int h = 0; h < n_heads; h++)
        rmsnorm(v + h * head_dim, v + h * head_dim, w, head_dim, eps);
}

static void rope_apply(model_t *m, float *v, int n_heads, int pos, int layer) {
    bool local = model_is_swa(m, layer);
    int hd   = model_head_dim(m, layer);
    int half = model_rope_dim(m, layer) / 2;
    const float *fr = local ? m->rope_inv_freq_local : m->rope_inv_freq;
    float ms = model_rope_mscale(m, layer);
    for (int j = 0; j < half; j++) {
        float a = pos * fr[j];
        float c = cosf(a) * ms, s = sinf(a) * ms;
        for (int h = 0; h < n_heads; h++) {
            float *p = v + h * hd;
            float *p0 = m->rope_neox ? p + j : p + 2 * j;
            float *p1 = m->rope_neox ? p + j + half : p0 + 1;
            float x0 = *p0, x1 = *p1;
            *p0 = x0 * c - x1 * s;
            *p1 = x0 * s + x1 * c;
        }
    }
}

// Rope one head's slice in place. rope_apply() strides over n_heads of a full
// row at the attention's head width; Qwen4's sparse-attention indexer (R22.11)
// ropes its own query heads, at the indexer's width, one at a time, so this is
// the same rotation with the head loop removed: one definition of the angles,
// shared through the same tables.
static void rope_head(const model_t *m, float *p, int layer, int pos) {
    bool local = model_is_swa(m, layer);
    int half   = model_rope_dim(m, layer) / 2;
    const float *fr = local ? m->rope_inv_freq_local : m->rope_inv_freq;
    float ms = model_rope_mscale(m, layer);
    for (int j = 0; j < half; j++) {
        float a = pos * fr[j];
        float c = cosf(a) * ms, sn = sinf(a) * ms;
        float *p0 = m->rope_neox ? p + j : p + 2 * j;
        float *p1 = m->rope_neox ? p + j + half : p0 + 1;
        float x0 = *p0, x1 = *p1;
        *p0 = x0 * c - x1 * sn;
        *p1 = x0 * sn + x1 * c;
    }
}

typedef struct {
    model_t *m;
    const uint8_t *kc, *vc; // this layer's cache (f16 rows or q8_0 blocks)
    const float *q;         // this token's query [q_dim]
    float *out;             // attention output [q_dim]
    int pos;
    int t0;                 // first attended position (sliding window)
    int hd, kv_dim;         // this layer's head dim / kv row width
    size_t k_row_b, v_row_b; // bytes per cached K row / V row
    int ring;               // row count when this layer recycles rows, else 0
    int kk, vk;             // K / V cache kind: 0 f16, 1 q8_0, 2 fp4
    float scale;
    const float *sinks;     // gpt-oss per-head sink logits, or NULL
    // QSA (R22.11, attn_qsa): a sparse row attends the complete groups whose
    // byte in gkeep is set and every position from gfull on (its own
    // incomplete group). NULL attends the whole span, as every other row does.
    const uint8_t *gkeep;
    int          gratio, gfull;
} attn_job;

// Whether position t is in this row's selection. The publisher masks the rest
// with the float32 minimum before a dense softmax, so their weights are 0 and
// their terms add nothing; skipping them in the scores, the softmax and the
// values is that arithmetic without the dead terms.
static inline bool attn_kept(const attn_job *j, int t) {
    return !j->gkeep || t >= j->gfull || j->gkeep[t / j->gratio];
}

// One head's scores att[t] = q.k_t * scale for t in [t_lo, t_hi]. Each score
// is one dot computed whole, so which call computes it cannot change its bits.
// noinline, like the two helpers below: the head-parallel path and the split
// path must run the SAME compiled loops, not two inlined copies the compiler
// was free to vectorize differently.
static __attribute__((noinline)) void attn_scores(const attn_job *j, int h,
                                                  int t_lo, int t_hi) {
    model_t *m = j->m;
    int hd = j->hd;
    int kv_mul = m->n_head / (j->kv_dim / hd);
    const float *qh = j->q + h * hd;
    float *att = m->att + (size_t)h * m->n_ctx;
    int kvh = h / kv_mul;
    size_t hoff_k = kv_bytes_of_kind(j->kk, (size_t)kvh * hd);
    for (int t = t_lo; t <= t_hi; t++) {
        if (!attn_kept(j, t)) continue;
        // att[] stays indexed by ABSOLUTE position (it is n_ctx wide and
        // softmax works on the [t0, pos] span); only the cache row moves.
        size_t slot = j->ring ? (size_t)(t % j->ring) : (size_t)t;
        float s;
        const uint8_t *kt = j->kc + slot * j->k_row_b + hoff_k;
        if (j->kk == 2) {
            s = fp4_dot_row(kt, qh, hd);
        } else if (j->kk == 1) {
            s = vec_dot(T_Q8_0, kt, qh, hd);
        } else if (j->kk == 3) {
            const float *kf = (const float *)kt;
            s = 0;
            for (int i = 0; i < hd; i++) s += qh[i] * kf[i];
        } else {
            const f16_t *kh = (const f16_t *)kt;
            s = 0;
            for (int i = 0; i < hd; i++) s += qh[i] * f16_load(kh + i);
        }
        att[t] = s * j->scale;
    }
}

// One head's softmax over its whole span. Never split: its running sum and
// its vectorized exp both depend on where a range starts.
static __attribute__((noinline)) void attn_softmax(const attn_job *j, int h) {
    float *att = j->m->att + (size_t)h * j->m->n_ctx;
    if (j->gkeep) {
        // a sparse row (QSA): softmax() over its selected positions only, in
        // position order; the others are never read (attn_values skips them)
        float mx = -FLT_MAX, s = 0;
        for (int t = j->t0; t <= j->pos; t++)
            if (attn_kept(j, t) && att[t] > mx) mx = att[t];
        for (int t = j->t0; t <= j->pos; t++)
            if (attn_kept(j, t)) { att[t] = expf(att[t] - mx); s += att[t]; PM_IN_ORDER(s); }
        for (int t = j->t0; t <= j->pos; t++)
            if (attn_kept(j, t)) att[t] /= s;
        return;
    }
    if (j->sinks) softmax_sink(att + j->t0, j->pos + 1 - j->t0, j->sinks[h]);
    else          softmax(att + j->t0, j->pos + 1 - j->t0);
}

// One head's output channels [i0, i0 + n): out[i] = sum over t of att[t] *
// v_t[i], in t order. Every channel's sum is independent of every other's,
// so a slice gives each channel the bits the whole row gives it; i0 and n are
// whole KV blocks (32 channels of q8_0, 16 of fp4) so the row helpers read
// the same bytes per channel.
//
// The f16 tile below is built only with Clang where f16 converts in hardware
// (Apple Silicon, where it was measured). Its sums live in registers, which
// makes each one a reduction the compiler may reassociate under -ffast-math,
// so it runs under Clang's fp reassociate(off). GCC (x86-64, -O3) did
// reassociate it: it vectorized the tile across positions, four partial sums
// a channel added at the end, on the flat cache but not on the ring (whose
// t % ring it could not), so a ringed layer stopped matching the flat one
// (tests/test_kv_ring.py, 1.4e-6, 2026-11-02). GCC's per-function
// no-associative-math restored the bits but left the tile scalar, half the
// speed of the loop below (SmolLM2-135M, a 3,497-token prefill, 1 thread:
// 30 against 57 tok/s), and the reassociated tile was already slower than
// that loop there (51). Elsewhere every channel takes the loop below.
#if defined(__clang__) && defined(__ARM_FP16_FORMAT_IEEE)
#define ATTN_VALUES_TILE 1
#endif
static __attribute__((noinline)) void attn_values(const attn_job *j, int h,
                                                  int i0, int n) {
    model_t *m = j->m;
    int hd = j->hd;
    int kv_mul = m->n_head / (j->kv_dim / hd);
    const float *att = m->att + (size_t)h * m->n_ctx;
    size_t hoff_v = kv_bytes_of_kind(j->vk, (size_t)(h / kv_mul) * hd + (size_t)i0);
    float *out = j->out + h * hd + i0;
    memset(out, 0, sizeof(float) * n);
#ifdef ATTN_VALUES_TILE
    if (j->vk == 0) {
        _Pragma("clang fp reassociate(off)")
        // f16 cache: tiles of 16 channels held in registers across the whole
        // span (R3.27). Each channel's sum is the loop below's: a term a
        // position, in position order, written the same way, so a channel
        // keeps its bits; the tile only stops out[] from being stored and
        // reloaded at every position, which was most of this function's time
        // (Apple M1, a 3,497-token prefill, 2026-11-02).
        enum { VT = 16 };
        int c0 = 0;
        for (; c0 + VT <= n; c0 += VT) {
            float acc[VT] = { 0 };
            for (int t = j->t0; t <= j->pos; t++) {
                if (!attn_kept(j, t)) continue;
                size_t slot = j->ring ? (size_t)(t % j->ring) : (size_t)t;
                const f16_t *vh = (const f16_t *)(j->vc + slot * j->v_row_b + hoff_v) + c0;
                float a = att[t];
                for (int k = 0; k < VT; k++) acc[k] += a * f16_load(vh + k);
            }
            memcpy(out + c0, acc, sizeof acc);
        }
        if (c0 == n) return;
        out += c0;
        n -= c0;
        hoff_v += (size_t)c0 * sizeof(f16_t);
    }
#endif
    for (int t = j->t0; t <= j->pos; t++) {
        if (!attn_kept(j, t)) continue;
        size_t slot = j->ring ? (size_t)(t % j->ring) : (size_t)t;
        const uint8_t *vt = j->vc + slot * j->v_row_b + hoff_v;
        float a = att[t];
        if (j->vk == 2) {
            fp4_accum_row(vt, a, out, n);
        } else if (j->vk == 1) {
            q8_accum_row(vt, a, out, n);
        } else if (j->vk == 3) {
            const float *vf = (const float *)vt;
            for (int i = 0; i < n; i++) out[i] += a * vf[i];
        } else {
            const f16_t *vh = (const f16_t *)vt;
            for (int i = 0; i < n; i++) out[i] += a * f16_load(vh + i);
        }
    }
}

static void attn_heads(void *ctx, int h0, int h1) {
    attn_job *j = ctx;
    for (int h = h0; h < h1; h++) {
        attn_scores(j, h, j->t0, j->pos);
        attn_softmax(j, h);
        attn_values(j, h, 0, j->hd);
    }
}

// ---- R3.1.7: split attention -------------------------------------------------
// attn_heads keeps one thread per head, so with fewer heads than threads the
// rest idle through the longest part of a long-context decode (64 heads on a
// 128-thread box at 250K positions). The split runs the same three steps as
// three pool passes over finer items:
//   scores   (head, position chunk)  attn_scores on a chunk of the span
//   softmax  (head)                  attn_softmax, unchanged
//   values   (head, channel slice)   attn_values on a slice of the channels
// and is BIT-IDENTICAL to attn_heads by construction: no step's summation
// is reordered, only distributed. There is deliberately no flash-decoding
// merge of per-chunk softmaxes -- its rescale changes the summation order,
// which would move every pinned output (the re-pin rule) for a speedup this
// split gets without it. tests/test_attn_split.c holds the identity at 1-7
// threads across every cache kind and attention variant.
typedef struct {
    attn_job *j;
    int nc, cs;   // position chunks per head, chunk length
    int nd, ds;   // channel slices per head, slice width
} attn_split_job;

static void attn_split_scores(void *ctx, int i0, int i1) {
    attn_split_job *s = ctx;
    for (int i = i0; i < i1; i++) {
        int h = i / s->nc, c = i % s->nc;
        int lo = s->j->t0 + c * s->cs;
        int hi = lo + s->cs - 1 < s->j->pos ? lo + s->cs - 1 : s->j->pos;
        if (lo <= hi) attn_scores(s->j, h, lo, hi);
    }
}

static void attn_split_softmax(void *ctx, int h0, int h1) {
    attn_split_job *s = ctx;
    for (int h = h0; h < h1; h++) attn_softmax(s->j, h);
}

static void attn_split_values(void *ctx, int i0, int i1) {
    attn_split_job *s = ctx;
    for (int i = i0; i < i1; i++)
        attn_values(s->j, i / s->nd, (i % s->nd) * s->ds, s->ds);
}

// Below this span the split is not taken: two extra pool passes buy little
// on a short span. 256 is a chosen bar, not a measured crossover; the
// measured gains (docs/performance.md) are all at spans far above it.
#define ATTN_SPLIT_MIN_SPAN 256

static bool attn_split_wanted(const model_t *m, int n_head, int span) {
    if (m->attn_split) return m->attn_split > 0;
    int nt = tpool_size(m->tp);
    if (nt <= 1 || span < ATTN_SPLIT_MIN_SPAN) return false;
    // the head split's busy share: n_head items over nt threads in rounds
    int rounds = (n_head + nt - 1) / nt;
    return n_head * 4 < rounds * nt * 3;   // more than a quarter idle
}

static void attn_run(model_t *m, attn_job *j, int n_head) {
    int span = j->pos + 1 - j->t0;
    if (!attn_split_wanted(m, n_head, span)) {
        tpool_run(m->tp, attn_heads, j, n_head);
        return;
    }
    int nt = tpool_size(m->tp) > 0 ? tpool_size(m->tp) : 1;
    m->attn_split_runs++;
    attn_split_job s = { .j = j };
    // about four score items per thread, none shorter than 32 positions
    int want = (4 * nt + n_head - 1) / n_head;
    int most = (span + 31) / 32;
    s.nc = want < most ? want : most;
    if (s.nc < 1) s.nc = 1;
    s.cs = (span + s.nc - 1) / s.nc;
    s.nc = (span + s.cs - 1) / s.cs;
    // channel slices of whole KV blocks: 32 channels (one q8_0 block, a
    // 64-byte f16 line), 16 for an fp4 cache whose width is not a multiple
    // of 32; a head width neither divides stays whole
    s.ds = j->hd % 32 == 0 ? 32 : (j->hd % 16 == 0 && j->vk != 1) ? 16 : j->hd;
    s.nd = j->hd / s.ds;
    tpool_run(m->tp, attn_split_scores, &s, n_head * s.nc);
    tpool_run(m->tp, attn_split_softmax, &s, n_head);
    tpool_run(m->tp, attn_split_values, &s, n_head * s.nd);
}

// ------------------------------------------------- activation tracing (debug)
// RUNNER_DEBUG_ACT=1 dumps per-layer activation statistics for the first
// forward pass to stderr. Off by default; zero cost when unset (one cached
// getenv + a predictable branch per dumped tensor).

static int dbg_act_mode(void) {
    static _Atomic int mode = -1;
    if (mode < 0) {
        const char *e = getenv("RUNNER_DEBUG_ACT");
        int m = e && *e && strcmp(e, "0") != 0 ? atoi(e) : 0;
        if (m == 0 && e && *e && strcmp(e, "0") != 0) m = 1;
        mode = m;   // one store: another thread never sees a draft
    }
    return mode;
}
// RUNNER_DEBUG_TIME=1: wall-clock per block stage, summed over every
// forward pass and printed by model_debug_time_report at the end of a run.
// Off by default; one cached getenv and a predictable branch per stage. The
// stages mean the same on every block (plan P1): ple, qwen4exp's PLE block;
// hc_mix, a branch's input, the norm or the hyper-connection stream mix;
// attention and deltanet/ssm, the mixer through its post-norm and residual
// scale; moe_route, experts and shared_expert, a MoE FFN (the experts'
// share includes its post-norm and scale); dense_ffn, a dense FFN through
// its post-norm and scale; hc_combine, adding a branch's output into the
// residual or scattering it into the streams; head, the final norm, the LM
// head and its transforms. CPU wall time; the CUDA and Metal phase
// profilers are the backends' own. Shade's evaluation scripts read the
// "TIME forward", "TIME mtp" and "TIME experts" lines.
enum { DT_PLE, DT_MIX, DT_ATTN, DT_RECUR, DT_COMBINE, DT_ROUTE, DT_EXPERTS,
       DT_SHEXP, DT_DENSE_FFN, DT_HEAD, DT_N };
static const char *const dt_names[DT_N] = {
    "ple", "hc_mix", "attention", "deltanet/ssm", "hc_combine", "moe_route",
    "experts", "shared_expert", "dense_ffn", "head" };
static double dt_acc[DT_N];
// the attention core alone (scores, softmax, values: attn_rows' pool pass),
// a part of the attention stage, which also holds the QKV/O projections and
// the norms; read by R3.27's kill number and its kernel work
static double dt_attn_core;
// whole-pass accounting beside the stage split: backbone forwards by row
// count (one row, or a batch) and the NextN/MTP head's runs
static double dt_fwd_t[2], dt_mtp_t;
static long   dt_fwd_n[2], dt_fwd_rows[2], dt_mtp_n, dt_mtp_rows;
static _Atomic int dt_on = -1;
static inline bool dbg_time_on(void) {
    if (dt_on < 0) { const char *e = getenv("RUNNER_DEBUG_TIME"); dt_on = e && *e && strcmp(e, "0") != 0; }
    return dt_on > 0;
}
static inline double dt_now(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
// Under --train-gpu, each stage's share spent in the training device's
// products (their wall time, transfers and syncs included), so a stage's
// host time is its total less this. The forward runs its stages on the
// calling thread, the one t_mv_dev names the device for; a stage clock
// started inside another stage (the MoE route) restarts the device clock
// too, so the outer stage then counts only the device time after it.
static double dt_dev[DT_N];
static _Thread_local double dt_dev_last;
static inline double dt_dev_now(void) {
    return t_mv_dev ? gpu_train_dev_wall(t_mv_dev) : 0;
}
static inline double dt_start(void) {
    dt_dev_last = dt_dev_now();
    return dt_now();
}
#define DT_BEGIN double dt_t0 = dbg_time_on() ? dt_start() : 0
#define DT_MARK_AT(t0, k) do { if (dbg_time_on()) { double dt_t1 = dt_now(); dt_acc[k] += dt_t1 - (t0); (t0) = dt_t1; \
    double dt_d1 = dt_dev_now(); dt_dev[k] += dt_d1 - dt_dev_last; dt_dev_last = dt_d1; } } while (0)
#define DT_MARK(k) DT_MARK_AT(dt_t0, k)

// A numerical stage of a hot or byte-pinned routine: split out to be read,
// forced back into its caller to be compiled. Under the default build's
// -ffast-math the compiler may contract and reassociate a loop differently
// once it stands in a function of its own, and then the output's bytes move
// with the code's layout (the GELU loop of a dense FFN did, on the Gemma
// families; the portable T3 build is exact either way). Inlined, every stage
// compiles in its caller's context, as the single function did.
#define NUM_STAGE static inline __attribute__((always_inline))
// ---- the route record (plan P1; see model.h) ----
static _Atomic int route_on = -1;
static bool route_enabled(void) {
    if (route_on < 0) { const char *e = getenv("RUNNER_DEBUG_ROUTE"); route_on = e && *e && strcmp(e, "0") != 0; }
    return route_on;
}

static const char *route_backend(const model_t *m) {
    if (m && m->ink2) return model_inkling2_cuda(m) ? "cuda" : "cpu";
    if (!m || !m->gpu) return "cpu";
#if defined(RUNNER_GPU_METAL)
    return "metal";
#elif defined(RUNNER_GPU_CUDA)
    return "cuda";
#else
    return "gpu";
#endif
}

const char *model_backend_name(const model_t *m) { return route_backend(m); }

bool model_uses_gpu(const model_t *m) {
    return m && (m->gpu != NULL || model_inkling2_cuda(m));
}

int model_layer_count(const model_t *m) {
    if (!m) return 0;
    return m->ink2 ? model_inkling2_n_block(m) : m->n_layer;
}

int model_gpu_layer_count(const model_t *m) {
    if (!m) return 0;
    if (m->ink2) return model_inkling2_cuda(m) ? model_inkling2_n_block(m) : 0;
    return m->gpu ? m->gpu_layers : 0;
}

static const char *route_build(void) {
#if defined(RUNNER_T3_BUILD)
    return "t3/" RUNNER_BUILD_ARCH;
#elif defined(RUNNER_PORTABLE_MATH)
    return "portable/" RUNNER_BUILD_ARCH;
#else
    return "default/" RUNNER_BUILD_ARCH;
#endif
}

// The codegen flags this unit was compiled with that change which kernels
// exist, read from the predefined macros (the CFLAGS string itself is not
// in the binary). The compiler version is __VERSION__.
static const char *route_codegen(void) {
    return ""
#ifdef __FAST_MATH__
        "+fast-math"
#endif
#ifdef __AVX512F__
        "+avx512f"
#endif
#ifdef __AVX512VNNI__
        "+avx512vnni"
#endif
#ifdef __AVX2__
        "+avx2"
#endif
#ifdef __FMA__
        "+fma"
#endif
#ifdef __F16C__
        "+f16c"
#endif
#ifdef __ARM_NEON
        "+neon"
#endif
#ifdef __ARM_FEATURE_DOTPROD
        "+dotprod"
#endif
        ;
}

#ifdef _WIN32
#define ROUTE_ENVIRON _environ
#else
extern char **environ;
#define ROUTE_ENVIRON environ
#endif

// Every RUNNER_* variable this process was started with, comma-joined: the
// switches that select or pin a route (RUNNER_CUDA_TC=0, RUNNER_METAL_MM=0,
// RUNNER_CPU_I8K=1, ...) are all spelled that way, so reading the environment
// is complete by construction where a list kept here would not be. A value
// whose name says it might be a credential is reported as set, not shown.
static void route_tuning(char *out, size_t cap) {
    size_t n = 0;
    out[0] = 0;
    for (char **e = ROUTE_ENVIRON; e && *e && n + 1 < cap; e++) {
        if (strncmp(*e, "RUNNER_", 7) != 0) continue;
        const char *eq = strchr(*e, '=');
        if (!eq) continue;
        size_t kl = (size_t)(eq - *e);
        bool secret = false;
        static const char *const words[] = { "KEY", "TOKEN", "SECRET", "PASS" };
        for (size_t w = 0; w < sizeof words / sizeof *words; w++) {
            const char *f = strstr(*e, words[w]);
            if (f && f < eq) secret = true;
        }
        int k = snprintf(out + n, cap - n, "%s%.*s=%.32s", n ? "," : "", (int)kl, *e,
                         secret ? "(set)" : eq + 1);
        if (k < 0 || (size_t)k >= cap - n) { out[n] = 0; break; }
        n += (size_t)k;
    }
}

// The weight types the matrices are stored in, by share of their bytes, at
// most three: "Q4_K 78%,Q6_K 20%,F32 2%". Which kernels a forward runs follows
// from these and from the backend's admission of each type.
static void route_weights(const model_t *m, char *out, size_t cap) {
    uint64_t bytes[64] = {0}, total = 0;
    for (uint64_t i = 0; i < m->gf.n_tensors; i++) {
        const gguf_tensor *t = &m->gf.tensors[i];
        if (t->n_dims < 2 || t->type >= 64) continue;
        bytes[t->type] += t->nbytes;
        total += t->nbytes;
    }
    size_t n = 0;
    out[0] = 0;
    for (int k = 0; k < 3 && total; k++) {
        int best = -1;
        for (int t = 0; t < 64; t++)
            if (bytes[t] && (best < 0 || bytes[t] > bytes[best])) best = t;
        if (best < 0) break;
        int w = snprintf(out + n, cap - n, "%s%s %d%%", n ? "," : "", ggml_type_name(best),
                         (int)(100.0 * (double)bytes[best] / (double)total + 0.5));
        if (w < 0 || (size_t)w >= cap - n) break;
        n += (size_t)w;
        bytes[best] = 0;
    }
}

typedef struct {
    const char *backend, *kv, *detail, *build, *codegen, *cpu_act;
    char device[128], weights[96], tuning[512], act[48];
    int  gpu_layers, n_layer, moe_layers, moe_host, moe_hot;
} route_facts;

// The device's name, looked up once. R3.60 computes a route at every model
// load, and loads run in parallel (tests/test_decide_race.c), so the first
// lookup is made once for every thread, not raced.
static char route_device_name[128];
static pthread_once_t route_device_once = PTHREAD_ONCE_INIT;
static void route_device_init(void) {
    if (!gpu_available(route_device_name, sizeof route_device_name)) route_device_name[0] = 0;
}

static void route_collect(const model_t *m, route_facts *r) {
    // R4.48.70: the device is probed only for a model on it. Off the device
    // the field was always empty, so no route text or hash moves; what moves is
    // that a --gpu off run no longer loads the driver to fill a field it drops.
    const bool on_gpu = model_uses_gpu(m);
    if (on_gpu) pthread_once(&route_device_once, route_device_init);
    r->backend = route_backend(m);
    snprintf(r->device, sizeof r->device, "%s", on_gpu ? route_device_name : "");
    r->gpu_layers = model_gpu_layer_count(m);
    r->n_layer = model_layer_count(m);
    r->moe_layers = r->moe_host = 0;
    if (m->ink2) {
        r->moe_layers = m->n_expert > 0 ? r->n_layer : 0;
        char placed = 0;
        const bool ink_cuda = model_inkling2_cuda_placement(m, &placed, NULL, NULL);
        // R4.48.52: the layers whose expert body runs on the host, also those a stack left on the host makes so
        r->moe_host = ink_cuda && r->moe_layers ? model_inkling2_cuda_host_layers(m) : 0;
        r->moe_hot = 0;
        r->detail = ink_cuda ? model_inkling2_route_detail(m) : "";
        snprintf(r->act, sizeof r->act, "%s", model_inkling2_act8(m) ? "int8" : "f32");
    } else {
        for (int l = 0; l < m->n_layer; l++)
            if (m->layers[l].is_moe) {
                r->moe_layers++;
                if (m->moe_host && m->moe_host[l]) r->moe_host++;
            }
        // RUNNER_MOE_HOT: the expert slots the device holds in host layers
        r->moe_hot = m->gpu && m->moe_hot_slot ? m->moe_hot_total : 0;
        r->detail = m->gpu ? gpu_route_detail(m) : "";
        // the activation the CPU's matvecs dot against: f32 (a device path
        // names its own in detail)
        // RUNNER_CPU_I8_PREFILL adds "+int8-prefill": batches of 8 or more
        // columns run the int8 tiles
        // RUNNER_CPU_I8K adds "+int8k-decode": one-column Q4_K and Q6_K matvecs
        // take the K-quant int8 dot
        snprintf(r->act, sizeof r->act, "%s%s",
                 i8_prefill_enabled() ? "f32+int8-prefill" : "f32",
                 i8k_dot_enabled() ? "+int8k-decode" : "");
    }
    r->kv = model_kv_name(m);
    r->build = route_build();
    r->codegen = route_codegen();
    r->cpu_act = r->act;
    route_weights(m, r->weights, sizeof r->weights);
    route_tuning(r->tuning, sizeof r->tuning);
}

static uint64_t route_fnv(uint64_t h, const char *s) {
    for (const char *c = s ? s : ""; *c; c++) { h ^= (uint8_t)*c; h *= 0x100000001b3ull; }
    h ^= 0xff; h *= 0x100000001b3ull;   // a separator, so "ab","c" is not "a","bc"
    return h;
}

static _Atomic uint64_t g_route_hashes;   // computations, for the tests
static char g_route_revision[64];
static bool g_route_dirty;

// R20: a dirty build's source is no commit, so its identity is its binary's
// sha256: two dirty trees at one revision are two binaries, and two identities.
// If the binary could not be hashed, a value of this process alone, so a dirty
// build of unknown bytes reuses nothing another process persisted.
static char g_route_binary[80];

void model_route_set_build(const char *revision, bool dirty, const char *binary_sha256) {
    if (!dirty) g_route_binary[0] = 0;
    else if (binary_sha256 && *binary_sha256 && strlen(binary_sha256) < sizeof g_route_binary)
        snprintf(g_route_binary, sizeof g_route_binary, "%s", binary_sha256);
    else
        snprintf(g_route_binary, sizeof g_route_binary, "process-%llx-%llx", (unsigned long long)plat_pid_self(),
                 (unsigned long long)(plat_now() * 1e9));
    snprintf(g_route_revision, sizeof g_route_revision, "%s", revision ? revision : "");
    g_route_dirty = dirty;
}

void model_route_transition(model_t *m) { if (m) m->route_epoch++; }

uint64_t model_route_hash_count(void) { return g_route_hashes; }

// The facts the route identity hashes, as text: what a test and the PR's
// limits can read. Returns the length written (or wanted).
int model_route_text(const model_t *m, char *out, size_t cap) {
    route_facts r;
    memset(&r, 0, sizeof r);
    route_collect(m, &r);
    // the build is the profile and architecture (route_build), the compiler
    // that built this code and the source revision the receipt prints. R3.83:
    // and the CUDA arithmetic routes the instance runs (profile.gpu_route),
    // which a pin can change without any switch or detail token naming it
    // (moe-limb, the default for gemma-4's Q4_0 experts, under --gpu-route)
    const char *gr = m->gpu ? gpu_route_record(m) : NULL;
    return snprintf(out, cap, "%s|%s|%d/%d/%d/%d/%d|%s|%s|%s|%s|%s|%s|%s|%s%s%s|%s", r.backend ? r.backend : "",
                    r.device, r.gpu_layers, r.n_layer, r.moe_layers, r.moe_host, r.moe_hot,
                    r.kv ? r.kv : "", r.detail ? r.detail : "", r.build ? r.build : "",
                    r.codegen ? r.codegen : "", r.cpu_act ? r.cpu_act : "", r.weights,
                    __VERSION__, g_route_revision, g_route_dirty ? "+dirty:" : "", g_route_binary,
                    gr ? gr : "");
}

uint64_t model_route_hash(const model_t *m) {
    // load-time facts, kept: the device, the split, the switches and the
    // build do not change while the model lives, except by a transition
    if (m->route_known && m->route_gpu == m->gpu && m->route_layers == m->gpu_layers &&
        m->route_hash_epoch == m->route_epoch)
        return m->route_hash;
    g_route_hashes++;
    char text[1024];
    model_route_text(m, text, sizeof text);
    uint64_t h = route_fnv(0xcbf29ce484222325ull, text);
    // the switches, read live and in any order: XOR of each one's own hash
    uint64_t sw = 0;
    for (char **e = ROUTE_ENVIRON; e && *e; e++) {
        const char *eq = strchr(*e, '=');
        if (eq && runner_switch_counts(*e, (size_t)(eq - *e))) sw ^= route_fnv(0xcbf29ce484222325ull, *e);
    }
    h ^= sw; h *= 0x100000001b3ull;
    // a transition is a route change by definition: rows across it are of no
    // one route, even where the facts read back the same
    h ^= m->route_epoch; h *= 0x100000001b3ull;
    model_t *w = (model_t *)m;   // the cache only; the model is not changed
    w->route_hash = h;
    w->route_gpu = m->gpu;
    w->route_layers = m->gpu_layers;
    w->route_hash_epoch = m->route_epoch;
    w->route_known = true;
    return h;
}

enum { RP_SOLO, RP_BATCH, RP_KEEP, RP_MTP, RP_MICRO };
static const char *const route_path_name[MODEL_ROUTE_PATHS] = {
    "solo", "batch", "keep", "mtp", "micro" };

void model_route_note(model_t *m, int rows, const char *path) {
    if (!route_enabled()) return;
    route_facts r;
    route_collect(m, &r);
    char line[2560];
    snprintf(line, sizeof line,
             "route: backend=%s device=\"%s\" split=%d/%d experts_on_host=%d/%d "
             "moe_hot=%d rows=%d path=%s%s%s kv=%s weights=\"%s\" cpu_act=%s%s%s fallback=\"%s\" "
             "build=%s%s tuning=\"%s\"",
             r.backend, r.device, r.gpu_layers, r.n_layer, r.moe_host, r.moe_layers,
             r.moe_hot, rows, path, m->route_draft[0] ? " draft=" : "", m->route_draft,
             r.kv, r.weights, r.cpu_act, r.detail[0] ? " " : "", r.detail,
             m->route_fallback, r.build, r.codegen, r.tuning);
    uint64_t h = 1469598103934665603ull;
    for (const char *p = line; *p; p++) { h ^= (unsigned char)*p; h *= 1099511628211ull; }
    if (h == m->route_last) return;
    m->route_last = h;
    fprintf(stderr, "%s\n", line);
}

// After every forward that ran, on whatever backend it ended on (a device
// forward that failed has already moved this instance to the CPU, so the
// line says where the rows were computed, not where they were sent first):
// count the path and its widest row count for the record, and print the
// line when RUNNER_DEBUG_ROUTE asks. Two stores and a compare otherwise.
static void route_ran(model_t *m, int path, int rows) {
    m->route_runs[path]++;
    if (rows > m->route_rows[path]) m->route_rows[path] = rows;
    if (route_enabled()) model_route_note(m, rows, route_path_name[path]);
}

// a JSON string body for a device name or a reason (model.c links without
// json.c in the focused test binaries, so it escapes its own strings)
static void route_escape(const char *s, char *out, size_t cap) {
    size_t n = 0;
    for (; *s && n + 7 < cap; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { out[n++] = '\\'; out[n++] = (char)c; }
        else if (c < 0x20) n += (size_t)snprintf(out + n, cap - n, "\\u%04x", c);
        else out[n++] = (char)c;
    }
    out[n] = 0;
}

// The process's kernel counters, for the end-of-run record only (they move
// every forward, so the debug line leaves them out): tensor-core or simdgroup
// GEMM dispatches per weight type, and the counted special routes.
static int route_kernels(char *out, int cap) {
    int n = snprintf(out, (size_t)cap, "{\"gemm_by_type\":{");
    bool first = true;
    for (int t = 0; t < 64 && n < cap; t++) {
        unsigned long c = gpu_tc_dispatches_type(t);
        if (!c) continue;
        n += snprintf(out + n, (size_t)(cap - n), "%s\"%s\":%lu", first ? "" : ",",
                      ggml_type_name(t), c);
        first = false;
    }
    if (n < cap)
        n += snprintf(out + n, (size_t)(cap - n),
                      "},\"cuda_tc2\":%lu,\"cuda_tc2_reuse\":%lu,\"cuda_i8\":%lu,\"cuda_moe_twin\":%lu,\"cuda_splitk\":%lu,\"cuda_attn_tile\":%lu,"
                      "\"cuda_attn_tc\":%lu,\"cuda_attn_dec_gqa\":%lu,\"cuda_attn_dec_mla\":%lu,\"cuda_attn_tcw_mla\":%lu,\"cuda_kv_gather\":%lu,\"metal_fast_mv\":%lu,\"metal_mv2\":%lu,"
                      "\"metal_attn_coop\":%lu,\"metal_attn_tile\":%lu,\"metal_attn_gqa\":%lu,"
                      "\"cpu_dot_multi\":%lu}",
                      gpu_tc2_dispatches(), gpu_tc2_reused(), gpu_i8_dispatches(), gpu_moe_twin_tiles(), gpu_splitk_dispatches(),
                      gpu_attn_tiled_dispatches(),
                      gpu_attn_tc_dispatches(), gpu_attn_dec_gqa_dispatches(), gpu_attn_dec_mla_dispatches(),
                      gpu_attn_tcw_mla_dispatches(), gpu_kv_gather_tokens(),
                      gpu_mv_dispatches(), gpu_mv2_dispatches(),
                      gpu_attn_coop_dispatches(), gpu_attn_tile_dispatches(),
                      gpu_attn_gqa_dispatches(), vec_dot_multi_calls());
    return n;
}

// every path the run's forwards took, with how often and how wide
static void route_paths_json(const model_t *m, char *paths, size_t cap) {
    int pn = snprintf(paths, cap, "{");
    for (int p = 0, first = 1; p < MODEL_ROUTE_PATHS; p++) {
        if (!m->route_runs[p]) continue;
        pn += snprintf(paths + pn, cap - (size_t)pn,
                       "%s\"%s\":{\"forwards\":%u,\"rows_max\":%d}", first ? "" : ",",
                       route_path_name[p], m->route_runs[p], m->route_rows[p]);
        first = 0;
    }
    snprintf(paths + pn, cap - (size_t)pn, "}");
}

void model_score_route_json(const model_t *m, const char *model_json, char *out, int cap) {
    route_facts r;
    route_collect(m, &r);
    char paths[400];
    route_paths_json(m, paths, sizeof paths);
    snprintf(out, cap, "{\"model\":%s,\"paths\":%s,\"backend\":\"%s\",\"cpu_act\":\"%s\","
             "\"backend_detail\":\"%s\"}", model_json, paths, r.backend, r.cpu_act, r.detail);
}

void model_route_draft(model_t *m, const char *src, bool by_default) {
    snprintf(m->route_draft, sizeof m->route_draft, "%s%s", src ? src : "",
             src && by_default ? ":default" : "");
}

// R12.1b: on a canonical build (T3), the weight types this model multiplies
// whose dot product has no canonical-order kernel and runs the ISA-native one,
// comma-separated in type order ("Q4_K,Q6_K"; empty when every type is
// canonical). false on any other build, where nothing is claimed.
bool model_canon_gaps(const model_t *m, char *out, size_t cap) {
    if (cap) out[0] = 0;
    if (!vec_dot_canon_build() || cap < 16) return false;
    bool seen[64] = { false };
    for (uint64_t i = 0; i < m->gf.n_tensors; i++) {
        const gguf_tensor *t = &m->gf.tensors[i];
        if (t->n_dims == 2 && t->type < 64) seen[t->type] = true;
    }
    size_t n = 0;
    for (int t = 0; t < 64 && n + 12 < cap; t++) {
        if (!seen[t] || vec_dot_canonical(t)) continue;
        n += (size_t)snprintf(out + n, cap - n, "%s%s", n ? "," : "", ggml_type_name(t));
    }
    return true;
}

// the route's field for it: `,"canon_gaps":"..."` on a canonical build only
static void route_canon_gaps(const model_t *m, char *out, size_t cap) {
    char list[128];
    out[0] = 0;
    if (model_canon_gaps(m, list, sizeof list))
        snprintf(out, cap, ",\"canon_gaps\":\"%s\"", list);
}

void model_route_receipt_json(const model_t *m, char *out, int cap) {
    route_facts r;
    route_collect(m, &r);
    // The diagnostic detail names policy switches; a receipt must describe
    // actual arithmetic in this generation, including a later CPU fallback.
    char detail[384];
    snprintf(detail, sizeof detail, "%s", r.detail);
    char *tag = strstr(detail, " micro=tiles");
    if (tag) memmove(tag, tag + sizeof(" micro=tiles") - 1,
                     strlen(tag + sizeof(" micro=tiles") - 1) + 1);
    if (m->route_micro_tiles_seen) {
        size_t n = strlen(detail);
        snprintf(detail + n, sizeof detail - n, " micro=tiles");
    }
    // tc_types (R3.39.2): the weight types whose multi-column products this
    // route takes on the tensor cores, in type order. A policy, not a count:
    // the dispatch counters are process-wide across slots and a prefix-cache
    // hit skips prefill, so "what ran" cannot be pinned to one request; the
    // policy is fixed by the binary, the model and the switches, and it is
    // what --verify compares, so a later promotion shows up as a route change
    // and not only in the token replay. CUDA only, where the label lives.
    char tct[256] = "";
    if (!strcmp(r.backend, "cuda")) {
        bool seen[64] = { false };
        if (m->gpu) {
            for (uint64_t i = 0; i < m->gf.n_tensors; i++) {
                const gguf_tensor *t = &m->gf.tensors[i];
                if (t->n_dims == 2 && t->type < 64) seen[t->type] = true;
            }
        }
        size_t n = 0;
        n += (size_t)snprintf(tct, sizeof tct, ",\"tc_types\":\"");
        bool first = true;
        for (int t = 0; m->gpu && t < 64 && n < sizeof tct; t++) {
            if (!seen[t] || !gpu_tc_takes(m, t)) continue;
            n += (size_t)snprintf(tct + n, sizeof tct - n, "%s%s", first ? "" : ",", ggml_type_name(t));
            first = false;
        }
        if (n < sizeof tct) snprintf(tct + n, sizeof tct - n, "\"");
    }
    char gaps[160];
    route_canon_gaps(m, gaps, sizeof gaps);
    // R3.72: a tiled turn's decode schedule, whole or marked truncated
    char steps[16384] = "";
    if (m->route_micro_tiles_seen && m->micro_steps &&
        micro_sched_json(m->micro_steps, steps, (int)sizeof steps) < 0)
        snprintf(steps, sizeof steps, ",\"micro_steps_truncated\":true");
    int n = snprintf(out, cap, "{\"backend\":\"%s\",\"cpu_act\":\"%s\",\"backend_detail\":\"%s\"%s%s%s%s}",
                     r.backend, r.cpu_act, detail, m->route_micro_tiles_seen ? ",\"micro\":\"tiles\"" : "",
                     steps, tct, gaps);
    if (steps[0] && (n < 0 || n >= cap))   // the list did not fit the caller's room
        snprintf(out, cap, "{\"backend\":\"%s\",\"cpu_act\":\"%s\",\"backend_detail\":\"%s\",\"micro\":\"tiles\","
                 "\"micro_steps_truncated\":true%s%s}", r.backend, r.cpu_act, detail, tct, gaps);
}

void model_route_json(const model_t *m, char *out, int cap) {
    route_facts r;
    route_collect(m, &r);
    char dev[260], why[2 * sizeof m->route_fallback + 8], wts[200], tun[1100], cc[200], kern[1024], paths[400];
    route_escape(r.device, dev, sizeof dev);
    route_escape(m->route_fallback, why, sizeof why);
    route_escape(r.weights, wts, sizeof wts);
    route_escape(r.tuning, tun, sizeof tun);
    route_escape(__VERSION__, cc, sizeof cc);
    route_kernels(kern, sizeof kern);
    route_paths_json(m, paths, sizeof paths);
    char gaps[160];
    route_canon_gaps(m, gaps, sizeof gaps);
    // R3.68: the KV rows the device maps, where it grows them with the context
    char kvr[96] = "";
    int kv_mapped = 0, kv_step = 0;
    if (m->gpu && gpu_kv_rows(m, &kv_mapped, &kv_step))
        snprintf(kvr, sizeof kvr, ",\"kv_rows\":{\"mapped\":%d,\"of\":%d,\"step\":%d}",
                 kv_mapped, m->n_ctx, kv_step);
    snprintf(out, cap,
             "{\"backend\":\"%s\",\"device\":\"%s\",\"gpu_layers\":%d,\"layers\":%d,"
             "\"experts_on_host\":%d,\"moe_layers\":%d,\"moe_hot\":%d,\"paths\":%s,"
             "\"kv\":\"%s\",\"weights\":\"%s\",\"cpu_act\":\"%s\",\"backend_detail\":\"%s\","
             "\"kernels\":%s,\"fallback\":\"%s\",\"build\":\"%s\",\"codegen\":\"%s\","
             "\"compiler\":\"%s\",\"tuning\":\"%s\"%s%s}",
             r.backend, dev, r.gpu_layers, r.n_layer, r.moe_host, r.moe_layers, r.moe_hot,
             paths,
             r.kv, wts, r.cpu_act, r.detail, kern, why, r.build,
             r.codegen[0] == '+' ? r.codegen + 1 : r.codegen, cc, tun, kvr, gaps);
}

void model_debug_time_report(void) {
    if (!dbg_time_on()) return;
    double tot = 0; for (int k = 0; k < DT_N; k++) tot += dt_acc[k];
    fprintf(stderr, "TIME total %.3f s over the run\n", tot);
    bool dev = false;
    for (int k = 0; k < DT_N; k++) dev |= dt_dev[k] > 0;
    for (int k = 0; k < DT_N; k++)
        if (dt_acc[k] > 0) {
            fprintf(stderr, "TIME %-14s %8.3f s  %5.1f%%", dt_names[k], dt_acc[k], 100.0 * dt_acc[k] / tot);
            if (dev) fprintf(stderr, "  (device %.3f s, host %.3f s)", dt_dev[k], dt_acc[k] - dt_dev[k]);
            fputc('\n', stderr);
            if (k == DT_ATTN && dt_attn_core > 0)
                fprintf(stderr, "TIME   %-12s %8.3f s  %5.1f%%  (inside attention: scores, softmax, values)\n",
                        "attn core", dt_attn_core, 100.0 * dt_attn_core / tot);
        }
    for (int k = 0; k < 2; k++)
        if (dt_fwd_n[k]) fprintf(stderr, "TIME forward %s: %ld passes, %ld rows, %8.3f s (%.1f ms/pass)\n",
                                 k ? "batch" : "1-row", dt_fwd_n[k], dt_fwd_rows[k], dt_fwd_t[k], 1e3 * dt_fwd_t[k] / dt_fwd_n[k]);
    if (dt_mtp_n) fprintf(stderr, "TIME mtp head: %ld runs, %ld rows, %8.3f s (%.1f ms/run)\n",
                          dt_mtp_n, dt_mtp_rows, dt_mtp_t, 1e3 * dt_mtp_t / dt_mtp_n);
}

static int dbg_act_pass = 0; // forward passes seen so far

// Is the pass currently running the one RUNNER_DEBUG_ACT selected? The layer
// loop keeps this in a local; helpers called from inside it need to ask.
static bool dbg_act_now(void) {
    return dbg_act_mode() && dbg_act_pass == dbg_act_mode();
}

static void dbg_stat(const char *tag, int layer, const float *v, size_t n) {
    float mn = FLT_MAX, mx = -FLT_MAX, absmx = 0;
    double sum = 0;
    size_t n_inf = 0, n_nan = 0, n_zero = 0;
    for (size_t i = 0; i < n; i++) {
        float x = v[i];
        if (x != x) { n_nan++; continue; }
        if (x > 3.0e38f || x < -3.0e38f) { n_inf++; continue; }
        if (x == 0.0f) n_zero++;
        if (x < mn) mn = x;
        if (x > mx) mx = x;
        float a = x < 0 ? -x : x;
        if (a > absmx) absmx = a;
        sum += x;
    }
    size_t good = n - n_inf - n_nan;
    fprintf(stderr, "ACT L%-3d %-16s n=%-7zu min=%+.4g max=%+.4g mean=%+.4g absmax=%.4g inf=%zu nan=%zu zero=%zu sum=%+.6f",
            layer, tag, n, good ? mn : 0.0f, good ? mx : 0.0f,
            good ? sum / (double)good : 0.0, absmx, n_inf, n_nan, n_zero, sum);
    // First and last three values in llama.cpp's eval-callback layout, so a
    // trace from either engine can be diffed row by row without reformatting.
    if (n >= 6)
        fprintf(stderr, " [%+.4f %+.4f %+.4f ... %+.4f %+.4f %+.4f]",
                v[0], v[1], v[2], v[n - 3], v[n - 2], v[n - 1]);
    fprintf(stderr, "\n");
}

// same, over an f16 buffer already written to the KV cache
static void dbg_stat_f16(const char *tag, int layer, const f16_t *v, size_t n) {
    float absmx = 0;
    size_t n_inf = 0, n_nan = 0;
    for (size_t i = 0; i < n; i++) {
        float x = f16_load(v + i);
        if (x != x) { n_nan++; continue; }
        if (x > 3.0e38f || x < -3.0e38f) { n_inf++; continue; }
        float a = x < 0 ? -x : x;
        if (a > absmx) absmx = a;
    }
    fprintf(stderr, "ACT L%-3d %-16s n=%-7zu absmax=%.4g inf=%zu nan=%zu (f16 cache)\n",
            layer, tag, n, absmx, n_inf, n_nan);
}

// ------------------------------------------------------ MoE routing trace
// RUNNER_MOE_TRACE=path appends one JSONL record per routed token per MoE
// layer: {"pos":N,"layer":L,"experts":[...],"gates":[...]}. Off by default;
// zero cost when unset (one cached getenv + a cached FILE*, same shape as
// dbg_act_mode above). The CUDA paths write theirs through
// model_moe_trace_route, norms included.
// RUNNER_REPLAY_DIFFS=path (R22.11; the check of each place a run would choose
// otherwise, the reference's choices before it): under RUNNER_MOE_REPLAY or
// RUNNER_QSA_REPLAY, one JSONL line for every routing or group selection the
// replay changed from this run's own choice, written before the pin is
// applied: {"kind":"experts"|"groups","pos","layer","own_only":[...],
// "imposed_only":[...], ...} with this run's own values at its cut (experts:
// "own_logprob" of each id in either list and "own_cut", the log-probability
// of its last kept and first dropped expert; groups: "own_score" of each group
// in either list, "own_last_kept" and "own_gap"). The reference's side of a
// near-tie comes from its own gap traces. Off by default.
static FILE *replay_diffs_file(void) {
    static plat_env_file f;
    return plat_env_file_get(&f, "RUNNER_REPLAY_DIFFS");
}
static pthread_mutex_t g_diffs_mu = PTHREAD_MUTEX_INITIALIZER;

static FILE *moe_trace_file(void) {
    static plat_env_file f;   // any slot may ask first (compat.h)
    return plat_env_file_get(&f, "RUNNER_MOE_TRACE");
}

// `norms` is the L2 norm of each selected expert's own FFN output (after its
// down-projection + bias, before the routing weight scales and sums it) —
// NULL is written as an empty array, so an older consumer parsing only
// "experts"/"gates" is unaffected by the new field (JC-R3 saliency: gate
// mass alone ranks experts by how often/hard they're picked; gate x norm
// also weighs how much each pick actually moved the residual stream).
static void moe_trace_emit(int pos, int layer, const int *sel, const float *selw,
                           const float *norms, int used) {
    FILE *fp = moe_trace_file();
    if (!fp) return;
    fprintf(fp, "{\"pos\":%d,\"layer\":%d,\"experts\":[", pos, layer);
    for (int t = 0; t < used; t++) fprintf(fp, "%s%d", t ? "," : "", sel[t]);
    // a NaN router's gates are null, so the line parses (R6.68.115); the
    // experts stay as picked, and RUNNER_MOE_REPLAY reads only those
    char nb[32];
    fprintf(fp, "],\"gates\":[");
    for (int t = 0; t < used; t++) fprintf(fp, "%s%s", t ? "," : "", json_numg(nb, 6, selw[t]));
    fprintf(fp, "],\"norms\":[");
    if (norms)
        for (int t = 0; t < used; t++)
            fprintf(fp, "%s%s", t ? "," : "", json_numg(nb, 6, norms[t]));
    fprintf(fp, "]}\n");
    fflush(fp);   // durable across a killed server: --serve traces run for the
                   // process's whole lifetime, not to a matching fclose
}

// ------------------------------------------------------ activation trace (R4.11)
// RUNNER_ACT_TRACE=path with RUNNER_ACT_TRACE_POS=p[,p...] (required, at most
// ACT_TRACE_POS_MAX positions) appends one JSONL record per traced point of
// each listed position, in forward order:
//   {"v":1,"pass":K,"pos":P,"layer":L,"point":"embd","n":D,"hash":"...","l2":X}
// pass is the forward call (1-based) that wrote the record. embd (layer -1)
// is the residual after the embedding, mixer the residual after layer L's
// mixer branch was added (none on a block without a mixer or on
// hyper-connections), resid the residual after layer L, logits (layer
// n_layer) the head's output for the last row of a forward, and route a MoE
// layer's selection ("experts", "gates"; no hash). hash is FNV-1a 64 over the
// row's float32 bytes (little-endian, bit-exact: equal hashes mean equal
// rows), l2 its norm. RUNNER_ACT_TRACE_VALUES=1 adds "values", the row
// itself, which a comparison across runtimes needs (hashes only say equal or
// not). The trace sees the host forward: layers a GPU runs write nothing, so
// trace with --gpu off. One sequence: a served run with several, or a
// re-prefill, records a position again under a later pass. Off by default,
// one cached getenv when unset; scripts/act-trace-diff.py reads two traces
// and names the first point where they part (R4.11, RO-7).
#define ACT_TRACE_POS_MAX 64
static struct {
    _Atomic bool tried;
    bool on, values;
    int pos[ACT_TRACE_POS_MAX], n_pos;
    _Atomic int pass;
    _Atomic unsigned long written;
} g_act;
static pthread_mutex_t g_act_mu = PTHREAD_MUTEX_INITIALIZER;

static FILE *act_trace_file(void) {
    static plat_env_file f;
    return plat_env_file_get(&f, "RUNNER_ACT_TRACE");
}

static void act_trace_report(void) {
    fprintf(stderr, "act-trace: %lu records%s\n", (unsigned long)g_act.written,
            g_act.written ? "" : " (no listed position reached the host forward; "
            "a GPU forward writes none, trace with --gpu off)");
}

static void act_trace_load(void) {
    pthread_mutex_lock(&g_act_mu);
    if (g_act.tried) { pthread_mutex_unlock(&g_act_mu); return; }
    if (act_trace_file()) {
        const char *s = getenv("RUNNER_ACT_TRACE_POS");
        int n = 0;
        bool ok = s && *s;
        while (ok && *s) {
            char *end;
            long p = strtol(s, &end, 10);
            if (end == s || p < 0 || p > INT_MAX || n == ACT_TRACE_POS_MAX ||
                (*end && *end != ',')) { ok = false; break; }
            g_act.pos[n++] = (int)p;
            s = *end ? end + 1 : end;
        }
        if (!ok || !n) {
            fprintf(stderr, "error: RUNNER_ACT_TRACE needs RUNNER_ACT_TRACE_POS, a "
                    "comma-separated list of 1 to %d token positions\n", ACT_TRACE_POS_MAX);
            exit(1);
        }
        g_act.n_pos = n;
        const char *v = getenv("RUNNER_ACT_TRACE_VALUES");
        g_act.values = v && *v && strcmp(v, "0") != 0;
        g_act.on = true;
        atexit(act_trace_report);
    }
    g_act.tried = true;
    pthread_mutex_unlock(&g_act_mu);
}

static bool act_trace_pos(int pos) {
    if (!g_act.tried) act_trace_load();
    if (!g_act.on) return false;
    for (int i = 0; i < g_act.n_pos; i++)
        if (g_act.pos[i] == pos) return true;
    return false;
}

static void act_trace_head(FILE *fp, int pos, int layer, const char *point) {
    fprintf(fp, "{\"v\":1,\"pass\":%d,\"pos\":%d,\"layer\":%d,\"point\":\"%s\"",
            (int)g_act.pass, pos, layer, point);
}

// rows [0, n) of a forward starting at pos, row stride `stride` floats, `dim`
// traced: one record per listed position among them
static void act_trace_rows(int pos, int n, int layer, const char *point,
                           const float *rows, size_t stride, int dim) {
    if (!g_act.tried) act_trace_load();
    if (!g_act.on) return;
    for (int b = 0; b < n; b++) {
        if (!act_trace_pos(pos + b)) continue;
        const float *v = rows + (size_t)b * stride;
        uint64_t h = 0xcbf29ce484222325ull;
        double ss = 0;
        for (int i = 0; i < dim; i++) {
            uint32_t bits;
            memcpy(&bits, v + i, 4);
            for (int k = 0; k < 4; k++) { h ^= (bits >> (8 * k)) & 0xffu; h *= 0x100000001b3ull; }
            ss += (double)v[i] * v[i];
        }
        pthread_mutex_lock(&g_act_mu);
        FILE *fp = act_trace_file();
        act_trace_head(fp, pos + b, layer, point);
        // a row that is not finite (what this trace localizes) writes null
        // for its norm and those values; the hash is still its bytes
        char nb[32];
        fprintf(fp, ",\"n\":%d,\"hash\":\"%016llx\",\"l2\":%s", dim,
                (unsigned long long)h, json_numg(nb, 9, sqrt(ss)));
        if (g_act.values) {
            fputs(",\"values\":[", fp);
            for (int i = 0; i < dim; i++) fprintf(fp, "%s%s", i ? "," : "", json_numg(nb, 9, v[i]));
            fputc(']', fp);
        }
        fputs("}\n", fp);
        fflush(fp);
        g_act.written++;
        pthread_mutex_unlock(&g_act_mu);
    }
}

static void act_trace_route(int pos, int layer, const int *sel, const float *selw, int used) {
    if (!act_trace_pos(pos)) return;
    pthread_mutex_lock(&g_act_mu);
    FILE *fp = act_trace_file();
    act_trace_head(fp, pos, layer, "route");
    fputs(",\"experts\":[", fp);
    for (int t = 0; t < used; t++) fprintf(fp, "%s%d", t ? "," : "", sel[t]);
    fputs("],\"gates\":[", fp);
    char nb[32];
    for (int t = 0; t < used; t++) fprintf(fp, "%s%s", t ? "," : "", json_numg(nb, 9, selw[t]));
    fputs("]}\n", fp);
    fflush(fp);
    g_act.written++;
    pthread_mutex_unlock(&g_act_mu);
}

// ------------------------------------------------------ MoE routing replay
// RUNNER_MOE_REPLAY=path (R3.21.2): a measurement switch, off by default.
// It reads a RUNNER_MOE_TRACE file written by an earlier run and makes the
// CPU routers (moe_route, gemma_route) choose, at each recorded (position,
// layer), the experts that run chose. Only the CHOICE is pinned: the routing
// weights are this run's own router probabilities for those experts,
// normalised as always, so two builds or two kernels compared under one
// replay differ by their arithmetic and never by a discrete routing flip.
// A position or layer the trace does not hold routes as usual. At exit it
// says how many routings it forced and how many of those differed from what
// this run would have chosen (the flips the pin removed). The CUDA and Metal
// routers pin through model_moe_replay_table (k_moe_route_replay, the same
// choice and counters).
#define ROUTE_USED_MAX 64   // experts a token uses; every admitted family is under it
typedef struct { int pos, layer, n; int ids[ROUTE_USED_MAX]; } route_rec;
// R22.11: per layer, the routings forced and how many of those forced another
// expert SET than this run's own choice (the counts above are per expert slot,
// so a set chosen in another order counts there too); the CPU routers only
#define ROUTE_LAYERS_MAX 512
static struct {
    _Atomic bool tried;
    bool on;
    route_rec *r;
    size_t n;
    _Atomic unsigned long forced, differed, missing;
    _Atomic unsigned long l_forced[ROUTE_LAYERS_MAX], l_differed[ROUTE_LAYERS_MAX],
                          l_swapped[ROUTE_LAYERS_MAX];
} g_replay;
static pthread_mutex_t g_replay_mu = PTHREAD_MUTEX_INITIALIZER;

static int route_rec_cmp(const void *a, const void *b) {
    const route_rec *x = a, *y = b;
    return x->pos != y->pos ? (x->pos < y->pos ? -1 : 1)
         : x->layer != y->layer ? (x->layer < y->layer ? -1 : 1) : 0;
}

static void route_replay_report(void) {
    fprintf(stderr, "moe-replay: %lu routings forced from the trace, %lu of them "
            "differed from this run's own choice; %lu (position, layer) pairs "
            "were not in the trace and routed as usual\n",
            (unsigned long)g_replay.forced, (unsigned long)g_replay.differed,
            (unsigned long)g_replay.missing);
    for (int l = 0; l < ROUTE_LAYERS_MAX; l++)
        if (g_replay.l_forced[l])
            fprintf(stderr, "moe-replay: layer %d: %lu routings forced, %lu of them another "
                    "expert set than this run's own (%lu experts swapped)\n", l,
                    (unsigned long)g_replay.l_forced[l], (unsigned long)g_replay.l_differed[l],
                    (unsigned long)g_replay.l_swapped[l]);
}

// One forced routing's per-layer count: this run's own choice made as the
// CPU routers make it (`used` rounds of the largest score, a tie to the lowest
// index) against the forced set, compared as sets.
// the position a forced routing belongs to, for its RUNNER_REPLAY_DIFFS line:
// set by route_replay_ids, read by the router it feeds on the same thread
static _Thread_local int g_route_pos = -1;

static void route_replay_note(int layer, const float *scores, int ne, int used,
                              const int *forced) {
    if (layer < 0 || layer >= ROUTE_LAYERS_MAX || ne <= 0 || ne > 4096 || used > ROUTE_USED_MAX) return;
    uint8_t taken[4096];
    memset(taken, 0, (size_t)ne);
    for (int t = 0; t < used; t++) {
        int best = -1;
        for (int e = 0; e < ne; e++)
            if (!taken[e] && (best < 0 || scores[e] > scores[best])) best = e;
        if (best >= 0) taken[best] = 1;
    }
    int same = 0;
    for (int t = 0; t < used; t++) same += forced[t] >= 0 && forced[t] < ne && taken[forced[t]];
    g_replay.l_forced[layer]++;
    if (same != used) {
        g_replay.l_differed[layer]++;
        g_replay.l_swapped[layer] += (unsigned long)(used - same);
        FILE *fp = replay_diffs_file();
        if (fp) {
            // the own cut: the smallest kept and the largest dropped score
            int lk = -1, fd = -1;
            for (int e = 0; e < ne; e++) {
                if (taken[e] && (lk < 0 || scores[e] < scores[lk])) lk = e;
                if (!taken[e] && (fd < 0 || scores[e] > scores[fd])) fd = e;
            }
            uint8_t imp[4096];
            memset(imp, 0, (size_t)ne);
            for (int t = 0; t < used; t++) if (forced[t] >= 0 && forced[t] < ne) imp[forced[t]] = 1;
            char nb[32];
            pthread_mutex_lock(&g_diffs_mu);
            fprintf(fp, "{\"kind\":\"experts\",\"pos\":%d,\"layer\":%d,\"own_only\":[", g_route_pos, layer);
            int k = 0;
            for (int e = 0; e < ne; e++) if (taken[e] && !imp[e]) fprintf(fp, "%s%d", k++ ? "," : "", e);
            fprintf(fp, "],\"imposed_only\":[");
            k = 0;
            for (int e = 0; e < ne; e++) if (imp[e] && !taken[e]) fprintf(fp, "%s%d", k++ ? "," : "", e);
            fprintf(fp, "],\"own_logprob\":{");
            k = 0;
            for (int e = 0; e < ne; e++)
                if (taken[e] != imp[e])
                    fprintf(fp, "%s\"%d\":%s", k++ ? "," : "", e,
                            json_numg(nb, 9, scores[e] > 0 ? log((double)scores[e]) : -1e300));
            fprintf(fp, "},\"own_cut\":[%s,", json_numg(nb, 9, lk >= 0 && scores[lk] > 0 ? log((double)scores[lk]) : -1e300));
            fprintf(fp, "%s]}\n", json_numg(nb, 9, fd >= 0 && scores[fd] > 0 ? log((double)scores[fd]) : -1e300));
            fflush(fp);
            pthread_mutex_unlock(&g_diffs_mu);
        }
    }
}

// The value after "key": in one JSON line, past any whitespace, or NULL.
static const char *route_rec_value(const char *line, const char *key) {
    char q[24];
    snprintf(q, sizeof q, "\"%s\"", key);
    const char *v = strstr(line, q);
    if (!v) return NULL;
    v += strlen(q);
    while (*v == ' ' || *v == '\t') v++;
    if (*v++ != ':') return NULL;
    while (*v == ' ' || *v == '\t') v++;
    return v;
}

// One trace line: moe_trace_emit's own, or the same record rewritten by any
// JSON writer (whitespace between tokens is allowed).
static bool route_rec_parse(const char *line, route_rec *r) {
    const char *p = route_rec_value(line, "pos"), *l = route_rec_value(line, "layer"),
               *e = route_rec_value(line, "experts");
    if (!p || !l || !e || *e != '[' || sscanf(p, "%d", &r->pos) != 1 ||
        sscanf(l, "%d", &r->layer) != 1)
        return false;
    e++;
    r->n = 0;
    while (*e == ' ' || *e == '\t') e++;
    while (*e && *e != ']') {
        char *end;
        long v = strtol(e, &end, 10);
        if (end == e || r->n >= ROUTE_USED_MAX || v < 0) return false;
        r->ids[r->n++] = (int)v;
        while (*end == ' ' || *end == '\t') end++;
        e = *end == ',' ? end + 1 : end;
    }
    return *e == ']' && r->n > 0;
}

static void route_replay_load(void) {
    pthread_mutex_lock(&g_replay_mu);
    if (g_replay.tried) { pthread_mutex_unlock(&g_replay_mu); return; }
    const char *path = getenv("RUNNER_MOE_REPLAY");
    if (path && *path) {
        FILE *f = plat_fopen(path, "r");
        if (!f) {
            fprintf(stderr, "error: RUNNER_MOE_REPLAY=%s cannot be opened\n", path);
            exit(1);
        }
        char line[8192];
        size_t cap = 0, bad = 0;
        while (fgets(line, sizeof line, f)) {
            route_rec r;
            if (!route_rec_parse(line, &r)) { bad++; continue; }
            if (g_replay.n == cap) {
                cap = cap ? 2 * cap : 4096;
                route_rec *nr = realloc(g_replay.r, cap * sizeof *nr);
                if (!nr) { fprintf(stderr, "error: out of memory reading %s\n", path); exit(1); }
                g_replay.r = nr;
            }
            g_replay.r[g_replay.n++] = r;
        }
        fclose(f);
        if (bad || !g_replay.n) {
            fprintf(stderr, "error: RUNNER_MOE_REPLAY=%s: %zu lines are not "
                    "RUNNER_MOE_TRACE records%s\n", path, bad,
                    g_replay.n ? "" : " and none is");
            exit(1);
        }
        qsort(g_replay.r, g_replay.n, sizeof *g_replay.r, route_rec_cmp);
        // a served run with several sequences, or a re-prefill, records a
        // (pos, layer) more than once; the lookup would pick one at random
        size_t dup = 0;
        for (size_t i = 1; i < g_replay.n; i++)
            dup += route_rec_cmp(&g_replay.r[i - 1], &g_replay.r[i]) == 0;
        if (dup) {
            fprintf(stderr, "error: RUNNER_MOE_REPLAY=%s: %zu duplicate (pos, layer) "
                    "pairs; a replay trace comes from one sequence\n", path, dup);
            exit(1);
        }
        g_replay.on = true;
        atexit(route_replay_report);
        fprintf(stderr, "moe-replay: routing pinned to %s (%zu position x layer "
                "records); CPU, CUDA and Metal routers\n", path, g_replay.n);
    }
    g_replay.tried = true;
    pthread_mutex_unlock(&g_replay_mu);
}

// The recorded experts for (pos, layer), or NULL. A record with another
// expert count than the model's is a trace of another model: refused.
static const int *route_replay_ids(int pos, int layer, int used) {
    g_route_pos = pos;
    if (!g_replay.tried) route_replay_load();
    if (!g_replay.on || pos < 0) return NULL;
    route_rec key = { .pos = pos, .layer = layer };
    const route_rec *r = bsearch(&key, g_replay.r, g_replay.n, sizeof key, route_rec_cmp);
    if (!r) { g_replay.missing++; return NULL; }
    if (r->n != used) {
        fprintf(stderr, "error: RUNNER_MOE_REPLAY holds %d experts at position %d "
                "layer %d; this model routes %d\n", r->n, pos, layer, used);
        exit(1);
    }
    return r->ids;
}

bool model_moe_replay_on(void) {
    if (!g_replay.tried) route_replay_load();
    return g_replay.on;
}

int *model_moe_replay_table(int n_layer, int used, int *npos) {
    if (!model_moe_replay_on()) return NULL;
    int np = 0;
    for (size_t i = 0; i < g_replay.n; i++) {
        const route_rec *r = &g_replay.r[i];
        if (r->layer < 0 || r->layer >= n_layer || r->n != used) {
            fprintf(stderr, "error: RUNNER_MOE_REPLAY holds %d experts at position %d "
                    "layer %d; this model routes %d over %d layers\n",
                    r->n, r->pos, r->layer, used, n_layer);
            exit(1);
        }
        if (r->pos >= np) np = r->pos + 1;
    }
    size_t cells = (size_t)np * n_layer * used;
    int *tab = malloc(sizeof(int) * (cells ? cells : 1));
    if (!tab) return NULL;
    for (size_t c = 0; c < cells; c++) tab[c] = -1;
    for (size_t i = 0; i < g_replay.n; i++) {
        const route_rec *r = &g_replay.r[i];
        if (r->pos < 0) continue;
        memcpy(tab + ((size_t)r->pos * n_layer + r->layer) * used, r->ids,
               sizeof(int) * (size_t)used);
    }
    *npos = np;
    return tab;
}

const int *model_moe_replay_ids(int pos, int layer, int used) {
    return route_replay_ids(pos, layer, used);
}

void model_moe_replay_count(unsigned long forced, unsigned long differed,
                            unsigned long missing) {
    g_replay.forced += forced;
    g_replay.differed += differed;
    g_replay.missing += missing;
}

// test-gpu-identity's routing pin (R3.25.1): RUNNER_MOE_REPLAY's choice and
// counters, fed from the routings an earlier run in this process recorded in
// memory instead of from a trace file. Recording sees the CPU routers at a
// forward's own positions (moe_route and gemma_route; the probes and the
// training backward are not routings of the forward).
static struct { bool on; route_rec *r; size_t n, cap; } g_pin;

static void route_pin_note(int pos, int layer, const int *sel, int used) {
    if (!g_pin.on || used > ROUTE_USED_MAX) return;
    pthread_mutex_lock(&g_replay_mu);
    if (g_pin.n == g_pin.cap) {
        size_t cap = g_pin.cap ? 2 * g_pin.cap : 4096;
        route_rec *nr = realloc(g_pin.r, cap * sizeof *nr);
        if (!nr) { fprintf(stderr, "error: out of memory recording the routing pin\n"); exit(1); }
        g_pin.r = nr;
        g_pin.cap = cap;
    }
    route_rec *r = &g_pin.r[g_pin.n++];
    r->pos = pos;
    r->layer = layer;
    r->n = used;
    memcpy(r->ids, sel, sizeof(int) * (size_t)used);
    pthread_mutex_unlock(&g_replay_mu);
}

void model_moe_pin_record(bool on) {
    pthread_mutex_lock(&g_replay_mu);
    if (on) g_pin.n = 0;
    g_pin.on = on;
    pthread_mutex_unlock(&g_replay_mu);
}

size_t model_moe_pin_replay(bool on, const char **why) {
    if (!g_replay.tried) route_replay_load();
    pthread_mutex_lock(&g_replay_mu);
    size_t n = 0;
    const char *cause = NULL;
    if (!on) {
        if (g_replay.on && g_replay.r == g_pin.r) {
            g_replay.on = false;
            g_replay.r = NULL;
            g_replay.n = 0;
        }
    } else if (g_replay.on) {   // a RUNNER_MOE_REPLAY file keeps its own
        cause = g_replay.r == g_pin.r ? "the pin is already installed"
              : "RUNNER_MOE_REPLAY is set; unset it for this gate";
    } else if (!g_pin.n) {
        cause = "the CPU run recorded no routing";
    } else {
        g_pin.on = false;
        qsort(g_pin.r, g_pin.n, sizeof *g_pin.r, route_rec_cmp);
        size_t dup = 0;
        for (size_t i = 1; i < g_pin.n; i++)
            dup += route_rec_cmp(&g_pin.r[i - 1], &g_pin.r[i]) == 0;
        if (!dup) {
            g_replay.r = g_pin.r;
            g_replay.n = n = g_pin.n;
            g_replay.forced = g_replay.differed = g_replay.missing = 0;
            for (int l = 0; l < ROUTE_LAYERS_MAX; l++)
                g_replay.l_forced[l] = g_replay.l_differed[l] = g_replay.l_swapped[l] = 0;
            g_replay.on = true;
        } else {
            cause = "a duplicate (position, layer) in the CPU run's routing";
        }
    }
    pthread_mutex_unlock(&g_replay_mu);
    if (why) *why = cause;
    return n;
}

void model_moe_pin_counts(unsigned long *forced, unsigned long *differed,
                          unsigned long *missing) {
    *forced = g_replay.forced;
    *differed = g_replay.differed;
    *missing = g_replay.missing;
}

bool model_moe_trace_on(void) {
    return moe_trace_file() != NULL;
}

// ------------------------------------------------------ QSA trace and replay (R22.11)
// The Qwen4 sparse attention's group selection (attn_qsa), seen and pinned the
// way RUNNER_MOE_TRACE and RUNNER_MOE_REPLAY see and pin the routing, in the
// layout of the reference driver (scripts/qwen4-reference.py, its trace files)
// so one script compares the two sides:
//   groups-LL.i32     a row a position of budget / ratio little-endian int32
//                     group ids: the complete groups the row attends,
//                     ascending, -1 after the last (order within a row carries
//                     no meaning; the driver's is the publisher's top-k order)
//   group-gap-LL.f32  a float32 a position: the last kept minus the first
//                     dropped eligible group score of this run's own ranking,
//                     NaN where no eligible group was dropped
//   group-cut-LL.f32  a float32 a position: this run's own cut, the budget-th
//                     largest group score (qsa_cut), NaN where nothing was
//                     dropped; Runner's own file, the driver writes none
//                     (R22.11 PR 3b: a gap read in units of its cut's ulp)
//   q-LL.f32          heads * dim float32 a position: the row's index query
//                     as the scores read it (normed, roped); Runner's own
//   group-keys-LL.f32 dim float32 a group, at the group's offset: its key as
//                     the scores read it (the mean of its raw keys, normed,
//                     roped); Runner's own. With q-LL.f32 these are the
//                     scores' whole input, so a device kernel can be held to
//                     the CPU's function on identical inputs (R22.11 PR 3c)
// LL is the layer index, two digits. A row is written at its position's
// offset, so one sequence from position 0 gives the driver's layout; a served
// run with several sequences overwrites rows. Both are off by default and cost
// one cached getenv when unset. The trace sees the host forward (--gpu off).
//
// RUNNER_QSA_TRACE=dir writes those two files for every layer with an
// indexer, created at the first row this process writes.
//
// RUNNER_QSA_REPLAY=dir reads groups-LL.i32 files of that layout (the
// driver's, or an earlier RUNNER_QSA_TRACE) and makes every sparse row attend
// the recorded groups in place of its own choice: a measurement switch, so two
// runs compared under one replay differ by their arithmetic and never by a
// selection flip. Only a row with more complete groups than the budget selects
// anything (the others attend their whole causal span) and only those are
// counted. At exit it says, per layer, how many selections it imposed, how many
// of those differed from this run's own choice, how many groups that swapped,
// and how many sparse rows found no recorded row and kept their own. An
// imposed count of 0 is a replay that did nothing.
#define QSA_LAYERS_MAX 512
static struct {
    _Atomic bool tried;
    bool on;
    char dir[4096];
    FILE *f[QSA_LAYERS_MAX];
    long rows[QSA_LAYERS_MAX];
    _Atomic unsigned long imposed[QSA_LAYERS_MAX], differed[QSA_LAYERS_MAX],
                          swapped[QSA_LAYERS_MAX], missing[QSA_LAYERS_MAX];
} g_qsa_replay;
static struct {
    _Atomic bool tried;
    bool on;
    char dir[4096];
    FILE *groups[QSA_LAYERS_MAX], *gap[QSA_LAYERS_MAX], *cut[QSA_LAYERS_MAX];
    FILE *q[QSA_LAYERS_MAX], *keys[QSA_LAYERS_MAX];   // R22.11 PR 3c: the scores' own inputs
} g_qsa_trace;
static pthread_mutex_t g_qsa_mu = PTHREAD_MUTEX_INITIALIZER;

static void qsa_replay_report(void) {
    unsigned long ti = 0, td = 0, ts = 0, tm = 0;
    for (int l = 0; l < QSA_LAYERS_MAX; l++) {
        unsigned long i = g_qsa_replay.imposed[l], d = g_qsa_replay.differed[l],
                      sw = g_qsa_replay.swapped[l], mi = g_qsa_replay.missing[l];
        if (!g_qsa_replay.f[l] && !i && !mi) continue;
        fprintf(stderr, "qsa-replay: layer %d: %lu selections imposed, %lu of them differed "
                "from this run's own (%lu groups swapped); %lu sparse rows had no recorded "
                "row\n", l, i, d, sw, mi);
        ti += i; td += d; ts += sw; tm += mi;
    }
    fprintf(stderr, "qsa-replay: %lu selections imposed in all, %lu of them differed (%lu "
            "groups swapped); %lu sparse rows had no recorded row\n", ti, td, ts, tm);
}

static bool qsa_replay_on(void) {
    if (g_qsa_replay.tried) return g_qsa_replay.on;
    pthread_mutex_lock(&g_qsa_mu);
    if (!g_qsa_replay.tried) {
        const char *dir = getenv("RUNNER_QSA_REPLAY");
        if (dir && *dir) {
            if (strlen(dir) + 32 > sizeof g_qsa_replay.dir) {
                fprintf(stderr, "error: RUNNER_QSA_REPLAY: the path is too long\n");
                exit(1);
            }
            snprintf(g_qsa_replay.dir, sizeof g_qsa_replay.dir, "%s", dir);
            g_qsa_replay.on = true;
            atexit(qsa_replay_report);
            fprintf(stderr, "qsa-replay: group selection pinned to %s/groups-LL.i32\n", dir);
        }
        g_qsa_replay.tried = true;
    }
    pthread_mutex_unlock(&g_qsa_mu);
    return g_qsa_replay.on;
}

// The recorded groups of (layer, pos) into ids[gb]: false when the layer's
// file holds no row for pos. A file that is missing, or is not whole rows of
// gb ids, is a replay of another model: refused.
static bool qsa_replay_row(int layer, int pos, int gb, int32_t *ids) {
    if (layer < 0 || layer >= QSA_LAYERS_MAX) return false;
    pthread_mutex_lock(&g_qsa_mu);
    FILE *f = g_qsa_replay.f[layer];
    if (!f) {
        char path[4200];
        snprintf(path, sizeof path, "%s/groups-%02d.i32", g_qsa_replay.dir, layer);
        f = plat_fopen(path, "rb");
        long size = -1;
        if (f && fseek(f, 0, SEEK_END) == 0) size = ftell(f);
        if (!f || size < 0 || size % ((long)gb * 4)) {
            fprintf(stderr, "error: RUNNER_QSA_REPLAY: %s %s\n", path, !f ? "cannot be opened"
                    : "is not whole rows of this model's selection (budget / ratio int32 ids)");
            exit(1);
        }
        g_qsa_replay.f[layer] = f;
        g_qsa_replay.rows[layer] = size / ((long)gb * 4);
    }
    bool have = pos < g_qsa_replay.rows[layer];
    if (have && (fseek(f, (long)pos * gb * 4, SEEK_SET) != 0 ||
                 fread(ids, 4, (size_t)gb, f) != (size_t)gb)) {
        fprintf(stderr, "error: RUNNER_QSA_REPLAY: layer %d position %d cannot be read\n",
                layer, pos);
        exit(1);
    }
    pthread_mutex_unlock(&g_qsa_mu);
    return have;
}

static void qsa_trace_close(void) {
    pthread_mutex_lock(&g_qsa_mu);
    for (int l = 0; l < QSA_LAYERS_MAX; l++) {
        if (g_qsa_trace.groups[l]) fclose(g_qsa_trace.groups[l]);
        if (g_qsa_trace.gap[l]) fclose(g_qsa_trace.gap[l]);
        if (g_qsa_trace.cut[l]) fclose(g_qsa_trace.cut[l]);
        if (g_qsa_trace.q[l]) fclose(g_qsa_trace.q[l]);
        if (g_qsa_trace.keys[l]) fclose(g_qsa_trace.keys[l]);
        g_qsa_trace.groups[l] = g_qsa_trace.gap[l] = g_qsa_trace.cut[l] = NULL;
        g_qsa_trace.q[l] = g_qsa_trace.keys[l] = NULL;
    }
    pthread_mutex_unlock(&g_qsa_mu);
}

static bool qsa_trace_on(void) {
    if (g_qsa_trace.tried) return g_qsa_trace.on;
    pthread_mutex_lock(&g_qsa_mu);
    if (!g_qsa_trace.tried) {
        const char *dir = getenv("RUNNER_QSA_TRACE");
        if (dir && *dir) {
            if (strlen(dir) + 32 > sizeof g_qsa_trace.dir || !plat_mkdir_exist_ok(dir)) {
                fprintf(stderr, "error: RUNNER_QSA_TRACE=%s cannot be made a directory\n", dir);
                exit(1);
            }
            snprintf(g_qsa_trace.dir, sizeof g_qsa_trace.dir, "%s", dir);
            g_qsa_trace.on = true;
            atexit(qsa_trace_close);
        }
        g_qsa_trace.tried = true;
    }
    pthread_mutex_unlock(&g_qsa_mu);
    return g_qsa_trace.on;
}

// One row of each trace file at pos: ids[gb], and the gap (NaN when !has_gap).
// a layer's trace files, made at the first write to any of them; under g_qsa_mu
static void qsa_trace_open(int layer) {
    if (g_qsa_trace.groups[layer]) return;
    static const char *const name[5] = { "groups-%02d.i32", "group-gap-%02d.f32", "group-cut-%02d.f32",
                                         "q-%02d.f32", "group-keys-%02d.f32" };
    FILE **f[5] = { &g_qsa_trace.groups[layer], &g_qsa_trace.gap[layer], &g_qsa_trace.cut[layer],
                    &g_qsa_trace.q[layer], &g_qsa_trace.keys[layer] };
    for (int i = 0; i < 5; i++) {
        char leaf[64], path[4200];
        snprintf(leaf, sizeof leaf, name[i], layer);
        snprintf(path, sizeof path, "%s/%s", g_qsa_trace.dir, leaf);
        *f[i] = plat_fopen(path, "w+b");
        if (!*f[i]) {
            fprintf(stderr, "error: RUNNER_QSA_TRACE: %s cannot be written\n", path);
            exit(1);
        }
    }
}

// R22.11 PR 3c: a group's key as the scores read it (the mean of its raw keys, normed, roped), at its group's offset
static void qsa_trace_key(int layer, int g, const float *kg, int D) {
    if (layer < 0 || layer >= QSA_LAYERS_MAX) return;
    pthread_mutex_lock(&g_qsa_mu);
    qsa_trace_open(layer);
    FILE *fk = g_qsa_trace.keys[layer];
    if (fseek(fk, (long)g * D * 4, SEEK_SET) != 0 || fwrite(kg, 4, (size_t)D, fk) != (size_t)D) {
        fprintf(stderr, "error: RUNNER_QSA_TRACE: layer %d group %d's key cannot be written\n", layer, g);
        exit(1);
    }
    pthread_mutex_unlock(&g_qsa_mu);
}

static void qsa_trace_row(int layer, int pos, int gb, const int32_t *ids, float gap, float cut,
                          bool has_gap, const float *q, int hd) {
    if (layer < 0 || layer >= QSA_LAYERS_MAX) return;
    pthread_mutex_lock(&g_qsa_mu);
    qsa_trace_open(layer);
    // NaN by its bits: this build's fast math may fold a NaN constant
    uint32_t gb32 = 0x7fc00000u, cb32 = 0x7fc00000u;
    if (has_gap) { memcpy(&gb32, &gap, 4); memcpy(&cb32, &cut, 4); }
    FILE *fg = g_qsa_trace.groups[layer], *fp = g_qsa_trace.gap[layer], *fc = g_qsa_trace.cut[layer];
    if (fseek(fg, (long)pos * gb * 4, SEEK_SET) != 0 ||
        fwrite(ids, 4, (size_t)gb, fg) != (size_t)gb ||
        fseek(fp, (long)pos * 4, SEEK_SET) != 0 || fwrite(&gb32, 4, 1, fp) != 1 ||
        fseek(fc, (long)pos * 4, SEEK_SET) != 0 || fwrite(&cb32, 4, 1, fc) != 1 ||
        (q && (fseek(g_qsa_trace.q[layer], (long)pos * hd * 4, SEEK_SET) != 0 ||
               fwrite(q, 4, (size_t)hd, g_qsa_trace.q[layer]) != (size_t)hd))) {
        fprintf(stderr, "error: RUNNER_QSA_TRACE: layer %d position %d cannot be written\n",
                layer, pos);
        exit(1);
    }
    pthread_mutex_unlock(&g_qsa_mu);
}

void model_moe_trace_route(int pos, int layer, const int *sel, const float *selw,
                           const float *norms, int used) {
    moe_trace_emit(pos, layer, sel, selw, norms, used);
}

// ------------------------------------------------------ MoE gate-reuse probe
// RUNNER_MOE_PROBE=path appends one JSONL record per (token, layer, lookahead
// in 1..3): {"pos":N,"layer":L,"lookahead":K,"predicted":[8],"actual":[8]}.
// "predicted" is layer L's OWN router applied to the hidden state from K
// layers back instead of L's own — the real gate-reuse/prefetch question,
// not trip 1's raw expert-set-overlap proxy (that proxy checked whether two
// DIFFERENT layers' routers happened to agree on the SAME hidden state; this
// checks whether ONE layer's router already knows the answer EARLY, from an
// OLDER hidden state — the thing an actual prefetcher would exploit). Off by
// default, zero cost when unset. gemma-4 only (gemma_moe_ffn below) — the
// only architecture this trip's dev task targets.
static FILE *moe_probe_file(void) {
    static plat_env_file f;   // any slot may ask first (compat.h)
    return plat_env_file_get(&f, "RUNNER_MOE_PROBE");
}

static void moe_probe_emit(int pos, int layer, int lookahead,
                            const int *predicted, const int *actual, int used) {
    FILE *fp = moe_probe_file();
    if (!fp) return;
    fprintf(fp, "{\"pos\":%d,\"layer\":%d,\"lookahead\":%d,\"predicted\":[",
            pos, layer, lookahead);
    for (int t = 0; t < used; t++) fprintf(fp, "%s%d", t ? "," : "", predicted[t]);
    fprintf(fp, "],\"actual\":[");
    for (int t = 0; t < used; t++) fprintf(fp, "%s%d", t ? "," : "", actual[t]);
    fprintf(fp, "]}\n");
    fflush(fp);
}

// Shift the probe's 3-deep hidden-state ring and push this layer's post-
// attention hidden state (the whole current batch) as the newest entry.
// Lazily sized to [3][n_batch][n_embd] on first use, so a model loaded with
// RUNNER_MOE_PROBE unset never allocates it. `stride` is the caller's
// per-token spacing in `x` (gemma's m->x is packed at n_embd; the generic
// path's m->xb is packed at m->xdim, which can exceed n_embd) — the ring
// itself always stores compact n_embd rows regardless of the source stride.
static void moe_probe_push(model_t *m, const float *x, int n, int n_embd, int stride) {
    if (!m->moe_probe_hist) {
        m->moe_probe_hist = malloc(sizeof(float) * 3 * (size_t)m->n_batch * n_embd);
        if (!m->moe_probe_hist) return;
    }
    size_t slot = (size_t)m->n_batch * n_embd;
    memmove(m->moe_probe_hist + slot, m->moe_probe_hist, sizeof(float) * slot * 2);
    for (int b = 0; b < n; b++)
        memcpy(m->moe_probe_hist + (size_t)b * n_embd, x + (size_t)b * stride,
               sizeof(float) * n_embd);
    if (m->moe_probe_depth < 3) m->moe_probe_depth++;
}

// ---------------------------------------------------------------- forward

// suppress_tokens checkpoint workaround: a large finite constant instead of
// -INFINITY because the binary is built with -ffast-math (finite-math-only)
static void suppress_logits(const model_t *m, float *logits) {
    for (int i = 0; i < m->n_suppress; i++)
        logits[m->suppress[i]] = -1e30f;
}

static void apply_head_transforms_serial(const model_t *m, float *logits) {
    if (!logits) return;
    // muse-glimmer scales BEFORE the softcap (llama.cpp: ggml_scale, then
    // the tanh squashing); the order is observable through the cap
    if (m->logit_scale != 1.0f && m->logit_scale != 0.0f)
        for (int i = 0; i < m->n_vocab; i++)
            logits[i] *= m->logit_scale;
    if (m->logit_softcap > 0)
        for (int i = 0; i < m->n_vocab; i++)
            logits[i] = m->logit_softcap * tanhf(logits[i] / m->logit_softcap);
    if (m->n_suppress) suppress_logits(m, logits);
}

// Clang vectorizes the serial loop with a reciprocal in its body and a
// division in its tail, so a range split would move that boundary.
#if defined(__clang__)
#define HEAD_TRANSFORM_SERIAL_ONLY 1
#else
#define HEAD_TRANSFORM_SERIAL_ONLY 0
#endif

#if !HEAD_TRANSFORM_SERIAL_ONLY
// Keep tanhf scalar across pool partitions without changing the compiler's
// arithmetic flags for the scale, division, and multiply in the caller.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, noclone))
#else
__attribute__((noinline))
#endif
static float head_scalar_tanh(float x) { return tanhf(x); }

typedef struct { const model_t *model; float *logits; } head_transform_job;

static void head_transform_range(void *ctx, int lo, int hi) {
    const head_transform_job *job = ctx;
    const model_t *m = job->model;
    float *logits = job->logits;
    if (m->logit_scale != 1.0f && m->logit_scale != 0.0f)
        for (int i = lo; i < hi; i++)
            logits[i] *= m->logit_scale;
    if (m->logit_softcap > 0)
        for (int i = lo; i < hi; i++)
            logits[i] = m->logit_softcap * head_scalar_tanh(logits[i] / m->logit_softcap);
}
#endif

// The shared host head, also used on the logits returned by the device.
static void apply_head_transforms(const model_t *m, float *logits) {
    if (!logits) return;
#if HEAD_TRANSFORM_SERIAL_ONLY
    apply_head_transforms_serial(m, logits);
#else
    if (!m->tp) {
        apply_head_transforms_serial(m, logits);
        return;
    }
    if ((m->logit_scale != 1.0f && m->logit_scale != 0.0f) || m->logit_softcap > 0) {
        head_transform_job job = { m, logits };
        tpool_run(m->tp, head_transform_range, &job, m->n_vocab);
    }
    if (m->n_suppress) suppress_logits(m, logits);
#endif
}

// See model.h: the one definition of what happens to a dequantized embedding
// row, shared by the CPU forward and the CUDA/Metal host-side staging copies.
void model_embd_transform(const model_t *m, float *row) {
    if (m->embd_scale != 1.0f)
        for (int i = 0; i < m->n_embd; i++) row[i] *= m->embd_scale;
    if (m->embd_norm)
        rmsnorm(row, row, NULL, m->n_embd, m->rms_eps);
}

// One CPU Mamba-2 (SSD) recurrent layer for Granite-4 h-series. Transcribed
// from llama.cpp b10353 build_mamba2_layer (mamba-base.cpp) + the scalar-per-
// head branch of ggml_compute_forward_ssm_scan_f32 (ops.cpp), which this
// reproduces exactly as the single-token recurrent step:
//
//   zxBCdt = in_proj(x)                      split z[inner], xBC[conv_dim], dt[H]
//   xBC   = silu(conv1d(ring ++ xBC) + b)    causal depthwise conv, then split
//                                            x[inner], B[G*S], C[G*S]
//   per head h (group g = h/(H/G)):
//     dt_h = softplus(dt[h] + dt_bias[h]);  dA = exp(dt_h * A[h])
//     state[h,p,n] = state[h,p,n]*dA + B[g,n]*x[h,p]*dt_h    (in place)
//     y[h,p]       = sum_n state[h,p,n]*C[g,n] + D[h]*x[h,p]
//   y = silu(z) * y                          gated,
//   y = rmsnorm(y) * ssm_norm                THEN grouped RMS norm (per group),
//   out = out_proj(y)
//
// Prefill (n>1) has two math-identical paths (tracer 3): a SERIAL sweep of the
// step above (the reference, and the decode path), and a CHUNKED scan. The
// chunked path (a) hoists the conv-weight dequant out of the token loop and
// computes the causal conv for every token from the known pre-conv inputs, then
// (b) tiles the token axis into chunks of SSM_PREFILL_CHUNK and, within a chunk,
// runs the per-head SSD recurrence in PARALLEL across heads (each head an
// independent lane), carrying the SSD state and conv ring across chunk
// boundaries (inter-chunk recurrent). It never reassociates a reduction and
// never changes the per-lane op order -- it only reorders INDEPENDENT lanes and
// hoists a redundant dequant -- so it is BIT-IDENTICAL to the serial sweep, not
// merely within tolerance. That is the tracer-3 gate: chunked == serial, pinned
// by a test, so chunking changes speed, not output. XR_SSM_SERIAL=1 forces the
// serial path (the gate runs the same prompt both ways); XR_SSM_CHUNK overrides
// the chunk size. Decode (n==1) always takes the serial path. State lives in the
// per-model conv ring / SSD buffers and is reset at pos 0, so a correct decode
// runs the whole sequence in order.
//
// Built with fast-math DISABLED (unlike the rest of the engine): the SSD
// recurrence carries state token-to-token, so a per-step reassociation or an
// approximate expf/division COMPOUNDS through the sequence and drifts the
// running-count kind of state that long-range tasks depend on. ggml compiles
// its scan with accurate math; matching it is what makes greedy decoding
// token-identical rather than merely fluent. The grouped RMS norm below also
// accumulates its sum-of-squares in double, exactly as ggml_compute_forward_
// rms_norm_f32 does.
//
// GCC and Clang spell per-function FP control differently.  Clang accepts
// GCC's optimize attribute only by ignoring it, which used to leave this
// whole block under the translation unit's -ffast-math setting on macOS.
// Keep the compiler split explicit: GCC gets its function option and Clang
// gets the documented compound-statement precise mode.
//
// Contraction off on both (R3.78, R6.115): on clang, float_control(precise, on)
// alone leaves contraction on (even under -ffp-contract=off in T3=1 builds),
// and under -ffast-math (-ffp-contract=fast) clang ignores pragmas unless
// built with -ffp-contract=fast-honor-pragmas (Makefile's MODEL_CFLAGS for
// model.o on clang). Pair float_control(precise, on) with clang fp contract(off)
// so both default clang builds and strict T3=1 clang builds keep contraction
// off. GCC keeps optimize("no-fast-math", "fp-contract=off"). Gate 17 of
// tests/test_prefill_batch_identity.c and tests/test_ssm_precise.py guard it.
#if defined(__clang__)
#define SSM_PRECISE_ATTR
#define SSM_PRECISE_SCOPE _Pragma("float_control(precise, on)") _Pragma("clang fp contract(off)")
#elif defined(__GNUC__)
#define SSM_PRECISE_ATTR __attribute__((optimize("no-fast-math", "fp-contract=off")))
#define SSM_PRECISE_SCOPE
#else
#define SSM_PRECISE_ATTR
#define SSM_PRECISE_SCOPE
#endif

// Largest conv kernel the chunked path's per-thread dequant buffer supports
// (Mamba-2 hybrids use 4). Above this the dispatcher falls back to serial.
#define SSM_MAX_CONV_KERNEL 16
// Token-chunk size for the chunked SSD prefill scan (design: ~128-256).
#ifndef SSM_PREFILL_CHUNK
#define SSM_PREFILL_CHUNK 256
#endif

static int ssm_prefill_chunk(void) {
    static _Atomic int c = -1;
    if (c < 0) {
        const char *e = getenv("XR_SSM_CHUNK");
        int n = e ? atoi(e) : SSM_PREFILL_CHUNK;
        c = n < 1 ? SSM_PREFILL_CHUNK : n;   // one store: never a chunk of 0
    }
    return c;
}
static int ssm_force_serial(void) {
    static _Atomic int f = -1;
    if (f < 0) {
        const char *e = getenv("XR_SSM_SERIAL");
        f = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return f;
}

// ---- serial reference core: the exact per-token sweep (also the decode path).
// This is the ground truth the chunked path is pinned bit-identical against.
static size_t recurrent_conv_bytes(const model_t *m);
static size_t recurrent_state_bytes(const model_t *m);

// A keep-forward (the CPU speculative verify: spec_want_all covers every row)
// files each row's recurrent state, so the walk can restore the state after
// its last kept row (model_recurrent_restore_row) instead of re-folding the
// kept rows from the round-start snapshot. Slot (row b, fold slot of layer l) of the keep
// buffers holds layer l's slice after row b. Returns whether this forward
// files; the row count is recorded either way, so a forward that does not
// file leaves no rows to restore.
static bool recurrent_keep_begin(model_t *m, int n) {
    bool keep = !m->gpu && m->spec_want_all >= n && n <= m->spec_batch;
    if (keep && !m->ssm_conv_keep) {
        m->ssm_conv_keep = calloc((size_t)m->spec_batch, recurrent_conv_bytes(m));
        m->ssm_state_keep = calloc((size_t)m->spec_batch, recurrent_state_bytes(m));
        if (!m->ssm_conv_keep || !m->ssm_state_keep) {
            free(m->ssm_conv_keep); free(m->ssm_state_keep);
            m->ssm_conv_keep = m->ssm_state_keep = NULL;
        }
    }
    if (!m->ssm_conv_keep) keep = false;
    m->ssm_keep_n = keep ? n : 0;
    return keep;
}

SSM_PRECISE_ATTR
static void mamba2_ssd_core_serial(model_t *m, layer_t *ly, int layer, int n, bool keep) {
    SSM_PRECISE_SCOPE
    int nh = m->ssm.v_heads;                 // n_ssm_head
    int inner = m->ssm.inner, hd = inner / nh; // head_dim = inner / n_head
    int ds = m->ssm.state, ng = m->ssm.groups;
    int gsz = nh / ng;                       // heads per group (repeat_interleave)
    int conv_dim  = inner + 2 * ng * ds;
    int d_in_proj = 2 * inner + 2 * ng * ds + nh;
    int histn = m->ssm.conv_kernel - 1;

    float *convstate = m->ssm_conv_state +
                       model_rec_slot(m, layer) * histn * conv_dim;
    float *states = m->ssm_state_mem + model_rec_slot(m, layer) * nh * hd * ds;
    size_t wrs = ggml_row_size(ly->ssm_conv->type, m->ssm.conv_kernel);
    float *cw = m->ssm_cw;                    // one dequantized conv row, reused

    for (int b = 0; b < n; b++) {
        float *proj = m->ssm_qkv + (size_t)b * d_in_proj;
        const float *z   = proj;              // gate [inner]
        const float *xBC0 = proj + inner;     // pre-conv xBC [conv_dim]
        const float *dtr = proj + inner + conv_dim; // dt raw [nh]
        float *xBC = m->ssm_aux + (size_t)b * conv_dim; // post-conv [conv_dim]
        // Causal depthwise conv over the ring (oldest..newest) + current, then
        // bias and silu. Weight row c is [conv_kernel]; tap histn multiplies
        // the current input (llama concats the ring BEFORE the new column).
        for (int c = 0; c < conv_dim; c++) {
            dequant_row(ly->ssm_conv->type,
                        (const uint8_t *)ly->ssm_conv->data + (size_t)c * wrs,
                        cw, m->ssm.conv_kernel);
            float sum = ly->ssm_conv1d_b[c] + cw[histn] * xBC0[c];
            for (int k = 0; k < histn; k++)
                sum += cw[k] * convstate[(size_t)k * conv_dim + c];
            xBC[c] = silu_f(sum);
        }
        // advance the ring: drop the oldest column, append the PRE-conv input
        if (histn) {
            memmove(convstate, convstate + conv_dim,
                    sizeof(float) * (size_t)(histn - 1) * conv_dim);
            memcpy(convstate + (size_t)(histn - 1) * conv_dim, xBC0,
                   sizeof(float) * conv_dim);
        }
        const float *xh = xBC;                // x  [inner] = [head_dim, n_head]
        const float *Bb = xBC + inner;        // B  [n_group, d_state]
        const float *Cb = xBC + inner + ng * ds; // C [n_group, d_state]
        float *y = m->ssm_z + (size_t)b * inner;  // gated + normed inner output
        for (int h = 0; h < nh; h++) {
            int g = h / gsz;
            const float *Bg = Bb + (size_t)g * ds;
            const float *Cg = Cb + (size_t)g * ds;
            float dt = softplus_f32(dtr[h] + ly->ssm_dt[h]);
            float dA = expf(dt * ly->ssm_a[h]);
            float D  = ly->ssm_d[h];
            float *st = states + (size_t)h * hd * ds;
            for (int p = 0; p < hd; p++) {
                float x_dt = xh[(size_t)h * hd + p] * dt;
                float *sp = st + (size_t)p * ds;
                float sumf = 0.0f;
                for (int j = 0; j < ds; j++) {
                    float s = sp[j] * dA + Bg[j] * x_dt;
                    sumf += s * Cg[j];
                    sp[j] = s;
                }
                y[(size_t)h * hd + p] = sumf + D * xh[(size_t)h * hd + p];
            }
        }
        // gate by silu(z), then grouped RMS norm (n_group groups over inner),
        // matching Mamba-2's RMSNormGated: normalize the GATED activations.
        for (int i = 0; i < inner; i++) {
            float zz = z[i];
            y[i] *= silu_f(zz);
        }
        int per_g = inner / ng;
        for (int g = 0; g < ng; g++) {
            float *yg = y + (size_t)g * per_g;
            const float *wg = ly->ssm_norm_w + (size_t)g * per_g;
            double ss = 0.0;                       // double accumulation, as ggml
            for (int i = 0; i < per_g; i++) ss += (double)(yg[i] * yg[i]);
            float mean = (float)(ss / per_g);
            float scale = 1.0f / sqrtf(mean + m->rms_eps);
            for (int i = 0; i < per_g; i++) yg[i] = yg[i] * scale * wg[i];
        }
        if (keep) {
            size_t cb = (size_t)histn * conv_dim, sb = (size_t)nh * hd * ds;
            memcpy(m->ssm_conv_keep + ((size_t)b * model_rec_count(m) + model_rec_slot(m, layer)) * cb, convstate,
                   sizeof(float) * cb);
            memcpy(m->ssm_state_keep + ((size_t)b * model_rec_count(m) + model_rec_slot(m, layer)) * sb, states,
                   sizeof(float) * sb);
        }
    }
}

// ---- chunked-prefill workers. Each reproduces the serial core's per-lane op
// order EXACTLY; only independent lanes (conv rows / heads / tokens) are spread
// across threads, so the result is bit-identical to mamba2_ssd_core_serial.

// phase 1: causal depthwise conv1d for every token, one dequant per conv row.
typedef struct {
    const model_t *m; const layer_t *ly;
    int n, inner, conv_dim, d_in_proj, histn, conv_kernel;
    size_t wrs;
    const float *convstate;   // initial conv ring (read-only here)
} ssm_conv_job;

SSM_PRECISE_ATTR
static void ssm_conv1d_worker(void *vp, int c0, int c1) {
    SSM_PRECISE_SCOPE
    const ssm_conv_job *J = (const ssm_conv_job *)vp;
    const model_t *m = J->m; const layer_t *ly = J->ly;
    int n = J->n, inner = J->inner, conv_dim = J->conv_dim, d_in = J->d_in_proj;
    int histn = J->histn;
    for (int c = c0; c < c1; c++) {
        float cw[SSM_MAX_CONV_KERNEL];        // per-thread dequant buffer
        dequant_row(ly->ssm_conv->type,
                    (const uint8_t *)ly->ssm_conv->data + (size_t)c * J->wrs,
                    cw, J->conv_kernel);
        float bias = ly->ssm_conv1d_b[c];
        for (int b = 0; b < n; b++) {
            // xBC0[t][c] = pre-conv input of token t, channel c
            float cur = m->ssm_qkv[(size_t)b * d_in + inner + c];
            float sum = bias + cw[histn] * cur;
            for (int k = 0; k < histn; k++) {
                int tau = b - histn + k;      // ring tap -> absolute token
                float v = (tau >= 0)
                    ? m->ssm_qkv[(size_t)tau * d_in + inner + c]
                    : J->convstate[(size_t)(b + k) * conv_dim + c];
                sum += cw[k] * v;
            }
            m->ssm_aux[(size_t)b * conv_dim + c] = silu_f(sum);
        }
    }
}

// phase 2: SSD scan for one token chunk [t0,t1), parallel across heads.
typedef struct {
    const model_t *m; const layer_t *ly;
    int inner, hd, ds, ng, gsz, d_in_proj, conv_dim;
    float *states;
    int t0, t1;               // token chunk
} ssm_scan_job;

SSM_PRECISE_ATTR
static void ssm_scan_worker(void *vp, int h0, int h1) {
    SSM_PRECISE_SCOPE
    const ssm_scan_job *J = (const ssm_scan_job *)vp;
    const model_t *m = J->m; const layer_t *ly = J->ly;
    int inner = J->inner, hd = J->hd, ds = J->ds, ng = J->ng, gsz = J->gsz;
    int d_in = J->d_in_proj, conv_dim = J->conv_dim;
    for (int h = h0; h < h1; h++) {
        int g = h / gsz;
        float A = ly->ssm_a[h], D = ly->ssm_d[h], dtb = ly->ssm_dt[h];
        float *st = J->states + (size_t)h * hd * ds;
        for (int b = J->t0; b < J->t1; b++) {
            const float *proj = m->ssm_qkv + (size_t)b * d_in;
            const float *xBC = m->ssm_aux + (size_t)b * conv_dim;
            const float *Bg = xBC + inner + (size_t)g * ds;
            const float *Cg = xBC + inner + ng * ds + (size_t)g * ds;
            float dt = softplus_f32(proj[inner + conv_dim + h] + dtb);
            float dA = expf(dt * A);
            float *y = m->ssm_z + (size_t)b * inner;
            for (int p = 0; p < hd; p++) {
                float x = xBC[(size_t)h * hd + p];
                float x_dt = x * dt;
                float *sp = st + (size_t)p * ds;
                float sumf = 0.0f;
                for (int j = 0; j < ds; j++) {
                    float s = sp[j] * dA + Bg[j] * x_dt;
                    sumf += s * Cg[j];
                    sp[j] = s;
                }
                y[(size_t)h * hd + p] = sumf + D * x;
            }
        }
    }
}

// phase 3: gate by silu(z) then grouped RMS norm, parallel across tokens.
typedef struct {
    const model_t *m; const layer_t *ly;
    int inner, ng, per_g, d_in_proj; float rms_eps;
} ssm_norm_job;

SSM_PRECISE_ATTR
static void ssm_gate_norm_worker(void *vp, int b0, int b1) {
    SSM_PRECISE_SCOPE
    const ssm_norm_job *J = (const ssm_norm_job *)vp;
    const model_t *m = J->m; const layer_t *ly = J->ly;
    int inner = J->inner, ng = J->ng, per_g = J->per_g;
    for (int b = b0; b < b1; b++) {
        const float *z = m->ssm_qkv + (size_t)b * J->d_in_proj; // gate [inner]
        float *y = m->ssm_z + (size_t)b * inner;
        for (int i = 0; i < inner; i++) {
            float zz = z[i];
            y[i] *= silu_f(zz);
        }
        for (int g = 0; g < ng; g++) {
            float *yg = y + (size_t)g * per_g;
            const float *wg = ly->ssm_norm_w + (size_t)g * per_g;
            double ss = 0.0;
            for (int i = 0; i < per_g; i++) ss += (double)(yg[i] * yg[i]);
            float mean = (float)(ss / per_g);
            float scale = 1.0f / sqrtf(mean + J->rms_eps);
            for (int i = 0; i < per_g; i++) yg[i] = yg[i] * scale * wg[i];
        }
    }
}

// ---- chunked core: intra-chunk parallel, inter-chunk recurrent. Bit-identical
// to mamba2_ssd_core_serial (see the ssd-step comment above and the pinned gate).
SSM_PRECISE_ATTR
static void mamba2_ssd_core_chunked(model_t *m, layer_t *ly, int layer, int n) {
    SSM_PRECISE_SCOPE
    int nh = m->ssm.v_heads;
    int inner = m->ssm.inner, hd = inner / nh;
    int ds = m->ssm.state, ng = m->ssm.groups, gsz = nh / ng;
    int conv_dim = inner + 2 * ng * ds;
    int d_in_proj = 2 * inner + 2 * ng * ds + nh;
    int histn = m->ssm.conv_kernel - 1;
    float *convstate = m->ssm_conv_state + model_rec_slot(m, layer) * histn * conv_dim;
    float *states = m->ssm_state_mem + model_rec_slot(m, layer) * nh * hd * ds;

    // phase 1: conv1d for all tokens (thread over conv rows), reading the
    // initial ring for the first histn taps of the leading tokens.
    ssm_conv_job cj = { m, ly, n, inner, conv_dim, d_in_proj, histn,
                        m->ssm.conv_kernel,
                        ggml_row_size(ly->ssm_conv->type, m->ssm.conv_kernel),
                        convstate };
    tpool_run(m->tp, ssm_conv1d_worker, &cj, conv_dim);

    // advance the conv ring to the last histn PRE-conv inputs -- the same state
    // the per-token memmove/append leaves, so a following decode continues bit-
    // identically.
    if (histn) {
        if (n >= histn) {
            for (int r = 0; r < histn; r++)
                memcpy(convstate + (size_t)r * conv_dim,
                       m->ssm_qkv + (size_t)(n - histn + r) * d_in_proj + inner,
                       sizeof(float) * conv_dim);
        } else {
            memmove(convstate, convstate + (size_t)n * conv_dim,
                    sizeof(float) * (size_t)(histn - n) * conv_dim);
            for (int r = 0; r < n; r++)
                memcpy(convstate + (size_t)(histn - n + r) * conv_dim,
                       m->ssm_qkv + (size_t)r * d_in_proj + inner,
                       sizeof(float) * conv_dim);
        }
    }

    // phase 2: chunked SSD scan -- tile tokens, run heads in parallel per chunk,
    // carry SSD state across chunk boundaries.
    int chunk = ssm_prefill_chunk();
    ssm_scan_job sj = { m, ly, inner, hd, ds, ng, gsz, d_in_proj, conv_dim,
                        states, 0, 0 };
    for (int t0 = 0; t0 < n; t0 += chunk) {
        sj.t0 = t0;
        sj.t1 = (t0 + chunk < n) ? t0 + chunk : n;
        tpool_run(m->tp, ssm_scan_worker, &sj, nh);
    }

    // phase 3: gate + grouped RMS norm (thread over tokens).
    ssm_norm_job nj = { m, ly, inner, ng, inner / ng, d_in_proj, m->rms_eps };
    tpool_run(m->tp, ssm_gate_norm_worker, &nj, n);
}

#undef SSM_PRECISE_SCOPE
#undef SSM_PRECISE_ATTR

// Dispatcher: in_proj (batched), the mixer core (chunked prefill or serial),
// then out_proj (batched). Decode (n==1) and XR_SSM_SERIAL take the serial core.
static void mamba2_ssd_step(model_t *m, layer_t *ly, int layer, int n, int xdim) {
    int nh = m->ssm.v_heads, inner = m->ssm.inner, ng = m->ssm.groups;
    int d_in_proj = 2 * inner + 2 * ng * m->ssm.state + nh;

    // in_proj: normed input (m->xb) -> zxBCdt (m->ssm_qkv)
    matvec_b(m->tp, m->ssm_qkv, d_in_proj, ly->ssm_in,
             m->xb, xdim, m->n_embd, d_in_proj, NULL, n);

    // a keep-forward files every row's state, which only the serial core
    // holds between rows (the chunked core is bit-identical to it)
    bool keep = recurrent_keep_begin(m, n);
    if (n > 1 && !keep && !ssm_force_serial() &&
        m->ssm.conv_kernel <= SSM_MAX_CONV_KERNEL)
        mamba2_ssd_core_chunked(m, ly, layer, n);
    else
        mamba2_ssd_core_serial(m, ly, layer, n, keep);

    // out_proj: y (m->ssm_z, stride inner) -> m->xb (stride xdim)
    matvec_b(m->tp, m->xb, xdim, ly->ssm_out, m->ssm_z, inner,
             inner, m->n_embd, NULL, n);
}

// One LFM2 short-convolution layer (transformers Lfm2ShortConv): in_proj
// splits the normed input into B, C and x; B*x runs through a causal
// depthwise convolution over conv_kernel taps (no bias, no activation); C
// gates the result and out_proj maps it back. The ring holds the last
// conv_kernel - 1 values of B*x per channel, oldest first, and each output
// sums its taps oldest to newest as ggml_ssm_conv does.
static void lfm2_shortconv(model_t *m, layer_t *ly, int layer, int n, int xdim) {
    const int E = m->n_embd, K = m->ssm.conv_kernel, histn = K - 1;
    matvec_b(m->tp, m->ssm_qkv, 3 * E, ly->ssm_in, m->xb, xdim, E, 3 * E, NULL, n);
    float *ring = m->ssm_conv_state + model_rec_slot(m, layer) * histn * E;
    const float *w = ly->ssm_conv_w;          // [E][K]
    for (int b = 0; b < n; b++) {
        const float *Bv = m->ssm_qkv + (size_t)b * 3 * E;
        const float *Cv = Bv + E, *xv = Bv + 2 * E;
        float *y = m->ssm_z + (size_t)b * E;
        for (int c = 0; c < E; c++) {
            const float *wc = w + (size_t)c * K;
            float bx = Bv[c] * xv[c];
            float sum = 0.0f;
            for (int k = 0; k < histn; k++) sum += wc[k] * ring[(size_t)k * E + c];
            sum += wc[histn] * bx;
            for (int k = 0; k + 1 < histn; k++)
                ring[(size_t)k * E + c] = ring[(size_t)(k + 1) * E + c];
            ring[(size_t)(histn - 1) * E + c] = bx;
            y[c] = Cv[c] * sum;
        }
    }
    matvec_b(m->tp, m->xb, xdim, ly->ssm_out, m->ssm_z, E, E, E, NULL, n);
}

// One CPU Gated DeltaNet layer for Qwen3.5. State is stored transposed
// ([value_column][key_row]), matching the reference operator: decay, delta
// correction, outer-product update, then query readout.

typedef struct {
    model_t *m; const layer_t *ly;
    const float *cv, *vv; float *out; float *states; const float *alphas;
    int b, sk, ng, nh, hv, keydim, inner;
} q35_head_job;

static void q35_heads_worker(void *vp, int h0, int h1) {
    const q35_head_job *J = vp;
    model_t *m = J->m; const layer_t *ly = J->ly;
    const int sk = J->sk, ng = J->ng, nh = J->nh, hv = J->hv, b = J->b;
    const float *cv = J->cv, *vv = J->vv, *alphas = J->alphas;
    float *out = J->out, *states = J->states;
    for (int h = h0; h < h1; h++) {
        // llama.cpp's Qwen3.5 GDN kernel tiles the key-head axis across
        // value heads (0..G-1, 0..G-1).
        int group = h % ng;
        const float *q = cv + group * sk;
        const float *k = cv + J->keydim + group * sk;
        const float *v = vv + h * hv;
        float *st = states + (size_t)h * hv * hv;
        float beta = sigmoid_f(m->q_gate[(size_t)b * nh + h]);
        float a = alphas[(size_t)b * nh + h] + ly->ssm_dt[h];
        float softplus = a > 20.0f ? a : log1pf(expf(a));
        float decay = expf(ly->ssm_a[h] * softplus);
        for (int j = 0; j < hv; j++)
            for (int i = 0; i < hv; i++) st[j * hv + i] *= decay;
        for (int j = 0; j < hv; j++) {
            float pred = 0;
            for (int i = 0; i < hv; i++) pred += st[j * hv + i] * k[i];
            float delta = (v[j] - pred) * beta;
            for (int i = 0; i < hv; i++) st[j * hv + i] += delta * k[i];
            float y = 0;
            for (int i = 0; i < hv; i++) y += st[j * hv + i] * q[i];
            // The DeltaNet recurrence uses normalized Q/K and applies the
            // conventional 1/sqrt(key_dim) query scale.
            out[h * hv + j] = y / sqrtf((float)sk);
        }
        rmsnorm(out + h * hv, out + h * hv, ly->ssm_norm_w, hv, m->rms_eps);
        // Output gate: Qwen3.5 gates the normed output with silu(z);
        // Qwen3.8 (qwen4exp) with sigmoid(z), the one numerical change
        // in its Gated DeltaNet (Qwen4ExpGatedDeltaNet.norm; llama.cpp
        // qwen4exp.cpp build_norm_gated says the same). Found by the
        // two-engine bisect on the toy fixture: zeroing ssm_out was the
        // only component that closed a 5e-2 logprob gap.
        for (int j = 0; j < hv; j++) {
            float z = m->ssm_z[(size_t)b * J->inner + h * hv + j];
            out[h * hv + j] *= m->hyper_conn ? sigmoid_f(z) : silu_f(z);
        }
    }
}

// R8.21: under --train-gpu the DeltaNet heads' recurrence runs on the device
// (gpu_train_dn_fw / _bw) in the taped forward's rounds, the backward's
// recompute and its reverse sweep. These two keep what surrounds it the same
// in the forward and the recompute: one function each (never inlined into
// either caller, so the compiler cannot treat them differently), for a
// position's beta and decay from its projections, and for a head's gated
// output norm. The CPU path keeps its own code.
static __attribute__((noinline)) void dn_gates(const layer_t *ly,
                                               const float *bt, const float *at,
                                               int nh, float *beta,
                                               float *decay) {
    for (int h = 0; h < nh; h++) {
        beta[h] = sigmoid_f(bt[h]);
        float a = at[h] + ly->ssm_dt[h];
        float softplus = a > 20.0f ? a : log1pf(expf(a));
        decay[h] = expf(ly->ssm_a[h] * softplus);
    }
}

static __attribute__((noinline)) void dn_gate_out(const model_t *m,
                                                  const layer_t *ly,
                                                  const float *y,
                                                  const float *z, float *o,
                                                  int hv) {
    rmsnorm(o, y, ly->ssm_norm_w, hv, m->rms_eps);
    for (int j = 0; j < hv; j++) o[j] *= silu_f(z[j]);
}

// dn_gate_out over n rows of every head on the pool, a head an item (each
// row and head is its own, so the split moves no value); y, z and o rows
// ys, zs and os apart
typedef struct {
    const model_t *m; const layer_t *ly; const float *y, *z; float *o;
    int n, hv, ys, zs, os;
} dn_gate_job;

static void dn_gate_worker(void *vp, int h0, int h1) {
    const dn_gate_job *J = vp;
    for (int h = h0; h < h1; h++)
        for (int t = 0; t < J->n; t++) {
            size_t c = (size_t)h * J->hv;
            dn_gate_out(J->m, J->ly, J->y + (size_t)t * J->ys + c,
                        J->z + (size_t)t * J->zs + c,
                        J->o + (size_t)t * J->os + c, J->hv);
        }
}

// The heads of a forward call's n rows on the device: beta and decay from
// m->q_gate and the alphas, the recurrence from the layer's state (written
// back), then each head's gated norm into m->xb2's rows.
static bool q35_dev_heads(model_t *m, const layer_t *ly, int n, int xdim,
                          const tdn_args *a, const float *alphas,
                          float *states) {
    const int nh = a->nh, hv = a->hv, inner = a->inner;
    size_t gn = (size_t)n * nh;
    float *bd = malloc(sizeof(float) * 2 * gn);
    float *y = malloc(sizeof(float) * (size_t)n * inner);
    bool ok = bd && y;
    for (int b = 0; ok && b < n; b++)
        dn_gates(ly, m->q_gate + (size_t)b * nh, alphas + (size_t)b * nh, nh,
                 bd + (size_t)b * nh, bd + gn + (size_t)b * nh);
    ok = ok && gpu_train_dn_fw(m, a, m->ssm_aux, bd, bd + gn, states, y);
    if (ok) {
        dn_gate_job gj = { m, ly, y, m->ssm_z, m->xb2, n, hv, inner, inner, xdim };
        tpool_run(m->tp, dn_gate_worker, &gj, nh);
    }
    free(bd);
    free(y);
    return ok;
}

// LORA_HOOK for a site defined before the adapter table is (the hook and
// struct lora_w come later in this file)
static void lora_hook(model_t *m, int l, int slot, float *y, int ys,
                      const float *xin, int xs, int nin, int nout, int nb);
static void qwen35_linear(model_t *m, layer_t *ly, int layer, int n, int xdim) {
    int sk = m->ssm.state, ng = m->ssm.groups, nh = m->ssm.v_heads;
    int inner = m->ssm.inner, hv = inner / nh;
    int keydim = sk * ng, convdim = 2 * keydim + inner;
    int histn = m->ssm.conv_kernel - 1;

    // each projection, then its adapter delta on its own output (the dense
    // sites' order); the deltas land before the conv and the recurrence
    // read any of them
    matvec_b(m->tp, m->ssm_qkv, convdim, ly->wqkv,
             m->xb, xdim, m->n_embd, convdim, NULL, n);
    lora_hook(m, layer, LW_QKV, m->ssm_qkv, convdim, m->xb, xdim, m->n_embd, convdim, n);
    matvec_b(m->tp, m->ssm_z, inner, ly->wq_gate,
             m->xb, xdim, m->n_embd, inner, NULL, n);
    lora_hook(m, layer, LW_ZGATE, m->ssm_z, inner, m->xb, xdim, m->n_embd, inner, n);
    // beta and alpha are small per-head projections.
    matvec_b(m->tp, m->q_gate, nh, ly->ssm_beta,
             m->xb, xdim, m->n_embd, nh, NULL, n);
    lora_hook(m, layer, LW_BETA, m->q_gate, nh, m->xb, xdim, m->n_embd, nh, n);
    float *alphas = m->ssm_aux + (size_t)n * convdim;
    matvec_b(m->tp, alphas, nh, ly->ssm_alpha,
             m->xb, xdim, m->n_embd, nh, NULL, n);
    lora_hook(m, layer, LW_ALPHA, alphas, nh, m->xb, xdim, m->n_embd, nh, n);

    float *hist = m->ssm_conv_state + model_rec_slot(m, layer) * histn * convdim;
    float *states = m->ssm_state_mem + model_rec_slot(m, layer) * nh * hv * hv;
    // a keep-forward (speculative verify) files per-row checkpoints so the
    // state after any row can be restored (model_recurrent_restore_row)
    bool keep = recurrent_keep_begin(m, n);
    // R8.21: a --train-gpu step's forward takes the heads of all n rows on
    // the device after the loop (the conv and the norms stay here; the
    // heads need only their own row's values, in row order)
    tdn_args da = { n, 1, nh, ng, sk, hv, convdim, keydim, inner };
    bool dev = t_mv_dev == m && !keep && gpu_train_dn_ok(m, &da);
    const int K = m->ssm.conv_kernel;
    for (int b = 0; b < n; b++) {
        float *mix = m->ssm_qkv + (size_t)b * convdim;
        // Causal depthwise convolution over the persistent history and input.
        for (int c = 0; c < convdim; c++) {
            const float *cw = ly->ssm_conv_w + (size_t)c * K;
            float sum = cw[histn] * mix[c];
            for (int k = 0; k < histn; k++)
                sum += cw[k] * hist[(size_t)k * convdim + c];
            m->ssm_aux[(size_t)b * convdim + c] = silu_f(sum);
        }
        if (histn) {
            memmove(hist, hist + convdim,
                    sizeof(float) * (size_t)(histn - 1) * convdim);
            memcpy(hist + (size_t)(histn - 1) * convdim, mix,
                   sizeof(float) * convdim);
        }
        float *cv = m->ssm_aux + (size_t)b * convdim;
        // Q and K use L2 norm (not RMS norm), at the publisher's epsilon
        for (int g = 0; g < ng; g++) {
            float *q = cv + g * sk;
            float *k = cv + keydim + g * sk;
            float qs = DN_L2_EPS, ks = DN_L2_EPS;
            for (int j = 0; j < sk; j++) {
                qs += q[j] * q[j]; ks += k[j] * k[j];
            }
            qs = 1.0f / sqrtf(qs); ks = 1.0f / sqrtf(ks);
            for (int j = 0; j < sk; j++) { q[j] *= qs; k[j] *= ks; }
        }
        // the heads are independent (own state, own output slice; Q and K
        // shared within a group, read only), so they run across the pool;
        // the token order stays sequential, which is what the recurrence
        // needs. Per head the math is unchanged.
        if (!dev) {
            q35_head_job hj = { m, ly, cv, cv + 2 * keydim,
                                m->xb2 + (size_t)b * xdim, states, alphas, b,
                                sk, ng, nh, hv, keydim, inner };
            tpool_run(m->tp, q35_heads_worker, &hj, nh);
        }
        if (keep) {
            // checkpoint this layer's window and state after row b
            size_t cb = (size_t)histn * convdim, sb = (size_t)nh * hv * hv;
            memcpy(m->ssm_conv_keep + ((size_t)b * model_rec_count(m) + model_rec_slot(m, layer)) * cb, hist,
                   sizeof(float) * cb);
            memcpy(m->ssm_state_keep + ((size_t)b * model_rec_count(m) + model_rec_slot(m, layer)) * sb, states,
                   sizeof(float) * sb);
        }
    }
    // a device call that failed (noted once) leaves the rows' heads to the
    // CPU, in row order, from the state the last good call left on the
    // device (brought back first; one that cannot be fails the step)
    if (dev && !q35_dev_heads(m, ly, n, xdim, &da, alphas, states)) {
        if (!gpu_train_dn_pull(m)) m->train_dn_lost = true;
        for (int b = 0; b < n; b++) {
            const float *cv = m->ssm_aux + (size_t)b * convdim;
            q35_head_job hj = { m, ly, cv, cv + 2 * keydim,
                                m->xb2 + (size_t)b * xdim, states, alphas, b,
                                sk, ng, nh, hv, keydim, inner };
            tpool_run(m->tp, q35_heads_worker, &hj, nh);
        }
    }
    matvec_b(m->tp, m->xb, xdim, ly->ssm_out, m->xb2, xdim,
             inner, m->n_embd, NULL, n);
    lora_hook(m, layer, LW_SSMO, m->xb, xdim, m->xb2, xdim, inner, m->n_embd, n);
}

// Expert identity and placement (plan P4). moe_expert_weight() is the one
// lookup between an expert's logical identity and its bytes: the CPU
// executors (moe_token_experts, moe_grouped_expert), Gemma's dual branch, the
// backward's recompute (lbw_recompute, lbw_ffn_and_output) and the CUDA
// binding all take the view it returns and none computes an address. Today
// the placement is static (a host view into the mapped file, or a split
// export's own tensor). A per-expert cache, VRAM residency or host staging,
// would resolve here, keyed by the identity the view stands for: the file's
// identity (model_file_identity), the layer, e, the role (which), the tensor
// type and layout, and the adapter where cached bytes depend on one. The
// router's decision reaches the executors as explicit inputs (sel/selw per
// row, in the router's order, which is also the order the outputs are
// summed in), so a cache changes where the bytes come from, never which
// experts run or how their outputs combine. Grouped staging would enter at
// moe_grouped_prefetch(), the one point that knows a prefill's whole routing
// before any expert runs.
gguf_tensor moe_expert_weight(const layer_t *ly, int which, int e,
                              int n_embd, int n_ff_exp) {
    if (ly->moe_split) {
        gguf_tensor *t = which == 0 ? ly->moe_g[e]
                       : which == 1 ? ly->moe_u[e] : ly->moe_d[e];
        return *t;
    }
    gguf_tensor *base = which == 0 ? ly->ffn_gate_exps
                      : which == 1 ? ly->ffn_up_exps : ly->ffn_down_exps;
    // fused 3D: gate/up are {n_embd, n_ff_exp, n_expert}; down is
    // {n_ff_exp, n_embd, n_expert}. Expert e is a contiguous 2D block.
    int64_t rows = which == 2 ? n_embd : n_ff_exp;   // rows of this expert's block
    int64_t rowlen = which == 2 ? n_ff_exp : n_embd; // ne[0] (row length)
    size_t rs = ggml_row_size(base->type, rowlen);
    gguf_tensor v = *base;
    v.data = (uint8_t *)base->data + (size_t)e * rows * rs;
    // clamp to the slice: enc_mv's binding bounds check reads nbytes, and the
    // full fused-tensor size pushes expert e>=1 past the upload end (silent
    // CPU fallback for the whole forward)
    v.nbytes = (size_t)rows * rs;
    return v;
}

// Route one token: router matvec -> softmax over ALL experts -> top-k select
// (largest probs; ties to the lowest index) -> renormalize the selected weights
// to sum to 1 (Mixtral / Qwen3 convention). Writes sel[used]/selw[used].
static void moe_route(model_t *m, const layer_t *ly, const float *xin,
                      int n_embd, int ne, int used, int *sel, float *selw,
                      bool dbg_dump, const int *forced) {
    float *probs = m->moe_logits;
    matvec_b(m->tp, probs, ne, ly->ffn_gate_inp, xin, n_embd, n_embd, ne, NULL, 1);
    if (dbg_dump && dbg_act_now())
        dbg_stat("moe-logits-raw", (int)(ly - m->layers), probs, ne);
    // Router bias (gpt-oss) applies to the LOGITS, before gating.
    if (ly->ffn_gate_inp_b)
        for (int e = 0; e < ne; e++) probs[e] += ly->ffn_gate_inp_b[e];

    // --- gating: logits -> probabilities. SOFTMAX_WEIGHT deliberately leaves
    // the logits alone here; its softmax runs over the SELECTED weights below.
    switch (m->expert_gating) {
    case EXPERT_GATE_SIGMOID:
        for (int e = 0; e < ne; e++) probs[e] = sigmoid_f(probs[e]);
        break;
    case EXPERT_GATE_SQRT_SOFTPLUS:
        for (int e = 0; e < ne; e++) {
            // log1p(exp(x)) with the standard large-x guard: for big x the
            // softplus is x to within fp32, and expf would overflow.
            float x = probs[e];
            probs[e] = sqrtf(x > 20.0f ? x : log1pf(expf(x)));
        }
        break;
    case EXPERT_GATE_SOFTMAX_WEIGHT:
        break;
    default: {   // EXPERT_GATE_SOFTMAX
        float mx = probs[0];
        for (int e = 1; e < ne; e++) if (probs[e] > mx) mx = probs[e];
        float ssum = 0.0f;
        for (int e = 0; e < ne; e++) { float p = expf(probs[e] - mx); probs[e] = p; ssum += p; PM_IN_ORDER(ssum); }
        for (int e = 0; e < ne; e++) probs[e] /= ssum;
        break;
    }
    }

    // --- selection scores. exp_probs_b biases SELECTION ONLY: the weights the
    // chosen experts are scaled by come from the unbiased probabilities, which
    // is the whole point of DeepSeek V3's aux-loss-free balancing.
    float *scores = probs;
    if (ly->exp_probs_b || m->n_expert_groups > 1) {
        scores = m->moe_sel_scores;
        for (int e = 0; e < ne; e++)
            scores[e] = probs[e] + (ly->exp_probs_b ? ly->exp_probs_b[e] : 0.0f);
    }

    // --- group-limited top-k: keep the n_group_used groups with the largest
    // sum of their top-2 scores, and mask the rest out of selection entirely.
    if (m->n_expert_groups > 1) {
        int per = ne / m->n_expert_groups;
        float *gs = m->moe_group_score;
        for (int gi = 0; gi < m->n_expert_groups; gi++) {
            float b1 = -FLT_MAX, b2 = -FLT_MAX;
            for (int e = gi * per; e < (gi + 1) * per; e++) {
                if (scores[e] > b1) { b2 = b1; b1 = scores[e]; }
                else if (scores[e] > b2) b2 = scores[e];
            }
            gs[gi] = b1 + (per > 1 ? b2 : 0.0f);
        }
        for (int k = 0; k < m->n_expert_groups - m->n_group_used; k++) {
            int worst = -1;
            for (int gi = 0; gi < m->n_expert_groups; gi++)
                if (gs[gi] != -FLT_MAX && (worst < 0 || gs[gi] < gs[worst])) worst = gi;
            if (worst < 0) break;
            gs[worst] = -FLT_MAX;
            for (int e = worst * per; e < (worst + 1) * per; e++) scores[e] = -FLT_MAX;
        }
    }

    // --- top-k over the selection scores, weights read from `probs`. The
    // selection domain is these scores: the softmax probabilities (plus a
    // selection bias where the family has one), float32. A tie goes to the
    // lowest expert index (the strict > below, from expert 0). Qwen4's
    // publisher selects in the same domain with torch.topk, whose order among
    // equal probabilities is not specified.
    if (forced) route_replay_note((int)(ly - m->layers), scores, ne, used, forced);
    float denom = 0.0f;
    for (int t = 0; t < used; t++) {
        int best = 0;
        float bs = -FLT_MAX;
        for (int e = 0; e < ne; e++)
            if (scores[e] > bs) { bs = scores[e]; best = e; }
        if (forced) {           // RUNNER_MOE_REPLAY: the recorded choice
            g_replay.forced++;
            if (forced[t] != best) g_replay.differed++;
            best = forced[t] < ne ? forced[t] : best;
        }
        sel[t]  = best;
        selw[t] = probs[best];
        denom  += selw[t];
        scores[best] = -FLT_MAX;                // exclude from the next round
    }

    if (m->expert_gating == EXPERT_GATE_SOFTMAX_WEIGHT) {
        float mx = selw[0];
        for (int t = 1; t < used; t++) if (selw[t] > mx) mx = selw[t];
        float ssum = 0.0f;
        for (int t = 0; t < used; t++) { selw[t] = expf(selw[t] - mx); ssum += selw[t]; PM_IN_ORDER(ssum); }
        for (int t = 0; t < used; t++) selw[t] /= ssum;
    } else if (m->expert_norm_w) {
        // Clamped exactly as the reference: the smallest normal fp16, so a
        // degenerate all-zero row cannot divide by zero.
        if (denom < 6.103515625e-5f) denom = 6.103515625e-5f;
        for (int t = 0; t < used; t++) selw[t] /= denom;
    }
    if (m->expert_w_scale != 0.0f && m->expert_w_scale != 1.0f)
        for (int t = 0; t < used; t++) selw[t] *= m->expert_w_scale;
}

// A token's routing at sequence position `pos`: moe_route, pinned to
// RUNNER_MOE_REPLAY's record for (pos, layer) when a trace is loaded. The
// forward's routers and the training backward's recompute all route here, so
// a step's gradient runs through the experts its loss ran through (R6.68.92:
// the recompute routed unpinned while the taped forward was pinned).
static void moe_route_at(model_t *m, const layer_t *ly, const float *xin,
                         int pos, int *sel, float *selw, bool dbg_dump) {
    int used = m->n_expert_used;
    moe_route(m, ly, xin, m->n_embd, ly->n_expert, used, sel, selw, dbg_dump,
              route_replay_ids(pos, (int)(ly - m->layers), used));
}

// Gemma-4 E-series per-layer embeddings, computed once per batch before the
// layer loop (llama.cpp gemma4.cpp build_inp_per_layer + project_per_layer_inputs).
// m->ple ends up laid out [token][layer][n_embd_ple], which is exactly the
// shape per_layer_model_proj already produces, so no permute is needed.
// `x` is the scaled input embedding for the batch (stride n_embd) and `out`
// receives [token][layer][n_embd_ple]. Split out from the CPU forward so the
// CUDA path can run the same arithmetic over its own staging buffers — the
// pre-pass needs a per-token row gather+dequant from the quantized token
// table, which has no device kernel (the projection matvec alone would not
// be worth the round trip), so it stays on the host for both backends.
void model_ple_prepass(model_t *m, const int32_t *tokens, int n,
                       const float *x, float *out, float *scratch) {
    int P = m->n_embd_ple, n_embd = m->n_embd;
    size_t per_tok = (size_t)m->n_layer * P;
    const float proj_scale = 1.0f / sqrtf((float)n_embd);
    const float tok_scale  = sqrtf((float)P);
    const float mix_scale  = 1.0f / sqrtf(2.0f);

    matvec_b(m->tp, out, (int)per_tok, m->ple_model_proj, x, n_embd,
             n_embd, (int)per_tok, NULL, n);
    size_t ers = ggml_row_size(m->ple_tok_embd->type, (int)per_tok);
    for (int b = 0; b < n; b++) {
        float *dst = out + (size_t)b * per_tok;
        // Same clamp as the main embedding table: token ids are untrusted.
        int32_t id = tokens[b];
        if (id < 0 || id >= m->n_vocab) id = 0;
        dequant_row(m->ple_tok_embd->type,
                    (uint8_t *)m->ple_tok_embd->data + (size_t)id * ers,
                    scratch, (int)per_tok);
        if (m->ple_tok_embd->scale != 1.0f)
            for (int i = 0; i < (int)per_tok; i++) scratch[i] *= m->ple_tok_embd->scale;
        for (int l = 0; l < m->n_layer; l++) {
            float *slice = dst + (size_t)l * P;
            for (int i = 0; i < P; i++) slice[i] *= proj_scale;
            rmsnorm(slice, slice, m->ple_proj_norm, P, m->rms_eps);
            for (int i = 0; i < P; i++)
                slice[i] = (slice[i] + scratch[(size_t)l * P + i] * tok_scale)
                           * mix_scale;
        }
    }
}

// Decode path: one token, per selected expert SwiGLU -> weighted sum. Reads the
// normed input from xin and writes the FFN output back in place.
// Gated activation for a (Sw|Ge)GLU FFN: act(g) * u. act is SiLU for the
// llama family, the tanh-GELU approximation for gemma. One definition shared by
// the dense FFN and both MoE expert-FFN paths so a gemma-style GELU MoE cannot
// silently run SiLU math. The GPU path already selects f_gelu/f_silu the same
// way (enc_actmul / dense f-select).
static inline float gated_act(int act, float g, float u) {
    if (act == ACT_SWIGLU_OAI) {
        // gpt-oss, transcribed from llama.cpp's swiglu_oai kernel: the gate is
        // clamped ABOVE only, the up branch on BOTH sides, and the up branch
        // carries a +1 shift. alpha/limit are the constants that file pins.
        const float alpha = 1.702f, limit = 7.0f;
        float x = g < limit ? g : limit;
        float y = u < -limit ? -limit : (u > limit ? limit : u);
        // same overflow guard as silu below: -alpha*x past ~88 is UB under
        // -ffast-math. x <= -50 makes the sigmoid factor < 1e-36 anyway.
        float gl = x < -50.0f ? 0.0f : x / (1.0f + expf(alpha * -x));
        return gl * (y + 1.0f);
    }
    if (act == ACT_GELU) {
        float t = tanhf(0.7978845608f * (g + 0.044715f * g * g * g));
        return 0.5f * g * (1.0f + t) * u;
    }
    if (act == ACT_GELU_ERF)
        return 0.5f * g * (1.0f + erff(g * 0.70710678118654752f)) * u;
    // silu(g) = g / (1 + e^{-g}). fp32 expf overflows past ~x=88, and this
    // build compiles with -ffast-math, under which that overflow is UB: the
    // auto-vectorized libmvec expf returns garbage rather than +inf, and the
    // huge negative gate leaks through (observed: TildeOpen-30b's last-layer
    // gates legitimately reach |g| ~ 2.7e3, corrupting every CPU decode step
    // into <unk> emissions — GPU CUDA expf saturates properly and was
    // unaffected). Below -80, |silu| < 1.5e-33: identically zero for every
    // downstream purpose, with no UB-adjacent expf call. The positive side is
    // safe as-is: expf(-g) underflows to 0, which is defined even here.
    if (g < -80.0f) return 0.0f;
    return (g / (1.0f + expf(-g))) * u;
}

// R6.164: array helper for gated FFN activations. Under RUNNER_PORTABLE_MATH
// (where expf is an out-of-line call into the single strict pmath.o object),
// the SiLU branch evaluates p_expf(-g) in 256-float L1 chunks through
// p_expf_arr so prompt/decode FFN loops keep full SIMD speed with zero bit
// movement on T3.
static inline void gated_act_arr(int act, float *dst, const float *g, const float *u, size_t n) {
#ifdef RUNNER_PORTABLE_MATH
    if (act == ACT_SILU) {
        float buf[256];
        for (size_t i = 0; i < n; ) {
            int m = (n - i > 256) ? 256 : (int)(n - i);
            for (int j = 0; j < m; j++) buf[j] = -g[i + (size_t)j];
            p_expf_arr(buf, buf, m);
            for (int j = 0; j < m; j++) {
                float gj = g[i + (size_t)j];
                dst[i + (size_t)j] = gj < -80.0f ? 0.0f : (gj / (1.0f + buf[j])) * u[i + (size_t)j];
            }
            i += (size_t)m;
        }
        return;
    }
#endif
    for (size_t i = 0; i < n; i++) dst[i] = gated_act(act, g[i], u[i]);
}

// Shared always-on expert. A dense FFN over the SAME normed input the router
// saw, summed into the routed output. Qwen2-MoE scales it by sigmoid of a
// scalar router (llama.cpp writes that sigmoid as silu(x)/x); DeepSeek has no
// router tensor and adds the branch unscaled.
//
// `in` is the normed input the routed path consumed, kept aside because
// moe_ffn overwrites m->xb with its own output.
static void shexp_add(model_t *m, const layer_t *ly, const float *in,
                      int n, int xdim) {
    if (!ly->w_up_shexp) return;
    int ne = m->n_embd, nf = m->n_ff_shexp;
    matvec_b(m->tp, m->shexp_u, nf, ly->w_up_shexp,   in, ne, ne, nf, NULL, n);
    if (m->ffn_relu2 && !ly->w_gate_shexp) {
        // gate-less squared-ReLU shared expert (nemotron_h_moe): relu(up)^2, no
        // gate projection and no per-branch router (always-on, unscaled).
        for (size_t i = 0; i < (size_t)n * nf; i++) {
            float r = m->shexp_u[i] > 0.0f ? m->shexp_u[i] : 0.0f;
            m->shexp_g[i] = r * r;
        }
    } else {
        matvec_b(m->tp, m->shexp_g, nf, ly->w_gate_shexp, in, ne, ne, nf, NULL, n);
        gated_act_arr(m->ffn_act, m->shexp_g, m->shexp_g, m->shexp_u, (size_t)n * nf);
    }
    matvec_b(m->tp, m->shexp_o, ne, ly->w_down_shexp, m->shexp_g, nf, nf, ne, NULL, n);
    for (int b = 0; b < n; b++) {
        float gate = 1.0f;
        if (ly->ffn_gate_inp_shexp) {
            float logit = 0.0f;
            matvec_b(m->tp, &logit, 1, ly->ffn_gate_inp_shexp,
                     in + (size_t)b * ne, ne, ne, 1, NULL, 1);
            gate = sigmoid_f(logit);
        }
        float *out = m->xb + (size_t)b * xdim;
        const float *sh = m->shexp_o + (size_t)b * ne;
        for (int i = 0; i < ne; i++) out[i] += gate * sh[i];
    }
}

// RUNNER_MOE_PROBE's lookback: row b's router run again on the inputs of
// one, two and three layers back (the probe's history), each choice printed
// against the one this layer made (sel).
static void moe_probe_replay(model_t *m, const layer_t *ly, int b, const int *sel) {
    if (m->moe_probe_depth <= 0) return;
    int n_embd = m->n_embd, ne = ly->n_expert, used = m->n_expert_used;
    int layer_idx = (int)(ly - m->layers);
    size_t slotsz = (size_t)m->n_batch * n_embd;
    int max_d = m->moe_probe_depth < 3 ? m->moe_probe_depth : 3;
    for (int d = 1; d <= max_d; d++) {
        const float *h_old = m->moe_probe_hist +
                             (size_t)(d - 1) * slotsz + (size_t)b * n_embd;
        int psel[MOE_USED_MAX]; float pselw[MOE_USED_MAX];
        moe_route(m, ly, h_old, n_embd, ne, used, psel, pselw, false, NULL);
        moe_probe_emit(m->fwd_pos + b, layer_idx, d, psel, sel, used);
    }
}

// The routed experts' hidden width: the layer's own where the file gives one
// per layer (Nemotron 3.5 Bolt), else the model's; scratch is sized by the
// model's, the widest.
static inline int moe_expert_ff(const model_t *m, const layer_t *ly) {
    return ly->n_ff_exp > 0 ? ly->n_ff_exp : m->n_ff_exp;
}

// One expert row's activation into g (the down projection's input), from its
// up row u and, when the experts are gated, its gate row g. nemotron_h_moe's
// experts are gate-less: relu(up)^2, the shape its dense MLP uses. Otherwise
// gpt-oss's per-expert biases are added to this expert's own gate and up
// before the activation (its down bias comes later, before the routing
// weight scales the output: llama.cpp adds down_exps_b, then multiplies by
// the weights). Shared by the per-token and the grouped path.
NUM_STAGE void moe_expert_act_row(const model_t *m, const layer_t *ly, int e,
                                  float *g, float *u) {
    int nff = moe_expert_ff(m, ly);
    if (m->ffn_relu2) {
        for (int j = 0; j < nff; j++) {
            float r = u[j] > 0.0f ? u[j] : 0.0f;
            g[j] = r * r;
        }
        return;
    }
    if (ly->ffn_gate_exps_b)
        for (int j = 0; j < nff; j++)
            g[j] += ly->ffn_gate_exps_b[(size_t)e * nff + j];
    if (ly->ffn_up_exps_b)
        for (int j = 0; j < nff; j++)
            u[j] += ly->ffn_up_exps_b[(size_t)e * nff + j];
    gated_act_arr(m->ffn_act, g, g, u, (size_t)nff);
}

// The width the routed experts read and write: n_embd, or a LatentMoE
// layer's latent width (its router and shared expert stay at n_embd).
static inline int moe_expert_dim(const model_t *m, const layer_t *ly) {
    return ly->ffn_latent_down ? m->moe_latent : m->n_embd;
}

// Every selected expert's gate, up and down for the one token in xin (at the
// experts' width): the down outputs land in moe_dexp's rows in the router's
// order.
NUM_STAGE void moe_token_experts(model_t *m, const layer_t *ly, const float *xin,
                                 const int *sel) {
    int n_embd = moe_expert_dim(m, ly), used = m->n_expert_used;
    int nff = moe_expert_ff(m, ly);
    // Every selected expert's projections go out as a few pool dispatches
    // rather than three per expert: with ten experts a layer and 48 layers
    // that was 1,440 fork/join barriers a token on matrices that take
    // microseconds (Qwen3.8-Flash-Next on the Linux CUDA host's CPUs: the experts
    // were 49% of the token at 5.9 tok/s). Each row still runs exactly the
    // dot matvec_b gives it, the per-expert math and the ascending-expert
    // accumulation are unchanged, so the output is byte-identical to the
    // one-dispatch-per-matrix form (RUNNER_MV_FUSE=0 restores it).
    gguf_tensor gv[MOE_USED_MAX], uv[MOE_USED_MAX], dv[MOE_USED_MAX];
    for (int t = 0; t < used; t++) {
        int e = sel[t];
        uv[t] = moe_expert_weight(ly, 1, e, n_embd, nff);
        dv[t] = moe_expert_weight(ly, 2, e, n_embd, nff);
        if (!m->ffn_relu2) gv[t] = moe_expert_weight(ly, 0, e, n_embd, nff);
    }
    // phase 1: gate and up of every expert, one shared input
    {
        mv_part parts[MV_MAX_PARTS];
        int np = 0;
        for (int t = 0; t < used; t++) {
            parts[np++] = (mv_part){ m->moe_up + (size_t)t * nff, nff, &uv[t], nff, NULL };
            if (!m->ffn_relu2)
                parts[np++] = (mv_part){ m->moe_gate + (size_t)t * nff, nff, &gv[t], nff, NULL };
            if (np + 2 > MV_MAX_PARTS || t == used - 1) {
                matvec_b_parts(m->tp, parts, np, xin, n_embd, n_embd, 1);
                np = 0;
            }
        }
    }
    for (int t = 0; t < used; t++) {
        int e = sel[t];
        float *g = m->moe_gate + (size_t)t * nff, *u = m->moe_up + (size_t)t * nff;
        moe_expert_act_row(m, ly, e, g, u);
    }
    // phase 2: every expert's down projection, each from its own gated vector
    {
        mv_part parts[MV_MAX_PARTS];
        const float *xs[MV_MAX_PARTS];
        int np = 0;
        for (int t = 0; t < used; t++) {
            parts[np] = (mv_part){ m->moe_dexp + (size_t)t * n_embd, n_embd, &dv[t], n_embd, NULL };
            xs[np++] = m->moe_gate + (size_t)t * nff;
            if (np == MV_MAX_PARTS || t == used - 1) {
                matvec_b_parts_x(m->tp, parts, xs, np, nff);
                np = 0;
            }
        }
    }
}

static void moe_ffn_token(model_t *m, const layer_t *ly, float *xin) {
    int n_embd = m->n_embd, used = m->n_expert_used;
    int ed = moe_expert_dim(m, ly);
    bool probe = moe_probe_file() != NULL;
    bool trace = moe_trace_file() != NULL;
    int layer_idx = (int)(ly - m->layers);
    int   sel[MOE_USED_MAX];
    float selw[MOE_USED_MAX];
    float norms[MOE_EXPERTS_MAX];
    DT_BEGIN;
    moe_route_at(m, ly, xin, m->fwd_pos, sel, selw, true);
    route_pin_note(m->fwd_pos, layer_idx, sel, used);
    model_moe_prefetch(m, ly, sel, used);
    DT_MARK(DT_ROUTE);
    // RUNNER_MOE_PROBE: same lookback replay as gemma_route's caller — see
    // gemma_moe_ffn's comment. xin gets overwritten in place by this
    // function's last line, so the push below must happen before that, and
    // the probe's extra moe_route calls (reading history) must happen before
    // xin's real content is touched at all — both hold here since neither
    // occurs until after this block.
    if (probe) moe_probe_replay(m, ly, 0, sel);
    if (probe) moe_probe_push(m, xin, 1, n_embd, n_embd);
    // LatentMoE: the experts read the normed input projected to their width
    const float *ex = xin;
    if (ly->ffn_latent_down) {
        matvec_b(m->tp, m->moe_lat, ed, ly->ffn_latent_down, xin, n_embd,
                 n_embd, ed, NULL, 1);
        ex = m->moe_lat;
    }
    for (int i = 0; i < ed; i++) m->moe_out[i] = 0.0f;
    moe_token_experts(m, ly, ex, sel);
    for (int t = 0; t < used; t++) {
        int e = sel[t];
        float w = selw[t];
        float *d = m->moe_dexp + (size_t)t * ed;
        if (ly->ffn_down_exps_b)
            for (int i = 0; i < ed; i++)
                d[i] += ly->ffn_down_exps_b[(size_t)e * ed + i];
        if (trace) {
            float ss = 0.0f;
            for (int i = 0; i < ed; i++) ss += d[i] * d[i];
            norms[t] = sqrtf(ss);
        }
        for (int i = 0; i < ed; i++) m->moe_out[i] += w * d[i];
    }
    moe_trace_emit(m->fwd_pos, layer_idx, sel, selw, trace ? norms : NULL, used);
    act_trace_route(m->fwd_pos, layer_idx, sel, selw, used);
    if (ly->ffn_latent_up)   // the weighted sum back to n_embd
        matvec_b(m->tp, xin, n_embd, ly->ffn_latent_up, m->moe_out, ed,
                 ed, n_embd, NULL, 1);
    else
        for (int i = 0; i < n_embd; i++) xin[i] = m->moe_out[i];
}

// Every row routed (and, under RUNNER_MOE_PROBE, replayed against the layers
// before), its output row zeroed, and the probe's history pushed.
NUM_STAGE void moe_grouped_route(model_t *m, const layer_t *ly, int n, int xdim,
                                 bool probe) {
    int n_embd = m->n_embd, used = m->n_expert_used;
    for (int b = 0; b < n; b++) {
        float *xin = m->xb + (size_t)b * xdim;
        moe_route_at(m, ly, xin, m->fwd_pos + b, m->moe_sel + (size_t)b * used,
                     m->moe_selw + (size_t)b * used, true);
        route_pin_note(m->fwd_pos + b, (int)(ly - m->layers), m->moe_sel + (size_t)b * used, used);
        // RUNNER_MOE_PROBE: replay against 1/2/3 layers back, before m->xb
        // is overwritten with this layer's FFN output further below.
        if (probe) moe_probe_replay(m, ly, b, m->moe_sel + (size_t)b * used);
        int ed = moe_expert_dim(m, ly);
        float *out = m->moe_out_b + (size_t)b * ed;
        for (int i = 0; i < ed; i++) out[i] = 0.0f;
    }
    if (probe) moe_probe_push(m, m->xb, n, n_embd, xdim);
    // LatentMoE: every row's expert input, projected once for the batch
    if (ly->ffn_latent_down)
        matvec_b(m->tp, m->moe_lat, m->moe_latent, ly->ffn_latent_down, m->xb,
                 xdim, n_embd, m->moe_latent, NULL, n);
}

// Prefill knows the WHOLE batch's routing before any expert runs, so this
// is the one place the prefetch gets real lead time: hand the union of
// selected experts to the OS up front and the reads overlap the compute
// that follows. Decode has no such luxury — routing there is inherently
// just-in-time.
static void moe_grouped_prefetch(model_t *m, const layer_t *ly, int n) {
    int used = m->n_expert_used;
    if (m->moe_prefetch) {
        int un[256], nun = 0;
        for (int b = 0; b < n; b++) {
            const int *sel = m->moe_sel + (size_t)b * used;
            for (int t = 0; t < used; t++) {
                int e = sel[t], seen = 0;
                for (int k = 0; k < nun; k++) if (un[k] == e) { seen = 1; break; }
                if (!seen && nun < (int)(sizeof(un) / sizeof(*un))) un[nun++] = e;
            }
        }
        model_moe_prefetch(m, ly, un, nun);
    }
}

// Expert e over every row routed to it: the rows gathered, one batched
// gate, up and down, the activation per row, and each row's output parked
// in that row's router slot (moe_dall), so the sum below keeps the router's
// order.
NUM_STAGE void moe_grouped_expert(model_t *m, const layer_t *ly, int e, int n,
                                  int xdim, bool trace) {
    int n_embd = moe_expert_dim(m, ly), used = m->n_expert_used;
    int nff = moe_expert_ff(m, ly);
    int cnt = 0;
    // the experts' input rows: the normed input, or its latent projection
    const float *src = ly->ffn_latent_down ? m->moe_lat : m->xb;
    int sdim = ly->ffn_latent_down ? n_embd : xdim;
    for (int b = 0; b < n; b++) {
        const int   *sel  = m->moe_sel  + (size_t)b * used;
        const float *selw = m->moe_selw + (size_t)b * used;
        for (int t = 0; t < used; t++) {
            if (sel[t] != e) continue;
            m->moe_gidx[cnt] = b;
            m->moe_gw[cnt]   = selw[t];
            memcpy(m->moe_gath + (size_t)cnt * n_embd,
                   src + (size_t)b * sdim, (size_t)n_embd * sizeof(float));
            cnt++;
            break;                                   // top-k experts are distinct
        }
    }
    if (cnt == 0) return;
    gguf_tensor uv = moe_expert_weight(ly, 1, e, n_embd, nff);
    gguf_tensor dv = moe_expert_weight(ly, 2, e, n_embd, nff);
    matvec_b(m->tp, m->moe_up_b,   nff, &uv, m->moe_gath,
             n_embd, n_embd, nff, NULL, cnt);
    const float *db = ly->ffn_down_exps_b
                        ? ly->ffn_down_exps_b + (size_t)e * n_embd : NULL;
    if (!m->ffn_relu2) {
        gguf_tensor gv = moe_expert_weight(ly, 0, e, n_embd, nff);
        matvec_b(m->tp, m->moe_gate_b, nff, &gv, m->moe_gath,
                 n_embd, n_embd, nff, NULL, cnt);
    }
    for (int c = 0; c < cnt; c++)
        moe_expert_act_row(m, ly, e, m->moe_gate_b + (size_t)c * nff,
                           m->moe_up_b + (size_t)c * nff);
    matvec_b(m->tp, m->moe_dexp_b, n_embd, &dv, m->moe_gate_b,
             nff, nff, n_embd, NULL, cnt);
    for (int c = 0; c < cnt; c++) {
        int b = m->moe_gidx[c];
        float *out = m->moe_out_b + (size_t)b * n_embd;
        const float *dx = m->moe_dexp_b + (size_t)c * n_embd;
        float w = m->moe_gw[c];
        if (trace) {
            float ss = 0.0f;
            if (db) for (int i = 0; i < n_embd; i++) { float v = dx[i] + db[i]; ss += v * v; }
            else    for (int i = 0; i < n_embd; i++) ss += dx[i] * dx[i];
            // this expert is at whichever slot t routed token b picked it
            // (sel[t]==e) — moe_route's slots are few, a linear search is
            // cheap and only runs when tracing is already on
            const int *sel = m->moe_sel + (size_t)b * used;
            for (int t = 0; t < used; t++)
                if (sel[t] == e) { m->moe_trace_norms[(size_t)b * used + t] = sqrtf(ss); break; }
        }
        (void)out; (void)w;
        // park this expert's output in the token's router slot
        {
            const int *sel = m->moe_sel + (size_t)b * used;
            int t = 0;
            while (t < used - 1 && sel[t] != e) t++;
            float *slot = m->moe_dall + ((size_t)b * used + t) * n_embd;
            if (db) for (int i = 0; i < n_embd; i++) slot[i] = dx[i] + db[i];
            else    memcpy(slot, dx, sizeof(float) * (size_t)n_embd);
        }
    }
}

NUM_STAGE void moe_grouped_sum(model_t *m, const layer_t *ly, int n, int xdim,
                               bool trace) {
    int n_embd = moe_expert_dim(m, ly), used = m->n_expert_used;
    int layer_idx = (int)(ly - m->layers);
    // per token, the experts in the router's order: the per-token path's sum
    for (int b = 0; b < n; b++) {
        float *out = m->moe_out_b + (size_t)b * n_embd;
        const float *selw = m->moe_selw + (size_t)b * used;
        for (int t = 0; t < used; t++) {
            const float *d = m->moe_dall + ((size_t)b * used + t) * n_embd;
            float w = selw[t];
            for (int i = 0; i < n_embd; i++) out[i] += w * d[i];
        }
    }
    if (trace)
        for (int b = 0; b < n; b++)
            moe_trace_emit(m->fwd_pos + b, layer_idx, m->moe_sel + (size_t)b * used,
                           m->moe_selw + (size_t)b * used,
                           m->moe_trace_norms + (size_t)b * used, used);
    for (int b = 0; b < n; b++)
        act_trace_route(m->fwd_pos + b, layer_idx, m->moe_sel + (size_t)b * used,
                        m->moe_selw + (size_t)b * used, used);
    if (ly->ffn_latent_up)   // every row's weighted sum back to n_embd
        matvec_b(m->tp, m->xb, xdim, ly->ffn_latent_up, m->moe_out_b, n_embd,
                 n_embd, m->n_embd, NULL, n);
    else
    for (int b = 0; b < n; b++)
        memcpy(m->xb + (size_t)b * xdim, m->moe_out_b + (size_t)b * n_embd,
               (size_t)n_embd * sizeof(float));
}

// Prefill path: route every token, then run each expert ONCE over all the
// tokens routed to it as a single batched matmul (the weight rows dequantize
// once and stream across every token) instead of one token at a time. Same
// math as the per-token path — the router, SwiGLU, and weights are identical,
// and each token sums its experts in the ROUTER's order (moe_dall holds the
// per-expert outputs until the whole layer has run), exactly the per-token
// accumulation. Below MV_SMALL_BATCH rows per expert the dots are the
// per-token dots too (outside a CPU-only prompt's prefill, which takes the
// batch route at every width, R3.60), so a speculation verify batch (K+1 rows) is byte-equal
// to decoding its rows one at a time; the ascending-expert order this path
// used before was not (Qwen3.8-Flash-Next --draft-lookup changed the greedy
// text, 2026-10-07). Big prefill throughput win; decode is untouched.
static void moe_ffn_grouped(model_t *m, const layer_t *ly, int n, int xdim) {
    bool probe = moe_probe_file() != NULL;
    bool trace = moe_trace_file() != NULL;
    moe_grouped_route(m, ly, n, xdim, probe);
    moe_grouped_prefetch(m, ly, n);
    for (int e = 0; e < ly->n_expert; e++)
        moe_grouped_expert(m, ly, e, n, xdim, trace);
    moe_grouped_sum(m, ly, n, xdim, trace);
}

// gemma-4 fused gate_up expert slice for expert e: {n_embd, 2*n_ff_exp} (first
// n_ff_exp rows are gate, next n_ff_exp are up). Offset from n_embd/n_ff_exp/e
// metadata (shape-validated at load, RNC-1).
static gguf_tensor gemma_gate_up_weight(const layer_t *ly, int e, int n_embd,
                                        int n_ff_exp) {
    gguf_tensor *base = ly->ffn_gate_up_exps;
    size_t rs = ggml_row_size(base->type, n_embd);
    gguf_tensor v = *base;
    v.data = (uint8_t *)base->data + (size_t)e * (2 * (size_t)n_ff_exp) * rs;
    return v;
}

// Gemma-4's routed-branch router, alone: weightless-rmsnorm(h) [rss over h,
// no learned weight] * (1/sqrt(n_embd)) * gate_inp_scale -> matvec
// ffn_gate_inp -> softmax -> top-k. Factored out of gemma_moe_ffn's inline
// router so RUNNER_MOE_PROBE can replay layer `ly`'s router against an
// earlier layer's hidden state `h` without a second, driftable copy of the
// math. `dbg_dump` reproduces the original moe-logits ACT dump exactly where
// the inline version fired it (pre-softmax, real router call only — probe
// replays never dump). Uses m->moe_logits as scratch, like the original.
static void gemma_route(model_t *m, const layer_t *ly, const float *h,
                         int n_embd, int ne, int used, int *sel, float *selw,
                         bool dbg_dump, const int *forced) {
    float *rin = m->gemma_scr + 3 * (size_t)n_embd;
    float inv = 1.0f / sqrtf((float)n_embd);
    float rss = 0.0f;
    for (int i = 0; i < n_embd; i++) rss += h[i] * h[i];
    rss = 1.0f / sqrtf(rss / n_embd + m->rms_eps);
    for (int i = 0; i < n_embd; i++)
        rin[i] = h[i] * rss * inv * (ly->gate_inp_scale ? ly->gate_inp_scale[i] : 1.0f);
    matvec_b(m->tp, m->moe_logits, ne, ly->ffn_gate_inp, rin, n_embd, n_embd, ne, NULL, 1);
    // Router logits before the softmax, matching llama.cpp's
    // ffn_moe_logits-N so an expert-selection flip can be seen directly.
    if (dbg_dump && dbg_act_now())
        dbg_stat("moe-logits", (int)(ly - m->layers), m->moe_logits, ne);
    float mx = m->moe_logits[0];
    for (int e = 1; e < ne; e++) if (m->moe_logits[e] > mx) mx = m->moe_logits[e];
    float ssum = 0.0f;
    for (int e = 0; e < ne; e++) { float p = expf(m->moe_logits[e] - mx); m->moe_logits[e] = p; ssum += p; PM_IN_ORDER(ssum); }
    for (int e = 0; e < ne; e++) m->moe_logits[e] /= ssum;
    if (forced) route_replay_note((int)(ly - m->layers), m->moe_logits, ne, used, forced);
    float denom = 0.0f;
    for (int t = 0; t < used; t++) {
        int best = 0; float bp = -1.0f;
        for (int e = 0; e < ne; e++) if (m->moe_logits[e] > bp) { bp = m->moe_logits[e]; best = e; }
        if (forced) {           // RUNNER_MOE_REPLAY: the recorded choice
            g_replay.forced++;
            if (forced[t] != best) g_replay.differed++;
            if (forced[t] < ne) { best = forced[t]; bp = m->moe_logits[best]; }
        }
        sel[t] = best; selw[t] = bp; denom += bp; m->moe_logits[best] = -1.0f;
    }
    for (int t = 0; t < used; t++) selw[t] /= denom;
}

// gemma-4 dual-branch MoE FFN for one layer: a dense GELU shared expert AND a
// routed top-k GELU expert set, each with its own pre/post RMSNorm sandwich,
// summed. attn_out is m->x (post-attention residual); writes the sum to m->xb
// (the caller then applies post_ffw_norm + the residual add). Per token; decode
// is n==1. Verified token-identical to llama.cpp gemma4.cpp.
static void gemma_moe_ffn(model_t *m, const layer_t *ly, int n, int xdim) {
    int n_embd = m->n_embd, ne = ly->n_expert, used = m->n_expert_used;
    int nff = m->n_ff_exp, dff = ly->n_ff;          // dff = dense shared-FFN size
    bool probe = moe_probe_file() != NULL;
    bool trace = moe_trace_file() != NULL;
    int layer_idx = (int)(ly - m->layers);
    for (int b = 0; b < n; b++) {
        const float *attn = m->x + (size_t)b * n_embd;
        float *xn = m->gemma_scr, *mlp = xn + n_embd, *xn2 = mlp + n_embd;
        // --- dense shared MLP: rmsnorm(ffn_norm) -> GELU SwiGLU -> post_ffw_norm_1
        rmsnorm(xn, attn, ly->ffn_norm_w, n_embd, m->rms_eps);
        matvec_b(m->tp, m->hb,  dff, ly->w_gate, xn, n_embd, n_embd, dff, NULL, 1);
        matvec_b(m->tp, m->hb2, dff, ly->w_up,   xn, n_embd, n_embd, dff, NULL, 1);
        for (int j = 0; j < dff; j++) m->hb[j] = gated_act(ACT_GELU, m->hb[j], m->hb2[j]);
        matvec_b(m->tp, mlp, n_embd, ly->w_down, m->hb, dff, dff, n_embd, NULL, 1);
        rmsnorm(mlp, mlp, ly->ffn_post_norm1_w, n_embd, m->rms_eps);
        // --- routed experts: pre-norm the branch input (still needed as the
        //     expert FFN's own input — the router below uses a SEPARATE
        //     weightless norm of attn_out, computed inside gemma_route)
        rmsnorm(xn2, attn, ly->ffn_pre_norm2_w, n_embd, m->rms_eps);
        int sel[MOE_USED_MAX]; float selw[MOE_USED_MAX], norms[MOE_EXPERTS_MAX];
        gemma_route(m, ly, attn, n_embd, ne, used, sel, selw, b == n - 1,
                    route_replay_ids(m->fwd_pos + b, layer_idx, used));
        route_pin_note(m->fwd_pos + b, layer_idx, sel, used);
        model_moe_prefetch(m, ly, sel, used);
        // RUNNER_MOE_PROBE: replay THIS layer's router against the 1/2/3
        // layers-back hidden state instead of attn, and record whether that
        // earlier-and-cheaper prediction covers what attn's router actually
        // picked. moe_probe_depth counts how many prior layers this forward
        // call has pushed so far (capped at 3; 0 at layer 0).
        if (probe && m->moe_probe_depth > 0) {
            size_t slotsz = (size_t)m->n_batch * n_embd;
            int max_d = m->moe_probe_depth < 3 ? m->moe_probe_depth : 3;
            for (int d = 1; d <= max_d; d++) {
                const float *h_old = m->moe_probe_hist +
                                     (size_t)(d - 1) * slotsz + (size_t)b * n_embd;
                int psel[MOE_USED_MAX]; float pselw[MOE_USED_MAX];
                gemma_route(m, ly, h_old, n_embd, ne, used, psel, pselw, false, NULL);
                moe_probe_emit(m->fwd_pos + b, layer_idx, d, psel, sel, used);
            }
        }
        if (dbg_act_now() && b == n - 1) {
            fprintf(stderr, "ACT L%-3d %-16s", (int)(ly - m->layers), "moe-experts");
            for (int t = 0; t < used; t++)
                fprintf(stderr, " %d(%.4f)", sel[t], selw[t]);
            fprintf(stderr, "\n");
        }
        for (int i = 0; i < n_embd; i++) m->moe_out[i] = 0.0f;
        for (int t = 0; t < used; t++) {
            int e = sel[t];
            gguf_tensor guv = gemma_gate_up_weight(ly, e, n_embd, nff);
            matvec_b(m->tp, m->hb, 2 * nff, &guv, xn2, n_embd, n_embd, 2 * nff, NULL, 1);
            for (int j = 0; j < nff; j++)
                m->moe_gate[j] = gated_act(ACT_GELU, m->hb[j], m->hb[nff + j]);
            gguf_tensor dv = moe_expert_weight(ly, 2, e, n_embd, nff);
            matvec_b(m->tp, m->moe_dexp, n_embd, &dv, m->moe_gate, nff, nff, n_embd, NULL, 1);
            if (trace) {
                float ss = 0.0f;
                for (int i = 0; i < n_embd; i++) ss += m->moe_dexp[i] * m->moe_dexp[i];
                norms[t] = sqrtf(ss);
            }
            float sc = selw[t] * (ly->down_exps_scale ? ly->down_exps_scale[e] : 1.0f);
            for (int i = 0; i < n_embd; i++) m->moe_out[i] += sc * m->moe_dexp[i];
        }
        moe_trace_emit(m->fwd_pos + b, layer_idx, sel, selw, trace ? norms : NULL, used);
        act_trace_route(m->fwd_pos + b, layer_idx, sel, selw, used);
        rmsnorm(m->moe_out, m->moe_out, ly->ffn_post_norm2_w, n_embd, m->rms_eps);
        // --- combine
        float *out = m->xb + (size_t)b * xdim;
        for (int i = 0; i < n_embd; i++) out[i] = mlp[i] + m->moe_out[i];
    }
    if (probe) moe_probe_push(m, m->x, n, n_embd, n_embd);
}

// Sparse-MoE FFN for one layer. Decode (n==1) keeps the exact per-token path;
// prefill (n>1) groups tokens by shared expert for throughput.
static void moe_ffn(model_t *m, const layer_t *ly, int n, int xdim) {
    if (n <= 1) { moe_ffn_token(m, ly, m->xb); return; }
    moe_ffn_grouped(m, ly, n, xdim);
}

static void ple4_block(model_t *m, const layer_t *ly, const int32_t *tokens, int n, int pos);

// qwen4exp device boundary: the PLE block on the host, over the wide
// residual rows the device copied into m->x_hc (n rows of hc * n_embd).
bool model_ple4_block_host(model_t *m, int layer, const int32_t *tokens, int n, int pos) {
    if (!m || !m->hyper_conn || layer < 0 || layer >= m->n_layer || !tokens) return false;
    layer_t *ly = &m->layers[layer];
    if (!ly->ple4) return true;
    ple4_block(m, ly, tokens, n, pos);
    return true;
}

// ---- recurrent-state cache seam (SSM tracer 4) -------------------------
//
// The persistent recurrent state is two buffers, both indexed [layer][...] and
// summed only within a layer, so the whole-buffer byte size is all a snapshot
// needs. conv_dim is identical in value across the three arches; the SSD/
// DeltaNet state per head differs: qwen35 keeps a [hv x hv] DeltaNet matrix,
// Mamba-2 (granite/nemotron) keeps an [hd x ds] state (hd == hv). These match
// the two calloc sites in runtime_buffers exactly.
static size_t recurrent_conv_bytes(const model_t *m) {
    int conv_dim = 2 * m->ssm.state * m->ssm.groups + m->ssm.inner;
    return sizeof(float) * model_rec_count(m) *
           (size_t)(m->ssm.conv_kernel - 1) * (size_t)conv_dim;
}
// qwen4exp: the PLE block's dilated causal conv reads the (K-1)*ngram rows
// before the current one, kept in ple4_conv_hist across forwards. That window
// is recurrent state like the DeltaNet fold -- a rollback that restored the
// fold but not the window left the next nine tokens reading a history that
// included the rejected drafts (Qwen3.8-Flash-Next --draft-lookup changed the
// greedy text, 2026-10-07) -- so every reset/snapshot/blob/mark below carries
// it. Host-side on every backend (the PLE block runs on the host).
static size_t recurrent_ple_bytes(const model_t *m) {
    if (!m->hyper_conn || m->ple4_layer < 0 || !m->ple4_conv_hist) return 0;
    return sizeof(float) * (size_t)(m->ple4_conv_kernel - 1) * (size_t)m->ple4_ngram *
           (size_t)m->hc_count * (size_t)m->n_embd;
}
static size_t recurrent_state_bytes(const model_t *m) {
    // lfm2 has no SSD state: its whole recurrent state is the conv ring. A
    // one-float stand-in keeps every reset/snapshot/mark/keep path uniform.
    if (m->lfm2) return sizeof(float);
    int hv = m->ssm.inner / m->ssm.v_heads;
    size_t per_head = m->qwen35 ? (size_t)hv * (size_t)hv
                                : (size_t)hv * (size_t)m->ssm.state;
    return sizeof(float) * model_rec_count(m) *
           (size_t)m->ssm.v_heads * per_head;
}

int model_experts_on_host(const model_t *m, int *total) {
    // Inkling's engine runs its own CUDA handle and leaves m->gpu NULL, so it counts its own stacks
    return m && m->ink2 ? model_inkling2_cuda_host_stacks(m, total) : -1;
}

bool model_has_recurrent(const model_t *m) {
    // inkling2_loop's short-convolution histories are a fold too; it declines every snapshot below, so a rewind
    // re-prefills from position 0
    if (m && m->ink2) return true;
    return m && (m->qwen35 || m->granite_hybrid || m->nemotron_h || m->lfm2) &&
           m->ssm_conv_state && m->ssm_state_mem;
}
// The SSM fold the functions below keep (conv ring, SSD state, PLE window): every recurrent model's but
// inkling2_loop's. inkling2_loop counts as recurrent above only so the engine re-prefills instead of rewinding part of
// the way; its histories live in its own cache (ink2_cache), and it has no SSM heads to size a fold by (R4.48.21: the
// blob save divided by them and a context pin on a served inkling2_loop file died of SIGFPE). One predicate, so a
// fold function cannot forget the exclusion.
static bool rec_fold(const model_t *m) { return model_has_recurrent(m) && !m->ink2; }
// R4.48.57: whether a session image of this model can be resumed at all, the ONE predicate the image's reader
// (engine_state_load) and every writer (engine_state_save, --session-out / --suspend-after at the start, the server's
// POST /v1/runner/sessions) ask, so they cannot drift apart: no recurrent state the image does not carry (inkling2_loop's short-convolution histories live in its own cache: rec_fold). A ring with a gap
// below its span depends on the run (a rewind), and engine_state_save refuses that one when it arises
bool model_state_resumable(const model_t *m) {
    return m && (!model_has_recurrent(m) || rec_fold(m)) && !model_qsa_state_live(m);
}

bool model_qsa_state_live(const model_t *m) { return m && m->qsa_kraw; }

void model_recurrent_reset(model_t *m) {
    if (!rec_fold(m)) return;   // inkling2: the next forward at 0 starts over
    memset(m->ssm_conv_state, 0, recurrent_conv_bytes(m));
    memset(m->ssm_state_mem, 0, recurrent_state_bytes(m));
    if (m->train_gpu) gpu_train_dn_reset(m);   // the states a step keeps there
    if (recurrent_ple_bytes(m)) memset(m->ple4_conv_hist, 0, recurrent_ple_bytes(m));
    m->ssm_snap_pos = -1;   // a fresh sequence: no earlier fold to restore
    m->ssm_mark_pos = -1;   // and the mark was over the sequence being dropped
}

bool model_recurrent_snapshot(model_t *m, int pos) {
    if (!rec_fold(m) || !m->ssm_conv_snap || !m->ssm_state_snap)
        return false;
    size_t pb = recurrent_ple_bytes(m);
    if (pb && !m->ple4_hist_snap && !(m->ple4_hist_snap = malloc(pb))) return false;
    if (m->gpu) {
        // the device fold is rolled back from its own pre-forward copy
        // (gpu_recurrent_rollback); only the host-side PLE window is copied
        if (!gpu_recurrent_rollback_mark(m)) return false;
    } else {
        memcpy(m->ssm_conv_snap, m->ssm_conv_state, recurrent_conv_bytes(m));
        memcpy(m->ssm_state_snap, m->ssm_state_mem, recurrent_state_bytes(m));
    }
    if (pb) memcpy(m->ple4_hist_snap, m->ple4_conv_hist, pb);
    m->ssm_snap_pos = pos;
    return true;
}

bool model_recurrent_restore(model_t *m, int pos) {
    if (!rec_fold(m) || !m->ssm_conv_snap || !m->ssm_state_snap)
        return false;
    if (pos < 0 || m->ssm_snap_pos != pos) return false;   // fold not sliceable
    if (m->gpu) {
        if (!gpu_recurrent_rollback(m)) { m->ssm_snap_pos = -1; return false; }
    } else {
        memcpy(m->ssm_conv_state, m->ssm_conv_snap, recurrent_conv_bytes(m));
        memcpy(m->ssm_state_mem, m->ssm_state_snap, recurrent_state_bytes(m));
    }
    if (recurrent_ple_bytes(m) && m->ple4_hist_snap)
        memcpy(m->ple4_conv_hist, m->ple4_hist_snap, recurrent_ple_bytes(m));
    return true;
}

bool model_recurrent_restore_row(model_t *m, int r) {
    if (!rec_fold(m) || r < 0) return false;
    if (recurrent_ple_bytes(m) && (!m->ple4_hist_keep || r >= m->ple4_keep_n)) return false;
    if (m->gpu) {
        if (!gpu_recurrent_restore_row(m, r)) return false;
    } else {
        if (!(m->qwen35 || m->granite_hybrid || m->nemotron_h) || !m->ssm_conv_keep ||
            r >= m->ssm_keep_n)
            return false;
        size_t cb = recurrent_conv_bytes(m), sb = recurrent_state_bytes(m);
        memcpy(m->ssm_conv_state, (const char *)m->ssm_conv_keep + (size_t)r * cb, cb);
        memcpy(m->ssm_state_mem, (const char *)m->ssm_state_keep + (size_t)r * sb, sb);
        m->ssm_keep_n = 0;
    }
    if (recurrent_ple_bytes(m)) {
        size_t hcd = (size_t)m->hc_count * m->n_embd;
        memcpy(m->ple4_conv_hist, m->ple4_hist_keep + (size_t)(r + 1) * hcd, recurrent_ple_bytes(m));
        m->ple4_keep_n = 0;
    }
    m->ssm_snap_pos = -1;   // the round-start rollback point is behind us now
    return true;
}

// Serialize/restore the recurrent fold to/from a caller-owned byte buffer, so
// the prefix cache can store the fold beside the KV rows and restore it on an
// EXACT full-prefix hit (tracer 5). The fold is a fixed-size, position-keyed
// blob (conv ring + SSD state), not sliceable — so a caller may only load it at
// the exact position it was saved. 0 bytes when the model has no recurrent state.
size_t model_recurrent_blob_bytes(const model_t *m) {
    if (!rec_fold(m)) return 0;
    return recurrent_conv_bytes(m) + recurrent_state_bytes(m) + recurrent_ple_bytes(m);
}

bool model_recurrent_blob_save(const model_t *m, uint8_t *dst) {
    if (!rec_fold(m)) return false;
    // a device-resident fold (CUDA) is pulled through the host buffers first,
    // the same seam the turn mark uses; the host rows of the offloaded layers
    // are otherwise stale (R4.26.7: prefix reuse for recurrent models on the
    // device, so an agent turn re-prefills only its new tokens)
    if (m->gpu && !gpu_recurrent_download((model_t *)m)) return false;
    size_t cb = recurrent_conv_bytes(m), sb = recurrent_state_bytes(m);
    memcpy(dst, m->ssm_conv_state, cb);
    memcpy(dst + cb, m->ssm_state_mem, sb);
    if (recurrent_ple_bytes(m)) memcpy(dst + cb + sb, m->ple4_conv_hist, recurrent_ple_bytes(m));
    return true;
}

bool model_recurrent_blob_load(model_t *m, const uint8_t *src,
                               const int32_t *toks, int n) {
    if (!rec_fold(m)) return false;
    // qwen4exp: the PLE block hashes each token's n-grams with the token's predecessors, read from the token history
    // the feed writes (ple4_prev, ple4_rows), which the blob does not hold: a fold installed without the tokens it
    // was taken over would leave the next ngram - 1 tokens hashing another sequence's, or none, so it is refused
    // before anything changes (see below for the rebuild)
    if (m->ple4_prev && (!toks || n < 1 || n > m->n_ctx)) return false;
    size_t cb = recurrent_conv_bytes(m), sb = recurrent_state_bytes(m);
    memcpy(m->ssm_conv_state, src, cb);
    memcpy(m->ssm_state_mem, src + cb, sb);
    if (recurrent_ple_bytes(m)) memcpy(m->ple4_conv_hist, src + cb + sb, recurrent_ple_bytes(m));
    m->ssm_snap_pos = -1;   // a freshly installed fold has no earlier snapshot
    // The fold is another sequence's now: the record of the tokens this model
    // was fed (model.h, seq) becomes that sequence, or nothing when the
    // caller cannot name it. Left as it was, a later rebuild fed the previous
    // sequence's tokens under this one's continuation (R6.68.104).
    m->seq_n = 0;
    if (toks && n > 0 && n <= m->n_ctx && m->gpu && m->ssm_state_backend &&
        (m->seq || (m->seq = malloc(sizeof(int32_t) * (size_t)m->n_ctx)))) {
        memcpy(m->seq, toks, sizeof(int32_t) * (size_t)n);
        m->seq_n = n;
    }
    // and the tokens the fold was taken over become that history: left as it was, the first ngram - 1 tokens after
    // a fork hashed the slot's previous prompt's tokens, or, in a new process, none (R4.48.22.1: an imported
    // context, a pin forked after a longer prompt and the automatic prefix tier's fork each answered about 1e-4 off
    // the cold prefill). Positions from n on are written by the feed before any token reads them.
    if (m->ple4_prev) memcpy(m->ple4_prev, toks, sizeof(int32_t) * (size_t)n);
    // and pushed back onto the device layers (see blob_save)
    if (m->gpu && !gpu_recurrent_upload(m)) return false;
    return true;
}

// ---- turn mark (tracer 7) -------------------------------------------------
//
// Same two buffers as the snapshot, one more copy, one owner: the prompt
// boundary. The difference from the snapshot is where the live fold is. The
// snapshot is host-only (spec-decode is refused on a device-resident fold, so
// it never needed more); the mark is what makes a GPU-offloaded recurrent
// slot resume at all, so it moves the device layers' state through the host
// buffers on both edges. Layers past gpu_layers already fold on the host and
// their buffer rows are live; the backend copies only its own layers.
bool model_recurrent_mark(model_t *m, int pos) {
    if (!rec_fold(m) || pos < 0) return false;
    if (!m->ssm_conv_mark || !m->ssm_state_mark) {
        free(m->ssm_conv_mark); free(m->ssm_state_mark);
        m->ssm_conv_mark  = malloc(recurrent_conv_bytes(m) ? recurrent_conv_bytes(m) : 1);
        m->ssm_state_mark = malloc(recurrent_state_bytes(m));
        if (!m->ssm_conv_mark || !m->ssm_state_mark) {
            free(m->ssm_conv_mark); free(m->ssm_state_mark);
            m->ssm_conv_mark = m->ssm_state_mark = NULL;
            m->ssm_mark_pos = -1;
            return false;
        }
    }
    size_t pb = recurrent_ple_bytes(m);
    if (pb && !m->ple4_hist_mark && !(m->ple4_hist_mark = malloc(pb))) return false;
    m->ssm_mark_pos = -1;
    if (m->gpu && !gpu_recurrent_download(m)) return false;
    memcpy(m->ssm_conv_mark, m->ssm_conv_state, recurrent_conv_bytes(m));
    memcpy(m->ssm_state_mark, m->ssm_state_mem, recurrent_state_bytes(m));
    if (pb) memcpy(m->ple4_hist_mark, m->ple4_conv_hist, pb);
    m->ssm_mark_pos = pos;
    return true;
}

int model_recurrent_mark_pos(const model_t *m) {
    if (!rec_fold(m) || !m->ssm_conv_mark || !m->ssm_state_mark)
        return -1;
    return m->ssm_mark_pos;
}

bool model_recurrent_restore_mark(model_t *m) {
    if (model_recurrent_mark_pos(m) < 0) return false;
    memcpy(m->ssm_conv_state, m->ssm_conv_mark, recurrent_conv_bytes(m));
    memcpy(m->ssm_state_mem, m->ssm_state_mark, recurrent_state_bytes(m));
    if (recurrent_ple_bytes(m) && m->ple4_hist_mark)
        memcpy(m->ple4_conv_hist, m->ple4_hist_mark, recurrent_ple_bytes(m));
    m->ssm_snap_pos = -1;   // the rollback slot described the abandoned tail
    if (m->gpu && !gpu_recurrent_upload(m)) {
        m->ssm_mark_pos = -1;   // the device fold is undefined: caller recomputes
        return false;
    }
    return true;
}

void model_recurrent_mark_drop(model_t *m) {
    if (m) m->ssm_mark_pos = -1;
}

// ------------------------------------------------ LoRA adapters (adaptation D2)
// Frozen quantized base + small f32 low-rank deltas, applied on the CPU dense
// projections as y += scale * B(Ax) right after each base matvec — the base
// weights and their kernels are untouched, which is what keeps every existing
// identity gate meaningful for adapted runs too.
#define LORA_R_MAX 512
struct lora_w {
    float *a, *b;   // a: [r][n_in] row-major, b: [n_out][r] row-major
    float *ga, *gb; // D3 gradient accumulators, same shapes (NULL until used)
    float *ma, *va, *mb, *vb;  // D4 AdamW first/second moments (lazy)
    int    r;       // 0 = no adapter on this slot
    float  scale;   // (alpha / r) * user scale, folded at load
    float  scale_saved;  // model_lora_bypass parks `scale` here
};

static const char *const lora_slot_name[LW_SLOTS] = {
    "attn_q", "attn_k", "attn_v", "attn_output",
    "ffn_gate", "ffn_up", "ffn_down",
    "attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "ssm_out",
};


// Every buffer an adapter table can hold, then the table ([n_layer][LW_SLOTS];
// the gradient and moment buffers stay NULL on a table that never trained).
// The one release for owned, per-request and half-built tables alike.
static void lora_tab_free(struct lora_w *tab, int n_layer) {
    if (!tab) return;
    for (int l = 0; l < n_layer; l++)
        for (int s = 0; s < LW_SLOTS; s++) {
            struct lora_w *lw = &tab[(size_t)l * LW_SLOTS + s];
            free(lw->a);
            free(lw->b);
            free(lw->ga);
            free(lw->gb);
            free(lw->ma);
            free(lw->va);
            free(lw->mb);
            free(lw->vb);
        }
    free(tab);
}

static int lora_n_layer(const model_t *m);

void model_lora_free(model_t *m) {
    if (m->gpu) gpu_lora_unbind(m);
    if (m->lora_borrowed) {
        // a per-request adapter (R8.6) belongs to the server's adapter set
        m->lora = NULL;
        m->lora_id = 0;
        m->lora_borrowed = false;
        return;
    }
    if (!m->lora) return;
    lora_tab_free(m->lora, lora_n_layer(m));
    m->lora = NULL;
    m->lora_id = 0;
}

// Attach an owned table as m's adapter, releasing whatever was attached
// (owned or borrowed), under the identity the prefix cache keys on.
static void lora_attach_owned(model_t *m, struct lora_w *tab, float alpha,
                              uint64_t id) {
    model_lora_free(m);
    m->lora = tab;
    m->lora_alpha = alpha;
    m->lora_id = id;
}

// The low-rank delta for one projection: t = A x (r dots), y += scale * B t.
// Explicit fmaf accumulation in a fixed sequential order: the adapter path
// must be as reproducible as the base kernels it rides beside. Each t[k] is
// a chain over i ascending from 0, each y[j]'s sum a chain over k ascending
// from 0, then one fmaf into y[j]. The loops run up to 8 of those
// independent chains side by side (8, then 4, 2 and 1 at an edge, each
// width a constant so its accumulators stay in registers); one at a time,
// every chain waited on its own fmaf latency (2-3 GFLOP/s a thread).
static inline __attribute__((always_inline)) void
la_t_blk(const float *a, int n_in, const float *xr, float *t, int kb, int nk) {
    float acc[8] = { 0 };
    for (int i = 0; i < n_in; i++) {
        float xv = xr[i];
        for (int k = 0; k < nk; k++)
            acc[k] = fmaf(a[(size_t)(kb + k) * n_in + i], xv, acc[k]);
    }
    for (int k = 0; k < nk; k++) t[kb + k] = acc[k];
}

static inline __attribute__((always_inline)) void
la_y_blk(const float *b, int r, const float *t, float *yr, int jb, int nj,
         float s) {
    float acc[8] = { 0 };
    for (int k = 0; k < r; k++) {
        float tk = t[k];
        for (int u = 0; u < nj; u++)
            acc[u] = fmaf(b[(size_t)(jb + u) * r + k], tk, acc[u]);
    }
    for (int u = 0; u < nj; u++) yr[jb + u] = fmaf(s, acc[u], yr[jb + u]);
}

static int la_width(int n) { return n >= 8 ? 8 : n >= 4 ? 4 : n >= 2 ? 2 : 1; }

static void lora_apply(const struct lora_w *lw, float *y, int ys,
                       const float *xin, int xs, int n_in, int n_out, int nb) {
    if (!lw->r) return;
    int r = lw->r;
    float t[LORA_R_MAX];
    for (int bb = 0; bb < nb; bb++) {
        const float *xr = xin + (size_t)bb * xs;
        float *yr = y + (size_t)bb * ys;
        for (int kb = 0, w; kb < r; kb += w) {
            switch ((w = la_width(r - kb))) {
            case 8: la_t_blk(lw->a, n_in, xr, t, kb, 8); break;
            case 4: la_t_blk(lw->a, n_in, xr, t, kb, 4); break;
            case 2: la_t_blk(lw->a, n_in, xr, t, kb, 2); break;
            default: la_t_blk(lw->a, n_in, xr, t, kb, 1); break;
            }
        }
        for (int jb = 0, w; jb < n_out; jb += w) {
            switch ((w = la_width(n_out - jb))) {
            case 8: la_y_blk(lw->b, r, t, yr, jb, 8, lw->scale); break;
            case 4: la_y_blk(lw->b, r, t, yr, jb, 4, lw->scale); break;
            case 2: la_y_blk(lw->b, r, t, yr, jb, 2, lw->scale); break;
            default: la_y_blk(lw->b, r, t, yr, jb, 1, lw->scale); break;
            }
        }
    }
}

// The adapter delta over nb rows on the pool: rows are independent and each
// keeps lora_apply's chains, so the bytes are the serial loop's at any thread
// count. A row or three stays on the calling thread (a decode step).
typedef struct {
    const struct lora_w *lw;
    float *y;
    const float *x;
    int ys, xs, n_in, n_out;
} la_job;

static void la_rows(void *ctx, int b0, int b1) {
    la_job *j = ctx;
    lora_apply(j->lw, j->y + (size_t)b0 * j->ys, j->ys, j->x + (size_t)b0 * j->xs,
               j->xs, j->n_in, j->n_out, b1 - b0);
}

static void lora_apply_tp(tpool *tp, const struct lora_w *lw, float *y, int ys,
                          const float *xin, int xs, int n_in, int n_out, int nb) {
    if (!lw->r) return;
    if (nb < 4 || !tp) {
        lora_apply(lw, y, ys, xin, xs, n_in, n_out, nb);
        return;
    }
    la_job j = { lw, y, xin, ys, xs, n_in, n_out };
    tpool_run(tp, la_rows, &j, nb);
}

// hook macro: cheap NULL check first, layer/slot lookup second
#define LORA_HOOK(slot, y, ys, xin, xs, nin, nout, nb) \
    do { if (m->lora && l < m->n_layer) \
             lora_apply_tp(m->tp, &m->lora[(size_t)l * LW_SLOTS + (slot)], \
                           (y), (ys), (xin), (xs), (nin), (nout), (nb)); \
    } while (0)

static void lora_hook(model_t *m, int l, int slot, float *y, int ys,
                      const float *xin, int xs, int nin, int nout, int nb) {
    LORA_HOOK(slot, y, ys, xin, xs, nin, nout, nb);
}

static gguf_tensor *lora_slot_base(const model_t *m, int l, int s) {
    const layer_t *ly = &m->layers[l];
    // the DeltaNet slots exist only on a qwen35 recurrent layer: afmoe and
    // Qwen-G1 carry an attn_gate of their own (an attention output gate)
    // that no hook covers, so the name must not resolve there
    const bool dn = m->qwen35 && ly->recurrent;
    switch (s) {
        case LW_Q:     return ly->wq;
        case LW_K:     return ly->wk;
        case LW_V:     return ly->wv;
        case LW_O:     return ly->wo;
        case LW_GATE:  return ly->w_gate;
        case LW_UP:    return ly->w_up;
        case LW_DOWN:  return ly->w_down;
        case LW_QKV:   return dn ? ly->wqkv : NULL;
        case LW_ZGATE: return dn ? ly->wq_gate : NULL;
        case LW_BETA:  return dn ? ly->ssm_beta : NULL;
        case LW_ALPHA: return dn ? ly->ssm_alpha : NULL;
        case LW_SSMO:  return dn ? ly->ssm_out : NULL;
    }
    return NULL;
}

static int lora_n_layer(const model_t *m) {
    return m->ink2 ? model_inkling2_n_block(m) : m->n_layer;
}

static bool lora_slot_dims(const model_t *m, int l, int s, int64_t *n_in,
                           int64_t *n_out, char *name, size_t ncap) {
    if (m->ink2) {
        int ni = 0, no = 0;
        if (!model_inkling2_slot_dims(m, l, s, &ni, &no, name, ncap))
            return false;
        if (n_in) *n_in = ni;
        if (n_out) *n_out = no;
        return true;
    }
    const gguf_tensor *w = lora_slot_base(m, l, s);
    if (!w) return false;
    if (n_in) *n_in = (int64_t)w->ne[0];
    if (n_out) *n_out = (int64_t)w->ne[1];
    if (name && ncap) {
        int wn = snprintf(name, ncap, "%s", w->name);
        if (wn < 0 || (size_t)wn >= ncap) {
            fprintf(stderr, "error: base tensor name '%s' exceeds %zu-byte "
                    "destination\n", w->name, ncap);
            return false;
        }
    }
    return true;
}

bool model_lora_slot(const model_t *m, int layer, int slot,
                     const float **a, const float **b, int *r, float *scale,
                     int *n_in, int *n_out) {
    int nl = lora_n_layer(m);
    if (!m->lora || layer < 0 || layer >= nl ||
        slot < 0 || slot >= LW_SLOTS)
        return false;
    const struct lora_w *lw = &m->lora[(size_t)layer * LW_SLOTS + slot];
    if (!lw->r || !lw->a || !lw->b) return false;
    int64_t ni = 0, no = 0;
    if (!lora_slot_dims(m, layer, slot, &ni, &no, NULL, 0)) return false;
    *a = lw->a;
    *b = lw->b;
    *r = lw->r;
    *scale = lw->scale;
    *n_in = (int)ni;
    *n_out = (int)no;
    return true;
}

// Whether an adapter can be SERVED on this model at all, as a property of the
// model and its configuration, before any adapter file is opened. v1 scope,
// refused by property rather than allowed by accident: the hooks live on the
// dense-transformer projection sites. `why` receives the sentence the load
// would print. Shared by the loader and by --adapt-info, so the two cannot
// disagree.
bool model_lora_serve_supported(const model_t *m, char *why, size_t cap) {
    if (m->ink2) return true;
    // qwen35 (and clef on its backbone) carries hooks on the DeltaNet
    // projections as well as on its attention and FFN; the Mamba-2 hybrids
    // do not yet
    if (m->granite_hybrid || m->nemotron_h) {
        snprintf(why, cap, "--lora does not cover Mamba-2 hybrid "
                 "architectures yet (%s)", m->arch);
        return false;
    }
    if (m->lfm2) {
        snprintf(why, cap, "--lora does not cover the short-convolution "
                 "hybrid yet (%s)", m->arch);
        return false;
    }
    if (m->deepseek2) {
        // the hook sites are attn_q/k/v; multi-head latent attention has
        // attn_kv_a_mqa and attn_kv_b instead
        snprintf(why, cap, "--lora does not cover multi-head latent "
                 "attention yet (%s)", m->arch);
        return false;
    }
    if (m->n_removed > 0) {
        // The hook sites assume every dense projection exists in every
        // block; an adapter targeting a removed projection would bind to
        // nothing. Refused until the hooks learn the per-block absence.
        snprintf(why, cap, "--lora does not cover a model with removed "
                 "sublayers yet (%d removed by --remove-sublayer)", m->n_removed);
        return false;
    }
    if (m->moe_gemma) {
        snprintf(why, cap, "--lora does not cover the gemma-4 dual-branch "
                 "FFN yet");
        return false;
    }
    return true;
}

// The adapter file's own declarations: a LoRA adapter GGUF, for m's
// architecture, with a positive alpha.
static bool lora_parse_header(const model_t *m, gguf_file *g, const char *path,
                              float *alpha_out) {
    const char *ftype = gguf_get_str(g, "general.type", "");
    const char *atype = gguf_get_str(g, "adapter.type", "");
    if (strcmp(ftype, "adapter") != 0 || strcmp(atype, "lora") != 0) {
        fprintf(stderr, "error: %s is not a LoRA adapter GGUF "
                "(general.type=%s adapter.type=%s)\n", path, ftype, atype);
        return false;
    }
    const char *aarch = gguf_get_str(g, "general.architecture", "");
    if (!model_lora_arch_ok(m->arch, aarch)) {
        fprintf(stderr, "error: adapter architecture '%s' does not match "
                "the model's '%s'\n", aarch, m->arch);
        return false;
    }
    float alpha = gguf_get_f32(g, "adapter.lora.alpha", 0.0f);
    if (!(alpha > 0.0f)) {
        fprintf(stderr, "error: adapter.lora.alpha missing or not "
                "positive\n");
        return false;
    }
    *alpha_out = alpha;
    return true;
}

// One adapter tensor onto its slot of tab: it names a hooked projection m
// carries, is a float type, matches the base's geometry and agrees with its
// pair's rank. Its values fold into the identity.
static bool lora_parse_tensor(model_t *m, struct lora_w *tab, gguf_tensor *t,
                              uint64_t *id) {
    int l = -1, nl = lora_n_layer(m);
    char pname[64];
    char side = 0;
    int end = 0;
    if (sscanf(t->name, "blk.%d.%63[a-z_].weight.lora_%c%n", &l, pname,
               &side, &end) != 3 || end <= 0 || t->name[end] != '\0' ||
        (side != 'a' && side != 'b') || l < 0 || l >= nl) {
        fprintf(stderr, "error: adapter tensor '%s' does not name a "
                "hooked projection\n", t->name);
        return false;
    }
    int s = -1;
    for (int k = 0; k < LW_SLOTS; k++)
        if (strcmp(pname, lora_slot_name[k]) == 0) { s = k; break; }
    int64_t s_nin = 0, s_nout = 0;
    char s_name[sizeof(((gguf_tensor *)0)->name)] = "";
    bool has_base = s >= 0 && lora_slot_dims(m, l, s, &s_nin, &s_nout, s_name, sizeof s_name);
    if (!has_base) {
        fprintf(stderr, "error: adapter tensor '%s' targets a "
                "projection this model/path does not carry\n", t->name);
        return false;
    }
    struct lora_w *lw = &tab[(size_t)l * LW_SLOTS + s];
    uint64_t n_in = (uint64_t)s_nin, n_out = (uint64_t)s_nout;
    // our own writer emits F32; llama.cpp's convert_lora_to_gguf emits
    // F16 by default, and community adapters ship that way (measured:
    // the first third-party adapter tried was F16 and refused here).
    // Any float format converts losslessly-deterministically through
    // tensor_to_f32; quantized adapter tensors stay refused by name.
    if (t->type != T_F32 && t->type != T_F16 && t->type != T_BF16) {
        fprintf(stderr, "error: adapter tensor '%s' is %s — adapters "
                "must be F32, F16 or BF16\n", t->name,
                ggml_type_name(t->type));
        return false;
    }
    uint64_t r = side == 'a' ? t->ne[1] : t->ne[0];
    uint64_t want0 = side == 'a' ? n_in : r;
    uint64_t want1 = side == 'a' ? r : n_out;
    if (t->n_dims != 2 || r < 1 || r > LORA_R_MAX ||
        t->ne[0] != want0 || t->ne[1] != want1) {
        fprintf(stderr, "error: adapter tensor '%s' is %u-D "
                "[%llu,%llu]; base '%s' is [%llu,%llu]\n", t->name,
                t->n_dims, (unsigned long long)t->ne[0],
                (unsigned long long)t->ne[1], s_name,
                (unsigned long long)n_in, (unsigned long long)n_out);
        return false;
    }
    if (m->ink2 && r > 256) {
        fprintf(stderr, "error: adapter tensor '%s' rank %llu exceeds "
                "inkling2_loop limit 256\n", t->name, (unsigned long long)r);
        return false;
    }
    if (lw->r && lw->r != (int)r) {
        fprintf(stderr, "error: adapter '%s' rank %llu disagrees with "
                "its pair (rank %d)\n", t->name,
                (unsigned long long)r, lw->r);
        return false;
    }
    lw->r = (int)r;
    bool cok = true;
    int64_t need = (int64_t)(side == 'a' ? r * n_in : r * n_out);
    float *dat = tensor_to_f32(t, need, &cok);
    if (!cok || !dat) {
        fprintf(stderr, "error: adapter tensor '%s' failed to load\n",
                t->name);
        return false;
    }
    if (!model_lora_values_finite(t->name, dat, need)) {
        free(dat);
        return false;
    }
    if (side == 'a') { free(lw->a); lw->a = dat; }
    else             { free(lw->b); lw->b = dat; }
    for (int64_t c = 0; c < need; c++) {
        uint32_t bits;
        memcpy(&bits, &dat[c], 4);
        *id = (*id ^ bits) * 0x100000001B3ull;
    }
    return true;
}

// Every slot holds a whole pair or nothing, and at least one pair exists;
// each pair's scale folds alpha, the rank and the user's scale. Returns the
// pair count, or -1 having said why.
static int lora_parse_pairs(const model_t *m, struct lora_w *tab, float alpha,
                            float user_scale) {
    int n_pairs = 0, nl = lora_n_layer(m);
    for (int l = 0; l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++) {
            struct lora_w *lw = &tab[(size_t)l * LW_SLOTS + s];
            if (!lw->r) continue;
            if (!lw->a || !lw->b) {
                fprintf(stderr, "error: adapter has only half of the "
                        "lora_a/lora_b pair for blk.%d.%s\n", l,
                        lora_slot_name[s]);
                return -1;
            }
            lw->scale = alpha / (float)lw->r * user_scale;
            n_pairs++;
        }
    if (!n_pairs) {
        fprintf(stderr, "error: adapter carries no lora_a/lora_b pairs\n");
        return -1;
    }
    return n_pairs;
}

// Parse an adapter GGUF against m's geometry: every refusal that makes an
// adapter unservable on m, then the table. Returns the table (the caller's)
// with its identity and alpha, or NULL having said why on stderr. Shared by
// --lora (installed, owned) and --adapter (loaded once, borrowed per request).
static struct lora_w *lora_parse(model_t *m, const char *path, float user_scale,
                                 uint64_t *id_out, float *alpha_out,
                                 int *pairs_out) {
    // The offloaded half is bound after this function, once the adapter has
    // parsed, and a backend that cannot apply it refuses there.
    char why[256];
    if (!model_lora_serve_supported(m, why, sizeof why)) {
        fprintf(stderr, "error: %s\n", why);
        return NULL;
    }
    gguf_file g;
    if (!gguf_open(&g, path)) {
        fprintf(stderr, "error: cannot open adapter %s\n", path);
        return NULL;
    }
    struct lora_w *ok = NULL;
    float alpha = 0.0f;
    if (!lora_parse_header(m, &g, path, &alpha)) goto done;
    int nl = lora_n_layer(m);
    struct lora_w *tab =
        calloc((size_t)nl * LW_SLOTS, sizeof(struct lora_w));
    if (!tab) goto done;
    uint64_t id = 0xCBF29CE484222325ull;
    for (uint64_t c = 0; path[c]; c++)
        id = (id ^ (uint8_t)path[c]) * 0x100000001B3ull;
    // every adapter tensor must map onto a hooked slot and match its base
    // tensor's geometry — an unknown or misshapen tensor refuses the whole
    // adapter (the hostile-GGUF discipline; a silently skipped tensor would
    // serve a model that is not the one the adapter trained)
    for (uint64_t ti = 0; ti < g.n_tensors; ti++)
        if (!lora_parse_tensor(m, tab, &g.tensors[ti], &id)) goto fail_tab;
    int n_pairs = lora_parse_pairs(m, tab, alpha, user_scale);
    if (n_pairs < 0) goto fail_tab;
    // alpha scales every delta, so two files that differ only in
    // adapter.lora.alpha are different adapters; without it in the id the
    // prefix cache served rows computed under the old alpha after a reload
    // (alpha 8 -> 800 reused 58 tokens, logprobs off by ~0.018).
    {
        uint32_t abits;
        memcpy(&abits, &alpha, 4);
        id = (id ^ abits) * 0x100000001B3ull;
    }
    *id_out = id ^ (uint64_t)(int64_t)(user_scale * 65536.0f);
    *alpha_out = alpha;
    *pairs_out = n_pairs;
    ok = tab;
    goto done;
fail_tab:
    lora_tab_free(tab, lora_n_layer(m));
done:
    gguf_close(&g);
    return ok;
}

bool model_lora_load(model_t *m, const char *path, float user_scale) {
    uint64_t id = 0;
    float alpha = 0;
    int n_pairs = 0;
    struct lora_w *tab = lora_parse(m, path, user_scale, &id, &alpha, &n_pairs);
    if (!tab) return false;
    lora_attach_owned(m, tab, alpha, id);
    fprintf(stderr, "lora: %s — %d adapted projections, alpha %g, "
            "scale x%g\n", path, n_pairs, (double)alpha,
            (double)user_scale);
    // The offloaded blocks apply the adapter on the device; the host hooks
    // cover whatever the split left behind. A backend without an adapter
    // path says so and the load fails, because the alternative is serving a
    // model that quietly ignored the adapter on most of its layers.
    if (m->gpu && !gpu_lora_bind(m)) {
        model_lora_free(m);   // owns tab now
        return false;
    }
    return true;
}

// ---- per-request adapters (R8.6)

struct lora_set {
    struct lora_w *tab;
    int      n_layer;
    uint64_t id;
    float    alpha;
};

lora_set *model_lora_set_load(model_t *m, const char *path, float scale) {
    lora_set *ls = calloc(1, sizeof *ls);
    if (!ls) return NULL;
    int n_pairs = 0;
    ls->tab = lora_parse(m, path, scale, &ls->id, &ls->alpha, &n_pairs);
    if (!ls->tab) { free(ls); return NULL; }
    ls->n_layer = lora_n_layer(m);
    fprintf(stderr, "adapter: %s — %d adapted projections, alpha %g, "
            "scale x%g\n", path, n_pairs, (double)ls->alpha, (double)scale);
    return ls;
}

void model_lora_set_free(lora_set *ls) {
    if (!ls) return;
    lora_tab_free(ls->tab, ls->n_layer);
    free(ls);
}

uint64_t model_lora_set_id(const lora_set *ls) { return ls ? ls->id : 0; }

bool model_lora_use(model_t *m, const lora_set *ls) {
    // the device path binds an adapter by uploading it; swapping per request
    // is the host hooks' job only (a GPU model is refused where the server
    // loads its adapters, and here again)
    if (m->gpu) return false;
    if (m->lora && !m->lora_borrowed) return false;   // --lora owns the slot
    if (ls && ls->n_layer != lora_n_layer(m)) return false;
    m->lora = ls ? ls->tab : NULL;
    m->lora_borrowed = ls != NULL;
    m->lora_id = ls ? ls->id : 0;
    m->lora_alpha = ls ? ls->alpha : 0;
    return true;
}


// ------------------- adaptation D3: backward through the LoRA path (CPU ref)
// Frozen base, gradients only for the adapters — but ACTIVATION gradients
// flow through everything, so this is a full reverse sweep: loss -> head ->
// out-norm -> layers in reverse (FFN back, attention back including the
// cross-position dK/dV paths, rope transpose, rmsnorm backward). The forward
// half IS the inference forward: solo model_forward calls tape each layer's
// residual-stream input, and the backward recomputes layer internals with
// the same primitives (rmsnorm, matvec_b, attn_heads, softmax) so the values
// differentiated are the values inference computed — including the f16
// rounding of the cached K/V, which the backward reads from the cache rather
// than re-deriving. Everything accumulates with explicit fmaf in fixed
// sequential order: same data -> byte-identical gradients, the property D5
// pins for the whole training loop.

// dx[t][i] += sum_j W[j,i] * dy[t][j] — the transposed quantized matvec
// from the T0 audit, batched across the training window (D8 slice 3). The
// reproducibility contract is per ELEMENT: each dx[t][i] accumulates its
// ascending-j fmaf chain starting from its incoming value, skipping
// positions where dy[t][j] == 0. That contract is loop-order- and
// thread-count-invariant, which is what slice 3 exploits twice over:
//
//  - each worker owns a block-aligned COLUMN slice [i0,i1) and walks all
//    rows, decoding only its slice of row j (block formats decode
//    per-block, so a block-aligned byte offset into the row is a valid
//    decode start) — every weight element is decoded exactly ONCE per
//    call instead of once per position, and the decode itself spreads
//    across the pool with zero barriers;
//  - no element is touched by two workers, so the bytes are identical to
//    the serial reference at any thread count, gated (test_lora_grad,
//    cross-version adapter equality).
//
// With a training GPU context the device twin runs the whole batch
// instead — bit-identical by gate, so a per-tensor decline (no kernel for
// the type, VRAM budget) falls through without changing a byte.
typedef struct {
    const gguf_tensor *w;
    const float *dyT;   // [j][t] — transposed so workers stream, see below
    float *dx;
    int n_in, n_out, nb, uw;   // uw: columns a unit decodes (whole blocks)
    int n_units, tch;   // column units, and position chunks per unit
    int panel;          // rows decoded at a time
    size_t rs, unit_bytes;
    bool oom;
} mvt_job;

// One register tile: positions [t, t + ntt) x columns [c, c + ncw) of a
// unit, over the panel's rows [0, np) ascending. The tile's dx values are
// loaded once, carried in registers down the panel, and stored once; each
// element still takes its rows in ascending order through fmaf and skips a
// row whose dy is zero, so the chain is the one the row-at-a-time loop
// built. Called with constant sizes (4 x 16 and the edges' 1s).
enum { MVT_TT = 4, MVT_CW = 16 };
static inline __attribute__((always_inline)) void
mvt_tile(const mvt_job *jb, const float *pan, int nsl, int j0, int np,
         int i0, int t, int ntt, int c, int ncw) {
    float acc[MVT_TT][MVT_CW];
    for (int a = 0; a < ntt; a++)
        for (int v = 0; v < ncw; v++)
            acc[a][v] = jb->dx[(size_t)(t + a) * jb->n_in + i0 + c + v];
    for (int p = 0; p < np; p++) {
        const float *row = pan + (size_t)p * nsl + c;
        const float *dyj = jb->dyT + (size_t)(j0 + p) * jb->nb + t;
        for (int a = 0; a < ntt; a++) {
            float d = dyj[a];
            if (d == 0.0f) continue;
            for (int v = 0; v < ncw; v++) acc[a][v] = fmaf(row[v], d, acc[a][v]);
        }
    }
    for (int a = 0; a < ntt; a++)
        for (int v = 0; v < ncw; v++)
            jb->dx[(size_t)(t + a) * jb->n_in + i0 + c + v] = acc[a][v];
}

// Worker grid = column units × position chunks. The decode granularity
// caps units at n_in/block_size (as few as 10 on a 2560-wide input), which
// measured out as the throughput ceiling — so positions become the second
// partition axis. Each element (t,i) still belongs to exactly ONE worker
// and keeps its ascending-j chain, so the partition shape (like the thread
// count) cannot reach the bytes; what it costs is decoding each slice once
// per position chunk instead of once, so a chunk keeps at least 32
// positions where it can (the LM head's 16-position rounds were split into
// chunks of 2 and ran at under 2 GFLOP/s, re-walking every vocabulary row
// for two positions). Within an item the rows are decoded a panel at a
// time and the chunk's dx is updated in register tiles down the panel,
// not reloaded and stored once per row.
static void mvt_worker(void *ctx, int k0, int k1) {
    mvt_job *jb = (mvt_job *)ctx;
    float *pan = malloc(sizeof(float) * (size_t)jb->panel * jb->uw);
    if (!pan) { jb->oom = true; return; }
    for (int k = k0; k < k1; k++) {
        int u = k / jb->tch, tc = k % jb->tch;
        int t0 = (int)((int64_t)jb->nb * tc / jb->tch);
        int t1 = (int)((int64_t)jb->nb * (tc + 1) / jb->tch);
        int i0 = u * jb->uw;
        int nsl = jb->uw;
        if (i0 + nsl > jb->n_in) nsl = jb->n_in - i0;
        const uint8_t *base = (const uint8_t *)jb->w->data +
                              (size_t)u * jb->unit_bytes;
        for (int j0 = 0; j0 < jb->n_out; j0 += jb->panel) {
            int np = jb->n_out - j0 < jb->panel ? jb->n_out - j0 : jb->panel;
            // decode the panel's rows that some position in the chunk uses
            for (int p = 0; p < np; p++) {
                const float *dyj = jb->dyT + (size_t)(j0 + p) * jb->nb;
                float *row = pan + (size_t)p * nsl;
                int used = 0;
                for (int t = t0; t < t1 && !used; t++) used = dyj[t] != 0.0f;
                if (!used) { memset(row, 0, sizeof(float) * (size_t)nsl); continue; }
                dequant_row(jb->w->type, base + (size_t)(j0 + p) * jb->rs,
                            row, nsl);
                if (jb->w->scale != 1.0f)
                    for (int i = 0; i < nsl; i++) row[i] *= jb->w->scale;
            }
            for (int t = t0; t < t1; ) {
                int ntt = t1 - t >= MVT_TT ? MVT_TT : 1;
                for (int c = 0; c < nsl; ) {
                    int ncw = nsl - c >= MVT_CW ? MVT_CW : 1;
                    if (ntt == MVT_TT && ncw == MVT_CW)
                        mvt_tile(jb, pan, nsl, j0, np, i0, t, MVT_TT, c, MVT_CW);
                    else if (ntt == MVT_TT)
                        mvt_tile(jb, pan, nsl, j0, np, i0, t, MVT_TT, c, 1);
                    else if (ncw == MVT_CW)
                        mvt_tile(jb, pan, nsl, j0, np, i0, t, 1, c, MVT_CW);
                    else
                        mvt_tile(jb, pan, nsl, j0, np, i0, t, 1, c, 1);
                    c += ncw;
                }
                t += ntt;
            }
        }
    }
    free(pan);
}

// dy arrives [t][j]; every worker walks it row-by-row (fixed j, all t),
// which on the [t][j] layout is a huge-stride scan repeated per worker —
// measured to eat the batching win. One threaded transpose to [j][t]
// turns every worker's scan into a contiguous stream. Values only move,
// nothing is computed, so the element chains are untouched.
typedef struct {
    const float *dy;
    float *dyT;
    int n_out, nb;
} mvtt_job;

static void mvt_transpose_worker(void *ctx, int j0, int j1) {
    mvtt_job *jb = (mvtt_job *)ctx;
    for (int j = j0; j < j1; j++)
        for (int t = 0; t < jb->nb; t++)
            jb->dyT[(size_t)j * jb->nb + t] =
                jb->dy[(size_t)t * jb->n_out + j];
}

// R8.24.1: set (in device mode) by a caller whose dx is still the zeros it
// was allocated as; the next matvec_t on this thread consumes it, and the
// device clears its copy instead of receiving the zeros (gpu_train_mvt0)
static _Thread_local bool t_mvt_dx_zero;

static bool matvec_t(model_t *m, const gguf_tensor *w, const float *dy,
                     float *dx, int n_in, int n_out, int nb) {
    bool dx_zero = t_mvt_dx_zero;
    t_mvt_dx_zero = false;
    // the CUDA assist reads raw rows; a scaled tensor stays on the host path
    if (m->train_gpu && w->scale == 1.0f &&
        (dx_zero ? gpu_train_mvt0(m, w, dy, dx, n_in, n_out, nb)
                 : gpu_train_mvt(m, w, dy, dx, n_in, n_out, nb)))
        return true;
    float *dyT = NULL;
    if (nb > 1) {
        dyT = malloc(sizeof(float) * (size_t)nb * n_out);
        if (!dyT) return false;
        mvtt_job tj = { dy, dyT, n_out, nb };
        tpool_run(m->tp, mvt_transpose_worker, &tj, n_out);
    }
    // a unit is whole blocks, at least 32 columns (a 1-element block type
    // decoded one column per unit); chunks of at least 32 positions, at
    // most 8; panels of about 16 KB of decoded rows. All of it from the
    // shapes alone, never the thread count.
    int bs = ggml_block_size(w->type);
    int uw = bs >= 32 ? bs : bs * ((32 + bs - 1) / bs);
    int n_units = (n_in + uw - 1) / uw;
    int tch = nb / 32 < 1 ? 1 : nb / 32 > 8 ? 8 : nb / 32;
    int panel = 4096 / uw < 8 ? 8 : 4096 / uw;
    mvt_job jb = { w, dyT ? dyT : dy, dx, n_in, n_out, nb, uw,
                   n_units, tch, panel,
                   ggml_row_size(w->type, n_in),
                   ggml_row_size(w->type, uw), false };
    tpool_run(m->tp, mvt_worker, &jb, n_units * tch);
    free(dyT);
    return !jb.oom;
}

// y_i = x_i * r * w_i with r = 1/sqrt(mean(x^2)+eps):
// dx_i += r*w_i*dy_i - (r^3/n)*x_i*sum_j(w_j*dy_j*x_j)
static void rmsnorm_bw(const float *x, const float *w, const float *dy,
                       float *dx, int n, float eps) {
    float ss = 0.0f, dot = 0.0f;
    for (int i = 0; i < n; i++) ss = fmaf(x[i], x[i], ss);
    float r = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) dot = fmaf((w ? w[i] : 1.0f) * dy[i], x[i], dot);
    float c = r * r * r / (float)n * dot;
    for (int i = 0; i < n; i++)
        dx[i] += r * (w ? w[i] : 1.0f) * dy[i] - c * x[i];
}

// RUNNER_TRAIN_PROF's finer buckets, inside lbw_prof's phases: the DeltaNet
// recurrence's recompute and its BPTT, the adapter's own passes at the
// sites, the attention layers' B1 attention
static double lbw_sub[4];
static bool lbw_prof_on(void) {
    static _Atomic int on = -1;
    if (on < 0) on = getenv("RUNNER_TRAIN_PROF") != NULL;
    return on > 0;
}

// The adapter half of a site's backward on the pool, in four passes:
// tb = B^T dy and tf = A x per position (a chain over j and over i), then
// dA[k][i] += s tb[t][k] x[t][i] and dB[j][k] += s dy[t][j] tf[t][k] (each
// element a chain over t ascending), then dx[t][i] += s * (A^T tb[t])[i] (a
// chain over k, then one fmaf). Every element keeps the serial loop's chain
// (it walked t outermost and did exactly these per position); a pass only
// changes which thread runs a chain, so the bytes do not depend on the
// thread count. The passes run independent chains side by side over
// contiguous rows (B's, A's transpose's, A's, dB's) so the vector units
// carry several at once, with the accumulators in locals (written through
// a pointer, they were stored and reloaded every step and each chain
// waited on its own latency); each chain still starts where it did and
// takes its terms in the same order through fmaf, and no loop is a
// reduction the compiler could reassociate.
typedef struct {
    const struct lora_w *lw;
    const float *xin, *dy;
    float *dxin, *tb, *tf;   // tb, tf: [nb][r]
    const float *at;         // A transposed, [n_in][r]
    int n_in, n_out, nb, r;
    float s;
} lsb_job;

// one block of lsb_proj: nt positions from tg, ranks [kb, kb + nk). The
// full block is called with constant sizes, so its accumulators stay in
// registers: LSB_TB x LSB_KB independent chains per step.
enum { LSB_TB = 4, LSB_KB = 8 };
static inline __attribute__((always_inline)) void
lsb_proj_blk(const lsb_job *J, int tg, int nt, int kb, int nk) {
    int r = J->r;
    float ab[LSB_TB][LSB_KB] = { { 0 } }, af[LSB_TB][LSB_KB] = { { 0 } };
    for (int j = 0; j < J->n_out; j++) {
        const float *br = J->lw->b + (size_t)j * r + kb;
        for (int u = 0; u < nt; u++) {
            float d = J->dy[(size_t)(tg + u) * J->n_out + j];
            for (int k = 0; k < nk; k++) ab[u][k] = fmaf(br[k], d, ab[u][k]);
        }
    }
    for (int i = 0; i < J->n_in; i++) {
        const float *ar = J->at + (size_t)i * r + kb;
        for (int u = 0; u < nt; u++) {
            float xv = J->xin[(size_t)(tg + u) * J->n_in + i];
            for (int k = 0; k < nk; k++) af[u][k] = fmaf(ar[k], xv, af[u][k]);
        }
    }
    // two store loops: one loop storing both kept clang's SLP vectorizer
    // off the whole block (scalar fmadd throughout, a third of the speed)
    for (int u = 0; u < nt; u++)
        for (int k = 0; k < nk; k++)
            J->tb[(size_t)(tg + u) * r + kb + k] = ab[u][k];
    for (int u = 0; u < nt; u++)
        for (int k = 0; k < nk; k++)
            J->tf[(size_t)(tg + u) * r + kb + k] = af[u][k];
}

static void lsb_proj(void *ctx, int t0, int t1) {
    lsb_job *J = ctx;
    for (int tg = t0; tg < t1; tg += LSB_TB) {
        int nt = t1 - tg < LSB_TB ? t1 - tg : LSB_TB;
        for (int kb = 0; kb < J->r; kb += LSB_KB) {
            int nk = J->r - kb < LSB_KB ? J->r - kb : LSB_KB;
            if (nt == LSB_TB && nk == LSB_KB)
                lsb_proj_blk(J, tg, LSB_TB, kb, LSB_KB);
            else
                lsb_proj_blk(J, tg, nt, kb, nk);
        }
    }
}

// t outermost: a position's input slice is read once for all r rows of
// dA (each element's chain is still t ascending)
static void lsb_ga(void *ctx, int i0, int i1) {
    lsb_job *J = ctx;
    for (int t = 0; t < J->nb; t++) {
        const float *xt = J->xin + (size_t)t * J->n_in;
        for (int k = 0; k < J->r; k++) {
            float *gar = J->lw->ga + (size_t)k * J->n_in;
            float stb = J->s * J->tb[(size_t)t * J->r + k];
            for (int i = i0; i < i1; i++) gar[i] = fmaf(stb, xt[i], gar[i]);
        }
    }
}

// one block of lsb_gb: rows [jg, jg + nj) of dB, ranks [kb, kb + nk),
// held in locals across the positions (each element's chain is still t
// ascending from its stored value)
enum { LSB_JB = 4 };
static inline __attribute__((always_inline)) void
lsb_gb_blk(const lsb_job *J, int jg, int nj, int kb, int nk) {
    int r = J->r;
    float acc[LSB_JB][LSB_KB];
    for (int u = 0; u < nj; u++)
        for (int k = 0; k < nk; k++)
            acc[u][k] = J->lw->gb[(size_t)(jg + u) * r + kb + k];
    for (int t = 0; t < J->nb; t++) {
        const float *tf = J->tf + (size_t)t * r + kb;
        const float *dyt = J->dy + (size_t)t * J->n_out + jg;
        for (int u = 0; u < nj; u++) {
            float sdy = J->s * dyt[u];
            for (int k = 0; k < nk; k++) acc[u][k] = fmaf(sdy, tf[k], acc[u][k]);
        }
    }
    for (int u = 0; u < nj; u++)
        for (int k = 0; k < nk; k++)
            J->lw->gb[(size_t)(jg + u) * r + kb + k] = acc[u][k];
}

static void lsb_gb(void *ctx, int j0, int j1) {
    lsb_job *J = ctx;
    for (int jg = j0; jg < j1; jg += LSB_JB) {
        int nj = j1 - jg < LSB_JB ? j1 - jg : LSB_JB;
        for (int kb = 0; kb < J->r; kb += LSB_KB) {
            int nk = J->r - kb < LSB_KB ? J->r - kb : LSB_KB;
            if (nj == LSB_JB && nk == LSB_KB)
                lsb_gb_blk(J, jg, LSB_JB, kb, LSB_KB);
            else
                lsb_gb_blk(J, jg, nj, kb, nk);
        }
    }
}

// columns in blocks of LSB_IB, so A's block stays in cache across the
// positions, then LSB_IV columns at a time with k outermost, so A's row
// segment is read contiguously (each element's chain is still k
// ascending, then one fmaf)
enum { LSB_IB = 512, LSB_IV = 16 };
static void lsb_dx(void *ctx, int t0, int t1) {
    lsb_job *J = ctx;
    for (int ib = 0; ib < J->n_in; ib += LSB_IB) {
        int ie = ib + LSB_IB < J->n_in ? ib + LSB_IB : J->n_in;
        for (int t = t0; t < t1; t++) {
            float *dxt = J->dxin + (size_t)t * J->n_in;
            const float *tb = J->tb + (size_t)t * J->r;
            for (int i = ib; i < ie; i += LSB_IV) {
                int n = ie - i < LSB_IV ? ie - i : LSB_IV;
                float acc[LSB_IV] = { 0 };
                for (int k = 0; k < J->r; k++) {
                    const float *ar = J->lw->a + (size_t)k * J->n_in + i;
                    float tk = tb[k];
                    if (n == LSB_IV)
                        for (int v = 0; v < LSB_IV; v++) acc[v] = fmaf(ar[v], tk, acc[v]);
                    else
                        for (int v = 0; v < n; v++) acc[v] = fmaf(ar[v], tk, acc[v]);
                }
                for (int v = 0; v < n; v++) dxt[i + v] = fmaf(J->s, acc[v], dxt[i + v]);
            }
        }
    }
}

// ---- R8.25.2 full-weight training: an f32 master per dense projection
// One site: the model's tensor (its data now the master, which the forward and
// backward read), AdamW's moments, the dense gradient, and where the tensor's
// bytes sit in the file the model was loaded from. Only F32 files train: a
// Q8_0 read copy was measured no better than quantizing the float variant
// afterwards (R8.25.2.2), so a quantized file is refused.
struct full_w {
    gguf_tensor *t;
    void *orig;                 // the mapped bytes
    float *master, *grad, *m1, *m2;
    int n_in, n_out;
    uint64_t off;               // the tensor's offset in the model file
};

typedef struct {
    float *g;
    const float *x, *dy;
    int n_in, n_out, nb;
} fwg_job;

// dW[o][:] += dy[t][o] * x[t][:] for rows [o0, o1), positions ascending: each
// element's chain is fixed by the position order alone, so the bytes do not
// depend on how the rows are split over threads
static void fwg_rows(void *ctx, int o0, int o1) {
    fwg_job *J = ctx;
    for (int o = o0; o < o1; o++) {
        float *gr = J->g + (size_t)o * J->n_in;
        for (int t = 0; t < J->nb; t++) {
            float c = J->dy[(size_t)t * J->n_out + o];
            const float *xt = J->x + (size_t)t * J->n_in;
            for (int i = 0; i < J->n_in; i++) gr[i] = fmaf(c, xt[i], gr[i]);
        }
    }
}

static void full_site_grad(model_t *m, int l, int slot, const float *xin,
                           const float *dy, int n_in, int n_out, int nb) {
    struct full_w *f = &m->full[(size_t)l * LW_SLOTS + slot];
    if (!f->master || f->n_in != n_in || f->n_out != n_out) return;
    fwg_job j = { f->grad, xin, dy, n_in, n_out, nb };
    tpool_run(m->tp, fwg_rows, &j, n_out);
}

// adapter backward at one projection site, batched over the window: given
// dy (grad wrt the site's output, nb rows) and xin (the site's input, nb
// rows), accumulate dA/dB and add both the adapter's and the FROZEN
// BASE's contribution to dxin. The base contribution runs as ONE batched
// transposed matvec (slice 3); the adapter half then walks positions in
// the same ascending order the per-position version did, so every
// element's accumulation chain and every dA/dB chain is byte-identical to
// the old per-t call sequence.
static bool lora_site_bw(model_t *m, int l, int slot, const gguf_tensor *w,
                         const float *xin, const float *dy, float *dxin,
                         int n_in, int n_out, int nb) {
    if (!matvec_t(m, w, dy, dxin, n_in, n_out, nb)) return false;
    // full-weight training: the dense gradient at this site (R8.25.2); dxin
    // above already went through the read copy, the straight-through path
    if (m->full) full_site_grad(m, l, slot, xin, dy, n_in, n_out, nb);
    struct lora_w *lw = m->lora ? &m->lora[(size_t)l * LW_SLOTS + slot] : NULL;
    if (!lw || !lw->r) return true;
    if (!lw->ga) lw->ga = calloc((size_t)lw->r * n_in, sizeof(float));
    if (!lw->gb) lw->gb = calloc((size_t)n_out * lw->r, sizeof(float));
    if (!lw->ga || !lw->gb) return false;
    float *tbf = malloc(sizeof(float) * ((size_t)2 * nb + n_in) * lw->r);
    if (!tbf) return false;
    float *at = tbf + (size_t)2 * nb * lw->r;
    double p0 = lbw_prof_on() ? plat_now() : 0;
    for (int k = 0; k < lw->r; k++)
        for (int i = 0; i < n_in; i++)
            at[(size_t)i * lw->r + k] = lw->a[(size_t)k * n_in + i];
    lsb_job j = { lw, xin, dy, dxin, tbf, tbf + (size_t)nb * lw->r, at,
                  n_in, n_out, nb, lw->r, lw->scale };
    tpool_run(m->tp, lsb_proj, &j, nb);
    tpool_run(m->tp, lsb_ga, &j, n_in);
    tpool_run(m->tp, lsb_gb, &j, n_out);
    tpool_run(m->tp, lsb_dx, &j, nb);
    if (lbw_prof_on()) lbw_sub[2] += plat_now() - p0;
    free(tbf);
    return true;
}

// R8.24.1 B6, for the kernel gate: one site's adapter through the host's own
// code on caller arrays, serially (the pool's chains do not depend on it):
// lora_apply (y += s B (A x)), then lora_site_bw's adapter half, the four lsb
// passes (ga and gb accumulate, dx += s A^T (B^T dy)). x and dx rows n_in
// apart, y and dy rows n_out apart.
bool model_lora_site_ref(int r, int n_in, int n_out, int nb, float s,
                         const float *A, const float *B, const float *x,
                         const float *dy, float *y, float *ga, float *gb,
                         float *dx) {
    if (r < 1 || r > LORA_R_MAX || n_in < 1 || n_out < 1 || nb < 1) return false;
    struct lora_w lw = { (float *)A, (float *)B, ga, gb, NULL, NULL, NULL, NULL,
                         r, s, s };
    lora_apply(&lw, y, n_out, x, n_in, n_in, n_out, nb);
    float *tbf = malloc(sizeof(float) * ((size_t)2 * nb + n_in) * r);
    if (!tbf) return false;
    float *at = tbf + (size_t)2 * nb * r;
    for (int k = 0; k < r; k++)
        for (int i = 0; i < n_in; i++)
            at[(size_t)i * r + k] = A[(size_t)k * n_in + i];
    lsb_job j = { &lw, x, dy, dx, tbf, tbf + (size_t)nb * r, at,
                  n_in, n_out, nb, r, s };
    tpool_run(NULL, lsb_proj, &j, nb);
    tpool_run(NULL, lsb_ga, &j, n_in);
    tpool_run(NULL, lsb_gb, &j, n_out);
    tpool_run(NULL, lsb_dx, &j, nb);
    free(tbf);
    return true;
}

// R8.24.1: lora_site_bw for a dxin still at its allocated zeros, and
// matvec_t likewise: under --train-gpu the base product starts from a
// cleared device copy (the same values, so the same bits); elsewhere the
// plain call
static bool lora_site_bw0(model_t *m, int l, int slot, const gguf_tensor *w,
                          const float *xin, const float *dy, float *dxin,
                          int n_in, int n_out, int nb) {
    t_mvt_dx_zero = m->train_dev;
    bool ok = lora_site_bw(m, l, slot, w, xin, dy, dxin, n_in, n_out, nb);
    t_mvt_dx_zero = false;
    return ok;
}
static bool matvec_t0(model_t *m, const gguf_tensor *w, const float *dy,
                      float *dx, int n_in, int n_out, int nb) {
    t_mvt_dx_zero = m->train_dev;
    return matvec_t(m, w, dy, dx, n_in, n_out, nb);
}

// forward apply for the recompute passes (LORA_HOOK's math), nb rows packed
// n_in / n_out apart
static void lora_site_fw(model_t *m, int l, int slot, float *y,
                         const float *xin, int n_in, int n_out, int nb) {
    if (!m->lora) return;
    lora_apply_tp(m->tp, &m->lora[(size_t)l * LW_SLOTS + slot], y, n_out, xin,
                  n_in, n_in, n_out, nb);
}

// transpose of rope_apply's per-pair rotation (the ms factor rides inside
// c/s exactly as in the forward, so this is the true adjoint)
static void rope_unapply(model_t *m, float *v, int n_heads, int pos,
                         int layer) {
    bool local = model_is_swa(m, layer);
    int hd   = model_head_dim(m, layer);
    int half = model_rope_dim(m, layer) / 2;
    const float *fr = local ? m->rope_inv_freq_local : m->rope_inv_freq;
    float ms = model_rope_mscale(m, layer);
    for (int j = 0; j < half; j++) {
        float a = pos * fr[j];
        float c = cosf(a) * ms, s = sinf(a) * ms;
        for (int h = 0; h < n_heads; h++) {
            float *p = v + h * hd;
            float *p0 = m->rope_neox ? p + j : p + 2 * j;
            float *p1 = m->rope_neox ? p + j + half : p0 + 1;
            float x0 = *p0, x1 = *p1;
            *p0 =  x0 * c + x1 * s;
            *p1 = -x0 * s + x1 * c;
        }
    }
}

// the SiLU's derivative, zero in silu_f's cutoff region (src/act.h), matching
// the piecewise definition
static float silu_d(float g) {
    if (g < -80.0f) return 0.0f;
    float sg = 1.0f / (1.0f + expf(-g));
    return sg * (1.0f + g * (1.0f - sg));
}
// act(g) alone (no up multiply), dispatched on ffn_act: SiLU above for
// ACT_SILU, the same tanh-GELU approximation gated_act's ACT_GELU branch
// computes for ACT_GELU (R8.9.5). Needed at the up-branch site, where the
// down-branch gradient multiplies act(g) rather than act(g)*u; the gated
// site itself calls gated_act directly so the recomputed forward is the
// same code path serving runs, not a second transcription of it.
static float act_f(int act, float g) {
    if (act == ACT_GELU) {
        float t = tanhf(0.7978845608f * (g + 0.044715f * g * g * g));
        return 0.5f * g * (1.0f + t);
    }
    if (act == ACT_GELU_ERF)
        return 0.5f * g * (1.0f + erff(g * 0.70710678118654752f));
    return silu_f(g);
}
// d/dg act(g): SiLU's derivative above for ACT_SILU, the exact derivative
// of the tanh-GELU approximation for ACT_GELU:
//   act(g)  = 0.5*g*(1+t),           t = tanh(k*(g + 0.044715*g^3))
//   act'(g) = 0.5*(1+t) + 0.5*g*(1-t^2)*k*(1+3*0.044715*g^2)
static float act_d(int act, float g) {
    if (act == ACT_GELU) {
        const float k = 0.7978845608f;
        float t = tanhf(k * (g + 0.044715f * g * g * g));
        return 0.5f * (1.0f + t) +
               0.5f * g * (1.0f - t * t) * k * (1.0f + 3.0f * 0.044715f * g * g);
    }
    // exact GELU: Phi(g) + g * phi(g)
    if (act == ACT_GELU_ERF)
        return 0.5f * (1.0f + erff(g * 0.70710678118654752f)) +
               g * 0.39894228040143268f * expf(-0.5f * g * g);
    return silu_d(g);
}

// Test hooks: the forward's own gated activation and the backward's
// derivative, so the finite-difference gate can check act_d against central
// differences of gated_act directly. The fixture-level gate alone could not
// tell the SiLU derivative from the GELU one at fixture scale (R8.9.5).
float model_ffn_act(int act, float g, float u) { return gated_act(act, g, u); }
float model_ffn_act_deriv(int act, float g) { return act_d(act, g); }
// R8.24.1 B1: the gate and up sites' adjoint expressions (lbw_ffn_and_output's
// loops, lffn_dg / lffn_du), element by element, for the device twin's gate
float model_ffn_dg(int act, float dh, float u, float g) { return dh * u * act_d(act, g); }
float model_ffn_du(int act, float dh, float g) { return dh * act_f(act, g); }
// R8.24.1 B2: rmsnorm and its adjoint through the host's own functions (one
// row of n floats), for the device twins' gate
void model_rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    rmsnorm(o, x, w, n, eps);
}
void model_rmsnorm_bw(const float *x, const float *w, const float *dy, float *dx,
                      int n, float eps) {
    rmsnorm_bw(x, w, dy, dx, n, eps);
}
// R8.24.1 B3: one position's row of n_heads heads through the host's
// rope_apply (adjoint 0) or rope_unapply (adjoint 1), for the device twins' gate
void model_rope_ref(model_t *m, float *v, int n_heads, int pos, int layer, int adjoint) {
    if (adjoint) rope_unapply(m, v, n_heads, pos, layer);
    else         rope_apply(m, v, n_heads, pos, layer);
}
// R8.24.1 B4: the forward's attention over T training positions through the
// host's own attn_run, as the recompute calls it (an attn_job a position: no
// ring, no sinks, real K and V rows, the window start of attn_window_start),
// q and ao rows n_head*hd apart, for the device twin's gate. The split path
// is left off (it runs the same compiled loops; the gate is about the loops).
bool model_attn_ref(int T, int n_head, int kv_mul, int hd, int swa, float scale,
                    int kind_k, int kind_v, const void *kc, const void *vc,
                    size_t k_row_b, size_t v_row_b, const float *q, float *ao) {
    model_t mm;
    memset(&mm, 0, sizeof(mm));
    mm.n_head = n_head;
    mm.n_ctx = T;
    mm.attn_split = -1;
    mm.att = calloc((size_t)n_head * (size_t)T, sizeof(float));
    if (!mm.att) return false;
    int q_dim = n_head * hd, kv_dim = n_head / kv_mul * hd;
    for (int t = 0; t < T; t++) {
        attn_job aj = { &mm, kc, vc, q + (size_t)t * q_dim, ao + (size_t)t * q_dim, t,
                        swa > 0 && t - swa + 1 > 0 ? t - swa + 1 : 0,   // attn_window_start's rule
                        hd, kv_dim, k_row_b, v_row_b, 0,
                        kind_k, kind_v, scale, NULL, NULL, 0, 0 };
        attn_run(&mm, &aj, n_head);
    }
    free(mm.att);
    return true;
}
float model_xielu(float x, float an, float ap, float b, float eps) { return xielu(x, an, ap, b, eps); }
float model_xielu_deriv(float x, float an, float ap, float b, float eps) { return xielu_d(x, an, ap, b, eps); }

// R8.24.1: under --train-gpu the window's three elementwise loops of a gated
// FFN (the recompute's act(g)*u, the gate site's dh*u*act'(g), the up site's
// dh*act(g)) run on the pool by whole positions; each position's loop is the
// serial one's, so no value depends on the thread count. The CPU trainer
// keeps the serial loops (a loop moved into a worker can compile differently
// under -ffast-math, the NUM_STAGE note), so its bytes cannot move.
enum { LFFN_HACT, LFFN_DG, LFFN_DU };
typedef struct {
    int act, nff;
    const float *g, *u, *dh;
    float *out;
} lffn_job;
static void lffn_hact(void *ctx, int t0, int t1) {
    const lffn_job *J = ctx;
    for (int t = t0; t < t1; t++) {
        const float *gt = J->g + (size_t)t * J->nff, *ut = J->u + (size_t)t * J->nff;
        float *ht = J->out + (size_t)t * J->nff;
        gated_act_arr(J->act, ht, gt, ut, (size_t)J->nff);
    }
}
static void lffn_dg(void *ctx, int t0, int t1) {
    const lffn_job *J = ctx;
    for (int t = t0; t < t1; t++) {
        const float *gt = J->g + (size_t)t * J->nff, *ut = J->u + (size_t)t * J->nff;
        const float *dht = J->dh + (size_t)t * J->nff;
        float *dgt = J->out + (size_t)t * J->nff;
        for (int i = 0; i < J->nff; i++) dgt[i] = dht[i] * ut[i] * act_d(J->act, gt[i]);
    }
}
static void lffn_du(void *ctx, int t0, int t1) {
    const lffn_job *J = ctx;
    for (int t = t0; t < t1; t++) {
        const float *gt = J->g + (size_t)t * J->nff;
        const float *dht = J->dh + (size_t)t * J->nff;
        float *dgt = J->out + (size_t)t * J->nff;
        for (int i = 0; i < J->nff; i++) dgt[i] = dht[i] * act_f(J->act, gt[i]);
    }
}
static void lffn_pool(model_t *m, int kind, int T, int nff, const float *g,
                      const float *u, const float *dh, float *out) {
    lffn_job j = { m->ffn_act, nff, g, u, dh, out };
    tpool_run(m->tp, kind == LFFN_HACT ? lffn_hact : kind == LFFN_DG ? lffn_dg : lffn_du,
              &j, T);
}

static bool lora_bw_supported(model_t *m, char *why, size_t cap) {
    if (m->ink2) {
        if (m->gpu) {
            if (why) snprintf(why, cap, "GPU-resident model (run --gpu off)");
            return false;
        }
        return true;
    }
    const char *r = NULL;
    if (m->gpu) r = "GPU-resident model (run --gpu off)";
    else if (m->n_removed > 0) r = "removed sublayers (--remove-sublayer artifact)";
    // R8.16 (2026-10-23): the Gated DeltaNet layer (qwen35 and clef) trains:
    // the backward runs through the recurrence (lbw_deltanet_bw). The
    // Mamba-2 hybrids and qwen4exp's hyper-connections do not yet.
    else if (m->granite_hybrid || m->nemotron_h)
        r = "recurrent architecture (Mamba-2)";
    else if (m->lfm2) r = "recurrent architecture (short convolution)";
    else if (m->deepseek2) r = "multi-head latent attention (deepseek2)";
    else if (m->hyper_conn) r = "hyper-connections (qwen4exp)";
    else if (m->qwen35 && m->n_expert > 0) r = "MoE on a Gated DeltaNet model";
    // R17.3 (2026-10-08): an adapter on the ATTENTION of a sparse-MoE model
    // trains, with the backward running through the frozen router and
    // experts (Qwen3-MoE / Mixtral routing: softmax router, top-k, optional
    // renormalization and weight scale). The shapes the backward does not
    // cover yet are refused by name.
    else if (m->moe_gemma) r = "MoE FFN (gemma-4 dual-branch)";
    else if (m->n_expert > 0 && m->expert_gating != EXPERT_GATE_SOFTMAX &&
             m->expert_gating != EXPERT_GATE_SOFTMAX_WEIGHT)
        r = "MoE router gating other than softmax";
    else if (m->n_expert > 0 && m->n_expert_groups > 1) r = "group-limited MoE routing";
    else if (m->n_expert > 0 && m->ffn_relu2) r = "gate-less MoE experts";
    else if (m->kv_q8) r = "q8 KV cache (use --kv f16)";
    // the backward reads K and V rows as f16 (or f32 under --train-kv-f32):
    // k8v4 and fp4 caches reached it and their blocks were read as f16, a
    // non-finite gradient at step 1 (Qwen3-0.6B, main 5dba42b)
    else if (m->kv_split) r = "k8v4 KV cache (use --kv f16)";
    else if (m->kv_fp4) r = "fp4 KV cache (use --kv f16)";
    // R8.27: Apertus's ungated xIELU FFN is in the backward; gpt-oss's
    // clamped OAI SwiGLU is not
    else if (m->ffn_act == ACT_SWIGLU_OAI)
        r = "FFN activation not in the backward (gpt-oss)";
    else if (m->attn_gate_heads)
        r = "per-head attention output gate (spark2_5) not in the backward";
    else if (m->norm_groups > 1)
        r = "grouped RMSNorm (k2-horizon) not in the backward";
    // R8.9.4 (2026-09-08): head transforms (logit scale, softcap, suppress),
    // muP scalars and the embedding norm, the attention output gate, the
    // sandwich norms, the per-layer output scale and sliding-window
    // attention are in the backward now, each pinned by the finite-
    // difference gate on the granite and muse-glimmer fixtures. Still out:
    // the weightless V norm (only gemma-4 carries it, behind the ffn_act
    // check above), tied or absent V, PLE, sinks, ungated FFNs.
    // R8.9.5 (2026-09-22): ACT_GELU (gemma3/gemma4's tanh-GELU FFN) is in
    // the backward too, pinned by the gemma3 fixture. gemma3 has no other
    // refusal here and trains; gemma4 still refuses on v_rmsnorm below
    // (R8.9.6 is the weightless V norm and per-layer embeddings).
    // R8.9.6 (2026-09-23): the weightless V norm, an absent V projection
    // (V is the raw K projection, gemma-4's full-attention layers), the
    // shared KV of the E-series (a sharing layer's dK/dV flow to the owner's
    // projections) and the per-layer embedding branch are in the backward,
    // pinned by the gemma4, V-less and E-series fixtures. Still out: sinks,
    // ungated FFNs.
    // R8.16 (2026-10-23): partial-dimension rope trains (rope_unapply
    // rotates the same rope_dim dims the forward does; gated on llama and
    // neox fixtures rotating half of each head). That refusal had been what
    // kept stablelm out, and the backward has the RMSNorm adjoint only, so
    // LayerNorm is refused by name now.
    else if (m->norm_layernorm) r = "LayerNorm (stablelm)";
    for (int l = 0; !r && l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        bool owner = model_kv_owner(m, l) == l;
        // a DeltaNet layer has no attention: its mixer is lbw_deltanet_bw's,
        // and only the FFN checks below apply to it
        bool attn = !ly->recurrent;
        if (attn && model_kv_is_ring(m, l)) r = "recycled KV rows (RUNNER_KV_RING)";
        else if (attn && owner && !ly->wv && !m->v_rmsnorm) r = "absent V projection";
        else if (attn && owner && !ly->wk) r = "absent K projection";
        else if (ly->n_expert > 0 &&
                 (ly->exp_probs_b || ly->ffn_gate_inp_b || ly->ffn_gate_exps_b ||
                  ly->ffn_up_exps_b || ly->ffn_down_exps_b))
            r = "MoE router or expert biases";
        else if (ly->n_expert > 0 && ly->post_ffn_norm_w) r = "MoE with a post-FFN norm";
        else if (ly->n_expert > 0 && ly->ple_gate) r = "MoE with per-layer embeddings";
        else if (ly->n_expert > 0 && (ly->w_gate_shexp || ly->w_up_shexp || ly->w_down_shexp))
            r = "MoE shared experts";
        // R8.27: gate-less is in the backward for xIELU (Apertus) only
        else if (ly->n_expert == 0 && (!ly->w_up || (!ly->w_gate && m->ffn_act != ACT_XIELU)))
            r = "ungated FFN";
        else if (attn && ly->attn_sinks) r = "attention sinks";
    }
    if (r && why) snprintf(why, cap, "%s", r);
    return r == NULL;
}

bool model_lora_train_supported(model_t *m, char *why, size_t cap) {
    return lora_bw_supported(m, why, cap);
}

void model_lora_grad_zero(model_t *m) {
    if (!m->lora) return;
    int nl = lora_n_layer(m);
    for (int l = 0; l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + s];
            int64_t n_in = 0, n_out = 0;
            if (!lw->r || !lora_slot_dims(m, l, s, &n_in, &n_out, NULL, 0)) continue;
            if (lw->ga) memset(lw->ga, 0,
                sizeof(float) * (size_t)lw->r * (size_t)n_in);
            if (lw->gb) memset(lw->gb, 0,
                sizeof(float) * (size_t)n_out * (size_t)lw->r);
        }
}

float *model_lora_param(model_t *m, int layer, int slot, int which,
                        int *count) {
    int nl = lora_n_layer(m);
    if (!m->lora || layer < 0 || layer >= nl || slot < 0 ||
        slot >= LW_SLOTS) return NULL;
    struct lora_w *lw = &m->lora[(size_t)layer * LW_SLOTS + slot];
    int64_t n_in = 0, n_out = 0;
    if (!lw->r || !lora_slot_dims(m, layer, slot, &n_in, &n_out, NULL, 0)) return NULL;
    if (count) *count = which ? (int)(n_out * lw->r)
                              : (int)(lw->r * n_in);
    return which ? lw->b : lw->a;
}

float *model_lora_gradbuf(model_t *m, int layer, int slot, int which,
                          int *count) {
    int nl = lora_n_layer(m);
    if (!m->lora || layer < 0 || layer >= nl || slot < 0 ||
        slot >= LW_SLOTS) return NULL;
    struct lora_w *lw = &m->lora[(size_t)layer * LW_SLOTS + slot];
    int64_t n_in = 0, n_out = 0;
    if (!lw->r || !lora_slot_dims(m, layer, slot, &n_in, &n_out, NULL, 0)) return NULL;
    if (count) *count = which ? (int)(n_out * lw->r)
                              : (int)(lw->r * n_in);
    return which ? lw->gb : lw->ga;
}

bool model_lora_grad_alloc(model_t *m) {
    if (!m || !m->lora) return false;
    int nl = lora_n_layer(m);
    for (int l = 0; l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + s];
            int64_t n_in = 0, n_out = 0;
            if (!lw->r || !lora_slot_dims(m, l, s, &n_in, &n_out, NULL, 0)) continue;
            if (!lw->ga) lw->ga = calloc((size_t)lw->r * (size_t)n_in, sizeof(float));
            if (!lw->gb) lw->gb = calloc((size_t)n_out * (size_t)lw->r, sizeof(float));
            if (!lw->ga || !lw->gb) return false;
        }
    return true;
}

// The adapter's contribution is applied as fmaf(lw->scale, acc, yr[j]), so a
// zero scale is an exact bypass: the forward becomes the frozen base model's
// own. That is the whole implementation of pi_ref for a DPO step, and it is
// why the reference policy costs no second copy of the weights.
//
// Idempotent in both directions, because a step calls it around each of two
// reference forwards and a mismatched pair would silently train against the
// wrong reference.
bool model_lora_bypass(model_t *m, bool on) {
    if (!m || !m->lora) return false;
    if (m->gpu) {
        fprintf(stderr, "error: the adapter bypass is host-side, and this "
                "model's adapter is bound on the device — a GPU-resident "
                "reference policy would silently equal the trained one\n");
        return false;
    }
    int nl = lora_n_layer(m);
    for (int l = 0; l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + s];
            if (!lw->r) continue;
            if (on) {
                if (lw->scale != 0.0f) { lw->scale_saved = lw->scale; lw->scale = 0.0f; }
            } else if (lw->scale == 0.0f && lw->scale_saved != 0.0f) {
                lw->scale = lw->scale_saved;
            }
        }
    return true;
}

// the mean's scale on a gradient buffer; model_grad_scale_ref is the device
// twin's (k_tscale's) gate entry
static void grad_scale_buf(float *g, size_t n, float f) {
    for (size_t i = 0; i < n; i++) g[i] *= f;
}
void model_grad_scale_ref(float *g, size_t n, float f) { grad_scale_buf(g, n, f); }

void model_lora_grad_scale(model_t *m, float f) {
    if (!m || !m->lora) return;
    int nl = lora_n_layer(m);
    for (int l = 0; l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++)
            for (int w = 0; w < 2; w++) {
                int cnt = 0;
                float *g = model_lora_gradbuf(m, l, s, w, &cnt);
                if (!g) continue;
                grad_scale_buf(g, (size_t)cnt, f);
            }
}

// The normalizer of one row of logits for every training loss: the maximum
// plus the float log of the sum, in double, of expf(z - max). ONE compiled
// copy, never inlined: the cross-entropy, the distillation loss with a
// one-hot teacher, the DPO scoring pass and the evaluation row must agree on
// it bit for bit, and under -ffast-math a compiler is free to vectorize or
// reorder each inlined copy of this loop its own way. It did: built with gcc
// 16.2 for AVX-512, the copy in the cross-entropy and the copy in the
// distillation loss came out one float ulp apart on a row (R6.76).
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, noclone))
#else
__attribute__((noinline))
#endif
static double train_row_lse(const float *z, int V) {
    float mx = z[0];
    for (int i = 1; i < V; i++) if (z[i] > mx) mx = z[i];
    double sum = 0;
    for (int i = 0; i < V; i++) { sum += expf(z[i] - mx); PM_IN_ORDER(sum); }
    return (double)(mx + logf((float)sum));
}

// The same loss as the scoring half of model_lora_backward_w's taped
// forward: the row normalizer above minus the target logit, accumulated in
// double. If these two ever disagree the DPO loss and its gradient are
// computed against different policies, which is a silent wrong answer rather
// than a failure; both call the one normalizer for that reason.
bool model_seq_nll(model_t *m, const int32_t *toks, int T,
                   const float *mask, double *nll_out) {
    if (!m || T < 2 || T > m->n_ctx) return false;
    model_rope_for_len(m, T);   // R4.40: the window is one sequence of T tokens
    int V = m->n_vocab;
    double nll = 0.0;
    for (int t = 0; t < T; t++) {
        float *lg = model_forward(m, toks[t], t);
        if (!lg) return false;
        if (t < T - 1 && (!mask || mask[t] != 0.0f)) {
            double w = mask ? (double)mask[t] : 1.0;
            nll += w * (train_row_lse(lg, V) - (double)lg[toks[t + 1]]);
        }
    }
    if (nll_out) *nll_out = nll;
    return true;
}

// attention score/softmax backward for a range of kv-head groups — the
// tpool worker lora_layer_bw dispatches. See the call site for why the
// partition is byte-exact.
typedef struct {
    const uint8_t *kc_l, *vc_l;
    const float *q, *dao;
    float *dq, *dk, *dv;
    int T, n_head, kv_mul, hd, q_dim, kv_dim;
    size_t k_row_b, v_row_b;   // f16 rows (training refuses quantized caches)
    float scale;
    int swa;               // window rows on a sliding layer, else 0
    bool f32;              // R8.25.2 --train-kv-f32: f32 rows, not f16
} attn_bw_job;

// one cached K or V element in the backward: f16, or f32 under --train-kv-f32
static inline float kvbw_at(const attn_bw_job *jb, const uint8_t *row, int i) {
    return jb->f32 ? ((const float *)row)[i] : f16_load((const f16_t *)row + i);
}

// first attended position of t: the forward's own rule (attn_job.t0)
static inline int attn_window_start(int swa, int t) {
    return swa > 0 && t - swa + 1 > 0 ? t - swa + 1 : 0;
}

// The same backward in blocks of ATB positions, two pooled passes a block
// (R8.19). Pass 1, one item per (position, head): the probabilities, dp and
// sum_pd, then the score gradient and dq's chain over s ascending, keeping
// the block's p and score gradients. Pass 2, one item per (key position,
// kv head): dK[s] and dV[s] take the block's terms in t ascending, h
// ascending order, and blocks run in ascending t, so every element's chain
// is the serial sweep's (t asc, h asc, s asc); the items only spread the
// work. It was split by kv-head group, which kept a GQA layer with four kv
// heads on four threads.
enum { ATB = 64 };
typedef struct {
    const attn_bw_job *jb;
    int tb0, tbn;       // the block: positions [tb0, tb0 + tbn)
    float *P, *DS;      // [tbn][n_head][T]
} attn_bw_blk;

static void attn_bw_p1(void *ctx, int i0, int i1) {
    attn_bw_blk *B = ctx;
    const attn_bw_job *jb = B->jb;
    int hd = jb->hd, T = jb->T, H = jb->n_head;
    for (int it = i0; it < i1; it++) {
        int tt = it / H, h = it % H, t = B->tb0 + tt, kvh = h / jb->kv_mul;
        size_t hoff = (size_t)kvh * hd * (jb->f32 ? sizeof(float) : sizeof(f16_t));
        float *p = B->P + ((size_t)tt * H + h) * T;
        float *ds = B->DS + ((size_t)tt * H + h) * T;
        const float *qh = jb->q + (size_t)t * jb->q_dim + (size_t)h * hd;
        const float *daoh = jb->dao + (size_t)t * jb->q_dim + (size_t)h * hd;
        float *dqh = jb->dq + (size_t)t * jb->q_dim + (size_t)h * hd;
        int t0 = attn_window_start(jb->swa, t);
        for (int s = t0; s <= t; s++) {
            const uint8_t *kh = jb->kc_l + (size_t)s * jb->k_row_b + hoff;
            float sc = 0;
            for (int i = 0; i < hd; i++)
                sc += qh[i] * kvbw_at(jb, kh, i);
            p[s] = sc * jb->scale;
        }
        softmax(p + t0, t - t0 + 1);
        float sum_pd = 0.0f;
        for (int s = t0; s <= t; s++) {
            const uint8_t *vh = jb->vc_l + (size_t)s * jb->v_row_b + hoff;
            float dp = 0.0f;
            for (int i = 0; i < hd; i++)
                dp = fmaf(daoh[i], kvbw_at(jb, vh, i), dp);
            ds[s] = dp;
            sum_pd = fmaf(p[s], dp, sum_pd);
        }
        for (int s = t0; s <= t; s++) {
            const uint8_t *kh = jb->kc_l + (size_t)s * jb->k_row_b + hoff;
            float dsc = p[s] * (ds[s] - sum_pd) * jb->scale;
            ds[s] = dsc;
            for (int i = 0; i < hd; i++)
                dqh[i] = fmaf(dsc, kvbw_at(jb, kh, i), dqh[i]);
        }
    }
}

static void attn_bw_p2(void *ctx, int i0, int i1) {
    attn_bw_blk *B = ctx;
    const attn_bw_job *jb = B->jb;
    int hd = jb->hd, T = jb->T, H = jb->n_head, kv_mul = jb->kv_mul;
    int n_kv = H / kv_mul;
    for (int it = i0; it < i1; it++) {
        int s = it / n_kv, kvh = it % n_kv;
        float *dks = jb->dk + (size_t)s * jb->kv_dim + (size_t)kvh * hd;
        float *dvs = jb->dv + (size_t)s * jb->kv_dim + (size_t)kvh * hd;
        for (int tt = 0; tt < B->tbn; tt++) {
            int t = B->tb0 + tt;
            if (t < s || s < attn_window_start(jb->swa, t)) continue;
            for (int h = kvh * kv_mul; h < (kvh + 1) * kv_mul; h++) {
                const float *qh = jb->q + (size_t)t * jb->q_dim + (size_t)h * hd;
                const float *daoh = jb->dao + (size_t)t * jb->q_dim + (size_t)h * hd;
                size_t r = ((size_t)tt * H + h) * T + (size_t)s;
                float dsc = B->DS[r], ps = B->P[r];
                for (int i = 0; i < hd; i++) {
                    dks[i] = fmaf(dsc, qh[i], dks[i]);
                    dvs[i] = fmaf(ps, daoh[i], dvs[i]);
                }
            }
        }
    }
}

// the window's attention backward in blocks; false when a block's buffers
// cannot be allocated
static bool attn_bw_run(tpool *tp, const attn_bw_job *jb) {
    int T = jb->T, H = jb->n_head, n_kv = H / jb->kv_mul;
    int tbmax = T < ATB ? T : ATB;
    float *P = malloc(sizeof(float) * (size_t)tbmax * H * T);
    float *DS = malloc(sizeof(float) * (size_t)tbmax * H * T);
    bool ok = P && DS;
    for (int tb0 = 0; ok && tb0 < T; tb0 += ATB) {
        attn_bw_blk B = { jb, tb0, T - tb0 < ATB ? T - tb0 : ATB, P, DS };
        tpool_run(tp, attn_bw_p1, &B, B.tbn * H);
        // key positions up to the block's last row
        tpool_run(tp, attn_bw_p2, &B, (tb0 + B.tbn) * n_kv);
    }
    free(P);
    free(DS);
    return ok;
}

// One layer's reverse sweep. dx enters as the grad wrt the layer's OUTPUT
// residual stream (per position) and leaves as the grad wrt its INPUT.
// Phase R recomputes the layer's forward internals from the tape (attention
// via the production attn_heads worker so the recomputed values are the
// forward's bits); phase B1 walks positions doing FFN + attention backward
// (accumulating the cross-position dK/dV); phase B2 finishes the projection
// backwards once dK/dV are complete; phase B3 folds the attn-norm backward
// into the residual path.
// RUNNER_TRAIN_PROF phase accumulators (the backward runs on the serial
// spine, so plain globals are race-free): R recompute / B1 sites / the
// attention layers' B1 attention / B2+B3 / a DeltaNet layer's mixer sites.
// The mixer's sites had shared the attention column, and a 10.7 s "attn"
// that was 3.2 s of attention was read as attention (2026-10-23). lbw_dev
// holds the device products' wall time inside each phase.
enum { LBW_R, LBW_SITES, LBW_ATTN, LBW_B2B3, LBW_DN_SITES, LBW_N };
static double lbw_prof[LBW_N], lbw_dev[LBW_N];

// close phase k now: its wall time since *lt, and the device's share of it
static void lbw_tick(model_t *m, int k, double *lt, double *dt) {
    double n2 = plat_now(), d2 = gpu_train_dev_wall(m);
    lbw_prof[k] += n2 - *lt;
    lbw_dev[k] += d2 - *dt;
    *lt = n2;
    *dt = d2;
}

// One layer's reverse sweep, shared by its phases: the shapes resolved once,
// every buffer the phases read and write, and the profile clock.
// Every phase is a NUM_STAGE: compiled on its own, a phase changed the
// trained adapter's bytes in the default build (on the Gemma families with
// clang on arm64, on the MoE adapters with clang on x86-64).
typedef struct {
    bool lprof;
    double lt, dt;   // the profile clock, and the device wall time at lt
    layer_t *ly;
    int E;
    int hd;
    int n_head;
    int q_dim;
    int kv_dim;
    int n_kv;
    int kv_mul;
    int nff;
    bool moe;
    int ne_x;
    int used;
    int nfe;
    float scale;
    const uint8_t *kc_l;
    const uint8_t *vc_l;
    size_t k_row_b;
    size_t v_row_b;
    const float *tape_x;
    int hd_l;
    int owner_l;
    bool owns;
    bool vnorm;
    bool vfromk;
    bool need_kpre;
    bool ple;
    int P;
    float *qpre;
    float *kpre;
    float *vpre;
    float *dvn;
    float *xpost;
    float *ptt;
    float *pga;
    float *puu;
    float *pdu;
    float *pdg;
    float *pdx;
    float *xn1;
    float *xa;
    float *xn2;
    float *q;
    float *ao;
    float *g;
    float *u;
    float *dxn1;
    float *dxa;
    float *dq;
    float *dk;
    float *dv;
    float *hact;
    float *dhact;
    float *dgu;
    float *dxn2;
    float *dao;
    float *tmpE;
    float *tmpH;   // one QK-norm group's adjoint: hd_l wide, or q_dim / kv_dim for olmo2's full width (R6.68.91)
    bool gate;
    float rs;
    int swa;
    float *gpre;
    float *aopre;
    float *dg;
    float *dxg;
    float *opre;
    float *fpre;
    int *msel;
    float *mselw;
    float *mprob;
    float *mg;
    float *mu;
    float *mh;
    float *mdh;
    float *mdg;
    float *mdu;
    float *md;
    float *mdr;
    float *dbr;
    float *dyb;
    // R8.16: a qwen35 full-attention layer projects Q and its output gate in
    // one matrix, interleaved per head ([q_h | gate_h], 2*q_dim rows); the
    // two gradients go back through it as one interleaved plane
    bool q35;
    float *dqg;
    bool ffn_pinned;   // R8.24.1: g, u, dhact, dgu are the context's blocks
} lbw_state;

// The sweep's shapes and buffers, and the layer output scale applied to dx;
// false when an allocation failed (the phases then do nothing).
NUM_STAGE bool lbw_state_init(model_t *m, int l, int T, float *dx, lbw_state *s) {
    bool lprof = getenv("RUNNER_TRAIN_PROF") != NULL;
    double lt = lprof ? plat_now() : 0;
    layer_t *ly = &m->layers[l];
    int E = m->n_embd;
    int hd = model_head_dim(m, l), n_head = m->n_head;
    int q_dim = model_q_dim(m, l), kv_dim = model_kv_dim(m, l);
    // a DeltaNet layer owns no KV heads (R3.44) and its backward reads none
    // of the K/V buffers below; it keeps the attention shape it had, so the
    // GQA ratio stays defined and no buffer is a zero-size allocation
    if (ly->recurrent && kv_dim == 0) kv_dim = m->n_head_kv * hd;
    int n_kv = kv_dim / hd, kv_mul = n_head / n_kv;
    int nff = ly->n_ff;
    // R17.3: a sparse-MoE layer (attention-only adapter) recomputes its
    // routing and the selected experts instead of a dense FFN, and its
    // backward runs through the frozen experts and router; the dense FFN
    // buffers below stay one element wide for it.
    bool moe = ly->n_expert > 0;
    int ne_x = moe ? ly->n_expert : 0, used = moe ? m->n_expert_used : 0;
    int nfe = moe ? m->n_ff_exp : 0;
    if (moe) nff = 1;
    float scale = model_attn_scale(m, l);
    const uint8_t *kc_l = (const uint8_t *)m->kcache + model_k_byte_off(m, l);
    const uint8_t *vc_l = (const uint8_t *)m->vcache + model_v_byte_off(m, l);
    size_t k_row_b = model_k_row_bytes(m, l), v_row_b = model_v_row_bytes(m, l);
    const float *tape_x = m->tape + (size_t)l * m->tape_T * E;

    int hd_l = hd;
    size_t szE = sizeof(float) * (size_t)T * E;
    // R8.9.6 shapes: a layer that shares another layer's cache computes no
    // K/V of its own (its dK/dV go to the owner); a V-norm layer keeps its
    // pre-norm V (or, with no V projection, the raw K it reuses as V); an
    // E-series layer adds its per-layer embedding branch on the post-FFN
    // residual.
    int owner_l = model_kv_owner(m, l);
    bool owns = owner_l == l;
    bool vnorm = owns && m->v_rmsnorm;
    bool vfromk = owns && !ly->wv;           // V is the raw K projection
    bool need_kpre = owns && (ly->knorm_w || vfromk);
    bool ple = ly->ple_gate && ly->ple_proj && m->bw_ple;
    int P = m->n_embd_ple;
    float *qpre = ly->qnorm_w ? malloc(sizeof(float) * (size_t)T * q_dim)
                              : NULL;
    float *kpre = need_kpre ? malloc(sizeof(float) * (size_t)T * kv_dim)
                            : NULL;
    float *vpre = vnorm ? malloc(sizeof(float) * (size_t)T * kv_dim) : NULL;
    float *dvn  = vnorm ? calloc((size_t)T * kv_dim, sizeof(float)) : NULL;
    float *xpost = ple ? malloc(sizeof(float) * (size_t)T * E) : NULL;
    float *ptt  = ple ? malloc(sizeof(float) * (size_t)T * P) : NULL;
    float *pga  = ple ? malloc(sizeof(float) * (size_t)T * P) : NULL;
    float *puu  = ple ? malloc(sizeof(float) * (size_t)T * E) : NULL;
    float *pdu  = ple ? calloc((size_t)T * E, sizeof(float)) : NULL;
    float *pdg  = ple ? calloc((size_t)T * P, sizeof(float)) : NULL;
    float *pdx  = ple ? calloc((size_t)T * E, sizeof(float)) : NULL;
    float *xn1 = malloc(sizeof(float) * (size_t)T * E);
    float *xa  = malloc(szE);
    float *xn2 = malloc(szE);
    float *q   = malloc(sizeof(float) * (size_t)T * q_dim);
    float *ao  = malloc(sizeof(float) * (size_t)T * q_dim);
    // R8.24.1 A4: under --train-gpu the four n_ff-wide planes the device
    // products fill or read (g, u, dhact, dgu) are the training context's
    // pinned blocks, the same four for every layer (dhact cleared, as calloc
    // gives it); without all four, the allocations as before
    size_t szF = sizeof(float) * (size_t)T * nff;
    float *pin[4] = { NULL, NULL, NULL, NULL };
    bool ffn_pinned = false;
    if (m->train_dev) {
        for (int i = 0; i < 4; i++) pin[i] = gpu_train_host_buf(m, i, szF);
        ffn_pinned = pin[0] && pin[1] && pin[2] && pin[3];
        if (ffn_pinned) memset(pin[2], 0, szF);
    }
    float *g   = ffn_pinned ? pin[0] : malloc(sizeof(float) * (size_t)T * nff);
    float *u   = ffn_pinned ? pin[1] : malloc(sizeof(float) * (size_t)T * nff);
    // window-wide gradient buffers: slice 3 runs each projection site as
    // ONE batched transposed matvec over all T positions, so the per-site
    // dy/dx live as [T][dim] planes rather than single reused rows
    float *dxn1 = calloc((size_t)T * E, sizeof(float));
    float *dxa  = malloc(szE);
    float *dq   = calloc((size_t)T * q_dim, sizeof(float));
    float *dk   = calloc((size_t)T * kv_dim, sizeof(float));
    float *dv   = calloc((size_t)T * kv_dim, sizeof(float));
    float *hact = malloc(sizeof(float) * (size_t)T * nff);
    float *dhact = ffn_pinned ? pin[2] : calloc((size_t)T * nff, sizeof(float));
    float *dgu  = ffn_pinned ? pin[3] : malloc(sizeof(float) * (size_t)T * nff);
    float *dxn2 = calloc((size_t)T * E, sizeof(float));
    float *dao  = calloc((size_t)T * q_dim, sizeof(float));
    float *tmpE = malloc(sizeof(float) * (size_t)E);
    // a QK-norm group's adjoint, as wide as the group: one head (a stack buffer of 512 was written past by a wider
    // head, R6.68.91), or olmo2's whole q or k projection (R4.50.3)
    int qk_group = m->qk_norm_full ? (q_dim > kv_dim ? q_dim : kv_dim) : hd_l;
    float *tmpH = malloc(sizeof(float) * (size_t)(qk_group > hd_l ? qk_group : hd_l));
    // R8.9.4 shapes: the attention output gate keeps its pre-activation and
    // the ungated attention output; the sandwich norms keep each branch's
    // pre-norm output; the residual scale and the per-layer output scale are
    // scalars applied where the forward applies them.
    bool q35 = m->qwen35 && !ly->recurrent;
    bool gate = (m->attn_out_gate && ly->wq_gate) || q35;
    float rs = m->resid_scale != 0.0f ? m->resid_scale : 1.0f;
    float os = ly->out_scale != 0.0f ? ly->out_scale : 1.0f;
    int swa = model_is_swa(m, l) ? m->swa_window : 0;
    float *gpre  = gate ? malloc(sizeof(float) * (size_t)T * q_dim) : NULL;
    float *aopre = gate ? malloc(sizeof(float) * (size_t)T * q_dim) : NULL;
    float *dg    = gate ? malloc(sizeof(float) * (size_t)T * q_dim) : NULL;
    float *dxg   = gate ? calloc((size_t)T * E, sizeof(float)) : NULL;
    float *opre  = ly->post_attn_norm_w ? malloc(szE) : NULL;
    float *fpre  = ly->post_ffn_norm_w ? malloc(szE) : NULL;
    int   *msel  = moe ? malloc(sizeof(int) * (size_t)T * used) : NULL;
    float *mselw = moe ? malloc(sizeof(float) * (size_t)T * used) : NULL;
    float *mprob = moe ? malloc(sizeof(float) * (size_t)T * ne_x) : NULL;
    float *mg    = moe ? malloc(sizeof(float) * (size_t)T * used * nfe) : NULL;
    float *mu    = moe ? malloc(sizeof(float) * (size_t)T * used * nfe) : NULL;
    float *mh    = moe ? malloc(sizeof(float) * (size_t)nfe) : NULL;
    float *mdh   = moe ? malloc(sizeof(float) * (size_t)nfe) : NULL;
    float *mdg   = moe ? malloc(sizeof(float) * (size_t)nfe) : NULL;
    float *mdu   = moe ? malloc(sizeof(float) * (size_t)nfe) : NULL;
    float *md    = moe ? malloc(sizeof(float) * (size_t)E) : NULL;
    float *mdr   = moe ? malloc(sizeof(float) * (size_t)ne_x) : NULL;
    float *dqg   = q35 ? malloc(sizeof(float) * (size_t)T * 2 * q_dim) : NULL;
    float *dbr   = malloc(szE);   // a branch output's gradient, per window
    float *dyb   = malloc(sizeof(float) * (size_t)E);  // one scaled row
    bool ok = xn1 && xa && xn2 && q && ao && g && u && dxn1 && dxa && dq &&
              dk && dv && hact && dhact && dgu && dxn2 && dao && tmpE && tmpH &&
              dbr && dyb && (!gate || (gpre && aopre && dg && dxg)) &&
              (!q35 || dqg) &&
              (!ly->post_attn_norm_w || opre) && (!ly->post_ffn_norm_w || fpre) &&
              (!ly->qnorm_w || qpre) && (!need_kpre || kpre) &&
              (!vnorm || (vpre && dvn)) &&
              (!ple || (xpost && ptt && pga && puu && pdu && pdg && pdx)) &&
              (!moe || (used <= MOE_USED_MAX && msel && mselw && mprob && mg && mu && mh &&
                        mdh && mdg && mdu && md && mdr));
    // the per-layer output scale multiplies the whole residual stream after
    // the layer, so every gradient inside the layer carries it
    if (ok && os != 1.0f)
        for (size_t i = 0; i < (size_t)T * E; i++) dx[i] *= os;
    s->lprof = lprof;
    s->lt = lt;
    s->dt = lprof ? gpu_train_dev_wall(m) : 0;
    s->ly = ly;
    s->E = E;
    s->hd = hd;
    s->n_head = n_head;
    s->q_dim = q_dim;
    s->kv_dim = kv_dim;
    s->n_kv = n_kv;
    s->kv_mul = kv_mul;
    s->nff = nff;
    s->moe = moe;
    s->ne_x = ne_x;
    s->used = used;
    s->nfe = nfe;
    s->scale = scale;
    s->kc_l = kc_l;
    s->vc_l = vc_l;
    s->k_row_b = k_row_b;
    s->v_row_b = v_row_b;
    s->tape_x = tape_x;
    s->hd_l = hd_l;
    s->owner_l = owner_l;
    s->owns = owns;
    s->vnorm = vnorm;
    s->vfromk = vfromk;
    s->need_kpre = need_kpre;
    s->ple = ple;
    s->P = P;
    s->qpre = qpre;
    s->kpre = kpre;
    s->vpre = vpre;
    s->dvn = dvn;
    s->xpost = xpost;
    s->ptt = ptt;
    s->pga = pga;
    s->puu = puu;
    s->pdu = pdu;
    s->pdg = pdg;
    s->pdx = pdx;
    s->xn1 = xn1;
    s->xa = xa;
    s->xn2 = xn2;
    s->q = q;
    s->ao = ao;
    s->g = g;
    s->u = u;
    s->dxn1 = dxn1;
    s->dxa = dxa;
    s->dq = dq;
    s->dk = dk;
    s->dv = dv;
    s->hact = hact;
    s->dhact = dhact;
    s->dgu = dgu;
    s->dxn2 = dxn2;
    s->dao = dao;
    s->tmpE = tmpE;
    s->tmpH = tmpH;
    s->gate = gate;
    s->rs = rs;
    s->swa = swa;
    s->gpre = gpre;
    s->aopre = aopre;
    s->dg = dg;
    s->dxg = dxg;
    s->opre = opre;
    s->fpre = fpre;
    s->msel = msel;
    s->mselw = mselw;
    s->mprob = mprob;
    s->mg = mg;
    s->mu = mu;
    s->mh = mh;
    s->mdh = mdh;
    s->mdg = mdg;
    s->mdu = mdu;
    s->md = md;
    s->mdr = mdr;
    s->dbr = dbr;
    s->dyb = dyb;
    s->q35 = q35;
    s->dqg = dqg;
    s->ffn_pinned = ffn_pinned;
    return ok;
}

// Phase R: the layer's forward internals recomputed from the tape, attention
// through the production worker.
static void attn_dev_why_once(int slot, const char *why);   // below, beside attn_rows
NUM_STAGE void lbw_recompute(model_t *m, int l, int T, float *dx, lbw_state *s, bool *okp) {
    bool lprof = s->lprof;
    double lt = s->lt;
    layer_t *ly = s->ly;
    int E = s->E;
    int hd = s->hd;
    int n_head = s->n_head;
    int q_dim = s->q_dim;
    int kv_dim = s->kv_dim;
    int nff = s->nff;
    bool moe = s->moe;
    int ne_x = s->ne_x;
    int used = s->used;
    int nfe = s->nfe;
    float scale = s->scale;
    const uint8_t *kc_l = s->kc_l;
    const uint8_t *vc_l = s->vc_l;
    size_t k_row_b = s->k_row_b;
    size_t v_row_b = s->v_row_b;
    const float *tape_x = s->tape_x;
    int hd_l = s->hd_l;
    bool vnorm = s->vnorm;
    bool need_kpre = s->need_kpre;
    float *qpre = s->qpre;
    float *kpre = s->kpre;
    float *vpre = s->vpre;
    float *xn1 = s->xn1;
    float *xa = s->xa;
    float *xn2 = s->xn2;
    float *q = s->q;
    float *ao = s->ao;
    float *g = s->g;
    float *u = s->u;
    float *hact = s->hact;
    bool gate = s->gate;
    float rs = s->rs;
    int swa = s->swa;
    float *gpre = s->gpre;
    float *aopre = s->aopre;
    float *opre = s->opre;
    int *msel = s->msel;
    float *mselw = s->mselw;
    float *mprob = s->mprob;
    float *mg = s->mg;
    float *mu = s->mu;
    bool ok = *okp;
    // ---- phase R: recompute forward internals from the tape. Staged so
    // every projection runs as ONE product over the window (R8.19): each
    // weight decoded once per exact-columns pass instead of once a
    // position, every column the batch-1 dot's bits (t_mv_exact), so the
    // values are the per-position recompute's byte for byte. The adapter
    // deltas, norms, rope and attention stay per position, in the forward's
    // order within each position.
    float *ob = ok ? malloc(sizeof(float) * (size_t)T * E) : NULL;
    if (!ob) ok = false;
    for (int t = 0; ok && t < T; t++) {
        if (m->post_norm_only)   // olmo2 (R4.50.3): the attention reads the residual itself, as layer_mixer_input
            memcpy(xn1 + (size_t)t * E, tape_x + (size_t)t * E, sizeof(float) * (size_t)E);
        else
            xnorm(m, xn1 + (size_t)t * E, tape_x + (size_t)t * E, ly->attn_norm_w,
                  ly->attn_norm_b, E, m->rms_eps);
    }
    bool ex = t_mv_exact;
    t_mv_exact = true;
    if (ok && t_mv_dev == m) {
        // R8.24.1: under --train-gpu the products of xn1 below in one round
        // trip (matvec_b_parts' device mode), in the same order
        mv_part xp[4];
        int np = 0;
        if (s->q35)
            xp[np++] = (mv_part){ s->dqg, 2 * q_dim, ly->wq, 2 * q_dim, ly->bq };
        else
            xp[np++] = (mv_part){ q, q_dim, ly->wq, q_dim, ly->bq };
        if (need_kpre)
            xp[np++] = (mv_part){ kpre, kv_dim, ly->wk, kv_dim, ly->bk };
        if (vnorm && ly->wv)
            xp[np++] = (mv_part){ vpre, kv_dim, ly->wv, kv_dim, ly->bv };
        if (gate && !s->q35)
            xp[np++] = (mv_part){ gpre, q_dim, ly->wq_gate, q_dim, NULL };
        matvec_b_parts(m->tp, xp, np, xn1, E, E, T);
    } else
    if (ok) {
        // qwen35's fused Q/gate plane goes to dqg (scratch until B2)
        if (s->q35)
            matvec_b(m->tp, s->dqg, 2 * q_dim, ly->wq, xn1, E, E, 2 * q_dim,
                     ly->bq, T);
        else
            matvec_b(m->tp, q, q_dim, ly->wq, xn1, E, E, q_dim, ly->bq, T);
        if (need_kpre)
            matvec_b(m->tp, kpre, kv_dim, ly->wk, xn1, E, E, kv_dim, ly->bk, T);
        if (vnorm && ly->wv)
            matvec_b(m->tp, vpre, kv_dim, ly->wv, xn1, E, E, kv_dim, ly->bv, T);
        // afmoe/muse: the output gate's own frozen projection of the normed
        // input (qwen35's comes out of the fused Q projection)
        if (gate && !s->q35)
            matvec_b(m->tp, gpre, q_dim, ly->wq_gate, xn1, E, E, q_dim, NULL, T);
    }
    t_mv_exact = ex;
    // and the adapter deltas on them, every row on the pool
    if (ok) {
        if (s->q35)
            lora_site_fw(m, l, LW_Q, s->dqg, xn1, E, 2 * q_dim, T);
        else
            lora_site_fw(m, l, LW_Q, q, xn1, E, q_dim, T);
        if (need_kpre) lora_site_fw(m, l, LW_K, kpre, xn1, E, kv_dim, T);
        if (vnorm && ly->wv) lora_site_fw(m, l, LW_V, vpre, xn1, E, kv_dim, T);
    }
    // R8.24.1 B, the layer driver's second slot: in a device step the
    // attention over all T positions runs on the device (B4's twin of
    // attn_run, every position's job as below) once every q row is ready; a
    // decline runs attn_run a position, as before. Each position's attention
    // reads only its own q row and the cache, so the order is the same.
    int n_kv_h = hd > 0 ? kv_dim / hd : 0;
    bool dev_attn = false;
    if (ok && m->train_dev_ffn && t_mv_dev == m) {
        const char *why = model_attn_dev_why(m, l, 0, T, hd, n_kv_h, q_dim, q_dim);
        if (why) attn_dev_why_once(2, why);
        dev_attn = !why;
    }
    for (int t = 0; ok && t < T; t++) {
        float *qt = q + (size_t)t * q_dim;
        if (s->q35) {
            // the per-head split the forward makes (attn_project), of the
            // fused projection with its adapter over all 2*q_dim rows
            float *qg = s->dqg + (size_t)t * 2 * q_dim;
            for (int h = 0; h < n_head; h++) {
                memcpy(qt + (size_t)h * hd, qg + (size_t)h * 2 * hd,
                       sizeof(float) * (size_t)hd);
                memcpy(gpre + (size_t)t * q_dim + (size_t)h * hd,
                       qg + (size_t)h * 2 * hd + hd, sizeof(float) * (size_t)hd);
            }
        }
        if (ly->qnorm_w) {
            memcpy(qpre + (size_t)t * q_dim, qt,
                   sizeof(float) * (size_t)q_dim);
            // olmo2: one group over the whole projection, as attn_rope_store
            if (m->qk_norm_full) qk_norm(qt, ly->qnorm_w, 1, q_dim, m->rms_eps);
            else                 qk_norm(qt, ly->qnorm_w, n_head, hd_l, m->rms_eps);
        }
        if (model_layer_ropes(m, l))
            rope_apply(m, qt, n_head, t, l);
        if (model_temp_applies(m, l)) {
            // the serving forward's temperature, where it applies: a NoPE
            // layer's only Q transform (recomputing with rope there handed
            // the adjoint a Q the model never used: NoPE fixture FD worst
            // relative error 1.7 before this branch), or mistral3's after rope
            float ts = model_attn_temp(m, t);
            if (ts != 1.0f)
                for (int i = 0; i < q_dim; i++) qt[i] *= ts;
        }
        // the pre-norm V the forward normalised before caching: its own
        // projection, or the raw K projection when the layer ships none
        if (vnorm && !ly->wv)
            memcpy(vpre + (size_t)t * kv_dim, kpre + (size_t)t * kv_dim,
                   sizeof(float) * (size_t)kv_dim);
        if (!dev_attn) {
            attn_job aj = { m, kc_l, vc_l, qt, ao + (size_t)t * q_dim, t,
                           attn_window_start(swa, t),
                           hd, kv_dim, k_row_b, v_row_b, 0,
                           model_kv_kind_k(m), model_kv_kind_v(m), scale, NULL, NULL, 0, 0 };
            attn_run(m, &aj, n_head);
        }
    }
    if (ok && dev_attn) {
        tattn_args ta = { T, n_head, n_head / n_kv_h, hd, q_dim, kv_dim, swa,
                          (ka_u64)k_row_b, (ka_u64)v_row_b, scale,
                          model_kv_kind_k(m), model_kv_kind_v(m), 0 };
        if (!gpu_train_attn_fw_check(m, &ta, kc_l, vc_l, q, ao))
            for (int t = 0; t < T; t++) {
                attn_job aj = { m, kc_l, vc_l, q + (size_t)t * q_dim, ao + (size_t)t * q_dim, t,
                               attn_window_start(swa, t),
                               hd, kv_dim, k_row_b, v_row_b, 0,
                               model_kv_kind_k(m), model_kv_kind_v(m), scale, NULL,
                               NULL, 0, 0 };
                attn_run(m, &aj, n_head);
            }
    }
    for (int t = 0; ok && t < T; t++) {
        if (gate) {
            // sigmoid gate applied element-wise to the attention output
            float *gt = gpre + (size_t)t * q_dim;
            float *aot = ao + (size_t)t * q_dim;
            memcpy(aopre + (size_t)t * q_dim, aot, sizeof(float) * (size_t)q_dim);
            for (int i = 0; i < q_dim; i++)
                aot[i] *= sigmoid_f(gt[i]);
        }
    }
    t_mv_exact = true;
    if (ok)
        matvec_b(m->tp, ob, E, ly->wo, ao, q_dim, q_dim, E, ly->bo, T);
    t_mv_exact = ex;
    if (ok) lora_site_fw(m, l, LW_O, ob, ao, q_dim, E, T);
    for (int t = 0; ok && t < T; t++) {
        const float *xt = tape_x + (size_t)t * E;
        float *ot = ob + (size_t)t * E;
        if (ly->post_attn_norm_w) {
            memcpy(opre + (size_t)t * E, ot, sizeof(float) * (size_t)E);
            rmsnorm(ot, ot, ly->post_attn_norm_w, E, m->post_norm_eps);
        }
        float *xat = xa + (size_t)t * E;
        for (int i = 0; i < E; i++) xat[i] = xt[i] + rs * ot[i];
        if (m->post_norm_only)   // olmo2: the MLP reads the residual itself
            memcpy(xn2 + (size_t)t * E, xat, sizeof(float) * (size_t)E);
        else
            xnorm(m, xn2 + (size_t)t * E, xat, ly->ffn_norm_w, ly->ffn_norm_b, E,
                  m->rms_eps);
    }
    free(ob);
    for (int t = 0; ok && moe && t < T; t++) {
        // the forward's own router (selection and weights), then the
        // router's probabilities for the softmax-over-all adjoint, then
        // each selected expert's gate and up
        float *x2 = xn2 + (size_t)t * E;
        int *sl = msel + (size_t)t * used;
        float *sw = mselw + (size_t)t * used;
        // row t sat at position t of the taped forward (it starts at 0)
        moe_route_at(m, ly, x2, t, sl, sw, false);
        float *pr = mprob + (size_t)t * ne_x;
        matvec_b(m->tp, pr, ne_x, ly->ffn_gate_inp, x2, E, E, ne_x, NULL, 1);
        if (m->expert_gating == EXPERT_GATE_SOFTMAX) {
            float mx = pr[0], ssum = 0.0f;
            for (int e = 1; e < ne_x; e++) if (pr[e] > mx) mx = pr[e];
            for (int e = 0; e < ne_x; e++) { pr[e] = expf(pr[e] - mx); ssum += pr[e]; PM_IN_ORDER(ssum); }
            for (int e = 0; e < ne_x; e++) pr[e] /= ssum;
        }
        for (int k = 0; k < used; k++) {
            gguf_tensor gv = moe_expert_weight(ly, 0, sl[k], E, nfe);
            gguf_tensor uv = moe_expert_weight(ly, 1, sl[k], E, nfe);
            matvec_b(m->tp, mg + ((size_t)t * used + k) * nfe, nfe, &gv, x2,
                     E, E, nfe, NULL, 1);
            matvec_b(m->tp, mu + ((size_t)t * used + k) * nfe, nfe, &uv, x2,
                     E, E, nfe, NULL, 1);
        }
    }
    // a gate-less FFN (Apertus) is up -> xIELU -> down, as serving's
    // layer_dense_ffn takes it; any other gate-less activation is not covered
    if (ok && !moe && !ly->w_gate && m->ffn_act != ACT_XIELU) ok = false;
    if (ok && !moe && ly->w_gate && m->train_dev_ffn) {
        // R8.24.1 B: gate, up, their adapters and act(g)*u on the device, kept
        // there for the sites (g, u and hact are not filled on the host)
        ok = gpu_train_ffn_recompute(m, l, ly->w_gate, ly->w_up, xn2, E, nff, T);
        if (!ok)
            fprintf(stderr, "error: --train-gpu: layer %d's FFN failed on the device\n", l);
    } else
    if (ok && !moe && ly->w_gate && t_mv_dev == m) {
        // R8.24.1: gate and up of xn2 in one round trip under --train-gpu
        mv_part gu[2] = { { g, nff, ly->w_gate, nff, NULL },
                          { u, nff, ly->w_up,   nff, NULL } };
        t_mv_exact = true;
        matvec_b_parts(m->tp, gu, 2, xn2, E, E, T);
        t_mv_exact = ex;
        lora_site_fw(m, l, LW_GATE, g, xn2, E, nff, T);
        lora_site_fw(m, l, LW_UP, u, xn2, E, nff, T);
    } else
    if (ok && !moe) {
        t_mv_exact = true;
        if (ly->w_gate) matvec_b(m->tp, g, nff, ly->w_gate, xn2, E, E, nff, NULL, T);
        matvec_b(m->tp, u, nff, ly->w_up, xn2, E, E, nff, NULL, T);
        t_mv_exact = ex;
        if (ly->w_gate) lora_site_fw(m, l, LW_GATE, g, xn2, E, nff, T);
        lora_site_fw(m, l, LW_UP, u, xn2, E, nff, T);
    }

    if (lprof) lbw_tick(m, LBW_R, &lt, &s->dt);
    if (ok && !moe && ly->w_gate && m->train_dev_ffn) {
        // R8.24.1 B: act(g)*u is on the device (gpu_train_ffn_recompute)
    } else if (ok && !moe && ly->w_gate && m->train_dev)
        lffn_pool(m, LFFN_HACT, T, nff, g, u, NULL, hact);
    else
    for (int t = 0; ok && !moe && t < T; t++) {
        const float *gt = g + (size_t)t * nff, *ut = u + (size_t)t * nff;
        float *ht = hact + (size_t)t * nff;
        // gated_act and xielu themselves (not a re-transcription here), so
        // the tape's recomputed forward is bit-identical to serving's
        if (!ly->w_gate) {
            float an = m->xielu_an[l], ap = m->xielu_ap[l];
            float bb = m->xielu_b[l], ep = m->xielu_eps[l];
            for (int i = 0; i < nff; i++) ht[i] = xielu(ut[i], an, ap, bb, ep);
        } else {
            for (int i = 0; i < nff; i++) ht[i] = gated_act(m->ffn_act, gt[i], ut[i]);
        }
    }
    *okp = ok;
    s->lt = lt;
}

// Phase P: the per-layer embedding branch's adjoint on the post-FFN residual.
NUM_STAGE void lbw_ple_branch(model_t *m, int l, int T, float *dx, lbw_state *s, bool *okp) {
    layer_t *ly = s->ly;
    int E = s->E;
    int nff = s->nff;
    bool ple = s->ple;
    int P = s->P;
    float *xpost = s->xpost;
    float *ptt = s->ptt;
    float *pga = s->pga;
    float *puu = s->puu;
    float *pdu = s->pdu;
    float *pdg = s->pdg;
    float *pdx = s->pdx;
    float *xa = s->xa;
    float *hact = s->hact;
    float rs = s->rs;
    bool ok = *okp;
    // ---- phase P (R8.9.6): the per-layer embedding branch. The forward
    // runs it on the post-FFN residual, before the layer output scale:
    //   y = x_post + rmsnorm(proj(gelu(gate x_post) * slice), w_post)
    // so the gradient the FFN and attention see is d x_post = dy + J^T dy.
    // gate and proj are frozen base weights (no adapter site); only the
    // activation gradient flows. The slice is the prepass output for this
    // token and layer, a function of the token embedding alone.
    if (ok && ple) {
        size_t per_tok = (size_t)m->n_layer * P;
        // the three products one exact-columns call each over the window
        // (the recompute's batching), the rest per position as before
        bool ex = t_mv_exact;
        t_mv_exact = true;
        // x_post recomputed the way the forward built it
        matvec_b(m->tp, xpost, E, ly->w_down, hact, nff, nff, E, NULL, T);
        lora_site_fw(m, l, LW_DOWN, xpost, hact, nff, E, T);
        for (int t = 0; t < T; t++) {
            float *xp = xpost + (size_t)t * E;
            if (ly->post_ffn_norm_w)
                rmsnorm(xp, xp, ly->post_ffn_norm_w, E, m->post_norm_eps);
            const float *xat = xa + (size_t)t * E;
            for (int i = 0; i < E; i++) xp[i] = xat[i] + rs * xp[i];
        }
        // branch forward
        matvec_b(m->tp, ptt, P, ly->ple_gate, xpost, E, E, P, NULL, T);
        for (int t = 0; t < T; t++) {
            const float *sl = m->bw_ple + (size_t)t * per_tok + (size_t)l * P;
            const float *tt = ptt + (size_t)t * P;
            float *ga = pga + (size_t)t * P;
            for (int i = 0; i < P; i++) ga[i] = gated_act(ACT_GELU, tt[i], sl[i]);
        }
        matvec_b(m->tp, puu, E, ly->ple_proj, pga, P, P, E, NULL, T);
        t_mv_exact = ex;
        // branch backward: post-norm adjoint against the pre-norm output
        for (int t = 0; t < T; t++)
            rmsnorm_bw(puu + (size_t)t * E, ly->ple_post_norm, dx + (size_t)t * E,
                       pdu + (size_t)t * E, E, m->rms_eps);
        ok = matvec_t(m, ly->ple_proj, pdu, pdg, P, E, T);
        for (int t = 0; ok && t < T; t++) {
            const float *sl = m->bw_ple + (size_t)t * per_tok + (size_t)l * P;
            const float *tt = ptt + (size_t)t * P;
            float *dg = pdg + (size_t)t * P;
            for (int i = 0; i < P; i++) dg[i] *= sl[i] * act_d(ACT_GELU, tt[i]);
        }
        ok = ok && matvec_t(m, ly->ple_gate, pdg, pdx, E, P, T);
        for (size_t i = 0; ok && i < (size_t)T * E; i++) dx[i] += pdx[i];
    }
    *okp = ok;
}

// Phase B1, first half: the FFN backward site by site across the window, then
// the attention output projection and its gate.
NUM_STAGE void lbw_ffn_and_output(model_t *m, int l, int T, float *dx, lbw_state *s, bool *okp) {
    bool lprof = s->lprof;
    double lt = s->lt;
    layer_t *ly = s->ly;
    int E = s->E;
    int q_dim = s->q_dim;
    int nff = s->nff;
    bool moe = s->moe;
    int ne_x = s->ne_x;
    int used = s->used;
    int nfe = s->nfe;
    float *xa = s->xa;
    float *xn2 = s->xn2;
    float *ao = s->ao;
    float *g = s->g;
    float *u = s->u;
    float *dxn1 = s->dxn1;
    float *dxa = s->dxa;
    float *hact = s->hact;
    float *dhact = s->dhact;
    float *dgu = s->dgu;
    float *dxn2 = s->dxn2;
    float *dao = s->dao;
    bool gate = s->gate;
    float rs = s->rs;
    float *gpre = s->gpre;
    float *aopre = s->aopre;
    float *dg = s->dg;
    float *dxg = s->dxg;
    float *opre = s->opre;
    float *fpre = s->fpre;
    int *msel = s->msel;
    float *mselw = s->mselw;
    float *mprob = s->mprob;
    float *mg = s->mg;
    float *mu = s->mu;
    float *mh = s->mh;
    float *mdh = s->mdh;
    float *mdg = s->mdg;
    float *mdu = s->mdu;
    float *md = s->md;
    float *mdr = s->mdr;
    float *dbr = s->dbr;
    float *dyb = s->dyb;
    bool ok = *okp;
    // ---- phase B1: FFN backward site-major across the window, then the
    // attention-internal backward per position. Positions are independent
    // through every step here except the dK/dV accumulation, which keeps
    // its original ascending-t order — and within each site the batched
    // call preserves every element's per-position accumulation chain, so
    // the reorganization is a scheduling change, not a numeric one.
    // the FFN branch's output gradient: the residual scale, then the
    // sandwich norm's adjoint against the recomputed pre-norm output
    if (ok && ly->post_ffn_norm_w) {
        // the pre-norm FFN output for the window, one exact-columns product
        bool ex = t_mv_exact;
        t_mv_exact = true;
        matvec_b(m->tp, fpre, E, ly->w_down, hact, nff, nff, E, NULL, T);
        t_mv_exact = ex;
        lora_site_fw(m, l, LW_DOWN, fpre, hact, nff, E, T);
    }
    for (int t = 0; ok && t < T; t++) {
        const float *dxt = dx + (size_t)t * E;
        float *dbt = dbr + (size_t)t * E;
        if (ly->post_ffn_norm_w) {
            float *ft = fpre + (size_t)t * E;
            for (int i = 0; i < E; i++) dyb[i] = rs * dxt[i];
            memset(dbt, 0, sizeof(float) * (size_t)E);
            rmsnorm_bw(ft, ly->post_ffn_norm_w, dyb, dbt, E, m->post_norm_eps);
        } else {
            for (int i = 0; i < E; i++) dbt[i] = rs * dxt[i];
        }
    }
    if (moe) {
        // y = sum_k w_k * expert_k(x2), w = c * q(router logits). Through the
        // experts: dx2 += w_k * J_k^T dy. Through the router: with
        // s_k = dy . expert_k(x2), dL/dw_k = s_k, and the logit adjoint is
        // c*q_j*(s_j - sum_k q_k s_k) on the selected experts when q is a
        // softmax over them (renormalized top-k, or SOFTMAX_WEIGHT), and
        // c*p_j*(s_j[j selected] - sum_k p_k s_k) on every expert when q is
        // the plain softmax over all of them; dx2 += W_router^T dr.
        float c = m->expert_w_scale != 0.0f ? m->expert_w_scale : 1.0f;
        bool over_selected = m->expert_gating == EXPERT_GATE_SOFTMAX_WEIGHT ||
                             m->expert_norm_w;
        for (int t = 0; ok && t < T; t++) {
            const float *dyt = dbr + (size_t)t * E;
            float *dx2 = dxn2 + (size_t)t * E;
            const int *sl = msel + (size_t)t * used;
            const float *sw = mselw + (size_t)t * used;
            float sk[MOE_USED_MAX];
            for (int k = 0; ok && k < used; k++) {
                gguf_tensor gv = moe_expert_weight(ly, 0, sl[k], E, nfe);
                gguf_tensor uv = moe_expert_weight(ly, 1, sl[k], E, nfe);
                gguf_tensor dvw = moe_expert_weight(ly, 2, sl[k], E, nfe);
                const float *gk = mg + ((size_t)t * used + k) * nfe;
                const float *uk = mu + ((size_t)t * used + k) * nfe;
                for (int j = 0; j < nfe; j++) mh[j] = gated_act(m->ffn_act, gk[j], uk[j]);
                matvec_b(m->tp, md, E, &dvw, mh, nfe, nfe, E, NULL, 1);
                float acc = 0.0f;
                for (int i = 0; i < E; i++) acc = fmaf(dyt[i], md[i], acc);
                sk[k] = acc;
                memset(mdh, 0, sizeof(float) * (size_t)nfe);
                ok = matvec_t(m, &dvw, dyt, mdh, nfe, E, 1);
                for (int j = 0; ok && j < nfe; j++) {
                    float dh = sw[k] * mdh[j];
                    mdg[j] = dh * uk[j] * act_d(m->ffn_act, gk[j]);
                    mdu[j] = dh * act_f(m->ffn_act, gk[j]);
                }
                ok = ok && matvec_t(m, &gv, mdg, dx2, E, nfe, 1) &&
                     matvec_t(m, &uv, mdu, dx2, E, nfe, 1);
            }
            memset(mdr, 0, sizeof(float) * (size_t)ne_x);
            if (over_selected) {
                float sbar = 0.0f;
                for (int k = 0; k < used; k++) sbar += (sw[k] / c) * sk[k];
                for (int k = 0; k < used; k++)
                    mdr[sl[k]] = c * (sw[k] / c) * (sk[k] - sbar);
            } else {
                const float *pr = mprob + (size_t)t * ne_x;
                float sbar = 0.0f;
                for (int k = 0; k < used; k++) sbar += pr[sl[k]] * sk[k];
                for (int e = 0; e < ne_x; e++) mdr[e] = -c * pr[e] * sbar;
                for (int k = 0; k < used; k++) mdr[sl[k]] += c * pr[sl[k]] * sk[k];
            }
            ok = ok && matvec_t(m, ly->ffn_gate_inp, mdr, dx2, E, ne_x, 1);
        }
    } else if (m->train_dev_ffn && ly->w_gate) {
        // R8.24.1 B: the three sites on the device in the order below (down,
        // the activation's adjoint, gate, up); dxn2 comes back
        ok = ok && gpu_train_ffn_bw(m, l, ly->w_gate, ly->w_up, ly->w_down, dbr, dxn2,
                                    E, nff, T);
        if (!ok)
            fprintf(stderr, "error: --train-gpu: layer %d's FFN backward failed on the "
                    "device\n", l);
    } else {
    ok = ok && lora_site_bw0(m, l, LW_DOWN, ly->w_down, hact, dbr, dhact,
                            nff, E, T);
    if (!ly->w_gate) {
        // R8.27: a gate-less FFN, hact = xielu(u): d u = dhact * xielu'(u)
        // at this layer's effective parameters, then the up site alone
        float an = m->xielu_an[l], ap = m->xielu_ap[l];
        float bb = m->xielu_b[l], ep = m->xielu_eps[l];
        int64_t *pc = m->train_xielu_pieces;
        for (int t = 0; ok && t < T; t++) {
            const float *ut = u + (size_t)t * nff;
            const float *dht = dhact + (size_t)t * nff;
            float *dgt = dgu + (size_t)t * nff;
            for (int i = 0; i < nff; i++) {
                xielu_piece_count(pc, ut[i], ep);
                dgt[i] = dht[i] * xielu_d(ut[i], an, ap, bb, ep);
            }
        }
        ok = ok && lora_site_bw(m, l, LW_UP, ly->w_up, xn2, dgu, dxn2,
                                E, nff, T);
    } else {
    if (ok && m->train_dev)
        lffn_pool(m, LFFN_DG, T, nff, g, u, dhact, dgu);
    else
    for (int t = 0; ok && t < T; t++) {
        const float *gt = g + (size_t)t * nff, *ut = u + (size_t)t * nff;
        const float *dht = dhact + (size_t)t * nff;
        float *dgt = dgu + (size_t)t * nff;
        for (int i = 0; i < nff; i++) dgt[i] = dht[i] * ut[i] * act_d(m->ffn_act, gt[i]);
    }
    ok = ok && lora_site_bw0(m, l, LW_GATE, ly->w_gate, xn2, dgu, dxn2,
                            E, nff, T);
    if (ok && m->train_dev)
        lffn_pool(m, LFFN_DU, T, nff, g, NULL, dhact, dgu);
    else
    for (int t = 0; ok && t < T; t++) {
        const float *gt = g + (size_t)t * nff;
        const float *dht = dhact + (size_t)t * nff;
        float *dgt = dgu + (size_t)t * nff;
        for (int i = 0; i < nff; i++) dgt[i] = dht[i] * act_f(m->ffn_act, gt[i]);
    }
    ok = ok && lora_site_bw(m, l, LW_UP, ly->w_up, xn2, dgu, dxn2,
                            E, nff, T);
    }
    }
    for (int t = 0; ok && t < T; t++) {
        float *dxat = dxa + (size_t)t * E;
        memcpy(dxat, dx + (size_t)t * E,
               sizeof(float) * (size_t)E);            // residual around FFN
        if (m->post_norm_only) {   // olmo2: no FFN pre-norm, so its input's gradient adds straight through
            const float *dn = dxn2 + (size_t)t * E;
            for (int i = 0; i < E; i++) dxat[i] += dn[i];
        } else
            rmsnorm_bw(xa + (size_t)t * E, ly->ffn_norm_w, dxn2 + (size_t)t * E,
                       dxat, E, m->rms_eps);
    }
    // attention output projection, whole window at once, fed by the branch
    // gradient (residual scale, then the sandwich norm's adjoint); a
    // DeltaNet layer's mixer output is lbw_deltanet_bw's
    if (ly->recurrent) {
        if (lprof) lbw_tick(m, LBW_SITES, &lt, &s->dt);
        *okp = ok;
        s->lt = lt;
        return;
    }
    for (int t = 0; ok && t < T; t++) {
        const float *dxat = dxa + (size_t)t * E;
        float *dbt = dbr + (size_t)t * E;
        if (ly->post_attn_norm_w) {
            for (int i = 0; i < E; i++) dyb[i] = rs * dxat[i];
            memset(dbt, 0, sizeof(float) * (size_t)E);
            rmsnorm_bw(opre + (size_t)t * E, ly->post_attn_norm_w, dyb, dbt, E,
                       m->post_norm_eps);
        } else {
            for (int i = 0; i < E; i++) dbt[i] = rs * dxat[i];
        }
    }
    ok = ok && lora_site_bw0(m, l, LW_O, ly->wo, ao, dbr, dao, q_dim, E, T);
    if (ok && gate) {
        // out = pre * sigmoid(g): d pre = dao * s; d g = dao * pre * s(1-s);
        // the gate projection is frozen, so its adjoint lands on the normed
        // input through one transposed matvec of the base weight
        for (int t = 0; t < T; t++)
            for (int i = 0; i < q_dim; i++) {
                size_t k = (size_t)t * q_dim + i;
                float sg = sigmoid_f(gpre[k]);
                dg[k] = dao[k] * aopre[k] * sg * (1.0f - sg);
                dao[k] *= sg;
            }
        // qwen35's gate rows are part of the fused Q projection: dg waits
        // for phase B2, where it joins dq
        if (!s->q35) {
            ok = matvec_t(m, ly->wq_gate, dg, dxg, E, q_dim, T);
            for (size_t i = 0; ok && i < (size_t)T * E; i++) dxn1[i] += dxg[i];
        }
    }
    if (lprof) lbw_tick(m, LBW_SITES, &lt, &s->dt);
    *okp = ok;
    s->lt = lt;
}

// Phase B1, second half: the score and softmax backward over KV-head groups,
// and the shared-KV deposits.
NUM_STAGE void lbw_attention(model_t *m, int l, int T, float *dx, lbw_state *s, bool *okp) {
    bool lprof = s->lprof;
    double lt = s->lt;
    int hd = s->hd;
    int n_head = s->n_head;
    int q_dim = s->q_dim;
    int kv_dim = s->kv_dim;
    int kv_mul = s->kv_mul;
    float scale = s->scale;
    const uint8_t *kc_l = s->kc_l;
    const uint8_t *vc_l = s->vc_l;
    size_t k_row_b = s->k_row_b;
    size_t v_row_b = s->v_row_b;
    int owner_l = s->owner_l;
    bool owns = s->owns;
    float *q = s->q;
    float *dq = s->dq;
    float *dk = s->dk;
    float *dv = s->dv;
    float *dao = s->dao;
    int swa = s->swa;
    bool ok = *okp;
    // score/softmax backward, threaded over KV-HEAD GROUPS (slice 3): each
    // dq element belongs to one (t,h) and each dk/dv element to one
    // (s,kvh), so a worker that owns whole kvh groups touches a disjoint
    // slice of every gradient buffer — and its (t asc, h asc, s asc) loop
    // is exactly the serial sweep's order restricted to that slice, so the
    // bytes cannot depend on the thread count. Reads K/V from the cache
    // (the f16-rounded values the forward attended over).
    // R8.20: under --train-gpu on the device (within rounding of this one;
    // the CPU runs it when the device call fails, noted once)
    tab_args ta = { T, n_head, kv_mul, hd, q_dim, kv_dim, swa,
                    (unsigned long long)k_row_b, (unsigned long long)v_row_b, scale };
    if (ok && !(t_mv_dev == m &&
                gpu_train_attn_bw(m, &ta, kc_l, vc_l, q, dao, dq, dk, dv))) {
        attn_bw_job aj = { kc_l, vc_l, q, dao, dq, dk, dv, T, n_head,
                           kv_mul, hd, q_dim, kv_dim, k_row_b, v_row_b, scale, swa,
                           model_kv_kind_k(m) == 3 };
        ok = attn_bw_run(m->tp, &aj);
    }
    // Shared KV (R8.9.6): a sharing layer attended over its owner's cached
    // rows, so its dK/dV belong to the owner's projections. Layers run in
    // reverse, so every sharer has deposited before its owner runs; the
    // owner adds the deposits to its own dK/dV before the cache-side
    // adjoints (rope, K norm, V norm) and its projection sites.
    if (ok && m->bw_dk_share) {
        size_t stride = (size_t)T * m->bw_share_kvmax;
        if (!owns) {
            float *sk = m->bw_dk_share + (size_t)owner_l * stride;
            float *sv = m->bw_dv_share + (size_t)owner_l * stride;
            for (size_t i = 0; i < (size_t)T * kv_dim; i++) { sk[i] += dk[i]; sv[i] += dv[i]; }
        } else {
            const float *sk = m->bw_dk_share + (size_t)l * stride;
            const float *sv = m->bw_dv_share + (size_t)l * stride;
            for (size_t i = 0; i < (size_t)T * kv_dim; i++) { dk[i] += sk[i]; dv[i] += sv[i]; }
        }
    }

    if (lprof) lbw_tick(m, LBW_ATTN, &lt, &s->dt);
    *okp = ok;
    s->lt = lt;
}

// Phase B2: the projection backwards once dK and dV are complete.
NUM_STAGE void lbw_projections(model_t *m, int l, int T, float *dx, lbw_state *s, bool *okp) {
    layer_t *ly = s->ly;
    int E = s->E;
    int n_head = s->n_head;
    int q_dim = s->q_dim;
    int kv_dim = s->kv_dim;
    int n_kv = s->n_kv;
    int hd_l = s->hd_l;
    bool owns = s->owns;
    bool vnorm = s->vnorm;
    bool vfromk = s->vfromk;
    float *qpre = s->qpre;
    float *kpre = s->kpre;
    float *vpre = s->vpre;
    float *dvn = s->dvn;
    float *xn1 = s->xn1;
    float *dxn1 = s->dxn1;
    float *dq = s->dq;
    float *dk = s->dk;
    float *dv = s->dv;
    bool ok = *okp;
    // ---- phase B2: projection backwards now that dK/dV are complete
    for (int t = 0; ok && t < T; t++) {
        if (model_layer_ropes(m, l)) {
            rope_unapply(m, dq + (size_t)t * q_dim, n_head, t, l);
            if (owns) rope_unapply(m, dk + (size_t)t * kv_dim, n_kv, t, l);
        }
        if (model_temp_applies(m, l)) {
            // the temperature is a scalar on Q, its own adjoint, and commutes
            // with the rotation; K carries none (stored as projected on a NoPE
            // layer, roped on mistral3's)
            float ts = model_attn_temp(m, t);
            if (ts != 1.0f) {
                float *dqt = dq + (size_t)t * q_dim;
                for (int i = 0; i < q_dim; i++) dqt[i] *= ts;
            }
        }
        // per-head QK-norm adjoints (qwen3-style): the cached/roped values
        // are POST-norm, so the projection backward needs the pre-norm
        // gradient computed against the recomputed pre-norm activations
        // olmo2 (R4.50.3): one group over the whole q (k) projection with the full-width weight, as the forward
        // normed it. test_qk_bw_per_head is the FD gate's live control (TEST-ONLY, set by tests/test_lora_grad.c
        // alone): it takes this adjoint per head against a forward that stays full width, a wrong gradient the gate
        // must catch.
        const bool qk_full = m->qk_norm_full && !m->test_qk_bw_per_head;
        if (ly->qnorm_w) {
            float *dqt = dq + (size_t)t * q_dim;
            const float *qp = qpre + (size_t)t * q_dim;
            const int ng = qk_full ? 1 : n_head, gw = qk_full ? q_dim : hd_l;
            for (int h = 0; h < ng; h++) {
                float *tmp = s->tmpH;
                memset(tmp, 0, sizeof(float) * (size_t)gw);
                rmsnorm_bw(qp + (size_t)h * gw, ly->qnorm_w + (m->qk_norm_full && !qk_full ? (size_t)h * gw : 0),
                           dqt + (size_t)h * gw, tmp, gw, m->rms_eps);
                memcpy(dqt + (size_t)h * gw, tmp,
                       sizeof(float) * (size_t)gw);
            }
        }
        if (owns && ly->knorm_w) {
            float *dkt = dk + (size_t)t * kv_dim;
            const float *kp = kpre + (size_t)t * kv_dim;
            const int ng = qk_full ? 1 : n_kv, gw = qk_full ? kv_dim : hd_l;
            for (int h = 0; h < ng; h++) {
                float *tmp = s->tmpH;
                memset(tmp, 0, sizeof(float) * (size_t)gw);
                rmsnorm_bw(kp + (size_t)h * gw, ly->knorm_w + (m->qk_norm_full && !qk_full ? (size_t)h * gw : 0),
                           dkt + (size_t)h * gw, tmp, gw, m->rms_eps);
                memcpy(dkt + (size_t)h * gw, tmp,
                       sizeof(float) * (size_t)gw);
            }
        }
        if (vnorm) {
            // the cached V is the weightless per-head norm of vpre: the
            // adjoint lands on the V projection, or on the raw K projection
            // when V is that projection (added to dK after the K-norm
            // adjoint, before the K site)
            float *dvt = dvn + (size_t)t * kv_dim;
            const float *vp = vpre + (size_t)t * kv_dim;
            for (int h = 0; h < n_kv; h++)
                rmsnorm_bw(vp + (size_t)h * hd_l, NULL, dv + (size_t)t * kv_dim + (size_t)h * hd_l,
                           dvt + (size_t)h * hd_l, hd_l, m->rms_eps);
            if (vfromk) {
                float *dkt = dk + (size_t)t * kv_dim;
                for (int i = 0; i < kv_dim; i++) dkt[i] += dvt[i];
            }
        }
    }
    // projection backwards, each site one batched call over the window; a
    // sharing layer has no K/V projections of its own
    if (s->q35) {
        // like every loop of the phase, only on a state whose buffers all
        // exist (the allocation sweep reached this with dg NULL)
        int hd = s->hd;
        for (int t = 0; ok && t < T; t++)
            for (int h = 0; h < n_head; h++) {
                float *row = s->dqg + (size_t)t * 2 * q_dim + (size_t)h * 2 * hd;
                memcpy(row, dq + (size_t)t * q_dim + (size_t)h * hd,
                       sizeof(float) * (size_t)hd);
                memcpy(row + hd, s->dg + (size_t)t * q_dim + (size_t)h * hd,
                       sizeof(float) * (size_t)hd);
            }
        ok = ok && lora_site_bw(m, l, LW_Q, ly->wq, xn1, s->dqg, dxn1, E, 2 * q_dim, T);
    } else
    // dxn1 is still zero here unless a frozen output gate added into it
    ok = ok && (s->gate ? lora_site_bw : lora_site_bw0)(m, l, LW_Q, ly->wq, xn1,
                                                        dq, dxn1, E, q_dim, T);
    if (owns) {
        ok = ok && lora_site_bw(m, l, LW_K, ly->wk, xn1, dk, dxn1, E, kv_dim, T);
        if (ly->wv)
            ok = ok && lora_site_bw(m, l, LW_V, ly->wv, xn1, vnorm ? dvn : dv,
                                    dxn1, E, kv_dim, T);
    }
    *okp = ok;
}

// Phase B3: the attention norm's backward and both residual paths into the layer input's gradient.
NUM_STAGE void lbw_input_grad(model_t *m, int l, int T, float *dx, lbw_state *s, bool *okp) {
    bool lprof = s->lprof;
    double lt = s->lt;
    layer_t *ly = s->ly;
    int E = s->E;
    const float *tape_x = s->tape_x;
    float *dxn1 = s->dxn1;
    float *dxa = s->dxa;
    bool ok = *okp;
    // ---- phase B3: attn-norm backward + both residual paths -> layer input
    for (int t = 0; ok && t < T; t++) {
        float *out = dx + (size_t)t * E;
        memcpy(out, dxa + (size_t)t * E, sizeof(float) * (size_t)E);
        if (m->post_norm_only) {   // olmo2: no attention pre-norm, so its input's gradient adds straight through
            const float *dn = dxn1 + (size_t)t * E;
            for (int i = 0; i < E; i++) out[i] += dn[i];
        } else
            rmsnorm_bw(tape_x + (size_t)t * E, ly->attn_norm_w,
                       dxn1 + (size_t)t * E, out, E, m->rms_eps);
    }

    if (lprof) lbw_tick(m, LBW_B2B3, &lt, &s->dt);
    *okp = ok;
}

// Every buffer lbw_state_init allocated.
static void lbw_state_free(lbw_state *s) {
    // R8.24.1: the pinned planes belong to the training context
    if (s->ffn_pinned) s->g = s->u = s->dhact = s->dgu = NULL;
    float *qpre = s->qpre;
    float *kpre = s->kpre;
    float *vpre = s->vpre;
    float *dvn = s->dvn;
    float *xpost = s->xpost;
    float *ptt = s->ptt;
    float *pga = s->pga;
    float *puu = s->puu;
    float *pdu = s->pdu;
    float *pdg = s->pdg;
    float *pdx = s->pdx;
    float *xn1 = s->xn1;
    float *xa = s->xa;
    float *xn2 = s->xn2;
    float *q = s->q;
    float *ao = s->ao;
    float *g = s->g;
    float *u = s->u;
    float *dxn1 = s->dxn1;
    float *dxa = s->dxa;
    float *dq = s->dq;
    float *dk = s->dk;
    float *dv = s->dv;
    float *hact = s->hact;
    float *dhact = s->dhact;
    float *dgu = s->dgu;
    float *dxn2 = s->dxn2;
    float *dao = s->dao;
    float *tmpE = s->tmpE;
    float *gpre = s->gpre;
    float *aopre = s->aopre;
    float *dg = s->dg;
    float *dxg = s->dxg;
    float *opre = s->opre;
    float *fpre = s->fpre;
    int *msel = s->msel;
    float *mselw = s->mselw;
    float *mprob = s->mprob;
    float *mg = s->mg;
    float *mu = s->mu;
    float *mh = s->mh;
    float *mdh = s->mdh;
    float *mdg = s->mdg;
    float *mdu = s->mdu;
    float *md = s->md;
    float *mdr = s->mdr;
    float *dbr = s->dbr;
    float *dyb = s->dyb;
    free(qpre); free(kpre);
    free(xn1); free(xa); free(xn2); free(q); free(ao); free(g); free(u);
    free(dxn1); free(dxa); free(dq); free(dk); free(dv); free(hact);
    free(dhact); free(dgu); free(dxn2); free(dao); free(tmpE); free(s->tmpH);
    free(gpre); free(aopre); free(dg); free(dxg); free(opre); free(fpre);
    free(s->dqg);
    free(dbr); free(dyb);
    free(vpre); free(dvn); free(xpost); free(ptt); free(pga); free(puu);
    free(pdu); free(pdg); free(pdx);
    free(msel); free(mselw); free(mprob); free(mg); free(mu); free(mh);
    free(mdh); free(mdg); free(mdu); free(md); free(mdr);
}

// ---- R8.16: the backward through a Gated DeltaNet layer (qwen35, clef) ----
//
// The forward (qwen35_linear and q35_heads_worker), per position t:
//   mix = W_qkv x, z = W_z x, b = W_beta x, a = W_alpha x (each + adapter)
//   c   = silu(causal depthwise conv of mix over K taps), the history zero
//         at position 0 (model_forward resets the recurrent state there)
//   q, k: c's q and k channels per key group, L2-normed x / sqrt(eps + |x|^2)
//   per value head h, on key group h % ng and its state S [hv][hv]:
//     beta = sigmoid(b_h), decay = exp(A_h * softplus(a_h + dt_h))
//     S <- decay S; delta = beta (v - S k); S <- S + delta k^T
//     y = S q / sqrt(sk)
//   o = rmsnorm(y_h) * w * silu(z_h); out = W_out o (+ adapter)
// The recompute below replays it from the tape over the window and keeps each
// head's state every C positions (C = ceil(sqrt(T))). The reverse sweep
// rebuilds one segment of states from its checkpoint and walks it backwards
// through time, so the states held at once are C per head, not T.
typedef struct {
    int sk, ng, nh, hv, keydim, convdim, inner, K, C, nseg;
    bool dev_fw;   // the recompute ran on the device: no host checkpoints
    float *mix, *cpre, *craw, *cv, *rq, *rk, *z, *bb, *aa, *beta, *decay;
    float *y, *o, *ckpt;
    float *dout, *dz, *dy, *dqh, *dkh, *dv, *dbeta, *ddecay, *dc, *dmix;
    float *dbb, *daa;
} lbw_dn;

static void lbw_dn_free(lbw_dn *d) {
    float **bufs[] = { &d->mix, &d->cpre, &d->craw, &d->cv, &d->rq, &d->rk, &d->z,
                       &d->bb, &d->aa, &d->beta, &d->decay, &d->y, &d->o, &d->ckpt,
                       &d->dout, &d->dz, &d->dy, &d->dqh, &d->dkh, &d->dv, &d->dbeta,
                       &d->ddecay, &d->dc, &d->dmix, &d->dbb, &d->daa };
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++) {
        free(*bufs[i]);
        *bufs[i] = NULL;
    }
}

static bool lbw_dn_init(const model_t *m, int T, lbw_dn *d) {
    memset(d, 0, sizeof *d);
    d->sk = m->ssm.state; d->ng = m->ssm.groups; d->nh = m->ssm.v_heads;
    d->inner = m->ssm.inner; d->hv = d->inner / d->nh;
    d->keydim = d->sk * d->ng; d->convdim = 2 * d->keydim + d->inner;
    d->K = m->ssm.conv_kernel;
    int C = 1;
    while (C * C < T) C++;
    d->C = C;
    d->nseg = (T + C - 1) / C;
    size_t Tz = (size_t)T;
    d->mix  = malloc(sizeof(float) * Tz * d->convdim);
    d->cpre = malloc(sizeof(float) * Tz * d->convdim);
    d->craw = malloc(sizeof(float) * Tz * 2 * d->keydim);
    d->cv   = malloc(sizeof(float) * Tz * d->convdim);
    d->rq   = malloc(sizeof(float) * Tz * d->ng);
    d->rk   = malloc(sizeof(float) * Tz * d->ng);
    d->z    = malloc(sizeof(float) * Tz * d->inner);
    d->bb   = malloc(sizeof(float) * Tz * d->nh);
    d->aa   = malloc(sizeof(float) * Tz * d->nh);
    d->beta = malloc(sizeof(float) * Tz * d->nh);
    d->decay = malloc(sizeof(float) * Tz * d->nh);
    d->y    = malloc(sizeof(float) * Tz * d->inner);
    d->o    = malloc(sizeof(float) * Tz * d->inner);
    d->ckpt = malloc(sizeof(float) * (size_t)d->nseg * d->nh * d->hv * d->hv);
    d->dout = calloc(Tz * d->inner, sizeof(float));
    d->dz   = calloc(Tz * d->inner, sizeof(float));
    d->dy   = calloc(Tz * d->inner, sizeof(float));
    d->dqh  = calloc((size_t)d->nh * Tz * d->sk, sizeof(float));
    d->dkh  = calloc((size_t)d->nh * Tz * d->sk, sizeof(float));
    d->dv   = calloc(Tz * d->inner, sizeof(float));
    d->dbeta = calloc(Tz * d->nh, sizeof(float));
    d->ddecay = calloc(Tz * d->nh, sizeof(float));
    d->dc   = calloc(Tz * d->convdim, sizeof(float));
    d->dmix = calloc(Tz * d->convdim, sizeof(float));
    d->dbb  = calloc(Tz * d->nh, sizeof(float));
    d->daa  = calloc(Tz * d->nh, sizeof(float));
    bool ok = d->mix && d->cpre && d->craw && d->cv && d->rq && d->rk && d->z &&
              d->bb && d->aa && d->beta && d->decay && d->y && d->o && d->ckpt &&
              d->dout && d->dz && d->dy && d->dqh && d->dkh && d->dv && d->dbeta &&
              d->ddecay && d->dc && d->dmix && d->dbb && d->daa;
    if (!ok) lbw_dn_free(d);
    return ok;
}

// One step of a head's recurrence on its state S [hv][hv] (row j a value
// dim, column i a key dim), in q35_heads_worker's order: the decay, then per
// row the prediction, the delta correction, the update and the readout.
// y (or NULL) gets S q / sqrt(sk). The state is square, a key row as wide as
// a value row: the loader admits a qwen35 file only when inner / v_heads (a
// head's value width) equals the state size (a key group's width), so hv ==
// sk wherever this runs.
static inline void dn_step(float *S, int hv, int sk, float decay, float beta,
                           const float *q, const float *k, const float *v,
                           float *y) {
    for (int j = 0; j < hv; j++)
        for (int i = 0; i < hv; i++) S[j * hv + i] *= decay;
    for (int j = 0; j < hv; j++) {
        float pred = 0;
        for (int i = 0; i < hv; i++) pred += S[j * hv + i] * k[i];
        float delta = (v[j] - pred) * beta;
        for (int i = 0; i < hv; i++) S[j * hv + i] += delta * k[i];
        if (y) {
            float acc = 0;
            for (int i = 0; i < hv; i++) acc += S[j * hv + i] * q[i];
            y[j] = acc / sqrtf((float)sk);
        }
    }
}

typedef struct {
    const model_t *m; const layer_t *ly; lbw_dn *d; int T; bool ok;
} dn_job;

// Recompute, one head per item: its recurrence over the window (filing a
// checkpoint at every segment start), then its gated output norm.
static void dn_fw_worker(void *vp, int h0, int h1) {
    dn_job *J = vp;
    lbw_dn *d = J->d;
    const int hv = d->hv, sk = d->sk, T = J->T;
    float *S = malloc(sizeof(float) * (size_t)hv * hv);
    if (!S) { J->ok = false; return; }
    for (int h = h0; h < h1; h++) {
        memset(S, 0, sizeof(float) * (size_t)hv * hv);
        int g = h % d->ng;
        for (int t = 0; t < T; t++) {
            if (t % d->C == 0)
                memcpy(d->ckpt + ((size_t)(t / d->C) * d->nh + h) * hv * hv, S,
                       sizeof(float) * (size_t)hv * hv);
            const float *c = d->cv + (size_t)t * d->convdim;
            dn_step(S, hv, sk, d->decay[(size_t)t * d->nh + h],
                    d->beta[(size_t)t * d->nh + h], c + g * sk,
                    c + d->keydim + g * sk, c + 2 * d->keydim + h * hv,
                    d->y + (size_t)t * d->inner + h * hv);
            float *o = d->o + (size_t)t * d->inner + h * hv;
            rmsnorm(o, d->y + (size_t)t * d->inner + h * hv, J->ly->ssm_norm_w, hv,
                    J->m->rms_eps);
            const float *z = d->z + (size_t)t * d->inner + h * hv;
            for (int j = 0; j < hv; j++) o[j] *= silu_f(z[j]);
        }
    }
    free(S);
}

// The reverse sweep, one head per item. Per segment (last first): the states
// rebuilt from its checkpoint, then t from the segment's end down, with dS
// the gradient on the state after step t carried across segments:
//   y:      dS += (dy/sqrt(sk)) q^T,  dq += S_t^T (dy/sqrt(sk))
//   update: d delta = dS k,  dk += dS^T delta
//   delta:  dv = beta d delta, dbeta = d delta . (v - pred),
//           dSd = dS - beta (d delta) k^T, dk -= Sd^T beta d delta
//   decay:  ddecay = <dSd, S_{t-1}>,  dS <- decay dSd
// Each head writes only its own rows of dq/dk (per head), dv, dbeta and
// ddecay, so the result does not depend on the thread count.
static void dn_bw_worker(void *vp, int h0, int h1) {
    dn_job *J = vp;
    lbw_dn *d = J->d;
    const int hv = d->hv, sk = d->sk, T = J->T, C = d->C;
    size_t hh = (size_t)hv * hv;
    float *Sb = malloc(sizeof(float) * hh * (size_t)(C + 1));
    float *dS = malloc(sizeof(float) * hh);
    if (!Sb || !dS) { free(Sb); free(dS); J->ok = false; return; }
    const float rs = 1.0f / sqrtf((float)sk);
    for (int h = h0; h < h1; h++) {
        memset(dS, 0, sizeof(float) * hh);
        int g = h % d->ng;
        for (int seg = d->nseg - 1; seg >= 0; seg--) {
            int t0 = seg * C, t1 = t0 + C < T ? t0 + C : T;
            memcpy(Sb, d->ckpt + ((size_t)seg * d->nh + h) * hh, sizeof(float) * hh);
            for (int t = t0; t < t1; t++) {
                const float *c = d->cv + (size_t)t * d->convdim;
                float *Sn = Sb + (size_t)(t - t0 + 1) * hh;
                memcpy(Sn, Sn - hh, sizeof(float) * hh);
                dn_step(Sn, hv, sk, d->decay[(size_t)t * d->nh + h],
                        d->beta[(size_t)t * d->nh + h], c + g * sk,
                        c + d->keydim + g * sk, c + 2 * d->keydim + h * hv, NULL);
            }
            for (int t = t1 - 1; t >= t0; t--) {
                const float *c = d->cv + (size_t)t * d->convdim;
                const float *q = c + g * sk, *k = c + d->keydim + g * sk;
                const float *v = c + 2 * d->keydim + h * hv;
                const float *Sp = Sb + (size_t)(t - t0) * hh;      // S_{t-1}
                const float *St = Sp + hh;                          // S_t
                float dec = d->decay[(size_t)t * d->nh + h];
                float bet = d->beta[(size_t)t * d->nh + h];
                const float *dyt = d->dy + (size_t)t * d->inner + h * hv;
                float *dq = d->dqh + ((size_t)h * T + t) * sk;
                float *dk = d->dkh + ((size_t)h * T + t) * sk;
                float *dvt = d->dv + (size_t)t * d->inner + h * hv;
                double dbeta = 0.0, ddec = 0.0;
                for (int j = 0; j < hv; j++) {
                    float gj = dyt[j] * rs;
                    float *dSj = dS + (size_t)j * hv;
                    const float *Stj = St + (size_t)j * hv;
                    for (int i = 0; i < hv; i++) {
                        dSj[i] += gj * q[i];
                        dq[i] += gj * Stj[i];
                    }
                }
                for (int j = 0; j < hv; j++) {
                    float *dSj = dS + (size_t)j * hv;
                    const float *Spj = Sp + (size_t)j * hv;
                    float pred = 0;
                    for (int i = 0; i < hv; i++) pred += (Spj[i] * dec) * k[i];
                    float delta = (v[j] - pred) * bet;
                    float dd = 0;
                    for (int i = 0; i < hv; i++) dd += dSj[i] * k[i];
                    for (int i = 0; i < hv; i++) dk[i] += dSj[i] * delta;
                    dvt[j] = bet * dd;
                    dbeta += (double)dd * (double)(v[j] - pred);
                    float dpred = -bet * dd;
                    for (int i = 0; i < hv; i++) {
                        float sd = Spj[i] * dec;
                        float dsd = dSj[i] + dpred * k[i];
                        dk[i] += sd * dpred;
                        ddec += (double)dsd * (double)Spj[i];
                        dSj[i] = dec * dsd;
                    }
                }
                d->dbeta[(size_t)t * d->nh + h] = (float)dbeta;
                d->ddecay[(size_t)t * d->nh + h] = (float)ddec;
            }
        }
    }
    free(Sb);
    free(dS);
}

// Phase R for a DeltaNet layer: the mixer recomputed from the tape over the
// window, its output into the residual, then the FFN's internals as the dense
// recompute has them.
NUM_STAGE void lbw_recompute_deltanet(model_t *m, int l, int T, lbw_state *s,
                                   lbw_dn *d, bool *okp) {
    layer_t *ly = s->ly;
    const int E = s->E, nff = s->nff, cd = d->convdim, nh = d->nh, sk = d->sk;
    const int histn = d->K - 1;
    bool ok = *okp;
    // the four input projections, then the output and the FFN's, each ONE
    // exact-columns product over the window (as the dense recompute); the
    // adapter deltas per position, row t's before the conv reads it
    for (int t = 0; ok && t < T; t++)
        xnorm(m, s->xn1 + (size_t)t * E, s->tape_x + (size_t)t * E,
              ly->attn_norm_w, ly->attn_norm_b, E, m->rms_eps);
    bool ex = t_mv_exact;
    t_mv_exact = true;
    if (ok) {
        matvec_b(m->tp, d->mix, cd, ly->wqkv, s->xn1, E, E, cd, NULL, T);
        matvec_b(m->tp, d->z, d->inner, ly->wq_gate, s->xn1, E, E, d->inner, NULL, T);
        matvec_b(m->tp, d->bb, nh, ly->ssm_beta, s->xn1, E, E, nh, NULL, T);
        matvec_b(m->tp, d->aa, nh, ly->ssm_alpha, s->xn1, E, E, nh, NULL, T);
    }
    t_mv_exact = ex;
    if (ok) {
        lora_site_fw(m, l, LW_QKV, d->mix, s->xn1, E, cd, T);
        lora_site_fw(m, l, LW_ZGATE, d->z, s->xn1, E, d->inner, T);
        lora_site_fw(m, l, LW_BETA, d->bb, s->xn1, E, nh, T);
        lora_site_fw(m, l, LW_ALPHA, d->aa, s->xn1, E, nh, T);
    }
    for (int t = 0; ok && t < T; t++) {
        float *mx = d->mix + (size_t)t * cd;
        float *bt = d->bb + (size_t)t * nh, *at = d->aa + (size_t)t * nh;
        // the causal conv over the window (the current tap first, then the
        // history oldest to newest, as the forward sums it), and silu
        float *cp = d->cpre + (size_t)t * cd, *cv = d->cv + (size_t)t * cd;
        for (int c = 0; c < cd; c++) {
            const float *cw = ly->ssm_conv_w + (size_t)c * d->K;
            float sum = cw[histn] * mx[c];
            for (int k = 0; k < histn; k++) {
                int src = t - histn + k;
                if (src >= 0) sum += cw[k] * d->mix[(size_t)src * cd + c];
            }
            cp[c] = sum;
            cv[c] = silu_f(sum);
        }
        // Q and K L2-normed per key group; the pre-norm values and the
        // inverse norms kept for the adjoint
        memcpy(d->craw + (size_t)t * 2 * d->keydim, cv,
               sizeof(float) * (size_t)2 * d->keydim);
        for (int g = 0; g < d->ng; g++) {
            float *q = cv + g * sk, *k = cv + d->keydim + g * sk;
            float qs = DN_L2_EPS, ks = DN_L2_EPS;
            for (int j = 0; j < sk; j++) { qs += q[j] * q[j]; ks += k[j] * k[j]; }
            qs = 1.0f / sqrtf(qs); ks = 1.0f / sqrtf(ks);
            d->rq[(size_t)t * d->ng + g] = qs;
            d->rk[(size_t)t * d->ng + g] = ks;
            for (int j = 0; j < sk; j++) { q[j] *= qs; k[j] *= ks; }
        }
        for (int h = 0; h < nh; h++) {
            float beta = sigmoid_f(bt[h]);
            float a = at[h] + ly->ssm_dt[h];
            float softplus = a > 20.0f ? a : log1pf(expf(a));
            d->beta[(size_t)t * nh + h] = beta;
            d->decay[(size_t)t * nh + h] = expf(ly->ssm_a[h] * softplus);
        }
    }
    // R8.21: under --train-gpu the recurrence runs on the device with the
    // forward's beta and decay (dn_gates, the same function its rounds
    // took) and gated norm (dn_gate_out), so it replays the forward's
    // values; its checkpoints stay there for the reverse sweep
    tdn_args da = { T, d->C, nh, d->ng, sk, d->hv, cd, d->keydim, d->inner };
    double p0 = s->lprof ? plat_now() : 0;
    d->dev_fw = ok && t_mv_dev == m && gpu_train_dn_ok(m, &da);
    if (d->dev_fw) {
        for (int t = 0; t < T; t++)
            dn_gates(ly, d->bb + (size_t)t * nh, d->aa + (size_t)t * nh, nh,
                     d->beta + (size_t)t * nh, d->decay + (size_t)t * nh);
        d->dev_fw = gpu_train_dn_fw(m, &da, d->cv, d->beta, d->decay, NULL, d->y);
        if (d->dev_fw) {
            dn_gate_job gj = { m, ly, d->y, d->z, d->o, T, d->hv, d->inner,
                               d->inner, d->inner };
            tpool_run(m->tp, dn_gate_worker, &gj, nh);
        }
    }
    if (ok && !d->dev_fw) {
        dn_job J = { m, ly, d, T, true };
        tpool_run(m->tp, dn_fw_worker, &J, nh);
        ok = J.ok;
    }
    if (s->lprof) lbw_sub[0] += plat_now() - p0;
    float *ob = ok ? malloc(sizeof(float) * (size_t)T * E) : NULL;
    if (!ob) ok = false;
    t_mv_exact = true;
    if (ok)
        matvec_b(m->tp, ob, E, ly->ssm_out, d->o, d->inner, d->inner, E, NULL, T);
    t_mv_exact = ex;
    if (ok) lora_site_fw(m, l, LW_SSMO, ob, d->o, d->inner, E, T);
    for (int t = 0; ok && t < T; t++) {
        const float *xt = s->tape_x + (size_t)t * E;
        float *otE = ob + (size_t)t * E;
        if (ly->post_attn_norm_w) {
            memcpy(s->opre + (size_t)t * E, otE, sizeof(float) * (size_t)E);
            rmsnorm(otE, otE, ly->post_attn_norm_w, E, m->post_norm_eps);
        }
        float *xat = s->xa + (size_t)t * E;
        for (int i = 0; i < E; i++) xat[i] = xt[i] + s->rs * otE[i];
        xnorm(m, s->xn2 + (size_t)t * E, xat, ly->ffn_norm_w, ly->ffn_norm_b, E,
              m->rms_eps);
    }
    free(ob);
    if (ok && !ly->w_gate && m->ffn_act != ACT_XIELU) ok = false;
    t_mv_exact = true;
    if (ok) {
        if (ly->w_gate) matvec_b(m->tp, s->g, nff, ly->w_gate, s->xn2, E, E, nff, NULL, T);
        matvec_b(m->tp, s->u, nff, ly->w_up, s->xn2, E, E, nff, NULL, T);
    }
    t_mv_exact = ex;
    if (ok) {
        if (ly->w_gate) lora_site_fw(m, l, LW_GATE, s->g, s->xn2, E, nff, T);
        lora_site_fw(m, l, LW_UP, s->u, s->xn2, E, nff, T);
    }
    for (int t = 0; ok && t < T; t++) {
        const float *gt = s->g + (size_t)t * nff, *ut = s->u + (size_t)t * nff;
        float *ht = s->hact + (size_t)t * nff;
        if (!ly->w_gate) {
            float an = m->xielu_an[l], ap = m->xielu_ap[l];
            float bb = m->xielu_b[l], ep = m->xielu_eps[l];
            for (int i = 0; i < nff; i++) ht[i] = xielu(ut[i], an, ap, bb, ep);
        } else {
            for (int i = 0; i < nff; i++) ht[i] = gated_act(m->ffn_act, gt[i], ut[i]);
        }
    }
    if (s->lprof) lbw_tick(m, LBW_R, &s->lt, &s->dt);
    *okp = ok;
}

// Phases B1-B2 for a DeltaNet layer, from dxa (the FFN phase's gradient on
// the post-mixer residual) into dxn1: the output projection, the gated norm,
// the recurrence through time, the q/k norms, silu and the conv, and the
// four input projections.
NUM_STAGE void lbw_deltanet_bw(model_t *m, int l, int T, lbw_state *s, lbw_dn *d,
                            bool *okp) {
    layer_t *ly = s->ly;
    const int E = s->E, cd = d->convdim, nh = d->nh, hv = d->hv, sk = d->sk;
    const int inner = d->inner, histn = d->K - 1;
    bool ok = *okp;
    for (int t = 0; ok && t < T; t++) {
        const float *dxat = s->dxa + (size_t)t * E;
        float *dbt = s->dbr + (size_t)t * E;
        if (ly->post_attn_norm_w) {
            for (int i = 0; i < E; i++) s->dyb[i] = s->rs * dxat[i];
            memset(dbt, 0, sizeof(float) * (size_t)E);
            rmsnorm_bw(s->opre + (size_t)t * E, ly->post_attn_norm_w, s->dyb, dbt, E,
                       m->post_norm_eps);
        } else {
            for (int i = 0; i < E; i++) dbt[i] = s->rs * dxat[i];
        }
    }
    ok = ok && lora_site_bw(m, l, LW_SSMO, ly->ssm_out, d->o, s->dbr, d->dout,
                            inner, E, T);
    // o = rmsnorm(y) w silu(z): dz = do rn silu'(z), d rn = do silu(z), and
    // the norm's adjoint into dy
    for (int t = 0; ok && t < T; t++)
        for (int h = 0; h < nh; h++) {
            size_t off = (size_t)t * inner + (size_t)h * hv;
            float rn[1024], drn[1024];
            if (hv > 1024) { ok = false; break; }
            rmsnorm(rn, d->y + off, ly->ssm_norm_w, hv, m->rms_eps);
            for (int j = 0; j < hv; j++) {
                float z = d->z[off + j], dov = d->dout[off + j];
                float gz = silu_f(z);
                d->dz[off + j] = dov * rn[j] * silu_d(z);
                drn[j] = dov * gz;
            }
            rmsnorm_bw(d->y + off, ly->ssm_norm_w, drn, d->dy + off, hv, m->rms_eps);
        }
    if (ok) {
        double p0 = s->lprof ? plat_now() : 0;
        tdn_args da = { T, d->C, nh, d->ng, sk, hv, cd, d->keydim, inner };
        bool dev = d->dev_fw &&
                   gpu_train_dn_bw(m, &da, d->cv, d->dy, d->dqh, d->dkh, d->dv,
                                   d->dbeta, d->ddecay);
        if (!dev) {
            dn_job J = { m, ly, d, T, true };
            // a device recompute left no host checkpoints, and a failed
            // device sweep may have written part of dq / dk, which the CPU
            // sweep adds into: file the checkpoints (y and o are no longer
            // read) and start the sums from zero
            if (d->dev_fw) {
                size_t nq = (size_t)nh * T * sk;
                memset(d->dqh, 0, sizeof(float) * nq);
                memset(d->dkh, 0, sizeof(float) * nq);
                tpool_run(m->tp, dn_fw_worker, &J, nh);
            }
            if (J.ok) tpool_run(m->tp, dn_bw_worker, &J, nh);
            ok = J.ok;
        }
        if (s->lprof) lbw_sub[1] += plat_now() - p0;
    }
    for (int t = 0; ok && t < T; t++) {
        float *dc = d->dc + (size_t)t * cd;
        // the heads' q/k gradients summed into their key group, heads in
        // order; v's straight into its channels
        for (int h = 0; h < nh; h++) {
            int g = h % d->ng;
            const float *dq = d->dqh + ((size_t)h * T + t) * sk;
            const float *dk = d->dkh + ((size_t)h * T + t) * sk;
            for (int i = 0; i < sk; i++) {
                dc[g * sk + i] += dq[i];
                dc[d->keydim + g * sk + i] += dk[i];
            }
            memcpy(dc + 2 * d->keydim + h * hv, d->dv + (size_t)t * inner + h * hv,
                   sizeof(float) * (size_t)hv);
        }
        // the L2 norm's adjoint: dx = r dn - r^3 x (x . dn)
        const float *raw = d->craw + (size_t)t * 2 * d->keydim;
        for (int g = 0; g < d->ng; g++)
            for (int w = 0; w < 2; w++) {
                const float *x = raw + w * d->keydim + g * sk;
                float *dn = dc + w * d->keydim + g * sk;
                float r = (w ? d->rk : d->rq)[(size_t)t * d->ng + g];
                float dot = 0;
                for (int i = 0; i < sk; i++) dot += x[i] * dn[i];
                float c3 = r * r * r * dot;
                for (int i = 0; i < sk; i++) dn[i] = r * dn[i] - c3 * x[i];
            }
        // silu's adjoint, then beta's and the decay's
        const float *cp = d->cpre + (size_t)t * cd;
        for (int c = 0; c < cd; c++) dc[c] *= silu_d(cp[c]);
        for (int h = 0; h < nh; h++) {
            size_t k = (size_t)t * nh + h;
            float b = d->beta[k];
            d->dbb[k] = d->dbeta[k] * b * (1.0f - b);
            float a = d->aa[k] + ly->ssm_dt[h];
            float dsp = a > 20.0f ? 1.0f : sigmoid_f(a);
            d->daa[k] = d->ddecay[k] * d->decay[k] * ly->ssm_a[h] * dsp;
        }
    }
    // the conv's adjoint: tap j at step t read mix at t - histn + j
    for (int t = 0; ok && t < T; t++) {
        const float *dc = d->dc + (size_t)t * cd;
        for (int c = 0; c < cd; c++) {
            const float *cw = ly->ssm_conv_w + (size_t)c * d->K;
            for (int j = 0; j <= histn; j++) {
                int src = t - histn + j;
                if (src >= 0) d->dmix[(size_t)src * cd + c] += cw[j] * dc[c];
            }
        }
    }
    ok = ok && lora_site_bw(m, l, LW_QKV, ly->wqkv, s->xn1, d->dmix, s->dxn1, E, cd, T);
    ok = ok && lora_site_bw(m, l, LW_ZGATE, ly->wq_gate, s->xn1, d->dz, s->dxn1, E,
                            inner, T);
    ok = ok && lora_site_bw(m, l, LW_BETA, ly->ssm_beta, s->xn1, d->dbb, s->dxn1, E,
                            nh, T);
    ok = ok && lora_site_bw(m, l, LW_ALPHA, ly->ssm_alpha, s->xn1, d->daa, s->dxn1, E,
                            nh, T);
    // RUNNER_TRAIN_PROF: the mixer's sites have their own column
    if (s->lprof) lbw_tick(m, LBW_DN_SITES, &s->lt, &s->dt);
    *okp = ok;
}

static bool lora_layer_bw(model_t *m, int l, const int32_t *toks, int T,
                          float *dx) {
    lbw_state s;
    bool ok = lbw_state_init(m, l, T, dx, &s);
    if (m->layers[l].recurrent) {
        lbw_dn d;
        ok = lbw_dn_init(m, T, &d) && ok;
        lbw_recompute_deltanet(m, l, T, &s, &d, &ok);
        lbw_ffn_and_output(m, l, T, dx, &s, &ok);
        lbw_deltanet_bw(m, l, T, &s, &d, &ok);
        lbw_input_grad(m, l, T, dx, &s, &ok);
        lbw_dn_free(&d);
        lbw_state_free(&s);
        return ok;
    }
    lbw_recompute(m, l, T, dx, &s, &ok);
    lbw_ple_branch(m, l, T, dx, &s, &ok);
    lbw_ffn_and_output(m, l, T, dx, &s, &ok);
    double p0 = s.lprof ? plat_now() : 0;
    lbw_attention(m, l, T, dx, &s, &ok);
    if (s.lprof) lbw_sub[3] += plat_now() - p0;
    lbw_projections(m, l, T, dx, &s, &ok);
    lbw_input_grad(m, l, T, dx, &s, &ok);
    lbw_state_free(&s);
    return ok;
}

bool model_lora_backward(model_t *m, const int32_t *toks, int T,
                         double *loss_out) {
    return model_lora_backward_w(m, toks, T, NULL, loss_out);
}

// What a backward step needs before anything is allocated: an adapter, a
// window of 2..n_ctx tokens, and a model the backward covers.
static bool lora_backward_admit(model_t *m, int T) {
    char why[128];
    if (!m->lora && !m->full) {
        fprintf(stderr, "error: backward needs a loaded adapter (--lora) or --train-full\n");
        return false;
    }
    if (T < 2 || T > m->n_ctx) {
        fprintf(stderr, "error: backward needs 2..n_ctx tokens (got %d)\n", T);
        return false;
    }
    if (!lora_bw_supported(m, why, sizeof why)) {
        fprintf(stderr, "error: backward does not cover this model yet: "
                "%s\n", why);
        return false;
    }
    return true;
}

// R8.15, the distillation objective at one transition. The teacher lists k
// tokens with natural-log probabilities lp; the rest of the vocabulary is one
// tail bucket holding the mass the list leaves, 1 - S with S = sum(p) (zero
// when the list sums to one, or past it by rounding, and when the list IS the
// vocabulary). The student is coarsened the same way, and the loss is
//
//   KL = sum_i p_i (lp_i - log q_i) + p_tail (log p_tail - log q_tail)
//
// the top-k-plus-tail KL distillation pipelines train, without the 1e-8
// clamps they commonly put on the two tails: the student's tail is summed
// over the unlisted tokens themselves, in double, rather than taken as
// 1 - sum(q), so it does not cancel to zero, and a tail with no teacher mass
// adds nothing rather than a floor's worth. Its gradient in the student's
// logits z is
//
//   dKL/dz_j = q_j (S + p_tail) - p_j               (listed j)
//   dKL/dz_j = q_j (S + p_tail - p_tail / q_tail)   (unlisted j)
//
// softmax minus a target that is the teacher on the list and the teacher's
// tail mass spread in the student's own proportions over the rest.
typedef struct { double S, p_tail, q_tail; } kd_row;

// S, p_tail and q_tail for one transition from the student's logits z (after
// the head transforms, as the forward samples them). false when the teacher's
// tail has mass and every unlisted token's probability underflows a double:
// the KL is then infinite, and a floor would hide that.
static bool kd_row_eval(const float *z, int V, const int32_t *ids,
                        const float *lp, int k, kd_row *r) {
    double S = 0;
    for (int i = 0; i < k; i++) S += exp((double)lp[i]);
    r->S = S;
    r->p_tail = k < V && S < 1.0 ? 1.0 - S : 0.0;
    r->q_tail = 0.0;
    if (r->p_tail == 0.0) return true;
    int32_t srt[KD_K_MAX];
    memcpy(srt, ids, sizeof *srt * (size_t)k);
    for (int i = 1; i < k; i++)
        for (int j = i; j > 0 && srt[j - 1] > srt[j]; j--) {
            int32_t x = srt[j]; srt[j] = srt[j - 1]; srt[j - 1] = x;
        }
    float mx = z[0];
    for (int j = 1; j < V; j++) if (z[j] > mx) mx = z[j];
    double tot = 0.0, tail = 0.0;
    for (int j = 0, c = 0; j < V; j++) {
        double e = exp((double)z[j] - (double)mx);
        tot += e;
        if (c < k && srt[c] == j) c++;
        else tail += e;
    }
    r->q_tail = tail / tot;
    return r->q_tail > 0.0;
}

// The KL above for one transition. The listed terms take log q_i against the
// normalizer the cross-entropy uses (train_row_lse, the one compiled copy),
// so a one-hot teacher (p 1, lp 0) reproduces the cross-entropy's value
// exactly.
static double kd_row_loss(const float *z, int V, const int32_t *ids,
                          const float *lp, int k, const kd_row *r) {
    double lse = train_row_lse(z, V);
    double kl = 0.0;
    for (int i = 0; i < k; i++) {
        double p = exp((double)lp[i]);
        if (p > 0.0) kl += p * ((double)lp[i] - ((double)z[ids[i]] - lse));
    }
    if (r->p_tail > 0.0) kl += r->p_tail * (log(r->p_tail) - log(r->q_tail));
    return kl;
}

static bool rows_logits(model_t *m, int n, float *out, bool transform);

// Rows a taped forward runs at once. A forward of n rows with t_mv_exact (every
// product column the batch-1 dot's bits; norms, rope, attention and the
// recurrence already run row by row) is n solo decode steps' bits, held by
// test_train's comparison across round widths (RUNNER_TRAIN_ROWS=N, 1 a
// position at a time) on every trainable family; every weight block is
// decoded once a round instead of once a position. Not the speculative
// keep-forward: training restores no row, so it files no per-row checkpoints.
// Device mode (--train-gpu) runs rounds of 64: a quarter of the device calls,
// and its forward product (k_tmmw) decodes the weights once per 32 columns
// of a round instead of once per 16.
enum { TRAIN_FW_ROWS = 16, TRAIN_FW_ROWS_DEV = 64 };
static int lora_fw_rows(const model_t *m) {
    if (m->gpu) return 1;
    const char *e = getenv("RUNNER_TRAIN_ROWS");
    int n = e && *e ? atoi(e) : m->train_dev ? TRAIN_FW_ROWS_DEV : TRAIN_FW_ROWS;
    if (n > m->n_batch) n = m->n_batch;
    return n > 1 ? n : 1;
}

// A window's logits position by position, the forward run in those rounds:
// position t's logits, valid until the next call. r starts zeroed; the
// round's logits are its own (fw_rounds_free), so a step leaves nothing
// allocated behind it.
typedef struct { int rows, t0, n; float *lg; } fw_rounds;
static float *fw_rounds_logits(model_t *m, fw_rounds *r, const int32_t *toks,
                               int T, int t) {
    if (!r->rows) {
        r->rows = lora_fw_rows(m);
        if (r->rows > 1 &&
            !(r->lg = malloc(sizeof(float) * (size_t)r->rows * m->n_vocab)))
            return NULL;
    }
    if (t == r->t0 + r->n) {
        r->t0 = t;
        r->n = T - t < r->rows ? T - t : r->rows;
        if (r->n > 1) {
            bool ex = t_mv_exact;
            t_mv_exact = true;
            model_forward_batch(m, toks + t, r->n, t, false);
            t_mv_exact = ex;
            if (!rows_logits(m, r->n, r->lg, true)) return NULL;
        }
    }
    return r->n > 1 ? r->lg + (size_t)(t - r->t0) * m->n_vocab
                    : model_forward(m, toks[t], t);
}
static void fw_rounds_free(fw_rounds *r) {
    free(r->lg);
    r->lg = NULL;
}

// The head's adjoint for nc positions (tmap) whose raw logits are rows of
// probs, computed by the forward round they came from (R8.19: the head no
// longer recomputes them from the tape): the transforms the forward applies
// (scale, softcap, suppress), softmax minus the target, the position's
// weight and the transforms' adjoints, then ONE batched transposed product
// for the rows and the out-norm adjoint into dx. Per-position chains are
// unchanged: positions are independent through the head, and the
// transposed product keeps each element's chain over the vocabulary,
// whatever rows share the call. probs and thb are overwritten.
NUM_STAGE bool head_rows_bw(model_t *m, const int32_t *toks, int T,
                            const float *pos_w, const lora_teacher *tch,
                            float *probs, float *thb, float *dhn,
                            const int *tmap, int nc, float *dx) {
    int E = m->n_embd, V = m->n_vocab, L = m->n_layer;
    bool ok = true;
    for (int ci = 0; ci < nc; ci++) {
        int t = tmap[ci];
        float *pr = probs + (size_t)ci * V;
        // the head transforms exactly as the forward applies them
        // (apply_head_transforms): scale, softcap, suppress
        float ls = m->logit_scale != 0.0f ? m->logit_scale : 1.0f;
        if (ls != 1.0f)
            for (int i = 0; i < V; i++) pr[i] *= ls;
        float *th = thb ? thb + (size_t)ci * V : NULL;
        if (th) {
            float c = m->logit_softcap;
            for (int i = 0; i < V; i++) {
                th[i] = tanhf(pr[i] / c);
                pr[i] = c * th[i];
            }
        }
        if (m->n_suppress) suppress_logits(m, pr);
        if (tch) {
            // R8.15: softmax minus the teacher's target (kd_row above).
            // The tail factor scales every token, then the listed ones
            // are set from their saved q; with a one-hot teacher both
            // factors are 1 and this is the cross-entropy's q - 1.
            const int32_t *ids = tch->ids + (size_t)t * tch->k;
            const float *lp = tch->logp + (size_t)t * tch->k;
            kd_row r;
            if (!kd_row_eval(pr, V, ids, lp, tch->k, &r)) {
                fprintf(stderr, "error: transition %d: the teacher's "
                        "tail holds %.3g of the mass and the student "
                        "none; the KL is infinite\n", t, r.p_tail);
                ok = false;
                break;
            }
            softmax(pr, V);
            float a = (float)(r.S + r.p_tail);
            float at = r.p_tail > 0.0
                       ? (float)(r.S + r.p_tail - r.p_tail / r.q_tail) : a;
            float qk[KD_K_MAX];
            for (int i = 0; i < tch->k; i++) qk[i] = pr[ids[i]];
            if (at != 1.0f)
                for (int i = 0; i < V; i++) pr[i] *= at;
            for (int i = 0; i < tch->k; i++) {
#ifdef RUNNER_PORTABLE_MATH
                // the double exp in a double first: under -ffast-math gcc
                // narrows (float)exp((double)f) into a call of the C
                // library's expf, which a portable build must not make
                // (make test-portable-imports at the release's flags, R6.86).
                // A T3 build computes exactly this either way.
                double ex = exp((double)lp[i]);
                pr[ids[i]] = qk[i] * a - (float)ex;
#else
                pr[ids[i]] = qk[i] * a - (float)exp((double)lp[i]);
#endif
            }
        } else {
            softmax(pr, V);
            pr[toks[t + 1]] -= 1.0f;
        }
        if (pos_w)
            for (int i = 0; i < V; i++) pr[i] *= pos_w[t];
        // and their adjoints in reverse: a suppressed logit is a
        // constant, the softcap's slope is 1 - tanh^2, the scale is itself
        for (int i = 0; i < m->n_suppress; i++) pr[m->suppress[i]] = 0.0f;
        if (th)
            for (int i = 0; i < V; i++) pr[i] *= 1.0f - th[i] * th[i];
        if (ls != 1.0f)
            for (int i = 0; i < V; i++) pr[i] *= ls;
    }
    if (!ok) return false;
    memset(dhn, 0, sizeof(float) * (size_t)nc * E);
    if (!matvec_t0(m, m->output, probs, dhn, E, V, nc)) return false;
    for (int c = 0; c < nc; c++) {
        const float *hc = m->tape + ((size_t)L * T + tmap[c]) * E;
        rmsnorm_bw(hc, m->out_norm_w, dhn + (size_t)c * E,
                   dx + (size_t)tmap[c] * E, E, m->rms_eps);
    }
    return true;
}

// R8.24.1 B R3: why a resident step's head stays on the host, said once a run
static void lbw_head_why(const char *why) {
    static _Atomic int said;
    if (!said++) fprintf(stderr, "train-gpu: the head stays on the host: %s\n", why);
}
// R3: one round's head on the device (gpu_train_res_head), on the rows the
// host's head takes (t < T - 1 with a nonzero weight, head_rows_bw's), in
// runs of consecutive rows; the loss added in row order with the host's own
// expression. A round with no scored row computes nothing, as on the host.
// Scratch of the round's width: rb, rl (runs), tg, pw (targets, weights),
// lse, zt (each scored row's normalizer and transformed target logit).
static bool lbw_head_round(model_t *m, const int32_t *toks, int T, int t0, int n,
                           const float *pos_w, double *loss, int *rb, int *rl, int32_t *tg,
                           float *pw, double *lse, float *zt) {
    int nr = 0, nc = 0;
    for (int b = 0; b < n; b++) {
        int t = t0 + b;
        if (!(t < T - 1 && (!pos_w || pos_w[t] != 0.0f))) continue;
        if (nr && rb[nr - 1] + rl[nr - 1] == b) rl[nr - 1]++;
        else { rb[nr] = b; rl[nr] = 1; nr++; }
        tg[nc] = toks[t + 1];
        if (pos_w) pw[nc] = pos_w[t];
        nc++;
    }
    if (!nc) return true;
    if (!gpu_train_res_head(m, n, t0, rb, rl, nr, tg, pos_w ? pw : NULL, nc, lse, zt)) {
        fprintf(stderr, "error: --train-gpu: the resident head failed on the device\n");
        return false;
    }
    for (int b = 0, c = 0; b < n; b++) {
        int t = t0 + b;
        if (!(t < T - 1 && (!pos_w || pos_w[t] != 0.0f))) continue;
        double w = pos_w ? (double)pos_w[t] : 1.0;
        *loss += w * (lse[c] - (double)zt[c]);
        c++;
    }
    return true;
}

// The taped forward: the inference forward in rounds of solo bits, every
// layer's input kept on the tape, the window's (weighted) next-token loss, or
// with a teacher its (weighted) KL, and the head's adjoint into dx for each
// round's scored rows from the logits the round computed (head_rows_bw).
// A failure leaves the tape for the caller to free.
NUM_STAGE bool lora_taped_forward(model_t *m, const int32_t *toks, int T,
                               const float *pos_w, const lora_teacher *tch,
                               float *dx, double *loss_out) {
    int E = m->n_embd, V = m->n_vocab, L = m->n_layer;
    double loss = 0.0;
    // R4.40: the window is one sequence of T tokens; the backward that
    // follows reads the same table
    model_rope_for_len(m, T);
    m->tape_T = T;
    m->tape = malloc(sizeof(float) * (size_t)(L + 1) * T * E);
    if (!m->tape) { m->tape_T = 0; return false; }
    int rows = lora_fw_rows(m);
    // R8.24.1 B R3: a resident step's head on the device, round by round,
    // unless a teacher's targets or a reader of every row's logits
    // (--train-logprobs) needs the host's; RUNNER_TRAIN_RES_HEAD=0 keeps the
    // host's for comparison. Nothing else reads the unscored rows' logits
    // (the evals run their own forward, the step log reads the loss).
    m->train_res_head = false;
    if (m->train_resident) {
        const char *e = getenv("RUNNER_TRAIN_RES_HEAD");
        const char *why = tch ? "a teacher's targets"
                        : m->tape_logits_cb ? "every row's logits are read (--train-logprobs)"
                        : e && e[0] == '0' && !e[1] ? "RUNNER_TRAIN_RES_HEAD=0"
                        : gpu_train_res_head_begin(m, rows);
        if (why) lbw_head_why(why);
        else m->train_res_head = true;
    }
    if (m->train_res_head) {
        m->train_res_head_windows++;
        int *rb = malloc(sizeof(int) * (size_t)rows), *rl = malloc(sizeof(int) * (size_t)rows);
        int32_t *tg = malloc(sizeof(int32_t) * (size_t)rows);
        float *pw = malloc(sizeof(float) * (size_t)rows), *zt = malloc(sizeof(float) * (size_t)rows);
        double *lse = malloc(sizeof(double) * (size_t)rows);
        bool ok = rb && rl && tg && pw && zt && lse;
        for (int t0 = 0; ok && t0 < T; t0 += rows) {
            int n = T - t0 < rows ? T - t0 : rows;
            bool ex = t_mv_exact;
            t_mv_exact = true;
            model_forward_batch(m, toks + t0, n, t0, false);
            t_mv_exact = ex;
            if (m->train_res_failed) ok = false;
            ok = ok && lbw_head_round(m, toks, T, t0, n, pos_w, &loss, rb, rl, tg, pw, lse, zt);
        }
        free(rb); free(rl); free(tg); free(pw); free(zt); free(lse);
        if (ok) *loss_out = loss;
        return ok;
    }
    float *raw   = malloc(sizeof(float) * (size_t)rows * V);
    float *probs = malloc(sizeof(float) * (size_t)rows * V);
    float *lgt   = malloc(sizeof(float) * (size_t)V);
    float *dhn   = malloc(sizeof(float) * (size_t)rows * E);
    // the softcap's adjoint needs tanh(z/c) per logit of the round
    float *thb   = m->logit_softcap > 0
                   ? malloc(sizeof(float) * (size_t)rows * V) : NULL;
    int *tmap    = malloc(sizeof(int) * (size_t)rows);
    bool ok = raw && probs && lgt && dhn && tmap && (m->logit_softcap <= 0 || thb);
    for (int t0 = 0; ok && t0 < T; t0 += rows) {
        int n = T - t0 < rows ? T - t0 : rows;
        bool ex = t_mv_exact;
        t_mv_exact = true;
        model_forward_batch(m, toks + t0, n, t0, false);
        t_mv_exact = ex;
        if (m->train_res_failed) ok = false;
        ok = ok && rows_logits(m, n, raw, false);
        int nc = 0;
        for (int b = 0; ok && b < n; b++) {
            int t = t0 + b;
            const float *rl = raw + (size_t)b * V;
            memcpy(lgt, rl, sizeof(float) * (size_t)V);
            apply_head_transforms(m, lgt);
            const float *lg = lgt;
            if (m->tape_logits_cb) m->tape_logits_cb(m->tape_logits_ud, t, lg);
            if (t < T - 1 && (!pos_w || pos_w[t] != 0.0f) && tch) {
                const int32_t *ids = tch->ids + (size_t)t * tch->k;
                const float *lp = tch->logp + (size_t)t * tch->k;
                kd_row r;
                if (!kd_row_eval(lg, V, ids, lp, tch->k, &r)) {
                    fprintf(stderr, "error: transition %d: the teacher's tail "
                            "holds %.3g of the mass and the student none; the "
                            "KL is infinite\n", t, r.p_tail);
                    ok = false;
                    break;
                }
                double w = pos_w ? (double)pos_w[t] : 1.0;
                loss += w * kd_row_loss(lg, V, ids, lp, tch->k, &r);
            } else if (t < T - 1 && (!pos_w || pos_w[t] != 0.0f)) {
                double w = pos_w ? (double)pos_w[t] : 1.0;
                loss += w * (train_row_lse(lg, V) - (double)lg[toks[t + 1]]);
            }
            if (t < T - 1 && (!pos_w || pos_w[t] != 0.0f)) {
                memcpy(probs + (size_t)nc * V, rl, sizeof(float) * (size_t)V);
                tmap[nc++] = t;
            }
        }
        if (ok && nc)
            ok = head_rows_bw(m, toks, T, pos_w, tch, probs, thb, dhn, tmap, nc, dx);
    }
    free(raw); free(probs); free(lgt); free(dhn); free(thb); free(tmap);
    if (ok) *loss_out = loss;
    return ok;
}


// The layers in reverse, with the scratch they share: the shared-KV deposits
// per owner layer and the window's per-layer embedding slices.
static bool lora_layers_bw(model_t *m, const int32_t *toks, int T, float *dx) {
    int L = m->n_layer;
    // R8.9.6 scratch: shared-KV deposits per owner layer, and the per-layer
    // embedding slices for the window, recomputed from the tape's layer-0
    // input (the scaled token embedding the forward's prepass consumed)
    bool ok = true;
    m->bw_dk_share = m->bw_dv_share = NULL; m->bw_ple = NULL;
    if (m->kv_src) {
        int kvmax = 0;
        for (int l = 0; l < L; l++) if (model_kv_dim(m, l) > kvmax) kvmax = model_kv_dim(m, l);
        m->bw_share_kvmax = kvmax;
        m->bw_dk_share = calloc((size_t)L * T * kvmax, sizeof(float));
        m->bw_dv_share = calloc((size_t)L * T * kvmax, sizeof(float));
        if (!m->bw_dk_share || !m->bw_dv_share) ok = false;
    }
    if (ok && m->n_embd_ple > 0) {
        size_t per_tok = (size_t)L * m->n_embd_ple;
        float *scratch = malloc(sizeof(float) * per_tok);
        m->bw_ple = malloc(sizeof(float) * (size_t)T * per_tok);
        if (!scratch || !m->bw_ple) ok = false;
        else model_ple_prepass(m, toks, T, m->tape, m->bw_ple, scratch);
        free(scratch);
    }
    // R8.24.1 B R2: a resident step's backward runs every layer on the
    // device's tape and K/V rows (no PLE, no shared K/V in its scope), dx up
    // once; a failure fails the step (the host holds no tape to resume from)
    if (ok && m->train_resident) {
        ok = gpu_train_res_bw_begin(m, m->train_res_head ? NULL : dx, T);   // R3: dx is resident already
        for (int l = L - 1; ok && l >= 0; l--) ok = gpu_train_res_layer_bw(m, l);
        ok = ok && gpu_train_res_bw_end(m);
        if (!ok) fprintf(stderr, "error: --train-gpu: the resident backward failed on the device\n");
        free(m->bw_dk_share); free(m->bw_dv_share); free(m->bw_ple);
        m->bw_dk_share = m->bw_dv_share = m->bw_ple = NULL;
        return ok;
    }
    // layers in reverse
    for (int l = L - 1; ok && l >= 0; l--)
        ok = lora_layer_bw(m, l, toks, T, dx);
    free(m->bw_dk_share); free(m->bw_dv_share); free(m->bw_ple);
    m->bw_dk_share = m->bw_dv_share = m->bw_ple = NULL;
    return ok;
}

// pos_w: per-transition weights (length T-1; transition t scores toks[t+1]).
// NULL = all ones. A zero weight removes the position from loss AND gradient
// (the prompt-masking / advantage-weighting hook GRPO-style training needs).
// R8.21: where a device-mode step or eval ends, the forward's DeltaNet
// states the device kept come back to the host, and a state lost on the
// device (a failed call that only the device's copy could have resumed)
// fails it instead of training on a stale state
static bool lbw_dn_settle(model_t *m) {
    if (m->train_gpu && !gpu_train_dn_pull(m)) m->train_dn_lost = true;
    if (!m->train_dn_lost) return true;
    m->train_dn_lost = false;
    fprintf(stderr, "error: --train-gpu: a DeltaNet layer's recurrent state "
            "was lost on the device; this step is not trained\n");
    return false;
}

// R8.24.1 B: whether this backward runs the gated FFN on the device (device
// mode; the kernels in this PTX and every tensor on the device; dense gated
// SiLU layers without a post-FFN norm, PLE or recurrence; no full-weight
// training; RUNNER_TRAIN_DEVICE_STEP=0 keeps the host's FFN for comparison),
// and if so each FFN site's adapter pushed, its gradients' chains continuing
// on the device from the host's values
static const int lbw_ffn_slot[3] = { LW_GATE, LW_UP, LW_DOWN };
// once a run: why the FFN stays on the host
static void lbw_dev_ffn_why(const char *why) {
    static _Atomic int said;
    if (!said++)
        fprintf(stderr, "train-gpu: the FFN stays on the host: %s\n", why);
}
static bool lbw_dev_ffn_begin(model_t *m) {
    m->train_dev_ffn = false;
    if (!m->train_dev || !m->lora) return false;
    const char *e = getenv("RUNNER_TRAIN_DEVICE_STEP");
    if (e && e[0] == '0' && !e[1]) {
        lbw_dev_ffn_why("RUNNER_TRAIN_DEVICE_STEP=0");
        return false;
    }
    if (m->full || m->hyper_conn || m->ffn_act != ACT_SILU) {
        lbw_dev_ffn_why(m->full ? "full-weight training" : m->hyper_conn ?
                        "hyper-connections" : "the FFN's activation is not SiLU");
        return false;
    }
    if (!gpu_train_ffn_dev_ok(m)) {
        lbw_dev_ffn_why("the device kernels are missing or the device budget does "
                        "not hold every tensor");
        return false;
    }
    for (int l = 0; l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        if (ly->n_expert > 0 || ly->is_moe || ly->moe_gemma || !ly->w_gate || !ly->w_up ||
            !ly->w_down || ly->recurrent || ly->post_ffn_norm_w || ly->ple_gate) {
            lbw_dev_ffn_why("a layer's FFN is not a dense gated one without a "
                            "post-FFN norm or per-layer embeddings");
            return false;
        }
    }
    for (int l = 0; l < m->n_layer; l++)
        for (int w = 0; w < 3; w++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + lbw_ffn_slot[w]];
            gguf_tensor *base = lora_slot_base(m, l, lbw_ffn_slot[w]);
            int n_in = base ? (int)base->ne[0] : 0, n_out = base ? (int)base->ne[1] : 0;
            if (lw->r) {
                if (!lw->ga) lw->ga = calloc((size_t)lw->r * n_in, sizeof(float));
                if (!lw->gb) lw->gb = calloc((size_t)n_out * lw->r, sizeof(float));
                if (!lw->ga || !lw->gb) return false;
            }
            if (!gpu_train_site_push(m, l, w, lw->a, lw->b, lw->ga, lw->gb, lw->r, n_in,
                                     n_out, lw->scale))
                return false;
        }
    m->train_dev_ffn = true;
    static _Atomic int said;
    if (!said++)
        fprintf(stderr, "train-gpu: the FFN (its products, adapter and activation) runs "
                "on the device\n");
    return true;
}

// ... and at its end the FFN sites' gradients back into the host's buffers
// R8.24.1 B R1, the resident step (out/r8241/B-resident-design.md): once a
// run, why a device step's taped forward stays on the slot path
static void lbw_res_why(const char *why) {
    static _Atomic int said;
    if (!said++) fprintf(stderr, "train-gpu: the step stays on the slot path: %s\n", why);
}
// Whether this step runs resident (model_resident_why, with the device's own
// budget), and if so the attention sites' adapters up (their gradients'
// chains continue on the device from the host's values through the resident
// backward, R2, and come back in lbw_resident_end) and the step's planes. Within a device FFN step only (RUNNER_TRAIN_DEVICE_STEP=0 and the
// FFN slot's scope keep the host's or the slot path); RUNNER_TRAIN_RESIDENT=0
// keeps the slot path in a device step, for comparison.
static bool lbw_resident_begin(model_t *m, int T) {
    m->train_resident = false;
    m->train_res_failed = false;
    if (!m->train_dev_ffn) return false;
    const char *e = getenv("RUNNER_TRAIN_RESIDENT");
    if (e && e[0] == '0' && !e[1]) {
        lbw_res_why("RUNNER_TRAIN_RESIDENT=0");
        return false;
    }
    const char *why = model_resident_why(m, T, gpu_train_res_avail(m));
    if (why) { lbw_res_why(why); return false; }
    static const int slot[4] = { LW_Q, LW_K, LW_V, LW_O };
    for (int l = 0; l < m->n_layer; l++)
        for (int w = 0; w < 4; w++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + slot[w]];
            gguf_tensor *base = lora_slot_base(m, l, slot[w]);
            int n_in = base ? (int)base->ne[0] : 0, n_out = base ? (int)base->ne[1] : 0;
            if (lw->r) {
                if (!lw->ga) lw->ga = calloc((size_t)lw->r * n_in, sizeof(float));
                if (!lw->gb) lw->gb = calloc((size_t)n_out * lw->r, sizeof(float));
                if (!lw->ga || !lw->gb) {
                    lbw_res_why("an attention site's gradient buffer could not be allocated");
                    return false;
                }
            }
            if (!gpu_train_site_push(m, l, 3 + w, lw->a, lw->b, lw->ga, lw->gb, lw->r, n_in,
                                     n_out, lw->scale)) {
                lbw_res_why("an attention site's adapter could not go up");
                return false;
            }
        }
    if (!gpu_train_res_begin(m, T)) {
        lbw_res_why("the device could not hold the step's planes");
        return false;
    }
    m->train_resident = true;
    m->train_res_windows++;   // the record's resident_steps counts from it (main.c)
    return true;
}
// the end of a resident step: the attention sites' gradients, accumulated on
// the device by the resident backward from the host's values, come back
static bool lbw_resident_end(model_t *m) {
    static const int slot[4] = { LW_Q, LW_K, LW_V, LW_O };
    bool ok = true;
    for (int l = 0; l < m->n_layer; l++)
        for (int w = 0; w < 4; w++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + slot[w]];
            if (lw->r && !gpu_train_site_pull(m, l, 3 + w, lw->ga, lw->gb)) ok = false;
        }
    if (!ok) fprintf(stderr, "error: --train-gpu: an attention site's gradients did not come back\n");
    return ok;
}
static bool lbw_dev_ffn_end(model_t *m) {
    m->train_dev_ffn = false;
    bool ok = true;
    for (int l = 0; l < m->n_layer; l++)
        for (int w = 0; w < 3; w++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + lbw_ffn_slot[w]];
            if (lw->r && !gpu_train_site_pull(m, l, w, lw->ga, lw->gb)) ok = false;
        }
    if (!ok)
        fprintf(stderr, "error: --train-gpu: the FFN adapters' gradients did not come "
                "back from the device; this step is not trained\n");
    return ok;
}

static bool lora_backward(model_t *m, const int32_t *toks, int T,
                          const float *pos_w, const lora_teacher *tch,
                          double *loss_out) {
    if (!lora_backward_admit(m, T)) return false;
    if (m->ink2) {
        if (tch) {
            fprintf(stderr, "error: teacher distillation (KD) does not cover inkling2_loop yet\n");
            return false;
        }
        return model_inkling2_lora_backward(m, toks, T, pos_w, loss_out);
    }
    memset(m->train_xielu_pieces, 0, sizeof m->train_xielu_pieces);
    // RUNNER_TRAIN_PROF=1: per-step phase wall times on stderr — the dev
    // knob the slice-3 optimization ran on (guessing at the profile cost a
    // round of measurement; this line is cheaper than being wrong again).
    // The head's adjoint runs inside the forward's rounds (R8.19).
    bool prof = getenv("RUNNER_TRAIN_PROF") != NULL;
    double pt0 = prof ? plat_now() : 0, pt_fw = 0;
    double pd0 = prof ? gpu_train_dev_wall(m) : 0, pd_fw = 0;
    double loss = 0.0;
    model_t *dev = t_mv_dev;
    t_mv_dev = m->train_dev ? m : NULL;
    bool dffn = lbw_dev_ffn_begin(m);
    if (dffn) lbw_resident_begin(m, T);
    float *dx = calloc((size_t)T * m->n_embd, sizeof(float));
    bool ok = dx && lora_taped_forward(m, toks, T, pos_w, tch, dx, &loss);
    if (ok && prof) { pt_fw = plat_now(); pd_fw = gpu_train_dev_wall(m); }
    if (ok) ok = lora_layers_bw(m, toks, T, dx);
    if (ok && prof) {
        double dmm, dmvt, kmm, kmvt;
        long nmm, nmvt;
        gpu_train_prof(m, &dmm, &nmm, &dmvt, &nmvt, &kmm, &kmvt);
        fprintf(stderr, "train-prof: fw+head %.2fs layers %.2fs "
                "(R %.2f sites %.2f attn %.2f b2b3 %.2f dn_sites %.2f)",
                pt_fw - pt0, plat_now() - pt_fw,
                lbw_prof[LBW_R], lbw_prof[LBW_SITES], lbw_prof[LBW_ATTN],
                lbw_prof[LBW_B2B3], lbw_prof[LBW_DN_SITES]);
        // the same phases' device share (wall time inside the products,
        // transfers and syncs included); the rest of each phase is the host
        if (m->train_gpu)
            fprintf(stderr, " of which device: fw+head %.2f R %.2f sites %.2f "
                    "attn %.2f b2b3 %.2f dn_sites %.2f", pd_fw - pd0,
                    lbw_dev[LBW_R], lbw_dev[LBW_SITES], lbw_dev[LBW_ATTN],
                    lbw_dev[LBW_B2B3], lbw_dev[LBW_DN_SITES]);
        fprintf(stderr, " [dn_fw %.2f dn_bw %.2f lora %.2f attn_layers "
                "%.2f]", lbw_sub[0], lbw_sub[1], lbw_sub[2], lbw_sub[3]);
        if (m->train_gpu)
            fprintf(stderr, " device: mm %.2fs/%ld (kernel %.2f) mvt "
                    "%.2fs/%ld (kernel %.2f)", dmm, nmm, kmm, dmvt, nmvt,
                    kmvt);
        fputc('\n', stderr);
    }
    memset(lbw_sub, 0, sizeof(lbw_sub));
    memset(lbw_prof, 0, sizeof(lbw_prof));
    memset(lbw_dev, 0, sizeof(lbw_dev));
    free(dx);
    free(m->tape); m->tape = NULL; m->tape_T = 0;
    if (!lbw_dn_settle(m)) ok = false;
    if (m->train_resident && !lbw_resident_end(m)) ok = false;
    m->train_resident = false;
    m->train_res_head = false;
    if (dffn && !lbw_dev_ffn_end(m)) ok = false;
    t_mv_dev = dev;
    if (ok && loss_out) *loss_out = loss;
    return ok;
}

bool model_lora_backward_w(model_t *m, const int32_t *toks, int T,
                           const float *pos_w, double *loss_out) {
    return lora_backward(m, toks, T, pos_w, NULL, loss_out);
}

// The teacher's rows are bounded here (k, every id a row of the vocabulary:
// the head indexes by them, every log-probability finite) for the transitions
// the weights keep; that the ids of a row are distinct is the loader's check.
bool model_lora_backward_kd(model_t *m, const int32_t *toks, int T,
                            const float *pos_w, const lora_teacher *tch,
                            double *loss_out) {
    if (m && m->ink2) {
        fprintf(stderr, "error: teacher distillation (KD) does not cover inkling2_loop yet\n");
        return false;
    }
    if (!tch || tch->k < 1 || tch->k > KD_K_MAX || !tch->ids || !tch->logp) {
        fprintf(stderr, "error: a teacher needs 1..%d entries per "
                "transition\n", KD_K_MAX);
        return false;
    }
    for (int t = 0; t + 1 < T; t++) {
        if (pos_w && pos_w[t] == 0.0f) continue;
        for (int i = 0; i < tch->k; i++) {
            int32_t id = tch->ids[(size_t)t * tch->k + i];
            if (id < 0 || id >= m->n_vocab) {
                fprintf(stderr, "error: teacher id %d at transition %d is "
                        "outside the vocabulary\n", (int)id, t);
                return false;
            }
            if (!fp_finite_f32(tch->logp[(size_t)t * tch->k + i])) {
                fprintf(stderr, "error: a teacher log-probability at "
                        "transition %d is not finite\n", t);
                return false;
            }
        }
    }
    return lora_backward(m, toks, T, pos_w, tch, loss_out);
}


// ------------------------------- adaptation D4: init / AdamW / adapter save
// m->lora_alpha remembers the adapter's alpha for saving (load or init).

// Fresh trainable adapters on every hooked slot: A seeded small (xorshift,
// deterministic from the given seed), B zero — so the initial adapter is an
// exact no-op and training starts from the base model's own behavior.
int model_lora_rank(const model_t *m) {
    int r = 0, nl = lora_n_layer(m);
    for (int l = 0; m->lora && l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++)
            if (m->lora[(size_t)l * LW_SLOTS + s].r > r)
                r = m->lora[(size_t)l * LW_SLOTS + s].r;
    return r;
}

// R8.24.1 B R4: host scalars a T3 build computes, in every build. A default
// build compiles this unit under -ffast-math, and there gcc takes 1.0f /
// sqrtf(x) as rsqrtss and one Newton step (one ulp off the rounded quotient
// at n_in 2560: Qwen3-4B's Q, K, V, gate and up), may take a division as a
// reciprocal's product, and fuses and reassociates p_powf's double
// polynomials (an inlined pm_exp_d or pm_log_d takes its caller's flags). The
// functions under these attributes are precise as mamba2's cores are (R3.78:
// no fast math, contraction off), and noinline keeps each body out of a
// fast-math caller. The attribute is the mechanism; the digest gates in
// tests/test_train_gpu.c, against the constants a T3 build gives (in every
// build, without a device, and by memcmp against the T3 build's own
// expressions there), are what keep it true.
// On clang float_control(precise, on) alone is not that. It sets contraction
// to "on", in a T3 build too, whose command line had turned it off; and under
// -ffast-math (which sets -ffp-contract=fast) clang honors no pragma for it at
// all: the back end fuses a product into the sum after it whatever the
// function says. So the pragma turns contraction off where clang listens (a
// T3 build), and TRAIN_BC_MADD keeps every product that feeds a sum out of a
// fused multiply-add by construction: an empty asm on the product, as
// pm_order.h's PM_IN_ORDER does for a sum's order, on every compiler.
#if defined(__x86_64__) || defined(__i386__)
#define TRAIN_BC_BAR(v) __asm__ volatile("" : "+x"(v))
#elif defined(__aarch64__)
#define TRAIN_BC_BAR(v) __asm__ volatile("" : "+w"(v))
#elif defined(__riscv) && defined(__riscv_flen)
#define TRAIN_BC_BAR(v) __asm__ volatile("" : "+f"(v))
#elif defined(__GNUC__) || defined(__clang__)
#define TRAIN_BC_BAR(v) __asm__ volatile("" : "+m"(v))
#else
#define TRAIN_BC_BAR(v) ((void)0)
#endif
// dst = a * b + c, the product rounded before the sum
#define TRAIN_BC_MADD(dst, a, b, c) do { double tb_ = (a) * (b); TRAIN_BC_BAR(tb_); (dst) = tb_ + (c); } while (0)
#if defined(__clang__)
#define TRAIN_BC_ATTR __attribute__((noinline))
#define TRAIN_BC_SCOPE _Pragma("float_control(precise, on)") _Pragma("clang fp contract(off)")
#elif defined(__GNUC__)
#define TRAIN_BC_ATTR __attribute__((noinline, optimize("no-fast-math", "fp-contract=off")))
#define TRAIN_BC_SCOPE
#else
#define TRAIN_BC_ATTR
#define TRAIN_BC_SCOPE
#endif

// R8.34: the attention scale, and MLA's, as a strict build computes them, in
// every build (model.h)
TRAIN_BC_ATTR
float model_scale_inv_sqrt(int width) {
    TRAIN_BC_SCOPE
    return 1.0f / sqrtf((float)width);
}
TRAIN_BC_ATTR
float model_scale_mla(float mscale, int qk) {
    TRAIN_BC_SCOPE
    return mscale * mscale / sqrtf((float)qk);
}
// layer l's attention scale (model.h): the model's own, or the strict 1 / sqrt(head width)
float model_attn_scale(const model_t *m, int l) {
    return m->attn_scale > 0 ? m->attn_scale : model_scale_inv_sqrt(model_head_dim(m, l));
}

// a fresh adapter's two scales: A's init range 1 / sqrt(n_in), and alpha / rank
TRAIN_BC_ATTR
float model_lora_init_scale(int64_t n_in) {
    TRAIN_BC_SCOPE
    return 1.0f / sqrtf((float)n_in);
}
TRAIN_BC_ATTR
float model_lora_alpha_scale(float alpha, int rank) {
    TRAIN_BC_SCOPE
    return alpha / (float)rank;
}

bool model_lora_train_init(model_t *m, int rank, float alpha, uint64_t seed) {
    char why[128];
    if (rank < 1 || rank > LORA_R_MAX) {
        fprintf(stderr, "error: --lora-rank must be 1..%d\n", LORA_R_MAX);
        return false;
    }
    if (m->ink2 && rank > 256) {
        fprintf(stderr, "error: inkling2_loop supports --lora-rank 1..256 (got %d)\n", rank);
        return false;
    }
    if (!lora_bw_supported(m, why, sizeof why)) {
        fprintf(stderr, "error: training does not cover this model yet: "
                "%s\n", why);
        return false;
    }
    int nl = lora_n_layer(m);
    struct lora_w *tab =
        calloc((size_t)nl * LW_SLOTS, sizeof(struct lora_w));
    if (!tab) return false;
    uint64_t st = seed ? seed : 0x5EEDBA5Eull;
    for (int l = 0; l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++) {
            int64_t n_in = 0, n_out = 0;
            if (!lora_slot_dims(m, l, s, &n_in, &n_out, NULL, 0)) continue;
            struct lora_w *lw = &tab[(size_t)l * LW_SLOTS + s];
            lw->r = rank;
            lw->scale = model_lora_alpha_scale(alpha, rank);
            lw->a = malloc(sizeof(float) * (size_t)rank * n_in);
            lw->b = calloc((size_t)n_out * rank, sizeof(float));
            if (!lw->a || !lw->b) {
                lora_tab_free(tab, nl);
                return false;
            }
            // uniform in [-1,1)/sqrt(n_in): the standard small-A init,
            // deterministic from the xorshift stream
            float sc = model_lora_init_scale(n_in);
            for (int64_t i = 0; i < (int64_t)rank * n_in; i++) {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                lw->a[i] = ((float)(int32_t)(uint32_t)(st >> 32)
                            / 2147483648.0f) * sc;
            }
        }
    // identity: a fresh adapter is a distinct model identity even before the
    // first step (B==0 makes it behaviorally the base, but training mutates
    // it in place and cached prefixes must not straddle that)
    lora_attach_owned(m, tab, alpha, 0x11A0D000ull ^
                      (seed ? seed : 0x5EEDBA5Eull) ^ ((uint64_t)rank << 32));
    return true;
}

// One AdamW step over every adapter parameter from the accumulated
// gradients. Plain elementwise loops in fixed order: byte-deterministic.
static void adam_buf(float *th, const float *g, float *mo, float *vo,
                     size_t n, float lr, float b1, float b2, float eps,
                     float wd, float bc1, float bc2) {
    for (size_t i = 0; i < n; i++) {
        float gi = g[i];
        mo[i] = b1 * mo[i] + (1.0f - b1) * gi;
        vo[i] = b2 * vo[i] + (1.0f - b2) * gi * gi;
        float mh = mo[i] / bc1;
        float vh = vo[i] / bc2;
        th[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * th[i]);
    }
}

static bool adam_state(float **state, size_t n) {
    if (!*state) *state = calloc(n, sizeof(float));
    return *state != NULL;
}

// R8.24.1 B R4: a resident site of slot s (cuda.c's tg_site): 0 gate, 1 up,
// 2 down, 3 Q, 4 K, 5 V, 6 O
static int lora_res_site(int s) { return s <= LW_O ? 3 + s : s - LW_GATE; }

// a test seam: RUNNER_TEST_TRAIN_OPT_PULL_FAIL=N, after step N (the host's
// optimizer or the device's), makes the pull of the device's newer moments
// fail, as a device that stops answering would. After a host step it marks
// the host's copies older first, so the seam reaches the pull without a device.
static void lora_opt_pull_seam(model_t *m, int step) {
    const char *e = getenv("RUNNER_TEST_TRAIN_OPT_PULL_FAIL");
    if (e && *e && atoi(e) == step) m->train_opt_host_old = m->train_opt_pull_fail = true;
}

// R4: the device optimizer's moments back into the host's (each allocated)
// when the host's are older: before a host step, and for a checkpoint's .optim
static bool lora_opt_from_dev(model_t *m) {
    if (!m->train_opt_host_old) return true;
    bool fail = m->train_opt_pull_fail;
    for (int l = 0; l < m->n_layer; l++)
        for (int s = 0; s <= LW_DOWN; s++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + s];
            gguf_tensor *base = lora_slot_base(m, l, s);
            if (!lw->r || !base) continue;
            size_t na = (size_t)lw->r * (size_t)base->ne[0];
            size_t nb = (size_t)lw->r * (size_t)base->ne[1];
            if (!adam_state(&lw->ma, na) || !adam_state(&lw->va, na) ||
                !adam_state(&lw->mb, nb) || !adam_state(&lw->vb, nb) || fail ||
                !gpu_train_res_optim_get(m, l, lora_res_site(s), lw->ma, lw->va, lw->mb, lw->vb)) {
                fprintf(stderr, "error: --train-gpu: the optimizer's moments did not come back "
                        "from the device\n");
                return false;
            }
        }
    m->train_opt_host_old = false;
    return true;
}

bool model_lora_adam_step(model_t *m, float lr, float beta1, float beta2,
                          float eps, float wd, int step) {
    if (!m->lora) return true;
    const char *inject = getenv("RUNNER_LORA_ADAM_ALLOC_FAIL");
    if (inject && *inject && strcmp(inject, "0") != 0) return false;

    // Allocate every moment before touching any parameter or existing moment.
    // Otherwise an OOM halfway through the table silently updates only a
    // prefix of the adapter and the caller can publish it as a successful
    // checkpoint.
    int nl = lora_n_layer(m);
    for (int l = 0; l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + s];
            int64_t n_in = 0, n_out = 0;
            if (!lw->r || !lora_slot_dims(m, l, s, &n_in, &n_out, NULL, 0) || !lw->ga || !lw->gb) continue;
            if ((uint64_t)n_in > SIZE_MAX / (size_t)lw->r ||
                (uint64_t)n_out > SIZE_MAX / (size_t)lw->r)
                return false;
            size_t na = (size_t)lw->r * (size_t)n_in;
            size_t nb = (size_t)lw->r * (size_t)n_out;
            if (!adam_state(&lw->ma, na) || !adam_state(&lw->va, na) ||
                !adam_state(&lw->mb, nb) || !adam_state(&lw->vb, nb))
                return false;
        }
    // R4: where the device's step kept newer moments, they come back first
    if (!lora_opt_from_dev(m)) return false;

    double t0 = plat_now();
    float bc1 = 1.0f - powf(beta1, (float)step);
    float bc2 = 1.0f - powf(beta2, (float)step);
    for (int l = 0; l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + s];
            int64_t n_in = 0, n_out = 0;
            if (!lw->r || !lora_slot_dims(m, l, s, &n_in, &n_out, NULL, 0) || !lw->ga || !lw->gb) continue;
            adam_buf(lw->a, lw->ga, lw->ma, lw->va,
                     (size_t)lw->r * (size_t)n_in, lr, beta1, beta2, eps,
                     wd, bc1, bc2);
            adam_buf(lw->b, lw->gb, lw->mb, lw->vb,
                     (size_t)n_out * (size_t)lw->r, lr, beta1, beta2, eps,
                     wd, bc1, bc2);
        }
    m->train_opt_dev = false;   // the device's moments are older now
    if (m->train_gpu && lbw_prof_on())
        fprintf(stderr, "train-prof: optimizer on the host %.3fs (AdamW)\n", plat_now() - t0);
    // parameters moved: the adapter is a new behavioral identity
    m->lora_id = m->lora_id * 0x100000001B3ull + 1;
    lora_opt_pull_seam(m, step);
    return true;
}

// ---- R8.24.1 B R4: the step's optimizer on the device (model.h)
// once a run: why the optimizer stays on the host
static void lora_res_adam_why(const char *why) {
    static _Atomic int said;
    if (!said++) fprintf(stderr, "train-gpu: the optimizer stays on the host: %s\n", why);
}

// AdamW's bias correction for the device optimizer, 1 - beta^step, as a T3
// build's powf (pmath.h's p_powf) gives it, in every build: calls the single
// strictly compiled pmath.o helpers (pm_exp_d / pm_log_d, R6.164), keeping
// TRAIN_BC_ATTR/TRAIN_BC_SCOPE for the outer float ops.
TRAIN_BC_ATTR
float model_adam_bias_corr(float beta, int step) {   // 1.0f - p_powf(beta, (float)step)
    TRAIN_BC_SCOPE
    float y = (float)step, p;
    if (beta <= 0.0f) p = beta == 0.0f ? 0.0f : 0.0f / 0.0f;
    else p = (float)pm_exp_d((double)y * pm_log_d((double)beta));
    return 1.0f - p;
}
// R8.30: a model's rope inverse frequencies, base^(-2j/dim) for j below half
// (rope_setup's two tables; the CPU forward reads them and the CUDA and Metal
// back ends build theirs from them), as a T3 build's powf (pmath.h's p_powf)
// gives them, in every build: the exponent as written and pmath.o's strict
// pm_exp_d/pm_log_d (R6.164). A default build had called the C library here.
// On Linux gcc vectorized the loop under -ffast-math into the library's VECTOR
// powf, a few last bits off the scalar one, so a libc-math build's forward,
// and with it a --train-gpu adapter, differed from a strict build's from the
// first step, and the table depended on the installed C library. 64 or so
// values at load: no cost per token or per step.
TRAIN_BC_ATTR
void model_rope_inv_freq_fill(float *out, int half, float base, int dim) {
    TRAIN_BC_SCOPE
    for (int j = 0; j < half; j++) {
        float y = -2.0f * j / dim;
        if (base <= 0.0f) out[j] = base == 0.0f ? 0.0f : 0.0f / 0.0f;   // p_powf's guard
        else out[j] = (float)pm_exp_d((double)y * pm_log_d((double)base));
    }
}
// R22.11: the table as transformers' default rope builds it, for the family
// whose publisher reference Runner is held to (Qwen4 text exports): the power
// rounded to float32, then its float32 reciprocal. The power itself is the
// strict exp and log in pmath.o, rounded once to float32 (it reproduces the
// publisher's 32 values for Qwen4-35B-A3B exactly).
TRAIN_BC_ATTR
void model_rope_inv_freq_fill_pub(float *out, int half, float base, int dim) {
    TRAIN_BC_SCOPE
    for (int j = 0; j < half; j++) {
        float x = (float)(2 * j) / (float)dim;
        if (base <= 0.0f) { out[j] = base == 0.0f ? 0.0f : 0.0f / 0.0f; continue; }
        float pw = (float)pm_exp_d((double)x * pm_log_d((double)base));
        out[j] = 1.0f / pw;
    }
}
// the strict log itself, for the gate that holds these functions' arithmetic
// (not only their rounded results) to a T3 build's (tests/test_train_gpu.c)
double model_strict_log_d(double x) {
    return pm_log_d(x);
}
#undef TRAIN_BC_SCOPE
#undef TRAIN_BC_ATTR
#undef TRAIN_BC_MADD
#undef TRAIN_BC_BAR

int model_lora_res_adam_step(model_t *m, float scale, float lr, float beta1, float beta2,
                             float eps, float wd, int step, double *gmax, double *gmean) {
    if (!m->lora || !m->train_gpu || m->full) return 0;
    const char *e = getenv("RUNNER_TRAIN_RES_ADAM");
    if (e && e[0] == '0' && !e[1]) {
        lora_res_adam_why("RUNNER_TRAIN_RES_ADAM=0");
        return 0;
    }
    if (!gpu_train_res_adam_ok(m)) {
        lora_res_adam_why("the device kernels are missing, or the model has more layers than "
                          "the norms' kernel takes");
        return 0;
    }
    for (int l = 0; l < m->n_layer; l++)
        for (int s = LW_DOWN + 1; s < LW_SLOTS; s++)
            if (m->lora[(size_t)l * LW_SLOTS + s].r) {
                lora_res_adam_why("an adapter on a projection outside the resident step's seven");
                return 0;
            }
    // the moments: the host's up when they are the run's (a resume, a host
    // step; at the first step none, so zeros)
    if (!m->train_opt_dev) {
        for (int l = 0; l < m->n_layer; l++)
            for (int s = 0; s <= LW_DOWN; s++) {
                struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + s];
                if (lw->r && !gpu_train_res_optim_put(m, l, lora_res_site(s), lw->ma, lw->va,
                                                      lw->mb, lw->vb)) {
                    fprintf(stderr, "error: --train-gpu: the optimizer's moments could not go "
                            "up to the device\n");
                    return -1;
                }
            }
        m->train_opt_dev = true;
        m->train_opt_host_old = false;
    }
    float bc1 = model_adam_bias_corr(beta1, step), bc2 = model_adam_bias_corr(beta2, step);
#ifdef RUNNER_TRAIN_RES_ADAM_MUTANT
    bc1 = bc1 * (1.0f + 0x1p-20f);   // the engagement mutant (out/r8241): never in a committed build
#endif
    tadam_args a = { 0, lr, beta1, beta2, eps, wd, bc1, bc2 };
    // a test seam: RUNNER_TEST_TRAIN_RES_NAN=N makes the first gradient NaN at
    // step N in both copies, N:host in the host's alone, N:device in the
    // device's alone
    const char *nan = getenv("RUNNER_TEST_TRAIN_RES_NAN");
    bool at = nan && atoi(nan) == step;
    const char *which = at ? strchr(nan, ':') : NULL;
    bool nan_host = at && (!which || !strcmp(which, ":host"));
    bool nan_dev = at && (!which || !strcmp(which, ":device"));
    double t0 = plat_now();
    // the norms and their finite check: the host's own code on the host's
    // copy, which the step's last window pulled from the device bit for bit
    // (lbw_resident_end, lbw_dev_ffn_end), scaled as the device's will be. A
    // serial sum of rounded doubles has no parallel form with the same bits,
    // and on the device it took 39 to 46 ms a step against the host's 10.
    if (scale != 1.0f) model_lora_grad_scale(m, scale);
    if (nan_host) {
        float *g0 = NULL;
        for (int l = 0; !g0 && l < m->n_layer; l++)
            for (int s = 0; !g0 && s <= LW_DOWN; s++) {
                int cnt = 0;
                g0 = model_lora_gradbuf(m, l, s, 0, &cnt);
            }
        uint32_t qb = 0x7fc00000u;
        if (g0) memcpy(g0, &qb, sizeof qb);
    }
    if (!model_lora_grad_norms(m, gmax, gmean)) return -2;
    double t1 = plat_now();
    // the device: the scale on its own copy, that copy checked finite, AdamW
    int r = gpu_train_res_adam(m, scale, &a, nan_dev);
    double t2 = plat_now();
    if (r == 0) return -2;
    if (r < 0) {
        m->train_opt_dev = m->train_opt_host_old = false;   // the device's state is not known
        fprintf(stderr, "error: --train-gpu: the optimizer failed on the device\n");
        return -1;
    }
    m->train_opt_host_old = true;
    // A and B back: the evals, a checkpoint and the next step's windows read the host's
    for (int l = 0; l < m->n_layer; l++)
        for (int s = 0; s <= LW_DOWN; s++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + s];
            if (lw->r && !gpu_train_site_ab_pull(m, l, lora_res_site(s), lw->a, lw->b)) {
                fprintf(stderr, "error: --train-gpu: the adapter did not come back from the device\n");
                return -1;
            }
        }
    m->lora_id = m->lora_id * 0x100000001B3ull + 1;
    m->train_res_adam_steps++;
    if (lbw_prof_on())
        fprintf(stderr, "train-prof: optimizer %.3fs (the host's scale and norms %.3fs; on the device "
                "%.3fs; A and B back %.3fs)\n", plat_now() - t0, t1 - t0, t2 - t1, plat_now() - t2);
    static _Atomic int said;
    if (!said++)
        fprintf(stderr, "train-gpu: the optimizer (the mean's scale and AdamW) runs on the device, the "
                "gradient norms on the host's copy\n");
    lora_opt_pull_seam(m, step);
    return 1;
}

// ---- R8.25.2 full-weight training (model.h)
static const int full_slots[] = { LW_Q, LW_K, LW_V, LW_O, LW_GATE, LW_UP, LW_DOWN };
#define FULL_NSLOTS ((int)(sizeof full_slots / sizeof full_slots[0]))

bool model_full_on(const model_t *m) { return m->full != NULL; }

bool model_has_training_state(const model_t *m) {
    if (m->full || m->tape || m->bw_dk_share || m->bw_dv_share || m->bw_ple || m->train_gpu) return true;
    if (!m->lora) return false;
    int nl = lora_n_layer(m);
    for (size_t k = 0; k < (size_t)nl * LW_SLOTS; k++) {
        const struct lora_w *w = &m->lora[k];
        if (w->ga || w->gb || w->ma || w->va || w->mb || w->vb) return true;
    }
    return false;
}

void model_full_free(model_t *m) {
    if (!m->full) return;
    for (size_t k = 0; k < (size_t)m->n_layer * LW_SLOTS; k++) {
        struct full_w *f = &m->full[k];
        if (f->t && f->master) f->t->data = f->orig;   // the mapped bytes again
        free(f->master);
        free(f->grad);
        free(f->m1);
        free(f->m2);
    }
    free(m->full);
    m->full = NULL;
}

bool model_full_train_init(model_t *m, char *why, size_t cap) {
    if (m->ink2) { snprintf(why, cap, "full-weight training does not cover inkling2_loop yet"); return false; }
    if (m->gpu) { snprintf(why, cap, "a GPU-resident model (run --gpu off)"); return false; }
    if (m->lora) { snprintf(why, cap, "an adapter is attached, and full-weight training replaces it"); return false; }
    if (m->gf.n_maps > 1 || !m->gf.map) { snprintf(why, cap, "a split or unmapped GGUF"); return false; }
    if (m->qwen35) { snprintf(why, cap, "recurrent (DeltaNet) layers are not covered yet"); return false; }
    for (int l = 0; l < m->n_layer; l++)
        if (m->layers[l].ffn_gate_inp) {
            snprintf(why, cap, "MoE expert banks are not covered yet");
            return false;
        }
    m->full = calloc((size_t)m->n_layer * LW_SLOTS, sizeof *m->full);
    if (!m->full) { snprintf(why, cap, "out of memory"); return false; }
    const uint8_t *base = m->gf.map;
    int n = 0;
    for (int l = 0; l < m->n_layer; l++)
        for (int k = 0; k < FULL_NSLOTS; k++) {
            gguf_tensor *t = lora_slot_base(m, l, full_slots[k]);
            if (!t) continue;
            struct full_w *f = &m->full[(size_t)l * LW_SLOTS + full_slots[k]];
            const char *bad = NULL;
            if (t->n_dims != 2 || t->scale != 1.0f) bad = "is not a plain 2-D matrix";
            else if (t->type != T_F32)
                bad = "is not f32: full-weight training reads an F32 file (train the float "
                      "file, then quantize the variant with --rewrite --quant)";
            if (bad) {
                snprintf(why, cap, "%s %s", t->name, bad);
                model_full_free(m);
                return false;
            }
            f->t = t;
            f->n_in = (int)t->ne[0];
            f->n_out = (int)t->ne[1];
            size_t ne = (size_t)f->n_in * (size_t)f->n_out;
            f->master = malloc(sizeof(float) * ne);
            f->grad = calloc(ne, sizeof(float));
            if (!f->master || !f->grad) {
                snprintf(why, cap, "out of memory");
                model_full_free(m);
                return false;
            }
            memcpy(f->master, t->data, sizeof(float) * ne);
            f->orig = t->data;
            f->off = (uint64_t)((const uint8_t *)t->data - base);
            t->data = f->master;   // the forward and backward read the master itself
            n++;
        }
    if (!n) {
        snprintf(why, cap, "no dense projection to train");
        model_full_free(m);
        return false;
    }
    return true;
}

int model_full_count(const model_t *m, uint64_t *params) {
    int n = 0;
    uint64_t p = 0;
    for (size_t k = 0; m->full && k < (size_t)m->n_layer * LW_SLOTS; k++) {
        const struct full_w *f = &m->full[k];
        if (!f->master) continue;
        n++;
        p += (uint64_t)f->n_in * (uint64_t)f->n_out;
    }
    if (params) *params = p;
    return n;
}

void model_full_grad_zero(model_t *m) {
    for (size_t k = 0; m->full && k < (size_t)m->n_layer * LW_SLOTS; k++) {
        struct full_w *f = &m->full[k];
        if (f->grad) memset(f->grad, 0, sizeof(float) * (size_t)f->n_in * (size_t)f->n_out);
    }
}

void model_full_grad_scale(model_t *m, float sc) {
    for (size_t k = 0; m->full && k < (size_t)m->n_layer * LW_SLOTS; k++) {
        struct full_w *f = &m->full[k];
        if (!f->grad) continue;
        size_t ne = (size_t)f->n_in * (size_t)f->n_out;
        for (size_t i = 0; i < ne; i++) f->grad[i] *= sc;
    }
}

// each layer's L2 over its sites' gradients, the largest and the mean; false
// when any gradient is not finite
bool model_full_grad_norms(model_t *m, double *max_out, double *mean_out) {
    double mx = 0, sum = 0;
    int nl = 0;
    for (int l = 0; m->full && l < m->n_layer; l++) {
        double ss = 0;
        bool any = false;
        for (int k = 0; k < FULL_NSLOTS; k++) {
            struct full_w *f = &m->full[(size_t)l * LW_SLOTS + full_slots[k]];
            if (!f->grad) continue;
            any = true;
            size_t ne = (size_t)f->n_in * (size_t)f->n_out;
            for (size_t i = 0; i < ne; i++) ss += (double)f->grad[i] * f->grad[i];
        }
        if (!any) continue;
        if (!fp_finite_f64(ss)) return false;
        double nrm = sqrt(ss);
        if (nrm > mx) mx = nrm;
        sum += nrm;
        nl++;
    }
    if (max_out) *max_out = mx;
    if (mean_out) *mean_out = nl ? sum / nl : 0;
    return true;
}

#define FULL_ADAM_CHUNK 65536
typedef struct {
    struct full_w *f;
    size_t n;
    float lr, b1, b2, eps, wd, bc1, bc2;
} fad_job;

static void fad_chunks(void *ctx, int c0, int c1) {
    fad_job *J = ctx;
    struct full_w *f = J->f;
    for (int c = c0; c < c1; c++) {
        size_t i0 = (size_t)c * FULL_ADAM_CHUNK;
        size_t i1 = i0 + FULL_ADAM_CHUNK < J->n ? i0 + FULL_ADAM_CHUNK : J->n;
        adam_buf(f->master + i0, f->grad + i0, f->m1 + i0, f->m2 + i0, i1 - i0,
                 J->lr, J->b1, J->b2, J->eps, J->wd, J->bc1, J->bc2);
    }
}

bool model_full_adam_step(model_t *m, float lr, float beta1, float beta2,
                          float eps, float wd, int step) {
    if (!m->full) return true;
    // every moment allocated before any parameter moves (model_lora_adam_step)
    for (size_t k = 0; k < (size_t)m->n_layer * LW_SLOTS; k++) {
        struct full_w *f = &m->full[k];
        if (!f->master) continue;
        size_t ne = (size_t)f->n_in * (size_t)f->n_out;
        if (!adam_state(&f->m1, ne) || !adam_state(&f->m2, ne)) return false;
    }
    float bc1 = 1.0f - powf(beta1, (float)step);
    float bc2 = 1.0f - powf(beta2, (float)step);
    for (size_t k = 0; k < (size_t)m->n_layer * LW_SLOTS; k++) {
        struct full_w *f = &m->full[k];
        if (!f->master) continue;
        size_t ne = (size_t)f->n_in * (size_t)f->n_out;
        fad_job j = { f, ne, lr, beta1, beta2, eps, wd, bc1, bc2 };
        tpool_run(m->tp, fad_chunks, &j, (int)((ne + FULL_ADAM_CHUNK - 1) / FULL_ADAM_CHUNK));
    }
    return true;
}

const float *model_full_grad(const model_t *m, int layer, int slot, int *n_in, int *n_out) {
    if (!m->full || layer < 0 || layer >= m->n_layer || slot < 0 || slot >= LW_SLOTS) return NULL;
    const struct full_w *f = &m->full[(size_t)layer * LW_SLOTS + slot];
    if (!f->grad) return NULL;
    if (n_in) *n_in = f->n_in;
    if (n_out) *n_out = f->n_out;
    return f->grad;
}

bool model_full_dump(const model_t *m, const char *prefix, const char *full) {
    char path[4096];
    snprintf(path, sizeof path, "%s.norms.json", prefix);
    FILE *f = plat_fopen(path, "w");
    if (!f) return false;
    fprintf(f, "{");
    bool first = true, ok = true;
    for (size_t k = 0; m->full && k < (size_t)m->n_layer * LW_SLOTS; k++) {
        const struct full_w *w = &m->full[k];
        if (!w->grad) continue;
        size_t ne = (size_t)w->n_in * (size_t)w->n_out;
        double ss = 0;
        for (size_t i = 0; i < ne; i++) ss += (double)w->grad[i] * w->grad[i];
        fprintf(f, "%s\"%s\":%.9g", first ? "" : ",", w->t->name, sqrt(ss));
        first = false;
        char key[160];
        snprintf(key, sizeof key, ",%s,", w->t->name);
        char list[4096];
        snprintf(list, sizeof list, ",%s,", full ? full : "");
        if (strstr(list, key)) {
            snprintf(path, sizeof path, "%s.%s.f32", prefix, w->t->name);
            FILE *g = plat_fopen(path, "wb");
            ok = g && fwrite(w->grad, sizeof(float), ne, g) == ne && ok;
            if (g) fclose(g);
        }
    }
    fprintf(f, "}\n");
    return (fclose(f) == 0) && ok;
}

const float *model_full_master(const model_t *m, int layer, int slot) {
    if (!m->full || layer < 0 || layer >= m->n_layer || slot < 0 || slot >= LW_SLOTS) return NULL;
    return m->full[(size_t)layer * LW_SLOTS + slot].master;
}

bool model_full_write(model_t *m, const char *src_path, const char *out_path,
                      char *why, size_t cap) {
    if (!m->full) { snprintf(why, cap, "no full-weight training state"); return false; }
    char tmp[4200];
    bool made = false;
    FILE *in = plat_fopen(src_path, "rb");
    FILE *out = in ? plat_fopen_partial(out_path, "tmp", tmp, sizeof tmp, &made) : NULL;
    if (!in || !out) {
        snprintf(why, cap, "cannot open %s", in ? tmp : src_path);
        if (in) fclose(in);
        return false;
    }
    bool ok = true;
    char *buf = malloc(1 << 20);
    for (size_t r; ok && buf && (r = fread(buf, 1, 1 << 20, in)) > 0;)
        ok = fwrite(buf, 1, r, out) == r;
    ok = ok && buf && !ferror(in);
    free(buf);
    fclose(in);
    for (size_t k = 0; ok && k < (size_t)m->n_layer * LW_SLOTS; k++) {
        struct full_w *f = &m->full[k];
        if (!f->master) continue;
        size_t nbytes = sizeof(float) * (size_t)f->n_in * (size_t)f->n_out;
#ifdef _WIN32
        ok = _fseeki64(out, (__int64)f->off, SEEK_SET) == 0;
#else
        ok = fseeko(out, (off_t)f->off, SEEK_SET) == 0;
#endif
        ok = ok && fwrite(f->master, 1, nbytes, out) == nbytes;
        if (!ok) snprintf(why, cap, "cannot write %s", f->t->name);
    }
    ok = (fclose(out) == 0) && ok;
    if (ok && !plat_replace_file(tmp, out_path)) {
        snprintf(why, cap, "cannot replace %s", out_path);
        ok = false;
    }
    if (!ok && made) plat_remove(tmp);
    return ok;
}

// R8.17: each layer's gradient norm, the L2 over that layer's adapter
// gradients (every slot, A and B), reported as the largest and the mean over
// the layers that carry an adapter: the per-block norms a distillation
// pipeline logs. false when any gradient is not finite (a step from it would
// write NaN into the adapter).
bool model_lora_grad_norms(model_t *m, double *max_out, double *mean_out) {
    double mx = 0.0, sum = 0.0;
    int layers = 0, nl = lora_n_layer(m);
    for (int l = 0; m->lora && l < nl; l++) {
        double ss = 0.0;
        bool any = false;
        for (int s = 0; s < LW_SLOTS; s++)
            for (int w = 0; w < 2; w++) {
                int cnt = 0;
                float *g = model_lora_gradbuf(m, l, s, w, &cnt);
                if (!g) continue;
                any = true;
                for (int i = 0; i < cnt; i++) {
                    if (!fp_finite_f32(g[i])) return false;
                    ss += (double)g[i] * (double)g[i];
                }
            }
        if (!any) continue;
        double nrm = sqrt(ss);
        if (nrm > mx) mx = nrm;
        sum += nrm;
        layers++;
    }
    if (max_out) *max_out = mx;
    if (mean_out) *mean_out = layers ? sum / layers : 0.0;
    return true;
}

// R8.17: the AdamW moments, so a checkpoint resumes the run it came from
// exactly. Per adapted slot, in table order: layer, slot, the A and B element
// counts, then mA, vA, mB, vB as float32 (zeros for a slot whose moments were
// never allocated). The reader checks every count against the attached
// adapter and refuses a sidecar written for another one.
bool model_lora_optim_sync(model_t *m) {
    return !m->lora || lora_opt_from_dev(m);
}

bool model_lora_optim_write(model_t *m, FILE *f) {
    if (!m->lora) return false;
    if (!lora_opt_from_dev(m)) return false;   // R4: the device's moments, when newer
    int nl = lora_n_layer(m);
    for (int l = 0; l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + s];
            int64_t n_in = 0, n_out = 0;
            if (!lw->r || !lora_slot_dims(m, l, s, &n_in, &n_out, NULL, 0)) continue;
            uint32_t h[4] = { (uint32_t)l, (uint32_t)s,
                              (uint32_t)((size_t)lw->r * (size_t)n_in),
                              (uint32_t)((size_t)lw->r * (size_t)n_out) };
            if (fwrite(h, sizeof h, 1, f) != 1) return false;
            const float *bufs[4] = { lw->ma, lw->va, lw->mb, lw->vb };
            for (int k = 0; k < 4; k++) {
                size_t n = k < 2 ? h[2] : h[3];
                if (bufs[k]) {
                    if (fwrite(bufs[k], sizeof(float), n, f) != n) return false;
                } else {
                    float z = 0.0f;
                    for (size_t i = 0; i < n; i++)
                        if (fwrite(&z, sizeof z, 1, f) != 1) return false;
                }
            }
        }
    return true;
}

bool model_lora_optim_read(model_t *m, FILE *f, char *why, size_t cap) {
    if (!m->lora) { snprintf(why, cap, "no adapter attached"); return false; }
    int nl = lora_n_layer(m);
    for (int l = 0; l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + s];
            int64_t n_in = 0, n_out = 0;
            if (!lw->r || !lora_slot_dims(m, l, s, &n_in, &n_out, NULL, 0)) continue;
            size_t na = (size_t)lw->r * (size_t)n_in;
            size_t nb = (size_t)lw->r * (size_t)n_out;
            uint32_t h[4];
            if (fread(h, sizeof h, 1, f) != 1) {
                snprintf(why, cap, "it ends before layer %d's %s", l, lora_slot_name[s]);
                return false;
            }
            if (h[0] != (uint32_t)l || h[1] != (uint32_t)s || h[2] != na || h[3] != nb) {
                snprintf(why, cap, "it was written for another adapter (layer %d %s)",
                         l, lora_slot_name[s]);
                return false;
            }
            if (!adam_state(&lw->ma, na) || !adam_state(&lw->va, na) ||
                !adam_state(&lw->mb, nb) || !adam_state(&lw->vb, nb)) {
                snprintf(why, cap, "out of memory for the moments");
                return false;
            }
            if (fread(lw->ma, sizeof(float), na, f) != na ||
                fread(lw->va, sizeof(float), na, f) != na ||
                fread(lw->mb, sizeof(float), nb, f) != nb ||
                fread(lw->vb, sizeof(float), nb, f) != nb) {
                snprintf(why, cap, "it ends inside layer %d's %s", l, lora_slot_name[s]);
                return false;
            }
        }
    if (fgetc(f) != EOF) {
        snprintf(why, cap, "it has bytes past the last slot");
        return false;
    }
    // R4: these are the run's moments now; a device step takes them up
    m->train_opt_dev = m->train_opt_host_old = false;
    return true;
}

// R8.17: one row's held-out evaluation, forward only (no tape, no update):
// over the transitions the weights keep, the weighted loss (the KL to the
// teacher with one, the cross-entropy without) and two top-1 agreements.
// top1_topk: among the teacher's listed ids, the one the student scores
// highest is the teacher's own first (the pipeline's metric); top1_vocab: the
// student's argmax over the whole vocabulary is it. Without a teacher both
// compare with the next token.
bool model_lora_eval_row(model_t *m, const int32_t *toks, int T,
                         const float *pos_w, const lora_teacher *tch,
                         lora_eval_acc *acc) {
    int V = m->n_vocab;
    fw_rounds rd = {0};
    model_t *dev = t_mv_dev;
    t_mv_dev = m->train_dev ? m : NULL;
    bool ok = true;
    model_rope_for_len(m, T);   // R4.40: the row is one sequence of T tokens
    for (int t = 0; ok && t < T; t++) {
        float *lg = fw_rounds_logits(m, &rd, toks, T, t);
        if (!lg) { ok = false; break; }
        if (t >= T - 1 || (pos_w && pos_w[t] == 0.0f)) continue;
        double w = pos_w ? (double)pos_w[t] : 1.0;
        int vmax = 0;
        for (int j = 1; j < V; j++) if (lg[j] > lg[vmax]) vmax = j;
        int target = toks[t + 1], kbest = target;
        if (tch) {
            const int32_t *ids = tch->ids + (size_t)t * tch->k;
            const float *lp = tch->logp + (size_t)t * tch->k;
            kd_row r;
            if (!kd_row_eval(lg, V, ids, lp, tch->k, &r)) { ok = false; break; }
            acc->loss += w * kd_row_loss(lg, V, ids, lp, tch->k, &r);
            int tbest = 0;
            for (int i = 1; i < tch->k; i++) if (lp[i] > lp[tbest]) tbest = i;
            int sbest = 0;
            for (int i = 1; i < tch->k; i++) if (lg[ids[i]] > lg[ids[sbest]]) sbest = i;
            target = ids[tbest];
            kbest = ids[sbest];
        } else {
            acc->loss += w * (train_row_lse(lg, V) - (double)lg[target]);
            kbest = vmax;
        }
        acc->weight += w < 0 ? -w : w;
        acc->top1_topk += kbest == target;
        acc->top1_vocab += vmax == target;
        acc->positions++;
    }
    fw_rounds_free(&rd);
    if (!lbw_dn_settle(m)) ok = false;
    t_mv_dev = dev;
    return ok;
}


// Adapter GGUF writer — exactly the format model_lora_load reads (v3 header,
// general.type=adapter / adapter.type=lora / adapter.lora.alpha, F32
// blk.N.<proj>.weight.lora_a/_b tensors, 32-byte-aligned data).
static void put_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void put_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void put_str(FILE *f, const char *s) {
    put_u64(f, strlen(s));
    fwrite(s, 1, strlen(s), f);
}

static int install_lora_file(const char *tmp_path, const char *path) {
    const char *inject = getenv("RUNNER_LORA_INSTALL_FAIL");
    if (inject && *inject && strcmp(inject, "0") != 0) return -1;
    return plat_replace_file(tmp_path, path) ? 0 : -1;
}

// The adapter's bytes into f: the header and tensor infos, then each live
// pair's A and B, every section 32-byte aligned. False when the header's
// end cannot be told (the stream's own errors are the caller's to read).
static bool lora_write_gguf(model_t *m, FILE *f) {
    // collect live pairs
    int n_t = 0, nl = lora_n_layer(m);
    for (int l = 0; l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++)
            if (m->lora[(size_t)l * LW_SLOTS + s].r &&
                lora_slot_dims(m, l, s, NULL, NULL, NULL, 0)) n_t += 2;
    put_u32(f, 0x46554747); put_u32(f, 3);
    put_u64(f, (uint64_t)n_t); put_u64(f, 4);
    put_str(f, "general.architecture"); put_u32(f, 8); put_str(f, m->arch);
    put_str(f, "general.type"); put_u32(f, 8); put_str(f, "adapter");
    put_str(f, "adapter.type"); put_u32(f, 8); put_str(f, "lora");
    put_str(f, "adapter.lora.alpha"); put_u32(f, 6);
    fwrite(&m->lora_alpha, 4, 1, f);
    uint64_t off = 0;
    for (int l = 0; l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + s];
            int64_t s_nin = 0, s_nout = 0;
            if (!lw->r || !lora_slot_dims(m, l, s, &s_nin, &s_nout, NULL, 0)) continue;
            uint64_t n_in = (uint64_t)s_nin, n_out = (uint64_t)s_nout;
            char nm[160];
            snprintf(nm, sizeof nm, "blk.%d.%s.weight.lora_a", l,
                     lora_slot_name[s]);
            put_str(f, nm); put_u32(f, 2);
            put_u64(f, n_in); put_u64(f, (uint64_t)lw->r);
            put_u32(f, 0 /*F32*/); put_u64(f, off);
            off = (off + sizeof(float) * (uint64_t)lw->r * n_in + 31)
                  & ~31ull;
            snprintf(nm, sizeof nm, "blk.%d.%s.weight.lora_b", l,
                     lora_slot_name[s]);
            put_str(f, nm); put_u32(f, 2);
            put_u64(f, (uint64_t)lw->r); put_u64(f, n_out);
            put_u32(f, 0); put_u64(f, off);
            off = (off + sizeof(float) * (uint64_t)n_out * lw->r + 31)
                  & ~31ull;
        }
    long hdr_end = ftell(f);
    static const char zeros[32] = {0};
    if (hdr_end >= 0) {
        long pad = (-hdr_end) & 31;
        fwrite(zeros, 1, (size_t)pad, f);
    }
    for (int l = 0; l < nl; l++)
        for (int s = 0; s < LW_SLOTS; s++) {
            struct lora_w *lw = &m->lora[(size_t)l * LW_SLOTS + s];
            int64_t s_nin = 0, s_nout = 0;
            if (!lw->r || !lora_slot_dims(m, l, s, &s_nin, &s_nout, NULL, 0)) continue;
            size_t na = sizeof(float) * (size_t)lw->r * (size_t)s_nin;
            size_t nb = sizeof(float) * (size_t)s_nout * (size_t)lw->r;
            fwrite(lw->a, 1, na, f);
            fwrite(zeros, 1, (size_t)((-(long)na) & 31), f);
            fwrite(lw->b, 1, nb, f);
            fwrite(zeros, 1, (size_t)((-(long)nb) & 31), f);
        }
    return hdr_end >= 0;
}

bool model_lora_save(model_t *m, const char *path) {
    if (!m->lora) return false;
    size_t pn = strlen(path);
    if (pn > SIZE_MAX - 64) {
        fprintf(stderr, "error: adapter path is too long\n");
        return false;
    }
    size_t tmp_cap = pn + 64;
    char *tmp_path = malloc(tmp_cap);
    if (!tmp_path) {
        fprintf(stderr, "error: cannot allocate adapter checkpoint path\n");
        return false;
    }
    bool made = false;
    FILE *f = plat_fopen_partial(path, "partial", tmp_path, tmp_cap, &made);
    if (!f) {
        fprintf(stderr, "error: cannot write %s\n", tmp_path);
        free(tmp_path);
        return false;
    }
    bool ok = lora_write_gguf(m, f) && fflush(f) == 0 && !ferror(f);
    if (fclose(f) != 0) ok = false;
    if (!ok) {
        if (made) plat_remove(tmp_path);
        fprintf(stderr, "error: failed writing adapter %s "
                "(destination left untouched)\n", path);
        free(tmp_path);
        return false;
    }
    if (install_lora_file(tmp_path, path) != 0) {
        if (made) plat_remove(tmp_path);
        fprintf(stderr, "error: wrote %s but could not install it as %s "
                "(destination unchanged)\n", tmp_path, path);
        free(tmp_path);
        return false;
    }
    free(tmp_path);
    return true;
}

// ------------------------------------------------ qwen4exp hyper-connections
// The residual is hc parallel streams per token (m->x_hc, [n][hc*n_embd]).
// hc_mix produces the single-stream input a sub-layer reads (into `out`,
// stride out_stride) and the per-token inject logits (m->hc_inject, [n][hc]);
// hc_combine scatters the sub-layer's output back into every stream.
// Arithmetic per llama.cpp b11433 qwen4exp.cpp build_hc_mix/build_hc_combine:
//   xn    = rmsnorm_per_stream(x) * gamma            (gamma already 1 + w)
//   lo    = silu(W_down . xn / hc)                    [low_rank]
//   gate  = W_up . lo                                 [hc*n_embd]
//   mixed = mean_c( xn_c * sigmoid(gate_c) )          [n_embd]
//   inject = W_inject . xn                            [hc]
//   combine: x_c += 2 * sigmoid(inject_c / hc) * block_out
static void hc_mix(model_t *m, const float *w_norm, const gguf_tensor *w_down,
                   const gguf_tensor *w_up, const gguf_tensor *w_inject,
                   float *out, int out_stride, int n) {
    const int E = m->n_embd, hc = m->hc_count, hcd = hc * E, lr = m->hc_low_rank;
    float *xn   = m->hc_mix_lo;                       // [n][hcd]
    float *lo   = xn + (size_t)n * hcd;               // [n][lr]
    float *gate = lo + (size_t)n * lr;                // [n][hcd]
    for (int b = 0; b < n; b++)
        for (int c = 0; c < hc; c++)
            rmsnorm(xn + (size_t)b * hcd + (size_t)c * E,
                    m->x_hc + (size_t)b * hcd + (size_t)c * E,
                    w_norm + (size_t)c * E, E, m->rms_eps);
    matvec_b(m->tp, lo, lr, w_down, xn, hcd, hcd, lr, NULL, n);
    const float inv_hc = 1.0f / (float)hc;
    const bool dbg = dbg_act_now();
    if (dbg) {
        dbg_stat("hc-streams", -1, m->x_hc + (size_t)(n - 1) * hcd, hcd);
        dbg_stat("hc-xn", -1, xn + (size_t)(n - 1) * hcd, hcd);
        dbg_stat("hc-lo-raw", -1, lo + (size_t)(n - 1) * lr, lr);
    }
    for (size_t i = 0; i < (size_t)n * lr; i++) lo[i] = silu_f(lo[i] * inv_hc);
    matvec_b(m->tp, gate, hcd, w_up, lo, lr, lr, hcd, NULL, n);
    if (dbg) dbg_stat("hc-gate", -1, gate + (size_t)(n - 1) * hcd, hcd);
    for (int b = 0; b < n; b++) {
        float *o = out + (size_t)b * out_stride;
        const float *xb = xn + (size_t)b * hcd, *gb = gate + (size_t)b * hcd;
        for (int i = 0; i < E; i++) {
            float acc = 0.0f;
            for (int c = 0; c < hc; c++) {
                acc += xb[(size_t)c * E + i] * sigmoid_f(gb[(size_t)c * E + i]);
                PM_IN_ORDER(acc);
            }
            o[i] = acc * inv_hc;
        }
    }
    if (w_inject) {
        matvec_b(m->tp, m->hc_inject, hc, w_inject, xn, hcd, hcd, hc, NULL, n);
        if (dbg) dbg_stat("hc-inject", -1, m->hc_inject + (size_t)(n - 1) * hc, hc);
    }
}

static void hc_combine(model_t *m, const float *block_out, int out_stride, int n) {
    const int E = m->n_embd, hc = m->hc_count, hcd = hc * E;
    const float inv_hc = 1.0f / (float)hc;
    for (int b = 0; b < n; b++) {
        const float *o = block_out + (size_t)b * out_stride;
        float *x = m->x_hc + (size_t)b * hcd;
        for (int c = 0; c < hc; c++) {
            float w = 2.0f * sigmoid_f(m->hc_inject[(size_t)b * hc + c] * inv_hc);
            float *xc = x + (size_t)c * E;
            for (int i = 0; i < E; i++) xc[i] += w * o[i];
        }
    }
}

// The head's pre-norm for row b of the last forward, into m->xb. Under
// hyper-connections the output norm IS the final stream mixer (no separate
// output_norm tensor), so it reads row b of the wide residual x_hc; every
// other family norms row b of x. Both the single-row head and the per-row
// spec/score heads go through here, so a row scored from a batch equals the
// same row scored alone.
static void head_norm_row(model_t *m, int b) {
    const int n_embd = m->n_embd;
    if (m->hyper_conn) {
        float *save = m->x_hc;   // hc_mix walks x_hc from row 0
        m->x_hc = save + (size_t)b * m->hc_count * n_embd;
        hc_mix(m, m->hc_head_norm, m->hc_head_down, m->hc_head_up, NULL,
               m->xb, m->xdim, 1);
        m->x_hc = save;
        return;
    }
    xnorm(m, m->xb, m->x + (size_t)b * n_embd, m->out_norm_w,
          m->out_norm_b, n_embd, m->rms_eps);
}

// qwen4exp PLE n-gram block, per llama.cpp b11433 qwen4exp.cpp build_ple and
// llm_graph_input_qwen4exp_ple::set_input. Host side: for token t at
// position p, with its n-1 predecessors (an EOS in the window, or the
// sequence start, resets everything at or before it to EOS), for each
// n-gram order n in 2..ngram:
//   mixed = (t[p]*m[0]) ^ (t[p-1]*m[1]) ^ ... ^ (t[p-n+1]*m[n-1])   (uint64)
//   row(h) = mixed % vocab[h] + offset[h]   for the heads of that order
// The gathered rows [n_heads * head_dim] feed key (into every stream) and
// value (one stream); grouped norms; a signed-sqrt sigmoid gate from the
// per-stream dot of key and the normed residual; a dilated depthwise causal
// conv over the gated value; SiLU; both added into the residual.
static void ple4_rows(const model_t *m, int32_t tok, int pos, int32_t *rows) {
    const int ng = m->ple4_ngram, per = m->ple4_heads_per_gram;
    int64_t ctx[8];
    ctx[0] = tok;
    bool cut = false;
    for (int sidx = 1; sidx < ng; sidx++) {
        int32_t t = -1;
        if (!cut && pos - sidx >= 0) t = m->ple4_prev[pos - sidx];
        cut = cut || t < 0 || t == m->ple4_eos;
        ctx[sidx] = cut ? m->ple4_eos : t;
    }
    for (int nn = 2; nn <= ng; nn++) {
        uint64_t mixed = (uint64_t)ctx[0] * m->ple4_mult[0];
        for (int j = 1; j < nn; j++) mixed ^= (uint64_t)ctx[j] * m->ple4_mult[j];
        int base = (nn - 2) * per;
        for (int gidx = 0; gidx < per; gidx++) {
            int h = base + gidx;
            rows[h] = (int32_t)(mixed % m->ple4_vocab[h] + m->ple4_off[h]);
        }
    }
}

static void ple4_block(model_t *m, const layer_t *ly, const int32_t *tokens,
                       int n, int pos) {
    const int E = m->n_embd, hc = m->hc_count, hcd = hc * E;
    const int H = m->ple4_n_heads, D = m->ple4_head_dim, ed = H * D;
    const int K = m->ple4_conv_kernel, dil = m->ple4_ngram, hist = (K - 1) * dil;
    // 1. gather
    for (int b = 0; b < n; b++) {
        m->ple4_prev[pos + b] = tokens[b];
        int32_t rows[64];
        ple4_rows(m, tokens[b], pos + b, rows);
        size_t ers = ggml_row_size(m->ple4_table->type, D);
        for (int h = 0; h < H; h++) {
            float *row = m->ple4_emb + (size_t)b * ed + (size_t)h * D;
            dequant_row(m->ple4_table->type,
                        (const uint8_t *)m->ple4_table->data + (size_t)rows[h] * ers, row, D);
            if (m->ple4_table->scale != 1.0f)
                for (int j = 0; j < D; j++) row[j] *= m->ple4_table->scale;
        }
    }
    float *key   = m->ple4_tmp;                          // [n][hcd]
    float *query = key + (size_t)n * hcd;                // [n][hcd]
    float *gated = query + (size_t)n * hcd;              // [n][hcd]
    float *value = gated + (size_t)n * hcd;              // [n][E]
    float *gate  = value + (size_t)n * E;                // [n][hc]
    // 2. projections and grouped norms
    matvec_b(m->tp, key, hcd, ly->ple4_key, m->ple4_emb, ed, ed, hcd, NULL, n);
    matvec_b(m->tp, value, E, ly->ple4_value, m->ple4_emb, ed, ed, E, NULL, n);
    for (int b = 0; b < n; b++)
        for (int c = 0; c < hc; c++) {
            rmsnorm(key + (size_t)b * hcd + (size_t)c * E, key + (size_t)b * hcd + (size_t)c * E,
                    ly->ple4_norm_key + (size_t)c * E, E, m->rms_eps);
            rmsnorm(query + (size_t)b * hcd + (size_t)c * E, m->x_hc + (size_t)b * hcd + (size_t)c * E,
                    ly->ple4_norm_query + (size_t)c * E, E, m->rms_eps);
        }
    // 3. per-stream gate: signed sqrt of the scaled dot, then sigmoid
    const float inv_sqrt_e = 1.0f / sqrtf((float)E);
    for (int b = 0; b < n; b++)
        for (int c = 0; c < hc; c++) {
            const float *k = key + (size_t)b * hcd + (size_t)c * E;
            const float *q = query + (size_t)b * hcd + (size_t)c * E;
            float dot = 0.0f;
            for (int i = 0; i < E; i++) dot += k[i] * q[i];
            dot *= inv_sqrt_e;
            float mag = sqrtf(fabsf(dot) < 1e-6f ? 1e-6f : fabsf(dot));
            float sgn = dot > 0 ? 1.0f : dot < 0 ? -1.0f : 0.0f;
            gate[(size_t)b * hc + c] = sigmoid_f(sgn * mag);
        }
    // 4. gated value broadcast across the streams, then the conv norm
    for (int b = 0; b < n; b++)
        for (int c = 0; c < hc; c++) {
            float g = gate[(size_t)b * hc + c];
            float *dst = gated + (size_t)b * hcd + (size_t)c * E;
            const float *v = value + (size_t)b * E;
            for (int i = 0; i < E; i++) dst[i] = v[i] * g;
        }
    // normalized goes into the conv history at rows [hist .. hist+n)
    float *histbuf = m->ple4_conv_hist;                  // [(hist + B)][hcd]
    for (int b = 0; b < n; b++)
        for (int c = 0; c < hc; c++)
            rmsnorm(histbuf + (size_t)(hist + b) * hcd + (size_t)c * E,
                    gated + (size_t)b * hcd + (size_t)c * E,
                    ly->ple4_norm_conv + (size_t)c * E, E, m->rms_eps);
    // 5. dilated depthwise causal conv: out[c,t] = sum_k w[k,c] * x[c, t - (K-1-k)*dil]
    //    tap k is column k of the [K, hcd] kernel, one weight per channel
    const float *wk = ly->ple4_conv_w;                   // [hcd][K], dequantized at load
    for (int b = 0; b < n; b++) {
        float *dst = key + (size_t)b * hcd;              // reuse key as conv out
        for (int ch = 0; ch < hcd; ch++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) {
                int t = hist + b - (K - 1 - k) * dil;
                acc += wk[(size_t)ch * K + k] * histbuf[(size_t)t * hcd + ch];
            }
            dst[ch] = silu_f(acc);
        }
    }
    // 6. residual += gated + conv_out
    for (int b = 0; b < n; b++) {
        float *x = m->x_hc + (size_t)b * hcd;
        const float *g = gated + (size_t)b * hcd, *co = key + (size_t)b * hcd;
        for (int i = 0; i < hcd; i++) x[i] += g[i] + co[i];
    }
    // a keep-forward (speculative verify) keeps the pre-slide window so the
    // state after any of its rows can be restored (model_recurrent_restore_row)
    m->ple4_keep_n = 0;
    if (m->spec_want_all >= n && n <= m->spec_batch) {
        if (!m->ple4_hist_keep)
            m->ple4_hist_keep = malloc(sizeof(float) * (size_t)(hist + m->spec_batch) * hcd);
        if (m->ple4_hist_keep) {
            memcpy(m->ple4_hist_keep, histbuf, sizeof(float) * (size_t)(hist + n) * hcd);
            m->ple4_keep_n = n;
        }
    }
    // 7. slide the history: the last `hist` rows of (history + this batch)
    //    become the next call's history
    memmove(histbuf, histbuf + (size_t)n * hcd, sizeof(float) * (size_t)hist * hcd);
}

// One block's facts for a forward over n rows at positions pos..pos+n-1,
// resolved once and read by every stage of forward_layer().
typedef struct {
    layer_t *ly;
    int      l, n, pos, dbg;
    int      n_embd, xdim;
    bool     local;           // a sliding-window layer
    int      hd, n_kv, q_dim, kv_dim;
    float    scale;
    // gemma4 E-series shared-KV layers project Q as usual but compute no
    // K/V at all: they attend over the cache an earlier layer already
    // filled (kc_l/vc_l resolve to that layer's rows). Their wk/wv are
    // never read: the current exports do not ship them at all (the loader
    // binds them optionally on these layers, so both are NULL), and an older
    // full-form file's copies are bound and then simply ignored.
    bool     owns_kv;
    uint8_t *kc_l, *vc_l;
    size_t   k_row_b, v_row_b;
    double   dt_t0;           // RUNNER_DEBUG_TIME's stage clock
} fwd_layer;

static void fwd_layer_facts(model_t *m, int l, int n, int pos, int dbg,
                            fwd_layer *c) {
    c->ly      = &m->layers[l];
    c->l = l; c->n = n; c->pos = pos; c->dbg = dbg;
    c->n_embd  = m->n_embd;
    c->xdim    = m->xdim;
    c->local   = model_is_swa(m, l);
    c->hd      = model_head_dim(m, l);
    c->n_kv    = model_n_head_kv(m, l);
    c->q_dim   = model_q_dim(m, l);
    c->kv_dim  = model_kv_dim(m, l);
    c->scale   = model_attn_scale(m, l);
    c->owns_kv = model_kv_owner(m, l) == l;
    c->kc_l    = (uint8_t *)m->kcache + model_k_byte_off(m, l);
    c->vc_l    = (uint8_t *)m->vcache + model_v_byte_off(m, l);
    c->k_row_b = model_k_row_bytes(m, l);
    c->v_row_b = model_v_row_bytes(m, l);
}

// ---- forward_layer's diagnostics and tape, each behind one call that
// reads the stream without changing what the stages compute

static void fwd_tape_record(model_t *m, int l, int n, int pos) {
    // adaptation D3 tape: record the residual stream entering each layer,
    // every row of the forward (a solo step or a verify round of the taped
    // forward); the backward pass recomputes everything else from these
    // checkpoints plus the KV cache
    if (!m->tape || l >= m->n_layer) return;
    for (int b = 0; b < n && pos + b < m->tape_T; b++)
        memcpy(m->tape + ((size_t)l * m->tape_T + pos + b) * m->n_embd,
               m->x + (size_t)b * m->n_embd, sizeof(float) * (size_t)m->n_embd);
}

// RUNNER_LAYER_SIM: the layer's input rows, per thread. layer_sim_begin and
// layer_sim_end run on the thread driving that forward, and two slots
// forwarding at once shared one buffer and overwrote each other's rows.
static _Thread_local float *sim_snap;
static _Thread_local size_t sim_cap;

// RUNNER_LAYER_SIM=1: per-layer input/output cosine over the residual
// stream (ShortGPT-style block influence is 1 - cos). Diagnostic in
// the RUNNER_ACT family: measurement the depth-prune planning needs,
// printed per forward, aggregated by whoever is reading stderr.
static bool layer_sim_begin(model_t *m, int n) {
    const int n_embd = m->n_embd;
    bool sim = getenv("RUNNER_LAYER_SIM") != NULL;
    if (sim) {
        size_t need = (size_t)n * n_embd;
        if (need > sim_cap) {
            free(sim_snap);
            sim_snap = malloc(sizeof(float) * need);
            sim_cap = sim_snap ? need : 0;
        }
        if (sim_snap)
            memcpy(sim_snap, m->x, sizeof(float) * (size_t)n * n_embd);
        else
            sim = false;
    }
    return sim;
}

static void layer_sim_end(const model_t *m, int l, int n) {
    const int n_embd = m->n_embd;
    double cs = 0;
    for (int b = 0; b < n; b++) {
        const float *pre = sim_snap + (size_t)b * n_embd;
        const float *post = m->x + (size_t)b * n_embd;
        double dp = 0, na = 0, nb2 = 0;
        for (int i = 0; i < n_embd; i++) {
            dp += (double)pre[i] * post[i];
            na += (double)pre[i] * pre[i];
            nb2 += (double)post[i] * post[i];
        }
        if (na > 0 && nb2 > 0) cs += dp / (sqrt(na) * sqrt(nb2));
    }
    fprintf(stderr, "LAYERSIM l=%d n=%d cos=%.6f\n", l, n, cs / n);
}

static void trace_layer_cfg(model_t *m, const fwd_layer *c) {
    const layer_t *ly = c->ly;
    const int l = c->l, n = c->n, n_embd = c->n_embd, xdim = c->xdim;
    const int hd = c->hd, n_kv = c->n_kv, q_dim = c->q_dim, kv_dim = c->kv_dim;
    const bool local = c->local;
    const float scale = c->scale;
    fprintf(stderr, "ACT L%-3d cfg swa=%d hd=%d n_kv=%d q_dim=%d kv_dim=%d "
            "scale=%.5f out_scale=%.6f wv=%d qn=%d kn=%d pan=%d pfn=%d "
            "anorm[absmax]=", l, (int)local, hd, n_kv, q_dim, kv_dim, scale,
            ly->out_scale, ly->wv != NULL, ly->qnorm_w != NULL,
            ly->knorm_w != NULL, ly->post_attn_norm_w != NULL,
            ly->post_ffn_norm_w != NULL);
    float a = 0;
    for (int i = 0; ly->attn_norm_w && i < n_embd; i++) {
        float t = ly->attn_norm_w[i] < 0 ? -ly->attn_norm_w[i] : ly->attn_norm_w[i];
        if (t > a) a = t;
    }
    fprintf(stderr, "%.4g\n", a);
    dbg_stat("post-attn-norm", l, m->xb + (size_t)(n - 1) * xdim, n_embd);
}

// ---- forward_layer's stages

// The mixer's input: the attention norm, or on hyper-connections the PLE
// block and the stream mix.
NUM_STAGE void layer_mixer_input(model_t *m, fwd_layer *c) {
    const layer_t *ly = c->ly;
    const int n = c->n, pos = c->pos, n_embd = c->n_embd, xdim = c->xdim;
    if (m->hyper_conn) {
        // qwen4exp: the PLE block folds its n-gram rows into the wide
        // residual first, then the first mixer replaces the pre-norm
        if (ly->ple4) ple4_block(m, ly, m->fwd_tokens, n, pos);
        DT_MARK_AT(c->dt_t0, DT_PLE);
        hc_mix(m, ly->hc_attn_norm, ly->hc_attn_down, ly->hc_attn_up,
               ly->hc_attn_inject, m->xb, xdim, n);
        DT_MARK_AT(c->dt_t0, DT_MIX);
    } else if (m->post_norm_only) {
        // olmo2: the attention reads the residual itself (a NULL weight in xnorm is the weightless norm, not none)
        for (int b = 0; b < n; b++)
            memcpy(m->xb + (size_t)b * xdim, m->x + (size_t)b * n_embd, sizeof(float) * (size_t)n_embd);
        DT_MARK_AT(c->dt_t0, DT_MIX);
    } else {
        for (int b = 0; b < n; b++)
            xnorm(m, m->xb + (size_t)b * xdim, m->x + (size_t)b * n_embd,
                  ly->attn_norm_w, ly->attn_norm_b, n_embd, m->rms_eps);
        DT_MARK_AT(c->dt_t0, DT_MIX);
    }
    if (c->dbg) trace_layer_cfg(m, c);
}

NUM_STAGE void layer_recurrent(model_t *m, fwd_layer *c) {
    layer_t *ly = c->ly;
    const int l = c->l, n = c->n, xdim = c->xdim;
    if (m->granite_hybrid || m->nemotron_h)
                           mamba2_ssd_step(m, ly, l, n, xdim);
    else if (m->lfm2)      lfm2_shortconv(m, ly, l, n, xdim);
    else                   qwen35_linear(m, ly, l, n, xdim);
    DT_MARK_AT(c->dt_t0, DT_RECUR);
}

// deepseek2: Q, K and V for every row in the naive multi-head latent
// attention, laid out [pe | nope] (Q, K) and [v | 0] (V) in head_dim-wide
// heads (bind_meta_deepseek2). Adapters are refused on this path.
NUM_STAGE void mla_project(model_t *m, const fwd_layer *c) {
    const layer_t *ly = c->ly;
    const int l = c->l, n = c->n, n_embd = c->n_embd, xdim = c->xdim;
    const int hd = c->hd, q_dim = c->q_dim, kv_dim = c->kv_dim;
    const int H = m->n_head, r = m->mla_kv_lora, rd = m->rope_dim, nope = hd - rd;
    // kv_b's width from the publisher's head (mla_qk), as runtime_buffers
    // sizes the scratch: in the absorbed form hd is kv_lora + rope (576), and
    // a width from it put qa and qr past the scratch's end (R4.4.5)
    const int vd = m->mla_v_dim, kvb = H * (m->mla_qk - rd + vd), ql = m->mla_q_lora;
    float *kva = m->mla_scratch;                    // [n][r + rd]
    float *lat = kva + (size_t)n * (r + rd);        // [n][r]
    float *kvo = lat + (size_t)n * r;               // [n][kvb]
    float *qa  = kvo + (size_t)n * kvb;             // [n][ql]
    if (m->mla_absorb) {
        // hd here is kv_lora + rope_dim (576); the publisher's head is mla_qk
        const int qk = m->mla_qk, qn = qk - rd, kvw = qn + vd, qdr = H * qk;
        float *qr = qa + (size_t)n * ql;            // [n][H * qk], the raw Q
        if (ql > 0) {
            matvec_b(m->tp, qa, ql, ly->wq_a, m->xb, xdim, n_embd, ql, NULL, n);
            for (int b = 0; b < n; b++)
                rmsnorm(qa + (size_t)b * ql, qa + (size_t)b * ql, ly->q_a_norm_w, ql, m->rms_eps);
            matvec_b(m->tp, qr, qdr, ly->wq, qa, ql, ql, qdr, NULL, n);
        } else
            matvec_b(m->tp, qr, qdr, ly->wq, m->xb, xdim, n_embd, qdr, NULL, n);
        matvec_b(m->tp, kva, r + rd, ly->wkv_a, m->xb, xdim, n_embd, r + rd, NULL, n);
        for (int b = 0; b < n; b++) {
            rmsnorm(lat + (size_t)b * r, kva + (size_t)b * (r + rd), ly->kv_a_norm_w, r, m->rms_eps);
            for (int h = 0; h < H; h++) {
                const float *src = qr + (size_t)b * qdr + (size_t)h * qk;
                float *dst = m->q + (size_t)b * q_dim + (size_t)h * hd;
                memcpy(dst, src + qn, sizeof(float) * rd);
                float *qab = dst + rd;              // k_b^T q_nope: kv_b's k-rows weighted
                memset(qab, 0, sizeof(float) * r);
                for (int d = 0; d < qn; d++) {
                    const float sd = src[d];
                    const float *row = ly->mla_kvb + ((size_t)h * kvw + d) * r;
                    for (int j = 0; j < r; j++) qab[j] += sd * row[j];
                }
            }
            float *k = m->k_tmp + (size_t)b * kv_dim;   // one KV head
            memcpy(k, kva + (size_t)b * (r + rd) + r, sizeof(float) * rd);
            memcpy(k + rd, lat + (size_t)b * r, sizeof(float) * r);
            memcpy(m->v_tmp + (size_t)b * kv_dim, k, sizeof(float) * kv_dim);
        }
        if (c->dbg) {
            dbg_stat("q-raw", l, m->q + (size_t)(n - 1) * q_dim, q_dim);
            dbg_stat("k-raw", l, m->k_tmp + (size_t)(n - 1) * kv_dim, kv_dim);
        }
        return;
    }
    // Q in the publisher's per-head order [nope | pe], into k_tmp first
    // (kv_dim == q_dim here: every head owns its K)
    if (ql > 0) {
        matvec_b(m->tp, qa, ql, ly->wq_a, m->xb, xdim, n_embd, ql, NULL, n);
        for (int b = 0; b < n; b++)
            rmsnorm(qa + (size_t)b * ql, qa + (size_t)b * ql, ly->q_a_norm_w, ql, m->rms_eps);
        matvec_b(m->tp, m->k_tmp, kv_dim, ly->wq, qa, ql, ql, q_dim, NULL, n);
    } else
        matvec_b(m->tp, m->k_tmp, kv_dim, ly->wq, m->xb, xdim, n_embd, q_dim, NULL, n);
    for (int b = 0; b < n; b++)
        for (int h = 0; h < H; h++) {
            const float *src = m->k_tmp + (size_t)b * kv_dim + (size_t)h * hd;
            float *dst = m->q + (size_t)b * q_dim + (size_t)h * hd;
            memcpy(dst, src + nope, sizeof(float) * rd);
            memcpy(dst + rd, src, sizeof(float) * nope);
        }
    // the latent and the shared rope key, the latent normed, then per head
    // [k_nope | v] from kv_b
    matvec_b(m->tp, kva, r + rd, ly->wkv_a, m->xb, xdim, n_embd, r + rd, NULL, n);
    for (int b = 0; b < n; b++)
        rmsnorm(lat + (size_t)b * r, kva + (size_t)b * (r + rd), ly->kv_a_norm_w, r, m->rms_eps);
    matvec_b(m->tp, kvo, kvb, ly->wkv_b, lat, r, r, kvb, NULL, n);
    for (int b = 0; b < n; b++) {
        const float *pe = kva + (size_t)b * (r + rd) + r;
        for (int h = 0; h < H; h++) {
            const float *kv = kvo + (size_t)b * kvb + (size_t)h * (nope + vd);
            float *k = m->k_tmp + (size_t)b * kv_dim + (size_t)h * hd;
            float *v = m->v_tmp + (size_t)b * kv_dim + (size_t)h * hd;
            memcpy(k, pe, sizeof(float) * rd);
            memcpy(k + rd, kv, sizeof(float) * nope);
            memcpy(v, kv + nope, sizeof(float) * vd);
            memset(v + vd, 0, sizeof(float) * (hd - vd));
        }
    }
    if (c->dbg) {
        dbg_stat("q-raw", l, m->q + (size_t)(n - 1) * q_dim, q_dim);
        dbg_stat("k-raw", l, m->k_tmp + (size_t)(n - 1) * kv_dim, kv_dim);
        dbg_stat("v-raw", l, m->v_tmp + (size_t)(n - 1) * kv_dim, kv_dim);
    }
}

// Q (and the output gate), K and V for every row, with their adapter deltas.
NUM_STAGE void attn_project(model_t *m, const fwd_layer *c) {
    if (m->deepseek2) { mla_project(m, c); return; }
    const layer_t *ly = c->ly;
    const int l = c->l, n = c->n, n_embd = c->n_embd, xdim = c->xdim;
    const int hd = c->hd, q_dim = c->q_dim, kv_dim = c->kv_dim;
    const bool owns_kv = c->owns_kv;
    const int dbg = c->dbg;
    if (m->qwen35) {
        matvec_b(m->tp, m->ssm_qkv, 2 * q_dim, ly->wq,
                 m->xb, xdim, n_embd, 2 * q_dim, ly->bq, n);
        // Q and the output gate share this projection, interleaved per
        // head; its adapter spans the whole output, as attn_q's rows do,
        // and lands before the split
        LORA_HOOK(LW_Q, m->ssm_qkv, 2 * q_dim, m->xb, xdim, n_embd, 2 * q_dim, n);
        for (int b = 0; b < n; b++)
            for (int h = 0; h < m->n_head; h++) {
                memcpy(m->q + (size_t)b * q_dim + h * hd,
                       m->ssm_qkv + (size_t)b * 2 * q_dim + h * 2 * hd,
                       sizeof(float) * hd);
                memcpy(m->q_gate + (size_t)b * q_dim + h * hd,
                       m->ssm_qkv + (size_t)b * 2 * q_dim + h * 2 * hd + hd,
                       sizeof(float) * hd);
            }
    }
    if (!m->qwen35) {
        // Q, the afmoe output gate (projected from the SAME normed input as
        // Q, consumed after attn_heads by the shared q_gate multiply below),
        // K and V: one dispatch. The LoRA deltas follow, each on its own
        // output, as they did after each projection.
        mv_part qkv[MV_MAX_PARTS];
        int np = 0;
        qkv[np++] = (mv_part){ m->q, q_dim, ly->wq, q_dim, ly->bq };
        if (m->attn_out_gate && ly->wq_gate)
            qkv[np++] = (mv_part){ m->q_gate, q_dim, ly->wq_gate,
                                   m->attn_gate_heads ? m->n_head : q_dim, NULL };
        if (owns_kv) {
            qkv[np++] = (mv_part){ m->k_tmp, kv_dim, ly->wk, kv_dim, ly->bk };
            if (ly->wv)
                qkv[np++] = (mv_part){ m->v_tmp, kv_dim, ly->wv, kv_dim, ly->bv };
        }
        matvec_b_parts(m->tp, qkv, np, m->xb, xdim, n_embd, n);
        LORA_HOOK(LW_Q, m->q, q_dim, m->xb, xdim, n_embd, q_dim, n);
    }
    if (owns_kv) {
        if (m->qwen35)
            matvec_b(m->tp, m->k_tmp, kv_dim, ly->wk, m->xb, xdim, n_embd, kv_dim, ly->bk, n);
        LORA_HOOK(LW_K, m->k_tmp, kv_dim, m->xb, xdim, n_embd, kv_dim, n);
        if (ly->wv) {
            if (m->qwen35)
                matvec_b(m->tp, m->v_tmp, kv_dim, ly->wv, m->xb, xdim, n_embd, kv_dim, ly->bv, n);
            LORA_HOOK(LW_V, m->v_tmp, kv_dim, m->xb, xdim, n_embd, kv_dim, n);
        } else
            // gemma4 global layers have no V projection: V is the raw K
            memcpy(m->v_tmp, m->k_tmp, sizeof(float) * (size_t)n * kv_dim);
    }
    if (dbg) {
        dbg_stat("q-raw", l, m->q + (size_t)(n - 1) * q_dim, q_dim);
        if (owns_kv) {
            dbg_stat("k-raw", l, m->k_tmp + (size_t)(n - 1) * kv_dim, kv_dim);
            dbg_stat("v-raw", l, m->v_tmp + (size_t)(n - 1) * kv_dim, kv_dim);
        } else {
            fprintf(stderr, "ACT L%-3d shared-kv src=%d\n", l, model_kv_owner(m, l));
        }
    }
}

// Per row: Q's norm and rotation (or the NoPE temperature), then on a layer
// that owns its KV, K and V normed, rotated and stored in the cache.
NUM_STAGE void attn_rope_store(model_t *m, const fwd_layer *c) {
    const layer_t *ly = c->ly;
    const int l = c->l, n = c->n, pos = c->pos;
    const int hd = c->hd, n_kv = c->n_kv, q_dim = c->q_dim, kv_dim = c->kv_dim;
    const bool owns_kv = c->owns_kv;
    const int dbg = c->dbg;
    uint8_t *kc_l = c->kc_l, *vc_l = c->vc_l;
    const size_t k_row_b = c->k_row_b, v_row_b = c->v_row_b;
    // olmo2's QK norms are one group over the whole projection (qk_norm with one head of q_dim / kv_dim), the
    // others one per head
    const int qn_groups = m->qk_norm_full ? 1 : m->n_head, qn_width = m->qk_norm_full ? q_dim : hd;
    const int kn_groups = m->qk_norm_full ? 1 : n_kv, kn_width = m->qk_norm_full ? kv_dim : hd;
    for (int b = 0; b < n; b++) {
        if (ly->qnorm_w)
            qk_norm(m->q + (size_t)b * q_dim, ly->qnorm_w, qn_groups,
                    qn_width, m->rms_eps);
        if (model_layer_ropes(m, l))
            rope_apply(m, m->q + (size_t)b * q_dim, m->n_head, pos + b, l);
        if (model_temp_applies(m, l)) {
            // the attention temperature: llama 4 scales Q on the layers that
            // skipped rope (and only there), mistral3 on every layer after
            // its rotation (model_temp_applies)
            float ts = model_attn_temp(m, pos + b);
            if (ts != 1.0f)
                for (int i = 0; i < q_dim; i++)
                    m->q[(size_t)b * q_dim + i] *= ts;
        }
        if (!owns_kv) continue;
        if (m->v_rmsnorm)
            // gemma4: weightless per-head RMS norm on V (pre-K-norm values)
            qk_norm(m->v_tmp + (size_t)b * kv_dim, NULL, n_kv, hd, m->rms_eps);
        if (ly->knorm_w)
            qk_norm(m->k_tmp + (size_t)b * kv_dim, ly->knorm_w, kn_groups,
                    kn_width, m->rms_eps);
        if (model_layer_ropes(m, l))
            rope_apply(m, m->k_tmp + (size_t)b * kv_dim, n_kv, pos + b, l);
        size_t slot = (size_t)model_kv_row_at(m, l, pos + b);
        uint8_t *kc = kc_l + slot * k_row_b;
        uint8_t *vc = vc_l + slot * v_row_b;
        int kk = model_kv_kind_k(m), vk = model_kv_kind_v(m);
        const float *ksrc = m->k_tmp + (size_t)b * kv_dim;
        const float *vsrc = m->v_tmp + (size_t)b * kv_dim;
        if (m->kv_tap && pos + b < m->kv_tap->n_pos) {   // R6.161.1: the floats the quantiser reads
            float *t = m->kv_tap->buf + (((size_t)l * m->kv_tap->n_pos + (size_t)(pos + b)) * 2) * m->kv_tap->stride;
            memcpy(t, ksrc, sizeof(float) * (size_t)kv_dim);
            memcpy(t + m->kv_tap->stride, model_kv_v_shared(m) ? ksrc : vsrc, sizeof(float) * (size_t)kv_dim);
        }
        if (kk == 3)      memcpy(kc, ksrc, sizeof(float) * (size_t)kv_dim);
        else if (kk == 2) fp4_quant_row(ksrc, kc, kv_dim);
        else if (kk == 1) q8_quant_row(ksrc, kc, kv_dim);
        else for (int i = 0; i < kv_dim; i++) ((f16_t *)kc)[i] = f32_to_f16(ksrc[i]);
        if (m->kv_tap && m->kv_tap->hook) m->kv_tap->hook(m->kv_tap->ctx, l, pos + b, 0, kc, ksrc, kv_dim);
        if (model_kv_v_shared(m)) continue;   // V is the row K's store just wrote
        if (vk == 3)      memcpy(vc, vsrc, sizeof(float) * (size_t)kv_dim);
        else if (vk == 2) fp4_quant_row(vsrc, vc, kv_dim);
        else if (vk == 1) q8_quant_row(vsrc, vc, kv_dim);
        else for (int i = 0; i < kv_dim; i++) ((f16_t *)vc)[i] = f32_to_f16(vsrc[i]);
        if (m->kv_tap && m->kv_tap->hook) m->kv_tap->hook(m->kv_tap->ctx, l, pos + b, 1, vc, vsrc, kv_dim);
    }
    if (dbg && owns_kv) {
        dbg_stat("q-post-rope", l, m->q + (size_t)(n - 1) * q_dim, q_dim);
        dbg_stat("k-post-rope", l, m->k_tmp + (size_t)(n - 1) * kv_dim, kv_dim);
        dbg_stat("v-post-norm", l, m->v_tmp + (size_t)(n - 1) * kv_dim, kv_dim);
        int kk = model_kv_kind_k(m), vk = model_kv_kind_v(m);
        if (kk == 0 || vk == 0) {
            size_t dslot = (size_t)model_kv_row_at(m, l, pos + n - 1);
            if (kk == 0)
                dbg_stat_f16("k-cached", l,
                    (const f16_t *)(kc_l + dslot * k_row_b), kv_dim);
            if (vk == 0)
                dbg_stat_f16("v-cached", l,
                    (const f16_t *)(vc_l + dslot * v_row_b), kv_dim);
        }
    }
}

// ---- R22.11: QSA, the Qwen4 sparse attention's selection on the CPU route --
// The publisher's indexer (transformers, Qwen4MoeTextQSAIndexer and
// select_compression_indices), on one sequence:
//   q    = index q_proj(x), per head (qwen4_index_heads of qwen4_index_dim)
//          RMS-normed, then rotated at the row's position (the attention's own
//          partial rotary; text positions put all three M-RoPE sections at one
//          position, so the sections are the plain rotation)
//   k    = index k_proj(x), one head, kept RAW for every position
//   key  = group g of qsa_ratio positions, once complete: the mean of its raw
//          keys, RMS-normed, rotated at the group's FIRST position
//   s(g) = sum over heads of relu(q_h . key_g) / sqrt(dim), for every complete
//          group g < (p + 1) / ratio
// A row attends the budget / ratio highest-scoring complete groups and every
// position of its own incomplete group (the tail, outside the budget). With
// no more complete groups than that, the selection is every group and the row
// attends its whole causal span.
//
// Ties: the publisher ranks with torch.topk, whose order among equal scores
// is not specified. Runner's rule is the lower group index: among groups equal
// to the cut's score, the lowest indices are kept. The router's rule is the
// same in its own domain (moe_route: the float32 softmax probabilities, the
// lower expert index). A tie at the cut is rare (two in 39,410 cuts, R22's
// census) and is where the publisher's choice and this one can part.
typedef struct { model_t *m; const fwd_layer *c; int slot; } qsa_job;

// Rows [b0, b1): each sparse row's scores, its selection (qsa_keep) and the
// gap at its cut (qsa_gap); a dense row is marked so (qsa_masked 0).
static void qsa_select_rows(void *ctx, int b0, int b1) {
    qsa_job *qj = ctx;
    model_t *m = qj->m;
    const int H = m->qwen4_index_heads, D = m->qwen4_index_dim, R = m->qsa_ratio;
    const int gb = m->qsa_budget / R, G = m->qsa_groups;
    const float *keys = m->qsa_kgrp + (size_t)qj->slot * (size_t)G * (size_t)D;
    for (int b = b0; b < b1; b++) {
        int p = qj->c->pos + b, cg = (p + 1) / R;
        m->qsa_masked[b] = cg > gb;
        if (cg <= gb) continue;
        float *sc = m->qsa_score + (size_t)b * 2 * (size_t)G;
        // the canonical scores and selection (R22.11 PR 3b): one copy, a strict object, the same bits on every build
        m->qsa_gap[b] = qsa_select_row(m->qsa_q + (size_t)b * (size_t)(H * D), keys, H, D, cg, gb,
                                       sc, sc + G, m->qsa_keep + (size_t)b * (size_t)G);
    }
}

bool model_qsa_replay_on(void) { return qsa_replay_on(); }
bool model_qsa_trace_on(void) { return qsa_trace_on(); }
void model_qsa_trace_key(int l, int g, const float *k, int D) { qsa_trace_key(l, g, k, D); }

void model_qsa_replay_and_trace(const model_t *m, int l, int pos, int n,
                                bool live, int keep_stride, int sc_stride,
                                const uint8_t *masked, uint8_t *keep_base,
                                const float *sc_base, const float *gap,
                                const float *cut_in, const float *q_base,
                                bool *any_imposed) {
    const int R = m->qsa_ratio, gb = m->qsa_budget / R;
    // the replay pins the trunk's layers to a reference's traces; the publisher ships no MTP forward, so there is
    // no reference for the head's block, and its selection is always its own (R22.15)
    const bool replay = live && l < m->n_layer && qsa_replay_on();
    const bool trace = qsa_trace_on();
    if (any_imposed) *any_imposed = false;
    if (!replay && !trace) return;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)gb);
    float *work = keep_stride > 0 ? malloc(sizeof(float) * (size_t)keep_stride) : NULL;
    if (!ids || (keep_stride > 0 && !work)) {
        fprintf(stderr, "error: out of memory in the QSA trace\n");
        exit(1);
    }
    const size_t qdim = (size_t)m->qwen4_index_heads * (size_t)m->qwen4_index_dim;
    for (int b = 0; b < n; b++) {
        int p = pos + b, cg = (p + 1) / R;
        bool sparse = live && masked && masked[b];
        uint8_t *keep = sparse ? keep_base + (size_t)b * (size_t)keep_stride : NULL;
        const float *sc = sparse && sc_base ? sc_base + (size_t)b * (size_t)sc_stride : NULL;
        if (sparse && replay) {
            if (qsa_replay_row(l, p, gb, ids)) {
                int same = 0;
                for (int k = 0; k < gb; k++) {
                    if (ids[k] < 0 || ids[k] >= cg) {
                        fprintf(stderr, "error: RUNNER_QSA_REPLAY: layer %d position %d holds "
                                "group %d, outside this row's %d complete groups; the replay "
                                "is of another sequence\n", l, p, (int)ids[k], cg);
                        exit(1);
                    }
                    same += keep[ids[k]];
                }
                FILE *df = same != gb ? replay_diffs_file() : NULL;
                if (df && sc) {
                    // Before the pin: this run's own choice against the
                    // recorded one, with its own scores at the cut
                    uint8_t *imp = (uint8_t *)work;
                    memset(imp, 0, (size_t)cg);
                    for (int k = 0; k < gb; k++) imp[ids[k]] = 1;
                    float last = FLT_MAX;
                    for (int g = 0; g < cg; g++) if (keep[g] && sc[g] < last) last = sc[g];
                    char nb[32];
                    pthread_mutex_lock(&g_diffs_mu);
                    fprintf(df, "{\"kind\":\"groups\",\"pos\":%d,\"layer\":%d,\"own_only\":[", p, l);
                    int w = 0;
                    for (int g = 0; g < cg; g++) if (keep[g] && !imp[g]) fprintf(df, "%s%d", w++ ? "," : "", g);
                    fprintf(df, "],\"imposed_only\":[");
                    w = 0;
                    for (int g = 0; g < cg; g++) if (imp[g] && !keep[g]) fprintf(df, "%s%d", w++ ? "," : "", g);
                    fprintf(df, "],\"own_score\":{");
                    w = 0;
                    for (int g = 0; g < cg; g++)
                        if (keep[g] != imp[g])
                            fprintf(df, "%s\"%d\":%s", w++ ? "," : "", g, json_numg(nb, 9, sc[g]));
                    fprintf(df, "},\"own_last_kept\":%s,", json_numg(nb, 9, last));
                    fprintf(df, "\"own_gap\":%s}\n", json_numg(nb, 9, gap ? gap[b] : 0.0f));
                    fflush(df);
                    pthread_mutex_unlock(&g_diffs_mu);
                }
                memset(keep, 0, (size_t)cg);
                for (int k = 0; k < gb; k++) {
                    if (keep[ids[k]]) {
                        fprintf(stderr, "error: RUNNER_QSA_REPLAY: layer %d position %d holds "
                                "group %d twice\n", l, p, (int)ids[k]);
                        exit(1);
                    }
                    keep[ids[k]] = 1;
                }
                if (any_imposed) *any_imposed = true;
                if (l < QSA_LAYERS_MAX) {
                    g_qsa_replay.imposed[l]++;
                    if (same != gb) {
                        g_qsa_replay.differed[l]++;
                        g_qsa_replay.swapped[l] += (unsigned long)(gb - same);
                    }
                }
            } else if (l < QSA_LAYERS_MAX) {
                g_qsa_replay.missing[l]++;
            }
        }
        if (trace) {
            int k = 0;
            if (sparse) { for (int g = 0; g < cg; g++) if (keep[g]) ids[k++] = g; }
            else        { for (int g = 0; g < cg && k < gb; g++) ids[k++] = g; }
            for (; k < gb; k++) ids[k] = -1;
            // this run's own cut, from its own scores (a replay may have imposed another keep set)
            float cut = !sparse ? 0.0f
                      : cut_in ? cut_in[b]
                      : qsa_cut(sc, cg, gb, work);
            qsa_trace_row(l, p, gb, ids, sparse && gap ? gap[b] : 0.0f, cut, sparse,
                          live && q_base ? q_base + (size_t)b * qdim : NULL,
                          m->qwen4_index_heads * m->qwen4_index_dim);
        }
    }
    free(work);
    free(ids);
}

// The indexer on a layer that carries one, after attn_rope_store and before
// attn_rows: the rows' index queries and raw keys, the keys of the groups this
// batch completes, then every row's selection (attn_row_job reads it). The
// replay and the trace follow in row order.
NUM_STAGE void attn_qsa(model_t *m, const fwd_layer *c) {
    const layer_t *ly = c->ly;
    const int l = c->l, n = c->n, pos = c->pos;
    const int R = m->qsa_ratio;
    const bool live = m->qsa_kraw != NULL, trace = qsa_trace_on();
    if (!live && !trace) return;
    if (live) {
        const int H = m->qwen4_index_heads, D = m->qwen4_index_dim, G = m->qsa_groups;
        const int slot = m->qsa_slot[l];
        mv_part pr[2] = {
            { m->qsa_q, H * D, ly->idx_wq, H * D, NULL },
            { m->qsa_k, D, ly->idx_wk, D, NULL },
        };
        matvec_b_parts(m->tp, pr, 2, m->xb, c->xdim, c->n_embd, n);
        float *kraw = m->qsa_kraw + (size_t)slot * (size_t)m->n_ctx * (size_t)D;
        float *kgrp = m->qsa_kgrp + (size_t)slot * (size_t)G * (size_t)D;
        const int rd = model_qsa_rope_dim(m, l);
        for (int b = 0; b < n; b++) {
            int p = pos + b;
            float *q = m->qsa_q + (size_t)b * (size_t)(H * D);
            qk_norm(q, ly->idx_qnorm, H, D, m->rms_eps);
            if (rd > 0)
                for (int h = 0; h < H; h++) rope_head(m, q + (size_t)h * (size_t)D, l, p);
            memcpy(kraw + (size_t)p * (size_t)D, m->qsa_k + (size_t)b * (size_t)D,
                   sizeof(float) * (size_t)D);
            if ((p + 1) % R) continue;
            // p completes group g: its key, from the raw keys of its R positions
            int g = p / R;
            float *kg = kgrp + (size_t)g * (size_t)D;
            const float *r0 = kraw + (size_t)g * (size_t)R * (size_t)D;
            for (int i = 0; i < D; i++) {
                float sum = r0[i];
                for (int r = 1; r < R; r++) sum += r0[(size_t)r * (size_t)D + i];
                kg[i] = sum / (float)R;
            }
            rmsnorm(kg, kg, ly->idx_knorm, D, m->rms_eps);
            if (rd > 0) rope_head(m, kg, l, g * R);
            if (trace) qsa_trace_key(l, g, kg, D);
        }
        qsa_job qj = { m, c, slot };
        tpool_run(m->tp, qsa_select_rows, &qj, n);
    }
    model_qsa_replay_and_trace(m, l, pos, n, live, m->qsa_groups, 2 * m->qsa_groups,
                               m->qsa_masked, m->qsa_keep, m->qsa_score, m->qsa_gap,
                               NULL, m->qsa_q, NULL);
}

// R3.27: a batch's attention in ONE pool pass, one item a head.
// The per-row loop below ran a pool pass per query row (a 588-token prefill
// on 28 layers is 16,464 passes of a few tens of microseconds each), so the
// dispatch and the wait, not the arithmetic, set the time, and more threads
// made it slower: 1.9 s at 4 threads, 3.7 s at 16 (Threadripper 9980X,
// Qwen3-0.6B, 2026-11-02). Each item runs the same attn_scores, attn_softmax
// and attn_values for its head on every row, in row order, in that head's row
// of m->att: every output keeps its bits, at any thread count, and nothing
// is allocated. RUNNER_ATTN_BATCH=0 (model_t.attn_batch -1) restores the
// per-row passes; tests/test_attn_split.c holds the identity.
typedef struct { model_t *m; const fwd_layer *c; } attn_batch_job;

static attn_job attn_row_job(model_t *m, const fwd_layer *c, int b);

// One item a head: every row of the batch for that head, in row order, in the
// head's own row of m->att (no two items share one, and nothing is allocated,
// so the training step's allocation contract is unchanged).
static void attn_batch_items(void *ctx, int h0, int h1) {
    attn_batch_job *bj = ctx;
    for (int h = h0; h < h1; h++)
        for (int b = 0; b < bj->c->n; b++) {
            attn_job j = attn_row_job(bj->m, bj->c, b);
            attn_scores(&j, h, j.t0, j.pos);
            attn_softmax(&j, h);
            attn_values(&j, h, 0, j.hd);
        }
}

// row b's attention job in this layer: the query, its output row, its span
static attn_job attn_row_job(model_t *m, const fwd_layer *c, int b) {
    const int l = c->l, p = c->pos + b;
    int t0 = c->local && p - m->swa_window + 1 > 0 ? p - m->swa_window + 1 : 0;
    attn_job aj = { m, c->kc_l, c->vc_l, m->q + (size_t)b * c->q_dim,
                    m->xb2 + (size_t)b * c->xdim, p, t0, c->hd, c->kv_dim,
                    c->k_row_b, c->v_row_b, model_kv_is_ring(m, l) ? m->kv_ring : 0,
                    model_kv_kind_k(m), model_kv_kind_v(m), c->scale, c->ly->attn_sinks,
                    NULL, 0, 0 };
    // QSA: the selection attn_qsa made for this row on this layer
    if (c->ly->idx_wq && m->qsa_kraw && m->qsa_masked[b]) {
        aj.gkeep  = m->qsa_keep + (size_t)b * (size_t)m->qsa_groups;
        aj.gratio = m->qsa_ratio;
        aj.gfull  = (p + 1) / m->qsa_ratio * m->qsa_ratio;
    }
    return aj;
}

// R8.24.1 B, the resident step's scope (out/r8241/B-resident-design.md). The
// fallback boundary is the whole step: any reason here runs today's slot path
// for every layer of it.
size_t model_resident_need(const resident_shape *rs) {
    size_t T = (size_t)(rs->T > 0 ? rs->T : 0), E = (size_t)rs->n_embd, L = (size_t)rs->n_layer;
    size_t tb = T < 64 ? T : 64;   // TAB_TB: the attention backward's probability rows a block
    size_t tape = (L + 1) * T * E * 4;
    size_t kv = L * T * (rs->k_row_b + rs->v_row_b);
    size_t resid = 2 * T * E * 4;   // the residual and dx
    size_t work = T * (3 * E + 6 * (size_t)rs->n_ff + 3 * (size_t)rs->q_dim +
                       4 * (size_t)rs->kv_dim) * 4;
    size_t probs = tb * (size_t)rs->n_head * T * 4;
    size_t adapters = (size_t)(rs->adapter_floats > 0 ? rs->adapter_floats : 0) * 2 * 4;   // A, B and ga, gb
    return tape + kv + resid + work + probs + adapters;
}
const char *model_resident_shape_why(const resident_shape *rs) {
    static _Thread_local char why[200];
    if (rs->T < 2 || rs->T > 12288) return "a window past the attention twin's 12288 rows";
    if (rs->rank_max > 512) return "an adapter rank past 512";
    size_t need = model_resident_need(rs);
    if (need > rs->avail) {
        snprintf(why, sizeof why, "its planes need %.2f GB beside the weights and the device "
                 "has %.2f GB for them", need / 1e9, rs->avail / 1e9);
        return why;
    }
    return NULL;
}
const char *model_resident_layer_why(const model_t *m, int l, int T) {
    const layer_t *ly = &m->layers[l];
    if (m->full) return "full-weight training";
    if (m->hyper_conn) return "hyper-connections";
    if (m->norm_layernorm) return "layer norms";
    if (m->norm_groups > 1) return "grouped norms";
    if (m->resid_scale != 1.0f) return "a residual scale";
    if (m->ffn_act != ACT_SILU) return "an FFN whose activation is not SiLU";
    if (ly->recurrent) return "a recurrent layer";
    if (ly->skip_mixer || ly->skip_ffn) return "a layer without attention or without an FFN";
    if (ly->is_moe || ly->n_expert > 0 || ly->moe_gemma) return "a mixture of experts";
    if (!ly->w_gate || !ly->w_up || !ly->w_down) return "an FFN that is not gated";
    if (ly->post_attn_norm_w || ly->post_ffn_norm_w) return "a post-attention or post-FFN norm";
    if (ly->ple_gate) return "per-layer embeddings";
    if (ly->bq || ly->bk || ly->bv || ly->bo) return "biases on the attention's projections";
    if (m->qwen35) return "qwen3.5's fused Q and gate";
    if (m->attn_out_gate && ly->wq_gate) return "an attention output gate";
    if (m->v_rmsnorm) return "a V norm";
    if (model_temp_applies(m, l)) return "the attention temperature";
    if (model_kv_owner(m, l) != l) return "a layer that reads another layer's K/V rows";
    return model_attn_dev_why(m, l, 0, T, model_head_dim(m, l), model_n_head_kv(m, l),
                              model_q_dim(m, l), model_q_dim(m, l));
}
const char *model_resident_why(const model_t *m, int T, size_t avail) {
    if (!m->lora) return "no adapter";
    resident_shape rs = { m->n_layer, m->n_embd, 0, 0, 0, m->n_head, T, 0, 0, 0, 0, avail };
    for (int l = 0; l < m->n_layer; l++) {
        const char *why = model_resident_layer_why(m, l, T);
        if (why) return why;
        // the round's planes take layer 0's widths (R1)
        if (model_head_dim(m, l) != model_head_dim(m, 0) ||
            model_n_head_kv(m, l) != model_n_head_kv(m, 0) ||
            model_rope_dim(m, l) != model_rope_dim(m, 0))
            return "layers of different head widths, KV heads or rope widths";
        if (!m->layers[l].wq || !m->layers[l].wk || !m->layers[l].wv || !m->layers[l].wo)
            return "a layer without its own Q, K, V or O projection";
        const layer_t *ly = &m->layers[l];
        int q_dim = model_q_dim(m, l), kv_dim = model_kv_dim(m, l), nff = ly->n_ff;
        if (q_dim > rs.q_dim) rs.q_dim = q_dim;
        if (kv_dim > rs.kv_dim) rs.kv_dim = kv_dim;
        if (nff > rs.n_ff) rs.n_ff = nff;
        // the sites' widths, in LW_ order: Q K V O gate up down
        const int nin[7] = { m->n_embd, m->n_embd, m->n_embd, q_dim, m->n_embd, m->n_embd, nff };
        const int nout[7] = { q_dim, kv_dim, kv_dim, m->n_embd, nff, nff, m->n_embd };
        for (int w = 0; w < LW_SLOTS; w++) {
            int r = m->lora[(size_t)l * LW_SLOTS + w].r;
            if (!r) continue;
            if (w > LW_DOWN) return "an adapter on a slot the resident step does not take";
            if (r > rs.rank_max) rs.rank_max = r;
            rs.adapter_floats += (long long)r * (nin[w] + nout[w]);
        }
    }
    size_t k_row_b = 0, v_row_b = 0;
    int kk = model_kv_kind_k(m), vk = model_kv_kind_v(m);
    k_row_b = (size_t)rs.kv_dim * (kk == 3 ? 4 : 2);
    v_row_b = (size_t)rs.kv_dim * (vk == 3 ? 4 : 2);
    rs.k_row_b = k_row_b;
    rs.v_row_b = v_row_b;
    return model_resident_shape_why(&rs);
}
// R8.24.1 B, the layer driver's attention slots (2: the recompute's, 3: the
// taped forward's): why layer l's attention over n rows from position pos
// cannot run through the device's twin (B4's k_tattn), or NULL. The twin's
// scope, by shape: positions pos..pos+n-1 over cache rows 0..pos+n-1 (at most
// 12288, its shared memory), real f16 or f32
// K and V rows (no ring, no sinks, no tied V, no MLA), q and output rows
// n_head x hd apart (out_stride, the output's row width, equal to it), the
// query heads in whole groups of the n_kv KV heads, a head at most 512 wide
// (the twin's).
const char *model_attn_dev_why(const model_t *m, int l, int pos, int n, int hd, int n_kv,
                               int q_dim, int out_stride) {
    const layer_t *ly = &m->layers[l];
    if (pos < 0 || n < 1 || pos + n > 12288)
        return "more rows (counting the chunk's start) than the twin's shared memory holds";
    if (m->mla_kv_lora > 0) return "MLA attention";
    if (model_kv_is_ring(m, l)) return "a ring layer's K/V rows";
    if (ly->attn_sinks) return "attention sinks";
    int kk = model_kv_kind_k(m), vk = model_kv_kind_v(m);
    if ((kk != 0 && kk != 3) || (vk != 0 && vk != 3)) return "a q8 or fp4 K/V cache";
    if (hd < 1 || hd > 512) return "a head wider than 512";
    if (q_dim != m->n_head * hd) return "q rows that are not n_head x head_dim";
    if (out_stride != q_dim) return "output rows wider than q's";
    if (n_kv < 1 || m->n_head % n_kv) return "query heads that are not whole groups of KV heads";
    return NULL;
}
// once a run each: why an attention slot stays on the host
static void attn_dev_why_once(int slot, const char *why) {
    static _Atomic int said[4];
    if (slot >= 0 && slot < 4 && !said[slot]++)
        fprintf(stderr, "train-gpu: the %s attention stays on the host: %s\n",
                slot == 2 ? "recompute's" : "forward's", why);
}

NUM_STAGE void attn_rows(model_t *m, const fwd_layer *c) {
    const layer_t *ly = c->ly;
    const int l = c->l, n = c->n, xdim = c->xdim;
    const int hd = c->hd, q_dim = c->q_dim;
    const int dbg = c->dbg;
    // the batch's rows in one pool pass over heads (R3.27), else one pass a row
    double core_t0 = dbg_time_on() ? dt_now() : 0;
    // R8.24.1 B, the layer driver's third slot: in a device step's taped
    // forward the attention over the batch's rows runs through B4's twin,
    // after attn_rope_store wrote the host's K/V cache as always (the
    // backward reads it there); outside the twin's scope, or on a decline,
    // the host's passes below run whole
    bool dev = false;
    if (m->train_dev_ffn && t_mv_dev == m && !dbg) {
        const char *why = model_attn_dev_why(m, l, c->pos, n, hd, c->n_kv, q_dim, xdim);
        if (why) {
            attn_dev_why_once(3, why);
        } else {
            tattn_args ta = { n, m->n_head, m->n_head / c->n_kv, hd, q_dim, c->kv_dim,
                              c->local ? m->swa_window : 0, (ka_u64)c->k_row_b,
                              (ka_u64)c->v_row_b, c->scale, model_kv_kind_k(m),
                              model_kv_kind_v(m), c->pos };
            dev = gpu_train_attn_fw_check(m, &ta, c->kc_l, c->vc_l, m->q, m->xb2);
        }
    }
    if (dev) {
    } else if (n > 1 && m->attn_batch >= 0) {
        attn_batch_job bj = { m, c };
        tpool_run(m->tp, attn_batch_items, &bj, m->n_head);
        m->attn_batch_runs++;
    } else {
        for (int b = 0; b < n; b++) {
            attn_job aj = attn_row_job(m, c, b);
            attn_run(m, &aj, m->n_head);
        }
    }
    if (dbg_time_on()) dt_attn_core += dt_now() - core_t0;
    // per-row output gates: each touches its own row only
    for (int b = 0; b < n; b++) {
        if (m->attn_gate_heads && ly->wq_gate) {
            // one gate per head over its head_dim outputs (spark2_5)
            for (int h = 0; h < m->n_head; h++) {
                float g = m->q_gate[(size_t)b * q_dim + h];
                float sg = sigmoid_f(g);
                float *o = m->xb2 + (size_t)b * xdim + (size_t)h * hd;
                for (int d = 0; d < hd; d++) o[d] *= sg;
            }
        } else if (m->qwen35 || (m->attn_out_gate && ly->wq_gate))
            for (int i = 0; i < q_dim; i++) {
                float g = m->q_gate[(size_t)b * q_dim + i];
                m->xb2[(size_t)b * xdim + i] *= sigmoid_f(g);
            }
    }
    if (dbg) dbg_stat("attn-out", l, m->xb2 + (size_t)(n - 1) * xdim, q_dim);
}

NUM_STAGE void attn_output(model_t *m, const fwd_layer *c) {
    const layer_t *ly = c->ly;
    const int l = c->l, n = c->n, n_embd = c->n_embd, xdim = c->xdim, q_dim = c->q_dim;
    if (m->deepseek2 && m->mla_absorb) {
        // each head's output is [sum p.k_pe | sum p.latent]; its latent slice
        // goes through kv_b's v-rows to the head's value width, then attn_output
        const int hd = c->hd, rd = m->rope_dim, r = m->mla_kv_lora, vd = m->mla_v_dim;
        const int qn = m->mla_qk - rd, kvw = qn + vd, H = m->n_head;
        float *tmp = m->mla_scratch;                // [n][H * vd]; free after mla_project
        for (int b = 0; b < n; b++)
            for (int h = 0; h < H; h++) {
                const float *lo = m->xb2 + (size_t)b * xdim + (size_t)h * hd + rd;
                for (int e = 0; e < vd; e++) {
                    const float *row = ly->mla_kvb + ((size_t)h * kvw + qn + e) * r;
                    float acc = 0.0f;
                    for (int j = 0; j < r; j++) acc += row[j] * lo[j];
                    tmp[(size_t)b * H * vd + (size_t)h * vd + e] = acc;
                }
            }
        for (int b = 0; b < n; b++)
            memcpy(m->xb2 + (size_t)b * xdim, tmp + (size_t)b * H * vd, sizeof(float) * (size_t)H * vd);
        matvec_b(m->tp, m->xb, xdim, ly->wo, m->xb2, xdim, H * vd, n_embd, ly->bo, n);
        (void)l; (void)q_dim;
        return;
    }
    if (m->deepseek2) {
        // pack the first mla_v_dim of each head (the rest is V's zero pad):
        // head h moves down to h * vd, never over a head not yet moved
        const int hd = c->hd, vd = m->mla_v_dim;
        for (int b = 0; b < n; b++) {
            float *o = m->xb2 + (size_t)b * xdim;
            for (int h = 1; h < m->n_head; h++)
                memmove(o + (size_t)h * vd, o + (size_t)h * hd, sizeof(float) * vd);
        }
        matvec_b(m->tp, m->xb, xdim, ly->wo, m->xb2, xdim, m->n_head * vd, n_embd, ly->bo, n);
        (void)l;
        return;
    }
    matvec_b(m->tp, m->xb, xdim, ly->wo, m->xb2, xdim, q_dim, n_embd, ly->bo, n);
    LORA_HOOK(LW_O, m->xb, xdim, m->xb2, xdim, q_dim, n_embd, n);
}

// A branch's output into the residual: its post-norm and the residual
// scale (timed as the branch), then the add, or on hyper-connections the
// scatter into every stream (timed as the combine). Shared by the mixer
// and the FFN.
NUM_STAGE void layer_branch_out(model_t *m, fwd_layer *c, const float *post_norm_w,
                             int dt_branch) {
    const int n = c->n, n_embd = c->n_embd, xdim = c->xdim;
    if (post_norm_w)
        for (int b = 0; b < n; b++)
            rmsnorm(m->xb + (size_t)b * xdim, m->xb + (size_t)b * xdim,
                    post_norm_w, n_embd, m->post_norm_eps);
    if (m->resid_scale != 1.0f)
        for (int b = 0; b < n; b++)
            for (int i = 0; i < n_embd; i++)
                m->xb[(size_t)b * xdim + i] *= m->resid_scale;
    DT_MARK_AT(c->dt_t0, dt_branch);
    if (m->hyper_conn) hc_combine(m, m->xb, xdim, n);   // scatter into every stream
    else
    for (int b = 0; b < n; b++)
        for (int i = 0; i < n_embd; i++)
            m->x[(size_t)b * n_embd + i] += m->xb[(size_t)b * xdim + i];
    DT_MARK_AT(c->dt_t0, DT_COMBINE);
}

// A sparse MoE FFN: the routed experts, then the shared expert over the
// same normed input.
NUM_STAGE void layer_moe_ffn(model_t *m, fwd_layer *c) {
    const layer_t *ly = c->ly;
    const int n = c->n, n_embd = c->n_embd, xdim = c->xdim;
    if (ly->w_up_shexp)
        for (int b = 0; b < n; b++)
            memcpy(m->shexp_in + (size_t)b * n_embd,
                   m->xb + (size_t)b * xdim,
                   sizeof(float) * (size_t)n_embd);
    moe_ffn(m, ly, n, xdim);   // reads normed m->xb, writes FFN out to m->xb
    DT_MARK_AT(c->dt_t0, DT_EXPERTS);
    shexp_add(m, ly, m->shexp_in, n, xdim);
    DT_MARK_AT(c->dt_t0, DT_SHEXP);
}

// A dense FFN: gated (one dispatch for gate and up), or ungated with
// nemotron_h's squared ReLU or Apertus' xIELU.
NUM_STAGE void layer_dense_ffn(model_t *m, const fwd_layer *c) {
    const layer_t *ly = c->ly;
    const int l = c->l, n = c->n, n_embd = c->n_embd, xdim = c->xdim;
    const int dbg = c->dbg;
    int nff = ly->n_ff;   // per-layer width (gemma-4 E2B varies it)
    // R8.24.1 B: in a device-resident backward's taped forward, the whole
    // gated FFN on the device (the recompute runs the same kernels)
    if (m->train_dev_ffn && t_mv_dev == m && ly->w_gate && !dbg &&
        gpu_train_ffn_fw(m, l, ly->w_gate, ly->w_up, ly->w_down, m->xb, xdim, m->xb,
                         xdim, n_embd, nff, n))
        return;
    if (!ly->w_gate) {
        // ungated MLP: up -> activation -> down, no gate branch
        matvec_b(m->tp, m->hb, nff, ly->w_up, m->xb, xdim, n_embd, nff, NULL, n);
        LORA_HOOK(LW_UP, m->hb, nff, m->xb, xdim, n_embd, nff, n);
        if (m->ffn_relu2) {
            // nemotron_h: gate-less squared ReLU, down(relu(up(x))^2)
            for (size_t i = 0; i < (size_t)n * nff; i++) {
                float r = m->hb[i] > 0.0f ? m->hb[i] : 0.0f;
                m->hb[i] = r * r;
            }
        } else {
            // Apertus xielu
            int l_i = (int)(ly - m->layers);
            float an = m->xielu_an[l_i], ap = m->xielu_ap[l_i];
            float bb = m->xielu_b[l_i],  ep = m->xielu_eps[l_i];
            for (size_t i = 0; i < (size_t)n * nff; i++)
                m->hb[i] = xielu(m->hb[i], an, ap, bb, ep);
        }
    } else {
    // gate and up in one dispatch (R3.1.6), then their LoRA deltas
    mv_part gu[2] = { { m->hb,  nff, ly->w_gate, nff, NULL },
                      { m->hb2, nff, ly->w_up,   nff, NULL } };
    matvec_b_parts(m->tp, gu, 2, m->xb, xdim, n_embd, n);
    LORA_HOOK(LW_GATE, m->hb, nff, m->xb, xdim, n_embd, nff, n);
    LORA_HOOK(LW_UP, m->hb2, nff, m->xb, xdim, n_embd, nff, n);
    gated_act_arr(m->ffn_act, m->hb, m->hb, m->hb2, (size_t)n * nff);
    }
    if (dbg) dbg_stat("ffn-act", l, m->hb + (size_t)(n - 1) * nff, nff);
    matvec_b(m->tp, m->xb, xdim, ly->w_down, m->hb, nff, nff, n_embd, NULL, n);
    LORA_HOOK(LW_DOWN, m->xb, xdim, m->hb, nff, nff, n_embd, n);
}

// feed-forward (gated: silu for llama-family, gelu for gemma). MoE
// layers route each token to a few experts instead of one dense FFN.
// gemma-4 MoE is a dual branch that does its own norms off m->x directly.
NUM_STAGE void layer_ffn(model_t *m, fwd_layer *c) {
    const layer_t *ly = c->ly;
    const int l = c->l, n = c->n, n_embd = c->n_embd, xdim = c->xdim;
    if (ly->moe_gemma) {
        gemma_moe_ffn(m, ly, n, xdim);  // reads m->x, writes dense⊕routed to m->xb
    } else if (m->train_dev_ffn && t_mv_dev == m && ly->w_gate && !ly->is_moe && !c->dbg &&
               !m->hyper_conn && !m->norm_layernorm && m->norm_groups <= 1 &&
               gpu_train_ffn_fw_norm(m, l, ly->w_gate, ly->w_up, ly->w_down, ly->ffn_norm_w,
                                     m->rms_eps, m->x, n_embd, m->xb, xdim, n_embd, ly->n_ff,
                                     n)) {
        // R8.24.1 B, the layer driver's first slot: in the device FFN's taped
        // forward the plain RMS norm before it runs on the device too (B2's
        // twin of rmsnorm), from the residual rows. Any other norm, or a
        // decline, keeps the host's norm and FFN below, whole.
        DT_MARK_AT(c->dt_t0, DT_DENSE_FFN);
    } else {
        if (m->hyper_conn)
            hc_mix(m, ly->hc_ffn_norm, ly->hc_ffn_down, ly->hc_ffn_up,
                   ly->hc_ffn_inject, m->xb, xdim, n);
        else if (m->post_norm_only)   // olmo2: the MLP reads the residual itself
            for (int b = 0; b < n; b++)
                memcpy(m->xb + (size_t)b * xdim, m->x + (size_t)b * n_embd, sizeof(float) * (size_t)n_embd);
        else
        for (int b = 0; b < n; b++)
            xnorm(m, m->xb + (size_t)b * xdim, m->x + (size_t)b * n_embd,
                  ly->ffn_norm_w, ly->ffn_norm_b, n_embd, m->rms_eps);
        DT_MARK_AT(c->dt_t0, DT_MIX);
        if (ly->is_moe) layer_moe_ffn(m, c);
        else            layer_dense_ffn(m, c);
    }
    if (c->dbg) dbg_stat("ffn-down", l, m->xb + (size_t)(n - 1) * xdim, n_embd);
    layer_branch_out(m, c, ly->post_ffn_norm_w,
                     ly->is_moe ? DT_EXPERTS : DT_DENSE_FFN);
}

// Per-layer embedding branch (E-series). Runs on the post-FFN residual
// and before the layer output scale, matching gemma4.cpp's ordering.
// ple_tmp is free once the pre-pass is done, and xb once the FFN output
// has been added into x just above.
NUM_STAGE void layer_ple_branch(model_t *m, const fwd_layer *c) {
    const layer_t *ly = c->ly;
    const int l = c->l, n = c->n, n_embd = c->n_embd, xdim = c->xdim;
    const int dbg = c->dbg;
    int P = m->n_embd_ple;
    size_t per_tok = (size_t)m->n_layer * P;
    matvec_b(m->tp, m->ple_tmp, P, ly->ple_gate, m->x, n_embd,
             n_embd, P, NULL, n);
    for (int b = 0; b < n; b++) {
        const float *slice = m->ple + (size_t)b * per_tok + (size_t)l * P;
        float *g = m->ple_tmp + (size_t)b * P;
        for (int i = 0; i < P; i++)
            g[i] = gated_act(ACT_GELU, g[i], slice[i]);
    }
    matvec_b(m->tp, m->xb, xdim, ly->ple_proj, m->ple_tmp, P,
             P, n_embd, NULL, n);
    for (int b = 0; b < n; b++) {
        float *u = m->xb + (size_t)b * xdim;
        rmsnorm(u, u, ly->ple_post_norm, n_embd, m->rms_eps);
        for (int i = 0; i < n_embd; i++)
            m->x[(size_t)b * n_embd + i] += u[i];
    }
    if (dbg) dbg_stat("ple-out", l, m->xb + (size_t)(n - 1) * xdim, n_embd);
}

// The layer's output: gemma4's whole-layer scalar, and on hyper-connections
// the single-stream view the diagnostics read.
NUM_STAGE void layer_output(model_t *m, const fwd_layer *c) {
    const layer_t *ly = c->ly;
    const int l = c->l, n = c->n, n_embd = c->n_embd;
    const int dbg = c->dbg;
    if (ly->out_scale != 1.0f && ly->out_scale != 0.0f)
        // gemma4: whole-layer output scalar, applied after both residuals
        for (int b = 0; b < n; b++)
            for (int i = 0; i < n_embd; i++)
                m->x[(size_t)b * n_embd + i] *= ly->out_scale;
    if (m->hyper_conn) {
        // keep the single-stream view current for the diagnostics and the
        // layer-similarity probe: the mean of the streams
        int hc = m->hc_count, hcd = hc * n_embd;
        for (int b = 0; b < n; b++) {
            const float *xs = m->x_hc + (size_t)b * hcd;
            float *xo = m->x + (size_t)b * n_embd;
            for (int i = 0; i < n_embd; i++) {
                float acc = 0.0f;
                for (int st = 0; st < hc; st++) acc += xs[(size_t)st * n_embd + i];
                xo[i] = acc / (float)hc;
            }
        }
    }
    if (dbg) dbg_stat("layer-out", l, m->x + (size_t)(n - 1) * n_embd, n_embd);
    act_trace_rows(c->pos, n, l, "resid", m->x, (size_t)n_embd, n_embd);
}

// One transformer block over the n rows in m->x (positions pos..pos+n-1).
// Extracted verbatim from model_forward_batch's layer loop so a block that
// is not part of the backbone -- the NextN/MTP predictor at index n_layer,
// which owns the KV region right after the backbone's -- runs exactly the
// same code path. Per-layer tables are indexed through the model.h helpers,
// which fall back to the model-wide value past n_layer.
static void forward_layer(model_t *m, int l, int n, int pos, int dbg) {
    fwd_tape_record(m, l, n, pos);
    fwd_layer c;
    fwd_layer_facts(m, l, n, pos, dbg, &c);
    const layer_t *ly = c.ly;
    const int n_embd = c.n_embd, xdim = c.xdim;
    bool sim = layer_sim_begin(m, n);
    c.dt_t0 = dbg_time_on() ? dt_start() : 0;
    // No mixer at all (a nemotron_h MLP-only block, or an attention
    // removed by --remove-sublayer): the residual passes straight to the
    // FFN. The whole branch is omitted, not computed as zero and added.
    if (!ly->skip_mixer) {
        layer_mixer_input(m, &c);
        if (ly->recurrent) {
            layer_recurrent(m, &c);
        } else {
            attn_project(m, &c);
            attn_rope_store(m, &c);
            if (c.ly->idx_wq) attn_qsa(m, &c);
            attn_rows(m, &c);
            attn_output(m, &c);
        }
        if (dbg) dbg_stat("wo-out", l, m->xb + (size_t)(n - 1) * xdim, n_embd);
        layer_branch_out(m, &c, ly->post_attn_norm_w, DT_ATTN);
        if (dbg) dbg_stat("post-attn-res", l, m->x + (size_t)(n - 1) * n_embd, n_embd);
        if (!m->hyper_conn)   // the residual lives in x_hc until layer_output
            act_trace_rows(pos, n, l, "mixer", m->x, (size_t)n_embd, n_embd);
    }
    if (!ly->skip_ffn) layer_ffn(m, &c);   // skipped: a nemotron_h SSM/attention block
    if (ly->ple_gate) layer_ple_branch(m, &c);
    layer_output(m, &c);
    if (sim) layer_sim_end(m, l, n);
}

// The host half of --cpu-moe's tensor-role placement on CUDA: the device ran
// the mixer and resumes at the next layer, so everything after the mixer is
// this call's, and it is the forward's own FFN half (the norm, the routed and
// shared experts, the branch's post-norm and residual scale, the add, the
// per-layer embedding branch, the layer's output scale). A hyper-connection
// model's FFN tile is mixed and scattered on the device: the premixed form
// below serves it.
bool model_moe_ffn_cpu(model_t *m, int layer, int n) {
    if (!m || layer < 0 || layer > m->n_layer || (layer == m->n_layer && !m->mtp_ready) ||
        n < 1 || n > m->n_batch || m->hyper_conn)
        return false;
    layer_t *ly = &m->layers[layer];
    if (!ly->is_moe) return false;
    fwd_layer c;
    fwd_layer_facts(m, layer, n, 0, 0, &c);
    c.dt_t0 = dbg_time_on() ? dt_start() : 0;
    layer_ffn(m, &c);
    if (ly->ple_gate) layer_ple_branch(m, &c);
    layer_output(m, &c);
    return true;
}

// qwen4exp device boundary: the device has already run the hyper-connection
// mixer, so the FFN input (n rows, stride xdim) sits in m->xb; run the routed
// and shared experts on the host and leave the FFN OUTPUT in m->xb for the
// device's hc_combine. No norm, no residual add here.
bool model_moe_hot_terms(model_t *m, int layer, int n, const float *x, int xs,
                         const int *sel, const float *selw, float *terms) {
    if (!m || !m->moe_hot_slot || layer < 0 || layer >= m->n_layer ||
        n < 1 || n > m->n_batch || !m->layers[layer].is_moe)
        return false;
    const layer_t *ly = &m->layers[layer];
    int n_embd = m->n_embd, used = m->n_expert_used, ne = ly->n_expert;
    const int *slot = m->moe_hot_slot + (size_t)layer * m->n_expert;
    // the grouped expert reads the routing and the rows where the host
    // path keeps them
    memcpy(m->moe_sel, sel, sizeof(int) * (size_t)n * used);
    memcpy(m->moe_selw, selw, sizeof(float) * (size_t)n * used);
    for (int b = 0; b < n; b++)
        memcpy(m->xb + (size_t)b * n_embd, x + (size_t)b * xs, sizeof(float) * (size_t)n_embd);
    // the parser refuses a layer of more experts than this holds, so no
    // missed expert is dropped
    int miss[MOE_HOT_MAX_EXPERT] = { 0 }, nmiss = 0;   // read below nmiss only; gcc 16 at -O1 cannot see that
    for (int i = 0; i < n * used; i++) {
        int e = sel[i];
        if (e < 0 || e >= ne || slot[e] >= 0) continue;
        int seen = 0;
        for (int k = 0; k < nmiss; k++) if (miss[k] == e) { seen = 1; break; }
        if (!seen && nmiss < (int)(sizeof miss / sizeof *miss)) miss[nmiss++] = e;
    }
    model_moe_prefetch(m, ly, miss, nmiss);
    // ascending expert, as moe_ffn_grouped runs them
    for (int e = 0; e < ne; e++) {
        int k = 0;
        while (k < nmiss && miss[k] != e) k++;
        if (k < nmiss) moe_grouped_expert(m, ly, e, n, n_embd, false);
    }
    for (int i = 0; i < n * used; i++) {
        int e = sel[i];
        if (e < 0 || e >= ne || slot[e] >= 0) continue;
        const float *d = m->moe_dall + (size_t)i * n_embd;
        float *o = terms + (size_t)i * n_embd;
        float w = selw[i];
        for (int j = 0; j < n_embd; j++) o[j] = w * d[j];
    }
    return true;
}

bool model_moe_ffn_cpu_premixed(model_t *m, int layer, int n) {
    if (!m || layer < 0 || layer > m->n_layer || (layer == m->n_layer && !m->mtp_ready) ||
        n < 1 || n > m->n_batch)
        return false;
    layer_t *ly = &m->layers[layer];
    if (!ly->is_moe || ly->moe_gemma) return false;
    fwd_layer c;
    fwd_layer_facts(m, layer, n, 0, 0, &c);
    c.dt_t0 = dbg_time_on() ? dt_start() : 0;
    layer_moe_ffn(m, &c);
    return true;
}

// One token's row of an embedding table: dequantized, at the table's scale.
// The id is untrusted (prompt ids, a corrupt cache, a mismatched tokenizer):
// an id outside [0, n_vocab) would index the table out of its mapped rows, so
// it is clamped to 0 and a bad id degrades output rather than reading past the
// mapping. (The speculative path guards its drafted ids separately in
// engine.c.) Shared by the backbone's inputs and the NextN/MTP head.
static void embed_row(const model_t *m, const gguf_tensor *t, int32_t id,
                      float *out, int E) {
    if (id < 0 || id >= m->n_vocab) id = 0;
    dequant_row(t->type, (const uint8_t *)t->data + (size_t)id * ggml_row_size(t->type, E),
                out, E);
    if (t->scale != 1.0f)
        for (int i = 0; i < E; i++) out[i] *= t->scale;
}

// The backbone's input rows in m->x: the token embeddings, transformed as the
// architecture scales them.
static void embed_rows(model_t *m, const int32_t *tokens, int n) {
    int n_embd = m->n_embd;
    for (int b = 0; b < n; b++) {
        embed_row(m, m->tok_embd, tokens[b], m->x + (size_t)b * n_embd, n_embd);
        model_embd_transform(m, m->x + (size_t)b * n_embd);
    }
}

// A forward's start: the position, the MoE probe's ring, the recurrent
// reset at position 0, and the RUNNER_DEBUG_ACT pass accounting. Returns
// whether this pass is the one being dumped.
static int forward_begin(model_t *m, int n, int pos) {
    m->fwd_pos = pos;
    m->moe_probe_depth = 0;   // the ring is scoped to one top-to-bottom layer
                              // pass, not carried across forward() calls
    // A sequence starting at pos 0 zeroes the fold. This is the ONE reset the
    // recurrent state gets: for any pos>0 the state is carried in place from the
    // previous forward, so a rewind to pos>0 must have restored it first (see
    // engine_rewind / model_recurrent_restore). Centralized so all three
    // recurrent arches — including nemotron_h, which the per-arch blocks missed
    // — reset identically.
    if (pos == 0) model_recurrent_reset(m);
    if (!g_act.tried) act_trace_load();
    if (g_act.on) g_act.pass++;   // records name the forward (1-based) they came from
    // RUNNER_DEBUG_ACT=N dumps the N-th forward pass (1-based): =1 keeps the
    // historical dump-the-first-pass behavior; =3 reaches the second DECODE
    // step — the first pass that reads KV a previous decode step wrote, which
    // is where the TildeOpen CPU-path corruption first became observable.
    int dbg = dbg_act_mode() && dbg_act_pass == dbg_act_mode() - 1;
    if (dbg_act_mode()) dbg_act_pass++;
    if (dbg)
        fprintf(stderr, "ACT ==== forward n=%d pos=%d arch=%s embd_scale=%.5f "
                "rms_eps=%.3g attn_scale=%.4f softcap=%.3f v_rmsnorm=%d "
                "kv_q8=%d kv_fp4=%d kv_split=%d n_suppress=%d\n",
                n, pos, m->arch, m->embd_scale, m->rms_eps, m->attn_scale,
                m->logit_softcap, (int)m->v_rmsnorm, (int)m->kv_q8, (int)m->kv_fp4,
                (int)m->kv_split, m->n_suppress);
    return dbg;
}

// The E-series per-layer embedding table, built before a partial split's
// device pass overwrites the embeddings it is made from.
static void forward_ple_before_split(model_t *m, const int32_t *tokens, int n) {
    // gemma-4 E-series: a partial GPU split hands off to the CPU loop below
    // starting at layer `gpu_layers`, and that hand-off overwrites m->x with
    // the boundary hidden state -- by the time the loop reads m->ple the raw
    // embedding it must be built from is already gone. Compute it up front,
    // before dispatch, with the same host arithmetic the CUDA backend's own
    // stage_ple() runs for its leading layers (model_ple_prepass depends only
    // on tokens, so the two copies agree). Full offload never reaches the
    // loop below and stages its own copy on the device side, so this would
    // be wasted work there -- skip it. Previously this table was only filled
    // when `start == 0` (CPU-only or GPU-off), so a partial split silently
    // fed the CPU-continued layers a stale/zero per-layer-embedding table.
    if (m->n_embd_ple > 0 && m->gpu && m->gpu_layers > 0 &&
        m->gpu_layers < m->n_layer) {
        embed_rows(m, tokens, n);
        model_ple_prepass(m, tokens, n, m->x, m->ple, m->ple_tmp);
    }
}

// GPU handles the leading gpu_layers. A full split (gpu_layers == n_layer)
// returns logits directly; a partial split runs [0, gpu_layers) on the GPU,
// leaves the boundary activation in the host x buffer + the offloaded
// layers' KV in the host cache, and the CPU loop below finishes the rest.
// Returns the device's logits when it ran the whole stack (*done), else
// RUNNER_GPU_FALLBACK=fail: a device forward that fails at runtime ends the
// process instead of continuing on the CPU. For gates and comparison harnesses:
// the fallback computes correct rows at host speed, so a device fault in the
// middle of a run would otherwise be recorded as a device result.
static bool gpu_fallback_fails(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("RUNNER_GPU_FALLBACK"); on = e && strcmp(e, "fail") == 0; }
    return on;
}

// GPU failed at runtime: fall back to CPU permanently. Release the backend
// rather than just forgetting it — with shared weights an orphaned context
// also pins every other slot's copy of them. Say so: a silent fallback
// produces correct output at a fraction of the speed and no gate can see it
// (the fallback IS the CPU oracle) — the 69b8085 MoE slice-nbytes defect hid
// exactly here.
// The one place a run hands the model from the GPU to the CPU, so that
// RUNNER_GPU_FALLBACK=fail sees every release (tests/test_ci_contracts.py holds
// one gpu_disable here): a runtime failure, or (R3.68) a KV grow that does not
// fit, which is planned and so not marked as a lost device.
static void gpu_release_to_cpu(model_t *m, const char *why, const char *then, bool lost) {
    model_route_transition(m);   // R3.60: the rows from here are another route's
    if (gpu_fallback_fails()) {
        fprintf(stderr, "gpu: %s; RUNNER_GPU_FALLBACK=fail "
                "ends the process (exit status 3)\n", why);
        fflush(NULL);
        _Exit(3);
    }
    fprintf(stderr, "gpu: %s%s\n", why, then);
    snprintf(m->route_fallback, sizeof m->route_fallback, "%s", why);
    if (lost) m->gpu_lost = true;
    gpu_disable(m);
}

static void gpu_runtime_failure(model_t *m) {
    const char *detail = gpu_last_error(m);
    char why[sizeof m->route_fallback];
    if (detail && detail[0])
        snprintf(why, sizeof why, "forward failed at runtime: %.220s", detail);
    else
        snprintf(why, sizeof why, "forward failed at runtime");
    gpu_release_to_cpu(m, why,
                       " — releasing the backend, continuing on CPU", true);
}

// R3.68: a grow of the device's KV rows that does not fit. The rows already
// written live in host memory (Metal maps them, it does not own them), so the
// CPU continues on them; this is a planned fallback, named, not a failure.
static void gpu_kv_fallback(model_t *m, const char *why) {
    gpu_release_to_cpu(m, why, ": continuing on the CPU, which reads the same rows and pages "
                       "the rest in as it is used", false);
}

// The sequence a device-folded recurrent model was fed (model.h, seq): this
// forward's tokens at their positions. A forward at or before the recorded
// end continues or rewinds the record; one past it (a restored session's
// first forward) leaves a gap the record cannot vouch for, and it stays short.
static void forward_seq_note(model_t *m, const int32_t *tokens, int n, int pos) {
    if (!m->gpu || !m->ssm_state_backend) return;
    if (!m->seq && !(m->seq = malloc(sizeof(int32_t) * (size_t)m->n_ctx))) return;
    if (pos < 0 || pos > m->seq_n || pos + n > m->n_ctx) return;
    if (tokens != m->seq + pos) memcpy(m->seq + pos, tokens, sizeof(int32_t) * (size_t)n);
    m->seq_n = pos + n;
}

// A device forward failed on a backend that folds the recurrent state in the
// host's own memory (Metal, ssm_state_backend): the fold already holds this
// batch, or part of it, and there is no earlier copy. Folding the batch again
// on the host would continue every later token from a wrong state, so the
// fold restarts and the tokens before `pos` are fed again on the host, which
// also rewrites their attention rows (R6.68.90). A backend that keeps its own
// pre-forward copy (CUDA) has restored it by now and never comes here.
static void forward_refold_lost(model_t *m, int pos) {
    model_recurrent_reset(m);
    if (pos <= 0) return;   // the batch's own forward starts the fold
    if (!m->seq || m->seq_n < pos) {
        fprintf(stderr, "gpu: the failed forward left the recurrent state unknown, and the "
                "tokens before position %d were not fed in this session to rebuild it "
                "from; it restarts empty\n", pos);
        return;
    }
    fprintf(stderr, "gpu: rebuilding the recurrent state on the CPU from the "
            "sequence's %d tokens\n", pos);
    for (int p = 0; p < pos; p += m->n_batch) {
        int c = pos - p < m->n_batch ? pos - p : m->n_batch;
        model_forward_batch(m, m->seq + p, c, p, false);
    }
}

// NULL with *start at the first layer the host runs.
static float *forward_gpu_leading(model_t *m, const int32_t *tokens, int n,
                                  int pos, bool want_logits, int *start,
                                  bool *done) {
    *start = 0;
    *done = false;
    // R3.60: RUNNER_TEST_ROUTE_FLIP_AT forces, on the CPU, the route change a
    // device's fallback makes here, once, at the forward that crosses it
    if (m->test_route_flip_at >= 0 && pos + n > m->test_route_flip_at) {
        m->test_route_flip_at = -1;
        model_route_transition(m);
    }
    if (m->gpu) {
        // R3.68: the device's KV rows for this forward, grown first
        char kv_why[256];
        if (!gpu_kv_reserve(m, pos + n, kv_why, sizeof kv_why)) {
            gpu_kv_fallback(m, kv_why);
            return NULL;
        }
    }
    if (m->gpu) {
        // Save the host-side PLE4 dilated-conv history before a device forward:
        // model_ple4_block_host advances m->ple4_conv_hist in place mid-tile, so
        // if gpu_forward_batch fails after the PLE layer and falls back to CPU,
        // the retry must see the pre-forward history rather than advancing it twice.
        size_t ple_pb = recurrent_ple_bytes(m);
        if (ple_pb && m->ple4_fwd_snap) memcpy(m->ple4_fwd_snap, m->ple4_conv_hist, ple_pb);
        if (m->gpu_layers >= m->n_layer) {
            float *lg = NULL;
            if (gpu_forward_batch(m, tokens, n, pos, want_logits, &lg)) {
                apply_head_transforms(m, lg);
                *done = true;
                return lg;
            }
            if (ple_pb && m->ple4_fwd_snap) memcpy(m->ple4_conv_hist, m->ple4_fwd_snap, ple_pb);
            gpu_runtime_failure(m);
        } else if (gpu_forward_batch(m, tokens, n, pos, false, NULL)) {
            *start = m->gpu_layers;
        } else {
            if (ple_pb && m->ple4_fwd_snap) memcpy(m->ple4_conv_hist, m->ple4_fwd_snap, ple_pb);
            gpu_runtime_failure(m);
        }
    }
    return NULL;
}

// The host's input rows when it runs the stack from layer 0: embeddings,
// the per-layer embedding table, and on hyper-connections the wide residual.
static void forward_inputs(model_t *m, const int32_t *tokens, int n, int dbg) {
    int n_embd = m->n_embd;
    embed_rows(m, tokens, n);
    if (dbg) dbg_stat("post-embd", -1, m->x + (size_t)(n - 1) * n_embd, n_embd);
    act_trace_rows(m->fwd_pos, n, -1, "embd", m->x, (size_t)n_embd, n_embd);
    if (m->n_embd_ple > 0)
        model_ple_prepass(m, tokens, n, m->x, m->ple, m->ple_tmp);
    if (m->hyper_conn) {
        // the wide residual starts as hc identical copies of the embedding
        int hcd = m->hc_count * n_embd;
        for (int b = 0; b < n; b++)
            for (int c = 0; c < m->hc_count; c++)
                memcpy(m->x_hc + (size_t)b * hcd + (size_t)c * n_embd,
                       m->x + (size_t)b * n_embd, sizeof(float) * (size_t)n_embd);
    }
}

// The LM head over the last row: the final norm, the output projection and
// the head transforms (scale, softcap, suppress).
static float *forward_head(model_t *m, int n, int dbg) {
    int n_embd = m->n_embd, xdim = m->xdim;   // cached at load (RNC-3)
    DT_BEGIN;
    head_norm_row(m, n - 1);
    if (dbg) dbg_stat("final-norm", m->n_layer, m->xb, n_embd);
    matvec_b(m->tp, m->logits, m->n_vocab, m->output, m->xb, xdim, n_embd, m->n_vocab, NULL, 1);
    if (dbg) dbg_stat("logits-raw", m->n_layer, m->logits, m->n_vocab);
    apply_head_transforms(m, m->logits);
    DT_MARK(DT_HEAD);
    act_trace_rows(m->fwd_pos + n - 1, 1, m->n_layer, "logits", m->logits,
                   (size_t)m->n_vocab, m->n_vocab);
    if (dbg) {
        dbg_stat("logits-final", m->n_layer, m->logits, m->n_vocab);
        int am = 0;
        for (int i = 1; i < m->n_vocab; i++)
            if (m->logits[i] > m->logits[am]) am = i;
        fprintf(stderr, "ACT top1 token=%d logit=%.5f\n", am, m->logits[am]);
    }
    return m->logits;
}

static float *forward_batch_run(model_t *m, const int32_t *tokens, int n, int pos,
                                bool want_logits) {
    int dbg = forward_begin(m, n, pos);
    if (m->kv_sync_failed) return NULL;
    // R3.60: every host product of a prompt's feed takes the batch route, the per-layer embeddings' projection
    // (forward_inputs, forward_ple_before_split) as well as the layers' (R4.48.34). The head clears it below.
    t_mv_prefill = m->prefill_pass;
    forward_ple_before_split(m, tokens, n);
    int start;
    bool done;
    forward_seq_note(m, tokens, n, pos);
    bool fold_shared = m->gpu && m->ssm_state_backend;
    float *lg = forward_gpu_leading(m, tokens, n, pos, want_logits, &start, &done);
    if (done) { t_mv_prefill = false; return lg; }
    if (m->kv_sync_failed) { t_mv_prefill = false; return NULL; }
    if (fold_shared && !m->gpu) {
        // the device failed with the fold in the host's memory: rebuild it,
        // then this batch again from the top, on the host
        forward_refold_lost(m, pos);
        return forward_batch_run(m, tokens, n, pos, want_logits);
    }
    if (start == 0) forward_inputs(m, tokens, n, dbg);
    m->fwd_tokens = tokens;   // the PLE block hashes the batch's own ids

    double dt_f0 = dbg_time_on() ? dt_now() : 0;
    // R8.24.1 B R1: a resident step's taped forward round runs every layer
    // on the device (it writes the tape's and the K/V cache's rows as
    // forward_layer does); a round that declines runs here, and so does the
    // rest of the step (the device's K/V rows would miss its rows)
    bool res = m->train_resident && t_mv_dev == m && !dbg && start == 0 && m->tape;
    if (res && !gpu_train_res_round(m, n, pos)) {
        // the step's tape and K/V rows so far live on the device only (R2):
        // the host's loop below keeps the forward's contract for this round,
        // and the step fails (lora_taped_forward reads the flag)
        m->train_resident = false;
        m->train_res_failed = true;
        res = false;
        fprintf(stderr, "error: --train-gpu: a resident forward round failed on the device\n");
    }
    for (int l = start; !res && l < m->n_layer; l++)
        forward_layer(m, l, n, pos, dbg);
    if (dbg_time_on()) { int k = n > 1; dt_fwd_t[k] += dt_now() - dt_f0; dt_fwd_n[k]++; dt_fwd_rows[k] += n; }

    // the tape's last row: the final pre-norm hidden, every row
    for (int b = 0; m->tape && b < n && pos + b < m->tape_T; b++)
        memcpy(m->tape + ((size_t)m->n_layer * m->tape_T + pos + b) * m->n_embd,
               m->x + (size_t)b * m->n_embd, sizeof(float) * (size_t)m->n_embd);
    t_mv_prefill = false;   // the head is one row, the decode step's own route
    if (!want_logits) return NULL;
    return forward_head(m, n, dbg);
}

// The forward, then its route record: the path is the verify walk's keep
// when this forward is flagged to emit every row's head
float *model_forward_batch(model_t *m, const int32_t *tokens, int n, int pos,
                           bool want_logits) {
    if (m->ink2) {
        float *lg = model_inkling2_forward(m, tokens, n, pos, want_logits, false);
        if (lg || (!want_logits && model_inkling2_last_ok(m)))
            route_ran(m, n == 1 ? RP_SOLO : RP_BATCH, n);
        return lg;
    }
    int path = n > 0 && m->spec_want_all >= n ? RP_KEEP : n == 1 ? RP_SOLO : RP_BATCH;
    float *lg = forward_batch_run(m, tokens, n, pos, want_logits);
    model_kv_ring_note(m, pos, n);
    route_ran(m, path, n);
    return lg;
}

// ---- speculative verification: the state a verify round reads (plan P6)
// The quantities stay apart in name and in data. n_batch is the activation
// rows one forward can take (a prompt chunk); spec_batch is the widest
// verification a round can ask for, the rows all_logits and the recurrent
// keep rows hold; the n of model_forward_batch_keep() is this round's width
// (draft count + 1), at most both. Concurrent requests are separate model_t
// instances and never share these buffers.
// Row b of a keep-forward is position pos + b: its hidden state is
// model_hidden_row(m, b), and its logits are computed on demand by
// model_spec_row_logits(m, b) into all_logits row b (on a unified-memory full
// offload, the backend's own row), valid until the next forward.
// Rollback pairs a checkpoint with each way a round can end. On the host:
// model_recurrent_snapshot() before the round and model_recurrent_restore()
// on partial acceptance, then the accepted rows are folded again; where the
// keep-forward filed per-row states (ssm_keep_n, ple4_keep_n, a device's
// checkpoints) model_recurrent_restore_row() lands on row r without that
// re-fold. KV rows past the accepted position are simply overwritten by the
// next forward. The prompt-boundary mark (model_recurrent_mark) is the
// separate checkpoint a slot's prompt reuse returns to. The draft, verify,
// accept and commit counts and the drafting policy are the engine's
// (engine.c); a future policy must pay for its drafts with accepted tokens
// measured on these same primitives, and today's is unchanged.

// forward a small batch keeping every row's hidden state in x (speculative
// verify). Full GPU offload keeps hidden states on-device. A partial CUDA split
// is usable only while every recurrent layer remains on the host: the public
// round snapshot/restore seam checkpoints the host fold, not CUDA's live fold.
bool model_spec_verify_ok(const model_t *m) {
    if (m->ink2) return false;   // no speculative decoding on inkling2_loop (its keep path serves --score only)
    if (!m->gpu) return true;
    // Full offload: only a backend whose hidden states and per-row logits
    // are host-readable (unified memory) can serve the verify walk.
    if (m->gpu_layers >= m->n_layer) return gpu_spec_keep_ok(m);
    for (int l = 0; l < m->gpu_layers; l++)
        if (m->layers[l].recurrent) return false;
    return true;
}

void model_kv_host_wrote(model_t *m, int lo) {
    if (!m) return;
    if (lo <= 0) m->kv_sync_failed = false;
    if (m->gpu) gpu_kv_host_wrote(m, lo);
}

bool model_kv_sync_host(model_t *m, int upto) {
    return (m && m->gpu) ? gpu_kv_sync_host(m, upto) : true;
}

bool model_batch_is_prefill(const model_t *m) {
    return m->gpu == NULL && m->n_batch > 1;
}

bool model_forward_batch_keep(model_t *m, const int32_t *tokens, int n, int pos) {
    if (m->ink2) {
        if (n <= m->n_batch && model_inkling2_forward(m, tokens, n, pos, true, true) != NULL) {
            route_ran(m, RP_KEEP, n);
            return true;
        }
        return false;
    }
    if (!model_spec_verify_ok(m)) return false;
    if (!m->all_logits)
        m->all_logits = malloc(sizeof(float) * (size_t)m->spec_batch * m->n_vocab);
    // n_batch bounds the activation buffers (x/xb/q/...), spec_batch bounds
    // all_logits; a batch beyond EITHER would write past a heap block. The
    // draft window used to be clamped to spec_batch only — with a small -b
    // (n_batch < 16) that overflowed x by the difference.
    if (n > m->spec_batch || n > m->n_batch || !m->all_logits) return false;
    m->spec_want_all = n;   // a full-offload backend emits every column's head
    model_forward_batch(m, tokens, n, pos, false); // leaves hidden states in x
    m->spec_want_all = 0;
    return !m->kv_sync_failed;
}

bool model_forward_verify(model_t *m, const int32_t *tokens, int n, int pos) {
    m->spec_exact = true;
    t_mv_exact = true;
    bool ok = model_forward_batch_keep(m, tokens, n, pos);
    t_mv_exact = false;
    m->spec_exact = false;
    return ok;
}

void model_forward_refold(model_t *m, const int32_t *tokens, int n, int pos) {
    m->spec_exact = true;
    t_mv_exact = true;
    model_forward_batch(m, tokens, n, pos, false);
    t_mv_exact = false;
    m->spec_exact = false;
}

// logits for one row of the last model_forward_batch_keep — computed lazily
// so an early draft rejection skips the remaining output projections (the
// lm_head is the single most expensive matvec in the model). Valid until
// the next forward.
float *model_spec_row_logits(model_t *m, int b) {
    if (m->ink2) return model_inkling2_row(m, b);
    // Fully offloaded target on a unified-memory backend: the forward already
    // emitted this row's head into the backend's logits buffer (spec_want_all)
    // — apply the CPU-side head transforms and hand it back. Each row is read
    // at most once per verify round, same as the lazy CPU contract.
    if (m->gpu && m->gpu_layers >= m->n_layer) {
        float *lg = gpu_spec_logits(m, b);
        if (lg) {
            apply_head_transforms(m, lg);
            return lg;
        }
    }
    int n_embd = m->n_embd, xdim = m->xdim;   // cached at load (RNC-3)
    float *lg = m->all_logits + (size_t)b * m->n_vocab;
    head_norm_row(m, b);
    matvec_b(m->tp, lg, m->n_vocab, m->output, m->xb, xdim, n_embd,
             m->n_vocab, NULL, 1);
    apply_head_transforms(m, lg);
    return lg;
}

// R22.11: row b's logits after a plain model_forward_batch(.., false) on the
// host, into m->logits (valid until the next call): the head
// model_spec_row_logits computes, without the keep-forward's per-row
// recurrent snapshots, which a forward as wide as a prompt chunk could not
// hold (Qwen4's DeltaNet fold is 60 MB a row). Chunked --score's wide route
// (RUNNER_SCORE_ROWS). NULL where the rows are not on the host.
float *model_score_row_logits(model_t *m, int b) {
    if (m->ink2 || m->gpu || b < 0 || b >= m->n_batch) return NULL;
    int n_embd = m->n_embd, xdim = m->xdim;
    head_norm_row(m, b);
    matvec_b(m->tp, m->logits, m->n_vocab, m->output, m->xb, xdim, n_embd,
             m->n_vocab, NULL, 1);
    apply_head_transforms(m, m->logits);
    return m->logits;
}

// The heads of a round's n rows (m->x) on the host in one product, into
// out [n][n_vocab]: each row normed as model_spec_row_logits norms it, then
// one exact-columns matvec (every column the batch-1 dot's bits), the
// vocabulary decoded once for the round instead of once a row; with
// transform, the head transforms after (raw logits without).
static bool rows_logits(model_t *m, int n, float *out, bool transform) {
    int xdim = m->xdim, V = m->n_vocab;
    if (m->gpu) return false;
    if (n < 1) return true;   // an empty round has no heads to compute
    float *hn = malloc(sizeof(float) * (size_t)n * xdim);
    if (!hn) return false;
    for (int b = 0; b < n; b++) {
        head_norm_row(m, b);
        memcpy(hn + (size_t)b * xdim, m->xb, sizeof(float) * (size_t)xdim);
    }
    bool ex = t_mv_exact;
    t_mv_exact = true;
    matvec_b(m->tp, out, V, m->output, hn, xdim, m->n_embd, V, NULL, n);
    t_mv_exact = ex;
    for (int b = 0; transform && b < n; b++)
        apply_head_transforms(m, out + (size_t)b * V);
    free(hn);
    return true;
}

const float *model_hidden_row(const model_t *m, int b) {
    if (m->gpu && m->gpu_layers >= m->n_layer) return NULL;
    if (m->hyper_conn) return m->x_hc + (size_t)b * m->hc_count * m->n_embd;
    return m->x + (size_t)b * m->n_embd;
}

// ---- NextN/MTP head ------------------------------------------------------
// The head is the export's last block (index n_layer) run as an ordinary
// attention layer over its own KV region, fed with
//     eh_proj( concat( enorm(embed(x_p)), hnorm(h_{p-1}) ) )
// at position p, followed by the head norm (nextn.shared_head_norm, or the
// backbone's output norm) and the LM head (nextn.shared_head_head, or the
// backbone's). Ordering and norms follow the reference graph for the
// Qwen3.5/3.6 family; the fixture pins the byte-identity contract (drafts
// never change the sampled stream) and the real-model acceptance rate is
// the absolute anchor that the math is the trained head's.

static bool model_mtp_bind(model_t *m, gguf_file *g) {
    const int i = m->n_layer;
    bool ok = true;
    m->mtp_eh_proj = need_tensor(g, "blk.%d.nextn.eh_proj.weight", i, &ok);
    gguf_tensor *en = need_tensor(g, "blk.%d.nextn.enorm.weight", i, &ok);
    gguf_tensor *hn = need_tensor(g, "blk.%d.nextn.hnorm.weight", i, &ok);
    if (!ok) return false;
    if (!check_shape(m->mtp_eh_proj, 2 * m->n_embd, m->n_embd,
                     "nextn.eh_proj", i))
        return false;
    m->mtp_hw = m->hyper_conn ? m->hc_count * m->n_embd : m->n_embd;
    m->mtp_enorm_w = tensor_to_f32(en, m->n_embd, &ok);
    m->mtp_hnorm_w = tensor_to_f32(hn, m->mtp_hw, &ok);   // per stream under hc
    if (m->hyper_conn) {
        // qwen4exp (llama.cpp qwen4exp.cpp graph_mtp): the head norm is the
        // block's own stream mixer, nextn.hc_head_{norm,down,up}
        const int hcd = m->mtp_hw, lr = m->hc_low_rank;
        gguf_tensor *hhn = need_tensor(g, "blk.%d.nextn.hc_head_norm.weight", i, &ok);
        m->mtp_hc_head_down = need_tensor(g, "blk.%d.nextn.hc_head_down.weight", i, &ok);
        m->mtp_hc_head_up   = need_tensor(g, "blk.%d.nextn.hc_head_up.weight", i, &ok);
        if (!ok) return false;
        if (!check_shape(m->mtp_hc_head_down, hcd, lr, "nextn.hc_head_down", i) ||
            !check_shape(m->mtp_hc_head_up, lr, hcd, "nextn.hc_head_up", i))
            return false;
        m->mtp_head_norm_w = tensor_to_f32(hhn, hcd, &ok);
    } else {
        gguf_tensor *shn = opt_tensor(g, "blk.%d.nextn.shared_head_norm.weight", i);
        m->mtp_head_norm_w = shn ? tensor_to_f32(shn, m->n_embd, &ok) : NULL;
    }
    if (!ok) return false;
    gguf_tensor *emb = opt_tensor(g, "blk.%d.nextn.embed_tokens.weight", i);
    gguf_tensor *hd  = opt_tensor(g, "blk.%d.nextn.shared_head_head.weight", i);
    if (emb && (!ggml_type_supported(emb->type) ||
                !check_shape(emb, m->n_embd, m->n_vocab, "nextn.embed_tokens", i)))
        return false;
    if (hd && (!ggml_type_supported(hd->type) ||
               !check_shape(hd, m->n_embd, m->n_vocab, "nextn.shared_head_head", i)))
        return false;
    m->mtp_embd = emb ? emb : m->tok_embd;
    m->mtp_head = hd ? hd : m->output;
    if (!m->layers[i].wq || !m->layers[i].wo) {
        fprintf(stderr, "error: mtp: block %d is not an attention block\n", i);
        return false;
    }
    m->mtp_logits_pos = -1;
    m->mtp_ready = true;
    return true;
}

// ---- Clef joint schema head --------------------------------------------
// The tensors llama.cpp's converter writes for joint_head.safetensors
// (conversion/clef.py at 2f729cfa): dec.blk.0 .. n_routing-1 are the
// EvidenceRoutingLayer blocks, dec.blk.n_routing .. the decoder blocks, the
// projections and norms under decision.*, the type embedding as
// token_types, and the three learned scalars as decision.scales with
// exp/sigmoid already applied. Every shape is required exactly: the head
// math in clef.c indexes these with widths taken from the file, so a tensor
// with spare rows is a different head, not a compatible one.

void clef_head_free(struct clef_head *h) {
    if (!h) return;
    clef_norm *norms[] = { &h->hidden_norm, &h->option_summary_norm,
                           &h->field_norm, &h->option_norm };
    for (size_t i = 0; i < sizeof norms / sizeof *norms; i++) {
        free(norms[i]->w); free(norms[i]->b);
    }
    for (int i = 0; h->blocks && i < h->n_routing + h->n_joint; i++) {
        clef_block *b = &h->blocks[i];
        clef_norm *bn[] = { &b->self_norm, &b->cross_norm, &b->cross_norm_kv, &b->ffn_norm };
        for (size_t k = 0; k < sizeof bn / sizeof *bn; k++) { free(bn[k]->w); free(bn[k]->b); }
        clef_attn *ba[] = { &b->self_attn, &b->cross_attn };
        for (size_t k = 0; k < sizeof ba / sizeof *ba; k++) {
            free(ba[k]->bq); free(ba[k]->bk); free(ba[k]->bv); free(ba[k]->bo);
        }
        free(b->ffn_up_b); free(b->ffn_down_b);
    }
    free(h->blocks);
    free(h->type_embd);
    free(h->scorer_b); free(h->scorer_out_b);
    free(h);
}

static gguf_tensor *clef_mat(gguf_file *g, const char *name, int ne0, int ne1, bool *ok) {
    if (!*ok) return NULL;
    gguf_tensor *t = gguf_find_tensor(g, name);
    if (!t) {
        tensor_err("error: clef: the decision head is missing %s\n", name);
        *ok = false;
        return NULL;
    }
    if (!ggml_type_supported(t->type)) {
        tensor_err("error: clef: %s has unsupported type %d (%s)\n",
                   name, t->type, ggml_type_name(t->type));
        *ok = false;
        return NULL;
    }
    if ((int64_t)t->ne[0] != ne0 || (int64_t)t->ne[1] != ne1 ||
        t->ne[2] != 1 || t->ne[3] != 1) {
        tensor_err("error: clef: %s has shape [%llu,%llu], expected [%d,%d]\n",
                   name, (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
                   ne0, ne1);
        *ok = false;
        return NULL;
    }
    return t;
}

// a vector of exactly n values, as f32
static float *clef_vec(gguf_file *g, const char *name, int n, bool *ok) {
    gguf_tensor *t = clef_mat(g, name, n, 1, ok);
    return t ? tensor_to_f32(t, n, ok) : NULL;
}

// a LayerNorm's weight and bias under `base`
static void clef_norm_bind(gguf_file *g, clef_norm *nm, const char *base, int n,
                           bool *ok) {
    char name[160];
    snprintf(name, sizeof name, "%s.weight", base);
    nm->w = clef_vec(g, name, n, ok);
    snprintf(name, sizeof name, "%s.bias", base);
    nm->b = clef_vec(g, name, n, ok);
}

static void clef_attn_bind(gguf_file *g, clef_attn *a, const char *prefix, int i,
                           int w, bool *ok) {
    char name[128];
    gguf_tensor **ws[] = { &a->wq, &a->wk, &a->wv, &a->wo };
    float **bs[] = { &a->bq, &a->bk, &a->bv, &a->bo };
    const char *part[] = { "q", "k", "v", "o" };
    for (int k = 0; k < 4; k++) {
        snprintf(name, sizeof name, "dec.blk.%d.%s_%s.weight", i, prefix, part[k]);
        *ws[k] = clef_mat(g, name, w, w, ok);
        snprintf(name, sizeof name, "dec.blk.%d.%s_%s.bias", i, prefix, part[k]);
        *bs[k] = clef_vec(g, name, w, ok);
    }
}

static bool model_clef_bind(model_t *m, gguf_file *g, const char *arch) {
    char key[128];
    const char *type = gguf_get_str(g, AK("decision.type"), "clef");
    if (strcmp(type, "clef") != 0) {
        char shown[64];
        meta_printable(shown, sizeof shown, type);
        bind_err(m, "error: clef: decision head type '%s' is not the Clef "
                 "joint schema head\n", shown);
        return false;
    }
    struct clef_head *h = calloc(1, sizeof *h);
    if (!h) return false;
    h->hidden    = m->n_embd;
    h->n_routing = (int)gguf_get_u32(g, AK("decision.routing_block_count"), 0);
    h->n_joint   = (int)gguf_get_u32(g, AK("decision.block_count"), 0);
    h->n_head    = (int)gguf_get_u32(g, AK("decision.head_count"), 0);
    h->eps       = gguf_get_f32(g, AK("attention.layer_norm_epsilon"), 1e-5f);
    gguf_tensor *mem = gguf_find_tensor(g, "decision.proj_memory.weight");
    gguf_tensor *up0 = gguf_find_tensor(g, "dec.blk.0.ffn_up.weight");
    h->width = mem ? (int)mem->ne[1] : 0;
    h->n_ff  = up0 ? (int)up0->ne[1] : 0;
    if (h->n_routing < 0 || h->n_routing > 64 || h->n_joint < 0 || h->n_joint > 64 ||
        h->n_routing + h->n_joint == 0 || h->n_head <= 0 ||
        h->width <= 0 || h->width > MDL_DIM_MAX || h->width % h->n_head != 0 ||
        h->n_ff <= 0 || h->n_ff > MDL_DIM_MAX || !(h->eps > 0 && h->eps < 1)) {
        bind_err(m, "error: clef: invalid decision head geometry (routing %d, "
                 "blocks %d, heads %d, width %d, feedforward %d)\n", h->n_routing,
                 h->n_joint, h->n_head, h->width, h->n_ff);
        free(h);
        return false;
    }
    int E = h->hidden, W = h->width, F = h->n_ff;
    bool ok = true;
    h->blocks = calloc((size_t)(h->n_routing + h->n_joint), sizeof *h->blocks);
    if (!h->blocks) ok = false;
    for (int i = 0; ok && i < h->n_routing + h->n_joint; i++) {
        clef_block *b = &h->blocks[i];
        char name[128];
        if (i < h->n_routing) {
            snprintf(name, sizeof name, "dec.blk.%d.cross_attn_norm_kv", i);
            clef_norm_bind(g, &b->cross_norm_kv, name, W, &ok);
        } else {
            snprintf(name, sizeof name, "dec.blk.%d.attn_norm", i);
            clef_norm_bind(g, &b->self_norm, name, W, &ok);
            clef_attn_bind(g, &b->self_attn, "attn", i, W, &ok);
        }
        snprintf(name, sizeof name, "dec.blk.%d.cross_attn_norm", i);
        clef_norm_bind(g, &b->cross_norm, name, W, &ok);
        clef_attn_bind(g, &b->cross_attn, "cross_attn", i, W, &ok);
        snprintf(name, sizeof name, "dec.blk.%d.ffn_norm", i);
        clef_norm_bind(g, &b->ffn_norm, name, W, &ok);
        snprintf(name, sizeof name, "dec.blk.%d.ffn_up.weight", i);
        b->ffn_up = clef_mat(g, name, W, F, &ok);
        snprintf(name, sizeof name, "dec.blk.%d.ffn_up.bias", i);
        b->ffn_up_b = clef_vec(g, name, F, &ok);
        snprintf(name, sizeof name, "dec.blk.%d.ffn_down.weight", i);
        b->ffn_down = clef_mat(g, name, F, W, &ok);
        snprintf(name, sizeof name, "dec.blk.%d.ffn_down.bias", i);
        b->ffn_down_b = clef_vec(g, name, W, &ok);
    }
    clef_norm_bind(g, &h->hidden_norm, "decision.hidden_norm", E, &ok);
    clef_norm_bind(g, &h->option_summary_norm, "decision.option_summary_norm", W, &ok);
    clef_norm_bind(g, &h->field_norm, "decision.field_norm", W, &ok);
    clef_norm_bind(g, &h->option_norm, "decision.option_norm", W, &ok);
    h->proj_memory          = clef_mat(g, "decision.proj_memory.weight", E, W, &ok);
    h->proj_question        = clef_mat(g, "decision.proj_question.weight", E, W, &ok);
    h->proj_option_question = clef_mat(g, "decision.proj_option_question.weight", E, W, &ok);
    h->proj_global          = clef_mat(g, "decision.proj_global.weight", E, W, &ok);
    h->proj_option_context  = clef_mat(g, "decision.proj_option_context.weight", E, W, &ok);
    h->proj_option_lexical  = clef_mat(g, "decision.proj_option_lexical.weight", E, W, &ok);
    gguf_tensor *te = clef_mat(g, "token_types.weight", W, 3, &ok);
    if (te) h->type_embd = tensor_to_f32(te, 3 * W, &ok);
    h->scorer       = clef_mat(g, "decision.scorer.weight", 4 * W, W, &ok);
    h->scorer_b     = clef_vec(g, "decision.scorer.bias", W, &ok);
    h->scorer_out   = clef_mat(g, "decision.scorer_out.weight", W, 1, &ok);
    h->scorer_out_b = clef_vec(g, "decision.scorer_out.bias", 1, &ok);
    float *sc = clef_vec(g, "decision.scales", 3, &ok);
    if (sc && t_bind_dry) {
        // the one refusal a conversion's values decide: the fit's dry bind
        // has a placeholder, not the values, so it stays the load's
        free(sc);
    } else if (sc) {
        h->prior_scale = sc[0]; h->joint_scale = sc[1]; h->gate = sc[2];
        free(sc);
        // what the converter stores: exp(min(x, ln 100)) twice and a sigmoid
        if (!(h->prior_scale > 0 && h->prior_scale <= 100.0001f) ||
            !(h->joint_scale > 0 && h->joint_scale <= 100.0001f) ||
            !(h->gate >= 0 && h->gate <= 1)) {
            bind_err(m, "error: clef: decision.scales [%g, %g, %g] are not "
                     "two clamped exponentials and a sigmoid\n",
                     (double)h->prior_scale, (double)h->joint_scale, (double)h->gate);
            ok = false;
        }
    }
    if (!ok) { clef_head_free(h); return false; }
    m->clef = h;
    return true;
}

static bool mtp_alloc(model_t *m) {
    if (m->mtp_h) return true;
    const size_t E = (size_t)m->n_embd, B = (size_t)m->n_batch;
    const size_t HW = (size_t)m->mtp_hw, S = m->hyper_conn ? (size_t)m->hc_count : 1;
    m->mtp_h       = malloc(sizeof(float) * B * HW);
    m->mtp_tok     = malloc(sizeof(int32_t) * B);
    m->mtp_pending = calloc(HW, sizeof(float));
    m->mtp_cat     = malloc(sizeof(float) * B * S * 2 * E);
    m->mtp_logits  = malloc(sizeof(float) * (size_t)m->n_vocab);
    m->mtp_hid     = malloc(sizeof(float) * HW);
    m->mtp_hmix    = m->hyper_conn ? malloc(sizeof(float) * E) : NULL;
    m->mtp_res     = malloc(sizeof(float) * B * HW);
    if (!m->mtp_h || !m->mtp_tok || !m->mtp_pending || !m->mtp_cat || !m->mtp_res ||
        !m->mtp_logits || !m->mtp_hid || (m->hyper_conn && !m->mtp_hmix)) {
        fprintf(stderr, "mtp: out of memory for the head's buffers; drafts off\n");
        m->mtp_ready = false;
        return false;
    }
    m->mtp_logits_pos = -1;
    return true;
}

bool model_mtp_ready(const model_t *m) {
    // The head reads the backbone's residual rows: on the host out of m->x /
    // m->x_hc, on a CUDA backend out of the device's x_hc through the
    // device head (gpu_mtp_bound: a full split).
    return m->mtp_ready && (!m->gpu || gpu_mtp_bound(m));
}

// The hidden the head pairs with the next token is row `b` of the forward
// that just ran: a host pointer on the CPU path, a device copy otherwise.
void model_mtp_note_row(model_t *m, int b) {
    if (!m->mtp_ready) return;
    if (m->gpu && gpu_mtp_bound(m)) {
        if (!mtp_alloc(m)) return;
        gpu_mtp_note_row(m, b);
        return;
    }
    model_mtp_note_hidden(m, model_hidden_row(m, b));
}

void model_mtp_reset(model_t *m, int pos) {
    if (!m->mtp_ready || !mtp_alloc(m)) return;
    m->mtp_qn = 0;
    m->mtp_pos = pos;
    m->mtp_logits_pos = -1;
    // pos == 0: the first pair has no earlier position; its h is zero, as in
    // the reference driver. pos > 0 (a rewind onto a kept prefix): the
    // residual that produced position pos-1 went away with the forward that
    // made it, so the pending h is whatever the previous run left -- one
    // provisional-quality pair at position pos. Only acceptance can notice.
    if (pos == 0) {
        memset(m->mtp_pending, 0, sizeof(float) * (size_t)m->mtp_hw);
        if (m->gpu && gpu_mtp_bound(m)) gpu_mtp_reset_pending(m);
    }
}

// The head's input rows: per token, S rows (one, or one per hyper-connection
// stream) of [enorm(embed(tok)) ; hnorm_c(h_c)], projected by the one
// eh_proj into the block's own residual rows (mtp_res).
NUM_STAGE void mtp_inputs(model_t *m, const float *h, size_t h_stride,
                          const int32_t *tok, int n) {
    const int E = m->n_embd;
    const int S = m->hyper_conn ? m->hc_count : 1;
    for (int b = 0; b < n; b++) {
        float *cat = m->mtp_cat + (size_t)b * S * 2 * E;
        embed_row(m, m->mtp_embd, tok[b], cat, E);
        rmsnorm(cat, cat, m->mtp_enorm_w, E, m->rms_eps);
        for (int c = 1; c < S; c++)
            memcpy(cat + (size_t)c * 2 * E, cat, sizeof(float) * (size_t)E);
        const float *hb = h + (size_t)b * h_stride;
        for (int c = 0; c < S; c++)
            rmsnorm(cat + (size_t)c * 2 * E + E, hb + (size_t)c * E,
                    m->mtp_hnorm_w + (size_t)c * E, E, m->rms_eps);
    }
    float *res = m->mtp_res;   // [n][S*E]
    matvec_b(m->tp, res, E, m->mtp_eh_proj, m->mtp_cat, 2 * E, 2 * E, E,
             NULL, n * S);
}

// The predictor block (index n_layer) as an ordinary layer over its own KV
// region and its own residual rows.
static void mtp_block(model_t *m, int n, int pos) {
    float *res = m->mtp_res;
    // the block runs over its own residual rows: a drain can happen in the
    // middle of the engine's note/feed walk over a fresh batch (the queue
    // fills at n_batch), and the trunk's rows it still has to note must stay
    // intact. forward_layer reads the residual through m->x_hc / m->x, so
    // those pointers are swapped for the duration (head_norm_row's trick).
    float *save_x = m->x, *save_xhc = m->x_hc;
    if (m->hyper_conn) m->x_hc = res; else m->x = res;
    forward_layer(m, m->n_layer, n, pos, 0);
    m->x = save_x; m->x_hc = save_xhc;
}

// The head over the last row: its norm (the shared head norm, or the
// backbone's output norm; on hyper-connections the block's own stream mix),
// then the LM head into mtp_logits. mtp_hid keeps the row the next chained
// step reads.
NUM_STAGE void mtp_head(model_t *m, int n) {
    const int E = m->n_embd;
    const int S = m->hyper_conn ? m->hc_count : 1;
    const float *res = m->mtp_res;
    const float *last = res + (size_t)(n - 1) * S * E;
    if (m->hyper_conn) {
        // the next chained step reads the wide residual; the head reads it
        // through the block's own stream mixer
        memcpy(m->mtp_hid, last, sizeof(float) * (size_t)S * E);
        float *save = m->x_hc;   // hc_mix walks x_hc from row 0
        m->x_hc = (float *)last;
        hc_mix(m, m->mtp_head_norm_w, m->mtp_hc_head_down, m->mtp_hc_head_up,
               NULL, m->mtp_hmix, E, 1);
        m->x_hc = save;
        matvec_b(m->tp, m->mtp_logits, m->n_vocab, m->mtp_head, m->mtp_hmix, E, E,
                 m->n_vocab, NULL, 1);
    } else {
        const float *hnw = m->mtp_head_norm_w ? m->mtp_head_norm_w : m->out_norm_w;
        rmsnorm(m->mtp_hid, last, hnw, E, m->rms_eps);
        matvec_b(m->tp, m->mtp_logits, m->n_vocab, m->mtp_head, m->mtp_hid, E, E,
                 m->n_vocab, NULL, 1);
    }
}

// Run n pairs (h rows, tokens) through the head at positions pos..pos+n-1,
// writing their KV slots; want_logits computes the last row's head output.
static bool mtp_run(model_t *m, const float *h, size_t h_stride,
                    const int32_t *tok, int n, int pos, bool want_logits) {
    if (n < 1 || n > m->n_batch || pos < 0 || pos + n > m->n_ctx) return false;
    double dt_m0 = dbg_time_on() ? dt_now() : 0;
    mtp_inputs(m, h, h_stride, tok, n);
    mtp_block(m, n, pos);
    if (want_logits) {
        mtp_head(m, n);
        m->mtp_logits_pos = pos + n;
    }
    if (dbg_time_on()) { dt_mtp_t += dt_now() - dt_m0; dt_mtp_n++; dt_mtp_rows += n; }
    return true;
}

static bool mtp_drain(model_t *m, bool want_logits) {
    if (m->mtp_qn == 0) return true;
    bool ok;
    if (m->gpu && gpu_mtp_bound(m)) {
        // the device head takes a tile (64 rows) at a time
        ok = true;
        for (int off = 0; ok && off < m->mtp_qn; off += 64) {
            int c = m->mtp_qn - off < 64 ? m->mtp_qn - off : 64;
            ok = gpu_mtp_run(m, false, off, m->mtp_tok + off, c, m->mtp_pos + off,
                             want_logits && off + c == m->mtp_qn);
        }
    } else {
        ok = mtp_run(m, m->mtp_h, (size_t)m->mtp_hw, m->mtp_tok, m->mtp_qn,
                     m->mtp_pos, want_logits);
    }
    if (ok && want_logits && m->gpu && gpu_mtp_bound(m)) m->mtp_logits_pos = m->mtp_pos + m->mtp_qn;
    m->mtp_pos += m->mtp_qn;
    m->mtp_qn = 0;
    return ok;
}

bool model_mtp_feed(model_t *m, int32_t tok) {
    if (!m->mtp_ready || !mtp_alloc(m)) return false;
    if (m->mtp_qn == m->n_batch && !mtp_drain(m, false)) return false;
    if (m->mtp_pos + m->mtp_qn >= m->n_ctx) return false;
    if (m->gpu && gpu_mtp_bound(m)) {
        if (!gpu_mtp_queue_pending(m, m->mtp_qn)) return false;
    } else {
        memcpy(m->mtp_h + (size_t)m->mtp_qn * m->mtp_hw, m->mtp_pending,
               sizeof(float) * (size_t)m->mtp_hw);
    }
    m->mtp_tok[m->mtp_qn++] = tok;
    return true;
}

void model_mtp_note_hidden(model_t *m, const float *h) {
    if (!m->mtp_ready || !h || !mtp_alloc(m)) return;
    memcpy(m->mtp_pending, h, sizeof(float) * (size_t)m->mtp_hw);
}

// RUNNER_MTP_DUMP=path: one line per head logits vector (position, argmax,
// its logit, the top-2 gap and a checksum), the same on every backend, so
// the device head can be compared against the CPU head on a fixture whose
// drafts are never accepted. Off by default, one cached getenv.
static void mtp_dump(const model_t *m, const float *lg, int pos, const char *how) {
    static plat_env_file f;   // any slot may ask first (compat.h)
    FILE *fp = plat_env_file_get(&f, "RUNNER_MTP_DUMP");
    if (!fp || !lg) return;
    int a = 0, b = -1; double sum = 0;
    for (int i = 0; i < m->n_vocab; i++) {
        sum += lg[i];
        if (lg[i] > lg[a]) { b = a; a = i; } else if (b < 0 || lg[i] > lg[b]) b = i;
    }
    fprintf(fp, "%s pos %d argmax %d %.6f gap %.6f sum %.4f\n", how, pos, a, lg[a], b >= 0 ? lg[a] - lg[b] : 0.0f, sum);
    fflush(fp);
}

float *model_mtp_draft_logits(model_t *m) {
    if (!model_mtp_ready(m) || !mtp_alloc(m)) return NULL;
    if (m->mtp_qn > 0 && !mtp_drain(m, true)) return NULL;
    float *lg = m->mtp_logits_pos == m->mtp_pos ? m->mtp_logits : NULL;
    mtp_dump(m, lg, m->mtp_pos, "draft");
    return lg;
}

static float *mtp_step_run(model_t *m, const float *h, int32_t tok, int pos) {
    if (!model_mtp_ready(m) || !h || m->mtp_qn != 0) return NULL;
    if (m->gpu && gpu_mtp_bound(m)) {
        // h is the device-resident chained hidden (model_mtp_hidden returns a
        // non-NULL host handle so the engine's chain reads the same way)
        if (!gpu_mtp_run(m, true, 0, &tok, 1, pos, true)) return NULL;
        m->mtp_logits_pos = pos + 1;
        mtp_dump(m, m->mtp_logits, pos + 1, "step");
        return m->mtp_logits;
    }
    bool ran = mtp_run(m, h, 0, &tok, 1, pos, true);
    if (!ran) return NULL;
    mtp_dump(m, m->mtp_logits, pos + 1, "step");
    return m->mtp_logits;
}

float *model_mtp_step(model_t *m, const float *h, int32_t tok, int pos) {
    float *lg = mtp_step_run(m, h, tok, pos);
    if (lg) route_ran(m, RP_MTP, 1);
    return lg;
}

const float *model_mtp_hidden(const model_t *m) { return m->mtp_hid; }
int model_mtp_position(const model_t *m) { return m->mtp_pos + m->mtp_qn; }

float *model_forward(model_t *m, int token, int pos) {
    int32_t t = token;
    if (!tprof_enabled() || m->gpu) return model_forward_batch(m, &t, 1, pos, true);
    tprof_step_begin();
    float *lg = model_forward_batch(m, &t, 1, pos, true);
    tprof_step_end();
    return lg;
}

bool model_forward_failed(const model_t *m) {
    return m && (m->kv_sync_failed || (m->ink2 && model_inkling2_device_failed(m)));
}

bool model_forward_errored(const model_t *m) {
    return m && (m->kv_sync_failed || (m->ink2 && !model_inkling2_last_ok(m)));
}

// ------------------------------------------------ continuous batching (Phase 6)
//
// The host half of the batched decode primitive: it owns the sequence list and
// the fallback, and it owns the decision of when a microbatch is worth forming.
// The arithmetic lives in the backend (gpu_batch_* in cuda.c), because that is
// the only place a decode step for N sequences can actually be *one* pass over
// the weights.
//
// The fallback is the whole reason this layer exists as a type rather than as a
// free function. Without a batching backend — CPU, Metal, partial offload, a
// model whose quant types have no batched kernel — the answer is still correct,
// it is just computed one sequence at a time. Callers get one API and one code
// path, and a scheduler written against it keeps working on a laptop.
struct model_batch {
    model_t **seqs;
    int       n;
    gpu_batch *gb;      // NULL = decode sequentially
    float    *hold;     // [n][n_vocab]: rows of every microbatch but the last
    char      decline_why[256];
    unsigned long long last_batched_steps;
    unsigned long long last_batched_seqs;
    unsigned long long last_solo_steps;
};

int model_batch_max(void) {
    return MODEL_BATCH_MAX;
}

static model_batch *model_batch_alloc(model_t **seqs, int n) {
    if (n < 1) return NULL;
    model_batch *b = calloc(1, sizeof(model_batch));
    if (!b) return NULL;
    b->seqs = malloc(sizeof(model_t *) * (size_t)n);
    if (!b->seqs) { free(b); return NULL; }
    memcpy(b->seqs, seqs, sizeof(model_t *) * (size_t)n);
    b->n = n;
    return b;
}

model_batch *model_batch_create_declined(model_t **seqs, int n, const char *why) {
    model_batch *b = model_batch_alloc(seqs, n);
    if (!b) return NULL;
    snprintf(b->decline_why, sizeof(b->decline_why), "%s",
             (why && why[0]) ? why : "microbatch declined");
    return b;
}

model_batch *model_batch_create(model_t **seqs, int n) {
    model_batch *b = model_batch_alloc(seqs, n);
    if (!b) return NULL;
    // A NULL gb is not a failure: it means this build, backend or model has
    // no microbatch, and every decode falls through to the sequential path.
    // Inkling 2 owns its own engine (leaving m->gpu NULL even on CUDA), so
    // name it before asking the generic GPU backend.
    if (seqs[0] && seqs[0]->ink2) {
        snprintf(b->decline_why, sizeof(b->decline_why),
                 "Inkling 2 runs one stream at a time (no decode microbatch)");
        return b;
    }
    // R4.40: two LongRoPE sequences can be on different factor sets. A
    // backend whose microbatch rotates every column from one table decodes
    // such a model's sequences one by one, the same bits; CUDA's rotates each
    // column with its own set's table (R4.40.3, gpu_batch_rope_sets_ok).
    if (seqs[0] && seqs[0]->rope_long_from > 0 && !gpu_batch_rope_sets_ok()) {
        snprintf(b->decline_why, sizeof(b->decline_why),
                 "LongRoPE dual factor sets not supported in this backend's microbatch");
        return b;
    }
    b->gb = gpu_batch_create(seqs, n, b->decline_why, sizeof(b->decline_why));
    if (!b->gb && !b->decline_why[0])
        snprintf(b->decline_why, sizeof(b->decline_why), "backend declined microbatch");
    return b;
}

bool model_batch_engaged(const model_batch *b) {
    return b && b->gb && !gpu_batch_is_orphaned(b->gb);
}

const char *model_batch_decline_reason(const model_batch *b) {
    if (!b) return "no batch context";
    if (b->gb) {
        if (gpu_batch_is_orphaned(b->gb))
            return "device batch orphaned after runtime GPU failure";
        return "";
    }
    return b->decline_why[0] ? b->decline_why : "microbatch declined";
}

void model_batch_last_counts(const model_batch *b,
                             unsigned long long *batched_steps,
                             unsigned long long *batched_seqs,
                             unsigned long long *solo_steps) {
    if (batched_steps) *batched_steps = b ? b->last_batched_steps : 0;
    if (batched_seqs)  *batched_seqs  = b ? b->last_batched_seqs  : 0;
    if (solo_steps)    *solo_steps    = b ? b->last_solo_steps    : 0;
}

void model_batch_free(model_batch *b) {
    if (!b) return;
    gpu_batch_free(b->gb);
    free(b->hold);
    free(b->seqs);
    free(b);
}

bool model_batch_decode(model_batch *b, const int *idx, const int32_t *tok,
                        const int *pos, int n, float **out) {
    if (!b || n < 1) return false;
    b->last_batched_steps = 0;
    b->last_batched_seqs  = 0;
    b->last_solo_steps    = 0;
    for (int i = 0; i < n; i++)
        if (idx[i] < 0 || idx[i] >= b->n) return false;

    // Split into microbatches the backend can take in one launch. A caller
    // with more ready sequences than MODEL_BATCH_MAX gets consecutive passes
    // rather than an error, so the scheduler above never has to know the size.
    int done = 0;
    while (done < n) {
        int take = n - done;
        if (take > MODEL_BATCH_MAX) take = MODEL_BATCH_MAX;
        // A sequence whose forward failed at runtime gave up its backend
        // after this batch was made over every slot (gpu_runtime_failure):
        // it has no device cache for the batch to store into or attend
        // over, so a step it is part of is the sequential one (R6.68.93;
        // the batch read the cache through its NULL backend and the server
        // died).
        // a lead that gave up its backend since the last step (any failed
        // forward) leaves the batch nothing to step with: its device side goes
        gpu_batch_release_orphaned(b->gb);
        bool on_device = b->gb != NULL;
        for (int i = done; on_device && i < done + take; i++)
            if (!b->seqs[idx[i]]->gpu) on_device = false;
        bool ok = on_device && gpu_batch_decode(b->gb, idx + done, tok + done,
                                                pos + done, take, out + done);
        if (!ok && on_device && gpu_batch_failed_stepped(b->gb)) {
            // R3.82: the step ran and failed, so a member's device recurrent
            // state may be past the step's input, and decoding it again there
            // would step it twice. Each member is recovered as the solo
            // protocol recovers a failed forward: its pre-step snapshot to the
            // host, every copy checked, then the backend released; the
            // fallback below computes the step once, on the CPU. A snapshot
            // that cannot be read back leaves no verified state: the step
            // fails, serving no logits and stepping no member again (the
            // scheduler stops these sequences).
            // The batch holds its own reference to the members' shared device
            // data, so these releases cannot free it under the batch; once the
            // lead has released its backend the batch gives its device side
            // back too, rather than keep the upload resident until it is freed.
            bool rescued = true;
            for (int i = done; i < done + take; i++) {
                model_t *m = b->seqs[idx[i]];
                if (!m->gpu) continue;
                if (!gpu_recurrent_rescue(m)) {
                    fprintf(stderr, "gpu: a failed decode microbatch step: a sequence's pre-step "
                            "recurrent state could not be read back; failing the step\n");
                    rescued = false;
                    break;
                }
                gpu_runtime_failure(m);
            }
            gpu_batch_release_orphaned(b->gb);
            if (!rescued) return false;
        }
        if (ok) {
            // The backend returns raw logits, exactly as gpu_forward_batch
            // does; the head transforms live here for both paths so a batched
            // step and a solo step cannot drift apart on them.
            for (int i = done; i < done + take; i++) {
                model_t *m = b->seqs[idx[i]];
                if (gpu_batch_tiles_used(b->gb)) {
                    m->route_micro_tiles_seen = true;
                    // R3.72: the step's position and width, for the receipt's
                    // schedule. A failed allocation leaves the turn without
                    // a schedule, which --verify refuses: never a wrong one.
                    if (!m->micro_steps && (m->micro_steps = malloc(sizeof *m->micro_steps)))
                        micro_sched_reset(m->micro_steps);
                    if (m->micro_steps) micro_sched_add(m->micro_steps, pos[i], take);
                }
                apply_head_transforms(m, out[i]);
                model_kv_ring_note(m, pos[i], 1);
                route_ran(m, RP_MICRO, take);
            }
            // The backend's logit rows live in ONE buffer per batch that the
            // next microbatch overwrites, and the caller reads out[] only
            // after the whole step. Copy every microbatch but the last out of
            // the way first. Until 2026-10-03 nothing did, so a step with
            // more than MODEL_BATCH_MAX ready sequences handed the first
            // microbatch's rows the second one's logits: one request sampled
            // from another request's distribution (the lab's 16-slot CUDA
            // server, garbled code under staggered load; 4 of 12 on Metal).
            if (done + take < n) {
                int nv = b->seqs[idx[done]]->n_vocab;
                if (!b->hold)
                    b->hold = malloc(sizeof(float) * (size_t)b->n * (size_t)nv);
                if (!b->hold) return false;
                for (int i = done; i < done + take; i++) {
                    float *dst = b->hold + (size_t)i * (size_t)nv;
                    memcpy(dst, out[i], sizeof(float) * (size_t)nv);
                    out[i] = dst;
                }
            }
            if (take >= 2) {
                b->last_batched_steps += 1;
                b->last_batched_seqs  += (unsigned long long)take;
            } else {
                // Single-sequence shortcut (e.g. CUDA gpu_forward_batch at n=1)
                // did not run a multi-sequence microbatch.
                b->last_solo_steps += 1;
            }
        }
        if (!ok) {
            // Sequential fallback. Also the recovery path: a backend that
            // fails mid-run has already released its GPU state, and these
            // forwards land on the CPU without the caller noticing.
            // A member whose forward returns no row (an inkling2_loop instance
            // the device failed under) is that member's failure alone: out[i]
            // stays NULL for it, and the others still get their rows. Ending
            // the whole step there ended every co-batched request with it.
            for (int i = done; i < done + take; i++)
                out[i] = model_forward(b->seqs[idx[i]], tok[i], pos[i]);
            // R3.82.1 (#965 third look): if the lead lost its backend inside
            // the solo fallback loop (e.g. a 1-member round on the last token
            // of the last request), release the batch's device side and upload
            // reference now rather than holding them until the next decode.
            gpu_batch_release_orphaned(b->gb);
            b->last_solo_steps += (unsigned long long)take;
        }
        done += take;
    }
    return true;
}

// mean-pooled, L2-normalized embedding of toks (final layer, output-normed).
// Clobbers KV slots [0, n) — the caller owns resetting its engine state.
bool model_pooling_supported(const model_t *m) {
    return m->pooling_type == MODEL_POOL_NONE ||
           m->pooling_type == MODEL_POOL_MEAN ||
           m->pooling_type == MODEL_POOL_LAST;
}

const char *model_pooling_name(uint32_t pooling_type) {
    switch (pooling_type) {
        case MODEL_POOL_NONE: return "none";
        case MODEL_POOL_MEAN: return "mean";
        case MODEL_POOL_CLS:  return "cls";
        case MODEL_POOL_LAST: return "last";
        case MODEL_POOL_RANK: return "rank";
        default:              return "unknown";
    }
}

// A forward whose caller reads every position's final residual from m->x
// (model_embed, model_hidden_states). A partial split leaves those rows in x
// at its boundary; a fully offloaded backend hands them back when asked
// (want_hidden) if it can (gpu_hidden_rows_ok), and one that cannot is set
// aside so the forward runs on the CPU. Set aside only for this forward: no
// device forward runs meanwhile, so nothing can release the backend under
// the saved pointer.
static void *hidden_rows_begin(model_t *m) {
    void *save_gpu = NULL;
    if (m->gpu && m->gpu_layers >= m->n_layer && !gpu_hidden_rows_ok(m)) {
        save_gpu = m->gpu;
        m->gpu = NULL;
    }
    m->want_hidden = true;
    return save_gpu;
}

static void hidden_rows_end(model_t *m, void *save_gpu) {
    m->want_hidden = false;
    if (save_gpu) m->gpu = save_gpu;
}

bool model_embed(model_t *m, const int32_t *toks, int n, float *out,
                 bool (*stop)(void *), void *stop_ud) {
    // inkling2_loop has no hidden rows here: its engine keeps its own, and
    // m->x is never written (the server refuses the request before this)
    if (m->ink2 || n <= 0 || n > m->n_ctx || !model_pooling_supported(m)) return false;
    model_rope_for_len(m, n);   // R4.40: one sequence of n tokens
    bool last = m->pooling_type == MODEL_POOL_LAST;
    memset(out, 0, sizeof(float) * m->n_embd);
    float *tmp = malloc(sizeof(float) * m->n_embd);
    if (!tmp) return false;
    void *save_gpu = hidden_rows_begin(m);
    for (int i = 0; i < n; ) {
        if (stop && stop(stop_ud)) {
            free(tmp);
            hidden_rows_end(m, save_gpu);
            return false;
        }
        int chunk = n - i < m->n_batch ? n - i : m->n_batch;
        model_forward_batch(m, toks + i, chunk, i, false);
        // last-token pooling reads only the final position of the final
        // chunk; the earlier chunks still run, for the KV they leave behind
        for (int b = last ? (i + chunk == n ? chunk - 1 : chunk) : 0;
             b < chunk; b++) {
            xnorm(m, tmp, m->x + (size_t)b * m->n_embd, m->out_norm_w,
                  m->out_norm_b, m->n_embd, m->rms_eps);
            for (int j = 0; j < m->n_embd; j++) out[j] += tmp[j];
        }
        i += chunk;
    }
    free(tmp);
    hidden_rows_end(m, save_gpu);
    float ss = 0;
    int pooled = last ? 1 : n;
    for (int j = 0; j < m->n_embd; j++) { out[j] /= pooled; ss += out[j] * out[j]; }
    if (ss > 0) {
        float inv = 1.0f / sqrtf(ss);
        for (int j = 0; j < m->n_embd; j++) out[j] *= inv;
    }
    return true;
}

// The rows model_embed pools, kept: every position's residual after the last
// layer, through the output norm, from the device or the CPU as
// hidden_rows_begin decides.
bool model_hidden_states(model_t *m, const int32_t *toks, int n, float *out) {
    if (m->ink2) return false;   // no hidden rows here (model_embed)
    if (n <= 0 || n > m->n_ctx || m->hyper_conn) return false;
    model_rope_for_len(m, n);   // R4.40: one sequence of n tokens
    void *save_gpu = hidden_rows_begin(m);
    for (int i = 0; i < n; ) {
        int chunk = n - i < m->n_batch ? n - i : m->n_batch;
        model_forward_batch(m, toks + i, chunk, i, false);
        for (int b = 0; b < chunk; b++)
            xnorm(m, out + (size_t)(i + b) * m->n_embd,
                  m->x + (size_t)b * m->n_embd, m->out_norm_w, m->out_norm_b,
                  m->n_embd, m->rms_eps);
        i += chunk;
    }
    hidden_rows_end(m, save_gpu);
    return true;
}

void model_matmul(model_t *m, float *y, int y_stride, const gguf_tensor *w,
                  const float *x, int x_stride, int n_in, int n_out,
                  const float *bias, int n_batch) {
    matvec_b(m->tp, y, y_stride, w, x, x_stride, n_in, n_out, bias, n_batch);
}

// R8.24.1 B5: the head through the host's own code, for the device twin's
// gate. model_head_fw_ref: apply_head_transforms on one row of V logits in
// place, then train_row_lse as the taped forward's loss reads it; *z_target
// is the transformed target logit. model_head_bw_ref: head_rows_bw's
// per-row adjoint without a teacher, on rows of V logits in place, through
// head_rows_bw itself (its product into dhn and the out-norm adjoint run on a
// placeholder head of width 4 and are discarded); row r's target is
// targets[r] and its weight pos_w[r] (pos_w may be NULL).
double model_head_fw_ref(float *logits, int V, float logit_scale, float softcap,
                         const int32_t *suppress, int n_suppress, int target,
                         float *z_target) {
    model_t mm;
    memset(&mm, 0, sizeof(mm));
    mm.n_vocab = V;
    mm.logit_scale = logit_scale;
    mm.logit_softcap = softcap;
    mm.suppress = (int32_t *)suppress;
    mm.n_suppress = n_suppress;
    apply_head_transforms(&mm, logits);
    *z_target = logits[target];
    return train_row_lse(logits, V);
}
bool model_head_bw_ref(float *probs, int V, int rows, float logit_scale, float softcap,
                       const int32_t *suppress, int n_suppress, const int32_t *targets,
                       const float *pos_w) {
    enum { E = 4 };
    model_t mm;
    memset(&mm, 0, sizeof(mm));
    mm.n_embd = E;
    mm.n_vocab = V;
    mm.logit_scale = logit_scale;
    mm.logit_softcap = softcap;
    mm.suppress = (int32_t *)suppress;
    mm.n_suppress = n_suppress;
    mm.rms_eps = 1e-6f;
    float *w = calloc((size_t)E * V, sizeof(float));
    float *tape = calloc((size_t)rows * E, sizeof(float)), *onw = malloc(sizeof(float) * E);
    float *dhn = calloc((size_t)rows * E, sizeof(float)), *dx = calloc((size_t)rows * E, sizeof(float));
    int32_t *toks = calloc((size_t)rows + 1, sizeof(int32_t));
    int *tmap = malloc(sizeof(int) * (size_t)rows);
    float *thb = softcap > 0 ? malloc(sizeof(float) * (size_t)rows * V) : NULL;
    bool ok = w && tape && onw && dhn && dx && toks && tmap && (softcap <= 0 || thb);
    gguf_tensor out;
    memset(&out, 0, sizeof(out));
    if (ok) {
        for (int i = 0; i < E; i++) onw[i] = 1.0f;
        for (int r = 0; r < rows; r++) { tmap[r] = r; toks[r + 1] = targets[r]; }
        out.type = T_F32;
        out.n_dims = 2;
        out.ne[0] = E;
        out.ne[1] = (uint64_t)V;
        out.data = w;
        out.nbytes = sizeof(float) * (uint64_t)E * (uint64_t)V;
        out.scale = 1.0f;
        mm.output = &out;
        mm.out_norm_w = onw;
        mm.tape = tape;
        mm.tape_T = rows;
        ok = head_rows_bw(&mm, toks, rows, pos_w, NULL, probs, thb, dhn, tmap, rows, dx);
    }
    free(w); free(tape); free(onw); free(dhn); free(dx); free(toks); free(tmap); free(thb);
    return ok;
}

// R8.24.1 B7: AdamW through the host's own code, for the device twin's gate:
// adam_buf over n parameters
void model_adam_ref(float *th, const float *g, float *mo, float *vo, size_t n, float lr,
                    float b1, float b2, float eps, float wd, float bc1, float bc2) {
    adam_buf(th, g, mo, vo, n, lr, b1, b2, eps, wd, bc1, bc2);
}
