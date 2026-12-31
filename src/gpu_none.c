// GPU backend stub for platforms without one.
// CUDA (cuda.c) and Metal (metal.m) implement this same interface.
#include "gpu.h"
#include <stdio.h>
#include <stdlib.h>

bool gpu_available(char *name, int cap) {
    (void)name; (void)cap;
    return false;
}

bool gpu_device_id(char *id, int cap) {
    (void)id; (void)cap;
    return false;   // no GPU, so nothing to account for and nothing to name
}

bool gpu_unified_memory(void) { return false; }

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
    (void)free_bytes; (void)total_bytes;
    return false;
}

// No device, so no device-side fit ceiling distinct from ordinary RAM. main.c
// calls this on the --caps path, so its absence was not a cosmetic gap: this
// file could not link a runner at all.
bool gpu_max_working_set(size_t *bytes) {
    (void)bytes;
    return false;
}

const char *gpu_shader_source_sha(void) { return NULL; }   // no shaders here
const char *gpu_compute_capability(void) { return NULL; }

bool gpu_kv_q8_ok(void) {
    return false;   // no backend here; the CPU path handles q8 on its own
}
bool gpu_kv_fp4_ok(void) {
    return false;
}
bool gpu_kv_f32_ok(void) {
    return false;
}

bool gpu_quant_ok(int type) {
    (void)type;
    return false;   // no kernels at all, so --caps advertises an empty GPU list
}

// No GPU, so no tensor-core GEMM to force and none ever dispatched. Present so
// the TC tolerance gate links against a CPU-only build.
void gpu_tc_force(int on) { (void)on; }
unsigned long gpu_tc_dispatches(void) { return 0; }
unsigned long gpu_tc_dispatches_type(int type) { (void)type; return 0; }
bool gpu_tc_takes(const model_t *m, int type) { (void)m; (void)type; return false; }
bool gpu_prefill_twin16(const model_t *m, int type) { (void)m; (void)type; return false; }
int gpu_prefill_route(const model_t *m, int type, int batch, bool scaled) {
    (void)m; (void)type; (void)batch; (void)scaled; return GPU_PREFILL_NONE;
}
int gpu_prefill_route_shape(const model_t *m, int type, int n_in, int n_out, int batch, bool scaled) {
    (void)m; (void)type; (void)n_in; (void)n_out; (void)batch; (void)scaled; return GPU_PREFILL_NONE;
}
unsigned long gpu_tc2_dispatches(void) { return 0; }
unsigned long gpu_i8_dispatches(void) { return 0; }
unsigned long gpu_tc2_reused(void) { return 0; }
unsigned long gpu_tc2_80_dispatches(void) { return 0; }
unsigned long gpu_moe_twin_tiles(void) { return 0; }
void gpu_moe_twin_force(int on) { (void)on; }
unsigned long gpu_tc2_wide_dispatches(void) { return 0; }
void gpu_tc2_wide_force(int on) { (void)on; }
int gpu_prompt_window(const model_t *m) { (void)m; return 0; }
void gpu_route_pin(int mask) { (void)mask; }
int gpu_route_active(const model_t *m) { (void)m; return 0; }
void gpu_recur_seq_force(int on) { (void)on; }
unsigned long gpu_recur_seq_dispatches(void) { return 0; }
unsigned long gpu_exact_verify_tiles(void) { return 0; }
bool gpu_tc_type_has_kernel(int type) { (void)type; return false; }

// Same, for the fast decode matvec: the mv tolerance gate links here and
// reports "never dispatched" rather than failing to build.
void gpu_mv_force(int on) { (void)on; }
bool gpu_test_mv(model_t *m, gguf_tensor *w, const float *x, float *y,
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
unsigned long gpu_mv_dispatches(void) { return 0; }
unsigned long gpu_mv2_dispatches(void) { return 0; }

// Metal-only lever; present so the gate links and reports 'never here'.
void gpu_attn_coop_force(int on) { (void)on; }
unsigned long gpu_attn_coop_dispatches(void) { return 0; }
unsigned long gpu_attn_tile_dispatches(void) { return 0; }
unsigned long gpu_attn_tiled_dispatches(void) { return 0; }
unsigned long gpu_attn_tc_dispatches(void) { return 0; }
unsigned long gpu_attn_dec_gqa_dispatches(void) { return 0; }
unsigned long gpu_attn_dec_mla_dispatches(void) { return 0; }
unsigned long gpu_attn_tcw_mla_dispatches(void) { return 0; }
unsigned long gpu_kv_gather_tokens(void) { return 0; }
unsigned long gpu_attn_gqa_dispatches(void) { return 0; }
unsigned long gpu_kernel_dispatches(const char *kernel) { (void)kernel; return 0; }   // Metal's per-kernel count
int gpu_twin_refusals(void) { return 0; }   // Metal's load-time twin admission
unsigned long gpu_driver_load_attempts(void) { return 0; }   // no backend, no driver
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
unsigned long gpu_splitk_dispatches(void) { return 0; }
unsigned long gpu_splitk_twin_dispatches(void) { return 0; }
long gpu_live_buffers(void) { return -1; }
const char *gpu_module_failure(void) { return NULL; }

// Same, for the fused-vs-eager MoE routing gate.
void gpu_moe_eager_force(int on) { (void)on; }

bool gpu_moe_ok(void) {
    return false;   // no backend here at all
}

bool gpu_shared_weights_resident(const model_t *m) { (void)m; return false; }

bool gpu_removed_sublayers_ok(void) { return false; }
bool gpu_rope_sets_ok(void) { return false; }
void gpu_rope_changed(model_t *m) { (void)m; }
bool gpu_rope_table_in_use(const model_t *m, float *out, int n) { (void)m; (void)out; (void)n; return false; }
bool gpu_batch_rope_sets_ok(void) { return false; }
bool gpu_moe_route_caps(int *max_experts, int *max_used) {
    (void)max_experts; (void)max_used;
    return false;
}
bool gpu_qwen35_ok(void) { return false; }
bool gpu_qsa_ok(void) { return false; }

bool gpu_eseries_ok(void) {
    return false;
}

bool gpu_takes(const model_t *m, bool say) {
    (void)m; (void)say;
    return false;
}

bool gpu_init(model_t *m) {
    (void)m;
    return false;
}

bool gpu_forward_batch(model_t *m, const int32_t *tokens, int n, int pos,
                       bool want_logits, float **logits) {
    (void)m; (void)tokens; (void)n; (void)pos; (void)want_logits; (void)logits;
    return false;
}

void gpu_free(model_t *m) {
    (void)m;
}

// R3.68: this backend allocates its KV cache whole, so every row is ready
bool gpu_kv_reserve(model_t *m, int rows, char *why, size_t cap) {
    (void)m; (void)rows; (void)why; (void)cap;
    return true;
}
bool gpu_kv_rows(const model_t *m, int *mapped, int *step) {
    (void)m; (void)mapped; (void)step;
    return false;
}
bool gpu_partial_ran_all(const model_t *m) {
    (void)m;
    return false;
}
const char *gpu_last_error(const model_t *m) {
    (void)m;
    return "";
}

void gpu_disable(model_t *m) {
    m->gpu = NULL;
}

bool gpu_os_vidmem(const model_t *m, uint64_t *budget, uint64_t *usage,
                   uint64_t *nonlocal) {
    (void)m; (void)budget; (void)usage; (void)nonlocal;
    return false;
}

bool gpu_recurrent_download(model_t *m) { (void)m; return true; }
bool gpu_recurrent_upload(model_t *m) { (void)m; return true; }
bool gpu_recurrent_rollback_mark(model_t *m) { (void)m; return false; }
bool gpu_recurrent_rollback(model_t *m) { (void)m; return false; }
bool gpu_recurrent_restore_row(model_t *m, int r) { (void)m; (void)r; return false; }
bool gpu_mtp_bound(const model_t *m) { (void)m; return false; }
bool gpu_mtp_note_row(model_t *m, int row) { (void)m; (void)row; return false; }
bool gpu_mtp_queue_pending(model_t *m, int slot) { (void)m; (void)slot; return false; }
bool gpu_mtp_reset(model_t *m, int pos) { (void)m; (void)pos; return false; }
bool gpu_mtp_run(model_t *m, bool chained, int slot0, const int32_t *tok, int n, int pos, bool want_logits) {
    (void)m; (void)chained; (void)slot0; (void)tok; (void)n; (void)pos; (void)want_logits; return false;
}

// No backend, so no microbatch: model_batch_decode sees NULL and decodes the
// sequences one at a time, which is what this platform would have done anyway.
bool gpu_mvt(model_t *m, const gguf_tensor *w, const float *dy, float *dx,
             int n_in, int n_out, int batch) {
    (void)m; (void)w; (void)dy; (void)dx; (void)n_in; (void)n_out;
    (void)batch;
    return false;
}

bool gpu_train_init(model_t *m) { (void)m; return false; }
void gpu_train_free(model_t *m) { (void)m; }
// A build with no GPU backend never has m->gpu set, so model_lora_load never
// reaches this; it exists to keep the contract total.
bool gpu_mvcanon(model_t *m, const gguf_tensor *w, const float *x, float *y,
                 int n_in, int n_out) {
    (void)m; (void)w; (void)x; (void)y; (void)n_in; (void)n_out;
    return false;
}

bool gpu_lora_bind(model_t *m) { (void)m; return false; }
void gpu_lora_unbind(model_t *m) { (void)m; }

bool gpu_train_mvt(model_t *m, const gguf_tensor *w, const float *dy,
                   float *dx, int n_in, int n_out, int nb) {
    (void)m; (void)w; (void)dy; (void)dx; (void)n_in; (void)n_out; (void)nb;
    return false;
}

bool gpu_train_mvt0(model_t *m, const gguf_tensor *w, const float *dy,
                    float *dx, int n_in, int n_out, int nb) {
    (void)m; (void)w; (void)dy; (void)dx; (void)n_in; (void)n_out; (void)nb;
    return false;
}

long gpu_train_mvt_done(model_t *m) { (void)m; return 0; }

bool gpu_train_nc_mxfp4(model_t *m, const gguf_tensor *w, const void *xq, int rows, float *y, int n_in, int n_out,
                        bool act) {
    (void)m; (void)w; (void)xq; (void)rows; (void)y; (void)n_in; (void)n_out; (void)act;
    return false;
}

bool gpu_train_mm(model_t *m, const gguf_tensor *w, const float *x,
                  int x_stride, float *y, int y_stride, int n_in, int n_out,
                  const float *bias, int nb) {
    (void)m; (void)w; (void)x; (void)x_stride; (void)y; (void)y_stride;
    (void)n_in; (void)n_out; (void)bias; (void)nb;
    return false;
}

unsigned gpu_train_mm_parts(model_t *m, const gpu_mm_part *p, int np,
                            const float *x, int x_stride, int n_in, int nb) {
    (void)m; (void)p; (void)np; (void)x; (void)x_stride; (void)n_in; (void)nb;
    return 0;
}

bool gpu_train_pin(model_t *m, void *p, size_t bytes) {
    (void)m; (void)p; (void)bytes;
    return false;
}

void *gpu_train_host_buf(model_t *m, int slot, size_t bytes) {
    (void)m; (void)slot; (void)bytes;
    return NULL;
}

bool gpu_train_rmsnorm_check(model_t *m, const trn_args *a, const float *x,
                             const float *w, const float *dy, float *y, float *dx) {
    (void)m; (void)a; (void)x; (void)w; (void)dy; (void)y; (void)dx;
    return false;
}
bool gpu_train_rope_check(model_t *m, const trope_args *a, const float *fr, float *v) {
    (void)m; (void)a; (void)fr; (void)v;
    return false;
}
size_t gpu_train_res_avail(model_t *m) { (void)m; return 0; }
size_t gpu_train_scratch_bytes(void) { return 0; }
bool gpu_train_res_begin(model_t *m, int T) { (void)m; (void)T; return false; }
bool gpu_train_res_round(model_t *m, int n, int pos) { (void)m; (void)n; (void)pos; return false; }
bool gpu_train_res_bw_begin(model_t *m, const float *dx, int T) { (void)m; (void)dx; (void)T; return false; }
const char *gpu_train_res_head_begin(model_t *m, int rows) { (void)m; (void)rows; return "no CUDA device"; }
bool gpu_train_res_head(model_t *m, int n, int pos, const int *run_b, const int *run_len, int nruns,
                        const int32_t *targets, const float *pos_w, int nc, double *lse, float *z_target) {
    (void)m; (void)n; (void)pos; (void)run_b; (void)run_len; (void)nruns; (void)targets; (void)pos_w; (void)nc;
    (void)lse; (void)z_target;
    return false;
}
bool gpu_train_res_layer_bw(model_t *m, int l) { (void)m; (void)l; return false; }
bool gpu_train_res_bw_end(model_t *m) { (void)m; return false; }
bool gpu_train_res_dx_pull(model_t *m, float *dx, int T) { (void)m; (void)dx; (void)T; return false; }
bool gpu_train_add_check(model_t *m, const tadd_args *a, float *x, const float *y) {
    (void)m; (void)a; (void)x; (void)y;
    return false;
}
bool gpu_train_kv_store_check(model_t *m, const tkv_args *a, const float *src,
                              unsigned char *dst) {
    (void)m; (void)a; (void)src; (void)dst;
    return false;
}
bool gpu_train_adam_check(model_t *m, const tadam_args *a, float *th, const float *g,
                          float *mo, float *vo) {
    (void)m; (void)a; (void)th; (void)g; (void)mo; (void)vo;
    return false;
}
bool gpu_train_scale_check(model_t *m, float *g, size_t n, float f) {
    (void)m; (void)g; (void)n; (void)f;
    return false;
}
bool gpu_train_res_adam_ok(model_t *m) { (void)m; return false; }
bool gpu_train_res_optim_put(model_t *m, int l, int which, const float *ma, const float *va,
                             const float *mb, const float *vb) {
    (void)m; (void)l; (void)which; (void)ma; (void)va; (void)mb; (void)vb;
    return false;
}
bool gpu_train_res_optim_get(model_t *m, int l, int which, float *ma, float *va, float *mb,
                             float *vb) {
    (void)m; (void)l; (void)which; (void)ma; (void)va; (void)mb; (void)vb;
    return false;
}
int gpu_train_res_adam(model_t *m, float scale, const tadam_args *a, bool plant_nan) {
    (void)m; (void)scale; (void)a; (void)plant_nan;
    return -1;
}
bool gpu_train_site_ab_pull(model_t *m, int l, int which, float *a, float *b) {
    (void)m; (void)l; (void)which; (void)a; (void)b;
    return false;
}
bool gpu_train_head_check(model_t *m, const thead_args *a, float *z, const int32_t *targets,
                          const float *pos_w, const int32_t *suppress, double *lse,
                          float *z_target) {
    (void)m; (void)a; (void)z; (void)targets; (void)pos_w; (void)suppress; (void)lse;
    (void)z_target;
    return false;
}
bool gpu_train_attn_fw_check(model_t *m, const tattn_args *a, const void *kc,
                             const void *vc, const float *q, float *ao) {
    (void)m; (void)a; (void)kc; (void)vc; (void)q; (void)ao;
    return false;
}
bool gpu_train_ffn_check(model_t *m, int act, const float *g, const float *u,
                         const float *dh, float *h, float *dg, float *du, int n) {
    (void)m; (void)act; (void)g; (void)u; (void)dh; (void)h; (void)dg; (void)du; (void)n;
    return false;
}
bool gpu_train_lora_check(model_t *m, int r, int n_in, int n_out, int nb, float s,
                          const float *A, const float *B, const float *x,
                          const float *dy, float *y, float *ga, float *gb, float *dx) {
    (void)m; (void)r; (void)n_in; (void)n_out; (void)nb; (void)s; (void)A; (void)B;
    (void)x; (void)dy; (void)y; (void)ga; (void)gb; (void)dx;
    return false;
}
bool gpu_train_ffn_dev_ok(model_t *m) { (void)m; return false; }
bool gpu_train_site_push(model_t *m, int l, int which, const float *a,
                         const float *b, const float *ga, const float *gb,
                         int r, int n_in, int n_out, float s) {
    (void)m; (void)l; (void)which; (void)a; (void)b; (void)ga; (void)gb;
    (void)r; (void)n_in; (void)n_out; (void)s;
    return false;
}
bool gpu_train_site_pull(model_t *m, int l, int which, float *ga, float *gb) {
    (void)m; (void)l; (void)which; (void)ga; (void)gb;
    return false;
}
bool gpu_train_ffn_fw_norm(model_t *m, int l, const gguf_tensor *wg, const gguf_tensor *wu,
                           const gguf_tensor *wd, const float *nw, float eps, const float *x,
                           int x_stride, float *y, int y_stride, int E, int nff, int nb) {
    (void)m; (void)l; (void)wg; (void)wu; (void)wd; (void)nw; (void)eps; (void)x;
    (void)x_stride; (void)y; (void)y_stride; (void)E; (void)nff; (void)nb;
    return false;
}
bool gpu_train_ffn_fw(model_t *m, int l, const gguf_tensor *wg, const gguf_tensor *wu,
                      const gguf_tensor *wd, const float *x, int x_stride, float *y,
                      int y_stride, int E, int nff, int nb) {
    (void)m; (void)l; (void)wg; (void)wu; (void)wd; (void)x; (void)x_stride; (void)y;
    (void)y_stride; (void)E; (void)nff; (void)nb;
    return false;
}
bool gpu_train_ffn_recompute(model_t *m, int l, const gguf_tensor *wg,
                             const gguf_tensor *wu, const float *xn2, int E, int nff,
                             int T) {
    (void)m; (void)l; (void)wg; (void)wu; (void)xn2; (void)E; (void)nff; (void)T;
    return false;
}
bool gpu_train_ffn_bw(model_t *m, int l, const gguf_tensor *wg, const gguf_tensor *wu,
                      const gguf_tensor *wd, const float *dbr, float *dxn2, int E,
                      int nff, int T) {
    (void)m; (void)l; (void)wg; (void)wu; (void)wd; (void)dbr; (void)dxn2; (void)E;
    (void)nff; (void)T;
    return false;
}

void gpu_train_prof(model_t *m, double *t_mm, long *n_mm, double *t_mvt,
                    long *n_mvt, double *k_mm, double *k_mvt) {
    (void)m;
    *t_mm = *t_mvt = *k_mm = *k_mvt = 0;
    *n_mm = *n_mvt = 0;
}

double gpu_train_dev_wall(model_t *m) {
    (void)m;
    return 0;
}

bool gpu_train_dn_ok(model_t *m, const tdn_args *a) {
    (void)m; (void)a;
    return false;
}

bool gpu_train_dn_fw(model_t *m, const tdn_args *a, const float *cv,
                     const float *beta, const float *decay, float *state,
                     float *y) {
    (void)m; (void)a; (void)cv; (void)beta; (void)decay; (void)state; (void)y;
    return false;
}

bool gpu_train_dn_bw(model_t *m, const tdn_args *a, const float *cv,
                     const float *dy, float *dq, float *dk, float *dv,
                     float *dbeta, float *ddecay) {
    (void)m; (void)a; (void)cv; (void)dy; (void)dq; (void)dk; (void)dv;
    (void)dbeta; (void)ddecay;
    return false;
}

void gpu_train_dn_counts(model_t *m, long *dev, long *failed) {
    (void)m;
    *dev = *failed = 0;
}

bool gpu_train_dn_pull(model_t *m) {
    (void)m;
    return true;
}

void gpu_train_dn_reset(model_t *m) { (void)m; }

bool gpu_train_attn_bw(model_t *m, const tab_args *a, const void *kc,
                       const void *vc, const float *q, const float *dao,
                       float *dq, float *dk, float *dv) {
    (void)m; (void)a; (void)kc; (void)vc; (void)q; (void)dao; (void)dq;
    (void)dk; (void)dv;
    return false;
}

void gpu_train_attn_counts(model_t *m, long *dev, long *failed) {
    (void)m;
    *dev = *failed = 0;
}

void gpu_train_placement(model_t *m, int *on_dev, size_t *dev_bytes,
                         int *on_cpu, size_t *cpu_bytes, size_t *budget,
                         bool *budget_set) {
    (void)m;
    *on_dev = *on_cpu = 0;
    *dev_bytes = *cpu_bytes = *budget = 0;
    *budget_set = false;
}

bool gpu_spec_keep_ok(const model_t *m) { (void)m; return false; }
void gpu_kv_host_wrote(model_t *m, int lo) { (void)m; (void)lo; }
bool gpu_kv_sync_host(model_t *m, int upto) { (void)m; (void)upto; return true; }
void gpu_kv_dirty_range(const model_t *m, int *lo, int *hi) { (void)m; if (lo) *lo = 0; if (hi) *hi = 0; }
void gpu_test_set_kv_sync_fail(bool on) { (void)on; }
bool gpu_hidden_rows_ok(const model_t *m) { (void)m; return false; }
const char *gpu_route_detail(const model_t *m) { (void)m; return ""; }
float *gpu_spec_logits(model_t *m, int row) { (void)m; (void)row; return NULL; }

gpu_batch *gpu_batch_create(model_t **seqs, int n, char *why, size_t why_cap) {
    (void)seqs; (void)n;
    if (why && why_cap)
        snprintf(why, why_cap, "no GPU backend (CPU build)");
    return NULL;
}

void gpu_batch_free(gpu_batch *b) {
    (void)b;
}

// R3.82: this backend has no stepped-failure report (its batch keeps the
// refusal contract) and no device fold to rescue
bool gpu_batch_failed_stepped(const gpu_batch *b) { (void)b; return false; }
bool gpu_recurrent_rescue(model_t *m) { (void)m; return true; }
void gpu_batch_release_orphaned(gpu_batch *b) { (void)b; }
bool gpu_batch_is_orphaned(const gpu_batch *b) { (void)b; return true; }
bool gpu_batch_tiles_used(const gpu_batch *b) { (void)b; return false; }

bool gpu_batch_decode(gpu_batch *b, const int *idx, const int32_t *tok,
                      const int *pos, int n, float **out) {
    (void)b; (void)idx; (void)tok; (void)pos; (void)n; (void)out;
    return false;
}

gpu_ink2 *gpu_ink2_bind(void) { return NULL; }
int gpu_ink2_put(gpu_ink2 *h, const void *rows, size_t bytes, const float *scale, int n_scale) {
    (void)h; (void)rows; (void)bytes; (void)scale; (void)n_scale;
    return -1;
}
bool gpu_ink2_get(gpu_ink2 *h, int i, void *rows, size_t bytes, float *scale, int n_scale) {
    (void)h; (void)i; (void)rows; (void)bytes; (void)scale; (void)n_scale;
    return false;
}
size_t gpu_ink2_bytes(const gpu_ink2 *h) { (void)h; return 0; }
int gpu_ink2_count(const gpu_ink2 *h) { (void)h; return 0; }
bool gpu_ink2_runs(const gpu_ink2 *h, int type) { (void)h; (void)type; return false; }
bool gpu_ink2_seg_runs(const gpu_ink2 *h, int type) { (void)h; (void)type; return false; }
bool gpu_ink2_seg_scaled(const gpu_ink2 *h, int type) { (void)h; (void)type; return false; }
bool gpu_ink2_reserve(gpu_ink2 *h, size_t x_bytes, size_t y_bytes) { (void)h; (void)x_bytes; (void)y_bytes; return false; }
size_t gpu_ink2_lin_out_bytes(gpu_ink2 *h) { (void)h; return 0; }
void gpu_ink2_free(gpu_ink2 *h) { (void)h; }
int gpu_ink2_lin_group(gpu_ink2 *h, const struct ink2_lin_ctx *parts, int n) {
    (void)h; (void)parts; (void)n;
    return 1;
}
int gpu_ink2_lin_chain(gpu_ink2 *h, const struct ink2_lin_ctx *a, int na,
                       const struct ink2_lin_ctx *b, int nb) {
    (void)h; (void)a; (void)na; (void)b; (void)nb;
    return 1;
}
bool gpu_ink2_lin(gpu_ink2 *h, int i, int type, size_t row_bytes, int64_t row0, int n_out, int n_in, int T,
                  const float *x, float *y, float scale) {
    (void)h; (void)i; (void)type; (void)row_bytes; (void)row0; (void)n_out; (void)n_in; (void)T; (void)x; (void)y;
    (void)scale;
    return false;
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
void gpu_ink2_release_view(gpu_ink2 *h, int i) { (void)h; (void)i; }
bool gpu_ink2_even(const gpu_ink2 *h, int i) { (void)h; (void)i; return false; }
bool gpu_ink2_nvfp4_words_ok(const gpu_ink2 *h, int i) { (void)h; (void)i; return false; }
void gpu_ink2_test_put_offset(gpu_ink2 *h, int off) { (void)h; (void)off; }
bool gpu_ink2_test_contract(gpu_ink2 *h, bool control, const float *a, const float *b, const float *c, const float *d,
                            float *y0, float *y1, float *y2, int n) {
    (void)h; (void)control; (void)a; (void)b; (void)c; (void)d; (void)y0; (void)y1; (void)y2; (void)n;
    return false;
}
bool gpu_ink2_test_tiles(const gpu_ink2 *h, int type, bool scaled) { (void)h; (void)type; (void)scaled; return false; }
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
gpu_ink2_kv *gpu_ink2_kv_new(gpu_ink2 *h, int n_app, const int *rows, const int *C, int hist_rows, int kind,
                             const unsigned char *pack) {
    (void)h; (void)n_app; (void)rows; (void)C; (void)hist_rows; (void)kind; (void)pack;
    return NULL;
}
gpu_ink2_kv *gpu_ink2_kv_new_tiered(gpu_ink2 *h, int n_app, const int *rows, const int *C, int hist_rows, int kind,
                                    const unsigned char *pack, const int *dev_rows) {
    (void)h; (void)n_app; (void)rows; (void)C; (void)hist_rows; (void)kind; (void)pack; (void)dev_rows;
    return NULL;
}
bool gpu_ink2_block_ok(const gpu_ink2 *h) { (void)h; return false; }
bool gpu_ink2_attn_block(gpu_ink2 *h, gpu_ink2_kv *kv, int app, const gpu_ink2_block *b, int T, const int *pos,
                         const float *xq, const float *xk, const float *xv, float *out) {
    (void)h; (void)kv; (void)app; (void)b; (void)T; (void)pos; (void)xq; (void)xk; (void)xv; (void)out;
    return false;
}
size_t gpu_ink2_kv_bytes(const gpu_ink2_kv *kv) { (void)kv; return 0; }
void gpu_ink2_kv_free(gpu_ink2_kv *kv) { (void)kv; }
size_t gpu_ink2_kv_journal_bytes(const gpu_ink2_kv *kv, int n) { (void)kv; (void)n; return 0; }
bool gpu_ink2_kv_journal(gpu_ink2_kv *kv, int pos, int n, void *buf, bool restore) {
    (void)kv; (void)pos; (void)n; (void)buf; (void)restore; return false;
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
long gpu_ink2_test_attn_pcores(gpu_ink2 *h) { (void)h; return -1; }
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
bool gpu_ink2_attn_ok(const gpu_ink2 *h) { (void)h; return false; }
bool gpu_ink2_kvq8_ok(const gpu_ink2 *h) { (void)h; return false; }
int gpu_ink2_reserved_caps(gpu_ink2 *h, size_t *caps, int max) { (void)h; (void)caps; (void)max; return 0; }
unsigned long gpu_ink2_test_grow_count(void) { return 0; }
void gpu_ink2_test_refuse_alloc(int mode) { (void)mode; }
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
    (void)h; (void)T; (void)Q; (void)nh; (void)ext; (void)nk_max;
    return false;
}
const char *gpu_ink2_prompt_core_why(gpu_ink2 *h) { (void)h; return "no CUDA device"; }
void gpu_ink2_test_attn_ref(gpu_ink2 *h, int on) { (void)h; (void)on; }
void gpu_ink2_test_attn_wide_dcore(gpu_ink2 *h, int on) { (void)h; (void)on; }
void gpu_ink2_test_upload_merge(gpu_ink2 *h, int on) { (void)h; (void)on; }
bool gpu_ink2_attn(gpu_ink2 *h, gpu_ink2_kv *kv, int app, int T, const int *pos, const float *q, const float *k,
                   const float *v, const float *rl, const float *sk, float *att, int nh, int nkv, int hd, int window,
                   int global, int ext, float scale) {
    (void)h; (void)kv; (void)app; (void)T; (void)pos; (void)q; (void)k; (void)v; (void)rl; (void)sk; (void)att;
    (void)nh; (void)nkv; (void)hd; (void)window; (void)global; (void)ext; (void)scale;
    return false;
}

gpu_nc *gpu_nc_open(void) { return NULL; }
void    gpu_nc_close(gpu_nc *g) { (void)g; }
bool    gpu_nc_activate(gpu_nc *g) { (void)g; return false; }
bool    gpu_nc_fast_ok(const gpu_nc *g) { (void)g; return false; }
bool    gpu_nc_fast_route_ok(void) { return false; }
bool    gpu_nc_attach_weights(gpu_nc *dst, gpu_nc *src, uint64_t dense, uint64_t hot) {
    (void)dst; (void)src; (void)dense; (void)hot;
    return false;
}
void    gpu_nc_detach_weights(gpu_nc *g, uint64_t dense, uint64_t hot) {
    (void)g; (void)dense; (void)hot;
}
#ifdef RUNNER_GPU_METAL
long long gpu_nc_live_bytes(void) { return -1; }
#endif
bool gpu_nc_lora_apply(gpu_nc *g, uint64_t dx, uint64_t dy, uint64_t dA, uint64_t dB, uint64_t dt, int r,
                       int n_in, int n_out, int T, float s) {
    (void)g; (void)dx; (void)dy; (void)dA; (void)dB; (void)dt; (void)r; (void)n_in; (void)n_out; (void)T; (void)s;
    return false;
}
bool    gpu_nc_alloc(gpu_nc *g, uint64_t *dptr, size_t nbytes) { (void)g; if (dptr) *dptr = 0; (void)nbytes; return false; }
void    gpu_nc_free_ptr(gpu_nc *g, uint64_t dptr) { (void)g; (void)dptr; }
void   *gpu_nc_host_alloc(gpu_nc *g, size_t nbytes, bool *pinned_out) { (void)g; if (pinned_out) *pinned_out = false; return nbytes ? malloc(nbytes) : NULL; }
void    gpu_nc_host_free(gpu_nc *g, void *ptr, bool pinned) { (void)g; (void)pinned; free(ptr); }
bool    gpu_nc_htod(gpu_nc *g, uint64_t dst, const void *src, size_t nbytes) { (void)g; (void)dst; (void)src; (void)nbytes; return false; }
bool    gpu_nc_htod_async(gpu_nc *g, uint64_t dst, const void *src, size_t nbytes, int stream_id) { (void)g; (void)dst; (void)src; (void)nbytes; (void)stream_id; return false; }
bool    gpu_nc_dtoh(gpu_nc *g, void *dst, uint64_t src, size_t nbytes) { (void)g; (void)dst; (void)src; (void)nbytes; return false; }
bool    gpu_nc_dtoh_async(gpu_nc *g, void *dst, uint64_t src, size_t nbytes, int stream_id) { (void)g; (void)dst; (void)src; (void)nbytes; (void)stream_id; return false; }
bool    gpu_nc_dtod_async(gpu_nc *g, uint64_t dst, uint64_t src, size_t nbytes, int stream_id) { (void)g; (void)dst; (void)src; (void)nbytes; (void)stream_id; return false; }
bool    gpu_nc_memset_zero(gpu_nc *g, uint64_t dst, size_t nbytes) { (void)g; (void)dst; (void)nbytes; return false; }
bool    gpu_nc_launch(gpu_nc *g, int kid, unsigned gx, unsigned gy, unsigned gz,
                      unsigned bx, unsigned by, unsigned bz, unsigned smem,
                      int stream_id, void **args) {
    (void)g; (void)kid; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)smem; (void)stream_id; (void)args;
    return false;
}
#include "vision.h"

gpu_vision_ctx *gpu_vision_init(const runner_vision_model *vm) { (void)vm; return NULL; }
void gpu_vision_free(gpu_vision_ctx *vc) { (void)vc; }
bool gpu_vision_encode(gpu_vision_ctx *vc, const runner_vision_model *vm,
                       const float *chw, int img_h, int img_w, runner_vision_embed *out) {
    (void)vc; (void)vm; (void)chw; (void)img_h; (void)img_w; (void)out;
    return false;
}
bool gpu_vision_linear_fwd(gpu_vision_ctx *vc, const runner_vision_model *vm,
                           const gguf_tensor *W, const gguf_tensor *B,
                           const float *X, int N, int K, int O, float *Y) {
    (void)vc; (void)vm; (void)W; (void)B; (void)X; (void)N; (void)K; (void)O; (void)Y;
    return false;
}
bool gpu_vision_linear_bwd_x(gpu_vision_ctx *vc, const runner_vision_model *vm,
                             const gguf_tensor *W,
                             const float *dY, int N, int K, int O, float *dX) {
    (void)vc; (void)vm; (void)W; (void)dY; (void)N; (void)K; (void)O; (void)dX;
    return false;
}

bool    gpu_nc_sync_stream(gpu_nc *g, int stream_id) { (void)g; (void)stream_id; return false; }
bool    gpu_nc_sync(gpu_nc *g) { (void)g; return false; }
void    gpu_nc_submit(gpu_nc *g) { (void)g; }
bool    gpu_nc_has_async_streams(const gpu_nc *g) { (void)g; return false; }
bool    gpu_nc_record_event(gpu_nc *g, int event_id, int stream_id) { (void)g; (void)event_id; (void)stream_id; return false; }
bool    gpu_nc_stream_wait_event(gpu_nc *g, int stream_id, int event_id) { (void)g; (void)stream_id; (void)event_id; return false; }
bool    gpu_nc_sync_event(gpu_nc *g, int event_id) { (void)g; (void)event_id; return false; }
bool    gpu_nc_host_devptr(gpu_nc *g, void *hptr, uint64_t *dptr_out) {
    (void)g; (void)hptr;
    if (dptr_out) *dptr_out = 0;
    return false;
}
size_t  gpu_nc_max_buffer_bytes(void) { return 0; }

// Inkling 2 Mini's --train-gpu is Metal's (no device product here)
int gpu_train_ink2_place(model_t *m, const float *data, size_t floats, const char *name) {
    (void)m; (void)data; (void)floats; (void)name;
    return -1;
}
void gpu_train_count_cpu(model_t *m, int n, size_t bytes) { (void)m; (void)n; (void)bytes; }
int gpu_train_ink2_rows(model_t *m, int slot, size_t row0, int n_out, int n_in, int T, const float *x, size_t xs,
                        float *y, size_t ys, unsigned char *flags) {
    (void)m; (void)slot; (void)row0; (void)n_out; (void)n_in; (void)T; (void)x; (void)xs; (void)y; (void)ys; (void)flags;
    return -1;
}
int gpu_train_ink2_mvT(model_t *m, int slot, size_t row0, int n_out, int n_in, int T, const float *dy,
                       const float *dx_in, float *dx_out, unsigned char *flags) {
    (void)m; (void)slot; (void)row0; (void)n_out; (void)n_in; (void)T; (void)dy; (void)dx_in; (void)dx_out; (void)flags;
    return -1;
}
void gpu_train_ink2_demote(model_t *m, int slot) { (void)m; (void)slot; }

// Inkling's adapter delta runs on the host here (Metal's gpu_ink2_lora runs it on the device)
bool gpu_ink2_lora_ok(const gpu_ink2 *h) { (void)h; return false; }
gpu_ink2_lora_pair *gpu_ink2_lora_pair_new(gpu_ink2 *h, const float *a, size_t na, const float *b, size_t nb) {
    (void)h; (void)a; (void)na; (void)b; (void)nb;
    return NULL;
}
void gpu_ink2_lora_pair_free(gpu_ink2_lora_pair *p) { (void)p; }
size_t gpu_ink2_lora_pair_bytes(const gpu_ink2_lora_pair *p) { (void)p; return 0; }
long gpu_ink2_lora_pairs_live(void) { return 0; }
bool gpu_ink2_lora(gpu_ink2 *h, const gpu_ink2_lora_pair *p, int r, float scale, int n_out, int n_in, int T,
                   const float *x, float *y) {
    (void)h; (void)p; (void)r; (void)scale; (void)n_out; (void)n_in; (void)T; (void)x; (void)y;
    return false;
}

// Inkling's expert products under --train-gpu are Metal's (they decline here)
int gpu_train_ink2_expert_rows(model_t *m, int layer, int stack, int e, const float *W, int n_out, int n_in, int T,
                               const float *x, float *y, unsigned char *flags) {
    (void)m; (void)layer; (void)stack; (void)e; (void)W; (void)n_out; (void)n_in; (void)T; (void)x; (void)y; (void)flags;
    return 1;
}
int gpu_train_ink2_expert_mvT(model_t *m, int layer, int stack, int e, const float *W, int n_out, int n_in, int T,
                              const float *dy, const float *dx_in, float *dx_out, unsigned char *flags) {
    (void)m; (void)layer; (void)stack; (void)e; (void)W; (void)n_out; (void)n_in; (void)T; (void)dy; (void)dx_in;
    (void)dx_out; (void)flags;
    return 1;
}
void gpu_train_ink2_expert_cap(model_t *m, size_t bound) { (void)m; (void)bound; }
void gpu_train_ink2_experts_off(model_t *m) { (void)m; }
void gpu_train_ink2_expert_stats(model_t *m, long *uploads, long *evictions, size_t *peak, size_t *cap, bool *off) {
    (void)m;
    *uploads = *evictions = 0;
    *peak = *cap = 0;
    *off = false;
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
    (void)h; (void)kv; (void)p0; (void)emb_row; (void)logits; (void)m;
    return false;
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

#ifndef RUNNER_GPU_METAL
gpu_kimi *gpu_kimi_open(void) { return NULL; }
void      gpu_kimi_close(gpu_kimi *g) { (void)g; }
bool      gpu_kimi_activate(gpu_kimi *g) { (void)g; return false; }
bool      gpu_kimi_alloc(gpu_kimi *g, uint64_t *dptr, size_t nbytes) {
    (void)g; (void)nbytes; if (dptr) *dptr = 0; return false;
}
void      gpu_kimi_free_ptr(gpu_kimi *g, uint64_t dptr) { (void)g; (void)dptr; }
void     *gpu_kimi_host_alloc(gpu_kimi *g, size_t nbytes, bool *pinned_out) {
    (void)g; if (pinned_out) *pinned_out = false; return nbytes ? malloc(nbytes) : NULL;
}
void      gpu_kimi_host_free(gpu_kimi *g, void *ptr, bool pinned) {
    (void)g; (void)pinned; free(ptr);
}
bool      gpu_kimi_host_register(gpu_kimi *g, void *ptr, size_t nbytes) {
    (void)g; (void)ptr; (void)nbytes; return false;
}
void      gpu_kimi_host_unregister(gpu_kimi *g, void *ptr) {
    (void)g; (void)ptr;
}
bool      gpu_kimi_htod(gpu_kimi *g, uint64_t dst, const void *src, size_t nbytes) {
    (void)g; (void)dst; (void)src; (void)nbytes; return false;
}
bool      gpu_kimi_htod_async(gpu_kimi *g, uint64_t dst, const void *src, size_t nbytes, int stream_id) {
    (void)g; (void)dst; (void)src; (void)nbytes; (void)stream_id; return false;
}
bool      gpu_kimi_dtoh(gpu_kimi *g, void *dst, uint64_t src, size_t nbytes) {
    (void)g; (void)dst; (void)src; (void)nbytes; return false;
}
bool      gpu_kimi_dtoh_async(gpu_kimi *g, void *dst, uint64_t src, size_t nbytes, int stream_id) {
    (void)g; (void)dst; (void)src; (void)nbytes; (void)stream_id; return false;
}
bool      gpu_kimi_memset_zero(gpu_kimi *g, uint64_t dst, size_t nbytes) {
    (void)g; (void)dst; (void)nbytes; return false;
}
bool      gpu_kimi_memset_zero_async(gpu_kimi *g, uint64_t dst, size_t nbytes, int stream_id) {
    (void)g; (void)dst; (void)nbytes; (void)stream_id; return false;
}
bool      gpu_kimi_record_event(gpu_kimi *g, int ev_id, int stream_id) {
    (void)g; (void)ev_id; (void)stream_id; return false;
}
bool      gpu_kimi_wait_event(gpu_kimi *g, int stream_id, int ev_id) {
    (void)g; (void)stream_id; (void)ev_id; return false;
}
bool      gpu_kimi_sync_event(gpu_kimi *g, int ev_id) {
    (void)g; (void)ev_id; return false;
}
bool      gpu_kimi_launch(gpu_kimi *g, int kid, unsigned gx, unsigned gy, unsigned gz,
                          unsigned bx, unsigned by, unsigned bz, unsigned smem,
                          int stream_id, void **args) {
    (void)g; (void)kid; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz;
    (void)smem; (void)stream_id; (void)args; return false;
}
bool      gpu_kimi_sync_stream(gpu_kimi *g, int stream_id) { (void)g; (void)stream_id; return false; }
bool      gpu_kimi_sync(gpu_kimi *g) { (void)g; return false; }
bool      gpu_kimi_has_kernel(const gpu_kimi *g, int kid) { (void)g; (void)kid; return false; }
#endif
