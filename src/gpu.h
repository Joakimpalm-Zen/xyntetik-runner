// Backend contract: CUDA / Metal offload, and the batched decode half.
#ifndef RUNNER_GPU_H
#define RUNNER_GPU_H

#include "tdn_args.h"   // the training DeltaNet calls' shape
#include "train_args.h" // the resident step's kernel arguments (R8.24.1 B); never
                        // kernel_args.h here: metal.m keeps its own copies of its structs
#include "model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


enum { GPU_AUTO = 0, GPU_OFF = 1 };
bool   gpu_available(char *name, int name_cap);
// Stable identity of the GPU this backend would use, preferring a UUID: on a
// MIG box the parent card's UUID is the same for every slice, so an identity
// that cannot tell slices apart is worse than useless for VRAM accounting.
// Falls back to a bus id, then to "cuda:0". false when there is no GPU.
bool   gpu_device_id(char *id, int id_cap);
// dedicated GPU memory in bytes; false when there is no discrete GPU
// (Metal's unified memory is governed by the RAM reservation instead)
bool   gpu_mem_info(size_t *free_bytes, size_t *total_bytes);
// True when the device shares one memory pool with the CPU (Apple silicon,
// integrated CUDA devices like the DGX Spark's GB10). A caller that budgets
// "RAM plus VRAM" on such a machine counts the same bytes twice.
bool   gpu_unified_memory(void);
// This loaded model's device as WDDM sees it now: the process's video memory
// budget and current usage on the card, and the non-local (shared, system
// memory) usage. For the per-request paging note, so an eviction names
// itself. false without a loaded device or where the OS publishes none.
bool   gpu_os_vidmem(const model_t *m, uint64_t *budget, uint64_t *usage,
                     uint64_t *nonlocal);
// Effective device placement budget, computed in one place for every placement
// and fit path (generic CUDA loader, --fit, --kv-ring auto, auto-fit context,
// and inkling2_loop's CUDA route). Reads driver free/total memory and the OS
// video-memory budget (WDDM QueryVideoMemoryInfo, or RUNNER_TEST_GPU_OS_BUDGET)
// and feeds them through model_gpu_budget_plan().
// `already_held` is bytes already allocated by this placement before the query
// (0 for the generic loader; fit_reserved_bytes() for inkling2_loop), deducted
// from --reserve vram=P. On an integrated CUDA device, returns false unless
// `allow_integrated` is true (generic --fit / --kv-ring treat unified memory
// through the RAM budget; inkling2_loop and explicit reserve sizing read it).
bool   gpu_device_budget(int reserve_vram_pct, uint64_t already_held,
                         bool allow_integrated, model_gpu_budget_info *out);
// Convenience wrapper over gpu_device_budget(..., 0, false, &bi) for callers
// that only need the discrete-GPU offload budget and headroom.
bool   gpu_offload_budget(int reserve_vram_pct, uint64_t *budget,
                          uint64_t *headroom);
// The GPU-side fit ceiling, which is NOT the same number as free RAM: on
// Metal a single resource allocation larger than the device working-set
// limit (~2/3 of unified memory) fails even when the file would fit in RAM.
// A scheduler that only reads ram_available_bytes sees capability where
// there is a capacity cliff. false when the backend has no such limit
// distinct from what vram_bytes already reports (CUDA), or no GPU.
bool   gpu_max_working_set(size_t *bytes);
// SHA-256 of the shader source compiled INTO this binary, or NULL for a
// backend with no embedded shader source. Published in --caps so a gate can
// prove the running binary carries the current kernels: the header-vs-source
// drift check cannot see a stale binary, and twice on 2026-08-07 a kernel
// change was measured against a build that did not contain it.
const char *gpu_shader_source_sha(void);
// the CUDA device's compute capability as "major.minor" (--caps); NULL elsewhere
const char *gpu_compute_capability(void);
// does this backend's attention read a q8_0 KV cache? The CPU path always
// can; a backend that cannot forces the cache back to f16 rather than
// handing q8_0 blocks to kernels that would read them as fp16.
bool   gpu_kv_q8_ok(void);
bool   gpu_kv_fp4_ok(void);   // fp4 (16-in-9) KV rows readable by the attention kernels
bool   gpu_kv_f32_ok(void);   // f32 KV rows (--kv f32) readable by the attention kernels
// Does this backend have kernels for a tensor format? Answered by the backend
// itself so `--caps` cannot drift from what the loader will actually admit.
// The two used to be a hand-kept literal in main.c and a switch in the backend
// carrying "keep this in sync with gpu_type_ok()" — and they did drift, on
// Metal, in the direction that made --caps advertise formats it could not run.
// A published surface an advisor consumes must not be able to lie by omission
// of a manual edit, so there is now one statement of the fact per backend.
bool   gpu_quant_ok(int type);
// Does this backend run at least one sparse-MoE family on the device? Per-model
// gpu_init() guards still decide the exact router/layout/activation variant.
bool   gpu_moe_ok(void);
// Does this backend run the gemma-4 E-series per-layer-embedding path on the
// device? Same shape of claim as gpu_moe_ok: a scheduler asking "can this box
// serve an E-series model on its GPU" needs an answer before it hands one over,
// and until 0.1.11 the honest answer on Metal was no. Per-model gpu_init()
// guards still decide the rest (E2B's per-layer FFN widths, for one).
bool   gpu_eseries_ok(void);
// True when the backend's layer walk omits a removed attention or FFN
// (--remove-sublayer) per block; false makes the loader refuse the offload.
bool   gpu_removed_sublayers_ok(void);
// R4.40: can an instance change its rope frequency table after init
// (model_rope_for_len)? Metal keeps the table per instance and can; CUDA
// keeps both LongRoPE sets' tables in the shared weight set and each instance
// reads its own set's (R4.40.2).
bool   gpu_rope_sets_ok(void);
// The instance's rope_inv_freq (and its sliding-layer copy) changed: copy it
// to the device. Called between forwards, never during one.
void   gpu_rope_changed(model_t *m);
// R4.40.3: can one device microbatch hold columns on different LongRoPE
// factor sets? CUDA's can (each set's columns rotate with that set's table);
// elsewhere a two-set model's sequences decode one by one (model.c).
bool   gpu_batch_rope_sets_ok(void);
// test hook (R4.40.2): copy back the n = rope_dim/2 frequencies the
// instance's next global-layer rope reads on the device; false where the
// instance has no device or the backend cannot say (tests/test_cuda_longrope.c)
bool   gpu_rope_table_in_use(const model_t *m, float *out, int n);
// The most experts and per-token picks a device bank's router takes (CUDA 512
// and 256, Metal 256 and 256); false where no device routes experts. Past
// them a bank is refused the device, by the words model_moe_route_why gives
// the load and the fit alike (R6.68.67).
bool   gpu_moe_route_caps(int *max_experts, int *max_used);
// Whether this backend runs a qwen35 (Gated DeltaNet) model on the device at
// all; where it does not, the whole model, adapters included, runs on the
// CPU (--adapt-info reports no device kernels for it).
bool   gpu_qwen35_ok(void);
// R22.13: whether this backend runs Qwen4 sparse attention (the indexer and
// masked attention) on the device past top_k.
bool   gpu_qsa_ok(void);
// True when gpu_init would reuse device weights already uploaded for this file
// and configuration (CUDA's shared-weight registry); false elsewhere.
bool   gpu_shared_weights_resident(const model_t *m);
// test hook for the TC tolerance gate: force the tensor-core GEMM opt-in on
// (1) or off (0) regardless of RUNNER_CUDA_TC; -1 returns to the env default.
// A no-op on backends without a TC path (Metal, CPU-only builds).
void   gpu_tc_force(int on);
// How many times the tensor-core GEMM has actually been dispatched. The TC
// tolerance gate used to infer engagement from "the logits differ", which
// cannot tell an unused kernel apart from an exactly-matching one — and Q8_0
// turns out to be the second case. Counting the dispatch removes the guess.
unsigned long gpu_tc_dispatches(void);
// The same count per weight type (CUDA: the tensor-core GEMM; Metal: the
// tiled and tensor GEMMs), so the gate can require that EVERY TC-capable
// format in a model dispatched, not just that something did: a total of a
// mixed Q4_K/IQ file can be all Q4_K. 0 for a type outside the table.
unsigned long gpu_tc_dispatches_type(int type);
// whether the route takes the tensor cores for a weight type of this model
// (RUNNER_CUDA_TC and the promotions included): a record's tc_types
bool gpu_tc_takes(const model_t *m, int type);
// test-prefill-bits' route table (CUDA's scalar route, R6.57, R6.58), asked
// for a dense tensor of a weight type: whether the 16-wide twin of the batch-1
// kernel's route is loaded (false for a type outside the table and on other
// backends), and where a matvec of the type over batch (> 1) columns goes,
// unscaled or carrying a per-tensor scale companion (scaled):
//   NONE        no CUDA decode of the type, a batch under 2, another backend
//   TILE_TWIN   the type's tile kernel, itself the batch-1 kernel's twin
//   TWINS       the batch-1 kernel's width-classed twins
//   PER_COLUMN  the batch-1 kernel once per column
//   TILE        a tile kernel that sums in another order than the batch-1 kernel
enum { GPU_PREFILL_NONE, GPU_PREFILL_TILE_TWIN, GPU_PREFILL_TWINS, GPU_PREFILL_PER_COLUMN,
       GPU_PREFILL_TILE };
bool gpu_prefill_twin16(const model_t *m, int type);
int  gpu_prefill_route(const model_t *m, int type, int batch, bool scaled);
// the same question for a tensor of n_in x n_out (R6.62: a route can depend on
// the shape, as BF16's split-K does on qwen4exp)
int  gpu_prefill_route_shape(const model_t *m, int type, int n_in, int n_out, int batch, bool scaled);
// of those, the ones the pipelined TC2 kernels ran (CUDA, RUNNER_CUDA_TC2)
unsigned long gpu_tc2_dispatches(void);
unsigned long gpu_tc2_reused(void);   // TC2 GEMMs that reused the previous GEMM's staging
// GEMMs the int8 tensor-core route ran (CUDA, RUNNER_CUDA_I8, R3.14)
unsigned long gpu_i8_dispatches(void);
// of those, the ones the compute_80 kernels ran (CUDA, a CC >= 8.0 device, E1)
unsigned long gpu_tc2_80_dispatches(void);
// MoE prefill tiles run by expert (moe_twin), and the test override of its switch
unsigned long gpu_moe_twin_tiles(void);
void gpu_moe_twin_force(int on);
#ifdef RUNNER_GPU_CUDA
bool gpu_test_moe_twin_iq_bindings(int type, int missing_tail);
#endif
// TC2 GEMMs that ran the 128-column tile, and the test override of its switch
unsigned long gpu_tc2_wide_dispatches(void);
void gpu_tc2_wide_force(int on);
// the prompt window (columns) a CUDA instance was built for; 0 on other
// backends and without a device. Transcripts record it and --verify restores it.
int    gpu_prompt_window(const model_t *m);
// The CUDA routes whose sums differ from the reference kernels' (each is
// tolerance-gated, not byte-identical): which of them are on is part of the
// arithmetic a record was made with, so transcripts and receipts record the
// set (profile.gpu_route) and --verify pins it. Routes that only move bytes
// (the KV gather, the whole-tile recurrent kernels) are not listed: they
// cannot change a token. moe-tc (the tensor-core GEMMs on a MoE family's
// dense projections) and moe-grouped (the grouped expert prefill) count
// only for the MoE families measured for them (qwen3moe and gpt-oss; the
// grouped prefill qwen3moe only): a record of another model never names
// them. moe-limb (R3.81, the default since R3.83): gemma-4's Q4_0 expert
// products through three int8 activation limbs, the same bits at any width,
// in the decode and the prefill alike; named only where the instance takes
// it (every routed expert on the device by default; RUNNER_MOE_LIMB=0 holds
// it off).
enum { GR_TC2 = 1, GR_SM80 = 2, GR_ATTN_TILE = 4, GR_ATTN_DEC = 8, GR_ATTN_TC = 16,
       GR_MOE_TC = 32, GR_MOE_GROUPED = 64, GR_MOE_LIMB = 128, GR_ALL = 255 };
// Pin the set for this process (--gpu-route, --verify): it then overrides
// RUNNER_CUDA_ROUTE (the same set from the environment), the per-route
// RUNNER_CUDA_* diagnostics and the defaults. -1 returns to them.
// No-op on the other backends.
void   gpu_route_pin(int mask);
// The set in force: the pin, else the environment and the defaults; with a
// loaded instance, sm80 only where its compute_80 module loaded. 0 on the
// other backends.
int    gpu_route_active(const model_t *m);
// "reference" (no route) or the names joined by commas, in GR_ order; and
// back. gpu_route_parse returns -1 for an unknown name or an empty item.
static const struct { int bit; const char *name; } GPU_ROUTE_NAMES[] = {
    { GR_TC2, "tc2" }, { GR_SM80, "sm80" }, { GR_ATTN_TILE, "attn-tile" },
    { GR_ATTN_DEC, "attn-dec" }, { GR_ATTN_TC, "attn-tc" },
    { GR_MOE_TC, "moe-tc" }, { GR_MOE_GROUPED, "moe-grouped" },
    { GR_MOE_LIMB, "moe-limb" },
};
static inline void gpu_route_format(int mask, char *buf, size_t n) {
    size_t at = 0;
    buf[0] = 0;
    for (size_t i = 0; i < sizeof GPU_ROUTE_NAMES / sizeof *GPU_ROUTE_NAMES; i++)
        if (mask & GPU_ROUTE_NAMES[i].bit && at < n)
            at += (size_t)snprintf(buf + at, n - at, "%s%s", at ? "," : "",
                                   GPU_ROUTE_NAMES[i].name);
    if (!at) snprintf(buf, n, "reference");
}
static inline int gpu_route_parse(const char *s) {
    if (!s || !*s) return -1;
    if (!strcmp(s, "reference")) return 0;
    int mask = 0;
    while (*s) {
        const char *e = strchr(s, ',');
        size_t len = e ? (size_t)(e - s) : strlen(s);
        int bit = 0;
        for (size_t i = 0; i < sizeof GPU_ROUTE_NAMES / sizeof *GPU_ROUTE_NAMES; i++)
            if (strlen(GPU_ROUTE_NAMES[i].name) == len &&
                !strncmp(GPU_ROUTE_NAMES[i].name, s, len)) bit = GPU_ROUTE_NAMES[i].bit;
        if (!bit) return -1;
        mask |= bit;
        if (!e) break;
        s = e + 1;
        if (!*s) return -1;
    }
    return mask;
}
// A record's gpu_route for an instance: NULL unless it runs on CUDA (the
// backend with a prompt window), else the routes it runs with.
static inline const char *gpu_route_record(const model_t *m) {
    static _Thread_local char buf[96];
    if (gpu_prompt_window(m) <= 0) return NULL;
    gpu_route_format(gpu_route_active(m), buf, sizeof buf);
    return buf;
}
// the whole-tile recurrent prefill kernels (CUDA, RUNNER_CUDA_RECUR_SEQ):
// force them on (1) or off (0) for a test, -1 returns to the switch; and
// the layer-tiles they advanced
void   gpu_recur_seq_force(int on);
unsigned long gpu_recur_seq_dispatches(void);
// speculative verify tiles run with the one-token decode kernels' arithmetic
// per row (CUDA, model_forward_verify), so each row is a solo step's bits
unsigned long gpu_exact_verify_tiles(void);
// Does this backend carry a batched (tensor-core or tiled) GEMM for the
// type? A static fact about the backend's kernel table, answered without a
// device, and the gate's only source for "TC-capable" (its own hand-kept
// list missed Q6_K for five weeks).
bool   gpu_tc_type_has_kernel(int type);
// test hook for the fast-matvec tolerance gate: force the reassociating decode
// matvec on (1) or off (0) regardless of RUNNER_METAL_MV; -1 returns to the
// env default. A no-op on backends without one (CUDA, CPU-only builds).
//
// Why a second kernel rather than a faster first one: the shipped matvec is
// the CPU<->GPU byte-identity contract, which pins which lane owns which
// block and therefore forbids every reassociating transformation worth having
// (see docs/negative-result-metal-multirow-matvec.md). The fast route answers
// to tests/test_mv_tol.c the way the tiled prefill GEMM answers to
// test_tc_tol.c, and the identity route stays reachable and unchanged.
void   gpu_mv_force(int on);
// Test-only (R6.62): y = W x over tn columns through the device encoder's own
// route choice (enc_mv) on m's device context, the way a prompt's product of w
// would run. x holds tn rows of n_in, y tn rows of n_out; w must be resident.
// No CLI path calls it. false = no device, w not resident, or a failed launch.
bool   gpu_test_mv(model_t *m, gguf_tensor *w, const float *x, float *y,
                   int n_in, int n_out, int tn);
// Test-only (R3.81): one gemma-4 Q4_0 expert's product (proj 0 gate_up, 1
// down) over cols columns of x through the production launches: each column
// alone through the decode's expert matvec (prefill 0), or all of them in one
// call through the by-expert prefill's product (1). route 0 today's, 1 the
// grouped prefill's (prefill only), 2 moe-limb, 3 the instance's own (R3.83:
// what its load chose). false: no device, not such a layer, a route this
// build or instance lacks, or a failed launch.
bool   gpu_test_moe_q4_0(model_t *m, int layer, int proj, int expert, int route, int prefill,
                         const float *x, int cols, float *y);
// How many moe-limb prefill tiles (the int8 MMA kernel) have run: a gate that
// compares the prefill with the decode must see that the tile ran, since its
// fallback is the decode kernel itself. 0 on the other backends.
unsigned long gpu_moe_limb_tiles(void);
// Whether m's device has moe-limb's int8 prefill tile (the compute_80 module
// loaded: CC 8.0 or newer, RUNNER_CUDA_SM80 not 0). Without it the prefill
// runs the decode kernel a column at a time. false on the other backends.
bool   gpu_moe_limb_has_tile(const model_t *m);
// How many times the fast matvec has actually been dispatched. Same reason the
// TC path counts: "the logits differ" cannot tell an unused kernel apart from
// an exactly-matching one, and a gate that cannot see its own subject passes
// vacuously.
unsigned long gpu_mv_dispatches(void);
unsigned long gpu_mv2_dispatches(void);   // Metal two-row identity decode matvecs
// test hook for the cooperative-KV attention gate: force the reassociating
// score read on (1) or off (0) regardless of RUNNER_METAL_ATTN_COOP; -1
// returns to the env default. A no-op on backends without one.
void   gpu_attn_coop_force(int on);
unsigned long gpu_attn_coop_dispatches(void);
unsigned long gpu_attn_tile_dispatches(void);  // prefill tiles (Metal), 0 elsewhere
unsigned long gpu_attn_tiled_dispatches(void); // tiled prefill attention (CUDA), 0 elsewhere
// CUDA's attention routes and KV copy-back, so the kernel counters say which
// ran (attn-tc falls back to the tiled kernel where it does not apply);
// 0 on every other backend
unsigned long gpu_attn_tc_dispatches(void);     // tensor-core prefill attention tiles
unsigned long gpu_attn_dec_gqa_dispatches(void); // grouped decode attention launches
unsigned long gpu_attn_dec_mla_dispatches(void); // absorbed MLA decode attention launches (R3.31)
unsigned long gpu_attn_tcw_mla_dispatches(void); // absorbed MLA tensor-core prefill attention launches (R3.32)
unsigned long gpu_kv_gather_tokens(void);       // rows (decoded tokens, forwards of <= 16 rows) whose K/V came back in one copy
unsigned long gpu_attn_gqa_dispatches(void);   // grouped-query decode groups (Metal), 0 elsewhere
// Dispatches of one named Metal kernel so far, at the decode matvec and decode
// attention sites (R6.149): a tolerance arm asserts that the kernel it names
// is the one that ran. The names are the kernels' own in kernels.metal; an
// unknown name reads 0, and every name reads 0 on another backend.
unsigned long gpu_kernel_dispatches(const char *kernel);
// Twin kernels (identity rewrites admitted only where they give their base
// kernel's bits on this device) refused so far in this process, by the load's
// synthetic probe or its per-shape probe over the model's own rows (R6.160).
// A refusal costs speed, not bits; a gate asserts zero. 0 off Metal.
int gpu_twin_refusals(void);
// R4.48.70: how often this process has tried to load the GPU driver: CUDA's
// one dlopen of the driver library (counted when it is attempted, found or
// not, so a host without one can still run the test), and each Metal device
// creation. A --gpu off run must leave it at 0 (tests/test_cpu_run_no_driver.py
// reads it through RUNNER_TEST_DRIVER_LOADS). 0 on a build with no backend.
unsigned long gpu_driver_load_attempts(void);
// CUDA's BF16 split-K decode GEMV (k_mv_bf16_splitk) launches, so its gate
// can prove the route ran; 0 on every other backend.
unsigned long gpu_splitk_dispatches(void);
// its width-classed twin (k_mv_bf16_splitk_b) launches, one per pass of up to
// 16 prompt columns (R6.62); 0 on every other backend
unsigned long gpu_splitk_twin_dispatches(void);
// Device allocations the engine holds right now (every cuMemAlloc it made
// and has not freed), or -1 where the backend does not count them. A model
// loaded and freed must leave it where it was (tests/test_cuda_teardown.c).
long gpu_live_buffers(void);
// R3.82.6: the last device instance this process could not allocate: what its
// buffers needed in all, what was free when it began, and the buffer refused.
// false when none was refused (and on a backend that does not count them).
bool gpu_instance_shortfall(uint64_t *need, uint64_t *free_bytes,
                            const char **what, uint64_t *what_bytes);
// R3.82.6 PR-B: pure read of the CUDA route switches that affect per-instance
// buffer allocation (no driver call), shared by --info fit and cuda.c.
void gpu_cuda_plan_switches(bool *tc2_forced_out, bool *tc2_off_out,
                            bool *sm80_on_out, bool *i8_on_out,
                            bool *q8x_on_out, bool *kvg_on_out,
                            bool *eager_out, int *limb_req_out);
// R6.90: NULL, or the first kernel module that did not load on a device that
// was up, with the CUDA error and the driver's JIT log. A gate that finds no
// engaged device asks this before it skips (tests/gate_gpu.h): a module the
// driver rejected is a failure, not "no device". NULL on Metal and the CPU.
const char *gpu_module_failure(void);
// R6.90 (review P2): the oldest compute capability each embedded PTX image
// runs on. k_ptx_src is built for compute_75 (runner.h RUNNER_CUDA_MIN_CC),
// k_ptx80_src for compute_80. A device below an image's minimum cannot JIT it:
// that is no usable device (a skip), not a module that failed to load, so
// cuda.c checks this before the load and records no failure for it.
#define GPU_CUDA_MIN_CC_MAJOR 7
#define GPU_CUDA_MIN_CC_MINOR 5
static inline bool gpu_cc_at_least(int major, int minor, int need_major, int need_minor) {
    return major > need_major || (major == need_major && minor >= need_minor);
}
static inline bool gpu_cc_usable(int major, int minor) {
    return gpu_cc_at_least(major, minor, GPU_CUDA_MIN_CC_MAJOR, GPU_CUDA_MIN_CC_MINOR);
}
// test hook: force (1) or forbid (0) the eager MoE routing path; -1 = env
void   gpu_moe_eager_force(int on);
// Whether this backend would take the model, by the admission gpu_init itself makes (every refusal that needs no
// device). It loads no driver. `say` prints the refusal, as gpu_init does; the load asks it quietly before it fixes
// the context, so a route decided for a device is one the backend will take, and aloud before it opens a device,
// so a declined model prints its one reason and loads no driver (R22.11 PR 3a).
bool   gpu_takes(const model_t *m, bool say);
#ifdef RUNNER_GPU_METAL
void gpu_metal_placement(model_t *plan, model_fit *fit);
#endif
bool   gpu_init(model_t *m);                     // false = unsupported, use CPU
// process n tokens starting at pos (prompt batches); on success returns true
// and sets *logits to the last token's logits when want_logits (else NULL).
// false = failed, use CPU.
// transposed matvec on the device (training backward, D8 slice 1): dx += W^T
// dy with the CPU trainer's exact accumulation chain; false = no backend /
// no kernel for the type, the caller stays on the CPU path.
bool   gpu_mvt(model_t *m, const gguf_tensor *w, const float *dy, float *dx,
               int n_in, int n_out, int batch);

// Forward matvec in the CANONICAL order (R8.7.1 slice 1): y = W·x associated
// exactly the way vec_dot associates it under RUNNER_CANON_KERNELS, so the
// device answer is bit-identical to the host's instead of close to it. The
// point is the trainer's forward, which is 80% of a training step and stays
// on the CPU today only because moving it would cost the byte contract.
// false = no backend, no kernel for the type (F32, F16, Q8_0, Q4_0, Q4_K, Q5_K
// and Q6_K have a canonical order; R12.1b gave the last four), a scaled
// tensor, or a tensor that is not device-resident.
bool   gpu_mvcanon(model_t *m, const gguf_tensor *w, const float *x, float *y,
                   int n_in, int n_out);

// D8 slice 2: the standalone training context. --train keeps the model
// CPU-resident (m->gpu stays NULL); this context owns its own CUDA state,
// uploads each weight tensor ONCE on first use, and runs the backward's
// dx += W^T dy on the device — the kernel proven bit-identical to the CPU
// chain in slice 1, so a call that returns false (no CUDA, no kernel for
// the type, VRAM budget exhausted) just leaves that tensor on the CPU path
// with the SAME bytes as the result. Opt-in from --train via
// RUNNER_TRAIN_GPU=1. All three are no-ops / false without CUDA.
bool   gpu_train_init(model_t *m);
void   gpu_train_free(model_t *m);
bool   gpu_train_mvt(model_t *m, const gguf_tensor *w, const float *dy,
                     float *dx, int n_in, int n_out, int nb);
// R8.24.1: the same product for a dx the caller holds at zero (+0.0f, every
// element): the device clears its copy instead of receiving the zeros, so
// the result is gpu_train_mvt's bit for bit with one transfer fewer
bool   gpu_train_mvt0(model_t *m, const gguf_tensor *w, const float *dy,
                      float *dx, int n_in, int n_out, int nb);
// the transposed products the device completed in this run (failures excluded), never reset: a caller tells where
// one call ran from the difference across it. 0 without a training device
long   gpu_train_mvt_done(model_t *m);
// NemoChonk's routed experts in Metal training: y[r][o] = W[o] . xq[r] for an MXFP4 slice on rows of canonical Q8
// blocks (n_in / 32 a row), the engine's CPU order to the bit, the clamped ReLU^2 applied when act; the slice takes a
// budgeted slot of its own. false: not here or failed, and the caller computes it on the CPU
bool   gpu_train_nc_mxfp4(model_t *m, const gguf_tensor *w, const void *xq, int rows, float *y, int n_in, int n_out,
                          bool act);
// R8.19: y[t][j] = sum_i W[j][i] x[t][i] (+ bias[j]) for t < nb on the same
// context, rows x_stride / y_stride apart: a batch-invariant product (column
// t's value does not depend on the other columns of the call), the training
// step's forward products in device mode. Not the CPU's bits. false = no
// context, no kernel for the type, a scaled tensor, or the VRAM budget: the
// caller computes it on the CPU.
bool   gpu_train_mm(model_t *m, const gguf_tensor *w, const float *x,
                    int x_stride, float *y, int y_stride, int n_in, int n_out,
                    const float *bias, int nb);
#ifdef RUNNER_GPU_METAL
// Gemma 4's backward recomputes its per-layer embeddings over the whole
// window. The CPU uses the dequantized float tile there for wide batches.
bool   gpu_train_ple_mm(model_t *m, const gguf_tensor *w, const float *x,
                        int x_stride, float *y, int y_stride, int n_in, int n_out,
                        const float *bias, int nb);
#endif
// R8.24.1: up to GPU_MM_PARTS of those products of ONE input x in one round
// trip (x sent once, one sync); each part is gpu_train_mm's product bit for
// bit, the weights taken up in the parts' order. Returns the parts computed,
// bit s for part s; the caller computes the others (0: none, as when
// gpu_train_mm returns false).
enum { GPU_MM_PARTS = 4 };
typedef struct {
    const gguf_tensor *w;
    float *y;
    int y_stride, n_out;
    const float *bias;
} gpu_mm_part;
unsigned gpu_train_mm_parts(model_t *m, const gpu_mm_part *p, int np,
                            const float *x, int x_stride, int n_in, int nb);
// R8.24.1: pinned host memory for the context's copies; only their speed
// depends on it, never a value. gpu_train_pin registers [p, p + bytes) with
// the driver until gpu_train_free (the range must outlive the context);
// false leaves it pageable. gpu_train_host_buf hands out slot's pinned block
// of at least bytes, owned by the context and the same block from call to
// call (its contents are not kept when it grows); NULL when none can be had.
enum { GPU_TRAIN_HBUF = 4 };
bool   gpu_train_pin(model_t *m, void *p, size_t bytes);
void  *gpu_train_host_buf(model_t *m, int slot, size_t bytes);
// R8.24.1 B1, the kernel gate's entry: the device twins of a gated FFN's
// activation and adjoint over n host floats, h = act(g)*u, dg = dh*u*act'(g),
// du = dh*act(g) (model.c gated_act, act_d, act_f). false: no context, no
// kernel in this PTX, or an activation they do not cover (ACT_SILU only).
// R8.24.1 B2, the kernel gate's entry: the device twins of rmsnorm and its
// adjoint (k_trn_fw, k_trn_bw) over a->rows rows of n host floats: y = the
// forward of x, dx += the adjoint of dy (rows at the strides a gives). w: one
// n-vector for every row, or NULL (the weightless form). false: no context or
// no kernel in this PTX.
bool   gpu_train_rmsnorm_check(model_t *m, const trn_args *a, const float *x,
                               const float *w, const float *dy, float *y, float *dx);
// R8.24.1 B3, the kernel gate's entry: the device twin of rope_apply
// (a->adjoint 0) or rope_unapply (1), k_trope, over a->T host rows of v
// (a->stride floats apart) in place; fr: the layer's a->half_dim inverse
// frequencies. false: no context or no kernel in this PTX.
bool   gpu_train_rope_check(model_t *m, const trope_args *a, const float *fr, float *v);
// R8.24.1 B8, the kernel gate's entry: the device twin of the forward's K/V
// store (k_tkv_store) over a->rows host rows of a->n floats (a->src_stride
// apart) into dst's rows (a->row_bytes apart) in kind 0 (f16, fp16.h's
// rounding) or 3 (f32). dst goes up first: the bytes between rows come back
// unchanged. false: no context, no kernel in this PTX, or another kind.
bool   gpu_train_kv_store_check(model_t *m, const tkv_args *a, const float *src,
                                unsigned char *dst);
// R8.24.1 B R1, the resident step (out/r8241/B-resident-design.md): the
// device bytes its planes may take beside what is held now; its planes for a
// step of T rows (the training K/V rows, the norm weights, the rope tables);
// one taped forward round of n rows at pos on the device (m->x in, the final
// hidden back in m->x, the tape's and the K/V rows kept on the device for the
// resident backward). false: the step fails.
size_t gpu_train_res_avail(model_t *m);
// the bytes the training contexts' scratch planes hold now: 0 after every
// gpu_train_free (#935: the resident planes were never freed)
size_t gpu_train_scratch_bytes(void);
bool   gpu_train_res_begin(model_t *m, int T);
bool   gpu_train_res_round(model_t *m, int n, int pos);
// R2: the resident backward. dx (the head's adjoint, T rows) up once; layer
// l's backward on the device's tape and K/V rows, dx staying on the device;
// every launch done. false: the step fails.
bool   gpu_train_res_bw_begin(model_t *m, const float *dx, int T);   // dx NULL: R3's head wrote it
// R3: the head on the device for a resident step. _begin: its planes for a
// round of `rows`, the output norm and suppressed ids up once, the step's dx
// plane zeroed; NULL, or why the head stays on the host this step. Per round
// after gpu_train_res_round(m, n, pos): the nc scored rows (nruns runs of the
// round's rows, run_b[k] .. run_b[k] + run_len[k] - 1), their targets and
// weights (pos_w NULL: none), the head's adjoint into dx at those positions,
// each row's normalizer (lse) and transformed target logit back. false: the
// step fails.
const char *gpu_train_res_head_begin(model_t *m, int rows);
bool   gpu_train_res_head(model_t *m, int n, int pos, const int *run_b, const int *run_len,
                          int nruns, const int32_t *targets, const float *pos_w, int nc,
                          double *lse, float *z_target);
bool   gpu_train_res_layer_bw(model_t *m, int l);
bool   gpu_train_res_bw_end(model_t *m);
bool   gpu_train_res_dx_pull(model_t *m, float *dx, int T);
// R8.24.1 B R0, the kernel gate's entry: the residual add's twin (k_tadd),
// x (a->rows host rows, a->x_stride apart) += y (a->y_stride apart) in
// place. false: no context or no kernel in this PTX.
bool   gpu_train_add_check(model_t *m, const tadd_args *a, float *x, const float *y);
// R8.24.1 B4, the kernel gate's entry: the device twin of the forward's
// attention (k_tattn, attn_run for one (t, head) a block) over a->T positions:
// q rows a->q_dim apart in, the K / V rows (a->k_row_b / v_row_b bytes apart,
// kinds a->kind_k / kind_v: 0 f16, 3 f32) in, ao rows out. false: no context,
// no kernel in this PTX, or a shape or kind it does not take.
bool   gpu_train_attn_fw_check(model_t *m, const tattn_args *a, const void *kc,
                               const void *vc, const float *q, float *ao);
// R8.24.1 B5, the kernel gate's entry: the device twin of the head (k_thead)
// over a->rows host rows of a->V logits a->stride apart, in place: for each
// row with targets[r] >= 0, lse[r] and z_target[r] (the transformed row's
// normalizer and target logit) and the row's adjoint (pos_w[r] its weight,
// pos_w may be NULL; suppress: a->n_suppress ids). false: no context or no
// kernel in this PTX.
bool   gpu_train_head_check(model_t *m, const thead_args *a, float *z, const int32_t *targets,
                            const float *pos_w, const int32_t *suppress, double *lse,
                            float *z_target);
// R8.24.1 B7, the kernel gate's entry: the device twin of adam_buf (k_tadam)
// over a->n host parameters, th, mo and vo in place. false: no context or no
// kernel in this PTX.
bool   gpu_train_adam_check(model_t *m, const tadam_args *a, float *th, const float *g,
                            float *mo, float *vo);
// R8.24.1 B R4, the kernel gate's entry: the device twin of
// model_lora_grad_scale's loop (k_tscale), g[i] *= f over n host floats in
// place. false: no context or no kernel in this PTX.
bool   gpu_train_scale_check(model_t *m, float *g, size_t n, float f);
// R4 of the resident step, AdamW on the device (model_lora_res_adam_step,
// which takes the step's norms and their finite check from the host's code on
// the host's copy of the gradients). gpu_train_res_adam_ok: its kernels are in
// this PTX. The moments live in two arenas laid out by the sites the step
// pushed (per layer Q K V O gate up down, each A then B: the host's table
// order), zeroed at the start. _optim_put: a site's moments up (NULL arrays:
// zeros); _optim_get: back. gpu_train_res_adam: each site's own gradients
// times scale where it is not 1 (k_tscale, in place), checked finite
// (k_tfinite), and when all are AdamW (k_tadam: a's constants, a->n per
// segment) on every site's A and B with the arenas' moments. plant_nan, a test
// seam: the device's first gradient made NaN before the check. 1: done; 0: a
// gradient on the device is not finite, nothing updated; -1: the device
// failed. gpu_train_site_ab_pull: a site's A and B back to the host.
bool   gpu_train_res_adam_ok(model_t *m);
bool   gpu_train_res_optim_put(model_t *m, int l, int which, const float *ma, const float *va,
                               const float *mb, const float *vb);
bool   gpu_train_res_optim_get(model_t *m, int l, int which, float *ma, float *va, float *mb,
                               float *vb);
int    gpu_train_res_adam(model_t *m, float scale, const tadam_args *a, bool plant_nan);
bool   gpu_train_site_ab_pull(model_t *m, int l, int which, float *a, float *b);
bool   gpu_train_ffn_check(model_t *m, int act, const float *g, const float *u,
                           const float *dh, float *h, float *dg, float *du, int n);
// R8.24.1 B6, the kernel gate's entry: the device twins of one site's adapter
// on host arrays, in the host's order (lora_apply, then the backward's passes):
// y += s B (A x); ga, gb accumulate; dx += s A^T (B^T dy). x, dx rows n_in
// apart, y, dy rows n_out apart. false: no context or no kernel in this PTX.
bool   gpu_train_lora_check(model_t *m, int r, int n_in, int n_out, int nb, float s,
                            const float *A, const float *B, const float *x,
                            const float *dy, float *y, float *ga, float *gb, float *dx);
// R8.24.1 B: the device-resident FFN of a gated SiLU layer (the products, B1,
// B6), for --train-gpu. gpu_train_ffn_dev_ok: its kernels are in this PTX and
// the device holds every tensor. A backward pushes each FFN site's adapter
// (which 0 gate, 1 up, 2 down; ga and gb continue from the host's values) and
// pulls the gradients back at its end. gpu_train_ffn_fw: the taped forward's
// FFN, x in, the down output into y (n_embd of each row, strides in floats;
// false before y is touched). gpu_train_ffn_recompute: the backward's
// recompute of the gate, up and act(g)*u of xn2, kept on the device for
// gpu_train_ffn_bw: the three sites' backward in the host's order, dbr in,
// dxn2 out (T packed rows).
bool   gpu_train_ffn_dev_ok(model_t *m);
bool   gpu_train_site_push(model_t *m, int l, int which, const float *a,
                           const float *b, const float *ga, const float *gb,
                           int r, int n_in, int n_out, float s);
bool   gpu_train_site_pull(model_t *m, int l, int which, float *ga, float *gb);
bool   gpu_train_ffn_fw(model_t *m, int l, const gguf_tensor *wg, const gguf_tensor *wu,
                        const gguf_tensor *wd, const float *x, int x_stride, float *y,
                        int y_stride, int E, int nff, int nb);
// R8.24.1 B, the layer driver's first slot: as gpu_train_ffn_fw with x the
// residual rows, the FFN's RMS norm (nw, NULL the weightless form, eps) run on
// the device first (B2's k_trn_fw, model.c rmsnorm's twin). false before y is
// touched: the caller then runs the host's norm and FFN.
bool   gpu_train_ffn_fw_norm(model_t *m, int l, const gguf_tensor *wg, const gguf_tensor *wu,
                             const gguf_tensor *wd, const float *nw, float eps,
                             const float *x, int x_stride, float *y, int y_stride, int E,
                             int nff, int nb);
bool   gpu_train_ffn_recompute(model_t *m, int l, const gguf_tensor *wg,
                               const gguf_tensor *wu, const float *xn2, int E, int nff,
                               int T);
bool   gpu_train_ffn_bw(model_t *m, int l, const gguf_tensor *wg, const gguf_tensor *wu,
                        const gguf_tensor *wd, const float *dbr, float *dxn2, int E,
                        int nff, int T);
// RUNNER_TRAIN_PROF: seconds inside gpu_train_mm / gpu_train_mvt (transfers
// and syncs included), their counts, and the kernels' share (the launch and
// its sync) since the last call, which resets them
void   gpu_train_prof(model_t *m, double *t_mm, long *n_mm, double *t_mvt,
                      long *n_mvt, double *k_mm, double *k_mvt);
// the same counters' wall time (gpu_train_mm + gpu_train_mvt) so far, read
// without resetting them: the profile samples it at every phase boundary to
// split a phase's time into the device products' and the host's
double gpu_train_dev_wall(model_t *m);
// R8.21: the Gated DeltaNet recurrence of a --train-gpu step on the device,
// one step function (kernels_train.cuh tdn_rows) for the taped forward's
// rounds, the backward's recompute and its reverse sweep, so all three see
// the same states. Not the CPU's bits; deterministic. gpu_train_dn_ok: the
// context has the kernels and takes this shape (hv == sk, a multiple of
// TDN_ROWS up to TDN_MAX_HV), the same answer for every call of a run.
// gpu_train_dn_fw: y [T][inner] from cv / beta / decay (kernel_args.h
// tdn_args.h). With a state ([nh][hv][hv], read and written back) it is a
// forward round; with state NULL it is the recompute, from a zero state,
// and it keeps its inputs and a checkpoint every C positions on the device
// for gpu_train_dn_bw on the same cv, which writes dq, dk [nh][T][sk], dv
// [T][inner], dbeta and ddecay [T][nh] from dy [T][inner]. false = the
// caller computes that part on the CPU (a failure is noted once on stderr).
bool   gpu_train_dn_ok(model_t *m, const tdn_args *a);
bool   gpu_train_dn_fw(model_t *m, const tdn_args *a, const float *cv,
                       const float *beta, const float *decay, float *state,
                       float *y);
bool   gpu_train_dn_bw(model_t *m, const tdn_args *a, const float *cv,
                       const float *dy, float *dq, float *dk, float *dv,
                       float *dbeta, float *ddecay);
// the record's count of those calls: run on the device, and failed there
// (each failed one ran on the CPU)
void   gpu_train_dn_counts(model_t *m, long *dev, long *failed);
// A forward round's state stays on the device for the next round, and the
// host's copy (the state argument) goes stale. gpu_train_dn_pull brings
// every such state back to its host buffer (false = one could not be, and
// the host's copy is wrong); the trainer calls it where its device mode
// ends and before any CPU code reads a state. gpu_train_dn_reset: the host
// states were zeroed (model_recurrent_reset), so are the device's.
bool   gpu_train_dn_pull(model_t *m);
// A --train-gpu step's attention backward (the score and softmax adjoint,
// model.c attn_bw_run) on the device: dq += .., dk += .., dv += .. from the
// layer's f16 K / V cache rows, q and dao (tdn_args.h tab_args). Within
// rounding of the CPU's (its probabilities are recomputed in another
// order); deterministic. false = the caller computes it on the CPU (a
// failure is noted once on stderr). gpu_train_attn_counts: the record's
// calls run on the device and failed there.
bool   gpu_train_attn_bw(model_t *m, const tab_args *a, const void *kc,
                         const void *vc, const float *q, const float *dao,
                         float *dq, float *dk, float *dv);
void   gpu_train_attn_counts(model_t *m, long *dev, long *failed);
void   gpu_train_dn_reset(model_t *m);
// where the weights went: tensors and bytes cached on the device, the ones
// the budget kept on the CPU, and the budget with whether a flag set it (the
// train record names all of it: the split decides the adapter's bits, and
// --train-gpu-budget with the recorded budget reproduces the split)
void   gpu_train_placement(model_t *m, int *on_dev, size_t *dev_bytes,
                           int *on_cpu, size_t *cpu_bytes, size_t *budget,
                           bool *budget_set);
// Inkling 2 Mini's --train-gpu (Metal; elsewhere these decline): place a float32 matrix of the reference route,
// the slot or -1 (left on the CPU, counted); count tensors that train on the CPU by design; the two products in the
// host loops' exact arithmetic, y [T][n_out] (stride ys) from x [T][n_in] (stride xs) over rows row0.. of the slot,
// and dx_out = dx_in + W^T dy, each with a flag per output the caller recomputes on the host. 0, or -1 (the call
// wrote nothing the caller reads; the tensor is then on the CPU for the rest of the run).
int    gpu_train_ink2_place(model_t *m, const float *data, size_t floats, const char *name);
void   gpu_train_count_cpu(model_t *m, int n, size_t bytes);
void   gpu_train_ink2_demote(model_t *m, int slot);   // a host staging failure: the slot's tensor is the CPU's
// Inkling's experts under --train-gpu (Metal; elsewhere they decline): the slots' bound (the budget left after the
// matrices, and the host cache's bound); an expert's rows product or its transposed chain (every term, from dx_in) on
// its slot (keyed by layer, stack, expert; uploaded from W on a miss): 0 done (flags per output, the host recomputes
// the flagged), 1 declined (the host computes it), -1 failed (nothing written; the device experts are then off for
// the run); the caller's own staging failure turns them off too (gpu_train_ink2_experts_off); the counts
int    gpu_train_ink2_expert_rows(model_t *m, int layer, int stack, int e, const float *W, int n_out, int n_in, int T,
                                  const float *x, float *y, unsigned char *flags);
int    gpu_train_ink2_expert_mvT(model_t *m, int layer, int stack, int e, const float *W, int n_out, int n_in, int T,
                                 const float *dy, const float *dx_in, float *dx_out, unsigned char *flags);
void   gpu_train_ink2_expert_cap(model_t *m, size_t bound);
void   gpu_train_ink2_experts_off(model_t *m);
void   gpu_train_ink2_expert_stats(model_t *m, long *uploads, long *evictions, size_t *peak, size_t *cap, bool *off);
int    gpu_train_ink2_rows(model_t *m, int slot, size_t row0, int n_out, int n_in, int T, const float *x,
                           size_t xs, float *y, size_t ys, unsigned char *flags);
int    gpu_train_ink2_mvT(model_t *m, int slot, size_t row0, int n_out, int n_in, int T, const float *dy,
                          const float *dx_in, float *dx_out, unsigned char *flags);

// D2 on the device (R8.7.2): place the loaded adapter's A/B in VRAM for every
// GPU-resident layer, so an offloaded projection gets the same y += scale*B(Ax)
// the host hook applies to a CPU-resident one. Called once, after the adapter
// is parsed and before any forward. false = this backend cannot apply adapters
// on the device (no kernels, no VRAM, a rank past the kernel's bound), and the
// CALLER MUST REFUSE the combination: serving an unadapted model quietly is
// invisible in the output and reads as a weak adapter. Returns true having
// done nothing when the split left every adapted layer on the host.
bool   gpu_lora_bind(model_t *m);
void   gpu_lora_unbind(model_t *m);

bool   gpu_forward_batch(model_t *m, const int32_t *tokens, int n, int pos,
                         bool want_logits, float **logits);
void   gpu_free(model_t *m); // releases GPU buffers; KV pointers become invalid
// Stop using the GPU for this model after a runtime failure, releasing
// whatever the backend can release while leaving the model usable on the CPU.
// Distinct from gpu_free: a backend whose KV cache lives in GPU-owned memory
// (Metal's unified buffers) cannot free it here, because the CPU path is about
// to read those very rows. CUDA can and does — the host KV copy is
// authoritative there — so a slot that falls back mid-run hands its VRAM, and
// its reference to the shared weights, straight back.
void   gpu_disable(model_t *m);

// R3.68: rows [0, rows) of the KV cache ready for the device before a forward
// encodes them. false: they do not fit (why says why), and the caller
// continues on the CPU, which reads the same rows from the same host memory.
// A backend whose cache is allocated whole returns true.
bool   gpu_kv_reserve(model_t *m, int rows, char *why, size_t cap);
// R3.68: the KV rows the device maps now and its grow step, for the route
// record; false where the cache is allocated whole.
bool   gpu_kv_rows(const model_t *m, int *mapped, int *step);
// True when the last partial-split gpu_forward_batch streamed the trailing
// host layers on the device as well, leaving the post-(n_layer-1) last row in
// m->x and all n_layer KV rows synced to host caches.
bool   gpu_partial_ran_all(const model_t *m);
// R6.98: last runtime failure detail on the active backend (command buffer
// NSError, scratch allocation, weight-wrap, or KV-map failure), or "" when
// none. Read by gpu_runtime_failure() before gpu_disable() releases the handle.
const char *gpu_last_error(const model_t *m);

// Recurrent-state transfer (turn mark, model_recurrent_mark). A backend that
// keeps the recurrent fold on the device (CUDA: q35_hist/q35_state for
// qwen35, mamba_conv/mamba_state for the Mamba-2 families) copies every
// device-resident recurrent layer's LIVE state to / from the host buffers
// (m->ssm_conv_state / m->ssm_state_mem) at that layer's offset, so the
// host-side snapshot seam sees the whole fold. Host-resident layers (past
// gpu_layers) are untouched: their rows are already live. A backend whose
// recurrent layers all run on the host (Metal, none) moves nothing and
// returns true. false = a copy failed and the caller must treat the fold as
// lost (recompute from position 0).
bool   gpu_recurrent_download(model_t *m);
bool   gpu_recurrent_upload(model_t *m);
// Speculative rollback of a device-resident fold without the host round
// trip: mark before the verify forward, roll back after it (valid for exactly
// one forward in between; false = rebuild the fold from the history).
bool   gpu_recurrent_rollback_mark(model_t *m);
bool   gpu_recurrent_rollback(model_t *m);
bool   gpu_recurrent_restore_row(model_t *m, int r);   // after row r of the last keep-forward

// NextN/MTP head on the device (hyper-connection families, full split). The
// hidden rows the head consumes stay on the device: note_row copies the
// trunk's wide residual row into the pending slot, queue_pending files it
// into the queue slot, run drafts from the queue (or from the chained hidden
// when `chained`) and leaves the logits in m->mtp_logits. false from bound =
// the CPU head (model.c mtp_run) is the one in use.
bool   gpu_mtp_bound(const model_t *m);
bool   gpu_mtp_note_row(model_t *m, int row);
bool   gpu_mtp_queue_pending(model_t *m, int slot);
bool   gpu_mtp_reset(model_t *m, int pos);
bool   gpu_mtp_run(model_t *m, bool chained, int slot0, const int32_t *tok, int n, int pos,
                   bool want_logits);   // n <= 64 rows per call

// ------------------------------------------- batched decode (backend half)
//
// One decode step for several independent sequences in a single microbatch.
// Every sequence keeps its own KV cache, its own position and its own logits;
// what is shared is the *work*, because a decode step is weight-bandwidth
// bound and reading the weights once for N tokens costs barely more than
// reading them once for one.
//
// The contract that makes this usable is numerical, not structural: a batched
// step must produce, for each sequence, the bits a lone step would have
// produced. Nothing here reduces across sequences, and the matvecs pick the
// multi-column twin of whatever kernel the batch-1 path would have used, so
// that holds by construction rather than by luck. See gpu_batch_decode.
typedef struct gpu_batch gpu_batch;
// Group n sequences loaded from one file into a reusable microbatch context.
// NULL = this backend/model cannot batch, and the caller decodes one by one.
// Speculative verification on a fully offloaded target needs two things the
// CPU path gets for free: readable post-final-layer hidden state (so the
// per-row head can run) and per-row logits. A unified-memory backend can
// provide both; a discrete one cannot without copies it does not have.
// gpu_spec_keep_ok says whether THIS backend supports it; gpu_spec_logits
// returns row b of the logits the last spec-flagged forward produced.
bool       gpu_spec_keep_ok(const model_t *m);
// The host wrote KV rows from `lo` on behind the backend's back (a prefix
// snapshot or a session image installed into the host cache): a backend that
// mirrors the cache on the device takes them from the host before it reads
// them again. A unified-memory backend's buffer is the host cache.
void       gpu_kv_host_wrote(model_t *m, int lo);
// S2 (R18.12.2): pull any dirty device KV rows in [0, upto) back into the host
// kcache/vcache (upto < 0 syncs the whole dirty span). Returns true when host
// rows [0, upto) are valid, false on device copy error (leaving rows dirty).
bool       gpu_kv_sync_host(model_t *m, int upto);
// Query [lo, hi) of host KV rows currently lagging on the device (0, 0 if clean).
void       gpu_kv_dirty_range(const model_t *m, int *lo, int *hi);
// In-process test seam: inject a failure inside gpu_kv_sync_host().
void       gpu_test_set_kv_sync_fail(bool on);
// Whether a full offload copies every row's final residual into m->x
// when m->want_hidden is set (model_hidden_states). A backend that
// says no is run on the CPU for that forward instead.
bool       gpu_hidden_rows_ok(const model_t *m);
float     *gpu_spec_logits(model_t *m, int row);

// The backend's own facts for the route record (model_route_note, plan P1):
// CUDA whether single-token decode replays its captured graph, Metal whether
// decode fusion is on; "" when the backend has none to add.
const char *gpu_route_detail(const model_t *m);

// Group n sequences loaded from one file into a reusable microbatch context.
// NULL = this backend/model cannot batch, and the caller decodes one by one;
// when why is non-NULL and why_cap > 0, writes a human-readable decline reason.
gpu_batch *gpu_batch_create(model_t **seqs, int n, char *why, size_t why_cap);
void       gpu_batch_free(gpu_batch *b);
// Evaluate one token for each of the n sequences named by idx (indices into
// the create() array). tok[i]/pos[i] are that sequence's token and KV write
// position; out[i] receives its logits, owned by the batch and valid until
// the next call. false = nothing was evaluated, decode these sequences singly.
bool       gpu_batch_decode(gpu_batch *b, const int *idx, const int32_t *tok,
                            const int *pos, int n, float **out);
// R3.82: the last gpu_batch_decode returned false after its step ran: a
// member's recurrent state on the device may have advanced, so the caller must
// not decode those sequences again on the device. It recovers each one with
// gpu_recurrent_rescue and releases its backend (model_batch_decode). False
// after a plain refusal ("nothing was evaluated").
bool       gpu_batch_failed_stepped(const gpu_batch *b);
// The sequence's pre-forward recurrent snapshot to the host's fold buffers,
// every copy checked; true when the backend holds none to read. False: the
// host has no verified pre-step state.
bool       gpu_recurrent_rescue(model_t *m);
// A batch holds its own reference to the device data its members share, so
// its graphs and buffers outlive the members' backends safely; this releases
// them, and that reference, once the batch can no longer step (its lead gave
// up its backend). The batch then declines every step. No-op otherwise.
void       gpu_batch_release_orphaned(gpu_batch *b);
// True once the batch's device side has been released (orphaned) or b is NULL.
bool       gpu_batch_is_orphaned(const gpu_batch *b);
// Did the last successful decode use non-identity Metal GEMM tiles for any
// weight product? A policy switch alone is not evidence that a tile ran.
bool       gpu_batch_tiles_used(const gpu_batch *b);

// R4.48.9: Inkling 2 Mini's weights on the device: each tensor its rows as the file stores them (the type and row
// stride of the fast route's views; an expert stack's per-expert factors beside its rows, never folded in). A handle
// owns its device buffers. gpu_ink2_put copies one tensor up: its index, or -1 (no device, or no device memory).
// gpu_ink2_get copies tensor i back (rows: the bytes put; scale: the factors put, or NULL). The test-only readback
// (model_inkling2_cuda_readback) decodes both sides with dequant_row and compares them bit for bit.
typedef struct gpu_ink2 gpu_ink2;
#ifdef RUNNER_GPU_METAL
unsigned long gpu_metal_product_dispatches(void);
unsigned long gpu_metal_product_buffers(void);   // test: physical submissions, failed ones included
unsigned long gpu_metal_qwen4_attn_dispatches(void);
unsigned long gpu_metal_qwen4_dn_dispatches(void);
unsigned long gpu_metal_qwen4_qsa_dispatches(void);
unsigned long gpu_metal_mtp_runs(unsigned long *rows, unsigned long *failed);   // the device head's runs in this process
size_t     gpu_metal_mtp_workspace_bytes(int n_embd, int n_vocab, int n_batch);   // its buffers, per slot
typedef struct {
    size_t project_x, project_y, dn_x, dn_y, query_row, heads;
} gpu_qwen4_scratch_shape;
gpu_qwen4_scratch_shape gpu_qwen4_metal_scratch_shape(const model_t *m, const gguf_file *g);
size_t     gpu_qwen4_metal_scratch_bytes(gpu_qwen4_scratch_shape shape, int ctx, int batch);
bool       gpu_qwen4_metal_requested(const model_t *m);
bool       gpu_qwen4_metal_bind(model_t *m, bool ordered);
// Single-command-buffer 40-layer Qwen4 Metal graph: 1 computed, 0 declined to host-graph, -1 device error.
int        gpu_qwen4_metal_forward_batch(model_t *m, const int32_t *tokens, int n, int pos,
                                         bool want_logits, float **logits_out);
bool       gpu_qwen4_metal_head_rows(model_t *m, int row0, int nrows, float *out);
bool       gpu_qwen4_metal_dn_ready(const model_t *m);
// By default pass the beta and alpha projections for the device to compute the gates.
// In CPU order (k_dn_recur_cpu), pass the host-computed gates instead: beta and decay per
// (row, head) (model.c dn_gates) and rcp = 1/sqrtf(sk). The rows' outputs before the gated norm, or NULL.
const float *gpu_qwen4_metal_dn(model_t *m, int layer, int first, int n, const float *beta, const float *decay,
                                float rcp);
const char *gpu_qwen4_metal_detail(const model_t *m);
// 1 computed, 0 declined before dispatch, -1 execution error.
int        gpu_qwen4_metal_attn(model_t *m, int layer, int pos, int n, int out_stride, float scale);
// The exact attention (RUNNER_QWEN4_METAL_CPU_ORDER=1): the scores and values on the device in the CPU's order,
// each row's softmax by softmax_row on the host, in place over the row's [head][key] probabilities (keys apart),
// whose positions are map[1..map[0]]. 1 computed, 0 declined as gpu_qwen4_metal_attn declines, -1 failed.
int        gpu_qwen4_metal_attn_exact(model_t *m, int layer, int pos, int n, int out_stride, float scale,
                                     void (*softmax_row)(void *ctx, int b, const uint32_t *map, float *probs,
                                                         int keys),
                                     void *ctx);
unsigned long gpu_metal_qwen4_attn_exact_tiles(void);
int        gpu_qwen4_metal_mm(model_t *m, const gguf_tensor *w, const float *x, int xs, float *y, int ys,
                             int ni, int no, const float *bias, int cols);
typedef struct {
    const gguf_tensor *w;
    const float *x;
    int xs;
    float *y;
    int ys;
    int ni;
    int no;
    const float *bias;
    int cols;
} qwen4_metal_mm_part;
int        gpu_qwen4_metal_mm_parts(model_t *m, const qwen4_metal_mm_part *parts, int np);
// RUNNER_QWEN4_METAL_CPU_ORDER: the same product in the CPU's own order for the call (`batched`: mv_rows'
// dequantize-then-f32 order, else the native dot). 1 computed, 0 declined as gpu_qwen4_metal_mm declines, -1 an
// execution error, -2 no kernel holds that order for this type, -4 a row wider than its int32 row stride: never
// computed another way.
int        gpu_qwen4_metal_mm_ordered(model_t *m, const gguf_tensor *w, const float *x, int xs, float *y, int ys,
                                     int ni, int no, const float *bias, int cols, bool batched);
struct gpu_ink2_lora_pair;
// An adapter delta on the products route: y (T rows ys apart) += scale * B (A x) (x T rows xs apart) with the pair's
// A and B, in lora_apply's chains output for output (k_ink2_lora_a / k_ink2_lora_b). False: nothing written.
bool       gpu_qwen4_metal_lora(model_t *m, const struct gpu_ink2_lora_pair *p, int r, float scale, int n_out,
                                int n_in, int T, const float *x, int xs, float *y, int ys);
#endif

struct ink2_lin_ctx;
int        gpu_ink2_lin_group(gpu_ink2 *h, const struct ink2_lin_ctx *parts, int n);
int        gpu_ink2_lin_chain(gpu_ink2 *h, const struct ink2_lin_ctx *a, int na,
                              const struct ink2_lin_ctx *b, int nb);

gpu_ink2  *gpu_ink2_bind(void);
int        gpu_ink2_put(gpu_ink2 *h, const void *rows, size_t bytes, const float *scale, int n_scale);
bool       gpu_ink2_get(gpu_ink2 *h, int i, void *rows, size_t bytes, float *scale, int n_scale);
size_t     gpu_ink2_bytes(const gpu_ink2 *h);   // the device bytes held
int        gpu_ink2_count(const gpu_ink2 *h);   // the tensors put
// whether the handle's products (gpu_ink2_lin) take tensors of this ggml type: its module has the type's kernel
bool       gpu_ink2_runs(const gpu_ink2 *h, int type);
// R4.48.39 stage 2: whether the handle runs an expert stack of this type (its segmented kernel too)
bool       gpu_ink2_seg_runs(const gpu_ink2 *h, int type);
// R4.48.39 stage 2, experts (1): whether a stack of this type with per-expert factors (.scale) runs on the device
bool       gpu_ink2_seg_scaled(const gpu_ink2 *h, int type);
// the products' activation and output buffers allocated now at these sizes, so a fit check made after it counts them;
// gpu_ink2_lin then runs a wider product's columns in groups these buffers hold (at least one column, the one case
// that grows them). False: no device memory.
bool       gpu_ink2_reserve(gpu_ink2 *h, size_t x_bytes, size_t y_bytes);
// TEST-ONLY: the products' output buffer's bytes now (gpu_ink2_reserve's, unless a product grew it)
size_t     gpu_ink2_lin_out_bytes(gpu_ink2 *h);
// G2a: y[t][o] = scale * dot(row row0 + o of tensor i, x[t]) for t < T, o < n_out, on the device: the activations up,
// one batch-1 matvec launch per column (each column's sums in that kernel's fixed order whatever T is), the rows back.
// x is T rows n_in apart, y T rows n_out apart (contiguous; the caller gathers). type: the tensor's ggml type,
// row_bytes its row stride. scale other than 1 only for NVFP4 (the kernel's own factor). False: a device failure.
// Inkling's adapter delta on the device (Metal; elsewhere NULL and false). A pair is one instance's A and B for one
// projection, owned by the pair (both made or neither, freed together), never a tensor of the shared handle;
// gpu_ink2_lora: y [T][n_out] += scale * B (A x) in the host's chains. gpu_ink2_lora_pairs_live: the pairs alive in
// the process (TEST-ONLY, the cleanup check).
typedef struct gpu_ink2_lora_pair gpu_ink2_lora_pair;
bool       gpu_ink2_lora_ok(const gpu_ink2 *h);
gpu_ink2_lora_pair *gpu_ink2_lora_pair_new(gpu_ink2 *h, const float *a, size_t na, const float *b, size_t nb);
void       gpu_ink2_lora_pair_free(gpu_ink2_lora_pair *p);
size_t     gpu_ink2_lora_pair_bytes(const gpu_ink2_lora_pair *p);
long       gpu_ink2_lora_pairs_live(void);
bool       gpu_ink2_lora(gpu_ink2 *h, const gpu_ink2_lora_pair *p, int r, float scale, int n_out, int n_in, int T,
                         const float *x, float *y);
bool       gpu_ink2_lin(gpu_ink2 *h, int i, int type, size_t row_bytes, int64_t row0, int n_out, int n_in, int T,
                        const float *x, float *y, float scale);
// G2b step 1: one application's expert body on the device, the router's choice given (chosen [T][E] 0/1, wt [T][E]):
// for each used expert in ascending index, its positions' x gathered, gate_up (tensor i13, rows e*2F.., type13,
// rb13 a row) a column at a time with factor s13[e] (NULL: 1), Inkling's SwiGLU (gate and up capped by gate_cap and
// up_cap, times the gate's sigmoid), down (i2) with s2[e], and out[t] += wt[t][e] * down in ascending expert index.
// x and out [T][H]. Factors only on NVFP4. False: a device failure, or the kernels are not in the module
// (gpu_ink2_experts_ok). Since the gap note's D2 the body runs FUSED: one gather, one segmented gate_up, one SwiGLU,
// one segmented down over every (expert, position) column, and one per-position weighted sum in ascending expert
// order, the same bits as the former per-expert launches (TEST-ONLY gpu_ink2_test_experts_ref(h, 1) runs those).
// gpu_ink2_reserve_experts allocates its buffers for T positions x U used experts now (for the fit check).
bool       gpu_ink2_experts(gpu_ink2 *h, int i13, int i2, int type13, int type2, size_t rb13, size_t rb2, int H, int F,
                            int E, int T, const float *x, const unsigned char *chosen, const float *wt,
                            const float *s13, const float *s2, float gate_cap, float up_cap, float *out);
bool       gpu_ink2_experts_ok(const gpu_ink2 *h);
bool       gpu_ink2_reserve_experts(gpu_ink2 *h, int T, int H, int F, int E, int U);
void       gpu_ink2_test_experts_ref(gpu_ink2 *h, int on);
// D1a: one message step of the loop's message gates on the device, ink2_message_steps_c's fast path operation for
// operation: per role k (n_roles <= 3) and position t: gh = [norm(x_k[t]), norm(m_k[t])] (the unweighted RMS norm,
// eps), d = wd_k gh (r rows of 2H), fa = wf_k d and ga = wg_k d (H rows of r), out_k[t] = (1 - tanh fa) x_k[t] +
// tanh(ga) m_k[t] with the host's p_tanhf (pmath.h) ported to the device line for line. x_k and out_k [T][H] (host
// memory), m_k rows of H at stride ms_stride. The views by device index, ggml type and factor (1: none). One upload of
// the x and message rows, one download of the outputs. False: a device failure, or the kernels are not in the module.
typedef struct { int i_d, i_f, i_g, t_d, t_f, t_g; float s_d, s_f, s_g; } gpu_ink2_msg_role;
bool       gpu_ink2_msg_steps(gpu_ink2 *h, int n_roles, int T, int H, int r, float eps, const gpu_ink2_msg_role *roles,
                              const float *const *xs, const float *const *ms, size_t ms_stride, float *const *outs);
bool       gpu_ink2_msg_ok(const gpu_ink2 *h);
// TEST-ONLY: y[i] = the device's port of pmath.h's p_tanhf(x[i]), for i < n
bool       gpu_ink2_test_ptanh(gpu_ink2 *h, const float *x, float *y, int n);
// TEST-ONLY (R4.48.9.2): the expert body's SwiGLU in place over cols columns of act ([cols][2F]: the F gates, then
// the F ups; the result replaces the gates), through k_ink2_swiglu (bounded 0) or k_ink2_swiglu_n (1), as
// gpu_ink2_experts launches them. False: no device, or the kernel is not in the module.
bool       gpu_ink2_test_swiglu(gpu_ink2 *h, float *act, int F, int cols, float gate_cap, float up_cap, int bounded);
// D1b: the router on the device, then the expert body from its choices, in one call: for each of T positions of x
// [T][H] (host memory), the router's logits over the F32 router rows of device tensor ir ([E][H]: a serial dot
// ascending), the scores sigmoid(l) with pmath.h's p_expf ported, the top K by score + br[e] (br host [E]; strict >,
// the lowest index wins a tie), the weights score / (the chosen scores' sum + 1e-20) * scale: ink2_route_one
// operation for operation; then the expert body (gpu_ink2_experts' arguments) on those choices, its tables built on
// the device in ink2_experts_fused's order. chosen_out [T][E] and margin_out [T] (the selection observer's), when
// given, receive the choices and the margins. False: a device failure, or the kernels are not in the module.
bool       gpu_ink2_route_experts(gpu_ink2 *h, int ir, const float *br, float scale, int K, int i13, int i2, int type13,
                                  int type2, size_t rb13, size_t rb2, int H, int F, int E, int T, const float *x,
                                  const float *s13, const float *s2, float gate_cap, float up_cap, float *out,
                                  unsigned char *chosen_out, float *margin_out);
bool       gpu_ink2_route_ok(const gpu_ink2 *h);
// TEST-ONLY (D1b): the device router alone (scores [T][E], choices [T][E], weights [T][E]); and the bare p_expf port
bool       gpu_ink2_test_route(gpu_ink2 *h, int ir, const float *br, float scale, int K, int E, int H, int T,
                               const float *x, float *sc, unsigned char *chosen, float *wt);
bool       gpu_ink2_test_pexpf(gpu_ink2 *h, const float *x, float *y, int n);
// R4.48.9 D1d.1, TEST-ONLY: the decode step's remaining ops on the device, on host arrays (each the host function's
// operations in order; tests/test_inkling2_cuda.c holds them to the host's bit for bit): the RMS norm rows (wt NULL:
// unweighted), the depth attention of the block reads and the message input (the states normed with eps 1e-6 first;
// out[i * ois + t * ots + h]), the short convolution with its history (hist [(K - 1)][C] in and out, NULL none) and its
// store, the residual add and the softcap
bool       gpu_ink2_test_rms_rows(gpu_ink2 *h, const float *x, const float *wt, float *y, int n_rows, int H, float eps);
// TEST-ONLY (R4.48.47 stages B, C): an NVFP4 / IQ3_XXS segmented product through the expert tile and the decode body
// R4.48.47.4: whether device tensor i's rows start at an even address (an IQ4_NL block's scale is a 2-byte load)
bool       gpu_ink2_even(const gpu_ink2 *h, int i);
// R4.48.33: whether NVFP4 device tensor i's decode body can read it (4-aligned, or the shipped byte kernel present)
bool       gpu_ink2_nvfp4_words_ok(const gpu_ink2 *h, int i);
// R4.48.47.4: device tensor i's memory released at load (its index stays, holding nothing)
void       gpu_ink2_release_view(gpu_ink2 *h, int i);
// TEST-ONLY (R4.48.47.4): the next puts' rows off bytes past their allocation's start
void       gpu_ink2_test_put_offset(gpu_ink2 *h, int off);
// TEST-ONLY (R4.48.71, Metal): the Inkling library's contraction check. Runs k_ink2_contract_probe over n elements
// (y0 = a*b + c, y1 = a*b - c*d as written, y2 = fma(a, b, c)) through the Inkling library, or with control through one
// built from the same source without its `#pragma METAL fp contract(off)` line. The caller compares with its own
// strictly compiled unfused y0, y1 and fmaf y2. False: no handle, or not this backend's (CUDA, none).
bool       gpu_ink2_test_contract(gpu_ink2 *h, bool control, const float *a, const float *b, const float *c,
                                  const float *d, float *y0, float *y1, float *y2, int n);
// TEST-ONLY (R4.48.47.4): whether the sized expert body tiles a stack of this type, scaled or not
bool       gpu_ink2_test_tiles(const gpu_ink2 *h, int type, bool scaled);
bool       gpu_ink2_test_segt(gpu_ink2 *h, int type, const void *w, int n_in, int n_out, int E, const float *esc,
                              const int *cnt, const float *x, float *y_tile, float *y_ref, long *tile_cols);
// TEST-ONLY (R4.48.33): an NVFP4 segmented product with the stack's address off a 4-byte boundary by off (1..3)
bool       gpu_ink2_test_seg_misaligned(gpu_ink2 *h, const void *w, int n_in, int n_out, int E, const float *esc,
                                        const int *cnt, const float *x, int off, float *y_route, float *y_shipped);
// TEST-ONLY (R4.48.33): an NVFP4 segmented product through the route's decode body and the shipped k_mvseg_nvfp4
bool       gpu_ink2_test_seg_vs_shipped(gpu_ink2 *h, const void *w, int n_in, int n_out, int E, const float *esc,
                                        const int *cnt, const float *x, float *y_route, float *y_shipped);
// R4.48.9.3 TEST-ONLY: the resident step's indexed depth read (its tiled scores) over host arrays: the n_pool states
// normed on the device, then the nq queries over the n_kv rows the list ix names; out [nq][H]
bool       gpu_ink2_test_depth_attn_ix(gpu_ink2 *h, const float *q, int nq, const float *states, int n_pool,
                                       const int *ix, int n_kv, int H, float scale, float *out);
bool       gpu_ink2_test_depth_attn(gpu_ink2 *h, const float *q, int nq, const float *states, int n_kv, int H, int T,
                                    float scale, float *out, int ois, int ots);
bool       gpu_ink2_test_short_conv(gpu_ink2 *h, const float *cw, int C, int K, int T, const float *lin, float *out,
                                    int p0, float *hist, float div);
bool       gpu_ink2_test_add_softcap(gpu_ink2 *h, const float *a, const float *b, float *sum, float *v, int n, float cap);
// TEST-ONLY (P1a): on (1), every product runs as one batch-1 launch per column (the reference); off (0), a BF16
// or NVFP4 product of at least 16 columns runs batched (k_mv_bf16_b, k_ink2_mv_nvfp4_b; the expert body's NVFP4 tiles,
// k_mvsegb_nvfp4; BF16 experts stay per column), the same bits
void       gpu_ink2_test_mv_ref(gpu_ink2 *h, int on);
// TEST-ONLY (R4.48.64.22.5): the dense Q6_K row-blocked twin (RUNNER_INKLING2_CUDA_DENSE_RB, on by default since R4.48.64.22.6) on (1)
// or off (0) for this handle, -1 leaving it; returns the row-blocked dispatches so far, or -1 where the kernel did not load
long       gpu_ink2_test_dense_rb(gpu_ink2 *h, int on);
// TEST-ONLY: the products run batched so far (each batched dense product and each tiled expert product counts once),
// and caps[0..4] = byte capacities: the padded inputs (the products' x, the attention output, the expert body's
// gathered x and its activations) and the attention's stored logits; -1 without a handle
long       gpu_ink2_test_stats(gpu_ink2 *h, size_t caps[5]);
// TEST-ONLY (D1d.2b): RUNNER_INKLING2_CUDA_TEST_DEVFORM=1 at bind makes the attention block's, the device-routed expert
// body's and the message steps' host forms upload into private device scratch and call their device-pointer cores
// with it; =2 / 3 / 4 also show the block's / the body's / the message steps' core a short buffer, which it must
// refuse. Returns the level (0 off, -1 no handle); calls[0..2] the seam's calls so far (block, body, message steps).
int        gpu_ink2_test_devform(gpu_ink2 *h, long calls[3]);
// TEST-ONLY (D1d.3a): put gpu_ink2_route_experts' body on its BOUNDED launches (on: every launch sized by its bound,
// the live counts read on the device, no count back to the host) or the sized ones (off, the default); and the sized
// body's count readbacks so far (-1 no handle)
void       gpu_ink2_test_bounded(gpu_ink2 *h, int on);
long       gpu_ink2_test_body_readbacks(gpu_ink2 *h);
// TEST-ONLY (D1d.3a): poison the expert body's scratch (its float buffers NaN, its int tables 1) between two calls, so
// the second cannot reuse the first's values
bool       gpu_ink2_test_poison_body(gpu_ink2 *h);
void       gpu_ink2_release_experts(gpu_ink2 *h);   // those buffers freed (a fit retried without the expert body)
// G2b step 2a: an instance's K/V on the device, one ring per application (row j % rows[a] holds position j's C
// values), owned by the instance (the weights' handle may be shared); and the attention core over it: the chunk's
// K and V (T consecutive positions from pos[0], [T][C]) written into application app's ring, then for every query
// and head, over the keys its mask admits (0 <= d = pos - key, d < window unless global), softmax with the sink
// (sk [T][nh]) of (q . k) * scale + rl[t][h][d] (d < ext), att [T][nh hd] = sum p v. q [T][nh hd], rl [T][nh][ext].
// Head h reads K/V head h / (nh / nkv). False: a device failure or arguments it does not take.
typedef struct gpu_ink2_kv gpu_ink2_kv;
// R4.48.8.5: kind 0 float32 rings, 1 q8 (the house's q8_0 row: C/32 blocks of 34 bytes, written with q8_quant_row's
// arithmetic, read as (float)q * d; NULL without the module's q8 kernels, gpu_ink2_kvq8_ok); pack[a] nonzero puts
// application a's ring in the slot's one shared allocation per side, at GPU_INK2_RING_ALIGN-byte offsets (the sliding
// applications: one allocation rounded up once, not each). pack may be NULL.
#define GPU_INK2_RING_ALIGN 256
gpu_ink2_kv *gpu_ink2_kv_new(gpu_ink2 *h, int n_app, const int *rows, const int *C, int hist_rows, int kind,
                             const unsigned char *pack);
gpu_ink2_kv *gpu_ink2_kv_new_tiered(gpu_ink2 *h, int n_app, const int *rows, const int *C, int hist_rows, int kind,
                                    const unsigned char *pack, const int *dev_rows);
bool       gpu_ink2_kvq8_ok(const gpu_ink2 *h);
// R4.48.8.5: the bytes the handle's grown buffers hold (a placement's reservations), for --info fit's dry run
// R4.48.45: the reserved buffers one by one, each as asked; the count (at most max)
int        gpu_ink2_reserved_caps(gpu_ink2 *h, size_t *caps, int max);
// R4.48.54: TEST-ONLY, how many buffers the Inkling handles have allocated or grown so far (every handle, the process's
// count): a route whose buffers are all reserved at load allocates none in a forward
unsigned long gpu_ink2_test_grow_count(void);
// R4.48.53.1 TEST-ONLY: from now on refuse the route's device allocations (1), or every buffer check as one (2); 0 off
void gpu_ink2_test_refuse_alloc(int mode);
// TEST-ONLY (R4.48.8.5): k_ink2_kv_store_q8 over [T][C] floats into a zeroed q8 ring of R rows from row s0; the ring back
bool       gpu_ink2_test_kv_store_q8(gpu_ink2 *h, const float *x, int T, int C, int R, int s0, unsigned char *ring_out);
size_t     gpu_ink2_kv_bytes(const gpu_ink2_kv *kv);
void       gpu_ink2_kv_free(gpu_ink2_kv *kv);
// Verify journal: physical rows at pos..pos+n-1 (wrapping), plus every device
// convolution history. n == 0 reads/writes the complete state for the C gate.
// The device post histories are the last span, for per-op T1 reconciliation.
// All storage belongs to the caller on the host; no device allocation.
// A turn mark needs just the device histories. It reuses the live KV rows.
enum { GPU_INK2_HISTORY_ONLY = -1 };
size_t     gpu_ink2_kv_journal_bytes(const gpu_ink2_kv *kv, int n);
bool       gpu_ink2_kv_journal(gpu_ink2_kv *kv, int pos, int n, void *buf, bool restore);
#ifdef RUNNER_GPU_METAL
bool       gpu_ink2_kv_verify_enable(gpu_ink2_kv *kv, int H);
bool       gpu_ink2_kv_verify_commit(gpu_ink2_kv *kv, int pos, int n, int accepted, const void *journal_buf);
#else
static inline bool gpu_ink2_kv_verify_enable(gpu_ink2_kv *kv, int H) { (void)kv; (void)H; return false; }
static inline bool gpu_ink2_kv_verify_commit(gpu_ink2_kv *kv, int pos, int n, int accepted, const void *journal_buf) {
    (void)kv; (void)pos; (void)n; (void)accepted; (void)journal_buf;
    return false;
}
#endif

// R4.48.9 D1d.3b: the post convolutions' device copies of one instance, [n_app][2][hist_rows][H] floats in the host's
// order (ink2_cache_post_hist: k 0 post_attention, 1 post_mlp), zeroed at init; sync moves all of them at once, up
// (host -> device, up 1) or down. A resident decode step updates the device copy; the model keeps the newer side.
bool       gpu_ink2_kv_post_init(gpu_ink2_kv *kv, int H, int hist_rows);
bool       gpu_ink2_kv_post_sync(gpu_ink2_kv *kv, float *host, int up);
size_t     gpu_ink2_kv_post_bytes(const gpu_ink2_kv *kv);
bool       gpu_ink2_attn_ok(const gpu_ink2 *h);
// (nk_max: the most keys a query admits, -c: the stored logits' buffer, at most 16 MiB, is reserved with the rest)
bool       gpu_ink2_reserve_attn(gpu_ink2 *h, int T, int Q, int nh, int ext, int nk_max);
// R4.48.64.21: NULL when a prompt chunk's attention (head_dim 128, 3 heads a K/V head) takes the two-pass core on this
// handle, else why not (the card refused its kernels' shared memory, or the TEST-ONLY switch)
const char *gpu_ink2_prompt_core_why(gpu_ink2 *h);
// TEST-ONLY: on (1), the core runs the former single kernel k_ink2_attn_ref, the reference the production pair must
// equal byte for byte; off (0) the production pair
void       gpu_ink2_test_attn_ref(gpu_ink2 *h, int on);
// R4.48.64.22.7 TEST-ONLY: on (1), a q8 ring's one-query core is the wide k_ink2_attn_dcore_w_q8 where it applies (as
// RUNNER_INKLING2_CUDA_DECODE_WIDE sets it, on by default since R4.48.64.22.6); off (0) k_ink2_attn_dcore_q8, the reference it must equal byte for byte
void       gpu_ink2_test_attn_wide_dcore(gpu_ink2 *h, int on);
// R4.48.64.22.10.1 TEST-ONLY: on (1), a decode step's uploads that share a reserved buffer go up as one copy each (as
// RUNNER_INKLING2_CUDA_UPLOAD_MERGE sets it, on by default since R4.48.64.22.6); off (0) the separate copies, the reference whose rows it must equal
void       gpu_ink2_test_upload_merge(gpu_ink2 *h, int on);
// step 2b: gpu_ink2_attn_block's ten buffers allocated now for a chunk of T (H the hidden width, C a layer's K/V row
// width, R its dynamic taps nkv x K, nhdr its relative states nh x dr, Q its query width: each the largest layer's),
// so the fit made after it counts them. False: no device memory. TEST-ONLY gpu_ink2_block_bytes: their bytes now.
bool       gpu_ink2_reserve_block(gpu_ink2 *h, int T, int H, int C, int R, int nhdr, int Q);
// R4.48.54: the loop's message step's buffers allocated now for a chunk of T (3 roles x T rows, hidden H, gate rank r),
// so the fit made after it counts them and a forward of at most T columns allocates none. False: no device memory.
bool       gpu_ink2_reserve_msg(gpu_ink2 *h, int T, int H, int r);
size_t     gpu_ink2_block_bytes(gpu_ink2 *h);
bool       gpu_ink2_attn(gpu_ink2 *h, gpu_ink2_kv *kv, int app, int T, const int *pos, const float *q, const float *k,
                         const float *v, const float *rl, const float *sk, float *att, int nh, int nkv, int hd,
                         int window, int global, int ext, float scale);
// G2b step 2b: one application's whole attention block on the device, as src/inkling2.c's ink2_attention_lora runs
// it: Q = q_proj(xq) with its scaled clip (tau on a full layer); K, V = linear, convolution over the history ring
// (read only when pos[0] > 0; the chunk's last hist_rows linear rows stored after), norm; the bank; the sinks; the
// core over the ring (2a); out [T][H] = o_proj(att * sigmoid(gate_proj(xq))). xq, xk, xv [T][H] (a sliding layer
// passes the same input three times: uploaded once). The views by role (gpu_ink2_put indices, types, row bytes:
// q, k, v, the full layers' dynamic taps kd and vd (-1 on a sliding one), the bank's linear r, the sinks s, the gate
// g, the output o) and the small F32 tensors (q scale qs, k and v taps kc and vc, the bank's scale rs and proj rp).
enum { GI2_Q, GI2_K, GI2_V, GI2_KD, GI2_VD, GI2_R, GI2_S, GI2_G, GI2_O, GI2_NV };
enum { GI2_QS, GI2_KC, GI2_VC, GI2_RS, GI2_RP, GI2_NF };
typedef struct {
    int H, nh, nkv, hd, K, dr, ext, window, global;
    float scale, qk_clip, rel_clip, eps, log_alpha, log_floor;
    int vi[GI2_NV], vtype[GI2_NV];
    size_t vrb[GI2_NV];
    int fi[GI2_NF];
} gpu_ink2_block;
bool       gpu_ink2_block_ok(const gpu_ink2 *h);
bool       gpu_ink2_attn_block(gpu_ink2 *h, gpu_ink2_kv *kv, int app, const gpu_ink2_block *b, int T, const int *pos,
                               const float *xq, const float *xk, const float *xv, float *out);
// TEST-ONLY (R4.48.64.14): runs k_ink2_scaled_clip directly on host arrays y [T][rs] (in-place) and scale [n][d]
bool       gpu_ink2_test_scaled_clip(gpu_ink2 *h, float *y, const float *scale, int T, int n, int d, int rs,
                                     float thr, int full, float alpha, float floor_, const int *pos);
// R4.48.9 D1d.3b: the resident decode step's plan, by device tensor index (gpu_ink2_put's; the small F32 tensors the
// step reads follow the copy's views), built once by inkling2_model.c from the engine's ink2_step_plan.
typedef struct {
    int block, global, loop, pass, boundary, n_read;   // the application, as the engine's forward walks it
    int i_read_q, i_norm[3], i_mlp_q, i_post_norm, i_conv[2];   // small F32 tensors (-1: none; sliding: i_norm[0] only)
    gpu_ink2_msg_role gate[4];                          // a loop layer's q, k, v, mlp message gates
    gpu_ink2_block blk;                                 // the attention block
    int ir, i_br, i13, i2, t13, t2;                     // the router's F32 view, its bias, the stacks (index, type)
    size_t rb13, rb2;
    int f13, f2;                                        // the stacks carry their NVFP4 factors on the device (1) or not
} gpu_ink2_step_app;
typedef struct {
    int n_app, H, V, E, K, F, conv_k, loop_start, loop_end, rank;   // loop_start / end: blocks; rank: the gates'
    float eps, route_scale, gate_cap, up_cap, final_cap;
    float read_scale;                                   // the depth reads' scale: the engine's ink2_inv_sqrt(H)
    int i_embed_norm, i_final_q, i_norm, i_msg_q;       // small F32 tensors (i_msg_q -1 without a loop)
    int i_head, t_head;                                 // lm_head's view and type
    size_t rb_head;
    const gpu_ink2_step_app *app;                       // [n_app]
} gpu_ink2_step_plan;
// the handle's step program from a plan (once a handle: a second call with the same shape is a yes): the walk's
// state lists and the step's scratch, every core's scratch reserved at one position. False: a kernel the module
// lacks, a device failure, or a walk past its lists.
bool       gpu_ink2_step_set(gpu_ink2 *h, const gpu_ink2_step_plan *plan);
bool       gpu_ink2_step_ready(const gpu_ink2 *h);
// the program's 16 device allocations at this shape, in gpu_ink2_step_set's order (the fit rounds each); returns 16
int        gpu_ink2_step_sizes(int n_app, int H, int V, size_t out[16]);
// TEST-ONLY: the program's allocations as made (count, sizes), and one device tensor's bytes (rows + factors)
int        gpu_ink2_test_step_allocs(gpu_ink2 *h, size_t out[16]);
size_t     gpu_ink2_test_tensor_bytes(gpu_ink2 *h, int i);
// ONE decode step at position p0 on the device, the handle's lock held throughout (F1): emb_row [H] (the token's
// embedding row, dequantized on the host as the engine does) up, the position up, the logits row [V] down; nothing
// moves to or from the host inside the applications' loop. kv: the instance's rings and histories (its post
// convolutions' copies initialized, gpu_ink2_kv_post_init).
bool       gpu_ink2_step(gpu_ink2 *h, gpu_ink2_kv *kv, int p0, const float *emb_row, float *logits);
// TEST-ONLY: out[0] the steps run, out[1] their host transfers, out[2] those inside the applications' loop (the bar: 0)
void       gpu_ink2_test_step_stats(gpu_ink2 *h, long out[3]);
// R4.48.47 stage A: the resident prompt, the step's program at T positions: its NEW device allocations at program width
// Tp (the raw rows, the normed block states, and any region the handle's scratch cannot hold; its other rows alias
// buffers the fit charges), each as asked of the driver; h NULL: as if no scratch could hold one. app[] needs block,
// loop, pass and boundary only. Returns their count (at most 4); 0 when the walk does not build.
bool       gpu_ink2_prompt_ok(const gpu_ink2 *h);   // the kernels and the driver's 2-D copy the program takes
int        gpu_ink2_prompt_sizes(const gpu_ink2 *h, const gpu_ink2_step_app *app, int n_app, int loop_start, int H, int V,
                                 int Tp, size_t out[4]);
// the handle's resident prompt program at width Tp (once a handle; a second call with the same shape and width is a
// yes): the walk's lists, the regions ink2_prompt_layout_of names. False: a kernel or a driver entry the module
// lacks, a buffer the fit charges too short for Tp, or a device failure (the prompt then keeps today's route).
bool       gpu_ink2_prompt_set(gpu_ink2 *h, const gpu_ink2_step_plan *plan, int Tp);
// T positions (2 <= T <= Tp) from p0 on the device, the handle's lock held throughout: emb_rows [T][H] (the tokens'
// embedding rows, dequantized on the host as the engine does) up, the positions up; logits NULL (no head), or the
// last row's [V] (last_only), or every row's [T][V], down. kv: the instance's rings and its post convolutions' copies
// (gpu_ink2_kv_post_init), current on entry and newer than the host's after.
bool       gpu_ink2_prompt(gpu_ink2 *h, gpu_ink2_kv *kv, int p0, int T, const float *emb_rows, float *logits,
                           int last_only);
// TEST-ONLY: the program's allocations as made (count, sizes); out[0] the calls, out[1] the reads' 2-D copies, out[2]
// the host transfers inside the applications' loop (the bar: 0)
int        gpu_ink2_test_prompt_allocs(gpu_ink2 *h, size_t out[4]);
void       gpu_ink2_test_prompt_stats(gpu_ink2 *h, long out[3]);
// R4.48.47 attention (TEST-ONLY): the attention logits launched by query tiles so far in this process (h unused)
long       gpu_ink2_test_attn_tiles(gpu_ink2 *h);
// R4.48.64.20 (TEST-ONLY): the one-query cores by K/V head launched so far in this process (h unused)
#ifdef RUNNER_GPU_CUDA
// TEST-ONLY: compare a five-product launch with five applications of the solo kernel.
bool gpu_ink2_test_dense_group(gpu_ink2 *h, const int *views, const int *types, const int *n_in,
                               const int *n_out, const float *const *inputs, long *diffs);
#endif
long       gpu_ink2_test_attn_dcores(gpu_ink2 *h);
// R4.48.64.22.7 (TEST-ONLY): of those, the wide q8 cores (k_ink2_attn_dcore_w_q8) launched so far (h unused)
long       gpu_ink2_test_attn_dcws(gpu_ink2 *h);
// TEST-ONLY (R4.48.64.22.6): the row-blocked dense Q6_K launches (RUNNER_INKLING2_CUDA_DENSE_RB) and the grouped
// decode projections (RUNNER_INKLING2_CUDA_DENSE_GROUP) in this process so far, every handle (h may be NULL)
long       gpu_ink2_test_dense_rbs(gpu_ink2 *h);
long       gpu_ink2_test_dense_groups(gpu_ink2 *h);
// R4.48.64.22.10.1 (TEST-ONLY): the merged uploads made so far in this process (h unused): out[0] attention inputs,
// out[1] message rows, out[2] the expert body's tables with its row; -1 each without CUDA
void       gpu_ink2_test_upload_merges(gpu_ink2 *h, long out[3]);
// R4.48.64.21 (TEST-ONLY): the two-pass prompt cores (T > 1) launched so far in this process (h unused)
long       gpu_ink2_test_attn_pcores(gpu_ink2 *h);
void       gpu_ink2_free(gpu_ink2 *h);

// NemoChonk ("nemochonk") sm_120 CUDA device interface (implemented in cuda.c,
// stubbed on non-CUDA builds).
#define GPU_NC_HAS_MIXED_QUANTS 1
typedef struct gpu_nc gpu_nc;
enum {
    GPU_NC_K_EMBED = 0,
    GPU_NC_K_HC_READ,
    GPU_NC_K_RMSNORM,
    GPU_NC_K_HC_WRITE,
    GPU_NC_K_ADD,
    GPU_NC_K_CRELU2,
    GPU_NC_K_MV_Q8,
    GPU_NC_K_MV_BF16,
    GPU_NC_K_GDP_CONV,
    GPU_NC_K_GDP_PREP,
    GPU_NC_K_GDP_RECUR,
    GPU_NC_K_MQA_STORE,
    GPU_NC_K_MQA_DENSE,
    GPU_NC_K_MOE_ROUTE,
    GPU_NC_K_QUANT_Q8,
    GPU_NC_K_MXFP4_W1,
    GPU_NC_K_MXFP4_W2,
    GPU_NC_K_MOE_COMB,
    GPU_NC_K_LAYERNORM,
    GPU_NC_K_MQA_STORE_FP8,
    GPU_NC_K_DSA_PREP_Q,
    GPU_NC_K_DSA_SCORE,
    GPU_NC_K_DSA_TOPK,
    GPU_NC_K_MQA_SPARSE,
    GPU_NC_K_MTP_PREP,
    GPU_NC_K_MTP_STORE_BF16,
    GPU_NC_K_MTP_ATTN_BF16,
    GPU_NC_K_MV_Q4K,
    GPU_NC_K_MV_Q5K,
    GPU_NC_K_MV_Q6K,
    GPU_NC_K_IQ3XXS_W1,
    GPU_NC_K_IQ3XXS_W2,
    GPU_NC_K_IQ3S_W1,
    GPU_NC_K_IQ3S_W2,
    GPU_NC_K_COUNT,
    // CUDA-only / fast-path kernels (kept past GPU_NC_K_COUNT)
    GPU_NC_K_QUANT_Q8_FAST = GPU_NC_K_COUNT,
    GPU_NC_K_GEMV_Q8_DP4A,
    GPU_NC_K_GEMM_I8_Q8,
    GPU_NC_K_GEMV_BF16_FAST,
    GPU_NC_K_GEMM_BF16_FAST,
    GPU_NC_K_HC_READ_FAST,
    GPU_NC_K_RMSNORM_FAST,
    GPU_NC_K_LAYERNORM_FAST,
    GPU_NC_K_CRELU2_FAST,
    GPU_NC_K_GDP_CONV_FAST,
    GPU_NC_K_GDP_PREP_FAST,
    GPU_NC_K_GDP_RECUR_FAST,
    GPU_NC_K_MOE_ROUTE_FAST,
    GPU_NC_K_MQA_SPARSE_FAST,
    GPU_NC_K_MXFP4_W1_FAST,
    GPU_NC_K_MXFP4_W2_FAST,
    GPU_NC_K_MXFP4_TC_W1,
    GPU_NC_K_MXFP4_TC_W2,
    GPU_NC_K_SCATTER_WARM,
    GPU_NC_K_MOE_TILE_DEV,
    GPU_NC_K_GEMV_Q4K_FAST,
    GPU_NC_K_GEMM_Q4K_FAST,
    GPU_NC_K_GEMV_Q5K_FAST,
    GPU_NC_K_GEMM_Q5K_FAST,
    GPU_NC_K_GEMV_Q6K_FAST,
    GPU_NC_K_GEMM_Q6K_FAST,
    GPU_NC_K_IQ3XXS_W1_FAST,
    GPU_NC_K_IQ3XXS_W2_FAST,
    GPU_NC_K_IQ3XXS_TC_W1,
    GPU_NC_K_IQ3XXS_TC_W2,
    GPU_NC_K_IQ3S_W1_FAST,
    GPU_NC_K_IQ3S_W2_FAST,
    GPU_NC_K_IQ3S_TC_W1,
    GPU_NC_K_IQ3S_TC_W2,
    GPU_NC_K_LORA_T,
    GPU_NC_K_LORA_Y,
    GPU_NC_K_MQA_STORE_FP8_PAGED,
    GPU_NC_K_MQA_SPARSE_PAGED,
    GPU_NC_K_MQA_SPARSE_FAST_PAGED,
    GPU_NC_K_MTP_STORE_BF16_PAGED,
    GPU_NC_K_MTP_ATTN_BF16_PAGED,
    GPU_NC_K_MXFP4_W1Q8_FAST,
    GPU_NC_K_IQ3XXS_W1Q8_FAST,
    GPU_NC_K_IQ3S_W1Q8_FAST,
    GPU_NC_K_ARGMAX_F32,
    GPU_NC_K_MXFP4_TEAM_TC_W1Q8_EXACT,
    GPU_NC_K_MXFP4_TEAM_TC_W2_EXACT,
    GPU_NC_K_IQ3XXS_TEAM_TC_W1Q8_EXACT,
    GPU_NC_K_IQ3XXS_TEAM_TC_W2_EXACT,
    GPU_NC_K_IQ3S_TEAM_TC_W1Q8_EXACT,
    GPU_NC_K_IQ3S_TEAM_TC_W2_EXACT,
    GPU_NC_K_MQA_CELL_FORGET,
    GPU_NC_K_MQA_CELL_MARK,
    GPU_NC_K_MQA_CELL_ROOM,
    GPU_NC_K_MQA_CELL_FILL,
    GPU_NC_K_MQA_CELL_SWAP,
    GPU_NC_K_MQA_CELL_NEXT,
    GPU_NC_K_MQA_SPARSE_PAGED_HOT,
    GPU_NC_K_MQA_SPARSE_FAST_PAGED_HOT,
    GPU_NC_K_RANS_DECODE_PLANE,
    GPU_NC_K_MV_SX_TILED,
    GPU_NC_K_CUDA_COUNT
};

gpu_nc *gpu_nc_open(void);
void    gpu_nc_close(gpu_nc *g);
bool    gpu_nc_cc(const gpu_nc *g, int *maj_out, int *min_out);
bool    gpu_nc_rans_decode_capsule(gpu_nc *g, const uint8_t *pkt_host_hdr, uint64_t d_pkt,
                                   size_t pkt_cap, size_t expect_raw_bytes,
                                   uint64_t d_dst_raw, int stream_id);
bool    gpu_nc_matvec_sX_tiled(gpu_nc *g, uint64_t d_W, int wtype, uint64_t d_X, int x_stride,
                               uint64_t d_Y, int y_stride, int n_in, int n_out, int T,
                               float beta_dst, int stream_id);
bool    gpu_nc_activate(gpu_nc *g);
bool    gpu_nc_fast_ok(const gpu_nc *g);
bool    gpu_nc_fast_route_ok(void);
// Startup and teardown only. The model's arena reference count owns both buffers.
bool    gpu_nc_attach_weights(gpu_nc *dst, gpu_nc *src, uint64_t dense, uint64_t hot);
void    gpu_nc_detach_weights(gpu_nc *g, uint64_t dense, uint64_t hot);
#ifdef RUNNER_GPU_METAL
// the bytes of NemoChonk device memory live in this process, the Metal runtime's own buffers included (Metal tracks
// them; -1 where not tracked), and the sizes of those runtime buffers, which fit charges with the arenas
long long gpu_nc_live_bytes(void);
size_t    gpu_nc_max_buffer_bytes(void);
#define GPU_NC_METAL_ZERO_BYTES 65536u   // the zeroed stand-in bound for a NULL nullable argument
#define GPU_NC_METAL_ERR_BYTES  16u      // the error word kernels report out-of-range data in
#else
static inline long long gpu_nc_live_bytes(void) { return -1; }
#endif
// an adapter's delta on the device, y[T][n_out] += s * B (A x) through scratch t[T][r] (model.c lora_apply's chains),
// queued with the engine's kernels; every operand a live buffer's span. Metal and sm_120 CUDA; elsewhere false.
bool gpu_nc_lora_apply(gpu_nc *g, uint64_t dx, uint64_t dy, uint64_t dA, uint64_t dB, uint64_t dt, int r, int n_in,
                       int n_out, int T, float s);
bool    gpu_nc_alloc(gpu_nc *g, uint64_t *dptr, size_t nbytes);
void    gpu_nc_free_ptr(gpu_nc *g, uint64_t dptr);
void   *gpu_nc_host_alloc(gpu_nc *g, size_t nbytes, bool *pinned_out);
void    gpu_nc_host_free(gpu_nc *g, void *ptr, bool pinned);
#ifndef RUNNER_GPU_METAL
bool    gpu_nc_host_devptr(gpu_nc *g, void *hptr, uint64_t *dptr_out);
#endif
bool    gpu_nc_htod(gpu_nc *g, uint64_t dst, const void *src, size_t nbytes);
bool    gpu_nc_htod_async(gpu_nc *g, uint64_t dst, const void *src, size_t nbytes, int stream_id);
bool    gpu_nc_dtoh(gpu_nc *g, void *dst, uint64_t src, size_t nbytes);
bool    gpu_nc_dtoh_async(gpu_nc *g, void *dst, uint64_t src, size_t nbytes, int stream_id);
bool    gpu_nc_dtod_async(gpu_nc *g, uint64_t dst, uint64_t src, size_t nbytes, int stream_id);
bool    gpu_nc_memset_zero(gpu_nc *g, uint64_t dst, size_t nbytes);
bool    gpu_nc_launch(gpu_nc *g, int kid, unsigned gx, unsigned gy, unsigned gz,
                      unsigned bx, unsigned by, unsigned bz, unsigned smem,
                      int stream_id, void **args);
bool    gpu_nc_sync_stream(gpu_nc *g, int stream_id);
bool    gpu_nc_sync(gpu_nc *g);
void    gpu_nc_submit(gpu_nc *g);
bool    gpu_nc_has_async_streams(const gpu_nc *g);
bool    gpu_nc_record_event(gpu_nc *g, int event_id, int stream_id);
bool    gpu_nc_stream_wait_event(gpu_nc *g, int stream_id, int event_id);
bool    gpu_nc_sync_event(gpu_nc *g, int event_id);

// Non-mutating GPU head readout (exact Argmax / Bitonic Top-64) and lazy full-row fallback.
bool    gpu_head_readout_ok(const model_t *m);
float  *gpu_head_fetch_full_row(model_t *m, int row);
bool    gpu_mtp_run_argmax(model_t *m, bool use_hid, int q0, const int32_t *tok,
                           int n, int pos, int vocab_cap, int *out_tok);
bool    gpu_ink2_step_readout(gpu_ink2 *h, gpu_ink2_kv *kv, int p0,
                              const float *emb_row, float *logits, model_t *m);
bool    gpu_ink2_fetch_last_logits(gpu_ink2 *h, gpu_ink2_kv *kv, float *logits, int n_vocab);

// Kimi-K3.1-Pro ("kimi") sm_120 CUDA device interface (implemented in cuda.c,
// stubbed on non-CUDA builds).
typedef struct gpu_kimi gpu_kimi;
enum {
    GPU_KIMI_K_RMSNORM = 0,
    GPU_KIMI_K_LAYERNORM,
    GPU_KIMI_K_ATTN_RES_MIX,
    GPU_KIMI_K_SITU_MUL,
    GPU_KIMI_K_SILU_MUL,
    GPU_KIMI_K_VEC_ADD_SCALE,
    GPU_KIMI_K_KDA_CONV_SILU,
    GPU_KIMI_K_KDA_RECUR_STEP,
    GPU_KIMI_K_KDA_RMSNORM_GATED,
    GPU_KIMI_K_DSA_CACHE_STORE,
    GPU_KIMI_K_DSA_IDX_SCORE,
    GPU_KIMI_K_DSA_MLA_ABSORBED_CTX,
    GPU_KIMI_K_DSA_ABSORB_Q_WKB,
    GPU_KIMI_K_DSA_PROJ_WVB_GATED,
    GPU_KIMI_K_MLA_APPLY_GATE,
    GPU_KIMI_K_MATVEC_UNIVERSAL,
    GPU_KIMI_K_RANS_DECODE_PLANE,
    GPU_KIMI_K_DSPARK_QKNORM_ROPE,
    GPU_KIMI_K_DSPARK_SWA_GQA,
    GPU_KIMI_K_DSPARK_STORE_KV,
    GPU_KIMI_K_SM120_GEMM_MXF8F6F4,
    GPU_KIMI_K_COUNT
};

#ifdef RUNNER_GPU_METAL
static inline gpu_kimi *gpu_kimi_open(void) { return NULL; }
static inline void      gpu_kimi_close(gpu_kimi *g) { (void)g; }
static inline bool      gpu_kimi_activate(gpu_kimi *g) { (void)g; return false; }
static inline bool      gpu_kimi_alloc(gpu_kimi *g, uint64_t *dptr, size_t nbytes) {
    (void)g; (void)nbytes; if (dptr) *dptr = 0; return false;
}
static inline void      gpu_kimi_free_ptr(gpu_kimi *g, uint64_t dptr) { (void)g; (void)dptr; }
static inline void     *gpu_kimi_host_alloc(gpu_kimi *g, size_t nbytes, bool *pinned_out) {
    (void)g; if (pinned_out) *pinned_out = false; return nbytes ? malloc(nbytes) : NULL;
}
static inline void      gpu_kimi_host_free(gpu_kimi *g, void *ptr, bool pinned) {
    (void)g; (void)pinned; free(ptr);
}
static inline bool      gpu_kimi_host_register(gpu_kimi *g, void *ptr, size_t nbytes) {
    (void)g; (void)ptr; (void)nbytes; return false;
}
static inline void      gpu_kimi_host_unregister(gpu_kimi *g, void *ptr) {
    (void)g; (void)ptr;
}
static inline bool      gpu_kimi_htod(gpu_kimi *g, uint64_t dst, const void *src, size_t nbytes) {
    (void)g; (void)dst; (void)src; (void)nbytes; return false;
}
static inline bool      gpu_kimi_htod_async(gpu_kimi *g, uint64_t dst, const void *src, size_t nbytes, int stream_id) {
    (void)g; (void)dst; (void)src; (void)nbytes; (void)stream_id; return false;
}
static inline bool      gpu_kimi_dtoh(gpu_kimi *g, void *dst, uint64_t src, size_t nbytes) {
    (void)g; (void)dst; (void)src; (void)nbytes; return false;
}
static inline bool      gpu_kimi_dtoh_async(gpu_kimi *g, void *dst, uint64_t src, size_t nbytes, int stream_id) {
    (void)g; (void)dst; (void)src; (void)nbytes; (void)stream_id; return false;
}
static inline bool      gpu_kimi_memset_zero(gpu_kimi *g, uint64_t dst, size_t nbytes) {
    (void)g; (void)dst; (void)nbytes; return false;
}
static inline bool      gpu_kimi_memset_zero_async(gpu_kimi *g, uint64_t dst, size_t nbytes, int stream_id) {
    (void)g; (void)dst; (void)nbytes; (void)stream_id; return false;
}
static inline bool      gpu_kimi_record_event(gpu_kimi *g, int ev_id, int stream_id) {
    (void)g; (void)ev_id; (void)stream_id; return false;
}
static inline bool      gpu_kimi_wait_event(gpu_kimi *g, int stream_id, int ev_id) {
    (void)g; (void)stream_id; (void)ev_id; return false;
}
static inline bool      gpu_kimi_sync_event(gpu_kimi *g, int ev_id) {
    (void)g; (void)ev_id; return false;
}
static inline bool      gpu_kimi_launch(gpu_kimi *g, int kid, unsigned gx, unsigned gy, unsigned gz,
                                        unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                        int stream_id, void **args) {
    (void)g; (void)kid; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz;
    (void)smem; (void)stream_id; (void)args; return false;
}
static inline bool      gpu_kimi_sync_stream(gpu_kimi *g, int stream_id) {
    (void)g; (void)stream_id; return false;
}
static inline bool      gpu_kimi_sync(gpu_kimi *g) { (void)g; return false; }
static inline bool      gpu_kimi_has_kernel(const gpu_kimi *g, int kid) {
    (void)g; (void)kid; return false;
}
#else
gpu_kimi *gpu_kimi_open(void);
void      gpu_kimi_close(gpu_kimi *g);
bool      gpu_kimi_activate(gpu_kimi *g);
bool      gpu_kimi_has_kernel(const gpu_kimi *g, int kid);
bool      gpu_kimi_alloc(gpu_kimi *g, uint64_t *dptr, size_t nbytes);
void      gpu_kimi_free_ptr(gpu_kimi *g, uint64_t dptr);
void     *gpu_kimi_host_alloc(gpu_kimi *g, size_t nbytes, bool *pinned_out);
void      gpu_kimi_host_free(gpu_kimi *g, void *ptr, bool pinned);
bool      gpu_kimi_host_register(gpu_kimi *g, void *ptr, size_t nbytes);
void      gpu_kimi_host_unregister(gpu_kimi *g, void *ptr);
bool      gpu_kimi_htod(gpu_kimi *g, uint64_t dst, const void *src, size_t nbytes);
bool      gpu_kimi_htod_async(gpu_kimi *g, uint64_t dst, const void *src, size_t nbytes, int stream_id);
bool      gpu_kimi_dtoh(gpu_kimi *g, void *dst, uint64_t src, size_t nbytes);
bool      gpu_kimi_dtoh_async(gpu_kimi *g, void *dst, uint64_t src, size_t nbytes, int stream_id);
bool      gpu_kimi_memset_zero(gpu_kimi *g, uint64_t dst, size_t nbytes);
bool      gpu_kimi_memset_zero_async(gpu_kimi *g, uint64_t dst, size_t nbytes, int stream_id);
bool      gpu_kimi_record_event(gpu_kimi *g, int ev_id, int stream_id);
bool      gpu_kimi_wait_event(gpu_kimi *g, int stream_id, int ev_id);
bool      gpu_kimi_sync_event(gpu_kimi *g, int ev_id);
bool      gpu_kimi_launch(gpu_kimi *g, int kid, unsigned gx, unsigned gy, unsigned gz,
                          unsigned bx, unsigned by, unsigned bz, unsigned smem,
                          int stream_id, void **args);
bool      gpu_kimi_sync_stream(gpu_kimi *g, int stream_id);
bool      gpu_kimi_sync(gpu_kimi *g);
#endif

// Wave C: Speculative tree verification, segmented host-MoE CUDA graphs,
// GPU warmShare assistance, and opt-in dynamic CUDA VMM physical-page pool.
bool          gpu_spec_tree_ok(const model_t *m);
int           gpu_verify_max_rows(const model_t *m);
bool          gpu_kv_compact_tree(model_t *m, int pos_base, const int *idx, int n_keep);

float         gpu_moe_warm_share_frac(void);
float         gpu_moe_warm_share_qstar(double pcie_gbs, double host_gbs);
bool          gpu_moe_warm_share_inject_fail(void);
void          gpu_moe_warm_share_test_reset_seq(void);
unsigned long gpu_seg_graph_launches(const model_t *m);

enum { GPU_VMM_OWNER_FREE = 0, GPU_VMM_OWNER_KV = 1, GPU_VMM_OWNER_MOE_EXTRA = 2 };
typedef struct gpu_vmm_pool gpu_vmm_pool;
bool          gpu_cuda_vmm_requested(void);
bool          gpu_cuda_vmm_granularity(size_t *gran_out);
void          gpu_cuda_vmm_test_reset_seq(void);
bool          gpu_cuda_vmm_instance_info(const model_t *m, size_t *gran_out,
                                         size_t *phys_bytes_out, size_t *va_bytes_out,
                                         uint64_t *kc_va_out, uint64_t *moe_va_out);
bool          gpu_cuda_vmm_fit_estimate(const model_t *pm, int n_ctx, int gpu_layers,
                                        bool mtp_bound, bool ring, int ring_rows,
                                        const bool *is_swa, bool qsa_paged, bool kv_mapped,
                                        bool v_shared, bool host_experts, bool has_lora,
                                        const uint64_t *k_row_b, const uint64_t *v_row_b,
                                        size_t *gran_out, uint64_t *phys_one_out,
                                        uint64_t *va_one_out);
gpu_vmm_pool *gpu_nc_vmm_pool_create(gpu_nc *g, int n_pages, size_t *gran_out);
void          gpu_nc_vmm_pool_destroy(gpu_nc *g, gpu_vmm_pool *vp);
bool          gpu_nc_vmm_reserve_va(gpu_nc *g, gpu_vmm_pool *vp, size_t bytes, uint64_t *va_out);
void          gpu_nc_vmm_free_va(gpu_nc *g, gpu_vmm_pool *vp, uint64_t va, size_t bytes);
int           gpu_nc_vmm_free_pages(const gpu_vmm_pool *vp);
size_t        gpu_nc_vmm_phys_bytes(const gpu_vmm_pool *vp);
size_t        gpu_nc_vmm_va_bytes(const gpu_vmm_pool *vp);
bool          gpu_nc_vmm_map_range(gpu_nc *g, gpu_vmm_pool *vp, uint64_t va_base, int count,
                                   int owner_kind, int slot_tag, int base_idx, int *out_page_ids);
bool          gpu_nc_vmm_unmap_range(gpu_nc *g, gpu_vmm_pool *vp, uint64_t va_base, int count,
                                     int *page_ids, int expected_owner, int expected_slot);
bool          gpu_nc_vmm_check_invariants(const gpu_vmm_pool *vp, int *out_kv_pages, int *out_moe_pages);

#endif // RUNNER_GPU_H
