// R4.48.6: Inkling 2 Mini (inkling2_loop) on Runner's normal path. The model has its own engine (src/inkling2.c, a
// serial float32 order checked bit for bit against the publisher's reference) and its own weight source
// (src/inkling2_gguf.c); this is the seam between them and model_t, so the engine, the sampler, the server, --score
// and --info see an ordinary model: token ids in, float32 logits rows of n_vocab out.
//
// Each slot owns one sequence. K/V rows belong to layer applications,
// with sliding storage bounded by the window and batch. The slot keeps
// one prompt boundary and resumes there while the required rows remain.
#ifndef RUNNER_INKLING2_MODEL_H
#define RUNNER_INKLING2_MODEL_H
#include "model.h"
#include "inkling2.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// The weight side, after gguf_open: the shape from the metadata, every tensor checked, the dense tensors decoded.
// false with a sentence on stderr.
bool   model_inkling2_bind(model_t *m, const model_params *p);
// The per-instance side: context, batch, threads, the engine's cache, the decoded-expert cache, the logits rows.
bool   model_inkling2_runtime(model_t *m, const model_params *p);
// pos 0 starts a sequence. Other calls continue at the live cursor,
// including after a turn mark restore. With want_logits return the last
// row on success, otherwise NULL. keep_all exposes rows to model_inkling2_row.
float *model_inkling2_forward(model_t *m, const int32_t *tokens, int n, int pos, bool want_logits, bool keep_all);
float *model_inkling2_row(model_t *m, int b);   // row b of the last keep_all forward
bool   model_inkling2_recurrent_mark(model_t *m, int pos, bool restore);
bool   model_inkling2_prefix_serves(const model_t *m);
size_t model_inkling2_prefix_bytes(const model_t *m, int n);
bool   model_inkling2_prefix_save(model_t *m, uint8_t *dst, int n);
bool   model_inkling2_prefix_load(model_t *m, const uint8_t *src, int n);

// Internal feasibility gate, not an engine/CLI drafting capability. Arm only
// from a focused C caller. Every successful verify must be committed exactly
// once, with the number of accepted rows (including the pending token).
bool   model_inkling2_verify_enable(model_t *m);
bool   model_inkling2_verify_enabled(const model_t *m);
bool   model_inkling2_verify_begin(model_t *m, const int32_t *tokens, int n, int pos);
bool   model_inkling2_verify_commit(model_t *m, int accepted);
size_t model_inkling2_verify_journal_bytes(const model_t *m);
unsigned long model_inkling2_verify_fast_commits(const model_t *m);
bool   model_inkling2_dflash_bind(model_t *m, void **gpu_out, void **kv_out,
                                  int *n_app_out, int *vocab_full_out, float *eps_out);
bool   model_inkling2_dflash_embed(const model_t *m, int32_t id, float *dst);
// TEST-ONLY: the complete physical cache, cursors, histories and latest
// logits, including unused ring rows. Used by the identity and oracle gate.
size_t model_inkling2_test_state_bytes(model_t *m);
bool   model_inkling2_test_state(model_t *m, void *buf, size_t bytes, bool restore);

void   model_inkling2_free(model_t *m);
// What the engine holds, for --info fit and the load line (bytes): the decoded float32 tensors, the K/V and
// convolution cache at n_ctx, the most the expert cache can hold (the reference route: its budget, capped at every
// expert decoded), the file's mapping.
// dense_f32: float32 copies of the matrices (the projections, the head, the embedding), 0 on the fast route;
// small_f32: the small tensors decoded on either route (norms, taps, queries, scales, the router)
typedef struct { uint64_t dense_f32, small_f32, cache, expert_cache, mapped, logits; } inkling2_fit;
bool   model_inkling2_fit(model_t *m, inkling2_fit *f);
// R4.48.15: the route this instance runs: 'F' the fast route (the weights in their file formats, decoded at use,
// float32 activations, the house kernels' vectorized sums) or 'R' the reference route (the serial float32 order of
// step 1). RUNNER_INKLING2_ROUTE=reference selects the reference at load.
char   model_inkling2_route(const model_t *m);
// --info fit on an inkling2_loop header (no weights read): what a load at n_ctx and n_batch would hold, by the same
// parts, against the RAM available now. Prints the report; returns the exit code (0 fits, 1 does not).
// w: the JSON fit's object (fitjson.h), or NULL for the text report
struct fj;
int    model_inkling2_fit_print(gguf_file *g, const char *path, int n_ctx_want, const model_params *mp, int n_seq,
                               struct fj *w);
// R4.48.8.5: one slot's device bytes (its K/V rings in kind INK2_KV_*, the sliding ones packed, its convolution
// histories when hist_rows > 0 and, with the step, its post convolutions' copies), each allocation as the driver rounds
// it: what the CUDA load's fit counts per slot and --info fit prints
uint64_t model_inkling2_dev_slot_bytes(const ink2_shape *s, int n_ctx, int max_chunk, int kind, bool attn_dev,
                                       int hist_rows, bool step);
// The same layout's bytes as asked of the driver, before its rounding: what the slot's own count holds (gpu_ink2_kv_bytes)
uint64_t model_inkling2_dev_slot_alloc_bytes(const ink2_shape *s, int n_ctx, int max_chunk, int kind, bool attn_dev,
                                             int hist_rows, bool step);
// R4.48.53.1: the device memory the CUDA route's fit leaves free beyond every term it counts, by platform: on Linux the
// driver never moves a process's plain device allocations, so the route keeps less; on Windows its driver can move a
// process's device memory to shared memory, so the route keeps more. model_inkling2_cuda_kept: this build's figure
#define INKLING2_CUDA_KEPT_LINUX   ((size_t)256 << 20)
#define INKLING2_CUDA_KEPT_WINDOWS ((size_t)512 << 20)
size_t model_inkling2_cuda_kept(void);
// R4.48.9: whether this instance's forward runs on CUDA (false: the CPU engine).
bool   model_inkling2_cuda(const model_t *m);
// R4.48.41: the expert stacks on the host on the CUDA route, and in *total the file's stacks; -1 when not on CUDA
int    model_inkling2_cuda_host_layers(const model_t *m);   // R4.48.52: the layers whose expert body runs on the host
int    model_inkling2_cuda_host_stacks(const model_t *m, int *total);
// R4.48.32: Inkling 2's own route facts for route_collect / model_route_json /
// receipts: whether CPU 8-bit activations are active (RUNNER_INKLING2_ACT8 on
// the fast CPU route), whether the last forward succeeded (for route_ran when
// want_logits is false), and the CUDA placement/path detail string ("" on CPU).
bool        model_inkling2_act8(const model_t *m);
bool        model_inkling2_last_ok(const model_t *m);
bool        model_inkling2_device_failed(const model_t *m);
const char *model_inkling2_route_detail(const model_t *m);
// R4.48.9, TEST-ONLY (G1): read every device-resident matrix and expert stack back and compare it with the host
// decode bit for bit; *n_tensors read, *n_differ differing, the first one's name in first. false: no device copy.
bool   model_inkling2_cuda_readback(model_t *m, int *n_tensors, int *n_differ, char *first, size_t first_cap);
// R4.48.47.3 (a1) TEST-ONLY: the device copies of the stacks' per-expert factors against the host's, byte for byte
bool   model_inkling2_cuda_test_factors(model_t *m, int *n_stacks, int *n_differ);
// R4.48.9, TEST-ONLY: whether this instance holds the tensor named (its view's name) on the device.
bool   model_inkling2_cuda_holds(const model_t *m, const char *name);
// R4.48.9, TEST-ONLY: the device calls this instance ran since its load: single products (gpu_ink2_lin) and G2b
// step 1's expert bodies (gpu_ink2_experts, one per application per forward).
void   model_inkling2_cuda_calls(const model_t *m, long *n_products, long *n_expert_bodies);
// R4.48.9, TEST-ONLY: the bind's placement ('W' whole, 'M' expert stacks on the host, 'C' the CPU, 0 none asked), the
// weights' device bytes its fit counted, and the device handle (instances of one file and placement share it).
// True when the instance holds weights on the device.
bool   model_inkling2_cuda_placement(const model_t *m, char *placed, size_t *need, const void **handle);
// R4.48.9, TEST-ONLY (G2b step 2a): the device attention-core calls this instance ran since its load (one per
// application per forward), -1 when its core runs on the host; *kv_bytes its K/V rings' device bytes.
long   model_inkling2_cuda_attn_calls(const model_t *m, size_t *kv_bytes);
// R4.48.9, TEST-ONLY: the free device memory the fit that decided this instance's placement read (the last
// placement it tried), 0 when none ran
size_t model_inkling2_cuda_fit_free(const model_t *m);
// R4.48.54: TEST-ONLY, the 'dev buffers' term the placement counted (*counted) and the same term over the handle's
// buffers now (*now): equal when nothing the route allocates grew after the fit
bool   model_inkling2_cuda_test_buffers(const model_t *m, size_t *counted, size_t *now);
// R4.48.9, TEST-ONLY (G2b step 2b): the device attention-block calls this instance ran since its load, -1 when its
// blocks run 2a's path
long   model_inkling2_cuda_block_calls(const model_t *m);
// R4.48.9, TEST-ONLY (D1a): the device message steps this instance ran since its load, -1 when they run on the host
long   model_inkling2_cuda_msg_calls(const model_t *m);
// R4.48.9, TEST-ONLY (D1b): the device router calls this instance ran since its load, -1 when the router runs on the host
long   model_inkling2_cuda_route_calls(const model_t *m);
// R4.48.9, TEST-ONLY (D1d.3b): the resident decode steps this instance ran since its load, -1 when it has no step
long   model_inkling2_cuda_step_calls(const model_t *m);
// R4.48.9, TEST-ONLY (the stage-3 read's F1): the resident step's bytes as the fit counted them against what was
// allocated, each term by the driver's rounding: out[0] the copy's step part as counted, out[1] as allocated (its small
// tensors + the program's allocations), out[2] one slot's post copies as counted, out[3] as allocated; out[4] 1 when
// every program allocation equals the fit's term in order (the index list: at most its bound). False: no step
bool   model_inkling2_cuda_step_bytes(const model_t *m, size_t out[5]);
// R4.48.47 stage A (TEST-ONLY): the resident prompt's calls (-1 when it is off for this instance), its program width,
// the fewest positions a program call took (INT_MAX: none yet), and its bytes: out[0] the fit's charge (the share's),
// out[1] as allocated (the program's allocations, and when no decode step carries them the step's small tensors and
// this slot's post convolutions' copies, each through dev_alloc_bytes)
long   model_inkling2_cuda_prompt_calls(const model_t *m);
long   model_inkling2_cuda_post_ups(const model_t *m);   // TEST-ONLY: the post histories' host-to-device syncs
int    model_inkling2_cuda_prompt_width(const model_t *m);
int    model_inkling2_cuda_prompt_min_piece(const model_t *m);
bool   model_inkling2_cuda_prompt_bytes(const model_t *m, size_t out[2]);
// TEST-ONLY (R4.48.45): the fit's buffers term and the driver's bytes for the loaded handle's reservations
bool   model_inkling2_cuda_buffer_bytes(const model_t *m, size_t out[2]);
// R4.48.9, TEST-ONLY: the device products' output buffer's bytes now (the fit's reservation unless a product grew it),
// 0 off the device
size_t model_inkling2_cuda_lin_out_bytes(const model_t *m);
// R4.48.9, TEST-ONLY: the bytes the fit counted for one slot (its K/V rings and, on the block path, its convolution
// histories, as the driver allocates them), and the attention block's buffers' bytes now; 0 off the device
size_t model_inkling2_cuda_slot_fit_bytes(const model_t *m);
size_t model_inkling2_cuda_block_buf_bytes(const model_t *m);
// LoRA adapter geometry and backward (R4.48.10): attention-only adapters on blk.N.attn_{q,k,v,output}.
int    model_inkling2_n_block(const model_t *m);
bool   model_inkling2_slot_dims(const model_t *m, int layer, int slot, int *n_in, int *n_out, char *name, size_t cap);
// Runtime weights & shape accessor for src/inkling2_bwd.c.
struct ink2_shape;
struct ink2_weights;
bool   model_inkling2_parts(model_t *m, const void **s_out, const void **w_out);
int    model_inkling2_threads(const model_t *m);
bool   model_inkling2_save_sel(model_t *m, const int *sel, int n);
bool   model_inkling2_last_sel(const model_t *m, const int **sel_out, int *n_out);
bool   model_inkling2_lora_backward(model_t *m, const int32_t *toks, int T, const float *pos_w, double *loss_out);
// R18.13: host-used weight byte ranges for Linux post-bind PTE population.
// Whole-CUDA ('W') returns 0; --cpu-moe CUDA ('M') returns only the host-side
// expert stacks (and their scales); CPU returns each GGUF part's data section
// past the header prefix.
void   model_inkling2_each_host_range(const model_t *m,
                                      void (*fn)(const void *addr, size_t len, void *ctx),
                                      void *ctx);
size_t model_inkling2_host_ranges(const model_t *m, model_mem_range *out, size_t max, uint64_t *total_bytes);
// --info fit's device line names the slots' K/V rings with this one rule (R4.48.8.5.2): "1 slot's K/V rings",
// "2 slots' K/V rings". One slot once printed "1 slot' K/V rings".
static inline const char *inkling2_slots_possessive(int slots) { return slots == 1 ? "slot's" : "slots'"; }

// --info adapter: whether a load of this file adds an adapter's deltas on the device (Metal's fast route)
bool model_inkling2_lora_device(const model_t *m);
// --train-gpu on Metal (the reference route): place the float32 matrices on the training context's device in the
// file's order within its budget, the experts counted on the CPU; false with a sentence on an unusable setup
bool model_inkling2_train_gpu(model_t *m);
// the expert layers' device products for this model, or NULL (not training on the device)
const ink2_train_experts *model_inkling2_train_experts(model_t *m);
// the expert product calls the device ran and the host did, and the failures among them
void model_inkling2_train_expert_counts(const model_t *m, long *dev_calls, long *host_calls, long *failed);
// the backward's device products for this model, or NULL (not training on the device, nothing placed)
const ink2_train_dev *model_inkling2_train_dev(model_t *m);
// what the record reads: matrices on the device now (after any demotion) of all offered, the expert stacks on the
// CPU and their float32 bytes, outputs the device computed and those the guard recomputed on the host, device calls
// that failed or could not be staged
void model_inkling2_train_counts(const model_t *m, int *placed, int *matrices, int *experts, size_t *expert_bytes,
                                 long *dev_outputs, long *guard, long *fallback);

#endif
