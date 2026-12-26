# Kernel routes and their numerical obligations

Each backend picks a kernel at one local decision point, keyed by facts it
already has: weight type and layout, column count, shape, scale, device
capability and an environment switch. This page lists those points, what each
route promises, and the test that holds the promise. The comment at each
decision point in the source carries the measurement history; this page is
the map.

A route has one of three obligations:

- **Bit-exact**: byte-equal to a named reference route. A gate compares bytes.
- **Deterministic within the route**: the same bytes on every run of the same
  shape on the same build, with no claim against another route.
- **Tolerance**: agreement with an independent reference under a stated bar.
  The bar used here is teacher-forced: every configuration gets the same
  tokens, and the gate counts top-1 flips (0 of 64 positions to promote) and
  the largest logit difference as a share of the logit range.

CPU against GPU on the scalar route is **token-identical, not
logit-bit-identical**: the CPU sums a row with SIMD lanes and the GPU with a
32-lane reduction tree, and those round differently. `test-gpu-identity`
states that bound. A route promoted to a default keeps an opt-out switch that
restores the reference route; every CPU-against-GPU byte comparison in the
suite sets those switches (`RUNNER_CUDA_TC=0`, `RUNNER_CUDA_ROUTE=reference`,
`RUNNER_METAL_MM=0`, `RUNNER_METAL_ATTN_COOP=0`, `RUNNER_METAL_MV=0`,
`RUNNER_METAL_MOE_MM=0`, `RUNNER_MOE_EAGER=1`).

Several tolerance gates take a real model as an argument (`./test-tc-tol
MODEL.gguf`). They run on a promotion, not on every change; the rows they
produced are recorded beside the code that consults them.

## CPU: `mv_rows` in `src/model.c`

| Route | Taken when | Obligation | Gate |
| --- | --- | --- | --- |
| `vec_dot`, the native quantized dot | one column, f32 activations, outside a prompt's prefill pass (decode, the head, `-b 1`, echo and `--score`) | the CPU reference | `test-quants-simd` against scalar code |
| `vec_dot_multi` | 2 to 7 columns (`MV_SMALL_BATCH` is 8), outside a prompt's prefill pass | bit-exact to the per-column `vec_dot` loop | `test-batch` (logits), `test-dot-route` (dispatch and a same-process cost ratio) |
| dequantized f32 tile, `vec_dot_f32_tile` | 8 or more columns; and every width in a prompt's prefill pass on a CPU-only run at `-b` 2 or more (R3.60) | bit-exact per output to the f32 dot of the dequantized row, whatever the blocking (`fmaf` tails) | `test-quants-simd`, `test-batch` |
| int8 prefill tiles, `i8_tile_dot` | `RUNNER_CPU_I8_PREFILL=1`, 8 or more columns, a type with a pack (`i8_tile_ok`: Q8_0, Q4_0, Q4_K, Q6_K); arm64 with the dot-product extension only. On every other build (x86 included) the flag is ignored with one notice and the f32 route runs: the scalar twin is a test oracle, not a route | tolerance; off by default: mean KL 1.22x the f32 route's against float32 on Qwen3-0.6B Q8_0 (p 5e-86), prefill +68% / +49% on an Apple M1 (Q8_0 / Q4_K_M). On SmolLM2-1.7B against the publisher's float32 model (2026-11-15, 1,500 positions): Q8_0 mean KLD 0.0053 with the route against 0.0040 without, prompt reading 1.79x; Q4_K_M 0.0509 against 0.0500, 1.45x. Further from the publisher on the paired test on both, so it stays opt-in | `test_quants_simd` (the kernel equals its scalar twin bit for bit, both the same-quantization dot), `tests/test_cpu_i8_prefill.py` |
| AVX2 int8 K-quant decode (`RUNNER_CPU_I8K`) | `RUNNER_CPU_I8K=1`, x86-64 AVX2, decode on Q4_K and Q6_K | tolerance; opt-in: gain is Q4_K_M decode 1.23x to 1.39x the f32 route (0.85x to 0.96x of llama.cpp) on a 4-core AVX2 desktop CPU (2026-11-04, R3.1.4, [report](compat-reports/r3.1.4-cpu-small-core-decode-2026-11-04/README.md)); cost is failing the float32 fidelity bar with mean KL 1.09x on Qwen3-0.6B Q4_K_M (p 9e-32) and 1.17x on Qwen3-1.7B Q4_K_M (p 3e-49) | `test-quants-simd`, `tests/test_score_route.py` |
| canonical-order kernels | a `make T3=1` build | bit-exact to an independent C definition of the same reduction tree, on every target | `test-canon-kernels`, `test-pmath` |

The thread count never changes which rows a worker sums or their order:
`test-attn-split` holds attention logits byte for byte at 1, 2, 3, 4 and 7
threads. Scoring defaults to the scalar teacher-forced path;
`RUNNER_SCORE_CHUNKED=1` takes the batch route and its contract.

The f32 tile is exact per output, but it is not the one-column `vec_dot`'s
arithmetic, so a prompt read in batches of 8 or more moves every logprob
after it: 4.2e-3 at most over 165 positions of MiniCPM5-1B Q4_K_M
(`RUNNER_SCORE_CHUNKED=1` against the solo default), and 1.45e-2 on the
tokens of 384 rollouts sampled after prompts of 49 to 51 tokens
([measured](train-serve-mismatch-2026-11.md)). Since R3.60 a prompt's feed on
a CPU-only run (`engine_feed`, the prefill pass) takes the tile at every width
once `-b` is 2 or more, so a prompt's bits no longer depend on `-b`, on where
its chunks fall, or on how much of it a cache kept
(`tests/test_prefill_batch_identity.c`). Only `-b 1` reads a prompt on the
decode route, one token a forward, which matches the trainer's taped forward;
training rollouts therefore read the prompt with `-b 1`
(`scripts/train-grpo-lite.py`, gated by `tests/test_rollout_identity.py`).
A server's prefix cache meets the same contract: a request that continues a
cached prefix reads only its new tokens, so its logprobs can differ from the
same request on a fresh slot (measured with the 1.5.0 and 1.4.2 Linux builds:
every repeat, rewind and one-token extension of a cached SmolLM2-135M Q8_0
prompt moved the answer, by at most 4e-5, and a BF16 file's never did;
`"cache_prompt": false` reproduces the fresh slot, and so does a restart).
Since R3.60, on a CPU-only run at `-b` 2 or more the new tokens take the same
route as a fresh slot's prompt, so a continued prefix that was prefilled gives
the fresh slot's bits.
On a GPU run, a continued prompt may differ from the same prompt read fresh by
rounding, both in the host steps a device forward calls and in the device kernels.
- A scored prompt (echo, `prompt_logprobs`) and the scored tokens of
  `/v1/decide` are fed one token a forward on the decode route. The engine
  marks the first row a scoring feed wrote. A normal request keeps the slot's
  rows only below that mark, and feeds the rest as a prompt; the rows at and
  past it are never published to the shared tier, pinned as a context or
  written as a preamble snapshot. So a decide's shared state, prefilled, is
  still reused by the next request, and its scored tokens are not.
- Tokens the model generated were decoded, one a forward, and a request that
  continues them can still differ from a fresh slot, as can an explicit
  session or snapshot resume, which restores saved rows as they were.
- A persisted prefix store and automatic preamble snapshots saved before
  R3.60 hold rows made with the width-dependent arithmetic: their entries are
  refused and their snapshots never found, and the rows are fed again.
- Rows are kept apart by their route identity (`engine_prompt_route`): the
  receipt's route record of the model (backend and device, layer split, host
  experts, KV, the build profile and codegen, the compiler's version and the
  source revision, the CPU's activation), the switches set (every
  `RUNNER_` variable outside the inert set, as a training record reads them)
  and the prompt pass. On the CPU `-b 2` and up are one pass and `-b 1` the
  decode route; a GPU run's width is part of its route. `engine_feed` takes
  its pass from the same function. The store's keys, the automatic
  snapshot's name, a session image and a slot's own rows carry it, so rows of
  another route are fed again. The model key never keyed GPU presence, the
  switches or the build; this does. It is computed once at load and again
  only after a transition (a device's runtime or KV-grow fallback to the
  CPU). Rows across a transition, even one during a feed, are of no one
  route: never published, pinned or exported.
- A change of the recorded compiler version, source revision (with its dirty
  mark) or build profile makes persisted stores and automatic snapshots
  misses and session images resume their own rows only. An identical clean
  rebuild need not miss. A dirty build's identity also holds the identity
  of the image it runs, taken once at start (R20; Linux: the sha256 of
  /proc/self/exe, macOS: the loaded image's LC_UUID, elsewhere per process): two dirty trees at one revision are two
  identities, and if the binary cannot be hashed, a value of that process
  alone, so nothing persisted is reused. The cost, on a dirty tree: every
  rebuild misses persisted stores and automatic snapshots, and session images
  resume their own rows only; restarts of the same dirty binary still reuse.
- A recurrent entry is published only when it ends where the slot stands: its
  fold is the slot's own, so an entry capped at the mark is not stored.
- Rows loaded from disk whose provenance this process cannot vouch for are
  kept for the resume that asked for them and are never published or reused
  by another request: a session image of version 1, or one resumed into
  another route (version 2 images carry the route and the mark), and a named
  snapshot imported as a context, which only a request naming that context
  forks and the persisted store does not keep. An explicit resume still
  restores its rows as they were saved.

## CUDA: `enc_mv` in `src/cuda.c`

The branches are tried in this order; the first that applies runs.

| Route | Taken when | Obligation | Gate |
| --- | --- | --- | --- |
| int8-activation `dp4a` GEMV | `RUNNER_CUDA_Q8X=1`, 1 to 8 columns, unscaled, `n_in` a multiple of 256, `IQ3_S` only (Q4_K, Q8_0, IQ3_XXS and IQ4_XS kernels retired in R3.84; setting `RUNNER_CUDA_Q8X=1` on a model with those types prints one notice and runs them on the default route) | tolerance against CPU `--score`; opt-in: gain is IQ3_S decode 22% faster (13.9 to 14.8 tok/s plain, 22.0 tok/s / 1.6x with an MTP draft on Qwen3.8-27B IQ3_S, 2026-10); cost is not matching the float route's bits (1.0009x mean KL, Wilcoxon p 0.041, 0 to 3 argmax flips in 480 positions; Q4_K and Q8_0 were slower at 0.933 to 0.982x on three files on 2026-11-14 and -1.8% to -6.6% in 2026-10 and were retired with IQ3_XXS and IQ4_XS in R3.84) | measured by hand (0 to 3 argmax flips in 480 positions); `tests/test_retired_switches.py` |
| small batch | 2 to `GPU_SMALL_BATCH` columns, unscaled | bit-exact per column to the batch-1 kernel: a width-classed GEMV twin (`f_gemvb`), or the batch-1 kernel once per column | `test-batch` on a CUDA build (`make test-gates-batch`: the Q8_0, BF16, Q4_K, Q5_K and Q6_K fixtures) |
| int8 tensor-core GEMM (`f_gemm_i8`) | `RUNNER_CUDA_I8=1`, more than one column, unscaled, `tc_on()` for the type, a kernel in the compute_80 module (Q8_0, Q4_K, Q6_K), `n_in` a multiple of 64, at most the window's columns | tolerance; opt-in: gains are GEMM 1.66x (Q8_0) and 1.18x (Q4_K_M) faster than TC2 on an 8 GB sm_86 GPU, and on OLMo 3 7B Q4_K_M on a 12 GB sm_120 GPU (2026-11-27) prefill 1,846 vs 1,728 tok/s (1.07x with TC on); costs are `test-tc-tol` failing on Qwen3-0.6B Q8_0 (free-run divergence at a near-tie), R3.14.1 mean KL 1.506x on Qwen3-0.6B Q8_0 and 1.0079x on Qwen3-4B Q4_K_M (Wilcoxon p 0.037), and on the 2026-11-27 OLMo 3 7B read +1.8% mean KL on Q4_K_M and 1.785x mean KL on Q8_0 | `make test-cuda-i8` (`test-tc-tol` on Q8_0, Q4_K and Q6_K fixtures) |
| pipelined tensor-core GEMM (TC2) | the tensor-core GEMM's conditions, `n_in` a multiple of 64, at most the window's columns, and a kernel from `tc2_fn()`: by default the compute_80 module's (`k_gemm2_80_*`, one m16n8k16 per 16-deep step) on compute capability 8.0+ and none below; `RUNNER_CUDA_TC2=1` (or `tc2` in `--gpu-route`) also the compute_75 kernels where that module did not load (below 8.0, `RUNNER_CUDA_SM80=0`, or a route set with `tc2` and without `sm80`, which keeps it unloaded); `RUNNER_CUDA_TC2=0` or a route set without `tc2` none; a GEMM over more than 64 columns takes the compute_80 module's 128-column twin (`k_gemm2_80w_*`) unless `RUNNER_CUDA_TC2_WIDE=0`; a GEMM whose input columns the previous TC2 GEMM staged, unwritten since (K and V after Q, up after gate, a grouped MoE up after its gate), reuses that staging unless `RUNNER_CUDA_XH_REUSE=0` | compute_80 kernels: byte-identical to the tensor-core GEMM (the same fp32 sums; chunked `--score` on sm_86 and sm_120 with launch counts); compute_75 kernels: the tensor-core GEMM's tolerance class (fp32 rounding between the two m16n8k8 halves of a step); the 128-column twin: byte-identical to the 64-column tile (`GPU_ID_TC2_WIDE=1 ./test-gpu-identity`, prompt longer than 64 columns); the staging reuse: byte-identical to each GEMM staging its own columns (the same staged values) | `make test-cuda-tc2-bytes` in the CUDA gate (chunked `--score` against `RUNNER_CUDA_TC2=0`, byte for byte, with the launch counts, and on 8.0+ against `RUNNER_CUDA_XH_REUSE=0` with the reuse count); `./test-tc-tol MODEL.gguf` (prints the TC2 and compute_80 launch counts) |
| tensor-core GEMM | more than one column, unscaled (or NVFP4 with its companion scale and no bias, the scale applied to the output after), `tc_on()` (the `RUNNER_CUDA_TC` override, else `RUNNER_CUDA_TC_NVFP4=1` forcing NVFP4, else `tc_promoted()` per type and architecture; NVFP4 promoted on #508's float32-reference row, `RUNNER_CUDA_TC_NVFP4=0` holding it off), kernel present | tolerance per promoted (type, architecture) row; token columns are staged scaled to the fp16 range | `./test-tc-tol MODEL.gguf`; `make test-tc-overflow` on the CUDA gate |
| prefill through the batch-1 kernel's twins (every type with a 16-wide twin but F32, F16 and BF16: Q4_0, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, MXFP4) | more than `GPU_SMALL_BATCH` columns, unscaled, no int8-activation route (`mv_twin_route`), a 16-wide twin (`k_gemvb_<type>_x16`) loaded, and not a type whose `f_mvb` already is its batch-1 kernel's twin (`mvb_is_mv_twin`): `prefill_takes_twins`, by capability since R6.57 | bit-exact per column to the batch-1 kernel: 16-column passes through the width-classed twins, a lone last column through the batch-1 kernel. It replaces `k_mvb_q4_0` (R6.35), the K-quants' `k_gemm_*` (R6.41, Q3_K R6.54), `k_gemm_q8_0` (R6.50) and the codebook i-quants' and MXFP4's `k_mv_*_b` (R6.57), which summed in another order and were retired in R18.8.11 | `./test-prefill-bits` on thirteen fixtures in `test-gates-core`: the route table (every type with a 16-wide twin prefills through it) and layer 0's KV rows byte-identical to a batch-1 prefill at batch 9, 17, 24 and 64 (before: through `k_gemm_*` Q4_K, Q5_K and Q6_K differed in 17 to 24 of 16,384 K values, Q3_K in 8 K and 1 V, Q8_0 in 4 K and 1 V of 4,096; through `k_mv_*_b` the codebook i-quants in 23 to 36 K, MXFP4 in 27 to 28 K at rows 2,048 long); `./test-kv-tol test-q40.gguf` (through `k_mvb_q4_0` its q8 arm read 10.7x the reassociation floor on an RTX 5070) |
| prefill through the batch-1 kernel once per column (every type with no twin of its batch-1 route: Q5_0, Q5_1, IQ4_NL, NVFP4, Q2_K, Q4_1, IQ1_S, IQ1_M, Q2_0, and a type whose 16-wide twin did not load) | more than `GPU_SMALL_BATCH` columns and neither row above taken, or 2 to `GPU_SMALL_BATCH` columns of a scaled tensor (NVFP4's companion), which the small-batch row does not take; not F32, F16 or BF16 (`prefill_per_column`, R6.58) | bit-exact per column to the batch-1 kernel by construction: each column is the batch-1 call. It replaced the tile kernels `k_mv_*_b` and `k_gemm_*` for these types (retired in R18.8.11), which summed in another order (4 to 74 of 32,768 layer-0 K and V values differed on Kvist-14B Q5_0, Q5_1 and IQ4_NL files) and prefilled 7 to 10x slower | `./test-prefill-bits` in `test-gates-core`: the route table (a tile kernel that is not the batch-1 kernel's twin is a failure, NVFP4 scaled at 2, 8 and 64 columns included) and `test-q50-prefill`, `test-q51-prefill`, `test-iq4nl-prefill`, `test-nvfp4-prefill` byte-identical to a batch-1 prefill at batch 9, 17, 24 and 64 (before: K 4 to 37 of 4,096 or 16,384) |
| BF16 split-K | one column, BF16, at most 1,024 rows of at least 2,048 | deterministic within the route: a fixed tree per split and an index-order sum, no atomics | `make test-cuda-qwen4exp`: launch count, the CPU bound, two device runs byte for byte |
| coalesced GEMV (`f_gemv`) | one column, kernel present | the decode route; token-identical to the CPU scalar route | the CUDA gate's `cpu-cuda` step, `test-gpu-identity` |
| generic `f_mv` and `f_mvb` | otherwise | `f_mvb` exists for F32, F16 and BF16 only, where it is a bit-exact twin of `f_mv` (`mvb_is_mv_twin`); the quantized tiles (`k_mv_*_b`, `k_gemm_*`) were retired in R18.8.11, once no default route reached them | `test-batch` |

Around the matvec:

- **Prefill and decode attention (on by default).** Prefill attention takes
  `k_attn_tile32`/`16` (query strips over shared-memory K and V tiles; each
  score is `k_attn`'s, the softmax and the V sum reassociate) unless
  `RUNNER_CUDA_ATTN_TILE=0`, and single-token attention `k_attn_dec_gqa` and
  `k_attn_merge32` (a KV row read once per head group, whole 32-row tiles
  per split, one pass over each split with a running maximum since R3.29,
  each V pair read once for all of a thread's heads since R3.29.1;
  the same bytes run to run for a geometry and position,
  `tests/test_attn_dec_repeat.py`) unless `RUNNER_CUDA_ATTN_DEC=0`; both recorded as routes
  (`attn-tile`, `attn-dec`). Obligation: tolerance, and no measurable
  distance from the replaced kernels against the float32 reference at long
  context (2,000 positions at 4,000-6,000 tokens; Qwen3-4B, Mistral-7B, and
  gpt-oss-20b, whose attention has sinks and an alternating window). Gate:
  `test-gpu-identity` (with `GPU_ID_KV`). The tensor-core prefill attention
  (`k_attn_tc`, f16 caches, route `attn-tc`) is on by default for the llama,
  qwen2, qwen3, qwen3moe, granite and phi3 families without a sliding
  window, whose long-context rows (Llama-3.2-3B, Mistral-7B, Qwen2.5-3B,
  Qwen3-4B, Qwen3-30B-A3B, granite-4.2-8b, Phi-3.5-mini, Phi-4-mini) read no
  further from the float32 reference than the tiled kernel's; Phi-3.5 and
  Phi-4 publish a window longer than their context, which is no window.
  gpt-oss's row read further and the windowed files have none, so they keep
  the tile (`RUNNER_CUDA_ATTN_TC=1` / `0` forces it on / off). With Q and the
  softmax weights as single fp16 operands it read 0.19% further from the
  reference on Mistral-7B; it carries each in two halves (about 22 bits of
  the operand), which read the same as `k_attn` there. The tiled prefill
  attention also takes head widths 257-512 (`k_attn_tile8`, 8 query rows of
  8-key tiles: gemma-4's global layers), whose long-context rows on
  gemma-4-26B-A4B and the dense gemma-4-E2B read no further from the
  reference than `k_attn`'s.
  Head widths 256 to 512 take the tensor cores too where `k_attn_tcw` is
  on (R3.6.3.1, route detail `attn_wide=on`): `k_attn_tc`'s operands (Q and
  P in two halves, fp16 K and V, f32 accumulation) for 16 query rows a
  block, four warps splitting head_dim, the partial scores summed in warp
  order, one pass with a running maximum. On by default for gemma-4's
  E-series (gemma4 with per-layer embeddings: Nemotron 3.5 Bolt E4B,
  gemma-4-E2B and E4B), owner decision 2026-11-03, with its float32-reference
  row on Bolt E4B (2,000 positions: mean KL 0.9965x the tile's, Wilcoxon p
  0.188, McNemar 2/0); and for qwen35 at head width 256 (Qwen3.5, 3.6 and
  3.8), R3.6.3.2, on Qwen3.8-27B's row (1.82x prefill at 16K; 2,000
  positions: mean KL 0.9998x the tile's, Wilcoxon p 0.82, McNemar 0/0);
  and for deepseek2's absorbed MLA row through its twin `k_attn_tcw_mla`
  (R3.32): one 576-wide [k_pe 64 | latent 512] row that the 16 query heads
  share, S over the whole row, V the staged row's latent slice (the one
  table, so no V tile is staged), the 16 heads as a block's 16 rows (the
  packing of llama.cpp's mma_f16 <576, 512, 16>). On DeepSeek-V2-Lite-Chat
  Q6_K, prefill 1.05x the naive form's at 4K and 1.11x at 8K (1.76x and
  2.46x the previous path, `k_attn` one block per head and column); 1,999
  positions against the publisher's float32 model: mean KL 0.986x the
  previous path's, Wilcoxon p 0.79, McNemar 3/2. `RUNNER_CUDA_ATTN_TC_WIDE=0`
  keeps the tile there, `=1` forces it on any model it admits. fp16 caches only, and never a layer
  with sinks (gpt-oss, flint keep the tile). One global layer at about 31K
  on an RTX 3070: 53-57 ms against `k_attn_tile8`'s 352 ms; Bolt E4B prefill
  2.0x at 16K and 2.6x at 32K. Gate: `make test-cuda-attn-wide` (with the
  `--mla-wide` fixture at 512 tokens), `tests/test_attn_wide_repeat.py`.
  8,191-token prefill on the
  datacenter MIG slice: gemma-4-12B +36.5% and gemma-4-E4B +50.6% with the
  512-wide tile, Phi-3.5-mini +124.6%, Phi-4-mini +213.6% and Qwen3-30B-A3B
  +206% (one round) with the tensor-core attention; on an RTX 3070,
  gemma-4-E4B +41.8% and Phi-3.5-mini +135.6%. At about 3,500 tokens on the
  MIG slice: +21% to +121%, and +1.5% to +31% at about 700 (4 rounds).
- **Byte movers, on by default.** The one-copy KV gather (decode with full
  offload: every layer's new K and V rows gathered on the device, one copy
  back; since 2026-10-31 also a forward of up to 16 rows, such as a verify
  round, and each member of a decode microbatch;
  `RUNNER_CUDA_KV_GATHER=0` restores the per-layer copies) and the
  whole-tile recurrent prefill (Gated DeltaNet and Mamba-2 tiles in one
  launch per kernel; since 2026-10-21 a qwen35 decode step and each
  checkpointed verify row run the conv over one token and the per-token step
  with each head's columns over several blocks, `k_q35_delta1` and its norm,
  `RUNNER_CUDA_RECUR_SEQ=0` restores the per-token launches) move the same
  bytes to the same places or repeat the per-token arithmetic in order. Obligation: byte-identical. Gates: `GPU_ID_RECUR=1
  ./test-gpu-identity` (launch count required), the CUDA gate's identity,
  injected-failure and recovery steps (which now run through the gather).
- **Slot microbatching.** `batch_mv_twin_ok()` admits a type to the
  shared-weight decode microbatch only when its batched kernels are twins
  of the batch-1 kernel. A refusal decodes the sequences one at a time; it
  never runs a non-twin kernel. Obligation: bit-exact to sequential decode
  (`docs/cuda-microbatch-identity-2026-08-18.md`). Since R3.82 qwen35 joins
  it: its recurrent layers' projections take the twins, and the mixer is the
  solo step's own kernels launched once per column on that column's sequence's
  state, so each column's logits and recurrent state are its solo step's bits
  (`make test-cuda-batch-q35`, which compares both after every step).
  `RUNNER_BATCH_QWEN35=0` declines the batch (inert: the same bytes). It is
  read once, when the process first creates a batch, and asked only then: a
  batch already made keeps batching, so the switch is set before the process
  starts. Its steps run eagerly, without a captured graph. A one-member round
  runs the solo forward. A step that fails after it ran recovers each member
  as a failed solo forward does: the pre-step snapshot to the host, checked,
  the backend released, the step computed once on the CPU. A snapshot that
  cannot be read back fails the step without serving logits. Any CUDA batch
  holds its own reference to the device data its members share, so those
  releases cannot free it under the batch; once the batch's lead has released
  its backend the batch gives its graphs, buffers and that reference back and
  declines every later step (`make test-batch-owner-asan`, which needs no
  device).
- **MoE routing.** The default fused device routing selects the same experts
  as the eager host routing (`RUNNER_MOE_EAGER=1`) and keeps routing weights
  within about 2 ulp: device `expf` is not the host libm. Gate:
  `./test-moe-tol MODEL.gguf`.
- **gemma-4's Q4_0 experts through int8 activation limbs (moe-limb, R3.81, the
  default since R3.83).** On CUDA, a gemma-4 MoE file whose routed expert
  products are all Q4_0 takes it by default, with every routed expert on the
  device. Under a partial offload (MoE layers past the device's split, or
  expert banks on the host under `--cpu-moe`) the default keeps today's route
  for the whole model; `RUNNER_MOE_LIMB=1` takes it on the device's layers
  there, as the opt-in did. `RUNNER_MOE_LIMB=0` (or `off`), and a route set
  without `moe-limb` in `--gpu-route`/`RUNNER_CUDA_ROUTE` (`reference`
  included), keep today's route and today's bits; the pin decides before the
  switch, and a replay takes its record's set, so a record made without the
  route replays without it. A gemma-4 MoE file that does not take it says why,
  once, on stderr. Each 32-element
  block of an expert's input becomes a 24-bit fixed-point number relative to
  the block's max, held in three int8 limbs (k_moe_limb_quant). A block's sum
  with the Q4_0 integers is then exact, whether dp4a computes it (the decode,
  k_moe_limb_q4_0) or the int8 tensor cores (the prefill, k_moe_limb_tile_q4_0
  in the compute_80 module). The f32 work after it is fixed: one rounding of
  the sum, one of the scale product, an fma per block in k_moe_mv_q4_0's lane
  order and its warp tree. So a prompt row's expert products are a lone
  decode's bits at any width and in any prompt. They are not today's bits: the
  route's error is within 3uA + 37uS of today's (u = 2^-24, S the dot's scale,
  A the same with each block's max for |x|). A column with a NaN or an inf, or
  a block max above 2^64 or nonzero below 2^-64, takes k_moe_mv_q4_0's own
  arithmetic, in the decode and the prefill alike. Without the compute_80
  module, the prefill runs the decode kernel a column at a time: the same
  bits, and the default there too. The route replaces the grouped prefill on
  such an instance, and the switch is not inert either way: it moves bytes.
  The route is recorded (`profile.gpu_route`) and is part of the route
  identity that names stored rows (a preamble snapshot, the prefix store, a
  session's rows), so rows written with it are not read without it, nor the
  reverse. Its scratch is charged to every prompt-window column where the
  route runs: 3 bytes an element, 4 a 32-element block and 8 a column, at the
  wider expert input (8,808 bytes a column on Gemma-4-26B-A4B). The window is
  sized from what the split leaves spare, so the charge can narrow the window
  but never costs a layer, and a partial offload the default declines is not
  charged for it. Gates:
  `make test-cuda-moe-limb-fixture` (a cuda-gate step: a generated gemma-4
  MoE at Q4_0, with the default on the tile and on its fallback,
  RUNNER_CUDA_SM80=0, and held off by RUNNER_MOE_LIMB=0 and by the reference
  route, where the load must take today's route and bits),
  `make test-cuda-moe-limb MOE_LIMB_MODEL=<file>` on a real file
  (tests/test_cuda_moe_limb.c), and tests/test_moe_limb_default.py (the
  selection, the records, the scope guards, the stored rows and the plan).
- **Inkling 2 Mini's expert products in a prompt (R4.48.47).** On the Inkling
  CUDA route, a prompt (more than one position) takes an NVFP4 or IQ3_XXS
  expert stack's experts of two or more columns as tiles of up to 16 columns,
  in one launch over the experts: `k_mvsegt_nvfp4` and `k_mvsegt_iq3_xxs`. A
  one-column expert, and every decode step, stays on the decode kernel
  (`k_mvseg_nvfp4`, `k_mvseg_iq3_xxs`), and so does the resident step's bounded
  body.
  - Every row a tile writes is the decode kernel's bit for bit: the same
    multiply-adds in the same order and the same tree for the lanes' sums. So
    a prompt's expert rows equal a lone decode's.
  - `k_mvsegt_nvfp4` computes the decode kernel's 32 lane partials on one
    thread and adds them in its warp sum's order (`src/nvfp4_segt.h`).
  - `k_mvsegt_iq3_xxs` keeps the decode kernel's lanes and its warp sum, over
    the tile's live columns only.
  - Gates: `test-nvfp4-segt` (the order, on the host) and `test-inkling2-cuda`
    (x1), (x2), (ae), (k) and (ai) (each tile against the decode kernel, and
    the expert body, on a CUDA host).
- **Inkling 2 Mini's attention logits in a prompt (R4.48.47).** On the Inkling
  CUDA route a call of two or more queries (head_dim up to 128) computes its
  attention logits with `k_ink2_attn_logits_t` (a float32 ring) or
  `k_ink2_attn_logits_q8_t` (a q8 ring): a block takes 16 queries and 64 keys
  of one head, stages the key rows (a q8 row through the exact dequant) and
  the query rows in shared memory once, and each thread computes 4 logits.
  - Each logit is `k_ink2_attn_logits`'s own expression: the serial fmaf dot
    over the head's dimensions ascending, times the scale, plus the bias of its
    distance, written where the per-key kernel writes it. Every row is the
    per-key kernels' bit for bit; a decode step (one query) keeps them, and so
    does TEST-ONLY `RUNNER_INKLING2_CUDA_TEST_NO_ATTN_TILE=1`.
  - The output kernel (`k_ink2_attn_q8`, the softmax and the value sums) and
    the relative bank are unchanged.
  - R4.48.64.20: at one query (a decode step and its sliding calls, head_dim
    a multiple of 32 up to 128, at most 4 heads a K/V head) the logits run as
    `k_ink2_attn_dlg[_q8]` (a block a K/V head and 32 keys, the keys' rows
    staged once for the heads that read them) and the core as
    `k_ink2_attn_dcore[_q8]` (a block a K/V head and 32 dimensions, a warp a
    head, the keys by tiles with the next tile's V loaded while the current one
    runs). Every logit, probability, chunk sum, value chain and division is the
    pair's own expression in the pair's order, so every row is the pair's bit
    for bit; TEST-ONLY `RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE=1` keeps the
    pair.
  - R4.48.64.24: the logits on a q8 ring load the keys' head slices
    coalesced into shared memory and give each thread one key for two
    heads, every value decoded once in registers. The core runs 256
    threads a block: four staging warps load tile t + 2 and write tile
    t + 1 (values decoded once, stored dimension-major; e for every head)
    while the chain warps run tile t, each forming its chunks' sums in the
    pair's tree from the e it holds. The same bits; at 32K keys a global
    call's logits and core take about 380 us together, against 1,280.
  - R4.48.64.22.7: with `RUNNER_INKLING2_CUDA_DECODE_WIDE` on (the default
    since R4.48.64.22.6; `=0` turns it off), on a q8 ring whose rows are a multiple of
    4 bytes (C a multiple of 64, as Inkling 2 Mini's 1,024), the core is
    `k_ink2_attn_dcore_w_q8`. At depth `k_ink2_attn_dcore_q8` waited on its
    V reads: each block reads a 34-byte slice of every row. The wide core
    keeps the grid, the tiles, the chains and every sum, and changes how
    the operands arrive:
    - each key's slice is read as nine 4-byte words, so each block issues
      half as many reads;
    - eight staging warps instead of four (384 threads a block instead of
      256), two decoding each key, 16 values each;
    - four tiles of reads in flight instead of one;
    - the maximum over the group's heads in one pass.
    Every value is the old core's, so every row is the pair's bit for bit.
    With the switch off, on a float32 ring, or on a q8 ring with other row
    widths (the tiny test file's), the core is `k_ink2_attn_dcore[_q8]`.
    Measured in place, switch on against off, on the admitted Inkling 2
    Mini selective mix (q8 ring, context 80,896) on a 16 GB GPU: at an
    80,640-token fill the core takes 4.94 against 8.76 ms a token and
    decode 30.3 against 34.1 ms a token; at a 512-token fill decode takes
    23.54 against 23.60 ms a token; the prompt moves by under 1% at both
    lengths.
    The prompt figures were measured on the non-resident route. The resident
    prompt program did not fit beside the weights at this context that day.
  - R4.48.64.22.10.1: with `RUNNER_INKLING2_CUDA_UPLOAD_MERGE` on (the
    default since R4.48.64.22.6; `=0` turns it off), a decode step's uploads on the per-op
    route that land in one reserved buffer go up as one copy each:
    - an attention block's three different input rows (q, k and v, contiguous
      on the host), into `bxq` with k and v after q;
    - a message step's input rows and message rows, into `mx` with the
      messages after the inputs;
    - the expert body's tables and weights with its input row, the row at the
      first 16-byte boundary after the weights in `eint`.
    The same bytes reach the same kernels, which only read them, so every row
    is the separate copies' bit for bit. A merge applies at one position and
    only where the reserved buffer already holds it; nothing grows for it, so
    the fit is unchanged. With the switch off, at more positions, or where a
    buffer is short, the copies are separate. Measured in place, switch on
    against off, on the admitted Inkling 2 Mini selective mix (q8 ring,
    context 80,896) on a 16 GB GPU: decode takes 33.49 against 34.08 ms a
    token at an 80,640-token fill and 23.38 against 23.69 at a 512-token
    fill; the prompt moves by under 1% at both lengths.
    The prompt figures were measured on the non-resident route. The resident
    prompt program did not fit beside the weights at this context that day.
    With every weight on the device a decode token makes 146 host-to-device copies against
    298 (counted in a profiled run at context 73,216: at 80,896 the
    profiler's own memory moves one expert stack to the host).
  - Measured on the 16 GB file (A0) on a 16 GB sm_120 GPU with the resident
    prompt: a 512-token prompt reads 217 against 201 tokens a second (4.61
    against 4.97 ms a prompt token). The attention kernels take 0.288 against
    0.649 ms a prompt token (the logits 0.079 against 0.441), over this
    stage's gate of 0.15; at 4,141 tokens 0.989 against 2.615. Rows also
    checked equal on a 96K community file, past the 1,024-position window.
  - R4.48.64.19 fitted the stored attention logits to a rung of up to 64
    queries out of the spare left after the weights and the resident prompt
    program. With the two-pass core below it is retired: the stored logits
    are again one query's row up to 16 MiB (the floor), which decode's
    one-query kernels use, and the fit returns the rung's bytes.
  - R4.48.64.21: at two or more queries, at Inkling 2 Mini's attention shape
    (head_dim 128, 3 heads a K/V head), the core runs in two passes with no
    stored logits, the whole chunk one launch each. `k_ink2_attn_pmax[_q8]`
    computes every logit (the pair's expression, its fused multiply-add
    written out) and keeps only each row's maximum, over splits of 2,048
    keys; `k_ink2_attn_pcore[_q8]` computes them again, takes each
    probability against the maximum, sums each row's 32-key chunks in the
    pair's shuffle tree from that row's own first key, and runs each value
    chain over the keys ascending. A block holds 16 queries of one K/V head
    (48 rows of 3 heads), and each key and value tile is staged once for all
    of them. Every row is the pair's bit for bit; TEST-ONLY
    `RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE=1` keeps the pair, and so does a
    card that cannot give a block 87 KB of shared memory. The stored logits
    are then not used at two or more queries. Where the two-pass core does
    not run (another attention shape, such a card, or the switch), the load
    says why in one line, and the pair uses the fitted floor.
    With the released Inkling 2 Mini selective mix on a 16 GB CUDA card, at
    a 65,536-token context with a q8 ring and the resident prompt program
    (256 positions a call) in both builds, the 1.24.0 release-recipe pin
    processed prompts at 291.5 tok/s at a 512-token fill, 260.3 at 32,768
    and 238.7 at 65,472. The shipped 1.23.0 binary read 253.0 and 108.3
    tok/s at the first two fills.
  - R4.48.64.22.3: `RUNNER_INKLING2_CUDA_DENSE_GROUP` (on by default since
    R4.48.64.22.6; `=0` turns it off) groups the five
    independent attention projections (Q, K, V, relative states and gate)
    into one launch during per-op decode. The output projection still runs
    after gated attention. Each product uses the same row arithmetic, so
    outputs are byte-identical with the switch on or off.
  - R4.48.64.22.5: with `RUNNER_INKLING2_CUDA_DENSE_RB` on (the default since
    R4.48.64.22.6; `=0` turns it off) the prompt's dense Q6_K
    products (the attention's q, k, v, gate, rel and output) run as one launch
    of `k_gemvb_q6_K_rb4` over every column of the chunk: the 16-column twin
    with 4 rows a warp instead of 2, so each column's x loads serve 4 rows.
    Every column is the batch-1 GEMV's bits (the same lanes, products, order
    and warp tree); a decode step's one column keeps the GEMV, and with the
    switch off the 16-column twin runs, the same bits. Of the admitted Inkling
    2 Mini rows (three: UD-Q8_K_XL, UD-Q4_K_XL and the
    selective-q6_k-expnvfp4-mix file) only the selective mix has Q6_K
    attention and takes it with the switch on; UD-Q8_K_XL's attention is BF16
    and UD-Q4_K_XL's is Q8_0. On a 16 GB card with the selective mix at
    context 80,896 (the largest it holds whole there: at 81,152 one expert
    stack goes to the host; q8 ring, chunks of 256), the prompt reads 175.1
    against 165.0 tokens a second at a 512 fill and 162.1 against 157.2 at a
    32K fill, and decode is unchanged.
    The prompt figures were measured on the non-resident route. The resident
    prompt program did not fit beside the weights at this context that day.
    At the 32K fill the dense products take 184 against 272 ms a chunk, measured with a profiler at context 73,216,
    where every weight stays on the device and the prompt takes the same route
    as at 80,896; at 80,896 the profiler's own memory moves one expert stack to
    the host. Gate: `test-inkling2-cuda` (drb), every
    value against the per-column launches at 1 to 257 columns, with the kernel
    on and off.
  - R4.48.64.22.6: the four switches above (`RUNNER_INKLING2_CUDA_DENSE_RB`,
    `_DECODE_WIDE`, `_DENSE_GROUP` and `_UPLOAD_MERGE`) are on by default. The
    value `0` turns one off and prints one line at load saying so; unset,
    empty or `1` leaves it on. Each keeps every output bit. Gates:
    `test-inkling2-cuda` (wq), the four on against the four off on the wide
    Q6_K tiny file with each switch's launches or merges counted on and zero
    off, and (swd), each switch's `0`, empty and `1` with the rows unchanged.
  - Gates, on a CUDA host: `test-inkling2-cuda` (n) (the core cases against the
    reference kernel, the tiled launches counted, and the tiny files' model
    rows against the per-key kernels at 24 and 40 positions), (n8) and (pc)
    (the two-pass core against the reference kernel, float32 and q8 rings,
    full and sliding layers, chunks of 256, 129, 17 and 2, every offset of a
    row's first key in its tile; (pc10) at 32,768, 98,304 and 196,608 keys; (pc11) the
    pair over the floor under the switch at 98,304 keys, in groups);
    `test-cuda-ink2-prompt-core` (the CLI's rows with and without the switch,
    and the fallback's load line).

- **Inkling 2 Mini's resident prompt (R4.48.47 stage A).** On the Inkling CUDA
  route a prompt chunk of two or more positions runs as one program on the
  device: the resident decode step's program at T positions, each core at its
  own T (the block core, the message core, the router and the T > 1 expert
  body with the tiles above), the norms, the post convolutions and the adds
  over T rows. The depth reads run `k_ink2_depth_attn` over a pack of the
  listed normed states (2-D device copies); no kernel is added.
  - Every row is today's prompt route's bit for bit, the head's included (a
    keep-all prompt's head runs in pieces of 16 columns, each column its own
    product), and so is a decode after it.
  - Its program is fitted after the weights: the widest that fits beside every
    weight (the chunk's width, then halved down to 64), else today's route; a
    wider chunk runs in pieces as equal as they come. `--info fit`'s
    `dev prompt` line and the load line name the width.
  - It keeps today's route for a chunk of one position (the resident step's or
    the per-op route's), an adapter or a test observer, a file whose expert
    stacks stay on the host, a head or loop gate not on the device, act8
    gates, a router not in F32, the expert factor left out (TEST-ONLY), a
    convolution of one tap, and TEST-ONLY
    `RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV=1`.
  - Measured on the 16 GB file (A0) on a 16 GB sm_120 GPU, a 512-token prompt:
    201 against 136 tokens a second, 4.95 against 7.34 ms a prompt token, the
    GPU idle 0.03 ms a prompt token against 2.28. It does not reach the line
    this work aims at (2.5x, 4.48 ms a prompt token): the prompt is now bound
    by the GPU's own work. Rows also checked equal on a 96K community file.
  - Gates, on a CUDA host: `test-inkling2-cuda` (an) to (as) and
    tests/test_inkling2_prompt_dev.py (the fit, the weights-first rule, the
    session image).
- **Inkling 2 Mini's F32 products in a prompt (R4.48.39.1).** On the Inkling
  CUDA route an F32 product of 16 columns or more (the loop-control matrices of
  a file that stores them in F32) runs mainstream's `k_mv_f32_b`: 16-column
  tiles a launch, as a BF16 product runs `k_mv_bf16_b`. Each column is
  `k_mv_f32`'s own sums (lane by lane over the row, the same warp tree), so its
  bits are the per-column launch's; fewer columns run `k_mv_f32` a column at a
  time.
  - Measured on a 96K community file on a 16 GB sm_120 GPU, a 512-token
    prompt: the F32 products take 0.123 ms a prompt token against 0.736
    (576 batched launches against 147,744 a column at a time); the prompt reads
    193 against 172 tokens a second. Decode is unchanged.
  - Files whose loop-control matrices are BF16 (the 16 GB file, the released
    UD-Q8_K_XL) run no F32 product here; their kernels do not change.
  - Gates: `test-inkling2-cuda` (i), F32 at the loop-control widths, batched
    from 16 columns and bit for bit the per-column launches'.

- **Inkling 2 Mini's dense products (R4.48.39).** On the Inkling CUDA route, a
  dense product in Q8_0, Q4_K, Q5_K or Q6_K (attention's projections, the loop
  gates, the head) runs the house's decode GEMV (`k_gemv_q8_0`, `k_gemv_q4_K`,
  `k_gemv_q5_K`, `k_gemv_q6_K`) at one column. In a prompt it runs the GEMV's
  width-classed twins (`k_gemvb_*_x4` / `x8` / `x16`), up to 16 columns a
  launch. An expert stack in Q4_K, Q5_K or Q6_K stays on the host: the expert
  body has no kernel for those types.
  - Every column a twin writes is the GEMV's bits, so a prompt's rows equal a
    lone decode's.
  - **Decode,** measured on a 16 GB sm_120 GPU at the large shapes
    (2304 → 3072, 3072 → 2304, 2304 → 1024, the head): Q8_0 335 to
    387 GB/s, Q4_K 317 to 355, Q5_K 298 to 368, and Q6_K's head 386. The
    card's GEMV-class rate is 342 GB/s.
  - **The small shapes:** 384 rows or fewer take at least about 4 µs a
    launch, so they are bound by the launch, at 9 to 203 GB/s.
  - **A prompt tile, at the large shapes:** Q4_K 3.93 to 4.60 TFLOPS, Q5_K
    3.69 to 3.84, Q6_K 2.37 and Q8_0 1.43 to 2.24.
  - **Q8_0's prompt tile is the slowest.** Its block body is `k_gemv_q8_0`'s
    lane mapping (4 elements a lane a step, one shared float at a time,
    2-byte weight loads), which every twin column must reproduce bit for bit.
    Loading a step ahead did not shorten it. A faster tile needs a new mapping
    for the GEMV and its twins together, which moves Q8_0's bits.
  - Gates, on a CUDA host: `test-inkling2-cuda` (i) (each type against
    float64 sums) and (ae) (the twins against per-column launches, with Q8_0
    over every staging path).
- **Inkling 2 Mini's scaled expert stacks (R4.48.39 stage 2).** A stack with
  per-expert factors (a `.scale` beside it, as a re-rounded community file
  carries) runs its factor after each row's dot, as the host route does.
  - NVFP4's segmented kernel and tiles take the factors.
  - IQ3_XXS runs `k_mvseg_iq3_xxs_s`, the decode body with the factor after
    its warp sum, a column at a time: the IQ3_XXS tile takes no factors.
  - An unscaled IQ3_XXS stack keeps `k_mvseg_iq3_xxs` and its tile.
  - IQ3_S stacks run `k_mvseg_iq3_s` (the segmented twin of `k_mv_iq3_s`,
    the house's IQ3_S decode body) or, scaled, `k_mvseg_iq3_s_s`, a column at
    a time. IQ3_S has no Inkling tile. A dense IQ3_S product runs
    `k_mv_iq3_s` a column at a time.
  - IQ4_NL the same way: `k_mvseg_iq4_nl` (the segmented twin of
    `k_mv_iq4_nl`, a lane a 32-value block), `k_mvseg_iq4_nl_s` scaled, and
    `k_mv_iq4_nl` for a dense product. IQ4_NL holds the 1,152-wide down rows.
  - IQ4_XS: `k_mvseg_iq4_xs` (the segmented twin of the house's GEMV
    `k_gemv_iq4_xs`) and `k_mvseg_iq4_xs_s` scaled. A dense IQ4_XS product
    runs that GEMV and its twins `k_gemvb_iq4_xs_x4` / `x8` / `x16`.
  - Q4_K and Q5_0 stacks, unscaled only: `k_mvseg_q4_K` (the segmented twin
    of the house's GEMV `k_gemv_q4_K`) and `k_mvseg_q5_0` (the segmented twin
    of `k_mv_q5_0`, a lane a 32-value block). No kernel of either type takes
    factors, so a scaled Q4_K or Q5_0 stack stays on the host. A dense Q5_0
    product runs `k_mv_q5_0` a column at a time; a dense Q4_K product keeps
    its GEMV and twins. Measured on the same 16 GB card, decoding a community
    IQ3_M file: `k_mvseg_q4_K` 384 GB/s and `k_mvseg_q5_0` 253 GB/s. With
    every weight of that file on the device at 49152, decode is 1.54x main's
    (34.25 against 22.26 tok/s).
  - **Measured** on a 16 GB sm_120 desktop card, decoding a re-rounded
    community file at 64K (5 paired runs): `k_mvseg_iq3_xxs_s` 195 GB/s,
    `k_mvseg_iq3_s_s` 201, `k_mvseg_iq4_xs` 331 and `k_mvseg_iq4_nl` 152,
    beside `k_mvseg_nvfp4` at 155. With every weight of that file on the
    device, decode is 1.30x main's (29.84 against 22.87 tok/s) and 0.511x
    llama.cpp's at the same context.
  - **A prompt reads these stacks a column at a time.** No Inkling tile takes
    factors, so a scaled stack never goes through a tile. A test pins it: a
    scaled stack's prompt rows (T = 6) must equal its decode rows bit for bit,
    with 0 tiled launches, on the expert body and on the device-routed body.
  - Gate: `test-inkling2-cuda` (k), a scaled IQ3_XXS stack against float64
    sums at T = 1 and T = 6.
- **Inkling 2 Mini's device buffers are all reserved at load (R4.48.54).** The
  route reserves every buffer it uses at the chunk `-b`: the products', the
  expert body's, the router's, the attention core's, the block's and the loop
  message step's (`gpu_ink2_reserve_msg`: `mx`, `mm`, `mout`, `mgh`, `md`,
  `mfa`, `mga` for 3 roles x the chunk). No forward allocates a buffer, and
  `--info fit`'s `dev buffers` counts them through the same reservation the
  load makes. The message step's buffers used to grow in the first prompt
  forward, outside the fit: 54.19 MiB on a 16 GB community file at `-b 256`.
  - Gate: `test-inkling2-cuda` (a) and (b) at `-b` 8, 256 and 2048.
- **Inkling 2 Mini's CUDA decode and device LoRA.** The resident decode step (+ per-slot CUDA Graph
  capture) is the default (`step=on`) across all device-supported expert stack
  formats whenever all weights fit on the device, with an F32 router and
  quantized loop gates (`RUNNER_INKLING2_CUDA` is on by default under `--gpu auto`;
  `RUNNER_INKLING2_CUDA=0` forces CPU, and `-c >= 32768` auto-selects `q8` KV when
  `--kv` is omitted). `RUNNER_INKLING2_CUDA_TEST_STEP=0` selects the per-op
  decode route (`step=off`), and the fit omits the resident step's buffers
  when disabled or ineligible. Fixed `--lora` and per-request `--adapter`
  deltas on `inkling2_loop` run on the CUDA device via `k_ink2_lora_a` and
  `k_ink2_lora_b` using the host's exact serial `fmaf` order (bit-exact 0-ULP
  obligation against host adapter evaluation; gated in
  `tests/test_inkling2_lora_metal.py`).
  - Among the validated files, only whole UD-Q8_K_XL on a 24 GB or larger
    card changes route. On a 24 GB slice with the 1.23.0 release pin `53d050a5` (binary sha256 `a8434611...`, the build named in the 1.23.0 release notes),
    the step added 5.469 ms/token at 4K and 5.290 at 64K. Per-op lowered
    median decode time by 12.5% and 11.8% respectively. Per-op won all ten
    pairs across the two reads.
- **NemoChonk `sm_120+` CUDA device LoRA (`nc_lora_t`, `nc_lora_y`).** On
  `nemochonk` CUDA (`sm_120+`), fixed `--lora` and per-request `--adapter`
  deltas on trunk Gated Delta Product, Sparse-MQA, dense FFN and shared-expert
  projections run on the device in exact host serial `fmaf` order
  (`gpu_nc_lora_apply`), reporting `lora=dev:N,host:M,pairs:P,bytes:B` in
  `backend_detail`. Gate: `tests/test_nemochonk_lora.py`.
- **Multimodal vision encoders & Vision LoRA (`src/vision.c`, `src/cuda.c`, `src/vision_metal.m`).**
  Vision encoders (`inkling2v`, `qwen3vl_merger`, `pixtral`, `muse-glimmer-1.5`)
  and Vision LoRA deltas (`v.blk.*`, `mm.*`) execute in float32 across SIMD CPU,
  CUDA (resident VRAM or `< 40 MiB` layer-streamed via `RUNNER_VISION_CUDA_STREAM=1`;
  `RUNNER_VISION_CUDA=0` forces CPU), and Apple Silicon Metal 4 `mpp::tensor_ops`
  with automatic fallback to Metal 3 `simdgroup` kernels (`RUNNER_VISION_NO_MPP=1`
  forces the Metal 3 path on Metal 4 hardware). Under `--train-gpu`, base vision
  linear forward and backward-input GEMMs (`gpu_vision_linear_fwd`,
  `gpu_vision_linear_bwd_x`) run on CUDA or Metal within float32 tolerance while
  LoRA `dA`/`dB` accumulation and AdamW stay deterministic on the host. Gates:
  `test-vision-lora-grad-bin`, `test-vision-lora-metal-bin`, `tests/test_vision_lora.py`.
- **MoE families on the tensor cores (moe-tc) and grouped (moe-grouped).**
  qwen3moe and gpt-oss run their dense projections through the tensor-core
  GEMM (and TC2 on 8.0+), and qwen3moe's prefill groups a tile's columns by
  expert and multiplies each expert's on the tensor cores
  (`gpu_moe_ffn_grouped`) when its experts are Q4_K or Q6_K, the types
  measured (Q8_0, Q5_K and Q4_0 experts take it on request). Both are
  routes: `moe-tc` recorded for those families, `moe-grouped` wherever the
  grouped prefill ran (a pin or `RUNNER_MOE_GROUPED=1` admits other MoE
  models), pinned by `--verify`, off under `reference`; `RUNNER_CUDA_TC` and `RUNNER_MOE_GROUPED` still set them when
  no route is pinned. Obligation:
  tolerance, no further from the publisher's float32 model than the route
  they replace (2,000 positions, mean KL within 1.01x, paired Wilcoxon and
  McNemar not worse at p < 0.05; the rows are in [tc-promotion-evidence.md](tc-promotion-evidence.md)),
  scored chunked (`RUNNER_SCORE_CHUNKED=1`, with `RUNNER_SPEC_BATCH=64` as
  the chunk width) so the grouped path's batched expert GEMMs are what the
  rows measure; `RUNNER_SPEC_BATCH` alone scores solo and runs none of them.
  Gates: `test-tc-tol`, `test-moe-tol`.
- **Qwen4 Q2_K device MoE routing.** On `qwen4exp`, device-resident `Q2_K`
  expert layers use the parallel softmax/top-k device router (`k_moe_route_fast`)
  and grouped Tensor Core prefill by default (`RUNNER_CUDA_TC=0` or `--gpu-route
  reference` restores the reference eager route); `RUNNER_QWEN4_Q2_HOST_ROUTE=1`
  forces host-computed router top-k indices for `Q2_K` expert layers.
- **What a record says about the tensor cores (R3.39.2).**
  - **The route detail's `tc=` token** names the route: `taken` where the default takes the tensor cores for one of
    the model's weight matrices, `off` where it does not, and `forced` under `RUNNER_CUDA_TC` (`moe-tc` for the MoE
    families).
  - **`profile.route.tc_types`** lists the weight types whose products the route takes on them. It is the policy fixed
    by the binary, the model and the switches, not a dispatch count, so a prefix-cache hit does not change it.
  - **`--verify` holds a replay to both.** A record written before R3.39.2 said `tc=promoted` for the mode, whatever
    ran, and has no `tc_types`. For such a record the token is read as not recorded, and the verdict says so; every
    other token still has to match.
- **MoE prefill by expert.** A prompt tile of more than 8 columns that
  averages at least four tokens an expert groups its (token, expert) pairs
  by expert (`k_moe_place`) and runs each expert's columns through the
  width-classed twins of the kernel the fused path uses for that weight
  (an expert slice: `k_moe_mv_<type>`'s body; gemma-4's dense shared MLP:
  the batch-1 dispatch), then `k_moe_sum_tile` adds each token's outputs in
  router order. On by default for gemma4 and gpt-oss, where it measured
  faster; `RUNNER_MOE_TWIN=1|0` overrides. Obligation: byte-identical to
  the per-token fused path. Gate: `GPU_ID_MOE_TWIN=1 ./test-gpu-identity`
  (launch count required), `make test-cuda-moe-twin`.
- **MoE hot-expert bank (`RUNNER_MOE_HOT`, opt-in with `--cpu-moe`, R3.30 / R3.34).**
  Holds trace-selected host-layer experts in a device hot bank, running those
  experts on the device and the remaining experts on the host, then summing the
  mixed layer on the device in router order. Gain: warm decode 1.52x
  `--cpu-moe auto` (40.69 against 26.75 tok/s, medians of three interleaved
  rounds) on Mellum2.1-12B-A2.5B-Thinking Q8_0 on an 8 GB sm_86 GPU with 768
  slots (2026-11-04, [report](compat-reports/r3.30-moe-hot-placement-2026-11-04/README.md);
  the earlier 1.96x figure was a fresh-process reading). Cost: tolerance-class
  mixed-layer sum (neither full-GPU nor full-CPU bytes, within `gpu-identity`
  tolerance), fitted to one routing trace, and limited to plain top-k SiLU
  expert FFNs (at most 256 experts a layer). Gate: `tests/test_moe_hot.py`.
- **Graph replay.** One-token decode with full offload replays a captured
  graph of the same launches, qwen35's Gated DeltaNet steps included since
  2026-10-21 and with routed experts fused on the device (qwen35moe) since
  R6.68.25a (`RUNNER_CUDA_GRAPH_RECUR=0` keeps that family eager).
  `RUNNER_CUDA_GRAPH_OFF=1` runs them eagerly, to separate a kernel from the
  graph path. See [buffer lifetimes](buffer-lifetimes.md)
  for when capture is refused. Gate: the CUDA gates run with
  `RUNNER_REQUIRE_GRAPH_CAPTURE=1`, under which a capture that fails is an
  error rather than a fallback to plain launches.
- **Training primitives.** `gpu_mvcanon` (the forward matvec in the canonical
  order, F32, F16, Q8_0, Q4_0, Q4_K, Q5_K and Q6_K) is bit-exact to the host.
  The training context's `k_tmvt_*` (the transposed product, every weight
  type) is the CPU trainer's chain bit for bit, and its `k_tmm_*` (the
  forward product behind `--train-gpu`) is batch-invariant: a column's value
  does not depend on the columns beside it. Gates: `test-mvcanon`,
  `test-mvt`, `test-train-gpu`, the device-mode `test-lora-grad` runs.
- **KV cache formats.** q8 KV is tolerance-gated (`./test-kv-tol`); fp4 KV is
  held to the host codec (`test-kv-fp4`, `make test-cuda-kv-fp4`).

## Metal: `enc_mv_n`, then `enc_mv_cols`, in `src/metal.m`

| Route | Taken when | Obligation | Gate |
| --- | --- | --- | --- |
| identity matvec, multi-column | 2 to 16 columns | bit-exact to that many single-column dispatches | `test-batch-identity` |
| decode microbatch on the GEMM tiles (`enc_mb_mv`) | `RUNNER_METAL_BATCH_TILES=1` (opt-in), 6 to 8 microbatch columns, the simdgroup GEMM takes the weight (else the identity matvec) | tolerance; a slot's logits are not its solo decode's; D1 rows on K2-Horizon-1B: mean KL 1.006x (Q8_0) and 0.9996x (Q4_K_M) of the identity route's, not distinguishable; aggregate decode +20% / +40% at 8 slots on an Apple M1, slower below 6; named `micro=tiles` in the route detail. On SmolLM2-1.7B at 8 slots on an Apple M1 (2026-11-15) the Q4_K_M is slower, 45.2 to 42.5 tok/s (0.941x; no fidelity pass run), and the Q8_0 rises from 34.5 to 46.8 tok/s (1.356x). Against the publisher's float32 model (1,500 positions at stride 1 in the first 1,510 tokens) the Q8_0 reads mean KLD 0.00454 [0.00408, 0.00501] on the tiles against 0.00460 [0.00414, 0.00505] on the identity route, paired difference -0.000054 [-0.000131, +0.000023]: both pass, and the tiles are not further. So the gain depends on the weight type and width: K2-Horizon-1B's +40% on Q4_K_M does not carry. A slot's tokens depend on the schedule, which steps ran the tiles (6 or more slots decoding at once), and that varies run to run with timing; the receipt records it (`profile.route.micro_steps`). Given the schedule, a column's tiled result does not depend on what the other columns hold: R3.72's placement read on SmolLM2-1.7B Q8_0 found the same bytes at widths 6 to 8, in columns 0, 3 and 7, with the other columns on other texts at other positions (in R3.61, 2 of 8 slots wrote different text between the arms: two runs, two schedules). One family, one machine; the route stays opt-in | `tests/test_metal_batch_tiles.py` (0 flips against solo, the tiles ran, the 6-column threshold); D1 rows from `RUNNER_SCORE_MICRO=8` score files |
| simdgroup GEMM (`k_mm_*`) | more than one column, `RUNNER_METAL_MM` not `0` (promoted), `n_in` a whole number of k-steps and of superblocks | tolerance; activations staged scaled by the column maximum | `./test-tc-tol MODEL.gguf`, `make test-tc-overflow` on Darwin |
| identity matvec (`k_mv`) | otherwise | token-identical to the CPU scalar route | `test-gpu-identity`, `make test-metal-kquant` and the other `test-metal-*` text gates |
| fast decode matvec (`k_mvf_*`: Q4_0, Q8_0; Q4_K runs `k_mvg_q4_K` since R3.28.2, its microbatch columns walking the one-column arithmetic, `k_mvf_q4_K` under `RUNNER_METAL_MVG=0`) | decode columns (one token, or the microbatch's slots), kernel present; Q4_K by default on dense models since 2026-10-23 for inputs at least 2048 wide (R3.28.1: the fast kernel was 15% slower at 1536; narrower inputs keep identity; route detail `mv=mvg-q4_K>=2048+q6_K>=1536|rows>=32768`; MoE models keep identity: their D1 rows do not exist), every type under `RUNNER_METAL_MV=1`, none under `=0` | tolerance; Q4_K promoted on D1 rows (mean KL 0.9993x / 0.9998x, decode +11-13% on the Llama 1B / 3B files), Q4_0 / Q8_0 neutral when measured and opt-in; never on prefill; each column is the one-column kernel's bits, so microbatch and verify rows equal solo decode | `./test-mv-tol MODEL.gguf`; `test-batch-identity` and `test-spec-identity` on `test-q4k.gguf` in `make test` |
| narrow-slice Q6_K matvec (`k_mvg_q6_K`, R3.28.3) | decode columns of a dense model's Q6_K tensor whose input is at least 1536 wide, or that has 32,768 rows or more (a tied output head, R3.42) (every one under `RUNNER_METAL_MV=1`), not under `RUNNER_METAL_MVG=0` or `RUNNER_METAL_MV=0`; route detail `mv=mvg-q4_K>=2048+q6_K>=1536|rows>=32768` | tolerance (a different summation order from `k_mv_q6_K`); each microbatch column runs the one-column arithmetic | `./test-mv-tol MODEL.gguf`; `test-batch-identity` and `test-spec-identity` on `test-q6k.gguf` in `make test`; its float32-reference row in R3.28.3 |
| two-row identity matvec (`k_mv2_q6_K`) | one column, a Q6_K tensor, not the fast route, `RUNNER_METAL_MV2` not `0`, the load-time self-test passed | bit-exact to `k_mv_q6_K` (admitted at load, see "Twin admission at load" below) | the load-time twin admission; the identity and `test-metal-*` gates through the default route |

**Twin admission at load (R6.160).** Four identity matvecs are rewrites
("twins") of a simpler kernel and serve only where they give its bits on this
device: `k_mvfc_q4_K` (of `k_mvf_q4_K`), `k_mvc_q8_0` and `k_mvc_q6_K` (of
`k_mv_q8_0` and `k_mv_q6_K`, the multi-column identity route above) and
`k_mv2_q6_K` (of `k_mv_q6_K`). Each is admitted twice, once per process:

- **A synthetic probe** when the pipelines are made: pseudo-random blocks plus
  fixed boundary rows (the lowest and highest codes, int8's -128 and 127, the
  zero block, the largest finite and the smallest subnormal fp16 scale), 13
  columns, bias off and on.
- **A probe at every shape the loaded model has of the twin's type**, after
  the weights are placed: one real tensor of each shape, every row, the served
  column tile plus one column (one column for `k_mv2_q6_K`), bias off and on,
  against the base kernel walking the same columns, which is what serves when
  the twin is refused; that walk's last column is itself checked against a
  one-column dispatch of the base kernel at the same shape. A tensor not on
  the device (a split) gives no verdict, and the next tensor of its shape is
  probed instead. The synthetic probe alone stopped at 37 rows, and a test
  build of a twin wrong only past row 37 would have been admitted.

Any differing bit refuses the twin. One stderr line names the twin, the base
kernel and the shape, and the base kernel serves with the same bits, so the
route detail and hash do not move. A probe that cannot run (a buffer, a
command buffer) says so in its own line and refuses too. When the base
kernel's column walk does not give one column its one-column bits at a shape,
the twin is refused, the line says the walk that serves instead is not proven
there, the device route still serves (on that walk), and `./test-mv-tol` fails
on the refusal. `./test-mv-tol` fails
on any refusal (`gpu_twin_refusals()`), and `tests/test_metal_twin_refuse.py`
forces one through the test seam `RUNNER_TEST_TWIN_REFUSE=<twin>` and holds
the logits equal to the unforced run's, bit for bit. The shape probe reads each distinct shape's tensor a
few times: on an Apple M1, warm loads took about 0.25 s longer on
SmolLM2-1.7B Q4_K_M and 0.8 s longer on Qwen3-4B Q4_K_M, most of it the Q6_K
output head.

Around the matvec:

- **Decode attention.** The cooperative KV read is the default and is
  tolerance-gated (`./test-attn-tol MODEL.gguf`); `RUNNER_METAL_ATTN_COOP=0`
  pins the byte-identical kernel. The grouped-query chunk kernel is
  bit-exact to the cooperative chunk kernel (`RUNNER_METAL_ATTN_GQA=0`), and
  the prefill tile kernel is bit-exact to the one-column kernel
  (`RUNNER_METAL_ATTN_TILE=0`). The tile takes heads up to 512 wide on
  gemma-4's E-series (R3.6.3.2, route detail `attn_wide=on`), the family
  CUDA's wide kernel defaults to; `RUNNER_METAL_ATTN_TILE_WIDE=0` keeps the
  one-column kernel for heads wider than 256, `=1` takes the tile on any
  model. Its obligation is unchanged (bit-exact), gated by
  `tests/test_metal_attn_tile.py` at 512-wide heads.
- **Decode fusion.** `RUNNER_METAL_FUSE` (default on) folds rope and KV store,
  residual and norm, the MoE gate and up projections, and the attention
  front into single dispatches, each bit-exact to the unfused chain. Gate:
  `make test-metal-fuse`.
- **MoE prefill.** Grouped MMA (`RUNNER_METAL_MOE_MM`, default on) answers to
  the fidelity bar (margin-qualified top-1 at least 97% and mean KLD at most
  0.05) through `test-moe-mm-ab` in `make test`; `=0` restores the
  slot-major matvec that byte gates pin.
- **Weight wraps.** A file above the per-buffer limit is wrapped in several
  buffers cut on tensor boundaries, bit-exact to one wrap (`make
  test-metal-multibuf`).
- **KV cache formats.** `make test-metal-kv-q8` and `make test-metal-kv-fp4`.

## Adding a kernel

Put a new kernel at the decision point for its backend, keyed by facts that
point already reads, with no new conditional in model logic and no indirect
call in an inner loop. Give it one of the three obligations and a gate
before it can be selected, keep it off by default until the gate and a
measured gain both pass, and give it a switch that restores the route it
replaces. Training recomputes through the inference primitives, so a new
route must not change what the backward pass differentiates. `RUNNER_DEBUG_ROUTE=1`
and the `route` object of `--bench-json` report the route a forward took
([performance](performance.md)).

A tolerance route becomes a default only when it is no further from the
publisher's float32 model than the route it replaces: 2,000 positions, mean
KL within 1.01x, paired Wilcoxon and McNemar on the margin-qualified chosen
token not worse at p < 0.05, on rows of the families it reaches. The rule
holds as written for mixture-of-experts families too, where a handful of
positions at which the expert routing flips can decide the mean either way;
a MoE route that cannot pass stays opt-in.

A change that only reorders float32 sums (the same terms at the same
precision, such as the CPU K-quant dots keeping one accumulator per row in
1.5.0) is judged across files, not per file: it passes when no file moves
mean KL by more than 0.1%, none changes a margin-qualified chosen token,
and the paired verdicts have no consistent direction across the files
measured. At 2,000 positions the Wilcoxon test resolves such a reordering's
file-specific drift, which is not a fidelity change; for that change it read
closer on one file, further on one and level on two
([golden pass on 1.5.0](golden-pass-2026-10-22.md)). Those readings were solo
scores, which run only the single-column dots; on the batched route, where
AVX2's multi-column form runs, it reads level on Qwen3-4B Q4_K_M (mean KL
equal to six digits, Wilcoxon p 0.65;
[the chunked row](compat-reports/cpu-kquant-one-accumulator-chunked-2026-10-31/README.md)).
