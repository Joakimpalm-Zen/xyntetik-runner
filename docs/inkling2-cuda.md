# Inkling 2 Mini on CUDA

The fast text route runs on CUDA by default under `--gpu auto` whenever a CUDA
build and usable GPU are present. Set `RUNNER_INKLING2_CUDA=0` or `--gpu off`
to keep the fast route on the CPU (`RUNNER_INKLING2_ROUTE=reference` always
runs on the CPU). When `--kv` was not explicitly specified on the command line,
Runner automatically selects `--kv q8` at `-c 32768` (`-c 32k`) and above — and
at shorter contexts (`-c < 32768`) whenever `f32` K/V would spill expert stacks
off the GPU while `q8` K/V keeps every weight and the resident decode step in
VRAM — so 12–15 GB selective files stay 100% device-resident on 16 GB cards
from `-c 4k` through `-c 1m` without extra flags. This inference route has no
speculative decoding or shared prefix cache for `inkling2_loop`; companion
`--mmproj` (`inkling2v`) vision encoders and Vision LoRA adapters run alongside
it on CPU and CUDA.

## Placement and execution

The loader uploads supported stored matrices and expert stacks, with their
per-expert factors. Server slots share one device weight copy and keep their
own caches and histories. The fit counts every slot before placement: it
tries every weight on the device, then the ladder, then every expert stack on
the host (as `--cpu-moe`), then CPU with a reason.

**The ladder (R4.48.59): it gives up the least.** When every weight on the
device does not fit, the expert stacks go to the host one at a time, in a
fixed order, until the rest fits:
- the stacks outside the loop (read once a token) before those in it (read
  once a pass); the loop's layers come from the file's header;
- then the larger first, then the later layer, gate_up before down.

It leaves at least one stack and never brings one back after an overshoot.
Every stack on the host (`--cpu-moe`'s placement) comes only when every stack
would have to go. A placement with a stack on the host runs no resident step
or prompt, and its fit counts neither. `--info fit`'s `ladder` line and the
load line say how many stacks went, how many bytes short every weight on the
device was, and that a smaller `-c` or `-b` freeing as much puts every weight
on the device. On a 16 GB card at its named 96K context, a 96K community file
keeps 46 of its 48 stacks on the device this way, where it used to keep 1 GB
of weights.

`--cpu-moe` keeps the expert stacks on the host. Unsupported device weight
types also keep their products on the host. Check the load's placement note;
setting the switch does not guarantee a file fits.

`--info fit` on a CUDA host places the file as its load would (`RUNNER_INKLING2_CUDA=0`
or `--gpu off` inspects the CPU plan).
It binds the device, reserves the buffers and reads the free memory, and
uploads nothing. Every buffer the route uses is reserved at load, at the chunk
`-b` (the products', experts', router's, attention's, block's and the loop
message step's), so a forward allocates nothing and the fit counts all of it.
It prints the weights, buffers, small tensors, every slot's
K/V rings and histories, the memory kept free (256 MiB on Linux, 512 MiB on
Windows), and a `non-weight` line in exact
bytes. The `dev logits` line reports the stored attention-logit reservation
separately from `dev buffers`. It gives the number of queries held at the
configured context length. The load log gives the same query count and bytes.
The fit chooses this buffer after fitting the weights and resident prompt
program, capping the single-query stored-logit floor at `16 MiB` (`4,096` rows
at `1,048,576` tokens) and mapping global full-attention rings into pinned
zero-copy host memory when device VRAM holds every weight and sliding-window
ring. Split placements keep the legacy floor.
The verdict is `FITS`, `FITS WITH --kv q8` or `DOES NOT FIT`.
`--reserve vram=P` and the OS video-memory budget (WDDM on Windows) cap the fit through
the same device budget function the generic CUDA loader uses (`gpu_device_budget` /
`model_gpu_budget_plan`). Under `--reserve vram=P`, the free figure is at most `P` percent
of the device's total less the buffers it reserved, so everything it counts stays within
it. Where the OS publishes a video-memory budget, the fit bounds the driver's free figure
at `os_budget - os_usage`, prints `dev os budget` in `--info fit`, and notes on the load
line when the OS budget bound. `plans.device.placement.budget_bytes` in `--info fit --format json`
reports the effective budget the fit used.

`--kv q8` stores q8 rings on the device too (`k_ink2_attn_q8`,
`k_ink2_attn_logits_q8`, `k_ink2_kv_store_q8`), written with the host's own
quantizer arithmetic and read back exactly. `make test-inkling2-cuda` holds
them to the CPU's q8 cache, teacher-forced, within three times the CPU's own
reassociation floor; token identity is never claimed. Each slot's sliding
rings share one allocation per side.

The Q8_K_XL and Q4_K_XL files each passed the pinned CUDA chat smoke on
`linux-x86_64-cuda` at `299cba11` (2026-11-25), on an sm_120 GPU (a 24 GB MIG
slice). The release-recipe build ran under `taskset -c 0-15`; each recorded
command retains the manifest's CUDA opt-in. The available
`windows-x86_64-cuda` recording device has 12 GB of device memory and cannot
hold either file. Its generated-fixture CUDA gate passes, but these two
real-file marks apply to Linux only.

On the non-resident path, CUDA runs the supported products, attention blocks
and their K/V rings, expert bodies and loop message gates. A dense product runs
on the device in F32, BF16, Q8_0, NVFP4, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q4_K, Q5_K and Q6_K. Q8_0,
IQ4_XS and the K rungs take the house's decode GEMV (`k_gemv_*`) at one column and
its width-classed twins in a prompt (every column the GEMV's bits). An expert
stack runs on the device in F32, BF16, Q8_0, NVFP4, IQ3_XXS, IQ3_S, IQ4_NL
and IQ4_XS, with per-expert factors in all of them but F32, BF16 and Q8_0. A
tensor of
any other type, and an expert stack of a dense-only type, stays on the host,
and its products run on the CPU; `--info fit` then gives the device's share of
the product weight bytes and names the tensors left on the host and their
types. The router runs
on the device for multiple positions, on the host for one. The host gathers
embeddings, orchestrates the loop and block states, and runs input norms,
post convolutions and residual work. Fixed `--lora` and per-request
`--adapter` attention updates (`attn_q`, `attn_k`, `attn_v`, `attn_output`) run
directly on the CUDA device via `k_ink2_lora_a` and `k_ink2_lora_b` in exact
host-chain float32 order (0-ULP byte-identical to host evaluation when base
views match; `--score` reports `lora=dev:N,host:M,pairs:P,bytes:B` in
`backend_detail`), falling back per projection to the host only if a base view
stays on the host or device adapter staging cannot be allocated. An active
adapter uses the per-op device decode path rather than the resident decode step.

CUDA decode runs the resident decode step (+ CUDA Graph capture) by default whenever
every view runs on the device (`step=on`), charging its small tensors and scratch in `--info fit`.
`RUNNER_INKLING2_CUDA_TEST_STEP=0` selects the per-op decode route (`step=off`).
On the resident decode step, an eligible single-position forward runs
the whole decode step on the device: all 48 layer applications, block-state reads, message gates,
norms, attention, post convolutions, routing, experts, final read, head and
softcap. Only the embedding row and position go up and the logits row comes
back: three transfers a step, none inside the layer loop. Diagnostic
per-application outputs and expert-selection observers use the
non-resident path. Histories are synchronized when execution switches paths.
The resident decode step supports all device-runnable expert stack formats
(including NVFP4, BF16, F32, Q8_0, Q4_K, Q5_0, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS).
A prompt chunk of two or more positions runs the same program at T
positions (the resident prompt, R4.48.47 stage A): the embedding rows and the
positions go up, the wanted logits rows come back, and nothing moves to or
from the host inside the layer loop. Its program is fitted after the weights
(the widest that fits beside every weight: the chunk's width, then halved down
to 64), else the prompt keeps the non-resident path; `--info fit`'s
`dev prompt` line and the load line name the width. Its rows are the
non-resident path's bit for bit ([kernel routes](kernel-routes.md)).
A failed device operation refuses that forward and later forwards on the
instance; it does not silently produce CPU rows. The run says so: the CLI
names the failed forward and exits 1, and the server answers HTTP 500 with
code `device_failed` (under the prompt) or ends the turn with
`finish_reason: "error"` and `finish_detail: "device_failed"` (during
generation), never a context overflow and never out of memory. With
`--parallel`, the other slots' requests go on
(`tests/test_inkling2_device_fail.py`, `tests/test_inkling2_fast.c` (o)).

The CPU fast route retains its scalar `ink2_swiglu`, as on main. CUDA uses
its own `tanhf`/`expf` and reduction orders; CUDA versus CPU logits are not
claimed byte-identical. The resident step is held byte for byte to the
non-resident CUDA route across prefill, decode, chunk transitions and
concurrent slots. That equivalence is separate from the publisher's CPU
fidelity measurements in the [file roster](model-support.md#inkling-2-mini-ud-q8_k_xl).

## Real-file resident-step window

Measured on an sm_120 GPU (a 24 GB MIG slice), on this exact file:

- Repository: `unsloth/Inkling-2-Mini-GGUF`.
- Revision: `45fd08764f2b0bf16b03a5483a80e5c7aaec8772`.
- Path: `Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file`.
- Size: 22,867,452,896 bytes.
- SHA256: `2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68`.

The window at `be4e210a` used ten rotated rounds per column. Every column
applied `-falign-functions=64 -falign-loops=64` to the Inkling objects,
verified on the compile lines. The shipped flags are unchanged. Host load
ranged from 14.55 to 49.32; residency never refused a run. The rule stated
before measuring was decode at least 1.05x and prefill not lower.

| tok/s | Resident step, `be4e210a` | Baseline `37b140a7` | Baseline `08d20c62` |
|---|---:|---:|---:|
| Decode | 23.269 | 21.308 | 21.307 |
| Prefill | 77.741 | 77.554 | 77.477 |

Decode is 1.092x against each baseline. Prefill is not lower and is equal
within noise: its differences' intervals are `[-0.067, +0.429]` and
`[-0.009, +0.590]` tok/s. This is not a faster-prefill claim. The earlier
unaligned prefill gap was traced to host code layout (R4.48.9.4): device
work was identical, and aligning all columns alike removed the gap. These
figures describe one file and one aligned measurement build, not every GPU
or a guarantee about another build's layout. Q4_K_XL was a separate ladder
smoke, not the timed file.

## Gates and scope

At `1fb25712`, `make test-inkling2-cuda` passed 284 of 284 checks on Linux
sm_120 and Windows sm_120; Windows passed both STRICT and release-recipe
builds. Earlier 244- and 262-check results are smaller versions of the
suite, not skips at this head. The gate covers the stored types and expert
factors, float64 product anchors, CPU/CUDA tolerances, resident/non-resident
identity, transfer counts, slot ownership and injected failure refusals.

On the rebased head `1fb25712`, a CUDA build reading the CPU fast route
reproduces R4.48.24 run 3's read: the four fast rows are byte-identical, the
100 run-3 answer captures are equal on their deterministic fields (wall time and
the signed receipt excluded), and the 16-thread decode reads 0.986x
llama.cpp `56eea9e4`'s (12.05 against 12.217 tok/s), against the 0.5x bar.

Compute Sanitizer at the same head was filtered to `k_ink2_rms_rows`,
`k_ink2_msg_norm` and `k_ink2_depth_attn_ix`. A positive control first proved
the filters/instrument. Racecheck found zero hazards, errors and warnings;
synccheck found zero errors. All 284 suite checks passed under each. This
is scoped to those three changed kernels, not an unfiltered whole-backend
sanitizer claim.

The rebase preserves main's caller-sized attention scratch, atomic error
status, success-only output projection, scratch routing tables and scalar
SwiGLU. The relative-probe allocation-failure regression was reproduced
without CUDA and fixed: the host slot takes its projected K/V chunk, advances
`n_past`, leaves output untouched and returns `INK2_BAD_INPUT`; the next
chunk can continue. The final replay onto `b670e732` has 39 identical patches.

These fixture/kernel checks and speed measurements do not create a backend
validation mark. Each [support-roster](model-support.md#overview) cell comes
from that exact file's pinned chat smoke and comparison on its named device
class. The smoke manifest declares `RUNNER_INKLING2_CUDA=1` for the CUDA
backend; the pin settings and recorded command preserve that opt-in.

## Test-only controls

These seams belong to `make test-inkling2-cuda`; they are not operator
settings. They are unset in a normal run. The gate uses each control to
prove that a missing factor, declined path or device failure is detected.

| Environment variable | Test effect |
|---|---|
| `RUNNER_INKLING2_CUDA_TEST_NO_FACTOR=1` | Omit the expert factors, the fidelity control. |
| `RUNNER_INKLING2_CUDA_TEST_FREE` | Cap the fit's reported free device memory in bytes. |
| `RUNNER_INKLING2_CUDA_TEST_HOST_VIEWS` | A comma list of tensor-name fragments (`.mlp.experts.` for every expert stack): the placement holds each view whose name contains one on the host, as a view with no device product. The tests' host-only cases use it, so they do not depend on which types the device runs. |
| `RUNNER_INKLING2_TEST_KV_RT=1` | CPU routes: float32 rows holding each row's q8 round trip, the q8 cache's bit-for-bit reference. |
| `RUNNER_INKLING2_CUDA_TEST_PUT_FAIL` | Fail the indexed upload; check rollback and CPU fallback. |
| `RUNNER_INKLING2_CUDA_TEST_LIN_FAIL` | Fail the indexed device product; check forward refusal. |
| `RUNNER_INKLING2_CUDA_TEST_EXP_FAIL` | Fail the indexed expert-body call (a resident prompt call runs one an application and fails when it holds the index). |
| `RUNNER_INKLING2_CUDA_TEST_ATTN_FAIL` | Fail the indexed attention-core call. |
| `RUNNER_INKLING2_CUDA_TEST_MSG_FAIL` | Fail the indexed message-step call. |
| `RUNNER_INKLING2_CUDA_TEST_STEP_FAIL` | Fail the indexed resident-step attempt. |
| `RUNNER_INKLING2_CUDA_TEST_ODD_IQ4NL=1` | Put each IQ4_NL tensor's device rows one byte off an even address: the load leaves those views on the host, says so once, and runs them there (`tests/test_inkling2_iq4nl_align.py`). |
| `RUNNER_INKLING2_CUDA_TEST_ALLOC_FAIL` | From the process's first forward on (every instance has loaded by then), `1` refuses every device allocation the route asks for, as a driver with no memory left would; `2` refuses every buffer check as such an allocation too. Each refusal is said on stderr (`tests/test_inkling2_kept.py`). |
| `RUNNER_INKLING2_TEST_FWD_FAIL` | Refuse an instance's indexed forward (from 0) on any route, CPU too, as an allocation failure would: not a device failure, so no surface may report one (`tests/test_inkling2_device_fail.py`, `tests/test_inkling2_fast.c` (o)). |
| `RUNNER_INKLING2_CUDA_TEST_NO_EXP=1` | Keep the per-product expert-body path. |
| `RUNNER_INKLING2_CUDA_TEST_NO_ATTN=1` | Keep the attention core and rings on the host. |
| `RUNNER_INKLING2_CUDA_TEST_NO_BLOCK=1` | Keep host attention glue with the device core. |
| `RUNNER_INKLING2_CUDA_TEST_NO_MSG=1` | Keep the message-step host path. |
| `RUNNER_INKLING2_CUDA_TEST_NO_ROUTER=1` | Keep the non-resident router on the host. |
| `RUNNER_INKLING2_CUDA_TEST_STEP=0` | Select per-op decode (`step=off`); default (unset or `1`) runs the resident decode step when placement permits it. |
| `RUNNER_INKLING2_CUDA_TEST_NO_STEP` | Legacy alias (`=1`) for `RUNNER_INKLING2_CUDA_TEST_STEP=0`; prints a note once. |
| `RUNNER_INKLING2_CUDA_TEST_NO_ATTN_TILE=1` | Keep the attention logits' per-key kernels at T > 1 instead of the query tiles (the tiles' bits are the per-key kernels'). |
| `RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE=1` | Keep the per-(query, head) attention pair at one query (decode) instead of the core by K/V head (the latter's bits are the pair's). |
| `RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV=1` | Keep the non-resident prompt rather than the resident prompt (independent of `TEST_STEP`). |
| `RUNNER_INKLING2_CUDA_TEST_LOGITS_G` | Retired. The prompt's attention stores no logits at two or more queries, and the stored logits are the one-query floor. Setting it prints a note once. |
| `RUNNER_INKLING2_CUDA_TEST_DENSE_COUNTS=1` | Print per-op singleton application and dense launch counts at teardown. |
| `RUNNER_INKLING2_CUDA_TEST_PROMPT_T` | Cap the resident prompt's program width (at least 4), so a chunk runs in pieces. |
| `RUNNER_INKLING2_CUDA_TEST_PROMPT_HEAD_COLS` | The columns a piece of a keep-all prompt's head (default 16), to show the rows do not depend on it. |
| `RUNNER_INKLING2_CUDA_TEST_PROMPT_POISON=1` | Overwrite the scratch the resident prompt's rows alias when its core returns, to show no row is live across that core. |
| `RUNNER_INKLING2_CUDA_TEST_PLACEMENT` | A file: the views the instance holds on the device, one a line, so placements compare by tensor list. |
| `RUNNER_INKLING2_CUDA_TEST_DEVFORM` | `1` passes private device buffers to the cores; `2`, `3` and `4` additionally make a required attention, expert or message buffer appear short, to check refusal. |
| `RUNNER_INKLING2_CUDA_TEST_FREE` | Cap the free device memory the fit reads (bytes); forces ladder / `--cpu-moe` / CPU fallback paths. |
| `RUNNER_TEST_GPU_OS_BUDGET` | Inject an OS video-memory budget and usage (`<budget_bytes>[,<usage_bytes>]`) into the shared CUDA budget function (stands in where the OS publishes none; only lowers a real OS budget; names itself on stderr). |
| `RUNNER_INKLING2_CUDA_TEST_DUP_IDX=1` | Repeat a scatter-list position, to check that the call refuses it. |
