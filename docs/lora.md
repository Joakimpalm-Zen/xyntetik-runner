# LoRA adapters in Runner: the complete guide

A LoRA adapter is a small set of extra weights that teaches an existing model
a new habit, such as a tool-call format, a house style or a domain's vocabulary,
without rewriting the model. Runner trains adapters, serves them, merges them,
signs them and traces where they came from, all with the one binary that runs
the model.

What makes Runner's approach different is that it trains the adapter
**through the quantized GGUF file you serve**, a 4-bit or 8-bit file, with no
16-bit training copy, no Python framework and no conversion afterwards. The
forward pass that trains is the forward pass that serves. Training is
deterministic: the same data, seed, configuration and build write the same
adapter file, byte for byte, and every adapter is written beside a record of
exactly what made it.

This page explains every adapter feature, in the order you meet them. The
command-line reference is in the [manual](../MANUAL.md#command-line-reference);
the design, numerical contracts and gates are in
[adaptation-engine.md](adaptation-engine.md).

## Contents

- [Every feature at a glance](#every-feature-at-a-glance)
- [What it is for, and what it costs](#what-it-is-for-and-what-it-costs)
- [1. Check that a model can take an adapter](#1-check-that-a-model-can-take-an-adapter)
- [2. Prepare the training data](#2-prepare-the-training-data)
- [3. Train](#3-train)
- [4. Continue, checkpoint and resume](#4-continue-checkpoint-and-resume)
- [5. Preference training (DPO)](#5-preference-training-dpo)
- [6. Distillation toward a parent model](#6-distillation-toward-a-parent-model)
- [7. Reinforcement fine-tuning (GRPO-lite)](#7-reinforcement-fine-tuning-grpo-lite)
- [8. Evaluate an adapter](#8-evaluate-an-adapter)
- [9. Serve one adapter](#9-serve-one-adapter)
- [10. Serve many adapters, chosen per request](#10-serve-many-adapters-chosen-per-request)
- [11. Merge an adapter into a standalone file](#11-merge-an-adapter-into-a-standalone-file)
- [12. Records, signatures and lineage](#12-records-signatures-and-lineage)
- [13. Receipts and replay with an adapter](#13-receipts-and-replay-with-an-adapter)
- [14. Working with other tools](#14-working-with-other-tools)
- [15. What the trainer covers, and what it refuses](#15-what-the-trainer-covers-and-what-it-refuses)
- [16. Determinism, and where it stops](#16-determinism-and-where-it-stops)
- [17. Measured results](#17-measured-results)
- [18. Reference](#18-reference)

## Every feature at a glance

| Feature | What it does for you | How |
| --- | --- | --- |
| Admission check | Says whether this model can serve and train an adapter, and why not | `--info adapter` |
| Train from text | Fits an adapter to a plain-text corpus | `runner train corpus.txt` |
| Train from prompt and completion pairs | Learns the completions only; the prompt is context | `runner train data.jsonl` |
| Multimodal & Vision LoRA | Trains text (`blk.*`), vision tower (`v.blk.*`) and projector (`mm.*`) together on image+text JSONL rows across all 4 VLM families | `runner train vlm.jsonl -m model.gguf --mmproj mmproj.gguf [--vision-lora all\|projector\|off]` |
| Weighted examples | Weights each example, negative weights included | `"weight"` on a line |
| Train on token ids | Trains on exact token ids, with no re-tokenization | `"prompt_tokens"`, `"completion_tokens"` |
| Teach the model to stop | Adds the end-of-turn token as a target | `--eot`, `"end_of_turn"` |
| Memorization warnings | Warns before the first step when the data is likely to be memorized | automatic |
| Checkpoints | Writes the adapter every N steps | `--save-every N` |
| Continue an adapter | Trains an existing adapter further, and records which one | `runner train` with `--lora` |
| CUDA training assist | Runs the backward's largest products on an NVIDIA GPU, same bytes | `RUNNER_TRAIN_GPU=1` |
| GPU training | Runs supported weight products on CUDA or Metal and records the device split | `--train-gpu` |
| Trainer logprobs | Reports the logprob of every target token each step trains on | `--logprobs FILE` |
| Preference training | DPO from chosen and rejected answers, with no second model copy | `runner train --dpo`, `--dpo-beta` |
| Distillation | Fits the adapter to a teacher's distributions instead of a text, to bring a quantized file back toward its parent | `--teacher`, `scripts/kd-teacher.py` |
| Reinforcement loop | Samples, scores and trains in rounds, checking that sampler and trainer agree bit for bit | `scripts/train-grpo-lite.py` |
| Evaluate | Teacher-forced logprobs, perplexity and top-1 rate, with or without the adapter | `--score` |
| Serve one adapter | Applies the adapter on the CPU, CUDA or Metal | `--lora`, `--lora-scale` |
| Serve many adapters | Picks an adapter per request by model name | `--adapter NAME=PATH` |
| Merge | Folds the adapter into a standalone GGUF, and refuses a merge that would erase it | `--merge-lora`, `--quant`, `--merge-allow-erased` |
| Provenance records | Records the base, data, starting adapter, settings and build of every run | `.train.json`, `.merge.json` |
| Sign records | Signs a training or merge record in place | `--sign-key` |
| Sign adapter files | Signs an adapter file and requires the signature at load | `runner attest sign-model`, `--lora-sig`, `--require-signed-model` |
| Lineage | Walks an adapter's history back to the base and data | `runner attest lineage` |
| Receipts and replay | Records which adapter answered, and replays the answer exactly | `--record`, `--record`, `--verify` |
| llama.cpp interop | Loads llama.cpp-format adapters, and writes adapters llama.cpp loads | GGUF adapter format |

## What it is for, and what it costs

Adapters suit small, targeted datasets: a tool habit, a format, a house style,
on the order of hundreds of examples and hundreds of steps. This is not an
instrument for pretraining or for large corpora.

Training runs one example per step. The default is CPU. Use `--train-gpu`
to offload weight products to CUDA or Metal. A step takes about 15 s for a 4B model
on 12 threads of a many-core CPU host, and about ten seconds for a 7B on a
consumer GPU with `--train-gpu` (Qwen2.5-7B Q4_K_M on an RTX 3070: 9.4 s per
step against 90 s for the CPU trainer on the same 4 threads). The published Qwen3-4B
adapter took 316 steps.
Budget hours, not minutes, and expect a Python training stack on a GPU to be
faster per step. What Runner gives for that cost is one numerical path and an
artifact you can audit.

## 1. Check that a model can take an adapter

```sh
./runner -m model.gguf --info adapter
```

```json
{"architecture":"llama",
 "adapter_serving":{"supported":true,"reason":null,"device_kernels":"metal"},
 "training":{"supported":true,"reason":null,"host":"cpu"}}
```

Inference, adapter serving and training are three separate admission lists.
`--info adapter` reads the last two without running either. When something is
not supported, `reason` is the exact sentence the real operation would refuse
with. `device_kernels` names the GPU backend that applies the adapter on its
own blocks (`cuda` or `metal`), and is `null` when serving the adapter means
the CPU (`--gpu off`). Training is always hosted on the CPU.

## 2. Prepare the training data

`runner train` reads three kinds of input. The file extension decides: a `.jsonl`
file is read line by line, anything else as plain text. Either way the file is
text: its CRLF line ends are read as LF (a lone CR stays), so one data file
trains the same adapter on every platform.

### Plain text

Any text file. Runner tokenizes the whole file and cuts it into windows of
`--ctx` tokens (default 128), each overlapping the next by one token,
so every transition is trained exactly once per pass. Every token is a
target.

### Prompt and completion pairs

One JSON object per line:

```json
{"prompt": "List the Python files in src.", "completion": " {\"tool\":\"search_files\",\"args\":{\"pattern\":\"src/*.py\"}}", "weight": 1.0}
```

- The **prompt** is context only: it is masked out of the loss, so the model
  is not taught to produce it.
- The **completion** is what the model learns to produce after the prompt. It
  is tokenized separately from the prompt, without a beginning-of-sequence
  token.
- **weight** (optional, default 1.0) scales the example's loss. It can be any
  finite number that fits in a 32-bit float, including a negative one: a
  negative weight pushes the model away from that completion, which is how
  the reinforcement loop below uses advantages. Examples with weight 0 train
  nothing.
- **end_of_turn** (optional, `true` or `false`) appends the model's
  end-of-turn token to this completion, see
  [Teach the model to stop](#teach-the-model-to-stop).

A line that does not tokenize into a prompt and a completion, or that is
longer than the training window, is refused with its line number. Nothing is
ever silently truncated.

### Token ids

The same line can give token ids instead of text:

```json
{"prompt_tokens": [1, 415, 8, 20], "completion_tokens": [913, 54, 2], "weight": 0.5}
```

The ids are used exactly as given: no beginning-of-sequence token is added and
nothing is re-tokenized. Every id must be a row of the model's vocabulary, both
arrays must hold at least one id, and a line uses one form or the other, never
both. `weight` and `end_of_turn` work as in the text form.

Use this form whenever you train on what a model produced, for example the
samples of a reinforcement loop. Decoding sampled ids to text and tokenizing
the text again is not an identity. A byte token that ends in the middle of a
character decodes to U+FFFD, and a word the model happened to spell in two
tokens need not be split the way the tokenizer would split it. A text round
trip can therefore train on tokens the model never produced. The id form
removes that gap.

### Multimodal image and text rows (`--mmproj`)

When `--mmproj FILE` is passed to `runner train`, each `.jsonl` line can carry
`"image"` (a single string) or `"images"` (an array of up to 16 strings) beside
`"prompt"` and `"completion"`:

```json
{"image": "charts/q3.png", "prompt": "What is the peak throughput?", "completion": " 2,119.9 tok/s."}
```

Each image entry may be a path relative to the `.jsonl` file's directory
(resolved strictly against the dataset's directory, never shadowed by the
caller's working directory), an absolute path, a `file://` URI, or an inline
`data:image/...;base64,...` URI (PNG, JPEG, PPM or BMP). If `"prompt"` does not
already contain the model family's explicit image placeholder token(s), Runner
inserts one marker per image at the start of the prompt automatically.

`--vision-lora` selects which parameters train alongside the text backbone:

- `--vision-lora all` (the default when `--mmproj` is loaded): adapts the text
  backbone (`blk.*`), every vision encoder block (`v.blk.*`: `attn_qkv` or split
  `attn_q`/`k`/`v`, `attn_out`, and `ffn_up`/`gate`/`down`), and the multimodal
  projector (`mm.patch_merger`, `mm.0`, `mm.1`, `mm.2`) into one joint
  `adapter.gguf`.
- `--vision-lora projector`: freezes `v.blk.*` and adapts text `blk.*` plus the
  multimodal projector `mm.*` (when continuing from `--lora`, any loaded
  `v.blk.*` tensors stay active in the forward pass and frozen byte-for-byte).
- `--vision-lora off`: freezes the entire vision tower and projector while still
  encoding images into the multimodal forward pass and adapting text `blk.*`.

All four vision architectures (`inkling2v`, non-deepstack `qwen3vl_merger` with
3D M-RoPE, `pixtral` 2D RoPE, and `muse-glimmer-1.5` pairwise 2D RoPE + bicubic
position embeddings; projectors declaring deepstack visual residual layers are
refused at load) differentiate end-to-end from the language loss back into the
visual token stream (`runner_mm_accum_dx`) and through the taped vision encoder
(`runner_vision_lora_backward`). Adding `--train-gpu` offloads the frozen base
vision linear GEMMs (`gpu_vision_linear_fwd` and `gpu_vision_linear_bwd_x`) to
CUDA or Apple Silicon Metal across all four families (on Metal, text backbone
products also offload across all four families; on CUDA, dense/Muse text
products offload while Inkling 2, Qwen4, and NemoChonk text trunks stay on CPU,
with exact vision call counts recorded under `products.vision`), while keeping
LoRA gradient accumulation and AdamW updates deterministic on the host.

### Teach the model to stop

Without an end-of-turn token as a target, an adapter learns its answer but
not that the turn ends there, so after the trained answer the model keeps
generating, and it tends to repeat the answer. `--eot` appends the
model's end-of-turn token to every completion; `"end_of_turn": true` does it
for one line. The token is the one that ends an assistant turn in the
model's own chat template (or its end-of-sequence token when the template
has no separate one), the same token serving stops on. It is opt-in, because a
completion that is a file or a code fragment must not learn to end a turn
after it. A model that declares no such token refuses the request by name.

### Small data memorizes

A step is one example, so `--steps 60` over 4 examples is 15 passes over
the data. On data that small the adapter memorizes its completions, and when
they share one answer it learns that every prompt of that shape gets that
answer. Measured on MiniCPM5-1B Q4_K_M with four questions that all answer
the same passphrase: at the default learning rate, 2.5 passes gave the
passphrase to none of 24 unrelated questions, 5 passes to 42% and 15 passes
to 62%; at `--lr 5e-4`, 15 passes gave it to 92%. A reference PEFT run with
the same settings gave the same numbers, so this is the data and the
settings, not the trainer.

Before the first step, `runner train` warns when:

- the run is more than three passes over fewer than 200 examples;
- more than half of the completions are the same text;
- most completions are short and none ends with an end-of-turn token;
- `--lr` is more than twice the default.

Training still runs after a warning. To avoid memorizing, keep it to one to
three passes, add examples where other questions keep their usual answers,
and use `--eot`.

## 3. Train

```sh
./runner train data.jsonl -m base-Q4_K_M.gguf --steps 200 \
  --lora-rank 8 --out adapter.gguf
```

What happens:

- A fresh adapter is created on every dense projection of every block
  (attention Q, K, V and output; FFN gate, up and down). Its A matrices start
  small and seeded, its B matrices at zero, so before the first step the
  adapter is an exact no-op and training starts from the base model's own
  behavior.
- Each step takes the next example in file order (the file is cycled; it is
  not shuffled, so shuffle the file yourself if order matters), runs the
  forward and backward pass through the frozen quantized base, and takes one
  AdamW step on the adapter only.
- Each step prints one JSON line: `{"step","example","tokens","loss","step_s","tok_s"}`.
  The loss is the per-token mean over the example's targets, signed by the
  weight.
- At the end the adapter is written to `--out` (default
  `adapter-out.gguf`) together with its record, `adapter.gguf.train.json`
  (see [Records](#12-records-signatures-and-lineage)).

The knobs:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--steps N` | 100 | Optimizer steps; one example per step |
| `--lr F` | 1e-4 | AdamW learning rate (beta1 0.9, beta2 0.999, eps 1e-8, weight decay 0.01) |
| `--lora-rank R` | 8 | Rank of a fresh adapter, 1 to 512. Alpha is twice the rank, so the delta's scale alpha/rank is 2 |
| `--ctx N` | 128 | Training window in tokens; the effective window is the smaller of this and `-c` |
| `-s SEED` | fixed | Seed for the adapter's initial A matrices; without it the seed is fixed, so runs repeat |
| `--save-every N` | 0 (off) | Write a checkpoint every N steps |
| `-t N` | auto | CPU threads; the adapter bytes do not depend on it |

Training loads the model on the CPU, even in a CUDA or Metal build: `runner train`
and `runner train --dpo` keep the base frozen and memory-mapped, and only the
adapter's parameters and their optimizer state change. A step reads each
weight once per 16 positions (`RUNNER_TRAIN_ROWS`).

### Training on the GPU (`--train-gpu`)

#### Metal

On Apple silicon with macOS 15 or later, use `runner train DATA -m MODEL
--train-gpu --out adapter.gguf`. Runner uses Metal for the forward pass,
recomputation and transposed weight products of supported tensors. The
attention backward pass, Gated DeltaNet recurrence and AdamW optimizer
stay on CPU. The model's training restrictions still apply.

OLMo 2 and 3 support Metal training. The default cache stores keys
and values in f16 on the host. For f32 rows use `runner train` with
`--train-gpu --kv-f32`. Both cross-entropy and DPO training can
use this cache on CPU and Metal. The Metal verification script requests f32
on both CPU and Metal to match the gradient checks. CUDA training
for these architectures remains unavailable.

Inkling 2 Mini uses a mix of Metal and CPU. Metal runs dense float32
projections, gates and the output head in the reference implementation's
order, with separate multiply and add in the forward pass and an ascending
`fmaf` chain for transposed products. The CPU recomputes outputs at risk of
differing from the reference, including subnormal results and NaNs. A failed
call moves the whole matrix to the CPU for the rest of the run. The budget
places matrices in file order and skips those that do not fit.

The expert stacks stay resident on the CPU, decoded to float32 on use.
Metal runs their products: each expert's rows are copied into a device slot
the first time they are used, and slots are evicted least recently used.
The slots are bounded by the smaller of what the budget leaves after the
matrices and `RUNNER_INKLING2_EXPERT_CACHE`. Each expert runs once over the
positions that chose it. Every position still adds its experts in ascending
order, so the result matches the CPU route. A failed expert call, upload or
host staging is recomputed on the CPU, and expert products then stay on the
CPU for the rest of the run.

Under `products.inkling2`, `device_outputs` counts all outputs computed
on Metal and `guard_host_outputs` counts the subset recomputed on CPU.
`experts` is `device`, `mixed` or `cpu`, from `expert_device_calls` and
`expert_host_calls`. `expert_failed_calls`, `expert_uploads`,
`expert_evictions` and the slots' peak and bound complete the account.
The verification script requires matching losses and byte-identical
adapters. It rejects a run with any `failed_calls` or with all device
outputs recomputed on CPU.

Metal reads the mapped weights directly when possible. The weight budget
defaults to the device's recommended working set. Use `--gpu-budget BYTES`
to lower it. Unsupported and over-budget tensors stay on CPU. The generic
MXFP4 training kernels use float32 inputs. A subnormal block scale with
a nonzero code value or an infinite scale keeps that tensor on CPU.
NemoChonk uses separate kernels for its quantized activations.
If a product fails, the CPU computes it and takes over that tensor.
Check `products.device`, `tensors_on_device` and `tensors_on_cpu` in
`adapter.gguf.train.json` for the split. Zero device tensors means no
weight products remained on Metal. A GPU run has the
`gpu-within-tolerance` determinism class and cannot use byte-exact replay.
The separate `RUNNER_TRAIN_GPU=1` assist leaves training on CPU here.

To compare a standalone GGUF with its CPU baseline, run
`python3 scripts/metal-train-smoke.py --model FILE --row ROW_ID`.
For split weights, give the first part and keep its numbered siblings
beside it. The script checks each part against the roster, runs four
rank-8 updates on a fixed token sequence and reloads both adapters.
It checks for forward and transposed Metal products on every step
and a relative loss difference of at most 0.0001 per step.
The JSON report lists the token IDs, tensor split and adapter backend.
Use `--corpus-tokens` for tokenizers such as Devstral's that reserve
the fixed IDs. It takes the first eight text tokens after the special
prefix from `tests/fixtures/gold-corpus-2k.txt`. Both temporary adapters are removed.
This check measures agreement on the sample. It cannot establish training
quality on other data.

If `--info adapter` reports that training is unsupported, add
`--expect-refusal` to check that both requests fail with the advertised
reason and leave no adapter or training record behind. A successful
check of that restriction reports `"status": "refused"`.

#### CUDA

On NVIDIA GPUs, `--train-gpu` runs every weight product of a step on the device. It runs the
forward, the heads, the backward's recompute and its transposed products, for
every weight type, with the weights uploaded once and cached for the run. On
Qwen3.5 and Clef the Gated DeltaNet recurrence runs there too: the forward's,
the recompute's and the backward through time, all through one step
function, so the forward and the recompute see the same states. A dense
gated SiLU FFN (Qwen3, Llama and their kin, without a post-FFN norm or
per-layer embeddings) runs on the device whole when the device holds every
tensor: its products, the adapter's products at its three projections and
the activation, in the forward, the recompute and the backward. The run says
so once on stderr, or why it stays on the host; `RUNNER_TRAIN_DEVICE_STEP=0`
keeps it on the host for comparison.

On such a model in the resident step's scope, the whole step's layers run on
the device (R8.24.1): every taped forward round and the backward's recompute
and adjoints, with the norms, rope, the attention and the adapters at all
seven projections, on a tape and K/V rows kept on the device. The head's
adjoint goes up once a step and the adapters' gradients come back once. The
scope: every layer with its own Q, K, V and O and the same head widths, RMS
norms without post norms, no biases on the attention's projections, adapters
of rank 512 or less on the seven projections, a window of at most 12288
rows, and the step's planes fitting on the device beside the weights.
Outside it the run says once on stderr why, and the step takes the same
kernels piece by piece, each layer's values passing through the host;
`RUNNER_TRAIN_RESIDENT=0` keeps that path for comparison. A resident step
that fails on the device fails the run, since the host holds no tape to
resume from. A resident step runs the head on the device too: on each
round's scored rows, the output norm, the logits, the transforms, the loss's
normalizer and the adjoint into the device's dx; only each row's normalizer
and target logit come back for the loss. A teacher's targets
(`--train-teacher`) and `--train-logprobs`, which read every row's logits,
keep the head on the host, and so does `RUNNER_TRAIN_RES_HEAD=0`, for
comparison; the run says why once on stderr.

A step every window of which ran resident takes its optimizer on the device
as well: the mean's scale (`--batch`) and AdamW, with the moments kept on the
device across steps. The gradient norms the step log prints, and their check
that every gradient is finite, are the host's own code on its copy of the
gradients, which the step's last window brought back bit for bit: a serial
sum of rounded doubles has no parallel form with the same bits, and on the
device it took longer than the host's whole step. The device checks its own
copy finite as well before AdamW reads it. A and B come back to the host once
a step (66 MB on Qwen3-4B at rank 8), since the evals, a checkpoint and the
next step's windows read them there; nothing is resident across steps. A
step that runs on the host reads the device's moments back first, and so
does a checkpoint, before it installs anything: a pull that fails leaves the
previous checkpoint's adapter and `.optim` as they were, byte for byte, and
fails the run (`nothing written for step N`). `--train-resume` takes the
file's up. A gradient that is not finite fails the step before anything is
updated, as on the host. A device failure in the middle of the update is not
undone in memory; the run fails at that step and writes no checkpoint of it.
`RUNNER_TRAIN_RES_ADAM=0` keeps the optimizer on the host, for comparison;
the run says why once on stderr when it stays there.

Every one of these kernels is a host-chain twin: it computes each element as
a strict build's host computes it (`make T3=1`: the host's order of
operations, no contraction, the portable exp). A T3 build's `--train-gpu`
adapter is therefore the one it was before, byte for byte (Qwen3-4B Q4_K_M,
5 steps). With the head and the optimizer on the device too, a build whose
host math is portable (`--caps` reports `"math": "portable"`: a Windows
default build, a build made with `PORTABLE_MATH=1`) has a T3 build's
adapter, byte for byte: the same file after 5
steps, after 20, with `--batch 2`, and across a `--train-resume` on an RTX
5070 under Windows, and after 5 and 20 steps on a CUDA slice (sm_120) under
Linux. A Linux
default build keeps the C library's math (`"math": "libc"`) and had trained
another adapter, from step 1's loss on. The cause was one table: the model's
rope inverse frequencies, which such a build computed with the C library's
vector `powf`. Every build now computes that table as a strict build does
(R8.30), and on this recipe a libc-math Linux default build gives the strict
build's adapter after 5 and after 20 steps (gcc 13.3). That is one model,
Qwen3-4B, whose head dimension is a power of two. It is not every model: on
Phi-3.5 mini (head dimension 96, LongRoPE) a portable-math build trained an
adapter of its own until R8.34. Each build repeated its own adapter byte for
byte, run after run, and gave the same file on two compilers, two cards and
three revisions of the code. The cause on the default path was one scalar:
the attention scale 1/sqrt(96), which the host computes and hands to the
device kernels, came out one bit high in a portable build as measured with
GCC on x86-64, whose fast math took the reciprocal square root from an
approximation (at the power-of-two widths 64, 128 and 256 the approximation
is exact). Every build now computes the attention scale as a strict build
does (R8.34), and on this recipe a portable build gives the strict build's
adapter, byte for byte, as the strict build does. With the training
forward's activations on the host (`RUNNER_TRAIN_RESIDENT=0`) the strict
build gives the same adapter as on the device and a portable build still
does not: there a portable build
keeps fast math in its own float loops, so its bits follow the compiler's
vectorisation and approximations, first in the input RMSNorm (its sum of
squares taken in vector lanes, its reciprocal square root approximated),
then in the rotary step (its products fused into multiply-adds). So the
byte-for-byte claim for a build that is not strict is a claim about the
measured model. The few scalars the host computes for
the optimizer, a fresh adapter, and the learning-rate schedule (the init
scale, alpha over rank, AdamW's bias corrections, and `--lr-schedule` /
`--lr-warmup` via `src/train_lr.c` and `pm_sincos_d`) are computed as a
strict build computes them in every build (R8.29). On the Windows build the
init scale had differed before that: under `-ffast-math` the init scale
1 / sqrt(n) came from a fast reciprocal square root, one bit off at n 2560.

On an RTX 5070 with 8 CPU threads (Qwen3-4B Q4_K_M, the ToolUse record's
data, rank 8 on every projection, ctx 128; the median of steps 2 to 20,
interleaved runs on 2026-11-18 at a3589d19, whose tree is 6d3a65d9's), a
resident step takes 0.67 s, against
1.79 s for Runner 1.20.0's (d9b54174), 1.37 s for main before R8.24.1's list
B (cc7af33b) and 1.06 s on the per-piece path. With the head and the
optimizer on the device too (R3 and R4) a step takes 0.667 s against main's
0.679 s with the resident step alone (fc47c78f), 0.982x [0.977, 0.988], read
interleaved on 2026-11-20; the head alone took it to 0.651 s, and the
optimizer costs 1.023x [1.020, 1.027] of that (A and B coming back, and AdamW
in one launch a segment).

It is what to use when the weight products dominate, which they do on large
models. On an RTX 3070 beside 4 CPU threads, a Qwen2.5-7B Q4_K_M step took
9.4 s against 90 s for the CPU trainer on the same threads (9.6x), and six
Qwen3.5-0.8B distillation steps 15.8 s against 51.1 s. On a 24 GB datacenter
MIG slice with 6 CPU threads the same six steps took 8.6 s against 21.7 s
(2.5x); the device calls were about 0.4 s of a 1.4 s step, so on a small
model the CPU's share, not the GPU, sets the step time.

On a sparse-MoE model the device holds the experts too, and there a small
device does not pay. Qwen3-30B-A3B Q4_K_M fits whole on a 24 GB datacenter
MIG slice (16,054 tensors, 15.9 GB), and its losses over three steps matched
the CPU trainer's within 1.6e-3 relative. But a step took 52 to 55 s,
against 53 s for the CPU trainer on 16 threads of the same host. The step is
device-bound: about 680,000 small device products a step (372,000 forward,
307,000 transposed) took 49 of its 52 s (`RUNNER_TRAIN_PROF=1`). A larger
GPU is not measured.

The adapter is not the CPU run's byte for byte: the device products add in
another order. It matches within rounding: on Qwen3.5-0.8B the losses matched
to 1e-6 and the held-out evals to six digits after 6 steps. That tolerance
is a statement about the test fixtures (`tests/test_train.py`: 1e-4 over 4
steps), not about long runs: a training run is a trajectory, and on a real
model any two arithmetic variants drift apart at the 1e-3 level within a few
steps. On Qwen3-4B Q4_K_M (the ToolUse record's data, rank 8, ctx 128, an RTX
5070), each step's loss against a T3 CPU run's, relative:

| Step | default CPU | default `--train-gpu` (main d9b54174) | T3 `--train-gpu` | default `--train-gpu` (R8.24.1, resident) |
|---|---|---|---|---|
| 1 (the forward alone) | 3.5e-4 | 2.9e-4 | 2.0e-4 | 1.9e-4 |
| 2 | 2.3e-3 | 9.6e-4 | 1.1e-3 | 8.4e-4 |
| 3 | 4.1e-3 | 2.8e-3 | 3.9e-3 | 2.4e-3 |
| 4 | 0.0 | 9.5e-4 | 9.5e-4 | 9.5e-4 |
| 5 | 1.7e-3 | 5.4e-4 | 6.9e-4 | 2.8e-4 |

Within a run the results are deterministic, and the device's forward product gives every
position the same value however the window is batched, which the backward
needs. The gradient gates (`test-lora-grad`) run in this mode on a CUDA host,
at a batching that would expose a product that depends on it. The record
(`ADAPTER.gguf.train.json`) names the device under `products`, together
with the budget and the weights it held, and on a Gated DeltaNet model the
recurrence's calls on the device (`deltanet_device_calls`) and any that
failed there and ran on the CPU instead (`deltanet_failed_calls`, which
stderr also reports). `resident_steps` counts the steps every window of which
ran as a resident step; a run whose planes stop fitting partway takes the
per-piece path for the rest, and the count says how many steps did not.
`resident_adam_steps` counts the steps whose optimizer ran on the device.

On CUDA and CPU builds, Inkling 2 Mini ignores `--train-gpu`, reports
why in `products.reason` and uses the CPU determinism classification.
A run that entered
CUDA training mode retains its CUDA receipt and replay restriction even when
all device counts are zero. The receipt gives the actual counts and reason.

The weights are cached as long as the device budget allows, and the rest
train on the CPU, where a tensor's products take the CPU's order. So the
adapter's bits depend on that split, and the budget decides it. By default
the budget is the device's free memory at the start, less 512 MB;
`--gpu-budget BYTES` names it instead. The record carries
`budget_bytes` and `budget_from`, and `tensors_on_device`, `device_bytes`,
`tensors_on_cpu` and `cpu_bytes`. To reproduce a run's adapter, pass its
recorded `budget_bytes` as `--gpu-budget`: the same budget gives the
same split, and the same split gives the same bits.

CUDA reserves the budget at the start. If the reservation fails, training
stops with an error. Both CUDA and Metal require a usable device to enter
GPU training mode.

### The CUDA training assist

`RUNNER_TRAIN_GPU=1` puts only the backward pass's transposed products on an
NVIDIA GPU, every weight type, with the weights cached there. They are the CPU
chain's bits, so the adapter bytes do not depend on it; only the step time
does. Without a usable CUDA device it says so once and trains on the CPU.

### See the logprobs a step trains on

`--logprobs FILE` writes one JSON line per step:

```json
{"step": 1, "example": 0, "first": 25, "logprobs": [-5.73344898, -5.13397217]}
```

`logprobs` holds the logprob of every target token from position `first` on
(the completion's first token for a prompt and completion pair), under the
forward pass that step trains through, before the step's update. They are
computed with the same normalizer as the server's logprobs and printed at full
float precision, so they compare bit for bit with what a server reported for
the same tokens under the same weights. This is how you check the
train/serve identity yourself, and the input an importance-ratio method
needs. With `--lr 0` no step moves the weights, so every line is scored under
the starting adapter.

## 4. Continue, checkpoint and resume

**Checkpoints.** `--save-every N` writes the adapter to `--out` every N
steps (and at the last step), and beside it the optimizer's state,
`OUT.optim`: the AdamW moments, the step and the next rows. Each checkpoint is
also kept as `OUT.step-NNNNN` with its own `.optim`. Every write goes to a
temporary file first and is then installed, so a failure leaves the previous
checkpoint in place.

**Resume a run.** `--resume CKPT` continues the run that wrote the
checkpoint `CKPT` (`OUT` or one of its `OUT.step-NNNNN` copies): the adapter,
the moments, the step (so the learning-rate schedule picks up where it was)
and the next rows. Give the rest of the command as the run had it, with the
same `--steps`. A resumed run writes the same adapter, byte for byte,
as the run that never stopped, and its record names the step it resumed at. A
sidecar written for a different adapter file is refused.

**Continue an adapter.** Pass an existing adapter with `--lora` to train it
further:

```sh
./runner -m base-Q4_K_M.gguf --lora adapter.gguf runner train more.jsonl \
  --steps 100 --out adapter-2.gguf
```

- The adapter keeps its own rank and alpha; `--lora-rank` applies only to a
  fresh adapter.
- `--lora` loads the weights only, so a continued run starts AdamW fresh. It
  is a new run from those weights: training 100 steps and then 100 more is not
  the same as 200 steps in one run. To continue the same run, use
  `--resume` on a checkpoint instead.
- The record names the adapter the run started from (`from_adapter`, with its
  hash and its own record), and `runner attest lineage` walks back through every earlier
  run. The starting adapter is identified before the first step, so the record
  is right even when `--out` names the same file. Train to a new file
  anyway: training in place overwrites the earlier adapter and its record, and
  the lineage then shows that history as broken.

## 5. Preference training (DPO)

`runner train --dpo FILE` trains from preference pairs, one per line:

```json
{"prompt": "Reply in one sentence: what is a GGUF file?", "chosen": " A single-file model format.", "rejected": " Well, it depends on many things..."}
```

It implements DPO (Rafailov et al., arXiv 2305.18290). The reference policy is
the same frozen base with the adapter switched off for that pass, so DPO needs
no second copy of the model. `--dpo-beta F` (default 0.1) weighs how far the
adapter may move from the reference. `end_of_turn` per line and `--eot`
work as in `runner train`, and the step, learning-rate, context, rank, output and
signing options are shared. One pair is one step, cycled in file order. The
record's `objective` is `dpo`, with `dpo_beta`.

The gradient is gated against two weighted cross-entropy backwards and against
a directional derivative by central differences. Read the cost before you
start: a step processes both answers, and on a 14B model a pair of about 4,000
tokens takes just under an hour on a CUDA host.

## 6. Distillation toward a parent model

`--teacher DIR` changes what `runner train` fits. Each completion position is
fitted to a teacher's distribution instead of the next token of a text: the
loss is the KL divergence from the teacher's top-k tokens, with the rest of the
vocabulary as one tail bucket, to the student's. The use it was built for is
bringing a quantized file back toward the model it was quantized from. The
adapter trains on the frozen quantized base and learns to undo part of the
rounding error, which cross-entropy on a text does not aim at.

DIR holds two NumPy arrays, both shaped `[lines, positions, k]`:

- `topk_idx.npy` (int32): the teacher's top-k token ids for completion token
  `p` of line `n` of the `runner train` file;
- `topk_logp.npy` (float32): their natural-log probabilities over the
  teacher's whole vocabulary.

The `runner train` file must use the id form, since the teacher scored exactly those
tokens, and an end-of-turn token cannot be appended (put it in
`completion_tokens`). `scripts/kd-teacher.py` writes all three files from a
parent GGUF, through `runner --score --score K`:

```sh
python3 scripts/kd-teacher.py --runner ./runner --parent model-Q8_0.gguf \
    --docs docs.jsonl --topk 64 --out teacher/ -- --gpu off
./runner -m model-Q4_0.gguf --gpu off runner train teacher/train.jsonl \
    --teacher teacher/ --ctx 256 --steps 100 --out kd.gguf
```

A teacher from another pipeline, such as the publisher's float32 model in
PyTorch, works the same way when it writes the same two arrays.

Per position, with `p_i` the teacher's listed probabilities, `p_tail` what
they leave (`1 - sum(p_i)`), `q` the student's softmax and `q_tail` the
student's mass on the unlisted tokens, the loss is

```text
KL = sum_i p_i (log p_i - log q_i) + p_tail (log p_tail - log q_tail)
```

A one-hot teacher (k 1, log-probability 0 on the next token) is the
cross-entropy, bit for bit, so prompt masking and `"weight"` work as in plain
`runner train`, and the reported loss is the mean KL per completion position.
Before the first step the teacher is read once, and refused when its shape does
not match the `runner train` file or a row lists an id outside the vocabulary, an
id twice, a token the model suppresses, a non-finite log-probability, or
probabilities summing past one. The record's `objective` is `kl-to-teacher`,
with the teacher's `k`, its positions and both arrays hashed.

Measured on 2026-10-23 on an Apple M1 (CPU, 4 threads): Qwen3-0.6B Q4_0 as
the student, its Q8_0 file as the teacher (top-64, which held 84.5% of the
mass on average), 24 training documents of 29 to 245 tokens, 48 steps at
`--lr 2e-4`, rank 8. On 6 held-out documents the mean KL to the teacher fell
from 0.2006 (no adapter) to 0.1346, lower on every document. The same run with
plain cross-entropy on the same tokens left it at 0.8357: fitting the text
moved the student away from the teacher. A step cost 12.34 s against the
cross-entropy's 12.29 s.

On Qwen3.5-0.8B, which trains through its Gated DeltaNet layers, the same
setup against the Q8_0 file lowered the held-out KL from 0.1269 to 0.0914 for
a Q4_0 student (requantized from the Q8_0) at `--lr 2e-4`. The Q4_K_M student
starts much closer to its teacher (0.0319), and at `--lr 2e-4` it diverged
(0.0447 after 48 steps) while at `--lr 5e-5` it fell to 0.0257, lower on every
held-out document. The trainer's AdamW moves each parameter by about the
learning rate per step whatever the loss, one example per step, with no warmup
or decay: the closer a student starts to its teacher, the lower the rate it
needs. Start low (5e-5) and watch the per-step loss, comparing each example
with its own earlier pass.

**A distillation run's recipe.** These flags give `runner train` what a
distillation pipeline's own trainer has (they apply to cross-entropy too):

- `--lr-warmup N` raises the learning rate linearly over the first N steps;
  `--lr-schedule cosine` then lowers it along a cosine to `--lr-floor F` times
  `--lr` at the last step (0.1 by default; `constant` keeps it).
- `--batch N` takes N rows a step, and the loss and gradient are the
  mean over all their positions. Rows are used in file order, wrapping at the
  end; write the file in the order you want them drawn.
- `--weight-decay 0` turns AdamW into plain Adam (the default decay is 0.01).
- `--eval LABEL=ROWS[,TEACHER]` (up to eight) is a held-out set,
  evaluated with no update at step 0, every `--eval-every N` steps and at the
  last: its mean loss per position, and two top-1 agreements, `top1_topk`
  (among the teacher's listed tokens the student ranks the teacher's first
  highest) and `top1_vocab` (the student's most likely token over the whole
  vocabulary is it).
- `--kill-at S --kill-metric LABEL --kill-min-rel R`: at step S, unless
  LABEL's loss has fallen by at least R (a fraction) from step 0, the run
  saves a checkpoint, writes `OUT.killed.json` and exits with status 3;
  otherwise it writes `OUT.kill-check.json` and goes on.
- `--stop-file F`: after every step (its eval, checkpoint and kill check), if
  F exists the run saves a checkpoint and exits with status 75, ready for
  `--resume`.

Every step line carries `lr`, `grad_norm_max` and `grad_norm_mean` (each
layer's L2 over its adapter gradients, the largest and the mean), and with
`--batch` the `rows` it drew. A step whose loss or gradient is not
finite stops the run with an error before it touches the adapter.

The objective is gated in `tests/test_kd_grad.c`: a one-hot teacher against the
cross-entropy (loss and gradient bit for bit), the loss against an independent
formula, and the gradient against central differences, on the plain,
logit-scaled and soft-capped heads. It covers the models the trainer covers,
qwen35 and Clef included ([section 15](#15-what-the-trainer-covers-and-what-it-refuses)).

## 7. Reinforcement fine-tuning (GRPO-lite)

`scripts/train-grpo-lite.py` closes the loop: it samples completions from the
served model, scores them with a reward, turns group-relative advantages into
weighted training examples, and trains one pass, round after round.

```sh
python3 scripts/train-grpo-lite.py --runner ./runner --model base-Q4_K_M.gguf \
  --rounds 5 --k 8 --lr 5e-5 --out-dir grpo
```

- Each round serves the current adapter, samples `--k` completions per prompt
  (`--temperature`, `--max-tokens`), and scores each with the task's reward.
  The advantage is group-normalized and clipped to [-1, 1]; examples with zero
  advantage are dropped. The built-in task asks for a JSON tool call, and you
  adapt it by editing `PROMPTS` and `reward()` in the script.
- Training is one weighted pass over the round's examples, continuing the
  previous round's adapter. `--rank`, `--lr` and `--threads` are passed through.
- Sampling is seeded per request and training is deterministic, so a whole run
  replays exactly from its configuration.
- Each round prints its valid rate and mean reward. The out directory holds
  every round's data, adapter, trainer logprobs and the final adapter.

**The policy that samples is the policy that trains, bit for bit.** This is
the point of the script, and it holds under three conditions the script
keeps:

1. The trainer gets the sampled **token ids** (the id form above), not text.
2. The rollout server reads the prompt **one token per forward** (`-b 1`), the
   path the trainer's forward runs. A prompt read in batches of 8 or more
   takes another CPU route, and the logprobs after it move: up to 1.45e-2
   over 384 rollouts of MiniCPM5-1B Q4_K_M after prompts of 49 to 51 tokens.
3. Sampling and training both run **on the CPU** (`--gpu off`). A CUDA
   sampler's logprobs differ from the CPU trainer's by up to 2.02e-2 on that
   model, and its rollouts drift from a CPU sampler's (284 of 384 the same).

[The train/serve mismatch, measured](train-serve-mismatch-2026-11.md) gives
the per-token figures for each sampler, beside a vLLM and transformers stack.

Every round checks it: the trainer's first step scores example 0 under the
exact weights that sampled it, and its logprobs must equal the server's, or
the run stops. `tests/test_rollout_identity.py` gates the same property in
`make test` on every family the trainer admits. In published reinforcement
learning work, this gap between the engine that samples and the engine that
trains is a known problem that needs corrections such as truncated importance
sampling; here there is no gap to correct. The limit is scale: a step takes
seconds to minutes, so this suits small models and on-device or regulated
work, not large-scale RL.

## 8. Evaluate an adapter

`--score` teacher-forces a text and prints, as JSON, every token's logprob,
the next-token argmax at each position, the NLL, the perplexity and the top-1
rate:

```sh
./runner -m base-Q4_K_M.gguf -f heldout.txt --score
./runner -m base-Q4_K_M.gguf --lora adapter.gguf -f heldout.txt --score
```

Compare the two to see what the adapter changed, on the task's text and on
neutral text it should leave alone. By default each position is scored with
one forward pass, the exact numbers the sampler sees. `RUNNER_SCORE_CHUNKED=1`
is faster but takes the batched route (up to 4.2e-3 different on a real 1B
model).

For a served adapter, the completions endpoint with `echo` and `logprobs`
scores a prompt the same way, and `max_tokens: 0` scores without generating,
which is the loglikelihood request an evaluation harness sends. A task metric,
such as exact tool calls on a held-out set, is your own harness against the
server.

## 9. Serve one adapter

```sh
./runner -m base-Q4_K_M.gguf --lora adapter.gguf --serve
```

- The adapter is applied beside the frozen base as `y += scale · B(A·x)` on
  every adapted projection. The base weights and kernels are untouched, so the
  delta is exact and every gate on the base still describes the run.
- `--lora-scale F` multiplies the adapter's trained alpha/rank (default 1.0).
  A zero adapter, or scale 0, is gated byte-identical to the bare base.
- **CPU, CUDA and Metal.** An offloaded block applies the delta from adapter
  weights held in device memory (36.9 MB at rank 8 on a 1.5B model), and a
  partial split lets each half apply its own blocks. The CPU-versus-GPU gap with
  the adapter is no wider than without it: on CUDA, max |Δlogprob| 1.110e-3
  against 1.255e-3 (Qwen2.5-1.5B Q4_K_M, RTX 3070); on Metal, mean 3.0e-4
  against 3.1e-4 (SmolLM2-135M Q8_0, rank 8 on all 210 projections).
- **Metal decodes more slowly with an adapter**: a block with an adapter runs
  without the fused front kernel. Measured: 117 to 44 tok/s on that 135M model
  (the CPU decodes it at 37), and 9.8 to 8.3 tok/s on Llama-3.2-3B Q4_K_M with
  a rank-16 adapter on Q and V. Prompt processing barely moves.
- **LFM2 and LFM2.5.** CPU and Metal can train and serve adapters on
  attention projections, dense feed-forward layers and both projections
  of each short convolution. Use `blk.N.shortconv.in_proj` and
  `blk.N.shortconv.out_proj` for the convolution. Runner saves those names
  and rejects the Mamba-2 names `ssm_in` and `ssm_out` on these blocks.
  During inference Metal adds each adapter delta on the device. During
  training `--train-gpu` runs the base matrix products on Metal in CPU
  order. The CPU computes the convolution and its gradients.
- **Qwen3.5/3.6/3.8 hybrids and Clef.** On a qwen35 model an adapter can also
  sit on each Gated DeltaNet layer's five projections, `attn_qkv`, `attn_gate`,
  `ssm_beta`, `ssm_alpha` and `ssm_out` (PEFT's `in_proj_qkv`, `in_proj_z`,
  `in_proj_b`, `in_proj_a`, `out_proj`), as well as on the full-attention
  layers (whose `attn_q` spans the query and its output gate) and every FFN, on
  the CPU, on CUDA and on Metal. On Metal the adapter runs with the backbone,
  including on `qwen35moe`. Clef accepts a `qwen35` adapter from llama.cpp's
  converter. Its decision head reads the adapted hidden rows on the CPU.
  Dense Qwen3.5 and Clef can also train adapters on CPU and use Metal
  weight products with `--train-gpu`
  ([section 15](#15-what-the-trainer-covers-and-what-it-refuses)).
- **Gemma 4 MoE.** CPU and Metal can serve adapters on attention and the
  dense branch of the feed-forward network. On CUDA builds, use `--gpu off`
  for these adapters. The routed experts stay frozen.
- **Removed sublayers.** An adapter may target any supported projection that
  remains in the model. The loader names the missing projection if an
  adapter targets a removed one.
- **Mamba-2 hybrids.** Granite 4.0 H and Nemotron-H can serve adapters
  on CPU and Metal. Use `ssm_in` and `ssm_out` for the recurrent
  projections. Attention and dense feed-forward projections keep their
  usual names. Nemotron-H MoE supports adapters on the recurrent and
  attention blocks, including on LatentMoE models with different expert
  widths per block. On CUDA builds, use `--gpu off` for these adapters.
- **Inkling 2 Mini (`inkling2_loop`).** Both CUDA (default-on under `--gpu auto`)
  and Apple Silicon Metal apply fixed `--lora` and per-request `--adapter`
  updates on the attention projections (`attn_q`, `attn_k`, `attn_v`,
  `attn_output`) directly on the device in exact host-chain float32 order
  (0-ULP byte-identical to host adapter evaluation when base views match;
  `backend_detail` reports `lora=dev:N,host:M,pairs:P,bytes:B`). An active
  adapter uses the per-op device decode route (`step=off`). Companion
  `inkling2v` `--mmproj` Vision LoRA tensors (`v.blk.*`, `mm.*`) also run on
  CPU, CUDA and Metal.
- **NemoChonk Nano.** CPU, `sm_120+` CUDA, and Apple Silicon Metal serve
  adapters on each Gated Delta
  Product block's seven projections (`attn_q`, `attn_k`, `attn_v`,
  `attn_gate`, `attn_output`, `ssm_alpha`, `ssm_beta`), the Sparse-MQA
  blocks' `attn_q`, `attn_k`, `attn_v` and `attn_output`, the dense
  feed-forward `ffn_up` and `ffn_down`, and each MoE block's shared expert
  under its own names, `ffn_up_shexp` and `ffn_down_shexp` (plus Pixtral
  `v.blk.*` and `mm.*` when a Pixtral `--mmproj` is loaded). The routed
  experts, the router, the latent projections, the DSA indexer and the MTP
  block do not accept adapters. Both `sm_120+` CUDA (`nc_lora_t`, `nc_lora_y`)
  and Metal apply the deltas directly on the
  device for both `--lora` and per-request `--adapter`. In `--score`,
  `backend_detail` reports device and host projection calls, resident
  pairs and device bytes in `lora=dev:N,host:N,pairs:P,bytes:B`.
  With `--lora` or one or more `--adapter NAME=PATH` options, `--info fit`
  counts all the host pairs, slots and device adapter buffers (the largest
  active adapter plus temporary scratch). The estimate uses the
  adapter headers and assumes the weights pass load-time validation.
  `--merge-lora` folds the same projections into `model.gguf` (or vision
  projections into `mmproj.gguf`).

  `--train` updates the adapter on CPU using cross-entropy. Base weights
  stay frozen. The backward pass keeps the selected keys and experts
  fixed and passes gradients straight through FP8 cache rounding and
  Q8 expert input rounding. On Metal, `--train-gpu` runs the Q8_0 and
  BF16 products and the selected MXFP4 expert products in both directions.
  Each selected expert matrix counts once against `--train-gpu-budget`
  and stays on CPU if it does not fit. The host computes the adapter
  deltas, applies the expert activation, requantizes expert inputs and
  runs the optimizer. The training record under `products.nemochonk`
  separates device and host calls for the trunk and head from calls for
  the routed experts. Other builds refuse `--train-gpu` for NemoChonk.
  Full training, teacher distillation and DPO are unavailable.

  The trainer saves the three input streams of each block, recomputes
  one block at a time and checks its output against the next checkpoint.
  `RUNNER_TRAIN_PROF=1` reports the requested bytes for the window
  buffers plus the largest block, including temporary buffers freed
  early. This count excludes weights, optimizer state, kernel scratch
  space and allocator overhead.
- **Qwen4 text exports.** The CPU serves adapters on the DeltaNet and
  full-attention projections that training adapts. On Metal's hybrid
  route (`RUNNER_QWEN4_METAL`, the default for text exports on macOS 15
  or later), each adapted projection's delta runs on the device beside
  its base product. On the test model, scores matched host updates
  byte for byte for both single tokens and batches. This route serves
  fixed `--lora` and per-request `--adapter` updates. Each instance
  drops its device copies when the adapter changes or is released.
  Budget an extra `4 × rank × (input width + output width)` bytes
  per projection per instance, plus staging space. The base model's
  fit estimate excludes these buffers. If Runner cannot allocate a
  pair, it computes that update on the CPU. In `--score`, the
  `backend_detail` field reports device and host calls, resident
  pairs, their bytes and allocation failures as
  `lora=dev:N,host:M,pairs:P,bytes:B,fail:F`. The `--info adapter`
  command names `metal` under `device_kernels` for this route.
- **Load errors.** Runner rejects mismatched shapes or ranks, unknown
  targets and adapters on routed experts.
- The adapter is part of the engine's model identity, so a cached prompt prefix
  never crosses from one adapter to another.
- The adapter and scale apply to every serving slot and to every reload after
  `/unload` or a TTL expiry, including named registry entries; a missing or
  incompatible adapter refuses that load. Draft models do not inherit the
  target's adapter.

## 10. Serve many adapters, chosen per request

```sh
./runner -m base.gguf --serve --gpu off \
  --adapter tools=tools.gguf --adapter style=style.gguf
```

```json
{"model": "base.gguf:tools", "messages": [{"role": "user", "content": "..."}]}
```

- Each `--adapter NAME=PATH` (up to 16) is checked once at start by the same
  refusals as `--lora`. A request selects one by naming it after the model,
  `"model": "<model>:NAME"` (or an alias such as `"runner:NAME"`); a request
  without a suffix runs the bare base. `/v1/models` lists every `<model>:NAME`.
- The slot borrows the adapter for that request only, so parallel slots serve
  different adapters side by side. Switching adapters drops the KV the slot
  holds, so no cached row computed under one adapter serves another.
- Each response's `runner_telemetry.adapter` names the adapter and its sha256,
  and `/v1/runner/provenance` lists the loaded set with each signature verdict.
- A routed request answers exactly as a server started with `--lora` on the
  same adapter, and the zero adapter exactly as the bare base
  (`tests/test_adapter_routing.py`).
- Serve one model by path and choose either `--adapter` or `--lora`.
  `--lora-scale` applies to every adapter. Use `--gpu off` for standard
  transformer models. The device routes for Inkling 2 (CUDA and Metal),
  NemoChonk (`sm_120+` CUDA and Metal) and Qwen4 text exports (Metal)
  apply per-request updates directly on the GPU.

## 11. Merge an adapter into a standalone file

```sh
./runner -m base-Q4_K_M.gguf --lora adapter.gguf \
  --rewrite merged-Q8_0.gguf --merge-lora --quant q8_0
# Merge vision LoRA tensors (v.blk.*, mm.*) from a joint or vision adapter into mmproj.gguf:
./runner -m mmproj-BF16.gguf --lora vlm-adapter.gguf \
  --rewrite mmproj-merged-BF16.gguf --merge-lora --quant keep
```

A merge computes `W' = W + (alpha/r) · B · A` for every adapted projection in
the target GGUF (`blk.*` when `-m` is a language model, or `v.blk.*` and `mm.*`
when `-m` is a `"clip"` vision projector GGUF) and
writes a standalone GGUF that runs in any GGUF runtime, with no adapter
needed. Each merged tensor is written at its own type, or at `--quant T`
(`q8_0`, `q4_0`, `q5_1`, `q3_k`, `q4_k`, `q5_k`, `q6_k`, `iq4_nl`, `mxfp4`, `f16`,
`bf16`, or `keep`); untouched
tensors are copied byte for byte; the merge is deterministic, and
`merged.gguf.merge.json` records the base, adapter and merged hashes.

**A merge into a quantized type rounds the delta through that type's grid, and
can erase the fine-tune.** Runner measures this on every merge. Each adapted
row is also written from the base alone at the same type, and the two are
compared:

- `delta_retained`: how much of the intended change survived (1 = all of it,
  0 = rounded away);
- `bytes_changed`: how many adapted bytes differ from the base written alone.

Both are printed and recorded under `survival` in the merge record. A merge
that keeps under half of the delta is refused, and the destination is left
untouched. In the measured study, the adapter merged back into the 4-bit grid
its base sits on kept 1.8% of its delta and scored like the base (0.69); into
Q8_0 it kept 99.5% and scored 1.00. The same happens on any grid: a 20-step
adapter on Qwen3-0.6B Q8_0 merged back into Q8_0 kept 18.2%, and into F16 all
of it.

Choose one of:

- merge into a type wider than the base's own (F16 keeps the delta as
  computed; Q8_0 is enough over a 4-bit base);
- serve `base + --lora`, the exact form;
- or pass `--merge-allow-erased` to write it anyway (the record then shows
  `"min_retained": null`).

Always evaluate a merged file before trusting it.

## 12. Records, signatures and lineage

### The training record

Every adapter is written with `ADAPTER.gguf.train.json`
(`xyntetik.runner.train.v1`):

| Field | What it records |
| --- | --- |
| `runner`, `build` | Version, binary sha256, compiler, OS, architecture, `flavor` (`t3` or `default`), `math` (the build's math kind, `libc` or `portable`, the value `--caps` reports), `commit`, `dirty` |
| `platform` | The C library the run recorded under: `{"libc":"glibc","libc_version":"<gnu_get_libc_version()>"}` on glibc, `{"libc":"unknown"}` elsewhere (no guessed version) |
| `determinism` | `cpu-t3-exact` (T3 CPU dense LoRA cross-entropy with empty `canon_gaps`, no `RUNNER_` switch outside the inert set, from a clean stamped commit), `cpu-same-binary`, or `gpu-within-tolerance` |
| `determinism_reasons` | Every reason the run is not `cpu-t3-exact`, in words (absent when it is) |
| `model_overrides` | The model overrides the run took, each of which moves a forward: `rope_base`, `rope_scale`, `yarn_factor` (absent when none; `--mtp` moves no training bytes, the predictor is never read by training) |
| `environment` | The run's `RUNNER_` variables outside the inert set, and `XR_SSM_CHUNK` / `XR_SSM_SERIAL`, by name and value; a name that may be a credential shows `(set)` (absent when none) |
| `base` | The base model's path and sha256, and its own record when it has one |
| `mmproj`, `vision_lora`, `images_sha256` | Present on multimodal runs (`--mmproj`): the vision projector's path and sha256, the effective trainable Vision LoRA scope (`all`, `projector`, or `off`), and the chained SHA-256 digest of all decoded dataset images |
| `from_adapter` | The adapter a continued run started from (absent for a fresh one) |
| `objective` | `weighted-cross-entropy`, `kl-to-teacher` (`teacher`), or `dpo` (`dpo_beta`) |
| `data` | The training file's path and sha256 |
| `kv_cache` | `f16` (default) or `f32` (`--kv-f32`) |
| `seed`, `lora_rank`, `alpha`, `lora_scale`, `lr`, `steps`, `ctx`, `end_of_turn`, `eot_id`, `no_bos`, `adamw`, `recipe` | The parsed training configuration (`lora_scale` is `1` for a fresh adapter; no host paths or raw argv) |
| `resumed_at_step`, `resume_optim_sha256` | Checkpoint step and starting `.optim` sha256 on `--resume` |
| `loss_first`, `loss_last` | The first and last step's loss |
| `adapter` (or `variant`) | The output's path and sha256 |

A merge writes `MERGED.gguf.merge.json` the same way, with the survival
measurement. The record is written only after the output is installed and
every input is hashed, and any failure along the way, signing included, makes
the command fail.

### Signing records

```sh
./runner attest keygen keys/sign.json
./runner train data.jsonl -m base.gguf --out adapter.gguf --sign-key keys/sign.json
```

`--sign-key` signs the training, merge or quantization record in place
(Ed25519 by default, or ML-DSA-44 with `--algo ml-dsa-44`). The
signature covers every byte of the record before it, so any Ed25519 or ML-DSA
library verifies it from the file and the embedded public key alone.

### Signing adapter files

An adapter changes the model that serves, so it answers to the same signing
policy as the model. An adapter file gets an OpenSSF Model Signing bundle the
same way a model does:

```sh
./runner attest sign-model adapter.gguf --key key.pem        # writes adapter.gguf.sig
./runner -m base.gguf --lora adapter.gguf --model-pubkey key.pub \
  --require-signed-model --serve
```

The `--lora` adapter's bundle (`--lora-sig FILE`, or `adapter.gguf.sig` beside
it) and every `--adapter` bundle (`PATH.sig`) are verified with
`--model-pubkey`, checked again on every reload, and required by
`--require-signed-model`. A bundle that does not verify, an unsigned adapter
under the requirement, or an adapter whose bytes changed refuses the load. The
verdict is recorded as `adapter_signature` in receipts and as the adapter's
`signature` in `/v1/runner/provenance`.

### Lineage

```sh
./runner attest lineage merged-Q8_0.gguf
```

`runner attest lineage` walks a file's records back to its origins: the merged file to the
base and the adapter, the adapter to its base, data and starting adapter, the
base to its quantization. Each record is re-hashed, each link is checked
against the next step, each file still on disk is checked against its recorded
hash, and each signature is verified (`--trust-key` pins the signer). Exit 0
means verified and signed, 1 consistent but not all signed, 2 broken. On a
`--record` folder it lists which model and adapter versions answered, and
when. [The lineage walkthrough](lineage-walkthrough.md) runs the whole chain,
from quantization through training, merging, evaluation and serving, to a
flipped byte.

### Replay verification

```sh
./runner attest replay adapter.gguf.train.json
```

The record names the build's math kind (`build.math`, the value `--caps` reports (`libc` or `portable`), beside `flavor`) and the C library it was made under (a top-level `platform` object: glibc with its version, else `unknown`). Replay refuses nothing for either, and the exit codes are unchanged. When the output's sha256 mismatches (`adapter.sha256`, or `variant.sha256` for a full-weight record) and the record and this host both name their C library and it or its version differs, the cause is printed beside the `MISMATCH` line as `POSSIBLE CAUSE platform.libc: recorded ..., this host ...; this build's math ...` (wording depending on whether the build's math is the C library's or portable and whether the record's determinism reasons name a C-library call; never a bare `CAUSE`). On `VERIFIED`, the same facts are one stderr note. `unknown` means not recorded, and nothing is inferred from it: a record without `platform` (written by 1.24.0 or older) or with an `unknown` C library says `not recorded`; a host whose C library is unknown says `this host not recorded`; a version missing on one side is not compared. These are said only on a mismatch. Text from the record is escaped in the line (a control or line-break byte prints as `\xHH`). Segment and sample replays print their mismatch as before, without this line.

**Limits first:** cross-machine replay works only for strict `T3=1` CPU dense LoRA cross-entropy records (`"determinism":"cpu-t3-exact"`, 27% to 41% slower on Apple Silicon at 4B); GPU records (`gpu-within-tolerance`) are refused, `cpu-same-binary` records require `--allow-same-binary` with the exact `build.binary_sha256`, the auditor must hold the base GGUF and training data, and replay proves training provenance rather than adapter quality. Pre-flight checks the signature (`--trust-key`), the form of every hash and `build` field the record carries (the same in every build, before its determinism class is read), `runner` version, build compatibility, and every input sha256 before training begins, exiting `0` (`VERIFIED <path> sha256 <hex>`) or `2` (`MISMATCH <field>: ...`).

### Segment replay (an audit of part of a run)

```sh
./runner attest replay adapter.gguf.train.json --segment 40..60
```

**Limits first:**
- **A sampled audit is probabilistic.** A segment re-run proves that segment only: an unchecked segment is unproven. If an auditor re-runs s of a run's M segments and k of them are false, the audit misses every false one with probability C(M-k, s) / C(M, s); for one false segment, it catches it with probability s/M.
- **The sample is the auditor's, drawn after the record is fixed,** from the auditor's own randomness. A trainer who knows which segments will be checked can make only those honest.
- **What prior work showed:** proof-of-learning (Jia et al., IEEE S&P 2021) re-executes chosen training segments and accepts them within a tolerance. Zhang et al. (IEEE S&P 2022) and Fang et al. (EuroS&P 2023) forged checkpoint chains, cheaper than training, that pass inside that tolerance. A segment here must match byte for byte (adapter and optimizer state), which removes the tolerance those forgeries used. It does not remove the sampling gap: a forged segment no auditor re-runs still passes.
- **The same scope as a whole replay:** exact across machines only for strict `T3=1` CPU records; same-binary otherwise (`--allow-same-binary`). On Linux, same-binary replay also requires the same C library version as the recording run. A record of a run with a teacher, DPO, `--train-full` or a resumed run is refused by name.

A run with `--save-every K` writes a checkpoint every K steps and at its last, and its record lists each one (`checkpoints`: step, rows consumed, the sha256 of the adapter and of its `.optim` sidecar). A chain over them, `checkpoint_chain`, starts from `h0`, a hash of the record's own bytes before the chain, so the list cannot be moved to a record of another base, data or recipe. `--segment A..B` takes two of those steps (A may be 0, the run's start):
1. it checks the chain, and that the step-A files beside the record are the ones the record names, before anything trains;
2. it resumes there with the record's whole recipe, so the learning-rate schedule is the run's;
3. it stops after step B and compares every checkpoint in between, byte for byte.

Measured on 2026-11-18 (T3 build): runs resumed from a checkpoint are the uninterrupted run byte for byte at every later checkpoint, with warmup and a cosine schedule, at another thread count, with an eval set, and on Qwen3-0.6B. `tests/test_train_segments.py` keeps the fixture case as a gate in CI's T3 job.

### Sampled audit (s random segments)

```sh
./runner attest replay adapter.gguf.train.json --sample 3 --seed os --report audit.json
```

**Limits first:** the printed probability is a bound for **random** draws by an auditor, and nothing more:
- If k of the record's M segments are false, s segments drawn at random miss all of them with probability C(M-k, s) / C(M, s). One false segment is missed with probability (M-s)/M.
- It holds only if the seed was chosen after the record was fixed and kept from the record's author. An auditor who always audits the same segment (the last one, say) proves that segment only, and an author who expects that can make only it honest.
- It proves nothing about the segments not drawn.
- **Why the seed must stay unknown until the record is fixed:** the draw depends on the record's chain head. So an author who knew the seed beforehand could re-make the record (another checkpoint interval, another byte anywhere in it) until a draw misses the false segments. That takes about C(M, s) / C(M-k, s) tries on average, few for small M. A seed chosen after the record is fixed leaves nothing to try.
- **The verdicts:**
  - VERIFIED: every drawn segment matched;
  - MISMATCH (exit 2): one did not;
  - ERROR (exit 1): a drawn segment could not be replayed at all, so there is no verdict on it.

The record's own checks (schema, signature, determinism) run once before the draw.

The draw ranks segment j (the interval between two of the record's checkpoints, the first from the run's start) by sha256(`xyntetik.runner.train.sample.v1|SEED|head|j`), where head is the record's `checkpoint_chain.head`, and replays the s lowest. Each drawn segment is replayed by `--segment` in a process of its own, so the first interval starts from the seed's adapter initialisation, as a full replay does.
- **SEED** is the auditor's: `--seed` takes 32 to 128 hex digits (at least 128 bits), or `os` to draw them from the system's random source. It is never read from the record.
- **The first two lines printed** carry everything a third party needs to redo the draw: the algorithm, the seed, the record's head, M, s and the drawn segments.
- **`--report FILE`** writes the same as JSON (`xyntetik.runner.sample.v1`): each drawn segment with its verdict, the verdict, and the one-false-segment miss probability. Nothing reads it back yet.

### Exact unlearning (a retrain with a receipt)

```sh
./runner --unlearn a1.gguf.train.json --drop forget.jsonl -m base.gguf --train data1.jsonl --train-out a2.gguf
./runner attest unlearn a2.gguf.train.json --parent-data data1.jsonl --dropped forget.jsonl
```

**Limits first:** this is retraining, not an approximation. `a2` is the run that the parent's recipe gives from the base on `data1` with every line of `forget.jsonl` removed. It is byte for byte what a from-scratch run with that recipe on the retained rows gives, and across machines only in a strict `T3=1` build (`cpu-t3-exact`). The recipe is counted in steps, so the retained rows are seen in another mix than the parent's: nothing is claimed about `a2` against `a1`. The record carries the dropped rows by sha256 only. For a short or guessable row a hash is not secrecy, so `forget.jsonl` stays with whoever holds the data. It proves what `a2` was trained on, not that the base or the retained rows hold nothing of the dropped ones, not that `a1` or anything it produced is gone, and nothing about quality. A fresh cross-entropy run on JSONL rows only.

## 13. Receipts and replay with an adapter

A one-shot run recorded with `--record FILE`, and every served answer under
`--record DIR`, records the adapter: its path, sha256, scale and record link.
`--verify` replays the record and needs the same adapter: without `--lora`, with
a different adapter, or with `--lora` on a record that ran without one, the
verdict is `UNVERIFIABLE`. Replay with the matching adapter returns `VERIFIED`
when the answer is reproduced. The scope of replay is in
[determinism-scope.md](determinism-scope.md) and in
[reproducible training with receipts](reproducible-lora-training-receipts.md).

## 14. Working with other tools

- **The file format is llama.cpp's**: an adapter GGUF with
  `general.type = adapter`, `adapter.type = lora`, `adapter.lora.alpha`, and
  tensors named `blk.N.<projection>.weight.lora_a` and `.lora_b`.
- **Into Runner.** F32, F16 and BF16 adapter tensors load. F16 is what
  llama.cpp's `convert_lora_to_gguf.py` emits, so a PEFT adapter converted with
  it loads and serves (measured on a community adapter). Quantized adapter
  tensors are refused.
- **Out of Runner.** An adapter Runner trained loads in llama.cpp (`--lora`)
  and scored the same 1.00 there on the published task.
- **A merged F16 or Q8_0 file** is a plain GGUF that any runtime serves.

## 15. What the trainer covers, and what it refuses

The backward covers the dense gated transformer in its common shapes: Llama,
Mistral, Qwen2.5 and Granite 4.x dense (muP scalars, tied output), StableLM 2
(LayerNorm with its biases at the attention, FFN and output norms, the Q, K
and V biases, rope over a quarter of each head), the head
transforms (logit scale, softcap, suppressed tokens), the attention output
gate (afmoe, Muse-Glimmer and the per-head gate on Spark 2.5 and 2.6),
sandwich norms (including afmoe's post-FFN norm on the sum of routed
and shared expert outputs), per-layer output scale,
sliding-window attention, partial-dimension RoPE (a rotation over part of each
head), the GELU gated FFN (Gemma 3) beside the SiLU one, Apertus's ungated
FFN (up, the xIELU activation with its per-layer parameters, down; the adapter
goes on up and down, the activation's parameters stay frozen), and
Gemma 4 in full (the weightless V norm, the V-less full-attention layers, the
E-series shared KV and per-layer embeddings).

On Gemma 4 MoE, LoRA adapts attention and the dense feed-forward
branch. Gradients pass through the selected experts and their routing
weights. The router and routed experts stay frozen. With `--train-gpu`,
Metal counts each selected expert's slice against the weight budget.
The [gradient tests](../tests/test_gemma4_autograd.py) compare the
adapter gradients to PyTorch on models with uniform and varying head
widths, tied key and value projections, and a top-two router.

On files made with `--remove-sublayer`, both training passes skip the
removed branches. The adapter contains only surviving projections.
An adapter targeting a removed projection fails to load by name.

On `qwen35`, `qwen35moe` and Clef the backward runs through the Gated DeltaNet
layers: backpropagation through time over each head's state, the causal
convolution, the L2-normed queries and keys, the decay and update gates and
the gated output norm, with an adapter on all five DeltaNet projections. A
head's states are kept every C positions (C the square root of the window)
and each stretch is rebuilt from its checkpoint on the way back, so memory
grows with the square root of the window rather than with the window. The
full-attention layers in between train through their fused query-and-gate
projection and their partial RoPE.

On `qwen35moe`, both kinds of layers pass gradients through the frozen
router, routed experts and sigmoid-gated shared expert. Training updates
the adapters on the DeltaNet and attention projections. The same adapter
can resume from a CPU checkpoint with `--train-gpu` on Metal.

On sparse-MoE models with Qwen3-MoE or Mixtral routing (softmax router, top-k,
with or without renormalization), the adapter goes on the attention
projections, and the backward runs through the frozen experts and the
router's softmax weights. Under `--train-gpu` the experts' products run on
the GPU too (see "Training on the GPU" above).

Flint supports CPU LoRA training and Metal weight products with
`--train-gpu`, including Q4_1. It adapts the attention projections and
the leading dense blocks' feed-forward projections. During training the
CPU includes each head's sink logit in the attention denominator. Gradients
flow through the selected sigmoid weights, routed experts and shared
expert. The selection bias only determines which experts run. The
[gradient tests](../tests/test_flint_autograd.py) cover scaled and
renormalized weights, including very small sums of router probabilities.

DeepSeek-V2-Lite supports CPU LoRA training and Metal weight products
with `--train-gpu`. The adapter covers `attn_q`, `attn_kv_a_mqa`,
`attn_kv_b`, `attn_output` and the leading dense block's feed-forward
projections. Gradients flow through the frozen router, selected experts
and shared expert. Training and fixed-adapter serving automatically use
the expanded MLA cache. This takes more memory than plain inference.
The [gradient tests](../tests/test_deepseek2_autograd.py) compare each
adapter matrix to PyTorch autograd. Models with a split query projection
(`attn_q_a` and `attn_q_b`) cannot train.

On supported Qwen4 text exports (`qwen4exp`), cross-entropy LoRA adapts
the DeltaNet and full-attention mixer projections. The adjoints also pass
through the four residual streams, Layer-1 PLE, the frozen experts and
their router weights, and the gated shared expert. Each sparse attention
row uses its forward selection, including its incomplete tail. Use f16
or f32 KV. Check the estimated workspace in `--info fit` before increasing
`--train-ctx`. Load the model with `--gpu off`. Add `--train-gpu` on Metal
to run weight products on the device. The CPU handles the recurrent and
attention operations and the optimizer. Training uses the main model.
Omit `--mtp` and `--mtp-file`. Runner refuses full-weight updates,
distillation, DPO and CUDA device training for these exports.

To check the gradients against the publisher's implementation, build
`make STRICT=1 runner test-qwen4-train-grad` and run
`python3 -m pytest -q tests/test_qwen4_autograd.py` with PyTorch
and Transformers 5.27.0 installed. The test uses float32, eager
attention and eager experts. It compares all 38 adapter gradient
buffers on a small four-layer model with live top-eight routing.
One case crosses the sparse attention budget. On Metal it also
requires the device and CPU gradient bytes to agree.

On Granite 4.0 H, LoRA trains the Mamba-2 input and output projections
(`ssm_in` and `ssm_out`), attention and dense feed-forward projections.
The backward pass recomputes recurrent states in segments from saved
checkpoints. On Metal, `--train-gpu` runs the supported weight products.
The CPU handles the convolution, scan, normalization and optimizer.
On sparse Granite H blocks, gradients pass through the frozen router,
selected experts and shared expert.

Dense Nemotron-H (Nemotron Nano 9B v2) trains the same way. Each of its
blocks holds one sublayer. A Mamba-2 block trains `ssm_in` and
`ssm_out`. An attention block trains all four projections. An MLP
block trains `ffn_up` and `ffn_down` through the squared ReLU.

Nemotron-H MoE (`nemotron_h_moe`, including Nano, Lightning, Super and
Bolt) trains the same recurrent and attention projections. Gradients
pass through the sigmoid router, the routed and shared squared-ReLU
experts and the latent projections. These weights stay frozen. Each
block uses its own expert width. On Metal, `--train-gpu` covers the
Q5_0, Q4_0 and IQ2_XXS expert products and Bolt’s scaled NVFP4 SSM
projections. Both directions follow the CPU trainer’s operation order.
The forward pass applies the scale on the host before adding any bias.
The transposed product scales the decoded weights on the device.

The trainer refuses adapters on the experts themselves. Unsupported
layouts include group-limited routing, router or expert biases on the
dual-branch (Gemma 4), latent and hyper-connected expert layouts,
gate-less shared experts other than Nemotron-H’s squared-ReLU experts, a
dense FFN with gpt-oss’s clamped GLU and the derived-K and ring KV
caches. `--info adapter` gives the reason for the model you have.

On GPT-OSS, CPU and Metal LoRA training adapt the attention projections. The
backward pass differentiates through the frozen experts, including the
clamped GLU and the router and expert biases. It accounts for attention
sinks and YaRN. Both published files remain outside the fidelity bar.

Every covered shape is pinned by a finite-difference gate in `make test` on a
fixture that carries it, including all four multimodal Vision LoRA towers and
projectors (`inkling2v`, `qwen3vl_merger`, `pixtral`, `muse-glimmer-1.5` in
`tests/test_vision_lora_grad.c`, `tests/test_vision_lora_metal.m` and
`tests/test_vision_lora.py`).

## 16. Determinism, and where it stops

- **Same build, same bytes.** The same data, seed, configuration and build
  write a byte-identical adapter, whatever the thread count, and with or
  without the CUDA assist. This is gated in `make test`, and an independent tester
  reproduced the adapter bytes and loss on a Tesla T4.
- **Another build can change the bytes.** A binary built for a different
  instruction-set profile writes different adapter bytes (the transcendental
  functions come from the compiler's math library), while behavior stays put.
  Say "same build" when you say "same bytes"; every record names its build so
  the difference is visible.
- **Sampler and trainer agree bit for bit** under the three conditions in
  [section 7](#7-reinforcement-fine-tuning-grpo-lite).
- **A served adapter on a GPU** agrees with the CPU within the backend's
  measured envelope, not bit for bit.

The full contract, with named edges, is
[determinism-scope.md](determinism-scope.md).

## 17. Measured results

On one public base and task, Qwen3-4B Q4_K_M with a 29-prompt held-out
tool-calling evaluation, greedy, measured 2026-08-22 on
[Qwen3-4B-Runner-ToolUse-Q4_K_M](https://huggingface.co/Joakimpalm-Zen/Qwen3-4B-Runner-ToolUse-Q4_K_M)
(rank 8 on every projection, alpha 16, lr 1e-4, 316 steps, ctx 128, seed 0;
data and records in the
[training record](https://huggingface.co/datasets/Joakimpalm-Zen/Qwen3-4B-ToolUse-LoRA-training-record)):

| Serving form | Exact held-out tool calls |
| --- | --- |
| Frozen Q4_K_M base | 0.69 |
| Base with the trained adapter (`--lora`) | 1.00 |
| Adapter merged into F16 or Q8_0 | 1.00 |
| Adapter merged back into the 4-bit grid | 0.69 |

- Two independent runs wrote the same adapter file, sha256 for sha256.
- Stock llama.cpp serves the adapter at the same 1.00.
- A neutral corpus moved from 4.063 to 4.026 nats per token, so the adapter
  leaves unrelated text alone.
- Adapters trained through BF16 and Q8_0 bases have cosine 0.9998 to each
  other, and the Q4_K_M-trained one 0.9926: a measurably different object that
  is capability-equivalent on this task's supervised decisions. An external
  36-prompt boundary bank finds 3 prompts where the three choose different
  tools ([the lane](tool-choice-boundary-lane.md)).

These are measurements for that base and task; another base or task is not
covered by them.

## 18. Reference

**Flags.** `--info adapter`; `runner train FILE`, `--steps`, `--lr`,
`--ctx`, `--out`, `--save-every`, `--lora-rank`, `--vision-lora`, `--eot`,
`--logprobs`, `--teacher DIR`, `--lr-schedule`, `--lr-warmup`,
`--lr-floor`, `--batch`, `--weight-decay`, `--resume CKPT`,
`--eval`, `--eval-every`, `--kill-at`, `--kill-metric`,
`--kill-min-rel`, `--stop-file`, `-s`; `runner train --dpo FILE`, `--dpo-beta`; `--lora FILE`,
`--lora-scale`, `--lora-sig`; `--adapter NAME=PATH`; `--rewrite OUT --merge-lora`,
`--quant`, `--merge-allow-erased`; `--score`; `--sign-key`, `runner attest keygen`,
`runner attest sign-model`, `--key`, `--model-pubkey`, `--require-signed-model`;
`runner attest lineage`, `--trust-key`; `--record`, `--record`, `--verify`. Each
row is in the [command-line reference](../MANUAL.md#command-line-reference).

**Files.** `ADAPTER.gguf` (the adapter), `ADAPTER.gguf.train.json` (its record),
`ADAPTER.gguf.optim` and `ADAPTER.gguf.step-NNNNN` (checkpoints and their
optimizer state), `ADAPTER.gguf.killed.json` / `.kill-check.json` (the kill
rule's verdict),
`MERGED.gguf.merge.json` (a merge record), `ADAPTER.gguf.sig` (an OMS bundle),
`*.partial-*` (a write in progress with an unpredictable suffix, never installed on failure).

**Environment.** `RUNNER_TRAIN_GPU=1` (the CUDA assist, same bytes; `--train-gpu`
is the whole step on the GPU), `RUNNER_TRAIN_DEVICE_STEP=0` (`--train-gpu`
keeps a gated FFN's adapter and activation on the host), `RUNNER_TRAIN_RESIDENT=0`
(`--train-gpu` keeps a step in the resident scope on the per-piece path), `RUNNER_TRAIN_RES_HEAD=0`
(a resident step's head on the host), `RUNNER_TRAIN_PROF=1`
(per-step phase times on stderr, with each phase's device share under
`--train-gpu`), `RUNNER_DEBUG_TIME=1` (the forward's stage times at the end
of a run, under `--train-gpu` split into device and host), `RUNNER_TRAIN_ROWS=N` (positions the trained
forward runs at once, 16 by default, 1 one at a time; the same bytes at every
width, which the tests hold), `RUNNER_SCORE_CHUNKED=1` (batched scoring).

**Tests.** `tests/test_train.py`, `tests/test_rollout_identity.py`,
`tests/test_lora.py`, `tests/test_moe_lora.py`, `tests/test_lora_grad.c`,
`tests/test_dpo_grad.c`, `tests/test_kd_grad.c`, `tests/test_train_teacher.py`,
`tests/test_train_recipe.py`,
`tests/test_vision_lora.py`, `tests/test_vision_lora_grad.c`,
`tests/test_merge.py`,
`tests/test_adapter_routing.py`, `tests/test_adapter_signature.py`,
`tests/test_lineage.py`.

**More.** [Train on a quantized GGUF](train-lora-on-quantized-gguf.md) (the
short version), [reproducible training with receipts](reproducible-lora-training-receipts.md),
[adapter, training and merge contracts](adaptation-engine.md),
[lineage walkthrough](lineage-walkthrough.md).
