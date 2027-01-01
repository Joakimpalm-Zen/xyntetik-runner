<p align="center">
  <a href="https://xyntetik.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="site/assets/readme-header-dark.svg">
      <img src="site/assets/readme-header-light.svg" alt="Xyntetik Runner" width="328">
    </picture>
  </a>
</p>

<p align="center">
  <b>Fast C inference, quantization, vision and training on hardware you own — with results you can prove.</b>
</p>

<p align="center">
  <a href="https://xyntetik.com">xyntetik.com</a> ·
  <a href="https://xyntetik.com/evidence/">Evidence</a> ·
  <a href="https://huggingface.co/Joakimpalm-Zen">Model files</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="MANUAL.md">Manual</a>
</p>

Running a capable model locally is usually guesswork. Will it fit before you
download 40 GB? Did 4-bit quantization silently break reasoning? Can it handle
a massive repository context or a screenshot without a Python stack, or sit
loaded in the background without pinning all your RAM? Runner replaces those
guesses with fast native execution and measurements you can check.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="site/assets/readme-fit-dark.svg">
    <img src="site/assets/readme-fit-light.svg" alt="runner --info fit reading the first 16 MB of Granite 4.2 8B on an RTX 3070: FITS, 35 of 40 layers on the GPU" width="560">
  </picture>
</p>
<p align="center"><sub>Real output: Runner asked about Granite 4.2 8B on an RTX 3070 (October 2026), shortened to fit. <a href="docs/compat-reports/fit-capture-1.0.2-2026-10-06-rtx3070.md">Full capture</a></sub></p>

Runner is one self-contained program, written from scratch in plain C, for
CPUs, NVIDIA GPUs and Apple Silicon across Linux, macOS and Windows. It loads
standard GGUF model files, speaks the OpenAI and Anthropic HTTP APIs out of
the box, and needs no Python runtime, no CUDA toolkit and no background
daemon. Free forever under Apache 2.0, built in Sweden.

- **Ask before you download.** Runner reads the first 16 MB of a remote or
  local GGUF and predicts exact GPU/CPU placement and spare memory before you
  fetch the weights. [Will it fit](#fit)
- **Big models and `1M` contexts on a 16 GB card.** Run all 40 layers of a 35B
  model or a hybrid 95B MoE model on a 16 GB GPU, with live `1,048,576`-token
  (`1M`) contexts across all four flagship Tier 1 families.
  [Measured speed](#speed) · [Long contexts](#long-contexts)
- **Native multimodal vision without Python.** Pass `--mmproj` and `--image`
  or send OpenAI or Anthropic image blocks. Five encoders run on CPU, CUDA
  and Metal. [Vision and reference checks](#vision)
- **Leave it running.** A 63 GB model sitting idle holds 35 MB of wired memory
  under Runner versus 60.8 GB under llama-server on the same Mac.
  [Idle memory](#designed-to-stay-on)
- **Quantize and train the exact file you serve.** `runner derive` builds a
  selective-precision file and scores it against the publisher's float32
  reference; `runner train` trains a deterministic LoRA adapter directly
  through the 4-bit GGUF. [Derive](#models-and-conversion) · [Training](#adaptation)
- **Built for coding agents, and verifiable.** Runner can complete a truncated
  JSON tool call and bound thinking loops. You can record and replay a run
  with a cryptographic receipt. [Agent reliability](#truncation) · [Receipts](#record-and-verify-a-run)

It takes about a minute to try: [quick start](#quick-start).

<p align="center">
  <a href="https://buy.stripe.com/9B69AUddpdx9auHgP27N600">Support this work</a> ·
  <a href="https://github.com/Joakimpalm-Zen/xyntetik-runner/issues/new?template=model_request.yml">Request a model</a> ·
  <a href="https://github.com/Joakimpalm-Zen/xyntetik-runner/issues/new?template=result_report.yml">Report a result</a> ·
  <a href="https://github.com/Joakimpalm-Zen/xyntetik-runner/issues/new?template=bug_report.yml">Report a bug</a> ·
  <a href="docs/community-results.md">Community results</a>
</p>

> **Published release: 1.31.0.** Runner can split [Kimi-K3.1-Pro](#files) across VRAM, host RAM and NVMe. On a single SSD, expert reads limit generation speed. The release includes `runner derive` conversion, embedded DSpark drafting, MoonViT-V2 vision and CPU LoRA training. The Linux binary includes the `sm_120a` Tensor Core kernel alongside `sm_86` PTX. This release also loads NemoChonk Nano Compact H104 directly on Apple Silicon with one Metal slot, adds `runner derive --protect-spine`, `--kld-mode full-vocab-f64` and `--task` paired evaluation, and supports `--draft-conf-min` draft truncation plus `O(1)` `LFM2` `ShortConv` speculative rollback. See the [CHANGELOG](CHANGELOG.md) for model limits and test results.
>
> **Version `1.31.0`.** The command line, the HTTP API, the record formats and
> the model files that load stay compatible across 1.x
> ([versioning policy](docs/versioning.md)). This page is the overview;
> every flag, endpoint, limit and measurement is in the [manual](MANUAL.md).

**On this page:** [Quick start](#quick-start) ·
[Measured speed & capabilities](#speed) · [Model files](#files) ·
[Will it fit](#fit) · [Vision](#vision) ·
[Make your own file](#models-and-conversion) ·
[Long contexts (`1M`)](#long-contexts) · [Idle memory](#designed-to-stay-on) ·
[Tool calls & agents](#truncation) · [Training](#adaptation) ·
[Validated models](#validated-models) · [Also in the box](#more) ·
[Prove what a model did](#record-and-verify-a-run) ·
[All commands](MANUAL.md#command-line-reference)

<a id="quick-start"></a>
<a id="sixty-seconds-to-a-served-model"></a>
## <img src="site/assets/readme-section.svg" width="8" height="24" alt=""> Quick start

**1. Download Runner** (macOS on Apple Silicon shown;
[Linux, Windows and checksum steps](MANUAL.md#quick-start)):

```sh
curl -LO https://github.com/Joakimpalm-Zen/xyntetik-runner/releases/latest/download/runner-macos-arm64
chmod +x runner-macos-arm64 && mv runner-macos-arm64 runner
```

Or install via Homebrew (macOS on Apple Silicon, Linux on x86-64), which places
the released `runner` binary on your `PATH`:

```sh
brew trust --formula joakimpalm-zen/xyntetik/xyntetik-runner
brew install joakimpalm-zen/xyntetik/xyntetik-runner
```

**2. Start a model.** Runner downloads it, verifies its SHA-256 against Hugging
Face and serves it on `http://127.0.0.1:8080`:

```sh
# 26B looped MoE whole on a 16 GB GPU or 24+ GB Mac (14.9 GB, uniform NVFP4 experts)
./runner -hf Joakimpalm-Zen/Inkling-2-Mini-selective-Q4_K-expNVFP4-GGUF --serve
# 35B MoE whole on a 16 GB GPU (11.5 GB Q4_0 PLE in RAM) or 32+ GB Mac (26.1 GB, 1 file)
./runner -hf Joakimpalm-Zen/Qwen4-35B-A3B-Q4_0-PLE-Q4_K-IQ3-recovered-GGUF --serve
# 95B MoE on a 16 GB GPU + 64 GB RAM or 96+ GB Mac (55.1 GB; or 41.7 GB selective for 64 GB Macs)
./runner -hf Joakimpalm-Zen/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-GGUF --serve
# 8 GB machine starter (3.6 GB)
./runner -hf ibm-granite/granite-4.1-3b-GGUF:Q8_0 --serve
```

On macOS 15 or later and on NVIDIA CUDA GPUs, GPU acceleration is used
automatically across all four Tier 1 families (including resident Metal 4 and
CUDA `inkling2_loop`, automatic `q8` KV on Inkling 2 at `-c 32k` and up, and
mixed-precision `nemochonk`; pass `--gpu off` or `RUNNER_INKLING2_CUDA=0` to
force CPU). Context and batch flags accept `k` and `m` shorthands (`-c 64k`,
`-c 1m`, `-b 2k`). Not sure what fits your machine?
[Check in seconds before downloading](#fit).

**3. Send a request** (or chat directly in the terminal with `./runner -m model.gguf -i`):

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in one sentence."}]}'
```

<a id="serving-and-apis"></a>**4. Connect your coding agent or app.** The
server speaks OpenAI Chat Completions, Responses, Completions, Embeddings and
Anthropic Messages, translating each model family's native tool-call and
thinking format. OpenCode, Claude Code, Codex CLI, Continue, Cline and pi are
tested against it every release.
[Coding-agent setup](MANUAL.md#coding-agent-evidence) ·
[Endpoints](MANUAL.md#endpoints)

<a id="measured-speed-and-what-runner-adds"></a>
<a id="speed"></a>
## <img src="site/assets/readme-section.svg" width="8" height="24" alt=""> Measured speed

[Runner's 1.30.0 release](docs/benchmarks.md)
processed a 512-token prompt and generated 64 tokens without a draft model.
Each pair shows **prompt processing / generation** in tokens per second,
using the median of three runs. Compare devices on the same row to keep
the model file fixed.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="site/assets/readme-speed-dark.svg">
    <img src="site/assets/readme-speed-light.svg" alt="Runner's 1.30.0 release median prefill and decode in tokens per second, in order for Apple M5 at 8K, RTX 5060 Ti at 8K and RTX 5060 Ti at 1M capacity. Inkling 2 Mini 1,015/65.5, 1,084/72.4, 1,082/72.4. Qwen4 35B-A3B 2,018/107.8, 880/85.8, 653/68.2. Muse Glimmer 1.5 30B 755/24.6, 492/12.7, 404/12.4. NemoChonk Nano 95B Q8_0 · MXFP4 276/52.9, 278/43.3, unmeasured. NemoChonk Nano 95B Q4_K · MXFP4 · IQ3_XXS unmeasured, 185/46.4, 183/46.2." width="760">
  </picture>
</p>

At 8K, Qwen4 generated **107.8 tokens/s on Apple M5** and **85.8 tokens/s
on the RTX 5060 Ti**. Nano Q8 generated **52.9** and **43.3 tokens/s**
respectively. Nano prompt processing varied widely across runs.

The Apple M5 had 128 GB of unified memory. The Linux system paired 16 GB
of VRAM with 64 GB of RAM. Runner split the Nano experts between GPU and
CPU on Linux. On the Mac, all 512 experts per layer fit on the GPU.

**1M** sets the context limit to 1,048,576 tokens. These runs show how
fast a short request completes at that setting. Generation can slow as
the cache fills.

[All runs, hardware placement and reproduction commands](docs/benchmarks.md#runner-1300)
· [Model files and fidelity measurements](#files)
· [Float32 reference comparisons](docs/golden-pass-2026-10-25.md)

<a id="files"></a>
<a id="published-artifacts"></a>
## <img src="https://huggingface.co/front/assets/huggingface_logo-noborder.svg" width="30" height="28" alt="Hugging Face"> The Xyntetik-Lab on Hugging Face

Every published artifact ships with its provenance sidecar, SHA-256 manifest
and measured float32 fidelity — including the experiments that missed the bar.
**[Browse the lab](https://huggingface.co/Joakimpalm-Zen)** or start with the
[Xyntetik-Runner releases collection](https://huggingface.co/collections/Joakimpalm-Zen/runner-releases-6aa98baaed03bba0e8a561ae):

**Flagship files to run**

- **Inkling 2 Mini on a 16 GB GPU or 24+ GB Mac.**
  [`Inkling-2-Mini-selective-Q4_K-expNVFP4-GGUF`](https://huggingface.co/Joakimpalm-Zen/Inkling-2-Mini-selective-Q4_K-expNVFP4-GGUF)
  (`14.89 GB`) keeps all 48 expert applications in uniform `NVFP4` so resident
  GPU decode (`step=on`) engages on both CUDA (`-c 32768`) and Metal 4
  (`-c 65536`), passing the float32 bar on raw and chat alike. For tighter VRAM
  budgets on 16 GB cards, [`selective-Q6_K-expIQ3_XXS-mix`](https://huggingface.co/Joakimpalm-Zen/Inkling-2-Mini-selective-Q6_K-expIQ3_XXS-mix-GGUF)
  (`12.22 GB`, `102,400` context, [record](docs/compat-reports/inkling2-mini-selective-q6_k-expiq3_xxs-mix-2026-12-08/README.md))
  and [`selective-Q6_K-expNVFP4-mix`](https://huggingface.co/Joakimpalm-Zen/Inkling-2-Mini-selective-Q6_K-expNVFP4-mix-GGUF)
  (`14.30 GB`, `64K` context) trade resident-step speed for extra dense-layer
  headroom.
- **Qwen4-35B-A3B on 16 GB GPUs and 32 GB Macs.**
  [`Qwen4-35B-A3B-Q4_0-PLE-Q4_K-IQ3-recovered-GGUF`](https://huggingface.co/Joakimpalm-Zen/Qwen4-35B-A3B-Q4_0-PLE-Q4_K-IQ3-recovered-GGUF)
  (`26.09 GB`, single file) shrinks the host-gathered Engram table to `11.52 GB`
  `Q4_0` while placing all `40/40` layers in `14.16 GB` of GPU memory. On hosts
  with 64+ GB RAM, choose two-part [`v9A`](https://huggingface.co/Joakimpalm-Zen/Qwen4-35B-A3B-IQ3-640K-recovered-GGUF)
  (`37.08 GB`, `640K` configured, passes the float32 bar on `32K` code) or
  [`v7U`](https://huggingface.co/Joakimpalm-Zen/Qwen4-35B-A3B-IQ2_S-IQ3-mix-recovered-GGUF)
  (`36.58 GB`, `1M` configured; [fidelity record](docs/compat-reports/qwen4-recovered-2026-12-14/README.md)).
- **NemoChonk Nano 95B-A7B + Pixtral vision on 64 GB Macs and 16 GB GPUs.**
  [`NemoChonk-Nano-95B-A7B-Preview-selective-Q4_K-MXFP4-IQ3_XXS-GGUF`](https://huggingface.co/Joakimpalm-Zen/NemoChonk-Nano-95B-A7B-Preview-selective-Q4_K-MXFP4-IQ3_XXS-GGUF)
  (`41.70 GB`, unpruned 512 experts, bundled with the lossless `3.34 GB` `BF16`
  Pixtral `mmproj`) cuts mapped host RAM by `13.2 GB` to fit 64 GB Macs and `1M`
  context + `--draft mtp` on 16 GB CUDA + 64 GB RAM. On 96+ GB hosts,
  [`Q8_0-MXFP4`](https://huggingface.co/Joakimpalm-Zen/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-GGUF)
  (`55.11 GB`, [record](docs/compat-reports/nemochonk-2026-12-18/README.md))
  reaches `0.0034` mean KLD against the float32 reference and pairs with the
  same Pixtral `mmproj`.
  [Nano Compact](https://huggingface.co/Joakimpalm-Zen/NemoChonk-Nano-95B-A7B-Preview-Compact-GGUF) offers N4B (keeping its MTP block, compatible back to Runner's 1.30.0 release) and H104 for
  lower host memory use on Apple Silicon; Runner 1.31.0 loads H104
  directly with one Metal slot and `--hot-experts 104 --no-mtp`.
  [Setup and trade-offs](MANUAL.md#nano-compact-on-apple-silicon) ·
  [H104 measurements on Apple M5](docs/benchmarks.md#nano-h104-metal).
- **Kimi-K3.1-Pro for local batch work on a single SSD.**
  The [unpruned 2.8T pack](https://huggingface.co/Joakimpalm-Zen/Kimi-K3.1-Pro-Q6K-IQ3XXS-DSpark-Runner)
  totals 1,094.34 GB across 25 shards with a five-layer DSpark drafter and a
  separate BF16 MoonViT-V2 projector. Point `-m` at shard 1. Runner splits the
  protected Q6_K/Q8_0/BF16 spine between VRAM and RAM and streams IQ3_XXS
  experts from NVMe using `O_DIRECT` and `io_uring` on Linux.
  Development runs on an RTX 5060 Ti 16 GB with 64 GB DDR5 and one 2 TB
  Gen4 SSD reached 0.39 tok/s cold (16 tokens) and 0.43 tok/s warm (64 tokens).
  [Prefill reached 3.20 tok/s for 2,048 tokens](docs/benchmarks.md#kimi-single-ssd).
- **Muse Glimmer 1.5 30B, block-ranked by `runner derive`.**
  [`Muse-Glimmer-1.5-30B-derive-GGUF`](https://huggingface.co/Joakimpalm-Zen/Muse-Glimmer-1.5-30B-derive-GGUF)
  (`17.95 GB`) keeps early and tail blocks at `Q5_K` and interior blocks at
  `Q4_K` so fused `0-ULP` SwiGLU decode runs on every layer while reading
  `0.0150` mean KLD (`99.83%` margin-qualified top-1) against the `BF16` parent.
- **Distilled and scale-recovered specialists.**
  [Kvist-14B](https://huggingface.co/collections/Joakimpalm-Zen/xyntetik-kvist-distilled-agents-6ab9f930af19ca84df9ebf6b)
  solves 57 of 60 held-out agent tool tasks its 30B parent solves on a 24 GB
  card, and [`Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered-GGUF`](https://huggingface.co/Joakimpalm-Zen/Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered-GGUF)
  (`11.77 GB`) fits a 27B model whole on a 16 GB card with retrained block scales.

See the [Metal chat report](docs/compat-reports/inkling2-qwen4-metal-2026-12-12/README.md),
the [validated model roster](docs/model-support.md#overview) and the
[support matrix](MANUAL.md#support-matrix) for per-file envelopes.

**Research records:**
[Model Surgery & Scale Recovery](https://huggingface.co/collections/Joakimpalm-Zen/xyntetik-research-model-surgery-and-scale-recovery-6aa98bab0ecb9723f310c770) (nine preregistered decoder cuts on Muse-Glimmer-30B, up to 6.34% removed inside the fidelity bar) ·
[Qwen3.8-Flash-Next MTP draft head](https://huggingface.co/Joakimpalm-Zen/Qwen3.8-Flash-Next-MTP-GGUF) (the missing BF16-sourced draft head, 69–82% acceptance) ·
[GENESIS](https://huggingface.co/collections/Joakimpalm-Zen/xyntetik-research-genesis-6abcfa50b6707dec9bfee356) (eighteen preregistered zero-human-text self-play studies, failures included).

<a id="fit"></a>
<a id="runtime-and-hardware"></a>
## <img src="site/assets/readme-section.svg" width="8" height="24" alt=""> Know whether a model fits before you download it

Fetching 20–50 GB only to hit an out-of-memory crash wastes time and bandwidth.
Everything needed to compute placement is in a GGUF file's header. Fetch the
first 16 MB and ask `--info fit`:

```sh
curl -r 0-16777215 -L -o head.gguf \
  https://huggingface.co/ORG/REPO/resolve/main/MODEL.gguf
./runner -m head.gguf --info fit -c 16384
```

```console
  gpu           NVIDIA GeForce RTX 3070, offload budget 6.95 GiB right now
  split         f16: 35 of 40 layers on the GPU, 1.22 GiB in RAM  | --kv q8: 39 of 40 layers on the GPU, 0.47 GiB in RAM  | ...
  verdict       FITS — 35 of 40 layers on the GPU, 6.53 GiB of RAM to spare at ctx 16384
```

Across 72 tested configurations on an RTX 3070 (six models, two context sizes,
four KV formats), `--info fit` predicted the exact GPU/CPU layer split the
loader chose in 70 cases and was one layer conservative in the remaining two.
Use `./runner recommend` to list supported files that fit this machine offline,
`./runner --info caps` to inspect compiled backends and hardware budgets, and
`./runner -m model.gguf --info doctor` to probe a loaded file.
[Details](MANUAL.md#cli-recommend) ·
[How the verdict is computed](MANUAL.md#deciding-before-you-download)

<a id="vision"></a>
## <img src="site/assets/readme-section.svg" width="8" height="24" alt=""> Native multimodal vision without Python

Runner decodes PNG, JPEG, PPM and BMP in C. Five vision encoders run on CPU,
CUDA and Metal. They cover Inkling 2 (`inkling2v`), Qwen4 (`qwen3vl_merger`
with 3D M-RoPE), NemoChonk (Pixtral), Muse Glimmer 1.5 and Kimi-K3.1-Pro
(`kimi-k3`, MoonViT-V2 with PatchMergerMLPV2). On Apple Silicon, Kimi
processes images on Metal and runs its text layers on the CPU.

```sh
# CLI image turn (auto-discovers a unique sibling *mmproj*.gguf beside -m or in -hf; --no-mmproj opts out)
./runner -m model.gguf --image diagram.png \
  -p "Summarize the architecture shown in this diagram."

# Multimodal HTTP server (spell --mmproj explicitly when choosing among multiple projectors)
./runner -m model.gguf --mmproj mmproj.gguf --serve
```

On Apple M5, Inkling 2, Qwen4, Pixtral and Muse reached cosine similarity
`>= 0.999999998` against float32 reference embeddings in 16.6, 35.0, 113.0
and 118.1 ms respectively. In a separate [MoonViT-V2 check](docs/benchmarks.md#kimi-single-ssd),
CPU and CUDA each scored `1.000000` against PyTorch float32 across 600 visual
tokens. CUDA can stream vision layers in under 40 MiB of workspace when
the text model fills a 16 GB card.

<a id="models-and-conversion"></a>
<a id="derive"></a>
## <img src="site/assets/readme-section.svg" width="8" height="24" alt=""> Make your own model file, measured

A [17.1 GB Qwen3-30B-A3B file](https://huggingface.co/Joakimpalm-Zen/Qwen3-30B-A3B-derive-GGUF)
came from one `runner derive` command, scored against Qwen's float32 checkpoint
(2026-11-02) and carded automatically. It is 1.45 GB smaller than Qwen's
official 4-bit GGUF and passes the float32 fidelity bar that file misses:
`0.0290` mean KLD and `99.01%` margin-qualified top-1 versus `0.0909` and
`94.80%`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="site/assets/readme-derive-process-dark.svg">
    <img src="site/assets/readme-derive-process-light.svg" alt="runner derive makes the selective-precision file, measures it against the publisher's float32 model and writes its card and provenance record" width="640">
  </picture>
</p>

Instead of squeezing every tensor by a fixed rule, `runner derive` ranks which
blocks or tensors tolerate lower precision with the least error per byte saved,
writes the GGUF, measures its KL divergence and top-1 agreement against the
reference model, and emits its card and `.derive.json` receipt:

```sh
./runner derive -m Qwen3-30B-A3B-Q8_0.gguf -o out.gguf --target-size 17106040320 \
    --high q4_0 --low q3_k --match _exps --imatrix Qwen_Qwen3-30B-A3B.imatrix \
    --reference hf:./Qwen3-30B-A3B --reference-arg --upcast-at-use
```

<p align="center">
  <a href="https://huggingface.co/Joakimpalm-Zen/Qwen3-30B-A3B-derive-GGUF"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="site/assets/readme-derive-result-dark.svg">
    <img src="site/assets/readme-derive-result-light.svg" alt="Three Qwen3-30B-A3B files against Qwen's float32 model over 2,000 positions: official Q4_K_M at 18.56 GB reads 0.0909 mean KLD, selective 17.99 GB reads 0.0279, and derive 17.11 GB reads 0.0290" width="640">
  </picture></a>
</p>

Add [`--task answers.json`](MANUAL.md#cli-derive) to see which answers a
rewrite lost and gained on your own one-token questions. The card reports
those counts separately from the quality verdict. Use `--compare` to pair
KL results measured with the same estimator, reference and window.

[The record](docs/compat-reports/qwen3-30b-a3b-derive-2026-11-02/README.md) ·
[`runner derive` options](MANUAL.md#cli-derive) ·
[Quantizer byte checks](tests/fixtures/quant-golden/README.md)

**Direct surgery and selective plans.** Every primitive underneath `derive` also
runs standalone: `--type-plan` assigns per-tensor formats (building an
[8.99 GB Mellum 2.1 file](https://huggingface.co/Joakimpalm-Zen/Mellum2.1-12B-A2.5B-Thinking-selective-Q8_0-expQ5_K-GGUF)
at `0.0293` KLD / `98.74%` margin-qualified top-1 where upstream `Q4_K_M` reads
`0.1172`), `--prune-experts` trims cold MoE experts, `--remove-sublayer` drops a
block's attention or FFN branch, and `runner derive` converts
NemoChonk safetensors directly into hot-`MXFP4` + warm-`IQ3_XXS` selective GGUFs:

```sh
./runner -m model-Q8_0.gguf --rewrite out.gguf --type-plan plan.json
./runner -m model.gguf --rewrite pruned.gguf --prune-experts keep.json
./runner -m model.gguf --rewrite cut.gguf --remove-sublayer attn:48
```

[Plan formats](MANUAL.md#models-and-conversion)

<a id="long-contexts"></a>
## <img src="site/assets/readme-section.svg" width="8" height="24" alt=""> From 32K to 1,048,576 tokens on a 16 GB card

Long repository sessions fail when the KV cache crowds weights off the GPU.
Runner attacks KV memory on three levels so weights stay resident:

1. **Asymmetric and 4-bit KV quantization (`--kv q8`, `--kv k8v4`, `--kv fp4`).**
   `--kv k8v4` keeps 8-bit keys (where attention routing is sensitive) and 4-bit
   values in ~41% of `f16` cache bytes, matching `f16` on 100% of clear-cut
   tokens across three 4B–30B models (500 positions each).
2. **Sliding-window ring allocation (`--kv-ring`).** Hybrid models with local
   sliding layers allocate only each local layer's window instead of `n_ctx`
   rows, with identical output ([`--kv-ring`](MANUAL.md#cli-kv-ring)).
3. **Paged QSA, elastic KV-to-MoE VRAM lending & zero-copy UVA global arenas.**
   When global attention arenas exceed remaining VRAM up to `-c 1048576` (`1M`),
   Runner automatically pages QSA indexes (keeping `40/40` Qwen4 layers on a
   16 GB GPU at `32K`–`1M`), maps Inkling 2 global KV rings into pinned
   zero-copy host memory, and pages NemoChonk trunk FP8 + MTP BF16 Sparse-MQA
   into `16K` slabs so unused GDDR7 lends `0-ULP` capacity to up to `132/512`
   experts/layer (and `RUNNER_MOE_KV_LEND=1` lends unused flat KV tails to
   `--cpu-moe` experts with LIFO eviction).

```sh
./runner -m model.gguf --serve -c 64k --kv k8v4
# 1,048,576-token (1M) context on a 16 GB GPU + 64 GB RAM:
./runner -m Qwen4-35B-A3B-Q4_0-PLE-Q4_K-IQ3-recovered.gguf --serve -c 1m --kv fp4
```

Run `--info fit -c 1m` first to inspect exact VRAM and host-RAM budgets on
your hardware. [Cache formats and measured cost](MANUAL.md#long-contexts)

<a id="designed-to-stay-on"></a>
## <img src="site/assets/readme-section.svg" width="8" height="24" alt=""> A server that gives your memory back

A 63 GB model, loaded and idle on a 128 GB Apple Silicon Mac, holds **35 MB** of
wired memory under Runner and **60.8 GB** under llama-server (measured
2026-09-01). On an 8 GB Apple M1 it is **8 MB** against **3,819 MB**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="site/assets/readme-idle-dark.svg">
    <img src="site/assets/readme-idle-light.svg" alt="Wired memory with a 63 GB model loaded and idle: Runner 35 MB on a 0 to 40 MB scale, llama-server 60.8 GB off the scale" width="440">
  </picture>
</p>

Because a local model server shares the machine you compile and browse on,
Runner maps weights so the OS can reclaim pages under memory pressure, supports
idle TTL unloading, and coordinates multi-server GPU sharing:

```sh
./runner -m model.gguf --serve --ttl 300                       # unload after 5 idle minutes
curl -X POST http://127.0.0.1:8080/unload                      # release memory immediately
./runner -m second.gguf --serve --port 8081 --wait-for-vram    # queue cleanly for a busy GPU
```

[Idle measurements](MANUAL.md#designed-to-stay-on) ·
[Sharing a GPU](MANUAL.md#resource-control)

<a id="truncation"></a>
## <img src="site/assets/readme-section.svg" width="8" height="24" alt=""> Agent turns and tool calls that survive real limits

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="site/assets/readme-toolcalls-dark.svg">
  <img align="right" src="site/assets/readme-toolcalls-light.svg" alt="One truncated tool call across six engines: only Runner returns a usable call below the control budget" width="360">
</picture>

Coding agents fail in local inference for three practical reasons: a tool call
is cut in half by `max_tokens`, a reasoning trace burns the whole context
budget before answering, or generation falls into a repetition loop. Runner
handles all three inside the server:

- **Truncated JSON tool-call closure.** Tested across six engines
  (Runner, vLLM, llama.cpp, Ollama, TensorRT-LLM and SGLang) on a tool call cut
  short at every budget from 1 to 16 tokens, Runner was the only engine to
  return an executable schema-valid call at every budget, recording synthesized
  fields in `runner_telemetry.closure`.
  [Method and raw responses](docs/truncation-benchmark.md) · [Details](MANUAL.md#truncation)
- **Optional Qwen tool calls.** Set `"conditional_tool_calls": true` in
  Chat Completions to allow prose and enforce the declared schema once a
  Qwen XML function opens. A cut call is discarded without filling in arguments.
  [Supported templates and limits](MANUAL.md#conditional-tool-calls)
- <a id="reasoning-budget"></a><a id="loop-guard"></a>**Bounded thinking and
  loop recovery.** `--reasoning-budget 512` caps tokens spent inside thinking
  blocks so the model transitions to its final answer or tool call, and
  `--loop-guard` stops repetitive degenerate turns cleanly.
  [Reasoning budget](MANUAL.md#reasoning-budget) · [Loop guard](MANUAL.md#loop-guard)
- <a id="structured-output"></a>**Schema-guaranteed JSON.** `--json`,
  `--json FILE` and `response_format` enforce arbitrary JSON schemas (including
  `const`-discriminated `oneOf` unions), and `"confirm_below": 0.8` flags
  low-confidence structured decisions for human review.
  [Structured output](MANUAL.md#structured-output)

```sh
./runner -m model.gguf --serve --reasoning-budget 1024 --loop-guard
```

<a id="adaptation"></a>
## <img src="site/assets/readme-section.svg" width="8" height="24" alt=""> Train the model file you actually serve

Runner trains a LoRA adapter directly through the quantized GGUF you deploy — in
the same C binary, with no Python stack and no train/serve numerical mismatch.
On Qwen3-4B at 4 bits, exact tool calls on a held-out set rose from `0.69` to
`1.00` in 316 steps; two runs wrote the exact same adapter SHA-256, an
independent tester reproduced those bytes on a Tesla T4, and stock llama.cpp
scores the resulting adapter at the same `1.00`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="site/assets/readme-train-dark.svg">
    <img src="site/assets/readme-train-light.svg" alt="Runner trains an adapter directly through the 4-bit file it serves and serves or merges it on that exact file" width="640">
  </picture>
</p>

`--train-gpu` offloads weight products to CUDA (~10 s/step on a consumer NVIDIA
GPU vs 90 s on CPU for a 7B model) or Apple Silicon Metal, covering dense
models, Qwen3.5/Clef hybrids and attention adapters on supported sparse MoEs.
**Kimi text LoRA runs on CPU.** Use `--gpu off` and omit `--train-gpu`.
Its routers and experts stay frozen.

All [five vision encoders](#vision) support `--vision-lora all|projector|off`
with `"image"` or `"images"` in JSONL rows. Use `projector` to leave the
vision tower frozen.

Fixed `--lora` and per-request `--adapter` deltas run directly on the GPU across dense models,
Inkling 2 (CUDA & Metal), NemoChonk (`sm_120+` CUDA & Metal) and Qwen4 (Metal),
and `--merge-lora` folds joint or single-domain adapters into either `model.gguf`
or `mmproj.gguf`:

```sh
./runner train data.jsonl -m base-Q4_K_M.gguf --steps 200 \
  --lora-rank 8 --train-gpu --out adapter.gguf
# Joint text and vision training with GPU offload on a supported model:
./runner train vlm.jsonl -m model.gguf --mmproj mmproj.gguf \
  --vision-lora all --train-gpu --out vlm-adapter.gguf
./runner -m model.gguf --mmproj mmproj.gguf --lora vlm-adapter.gguf --serve
```

[Train-serve parity vs vLLM and transformers](docs/train-serve-mismatch-2026-11.md) ·
[LoRA guide](docs/lora.md) ·
[Walkthrough](docs/train-lora-on-quantized-gguf.md) ·
[Coverage and limits](MANUAL.md#adaptation)

<a id="validated-models"></a>
## <img src="site/assets/readme-section.svg" width="8" height="24" alt=""> Actively validated models

Runner keeps loading every model the [support matrix](MANUAL.md#support-matrix)
admits; the validated files compare a greedy reply byte for byte with its
class-specific pin, recording the device class, date and Runner version.

[The validated files by family, what each row claims, every file's full envelope and how to run the check](docs/model-support.md#overview)

<a id="more"></a>
## Also in the box

| Area | Included in the same binary | Reference |
|---|---|---|
| **Inference & placement** | Speculative, DFlash2 & MTP drafting (`--draft small.gguf`, `--draft dflash2-dir`, `--draft mtp`, `--draft lookup`), MoE host expert offload (`--cpu-moe`), and zero-merge loading of multi-part split GGUFs | [Drafting](MANUAL.md#draft-defaults) · [Placement](MANUAL.md#placement-and-memory) · [Files](MANUAL.md#models-and-conversion) |
| **Serving, sessions & ops** | In-place document reranking (`POST /v1/rerank`), Prometheus `/metrics`, pause/resume session images (`--sessions DIR`), offline SHA-256 cache listing (`./runner cached`), and a tested [Caddy/Compose TLS front](docs/reverse-proxy.md) | [Endpoints](MANUAL.md#endpoints) · [Metrics](MANUAL.md#health-and-metrics) · [Sessions](docs/session-images.md) · [Cache](MANUAL.md#cli-cached) |
| **Ecosystem, admission & precision** | Container image (`ghcr.io/joakimpalm-zen/xyntetik-runner`), [Python](python/README.md) & [TypeScript](clients/typescript/README.md) clients, strict SHA-256 `-hf` admission across 32 admitted architecture labels and 24 weight formats (unknown models refused by name, never guessed), and 20/23 float32 reference wins across 12 families | [Container](MANUAL.md#container-image) · [Support matrix](MANUAL.md#support-matrix) · [Golden pass](docs/golden-pass-2026-10-25.md) · [Speed tables](docs/benchmarks.md) · [Measure a quant](docs/measure-a-quantized-file.md) |

<a id="all-commands"></a>**Every command and flag:** see the
[command-line reference](MANUAL.md#command-line-reference), the
[API reference](MANUAL.md#serving-and-apis), or `./runner --help`.

<a id="record-and-verify-a-run"></a>
## Prove what a model did

A plain text log cannot prove what a model actually generated. Runner records,
signs and replays runs — including tool calls, grammar constraints and
budget/guard stops — and `runner attest lineage` walks any served receipt or
derived GGUF back to its base checkpoint by SHA-256 (`scripts/audit-demo.sh`
signs, replays and rejects three forgeries in under a minute):

```sh
./runner -m model.gguf -p "Say hello in one sentence." -s 42 --record run.json
./runner -m model.gguf --verify run.json     # VERIFIED, DIVERGED or UNVERIFIABLE
```

[Lineage walkthrough](docs/lineage-walkthrough.md) ·
[Receipts, evidence packs, signatures and watermarks](MANUAL.md#record-and-verify-a-run) ·
[Determinism scope](docs/determinism-scope.md)

<a id="build-and-platforms"></a>
## Build from source

```sh
git clone https://github.com/Joakimpalm-Zen/xyntetik-runner
cd xyntetik-runner
make
./runner --version   # -> runner 1.31.0
```

Builds cleanly on Linux, macOS and Windows. NVIDIA GPUs use the embedded PTX via
any CUDA 13.0+ driver (R580 series or newer) — no CUDA toolkit is required to
build or run. [Builds and platforms](MANUAL.md#build-and-platforms)

## Support the project

Xyntetik Runner is independent, built in Sweden, and **free forever under
Apache 2.0**. If the engine or one of our published model files saves you time
or hardware, a one-off contribution via Stripe funds hardware and measurement
time for the next one — no tiers and no gated features.
[What contributions enable](https://xyntetik.com/support/)

<p align="center">
  <a href="https://buy.stripe.com/9B69AUddpdx9auHgP27N600"><img src="site/assets/support-button.svg" alt="Support this work" height="44"></a>
</p>

Ran a file or the engine on your hardware? Open a
[result report](https://github.com/Joakimpalm-Zen/xyntetik-runner/issues/new?template=result_report.yml)
(credited in [community results](docs/community-results.md)); for bugs, include
`runner --version`, `runner --info caps`, the exact filename and load log. See
[SECURITY.md](SECURITY.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[Apache 2.0](LICENSE).

Third-party code is listed file by file in [NOTICE](NOTICE): the GGUF block
layouts, the quantizers and dequantizers and the xIELU activation ported from
ggml and llama.cpp under the MIT License ([LICENSES/ggml-MIT.txt](LICENSES/ggml-MIT.txt)), the signing
subset of TweetNaCl (public domain) in `src/ed25519.c`, and the ML-DSA-44
reference implementation from pq-crystals/dilithium (public domain / CC0,
also Apache 2.0) in `src/mldsa/`.
