# Changelog

Current release and unreleased changes. Compatibility follows the
[versioning policy](docs/versioning.md).

Older releases (v1.11.0 and earlier) are preserved in the
[changelog archive](docs/changelog-archive.md).

Changes merged since the last release wait in [changes/](changes/README.md), one
file each, until the release folds them in below. Add a new entry there, not here.

## Unreleased

## v1.31.0 - 2026-12-31

Runner 1.31.0 adds 3-tier `Kimi-K3.1-Pro` (`kimi`) inference, conversion, `MoonViT-V2` vision, embedded `DSpark` drafting and LoRA training across VRAM, host DDR5 caches and `O_DIRECT` `io_uring` NVMe streaming, loads NemoChonk Nano Compact H104 directly on Apple Silicon, and expands `runner derive` and confidence-gated speculative decoding.

### What changed

- **Kimi-K3.1-Pro (`kimi`) 3-tier inference, foundry and training.** Added native support for `moonshotai/Kimi-K3.1-Pro` (`kimi-k2` BPE pre-tokenization, `kimi-k3` XTML chat and tool templates, `KDA` linear attention, `Gated DSA` `top-2048` absorbed NoPE MLA, `AttnRes` depth mixers, `SiTU` shared experts and `Stable LatentMoE`), single-pass single/multipart `runner derive` safetensors conversion with `kimi-k3.1-pro` license propagation and typed `2.8T` cold-bundle GGUF headers, sub-`IQ3_XXS` block-32 Walsh-Hadamard + 2-stage Gosset `Dual-E8` + 2-plane `rANS` cold capsules (`KIMI_EXP_DUAL_E8`), embedded 5-layer `Kimi-K3.1-Pro-DSpark` `W <= 16` 2-block chained speculative drafting with `[D + MR, 1]` `ConfidenceHead` Bellman gating and compact 3-slot + input-replay `KDA` rollback, and CPU LoRA cross-entropy training (`tests/test_kimi.c`, `tests/test_kimi_reference.py`).
- **Kimi-K3.1-Pro acceleration, multi-path NVMe streaming and spine sidecars.** Added horizontal tensor-granular VRAM packing with `plat_release_pages` host `mmap` deduplication, `N > 16` layer-major prompt prefill with single-HtoD spine staging, parallel 96-head `KDA` recurrence and once-per-layer `Gated DSA` `f16` KV unpacking, dynamic NVIDIA Blackwell `sm_120a` `mxf8f6f4.block_scale` Tensor Core GEMMs plus device `KDA` and `Gated DSA` prefill kernels (retaining portable `sm_86` PTX elsewhere), 128-slot LBA-sorted `O_DIRECT` `io_uring` + Direct-to-LRU DMA + dual-stream CUDA / work-stealing CPU overlap, unequal per-layer `W-TinyLFU` caching with `RUNNER_KIMI_WORKSET` persistent `KMWS0001` startup pre-warming, RAID-free multi-directory shard and `.kmstripe` striping (`RUNNER_KIMI_STRIPE_DIRS`) bound to `split.shard_id`, deterministic Prefetch-Steered Routing (`RUNNER_KIMI_PSR_TAU`), `APRO-MoE` progressive Plane-0 reads (`RUNNER_KIMI_APRO_TAU`), `SeqMoE` cross-shard lookahead prefetching (`RUNNER_KIMI_SEQMOE`), `LR-AttnRes` (`RUNNER_KIMI_LR_ATTNRES`), and `RUNNER_KIMI_SPINE_OVERRIDE` companion Zone-1 spine sidecar overlays (`ASVD`, `SVDP`, asymmetric GPTQ types).
- **Kimi-K3.1-Pro `MoonViT-V2` vision (`kimi-k3`).** Added native `--mmproj` and `--vision-lora` support across CPU, CUDA and Metal for `MoonViT-V2` + `PatchMergerMLPV2`, including non-square `qkv_dim != n_embd` ViT attention, interleaved `(x_cis, y_cis)` 2D RoPE, post-resize 8x8 chessboard alpha compositing, NaViT right/bottom zero-padding, `<|media_begin|>image WxH<|media_content|><|media_pad|><|media_end|>` XTML prompt expansion, and `runner derive -m <Kimi-K3.1-Pro-dir> -o <*mmproj*.gguf>` conversion (`tests/test_vision_lora_grad.c`, `tests/test_kimi_reference.py`).
- **NemoChonk Nano Compact H104 on Apple Silicon.** Runner now loads NemoChonk Nano Compact H104 directly on Apple Silicon with one Metal slot, keeping 104 `MXFP4` experts per layer on the GPU while reading each CPU expert projection in its own `IQ2` or `IQ3` format ([MANUAL.md](MANUAL.md#nano-compact-on-apple-silicon)).
- **Model preparation, evaluation and cross-architecture primitives.** Added `runner derive --protect-spine` to hold non-routed attention, recurrent, indexer, router and shared/latent trunk tensors at `q6_k` or higher during mixed-precision MoE builds; `--kld-mode top20-floor2|full-vocab-f64` (plus `scripts/gold-logits.py --emit-ref-manifest`) for streaming float64 full-vocabulary KL divergence with explicit estimator, direction and reference reporting; and `runner derive --task FILE` (with `--task-parent RECORD`) for paired one-token accuracy gain/loss checks. Added fused `Q3_K` AVX2 and ARM64 NEON `vec_dot_multi` kernels, padded CUDA shared-memory tiles, portable `compute_86` embedded NemoChonk PTX across `sm_86`/`sm_89`/`sm_120`, per-device `RUNNER_MOE_WARM_SHARE=auto` PCIe/host calibration, recycled expert-cache anonymous slabs, and foundation 4 KiB `io_uring` (`src/uring_io.c`) and 12-bit chunked `rANS` (`src/rans.c`) primitives.
- **Confidence-gated drafting and LFM2 speculative rollback.** Added `--draft-conf-min P` early draft-chain truncation across MTP, standalone `--draft` and `DFlash2` drafters, and `O(1)` per-row `ShortConv` ring restoration for `LFM2` and `LFM2-MoE` hybrid verification.

### Behaviour changes

- `runner derive` with `--protect-spine` refuses recipes or `--embd-quant` overrides that place non-routed spine or embedding/head tensors below `q6_k`. Generic `quantize` and `merge` transformations strip `split.shard_id` alongside `split.no`, `split.count` and `split.tensors.count` when rewriting payloads.
- KL divergence reports now record the estimator, direction and reference explicitly; `--compare` refuses mismatched evidence, and pooled top-K lower bounds no longer receive full-vocabulary eligibility verdicts.
- Setting `RUNNER_KIMI_ASYNC_IO=1` enables non-deterministic asynchronous cold-expert completion order; Runner refuses `--record` and `--receipts` under that setting and classifies `--verify` as `UNVERIFIABLE` (exit status 3). Default `kimi` execution remains deterministic (`VERIFIED`).

### Gates

- Linux CUDA on the NVIDIA GeForce RTX 5060 Ti passed all 39 device checks including MoE replay, 13 smoke checks, the activation probe, all five NemoChonk device targets, `test-kimi`, the 1,971-token `Qwen3.5-4B-NVFP4` prefill check (`2,293.96 tokens/s` default vs `91.36 tokens/s` with `RUNNER_CUDA_TC_NVFP4=0`), both two-slot Inkling 2 Mini memory-pressure tests at 65,536 tokens (`16GB-96K` at `14,992 MiB` and `UD-Q8_K_XL` at `14,850 MiB` held constant across plain and squeezed runs), and the release suite (`5,014` passed, `592` listed skips, `76/76` C skips listed, zero unlisted skips). [Linux results](docs/device-runs-2026-12-31/linux-x86_64-cuda/release-1.31.0.md)
- Apple M5 passed all eight macOS gates (`5,349` Python tests passed, `257` listed skips, `52/52` C skips listed, zero unlisted skips, `576/576` API conformance tests with the optional SDKs, Gemma 4 E4B CPU compatibility, Metal server soak with `1,686` concurrent requests and zero findings, `5/5` real-file tolerance checks with zero twin refusals, and the canonical T3 Metal suite plus `12/12` compact-cache identity runs with `0.00 MiB` peak swap rise). [macOS results](docs/device-runs-2026-12-31/macos-arm64-metal/macos-gates.md)
- Both platforms passed all 26 offline CPU reference tests (`tests/test_gold_logits.py`). Linux replayed training across the checksum-verified 1.24.0 release binary, and the Ubuntu 24.04 compatibility candidate passed `GLIBC_2.38` startup and inference checks.
- All six Tier 1 files matched their committed Metal pins byte for byte on Apple M5 (plus `6/6` fresh-load CPU reproducibility controls), and `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf` matched its committed Linux CUDA and CPU pins on the Ubuntu 24.04 candidate binary (the other five Tier 1 files were not locally cached on the 2 TB Linux host alongside the `1.094 TB` Kimi pack and retain their 2026-12-27 1.30.0 Linux records).

### Known limits

- No physical Windows CUDA host was available for this release. Hosted Windows checks cover the build, unit and Python suites, release stamp and CPU smoke test, and `windows-x86_64-cuda` retains its 2026-12-21 1.27.0 device record.
- `kimi` (`Kimi-K3.1-Pro`) runs on CUDA (`sm_86+`, with `sm_120a` Tensor Core acceleration on `sm_120` GPUs) and CPU; Metal builds execute `kimi` text layers on CPU with buffered `pread` while supporting `MoonViT-V2` vision on Metal. Single-NVMe unpruned `Kimi-K3.1-Pro` cold-expert streaming is bounded by storage read bandwidth, and `kimi` LoRA training runs on the CPU with frozen routers and experts.
- NemoChonk Nano Compact H104 uses one Metal slot (`--hot-experts 104 --no-mtp`). DFlash2 requires Metal and a compatible checkpoint, NemoChonk MTP verifies at most three proposals per round on Metal, Inkling 2 does not support standalone lookup drafting, named contexts cannot include images, and DeepStack vision projectors remain unsupported. A separate standalone `T3=1` `test-train-gpu` diagnostic outside the release checklist remains red on a pre-existing scaled NVFP4 bias rounding difference (`fmaf` vs multiply-add).

## v1.30.0 - 2026-12-28

Runner 1.30.0 reduces repeated work when you serve conversations with images, run several requests at once, or use a draft model to generate text.

### What changed

- **Vision and adapters.** Train on JSONL rows with `image` or `images`, choose `--vision-lora all|projector|off`, and resume with the optimizer state intact. Runner tracks the projector and images for replay and can merge vision weights into the projector GGUF. You can stack up to eight LoRA adapters and select named adapters per request on supported CUDA routes.
- **Serving.** A server can reuse projected image embeddings across slots and count image tokens without running the vision encoder. It prefers idle slots with matching prompt prefixes. Inkling 2 and Qwen4 can share more prompt state across requests.
- **Speculative decoding.** On Apple Silicon, pass a compatible DFlash2 checkpoint to `--draft` to propose blocks of tokens. Metal verifies multiple positions together and restores state after a rejected draft. CUDA can replay verification batches using graphs. Prompt lookup can supply drafts from repeated text.
- **Memory and placement.** CUDA moves smaller sampling results back to the CPU and delays copying the KV cache until needed. NemoChonk can share GPU memory between expert weights and growing attention caches across slots. Qwen4 can switch to paged attention storage to keep more layers on the GPU. Inkling 2 reduces prompt scratch space and can split long contexts across GPU and host memory.
- **Model preparation.** Optional importance weighting for NVFP4 and refinement for Q4_K and Q5_K record the chosen recipe. Metal fixes grouped expert prefill after a scratch buffer grows. Transcript replay uses the recorded adapter scale even when a command-line scale differs.

### Behaviour changes

- Context and batch sizes accept binary suffixes such as `-c 64k`, `-c 1m` and `-b 1k`. Inkling 2 uses CUDA under `--gpu auto` when available. It chooses q8 KV at 32,768 tokens or more and can choose it at smaller sizes to keep the weights on the GPU. Set `--kv` to select a format explicitly.
- Image and server launches can discover a compatible sibling `*mmproj*.gguf` locally or with `-hf`. Use `--no-mmproj` to opt out. Interactive chat accepts images on the opening turn.
- The server can pause speculative decoding when it slows generation. Use `RUNNER_SPEC_ALWAYS=1` to keep drafting active. Set `cache_prompt` to false to bypass both prompt and image reuse for a request.

### Gates

- Linux passed all 39 CUDA device checks, 13 smoke checks, the activation probe, and both two-slot Inkling memory-pressure tests at 65,536 tokens. The Linux Python suite passed 4,995 tests. All skips matched the release list.
- Apple M5 passed all eight macOS gates, including 5,330 Python tests, 576 API conformance tests with the optional SDKs, a server soak with 1,679 concurrent requests, and the T3 Metal suite. All skips matched the release list.
- Both platforms passed all 25 offline CPU reference tests. Linux replayed training across the 1.24.0 boundary. The Ubuntu 24.04 candidate passed the glibc 2.38 startup and inference checks.
- All six Tier 1 files passed on CPU, CUDA and Metal. Four device-specific answers were updated after isolating changes to CUDA prompt processing and a Metal scale-buffer fix.

### Known limits

- No physical Windows CUDA host was available for this release. Hosted Windows checks cover the build, version and CPU smoke test.
- DFlash2 requires Metal and a compatible checkpoint. The draft width depends on the checkpoint and model. NemoChonk MTP verifies at most three proposals per round on Metal. Inkling 2 does not support standalone lookup drafting.
- Named contexts cannot include images. Vision LoRA supports the Inkling 2, Qwen4, Pixtral and Muse projector paths documented in the manual. DeepStack projectors are unsupported.

## v1.29.0 - 2026-12-25

Runner 1.29.0 adds Apple Silicon Metal 4 TensorOps across all four Tier 1 model families, native four-family `--mmproj` multimodal vision encoders across CPU, CUDA and Metal, `1,048,576`-token (`1M`) hybrid context admittance on 16 GB CUDA cards with 64 GB host RAM, and selective mixed-precision NemoChonk foundry builds with zero-sync `--draft mtp` drafting.

### What changed

- **Apple Silicon Metal 4 TensorOps and Tier 1 engines.** On Metal 4 capable Apple Silicon devices (`MTLGPUFamilyApple9` / `MTLGPUFamilyApple10` plus `MTLGPUFamilyMetal4`), Runner compiles a runtime-gated Metal 4.0 shader library (`src/kernels_mpp.metal`) with `32x16`, `64x32` and `32x128` hardware tensor-core dense GEMMs, grouped expert GEMMs across all 24 quantization types, `32x32` FlashAttention (`k_mpp_fa_*` and modulo-ring `k_mpp_ink2_fa`), persistent `MTLResidencySet` binding and `MTLDispatchTypeConcurrent` barrier-scheduled encoding while retaining backward-compatible Metal 3 execution on earlier systems ([docs/kernel-routes.md](docs/kernel-routes.md)). `muse-glimmer` and dense transformers add 16-lane coalesced `k_mvg_q4_K`/`q5_K`/`q6_K` and dimension-adaptive `k_mvg_q8_0` decode GEMVs, 0-ULP FMA-free fused `k_postnorm_add_rmsnorm` and `k_ffn_gua_*` (`gate + up + SwiGLU`) decode kernels, and 9 KB SRAM-footprint `k_attn_chunk_gqa` long-context GQA decode attention. `qwen4exp` adds a single-command-buffer 40-layer device engine (`qwen4_fast_graph`) covering zero-copy hyper-connection residuals, device `PLE4`, `Gated DeltaNet` recurrence, `QSA` sparse attention and grouped MoE execution across decode, batched prefill and speculative verification. `inkling2_loop` adds resident single-command-buffer 48-application Metal decode (`gpu_ink2_step`) and batched prompt (`gpu_ink2_prompt`) engines with software IEEE-754 binary64 `pmath` parity kernels passing all `cpu`, `cuda-resident`, `cuda-per-op` and `oracle` 0-ULP byte-identity verify gates.
- **Native four-family multimodal vision (`--mmproj` and `--image`).** Pure-C PNG, JPEG and PPM decoding, exact resizing/normalization and native ViT plus projector execution now run across CPU SIMD, CUDA Tensor Cores and Apple Silicon Metal 4 `mpp::tensor_ops` (with Metal 3 simdgroup fallback) for `inkling2_loop` (`inkling2v`), `qwen4exp` (`qwen3vl_merger` with deepstack visual residual additions and 3D interleaved M-RoPE), `nemochonk` (`pixtral` 2D RoPE and patch merger) and `muse-glimmer` (`muse-glimmer-1.5` 2D pairwise RoPE, bicubic position embeddings and SwiGLU merger), wired across CLI `--mmproj` / `--image`, `/v1/chat/completions`, `/v1/responses` and `/v1/messages` ([MANUAL.md](MANUAL.md)).
- **`1,048,576`-token (`1M`) hybrid context admittance on 16 GB CUDA cards.** `attn_dec_gqa_body` (`src/kernels.cu`) adds `ngh` head-group tiling for `G > 8` (`muse-glimmer` `G = 16`), `inkling2_loop` (`RUNNER_INKLING2_CUDA=1`) admits UVA zero-copy host-mapped global KV rings when weights and sliding-window rings fit in VRAM, and `nemochonk` admits UVA host-mapped FP8 Sparse-MQA and BF16 MTP KV arenas (`L.mqa_host`), enabling `1,048,576`-token context loading and decode across `qwen4exp`, `muse-glimmer`, `inkling2_loop` and `nemochonk` (with and without `--draft mtp`) on a 16 GB discrete GPU paired with 64 GB host RAM.
- **Selective mixed-precision NemoChonk foundry and zero-sync MTP.** `runner derive` on NemoChonk safetensors checkpoints adds `--embd-quant` (`bf16|q8_0|q6_k|q5_k|q4_k`), `--quant` (`q4_k|q5_k|q6_k|q8_0|bf16`) and `--warm-quant` (`mxfp4|iq3_xxs|iq3_s`), shrinking unpruned 512-expert 95B GGUFs from `51.31 GiB` to `38.84 GiB` (`-24.3%`) with 0-ULP reference and fast AVX-512 VNNI, `sm_120` CUDA `INT8` Tensor Core and Apple Silicon Metal 4 TensorOps kernels. Unified-memory Apple Silicon hosts split hot (`d_hot_arena`) and warm (`d_warm_cache`) expert allocations so all `512/512` experts stay below the `36 GiB` per-buffer limit on 64 GB Macs, and device-side `nc_moe_tile_dev` tiling eliminates host round-trips during `--draft mtp` drafting.
- **Startup and numerical invariance improvements.** Metal pipeline setup (`src/metal.m`) compiles only shader pipelines matching tensor quantization types and model architectures present in the loaded checkpoint, cutting cold Metal load times across model loads and test suites, while `gpu_nc_fast_ok` caches its NemoChonk fast-kernel probe across reloads. CUDA fast MoE subwarp decode kernels (`src/kernels.cu`) enforce explicit IEEE `__fadd_rn` / `__fmul_rn` rounding so opportunistic VRAM warm-expert caching preserves 0-ULP greedy invariance across `--hot-experts` splits.

### Behaviour changes

- On Metal 4 capable Apple Silicon hosts, `inkling2_loop`, `qwen4exp`, `nemochonk` and `muse-glimmer` / dense transformers automatically select the Metal 4 `mpp::tensor_ops` prefill and attention routes and coalesced `k_mvg_*` / `qwen4_fast_graph` / `gpu_ink2_step` decode routes, which can change floating-point reduction order and greedy token sequences relative to 1.28.0's Metal 3 paths while preserving reference parity under `RUNNER_METAL_MPP=0`, `RUNNER_METAL_MM=0`, `RUNNER_METAL_MVG=0` and `--gpu-route reference`.
- When discrete VRAM cannot hold the full `1M` (`1,048,576`-token) KV footprint on `inkling2_loop` (`RUNNER_INKLING2_CUDA=1`) or `nemochonk`, Runner automatically places the global KV rings (`inkling2_loop`) or FP8 Sparse-MQA / MTP KV arenas (`nemochonk`) in zero-copy UVA host-mapped pinned memory when host RAM admits them rather than refusing placement or falling back to full CPU execution.
- Multimodal runs now accept `--mmproj <file.gguf>` alongside one or more `--image <path>` flags on the CLI or base64/data-URL image content blocks on `/v1/chat/completions`, `/v1/responses` and `/v1/messages`. Set `RUNNER_VISION_CUDA=0` (or `RUNNER_METAL=0` / `--gpu off`) to force CPU vision encoder execution.

### Gates

- The Linux CPU gold-logits suite passed all 25 tests without skips. Training replay matched the checksum-verified 1.24.0 release binary.
- Linux CUDA on the GeForce RTX 5060 Ti passed all 37 device checks including MoE replay, 13 smoke checks, the activation probe, all five NemoChonk device targets, the 1,971-token NVFP4 prefill check (2,277.52 tokens/s default vs 91.69 tokens/s with `RUNNER_CUDA_TC_NVFP4=0`), both Inkling 2 memory-squeeze checks with constant device memory across both squeezed and plain runs, and the release suite (`4,926` passed, `603` listed skips, `74/74` C skips listed, zero unlisted skips). All 12 Linux Tier 1 cells passed on the Ubuntu 24.04 release-recipe binary (`11` matched existing pins; NemoChonk Nano on CUDA was re-pinned and verified for the 0-ULP IEEE rounding fix in fast MoE subwarp kernels). [Linux results](docs/device-runs-2026-12-25/linux-x86_64-cuda/release-1.29.0.md)
- All eight macOS release steps passed on Apple M5 (`5,281` root cases passed, `248` listed skips, `50/50` C skips listed, zero unlisted skips, `576/576` conformance tests with the optional client SDKs installed, Gemma 4 E4B CPU compatibility, Metal soak with zero findings, `5/5` real-file tolerance gates with zero twin refusals, `25/25` CPU gold-logits and the canonical T3 Metal suite plus 12 compact-cache identity runs with `0.00 MiB` peak swap rise). All six Tier 1 Metal smoke checks passed with zero device fallbacks (`muse-glimmer-1.5-30b-ud-q5_k_xl` matched its 1.28.0 pin; the five MoE rows were re-pinned and verified across three consecutive runs for the Metal 4 `mpp::tensor_ops` and device-graph reduction orders). [macOS results](docs/device-runs-2026-12-25/macos-arm64-metal/macos-gates.md)

### Known limits

- **Windows physical CUDA host.** Physical Windows CUDA device checks were not re-run for 1.29.0 because no Windows CUDA host was attached for this release cut. Windows x86_64 build, unit, conformance and release-stamp coverage ran on hosted Windows CI, and `windows-x86_64-cuda` retains its 2026-12-21 1.27.0 device record.
- **Known issue on Metal with Gemma 4 E-series Q4_0 and LoRA.** On a synthetic model, the standard 96-token check passed, but the extended 248-token replay test failed in all five runs. A key-cache value differed by 81 ULP before storage, above the 64 ULP limit measured at the row maximum. Both values rounded to the same FP16 value. The test stopped before comparing the final replay logits. In separate CPU and Metal checks with the same adapter, the top token matched at all 247 positions and the 23-token greedy continuation was byte-identical.
- **Inference, vision, training and offload.** Inkling 2 CUDA remains opt-in via `RUNNER_INKLING2_CUDA=1`. Multimodal `--mmproj` vision covers still images (`PNG`, `JPEG`, `PPM`) for the four Tier 1 vision projector families (`inkling2v`, `qwen3vl_merger`, `pixtral`, `muse-glimmer-1.5`); video/audio inputs and vision LoRA training are not supported. `1M` (`1,048,576`-token) CUDA context admittance with UVA host-mapped rings or arenas requires sufficient unlocked pinned host RAM (`64 GB` system RAM class). AdamW, Clef option scoring and some model-specific operations stay on the CPU, Qwen4 training disables drafting, and LFM2 retains its existing automatic placement rules.
- **Model evidence.** Both GPT-OSS files and the `41.70 GB` selective mixed-precision NemoChonk Nano build (`0.0974` mean KLD, `95.27%` margin-qualified top-1; published with limits first alongside the `55.11 GB` `0.0034` KLD build) sit outside the `0.05` KLD / `97%` fidelity bar, as does the `26.09 GB` single-file Qwen4 `Q4_0`-PLE build (`0.0574` KLD, `96.94%` on `32K` code vs two-part `v9A` at `0.0484` / `97.46%`). The four-part Qwen3.8 Flash Next IQ3_S export missed both publisher fidelity targets on CPU and Metal on the same 1,023 predictions, and the [NemoChonk comparison](docs/compat-reports/nemochonk-2026-12-18/README.md) used an independent float32 implementation rather than the publisher's implementation.

## v1.28.0 - 2026-12-24

Runner 1.28.0 accelerates CUDA, Metal and hybrid AVX-512 plus GPU inference across the six-file Tier 1 roster covering Inkling 2 Mini, Qwen4, NemoChonk Nano and Muse Glimmer 1.5.

### What changed

- **Focused Tier 1 roster and serving reuse.** Tier 1 now covers [six files](docs/model-support.md#overview) from Inkling 2 Mini, Qwen4, NemoChonk Nano and Muse Glimmer 1.5, while models outside this group keep their compatibility and validation history. NemoChonk Nano server slots share immutable device weights for the same verified file and placement, and both NemoChonk Nano and Inkling 2 Mini reuse matching prompt boundaries on the same server slot without extra cache allocation.
- **Inkling 2 Mini on CUDA and Metal.** Under `RUNNER_INKLING2_CUDA=1`, Inkling 2 enables the resident 48-application CUDA decode step and per-slot CUDA Graph capture by default across supported device expert formats (`IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `NVFP4`, `Q8_0`, `Q4_K`, `Q5_0`, `BF16`, `F32`), with fused `gate_up + SwiGLU` decode expert kernels, tiled `k_ink2_bank_t`, shared-bitmask routing tables, software-pipelined `Q6_K` prefill and `sm_80` `INT8` Tensor Core grouped MoE prefill ([docs/inkling2-cuda.md](docs/inkling2-cuda.md)). On Metal, Inkling 2 groups independent attention, message and expert projections into shared command buffers, parallelizes decode attention and collapses MoE prefill waves into cross-expert tile dispatches while preserving exact reference bits.
- **Qwen4 on CUDA and Metal.** CUDA adds 32-lane coalesced 4-row-per-warp indirect decode GEMVs (`Q2_K`, `IQ3_XXS`, `IQ3_S`), parallel device softmax and top-`k` routing, zero-sync `sm_80` grouped Tensor Core MoE prefill across `Q5_K`, `Q6_K`, `Q4_0`, `Q3_K`, `IQ2_S`, `IQ3_XXS`, `IQ3_S` and `Q2_K`, device PLE4 hyper-connection execution across `BF16`, `F16`, `Q5_K` and `Q8_0`, `TC2` Tensor Core prefill for `Q5_K` and `Q2_K` dense and shared-expert projections, position-invariant zero-sync QSA decode kernels, full 40-layer CUDA Graph capture and pinned asynchronous post-graph transfers ([docs/kernel-routes.md](docs/kernel-routes.md)). Metal groups independent Qwen4 layer projections into shared command buffers.
- **NemoChonk Nano on CUDA, Metal and CPU.** CUDA adds 32-lane coalesced `__dp4a` `Q8_0` and `uint4` `BF16` decode GEMVs, double-buffered `sm_120` `INT8` Tensor Core `Q8_0` and grouped `MXFP4` hot-expert prefill GEMMs, warp-reduced FP32 norms, activations, GDP recurrence, Sparse-MQA and router kernels, opportunistic VRAM warm-expert caching with explicit free-VRAM headroom and compact warm-expert output scatter. Capable x86-64 hosts use runtime-dispatched `AVX-512 VBMI/VNNI` pre-packed block-32 `Q8` quantization, 2x4 register-tiled `MXFP4` warm-expert GEMMs and 8-wide vector `clamped_relu2`, while AArch64 hosts decode host experts with NEON dot products and Metal vectorizes trunk and expert projections.
- **Muse Glimmer 1.5, partial offload and quantization.** Partial-offload dense transformers add 3-stage double-buffered asynchronous PCIe host-layer weight streaming (`copy_stream` plus `TC2` Tensor Core row strips with host-device KV synchronization) for prompt prefill, prefix CUDA Graph capture and single-copy `k_kv_gather` write-back on partial-split decode, 4-row-per-warp `Q6_K`, `Q5_K` and `IQ4_XS` GEMVs, `k_attn_tc` sliding-window Tensor Core prefill attention on `muse-glimmer`, SM-occupancy-aware 64-column `TC2` dispatch, balanced multi-tile prompt forwards on 128-column `TC2` boundaries, 64-element Metal prefill tiles and runtime-dispatched `AVX-512` multi-row host prefill tiling. Offline quantization adds `IQ4_XS` encoding and exact tensor-name, `Q5_K`, `NVFP4` scale and NemoChonk indexer size prediction.

### Behaviour changes

- On CUDA hosts with at least 12 GB of system RAM, full-scale MoE models with 32 or more experts now default `-b` to `512` unless overridden explicitly on the command line. Multi-tile CUDA prompt forwards balance strips onto 128-column `TC2` boundaries when the prompt exceeds the window width.
- Under `RUNNER_INKLING2_CUDA=1`, eligible Inkling 2 Mini placements now default to the resident device decode step and CUDA Graph capture instead of per-operation host dispatch. Set `RUNNER_CUDA_TC=0` or `--gpu-route reference` for reference execution.
- Device expert routing and grouped Tensor Core prefill on CUDA use device reduction orders on Qwen4 and NemoChonk Nano, which can change greedy chat token sequences on quantized MoE checkpoints relative to 1.27.0 while preserving reference parity under `RUNNER_CUDA_TC=0` and `--gpu-route reference`. Set `RUNNER_QWEN4_Q2_HOST_ROUTE=1` to keep Qwen4 `Q2_K` on host expert routing.
- Fixed `test-gpu-stub` builds on macOS when compiled without Metal by adding stub definitions for the Inkling 2 grouped/chained linear entry points and NemoChonk weight attachment helpers.

### Gates

- The Linux CPU gold-logits suite passed all 25 tests without skips. Training replay matched the checksum-verified 1.24.0 release binary.
- Linux CUDA on the GeForce RTX 5060 Ti passed all 37 device checks including MoE replay, 13 smoke checks, the activation probe, all five NemoChonk device targets, the 1,971-token NVFP4 prefill check (2,271.38 tokens/s default vs 91.71 tokens/s with `RUNNER_CUDA_TC_NVFP4=0`), both Inkling 2 memory-squeeze checks and the release suite (`4,924` passed, `603` listed skips, `74/74` C skips listed, zero unlisted skips). All 12 Linux Tier 1 cells passed on the Ubuntu 24.04 release-recipe binary (`10` matched existing pins; Qwen4 `Q2_K` and NemoChonk Nano on CUDA were re-pinned and verified for the new device routing and Tensor Core reduction order). [Linux results](docs/device-runs-2026-12-24/linux-x86_64-cuda/release-1.28.0.md)
- All eight macOS release steps passed on Apple M5 (`5,279` root cases passed, `248` listed skips, `50/50` C skips listed, zero unlisted skips, `576/576` conformance tests with the optional client SDKs installed, Gemma 4 E4B CPU compatibility, Metal soak with zero findings, `5/5` real-file tolerance gates with zero twin refusals, `25/25` CPU gold-logits and the canonical T3 Metal suite across all 278 kernels with `0.00 MiB` peak swap rise). All six Tier 1 Metal smoke checks matched their pins. [macOS results](docs/device-runs-2026-12-24/macos-arm64-metal/macos-gates.md)

### Known limits

- **Windows physical CUDA host.** Physical Windows CUDA device checks were not re-run for 1.28.0 because no Windows CUDA host was attached for this release cut. Windows x86_64 build, unit, conformance and release-stamp coverage ran on hosted Windows CI, and `windows-x86_64-cuda` retains its 2026-12-21 1.27.0 device record.
- **Known issue on Metal with Gemma 4 E-series Q4_0 and LoRA.** On a synthetic model, the standard 96-token check passed, but the extended 248-token replay test failed in all five runs. A key-cache value differed by 81 ULP before storage, above the 64 ULP limit measured at the row maximum. Both values rounded to the same FP16 value. The test stopped before comparing the final replay logits. In separate CPU and Metal checks with the same adapter, the top token matched at all 247 positions and the 23-token greedy continuation was byte-identical.
- **Inference, training and offload.** Inkling 2 CUDA remains opt-in via `RUNNER_INKLING2_CUDA=1`. NemoChonk support is text only and omits vision. AdamW, Clef option scoring and some model-specific operations stay on the CPU. Adapter targets vary by architecture, and unsupported products stay on the host. Qwen4 training disables drafting, and LFM2 retains its existing automatic placement rules.
- **Model evidence.** Both GPT-OSS files remain outside the fidelity bar. The four-part Qwen3.8 Flash Next IQ3_S export missed both publisher fidelity targets on CPU and Metal on the same 1,023 predictions. The [NemoChonk comparison](docs/compat-reports/nemochonk-2026-12-18/README.md) used an independent float32 implementation rather than the publisher's implementation.

## v1.27.0 - 2026-12-21

Runner 1.27.0 brings more inference and LoRA training to Metal on Apple silicon and shows how a model will use the GPU before you load it.

### What changed

- **Check placement before loading.** Run `runner -m model.gguf --info fit` to see full or partial layer placement, mixed Qwen4 execution, or the reason for CPU execution. On Apple silicon, count the unified memory estimate once. Inkling now names the GPU and reports when some products stay on the host. The [manual](MANUAL.md) describes the JSON fields.
- **Run more models on Metal.** Metal supports StableLM 2, dense K2-Horizon, Arcee Trinity experts, both DeepSeek-V2-Lite attention layouts, Flint routing, and the Clef backbone for [decision requests](MANUAL.md#clef-decisions-v1systemone). The [model roster](docs/model-support.md#overview) includes all three Apertus files on Metal. LFM2 and LFM2 MoE can request all layers explicitly with `--gpu N`.
- **NemoChonk Nano** now uses Metal by default on a Mac for the backbone, selected experts and optional three-token drafter. Choose `--hot-experts 512` for all experts or `--gpu off` for CPU inference. Fit includes the GPU buffers and a separate CPU estimate. Runner can serve and merge LoRA adapters on trunk projections, including shared experts. The [roster](docs/model-support.md#nemochonk-nano-95b-a7b-preview-q8_0-mxfp4) also includes the published CUDA chat result.
- **Train adapters on Apple silicon.** With [`--train-gpu`](docs/lora.md#training-on-the-gpu---train-gpu), supported forward and backward weight products run on Metal. Training records show the CPU and GPU split. Coverage includes OLMo 2 and 3, GPT-OSS attention, Spark 2.5 and 2.6, StableLM 2, K2-Horizon, Trinity, Inkling 2 Mini, DeepSeek-V2-Lite, Flint, Gemma 4, LFM2, Qwen3.5 MoE including MiniCPM-V 4.7 text, Granite 4.0 H, Nemotron-H and NemoChonk. Cross-entropy and DPO training can keep attention keys and values in f32 on the host with `--kv-f32`.
- **Quantized and recurrent models.** Metal adds kernels for more low-bit weights and expert projections, including Mellum 2.1, scaled NVFP4 and Nemotron 3.5 Bolt. Nemotron-H MoE supports up to 512 experts per block. Fit accounts for differing expert counts across blocks. Training recomputes recurrent state from checkpoints for Granite H and dense Nemotron-H.
- **Serving and drafting.** Metal supports fixed adapters for Clef and Qwen3.5, per-slot Inkling updates, and fixed and per-request Qwen4 adapters. A fully offloaded Qwen3.5 or Qwen3.5 MoE model can use a single NextN draft head from the model or a companion file. The `mtp-head:` summary reports where drafts ran and counts failures. Fit charges the device workspace only for a head that uses it.
- **Muse-Glimmer 1.5** gets a [preset](MANUAL.md#muse-glimmer-15-template) with Meta's sampling defaults. Chat Completions, Responses and Messages support four reasoning effort levels. Streaming and replay preserve progress updates and tool calls in order. Chat Completions and Responses preserve tool namespaces.

### Behaviour changes

- Fixed CUDA LoRA training with `--train-gpu --gpu off --kv f32`. In 1.26.0 the attention backward could read 32-bit cache entries as 16-bit values and abort the first step with nonfinite gradients. Runner now computes this part on the CPU and keeps supported weight products on CUDA. The default 16-bit cache is unchanged.
- Runner preserves reasoning, text boundaries and tool-call IDs across more chat templates and APIs. Qwen4 accepts thinking controls and rejects conflicting settings with HTTP 400. Kvist uses its published template for JSON schema requests. Allocation failures during tool formatting or replay now stop the request before arguments or declarations can be lost.
- Fixed overlapping DeltaNet batch scores for wide outputs. Qwen4's `RUNNER_QWEN4_METAL_CPU_ORDER=1` uses CPU arithmetic order for supported Metal products, recurrence and attention. The `check` diagnostic compares projection results. CPU AdamW updates stay consistent across resumed runs with different buffer layouts.
- Tokenizers extracted from split GGUFs load independently. With `--require-tokens`, missing comparisons prevent a conformance pass or baseline update. CUDA and Metal chat verification now stops on CPU fallback, including when recording the first reply.
- For automatic context selection on Qwen4 with Metal, use a Dojo controller with [the mixed-placement update](https://github.com/Joakimpalm-Zen/xyntetik-dojo/pull/281). Older controllers can fall back to 16,384 tokens when the plan has no layer count. A fixed context avoids this fallback.

### Gates

- The Linux CPU gold-logits suite passed all 25 tests. Training replay matched the checksum-verified 1.24.0 release binary.
- Linux CUDA on the GeForce RTX 5060 Ti passed 37 device checks, 13 smoke checks, the activation probe, both Inkling memory tests and the release suite with zero unlisted skips. All 11 available Linux Tier 1 retests matched. The two-part Qwen3.8 Flash Next base was unavailable for one CPU retest. [Linux results](docs/device-runs-2026-12-21/linux-x86_64-cuda/release-1.27.0.md)
- Windows CUDA on the GeForce RTX 5070 passed all 37 device checks, the release smoke and activation probe, and the release suite with zero unlisted skips. Spark and dense training passed the f32 gradient checks on both CUDA hosts. [Windows results](docs/device-runs-2026-12-21/windows-x86_64-cuda/release-1.27.0.md)
- All eight macOS release steps passed on Apple M5. Conformance passed 576 tests with the optional client SDKs installed. The original T3 Metal test stopped at a Qwen4 loss comparison. The revised check requires the same loss at binary32 precision across different summation orders and exact binary64 agreement on the CPU. All three layouts passed the unchanged gradient checks. [macOS results](docs/device-runs-2026-12-21/macos-arm64-metal/macos-gates.md)
- Hosted Metal comparisons exposed a near tie between two Mellum experts and adjacent FP16 cache values on Nemotron. The tests now verify the routing margins and cache conversions before comparing scores with matching choices. The original score limits still apply.

### Known limits

- **Known issue on Metal with Gemma 4 E-series Q4_0 and LoRA.**
  On a synthetic model, the standard 96-token check passed, but the
  extended 248-token replay test failed in all five runs. A key-cache
  value differed by 81 ULP before storage, above the 64 ULP limit
  measured at the row maximum.
  Both values rounded to the same FP16 value. The test stopped before
  comparing the final replay logits. In separate CPU and Metal checks
  with the same adapter, the top token matched at all 247 positions
  and the 23-token greedy continuation was byte-identical.

- **Training and offload.** AdamW, Clef option scoring and some model-specific operations stay on the CPU. Adapter targets vary by architecture. Unsupported products stay on the host. Qwen4 training disables drafting. LFM2 retains its existing automatic placement rules.
- **Model evidence.** Both GPT-OSS files remain outside the fidelity bar. The four-part Qwen3.8 Flash Next IQ3_S export has opt-in Metal scoring, MTP and LoRA checks. CPU and Metal missed both publisher fidelity targets on the same 1,023 predictions. The [NemoChonk comparison](docs/compat-reports/nemochonk-2026-12-18/README.md) used an independent float32 implementation and a CUDA chat pin from 1.26.0. That comparison did not measure the publisher's implementation, whole-model CPU execution, Metal or Windows.

## v1.26.0 - 2026-12-18

Runner 1.26.0 adds NemoChonk Nano 95B A7B Preview for single-stream text
generation on CPU and supported CUDA GPUs.

### What changed

- Added [NemoChonk Nano 95B A7B Preview](https://huggingface.co/Joakimpalm-Zen/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-GGUF) for single-stream text generation on CPU and supported CUDA GPUs. Runner can convert the source weights, estimate memory use and run the Q8_0/MXFP4 file with Tekken v15, reasoning effort controls and sparse attention. The conversion omits vision.
  - On an RTX 5060 Ti with 16 GB of VRAM and a 64 GB host, hybrid expert placement retrieved all three planted values in a session reaching 262,144 tokens. Use `--hot-experts` and `--pcie-frac` to tune placement and transfers.
  - Optional `--draft mtp` proposes three tokens per round. On eight coding prompts it reproduced all 998 greedy output tokens and averaged 25.77 tokens/s versus 27.43 without drafting. Plain decoding remains the default. `--mtp-vocab` limits the draft vocabulary.

- Added the two-part Qwen4-35B-A3B recovered models to the [model roster](docs/model-support.md#overview). The [comparison](docs/compat-reports/qwen4-recovered-2026-12-14/README.md) shows the tradeoff between v7U at 1,048,576 configured positions and v9A at 640,000 on a 16 GB CUDA GPU, with fidelity measured through 32K.

### Gates

- macOS Metal on Apple M1 passed the full release gate with zero unlisted
  skips, including conformance, the Gemma compatibility matrix, the Metal
  soak, all five real-file tolerance cases, and the canonical T3 Metal
  suite. [macOS gate record](docs/device-runs-2026-12-18/macos-arm64-metal/macos-gates.md)
- Linux CUDA on the NVIDIA GeForce RTX 5060 Ti passed all 37 device-gate
  steps, the release smoke and activation probe, and the root suite with zero
  unlisted skips. The five NemoChonk test targets passed beside the device
  gate, which does not list them yet. Both Inkling memory-squeeze checks
  passed. Eleven of the 12 Linux Tier 1 cells were run again and matched
  their pins; one was not run because its base file was not on the host.
  [Linux gate record](docs/device-runs-2026-12-18/linux-x86_64-cuda/release-1.26.0.md)

### Known limits

- NemoChonk support is text only and serves one stream at a time. The
  conversion omits vision. Its gates ran on Linux, on the CPU and CUDA. On
  macOS only its derivation and tokenizer tests ran.
- The NemoChonk figures above are from one machine and a small set of
  prompts. They do not establish accuracy or speed on other workloads.
  Drafting was slower on average on the eight prompts measured, so plain
  decoding stays the default.
- The NemoChonk reference is an independent CPU implementation of the
  publisher's architecture. A comparison with another engine and a check
  against the publisher's official template are outstanding.
- Windows CUDA validation was not run for v1.26.0 because Windows CUDA
  hardware was unavailable.

## v1.25.1 - 2026-12-13

Runner 1.25.1 enables Metal by default for supported Inkling 2 Mini and
Qwen4 text inference on macOS 15 or later and adds CPU training for Qwen4
mixer LoRA adapters.

### What changed

- Metal runs weight products and attention for both families and the
  DeltaNet recurrence for Qwen4. The Qwen4 route accepts split trunks and
  companion MTP heads. All four Inkling 2 Mini and all four Qwen4-35B-A3B
  entries in the [model roster](docs/model-support.md#overview) passed the
  macOS ARM64 chat smoke.

- Train Qwen4 mixer LoRA adapters on the CPU with next-token cross-entropy and f16 or f32 KV. Training keeps the forward pass's sparse attention selections, and `--info fit` reports the extra RAM needed for the training window.

### Behaviour changes

- The default `--gpu auto` selects Metal for supported files on macOS 15
  or later. Use `--gpu off` to select CPU inference. When Inkling 2 Mini
  falls back to the CPU, `--info fit` reports the host memory verdict.

### Gates

- macOS Metal on Apple M1 passed the full release gate with zero unlisted
  skips, including conformance, the Gemma compatibility matrix, the Metal
  soak, all five real-file tolerance cases, and the canonical T3 Metal
  suite. [macOS gate record](docs/device-runs-2026-12-13/macos-arm64-metal/macos-gates.md)
- Linux CUDA on the NVIDIA GeForce RTX 5060 Ti passed all 37 device-gate
  steps, the release smoke and activation probe, and the root suite with zero
  unlisted skips. Both Inkling memory-squeeze checks passed, and all 12 Linux
  Tier 1 cells matched their pins. [Linux gate record](docs/device-runs-2026-12-13/linux-x86_64-cuda/release-1.25.1.md)

### Known limits

- Metal support covers the admitted text layouts. See the [support
  matrix](MANUAL.md#support-matrix) for placement and context limits.
  Qwen4 LoRA training is CPU-only.
- Windows CUDA validation was not run for v1.25.1 because Windows CUDA
  hardware was unavailable.

## v1.25.0 - 2026-12-12

Runner 1.25.0 adds Qwen4-35B-A3B MoE support on CPU and CUDA (hyper-connections, DeltaNet, Qwen Sparse Attention with paged host backing up to 1M context, Layer-1 per-layer embeddings, multi-token prediction, and control-tag thinking and tool-call parsing), adds CUDA decode microbatching for dense, MoE, and LoRA workloads, and hardens multi-slot VRAM accounting and release-gate provenance.

### What changed

- CUDA by-expert prefill is enabled by default for fully offloaded Qwen4 when every routed bank is unscaled IQ3_XXS and the workspace fits. Qwen4 files with IQ2_S or IQ3_S routed banks keep fused prefill by default. Use `RUNNER_MOE_TWIN=1` to opt in on supported files or `RUNNER_MOE_TWIN=0` to use fused prefill.

- CUDA paged sparse attention on Qwen4 reuses staged key and value blocks during single-token decode. Each indexed layer uploads misses and incomplete tails in one packed copy using the existing GPU staging budget.

- Fix Qwen4 chat replies that kept the answer and tool calls inside reasoning when the GGUF stored the delimiters as control tokens. Chat Completions, Messages and Responses now return the separate channels in buffered and streamed replies. Interactive chat shows the answer after reasoning ends.

- Portable x86 CUDA builds can stage token and Engram inputs together and run Qwen4 Layer 1 PLE on the device during single-token decode with supported BF16 projections. Fit reserves its device memory after full model placement.

- Qwen4 CUDA uses one Q8_0 projection launch for contiguous hyper-connection
  down and inject weights during single-token decode.

- `--prune-experts` now quantizes kept rows in rank-3 expert banks across
  the workers selected by `-t N`. The output GGUF is byte-identical to a
  single-threaded rewrite.

- **A `qwen4exp` file whose rope dimension exceeds its indexer key length is refused by name at load and in `--info fit` (R22).**
  It would otherwise index past the indexer's buffer. No published file has that shape.

- Qwen4 paged sparse attention now includes the optional indexed NextN MTP head, keeping its KV rows on the host and removing the head's full-context attention scratch when every attention block is paged. The existing checked context limit is unchanged.

- Qwen4 expert pruning now validates every block's expert counts and banks, including the optional NextN head; a file with pruned experts is no longer treated as the checked Qwen4-35B-A3B and loads only with RUNNER_ALLOW_UNVERIFIED_QWEN4=1. Derive accepts strict type plans and records the types actually written, and the pruning-plan tool can require complete trunk coverage while preserving NextN.

- The GGUF splitter now streams large files in bounded memory, supports a maximum shard size and intact tensor isolation, and can write a shard checksum manifest. Qwen4 fit estimates include the MTP index on the host and account for the HC output and predictor projections without counting them twice.

- **Reserve CPU matvec scratch before inference (R6.161.21).** Batched CPU matrix products now reuse a bounded scratch area per worker, sized at model load and included in the memory fit estimate. If required scratch is unavailable, inference reports an error instead of silently changing floating-point summation order. The normal arithmetic is unchanged, including for routed experts.

- **Qwen4-35B-A3B now runs unasked on CUDA up to 33,215 tokens (R22.13).**
  - **What changes:** Checked Qwen4-35B-A3B text exports no longer require `RUNNER_ALLOW_UNVERIFIED_QWEN4=1` on CUDA and are no longer held to the 2,048-token dense window on CUDA. Both CPU and CUDA now run Qwen4's sparse attention (QSA) up to 33,215 tokens, including automatic paged sparse-attention K/V on CUDA when VRAM is tight and sparse attention on the MTP draft head (`--mtp`) matching the CPU route. Unchecked Qwen4 geometries and device backends without checked QSA remain behind `RUNNER_ALLOW_UNVERIFIED_QWEN4=1`.
  - **Verification:** Verified unasked against the publisher's float32 reference on the lossless BF16 Qwen4-35B-A3B export:
    - Default hybrid placement (`--gpu auto`, 8/40 layers with experts on CUDA, 32/40 layers on host): under replay at `--kv f32`, `gold raw` (1,999 positions) mean KLD `9.30e-12` (`1,999/1,999` top-1 equal, `15,992/15,992` exact GPU routing matches) and `gold chat` (1,881 positions) mean KLD `3.66e-12` (`1,881/1,881` top-1 equal, `15,048/15,048` exact GPU routing matches, `0` disallowed); at default `--kv f16`, `gold raw` mean KLD `2.66e-08` (`1,998/1,999` top-1 equal, matching CPU's `2.7e-08` f16 cache rounding); unimposed `--kv q8` `gold raw` mean KLD `0.0156` (`99.39%` top-1 at margin `>= 0.5` nat).
    - Full attention offload (`--gpu auto --cpu-moe --kv f32`, 40/40 attention layers and all 10 QSA layers on CUDA, 40/40 expert layers on host): under replay, `gold raw` mean KLD `1.01e-11` (`1,999/1,999`), `gold chat` `6.59e-12` (`1,881/1,881`), `64-wide steps` `8.96e-12` (`4,352/4,352`), `depth` `2.51e-10` (`32,773/32,773`), and `depth chat` `1.78e-10` (`33,214/33,214`), with `0` top-1 flips across all `76,217` scored `--kv f32` positions; unimposed `--kv q8` `gold raw` mean KLD `0.0155` (`99.26%` top-1 at margin `>= 0.5` nat) and `gold chat` `0.0119` (`99.46%` at margin `>= 0.5` nat).
    - Paged vs resident QSA K/V at 33,215 tokens (`depth chat`, `--gpu auto --kv f32`, `16,384`-row staging buffer): verified bit-for-bit identical across all 40 layers through the full `33,215`-token cap (`0` byte diffs across all `33,214` scored rows, all `50` QSA trace files over `31,163` sparse rows per layer including `16,831` rows past the staging-buffer wrap, and all `1,328,560` MoE trace lines on a 40/40 all-on-card quantized Qwen4-35B-A3B export, `UD-IQ2_S`, corroborated by BF16 `--cpu-moe` bit-identity through `25,546` across all 40 layers and through `33,214` across `L00..L16`).
  - **Long-context note:** On 33K-token texts, deep layers (23..39) show a directly measured `1.95x` median (`2.32x` mean across 74 measured group-score cases) wider float32 score spread against the publisher's reference on CUDA than on CPU (`4.6x` mean replay output KLD, still `400x` below `1e-7` with `0/76,217` top-1 flips; unimposed 33K runs read `1.74x` CPU's mean KLD on `depth` and `1.76x` on `depth chat`, with `99.99%` and `99.85%` top-1 agreement at margin `>= 0.5` nat). Deep-layer above-`tau` group and router ties and multi-swap cut ties in the 33K replay check were classified using this measured after-result deep-layer `2D` band (using each layer's median measured `2D` as the chosen `tau` for the `83/99` group records without a same-position dump, where `38/99` exceed the layer minimum, and the `p20671` spike CPU router `2D` as a generous bound for the `9/14` quiet-position router swaps, which sit `14x` to `360x` below it).

- **CUDA decode microbatching supports Mellum 2.1 and compatible sparse MoE models (R3.82.5).** Fully offloaded separate gate/up/down expert banks can batch decode requests using the solo router, expert projections and slot-order accumulation, including mixed Q5_0 and Q8_0 down banks and compatible shared experts. Unsupported routers, layouts and partial or host-expert placements continue to decode sequentially.

- **CUDA decode microbatching supports Gemma-4 MoE (R3.82.4).** Fully offloaded Gemma-4 dual-branch models can batch the attention, dense FFN, router and expert work of multiple decode requests. The batched path retains the solo projection and expert accumulation arithmetic. Models with host-spilled experts, unsupported layouts or partial GPU offload continue to decode sequentially.

- **CUDA decode microbatching supports LoRA adapters (R3.82.3).** Fully offloaded slots with identical startup adapters and effective scales can now batch decode steps, including supported Qwen3.5 mixer layers. Each projection applies the same adapter delta as solo decoding; incompatible or changed bindings use sequential forwards. Width-one decode still uses the solo path.

- **MTP fit checks now account for a separate predictor file and refuse a partial CUDA split before loading (R3.82.2).**
  `--info fit --mtp-file HEAD.gguf` counts the companion's additional weights and cache without reading tensor data. If the requested slots and cache leave some layers on the GPU and some on the CPU, the text and JSON reports say that MTP requires full offload and suggest how to make it fit. CPU-only MTP remains supported.

- **Multi-slot `--serve --parallel N` startup no longer stalls for 300 seconds per slot waiting on its own earlier slots in the VRAM ledger (R3.82.6).**
  - A server started with `--parallel N` no longer re-reserves the first slot's 512 MiB margin for each later slot, and its later slots no longer wait on the server's own earlier slots; they still wait for other runner processes under `--wait-for-vram`.
  - Previously, whenever free VRAM fell below a slot's KV claim plus 512 MiB before the last startup slot was created, each remaining slot waited out `--wait-for-vram` (300 seconds by default under `--serve`) before proceeding.

- **Provenance marks recorded on every Linux tier-smoke pin (R6.147.3).**
  Generated `pinned.provenance` (`release binary`, `release-recipe build`, `local build`, or `unknown`) and `build.release_asset` across all 109 Linux pins in `tests/compatibility/tier-smoke.json` from what each record holds today, cross-checked against published GitHub release `SHA256SUMS` (10 `release binary`, 2 `release-recipe build`, 41 `local build` with compiler `13.3.0`, 56 `unknown` pre-R6.46 pins lacking a binary digest). `scripts/model-tiers.py --check` now enforces that every Linux pin carries a valid provenance mark consistent with its `build` block.

- **CUDA split planner and `--info fit` now charge every per-instance buffer from the loader's buffer table (R3.82.6).**
  - Each server slot's CUDA charge is now summed from the same buffer table the loader allocates (`model_gpu_inst_rows`), plus an allowance for the driver's 2 MiB allocation rounding (on Linux driver 595 it matched the measured take to within the 2 MiB step the driver reports free memory in, over seven instances, with the load's headroom covering the rest; Windows uses the same form until measured), and the shared decode microbatch buffers are charged once when `--parallel > 1`.
  - Because per-slot buffers are no longer undercounted, some multi-slot and tight-VRAM placements drop by one offloaded layer compared to earlier builds; every tested model still fits, and published Inkling 2 placements are unchanged.
  - The CUDA load line now reports the per-instance table charge and driver allowance, and `MANUAL.md`'s `--info fit` section documents the accounting.

- **Hardened the pytest side of the release skip gate (R6.152.10).**
  - `python/tests/conftest.py` now loads `tests/release_gate_plugin.py` with repository-anchored nodeids (`python/tests/...`), so skips in the Python client suite are judged under `RUNNER_RELEASE_GATE=1`; `python/tests/test_client.py` also includes `test.gguf` in its fixture list so its failed-start integration test runs in fresh checkouts rather than skipping.
  - `tests/release_gate_plugin.py` now judges never-run xfails (`@pytest.mark.xfail(run=False)`, setup-phase xfails, and imperative `pytest.xfail(...)`) and non-Session collector skips (`pytest.Package`, `Directory`, `Class`, `Module`) as skips, transfers worker state to the controller under `pytest-xdist` via `workeroutput` / `pytest_testnodedown`, and enforces full suite collection via `RUNNER_RELEASE_GATE_SUITE` (`root`, `python`, `all`) and `RUNNER_RELEASE_GATE_COLLECTED` (`release_gate_skips.py --check-collected`).
  - `scripts/release_gate_skips.py` (`--check-list`) now joins pytest subjects by pattern and module/class hierarchy rather than exact string equality, rejects deselections whose `runs on` release platform also skips the test, detects cross-line C skips across all release platforms, and checks C `; test-<name>` coverage references against `Makefile`.
  - Replaced four precondition early-return tests (`tests/test_metal_memory.py`, `tests/test_kv_ring.py`, `tests/test_caps.py`, `tests/test_server_banner.py`) with real `pytest.skip(...)` calls.

- **The attention scale has the same bits in every build (R8.34).**
  - **What was wrong:** Runner computes each attention scale on the host (`1 / sqrt(head width)`, Gemma 3 27B's own `1 / sqrt(n_embd / n_head)`, and MLA's `mscale^2 / sqrt(qk)`) and hands it to the CPU forward and to the GPU kernels. In a build compiled with `-ffast-math`, GCC on x86-64 takes `1.0f / sqrtf(x)` from an approximate reciprocal square root, which is one bit off at widths 24, 96, 112, 160 and 168. So on models at those widths, the default and portable builds on Linux and Windows scored attention a last bit apart from a strict build (`make T3=1`) and from every macOS build. On Phi-3.5 mini (width 96), a portable build trained a different adapter from a strict build's on the GPU path.
  - **What changes:** each attention scale is computed the way a strict build computes it, in every build: the square root, then the divide, each rounded once. That covers the default scale, Gemma 3 27B's own and MLA's with YaRN's factor. `tests/test_attn_scale.c`, compiled with each build's own flags, holds the scale's bits at eight widths and at DeepSeek-V2-Lite's MLA scale. Other host-computed constants of the same kind are not changed; the pull request lists them.
  - **What moves:** in x86-64 Linux and Windows default and portable builds, the scale of a model at one of those widths moves in its last bit, and a greedy reply or a trained adapter may move with it. Among the rows Runner tests, that is Phi-3.5 mini and DeepSeek-V2-Lite (its MLA scale). On Phi-3.5 mini, a portable build now trains the strict build's adapter. macOS builds and strict builds do not move, and no Tier 1 row is at a moved width.
  - **A pinned cell moved:** DeepSeek-V2-Lite Chat Q6_K's CPU tier-smoke cell on `linux-x86_64-cuda` moves under the release build, from `70827d50` to `eae8d81a`. Its greedy reply sits near a tie, and the last bit of MLA's scale flips it. It is pinned again from equal runs of the release-recipe binary (`docs/compat-reports/deepseek-v2-lite-chat-q6_k-cpu-release-recipe-2026-12-10.md`). The other Linux pins of the Phi-3.5 mini and DeepSeek-V2-Lite rows do not move.

- **`make -k` runs every gate after a failing one, and names each failure (R6.161.6).**
  - **Why:** `test-gates-core`, `test-gates-batch`, `test-gates`, `test-metal` and `test` each run
    their gates as one chained recipe. The first failing line ended the recipe even under
    `make -k`, so every gate after it went unrun and unreported. Twice on 2026-12-10, one red gate
    hid the rest: the CUDA KV store test on a Linux card, and an NVFP4 check on a Windows host.
  - **Now:** those recipes run each line through `scripts/gate-shell.sh`. Without `-k`, nothing
    changes: make stops at the first failing gate. Under `make -k` a failing gate is recorded and
    the gates after it run. The target's last line then prints
    `gate summary: N gate(s) failed in <target> under make -k:`, followed by each failed command,
    and the target exits non-zero. `make test` under `-k` also reaches its Python tests after a red
    C gate. The order and commands of the gates are unchanged, as shown by `make -n` before and
    after.

- **The release gate fails a skip nobody argued for (R6.152.8, R6.152.6).**
  - **The rule:** under `RUNNER_RELEASE_GATE=1` a root pytest skip fails unless
    `tests/release-gate-skips.txt` lists it for this platform (OS and the device `--caps`
    reports) with its reason, `platform:` or `design:`. A whole file skipped while it is
    collected (`importorskip`) and a deselected test count too; before this, a missing `torch`
    or `numpy` skipped whole files where no gate saw them. An entry matches the test and the
    skip's own text, so a new skip in a listed file is not covered. An entry for this platform
    that matches nothing it collected fails, and a test the list skips on every release platform
    (`linux:cuda`, `win32:cuda`, `darwin:metal`) cannot be listed. The summary prints passed,
    skipped-listed and skipped-unlisted, and whether the platform is a release one.
    `scripts/release_gate_skips.py --c-log LOG` holds the C gates' skip lines to the same list,
    and the release checklist runs both on all three release platforms. `RUNNER_RELEASE_GATE=record`
    with `RUNNER_RELEASE_GATE_RECORD=FILE` is the collection pass a platform's entries are built
    from: it records every skip, in make's own pytest steps too, and fails nothing.
  - **The device is read, never assumed:** `--runner` is the file it names (a relative
    `./runner` searched PATH and graded a CUDA host as having no device), and a runner that does
    not exist, cannot be run, or whose `--caps` cannot be read is an error, not "no device".
  - **A failed run is no gate record:** the checklist's gate pipelines set `pipefail`, so
    `make ... | tee LOG` keeps make's status (it was tee's, 0 whatever make did), and
    `--c-log` fails a log that shows a failed step (make's `***` line, a pytest failure or error,
    a step's nonzero exit). A run whose C skip lines were all listed passed both commands even
    when `test-python` failed after them.
  - **The OS is read, never guessed:** a `sys.platform` other than linux, darwin or win32 is an
    error. MSYS2's Python on a Windows host says `msys`, and the gate read that as Linux.
  - **Each test's stdout line is whole in a gate log:** every test binary sets its stdout to line
    buffering first (no buffering on Windows, whose C runtime treats line buffering as full
    buffering). Block-buffered into a pipe, a test's stdout was cut mid-line by a stderr report,
    and the gate's scan of the log could not match the report.
  - **The list:** 490 platform and design entries, one per test or per command, from a complete
    record-mode pass of `make test` on each release platform (Linux and Windows on CUDA, macOS on
    Metal). Environment gaps (a tool, package, build or fixture the
    host lacks) are not listed, so the gate fails on them until the host provides them.
  - **Tests that only skipped:** the CUDA-absence case now runs on a CUDA host with the device
    hidden (`CUDA_VISIBLE_DEVICES=-1`), where it used to skip, so no release platform ran it;
    the cache scan's symlink case skipped on every Windows host, the hosted job too, though that
    job can make links; it now skips only where making one fails with WinError 1314;
    `test-quantize` removes the two files it left in the repository root.
  - **A kv-tol configuration that loaded and then failed** (the load, a prefill or a decode step
    returning no logits) is a FAIL; it used to read "skipped" in the checks after it, so the gate
    passed. Only a configuration this host cannot run as asked is a skip.
  - **The real files the gates need** (R6.152.4): the release checklist names each one with
    its repository and revision, sha256, size, the gates that need it and the `runner --pull`
    line that fetches it. A test run never fetches one; its absence fails the gate. The Metal
    quant parity (`test-metal-kquant`) runs on one published file, bartowski's
    SmolLM2-360M-Instruct IQ3_XS, and prints and asserts the tensor types it holds; the three
    files it named before had no recorded origin, and the checklist says type by type where
    each type's Metal parity now runs.
  - **`RUNNER_RELEASE_GATE`, `RUNNER_RELEASE_GATE_ALLOWLIST` and `RUNNER_RELEASE_GATE_RECORD`**
    are in the inert set, so a
    gated run's binaries print no unknown-switch warning.

- **Server reports truthful decode-microbatch status, decline reasons, and honest counters (R3.82.1).**
  - **Truthful startup banner:** `runner --serve --parallel N` (`N > 1`) prints `, continuous batching` only when the model's decode microbatch actually engages; otherwise it prints `, batching off (<reason>)` stating why.
  - **Structured decline reasons everywhere:** `batch_eligible` (CUDA and Metal), `model_batch_create`, and the scheduler report the exact decline reason, including LoRA adapters, MoE / Gemma-4 dual-branch models, Inkling 2 (one stream at a time), server-wide speculative decoding (MTP, draft model, explicit lookup), partial GPU offload, CPU route, and missing batched twin kernels (scanning all layers and the output head to name every distinct missing tensor type, e.g. `tensor types lack batched kernels: Q2_K, IQ1_M`). Exposed once in the startup banner, in `GET /v1/capabilities` (`batching.engaged`, `batching.reason`), and in `GET /metrics` (`runner_batch_engaged` gauge and `# HELP` line).
  - **Honest batch vs solo-fallback counters:** `batch_steps` / `runner_batch_steps_total` and `batch_sequences` / `runner_batch_sequences_total` now count only microbatch steps that genuinely ran batched on the device (width >= 2); solo sequence decode steps (width-1 rounds, sequential fallbacks on declined models or after runtime GPU failure, and speculative verify rounds) increment `batch_solo_fallbacks` / `runner_batch_solo_fallbacks_total` instead (one per solo sequence decode step or verify round).
  - **Immediate orphan release after solo fallback:** `model_batch_decode` now checks `gpu_batch_release_orphaned()` right after the sequential fallback loop too, releasing the batch's device buffers and upload reference immediately when the lead loses its backend during a one-member fallback rather than holding them until the next decode or teardown.

- **Qwen4's MTP head selects past the indexer's budget, as the main layers do (R22.15, the CPU route).** The head's block checked the indexer's four tensors but bound them only on the trunk, so its attention ran dense; below the budget that is the same thing, past it the publisher's layer is indexed and Runner's was not. The block now binds its indexer and selects by the trunk's own rule with the trunk's budget and ratio: the budget's worth of complete groups by score, a tie at the cut keeping the lower group, plus its own incomplete group, and the whole causal span while a row has no more complete groups than the budget. Output cannot move: every draft is verified against the target's own sample. Only how many drafts are accepted can.
  - **What the publisher states, and what it does not.** The publisher's configuration (transformers 5.27.0, `configuration_qwen4_moe.py`) makes every MTP layer `indexed_attention` and has one budget and one ratio. Its code ships no MTP forward: both Qwen4 model files drop the head's weights on load. So the head is held by the byte gate, not by a reference, and each draft step's row selects for itself, as one forward of an indexed layer does.
  - **Trace and replay.** `RUNNER_QSA_TRACE` writes the head's block as its own layer, numbered after the trunk's. `RUNNER_QSA_REPLAY` pins the trunk's layers only: a reference has no head layer to replay.
  - **Tests.** On the toy fixture (`tests/test_qwen4_qsa.py`): the head's rows past the budget keep exactly the canonical score's top groups, ties to the lower group, recomputed in the test from the trace's own query and keys; greedy output with `--mtp` equals greedy output without it at draft depth 1 and 2, with the head's rows selecting; and below the budget the head's logits are the same bytes whether or not its index is live.

- **Metal's activation kernels compute the SiLU and the sigmoid as the CPU route does, with an exp within an ulp of the host's and an IEEE divide (R6.123).**
  - **What was wrong:** the Metal library is compiled with default options, so a bare `exp()` in a shader is the device's fast exp, and its error differs between Apple GPU generations. On one Apple GPU generation it was up to 16 ulp from a correctly rounded exp in [-20, 20] and up to 64 ulp near ±87; libm's `expf`, which the CPU route's `silu_f` and `sigmoid_f` use, stays within 1. The SiLU in `k_silu_mul` inherited that error, and `test-kv-tol`'s k8v4 arm on `test-q40.gguf` read 5.48x its floor on that device (limit 3.0x) in every release back to 1.1.3, while an older generation read 0.01x. Five of the ten activation sites also lacked the CPU's -80 cut point, so a -inf input gave NaN where the CPU gives 0.
  - **What changes:**
    - Two device functions, `act_silu` and `act_sigmoid` in `src/kernels.metal`, mirror `act.h`: the same -80 and 80 cut points, `precise::exp`, which measured within 1 ulp of libm's `expf` on the newer generation, and `precise::divide`. The divide makes every kernel compute the order `act.h` and a strict build write, `(x / (1 + e)) * up`, on every input: with a bare `/` under default options the compiler may fold the caller's multiply into the division, and whether it does depends on the code around it (the cut point's select changes it), so the order differed between kernels and builds.
    - All ten activation sites call them: `k_silu_mul`, `k_head_sigmoid_mul`, `k_sigmoid_mul`, `k_moe_actmul`, the fused MoE gate+up+act kernels (`MOE_GUA_KERNEL`), `k_dn_conv`, `k_dn_recur`'s beta, `k_dn_gnorm`, `k_m2_conv` and `k_m2_gnorm`. gpt-oss's `swiglu_oai` (used by `k_moe_actmul` and the fused MoE kernels) keeps its own -50 cut point and alpha, as `gated_act` does, and now uses `precise::exp` and `precise::divide` too. Softmax exps, tanh, log, rsqrt and sqrt are unchanged here.
    - `tests/test_metal_act.m` (`make test-metal-act`, run by the Metal shader gate in `make test` on macOS) runs each of the ten kernels as the backend dispatches it, on boundary inputs (zero, the smallest normals, ±20, the cut points, the exp overflow edge near 88, ±infinity) and an even grid over [-90, 90], against the CPU's functions (`act.h`, and `gated_act`'s swiglu branch) with a stated bound of 8 ulp per element and of 0.5 ulp for each kernel's mean signed error over [-20, 20] (a same-sign error adds up through the layers even when every element is inside the first bound). On the newer generation every check reads at most 5 ulp and a mean signed error of at most 0.19 ulp; on the previous commit all twelve checks fail, the SiLU and sigmoid kernels at about 0.68 ulp mean signed.
  - **Result:** on the newer generation `test-kv-tol`'s k8v4 arm reads 0.01x on `test-q40.gguf` and 0.03x on `test-q4k.gguf` (1.29x with the exp change and a bare divide), and 36 of the 37 macOS pinned replies that could be run match their pins byte for byte. The one that moves is MiniCPM5-2B Q4_K_M's Metal reply, at its fifth token, where " closest" and " smallest" are within 0.004 nats of each other on every route: the CPU keeps " closest" by 0.0032 nats, the previous Metal kernels kept it by 0.0017, and these choose " smallest" by 0.0035, which makes the reply byte for byte the Windows CUDA pin's. The fact the row checks is still found. That arm sits on one K/V quantiser tie on both generations (R6.161.1). Pinned Metal replies that move are re-recorded with `scripts/model-tiers.py --record` after merge.
  - **Cost**, on the newer generation, Q4_K_M files, ten rotated rounds each, 95% bootstrap intervals:
    - The exp and cut points: none resolved (prompt and decode within ±1%, every interval including 1.0, on SmolLM2-1.7B, Qwen3-4B and granite-4.0-h-micro).
    - The divide: none resolved on SmolLM2-1.7B and Qwen3-4B; granite-4.0-h-micro's prompt processing reads 0.9966x (0.9952x to 0.9981x), 0.34% slower, and its decode none resolved. That cost is accepted: it buys the written order on every input on every generation.
    - The MoE sites' cost was not measured: no Metal-routed MoE model has a macOS pin.

- **All gate-built model fixtures are now file targets declared by `tests/test_fit_matches_load.py` (R6.161.10).**
  Promoted the remaining 19 inline gate fixture generators (the `attn-split-*` head-width
  and MoE variants, `test-load-oom-*`, `test-deepseek2-wide.gguf`,
  `test-spec-cpu-granite-dense.gguf`, `test-hybrid-batch.gguf`, `test-apertus-batch.gguf`,
  `test-spark-swa.gguf`, `test-noisy-norms.gguf`, and `test-fp16ovf.gguf`) to Makefile
  file targets, wired `test-attn-split`, `test-gates-core`, `test-gates-batch`, and
  `test-tc-overflow` to depend on them with one generator line per fixture, and added
  them alongside `test-g4h.gguf` and the four remaining Inkling 2 gate fixtures to
  `FIT_FIXTURE_TARGETS` and `tests/test_fit_matches_load.py` (`191` checked geometry
  cases plus `5` listed Inkling 2 `FIT_NO_GEOMETRY` cases, identical in a fresh tree and
  after the C gates).

- **Empty assistant turns with absent, `null`, or `[]` content are accepted across all chat surfaces (R10.35).**
  - **What was wrong:** a turn cut short by the loop guard or `max_tokens` inside reasoning can end with empty visible content and no tool calls. Clients that omit empty keys or strip thinking blocks send that assistant turn back with `content` absent, `null`, or `[]`, and Runner refused previously-unaccepted spellings with HTTP `400`.
  - **What changes:** on `/v1/chat/completions` (and `POST /v1/runner/contexts`) and `/v1/responses`, an assistant message with no other payload whose `content` is absent, `null`, or `[]` is read as `""` and rendered as an empty assistant turn. On `/v1/messages` (and `/v1/messages/count_tokens`), an assistant message whose `content` is absent or `null` is read as `[]` (contributing no turn, matching a thinking-only array once thinking is dropped). No previously accepted request changes on any surface; non-assistant roles and non-string/non-array `content` values remain refused with HTTP `400`.
  - **Manual:** corrected the loop-guard section in `MANUAL.md` to match the wire (`finish_reason` `length` with `runner_telemetry.finish_detail` `loop`, `incomplete`/`max_output_tokens` on Responses, `stop_reason` `max_tokens` on Messages) and documented how each surface handles a replayed empty assistant turn.

- **A server slot that cannot get its device memory stops the start, instead of quietly running on the CPU (R3.82.6).**
  - **What released versions did:** with `--parallel N` on a CUDA device, each slot after the first
    allocates its own device buffers (its KV cache, scratch and state) beside the shared weights. When
    one slot's buffers did not fit, that slot fell back to the CPU and the server kept it. The only
    sign was a `gpu: ... failed: out of memory` line during startup. From then on, every request that
    slot took was answered on the CPU, while the other slots answered on the device. Checked on
    1.24.0: at `--parallel 8`, one request in eight ran on the CPU. If you saw one request in N run
    at a different speed from the rest, or, on a model whose CPU and GPU results differ slightly,
    give different text, this was the cause.
  - **Now:** every slot must run where slot 0 runs, or the server does not start. It exits with
    status 1 and an error that names the slot, how much device memory its buffers need, how much was
    free, and which buffer was refused (`error: slot N could not get its device state: its buffers
    need X MB on the device and Y MB was free (...)`). Fewer slots, or a smaller
    `-c`, may fit. The reverse case also stops the start: slot 0 falls back to the CPU but a later
    slot gets the device. A one-slot load whose device setup fails still runs on the CPU, as before.
    Every slot on the CPU by choice (`--gpu off`) is not a mismatch.
  - **The same route, not only the same device:** a slot on the device with another placement (another
    split of the layers, other experts on the host) also stops the start, naming the fields that
    differ. The route compared is the one the receipt hashes. Slots of one file normally share one
    placement; a slot without a file identity plans its own, and under `--cpu-moe auto` a slot whose
    first device setup fails retries with fewer expert banks on the device.
  - **How:** a slot's device buffers are now listed once, by name and size, in one function
    (`model_gpu_inst_rows`). The CUDA backend allocates from that list and frees from it, the same
    buffers in the same order as before, byte for byte. A host test (`make test`) checks the list
    against the 36 allocations measured for a second gemma-4-26B slot before the change. A CUDA-gate test
    (`tests/test_slot_device_state.py`) uses a new test switch,
    `RUNNER_TEST_GPU_INSTANCE_OOM=K`, to refuse the K-th device setup. It checks that the start
    ends within a time limit and that no request is answered.

- **Range-check JSON number reads into `int` and `float` fields across session images and file/request readers (R6.161.18).** Added `jv_int`, `jv_int_range`, `jv_float`, and `jv_float_range` in `src/json.c` / `src/json.h` so untrusted JSON numbers are verified finite and within bounds before casting, preventing undefined behaviour (`float-cast-overflow` under UBSan) on out-of-range values such as `top_k: 4.095e10` or `temp: 1e100`. `src/session.c` now validates every numeric header field through those helpers and refuses a malformed or out-of-range session image naming the offending field; swept `src/kvsnap.c`, `src/envelope.c`, `src/derive.c`, `src/server.c`, and `src/main.c` to eliminate remaining unchecked `(int)jv_num` and pre-range integer casts.

- **DeepSeek-V2-Lite Chat Q8_0 Linux CPU tier-smoke pin re-made under the release recipe (R6.147.3).**
  The old pin (`eae8d81a`) came from a local build, and no release ever gave it.
  The cell (`deepseek-v2-lite-chat-q8_0`, `linux-x86_64-cuda`, `cpu`) is now pinned and recorded at `cedb5bd6` from equal runs of the `linux-compatibility-candidate` release-recipe build of `68fe6894` (`7ec04aed`, Ubuntu 24.04, gcc 13.3.0, `-march=x86-64-v3`), matching released `v1.13.0` and `v1.24.0`.

- **The `linux-x86_64-cuda` device class is now owned hardware (R6.142, R6.147.3).** [docs/device-evidence.json](docs/device-evidence.json) marks `linux-x86_64-cuda` `"owned"`, hosted by an `RTX 5060 Ti 16 GB` (`last_verified` names the card a run executed on), with the lent `RTX PRO 6000 (MIG slice)` listed as extra evidence when present and never depended on. Both release gates (`scripts/device-evidence.py` and `scripts/model-tiers.py --gate` via `scripts/check-release.py`) now require current device evidence and a recorded Tier 1 validation pass on `linux-x86_64-cuda` before cutting a tag, as on `windows-x86_64-cuda` and `macos-arm64-metal`. Regenerated [docs/model-support.md](docs/model-support.md) so `linux-x86_64-cuda` rows and cells no longer carry the borrowed-hardware superscript (`<sup>b</sup>`) or `(borrowed hardware)` qualifiers.

- **Measured build provenance on new tier-smoke pins and Linux release-recipe Tier 1 gate in `check-release.py` (R6.147.3).**
  - `scripts/tier-smoke.py --pin` now requires and records `binary_sha256`, `compiler`, `flags`, and measured `release_asset` / `provenance`. `'release binary'` and `'release-recipe build'` are recorded only when verified: the binary's sha256 appears in `SHA256SUMS` beside `BUILD-INFO.txt`, commits agree, and `BUILD-INFO.txt`'s compiler agrees with the binary's own reported compiler (and ELF `.comment`). Anything else is recorded as `'local build'`; `--build-origin` may only lower provenance, never raise it.
  - `scripts/model-tiers.py --check` validates `tests/compatibility/tier-smoke.json` (refusing new pins without a build block) and reports Linux Tier 1 cells lacking release-recipe provenance without failing everyday CI.
  - `scripts/model-tiers.py --gate` and `scripts/check-release.py` (`--model-tiers`) now enforce `docs/model-tiers.json`'s `policy.gate` plus Decision 1 for Linux classes: a release tag is refused when a Tier 1 row lacks a pass on owned hardware, carries a failure on any backend, or has a recorded Linux cell whose provenance is not `'release binary'` or `'release-recipe build'` (naming the row and what made its record).
  - Added the release-step note in `docs/release-checklist.md` to re-make Linux Tier 1 tier-smoke cells from a release-recipe binary.

- **Serve soak device-memory measurement reads only the server process (R6.161.15).**
  Previously, `scripts/soak-serve.py`'s `gpu_mem_mb()` fell back to device-wide
  `nvidia-smi --query-gpu=memory.used` (and summed device rows in `parse_smi_table`)
  whenever the server's PID had no row in `--query-compute-apps` (including `--attach`
  mode, CPU-only runs under `--gpu off` or `CUDA_VISIBLE_DEVICES=""`, containers hiding
  host PIDs, and Windows WDDM where per-process VRAM reads `[N/A]`). That caused a
  concurrent GPU job on the same host to produce false memory-growth findings in an
  unrelated soak, and caused missing-PID runs to report `"measured"` using the device
  total instead of saying device memory was not measured.
  Now `gpu_mem_mb()` and `parse_smi_table()` read only the server's own PID (using
  `self.proc.pid` when managed or `GET /v1/capabilities` `"pid"` under `--attach`) and
  return `None` (`not measured`) when no numeric row exists for that PID, never the
  device total and never `0`. CPU-only soaks (`--gpu off`, `--gpu 0`, `-ngl 0`,
  `CUDA_VISIBLE_DEVICES` disabled, `RUNNER_TEST_GPU_OFF`, or `profile.gpu == false` from
  `GET /v1/runner/provenance`) skip `nvidia-smi` completely. When a GPU server's device
  memory cannot be read, leak phases print `device memory was not measured`, record
  `not measured (...)` in the report, and fail with exit 1 when `--require-gpu-memory`
  is set.
  Tested by `tests/test_soak_serve.py` with a stand-in `nvidia-smi` first on `PATH`
  covering concurrent other-process growth, MIG plain-table fallback, server-own growth,
  missing PID and Windows `[N/A]` rows with and without `--require-gpu-memory`, macOS
  `phys_footprint_bytes`, and zero `nvidia-smi` calls on CPU-only soaks.

- **Inkling 2 Mini on Windows CUDA now respects the OS video-memory budget (R6.141).**
  Previously, Inkling 2 Mini's CUDA route sized its placement from the driver's raw
  free-memory figure (`cuMemGetInfo`) alone, ignoring the per-process WDDM video-memory
  budget (`QueryVideoMemoryInfo`). On Windows, when the OS budget sat below the driver's
  free figure, the route could place weights past the OS budget, causing Windows to page
  device memory over PCIe with severe slowdowns and no diagnostic message.
  Now every CUDA placement and fit path (including Inkling 2 Mini's fit and load and
  `--reserve vram=P` auto-fit context sizing) reads one shared budget function
  (`gpu_device_budget` / `model_gpu_budget_plan`) bounded by `os_budget - os_usage`.
  `-c 0` with `--reserve vram=P` now sizes the automatic context from the smaller of
  driver free memory, the OS video-memory budget, and `P` percent of total VRAM rather
  than `P` percent of total VRAM alone.
  When the OS budget binds, Inkling 2 Mini places within it (stepping down through the
  expert ladder, `--cpu-moe`, or CPU fallback with a reason when nothing fits), names the
  binding OS budget in `--info fit` (`dev os budget`) and on the load line, and reports
  the effective budget used in `--info fit --format json` (`plans.device.placement.budget_bytes`)
  instead of the device total. On Linux, where no OS video-memory budget is published,
  Inkling 2 Mini's placement is unchanged.
  Tested by `test-autofit` (`model_gpu_budget_plan` and `RUNNER_TEST_GPU_OS_BUDGET` parser
  unit tests), `tests/test_inkling2_kept.py::test_os_budget_seam_bounds_inkling2_fit_and_load`
  (`make test-cuda-ink2-pytest` / `scripts/cuda-gate.sh` `ink2-pytest`), and
  `tests/test_cuda_fit_full_offload.py::test_autofit_context_respects_os_video_memory_budget`
  (`make test-cuda-gated` / `scripts/cuda-gate.sh` `cuda-gated`).

- **`make test-python` covers the same cases in every tree (R6.161.9).**
  - **What was wrong:** what the Python suite covered depended on what earlier targets had left in the tree.
    - After `make test-python` alone in a fresh tree, five cases skipped because `test-bf16.gguf` and `test-q4k.gguf` were "not generated": only the C gates built them.
    - `tests/test_fit_matches_load.py` took its cases from every `*.gguf` at the tree root, so a tree where the gates had run gave 126 more cases than a fresh one. A fixture that did not load was skipped.
  - **What changes:**
    - `make test-python` builds every fixture a test opens from the tree root by name, and every fixture the fit test declares. A test that skips because its fixture was "not generated" fails the run.
    - The fit test's cases are a declared list of 115 fixtures, the same in every tree, with at least one fixture of every model family the test covered before. A declared fixture that is missing, that the fit gives no geometry line for, or that does not load fails.
    - An Inkling 2 file is a listed case: its fit answers but prints no geometry line yet, so it cannot be compared with the load. The case fails once the fit prints one, until the file joins the checked list.

- **A T3 build refuses a training record whose binary hash is malformed, as the default build does (R6.161.8).**
  - **What was wrong:** `runner attest replay` checked a record's `build.binary_sha256` only for a `cpu-same-binary` record. A T3 build writes `cpu-t3-exact` records, and its replay read the build's flavor, commit and dirty flag but never the binary hash. So on a T3 build, a record whose `binary_sha256` was not a hash, or was missing, replayed and printed `VERIFIED`, where a default build refused it.
  - **What changes:** the replay now checks the record's form when it reads the record, before anything depends on its determinism class:
    - every hash field the record carries must be 64 hex digits;
    - `build.binary_sha256` must be present;
    - each other build field must have the form Runner writes.

    A malformed field is refused, and the refusal names it. Which class compares a field with the replaying binary is unchanged: the binary hash for `cpu-same-binary`; the flavor, commit and dirty flag for `cpu-t3-exact`.
  - **CI:** the T3 job now runs the whole Python suite in its T3 build.

- **A build-configuration switch relinks the test binaries (R6.161.7).**
  - **Why:** the build keeps its objects per configuration (`.build/<id>/`), but the test binaries
    in the repository root were not. After a default build, `make T3=1 test-gates-core` called
    them up to date: they were newer than the T3 configuration's older objects. So it ran the
    default-built gates, which could pass for the wrong reason. The same held for any switch of
    `PORTABLE_MATH`, `STRICT`, `CC` or `CFLAGS`. CI checks out fresh, so its jobs were not affected.
  - **Now:** every root test binary depends on `.build/config.stamp`. That file names the
    configuration last built and is rewritten only when the configuration changes, so a switch
    relinks them and repeated runs in one configuration do not. A switch costs one second: the
    stamp is written a second late, so it is newer than every binary linked before the switch
    (make compares whole seconds). `make -n` plans exactly the same
    relinks and writes nothing. `make test-makefile-sane` checks that a switch plans the relink,
    and a contract test keeps the list of root binaries complete. The `runner` binary was already
    safe: it is built in its configuration's directory and copied on every run.

- **Template conformance keeps its cached references between runs (R6.166.1).**
  - **Why:** since R6.166 the tool recorded a GGUF family's cached reference template under the
    pinned published file it was read from, but compared that record with the family's shelf path
    before reusing it. The two never matched, so on every run after the first all 22 GGUF families
    printed `ORACLE CACHE INVALIDATED ... the family now names gguf:models/...` and read their
    template again. Results were not affected, because the re-read came from the pinned file, but
    the cache never worked and the message said a source had moved when none had.
  - **Now:** one function names a reference's source for both the record and the check, so a second
    run reuses every cached reference and the message appears only when a source really moves.

- **The strict (T3) build's C gates run in CI, and pass (R6.161.5).**
  - **Why:** `make T3=1 test` stopped in `test-gates-core` on every system from 1.24.0 on.
    `test-nvfp4-dot`'s check 5 asserted that `vec_dot_multi` never takes its per-column fallback
    for NVFP4, but a canon build compiles the per-type kernels out of `vec_dot_multi`, so every
    column takes it: 35 over 2 to 8 columns. No CI job ran the T3 build's C gates, so nothing saw
    it.
  - **Now:** check 5 states what each build does. A canon build takes the fallback for exactly
    35 columns, and the results stay byte-equal to `vec_dot` (check 4). Every other build takes
    it for none. CI's `t3` job runs `make T3=1 test-gates-core`, with device steps skipping as in
    the other hosted jobs.

- **Nemotron 3.5 Bolt E4B's tool turns render as NVIDIA's template writes them (R6.147.1.1).**
  - **Why:** NVIDIA's chat template for Nemotron 3.5 Bolt E4B is Google's Gemma 4 E-series template with one
    change. When an assistant message carries text and tool calls, the text goes before the calls. Google's
    template puts it after the tool results. Runner rendered every Gemma 4 E-series file Google's way, so a
    Bolt conversation that replayed such a turn showed the model a turn its training never wrote.
  - **Now:** a new form, `gemma4-bolt`, is picked from the template's own text (the construct that is that
    change), never from the file name. Every other `<|turn>` template keeps its form: Google's 12B/26B-A4B/31B
    template stays `gemma4-mainline`, Google's E2B/E4B and any template Runner does not know stay `gemma4`.
    `--chat-template gemma4-bolt` forces it. In that form the text comes first, then the calls and their
    results, and after a tool result the model's turn stays open for its answer.
  - **The fix in the publisher's template:** NVIDIA's template before 2026-11-16 closed the model's turn after
    a tool result when the turn had text, so the next answer opened a new turn. The publisher fixed this, and
    its files uploaded on 2026-12-04 carry the fix. Runner renders the fixed form for the older Bolt files
    too.
  - **Measured:** the template-conformance matrix compares `gemma4-bolt` with the publisher's
    `chat_template.jinja` at nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16@45cdd367, pinned by its sha256, the
    template the current GGUFs embed byte for byte: 23 of 23 cases are identical, as text and as tokens. Every
    other family's result is unchanged. Against Google's E-series template the only case that differs is
    an assistant turn with text and a tool call; against NVIDIA's pre-fix template, the only difference is
    the `<turn|>` the fix removed.
  - **The limitation is gone:** the Bolt row no longer says that such histories are rendered Google's way
    (R6.147.1 stated it until this change).
  - **Not rendered:** `conversational_mode`, which NVIDIA's template uses to add a spoken-conversation
    system line, is not a Runner request field.

- **The one-copy check for the portable math reads AArch64 code too (R6.164.1).**
  - **Why:** `test-pmath-one-copy` (R6.164) found pmath's Cody-Waite constants by looking for their eight
    bytes in each object. AArch64 clang builds a double in a register from 16-bit immediates
    (MOVZ, then MOVK into the other halves), so no eight-byte copy of it exists, and the check failed
    every `make test` on Apple Silicon ("missing Cody-Waite constants" in a correct `pmath.o`). Its
    other half, no reduction constant in a fast-math object, could never fire on AArch64 for the same
    reason.
  - **Now:** the check also replays each register's MOVZ/MOVN/MOVK run from the disassembly and looks for
    the constants among the values built there, beside the byte search. On an Apple M1 the real
    `pmath.o` passes; a fast-math body planted in a non-strict object fails as "outside strict objects:
    inv_ln2"; and the gate now sees the inline bodies in two of the five strict Inkling objects (it saw
    none on AArch64 before). On x86-64 objects the verdicts are the same as before.
    Each object's own header decides how it is read: an AArch64 object needs its disassembly, and a
    disassembler that is missing, fails or prints no instruction is an error naming the object; an
    x86-64 object is read by its bytes alone. The summary line counts the objects read each way.

- **Nemotron 3.5 Bolt E4B follows the publisher's replacement file (R6.147.1).** On 2026-12-04 the publisher replaced `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf` and the history of `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB`, and of its BF16 repository, so the revision the roster pinned (`1db54d5b`) is no longer served. The Tier 1 row now pins revision `f42033d1` (sha256 `813360d2`).
  - **The weights are unchanged:** all 720 tensors are byte-identical to the earlier file's. Only the chat template differs, by the publisher's fix for tool-call turns. Runner renders this model with its built-in Gemma 4 template, so the template fix in the replacement file does not change what Runner sends the model.
  - **Every cell recorded again on the replacement file** with Runner 1.24.0: Windows CPU and CUDA, Metal, and new Linux CPU and CUDA pins. Each gives the earlier reply byte for byte, and the CPU-against-CUDA check agrees on 9 of 9 prompts.
  - **The tokenizer reference** moves to the BF16 repository's revision `45cdd367`. Its 721 reference tokenizations are unchanged.
  - **A stale sentence removed:** the row claimed a 20-step `--train-gpu` LoRA smoke that is not on record. Its adapter block now states what 1.24.0 reports: training and adapter serving supported.
  - **A limitation stated:** for an assistant turn that has both text and a tool call, the publisher's template differs from Runner's Gemma 4 rendering, so such histories are rendered Google's way.

- **Portable math now runs in one strictly compiled object instead of inlining under fast math (R6.164).**
  - **What was wrong:** in released Windows default builds and `PORTABLE_MATH=1` builds since they took the portable math, `src/pmath.h` inlined its transcendental bodies into fast-math files. Under `-ffast-math`, the compiler folded Cody-Waite range reductions, contracted Horner steps into FMAs, and elided NaN and infinity guards, so one binary could return different bits at different call sites for the same input: `sin` and `cos` differed from the strict function above about `10` (by up to `6e-2` above `1e7`); `logf` of a negative number returned `-inf` and `logf` of `+inf` returned `709.78`; `tanh` of `NaN` returned `-1` after a long loop; and a few `powf` pairs were wrong.
  - **What changes:** every portable-math entry point (the four double helpers, six scalar float functions, and vectorized array loops for softmax and SiLU) is now compiled once in `src/pmath.c` with fast math and contraction off; non-strict files see declarations only, and a header guard rejects `-ffast-math` whenever inline bodies are requested. CPU results of Windows default and `PORTABLE_MATH=1` builds (generation and CPU training) can change once as they move to the strict functions. `T3`, Inkling (whose five strict objects remain byte-identical), and the Linux and macOS default builds (`libm`) do not move. The `--train-gpu` adapter of the published recipe is the same before and after.
  - **Tests:** `test-pmath-gate` verifies the four double helpers on boundary and near-tie inputs and all six float functions (including magnitude bands for `sin` and `cos`, `p_expf_sub_arr`, and an exhaustive `2^32` `--all` mode) from a fast-math loop caller against the strict reference; `test-pmath-one-copy` checks symbol and Cody-Waite constant confinement, zero fused double operations in strict objects, and the `-ffast-math` header guard; `test-portable-imports` verifies zero `libm` transcendental imports in portable builds.

- **The Tier 1 roster for the next release (R6.147).** The owner set it on 2026-12-08; [docs/model-support.md](docs/model-support.md) is rendered from it.
  - **Into Tier 1:**
    - the two Inkling 2 Mini selective files (`inkling-2-mini-selective-q6_k-expnvfp4-mix`, `inkling-2-mini-selective-q6_k-expiq3_xxs-mix`);
    - the Qwen3-4B tool-use adapter (`qwen3-4b-runner-tooluse-lora`) with its base file (`qwen3-4b-q4_k_m-bartowski`);
    - SmolLM2-135M-Instruct Q8_0;
    - OLMo-3-7B-Think Q8_0.
  - **Each new Tier 1 row carries the pass that admits it.** The Linux CPU and CUDA tier-smoke cells were recorded on 2026-12-09 against the committed pins (the adapter's CPU cell runs with its base file). The base file's pass is its Metal cell of 2026-11-26.
  - **Staying in Tier 1:** Nemotron 3.5 Bolt E4B and Mellum 2.1. The Qwen3.8-27B MTP head stays until the download count at release decides it and its trunk; the two Qwen3.8-Flash-Next rows (the 4-part set with its MTP head, and the MTP head file) stay on the same terms.
  - **Out of Tier 1:** the four Kvist-14B files move to Tier 2 and stay published.

- **Qwen4's sparse attention: the indexer's scores and selection as CUDA kernels, held bit for bit to the CPU (R22.11 PR 3c).** No route uses them yet: the device route still holds Qwen4's context to the indexer's budget, and the kernels join the forward in a later change.
  - **The kernels:** `k_qsa_score` computes each group's score in the one arithmetic `src/qsa_score.h` writes down: the canonical kernels' eight-lane tree with fused multiply-adds, and every other operation a single unfused rounding. `k_qsa_select` takes a row's cut by a radix select on the scores' bit patterns, then keeps every group above it and the lowest-indexed groups at it, as the CPU does. A score below zero or NaN, which the arithmetic cannot produce, comes back as the row's fault flag and is never ranked.
  - **The gate:** `make test-cuda-qwen4`, a new step of the CUDA gate, compares both kernels with the CPU's strict function on identical inputs, bit for bit: every score, the cut, every kept group and the gap. Its rows are generated (the admitted geometry, exact ties at the cut, ties at the cut spread across the selection's scan blocks, the zero plateau, a width with a tail, rows up to 8,304 groups with a 512-group budget, dense rows) and traced from a CPU run of the toy model. A traced row counts only if the CPU function, given the traced query and keys, first reproduces the forward's own traced selection; a layer with no row compared, a trace too short for its rows, or a row whose traced query is missing (all zero bytes) fails. It also injects a NaN and a negative score, which must come back as faults.
  - **The trace:** `RUNNER_QSA_TRACE` also writes the scores' own inputs, `q-LL.f32` (each position's index query) and `group-keys-LL.f32` (each complete group's key), so a device can be fed exactly what the CPU's selection read.

- **Qwen4's sparse attention scores its groups in one fixed arithmetic on every build (R22.11 PR 3b).**
  - **What was wrong:** the indexer's group score (each head's dot product of the query with a group key, the positive parts summed, divided by the square root of the width) was computed inside the model's fast-math code. There the compiler chooses the dot product's summation order and may replace the division with a multiply by a reciprocal. A native build and a release build could therefore give a score different last bits, and at a near-tie that decides which group is kept.
  - **What changes:** the scores, the cut, the kept groups and the gap are computed by one function, `src/qsa_score.c`, built as its own object with fast math and contraction off on every build. It uses the canonical kernels' eight-lane tree with fused multiply-adds, the heads summed in order, then a true division. `make test-makefile-sane` checks its compile line on the default and T3 builds, and `tests/test_qsa_score.py` holds every output bit to an exact rational reference of the same tree, including exact ties at the cut, the zero plateau and a width with a tail.
  - **The trace:** `RUNNER_QSA_TRACE` also writes `group-cut-LL.f32`, each row's own cut (the budget-th largest score, from the same function), so a near-tie's gap can be read in units of its cut's last place.
  - **Effect:** the same queries and keys now select the same groups on every build. Scores can move in their last bits against earlier releases, so a row whose cut was a near-tie may keep a different group than before.

- **The desktop tray is removed, with its flags and the instance registry (R25.1).**
  - **What goes:**
    - The macOS menu-bar, Windows notification-area and Linux StatusNotifierItem controller.
    - Its raise on a bare `runner`, `--serve` or `-i` at a terminal.
    - The flags `--tray`, `--tray off`, `--tray auto` and `--no-tray`, with no stubs left.
    - The per-process discovery records under the state root's `instances` folder, the tray lock and their sweep.
    - The C side of the startup lease, which only the tray used.
  - **The variables that went with it:**
    - `RUNNER_TRAY_TEST_HOST_GRACE_MS`;
    - the engine's reading of `RUNNER_UNVERIFIED_LEASE_TTL` (the Python client still reads it for its own lease, so a runner started with it set does not warn that it is ignored; the same goes for `RUNNER_API_KEY`, which the manual's Codex setup exports beside the server);
    - the test seams `RUNNER_TEST_INSTANCE_SWEEP_DELAY_MS`, `RUNNER_TEST_INSTANCE_SWEEP_MARKER`, `RUNNER_TEST_REGISTRY_READONLY`, `RUNNER_TEST_TRAY_CONFIG_INSTALL_FAIL`, `RUNNER_TEST_TRAY_OPENER` and `RUNNER_TEST_TRAY_SEND_CHUNK`.
  - **Using a removed flag:** it is now refused as an unknown option, like any other.
  - **A bare `runner`:** it prints the usage and exits 1 everywhere.
  - **What stays:** the startup lease's file format and folder, which the Python client and the Suite take in their own code. The Python client no longer passes `--no-tray`; it launches Runner over pipes, where no tray was ever raised.
  - **The Suite:** it launches Runner with `--no-tray`, so it must drop that flag and take this release as its minimum Runner. That Suite change merges before this release is cut.
  - **Dojo:** its Runner start script passes `--tray off` under SSH or `DOJO_RUNNER_TRAY=off`, so Dojo needs its own change before a Runner with this release is installed there.

- **Template conformance rests on files anyone can fetch (R6.166).**
  - **Why:** the token check read whichever of a family's listed GGUFs was on the shelf, and most
    had no recorded origin: renamed local files, a `tinyllama-q2k.gguf` stand-in, vocab-only files
    with no recorded build, and same-named files that differ between uploaders (two recorded
    files sat at a different repository from the one a name search finds first). An admission
    resting on one could not be repeated.
  - **Now:** every family with an oracle reads one vocab-only tokenizer file pinned in
    `tests/compatibility/tokenizer-sources.json`: the KV metadata of a published GGUF (repository,
    full revision, sha256 and size from the Hub's own record), with no tensors, made by
    `scripts/derive-tokenizer-gguf.py` from range reads at that revision (a few megabytes where
    the model is gigabytes). The record also pins the template GGUF of the 22 families whose
    oracle is a GGUF's own template, and keeps two formerly recorded sha256s that are no longer
    published. `--from-record` puts every pinned file on a shelf.
  - **The tool** names on each family's line the file it used and its sha256, refuses a file that
    is not the pinned one, and has one visible escape, `--allow-unpinned`: the line says
    `UNPINNED`, the run exits 2 and is not an admission, and `--write-baseline` refuses it.
  - **Measured:** the harness reads only the KV section, so the derived file tokenizes as the full
    file does; ten families of five tokenizer kinds gave identical results line for line on the
    full and the derived file. Every family re-run on the derived files: none moved against the
    baseline (39 unchanged, 22 first records, and mistral-sys, itself a first record, with one
    case the reference refuses, reported as not checked).

- **A quantised KV cache's device gates judge the codes, and Metal's q8 store rounds ties as the CPU does (R6.161.1).**
  - **The Metal fix:** the shader library builds under fast math, whose divide is not correctly
    rounded: on an Apple M1 `1.0f / d` came out 2 ulp off, so a q8 element whose
    `x * 127 / amax` is exactly `k + 0.5` in the CPU's arithmetic was stored one code toward zero,
    where `q8_quant_row` rounds away. The q8 and fp4 store now divide with `precise::divide`, and
    `test-metal-kvfp4` checks q8 too: 6,826 constructed exact ties plus two real blocks from
    SmolLM2-135M's k8v4 cache, red on the old shader (29 of 128 rows) and byte-identical now.
  - **The gates:** `test-gpu-identity` (its `GPU_ID_KV=q8|fp4|k8v4` cases) and `test-kv-tol` now
    tap the floats each backend's KV store quantises (a test seam, `model_params.kv_tap`, off by
    default and changing no arithmetic, on the CPU, Metal and CUDA) and compare the stored codes.
    Each side's codes must be the CPU quantiser's on that side's own floats. Where the two differ
    by a rounding straddle (adjacent codes or scales, the values within 4x the f16 arm's largest
    difference in ulps of the block amax), a CPU replay takes the device's block; any other
    difference fails, and the straddle counts have limits. The device's logits are then judged
    against that replay; the direct figure is printed beside it. One element at 98.499992 on the
    CPU and 98.500000 on an Apple GPU had moved olmo2's q8 identity case from 5.8e-08 to
    3.96e-05 of range, and `make T3=1 test-metal-olmo2` was red on main for the same reason.
  - **Bounds back to 1e-5:** `test-cuda-olmo2`'s h32 q8 and gqa fp4 arms, held at 1e-3 since
    2026-11-24 because a straddle there moved the logits, now hold the house's 1e-5 against the
    replay like every other compact-cache arm.
  - **The release checklist** runs the Metal gates on the canonical (T3) build too:
    `make T3=1 test-metal-olmo2` was red on main on an Apple M1, unseen, because only default
    builds ran them.
  - **The manual** states the rounding rule of `--kv q8` and `fp4` (a q8 tie rounds away from
    zero) and that backends store the same codes for the same values.

- **A Qwen4 load is held for a device only when the device backend takes the model (R22.11 PR 3a).**
  - **What was wrong:** where a device route was possible, Qwen4's sparse attention context was held to the indexer's top_k (2,048 tokens), or the load refused without `--gpu off`. "Possible" meant only that a device exists. On a Mac, Metal declines Qwen4 and runs it on the CPU, so a load there was held, or refused, for a device it never gets. The same was true when a CUDA start declined the model or failed: the CPU run kept the device's hold.
  - **The cause:** the route was decided before the backend had said whether it takes the model.
  - **What changes:**
    - The load asks the backend first, with the same admission the device start makes (each backend's `gpu_takes`). The question is quiet and loads no driver, and the device start asks it again aloud, so a reason prints once.
    - A model the backend declines runs on the CPU route at the CPU's context cap, with no `--gpu off` needed. `runner --info fit` reports the same.
    - The CUDA backend, which takes Qwen4, keeps the hold as before.
    - A device that fails to start after the backend took the model (a driver or memory failure) no longer leaves its hold on the CPU run that follows: the context is decided again, as a `--gpu off` load decides it, and one stderr line says so.

- **Release gates and i-quant tests stand alone without `llama.cpp` (R6.159, R6.152.1).**
  - **Self-contained fixture generation:** `scripts/gguf_fixture.py`, `scripts/make-test-model.py`, and
    `scripts/make-test-moe.py` now emit deterministic fixtures for `Q2_K`, `Q4_1`, `Q5_0`, `IQ1_S`,
    `IQ1_M`, and `IQ4_XS` (including 257-row odd-output-row fixtures and quantized MoE experts), while
    `Q5_K`, `Q5_1`, `IQ3_XXS`, and `IQ4_NL` fixtures are generated directly by Runner's own quantizer
    (`runner --quantize`). Independent round-trip tests in `tests/test_iquants.py` check each Python
    encoder's `decode(encode(x))` against its quantization step and scale packing.
  - **Outside dequantizer anchor (`tests/test_quant_kat.c`):** committed known-answer vectors in
    `tests/fixtures/quant-golden/ggml-b12642-dequant-kat.bin` (14 formats: all 9 IQ types plus `Q2_K`,
    `Q4_1`, `Q5_0`, `Q5_K`, `Q5_1`; 8 blocks per format covering zero scale, largest finite fp16 scale,
    negative/subnormal scales, all sign-pattern classes, first and last grid entries, and seeded random
    blocks; generated once from unmodified `ggml-quants.c` at llama.cpp `b12642`) hold Runner's
    `dequant_row()` bit for bit in `make test` with zero external binaries required at test time.
  - **No `llama.cpp` requirement or silent narrowing in gates:** removed `LLAMA_QUANTIZE`,
    `llama-quantize-path`, `RUNNER_LLAMA_CPP_BIN`, and `RUNNER_IQ_FIXTURES` from `Makefile`,
    `scripts/cuda-gate.sh`, `docs/release-checklist.md`, and `tests/test_iquants.py`, along with all
    `"not exercised"` fallback branches in `test-cuda-tc-kq`, `test-cuda-batch-identity`, and
    `test-cuda-spec-identity`. `test-cuda-moe-legacy` builds its `Q5_0`, `Q4_1`, and `Q5_1` MoE
    fixtures natively, and `test-metal-iquants` moves from `DEVICE_OPT_IN` into `test-metal`.
  - **All 35 `tests/test_iquants.py` skips resolved (R6.152.1):** 26 device/TC/odd-row tests now run
    directly under `make test-cuda-iquants` (and 17 under `make test-metal-iquants`) with zero external
    tools; 9 new CPU tests (`test_iquant_cpu_scores_finite`) exercise all 9 IQ decoders on every
    platform including CI; and the 9 `test_iquant_matches_llamacpp_logprobs` tests that compared against
    `llama-server` are removed from pytest and preserved in the optional standalone script
    `scripts/compare-iquants-llamacpp.py`.
  - **CI contract:** `tests/test_ci_contracts.py` (`NoLlamaCppInGates`) enforces that no gate target,
    `scripts/cuda-gate.sh`, `docs/release-checklist.md`, or `tests/test_iquants.py` references
    `llama-quantize`, `llama-imatrix`, `RUNNER_LLAMA_CPP_BIN`, or `RUNNER_IQ_FIXTURES`.

- **Shadow mode is removed (R25.2).**
  - **What goes:**
    - The flags `--shadow-mode` and `--yes` (its "skip the question" switch), with no stubs left. Either is now refused as an unknown option.
    - The Python package `xyntetik_runner.shadow` (the bench, capture, replay, routing, delegation, tandem, install and receipt modules) and the `/shadow` entry points it installed into Claude Code and Codex.
    - The `agent` record kind of `scripts/eval-record.py` (an agent-bank run from a shadow replay's `evidence.jsonl`), with `runner attest lineage`'s line for it. `--require-eval` names `fidelity` as the kind it checks.
    - The page `site/pages/shadow.html`, the document `docs/shadow-boundaries.md`, the manual's shadow-mode section and flag row, the README entry, the Python README's section and the ownership page's shadow component.
    - The tests of the package and of the flag, the frozen repair-task fixture, and the delegation-receipt round trip. Record signing keeps its tests, generic over predicate types.
  - **What stays:** the Python client library (`xyntetik_runner`) and record signing (`runner attest sign`, `--sign-record`), generic over predicate types.
  - **Moving off it:** Shade carries the learning side (`xyntetik_shade.shadow`). Nothing in Runner reads or writes shadow replay evidence any more.

- **The CUDA gate's summary no longer names the login when HOME points away from the account's home (R6.165).**
  - **What was wrong:** the summary is committed as device evidence, and it writes a temporary directory under HOME (or USERPROFILE) from `~`. A launch whose HOME pointed at another folder kept its TMPDIR under the account's own home folder, and the summary recorded that path in full, login name and all. `tests/test_ci_contracts.py`'s case for an empty USER that python resolves asserts that the record names no login, and failed on a test Mac launched that way, so the failure depended on where the suite ran.
  - **What changes:** the gate's python also reports the account's home from the passwd database (empty on Windows and for a uid with no entry), and a temporary directory under it is written from `~` too. A new case gives the account a stand-in home through the passwd lookup, points HOME elsewhere and puts TMPDIR under the account's home: it failed on the unchanged gate and passes now, as does the case that found it. That case's no-login check now matches the login as a whole path segment of each recorded string rather than as a substring of the record, so a short login cannot pass or fail it by accident. The console notes keep the full path, as before.

- **`scripts/tier-smoke.py`: separate part-count mismatches from missing files (`R6.163`).** Passing fewer (or more) `--model` or `--with-model` paths than a row's file count now prints `row <id> has <N> parts; <M> given with --model` (or `--with-model`) instead of `file not found`, and an explicit path that does not exist on disk prints `<path>: no such file` rather than crashing with a `FileNotFoundError` traceback.

- **CI (`t3` job): run `tests/test_train_replay.py` under `make T3=1` (`R6.152.3`).** Added `tests/test_train_replay.py` (excluding only `test_replay_across_the_1_24_0_boundary_is_unchanged`, which requires `XR_RELEASE_1_24_0_BIN`) to the `t3` CI job in `.github/workflows/ci.yml` so `test_replay_of_an_exact_record_refuses_a_dirty_build_on_either_side` runs on every PR with `--no-skips`; fixed two `tests/test_train_replay.py` cases (`test_a_record_naming_a_variable_no_source_reads_is_refused`, `test_replay_cause_line_comes_from_the_record_math`) that mutated `cpu-t3-exact` records without marking `determinism` as `cpu-same-binary`; and added a deliberate T3 regression test (`test_replay_of_an_exact_record_refuses_an_environment_or_reason`) asserting that an exact record carrying an `environment` or `determinism_reasons` entry is refused before training on field `determinism`. The other 14 tests in `R6.152.3` already run with `--no-skips` in CI (`conformance-sanitized` `sanitized-geometry.xml` for the 9 `tests/test_hostile_geometry.py` cases; `t3` `t3.xml` for the 4 `tests/test_canon_gaps.py` cases and 1 `tests/test_train_segments.py` case).

- **Tests & release checklist: close all 5 `R6.152.5` never-run cases.** Scoped the two Clef-only tests in `tests/test_lora_qwen35.py` (`test_a_qwen35_adapter_serves_on_clef`, `test_an_adapter_reaches_the_clef_decision`) to a dedicated `clef_fx` fixture so they no longer self-skip on `[qwen35]`; added `tests/test_oms.py` to `ANCHOR_TESTS` in `Makefile` beside `tests/test_sign_model.py` so both `model-signing` cross-implementation tests run with `--no-skips` in CI `anchors`; and added the Linux CPU release-checklist step in `docs/release-checklist.md` naming `XR_RELEASE_1_24_0_BIN` (verified against `v1.24.0`'s `SHA256SUMS`) for `tests/test_train_replay.py::test_replay_across_the_1_24_0_boundary_is_unchanged`.

- **Gold-logits harness: pinned CPU environment and release-checklist step (`R6.152.7`).** Added [tests/compatibility/gold-logits-requirements.txt](tests/compatibility/gold-logits-requirements.txt) pinning `torch`, `transformers`, `accelerate`, `safetensors`, `tokenizers`, `kernels`, `numpy`, `pytest`, and all transitive dependencies at exact versions, and added step 3.7 to [docs/release-checklist.md](docs/release-checklist.md) to run `tests/test_gold_logits.py` offline on CPU with 0 skips. Verified in the pinned environment: all 6 previously failing tests (`transformers` 5.27.0 requiring `kernels==0.19.1`) now pass (25 passed, 0 skipped).

- **Diagnostics print a backslash as typed; the escape is now `%XX` (R10.34).**
  - **What changed:** the safe printer every diagnostic uses for text from a record, a data file or a path wrote a backslash as `\\` and every byte outside printable ASCII as `\xNN`. A Windows path such as `C:\Users\me\model.gguf` printed as `C:\\Users\\me\\model.gguf`. Now `%` is the escape introducer: every byte outside `0x20` to `0x7e` prints as `%XX` (two uppercase hex digits), a `%` prints as `%25`, and every other byte prints as typed, a backslash included. A Windows path reads as typed, and a non-ASCII file name shows in the percent form people already know (`caf%C3%A9.gguf`).
  - **What stays:** the output is still printable ASCII only, so C1 controls, bidi overrides and invalid UTF-8 cannot reach a terminal. Two different inputs still never print the same. A truncated diagnostic still never ends inside an escape. `tests/test_envelope.c` holds all three over every byte and every two-byte input.
  - **Who notices:** anything that matched the old `\xNN` form in Runner's stderr or stdout text. That text is for people, not parsers (`docs/versioning.md`); the JSON outputs are unchanged.

- **A `--gpu off` run no longer loads the GPU driver (R4.48.70).**
  - **What was wrong:** the route fingerprint, which every model load computes, looked the device up before it knew whether the model was on the GPU, and used the name only when it was. So a CPU-only run (`--gpu off`) loaded the CUDA driver library and opened the device nodes, or created a Metal device and compiled its shaders, for a field it then left empty.
  - **What changes:** the device is looked up only for a model on the GPU. The route text and route identity do not change on any route, since the device field was already empty off the GPU, so no session image or prefix snapshot is invalidated. Generation, `--score`, training and a server start under `--gpu off` now make no attempt to load the driver. `--info caps`, `--info adapter` and `--doctor` still look the device up, because they are asked about it.

- **A `RUNNER_` environment variable Runner does not read is named at startup and ignored (R6.162).**
  - **What was wrong:** Runner took any `RUNNER_` name without a word. `RUNNER_GPU=off` was set beside `--gpu off` in four test and build lines, and nothing ever read it. Every `RUNNER_` name outside a short inert set also counted as a switch, so a name nothing reads still changed the route identity, which keys every persisted row (prefix snapshots, session images), and entered a training record's `environment`.
  - **What changes:**
    - At startup, each `RUNNER_` variable no source file reads prints one line: `warning: RUNNER_GPU is not a Runner switch; ignored`. Retired names keep their own notice. The names the test harness and CI runners set (the inert set) are not named.
    - Such a name no longer counts: the route identity and a training record's `environment` are what they are without it. A replay refuses a record that names one, as it refuses an inert name: no run writes either.
    - Rows persisted while such a name was set (prefix snapshots, session images) are not reused once after upgrading, because their route identity included the name: a miss, never a wrong hit.
    - The names the test harness sets for a run (`RUNNER_REQUIRE_IQ_GATES`, `RUNNER_GPU_LOCK`, `RUNNER_TEST_MODEL`, `RUNNER_CONFORMANCE_UPDATE`, `RUNNER_TEST_LARGE`) join the inert set, so they are not named.
    - The names Runner reads are compiled in from the capability inventory (`src/runner_switches.h`, written by `scripts/capability-inventory.py`). Its check fails when the header is stale, or when a `"RUNNER_..."` literal in `src/` is read through a helper it does not recognise. That check found three switches read through the test-seam helpers and missing from the inventory: `RUNNER_TEST_JSRE_KEPT_MAX`, `RUNNER_TEST_JSRE_POOL_BYTES` and `RUNNER_TEST_METAL_WORKING_SET_MB`. They are now listed.
    - The four `RUNNER_GPU=off` uses are gone. Each site already had `--gpu off` or a `CUDA_VISIBLE_DEVICES` that hides the card, and `tests/test_fit_json.py` now hides CUDA cards for its device-route case (with `-1`: an empty value hides nothing on Windows, R6.152.8.1). No `RUNNER_GPU` switch is added.

- **Metal checks its rewritten identity matvecs at every shape the loaded model uses, over every row (R6.160).**
  - **What was wrong:** four Metal matvec kernels are rewrites of a simpler kernel and are used only on a device where they give that kernel's exact bits: `k_mvfc_q4_K`, `k_mvc_q8_0`, `k_mvc_q6_K` and `k_mv2_q6_K`. The load-time check compared them on fixed synthetic matrices of at most 37 rows, then let them serve matrices of thousands of rows. A kernel that went wrong only past row 37 would have passed the check: a test build with row 40 reading row 41 did. No released kernel is known to be wrong.
  - **What changes:**
    - After the weights are placed, each of these kernels is compared with its base kernel at every matrix shape the model has of that kernel's type. The comparison runs over every row of a real tensor of that shape, in every column slot of a full tile and in the next tile, with and without a bias. The base kernel's column walk, which is what serves on a refusal, is also checked against a one-column dispatch at that shape. Any differing bit refuses the kernel for that load. A tensor that is not on the device gives no verdict, and the next tensor of its shape is checked instead.
    - The synthetic check stays and now also covers fixed boundary blocks: lowest and highest codes, the zero block, and the largest and smallest fp16 scales.
    - A shape is checked once per process, so the slots of a multi-slot server do not repeat it.
    - A refusal prints one line on stderr naming the kernel, the base kernel and the shape. The base kernel then serves with the same bits, so outputs, route text and route hash do not change. A check that could not run says so in its own line, and also refuses the kernel. `tests/test_metal_twin_refuse.py` forces a refusal through the test seam `RUNNER_TEST_TWIN_REFUSE` and holds the logits bit for bit.
    - `test-mv-tol` fails when any of these kernels was refused at load, on the fixtures in `make test` and on the real file in the release device step.
  - **Cost:** the check reads each distinct shape's tensor a few times at load. Warm loads on an Apple M1 measured about 0.25 s more on SmolLM2-1.7B Q4_K_M and 0.8 s more on Qwen3-4B Q4_K_M, most of it the Q6_K output head.

- Inkling 2 Mini training reports its CPU reference route when asked for `--train-gpu`. The receipt records CPU placement and its reason, and CPU replay can verify the adapter.

- **Route telemetry's `metal_attn_coop` no longer counts the grouped-head kernel (R6.149).** On a model with
  grouped heads and a 16-bit KV cache, Metal decode attention takes `k_attn_chunk_gqa`, which was counted under
  both `metal_attn_gqa` and `metal_attn_coop`. It is now counted under `metal_attn_gqa` alone, so
  `metal_attn_coop` is the cooperative kernels' own count; a run record from before this change overstates it on
  such models. Nothing else in the record or in the output changes.
  - **The Metal tolerance gates** (`test-mv-tol`, `test-attn-tol`) now name the kernel each arm tests and assert
    that it ran, from a new per-kernel dispatch count, and they reach every fast Metal decode kernel, the
    grouped-head attention kernel and `k_mvg_q6_K` included. Beside the bound as a fraction of the logit range,
    each arm carries an absolute bound of 100 times its measured clean maximum (10 on one arm), each proven by
    scratch builds with a deliberate fault that the old bound let through on the committed fixtures.

- **Qwen4 text exports run on the CPU route as the publisher's code runs them (R22.11).** The sparse attention's selection, the tokenizer and the chat encoder follow the publisher's own code, and the CPU route is checked against its float32 reference.
  - **The checked geometry loads on the CPU route unasked.** A Qwen4 text export whose structure equals a checked model's (today Qwen4-35B-A3B; fine-tunes and quantized files of it share the geometry) runs on the CPU route (`--gpu off`, or a machine with no device this build can use) without `RUNNER_ALLOW_UNVERIFIED_QWEN4`. On code and chat texts up to 33,215 tokens, with the reference's routing replayed, its output distributions stay within a pooled top-256 KL divergence of 1.3e-7 at every position (a mean of 5.2e-11 on the code text and 6.6e-11 on the chat text), and its own free runs part from the reference only at near ties. Every other Qwen4 text export keeps the switch on every route, with a message saying its geometry is not a checked one; the device route stays refused for all until its own check, with a message that names `--gpu off`. `--info fit` reports the gate for either reason. `RUNNER_TEST_QWEN4_DEVICE_ROUTE=1` is a test seam that stands in for a device, and `RUNNER_TEST_QWEN4_CHECKED_TOY=1` one that counts the toy fixture's geometry as checked, so a suite reaches the checked route's load path.
  - **Qwen4's sparse attention runs on the CPU route.** A Qwen4 text export's indexer now selects, for every query past its budget, the top_k / 4 highest-scoring complete groups of 4 tokens plus the query's own incomplete group, as the publisher's model does. With `--gpu off` the context is admitted up to 33,215 tokens, the longest checked against the publisher's reference so far; where a GPU route is possible it stays at the indexer's top_k (2,048), since the device route has no indexer yet. Ties at a cut go to the lower group index, and the router's to the lower expert index on its float32 softmax probabilities. Session images and the prefix cache refuse such a model while its index lives beside the KV rows, and say why.
  - **Qwen4's tokenizer and chat template follow the publisher.** `tokenizer.ggml.pre = "qwen4"` is the publisher's tiktoken split (the qwen35 split with no NFC step, a vocabulary entry read whole); it was read as GPT-2's split before, with a warning. A control token's spelling in text stays text, in message content and in raw text (`--score`, raw prompts, raw completions, training text); control ids go in as ids. Chat requests render the publisher's own encoder (`encoding_qwen4.py`), segment by segment, with its reasoning effort turn, tight thought blocks, `preserve_thinking`, tool declarations, tool-call bodies and tool results ordered by `tool_call_id`; tool calls are parsed in its function-XML form. A message whose content is several text parts is tokenized part by part, as the encoder does.
  - **Scoring against a reference.** `--score-ids F` scores a JSON array of token ids in place of a text. `RUNNER_SCORE_ROWS=N` (with `RUNNER_SCORE_CHUNKED=1`, host route) scores N rows a forward without the per-row recurrent snapshots the 64-row route keeps, and `RUNNER_SCORE_SOLO_FROM=N` scores the positions from N one token a forward after a chunked prefill. A `--score-ref` manifest of format `topk` (a reference that kept each row's K most likely ids) reports the pooled top-K KL, a lower bound on the full KL.
  - **Replay and trace for the selection.** `RUNNER_QSA_TRACE=dir` and `RUNNER_QSA_REPLAY=dir` trace and pin Qwen4's group selection in the layout of the publisher-reference driver's traces; `RUNNER_REPLAY_DIFFS=path` writes every routing or selection a replay changed from the run's own choice, with the run's own values at the cut. The MoE replay's exit report adds per-layer counts of the routings it forced and the expert sets it changed.
  - **A limit, stated:** Runner gates Qwen4's DeltaNet output with sigmoid, as the Qwen4 config states; a GGUF carries no key naming the gate its checkpoint used.

- **`RUNNER_TIEDV` and the derived-K cache layout are removed (R25.5), with `RUNNER_TIEDV_CHECK`.**
  - **What the switch did:** on gemma-4 layers that ship no `attn_v.weight`, it stored no K rows and derived K from the stored V at read time. That gave CPU-only, f16-only memory savings that were not byte-identical.
  - **What a user loses:** that memory saving. On gemma-4-31B at `-c 32768` the K cache was measured at 14.76 GB without the switch and 13.42 GB with it (2026-11). Every gemma-4 file now stores its K rows, as it always did with the switch unset.
  - **What changes:**
    - Setting either variable changes nothing, and a run that sets one prints one notice on stderr saying so.
    - The refusals that existed only for the layout are gone: with `--lora`, with session images, with the shared prefix cache, and in training.
    - The session-image refusal now reads "this model's KV layout (inkling2_loop's own cache, or a ring with a gap below its span) cannot be resumed", naming the two cases left.
  - **What stays:** with the switch unset, which is every recorded measurement, outputs are unchanged.

- **A chunked score's rows no longer depend on the chunk width on the CPU (R4.51).** With
  `RUNNER_SCORE_CHUNKED=1`, a short last chunk took the decode route's kernels: the per-column dot
  under 8 rows, and the solo step for a single row (int8 activations on a quantized file). Its rows
  then differed in the last bits from the same rows computed inside a wider chunk, so `-b 8` and
  `-b 64` disagreed on a 159-position text, and so did `-b 2` on a quantized file. Each chunk is now
  a prefill pass, as a prompt's feed is on a CPU-only run, with every product on the batch route at
  every width. The rows are the same at every `-b` and `RUNNER_SPEC_BATCH`. A chunk under 8 rows therefore no longer gives the solo step's rows. It gives the wide route's, which on the test models differ from solo by at most 9.6e-7 with a float32 cache, 1.4e-6 with k8v4 or fp4, 1.1e-4 with f16 and 6.1e-4 with q8, the distances the wide route already had. Solo scores and generation are unchanged byte for byte. The prompt feed and the
  score route now take that rule from one place (`model_batch_is_prefill`). A device's batch kernels
  make no width claim and are unchanged.

- **`--info fit` has a documented JSON form (R10.32).** `--format json`, with `--info fit` or `--fit PATH`, writes
  the fit as one object on stdout, schema `xyntetik.runner.fit.v1`, so a client no longer parses the text report.
  `--format text` is the report as before, and the default.
  - **What it holds:** the file (architecture, layers, experts, NextN blocks, split parts), the context (asked,
    effective, trained, the file's cap), the planner's estimate in bytes (weights, hot set, row-gathered table,
    slots, each KV format's flat cache), this machine's available RAM and GPU, the verdict and the plan it belongs
    to, the host plan and the device plan as separate objects (the device plan with its placement per KV format),
    the refusal when there is no answer, the inference gates, and the notes that qualify the estimate (the KV ring,
    partial `--cpu-moe`, the row-gathered table). `inkling2_loop` files add their planner's breakdown and CUDA
    placement under `detail`.
  - **What stays the same:** the exit status, and the text report, which is computed from the same plan. A refusal
    is an object too: a missing split part names the part, a missing `-m` is `no_model`, and the diagnostics stay
    on stderr. Every key is present in every object, `null` when not known, and the code lists are closed and
    documented. `--json` keeps its generation meaning.
  - **Compatibility:** additive within v1, as `runner_telemetry` is ([docs/versioning.md](docs/versioning.md)).
    MANUAL, "Fit check as JSON", lists every field.

- One-shot CLI runs with `--json` or `--json-schema` use plain decoding by
  default. Select `--draft mtp` to use a NextN head. Server requests with
  `draft_hints` default to lookup on full CUDA offload.

- **A CPU float32 reference driver for Qwen4-35B-A3B** (`scripts/qwen4-reference.py`): it runs the publisher's own Transformers 5.27.0 model classes, unmodified, and swaps each module's weights in from the BF16 checkpoint only for that module's forward, so the 113 GB checkpoint gives float32 reference rows on a machine with far less memory. It writes the rows (the top 256 with the tail mass, or full rows), the routed experts and the selected sparse-attention groups per position, the router and group cut-off gaps, and a sidecar naming the checkpoint, the library pins, the dispatch and the environment. `--self-test` checks the driver against the publisher's stock forward on a tiny model, bit for bit. It is a developer instrument for the model's admission and changes nothing in Runner itself.

- `runner --info fit` reads Qwen4-35B-A3B GGUF sets with fused projections
  and a split Engram table. Inference is gated pending comparison with the
  publisher's reference.

- **The 4-part Qwen3.8-Flash-Next trunk-with-head set loads again** (`qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head`): releases 1.22.0 to 1.24.0 refused the set as first published, because its part 2 carried the trunk-only set's `general.name` and block count, and the split-set check added in 1.22.0 reads that as a part from another set. Part 2 is republished with metadata that agrees with part 1 and its tensor bytes unchanged. On Runner 1.24.0 the published set loads and gives the row's pinned output, with and without `--mtp`, byte-identical to the 2-part IQ3_S trunk with the standalone MTP head (`--mtp-file`). The roster row takes the new revision and part 2's new sha256 and is Tier 1; it was Tier 2 while the set was refused.

- **Inkling 2 Mini selective Q6_K / IQ3_XXS mix admitted at Tier 2** (`inkling-2-mini-selective-q6_k-expiq3_xxs-mix`): adds the 12.22 GB selective-precision GGUF (`Joakimpalm-Zen/Inkling-2-Mini-selective-Q6_K-expIQ3_XXS-mix-GGUF`) made to run whole on a 16 GB Linux CUDA card at a 102,400-token context with `--kv q8 --kv-ring on`, with the float32 publisher anchor on the CPU route (float32 K/V) and the opt-in CUDA route (q8 ring), the tokenizer, vocabulary, template and tool-protocol gates, the admission record (`docs/compat-reports/inkling2-mini-selective-q6_k-expiq3_xxs-mix-2026-12-08/README.md`), and `linux-x86_64-cuda` CPU and CUDA tier-smoke cells recorded on the released 1.24.0 Linux binary.

- **Training records name the C library, and replay says when it differs (R6.137).**
  - **What the record gains:** a build field `math` beside `build.flavor` (the value `--caps`
    reports, `libc` or `portable`), and a top-level `platform` object beside build identity:
    `{"libc":"glibc","libc_version":"<gnu_get_libc_version()>"}` on glibc,
    `{"libc":"unknown"}` elsewhere. No guessed version, and the JSON is always well formed.
    The schema stays `xyntetik.runner.train.v1`.
  - **What replay does with it:** nothing that refuses. Exit codes are unchanged; the C
    library facts are only named beside the `MISMATCH` line as
    `POSSIBLE CAUSE platform.libc: recorded <libc> <version>, this host <libc> <version>;
    this build's math ...`, and as one stderr note on `VERIFIED` when the platforms differ.
    The line's wording is read off the record's `build.math` (the binary's own build math
    only for a record written before the field existed): the C library's build says
    `this build's math is the C library's, so a same-binary replay need not be byte-exact
    across C libraries`; a portable build says `this build's math is portable and the
    record names no C-library call, so it is not expected to matter`, or, when the record's
    determinism reasons name a C-library call, `this build's math is portable, but this
    record's determinism reasons name C-library calls (<the reasons quoted>), so it can
    still matter`. The line follows the `adapter.sha256` and `variant.sha256` verdicts.
    `unknown` means not recorded, and a difference is inferred only when both identities
    (and, for the version, both versions) are known: a record without `platform` (written by
    1.24.0 or older) or with an `unknown` C library says `not recorded`, a host whose C
    library is unknown says `this host not recorded`, and a version missing on one side is
    not compared; these are said only on a mismatch. Text from the record is escaped in the
    line, with the shared escaping of record text (a control or line-break byte prints as
    `\xHH`).
  - **Where:** the record writer (`src/main.c`), the platform probe, the platform JSON
    helper and the cause line (`src/train_record.c`: one table of the reasons that name a
    C-library call, keyed by an enum and used by train_determinism and the replay alike),
    and the replay verdict path in `src/main.c`. Tests in `tests/test_train_replay.py` (the
    glibc-version cases run on glibc hosts) and `tests/test_train_record.c` (every known and
    unknown combination, with the host's facts injected, on any host).

- **The Inkling 2 CUDA route says it ignores `--cpu-moe N` and `--cpu-moe auto`** (R4.48.67).
  - On the Inkling 2 CUDA route, `--cpu-moe N` and `--cpu-moe auto` keep all expert stacks on the host, as with bare `--cpu-moe`. The load now reports that the count or auto modifier is ignored.
  - Bare and CPU-only loads get no new line.

- **Inkling 2 Mini on CUDA: the prompt's attention tiles store every logit as one fused multiply-add, the same bits** (R4.48.64.36).
  - **What the fourth store was:** `k_ink2_attn_logits_t` and `k_ink2_attn_logits_q8_t` compute four logits a thread. The compiler fused the first three logits' scale and bias into one `fma.rn.f32`, the reference kernel's value. The fourth was a multiply then an add, so its bits rested on the driver fusing the pair.
  - **What it is now:** the store is written as one `fmaf`, as R4.48.64.24 made the decode logits' epilogue. Every logit store of both kernels is one `fma.rn.f32`, and no other kernel's PTX changes.
  - **The bytes:** the same before and after, on the two drivers we ran, Linux and Windows: the Inkling CUDA suite, the suite's fixtures' rows, and two real files forced onto the tiles.
  - **Where the tiles run:** in a prompt's attention when the two-pass prompt core is not taken: the suite's small test files, the test switch `RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE=1`, and a card that refuses the core's shared memory. Real Inkling 2 Mini files on current cards take the two-pass core, not this path.

### Known limits

- Qwen4 paged sparse attention and multi-token prediction require compatible quantized layouts and sufficient device memory headroom; files with pruned experts are refused unless `RUNNER_ALLOW_UNVERIFIED_QWEN4=1` is set.
- CUDA and CPU logits are compared within tolerance rather than bit for bit across different hardware backends.
- Full-offload multi-slot placements may drop by one layer on tight VRAM budgets compared to earlier builds because per-slot CUDA buffers are now charged from the loader's buffer table.

## v1.24.0 - 2026-12-04

Runner 1.24.0 speeds up long-context prompt processing and decode on the Inkling 2 Mini CUDA route.

On the released Inkling 2 Mini selective mix, measured on a 16 GB CUDA card with driver 595.112.07, a 65,536-token context, a q8 K/V ring and the resident prompt program, 256 positions a call, in both builds. Rates are tokens per second. The comparison uses the release-recipe pin build and the shipped v1.23.0 Linux binary. Each compared cell has a discarded warm-up and two measured runs. The 65,472-token fill has two measured runs on the pin.

| Prompt fill (tokens) | 1.23.0 prompt | 1.24.0 prompt | 1.23.0 decode | 1.24.0 decode |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 253.0 | 291.5 | 34.6 | 44.5 |
| 32,768 | 108.3 | 260.3 | 13.4 | 39.6 |
| 65,472 | Unmeasured | 238.7 | Unmeasured | 35.9 |

The per-change selective mix figures below were measured as the changes merged, under driver 595.99.02. The table uses the release build under 595.112.07.

### What changed

- **Inkling 2 Mini on CUDA: four kernels on by default, bytes unchanged** (R4.48.64.22.6).
  - On by default now:
    - the prompt's dense Q6_K products in one row-blocked launch (`RUNNER_INKLING2_CUDA_DENSE_RB`, R4.48.64.22.5);
    - the wide decode attention core over a q8 ring (`RUNNER_INKLING2_CUDA_DECODE_WIDE`, R4.48.64.22.7);
    - the five independent decode projections grouped in one launch (`RUNNER_INKLING2_CUDA_DENSE_GROUP`, R4.48.64.22.3);
    - a decode step's uploads merged where they share a buffer (`RUNNER_INKLING2_CUDA_UPLOAD_MERGE`, R4.48.64.22.10.1).
  - **What changes:** speed on the CUDA route. Each change's own entry gives its figures on the released Inkling 2 Mini selective mix. Every output is unchanged bit for bit.
  - **Turning one off:** set its variable to `0`. One line at load says which is off; before, the line named a switch turned on. Unset, empty or `1` leaves it on.
  - **Why now:** each shipped off until the Inkling CUDA suite had run on Windows. It has: STRICT and release-recipe builds, every case passing with the four on and with them off. The model's rows were also equal with the four on and off, on both K/V rings:
    - on the suite's fixtures on Linux and on Windows;
    - on the three admitted Inkling 2 Mini files and two further test files on Linux;
    - after long fills on Linux.
  - **Tests:** `tests/test_inkling2_cuda.c`:
    - (wq) counts each switch where it acts, more than zero with the four on and zero with them off;
    - (swd), new, holds each switch's `0`, empty and `1`, with the rows unchanged.

- **Inkling 2 Mini on CUDA: a decode step's uploads merged, bytes unchanged** (R4.48.64.22.10.1).
  - With `RUNNER_INKLING2_CUDA_UPLOAD_MERGE` on, the per-op decode route sends one copy where it sent two or three into one reserved buffer:
    - an attention block's three input rows;
    - a message step's input rows with its message rows;
    - the expert body's tables and weights with its input row.
  - **What changes:** the number of host-to-device copies a decode token. Each copy's fixed cost, not its bytes, held the card idle between the host's work and the next kernel.
  - **What does not:** the same bytes reach the same kernels, which only read them, so every output is unchanged bit for bit. No buffer grows for it, so the fit is unchanged. With the switch off, at more than one position, or where a buffer is short, the copies are separate.
  - **Measured** in place, switch on against off, on the admitted Inkling 2 Mini selective mix with a q8 ring at context 80,896: decode takes 33.49 against 34.08 ms a token at an 80,640-token fill (29.35 to 29.86 tokens a second) and 23.38 against 23.69 at a 512-token fill. The prompt moves by under 1% at both lengths. The prompt figures were measured on the non-resident route. The resident prompt program did not fit beside the weights at this context that day. With every weight on the device a decode token makes 146 host-to-device copies against 298 (counted in a profiled run at context 73,216: at 80,896 the profiler's own memory moves one expert stack to the host).
  - **Default on** in this release (R4.48.64.22.6). Set the switch to `0` to turn it off.
  - **Tests:** `tests/test_inkling2_cuda.c` (um) holds the model's rows with the merged uploads to the separate copies, byte for byte, on both dense test files with float32 and q8 rings, the prompt one position a call at a chunk of 64 (the sliding rings wrap; the loop's later passes carry messages). It counts each of the three merges with the switch on and none with it off, and checks the fit's buffers and the handle's are the same on and off.

- `RUNNER_INKLING2_CUDA_DENSE_GROUP` groups five independent Inkling 2 CUDA attention projections in one launch during per-op decode. Each product keeps its existing row arithmetic. The output projection still runs after gated attention. The switch is on by default in this release (R4.48.64.22.6). Set it to `0` to turn it off.

- **Inkling 2 Mini on CUDA: a wider decode attention core, bytes unchanged** (R4.48.64.22.7).
  - With `RUNNER_INKLING2_CUDA_DECODE_WIDE` on, decode's attention core runs as a new kernel, `k_ink2_attn_dcore_w_q8`. It applies on a q8 K/V ring whose rows are a multiple of 4 bytes, which is Inkling 2 Mini's shape.
  - **What changes:** the values are read as 4-byte words instead of halfwords, with twice the warps loading and decoding them and four tiles of reads in flight. The maximum over a K/V head's query heads is taken in one pass.
  - **What does not:** every value, sum and order is the previous kernel's, so every output is unchanged bit for bit. With the switch off, on float32 rings and at other row widths, the previous kernel runs.
  - **Measured** in place, switch on against off, on the admitted Inkling 2 Mini selective mix with a q8 ring at context 80,896: at an 80,640-token fill the core takes 4.94 against 8.76 ms a token and decode 30.3 against 34.1 ms a token (29.4 to 33.0 tokens a second). At a 512-token fill decode takes 23.54 against 23.60 ms a token. The prompt moves by under 1% at both lengths. The prompt figures were measured on the non-resident route. The resident prompt program did not fit beside the weights at this context that day.
  - **Default on** in this release (R4.48.64.22.6). Set the switch to `0` to turn it off.
  - **Tests:** `tests/test_inkling2_cuda.c` (dc8) holds the new kernel to the previous one and to the reference kernel, bit for bit, on boundary V rows: the zero, largest, smallest subnormal and smallest normal scales, and the extreme codes. It covers full layers at 37, 1,003 and 98,304 keys and a sliding layer across its ring's wrap. (n8) runs its q8 cases with the switch off and on against the reference kernel.

- **Inkling 2 Mini on CUDA: the prompt's dense Q6_K products in one launch, bytes unchanged** (R4.48.64.22.5).
  - With `RUNNER_INKLING2_CUDA_DENSE_RB` on the prompt's dense Q6_K products (the attention's q, k, v, gate, rel and output) run as one launch of a new kernel, `k_gemvb_q6_K_rb4`, over every column of the chunk, with 4 rows a warp instead of 2. Every value is the per-column GEMV's, as before; decode keeps its kernels.
  - **Default on** in this release (R4.48.64.22.6). Set the switch to `0` to turn it off.
  - **Measured** on a 16 GB card with the admitted selective-q6_k-expnvfp4-mix file at context 80,896 (the largest it holds whole there: at 81,152 one expert stack goes to the host): the prompt reads 175.1 against 165.0 tokens a second at a 512 fill (+6.1%) and 162.1 against 157.2 at a 32K fill (+3.2%); decode is unchanged. The prompt figures were measured on the non-resident route. The resident prompt program did not fit beside the weights at this context that day. At the 32K fill the dense Q6_K products take 184 against 272 ms a chunk, measured with a profiler at context 73,216, where every weight stays on the device and the prompt takes the same route as at 80,896; at 80,896 the profiler's own memory moves one expert stack to the host.
  - **Which files:** of the admitted Inkling 2 Mini rows (three: UD-Q8_K_XL, UD-Q4_K_XL and the selective-q6_k-expnvfp4-mix file), only the selective mix has Q6_K attention and takes it with the switch on; UD-Q8_K_XL's attention is BF16 and UD-Q4_K_XL's is Q8_0, so their products do not change.
  - **Tests:** `tests/test_inkling2_cuda.c` (drb) holds every value of the new kernel and of the kept twin to the per-column launches, at 1 to 257 columns, at the attention's shapes and a row tail.

- **Inkling 2 Mini on CUDA: the stored-logits rung is retired** (R4.48.64.46, after R4.48.64.21).
  - R4.48.64.19 grew the attention's stored-logits buffer to a rung of up to 64 queries out of the spare left after the weights and the resident prompt program. With the two-pass prompt core (R4.48.64.21) the prompt's attention stores no logits at two or more queries, so the rung only took memory.
  - **The fit returns its bytes.** The buffer is again the floor, one query's row up to 16 MiB, which decode's one-query kernels use. `--info fit` has no `dev logits` line.
  - **The fallback is not silent.** Where the two-pass core does not run (another attention shape, a card that cannot give a block its shared memory, or TEST-ONLY `RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE=1`), the load says why in one line, and the pair works over the floor: at a deep fill that is one query a group.
  - **Tests.**
    - `tests/test_inkling2_cuda.c` (pc11) holds the pair over the floor at 98,304 keys, in groups, to the reference kernel, byte for byte.
    - (pc10) now also runs at 196,608 keys: chunks of 256 and 129 at the end of the layer, float32 and q8 rings, against the reference kernel. The kernels were tested to 98,304 keys before.
    - The `ink2-prompt-core` gate step checks the fallback's line.
    - `tests/test_inkling2_prompt_dev.py` checks that the fit has no logits term and that the retired switch moves none.
  - **Retired:**
    - `RUNNER_INKLING2_CUDA_TEST_LOGITS_G` prints a note once when set and changes nothing;
    - `tests/test_inkling2_logits_rung.py` and the CUDA gate's `ink2-logits-rung` step are removed.

- **Inkling 2 Mini on CUDA: the prompt's attention in two passes, no stored logits, the same bits** (R4.48.64.21).
  - **Where the time went** (an ablation of the shipped pair at 32K and 98K keys, chunks of 256, groups of 64):
    - the core spent 80% of its time on its value path: each of the chunk's (query, head) blocks read its K/V head's value bytes for every key;
    - the logits tile spent two thirds of its time staging key rows, once for each of the 3 heads that read them;
    - the stored logits' own passes (max, exp, sum) were under a tenth of the time.
  - **Pass 1** (`k_ink2_attn_pmax[_q8]`) computes every logit and keeps each row's maximum over splits of 2,048 keys. The maximum is exact in any order (fmaxf returns one of its operands; the sign of a zero maximum moves no value), so the splits change no bit.
  - **Pass 2** (`k_ink2_attn_pcore[_q8]`) computes the logits again, takes each probability against the row's maximum, sums each row's 32-key chunks in the pair's shuffle tree from that row's own first key, and runs each value chain over the keys ascending, skipping keys outside the row's range. A block holds 16 queries of one K/V head (48 rows); each key and value tile is staged once for all of them.
  - **No stored logits at two or more queries**, so no grouping: the whole chunk is one launch per pass. The fitted logits rung stays reserved at this point (retired in this release, R4.48.64.46); a decode step still uses the one-query buffer.
  - **The bits:** every logit (its multiply-add written as one fmaf), probability, chunk sum, value chain and division is the pair's own expression in the pair's order. `tests/test_inkling2_cuda.c` (pc) and (pc10), with (n) and (n8), and the CUDA gate's `ink2-prompt-core` step hold them to the reference kernel and to the pair, byte for byte. TEST-ONLY `RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE=1` keeps the pair, and so does a card that cannot give a block 87 KB of shared memory.
  - **Only at Inkling 2 Mini's attention shape** (head_dim 128, 3 heads a K/V head); any other shape keeps the pair.
  - **Speed.** With the released Inkling 2 Mini selective mix on a 16 GB CUDA card, at a 65,536-token context with a q8 ring and the resident prompt program (256 positions a call) in both builds, the 1.24.0 release-recipe pin processed prompts at 291.5 tok/s at a 512-token fill, 260.3 at 32,768 and 238.7 at 65,472. The shipped 1.23.0 binary read 253.0 and 108.3 tok/s at the first two fills.

- **Inkling 2 Mini on CUDA: the decode's attention kernels, a second round, the same bits** (R4.48.64.24).
  - **Where the time went** (an ablation of the shipped kernels at 32K keys):
    - the logits kernel spent 97% of its time staging the key rows;
    - the core spent its time on the value path (16-bit tile loads, a raw store, a dequant loop), not on its value chains.
  - **The logits** on a q8 ring load the keys' head slices coalesced into shared memory; each thread takes one key for two heads and decodes every value once, in registers.
  - **The core** runs 256 threads a block. Four staging warps load tile t + 2 and write tile t + 1 (each value decoded once and stored dimension-major, e for every head) while the chain warps run tile t. Each chain warp forms its chunks' sums in the pair's own tree from the e values it holds, with no shuffles.
  - **The bits:** every logit, probability, chunk sum (still the pair's tree, chunks ascending), value chain and division is the former kernels' own expression in their order. `tests/test_inkling2_cuda.c` (n), (n8), (n10) and (dc) and the CUDA gate's `ink2-decode-core` step hold them to the reference and to the pair, byte for byte.
  - **Speed:** at 32K keys a global call's logits and core take about 380 us together on a q8 ring, against 1,280 before, on a 16 GB card.

- Inkling 2 Mini's CUDA fit uses spare VRAM for stored attention logits after placing the weights and resident prompt program. The optional reservation grows to a ceiling of 64 queries at the configured context length and falls back to smaller rungs as memory requires. Split placement keeps the legacy floor. The fit and load report the chosen query count and bytes. Inkling-2-Mini-selective-q6_k-expnvfp4-mix.gguf at a 64K context takes a 32-query buffer and keeps about 55 MiB beside the kept reserve. R4.48.64.46 retires the rung in this release.

- Inkling 2 Mini uses per-op CUDA decode by default. The fit omits resident decode buffers unless a test requests the step and the file can run it. Among the validated files, the route changes for UD-Q8_K_XL when placed whole on a 24 GB or larger card. On a 24 GB slice with the 1.23.0 release pin `53d050a5` (binary sha256 `a8434611...`, the build named in the 1.23.0 release notes), per-op decode took 38.247 and 39.522 ms/token at 4K and 64K, down from 43.716 and 44.812 with the step. Per-op won all ten pairs across the two reads.

- **Inkling 2 Mini on CUDA (`RUNNER_INKLING2_CUDA=1`): the decode's attention by K/V head, the same bits** (R4.48.64.20).
  - **The cost it removes:** at one query (each decode step, and its sliding calls), the attention ran one block per (query, head) whose threads waited a memory latency at every key: about 165 ns a key.
  - **The change:**
    - the logits (`k_ink2_attn_dlg[_q8]`) run one block per K/V head and 32 keys, the keys' rows staged once for the heads that read them;
    - the core (`k_ink2_attn_dcore[_q8]`) runs one block per K/V head and 32 dimensions, a warp a head, the keys by tiles with the next tile's values loaded while the current one runs.
  - **The bits:** every logit, probability, chunk sum, value chain and division is the former pair's own expression in its order, so every row is unchanged.
    - `tests/test_inkling2_cuda.c` (n) and (n8) hold the new kernels to the reference kernel byte for byte, at Inkling's 3 heads a K/V head too, past the tiles' boundaries and across the rings' wraps.
    - (n10) holds one query over 32,768 and 98,304 keys at Inkling's shape (24 heads on 8 K/V heads), float32 and q8 rings, to the reference kernel byte for byte.
    - (dc) holds the model's rows with and without the change.
  - TEST-ONLY `RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE=1` keeps the former pair. `scripts/cuda-gate.sh`'s new `ink2-decode-core` step (`make test-cuda-ink2-decode-core`, `tests/test_inkling2_decode_core.py`) compares the CLI's rows with and without it, byte for byte, in every CUDA gate.
  - A head size that is not a multiple of 32 or is over 128, or more than 4 heads a K/V head, keeps the pair.
  - The fit, the buffers and every other path are unchanged. The stored-logits scratch keeps the logits after the new core (the pair left `expf(logit - max)` in it); nothing reads it after the core.

- **Inkling 2 Mini CUDA `k_ink2_scaled_clip` warp-per-head kernel (R4.48.64.14):** launches one 32-lane warp per `(head, position)` with coalesced loads/stores and register-resident `d=128`/`d=16` fast paths while preserving the exact ascending serial `__fadd_rn` reduction order (byte-identical on fixtures and real files).

- Defer CUDA prefill host KV copy-back on fully device-resident dense f32/f16 KV caches until a host consumer needs the rows (prefix publish/pin/export, session save, or runtime CPU fallback), failing the forward cleanly if an on-demand sync fails; quantized, split, ring, tied-V, recurrent, MoE, training, partial-split, speculative, hidden-state, snapshot, and Inkling 2 Mini paths keep eager copy-back.

- Inkling 2 Mini on CUDA (`RUNNER_INKLING2_CUDA=1`) honours `--reserve vram=P`.
  - **The bug:** the route places its weights by its own fit, which read the driver's free memory and its own kept figure, so the flag was accepted and silently ignored. The generic CUDA route has always capped its budget with it.
  - **The fix:** everything the route's fit counts (the weights, small tensors, every slot's K/V, its buffers and the memory it keeps free) now stays within `P` percent of the device's total. `--info fit` prints a `dev reserve` line, and the load line and the do-not-fit sentences name the reservation.
  - `--reserve ram=P` and the context auto-fit still do not apply to `inkling2_loop`. The load now says so instead of ignoring them.
  - The test (tests/test_inkling2_kept.py) anchors on the device's total as the driver reports it, `P` percent of it by the flag's definition. The whole placement fits at the smallest `P` whose share holds every counted term, and not at `P - 1`. The three new tests fail on the code before the fix.

- **Inkling 2 Mini selective Q6_K / NVFP4 mix admitted at Tier 2** (`inkling-2-mini-selective-q6_k-expnvfp4-mix`): adds the 14.30 GB selective-precision GGUF (`Joakimpalm-Zen/Inkling-2-Mini-selective-Q6_K-expNVFP4-mix-GGUF`) sized to fit a 16 GB Linux CUDA card whole at 64K context with `--kv q8 --kv-ring on`, with float32 publisher anchor on both CPU default (12 threads) and opt-in CUDA (whole) routes, tokenizer/vocab/template/tool-protocol gates, admission record (`docs/compat-reports/inkling2-mini-selective-q6_k-expnvfp4-mix-2026-12-01/README.md`), and `linux-x86_64-cuda` CPU and CUDA tier-smoke cells recorded on the shipped 1.23.0 Linux binary (`runner-linux-x86_64`, sha256 `6c6c090b...`).

### Behaviour changes

- Inkling 2 Mini still defaults to the CPU backend. Enable CUDA with `RUNNER_INKLING2_CUDA=1`. On that route, row-blocked dense prompt projections, wider q8 decode attention, grouped dense decode projections and merged decode uploads are enabled by default where supported.
- CUDA single-token decode uses the per-op route by default. The fit no longer reserves resident decode-step buffers unless that test route is requested.

### Gates

- The Linux CUDA gate passed all 36 steps on the release-recipe pin. The Linux probe, release smoke and macOS compatibility gates passed.
- The Windows release-recipe build of the pin ran the 47 roster cells and the Inkling CUDA suite on the test machine. The tagged Windows asset's hash and workflow smoke are checked at tag time.
- Pin defaults and all four switches off produced the same rows on five files and two long fills. The three Inkling anchors matched their records, and both memory squeezes passed.
- The shipped v1.23.0 binary and the pin produced identical rows and text in all six matched-placement comparisons on the three admitted Inkling files with q8 and f32 K/V.

### Known limits

- The CUDA route needs sufficient device memory for whole placement. If the fit spills expert stacks to the host, placement depends on available device memory, and outputs across different placements can differ.
- The two-pass prompt core requires the supported Inkling attention shape and enough shared memory. Other cases use the fallback. CPU and CUDA logits are compared within a tolerance.
- On Windows, the Inkling CUDA route was checked on generated fixtures. The admitted Inkling files ran on Linux.

## v1.23.0 - 2026-12-01

- Fix an exit-time leak on the refusal of `--session-out` (and `--suspend-after`) for a model whose session image `--resume` would refuse: the refusal now releases the loaded model and tokenizer before it exits, as every other exit after the load does. Found by the sanitized suite; the message and the exit code are unchanged, and there is no other behaviour change.
- **Determinism scope for Linux same-binary replay** (#1096, #1097, #1098).
  - On Linux the vector math routines (`expf`, `tanhf` and others) come from the system's C library, so the same executable can compute different floating-point values under a different glibc version. Measured in December 2026: one binary gave different logit bytes on glibc 2.39 and 2.43 for one of two models, with the same tokens on both. Byte-identical replay is therefore claimed for the same executable on the same system libraries; anything else is the token tier. On Linux, same-binary replay also requires the same C library version as the recording run.

- **Inkling 2 Mini admission record addendum** (#1085).
  - The Inkling 2 Mini admission record carries a dated addendum. Its published fidelity figures were measured on the serial float32 engine (`RUNNER_INKLING2_ROUTE=reference`). The default CPU route since 1.22.0 is the vectorized one; the addendum lists its figures on the released 1.22.1 binary beside the published ones, and on UD-Q8_K_XL they depend on the build. The published figures are unchanged.

- Run the Gemma 4 and Muse Glimmer output softcap and the Muse Glimmer and Granite logit scales on the existing CPU thread pool on GCC builds (the Linux and Windows releases), keeping the per-logit operation order for both CPU and device forwards; macOS builds and any clang build keep the serial path and its existing bits.

- **A session image Inkling 2 Mini can't resume is no longer written** (R4.48.57).
  - 1.22.0 and 1.22.1 wrote a session image for such a model (`--session-out`, exit 0) that `--resume` then refused
    ("this model's KV layout ... cannot be resumed"). The manual already said such a model cannot be imaged.
  - Now `--session-out` and `--suspend-after` refuse at the start, with the sentence `--resume` prints. The server's
    `POST /v1/runner/sessions` refuses with 409 (`session_unsupported`), where it handed out an image its own resume
    then refused. One check decides it for the save, the resume and the server.
  - No model's output changes: where an image is written today, it still is.

- **Inkling 2's opt-in CUDA route keeps 256 MiB of the card free on Linux, down from 512 MiB** (R4.48.53.1). Windows keeps 512 MiB.
  - On a card where the file doesn't fit whole, more of it now stays on the device: one expert stack or more in most settings, and some settings now fit whole.
  - On Linux, once a file is loaded the route asks for no more device memory; a program that fills the card afterwards is the one the driver refuses.
  - The load line says how much it kept, and the sentence when nothing fits reads the figure.

- **Inkling 2's opt-in CUDA route runs IQ4_NL expert stacks' prompt columns in tiles, with the same results** (R4.48.47.4).
  - The expert body used to run each prompt column of an IQ4_NL stack on its own. It now runs up to 16 columns at a time, and each column's sum is the decode body's, bit for bit.
  - On a 16 GB card a 96K community file's prompt runs 1.05x faster; decode is unchanged.

- **The same results, about 4-5% faster decode on files with NVFP4 expert stacks on the CUDA route** (R4.48.33).

- **Inkling 2's opt-in CUDA route decodes faster where the resident decode step doesn't run, with the same results** (R4.48.47.3).
  - On a 16 GB card, a 96K community file decodes at 31.9 tokens a second instead of 29.8 (1.07x). The head's softcap runs on the thread pool, and constant data is no longer uploaded again at every layer.
  - Every logit row is unchanged, byte for byte, on the CUDA route and on the CPU route.

- **CUDA full-width QK-norm (`k_qknorm_full`) speeds up OLMo 2/3 decode with bit-identical output** (R18.12.8).
  - Adds a shared-memory staged kernel (`k_qknorm_full`) for full-width QK norms (`qk_norm_full`), keeping `k_qknorm` and all per-head QK-norm families untouched.
  - All threads in a 512-thread block stage `x` into shared memory, the same 64 chains accumulate in the same FMA order with the same 64-way tree reduction and `rsqrtf`, and write-back is spread across all threads; falls back to `k_qknorm` if shared memory exceeds 48 KB.
  - Covers decode, prompt prefill, and batched decode through `enc_qk_norm`.
  - Verified bit-identical to `k_qknorm` across 8 widths/shapes x 5 block sizes (`test-cuda-qknorm-full`), `test-cuda-olmo2`, and unchanged CUDA `tier-smoke` pins for OLMo 2 1B F16 and OLMo 3 7B Think Q8_0.

- **Inkling 2 Mini's Q4_K and Q5_0 expert stacks run on CUDA** (R4.48.39 stage 2).
  - On the opt-in CUDA route, a community file whose gate_up stacks are Q4_K and whose down stacks are partly Q5_0
    kept those stacks on the host. They now run on the device through `k_mvseg_q4_K` and `k_mvseg_q5_0`, the
    segmented twins of the house's `k_gemv_q4_K` and `k_mv_q5_0`.
  - Unscaled stacks only: a stack of either type with per-expert factors stays on the host.
  - A dense Q5_0 product runs on the device too.
  - Files without these types keep their kernels and bits.
  - On a 16 GB card, an IQ3_M community file with every weight on the device at a 48K context decodes 1.54x what it
    did (34.25 against 22.26 tok/s), and its prompt runs 2.1x.

- **The desktop tray on Linux** (R18.15). `runner --tray`, and a `--serve` or `-i` run at a terminal in a desktop
  session, put Runner's icon and menu in the desktop's tray: the instances live on the machine, stop, start the
  managed model, pick a model, launch at login and quit, as on macOS and Windows.
  - It is a StatusNotifierItem with a `com.canonical.dbusmenu` menu on the session bus. It was run live on Ubuntu's
    GNOME desktop with its AppIndicator extension. KDE Plasma, and XFCE or Cinnamon with their tray plugins, host the
    same protocol and were not run live.
  - libdbus-1 is loaded with `dlopen` when a tray starts, through Runner's own declarations, so the build needs no
    `-dev` package and the binary names no new library.
    - Without the library, a session bus, a display or a tray host, `--tray` ends with one line saying which is
      missing, and exit code 1. Every other command is unchanged.
    - A serve or chat run raises a tray only when a session bus, a display and a tray host are all there.
  - Launch at login writes `~/.config/autostart/xyntetik-runner-tray.desktop` (or under `$XDG_CONFIG_HOME`), with
    the binary's absolute path quoted. Turning it off removes the file.
  - Pick model uses the desktop's file chooser portal, then zenity or kdialog run without a shell. With none of the
    three, the row is disabled.
  - When the session bus goes away (a logout), the tray ends the way Quit ends it, stopping its managed server.
  - When the tray host goes away and stays gone for 30 s, the tray ends the same way, saying so on stderr. A shell
    restart inside the window only re-registers the item. Quit stops the server the tray started and only that one,
    so a `--serve` someone else started keeps running.
  - Menu ids are the rows' own and never reused, so a late click acts on the row it meant or on nothing.
  - `tests/test_tray_linux.c` runs the tray on a private session bus against a fake tray host. It checks:
    - registration;
    - the icon's ARGB32 bytes at five sizes;
    - the menu tree against the core's items;
    - a live click on the autostart row;
    - Quit;
    - no host and no bus;
    - the bus killed under a tray with a managed server.
  - The same test static-asserts Runner's libdbus declarations against the real `<dbus/dbus.h>`. CI checks that
    `runner` has no `DT_NEEDED` entry for libdbus, and runs the non-tray commands and `--tray` in a container
    without libdbus.
  - Known limit: the icon is drawn light for GNOME's dark top bar; it cannot follow the theme.

- **Inkling 2 Mini on CUDA gives up the least when a file doesn't fit whole** (R4.48.59).
  - Before, a file whose every weight didn't fit the card fell straight to every expert stack on the host (as
    `--cpu-moe`), about 1 GB of weights on the device. Since the IQ3/IQ4 stacks run on the device (R4.48.39), that hit
    community files at their named contexts on a 16 GB card: a 96K file at 96K, a 64K file at 64K.
  - Now the expert stacks go to the host one at a time, the ones outside the loop first and the larger first, until
    the rest fits. Every stack on the host comes only when every one would have to go.
  - **Output changes with the CUDA route on** (`RUNNER_INKLING2_CUDA=1`). A file that doesn't fit whole now keeps most
    of its expert stacks on the device. Its logits differ in the last bits from an all-host placement, as CUDA and CPU
    products always have. On a 16 GB card this includes the released UD-Q8_K_XL and UD-Q4_K_XL files at every context.
    The default route (the CPU) is unchanged.
  - `--info fit` and the load line say how many stacks went to the host, how many bytes short every weight on the
    device was, and that a smaller `-c` or `-b` freeing as much puts every weight on the device.
  - A placement with a stack on the host runs no resident decode step or prompt, and its fit no longer counts their
    bytes.
  - `-b`'s documented default now says what an `inkling2_loop` file gets: the CPU route's cap of `256` on every
    route (R4.48.20). `runner --help` and the manual's batch table said `512`.

- **Inkling 2 Mini's attention logits in a prompt run by query tiles on CUDA, with the same bits** (R4.48.47).
  - A block takes 16 queries and 64 keys of one head and reads each key row once for all 16. Each logit is the
    per-key kernel's own expression in the same order, so every row is unchanged bit for bit. A decode step keeps the
    per-key kernel.
  - On the 16 GB file on a 16 GB sm_120 GPU, a 512-token prompt reads 217 tokens a second against 201 (4.61 against
    4.97 ms a prompt token). The attention kernels take 0.288 ms a prompt token against 0.649; at a 4,141-token
    prompt, 0.989 against 2.615, and the prompt's GPU time 5.33 against 6.94 ms a prompt token.
  - It does not reach its own gate, 0.15 ms a prompt token for the attention kernels: the output kernel and the
    relative bank are unchanged. Nor does the prompt reach the line this work aims at, 2.5 times the speed before it
    (4.48 ms a prompt token on that file): it takes 4.61, 2.41 times.

- **Inkling 2 Mini files whose loop-control matrices are F32 read prompts faster on CUDA, with the same bits**
  (R4.48.39.1).
  - On the CUDA route those products ran a launch a column, 288 launches a prompt token. They now run as batched
    tiles of 16 columns, each column's bits the per-column product's.
  - A 96K community file reads a 512-token prompt at 193 tokens a second against 172 on a 16 GB sm_120 GPU. Decode is
    unchanged.
  - Every row is today's byte for byte, the released UD-Q4_K_XL's included. Files that store those matrices in BF16
    (the released UD-Q8_K_XL) are untouched.

- **Inkling 2 Mini runs a prompt's whole forward on the device on CUDA, with the same bits** (R4.48.47 stage A).
  - A prompt chunk of two or more positions runs as one program on the device: the resident decode step's program at
    T positions, with no host stage between its operations.
  - A 512-token prompt on the 16 GB file reads 1.48 times as fast on a 16 GB sm_120 GPU (201 against 136 tokens a
    second). The GPU now waits on the host 0.03 ms a prompt token instead of 2.28.
  - It does not reach the line this work aims at, 2.5 times the speed before it (4.48 ms a prompt token on that file):
    it takes 4.95 ms. The prompt is now bound by the GPU's own work.
  - Every row is today's route's bit for bit: the prompt's rows, a keep-all prompt's head and a decode after it.
  - Its program's device memory is fitted after the weights: the widest program that fits beside every weight (the
    chunk's width, then halved down to 64), else the prompt keeps today's route. `--info fit` (`dev prompt`) and the
    load line name the width: 256 positions and 41 MB on the 16 GB file.
  - A file whose expert stacks stay on the host, an adapter, or a chunk of one position keeps today's route.

- **Inkling 2 on CUDA: the loop message step's device buffers are reserved at load and counted by `--info fit`** (R4.48.54).
  - The route reserved its products', experts', attention's and block's buffers at load. The loop message step's seven buffers (`mx`, `mm`, `mout`, `mgh`, `md`, `mfa`, `mga`) were left out, so they grew from nothing in the first prompt forward, outside the fit. On drofn's 16 GB file at `-b 256` that was 54.19 MiB the placement never counted, and the amount grows with `-b` (about 430 MiB at `-b 2048`). Until now the 512 MiB `dev kept` covered it.
  - `share_place` now reserves them at the chunk the block's buffers use (`gpu_ink2_reserve_msg`: 3 roles x `-b` rows). The fit and the load count them through that one reservation, and no forward allocates a device buffer.
  - `--info fit`'s `dev buffers` line now names the message step and the chunk it counted. At a large `-b`, a file that fit only by leaning on the reserve may now be placed with its expert stacks on the host.
  - `tests/test_inkling2_cuda.c` (a) and (b) at `-b` 8, 256 and 2048: no buffer is allocated across a full-chunk prompt forward and one decode, and the counted buffers term equals the buffers after both.

- **Inkling 2 tests: the CUDA host-only cases hold their stacks on the host by name, and main's `tests/test_inkling2_kv.py` is green again** (R4.48.56).
  - Three tests built their host-only cases from IQ4_NL expert stacks, which stayed on the host only because the Inkling CUDA route had no IQ4_NL product. #1073 added one, so the stacks went to the device and the three tests failed on main.
  - A list of types the device does not run shrinks with every new kernel, so the tests now name the stacks they hold. `RUNNER_INKLING2_CUDA_TEST_HOST_VIEWS` (TEST-ONLY, a comma list of tensor-name fragments) keeps each matching view on the host, as a view with no device product is kept. The four tests that build such cases set it to `.mlp.experts.`.
  - Placement is unchanged when the switch is unset. `docs/inkling2-cuda.md` lists the switch.

- **Inkling 2 Mini's scaled IQ3_XXS expert stacks run on CUDA** (R4.48.39 stage 2).
  - A re-rounded community file carries a per-expert `.scale` on its IQ3_XXS stacks. On CUDA those stacks stayed on the
    host, because only NVFP4's expert kernel applied the factors. They now run on the device through
    `k_mvseg_iq3_xxs_s`, which applies each expert's factor after its row's dot, as the host route does.
  - In a prompt a scaled IQ3_XXS stack runs a column at a time: the IQ3_XXS tile takes no factors.
  - IQ3_S expert stacks, scaled or not, and dense IQ3_S products now run on the device too (`k_mvseg_iq3_s`,
    `k_mvseg_iq3_s_s`, `k_mv_iq3_s`). Before, every IQ3_S tensor stayed on the host.
  - IQ4_NL the same way (`k_mvseg_iq4_nl`, `k_mvseg_iq4_nl_s`, `k_mv_iq4_nl`), the type a 1,152-wide down stack
    takes in a community file.
  - IQ4_XS the same way (`k_mvseg_iq4_xs`, `k_mvseg_iq4_xs_s`), its dense products on the house's GEMV
    `k_gemv_iq4_xs` and its batched twins.
  - Unscaled stacks, and every file without factors, keep their kernels and bits.
  - With every weight of such a file on the device, decode on a 16 GB card is 1.30x what it was (29.84 against
    22.87 tok/s at 64K).

- **Inkling 2 on CUDA: the route report, `experts_on_host` and `--info fit` agree with the load line when expert stacks stay on the host** (R4.48.52).
  - The CUDA route keeps a stack on the host when its type has no device kernel (IQ4_NL, IQ4_XS), or when it carries a per-expert `.scale` in a type other than NVFP4 (a scaled IQ3_XXS, IQ3_S or BF16 stack). The load line counted those stacks. But `backend_detail` still said `placed=W` and `exp=on`, and `experts_on_host` said 0. On drofn's `Inkling-2-Mini-16GB-96K.gguf` that was 18 stacks across 14 of 24 layers running on the CPU.
  - `backend_detail` now reads `placed=P` when the placement leaves product weights on the host. It reads `exp=part` when some layers' expert bodies run on the device and `exp=off` when none do. `placed=W` and `exp=on` now mean every weight and every layer's expert body is on the device.
  - `experts_on_host` (route JSON, `--bench-json`, `--score`) counts the layers whose expert body runs on the host: every layer under `--cpu-moe`, and otherwise each layer with a stack left there.
  - `--info fit`'s host-weights line names both reasons with their counts (for the 96K file: 10 for their type, 8 for a per-expert factor, which the device applies on NVFP4 stacks only). Its `whole` line no longer says the types alone decide.
  - `tests/test_inkling2_kv.py` adds a tiny file whose layer 0 has scaled BF16 stacks and checks every report against the load line, with the IQ4_NL file and the all-NVFP4 file as controls. The fixture writer `tests/inkling2_tiny.py` gains `scaled_bf16_layer`.

- **The Q5_0 fallback takes the imatrix** (R4.48.51).
  - A Q4_K target on a row 256 does not divide is written as Q5_0: Inkling 2 Mini's 1,152-wide expert down rows and
    64-wide loop gates. Q5_0 took no imatrix, so there `--imatrix` changed nothing. It now runs ggml's weighted Q5_0
    writer, as Q4_0, Q5_1 and the K types already do.
  - Without an imatrix the bytes are unchanged. Every other type's bytes are unchanged.
  - A matrix whose values are all zero (an expert the calibration never reached) is still written as without an imatrix.
    That is Runner's rule, and differs from llama.cpp's.

- **Inkling 2 Mini's dense products on CUDA run the house's decode GEMV and its batched twins** (R4.48.39).
  - On a 16 GB sm_120 GPU, a file with Q8_0 dense tensors decodes 34% faster, and reads a 512-token prompt 2.03 times as
    fast (69.8 against 34.4 tokens a second). A community file with Q4_K / Q5_K / Q6_K dense tensors decodes about 27%
    faster and reads a prompt about 36% faster.
  - A Q8_0 dense product used the generic one-column body, and in a prompt it ran one launch a column. It now runs
    `k_gemv_q8_0` at decode and its width-classed twins (up to 16 columns a launch) in a prompt. Each column of a twin
    is the GEMV's bits, so a prompt's rows still equal a lone decode's.
  - The CUDA output bits of a file with Q8_0 dense tensors change once: the GEMV adds in another order than the
    generic body. The class against the CPU route is unchanged.
  - Q4_K, Q5_K and Q6_K dense tensors (community files' attention rows and head) used to stay on the host with
    their products on the CPU. They now run on the device through `k_gemv_q4_K` / `q5_K` / `q6_K` and their twins.
    An expert stack of these types still stays on the host: the expert body has no kernel for them.

- **The Inkling 2 Mini CUDA fit charges the resident decode step only where the step runs** (R4.48.45).
  - The fit charged the step whenever it was asked for and the attention ran on the device. A file whose expert stacks
    the step cannot take (it takes NVFP4 or BF16 stacks on the device) was charged about 10 MB of a step it never set up.
  - The fit, the upload and the step's setup now ask one test. The 16 GB file's IQ3_XXS stacks cannot take the step,
    so its fit drops those bytes and equals its fit without the step. A file the step runs on fits as before.
  - The fit's "dev small" line names the resident step only when its bytes are in it.
  - The fit's "dev buffers" line counts each reserved buffer as the device allocates it (2 MiB pages from 1 MiB up),
    as the weights already were. It counted the bytes asked, about 21 MB under what the 16 GB file's buffers take at
    a 64K context. The line grows for every file alike; where the weights go is unchanged.

- **Inkling 2 Mini reads a prompt's NVFP4 and IQ3_XXS expert products on CUDA as tiles, with the same bits** (R4.48.47).
  - A 512-token prompt on the 16 GB file reads about 1.5 times as fast on a 16 GB sm_120 GPU (136.0 against 89.8
    tokens a second).
  - The tiled NVFP4 expert product left 14 of 32 lanes idle at Inkling's down width and re-read the activations for
    every 8 rows. The new tile keeps every thread busy and reads each block once for 64 rows and 16 columns.
  - It takes every NVFP4 expert of two or more columns. Before, an expert under 16 columns ran one column at a time,
    and in a 512-token prompt that was 15% of the columns.
  - Each row it writes is the decode kernel's bit for bit: the same multiply-adds in the same order, and the same tree
    for the lanes' sums. A prompt's expert rows still equal a lone decode's.
  - IQ3_XXS expert stacks (the 16 GB file's gate_up) ran one column at a time in a prompt. They now run as tiles of
    up to 16 columns, each decoded weight serving all of them, with each row the decode kernel's.

- **No more ~18 ms sampling stalls on large vocabularies** (R4.48.50).
  - The sampler's fast path ranks only a head of the vocabulary. When a sampled draw landed past it with nothing
    filtering (temperature on, top-p 1, top-k 0, min-p 0: Inkling 2 Mini's own file defaults), the head overflowed
    and the sampler fell back to a `qsort` of the whole vocabulary.
  - On a 200,058-entry vocabulary that took about 18 ms, on 2.4 to 5% of decode tokens, on every route.
  - It now ranks the vocabulary with a stable radix sort keyed exactly as the comparison sort was. The order is the
    same element for element, so every sampled token is the same for every seed, at linear cost (about 1 ms).
  - `tests/test_sample_order.c` holds the picks to a golden table recorded from the sampler before the change:
    1,260 picks over 32K, 150K and 200K vocabularies, six logit shapes and seven settings, and no full sort on the
    overflow.

- **A forward that fails on the device is reported as a device failure, not a full context, and no longer
  crashes** (Inkling 2 Mini on CUDA).
  - An Inkling 2 forward on CUDA that fails returns no logits, and its instance computes no more rows. The engine
    read the empty row as a context overflow, so the CLI said `error: prompt exceeds context`, and the server
    answered 400 `context_length_exceeded`. It also kept feeding the prompt's later chunks into the failed
    instance. During generation it handed the empty row to the sampler, a segmentation fault (exit 139 on the
    16 GB file, on a 16 GB sm_120 GPU, at main `0548c847`).
  - The engine now records a failed forward (`model_forward_failed`). It stops feeding at the failed chunk, and
    generation ends on it.
  - The CLI names the failure and exits 1. One-shot, chat, `--bench-json` and `--verify` (UNVERIFIABLE, exit 3)
    all do, and no receipt is written for a cut-short run.
  - The server answers HTTP 500 `device_failed` when the device fails under the prompt. A turn already generating
    ends with `finish_reason: "error"`. The decision scorer names the device too.
  - `tests/test_inkling2_device_fail.py` injects the failures on a CUDA host (it skips elsewhere).
  - Each surface names it (PR #1065's second read):
    - `/v1/decide` and `/v1/rerank` answer 500 `device_failed`.
    - Responses reports the incomplete reason `device_failed`; Messages no longer says out of memory or asks for a
      retry; completions and chat carry `finish_detail: "device_failed"`.
    - A session answers 500 `device_failed`, not 200 `"length"`.
    - No `--receipts` receipt is written for a device-cut turn.
  - A forward that fails off the device (an allocation) reads as out of memory, never as the device or as a full
    context. The flag is each request's own.
  - With `--parallel`, one slot's failed forward ends only its own request: the microbatch gives the other members
    their rows.
  - `/v1/embeddings` on Inkling 2 is refused with 400 `embeddings_unsupported`. It segfaulted the server before, on
    any route and with no failure at all: the dense readout read rows the Inkling engine never writes.

- **The server's sparse-MoE note tells the truth for Inkling 2 Mini on CUDA** (R4.48.41).
  - The banner said "its experts are running on the CPU" for every Inkling file, because Inkling's engine runs its own
    CUDA handle. It said so even when every expert stack ran on the device.
  - On Inkling's CUDA route the note now prints only when expert stacks really run on the host, and says how many:
    "8 of its 8 expert stacks run on the CPU" for a file whose stack type the device does not run, or under
    `--cpu-moe`.
  - Every other model, and Inkling on the CPU route, keeps the note as before.

- **Report the real NVFP4 policy reason instead of a row-width mismatch when `nvfp4_allowed_for_tensor` declines a tensor** (R4.48.40).
  - Previously, asking `--type-plan` for `nvfp4` on an `inkling2_loop` 2-D dense tensor (whose row width divides by 16) returned `DEC_KEPT_WIDTH` and printed `kept: no type on offer divides the row` in `--type-plan-show` and `--type-plan-strict`.
  - Split `nvfp4_allowed_for_tensor()` refusals into `DEC_KEPT_NVFP4_EXPS` (`kept: NVFP4 is offered only on this architecture's expert stacks`) and `DEC_KEPT_NVFP4_SCALE` (`kept: NVFP4 would overwrite a tensor's existing .scale companion`) in `src/quantize.c`, keeping `DEC_KEPT_WIDTH` for genuine row-width refusals and changing nothing about what types are written.
  - Added `test_inkling2_dense_nvfp4_reports_expert_stacks_reason_not_width` in `tests/test_type_plan_exact.py`.

- **Inkling 2 Mini's `--info fit` says which weights stay on the host** (R4.48.37).
  - A tensor whose type has no CUDA product kernel (anything but F32, BF16, Q8_0, NVFP4 and IQ3_XXS) stays on the host,
    and its products run on the CPU. The fit still said "every weight on the device". On a published IQ3_M file, only
    0.2 GB of about 14 GB was on the device.
  - The fit now gives the device's share of the product weight bytes, and a host-weights line with the tensors left
    on the host and their types. The verdict says how many expert stacks run on the host, and the load's banner names
    the tensors that stay there.
  - A file whose product weights are all on the device keeps its lines as before.

- **A Gemma-4 E-series prompt's bits no longer depend on `-b` or on a cache on the CPU** (R4.48.34).
  - The per-layer embeddings' projection runs before the layers. It now takes the prompt's batch route at every
    width, as the layers have since R3.60. Before, a feed pass of 1 to 7 rows took the native dot: a prompt's short
    tail, a cached prefix continued by a few tokens, or a repeated prompt's last token, fed again alone. So `-b 64`
    and `-b 512` stored different K/V rows and gave different logits, as did a cached prefix's continuation against
    the same prompt on a fresh slot.
  - So on CPU-only runs at `-b` 2 or more, an E-series prompt with a pass of 1 to 7 rows changes its bits once. That
    covers a prompt under 8 tokens, a 1-7 token tail past a `-b` boundary, and a continued or repeated prompt. They
    change to the bits the same prompt gives at any width, read fresh. A prompt fed only in passes of 8 or more rows
    keeps its bits, and so does decode.
  - R3.60's identity gate now runs on an E-series fixture with per-layer embeddings.
  - A new test seam, `RUNNER_TEST_REC_DUMP=1`, prints a recurrent model's state after every prompt feed. The qwen4exp
    fork test uses it to check the state word for word on the CPU, beside its logprobs.
  - On CUDA, R3.60's identity is not declared. The fork test's CUDA arm now asks for the same tokens, logprobs
    within 1e-5 and the state within a relative 5.4e-4, and `docs/kernel-routes.md` says a continued prompt may
    round differently on a GPU run.

- **`--info fit` names one slot's K/V rings correctly** (R4.48.8.5.2).
  - Inkling 2 Mini's device fit line read "1 slot' K/V rings" for one slot. It now reads "1 slot's K/V rings", and
    "2 slots' K/V rings" for more.
  - The words come from one rule, `inkling2_slots_possessive` in `src/inkling2_model.h`. A host test holds it at 1,
    2 and 16 slots, and the device test checks the printed form at 1 and 2 slots.
  - No other fit or info line builds a plural possessive.

- **Account for backing-device kernel read-ahead in `test-populate`'s cached-cold Rss bar** (R18.13.1).
  - On Linux hosts whose backing device has a large `read_ahead_kb` (such as 2048 KiB on a dm/LVM volume), reading the GGUF header from an evicted file pulls one 2 MiB kernel read-ahead window (2.10 MB = 32.9% of the 6.39 MB fixture), which tripped the previous hardcoded `< 25%` Rss bar even though `cached` mode read zero cold pages beyond that window.
  - `tests/test_populate.c` now reads the fixture's backing-device `read_ahead_kb` without root via `/sys/dev/block/<maj>:<min>/queue/read_ahead_kb` (dm/LVM and whole disks), `/sys/dev/block/<maj>:<min>/../queue/read_ahead_kb` (partitions), and `/sys/class/bdi/<maj>:<min>/read_ahead_kb` (fallback for virtual filesystems), allows one read-ahead window on top of 25% (`Rss < data_sz / 4 + read_ahead_bytes`), and scales fixture `N_FF` if `read_ahead_kb > 2048` so one window stays at most one third of the fixture.
  - Added cross-platform unit checks (`test_cold_rss_bar`) verifying that 2.10 MB / 6.39 MB passes with a 2048 KB window while 60% and 90% still fail, and that 2.10 MB still fails on a 128 KB window.

- **Narrow `RUNNER_CUDA_Q8X` to `IQ3_S` only and retire its `Q4_K`, `Q8_0`, `IQ3_XXS`, and `IQ4_XS` kernels** (R3.84).
  - Removed the 32 retired Q8X GEMV kernels (`k_q8x_q4_K_x1..x8`, `k_q8x_q8_0_x1..x8`, `k_q8x_iq3_xxs_x1..x8`, `k_q8x_iq4_xs_x1..x8`) and their 4 device helpers (`q4k_q8`, `q80_q8`, `iq3xxs_q8`, `iq4xs_q8`) from `src/kernels.cu` and `src/cuda.c` (with `src/kernels_ptx.h` regenerated by the pinned CUDA toolchain). `Q4_K` and `Q8_0` measured slower than the default decode (0.933x to 0.982x on three files, 2026-11-14; -1.8% to -6.6% in 2026-10), and `IQ3_XXS` and `IQ4_XS` had no single-type file for per-type measurement.
  - Kept `RUNNER_CUDA_Q8X`, `k_quant_q8x`, and `k_q8x_iq3_s_x1..x8` for `IQ3_S` (+22% decode, 1.6x with an MTP draft on Qwen3.8-27B IQ3_S). Setting `RUNNER_CUDA_Q8X=1` on a CUDA model containing any of the retired types (`Q4_K`, `Q8_0`, `IQ3_XXS`, `IQ4_XS`) prints one notice on stderr and runs those types on the default route.
  - Narrowed `MANUAL.md`, `docs/speed-defaults.md`, and `docs/kernel-routes.md` to `IQ3_S` only while preserving the October loss record in `docs/negative-results-2026-10.md`, and expanded `tests/test_retired_switches.py`.
  - `scripts/ptx-entry-compare.py` compares the PTX two headers carry, entry by entry. It reports entries added,
    removed and changed after replacing nvcc's function index in `$L__BB<f>_<b>` and `__local_depot<f>`, whether
    the survivors keep their order, and whether the module text changed; a mixed index inside one entry fails it.
    It reads this PR's PTX against main as 32 removed (the retired Q8X kernels), 0 added and 0 changed, with the
    order identical. `tests/test_ptx_entry_compare.py` holds it to a live control on the real `src/kernels_ptx.h`.

- **Retire `RUNNER_CPU_I8` (decode route only) and `RUNNER_PREFETCH` across all platforms** (R3.84).
  - Removed the `RUNNER_CPU_I8` decode int8 dot route (`vec_dot_i8`, `i8_dot_enabled`, `i8_dot_ok`, `i8_dot_force`, its AVX2/VNNI/NEON decode dot kernels, and `tests/test_i8_tol.c` / `test-i8-tol`), where no format cleared the 0/64 bar with a gain worth taking (2026-08-13, re-gated at `I8A_QK=16`: Llama-3.2-3B Q4_K_M 1/64 FAIL at +7.8% decode, granite-4.1-8b Q4_0 2/64 FAIL at +1.0%, SmolLM2-135M Q8_0 0/64 PASS at +1.0%). The shared 16-element activation quantizer (`i8_quant_act`, `i8_act_size`, `i8_dot_dispatches`) stays for `RUNNER_CPU_I8_PREFILL`.
  - Removed `RUNNER_PREFETCH` (load-time `MADV_WILLNEED` / `PrefetchVirtualMemory` weight sweep, which measured slower or flat on macOS, Linux, and Windows), `model_load_prefetch_wanted()`, and `tests/test_load_prefetch.py`. `plat_willneed()` stays for `--moe-prefetch`.
  - Setting `RUNNER_CPU_I8` or `RUNNER_PREFETCH` now prints one notice on stderr and has no effect (`warn_retired_switches()` in `src/main.c`), gated in `tests/test_retired_switches.py`.
  - Re-pointed record, replay, transcript, and matvec-fusion tests (`test_train.py`, `test_train_replay.py`, `test_hostile_records.py`, `test_transcript.py`, `test_mv_fuse.py`, `test_canon_kernels.c`) to the surviving platform switches (`RUNNER_CPU_I8_PREFILL` on arm64, `RUNNER_CPU_I8K` on x86-64), and switched `test_server_log_kept.py` to `RUNNER_CPU_I8K`.
  - Removed both switches from `MANUAL.md`, `docs/speed-defaults.md`, `docs/kernel-routes.md`, and `docs/capability-inventory.md` while keeping historical loss records in `docs/negative-results-2026-10.md`.

- **Retire `RUNNER_METAL_MOE_EM` and `RUNNER_METAL_TENSOR` with their kernels and document the keep-list opt-in routes** (R3.84, closing R18.8.8).
  - Removed `RUNNER_METAL_MOE_EM` (measured 3 to 4% slower than slot-major) and its 12 expert-major MoE kernels (`k_moe_mv_em_*`, `k_moe_mv_em8_*`) from `src/metal.m`, `src/kernels.metal`, `src/kernels_metal.h`, and the `test-metal-moe-em` Makefile target.
  - Removed `RUNNER_METAL_TENSOR` (measured parity only on M5, short of the 1.2x bar) and its Metal 4 tensor GEMM admission, self-test, kernel source (`src/kernels_tensor.metal`, `src/kernels_tensor_metal.h`), embed script (`scripts/embed-metal-tensor.py`), `tests/test_metal_tensor.m`, and `RUNNER_METAL_TENSOR` cases in `tests/test_documented_controls.py`. `gpu_route_detail()` keeps literal `tensor=off` so existing Metal receipts continue to verify under `--verify`.
  - Setting either retired switch now prints one notice on stderr and has no effect (`warn_retired_switches()` in `src/main.c`), gated in `tests/test_retired_switches.py`.
  - Removed both switches from `MANUAL.md`, `docs/speed-defaults.md`, `docs/kernel-routes.md`, and `docs/capability-inventory.md` while keeping their loss records in `docs/negative-results`.
  - Added keep-list rows to `docs/kernel-routes.md` stating measured gain and cost with file and date for `RUNNER_MOE_HOT` (1.52x warm decode on Mellum2.1-12B Q8_0), `RUNNER_CPU_I8K` (Q4_K_M decode 1.23-1.39x on AVX2 at mean KL 1.09x / 1.17x), and `RUNNER_TIEDV` (gemma-4-31B K cache 14.76 to 13.42 GB at 32k), added R3.14.1 KL ratios (1.506x, 1.0079x) and the 2026-11-27 OLMo 3 7B read (1.07x prefill, +1.8% / 1.785x mean KL) to `RUNNER_CUDA_I8`, and preserved `RUNNER_METAL_BATCH_TILES`'s recorded SmolLM2-1.7B Q4_K_M loss.

- **Promote `olmo2` `Q4_K`, `Q6_K`, and `Q5_K` to CUDA tensor-core prefill by default** (R18.12.1).
  - Expands `tc_promoted()` in `src/cuda.c` for `olmo2` from `Q8_0` alone (R4.50.9) to `Q8_0`, `Q4_K`, `Q6_K`, and `Q5_K` so both published `Q4_K_M` files (`Q4_K`/`Q6_K`) and planner files (`Q5_K`/`Q4_K`/`Q6_K`/`Q8_0`) take the CUDA tensor-core prefill by default. Unmeasured `olmo2` types stay scalar and `RUNNER_CUDA_I8` stays opt-in.
  - Real-file float32-reference and prefill evidence (`R4.50.12.3`, `sm_120`): on `Olmo-3-7B-Think` `Q4_K_M` (`C1`), `RUNNER_CUDA_TC=1` moved prefill `384 -> 1,728 tok/s` (`4.50x`) with paired KLD `2.815525e-02` vs the scalar default's `2.817867e-02` (block 95% CI `[-1.9e-5, +6.8e-5]`, not distinguishable); `Q8_0` under `TC=1` is likewise not distinguishable. Per-type `test-tc-tol` rows (`Q4_K`, `Q6_K`, `Q5_K`) and the interleaved `C1` speed gate row are recorded in `docs/tc-promotion-evidence.md` and run on `sm_120` before merge; any type whose tolerance row fails stays scalar.
  - Extended `scripts/make-test-olmo2.py` with `--wide` (256-wide rows so K-quants quantize without width fallback) and updated `tests/test_tc_olmo2_promotion.py` (host policy arm and CUDA dispatch/label/`i8=off` arms across `Q8_0`, `Q4_K`, `Q6_K`, `Q5_K`, and unmeasured `Q4_0`).
  - Updated the stale `RUNNER_CUDA_Q8X` dispatch comment in `src/cuda.c` to list `Q4_K` and `Q8_0` alongside `IQ3_S`, `IQ3_XXS`, and `IQ4_XS` (R4.50.14).

- **The OLMo 3 7B Think Q8_0 row now carries llama.cpp's read with its YaRN misread corrected** (R4.50.15).
  - The row keeps its admission pair: llama.cpp 9.1434e-02 mean KL against Runner's 1.3671e-03, one run. It adds
    the corrected read as its own pair: llama.cpp 2.397744e-03 against Runner's 1.290873e-03, a second run.
  - The cause: llama.cpp reads the file's `rope.scaling.attn_factor` (1.2079), which its converter wrote from its
    #16015 to #18013, as a multiplier on top of YaRN's own magnitude. Its full-attention logits come out 1.4591x
    the publisher's. Reported upstream as ggml-org/llama.cpp#33191.
  - The corrected read used `--override-kv olmo2.rope.scaling.attn_factor=float:1.0`, with llama.cpp b12640 on
    CUDA (windows-x86_64-cuda) and Runner v1.22.0 on the CPU.
    - It covers 4,000 positions of gold-corpus-2k against the same checkpoint in float32, on 2026-11-27.
  - `docs/model-support.md` and `src/model_roster.h` are regenerated from `docs/model-tiers.json`.
  - Known limits: the two pairs come from different runs and reference versions (transformers-main 046bdb8 and
    5.16.1), so they are not compared with each other.

- **Route line, receipts, `--verify`, `--doctor`, `--bench-json`, provenance, `RUNNER_DEBUG_ROUTE`, `--train-kv-f32`, and `--help` type lists now read the runtime's own state and tables (R4.48.32).**
  - **Root cause:** `inkling2_loop` is the only architecture in `src/arch.h` that bypasses generic layer binding, `bind_kv_layout()`, generic `gpu_init()`, and generic forward dispatch, keeping `m->gpu == NULL`, `m->n_layer == 0`, `m->gpu_layers == 0`, and `m->kv_* == false` so generic layer loops skip `m->layers`. Every route/reporting surface reading those generic `model_t` fields therefore lied for `inkling2_loop`: `"kv":"f16"` instead of `f32`/`q8`, `"backend":"cpu"` / `"device":""` / `"gpu_layers":0` / `"experts_on_host":0` on Inkling CUDA runs, `"layers":0` / `"moe_layers":0` everywhere, `"paths":{}` (and silent `RUNNER_DEBUG_ROUTE=1`) because `model_forward_batch()` and `model_forward_batch_keep()` returned before `route_ran()`, and `cpu_act` reading generic `RUNNER_CPU_I8*` instead of Inkling's own `RUNNER_INKLING2_ACT8`.
  - **Fix (`src/inkling2_model.c`, `src/inkling2_model.h`, `src/model.c`, `src/model.h`, `src/engine.c`, `src/main.c`, `src/completion.c`, `src/server.c`):**
    - `model_inkling2_runtime()` mirrors the initialized cache format `r->c.kv` onto `model_t` (`m->kv_q8 = (r->c.kv == INK2_KV_Q8)`, `m->kv_f32 = (r->c.kv != INK2_KV_Q8)`, `m->kv_fp4 = m->kv_split = false`).
    - Added `model_uses_gpu()`, `model_layer_count()`, and `model_gpu_layer_count()` alongside `model_backend_name()`, plus Inkling route accessors (`model_inkling2_act8()`, `model_inkling2_last_ok()`, `model_inkling2_route_detail()`), keeping `m->gpu == NULL` and `m->n_layer == 0` untouched so generic layer loops stay safe.
    - `route_backend()` and `route_collect()` now emit Inkling 2's real `backend` (`"cuda"` or `"cpu"`), `device`, `gpu_layers` (`n_block` on CUDA, `0` on CPU), `layers` (`n_block`), `moe_layers` (`n_block`), `experts_on_host` (`n_block` under CUDA `--cpu-moe` / `placed == 'M'`, else `0`), `cpu_act` (`"int8"` only when `RUNNER_INKLING2_ACT8` is active on the fast CPU route, else `"f32"`, ignoring generic `RUNNER_CPU_I8*`), `backend_detail` (`""` on CPU; `"placed=... attn=... exp=... msg=... router=... step=..."` on CUDA), and `fallback` when `RUNNER_INKLING2_CUDA=1` falls back to CPU. Widened `model_t.route_fallback` (`256` -> `512` bytes, matching `ink2_share.why`), `model_route_json()`'s escape buffer (`why[2 * sizeof m->route_fallback + 8]`), `model_route_note()`'s line buffer (`2560`), and CLI route buffers (`6144`) so placement-failure sentences with up to 159-byte device names never truncate.
    - `model_forward_batch()` and `model_forward_batch_keep()` now call `route_ran()` on successful `m->ink2` forwards so `paths` (`solo`, `batch`, `keep`) and `RUNNER_DEBUG_ROUTE=1` work in `--score` (`score_route` and `score: route`) and `--bench-json`.
    - `model_route_receipt_json()` guards `gpu_tc_takes()` on `m->gpu != NULL` so Inkling 2 CUDA receipts emit `"tc_types":""` without being polluted by `RUNNER_CUDA_TC=1` and verify cleanly as `"matched"`.
    - `engine_cuda_full()` (`src/engine.c`) excludes `m->ink2` so `m->gpu_layers >= m->n_layer` (`0 >= 0`) does not trigger generic CUDA speculative-decoding defaults when `model_backend_name(m)` returns `"cuda"`.
    - `--record`, server receipts (`src/completion.c`), `--verify` (`src/main.c`), `--doctor`, `--bench-json`, `GET /v1/runner/provenance`, `RUNNER_DEBUG_VRAM`, and the load banner now use `model_uses_gpu()`, `model_layer_count()`, `model_gpu_layer_count()`, and `model_backend_name()` so receipts and placement surfaces agree with `route_collect()`.
  - **Legacy `--verify` compatibility rule (`src/main.c`):** every released Inkling 2 build through `1.22.0` ran on CPU with `f32` K/V only and stamped `"kv":"f16"` and `"backend":"cpu","cpu_act":"f32","backend_detail":""` on its receipts (including all 421 published receipts in `inkling2-claims-records-1.22.0.tar.gz`). `run_verify_replay()` accepts legacy `"f16"` as matching Inkling 2's `f32` cache ONLY when the receipt's `"runner"` version parses strictly as `<= 1.22.0` (`runner_ver_le_1_22_0()`). Keeping CPU `backend_detail == ""` preserves 100% route-check compatibility on all 421 published CPU receipts; post-`1.22.0` receipts stay strictly verified against `"f32"` or `"q8"`, and Inkling 2 CUDA receipts now record `"gpu":true`, `"gpu_layers":n_block`, `"backend":"cuda"`, and `"backend_detail":"placed=..."` and verify strictly under `RUNNER_INKLING2_CUDA=1`.
  - **Session `--resume` advice (`src/session.c`):** resuming a legacy `<= 1.22.0` Inkling 2 session image (`kv_type="f16"`) stays loudly refused (`model_key` now separates Inkling `f32` vs `q8`), and `session_key_mismatch()` reports that `inkling2_loop` only supports `f32` and `q8` instead of the impossible `"resume with --kv f16"` advice.
  - **`--train-kv-f32` behavior (`src/main.c:5555`):** `--train-kv-f32` now admits Inkling 2's default `f32` cache (previously falsely refused by `!rt->m.kv_f32`) and records `"kv_cache":"f32"` in `.train.json`, while still refusing `--train-kv-f32 --kv q8`.
  - **Tests:** added red-first regression tests in `tests/test_inkling2_kv.py`, `tests/test_inkling2_kvq8.c`, and `tests/test_inkling2_cuda.c` covering `kv`, `backend`, `device`, `layers`, `gpu_layers`, `moe_layers`, `experts_on_host`, `paths` (`solo`/`batch`/`keep`), `RUNNER_DEBUG_ROUTE=1`, `cpu_act` (`RUNNER_CPU_I8*` isolation and `RUNNER_INKLING2_ACT8=1` receipt/verify), `backend_detail`, `tc_types`, `model_route_hash()`, full untruncated `fallback` (159-byte device name and 340-quote escape stress), `--record`/`--verify`/`--doctor`/`--bench-json`, the `<= 1.22.0` legacy `"f16"` `--verify` version bound, legacy session `--resume` refusal wording, and `--train-kv-f32` admission (`f32`) vs refusal (`q8`).
  - **`runner --help` type lists (`src/main.c`, `src/quants.h`, `src/quantize.c`):** replaced hardcoded type lists in `usage_to()` and `src/quantize.c` (which had omitted `iq3_xxs` and `nvfp4` from `--quant`/`--type-plan` and `iq3_xxs` from `--imatrix`) with `QUANT_TYPE_NAMES` and a new `quantize_imatrix_type_names()` helper computed live from `QUANT_TYPE_NAMES` + `imatrix_weighted_type()`, with a red-first test in `tests/test_type_plan.py` (`test_help_lists_every_quant_type_and_imatrix_weighted_type`).

- **The quantizer's docs say what is true: Runner ports ggml's algorithms, checks them on fixed inputs, and keeps
  its own evaluation order** (R4.56, R4.57).
  - Runner's Q4_K/Q5_K scale search sums each error term as `(w * diff) * diff`, where ggml writes
    `w * (diff * diff)`. At a float32 near tie between two candidate scales, the two can keep different ones.
    - On OLMo 3 7B Think that is 157 of 12.46 million Q4_K super-blocks against llama.cpp's file. The two files'
      KL divergence from the reference cannot be told apart.
    - Runner keeps its order, and its bytes do not change.
    - `src/quantize.c`, `MANUAL.md` (the `--quant` and `--imatrix` rows), the Makefile and the test output no
      longer promise byte identity with ggml. They say the golden fixtures check the ports on fixed inputs.
  - `tests/test_quantize.c` pins Runner's own bytes at two of those OLMo 3 near-tie blocks, one written without an
    importance matrix and one with. A change of order fails it.
  - The IQ3_XXS comparison with `llama-quantize` (`scripts/verify-device-writers-llama.py`) stays a correctness
    check of the port on its fixture, worded as a check.
  - Weighted Q5_1 no longer writes a far-off code for an input with no importance weight far outside its block's
    range (R4.57).
    - The scale search rounded such inputs with a trick that only rounds within about +-4 million. Beyond that it
      returns a wrapped value, so an input below its block's range could take code 31 where its nearest is 0.
    - Each level is now clamped to the code range before rounding. Within that range the result is the same as
      before.
    - Measured over 12 million searches in four shapes, including ggml's own #29804 groups:
      - the weighted error never changed;
      - every changed code lowered the plain error;
      - no other byte changed.
    - ggml made the same change (2923cf2862, for its #29804, an assertion). Runner takes it for the defect it
      removes in Runner.
  - Known limits: the golden fixtures stay pinned at ggml b10353 and c1d0e7a as checks of the ports. Weighted
    Q4_K and Q5_K recompute their codes from the packed scales, so R4.57 changes none of their bytes.

- **The validated list notes three publisher files whose GGUFs type ordinary tokens as control tokens** (R4.50.13.1).
  - `docs/model-support.md` now carries the defect under Known limitations for each of the three rows.
    `docs/model-tiers.json` holds the text and `scripts/model-tiers.py --write-docs` renders it.
  - unsloth's Olmo-3-7B-Think Q8_0 types id 5809, U+FFFD (the replacement character), as a control token, where
    the publisher's `tokenizer.json` has it as a normal token. Runner never shows the character in output, JSON
    mode and JSON schemas cannot produce it, and text that holds it is tokenized differently from the publisher's
    tokenizer.
    - Runner does not repair it, because the file also rewrote the token's string. The load-time repair added in
      R4.50.13 covers only tokens whose string is a merge output.
    - unsloth's BF16 and UD-Q4_K_XL carry the same defect. bartowski's GGUFs of the model type the token as a
      normal token.
  - LiquidAI's LFM2.5-350M Q4_K_M and Q8_0 type "python" (id 64014) and "Mathias" (id 64011) as control tokens,
    where the publisher's `tokenizer.json` has them as ordinary tokens. On 1.22.0 both words drop from output, and
    JSON mode cannot produce them.
    - Releases after 1.22.0 repair both at load (R4.50.13) and name them in a load line. `RUNNER_TOK_REPAIR=0`
      keeps the file's types.
  - Known limits: the Olmo-3-7B-Think row keeps the defect until a correct conversion replaces the file, and the
    notes describe the files as pinned, not later uploads.

- **Inkling 2 Mini's 8-bit K/V cache now runs on the CUDA route too** (R4.48.8.5.1).
  - `--kv q8` under `RUNNER_INKLING2_CUDA=1` stores q8 rings on the device. Before this it kept f32 with a note.
    The TEST-ONLY `RUNNER_INKLING2_CUDA_TEST_KVQ8` that let the device gates through is removed from the code,
    the tests and the docs.
  - The gates that cleared it, all before this change:
    - (n8): the device's q8 cores give the float32 kernels' bits over the round-tripped rows (0 and 0 differing
      values);
    - (n9): the device store writes the host's `q8_quant_row` bytes (0 of 12 rows differ);
    - (c): teacher-forced against the CPU's q8 cache, in `test_kv_tol.c`'s tolerance class.
      - The tiny file: 8.383e-07 against 3 x 1.059e-06.
      - The real file: 3.673e-02 against its bar of 1.161e-01, with 0 decisive top-1 flips.
    - (d): the fidelity cost of q8 against f32 on the real file is flat with depth. The worst band means are
      2.651e-03, 2.270e-03 and 1.927e-03 on the three books, and margin-qualified top-1 is at least 0.9996 in every
      band.
  - `tests/test_inkling2_kv.py::test_q8_engages_on_the_device`, on a CUDA host, requires the load to say `K/V q8`
    with no note keeping f32. It fails without this change.
  - Known limits:
    - Gate (c) holds the device to the CPU within a tolerance; token identity is never claimed.
    - The device tests run on a CUDA host only, so CI's runners skip them.

- **Demote BPE merge-output `CONTROL` tokens to `USER_DEFINED` and add a headers-only vocab-type admission gate** (R4.50.13).
  - Full-roster header audit (94 model GGUFs against publisher `tokenizer.json`) confirmed that unsloth's `Olmo-3-7B-Think` GGUFs (`1dcda0d5`) rewrite plain-vocab id `5809` from `'ï¿½'` (`NORMAL`) to `U+FFFD` (`CONTROL`), and uncovered that `LiquidAI/LFM2.5-350M-GGUF` (`657e078c`, `Q4_K_M` and `Q8_0`) types ids `64011` (`"Mathias"`) and `64014` (`"python"`) as `CONTROL` where the publisher's `tokenizer.json` marks them non-special added tokens (`special=false, normalized=true`, BPE merge outputs) and `LFM2.5-1.2B-Instruct-GGUF` types them `USER_DEFINED`.
  - In `tokenizer_init()` for BPE vocabularies, any `TT_CONTROL` token (excluding `bos_id`, `eos_id`, `unk_id`, and `eog_ids`) whose string is a merge output in `tokenizer.ggml.merges` is demoted to `TT_USER_DEFINED` in a zero-allocation `O(n_merges)` pass. `USER_DEFINED` keeps `special_ids` match-first encode parity with the publisher (`" python"` -> `[730, 64014]`, `"pythonic"` -> `[64014, 793]`, `"cpython"` -> `[576, 64014]`) while restoring `tok_decode()` rendering and un-masking the token under JSON and schema constraints.
  - Prints a load line naming each repaired id and string in CLI and serve modes; set `RUNNER_TOK_REPAIR=0` to opt out and keep raw GGUF types.
  - Receipts record `profile.route.tok_repair` (sorted repaired ids) whenever any token is repaired. `--verify` pins replay to the record's `profile.route.tok_repair` so pre-fix v1.22.0 receipts (without `tok_repair`) replay without repair and verify bit-identically, while new receipts replay with repair even under ambient `RUNNER_TOK_REPAIR=0` and refuse mismatched `tok_repair` as `UNVERIFIABLE`.
  - Real-file check on `LFM2.5-350M-Q4_K_M.gguf` and `Q8_0.gguf`: plain fenced-code output recovers `'python\n```'` (previously `'\n```'`); `--json` recovers `'{"language": "python","author": "Mathias"}'` (previously masked out to `'{"language": "javascript","author": "Jonathan"}'`); `--verify` passes on both pre-fix and new receipts.
  - Added `scripts/check-vocab-types.py` (headers-only local or Hugging Face Range check classifying tokens as `special`, `added non-special`, and `plain vocab`, catching unsloth OLMo-3 id `5809` and `LFM2.5-350M` `"Mathias"`/`"python"` while reporting `LFM2.5-350M` `<think>`/`</think>` typed `CONTROL`), and closed `difftok`'s four blind spots (`--no-special`, `--decode-all`, `U+FFFD` probes and decode parity on live `--ref` runs, and keeping genuine `0xEF 0xBF 0xBD` tokens in `vocab_corpus()`).

- **Linux loads now prefault cached host-used weight ranges into process page tables (`MADV_POPULATE_READ`), protecting mapped weights under multi-gen LRU with no change under the classic two-list LRU** (R18.13).
  - Measured on `LFM2.5-8B-A1B-Q4_K_M.gguf` (5.16 GB public MoE, cgroup `MemoryHigh` reclaim between load and Prompt 1): under multi-gen LRU (`mglru`), `main` dropped to 0.613 resident / 4,987 first-prompt major faults / 4.56 s in run `45907096696` and 0.613 / 5,153 in run `45908741348`, while default `cached` and `full` held 1.000 resident / 0 major faults across all three runs (0.77 s first prompt; generating during pressure 1.000 / 0). Under classic two-list LRU (`classic`), mapped pages are still reclaimed under sustained pressure: run `45907096696` read `cached` 0.621 / 4,971 (`smaps` Rss 4,917 to 3,054 MB) and `full` 0.618 / 5,829 (slightly worse than ~4,900 on `main`); run `45908741348` confirmed no harm (`cached` 0.619 / 5,252 vs `main` 0.613 / 5,220), parity with `llama.cpp` `56eea9e4b` (0.000 / 8,143), and eviction even while actively generating (0.616 resident, `smaps` 4,917 to 3,010 MB, 2,692 during-pressure major faults). In the same `Q4_K_M` cgroup harness under MGLRU, `llama.cpp` (`56eea9e4b`) also lost pages (0.628 resident, 42,678 first-prompt major faults, `smaps` 3,060 MB), likely confounded by x86 `Q4_K` CPU repacking into anonymous buffers and host swap rather than testing a repack-free file with swap off.
  - Default mode (`RUNNER_POPULATE=cached`, unset, `1`, `on`): runs `mincore(2)` first and calls `madvise(MADV_POPULATE_READ)` (with `EINTR` retry and an `EINVAL` page-stride read fallback on kernels before 5.14, and without `MADV_SEQUENTIAL`) only over contiguous runs already in the page cache, adding zero disk I/O on cold loads. Per Linux kernel commit `134fca9063ad` (`can_do_mincore`), when the caller neither owns the file nor has write permission (such as a root-owned read-only model), `cached` skips the pass, stays lazy, reports why on the load line, and never falls back to `full`. `RUNNER_POPULATE=full` opts into a blocking full populate (`MADV_SEQUENTIAL` + `MADV_POPULATE_READ` + `MADV_NORMAL`; slightly worse under classic LRU on one run: 5,829 vs ~4,900 major faults); `RUNNER_POPULATE=0` or `off` disables it (`MANUAL.md`). Each Linux load with host-used ranges prints a `populate:` line naming the mode, the kernel's LRU mode from `/sys/kernel/mm/lru_gen/enabled` (`[mglru]` or `[classic]`), bytes mapped, bytes left lazy, and elapsed seconds.
  - Populates only host-used weight ranges with zero heap allocations during load: skips the GGUF header prefix (`gguf_map_data_offset`), header-only (`--info`) paths, device-resident loads (full CUDA, Metal, and whole-CUDA Inkling 2 `'W'`, which `model_weights_on_device()` now also recognizes), `--mlock`, oversubscribed `--moe-prefetch`, and repeat `--parallel N` slots (populated once per loaded file for both shared `m->W` and unshared Inkling 2 instances, keeping `VmPTE` at 1x). Under `--cpu-moe` (generic CUDA and Inkling 2 CUDA `'M'`), populates only host-computed expert stacks (excluding `RUNNER_MOE_HOT` VRAM experts) and any CPU-side layers.
  - **Cgroup v2 `memory.high` is now folded into `plat_ram_available_bytes()`** (`src/compat.c`, `tests/test_capacity.c`): `cg_fold()` reads both `memory.max` and `memory.high` across every ancestor cgroup level (alongside cgroup v1 `memory.limit_in_bytes`) and bounds available RAM headroom by the tighter of host `MemAvailable` and the cgroup's effective limit while leaving `memory_max_bytes` as the hard ceiling.
  - Guarded by `tests/test_populate.c` (mode parsing, kernel LRU mode parsing, `mincore` trap, load-line formatting, host range selection, header/device skip, and Linux `/proc/self/smaps` Rss checks), `tests/test_capacity.c`, `tests/test_model_load_oom.c`, `tests/test_doc_counts.py` (`POPULATE` owned by `substrate` in `scripts/capability-inventory.py`), and the real-file cgroup `memory.high` parity check `scripts/r1813-reclaim-check.sh`.

- **`--type-plan` gains an exact `"name"` rule and `--type-plan-show`, and warns about the substring trap** (R4.55,
  with R6.129).
  - A plan rule is now `{"match": S}`, which applies to every tensor whose name holds S, as before, or
    `{"name": N}`, which applies to the one tensor named N. The first rule that applies wins, whichever kind it is.
    A rule with both keys or neither is refused, and a key no rule reads is named once in a warning.
    - Existing plans mean what they did. An older runner refuses a `"name"` rule rather than reading it as a
      substring.
  - `-m FILE --type-plan PLAN --type-plan-show` writes nothing. It prints a JSON line per tensor (the rule that
    applied, the type asked, the type the rewrite would write, and why), then one per rule (the tensors it took,
    its warning) and one for the default.
    - The listing comes from the rewrite's own decision. On the tiny files, its "written" types equal those of the
      file a real run writes, for every tensor, with a declined rule and width fallbacks.
  - Every run now warns, and `--type-plan-strict` refuses:
    - when a `"match"` is the whole role of a tensor yet also takes tensors of another role. `"output.weight"`
      takes every `blk.N.attn_output.weight`; the message names the fix.
    - when a `"name"` names no tensor in the file.
  - A `"match"` that takes nothing is warned about only, so a generic plan still works under strict on a smaller
    file.
  - The case that found it: the method scout's hand-written stock map took 32 `attn_output` tensors with its
    `output.weight` rule. `tests/test_type_plan_exact.py` holds that map against OLMo 3's 355 tensor names: rule 0
    takes 33 tensors and warns, and the same rule as `"name"` takes 1. Its 7 tests failed on main.
  - R6.129: `.gitignore` lists the nine outputs `make test` left untracked on macOS. Those are `test-full-grad`,
    `test-gpu-id-bounds.out`, `test-inkling2-kvq8` (and `.out`), `test-inkling2-requant` (and `.out`),
    `test-metal-lfm2.out`, `test-mv-tol-missing.out` and `test-slow-note`, with each binary's `.exe` for Windows.
  - Known limits:
    - `derive` still writes `"match"` guard rules, so its plans stay loadable by older runners.
    - A `.gitignore` entry is still added by hand when a test target is; nothing checks it.

- **Gemma 4 per-expert `ffn_down_exps.scale` costing in `--quant-error` and `derive` (R4.48.8.7), and imatrix float-invariance correction (R4.53).**
  - **R4.48.8.7 (Gemma 4 `ffn_down_exps.scale` costing):**
    - Changes no engine output: only `--quant-error` costs and `derive` plans for Gemma 4 MoE files.
    - In Gemma 4 MoE (`general.architecture == "gemma4"`), `blk.N.ffn_down_exps.scale` (`[n_expert]`) is a learned
      per-expert output multiplier applied after the down-projection matvec (`src/model.c:10717`) and kept
      untouched across rewrites (unlike Inkling 2 Mini's folded two-level NVFP4 `.scale`). Previously
      `--quant-error` weighted every Gemma 4 expert by `1.0` instead of `f[e]^2`, mis-ranking
      `blk.N.ffn_down_exps.weight` in `runner derive --target-size`.
    - `src/quantize.c` now decodes `blk.N.ffn_down_exps.scale` (F32, BF16, F16, or any supported type, matching
      `model.c`'s `tensor_to_f32`) in `gemma4_down_exps_scales()`, quantizes the unscaled stored row (matching
      what `--quantize` writes), and weights expert `e`'s row error by `f[e]^2` in `double` (with a guard against
      double-counting `t->scale` if `n_expert == 1`).
    - `nvfp4_allowed_for_tensor()` now declines `T_NVFP4` on any non-`inkling2_loop` tensor that already owns a
      non-scalar `.scale` companion (and on Gemma 4 `ffn_down_exps.weight` with `.scale`), so `--quant nvfp4`
      never overwrites Gemma 4's learned `[n_expert]` `.scale` with a `[1]` tensor.
    - Audit of committed Gemma 4 records and cards: no committed Gemma 4 MoE `derive` record or card exists in
      the repository that would plan differently now. All committed `derive` records (`docs/compat-reports/qwen3-*`,
      `r4.7.3-*`, `r4.32-*`, `mellum2.1-*`, `hemmingway-*`) target other families; the committed Gemma 4 reports
      (`docs/compat-reports/gemma-4-e2b-ple-quant-2026-10-31/`, `docs/gemma4-26b-reference-2026-11-10.md`,
      `docs/compat-reports/cpu-cuda-128/gemma-4-26b-a4b-it-*`) are dense E2B hand-written PLE isolation plans or
      engine reference checks, all unaffected.
    - Tests: `tests/test_gemma4_quant_error.py` (6 red-first tests, all 6 red on base, green here):
      uniform `f^2` scaling, per-expert asymmetric decomposition + negative and BF16/F16 `.scale` decoding, exact
      match to independently decoded rewritten `q4_0` bytes on `[0.85, 1.15]` with `.scale` kept bit-for-bit,
      `--imatrix` + `-t 1 == -t 4` determinism, `derive --target-size` layer-ranking reversal + certified-family
      CPU `--score` fidelity check showing the scale-aware plan beats the inverted blind plan on logprob drift
      against F32 (`0.00289` vs `0.05427` MAE across 63 scored positions, `18.8x` lower drift), and the NVFP4
      non-clobber guard.
  - **R4.53 (imatrix float-invariance comment and test):**
    - Corrected the `src/quantize.c` imatrix comment and `tests/test_quantize.c`: in float32, identical quantized
      bytes hold only for power-of-two imatrix rescalings (exponent-only shift); non-power-of-two rescalings
      (such as `x7` or a non-power-of-two `in_sum2 / counts` ratio) can flip near-ties in the weighted
      candidate-scale float searches (shared with `ggml`).
    - Added `quantize_imatrix_entry()` (`src/quants.h`, `src/quantize.c`) so `tests/test_quantize.c` verifies
      value-level agreement between the `.dat` and GGUF readers up to the factor, asserts byte equality for
      power-of-two factors (`x4` and GGUF `4*imx / 4`) and equal output length (`l1 == l7`), and reports `x7`
      differing byte counts without asserting them (since whether a near-tie flips depends on float summation
      order and FMA contraction). Measured on this `256 x 256` fixture at this commit: `x4` gives `0` differing
      bytes; `x7` flips `q4_0=3`, `q4_k=74`, `iq4_nl=7`, `iq3_xxs=3` bytes.
    - Repo audit: no other doc, test, or committed record relies on arbitrary-factor imatrix byte-identity.

- **Device-format writers (`IQ3_XXS` and two-level `NVFP4`) and `keep` top ladder rung for `derive`** (R4.48.8.6).
  - `src/quantize.c` now writes `iq3_xxs` (`T_IQ3_XXS`, 98 bytes per 256 weights, `MOSTLY_IQ3_XXS = 23`) with a
    faithful port of `llama.cpp`'s `quantize_row_iq3_xxs_impl(256, ...)` (unweighted and `--imatrix`-weighted).
    Its lookup tables are derived directly from `quants_iq3xxs_grid()` (`src/quants_iq_grids.h`) into static
    storage (~61.6 KiB, zero heap allocations). Verified byte-identical (`0` differing bytes across `3,136` bytes,
    both unweighted and imatrix-weighted) against pinned `ggml-quants.c`.
  - `src/quantize.c` now writes two-level `nvfp4` (`T_NVFP4`, 36 bytes per 64 weights, `MOSTLY_NVFP4 = 39`):
    per-expert F32 `.scale` (`amax / (6 * 448)`, `1.0` fallback for zero experts) for `inkling2_loop` expert
    stacks and per-tensor `[1]` F32 `.scale` otherwise, paired with 16-element UE4M3 block scales and E2M1 nibbles
    matching the loader's `(code * block_scale) * scale` association. Ours encodes all 127 finite UE4M3 codes
    (`0x00..0x7E`, including `[256..448]` and subnormal carry into `0x08`, never emitting `0x7F`) with IEEE
    round-to-nearest-even, and selects each 16-weight block's UE4M3 scale by an 8-candidate local scan
    (`ue_6 + [-1..+6]`, R4.48.8.12, which contains Four Over Six's `ue_4` across every interval) minimizing
    plain unweighted block MSE with ties broken nearest `ue_6` (static-6 first; `imatrix_weighted_type(T_NVFP4)`
    stays `false`). Existing publisher `NVFP4` tensors kept at `NVFP4` remain bit-for-bit untouched. Synthesized
    `.scale` companions are computed by a streaming O(row)-RAM pre-pass and written cleanly through header,
    layout, and data stages (including under uniform `--prune-experts`). `inkling2_loop` dense tensors decline
    `nvfp4` cleanly (matching `inkling2_gguf.c`'s loader contract).
  - `--quant-error` costs `iq3_xxs` (with `--imatrix` and `loop.count`) and two-level `nvfp4` (with the same
    streaming scale pre-pass, `(code * block_scale) * f` decode, synthesized `.scale` bytes, `0.0` error on
    already-`NVFP4` stacks, and `null` on `inkling2_loop` dense tensors), and emits `source_bytes` per tensor.
  - `runner derive --target-size --ladder` (and `scripts/type-plan-by-sensitivity.py`) now accept `keep` as the
    top rung (rung `0` only), clamping non-shrinking lower rungs to `(source_bytes, 0.0)` during planning so
    mixed-precision parents (`NVFP4` + `BF16`, such as Inkling 2 Mini `UD-Q8_K_XL`) plan exact byte budgets with
    `--ladder keep,nvfp4,iq3_xxs` and `--ladder keep,q8_0,nvfp4,iq3_xxs`.
  - Tests and harness:
    - `tests/test_device_writers.py` (10 red-first tests covering `IQ3_XXS`, all 127 UE4M3 codes, `llama.cpp`
      decode interop, Inkling mixed `NVFP4`+`BF16` synthesis and RMSE, dense decline, uniform pruning,
      `--quant-error`, `derive --ladder keep,...` parity with `scripts/type-plan-by-sensitivity.py`, CPU
      `--score 20` fidelity smoke, the `verify-device-writers-llama.py` CLI/metadata contract, and the R4.48.8.12
      8-scale scan invariants);
    - `tests/test_quantize.c` (`check_device_writers`: 127 UE4M3 codes, 8-scale scan invariants, and `IQ3_XXS`
      through Runner's own decoders);
    - `tests/test_quantize_oom.c` (`nvfp4-syn` sweep across every allocation in `.scale` synthesis);
    - `scripts/verify-device-writers-llama.py` (standalone `llama-quantize --pure --imatrix` + `gguf-py`
      cross-check harness asserting all 9 `IQ3_XXS` tensors (7 imatrix-weighted `blk.0.*` plus 2 unweighted
      `token_embd.weight` and `output.weight`, since `llama-quantize` requires `--imatrix` for `IQ3_XXS`) match
      byte-for-byte with 0 differing bytes, `gguf_py_decode_max_diff = 0.0`, all 127 UE4M3 codes exact, and
      two-level 8-scale scan relative RMSE `0.0812` vs single-level `0.0982` on Inkling-shaped `N(0, 0.03^2)`
      BF16 weights).

- **Inkling 2 Mini gets an 8-bit K/V cache on its CPU routes, and a fit that counts what its load allocates**
  (R4.48.8.5).
  - `--kv q8` stores each K and V row as the house's q8_0 row (quants.c `q8_quant_row`), on the full applications
    and the sliding buffers alike. The attention cores read value e as `(float)q * d`, which is exact in float32, so
    each route's arithmetic is unchanged.
    - The reference route dequantizes a head row for K and reads V element by element.
    - The fast route uses the same head row for K through its dot, and accumulates V in the float32 path's own
      lanes and fmas (NEON and AVX2).
  - Gate (a), `tests/test_inkling2_kvq8.c`: the q8 cache's logits equal, bit for bit, a float32 cache holding each
    row's q8 round trip. It holds on both CPU routes, at `-b 5` and on the `-b 1` decode path, over 40 positions
    and an 8-position window, so the buffers slide. A mutant that reads the wrong half of each block fails it.
  - Gate (b), `tests/test_inkling2_kv.py`: q8 engages, and keeps every bit invariance the float32 cache holds
    (thread counts, prompt chunk sizes), pair by pair.
  - `--kv f16`, `k8v4` and `fp4` keep f32 with a note, and so does a head_dim that is not a multiple of 32.
    `--kv-ring off` notes that the sliding applications always keep a window ring.
  - One set of sizes serves the cache, the load line and `--info fit`, so they cannot disagree.
    - The fit now reads `--kv` and `--parallel`, and prints exact bytes.
    - It counts the sliding applications from the file's own pattern; it printed 0 for the tiny file's 4, from a
      hard-coded 8 full applications.
    - It no longer says "CPU only (no GPU path)".
  - On the CUDA route (`RUNNER_INKLING2_CUDA=1`), `--info fit` places the file as its load would: a dry run of
    the load's placement that binds the device, reserves the buffers, reads the free memory and uploads nothing.
    - It prints the weights, the buffers, the small tensors and the step's, every slot's K/V rings and histories,
      the 512 MiB kept, a `non-weight` line in exact bytes, and FITS, FITS WITH --kv q8 or DOES NOT FIT.
  - The device half is written:
    - the q8 twins of the attention kernels, with only their K and V loads changed, so the float32 kernels' source
      and PTX are as they were;
    - a store kernel with the KV store's q8 arithmetic, used by the block path and the resident step;
    - the host's own `q8_quant_row` on the host-computed path;
    - each slot's sliding rings packed into one allocation per side.
  - Bytes at 64K on Inkling 2 Mini, one slot, `-b 256`:
    - Host cache: f32 4,719,378,432 (4.40 GiB), q8 1,257,483,264 (1.17 GiB).
    - Device rings, histories and post copies: f32 4,719,771,648, q8 1,259,470,848 (1.17 GiB), pinned by
      `tests/test_inkling2_kvq8.c`.
    - Packing alone saves 52 MiB of the q8 figure (160 MiB of sliding rings become 108).
  - Known limits:
    - The device half is not yet proven, so `--kv q8` under `RUNNER_INKLING2_CUDA=1` keeps f32 with a note.
      - Its PTX is regenerated on a CUDA host, in its own commit.
      - Its device gates are (n8), (n9) and gate (c) in `tests/test_inkling2_cuda.c`, run on the tiny file there and
        then on the real file.
      - Gate (c) is teacher-forced, in `test_kv_tol.c`'s tolerance class, never token identity.
    - The fidelity cost of q8 against f32 on the real file is measured there, by the KLD scorer, not assumed here.
    - The fast route dequantizes a K head once per query head (three times for each K/V head on the real file).
      Its speed at long context is unmeasured.

- **CUDA's slow kernel-load notice now states only the measured wait instead of claiming an undetected JIT compile** (R6.130).
  - `module_load_noted()` in `src/cuda.c` used a 2-second timer (`plat_slow_note_begin`) to print `"gpu: compiling the GPU kernels for this card and driver; ... later loads take them from the driver's cache"` without checking whether a compile occurred, which fired falsely on a slow cached load under heavy host contention. It now prints `"gpu: loading the GPU kernels is taking longer than 2 s; still waiting on the CUDA driver"` and renames `g_jit_noted` to `g_mod_slow_noted`.
  - POSIX `plat_slow_note_begin()` in `src/compat.c` now waits on `CLOCK_MONOTONIC` (`pthread_condattr_setclock` on Linux/POSIX, `pthread_cond_timedwait_relative_np` on macOS) instead of `CLOCK_REALTIME`, so wall-clock/NTP jumps cannot fire or delay the note.
  - `tests/test_slow_note.c` guards the CUDA slow-note wording against unverified compile or cache claims.

- **`runner derive` and `runner --score` now support RAM-bounded pre-computed reference logits (`--reference logits:MANIFEST.json` and `--score-ref MANIFEST.json`)** (R4.48.8.3).
  - Adds a pure-C streaming reference logits reader and exact full-vocabulary float64 KL scorer (`src/ref_logits.h`, `src/ref_logits.c`) reusing `src/npy.h` and `src/envelope.h`. Scoring streams one float32 logit row at a time (`O(V)` RAM, under 2 MB extra for Inkling 2 Mini) with no Python or torch dependency during `derive`, and computes the exact float64 `log_softmax` KL formula of `compare_full.py`.
  - Accepts pinned `xyntetik.runner.ref-logits.v1` manifests referencing either NumPy `.npy` or headerless `raw-f32` (`*.logits.f32`) float32 `[N, V]` files (dense or sparse via `row_indices`), enforcing path containment, non-symlink regular-file checks, live SHA-256 verification before `--rewrite`, optional corpus SHA-256 verification, window coverage, vocabulary/token/`n_special` parity, and fail-closed non-finite logit rejection.
  - Writes `OUT.gold.json` in `xyntetik.runner.gold-logits.v4` schema so bootstrap CIs, bar verdicts, `--compare`, and `--card-from` work identically, and records manifest/logits SHA-256 digests and `producer_mode` in `OUT.derive.json`. Also adds `--ram-cap` preflight checking in `derive`.
  - Adds `scripts/make-ref-logits.py` with `wrap` (O(1) RAM wrapping of existing pinned `*.logits.f32` / `.npy` dumps), `plan` (explicit `--ram-cap-gib` budgeting without silently falling back to an unvalidated mode), `produce` (`--mode patched` default, `--mode patched-stream` explicit opt-in), and `control` (bit-for-bit parity verification of `patched` vs `patched-stream` on a short read).

- **The 1.22.0 validation round: every validated file re-run with the shipped 1.22.0 binaries** (R4.48.31).
  - The owner's call of 2026-11-26: the roster's marks were each file's last run, back to 1.5.1, and features that first shipped in 1.22.0 showed 1.21.0 because their cells were recorded before the version bump. Every recorded cell runs again with the release assets, checked against the release's SHA256SUMS; the no-schedule policy stands after the round.
  - `windows-x86_64-cuda`: 47 of 47 cells match their pins (CPU and CUDA). `macos-arm64-metal`: 24 of 24 match (23 Metal, 1 CPU). Each file was checked against its row's sha256, and the Train column took each file's own `--info adapter` answer from the same runs.
  - `linux-x86_64-cuda`: the four Inkling 2 Mini cells (UD-Q8_K_XL and UD-Q4_K_XL, CPU and CUDA) match their pins. The CUDA Q8 cell passed on a re-run with a longer server wait: the host's disk read the 22.9 GB file at 8 to 16 MB/s, and the first wait of 1,800 s ran out. The other 89 Linux cells follow in a second pull request, and until then those marks keep their earlier dates.

- **Rewriting an Inkling 2 Mini file keeps its two-level NVFP4 exact, costs a looped block per application, and
  prunes only to one expert count** (R4.48.8.1).
  - Inkling 2 Mini's expert stacks are NVFP4 codes times a UE4M3 scale per 16 values, times a per-expert factor
    (`blk.N.ffn_*_exps.scale`) that the loader applies after the decode. A rewrite that keeps a stack's type copies
    the stack and its factors bit for bit.
  - A rewrite that re-quantizes a stack now folds each expert's factor into the rows in the loader's order,
    `(code * block_scale) * factor`, and does not write that `.scale` tensor. Before, it re-quantized the rows
    without the factor and kept the `.scale`. That file was also correct, since the loader applies a `.scale` to
    any stack type, but `--quant-error` costed rows the file did not hold.
  - `--quant-error` decodes through the same function. Before, it ignored the per-expert factors, so each stack's
    error was off by its factors squared (16 times on a factor of 0.25), and `runner derive` ranked tensors on
    those costs. The report now costs exactly what the rewrite writes.
  - A block inside the loop runs `loop.count` times per token, so `--quant-error` now multiplies its error by
    `loop.count`, read from the file's own keys. Its bytes stay those of the one stored copy. An imatrix already
    held the right weights: its entries are keyed by the stored tensor, so a looped block's means are over all
    its passes.
  - `--prune-experts` now slices `ffn_gate_up_exps.scale` with its stack (`ffn_down_exps.scale` already was) and
    rewrites `inkling2_loop.expert_count` on a uniform plan. Before, the unsliced factor made the file one the
    loader refused.
  - A plan that leaves the layers at different expert counts is refused before writing, naming two layers that
    differ. The Inkling loader reads one `expert_count` and holds every stack to it, so such a file could not load.
  - Tests:
    - `tests/test_inkling2_rewrite.py`, on the generated tiny file. Eight of its tests were red on main; the keep
      test is a guard, green on main too. With factors that are powers of two, a fold shows exactly in the written
      Q8_0 blocks: the codes are the same as the unit-factor file's, and each block's scale is that expert's
      factor times the unit-factor scale, after a prune too.
    - `tests/test_inkling2_requant.c` holds the rewrite's decode to the loader's reference route. 196,608 values
      match, on a file with varied scales and factors that are not powers of two. The other association,
      `code * (block_scale * factor)`, differs on 6,970 of them, so the check can tell the two orders apart.
    - `tests/test_quantize_oom.c` adds an `inkling2_loop` fold, with every allocation failed in turn, and the
      non-uniform refusal.
  - Known limits:
    - Pruning an Inkling file to a different count per layer needs per-layer expert counts in its engine, fit and
      CUDA route. That is a separate item.
    - The CUDA route's expert products take F32, BF16, Q8_0, NVFP4 and IQ3_XXS. A stack re-quantized to another
      type runs its products on the host.
    - An NVFP4 stack (4.5 bits) declines every 4.5-bit target (`q4_0`, `q4_k`, `iq4_nl`) as not smaller; `q3_k`
      and `mxfp4` are smaller.
    - Gemma 4's per-expert `ffn_down_exps.scale` is not folded here, and `--quant-error` does not weight by it. Its
      files are unchanged by this entry.

- **The evidence behind 1.22.0's three Inkling 2 Mini claims is public** (R4.48.12).
  - [`docs/inkling2-claims-evidence/`](docs/inkling2-claims-evidence/README.md) holds the pre-registration with its errata, addenda and interpretation files, the prompts, every statistics output the release notes quote, and the scripts.
  - Every per-prompt record (each engine's answers, the teacher-forced verdicts, the Claim 2 cells, the Claim 3 arms) is the release attachment `inkling2-claims-records-1.22.0.tar.gz`, sha256 `8aa2cfb600fb63cd...`. Only the measurement host's paths and name are redacted, and a manifest maps each original file's sha256 to its published one.

- **The README's Homebrew install trusts the formula first, and the scoop and winget manifests name 1.22.0** (R4.48.30).
  - Homebrew 7.0.16 refuses a formula from a tap outside its own until the user trusts it, so the README's
    `brew install` failed on a current Homebrew. The README now runs `brew trust --formula
    joakimpalm-zen/xyntetik/xyntetik-runner` first. Checked on 1.22.0 as a user would: `runner --version` prints
    `runner 1.22.0`, and the installed binary's sha256 is the release asset's.
  - `scripts/package-manifests.py --write 1.22.0` rewrote the scoop bucket and the winget manifests from the
    release's SHA256SUMS (`runner-windows-x86_64.exe` sha256 `5596516495b652cf...`); `--check` passes.
  - The release checklist's Homebrew step names the trust command and keeps the trust out of the host's own file.
  - The README's "Actively validated models" section and the site's model list point to the validated roster and
    its cadence again. The model-specific OLMo and Inkling paragraphs added there in this release cycle are removed;
    each file's backends, dates and limits live in the roster and the manual.

## v1.22.1 - 2026-12-01

- **Security: an Inkling 2 Mini file with out-of-range header values is refused by name; one such file could crash
  Runner at load** (R4.48.58).
  - In 1.22.0, an `inkling2_loop` GGUF whose header declared a size far out of range could make the load write past
    the end of a fixed-size array and crash, and other out-of-range values were narrowed silently, so such a file
    could load with a nonsensical setting. Every integer the header declares is now range-checked where it is read,
    against a named ceiling far above the published model's, and a value out of range is refused with a sentence
    that names the key. A file whose header is in range loads and runs as before.

## v1.22.0 - 2026-11-26
### Features

- **Inkling 2 Mini runs: two community files admitted at Tier 2, with the engine reading llama.cpp's inkling2_loop GGUF bit for bit the forward it gives on the publisher's checkpoint** (R4.48.6).
  - **The loader:** `src/inkling2_gguf.c` reads the shape from the file's metadata (equal to the reference config, field for field) and serves the reference model's parameter names as float32 in the reference loader's order: an NVFP4 expert is `(E2M1 x UE4M3) x factor`, two float32 multiplies, with the factor read from the file's `.scale` (bit-equal to the publisher's amax / denominator); the static convolutions get their taps reversed back, the relative-position projection is transposed back, the twelve message queries are stacked, the head keeps the unpadded vocabulary. Every tensor is checked at open.
  - **Runner's normal path:** `runner -m FILE` loads it (`src/inkling2_model.c`, the seam between the engine and `model_t`): `--score` and the forwards the engine and server make go to the engine, every prompt split giving the same rows. The 40 sliding layer applications keep their K/V for the window and the batch only (`ink2_cache_init_window`), the same rows bit for bit. `--info fit` reports the engine's own parts (the mapped file, the dense float32 tensors, the cache, the expert cache); `--info adapter` declares that the adapter paths do not cover it yet. The other ggml types a smaller file carries (Q8_0, the K-quants, IQ4) are decoded through Runner's own dequantizer, and a per-expert `.scale` is applied after the decode whatever the stored type, as llama.cpp's graph applies it.
  - **Hardening:** `tests/test_inkling2_hardening.py` writes a tiny but complete inkling2_loop file, which loads and answers, and five damaged copies, each refused with a sentence (tensor data cut short, a `.scale` of the wrong length, a loop key missing, an NVFP4 stack without its `.scale`, an NVFP4 dense tensor). `tests/fuzz/fuzz_inkling_open.c` fuzzes the header and tensor-table checks from a valid seed. The GGUF source now builds the half-float table itself (`f16_init`), which a block type's scales are read through.
  - **The gate:** `tests/test_inkling2_gguf.c` compares every tensor and every expert against the test-side provider on the publisher's safetensors (0 differing elements over 645 tensors and 6,144 experts) and runs three wrong decodes that must fail it (the factor dropped, the taps not reversed, the nibbles swapped). `tests/inkling2_read.c`, the read harness, reproduces step 1's recorded rows (sha256 `cbab5e99...` on the 2,000-id chat read) from the safetensors.
  - **`scripts/gold-logits.py` takes a reference computed elsewhere:** `--gold-rows` and `--gold-ids` give the publisher's float32 rows from another process (here the dequantizing store of the R4.48 reads, because transformers skips the checkpoint's `modelopt` quantizer and a float32 model would need about 105 GB), and `--rows-a`/`--rows-b` give a side as full rows. The ids must begin with the corpus's own tokenization or the run stops; every metric runs through the existing code. `tests/test_gold_logits.py` gains a test in which the in-process reference and the rows path give the same record on a tiny model, and a perturbed gold row changes it.
  - **The two rows:** `inkling-2-mini-ud-q8_k_xl` (unsloth's Mainline_Support `UD-Q8_K_XL`, the publisher's checkpoint bit for bit) and `inkling-2-mini-ud-q4_k_xl` (the same NVFP4 experts, Q8_0 elsewhere), both at `45fd0876`, listing `text` and `tools`. Against the publisher's float32 implementation (gold-logits, 1,991 positions a corpus), the exact file reads 1.3e-06 mean KL and 100% top-1 on chat and 0.0013 and 99.4% on raw text, where llama.cpp on the same file reads 0.0037 and 0.0078; Q4_K_XL reads 0.0042 and 0.0055 on full rows. `scripts/tool-protocol-check.py` passes all three cases buffered and streamed on both files. The validation smoke pins and records both on `linux-x86_64-cuda`, CPU cell. The evidence is `docs/compat-reports/inkling2-mini-reference-2026-11-22/README.md`.
  - **Served on the server's threads:** a server loads each slot with a one-thread pool and swaps the shared pool in afterwards, so the engine, which read its count at bind, ran every served request on one thread; it now takes the count at use. Under ThreadSanitizer two pool races were found and fixed: the count was read outside the pool's lock, and a worker created by a resize could take up the previous loop. The rows do not depend on the thread count, by the pool's own record (`ink2_par_stats`): the exact file's rows are the same at 1, 4 and 16 threads and served at 2 and 13. `tests/test_inkling2_threads.c` (in `make test`, and under ThreadSanitizer in the CI race lane) holds it on the tiny file.

- **Inkling 2 Mini CPU-default decision and its limits** (R4.48.24).
  - Run 3 at `7bf8b64d` passes the pre-registered fresh-read bar and the fast CPU route is the release default; `RUNNER_INKLING2_ROUTE=reference` retains the reference route. Chat mean KL is 3.311354e-05 against reference 3.311425e-05, margin-qualified 1707/1707 on both; raw is 2.438582e-12 against 1.116652e-11, 1659/1659 on both. Each is below twice reference and both 8-bit activation controls fail as required. The fast rows are byte-identical at 1, 4 and 16 threads.
  - **Shipped fast route, separate R4.48.24 rule (3):** fast 99/100 versus Runner reference 98/100 is a statistical tie: paired counts 98 both, one fast-only, zero reference-only and one neither; difference +1 percentage point, Newcombe 95% [-3.18, +5.78], McNemar p 1.0. It is not evidence that fast is better. Run 3's load range was 21.43 to 71.59; engines ran in blocks, not interleaved repetitions. The accepted run met every start residency gate.
  - The earlier R4.48.19 envelope failed on both reads, as the reference route's would; that verdict stands. Runs 1 and 2 under the new bar failed chat; scalar SwiGLU made run 3 pass. The final rebase at `1fb25712` reproduced the four fast rows and 100 answers' deterministic fields, with decode 0.986x llama.cpp. [The file, reference setup, figures and limitations](docs/inkling2-cpu-default.md).

- **Inkling 2 Mini: fast CPU route, SIMD NVFP4/BF16/Q8_0 kernels, decode barrier fusion, and house `tpool` dispatch** (R4.48.20).
  - **Weights in place on the fast CPU route:** projections, the head, the embedding, and expert stacks are read directly from their stored GGUF formats (NVFP4, BF16, Q8_0, F32) and decoded in registers rather than materialized as float32 matrices or an expert cache (`--info fit` drops from 32.17 GiB on the reference route to 22.21 GiB on the exact file at 8K context). Norms, taps, queries, scales, and router weights remain small float32 decodes, and the reference route is unchanged.
  - **SIMD kernels and wide-batch prefill:** adds NVFP4, BF16, and Q8_0 single-column and multi-column dots (`vec_dot`, `vec_dot_multi`) on NEON, AVX2+FMA, and AVX-512, SIMD BF16 `dequant_row`, and exact wide-batch prefill tiles (`vec_dot_exact_tile`) with explicit `fmaf` tails, keeping batch-width (`-b 1`, `-b 8`, `-b 64`, `-b 256`) and thread-count invariance on the fast route (on arm64, `test-dot-route` measures `0.46x` per-column loop time for 7-column NVFP4 `vec_dot_multi` and `0.68x` for 64-column NVFP4 exact tile against multi-8). Also vectorizes the fast-route attention core and SwiGLU (`exp`/`tanh`) and batches message-gate projections across tokens.
  - **Dispatch, decode fusion, and memory:** moves `ink2_par` from a process-global condvar pool onto the house spin-wait `tpool` (`m->tp`) with thread-local pool binding and nested-worker serialization so concurrent server slots overlap inside `ink2_par` without serializing; fuses decode barriers and batches `T=1` active experts (`201 -> 89` barriers per decoded token on the 4-layer tiny fixture, with `RUNNER_INK2_DECODE_FUSE=0` as a kill switch); raises default prefill chunk size to `256` with lazy logits-row allocation (`--score` / `RUNNER_INKLING2_ROWS` only) and last-row-only prefill head; and prints `model_inkling2_threads` on the CLI load line instead of `0`.
  - **Gates:** adds `tests/test_inkling2_fast.c`, `tests/test_inkling2_fast.py`, `tests/test_nvfp4_dot.c`, `tests/test_dot_route.c` NVFP4/tile ratios, `tests/test_inkling2_threads.c` concurrent 4T/2T overlap and nested-worker checks, `tests/test_inkling2_grad.c` fast-route backward refusal, and `Makefile` `test-gates-core` link checks for external-data Inkling tests.

- **Inkling 2 Mini on CUDA** (R4.48.9).
  - CUDA runs supported stored products, per-expert factors, attention blocks and K/V rings, expert bodies and loop message gates. An eligible plain single-position decode runs all 48 layer applications and the head on the device: only the embedding row and position go up and the logits come back. Adapters use the non-resident path with their attention terms on the host. Server slots share weights and own their histories; a failed device operation refuses the instance's later forwards.
  - The CPU fast route retains main's scalar `ink2_swiglu`; CUDA uses its own `tanhf`/`expf` and reduction orders. The resident step is held byte for byte to non-resident CUDA execution across prefill, decode, chunk transitions and concurrent slots. The rebase preserves caller-sized attention scratch and its error status; a relative-probe allocation failure commits the host K/V chunk, advances `n_past`, leaves output untouched and returns the error, so the next chunk continues.
  - On an sm_120 GPU (a 24 GB MIG slice), the exact Q8_K_XL file at revision `45fd0876`, SHA256 `2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68`, decoded at 23.269 tok/s against 21.308 / 21.307: 1.092x. Prefill was 77.741 against 77.554 / 77.477 tok/s, not lower and equal within noise. All columns used explicitly aligned Inkling objects; shipped flags are unchanged. The earlier unaligned prefill gap was host code layout, not extra device work. This is one file and one aligned measurement build, not a general speed claim.
  - At `1fb25712`, the CUDA suite passed 284 of 284 on Linux sm_120 and Windows sm_120, including Windows STRICT and release-recipe builds. Compute Sanitizer, with a positive control first and filters for `k_ink2_rms_rows`, `k_ink2_msg_norm` and `k_ink2_depth_attn_ix`, reported zero racecheck hazards/errors/warnings and zero synccheck errors; all 284 checks passed under each. This is scoped to those three kernels. [The exact file, speed window, arithmetic and limits](docs/inkling2-cuda.md).
  - On the rebased head `1fb25712`, a CUDA build reading the CPU fast route reproduces R4.48.24 run 3's read: the four fast rows are byte-identical, the 100 run-3 answer captures are equal on their deterministic fields (wall time and the signed receipt excluded), and the 16-thread decode reads 0.986x llama.cpp `56eea9e4`'s (12.05 against 12.217 tok/s), against the 0.5x bar.
  - The file smoke records per-backend environment overrides in each pin's settings and recorded command. Inkling's CUDA bind banner counts only for an explicitly opted-in Inkling row; a CPU fallback cannot become a CUDA pass. Existing backend pins without overrides keep their settings.
  - The Q8_K_XL and Q4_K_XL files each matched their CUDA pin on `linux-x86_64-cuda` at `299cba11`, built with the release recipe and run under `taskset -c 0-15`. Both recorded pass with the Mercury fact found. The generated command names `env RUNNER_INKLING2_CUDA=1`; the marks apply to an sm_120 GPU (a 24 GB MIG slice), not the Windows class. The same runs recorded the engine's LoRA support answer. [The file rows](docs/model-support.md#inkling-2-mini-ud-q8_k_xl).

- **Inkling 2 Mini: LoRA attention SFT training & serving on `inkling2_loop` (R4.48.10), and `enable_thinking: false` / `--think off` effort mapping (R4.48.16)**.
  - **What it adds (R4.48.10):**
    - Serial float32 checkpoint-recompute backward pass (`src/inkling2_bwd.c`, built strict with `-fno-fast-math -ffp-contract=off`), skipping unused logits allocations, retaining attention intermediates (`b_attn_fwd_save`), verifying bit-exact recompute (`memcmp == 0`), and reversing through depth residuals, message gates, top-k sigmoid MoE routers, static/dynamic short convolutions, fixed `log_tau` length scaling, L2 clips, relative bias, sinks, gated `o_proj`, and separate softcapped `lm_head`.
    - Shared-layer adapter serving (`src/inkling2.c`, `src/inkling2_model.c`) and SFT admission (`src/model.c`, `src/dpo.c`, `src/main.c`, `src/inkling2_gguf.c`).
    - CLI thread-count fix on `main`: `model_inkling2_threads` reads `r->n_threads` when `m->tp` is `NULL`, fixing CLI/`--score` forwards ignoring `-t` and running on 1 thread (`tests/test_inkling2_threads.c` case 4).
    - MoE router bounds fix on `main`: `src/inkling2_gguf.c` refuses `expert_used_count` outside `1..expert_count` at open, and both top-k loops (`src/inkling2.c` forward and `src/inkling2_bwd.c` backward) break on `best < 0`, preventing a `chosen[-1]` write when `K > E` (`tests/test_inkling2_hardening.py`).
    - Leak & error fixes: `model_free` (`src/model.c`) frees adapters via `model_lora_free` before `model_inkling2_free` zeroes `m->ink2` (64 leaks / `71,680` B on macOS `leaks --atExit` -> `0` leaks after across 13 OOM sites; Linux CI LSan covers `tests/test_inkling2_train.py` in scheduled/dispatched `suite-sanitized`); all OOM/failure paths in `src/inkling2_bwd.c`, `src/inkling2.c`, and `src/main.c` (`step %d`) emit stderr errors; `lora_parse_tensor` sizes `s_name` to `gguf_tensor.name` (`128` bytes), requires exact `%n` end-of-name match, and refuses truncation/overflow instead of cutting at `95` bytes (`tests/test_inkling2_train.py::test_adapter_long_tensor_name_handling`). That `%n` end-of-name check also fixes a defect on `main` across every family where the serving loader accepted suffixed names such as `...weight.lora_a2` as side `'a'` and let them silently overwrite `lora_a`.
  - **What it adds (R4.48.16):** maps `enable_thinking: false` (without non-null `reasoning_effort`) and `--think off` / `--no-think` to effort `"none"` (`0`, `req_inkling_effort` / `template_inkling_effort_none` in `src/template.c`, `src/server.c`, `src/main.c`) and fixes `J_NULL` in `chat_template_kwargs.reasoning_effort` shadowing top-level effort (`src/template_inkling.h`). Real checkpoint at effort `none` still reasons first (content `0 B`; reasoning `192 B` at 48 tokens, `701 B` at 160), so `"none"` selects least effort, not thinking off.
  - **Gates and verification:**
    - Fixture (`tests/test_inkling2_hardening.py`, 3 passes / `8` apps): components under `0.25` value share were rescaled (`attn_sink_proj` `0.05 -> 0.22`, `loop_*_ctrl_*` `0.05 -> 0.15`, `loop_msg_query` `0.10 -> 0.20`): before -> after value shares are `relative_position_bias` `1.1239 -> 1.1461`, `sink` normaliser (`std(exp_sk)/std(sum_exp_k)`) `0.0622 -> 0.5564`, short convs `0.3954..0.4849`, `pass 1` vs `pass 0` `0.0497/0.0665 -> 0.5826/0.8992`, `pass 2` vs `pass 1` `0.0035/0.0044 -> 0.4703/0.7021`; `relative_position_bias` derivative share is `median 1.1775` / `min 0.9288` (`xq`) and `median 0.7929` / `min 0.6364` (`h`).
    - Parameter & thread gate (`tests/test_inkling2_grad.c`): exact snapshot `memcpy` restore; stiff per-coord FD (`96` coords: `19` floor-assisted, `16` above `floor(h) = 2e-3 * (1e-3 / h)`, worst abs `0.01358`, worst rel `0.3354`) with hard gate `cosine >= 0.9999` (`0.999999`). Fixed-step directional probes (`5e-5f` sign, `2e-4f` Rademacher, `|fd - an| / ||g_block||_1 <= 0.005`) pass on committed `+0`, `+1000003` and scratch `+2000006`, `+3000009` (`max_true = 0.00117`, `0` redraws). All 8 parameter/thread/recompute controls fail cleanly: `thread_order_dep` (breaks 4-thread bit-identity), `drift_ckpt` (app 7), `drop_pass1` (`0.24402`), `drop_pass2` (`0.74174`), `scale_102` (`0.02524`), `drop_router` (`0.03069`), `drop_sink` (`0.02809`), `drop_dynconv` (`0.05459`). Threads `-t 1/2/4` (`memcmp == 0` on loss `120.085634` and `32` grad buffers), `tests/test_inkling2_threads.c`, and `test-inkling2-threads-tsan` pass; `12` C and `13` Py OOM sites fail with stderr errors.
    - Isolated `relative_position_bias` branch probe (`ink2_set_rel_probe`, inert unless `RUNNER_TEST_INK2_REL_PROBE` set; app-0 sweep `{1e-4..1e-2} x rms` froze `3e-3f` sign [`0.000014`] and `1e-2f` rand [`0.000024`]): all `8` apps pass (`max_true = 0.00153 <= 0.005`); `c1` (`drop_relbias`, `1.00000`) and `c2` (`scale_relbias_102`, `0.02155`) FAIL the gate as required; `c3` (`eps=0` bit-equal loss `120.085634`) and `c4` (`eps=0.003` shifted loss `120.094946`) behave as required.
    - End-to-end & non-regression: `tests/test_inkling2_train.py`, `tests/test_inkling2_protocol.py`, `tests/test_lora_grad.c`, `tests/test_lora.py`, `tests/test_moe_lora.py` pass (`53 passed, 1 skipped`); `template-conformance.py` (`37/37`) and `test-template-families` (`43` families) pass.
  - **Gate and fixture history:** The Rademacher step started at `1e-3` (a holdout failed on truncation), and a `2e-4` relative-to-`|g . d|` rule then failed on float32 loss noise, so L1 gradient-norm scaling replaced it. The fixture's sink and loop controller weights were rescaled under the value-share rule (`>= 0.25`) so dropped terms are visible. Because residual paths still masked `relative_position_bias` in parameter-gradient probes on this fixture, the isolated relative-branch probe was added to gate it directly.

- **Read Inkling 2 Mini's tokenizer and render its native chat protocol** (R4.48.13).
  - The GGUF pre-tokenizer name `inkling2` now selects the o200k split and
    ignore-merges rule instead of the unknown-name GPT-2 fallback.
  - The publisher tokenizer differential changes from 21 differences in
    721 fixed strings to zero. A one-merge negative control fails as expected.
  - The native chat renderer matches 35 publisher-template cases byte for
    byte and token for token, including every named effort and numeric levels.
    A changed-byte negative control fails the gate.
  - Zero-capacity rendering does not write through the caller's pointer;
    the capacity sweep now includes zero and Inkling NULL size queries.
  - Additional checks cover structured history and template edge cases.
    Images remain an explicitly refused HTTP capability; unsupported
    structured API adapters refuse Inkling rather than drop fields.
  - Vocabulary differential: zero differences on 197,979 whole-UTF-8 entries,
    with 2,019 partial-UTF-8 pieces explicitly excluded. Disabling
    ignore-merges gives 337 differences. Only declared EOS/EOG IDs stop
    Inkling generation; the padding token no longer ends a turn.
  - Native tool protocol `TP_INKLING2` parses and demultiplexes
    `<|message_model|>[name]<|content_*|>` turns (reasoning, text, tool JSON,
    and parallel calls) across streamed and buffered `/v1/chat/completions`
    responses, with `schema_compile_inkling2_turn` enforcing valid calls and
    `sval_close` closing truncated turns at any boundary to schema-valid JSON.
  - Plain Inkling chat without declared tools (`TP_INKLING_PLAIN`) demuxes
    reasoning and text channels only, never spells `<|content_invoke_tool_json|>`
    or emits `tool_calls`, and reports malformed frames consistently with
    `envelope_error` in both streamed and buffered paths.
  - Unconstrained Inkling chat (`!constrain && !schema && !json_mode`) stops
    generation immediately on participant turn headers (`<|message_user|>`,
    `<|message_system|>`, `<|message_tool|>`) via `req_stop_ids` without
    decoding further tokens or leaking headers into `content` or
    `reasoning_content`, records `ended_at="turn_header"` and `turn_header` in
    `runner_telemetry` and receipt `serve` metadata, and replays identically
    under `--verify` (while leaving `/v1/completions` and `tok_stop_ids` at the
    publisher EOS-only configuration).
  - Reasoning budget (`--reasoning-budget` / `reasoning_max_tokens`) and the
    loop guard (`--loop-guard`) bind single-token control markers
    (`<|content_thinking|>` and `<|end_message|>`) via
    `engine_bind_think_tokens` and close long or repeating deliberation with
    `<|end_message|>` before continuing the answer; models without a
    single-token `<|end_message|>` refuse `reasoning_max_tokens` with HTTP 400.
  - This step completes protocol parsing, grammar closure, and reasoning
    transitions; weights download, GPU runs, and live-model inference remain out
    of scope here.

- **OLMo 2 and OLMo 3 admitted on the publisher's float32 reference** (R4.50.6.1).
  - `olmo2` moves from `architectures_pending` into `--caps`' admitted list. CPU, Metal and CUDA forward paths are
    implemented; LoRA training runs on the CPU. Experts and a non-default YaRN attention factor are refused by name.
  - Two file rows, each with both reads against its publisher's float32 reference, default f16 KV, 2,000 positions:
    - OLMo-2-0425-1B-Instruct-F16: its own Runner mean KL 1.0642e-04, llama.cpp 1.1261e-04; their 95% intervals overlap,
      both at 100% margin-qualified top-1.
    - Olmo-3-7B-Think-Q8_0: Runner mean KL 1.3671e-03, llama.cpp 9.1434e-02, separated intervals;
      margin-qualified top-1 100% and 95.77%, plain top-1 98.55% and 85.25%.
  - OLMo 3's template passes 48 of 48 cases in text and tokens. Its native fields render; modern OpenAI tool requests
    are refused rather than silently dropped. The support rows, manual and site carry the same limits.
  - The six x86 release-recipe pins are committed for linux-x86_64-cuda CPU/CUDA and windows-x86_64-cuda CUDA.
    All eight class/backend clean-rebuild comparisons pass. The roster shows the latest cell per backend:
    CPU/CUDA now name linux-x86_64-cuda, while the earlier successful class runs and all pins remain evidence.
    No unrun file or backend inherits a pass. The unmeasured Q8_0 1B and Q4_K_M 7B siblings are not admitted.
  - The real-file compatibility matrix passed every declared check on both rows: load, tokenizer, cpu_cuda and
    chat. The 7B's cpu_cuda is a margin-qualified pass: 8 of 9 exact, one near tie in the dense band.
    `scripts/compat_matrix.py` now counts that as complete, as the rest of the tree already does.
  - [The record](docs/compat-reports/olmo2-admission-2026-11-24/README.md), with each reference read's records in
    `reference-records/`. They include a llama.cpp read of the 7B with only its YaRN attn_factor set to 1.0:
    2.4031e-03, 38 times lower than on the file as published. Runner stays closer on the published file.
  - The Instruct 1B row follows its own bar and 16/16 token-conformant template. The base 1B row is removed:
    its chat attempt echoed the prompt, and its numerical evidence is disclosed separately, never inherited.
    The 7B Think rerun uses a fixed 3,072-token cap with the same fact/length guards;
    ignored thinking flags are omitted. Failed fact checks report reasoning-channel size without accepting it
    as the answer. No failed run writes a pin or passing record.
  - On macos-arm64-metal, the Instruct F16 CPU and Metal replies each match their own committed pin after a
    clean rebuild, and the tool records both passes. The first CPU attempt timed out under paging; a separate
    retry after RAM was freed passed with the same request and 1,800-second limit. The earlier timeout remains
    disclosed, and no CPU pass is inferred from Metal.

- **olmo2 (OLMo 2 and OLMo 3) runs on the CPU, gated on a generated file; its admission is pending** (R4.50.1).
  - **What it is:** the block the publisher's `modeling_olmo3` runs, with llama.cpp's olmo2 file names
    (`post_attention_norm`, `post_ffw_norm`, the full-width `attn_q_norm` and `attn_k_norm`):
    - RMSNorm after attention and after the MLP only, with no pre-norm;
    - one QK norm over the whole q and k projections before the rotation, not one per head;
    - SwiGLU, no biases, NeoX rotation, an untied head.
    - OLMo 3's sliding window covers 3 of every 4 layers, from `attention.sliding_window_pattern` (one bool a layer;
      the publisher's 3-in-4 when it is absent).
    - YaRN applies to the full layers only. The sliding layers rotate at the global base, unscaled and at magnitude
      1, as the publisher's `rotary_embs["sliding_attention"]` does.
    - A file without the window key is OLMo 2: every layer full.
  - **The gate:** `tests/test_olmo2_cpu.py`, on files `scripts/make-test-olmo2.py` writes: 4 layers, a window of 8,
    YaRN with a mixed correction range. Red first: main refused every olmo2 file (24 of its 31 tests failed; the 7
    llama calibration tests passed).
    - The anchor is `tests/olmo2_reference.py`, the publisher's equations in float64 numpy. The runner's logprobs,
      159 positions by 256 ids, sit within 2x the script's own float32 rounding of it on every route:
      - the default route at 1 and 4 threads, and the batched route at `-b` 1, 8 and 64;
      - OLMo 3: worst 3.049e-6 against a bound of 5.917e-6;
      - OLMo 2: worst 2.785e-6 against 5.772e-6;
      - the plain llama fixture: 1.508e-6 against 4.380e-6, the check that the rule passes an admitted family.
    - Four wrong ports read 0.85 to 3.31 from the runner, over 1e5 times the bound:
      - each head's QK norm on its own;
      - the sliding layers on YaRN;
      - a pre-norm kept;
      - the window off.
    - The thread count changes no bit, and `-b 1` is the decode route.
    - `-b 8` and `-b 64` agree before `-b 8`'s last chunk. That chunk differs on a plain llama file on main too.
    - The default pattern equals the array's.
    - The llama fixture's bits are unchanged from main.
  - CI installs numpy for the reference (`tests/ci/requirements.txt`).
  - The gate's tolerance was first set at twice the llama fixture's distance (3.016e-6). It was replaced after
    data, when olmo2's batched route read 3.049e-6 against it. Llama's distance is not olmo2's float32 tolerance:
    the same rounding moves olmo2's equations about twice as far.

- **olmo2 (OLMo 2 and OLMo 3) runs on the Metal backend** (R4.50.4).
  - **Host Metal wiring (`src/metal.m`):**
    - `metal_upload_layers` allows absent pre-norms (`LC_IF_PRESENT`) when `post_norm_only` is set (keeping `LC_REQUIRED` for pre-norm and Gemma sandwich-norm models) and uploads full projection widths (`l_q_dim` / `l_kv_dim`) for `qn` / `kn` when `qk_norm_full` is set.
    - `metal_enc_attn_in`, `metal_enc_ffn`, and `gpu_batch_decode` skip pre-norm dispatches when `nil`, read `g->x` (stride `n_embd`) directly into Q/K/V and SwiGLU projections, and dispatch in-place `enc_rmsnorm_n` over `q_dim_l` / `kv_dim_l` instead of per-head `enc_qknorm_n`.
    - `metal_front_pipe` refuses `!g->attn_norm[l]` and `qk_norm_full`; `f2a` and `f2b` guard on `g->ffn_norm[l]` and `g->attn_norm[l + 1]`; F1 decode fusion (`k_rope_store`) stays active.
  - **The gate (`make test-metal-olmo2`, wired into `test-metal`):**
    - Red first on `50f21096`: Metal refused `olmo2` via `cpu_only` and `test-gpu-identity` skipped.
    - Green on `scripts/make-test-olmo2.py` fixtures (OLMo 3 default, `--gqa`, `--plain`): `GPU_ID_LIMIT=1e-5 test-gpu-identity` (prefill+decode, decode-only `n_batch=1`, partial `-ngl 2`; measured residues `7.16e-6`, `8.35e-7`, `1.78e-6` of range), F1 decode fusion byte-identity (`RUNNER_METAL_FUSE=0` vs default), quantized Q8_0 `RUNNER_METAL_FRONT=all` refusal guard, `test-batch-identity`, and `test-spec-identity`.
  - No new Metal shader kernels are added: existing `k_rmsnorm`, `k_rope` / `k_rope_store`, `k_silu_mul`, and SWA attention kernels cover every `olmo2` op.

- **olmo2 (OLMo 2 and OLMo 3) runs on CUDA** (R4.50.5).
  - **What it is:** no new kernel, only host wiring in `src/cuda.c`:
    - a block without a pre-norm hands its branch the residual itself: a column copy into the branch's input, in
      the prompt's tile and in the microbatch's decode;
    - the QK norm runs one group over the whole q and k projections, `k_qknorm` over q_dim and kv_dim as a single
      head, with its weights uploaded at those widths;
    - the post-norms, the sliding window on 3 of every 4 layers and YaRN on the full layers ran already.
    - `src/arch.h`: with Metal's R4.50.4, olmo2 carries no CPU-only field at all: both GPU backends run it.
  - **The real file:** on the same chat, the CUDA route against the CPU's, full-vocab logits:
    - f16 KV: top-1 354 of 354, KL mean 4.4e-8 (max 4.0e-7), the worst position's largest logit difference
      1.9e-4 of its range;
    - q8 KV: top-1 354 of 354, KL mean 3.0e-5;
    - 8 of 16 layers on the device reads the same.
  - **The gate:** `make test-cuda-olmo2`, a step of `scripts/cuda-gate.sh`, on `scripts/make-test-olmo2.py`'s five
    fixtures (OLMo 3, OLMo 2 with `--plain`, `--gqa`, and 32-wide heads with `--head-dim 32`, with and without
    `--gqa`), 51 arms:
    - `test-gpu-identity` at `GPU_ID_LIMIT=1e-5`: prefill batch 32 and 1, and 2 of 4 layers on the device.
      Measured 1.9e-6 to 7.9e-6 of range, the f16 KV rows' rounding (Metal measured 7.16e-6 on the same OLMo 3
      fixture).
    - With f32 KV rows in both arms (`GPU_ID_KV=f32`, new) the residue is 6.9e-8 to 8.4e-8, held to 1e-6.
    - The compact KV caches where they engage, at prefill batch 32, 7 and 1. q8 and k8v4 need a head width
      that is a multiple of 32; fp4, of 16.
      - An arm whose cache did not engage fails: gpu-identity now checks that the load took the cache, and a
        `keeping f16` note fails the gate. Red first: the head-16 q8 and k8v4 arms this gate ran before had
        kept f16, and they fail it.
      - Five arms hold 1e-5, measured near 5e-8: h32 k8v4, h32-gqa with q8, k8v4 and fp4, and OLMo 3 fp4.
      - Two hold the house's compact-cache bound of 1e-3: h32 q8 and gqa fp4. On these toys a compact cache turns
        the CPU arm's own reassociation into whole code steps. At `MV_SMALL_BATCH` (8) columns or more its
        products take the f32 tile, below it the native dot, and its own logits move between the two by 6.25e-5
        and 3.19e-5 of range. The device is byte-identical at every width.
      - Those two arms are not vacuous: the QK norm taken per head fails them at 0.0588 and 0.0792, and the K
        norm dropped at 0.107.
    - `test-batch-identity` (the microbatch, byte for byte) and `test-spec-identity` (the verify rows).
    - Red first: on main the load ran olmo2 on the CPU and said why, and the gate failed on its first fixture.
    - Six mutants of the wiring each fail it, the smallest at 2.47e-3 of range, 247x the bound:
      - the QK norm taken per head;
      - the K norm dropped;
      - the attention input normed with the post-attention norm;
      - the sliding window dropped;
      - the sliding layers rotated with the full layers' YaRN table, or given their YaRN magnitude.

- **olmo2's Q8_0 prefill takes CUDA tensor cores by default** (R4.50.9).
  - The real Olmo-3-7B-Think Q8_0 file passes both gates: `test-tc-tol` reads 0.004% of logit range and
    0 / 64 flips; against the publisher's float32 reference over 2,000 positions, forced TC reads mean KL
    1.3625e-03 versus 1.3717e-03 off (0.9933x), Wilcoxon p 0.103, McNemar p 1.0.
    Plain top-1 is 98.50% versus 98.55%; margin-qualified top-1 stays 100%.
  - The measured speed bar passes on five interleaved rounds of one clean STRICT db58bb2b binary:
    prefill at 512 / 2048 is 7.31x / 5.30x the opt-out on OLMo-2-0425-1B-Instruct Q8_0,
    and 9.07x / 6.80x on Olmo-3-7B-Think Q8_0. Median decode is 0.996x and 1.001x, above the
    predeclared 0.98x floor. The evidence includes every median and min-max range.
  - The host policy check fails before promotion and passes after it. The CUDA gate checks the default Q8_0
    route and its dispatch counter, the opt-out, and an unmeasured type staying off.
  - `RUNNER_CUDA_TC=0` keeps the scalar route. [The evidence](docs/tc-promotion-evidence.md#olmo2-q8_0-r4509-2026-11-24).

- **LoRA training on olmo2 (OLMo 2 and OLMo 3), on the CPU** (R4.50.3).
  - **What it is:** the trainer's own copy of the forward recomputes and differentiates the olmo2 block as the
    serving forward runs it:
    - the attention and the MLP read the residual itself, so the input gradients pass straight through where the
      pre-norms' adjoints were;
    - the post-norms' adjoints sit on each branch output before the residual add;
    - the QK norm's adjoint is one group over the whole q and k projections.
    - The sliding window and YaRN on the full layers need nothing new in the backward.
  - **The gates:**
    - `test-lora-grad` on both fixtures, every adapter slot, with f32 KV rows:
      - 168 of 168 coordinates resolved;
      - cosine 1.000000;
      - the whole-adapter directional derivative within 0.03%;
      - each slot's within 2e-5.
    - Its live control takes the QK norm's adjoint per head while the forward stays full width (a TEST-ONLY model
      field only the gate sets). That moves the q and k slots' directional derivatives by 9.7% and 3.1% (OLMo 3)
      and 10.2% and 4.6% (OLMo 2), past the 2% the gate holds the real gradient to, and the gate asserts it fails.
    - `tests/test_train.py`:
      - the adapter is byte-deterministic;
      - the batched taped forward trains the solo bytes;
      - `-t 1` and `-t 3` train the same bytes;
      - the loss falls in 30 steps, and the adapter, served through `--lora`, scores the text better than the base.
    - `tests/test_rollout_identity.py`: the trainer's taped forward scores a served rollout's tokens with the
      server's own logprobs, byte for byte.
    - `tests/test_olmo2_cpu.py`:
      - a zero adapter serves the base byte for byte;
      - an adapter on all seven projections serves within 5e-4 of the merged weights, and moves the score.
  - Red first: the R4.50.1 build refused olmo2 training by name, and 11 of these tests failed there.
  - Its gradient gate runs with f32 KV rows. With f16 rows, the norms on every branch output amplify the rows'
    rounding into the loss: a third of the per-coordinate differences went unresolved, against none with f32
    rows.

- **OLMo 3's chat template, rendered exactly** (R4.50.2).
  - **What it is:** a new `olmo3` template (`--chat-template olmo3`), detected from allenai/Olmo-3-7B-Think's own
    template. It is keyed on the native fields, the `environment` role and the publisher's default system turn.
    It writes every branch of that template:
    - the default system turn when no message is a system message;
    - a system turn's `<functions>` suffix, or the "no functions" sentence;
    - a user turn's `<functions>` line;
    - an assistant turn's `<function_calls>` block;
    - the eos token ending a last assistant turn;
    - `environment` turns;
    - a generation prompt that opens the thought (`<|im_start|>assistant\n<think>`).
    - A request declares functions as a string in `messages[].functions`, replays a call as a string in
      `messages[].function_calls` (the turn's content may then be null), and returns its result as an
      `environment` turn. A non-string value is refused.
  - **Evidence:**
    - `scripts/template-conformance.py` gains the `olmo3` family (the publisher's `chat_template.jinja`, revision
      d97e442d) and `olmo3-gguf` (the Hub GGUF's `tokenizer.chat_template`, the same bytes): 24 of 24 cases each,
      byte for byte and token for token. Under the `chatml-think` rendering Runner chose for this template before,
      all 22 cases it compared differed.
    - The tokenizer matches transformers' on 721 of 721 corpus strings and on all 99,474 whole vocabulary entries
      (`tests/compatibility/tokenizer-references/olmo-3-7b-think.tokenizer-json.json`).
    - Offline, `tests/test_template.c` pins the branches.
    - `tests/test_olmo3_template.py` holds the refusals and the native fields on a served file.

- **OLMo 2 Instruct's chat template, rendered exactly** (R4.50.10).
  - **What it is:** a new `olmo2` template (`--chat-template olmo2`), detected from
    allenai/OLMo-2-0425-1B-Instruct's own template. Runner took it for zephyr before, which ends every turn with a
    literal `</s>` and writes no BOS. It writes every branch of the publisher's template:
    - the BOS once;
    - a system or user turn ending with a newline;
    - an assistant turn ending with the end-of-text token, then a newline unless it is the last message;
    - the generation prompt after the last message.
  - **Evidence:**
    - `scripts/template-conformance.py` gains the `olmo2` family (the publisher's template, revision 48d788ec, the
      same bytes as its GGUF's): 16 of 16 cases byte for byte and token for token. Under the zephyr rendering, all 16
      differed.
    - Its tokenizer is OLMo 3's, byte for byte (vocabulary, merges, pre-tokenizer and added tokens), which
      `tests/compatibility/tokenizer-references/olmo-3-7b-think.tokenizer-json.json` already holds against
      transformers.
    - `tests/test_template.c` pins the branches offline.
    - `tests/test_olmo2_template.py` holds on served files:
      - the refusals;
      - the BOS once with `add_bos_token` set. Before the guard, the prompt opened with two;
      - a raw prompt's BOS as before;
      - the template on a file with another EOS staying zephyr (it read olmo2 before the guard).
    - On the publisher file's own metadata (its header, no weights), through the marked render the chat surfaces
      use: detection is olmo2, and the chat prompt opens with one BOS whether `add_bos_token` is off (the
      publisher's) or forced on.

- **Tulu 3's chat template, rendered exactly** (R4.50.11).
  - **What it is:**
    - Tulu 3's template is in allenai/Llama-3.1-Tulu-3 8B, 70B and 405B. allenai/OLMo-2-0325-32B-Instruct ships it
      byte for byte.
    - It is OLMo 2 Instruct's template without the BOS. Runner read it as zephyr before, which ends every turn with
      a literal `</s>`.
    - It now writes every branch of the publisher's template:
      - no BOS (the tokenizer's, where it adds one: Tulu 3's does, OLMo 2's does not);
      - a newline after a system or user turn;
      - the file's end token after an assistant turn, then a newline unless it is the last message;
      - the generation prompt after the last message.
    - `olmo2` shares the rendering after its BOS, and its cases are unchanged.
  - **Evidence:**
    - `scripts/template-conformance.py` gains two families, pinned to the publishers' templates:
      - `tulu3`: allenai/Llama-3.1-Tulu-3-8B at 66694379;
      - `tulu3-olmo2`: allenai/OLMo-2-0325-32B-Instruct at 6be039a1.
    - Each passes 16 of 16 cases byte for byte and token for token. Under the zephyr rendering, all 32 differed.
    - `tests/test_template.c` pins the branches offline.
    - `tests/test_tulu3_template.py` holds on served files:
      - detection by the file's EOS;
      - the file's own end token closing an assistant turn;
      - the BOS once;
      - the refusals.

- **A recurrent model pins a named context on CUDA too; on the Metal backend it is still refused** (R4.48.22).
  - **What was refused:** `POST /v1/runner/contexts` and a context import refused a recurrent model on a device
    (qwen35 and qwen4exp, granite hybrid, nemotron-H on CUDA). The refusal dated from 2026-10-02, when the prefix
    cache could not fork a device-resident recurrent state. Since R4.26.7 the automatic prefix cache forks one: the
    recurrent blob save pulls the device layers' state through the host buffers and the load pushes it back. So a pin
    refused what the automatic cache already served. On CUDA the pin and the import now take the same path. The refusal
    messages name the one recurrent case left, a recurrent model on the Metal backend, with the `--gpu off` advice; the
    ring and tied-V cases keep their own sentence.
  - **The gate:** `tests/test_recurrent_device_contexts.py` (a CUDA or Metal device; it skips elsewhere), every
    server's log showing the device and `RUNNER_GPU_FALLBACK=fail` refusing a fall to the CPU.
    - On the Metal backend, for every recurrent family that runs there (qwen35, granite hybrid, nemotron-H, and lfm2
      as its `--wide` fixture quantized to Q4_K): the automatic tier forks on the device; the pin is refused with
      `409` naming the Metal backend; a snapshot pinned on the CPU and imported on Metal is refused the same way.
      qwen4exp runs on the CPU under Metal (its load line is held) and skips there. Red first: on the lift alone the
      four Metal pins succeeded (`200`).
    - On CUDA it holds qwen35, qwen4exp, granite hybrid and nemotron-H:
      - the automatic tier forks a prompt's prefix on the device (no test held it before);
      - a pinned context's answer is the automatic fork's bit for bit, and a cold prefill's text with its logprobs to
        1e-5;
      - the context exported to a snapshot file and imported into a new process answers as the pin did.
  - **Found on the way:** qwen4exp's import differs from its pin by up to 1.0e-4 in its logprobs (the same text), on
    the CPU as on CUDA. With the test fixture's PLE n-gram block zeroed the import is the pin's bit for bit, so the
    PLE state a new process restores is not quite the pin's. The gate holds qwen4exp's import to its text and 1e-3;
    the other three families' imports are bit for bit.

- **A recurrent model pins a named context on the Metal backend too: the pin prefills as a completion does**
  (R4.48.22.2).
  - **The cause:** the pin prefilled its prompt as one batch. A completion on a recurrent model prefills all but the
    last prompt token, then that token alone, and the automatic prefix cache forks that fold. The CPU and a default
    CUDA build give the same bits either way. A T3 build on CUDA did not (qwen4exp, `4.8e-7` in logprobs), and the
    Metal backend did not: there prefill chunks of 4 or more take the tiled GEMM, and a pin answered differently from
    the automatic fork (nemotron-H by up to `4.7e-7` in logprobs, lfm2 more), so R4.48.22 refused it on Metal.
  - **The fix:** one helper, `engine_feed_prompt`, builds the recurrent prompt prefill for a completion and for a pin
    (both of the pin's entry points). So a pin's state is the automatic prefix cache's on every backend and build, by
    construction: the T3 CUDA build and the Metal backend included. R4.48.22's Metal refusal is lifted, and the refusal messages are the ring and tied-V ones again. No
    shader changes.
  - **The gate:** `tests/test_recurrent_device_contexts.py` on the Metal backend, for qwen35, granite hybrid,
    nemotron-H and lfm2 (its `--wide` fixture quantized to Q4_K):
    - the automatic prefix cache forks on the device;
    - a pinned context's answer is the automatic fork's bit for bit;
    - a cold prefill's text is equal (the first gate of the house's prefill-GEMM class, `tests/test_tc_tol.c`, which
      holds teacher-forced logits this test does not observe). Its logprobs are within 2x the worst gap measured over
      5 repeated runs (all equal), per weight type: `1.334e-5` on F32 weights, `6.98e-3` on lfm2's Q4_K;
    - an export and an import into a new process give the pin's bits;
    - the `messages` entry point too: a chat prefix pinned by messages, then a chat request naming it, answers as the
      automatic fork of the same tokens bit for bit, with the cold prefill's text equal, on the device and on the CPU
      (where the cold logprobs are the pin's bit for bit). With the pin's prefill reverted to one batch, the Metal case
      fails for qwen35, nemotron-H and lfm2.
    - Red first: without the helper, nemotron-H and lfm2 failed "pin equals the automatic fork" on Metal.
    - On the CPU the helper changes no byte. A pin's snapshot `.kv` and a request naming it are identical to the
      previous build's for qwen35, qwen4exp, granite hybrid, nemotron-H, lfm2 and an attention-only model.

- **A recurrent model's prefix fork finds a used pin and a re-asked prompt again** (R4.48.22.4).
  - **The gain:**
    - A pinned context, used once and then after an unrelated prompt, is served again (it was `409
      context_unavailable`).
    - The automatic tier's re-ask of a prompt after an unrelated one forks the earlier prompt's entry: 162 tokens
      cached on the test fixture, where it prefilled cold.
  - **What was wrong:** two things in the shared prefix tier, on qwen35 and qwen4exp alike (CPU and CUDA, default and
    T3 builds).
    - The pick took the entry with the longest common prefix over all entries. A recurrent model forks only an
      entry the prompt holds whole, so when that entry was the previous request's own prompt (published whole, and
      shared in part), the hit was declined and no other entry was tried, though the pin still matched whole.
    - Publishing a prompt dropped the unpinned entry it strictly extends, which a recurrent model can never fork
      again at that length.
  - **The fix:** for a recurrent model the candidates are the entries the prompt holds whole, and the longest of them
    is forked. A recurrent model's strict extension is stored beside the shorter entry.
  - **The gate:** `tests/test_recurrent_prefix_pick.py`, on qwen4exp and qwen35, on the CPU and on CUDA (in
    `test-cuda-gated`).
    - The named sequence: pin P, a request naming it, an unrelated prompt, the request again (the same question,
      and a question sharing words with the first).
    - The automatic tier: P, P + Q, an unrelated prompt, P + Q.
    - Each fork caches the pin's or P's tokens. On the CPU its tokens and logprobs equal the cold prefill of the same
      prompt bit for bit; on CUDA it equals the first use and the cold prefill's text.
    - Red first: all 8 of those cases failed before the fix (`409`, and 0 tokens cached).
    - A 14-turn qwen4exp conversation under a 1 MB prefix budget:
      - the total stays within the budget after every turn and some turns are evicted;
      - each turn forks the previous turn whole;
      - the newest turn's entry and the pin survive, and the oldest turn is the one evicted.
    - Unchanged, and held:
      - a recurrent continuation still forks its longer whole entry;
      - the dense fixture's cached counts are as before, each the longest share there is;
      - a dense conversation keeps one entry beside the pin.

- **Keep a shorter recurrent prefix when its longer entry was stored first** (R4.48.22.4.1).
  - **The fix:** a longer KV snapshot can serve a shorter prefix, but its recurrent fold belongs only to its own
    end. Publishing P after P + Q therefore keeps P's own state, so a later P + Q2 can fork P instead of prefilling
    cold after the live slot has moved elsewhere.
  - **The gate:** recurrent qwen35 and qwen4exp fixtures exercise that publication order and compare the forked
    answer with cold prefill. The dense control retains its cached counts and one covering entry. Descending
    recurrent prefixes fill a 1 MiB budget while preserving the pin, and the existing ascending budget test holds.
  - README impact: none; no flag, API or documented cache policy changes. The extra retained entry is the cost of
    keeping the recurrent fork point, not a new model admission or a speed claim.

- Context-overflow refusals name both token counts (R19.16.1):
  - HTTP 400 `context_length_exceeded` errors on `/v1/completions`, `/v1/chat/completions`, `/v1/messages`, and `/v1/responses` now state `"prompt does not fit the context window with room to generate (<N> tokens; the context holds <C>)"` while keeping the existing error `code` and `param` unchanged; `/v1/embeddings` (when `n > n_ctx`) and `/v1/rerank` (`/v1/decide`) include the same counts on their context-overflow 400s.
  - Importing a KV snapshot longer than this server's context window now returns HTTP 409 `snapshot_model_mismatch` naming both lengths instead of `snapshot_corrupt`; a snapshot of exactly the context's length (leaving no room to continue) was accepted before and is now refused with the same `409 snapshot_model_mismatch`.

- **JSON objects and tool arguments accept declared keys in any order** (R4.48.23).
  - **Root cause:** Many chat templates (including publisher references) render tool parameter properties in sorted or model-preferred order rather than JSON declaration order, so enforcing strict declaration order inside `SN_OBJ` forced or rejected valid reordered tool calls and `json_schema` objects.
  - Closed fixed-property `SN_OBJ` schemas (`response_format` `json_schema` and JSON tool arguments) now accept any unseen declared property in any order, track seen keys in a 64-bit mask stored in `sframe.num_abs` (leaving `sizeof(sval)` unchanged), emit missing required keys in declaration order on forced close, and still refuse duplicates, unknown keys, and early closes missing required fields. Discriminated unions and tool-union wrappers keep the discriminator before branch-conditional properties (`SN_COND`).
  - `RUNNER_SCHEMA_ORDERED=1` restores strict declaration key order at schema compile time (in the capability inventory).

- **Include `response_format` `json_schema` instructions in `TMPL_MUSE` system messages on `/v1/chat/completions` and `/v1/responses`** (R6.110).
  - **Cause (`src/template.c`, `src/server.c`, `src/api_responses.c`):** Upstream `meta-models/Muse-Glimmer-30B` (`1297fd7d`) added `render_response_format()` to both system-message paths (absent system and caller system), appending `\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ` followed by `tojson` serialization of the schema when `response_format.type == "json_schema"`. Runner constrained the output grammar in `src/completion.c` without passing `response_format` / `text.format` to `render_muse`, and the conformance matrix never tested `response_format`.
  - **Fix (`src/template.c`, `src/template.h`, `src/api.h`, `src/server.c`, `src/api_responses.c`):** Added `render_messages_state_rf` and `render_prompt_state_rf_alloc` (preserving existing callers untouched with `NULL`), forwarded `request_schema(req)` from `handle_chat` and `final_schema` (`responses_schema`) from `handle_responses` (including KV preamble/generation-prompt boundary checks), and emitted the schema instruction via `jv_dump_tojson` (matching the reference renderer's key-order preservation, non-ASCII passthrough, `< > & '` unescaped formatting, and `, ` / `: ` separators) in both Muse system paths ahead of tool definitions and `# Valid recipients:`.
  - **Conformance & tests (`scripts/template-conformance.py`, `scripts/template-conformance-render.c`, `tests/test_template.c`, `tests/test_tool_attribution.c`):** Added `response_format` conformance matrix cases (`rf-json-schema-default-system`, `rf-json-schema-caller-system`, `rf-json-schema-caller-system-reasoning`, `tool-rf-json-schema`, `rf-json-object`, `rf-text`) covering unsorted keys, UTF-8, `< > & '`, and nested arrays (observed failing with `4 NEW-DRIFT` before the fix and clean across all 27 Muse cases after), wired `request_schema` into `template-conformance-render.c`, and added unit tests in `tests/test_template.c` (`test_muse_response_format`) and `tests/test_tool_attribution.c` (`test_muse_response_format_both_surfaces`).

- **A split GGUF set refuses a part from another set, and goes by the set's name** (R19.17.1).
  - **The defect:** a part from another quant of the same model, split the same way, agrees on every split key. It was
    accepted without a word, and a mixed model ran. Now a part that states a key the first part states too, and
    contradicts it, is refused by name before the model binds: `general.file_type` first, then every other key both
    state (the quantization version, the architecture's hyperparameters, the tokenizer), compared by their stored
    bits. For example: `split GGUF part 2/3 is from another set: general.file_type 2 against 7 in part 1: <path>`.
    Two arrays of one length name the element where they part: `tokenizer.ggml.tokens, an array of 259, differs
    from part 1's at element 3`.
  - **The naming:** a split set went by the name of whichever part opened it, so one model had another id per entry
    part. Every surface that names the model now names the first part's file, the name the other parts are derived
    from, whichever part opens it:
    - `/v1/models`' id and the capabilities' `resident`;
    - the discovery record the tray reads;
    - `--score`'s `score_route.model` and `--info doctor`'s `model` (the file, and the whole set's bytes);
    - `--bench-json`'s `model` and `--decide`'s `model`;
    - the load line, which names the first part and ends `| a split set of N parts`. Whether the line says so is the
      set's `split.count`, not the number of mapped files: an `--mtp-file` companion maps a second file, and a single
      file with one said `a split set of 2 parts`.
    A single file's names are as they were.
  - **One file beside its digest:** `/v1/runner/provenance`'s `model` names the part the server was started from,
    with that part's path, size and sha256, as the receipts do. So the receipts and provenance name the same file
    with the same digest, and `expect_resident`'s `model_sha256` keeps meaning one file's digest. A digest of the
    whole set, which would verify every part, is not built here.
  - **Cost:** the set's name and bytes read the entry part's header once. Each part's path comes from the file
    name and its size from the file system; before, every part's path re-read the entry part's header.
  - **The gate:** `tests/test_split_gguf.py`, red first on main (18840c63):
    - a full-metadata part from the Q4_0 set in the Q8_0 set's place is refused by name from every entry part;
    - a sparse cross-quant part is accepted (the limit, held);
    - the set's id, capabilities, `score_route.model` and load line are equal from every part;
    - a single file keeps its own name.
  - **The second gate** (after a second read), red first on f4d344d8:
    - a full-metadata part that contradicts one key of each stored kind is refused by name: an integer, a float, a
      boolean, a string, a string array, a float array and an integer array. The F32 fixture carries no
      `general.file_type`, so only the loop over every key can refuse them: with that loop disabled, all 7 fail.
    - from every part, the load line names the first part, and the discovery record, `--info doctor`,
      `--bench-json` and `--decide` name the set, while provenance names the entry part with its own digest;
    - a single file with an `--mtp-file` companion is not called a split set.

- **Training replay preserves explicit `-s N` seeds (`runner attest replay`)** (R17.10): fixes `cli_prepare_replay_train` (`src/main.c`) so the record's seed is also copied to `o->smp.rng` on replay and unlearn paths before `cli_resolve_inputs` reads `o->smp.rng` back into `o->seed`. Any training record made with `-s N` (`N != 0`) since training replay existed was replayed with seed `0` and failed with `MISMATCH adapter.sha256`; such records now replay `VERIFIED` (`tests/test_train_replay.py::test_replay_preserves_nonzero_train_seed`).

### Measured claims (Inkling 2 Mini)

- **Inkling 2 Mini release Claim 1: pre-registered results first, erratum beside, Unsloth additional** (R4.48.12).
  - Pre-registered Runner-versus-llama.cpp difference +0.200, Newcombe 95% [+0.049, +0.339], exact McNemar p 0.0135, higher. Runner-versus-Unsloth difference +0.240 [+0.099, +0.369], p 0.0015, higher.
  - **Beside it, erratum 3, decided after the verdicts:** completing the v1 client's missing stop token from the original response fields gives Runner 94/100 [0.875, 0.972], versus unchanged llama.cpp 20/100 and Unsloth 16/100. It does not replace the pre-registered result. The corresponding pairs are +0.740 [+0.626, +0.816], p 2.039e-20, and +0.780 [+0.668, +0.851], p 1.4e-21. No prompt, engine answer, setting or comparator record changes.
  - Unsloth is its published CPU prebuilt b12649-mix-c7059d6, run as published; a source build at the release tag commit could not load Inkling 2 Mini. R4.48.24's 99/100 fast versus 98/100 Runner reference is a separate CPU-default comparison. [The release account](docs/releases/1.22.0/RELEASE-NOTES.md) keeps the results and disclosure distinct.

- **Inkling 2 Mini Claim 2: the sixteen-thread half, provisional information** (R4.48.12).
  - Across measured sixteen-thread cells only, Runner has 20/20 identical targets, Wilson [0.839, 1.000], in two cells; llama.cpp and the additional Unsloth column each have 2/20 [0.028, 0.301] across eight cells. Alone/batched differences are 0/20, 15/20 and 15/20. No Claim 2 pair or combined label is computed for Unsloth.
  - The complete measured timing table keeps each median and IQR beside its load and residency, including the non-default information cells. llama.cpp's co-batching is inferred from the source and the slot log; Runner's scheduler counts gathered slots, not shared matrix products. The pre-registered full-matrix wording is not used.
  - Unsloth is its published CPU prebuilt b12649-mix-c7059d6, run as published; a source build at the release tag commit could not load this model. [The provisional account](docs/releases/1.22.0/RELEASE-NOTES.md) retains the pending thread half and the page-loss disclosure.

- **Inkling 2 Mini Claim 3 final: a pre-registered tie, with Unsloth additional** (R4.48.12).
  - The combined Runner arm is higher than Runner off (24/40 usable, 15/40 loops; difference +0.325 [+0.166, +0.474], p 0.0002441) and llama.cpp off (25/40, 14/40; +0.300 [+0.125, +0.459], p 0.001831). The loop guard fired on 0/40 combined-arm turns; the reasoning budget forced 18/40 closes. Field interpretations were documented after the five Runner/mainline arms existed.
  - Additional Unsloth columns are off 26/40 usable with 14/40 loops and budgeted 37/40 with 2/40 loops. Runner's additional pairs are +0.275 [+0.105, +0.433], p 0.003418, higher versus off; and +0.000 [-0.128, +0.128], p 1, tie versus budgeted. No combined label changes the pre-registered TIE.
  - Unsloth is its published CPU prebuilt b12649-mix-c7059d6, run as published; a source build at the release tag commit could not load this model. [The final account](docs/releases/1.22.0/RELEASE-NOTES.md) reports every arm and the secondary-diagnostic omission.

### Fixes and maintenance

- **Inkling 2 Mini's fast CPU route takes the reference route's scalar SwiGLU again** (R4.48.26).
  - **Why:** the vector SwiGLU moved the real file's expert routing.
    - On R4.48.24's chat read, the fast route failed its bar at the same 10 positions in run 1 and in run 2, run 2
      with R4.48.25's accurate tanh.
    - The vector SwiGLU was within 4 u of the double forms. Routing that picks 8 of 128 experts still turned those
      last-bit differences into another expert set wherever two experts nearly tied.
    - The same build with the scalar SwiGLU read like the reference route: mean KL 3.311354e-05 against the
      reference's 3.311425e-05, all 1,707 margin-qualified positions, the reference's top 10.
  - **What changes:**
    - The fast route's SwiGLU is now the reference route's function, bit for bit.
    - The vector tanh, whose only caller it was, is removed.
  - **The gate:** `tests/test_inkling2_vmath.c` holds the fast route's SwiGLU to the reference route's, byte for byte,
    at Inkling's softcaps and the tiny files'. It failed before this change, on 230 to 450 of 7,056 outputs.

- **Inkling 2 Mini's fast CPU route: an accurate vector tanh, and a gate for each of the route's own vector
  kernels** (R4.48.25).
  - **The bug:**
    - R4.48.20's vector tanh computed (1 - e^-2|x|) / (1 + e^-2|x|) in float32.
    - Near |x| = 1e-3 that subtraction cancels: 246 times float32's unit roundoff (u), against about 1 u for the
      scalar tanh it replaced.
    - Inkling's softcaps divide the gate by 4 and the up branch by 25, so ordinary activations land there, in
      every expert of every layer.
    - On the real file it moved 18 argmaxes of 2,000 on R4.48.24's read, through the routers' near-ties.
    - The end-to-end gate on the tiny files, 1e-4 of the reference route's logits, could not see it.
  - **The fix:**
    - Below 0.625, an odd polynomial.
    - From 0.625 up, 1 - 2 / (e^2|x| + 1), which cannot cancel there.
    - Worst error 2.40 u over every 256th float bit pattern.
    - The new tanh is no slower than the one it replaces: 0.89 ns an element against 0.98, on an arm64 core (one run,
      information only).
  - **The gate:** `tests/test_inkling2_vmath.c`, part of `make test`, holds each vector kernel of the fast route
    against pmath's double forms, with each bound's rule stated in the test:
    - exp: 4 u, over every 256th float bit pattern;
    - tanh: 4 u, over the same sweep;
    - the SwiGLU block at Inkling's softcaps and the tiny files': 20 u;
    - the attention core, fast and reference: the first-order worst case of its operations, from 1 to 2,000 keys.
    - Live controls must each fail: the old tanh, an exp missing half its range reduction, and an attention core
      missing a key.
    - On the code before the fix, the tanh read 246 u and the SwiGLU 164 to 181 u.

- **Hardening found while fixing the fast route's tanh: no abort() in serving, no served error cut, one tail
  rule** (R4.48.25.1).
  - **Inkling 2 Mini's attention cores no longer abort() when a long context's row cannot be allocated:**
    - Each core took a logit row a range with malloc (the fast core past 1,024 keys, the reference core whenever its
      heads split over threads), and called abort() when it failed. One long request on a busy host could end the
      whole server.
    - The rows are now sized by the caller, one for each range the thread pool can run at once, before anything is
      stored in the cache. A failure is an error status for that request.
  - **A served error carries its whole message:**
    - Every refusal on every surface goes through one sink, which escaped the message into 384 bytes. A longer one
      lost its end without a word.
    - The four refusals that echo a request's type string (chat's content parts, the Anthropic tool_result, the
      Responses input items and their content parts) cut the sentence when that string was long. They now echo it
      up to 64 bytes, and mark the cut with the string's length.
  - **Smaller:**
    - The BF16 exact tile's tail and the BF16 dot's are one rule, so no build can give them different loops.
    - Inkling's decode-fusion switch (`RUNNER_INK2_DECODE_FUSE`) is read once, not on every layer of every step.
    - inkling2.c's opening comment states the reference route's contract and the fast route's own.
  - **Gates:** each fix failed its test before it and passes after:
    - `tests/test_inkling2_fast.c` (m): 1,100 positions, both routes; the rows at 1 and 4 threads, and the error
      status when the attention scratch fails;
    - (k): the fusion switch read once;
    - `tests/test_send_error.c`;
    - `tests/test_error_messages_whole.py`;
    - `tests/test_quants_simd.c`: every length mod 32 at 7, 8 and 9 columns, shown live by a scratch mutant.
  - No logit changes on any route: rows on the tiny files are byte-identical before and after, on both Inkling 2
    Mini routes, at 1, 4 and 16 threads. The real file's reference rows are checked by the lab before merge.

- **olmo2's gates run the quantized KV caches; a file declaring experts is refused** (R4.50.4.1).
  - **What changes:**
    - An olmo2 file that declares experts is refused by name. olmo2 is dense (OLMoE is its own architecture), and
      neither backend's expert layers run its post-norm-only blocks.
    - `scripts/make-test-olmo2.py --head-dim 32` writes a file with 32-wide heads. At the fixtures' 16, the q8 and
      k8v4 caches fall back to f16, so no gate had run them.
  - **Gates:**
    - `tests/test_olmo2_cpu.py`: the head_dim-32 GQA file joins the reference comparison. On it, each of q8, k8v4
      and fp4 engages, keeps the solo forward's bits at a batch of 7, and changes the scores against f32.
    - `make test-metal-olmo2`:
      - q8, k8v4 and fp4 against the CPU at 1e-5, at a batch of 7 and decode-only;
      - a cache that falls back to f16 fails;
      - a live control for its front-megakernel refusal: the pre-norm twin must engage the megakernel.

- **The exact tile's scratch is a thread's own, kept across calls** (R4.48.20.4).
  - **What was slow:** `vec_dot_exact_tile` allocated and freed its 16 x n float scratch on every call. A block that
    large goes back to the system on free (Windows' heap decommits it; glibc maps one past its 128 KB mmap
    threshold), so every call faulted its pages in again: 45 demand-zero pages a call at K 2880, about 0.03 ms on a
    bare-metal Zen 4 and several times that in a VM. The Windows CI canary read the tile at 1.96x the multi-8 loop at
    16 columns (2.27x for NVFP4); a bare-metal Zen 4 with the same compiler read 0.7x, and the lab's Linux host
    1.09x to 1.21x.
  - **The fix:** a per-thread buffer, grown when a call needs more and freed when its thread exits (a pthread key's
    destructor, so a pool worker's goes with the pool). The header's account of "per-thread scratch" is now what
    the code does.
  - **The MoE layer, the same kind:** at more than one position Inkling 2 Mini's fast route allocated its routing
    tables (T x E bytes and T x E floats), a position's scores and the expert body's position lists on every layer
    call. The tables now live in the instance's scratch (`ink2_cache`, beside the scratch the expert body takes),
    the scores on the stack and the position lists in the body's own scratch. `test-inkling2-fast` (l): on the tiny
    F32, BF16 and Q8_0 files at 1 and 4 threads and `-b` 1, 8, 64 and 256, two prefills after the first allocate
    nothing in the MoE layer (red first: 2800, 400 and 160 times at `-b` 8, 64 and 256). Every row of those
    prefills is the same bits before and after, 24 configurations.
  - **The tile check follows the build:** `test-inkling2-fast` (h), "T=64 BF16 prefill takes exact tile path",
    failed on every build without a BF16 exact tile: a T3 build, whose canonical kernels have none, and a build
    with no SIMD kernels, such as the sanitized build, which carries no `-march`. It now skips wherever
    `vec_dot_exact_tile_ok` is false at the model's width, saying why. It fails if a T3 build ever reports a tile,
    or if a build compiled for AVX2 with FMA and F16C, or for aarch64 NEON, reports none.
  - **The gate:** `tests/test_dot_route.c`.
    - On one thread, 100 calls after the first allocate nothing, a call needing more allocates once, and the
      calls after it nothing.
    - On the house's thread pool, the first run allocates at most once a worker and 20 runs after it nothing.
    - Destroying the pool frees its workers' scratches.
    - Red first: 100 allocations in 100 calls, and 160 in 20 pool runs.
    - The tile canary's message now gives the page faults a call for the tile and for the multi-8 loop (Windows
      `GetProcessMemoryInfo`, POSIX `getrusage` minor faults), so a slow host shows whether the time went to faults.
    - NEON `T_NVFP4` tile allocation failure now falls straight back to `vec_dot_multi` instead of reusing a smaller held scratch on the generic `dequant_row` + `exact_tile_block` branch (covered red-first alongside NEON `T_NVFP4` scratch reuse, `(l)` non-vacuous first-prefill count, and `RUNNER_NO_SIMD` in `(h)`).
  - No output changes: the scratch holds the rows' decoded weights only. The tile's outputs are the same bits
    before and after, measured over 3.6 million outputs (BF16 and NVFP4 at the canary's shapes and the boundary
    lengths, AVX-512 and AVX2 builds).
  - Each thread keeps one buffer the size of its largest call (16 x n floats, 184 KB at K 2880) until it exits.
  - Inkling 2 Mini's fast route keeps its MoE layer's routing tables in the instance's scratch: one more buffer
    an instance, the size of its widest call's tables (5 x T x E bytes, 320 KB at 512 positions and 128
    experts), freed with its cache. A call without an instance (`ink2_expert_layer`) still allocates them, and so
    does a model of more than 256 experts for a position's scores.
  - Not checked under ASan or LSan here: the Windows MinGW toolchain has no sanitizer libraries. The test counts
    the live scratches instead.

- **qwen4exp continues a forked prefix with the prefix's own tokens in its PLE n-gram hash** (R4.48.22.1).
  - **What was wrong:** the PLE block hashes each token's n-grams with the token's predecessors, read from the token
    history the feed writes. A prefix entry's recurrent blob holds the block's convolution window but not that
    history, and a fork did not rewrite it. So the first `ngram - 1` tokens after a fork hashed whatever the slot's
    history held at the prefix's end. After a longer prompt that was that prompt's tokens; in a new process it was
    nothing. Measured on the qwen4exp fixture, each of these answered with the cold prefill's text but logprobs up to
    1.0e-4 off it, on the CPU and CUDA alike (the PLE block runs on the host on every backend):
    - a context imported from a snapshot file;
    - a pinned context forked after a longer prompt;
    - the automatic prefix cache's own fork after a longer prompt.
    The automatic fork with nothing in between, and a pin forked straight after a shorter prompt, were bit for bit,
    which is why no test had seen it.
  - **The fix:** a fold load rebuilds the history from the tokens the fold was taken over (the fork's, a session
    image's). The file format is unchanged: entries and snapshot files already carry their tokens.
  - **The gate:**
    - `tests/test_ple_fork_history.py`, anchored to the cold prefill of the same prompt in a fresh process:
      - on the CPU, three forks equal it bit for bit, tokens and logprobs: a pin after a longer prompt, its import into
        a new process, and the automatic tier after a longer prompt;
      - on CUDA (in `test-cuda-gated`), the automatic tier's fork equals it bit for bit, with nothing in between and
        after a longer prompt.
      - Red first: before the fix the three CPU forks were 6.2e-5, 1.0e-4 and 6.2e-5 off, and the CUDA fork after a
        longer prompt 6.2e-5.
    - `tests/test_recurrent_device_contexts.py` (R4.48.22) now holds qwen4exp's import into a new process on CUDA to
      its pin's bits, as it holds every other family's; it held qwen4exp to its text and 1e-3 before.
    - `make test`'s CPU `test-spec-identity` now runs the qwen4exp fixture. The reference reloads its fold naming its
      sequence (189 rows byte-identical to the verify rows) and asserts that a reload naming none is refused. Before
      the fix that reload was accepted.

- **GCC 16 builds the fast-math test binaries on a Zen 4 host again** (R4.48.20.3).
  - **What broke:** GCC 16.2 (MSYS2 UCRT64) crashed in its loop vectorizer ("during GIMPLE pass: vect ... internal
    compiler error: Segmentation fault" in `vec_dot`) building `test-i8-tol.exe`, the first binary of the Windows
    gates to compile `quants.c` with `-O3 -ffast-math -march=native`, on a host where native is `znver4`. The crash
    needs the AVX-512 set with `znver4` tuning (`-march=x86-64-v4 -mtune=znver4` crashes, plain `x86-64-v4` does not),
    `-O3`, reassociation and inlining. Its construct is the fmaf reduction in `bf16_dot_tail` once
    `dot_bf16_avx512` inlines it into `vec_dot`.
  - **The fix:** `#pragma GCC novector` on that loop, only where GCC 14 or later may reassociate on an AVX-512
    target.
  - **The evidence:**
    - Red: at 4462d353, `make STRICT=1 test-i8-tol.exe` stops with the crash on a Zen 4 host.
    - Green: every prerequisite of `test-gates-core` and the runner build STRICT with 0 warnings and no crash (the
      three POSIX-only lab tools refuse Windows as before).
    - Byte identity: `quants.c` compiled before and after has the same `.text`, byte for byte, as `quants.o` (znver4
      and x86-64-v3), as the T3 `quants.o`, and as the fast-math build on x86-64-v3 and without AVX-512F. A probe over
      BF16 `vec_dot` and `vec_dot_multi` (every tail 0 to 47 past 0, 16, 32, 64, 256 and 4096 elements, nc 1 to 8, the
      zero row, the largest and smallest normal BF16) gives the same bits before and after in each.
    - `test-nvfp4-dot`, `test-dot-route`, `test-i8-tol`, `test-inkling2-fast` and `test-quants-simd` pass.

- Metal runtime fallback diagnostics (R6.98): `gpu_runtime_failure()` now carries the backend's last runtime error (`gpu_last_error()`, widening `route_fallback` to 256 bytes) into the end-of-run `gpu_lost_note` and `route.fallback` (`--bench-json` / `RUNNER_DEBUG_ROUTE`), so command-buffer `NSError` domain/code/description, scratch allocation, weight-wrap, and KV-map details survive long CPU-fallback prompts instead of being buried by `\rprompt:` progress updates (CUDA and CPU-only builds return an empty detail string, unchanged). `tests/test_metal_kv_grow.py` now reports all `test seam:` and `gpu:` lines on failure and calibrates `test_a_multipart_model_grows_against_all_of_its_weights` at `WS_MB = 572` / `-c 4096` (~2,100 tokens; live-controlled against the single-part weight-charge bug). The underlying `NSError` behind the hosted macOS runner's paravirtual device failure remains unknown until the next sighting prints it.
  - in a GCC fast-math build for AVX-512 (only the test binaries that compile `src/quants.c` with
  `CFLAGS`, such as `test-i8-tol`), the BF16 dot's tail is now summed in order. Under a tuning whose cost model
  vectorized that tail before (`-march=skylake-avx512`), the tail's bits change, to what the same build gives under
  generic tuning. The runner's own `quants.o`, the T3 build and every build without AVX-512 compile to the same
  code as before, byte for byte. The crash is not yet reported upstream.

- **The CUDA gate holds lfm2 to the CPU that `src/arch.h` declares for it, instead of skipping its device cases** (R6.128).
  - **Cause (`tests/test_recurrent_device_contexts.py`, R4.48.22):** under CUDA, the pinned-context and messages-pin device cases skipped lfm2, which `src/arch.h` declares the CPU's off Metal (`cpu_only_nonmetal`). The skip's reason named CUDA, and the gate's lane check (`scripts/check-junit.py --no-skips-matching '(?i)cuda|device|gpu'`) rejects such a skip. So on main `make test-cuda-gated` exited 2 with 525 passed, 17 skipped and none failed.
  - **Fix:** the test now reads the CPU declarations from `src/arch.h`'s table itself (`cpu_only` on every GPU backend, `cpu_only_noncuda` off CUDA, `cpu_only_nonmetal` off Metal, as `model_gpu_cpu_only_why` reads them), never from a list of its own. A family the table declares the CPU's on the backend is held to what the declaration promises.
    - Every server is still asked for the device (`--gpu 99`, with `RUNNER_GPU_FALLBACK=fail`), and each load must print the declared reason and take the CPU (`gpu: <reason> ... using CPU`), with no fall at run time.
    - The cold prefill runs on a `--gpu off` server, the CPU tier itself. The pin's, the automatic fork's and the import's logprobs must equal it bit for bit.
    - A runtime decline the table does not declare (qwen4exp on Metal) still skips once its load line is held. On the CUDA lane no device skip remains; qwen4exp's runtime decline skips only on Metal.
    - A new case checks that the table's parse is whole without naming any declaration: every family is a row, every CPU field the table assigns is read, and no reason is cut at a literal's end.
  - **Evidence:**
    - `make test-cuda-gated` exits 0: 528 passed, 15 skipped and none failed. The skips are main's list without the two lfm2 lines, and the two lfm2 device cases pass.
    - A mutant in which the runner skips `cpu_only_nonmetal` (so lfm2 goes for the device under CUDA) FAILs both lfm2 device cases on the missing declaration line. Restored, they pass again.
  - a test-only change, no change to Runner. No hosted CI lane runs `make test-cuda-gated` (a hosted runner has no device), so only a device gate sees this. Measured on a Windows host with an sm_120 GPU under the release recipe. No Metal device was used: on the Metal backend the cases are unchanged by construction (lfm2 is a device case there, and qwen4exp's runtime decline still skips), and CI's macOS Metal pytest runs them.

- **R6.117's health-wait and timeout tests pass on Windows with a virtual environment's Python** (R6.127).
  - **Cause (`tests/test_ornith_cpu.py`):** `test_ornith_server_health_wait_fails_with_log_on_deadline` started its fake server as `sys.executable` with stderr in a kept log, killed and waited for it, then deleted the log. In a Windows venv `sys.executable` is a launcher that runs the real interpreter as its own child. `kill()` and `wait()` reached the launcher while the interpreter still held the log's handle, so the delete failed with WinError 32 (file in use). The release dry run's CUDA gate failed on it, the step's only failure among 524 cases.
  - **Fix:** both cases' children start the base interpreter (`getattr(sys, "_base_executable", sys.executable)`): the health-wait test's two fake servers and the timeout test's two sleepers. So the process a test kills and waits for is the one holding the log. No retry and no sleep.
  - **Evidence:** the case alone, 10 runs each, under the venv's launcher: 1 of 10 passed before (9 WinError 32; 0 of 10 in an earlier pass), 10 of 10 after. The base interpreter as `sys.executable` passed 10 of 10 before, the control. The whole file passes on Windows: 7 passed, 7 skipped (Metal only).
  - **`test_ornith_timeout_scales_and_keeps_child_output`, the same race in a wider window:** its timeout kills the launcher too, and the kept log is deleted only after it is read. It passed 10 of 10 under the launcher, but by timing, not by construction, so it takes the base interpreter as well.
  - **The same pattern elsewhere in `tests/`:** none. Every other held-file child that a test kills is `runner.exe` itself, a native process.
  - a test-only fix, no change to Runner. Measured on a Windows CUDA host under the release gate's python (a venv). No CI job runs a Windows venv, so on Windows only the release gate guards this. Linux and macOS outside a venv spawn the same interpreter as before (`sys._base_executable` equals `sys.executable` there), and inside one the base interpreter, which is enough for a child that only imports `sys` and `time`; CI shows them.

- **Training learning-rate schedule matches strict `T3=1` bits in every build** (R8.29).
  - Extracted `train_lr_at` into `src/train_lr.c` (`train_lr_schedule_at`), compiled as its own strict-math translation unit (`-fno-fast-math -ffp-contract=off`) calling `pm_sincos_d` from `src/pmath.h` rather than `-ffast-math` and libm `cos`, so linear warmup and cosine decay produce identical IEEE-754 double bits across default, `PORTABLE_MATH=1`, and `T3=1` builds and across C libraries.
  - Default-build training runs using `--lr-warmup` or `--lr-schedule cosine` now match strict builds and move once relative to pre-fix default-build schedule bytes; checked all training tests and repository fixtures/pins (none hardcode a warmup or cosine adapter hash).
  - Added the strict-unit check to `test-makefile-sane` and bit-exact schedule gates (`r829_lr_schedule_checks`) to `tests/test_train_gpu.c`.

- **Windows publish lock follow-ups on retry errors, retry bound documentation, reparse-point diagnostics, and lasting denial coverage** (R6.119).
  - **Retry `ERROR_SHARING_VIOLATION` (`src/compat.c`):** `plat_publish_lock` now retries the lock-file `CreateFileW` on `ERROR_SHARING_VIOLATION` (such as a scanner holding a newly created lock file briefly without sharing) as well as `ERROR_ACCESS_DENIED`, within the same 400-try bound (20 tries of 1 ms, then 380 tries of 10 ms).
  - **Retry bound and test comments (`src/compat.c`, `tests/test_kvsnap_replace.c`):** Updated the comment in `plat_publish_lock` from "about 4 s" to "about 4 to 6 s in all on Windows' default timer tick" (matching the folded `v1.21.0` changelog wording) and replaced the stale "cause is still to be read" comment in `tests/test_kvsnap_replace.c`.
  - **Reparse-point diagnostic (`src/compat.c`):** Refusing a lock file with `FILE_ATTRIBUTE_REPARSE_POINT` now prints `publish lock: refusing <path> (the lock file is a reparse point)` instead of routing through `pub_lock_fail(..., 0)` with `(Windows error 0)`.
  - **Tests (`tests/test_kvsnap_replace.c`):** Added Windows cases covering transient `ERROR_SHARING_VIOLATION` contention, lasting `ERROR_ACCESS_DENIED` on both a read-only lock file and a directory at the lock path (verifying `PLAT_LOCK_ERROR`, bounded `3500..30000` ms wait, `opening the lock file`, and `Windows error 5`), and the reparse-point diagnostic when unprivileged symlinks are allowed.

- **Scale `tests/test_ornith_cpu.py` subprocess timeouts and preserve child logs on failure** (R6.117).
  - **Cause (`tests/test_ornith_cpu.py`):** Seven tiny-fixture CLI runs (`--gpu off`, `--gpu auto`, and `--gpu auto` injected failure) used a hardcoded `timeout=20`, while the `--score` runs used an unscaled `timeout=60`, `--caps` and fixture generators were unbounded, and `test_metal_failure_after_a_forked_prefix_rebuilds_from_that_prefix` polled `/health` in a fixed `range(100)` loop (`10 s`) that fell through silently on expiry and used unscaled `120 s` / `30 s` server limits. None of these timeouts assert latency; under host load and disk contention, `--gpu auto` (CUDA initialization, PTX JIT, and temporary GGUF writes) exceeded `20 s` and discarded child stdout/stderr on `subprocess.TimeoutExpired`.
  - **Fix (`tests/test_ornith_cpu.py`):** Reused `scaled_timeout` and `KeptProcessLog` from `tests/conformance/harness.py` (`RUNNER_TEST_TIMEOUT_SCALE`, `1` normally and `8` under `SAN_PYTEST_ENV`): CLI calls now run through `_run_runner` at a `60 s` base (`30 s` for `--caps`) and keep child stderr logs plus stderr/stdout tails on timeout; the Metal server test now polls `/health` through `_wait_for_health` (`scaled_timeout(30)`), failing explicitly with the kept server log on deadline expiry or early server exit, and scales the request (`120 s`) and shutdown (`30 s`) waits. Added `test_ornith_timeout_scales_and_keeps_child_output` and `test_ornith_server_health_wait_fails_with_log_on_deadline`.

- **Forced `--kv-ring on` / `RUNNER_KV_RING=1` when no ring can form says so instead of staying silent** (R3.77).
  - **Stderr and load report:** `runtime_kv_layout` in `src/model.c` resolves the ring override through a shared `model_kv_ring_resolve` helper (reused by `fit_kv_ring_on`, `kv_ring_wanted`, and `--info fit`). When forced `on` and `rows >= n_ctx`, it fills `m->kv_ring_why` for `-v`'s `kv ring` load line and prints the reason once per model file and geometry on stderr (`kv ring: ... keeping flat cache`), so `--parallel N` slots of one file print once without `-v` while distinct models in a swap server each report once.
  - **Training and `--info`:** training admission (`lora_bw_supported`) already checks whether a ring actually formed (`model_kv_is_ring`), so forced-but-unformed runs train on the flat cache while runs where a ring forms (e.g., `-b 64`) refuse with `RUNNER_KV_RING`. `--info fit` prints the forced-ring note when `kv_ring_rows == 0`, and `--info adapter` follows what actually formed.
  - **Tests:** `tests/test_kv_ring.py` adds `test_forced_ring_unformed_says_so_once_and_keeps_flat_cache` and `test_forced_ring_unformed_dedupes_per_model_file` (`--parallel 2` and multi-model swap); `tests/test_train.py`'s `test_batch_width_and_the_kv_ring_move_no_training_bytes` also asserts the unformed notice at the default batch beside the `-b 64` ring refusal. Both new checks failed before the fix.
  - no model bytes or outputs change. When `swa_window + n_batch >= n_ctx` (common at small contexts under the 256 / 512 batch defaults), the ring cannot shrink below the flat allocation and still stays flat; models without sliding-window layers keep ignoring the flag (`tests/test_kv_ring.py`).

- **Stop Mamba-2 SSD contraction inside `SSM_PRECISE` on Clang without slowing NEON or moving non-Mamba-2 pins** (R6.115).
  - **Root cause (`src/model.c`, `Makefile`):** `SSM_PRECISE_SCOPE` previously expanded on Clang to `_Pragma("float_control(precise, on)")` alone, which leaves floating-point contraction enabled (even in `T3=1` `-ffp-contract=off` builds), and under `-ffast-math` (`-ffp-contract=fast`) Clang ignores contraction pragmas completely. On Apple Clang 21 arm64 at `3b9d08da`, `_mamba2_ssd_core_serial` emitted `16` FMA instructions (`fmadd`/`fmla.4s`), `_ssm_conv1d_worker` emitted `4`, and `_ssm_scan_worker` emitted `29` (`16`, `2`, and `14` under `T3=1`). `lfm2_shortconv` and `qwen35`/`qwen4exp` (`q35_heads_worker`, `qwen35_linear`) carry no `SSM_PRECISE` scope.
  - **Fix (`src/model.c`, `Makefile`):** Pairs `_Pragma("float_control(precise, on)")` with `_Pragma("clang fp contract(off)")` in `SSM_PRECISE_SCOPE`, and scopes `-ffp-contract=fast-honor-pragmas -Wno-overriding-option` to `$(OBJDIR)/model.o` (`MODEL_CFLAGS`) on Clang builds only when `-ffast-math` is active and `-ffp-contract=off` is absent. Putting `-ffp-contract=fast-honor-pragmas` on global `CFLAGS` would leak into `QUANTS_CFLAGS` (`2,069` diff lines in `quants.s`, failing 25 `i8_quant_act` cases in `test_quants_simd.c`) and trigger `-Werror,-Woverriding-option`; scoping to `model.o` keeps `quants.c` untouched and leaves `model.s` outside `SSM_PRECISE` byte-identical (`0` diff lines measured on Apple Clang arm64). GCC keeps `__attribute__((optimize("no-fast-math", "fp-contract=off")))` and all its flags untouched.
  - **Limits & measured impact:** Probes over reachable Mamba-2 shapes (`ds` `4..128`, `conv_kernel` `3..4`, `T` `1..4`) and the `nemotron`/`granitehybrid` fixtures showed both cores fusing identically on Apple Clang 21 (`0` behavioural diff), so `tests/test_ssm_precise.py` checks `0` FMA instructions in all five `SSM_PRECISE` functions across default and `T3=1` builds (observed red at `3b9d08da`: `16`/`4`/`29` FMA default, `16`/`2`/`14` `T3=1`; `0`/`0`/`0` after). Scalar `asm` barriers inside the inner loops (considered and rejected) dropped NEON `.4s` vectorization and slowed the Mamba-2 CPU core by `+33.6%` prefill / `+29.9%` decode; `MODEL_CFLAGS` retains `.4s` vector ops at `+2.8%` prefill (`2796` vs `2720 us`) and `+1.5%` decode (`167.6` vs `165.1 us`) on Apple Silicon arm64 (`nh=32 hd=64 ds=128`, `4T`, best of 4 interleaved rounds). On Apple Silicon arm64 `--score`, only Mamba-2 CPU moves (`test-prefill-rec-nemotron` CPU: `3/80` positions, `max|dlogprob| = 4.80e-07`, `0` argmax changes); `granitehybrid` Metal, `lfm2`, `qwen35`, `qwen4exp`, and `Qwen3-0.6B` (`Q3_K_M`/`BF16`, CPU and Metal) are bit-identical. No macOS CPU Mamba-2 pin exists in `docs/model-tiers.json` (`granitehybrid` macOS pins run on Metal).

- **A context pin on Inkling 2 Mini is refused, not a crash** (R4.48.21).
  - The prefix cache's reuse, its publish, a context pin and a context import now ask one predicate for the models the cache serves, so a pin cannot be accepted for a model whose prompts the cache never forks.
  - Every recurrent-fold function (snapshot, mark, restore, the blob save and load) asks one predicate that leaves `inkling2_loop` out; the blob save and load had no such check and divided by the model's zero SSM heads.

- **Inkling 2 Mini: the expert cache line says what it can hold, and the read harness takes a prefill wider than its chunk** (R4.48.17).
  - `--info fit` and the load line printed the decoded-expert cache's budget (`RUNNER_INKLING2_EXPERT_CACHE`, 4 GiB by default) as if it were held, and fit's total counted it. The cache maps its budget lazily and holds at most every expert decoded, so both now print `expert cache up to X GiB (the budget, RUNNER_INKLING2_EXPERT_CACHE)` with X the smaller of the two, and the total counts that. On the exact file nothing changes (4 GiB, under its 98 GB of decoded experts); on a small file the figure is no longer 4 GiB for a few hundred kilobytes.
  - `tests/inkling2_read.c` allocated its logits rows for `INK2_READ_CHUNK` positions but wrote `INK2_READ_PREFILL` of them in its first call, so a prefill wider than the chunk overran the heap (found by a 512-token prefill against the default chunk of 500, which aborted at exit). The buffer now holds the widest call. `make test-inkling2-read-san` runs the harness on the tiny file with a prefill of 8 against a chunk of 4 under ASan and UBSan, in CI's sanitized job.

- **Three findings from a second Apple machine's run of the test suite: an EC key with explicit curve parameters is refused with a reason, the tests run with macOS's own openssl, and nothing a test or a gate writes names its operator** (R6.124, R6.125).
  - **Signing keys:** macOS's own `/usr/bin/openssl` (LibreSSL 3.3.6) writes `genpkey` EC keys with the curve as explicit parameters (field, coefficients, generator) where OpenSSL 3 writes the curve's name. `--sign-model` refused them with "is not an EC private key on P-256, P-384 or P-521", which gave no reason. It now says the key gives its curve as explicit parameters and names the command that writes a named curve (`-pkeyopt ec_param_enc:named_curve`, which both write). MANUAL says so beside the other refused keys. `tests/test_sign_model.py` writes its keys with that option and gains `test_explicit_curve_parameters_are_refused` (SEC1 and PKCS#8 forms: refused, the message checked, no bundle written, and the same key with its curve named signs), which failed on the unchanged engine. `tests/test_watermark.py`'s SipHash cross-check skips, with the reason, when the openssl on PATH has no `mac` command (LibreSSL answers it with an error on stderr and exit status 0). With LibreSSL first on PATH the four tests that failed now pass and the cross-check skips; with OpenSSL first all pass.
  - **The CUDA gate's summary:** it is committed as device evidence, and it recorded the temporary directory as given, so a TMPDIR under the home folder put the login name into the record (seen on that machine; the lab had to edit a host-named work folder out of a summary by hand the same day). A temporary directory under HOME (or USERPROFILE on Windows) is now written from `~`; the console notes keep the full path. `tests/test_ci_contracts.py` gains a case with a TMPDIR under a stand-in home, which failed on the unchanged gate, and the case that compares the recorded path expects the `~` form when the test's own temporary directory is under its home. A work folder named after a host or a person outside the home folder is still the operator's to avoid.
  - **The instance registry test:** `tests/test_instances.c` made its private HOME at a fixed `/tmp/xyntetik-test-<pid>`, ignoring TMPDIR, and never removed it: a Mac that runs the suite daily had 335 of them. It now uses TMPDIR when set and removes the folder at the end, on success and on failure.
  - **A test that asserted a library bug:** `tests/test_gold_logits.py` checked that loading an FP8 Mistral3 checkpoint in float32 left some BF16 tensors behind, the transformers 5.14 and 5.16 behaviour `float32_stragglers` exists to repair. A later transformers release, which the anchors job installs unpinned, loads them as float32 itself, so the test failed on every engine change while the reference path was right. The test now calls the repair without asserting it found something, and still requires every tensor float32 and exact and the logits equal to the float32 model's.
  - no engine output changes. Keys with explicit curve parameters stay refused, as before; only the error is new. Windows keeps its instance test under TEMP as before, and that folder is still not removed at the end there.

### Known limits

- **Inkling 2 Mini** (R4.48.6, R4.48.9, R4.48.10, R4.48.20, R4.48.21, R4.48.24):
  - Text path only: the vision tower is a separate file and is not loaded. This architecture has no Metal route,
    speculative decoding or shared prefix cache, and a rewind re-prefills from the start. A named-context pin is
    refused with `409` (`context_unsupported`).
  - On the CPU the fast route is the default. Measured at 16 threads on one file's native build, its 512-token
    prefill is 52.7 tok/s against llama.cpp's 75.5 (0.70x) and its decode 11.77 against 12.154 (0.968x); these are
    not task-quality scores. A training load takes the serial float32 reference route, which
    `RUNNER_INKLING2_ROUTE=reference` also selects.
  - CUDA is opt-in (`RUNNER_INKLING2_CUDA=1`) on a CUDA build's fast text route; the default and the reference route
    stay on the CPU. Fit can keep the expert stacks on the host, or fall back to the CPU with a reason. CUDA and CPU
    logits are not claimed byte-identical, and there is no GPU training. The 12 GB Windows recording device holds
    neither real file, so Windows CUDA is checked on generated fixtures.
  - LoRA: CPU-only SFT of attention adapters and CPU adapter serving, up to `head_dim` 128 and rank 256 (larger
    values are refused cleanly). `--train-teacher`, `--train-dpo`, `--train-full` and the GPU paths are refused for
    this architecture.
- **Inkling 2 Mini's measured claims** (R4.48.12):
  - Claim 1 measures complete greedy-sequence identity with the publisher's float32 reference on 100 prompts, not
    task quality. The pre-registered result (Runner 40/100, llama.cpp 20/100, Unsloth's published build 16/100)
    includes Runner's 58 incomplete records. The 94/100 is erratum 3's, decided after the verdicts.
  - Claim 2 is the provisional sixteen-thread half. The one-thread cells run after the release, so no full-matrix
    result is claimed. On this CPU route Runner decodes concurrent MoE requests one sequence at a time, so batching
    does not raise its throughput. Its cells lost up to 3.7% of the file's pages to host reclaim while llama.cpp's
    stayed resident, so the timing rows are information, not a speed comparison.
  - Claim 3's pre-registered outcome is a tie with budgeted llama.cpp: 37/40 against 39/40 usable turns, a
    difference of -0.050, Newcombe 95% [-0.176, +0.067]. "Usable" is an output-form metric, not proof that a fix
    works. The secondary unit-test diagnostic was not computed, because no isolated environment was available to run
    model-written code.
- **OLMo 2 and OLMo 3 (`olmo2`)** (R4.50.1 to R4.50.11):
  - GPU training is refused: the gradient gate needs f32 KV rows, which the GPU trainer does not keep. LoRA
    training runs on the CPU.
  - The opt-in fp4 KV cache can differ between backends: on OLMo-2-0425-1B-Instruct Q8_0, CUDA against the CPU
    with the same cache reads top-1 95.8% and mean KL 8.2e-3. Compact-cache identity between the CPU and the Apple
    GPU is gated below batch 8 and in decode.
  - The 7B Q8_0 file does not fit, with its runtime state, on the 8 GB Apple device. OLMo 3's Metal path is checked
    on generated files only.
  - CUDA tensor cores take only Q8_0 prefill; other types stay scalar until measured. It is a tolerance route, not
    bit identity, and its speed was measured on one sm_120 system. With it, prefill at 512 is still 0.27x (1B) and
    0.29x (7B) of llama.cpp b12640's.
  - On the CPU, Runner is slower than llama.cpp on all three OLMo 3 7B Q8_0 rows at 16 threads: prefill 2048 at
    0.33x, prefill 512 at 0.40x and decode at 0.85x. Runner's release build targets x86-64-v3 and llama.cpp's was
    native AVX-512; the prefill batches and prompts differ, and Runner's bench samples. The 1B Q8_0 CPU row was not
    run. [Method, exact file and rows](docs/olmo2-cpu-speed.md).
  - A file whose YaRN `rope.scaling.attn_factor` is not its default, `1 + 0.1 ln(factor)`, is refused by name,
    because converters mean two different things by that key.
  - The OLMo 2, OLMo 3 and Tulu 3 templates have no tool protocol. The OpenAI tool protocol is refused on them with
    a 400 on `/v1/chat/completions`, `/v1/responses` and `/v1/messages`, never translated or dropped, and
    `--info tools` reports `"tool_family":"none"`. Template detection keys on the file's EOS, so the same template on
    a file with other specials keeps its former zephyr reading. In the CLI's interactive chat, a later turn on the
    OLMo 2 template opens with the BOS.
  - The template token checks ran on GGUF headers (metadata, no weights): the publisher's for OLMo 2, and a
    community conversion's for Tulu 3, since AllenAI publishes no Tulu 3 GGUF.
- **Recurrent models' named contexts and prefix cache** (R4.48.22 to R4.48.22.4.1):
  - On the Metal backend a cold prefill of a pinned prompt does not give the pin's bits: its one batch takes the
    tiled prefill GEMM, a tolerance class (up to `6.67e-6` in logprobs on F32 weights, `3.49e-3` on Q4_K). The pin,
    the automatic prefix cache and an import agree bit for bit. On Metal, or under a T3 CUDA build, a pinned chat
    prefix answers as the automatic prefix cache does, not as the slot's own anchor rewind.
  - The shared prefix cache forks a recurrent model only on an exact full-prefix hit. A tied-V or ring KV layout and
    an `inkling2_loop` model are refused with `409`. Session images and the automatic preamble snapshots still
    refuse a recurrent model.
  - A recurrent model keeps one prefix entry per conversation turn, each duplicating the KV rows it shares with the
    last, within the same prefix budget. Eviction takes unproven entries first, then the least recently used.
  - qwen4exp runs on the CPU under Metal. lfm2 runs on the Metal GPU only where its layer weights are mostly Q4_K.
    lfm2's Q4_K on the CPU at `-b 1` is `7.6e-6` from `-b 512` (the decode route by design), and about `1e-6` on
    Metal with the GEMM off.
  - After a forked prefix, qwen4exp's first MTP draft pair is provisional. Drafts are verified, so answers do not
    change; only how many are accepted can.
- **Other** (R19.17.1, R4.48.25.1, R4.48.26):
  - A split GGUF part in llama.cpp's sparse layout carries no set identity, so another set's part with the same
    split layout is still accepted, as llama.cpp accepts it.
  - A served error that echoes a request's own string still caps that string at 64 bytes, now marked as cut.
  - Inkling 2 Mini's fast route keeps the scalar SwiGLU, which costs some speed in the experts' activation. Its
    other vector arithmetic stays, so its rows differ from the reference route's by rounding.

## v1.21.0 - 2026-11-21

- **On CUDA, Gemma-4-26B-A4B's QAT Q4_0 file reads a prompt 2.81x faster at 512 tokens and 2.41x at 2048: its Q4_0 experts take a new route by default, and a prompt row's expert products are a lone decode's bits at any width (moe-limb)** (R3.81, R3.83).
  - **Limits first:**
    - Output bytes change once for every such user: on CUDA, a gemma-4 MoE file whose routed expert products are all Q4_0 no longer gives the bytes of earlier releases, and caches and sessions made before are recomputed (the route is part of the identity that names stored rows).
    - Decode is 0.6% slower than the route it replaces on the measured file and device (82.93 to 82.40 tok/s, 0.994x, 95% interval 0.990 to 0.998): a resolved cost.
    - Measured on one file and one device class: Gemma-4-26B-A4B QAT Q4_0 on a CUDA MIG slice (1g.24gb, sm_120) under Linux, the file whole on the card.
    - The default applies with every routed expert on the device. A partial offload (MoE layers past the device's split, or expert banks on the host under `--cpu-moe`) keeps the earlier route for the whole model; `RUNNER_MOE_LIMB=1` takes the new route on the device's layers of a partial offload.
    - CUDA only. Other expert types, other families, Metal and the CPU keep their routes. A gemma-4 MoE file that does not take the route says why, once, on stderr.
    - `RUNNER_MOE_LIMB=0` (or `off`) is the kill switch: the earlier route and its bytes. A route pin (`--gpu-route`, `RUNNER_CUDA_ROUTE` or a replayed record) decides before it, so a pin that names `moe-limb` keeps the route.
  - **Speed:** on that file and device, against the earlier route, with 8 interleaved rounds at the engine comparison's server settings:
    - prefill 2.81x at 512 tokens (277.4 to 779.3 tok/s, 95% interval 2.804 to 2.810) and 2.41x at 2048 (255.9 to 617.6, 2.412 to 2.416);
    - time to the first token from 0.537 to 0.233 s;
    - decode 0.994x (above).
    - Without the compute_80 module (a card below compute capability 8.0, or `RUNNER_CUDA_SM80=0`), the prefill runs the decode kernel a column at a time: the same bits, and 1.37x at 512 on this device.
  - **Fidelity, measured on the release's combination:** against the publisher's float32 reference on the family's chat corpus (2,000 positions), mean KL 0.2144 on the new default against 0.2140 before it and before the rope table change below (R8.30): a paired ratio of 1.0018 (95% interval 0.9979 to 1.0069), with margin-qualified top-1 90.90% on both. Of that, the rope table alone reads 1.0012 (0.9986 to 1.0050) and the route on top of it 1.0007 (0.9966 to 1.0056). No difference is shown at any step. The row's anchor is restated as 0.2144. Its pinned reply does not move on its prompt.
  - **What changed in the arithmetic:**
    - each expert input's 32-element blocks become 24-bit fixed point relative to the block max, in three int8 limbs;
    - a block's sum with the Q4_0 integers is exact on dp4a (the decode) and on the int8 tensor cores (the prefill), and the f32 tail after it is fixed, so a prompt row's expert products are a lone decode's bits at any width and in any prompt;
    - special values (a NaN or an inf, a block max outside 2^-64 to 2^64) send their column through the earlier arithmetic.
  - **How the route is chosen:** a `--gpu-route` set, `RUNNER_CUDA_ROUTE` (`reference` included) or a replayed record decides first, so a record made without the route replays without it, and one made with it names `moe-limb` in `profile.gpu_route` and replays with it. Its scratch is charged to the prompt window's columns only where the route runs (8,808 bytes a column on Gemma-4-26B-A4B); the window takes it from what the split leaves spare, so it never costs a layer, and a partial offload the default declines pays nothing for it.
  - **The evidence on the real file** (`make test-cuda-moe-limb MOE_LIMB_MODEL=<file>`, all 30 layers): every prefill column is the decode's bits at widths 1 to 76 in rotating orders; every output is within 3uA + 37uS of the earlier route's (the largest at 0.043 of that bound); special-value columns keep the earlier result class and the flagged ones the earlier bits. With no switch the route is taken; `RUNNER_MOE_LIMB=0` and a record pinned without the route give the bytes of the route it replaced; the reference route is unchanged by the default.
  - **Gates:** `make test-cuda-moe-limb-fixture`, a cuda-gate step on a generated file, runs the default on the int8 tile and on its fallback, and the route held off by `RUNNER_MOE_LIMB=0` and by the reference route (the load must choose the earlier route and bits). `tests/test_moe_limb_default.py` covers the record and replay both ways, the kill switch, the reference route, the scope guards with the reason said once, a preamble snapshot of the other route not found, and the plan's charge, hand-computed for its fixture, taken only where the route runs and never moving the split.

- **Concurrent requests on a Qwen3.5-family model (qwen35, e.g. Qwen3.8-27B) share one decode step on CUDA, with every request's bytes unchanged** (R3.82).
  - **Limits first:** this architecture (qwen35, the Gated DeltaNet hybrid) only, on CUDA with every layer on the device, up to 8 streams in one step (more run as consecutive microbatches, as before). The Mamba-2 hybrids, the MoE families and gemma4 still decode one sequence at a time. A batched step runs its launches eagerly (no captured graph), and a sequence's first forward (position 0) is never batched.
  - **What changed:** `batch_eligible` declined qwen35 as a family, so a server's slots ran their decode steps one after another: 8 streams on Qwen3.8-27B gave the same total as one (17.6 against 18.2 tok/s). The microbatch now takes qwen35. Its attention layers split the interleaved Q and apply the sigmoid output gate as `tile_q` and `tile_attn_out` do, and its recurrent layers' four input projections and output projection take the width-classed twins. The mixer between them is what a lone decode step runs (the one-token conv, then the DeltaNet step), launched once per column with that column's own sequence's conv history and state (`fwd_batch_q35_mixer`). Each member takes its solo step's pre-forward snapshot, and a step that fails restores every member's state before the step is decoded sequentially.
  - **The claim, and its gate:** each request's logits and recurrent state after every step are the bits it gets decoded alone. `make test-cuda-batch-q35` (`tests/test_cuda_batch_q35.c`, a CUDA gate step) decodes each sequence alone, then batched at widths 2, 4 and 8, with membership and column order changing between rounds. After every step it compares both the logits and the device's recurrent state (every DeltaNet state and conv history), since a state can differ in its last bits long before a token moves (R3.78). It fails if the batch does not engage, if a step falls back to the solo forward, or if a reference state does not change from step to step. Its schedule takes pools of 2, 4, 6, 7 and 8 sequences with every width from 1 to the pool's, members replaced within a round, a sequence decoding from position 0 and a reused slot, and after every round it checks, per sequence, that the sequence ran one microbatch step, one solo forward or nothing, as that round requires. It runs on the generated qwen35 fixture, a state-64 one whose step takes the column-split `k_q35_delta1`, and that one's Q8_0 and Q4_K quantizations. `make test-cuda-batch-q35` failed on main 46084e56 (no engagement). A mutant that steps every column on column 0's state fails every step at every width. On Qwen3.8-27B Q4_K_M, 8 sequences x 256 steps at widths 2, 4 and 8: 0 of 3,584 sequence steps differ, in logits or in state.
  - **Speed:** Qwen3.8-27B Q4_K_M on a CUDA MIG slice (1g.24gb, sm_120), a `--parallel 8` server, 8 interleaved pairs against main 46084e56, both builds from the release recipe. The total over 8 streams went from 18.4 to 55.3 tok/s, 3.00x (95% interval 3.000 to 3.004). Single-stream decode is unchanged: 18.73 against 18.74 tok/s, 1.0002x (0.9998 to 1.0006). Time to the first token at 8 streams is unchanged (median 1.47 s): it is the prompts' prefills, which still run one after another. The same 8 prompts give the same bytes at 1, 2, 4 and 8 concurrent streams on both builds, and the two builds give the same bytes.
  - **Failures:** a round with one ready member runs the solo forward, so its failure takes the solo recovery. A batched step that fails after it ran recovers every member the same way a failed solo forward is recovered. The pre-step snapshot is read to the host, with every copy checked; the backend is released; and the step is computed once on the CPU. A snapshot that cannot be read back fails the step without serving logits and without stepping any member again. `make test-cuda-batch-q35` injects these failures (`RUNNER_CUDA_INJECT_FAILURE`, which now also fires on a qwen35 microbatch step, and the test seam `RUNNER_TEST_Q35_ROLLBACK_FAIL=N`, which fails the Nth rollback copy after the conv history: the first member's, or the second's after the first was rescued). It requires each member's logits and state to equal those of the same sequence decoded alone under the same failure, or the step to fail, and every device allocation to come back when the batch and the models are freed. Before the fix, a failing one-member round stepped its token twice, and a failed rollback copy was logged and its step served.
  - **Batch ownership:** a CUDA batch borrowed its lead's device upload without a reference. When the recovery released the members that were the upload's last owners, the upload and its context were freed under the batch, and the batch's teardown read freed memory (AddressSanitizer: heap-use-after-free in `gpu_batch_free`, reached by the 2-member fault test). Any CUDA batch now holds its own reference, given back after its graphs and buffers are destroyed, a partly created batch's included. Once its lead has released its backend, it gives its device side back at once and declines every later step, so it does not keep the upload resident until the server stops. `make test-batch-owner-asan` drives that lifetime under ASan and UBSan with no driver or device, and `make test-cuda-batch-q35` runs it first. The 2-member fault test now requires that the batch holds no device allocation once both members are on the CPU. Before the fix, the batch's 4 buffers were left in the released context.
  - **The switch:** `RUNNER_BATCH_QWEN35=0` declines the microbatch for qwen35 (sequential decode, as before). It is read once, when the process first creates a batch, so it is set before the process starts. It moves no byte, so it is in the inert set (`src/compat.c`); the gate runs it too.

- **`--train-gpu` runs the whole training step on the device (the layers, the head and the optimizer): on an RTX 5070 host a step is 2.67x faster than the 1.20.0 release's; a default build's adapter bytes change once** (R8.24.1).
  - **Limits first:**
    - The one-sha claim, that a `--train-gpu` adapter is the strict build's byte for byte, is a claim about the measured model: Qwen3-4B Q4_K_M, cross-entropy, a constant learning rate (`--lr-schedule cosine` and `--lr-warmup` are computed on the host in double and are not held to it). There it holds for a Windows default build, a `PORTABLE_MATH=1` build, a strict build (`make T3=1`) and, since the rope table change below (R8.30), a Linux default build (measured with gcc 13.3). It does not hold on Phi-3.5 mini (head dimension 96, LongRoPE), where a portable-math build still trains an adapter of its own and the cause is not found; R8.30's entry has the numbers.
    - The rest of a Linux default build's host math is still the C library's (`--caps` reports `"math": "libc"`), so on another model, compiler or C library its adapter can be within rounding of the strict build's and not its bytes.
    - A default build's fresh adapter can change once, the CPU trainer's included. Its init scale 1 / sqrt(n) is now computed as the strict build computes it: on Windows it had come from a fast reciprocal square root under `-ffast-math`, one bit off at n 2560 (Qwen3-4B's Q, K, V, gate and up). The strict build's adapters do not change.
    - A training record made by an earlier default build does not replay on this one: `runner attest replay` refuses it before training, naming the field. A `--train-gpu` record never replays (`gpu-within-tolerance`).
    - A and B come back to the host once a step (66 MB on Qwen3-4B at rank 8); nothing is resident across steps.
    - A device failure in the middle of the optimizer's update is not undone in memory: the run fails at that step and writes no checkpoint of it.
    - The step log's gradient norms are the host's code on its copy of the gradients. They are not in the training record.
    - On a real model a training run is a trajectory: any two arithmetic variants drift apart at the 1e-3 level within a few steps. The documented tolerance against a CPU run (1e-4 over 4 steps) is shown on the test fixtures.
    - Two device classes measured: an RTX 5070 beside a Ryzen 7 7700X under Windows 11, and a CUDA slice (sm_120) under Linux; Qwen3-4B Q4_K_M.
  - **Scope of the resident step:** a dense model with every layer's own Q, K, V and O, a gated SiLU FFN, RMS norms without post norms, no biases on the attention's projections, adapters of rank 512 or less on the seven projections, and a window of at most 12288 rows (Qwen3, Llama and their kin).
    - Outside that scope, or when the planes do not fit beside the weights, the run says once why and takes the same kernels piece by piece.
    - A teacher's targets (`--train-teacher`) and `--train-logprobs` keep the head on the host.
  - **Measured on the RTX 5070 host** (Qwen3-4B Q4_K_M, the ToolUse training record's data, rank 8 on every projection, ctx 128, 20 steps, 8 threads, the median of steps 2 to 20, interleaved, 2026-11-18): 0.67 s a step against 1.79 s for the 1.20.0 release (d9b54174). Moving the head and the optimizer onto the device later did not slow it: 0.667 s against 0.679 s, 0.982x [0.977, 0.988] (8 interleaved pairs).
  - **The adapter does what 1.20.0's does:** on the record's full recipe (316 steps) it makes the exact tool call on all 29 held-out prompts at every checkpoint from step 20 to 316 (the base alone: 0.690).
  - **The new kernels compute each element as a strict build's host does,** so a strict build's `--train-gpu` adapter is the one it was before, byte for byte. On the recipe's 5 steps that is `dbb2f839...` in the strict build, the Windows default build and, since R8.30, a Linux default build.

- **Training receipts you can check** (R17.9): a training record says how the run can be replayed, and `runner attest` checks it. The six entries below are in the order a user meets them: the record, a replay (`runner attest replay`), an unlearning (`runner --unlearn` and `runner attest unlearn`), a lineage (`runner attest lineage`), one segment of a run (`attest replay --segment A..B`) and a random sample of segments (`attest replay --sample s --seed S`).

- **Training records (`.train.json`, `xyntetik.runner.train.v1`) say how a run can be replayed, with limits stated upfront** (R17.9, step a).
  - **Limits first:** `"determinism":"cpu-t3-exact"` is emitted only for CPU dense LoRA cross-entropy runs built with `T3=1`, where cross-ISA byte identity has been measured. `--train-gpu` emits `"gpu-within-tolerance"`; default builds and every other CPU objective or model family (`--train-dpo`, `--train-teacher`, `--train-full`, Gated DeltaNet `qwen35`/`clef`, and MoE) emit `"cpu-same-binary"` so a record never claims more than has been proved across machines.
  - **Additive replay fields:** `.train.json` adds `build.flavor` (`"t3"` or `"default"`), `build.commit` and `build.dirty` (exposed via `provenance_build_commit` in `src/provenance.c`), `no_bos`, `lora_scale`, explicit `kv_cache` (`"f16"` or `"f32"`), `resume_optim_sha256` (hashed from `<resume>.optim` before training so in-place resumes keep the starting hash), and `determinism`. No host paths or raw command line (`argv`) are emitted.
  - **Strict-build check per mode:** under `make STRICT=1 T3=1`, fixture runs confirm both run-to-run and `-t 1` vs `-t 3` thread-count byte identity for dense LoRA cross-entropy, `--train-dpo`, `--train-teacher`, `--train-full`, Gated DeltaNet (`qwen35`, `clef`), and sparse MoE (`moe-renorm`). Because `--train-dpo` (`src/dpo.c`: double `exp`, `log1p`), `--train-teacher` (`src/model.c`: double `exp`, `log`), and DeltaNet (`src/model.c`: `log1pf`; `src/clef.c`: `erff`) still call un-redirected `libm` functions and MoE/`--train-full` lack cross-ISA verification, all five keep `"cpu-same-binary"`.
  - **What decides the bytes is in the record (R17.9 second read):** `--rope-base` and `--rope-scale` changed a run's adapter in both builds, and `RUNNER_CPU_I8` and `RUNNER_CPU_I8_PREFILL` a default build's on Q8_0, with none of them recorded. Now `model_overrides` names the overrides that move a forward (`rope_base`, `rope_scale`, `yarn_factor`; `--mtp` moves none, training never reads the predictor), and `environment` names every `RUNNER_` variable the run started with outside a short inert set, and `XR_SSM_CHUNK` / `XR_SSM_SERIAL` (harness-only names, the variables GitHub Actions' runner sets on every job, `RUNNER_TRAIN_ROWS`, `RUNNER_TPOOL_SPIN`, the download and cache paths). Such a variable, a dirty build or an unstamped one keeps the word at `"cpu-same-binary"`, and `determinism_reasons` says why.

- **`runner attest replay RECORD` verifies `.train.json` training receipts by deterministic CPU replay, with explicit scope limits first** (R17.9, step b).
  - **Limits first:** Cross-machine byte replay applies only to strict `T3=1` CPU dense LoRA cross-entropy records (`"determinism":"cpu-t3-exact"`; `T3=1` costs 27% to 41% extra wall time on 4B CPU runs); `--train-gpu` (`gpu-within-tolerance`) is refused; `"cpu-same-binary"` records (default builds, DPO, `--teacher`, `--train-full`, DeltaNet, MoE) replay only with `--allow-same-binary` on the exact matching `build.binary_sha256`; the auditor must hold the exact base model and training data; replay verifies provenance rather than adapter quality.
  - **Fail-fast pre-flight:** Before loading weights or running training steps, `runner attest replay` checks `schema_version`, record signature (`--trust-key`), `determinism` / no GPU `products`, `runner` version, `build.flavor` / `build.commit` or `build.binary_sha256`, and all cited input SHA-256 digests (`base`, `data`, `from_adapter`, `resume_optim_sha256`, `teacher`, `evals`), locating files beside `RECORD` via `lineage_relocate` (`src/lineage.h`) when flags are omitted.
  - **Execution and verdict:** Runs CPU training from the parsed receipt into a temporary file, unlinks the temporary artifact, and prints `VERIFIED <path> sha256 <hex>` (exit `0`) or the first non-matching field `MISMATCH <field>: expected <want>, got <got>` (exit `2`).
  - **The record alone decides the replay (R17.9 second read):** the model overrides (`--rope-base`, `--rope-scale`, `--yarn-factor`) are applied from the record's `model_overrides`, and one the caller passes that differs is refused before training (`MISMATCH model_overrides.rope_base`). The replayer's switches (the `RUNNER_` ones outside the inert set, and `XR_SSM_CHUNK` / `XR_SSM_SERIAL`) must be exactly the record's `environment`, either way, or it is refused before training (`MISMATCH environment`). A `cpu-t3-exact` record needs a clean stamped commit on both sides (`MISMATCH build.dirty`, `MISMATCH build.commit`), and one that names a switch or a reason is refused. Before this, a replay with `--rope-base` on its command line printed VERIFIED for a recipe the record did not hold.

- **Exact unlearning as a retrain with a receipt: `runner --unlearn PARENT.train.json --drop D.jsonl` and `runner attest unlearn`** (R17.9, step c).
  - **Limits first:** this is the plain retrain, retraining-equivalence, which is what "exact unlearning" means in the literature. SISA and its family make that retrain cheaper; that is step d, cheaper replay. The unlearned adapter is byte for byte the from-scratch run with the parent's recipe on the retained rows, across machines only in a strict `T3=1` build. The recipe is counted in steps, so the retained rows are seen in another mix: nothing is claimed against the parent adapter. D is in the record by sha256 only, and for a short or guessable row a hash is not secrecy. It proves what the adapter was trained on, not that the base or the retained rows hold nothing of D, not that the parent or its outputs are gone, and nothing about quality. A fresh cross-entropy run on JSONL rows only: a teacher, DPO, a continued or resumed run, evals, a kill rule and a text corpus are refused by name.
  - **The run:** `--unlearn` takes the parent record's recipe, switches and model overrides (the reader `attest replay` uses), and the base from `-m`. `--train` must be the parent's data, by sha256. It removes every occurrence of D's lines, byte for byte, keeps the rest in order in `OUT.retained.jsonl`, and trains on that. The record's data is the retained file, plus `unlearn`: `parent_record` (path, sha256), `dropped_sha256`, `dropped_count` (rows removed) and `dropped_distinct` (lines D lists, so one listed line that took out three rows shows).
  - **The audit:** `runner attest unlearn RECORD --parent-data DATA1 --dropped D` checks, before any training, that the parent record is the one named, DATA1 is its data, the record has the parent's base and every recipe field, switch and model override, D is the dropped set, and DATA1 less D is the record's data with the same counts. A D that drops every row is refused before anything is written. Then it replays as `attest replay` does. `MISMATCH unlearn.<field>` names the first that is not.

- **`runner attest lineage` walks an unlearned adapter's chain, through its parent record** (R17.9).
  - **Limits first:** the parent link is checked as a record. It must be on disk, the record the unlearn record names by sha256, and itself a lineage record. Its output is not an input of the unlearned run, so no output link is checked for it. A chain is walked at most 32 links deep (an input and its record are two); past that it is BROKEN, whatever kind its links are.
  - **What it does:** after a train record's inputs, `unlearn.parent_record` is walked as the record it names. A line names it with the dropped rows and lines (`unlearned from: a1.gguf.train.json (dropped 2 rows of 2 lines, ...)`). A missing or changed parent is BROKEN, exit 2, and so is a parent link without a sha256: a link without a hash is not a link. The walk keeps the records on its path by sha256, so a record that is its own ancestor (two records citing each other by path, with no hash) is BROKEN as a cycle instead of running into the depth bound.
  - **Tests:** `tests/test_lineage_unlearn.py`: the chain from A2 to A1 to the base, a changed and a missing parent, a cycle, and 40 records chained by exact sha256. Each failed before this change.

- **`runner attest replay RECORD --segment A..B` re-runs one segment of a training run and checks it byte for byte, and a `--save-every` run's record commits to every checkpoint it wrote** (R17.9 step 4).
  - **Limits first:**
    - A sampled audit is probabilistic: a re-run segment proves that segment only, and an unchecked segment is unproven.
    - The sample has to be the auditor's, drawn after the record is fixed.
    - Byte-exactness removes the tolerance that forged proof-of-learning chains used (Zhang et al. 2022, Fang et al. 2023). It does not remove the sampling gap.
    - Exact across machines only for strict `T3=1` CPU records.
    - A record of a run with a teacher, DPO, `--train-full` or a resumed run is refused for segments by name.
  - **The record:** `checkpoints` lists each numbered checkpoint (step, rows consumed, the sha256 of the adapter and of its `.optim` sidecar). `checkpoint_chain` hashes them in order from `h0`, a hash of the record's own bytes before the chain, so the list cannot be moved to another run's record.
  - **The audit:** `--segment A..B`, in order:
    1. checks the chain's head and `h0`;
    2. checks that the step-A files beside the record are the ones it names, before anything trains;
    3. resumes with the record's whole recipe and stops after B;
    4. compares every checkpoint in between.
  - **Measured (2026-11-18, T3 build):** a run resumed from a checkpoint is the uninterrupted run byte for byte at every later checkpoint, with warmup and a cosine schedule, at another thread count, with an eval set, and on Qwen3-0.6B (where segments 2..4, 0..1 and 1..3 verify).
  - **Tests:** `tests/test_train_segments.py`. The record and its chain, every refusal, and the resume gate, which runs in CI's T3 job. The red commits came first.

- **`runner attest replay RECORD --sample s --seed S` replays s randomly drawn segments of a training run, and prints the draw so a third party can redo it** (R17.9 step 4b).
  - **Limits first:**
    - The printed probability is a bound for random draws by an auditor: if k of M segments are false, s random segments miss all of them with probability C(M-k, s) / C(M, s).
    - It holds only for a seed chosen after the record was fixed and kept from its author.
    - It proves nothing about the segments not drawn, and an auditor who always picks the same segment proves that segment only.
  - **The draw:** segment j is ranked by sha256(`xyntetik.runner.train.sample.v1|SEED|head|j`) with the record's chain head, and the s lowest are replayed, each by `--segment` in its own process (the first from the run's start, as a full replay). The seed is 32 to 128 hex digits or `os`, and never read from the record.
  - **The output:** `--report FILE` writes the audit as JSON (`xyntetik.runner.sample.v1`), beside its target and moved over it whole. It never replaces a file that is not a sample report. A segment that could not be replayed is ERROR (exit 1), not MISMATCH. The record's own checks run once, before the draw.
  - **Refusals:** no seed, a short or non-hex seed, `--sample` with `--segment`, s outside 1..M, `--seed` or `--report` without `--sample`, and everything `--segment` refuses.
  - **Tests:** `tests/test_train_segments.py`. The draw recomputed in Python; another seed and `--seed os`; a forced draw of the first interval; s = M with the report; every refusal. Red first.

- **Hostile-record hardening for `runner attest replay`, `runner attest unlearn`, and `runner attest lineage`** (R6.94).
  - Extracted training record parsing, replay pre-flight, and unlearning splits into `src/train_record.c` and wired the `train_record` libFuzzer target (`files` CI group) and `tests/test_hostile_records.py` (`sanitized-cli` ASan+UBSan job).
  - Integer fields (`unlearn.dropped_count`, `unlearn.dropped_distinct`, `seed`, `record_int`) require exact integer JSON literals in bounded ranges and `train_record_jv_same` compares parsed numeric lexemes/flags, preventing UBSan `float-cast-overflow` (`1e12`) and false `VERIFIED` verdicts from truncated floats (`1.9`, `2.0`).
  - `unlearn_split` rejects embedded NUL bytes and compares rows length-first with `memcmp`, eliminating NUL-truncated `strcmp` aliasing and per-line heap allocations.
  - Record-cited paths in `src/train_record.c` and `src/lineage.c` (`lineage_relocate`, `walk_input`, `walk_record`) are restricted to safe local basenames without path separators, traversal, `:`, or control bytes (with `MANUAL.md` updated for the legacy full-path refusal and `16 MiB` limit), checked without following symlinks on both files and automatically resolved `teacher/` directories (`plat_stat_nofollow` / `safe_dir_nofollow` / `envelope_cited_regular_sha256`), and formatted with overflow-checked bounds; `record_read` refuses non-regular files and `receipt_signature_check` checks embedded NULs and the closing tail before JSON parsing.
  - `envelope_is_sha256_hex` validates every read `sha256` field as 64 hex characters across replay, unlearn, lineage, and envelope, and all terminal diagnostics from records, data files, and paths route through the single shared `envelope_print_safe` helper (plus `copy_safe_str` for envelope banners) across `src/train_record.c`, `src/lineage.c`, `src/envelope.c`, and the `attest` paths of `src/main.c`; every byte outside printable ASCII (`0x20`–`0x7e`) is written as `\xNN` (`\` as `\\`), blocking C0, C1 UTF-8 controls, bidi overrides, and invalid UTF-8 by construction.
  - **Limits:** a non-ASCII file name, record value, or data line appears `\xNN`-escaped in attestation and envelope diagnostics; legacy records that embed host paths or follow symlinks are refused as `BROKEN`/`MISMATCH`; lineage memoization caps at `4096` records (`16384` visits) and training records at `16 MiB`.
  - `replay_check_environment` restricts `environment` keys to tracked training switches and permits `"(set)"` only on credential variable names (`KEY`, `TOKEN`, `SECRET`, `PASS`).
  - Training records are bounded to `16 MiB` before reading/parsing, with object type checks (including `full_weight` as `J_OBJ`), `eval`/`kill` consistency, unlearn mode/`.jsonl` eligibility, hyperparameter checks, and non-empty retained checks ordered ahead of large reads/splits and `.retained.jsonl` creation on both `attest unlearn` and the `--unlearn` producer.
  - `src/lineage.c` memoizes completed non-cyclic DAG nodes up to `4096` records (`16384` total visits), failing closed as `BROKEN` rather than falling back to exponential re-walks, and bounds eval sidecar and unlearn summary counts with `lineage_safe_count`.

- **The rope position table is computed the same way in every build, so a default build's output can change once in its last bits, and a Linux default build now trains the strict build's `--train-gpu` adapter** (R8.30).
  - **Limits first:**
    - Output bytes can change once for a model with rotary positions, on the CPU and on the GPU, in every build but a strict one (`make T3=1`): the table's last bits change, and everything after it with them.
    - Which tables move depends on the build. A libc-math Linux build (the Linux default): every rope table, since its `powf` was the C library's vector one. A portable-math build (`PORTABLE_MATH=1`; the Windows default) and a macOS default build: mostly tables whose head dimension is not a power of two, because the exponent's division was open to `-ffast-math` there. Measured with Apple clang: a default build moves no entry at dimensions 32, 48, 64 and 128 for bases 10000 and 1000000, and at dimension 256 one entry of 128 at base 10000 and none at base 1000000; 7 to 31 entries at dimensions 80, 96, 160 and 192; and one or two at base 500000; a `PORTABLE_MATH=1` build moves entries at dimensions 48, 80, 96, 160 and 192 (15 of 48 at base 10000, dimension 96; seven at dimension 48). A Windows default build is not measured in this entry.
    - Four pinned replies moved, all on Linux default builds and each bisected to this change: `trinity-nano-preview-q8_0` on the CPU, `deepseek-v2-lite-chat-q6_k` on the CPU, and `empero-qwen3.8-35b-a3b-distill-q6_k` on the CPU and on CUDA. Their pins are recorded again with the release.
      - trinity-nano-preview: its first 42 tokens are unchanged; at the next one the top two candidates were 0.001 nats apart after the change and 0.007 before, in the other order, so the reply continues "Mercury has no atmosphere" where it had "Mercury is a rocky world". It still names the fact the gate asks for.
      - deepseek-v2-lite: its first 7 tokens are unchanged; at the next one the top two candidates are 0.00066 nats apart after the change and 0.00042 before, in the other order. Its CUDA cell matches.
      - the Qwen3.8 35B distill: 47 of its 48 tokens are unchanged, and the last one decides between two continuations ("...but it is" against "...but it possesses") that on the CPU are 0.027 nats apart after the change and 0.12 before, in the other order. CUDA is the mirror image (0.12 apart after the change, 0.027 before), so the two pinned replies swap between the CPU and CUDA. This is a close pair, not a near-tie: by token 46 the two builds' log-probabilities already differ by 0.006 to 0.15, more than on any other model read. It is a mixture-of-experts model.
      - Of the 92 Linux cells (CPU and CUDA), 55 are read: 51 match and these 4 moved. The other 37 wait for their model files; the release notes name them, and a cell that moves is recorded again after the release.
      - This change moved no pinned reply on Windows (54 cells) or on the four macOS Metal cells that could be run (one of them Phi-3.5 mini at head dimension 96).
    - A persisted prefix store, automatic preamble snapshots and session images made by an earlier release are misses or resume their own rows only, as after any change of the source revision (their keys carry it).
    - The training claim is one model: Qwen3-4B Q4_K_M (head dimension 128), cross-entropy, a constant learning rate. There a libc-math Linux default build now trains the strict build's adapter, measured at this change on gcc 13.3 (5 steps dbb2f839..., 20 steps 3db68802..., step 1's loss 0.676281) and before it with the portable function at the two sites on gcc 15.2. The rest of a libc-math build's host math is still the C library's.
    - It does not hold on Phi-3.5 mini (head dimension 96, LongRoPE): after this change a portable-math build still trains an adapter of its own there (1299e00f... against the strict build's 1113eaf1..., step 1's loss 0.719505 against 0.719605; before the change 0.719248). Its loaded rope tables are bit-equal between the two builds after the change (15 of 48 entries differed before), and the host's rope of Q and K is excluded as the cause; what still differs is not found. So R8.24.1's claim, that a portable-math build's `--train-gpu` adapter is the strict build's, is a claim about the measured model, not about every model in the resident step's scope.
    - The other load-time constants of the rope setup (the frequency factors, linear scaling, the YaRN correction and attention factors, which call `logf`) are as they were, and so are the sines and cosines each back end takes of the angles.
  - **What was wrong:** `rope_setup` filled the model's inverse-frequency table, base^(-2j/dim), with `powf` in a loop. Under `-ffast-math` gcc vectorizes that loop into the C library's vector `powf` (`_ZGVbN4vv_powf` and its wider forms), whose last bits are not the scalar function's, and the exponent's division is free to become a multiplication. So a Linux default build's table differed from a strict build's, depended on the installed C library, and moved step 1's loss of a `--train-gpu` run by 2.6e-4 relative (0.676102 against 0.676281), which is why such a build trained another adapter than a strict build.
  - **The fix:** `model_rope_inv_freq_fill` computes both tables (the model's and gemma's local set) with the exponent as written and the portable power function's steps, in functions held to a strict build's arithmetic in every build. The tables are computed once at load: no cost per token or per step.
  - **The mechanism, corrected:** those functions (the trainer's host scalars since R8.24.1, now the rope tables too) were under a precise attribute. On clang that was not enough: `float_control(precise, on)` leaves contraction on, and under `-ffast-math` clang honors no pragma for it, so the functions' multiply-adds were fused where a strict build's are not. Their rounded float results had hidden it; the double log showed it (0x1.3cf2660224e72p+4 against a strict build's ...73 at the float 0x1.7e4fbep+28). Every product that feeds a sum in them is now rounded first by construction (an empty asm on the product, as `PM_IN_ORDER` does for a sum's order), on every compiler. gcc builds already had contraction off there.
  - **Tests:** `test-train-gpu` (no device needed, so every CI host runs it) holds the table at six bases and thirteen dimensions to the digest a strict build gives, and in a strict build to that build's own `powf`; and it holds the strict log at the input above to the strict build's value. The table check failed before the fix in a default build and in a `PORTABLE_MATH=1` build (Apple clang: digests c5d3092ed97d83a2 and 2b7611e87195f1bb against 5e85efccb2d74f26 for the first eleven dimensions), and the log check failed on clang in every build.
  - **Measured:** a libc-math Linux default build (gcc 13.3) at this change: step 1's loss 0.676281 and the strict build's adapters after 5 and 20 steps on Qwen3-4B (dbb2f839..., 3db68802...); before it c8132a46..., byte for byte what a second libc-math build (gcc 15.2, glibc 2.39) gave, which reached the strict build's adapters with the portable function at the two sites. The gate fails before the fix on a Linux default build (digest 92482271606792f6), a Windows default build and a macOS `PORTABLE_MATH=1` build (2b7611e87195f1bb) and a macOS default build (c5d3092ed97d83a2), and passes after it on all of them and on their strict builds. Pinned replies: on Linux default builds 51 of the 55 cells read match and four moved (above); the fix moved none of the 54 Windows cells and none of the four macOS Metal cells that could be run.

- **A Windows build takes the portable math by default, so one `runner.exe` gives the same reply on every Windows host; a portable-math build's softmax exp now vectorizes** (R6.85, R6.86, R6.106).
  - **Limits first:**
    - Windows replies change once. The same prompt can give a different reply from this release on than from the 1.20.0 release and before, because the last bits of every `exp` and `log` change. At the change, on an RTX 5070 host, the portable build matched 27 of the 29 Windows CPU cells' pins; `minicpm5-2b-q4_k_m` and `trinity-nano-preview-q8_0` moved, and their Windows pins were recorded again. Read again on 2026-11-20 with the release recipe's build, 53 of the 54 Windows cells match their pins; the one that does not, `trinity-nano-preview-q8_0` on the CPU, was moved by the CPU prompt route (R3.60's entry) and is recorded again.
    - A Linux or macOS default build is unchanged by this: it keeps the C library's math, and its objects are byte-identical in what these changes touch. (Its rope table changes for another reason, R8.30's entry.)
    - A Windows default build's rope table also changes (R8.30's entry: its table check failed there before the fix; which head dimensions move is not measured on Windows). No pinned Windows reply moved by that.
    - A strict build (`make T3=1`) can move in the last bits on a platform whose C library differs from `src/pmath.h` for these inputs. It now replaces the C library's `expf`, `logf`, `sinf`, `cosf`, `tanhf` and `powf` in every unit, as MANUAL.md always said; before, SiLU, sigmoid, softplus, the attention temperature, CUDA's host-side MoE router softmax and Clef's softmax kept the C library's. On an Apple M1 the four test fixtures score byte-identically before and after, on the CPU and on Metal.
    - In every build, a signaling NaN reaching the portable `expf` now comes back quieted, as the C library answers. Arithmetic never makes a signaling NaN; only stored bits can be one.
  - **Why Windows:** a default Windows build called the C runtime's `expf` and `logf` under `-ffast-math`, and `ucrtbase` versions differ in the last bits. The published 1.7.1 and 1.20.0 binaries gave a different trinity-nano reply on the RTX 5070 host than the pin recorded on another Windows host: same build, different bytes.
  - **Cost:** the prompt cost of the portable math was within the owner's 5% line on each of three files at both ISAs (the RTX 5070 host, 2026-11-18).
  - **Which math a binary has:** `runner --caps` and the server's build fields (`/health`, `/v1/capabilities`, `/v1/provenance`) answer `"math": "portable"` or `"math": "libc"`. The `/v1/capabilities` shape gains this field, and the TypeScript client's `Provenance` type names it. `runner --version` is unchanged.
  - **Switches:** `make PORTABLE_MATH=0` builds the C runtime's math on Windows, as before. `make PORTABLE_MATH=1` opts in on Linux and macOS. The switch is applied with `override`, so a release that sets `CFLAGS` on make's command line still takes it.
  - **The portable exp vectorizes:** the attention softmax's exp runs in a vector loop of its own, and the sum after it keeps its order. A portable build's softmax gives the output it gave before, bit for bit, and every float gives the bits of the `expf` it replaced (all 2^32 inputs checked by `make test-pmath-expf-all` and `test-pmath-expf-all-default`). With gcc 13 that loop had stayed scalar. On one x86-64 CPU at -march=native, gcc 13's exp loop took 3.31 to 3.43 ns an element before and 0.52 to 0.54 after, and the whole softmax 3.75 to 3.86 and 0.97 to 0.98.
  - **Tests:**
    - `make test-portable-imports` reads every object `runner` links and fails on an import of any of the six or a fused `sincosf`; the Windows CI job runs it at the release's own flags.
    - `tests/test_build_math.py` checks the math a binary reports, in the root test batch on every platform.

- **The sampler never picks a token whose logit is NaN, in any build** (R6.91).
  - **Limits first:** a NaN logit is a defect upstream; it is given no probability rather than refused, so generation goes on from the finite logits. If every candidate is NaN there is no distribution: the lowest id is returned and the sampler says so once on stderr. Picks for finite logits are unchanged, bit for bit (below).
  - **What was wrong:** the candidates' order already put a NaN last, but the softmax took `expf(NaN - max)` for it. The sum and every share turned NaN, the roulette walk never reached its draw, and the walk fell onto the last candidate, the NaN token. A strict build (`T3=1`'s float flags) picked it at every RNG state; `-ffast-math` hid it in the default and portable builds. The head fast path (vocabularies of 4,096 or more) summed the whole vocabulary the same way, and its max started at a NaN when the first logit was one.
  - **The fix:** a NaN candidate's mass is 0, by the sampler's own bit test (which `-ffast-math` cannot fold away), at every sum: the softmax, the head path's total and its admission, and the constrained path's sums. A finite logit's mass is the same `expf` it always was.
  - **Tests:** `make test-sample-nan` (in `test-gates-core`) compiles `tests/test_sample_nan.c` three ways: the default flags, a portable build, and `T3=1`'s strict flags. No build picks a NaN token over 1,000 RNG states each in five cases. These cover `[0, NaN]` and `[NaN, 0]` with top-k 2, a NaN among three, the full-sort path and the head path; the strict build failed all five before the fix. The control: the digest of 1,200 finite picks is the same in all three builds, and equals that of the sampler before the fix (main 6e035a77), compiled the same way on the same machine.
  - **Two edges, from the review:** with every logit NaN on the head path and top-p or min-p on, no candidate was admitted and the walk ran over zero candidates, reading before its array; it now retreats to the full sort, which applies the all-NaN rule. A walk whose shares sum short of 1 by an ULP fell off the end onto the last candidate even when that was a NaN with no mass; it now lands on the last candidate that has mass (with every candidate's mass above 0, the same one as before). The head path's retreat freed its array twice, a double free older than R6.91 that only a walk falling off by an ULP reached; it is freed once. `make test-sample-nan` adds both cases, a NaN at index 0 on the head path, and an AddressSanitizer build (not on Windows).

- **On the CPU a prompt's bits no longer depend on the batch size** (R3.60).
  - A prompt is fed in chunks of `-b` rows. A chunk's short tail, and a MoE expert that a chunk gave fewer than 8 rows, used to take another arithmetic than the rest of the prompt, so the logits after a prompt moved in their last bits with `-b`, with where the chunks fell, and with how much of the prompt the prefix cache had kept. On a CPU-only run every product of a prompt's feed now takes the same batch route at every width, so any `-b` of 2 or more gives the same bits; decode is unchanged. A prompt repeated from the prefix cache now gets the cold feed's bits too.
  - A scoring request's rows are not reused as a prompt's. Echo, `prompt_logprobs` and `/v1/decide`'s scored tokens are fed on the decode route. Before this, a normal request that extended such a prompt kept those rows, through the slot or the shared tier, and read a decode-route prefix under its new tokens. The engine now marks the first row a scoring feed wrote. A normal request keeps the slot's rows only below the mark, and nothing at or past it is published, pinned as a named context or saved as a preamble snapshot. A decide's state is still reused by the next request; its scored tokens are fed again (`prompt_reuse` says `scored_rows`). A persisted prefix store and automatic preamble snapshots from earlier releases are misses, fed again, as are ones of another route: the store's keys and the snapshot's name carry the route identity of their rows (the model's route record with the compiler's version and the source revision, the switches set, the prompt pass: on the CPU `-b 1` against `-b 2` and up; a GPU run's own width; on CUDA the routes the instance runs, a pinned one included (the moe-limb entry); and for a dirty build the identity of its running image (R20's entry)), which the model key never did. So a change of the recorded compiler, source revision or build profile makes a persisted store and automatic snapshots misses and session images resume their own rows only; an identical clean rebuild need not miss. Rows across a device's fallback to the CPU, even one during a feed, are never published, pinned or exported. A recurrent entry capped at the mark is not published. Rows loaded from disk whose provenance is unknown serve only the request that asked for them: a session image of version 1 or resumed into another route (images are now `runner.session.2`, with the route and the mark, which a reader of version 1 refuses), and an imported named snapshot, which only a request naming its context forks and the persisted store does not keep. Generated tokens, and an explicit resume, keep their rows as before.
  - Measured, small batch first: on gpt-oss-120b MXFP4 (CPU, 26 threads) the prompt read 1.146x as fast at `-b 64` and 1.084x at `-b 512`. On an Apple M1 the dense CPU prompt cost read 0.994x at worst (SmolLM2-1.7B Q4_K_M, 11 rounds). Identity held at `-b 64` against `-b 512` on gpt-oss-120b (two prompts) and on a dense file (seven lengths), each with a live control.
  - Not moved: the Apple GPU and CUDA keep their routes, their CPU-resident layers and host experts included. A version that changed the Apple GPU too read 0.952x on a short prompt, under its 0.97x line. Echo (`prompt_logprobs`), option scoring and `--score` keep the decode step's numbers, and so does `-b 1`, which reads a prompt one token per forward on the decode route: the trainer's numerics, which the GRPO loop's `-b 1` server is held to. CPU prompt logits differ from earlier releases in their last bits; no greedy token changed in any of this change's own reads.
  - **One pinned reply moved that those reads did not cover:** the Windows CPU cell `trinity-nano-preview-q8_0`, at a near-tie. The first difference is at byte 194: the old pin read "...closest planet to the Sun, Mercury is a rocky world", the reply now reads "...closest planet to the Sun, known for its extreme temperat..."; it still names the fact (Mercury). It was found by a first-parent bisect of the 35 merges after the pin's commit, each built with the release recipe (`tools/release-make`: `-O3 -ffast-math -march=x86-64-v3`), and its pin is recorded again from such a build. The other 53 Windows cells match their pins with that build.

- **On GCC builds, a recurrent layout's state after a prompt no longer depends on where the prompt's chunks fall** (R3.78, R3.76). R3.60's width claim now holds for Mamba-2 and Nemotron-H too.
  - **Limits first:** the difference was in the last bits only. The SSD state differed by up to 5.8e-11 and Nemotron-H's conv ring by up to 3.0e-08, and in the runs on a Linux CUDA host no greedy token moved. No difference was seen on clang builds (macOS).
  - **What was wrong:** a one-row prompt chunk runs the serial SSD core and a wider chunk the chunked core, and the two are meant to be bit-identical. On GCC their precise-math attribute (`optimize("no-fast-math")`) left floating-point contraction on, so on an FMA host the two loops fused `a*b+c` differently. A prompt whose last chunk had one row (n = k*b + 1) then ended in another state than one pass. R3.76, the Windows-only chunked-against-serial divergence, has the same cause.
  - **The fix:** the GCC branch of `SSM_PRECISE` also turns contraction off (`fp-contract=off`). On clang the same tests showed no difference between the two cores; that is a measurement of the builds tested, not a property of clang's precise mode, which leaves contraction on (the rope table entry above says what was found there).
  - **Tests:** test-prefill-batch-identity gains the repo's four recurrent fixtures and gate 17, which compares the recurrent state after a one-row-tail prompt (65, 129 and 193 tokens at -b 64) against one pass. Gates that cannot apply to a recurrent layout skip with their reason. Red on CI's GCC builds first.

- **The CPU route's default prompt batch rises from 64 to 256 on a machine of 6 GB or more** (R3.74), after R3.60 made a prompt's rows the same bytes at any width.
  - **Limits first:**
    - `512` is not the CPU route's default: read on an RTX 5070 host's CPU (Qwen3-4B Q4_K_M resident, `-b 512` over `-b 256`, 10 interleaved pairs a size, 2026-11-20) it was 1.0116 [0.9923, 1.0351] at 193 tokens (not resolved), 1.0196 [1.0137, 1.0237] at 1387 (2.0% faster) and 1.0083 [0.9490, 1.0190] at 2048 (not resolved), for about 36 MiB more committed memory. So the CPU route stops at `256`, and `--gpu auto` on a CPU-only host of 12 GB or more keeps the `512` it already ran.
    - Below 6 GB the CPU route keeps `64`.
  - **What changes:** `--gpu off`, `-ngl 0` and every session-image run (which runs on the CPU) take the RAM rule `--gpu auto` already uses, capped at `256`. One function, `model_batch_default`, serves the load and the preflight estimate.
  - **What does not:** the bytes. A session image or a KV snapshot written at `-b 64` continues with the same bytes under the new default, and the reverse (`tests/test_batch_default_widths.py`). `--gpu auto` is as it was.
  - **Measured:**
    - **Windows, an RTX 5070 host's CPU** (Qwen3-4B Q4_K_M resident, the default 256 over `-b 64`, 10 strictly interleaved pairs a size, 2026-11-20):
      - 15 tokens 1.0137 [0.9872, 1.0382], not resolved: no difference shown;
      - 193 tokens 1.1074 [1.0729, 1.1602] (the paired estimate over the 10 pairs, not the quotient of the arms' rates, 79.28 and 87.23 tok/s);
      - 1387 tokens 1.0592 [1.0450, 1.0961].

      Decode was unchanged at every size. Peak working set rose 17.2 MiB at 193 tokens and 24.0 at 1387. An earlier read of the 193-token prompt on the same host gave 1.0907 [1.0790, 1.1069], with 18 to 28 MiB more memory.
    - **An Apple M1, 8 GB, with a model that stays resident** (Qwen3-0.6B Q3_K_M, `--gpu off`, `-t 4`, 10 strictly interleaved pairs a size, 2026-11-19; the default there is 256):
      - 17 tokens 1.0097 [1.0003, 1.0191];
      - 204 tokens 1.0729 [1.0705, 1.0753];
      - 1391 tokens 1.0520 [1.0483, 1.0558].

      All three are resolved faster; at 17 tokens only barely. Peak RSS went 381 to 381, 404 to 412 and 533 to 544 MiB. Two system processes held about 92% of a core each through the run, the same for both arms. A first run under a heavier disturbance was unresolved at all three sizes (0.9694 [0.8637, 1.0880], 1.0296 [0.9528, 1.1125], 1.0197 [0.9233, 1.1260]).
    - **The same Mac with Qwen3-4B Q4_K_M** (2026-11-18), whose weights were not resident (peak RSS 1.6 to 1.9 GiB for a 2.5 GiB file): 2.6 to 2.9x faster, which is paging avoided, not compute.
  - **Pins:** a Mac CPU tier-smoke cell (lfm2.5-1.2b-instruct-q8_0) run at the new default matches its pin, which was recorded at `-b 64`.
  - `--help` and MANUAL give the default per route in one table; `--help` had said "free RAM", and the rule reads total RAM.

- **On CUDA, a qwen4exp prompt's rows are now a lone decode's bits: its BF16 hyper-connection mixers take split-K at prefill too, through a width-classed twin of the decode's split-K kernel** (R6.62). Limits: only BF16 tensors in the split-K shape (at most 1,024 rows of at least 2,048 values) on qwen4exp, the one architecture that allocates split-K. The bits are measured on one CUDA device class (sm_120); other classes rest on the PTX reading and CI's ISA check. Cost: on a qwen4exp fixture at the release file's mixer shapes, prompt speed is 0.659x (+0.95 ms a prompt token, 545 -> 359 tok/s), and about 4% is estimated on the release file. Its experts run on the host, so the mixers are a much smaller share of a token there.
  - qwen4exp decodes such a tensor through `k_mv_bf16_splitk`. A prompt's product of it took the small-batch twins (2 to 8 columns) or BF16's own tile (more), which are twins of the plain batch-1 kernel, not of split-K. So a prompt's rows differed from the decode's in their last bits: 85 to 100% of a mixer's values at every width from 2 to 64, up to 5.96e-07.
  - `k_mv_bf16_splitk_b` and `k_splitk_reduce_b` run the batch-1 split-K arithmetic for up to 16 columns a pass: the same split count, the same per-thread order, and the same tree (its last five levels as warp shuffles with the same pairs), with the weights read once a pass. A prompt's split-K tensor goes through them, and a lone last column through the batch-1 call. One predicate (`mv_tile_is_twin`) keeps BF16's plain tile and twins away from split-K tensors in every prefill route, and in the route table (`gpu_prefill_route_shape`).
  - `make test-prefill-bits` covers it on three qwen4exp fixtures (BF16 mixers 2,048 -> 16, 2,048 -> 4 and 2,048 -> 512, the last filling the partials buffer at 16 columns), through a test-only hook (`gpu_test_mv`). A 1,024-wide control never takes split-K and stays equal at every width.

- **Gemma 4 auto tool turns can return multiple native calls** (R6.111) when `parallel_tool_calls` is true or omitted, instead of stopping after the first call. The grammar admits up to eight calls, including after prose or reasoning; `parallel_tool_calls:false` keeps one call. Buffered and streamed replies preserve call order, distinct IDs and `finish_reason:tool_calls`.

- **Model rewrites (`--quantize`, `--merge-lora`, `--context-surgery`) and KV snapshots publish their output and provenance record together as a pair** (R6.112), under a sibling `<out>.publish.lock` file lock (`flock` on POSIX, `LockFileEx` on Windows). Any existing record is backed up first so a failed replace atomically restores the previous pair and preserves the new rewrite temporary, non-`EINTR` lock errors refuse cleanly (with one warning on file systems that do not support locking), and crashes in the narrow window between record and output replacement are detected as hash mismatches by `--lineage` and snapshot loading.

- **On Windows, a writer no longer gives up on the publish lock when it meets the previous holder's lock file being deleted, and a lock that cannot be taken says why** (R6.118).
  - **Limits first:** the wait is bounded at about 4 to 6 seconds (400 tries; a sleep rounds up to the system timer's tick); past that the writer fails as before, with its destination unchanged, now naming the step and the system's error. The failure this removes was always a safe one: nothing was written. Seen once in a two-writer test on a hosted Windows runner (Windows Server 2025), then reproduced there under contention; other platforms take another code path.
  - **What was wrong:** the holder of the lock that pairs an output with its record deletes the lock file as it releases it. Another writer's open of that file can be refused with access denied (Windows error 5) for a moment while that happens. The lock waited for that only under a further condition (an attributes query on the path had to succeed) and for 50 tries; under contention that was not enough: with eight takers of one lock, 214 of 1,200 takes failed with `cannot lock ... for publish`, where every one should have waited. Mutual exclusion itself held (no two takers ever held the lock at once).
  - **A first reading that was wrong:** that a lock file deleted while another handle holds it stays in a delete-pending state that refuses opens. A test with two controls showed that on this system such a file is NOT refused. The refusal appears only in the short window of the delete itself, which the contention test hits.
  - **The fix:** the open is retried on access denied alone, 20 times at 1 ms and then at 10 ms, 400 tries in all, about 4 to 6 seconds.
  - **Diagnostics:** when the lock cannot be taken on Windows it now prints the step that refused and the system's error code, which is how the cause was read.
  - **Test:** `test-kvsnap-replace` gains a Windows case: eight threads, each with its own handle as processes have, take and release one lock 150 times each; every take must succeed and no two may hold it at once. It failed before the fix (986 taken, 214 failed, 0 overlaps).

- **Atomic temporary file creation across outputs ([`R6.101`](docs/specs/R6-index.md)):** added `plat_fopen_partial()` using `plat_fopen_new()` (`O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW` on POSIX; `CREATE_NEW` on Windows) with 64-bit random hex suffixes (overridden in tests via `RUNNER_TEST_PARTIAL_SUFFIX`), updated all 12 atomic output sites (`.optim`, `--report`, full-weight variant `.tmp-*`, LoRA checkpoint, prefix cache, prefix export, KV snapshot manifest + `plat_replace_file()`, `--transcript`, `--sign-record`, `--quantize`, instance registry + stale sweep for `.json.tmp-*`, tray config), and added planted-symlink, two-writer, and Windows-visible manifest replace tests ([MANUAL.md](MANUAL.md), [docs/lora.md](docs/lora.md)).

- **A dirty build's persisted identity holds its binary's sha256, so two dirty trees at one revision no longer share stores and snapshots** (R20).
  - **Limits first:** on a dirty tree, every rebuild misses the persisted prefix store and the automatic preamble snapshots, and session images resume their own rows only. Restarts of the same dirty binary still reuse. A clean build's identity is unchanged (compiler, revision, profile), so an identical clean rebuild shares. If the binary cannot be hashed, a dirty build gets a value of its process alone and reuses nothing persisted.
  - **What was wrong:** the route identity ([#923](https://github.com/Joakimpalm-Zen/xyntetik-runner/pull/923)) held the source revision and a dirty mark, a boolean, so two different dirty trees at one revision aliased. The identity of the image the process is RUNNING now joins it, taken once at start and only for a dirty build: on Linux the sha256 of `/proc/self/exe`, on macOS the loaded main image's LC_UUID, and on Windows the PE build id the linker writes, read from the loaded image (all three from the running image, not from a file a path names); elsewhere a value of the process alone, said once on stderr. So a dirty process whose executable's path is replaced while it starts keeps its own identity (`tests/test_route_identity_running_image.py`).
  - **Test:** `test-prefill-batch-identity` gate 16. Two dirty builds of one revision with different binaries are two identities; it failed before this change. Live control: two identical clean builds share one identity.
  - CI's Windows job shows that the Windows id follows the linked content (`tests/test_pe_buildid_link.py`).

- **Retry `waitpid` on `EINTR` in `plat_spawn_wait_stdin` / `plat_spawn_wait`** (R6.100).
  - Updated POSIX `plat_spawn_wait_stdin` in [`src/compat.c`](src/compat.c) to loop `waitpid(pid, &status, 0)` on `EINTR` instead of failing with `-1` when a signal hits the parent while waiting on a child.
  - Added [`tests/test_spawn_eintr.c`](tests/test_spawn_eintr.c) (wired into `test-gates-core`) exercising both `plat_spawn_wait` and `plat_spawn_wait_stdin` under periodic `SIGALRM` without `SA_RESTART`.

- **Log Metal `MTLCommandBuffer.error` details before CPU fallback** (R6.98).
  - Adds diagnostic evidence only and changes no fallback or test limit: when `MTLCommandBuffer` ends in `MTLCommandBufferStatusError`, [`src/metal.m`](src/metal.m) now reports `cb.error` (`domain`, `code`, `localizedDescription`) and `cb.label` (when present) in the one-time runtime-failure line before releasing the backend. Verified by mock-buffer and single-shot fallback tests in [`tests/test_metal_ownership.m`](tests/test_metal_ownership.m) and `make test-metal-fallback`.

- **Release and Windows CI builds carry a clean non-null source build stamp** (R6.99): (`build.commit` equal to the checked-out commit and `build.dirty: false` on `/v1/runner/provenance`): `.github/workflows/release.yml` installs `git` in MSYS2 so the Makefile's stamp rule runs on Windows releases, `Makefile` evaluates `git -c core.autocrlf=true diff --quiet HEAD --` on Windows so MSYS2 `git` agrees with Git for Windows CRLF checkouts instead of stamping `dirty: true`, and `ci.yml` verifies the release recipe's build stamp across Linux, macOS and Windows.

- **A CUDA gate whose device is up and whose kernel module did not load now fails with the driver's log, instead of skipping as if there were no device; `make ptx` refuses embedded PTX that uses a feature above its pinned version** (R6.90).
  - Found in R8.24.1. A kernel took a 336-byte argument struct and read only part of it. nvcc 13 annotated the parameter loads with `.pragma "used_bytes_mask N"`, which needs PTX ISA 8.3. `scripts/embed-ptx.py` pins the embedded string to `.version 7.8`, so the driver's JIT rejected the whole module ("a PTX JIT compilation failed"). ptxas took the raw 9.0 PTX, so nothing at build time saw it. `test-train-gpu` then printed "no CUDA device, skipping (not passing)" and exited 0, and so would every gate that skips when no device engages. On a CUDA host a module that never loaded passed them all.
  - `src/cuda.c` keeps the first failed module load with the CUDA error and the driver's JIT log, and prints each failure on stderr. The log comes from the load itself: it uses `cuModuleLoadDataEx` with an error-log buffer when the driver has it, so a failed load is not retried. The training module's failure used to print nothing. `gpu_module_failure()` returns the record.
  - `tests/gate_gpu.h` turns that record into a failure where a gate binary would skip. These skipped in silence before: `test-train-gpu`, `test-lora-grad`, `test-mvt`, `test-mvcanon`, `test-prefill-bits`, `test-tc-tol`, `test-i8-tol`, `test-mv-tol`, `test-attn-tol`, `test-moe-tol`, `test-kv-tol`, `test-gpu-identity`, `test-batch-identity`, `test-cuda-teardown`, `test-split-guard` and `test-shared-weights` (its device leak check).
  - `test-spec-identity` compared the CPU against itself after such a fallback, and now fails instead. `test-cuda-longrope` and `test-cuda-batch-columns` already exited 1, and now print the reason. The `test-cuda-batch-identity` recipe already failed on a skip but said only "skipped (no CUDA device)". `test-cuda-kvfp4` loads its own module and already failed.
  - **The switch.** Under `RUNNER_REQUIRE_GRAPH_CAPTURE=1`, the failure ends any process with exit 3, the runner's included. The switch is set by `make test`'s C gates (`test-gates-core`, `test-gates-batch`), the `test-cuda-*` targets, `scripts/cuda-gate.sh` (the scheduled CUDA gate, for every step) and `tests/test_lora.py` for its runner. `make test-python` does not set it yet, so its other GPU checks get the printed log and the old fallback.
  - **A device the build cannot use is still "no device".** A device below an image's minimum compute capability (7.5 for the compute_75 kernels, the documented GPU minimum; 8.0 for the compute_80 ones) cannot JIT that image. Before the load, `src/cuda.c` says so in one line, naming the device's capability and the build's minimum, and records no failure. A GTX 10-series or V100 card therefore skips the gates as it did before this change. `gpu_cc_usable()` (src/gpu.h) holds the decision, and `test-train-gpu` pins it with no device: 10 capabilities from 5.2 to 12.0, and gpu.h's minimum against runner.h's.
  - **The build-time check.** `scripts/check-ptx-isa.py` decodes each embedded string and fails on a feature above its `.version`.
    - It scans for the two features we know to need ISA 8.3, `used_bytes_mask` and `.b128`. CUDA 13.0's ptxas names the version for each.
    - `make ptx` also assembles each string with the pinned ptxas for its target, which catches any feature, listed or not.
    - `make test` runs the scan on the committed headers with a self-test, and the ptx-reproducible job runs the self-test against that ptxas. The self-test plants each scanned feature (a used_bytes_mask pragma, a `.reg .b128` line) in a copy of each header, and each must be caught.
  - `src/kernel_args.h` says how to keep kernel arguments: small and read whole, and checked on a CUDA host after `make ptx` to see that the embedded string loads.
  - **Gated:** red, then green, on an RTX 5070 (driver 610.88, Windows), and on a Linux CUDA host (gcc 16.2, merged with main).
    - `python3 scripts/check-ptx-isa.py --plant OUT src/kernels_ptx.h` writes the header with a used_bytes_mask pragma before its first parameter load. It is built in place of `src/kernels_ptx.h`.
    - On main, `test-train-gpu` printed "no CUDA device, skipping" and exited 0. With this change it fails with exit 1 and the driver's log ("line 519; error: Feature 'used_bytes_mask' requires PTX ISA .version 8.3 or later"). So does `test-mvt test.gguf`, and on Linux `test-cuda-batch-identity` exits 2.
    - Under the switch, `test-train-gpu` and `runner -m test.gguf` end with exit 3.
    - On the R8.24.1 header that failed to load, the scan names lines 818586, 818733 and 818885, the three lines the driver's JIT rejected.
    - The committed headers pass, and ptxas assembles both. On Linux the CUDA gate set passes 25 of 25, and `make ptx` gives byte-identical headers.
  - No effect on a module that loads, or on Metal and CPU builds.

- **`make cross-riscv64` builds again** (R6.86 follow-up). `src/instances.c` calls `fcntl` to keep the tray lock out of child processes but did not include `<fcntl.h>`, which POSIX declares it in. glibc's and macOS's `<sys/file.h>` bring it along, and musl's does not, so the riscv64 musl cross build stopped at "call to undeclared function 'fcntl'". The file now includes it. No CI job runs `cross-riscv64`, which is why nobody saw it.

- **The publisher's gpt-oss-20b MXFP4 file is recorded as measured and not admitted** (R4.39.9) in the [support list](docs/model-support.md#gpt-oss-20b-mxfp4): chat-frame mean KLD 0.0949 fails the 0.05 bar; raw-text 0.0709 is undecided under the interval rule. Both reads, their intervals, the paired comparison and the dense control are in the [measurement summary](docs/compat-reports/gpt-oss-20b-2026-11-19/README.md). No gate cells are added.

- **The support list's LFM2.5-24B-A2B row points at a revision that exists again** (R6.121).
  - The publisher rewrote the history of LiquidAI/LFM2.5-24B-A2B-GGUF, so the revision the roster named (0912d331...) answers 404 on the Hub. The repository's current revision (d790f111...) holds `LFM2.5-24B-A2B-Q4_K_M.gguf` with the roster's sha256 (d3334405...) and size: the same bytes. The row's revision is updated; its pins, anchors and measurements stand, since they are tied to the file's hash. Of the 52 repository revisions of the Linux pin cells checked the same day, this was the only one gone.

- **`make test-batch-owner-asan` builds with gcc 16.2 again, and with it the CUDA gate's `test-cuda-batch-q35` step on such a host** (R6.116).
  - At `-O1` with `-Werror`, gcc 16.2 stopped on `'miss' may be used uninitialized` in `model_moe_hot_terms`, where the array of missed experts is passed to `model_moe_prefetch`. The array is only read below its count, so nothing was wrong at run time; the array is now initialized. The `-O3` runner build never reported it, and no output changes.

- **A capacity test no longer assumes its host has no CPU quota** (R6.120, test only).
  - `tests/test_caps.py::test_caps_reads_a_cgroup1_layout` gave a fixture tree with no quota and expected none back. Runner lowers a fixture's reading to the limits of the cgroup it really runs in, on purpose, so on a quota-capped Linux host the case failed (expected none, got the host's 26). The test now reads the host's own limits first and expects those through the fixture. No engine change.

- **Prove the answerer is this child before accepting `/health` in `RunnerServer`, shard `free_port` across `-n auto` workers, and retry port conflicts in `kld-compare`/`eval-record`** (R6.107).
  - Updated [`RunnerServer`](tests/conformance/_process.py) so `_start_once()` only accepts `/health` after the child is alive (`poll() is None`) and has written `listening_banner(port)` (`LISTENING_BANNER_FMT`) to its own log, bounds early foreign-`/health` conflict retries to `CONFLICT_GRACE_S` (`1.5s`) while preserving full `start_timeout` on the final retry, retries on `"port conflict"` as well as `"cannot bind"`, fails `start()` with the port conflict named if exhausted/timed out, and notes `never became healthy` if `stop(strict=True)` fails on a child that never finished startup; updated [`tests/fixtures/tier_smoke_fake_runner.py`](tests/fixtures/tier_smoke_fake_runner.py) to import and emit `listening_banner(port)` on `stderr`.
  - Updated `free_port()` in [`tests/conformance/_process.py`](tests/conformance/_process.py) and `low_free_port()` in [`scripts/server_probe.py`](scripts/server_probe.py) to sample directly from worker-disjoint port slices when `PYTEST_XDIST_WORKER` is set.
  - Added `PortConflictError` and `start_own_server` in [`scripts/server_probe.py`](scripts/server_probe.py) and wired [`scripts/kld-compare.py`](scripts/kld-compare.py), [`scripts/kld-compare-raw.py`](scripts/kld-compare-raw.py), and [`scripts/eval-record.py`](scripts/eval-record.py) to stop the losing child and retry on a fresh port (`--retry-ports`, while preserving single-port refusal when explicit `--port-a`/`--port-b` is pinned without `--retry-ports`).
  - Added stand-in `/health` port-conflict tests in [`tests/test_port_in_use.py`](tests/test_port_in_use.py) and `start_own_server` / `start_server` conflict-retry tests in [`tests/test_kld_compare.py`](tests/test_kld_compare.py).

- **Refuse commits in a linked worktree without its own `user.email` and update agent worktree identities** (R6.103).
  - Updated [`.githooks/pre-commit`](.githooks/pre-commit) to compare resolved `--git-dir` and `--git-common-dir` paths and fail any commit in a linked worktree when `git config --worktree --get user.email` is unset, printing the `git config --worktree user.name` / `user.email` commands and pointing to [`AGENTS.md`](AGENTS.md) section 6 while leaving the main checkout unaffected.
  - Updated [`AGENTS.md`](AGENTS.md) section 6 with the three agent identities (`Claude Code`, `Codex`, `Antigravity`) and why `name@users.noreply.github.com` is retired, added `Antigravity` plus self-tests for all three author identities in [`scripts/check-commit-hygiene.py`](scripts/check-commit-hygiene.py) and [`tests/test_commit_hygiene.py`](tests/test_commit_hygiene.py), and added temporary-repository worktree hook coverage in [`tests/test_worktree_identity_hook.py`](tests/test_worktree_identity_hook.py) (`ROOT_PYTEST_TESTS`).

- **Automatically rerun zero-step cancelled `ci` runs once and suppress premature scheduled red alerts** (R6.102).
  - Added [`scripts/ci-rerun-cancelled.py`](scripts/ci-rerun-cancelled.py) to inspect a completed `ci` workflow run via the GitHub API and invoke `gh run rerun <id> --failed` once on `run_attempt == 1` only when at least one non-gate job ended `cancelled` with zero steps executed and no other non-green job (excluding `pr-gate`) ran steps or failed.
  - Updated [`.github/workflows/scheduled-alert.yml`](.github/workflows/scheduled-alert.yml) with a least-privilege `rerun` job (`contents: read`, `actions: write`, default-branch checkout only) before `alert` (`needs: rerun`, skipped when `reran == 'true'`), and updated [`scripts/scheduled-ci-alert.py`](scripts/scheduled-ci-alert.py) so a red second attempt reports that attempt 1 was rerun automatically and names the zero-step cancelled jobs.
  - Added recorded-JSON unit tests in [`tests/test_ci_rerun_cancelled.py`](tests/test_ci_rerun_cancelled.py) (with fixtures from scheduled run `44310758378`, PR attempt 1 `44346880375`, PR failure `44339049414`, and concurrency-cancelled `44361399885`) and an attempt-2 alert test in [`tests/test_scheduled_ci_alert.py`](tests/test_scheduled_ci_alert.py).

- **Add agent worktree hygiene script and sparse-checkout recipe** (R6.97).
  - Added [`scripts/agents-worktrees.sh`](scripts/agents-worktrees.sh) to list a repository's worktrees with disk size, branch, `origin/main` ancestry, and build-aware cleanliness, `--dry-run` to preview what would be pruned, and `--remove-merged` to remove linked unlocked worktrees whose `HEAD` is in `origin/main` and whose tree is clean of everything except ignored or known build output (covered by temporary-repository tests in [`tests/test_agents_worktrees.py`](tests/test_agents_worktrees.py)).
  - Added the five-line cone sparse-checkout recipe for large sibling repositories and worktree cleanup guidance to [`AGENTS.md`](AGENTS.md).

- **Split the Makefile's root pytest list into one sorted file per line and enforce full root-test coverage** (R6.96).
  - Moved `test-python`'s 268 root `tests/test_*.py` files into `ROOT_PYTEST_TESTS` (one file per line, sorted) alongside `ROOT_PYTEST_EXCLUDE` for the 5 root tests run under their own targets, and taught `scripts/check-ci-roster.py` (with regression tests in `tests/test_ci_contracts.py`) to reject any root `tests/test_*.py` omitted from both lists, unsorted, or placed on a shared line.

- **Parallelize `macos-suite-metal-pytest` across files and raise its timeout margin** (R6.95).
  - Kept all 13 `tests/test_metal_*.py` files (76 tests) on every engine pull request while running them under `pytest -n auto --dist loadfile` and raising the `scripts/ci-run.py` step timeout from `1200` to `1800` seconds (30 min inside the 60-min job).

## v1.20.0 - 2026-11-16

- **LFM2 runs on the Apple GPU where its layer weights are mostly Q4_K** (R3.42).
  - The short convolution and its window's slide now run on Metal. A tall Q6_K matrix (the tied output head) takes the narrow-slice matvec below 1,536 wide too.
  - Measured on an Apple M1 against the CPU, LFM2.5-350M and 1.2B Q4_K_M: prompt 2.73x to 3.00x, decode 1.59x to 2.61x. The 350M's Q6_K head took its decode from 1.13x to 1.59x to 1.74x.
  - Not moved: on the Q8_0 files the Metal decode was only 1.17x to 1.23x faster, under the 1.3x line, because the CPU's Q8_0 dot runs near the memory bandwidth the GPU decode also runs at. Every type other than Q4_K stays on the CPU, unmeasured or measured to fail, and the route line says why. CUDA and `lfm2moe` stay on the CPU.

- **On CUDA, a phi3 LongRoPE model's factor set follows each sequence, as on the CPU and the Apple GPU, and slots past the original context still share one device microbatch** (R4.40.2, R4.40.3).
  - Fidelity first: on an RTX 5070 host, bartowski's Phi-3.5-mini-instruct Q4_K_M served at `-c 8192` reads a 3,938-token text inside the original context at 0.0434 mean KLD [0.0362, 0.0520] against the publisher's float32 model, where the build before read 0.2364 [0.2079, 0.2655] (margin-qualified top-1 98.9% against 90.2%). It now scores that text byte for byte as a load at `-c 4096` does. A 5,992-token text reads 0.0308 on both builds, byte-identical. One 4-bit file, two texts, one card.
  - What changes: with `-c` over the original context (4,096 tokens on Phi-3.5) CUDA kept the long factors for every sequence and warned so at load, because the rope table belonged to the weight set every slot shares. The weight set now holds both sets' tables and each slot reads its own: a sequence within the original context computes what a load at it computes, a longer one takes the long set from its first token, and a sequence that grows past it is computed again under the long set, once. A served prompt of 4,044 tokens that grows to 4,120 is computed again once, after which the same prompt keeps nothing (`prompt_reuse` `rope_set`) and answers as a fresh request.
  - Several slots still decode as one device microbatch: each step's columns are ordered by factor set and the unchanged rope kernel runs once for each set present, over its own columns with its own table. Four short requests at once (`--parallel 4 -c 8192 --kv q8`, 256 tokens each) decode at 348.6 tok/s aggregate, where the build before read 350.0 (351.5 in the same session; medians of three rounds). A batch on one set issues the single launch it always did, so no other model's microbatch changes; the kernels and the PTX headers are untouched.
  - The decode graph, and a batch graph's split between the sets, hold what they were captured with, so they are captured again when a slot changes set: once at the crossing, once on the way back.
  - Rows an earlier CUDA build saved for such a load (the prefix cache, KV snapshots) are refused: on CUDA too the cache key of a two-set load now carries the per-sequence token R4.40.1 gave it on the CPU and Metal.
  - Gated by two `scripts/cuda-gate.sh` steps, each with live controls:
    - `make test-cuda-longrope`: every comparison CUDA against CUDA to the bit. The two sets differ on the device; a decode graph kept across a set change is caught; a batch with columns on both sets, and a member crossing the original context mid-batch, give each column the bits of its sequence alone, and the batch runs on the device at every step.
    - `make test-cuda-batch-columns`: a batch on one set in reversed column order gives every sequence the same bits, at widths 2 to 8 on five fixtures (F32, Q8_0, the phi3 one, and the wide fixture's Q4_K and Q6_K files).
    - `tests/test_phi3_rope.py` serves the crossing on CUDA and joins the CUDA lane.
  - The Apple GPU still decodes such slots one by one.

- **On x86, MXFP4 weight rows decode with AVX2 and AVX-512, to the same bits** (R3.73).
  - The batched prompt pass decodes every MXFP4 weight row (the gpt-oss experts) to f32 before its matrix tile. On x86 that decode was C: a table lookup per weight behind a switch per 32 weights.
  - It is now a SIMD kernel. Each value is the same multiply on the same two operands as the C decode, so the output bytes are unchanged. Tests compare it byte for byte with the C decode, kept by name as a reference: on random blocks at all 256 exponents, at x86-64-v3 and v4, and under the runner's own `-ffast-math` flags. A mutant kernel with one lane's scale one exponent off fails that test.
  - On the lab's Threadripper 9980X (26 threads, the R3.60 bench) the decode of a 2,880 x 2,880 expert is 4.3x faster per weight (0.126 to 0.029 ms). The 64-column tile product is 20% faster (0.417 to 0.332 ms); at 128 columns it is unchanged (0.75 ms). On hosted runners (4 vCPU) the decode gain was 3.3x on a Xeon 6975P-C and 7.7x on an EPYC 9V45.

- **A turn on the Apple GPU's tiled decode microbatch records its decode schedule, and `--verify` replays it** (R3.72; `RUNNER_METAL_BATCH_TILES=1`, opt-in).
  - The receipt records which decode positions ran the GEMM tiles and at what microbatch width (`profile.route.micro_steps`, runs of `[first position, count, width]`), beside `micro: "tiles"`. A position the list does not hold was decoded on the identity route.
  - `--verify` replays it: each listed position decodes as column 0 of a microbatch of its recorded width beside stand-ins (the prompt's first token at position 0), and the other positions decode solo. The verifier then checks that the tiles ran at exactly the recorded steps.
  - It rests on a measured fact (SmolLM2-1.7B Q8_0): under the tiles a column's result is the same at widths 6 to 8, in columns 0, 3 and 7, and whatever the other columns hold.
  - Refused by name, never replayed solo: no schedule, a truncated or malformed one (a tiled step under 6 columns included), a build without Metal or a record naming another backend, a verifier whose route differs from the record's, and a machine whose available RAM cannot hold the replay.
  - Cost: one microbatch step per listed position plus the stand-ins' load. On SmolLM2-1.7B Q8_0, a 256-position score with the same stand-ins, every position tiled, took 33.9 s against 12.4 s solo.
  - Memory: the microbatch maps the turn's whole KV cache at the record's context, and each stand-in adds a few MB. Measured peak footprint of a `--verify` on an Apple M1: SmolLM2-1.7B Q8_0 820 MB at `-c 4096` (28 MB solo) and 1,592 MB at `-c 8192`; Phi-3.5-mini Q4_K_M 1,587 MB at `-c 4096`. The verifier estimates this before anything loads and refuses by name, with both figures, when the available RAM cannot hold it.

- **Muse's native (atem) tool calls recover a cut-off argument of every JSON-spelled type as the forced close writes it** (R2.21).
  - Numbers already did (R2.19.1). Now an object, array or boolean parameter gets its fill too. A boolean with `const: true` comes back `true`, where it came back `false`. An array with `minItems` comes back with that many items, each its items' fill, where it came back `[]`. An object comes back with its required properties, where it came back `{}`.
  - When an allocation fails while a whole argument is parsed, the call now fails. Before, the argument was read as cut off and replaced by the recovered value (`10` in place of a valid `12`).

- **A bounded number written by a forced close or a tool-call recovery reads the exact decision** (R2.19.1).
  - Under an exclusive bound at 0 (`exclusiveMinimum: 0` or `exclusiveMaximum: 0`), a forced close and the recovery of a cut-off number argument in Muse's native (atem) tool calls now write the shortest number inside the bounds, such as `1`, `0.1` or `1e-9`, where they wrote `1e-307`. Every other bound gets the same number as before: 0 when the bounds allow it, else the bound nearest 0 (one step inside an exclusive one).
  - Both now read one decision, R2.19's exact witness, in place of their own lists of fixed candidates (`1e-307`, the far bound, one-digit decimals). Over 10,000 random bound sets, with flush-to-zero off and on, neither the old lists nor the new fill ever wrote a number outside its bounds or none at all; the 253 sets with an exclusive bound at 0 are the only ones whose number changed.
  - In Muse's native (atem) tool calls, a parameter whose number or integer schema sits behind a `$ref` or a one-member `allOf` is now read as the number the compiler reads. A whole argument comes back as a number, where it came back as a quoted string. A cut-off one comes back as the forced close's value (`10` under `minimum: 10`), where it came back as the cut text in quotes. A cut-off argument under `const` or a numeric `enum` now comes back as its first member, where it came back as `0`. These are older than R2.19 and were on main too.
  - When an allocation fails while Muse's native tool calls are mapped, the call now fails. Before, the mapper could write a value it had not checked (`0` under `minimum: 10`, a `$ref`'d number as a string, empty arguments), or end the turn as one with no call.

- **pydantic 1.10 schemas with titled or defaulted model and enum fields compile** (R2.18.1).
  - pydantic 1.10 writes a field that references a model or an enum, and has a title, a description or a default, as `{"title": ..., "allOf": [{"$ref": "#/definitions/X"}]}`. Runner refused every such schema: `allOf` was accepted only as string constraints on a string.
  - An `allOf` that wraps one schema now compiles as that schema, whatever its type, when everything beside it is an annotation and every other member constrains nothing (`true`, or annotations only). That is exactly what the schema means. It is applied while `$ref`s are inlined, so response formats and every tool-call grammar read the same schema.
  - Every other `allOf` is still refused by name, and the refusal now says what is supported. A sibling that constrains (a `maxLength` beside the `allOf`) keeps the node refused, and so do two object members to merge, as zod's `.and()` writes them.
  - A tool whose parameters resolve to `false` (a root `$ref` to `false`, or `{"allOf": [false]}`) is now refused, with the tool's name. The `tool_choice` envelope put `{"type": "object"}` in its place and admitted any arguments, and the atem, Qwen3-Coder and Gemma 4 grammars saw a tool without parameters and admitted an empty call.
  - Checked against the JSONSchemaBench corpus (8,108 schemas): 4 more compile, none that compiled before is refused, and the 80 documents generated from the 4 (20 each) all validate against their original schemas.

- **A bounded number is never led past its bound** (R2.19).
  - Under `{"type": "number", "maximum": 1}` the validator admitted `1e+36`. After it no byte was legal, so a constrained request stalled with every token masked, and a forced close wrote `1e+36`, out of bounds. A real output showed it: `2.74e+57` under a maximum of 10, in the JSONSchemaBench corpus.
  - Now a number's prefix is admitted only while some completion of it lies inside the bounds, so the byte that would leave none is refused where it is written: the `3` of `1e+3` under maximum 1, or a first digit no scale brings inside a narrow interval (under `[0.5, 0.6]` a number cannot start with `1`). The question is decided exactly, in decimal: the bounds become the exact interval of the spellings that read inside them (the midpoints to the neighbouring doubles, built once per schema), and a prefix is compared with it digit by digit, with no floating-point arithmetic. Under a bound the terminator makes the same comparison. Neither uses a floating-point operation, so by construction neither depends on the platform's float mode (tested to nearest with flush-to-zero off and on, and in the three directed rounding modes), completions that read as exactly a bound count (`4.9999999999999999e-1` under `[0.5, 0.5]`), and a forced close writes the shortest completion inside, which reads back through the JSON parser when the reader rounds to nearest, as the engine does.
  - A number is spelled in at most 95 characters, the most the validator keeps, so a completion must fit in what is left: under `maximum: 1`, 91 nines are the most it admits (`e-91` completes them), and a point or an exponent mark is refused at the 95th byte, where its digit has no room.
  - Under a bound, a number whose value lies below the smallest normal double (0 < |x| < 2^-1022, about 2.2e-308) is now refused, at both signs. The parsers disagree there: glibc reports a range error for most of that range, macOS's parser rounds the top of it up to 2^-1022 and accepts it, Windows' accepts subnormal values, and a flush-to-zero float mode compares a subnormal as 0. Refusing it gives one answer on every platform. Bounds that leave only such values (`exclusiveMinimum: 0` with `exclusiveMaximum: 2.2250738585072014e-308`) no longer compile: `empty number bounds`. Unbounded numbers are unchanged: the parser decides, as before.
  - Under an inclusive `minimum: 0` a number may now start with a minus sign, since `-0` is 0. The minus used to be refused under every minimum of 0 or more; under an exclusive 0, or a positive minimum, it still is.
  - Checked against an independent exact reference on macOS, Linux and Windows. Bounds are drawn at random (narrow, points, next to 2^-1022, one-sided up to the parser's 1.7e308 limit, across zero, strict and inclusive, both signs, and none), each run to nearest with flush-to-zero off and on and in the three directed rounding modes. Over 10,000 random bound sets: 111,097 admitted prefixes completed inside, 110,507 refused bytes had no completion, 94,030 whole numbers were judged as the definition does, and in 76,010 rows a rounding-mode change between two validators changed no answer. Under a bound, every platform and mode tested gave the same answers.

- **`--info fit` names the cache format that puts every layer on the GPU** (R3.63). When the default cache leaves
  layers on the CPU and a smaller format (`--kv q8`, `k8v4` or `fp4`) holds them all, the report adds a `full offload`
  line naming the first that does and how many layers the default holds.
  - Why: a split costs speed even when it is small. On a 31B dense model on a 24 GB CUDA card, with every layer on the
    card: 275 tokens a second reading a prompt, 16.7 generating. One layer of 60 on the CPU: 172 and 13.3 (1.6x and
    1.26x slower). 25 layers on the CPU: 29 and 5.5 (9.3x and 3.0x).
  - How often: from the headers of the support list's 94 models at 8 and 12 GB budgets, six files reach full offload
    with `--kv q8` where the default cache misses it, four of them by one layer, all at contexts of 8,192 tokens or
    more. No file is helped by a shorter context alone.
  - Limits: one model and one prompt stand behind the speed figures, and the split was made by reserving part of a
    larger card. The compressed cache has its own measured cost (MANUAL, `--kv`); the line says so. `runner recommend`
    does not name the setting: it plans from file sizes and has no layer geometry. Nothing changes at load: the line
    is advice, and the load takes the cache it is given.

- **`--info fit` answers for a model in several parts.** A model published as `<prefix>-00001-of-0000N.gguf` keeps each
  part's tensors in that part's own table. The fit check read the first part alone, so it answered "WILL NOT LOAD: the
  loader refuses this file: missing tensor ..." for a set the loader takes. Found on both split files of the support
  list, on a complete 2-part download.
  - The header read now covers every part of the set, from any part's path, and reads the data of none, so partial
    downloads still work as long as each part has its header.
  - A part that is missing is named ("missing or unreadable split GGUF part 2/2") and no verdict is given from the
    parts at hand.
  - The same read serves the other header-only callers (derive's parent metadata, the draft-head check).

- **The reference script no longer drops scored positions that it never needed text for.**
  `scripts/gold-logits.py` checks that a position's decoded text prefix tokenizes back to the same ids before it sends
  that text to an endpoint. The check also ran when every side was a score file, which is what `runner derive` and the
  compat reports use, and where nothing is sent to anyone. A position that failed it was dropped without a line and
  without being counted.
  - Measured on SmolLM2-1.7B: 5 of 150 positions dropped (four with a prefix ending inside a multi-byte character, one
    ending in a double line break), in a run whose summary said 0 skipped.
  - With score files on every side no prefix is built and no position is dropped for it. With an endpoint side the
    check stands; a dropped position is printed with its reason and counted in the summary's new
    `positions_skipped_prefix`.
  - Earlier records state the number of positions they scored, so their figures stand for the positions they name;
    the dropped positions were not a random sample (they follow multi-byte characters and paragraph breaks), so a
    re-measured file can read slightly differently.

- **A JSON Schema `pattern` is enforced for any regular ECMA-262 pattern, not only simple anchored shapes** (R2.18).
  - A pattern outside literal runs and repeated classes used to refuse the schema ("pattern only supports an anchored sequence..."). It now compiles to an automaton that reads it as ECMA-262 with the `u` flag: searched (an unanchored pattern matches anywhere), in code points, with `\d` and `\w` ASCII and `\s` ECMA's set. Alternation, groups, counts on groups, `.` and full classes all compile. On the JSONSchemaBench corpus 297 more of its 8,108 schemas compile (3,072 against 2,775), and none that compiled before is refused; of its 1,414 distinct patterns 1,394 compile, and the 233 the segment compiler took before keep that path.
  - `minLength` and `maxLength` beside such a pattern are exact. A prefix is admitted only while some completion the pattern accepts still fits, so `^(ab)+$` between 3 and 5 code points admits only `"abab"`, and between 3 and 3 is refused at compile time. A forced close writes the shortest completion the pattern accepts.
  - Checked against ECMA-262 itself, with node's `RegExp` as the oracle: 56,154 strings over every compiled corpus pattern, 0 disagreements. Documents generated under every corpus schema both builds compile are accepted by both (11,026 each way), and under the 297 new ones all 1,182 such documents pass a reference JSON Schema validator with ECMA's `pattern`. Also 1,148 hand cases, 927 of them where Python's `re` parts from ECMA (`\d` and `٣`, `\s` and NEL, the dot and line separators). The committed test carries those verdicts; twelve deliberate breaks of the compiler each fail it.
  - Cost: on the 20 heaviest corpus patterns a constrained mask over Qwen3-4B's 151,936 tokens takes 10.06 to 12.09 ms against 9.82 to 9.94 ms for a plain string (1.02x to 1.23x). Compiling a pattern takes 8 to 545 us.
  - Limits, in MANUAL.md:
    - Refused by name: backreferences, lookaround, `\b`, `\p{...}`, named groups, inline flags, a malformed count such as `{,3}`, more than 4,096 automaton states (11 corpus patterns), and a second pattern beside one of these on the same string.
    - Memory: the compiled automata of one request (a schema, or a request's tools together) are capped at 64 MiB, refused by name past it, and their DFA cache (with its bookkeeping) at 8 MiB per compiled schema. A request that would keep more than 16,384 automaton states ends as a fault, `finish_detail: "pattern_limit"`, naming the pattern; it is never served as a narrower document.
    - Legacy spellings: a pattern the `u` flag rejects only for an identity escape such as `\-`, a lone brace or a lone bracket (25 corpus patterns) is read as without the flag.

- **`runner derive` no longer calls the fidelity bar on a number that could sit on either side of it by chance.**
  The verdict against the publisher's float32 model was read from two point estimates over 300 positions. Per-position
  KLD has a heavy tail, so those estimates move: on Gemma 4 31B two 4-bit files read over 97% margin-qualified top-1
  at 300 positions and under it at 3,600.
  - The record and the card now carry a 95% interval for mean KLD and for margin-qualified top-1, and the verdict is
    read from it: **pass** only when both intervals are inside the bar, **fail** only when one is wholly outside it,
    otherwise **not decided at N positions**, with the way to narrow it (`--window`). `measurement.bar` gains
    `verdict`, `mean_kld_ci95`, `margin_qualified_top1_ci95` and `bootstrap`; `bar.passes` is true for a pass alone,
    so a reader of the older field never takes "not decided" for a pass. A file that an earlier runner called a pass
    can read "not decided" now, with the same numbers.
  - The interval is a circular block bootstrap over the scored positions in order (10,000 resamples from one fixed
    stream), because neighbouring positions of one text are not independent draws. On the rows of six Gemma 4 31B
    files it is 1.15 to 1.63 times wider for mean KLD than resampling positions one by one at every position, 1.19
    to 1.51 times at every third, and within 6% of it at every fifteenth.
  - The default window is `8:3:1500`, where it was `8:15:300`: every third position of the same 4,510 tokens, so no
    forward more, and an interval about 2.2 times narrower. Every position (`--window 8:1:4500`) is left to the
    flag: the reference run then holds 4,500 rows of the whole vocabulary. A `--compare` against a record made at
    the old default needs `--window 8:15:300`.
  - `--compare` gives the other file its own verdict from its own interval, and the paired Wilcoxon test's variance
    is corrected for ties, in `runner derive` and in `scripts/gold-logits.py` (equal differences read less
    significant than they are without it).
  - No verdict is given without its interval. When the interval cannot be computed for rows that exist, `derive` stops
    with "no verdict is given without it", for the file and for a `--compare` file alike, and every row must carry its
    KLD. The point estimate is the fallback only for a reference result that has no per-position rows.
  - Limits: the interval is made from the positions that were scored, so a rare, very bad position the window did
    not reach is not in it. On Gemma 4 31B one file's mean KLD over every third position read 0.0563 (interval
    0.0415 to 0.0735, not decided) and over every position 0.0806 (0.0626 to 0.1024, fail). It says nothing about
    another text. A reference result without per-position rows keeps the point verdict, and the card says so.
- **A GGUF whose tensor data breaks the file's alignment is refused by name before any decode.**
  - The loader checked that a tensor's data lies inside the file, but not that its offset is a multiple of `general.alignment` (32 without the key), as the GGUF spec requires. A block's fields are read in place (an f16 scale needs 2 bytes of alignment, an F32 value 4), so such a file was decoded at misaligned addresses, which is undefined behaviour. The fuzzer found one: a Q4_0 tensor at offset 131,071, read misaligned by the Q4_0 decode.
  - Such a file is malformed, and the load and `--info fit` now refuse it, naming the tensor and its offset. They also refuse a `general.alignment` under 4 that leaves a tensor's data off a 4-byte boundary. Files written by llama.cpp's converters and by Runner keep their offsets aligned, and every model on the support list that was checked loads as before.
  - The same defect is in 1.19.1.

## v1.19.1 - 2026-11-15

- **An exclusive number bound at 0 is exclusive again on Linux and Windows** (R2.20).
  - In 1.19.0's Linux and Windows builds, `{"type": "number", "exclusiveMinimum": 0}` accepted `0`, `0.0` and `0e5`, and `exclusiveMaximum: 0` accepted `0` and `-0`, so constrained output could be the excluded value. A forced close that had to write the whole number wrote `0`. macOS builds were right.
  - The cause: an exclusive bound was kept as one step inside it, and at 0 that step is a subnormal number. gcc's `-ffast-math` makes the x86 builds treat subnormals as 0, so the bound behaved as inclusive. Exclusive bounds are now kept as written and compared strictly, which does not depend on the float mode. A forced close checks its spelling against the bounds rather than comparing numbers with 0.
  - Native tool calls (atem) that recover a cut-off number argument under an exclusive bound at 0 wrote `4.9406564584124654e-324`, a spelling Runner's own JSON reader refuses. They now write `1e-307` (or `-1e-307`).
  - A second read of the fix before this tag found more shapes of number bounds, fixed here:
    - Two exclusive bounds on adjacent doubles (`exclusiveMinimum: 1` with `exclusiveMaximum: 1.0000000000000002`) leave no number between them. 1.19.0 refused that interval as empty; the first fix compiled it, and a forced close wrote the excluded upper bound. It is refused as empty again. The check reads the two doubles' places in the order of all doubles, so it does not depend on the float mode.
    - A narrow interval next to zero, such as `exclusiveMinimum: 0` with `maximum: 5e-308`, has readable values (`3e-308`), and a forced close and the native tool-call recovery missed them: they wrote `4.9406564584124654e-324`, which the JSON reader refuses, or `0` on Linux and Windows. Both now try the far bound and then one-digit decimals from the smallest scale up, each judged by reading it back.
    - The adjacent-doubles check is asked without a subtraction: for two exclusive bounds on both sides of zero (`exclusiveMinimum: -2` with `exclusiveMaximum: 2`) the difference of their places overflowed a signed integer. The built releases gave the right answer; a sanitized build stopped there. A committed fuzz seed holds it.
  - Checked in both float modes on every platform: the tests set the flushing mode by hand, as the gcc x86 builds run, and the server is checked end to end with scripted replies.
- **A schema whose root is not an object and holds a `$ref` no longer reaches a sort of an empty list through a null pointer** (R2.17).
  - Found by the schema fuzz target while this release was gated, and present in 1.19.0: for such a document the map of reference bases is empty, and it was sorted and searched anyway. The C library declares that pointer never null, so it is undefined behaviour by the letter, and a sanitized build stopped there. No wrong output is known from it: a sort of no elements touches nothing in glibc, musl, the Apple or the Windows runtime.
  - The sort is skipped under two entries and the search returns no entry for an empty map. What such a document compiles to does not change. Two fuzz seeds hold it.

## v1.19.0 - 2026-11-15

- **The November deprecation review: switches retired, tested or documented** (R18.8; docs/deprecation-review-2026-11.md).
  - **Four A/B switches retired** (R18.8.2). `RUNNER_ATTN_SPLIT`, `RUNNER_METAL_MVFC`, `RUNNER_CUDA_ATTN_TILE512` and `RUNNER_CUDA_ATTN_MLA` each turned off a route that has been on by default since its rows were measured. The engine no longer reads them, so setting one does nothing. The path each one chose stays wherever something else still reaches it:
    - the CPU attention split is bit-identical to the unsplit pass, and still declines one thread, short spans and head counts that already fill the threads;
    - on the Apple GPU, the one-column kernel still walks a decode batch's columns for a type whose multi-column twin did not build or did not pass its self-test;
    - on CUDA, `k_attn` still takes odd head widths, uneven GQA ratios and head widths past 512, and `RUNNER_CUDA_ATTN_TILE=0` or `--gpu-route reference` still selects it;
    - the absorbed MLA decode has shipped in every release from v1.14.0 to v1.18.0; a build without its kernel takes `k_attn_dec`.
  - **Every documented control has a test that reads it** (R18.8.3). The review found 17 switches MANUAL.md documents that no test set, so any of them could stop working with every gate green. Three are retired (above, and `RUNNER_CUDA_ATTN_TC_FULL` in R18.8.1), and `RUNNER_CUDA_GRAPH_OFF` has had tests since R6.68.25. Each of the other thirteen now has a test that sets it and checks the documented effect against a run without it, and where the manual promises unchanged output, the same bytes:
    - `RUNNER_ATTN_BATCH` (no batched passes, same logits), `RUNNER_TPOOL_SPIN` (a bad value is refused by name, 0 keeps the tokens), `RUNNER_GRAMMAR_FF` (grammar drafts, same document), `RUNNER_SCHEMA_ALLOW_WS` (the old whitespace runs come back);
    - `RUNNER_FORCE_REQUANT` and `RUNNER_REQUANT_ONLY` (the tensor types written), `RUNNER_VRAM_PRIORITY` (the priority in the VRAM ledger, and `--vram-priority` overriding it), `RUNNER_RESPONSES_STORE_MB` (at 0 nothing is retrievable);
    - on the Apple GPU, `RUNNER_METAL_MV2` (the two-row kernel's dispatches, same tokens) and `RUNNER_METAL_TENSOR` (off by default; on a device older than M5 the load says it is declined);
    - on CUDA, `RUNNER_CUDA_KV_GATHER`, `RUNNER_CUDA_GRAPH_RECUR` and `RUNNER_CUDA_RECUR_SEQ` (the gather counter and the route detail, same tokens).
  - **The undocumented switches a test reads are documented** (R18.8.4). Each was read before a verdict, and each stays: a test or a gate uses it, and none duplicates a flag. MANUAL.md's server environment section now names them: `RUNNER_CUDA_WINDOW`, `RUNNER_METAL_MOE_BATCH`, `RUNNER_MV_FUSE`, `RUNNER_TRAIN_MM_KERNEL` and `RUNNER_TRAIN_MVT_KERNEL` (kernel knobs and A/B arms), `RUNNER_CURL` (the curl program Hub downloads run) and `RUNNER_UNVERIFIED_LEASE_TTL` (how long an owner that cannot be checked keeps its lease). `RUNNER_METAL_ATTN_CHUNK`, the eighth, was already on the Metal tuning page.
  - **The undocumented diagnostics are documented** (R18.8.5). MANUAL.md gains a table of what each one prints or writes: `RUNNER_CUDA_PROFILE`, `RUNNER_DEBUG_MOE`, `RUNNER_METAL_MOE_ROUTE_TRACE`, `RUNNER_METAL_NAN_TRACE`, `RUNNER_METAL_STATS`, `RUNNER_SAMPLE_STATS`, `RUNNER_TOOL_TRACE` and `RUNNER_TRAIN_FULL_DUMP` with `RUNNER_TRAIN_FULL_DUMP_TENSORS`. Two Metal knobs the review's lists missed, `RUNNER_METAL_COL_TILE` and `RUNNER_METAL_ATT_BYTES`, join the knob table. `RUNNER_DEBUG_VRAM`, `RUNNER_MOE_PROBE` and `RUNNER_MTP_DUMP` were documented after the review.
    - A new test holds the line: every `RUNNER_*` switch the source reads must be named in MANUAL.md, the README or a current page under docs/, except the test seams (`RUNNER_TEST_*`, the injected failures, and five older failure injectors it names).
  - **Two architecture names no file carries are removed** (R4.39.10, R4.39.13). The engine admitted `general.architecture` `mistral` and `smollm`, routed both like `llama`, and trusted both for the CUDA tensor-core prefill. No published file declares either: of the 500 most-downloaded GGUF repositories on the Hub matching each name, none does (Mistral v0.1 to v0.3 and SmolLM2 files declare `llama`, newer ones `mistral3`, `mistral4` or `smollm3`), and llama.cpp has neither. A file declaring either name is now refused as an unsupported architecture, like any other unknown name; 28 architectures are admitted.
    - Every file that ran before runs as before: they all declare `llama`.
    - The `mistral` chat template, the `mistral` sampling preset and the `smollm` tokenizer pre-type are other names and stay.
    - Tests hold that every architecture the tensor-core list trusts is one the loader admits, and that no exemption names one it does not.
  - **`scripts/model-tiers.py --gate` is removed** (R6.25). It asked the release gate's question of the Tier 1 rows, and nothing has asked it since the tiers were retired on 2026-11-07: validation runs when a model is chosen, never per release. Its `--today` clock goes with it. The roster's tier field stays, since Dojo reads it.
  - **CUDA tile kernels no route reaches are removed** (R18.8.11). Since the prefill work of R6.41 to R6.58, a quantized prompt on CUDA's scalar route runs its batch-1 kernel's 16-wide twins or the batch-1 kernel once per column, each column with the bits of a lone decode. The five tiled GEMMs (`k_gemm_q8_0`, `k_gemm_q3_K`, `k_gemm_q4_K`, `k_gemm_q5_K`, `k_gemm_q6_K`) and the 22 quantized `k_mv_*_b` tiles were reached only through `RUNNER_CUDA_SMALL_BATCH=0`. They are gone, and that switch with them; 2 to 8 columns always take the small-batch route now. The float tiles (F32, F16, BF16) stay: they are their batch-1 kernel's twins.
    - The route detail still prints `small_batch=on`, so records written by earlier 1.x releases verify unchanged.

- **The Apple GPU's KV cache grows with the context instead of being held whole from load** (R3.68).
  - Metal allocated the KV cache for the whole `-c` context and every layer at load, and the GPU held all of it resident from the first token. The cache now lives in host memory, and the GPU maps the rows a context has used, 256 at a time, as it fills. Each step checks the RAM available and the Metal working set; one that does not fit continues on the CPU for the rest of the run, on the same rows, and says why.
    - Phi-3.5-mini Q4_K_M at `-c 8192` on an 8 GB Mac now runs on the Apple GPU at 17.0 tokens a second of decode on a short prompt, where it was refused and ran on the CPU at 7.6.
    - Qwen3-4B Q4_K_M at `-c 8192` with a short prompt no longer holds a 1.1 GB device allocation for its KV; on the same Mac 439 MB of that allocation had already gone to swap.
    - The cost is a pause at each step while the new rows are mapped: about 8 ms at 2,048 rows and 23 to 41 ms at 8,192 rows for Qwen3-4B, against a decode token of about 182 ms at that context. Measured on one 8 GB Apple silicon Mac; other Macs are not measured.
    - A partial split is admitted on its weights plus the first step of rows. The load line says the cache grows, and `--bench-json` gives the rows mapped (`route.kv_rows`).

- **The preamble snapshot option works on Phi-3 and Phi-4, and says so where it cannot work** (R6.81).
  - With `--kv-snapshots-auto` a server announces at start that a long system message is kept across processes. On two kinds of model it then kept nothing and printed nothing: a real Phi-3.5 file and a real hybrid (Qwen3.5-4B) on a CUDA host each served a 3,200 to 3,700-token system message cold in every process, with no line saying why.
  - **Phi-3 and Phi-4 now keep their preamble.** Their templates close a render that asks for no reply with the end-of-text token, so the system message rendered alone never matched the start of the prompt. The renderer reports that closing and the boundary is found without it.
  - **Where nothing can be kept, the first such request says why, once a process.** A model with recurrent layers: `kv snapshots: no preamble snapshot is kept for this model`. A template that writes the system message into the first user turn (Mistral, Llama 2): `kv snapshots: no preamble snapshot is kept under the chat template NAME`. A tokenizer that joins the system message's last bytes with the next message's first into one token: the same line ending `with this tokenizer`. A request with no system message says nothing.
  - **Where it does not pay, measured.** On a CUDA host (a 24 GB slice) Phi-3.5-mini Q4_K_M with a 3,650-token preamble: the snapshot is 1.44 GB, a new process loads it and answers in 2.73 s (prefill 0.125 s for the 16 tokens after it), and a process without the option answers in 2.31 s. That GPU prefills the preamble (about 2.0 s) faster than the file is read, checked and loaded. The answers are identical. The option pays where prefill is slow against reading a file of 0.39 MB a token for this model: on an Apple M1 a 6,005-token preamble went from 87.4 s to 8.2 s (R3.62).
  - On an attention-only ChatML model the option was already right, and is now measured on CUDA too (Qwen2.5-0.5B-Instruct Q4_K_M, a 3,165-token preamble): a new process answers in 0.142 s where one without the option takes 0.317 s, with the same answer; the snapshot (38.9 MB) is on disk about half a second after the first response.

- **More schemas compile, and a Metal split that cannot stay resident is no longer taken** (R2.17, R3.67).
  - **Annotation-only schema keywords** (R2.17). Runner refused any schema keyword it did not know, where a JSON Schema validator ignores annotations. A named list of annotation-only keywords is now accepted and ignored: `id` (beside `$id`), `readonly` (readOnly's misspelling), four vendor extensions by exact name, each one its vendor defines as constraining nothing (Kubernetes' `x-kubernetes-patch-strategy`, `x-kubernetes-patch-merge-key` and `x-kubernetes-group-version-kind`, and Angular's `x-prompt`), and Snowplow's self-describing `self` header at a schema's root. Any keyword that could constrain a value and is not on the list is still refused, every other `x-*` key included (`x-kubernetes-validations` is a validation rule): Runner never accepts a constraint it does not enforce.
    - On JSONSchemaBench's 8,108 schemas, the ones Runner compiles went from 2,287 (28.2%) to 2,775 (34.2%), and no schema that compiled before is refused.
    - A nested `id` or `$id` over a `$ref` the schema reaches is now refused, `$id` included, since it would move the reference's base and Runner resolves every local reference against the document root. One that is only a fragment (`#a`) moves no base and is accepted, and so is one in a definition nothing references.
    - A deliberate leniency: under a root `$id` that is an absolute URI, a nested `$id` that is a path (`/properties/a`) is resolved against the document root, as Runner always did, where its references do not resolve inside the resource that path names. Those are the labels older generators wrote, and their authors meant the root's definitions; the strict reading resolves the references below them against a document that does not exist. Where a reference does resolve inside that resource, the schema is refused by name, since Runner resolves local references against the root only and the root's target would be another schema. A nested absolute `$id` over a `$ref` stays refused.
  - **A Metal partial split is priced against the whole machine** (R3.67). On unified memory the KV cache Metal allocates for the whole context and every layer stays resident beside the weights, where the CPU alone pages its KV in as it is used. The split check counted only the weights against available RAM and guessed the rest, so on an 8 GB Mac Phi-3.5-mini at `-c 8192` took a split that swapped and generated at 0.09 to 0.5 tok/s. The split is now taken only when the weights, the whole-context KV and a margin fit in the RAM available; otherwise the load stays on the CPU and prints what it would hold against what is available. `--gpu-layers N` still forces a split. This is the state before R3.68 (above), which maps the KV as it is used: the check now counts the weights and the first step of rows.
    - At this change, before R3.68, Phi-3.5-mini Q4_K_M at `-c 8192` on an 8 GB Mac loaded on the CPU and generated at 6.6 to 6.7 tok/s, the same as `--gpu off` (6.7 to 7.3) in interleaved warm runs. With R3.68 it runs on the Apple GPU (above).
    - Not measured: a larger Mac where the device's working set binds before RAM does, the case a split exists for.
    - Phi-3's LongRoPE factor tensors and llama3's `rope_freqs` no longer make a partial split refuse its layout: they are stored after the blocks, the host folds them into the rope frequencies at load, and the device never reads them.

- **A new server process no longer prefills an agent's preamble again** (R3.62; `--kv-snapshots-auto TOKENS[:MB]`, with `--kv-snapshots DIR`).
  - An agent opens every session with the same system message and tool list. After a restart, or after `--ttl` unloaded the model, that preamble was prefilled from scratch: on SmolLM2-1.7B-Instruct Q4_K_M on an Apple M1's GPU, a 6,005-token preamble is 88 s of a 92 s first turn.
  - With the option, a preamble of TOKENS tokens or more is written as a KV snapshot after a request has prefilled it cold, and a later process loads it when a request starts with the same tokens. Nothing is asked of the client. On the same file a new process answers its first request in 8.2 s where a process without the option takes 87.4 s, with the same answer; the snapshot (1.18 GB) is written 5.8 s after the first response.
  - It is built from what was there: the snapshot format and manifest of `--kv-snapshots` and its signing and trust rules. The snapshot is written from the slot's own rows and loaded back into them, so it takes nothing from the prefix cache's budget (a 1.18 GB preamble does not fit the default budget of an 8 GB machine). A turn that started from one says so: `prompt_reuse` is `preamble_snapshot`, the telemetry and the receipt name the snapshot, and the receipt replays with `--verify`.
  - Where the preamble ends is found, not assumed: the leading system messages are rendered alone with the tools, and their tokens must be the prompt's first tokens. Where they are not, nothing is kept.
  - A snapshot whose bytes or record do not check out (a digest mismatch, a damaged record) is removed, the request is served cold with the same answer, and the snapshot is written again; one that is only untrusted under a configured key is refused and left in place. After each write the directory's preamble snapshots are trimmed toward MB megabytes (8192 unless given), the least recently written first. The newest is never removed, even when it alone is over the cap, and one that cannot be deleted stays and stays counted; for the time of one write the directory can hold one snapshot more.
  - A second read found four defects before the merge, each fixed with a test that failed first: a LongRoPE preamble whose rows were on the long factor set was written under a length that says short (it is no longer written); the cap could remove a snapshot a user had named `pre-...` (only names of the server's own shape, `pre-` and 32 hex digits, are the cap's, and that shape is refused to a caller); a file the cap could not remove was retried for ever with the snapshot lock held; and two slots shared one record of which snapshot a turn started from, so a receipt could lose it. A third read found four more of the same kinds: a context could be pinned under a preamble snapshot's name and take its place in a receipt (the shape is refused as a context id too), past 32 entries it could not remove the cap gave up before the ones it could, and one file of a pair left behind made that name unusable (a half pair is cleared and written again).
  - Limits: attention-only models without a KV ring or tied-V (a recurrent fold cannot be cut out of a longer sequence). The write happens after the response, holds the slot for its length and holds a second copy of the preamble's rows in memory while it runs. A changed tool list is another preamble. One directory serves one machine's processes. The first measurement was one file on one machine; CUDA reads came later in this release (R6.81, above).

- **A gate that tells the machine from the engine, two defaults measured and kept, and a count of exact repeats** (R6.73, R3.65, R3.66).
  - **test-mlock tells a machine short of wireable memory from a wrong lock** (R6.73). macOS returns EAGAIN for a lock it cannot make resident when the machine is short of memory, far below its wire limit, and the gate read that as the engine locking wrongly (it failed once in a full gate run on an 8 GB Mac and passed 6 of 6 alone). A refusal the machine itself confirms (it cannot wire that size under the process's own limit) is retried, up to three times a second apart, and when all three are refused the failure says the machine is short of wireable memory; any other failure is a wrong lock and fails at once. A host where the lock lifecycle cannot run (a low hard RLIMIT_MEMLOCK, a privileged process) says NOT RUN instead of passing.
  - **Copy-from-context decoding stays opt-in on the CPU, measured** (R3.65). `--draft-lookup` gives plain decoding's tokens, but on the CPU it is 1.15x on an edit prompt and 11.8% slower on prose, short of the 1.2x and 2% bars, so the default does not change. The record is `docs/compat-reports/r3.65-cpu-lookup-default-2026-11-14/`.
  - **An opt-in count of exact repeats** (R3.66, first slice). With `RUNNER_REPEAT_COUNT=1` the server fingerprints each request (the model, the rendered prompt, the sampling settings, the seed and the token cap; one-way, no content kept) and `/metrics` counts the exact repeats, and among them those an answer cache could serve (greedy or seeded). It measures whether real sessions repeat requests often enough for such a cache to be worth building.
    - The fingerprint hashes what the request's receipt records as shaping the answer, so two requests that differ in a stop string, a schema, `special_tokens` or a scripted reply are not counted as one.
    - **A served completions turn under `special_tokens` now verifies.** Its receipt recorded the spelled control tokens as the output text but did not say `special_tokens` was on, so `runner --verify` decoded them to nothing and read DIVERGED at the first one. The receipt now names `special_tokens`, and the replay spells control tokens as the server did.

- **Starting a run no longer costs a pass over every possible descriptor number, and two results no longer depend on how a compiler vectorized a loop** (R6.75, R6.76, R6.78).
  - **The sweep helper** (R6.75). Every run that loads a model registers itself and starts a small detached helper that clears dead records. Before it started, that helper closed one descriptor number after another up to the process limit. Where the limit is 1,048,576 (a common setting on macOS shells and in containers) that is a million calls with a handful of descriptors open: 0.14 s of CPU for each helper on an Apple M1.
    - The helper is not waited for, so nothing slowed the caller down to match. A script that makes many short runs started helpers faster than the machine retired them: 175 were alive at once on an 8-core laptop, with a load average over 200.
    - On macOS the helper is now started in one call that hands over no descriptor at all. On Linux it is one `close_range` call as before; where the kernel has none or a sandbox refuses it, the open descriptors are listed and closed one by one before the helper starts. The loop over the limit remains only as the last resort, where neither is possible.
    - Measured on the Apple M1, limit 1,048,576: the helper has used 1.8 ms of CPU when it starts, where it had used 143.6 ms. 150 short runs one after another take 9.1 s where they took 11.9 s.
    - `test-instances` holds it: with the limit raised, the helper must have used less than half of what one close per number costs, must hold none of its caller's descriptors, and must lead its own session.
  - **The training losses' normalizer** (R6.76). The cross-entropy, the distillation loss, the DPO scoring pass and the evaluation row each carried their own copy of the same reduction over a row of logits (the maximum plus the log of the summed exponentials). Under `-ffast-math` a compiler may vectorize or reorder each copy its own way.
    - Built with gcc 16.2 for AVX-512, two copies came out one float ulp apart on a row of the Gemma 4 fixture, and the gate that a one-hot teacher reproduces the cross-entropy exactly failed there (73.062160439789295 against 73.062159962952137). The gradients were identical; only the reported loss differed.
    - The reduction is now one function that is never inlined, so every loss reads the same bits for the same row. Hosted CI's compilers happened to compile the copies alike, which is why it was never seen there.
  - **The LongRoPE factor tables** (R6.78). A Phi-3 file loaded past its original context builds a short and a long rotary table; loaded at the original context it builds one. The division by the file's factors stood in a different loop in each case, and under `-ffast-math` gcc may vectorize a float division as a reciprocal estimate with one correction step, which is not always the correctly rounded quotient. Built with `-march=native`, whether it does depends on the host's CPU.
    - On hosted Linux runners with AMD EPYC 9V45 and 9V74 processors (AVX-512) the short table of a load past the original context came out one ulp off the table of a load at it (0.000190929961 against 0.000190929975), and a 20-token sequence no longer computed what it computes at the original context. Six of ten runners showed it; the others, and macOS, did not.
    - Every factor table (Phi-3's two sets, its single set, and `rope_freqs.weight`) is now built by one function with one scalar division an entry. On x86 builds a table entry can move by one ulp, to the correctly rounded quotient; on aarch64 nothing changes. Ten of ten runners pass with it, the affected processors among them. A probe on the same runners shows the cause directly: a plain float division loop built with those flags gives about 1,650 of 4,096 quotients that are not the correctly rounded ones, on every x86 processor tried.
    - The gate now checks the division itself for correct rounding, exactly and with a control, and compares the tables to the bit before it compares logits.

- **Apertus trains a LoRA adapter, and runs on the Apple GPU** (R8.27, R3.59; issue #684).
  - **Training** (R8.27). `--train` on an Apertus model exited with "FFN activation not in the backward (gpt-oss/apertus)". The backward now runs through Apertus's ungated FFN: up, the xIELU activation with each layer's own parameters, then down. The adapter goes on the attention projections and on up and down; the activation's parameters stay frozen.
    - xIELU's derivative is checked against central differences in each of its three pieces and at the two points where they meet. The finite-difference gate runs on an Apertus fixture with per-layer parameters, and on a second one whose wider eps feeds the piece between eps and 0.
    - Training and serving compute the same bytes (the trainer scores served rollouts exactly as the sampler did), and two runs write the same adapter, as for every trained family.
    - **On the real files** (Linux, CPU, 2026-11-14): four steps at rank 8 on bartowski's Apertus-8B-Instruct-2509 Q8_0 and Q4_K_M and on the v1.5 text extraction's Q8_0. Each run wrote the same adapter twice, byte for byte, in about 11 s, and each adapter serves with `--lora` on all 192 projections it covers (six per layer: q, k, v, o, up and down).
    - gpt-oss still refuses training; its sentence now names gpt-oss alone.
    - `--train-gpu` trains Apertus too, within rounding of the CPU as for every family, not byte for byte. On the 2509 Q4_K_M file over four steps the losses agree to about 1 part in 10,000 (2.739774 against the CPU's 2.739494 at step 2), and the adapter's tensors differ from the CPU's by 0.38% at the median and 13% at most, the most on a matrix that starts at zero. A fixture case for it is in the CUDA comparison gate and has not run on a CUDA host yet.
  - **The Apple GPU** (R3.59). The load said "'apertus' FFN activation is not on the metal backend yet" and ran on the CPU. A Metal xIELU kernel now runs the ungated FFN on the device, at each layer's parameters, for decode and prompt batches alike, and an adapter on the up projection goes with it.
    - On Metal's identity routes, greedy output is the CPU's byte for byte on the fixtures (scalar parameters, per-layer ones, a wide eps, and per-layer with a LoRA adapter). Every column of a prompt batch stays within the device's bound of the CPU's rows.
    - **On real weights:** the model's Q2_K (3.29 GB) on an Apple M1's GPU scores a 143-token text with the same first choice as the CPU at all 142 positions and log-probabilities within 0.003 (0.0004 at the mean); the scoring run takes 46 s where the CPU takes 88 s.
    - **Not on an 8 GB Mac for the listed files:** the Q4_K_M (5.06 GB) is larger than that machine's available memory, so the load says so and stays on the CPU, paging at 0.07 tokens a second, as before. The files in the support list have not run on an Apple GPU; a machine with more memory is where they do.
    - Metal has no expm1, so the kernel takes a short series near 0, where exp(x) - 1 would cancel, and precise::exp elsewhere.
    - Several Apertus slots still run one at a time on the Apple GPU (the microbatch takes gated FFNs only), as on CUDA.

- **Phi-3.5 with a context over 4,096 picks its LongRoPE factors per sequence, as the publisher's code does** (R4.40.1; CPU and Apple GPU).
  - A LongRoPE file carries two sets of rotary factors. The publisher's code uses the short set while a sequence is no longer than the model's original context (4,096 tokens on Phi-3.5) and the long set for a longer one. Runner, like llama.cpp, picked the set from `-c`: served with a larger context, every sequence took the long set from its first token, and a short prompt read about fifty times further from the publisher's model (0.205 against 0.004 mean KLD on the same 4,096-token text).
  - Now the set follows the sequence. A prompt of up to the original context is rotated with the short set at any `-c`, to the bit what `-c` at the original context computes. A longer prompt is on the long set from its first token.
  - **On the real file**, bartowski's Phi-3.5-mini-instruct Q4_K_M on an Apple M1's GPU, Runner against itself, bit for bit:
    - a 1,186-token text at `-c 4608` scores exactly as at `-c 4096` (0 of 1,185 positions differ). The engine before the change differed at 1,182 of them, by 0.61 in the scored token's log-probability at the mean.
    - a 4,343-token text scores exactly as the long factors alone score it (0 of 4,342 positions differ).
    - Those are the two arms measured against the publisher's checkpoint on 2026-11-13 (0.0042 mean KLD within 4,096 tokens, 0.0045 past it, on the Q8_0); this read adds no new comparison with the publisher's model. Not read: `-c 8192` (at the time of this read the file did not fit that machine's GPU at that context; R3.68 above changed that, and the read was not repeated) and the real file on the CPU, which the fixture gate holds. The record is [per-sequence-2026-11-14.md](docs/compat-reports/phi-3.5-mini-instruct-longrope-2026-11-13/per-sequence-2026-11-14.md).
  - A sequence that grows past the original context while generating has its positions computed again under the long set, once: about one prefill of 4,096 tokens, in the middle of that reply, and a stop is seen only after it. The reply then continues as a prompt of that length would.
  - A shorter prompt after such a sequence keeps none of its rows (`prompt_reuse` says `rope_set`), and a prefix-cache entry serves only prompts on the set its own length took.
  - A named context pinned from a prompt within the original context does not serve a request longer than that (and the other way round): the request is refused with `context_unavailable`, as for any context that cannot be forked.
  - Not on CUDA yet (R4.40.2): its rope tables are shared by every sequence of a model, so with `-c` over the original context CUDA keeps the long set for every sequence and the load warning stays. A draft model keeps one set as well. Slots of a two-set model are decoded one by one, not in a device microbatch.
  - Gates: `tests/test_longrope_sequence.c` holds on a fixture both tables against the file's factors (to a part in a million: that compares two compilations of one formula) and, bit for bit, a short sequence against a load at the original context, a long one against the long set alone, the crossing against a sequence fed whole, and the way back. `tests/test_phi3_rope.py` holds the served behaviour on the CPU and the Apple GPU.

- **A model loaded from any program reads its KV cache correctly; 18 test programs did not on x86** (R6.74).
  - The f16 KV cache is read back through a table that `f16_init` fills. The `runner` binary calls it at start. 18 C test programs load a model and never did, so on x86 (Linux and Windows) every cached key and value decoded to zero there and attention contributed nothing: a 20-token prompt gave the logits of its last token alone. aarch64 converts natively, so macOS never showed it.
  - No release binary was affected: `runner` always initialised the table. What was affected is what those gates proved on x86. Identities such as "a rewound decode matches a cold one bit for bit" or "split attention equals head-parallel attention" held there between two runs that both ignored the context. Among them: the recurrent rewind, attention split, attention scale, dot route, stop and penalty-window gates.
  - `model_load` now initialises the table itself, once per process and from any thread, so no caller can run a model on a table of zeros.
  - `test-attn-split` checks the premise first: two prompts that end in the same token must give different logits, and neither may equal that token's alone. On the Linux runner it failed before the change ("the logits after 12 tokens equal the last token's alone") and passes after.
  - Found when a new check that two rotary tables give different logits failed on Linux and Windows only.

- **An agent turn on a Qwen3.5-class hybrid no longer re-reads the whole conversation** (R10.27).
  - A hybrid model (Qwen 3.5/3.8, Ornith, Clef, the Granite h-series) can resume a conversation only where it saved its recurrent state. A slot saved it one token short of the prompt's end, inside the generation prompt. Qwen3.5's generation prompt opens a think block that the next request's history is rendered without, so the next prompt parted from the last one just before the saved point and the whole conversation was read again, every turn, on the CPU, CUDA and Metal alike. Measured on Qwen3.5-4B Q4_K_M in a scripted agent loop: 70% of a CUDA turn's time was re-reading (turn 8: 7,194 tokens read again).
  - **Measured after the change**, the same scripted loop (8 turns, a tool result of about 700 tokens a turn, thinking on, history sent without its reasoning) on unsloth's Qwen3.5-0.8B Q8_0, Apple M1, one fresh server a run:
    - Apple GPU, two runs each: the loop takes 50.8 and 49.3 s, where it took 124.2 and 122.0 s. Every turn from the second resumes at the boundary and reads 760 to 973 tokens, where it read 2,441 to 7,499.
    - CPU, one run each: 101.2 s, where it took 339.4 s.
    - All 48 answers (reasoning and content, six runs) are the same.
    - Not measured yet: CUDA. The loop's baseline was measured there; the run after the change waits for that host.
  - A chat, Responses or Messages request now saves the state at the last message boundary, where the generation prompt begins. The next turn resumes there and reads only what is new. No extra memory: it is the same one saved state, taken earlier.
  - The boundary is found, not assumed: the messages are rendered once more without the generation prompt, and their tokens must be the prompt's first tokens. Where they are not, and for a raw `/v1/completions` prompt, the state is saved one token short of the prompt's end as before. At this change 37 of the 46 template families had the boundary; the `[INST]` families, Phi and `raw` did not. R6.81 (above) gave Phi-3 and Phi-4 theirs, so 39 have it; none of the rest is a hybrid. The second tokenizing pass costs about a millisecond per 1,500 prompt tokens, on a hybrid model only.
  - `runner_telemetry.prompt_reuse` says `turn_anchor` for a turn resumed at a message boundary and `turn_mark` for the other kind.
  - Not covered: a history rewritten before the last message boundary (a compacted tool result, an edited earlier turn) still reads everything again. An append-only client reads the generation prompt again each turn, 2 to 5 tokens more than before.
  - The resumed turn's greedy answer is a fresh slot's, and the engine's resume is bit-exact; a resumed prefill is not promised bit-identical to a cold one, as before.

- **The fidelity index names more of what it lists, a Metal decode's host time measured, and a rewrite that keeps its lineage** (R7.21.1, R7.21.2, R3.64, R17.1).
  - **The engine behind an endpoint** (R7.21.2). `scripts/gold-logits.py` now records which engine served each side: an HTTP endpoint is asked what it is (Runner's `/v1/capabilities`, llama.cpp's `/props`, else the server's own header, else "unknown"), and a score file is Runner's. The index's "read with" column shows it, for example `llama.cpp b10353`.
  - **The join is filled from the report folders** (R7.21.1). 124 sides are now named by the README of their own report folder, each entry citing the lines that name its repository, file and, where printed in full, its sha256; the index refuses an entry whose cited lines do not say it. Sides whose file is not identified went from 230 of 269 to 121. The rest are lab conversions and diagnostics, or sides whose folder does not name the file, and stay listed as not identified.
  - **What a Metal decode does on the host per token, measured** (R3.64). Outside the device forward, 0.04 to 0.36 ms of a 25 to 64 ms token (at most 0.7%), greedy and sampled, on a 4B and a 1.7B file: the logits are read in place from shared memory, and nothing is copied. The record is `docs/compat-reports/r3.64-metal-host-per-token-2026-11-14/`. Nothing changed: there is no host stage worth moving on Metal. The CUDA side, where the logits and a token's KV rows are copied back, is not measured yet.
  - **A rewrite never overwrites the record it links** (R17.1). A rewrite's record links the record its input came with. A second in-place rewrite (`-m m.gguf --rewrite m.gguf`) would have written its own `m.gguf.quant.json` over that very record, leaving the link pointing at a record that no longer exists. It is now refused before anything is written; rewriting the same input to a new file keeps both records.

- **Packaging for scoop and winget, a fidelity index, and rewrite records that say what they did** (R7.8.3, R7.8.2, R7.21, R17.1).
  - **A rewrite's record says what it did** (R17.1). The `.quant.json` record beside a rewritten file named the requested type and nothing of the outcome: a `RUNNER_REQUANT_ONLY=attn_q` run read "target q8_0" with 2 of 20 tensors in scope, and a Q4_K to q4_0 request the size check declined read like one that converted every tensor. The record now carries `tensors` (converted and kept), and `requant_only` and `force_requant` when those switches scoped or forced the conversion.
    - An in-place rewrite (`-m F --rewrite F`) now names the file it replaced as its input: the input is hashed before the new file is installed over it, where the record used to name the output as its own parent.
  - **scoop and winget manifests for the Windows binary** (R7.8.3, R7.8.2). `scripts/package-manifests.py --write X.Y.Z` renders both from the release's own `SHA256SUMS`, so each names the released `runner-windows-x86_64.exe` by the digest the release published, and the release checklist runs it after each release.
    - scoop: the bucket is this repository (`bucket/xyntetik-runner.json`). `scoop bucket add xyntetik https://github.com/Joakimpalm-Zen/xyntetik-runner`, then `scoop install xyntetik/xyntetik-runner`, puts `runner` on PATH.
    - winget: `packaging/winget/manifests/x/Xyntetik/Runner/1.18.0/` holds the three manifests of a portable package, laid out for a pull request to microsoft/winget-pkgs. Microsoft's submission rules ask for a virus-free installer from the publisher's release location and a silent install, and name no code-signing requirement; an unsigned binary does risk an antivirus scanner's false positive, which would hold the submission.
    - Both manifests validate against the official schemas (scoop's `schema.json`, winget's 1.9.0 manifest schemas). Neither has been installed on Windows yet, and the winget submission is not made.
  - **A fidelity index of every file scored against its publisher's reference** (R7.21). `docs/fidelity-index.md` and the site's `/fidelity/` page list every side of every gold-logits report, 269 sides in 181 reports today: 140 pass and 129 fail the bar (mean KLD at most 0.05, margin-qualified top-1 at least 97%), failing rows first, each with the reference at its revision, the window, the numbers and the report.
    - Nothing on the page is typed. `scripts/fidelity-index.py` computes it from the reports, and `--check` holds the committed pages to their render.
    - Which file a side scored comes from the report, a small join file, or a file name that appears once in the support roster. At this slice 230 of the 269 sides did not say (121 after the later slice above), and they are listed as "file not identified" rather than left out.
    - `scripts/gold-logits.py --gguf-a FILE --repo-a REPO` (and `-b`) now records each side's file by repository, name and sha256, so new reports identify themselves.

- **A derive card's command reproduces the file and its measurement** (R4.45). The command a card prints under "Recipe", and the record's `command`, left out `-c`, which changes the scoring, and `--gpu`, `--credit` and `--compare`; a reader of a real card could not repeat the measurement from it.
  - The command now carries them, each argument quoted as a shell reads it. `-t` stays out: it changes neither the file nor the numbers.
  - A parent in several files is named shard by shard on the card, with each shard's sha256, since the command names only the first.
  - Tensors held at the top rung for want of importance data are stated with what they take: `recipe.held_bytes` in the record, bytes and GB on the card.
  - **An unreachable `--target-size` is refused before anything is costed.** The size with every candidate at the lowest rung is known from the header; derive now names it and says to add a lower rung or raise the target. It used to cost every tensor first (80 minutes on a 27B parent) and refuse afterwards.

- **`--rewrite` uses its threads** (R4.44.2). The step that writes a file, which `runner derive` runs after planning, quantized every row on one thread and ignored `-t`: about 75 minutes to write a 16 GB file from a 27B parent on a 40-thread host.
  - A plain rewrite now quantizes a tensor's rows on the thread pool, in batches written in row order, so the file is byte for byte the one-thread file. A merge (`--merge-lora`) and an expert prune stay on one thread.
  - **Measured** on a 1.7B Q8_0 parent rewritten to q4_k, Apple M1: 85 s on one thread, 21 s on eight, identical bytes.
  - Without `-t` it uses every CPU, and the final line states the thread count.

- **`runner derive --target-size` takes a split parent** (R4.44.1). A parent in several shards was costed whole and then refused by the planner, which opened the first shard alone: "the report names X and the parent has no such tensor", after the costing had run.
  - The planner now reads the whole set, the parent's size is every shard's, and the record's `parent.parts` names each shard with its sha256 and bytes (`parent.sha256` stays the named shard's).
  - Each later shard repeats the metadata, so a plan from a split parent overstates the single file it writes by that much, and the file comes in under the target.

- **`runner derive`'s costing step uses its threads** (R4.44). `--quant-error`, which `derive --target-size` runs to cost every tensor at every candidate type, was one serial loop and ignored `-t`: on a 27B parent it ran about 85 minutes on a 40-thread host with nothing printed.
  - A tensor's rows are now costed on the thread pool, each into its own cell, and summed in row order, so the report is byte for byte the one-thread report (and the report of the code before this change).
  - **Measured** on a 1.7B Q8_0 parent costing three types, Apple M1: 177 s on one thread, 37 s on eight, identical bytes.
  - Without `-t` it uses every CPU. It prints its progress every 15 seconds and its thread count at the end.

- **gpt-oss-20b measured, not admitted** (R4.39.9). ggml-org's `gpt-oss-20b-MXFP4.gguf`, against OpenAI's checkpoint computed in float32 with its MXFP4 experts dequantized exactly, reads 0.0709 ± 0.0143 mean KLD over 544 positions, over the bar of 0.05; its margin-qualified top-1, 98.02%, passes that half of the bar.
  - **Not Runner's gap:** llama.cpp reads the same file at 0.0672 on the same window, and the two engines agree on the top-1 token at 95.6% of positions.
  - **The file's own precision:** its attention, embedding and output tensors are Q8_0 where the publisher's are bf16; only the experts are the publisher's MXFP4.
  - **The text is bare corpus text, outside a harmony-trained model's usual input;** a harmony-framed read is a method change, which the owner approved on 2026-11-13 as the item's next step: a row only if that read passes, with both reads stated.
  - **Nothing on the roster changes:** no row and no cells; the gpt-oss family line stays as it was, and the manifest entry gains a sentence naming the read. The record is [docs/compat-reports/gpt-oss-20b-2026-11-13](docs/compat-reports/gpt-oss-20b-2026-11-13/README.md).

- **Mistral-7B-Instruct-v0.3 joins the roster on the CPU and CUDA, two files** (R4.39.8). bartowski's Q8_0 and Q4_K_M of Mistral AI's Mistral-7B-Instruct-v0.3 (Mistral AI publishes no GGUF; lmstudio-community's files are byte-identical), against the publisher's checkpoint computed in float32 over 543 positions inside 4,096 tokens: Q8_0 0.0011 ± 0.0002 mean KLD and 100% margin-qualified top-1, Q4_K_M 0.0219 ± 0.0013 and 99.23%.
  - **Architecture llama, family Mistral:** every v0.3 GGUF declares `llama`, so the arch-mistral placeholder row is removed. The engine's `mistral` architecture name stayed at this change and was removed later in this release (R4.39.13, in the deprecation review above); the template and the sampler preset of that name remain.
  - **Tokenizer:** 0 of 721 corpus strings differ from the publisher's SentencePiece model, the gated reference. The repository's tokenizer.json differs on 44 of 721, 40 of them strings that begin with whitespace (informational).
  - **Template:** Runner serves the publisher's current v0.3 template (the `mistral` conformance family, 18/18 in text and tokens). The template the files embed is the older v0.1 form, against which the `mistral-file` family keeps its 7 known differences.
  - **Cells:** tier-smoke CPU and CUDA pass for both files, with the same reply bytes on both backends, and the Q4_K_M passes on Metal with those bytes too; the LoRA train and serve smoke passes on both. The Q8_0 (7.70 GB) is over an 8 GB machine. The record is [docs/compat-reports/mistral-7b-instruct-v0.3-2026-11-13](docs/compat-reports/mistral-7b-instruct-v0.3-2026-11-13/README.md).

- **Granite 4.0 H Micro joins the roster on the CPU and CUDA, two files** (R4.39.7). IBM's own Q8_0 and unsloth's Q4_K_M of IBM's granite-4.0-h-micro, a Mamba-2 hybrid, against the publisher's checkpoint computed in float32 over 544 positions: Q8_0 0.0025 ± 0.0002 mean KLD and 100% margin-qualified top-1, unsloth Q4_K_M 0.0490 ± 0.0048 and 98.28%.
  - **Not admitted:** IBM's own Q4_K_M, the file most people fetch, at 0.0854 and 94.85%. llama.cpp reads the same file at 0.0888, so the loss is the file's. Both rows say this first in their limitations.
  - **The unsloth file passes on its point estimate only:** its bootstrap 95% interval, 0.0407 to 0.0596, crosses the bar of 0.05. The Q8_0 is the fidelity file.
  - **Cells:** tier-smoke CPU, CUDA and Metal pass for both files, with the same reply bytes on all three backends. Training and adapter serving are refused for Mamba-2 hybrids (Train n/a). The arch-granitehybrid placeholder row is removed.
  - **Tokenizer and template:** 0 of 721 corpus strings and 0 of 99,474 vocabulary entries differ from IBM's tokenizer.json. The `granite40h` conformance family was already 21/21 in text, the default system turn included, and is now 21/21 in tokens with h-micro's file as its tokenizer. The record is [docs/compat-reports/granite-4.0-h-micro-2026-11-13](docs/compat-reports/granite-4.0-h-micro-2026-11-13/README.md).

- **A Phi-3 load with a context over the model's original one says what that costs** (R4.40). Phi-3.5 ships two LongRoPE factor sets. Runner, like llama.cpp, picked the long set when `-c` is over the original context (4,096) and applied it from the first token; the publisher's code applies it only to a sequence longer than that. This entry is the first step. The per-sequence choice followed in the same release on the CPU and the Apple GPU (R4.40.1, above); what is described here is still how a CUDA load behaves.
  - **Measured** on bartowski's Phi-3.5-mini-instruct Q8_0 against the publisher's checkpoint in float32, one window of 272 positions of a 4,096-token text: 0.0042 mean KLD at `-c 4096` and 0.2052 at `-c 8192` (llama.cpp: 0.0073 and 0.2071).
  - **Past 4,096 the long set is right:** on 114 positions at 4,300 to 5,995 of a 6,200-token text, where the publisher's code uses the long factors too, Runner at `-c 8192` reads 0.0045 ± 0.0007 (llama.cpp 0.0252 ± 0.0028). The gap is only which set a sequence under 4,096 tokens gets. The record is [docs/compat-reports/phi-3.5-mini-instruct-longrope-2026-11-13](docs/compat-reports/phi-3.5-mini-instruct-longrope-2026-11-13/README.md).
  - **What changes:** the load prints one warning line when the long factors are in use, naming the context that avoids it. This step changed nothing in what the model computes, and the default context (4,096) never used the long factors.
  - **Not fixed by this step:** choosing the factor set per sequence, as the publisher's code does. R4.40.1 (above) does it on the CPU and the Apple GPU; CUDA still applies the long set from the first token.

- **Phi-3.5-mini-instruct joins the roster on the CPU and CUDA, two files** (R4.39.5). bartowski's Q8_0 and Q4_K_M of Microsoft's Phi-3.5-mini-instruct (Microsoft publishes no GGUF), against the publisher's checkpoint computed in float32, over 544 positions inside the original 4,096-token context: Q8_0 0.0038 ± 0.0003 mean KLD and 100% margin-qualified top-1, Q4_K_M 0.0423 ± 0.0025 and 98.97%.
  - **Known limit when the rows were measured, stated first in both:** with a context over 4,096, Runner applied the model's long LongRoPE factors from the first token, as llama.cpp does, where the publisher's code applies them only once a sequence passes 4,096 tokens. Since R4.40.1 (above) the CPU and the Apple GPU choose per sequence; CUDA still applies the long set from the first token. On the same text the Q8_0 reads 0.0042 mean KLD at `-c 4096` and 0.2052 at `-c 8192` (llama.cpp: 0.0073 and 0.2071). Runner's default context for this model, 4,096, uses the short factors.
  - **Cells:** tier-smoke CPU, CUDA and Metal pass for both files with the same reply bytes on all three backends; the LoRA train and serve smoke passes on both. The arch-phi3 placeholder row is removed.
  - **Tokenizer and template:** 0 of 721 corpus strings differ from the publisher's tokenizer.json; the `phi3` conformance family is 16/16 in text and tokens. The record is [docs/compat-reports/phi-3.5-mini-instruct-2026-11-13](docs/compat-reports/phi-3.5-mini-instruct-2026-11-13/README.md).

- **StableLM 2 1.6B Chat joins the roster on the CPU, and its default system turn is written as its template writes it** (R4.39.3). One row, mradermacher's Q8_0 of Stability AI's stablelm-2-1_6b-chat (Stability AI publishes no GGUF of this size), against the publisher's float32 checkpoint: 0.0041 ± 0.0003 mean KLD and 100% margin-qualified top-1 over 544 positions inside the model's 4,096-token context.
  - **Behaviour change:** a chat request without a system message on a StableLM 2 file now carries the publisher's default system turn, `You are a helpful assistant.`, which its template writes on every such conversation and Runner did not (11 tokens short). template_default_system's entry is keyed on the template's own jinja literal, not on the sentence, which other ChatML templates can hold elsewhere; no other roster file or conformance family carries the literal.
  - **CPU only, on every build:** the model normalises with LayerNorm and the GPU backends implement RMSNorm only, so a CUDA or Metal build serves it on the CPU; the support page marks CUDA and Metal n/a. Training is refused at load.
  - **Measured, not admitted:** the plain repository's Q4_K_M (0.111) and mradermacher's i1 Q4_K_M with an importance matrix (0.066, its KLD point estimate over the bar).
  - **Tokenizer and template:** 0 of 721 corpus strings and 0 of 99,474 vocabulary entries differ from the publisher's tokenizer.json; a new `stablelm2` conformance family, 16/16 in text and tokens. The record is [docs/compat-reports/stablelm-2-1.6b-chat-2026-11-13](docs/compat-reports/stablelm-2-1.6b-chat-2026-11-13/README.md).

- **Qwen2.5-1.5B-Instruct joins the roster: two qwen2 rows in the Qwen2 family** (R4.39.2). bartowski's Q8_0 and the publisher's own q8_0, each against Qwen's BF16 checkpoint computed in float32. The family had no file with a cell.
  - **Fidelity** (two windows, 600 positions): bartowski's Q8_0 0.0033 ± 0.0003 mean KLD, 100% margin-qualified top-1, the fidelity file; the publisher's q8_0 0.0297 ± 0.0012, 99.75%, which llama.cpp reads at 0.0324 on the same file and window.
  - **Why the publisher's file reads nine times higher:** its layer norms carry a per-channel factor that its q_proj divides back out (the product equals the checkpoint's within Q8_0's error), and it carries an untied output head, consistent with an equalization pass before quantizing. A Q8_0 converted here from the checkpoint reads 0.0033, and bartowski's Q8_0 is byte-identical to it in every tensor. The publisher's 0.5B q8_0 shows the same rescaling.
  - **Measured, not admitted:** the publisher's q4_k_m (0.0798, under both bars) and bartowski's Q4_K_M with its importance matrix (0.0516 ± 0.0025, 97.97% margin-qualified; the KLD point estimate is over 0.05).
  - **The architecture placeholder goes:** the arch-qwen2 row is removed. On load both files resolve to template chatml and sampling preset qwen2.5.
  - **Tokenizer and template:** 0 of 721 corpus strings and 0 of 150,186 vocabulary entries differ from the publisher's tokenizer.json; the chatml conformance family, whose tokenizer list now includes this q8_0, is 21/21 in text and tokens. The record is [docs/compat-reports/qwen2.5-1.5b-instruct-2026-11-13](docs/compat-reports/qwen2.5-1.5b-instruct-2026-11-13/README.md).

- **`runner attest keygen` never replaces a key** (R6.68.59.1). A second keygen on a path that already held a key replaced it and exited 0. The old identity could then sign nothing more, and nothing said so. A path that holds a file is now refused, the message names the file, and the file is left as it was, bytes and mode.
  - **Behaviour change:** a script that runs keygen into the same path twice now gets exit 1 on the second run. Give it a new path, or remove the old file first if retiring that key is what you mean.
  - **Unchanged:** records a key already signed still verify against its public key; the key file is created with mode 0600 as before.

- **SmolLM2 joins the roster: three llama rows in the SmolLM family** (R4.39.1). bartowski's Q8_0 of HuggingFaceTB's SmolLM2-135M-Instruct, and bartowski's Q8_0 and Q4_K_M of SmolLM2-1.7B-Instruct, each against the publisher's BF16 checkpoint computed in float32. The family had no file with a cell.
  - **Fidelity** (two windows, 595 positions): 135M Q8_0 0.0074 ± 0.0005 mean KLD, 100% margin-qualified top-1; 1.7B Q8_0 0.0041 ± 0.0003, 100%; 1.7B Q4_K_M 0.0494 ± 0.0023, 98.6%, a file that sits on the bar (bootstrap 95% interval 0.0450 to 0.0542), the Q8_0 being the fidelity file of the pair.
  - **Measured, not admitted:** the publisher's own GGUF of the 1.7B (a q4_k_m with no importance matrix) at 0.102 mean KLD, which llama.cpp reads at 0.125 on the same file; and bartowski's 135M Q4_K_M at 0.062.
  - **The 135M Q8_0 is the file CI runs.** `download-model.sh` now fetches it from bartowski's repository at revision 09816acd instead of following main; the bytes and the sha256 pin are unchanged. unsloth's Q8_0 carries the same tensor data.
  - **The architecture placeholder goes.** Every SmolLM2 GGUF declares `llama` (no published file carries "smollm"), so the rows are llama rows in the SmolLM family, and the arch-smollm row is removed. On load the files resolve to template chatml, tokenizer pre smollm and sampling preset smollm2.
  - **Tokenizer and template:** 0 of 721 corpus strings and 0 of 48,821 vocabulary entries differ from the publisher's tokenizer.json; conformance 16/16 in text and tokens. transformers 5.16.1 reads this tokenizer without its Digits pre-tokenizer, so the reference ran on transformers 4.57.1; `docs/measure-a-quantized-file.md` says so. The record is [docs/compat-reports/smollm2-2026-11-13](docs/compat-reports/smollm2-2026-11-13/README.md).

## v1.18.0 - 2026-11-13

- **Apertus: a turn ends where the model closes a tool call** (R2.16). The publisher's generation settings end a reply at `<|tools_suffix|>` as well as at `<|assistant_end|>`; the GGUF files declare only the second, and Runner followed the files. On a turn with no tools declared, the 2509 model sometimes ends its reply with a `display_answers` call (14 of 27 replies over 9 prompts on one host, mostly on arithmetic word problems; none on 160 ordinary questions on another), and Runner then let it run on and write an invented result for that call (`["Answers displayed"]`) into the content. Runner now stops at `<|tools_suffix|>` for this family, as the publisher's own stack does.
  - **Unchanged:** turns with tools declared, which are constrained to the call document and never reach that token; every other family, which does not stop on this token.
  - **Still there:** the call itself, which the model writes before the stop, remains in the content of such a reply.
  - **Measured on the real files, on Linux and Windows CUDA:** every reply that wrote the call ran on before (16 of 16 on one host, 8 of 8 on the other) and none does now; every other token is unchanged, and the pinned outputs of the three Apertus rows are unchanged.
  - **The 2509 rows say so**, and also that 2509 opens no deliberation with thinking on (see R2.15, whose entry named the wrong tokens for 2509 and is corrected).
  - **Windows CUDA pins for the three Apertus rows**: each is byte for byte the Linux pin.

- **Apertus v1.5 8B joins the roster on a third party's text-only extraction** (R4.38.1): one row, andreasmartin's Q8_0 of andreasmartin's extraction of swiss-ai's Apertus-v1.5-8B (swiss-ai publishes no GGUF). The publisher's model also reads images and audio; this file and Runner do not.
  - **Fidelity:** against swiss-ai's BF16 checkpoint computed in float32 (on swiss-ai's own transformers branch, since no release has the class), 0.0036 ± 0.0003 mean KLD and 100% margin-qualified top-1 over 600 positions. Every trunk tensor equals the publisher's within Q8_0's error. Colby's Q4_K_M of the same extraction was measured and not admitted (0.166, 89.8%; its header carries no importance matrix).
  - **The extraction's 200 own output rows** (the publisher's omni special tokens, ids 131072 to 131271, untrained, near the mean row): at temperature 1 about one generated token in 3 million is one of them, invisible (measured over teacher-forced text); greedy decoding never emits one, and nothing excludes them. They move the KLD by less than 1e-8.
  - **The tokenizer** matches the publisher's on every corpus string. The publisher's normalizer rewrites eleven spelled patterns (`<think>`, `</think>`, `<answer>` among them) that Runner reads as characters; the compat check gates the two vocabulary entries this changes. With no system message, the publisher's default persona (which claims images and audio) is not written.
  - **Thinking** is split from the answer on the chat, Responses and Messages surfaces (R2.15), measured on this file. Tool calls and structured output generate the same tokens as before it. CPU and CUDA run the whole model; Metal is not measured; training is refused. The record is [docs/compat-reports/apertus-v1.5-8b-text-2026-11-13](docs/compat-reports/apertus-v1.5-8b-text-2026-11-13/README.md).
  - **Tool results are framed as v1.5's template frames them.** swiss-ai's Apertus-v1.5-8B template writes the results that answer a call between `<|tool_output_start|>` and `<|tool_output_end|>`, where 2509's writes them as one `[`...`]` list; Runner wrote 2509's form for both, one token short on every turn that carried a result.
    - **A named variant, `apertus15`.** It is selected by `<|tool_output_start|>` in the file's template, or in its vocabulary when the file carries no template text (2509's has neither), and `--chat-template apertus15` names it. It differs from `apertus` only in that framing: one renderer, one tool protocol, and one control-token think pair for the reasoning split (R2.15), with the two ids under one predicate.
    - **Conformance:** a new `apertus15` family against the publisher's template at 1519de0a, byte-identical to the one the text-only extraction's GGUF carries. 25 cases in text and tokens, and one the reference refuses (a system message mid-history). Accounted deviations, as for 2509: BOS is the tokenizer's, and the default system turn is omitted. v1.5's default carries no date; Runner omits it because it does not invent a persona the caller did not ask for, and that one claims images and audio.

- **Apertus: thinking is separated from the answer** (R2.15). With `enable_thinking` on, an Apertus model's whole deliberation came back as the answer, unmarked, and `reasoning_content` was empty. The model marks its deliberation with two control tokens, which decode to no text, and Runner finds a reasoning block by reading text. A chat turn now reads those two tokens by name: `<|inner_prefix|>` and `<|inner_suffix|>`, in both the v1.5 and the 2509 files. Measured on v1.5, which deliberates. The 2509 model opened no deliberation on any prompt tried, on Runner (9 prompts) or on the publisher's own stack (3), so its `reasoning_content` stays empty: the split is wired for it and has nothing to split.
  - **What a client sees:** `reasoning_content` on `/v1/chat/completions` (streamed and not), a reasoning item on `/v1/responses`, a thinking block on `/v1/messages`, and the answer alone as the content. `/v1/messages` refused `thinking: enabled` for this family before.
  - **Unchanged:** a turn without thinking; a raw `/v1/completions`, whose text is the tokens as they decode.
  - **A stop string now applies to the answer.** Before, the deliberation was part of the content, so a `stop` string that appeared inside it cut the turn there, mid-deliberation. The deliberation now runs to its close and the stop is matched in the answer, as on the families whose thinking is marked in text.
  - **Tool calls and structured output are untouched:** with a JSON schema, JSON mode or a tool constraint the family's turn is the constrained document from its first token, as before, with thinking on or off; the model does not deliberate there.

- **Apertus-8B-Instruct-2509 joins the roster on bartowski's Q8_0 and Q4_K_M** (R4.38): two rows, one per file, for swiss-ai's instruction model on the apertus architecture, which had no file on the support page. Against swiss-ai's BF16 checkpoint computed in float32 over 600 positions, the Q8_0 reads 0.0054 ± 0.0003 mean KLD and is the fidelity file; the Q4_K_M reads 0.0492 ± 0.0024 against a bar of 0.05, one of its two windows of 300 reads 0.0526, and a different conversion read 0.0507 in the golden pass. Both run on the CPU and, fully offloaded, on CUDA; on Metal the load runs on the CPU, because the xIELU activation is not on the Metal backend yet, and training is refused because it has no backward. The tokenizer matches the publisher's on every corpus string and vocabulary entry, and the conversation template on every expressible case. The record is [docs/compat-reports/apertus-8b-instruct-2509-2026-11-12](docs/compat-reports/apertus-8b-instruct-2509-2026-11-12/README.md).
  - **The family's placeholder row is gone.** Apertus was listed as an admitted architecture with no file and no cell; the two file rows replace that row, so the family's line on the support page reads from real files.

- **A tier-smoke pin names the commit its binary was built from** (R6.67). `scripts/tier-smoke.py` recorded the commit as the HEAD of the checkout running the script, so a binary built in another worktree or on a branch pinned a commit that never produced its bytes.
  - **The binary states its source.** A build stamps git's HEAD, and whether tracked files differed from it, into the binary, and `GET /v1/runner/provenance` reports them as `build.commit` and `build.dirty` beside the binary's sha256 and compiler. A build outside a git tree reports `null`. Only one object is rebuilt when the commit changes.
  - **The pin and the record take it from there, and they never borrow the checkout's HEAD.**
    - **Writing a pin needs that commit.** `--pin` refuses when the binary reports none (an older binary, one built outside git) or was built with tracked changes, says to build from a clean checkout of a commit, and writes nothing. `--allow-unknown-commit` writes the pin with commit `null` and the reason in the pin.
    - **Checking or recording against a pin does not.** It records commit `null` and warns once.

- **CUDA: two kernel width rules from the audit of fixed-step kernels** (R6.68.111, R6.68.112).
  - **CUDA keeps a model whose attention heads are an odd width on the CPU** (R6.68.112): the device attention kernels that every other kernel hands an odd width to walk a head in pairs, so on the first prompt the prefill kernel failed with a misaligned address and the backend was released mid-request (the CPU finished it). Such a model now loads on the CPU and says why, and `--info fit` reports the CPU for it instead of a device split. No published model has an odd head width; the CPU and Metal take one.
  - **The CUDA NVFP4 tensor-core GEMM no longer reads past a row** (R6.68.111): for a row whose width is not a whole number of the GEMM's 128-wide steps (64 times an odd number), its stager read the next row's first block, and 36 bytes past the end of the tensor on the last row. The block was always multiplied by zeros, so no value changed. The stagers now share one tail rule that writes zeros there without reading.

- **Every record and JSON line the CLI writes is JSON even when the forward is not finite** (R6.68.115). The server's responses took this rule in R6.68.114; this is the rest of what the runner writes as JSON or JSON lines. JSON has no NaN and no infinity, and the C library writes them as `nan` and `inf`, which no parser reads. A number that can be non-finite is now written as `null`, and where a non-finite number means the run failed, the command says so and exits 1. Each fix has a test on a model whose embedding table is NaN in every row.
  - **`--score` writes `null` for a log-probability that is not finite, and exits 1.** The log-probabilities, the `--score-top` lists and the totals read `nan` and the command exited 0. A suppressed token scores -1e30, which is finite, so a non-finite log-probability means the forward failed, and `--score` already exits 1 when a forward fails outright. The perplexity alone can still overflow on a finite run (a mean past 709 nats): it is written as `null` and the exit stays 0.
  - **`--train-logprobs` writes `null` for a log-probability that is not finite.** A step's line is written as the forward makes it, before the step's own check stops a non-finite run, so the one line written read `nan`. The run still stops there with exit 1.
  - **A `--train-eval` loss that is not finite stops the run with exit 1**, as a training step's loss already does. The line read `nan`, and a NaN loss at step 0 also became the kill rule's baseline, so `--kill-at` killed the run on a number that is no loss. The error names the set and the step, and the step's eval line is not written.
  - **A `--train-dpo` step that is not finite stops the run with exit 1 before the optimizer touches the adapter.** DPO checked nothing: on a non-finite forward every step's line read `nan`, the step applied the NaN gradient, and the run exited 0 with an adapter and a record. It now takes the `--train` step's rule, over the loss, the margin, the four log-probabilities and the gradient.
  - **`--quant-error` writes `null` for a tensor whose quantization error is not finite.** A tensor holding a NaN (or a value whose square overflows) has no error to cost, and the report read `nan` there, so a planner could not read any of it. The exit is unchanged.
  - **The activation trace and the MoE route trace write `null` for a number that is not finite.** `RUNNER_ACT_TRACE` is how a non-finite forward is localized, and its rows' norms and values read `nan` exactly there, so the file did not parse; a row's hash is still its bytes. `RUNNER_MOE_TRACE`'s gates and norms read `nan` for a NaN router; the picked experts, which `RUNNER_MOE_REPLAY` reads, are unchanged.
  - **The `--merge-lora` record writes `null` for a kept-delta fraction that is not finite.** A weight that is not finite, in the adapter or in the base under it, made the record's `delta_retained` read `nan`. Such an adapter is now refused when it is read, and such a base fails the merge's floor (both below); under `--merge-allow-erased` the record says `null`.
  - **A LoRA adapter that holds a NaN or an infinity is refused where it is read, naming the tensor and the value** (R6.68.116). Serving with `--lora`, a per-request `--adapter`, a training run that continues or resumes from an adapter, and `--merge-lora` all read through one of two loaders, and neither looked at the values: served, such an adapter made every logit NaN; merged, it wrote a model whose weights are not numbers. Both loaders now check every value of A and B as they convert them, about 5 ms over the 16.5 million values of a 66 MB Qwen3-4B adapter.
  - **`--merge-lora` fails closed when the kept fraction of the delta is not a number** (R6.68.116). The erased-delta floor and the record's survival block were guarded by comparisons a NaN fails, so with a weight of the base that is not finite the merge skipped the floor, dropped the block and wrote the file. A fraction that is not a number is now not above the floor: the merge is refused and nothing is written. `--merge-allow-erased` still writes it, with the block and `null`.
  - **The scripts that write numbers they computed refuse to write NaN or an infinity** (R6.68.116). Python's `json` writes them as `NaN` and `Infinity`, which other JSON readers refuse, so `scripts/clef-gold.py` would have written a gold file no one else could read from a non-finite torch reference. The 44 scripts that compute what they write (with torch, numpy, `math`, `statistics` or plain arithmetic) now dump with `allow_nan=False` and fail instead. Two wrote an infinity on purpose: `act-trace-diff.py`'s distance between rows of different widths and `weight-io-bench.py`'s ratio over a pass too fast to time are `null` now. `act-trace-diff.py` also reads the runner's `null` trace values: two rows match only if their nulls stand at the same places.
  - **`confirm_below` answers that a turn needs confirmation when its forward was not finite** (R6.68.118). The decision capture compared NaNs and recorded no decision, and the answer only looked at recorded decisions, so a turn no number supported read `needs_confirmation: false`. A probed row that is not finite now makes the answer true. No field is added: the signal is `needs_confirmation: true` with a `null` minimum.
  - **`/v1/decide` and `/v1/rerank` refuse with 500 when a score is not finite, and `--decide` exits 1 with the same words** (R6.68.119). Their scores are their answer, and from a non-finite forward they answered 200 anyway: decide an `argmax` (its comparison skipped NaN, so option 0 or a finite one won) beside `null` probabilities, rerank an order sorted by a comparator a NaN broke. They now refuse, as embeddings do. Rerank's sort also orders a NaN last, consistently, whatever reaches it. `/v1/systemone` already refused (500, "the decision head produced a non-finite score"); a test now holds it.

- **Muse tool calls: an answer that ended is delivered however the stream was chunked** (R6.68.117). On a streamed Muse turn with native tool calls, an answer to the user ends at `<|eot|>`. When that end and the opening of a later `<atem:invoke` reached the stream reader in one piece, the reader waited for the invoke to close: the answer was never delivered and the turn ended with a tool-call error. The same bytes arriving one at a time gave the answer. The reader now follows the order of the turn.
  - **Reach:** it needs bytes after the answer's `<|eot|>`, which a model that stops at its end token does not write. The tool-stream fuzz target found it; its input is now in the corpus.

- **Embeddings run on the GPU for a fully offloaded model; two batch-only Apple GPU defects are fixed; a response stays valid JSON when a forward goes non-finite** (R6.68.107, R6.68.109, R6.68.113, R6.68.114).
  - **`/v1/embeddings` uses the GPU when the whole model is on it** (R6.68.107). With every layer offloaded, an embeddings request ran its forward on the CPU: the readout set the device aside because a full offload keeps the hidden rows on the device. The device hands those rows back when asked, and the Clef readout has asked since it was admitted; embeddings now ask the same way through the same code. A partial offload already used the device.
    - **Measured** (Qwen3-4B Q4_K_M on one Apple GPU, 16 inputs, 2,882 tokens, two interleaved rounds each): 84.7 and 85.3 s before, 32.3 and 32.2 s after, so 34 to 89 tokens a second.
    - **Measured on CUDA** (Mellum Q4_K_M, 64 inputs, 1,142 tokens, four interleaved rounds each with a fresh server, medians of 12 timed batches): 11.84 s before, 3.59 s after, so 96 to 319 tokens a second; the server's CPU time for a batch went from about 230 CPU-seconds to 3.5.
    - **The vectors** are the device's forward instead of the CPU's, so they change in their last digits: the lowest cosine between before and after over those 16 inputs is 0.999998. A server started with `--gpu off` gives the same vectors as before.
    - **Unchanged:** a model whose backend cannot hand rows back (the wide hyper-connection residual) still embeds on the CPU.
  - **Apple GPU: a prompt batch through an expert layer whose width is not a multiple of 32 gives the right answer** (R6.68.109). The grouped expert kernel for prompt batches steps its input 32 wide and has no step for a remainder. The dense kernel of the same shape is only used when the input is a whole number of steps; the expert kernel had no such rule, so on a sparse-MoE file whose expert layer is 16 wide it read past each weight row and each activation row. On the 512-wide recurrent MoE test fixture the log-probabilities after a batched prompt were off the CPU's by up to 0.71; they are now within 2.4e-4. Both kernels share one rule, and a tensor that fails it takes the per-slot kernel.
    - **Who was exposed:** a file whose expert tensors are F32 or F16 with an expert width or model width that is not a multiple of 32. A quantized tensor cannot have such a width (its rows are whole blocks of 32 or 256), so quantized expert tensors were never affected. One token at a time never took this kernel, which is why `--score` agreed.
  - **Apple GPU, `RUNNER_METAL_MOE_MM=half`: when the half-staged expert kernel cannot get its scale buffer, those experts take the f32-staged kernel** (R6.68.113). The half-staged kernel scales each activation row by its largest magnitude, which a pass writes into a scratch buffer first. The kernel was chosen before that buffer was made, and when the buffer could not be made the kernel ran anyway and read a placeholder in its place, so every value of the batch's rows came back NaN. The kernel and its buffer are now one choice: a tensor whose buffer cannot be made takes the f32-staged kernel, and the log says so once. Found in the audit of the device kernels that step in fixed blocks (R6.68.110).
    - **Who was exposed:** only the opt-in `half` mode, and only when that scratch allocation failed. The default mode never reads the buffer.
  - **A response is valid JSON even when the model's numbers are not finite** (R6.68.114). JSON has no NaN and no infinity. When a forward went non-finite (an overflowed activation, a failed GPU kernel, a NaN in the weights), every endpoint that returns a number the model computed wrote it as a bare `nan` or `inf`, and the whole response failed to parse with status 200.
    - **`/v1/embeddings`** now answers 500 with a message for such an input, in both encodings. Before, the float list was unparseable and `base64` handed over NaN bytes with nothing to tell them by.
    - **Log-probabilities** (completions, chat, echo and prompt log-probabilities), **`/v1/rerank`** scores, **`/v1/decide`** log-probabilities and probabilities, **`/v1/systemone`** logits and the decision telemetry write `null` for a number that is not finite. A decision whose confidence is not a number is reported as needing confirmation.
    - **Unchanged:** every finite number is written exactly as before.

- **The full read of the engine, second part: 47 fixes** (R6.68.23; R6.68.48 to R6.68.105). Every source file is being read function by function for defects and for time left on the table. Each fix below has a test that fails without it, except the snapshot size (R6.68.57), which needs a file over 2 GiB on Windows to show.
  - **Serving**
    - **A constrained document cut by the token limit stays valid when a stop string is set** (R6.68.49). With `stop` and a JSON schema or JSON mode together, the server holds back text that may still begin a stop string. When the token limit ended the turn there, the tail the server writes to close the document went out ahead of the held text: `{"city":"","units":"celsius"}aaa`, buffered and streamed. The held text goes out first now, then the tail.
      - **`runner_telemetry.closure` counts the delivered document.** After a matched stop its `model_bytes` included the bytes the stop had dropped, so the two counts added up to more than the content. They are read from the content the client received.
    - **`draft_hints`: many short hints no longer write past the hint buffer** (R6.68.51). The buffer for a request's hints was sized at one token per byte. A tokenizer can produce more: one that prefixes a token to every text, or spells a space as several. With enough short hints the later ones were cut short or dropped, so they were never drafted from, and the separator after each was written past the end of the buffer: a heap overflow one request could cause on a server with the lookup draft on. Each hint is tokenized to its true length now.
    - **A session request keeps the stop tokens exempt from the repeat penalty** (R6.68.52). The model's own stop tokens are never punished by `repeat_penalty`; a penalised terminator can leave a model unable to end its turn. `POST /v1/runner/sessions` and a session resume reset the sampler in a way that dropped that exemption, for the session itself and for every later request on the same slot until the model was reloaded. The sampler a request starts from carries the exemption now, on every route.
    - **A batch of embeddings, rerank documents or decide questions no longer blocks the other slots** (R6.68.54). On a GPU server with several slots, work on the device takes turns, and a long prompt gives its turn up between chunks so a short request is not stuck behind it. Embeddings, rerank, decide, pinned contexts and a session's prompt did not: they kept the turn from their first item to their last. A one-token chat request sent just after a 48-input embeddings request waited for all 48 (measured on Metal: 186 s). They give the turn up between inputs, documents and questions now, and between chunks of a long prompt. Results do not change.
    - **A slot that loses the GPU no longer takes the server down** (R6.68.93). With `--parallel`, slots that decode at the same moment share one device step. That step was set up while every slot had its GPU; when one slot's forward later failed at runtime and it fell back to the CPU, the shared step still took its tokens and read its device cache through a backend that was gone, and the server died (SIGSEGV; reproduced with two concurrent requests and an injected failure on the Apple GPU). A slot without its backend now takes no part in a shared device step: that step runs sequentially, the lost slot on the CPU and the others on the GPU, and both requests return the same text as before.
    - **A large receipts directory no longer slows the server's start or each answer** (R6.68.100). The receipts in a `--receipts` directory were put in order with a sort whose cost grows with the square of their number, and a directory hands its names back in no order. With the default of keeping every receipt that ran at every start (80,000 receipts: about a second; a million: minutes), and under `--record-keep N` at every answer. It is an ordinary sort now: `runner --lineage` over 80,000 receipts went from 3.0 to 2.2 seconds, the rest being the reading of the files.
  - **Tool calls**
    - **A tool call is read whole when one of its values contains the tag that closes the call** (R6.68.71). A string argument may hold any text, including the model's own call syntax: a file about tool calls, a chat template, a test. Three readers ended the call at the first closing tag they saw, inside the value, and dropped the call with an `envelope_error`:
      - Muse: a value containing `</atem:invoke>`.
      - Gemma 4: a value containing `<tool_call|>`.
      - Qwen3-Coder, Qwen 3.8, Granite 4.2 and Ornith, on a streamed `auto` turn: a value containing `</tool_call>` or `</function>`. The same turn without streaming was read correctly.

      Each reader now finds the end of a call by its structure, as the Qwen JSON and Nemotron readers already did.
    - **A tool whose name or parameter key the model's call syntax cannot spell no longer fails on every call** (R6.68.72). The native tool grammars wrote names and keys into the call exactly as declared, and the reader for the same family then could not read the call back, so each call of that tool ended in `envelope_error`:
      - Gemma 4 writes keys bare, ended by a colon: a parameter such as `og:image` or `xsi:type` broke the tool. Such a tool set now takes the generic envelope, as an untyped parameter already does.
      - Qwen, Hermes, Granite 4, Nemotron and Mistral write the name inside a JSON string: a name with a quote or a backslash is written escaped now.
      - The Mistral `[SYSTEM_PROMPT]` form writes the name bare before `[ARGS]`: a name with a space is read back now; one with `[` or a line break is refused with a message that names it.
      - Muse (a quote in a name or key) and Qwen3-Coder (`>` in a key) take the generic envelope for such a tool.
    - **A tool call's `arguments` is always a JSON document** (R6.68.73). On a turn the engine does not constrain (no `tools` in the request, or `tool_choice: "none"`), two readers passed on what the model wrote: Gemma 4's copied `.5`, `+1` or `1-2` as a number, and the generic `<|tool_call>call:NAME{...}` reader any text with matching braces, such as `{'a': 1}`. A client parsing `arguments` then failed. Such a block is no longer reported as a call; its text stays in the reply.
    - **A tool call that writes the same parameter twice is refused for every XML call format** (R6.68.74). MiniCPM5, Spark and K2-Horizon calls with a repeated parameter were passed to the client with the key twice in `arguments` when the tool declared no parameters; Qwen3-Coder's format already refused them. The three formats now share one reader for a call's members, so they agree on what a value is and what makes a call invalid.
    - **A stray block-closing tag streams the same text however it arrives** (R6.68.103). On the K2-Horizon tool protocol the reader drops the newline that stands before a `<ifm|tool_calls>` or `</ifm|tool_calls>` token. While streaming it held back a newline only in front of the opening token, so when a model wrote the closing token on its own (no block open), a stream that arrived a byte at a time kept that newline in the content and one that arrived in larger pieces dropped it. Both now drop it. Found by the daily fuzz run on main.
  - **Chat prompts**
    - **A Mistral model loaded after another one answers under its own default system prompt** (R6.68.75). The `[SYSTEM_PROMPT]` family's default system text is read from the model file's template and kept for later requests. It was kept by the template's memory address, so after a model swap a second model of that family could be given the first one's text when its template landed at the same address. It is kept by the text itself now.
    - **A chat prompt is never sent with a piece missing when memory runs out while it is built** (R6.68.76). If an allocation failed while a prompt was rendered, several model families still returned a prompt: without the tool declarations (ChatML and Qwen, Qwen 3.8, Granite 4.2, Nemotron 3.5, Gemma 4, Apertus, Harmony), without a user turn's text (Llama 2), or with the system text changed (Muse). The model then answered a different question under a normal reply. Every family now reports the failure and the request ends with an error.
  - **Structured output**
    - **A schema's `$ref`s are inlined up to 64 MiB, then refused** (R6.68.68). A schema that shares definitions through `$ref` is expanded before it is compiled, and a definition is copied at each reference. Only the number of schema nodes was limited, so a large `enum` referenced many times could turn a request of under 2 MB into tens of gigabytes of server memory. The expanded schema is limited in bytes now (twice the largest request body); past it the request gets the existing `400`, "schema too large once its $refs are inlined".
    - **A request with a large `enum` compiles its schema faster** (R6.68.69). A schema is compiled for every request that carries one. Sorting an enum's literals took time that grew with the square of their number: 12 to 17 ms for an enum of 4,096 short literals, now about 1 ms; 200 to 500 ms when the literals share a long prefix, now about 19 ms. The compiled schema is the same.
    - **String patterns with very large repeat counts compile at once, or are refused** (R6.68.70). Two things in the schema compiler depended on the size of a count in a `pattern`:
      - Patterns joined by `allOf` were checked against each other byte by byte, so a count of 200,000,000 took 28 seconds to compile, from a request of a hundred bytes. They are checked where they can differ now, and compile in well under a second.
      - A pattern whose counts add up past 2,147,483,647 overflowed the length kept for it. It is refused: "pattern describes a string longer than 2147483647 bytes".
    - **JSON mode closes an array it had only opened as `[]`** (R6.68.101). When the token budget ran out right after a `[`, the closer that completes the document wrote `null` before the `]`, so `{"a":[` came back as `{"a":[null]}`: an element the model never produced, where the empty array was a legal ending. It now closes the array empty. After a comma or a colon a value is still owed, and `null` is still what completes it.
  - **Records, keys and bundles**
    - **`runner --lineage` no longer hangs on a record that names a device file** (R6.68.56). The lineage walk checks a chain of records by hashing the files they name, and those records can come with a download. A record that named `/dev/zero` was hashed with no end, so the check never answered. The walk reads regular files only; anything else counts as a file that is not there.
    - **Windows: a KV snapshot over 2 GiB records its real size** (R6.68.57). The manifest and the response of `POST /v1/runner/contexts/{id}/snapshot` carry `kv_bytes`, the size of the snapshot's file. On Windows it was read through a 32-bit file position, so it came out wrong for a file past 2 GiB (a long context on a large model). The snapshot itself was written whole and still loads: a load checks the file's SHA-256, not this number.
    - **A signature verdict is valid JSON for any file name** (R6.68.58). Transcripts, receipts and `GET /v1/runner/provenance` record the verdict of a model or adapter signature check, with the name the signed manifest gives the file. A name holding a quote (a split model named `m"q-00001-of-00002.gguf`) was written as it stood, and the record did not parse. The name is escaped now.
    - **A new signing key is readable by its owner alone** (R6.68.59). `runner attest keygen` wrote the key file, which holds the private seed, with the default permissions: readable by every user on the machine (`0644`). It is created `0600` now, also when it replaces an older file. Check the permissions of keys made before this release (`chmod 600`). POSIX permission bits; on Windows the file keeps the folder's access rules.
    - **A signed record with anything after its signature no longer verifies** (R6.68.61). A record's signature covers every byte before it. Fields added after the signature are covered by nothing, yet `runner --verify` read them as part of the record and answered `VERIFIED`, signed: a `model_signature` verdict or a `tool_calls` list could be appended to a signed receipt that did not have one. `--check-record` already refused such a file. The rule is part of the signature check itself now, so `--verify`, bundles, evidence packs and KV snapshot manifests refuse it too. Fields the signed part already holds could not be replaced this way.
    - **`--check-bundle` and `--check-pack` no longer hang on a listed file that is a device** (R6.68.63). A bundle or an evidence pack is a folder someone else hands over, and its check hashes the files the manifest lists. A listed name that was a link to `/dev/zero` was hashed with no end. Both checks read regular files only, as the lineage walk does; anything else counts as a missing file.
      - **`--export-pack` writes receipt file names as JSON strings.** A receipt file whose name held a quote made a `pack.json` that did not parse.
    - **A model or adapter that must be signed is checked before it is read** (R6.68.79). With `--require-signed-model`, `--model-sig` or `--model-pubkey`, the signature was checked after the file had been parsed and loaded, so a file with no signature, or changed after signing, still went through the loader before it was refused. The check now comes first: for a one-shot run, for a model loaded on demand by a server, for each extra `--parallel` slot, and for `--lora`. Adapters named with `--adapter` were already checked first.
    - **`--transcript` with a previous record that cannot be read refuses before the run, and no longer crashes** (R6.68.82). The previous record (`--transcript-prev`, `--record-prev`) was read after the model had loaded and the reply had been generated. If it was missing or was not a record, the run then crashed instead of exiting with its error. It is read first now, and the run refuses there with nothing generated. A `--record-prev` on a run that writes, signs or verifies no record is refused too, where it was ignored.
    - **A signature or key whose DER length is not in its shortest form is refused** (R6.68.97). DER allows one spelling of a length. The reader refused a one-byte long form under 0x80 but took a two-byte form under 0x100 (`30 82 00 8B` for `30 81 8B`), so one ECDSA signature had a second byte string that parsed and verified. Keys and signatures written by Runner and by OpenSSL always use the shortest form and are unaffected.
    - **An Ed25519 signature has one form** (R6.68.98). Verification did not check that the signature's scalar S is below the group order, which RFC 8032 requires. Adding the order to S gives a different 64 bytes that verify for the same message and key, so anyone holding a signed record could write a second valid signature for it without the key. Such a signature is now refused. Signatures Runner writes always have S reduced and are unaffected; the same message could never be forged for another key or text.
    - **`runner derive --target-size` changes only the tensors its plan ranked** (R6.68.99). The plan it writes names each demoted tensor, and a plan's rules match by substring, the first match winning. A rule for `token_embd.weight` therefore also took gemma-4's `per_layer_token_embd.weight`, and a rule for `output.weight` takes every `attn_output.weight`: tensors the ranking had left at the high type were written at the low one, the file came out smaller than planned, and the record and card named fewer demoted tensors than the file had (13 against 14 on the E-series test model). Every tensor that a demoted tensor's rule would catch by its name now gets its own rule first. `scripts/type-plan-by-sensitivity.py` writes the same plans and has the same fix. A plan with no such names is byte for byte what it was.
  - **Hub transfers**
    - **`-hf` no longer shows `HF_TOKEN` in the process list** (R6.68.65). For a gated repository the token was passed to `curl` as an argument, and a program's arguments can be read by every user of the machine (`ps`) for as long as a download runs. The token goes to `curl` on its standard input now (`-K -`). A wrapper named by `RUNNER_CURL` that looked for `-H "Authorization: ..."` in its arguments has to read the config line from standard input instead. If a token was used on a shared machine before this release, consider replacing it.
    - **`-hf` and `--pull` fetch a repository file whose name has a space, `#`, `?` or `%`** (R6.68.66). The file name went into the download URL as it stood: `curl` refused a URL with a space, and `#` or `?` cut the path short, so such a file could not be fetched. The name is percent-encoded in the URL now.
  - **Command line and instruments**
    - **`--detect-watermark` on a text scores all of it** (R6.68.77). The text was tokenized into a buffer sized from its byte count, and a text can tokenize to more tokens than it has bytes (many short words, with a byte-fallback vocabulary). Such a text was cut at the buffer's end and only its beginning was scored, with nothing said about the rest. The buffer now grows to the text.
    - **A third-party NVFP4 layout is refused when its tensor is the last in the file too** (R6.68.48). At least one quantizer writes ggml type 40 with 40 bytes per 64 elements where ggml's `block_nvfp4` is 36; decoded as ggml's layout the model answers NaN with no error, so the loader measures each NVFP4 tensor's span and refuses the variant by name. For the last tensor in the file that span was computed from an address and a file offset and came out 0, so a file whose only (or last) NVFP4 tensor used the variant loaded as garbage. The span to the end of the file is measured in the same units now.
    - **Two fidelity evaluations can run at once, and a comparison scores only the servers it started** (R6.68.60). `scripts/eval-record.py fidelity` and the `kld-compare` scripts start a server for each file. They used two fixed ports and took whatever answered there for their own, so a second evaluation at the same time failed, or scored the first one's servers and recorded those numbers under its own file. Each evaluation takes ports of its own now, and a comparison refuses a port that another process is serving.
    - **`runner train`: an eval label with a quote or a backslash no longer breaks the run's JSON** (R6.68.80). A `--train-eval LABEL=...` label was written between quotes as given into each eval line, the kill line and the `.killed.json` / `.kill-check.json` record, so such a label made them lines no reader parses. It is written as a JSON string now.
    - **`--decide` and `--systemone` name the model by its file name on Windows too** (R6.68.81). The command-line modes took the name after the last `/`, so on Windows, where a path's separator is a backslash, each answer's `model` field was the whole path. It is the file name, as the server writes it.
    - **`--prune-experts`: a plan that names one layer twice is refused** (R6.68.83). `"layer_1"` and `"layer_01"` are the same layer under two spellings. The plan kept both, used the first and dropped the second without a word, so the file was pruned by half of what the plan said. Such a plan is now refused, naming the layer. A plan path that is not a regular file is refused by name for `--prune-experts` and `--type-plan`.
    - **A requant never grows a tensor, also when the type asked for does not fit its rows** (R6.68.84). A row a 256-wide block cannot describe (a width of 352, 896 or 5,760) is written in the 32-wide relative of the type asked for, Q5_0 for `q4_k`. The whole-file rule checked "is this tensor already small enough" against the type asked for instead of the one it would write:
      - A Q4_0 file asked for `--quant q4_k` had such tensors requantized from their Q4_0 values into Q5_0: 22% larger, and less exact than before.
      - A file that already carried the fallback type was reported as written in it again.
      - The log could name a type as written for a tensor that kept its own.
      - With `--type-plan`, `RUNNER_FORCE_REQUANT=1` had no effect, though the refusal tells the reader to set it.

      The whole-file target and a plan's rule now share one decision.
    - **`--quant-error` writes valid JSON for any tensor name** (R6.68.85). A tensor's name went into its line of the report unescaped, so a name holding a quote made that line unreadable to the planner.
    - **A directory given where a file is expected is refused on every filesystem** (R6.68.105). On Linux a directory can be opened like a file, and on XFS a small one then reports a length of zero, so a directory passed as `--prune-experts` or `--type-plan` (or to any other whole-file read) was taken for an empty file: "is not a JSON object" where the path could not be read at all. On other filesystems the read failed as it should, which is why only one test host saw it. The shared reader now refuses a directory before it asks for a size.
  - **Apple GPU**
    - **A layer constant the Apple GPU backend cannot allocate is refused at load** (R6.68.86). The backend copies each layer's small constants (norm weights, biases) into device buffers and then checked a separate list of them; the gemma-4 E-series per-layer post-norm was copied but missing from that list, so a failed allocation there was not noticed and the first forward bound an empty buffer. Each constant is now checked where it is made, and the load falls back to the CPU with a message, as it does for every other allocation.
    - **A prompt batch on a MoE model sends fewer dispatches to the Apple GPU, for the same bytes** (R6.68.87). The router of a sparse-MoE layer and the shared branch of a gemma-4 MoE layer must give each prompt token the bits a decode step gives it, and they were encoded once per token: a 512-token batch sent 512 router matvecs per layer. They now go out as one dispatch per layer carrying every column, through the column walk the decode microbatch already uses. Output is byte-identical (the Metal MoE gates compare it with the CPU). Measured on the test fixtures only, on one Apple GPU: prompt speed up 3% to 18% on the plain MoE fixtures and 79% to 103% on the gemma-4 MoE ones, about 2.5 microseconds saved per token per layer per matvec. No real MoE model fits the machine this was written on, so there is no real-model figure yet; the saving per token is fixed, so it will be a smaller share there.
    - **A long context no longer makes the Apple GPU's prompt batch reserve gigabytes of attention scratch** (R6.68.88). The scores a prompt batch's attention holds were sized as batch x heads x context: 2 GiB for a 512-token batch of a 32-head model at a 32K context and 8 GiB at 128K, which could exceed what one buffer may hold and drop the model to the CPU at its first prompt, and none of it was counted when the load decided how much fits. The scratch is now bounded at 512 MiB (never fewer than 64 columns): a batch that needs more runs its attention in several dispatches per layer, each token at its own position, for the same bytes, and the load's budget counts what a long context takes. Contexts up to 8K at 32 heads are unchanged: one dispatch, same memory, same speed (measured on a 4B model: 43 tokens/s before and after, identical output). Past that, each extra dispatch per layer costs about 1% of prompt speed.
    - **A GPU failure in the middle of a run no longer corrupts a recurrent model's state on the Apple GPU** (R6.68.90). When a forward fails on the device, Runner falls back to the CPU and runs it again. For the models with recurrent layers (the qwen35 family, the Mamba-2 hybrids) the device updates the recurrent state in the host's own memory, so by then the state already held those tokens, the CPU added them a second time, and every later token was computed from a wrong state: log-probabilities off by 4e-4 to 4e-3 on the test fixtures, with nothing in the output saying so. The model now keeps the tokens it was fed, and after such a failure restarts the state and rebuilds it from them on the CPU before it continues; the scores then match a CPU-only run (exactly when the rebuild is one batch, within 5e-7 past that). Dense models were not affected: their attention rows are simply rewritten.
    - **The rebuild after a GPU failure uses the right conversation** (R6.68.104). The fix above (R6.68.90) rebuilds a recurrent model's state from the tokens the model was fed. When a request continued a prefix taken from the prefix cache, the state was that prefix's but the record still held the previous request's tokens, so a failure right after it rebuilt the state from the wrong text (log-probabilities 8e-4 off on the test model). Whatever installs a saved state now also says which tokens it belongs to. Found by a second reader of the first fix, before either was released.
  - **Tray**
    - **"View log" in the tray no longer leaves a defunct process behind** (R6.68.95). On macOS and Linux the tray starts the system's opener for the log file and never waited for it, so every click left one defunct child for as long as the tray ran. They are now reaped at the next menu refresh.
    - **The Windows tray icon comes back when Explorer restarts** (R6.68.96). When Explorer restarts (a crash, an update, the shell starting after the tray at sign-in) every notification icon is gone and Windows asks each program to add its own again. The tray never received that request, because it listened on a kind of window Windows does not send it to, so its icon stayed gone while the tray kept running, and starting a new one was refused as a second tray. It now uses an ordinary hidden window and puts its icon back. Held by a test on the Windows build that sends the request and counts the answer; not yet tried against a real Explorer restart on a desktop.
    - **A very long model name no longer ends the macOS tray** (R6.68.102). A menu row holds 511 bytes and a served model's name 127; a longer name is cut to fit, and a cut that fell inside a multi-byte character (an accented or CJK name) left bytes that are not text. macOS then had no title for the menu item and raised an error the tray did not survive, at the moment its menu was opened. Rows now end on a whole character, on every platform, and the macOS menu shows a label it cannot read as text rather than failing.

- **The whole python suite runs under ASan and UBSan with leak detection, daily** (R6.68.21): a new scheduled `suite-sanitized` job runs `make test-python-sanitized`, which runs the root pytest list and the client tests against `make debug`, and `tests/sanitizer_reports.py` fails the run on any sanitizer report a child process wrote, each one named after the test that started it. The sanitized lanes before it ran the conformance suite with leak detection off and a named set of CLI files, so a leak in any other path (the muse think path, R6.68.20) passed with every test green. `test_request_disconnect.py` and `test_cli_files.py` scale their absolute waits by `RUNNER_TEST_TIMEOUT_SCALE` for the -O0 build, and `test_transcript.py`'s int8 route case skips on a build without the int8 kernel, which the runner reports itself. `docs/ci.md` records the Linux CUDA gate host's python and model file.

- **`--info fit` gives the load's answer, and a load refuses what the engine would route wrongly** (R6.68.45; R6.68.50, R6.68.53, R6.68.55, R6.68.62, R6.68.64, R6.68.67, R6.68.78, R6.68.89, R6.68.91, R6.68.92). Found in the full read of the engine (R6.68.23), where the fit and the loader each stated some of the same rules and the fit predicted a load that did not happen wherever the two differed. Each fix below has a test that fails without it; for the two CUDA fixes a device run is the proof.
  - **The fit refuses a file the loader's tensor binders refuse** (R6.68.45). The fit's plan ran the loader's metadata binders and stopped there, so a file missing a tensor the load requires was priced as fitting while its load refused it (11 fixtures in the tree, each without `blk.0.ssm_d`, said `FITS`). The plan now runs the tensor binders too, over the header and without reading a tensor: every tensor the load would find, type and shape-check. Such a file is answered `verdict WILL NOT LOAD` with the load's own reason and exit status 1. One refusal stays the load's alone: a Clef head whose `decision.scales` values are out of range, since a header carries no values.
  - **The fit refuses a file whose agent profile the loader refuses** (R6.68.50). The load checked a `gridcore.agent.*` profile before it made its plan, and the fit only asked the plan, so a file requiring an agent feature this build lacks, requiring MTP consumption, or carrying a malformed schema digest was priced while its load refused it. The check is now the plan's first step, so the fit answers such a file `verdict WILL NOT LOAD` with the load's own words.
  - **A split-expert MoE file is priced as sparse** (R6.68.53). Older Mixtral GGUFs store each expert as its own tensor. The fit looked for expert banks by name, found none in that layout, and priced the whole file as the hot set while the load counted only the routed share. The fit now asks the load's own function.
  - **Qwen3.8-Flash-Next's context is held to the 2048 tokens its admission covers** (R6.68.55). This build runs the model's sparse-attention indexer densely, which matches the reference only up to the indexer's top_k (2048). The check that caps the context ran before any context was set and never fired, so a load with no `-c` ran at 4096. A default context is now held to the cap with a line saying so, an explicit `-c` past it is refused with the load's words, and `--info fit` answers the same way. The fit also takes a missing `context_length` as 2048, as a load does.
  - **nemotron_h_moe refuses an expert grouping its router cannot run** (R6.68.62). Group counts that do not divide the experts, or no used group at all, were refused for every other MoE family and loaded for nemotron_h_moe, which then routed wrongly. One check now serves every family.
  - **A CUDA split that hands its last layer back sizes the prompt window from what the device holds** (R6.68.64). When every layer fits but the output head does not, the last layer runs on the host. The CUDA load kept that layer's bytes in its plan, so its prompt window was narrower than the budget allowed and than `--info fit` predicted.
  - **A router past the device's limits runs on the CPU and says why** (R6.68.67). A device bank routes at most 512 experts and 256 picks a token on CUDA (256 and 256 on Metal). A CUDA load of a model past either limit routed it among a subset of its experts without a word. It now runs on the CPU with the reason, `--cpu-moe` keeps such experts on the host, and `--info fit` gives the same words.
  - **On CUDA, `--info fit` places nemotron_h_moe's experts where the load does** (R6.68.78). A GPU load keeps a nemotron_h_moe file's experts and their routing on the host when the device's router kernel cannot run its router. The fit restated that rule from the header and missed a group limit, so for a group-limited softmax router it planned the experts on the device while the load kept them home. Both now ask one rule.
  - **A MoE file that picks more than 256 experts a token is refused instead of crashing** (R6.68.89). The host keeps a token's picked experts in arrays of 256, and the MoE loader held the picked count only to the expert count (up to 1024), so such a file loaded and its first token wrote past those arrays (a segmentation fault on the CPU). Every MoE family now refuses it with one message, and `--info fit` answers `verdict WILL NOT LOAD` with the same words. Real routers pick 1 to 16.
  - **Training a model whose attention heads are wider than 512 no longer crashes** (R6.68.91). The backward ran each head's q-norm and k-norm gradient through a 512-value buffer, and nothing holds a model's head width to 512. A wider head stopped the first step (a fortified build traps; another writes past the buffer). The buffer is now as wide as the layer's heads.
  - **Under `RUNNER_MOE_REPLAY`, a MoE adapter's training step takes its gradient through the experts its loss used** (R6.68.92). The replay pins each position's routing to a recorded trace. The step's forward was pinned, but the backward routed its recompute afresh, so wherever the two choices differed the gradient was taken through other experts than the loss. The forward and the backward now route through one call, pinned the same way. Without the replay nothing changes.

- **`--info fit` is the loader's own plan of the file** (R6.68.29, from the full sweep): the fit used to restate the loader's rules from the header (which layers own KV rows, how wide a head is, which blocks a NextN head adds), and every disagreement was a fit that predicted one load and saw another. It now runs the binders a load runs, over the header alone, so its geometry is the load's by construction: on all 213 fixtures in the tree the figures are unchanged, and one disagreement that no fixture had reached is gone (a gemma-4 header without `attention.key_length`, which the loader reads as 512-wide heads, was priced at `embedding_length / head_count`). A header the loader would refuse is now answered as such, `verdict WILL NOT LOAD` with the loader's reason and exit status 1, where the fit used to print a size for a file that would never load.

- **CUDA: a qwen35moe decode with its routed experts fused on the device replays a captured graph (R6.68.25a).**
  The rule that lets a recurrent family's one-token decode replay a CUDA graph left out every file with routed
  experts, so Qwen3.5 and Qwen3.6 MoE files (qwen35moe) decoded with plain launches on every token although nothing in
  them needs it: the expert banks hold no recurrent state, and fused device routing captures in every other family.
  The recurrent rule no longer excludes them; the MoE rules decide, as for any other family.
  - **Speed:** decode on the qwen35moe toys went from about 1,500 to 3,900 to 4,600 tok/s on an RTX 5070 (2.7x to
    3.1x; a two-layer toy, so launch overhead is most of it). No real qwen35moe file was measured here: the smallest
    rostered one (22.3 GB) does not fit a 12 GB card whole, and a split decode or experts on the host stay eager.
  - **Same bytes:** the decode runs the same launches in the same order. With the graph replaying, the toys' decode
    logits match the CPU's at 1e-5 of range with the same deviations as before, and greedy output is byte-identical
    to the eager decode's and to the previous build's on every test fixture that generates.
  - **Unchanged:** qwen35moe with the eager MoE path (`RUNNER_MOE_EAGER=1`) or experts on the host (`--cpu-moe`)
    stays eager by design, and under `RUNNER_REQUIRE_GRAPH_CAPTURE=1` now says "MoE routing read back to the host",
    as any MoE family does, instead of "a recurrent layer"; qwen4exp and the Mamba-2 hybrids with experts stay eager;
    `RUNNER_CUDA_GRAPH_RECUR=0` keeps every recurrent family eager.
  - **Gated:** `make test-cuda-qwen35moe` requires the fused and grouped arms to replay (no eager-by-design note but
    the pinned arm's route replay) and a CLI decode to report `graph=replay`.

- **CUDA: a decode with an adapter on the device replays its graph (R6.68.25b).** Loading an adapter with `--lora`
  on a CUDA model turned the decode graph off for the model's lifetime, so every adapted decode ran plain launches
  on every token, although the adapter's launches capture like any other and the adapter binds before the first
  forward. Binding or unbinding an adapter now drops any graph captured before it, and the next decode captures
  again with the adapter's launches.
  - **Speed:** Qwen3-4B Q4_K_M with a rank-8 adapter decodes at 128 tok/s instead of 90 on an RTX 5070 (1.42x;
    155 without the adapter, unchanged).
  - **Same bytes:** the decode runs the same launches in the same order. Greedy output with the adapter is
    byte-identical to the previous build's, to the eager decode's and to the CPU's, on prompts where the adapter
    changes the output.
  - **Gated:** `tests/test_lora.py` requires a decode with the adapter on the device to report `graph=replay` with no
    eager-by-design note under `RUNNER_REQUIRE_GRAPH_CAPTURE=1`.

- **Three fixes found while the architecture and fit rules moved into one place** (R6.68.28, R6.68.36, R6.68.40): a rope base clang builds read from the wrong key, adapters the merge refused although `--lora` served them, and KV formats `--info fit` offered that the load would not take.
  - **A file that names its sliding layers' rope base `rope.local.freq_base` now gets that base on every compiler** (R6.68.28, found in the full sweep): the loader read `rope.local.freq_base` and its fallback `rope.freq_base_swa` in one call, both spelled into the same key buffer, so the order a compiler evaluates arguments in chose the key. A clang build (every macOS build) read `rope.freq_base_swa` for both and roped the sliding layers at the wrong base whenever a file declared the two with different values; the gcc builds measured (gcc 13.3.0, x86_64) read the intended key. The reads are now made one at a time, and `test-rope-yarn` loads a fixture that declares 500 and 20000 and holds the sliding table to 500.
  - **`--merge-lora` folds a Gated DeltaNet adapter into a qwen35moe or qwen4exp model** (R6.68.36): serving applied an adapter's DeltaNet projections (`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`) on every DeltaNet family, while the merge accepted them on qwen35 and clef only and refused the same adapter on Qwen3.5/3.6-35B-A3B-shaped and qwen4exp files ("targets a projection this model does not carry"). The merge now reads the family from the same table serving does. `test_lora_qwen35` merges such an adapter on both toy fixtures and holds the merged file to the adapter at load time and to the reference the fixture writer folds.
  - **`--info fit` offers a quantized KV cache only where the load takes it** (R6.68.40): the load takes `--kv q8` and `--kv k8v4` only when every attention head is a multiple of 32 values wide (`--kv fp4`: 16), because attention cuts each row at a head; the fit checked the whole row, so for a file with, say, 80-wide heads it priced a q8 cache, and could answer "FITS WITH --kv q8", for a load that then kept f16. One rule now decides both. No model on the roster changes its answer (every rostered file's heads are 64, 128, 256, 512 or 576 wide); `tests/test_fit_matches_load.py` holds the fit to what a load lays out on every fixture in the tree.

- **Two teardown leaks the sanitized whole-suite run found** (R6.68.38, R6.68.39). A constrained run (`--json`, `--json-schema`) ended with the engine's constraint document buffer still allocated: the CLI's cleanup and the server's slot teardown freed the token history by hand and not the buffer beside it. The engine has one release now, called by every teardown and by a re-init. And a server start refused before the serving loop (a taken port, a bad registry entry, an adapter that fails its check, about twenty refusals) returned with the loaded model and tokenizer allocated: one release now serves the normal shutdown and every refusal (18 leaks, 328,560 bytes, on a refused start of the test fixture before; none after). Both are exit-time only; they are fixed because a clean sanitized suite is how the next real leak gets seen.
  - A `--resume` refused after its image was read (the image was written under a schema and none is given, a `--suspend-after` past its budget, any later refusal up to the model load) returned with the image allocated: 3 leaks, 7,520 bytes on the fixture. The image belongs to the program's entry now and is freed after the run returns, on every path (R6.68.41).

- **A buffered tool-call response is read by the same reader as a streamed one** (R6.68.34). Each native tool protocol had two readers of a model's turn, the stream demultiplexer and a buffered mapper with its own search and whitespace rules; a turn could be answered differently by `stream: true` and `stream: false`. The buffered mapper for Gemma 4, Qwen (JSON and XML), the bare XML families, Nemotron, Mistral and Muse is now the demultiplexer run over the finished turn, and the four duplicate mappers are gone. A differential run over 100,000 mutated turns showed where the two had disagreed (text after a call dropped by one reader, a Gemma 4 call whose block never closed accepted by one, held whitespace kept by one) and shows none now. Closed with it: a streamed Muse answer whose end mark never arrived was dropped; a Gemma 4 call block that was closed but not a call, or left open by the model, ended the turn clean with the call missing and is now the reported fault it is in every other protocol.
  - The generic JSON envelope keeps its JSON parser for the finished document, and its stream now agrees with it on three things: the tool name is the decoded JSON string (an escaped spelling of `save` was announced as the escape sequence), a document that ends unresolved on a turn the model ended is the fault the buffered mapper reports (it ended as a clean, empty turn), and a call after a final branch in a parallel document is announced (the final branch's closing brace was read as the separator).
  - A Muse-family model asked for a required tool call with parallel calls allowed (the default) could not open its call after reasoning first: the first call's grammar took only the direct form, the form that follows a reasoning turn was refused, and the turn ran to `max_tokens` with no call and no content. The first call now opens in either form, as the single-call turn already did (R6.68.42; found by the real-model check of this change on a 14B Muse-family model).

- **CUDA: a shared-expert MoE that decodes through a graph keeps its graph, and the gates fail a decode graph that
  does not capture (R6.68.15).** The shared expert's input was copied with a synchronous `cuMemcpyDtoD` inside the
  decode forward, which a CUDA graph cannot record (`CUDA_ERROR_STREAM_CAPTURE_IMPLICIT`). A model whose decode is
  captured (no recurrent layers, fused device routing, experts on the device) and that has a shared expert therefore
  lost its graph and ran plain launches on every token, with one stderr line as the only sign: DeepSeek-V2-Lite
  among the rostered files. The copy is now stream-ordered on the instance's stream, so the graph records it and an
  eager forward runs it in the same order as before; the bytes are the same.
  - **Gated:** `RUNNER_REQUIRE_GRAPH_CAPTURE=1`, which the CUDA gates set, makes a decode graph that fails to
    capture or launch end the run with the stage, the CUDA error and the synchronous call that broke it. A decode
    that is eager by design (experts on the host, eager MoE routing, a recurrent family not captured) says why and
    runs. Before the fix, `test-gpu-identity` on the two shared-expert fixtures exited 3 under it.
  - **Speed:** on the shared-expert fixtures decode went from about 2,300 to about 7,200 tok/s on an RTX 5070 (a
    two-layer toy, so launch overhead is most of it); real files are measured on a 24 GB card.
  - **Unchanged:** every model without a shared expert, and the shared-expert families whose decode is eager by
    design and never reached the capture (qwen35moe, nemotron_h_moe, qwen4exp): the same kernels in the same order.

- **Windows: a cancel by request id no longer leaves a handle in the server (R6.68.22).** Each cancel that waited for
  its request got a detached thread, and under winpthreads a detached thread keeps its Windows handle after it exits:
  a soak went from 265 to 456 handles over 400 cancels. One long-lived thread now answers every waiting cancel from a
  queue, and the server joins it when it stops.

- **The full sweep's first fixes** (R6.68.23, R6.68.26, R6.68.27): two speed gains, two leaks on every load and the command line's refusals.
  - **Sampled JSON-schema output is faster, with every pick unchanged** (R6.68.26, found in the full sweep): with top-k on, a grammar state that admits fewer than top-k tokens (an enum member, a key, punctuation; most tokens of a schema reply) made the sampler ask the whole vocabulary whether each token was valid, on every such token. The valid entries below the ranked prefix can only add the mass of what is unexamined, so the bound that already settles the top-k-off case settles this one: when the cutoff or the draw provably falls inside the prefix, the pick is made there. Qwen3-4B Q4_K_M on Metal, temperature 0.8, one seed, a six-field schema, three interleaved runs: 13.74 to 16.77 tokens/s (medians; 13.73 to 13.98 before, 16.59 to 17.07 after), against 17.73 unconstrained, and the six outputs are byte-identical. `test-sampler` holds every pick to a masked reference at the same draw and requires the top-ranked-valid case to be decided from 256 checks (60 of 60; it was 50,000 each).
  - **Two leaks on load, found by a run of the whole suite under AddressSanitizer and by a cross-check of every allocated field against every free** (R6.68.23): a recurrent block of a Qwen 3.5 file with experts bound its two norm buffers twice and leaked the first pair, and a LayerNorm family's norm biases were released nowhere. Both leaked on every load, so on every model swap in a server. CI's leak gate loads the fixtures that show them.
  - **The command line releases what it took when it refuses** (R6.68.23): a load refused for a missing or bad signature, a bad adapter signature or a tokenizer that would not initialise left the loaded model allocated; `runner derive` freed its strings and records only on success, with some twenty refusals before that; an `--adapter` argument refused for its form leaked its copy; and a subcommand that ended in its own help left its rewritten argument list. None of it grew a running process, but every such refusal failed a leak check, which is why none could gate the command line. `derive_main` has one exit that frees everything; the options and the rewritten argument list, which live for the process by design, stay reachable until it ends.
  - **The speculative drafts pick their token with the sampler's fast argmax** (R6.68.27): the MTP-head draft and the draft-model draft found each drafted token with a loop that carries the index, which no compiler vectorises; the greedy pick had already replaced it with two passes that are. `sample_argmax` is now the one helper for all three. Per call on an Apple M1: 682 to 30 microseconds on a 151,936-entry vocabulary, 901 to 35 on 262,144, so a round that drafts four tokens spends about three milliseconds less choosing them. The decode speed of a speculative run was not measured.

- **A text file's CRLF line ends are read as LF (R6.68.24).** `-f FILE` passed a file's carriage returns into the
  prompt, so a file saved with Windows line ends tokenized differently from its LF twin (two more tokens for a
  three-line prompt on the test model) and the same prompt file scored and generated differently depending on where
  it was written. A CR that immediately precedes an LF is now dropped as the file is read, on every platform; a lone
  CR is content and stays, and `-p` text keeps its escapes as written. `--detect-watermark FILE` and `runner train`'s
  DATA read their text the same way.
  - **Changed:** a plain-text training DATA file with CRLF line ends trains a different adapter from before: the one
    its LF twin trains. JSONL data is unchanged.

- **Functions inside functions are functions** (R6.68.35, from the full sweep): the sweep counted 30 macros defined inside a function body, C's form of a nested function: code that reads and writes the enclosing function's locals. Sixteen are now functions that take what they captured: the tokenizer's run classes and DeepSeek split test, the session reader's bounds check, JSON mode's two bounded writes (one function), the harmony grammar's channel step, the tool stream's run flush, the doctor report's finding, the tray menu's row, Metal's buffer allocation, its two NaN-scan points (one function) and its profiling cut, and the two NEON dequant planes (inlined; bit-exact against the scalar code). One that pastes a symbol name and captures nothing moved to file scope. No behaviour changes. The rest go with the refactors of the functions that hold them.

- **Three more untrusted inputs are fuzzed, and a fuzz campaign has a place to run** (R6.68.6). New libFuzzer harnesses: `tool_stream`, the demultiplexer that reads a model's own turn and separates prose from tool calls, with the property that a turn fed one byte at a time and fed in chunks gives the client the same reasoning, content, calls and result, on every template family; `record_check`, the verifier a third party runs on a signed receipt or record it did not write, in memory and through the file path; and `session_read`, the reader of a session image that travels between machines, with the SHA-256 trailer fixed up so the mutator reaches the parser behind it. Seeds are real: turns in each family's syntax, records signed with Ed25519 and ML-DSA-44, an image written by the fixture model. A new `fuzz soak` workflow runs every registered target for a chosen number of seconds each (by dispatch, and weekly), starting from the corpora the daily run has evolved; a red weekly soak opens the same issue a red daily run does. Before CI ran them, 24,000 mutated turns and 12,000 mutated records and images each passed under ASan and UBSan through the replay driver. The `tool_stream` harness found a defect in its first 30 seconds in CI, fixed here (R6.68.19): a NUL byte in a model's turn (a byte-fallback token) hid everything behind it from the tool-call demultiplexers, which searched their length-tracked buffer with `strstr`, so a call after a NUL was found when the turn arrived a byte at a time and missed when it arrived in one piece, and the streamed and buffered replies of one turn could disagree. Every search over model output is now bounded by its length.

- **Stability pass follow-ups** (R6.68.18, R6.68.20): `run_completion` built a constrained turn's closure report, and freed the turn's document, before the final flush of the reasoning splitter. A partial tag the splitter still held was then appended to the freed document, which allocated a buffer nothing released (one leak per such turn, found by the Linux lane's run of the whole suite under AddressSanitizer), and the report was computed without those bytes. The report is now built once the turn's last byte is in the document, and the document is freed on every exit. The serve soak compares swap-phase memory per resident model (the first Windows run reported two models' size difference as growth) and reads the macOS footprint where the server reports it. The test harness keeps a server's whole log, and names it, when the server stops uncleanly after a passing test: it used to delete the file and quote 2,000 bytes, which lost the stack of any sanitizer report raised at exit.

- **Stability pass on 1.17.0: the 11-02 sweep's kept defects, fixed at the root (R6.68.5).**
  - **Python client lease:** a non-numeric `RUNNER_UNVERIFIED_LEASE_TTL` raised `ValueError` out of
    `StartupLease.acquire()`. It is now read as the C lease reads it, a finite number of seconds in
    [0, 1e12]; anything else (`soon`, `nan`, `inf`, a negative value) is warned about and the default applies.
  - **Shadowed names:** four inner declarations that hid an outer one of the same name were renamed: a system
    message's text in the Muse template (it hid the render state `st`), two counters in the tokenizer's NFC sort
    (they hid the input `s`), a Responses item's out-of-memory flag (it hid the request's `oom`), and the prefix
    cache's TTL in the server's start (it hid the model's idle `ttl`). No behaviour changes; clang's `-Wshadow`
    now finds none in `src/` on macOS.
  - **File reads past 2 GiB on Windows:** `plat_read_file` took the size from `ftell`, whose `long` is 32 bits on
    Windows, so a file past 2 GiB read as an error there. The size now comes from `plat_file_size`, 64-bit on every
    platform (`_ftelli64` on Windows, `ftello` elsewhere), and a size that cannot fit a buffer is refused before the
    allocation. Today's callers read small files; this was a trap for the next one.
  - **Two shell drivers:** `scripts/artifact-baseline.sh` bounded every step with GNU `timeout`, which macOS does not
    have, so every step failed with "command not found"; it now uses `timeout` or coreutils' `gtimeout`, and with
    neither refuses once, saying how to get it. `scripts/cuda-gate.sh` took `GATE_LOCK` with a test and then a
    create, so two gates started together could both run; the lock is now one exclusive create (noclobber), and an
    existing lock is never overwritten.
  - **Shadow installer, the Codex path:** `hooks.json` was parsed unguarded and checked with bare asserts after
    the backup was written, and both harnesses' settings files were rewritten with a plain write that truncates
    first. Both paths now refuse a file they cannot merge into before writing anything, with the reason, and
    rewrite through the atomic writer; `shadow install` and `shadow uninstall` print the refusal instead of a
    traceback.
  - **`runner lineage DIR` out of memory:** when one of the walk's three per-answer arrays could not be
    allocated, the walk skipped its fill loop and then read through the missing one, a crash. It now refuses with
    one error line and exit 2, and gives back everything it allocated; `test-lineage-oom` fails each allocation in
    turn.
  - **`runner derive --target-size` out of memory:** the planning step grew three arrays with `realloc` assigned
    over its own pointer, so a failed allocation crashed and lost the old block, and its groups were never freed,
    on success included. Every growth and copy is now checked and ends in one error line, each return frees what
    it owns, and `test-derive-oom` fails each allocation in turn.
  - **macOS tray, leaks on every menu open:** `tray_macos.m` was built without ARC and released nothing, so each
    menu rebuild leaked every item and submenu it replaced, and the icon dump leaked its bitmap. The file is now
    built with ARC (from its own make variable, so a release's `CFLAGS` cannot drop it), and the status item is held
    by a strong reference instead of an autorelease pool that happened to outlive the run loop.

- **Server: three fixes taken over from the review of the cancel route and the instance registry (R6.68.8,
  R6.68.9, R6.68.10).**
  - **A cancel during a stop:** a cancel's waiter is a detached thread that read its request's slot while it
    waited, and a stop (or an in-process restart) freed the slots without waiting for it, so the waiter read freed
    memory. The server now counts its waiters, wakes them at the stop, and frees the slots after the last one has
    answered; a cancel whose request never ended answers 503.
  - **A cancel whose request ended while another ran:** a cancel waited for its slot's last-ended request to be
    its own, so when a quick request on the same slot ended within one poll, the cancel waited out its 30 s and
    answered 504 although its request had stopped, and reported the other request's token count. The end of a
    cancelled request is now recorded where its cancels wait, with its own count, and nothing later overwrites it.
  - **The instance registry's numbers:** a record's `pid`, `started`, `procstart` and `port` were converted to
    integers before any check, so a record holding 1e300 was undefined behaviour, and a port of 8080.5 or a start
    of "soon" was taken as given. Each is now checked to be a whole number in its range first, and a record that
    fails is refused like a corrupt one. The startup lease's owner pid is bounded by a 32-bit `long`, as on Windows.

- **CI runs the tests whose anchors live outside the repository** (R6.68.11): the gold-logits tests against the publisher's float32 forward in torch, the activation trace against transformers, the DeltaNet backward against autograd, the tokenizer diff against Hugging Face tokenizers, the receipt signature checked by an independent Ed25519, the sigstore model-signing round trip, and the KLD and lookup-draft cases that need a real model file. Each skips where its package or the file is missing, and no CI job nor the release gate provided them, so these tests ran on no change at all. A new `anchors` job installs the packages, fetches SmolLM2-135M-Instruct Q8_0 by its pinned sha256 behind a cache, and runs `make test-anchors`, which allows no skip but the one macOS-only refusal; `pr-gate` requires it. Run by hand before the job existed, all of them passed: 87 passed, 1 skipped (that refusal).

- **macOS: `/health` and `/metrics` report the process's physical footprint (R6.68.12).** A serving process on Metal
  read 13 MB in `rss_bytes` while its footprint was 638 MB, 598 MB of it Metal: the resident set leaves out the GPU
  driver's memory for the process, so a device-memory leak on Metal was invisible.
  - **New:** `phys_footprint_bytes` in `/health` and the `runner_phys_footprint_bytes` gauge in `/metrics`, the
    kernel's physical footprint (the figure Activity Monitor and `footprint` show). `rss_bytes` is unchanged.
  - **Not on Linux or Windows:** the field is absent there, since neither has one figure that adds device memory to
    RAM and their GPU memory is reported apart.
  - **The shared-weights leak check** no longer skips on Metal: it runs its two-window rule on the footprint.

- **The hostile-geometry sanitizer cases run in CI** (R6.68.16): nine cases of `tests/test_hostile_geometry.py` run a refused width and six valid fixtures through the ASan and UBSan build and skip without a fresh `runner-debug`. `make test` does not build it, and the sanitized CI job, which does, did not name the file, so the cases ran in no job. That job now generates the fixtures (one of them was only ever made by the Metal recipe) and runs the file with no skip allowed.

- **A serve soak, `scripts/soak-serve.py`** (R6.68.7): one instrument for the slow failures a test binary cannot see, run against a real model on any backend. It starts a server, repeats one greedy request and holds every reply to the first, cancels requests mid-prefill and mid-decode by closing the socket and by request id, walks the context limit (at the window, one token over, a generation that runs into it), runs several clients at once (plain, streamed, JSON schema, tool call) and holds each to the reply it got alone, alternates two models with `--model2`, and reads the process's memory and the device's at checkpoints. A reply that changes, a slot that stays busy, a 5xx, a cancel that is not answered, or memory that keeps growing after warm-up is a finding and the exit status is 1. `tests/test_soak_serve.py` runs every phase small on the fixture model in `make test`, with a negative control: a cancel phase in which no cancel can land must be reported as having measured nothing. The release checklist gains the soak as a macOS gate.

- **Two Windows defects from the stability pass's test lane** (R6.68.13, R6.68.14): `scripts/changelog-entries.py fold`, the release checklist's changelog step, crashed with an IndexError on a Windows host with a native Python, because it named entries with the host's separator and the entry check splits on a slash; entries are now named as repository paths on every host. And `tests/test_certify_envelope.py`, `test_truncation_benchmark.py` and `test_metal_moe_batch.py` looked for `runner` without `.exe`, so 18 tests skipped as "not built" on Windows with the binary built (twelve certify-envelope tests and the truncation test had never run there); they name both spellings now, and `tests/test_ci_contracts.py` fails on any test that resolves the binary by its bare name. The hosted Windows job never saw the fold crash: it runs MSYS2's Python, whose paths have slashes.

## v1.17.0 - 2026-11-12

- **CUDA: Q4_K, Q5_K and Q6_K prompts carry a lone decode's bits on the scalar route (R6.41).** A prefill over
  8 columns of these types, without the tensor-core GEMM, ran `k_gemm_q4_K`, `_q5_K` or `_q6_K`, which sum in another
  order than the decode GEMVs. It now runs the GEMVs' width-classed twins, 16 columns a pass, as Q4_0 has since R6.35.
  - **Where that route is the default:** on the architectures without the tensor-core promotion (deepseek2,
    qwen35moe, mellum, nemotron_h_moe, Q5_K on qwen4exp, Q6_K or Q5_K on clef), so their prefill bits change there.
  - **Gated:** `test-prefill-bits` holds a prompt's layer-0 KV rows to a batch-1 prefill's, byte for byte, at batch 9,
    17, 24 and 64. Before, 17 to 24 of 16,384 K values differed on the Q4_K, Q5_K and Q6_K fixtures, and 70 to 72 of
    65,536 on Mellum2.1-12B-A2.5B Q4_K_M.
  - **Speed on that route** (Kvist-14B with 104 tensors in each type, the type's share alone on the scalar route, the
    whole file on an RTX 5070, medians of six interleaved runs): prefill Q4_K 226.6 to 433.1 tok/s, Q5_K 234.5 to
    440.0, Q6_K 249.4 to 355.2.
  - **Unchanged:** wherever the tensor-core GEMM runs; a chunked `--score` there is byte-identical before and after.

- **CUDA: Q8_0 prompts carry a lone decode's bits on the scalar route (R6.50).** A Q8_0 prefill over 8 columns
  without the tensor-core GEMM ran `k_gemm_q8_0`, which sums in another order than the decode GEMV `k_gemv_q8_0`. It
  now runs that GEMV's width-classed twins, 16 columns a pass, as Q4_0 (R6.35) and the K-quants (R6.41) do.
  - **Where that route is the default:** Q8_0 tensors on deepseek2, qwen35moe, mellum and nemotron_h_moe, and on
    spark2_5 (whose tensor-core scope is Q4_K and Q6_K), so their prefill bits change there.
  - **Gated:** `test-prefill-bits` now runs on `test-q8.gguf` too. Before, 4 K and 1 V of its 4,096 layer-0 values
    differed from a batch-1 prefill, and 19 K and 38 to 40 V of 32,768 on a Kvist-14B file with Q8_0 attention.
  - **Speed on that route** (the Q8_0 share alone on the scalar route, the whole file on an RTX 5070, medians of six
    interleaved runs): prefill 301.9 to 446.1 tok/s on Clef-Flash Q4_K_M (51% of its weights Q8_0), 158.2 to 234.0
    on Kvist-14B with Q8_0 attention and gates.
  - **Unchanged:** wherever the tensor-core GEMM runs; a chunked `--score` there is byte-identical before and after.

- **CUDA: Q3_K prompts carry a lone decode's bits on the scalar route (R6.54).** A Q3_K prefill over 8 columns
  without the tensor-core GEMM ran `k_gemm_q3_K`, which sums in another order than the decode GEMV `k_gemv_q3_K`. It
  now runs that GEMV's width-classed twins, 16 columns a pass, as Q4_0, the other K-quants and Q8_0 do.
  - **Where that route is the default:** Q3_K tensors on the architectures without the tensor-core promotion, and on
    qwen4exp, which holds Q3_K off the tensor cores.
  - **Gated:** `test-prefill-bits` runs on a new Q3_K fixture, `test-q3k-prefill.gguf`. Before, 8 K and 1 V of its
    16,384 layer-0 values differed from a batch-1 prefill at every width.
  - **Speed on that route** (Kvist-14B with 104 tensors in Q3_K, alone on the scalar route, the whole file on an RTX
    5070, medians of six interleaved runs): prefill 232.5 to 350.0 tok/s.
  - **Unchanged:** wherever the tensor-core GEMM runs; a chunked `--score` there is byte-identical before and after.

- **CUDA: every type with a width-classed twin prefills through it on the scalar route (R6.57).** A prefill over 8
  columns without the tensor-core GEMM ran a tile kernel for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS and
  MXFP4 (`k_mv_*_b`, which folds the block scale per term), and that kernel sums in another order than the batch-1
  kernel. Now any type whose batch-1 route has a loaded 16-wide twin prefills through the twins, by capability rather
  than by a list of types, as Q4_0, the K-quants and Q8_0 already did. F32, F16 and BF16 keep their tile kernel,
  which already is their batch-1 kernel's twin.
  - **Where that route is the default:** MXFP4 dense tensors on every architecture (MXFP4 has no tensor-core kernel;
    gpt-oss's MXFP4 is expert banks, which run the MoE kernels and do not change); the codebook i-quants on the
    architectures without the tensor-core promotion, such as clef.
  - **Gated:** `test-prefill-bits` gains a route table (every type with a 16-wide twin prefills through it) and six
    fixtures. Before, 23 to 36 of 16,384 layer-0 K values of the codebook fixtures differed from a batch-1 prefill at
    every width. MXFP4 differed only in rows longer than 1,024 values, so its fixture has rows 2,048 long
    (`make-test-model.py --n-embd`): 27 to 28 K values before. A whole-file MXFP4 rewrite of Kvist-14B read 21 to 23
    of 32,768.
  - **Speed on that route** (RTX 5070, prompt tok/s, medians of six interleaved runs): MXFP4, a whole-file MXFP4
    Kvist-14B on its default route, 6.7 to 63.3 (9.4x). Each codebook type alone on the scalar route (an experiment
    harness): IQ3_S 31.0 to 204.5 on a Kvist-14B IQ4_NL mix; on Qwen3.8-27B GSQ-RCO (63 of 64 layers on the
    device), IQ4_XS 16.0 to 157.0, IQ3_XXS 21.5 to 111.4, IQ2_S 71.9 to 192.3, IQ2_XS 96.6 to 210.9, IQ2_XXS 143.3 to
    235.3.
  - **Unchanged:** wherever the tensor-core GEMM runs; a chunked `--score` there is byte-identical before and after.

- **CUDA: the types without a width-classed twin prefill one column at a time on the scalar route (R6.58).** A
  prefill over 8 columns without the tensor-core GEMM ran a tile kernel for Q5_0, Q5_1, IQ4_NL, NVFP4, Q2_K, Q4_1,
  IQ1_S, IQ1_M and Q2_0 (`k_mv_*_b`), which sums in another order than the batch-1 kernel. It now runs the batch-1
  kernel once per column, which gives each column a lone decode's bits by construction and is faster: prefill on a
  Kvist-14B file went 9.3 to 90.5 tok/s in Q5_0, 6.2 to 62.1 in Q5_1 and 9.6 to 68.1 in IQ4_NL (RTX 5070, each type
  alone on the scalar route). A scaled tensor's 2 to 8 columns (NVFP4's companion), which the small-batch route did
  not take, run the same way.
  - **Where that route is the default:** these types on the architectures without the tensor-core promotion (NVFP4
    and the K-quant family are promoted on the trusted list, IQ4_NL with the codebook types).
  - **Gated:** `test-prefill-bits`'s route table now fails any type whose prefill reaches a tile kernel that is not
    its batch-1 kernel's twin, and it runs four new fixtures. Before, 4 to 37 of their layer-0 K values differed from a
    batch-1 prefill at every width.
  - **Unchanged:** wherever the tensor-core GEMM runs; F32, F16 and BF16, whose tile kernel is the batch-1 kernel's
    twin; `RUNNER_CUDA_SMALL_BATCH=0`'s tile for 2 to 8 columns.

- Make compiler warnings fatal in CI or `STRICT=1` test builds, including specialized flags and fuzzers; fix the Windows ULP-distance oracle's undefined shifts/overflow, harden KD and CUDA staging bounds, bound the shadow-client probe path, and correct unused helpers, an explicit f16 job initializer, tray-test I/O/capture bounds and a spliced comment.

- **A cancel by id reaches a request while its model loads (R10.12.3.3).** A completion request's `X-Request-Id` is
  now taken before its model is swapped in, not after, so `POST /v1/runner/requests/{id}/cancel` finds it during the
  load; before, it answered `404 request_not_found` until the load was over.
  - **In the `--wait-for-vram` queue** the cancel stops the wait under the rule a disconnect follows: a live client
    queued behind keeps the wait and its place.
  - **During a load past the queue** the load is not stopped: it finishes and stays resident. The request ends before
    its prompt with `409 cancelled`, and the cancel answers phase `loading`, `generated` 0, `request_id` null.
  - **`/health`** lists such a request with phase `loading`.
  - **Tested** on the generated test model with the VRAM-wait test hooks: the cancel stops a queued wait, keeps it
    for a live client behind, lets an admitted load finish and stay, and an id taken early is released on every exit
    (unknown model, failed load, refused load, disconnect).

- Correct the Qwen3-30B-A3B selective file's roster and public descriptions to lead with its 2026-11-02 float32-reference measurement, retaining the older Q8_0-relative tuple only as dated history.

- **`scripts/hub-upload-check.py`: the plan of a Hugging Face Hub upload, refused when it would overwrite or delete a
  file nobody named (R7.1.5).** Until now only the research-record packages had a scripted guard; model files and
  cards were checked against the remote listing by hand.
  - **What it does:** for a repo id and the local folder an upload will send, it lists each addition, replacement and
    deletion against the remote by content (the sha256 the Hub records for an LFS file, the git blob id for a small
    one) and counts the identical files. It exits 1 on any replacement or deletion whose repo path is not named with
    `--replace` or `--delete`, and 2 when it cannot check (a missing repository, a name that matches nothing).
  - **Declarations:** `--partial` for an upload that deletes nothing (a card on its own), `--new` for a repository
    that does not exist yet, `--path-in-repo` for a folder that lands under a prefix, `--repo-type` for datasets and
    Spaces.
  - **Read only:** it uploads nothing. A public repository needs no token; a private one takes `HF_TOKEN` from the
    environment, which is never printed and goes only to the endpoint's own origin: a redirect or a next-page link
    to any other origin is refused with exit 2 before a request is made. The plan names the remote commit it
    compared against, to pass as the upload's `parent_commit`.
  - **Tested** against a stub Hub on loopback, no network: a silent overwrite is refused, a named one is allowed, an
    addition passes, identical files are a no-op, a change on a later listing page is still caught, the token is sent
    and never printed, and the small-file id equals `git hash-object`.

- Envelope certification now verifies all recorded compatibility-report hashes before using an entry, refuses conflicting same-name evidence, and labels legacy hashless name matches as unverified in `quality.evidence_match`.

- **NVIDIA Nemotron 3.5 Bolt-74B-A9B joins the roster on NVIDIA's own 24GB GGUF, text path, CPU only (R4.27.4.4 S2).**
  Its MoE blocks differ from one another.
  - **What varies by block:** the expert count (240 to 496, from each block's router), the expert width (1,536 to
    2,560) and, in the file's format, the top-k (9 on every block). The experts run at a latent width of 1,024, as
    Super's do.
  - **The loader:** Runner read `expert_feed_forward_length` and `expert_used_count` as scalars, got 0 from Bolt's
    per-layer arrays, and refused the file.
    - Each block now runs its experts at its own width, and the widest sizes the scratch.
    - The arrays must have one entry per layer and 0 on the blocks without experts.
    - A top-k that differs between blocks is refused by name: no published file varies it.
  - **CUDA refuses varying expert widths by name**, and such a file takes no default split. Bolt is refused earlier,
    by the LatentMoE rule. Metal refuses the family.
  - **`--info fit` says a LatentMoE or varying-width file loads on the CPU.** Before, it sized a GPU split for Super and
    Bolt that the load never takes.
  - **Agreement, not fidelity:** the 149.8 GB BF16 parent cannot be held in float32 on the lab host, so the row is
    anchored on llama.cpp 36a0e2f on the same bytes:
    - mean KLD 0.0072 and margin-qualified top-1 100.00% (bars 0.05 and 97%, 300 positions); raw top-1 96.33%, every
      differing pick inside the tie band;
    - the tokenizer 0 of 721 and 0 of 128,635;
    - template conformance 24 of 24 in text and tokens.

    Record: [docs/compat-reports/nemotron-3.5-bolt-74b-a9b-2026-11-11](docs/compat-reports/nemotron-3.5-bolt-74b-a9b-2026-11-11/README.md).
  - **Limits of this release:**
    - NVIDIA names the file for a 24 GB card; it runs on the CPU.
    - The CPU prompt pass is slow: a cold 4,470-word prompt took 494.6 s where llama.cpp took 65.9 s on the same 40
      shared CPUs (R3.57).
  - **Gates:**
    - `tests/test_nemotron_hetero_moe.py` holds a heterogeneous toy (4 experts 16 wide, 6 experts 24 wide) to a twin
      with every expert zero-padded to 24, on the token and the batched pass, latent and plain. It adds a zeroed
      narrow-block control, four refusals, and the CUDA refusal.
    - The Nano-30B-A3B, Lightning-30B-A3B and Super CPU pins, the Nano-30B-A3B and Lightning-30B-A3B CUDA pins, and
      Nano-9B-v2's CUDA pin are byte-identical.

- **`RUNNER_CUDA_ATTN_TC_FULL` is removed (R18.8.1).** The switch put the CUDA tensor-core prefill attention on
  the layers without a window in a family the default keeps on the tiled kernel (gpt-oss's full-attention layers).
  It was opt-in, and on gpt-oss-20b it read further from the publisher's float32 reference than the tile (mean KL
  0.04065 against 0.04039, Wilcoxon p 3e-18). Setting it now does nothing; the default route is unchanged.
  `RUNNER_*` switches are outside the compatibility promise ([versioning](docs/versioning.md)).

- Collect the existing artifact-publication checks in the release checklist, with sources for publisher roles, checksums and guarded updates, model admission evidence, record locations, cards and excluded material.

- Document LoRA adapters for typed decisions, with TD-001's historical transfer agreement and request-time cost, and explain that imported q/k LoRA B rows must match the base GGUF's converter order.

- Commit hygiene now refuses agent-named authors or committers with a personal email address; agent identities must use a noreply or `.local` address. Document the worktree identity setup.

- Document the typed-decision execution cost: fresh canonical state feeds, solo option conditionals, historical TD-000 request times, and the equality gate required before batching conditionals.

- **`--shadow-mode` is deprecated (R18.8.10).** It keeps working with a warning for the rest of 1.x and is removed no
  earlier than 2.0.0, as [the versioning policy](docs/versioning.md) requires for a flag.
  - **What changes now:** `--help` marks the flag deprecated, and every run of it prints one warning line on stderr
    before the installer's own output. The install itself, the `/shadow` offload and the Python package
    `xyntetik_runner.shadow` are unchanged.
  - **Why:** the shadow research it served closed in September 2026, and the offload is planned to leave Runner for
    a companion product ([ownership](docs/ownership.md#6-shadow-a-companion)).
  - **Tested:** the warning prints exactly once, also when the install is refused; the install still writes its
    files and config; no other mode warns; `--help` carries the policy's terms, read from `docs/versioning.md`.

- **`--info fit` sizes a load whose experts stay on the host as that load is placed (R3.58).**
  - **The loads covered:** `--cpu-moe`, and nemotron_h_moe's CUDA default.
  - **How the fit now charges them, as the loader does:**
    - the mixer tensors and dense FFNs, each rounded as uploaded;
    - the tables without expert biases;
    - no expert scale table.
  - **A second fix:** the fit now charges nemotron_h_moe's Mamba-2 state, which it missed.
  - **Measured:** on the fixtures and on Nemotron-3.5-Lightning-30B-A3B Q4_0, the fit's fixed charge, the split's
    weight bytes and its layer count equal the load's, byte for byte (`RUNNER_DEBUG_VRAM`).
  - **Not covered:** `--cpu-moe N` and `--cpu-moe auto` keep only some banks on the host (the deepest N, or those
    the budget leaves out). The fit still sizes a full offload for them, and says so in a line.

- **nemotron_h_moe runs its trunk on CUDA by default (R3.43a.2).**
  - **What happens:** a GPU load that names no `--cpu-moe` keeps the experts and their routing on the host and runs
    the Mamba-2 and attention blocks on the device. The router has no device kernel.
    `RUNNER_CPU_MOE_DEFAULT=0` runs such a file on the CPU, the earlier default.
  - **The quality read (D1),** on Nemotron-3.5-Lightning-30B-A3B Q4_0 against NVIDIA's float32 model, 4,500 positions:
    - decode: mean KL 1.0003x the CPU's (Wilcoxon p 0.17, McNemar 0 and 0 discordant);
    - prefill: 0.995x (p 0.39, 3 and 3).
  - **The rows:** the Lightning and Nemotron-3-Nano-30B-A3B rows gain CUDA cells on this route.
  - **`--info fit`** still sizes a full offload for such a file (and for any explicit `--cpu-moe`), and now says so in a
    line.

- **nemotron_h_moe runs its trunk on CUDA with `--cpu-moe` (R3.43a).**
  - **Why it was refused:** its router (a sigmoid with a selection bias) has no device kernel, so CUDA refused the
    whole model, although a layer whose experts are on the host is routed there.
  - **Admission:** the router and selection-bias refusals now apply only when an expert bank runs on the device.
    `--cpu-moe` runs the Mamba-2 and attention blocks on the device and the experts and their routing on the host.
    The `--cpu-moe auto` fit never moves such a bank onto the device.
  - **A second defect, fixed:** an MLP-only block jumped straight to the device FFN, past the host branch.
  - **Measured on Nemotron-3.5-Lightning-30B-A3B Q4_0** (24 GB MIG slice, medians of 5 interleaved runs): 30.97
    against 19.88 decode tokens/s and 99.6 against 60.2 prompt tokens/s.
  - **The default is unchanged:** without the flag the file runs on the CPU, and the message names `--cpu-moe`.

- **NVIDIA Nemotron 3.5 Super VL-120B-A12B joins the roster on ggml-org's Q4_0, text path, CPU only (R4.27.4.4 S1).**
  Its MoE is LatentMoE.
  - **What LatentMoE is:** the 512 routed experts (top 22) run at a latent width of 1,024, between
    `ffn_latent_down` and `ffn_latent_up`. The router and the shared expert read the full 4,096-wide input. Runner
    refused the file before: the nemotron_h_moe expert cap was 256, and it had no latent pair.
  - **The loader:**
    - It reads `moe_latent_size`, which reads 0 when absent, so Nano and Lightning are unchanged.
    - It refuses by name a width past n_embd, a half pair, or a pair the metadata does not declare.
    - The expert count is bounded by the general MoE cap (1,024). The selected count stays at most 256.
  - **CUDA and Metal refuse LatentMoE by name.**
  - **Agreement, not fidelity:** the 241.5 GB BF16 parent cannot be held in float32 on the lab host, so the row is
    anchored on llama.cpp 36a0e2f on the same bytes:
    - mean KLD 0.0136 and margin-qualified top-1 99.67% (bars 0.05 and 97%, 300 positions);
    - the tokenizer 0 of 721 and 0 of 128,635;
    - template conformance 24 of 24 in text and tokens.

    Record: [docs/compat-reports/nemotron-3.5-super-vl-120b-a12b-2026-11-10](docs/compat-reports/nemotron-3.5-super-vl-120b-a12b-2026-11-10/README.md).
  - **A limit of this release: the CPU prompt pass on this file is slow.**
    - The 8,103-token gold corpus as one prompt took 655.8 s to 717.0 s at the default -b 64, and llama.cpp 60.3 s on
      the same 40 shared CPUs.
    - The routed experts are 82% of it (R3.57).
  - **Gates:**
    - `tests/test_nemotron_latent_moe.py` holds a latent toy to its composed twin (the experts multiplied through
      the pair) on the one-token and the batched pass, with a zeroed-experts control and the four refusals.
    - The Nano-30B-A3B and Lightning-30B-A3B CPU pins and Nano-9B-v2's CUDA pin are byte-identical.

- **The scheduled-run alert reads the failing job's log (R6.45.3).**
  - The job-log endpoint redirects to a signed storage URL on another host. urllib copied the bearer token onto
    that request, and the storage host refused it with "HTTP Error 401: Server failed to authenticate the request".
    So the issue named the job and step, but not the line.
  - `scripts/scheduled-ci-alert.py` now drops the Authorization header on a redirect to another host, and keeps it
    on the same host.

- **Run the Metal tolerance gates on eligible fixtures (R6.45.1).** `test-gates-core` now gives
  `test-mv-tol` Q8_0, Q4_K and Q4_0 fixtures and runs cooperative attention on the wide Q4_K
  fixture with both normal and q8 KV storage. An explicitly named matvec fixture without a
  supported tensor fails, named Metal fixtures must dispatch the tested route, and a q8 request
  must actually activate q8 KV. The existing zero-flip and mean-deviation tolerances are unchanged.

- **A scheduled CI run that ends red now reaches someone (R6.45.2).**
  - **Why:** scheduled runs sit outside pr-gate, so nothing escalated one. The daily macOS suite went red on 2026-11-10
    at 12:51Z and was noticed four hours later.
  - **The new workflow:** `.github/workflows/scheduled-alert.yml` runs when a scheduled run of `ci`, competitor
    freshness or the deterministic-CI example completes, through `scripts/scheduled-ci-alert.py`.
    - A run that ends failed, cancelled, timed out or unable to start opens one issue per workflow labelled
      `scheduled-ci-red`, or comments on the one already open.
    - The issue names each failed job, its failed step and that step's first failing log line.
    - A green run of the same workflow closes it.
  - **Testing on a branch:** a `workflow_dispatch` with a run id (dry run by default) tests the workflow there,
    since a `workflow_run` trigger fires only from main.
  - `docs/release-checklist.md` makes no open `scheduled-ci-red` issue a step before the cut.

- **Docs: README and MANUAL checked against every changelog entry of 1.13.0 to 1.16.0 (R7.20).** The version pins
  were right; these were missing or stale, and are now stated:
  - **Missing from the manual:** `runner train --full` and `--kv-f32`, and the refusal of training with a
    `q8`, `k8v4` or `fp4` KV cache; the note a first CUDA load prints while the driver compiles the kernels; the
    refusal of a hybrid model's session image or KV snapshot written by 1.15.0 or earlier, with
    `RUNNER_KV_RECURRENT_ROWS=1`; `--info fit` reporting the CPU for the families the loader never puts on a GPU;
    `profile.route.tc_types` in a record; random response ids; a usage error ending with its error line;
    `RUNNER_MOE_HOT` giving the host copies back.
  - **Stale in the manual:** the CUDA route label was documented as `tc=promoted`, which the binary has not
    written since R3.39.2 (`tc=taken`, `tc=off`, `tc=moe-tc`, `tc=forced`); the not-implemented list still named
    `deepseek2` and multi-head latent attention, both admitted since 1.13.0.
  - **README:** it names `runner train --full`, the `oneOf` told apart by a `const` and the turns `--verify` now
    replays, and it is shorter: the caveats and limits it carried (build conditions, costs, what is refused, what
    is not covered) are left to the manual and the docs it links, which state them in full.
  - **Found right:** 1.13.0's and 1.14.0's entries, the tier wording (none left), `runner recommend`, the draft
    defaults, `RUNNER_PREFETCH`, the prefix cache's default, `--kv f32`, the cancel route and `ignore_eos`.

- **A tier-smoke pin names the build that wrote it, and empero's CUDA pin comes from the release recipe (R6.46).**
  - A partial split runs some layers on the CPU, where compiler codegen changes the last bits. That flips a greedy
    choice only where the prompt meets a near-tie.
    - empero-qwen3.8-35b-a3b-distill-q6_k's CUDA pin (34 of 40 blocks on the device) was written on 2026-11-06 by a
      clang build at `-march=native`.
    - Every release-recipe gcc build gives another reply, so the pin had mismatched on every such build since.
  - **The re-pin:** the pin is now the 1.16.0 release-recipe build's reply, which equals the row's CPU pin. The CPU
    pin matches as it was and is unchanged.
  - **The build in the record:** `scripts/tier-smoke.py` reads the serving binary's sha256 and compiler from
    `GET /v1/runner/provenance`. It writes them into the pin's manifest entry (`pinned.build`) and into the cell it
    records (`build`).
    - A runner without the route records none.
    - `scripts/model-tiers.py` refuses a `build` without both.
  - **The other CUDA cells recorded on 2026-11-06 match on the release binary:** sage-a1.5-q6_k,
    minicpm-v-4.7-35b-a3b-q8_0, and the selective mellum row.

- **docs: the train/serve mismatch, measured (R17.5.4).** New page: docs/train-serve-mismatch-2026-11.md. It covers
  Runner's sampler against its trainer on MiniCPM5-1B, beside vLLM with transformers in bf16 and NF4.
  - **It leads with what is not claimed:**
    - exact only on the CPU with `-b 1`;
    - the batched prompt pass and the CUDA sampler are close but not exact;
    - the stacks run different weights;
    - one model and one task;
    - the sampling-truncation deviation found in the first run, and its repair.
  - **The batched pass's figure is corrected:** MANUAL.md, docs/lora.md and docs/kernel-routes.md now give 1.45e-2 over
    384 rollouts on the 2026-11-09 file, where they said 3.1e-3 after one 60-token prompt (measured 2026-10-17).
  - **docs/lora.md's "a GPU sampler agrees token for token" is replaced by the measured figures:** the CUDA sampler's
    logprobs differ from the CPU trainer's by up to 2.02e-2, and 284 of 384 of its rollouts are the CPU sampler's.
  - The README's adaptation section links the page.

- **A release needs the full CUDA gate for its own version (R6.44).** Before, the release gate ran only
  `scripts/release-cuda-gate.py`'s smoke and probe. Those cannot see a device target gone red: test-cuda-qwen4exp's
  MTP check was red from 2026-11-04 to 2026-11-10, through 1.14.0 and 1.15.0 (R3.56).
  - **`scripts/check-release.py`** refuses a tag unless a CUDA class's `last_verified` row in
    `docs/device-evidence.json` names the version, was written by `scripts/cuda-gate.sh` and passed. Its summary must
    be committed at the row's `evidence` path, as `cuda-gate.v2`, passing, at the row's commit.
  - **`tools/release-make/make`,** first on PATH, gives every make a gate step runs the release recipe's CFLAGS on the
    command line. Without it a step relinked a different runner, because an environment CFLAGS is extended by the
    Makefile.
  - **`scripts/cuda-gate.sh`** fails a run whose binary changed under it (`binary-unchanged`).
  - **`scripts/release-cuda-gate.py`** names the model and the binary relative to the checkout, or by file name. An
    absolute `--model` had left `~/<dir>/<file>` in a report.
  - **docs/release-checklist.md** step 4 runs the full gate on the pin beside the release gate. It recommends the full
    gate on main daily, at a quiet hour, from a cron entry on the CUDA host or the coordinator's check-in.

## v1.16.0 - 2026-11-10

- **Fix CUDA layer placement accounting (R3.53).** The loader's weight estimate omitted per-layer norms,
  biases, sinks and scales that ride in the file upload, and both placement and `--info fit` omitted
  the separately expanded f32 layer tables. They now share one header-only charge for file bytes and
  table bytes. Tables are reserved once for the complete uploaded table set, including host-side
  layers; auto expert placement conservatively reserves possible expert-bias tables so run-based
  refinement cannot discard their charge. CPU-only fixture arithmetic covers a split moved by those
  bytes. Checked on CUDA: the added charge against the f32 bytes the uploader builds was exact on
  six files (gpt-oss-20b by default and with `--cpu-moe`, DeepSeek-V2-Lite, MiniCPM5, granite-4.0-h-micro,
  gemma-4-12B QAT) once the all-ones expert scale table was charged too (before that, 120 bytes short
  on gpt-oss-20b and 256 on DeepSeek-V2-Lite). A load can place one layer fewer on the device than
  before at the same budget: on DeepSeek-V2-Lite the earlier plan left about 8.4 MB per host-side
  layer uncharged and spent the headroom. Limits: under `--cpu-moe` the fit still charges expert-bias
  tables the loader does not build (conservative), and the 12 GB card's fit 23 against load 24 on
  gpt-oss-20b was not reproduced on the 24 GB device, whose percent steps are too coarse for it.
  README impact: no front-page, manual, site or model-card claim changes; this corrects accounting,
  not the model's arithmetic.

- **test-cuda-qwen4exp's NextN/MTP head check compares runs at the same draft width (R3.56).** Since R3.3.7 the
  default width is per backend: 2 for the NextN head on CUDA, 4 on the CPU. The check left it to the defaults, so it
  compared a 4-wide CPU run (92 dump lines) with a 2-wide device run (46) and failed on the count.
  - **Not a device difference:** at an explicit equal width the device head equals the CPU head line for line (kind,
    position and argmax the same, logit and gap within 1.0e-6, text identical), at width 2 and at width 4.
  - The check now runs both widths with `--draft-k` set on both sides. Its pairwise comparison also requires the
    same line kind and position, so a misaligned pair names itself.
  - It went unseen from 2026-11-04 to 2026-11-10 because no `scripts/cuda-gate.sh` run was recorded on main in that
    time: the release gate script runs the smoke and the probe, not this target. From R3.44 on, the target also
    failed earlier, at `--gpu-layers 2` (fixed in R3.54).

- **Hybrids load on CUDA with any layer split (R3.54).** Stateful layers own no KV rows: Mamba-2 layers never had any,
  and qwen35's DeltaNet layers have had none since R3.44. So a `--gpu-layers` split whose device layers are all
  stateful had 0 bytes of device KV, and `cuMemAlloc` refuses 0.
  - **Before:** the device init failed and the run finished on the CPU. 18 of the 30 splits of the seven hybrid test
    families did this: qwen35, qwen35moe, Clef, qwen4exp, granitehybrid and Nemotron-H at every split below their
    first attention layer.
  - **The fix:** the device K and V caches get a 256-byte allocation instead. The pointers still reach the attention
    launches, the KV gather and the 0-byte copies. The buffer is filled with 0xFF, which is NaN in every KV format,
    so a read of it would show. All 30 splits now run on the device within 1.43e-6 of the CPU, with no argmax flip
    and no NaN.
  - **Gates:**
    - `tests/test_qwen35_kv_rows.py` gains the partial-split case for every family, and joins `test-cuda-gated`.
    - Until now, no gate split a hybrid except test-cuda-qwen4exp and test-cuda-qwen35moe, and both had been
      failing.
  - **Also, test_cuda_fit_ring's note case on any card (R3.55).** `--reserve-vram` is a share of the card, so 10%
    forced the KV ring only on a small one. On a 24 GB device it left room for the flat cache. The case now takes
    the first whole percent at which the fit turns the ring on, and skips with that reason where none does.

- **`--kv f32` on CUDA (R6.33).** The f32 KV cache from R6.32 now runs on the device, including a partial split,
  where both halves keep f32 rows. Metal still refuses it, with the reason.
  - **What the refusal had been protecting:** before this change, R6.32's two refusals kept a kind-3 cache away from
    CUDA. One is at parse time, the other is model_alloc's `--gpu off` gate. Every device KV helper and every row-size
    site in cuda.c read a 3 as q8_0. The sites are:
    - the six kernels.cu helpers;
    - three shared-memory width expressions;
    - two store-unit counts (the solo forward and the microbatch).
    Lifting the refusals without the fix gives q8_0 blocks under an f32 label.
  - **The change:**
    - Every helper and site takes kind 3 first.
    - The width sites call `kv_bytes_of_kind`, the CPU's own width function.
    - f32 rows load as scalars, because a row staged in shared memory sits at an odd 32-bit stride.
    - The grouped decode attention, past head_dim 164, and the absorbed MLA decode, at deepseek2's 576-wide rows,
      cannot fit f32 tiles in their shared memory. Their size functions now say the route does not apply, and those
      layers take the generic kernels.
    - The shared-weights identity gives f32 its own value.
  - **Checks:** `make test-cuda-kv-f32`, a cuda-gate step.
    - The device's f32 store is the source bytes.
    - The device's f32 cache agrees with the CPU's on top-1 at every teacher-forced position, on five fixtures. Its
      distance from the CPU's f32 is within 3x the f16 pair's, and it sits closer to the CPU's f32 than the device's
      f16 cache does. Each fixture names the routes its run must dispatch.
    - The microbatch stays byte-identical over an f32 cache.
    - A mutant per site, each run once: lifting the refusals alone, or putting back any one width site, store-unit
      count or shared-memory guard, turns this gate red.
  - **Also:**
    - test_kv_tol now fails a GPU arm that loses the device mid-sweep and finishes on the CPU. Before, such an arm
      agreed with the CPU perfectly and passed.
    - `--caps` reports `kv_f32`.
    - `tests/test_kv_f32.py` gains the CUDA receipt, verify and partial-split cases.
  - **Unchanged:** CUDA `--score` and seeded sampling under the default cache and f16, q8, k8v4 and fp4 give the same
    bytes before and after, on six files: 60 command pairs, on the device.

- **Structured output: a `oneOf` or `anyOf` of objects told apart by a `const` is now enforced, each object with its own properties (R2.8).**
  - **Before:** objects in a union all start with `{`, so Runner refused them as ambiguous. The one exception was
    the agent `{tool, args}` action, and only when every tool declared the same required keys. So a schema could
    not say that one operation takes a lambda and another does not, and a flat schema in its place admitted
    statements of the wrong shape.
  - **Now:** when one shared property is a required `const` with a different value in each object (a
    discriminated union, as Pydantic writes for `Field(discriminator=...)` and OpenAPI for `discriminator`), the
    union compiles. The discriminator is the first key written, and every later key follows the object it named,
    with that object's own properties and required set. A key the object lacks is refused at its first byte, so
    constrained sampling never walks into a dead end. A document cut by `max_tokens` closes inside the object it
    was in.
  - **Also:** `discriminator.propertyName` names the property, other alternatives may stand beside the objects
    (`anyOf: [A, B, null]`), and the `{tool, args}` action with different required keys per tool now compiles.
    Objects with nothing to tell them apart are still refused, with a message saying what would make the schema
    compile.

- **`scripts/act-trace-hf.py` records the right `mixer` point on gemma-family blocks (R6.38).**
  - **Before:** it hooked the first of `post_attention_layernorm`, `pre_feedforward_layernorm` and `ffn_norm` that
    a block had. On Gemma 2, 3 and 4 blocks (sandwich norms) `post_attention_layernorm` normalizes the attention
    output before the residual add. So the reference trace's `mixer` row was the attention branch, not the
    residual after it, which is what Runner's `mixer` point is, and `scripts/act-trace-diff.py` would name the
    mixer as the departing branch on a correct forward.
  - **Now:** the point follows the block's norm layout: `pre_feedforward_layernorm` on sandwich-norm blocks,
    `post_attention_layernorm` on pre-norm blocks, `ffn_norm` under that name, and none on a post-norm block
    (OLMo 2), where no norm reads that residual. A test on a tiny Gemma 3 block checks the hooked input against
    transformers' own forward: the block input plus the normalized attention output. No committed record
    compared the mixer point on a gemma model with this script.

- **Docs, correction: the gemma-4-26B-A4B reference rows were measured against a reference whose embedding was
  scaled by 53.0, where float32 gives 53.066.**
  - **The cause:** gold-logits' `--upcast-at-use` built gemma's embedding scale in BF16 (fixed, R6.36).
  - **Measured again, with Runner's side unchanged:**
    - The bf16 conversion: chat 0.0060 to 0.0007, raw 0.3226 to 0.4279.
    - The listed QAT Q4_0: chat 0.2183 to 0.2140, raw 1.4900 to 1.4648.
    - The chat number got better and the raw number got worse.
  - **The raw gap is the f16 KV cache's rounding, amplified out of format:** with `--kv f32` the conversion reads
    0.00003 on chat and 0.0055 on raw.
  - **Updated:** [the record](docs/gemma4-26b-reference-2026-11-10.md) and the tier row's anchor.

- **`--kv f32`: an f32 KV cache for any CPU run, a measurement instrument (R6.32).**
  - **What it is:** K and V are kept unrounded in the CPU inference attention, the cache the training forward already
    used under `--train-kv-f32`. It doubles the KV memory against f16 and is not a speed or quality default.
  - **Refusals:** a run that could reach a GPU is refused with the reason (the GPU kernels read f16, q8_0 and fp4
    rows). Add `--gpu off`.
  - **Where it is named:** receipts, the route, `--info doctor`, KV snapshots and session images all say `f32`, and
    `--verify` replays it. A snapshot or image refuses another KV type by name.
  - **Model keys:** the model key gains a token only when the cache is f32, so every existing f16, q8, k8v4 and fp4 key,
    prefix cache, snapshot and image is unchanged.
  - **First use:** gemma-4-26B-A4B's bf16 conversion against its publisher's float32 forward, 2,000 positions each,
    the reference with its embedding scale rebuilt in float32 (R6.36).
    - Chat text: mean KL 0.00068 with the f16 cache, 0.00003 with f32.
    - Raw text: 0.428 with the f16 cache, 0.0055 with f32. Out of format, that model amplifies the f16 cache's rounding.
  - **Checks:** `tests/test_kv_f32.py`, red on the previous binary (9 of 9 failed) and green now.
    - An f32 and an f16 cache score differently.
    - Rollouts a `--kv f32 -b 1` server samples equal the `--train-kv-f32` trainer's logprobs bit for bit on four
      fixture families. The f16 cache's do not.
    - Session images round-trip byte-identically, and snapshots carry `kv_type` f32.
    - Fifty `--score` and sampling commands on five fixtures under the default cache and every other `--kv` type give
      the same bytes before and after the change.
  - **Also:** the tied-V refusal now names the cache type it refuses, instead of saying "q8" for every quantized or
    f32 cache.

- **Docs: the gemma-4 E2B PLE study measured again against a full float32 reference: no verdict changes (R6.37).**
  - **Why:** its reference was gold-logits' `--upcast-at-use`, which built gemma's embedding scale in BF16 until
    R6.36.
  - **The result:** every row moves by at most 0.0001. Unsloth's Q5_K_M still misses the bar narrowly.
  - **Also:** the fixed upcast path matched the float32 load bit for bit on all 16,000 positions.
  - [The record](docs/compat-reports/gemma-4-e2b-ple-quant-2026-10-31/README.md).

- **Docs: the tool-use adapter's off-distribution result now stands first, wherever its 0.69 to 1.00 is quoted (R8.13.1).**
  - **What changed:** the README's adaptation section and the site's LoRA page quoted only the in-distribution
    figure (Qwen3-4B at 4 bits, exact tool calls 0.69 to 1.00 on the task's own held-out set). Both now lead with
    the shifted set: on 274 hand-written prompts unlike its training, over 23 tools with overlapping names, the
    base made 211 exact calls through the chat API and the adapter 200 ([the record](evals/tooluse-shifted/README.md)).
  - **The adapter's Hub card:** the same text is prepared in
    [evals/tooluse-shifted/hub-card-2026-11-10.md](evals/tooluse-shifted/hub-card-2026-11-10.md) for its
    status bullet, its "What this is, and is not" paragraph, its TL;DR and its first honest limit.

- **CHANGELOG entries are now one file per pull request, in `changes/`, folded in at release (R6.21).**
  - **Why:** every pull request added its entry to the top of `## Unreleased`, so each merge conflicted with
    the next open pull request on the same lines. Settling that cost a merge and a full CI run each, about
    25 minutes per pull request.
  - **Now:** a pull request adds `changes/<plan ID>.md` with its entry as this file will show it
    ([the format](changes/README.md)). The release runs `scripts/changelog-entries.py fold --write`, which
    puts the entries at the top of `## Unreleased`, newest first, and deletes the files.
    `scripts/check-release.py` refuses a release that leaves any behind.
  - **The check:** the commit-hygiene job runs `scripts/changelog-entries.py check`. It asks for exactly one
    new entry file, or a line `Changelog: none, <why>` in the pull request's description or a commit
    message. A release fold passes. A branch cut before the switch may keep its entry in CHANGELOG.md, with a
    warning, so pull requests already open merge as they are. A change only to `changes/` skips the engine
    jobs, as a change to CHANGELOG.md did.

- **Fix (scripts/gold-logits.py): `--upcast-at-use` scored gemma against a reference that was not its float32
  forward (R6.36).**
  - **The bug:** a load at the stored dtype builds the model in BF16. So a constant the model's code computes when it
    is built, gemma's embedding scale (the square root of the hidden size, a non-persistent buffer), was born rounded:
    53.0 on gemma-4-26B, where a float32 load gives 53.066. The later cast to float32 cannot give the digits back.
  - **Who it touched:** every gemma-3 and gemma-4 size builds the scale this way (transformers 5.16.1).
  - **The published rows scored this way:**
    - [the gemma-4-26B reference](docs/gemma4-26b-reference-2026-11-10.md) and its tier row;
    - the [gemma-4 E2B PLE study](docs/compat-reports/gemma-4-e2b-ple-quant-2026-10-31/README.md).
  - **Not touched:** the golden passes loaded in full float32. The other classes scored with the option build no
    constant differently in BF16.
  - **The fix:** the option now copies every non-persistent float buffer and float tensor attribute from a float32
    build of the same class (each parameter moved to the meta device as it is registered, so no weights are held).
    Then it compares each one and refuses, naming it, if any still differs. scripts/act-trace-hf.py shares the
    function, and nothing beyond torch and transformers is needed.
  - **Checks:** tests/test_gold_logits.py has a text-only Gemma 4 at hidden size 80, where sqrt(80) is not exact in
    BF16. Before the fix its logits differed from a float32 load's (8.9375 against 8.9442720) and the guard did not
    exist; now they are bit for bit equal, and an un-rebuilt load is refused by name. The equivalence check that
    passed before used hidden size 64, whose square root is exact in BF16.

- **`ignore_eos` on a completion request (R10.31).**
  - **Before:** only `/v1/runner/sessions` read it. Chat, completions, Responses and Messages took only the
    server-wide `--ignore-eos`, so a fixed-length rollout could not be asked for per request.
  - **Now:** every completion surface takes `ignore_eos` (a boolean; null reads as absent), as vLLM's and
    llama.cpp's servers do. The server's `--ignore-eos` is the default, and a request may turn it either way for
    itself. A grammar's completed document still ends the turn.
  - **Lifetime:** the value is installed per request and put back to the server's default when the request ends.
    The sessions route also restores the server's default after a session, where it used to turn it off.
  - **Receipts:** a served turn under it records `ignore_eos`, and `--verify --ignore-eos` replays it.
- **`--info fit` predicts the split a load makes with the KV ring (R3.50).** When the weights and the flat KV
  cache do not fit the GPU budget, a load gives sliding-window layers only their window plus the prompt batch
  (`--kv-ring auto`) and places more layers; the fit charged the flat cache and predicted fewer
  (gemma-4-26B-A4B at 4k: 22 of 30 against the load's 23). It now applies the same test, charges the same rows,
  and marks such a split `with the KV ring`; the `kv cache` line stays the flat figure. For a sparse MoE the
  split's RAM figure is labelled `hot set`, the figure it always was.
- **`--verify` replays a served tool turn (R1.1.3.1).** A tool receipt used to name only a digest and choice, so
  replay refused it as `UNVERIFIABLE`. Under the existing receipt opt-in, the `tools` constraint now carries the
  normalized declarations and effective protocol, parallel and thinking settings. Replay rebuilds the same
  native or generic grammar used by serving; changed declarations can diverge, and a digest mismatch is refused.
  Older receipts without the new fields stay `UNVERIFIABLE`, naming what they lack. Replay also binds the served
  template's thinking tags before resetting its constraint state. Scripted replies and separate reasoning
  sampling remain unreplayable. README, manual and receipts page now describe tool replay; model-card claims are unchanged.

- **A cancel route keyed by request id: `POST /v1/runner/requests/{id}/cancel` (R10.12.3.2).**
  - **What it is:** a client that wants an answer, rather than polling `/health`, names a running completion request.
    It can use the response id, or the `X-Request-Id` header it sent with the request. The header is how a buffered
    client knows the id before its reply arrives.
  - **How it answers:** the cancel is served from the accept loop, so on a one-slot server it does not queue behind
    the request it cancels. It replies once that request has stopped, with the phase it was in and how many tokens
    it had generated. An unknown id gets `404`.
  - **The cancelled reply:** a cut during generation keeps its partial output (`finish_reason` `length`,
    `finish_detail` `cancelled`). A cut while the prompt was processed answers `409 cancelled`. The server stays up.
  - **Ids:** a client id is checked (1 to 64 characters from `A-Z a-z 0-9 . _ : -`), and one that an active request
    already holds is refused with `409`. Request ids stay out of `/health`, which anything on loopback can read.
  - **Receipts:** a turn the server cut from outside the model (a cancel, the request's `timeout`, the drain) now
    records `serve.cut`, and `--verify` replays the recorded tokens and no further. Before, such a receipt replayed
    `DIVERGED`, because the replay ran on to `max_tokens`.
- **CUDA: a Q4_0 prompt carries a lone decode's bits on the scalar route (R6.35).** With the tensor-core GEMM off,
  a Q4_0 prefill over 8 columns ran `k_mvb_q4_0`, which sums in another order than the decode GEMV `k_gemv_q4_0`.
  It now runs that GEMV's width-classed twins, 16 columns a pass, so a prompt's rows carry the bits a lone decode
  gives them. Q4_K, Q5_K and Q6_K's prefill GEMMs still differ from their GEMVs in a few last bits (R6.39).
  - **Why it mattered:** under `--kv q8` the old difference crossed quantization steps. `test-kv-tol
    test-q40.gguf` read 10.7x its reassociation floor on an RTX 5070; it now reads 0.03x, and `test-gates-core`
    runs it.
  - **Speed on that route:** prefill of a 14B Q4_0 file with `RUNNER_CUDA_TC=0` went from 6.6 to 109.8 tok/s
    (median of six interleaved runs each).
  - **Unchanged:** wherever the tensor-core GEMM runs, which is the default for Q4_0 on the promoted
    architectures; a chunked `--score` there is byte-identical before and after.
- **Trays no longer stack (R9.5).**
  - **Before:** with an instance directory that could not be written (an `%APPDATA%` that refused files), a tray
    could not record itself, every launch found no tray, and each started another. Two launches inside a tray's
    start could also both start one, even with a working directory.
  - **Now:** a tray holds a lock in the instance directory (`tray.lock`) for its whole life, so the check and the
    claim are one step. It exits when it cannot record itself, and a launch starts no tray on a directory it cannot
    write, saying so on stderr. The lock is opened so no child inherits it, so a server the tray started does not
    keep it after the tray quits.
  - **Checks:** `test-tray-core` reproduces the stack on an unwritable registry (it failed before the fix), refuses
    a tray that cannot record itself before it runs, and shows a launch that sees a held lock starting no tray.

- **Docs: gemma-4-26B-A4B now has its publisher float32 comparison (R6.11).** The support entry listed it as owed.
  - **What was run:** two files, scored against the transformers forward of `google/gemma-4-26B-A4B-it` in float32
    on chat text, 2,000 positions ([the record](docs/gemma4-26b-reference-2026-11-10.md)).
  - **A fresh bf16 conversion** of the checkpoint reads mean KL 0.0060, margin-qualified top-1 99.79% (CPU), so the
    MoE forward tracks the reference.
  - **The listed QAT Q4_0 file** reads 0.2183 and 90.59% (CUDA), its own distance.
  - **Raw text, reported first there:** the conversion reads 0.3226, which is not explained.

- **The first CUDA load on a new card or driver says why it waits (R10.29).**
  - **Before:** the driver JIT-compiles the embedded PTX the first time, and the process sat silent. Measured on
    an RTX 5070: 33.4 s cold, 0.40 s warm from the driver's cache.
  - **Now:** a module load still running after 2 s says, once per process, on stderr: `gpu: compiling the GPU
    kernels for this card and driver; this happens once per card and driver, later loads take them from the
    driver's cache`. A warm load ends first and says nothing. stdout and receipts are unchanged.
  - **Checks:** `test-slow-note` checks the note itself on every host: said once while a slow wait runs, never
    for a quick one.

- **`RUNNER_PREFETCH` stays opt-in on Linux and Windows, now measured there (R3.39.5).** On Windows with CUDA,
  turning it on made every load slower, with identical output: 1.159x the time from a cold file, 1.122x and 1.118x
  warm on two files. On Linux, on a host capped at 60 read IOPS, it was 1.229x on the CPU and 1.006x and 0.9995x on
  CUDA. On a CUDA load the hint is issued after the device upload has read the weights, so it cannot speed that
  upload. `docs/speed-defaults.md` and the manual record the rows; a run that does not set it is unchanged.
- **`--verify` replays a served turn under a reasoning budget or the loop guard (R1.1.3.3).**
  - **Before:** such a receipt was `UNVERIFIABLE`. The record named the budget's size and that the guard was on,
    but not the sentence the forced close writes or the guard's settings.
  - **Now:** the `reasoning_budget` constraint carries `message_tokens`, the token ids of that sentence (`[]` for a
    bare close). The `loop_guard` constraint carries `span`, `repeats`, `window`, `max_closes` and `everywhere`.
    The replay installs them as the server does, primes from the prompt text as the server does, and closes or ends
    the turn where they say. A record whose settings were changed replays `DIVERGED`. A record from before the
    fields is `UNVERIFIABLE`, naming the one it lacks.
  - **Still refused:** the reasoning channel's own sampling (`reasoning_temperature` and its siblings).

- **`--verify` replays a served turn cut by a stop sequence (R1.1.3.2).**
  - **Before:** a receipt shaped by `stop`, `stop_sequences` or `stop_token_ids` was `UNVERIFIABLE`, although the
    record already carried the sequences.
  - **Now:** the replay re-does the cut. It matches the stop strings on the visible text only, after the
    thinking-tag splitter, as the server does, and gives the engine the stop ids. A record cut anywhere else
    replays `DIVERGED`, because the cut is not taken from the record.
  - **New receipt field:** `serve.reasoning_open` says whether the prompt left the turn inside the reasoning block,
    so the splitter starts where the server's did. On a model with thinking tags, a stop-cut chat record from
    before the field is `UNVERIFIABLE`, naming it.
  - **Found beside it:** on a model with thinking tags, a served chat turn under a JSON schema or JSON mode
    replayed `DIVERGED` at its first token or byte. The server forwards the reasoning bytes beside the document
    and, when the prompt opened the reasoning block, holds the grammar until that block closes; the replay did
    neither. It now starts where the server started.

- **Fix (CUDA): the F32 and F16 canonical-order matvecs finished an odd row fused, against the host (R12.1b).**
  - **The bug:** `k_mvcanon_f32` and `k_mvcanon_f16` finish a row that is not a whole 32 (F32) or 16 (F16) stride on
    one lane, with `s += w * x`. nvcc fused it into an `fma` (its default `--fmad=true`). The canonical host rounds the
    product and the sum apart (`-ffp-contract=off`), so on such rows the device differed from the host it is defined
    to equal.
  - **The fix:** the tails are spelled `__fmul_rn` and `__fadd_rn`.
  - **Checks:** two fixtures with a 200-wide FFN, `test-oddff.gguf` (F32) and `test-oddff-f16.gguf` (F16). Before the
    fix, 13 to 19 of ffn_down's 64 rows differed; after it, none. `make-test-model.py` gains `--quant f16` for the
    second fixture, since the runner's quantizer writes no type for a row that is not a whole 32-block.

- **CUDA: the canonical-order matvec gains Q4_0, Q4_K, Q5_K and Q6_K, bit-identical to the host (R12.1b).**
  - **What it is:** `gpu_mvcanon` is the device forward matvec of the training path (R8.7.1). It computes the host's
    canonical association, so an adapter trained through it keeps the CPU's bytes. It took F32, F16 and Q8_0; every
    projection of a Q4_K_M model now has a kernel.
  - **How it holds:** every product that meets an addition outside an explicit `fmaf` is spelled `__fmul_rn` or
    `__fadd_rn`, so nvcc's default contraction cannot fuse what the CPU rounds twice.
  - **Checks:** `test-mvcanon` compares every row with memcmp and now walks every layer's projections and the head.
    It runs one fixture per type: the new `test-q40.gguf` and `test-q5k.gguf`, beside `test-q4k.gguf` and
    `test-q6k.gguf`. A type a fixture is named for must reach the kernel, or the check fails.
  - **Fix to the check itself:** its host reference compiled `quants.c` with `-ffast-math`, against its own comment.
    Under it, gcc reassociates the host Q4_K kernel, so the reference stopped being the canonical order. It now takes
    the engine's strict flags, as `test-canon-kernels` does.

- **The T3 (canonical) build gains Q4_0, Q4_K, Q5_K and Q6_K, and names the types it cannot run canonically
  (R12.1b).**
  - **The kernels:** each type has one reduction tree on every ISA, the AVX2 kernel's own shape (the reference, as
    for Q8_0). There are NEON and scalar mirrors.
    - Q4_0 is Q8_0's tree on nibbles.
    - Q4_K and Q5_K: four-term lane sums per 32-weight sub-block, scaled into eight lane accumulators, with the min
      term summed apart from per-sub-block tree sums.
    - Q6_K: two-term lane sums per 16 weights.
  - **What this covers:** a Q4_K_M model (Q4_K, Q5_K, Q6_K, Q8_0 and F32 on unsloth's Qwen3.5-4B) now runs every dot
    product in the canonical order.
  - **The cost on x86-64:** none at the kernel against the same-shape kernel. The canonical build gives up the decode
    path's reuse of the per-matvec x sums: Q4_K 1.47x and Q5_K 1.34x a matvec. End to end, T3 decodes Qwen3.5-4B
    Q4_K_M 6 to 14% slower than the default build, its usual strict-float cost.
  - **Checks:** `tests/test_canon_kernels.c` holds each kernel bit for bit to an independent definition. That is the
    AVX2 kernel on x86, and the scalar one with RUNNER_NO_SIMD; NEON in macOS CI.
  - **The gap that was silent:** every type without a canonical kernel fell through to the ISA-native kernels without
    a word, so a T3 build was not the same on arm64 and x86-64 for that model and nothing said so.
  - **Now:** the load says "canon: BF16 have no canonical-order kernel in this build ...", and the route line and the
    receipt's `profile.route` carry `canon_gaps` (empty when every type is canonical). A default build writes none of
    it.
  - **Checks:** `tests/test_canon_gaps.py`, in CI's t3 job.

- **Fix: `--fit` charged deepseek2's KV at the header's shape, up to 10.7x the cache the loader builds (R3.48).**
  - **What the loader builds:** its default is the absorbed MLA form. That is one cache row a token and layer,
    `kv_lora_rank + rope` wide, which every head and V read. Q is that wide per head.
  - **What the fit charged:** `head_count_kv x key_length`, K and V each, which is the naive form
    (`RUNNER_MLA_NAIVE=1`).
  - **The cost on DeepSeek-V2-Lite-Chat Q6_K at ctx 131072:** the fit read 40.50 GiB of KV against the loader's 3.80.
    On a 24 GB slice it predicted 4 to 8 layers on the GPU at `--reserve-vram` 40 to 70, where the loader places 14 to
    25.
  - **Now:** the fit takes the loader's MLA geometry, absorbed unless `RUNNER_MLA_NAIVE` is set.
    - Its KV equals the loader's in f16, q8, k8v4 and fp4 (k8v4 keeps a V row of its own).
    - Its split equals the loader's at 8 points across ctx 32k and 131k.
    - Its fixed charge is byte-exact, on V2-Lite and on the fixture in both forms.
  - **Checks:**
    - `tests/test_fit_check.py`: the fit and the loader against the fixture's declared absorbed and naive shapes, at
      the default and V2-Lite attention geometry.
    - `tests/test_cuda_fit_hybrid.py`: deepseek2's fixed charge in both forms.

- **Fix: a hybrid's recurrent state was held for every layer, including the layers that have none (R3.47).**
  - **The bug:** qwen35's Gated DeltaNet fold, Mamba-2's conv window and SSM state (granitehybrid, nemotron_h) and
    lfm2's conv ring sat in per-layer buffers sized for every layer, attention and MLP-only layers included. That held
    on the host, on CUDA and on Metal, and in every prefix-cache entry, session image and KV snapshot.
  - **Now:** each layer that holds state has a slot (`model_rec_slot`), and nothing else has one. Greedy text and
    teacher-forced scores are byte-identical to the previous build on Qwen3.5-4B (CPU, CUDA), granite-4.0-h-micro
    (CPU, CUDA) and Qwen3.6-35B-A3B (CUDA).
  - **Per sequence, at a fixed context:**

    | Model | Host state | Device instance |
    |---|---|---|
    | Qwen3.5-4B | 70.3 to 52.7 MB (24 of 32 layers) | 35 MB less |
    | Qwen3.6-35B-A3B | 87.8 to 65.9 MB (30 of 40) | 44 MB less |
    | granite-4.0-h-micro | 86.0 to 77.4 MB (36 of 40) | 17 MB less |

    Every prefix-cache entry shrinks by the host figure.
  - **`-v`** prints the state beside the KV cache: "recurrent state 52.7 MB (24 of 32 layers)".
  - **Saved state:** 1.15.0's layout (a slot for every layer, and R3.44's KV rows) is refused by name, never misread.
    `RUNNER_KV_RECURRENT_ROWS=1` keeps that whole layout and resumes it. State written by development builds between
    R3.44 and this fix is refused too.
  - **The plan and `--fit`** charge the stateful layers only (R3.46's `model_gpu_recurrent_cost`).
  - **`--fit` reports the CPU for the families the loader never puts on a GPU:** lfm2, lfm2moe, flint, LayerNorm
    models, grouped-norm k2-horizon, and deepseek2 off CUDA. It used to predict a device split the load never made.
    `model_gpu_cpu_only_why` now answers for both.
  - **Checks:**
    - `tests/test_cuda_rec_slots.py` (CUDA): scoring stays on the device under the new layout and matches the old
      one's scores, on seven hybrid fixtures.
    - `tests/test_qwen35_kv_rows.py`: the state shrinks by exactly the stateless layers' slots, and an old-layout image
      is refused by name on qwen35 and Mamba-2.
    - The hybrid fixtures run clean under ASan and UBSan in both layouts.

- **Fix: `--fit`'s GPU split on hybrids now equals the loader's, and the CUDA plan stops charging qwen35's recurrent
  state twice (R3.46).**
  - **What the fit left out:** each hybrid's device state, held twice (live, and for the speculative rollback), plus
    its mixer scratch. That is qwen35's Gated DeltaNet fold, and Mamba-2's conv window and SSM state.
  - **The FFN scratch width:** it took 4 x n_embd where the loader takes the expert width (Qwen3.6-35B-A3B declares no
    dense one) or a per-layer array's widest entry.
  - **The cost:** Qwen3.6-35B-A3B at ctx 131072 read 40/40 layers on the fit against the loader's 39/40, and
    granite-4.0-h-micro read 3 to 4 layers high.
  - **Now:** both charge `model_gpu_recurrent_cost`.
    - The fit equals the loader at every point measured: the 35B at 32k, 131k and 262k, and granite-micro across
      `--reserve-vram` 5 to 10 at 32k and 131k.
    - The fixed charge is byte-exact on qwen35, qwen35moe, clef, qwen4exp, granitehybrid and nemotron_h fixtures and on
      the 35B.
  - **The loader:** it charged qwen35's fold and scratch once in `cuda_instance_dims` and again in `shared_plan_budget`.
    That is 4x the fold it allocates: 0.18 GB on the 35B, 0.32 GB on Qwen3.8-Flash-Next. Now charged once.
    - **On the 35B** no layer or bank moves at 32k to 262k.
    - **Under `--cpu-moe auto` at 262k** the prompt window widens from 256 to 512 columns. Prefill of a 7,370-token
      prompt goes from 147 to 175 tok/s on main to 183 to 189 tok/s, with identical text.
    - **The 14 qwen35-family roster rows with CUDA pins** keep their splits (checked from the headers, and Flash-Next
      on the loader), so no pin moves.
  - **`RUNNER_DEBUG_VRAM`** prints both figures in bytes: `fit: (bytes: fixed F, headroom H)` and `gpu-split: (bytes:
    ...)`.
  - **Checks:** `tests/test_cuda_fit_hybrid.py` (CUDA) holds the two charges equal on six hybrid fixtures and a dense
    control.

- **The shared prefix cache's default budget is sized from the served model (R4.26.13).**
  - **Before:** `RUNNER_PREFIX_CACHE_MB` was a fixed 512 MB. An entry over half the budget is not stored whole: a
    recurrent model stores nothing, a dense one a truncated prefix. Even after R3.44, Qwen3.5-4B could not cache a
    prompt past 6,048 tokens.
  - **Now, when it is unset:** each model a server loads raises the budget to hold one of its own full-context entries
    under that rule, twice the entry. It is never below 512 MB and never above an eighth of the RAM the process may
    use. The server prints the figure at startup; a set value is used as given.
  - **Qwen3.5-4B Q4_K_M, `-c 16384`:** budget 1,158 MB.
    - A 7,370-token prompt is now stored, so a later request that extends it forks 7,370 cached tokens.
    - Prefill 0.14 s on CUDA against 3.46 s cold, and 0.46 s on the CPU against 111.7 s cold.
    - The text is identical to the cold run's.
    - Main stored nothing and re-prefilled.
  - **Qwen3.6-35B-A3B Q4_K_M, `-c 32768`:** budget 1,447 MB. At 7,370 tokens main already stored the entry (it fits
    under 256 MB), so nothing changes there. Past about 8,860 tokens main stored nothing. At 19,998 tokens main re-prefilled in 107.7 s; the fix forks 19,988 cached tokens in 0.40 s, with identical text.
  - **CUDA too:** a GPU-backed hybrid slot forks a shared entry through the host (R4.26.7), against what the MANUAL
    said. It is corrected.
  - **Checks:**
    - `tests/test_prefix.c` checks the sizing rule at its bounds: the floor, twice the entry, the RAM cap, saturation.
    - `tests/test_prefix_budget.py` checks the server's reported budget against a fixture's declared entry cost and
      the RAM `--caps` reports. It also checks the floor, and that a set value wins.

- **Fix: `--fit` counted a declared NextN/MTP block as a layer of the trunk (R3.45).**
  - **The bug:** a GGUF that declares a predictor block (`nextn_predict_layers`) counts it in `block_count`. The
    loader takes it off the trunk and gives it KV rows and device memory only when `--mtp` (or `--draft mtp`) binds
    it.
  - **What `--fit` did instead:** it took `block_count` whole. So the block was a layer in the count, in the KV
    cache and in the GPU split.
  - **On Qwen3.6-35B-A3B Q4_K_M at ctx 131072:** 41 layers and 2.75 GiB of KV, against the loader's 40 layers and
    2.50 GiB (2,684.4 MB). Before R3.44's KV fix it was 10.25 GiB against 10.00.
  - **Now:** the model line names the block ("1 NextN/MTP block not charged (pass --mtp to draft from it)"). Under
    `--mtp` its rows are charged, and its tensors and rows join the GPU split's fixed charge, as the CUDA plan charges
    them.
  - **What does not change:** a file that declares no block gets the same `--fit` output as before (10 files, with
    and without a GPU).
  - **Not covered:** the default MTP drafting of one-shot JSON generations is not modeled (one measured file, CUDA,
    full offload only).
  - **Checks:** `tests/test_qwen35_kv_rows.py` holds the fit and the loader to the fixture's declared geometry, with
    and without `--mtp`.

- **Fix: Qwen3.5-class hybrids reserved KV rows for their Gated DeltaNet layers, 4x the KV they need (R3.44).**
  - **The bug:** qwen35, qwen35moe, qwen4exp (Qwen3.8-Flash-Next) and clef run three DeltaNet layers to one attention
    layer. A DeltaNet layer keeps its state in the recurrent fold and never reads or writes a KV row, but every layer
    was given rows of the attention shape: on the host, on CUDA and Metal, in the placement plan and the reservation
    auto-fit, in every prefix-cache entry and in every saved state.
  - **What does not change:** the default prefix cache still stores nothing for a long prompt. On Qwen3.5-4B a
    7,370-token prompt's entry is 312 MB, against 1,036 MB before, and an entry over half the 512 MB budget is still
    not stored. The longest prompt it caches rises from about 1,500 to about 6,000 tokens. Sizing that budget is
    R4.26.13.
  - **KV now** (f16, main against the fix, on Qwen3.5-4B and Qwen3.6-35B-A3B):

    | Model | ctx 4096 | ctx 32768 |
    |---|---|---|
    | Qwen3.5-4B | 537 to 134 MB | 4,295 to 1,074 MB |
    | Qwen3.6-35B-A3B | 336 to 84 MB | 2,684 to 671 MB |

  - **On a 24 GB CUDA slice:**
    - Qwen3.5-4B's auto-fit context (`-c 0 --reserve-vram 90`) rises from 151,222 to 262,144, the training context,
      with 12.4 GB still free.
    - Qwen3.6-35B-A3B under `--cpu-moe auto`, expert banks and prompt window:

      | Context | Banks | Window (columns) |
      |---|---|---|
      | 32,768 | 40 to 40 | 256 to 512 |
      | 131,072 | 23 to 39 | 64 to 512 |
      | 262,144 | 0 to 33 | 64 to 256 |

    - Decode at 131,072 goes from 61 to 73 tok/s to 84 to 87 tok/s (2 interleaved pairs on shared CPUs).
  - **Bytes identical:** greedy text and teacher-forced scores match the previous build's byte for byte, on the CPU
    and on CUDA (Qwen3.5-4B, and Qwen3.6-35B-A3B on CUDA).
  - **The fix:** those layers get 0 KV heads, the convention granitehybrid and lfm2 already use. The NextN/MTP block
    keeps the attention shape.
  - **Saved state:** a session image or KV snapshot written before this fix holds the old layout.
    - It is refused by name, never misread. A session image is told "an earlier runner wrote it". A KV snapshot gets
      409 `snapshot_kv_layout`.
    - `RUNNER_KV_RECURRENT_ROWS=1` keeps the old layout and resumes them.
  - **Checks:** `tests/test_qwen35_kv_rows.py` covers the four arches:
    - text and scores identical under either layout;
    - the state shrinks by exactly the DeltaNet layers' rows;
    - an old-layout image and snapshot are refused by name, and resume under the switch to the straight run's
      bytes.

- **Fix: CUDA `--cpu-moe auto` over-planned the device's weights, leaving expert banks and prompt-window columns on
  the table (R4.26.18).**
  - **What the plan charged:** every tensor as its own allocation rounded to the driver's 2 MiB, plus a nine-granule
    allowance per expert bank.
  - **What the upload does:** it joins the device tensors into runs and binds one allocation a run, so it rounds once
    a run.
  - **The cost on Qwen3-30B-A3B Q6_K** (25.1 GB) on a 24 GB slice: the weights were planned 1.07 GB over what the
    upload requested, in 6 bindings. Auto placed 43 of 48 expert banks, and the prompt window got 192 columns.
  - **The fix:** after the greedy placement, the plan re-costs the weights by the runs that placement makes, then
    keeps placing the next bank while that exact figure fits.
  - **The result:** 45 banks and a 512-column window. The weights are planned within 16 MB of what the driver spent
    (the constants and tables uploaded beside them), and the instance buffers within 12 MB.
  - **The same run, 3 interleaved pairs:** prefill of a 4,252-token prompt 315 to 541 tok/s, mostly the window.
    Decode 70.6 to 73.4 against 75.3 to 76.7 tok/s.
  - A retry after a failed init keeps the greedy plan.
  - **`RUNNER_DEBUG_VRAM`** prints the plan per category (`vram-plan:` headroom and instance, KV, weights greedy and by
    runs, banks, head). The upload line gives bytes requested and as the driver rounds them.
  - **Checks:** `tests/test_cuda_plan_runs.py` (CUDA): on three MoE fixtures, the plan's weights by runs equal the
    upload's rounded bytes, up to the head's granule.
- **The route line and records say what the tensor cores ran, and `--verify` holds a replay to it (R3.39.2).**
  - **The old label:** with `RUNNER_CUDA_TC` unset, the CUDA route detail read `tc=promoted` for every non-MoE
    architecture. So an unpromoted model's line, and its records, claimed a tensor-core prefill that never ran.
  - **The new label** is `tc=taken` where the default takes the tensor cores for one of the model's weight matrices,
    and `tc=off` where it does not. `tc=forced` and `moe-tc` are unchanged.
  - **Records** list the weight types the route takes on the tensor cores in `profile.route.tc_types`, and `--verify`
    compares them. A later promotion then reads as a route change, not only in the token replay.
  - **Records written before this,** which carry the word `promoted` and no `tc_types`, still verify when nothing else
    in their route differs. The verdict reads "tensor-core types not recorded (a record from before tc_types)".
  - **Checks:**
    - `tests/test_tc_route_label.py` (CUDA): the label agrees with the receipt's tensor-core GEMM counts on four
      fixtures.
    - `tests/test_verify_tc_compat.py` (CUDA): a record written the pre-fix way verifies with the note, and still fails
      when another route token differs; recorded `tc_types` hold the replay; `RUNNER_CUDA_TC=0` fails a `taken`
      record.
    - Genuine records from main 241e9d7 (a llama and a deepseek2 fixture) verify on this binary the same way.

- **CUDA: tensor-core prefill on spark2_5 for Q4_K and Q6_K, measured (R3.39.2).** XHToken's Spark-X2.5-4B Q4_K_M
  prefills 9.48x faster (203 to 1,927 tok/s at 1,635 tokens, 5 of 5 pairs) and reads the same against
  XHToken/Spark-X2.5-4B in float32 on 2,000 positions: mean KLD ratio 0.9995 (CI [0.9981, 1.0007], Wilcoxon p 0.115),
  margin-qualified top-1 95.01% against 94.95%. The promotion covers exactly the two types the file exercised.
  `RUNNER_CUDA_TC=0` still holds the default route.
  - **clef, for Q4_K and Q8_0:** ggml-org's Clef-Flash Q4_K_M prefills 15.4x faster (102 to 1,566 tok/s) and reads
    within the documented obligation (docs/kernel-routes.md: mean KL within 1.01x, Wilcoxon and McNemar not worse at
    p < 0.05) against Cloudflare/clef-flash in float32: mean KLD ratio 1.0001 (CI [0.9991, 1.0011], Wilcoxon p
    0.452), margin-qualified top-1 95.13% against 94.99%. `tests/test_tc_clef_promotion.py` checks the dispatch.
  - **Not promoted, and why:**
    - **k2-horizon and stablelm** run on the CPU on a CUDA build (grouped RMSNorm, LayerNorm), so they have no device
      route to promote.
  - **A CUDA record of a spark2_5 Q4_K or Q6_K model made by an earlier binary** replays on this one through the
    tensor cores, as after any promotion. Its route label reads the same, so the token replay is what tells the two
    apart.
  - **Checks:** `tests/test_tc_spark_promotion.py` (CUDA), on the receipt's tensor-core GEMM counts:
    - a wide spark2_5 fixture's Q4_K takes the tensor cores by default and its Q5_0 rows do not;
    - `RUNNER_CUDA_TC=0` takes none;
    - a narrow fixture with only Q5_0 takes none.

- **Fix: `runner recommend` lists a file that sits in a folder of its repository (R10.28).** #690 left such files out
  on the belief that `-hf REPO:STEM` names only top-level files. It does not: `-hf` matches the base name and fetches
  the listing's full path (`resolve/main/merged/merged-Q8_0.gguf`). The skip came from Dojo's picker, which built the
  URL from the bare name and got a 404; Dojo now fetches by the roster's `path`. The Qwen3-4B tool-use merged Q8_0
  (3.99 GiB) is listed at 8 GiB again.
  - **Checks:** `tests/test_hf_fetch.py` fetches a folder file from a fake hub shaped like that repository: the
    URL keeps the folder, and the short tag that also matches a `study/` adapter is refused with both named.
    `tests/test_recommend.py`'s anchor is now the 16 files Dojo's fixed picker listed on an 8 GiB machine.

- **`runner recommend` (`--info recommend`): the listed model files that fit this machine (R10.25).** Largest resident
  weights first, each with the `-hf` spelling to run it, its fidelity line (`measured` with the first sentence of its
  numerical anchor, or `unmeasured` with why) and its entry in docs/model-support.md. It makes no network request:
  the list comes from the roster built into the binary (`src/model_roster.h`, rendered from docs/model-tiers.json by
  `scripts/model-tiers.py --write-docs` and held fresh by `--docs-check`). `--roster FILE` reads another copy,
  `--memory GIB` plans for another machine and `--ram-share F` (default 0.5) moves the bar.
  - The rule is the Dojo model picker's: a listed text model in one `.gguf`, no larger than the RAM, whose
    resident weights fit within the share. Resident means the whole file, or the `--info fit` hot set for a file
    whose per-layer token table is read by row. That hot set is the new `files[].resident_bytes`, recorded from
    `runner --fit` by `scripts/model-tiers.py --record-resident` (Nemotron-3.5-Bolt-E4B and the gemma-4-E2B mix).
  - **Checks:** `tests/test_recommend.py`: on a fixture roster a memory cap and the share change the list, and the
    excluded shapes stay out. Absolute anchor: at 8 GiB the committed roster gives the files Dojo's own run listed (16 since R10.28)
    on an 8 GiB machine. `tests/test_model_tiers.py` covers the recorder, the field's validation and the snapshot.
- **`runner train --full`: full-weight training of an F32 file into a variant (R8.25.2.2).** Every dense projection
  (attn q/k/v/o, ffn gate/up/down) gets an f32 master with AdamW state, in place of an adapter. `--out` is a variant:
  the -m file with the trained tensors replaced, every other byte unchanged. The parent stays untouched. The same data
  and seed give a byte-identical variant, and the training record names the base's and the data's sha256, the trained
  tensors (`full_weight`) and the `variant`.
  - **Training through a Q8_0 copy was tried and dropped.** The design read a Q8_0 copy of each master in the forward
    and the backward, so the shipped Q8_0 would be what the last step read. On Qwen3-0.6B, the 10-28 tool-use recipe,
    316 steps, both routes scored 29/29 held-out exact calls, with 0 discordant prompts:
    - trained through Q8_0;
    - trained in float, then `--rewrite --quant q8_0`.
  - **What that does and does not show.** The held-out set saturated, so this is no measurable gain at Q8 on this
    task, not a proof that the two are equal.
    - Beside the gate: the teacher-forced NLL was 0.00003 against 0.00006 nats per token. The KLD to each file's own
      float model was 0.00419 against 0.00425.
    - A quantized -m file is refused: `is not f32: full-weight training reads an F32 file (train the float file, then
      quantize the variant with --rewrite --quant)`.
  - **`--kv-f32` (`--train-kv-f32`): an f32 KV cache for a training run, on the CPU only.** On the default f16 cache,
    the full-weight gradient matched PyTorch fp32 autograd only to 2.7e-3 relative L2, against a 1e-3 bar, because K
    (after RoPE) and V are rounded to f16. With an f32 cache it matches to 6.9e-6 over all 196 matrices of Qwen3-0.6B,
    and 60 steps' losses agree with PyTorch's. Inference keeps f16, and the record writes `"kv_cache":"f32"`.
  - **The gradient check on the fixture:**
    - **On the f16 cache:** directional derivatives at a fixed eps of 1e-3 missed the first declared 1e-3 (1.17e-3
      and 4.73e-3), because the cache's rounding makes the finite difference a staircase.
      - `tests/test_full_grad.c` grades the f16 path by tests/test_lora_grad.c's method instead: along sign(G), the
        best of six steps within 1%.
      - On the f32 cache it grades the fixed-eps derivatives as first declared.
    - **Also pinned there:**
      - the gradient is byte-identical across two backwards;
      - the forward reads the master after a step;
      - a Q8_0 file is refused.
  - **Not covered yet:** `--train-gpu`, DPO, a teacher, checkpoints (`--save-every`, `--train-resume`), kill rules,
    `--train-eval`, a stop file, `--train-logprobs`, recurrent (DeltaNet) layers and MoE expert banks are refused with
    `--full`.
  - **Checks:** `tests/test_full_grad.c` (in `make test-gates-core`) and `tests/test_full_train.py`.

- **Speculative decoding defaults per workload (R3.39.4).** With no `--draft`, two measured cases now draft without a
  flag, both only on CUDA with every layer on the device. The lookup and the NextN head emit plain decoding's tokens,
  so only speed changes.
  - A server request with `draft_hints` takes `lookup` at width 7, measured at 2.86x plain on an in-context edit.
    Such a request was refused before unless the server ran with `--draft lookup`. The lookup is that request's
    alone, and `GET /v1/capabilities` reports it as `draft.default`.
  - A one-shot CLI run with `--json` or `--json-schema` on Qwen3.5-4B Q4_K_M with its NextN block takes `mtp` at
    width 2, measured at 1.13x plain on a tool call. If binding the head would cost the run its full offload,
    Runner reloads without it.
  - Everything else decodes plain: prose (the head reads 0.88x there, and the lookup has no prose row), chat,
    `tool_choice: "auto"`, other NextN models, CPU and Metal. The server takes no per-request head: a head fed on
    every request would slow prose, and one fed on demand would have no state under a reused prefix.
  - `--draft off` turns the defaults off. The startup line names a default and its scope, and the route line marks
    it `draft=lookup:default` or `draft=mtp:default` (a named source shows as `draft=lookup`).
  - `docs/speed-defaults.md` lists every speed switch with its class and its default (R3.39.1).
  - **Checks:** `tests/test_lookup_draft.c` pins the decision table against the measured rows, prose plain on both
    surfaces among them. `tests/test_draft_defaults.py` checks that a request without the signal decodes plain on
    the CLI and the server, before and after a hinted request; that `--draft off` refuses hints and a second source;
    and that a `--json` record replays under `--verify`. Under the test-only `RUNNER_TEST_DRAFT_SCOPE=1` both
    defaults fire on fixtures, and their records (a CLI head run, a served hinted request after a plain one on the
    same slot) verify with the switch unset.
  - **A record replays the draft source it ran.** It names the source, with `"default": true` when the default
    chose it, and `--verify` binds that source instead of decoding plain. The tokens were always the same, but on
    CUDA the head's walk takes no decode graph, so a plain replay of a head record failed the route check (found on
    the CUDA gate with the measured file). A record whose route cannot draft from its source replays plain, with a
    note. A `model` record still needs `--draft PATH`.
- **Grammar fast-forward is identity-class and remains opt-in (R3.39.5).**
  Its constrained target verification preserves token IDs and bytes. A bounded
  SmolLM2-135M Q8_0 check found a CPU gain on one schema and large regressions
  on another, so there is no default promotion. The grammar gate now initializes
  the fp16 lookup table, checks it against IEEE 754 binary16 1.0, and compares
  token IDs and sampler RNG as well as output bytes on greedy and seeded
  constrained runs. Unconstrained prose stays on the plain path.
- **Fix: LoRA training with `--kv k8v4` or `--kv fp4` is refused, where it failed at step 1.** The training backward reads
  K and V rows as f16. `--kv q8` was refused, but k8v4 and fp4 reached the backward, and their blocks were read as f16.
  On Qwen3-0.6B both runs stopped at step 1 with "the loss or a gradient is not finite", caught only because the
  garbage was not finite. Both are now refused by name, as q8 is: `training does not cover this model yet: k8v4 KV
  cache (use --kv f16)`, and likewise for fp4.
  - The layer backward's attention recompute now passes the model's cache kinds instead of a literal f16. These are f16
    in every case training admits, so the bytes are unchanged.
  - **Checks:** `tests/test_train_kv_refusal.py`, on a wide-head fixture where each cache type is really taken.

- **`runner derive --target-size` with `--imatrix` plans a whole file (R4.34.2).** llama.cpp's imatrix has no entry for
  `output` or `token_embd` unless it was run with `--process-output`, so those two tensors' errors were unweighted
  beside the weighted rest, and the planner refused the mix. A candidate the matrix does not cover is now held at the
  top rung and left out of the ranking, and the stderr, the record (`held`, `held_at`) and the card name it.
  - Holding them is a default, not evidence that they matter most.
  - `scripts/type-plan-by-sensitivity.py` holds the same tensors, and `--allow-mixed` still ranks them together.
  - **Checks:** `tests/test_derive.py`: an imatrix skewed onto the tensor the plain plan demotes first keeps it up
    and changes the plan; an imatrix that leaves one tensor out gives a plan with that tensor held and named, equal
    to the reference planner's.
- **Test fix: the FP8 gold-logits test skips without `accelerate`.** transformers
  loads an FP8 checkpoint only with `accelerate` installed, and the test guarded
  only `torch` and `transformers`, so a machine with transformers but without
  accelerate failed it with an ImportError instead of skipping, as the
  neighbouring tests already do.

- **`runner derive --target-size` gains a middle rung: `--mid T`, or `--ladder T1,...,Tn` high to low (R4.34.1).** A
  group is demoted one rung at a time instead of straight to the lowest type. Over the ladder, each group's (bytes,
  error) points are reduced to their lower convex hull, and the cheapest next step over all groups (added error per
  byte saved) is taken until the file fits.
  - A rung that costs more per byte than going past it is skipped for that group. The record names each skip, and
    names where each demoted group ended (`ladder`, `demoted_to`, `skipped`).
  - Two rungs (`--high`, `--low`) plan exactly as before.
  - `scripts/type-plan-by-sensitivity.py` takes the same `--ladder` and `--mid`, and the test holds the two to the
    same plan.

- **Fix: Metal tiled receipts identify actual arithmetic and refuse unsupported replay (R3.39.3a).**
  A successful tiled generation step marks `profile.route.micro` as `tiles`;
  the configured switch alone no longer marks an identity-only receipt.
  `--verify` refuses a tiled record without a replayable decode schedule as
  `UNVERIFIABLE` before loading the model. The default is unchanged: tiles
  remain opt-in, and 2-5 columns keep the identity route.

- **Importance-weighted Q4_K, Q5_K, Q6_K, Q5_1 and IQ4_NL writers (R4.34.3).**
  `--imatrix` now shapes these formats as well as Q3_K and Q4_0, using ggml's
  type-specific weighting and scale searches. All five are byte twins of
  ggml `c1d0e7a` on the committed real tensor slice and deterministic boundary
  rows. The `.dat` and GGUF calibration paths agree, all-zero calibration
  retains the reference bytes, and mismatched calibration shapes are refused.
  The no-imatrix bytes and planner policy are unchanged.

- **Docs: the bartowski Qwen3.5-9B distill row no longer says the `qwen35` path
  has no Metal backend.** It has run on Metal since v1.10.0 when the model fits
  on the device whole; this 5.84 GB file does not on an 8 GB Mac, which is why
  the row has no Metal cell.

## v1.15.0 - 2026-11-07

- **Fix: transient VRAM accounting no longer forces durable writes (R6.24).**
  The ledger and yield sentinels describe live processes, so power-loss
  durability adds no useful guarantee. POSIX `fsync` and Windows
  `FlushFileBuffers` no longer stall every ledger user under the shared lock.
  Locks and the complete-write-before-truncate order are unchanged; readers
  retain valid rows, ignore malformed fragments and reap stale owners.
- **The DeepSeek-V2-Lite-Chat Q8_0 row's pins sit on a near tie, and v1.14.0's R3.32 note is corrected (R6.23).**
  Docs only; the pins are unchanged.
  - **Why the pins mismatched:** an overnight compare against the pins mismatched on both backends, but its builds
    were clang's. The pins come from the Makefile's default compiler, gcc with `-march=native`, and main's gcc build
    matches both.
  - **The tie:** every build is deterministic. The reply is decided at prompt position 6, layer 7, where the sixth
    routed expert is 39 or 49 with gates within 2e-6. The two texts that can result both contain "Mercury".
  - **The release build:** gcc with `-march=x86-64-v3` gives the CUDA pin's text on both backends, so its CPU reply
    differs from the CPU pin. The row's note in `docs/model-tiers.json` says so.
  - **The v1.14.0 correction:** the entry for R3.32 said both deepseek2 CUDA cells were stale from #631. Only the
    Q6_K's was. R3.32's prefill route moved the Q8_0's and re-pinned it in the same change.

- **The model tiers are retired: `docs/model-support.md` is now one list.** Families, models and files sort
  alphabetically, and opening a family shows one table, with each model's name on a row above its files. Validation runs
  when the project chooses, not with every release, so `scripts/check-release.py` no longer refuses a tag on a row's
  record. Upcoming stays apart: it means not supported yet. The transition log keeps the earlier record.

- **Known `chat_template_kwargs` keys no longer vanish on the families that ignored them (R2.14).** Measured against 33
  references. Honoured now: `preserve_thinking` on LFM2 and LFM2-24B, `preserve_thinking: false` on Qwen 3.8 (its default
  keeps every thought), `enable_thinking` on Apertus, and `reasoning_effort: low` on Granite 4.2. Refused now, with the
  400 R2.13 added, wherever the file's template reads the key: a key a family's renderer ignores, `preserve_thinking` on
  Responses and Messages, `reasoning_effort` and `reasoning_strength` on Messages, and `add_generation_prompt: false`.
  Spark refuses `reasoning_effort: xhigh`, as its template does. Limits: 19 families were not compared with their
  references on this host, and are covered by the refusal rather than a measurement. A null `preserve_thinking` counts
  as absent, where Qwen 3.8's template would treat it as false.

- **A `chat_template_kwargs` switch Runner cannot render is refused, not silently dropped (R2.13).** Sage-A1.5's
  `verification` rendered as off with no error, because Runner renders each family with its own code and reads only
  the keys it knows. A key the file's own template reads as a variable, and Runner does not render, now gets a 400 naming
  it (`unsupported_template_kwarg`). A key the template does not read is ignored, as the reference ignores it. Limits:
  the check is by name, so `false` is refused too, and it is a scan of the tags rather than a Jinja parse, which counts
  anything doubtful as not read. `enable_thinking`, `preserve_thinking`, `reasoning_effort`, `reasoning_strength`,
  `bare_recipients` and the values a render supplies itself are unaffected.
- **A usage error ends with the error (R10.19).** An unknown option, a flag with no value, no model and no prompt each
  printed the whole usage, 382 lines, so a script or a person reading the end of the output never saw why: one export
  script read `unknown option --out` as a refusal of the quantization. They now print the error line and
  `see runner --help`, and the full usage is for `--help`. A bare `runner`, with no arguments or only `--no-tray`, still
  prints the usage, for someone running it for the first time, and now ends with
  `error: need -m MODEL or -hf REPO[:TAG]`. Exit codes are unchanged.
  - **Checks:** the whole of stderr for each case, in `tests/test_cli_surface.py`.
  - **Limits:** `runner attest` and `runner train` with nothing after them still print their own short usage. A script
    that looked for `usage:` on stderr after a failure other than a bare run no longer finds it; `unknown option` now reads
    `error: unknown option`.
- **Sage-A1.5 joins the roster on InternScience's own Q6_K, and occamy-1.0 is listed Upcoming (R4.27.7).**
  Both are qwen35moe derivatives of Qwen3.6-35B-A3B, each read against its own BF16 parent computed in float32 (bars
  0.05 mean KLD and 97% margin-qualified top-1, 300 positions, CPU).
  - **Sage-A1.5:** InternScience's model, built by its publisher on Qwen3.6-35B-A3B and InternScience's Agents-A1.
    - Q6_K: 0.0395 mean KLD and 97.9% margin-qualified, passes. The Q4_K_M misses (0.145).
    - Tokenizer 0 of 721 and 0 of 247,091 against its tokenizer.json (the qwen35 split).
    - Template conformance 25 of 25 in text and tokens.
    - CPU and CUDA cells pinned and matched; cpu_cuda 9 of 9 exact with routing pinned.
    - Limits: the template's `verification` switch is not served (a request with it does not get the trigger), and the
      GGUF names itself "Agents A1.5". Record: `docs/compat-reports/sage-a1.5-2026-11-06/`.
  - **occamy-1.0:** Accio-Lab's finetune. No publisher file passes: Q8_0 0.0590 / 98.7%, Q6_K 0.0836 / 95.4%, Q5_K_M
    0.0970 / 95.8%, Q4_K_M 0.258 / 85.7%. Tokenizer (the qwen2 split its header labels) and template (25 of 25) pass.
    Where the distance comes from is not yet read. Record: `docs/compat-reports/occamy-1.0-2026-11-06/`.
- **Fix: instance cleanup no longer delays server startup (R10.23).**
  Registration and discovery lists request a separate cleanup process instead
  of deleting stale records on the caller's path. One helper sweeps a folder
  at a time; it can finish after the server exits. Dead records are filtered
  immediately and eventually removed as storage progresses, including on
  hosts without a tray. Cleanup launch failures never fail a server start.

- **Windows: a second server on a port in use is refused, not silently sharing it (R10.22).** `SO_REUSEADDR` let both
  bind on Windows. The second printed `server listening` and got no request, and when the first stopped, its clients'
  connections were reset. It now exits with `cannot bind 127.0.0.1:PORT: is another server on this port?`, as Linux
  already refused. This was the cause of a rare `WinError 10054` under `pytest -n`, when two workers drew the same port;
  the test harness now takes another port on a lost bind. Linux and macOS keep `SO_REUSEADDR`, and a restart straight
  after serving still binds. Measured on Windows.

- **Fix: the project's Clef IQ3_S backbone tokenizes as Cloudflare/clef's own tokenizer, and its row no longer
  claims the decision model (R4.36).** `Clef-backbone-IQ3_S.gguf` is Clef's backbone in Runner's qwen35 view, so it
  declares architecture qwen35 and the Clef rule (architecture clef) missed it: it read with the qwen35 split, 3 of 721
  corpus strings and 5,503 of 247,091 vocabulary entries off the publisher's. A rule entry keyed on its header
  (qwen35 and general.name "Clef Backbone View") reads it with the qwen2 split; 0 and 0 now. Its row,
  `cloudflare-clef-iq3_s-recovered`, claimed "a decision model served at /v1/systemone", which is the
  `cloudflare-clef-iq3_s-native` row's file: it now says the text-only backbone.
  - **Checks:** every other roster file's ids unchanged (74 rows), the backbone's alone different, on exactly the
    three combining-mark strings; the house readings' corpus tokenizes identically before and after, so its numbers
    (0.0879 / 94.0%, 0.0736 / 95.6%, 0.0757 / 95.6%) carry over; the recovery adapters were trained on the qwen2
    split's ids, which the backbone now serves.
  - Record: `docs/compat-reports/r4.36-clef-backbone-2026-11-06/`.
- **CUDA: `RUNNER_MOE_HOT` gives back the host copies of the experts it holds on the device (R3.35).** A server with
  Mellum 2.1 Q8_0's 768-slot hot file held 5.05 GB of pages the host path never reads. After warm decode on a 16 GB
  host, its working set reads 5.39 GB against 10.44 GB, and available memory 5.85 GB against 0.78 GB. Measured on one
  file on one Windows host. This is a RAM change, not a speed claim: warm decode is unchanged. Load still peaks at
  6.14 GB, and prints how many experts it gave back. Report:
  `docs/compat-reports/r3.35-hot-host-copies-2026-11-06`.
- **A client that disconnects stops its queued model load (R10.12.3.1).** A load waiting in the `--wait-for-vram` queue
  went on waiting after its client had gone, up to the 300 s default, holding the one slot of a swap server. The wait
  now stops within about 100 ms and the server carries on. It stops only if nobody is queued behind that client: a
  live client keeps the wait and its place in the VRAM queue. A client that goes after the load is admitted costs
  nothing, and the finished load stays resident for the next request. A wait that `/unload` or a shutdown stopped can
  also no longer be admitted on the same poll and load a model only to discard it.
  - **Checks:** `tests/test_queued_load_disconnect.py` runs the real wait on any host; the stop-against-freed-memory
    race is in `tests/test_vram_registry.c`.
  - **Limits:** CUDA only: CPU and Metal have no queue to wait in. A queued client that sent its request and then left
    counts as present, because its close cannot be seen behind the unread request, so the wait goes on as it did. A
    load past the queue is not interrupted. A swap that stops here has already unloaded the previous model.
- **Metal: a microbatch no longer frees the logits a slot is about to read (R3.38).** With `--parallel` on Metal, the
  first slot's scratch grew on demand when other slots decoded together. If that slot had just been fed a single token,
  as after a prefix hit, the growth freed the buffer it was about to pick its next token from, and the read could crash
  the server or pick from other data. On SmolLM2-135M the forced sequence segfaulted. The scratch is now sized once,
  when the batch is created, as the CUDA backend already does.
  - **Checks:** `tests/test_batch_identity.c` forces the sequence and holds the pointer and its contents.
  - **Limits:** the first slot's scratch for the batch width is allocated at startup instead of on first use. The live
    server interleaving was not reproduced end to end; the sequence was forced through the model API.

- **Metal gives its memory back on `/unload` (R6.17).** On Metal, each model load left memory in the GPU driver until the
  process exited: `POST /unload` said the model was gone, and on SmolLM2-135M Q8_0 the driver still held +122, +280 and
  +278 MB after three request and `/unload` cycles. It now holds +3, +2 and -5 MB. Metal's autoreleased objects were
  never drained on Runner's plain C threads, and a command buffer keeps what it used alive; every Objective-C entry point
  of the Metal backend now drains its own autorelease pool. RSS and Metal's own count never showed this memory, which
  is wired, so on an 8 GB Mac it pushed other programs into swap: one test binary took 3.8 GB on a 370 KB model, and
  now peaks at 729 MB.
  - **Checks:** `tests/test_metal_memory.py` reads the driver's own figure across four `/unload` cycles, and holds every
    entry point to its pool. Decode 128.71 against 128.50 tok/s (-0.16%), output byte-identical over 12 runs.
  - **Limits:** the weights, KV and scratch were already released; what stayed was about 120 MB a load, and it did not
    scale with the model on the two sizes measured (370 KB and 145 MB). Measured on Apple M1 only. CUDA and the CPU are
    untouched.
- **Response ids are random, and a stored response can no longer be guessed (R10.15).** `chatcmpl-`, `cmpl-`, `resp_`
  and `msg_` ids were a counter from 0: they repeated after every restart and across hosts, and anyone who could
  reach the server could read or delete a `store:true` response at `/v1/responses/resp_0`. An id is now its prefix and
  128 random bits, 32 hex digits. The log lines and receipts carry the same id. Tool-call and output-item ids
  (`call_0`, `fc_0`) keep their numbers: they name a place in one response and look nothing up.
  - **Checks:** the four APIs, a stream, a restart, and a counted id reading nothing, in
    `tests/test_responses_store.py`.
  - **Limits:** the id is still the only credential on a stored response. A client that parsed the number out of an id
    no longer can. If the OS has no random generator the server now refuses to start.
- **Fix: instance discovery no longer removes records at process exit (R10.20).**
  Filesystem removal could block after the server's shutdown watchdog had
  finished. Clean stops now leave their record for the next discovery list
  or registration to sweep. Dead owners are never listed; available process-start
  stamps guard against pid reuse. Runner and tray exits use the same policy.
- **A stop that has to be forced now lands well inside its ten seconds (R10.20).** When a drain cannot finish, the
  watchdog exited 50 ms before the bound, and a shared macOS runner ended 2 stops of 8 past it (10.007 s at worst):
  timers there run up to 90 ms late. A late timer could also lose the shutdown note, the one line that says what a
  forced stop was waiting on. The note now starts at 9 s, the exit is due at 9.5 s, and a note that starts late still
  gets its turn.
  - **Checks:** the default-budget case in `tests/conformance/test_server_lifecycle.py` now requires 9.9 s, so a margin
    this thin fails on any machine. A new case wakes the watchdog 155 ms late and requires the note.
  - **Limits:** a stuck request gets 0.5 s less before it is cut off. A clean stop is unchanged.

- **A context released while its request waited for the GPU no longer hangs the server (R3.37).** The
  `context_unavailable` 409 returned without giving the device turn back, so every later completion hung while
  `/health` still read `ok`. It took a pinned context deleted during that wait, on a GPU server with more than one
  slot. The branch now gives the turn back before it writes. Needs a CUDA device to test, so the before and after are a
  recorded RTX 3070 run, not part of `make test`. Report:
  `docs/compat-reports/r3.37-context-turn-leak-2026-11-06`.

- **A client that stops reading no longer stops the other slots (R3.36).** A speculative stream wrote to the client
  while holding the device turn, so one stalled client froze every other slot for 30 s, and a client trickling reads
  held it for as long as it liked (over 150 s measured). No blocking client write now happens under the turn, on any
  path. Limits first:
  - **New limit:** a speculative stream queues at most 4 MiB. A client that far behind is cut off, gets what was
    queued and then its surface's terminator naming `client_too_slow`, and the server logs it. Plain streams have no
    such limit.
  - A reading client's speculative generation still holds the turn for its length. That is unchanged.
  - Measured on Windows on an RTX 3070 and on macOS on an Apple M1. Linux is covered by a test on a full socket, not
    by an end-to-end read.

  A session's answer is now built under the turn and written after it, as embeddings already were. Windows did not
  stall on that write, because Winsock takes one large send whole, but it broke the rule. `make runner-turn-guard`
  builds the rule in: a client write under the turn ends the process, and the turn runs on a CPU server, so
  `tests/test_turn_write_guard.py` holds any future path to it without a GPU. Report:
  `docs/compat-reports/r3.36-no-write-under-turn-2026-11-06`.

- **MiniCPM-V-4.7-35B-A3B joins the roster on openbmb's own Q8_0, text path only (R4.27.2).** The file is
  the GGUF repository's root Q8_0 (thinking fixed off, openbmb's recommended default). Against openbmb's BF16 parent's
  language model computed in float32 it reads 0.0088 mean KLD and 100.00% margin-qualified top-1 (bars 0.05 and 97%,
  300 positions, CPU).
  - **Checks:**
    - Tokenizer 0 of 721 corpus strings and 0 of 247,091 vocabulary entries against openbmb's tokenizer.json, read
      with the qwen2 split by R4.27.5's rule.
    - Template conformance under `minicpmv-fixed` against the file's own template (R4.27.6); the reasoning-history
      case accounted as a token-only deviation (R2.4.11).
    - CPU and CUDA cells pinned and matched (byte-identical replies); gpu-identity ok with routing pinned; cpu_cuda 9
      of 9 exact.
  - **Limits:**
    - openbmb's Q4_K_M (0.0594, 95.44%) misses the bar.
    - The reference is transformers' Qwen3.5-MoE text model on the checkpoint's language-model weights, as
      transformers has no class for minicpmv4_7 and the repository ships no modeling code.
    - Text only; thinking is fixed off in this file; on a 24 GB CUDA card it runs split, 26 of 40 blocks.
    - Record: `docs/compat-reports/minicpm-v-4.7-35b-a3b-2026-11-06/`.

- **MiniCPM-V 4.7's chat templates get their own renderers, text path (R4.27.6).** openbmb's GGUF repository ships
  two sets with byte-identical weights that differ only in the embedded template: the root files (thinking fixed off,
  openbmb's recommended default) and `thinking/` (the repository's chat_template.jinja). Runner read them as `qwen35`
  and `qwen35-nothink`. They now read as `minicpmv-fixed` and `minicpmv`: Qwen 3.5-0.8B's template with a thought
  block on every assistant turn (empty unless the turn carries reasoning after the last user query), and for the root
  files a generation prompt that is always closed. Content parts are joined with '\n', as Runner already joined them.
  A `minicpmv` sampling preset is openbmb's README's recommended instruct-mode setting, as published: temperature
  0.7, top_p 0.95, top_k 100, min_p 0, repetition_penalty 1.03.
  - **Checks:**
    - template-conformance `--require-tokens` against each file's own template: 56 cases conformant in text; the two
      reasoning-history cases differ only by caller-spelled `<think>` tags Runner reads as text, accounted under the
      token-only kind (R2.4.11).
    - Every other family's renders, and the template detected for every roster file, unchanged.
  - **Limits:** text path only (image and video placeholders are not rendered); no MiniCPM-V row is admitted here
    (R4.27.2 continues on this). Record: `docs/compat-reports/r4.27.6-minicpmv-template-2026-11-06/`.

- **template-conformance: a token-only deviation kind (R2.4.11).** A case can render byte-identically on both sides
  yet tokenize differently on purpose: Runner reads a control token only in the template's own bytes, so one the
  caller spelled in its content is text (tests/test_prompt_marks.c), where the reference tokenizer reads it as the
  control token. Until now the gate could only fail such a case as a broken premise. An allowlist entry of kind
  `token-only` names the case, cites tests/test_prompt_marks.c, and is accepted only when the text is byte-identical
  with no patch applied and every differing reference id is a control token the caller spelled; otherwise it is
  refused and the case still fails. `tests/test_template_conformance_token_only.py` holds the rules; with the kind
  added and no entries, every family's results are unchanged.

- **Fix: the qwen35-family templates trim message content as their references do (R2.4.10).** Qwen 3.5's, Qwen 3.6's
  and ornith's chat_template.jinja trim every message's content and its reasoning_content (`|trim`, python's
  str.strip(), Unicode whitespace included) before they frame it; Runner trimmed none of it, so a padded system, user,
  assistant or tool turn reached the model with whitespace its reference never writes. Each surface
  (chat/completions, /v1/responses, /v1/messages) now trims where it flattens a message, for the ornith, qwen35,
  qwen35-nothink and qwen36 templates only.
  - **Checks:**
    - Two padded house cases (padded-content, padded-tool-turn) on the eight qwen35-family conformance families:
      identical to each reference in text and tokens. A mutant without the trim fails exactly those cases.
    - Every other case of every registered family renders byte-identically before and after (50 families, 1,057
      renders); the template detected for every roster file is unchanged.
    - test_tool_attribution: a padded conversation renders as the plain one on all three surfaces; ChatML keeps it.
  - Record: `docs/compat-reports/r2.4.10-qwen35-trim-2026-11-06/`.

- **Qwen3.8-35B-A3B-Distill, empero-ai's finetune of Qwen3.6-35B-A3B, joins the roster on empero-ai's own
  Q6_K, text path only (R4.27.1).** It is not a Qwen release; the row replaces the Upcoming `qwen3.8-35b-a3b`, which
  named a Qwen model that Qwen has not published. Against empero-ai's BF16 parent computed in float32 the Q6_K reads
  0.0336 mean KLD and 98.65% margin-qualified top-1 (bars 0.05 and 97%, 300 positions, CPU).
  - **Checks:**
    - Tokenizer 0 of 721 corpus strings and 0 of 247,091 vocabulary entries against empero-ai's tokenizer.json, read
      with the qwen2 split by R4.27.5's rule.
    - Template conformance 23 of 23 in text and tokens under `qwen36`, against the file's own template
      (Qwen3.6-35B-A3B's bytes; a new `empero-qwen38-35b-a3b-distill` family).
    - CPU and CUDA cells pinned and matched; gpu-identity ok with routing pinned; cpu_cuda pass_margin_qualified.
  - **Limits:**
    - empero-ai's Q4_K_M (0.1278) and Q5_K_M (0.0508) miss the bar; the Q4_K_M reads 2.7x the base model's Q4_K_M by
      the same method.
    - The tokenizer rule is keyed on header fields; a requant that rewrites them reads the qwen35 split.
    - On a 24 GB CUDA card the file runs split, 34 of 40 blocks on the device.
    - Record: `docs/compat-reports/empero-qwen3.8-35b-a3b-distill-2026-11-06/`.

- **Fix: two qwen35-labelled finetunes trained with the qwen2 split now tokenize as their publishers do
  (R4.27.5).** openbmb's MiniCPM-V-4.7-35B-A3B and empero-ai's Qwen3.8-35B-A3B-Distill ship GGUFs labelled qwen35,
  while the tokenizer.json each publisher saved under transformers 5.x uses the qwen2 regex (`\p{L}+`, combining
  marks split from their letters). llama.cpp's converter registers both splits' hashes as "qwen35", so no published
  label can carry the difference. Runner now keys a rule on the header fields the publishers' converters wrote, and
  a firing rule prints a note naming the rule and the fields it matched.
  - **Checks:**
    - Against each publisher's tokenizer.json: 0 of 721 corpus strings and 0 of 247,091 vocabulary entries
      (before: 3 and 5,503).
    - Every other roster file (74 rows): token ids byte-identical to the previous build on the corpus and the
      tier-smoke prompts.
    - The qwen35 family's 17 linux-x86_64-cuda pins all match, the base's two among them: the 9 CPU pins on the
      change before the 1.14.0 merge, the 8 CUDA pins after it. Ornith's CUDA pin matched on a rerun; its first
      run ended in a harness-reported error after a complete reply, under heavy outside load.
  - **Limits:**
    - The rule is a list of four sources (Clef and XiaomiMiMo's Qwen3.5 distill, already read as qwen2 and now in
      the same list, plus the two new ones). A requant that rewrites the matched fields falls outside it.
    - Clef and MiMo files now print the note too; their ids are unchanged.
    - cloudflare-clef-iq3_s-recovered's file declares architecture qwen35 and still reads with the qwen35 split.
  - Record: `docs/compat-reports/r4.27.5-qwen2-trained-rule-2026-11-06/`.

- **The project's own Mellum 2.1 rewrite joins the roster on the published file, text path only
  (R4.33.4).** `mellum2.1-12b-a2.5b-thinking-selective-q8_0-expq5_k` is Runner's `--rewrite --type-plan` of JetBrains'
  BF16 parent: Q8_0, with the experts at Q5_K and the 896-wide expert down projections at Q5_1. It is pinned by the
  Hub revision `4941f110` and its sha256. Against the parent in float32 it reads 0.0293 mean KLD and 98.74%
  margin-qualified top-1 (R4.33's record, the same bytes, no new pass).
  - **What is not flattering:** it is 31.4 MB larger than bartowski's Q5_K_S for 0.0004 more mean KLD. It was written
    without an importance matrix. Its first window reads 0.0419. The header's `general.name` is a conversion
    artifact ("Ckpt Mem"), kept so the bytes stay as published.
  - **Checks:** tokenizer 0 of 721 corpus strings and 0 of 97,302 vocabulary entries; template conformance 23 of 23
    (the file's template is JetBrains' byte for byte). The CPU and CUDA tier-smoke replies are byte-identical.
  - **The Upcoming rows:** Nemotron 3.5 Bolt 74B-A9B's and Super VL 120B-A12B's now name why they are not admitted.
    Runner refuses both files at load. Both use LatentMoE (expert projections behind a 1,024-wide latent), which
    Runner does not implement. Super VL declares 512 experts, past Runner's cap of 256. Bolt declares its expert
    counts and widths per layer, and Runner reads them as scalars (R4.27.4.2, R4.27.4.3).

## v1.14.0 - 2026-11-06

- **Fix: `-v` crashed on any file whose first block is Mamba-2; found on Nemotron 3 Nano.** The verbose summary's
  "weight type" line read block 0's fused qkv (if recurrent) or its `wq`, and a Mamba-2 block has neither (its
  matrices are `ssm_in` and `ssm_out`). The line now takes the block's first matrix that exists, `ssm_in` included.
  On a file whose first block is attention or a fused-qkv recurrent block, the report is byte for byte as before.
  `tests/test_hybrid_admission.py` runs `-v` on the Mamba-first nemotron_h fixture.

- **NVIDIA Nemotron 3 Nano 30B-A3B joins the roster at Tier 2 on ggml-org's Q4_K_M, CPU only (R4.27.4.1).**
  NVIDIA publishes no GGUF, so the file is ggml-org's automatic conversion. Against NVIDIA's BF16 parent computed in
  float32, at the model's declared dt limit, it reads 0.0222 mean KLD and 99.50% margin-qualified top-1 (bars 0.05
  and 97%, 300 positions). With the reference's configured clamp it reads 0.137, as Nemotron 3.5 Lightning did.
  - **Checks:**
    - Tokenizer 0 of 721 corpus strings and 0 of 128,635 vocabulary entries.
    - Template conformance 24 of 24 in text and tokens under `nemotron35` (a new `nemotron3-nano` family).
    - llama.cpp on the same file reads 0.0243, and Runner is the closer engine.
  - **Limits:**
    - CUDA refuses the file: its sigmoid-plus-bias router has no device kernel.
    - The tool gate's case B fails, and case C fails buffered.
    - Record: `docs/compat-reports/nemotron-3-nano-30b-a3b-2026-11-05/`.
- **Ornith-1.5-35B-A3B joins the roster at Tier 2 on ornith-ai's own Q8_0, text path only (R4.27.3).** It passes the
  fidelity bar by a hair against ornith-ai's BF16 parent computed in float32: 0.0484 mean KLD and 97.50%
  margin-qualified top-1 (bars 0.05 and 97%, 300 positions, CPU).
  - **What is not flattering:**
    - Its median KLD, 0.0154, is 3.7x Qwen3.6-35B-A3B's Q8_0 on the same base.
    - ornith-ai's own BF16 GGUF already sits 0.026 from the parent, where a clean conversion sits near zero, and the
      file names no source revision. So about half the distance is in the publisher's conversion or the weights it
      came from.
    - The publisher's Q6_K (0.103) and Q4_K_M (0.171) miss. llama.cpp reads the same error spikes in them, and
      Runner is the closer engine. The 64 tensors the two K-quant files share at Q6_K are named in the row.
  - **Checks:**
    - Tokenizer 0 of 721 corpus strings and 0 of 247,091 vocabulary entries.
    - Template conformance 24 of 24 in text and tokens against the file's own template, under the `ornith` renderer
      (a new `ornith15-35b-a3b` conformance family). A system or developer turn after history has started is
      refused, where the file's template drops it silently.
    - CPU and CUDA tier-smoke replies are byte-identical. CUDA runs the 37.8 GB file split, 26 of 40 blocks on a
      24 GB MIG slice. gpu-identity with routing pinned: 4.8e-6 of the range.
    - Record: `docs/compat-reports/ornith-1.5-35b-a3b-2026-11-05/`.
  - **The Upcoming rows:** MiniCPM-V-4.7-35B-A3B's now names why it is not admitted. The publisher's GGUF labels its
    pre-tokenizer `qwen35` while openbmb's tokenizer.json uses the Qwen2-style regex, so Runner differs from the
    publisher on combining marks (3 of 721 corpus strings), and its chat template is its own.

- **deepseek2's absorbed prefill on CUDA runs on the tensor cores and passes the naive form's (R3.32).** The absorbed
  form's 576-wide row was past every tiled prefill kernel, so its prompt tiles ran `k_attn`: one block per head and
  column, with every cached row read again for each of the 16 heads. `k_attn_tcw_mla`, the wide tensor-core tile's
  twin, takes the row. S runs over all 576 columns, V is the staged row's 512-wide latent (the one table, R3.31), and
  the 16 heads are a block's 16 rows. On by default for deepseek2's absorbed form with an f16 cache.
  `RUNNER_CUDA_ATTN_TC_WIDE=0` keeps the previous path, and quantized caches keep it too. Prefill on a CUDA MIG slice
  (1g.24gb, sm_120), DeepSeek-V2-Lite-Chat Q6_K, 64 tokens at temperature 0, load average 8 to 14:

  | Context | Absorbed, new | Absorbed, before | Naive |
  |---|---|---|---|
  | 4,096 | 201.64 tok/s | 114.69 | 191.57 |
  | 8,192 | 192.43 | 78.24 | 173.38 |

  - **The kill**, declared before the first read: under 0.9x of naive at 4K or 8K, or any identity miss. The read is
    1.05x and 1.11x. Decode is unchanged, and the outputs are byte for byte the previous path's.
  - **The default** followed the attention routes' rule against the publisher's float32 model (1,999 positions at
    4,000 to 5,999): mean KL 0.986x the previous path's, Wilcoxon p 0.79, McNemar 3/2.
  - **Gates:** `make test-cuda-attn-wide` takes the `--mla-wide` fixture at 1e-5 of the logit range, and catches V read
    from the wrong slice and a dropped rescale. `tests/test_attn_wide_repeat.py` checks the same bytes twice, the
    distance to the CPU and the default. The tile's existing families write the same bytes as before.
  - **The roster's CUDA cells, re-pinned:** the Q6_K row's CUDA tier-smoke reply had moved off its pin with R3.31's
    decode kernel (#631), and #631 did not compare it. It was stale on main from #631 until this change, and no
    release was cut in that window. The Q8_0 row's CUDA reply was moved by this change's own prefill route and
    re-pinned with it, so that cell was never stale (corrected after the release, R6.23). The decode kernel's own D1
    read, missing from #631, passes: mean KL 0.991x the previous kernel's, Wilcoxon p 0.37, McNemar 1/1. With that,
    both cells are retired, pinned and recorded again. The CPU cells match their pins unchanged. Record:
    `docs/compat-reports/r3.32-cuda-attn-tcw-mla-deepseek2-2026-11-05/`.

- **`--rewrite` and `--type-plan` write `q5_k`, `q5_1` and `iq4_nl` (R4.33).** These are ports of ggml's writers
  without an importance matrix (llama.cpp c1d0e7a). On the quant-golden slice their bytes are ggml's own, byte for
  byte, and the golden files are new. A `q5_k` rule on a row that is not a multiple of 256 writes `q5_1`, its
  32-block cousin: Mellum 2.1's 896-wide expert down projections need exactly that. With `--imatrix` the three are
  written without weights, as `q4_k` and `q6_k` are; importance-weighted writers for them are R4.34.
  - **Mellum 2.1 under 9 GB, written by Runner:** `--type-plan` with default `q8_0`, routers kept and `_exps.weight`
    at `q5_k`, from the BF16 parent, writes 8,994,830,528 bytes. Against JetBrains' BF16 parent in float32 it reads a
    mean KLD of 0.0293 and a margin-qualified top-1 of 98.74% (300 positions; bar 0.05 and 97%, declared as the kill
    before the read). bartowski's Q5_K_S reads 0.0289 and 98.33% at 31 MB less. Record:
    `docs/compat-reports/mellum2.1-rewrite-q5-2026-11-05/`.

- **deepseek2's absorbed form on CUDA decodes faster than the naive form, and its cache is half the size (R3.31).**
  - **The cache:** the absorbed form keeps one [k_pe | latent] row per token and layer, and its output reads only V's
    latent slice, which is K's row. The allocator still gave it a V table beside K, both 576 wide. Now the V table is
    the K table on the host and the device: 31,104 B a token at f16 instead of 62,208. At 32,768 tokens the Q6_K's
    cache goes from 2,038 MB to 1,019 MB, and its device total from 16.55 GB to 15.53 GB. Under `--kv k8v4` (K q8_0,
    V fp4) V keeps its own table. Scores are byte-identical before and after in both forms, on the CPU and CUDA, at
    every `--kv` format.
  - **The decode:** the absorbed form's 16 query heads share one 576-wide row, a shape the grouped decode attention
    did not take (at most 8 heads up to 256 wide). So each head read every cached row and its V copy for itself.
    `k_attn_dec_mla` reads a slice's rows once for all 16 heads and takes V from the K row, merged as the grouped
    kernel's partials are. Decode on a CUDA MIG slice (1g.24gb, sm_120), the Q6_K, 64 tokens at temperature 0, load
    average 4 to 18:

    | Context | Absorbed, new | Absorbed, before | Naive |
    |---|---|---|---|
    | 4,096 | 99.95 tok/s | 43.53 | 84.20 |
    | 8,192 | 89.43 | 26.25 | 66.12 |
    | 16,384 | 74.07 | 10.41 (R4.4.5 e) | 45.88 |
    | 32,768 | 55.01 | 5.36 (R4.4.5 e) | 28.30 (forced split, after the fix below) |

    The kill (absorbed under 0.9x of naive at 4k or 8k) was declared before the first read; the read is 1.19x and
    1.35x. gpu-identity with routing pinned reads 1.35e-5 of the logit range at 512 tokens (limit 1e-3).
    - The gate: an `--mla-wide` fixture with the real geometry, at 1e-5 in `test-gates-core`, plus
      `test_absorbed_mla_decode_*`, which repeats the decode byte for byte and holds it to the CPU at 1e-4 over
      1,000 positions. Both catch V read from the wrong slice. Only the long pytest catches a dropped rescale:
      gpu-identity's 512 tokens give each slice a single tile. So the pytest is in `test-cuda-gated`'s list, and
      gpu-identity's reach is a known limit of the gate.
    - At 16,384 the output differs from the previous kernel's at the 11th generated token. There the two kernels
      split " teacher" and " beacon" by 0.052 and 0.016 nats, a near tie. The previous kernel on this build
      reproduces R4.4.5 (e)'s output byte for byte.
    - `RUNNER_CUDA_ATTN_MLA=0` keeps the previous kernel.
  - **A forced split past the budget now says what it costs, and a run the device left says so at the end.** The
    naive form at 32,768 tokens never finished in R4.4.5 (e). `--gpu 99` forced all 27 layers where the budget
    holds 26, and the split line kept the fitted plan's bytes (`used=24.24GB` of 25.13). The prompt window sized
    itself from that figure, so it took 0.72 GB of "spare" that the 27th layer already held. The device had 0.01 GB
    left, the first launch ran out of memory, and the CPU finished the run in 84 minutes. The closing speed line
    did not say so.
    - The split line and the window now charge the forced layers. The same command reads `used=25.15GB`, gets a
      64-column window with 0.17 GB free, and stays on the device: 422 s, prompt 77.89 tok/s, decode 28.30 tok/s
      (load 11 to 14). Its output is byte for byte the absorbed form's.
    - When the device fails mid-run, a line after the closing speeds says the run finished on the CPU and that
      the speeds are the CPU's. Before, the only notice came before the first tile, and a harness that keeps only
      the end of stderr lost it.
    - An explicit `--gpu-layers` is still honoured past the budget. `RUNNER_GPU_FALLBACK=fail` still ends such a
      run instead of finishing it on the CPU.
  - **Not changed here:** the absorbed prefill (114.7 against naive's 191.7 tok/s at 4,096; R3.32 above). Decode still runs without a
    CUDA graph for deepseek2 (the shared-expert path), in both forms.

- **CUDA runs `qwen35moe` (R4.27 A2): Qwen3.6-35B-A3B's Q4_K_M row gains its CUDA cell.** The by-name hold in
  `cuda_admit` is gone. The device path is a composition that already existed: dense qwen35's trunk, the routed MoE
  kernels and the gated shared expert (`tile_shexp`).
  - **The gate:** `make test-cuda-qwen35moe`, a `cuda-gate.sh` step, holds the qwen35moe toys and the gated shared
    expert to the CPU's logits at 1e-5 of the range, with free and pinned routing, on every expert route. It also
    checks speculative identity and the host and split placements. It passed on its first run, and it catches four
    declared mutants: the shared expert's gate dropped, the shared expert skipped, the wrong DeltaNet gate, and a
    kernel that adds without the sigmoid.
  - **The real file**, on a CUDA MIG slice (1g.24gb, sm_120): all 40 blocks on the device, gpu-identity 3.6e-6 of the
    logit range with routing pinned (limit 1e-3), and tier-smoke output byte-identical to the CPU's.
    `compat_matrix`'s cpu_cuda check is new on the row and reads 8 of 9 exact, with one margin-qualified near tie.
  - **Not claimed:** fidelity on CUDA against the float32 reference (the row's KLD reads are the CPU's), speed, and the
    Windows CUDA host's cells (not run: no CUDA consumer host). The three upcoming qwen35moe rows still need their
    own gates. Record: `docs/compat-reports/qwen35moe-cuda-2026-11-05/`.

- **CI: the macOS suite runs daily and on dispatch, not on every push.** GitHub's hosted
  macOS arm64 pool is capacity-limited and cancelled queued jobs often enough to keep
  main red for hours on 2026-11-04 (28 cancellations against 4 real failures on main
  over two weeks). The pull-request `macos` job keeps the Metal gates and now also
  runs the suite's Metal pytest files, which is where the four real failures were.
  The Windows suite and every Linux job are unchanged.

- **DeepSeek-V2-Lite-Chat joins the validated roster at Tier 2 (R4.4.5 step d), with two of mradermacher's static
  files: the Q8_0, the fidelity file, and the Q6_K, the smallest to pass the fidelity bar.**
  - **The reads:** against the publisher's BF16 checkpoint run in float32 through its own `modeling_deepseek.py`
    (300 positions), in the absorbed form, the default.
    - The Q8_0 reads 0.0094 mean KLD and 100% margin-qualified top-1 on the CPU, and 0.0096 and 100% on CUDA.
    - The Q6_K (14.07 GB, a 16 GB card's fit) reads 0.0293 and 98.61%, and 0.0296 and 98.61%.
    - The Q5_K_M (0.0704, 96.76%) and the Q4_K_M (0.188, 90.28%) miss the bar (0.05, 97%) and get no row.
  - **The llama.cpp column:** llama.cpp 73a43d1 reads every file further from the reference. On the Q6_K it misses
    the margin half (0.0466, 96.76%). The multi-head latent attention form is not why: in llama.cpp's own naive form
    Runner reads 0.0294 and 98.61%, and is still the closer (p 2.4e-18).
  - **The other gates:** gpu-identity's pinned arm reads 1.85e-5 and 1.94e-5 of the logit range (limit 1e-3). The
    tokenizer differential and the template's 16 cases are identical. The `deepseek2` entry leaves
    `ARCH_GATE_EXEMPTIONS`. Record: `docs/compat-reports/deepseek-v2-lite-chat-2026-11-04/`.

## v1.13.0 - 2026-11-04

- **`GET /v1/models` says the context the server runs at.** Each entry
  carries `context_window`: the resident model's context, else the
  configured `-c`; absent only on a registry that has loaded nothing yet
  and was given no `-c`. The list carried only `id`, `object` and
  `owned_by`, so a client that plans its prompts had to guess: the Dojo
  pi extension guessed 32,768, compacted itself to a standstill against a
  262k server and overran a 16k one. The conformance fixture and the
  registry smoke carry the field.

- **CUDA: `RUNNER_MOE_HOT`, a file of hot experts kept on the device for
  `--cpu-moe` host layers; 1.52x warm decode on Mellum 2.1 Q8_0 on an RTX 3070
  (R3.30).** Corrected 2026-11-06: this entry first read 1.96x, a
  fresh-process number. Limits first:
  - It is opt-in and measured on one file on one card.
  - The hot file comes from a routing trace (`RUNNER_MOE_TRACE`), so it
    fits the text the trace saw.
  - v1 covers the plain top-k SiLU expert FFN only. Shared experts, expert
    biases or scales, gemma-4's dual branch and hyper-connections are
    refused at load, as is a malformed file or the knob without
    `--cpu-moe`.
  - The first request in a process is slower than the warm figure: 26 to 33
    tok/s against 40.69.

  A listed layer runs mixed. The device norms and routes, and runs the
  listed experts with the fused path's kernels on a bank of their slices.
  At the same time the host runs the rest with the CPU path's own expert
  function. The device then sums the slots in the router's order.

  Measured on Mellum2.1-12B-A2.5B-Thinking Q8_0 with 768 slots (5.07 GB),
  chosen by frequency from six traced prompts. On a prompt the trace never
  saw, warm decode in one long-lived process reads 40.69 against
  `--cpu-moe auto`'s 26.75 tok/s (medians of three interleaved rounds), with
  a hit share of 0.716 to 0.735. Step 1's model gives 1.53x at that prompt's
  share, so the measurement agrees with it. Its 1.66x assumed a share of
  0.785, which this prompt does not reach.

  The 1.96x first published here is a fresh-process reading, 27.82 against
  14.19 tok/s, and does not measure the placement alone: going from that
  reading to warm, `auto` gains 1.89x and `hot` 1.46x. A first request pays
  for paging the mapped file. Why the two placements paid different amounts
  is an inference from page-cache state, not an isolated measurement.

  `RUNNER_MOE_HOT_PROF=1` prints where each mixed layer's time goes.

  The identity gates (`tests/test_moe_hot.py`):
  - A layer with every expert listed gives `--cpu-moe 0`'s bytes.
  - A mixed layer's sum is neither placement's bytes. It is the same bytes
    run to run, and within 1e-7 relative perplexity of the all-host
    placement.
  - The host terms are the CPU path's own by construction, not by a
    separate byte test.

  The route record gains `moe_hot`. Report:
  `docs/compat-reports/r3.30-moe-hot-placement-2026-11-04`.

- **deepseek2 runs on CUDA in the absorbed multi-head latent attention, its default (R4.4.5 step c2).**
  - The cache holds one 576-wide head per token and layer, as on the CPU. The naive form (step c1, below) stays
    behind `RUNNER_MLA_NAIVE=1` as the oracle.
  - Three kernels:
    - `k_mla_q_absorb` builds each head's Q as [q_pe | k_bᵀ q_nope] from the layer's `attn_kv_b`, dequantized at
      load (226 MB on V2-Lite, charged in the VRAM plan);
    - `k_mla_kv_absorb` writes the one [k_pe | latent] row as both K and V;
    - `k_mla_v_absorb` takes each head's output latent through its v-rows before `attn_output`.
  - The 576-wide head runs on the plain attention kernels. The tiled and tensor-core prefill stop at 512 and 128.
  - **Measured on the toy:** `test-deepseek2`'s CUDA arm is 4.0e-5 from the plain-Python reference and 9.5e-7
    from the CPU. gpu-identity reads 2.4e-7 against a limit of 1e-5.
  - **Measured on DeepSeek-V2-Lite-Chat Q8_0, CPU against CUDA (gpu-identity):**
    - free routing reads 4.8e-4 of the logit range (limit 2e-3), with 7 of 14,820 expert slots differing (ties);
    - pinned routing reads 1.9e-5 (limit 1e-3).
  - **The cost:** scoring the 8,719-token gold corpus on the prefill route (`RUNNER_SCORE_CHUNKED=1`) on the CUDA
    MIG slice takes 191 s absorbed against 146 s naive, at a host load average of 17 to 30. On the CPU the absorbed
    form takes 798 s.
  - **Against the publisher's float32 `modeling_deepseek.py`,** CUDA's absorbed form against the CPU's on the
    prefill route, by the routes' rule:
    - at positions 4000-5999 (1,999 positions), the read declared for it: mean KLD ratio 0.9993, Wilcoxon p 0.11,
      McNemar 1/0;
    - on the 300-position house window it read 1.018, over the rule's 1.01, with the other two tests passing.
      Both reads are kept.

- **deepseek2 runs on CUDA in the naive multi-head latent attention (R4.4.5 step c1), with `RUNNER_MLA_NAIVE=1`.**
  - Three layout kernels, `k_mla_q`, `k_mla_kv` and `k_mla_pack_v`, put Q and K as [pe | nope] and V as [v | 0],
    and pack the value width before `attn_output`. They are copies only.
  - The latent's projections, its norm, the rope, the cache and the 192-wide attention run on existing kernels.
  - Still on the CPU, with a reason: the q-lora pair (`attn_q_a`: DeepSeek-V2 and V3, not V2-Lite), refused by
    name.
  - The multi-sequence microbatch declines deepseek2, as every MoE model: sequences decode one at a time on the
    device.
  - **Measured on the toy:** `test-deepseek2`'s CUDA arm is 4.0e-5 from the plain-Python reference and 4.8e-7 from
    the CPU. gpu-identity reads 9.8e-7 against a limit of 1e-5.
  - **Measured on DeepSeek-V2-Lite-Chat Q8_0, CPU against CUDA (gpu-identity):**
    - free routing reads 4.5e-4 of the logit range (limit 2e-3), with 11 of 14,820 expert slots differing (ties);
    - pinned routing reads 1.9e-5 (limit 1e-3).
  - Decode runs plain launches. The shared-expert path fails graph capture, as the gated shape (`shexpg`) already
    did before this change.

- **Qwen3.8-27B GSQ-RCO IQ3_S recovered moves to Tier 2: against Qwen's
  float32 reference it reads 0.41 mean KLD, 8x the bar (R4.32).** In the
  house window the published file reads 0.4119 mean KLD and 85.04%
  margin-qualified top-1; at positions 4000-5999 it reads 0.4084 / 86.12%.
  ISTA-DASLab's unmodified source reads 0.5616 / 82.48% and 0.4718 /
  86.36%. Both predict the corpus better than the parent (perplexity 21.54
  and 53.48 against 73.29), so GSQ-RCO is a learned derivative, not a
  faithful quantization. The scale recovery moved the file toward the
  parent. The row's earlier 0.0450 / 97.80% was measured against our BF16
  GGUF on 500 short Wikitext-2 prefixes, not against the publisher's
  float32 model; it stays beneath, labelled. Owner decision 2026-11-04:
  the row is maintained on report, stays published under a written
  exception, and keeps its records as dated evidence. The Flash-Next
  sibling's row gains the limit sentence; its own reference read is
  pending. Report: `docs/compat-reports/r4.32-qwen38-iq3s-reference-2026-11-04`.

- **`test-gpu-identity` judges a MoE file by its pinned-routing arm (R1.25).**
  With `RUNNER_CUDA_ATTN_TC_WIDE=1`, Qwen3.8-Flash-Next failed the free-routing
  arm at 2.41e-3 of the logit range against 2e-3. A dump of every device
  attention call found the wide-head kernel within 1.7e-6 of a float64
  reference over its own inputs, as close as the tile kernel. The device's
  router had chosen another expert at 3 of 45,600 slots, near-ties tipped by
  rounding, and with the CPU's choices pinned the run reads 4.42e-6. The free
  arm is now reported and does not fail by itself. The gate fails instead
  when more than 1% of slots tip: a Metal router with its bias dropped tips
  20 to 40% of them, which pinning alone would have passed. A G = 12 fixture
  (24 query heads on 2 KV heads, `make-test-model.py --heads`) joins
  `test-cuda-attn-wide`. No kernel changes.

- **CUDA runs the ungated (DeepSeek-style) shared expert on the device (R4.4.5 step c0b).** Before this, a MoE
  whose shared expert has no scalar gate sent the whole model to the CPU on CUDA unless `--cpu-moe` kept the banks
  on the host. `tile_shexp` now adds such a shared expert's output without the sigmoid.
  - Granite 4 hybrid keeps its banks on the host by name, because its CUDA cells were measured that way. A relu2 or
    gate-less shared expert keeps its refusal.
  - `make test` adds gpu-identity on the `shexp` fixture: zero routed experts, with the dense FFN as the shared
    expert. Its worst difference is 2.7e-7 against a limit of 1e-5, and on the device it scores bit for bit as the
    dense oracle does.
  - The gated shape (`shexpg`) and every CUDA MoE byte gate read the same before and after.

- **Metal Q4_K decode: the fast kernel unpacks its scales without a branch,
  1.18x on Qwen3-4B Q4_K_M with the same bits (R3.28.5).** Q4_K's 6-bit
  scales unpack one way for sub-blocks 0 to 3 and another for 4 to 7, and
  `k_mvg_q4_K`'s lanes sit on both sides within a simdgroup, so every lane
  paid both paths. Now three 16-bit loads at fixed offsets and a select
  give the same integers: the output is bitwise unchanged. On an Apple M1,
  Q4_K at Qwen3-4B's 2560-wide inputs reads 47.9 GB/s against 38.2, and
  decode over R3.28.3 is 17.59 against 14.92 tok/s on Qwen3-4B, 1.15x on
  Llama-3.2-3B, 1.13x on Llama-3.2-1B, 1.02x on K2-Horizon-1B (whose
  1536-wide bulk runs the identity kernel).
- **Metal Q6_K decode: the narrow-slice kernel too, 1.20x more on
  Qwen3-4B Q4_K_M (R3.28.3).** A Q4_K_M file keeps its LM head, attn_v and
  half its ffn_down at Q6_K, which decoded at about 27 GB/s on an Apple M1.
  Q6_K inputs at least 1536 wide now run `k_mvg_q6_K`, R3.28.2's shape for
  Q6_K, at 51 to 55 GB/s: decode over the R3.28.2 build, Qwen3-4B 15.08
  against 12.56 tok/s, Llama-3.2-1B 1.36x, Llama-3.2-3B 1.23x,
  K2-Horizon-1B 1.24x. Unlike `k_mv2_q6_K`, whose bits are the identity
  kernel's, it is a tolerance route: `test-mv-tol` 0/64 flips on Qwen3-4B,
  and its float32-reference row is in the PR. `RUNNER_METAL_MVG=0` restores
  both previous kernels. The route detail says
  `mv=mvg-q4_K>=2048+q6_K>=1536`.
- **Mellum2.1-12B-A2.5B-Thinking gains a Tier 2 row for bartowski's Q5_K_S
  (8.96 GB), the smallest Mellum 2.1 file measured to pass the bar.** Against
  the publisher's BF16 parent in float32 it reads 0.0289 mean KLD and 98.33%
  margin-qualified top-1 (plain top-1 93.0%), where the publisher's Q4_K_M
  reads 0.1172 / 92.89% and Runner's own 9.38 GB selective-precision attempt
  0.0983 / 92.89%. Four published Q5-band files were scored; both with
  experts at Q5_K pass, both with experts at Q4_K miss. Owner decision
  2026-11-04; a third party's file, pinned by sha256 and repository revision.
  Report: `docs/compat-reports/mellum2.1-q5-band-2026-11-04`.


- **CUDA's MoE router can leave the selected weights as the softmax gave them (R4.4.5 step c0).** `k_moe_route`
  and its replay twin take a renormalise flag, which is the file's `expert_weights_norm`. The eager path's host
  routers read the same field. Every family that renormalises today keeps the flag on, with the same bytes:
  - the CUDA MoE byte gates read the same before and after, and so do the scores of the MoE fixtures;
  - in the PTX, only `k_moe_route` and `k_moe_route_replay` changed, of 495 kernels.

  A softmax router with `expert_weights_norm` false no longer sends the model to the CPU on CUDA. deepseek2 is
  still refused on CUDA by name until its attention lands. Metal's router has no such flag and keeps the
  refusal. `make test` gains CPU-against-device runs on the shared-router pair `rsoft` and `rsoftnn` and on
  `gnonorm` (worst 1.9e-7 and 2.7e-7, limit 1e-5). `test-moe-router` checks that the pair differs on the host
  (0.041).

- **DeepSeek-V2 (`deepseek2`) runs on the CPU (R4.4.5 step b).** These are the limits for now:
  - The GPU backends run it on the CPU with a reason, except CUDA's naive form (step c1, above).
  - The absorbed multi-head latent attention by default: the cache holds one 576-wide head a token a layer
    ([k_pe | normed latent], read by every query head; 1,152 values with the K and V rows against the naive form's
    6,144 on V2-Lite). `RUNNER_MLA_NAIVE=1` keeps the naive form (16 heads of 192), the identity gate's oracle.
  - The legacy unsplit `attn_kv_b` only; the split `attn_k_b`/`attn_v_b` layout is refused.
  - No LoRA.

  Against the publisher's float32 code (`modeling_deepseek.py`, `--trust-remote-code`), DeepSeek-V2-Lite-Chat Q8_0
  reads mean KLD 0.0100 and margin-qualified top-1 100% over the house window. llama.cpp reads 0.0155 / 99.54% on the
  same file, and Runner is the closer (Wilcoxon p 9e-15). That read is the naive form. Against the same reference at
  positions 4000-5999 of the gold corpus, the absorbed form is not distinguishable from it: mean KLD 0.01286 against
  0.01285 (1.001x), Wilcoxon p 0.095, McNemar p 1.0, margin-qualified top-1 99.48% for both. The rest is the
  publisher's:
  - the softmax scale mscale² / sqrt(key_length);
  - softmax routing without renormalisation;
  - the `deepseek-llm` pre-tokenizer (`test-tokenizer-classes`; 0 of 721 corpus segments and 0 of 99,442 vocabulary
    entries differ from the publisher's tokenizer);
  - the `deepseek2` chat template, conformant with 16 of 16 cases token-identical.

- **Metal Q4_K decode: a faster fast kernel, 1.19x on Qwen3-4B and
  Llama-3.2-3B Q4_K_M (R3.28.2).** The Q4_K inputs the fast route takes (at
  least 2048 wide on dense models) run `k_mvg_q4_K`: eight lanes share a
  superblock and a lane's 32 activations serve four rows, where
  `k_mvf_q4_K` gave a lane 64 activations for one quarter of two rows. On
  an Apple M1, decode: Qwen3-4B 12.59 against 10.61 tok/s, Llama-3.2-3B
  17.09 against 14.34, Llama-3.2-1B 1.08x, K2-Horizon-1B 1.02x. A
  tolerance route like the one it replaces: `test-mv-tol` 0/64 flips on
  Qwen3-4B, and its float32-reference row (mean KL 0.9999x of the old
  kernel's) is in the PR. A decode microbatch's columns each run the
  one-column arithmetic, so they keep the solo step's bits.
  `RUNNER_METAL_MVG=0` keeps `k_mvf_q4_K`. The route detail says
  `mv=mvg-q4_K>=2048`.

- **CUDA: the wide-head tensor-core prefill attention is on by default for
  qwen35 at head width 256 (Qwen3.5, 3.6 and 3.8) (R3.6.3.2).** On
  Qwen3.8-27B (GSQ-RCO IQ3_S, a CUDA MIG slice), 16K prefill reads 1.82x
  (329.6 against 181.1 tok/s) and 4K 1.23x. Decode is unchanged. The D1
  rule passes: mean KL 0.9998x the tile's, Wilcoxon p 0.82, McNemar 0/0
  over 2,000 positions. gpu-identity is ok on both settings. The default
  keys on the measured width, and `RUNNER_CUDA_ATTN_TC_WIDE=0` keeps the
  tile. Not yet measured: Metal and the RTX 3070 at these sizes. Report:
  `docs/compat-reports/r3.6.3.1-cuda-attn-tc-wide-qwen35-2026-11-04`.
  The Flash-Next sibling (qwen4exp) stays on the tile: on the same slice,
  with 26 of its 48 layers on the CPU, its 4K prefill reads 0.992x, and
  16K and D1 were not run. With routing pinned, gpu-identity reads
  4.42e-6 (R1.25). Report:
  `docs/compat-reports/r3.6.3.1-cuda-attn-tc-wide-qwen4exp-2026-11-04`.

- **The CUDA int8 prefill route (`RUNNER_CUDA_I8=1`) stays opt-in for every
  type (R3.14.1).** Against the publisher's float32 models, Q8_0 (Qwen3-0.6B)
  reads 1.51x the default route's mean KL. Q4_K with Q6_K (Qwen3-4B Q4_K_M)
  reads 1.008x, and is worse on the paired Wilcoxon (p 0.037). Both miss the
  routes' rule. Report: `docs/compat-reports/r3.14-cuda-int8-prefill-2026-11-03`.

- **Qwen3.6-27B joins the validated roster at Tier 2 on ggml-org's
  conversions (no publisher GGUF exists), and the Q4_K_M fails the fidelity
  bar.** Against Qwen's BF16 checkpoint in float32 at use (300 positions,
  CPU): the Q4_K_M reads 0.129 mean KLD and 95.9% margin-qualified top-1 on
  Runner, 0.154 and 93.8% on llama.cpp 73a43d1, against a bar of 0.05 and
  97%, and the gap grows with depth; the file itself is the distance (0.101
  top-20 KL against Runner's own Q8_0). The Q8_0 passes on Runner (0.0273 and
  99.59%; one reference near-tie carries most of the mean) and is the row's
  fidelity file with a CPU cell; llama.cpp reads 0.0626 on it, above the bar.
  Tokenizer differential 0 of 247,091 entries, template byte-identical to
  Qwen's with 23 of 23 conformance cases, tool gate A and B pass and C passes
  buffered. Record: `docs/compat-reports/qwen3.6-27b-2026-11-04`.

- **On CUDA with every layer on the device, `--draft lookup` now drafts 7
  tokens a round by default and `--draft mtp` 2; every other source,
  backend and partial offload keeps 4 (R3.3.7).** On an
  RTX 3070, lookup on an in-context edit reads 2.86x plain at 7 against
  2.43x at 4. Qwen3.5-4B's NextN head reads 1.13x at 2 on code and tool
  calls, against 1.01x and 1.18x at 4; on prose it stays a loss (0.88x at
  2). An adaptive width that followed each turn's acceptance was measured
  first and stopped by its kill read: 0.97x of the best fixed width, where
  it needed 1.05x. An explicit `--draft-k` is unchanged. Report:
  `docs/compat-reports/r3.3.7-draft-width-defaults-2026-11-03`.

- **`RUNNER_CPU_I8K=1`: an opt-in int8 decode route for Q4_K and Q6_K on
  AVX2 CPUs, off by default because it fails the fidelity bar (R3.1.4).** On
  a 4-core i7-7700K, Q4_K_M decode reads 1.23 to 1.39x the f32 route, 0.85
  to 0.96x of llama.cpp. Against Qwen's float32 models its mean KL is 1.09x
  the f32 route's on Qwen3-0.6B and 1.17x on Qwen3-1.7B (worse on the paired
  test, p 9e-32 and 3e-49). The small-core gap to llama.cpp is that int8
  rounding, which the default does not pay. `RUNNER_CPU_PROF=1` prints where
  a CPU decode step goes. The route record's `cpu_act` names the route, and
  `--score`'s `score_route` now carries `cpu_act`. Report:
  `docs/compat-reports/r3.1.4-cpu-small-core-decode-2026-11-04`.

- **`--quant-error` costs a row its type cannot describe at the type the
  rewrite writes instead.** A tensor whose rows the asked type's block does
  not divide (a MoE expert width of 896 under `q4_k`) read `null` in the
  report, so `runner derive --target-size --low q4_k` refused the plan
  ("has no q4_k entry") where `--rewrite --quant q4_k` of the same parent
  writes the tensor at `q5_0` through the width fallback. The report now
  costs such a row at that fallback type and names it in `written_as`; a
  plan built from the report predicts the file the rewrite makes, and derive
  plans every MoE whose expert width is not a multiple of 256. Found by a
  derive run on the lab box.

- **Nemotron 3.5 Lightning-30B-A3B joins the validated roster at Tier 2 (the
  publisher's Q4_0; the Q8_0 is the fidelity file).** Against NVIDIA's BF16
  checkpoint in float32 at use, at the model's declared time-step limit: Q4_0
  0.0476 mean KLD and 97.62% margin-qualified top-1, Q8_0 0.0146 and 99.05%,
  the BF16 GGUF 0.0055 and 100% (300 positions, CPU); llama.cpp 73a43d1 reads
  0.0499 and 0.0173 on the same files, and Runner is the closer by per-position
  KLD on both. Every number is from the build with the sigmoid router (#575).
  Two corrections to the reference are recorded: transformers 5.14.1's naive
  Mamba-2 scan is wrong across chunks (5.16.1 is the reference), and the 5.16.1
  mixer clamps dt at the initialisation floor rather than the config's declared
  limit (0.246 against 0.0055 on the BF16 file; the declared limit predicts the
  corpus better). CPU only: the router has no device kernel. The three
  `qwen35moe` Upcoming rows no longer claim the architecture does not load.
  Record: `docs/compat-reports/nemotron-3.5-lightning-30b-a3b-2026-11-03`.

- **Metal: the fast Q4_K decode matvec is the default only for inputs at
  least 2048 wide (R3.28.1).** On 1536-wide inputs it was 15% slower than
  the identity kernel (K2-Horizon-1B Q4_K_M: 11.11 against 9.62 ms of Q4_K
  time a token on an Apple M1), while it won at every width from 2048 to
  8192 on the Llama-3.2-1B/3B Q4_K_M files it was promoted on. Narrower Q4_K
  inputs now keep the identity kernel, so K2-Horizon-1B Q4_K_M decodes
  1.061x faster (39.7 against 37.5 tok/s). The Llama files are unchanged:
  their `--score` output is byte-identical to before, decode 0.997x and
  1.022x, inside the run-to-run spread. Measured on one laptop, with one
  file for the narrow case; widths between 1536 and 2048 were not measured
  and take the exact kernel. The route detail says `mv=fast-q4_K>=2048`.

- **Granite-4.2-30B joins the validated roster at Tier 2, and its publisher's
  Q4_K_M fails the fidelity bar.** Against IBM's BF16 checkpoint in float32
  at use (300 positions, CPU): the Q4_K_M reads 0.139 mean KLD and 93.9%
  margin-qualified top-1 on Runner, 0.151 and 92.5% on llama.cpp 73a43d1,
  where the bar is 0.05 and 97%; the file itself is the distance (0.111
  top-20 KL against Runner's own Q8_0). IBM's Q8_0 passes on both engines
  (Runner 0.0041 and 99.56%, llama.cpp 0.0241 and 99.12%) and is the row's
  fidelity file, with a CPU cell on the Linux CUDA host (31.1 GB, more than a
  24 GB device holds). Tokenizer differential 0 of 99,474 entries, template
  byte-identical to the publisher's with 24 of 24 conformance cases, tool gate
  A and B pass and C passes buffered (streamed, the run spent its reasoning
  budget before any call). Record:
  `docs/compat-reports/granite-4.2-30b-2026-11-04`.

- **Nemotron 3.5 Lightning (`nemotron_h_moe`) routed its experts with the wrong
  function; fixed. Every nemotron_h_moe file has given wrong output since
  v0.2.0.** The publisher's router is a sigmoid; the published GGUFs carry no
  `expert_gating_func` key, and the loader read the missing key as a softmax.
  On the real Lightning-30B Q8_0 against llama.cpp's logits over the same
  1,109 positions: perplexity 18.31 before, 11.83 now (llama.cpp 11.73), top-1
  agreement 63.2% before, 95.8% now. A file that declares the key keeps it.
  Requantize nothing; reload the file.

- **`RUNNER_DEBUG_TIME` reports the attention core inside the attention
  stage.** A new `attn core` line times only the scores, softmax and values
  pass, without the projections. Timing only; output unchanged.

- **Metal prefill attention takes 512-wide heads on the tile, byte-identical,
  by default for gemma-4's E-series (R3.6.3.2).** gemma-4's 512-wide global
  layers ran the one-column kernel over the whole history, 66% of an 8K
  Nemotron 3.5 Bolt E4B prefill on the 8 GB laptop. They now take
  `k_attn_tile`, the kernel 256-wide heads already used, with `k_attn`'s
  arithmetic in `k_attn`'s order, so the output is the same bytes: one
  global layer's attention at 8K ran in 3.4 s against 25.0 s, and the 8K
  prefill's GPU time went from 274 s to 117-123 s (about 2.3x; 4K: 1.43x in
  tok/s). Decode is unchanged. Measured only on the 8 GB laptop and only to
  8K: a 16K prefill of this file does not fit that laptop without swap. On
  by default for gemma4 with per-layer embeddings, the family CUDA's wide
  kernel defaults to; `RUNNER_METAL_ATTN_TILE_WIDE=0` keeps the one-column
  kernel for heads wider than 256, `=1` takes the tile on any model. The
  route detail says `attn_wide=on`.
- **CUDA prefill attention for 256- to 512-wide heads runs on the tensor
  cores, by default for gemma-4's E-series (R3.6.3.1).** gemma-4's 512-wide
  global layers took the tile's 8-row kernel on the CUDA cores, 79% of a
  32K prefill on an RTX 3070. `k_attn_tcw` takes them, and the 256-wide
  sliding layers, with `k_attn_tc`'s operands: one global layer at about
  31K in 55 ms against 352. Nemotron 3.5 Bolt E4B prefill: +8% to +19% at
  512 tokens, +30% to +40% at 4K, 2.0x at 16K, 2.6x at 32K; decode and the
  greedy text unchanged. On by default for gemma4 with per-layer embeddings
  (owner decision), its float32-reference row on Bolt E4B not
  distinguishable from the tile's (mean KL 0.9965x, Wilcoxon p 0.188);
  `RUNNER_CUDA_ATTN_TC_WIDE=0` keeps the tile. fp16 caches
  only; a layer with sinks (gpt-oss, flint) keeps the tile. The route
  detail says `attn_wide=on`. Report:
  `docs/compat-reports/r3.6.3.1-cuda-attn-tc-wide-2026-11-03`.
- **CUDA decode attention for eight query heads per KV head (R3.29.1).**
  With eight heads in a block, the grouped decode kernel read each V pair
  once per head and each probability alone, and was bound by shared-memory
  work. A thread now reads its V pair once for all its heads and the
  probabilities four keys at a time, in the same order: the scores are the
  same bytes. On an RTX 3070 at 16K, decode against the previous build:
  1.18x on Qwen2.5-3B (0.66x to 0.78x of llama.cpp b11748), 1.08x on
  Qwen2.5-7B, 1.03x to 1.04x on Qwen3-4B and Llama-3.2-3B; 1.00x to 1.01x
  at 512. Report: `docs/compat-reports/r3.29.1-cuda-decode-gqa8-2026-11-03`.

- **`RUNNER_SPEC_PROF=1` prints its profile line on a schema-constrained run too.** The
  speculative walk left through three early exits when a constrained document
  completed (a close before a token's forward, mid-round, at a plain token);
  they printed the round summary but not the profile. The MANUAL's
  `--draft-k` row now states the range, 1 to 15 (a round verifies the drafts
  plus the correction, at most 16 rows).


- **A Metal layer split no longer refuses a file stored in name order or with
  its output norm last.** A split wraps a prefix of the file, and it refused
  layers stored out of block order and any non-layer tensor after them; Qwen's
  Qwen2.5-1.5B-Instruct Q8_0 does both (blk.0, blk.1, blk.10 to blk.19, blk.2,
  ..., then `output_norm.weight`), so `--gpu N` on it ran wholly on the CPU.
  The wrap now reaches the farthest tensor of the device's layers whatever
  their order, and tensors a split never reads from the device (the head, the
  embedding, gemma-4 E-series' per-layer tables) may follow the layers; any
  other tensor there still refuses the split, and the message names it.


- **A session resume or a shared prefix is no longer refused when the model's
  path is spelled differently.** The engine's model key hashed the `-m` path
  as typed, so the same file loaded as `./models/m.gguf` and as its absolute
  path had two keys: a session image written under one spelling was refused
  under the other, and two slots did not share prefix-cache entries. The key
  now names the file (its stat identity and content samples, or its resolved
  path where stat cannot tell); a file replaced in place still changes it.
  **What changes for callers:** the key version moves to v3, so prefix caches
  and session images saved by an earlier build are refused once (the refusal
  says so). A refusal that remains now names what
  differs, with both values and the flag that resumes it ("context 256 in the
  image, 128 here: resume with -c 256").

- **CUDA decode attention reads the cache once (R3.29).** The grouped decode
  kernel read K twice, a pass for the softmax maximum and then K with V; it
  now makes one pass with a running maximum, stages K and V as 16-byte
  chunks prefetched into registers, and fits three blocks an SM. On an RTX
  3070, decode against the previous build: 1.00x to 1.02x at 512 tokens,
  1.24x to 1.38x at 16K and 1.37x to 1.55x at 32K across Llama-3.2-3B,
  Qwen2.5-3B, Qwen3-4B and Qwen2.5-7B. It is still 0.66x (Qwen2.5-3B) to
  0.86x (Llama-3.2-3B) of llama.cpp b11748 at 16K. The order of the sums
  changed: the same bytes run to run for a geometry, and its
  float32-reference row is not distinguishable from the two-pass kernel's
  (Qwen3-0.6B, mean KL 1.0006x, Wilcoxon p 0.890). Report:
  `docs/compat-reports/r3.29-cuda-decode-attention-2026-11-03`.

- **A recurrent draft model no longer refeeds its whole context on every
  rejected draft.** A draft whose layers fold state (LFM2, Gated DeltaNet)
  went back to position 0 on each rejection, so its catch-up refed the whole
  context every round: an LFM2.5-350M draft for LFM2.5-1.2B on a four-core
  CPU ran at 0.13x of plain decoding on prose (113 rounds at about 526 ms of
  draft work each). Each round now snapshots the draft's fold after its
  catch-up and a rejection restores it, so a round feeds the draft at most
  `--draft-k` + 1 tokens; output is unchanged. CUDA rolls a fold back by one
  forward only, so a CUDA-resident recurrent draft keeps the old refeed. The
  spec line on stderr gains `draft catch-up N`.

- **`RUNNER_CUDA_I8=1` runs CUDA prefill on int8 tensor cores (opt-in,
  compute capability 8.0+, Q8_0, Q4_K and Q6_K).** The activations are
  quantized per 32-element block, and the weights' own integer quants go to
  `mma.sync` unconverted. It is off by default: `test-tc-tol` fails on
  Qwen3-0.6B Q8_0, whose greedy tokens diverge from the scalar route at a
  near-tie, although no file tested flips a top-1 token in the gate's 64
  teacher-forced positions. On an RTX 3070 the GEMM time is 1.66x less than
  the fp16 route's on Qwen3-1.7B Q8_0 and 1.18x less on Llama-3.2-3B Q4_K_M,
  and prefill gains 8% to 36% across four files, with decode unchanged. The
  read against the publisher's float32 model did not run (stopped for low
  memory on the 16 GB host). The route detail a receipt carries says `i8=on`
  or `i8=off`. Report: `docs/compat-reports/r3.14-cuda-int8-prefill-2026-11-03`.

- **The sliding-window KV ring is on by default where the flat cache does
  not fit (`--kv-ring auto|on|off`), and rewind and the prefix cache work
  with it.** The cost first: under the ring a shared-prefix hit is lost
  when the cached prompt runs past the shared part by more than one batch
  plus one token, which the flat cache would serve; a saved prefix cache, an
  exported named context or a session image takes only a ring with no gap
  below its span; Metal's decode microbatch runs ring members one at a
  time. The auto rule fired wrongly on the first real file it met
  (gemma-4-E4B at 32k on an 8 GB RTX 3070, where the flat cache costs no
  layer): the device weight estimate counted E-series' host-only per-layer
  token table, and now leaves it out. That estimate also fed the VRAM
  registry's claim, the `-c 0 --reserve-vram` auto-fit and the KV-trade
  note, all too large on E-series files since 2026-08-01. Rewind and
  snapshots resume from what the ring still holds by one rule
  ([docs/kv-ring.md](docs/kv-ring.md)), with the ring's oldest held position
  tracked where KV is written; output is bit-identical to the flat cache
  through the server on the CPU, Metal and CUDA paths. Measured on the RTX
  3070 (gemma-4-E4B Q4_0, 4k to 32k, two interleaved rounds): the cache is
  2.2 to 3.2 times smaller (1879 to 579 MB at 32k) with the same output;
  speed is level, not better (prompt within 1.2% bar one flat-arm round at
  8k, decode within 1.2% at 8k to 32k; the 4k rows stopped after one
  token), because the flat cache costs that card no layer; and a repeated
  3,000-token system prompt hits the prefix cache on both arms (0.16 to
  0.17 s). On that card the flat cache
  fits at 32k, so auto leaves the ring off there. `RUNNER_KV_RING` still
  overrides the flag. **What changes for callers:** on a sliding-window
  model whose flat cache does not fit, the ring is now on without asking;
  `--kv-ring off` restores the flat cache. On CUDA, `-c 0 --reserve-vram`
  fits a larger context on a gemma-4 E-series file than before, because the
  weight charge drops by the per-layer token table (E4B: 5,155 to 2,843
  MB), and the VRAM registry claims that much less. `--info fit` is
  unchanged: it already left the table out.

- **A qwen3_xml call closed by the next call's opener stands, on an auto
  turn only, and says so.** Nemotron 3.5 Lightning at temperature 0 writes
  three `<tool_call>` openers, each with a complete function block, and one
  `</tool_call>` at the end; Runner refused the whole turn as
  `envelope_unmapped`. On a parse-only (auto) turn a call whose function block
  is complete now ends at the next opener, goes out when that opener arrives,
  and the turn reports `finish_detail: tool_call_implicit_close`. A last call
  with no closer, an attribute-spelled parameter (`<parameter pattern="...">`,
  the same model at its own sampling) and every grammar-framed turn stay
  faults. Prior art disagrees: vLLM's Python parser (v0.11.0) recovers these
  calls, its Rust parser and llama.cpp's require the closer, and llama.cpp
  constrains the turn after its first opener, which Runner's auto turn does
  not (measured 2026-09-14). The fixture is the model's own temperature-0
  bytes.

- **`test-gpu-identity` pins a MoE file's routing and bounds dense and
  pinned runs at 1e-3 of the logit range (was 2e-3).** A MoE file now runs
  on the device twice: with its own routing, bounded at 2e-3 as before, and
  with the CPU run's expert choices replayed, bounded at 1e-3. A top-8
  router picks another expert wherever two gates nearly tie, so free routing
  on Qwen3-30B-A3B read 1.46e-3 on CUDA; the pinned run measures the
  arithmetic alone. The gate prints how many expert slots the pin forced and how
  many differed from the device's own choice, and fails when the pin missed
  a routing. 1e-3 sits 2.5x over the worst dense real file measured (IQ1_S,
  4.0e-4) and 2.05x under the smallest real mistake (attention scale x1.05,
  2.05e-3).
- **`RUNNER_MOE_REPLAY` pins Metal's router too** (the batched and the
  per-column route), with the same counters as the CPU and CUDA routers.

- **Receipts name the model by base name and sha256, never by host path,
  and carry the route they ran (`xyntetik.runner.transcript.v2`).** A
  receipt is evidence a user may post, and v1 wrote the path the model was
  loaded from, which showed where it sat on the machine. A `--record` or
  `--transcript` file and every served receipt now name the model and the
  adapter as `{"name", "sha256"}`, with `"source": "hf:<owner>/<repo>@<rev>"`
  for a file fetched with `-hf` (the commit the Hub's listing named), and
  link a step's record by base name too. `profile.route` records the
  backend, `cpu_act` and `backend_detail`; `--verify` requires the same
  route on the same backend (`UNVERIFIABLE` naming both routes otherwise)
  and reports it on another (`"route"` in the verdict: `matched`,
  `other backend`, `not recorded`). Without `-m`, `--verify` loads the file
  the record names from the working directory; the sha256 is checked before
  the replay, and a mismatch is `UNVERIFIABLE` naming both files. v1
  receipts still verify with `-m`, and `--lineage`, bundles and packs read
  both versions. **What changes for callers:** the receipt JSON loses
  `model.path` and `adapter.path` (read `name`), and its schema_version is
  v2.

## v1.12.0 - 2026-11-03

- **`--quant q4_k` wrote corrupt tensors on rows that divide by 32 but not
  256 (since v0.5.7); fixed.** Such a row cannot take a 256-block K-quant,
  so the quantizer falls back to Q5_0, the 32-block type of the nearest bit
  budget, as llama.cpp does. There was no Q5_0 writer: the row's float
  bytes were written under a Q5_0 header. **Any file Runner wrote with
  `--quant q4_k` (through `--quantize`, `--rewrite`, `runner derive` or a
  type plan) from v0.5.7 on, from a model with such rows, is corrupt and
  must be requantized.** Such rows occur in SmolLM2-135M (576 wide),
  Qwen2.5-0.5B (896) and Kvist-14B (5,760), among others. To check a file:
  the quantize histogram lists `Q5_0` tensors (`--info fit` names the weight
  type), and the file scores NaN or garbage (SmolLM2-135M: NaN logits, no tokens). Q5_0 now
  has its writer, byte-identical to ggml's; a fallback is only ever a type
  the quantizer writes; and a row with no writer stops the quantizer
  instead of being copied. Files from llama.cpp, and Runner files at
  other types, are not affected.

- **Smaller fixes from the pre-1.12.0 sweep.** A `--quant` name the
  quantizer does not take (`Q4_K_M`, llama.cpp's mix name, or `q4_K`) is
  refused with the names it does take. `runner derive` whose rewrite fails
  leaves nothing beside OUT; it left the parent's score file. And the
  route-line wording for the two 1.12.0 opt-ins is corrected: the route line
  and the `--score` and `--bench-json` route records name them, receipts do
  not.

- **Six messages and edges the pre-1.12.0 sweep found.** A one-shot run
  whose `-n` does not fit in `-c` now ends with `[context full: -c N holds
  the prompt and K of the M tokens -n asked for; rerun with -c X or
  larger]` instead of stopping silently (the server already finished such a
  request with `length`, and the tests now pin it). A GGUF cut short in its
  metadata or tensor table says it is truncated, with the bytes it needs and
  the bytes it has, instead of `bad GGUF metadata value for ...`. `--verify`
  on a receipt a JSON tool re-serialized says so (the chain hash covers the
  runner's compact bytes) instead of `no chain in record`, which stays for a
  record that has none. `runner attest VERB --help` prints that verb's usage
  and exits 0. A value flag at the end of the line names itself (`error: -p
  needs a value`) before the usage. A failed `-hf` lookup removes the cache
  directory it created, never one that was there before. Each has a test
  that fails without it.

- **CUDA MoE routing traces record each expert's output norm.** The CUDA
  trace left the norms field empty, so a trace taken on the device could not
  be compared field by field with the CPU's. Every CUDA MoE path (fused,
  grouped, eager, by expert, and their gemma-4 forms) now writes the CPU's
  definition: the expert output's norm with the routing weight divided back
  out and the down bias added. `make test-cuda-moe-replay` compares every
  device record with the CPU's: experts exactly, gates within 1e-3 and norms
  within 2e-2 relative (measured spread: gates 5.2e-5, norms 4.0e-3 in the
  chunked mode). Tracing only; scores are unchanged. The real-file
  `test-gpu-identity` bound stays 2e-3: dense and IQ files read at most
  4.0e-4, but Qwen3-30B-A3B reads 1.06e-3 to 1.46e-3 because near-tie top-8
  routing choices flip between backends (21 of 1,872 on one prompt; 1.5e-3
  with the CPU's routing replayed). The audit report has the tables (R3.25).

- **CUDA decode applies the attention temperature past its first step.**
  Llama 4 and mistral3 files that declare the attention temperature
  (Devstral Small 2, Ministral 3, Magistral Small 1.2) decoded with a stale
  factor on CUDA when the whole model ran on the device. The decode graph is
  captured once and replayed, and the factor reached the kernel as a host
  argument, so every replay used the factor of the position it was captured
  at. A graph captured below the floor (llama 4: 8,192 positions; mistral3:
  the file's original context length) applied no temperature past it, and
  one captured above it kept that factor for later tokens, including those
  of a later, shorter request. Prefill, and decode with graphs off
  (`RUNNER_CUDA_GRAPH_OFF=1`), were right. The graph is now captured again
  when the factor moves, once per floor. In llama 4 since v0.1.5-alpha and
  mistral3 since 1.11.0. Found by the CUDA gate audit (R3.25), which also
  puts the fixture that shows it on the 1e-5 bound.

- **CPU prefill attention scales with threads again.** A prefill batch's
  attention ran one thread-pool pass per query row, so on many cores the
  dispatch, not the arithmetic, set the time, and more threads made it slower
  (3.7 s at 16 threads against 1.9 s at 4 for a 588-token prompt on a
  Threadripper, Qwen3-0.6B Q8_0). It now runs the whole batch in one pass over
  heads, each running every row exactly as before: outputs are byte-identical
  at any thread count, and nothing more is allocated. On that host, at 16
  threads, three interleaved rounds against the previous build read 0.87x to
  1.72x (medians 1.10x to 1.52x over SmolLM2-135M and Qwen3-0.6B, GCC and
  Clang builds); at 1 and 4 threads it is level. `RUNNER_ATTN_BATCH=0`
  restores the per-row passes. On Apple Silicon with an f16 cache, the
  attention's value sum also holds 16 channels in registers across the whole
  span instead of storing and reloading them at every position, with each
  channel's sum
  unchanged: on an Apple M1 a 3,497-token SmolLM2-135M prefill went from 106
  to 121 tok/s on one thread and from 234 to 334 on four, the scores
  byte-identical to the previous build (R3.27).

- **`--train-gpu` measured on a sparse-MoE model, and no faster there on
  a small device.** Qwen3-30B-A3B Q4_K_M trains whole on a 24 GB MIG slice
  (15.9 GB on the device), with losses within 1.6e-3 of the CPU trainer's
  over three steps. A step took 52 to 55 s against 53 s for the CPU trainer
  on 16 threads: the step is device-bound on many small expert products.
  The no-norm MoE fixture joins `make test`'s device-mode gradient gates.
  Record: `docs/compat-reports/train-gpu-2026-11-02-linux-x86_64-qwen3-30b-a3b.md`
  (R17.3.3).

- **Shared-expert MoE and qwen35moe on Metal.** Metal had no path for an
  always-on shared expert, so every MoE model with one (the Qwen2-MoE form)
  and `qwen35moe` (Qwen3.5/3.6-35B-A3B and the models built on them) ran on
  the CPU. The gated shared expert now runs on the device, composed from the
  dense FFN's kernels, a one-row router matvec and the per-column sigmoid
  scale, and `qwen35moe` follows. Checked on toy models only, to the CPU's
  logits at 1e-5 of range (`make test-metal-qwen35moe`, residue 5.9e-7 at
  most; a dropped sigmoid or a dropped add fails by 2.7e-3 or more): no
  `qwen35moe` file fits the 8 GB Mac it was built on, so no file row is
  measured on Metal. The gate-less squared-ReLU shared expert keeps the CPU,
  and CUDA still refuses `qwen35moe` (R4.27).

- **A PR-time check for POSIX calls the Windows build lacks.**
  `scripts/check-portability.py` runs in every PR's metadata check and fails
  on a call to a function the MinGW-w64 CRT does not declare (`setenv`,
  `unsetenv`, `realpath`, `getline`, `fork`, `mmap` and twelve more,
  each verified against the mingw-w64 headers) outside code the preprocessor
  keeps from Windows. The Windows suite runs on main only, so a bare `setenv`
  in a C test had passed every PR check and broken main (#553, fixed in
  #554). A line guarded some other way carries a `portability: ok` comment.


- **`RUNNER_CPU_I8` on a build with no int8 kernel is ignored, with a
  notice.** It used to switch the route on in name only: every matvec ran
  f32, while the route line and the `--score` and `--bench-json` route
  records said `cpu_act` `int8`, a route that never ran. That was so on the 1.11.0 macOS binary (see the entry on the
  macOS build above). `RUNNER_CPU_I8_PREFILL` already behaved this way.

- **The macOS build has the int8 dot path again.** Apple Silicon builds now
  target `-mcpu=apple-m1`, the floor of every Apple Silicon Mac, instead of
  `-march=native`. On a macOS virtual machine, which is where the release
  binaries are built, `-march=native` means generic armv8-a without the
  dot-product extension, so the 1.11.0 macOS binary was built without the
  int8 kernels: `RUNNER_CPU_I8` and `RUNNER_CPU_I8_PREFILL` fell back to the
  f32 route there without saying so. A local build on a Mac had them. CI and
  the release now check that the macOS binary takes the int8 route.

- **Local `$ref` and `$defs` in request schemas.** A `json_schema`
  response format or a tool's parameters may now reach nested definitions
  through local references, the way Pydantic's `model_json_schema()` and MCP
  tool definitions write them: `#/$defs/...`, `#/definitions/...` or any JSON
  pointer into the same schema is inlined at compile time and constrains
  exactly as its target. Until now every such schema was a 400 ("unsupported
  schema keyword '$defs'"). Refused by name: a reference outside the document,
  one that does not resolve, a recursive one, `$dynamicRef`, and a
  non-annotation keyword beside `$ref`. The prompt renders the tools as sent.
  A nested `anyOf` that cannot be dispatched is still refused, and its message
  now names `anyOf` rather than `oneOf` (R2.9.2).

- **Devstral Small 2 in the validated roster, with its tool-calling record.**
  unsloth's Q4_K_M and Q8_0 measured against Mistral AI's FP8 checkpoint
  dequantized exactly to float32 (every GGUF of the model requantizes that
  checkpoint, and the publisher serves it with static FP8 activations, so
  this is the reference arithmetic, not the publisher's serving arithmetic),
  300 positions: Q4_K_M 0.0223 mean KLD and 99.53% margin-qualified top-1,
  Q8_0 0.00126 and 100%; ggml-org's Q8_0 scores byte-identically to unsloth's.
  Agent torture on the Q4_K_M passes 100 of 100 cases (Tier 2, #551).

- **Agent torture v5: reasoning, then a native tool call.** A new case
  family, `reasoning_then_native_tool`, holds the thinking channel followed
  by a call in the family's native syntax: its tool carries no length,
  pattern or range constraint, so families whose function-XML cannot enforce
  those (Qwen3-Coder) are measured on the native path rather than the generic
  envelope. The default matrix is 126 cases (nine families of 14), and
  reports read `xyntetik.agent-torture.v5`; v4 results stay valid on their own
  terms. `scripts/agent-torture.py --timeout SECONDS` gives a slow host more
  than the harness's 120 s a request. On Qwen3.8-27B (CPU, qwen38 template,
  thinking on) the new case passes, the reasoning then the native call
  (#506).

- **CPU prefill in int8, opt-in.** With `RUNNER_CPU_I8_PREFILL=1`, CPU
  batches of 8 or more rows (prompt prefill, chunked scoring) quantize the
  activations to int8 once a matvec and run them against four-row int8 packs
  of the weights with the dot-product instructions (Q8_0, Q4_0, Q4_K and
  Q6_K, arm64 with the dot-product extension). It is measurably farther from
  the publisher's model than the f32 route, so it stays off by default: on
  Qwen3-0.6B Q8_0 against Qwen's float32 model over 2,000 positions, mean
  KLD 0.00747 against 0.00610 (1.22x, Wilcoxon p 5e-86), margin-qualified
  top-1 100% on both. On an Apple M1 at 4 threads, CPU prefill of 512 tokens
  went from 187 to 315 tok/s on that file and from 29.7 to 44.4 tok/s on
  Qwen3-4B Q4_K_M. The route line names it (`cpu_act` ends in
  `+int8-prefill`). No x86 kernel yet (R3.1.5 B).

- **Metal decode microbatch on the GEMM tiles, opt-in.** With
  `RUNNER_METAL_BATCH_TILES=1`, 6 or more `--parallel` slots decoding
  together run their weight products on the prefill GEMM tiles instead of
  the per-column identity matvec. It is not bit-identical to sequential
  decode, so it stays off by default, and the route line and the `--score`
  and `--bench-json` route records name it (`micro=tiles`); receipts do not
  carry the route yet. On an Apple M1 with K2-Horizon-1B, aggregate decode at
  8 slots went from 45.2 to 63.2 tok/s (Q4_K_M) and from 58.2 to 69.9 tok/s
  (Q8_0); at 2 to 5 slots the tiles were slower, so those widths keep the
  identity route. Against the publisher's float32 model over 2,000 positions
  it read 1.006x the identity route's mean KLD on the Q8_0 and 0.9996x on the
  Q4_K_M, not distinguishable on either
  (`docs/compat-reports/r3.24b-metal-microbatch-tiles-2026-11-02/`).
  `RUNNER_SCORE_MICRO=N` scores each
  position as one column of an N-wide microbatch, which is how the route is
  measured; on the default route it scores solo's bytes (R3.24 (b)).

<!-- Earlier releases continue in docs/changelog-archive.md. -->
