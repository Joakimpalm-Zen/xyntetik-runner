- Metal can run the Clef backbone for [decision requests](MANUAL.md#clef-decisions-v1systemone).
  The CPU scores the options. Fixed LoRA adapters run on Metal with the
  backbone for Clef and the Qwen3.5 family, including Hemmingway.
  With full offload, Metal can run a single NextN draft head for Qwen3.5
  and Qwen3.5 MoE from the model or a companion file. The `mtp-head:`
  summary reports where drafts ran and counts failures. The fit estimate
  includes the device head's workspace only when the head uses it.
  The [validation table](docs/model-support.md#overview) now includes all three Apertus files on Metal.
  [LoRA training](docs/lora.md#training-on-the-gpu---train-gpu) with `--train-gpu` now
  runs supported forward and backward weight products on Metal. The training
  record reports the split between Metal and CPU. AdamW stays on CPU.
  CPU AdamW updates now use the same arithmetic when a resumed run
  allocates small adapter buffers at different distances in memory.
  On Qwen4 text exports, `--gpu off --train-gpu` runs the LoRA weight
  products on Metal. Training uses the main model with drafting disabled.
  During inference, Metal can apply both fixed and per-request Qwen4
  adapters. The score report counts device and CPU updates separately.
  OLMo 2 and 3 support LoRA training on Metal. Cross-entropy and DPO training can use
  `--kv-f32` to keep attention keys and values in f32 on the host
  while Metal computes the weight products. Runner rejects a conflicting
  compressed cache request even if the head width prevents compression.
  GPT-OSS supports CPU and Metal LoRA training on attention projections.
  Metal can compute the frozen MXFP4 expert products in both directions.
  A missing training kernel leaves that tensor on CPU for the full step.
  Both published files remain outside the fidelity bar.
  Spark 2.5 and 2.6 support LoRA training on CPU and Metal through
  the frozen attention gate on each head.
  StableLM 2 runs on Metal with its LayerNorm weights and biases.
  CPU and Metal support LoRA training through those layers.
  Metal runs Arcee Trinity's routed and shared experts. CPU and Metal
  LoRA training now differentiate through the normalization applied
  after combining those experts.
  Inkling 2 Mini can train dense and expert products on Metal.
  A bounded cache holds decoded expert weights on the device. The
  CPU recomputes outputs at risk of rounding differently.
  Inkling 2 Mini also applies adapter updates on Metal during inference.
  Each serving slot owns its adapter buffers.
  Dense K2-Horizon models with grouped RMSNorm now run on Metal and
  support LoRA training on CPU and Metal.
  Metal training now uses the CPU summation order for Q5_K and IQ3_S
  forward products in Hemmingway-1.5 Q4_K_M and Clef IQ3_M.
  Metal training also handles Q2_K, Q3_K, IQ2_XS, IQ2_S, IQ1_S, IQ1_M,
  IQ4_NL, IQ4_XS, IQ3_XXS and Q2_0 weights in both directions.
  Metal also runs DeepSeek-V2-Lite with either form of multi-head latent
  attention. LoRA training and fixed `--lora` adapters on CPU and Metal
  select the expanded attention cache automatically. The router and
  experts stay frozen. Per-request adapter routing uses the CPU.
  Metal runs Flint's sigmoid router and Q4_1 experts. The router uses
  each layer's expert count when the model has been pruned.
  Flint now supports CPU and Metal LoRA training on attention and the
  leading dense blocks. The router and experts stay frozen.
  LoRA training can also use Metal for Q4_1 and Q4_0 weights, including
  the quantization-aware Gemma 4 files.
  Gemma 4 E-series training uses the CPU's summation order for the
  per-layer embedding projection on Metal, including windows of eight
  or more tokens.
  CPU and Metal can train and serve Gemma 4 adapters on the dense branch
  of a mixture of experts and on projections that remain after sublayer
  removal. Metal counts only the selected slices of fused expert weights
  against the training budget.
  Granite 4.0 H and dense Nemotron-H can serve LoRA adapters on CPU and
  Metal, including the Mamba-2 input and output projections.
  Both architectures also train adapters on CPU and Metal. The backward
  pass recomputes the recurrent state from checkpoints within each window.
  Metal also runs the Nemotron-H MoE sigmoid router and squared-ReLU
  experts, including the shared expert, for up to 512 experts per block.
  Nemotron-H MoE can train adapters on Mamba-2 and attention projections
  through the frozen router, routed and shared experts and latent projections.
  Metal supports IQ2_XXS expert weights during prefill and decode.
  With `--train-gpu`, Metal computes forward and transposed products
  for IQ2_XXS and NVFP4 weights in CPU order, including scaled NVFP4.
  Metal now decodes dense NVFP4 weights and applies the per-tensor scale
  on recurrent and shared expert projections, including Nemotron 3.5 Bolt.
  It runs latent experts at their projected width and respects
  each block’s expert width. For models with different expert counts by block, `--info fit` and the
  memory warning now estimate the active weights separately for each block.
  LFM2 and LFM2 MoE can run on Metal when `--gpu N` requests all
  layers. Automatic selection keeps its previous defaults. The fit
  report explains when a partial layer count requires CPU execution.
  Qwen3.5, Clef, Granite H and Nemotron-H also honor explicit layer
  limits on Metal even when the file stores tensors out of layer order.
  LFM2 adapters can target the input and output projections of the
  short convolution on CPU and Metal.
  Both dense and routed LFM2 models now train LoRA adapters on CPU
  and Metal. The CPU computes the convolution and its gradients.
  Metal can run Q5_0 and Q5_1 expert projections, including the output
  weights in Mellum 2.1. Previously these weights forced CPU inference.
  LoRA training also uses Metal for Q5_0 and Q5_1 products in both
  directions, including Mellum 2.1 expert weights.
  The Qwen3.5 MoE text backbone, including MiniCPM-V 4.7, supports
  LoRA training on CPU and Metal. The router and experts stay frozen.
  For NemoChonk, `--info adapter` now distinguishes runtime adapter
  support from offline merging with `--merge-lora`.
  NemoChonk Nano now runs on Metal by default on a Mac. The GPU runs
  the backbone, the selected experts and the optional three-token
  drafter. Use `--hot-experts 512` for all experts or `--gpu off` for CPU.
  The fit report includes the GPU buffers in the unified memory budget
  and shows the separate CPU-only estimate.
  NemoChonk can serve LoRA adapters on CPU and Metal and merge them into
  the trunk projections, including the shared experts. The fit report
  counts the host and device buffers for startup and per-request adapters.
  NemoChonk can also train those adapters with cross-entropy on CPU.
  On Metal, `--train-gpu` moves Q8_0, BF16 and selected MXFP4 expert
  products to the GPU within the training weight budget. The training
  record counts forward and transposed products by device and by role.
  The trainer recomputes each block from saved inputs and checks that
  it reproduces the forward pass before accepting the gradients.
  Runner now recognizes [Muse-Glimmer-1.5](MANUAL.md#muse-glimmer-15-template).
  The new preset uses Meta’s sampling defaults.
  Chat Completions keeps commentary separate from reasoning and preserves
  tool arguments after a progress update. Chat Completions, Responses and
  Messages accept all four reasoning effort levels.
  Responses and Messages preserve the order of updates and calls during
  streaming, buffered generation and history replay.
  Muse 1.5 supports namespaced tools in Chat Completions and Responses.
  Calls retain their namespace during streaming and history replay.
  If memory runs out while selecting the Muse tool protocol or building
  a Messages tool prompt, the request fails before generation.
  If Runner runs out of memory while choosing the tool format for
  Gemma 4, Inkling 2 or a function-XML model such as Qwen 3.8, the
  request fails before it can silently change formats.
  Replaying an earlier tool call also stops on allocation failure
  so its arguments and tool declarations cannot silently disappear.
  DeltaNet outputs wider than both the query and embedding now have
  enough space for every row in a batch. This fixes overlapping scores
  and a possible out-of-bounds write on those layouts.
  Qwen4 on Metal can now use CPU reduction order for projection products
  with `RUNNER_QWEN4_METAL_CPU_ORDER=1`. The diagnostic `check` setting
  compares each device product with its CPU result and fails on drift.
  The same option runs the DeltaNet recurrence on Metal in CPU order.
  The Qwen4 verification report counts the gate pairs computed on the
  host separately from the recurrence calls on Metal.
  CPU-order DeltaNet now preserves subnormal values when rounding
  recurrent state updates on Metal.
  With f16 or f32 KV, CPU-order Qwen4 attention runs the score and
  value products on Metal and reports the host softmax rows separately.
  Tokenizers extracted from split GGUFs now load on their own.
  With `--require-tokens`, missing token comparisons block both a
  successful conformance result and a baseline update.
  Qwen 3.8 keeps the reasoning associated with the latest query when
  `preserve_thinking=false` and a user turn carries a wrapped tool result.
  Qwen3, Qwen 3.5 and 3.6, MiniCPM-V 4.7 and Mellum now preserve
  reasoning across tool results sent as wrapped user turns. Qwen3 also
  retains nonempty reasoning on intermediate calls in ordinary tool loops.
  Qwen 3.8 trims message and reasoning text and joins Chat Completions
  text parts without adding a newline.
  The four-part Qwen3.8 Flash Next IQ3_S export now has opt-in Metal
  scoring, MTP and LoRA checks. CPU and Metal missed both publisher
  fidelity targets on the same 1,023 predictions.
  Qwen4 Chat Completions accepts reasoning parts and thinking controls
  in `chat_template_kwargs`. Responses also accepts the thinking and
  effort controls. Conflicting settings return HTTP 400.
  Template checks now verify Flash Next against its publisher and
  embedded templates. Qwen4 checks use the publisher encoder's token
  boundaries for protocol markers and caller text.
  Qwen 3.5 and 3.6, Clef Flash and Mellum concatenate adjacent text
  parts in Chat Completions, including split tool-result tags.
  Messages and Responses follow the same text-joining rule as Chat
  Completions for Qwen 3.5 through 3.8, Mellum and LFM2.
  Messages preserves the same earlier reasoning as Chat Completions
  in Qwen3, Qwen 3.5 through 3.8, MiniCPM-V 4.7, Mellum and LFM2 tool loops.
  Responses uses the same rules for a reasoning summary followed
  by an assistant message or a function call.
  Qwen4 now preserves reasoning, text parts and tool-call IDs across
  all three APIs. A failed allocation while replaying reasoning
  or ordering results returns an error instead of changing the prompt.
  Qwen3 and Mellum now replay inline assistant reasoning once and
  remove it from older answers as their templates do. Explicit
  reasoning takes precedence, including an empty string.
  Kvist now follows its published template for JSON schema requests
  on Chat Completions and Responses. The sampler still enforces the
  schema without adding a sentence to the system prompt.
  Metal and CUDA chat checks now stop on CPU fallback. A device
  banner alone can no longer qualify a reply generated after the
  device was released, even when saving the first reference reply.
