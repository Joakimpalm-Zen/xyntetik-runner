# Xyntetik Runner manual

This is the full manual for Xyntetik Runner: every feature with its limits,
the command-line and API reference, the support matrix and the evidence
behind the claims. The short version is the [README](README.md).

**Runner 1.0** holds its interfaces to a [versioning policy](docs/versioning.md):
the command line, the HTTP API, the record formats and the model files that
load stay compatible across 1.x.

**Guides:** [Quick start](#quick-start) · [Use cases](#use-cases) ·
[Everything in 1.0](#everything-in-10) · [What Runner adds](#what-runner-adds) ·
[Record and verify](#record-and-verify-a-run) ·
[Structured output](#structured-output)

**Reference:** [Models](#models-and-conversion) · [Support matrix](#support-matrix) ·
[Builds](#build-and-platforms) · [Hardware](#runtime-and-hardware) ·
[CLI](#command-line-reference) · [APIs](#serving-and-apis) ·
[Evidence](#evidence-and-tradeoffs) · [Versioning](docs/versioning.md)

<a id="why-runner"></a>
## What Runner is for

| What you need | How Runner helps | Learn more |
|---|---|---|
| An agent loop that finishes on a small budget | A tool call cut short by `max_tokens` is closed to the smallest schema-legal document, so its arguments parse; the response names which values the closer wrote rather than the model. Native tool protocols per model family, a reasoning budget and a loop guard keep long agent turns on track. | [Tool-call recovery](#truncation), [reasoning budget](#reasoning-budget), [loop guard](#loop-guard) |
| Runs you can reproduce and audit | Record replayable transcripts, sign them (Ed25519 or ML-DSA-44) into a chain, and hand a reviewer one evidence pack that verifies offline. Determinism has explicit bounds for builds, inputs and execution paths. | [Record and verify](#record-and-verify-a-run) |
| Decisions you can gate | Constrained turns report how sure the model was between the schema's legal branches, and `confirm_below` answers whether this turn needs a human. | [Decision records](#structured-output) |
| Adaptation using the model weights you serve | Train reproducible LoRA adapters directly through frozen quantized GGUF weights, with no separate FP16 training copy, and serve them on CPU, CUDA or Metal. | [Training and its limits](#adaptation) |
| A local model alongside your everyday work | Ask whether a model fits before downloading it, share one GPU between processes, unload idle models, and let the operating system take the memory back while the server idles. | [Hardware and resource control](#runtime-and-hardware) |
| Integration with existing tools | Serve Chat Completions, Responses, Completions, Embeddings and Anthropic Messages; validated with OpenCode, Claude Code, Codex CLI, Continue, Cline and pi; exchange GGUF models and LoRA adapters with the ecosystem. | [API support](#serving-and-apis), [coding agents](#coding-agent-evidence) |

Runner prioritizes reproducibility, explicit correctness checks and workstation
resource control. The measurements behind each row are in
[evidence](#evidence-and-tradeoffs).

Xyntetik Runner is independent and bootstrapped: **the engine is free
forever under Apache 2.0**, and consulting and enterprise work fund the
hardware. Built in Sweden, inference and training run locally on your
hardware; your model inputs stay on your machine.

<a id="sixty-seconds-to-a-served-model"></a>
## Quick start

Start with a prebuilt binary and the 3.6 GB Granite model below. Allow time
for the first model download. This is the project's measured starting point
for an 8 GB machine. See [model choices](#choose-a-model) for a smaller
smoke-test download or a larger model, with their fidelity results and caveats.

### 1. Download and verify Runner

Use the commands for your platform, or [build from source](#build-from-source).
The checksum verifies the executable before you run it.

**macOS (Apple Silicon)**

```sh
curl -LO https://github.com/Joakimpalm-Zen/xyntetik-runner/releases/latest/download/runner-macos-arm64
curl -LO https://github.com/Joakimpalm-Zen/xyntetik-runner/releases/latest/download/SHA256SUMS
shasum -a 256 --check --ignore-missing SHA256SUMS
chmod +x runner-macos-arm64 && mv runner-macos-arm64 runner
```

<details>
<summary>Linux (x86_64)</summary>

The Linux asset is built on Ubuntu 24.04 with a GLIBC 2.38 ceiling that the
release workflow checks (since 1.6.1; the loose 1.6.0 asset required GLIBC
2.43). [How it is held](docs/linux-1.6.1-candidate.md).

```sh
curl -LO https://github.com/Joakimpalm-Zen/xyntetik-runner/releases/latest/download/runner-linux-x86_64
curl -LO https://github.com/Joakimpalm-Zen/xyntetik-runner/releases/latest/download/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
chmod +x runner-linux-x86_64 && mv runner-linux-x86_64 runner
```

</details>

<details>
<summary>Windows (x86_64, PowerShell)</summary>

```powershell
curl.exe -LO https://github.com/Joakimpalm-Zen/xyntetik-runner/releases/latest/download/runner-windows-x86_64.exe
curl.exe -LO https://github.com/Joakimpalm-Zen/xyntetik-runner/releases/latest/download/SHA256SUMS
Get-FileHash .\runner-windows-x86_64.exe -Algorithm SHA256
Select-String -Path .\SHA256SUMS -Pattern 'runner-windows-x86_64.exe$'
# Continue only if the two SHA-256 values match.
Rename-Item .\runner-windows-x86_64.exe runner.exe
```

Use `.\runner.exe` instead of `./runner` in the examples below. Use
`curl.exe` for HTTP requests in Windows PowerShell.

</details>

macOS binaries are not yet notarized. A `curl` download runs as shown; a
browser download may be quarantined by Gatekeeper. After checksum verification,
clear it with `xattr -d com.apple.quarantine runner` or right-click → Open once.
For NVIDIA GPU execution, the driver needs CUDA 13.0 support or newer
(R580 series); see [build and platform requirements](#build-and-platforms).

### 2. Start a model

```sh
./runner -hf ibm-granite/granite-4.1-3b-GGUF:Q8_0 --serve
```

Runner downloads the GGUF, verifies it against the Hub's SHA-256 record,
caches it, and serves it on `http://127.0.0.1:8080`. Keep this terminal open.
The server is local-only, with no TLS or authentication; see
[serving and APIs](#serving-and-apis) for the access boundary.

### 3. Send your first request

In a second terminal:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in one sentence."}]}'
```

A successful response is JSON with the reply in `choices[0].message.content`.
The exact wording depends on generation settings. Stop the server with Ctrl-C
in its terminal.

<details>
<summary>Send the same request in Windows PowerShell</summary>

```powershell
$body = @{
  messages = @(@{ role = 'user'; content = 'Say hello in one sentence.' })
} | ConvertTo-Json -Depth 4
$response = Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions `
  -Method Post -ContentType 'application/json' -Body $body
$response.choices[0].message.content
```

</details>

> **Version `1.31.0`.** The command line, the HTTP API, the record formats and
> the model files that load stay compatible across 1.x; speed, generated
> tokens across releases and the support matrix move with the evidence. The
> [versioning policy](docs/versioning.md) lists exactly what is kept. CI builds
> and smoke-tests Linux, macOS and Windows, and hardware coverage is still
> limited: include `runner --version`, `runner --info caps`, the model's exact
> filename and the load log in issue reports. Read [SECURITY.md](SECURITY.md) for the threat model and
> [CONTRIBUTING.md](CONTRIBUTING.md) for the required correctness gates.

## Choose your workflow

| I want to… | Start here |
|---|---|
| Chat or run a prompt | [Everyday commands](#everyday-commands) |
| Connect an app or coding agent | [Serving and APIs](#serving-and-apis), [coding-agent evidence](#coding-agent-evidence), [Python client](python/README.md), [TypeScript client](clients/typescript/README.md) |
| Generate JSON or tool calls | [Tool-call recovery](#truncation) and [structured output](#structured-output) |
| Gate a model's decision on its confidence | [`confirm_below` and decision records](#structured-output), [docs/decision-record.md](docs/decision-record.md) |
| Train, serve or merge an adapter | [LoRA training](#adaptation) and the [training walkthrough](docs/train-lora-on-quantized-gguf.md) |
| Reproduce or audit a run, or hand one to a reviewer | [Record and verify a run](#record-and-verify-a-run), [the audit demo](docs/audit-demo.md) |
| Suspend a generation and resume or fork it later | Session images (`--sessions DIR`) in the [CLI reference](#conversion-diagnostics-and-integration) |
| Choose, convert or prune a model | [Models and conversion](#models-and-conversion), [published artifacts](#published-artifacts), [support matrix](#support-matrix) |
| Check fit, manage hardware or report a problem | [Check before downloading](#deciding-before-you-download), [runtime and hardware](#runtime-and-hardware), `runner --info doctor` |

## Use cases

**A coding agent on your own GPU.** Point OpenCode, Claude Code, Codex CLI,
Continue, Cline or pi at `runner --serve`. Each client's first request is
checked in CI, tool calls use the model family's own protocol,
and a call cut short by the budget still parses instead of failing the turn.
[Coding-agent evidence](#coding-agent-evidence)

```sh
./runner -hf ibm-granite/granite-4.2-8b-GGUF:Q4_K_M --serve -c 16384
```

**An agent pipeline that must not stall.** Serve several requests at once
with `--parallel` slots and continuous batching. On CUDA and Metal the batched
decode is gated to match decoding each request alone, byte for byte, including
steps with more requests than one microbatch holds. A reasoning budget closes
an over-long reasoning turn, and the loop guard closes one that has started
repeating itself.
[Serving and APIs](#serving-and-apis)

**A record a reviewer can check.** Serve with receipts on, then export the
receipts, the model signature and the measured envelope as one evidence pack.
The reviewer verifies it offline and replays any receipt to `VERIFIED`,
`DIVERGED` or `UNVERIFIABLE`. `scripts/audit-demo.sh` shows the whole chain,
three forgeries refused, in under a minute on an 8 GB Mac.
[Record and verify a run](#record-and-verify-a-run)

**A classifier or router that knows when to ask.** Constrain the answer to a
JSON schema or a tool list and set `confirm_below`: the response says how sure
the model was between the legal branches and whether this turn needs a person.
[Structured output](#structured-output)

**Your own fine-tune, on the file you ship.** Train a LoRA through the 4-bit
GGUF you already serve, with no FP16 copy, on CPU or CUDA, and serve it beside
the base on any backend. The same data, seed and config write a byte-identical
adapter, with a provenance sidecar. [Adaptation](#adaptation)

**A model that lives on your workstation.** `--info fit` answers whether a model
fits from its header before the download; processes on one GPU share a VRAM
registry instead of crashing each other; an idle server unloads on a timer or
lets the operating system reclaim its memory. [Designed to stay on](#designed-to-stay-on)

**Smaller files that keep their quality.** Requantize with a per-tensor type
plan, prune experts, or remove whole sublayers, and measure each result
against its parent before trusting it. [Models and conversion](#models-and-conversion)

## Everything in 1.0

A map of what the binary does, with the section that documents each part.

- **Serving.** OpenAI Chat Completions, Completions, Responses, Embeddings and
  rerank, Anthropic Messages, `/v1/decide`; continuous batching across
  `--parallel` slots; a prefix cache; several models by name with swap mode
  and idle unload; Prometheus `/metrics`; `-hf owner/repo[:TAG]` downloads
  checked against the Hub's SHA-256 record.
  [Serving and APIs](#serving-and-apis)
- **Tool calls and agents.** Native tool protocols per family (Harmony, atem,
  Qwen XML, Qwen3-Coder, Gemma 4, granite4, Apertus, Muse recipients);
  truncation-safe tool calls with closure provenance; reasoning budget,
  reasoning-channel sampling and loop guard; publisher sampling defaults,
  from the GGUF itself when it carries them. [Tool-call recovery](#truncation),
  [OpenAI Chat Completions](#openai-chat-completions)
- **Structured output and decisions.** JSON Schema and JSON mode, per-token and per-choice logprobs, decision records and
  `confirm_below`. [Structured output](#structured-output)
- **Records and verification.** Replayable transcripts, signed and chained
  receipts (Ed25519, ML-DSA-44), evidence packs, OpenSSF Model Signing checks
  of the loaded GGUF, the measured envelope named in every record, session
  images and context snapshots. [Record and verify a run](#record-and-verify-a-run)
- **Training and adapters.** LoRA training through quantized GGUF weights on
  CPU, CUDA and Metal, `--lora` serving on CPU, CUDA and Metal, `--merge-lora`,
  `--info adapter`. [Adaptation](#adaptation)
- **Models and formats.** 32 admitted architectures, refused by name when
  unknown; 24 weight formats including the K-quants, all seven codebook
  i-quants, MXFP4 and NVFP4; KV caches in f16, q8, fp4 and split k8v4, with a
  ring for sliding-window layers; speculative decoding from a draft model, the
  model's own MTP head, or prompt lookup; requantization, expert pruning and
  sublayer removal. [Support matrix](#support-matrix),
  [models and conversion](#models-and-conversion)
- **Hardware and coexistence.** CPU (AVX2/FMA, NEON), CUDA with tensor cores,
  Metal; `--info caps`, `--info fit` and `--info doctor`; a cross-process VRAM registry;
  evictable weights; a container image
  on GHCR; the opt-in T3 build for the same bytes on any machine.
  [Runtime and hardware](#runtime-and-hardware), [builds](#build-and-platforms)
- **Evidence.** Admission against the publisher's reference implementation,
  a compatibility matrix re-run per release, a device-evidence ledger for the
  hardware CI cannot reach, and a family sweep that put 56 real models through
  every surface before this release (CPU half: 27 models, 462 checks passed,
  0 failed). [Compatibility evidence](#compatibility-evidence)

## Everyday commands

Run a GGUF. `-hf owner/repo[:TAG]` fetches it from the Hugging Face Hub
instead of `-m` (the tag picks the quant when the repository has several;
the file is cached under `~/.cache/xyntetik-runner/hf` and verified against
the Hub's SHA-256 record before it loads; `HF_TOKEN` for gated repos; an
owner or repository name outside the Hub's alphabet of letters, digits, `-`,
`_` and `.` is refused before any request; a
repository whose file list carries a name that would leave the cache
directory, or a size that is not a whole byte count, is refused whole):

```sh
# Interactive chat: download a model or use a local file.
./runner -hf ibm-granite/granite-4.1-3b-GGUF:Q8_0 -i
./runner -m model.gguf -i
# Download and verify only (provisioning, offline later); prints the path.
./runner --pull ibm-granite/granite-4.1-3b-GGUF:Q8_0
# Smaller smoke-test model; does not pass the fidelity gate.
./runner -hf Joakimpalm-Zen/gemma-4-E2B-it-Q4_0-GGUF -i

# One-shot text, an API server, structured output, or a document prompt.
./runner -m model.gguf -p "Explain prefix caching" --temp 0
./runner -m model.gguf --serve --parallel 2
./runner -m model.gguf -p "Return a status object" --json
./runner -m model.gguf -f big-document.txt -c 8192 -n 200

# Speculative decoding: draft model, MTP head, or prompt lookup.
./runner -m big.gguf --draft small.gguf -p "Continue this code"
./runner -m qwen3.5-4b-mtp.gguf --draft mtp -p "Continue this code"
./runner -m trunk.gguf --draft mtp:trunk-mtp.gguf -p "Continue this code"
./runner -m model.gguf --draft lookup -f transcript.txt -p "Summarize the text above"
```

## What Runner adds

The following guides explain the benefits, their limits, and the measurements
behind them. Start with the capability your workflow needs.

<a id="truncation"></a>
<a id="truncated-tool-calls-that-still-parse-closing-the-json-when-max_tokens-runs-out"></a>
### Truncated tool calls that still parse

When a tool call runs past its token budget, most engines return an empty or
malformed `tool_calls` - commonly `finish_reason: "length"` with nothing
usable, or truncated JSON the caller cannot parse and has to repair or retry.
Runner closes the call to the smallest schema-legal document instead, so the
arguments still parse. This is **forced-truncation recovery**, not ordinary
JSON-Schema constrained decoding: once a document starts, Runner emits a legal
ending when the budget expires. "Still parse" is a bound the engine holds
rather than a hope: the streaming validator refuses to nest a document deeper
than the parser can read back (127 containers), so a close can never produce
something the engine itself would reject. On local models, where context is tight and
generation is slow, it is the difference between an agent loop that finishes and
one that retries from scratch - burning tokens, time, and context window.

**Boundary:** recovery closes a document that has started; if the model never
starts it, Runner returns empty content. On a reasoning model under a tool
choice or schema, Runner closes the reasoning channel at half the budget and
spends the rest on the call, so the call survives any budget that can be split.
The one that cannot is a single token: at `max_tokens: 1` the token goes to
reasoning, no call is begun, and the turn ends `length` with
`runner_telemetry.finish_detail: "reasoning_limit"`. Schema validity does not guarantee
correct values or tool selection. The response retains its truncation signal,
and says which values the closer wrote rather than the model:
`runner_telemetry.closure` lists them as JSON pointers into the document,
`synthesized` for a value the model never reached (a required enum filled
with its first member, a tool name the closer chose) and `completed` for one
the model began and the closer finished. It sits beside the choice, never
inside `tool_calls`, so strict clients parse the call as before.
See [structured output](#structured-output) for the complete contract, or the
[tool-calling walkthrough](docs/truncation-safe-tool-calling.md) for a focused guide.

<details>
<summary>Measured truncation comparison and quantization evidence</summary>

What each engine hands the caller when the token budget cuts a tool call short
- same box, same tool schema, same prompt, `tool_choice:"required"`,
temperature 0, budgets 1→64, on direct tool-calling (granite-4.1-3b is a
non-reasoning model, and the two Qwen3-1.7B rows ran with `enable_thinking`
false; [details](docs/truncation-benchmark.md)):

| engine | budget too small (1–16 tokens) | enough budget (64, control) |
|---|---|---|
| **Runner** | **executable `tool_calls`, arguments parse** | completes |
| vLLM 0.27.1 | no call; protocol framing leaks into `content` | completes |
| llama.cpp b10488 | no call; leak, then `tool_calls` with unparseable args | completes |
| Ollama 0.32.14 | no call; empty content, then HTTP 500 | completes |
| TensorRT-LLM 1.2.1 † | no call; `<tool_call>` leak, then empty content | completes |
| SGLang 0.5.17 † | no call; `<tool_call>` leak, then empty content | completes |

The control rung proves the failure is truncation, not misconfiguration: every
engine completes at 64. Below that, only Runner returns an executable call; the
others each hand back something broken or absent. This is the behaviour across
every OpenAI-compatible engine we have measured - not a claim about engines we
have not. **†** TensorRT-LLM and SGLang were measured on a Qwen3-1.7B substitute
(their model registries did not carry the granite-4.1-3b used for the other
four); truncation recovery is a property of the runtime, so this measures the
engine, not the model.

The [truncation benchmark](docs/truncation-benchmark.md) has the full recipe and
raw responses and pins Runner's column as a per-release regression gate
(`make test-truncation`); the [agent-torture gate](docs/agent-torture.md) tests
the same failure mode. Tool-call fidelity under **quantization** is measured
too: on a full quant ladder, constrained decoding held schema conformance and
tool selection at 100% down to Q4_0 while argument agreement decayed to 50% - it
guarantees the SHAPE of a call at any quantization, not its contents
([docs/quant-fidelity.md](docs/quant-fidelity.md)).

</details>

<a id="adaptation"></a>
### Train the GGUF you actually serve

**What it is.** `runner train` fits a LoRA adapter, a small set of extra weights
on the model's projections, through the quantized GGUF the binary serves.
There is no 16-bit training copy, no second framework and no conversion
step afterwards: the serving forward pass is the training forward pass,
and the adapter comes out beside a provenance record (base, data, starting
adapter and adapter sha256, seed, full configuration, binary identity:
`runner` version, `build` with flavor and the build's math (`libc` or
`portable`, as `--caps` reports) and commit and dirty flag, and a top-level
`platform` object naming the C library the run recorded under (`glibc` with
its version, else `unknown`)). The
trained adapter is then served on the same file with `--lora`, routed per
request with `--adapter`, or folded into a standalone file with `--merge-lora`.
Every adapter feature, from checking a model to signing and tracing an
adapter, is explained in order in [the complete adapter guide](docs/lora.md).

**What it is for, and what it costs.** Small, targeted datasets: a tool
habit, a format, a house style, on the order of hundreds of examples and
hundreds of steps. It is not a pretraining or a large-corpus instrument. A
7B step costs about ten seconds on a consumer GPU with `--train-gpu`
(Qwen2.5-7B Q4_K_M: 9.4 s on an RTX 3070, 90 s for the CPU trainer on the
same 4 threads) and a 4B step about 15 s on 12 threads of a many-core host; the
published Qwen3-4B adapter took 316 steps.
Budget hours, not minutes, and expect a Python training stack to be
faster per step. What Runner buys for that is one numerical path and an
auditable artifact.

**Small data memorizes.** A step is one example, so `--steps 60`
over 4 examples is 15 passes over the data. On data that small the adapter
memorizes its completions, and when they share one answer it learns that
every prompt of that shape gets that answer. Measured on MiniCPM5-1B Q4_K_M
with four questions that all answer the same passphrase: at the default
`--lr 1e-4`, 2.5 passes gave the passphrase to none of 24 unrelated
questions, 5 passes to 42% and 15 passes to 62%; at `--lr 5e-4`, 15 passes
gave it to 92%. A reference PEFT run with the same settings gave the same
numbers, so this is the data and the settings, not the trainer. Keep it to
one to three passes, add examples where other questions keep their usual
answers, and use `--eot` so a short answer ends instead of repeating.
`runner train` prints a warning before the first step when the passes, one
shared answer, the learning rate or a missing end-of-turn token make this
likely.

**What was measured.** One public base and task, Qwen3-4B Q4_K_M with a
29-prompt held-out tool-calling evaluation, greedy, measured 2026-08-22 on
[Qwen3-4B-Runner-ToolUse-Q4_K_M](https://huggingface.co/Joakimpalm-Zen/Qwen3-4B-Runner-ToolUse-Q4_K_M)
(rank 8 on every projection, alpha 16, AdamW, lr 1e-4, 316 steps, ctx 128,
seed 0; the data and records are in the
[training record](https://huggingface.co/datasets/Joakimpalm-Zen/Qwen3-4B-ToolUse-LoRA-training-record)):

| Serving form | Exact held-out tool calls |
| --- | --- |
| Frozen Q4_K_M base | 0.69 |
| Base with the trained adapter (`--lora`) | 1.00 |
| Adapter merged into F16 or Q8_0 | 1.00 |
| Adapter merged back into the 4-bit grid | 0.69 |

Two independent runs wrote the same adapter file, sha256 for sha256; stock
llama.cpp serves the adapter at the same 1.00; adapters trained through
BF16 and Q8_0 bases have cosine 0.9998 to each other and the Q4_K_M-trained
one 0.9926, a measurably different object that is capability-equivalent on
this task; a neutral corpus moved from 4.063 to 4.026 nats per token, so
the adapter leaves unrelated text alone. These are measurements for that
base and task; a different base or task is not covered by them.

**Reproducibility, with its boundary.** Training is deterministic in the
strongest sense: same data, same seed, same configuration and the same
build produce a byte-identical adapter file, gated in `make test`. An
independent tester on a Tesla T4 reproduced the adapter bytes and the loss,
CPU against GPU, and the same report found the boundary: a binary rebuilt
under a different instruction-set profile writes different adapter bytes.
So the bytes are a property of the build, the way `--verify` replay is
bound to the build that wrote a receipt ([determinism scope](docs/determinism-scope.md)).
Say "same build" when you say "same bytes".

**What the backward covers.** The dense gated transformer in its shapes:
Llama, Mistral, Qwen2.5 and Granite 4.x dense (muP scalars, tied output),
the head transforms (logit scale, softcap, suppressed tokens), the afmoe
and Muse-Glimmer attention output gate, the sandwich norms (afmoe's post-FFN
norm behind its routed experts and shared expert too), the per-layer
output scale and sliding-window attention, the GELU gated FFN (Gemma 3)
beside the SiLU one, Gemma 4 in full (the weightless V norm, the V-less
full-attention layers, the E-series shared KV and per-layer embeddings),
and sparse-MoE models with Qwen3-MoE or Mixtral routing (softmax router,
top-k, with or without renormalization): there the adapter goes on the
attention projections and the backward runs through the frozen experts and
the router's softmax weights, held per coordinate to 0.5% by a strict
finite-difference gate (a backward without the router term fails it).
`qwen35moe` (Qwen3.5/3.6-35B-A3B, MiniCPM-V 4.7's language model) trains
adapters on its Gated DeltaNet projections and attention, the backward
running through the frozen softmax router, the routed experts and the
sigmoid-gated shared expert on its DeltaNet and attention blocks alike.
Gemma 4 MoE trains adapters on attention and the dense feed-forward
branch. Gradients flow through both branches, including the selected
experts and their routing weights. The routed experts stay frozen.
The backward also supports Flint's sigmoid router, attention sinks
and selection bias, and the gated shared experts in Flint and DeepSeek-V2-Lite.
Weights in the router and experts stay frozen. On Granite 4.0 H and dense Nemotron-H, CPU and Metal
train LoRA adapters on Mamba-2 input and output projections, attention
and dense feed-forward projections. Nemotron-H MoE trains the same
Mamba-2 and attention projections. Gradients pass through the frozen
router, routed and shared experts and any latent projections.
On LFM2 and LFM2.5 (`lfm2`, `lfm2moe`),
adapters can target attention and dense feed-forward projections as well
as each convolution block's `shortconv.in_proj` and `shortconv.out_proj`.
On `lfm2moe`, gradients flow through the sigmoid router and frozen experts.
With `--train-gpu` on Metal, the recurrent scan and convolution run on
the CPU. Unsupported cases include
adapters on the experts, group-limited routing, biases added to router
logits or expert outputs, gate-less shared experts other than Nemotron-H’s and
the derived-K cache layout. Every covered shape is pinned by the finite-difference gate in
`make test` on a fixture that carries it, and by a directional derivative
over the whole adapter that averages out the f16 cache staircase.

**Where the numbers hold.** The train/infer identity is the CPU codepath's:
the trainer tapes the host forward, one token per forward. Given a rollout's
token ids, it scores them bit for bit as a CPU server sampled them, when the
server read the prompt the same way: `-b 1`, or `echo`, which scores the
prompt one token at a time (`tests/test_rollout_identity.py`, every family
the trainer admits). The default batched prompt pass takes another CPU route
from 8 rows up, and the logprobs after it then move: up to 1.45e-2 over 384
rollouts of MiniCPM5-1B Q4_K_M after prompts of 49 to 51 tokens
([measured](docs/train-serve-mismatch-2026-11.md)), 4.8e-6 on the quantized
test fixtures. An adapter served on CUDA
agrees within the engine's measured CPU/GPU envelope (1.255e-3 max
\|Δlogprob\| on Qwen2.5-1.5B Q4_K_M).

**Serving and merging.** `--lora` keeps the adapter delta exact. A merge
rounds it onto the output grid: in the measured study, merging into the
4-bit base kept 1.8% of the delta and the score fell back to the base's
0.69, while Q8_0 kept 99.5% and F16 all of it. Every merge measures how much
of the delta its output kept and refuses one that keeps under half
([`--merge-lora`](#cli-merge-lora), `--merge-allow-erased` to override).
A merged Q8_0 or F16 file is a standalone GGUF any runtime can serve.

Flags and their semantics: [`runner train`](#cli-train), [`--lora`](#cli-lora),
[`--adapter`](#cli-adapter), [`--merge-lora`](#cli-merge-lora), `runner train --dpo`,
`--info adapter` and `--lora-sig` (rows in the
[command-line reference](#command-line-reference)). Every feature in order:
[the complete adapter guide](docs/lora.md). Start with the
[training walkthrough](docs/train-lora-on-quantized-gguf.md) or
[reproducible training with receipts](docs/reproducible-lora-training-receipts.md);
design, gates and failure modes are in
[docs/adaptation-engine.md](docs/adaptation-engine.md).

![Two independent training runs producing byte-identical adapters](docs/assets/deterministic-training.gif)

<details>
<summary>Training results, precision, merge behavior and interoperability</summary>

Measured, on a public artifact you can download and reproduce
([Qwen3-4B-Runner-ToolUse-Q4_K_M](https://huggingface.co/Joakimpalm-Zen/Qwen3-4B-Runner-ToolUse-Q4_K_M)):

| | measured result |
|---|---|
| base | Qwen3-4B **Q4_K_M** (frozen 4-bit serving weights) |
| training path | directly through the quantized inference artifact, CPU |
| held-out tool-calling, exact call | **0.69 → 1.00** |
| reproducibility | two independent runs → **byte-identical adapter** (same sha256) |
| precision study | BF16/Q8_0/Q4_K_M training produces different adapters; task agreement and boundary disagreements are measured. [Full study](#training-precision-study). |
| neutral-corpus drift | nll/token 4.063 → 4.026 (the adapter leaves unrelated text alone) |
| merge study | `--merge-lora` into Q8_0/F16 keeps the 1.00 (verified in stock llama.cpp); merging into the 4-bit base **erases the fine-tune** - 0.69 again, 98.55% of weight bytes round back to the base's codes. Scale sweep: survival is monotone in delta magnitude (erased through 2×, partial at 4×, full at 8× - where the *exact* 8× adapter breaks the served model, the 4-bit grid filters it back to 1.00) |
| interop | the adapter scores the same 1.00 served by stock llama.cpp; community F16 adapters load back into runner (measured on a third-party adapter, which also found and fixed the F32-only loader gap) |

<a id="training-precision-study"></a>
#### Precision study

adapters trained through BF16 vs Q8_0: cosine 0.9998; through Q4_K_M: 0.9926 -
measurably different objects, capability-equivalent **on this task's supervised
decisions** (on the gold-completion region they coincide to ~0.0003 nat; the divergence
lives in the unsupervised prompt region). Not equivalent everywhere: an external
36-prompt boundary bank, run in full through the native unlabeled lane
(`scripts/tool-choice-boundary.py`), finds 3 of 36 prompts where the three adapters
choose different tools and the disagreement survives deterministic generation (BF16 and
Q8 `read_file`, Q4 `none`; twice BF16 and Q8 `list_dir`, Q4 `search_files`).
Non-monotonic in bit width: the Q4-trained adapter carries the widest margins on that
bank. A property of that bank, not a rate; [written up in
full](docs/adaptation-engine.md) and [the lane](docs/tool-choice-boundary-lane.md)

![Merging the adapter into the 4-bit base erases it; 8-bit keeps it](docs/assets/merge-erasure.gif)

</details>

`--score` gives teacher-forced logprobs for evals and rewards, `--lora`
serves any adapter back, `--merge-lora` folds an adapter into the base for
a standalone GGUF any runtime can serve (with its own provenance record -
and the honest caveat that a quantized merge rounds the delta; `--lora` is
the exact form), and `scripts/train-grpo-lite.py` closes the loop into
seeded, replayable reinforcement fine-tuning, in which every round checks
that the trainer scores its rollouts bit for bit as the sampler did. `runner train --dpo` trains from
`prompt`/`chosen`/`rejected` pairs against the frozen base as the reference
(no second model copy: the adapter is bypassed for the reference pass),
gated on the gradient's identity with two weighted cross-entropy backwards
and on a directional derivative against central differences; on the
the Linux CUDA host a 14B pair of about 4,000 tokens is a step of just under an
hour, so read the measured cost before starting a run. Design, gates,
failure modes and every number above: [docs/adaptation-engine.md](docs/adaptation-engine.md).

### Fit, shared GPUs and decision evidence

These capabilities help when managing several models or evaluating decisions:

- **A shared GPU stops being first-come, first-crash.** Run a coding agent
  beside an embeddings model beside a draft model and the usual outcome is that
  one load kills another. Runner processes on the same GPU share a VRAM
  registry: a refused load names every live holder by PID, model, bytes, and
  uptime, `--wait-for-vram` turns that refusal into a bounded queue, and records
  left by dead processes are reaped. It makes a GPU something you can schedule
  rather than something you hope fits.
- **You can ask what fits before loading anything.** The usual way to find out
  whether a model fits is to load it and wait for the failure. `--info caps` needs no
  model file and returns one JSON document containing live RAM/VRAM, backend and
  GPU limits, CPU and GPU quant lists, admitted architectures (and apart, under
  `architectures_pending`, any that load before a real file of theirs is validated,
  each with why), placement modes, and model-count limits. A supervisor or CI job can reject an
  incompatible placement before dispatch, which removes a whole class of
  load-wait-fail-retry loops. For a specific file, `--info fit` answers the same
  question from the model's GGUF header - the first few megabytes - so a ranged
  read decides whether the rest of the download is worth starting.
- **Constrained decisions come with a confidence signal.** `choice_logprobs`
  records each JSON-schema branch as legal alternatives, a posterior
  renormalized over them, the probed probability mass, and the mass the legal
  branches held before renormalizing (`legal_mass`) - how confident the model
  was choosing one branch over another, and whether it wanted any of them at
  all, which is what routing and calibrated classification actually need. The included calibration tool turns
  labeled decisions into accuracy, Brier-score, and ECE gates; the included
  boundary lane does the opposite job, recording where serving conditions
  DISAGREE on a tool choice with no labels at all. This is a decision record
  rather than ordinary token logprobs, and a power-user feature: most
  workloads will never reach for it.
- **A hardware switch has a correctness contract.** If you move a workload
  between backends and the output quietly changes, that is a bug, not a tuning
  artifact. CPU/GPU identity here belongs to an exact SHA-256-pinned model and
  execution path, and faster kernels that reassociate floating-point sums must
  pass numerical tolerance gates rather than inherit a correctness claim from the
  backend name. Most users never compare outputs across backends; this is
  documented because the project treats correctness as a gate, not because it is
  a headline.

The full compatibility method is in
[docs/compatibility-program.md](docs/compatibility-program.md) and performance
routes are in [docs/performance.md](docs/performance.md). Numerical
contracts and current admission/refusals remain part of the implementation
and its regression gates; a faster route needs its own applicable evidence.

## Record and verify a run

Record the model, executable, inputs, settings and output, then replay the
transcript to check the result:

```sh
./runner -m model.gguf -p "Say hello in one sentence." -s 42 --record run.json
./runner -m model.gguf --verify run.json
```

Verification reports `VERIFIED`, `DIVERGED` or `UNVERIFIABLE`, with distinct
exit codes. Signing is optional: `runner attest keygen` creates a key and `--sign-key`
signs a transcript. Chaining, trusted-key checks, Ed25519 and ML-DSA-44
signatures, and model-signature verification are documented in the
[CLI reference](#conversion-diagnostics-and-integration).

A record also names the measured envelope its model loaded under, in the
manifest's own words (`envelope.verdict`: `certified`, `outside-envelope`,
`experimental`, `indeterminate` or `unclassified`) with the sha256 of the
`.envelope.json` sidecar it came from, so a transcript can be matched to the
measurement it ran inside. It is recorded, not replayed.

`scripts/audit-demo.sh` runs the whole chain in under a minute on an 8 GB
Mac: a signed 1,000-token record, a verifying replay, and three forgeries
refused ([docs/audit-demo.md](docs/audit-demo.md)).

For a reviewer, `runner attest pack RECEIPTS_DIR DIR` gathers a
server's receipts (one model, one build) into one evidence pack: every
receipt, the model signature and key, the envelope manifest the receipts
name (`--envelope`), and any further records a reviewer needs, such as
approval decisions, as attachments (`--attach`, listed by sha256 and not
interpreted). Each inference's id is its receipt's chain hash, and the pack
states whether the receipts form one unbroken segment of the server's chain,
so a receipt left out between two others shows. `runner attest check-pack DIR` verifies
all of it offline; each packed receipt still replays with `--verify`.

Keep the same executable and model available for replay. The
[determinism scope](docs/determinism-scope.md) explains the exact guarantees
and why independent rebuilds and arbitrary hardware changes are outside
some claims.

A replay runs the sampler, so a record also says what shaped its output
beyond the sampler (`constraints`: a JSON schema or tool list by the sha256 of
its compact JSON, `json_mode`, stop sequences, a reasoning budget, the loop
guard, `ignore_eos`, a scripted reply) and which tool calls the turn delivered
(`tool_calls`, name and arguments). A served record also carries the tool
results its request sent (`tool_results`), one entry per result: the `text`
the tool returned, verbatim, its parse as `json` when that text is one JSON
value, `is_error` (the Messages flag), and the `call_id`, `name` and
`arguments` of the earlier call it answers (`null` when no earlier call
carries its id). A policy over the record, such as an action boundary, can
then read a result as data instead of as prompt text; the entries sit under
the same chain hash and signature as the rest. The field is written when the
request carries a result or declares tools, so an older record and a plain
turn are unchanged. Replaying without those could only
disagree with the record, so `--verify` refuses such a record as
`UNVERIFIABLE` and names the constraint instead of reporting `DIVERGED`. A
record made under `--json`, `--json FILE` or `--ignore-eos`, on the CLI or
served (a `response_format` of `json_schema` or `json_object`), replays when
the verifier is given the same one (the schema is matched by digest, not
spelling); a constraint the verifier adds that the record does not name is
refused too. A served turn cut by a stop sequence or a stop token id replays
as it is: the record carries the sequences and ids, and says whether the turn
began inside the model's reasoning block (`serve.reasoning_open`), so the
replay matches the stop on the same visible text and stops where the server
did; a record cut anywhere else replays `DIVERGED`. A thinking model's
record from before that field, cut by a stop, is `UNVERIFIABLE`. A served turn
under a reasoning budget or the loop guard replays too: the record carries the
budget with the token ids of the sentence its forced close writes
(`message_tokens`) and the guard's `span`, `repeats`, `window`, `max_closes`
and `everywhere`, and the replay closes or ends the turn where they say. A
record from before those fields is `UNVERIFIABLE`, naming the one it lacks. A
served tool turn replays from its `tools` constraint: `declarations` holds the
normalized function declarations, alongside their `sha256`, `choice` (`auto`,
`required` or `named`, with `name` for the latter), effective `protocol`,
`parallel`, `thinking` and grammar `reasoning_open` settings. The latter is
separate from `serve.reasoning_open`: a native channel demultiplexer can
start cold while the grammar starts after a prompt-supplied reasoning opener.
Replay rebuilds the serving grammar,
including a generic fallback, rather than trusting the recorded calls or
output. An auto turn with a response schema still needs the matching
`--json FILE`. Older tool receipts without declarations or grammar settings
remain `UNVERIFIABLE`, naming what they lack. These fields are written only
under the existing served `--record` / `--receipts` opt-in, beside the prompt,
stop sequences, output and tool results already held there; they are request
content on the host's disk. The reasoning channel's own sampling and a
scripted reply are not replayed: the record names them and does not carry
what would rebuild them.

<a id="lineage"></a>
### Where a file came from: `runner attest lineage`

Every step that makes a model or adapter file leaves a provenance record
beside it: `--rewrite` (with `--prune-experts`, `--remove-sublayer` or
`--type-plan`) writes `OUT.gguf.quant.json`, `--merge-lora` writes
`.merge.json`, `runner train` writes `.train.json` and `--context-surgery` writes
`.context.json`. Each record names its input and output files by sha256,
the options that shaped the bytes and the runner that ran it, and for each
input that was itself made by a step it links that step's record by name
and sha256. A rewrite's record also says what it did: `tensors` counts the
tensors converted and kept, and `requant_only` and `force_requant` name the
development switches when they scoped or forced the conversion. A record names every file by its base name, never by where it
sat on the machine that made it, so it can be published beside the file.
With `--sign-key` the record is signed in place, the same chain
and signature objects a receipt carries. Atomic file outputs (models, checkpoints,
receipts, signed records, snapshots, and `--report`) write to a new
`PATH.partial-<16hex>` (or `PATH.tmp-<16hex>`) temporary beside the target and
replace it cleanly; any leftover left by an interrupted process is unused and
safe to delete. Model rewrites (`--quantize`, `--merge-lora`, `--context-surgery`)
and KV snapshots stage both the artifact and its provenance record first and
publish them together under a sibling `PATH.publish.lock` file lock: if the
file system does not support locking, one warning is printed and single-writer
runs proceed unlocked (note that locking on some network shares is only enforced
per host); any other lock error refuses before touching the destination. Any
existing record is backed up to a closed `.bak-<16hex>` file beforehand so a
failed output install atomically restores the old pair in one replace and
preserves the newly written partial (named in the error); if restoring the
backup also fails, the backup is kept on disk and named in the error so the
old record stays recoverable while removing the mismatched record is attempted
(if removing that record also fails, the old output stays beside the new record
alongside the kept backup). An unlocked `PATH.publish.lock` left after a crash
is harmless and reused on the next run; a hard kill in the narrow window between
replacing the record and replacing the output leaves the new record beside the
old file, which `runner attest lineage` and snapshot loading detect as
mismatched rather than trusting.

```sh
./runner train data.txt -m base.gguf --out a.gguf --sign-key key.json
./runner -m base.gguf --lora a.gguf --rewrite merged.gguf --merge-lora --sign-key key.json
./runner -m merged.gguf --rewrite final.gguf --quant q8_0 --sign-key key.json
./runner attest lineage final.gguf --trust-key <public key>
```

`runner attest lineage` walks the chain back and prints one line per step. A link is
VERIFIED when the next step's input hash is this step's output hash, the
record is byte for byte the one the next step recorded, the output file
(where it is still on disk) hashes to its record, and the signature
verifies (by the `--trust-key` signer when one is given). A consistent but
unsigned record reads UNSIGNED; anything else is BROKEN. An input no step
on this machine made (the publisher's download, a dataset) is the chain's
ORIGIN, named by its sha256. The walk looks for each named file and record
beside the record that names it by local basename only (embedded full paths,
traversal components, `:` or Windows drives, and symlinks/reparse points or
special files on disk are intentionally refused as BROKEN rather than probed
outside the audit directory, including on older records). Diagnostics from
records, paths, and data files print every byte outside printable ASCII
(`0x20`–`0x7e`) as `%XX` (two uppercase hex digits) and a `%` as `%25`; every
other byte prints as typed, a backslash included, so a Windows path reads as
typed and a non-ASCII filename or row appears percent-escaped in error/status
output. The records alone are enough: copied together
to another folder, they verify without the model files. Exit 0 every link verified and signed,
1 consistent but not all signed, 2 broken or no record.

A receipt links the chain too. A one-shot `--record` file and every
receipt of a served answer (`--serve --record DIR`) name the model (and adapter) by
base name and sha256, and when a step on this machine made that file, the receipt links
the step's record. A receipt's model is looked for beside the receipt, then in the
working directory (a receipts folder is not where the models sit), and its step record
beside the model. `runner attest lineage run.json` starts from the answer: the
receipt's own signature, then the model and the adapter walked back
through their records to their origins.

`runner attest lineage DIR` on a receipts directory answers which file answered what.
It groups the answers by model and adapter version, shows each version's
answer count and time span, prints the order versions served in (a version
that comes back after another, `timeline: v1 x2 v2 x1 v1 x1`, is a rollback),
checks the receipt chain is continuous (a receipt removed from the middle
breaks it) and every receipt's signature, then walks each version's lineage
once. A swap set (`-m "a=...,b=..."`) or a file replaced between restarts
shows up the same way, because every receipt names the model by sha256.

What it proves is where the file came from and that nothing in between was
changed; not that the file is good. That is the evaluation's job.

<a id="evaluation-records"></a>
### Evaluations that travel with the file

`scripts/eval-record.py` turns an evaluation into a record beside the file
it judged, `<model>.eval.<kind>.json`: the model and every other input by
sha256 (linked to their lineage records), the method and its settings, the
numbers, the thresholds you set and whether they passed. `--sign-key`
signs it. Two kinds:

```sh
# fidelity: the file against a reference over a corpus (kld-compare-raw.py)
scripts/eval-record.py fidelity --model q.gguf --reference ref.gguf \
    --corpus text.txt --max-mean-kld 0.05 --min-top1 95 --sign-key key.json
```

`runner attest lineage` shows a file's evaluations beside its chain, VERIFIED or
UNSIGNED by their signature, and STALE when the file changed after its
evaluation (the record names another hash). `--require-eval fidelity`
(or `agent`) refuses to load a model without a passing, current one; with
`--trust-key` the evaluation must be signed by that key. The script exits
0 when every threshold passed, 1 when one failed (the record still says
so), 2 on an error.

## Structured output

Runner provides two sampler-level guarantees:

- `--json` or OpenAI `response_format.type=json_object` emits one valid JSON
  object.
- `--json FILE`, OpenAI `json_schema`, Responses `text.format`, and tool
  parameter schemas compile to a streaming conformance validator.

The supported schema subset covers objects, arrays, strings, numbers,
integers, booleans, null, enums, const, type unions, numeric bounds on both
`integer` and `number` (`minimum`/`maximum` and their exclusive forms; a
number's prefix is admitted only while some completion of it lies inside the
range, so an exponent that leaves it unreachable, `1e+3` under `maximum: 1`, is
refused where it is written, and a forced close completes the value inside the
declared range; a number is spelled in at most 95 characters, so a prefix is
admitted only while its completion still fits in them; under a bound, a value
below the smallest normal double, 0 < |x| < 2^-1022 (about 2.2e-308), is
refused, because parsers and float modes disagree about those values and the
answer must be the same on every platform; bounds that leave only such values
are refused as empty; a bounded number is checked against its bounds exactly,
by its digits, with no floating-point arithmetic, and reads back through the
JSON parser when the reader rounds to nearest, as the engine does; an unbounded
one is checked by the JSON parser, as before),
string
lengths and `pattern`s (below), array item/count constraints,
scalar-const `oneOf`/`anyOf`, const-discriminated object unions (below), and
the tool-discriminated object union used by agent clients. Required properties are present, unknown properties are blocked for closed
objects, and tool arguments are generated against the selected tool's schema.
Closed fixed-property objects (`response_format` `json_schema` and JSON tool
parameters alike) accept their declared properties in any order, each at most
once, enforcing required keys before closing (a forced close emits any missing
required keys in declaration order); `RUNNER_SCHEMA_ORDERED=1` restores strict
declaration key order. Over scalar literal alternatives, `anyOf` admits every value
an alternative lists and `oneOf` only the values exactly one alternative
lists, so `oneOf: [{"enum": [1, 2]}, {"enum": [2, 3]}]` admits 1 and 3; a
`oneOf` that leaves no value is refused.

A `oneOf` or `anyOf` of objects is enforced when a required `const` on one
shared property tells the objects apart: a discriminated union, the shape
Pydantic writes for `Field(discriminator=...)` and OpenAPI for
`discriminator`. Each object keeps its own properties and its own required
set, so a schema can say that `{"op": "MAP"}` takes a `fn` and one argument
while `{"op": "HEAD"}` takes no `fn`. The discriminator is the first key
Runner writes, even where an object declares it later, and everything after
it follows the object it named. `discriminator.propertyName` picks the
property when given, and must then be such a const; `mapping` adds nothing.
Other alternatives may stand beside the objects (`anyOf: [A, B, null]`).
Objects with no such property are refused by name.

Local references are inlined at compile time, the way Pydantic's
`model_json_schema()` and MCP tool definitions write them: a `$ref` to
`#/$defs/...`, `#/definitions/...` or any other JSON pointer into the same
schema (percent-encoded as a URI fragment, `#/$defs/My%20Type`, or not) is
replaced by its target, and the constraint is the target's. A tool's
`$ref`s resolve against that tool's own `parameters`. Refused by name: a
reference outside the document (`https://...`, `other.json#/...`), one that
does not resolve, a recursive one (a tree that contains itself; a grammar of
fixed size cannot hold it), `$dynamicRef` and `$recursiveRef`, and a keyword
beside `$ref` other than an annotation (`title`, `description`, `default`,
`examples` and the like). The prompt shows the tools as the client sent them;
only the constraint sees them inlined.

Object schemas may be closed fixed-property records, unconstrained open
objects, or homogeneous maps: with no declared properties (or an empty
`properties` object), a schema-valued `additionalProperties` is enforced for
every arbitrary-key value. Mixed fixed properties plus open or schema-valued
additional properties remain unsupported and are rejected rather than
silently weakened.

A `pattern` compiles one of two ways. Anchored `pattern`s of a simple shape
compile as a sequence of literal runs and repeated classes (`[...]`, `[^...]`, `\d`, `\w`, `\s` and their complements, with
escapes inside a set): `^wf_[a-z0-9-]{6,}$`, `^[A-Z]{3}[0-9]{4}$` and
`^[^\n\r]*$` all enforce, and a forced close mid-string completes to a
string the pattern still accepts. A negated or complement class admits every
non-ASCII character whole. The enforced language is the declared one
restricted to what a JSON string spells unescaped (a control character or a
quote inside a class was never producible). Every class before the last
carries a fixed count, so which class a byte belongs to follows from its
offset. An `allOf` of string constraints on a string is enforced as their
conjunction, every pattern and the tightest bounds together (Claude Code
2.1.272 declares `SendMessage.to` with two patterns). An `allOf` that wraps one
schema, with only annotations beside it and every other member constraining
nothing (`true`, or annotations only), is that schema, whatever its type:
pydantic 1.10 writes every field that references a model or an enum and has a
title, a description or a default that way. Every other `allOf` is refused by
name, among them two object members to merge (zod's `.and()`).

Every other pattern compiles to an automaton, as ECMA-262 reads it with the
`u` flag, the dialect JSON Schema names:

- **Searched.** An unanchored pattern matches anywhere in the string, so
  `b(c|d)` accepts `"abce"`; anchor it with `^...$` to describe the whole
  string. Alternation, groups, counts on groups, lazy quantifiers, `.`, and
  classes with ranges and escapes all compile.
- **Code points.** A dot, a class or a count consumes whole code points, so
  `^.{2}$` accepts `"é😀"`. `\d` and `\w` are ASCII and `\s` is ECMA's white
  space and line terminators, as ECMA has them (Python's `\d` also matches
  `٣`; ECMA's does not). A dot is any code point but the four line
  terminators.
- **Literal JSON only.** The enforced language is the declared one
  restricted to what a JSON string spells unescaped. A string under such a
  pattern admits no escape: its value is its text.
- **Legacy spellings.** A pattern the `u` flag rejects only for an identity
  escape (`\-` outside a class, `\_`, `\!`), a lone brace or a lone bracket
  (`a{b}`, `a]`, `a}`) is read as without the `u` flag (the escaped
  character, a literal brace or bracket). A strict Unicode-mode reading
  would refuse such a pattern; this reading is chosen, because every
  validator that accepts the schema gives it this meaning, and one that
  rejects it rejects the schema rather than the output. Where both readings
  accept a pattern but differ, as a dot or a negated class meeting a code
  point above U+FFFF does, the `u` meaning holds.
- **Refused by name:** backreferences, lookahead and lookbehind, `\b` and
  `\B`, `\p{...}`, named groups, inline flags, a letter escape ECMA does not
  define, a count with nothing to repeat, a malformed count (`{}`, `{,3}`,
  which Python reads as a count and legacy ECMA as text), a `$` before a `^`
  that only the empty string passes, a pattern that matches no string JSON
  can spell, and a second pattern beside one of these on the same string.
- **Exact lengths.** `minLength` and `maxLength` count code points, and a
  prefix is admitted only while some completion the pattern accepts still
  ends inside them. `^(ab)+$` between 3 and 5 code points accepts only
  `"abab"`, refuses `"ababa"` on its fifth character, and between 3 and 3 is
  refused when the schema compiles. A forced close writes the shortest
  completion the pattern accepts within the bounds.

Its limits, in one place:

- **4,096 automaton states per pattern**, refused when the schema compiles.
  A count is built by unrolling it, so a class with many UTF-8 ranges under a
  large count reaches it: `[^\s@]{1,64}@[^\s@]{1,255}` is refused.
- **64 MiB of compiled automata per compiled request** (a schema, or a
  request's tools together): the states, bitsets and length sequences of all
  its patterns, counted as it compiles and refused by name past the cap, so
  what one request can make the server hold is bounded however many patterns
  it carries. A pattern holds at most
  about 2 MiB; the largest in the JSONSchemaBench corpus holds 15.5 KB of
  lengths.
- **8 MiB per compiled schema** for the automata's cache (the transitions,
  states and length bits built so far) and their bookkeeping (slot arrays,
  hash tables), counted as asked of the allocator. Past it the cache is
  flushed and the bookkeeping shrunk to what still lives, which costs speed
  and never changes which tokens are admitted (the same output at one byte
  of cache is a test).
- **16,384 kept states per request**: the states a written document passed
  through, which copies of the validator may still hold, so no flush can drop
  them; at most 512 bytes each, so at most 8 MiB beside the cache. A pattern
  whose automaton has more distinct states than that, walked by a document
  that long, ends the request as a fault (below), never as a narrower
  document.
- **Lengths that settle within 4,096 code points**: a pattern with length
  bounds whose possible lengths keep changing past that, such as
  `^(a{97}|a{101})*$` without a `maxLength`, is refused when the schema
  compiles.

Unsupported or ambiguous constraints fail at compile/request time. In
particular, general overlapping `oneOf` branches are not tracked in parallel;
branches must diverge at a supported discriminator: a first byte, or for
objects the const-discriminated property above. This is a subset of JSON
Schema 2020-12, not full JSON Schema or GBNF.

An enum member that is a token prefix of another member (`"E"` beside
`"EAT"`, which Qwen3 spells `E`, then `AT`) is decided after the shared token,
by what the model predicts once it has written `"E`. The sampler reproduces
the model's own probabilities there, but which member wins then depends on
tokenization rather than intent: Qwen3-4B on the Windows CUDA host chose
`"E"` in 2 of 24 requests with `"EAT"` in the enum and in 24 of 24 with
`"FEED"` in its place, and at that step the legal continuations held about
1e-4 of its probability (`legal_mass` in `choice_logprobs`), because it
meant `EAST`. Spell members the way the model would say them, with no
shared token prefix (`EAST`, `FEED`). `/v1/decide` scores options whole but
gives the same ratio for a prefix pair
([measurements](docs/enum-prefix-2026-10-23.md)).

If the budget ends after a document starts, runner emits the minimal legal
suffix and reports a length finish - on the tool-call path too: a truncated
call is still returned as a parseable `tool_calls` entry, but the envelope
keeps the truncation signal (`finish_reason: "length"`, Responses
`status: "incomplete"` with `max_output_tokens`, Anthropic
`stop_reason: "max_tokens"`) so a caller knows the arguments are minimal
closures rather than the model's completed intent. If the model never starts
the document, runner returns empty content rather than inventing required
values, with one exception: on a reasoning model under a tool choice or a
schema, the reasoning channel closes at half the budget so that a call
survives, and when the model spends the rest without writing a byte of it,
the closer writes the whole call. Every value it writes, there or anywhere a
call is cut, is listed in `runner_telemetry.closure.fields` (`synthesized`,
or `completed` when the model began it), on JSON calls and on the XML-style
native calls (Qwen3-Coder's tagged parameters, Muse's atem invoke) alike, so
a client can refuse a value the model never chose. Syntax and schema shape are
guaranteed; semantic correctness and tool selection remain the model's
responsibility.

A client `stop` sequence is handled as a truncation the caller asked for. The
matched bytes are withheld from the response, as they are in unconstrained
text, and the constraint validator is truncated with them - re-seated on
exactly the document the caller received - so the minimal legal suffix
completes that copy rather than the longer one the model had reached. The
delivered document parses and conforms; `finish_reason` is `"stop"` (Anthropic
`stop_reason: "stop_sequence"`, carrying the matched string). The suffix itself
is never stop-matched: it is runner closing the document rather than model
text, and `["}"]` or `["\n\n"]` would otherwise eat the very bytes that make it
legal.

If an envelope document cannot be mapped back at all, runner reports the fault
instead of serving the raw protocol as an answer. On the OpenAI surfaces
content is empty, `finish_reason` is `"error"` with
`runner_telemetry.finish_detail: "envelope_unmapped"`, and Responses reports
`status: "incomplete"` with reason `envelope_unmapped`. A stream that ends
this way is still terminated - a terminal chunk carrying the finish reason,
then `data: [DONE]`, or Responses `response.incomplete` - so a client is never
left waiting on events that will not arrive.

Anthropic Messages reports the same fault as an **error object**, not a
`Message`. All seven of its `stop_reason` values describe a turn that
completed, so none of them can carry a generation fault; a buffered turn
answers HTTP 500 with `{"type": "error", "error": {"type": "api_error",
"message": ...}}`, which is the class the Anthropic SDKs retry with backoff,
and a streamed turn - whose 200 is already sent - terminates on the protocol's
documented `event: error` carrying the same object, in place of
`message_delta`/`message_stop`. An allocation failure during generation is
reported the same way on both, and so is a forward that failed on the device
(Inkling 2 Mini on CUDA, whose instance then computes no more rows). That one
is named as the device's, never as memory: `finish_detail: "device_failed"`,
Responses' reason `device_failed`, and a Messages error saying a retry on the
same server fails the same way. When the device fails under the prompt, before
a token is generated, every surface (completions, chat, Responses, Messages,
`/v1/decide`, `/v1/rerank`, sessions, context pins) answers HTTP 500 with code
`device_failed` rather than a context overflow, and a session that fails
during generation answers the same. A turn the device cut short writes no
`--receipts` receipt. The CLI says `error: the prompt's forward failed on the
device` or `error: generation stopped: a forward failed on the device after N
tokens` and exits 1. A forward that fails for another reason (an allocation)
says out of memory, never the device. Partial text is not returned alongside it:
unlike a budget truncation, which is a completion and keeps its content under
`stop_reason: "max_tokens"`, a fault has no `stop_reason` that would not
misstate why generation stopped. `runner_telemetry.finish_detail` rides on the
error object so the faults stay distinguishable.

A pattern's automaton that reaches its kept-state limit mid-generation (see
the `pattern` limits above) is the same kind of fault, with
`finish_detail: "pattern_limit"`. `runner_telemetry.fault` names the
pattern and the states held, the server log says it once, Responses
reports `status: "incomplete"` with reason `pattern_limit`, and Messages
answers the error object with that text as its message.

### `--top-k 40`: a faster constrained decode with different semantics

Constrained decoding pays for the sampler on every step, and several shipped
presets - SmolLM2's, llama3's, mistral's, gpt-oss's - set `top_k = 0`, which
means no truncation and a pass over the whole vocabulary. Setting `--top-k 40`
(or `"top_k": 40` per request) measured **12–27% higher decode throughput**
than the same run at the preset's `top-k 0`, on an Apple M1 with
SmolLM2-135M-Instruct under JSON- and schema-constrained decoding.

It is an option, not a default, and it is not certified. Truncating to 40
candidates **changes the sampled distribution** - it is different semantics,
not a cheaper route to the same tokens - so it stays outside the correctness
gates rather than becoming a preset value. Reach for it when decode throughput
matters more than reproducing the preset's distribution; leave it off when the
run is being compared against a reference. At `--temp 0` the question does not
arise: greedy argmax bypasses `top_k`, `top_p`, `min_p` and the repeat penalty
entirely, so the certified greedy paths are unaffected either way.

## Models and conversion

Runner accepts GGUF v2/v3. Safetensors checkpoints must be converted to GGUF
first. Standard llama.cpp multi-part sets (`<prefix>-00001-of-000NN.gguf`) load
natively from any part: every part must be present in the same directory, and
its `split.no`, `split.count`, and `split.tensors.count` metadata must agree.
Missing or inconsistent parts are refused before model binding. A part that
states a key the first part states too, and contradicts it, is from another set
and is refused by name (for example another quant of the same model split the
same way: `split GGUF part 2/3 is from another set: general.file_type 2 against 7
in part 1`). A part in llama.cpp's standard sparse layout states only the three
split keys, so nothing in it can tell another set's part: such a part is
accepted, as llama.cpp accepts it (the format carries no set identity). A split
set goes by the set's name whichever part opens it, the first part's file name
(the name the other parts are derived from), wherever the model is named:
`/v1/models`, the capabilities' `resident`,
`--score`'s `score_route.model` and `--info doctor`'s `model` (each with the
whole set's bytes), `--bench-json`'s `model`, `--decide`'s `model`, and the
load line, which names the first part and ends `| a split set of N parts`. Where
one file is named beside that file's digest, it is the part the model was
started from, the one hashed: `/v1/runner/provenance`'s `model` and the
receipts. A single file keeps its own name, also with an `--mtp-file`
companion attached. Nonstandard filenames and remote/streamed parts are not resolved
automatically; merge or rename those sets to the standard layout first.

Fetch the small test model with:

```sh
./download-model.sh
```

For manual downloads, verify both the command exit status and resulting byte
size. A partially downloaded GGUF can otherwise look like a model failure.

<a id="quick-start-source-builds-and-model-choice"></a>
### Choose a model

The [quick start](#quick-start) uses Granite 4.1 3B Q8_0. The choices below
separate a fidelity-gated starting point from a smaller smoke test and a
larger project artifact. File size is not the total RAM requirement; use
[`--info fit`](#deciding-before-you-download) for the model and context you need.
On an 8 GB Mac, a one-shot CLI run of a mapped 4B file pays about 3 GB of
page-in inside its first prompt; `--mlock` or a resident server
holds the weights.

| Model | File size | Role |
|---|---|---|
| Granite 4.1 3B Q8_0 | 3.6 GB | Quick-start choice; passes the project's measured fidelity gate. |
| Gemma 4 E2B Q4_0 mix | 2.63 GB | Smaller smoke test; **fails** the fidelity gate. |
| Qwen3-30B-A3B selective precision | 17.99 GB | Lead project artifact; passes the fidelity gate. |
| Inkling 2 Mini selective mix | 12.22 GB | The README's small quick-start file, whole on a 16 GB graphics card; passes the fidelity gate. |
| NemoChonk Nano 95B Preview | 55.11 GB | The README's large quick-start file, split between a 16 GB graphics card and about 40 GiB of host memory; not measured under the fidelity gate. |

Project artifacts have their measured status in the
[published-artifact ledger](#published-artifacts):

```sh
# the lead artifact: Qwen3-30B-A3B made by `runner derive`, 17.1 GB,
# passes the fidelity bar where the official uniform Q4_K_M fails it
./runner -hf Joakimpalm-Zen/Qwen3-30B-A3B-derive-GGUF --serve
# the fastest smoke test on a small machine, 2.63 GB: against its own BF16
# parent it agrees on 77.75% of tokens (mean KLD 0.286), a try-the-runner
# artifact, not a faithful gemma-4-E2B; its card carries the full numbers
./runner -hf Joakimpalm-Zen/gemma-4-E2B-it-Q4_0-GGUF --serve
```

The measured recommendation at 8 GB of RAM is an 8-bit small model, not a
4-bit larger one: granite-4.1-3b Q8_0 (3.6 GB, first-party IBM file) is the
smallest model that passes this project's fidelity gate against its own
BF16 parent (100% margin-qualified top-1 / 0.0024 mean KLD, 2026-08-14;
every 4- and 5-bit quant measured to date fails on distributional
distance). Its repository is a quant ladder, so the tag picks the file:

```sh
./runner -hf ibm-granite/granite-4.1-3b-GGUF:Q8_0 --serve
```

`-m` takes a file you fetched yourself; the same file, by hand:

```sh
curl -L -o model.gguf \
  https://huggingface.co/ibm-granite/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-Q8_0.gguf
```

### Requantization and expert pruning

Repack weight matrices to `q8_0`, `q4_0`, `q5_1`, `q3_k`, `q4_k`, `q5_k`, `q6_k`,
`iq3_xxs`, `iq4_xs`, `iq4_nl`, `mxfp4`, `nvfp4`, `f16`, or `bf16`:

```sh
./runner -m model-f16.gguf --rewrite model-q4.gguf --quant q4_0
```

Norms, biases, and rope factors stay f32; tensors already smaller than the
target are retained. A row a 256-wide K-quant or i-quant cannot describe
(`q3_k`, `q4_k`, `q5_k`, `q6_k`, `iq3_xxs`, `iq4_xs` need a row width divisible by 256) is written in the
32-block type of the nearest bit budget instead, reported per tensor on
stderr (`q2_k`/`q3_k` and the 1- to 3-bit i-quants to `q4_0`, `q4_k`/`iq4_xs`
to `q5_0`, `q5_k` to `q5_1`, `q6_k` to `q8_0`, the same map llama.cpp uses),
so a model with 5760-wide rows quantised to Q4_K_M comes out near its label
rather than two-thirds bf16; a row no type can describe is kept as is. MoE router weights
(`ffn_gate_inp*`) keep their source type on every path, including a
`--type-plan` that names them: the router selects which expert runs, so an
error there swaps a whole FFN, and it is a fraction of a percent of the file.
Gemma 4's per-layer embedding table (`per_layer_token_embd`, about half of an
E-series checkpoint) has no special case: it takes the target like any 2-D
weight. Measured on E2B against Google's float32 reference, the table at Q4_K
instead of Q8_0 adds 0.004 mean KLD and no margin-qualified top-1, for a file
almost a quarter smaller; a plan that wants it at Q8_0 names it
(`docs/compat-reports/gemma-4-e2b-ple-quant-2026-10-31/`).
Metadata is copied.

A `q4_0` repack is **lossless where the source is already on the q4_0 grid**,
which is the case for quantization-aware-trained checkpoints: every value is
one per-block scale times an integer code, so the answer is already in the
file. Runner recovers that scale and those codes exactly instead of
re-deriving a scale from the block's extreme value - the derived route is
correct only when a block's codes actually reach zero, and on a block where
they do not it saturates the far end of the range and changes values a pure
repack had no need to touch. A candidate is accepted only when the value the
dequantizer will produce equals the source float bit for bit across the whole
block, so a source that is not on a grid falls through to the derived scale
and its output is byte-for-byte what it was before.

`--prune-experts` rewrites stacked-layout MoE tensors using an explicit JSON
plan. It is a mechanism, not a quality claim: pruning needs a model-specific
evaluation against the unpruned parent.

```json
{"layer_0":[0,3,7],"layer_1":[1,2,5]}
```

```sh
# Prune only; surviving tensors keep their current quant type.
./runner -m model.gguf --rewrite pruned.gguf --prune-experts keep.json

# Prune and requantize the survivors.
./runner -m model.gguf --rewrite pruned-q4.gguf \
  --prune-experts keep.json --quant q4_0
```

A layer omitted from the plan keeps all experts. Invalid keys, empty lists,
out-of-range IDs, and unsupported tensor layouts fail instead of silently
producing a different model. The layer's router (`ffn_gate_inp`) and its
per-expert selection bias (`exp_probs_b`, in either on-disk spelling - the
`.weight` of the DeepSeek-style GGUFs and the `.bias` of `nemotron_h_moe`) are
sliced along with the expert banks, so the survivors in plan order become the
new expert index space with no runtime remapping. Non-uniform coverage-pruned
`nemotron_h_moe` layers resolve their expert count from each layer's router.
CUDA runs a non-uniform prune since 2026-10-31: each layer's router, routing
and expert tables take that layer's count (`make test-cuda-keepn`). A
`nemotron_h_moe` file runs its Mamba-2 and attention blocks on the device there and its
experts and their routing on the host, because its selection bias (`exp_probs_b`) has no
device kernel.
`scripts/moe-prune-plan.py` can build a plan from calibration data.
For a Qwen4 trunk, pass `--trunk-layers 40 --experts 256 --experts-used 8
--keep-mtp --keep-n 144` to require complete trunk coverage and leave the
single NextN block untouched. The tool refuses missing layers, insufficient
observed experts, invalid IDs and keep counts below the number used; tied
saliency scores rank by expert ID.

**Inkling 2 Mini (`inkling2_loop`) files.** Each expert stack has a per-expert factor
(`blk.N.ffn_gate_up_exps.scale`, `blk.N.ffn_down_exps.scale`) that the loader applies after the
decode.
- A prune slices both factor tensors with their stacks. It must leave every layer the same number
  of experts, since this loader reads one `expert_count`; any other plan is refused before writing.
- A rewrite that keeps a stack's type keeps the stack and its factors bit for bit.
- A rewrite that re-quantizes a stack folds each expert's factor into the weights in the loader's
  order, `(code * block_scale) * factor`, and does not write that `.scale` tensor.
- `--quant-error` costs those same folded rows. It counts a block inside the loop
  (`loop.start` to `loop.end`) `loop.count` times, because the block runs that many times per
  token; the bytes stay those of its one stored copy.

**A non-uniform prune describes itself with a per-layer key, and an artifact
built that way still has to say where it runs.** GGUF defines ONE
`<arch>.expert_count` for the whole model. Every prune plan now also writes
`<arch>.expert_count_per_layer`, a `u32` array with one entry per block (`0`
for a non-MoE block) holding each layer's real post-prune count; a plain
`--rewrite` carries it through and a later plan re-authors it. When a plan
leaves every MoE layer at the same new count, the global key is rewritten as
well and both agree. When layers end at different counts, or some are left
unpruned, the global key deliberately stays at the parent's number, which
remains every layer's true ceiling, and the array is the exact description.
At load Runner validates the array against every router tensor and refuses,
by name, a header that disagrees with its tensors; a file without the array
predates it and each layer's count comes from its router alone, as before.
For Qwen4 the array counts all declared blocks, including embedded NextN even
when not used for drafting. Both fit and load check those routers and expert
banks; any actual count below the checked expert count makes the geometry
unverified, even when the global count is unchanged.
**An engine that reads only the global key still mis-sizes such a file**, so
a published artifact from a non-uniform prune must state that it is
Runner-correct and untested elsewhere, in the same place it states its
fidelity; a uniform prune carries no such caveat. The key is a proposed
convention, published here so other loaders can adopt it.

### Sublayer removal

`--remove-sublayer` drops one block's attention or dense-FFN tensors from
the file, so a surgery that found a block's attention dispensable saves the
bytes and the KV cache instead of shipping a same-size file with zeroed
weights. A mechanism, not a quality claim: which block can go is a
measurement against the parent, made elsewhere.

```sh
# drop block 48's attention; survivors keep their bytes
./runner -m model.gguf --rewrite cut.gguf --remove-sublayer attn:48
# several at once, and requantize the survivors in the same pass
./runner -m model.gguf --rewrite cut-q8.gguf \
  --remove-sublayer attn:48,mlp:12 --quant q8_0
```

The absence is declared, not inferred: the writer turns the block-wide
`<arch>.attention.head_count` and `head_count_kv` (or `feed_forward_length`)
into per-block arrays with a `0` at the removed block. That is the reading
llama.cpp's own Nemotron-51B ("deci") files already use for attention-free
and FFN-free blocks, so the file describes itself in the format's existing
vocabulary rather than a private key. What goes is the branch proper: every
`blk.N.attn_*` tensor except the `attn_norm` pre-norm (projections, Q/K
norms, sinks, gates, biases), or every `blk.N.ffn_*` tensor except
`ffn_norm`. The kept norms cost kilobytes and leave the residual plumbing
identical to the zeroed form, which is what the gate compares against: a
removed block scores bit-identically to the parent with that block's output
projection zeroed, and differs from the untouched parent. The writer prints
exactly what it dropped, in tensors and bytes.

At load the arrays are validated against the bytes in both directions: a
tensor missing without a declaration is still `error: missing tensor`, and
a declaration whose tensors are still present is refused by name. A removed
attention reserves no KV rows, so the cache shrinks by that block's share at
every context length (the `-v` banner lists `sublayers removed`). The CPU,
Metal and CUDA paths all omit the branch; on CUDA the multi-sequence
microbatch declines such a file, so parallel slots decode it one at a time.
Limits, each refused rather than approximated: dense blocks only (MoE
FFNs, the hybrid SSM families, gemma-4 E-series shared-KV/per-layer
embeddings, fused-QKV exports and NextN heads are declined by name), one
head width across the file (a non-zero entry that differs from the rest is
heterogeneous geometry, not a removal). An adapter can target the
projections that remain. Runner names any missing projection when loading
an incompatible adapter. LoRA training skips removed branches and
creates adapter weights only for projections that remain.
`docs/sublayer-removal.md` has the design and the gates.

### Published artifacts

Artifacts produced by this project are published only after their stated gate
against the named parent. Read each repository's provenance before treating a
derivative as equivalent to an original checkpoint.

The standard fidelity check requires margin-qualified top-1 agreement
of at least 97% and mean KLD at most 0.05 against the named parent
over 400 teacher-forced positions, with an exact zero point. It also
reports plain top-1. The recovered Qwen4 builds use the same numerical
targets over longer windows, with [separate results for each input and KV format](docs/compat-reports/qwen4-recovered-2026-12-14/README.md).

- [Xyntetik-Kvist-14B](https://huggingface.co/Joakimpalm-Zen/Xyntetik-Kvist-14B)
  ([GGUF](https://huggingface.co/Joakimpalm-Zen/Xyntetik-Kvist-14B-GGUF): BF16,
  Q8_0, a Q5_0 mix, an IQ4_NL mix;
  [training record](https://huggingface.co/datasets/Joakimpalm-Zen/Xyntetik-Kvist-14B-training-record);
  [research checkpoints](https://huggingface.co/Joakimpalm-Zen/Xyntetik-Kvist-14B-research-checkpoints),
  weights only, to resume the training from)
  is built for one job, tool-calling agent loops on this runner from a 24 GB
  card, and is not a drop-in replacement for Muse-Glimmer-30B, for Gemma or for
  any general-purpose model (held-out KLD 0.762 against its own parent). It
  is not a quantised derivative and is not measured under the fidelity bar: it
  is a dense 14B student in the Muse-Glimmer architecture, distilled from
  Muse-Glimmer-30B and released 2026-09-28 under a preregistered five-arm gate
  (template conformance, tool-call validity, closed-loop tool tasks against the
  parent and a control, a KLD cap, a looping check). On the gate's 60 held-out
  tasks it solves 57 where the parent solves 60 and the untrained control 0;
  the card leads with its disclosures (calc is the weak kind at 12 of 15 over
  160 tasks, 7 of 160 runs end in a reasoning loop, twelve gated attempts for
  two full passes) and pins this runner from 0.5.7. Serving advice is under
  "Serving a distilled reasoning student".
- The [typed-decisions record](https://huggingface.co/datasets/Joakimpalm-Zen/Xyntetik-Typed-Decisions-record)
  is research evidence, **not a model** and no weights: TD-000 and TD-001 on
  whether Kvist-14B's `/v1/decide` probabilities can be used as decisions.
  TD-000 measured three models' probabilities and tested nothing. TD-001,
  preregistered, asked whether a log-loss LoRA of Kvist-14B beats a per-class
  temperature map by 0.05 nats on held-out ledger questions, and came out
  **inconclusive** (-0.074 nats, 95% interval [-0.128, -0.037]); the adapter
  is not distributed. The questions, every scored row, the preregistrations
  and the pinned analysis are there. Kvist collection.
- [Qwen3-30B-A3B selective precision](https://huggingface.co/Joakimpalm-Zen/Qwen3-30B-A3B-selective-attnQ8_0-expQ4_0-GGUF)
  (attention Q8_0 / experts Q4_0, 17.99 GB) **passes the bar** where the
  official Q4_K_M fails it: against Qwen's float32 reference on 2026-11-02
  over 2,000 positions, mean KLD 0.0279, top-1 93.00% and margin-qualified
  top-1 98.82% (official Q4_K_M: 0.0909 / 94.80% margin-qualified). The
  [reference run](docs/compat-reports/qwen3-30b-a3b-derive-2026-11-02/README.md)
  uses BF16 weights upcast at use in float32, CPU scoring and token-id
  matching. Built from a byte-verified first-party Q8_0 source with
  `--type-plan`; the exact plan is on the card.
- [Qwen3-Coder-30B keep-120](https://huggingface.co/Joakimpalm-Zen/Qwen3-Coder-30B-A3B-Instruct-keep120-Q4_K_M-GGUF)
  (expert-pruned, 17.5 GB) **passes both the original and the current
  bar** - the only published artifact to clear the original bar unaided.
- [gpt-oss-20b-keep30-MXFP4](https://huggingface.co/Joakimpalm-Zen/gpt-oss-20b-keep30-MXFP4-GGUF)
  (11.5 GB, 32-to-30-expert derivative) **does not pass the current
  bar**; its originally published number did not reproduce and the card
  leads with the measured status. Kept published as a near-miss with its
  numbers in the open.
- [gemma-4-E2B-it Q4_K_M/Q4_0 mix](https://huggingface.co/Joakimpalm-Zen/gemma-4-E2B-it-Q4_0-GGUF)
  (2.63 GB) is the smoke-test artifact from the quickstart: fails the
  fidelity bar (the card carries the dual-column numbers) and remains the
  fastest way to try the runner on an 8 GB machine.
- [NVIDIA-Nemotron-Nano-9B-v2 Q8_0](https://huggingface.co/Joakimpalm-Zen/NVIDIA-Nemotron-Nano-9B-v2-Q8_0-GGUF)
  (8.81 GB) is not a bar-gated derivative but the first **Mamba-2 hybrid
  (`nemotron_h`)** artifact the runner supports - a plain, near-lossless Q8_0 of
  NVIDIA's base, quantised by the runner's own Q8_0 writer (a port of ggml's
  reference algorithm). Against NVIDIA's float32 reference it reads **100% margin-qualified
  top-1 at Q8_0** (100 positions, the golden pass of 2026-09-07; llama.cpp also
  100%, with the runner's mean KL the lower); second column, 5/6 greedy
  token-identical vs llama.cpp b10353 (the sole miss a quant-noise near-tie). NVIDIA Open Model License; the card leads
  with the tool-calling differentiator.
- [gemma-4-31B-it, attention block 48 removed](https://huggingface.co/Joakimpalm-Zen/gemma-4-31B-it-attn48-removed-Q4_0-GGUF)
  (17.58 GB, Q4_0) is the first **sublayer-removal** artifact: one attention
  sublayer physically dropped from Google's QAT Q4_0 release, declared with
  the per-block zeros of `--remove-sublayer`. It frees 64 MiB of KV cache at
  4k context and 512 MiB at 32k, plus 74.3 MB of file, and tracks its parent
  at clean KLD 0.0223 on 44,413 held-out positions (measured 2026-08-30 on
  the identical zeroed form, carried over by bit identity 2026-09-04). It
  loads only in this runner from the 0.4.7 release on, CPU path, and
  llama.cpp refuses it by name; the card says so beside the numbers.
- [Muse-Glimmer-30B surgical Q4_K](https://huggingface.co/Joakimpalm-Zen/Muse-Glimmer-30B-Surgical-Q4_K-GGUF)
  (14.61 GB, 4.75% of the decoder removed and healed, quantised by the
  runner's own quantiser) and
  [surgical Q8_0](https://huggingface.co/Joakimpalm-Zen/Muse-Glimmer-30B-Surgical-Q8_0-GGUF)
  (27.58 GB, 6.34% removed: the FFN sublayers of layers 4, 7, 9 and 48) both
  **pass the bar** against the unmodified BF16 parent on a held-out split
  (Q4_K 97.74% / 0.04810, Q8_0 98.34% / 0.03883). Their provenance and
  method are the
  [surgery report](https://huggingface.co/datasets/Joakimpalm-Zen/Muse-Glimmer-30B-surgery-report),
  nine preregistered runs on one frozen 30B model; the cards say where the
  fidelity bar does and does not transfer to public benchmarks.
- **Qwen4-35B-A3B with recovered scales.** [v7U](https://huggingface.co/Joakimpalm-Zen/Qwen4-35B-A3B-IQ2_S-IQ3-mix-recovered-GGUF)
  uses IQ2_S and IQ3 routed experts (36.58 GB on disk).
  [v9A](https://huggingface.co/Joakimpalm-Zen/Qwen4-35B-A3B-IQ3-640K-recovered-GGUF)
  uses IQ3 throughout the routed experts (37.08 GB). It spends 480 MiB more
  on weights and lowers mean KL on all six [paired comparisons](docs/compat-reports/qwen4-recovered-2026-12-14/README.md).
  Only v9A with F16 KV on 32K code met both fidelity targets. Both builds
  are text-only. Download both parts of the chosen build into one directory.
  The 21.77 GB Q8_0 embedding table stays on the host. Allow additional RAM
  for the paged cache and runtime buffers.

  Runner defaults to a 33,215-token cap. For the tested v9A configuration,
  run from the download directory with `runner` on your path.

  ```sh
  MODEL=Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00001-of-00002.gguf
  RUNNER_QWEN4_CTX_CAP=1048576 RUNNER_GPU_FALLBACK=fail \
    runner -m "$MODEL" --gpu auto -b 64 -t 16 -c 640000 --kv fp4 --serve
  ```

  For v7U use `Qwen4-35B-A3B-IQ2_S-IQ3-mix-recovered-v7U-00001-of-00002.gguf`
  and `-c 1048576`. Check the log for `G=40/40 full=1` and `QSA K/V paged`.
  Both configurations fit an RTX 5060 Ti 16 GB with less than 75 MiB to spare
  in Runner's budget. Reduce `-c` if placement differs. These runs verified
  capacity and short generation. Scoring covered up to 32,773 predictions.
- **Inkling 2 Mini, selective precision.** The [12.22 GB file](https://huggingface.co/Joakimpalm-Zen/Inkling-2-Mini-selective-Q6_K-expIQ3_XXS-mix-GGUF)
  is made to run whole on a 16 GB CUDA card at a 102,400-token context with
  a q8 K/V ring (Runner's 1.24.0 release or later). It **passes the bar** against the
  publisher's float32 reference over 1,991 positions a corpus on the CPU
  route: 0.0326 mean KLD, 92.92% top-1 and 98.94% margin-qualified top-1 on
  raw text, and 0.0199 / 95.73% / 99.15% on chat
  ([record](docs/compat-reports/inkling2-mini-selective-q6_k-expiq3_xxs-mix-2026-12-08/README.md)).
  The [14.30 GB file](https://huggingface.co/Joakimpalm-Zen/Inkling-2-Mini-selective-Q6_K-expNVFP4-mix-GGUF)
  keeps 33 of the publisher's 40 NVFP4 expert stacks byte for byte, for a
  64K context: 0.01968 / 94.27% / 99.47% on raw text and 0.00920 / 97.44% /
  99.83% on chat, measured on a pre-release build
  ([record](docs/compat-reports/inkling2-mini-selective-q6_k-expnvfp4-mix-2026-12-01/README.md)).
  Both text GGUFs pair with an `inkling2v` `--mmproj` for multimodal input.
  CUDA (`RUNNER_INKLING2_CUDA=0` forces CPU) and macOS 15+ Metal are both
  selected by default under `--gpu auto`. llama.cpp also loads both files;
  each card carries the recorded comparison.
- [NemoChonk Nano 95B A7B Preview, Q8_0 with MXFP4 experts](https://huggingface.co/Joakimpalm-Zen/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-GGUF)
  (55.11 GB) is **not measured under the fidelity bar**: the publisher's
  float32 comparison is owed. Against an independent CPU float32
  implementation that read the publisher's checkpoint, 1,976 of 2,047 top
  predictions agreed on a 2,048-token sample, with mean KLD 0.003425. Text
  only, one stream at a time. On a 16 GB RTX 5060 Ti with a 64 GB host, 60
  of each layer's 512 routed experts sit on the card and the tested placement
  needs roughly 40 GiB of host memory; one session reached 262,144 tokens
  and retrieved three planted values
  ([record](docs/compat-reports/nemochonk-2026-12-18/README.md)).
- [Cloudflare Clef IQ3_S with a recovery adapter](https://huggingface.co/Joakimpalm-Zen/Cloudflare-clef-IQ3_S-recovered-GGUF)
  is a research artifact that **does not meet the bar**: 0.0736 mean KLD and
  95.6% margin-qualified top-1 against the base file's 0.0879 and 94.0%.
  The repository holds the full decision model (the IQ3_S backbone with
  Clef's own BF16 decision head), the text-only backbone and a rank-16 LoRA
  adapter trained by distillation from the BF16 parent. With the adapter,
  92.95% of 2,000 typed decisions get the parent's answer (92.25% without).
- [gemma-4-31B-it made by `runner derive`](https://huggingface.co/Joakimpalm-Zen/gemma-4-31B-it-derive-GGUF)
  (22.0 GB) **passes the bar** against Google's float32 model on one text
  over 3,600 positions: mean KLD 0.0354, top-1 96.81% and margin-qualified
  top-1 98.66%. No task benchmark was run; the card leads with its weakest
  number.
- [Qwen3.8-27B GSQ-RCO IQ3_S, recovered scales](https://huggingface.co/Joakimpalm-Zen/Qwen3.8-27B-GSQ-RCO-IQ3_S-recovered-GGUF)
  (11.77 GB): it reads 0.41 mean KLD against Qwen's float32 reference, 8x
  the bar, and is a learned derivative, not a faithful quantization. It is
  ISTA-DASLab's GSQ-RCO IQ3_S file, whose codes and scales were fitted on
  calibration data, with every quantised block's fp16 scales retrained by
  distillation against the BF16 parent (same integer codes, layout and byte
  length). Against the reference it reads 0.4119 / 85.04% margin-qualified
  in the house window and 0.4084 / 86.12% at positions 4000-5999. The
  unmodified source reads 0.5616 / 82.48% and 0.4718 / 86.36%, so the
  recovery moved the file toward the parent. Both predict the corpus better
  than the parent does (perplexity 21.54 and 53.48 against 73.29). The
  earlier reading, 0.0450 / 97.80% against our BF16 GGUF on 500 short
  Wikitext-2 prefixes, holds for those positions only
  ([R4.32 report](docs/compat-reports/r4.32-qwen38-iq3s-reference-2026-11-04/README.md)).
  Evidence and code:
  [scale-recovery dataset](https://huggingface.co/datasets/Joakimpalm-Zen/Qwen3.8-27B-GSQ-RCO-scale-recovery-evidence).
- [Muse-Glimmer-30B surgical 6.34%, Q4_K with recovered scales](https://huggingface.co/Joakimpalm-Zen/Muse-Glimmer-30B-Surgical-6p34-Q4_K-recovered-GGUF)
  (14.61 GiB) closes the gate the surgery study left open: the 6.34% model
  failed at plain Q4_K (0.05815) and passes with retrained scales (0.04949,
  97.90%). Preregistration, four-arm scores, logs and code:
  [scale-recovery dataset](https://huggingface.co/datasets/Joakimpalm-Zen/Muse-Glimmer-30B-scale-recovery-evidence).
- Measurement reports over third-party artifacts, no weights republished,
  every measured file bound by SHA:
  [Hermes-4-14B quant fidelity](https://huggingface.co/datasets/Joakimpalm-Zen/Hermes-4-14B-quant-fidelity-report)
  (the 4-bit size threshold and the split story), the
  [Qwen3 speculative pair](https://huggingface.co/datasets/Joakimpalm-Zen/Qwen3-speculative-pair-report)
  (measured draft acceptance, and why the engine's printed tok/round must
  not be tuned on), and the two Mamba-2 hybrid support reports -
  [granite-4.0-h-small](https://huggingface.co/datasets/Joakimpalm-Zen/granite-4.0-h-small-runner-report)
  (`granitehybrid`, 3/5 greedy-identity at the noise floor) and
  [Nemotron-3.5-Lightning-30B-A3B](https://huggingface.co/datasets/Joakimpalm-Zen/Nemotron-3.5-Lightning-30B-A3B-runner-report)
  (`nemotron_h_moe`, 4/5) - each carrying its measured-envelope manifest. Two
  frontier reports (2026-08-20, no weights republished - nothing cleared the
  bar AND beat upstream): the
  [Lightning-30B prune frontier](https://huggingface.co/datasets/Joakimpalm-Zen/Nemotron-3.5-Lightning-30B-A3B-prune-frontier-report)
  (keep-126 passes at 99.50%/0.026; the plan is published, the 1.37% saving was
  not worth an artifact) and the
  [Muse-Glimmer-30B quant frontier](https://huggingface.co/datasets/Joakimpalm-Zen/Muse-Glimmer-30B-runner-quant-frontier-report)
  (Meta's own Q4_K_M passes the bar; six runner plans measured, none beat it -
  stated openly).
- [Xyntetik-Blad-Genesis-0.7M](https://huggingface.co/Joakimpalm-Zen/Xyntetik-Blad-Genesis-0.7M)
  and its [training record](https://huggingface.co/datasets/Joakimpalm-Zen/Xyntetik-Blad-Genesis-0.7M-training-record)
  are a research artifact at toy scale, **not a Runner model**: no GGUF,
  PyTorch on CPU only, with a small `run_example.py`. They hold 686,756-parameter
  program-proposal cores (3 seeds x 160, 320 and 640 iterations) trained from
  scratch with no human text. A tiny model trained only on its own executed
  programs beat the best blind search at equal executions on a synthetic list
  DSL; every self-improvement mechanism tested failed once its cost was
  counted (one host). The record is the full preregistered GENESIS I record
  (18 studies, 1,407 files, 655 MB); start with `GENESIS-I.md`. Apache-2.0.
  Collection: [Xyntetik Research: GENESIS](https://huggingface.co/collections/Joakimpalm-Zen/xyntetik-research-genesis-6abcfa50b6707dec9bfee356).
- The [GENESIS existence record](https://huggingface.co/datasets/Joakimpalm-Zen/Xyntetik-Genesis-Existence-record)
  is research evidence, **not a Runner model** and no weights: the
  preregistrations with every amendment, the reports, the experiment code
  and every counted run of GE-001 to GE-014, failures included. GE-002
  failed its preregistered pass on both limbs (a hand-written homeostat
  outlived the learning subject) and GE-003 was inconclusive. Same
  collection.
- The [GENESIS genome record](https://huggingface.co/datasets/Joakimpalm-Zen/Xyntetik-Genesis-Genome-record)
  is research evidence, **not a Runner model** and no weights: "the
  language is the genome", the restarted GENESIS thesis, with its prior-art
  review, the soup of self-copying programs whose instruction set is itself
  part of the genome, and its first kill test GK-001 with every run.
  Replicators arose and lasted at both soup sizes; the mutable language gave
  no efficiency gain (the one definition that lasted deletes instructions,
  and its carrier costs 37% more per copy), and that half was stopped. Same
  collection.

The account is organised for a reader who has never seen
it: weightless reports are Hugging Face **Datasets** (every one linked above, plus
the [Qwen3-4B tool-use training record](https://huggingface.co/datasets/Joakimpalm-Zen/Qwen3-4B-ToolUse-LoRA-training-record)
extracted from the adapter repository), every model card opens with a
release or research-artifact status block, and seven collections tell the
story: [Runner Releases](https://huggingface.co/collections/Joakimpalm-Zen/runner-releases-6aa98baaed03bba0e8a561ae), [Model Surgery and Scale Recovery](https://huggingface.co/collections/Joakimpalm-Zen/xyntetik-research-model-surgery-and-scale-recovery-6aa98bab0ecb9723f310c770),
[Pruning and Quantization Frontiers](https://huggingface.co/collections/Joakimpalm-Zen/xyntetik-research-pruning-and-quantization-frontiers-6aa98badc3307048c060ebe2), [Runner Compatibility Reports](https://huggingface.co/collections/Joakimpalm-Zen/xyntetik-research-runner-compatibility-reports-6aa98baf2859827a8d866165)
[LoRA Training on Quantized Weights](https://huggingface.co/collections/Joakimpalm-Zen/xyntetik-research-lora-training-on-quantized-weights-6aa98bb02859827a8d86618c),
[Kvist: distilled agents](https://huggingface.co/collections/Joakimpalm-Zen/xyntetik-kvist-distilled-agents-6ab9f930af19ca84df9ebf6b) and [GENESIS](https://huggingface.co/collections/Joakimpalm-Zen/xyntetik-research-genesis-6abcfa50b6707dec9bfee356). The retired Model-typed copies
of the reports stay up with a pointer to the canonical dataset.

### Nano Compact on Apple Silicon

The [Compact repository](https://huggingface.co/Joakimpalm-Zen/NemoChonk-Nano-95B-A7B-Preview-Compact-GGUF) contains two text models. Download the
file you want and pass its path to `-m`. **N4B** (54.41 GB) keeps its MTP
block and works back to Runner's 1.30.0 release. **H104** (39.74 GB) reduces host
memory at the cost of more device memory and slower generation, and loads
directly in Runner 1.31.0 (the patch on the card is for pre-1.31.0 source
revisions only).

```sh
./runner -m NemoChonk-Nano-95B-A7B-Preview-MXFP4-IQ3-H104.gguf \
  --gpu auto -c 250000 -b 256 --hot-experts 104 --no-mtp --serve
```

H104 uses one Metal slot. In each of 28 routed layers the first 104
experts stay on the GPU and the remaining 408 use mixed IQ2 and IQ3
weights on the CPU. Runner reads the split from the file if you omit
`--hot-experts`. H104 has no MTP block. CPU-only runs, CUDA, other splits,
PCIe streaming, adapters and training are unsupported. Keep warm sharing off.
The [measurements](https://huggingface.co/Joakimpalm-Zen/NemoChonk-Nano-95B-A7B-Preview-Compact-GGUF/blob/main/evaluation.json) use a 250,000-token
capacity and a 2,048-token input. Full-window retrieval remains untested.

Run `python3 scripts/check-nano-compact.py ./runner MODEL_DIRECTORY` with
both files to check placement and refusals. Add `--reference DIRECTORY`
to score against the independent CPU float32 causal reference built from
the publisher weights. Supply `nemochonk-2048.ref.json`, its logits file
and `gold-prefix-2048.txt` together. This check covers the stored expert
layout within the existing Nano architecture.

## Support matrix

`runner --info caps` publishes the architecture IDs admitted by the current binary.
Open the architecture table below for model-specific paths and limitations.

**Model support.** Which files Runner validates, and when each one was
last validated, is a separate question, answered in
[model support](docs/model-support.md): one list, with a dated mark per
backend from each file's last validation run (nothing is re-tested per release
or on a schedule). It is not this
matrix's claim about what loads, it never removes a loading path in 1.x, and it
is not a statement about a model's answers.

**Metal quant-type coverage.** Both a matvec and a matmul kernel exist for
every type the Metal backend loads: `q2_K`, `q3_K`, `q4_0`, `q4_1`, `q5_0`,
`q5_1`, `q4_K`, `q5_K`, `q6_K`, `q8_0`, `iq4_nl`, `iq4_xs`, `mxfp4`, the
codebook i-quants (`iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`,
`iq3_s`), `f16`, `bf16` and `f32`. `q4_1`, `q5_0`, `q5_1` and `q5_K` gained
their `k_mm_*` on 2026-10-21; until then they prefilled through the matvec,
three to five times slower on an Apple M1. Metal supports the dense `qwen35` Gated DeltaNet
hybrid, the dense Mamba-2 hybrids (`granitehybrid`, `nemotron_h`) and
the gated shared expert in `qwen35moe`. For `nemotron_h_moe`, Metal
runs both routed and shared squared-ReLU experts with up to 512 experts
per layer. Metal supports latent projections and expert widths
that vary by layer. Q4_0 and Q5_0 experts can use grouped matrix
multiplication during prefill. IQ2_XXS experts use matrix-vector
products for prefill and decode. The loader checks the architecture and the weight type of
each projection before placing a model on Metal.

For Qwen3.5 and its MoE variants, Clef, Granite H, Nemotron-H and
LFM2, Metal keeps all recurrent layers on the same backend. A positive
`--gpu N` below the model's layer count selects CPU execution.
`--info fit` reports this and gives the layer count for full offload.

A **sharded** GGUF takes a full Metal offload directly: each part's mapping
gets its own tensor-boundary wraps, gated byte-identical to both the CPU path
and the single merged file (`make test-metal-split`; measured on a real
2-part 86 GB set). A partial `--gpu N` split of a sharded set refuses to
CPU — merge to one file with `--rewrite OUT --quant keep` first if a layer
split is what you need. The loader accepts both duplicated-metadata shards
and the standard compact form where only part one carries model metadata;
explicit contradictions between parts are still rejected.

The loader rejects a GGUF whose tokenizer vocabulary has more entries than
its embedding/output rows, before scoring or serving can index past the
logits buffer. Extra padded weight rows beyond the tokenizer vocabulary
remain supported.

Sparse-MoE expert matvec kernels cover `q2_K`, `q3_K`, `q4_0`, `q4_K`,
`q5_K`, `q6_K`, `q8_0`, `mxfp4`, `f16`, and `f32`. This list is narrower than
the dense quant list: a type needs a dedicated indirect expert kernel, not
merely dense matvec/matmul support.

<details>
<summary>Architecture-by-architecture support and pinned evidence</summary>

| GGUF `general.architecture` | Notes |
|---|---|
| `llama` | Llama-style dense families with family tokenizers/templates. Mistral v0.1 to v0.3 and SmolLM2 files declare `llama`. |
| `stablelm` | StableLM 2 uses LayerNorm with learned weights and biases, plus Q, K and V biases. CPU and Metal support inference and LoRA training. Metal stores each LayerNorm weight and bias together and runs the training weight products with `--train-gpu`. CUDA builds serve StableLM on the CPU. |
| `mistral3` | Ministral 3, Devstral Small 2 and Magistral Small 1.2 (text). Runner applies the attention temperature `1 + beta * ln(1 + floor(pos / original_context))` to Q after RoPE in every layer. This requires the original context length. YaRN reads `rope.scaling.yarn_log_multiplier`. On Metal, `tests/test_mistral3.py` checks batched scoring across temperature changes, serving an adapter and four LoRA updates against CPU. The F32, Q8_0, Q4_K and Q6_K fixtures exercise scoring and training. |
| `qwen2`, `qwen3` | QKV-bias and per-head-QK-norm variants. |
| `qwen35` | Dense Qwen3.5/3.8/Ornith Gated DeltaNet plus full attention; CPU, CUDA and Metal. On Metal the whole model runs on the device (its logits within reduction-order rounding of the CPU's, `make test-metal-qwen35`, and Qwen3.5-0.8B Q8_0's greedy text identical); a model that does not fit whole runs on the CPU there. With full offload, the adapter and a single NextN draft block can run on Metal. Qwen3.8-27B (tokenizer 0/721 after the `qwen35` rule learned `[\p{L}\p{M}]+` runs; its NextN block feeds `--draft mtp`; its own `qwen38` chat template with the reasoning-effort preamble, `reasoning_effort` xhigh/medium/low honoured); evidence in `docs/granite-42-qwen38-cert-2026-09-06.md`. CPU recurrent folds support speculative decode, grammar fast-forward, and exact shared-prefix restore. A recurrent instance forks an exact shared-prefix hit on the CPU and on CUDA, where the device fold moves through the host (R4.26.7; checked live on Qwen3.5-4B, the forked answer identical to a cold one); its own turn mark resumes the next request at the prompt boundary on CPU and CUDA alike; a CUDA-resident recurrent layer runs speculative decode (per-row recurrent checkpoints restore a partially accepted round) and declines grammar fast-forward; a Metal-resident one runs speculative decode by rolling back to the round's start and re-folding the kept rows (`--draft lookup`; its rows byte-identical to plain decoding, `make test-metal-qwen35`). |
| `qwen35moe` | Qwen3.5 and Qwen3.6-35B-A3B and the models built on them (Ornith-1.5-35B-A3B, Sage-A1.5, occamy-1.0, MiniCPM-V-4.7-35B-A3B's language model): `qwen35`'s Gated DeltaNet and gated attention with 256 routed experts (softmax, top-8, renormalized) and a sigmoid-gated shared expert on every block. CPU, CUDA and Metal. CUDA since R4.27 A2: `make test-cuda-qwen35moe` holds it to the CPU's logits at 1e-5 on toy models, and Qwen3.6-35B-A3B's file runs with every block on the device ([the record](docs/compat-reports/qwen35moe-cuda-2026-11-05/README.md)). The Metal gate checks full and partial rotary embeddings, including Q8_0 and Q4_K expert projections (`make test-metal-qwen35moe`). [Ornith Q8_0](docs/compat-reports/metal-training/ornith-1.5-35b-a3b-q8_0/README.md) runs all 40 blocks on Metal but exceeds the publisher divergence limit on CPU and Metal over 2,000 positions. See the [support table](docs/model-support.md#overview) for individual files. Its NextN block (an attention block with the trunk's MoE FFN) feeds `--mtp`. LoRA training on the CPU and with `--train-gpu` on Metal: adapters on the Gated DeltaNet projections and the attention, the backward through the frozen router, experts and gated shared expert (`make test-gates-core-run`'s finite-difference lines with routing pinned; `tests/test_qwen35moe_train.py`). Checked against transformers' float32 `Qwen3_5MoeForCausalLM` on a converted random model ([the record](docs/compat-reports/qwen35moe-toy-2026-10-30/README.md)); file rows follow. |
| `clef` | Cloudflare's Clef decision models (Cloudflare/clef on Qwen3.8-27B, Cloudflare/clef-flash on Qwen3.5-9B): the `qwen35` backbone plus the joint schema head, served at `POST /v1/systemone` and `--systemone FILE` ([Clef decisions](#clef-decisions-v1systemone)). Text input only; a request with images or videos is refused. Gold against the publisher's `joint_schema_model.py` in `docs/clef-admission-2026-10-16.md`. |
| `qwen4exp` | Qwen3.8-Flash-Next and Qwen4-35B-A3B text exports: hyper-connection streams in place of the norms, the PLE n-gram block, Gated DeltaNet (its output gated by sigmoid), gated attention with Qwen4's sparse attention (QSA) on CPU and CUDA (including paged sparse-attention K/V when VRAM is tight and sparse attention on the MTP draft head matching CPU), 256 experts top-8 with a gated shared expert. A text export of a checked geometry (Qwen4-35B-A3B) runs unasked on both CPU and CUDA up to 33,215 tokens; any other geometry, or a device backend without checked QSA, stays behind `RUNNER_ALLOW_UNVERIFIED_QWEN4` until its own check. Opt-in Metal also runs weight products, attention, and the DeltaNet recurrence. See Qwen4 below. |
| `qwen3moe` | Fused and legacy split sparse-MoE layouts on CPU/CUDA; supported fused layouts on Metal. |
| `k2-horizon` | IFM K2-Horizon, the dense members (0.9B, 3.7B, 7B): a llama-shaped decoder (GQA, SiLU MLP, NeoX rope, untied head) whose RMSNorms normalise the hidden vector in `attention.group_norm_groups` equal slices before one full-width weight (the 7B uses 4, the 0.9B 1); tokenizer pre `k2-horizon`. CPU and Metal support grouped RMSNorm for inference and LoRA training. Metal applies the same groups during partial offload and fused decoding. CUDA builds use CPU inference for grouped files. The family's larger members (per-head QK norms, an attention output gate, routed experts, value experts) are refused by name. |
| `spark2_5` | XHToken Spark 2.5 and 2.6 (X2.5 and X2.6, 1.7B and 4B): a dense transformer with Q, K and V fused in `attn_qkv`, a 512-token sliding window on three of every four layers, NeoX rope at different widths and bases on the two layer types, a per-head sigmoid output gate and a gated exact-erf GELU; tokenizer pre `spark2_5`; its own `spark` and `spark25` chat templates. It runs on the CPU, Metal and CUDA. Metal has no erf, so its exact GELU computes erf by Abramowitz and Stegun 7.1.26 (absolute error at most 1.5e-7), where the CPU and CUDA use erff ([the record](docs/compat-reports/spark2_5-gpu-2026-10-30/README.md)). Runner trains and serves LoRA adapters on the Q, K and V slices of `attn_qkv`, the attention output and the FFN. Training differentiates through the frozen per-head gate. Use `--train-gpu` for Metal weight products. |
| `flint` | RecursiveSI flint (39.8B). All 49 blocks have QK norms and learned attention sinks. The sliding blocks use a 513-token window and NeoX RoPE. The other blocks have full attention without RoPE. Runner checks that the two layer patterns agree. After two dense blocks, the router selects 6 of 256 experts by sigmoid score and renormalizes their weights. The shared expert also runs on every token. Metal runs the router and Q4_1 experts. An optional `exp_probs_b` bias affects selection only. `tests/test_flint.py` compares F32 and Q4_1 fixtures to CPU and checks the 512-expert device limit. CUDA builds run this model on CPU. LoRA training covers attention and the two dense feed-forward blocks. The router and the routed and shared experts stay frozen. Use `--train-gpu` on Metal to offload Q4_1 weight products. Attention with sinks runs on the CPU during training. |
| `mellum` | JetBrains Mellum2.x: `qwen3moe` attention and router (64 experts, top-8, no shared expert) with a 1,024-token sliding window on three of every four layers and YaRN on the full layers only; tokenizer pre `mellum2` is the SmolLM split; its own `mellum` chat template. CPU, CUDA and Metal; CUDA runs its MoE on the scalar route (the tensor-core and grouped routes are not measured for this family). Metal runs every expert type the published files carry on the device, the Q5_0 and Q5_1 down banks included (`make test-metal-mellum` holds the three files' mixes to the CPU's logits on fixtures). Admitted 2026-10-29; the publisher Q4_K_M fails the 0.05 bar against its BF16 parent on both Runner and llama.cpp (the file, not the engine); the publisher's Q8_0 (12.9 GB) and bartowski's Q5_K_S (8.96 GB) pass it, and the record is in `docs/model-support.md`. |
| `deepseek2` | DeepSeek-V2 (measured: DeepSeek-V2-Lite-Chat, 15.7B, 64 experts, top 6): multi-head latent attention, absorbed by default. Q comes from `attn_q` (or `attn_q_a` -> norm -> `attn_q_b`); one latent and one rope key per token come from `attn_kv_a_mqa`, the latent is RMS-normed and decompressed per head by the unsplit `attn_kv_b`, and the cache holds one 576-wide head per token: [k_pe \| normed latent], read by every query head as K and V. Q per head is [q_pe \| k_bᵀ q_nope] (kv_b's k-rows weighted by q_nope), and each head's output latent goes through kv_b's v-rows, dequantized at load, to `attn_output`. `RUNNER_MLA_NAIVE=1` keeps the publisher's naive form: heads `key_length` wide (Q, K as [pe \| nope], V as [v \| 0], the value width packed before `attn_output`). The softmax scale is the publisher's mscale² / sqrt(`key_length`), YaRN on every position, then a leading dense block, softmax routing without renormalisation and gated shared experts. Tokenizer pre `deepseek-llm` is the publisher's sequence of isolated splits (0 of 721 corpus segments and 0 of 99,442 vocabulary entries differ from its tokenizer); chat template `deepseek2` (conformant, 16 of 16 token-identical). Against the publisher's float32 `modeling_deepseek.py` the Q8_0 reads mean KLD 0.0100, margin-qualified top-1 100% (llama.cpp 0.0155 / 99.54%). That read is the naive form; the absorbed form is not distinguishable from it at positions 4000-5999 (mean KLD 0.01286 against 0.01285, Wilcoxon p 0.095, McNemar p 1.0). The split `attn_k_b`/`attn_v_b` layout is unsupported. DeepSeek-V2-Lite supports [LoRA training](docs/lora.md) on CPU and with Metal weight products. Training uses the naive MLA cache and freezes the router and experts. The split query projection (`attn_q_a`, `attn_q_b`) cannot train. An adapter names MLA's own projections, `attn_q` (a file without q-lora), `attn_kv_a_mqa`, `attn_kv_b` and `attn_output`, plus the dense blocks' FFN, each checked against its base tensor's shape (an `attn_k` or `attn_v` name is refused); the absorbed form cannot carry an adapter on `attn_kv_b`, so a load that serves one (`--lora`, `--serve` with `--adapter`, `--info adapter`) takes the naive form and says so, and plain inference keeps the absorbed form. A fixed `--lora` adapter runs on the CPU and on Metal. Per-request `--adapter` routing requires `--gpu off` ([tests](tests/test_lora_deepseek2.py): the adapter scores as its merged weights within 1e-4 on both, both scoring routes on Metal); a CUDA build refuses it on the device (`--gpu off` serves it). CUDA runs both forms on the device, the absorbed one by default. Against the CPU on the Q8_0, gpu-identity's pinned-routing arm reads 1.9e-5 of the logit range in each form (limit 1e-3). Metal runs both forms and preserves the router's unnormalised top-k probabilities. The absorbed form uses one KV table when K and V share a format. The [tests](tests/test_deepseek2.py) compare both forms with the publisher's math, check cache growth and verify CPU handoff. The q-lora pair still runs on CPU with a reason. Certified (R4.4.5 step d) on two of mradermacher's static files in the default form: the Q8_0, the fidelity file (0.0094 / 100% on the CPU, 0.0096 / 100% on CUDA), and the Q6_K, the smallest to pass the bar (0.0293 / 98.61%, 0.0296 / 98.61%); the Q5_K_M (0.0704 / 96.76%) and the Q4_K_M (0.188 / 90.28%) miss it. |
| `gemma3` | Regular and QAT layouts, sliding-window attention, sandwich norms. The 27B (62 blocks) scales attention by its config's `query_pre_attn_scalar`, which is n_embd / n_head (168), not its 128-wide heads; every other size uses the head width (`tests/test_attn_scale.c`). |
| `gemma4` | Heterogeneous attention, thinking channels, E-series, supported dense/MoE layouts, and the family's native tool protocol. Both E-series export shapes load. A layer at or past `block_count - attention.shared_kv_layers` computes no K and no V (it attends over the cache an earlier layer filled), so the current quantized exports - the ggml-org Q4_0, Google's own QAT Q4_0 and the community QAT F16 - omit `attn_k.weight`, `attn_v.weight` and `attn_k_norm.weight` on exactly those layers: 666 tensors on E4B where the BF16 export has 720. Those three are optional on the shared-KV tail and still required on every KV-owning layer, where a missing one is refused by name. |
| `phi3` | Fused QKV and gate/up tensors, LongRoPE factors, chosen per sequence as the publisher's code chooses them: a sequence of up to the model's original context (4,096 tokens on Phi-3.5) rotates with the short factor set, a longer one with the long set from its first token. A prompt longer than that is fed on the long set; a sequence that grows past it during generation has its positions computed again under the long set, once (one prefill of the original context's length, not interruptible), and a later shorter prompt keeps none of those rows (`prompt_reuse` `rope_set`). On the CPU, the Apple GPU and CUDA (CUDA's weight set holds both sets' tables and each slot reads its own, R4.40.2). A draft model keeps one set too. On CUDA several slots of such a model share one device microbatch, each column rotated with its own set's table (R4.40.3); on the Apple GPU they decode one by one, not in a device microbatch. For Phi-3.5-mini past 4,096 tokens, prefer Q8_0. In [114 sampled predictions](docs/model-support.md#phi-3.5-mini-instruct-q4_k_m) from a 6,200-token input, Q8_0 matched all 84 high-margin choices from Microsoft's float32 reference on CPU and Metal. Q4_K_M matched 79, below the 97% threshold. |
| `nemochonk` | [Compact H104](#nano-compact-on-apple-silicon) is limited to one Metal slot with host experts. Other NemoChonk Nano text GGUFs use the Tekken v15 tokenizer and can pair with a Pixtral `--mmproj` GGUF for vision and joint Vision LoRA. One stream at a time on CPU, supported CUDA hardware (`sm_120+`) or Metal; GPU acceleration is selected by default (`--gpu off` forces CPU). Optional three-token drafting with `--draft mtp`. Fixed `--lora` and per-request `--adapter` deltas run on the CPU route and directly on the device on both `sm_120+` CUDA and Metal, and `runner train` trains text and joint multimodal adapters with cross-entropy (`--train-gpu` runs Q8_0, BF16 and selected MXFP4 expert weight products on Metal, plus vision base GEMMs on CUDA and Metal). See the LoRA guide for the projections. |
| `kimi` | Moonshot AI Kimi-K3.1-Pro (`kimi_k31` / `kimi_k31_text`): 93 layers (69 Kimi Delta Attention linear-attention blocks, 24 Gated DSA top-2048 absorbed NoPE MLA blocks, AttnRes 12-layer block mixers, `SiTU(4.0, 25.0)` activations, and 896-expert top-16 Stable LatentMoE) with `kimi-k2` BPE pre-tokenization, `kimi-k3` XTML chat/tool templates (`<|end_of_msg|>`), and optional `kimi-k3` (`MoonViT-V2` + `PatchMergerMLPV2`) `--mmproj` multimodal vision + Vision LoRA (`runner derive -m <Kimi-K3.1-Pro-dir> -o <stem>-mmproj-BF16.gguf`). Runs on CPU and CUDA (`sm_86+`, with native NVIDIA Blackwell `sm_120a` `mxf8f6f4.block_scale` Tensor Core GEMM plus device KDA and Gated DSA prefill acceleration) across single-file and multipart `<stem>-00001-of-000NN.gguf` artifacts (including RAID-free multi-directory shard lookup and multi-lane `.kmstripe` / mirror `io_uring` striping via `RUNNER_KIMI_STRIPE_DIRS`) with horizontal Protected Spine VRAM placement (with clean host `mmap` page deduplication), layer-major prompt prefill (`N > 16`), 128-slot LBA-sorted 4,096-byte aligned `O_DIRECT` `io_uring` cold expert streaming (supporting typed GGUF cold bundles, sub-`IQ3_XXS` Hadamard + 2-stage Gosset `Dual-E8` capsules, zero-copy Direct-to-LRU DMA, and lossless 12-bit chunked rANS cold capsules), unequal per-layer DDR5 `W-TinyLFU` expert caching (plus optional `RUNNER_KIMI_WORKSET` persistent working-set startup pre-warm), dual-stream CUDA + work-stealing CPU FreeToken dual-bus splitting, embedded 5-layer `Kimi-K3.1-Pro-DSpark` parallel speculative drafting (up to `W = 16` / 15 chained drafts per sweep) with 3-slot + compact 16-row input-replay KDA recurrent rollback, and CPU LoRA cross-entropy training (with CPU, CUDA, and Metal vision encoder execution). Metal builds fall back cleanly to the CPU route for the `kimi` text backbone. |
| `inkling2_loop` | Inkling 2 Mini, text path (plus optional `inkling2v` `--mmproj` vision and Vision LoRA): both CUDA (`RUNNER_INKLING2_CUDA=0` forces CPU) and macOS 15+ Metal run by default under `--gpu auto`, auto-selecting `q8` KV at `-c >= 32768` (`32k`) when `--kv` is omitted, and serving fixed `--lora` and per-request `--adapter` updates on the device. Speculative decoding and the shared prefix cache are unavailable. [Placement, adapter limits and evidence](#inkling-2-mini). |
| `gpt-oss` | Attention sinks, alpha-sigmoid GLU, expert biases, MXFP4 experts. The YaRN ramp follows OpenAI's reference, whose correction range is not rounded (`"truncate": false` in the model's config; transformers' default and llama.cpp round it; `tests/test_rope_yarn.c`, anchored on tables computed from the reference formula). The cross-engine figures in this row predate the ramp correction. Tokenizer exact (0/721 differential) and chat renders the real Harmony format (analysis channel as `reasoning_content`); cross-engine greedy identity remains inside the model's own measured KV-precision sensitivity envelope rather than certified. CPU and Metal LoRA training adapt attention projections. The gradient passes through the frozen router and biased experts with a clamped GLU. Both published files remain outside the fidelity bar. |
| `apertus` | xIELU FFN on CPU, CUDA and Metal. Metal supports LoRA weight products with `--train-gpu`. |
| `afmoe` | Arcee Trinity runs on CPU and Metal. CUDA builds report the unsupported combination of gated attention and sparse MoE and serve it on CPU. The [September 2026 measurements](docs/golden-pass-2026-09-07.md) found about 0.045 mean KLD and 98.53% margin-qualified agreement against Arcee's float32 reference for Trinity Nano BF16 over 2,000 positions. The cause of the gap remains open. On small F32 and Q8_0 models, `tests/test_afmoe.py` checks independent expert choices and compares scores while replaying the same choices on CPU and Metal. LoRA training differentiates through the normalization after combining the routed and shared experts. Use `--train-gpu` for Metal weight products. |
| `muse-glimmer` | Meta Muse Glimmer 30B, text path: gated attention, QK and sandwich norms, SWA with NoPE globals, softcapped logits. CPU, CUDA and Metal. See the [Metal inference, training and tool checks](docs/model-evidence.md#muse-glimmer) for four 30B files. No vision encoder. Native atem definitions/results, recipient-constrained generation, truncation recovery, multi-call mapping, and buffered/SSE parsing are implemented and selected automatically for tool requests. The reference template's `reasoning_strength` kwarg (low, medium, high; absent renders high) is honoured on the chat surface, `reasoning_effort` is accepted as the cross-family spelling, and a system prompt that carries the directive itself keeps it (the reference's normalisation of "reasoning effort" to "reasoning strength" and skip of its own line are reproduced). Bare tool names render as the reference's namespace patterns by default; `bare_recipients` / `--bare-recipients` selects the verbatim rendering of Meta's discussion #60 (see "Muse recipients line"). Meta’s INT4-Q4_K and Unsloth’s UD-Q5_K_XL and Q8_0 files for Muse-Glimmer-1.5 share the [publisher’s template](#muse-glimmer-15-template). Runner defaults to 4,096 tokens. The fit check accepts their declared 1,048,576-token limit. Numerical accuracy at that length remains unverified. When the file declares `vocab_size`, it must match the embedding row count. |
| `granite` | IBM Granite dense (3.x/4.1/4.2): the four muP scalars (embedding, fixed attention, residual, divided logit), read from the header (4.2 ships them all at 1.0). CPU, CUDA and Metal. Measured 2026-08-11; evidence in `docs/model-evidence.md#granite`. Granite 4.2 (3B, 8B) admitted 2026-09-06 with its `granite-docling` pre-tokenizer and its own `granite42` chat template (ChatML, `<think>`, function-XML tools); evidence in `docs/granite-42-qwen38-cert-2026-09-06.md`. granitemoe is a separate arch id and not admitted; granitehybrid is admitted separately, below. |
| `granitehybrid` | Granite-4 h-series: a Mamba-2 selective-SSD recurrence (causal conv1d + the input-dependent state-space scan, with the gated RMS norm) interleaved with GQA attention, the layer type read per-layer from the `attention.head_count_kv` array (0 ⇒ recurrent); the attention layers are NoPE (`rope.scaling.finetuned=false`); the four granite muP scalars. Both published FFN layouts are supported: dense h-micro has a gated MLP on every layer and runs on CPU, CUDA and Metal (on Metal the whole model on the device, its logits within reduction-order rounding of the CPU's, `make test-metal-mamba2`; a fixed `--lora` adapter runs on Metal with the model, while a partial layer request keeps the entire model on CPU); sparse h-tiny and h-small have a routed MoE FFN plus an always-on shared expert without a gate, which has no device path: a full CUDA offload runs them on the CPU, and `--cpu-moe` (or `--cpu-moe auto`) runs attention and Mamba-2 on CUDA with every expert bank on the host (granite-4.0-h-tiny Q4_K_M: mean NLL within 5e-7 of the CPU's, the CPU's greedy text). The dense h-micro CUDA path is CPU-token-identical over 600/600 greedy tokens with per-run mean |Δlp| ≤ 0.000024 (max per-position 0.000422); evidence and raw probes are archived in Shade (`research/runner-engine/archive/runner-docs-2026-10-13b/`). Against IBM's float32 reference (the golden pass of 2026-09-07 ([`docs/golden-pass-2026-09-07.md`](docs/golden-pass-2026-09-07.md)), granite-4.0-h-micro, 2,000 positions) margin-qualified top-1 is 100.00% at bf16 and 94.36% at Q4_K_M (llama.cpp 100.00% and 93.67%, not a significant difference), and the runner is the closer engine on per-position KL at both tiers. Second column, llama.cpp: the sparse h-small CPU path was verified against llama.cpp b10353 at both Q4_K_M and Q8_0: greedy output is token-identical on deterministic prompts (a 256-token completion matches byte-for-byte) and holds at the quantisation noise floor elsewhere, where the divergences are synonymous-phrasing near-ties, not wrong math. Re-verified at higher precision (Q8_0, 2026-08-19): the sole non-empty divergence is a single-token near-tie whose top-2 candidates the runner and llama.cpp rank identically to within ~0.03-0.09 nats (an argmax coin-flip), with the runner's full top-5 logit distribution matching the oracle's - so the Mamba-2 math is correct and the Q4_K misses were pure noise floor, the same envelope noted for gpt-oss. Chunked-scan prefill: the token axis is tiled into chunks (~256), the per-head SSD recurrence runs in parallel across heads within a chunk and the SSD state + conv ring are carried across chunk boundaries - bit-identical to the serial per-token sweep (a pinned `make test` gate holds chunked == serial across chunk sizes) and ~1.8x faster prompt throughput on a long prompt (measured on granite-4.0-h-small Q8_0, 264 tokens). `XR_SSM_SERIAL=1` forces the serial reference path. The recurrent-state cache seam is wired: the fixed-size fold is snapshotted/restored on a rewind, and stored beside the KV in the prefix cache so an exact CPU prompt-prefix hit restores it in a memcpy rather than recomputing the recurrent layers. CPU speculative decode and grammar fast-forward use a per-round fold checkpoint; a CUDA split is admitted only while every recurrent layer remains host-resident. On Metal the dense h-models run whole on the device (`make test-metal-mamba2`). |
| `nemotron_h` | NVIDIA Nemotron-H (Nemotron-Nano-9B-v2): a Mamba-2 selective-SSD recurrence interleaved with GQA attention and dense MLP blocks, where each block is EXACTLY ONE of three kinds (SSM \| attention \| MLP), typed per-layer off `attention.head_count_kv` (0) and `feed_forward_length` (0). NON-MoE and no muP scalars - unlike granitehybrid; the MLP is a gate-less squared-ReLU FFN (`down(relu(up(x))^2)`), attention is NoPE (`rope.scaling.finetuned=false`), and the SSM uses a GROUPED scan (`ssm.group_count=8`): B/C are shared across groups of heads and broadcast (group g covers heads [g·H/G, (g+1)·H/G)) - the same grouped scan `nemotron_h_moe` (Nemotron-3.5 Lightning) also uses - here first proven WITHOUT MoE, and admitted WITH MoE in the row below. CPU and **CUDA**: the Mamba-2 SSD scan, causal conv1d, gated RMS norm and squared-ReLU FFN all have device kernels, and full 56-layer offload is **greedy byte-identical to the CPU path** on the real Nano-9B-v2 Q8_0 (3 prompts x 48 decode steps plus an 88-token multi-tile prefill; re-verified independently post-merge at 32 tokens). Device prefill currently runs the per-token loop (correct, unoptimized). On Metal the whole model runs on the device (the scan, the conv, the grouped norm and the squared-ReLU MLP; logits within reduction-order rounding of the CPU's on the fixtures, `make test-metal-mamba2`); a fixed `--lora` adapter runs on Metal with the model, while a partial layer request keeps the entire model on CPU. Against NVIDIA's float32 reference (the golden pass of 2026-09-07 ([`docs/golden-pass-2026-09-07.md`](docs/golden-pass-2026-09-07.md)), 100 positions; the 2,000-position rerun did not finish) margin-qualified top-1 is 100% at bf16 and at Q8_0 for both engines, and the runner reads the lower mean KL at both (0.0027 and 0.0041 against llama.cpp's 0.0031 and 0.0054). Second column: verified against llama.cpp b10353 on the real Nemotron-Nano-9B-v2 at Q8_0 (same GGUF both engines, CPU): 5/6 greedy completions byte-identical (including both 256-token generations); the sole miss is a single-token near-tie where both engines share the same top-3 candidates and llama.cpp's own top-1/top-2 gap is ~0.075 nats (an FP-summation-order coin-flip), i.e. the quantisation noise floor, not wrong math. Chunked-scan prefill (the grouped scan tiled into chunks, parallel across heads within a chunk, SSD state + conv ring carried across chunk boundaries), bit-identical to the serial per-token sweep and pinned chunked == serial in `make test`; the recurrent-state cache seam is wired (fold snapshotted/restored on rewind, and stored beside the KV so an exact CPU prompt-prefix hit restores it in a memcpy). CPU speculative decode and grammar fast-forward use the per-round fold checkpoint; full GPU offload and partial splits with a CUDA-resident recurrent layer decline them. |
| `nemotron_h_moe` | NVIDIA Nemotron-3.5-Lightning-30B-A3B: `nemotron_h` with the dense squared-ReLU MLP replaced by a gate-less squared-ReLU **MoE** (128 experts / 6 used, no gate branch) plus an always-on **gate-less shared expert**; the router is the publisher's sigmoid (`NemotronHTopkRouter`: a sigmoid over the router logits, selection biased by `e_score_correction_bias`, the selected weights normalized and scaled by `expert_weights_scale`, 2.5 in the published files), which the GGUFs do not declare (no `expert_gating_func` key; llama.cpp hardcodes it). **Until 2026-11-03 Runner routed it with a softmax, wrong on every file since Runner's 0.2.0 release**: on the real Q8_0 a perplexity of 18.31 where llama.cpp reads 11.73. Same three-way block typing, grouped scan (`n_group=8`), and NoPE attention as `nemotron_h`. On Metal, the grouped scan, sigmoid router, routed experts and shared expert run on the device for supported weights. On CUDA, the default split keeps routing and experts on CPU. See the [support table](docs/model-support.md) for per-file measurements and publisher comparisons. Teacher-forced against llama.cpp `73a43d1`'s Q8_0 logits on positions 2000-3108 (both contexts identical; CPU): Runner's Q8_0 perplexity 11.83 against 11.73, top-1 agreement 95.8%, KL(llama.cpp top-20 to Runner) mean 0.010, p99 0.080; chunked scoring the same (11.84, 95.9%). Over the whole 8,102-position corpus Runner's Q8_0 reads 11.55 (19.72 before the fix) and the Q4_0 11.47. One tokenizer difference on that corpus: the text `[INST]` is the special token in Runner and the publisher's tokenizer and plain text in llama.cpp. The greedy comparison recorded before the fix (4 of 5 byte-identical) was taken under the softmax and is withdrawn. Chat template: its own `nemotron35` family (Granite 4.2's template with Qwen3-Coder's nested-XML tool declarations), conformant to the file's own template in 22 of 22 cases, text and tokens. Nemotron 3.5 Super and Bolt use LatentMoE. CPU and Metal run the routed experts at `moe_latent_size`, between `ffn_latent_down` and `ffn_latent_up`. The router and shared expert keep the model width. CUDA falls back to CPU for these layouts. Check `--info fit` for fallback on a particular file. Bolt also varies its experts by block: each block's router gives its expert count, and `expert_feed_forward_length`, an array, its width. `expert_used_count` is an array there too, and a file whose blocks disagree on it is refused by name (none published does). |
| `lfm2`, `lfm2moe` | Liquid LFM2 and LFM2.5: short-convolution layers interleaved with GQA attention, typed per layer off the `attention.head_count_kv` array (0 ⇒ convolution). A convolution layer is `in_proj` into B, C and x, B·x through a causal depthwise convolution over `shortconv.l_cache` taps (no bias), C gating the result, then `out_proj`; its recurrent state is the convolution ring alone, so the fold seam (snapshot, rewind, prefix-cache restore, the speculative round checkpoint) is the Mamba-2 hybrids' with no scan state beside it, pinned bit-identical to a cold decode in `make test`. Attention layers carry per-head QK RMS norms and NeoX rope; the final norm is `token_embd_norm` and the output is tied. `lfm2moe` replaces the FFN past `leading_dense_block_count` blocks with sigmoid-routed experts and a selection bias. Tokenizer pre `lfm2` is the Llama 3 split, BOS on (the publisher's tokenizer.json adds it); template family `lfm2` with its Python call list (`lfm2_python`). `lfm2` runs on the Apple GPU where its layer weights are mostly Q4_K by bytes, the shape measured there: LFM2.5-350M and 1.2B Q4_K_M on an Apple M1 prompt 2.73x to 3.00x and decode 1.59x to 2.61x faster than the CPU. On the Q8_0 files the Metal decode was only 1.17x to 1.23x faster: the CPU's Q8_0 dot runs near the memory bandwidth the GPU decode also runs at. So under the automatic choice every other type stays on the CPU, and the route line says why; `--gpu N` asks for the Apple GPU by name for any type its kernels serve. Set N to at least the number of layers. A smaller count keeps the entire model on CPU, as shown by `--info fit`. `lfm2moe` takes the Apple GPU only when `--gpu N` asks for it (its speed there is unmeasured). CUDA takes neither yet; both say so by name. Against LiquidAI's float32 parents: LFM2.5-1.2B-Instruct Q8_0 0.0042 mean KLD / 99.0% top-1, LFM2.5-350M Q8_0 0.0081 / 95.3%; the publisher's Q4_K_M files fail the bar in Runner and in llama.cpp alike (1.2B 0.115 and 0.119, 350M 0.874 and 0.924). `lfm2moe` against transformers on a converted random model: max \|Δlog p\| 5.2e-4 with the f16 KV cache. Record: `docs/compat-reports/lfm2.5-reference-2026-10-30/`. |
| `olmo2` | OLMo 2 and OLMo 3: CPU yes, Metal yes, CUDA yes; CPU LoRA training yes, Metal `--train-gpu` yes, CUDA training refused. Post-norm-only blocks and full-width QK RMS norms. [File evidence and limits](#olmo-2-and-olmo-3). |

</details>

#### Qwen4 (`qwen4exp` text exports)

- **Routes and geometries.** Both the CPU route (`--gpu off`, or a machine with no device this build can use) and
  the CUDA route are checked against the publisher's reference for the checked geometries, today Qwen4-35B-A3B's;
  fine-tunes and quantized files of it share the geometry (layer count and types, widths, heads, experts and top-k,
  the indexer, the hyper-connection streams, the DeltaNet sizes and the vocabulary), and such a file runs on CPU or
  CUDA up to 33,215 tokens without any setting. Any other Qwen4 text export is refused on every route with a message
  saying its geometry is not a checked one, and any device backend without checked QSA stays behind the switch.
  `RUNNER_ALLOW_UNVERIFIED_QWEN4=1` runs either for developer tests.
- **Metal inference.** On macOS 15 or later, `--gpu auto` selects Metal for
  Qwen4 text exports. Metal runs weight products, attention over the selected K/V rows, and the
  DeltaNet recurrence. Weight buffers wrap the GGUF mappings, including
  split trunks and companion heads. The host computes sparse selection, PLE
  lookup, convolution and normalization, and manages KV, recurrent state,
  and MTP verification through shared memory. The CPU route's context and
  geometry gates also apply. The fit report charges Metal's private
  workspace for each slot in the unified-memory host estimate. `--cpu-moe`
  keeps routed expert products on the host. The score's route record counts Metal's products,
  attention and recurrence (`metal_projections`, `metal_qwen4_attention`,
  `metal_qwen4_deltanet`) and the host's share of the route's work
  (`host_projections` and `host_qwen4_attention`). Host work includes products
  without a device kernel, routed experts kept on the CPU by `--cpu-moe` and
  attention evaluated on the CPU for a `RUNNER_DEBUG_ACT` trace.
  A device startup failure uses
  the CPU route. A Metal attention execution failure stops the request.
  For LoRA, Metal applies the adapter updates alongside the base
  projections. Each serving slot owns its device copies. If a pair
  cannot be allocated, the CPU computes that update. A device execution
  failure stops the request. Check `backend_detail` for the
  [device and host call counts](docs/lora.md) (`lora=dev:N,host:M`).
  [Metal validation](docs/compat-reports/inkling2-qwen4-metal-2026-12-12/README.md)
  records the files, context and comparison. The four Qwen4-35B-A3B files
  in that report passed the Metal chat smoke at context 512. The recovered
  [v7U](docs/model-support.md#qwen4-35b-a3b-iq2_s-iq3-mix-recovered)
  and [v9A](docs/model-support.md#qwen4-35b-a3b-iq3-640k-recovered)
  files also passed the chat and LoRA checks. For each file, CPU and
  ordered Metal agreed on all 1,023 scored positions but missed both
  publisher fidelity targets. `scripts/qwen4-metal-check.py --model FILE --out RECORD`
  selects this route explicitly with `RUNNER_QWEN4_METAL=1`. Flash Next
  requires this setting. On the [four-part Flash Next export](docs/model-support.md#qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head),
  also pass `--env RUNNER_QWEN4_METAL_CPU_ORDER=1` to reproduce the CPU
  scores in both scoring modes. The publisher comparison missed both
  fidelity targets on CPU and Metal.
  The script records the digest of each part and
  checks the build, CPU and Metal scores in both scoring modes, device
  placement, forced expert offload and the memory estimate against actual
  allocations. Use `--row ID` to verify each part against the roster.
  Optional checks cover a publisher reference (`--score-ref`), MTP drafting,
  LoRA serving and training. The training check requires every weight on the
  device, identical CPU and Metal losses and byte-identical adapters.
  Pass `--env RUNNER_QWEN4_METAL_CPU_ORDER=1` to check CPU-order products
  and recurrence with f16 or f32 KV. In this mode `host_qwen4_dn_gates` counts host gate pairs
  per token and head. The default computes these on the device.
  `metal_qwen4_deltanet` counts device recurrence calls in both modes.
  In CPU order, Metal computes attention scores and weighted values.
  `metal_qwen4_attention_exact` counts those tiles. The CPU runs softmax
  using its own exponential function. `host_qwen4_attn_softmax` counts
  these rows and `host_qwen4_attn_softmax_qsa` counts the sparse subset.
  The default runs softmax on Metal. CPU order targets agreement within
  one scoring mode. Single-row and batched CPU scores can themselves differ.
  Run `--self-test` to verify how the script interprets the results.
- **Device PLE.** Portable `T3=1` CUDA builds on x86 with the supported BF16
  projection kernels can run Layer 1 PLE on the device during single-token
  decode. Runner stages the token and host Engram rows together. Prefill and
  speculative verification use host PLE. Fit reserves the device PLE buffers
  only when they fit after the full model has been placed.
- **Fit accounting.** With `--mtp`, the host estimate includes the predictor's own sparse index
  in addition to the trunk's. CUDA placement prices both HC output projections and the distinct
  predictor projections once, with the separately uploaded norm tables. Device placement remains
  an estimate, not an allocation or a long-context admission guarantee.
- **Sparse attention.** Every fourth block is gated attention with Qwen4's indexer. A query attends the
  top_k / 4 highest-scoring complete groups of 4 tokens (512 of them on Qwen4-35B-A3B), plus every token of its own
  incomplete group. Below that many groups it attends everything, which is why a context up to top_k is dense.
  - The indexer runs on CPU and CUDA, admitted up to 33,215 tokens: the longest context checked against the
    publisher's reference so far. On CUDA this includes automatic paged sparse-attention K/V when resident K/V would
    not leave enough VRAM (verified bit-identical to resident across all 40 layers and all 10 QSA layers through the
    full 33,215-token cap, past the 16,384-row staging-buffer wrap), and sparse attention on the MTP draft head
    (`--mtp`) matching the CPU route. Paged placement includes the bound indexed NextN head: its KV rows live on
    the host and share the bounded staging pool. During sparse single-token decode, compatible layers reuse
    staged complete groups. Misses and incomplete tails use one packed host upload and one device scatter per layer.
    When every attention block is indexed, the attention scratch is sized by the selected tokens rather than the full
    context. Longer contexts stay gated until their own paging and placement evidence exists.
  - On long texts the deep layers amplify rounding differences even when every routing choice is the same, so two
    correct runs can differ at late positions. Measured on a 32,768-token text: with the same choices imposed, two
    implementations' deep-layer activations differed by up to a few percent late in the text, while their output
    distributions stayed within a KL divergence of 1.3e-7 at every position on CPU; on CUDA at 33K context, deep
    layers (23..39) show a directly measured 1.95x median (2.32x mean across 74 measured group-score cases) wider
    float32 score spread against the publisher's reference than CPU (4.6x mean replay output KLD, still 400x below
    1e-7 with zero top-1 flips across 76,217 scored positions; unimposed 33K runs read 1.74x-1.76x CPU's mean KLD
    with 99.85%-99.99% top-1 agreement where the reference margin is at least 0.5 nat). The publisher's own
    reference code, run three times on one machine, differed between runs by a mean KL divergence of up to 2.3e-5,
    with the same top token at 99.98% of positions.
  - On CUDA, checked exports run up to the same 33,215-token cap as CPU. Where a device backend takes the model
    without checked QSA, the context is held to top_k (2,048) and `--gpu off` admits more. The Metal route retains the host sparse-attention cap.
    A device backend that declines the model or fails to start leaves it on the CPU route.
  - Session images and the prefix cache are refused while the index lives beside the KV rows, because they carry
    the rows and not the index.
- **Ties.** The publisher ranks with `torch.topk`, whose order among equal values is not specified. Runner's rule is
  the lower index:
  - a group equal to the cut's score is kept lowest index first;
  - the router selects its 8 experts on the float32 softmax probabilities (the publisher's own domain), with a tie
    going to the lower expert index.
  - A tie exactly at a cut is rare (two in 39,410 group cuts of one 5,992-token text) and is where the two can part.
- **The scores' arithmetic.** A group's score is computed in one fixed order on every build: each head's dot product
  by the canonical kernels' eight-lane tree with fused multiply-adds, the heads summed in order, then a division by
  the square root of the width. It lives in one strict function (`src/qsa_score.c`, built with fast math and
  contraction off), so the same queries and keys select the same groups on a native, release or T3 build. The
  queries and keys themselves come from the rest of the forward, whose last bits can still differ between builds.
- **The DeltaNet output gate.** Runner gates the DeltaNet's normed output with sigmoid on this architecture, as the
  Qwen4 config states (`output_gate_type: sigmoid`). A GGUF has no key that says which gate its checkpoint used, so a
  checkpoint trained with another gate would load and run wrongly with nothing in the file to catch it. Read the gate
  type from the checkpoint's own config before trusting a new one.
- **Tokenizer.** `tokenizer.ggml.pre = "qwen4"` is the publisher's tiktoken split: the qwen35 split, with neither the
  NFC step Qwen's tokenizer.json applies nor its merge rule (a pre-token that is a vocabulary entry is read whole).
- **Content rule.** A control token's spelling in text is ordinary text, as the publisher's encoder reads it (its
  `tokenize_segment(allow_special=False)`). That holds in message content and in raw text alike: `--score`, raw
  prompts, raw completions and training text. Control tokens enter only through the template's own structure; a
  caller who wants control ids passes ids (`--score-ids`, or an array of ids as a completion's `prompt`).
- **Chat template.** Runner renders the publisher's chat encoder (`encoding_qwen4.py`), not the Jinja template
  embedded in the GGUF, which the publisher marks as an approximation for other runtimes. A message whose content
  is several text parts is tokenized part by part, as the encoder does. The embedded template joins the parts first,
  so the ids can differ where two parts meet. A client that wants the joined reading sends one part.

Admission remains layout-specific: an unsupported split expert layout, a
non-SiLU MoE outside gemma-4's dual-branch form, or an architecture-specific
tensor arrangement is refused even when the architecture ID is listed. The
always-on shared expert (Qwen2-MoE/DeepSeek form: a dense FFN over the same
normed input, summed with the routed output, optionally gated) is **supported**
and is what afmoe uses; its width and tensors are shape-checked at load, and
`expert_shared_count` set without the tensors present is an error rather than a
silently dropped branch.

| Area | Current support |
|---|---|
| File format | GGUF v2/v3, mmap/file-mapped host weights, including standard local multi-part sets. |
| Tokenizers | SPM and byte-level BPE with llama, qwen2/qwen35, smollm, afmoe, tekken, llama4/gpt-4o, Gemma, and GPT-2-family (including `granite-docling`) pre-tokenization rules. The qwen2 and qwen35 tokenizers apply the NFC normalizer Qwen's `tokenizer.json` declares, so decomposed text (`e` plus U+0301) tokenizes as the publisher's tokenizer does; a `clef` file uses Clef's own qwen2 split although its GGUF declares `qwen35`. |
| Quantizations | `--info caps` lists the admitted tensor formats: the k-quant and legacy families plus MXFP4, NVFP4 (two-level, with its per-tensor scale companion applied) and the codebook i-quants (IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS). CUDA and Metal serve these dense formats. Metal checks per-tensor scales and expert layouts separately and names unsupported tensors on fallback. |
| Transformer | RMSNorm, adjacent-pair and NeoX RoPE, grouped-query attention, SwiGLU/GELU/xIELU family paths, tied embeddings, dense and selected sparse MoE. |
| Sampling | Greedy, temperature, top-k, top-p, min-p, repeat penalty, stop strings, JSON/schema constraints, speculative decoding. A NaN logit (a defect upstream) gets no probability in any build; if every candidate is NaN, the lowest id is returned and the sampler says so once. |
| Context | Batched prefill, f16/q8 KV, linear/YaRN/llama-3 scaling, automatic extension. |
| Serving | Chat Completions, Responses, legacy completions, embeddings, Anthropic Messages, SSE, parallel slots, model swap, prefix reuse. |
| Provenance | Replay-verifiable transcripts; Ed25519- or ML-DSA-44-signed, chained receipts with a one-exit-code verifier; OpenSSF Model Signing verification of the loaded GGUF (key method, P-256/384/521). |

Not implemented: Vulkan; TLS/auth; remote bind; remote/streamed GGUF parts; the
`qwen2moe` architecture ID;
Prism ML's rotated-basis ternary files (`prism.hadamard.*`, the
Ternary-Bonsai-2 GGUFs: refused at load, since they would run but answer with
garbage without the runtime rotation); Mamba/Jamba; MTP/NextN draft-head consumption on a partial CUDA
split or with more than one predictor block (`--draft mtp` serves the single-block
case on the CPU, on CUDA with the whole trunk on the device, and on Metal: the
head's block on the device beside a whole-model trunk, or on the Qwen4 products
route with its projections and attention on Metal; the run's `mtp-head:` line
counts where the head's work ran, the host's share and failures included; without
the flag the tensors load and are skipped, so dense decoding is unchanged);
OMS model signatures by the certificate or keyless (Fulcio/Rekor) methods, or
with shard or BLAKE serialization (reported as unsupported, never as
verified); full GBNF; document inputs;
hosted tools; response persistence; or parallel tool calls on the Responses and
Messages surfaces (Chat Completions supports it, buffered and streaming).

### OLMo 2 and OLMo 3

`general.architecture = olmo2` covers OLMo 2 and OLMo 3. Both run on the CPU,
Metal and CUDA, and serve LoRA adapters. LoRA training runs on CPU and
Metal. With `--train-gpu`, Metal computes the weight products in CPU
order. Attention uses the host KV cache. Add `--kv-f32` to `runner train`
to keep f32 rows as in the gradient tests. CUDA training for these
architectures remains unavailable because its training attention uses
f16 rows. See the [file results](docs/model-support.md#olmo-2-0425-1b-instruct-f16)
for the backends verified on each model.

Since R4.50.9 (#1026) and R18.12.1, CUDA `olmo2` tensor-core prefill is on by
default for `Q8_0`, `Q4_K`, `Q6_K`, and `Q5_K`; other olmo2 quant types stay
scalar until measured, and `RUNNER_CUDA_I8` stays opt-in
([the rows](docs/tc-promotion-evidence.md#olmo2-q4_k-q6_k-q5_k-r18121-2026-11-27)).

| CPU forward | Metal forward | CUDA forward | CPU LoRA training | GPU training |
|---|---|---|---|---|
| Yes | Yes | Yes | Yes | Metal matched the CPU adapter bytes in `tests/test_olmo2_cpu.py`. CUDA training is unavailable. |

The blocks have no attention or FFN pre-norm. Each branch reads the residual,
then its output is RMS-normalized before the residual add. Q and K each have
one RMS norm over the whole projection, before RoPE. OLMo 2 has full attention
on every layer. OLMo 3 uses sliding attention on three of every four layers
(the GGUF's per-layer bool pattern, or that default when it is absent), with
unscaled RoPE at the global base. Only the full-attention layers use YaRN.

A non-default YaRN `attn_factor` is refused by name: the publisher and GGUF
conventions differ there. A file declaring experts is refused; OLMoE is a
separate architecture, and the expert paths do not implement these blocks.

Compact KV cache equality across backends has a limit. The generated-file
CPU/Metal checks hold q8, k8v4 and fp4 at batches below 8 and in decode. At
larger direct-model batches the CPU's f32 tile sums in another order, and fp4
KV can turn those differences into whole quantization steps. The engine's
CPU prompt prefill uses its batch product route at every width above one;
this gate does not claim that compact KV gives the same bits across engines
or backends. Use the default f16 KV cache for the published admission read.

OLMo 3 Think uses the publisher's native chat template, including its
`functions` and `function_calls` string fields, `environment` role and
`<think>` generation prompt. Runner refuses modern OpenAI `tools`,
`tool_calls` and `tool` messages by name rather than translating or silently
dropping them. OLMo 2 1B Instruct uses its own native `olmo2` template (16/16 cases in text
and tokens); modern OpenAI tool requests are refused. The base file has no
claimed chat protocol, and its numerical evidence is disclosed separately.

The publisher's float32 reference is the headline; llama.cpp on the same
files and positions is the second read. The [admission record](docs/compat-reports/olmo2-admission-2026-11-24/README.md)
names both configurations, the bar and the limits.


### Inkling 2 Mini

`general.architecture = inkling2_loop` runs the fast text path on CUDA by
default under `--gpu auto` when a CUDA build and usable GPU are present; set
`RUNNER_INKLING2_CUDA=0` or `--gpu off` to keep it on the CPU
(`RUNNER_INKLING2_ROUTE=reference` always stays on the CPU). When `-c` is
`32768` (`32k`) or higher and `--kv` was not given on the command line, Runner
automatically selects `q8` KV rings so 12–15 GB selective files fit whole on
16 GB cards. Fit counts every server slot and can keep expert stacks on the
host (`--cpu-moe`) or select CPU with a reason. An eligible plain
single-position decode step runs resident on the device (`step=on`); active
adapters and diagnostic outputs use the per-op device route (`step=off`), and
on CUDA fixed `--lora` and per-request `--adapter` attention terms run on the
device via `k_ink2_lora_a` and `k_ink2_lora_b` in exact host-chain order.

The Q8_K_XL and Q4_K_XL files passed their CUDA smoke on 2026-11-25 on
`linux-x86_64-cuda`, on an sm_120 GPU (a 24 GB MIG slice). The available
`windows-x86_64-cuda` recording device has 12 GB of device memory and cannot
hold either file. Windows CUDA passed the generated-fixture gate; these
real-file marks describe the Linux device class only.

On macOS 15 or later, `--gpu auto` runs the fast route's weight
products on Metal, including routed expert projections and their
scale factors. The attention core uses a Metal buffer for each application’s
`f32` or `q8` ring. Convolution and routing use the host. Metal applies LoRA updates
to the query, key, value and output projections using the same operation
order as the CPU. A projection held on CPU or lacking device memory for
its adapter stays on CPU. The score route's `backend_detail` counts both
paths (`lora=dev:N,host:M`) and reports the adapter buffer bytes for that
instance. The fit estimate excludes those adapter buffers.
Fit uses the Metal recommended working set and available unified memory.
It reports when expert weights stay on the host. If the device budget
requires CPU fallback, the host fit determines the overall verdict.
[Metal validation](docs/compat-reports/inkling2-qwen4-metal-2026-12-12/README.md)
records the float32 and q8 comparisons. The four published Inkling 2 Mini
files in the roster passed the Metal chat smoke at context 1,024 with f32
K/V. Speculative decoding and the shared
prefix/named-context cache are unavailable. A rewind re-prefills. CUDA and CPU logits are not claimed byte-identical. The CPU fast
route keeps scalar `ink2_swiglu`; the test-enabled resident step is checked byte for byte
against non-resident CUDA execution. [Execution, the scoped real-file speed
window and device gates](docs/inkling2-cuda.md) explain the arithmetic and
limits. [File validation marks](docs/model-support.md#inkling-2-mini-ud-q8_k_xl)
are separate recordings, not inferred from the kernel tests.

## Build and platforms

<a id="build-from-source"></a>
### Build from source

Download a prebuilt binary from the [latest release](https://github.com/Joakimpalm-Zen/xyntetik-runner/releases/latest)
for Linux, macOS, or Windows, or build from source:

```sh
git clone https://github.com/Joakimpalm-Zen/xyntetik-runner
cd xyntetik-runner
make
./runner --version   # -> runner 1.31.0
```

CUDA builds and releases need only an NVIDIA driver at runtime. The CUDA
toolkit is needed only by developers regenerating the embedded PTX.

> **GPU driver requirement - raised.** GPU execution now requires an NVIDIA
> driver with **CUDA 13.0 support or newer** (the R580 driver series). The
> embedded PTX is generated by the CUDA 13.0 toolchain (PTX ISA 9.0) to add
> the BF16 and Q2_K device kernels; older drivers - the previous floor was
> the CUDA ~11.8 era - will fail to JIT it, and the runner then reports the
> failure and **falls back to CPU** rather than computing wrong. CPU-only
> execution is unaffected. Check your driver's CUDA level with `nvidia-smi`
> (top-right "CUDA Version").

Release archives name the binary for their platform - `runner-macos-arm64`,
`runner-linux-x86_64`, `runner-windows-x86_64.exe` - so either rename it to
`runner` or substitute that name in the commands below. A source build produces
`runner` directly.

```sh
make          # release build: ./runner or runner.exe
make debug    # ASan/UBSan development build where supported
make test     # unit, fixture, generated-source, and backend gates
```

The x86 release binaries are gcc builds for `x86-64-v3`, so their adapter
bytes are bound to that build and differ from a clang build's (clang 23
against gcc 16.1, same source, 14 fixture families: 0 of 14 adapters
identical). Part of the gap is gcc's `-ffast-math` reassociating some of
the trainer's explicit fused multiply-add chains into vector reductions (0
of 14 identical to the same source built with `-fno-associative-math`),
more at `-march=native` on a Zen-class CPU; clang keeps the chains. A
build is deterministic (the same binary twice agrees, at any thread
count), and replay is bound to the build
([versioning policy](docs/versioning.md)).

Runner uses ordinary platform C, math, threading, mmap/file-mapping, and
dynamic-loader libraries. GGUF is little-endian, so little-endian hosts are
required.

### The T3 build: same model, same bytes, any machine (opt-in)

```sh
make T3=1            # strict float, portable math, canonical-order kernels
./runner --version   # runner vX.Y.Z (t3)
```

The default build uses fast-math and each ISA's own SIMD reduction order,
so two machines agree on every sampled token (tier T2) but not on the last
bits of the logits. `make T3=1` removes the three causes of that
difference: it compiles without fast-math or fused-multiply-add
contraction, replaces libm's `expf`, `logf`, `sinf`, `cosf`, `tanhf` and
`powf` with implementations over IEEE add, multiply and divide only
(`src/pmath.h`, which the compiler reads first in every unit, so that no
object imports the six; `make T3=1 test-portable-imports` checks it), and
dispatches the F32, F16, Q8_0, Q4_0, Q4_K, Q5_K and
Q6_K dot products to kernels that compute one fixed reduction tree on every
target (`RUNNER_CANON_KERNELS`, gated bit for bit in
`tests/test_canon_kernels.c`; the k-quants and Q4_0 since R12.1b).
Measured on a 165-token scoring run of the same Q8_0 model: 0 of 165
positions bit-identical between an Apple M1 and an x86-64 box in the
default build, 165 of 165 in the T3 build, and the same on riscv64 under
qemu. Cost: 7% decode on x86-64, 17% on the Apple M1, all of it the strict-float
flags. A T3 receipt carries `"flavor":"t3"` in its `build` object (and a training record carries `"default"` otherwise, beside `commit` and `dirty`; training records also set `"determinism"` to `"cpu-t3-exact"` for CPU dense LoRA cross-entropy on a T3 build when every weight format has a canonical kernel, `"cpu-same-binary"` for other CPU modes or canon gaps, or `"gpu-within-tolerance"` under `--train-gpu`). This is
measured, not yet a claimed tier: the batched prefill tile, the other
weight formats (Q2_K, Q3_K, Q4_1, Q5_0, Q5_1, BF16, the IQ and MXFP4 ones),
MoE and the GPU backends are not canonical yet. A T3 run names the
weight types it multiplies without a canonical-order kernel ("canon: Q4_K have
no canonical-order kernel in this build ..." at load, and `canon_gaps` on the
route line and in the receipt's `profile.route`), so a model it cannot make
the same on every ISA is never claimed silently. Details and
tables in [docs/portable-bitexact-2026-09-05.md](docs/portable-bitexact-2026-09-05.md);
`make cross-riscv64` builds the same configuration for riscv64 with zig.

| Platform | Toolchain | Accelerated path |
|---|---|---|
| Linux x86_64 | GCC | AVX2/FMA; CUDA on NVIDIA Turing / compute capability 7.5 or newer, driver with CUDA 13.0+ support (R580 series) |
| macOS arm64 | Apple Clang | ARM NEON with the dot-product extension (built for `-mcpu=apple-m1`, the floor of every Apple Silicon Mac); Metal on Apple Silicon |
| Windows x86_64 | MinGW-w64 via MSYS2 | AVX2/FMA; CUDA on NVIDIA Turing / compute capability 7.5 or newer, driver with CUDA 13.0+ support (R580 series) |

CI builds all three and runs the suite on hosted machines, which have no GPU.
The accelerated halves of that table are verified on physical hardware, and
[docs/device-evidence.json](docs/device-evidence.json) records when each was
last run, written from the runner's own `--info caps` on the machine in question.
`make release-check` refuses a tag while one the project owns is stale, so the
table above is a claim somebody re-checks rather than one that decays quietly.
A class the ledger marks borrowed (lent with no terms) is reported the same way
but its age never holds a release: its records are dated evidence the project
may use and does not depend on.

On Windows, install `make` and `mingw-w64-ucrt-x86_64-gcc` from an MSYS2 UCRT64
shell, then run `make`.
The build also runs `windres` (binutils, which that gcc package depends on)
to embed the application manifest that makes UTF-8 the process code page,
and stops with an error when it is missing. Non-ASCII prompts, file paths and
environment values are UTF-8 on Windows 10 version 1903 and later, as on Linux
and macOS; `runner --info caps` reports `"code_page":{"ansi":65001,"utf8_manifest":true}`
there. Older Windows ignores the manifest (`--info caps` then shows the legacy code
page, such as 1252, beside `"utf8_manifest":true`), and runner reads the
command line and the environment in their UTF-16 form and opens every file
through the UTF-16 Windows APIs itself, so the same text and paths arrive the
same way. A console on stdout or stderr is switched to the UTF-8 output code
page while runner runs and put back at exit; redirected output is UTF-8 bytes
either way. A line typed into the interactive chat at a console is read as
UTF-16 and kept as UTF-8, whatever the console's input code page.

The loose 1.6.0 Linux release binary has a confirmed compatibility regression:
`sqrtf@GLIBC_2.43` prevents startup on Ubuntu 24.04 (GLIBC 2.39) and other
systems below 2.43. The previous 1.5.0 binary requires at most GLIBC 2.38.
Release 1.6.1 keeps the 1.6.0 engine sources. Its release workflow pins
Ubuntu 24.04 and rejects imports above 2.38. Linux startup and fixture
inference pass on Ubuntu 24.04 and an isolated GLIBC 2.38 runtime. Upgrade
to 1.6.1 on an affected host. Compiler/libc build settings change, so replay
remains bound to the exact binary and the 1.6.1 Golden count is unmeasured.
The independently built container has a separate Debian build baseline.

### Windows builds take the portable math (default since R6.85)

On Windows the default build replaces the C runtime's `expf`, `logf`,
`sinf`, `cosf`, `tanhf` and `powf` with `src/pmath.h`'s portable functions,
as `make T3=1` does, and keeps the rest of the default build (fast-math and
each ISA's own reduction order). The reason: the C runtime's functions
differ in their last bits between `ucrtbase` versions, so one `runner.exe`
gave two Windows hosts two different replies. Linux and macOS keep the C
library's functions.

```sh
make PORTABLE_MATH=0   # Windows: the C runtime's math, as before R6.85
make PORTABLE_MATH=1   # Linux or macOS: the portable math in a default build
```

`make test-portable-imports` checks that no object imports the six, and the
Windows CI job runs it at the release's own flags. A binary says which math it
has: `runner --caps` and the server's build fields (`/health`,
`/v1/capabilities`) answer `"math": "portable"` or `"math": "libc"`.
`runner --version` stays `runner X.Y.Z`, the line a release checks.

### Container image

Each release publishes a CPU image - the same binary on a distroless glibc base,
nothing else - to `ghcr.io/joakimpalm-zen/xyntetik-runner:v<version>` (the
tag carries the `v`, e.g. `:v1.31.0`) and `:latest`. Build it yourself with `docker build -t runner .`.

The server binds **loopback only** by design (there is no `--host`/`0.0.0.0`
flag), so it never exposes itself to a network, even in a container - which
shapes how you run it:

```sh
# One-shot inference (no networking):
docker run --rm -v "$PWD/models:/models" \
  ghcr.io/joakimpalm-zen/xyntetik-runner:latest \
  -m /models/your.gguf -p "hello" -n 128 --gpu off

# Serve on the host's localhost (Linux; --network host shares the host loopback,
# so the loopback-only server is reachable at 127.0.0.1:8080 on the host only):
docker run --rm --network host -v "$PWD/models:/models" \
  ghcr.io/joakimpalm-zen/xyntetik-runner:latest \
  -m /models/your.gguf --serve --port 8080
```

`-p 8080:8080` does not work - the port-proxy cannot reach a server bound to the
container's own loopback; use `--network host`. There is no auth boundary, so
keep any deployment on a trusted host.

Inside a container Runner sizes from the container's limits, not the host's:
the CPU quota (`--cpus`, cgroup `cpu.max`) and the memory limit (`--memory`,
`memory.max`) set the default thread count, the batch default and what `--info fit`
and the load checks count as available RAM, for cgroup v2 and v1 alike.
`runner --info caps` reports those effective numbers with the host's beside them
(`host`, `limits`), so a launcher can see both.

The image is **CPU by default, but GPU-capable without a separate variant.** The
binary loads the CUDA **driver** at runtime (`libcuda.so.1`, the driver API) and
carries its kernels as embedded PTX, so it needs no CUDA toolkit baked in - run
it on an NVIDIA host with the NVIDIA Container Toolkit and `--gpus all` and the
runner uses the GPU:

```sh
docker run --rm --gpus all --network host -v "$PWD/models:/models" \
  ghcr.io/joakimpalm-zen/xyntetik-runner:latest \
  -m /models/your.gguf --serve --port 8080
```

(A `nvidia/cuda`-based image is deliberately not published - it would only add a
CUDA runtime the driver-API path never calls.) Verified on an RTX 3070 via WSL2
(2026-08-19, Docker 29.1.3 + NVIDIA Container Toolkit 1.19.1): the same
distroless image run with `--gpus all` reports `"gpu":{"backend":"cuda","name":
"NVIDIA GeForce RTX 3070",…}` from `runner --info caps` and prints `gpu: CUDA backend
on NVIDIA GeForce RTX 3070` with VRAM accounting at load; the identical image run
without `--gpus` reports `"gpu":null` and runs on CPU (`libcuda.so.1` absent), so
the flag is what makes the difference. A generation attempt in that case says
that the CUDA driver library is unavailable before continuing on the CPU;
runtime/device discovery and backend staging failures likewise name the failed
stage instead of looking like a successful GPU admission. CUDA shared-weight
setup also identifies the tensor upload or per-layer table/field that failed,
including architecture-specific recurrent, sink, MoE-bias, and Gemma tables.
Metal cannot be containerized
(Apple-Silicon only, no passthrough).

## Runtime and hardware

### CPU and GPU backends

CPU execution has portable scalar kernels plus AVX2/FMA and ARM NEON paths.
`--gpu auto` selects a usable backend and falls back with a reason when a model
layout, tensor type, runtime, or capacity is unsupported.

| Backend | Tensor formats |
|---|---|
| CPU | F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4, NVFP4, and the codebook i-quants IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S |
| CUDA | The whole CPU list (NVFP4 with its per-tensor scale companion applied in the kernel; the codebook i-quants with device twins of the CPU decoders, so a mixed-type file such as a GSQ-RCO or Unsloth dynamic quant is admitted whole) |
| Metal | The CPU list for dense weights. The codebook i-quants have matvec and tiled GEMM kernels. NVFP4 uses a matrix-vector kernel for both prefill and decode. |

Metal applies the per-tensor scale after the dot product and before bias
for Mamba-2 and short-convolution input and output projections, DeltaNet
output projections and shared experts. Scaled attention and dense FFN
projections and NVFP4 routed experts keep the model on the CPU.

**Per-tensor scale companions.** NVIDIA's ModelOpt NVFP4 export is two-level:
a UE4M3 scale per 16 elements inside each block and one F32 `<base>.scale`
tensor beside every `<base>.weight`, applied in the compute graph rather than
by the block decode. Runner binds that companion by name at load and applies
it at the CPU dot seam (the effective weight is stored x scale), for any
weight type: the companion survives requantization, so an F16 or Q8_0
re-export of such a file still carries it and still loads correctly.
`<base>.input_scale` is the activation-side scale of a quantized-activation
kernel and is deliberately not applied. On CUDA the NVFP4 matvec kernels apply
the companion in their tails, the same seam; verified against the CPU run on
the two-level fixture and on a real Qwen3.5-4B NVFP4 file (`make test-cuda-nvfp4`:
token-identical to the CPU and to upstream llama.cpp, logprobs within 8e-5;
RTX 3070 decode 18.3 tok/s against 1.4 on its CPU, prefill not yet accelerated).
On CUDA a companion on any other tensor type keeps that tensor on the CPU.
`--merge-lora` refuses to fold a delta into a scaled tensor. One
caveat on files in the wild: ggml's `block_nvfp4` is 36 bytes per 64 elements
(UE4M3 sub-block scales), and that is what upstream llama.cpp and the
most-downloaded NVFP4 repositories write; at least one third-party quantizer
publishes type 40 with fp16 sub-block scales, 40 bytes per 64. Runner refuses
that variant at load, naming the tensor, rather than decode it as NaN. `scripts/nvfp4-probe.py` reads a file's own structure and reports
the companions; `tests/test_nvfp4_scale.py` holds the gate against an F32
anchor with the companion folded in.

`runner --info caps` is the live source of truth for a particular executable and
machine. Architecture and MoE layout checks still happen at model load; a
listed tensor kernel does not imply that every architecture using that tensor
is implemented on that backend.

**Metal:** Apple Silicon uses zero-copy mapped weights and unified-memory KV.
Metal supports f16 and q8 KV, dense and selected MoE layouts, and tiled prefill
GEMMs. Full offload is the preferred and default shape. A file above
`gpu.max_working_set_bytes` in `--info caps` takes a leading-layer split when the
tensor layout allows a contiguous prefix wrap *and* the whole model still fits
in RAM; when it does not, the backend falls back to CPU rather than split,
because pinning part of a model that does not fit measured 8–35x slower than
CPU-only on an 8 GB Apple M1. `--gpu N` forces a split anyway. Multi-part
(split) GGUF sets take a **full Metal offload**: the weight wraps are keyed by
host address, so each part's mapping gets its own tensor-boundary wraps, and a
2-part 86 GB set measured byte-identical to the single file it was merged
from. What a split set cannot take is a partial **layer** split (`--gpu N`
below the layer count), whose prefix arithmetic cannot span separate
mappings — that combination refuses loudly and runs on the CPU, as does a set
whose whole size exceeds the Metal working-set budget. The embedded shader
gate compiles the library and verifies every kernel the backend looks up,
reading that roster out of `src/metal.m` rather than restating it.

**CUDA:** Linux and Windows use the dynamically loaded driver API and embedded
`sm_75` PTX. **The embedded PTX is built by the CUDA 13.0 toolchain (PTX ISA
9.0), so GPU execution requires a driver with CUDA 13.0 support or newer (the
R580 series)** - see the driver note in the Install section; on an older
driver the runner reports the JIT failure and falls back to CPU. The driver
compiles the embedded kernels the first time a card and driver meet them
(measured on an RTX 5070: 33.4 s, then 0.40 s from the driver's cache); a
load still compiling after 2 s says so once on stderr (`gpu: compiling the GPU
kernels for this card and driver; ...`), and stdout and receipts are unchanged. Full and
partial layer offload are supported, on hybrid models too: a split whose device
layers are all recurrent ones loads and runs on the device. Sparse MoE can keep expert FFNs in RAM
with `--cpu-moe` while attention and dense tensors remain on the GPU. A router with no device
kernel (`nemotron_h_moe`'s sigmoid with a selection bias) runs this way by default: the GPU runs
the rest and the host routes (1.56x the CPU's decode on Nemotron-3.5-Lightning-30B-A3B Q4_0 on a
24 GB MIG slice, the same agreement with the publisher's float32 model as the CPU's);
`RUNNER_CPU_MOE_DEFAULT=0` runs such a file on the CPU. `--info fit` sizes that split, as it
sizes a plain `--cpu-moe` load; `--cpu-moe N` and `auto` keep only some banks on the host, and
for them it still sizes a full offload and says so in a line.
`make ptx` regenerates the embedded header and requires a CUDA toolkit only
for that development step.

Scalar-path CPU/GPU identity is an evidence result, not a property inferred
from a backend name. CUDA tensor-core and Metal tiled prefill kernels
reassociate floating-point sums, so they are promoted by teacher-forced
tolerance tests. CUDA currently promotes Q4_K, Q6_K, Q8_0 and Q4_0 on the
gated dense families. Q5_K, Q3_K, Q2_K, Q4_1, Q5_0 and Q5_1, which had no
tensor-core kernel until 2026-10-21, joined on float32-reference rows: on
2,000 positions of Qwen3-4B quantized to each type (and of Llama-3.2-3B at
Q5_K and Q3_K) the tensor-core route read no further from the publisher's model than the
scalar one, and their decoders equal the CPU dequantizer bit for bit
(`make test-kq-stage`); the experimental qwen4exp family keeps those six on
the scalar GEMM until a row on its release file exists (`RUNNER_CUDA_TC=1`
forces them). The nine codebook i-quants (IQ1_S,
IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL) are promoted
on the same list, each measured as the forced path against
the scalar one on Granite 4.2 3B requantized to the format with all layers
on the device (at most a near-tie flip or two in 64 teacher-forced
positions, free-running token-identical, at most 1.3e-4 of the logit
range, 9e-4 for IQ1_S), IQ3_S on every architecture of the list, and
prefill 25 to 273-486 tok/s on an RTX 3070. Every CUDA tensor-core GEMM,
the k-quant ones included, stages its token columns scaled to fp16's range
because real activations exceed it (Phi-4-mini's reach 1.6e5); `make
test-tc-overflow` holds that. Per-type dispatch counts and every row in
`docs/cuda-iq-tensorcore-2026-09-14.md`. Their single-token decode stays
on the generic matvec. NVFP4 has a tensor-core kernel too (since 2026-10-31;
Ampere has no FP4 tensor cores, so it dequantizes each block to fp16, by a
decoder equal to the CPU's bit for bit), and it is the **default** on the
promoted architectures since its float32-reference row (#508: 0.9997x the
scalar route's mean KL over 2,000 positions of Qwen3.5-4B NVFP4, Wilcoxon
with the tensor cores closer, no McNemar discordance). qwen3.5-4b NVFP4
prefills at 1,170 tok/s on an RTX 3070 against 22 on the scalar batched
kernel. `RUNNER_CUDA_TC_NVFP4=0` holds NVFP4 alone on the scalar kernel
(the route line's `tc=` word ends in `-nvfp4`), and `=1` forces its route on an
architecture outside the promoted list (the word ends in `+nvfp4`). The word
itself says what the default does for this model: `tc=taken` where it takes the
tensor cores for one of the model's weight matrices, `tc=off` where it takes
none, `tc=moe-tc` on the sparse-MoE families and `tc=forced` under
`RUNNER_CUDA_TC=1`. (Before 1.16.0 it read `tc=promoted` for every non-MoE
architecture, taken or not.) A record lists the weight types that took them as
`profile.route.tc_types`, and `--verify` holds a replay to that list.
`RUNNER_CUDA_TC=1` forces the tensor-core route for every type that has a
kernel, NVFP4 among them, including the types not promoted by default.
`RUNNER_CUDA_I8=1` (opt-in, compute capability 8.0+) takes the tensor-core
route's prefill GEMMs on int8 tensor cores for Q8_0, Q4_K and Q6_K: the
activations quantized per 32-element block, the weights' own integer quants
unconverted. On an RTX 3070 it read prefill of 1,965 tokens at 5,207 tok/s
against 3,839 on Qwen3-1.7B Q8_0, and 2,330 against 2,162 on Qwen3-4B Q4_K_M.
It is off by default because `./test-tc-tol` fails on Qwen3-0.6B Q8_0 (its
greedy tokens diverge from the scalar route's at a near-tie), although no file
flips a top-1 token in the gate's 64 teacher-forced positions. Its reads
against the publisher's float32 models miss for both pairs (Q8_0 at 1.51x
the default route's mean KL; Q4_K with Q6_K at 1.008x, worse at Wilcoxon
p 0.037), so no type is promoted. The route
detail (and so a receipt) says `i8=on`, and `--bench-json` counts its launches
as `cuda_i8` in the route record.

On Metal that now covers **decode as well as prefill**: the cooperative KV
attention read was promoted on 2026-08-17 after clearing zero teacher-forced
top-1 flips out of 64 on every local model that reaches it - gemma-4 E2B,
gemma-3-4B, granite-4.1-8B under a layer split, SmolLM2, and the NoPE /
attention-temperature fixtures - in both f16 and q8 KV cache formats, for a
measured +3.0–4.3 % decode across 2.3k–8.1k token spans. So Metal decode at
long context is a tolerance-gated route, not a byte-identical one.

For Qwen4 on CUDA, `moe=eager+slots` in the route means the CPU still
chooses and weights the experts. In layers with Q2_K and optionally Q4_K
expert tensors, CUDA processes the selected experts together and adds
their outputs in selection order. Other layers keep the individual
launches. `RUNNER_MOE_EAGER=1` selects individual launches throughout
for comparison.

On Qwen4, prompt batches can use tensor cores even when the CPU selects
the experts. Rounding in earlier products can tip a close routing choice
and change later tokens. To investigate a difference between a batch and
single steps, compare the same prompt with `RUNNER_CUDA_TC=0` and check
the route for `tc=off`. This can slow prefill. It does not guarantee
identical results across devices.

`RUNNER_CUDA_TC=0`, `RUNNER_METAL_MM=0`, `RUNNER_METAL_ATTN_COOP=0`,
`RUNNER_METAL_MV=0` and `RUNNER_METAL_MOE_MM=0` pin the
byte-identical scalar paths for identity investigations, and `RUNNER_MOE_EAGER=1`
pins CUDA's eager MoE routing (the fused path's device `expf` differs from the
host libm by 1-2 ulp by construction); every CPU-vs-GPU byte comparison in the
test suite sets them. `RUNNER_CUDA_GRAPH_OFF=1` disables CUDA graph capture
for decode steps, which isolates a kernel from the graph launch path when a
result looks graph-dependent; `RUNNER_CUDA_GRAPH_RECUR=0` does it for the
qwen35 family alone, whose decode replays a graph since 2026-10-21 (qwen35moe,
with its routed experts fused on the device, since R6.68.25a).
`RUNNER_REQUIRE_GRAPH_CAPTURE=1`, which the CUDA gates set, makes a decode graph
that fails to capture or launch end the process with the failing stage, the CUDA
error and the synchronous call that broke it, instead of falling back to plain
launches with one line on stderr; a decode that is eager by design (experts on
the host, eager MoE routing, a recurrent family not captured) prints why and
runs. Under the same switch a kernel module the driver does not load, on a device
that is up, ends the process with the driver's JIT log (R6.90); without it the
runner prints that log and falls back as before, and a CUDA gate binary that
finds no engaged device fails on it rather than skipping as if there were no
device. A card below the build's minimum compute capability (7.5) is not that:
the runner says so in one line, records nothing and runs on the CPU, and the
gates skip. `./test-attn-tol MODEL.gguf` is the attention gate.
Weights are wrapped zero-copy from the model mmap. A file larger than the
device's `maxBufferLength` - 4.29 GB on an Apple M1, against a 5.73 GB working set -
is wrapped in several buffers instead of being copied or forced into a
CPU/GPU layer split. The cuts fall on tensor boundaries, so no tensor spans two
buffers and output is byte-identical to a single-buffer wrap;
`RUNNER_METAL_MAX_BUF` shrinks the per-buffer ceiling so that path can be
exercised on a machine whose models all fit one buffer, and
`make test-metal-multibuf` is the byte-identity gate. A separate pure admission
gate simulates a file above `maxBufferLength` but below the aggregate working
set, ensuring it remains a full offload. A single tensor larger than the
per-buffer ceiling still cannot be wrapped and says so.

`RUNNER_METAL_ATTN_COOP=0` pins the byte-identical decode attention kernel.
At prefill the batch's columns are scored eight per threadgroup from one read
of each K element (`k_attn_tile`), which is byte-identical to the one-column
kernel and is pinned off with `RUNNER_METAL_ATTN_TILE=0`. Heads up to 256
wide take it on every model, and heads up to 512 wide on gemma-4's E-series
(gemma4 with per-layer embeddings, such as Nemotron 3.5 Bolt E4B), whose
512-wide global layers otherwise run the one-column kernel over the whole
history (route detail `attn_wide=on`). `RUNNER_METAL_ATTN_TILE_WIDE=0` keeps
the one-column kernel for heads wider than 256, and `=1` takes the tile for
them on any model; the output is the same bytes either way.
The default is the cooperative KV read: one simdgroup owns a KV row and its
lanes split `head_dim`, so a load covers 32 consecutive elements instead of 32
rows. It reassociates the per-row dot into a `simd_sum`, which is why it
answers to `./test-attn-tol` rather than to an identity claim.

`RUNNER_METAL_TIMING=1` prints each Metal forward's encode time and GPU time on
stderr. `RUNNER_METAL_TIMING=2` also splits the server's decode microbatch (the
`--parallel` slots that decode together) by stage: QKV, attention, O
projection, FFN gate and up, FFN down, and the head. Each stage is committed and
waited on as its own command buffer, so the stage times are exact GPU spans, but
a step runs slower than without it. Under it, a single ready slot also takes the
microbatch encoder, so one slot and N slots are measured at the same boundaries.
It is a measuring tool; leave it off in service.

Grouped-MMA MoE prefill is the surviving lever, built, measured, and
**promoted to the default** (ratified 2026-09-01): the batch's slots are
sorted by expert on-GPU and each expert's token group runs through the
dense prefill GEMM tile structure with gathered columns and FLOAT-staged
operands (on Apple's simdgroup units float matmul runs within ~10% of
half, so the usual half-staging economy buys nothing here and its rounding
is simply bought back). Measured: **+31% prefill on Qwen3-30B-A3B and +21%
on gpt-oss-120b**, decode untouched, outputs bit-stable across runs.
Because discrete top-k routing amplifies reassociation-scale perturbations
into near-tie expert flips (4.6% of routing records, median flip margin
0.009, staging-invariant — `scripts/moe-mm-flips.py` carries the account),
this path is NOT held to the byte/logit identity contract: it answers to
the project's published dual-column fidelity bar (margin-qualified top-1
>= 97% AND mean KLD <= 0.05), enforced mv-vs-mm by the `test-moe-mm-ab`
harness in `make test` — every measured model passes with 100%
margin-qualified top-1 and mean KLD 5-5000x inside the bar.
`RUNNER_METAL_MOE_MM=0` restores the slot-major matvec path (and is what
every byte-identity gate pins); `=half` selects the half-staged
comparison arm. The full three-instrument account is archived in Shade
(`research/runner-engine/archive/runner-docs-2026-10-13b/`).

Metal *decode* matvecs over **Q4_K** weights of a dense model take a
reassociating fast kernel by default (two rows a simdgroup, vector
accumulation; a mixture-of-experts model keeps the identity kernel, since
the fidelity rows behind the default are dense): decode +10.8% on
Llama-3.2-1B and +12.5% on Llama-3.2-3B Q4_K_M on an Apple M1, -0.9% on
Qwen2.5-1.5B. Since R3.28.2 that fast route runs `k_mvg_q4_K` (its scales unpacked without a branch since R3.28.5, the same bits, 1.18x more on Qwen3-4B), which gives
eight lanes a superblock and lets a lane's 32 activations serve four rows,
in place of `k_mvf_q4_K`: on an Apple M1 it decodes Qwen3-4B Q4_K_M at
12.59 against 10.61 tok/s (1.19x) and Llama-3.2-3B Q4_K_M at 17.09
against 14.34 (1.19x), Llama-3.2-1B 1.08x, K2-Horizon-1B 1.02x. It is a
tolerance route like the kernel it replaces (`./test-mv-tol` 0/64 flips on
Qwen3-4B; its float32-reference row reads mean KL 0.9999x of the old
kernel's), and a decode microbatch's columns each run the one-column
arithmetic, so they keep the solo step's bits.
`RUNNER_METAL_MVG=0` keeps `k_mvf_q4_K` on those inputs. The route takes
Q4_K inputs at least 2048 wide; narrower ones keep
the identity kernel (R3.28.1). Q4_K decode time per input width on an
Apple M1, fast against identity, ms a token: 1536 wide 11.11 against 9.62
(K2-Horizon-1B, where the fast kernel lost), 2048 10.96 against 12.96
(Llama-3.2-1B), 3072 36.48 against 40.21 (Llama-3.2-3B), 5120 1.88 against
2.45, 8192 1.61 against 2.98 and 5.38 against 7.91. Widths between 1536 and
2048 were not measured and take the exact kernel. The route detail says
`mv=mvg-q4_K>=2048+q6_K>=1536|rows>=32768` (`mv=fast-q4_K>=2048` under `RUNNER_METAL_MVG=0`); `rows>=32768` is R3.42's rule, under which a tall Q6_K matrix (a tied output head) takes the narrow-slice kernel below 1,536 wide too.
Per input width with the new kernel (fast / identity / `k_mvg_q4_K`, ms a
token): 1536 12.28 / 10.28 / 10.35, 2048 11.41 / 12.67 / 9.31, 2560
47.88 / 45.88 / 34.56, 3072 38.05 / 42.14 / 27.68, 4096 5.95 / 8.21 /
5.74, 9728 7.01 / 10.38 / 6.67. It is a tolerance route, not the identity kernel's bits,
promoted on its fidelity rows against the publisher's float32 model (mean
KL 0.9993x on Llama-3.2-3B and 0.9998x on Qwen2.5-1.5B against the identity
route, paired tests not distinguishable) and on `./test-mv-tol MODEL.gguf`
(0/64 teacher-forced flips). Its columns are computed the way one column
is, so `--parallel` microbatch decode and speculative verify stay
bit-identical to solo decode (`test-batch-identity`, `test-spec-identity`).
`RUNNER_METAL_MV=0` restores the identity kernel for every type;
`RUNNER_METAL_MV=1` also takes the fast q4_0 / q8_0 kernels (float4
accumulation, the q4_0 zero-point factored out of the inner loop), which
clear the flip bar but measured neutral on an 8-core Apple M1 and stay opt-in. See
`docs/negative-result-metal-multirow-matvec.md` for the matvec numerical
contract and its verification gates.

Q6_K decode matvecs at inputs of at least 1536 run `k_mvg_q6_K` on a dense
model (R3.28.3): R3.28.2's narrow slice applied to Q6_K, eight lanes a
superblock and a lane's 32 activations serving four rows. On an Apple M1 it
reads the LM head and ffn_down at 51 to 55 GB/s against `k_mv2_q6_K`'s 27, and
decodes Qwen3-4B Q4_K_M at 15.08 against 12.56 tok/s (1.20x over R3.28.2),
Llama-3.2-1B 1.36x, Llama-3.2-3B 1.23x, K2-Horizon-1B 1.24x. It is a
tolerance route (`./test-mv-tol` 0/64 flips on Qwen3-4B), where
`k_mv2_q6_K` gives the identity kernel's bits; `RUNNER_METAL_MVG=0` puts
`k_mv2_q6_K` back (and `k_mvf_q4_K` for Q4_K). Narrower Q6_K inputs, and
every Q6_K matvec under `RUNNER_METAL_MVG=0`, run two rows a simdgroup
(`k_mv2_q6_K`): the one-row kernel's bits, checked against it at load on the
running device. `RUNNER_METAL_MV2=0` keeps the one-row kernel.
The CPU quant dot/dequant module is a separate translation unit compiled with
`-fno-fast-math`; fast math remains enabled for the rest of the engine.

**CPU:** the x86 and arm64 dot kernels read weights in their on-disk quantized
form and keep f32 activations, which is token-identical across builds and thread
counts. `RUNNER_CPU_I8_PREFILL=1` (opt-in, arm64 with the dot-product extension)
quantizes the activations to 16-element int8 blocks for CPU batches of 8 or more
rows, prompt prefill and chunked scoring: four weight rows are repacked once
into int8 codes with a scale and an offset per 16 elements (Q8_0, Q4_0, Q4_K,
Q6_K) and dotted four rows at a time with `SDOT`. On an Apple M1 at 4 threads it read CPU prefill of
512 tokens at 315 tok/s against 187 on Qwen3-0.6B Q8_0, and 44.4 against 29.7
on Qwen3-4B Q4_K_M. It is off by default because it is farther from the
publisher's model than the f32 route: against Qwen's float32 Qwen3-0.6B over
2,000 positions, mean KLD 0.00747 against 0.00610, a difference the paired
test separates (p 5e-86), with margin-qualified top-1 at 100% on both. The
route line names it (`cpu_act` ends in `+int8-prefill`).
`RUNNER_CPU_I8K=1` (opt-in, AVX2) is a tolerance-class decode route for Q4_K
and Q6_K rows. Each decode matvec's activations are quantized once into
256-element int8 blocks (llama.cpp's q8_K layout), and every row dots
against them in integer arithmetic, in the shape of llama.cpp's
q4_K x q8_K kernels. On a 4-core i7-7700K it read Q4_K_M decode 1.37 to
1.39x the f32 route at 4 threads and 1.23 to 1.26x at 8, which is 0.85 to
0.96x of llama.cpp. It is **off by default because it fails the fidelity
bar on both files measured**. Against Qwen's float32 models, at 2,000
positions:
- Qwen3-0.6B Q4_K_M: mean KL 1.09x the f32 route's (paired test p 9e-32).
- Qwen3-1.7B Q4_K_M: mean KL 1.17x (p 3e-49), with margin-qualified top-1
  falling from 97.37% to 96.67%.
The small-core gap to llama.cpp is this int8 rounding, which the default does
not pay. Only one-column matvecs take the route, so with speculative decoding
a verify row is not the solo step's bits. `cpu_act` ends in
`+int8k-decode`. A build without AVX2 ignores the flag with one notice.
`RUNNER_CPU_PROF=1` prints a per-step breakdown of CPU decode at exit: each
pool run's wall and busy time by work function and weight types, and the
serial regions. In a server with several slots, profiled steps run one at a
time, so profile a single request.

**CUDA (experimental):** `RUNNER_CUDA_Q8X=1` quantizes each matvec's
activation to int8 (per 32 elements) and runs the `IQ3_S` GEMV as `dp4a`
integer dots at 1 to 8 columns, the route llama.cpp's MMVQ takes (Q4_K, Q8_0,
IQ3_XXS and IQ4_XS kernels were retired in R3.84; setting `RUNNER_CUDA_Q8X=1`
on a model containing those types prints one notice and runs them on the
default route). A speculative verify row then costs little more than a decoded
one. Qwen3.8-27B IQ3_S with its MTP head on a 24 GB MIG slice: plain decode
13.9 to 14.8 tok/s (+22% over the float route), `--draft mtp:FILE --draft-k 3`
22.0 (1.6x the float route's plain decode), the drafted text byte-identical to
the route's own plain decode. It is **off by default** because it is not the
float route's bits: device against CPU `--score` on the same file moves from 0
to 3 argmax flips in 480 positions (max |dlogprob| 0.003 to 0.67; 1.0009x mean
KL, Wilcoxon p 0.041).
`RUNNER_TPOOL_SPIN` sets how many relax iterations a pool worker spins between
dispatches inside an active forward pass before parking (default 3000, roughly
50 us; `0` restores a pure condvar pool, and workers park immediately at forward
end with zero idle spin between requests). The spin window only changes when
threads wake, never which rows they compute, so output is unaffected either way.
See [docs/performance.md](docs/performance.md).

Vulkan is not implemented; AMD and Intel GPUs use the CPU path.

### Long contexts

- A requested context above the training length applies model metadata for
  linear/YaRN/llama-3 rope scaling, or automatic YaRN extension when metadata
  does not supply a native scheme. `--rope yarn=F` compounds a native YaRN
  regime without changing its original context; `--rope linear=F` remains a
  linear override. `--rope linear=F`, `--rope yarn=F`, and `--rope base=F` override
  that behavior.
- `--kv q8` stores q8_0 blocks when every layer's head dimension is divisible
  by 32. It works on CPU, CUDA, and Metal, participates in capacity auto-fit,
  and is intentionally not token-identical to f16 KV. An incompatible head
  dimension is reported at load and keeps the cache in f16.
- Inkling 2 Mini (`inkling2_loop`) keeps its own f32 cache by default.
  - `--kv q8` stores q8_0 rows on its CPU routes, read back exactly, so the
    logits are the f32 cache's over the same rounded values.
  - About 1.17 GiB of K/V at 64K on the real file, against 4.40 GiB at f32.
  - The CUDA route stores q8 rings too, held to the CPU's q8 cache within
    three times the CPU's own reassociation floor (never token identity).
  - `--kv f16`, `k8v4` and `fp4` keep f32 with a note.
  - `--info fit` counts the asked format, every `--parallel` slot, and on the
    CUDA route the load's own placement ([details](docs/inkling2-cuda.md)).
- `--kv fp4` stores 16 values in 9 bytes (E2M1 codes with one UE4M3 scale per
  16 channels, the NVFP4 block layout without a second-level scale), quantised
  after RoPE and dequantised at attention, when every layer's head dimension
  is divisible by 16. Same three backends, same auto-fit participation, same
  fallback rule, and every backend stores the same bytes for the same values. It is
  lossier than q8; the fidelity cost is per model and is measured against the
  same file's f16 cache, never assumed.
- `--kv k8v4` is the split: K rows stay q8_0 and V rows are fp4, about 41% of
  the f16 bytes. The K and V caches then have different row geometry, and
  every cache offset in the engine is computed per side (CPU, CUDA and Metal
  alike; the shared-weights identity treats it as its own layout). It exists
  because the 4-bit cost is not symmetric: on Llama-3.2-1B IQ3_S the fp4
  cache reads mean KLD 0.18 against the f16 cache, K-fp4 with V-q8 0.16, and
  K-q8 with V-fp4 0.027 with 93.0% raw and 99.3% margin-qualified top-1
  agreement (q8 alone: 0.0035, 98.0%, 100%), inside the house bar, so the K
  side is the one to keep at 8 bits. On larger models (Qwen3.5-4B,
  Muse-Glimmer-30B, Qwen3.8-27B; 500 positions) k8v4 costs 16-29x the q8
  cache's KLD, 0.002-0.004 absolute, with 100% margin-qualified top-1
  agreement on all three. The other end of the range is Qwen2.5-1.5B on
  CUDA: fp4-everywhere reads mean KLD 2.00 against the f16 cache (its
  attention K bias puts single channels far above their block), k8v4 0.04
  and inside the bar. Per model, measured, never assumed. Needs head_dim
  divisible by 32 and both q8 and fp4 kernels on the backend. The
  Muse-Glimmer-30B rows were also taken on CUDA (one RTX PRO 6000
  MIG slice against a CPU f16 reference): k8v4 0.0036, fp4 0.0209, the
  backend alone 2.0e-07, published on the
  [recovered-scales card](https://huggingface.co/Joakimpalm-Zen/Muse-Glimmer-30B-Surgical-6p34-Q4_K-recovered-GGUF)
  with the records in its
  [evidence dataset](https://huggingface.co/datasets/Joakimpalm-Zen/Muse-Glimmer-30B-scale-recovery-evidence).
- Prompt evaluation is batched; `-b` controls the batch and `-v` prints the KV
  allocation before inference.
- `--decide FILE` and `POST /v1/decide`: typed decisions. A state plus typed
  questions in, one distribution over the caller's verbatim option strings
  per question out, scored teacher-forced on one prefill with no sampling.
  The probabilities are the model's own and are not calibrated by the
  engine; measure them with `scripts/decide-calibrate.py` before trusting a
  number.
- `--systemone FILE` and `POST /v1/systemone`: a Clef model's decisions.
  The same state-plus-questions shape, answered by the model's trained joint
  head instead of next-token probabilities. See
  [Clef decisions](#clef-decisions-v1systemone).

### Resource control

`--reserve` and its RAM, VRAM, and CPU variants let runner coexist with other
workloads. With `-c 0`, the context grows into the remaining reservation up to
the model's training context. A cross-process registry prevents a second
runner from blindly consuming occupied VRAM; `--wait-for-vram` turns that
refusal into a bounded queue.

`--mlock` can prevent mapped weights from being evicted, but should not be used
to force a model larger than available RAM to stay resident. Sparse MoE load
logs distinguish total file size from the smaller per-token hot set.

On a Gemma 4 E-series model `--mlock` wires everything except
`per_layer_token_embd.weight`. The forward reads that table one row per token,
so locking it would pin gigabytes a run never touches (2.99 of 6.18 GB on an
E4B Q4_K_M file). The page it shares with a neighbouring tensor stays locked,
and the load log prints both sizes. With `--parallel` the slots share one lock,
taken by the first slot that asks and released when the last slot holding the
weights is freed. A refused lock is undone in full and the load continues
unlocked, as on any other model.

On high-core-count hosts, sparse MoE decode can be memory-bandwidth bound well
before the 64-thread cap. Measure `-t 12` to `-t 16` as well as the default;
the project recorded 17.0 tok/s at 12-16 threads versus 7.8 tok/s at 64 on one
128-core gemma-4-26B-A4B run. This is workload evidence, not a universal
thread-count rule.

#### VRAM registry: priority and cooperative yield

The VRAM registry (above) accounts for who holds what; these three primitives
let cooperating processes negotiate around that accounting without turning
runner into a scheduler. All of it is **advisory**: it only has any effect on
processes that opt in by passing the flags below, and nothing in the engine
can force, signal, or kill an uncooperative one. Fair-share, priority lanes,
starvation prevention, and actual preemption are policy, and policy lives in
whatever coordinates several runner instances, not in the engine - this is the
raw material for that layer, not the layer itself.

- **Priority tag.** `--vram-priority N` (default `0`, also `RUNNER_VRAM_PRIORITY`)
  records a small-integer tag on the claim. It is printed in the refusal
  listing next to pid, model, bytes, and uptime - `pid 4821 holding 5.2GB for
  Qwen3-4B-Q4_K_M, up 4h39m, priority 3`. A ledger entry written by a runner
  built before this field has exactly 7 tab-separated columns instead of 8 and
  is read as priority `0`, the same as an explicit `--vram-priority 0`.
- **Priority-ordered waiting.** Among several `--wait-for-vram` waiters queued
  on the same GPU, a higher-priority one is admitted first once space frees -
  but only among waiters whose own request currently fits that freed space; a
  high-priority ask that does not fit yet never blocks a smaller low-priority
  one out of room it does not need. This is ordering among cooperating
  waiters, not a reservation: a process that never passes `--wait-for-vram`,
  or that claims VRAM some other way, is invisible to it and can still take
  memory out of turn.
- **A client that leaves the queue.** When a server's load is waiting here for
  one request and that client disconnects, the wait stops and the server carries
  on, unless another client is queued behind it, which keeps the wait and its
  place. A queued client that has sent its request counts as present even if it
  has left, because its close cannot be seen behind the unread request. A load
  already past the queue is not stopped: it finishes and stays resident for the
  next request. A cancel by the request's `X-Request-Id`
  (`POST /v1/runner/requests/{id}/cancel`) follows the same rule and gets an
  answer: the request ends with `409 cancelled` and the cancel reports phase
  `loading`. A swap that stops here has already unloaded the previous model.
- **Cooperative yield.** `--serve --yield-on-request` opts a resident model
  into releasing itself when asked. The ask is a REQUEST, checked only at the
  one place `--serve` is ever idle between requests - never mid-generation,
  never by a signal. An opted-in holder that sees one logs why and unloads
  cleanly, the same path `--ttl` and `POST /unload` already use. An
  unopted-in holder, or one that is busy, never notices. Nothing here is
  preemption: there is no timeout after which a holder is forced out.

None of the three needs a GPU to exercise - `tests/test_vram_registry.c`
drives the whole surface, including priority ordering, through the same
synthetic free-VRAM callback the rest of the registry's tests use.

### Measured-envelope gate

Runner already refuses to treat output as correct without a schema contract.
The measured-envelope gate extends that one layer down, to the model itself. A
certification run records what was actually *measured* for one artifact on one
runtime - the CPU==GPU identity check, the fidelity gate, whether the model
fits its memory class - into a `<model>.gguf.envelope.json` sidecar. At load
Runner reads the sidecar sitting next to the model and resolves it against the
runtime it is actually running (`runner --version` and the model's active
compute backend,
exact-match - a manifest measured on a different version or backend does not
speak for this one):

The states are distinguished by what Runner actually *knows* about the model,
not just by what they do - two of them load with a banner but mean different
things:

| State | Condition | Behavior |
|---|---|---|
| **certified** | the sidecar matches this runtime and its gate passed | loads; a banner notes the match |
| **outside-envelope** | the sidecar matches this runtime and records a measured refusal (e.g. the model does not fit, or an identity check failed) | **refused** at load with the measured reason; `--force-uncertified` overrides with a loud warning |
| **experimental** | the sidecar matches this runtime and its verdict is literally `experimental` - a real measurement that came back inconclusive | loads; a banner notes it is not certified |
| **indeterminate** | a sidecar *is* present but cannot be used to judge this run - unreadable, an unknown schema, or measured on a different runtime/backend | loads (fail-open); a banner notes it could not be judged |
| **unclassified** | no sidecar at all | loads **silently** - a transitional/legacy state |

Two of those distinctions are load-bearing. **unclassified** ≠ *experimental*: a
model with no sidecar predates or sits outside the certification pipeline, so
there is nothing measured to report - not a measurement that came back
inconclusive - and it does not warrant a banner on every load. **indeterminate**
≠ *experimental* either: "we could not read/apply the sidecar" is not the same
claim as "we measured this and it was inconclusive." As the pipeline's coverage
grows, unclassified is the state that shrinks.

The rest of the wording is deliberate too: a configuration *matches a measured
envelope*, it is not *certified* as a standing property - the claim is scoped to
that exact artifact, backend, and date. The gate is fail-open on doubt: only a
*matching* `outside-envelope` verdict ever refuses; anything unreadable, foreign,
or unrecognized is indeterminate and loads, because a wrong refusal is worse than
none. Runner only ever *reads* this file; it is produced by the certification
pipeline, never at runtime.

#### Tool-calling axis (reported-only)

A manifest may also carry an optional `tool_calling` block: a summary of how the
model behaves under tool use - engine truncation-recovery, whether the tool-call
*schema shape* still holds at a low quant, an agent-torture pass/fail, and the
model's native tool protocol. This axis is **reported-only**: it changes no
verdict and never refuses a load. When the block is present, Runner prints one
extra banner line at load, showing only the sub-fields that were actually
measured, for example:

```
envelope: tool-calling gate=pass — truncation 6/6, schema-shape@Q4_0, agent-torture pass, native granite
```

A manifest with no `tool_calling` block prints nothing extra. You can also query
a model's native tool protocol directly, without any manifest, with `runner
--info tools -m model.gguf`, which prints
`{"tool_family":…,"native_tool_protocol":…,"template":…,"sampling_preset":…}`. The full block, the evidence each
field comes from, and the honesty caveats (notably that *schema-shape holding at
`Q4_0`* is about the call **shape**, not the argument values) are documented in
[docs/envelope-manifests/README.md](docs/envelope-manifests/README.md).

## Command-line reference

`runner --help` remains authoritative for the binary being executed. This
grouped reference makes the complete interface discoverable without mixing
flags into unrelated feature sections.

### Modes and input

| Option | Purpose |
|---|---|
| `-m PATH` | GGUF path. In serve mode, `name=path,name2=path2` enables multi-model swap mode. |
| `-p TEXT` | One-shot prompt; escaped sequences such as `\n` are unescaped. |
| `-f FILE` | Append the file's contents to the prompt as written, its CRLF line ends read as LF (a lone CR stays), so one file gives the same tokens on every platform; escapes are unescaped only in `-p` text. |
| `--mmproj FILE` | Load a multimodal vision projector GGUF (`clip.vision.projector_type` / `clip.projector_type` `inkling2v`, `qwen3vl_merger`, `pixtral`, `muse-glimmer-1.5`, or `kimi-k3`) beside `-m` on CPU, CUDA, or Metal (`RUNNER_VISION_CUDA=0` forces CPU vision execution on CUDA builds; `RUNNER_VISION_CUDA_STREAM=1` streams 2D vision weights through a `<40 MiB` staging buffer instead of keeping them resident in VRAM; `RUNNER_VISION_NO_MPP=1` selects Metal 3 `simdgroup` vision kernels instead of Metal 4 `mpp::tensor_ops` on Apple Silicon). When `--mmproj` is omitted and `--no-mmproj` is not set, `--image` and `--serve` automatically load a **strictly unique** sibling `*mmproj*.gguf` sitting beside `-m` (or inside a `-hf` repository, while `-hf` main-model selection automatically ignores `*mmproj*.gguf` files); multiple candidates or dimension mismatches are never guessed (a dimension-mismatched auto-discovered sibling in `--serve` is declined with a note so text serving still starts). Enables `--image` in CLI chat/one-shot mode and multimodal image blocks (`image_url`, `input_image`, `image`) across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`. |
| `--no-mmproj` | Disable automatic companion `*mmproj*.gguf` discovery for `--image` and `--serve`. Refused if `--mmproj FILE` is also supplied. |
| `--image FILE` | Attach a PNG, JPEG, PPM, or BMP image to a one-shot prompt (`-p`/`-f`) or the opening turn of interactive chat (`-i`), repeatable up to 16 images (inserting one family vision marker per image if the prompt does not spell explicit markers). Uses `--mmproj FILE` or an auto-discovered unique sibling `*mmproj*.gguf`. Refused in non-generation modes (`--score`, `--serve`, `--bench-json`, `--train`, etc.). |
| `--pull REPO[:TAG]` | Download and verify what `-hf` would fetch, print the result and exit; no model is loaded. A mode of its own. [Details](#cli-pull). |
| `-i` | Stateful interactive chat. |
| `--serve` | Start the HTTP server. |
| `--port N` | Server port, default `8080`. Refused without `--serve`. A port another server holds is refused at startup, with `cannot bind`, on every platform. |
| `--parallel N` | Independent inference slots, default `1`; eligible CUDA/Metal dense models use microbatched decode. Valid with `--serve`, and with `--info fit` to size the estimate for the slots. [Details](#cli-parallel). |
| `--ttl N` | Swap-mode idle unload timeout, default `300`; `0` disables it. Refused without `--serve`. |
| `--force-uncertified` | Load a model even when its measured-envelope sidecar records an `outside-envelope` verdict for this runtime (refused by default). See [Measured-envelope gate](#measured-envelope-gate). |
| `--json [FILE]` | Constrain output to one valid JSON object, or to the JSON Schema in `FILE`. The two are different constraints and a record names the one it ran under. With `--pull` or `runner cached`, print the result as one JSON object instead. |
| `--info KIND` | Answer one question and exit. `caps`: machine, backend, quant, architecture, placement and sampling capabilities as JSON, no model needed. `tools`: load `-m` and print its tool-call protocol, chat template and sampling preset. `adapter`: whether a LoRA adapter can be served on `-m` and trained on it, with the sentence the real operation would refuse with. `doctor`: load `-m`, run one short probe and print a diagnostic report. `fit`: whether `-m` fits this machine, from its header alone. `recommend` (also `runner recommend`): the listed model files that fit this machine, with each one's fidelity line, offline. `cached` (also `runner cached`): the files in the `-hf` cache, with sizes and fresh SHA-256 digests, offline. [Details](#cli-info). |
| `--format F` | With `--info fit` or `--fit PATH`: `text` (default) or `json`, the fit as one JSON object on stdout (schema `xyntetik.runner.fit.v1`). [Details](#fit-check-as-json). |
| `--sizes-only` | With `runner cached` (`--info cached`): list actual sizes without reading model content or computing digests. [Details](#cli-cached). |
| `--memory GIB` | With `--info recommend`: plan for this much RAM instead of this machine's. [Details](#cli-recommend). |
| `--ram-share F` | With `--info recommend`: the share of the RAM a file's resident weights may take, `0.1` to `1`, default `0.5`. [Details](#cli-recommend). |
| `--roster FILE` | With `--info recommend`: read this copy of `docs/model-tiers.json` instead of the one built into the binary. [Details](#cli-recommend). |
| `--doctor-include-text` | With `--info doctor`: keep the probe's prompt and reply text in the report. Read the report before sharing it. |
| `--bench-json` | Run the built-in prompt/decode benchmark and print JSON metrics, with a `route` object for the run: every `paths` entry its forwards took (`batch` prefill, `solo` decode, `keep` verify rounds, `mtp`, `micro`) with the forward count and widest rows, the backend facts of `RUNNER_DEBUG_ROUTE`, the process's `kernels` counters (GEMM dispatches by weight type, CUDA split-K, CUDA attention kernels (`cuda_attn_tile` counts every tiled prefill tile, `cuda_attn_tc` the tensor-core ones among them, `cuda_attn_dec_gqa` the grouped decode launches) and KV copy-backs, Metal fast matvec and attention kernels, CPU multi-row dots), the `compiler`, `codegen` flags and `tuning` switches. |
| `--score [N]` | Return teacher-forced token logprobs, NLL, perplexity and top-1 metrics as JSON over the raw `-p`/`-f` text. With `N` (1 to 256), also report each position's N most likely tokens as `[id, logprob]` pairs, best first, in a `top` array. [Details](#cli-score). |
| `--score-out F` | With `--score`: write the JSON to F instead of stdout. |
| `--score-tokens N` | With `--score`: score only the text's first N tokens (BOS included), so a window at the head of a long corpus fits a short context. |
| `--score-ref F` | With `--score`: stream pre-computed reference logits from pinned manifest F (`xyntetik.runner.ref-logits.v1`, `.npy` or `raw-f32`) one row at a time (`O(V)` RAM) and report exact full-vocabulary float64 KL (`ref_rows`). A `topk` manifest (a reference that kept each row's K most likely ids) gives the pooled top-K KL, a lower bound on it (see `--score`). |
| `--score-ids F` | With `--score`: score the token ids in F (a JSON array of integers) in place of a `-p`/`-f` text. No tokenizer runs and no BOS is added, so the positions are the file's own. |
| `--decide FILE` | Typed decisions: one `/v1/decide` request per line of `FILE` (`state`, `questions[{question, options}]`), one response per line on stdout; the options are scored verbatim in context, no sampling. `-` reads stdin. |
| `--systemone FILE` | Clef typed decisions: one `/v1/systemone` request (`model`, `state`, `questions`) per line of `FILE`, one response per line on stdout. `-` reads stdin. |
| `--version` | Print the version and exit. |
| `-h`, `--help` | Print the option reference to stdout and exit `0`. Help asked for is written to stdout. A usage error (an unknown option, a flag with no value) prints its error line and `see runner --help` on stderr with a non-zero exit, not the whole reference, so the reason is the last thing a script or a person reads; a bare `runner` still prints the reference and ends with `error: need -m MODEL or -hf REPO[:TAG]`. |
| `--parent-pid N` | Exit when process `N` dies, whichever of its threads launched the Runner: at once on Linux 5.3 or later and on Windows, within 2 s elsewhere. A process already gone is refused. Intended for supervisor cleanup. |
| `-v` | Print verbose model and memory details, including allocated versus reachable sliding-window KV. [Details](#cli-v). |

**One mode per run.** A line that names two modes (`-p` beside `--serve`,
`--score` beside `--decide`, `--info caps` beside `--info fit`) is refused
naming both, in whichever order they came. It used to be resolved by the
order `main()` dispatched them, so `-p hi --serve` started the server and
dropped the prompt. A prompt beside a mode that never reads one (`--serve`,
`-i`, `--info tools`, `--verify`, `runner train`) is refused the same way;
`-p` and `-f` go with a one-shot run, `--score` or `--bench-json`.

### Subcommands

Two groups of work have their own command. Each is a rewrite of the flags
behind it: the subcommand takes its positionals and short option names, maps
them to the runner's flags, and passes every other token through as given,
so the flags' own checks, records and tests are what run. `runner attest
--help` and `runner train --help` print each one's reference.

`runner attest` holds the record, key, bundle and pack utilities, which need
files and never a model. `--trust-key K` is the key's hex, `sha256:` plus the
hex SHA-256 of its bytes, or a file holding either (`keygen`'s output as
written).

| Command | Purpose |
|---|---|
| `runner attest keygen OUT [--algo ed25519\|ml-dsa-44]` | Write a receipt-signing key (`xyntetik.runner.signkey.v1`: `algo`, the 32-byte seed and the public key as hex) to `OUT` and print the public key; the seed comes from the OS generator. `ed25519` (default; RFC 8032, 32-byte key, 64-byte signature) or `ml-dsa-44` (FIPS 204, post-quantum; 1312-byte key, 2420-byte signature; deterministic keygen and signing, verified against the NIST ACVP known answers). Verification accepts both; the record's signature object names its algorithm. Keep the file private. `OUT` must not exist: a key is never replaced, and a path that holds a file is refused by name (remove the file yourself to retire a key). |
| `runner attest sign RECORD --key KEYFILE [--prev PREV]` | Sign a JSON object in place, the transcript's chain and signature objects; `--prev` links it to a previous signed record. |
| `runner attest check RECORD [--trust-key K]` | Verify one record's signature and chain fields. |
| `runner attest lineage FILE [--trust-key K]` | Walk the provenance chain of a model or adapter file, of its record, of an answer's receipt, or of a `--record` directory. An unlearned adapter's chain goes through its parent record (`unlearn.parent_record`, by sha256), with the dropped row count; a missing or changed parent, or a parent link without a sha256, is BROKEN, as are a record that is its own ancestor (a cycle) and a chain longer than 32 links. Also a (versions served, timeline, chain continuity) back to its origins: each step's record re-hashed and checked against the next, each signature verified, `--trust-key` pinning the signer. Exit 0 verified and signed, 1 consistent but not all signed, 2 broken or no record. [Details](#lineage). |
| `runner attest replay RECORD [-m BASE] [--data FILE] [--teacher DIR] [--lora FILE] [--allow-same-binary] [--trust-key K] [--segment A..B \| --sample s --seed S [--report FILE]]` | Replay a training record (`.train.json`, up to `16 MiB`) on CPU and check that the output artifact's sha256 matches byte for byte. The recipe, the model overrides (`model_overrides`) and the `RUNNER_` switches (`environment`, restricted to tracked training switches) come from the record alone: a caller's flag or switch that differs is refused before training, naming the field. Pre-flight checks types, schema, signature (`--trust-key`), the form of every hash field the record carries and of each `build` field (64 hex digits for a hash, `build.binary_sha256` present; checked before the record's determinism class is read, so every build refuses the same malformed records), runner version, build compatibility (`cpu-t3-exact` requires a `T3=1` binary; `cpu-same-binary` requires `--allow-same-binary` with matching `binary_sha256`; `gpu-within-tolerance` is refused), hyperparameters, eval/kill consistency, and every cited input hash before loading weights or training. Record-cited paths omitted from CLI flags are resolved beside `RECORD` as local basenames only with symlinks/reparse points refused on both files and automatic `teacher/` directories (explicit CLI flag overrides keep caller-selected paths). Diagnostics printed from records, data files, and paths print every byte outside printable ASCII (`0x20`–`0x7e`) as `%XX` (two uppercase hex digits) and a `%` as `%25`, and every other byte as typed, a backslash included: a Windows path reads as typed, and non-ASCII file names and data lines show percent-escaped. Replay proves what data and recipe produced the weights, requires the auditor to hold the base GGUF and training data, and costs a full run (27% to 41% slower under `T3=1` on measured 4B CPU runs). Exit 0 `VERIFIED`, 2 `MISMATCH` naming the first differing field, 1 on read/CLI errors. `--segment A..B` re-runs only steps A+1..B from the step-A checkpoint beside the record and checks every checkpoint between, adapter and optimizer state byte for byte, against the record's `checkpoints` and their `checkpoint_chain` (a `--save-every` run's). A sampled audit is probabilistic: an unchecked segment is unproven, and the sample has to be the auditor's, drawn after the record is fixed ([docs/lora.md](docs/lora.md#segment-replay-an-audit-of-part-of-a-run)). `--sample s --seed S` draws s of the record's segments at random from the auditor's seed (32 or more hex digits, or `os`), replays each with `--segment`, and prints the draw so a third party can redo it, with a bound on a false segment going unseen that holds only for random draws; `--report FILE` writes it as JSON ([docs/lora.md](docs/lora.md#sampled-audit-s-random-segments)). The record carries `build.math` (`libc` or `portable`) and a top-level `platform` object (glibc with its version, else `unknown`); replay refuses nothing because of them and the exit codes are unchanged. When the output's sha256 mismatches (`adapter.sha256`, or `variant.sha256` for a full-weight record), a cause line is printed beside the `MISMATCH` line: when the record and this host both name their C library and it or its version differs, `POSSIBLE CAUSE platform.libc: recorded ..., this host ...; this build's math ...` (wording depending on whether the build's math comes from the C library or is portable); `VERIFIED` carries the same facts on stderr in that case only. `unknown` means not recorded: a record with no `platform` (written by 1.24.0 or older) or an `unknown` C library says `not recorded`, a host whose C library is unknown says `this host not recorded`, and a version missing on one side is not compared; nothing is inferred from these, and they are said only beside a mismatch. Record text in the line is escaped. Segment and sample replays print their mismatch as before, without this line. |
| `runner attest unlearn RECORD --parent-data DATA1 --dropped D [-m BASE] [--allow-same-binary]` | Audit an adapter trained with `--unlearn`: DATA1 is the parent record's data, D the dropped rows' file (both by sha256), the record has the parent's base and every recipe field, switch and model override, and DATA1 with every line of D removed is the record's data. Then it replays the record exactly as `attest replay` does, before any training if a check fails. Exit 0 `VERIFIED`, 2 `MISMATCH <field>` or refused, 1 error. |
| `runner attest bundle RECEIPT OUT_DIR [--model-sig F] [--model-pubkey F] [--key KEYFILE]` | Put a receipt, the OMS model signature and its key, the receipt key's fingerprint (sha256 of the key bytes) and a `xyntetik.runner.bundle.v1` manifest of every file's sha256 into one directory a verifier can take; `--key` also signs the manifest. A receipt whose chain does not recompute is refused, not bundled. |
| `runner attest check-bundle DIR [--trust-key K]` | Verify a bundle offline: the files are the ones listed, the receipt's chain hash recomputes, its signature is the one the manifest names, both key fingerprints recompute, and the manifest's own signature (pinned with `--trust-key`). Exit 0 OK, 2 BAD naming the file or check, 3 UNVERIFIABLE. The check does not replay the inference; the bundled receipt does, with `-m MODEL --verify DIR/receipt.json`. |
| `runner attest pack RECEIPTS_DIR OUT_DIR [--envelope F] [--attach F]... [--model-sig F] [--model-pubkey F] [--key KEYFILE]` | An evidence pack (`xyntetik.runner.evidence-pack.v1`): every `receipt-*.json` of a receipts directory (one model, one binary, one envelope manifest, or the export refuses), the OMS model signature and key, the envelope manifest the receipts name by digest (`--envelope`, refused when it is not that one) and up to 16 attachments (`--attach`, repeatable: oversight records, a tool cassette; listed by sha256, never interpreted), under `pack.json`: every file with its role and sha256, one inference per receipt (id = chain hash, the request id and surface, what shaped it, the signer's fingerprint, the envelope verdict), and the chain `segment` they form (`contiguous`, `breaks`). `--key` signs the manifest. |
| `runner attest check-pack DIR [--trust-key K]` | Verify a pack offline: the files are the ones listed and no unlisted receipt sits beside them, each receipt's chain recomputes to its id, each signature is the one named, the segment is the one stated, every receipt names the manifest's model, binary and envelope, and the manifest's own signature (pinned with `--trust-key`). Exit 0 OK, 2 BAD, 3 UNVERIFIABLE. Does not replay: each receipt does, with `-m MODEL --verify`. |
| `runner attest sign-model MODEL --key KEY.pem [--out SIG]` | Write an OMS bundle for `MODEL` (every part of a split GGUF) to `MODEL.sig`, or to `SIG`, signed with a PEM EC private key (SEC1 or PKCS#8, unencrypted, P-256/384/521) by deterministic ECDSA: the same key and model always give the same bytes. An existing bundle is never overwritten. [Details](#cli-sign-model). |
| `runner attest watermark-keygen OUT` | Write a new watermark key (`xyntetik.runner.watermark_key.v1`, mode 0600, never overwritten) and print its id. |
| `runner attest detect FILE --key WMKEY [-m MODEL]` | Score `FILE` against the watermark key: a transcript record or receipt (its own token ids, the prompt as context; no `-m`) or a text (tokenized by `-m`'s tokenizer). Prints a `xyntetik.runner.watermark_detect.v1` object (mean g-value, z, one-sided p) and exits 0 `WATERMARKED` (z >= 4), 2 `NOT_DETECTED`, 3 `INSUFFICIENT` (fewer than 16 scored tokens). |

`runner train DATA -m MODEL` trains a deterministic AdamW LoRA adapter
through the quantized GGUF the binary serves. `DATA` is plain text, or
`.jsonl` lines `{"prompt","completion","weight"}` with the prompt masked from
the loss (or `prompt_tokens` and `completion_tokens` id arrays, used as
given), plus optional `"image"` (string) or `"images"` (array of paths,
`file://` URIs, or `data:image/...;base64,...` data URIs) when `--mmproj` is
loaded for multimodal / Vision LoRA training; with `--dpo` it holds
`{"prompt","chosen","rejected"}` pairs. The adapter is written beside a
provenance record. [Details](#cli-train).

| Command | Purpose |
|---|---|
| `runner train DATA --dpo` | DPO (arXiv 2305.18290) over the adapter from preference pairs; the reference policy is these same weights with the adapter bypassed, so it costs no second copy. CPU forward/backward path. Does not activate the output adapter. |
| `runner train`: `--dpo-beta F` | DPO reference-deviation coefficient (default `0.1`). |
| `runner train`: `--steps N`, `--lr F`, `--ctx N`, `--out F`, `--save-every N`, `--lora-rank R` | Optimizer steps (`100`), learning rate (`1e-4`), training context (`128`; accepts `k`/`m` suffixes such as `4k`), the adapter GGUF to write (`adapter-out.gguf`), a checkpoint every N steps (`0`: never), and the fresh adapter's rank when no `--lora` is given (`8`). |
| `runner train`: `--vision-lora all\|projector\|off` | Multimodal Vision LoRA scope when `--mmproj` is loaded (`all` by default: adapts text `blk.*`, vision tower `v.blk.*`, and multimodal projector `mm.*` into one joint adapter GGUF; `projector`: adapts text + `mm.*` while freezing ViT blocks; `off`: freezes all vision weights and adapts text only while still encoding image turns). |
| `runner train`: `--lora FILE`, `--lora-scale F` | Continue from this adapter instead of a fresh one; multiply its trained alpha/r. |
| `runner train`: `--eot` | Append the selected template's end-of-turn token to each JSONL completion target. Opt-in; without it the supplied completion is the complete target. |
| `runner train`: `--logprobs F` | Per step, one JSON line with the logprob of every completion token under the forward that step trains through (before its update). |
| `runner train`: `--teacher DIR` | Fit each completion position to a teacher's distribution instead of the next token, the KL divergence from the teacher's top-k plus one tail bucket to the student's. `DIR` holds `topk_idx.npy` (int32) and `topk_logp.npy` (float32), each `[lines, positions, k]`, as `scripts/kd-teacher.py` writes them from a parent GGUF; `DATA` must use the id form. [Details](docs/lora.md#6-distillation-toward-a-parent-model). |
| `runner train`: `--lr-schedule constant\|cosine`, `--lr-warmup N`, `--lr-floor F` | A linear warmup over N steps, then a constant learning rate or a cosine down to F x `--lr` (0.1) at the last step. |
| `runner train`: `--batch N` | N rows per optimizer step, the loss and gradient the mean over their positions (rows in file order). Without it, one row a step, its loss summed over its positions. |
| `runner train`: `--weight-decay F` | AdamW's decoupled weight decay (`0.01`); `0` is plain Adam. |
| `runner train`: `--train-gpu` | Every weight product of a step on an NVIDIA GPU (CUDA build), the weights cached there, on Qwen3.5 and Clef the Gated DeltaNet recurrence, and a dense gated SiLU FFN whole (its adapter's products and its activation too) when the device holds every tensor. Within rounding of a CPU run, not its bytes, on the test fixtures; on a real model two arithmetic variants drift apart at the 1e-3 level within a few steps. The record names where products ran. Supported device training requires a usable GPU. On Metal, Inkling 2 Mini runs dense float32 products and its experts' products in the reference route’s order (the expert stacks stay resident on the CPU; each expert's rows are copied into a bounded device slot). The CPU recomputes individual outputs at risk of rounding differently, including subnormal results. The training record lists those outputs under `products.inkling2.guard_host_outputs`. On other backends, Inkling 2 Mini ignores this flag and trains on CPU. On Apple silicon with macOS 15 or later, Metal runs the forward, recompute and transposed products for unscaled F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS and MXFP4 weights, and for two-level NVFP4 with or without its per-tensor scale companion. These products follow the CPU summation order. The forward pass scales the dot product before adding the bias. The transposed pass scales each decoded weight. The product tests in `make test-train-gpu` check byte equality with the CPU on arm64. On Gemma 4 E-series, Metal also follows the CPU's batched arithmetic when the backward pass recomputes per-layer embeddings over eight or more tokens. The CPU runs other types, the attention backward pass, the DeltaNet recurrence and the optimizer. Check `products.tensors_on_device` and `products.tensors_on_cpu` for the split. [Details](docs/lora.md#training-on-the-gpu---train-gpu). |
| `runner train`: `--gpu-budget BYTES` | The device memory `--train-gpu`'s weights may take (default: the free memory at the start, less 512 MB; on Metal the device's working set, `budget_from` `device working set`). Weights past it train on the CPU, and which weights the device holds decides the adapter's bits, so the record names the budget and the split, and passing the recorded `budget_bytes` here reproduces them. An error when the device does not have it free. |
| `runner train`: `--resume CKPT` | Continue the run that wrote checkpoint CKPT: its adapter, AdamW moments (`CKPT.optim`), step and next rows; byte-identical to the run that never stopped. |
| `runner train`: `--eval LABEL=ROWS[,TEACHER]`, `--eval-every N` | Held-out sets (up to 8) evaluated with no update at step 0, every N steps and at the last: mean loss per position, `top1_topk` and `top1_vocab`. |
| `runner train`: `--kill-at S`, `--kill-metric LABEL`, `--kill-min-rel R` | At step S, unless LABEL's loss fell by at least R from step 0: save, write `OUT.killed.json`, exit 3 (else `OUT.kill-check.json`). |
| `runner train`: `--stop-file F` | After each step, if F exists: save a checkpoint and exit 75. |
| `runner train`: `--sign-key F` | Sign the training record in place. |
| `runner train`: `--unlearn REC`, `--drop F` | Retrain without some rows (exact unlearning as a retrain): the recipe of the training record REC, from `-m`, on DATA (REC's own data, JSONL rows) with every occurrence of F's lines removed, the rest in their order, written to `OUT.retained.jsonl`. The record adds `unlearn`: the parent record and F by sha256, `dropped_count` (rows removed) and `dropped_distinct` (lines F lists). The adapter equals a from-scratch run with the same recipe on the retained rows, byte for byte (`runner attest unlearn` checks it). A fresh cross-entropy run only: a teacher, DPO, a continued or resumed run, evals, a kill rule and a text corpus are refused by name. |

The longer spellings (`--train DATA`, `--train-dpo DATA`, `--train-steps`,
`--train-ctx`, `--train-out`, `--train-batch`, `--train-resume`,
`--train-eval`, `--train-teacher`, `--train-logprobs`, `--train-eot`,
`--train-gpu-budget`) are still accepted on the main command line.

<a id="cli-derive"></a>
`runner derive -m PARENT -o OUT RECIPE` makes a file from a parent, measures
it, and writes its record and a Hugging Face card. Each core step is an existing
mode run as a sub-process of the same binary (`--rewrite`, `--quant-error`,
`--score --score-top 20`), so the file is made and scored exactly as those
modes make and score one. Parent and live publisher runs use KL
over the reference's 20 most likely tokens, top-1 agreement, and
margin-qualified top-1 (the reference's top two more than 0.5 nats apart).
Outputs: `OUT`, `OUT.quant.json` (the rewrite's record), `OUT.derive.json`
(`xyntetik.runner.derive.v1`: both files' sha256 and bytes, and for a parent in several shards each shard's under `parent.parts`, the recipe, the
reference, the window, the measurement), `OUT.README.md`, and the score files
the measurement read. [Design](docs/derive-design.md).

| Command | Purpose |
|---|---|
| `runner derive`: `--quant T`, `--type-plan PLAN`, `--imatrix F`, `--prune-experts PLAN`, `--remove-sublayer LIST`, `--merge-lora ADAPTER` | The recipe: the `--rewrite` flags of the same names, passed through as given. At least one recipe flag is required; a file with no change from its parent is refused. |
| `runner derive`: `--target-size BYTES --high T --low T [--mid T] [--match S] [--group block\|tensor]`, or `--target-size BYTES --ladder T1,...,Tn` | Selective precision without a hand-written plan: `--quant-error` costs every tensor at every type (importance-weighted with `--imatrix`), the groups (a block's matching tensors, or one tensor) that add the least error per byte saved are demoted from `--high` to `--low` until the file fits, and the rewrite runs with that plan (`OUT.type-plan.json`). With a middle rung (`--mid`) or a ladder (`--ladder`, high to low) a group is demoted one rung at a time: the cheapest next step down any group's lower convex hull of (bytes, error) is taken first, and a rung that costs more per byte than going past it is skipped for that group and named in the record. With `--imatrix`, a candidate the matrix has no entry for (llama.cpp's imatrix leaves out `output` and `token_embd` unless run with `--process-output`) is held at the top rung and left out of the ranking, because its unweighted error does not compare with the weighted ones; the stderr, the record (`held`, `held_at`) and the card name each one. Holding them is a default, not evidence that they matter most. The ranking is `scripts/type-plan-by-sensitivity.py`'s, and the test holds the two to the same plan. Excludes `--quant` and `--type-plan`. |
| `runner derive`: `--reference hf:DIR` | Measure against the publisher's model in float32 through `scripts/gold-logits.py`, which needs Python with torch and transformers (`RUNNER_GOLD_PYTHON`, default `python3`; `RUNNER_GOLD_LOGITS` names another copy of the script). Refused before anything is made when they are missing. `--reference-arg ARG` (repeatable) passes ARG to the script as given, for a reference too large for float32 in memory: `--upcast-at-use`, or `--offload-dir DIR --max-memory GIB`; it needs `--reference`. Only this reference gets a bar verdict on the card (mean KLD at most 0.05 and margin-qualified top-1 at least 97%). The card opens with what the file is and is not for and the one text it was measured on, then its weakest number (raw top-1 agreement), then the verdict. The verdict is read from a 95% interval of each of the two numbers, not from the numbers alone: **pass** only when both intervals are inside the bar, **fail** only when one is wholly outside it, otherwise **not decided at N positions**, in those words on the card and as `measurement.bar.verdict` (`pass`, `fail`, `not_decided`) in the record; `bar.passes` is true for a pass alone. The interval is a circular block bootstrap over the scored positions in order (block: the smallest b with b x b x b at least N; 10,000 resamples from one fixed stream, so the same rows give the same interval), recorded as `mean_kld_ci95`, `margin_qualified_top1_ci95` and `bootstrap`. The interval is made from the positions that were scored: a rare, very bad position the window did not reach is not in it (on Gemma 4 31B one file's mean KLD read 0.0563, interval 0.0415 to 0.0735, over every third position and 0.0806 over every position), and it says nothing about another text. A reference result without per-position rows has nothing to resample: the verdict is then the point estimate's and the card says so. |
| `runner derive`: `--reference logits:MANIFEST.json` | Stream a `xyntetik.runner.ref-logits.v1` reference on the same tokens. Full rows give full-vocabulary float64 KL. Pooled top-K retains a single tail bucket and gives a lower bound only. See eligibility below. |
| `runner derive`: `--task FILE` | Run an additional paired one-token diagnostic on the GGUF parent and output, one model at a time on CPU. The task is optional and has no effect on the bar. |
| `runner derive`: `--task-parent RECORD` | With `--task`, reuse the complete parent outcomes in a trusted previous `OUT.derive.json`. Runner opens the parent to check the route and skips its task forwards. A mismatch stops the comparison. |
| `runner derive`: default reference | The parent file, scored by Runner on the CPU by default. The record names the observed backend. The card's first lines say it was measured against the parent file in Runner's arithmetic, not the publisher's float32 model, and it states no bar verdict; the record says `reference_kind: parent-file`. |
| `runner derive`: `--protect-spine` | Hold non-routed spine tensors (attention, MLA/DSA indexers, recurrent SSM/DeltaNet/ShortConv projections, router gates, shared experts, latent MoE bottlenecks, token embeddings, and LM head) at `q6_k` or higher (`q6_k`, `q8_0`, `bf16`, `f16`, `f32`, or `keep`), allowing sub-`q6_k` demotions only on routed expert banks (`*_exps` / `.experts.`). In `--target-size` block mode, mixed MoE layers split their routed experts from their non-routed spine so routed banks demote while the spine respects its `>= q6_k` floor. Refuses a sub-`q6_k` top rung, a whole-file `--quant` below `q6_k`, or a parent whose non-routed spine is already stored below `q6_k`. On a NemoChonk safetensors checkpoint, refuses `--quant`/`--embd-quant` below `q6_k` and defaults `--embd-quant` to `q8_0` when `--quant` is `q6_k`. |
| `runner derive`: `--kld-mode top20-floor2\|full-vocab-f64` | With `--reference`: select the KL divergence protocol. `top20-floor2` (the default for `hf:DIR`) scores `reference-top20-floor2` through `scripts/gold-logits.py`; `full-vocab-f64` emits a pinned sparse float32 reference manifest from `hf:DIR` (or validates a full-row `logits:MANIFEST.json`, refusing pooled `topk` manifests) and streams exact IEEE float64 `full-vocab-f64` KL across the entire vocabulary in `O(V)` RAM. |
| `runner derive`: `--type-plan-strict` | With a named `--type-plan` or a plan generated by `--target-size`, refuse declined rules and fallbacks before publishing the output. The recipe records strict mode; the derive record lists the actual written tensor types. |
| `runner derive`: `--corpus F`, `--window S:T:N` | The text (default `tests/fixtures/gold-corpus-2k.txt` beside the binary) and the positions S + n x T for n < N. The default is `8:3:1500`: every third position of the 4,510 tokens that the default before 1.20, `8:15:300`, already read, so it costs no forward more and its interval is about 2.2 times narrower. A file whose verdict is not decided needs more positions: `--window 8:1:4500` scores every position of the same text, and the reference run then holds 4,500 rows of the whole vocabulary (4.7 GB in float32 for a 262,144-token vocabulary, 0.6 GB for 32,000). Records made before 1.20 used `8:15:300`; give that window to compare against one of them. A corpus shorter than the window, or a `-c` smaller than it, is refused before anything is made. |
| `runner derive`: `--base-model REPO[@REV]`, `--credit TEXT` | Name what the files cannot: the publisher's repository and revision (the card's `base_model`, and the reference named by repository rather than by its local folder), and credits for inputs such as someone else's importance matrix (repeatable). Both are recorded; `--card-from` accepts them for a record that lacks them. |
| `runner derive`: `--compare LABEL=GOLD.json[:SIDE][:BYTES]` | With `--reference`: another file measured against the same reference in the same window (a `scripts/gold-logits.py` output; SIDE picks `a` or `b` of a two-sided run, BYTES is its size). LABEL goes on the card as written, so a Markdown link to the file works; it cannot hold `=`. Repeatable, up to 8. Each goes into the record's `comparisons` with the paired tests against this file (Wilcoxon on per-position KLD with the variance corrected for ties, McNemar on margin-qualified top-1), its own bar verdict from its own interval (`bar_verdict`), and onto the card, files closer than this one first. Both reports must carry the same eligible KL protocol, reference identity and ordered positions with matching reference margins and picks. Recreate older unlabelled gold reports to pair them. With `--card-from`, keep the original gold report beside the record for a new comparison. |
| `runner derive --card-from OUT.derive.json [-o CARD.md]` | Write the card from a derive record alone, with no measurement: the card a newer runner words differently, for a file measured before. Every card derive writes comes from its record this way, so the two cannot disagree. The record names its files by base name with their sha256 (the corpus, the score files, the plan), never by host path, and finds them beside itself. |
| `runner derive`: `-c N`, `-t N`, `--gpu X` | Passed to the sub-runs (`--gpu` defaults to `off` for the score runs; `-c` defaults to the window's span). |
| `runner derive` (NemoChonk safetensors foundry): `--hot-experts N`, `--hot-experts-profile FILE`, `--embd-quant TYPE`, `--gate-quant TYPE`, `--warm-quant TYPE`, `--no-mtp` | When `-m` points to a NemoChonk safetensors checkpoint directory, ingest multi-shard weights directly into a GGUF: strip vision weights, quantize bulk dense/shared projections to `--quant` (`q8_0`, `bf16`, `q6_k`, `q5_k`, or `q4_k`), token embeddings and LM head to `--embd-quant` (default `q6_k` when `--quant` is `q4_k`/`q5_k`, else `--quant`), GDP/indexer gates to `--gate-quant` (`bf16` or `q8_0`), keep `N` hot routed experts per trunk layer in `MXFP4` (`--hot-experts`, ordered by `--hot-experts-profile` when given), and pack remaining warm routed experts in `mxfp4`, `iq3_xxs`, or `iq3_s` (`--warm-quant`). |
| `runner derive` (`kimi` safetensors foundry): `--quant TYPE`, `--embd-quant TYPE`, `--gate-quant TYPE`, `--warm-quant TYPE`, `--hot-experts N`, `--hot-experts-profile FILE\|auto`, `--no-mtp` | When `-m` points to a `Kimi-K3.1-Pro` safetensors checkpoint directory, ingest single-shard, multi-shard, or shard-streamed weights into a single or multipart GGUF: quantize bulk Protected Spine projections to `--quant` (default `q4_k`; or `q6_k`, `q8_0`, `bf16`), token embeddings and output head to `--embd-quant` (default `q6_k` for `q4_k`, else `--quant`), KDA gates and Gated DSA indexers to `--gate-quant` (default `q8_0`; or `bf16`) while keeping norms, conv1d taps, AttnRes mixers, and routers in `F32`/`BF16`, place `N` hot routed experts per layer in Zone 1 (`--hot-experts`, default `0`), order and tier Zone-2 capsules via `--hot-experts-profile` (`KMC1` co-activation clique 1D-TSP LBA bijection + required `uint8_t[L * E]` `{0, 1}` tail-tier mask [all-zero allowed; `1` = 1-plane `Single-E8` tail, active only under `--warm-quant dual_e8_rans`] + optional non-negative input/FFN Hessian diagonals, exact-sized `float32[L * E]` saliency table, or `auto` router-cosine 1D TSP seriation when local router safetensors are present for `IORING_OP_READV` / `preadv` scatter-gather coalescing), pack cold routed experts into 4,096-byte aligned Zone-2 `O_DIRECT` bundles (`--warm-quant`: `iq3_xxs`, `dual_e8`, `q3_k`, `mxfp4`, `q4_k`, `q8_0`, `bf16`, with optional `_rans` / `+rans` lossless 12-bit rANS wire compression), record `general.size_label` and typed GGUF bundle dimensions when unpadded, embed `Kimi-K3.1-Pro-DSpark` unless `--no-mtp` is set, and propagate Moonshot AI's `kimi-k3.1-pro` license metadata and verbatim `.LICENSE.md` sidecar by default. |

**Paired answers.** Supply a UTF-8 JSON object like this one. Pick answers
that the model can emit in one token.

```json
{"task":"copy","version":"1","choices":["A","B"],
 "items":[{"prompt":"A","answer":"A"},{"prompt":"B","answer":"B"}]}
```

`raw-greedy-one-v1` resets the sequence for every raw prompt, uses the
tokenizer's BOS policy and greedy decoding, trims ASCII whitespace and
matches one choice exactly. It uses CPU even with a GPU score, a batch
limit of 256, `-t` or the default thread count and `-c` or the model default (at most 4096 tokens).
Task and version are strings of 1–80 ASCII letters, digits or `._-`.
Provide 2–256 distinct nonempty choices without ASCII whitespace and
1–65,536 ordered items in at most 16 MiB. Every prompt must be nonempty
and each answer must be a choice. An incomplete run yields no new task
report. Invalid answers, including empty output, count as wrong.

The record stores one character per item in each of `parent_results` and
`file_results` (`1` correct, `0` wrong choice, `-` invalid), valid counts and
all four paired counts. A loss is correct only on the parent. A gain is
correct only on the output. The card includes counts and the task digest.
Prompts and answers stay in your task file. Keep the same task bytes,
parent names and bytes including every shard, executable, route, prompt token IDs and settings
for `--task-parent`. The reuse check detects stale or incomplete records.
Use only records you trust. The receipt command runs both sides from scratch.

**Interpreting KL.** `reference.kl_method`, `kl_version`, `kl_direction` and
`bar_eligible` identify the measurement. Version 1 measures KL(reference
|| candidate). `reference-top20-floor2` renormalizes on the reference support
and places a missing candidate token two nats below its lowest listed
log-probability. Live HF runs hash the local configuration, tokenizer, Python source, index and
weight files and bind the token span, positions and reference top rows.
This adds a streaming read of the checkpoint. A live publisher run needs
a local checkpoint and the matching gold script. Supplying a publisher
checkpoint or manifest is a declaration of its origin. Digests bind the
files and cannot establish publisher authorship.

For `full-vocab-f64` a bar requires a declared float32 reference, repository,
revision, weights SHA-256, verified corpus digest and a margin-qualified
position. Otherwise the pinned measurement remains descriptive, as does
`pooled-topK-f64` for every K. Parent-file numbers also remain descriptive.
The separate raw and chat KLD scripts measure KL(candidate || reference)
on the union of the two top-20 spelling lists with a one-nat floor.
Their thresholds in evaluation records are local to that instrument.
New pairings require labelled reports. A card can still display an existing
historical verdict from the saved record.

The parent must declare `general.license`: the card copies it, and a parent
without one is refused before anything is written, unless `--license ID` gives
the source's terms (some publishers' own GGUFs carry no licence key). The card
then says the licence was given, not copied, and `--license` is refused when it
contradicts a licence the parent declares. Not in this version:
producing an importance matrix, scale-only recovery training (recovery is
`runner train` then `--merge-lora`), computing an expert-prune plan, and
uploading. A parent too large for the machine fails in its score run's own
load check.

<a id="cli-pull"></a>
#### `--pull REPO[:TAG]`

Fetches into the cache exactly what `-hf REPO[:TAG]` would: the same file
selection and tag matching, `HF_TOKEN`, cache (`$RUNNER_HF_CACHE`, else
`~/.cache/xyntetik-runner/hf`), every part of a multipart file, and the same
verification, then exits without loading anything. A cached file is checked
again before it is reported, so a repeated pull transfers no model bytes; a
file whose cached bytes no longer verify is fetched again; a download lands
in `FILE.part` and is renamed only after it verifies. `--pull` is a mode of
its own: any other option beside it (only `--json` is allowed) is refused by
name, not ignored. Exit status `0` on success, `1` for every failure.

On success stdout carries one line, the path to give `-m` and the total
size; the `hf:` notes and curl's progress stay on stderr. With `--json`,
stdout is exactly one object and nothing else, and nothing is written to
stdout on failure (here with `RUNNER_HF_CACHE=/srv/models/hf`):

```json
{"path": "/srv/models/hf/owner--repo/model-Q8_0.gguf",
 "size_bytes": 3462116256,
 "files": [{"path": "/srv/models/hf/owner--repo/model-Q8_0.gguf",
            "size_bytes": 3462116256,
            "sha256": "<64 lowercase hex>",
            "verification": "hub_sha256"}]}
```

`path` is the file to pass to `-m` (the first part of a multipart model);
`files` lists every part in order and `size_bytes` at the top is their sum.
Each `sha256` is the local file's own digest, computed in every case.
`verification` names the Hub record that checked it: `hub_sha256` (its LFS
digest) or `hub_size` (a file the Hub stores outside LFS, checked by its
listed size). A file the Hub lists with neither is refused by `--pull`
rather than reported unverified (`-hf` still loads such a file).

<a id="cli-cached"></a>
#### `runner cached [--json] [--sizes-only]`

`cached` (also `--info cached`) inventories the files actually present in the
cache used by `-hf` and `--pull`, without network access or loading a model.
`RUNNER_HF_CACHE` selects the root; otherwise it is
`~/.cache/xyntetik-runner/hf` on POSIX or
`%LOCALAPPDATA%\xyntetik-runner\hf` on Windows. A missing cache is an empty
inventory and is not created. Only `--json` and `--sizes-only` may accompany
this mode. `runner recommend` continues to give advice from the support
roster; `/v1/models` continues to list what the server serves.

The default reads **every cached model byte** to compute fresh SHA-256
digests with a bounded streaming buffer and one reader at a time. A cache
containing tens of GB costs a full sequential disk scan; this can take minutes.
The current file and its size are printed to stderr as hashing starts.
Use `--sizes-only` for a fast metadata-only inventory: `sha256` is then
`null` and `hash_status` is `not_requested`.

Regular `.gguf` files are listed, including projectors (`auxiliary: true`),
with repository subfolders preserved. Traversal is limited to 128 nested
directory levels under each repository; deeper directories produce an error.
`.part` downloads and directory/file
symlinks (Windows reparse points) are skipped. Multipart files form one entry
with the first-part path, the sum of present component sizes, the numeric
component order, `parts_expected`, and `complete`. Missing first or later parts
remain visible as incomplete; that path is not a claim that the set can load.
Presence in the cache does not imply admission, sufficient RAM, or service.

With `--json`, stdout is exactly one object of schema
`xyntetik.runner.cached.v1`, with `cache_root`, `models`, and `errors`.
Each model has `path`, `repo` (nullable), `cache_dir`, `size_bytes`, `complete`,
`auxiliary`, `parts_expected`, and `files`. Each file has `path`,
`relative_path`, actual `size_bytes`, local `sha256` (nullable), and
`hash_status` (`computed`, `not_requested`, `unreadable`, or `changed`).
`path`, `size_bytes`, `files`, and `sha256` use the same meanings as `--pull`.
There is no synthetic digest for a multipart model.

Optional `listed_sha256`, `listed_size_bytes`, and `listing_match` compare
against `.files.json`, the last cached Hub listing (read only when it is a
regular file no larger than 8 MiB). They are nullable; a match
is an **offline comparison**, not a fresh Hub verification. A stale, missing,
or malformed listing never hides actual files and is never repaired here.
The directory spelling `owner--repo` is ambiguous when either component
contains `--`; `repo` is reported only when an explicit valid listing id maps
back to that directory. Otherwise the local paths remain the identity.

Exit status is `0` for an inventory, including empty or incomplete sets and
listing mismatches. Read/traversal/hash failures produce explicit `errors`,
retain the enumerable entries, and exit `1`; fatal setup/allocation/output
failures also exit `1`. A file whose metadata changes during hashing gets
`hash_status: "changed"` and no claimed stable digest. The before/after
metadata check is best effort, not an atomic filesystem snapshot.

<a id="cli-parallel"></a>
#### `--parallel N`

Independent inference slots for a single-model server, default `1`. On CUDA and (since
2026-09-01) Metal, ready slots decode as one microbatch sharing a single weight sweep
per step, measured faster in aggregate at 4-8 slots on Metal, and
**bit-identical to sequential decode** by twin-kernel construction, gated in `make test`
(`test-batch-identity`). Dense models only; MoE/recurrent families decode sequentially.
`RUNNER_METAL_BATCH=0` restores sequential on Metal.

`RUNNER_METAL_BATCH_TILES=1` (opt-in, Metal) runs the microbatch's weight products on the
prefill GEMM tiles once 6 or more slots decode together. It is not bit-identical to
sequential decode: the tiles sum in another order, so a slot's tokens can differ from what
it would decode alone. On an Apple M1 with K2-Horizon-1B it raised aggregate decode at 8
slots from 45.2 to 63.2 tok/s (Q4_K_M) and from 58.2 to 69.9 tok/s (Q8_0); below 6 slots
the tiles were slower, so the identity route keeps those widths. The gain depends on the weight type and width: on SmolLM2-1.7B at 8 slots the Q4_K_M was slower (45.2 to 42.5 tok/s) and the Q8_0 faster (34.5 to 46.8 tok/s, no further from the publisher than the identity route). Against the publisher's float32 model over 2,000 positions it read 1.006x the identity route's mean KLD on the Q8_0 (0.003625 against 0.003604) and 0.9996x on the Q4_K_M, not distinguishable on either, and margin-qualified top-1 of 95.84% against 95.98% on the Q4_K_M. The route line and the `--score` and `--bench-json` route records name it (`micro=tiles` in the backend detail). Receipts name actual tiled generation in `profile.route.micro` as `tiles`, including a later CPU fallback; merely enabling the switch does not mark an identity-only receipt. They also record which decode positions ran the tiles and at what microbatch width, in `profile.route.micro_steps`: runs of `[first position, count, width]`. A position the list does not hold was decoded on the identity route. A list too long to record is marked `micro_steps_truncated`. `--verify` reads the list before loading the model and replays it on a Metal build. Each listed position decodes as column 0 of a microbatch of its recorded width, beside stand-in instances of the same file that decode the prompt's first token at position 0, so nothing of another client's turn is needed. The other positions decode solo. This rests on a measured fact, on SmolLM2-1.7B Q8_0: under the tiles a column's result does not depend on the width (6, 7 or 8), on which column it sits in, or on what the other columns hold. After the replay the verifier checks that the tiles ran at exactly the recorded steps; if they did not, the record is `UNVERIFIABLE`. It is also `UNVERIFIABLE`, never replayed solo, with the reason named, when: there is no schedule (a record from before it was kept); the schedule is truncated or malformed (a tiled step under 6 columns included); the build is not a Metal one, or the record names another backend; or the verifier's route differs from the record's (`RUNNER_METAL_BATCH_TILES=0` set in the verifier is one way). A replay costs one microbatch step for each listed position plus the stand-ins' load. On SmolLM2-1.7B Q8_0, a 256-position score with the same stand-ins, every position tiled, took 33.9 s against 12.4 s solo. In memory, creating the microbatch maps the turn's whole KV cache at the record's context, and each stand-in adds a few MB. On an Apple M1 with SmolLM2-1.7B Q8_0, a `--verify` reached a 820 MB peak footprint at `-c 4096` (28 MB solo) and 1,592 MB at `-c 8192`; Phi-3.5-mini Q4_K_M reached 1,587 MB at `-c 4096`. The verifier estimates this before anything loads (the KV cache at the record's context plus 16 MB per stand-in) and refuses by name, with both figures, when the available RAM cannot hold it. This route remains opt-in.

### Generation and context

| Option | Purpose |
|---|---|
| `-n N` | Maximum generated tokens, default `256`; `-1` runs until EOS. |
| `-c N` / `--context N` / `--ctx N` | Context length (accepts `<N>k`/`<N>K` for `× 1,024` and `<N>m`/`<N>M` for `× 1,048,576`, e.g. `-c 64k`, `-c 1m`); default is the smaller of model maximum and 4096 (`262144` on `nemochonk`). Under `--reserve` the default is the auto-fit instead: the context the reservation leaves after the weights. `-c 0` says the same thing explicitly. On `inkling2_loop`, `-c >= 32768` (`32k`) automatically selects `--kv q8` when `--kv` was not explicitly passed. |
| `-b N` | Prompt batch size (accepts `k`/`m` suffixes such as `-b 2k`), by route and total RAM (inside a container, its memory limit): `64` below 6 GB, `256` below 12 GB, else `512`; the CPU route (`--gpu off`, `-ngl 0`, a session image's run) and an `inkling2_loop` file outside its CUDA route are capped at `256`. Explicit `-b` overrides. [Details](#cli-b). |
| `-t N` | Worker threads; defaults to physical cores and is capped at `32`. Inside a container the default starts from the cgroup's CPU quota (`cpu.max`, rounded up) when that is below the CPUs the process may run on, so a container held to 26 CPUs on a 128-CPU host sizes for 26. The cap is measured, not assumed: decode PEAKS at 32 threads and regresses above it on many-core hardware (a 64-core Zen 5 box in 2026-08, and a 128-core sweep in 2026-08 where both models peaked at 32 while the previous default of 64 cost up to -41% decode and -55% prefill). Only machines with more than 64 logical CPUs are affected; below that the default is unchanged. An explicit `-t` is honoured up to 64. The default leaves the logical CPUs past the physical cores to the rest of the machine, and it is not the fastest setting everywhere (2026-10-20, one model file at a time, CPU only): on an Apple M1, 8 threads (performance and efficiency cores) read prompts 11-18% faster than the default 4 and decoded 2-11% faster; on a 4-core, 8-thread desktop CPU, 8 threads decoded 5-22% faster than 4; on 16 cores of a shared server, 32 threads read prompts 18-23% faster than 16 and decoded between 17% slower and 9% faster. A machine that runs nothing else can set `-t` to its logical CPU count; measure on the workload first. |
| `-s N` | RNG seed; default is time-based. The seed is mixed through splitmix64 into the state the sampler starts from, as a request's `seed` is, so seeds 1, 2, 3 start unrelated streams from their first token. Every value, `0` included, is a seed. With `--serve`, each request that samples takes the next place in one server-wide order, and an unseeded one draws from the seed and that place, so the same requests in the same order sample the same output at any `--parallel`. A request's own `seed` wins; a greedy or refused request takes no place. |
| `--think [on\|off\|auto]` | In interactive chat only: request the family's thinking prompt shape (`on`; bare `--think` is `on`), its non-thinking shape (`off`), or what the family's own reference template renders (`auto`, the default). Family support varies. [Details](#cli-think). |
| `--temp F` | Temperature; `0` is greedy and disables repeat penalty. |
| `--top-k N` | Top-k sampling; `0` disables it. Several presets ship `0`, where setting it is a measured decode-throughput win that also changes the sampled distribution - see [`--top-k 40`](#--top-k-40-a-faster-constrained-decode-with-different-semantics). |
| `--top-p F` | Nucleus sampling threshold. |
| `--min-p F` | Probability floor relative to the top candidate; `0` disables it. |
| `--repeat-penalty F` | Recent-token penalty; `1` disables it. |
| `--rope linear=F,yarn=F,base=F` | Position scaling, a comma list of named settings. `linear=F` forces linear rope position scaling. `yarn=F` overrides a model's native YaRN factor while preserving its original context and correction parameters; refuses models without YaRN metadata and excludes `linear`. `base=F` overrides the rope frequency base. Beyond the training context YaRN is applied automatically without any of this. |
| `--system TEXT` | System prompt in interactive chat (`-i`) only; refused in raw one-shot and server modes. |
| `--chat-template NAME` | Override the chat template. See the complete list and family-specific thinking behavior below. [Details](#cli-chat-template). |
| `--no-bos` | Do not add the beginning-of-sequence token (the file's `tokenizer.ggml.add_bos_token`, or without that key its family's default: SentencePiece, Llama 3 and Mistral Tekken add one). A raw prompt that already starts with the token gets it twice unless this is set. |
| `--ignore-eos` | Continue generation past end-of-text tokens. With `--serve`, the default for every request; a request's own `ignore_eos` (true or false) wins for that request. |
| `--reasoning-effort low\|high\|max` | Default Mistral v15 / NemoChonk `[MODEL_SETTINGS]` reasoning effort header (default `high`, overriding third-party templates that default to `low`). Per request: `reasoning_effort`. |
| `--reasoning-budget N` | Close a reasoning turn once it has spent N tokens (budget forcing; `0` is off, the default). Per request: `reasoning_max_tokens`. Needs a model whose reasoning turn ends on a single token. |
| `--reasoning-budget-message S` | The sentence the forced close writes before the close token (default: a short neutral one; `""` for a bare close). Per request: `reasoning_budget_message`. |
| `--reasoning-temp F` | Temperature for reasoning turns only; calls and answers keep the request's own sampler (off by default). Measured on a Kvist-14B checkpoint, 0.6 passed 49 and 47 of 60 agent tasks over two seeds against 51 for greedy, and `--loop-guard` passed 54 (see [Reasoning-channel sampling](#reasoning-channel-sampling)). Per request: `reasoning_temperature`, with `reasoning_top_p`, `reasoning_min_p` and `reasoning_top_k`. |
| `--loop-guard` | Close a reasoning turn that starts repeating (a span repeated back to back); off by default. Per request: `loop_guard`, `loop_guard_span`, `loop_guard_repeats`, `loop_guard_window`, `loop_guard_everywhere`. |
| `--bare-recipients` | Muse only: write a bare tool name verbatim in the system turn's valid-recipients line (`read`) instead of the reference's namespace pattern (`read.*`); off by default (the reference rendering). Per request: `bare_recipients`. |

<a id="cli-b"></a>
#### `-b N`

Prompt batch size. The default is sized from **total** RAM, by route:

| Route | below 6 GB | 6 to 12 GB | 12 GB or more | RAM unknown |
|---|---|---|---|---|
| `--gpu auto` (the default mode, also on a host with no GPU) | `64` | `256` | `512` | `512` |
| the CPU route: `--gpu off`, `-ngl 0`, a session image's run | `64` | `256` | `256` | `256` |
| an `inkling2_loop` file (Inkling 2) outside its CUDA route | `64` | `256` | `256` | `256` |

**Limits first:**
- The CPU route stops at `256` because `512` is not measured there.
- An `inkling2_loop` file takes the GPU default (`512` at 12 GB or more) on its CUDA route and the CPU route's rule (`256`) everywhere else: its runtime and `--info fit` share
  one default, so the fit and the load cannot disagree. `--gpu auto` on a CPU-only host of 12 GB
  or more already runs `512` unmeasured (R3.75).
- Windows is not measured yet.

**Why the CPU route moved:** since R3.60 a prompt's rows are the same bytes at any width, so the batch changes
speed and memory, not output. Before R3.74 it took a flat `64`, and `-b 256` read 9% faster than `64` there
(an RTX 5070 host's CPU, Qwen3-4B, a 193-token prompt: 1.0907x, 95% interval [1.0790, 1.1069]) for 18 to 28 MiB
more memory. On the GPU, more columns per dispatch pay too (Metal on an Apple M1: +9% prompt tok/s at `512`
over a flat `64`). Total RAM rather than free RAM on purpose: batch
size changes how reassociating prefill paths tile their sums, and a default read off the
machine's ambient load would make "the same command" produce different tokens on a busy
day. A fixed machine fact cannot. `-b` always overrides.

<a id="cli-think"></a>
#### `--think [on|off|auto]`

In interactive chat (`-i`), request the model family's thinking or non-thinking prompt
shape. They are refused in raw one-shot and server modes rather than being silently
ignored; server callers use the request-level `enable_thinking` field. With neither
flag, Runner renders whatever that family's own reference template renders, which is not
the same answer for every family. Families without a distinct thinking prompt accept the
flag and ignore it rather than approximate one. On `inkling2`, `--think off` and
`--no-think` map to effort `none` (`Thinking effort level: 0`), while `--think on`
and `auto` keep the publisher default `0.9`. Because the model still reasons first
at effort `none` (probed on the real checkpoint on 2026-11-23: content `0 B`,
reasoning `192 B` at `48` tokens and `701 B` at `160` tokens), this selects the
least effort, not thinking off.

<a id="cli-chat-template"></a>
#### `--chat-template NAME`

Force `chatml`, `chatml-think`, `llama2`, `llama3`, `mistral`, `mistral-v1`,
`mistral-nemo`, `mistral-sys`, `mistral-v15`, `zephyr`, `phi3`, `phi4`, `gemma`, `gemma4`, `gemma4-mainline`, `gemma4-bolt`, `apertus`,
`ornith`, `qwen35`, `qwen35-nothink`, `qwen36`, `nemotron`, `nemotron35`, `hermes4`, `granite`, `granite4`, `granite42`,
`qwen38`, `qwen3-coder`, `mellum`, `minicpm5`, `trinity`, `lfm2`, `lfm2-8b`, `lfm2-24b`, `mimo`, `spark`, `spark25`,
`k2-horizon`, `flint`, `muse`, `muse15`, `harmony`, `olmo3`, `olmo2`, `tulu3`, `tulu3-olmo2`, or `raw`; default is auto-detection. The three Mistral framings are not interchangeable: `mistral`
is the v0.3 / Mistral-Small-2409 form and the fallback for an unrecognised Mistral
template, `mistral-v1` is v0.1/v0.2, `mistral-nemo` is Nemo-Instruct-2407. They differ
by a space beside each `[INST]`/`[/INST]` marker and by which user turn carries the
system prompt - one SentencePiece token per divergent space. `mistral-sys` is the newer
`[SYSTEM_PROMPT]` form that the `mistral3` files (Ministral 3) embed, detected by that
marker. gemma-4 likewise ships two
chat-template revisions that auto-detect and are byte-exact to their own reference:
`gemma4` is the E-series (E2B/E4B) form, `gemma4-mainline` is the 12B/26B-A4B/31B form,
which pre-seeds an empty thought block on the thinking-off generation prompt where the
E-series pre-seeds nothing. `gemma4-bolt` is NVIDIA's form for Nemotron 3.5 Bolt E4B,
also detected from the template text: an assistant turn that carries tool calls writes its
text before the calls rather than after the tool results, and the model's turn stays open
after a tool result. That is the publisher's template as fixed on 2026-11-16, and Runner
renders it so for the Bolt files published before the fix too, whose template closed that
turn. `olmo3` is OLMo 3's own template (allenai/Olmo-3-7B-Think), byte-exact to
it: a request declares functions as a string in `messages[].functions` (a system or user turn), replays a call as
a string in `messages[].function_calls`, and returns its result as an `environment` turn. The template has no
OpenAI tool protocol, so `tools`, `tool_calls` and `tool` turns (and the Responses and Messages surfaces' tool
items) are refused on it with a 400 naming those fields, never dropped. `olmo2` is OLMo 2 Instruct's template
(allenai/OLMo-2-0425-1B-Instruct), byte-exact to it: the BOS once, a newline after a system or user turn, and the
end-of-text token after an assistant turn. It has no tool protocol either, so the same fields are refused on it with a
400. `tulu3` and `tulu3-olmo2` are Tulu 3's template (allenai/Llama-3.1-Tulu-3, and allenai/OLMo-2-0325-32B-Instruct,
which ships it), byte-exact to it: OLMo 2's turns with no BOS written, and the file's own end token after an assistant
turn, Tulu 3's `<|end_of_text|>` (`tulu3`) or OLMo 2's `<|endoftext|>` (`tulu3-olmo2`); detection picks by the file's
end token. No tool protocol, refused the same way. Applies to interactive chat and to `--serve`, including
reloads after `/unload` or a `--ttl` expiry. An unrecognized name is an error, and the
flag is refused with a swap set (`-m "name=path,name2=path2"`) because it names one
template for a set of models that each detect their own - serve that model on its own
instance instead.

### Placement and memory

| Option | Purpose |
|---|---|
| `--gpu auto\|off\|N` | Auto-detect offload (the default), force CPU, or force exactly the first `N` layers onto the GPU with the rest on the CPU; `0` means no GPU. Omit the count for auto-fit. On Metal a count also overrides the residency veto: a model larger than available RAM is refused for auto-selected partial offload, because nothing pinned can be held resident and the measured result was 8-35x slower decode, but an explicit `--gpu N` splits it anyway. A Metal split also needs a layout it can wrap: the device holds a prefix of the file reaching the farthest tensor of its layers, so the layers may be stored in any order (a name-ordered file wraps more of itself), and after the first layer only tensors a split never reads from the device may appear (the head and the embedding, `output_norm`, `output`, `token_embd`, and gemma-4 E-series' per-layer tables); any other tensor there refuses the split, and the message names it. |
| `--gpu-route R` | CUDA only: which tensor-core, attention and MoE kernels whose sums differ from the reference kernels run, `reference` or a comma list of `tc2`, `sm80`, `attn-tile`, `attn-dec`, `attn-tc`, `moe-tc`, `moe-grouped`, `moe-limb`. Transcripts and receipts record the set and `--verify` replays with the record's. [Details](#cli-gpu-route). |
| `--cpu-moe [N\|auto]` | CUDA hybrid placement: keep all, the deepest `N`, or an auto-fit set of expert FFNs in system RAM. On the Inkling 2 CUDA route `--cpu-moe` is a switch: bare, `N` and `auto` all keep every expert stack in system RAM, and `N` and `auto` are not read. Without it, that route's own fit decides which expert stacks stay on the host. |
| `--wait-for-vram [S]` | When another registered runner is holding the GPU, queue for up to `S` seconds instead of refusing (bare: `300`). `--serve` queues by default, since a server under a service manager should wait for its turn; every other mode refuses at once, naming who holds what, and `0` spells that out for a server too. The queue is for registered runners only: when none is holding or loading anything, there is nobody to wait for, and a file larger than the card loads at once with what is free (the adaptive split trims layers onto the CPU) instead of sitting out `S`. |
| `--vram-priority N` | Advisory priority tag on this claim, default `0` (also `RUNNER_VRAM_PRIORITY`). See [VRAM registry: priority and cooperative yield](#vram-registry-priority-and-cooperative-yield). |
| `--yield-on-request [on\|off]` | In `--serve`, release the resident model at the next idle point when another process has asked it to (`vram_request_yield`). A request, never preemption. `on` by default when serving (bare `--yield-on-request` is `on`); `off` keeps the model. See the same section. |
| `--reserve P` or `--reserve vram=P,ram=P,cpu=P` | One percentage caps this process at `P` percent of total RAM and VRAM; the named form sets each budget on its own: `vram` (the CUDA layer-fit budget, [details](#cli-reserve-vram)), `ram`, and `cpu` (size the default thread count as a percentage of cores). Without `-c` the context is auto-fit to what the reservation leaves after the weights. |
| `--kv f16\|f32\|q8\|k8v4\|fp4` | Choose KV cache storage; precision, memory use and backend support differ by format. `f32` is a measurement instrument, on the CPU and on CUDA. [Details](#cli-kv). |
| `--kv-ring auto\|on\|off` | Give sliding-window layers only their window of KV rows, output-identical to the flat cache. `auto` (default) turns it on only when the weights and the flat cache do not fit; `-v` says why it is on or off. [Details](#cli-kv-ring). |
| `--mlock` | Ask the OS to wire mapped weights into RAM; failure is non-fatal. A Gemma 4 E-series per-layer token table stays pageable. Runner maps its weights, so a one-shot CLI run of a mapped 4B file on an 8 GB Mac pays about 3 GB of page-in inside its first prompt (Qwen3-4B Q4_K_M: 28 against 85 tok/s of 512-token prefill, 2026-11-04); `--mlock` or a resident server holds the weights. |
| `--moe-prefetch on\|off\|auto` | Prefetch routed expert blocks. Auto enables it only for measured oversubscribed Apple Silicon cases. |
| `--hot-experts N` | For NemoChonk, place N routed experts per trunk MoE layer in CUDA VRAM or Metal buffers. The remaining experts stay in host memory. The default comes from the file, 60 of 512 for the published 95B model. Use `--hot-experts 512` for all experts on the device. The load message reports both counts. The score route field `backend_detail` includes `host_mx`, the CPU kernel for host experts. On x86-64, builds with GCC 9+ or Clang 12+ select AVX-512 VNNI at runtime when supported, retaining the baseline path elsewhere. On AArch64 the host expert kernel uses NEON. It reports `neon_dot` when compiled with dot product instructions and `neon` for widening multiply and add. On Metal, `--info fit` counts device buffers against both the GPU working set and available system RAM. |
| `--pcie-frac F` | On NemoChonk with a device (CUDA or Metal), stream a fraction of the expert groups held in host memory to the GPU while CPU workers handle the rest. The fraction ranges from 0 (default, off) to 1 (all), rounded up to whole groups per layer. |
| `--mtp-vocab N` | Limit the NemoChonk draft head to the first N token IDs. Zero (default) or a value at least as large as the vocabulary uses the full set. A smaller value reduces draft computation and can lower acceptance. Verification always uses the full vocabulary. |
| `--no-mtp` | Leave the NemoChonk drafter disabled. The fit estimate includes its weights and buffers only when `--draft mtp` or `--mtp` activates it. |
| `--draft SOURCE` | Speculative decoding from one source per run, named by its spelling. `PATH`: a same-vocabulary draft GGUF, or on Metal a `DFlash2DraftModel` checkpoint directory (or its `model.safetensors`, paired with `config.json`) ([details](#cli-draft)). `mtp`: the model's own NextN/MTP predictor block ([details](#cli-mtp)). `mtp:FILE`: that block from a companion GGUF when the model file was exported without one ([details](#cli-mtp)). `lookup`: n-gram matches in the context itself, no weights and no draft forward ([details](#cli-draft-lookup)). `off`: no source, not even a default ([defaults](#draft-defaults)). A second source on the line is refused, not ignored. A server given a swap registry (`-m a=...,b=...`) refuses to start with a draft, which needs a single served model. |
| `--draft-k N` | Draft tokens per speculative round, `1` to `15`, for every draft source (a round verifies the drafts plus the correction, at most 16 rows). NemoChonk MTP defaults to three drafts and verifies four rows together. On Metal, `DFlash2DraftModel` checkpoints default to `5` on Qwen4 and `3` on Inkling 2 and wide dense targets, and clamp `--draft-k` to `block_size - 1` (and `7` on Inkling 2, where verify rounds span up to eight rows). For other models the default is `4`, except on CUDA with every layer on the device, where it is `7` for `--draft lookup` and `2` for `--draft mtp`. A partial offload keeps `4`, since its CPU layers pay most of a step for each verify row. The startup line prints the width a run takes. Measured on an RTX 3070 (2026-11-03, 256 greedy tokens): lookup on an in-context edit reads 2.86x plain at 7 against 2.43x at 4, since a verify row costs about 0.2 of a step up to eight rows. Qwen3.5-4B's NextN head reads 1.13x on code and on tool calls at 2 (tool reaches 1.20x at 3). On prose the head loses at every width: 0.88x plain at 2, and 0.68x at the old default of 4. Leave it off for prose. A width that follows each turn's acceptance was measured against these fixed widths and lost (0.97x), so there is no automatic width ([report](docs/compat-reports/r3.3.7-draft-width-defaults-2026-11-03/README.md)). All sources stop at the context boundary, including with `-n -1`; a final verify row cannot emit a bonus beyond the context or transcript token buffer. |
| `--draft-conf-min P` | Stop chaining speculative drafts (`--draft PATH`, `--draft mtp`, `DFlash2DraftModel`) once the drafted token's full-vocabulary softmax probability drops below `P` (`0` to `1`, default `0` = off). The first drafted token of a round is always emitted so step-0 draft work already executed is still verified; trailing low-confidence proposals (`j >= 1`) are truncated before verification to avoid activating extra cold MoE experts on likely-rejected tails. Target verification remains exact (`0-ULP`). |
| `--draft-required` | Fail instead of falling back to plain decoding when a requested draft model is refused. [Details](#cli-draft-required). |

<a id="metal-kv-grows"></a>
#### The KV cache on the Apple GPU grows with the context

On the Apple GPU the KV cache is not held whole from load. It lives in host memory, and the GPU maps
the rows a context has used, 256 at a time, as the context fills. A short prompt at `-c 8192` holds
one step of rows, not 8,192, so a model whose whole-context cache would not fit beside its weights
still runs on the GPU: Phi-3.5-mini Q4_K_M at `-c 8192` on an 8 GB Mac decodes at 17 tokens a second
on the GPU, where it used to be refused and run on the CPU at 7.6. The load line says so:
`gpu: the KV cache grows with the context, 256 rows at a time (256 of 8192 mapped); a grow that does
not fit in RAM continues on the CPU`, `--bench-json` gives the rows mapped (`route.kv_rows`), and the
end of a run says how often the cache grew: `gpu: the KV cache grew 3 times, to 768 of 8192 rows`.

Each step pauses the next token while the new rows are mapped: about 8 ms at 2,048 rows and 23 to
41 ms at 8,192 rows for Qwen3-4B Q4_K_M, against a decode token of about 182 ms at that context
(measured on one 8 GB Apple silicon Mac). Each step also checks the RAM available and the Metal
working set. A step that would not fit does not fail the request: the run continues on the CPU for
the rest of the run, on the same rows, which stay in host memory, and stderr and the route's
`fallback` say why. A partial split is admitted on its weights plus the first step of rows.

<a id="cli-reserve-vram"></a>
#### `--reserve vram=P`

Override only the VRAM budget. The CUDA layer fit spends a budget that starts from the
driver's free-memory view, is bounded by the OS video-memory budget for this process
where the OS publishes one (Windows, WDDM: `IDXGIAdapter3::QueryVideoMemoryInfo` on the
adapter matched by LUID, minus what the process already holds), is capped by this flag,
and keeps a headroom of the larger of 512 MiB and one thirty-second of the budget for the
driver context, PTX JIT, allocator slack and the OS reserve. The 2026-09-14 Windows
report's 12 GB card was filled to 11.7 GB from the driver's view alone and paged over
PCIe; the budget and headroom the fit chose are logged at load (`gpu: OS video memory
budget ...`), and `gpu: VRAM ... free after init` reports the observed remainder. Where
no OS budget exists (Linux, macOS) the driver's view with that headroom is what the fit
spends, said so in the log.

WDDM also lowers a process's budget while its own upload fills the card (an RTX 5070
read 11.72 GB before the weights and 10.96 GB after them), so the figure the fit used is
not the one the load ends under. On Windows the load reports the budget again once the
weights are on the device (`gpu: OS video memory budget after the weights ...`);
nothing is re-sized from it. With `RUNNER_DEBUG_VRAM=1` the load also prints its usage
against that budget after init, and says when it is over. Over it, Windows may move part
of the process's video memory to system memory, but that it slows decoding was not
shown: on that card a load 0.3 GB over the budget decoded at full speed, and one layer
fewer, which fitted, ran three times slower on a MoE file because that layer's experts
then ran on the CPU. If decoding is slower than expected, compare with a smaller share
of the card (this flag) or fewer GPU layers.

Inkling 2 Mini on CUDA (default under `--gpu auto`; `RUNNER_INKLING2_CUDA=0` forces CPU) places its weights through the same
device budget calculation as the generic loader: driver free memory bounded by the OS
video-memory budget (WDDM on Windows) and `--reserve vram=P`. Everything the fit counts
(the weights, the small tensors, every slot's K/V, the buffers it reserves and the memory
it keeps free) stays within that budget. `--info fit` prints the reservation (`dev reserve`)
and, where the OS publishes a video-memory budget, `dev os budget`; the load line names
whichever bound the placement. `--reserve ram=P` and the context auto-fit do not apply to
`inkling2_loop`; the load says so.

<a id="cli-kv"></a>
#### `--kv f16|f32|q8|k8v4|fp4`

KV cache storage. `q8` stores q8_0 blocks at about 53% of the f16 bytes; `fp4` stores
E2M1 values with one UE4M3 scale per 16 channels at about 28%, so each roughly doubles
the context that fits; `k8v4` keeps K at q8_0 and stores only V as fp4, about 41%,
because K is the side a 4-bit cache hurts (see the measured split under [Long contexts](#long-contexts)). All are
lossy: output is not token-identical to an f16 cache, and the cost is measured per model
with `scripts/kld-compare-raw.py` against the same file's f16 cache. f16 is the default.

How the quantised formats round, the same on every backend:

- **q8:** each value is divided by its block's largest magnitude over 127 (in f32, before
  that scale is stored as f16) and rounded to the nearest integer, a tie away from zero.
- **fp4:** the block's scale is rounded up to the next UE4M3 value; each scaled value takes
  the nearest E2M1 level, a value halfway between two levels taking the larger magnitude.
- **Across backends:** the CPU, CUDA and Metal store the same codes for the same values. A
  value that lands on a rounding boundary still stores one code apart when two backends'
  floats differ in the last bit. On one Apple GPU a q8 element reached 98.500000 where the
  CPU had 98.499992. The device and CPU gates count such straddles and judge the device
  against a CPU replay that takes the device's code at each one (`tests/kv_straddle.h`).

`f32` keeps K and V unrounded. It is a measurement instrument, not a speed or quality
default.

- **Cost:** it doubles the KV memory against f16, and every attention read moves twice the
  bytes.
- **What it is for:** taking the cache's rounding out of a comparison. One example is a
  model's distance from its publisher's float32 forward, where the f16 cache is one of the
  perturbations an engine adds.
- **Measured on gemma-4-26B-A4B's bf16 conversion:** the CPU path's distance from the
  publisher's float32 forward, 2,000 positions each, with the f16 cache, then `--kv f32`:
  - chat text: 0.00068, then 0.00003;
  - raw text, where this instruction-tuned model is out of format: 0.428, then 0.0055.
  - [The record](docs/gemma4-26b-reference-2026-11-10.md).
- **Where it runs:** on the CPU, and on CUDA, including a partial split, where both halves
  keep f32 rows. The device's f32 cache stores the projections byte for byte. It agrees
  with the CPU's f32 cache on top-1 at every teacher-forced position, and it sits closer to
  it than the device's f16 cache does (`make test-cuda-kv-f32`). The rows are twice as wide,
  so the grouped decode attention at head_dim 256 (it fits up to 164) and the absorbed MLA
  decode at deepseek2's 576-wide rows do not fit their shared-memory tiles, and those layers
  take the generic attention kernels. On Metal the attention reads f16, q8_0 and fp4 rows only, so a
  run there that could reach the device is refused with that reason rather than given f16.
  Add `--gpu off`.
- **Where it is named:** receipts (`profile.kv`), the route, `--info doctor`, KV snapshots
  and session images all say `f32`, and `--verify` replays such a record. A snapshot or an
  image carries it, and a run with another KV type refuses either by name.
- **What it equals:** the training forward's f32 cache (`--train-kv-f32`). Rollouts a
  `--kv f32 -b 1` server samples score bit for bit the same under
  `--train ... --lr 0 --train-kv-f32` (`tests/test_kv_f32.py`).

<a id="cli-kv-ring"></a>
#### `--kv-ring auto|on|off`

A sliding-window layer never attends past its window, so the rows a flat cache keeps for
it beyond the window are written once and never read. The ring gives those layers the
window plus one batch of rows, indexed modulo that count; full-attention layers keep
their `n_ctx` rows. Output is unchanged: the ring holds exactly the rows the flat cache
would have been read from (bit-identical `--score` logprobs and server continuations,
`tests/test_kv_ring.py`, on the CPU, CUDA and Metal paths).

**What it costs.** Rewind and the prefix cache resume only from what the ring still holds
([the rule](docs/kv-ring.md)): a shared-prefix hit is lost when the cached prompt runs
past the shared part by more than one batch (`-b`) plus one token, which the flat cache
would have served. A re-rendered last turn, a short user message after a shared system
prompt, an exact repeat and a conversation that extends the cached prompt still hit. A
saved prefix cache, an exported named context or a session image takes only a ring with no
gap below its span. Metal's multi-sequence decode microbatch runs ring members one at a
time.

**`auto`** (the default) turns the ring on when the weights and every slot's flat cache
would not fit what the model is placed in: the device's offload budget on a discrete GPU
(the loader's own arithmetic), the working-set limit on unified memory, available RAM on
the CPU, capped by `--reserve-ram`'s share. That is when the flat cache pushes layers off
the device or the host into paging, and the ring is what lets the context fit. Otherwise
it stays off, because it would buy nothing and cost those hits. `-v` prints the decision
with its figures, for example `kv ring  off (auto: weights 2512 MB + flat cache 805 MB
fit the GPU working set 5727 MB; --kv-ring on forces it)`. `on` and `off` force it, and
`RUNNER_KV_RING` (`1`/`on`, `0`/`off`, `auto`) overrides the flag. When a forced ring cannot
form because `window + batch >= n_ctx`, the load keeps the flat cache and says so once per
model file and configuration on stderr (and on `-v`'s `kv ring` line). Models without
sliding layers ignore it.

<a id="cli-draft"></a>
#### `--draft PATH`

Same-vocabulary draft GGUF — or on Metal a `DFlash2DraftModel` checkpoint directory (or
its `model.safetensors`, paired with `config.json`) — for speculative decoding in
one-shot, chat, or single-model serve mode. On Metal, a `DFlash2DraftModel` checkpoint
captures the target's post-residual hidden states at its configured tap layers into a
modulo-2048 device ring, runs a parallel block-diffusion draft forward and top-16
pairwise selector in one command buffer, and verifies proposals through the target's
exact single-step-equivalent Metal batch verifier (including Inkling 2 `O(1)` KV/conv
journal rollback and Qwen4 per-row DeltaNet + PLE checkpoints), defaulting to `--draft-k 5`
on Qwen4 and `3` on Inkling 2 and wide dense targets (clamped to `block_size - 1`, and `7`
on Inkling 2). Family vocabulary padding differences within tolerance (`512` for GGUF
drafts, `2048` for `DFlash2DraftModel`, proposing over the smaller shared vocabulary) are
admitted; a draft is refused at load on an incompatible vocabulary or hidden-width mismatch,
on an ineligible target device graph, on a partial CUDA split
that puts a recurrent layer on the device (the verify walk's rollback checkpoints the
host fold), or out of memory, and is dropped in swap mode; the run continues without it.
The output is the plain path's on every backend, bit for bit: the draft only proposes,
and each row of the target's verify round is computed as a single decode step at that
position computes it (on the CPU the step's own dot per column, on Metal the multi-row
exact decode-equivalent batch verifier where eligible or the decode step row by row
elsewhere, on CUDA the decode kernels' multi-row twins, up to 16 rows a pass),
as is the re-fold after a recurrent model rolls a round back. `test-spec-identity` (in
`make test`) and `make test-cuda-spec-identity` hold every row of rounds 2 to 16 rows
wide byte-identical to single steps on dense, mixture-of-experts and recurrent fixtures.
Until 2026-10-21 a CUDA round ran the batched prompt kernels, a Metal round other kernels
from its second row, and a CPU round of 8 or more rows the batched f32 tile, so drafted
output could differ from plain decoding at near-ties (4 of 12 runs on the
mixture-of-experts pairs of a datacenter MIG slice). Measure before relying on the speed:
on Apple Silicon a verify row costs about a decode step, because the dequant ALU that
hides under the bandwidth floor at batch 1 becomes the critical path with columns added,
and a large dense target with a small draft decoded slower speculative than plain
despite a good acceptance rate (docs/metal-decode-dispatch-budget-2026-09-01.md); on the
CPU a wide round costs its per-column dots; on an RTX 3070 it pays where most of a
window is accepted and costs where little is: `--draft lookup` on an input-grounded
prompt decodes Qwen3-4B at 143 tok/s against 103 plain and Qwen2.5-7B at 84 against 71,
but where about one token a round is accepted Qwen3-4B runs at 102 against 106; a
Qwen2.5-7B target with a 1.5B draft model runs at 65 against 71, and the Qwen3.5-4B MTP
head at 61 against 94. A mixture-of-experts target pays most for a round, which runs
every row through the per-token expert path: on the datacenter MIG slice
Qwen3-30B-A3B with Qwen3-0.6B as the draft decodes at 64 to 108 tok/s against 117 to 119
plain on three prompts, while Qwen2.5-7B with a 0.5B draft gains (89 against 76 where
most of a window is accepted). The same holds for `--draft mtp` and `--draft lookup`. In serve mode `GET
/v1/capabilities` reports whether the draft is actually `active`, so a harness never
measures the fallback as speculative decoding.

#### Grammar fast-forward: `RUNNER_GRAMMAR_FF`

`RUNNER_GRAMMAR_FF=1` or `on` proposes tokens from byte runs pinned by an active
JSON or JSON-Schema constraint. It is **identity-class**: these are drafts,
not unconditional output. Every token is sampled from the constrained target's
logits through the exact speculative verification route described above, so
both token IDs and output bytes match plain constrained decoding, including
seeded sampling. Unconstrained prose never engages this path; logprob and
choice-logprob capture exclude it. Other values, including `0`, leave it off.

It remains opt-in. On an Apple M1, SmolLM2-135M-Instruct Q8_0, three alternating
pairs per case, a two-field object read 1.097x plain throughput on CPU and 0.936x
on Metal, while a pinned-string schema read 0.557x and 0.316x. A pinned byte run
can have several tokenizations: rejected proposals still pay for target rows.
The CPU gains on one schema do not establish a default for the model, and the
Metal verifier runs rows as solo decode steps. [Class audit and per-run
evidence](docs/compat-reports/r3.39.5-grammar-ff-2026-11-09/README.md).

<a id="cli-mtp"></a>
#### `--draft mtp`

Draft from the model's own NextN/MTP predictor block instead of a second model.
Single-model serving preserves the head and draft width after `/unload`, `keep_alive:
0`, and TTL expiry. The export must declare exactly one block
(`<arch>.nextn_predict_layers = 1`, as the MTP-preserved Qwen3.5/3.6 GGUFs do); the head
runs on the CPU or with the whole trunk on CUDA or Metal for supported
dense-attention and Gated DeltaNet backbones. A partial CUDA split is refused.
On the Qwen4 Metal route, the host coordinates the head and Metal can compute
its projections and attention. Check the `mtp-head:` summary for work on each
device and failed runs. The head proposes tokens and the target verifies them.
Each verify row is a single decode step's bits
(see [`--draft`](#cli-draft)). Measured 2026-09-02 on Qwen3.5-4B Q8_0 (32
threads, AVX-512): 1.17x decode on code and parity on prose at `--draft-k 1` on
the default f32 route, acceptance 75-94% for the first draft; wider windows lose
on this hybrid model because every divergent round
re-folds its recurrent state, and a 4-core AVX2 desktop is compute-bound in the dot
itself and decodes SLOWER with `--draft mtp` at every width. Numbers, the profile, and the two
walk fixes it took are in `docs/performance.md`. With every layer on a CUDA device
`--draft mtp` is slower than plain decoding on Qwen3.5 too: on an RTX 3070 (Qwen3.5-4B
Q4_K_M, 256 greedy tokens, three prompts, 2026-10-21) plain decode runs at 94 tok/s
and `--draft mtp` at 61 to 84 while accepting 2.8 to 3.7 tokens a round: a verify
round costs more than the plain steps of the tokens it accepts. The text is the
plain path's either way.

<a id="cli-draft-lookup"></a>
#### `--draft lookup`

The fourth draft source, and the only one that needs no weights and no draft forward:
prompt lookup. Each round the last n context tokens (prompt plus everything generated so
far, n from 5 down to 3, longest match first) are searched for in the context itself,
and the tokens that followed their most recent earlier occurrence are proposed, up to
`--draft-k`; no match proposes nothing, so that round is plain decoding plus one integer
search. Good for input-grounded output: repeating or quoting a document, summaries that
reuse the source's wording, small code edits, tool results echoed back. The output is
the plain path's on every backend, greedy and seeded alike, because the target's verify
walk decides every token from rows that are single decode steps' bits (see
[`--draft`](#cli-draft); pinned in `make test` on three prompt shapes; the search
itself is pinned against hand-computed proposals). One draft source per run: combining
it with `--draft` or `--draft mtp` is refused at startup rather than silently ignored; grammar
fast-forward still composes, as it does with the others. In serve mode a request may
add `draft_hints`, up to 16 strings the caller expects the model to restate (a file
about to be quoted, a tool result): they are searched when the context has no match and
verified the same way, so they change speed and never the output
([docs/context-drafts.md](docs/context-drafts.md)). On CUDA with every layer on the
device, a request with hints takes the lookup without `--draft lookup`
([defaults](#draft-defaults)); elsewhere it needs the flag and is refused without it. Works in one-shot, chat and
single-model serve mode (`draft.source` is `lookup` in `GET /v1/capabilities`; ignored
in swap mode with a `reason`), on every path the verify walk runs on (CPU, and the same
GPU cases `--draft` accepts). Measured 2026-09-04 on an Apple M1 CPU: 1.47x on a verbatim
repeat at 98% acceptance and parity elsewhere on SmolLM2-135M Q8_0, and a LOSS on every
row but the repeat on the compute-bound TinyLlama-1.1B Q2_K (0.84-0.93x), because a
rejected draft is a wasted verify column; the literature's 2-4x needs a bandwidth-bound
decode, which a resident 3B-8B Q8_0 would be and the 8 GB box could not hold that day.
The tables, the negative rows included, are in
[docs/context-drafts.md](docs/context-drafts.md).

<a id="draft-defaults"></a>
#### Draft defaults per workload

On CUDA with every layer on the device, a server request with `draft_hints`
takes `lookup` at width 7 if the operator leaves the source unspecified. The
measured speed was 2.86x plain decoding on an in-context edit. The lookup
belongs to that request. The next request without hints decodes plain, and
`GET /v1/capabilities` advertises `draft.default.draft_hints: "lookup"`.

For one-shot CLI runs, select a source with `--draft`, including for `--json`
and `--json-schema`. `--draft off` disables the server's hinted lookup default.
The route line (`RUNNER_DEBUG_ROUTE=1`) marks a defaulted lookup
`draft=lookup:default`. A record names the source it ran, with `"default": true`
when a workload default chose it. `--verify` binds and checks that recorded
source, including MTP in older records. See the [speed defaults](docs/speed-defaults.md)
and the [measurements](docs/compat-reports/r3.3.7-draft-width-defaults-2026-11-03/README.md).

<a id="cli-draft-required"></a>
#### `--draft-required`

Fail the run instead of decoding plain when `--draft` is refused. The drop is deliberate
and stays the default, but in local one-shot and interactive modes it is announced only
on stderr beside a zero exit, so automation that collects stdout and checks the return
code can record an unaccelerated run as speculative decoding. This flag closes that hole
for benchmarks and scripted chat; it needs `--draft`, and it is refused in serve mode
rather than accepted with no effect, because `GET /v1/capabilities` already reports
whether the draft is `active` there.

### Conversion, diagnostics, and integration

| Option | Purpose |
|---|---|
| `--rewrite OUT` | The one tensor-rewrite pass: write a rewritten model to `OUT` and exit, with a provenance record beside it. Without a trigger it is a requantization (see `--quant`); `--merge-lora` and `--context-surgery` are its triggers, one per pass. Each kind of pass keeps its own record (`OUT.quant.json`, `OUT.merge.json`, `OUT.context.json`), so a lineage walk reads the same records it always read. Plain rewrites and kept rows in pruned rank-3 expert banks quantize on `-t N` threads (every CPU when `-t` is omitted). The writer preserves row order and produces identical GGUF bytes at every thread count. Applying merge deltas uses one thread. |
| `--quant q8_0\|q4_0\|q5_1\|q3_k\|q4_k\|q5_k\|q6_k\|iq3_xxs\|iq4_xs\|iq4_nl\|mxfp4\|nvfp4\|f16\|bf16\|keep` | Requantization target (`mxfp4`: OCP microscaling FP4, one power-of-two scale per 32 values, ggml's reference format and rounding, so gpt-oss's expert format can be written as well as read; `nvfp4`: two-level NVIDIA FP4 with 16-element UE4M3 sub-block scales covering all 127 finite codes `0x00..0x7E` and synthesized F32 `.scale` companions per expert on `inkling2_loop` stacks or per tensor otherwise, declined on `inkling2_loop` dense tensors; `iq3_xxs`, `iq4_xs`, `q5_1`, `q5_k` and `iq4_nl` port ggml's algorithms with or without an importance matrix, checked against pinned ggml on fixed inputs; Runner keeps its own evaluation order, so at a float32 near tie in the K-quant scale search it can keep a different candidate than llama.cpp); default `q4_0`, or keep per-tensor types when pruning, removing or merging alone. Requires `--rewrite`; without it the flag is refused rather than ignored. |
| `--type-plan PLAN.json` | Apply a per-tensor rewrite plan: a `match` rule is a substring, a `name` rule an exact name; the first rule that applies wins. `--type-plan-show` lists what each tensor would get, writing nothing. [Details](#cli-type-plan). |
| `--type-plan-strict` | With `--type-plan`: fail before writing anything when a rule would be declined (block width, never-grow) or fall back to a 32-block type, instead of reporting it and building the file. Off by default. |
| `--imatrix FILE` | With `--rewrite`: an importance matrix, in llama.cpp's GGUF or legacy `.dat` imatrix format, so a published one serves as it is. It weights rounding for `q3_k`, `q4_0`, `q4_k`, `q5_k`, `q6_k`, `q5_1`, `iq3_xxs`, `iq4_xs` and `iq4_nl` toward the input columns a calibration text drives hardest, using ggml's type-specific weighted quantizers. Q6_K uses raw importance weights; the other types shape them by their row or block variance. The added writers agree with pinned ggml on the [real slice and boundary fixtures](tests/fixtures/quant-golden/README.md), a check of the ports rather than a promise of identical bytes on every input. Other output types are written as without it, a matrix the calibration never reached (an expert no token was routed to) is written unweighted, and an entry whose size does not fit its tensor fails the rewrite. The summary line counts what it shaped; the `.quant.json` record names the file by sha256. Without it every writer emits the reference bytes it always has. |
| `--quant-error OUT.jsonl` | Write no model: for every tensor a rewrite would quantize and every `--quant` type (a comma list, e.g. `q4_0,q3_k`), one JSON line with the type's bytes and the squared round-trip error the rewrite's own writer leaves, summed over rows and weighted per input column by `--imatrix` when given (1 without one), so it reads as the expected squared output perturbation the type adds to that matrix. A type whose block cannot describe the row is costed as the 32-block type the rewrite writes in its place (the width fallback, `q4_k` to `q5_0`), with `"written_as"` naming it, so a plan built from the report predicts the file; a type with no fallback reads `null`. `scripts/type-plan-by-sensitivity.py` turns the report into a `--type-plan` that demotes whole blocks (or single tensors) to a lower type in order of the error they add per byte they save. The ranking is a proxy: measure the plan's file against the reference before trusting it. A tensor's rows are costed on `-t N` threads (every CPU when `-t` is not given), and the report's bytes do not depend on the count; progress is printed every 15 seconds. |
| `--merge-lora` | Trigger: `--rewrite OUT` folds `--lora` into the base weights and writes a standalone GGUF. Quantized merges round the delta; a merge that keeps under 50% of it is refused. [Details](#cli-merge-lora). |
| `--merge-allow-erased` | With `--merge-lora`: write the merge even when the output grid rounded the delta away. [Details](#cli-merge-lora). |
| `--context-surgery` | Trigger: `--rewrite OUT` compiles `-c TARGET --rope yarn=FACTOR` into a native-YaRN GGUF and writes `OUT.context.json` provenance. The target must equal original context × factor and extend both source values. Every tensor payload is independently reparsed and byte-compared before success; precision does not change. |
| `--prune-experts FILE` | Apply a per-layer MoE expert keep-list while rewriting. Requires `--rewrite`. |
| `--remove-sublayer attn:N[,mlp:M,...]` | Physically drop block N's attention (or block M's dense FFN) tensors while rewriting, declaring the absence with a `0` in the per-block `attention.head_count` / `head_count_kv` (or `feed_forward_length`) array, llama.cpp's own convention. The pre-norm stays. The runner omits the branch and reserves no KV rows for it, on the CPU, CUDA and Metal; a removed FFN must be a dense one. Requires `--rewrite`. See [Sublayer removal](#sublayer-removal). |
| `--lora FILE`, `--lora-scale F` | Serve a LoRA adapter with the frozen base; supports CPU, CUDA and Metal, with explicit architecture restrictions. [Details](#cli-lora). |
| `--adapter NAME=PATH` | With `--serve`: load an adapter once and select it per request as `"model": "<model>:NAME"`. [Details](#cli-adapter). |
| `--record PATH` | With `-p`: record the run's hashes, settings, tokens, output bytes and chain hash to the file `PATH` for replay ([details](#cli-transcript)). With `--serve`: `PATH` is a directory, and every finished generation on the chat, completions, Responses and Messages surfaces writes the same record into it as `receipt-<sequence>.json`, so `-m MODEL --verify FILE` replays it; chained in write order (each record's `chain.prev` is the previous one's hash, continued across restarts from the newest record, and a newest record that does not parse refuses the start rather than beginning a second chain), signed with `--sign-key` when given, and with a `serve` object naming the surface, the request id, how the prompt's KV was obtained (`prompt_reuse`, `cached_tokens`), whether the prompt left the turn inside the model's reasoning block (`reasoning_open`), `cut` when the server cut the turn from outside the model (`cancelled`, `timeout` or `shutdown`: `--verify` then replays the recorded tokens and no further), and what shaped the output beyond the sampler (`shaped_by`: `json_schema`, `json_mode`, `tools`, `stop`, `reasoning_budget`, `loop_guard`, ...; `constraints` gives each with what identifies it, `tool_calls` the calls the turn delivered, buffered or streamed, and `tool_results` the tool results the request carried, each as the tool's text and its JSON parse). A turn shaped only by a JSON schema, JSON mode, `ignore_eos`, stop sequences, a reasoning budget, the loop guard or a tool grammar replays (the first three under the same flag: `--json FILE` matched by digest, `--json`, `--ignore-eos`; the rest from the record); `--verify` refuses any other shaping as `UNVERIFIABLE` rather than replay it without what shaped it. A tool turn parsed from the model's native syntax without a grammar is not a constraint: its tokens are the sampler's. Each response's `runner_telemetry.receipt` names its `file` and `chain_hash`. The model and binary digests come from the load-time provenance, so the first receipt waits for the background model digest. Receipts hold the prompt and the output and never leave the directory. Replay prefills the prompt in one batch. A record whose prompt was prefilled cold in one batch replays exactly; one whose prefix KV was reused (a cached prefix, or an earlier turn's decoded rows) replayed VERIFIED at T1 on the test fixtures, but CPU prefill is not batch-invariant on every host (measured 2026-10-01 on arm64, granite-4.1-3b Q8_0: 92% of batched prefill dots differ in the last bits from the same dot decoded alone), so such a record can report `DIVERGED` at a near-tie. A reused prefix is bit-identical only when the chunk geometry matches, on any backend (the prefix-reuse note under [Endpoints](#endpoints)). `serve.prompt_reuse` says which kind a record is. |
| `--record-keep N` | With `--serve --record DIR`: keep the newest N receipts (default all). |
| `--record-prev FILE` | With `--record`: link the new record to FILE (FILE's chain hash becomes this record's `chain.prev`; a chain head carries 64 zeros). With `--verify`: check that link, `UNVERIFIABLE` on a break. |
| `--verify FILE` | Replay a record against `-m` and report `VERIFIED` (exit 0), `DIVERGED` at a token or output byte (exit 2), or `UNVERIFIABLE` for an invalid record, an artifact mismatch, or output shaped by a constraint the replay would not reproduce (exit 3; `--json`, `--json FILE` and `--ignore-eos` must match the record's `constraints`). Without `-m`, a v2 record's model is the file its `model.name` names in the working directory; either way its sha256 must match the record's before the replay, or the verdict is `UNVERIFIABLE` naming both. The route the record ran (`profile.route`) must be the replay's on the same backend (`UNVERIFIABLE` naming both routes otherwise: replay with the `RUNNER_*` switches the record ran with); on another backend the replay is a token replay and the route is reported, not required. The verdict's `route` is `matched`, `other backend`, or `not recorded` for a record older than the field. The recorded replay settings override conflicting CLI values. See [the exact determinism scope](docs/determinism-scope.md). |
| `--require-signed` | With `--verify`: an unsigned record is `UNVERIFIABLE`. Signature, trust and link checks all run before the model is loaded for the replay. |
| `--trust-key K` | The public key a record, bundle, pack, lineage, evaluation or snapshot manifest must be signed by: its hex bytes, `sha256:` plus the hex SHA-256 of those bytes (an ML-DSA-44 key is 2624 hex characters; its digest fits a policy file), or a file holding either (`runner attest keygen`'s output as written). With `--verify`: unsigned, or signed by any other key, is `UNVERIFIABLE`; the verdict JSON carries `signed`, `public_key` and `prev` either way. |
| `--sign-key FILE` | With `--rewrite` or `runner train`: sign the step's provenance record in place. With `--record`: sign the receipt with the key in FILE. The signature object is appended inside the record after the chain and covers every byte before its own `,"signature"` key, chain hash included, so any Ed25519 (or ML-DSA-44) library verifies it from the file bytes and the embedded public key alone. |
| `--require-eval KIND` | Refuse to load `-m` unless it carries a passing evaluation of KIND (`fidelity`, written by `scripts/eval-record.py`) made for this very file, signed by `--trust-key` when one is given. Hashes the model at load. [Details](#evaluation-records). |
| `--model-sig FILE` | Verify an OpenSSF Model Signing bundle against the model and supplied public key. [Details](#cli-model-sig). |
| `--lora-sig FILE` | The OMS bundle for the `--lora` adapter (default `<adapter>.sig`), verified with `--model-pubkey`; `--require-signed-model` requires it. [Details](#cli-model-sig). |
| `--model-pubkey FILE` | The PEM `PUBLIC KEY` (EC, P-256/384/521) an OMS bundle must verify with. Given without `--model-sig`, it turns an auto-detected `<model>.sig` into a gate. |
| `--require-signed-model` | Refuse to load `-m` unless an OMS bundle is present and verifies with `--model-pubkey`. The policy applies to named registry entries, every serving slot, and reloads after unload or TTL expiry. Registry refusals return HTTP 409 with `model_signature_refused`; the server stays available. Without `--model-sig`, each load discovers that model's own `.sig` sidecar. |
| `--kv-snapshots DIR` | With `--serve`: let named contexts be written to DIR as signed KV snapshots and loaded back by a later server, so an agent's memory outlives the process and a run can prove which memory it started from. Opt-in; nothing is read from DIR unless a request names it. With `--trust-key` (the public key, or `sha256:` of its bytes), or else with `--sign-key`, a snapshot loads only when its manifest is signed by that key (409 `snapshot_untrusted` otherwise); with neither there is no anchor, a manifest is held only to the key it names, and the response's `signed_by` says who that was. See `POST /v1/runner/contexts/{id}/snapshot`. |
| `--kv-snapshots-auto TOKENS[:MB]` | With `--kv-snapshots`: keep an agent's preamble across processes without the client asking. A chat, Responses or Messages request whose leading system message, with its tools, renders to TOKENS tokens or more has that preamble written as a snapshot after the request has prefilled it cold (`pre-` and 32 hex digits of the sha256 over the model key, salted since R3.60 so that a snapshot of the earlier prompt arithmetic is not found, and the token ids), and a later process loads it when a request starts with the same tokens: the turn then reports `prompt_reuse` `preamble_snapshot`, names the snapshot under `context` in its telemetry and in its receipt, and prefills only what follows the preamble. A snapshot whose bytes or record do not check out is removed and written again; one that is only untrusted under `--trust-key` is refused and left in place. `--trust-key` and `--sign-key` hold these files as they hold named snapshots. They are trimmed toward MB megabytes after each write (8192 unless given), the least recently written first; the newest is kept even when it alone is larger, and a file that cannot be deleted stays and stays counted; named snapshots are never removed, and a name of that shape is refused to `POST /v1/runner/contexts/{id}/snapshot`. On a LongRoPE model a preamble is written only when its rows are on the factor set its own length takes. The snapshot is written from the slot's own rows and loaded back into them, so the prefix cache's budget does not limit it. The write happens after the response and holds the slot for its length (about 6 s for 1.2 GB). Attention-only models without a KV ring; the boundary must be one the template renders the same with and without the turns after it, or nothing is kept. Where nothing can be kept, the first request that opens with a system message says so on the server's log, once: `no preamble snapshot is kept for this model` (recurrent layers) or `no preamble snapshot is kept under the chat template NAME` (the Mistral and Llama 2 templates, which write the system message into the first user turn; or, with `with this tokenizer`, a vocabulary that joins the system message's last bytes and the next message's first into one token). Phi-3 and Phi-4 keep theirs. Whether it pays depends on the machine: loading reads, checks and copies the whole snapshot, so on a GPU that prefills the preamble faster than that the first request is no quicker (Phi-3.5-mini, 3,650 tokens, 1.44 GB, on a 24 GB CUDA device: 2.73 s with the snapshot, 2.31 s cold), while on an Apple M1 a 6,005-token preamble answers in 8.2 s where it took 87.4 s. |
| `--sessions DIR` | With `--serve`: session images over HTTP, `POST /v1/runner/sessions` (with `suspend_after`) and `POST /v1/runner/sessions/{id}/resume` (with `fork_seed` to fork), `GET` and `DELETE /v1/runner/sessions/{id}`; the images are the CLI's and live in `DIR`. [Details](#cli-session-images). |
| `--session-out FILE`, `--suspend-after N`, `--resume FILE`, `--fork-seed N` | Suspend a `-p` generation to one file and resume it later, exactly, or fork it under a new seed. The resumed continuation and its image are byte-identical to what the uninterrupted run makes. CPU only, the solo step loop (no `--draft`, no `--watermark`), a finite `-n`; an image is never overwritten. [Details](#cli-session-images). |
| `--watermark KEY` | Mark sampled output with a tournament-sampling watermark (SynthID-Text's construction) under the key in KEY: every sampled token on the `-p` path and every sampled turn in `--serve`. Off by default; greedy decoding (`--temp 0`) is never changed; averaged over keys the output distribution is unchanged. Transcripts and receipts record the key's id (`watermark`), responses report it in `runner_telemetry.watermark`, and `--verify` replays a marked record only with its key. `runner attest watermark-keygen` writes a key and `runner attest detect` scores a record or text against it. [Details](#cli-watermark). |

<a id="cli-info"></a>
#### `--info KIND`

The questions answered without generating. `caps` prints machine, backend, quant,
architecture, placement, and sampling capabilities as JSON and needs no model.
`cpu_cores`, `ram_bytes` and `ram_available_bytes` are what this process may use;
inside a container that is the host narrowed by its cgroup limits, and `host`
carries the machine's own three numbers while `limits` names the source (`cgroup2`,
`cgroup1` or `none`), the CPU quota and the memory limit (`null` when there is
none). On Windows `code_page` gives the process's ANSI code page (`ansi`; 65001 is
UTF-8) and whether the executable carries the UTF-8 manifest (`utf8_manifest`); it
is `null` elsewhere.

`tools` loads `-m` and prints the model's tool-call protocol, chat template and
sampling preset as JSON (`{"tool_family":…,"native_tool_protocol":…,"template":…,
"sampling_preset":…}`). No manifest required.

`adapter` loads `-m` and prints as JSON whether a LoRA adapter can be served on this
model and whether one can be trained on it, each with the sentence the real
operation would refuse with, plus which GPU backend of this build carries adapter
kernels. Inference, adapter serving and training are three admission lists; this
reads the last two without running either.

`doctor` loads `-m`, runs one short probe and prints a diagnostic report as JSON:
version, where the layers actually ran, the template and sampler in effect, memory,
timings, and findings with a next step each. Exit 2 when a finding is `broken`.
Memory and threads are what the process may use; inside a container an `info`
finding, `container_limits`, gives its CPU and RAM beside the host's (`container
limits apply: 26 of 128 CPUs, 80.0 GiB of 249.6 GiB RAM`) and does not change the
verdict. A BPE file whose pre-tokenizer name (`tokenizer.ggml.pre`) has no split
rule in this build is a `degraded` finding, `tokenizer_pre_unknown`: it loads with
the GPT-2 split, which may not be the publisher's. The report holds no prompt or
reply text unless `--doctor-include-text` is given; read it before sharing.

`fit` estimates whether `-m` fits this machine and exits: RAM, and on a discrete GPU
how many layers the offload budget holds for each KV format. It reads only the
header, so a partial download answers the question. Honours `--gpu off`, `--gpu N`,
`--reserve vram=P` and `--parallel N`. Inside a container the available RAM is what
its cgroup memory limit leaves, not the host's.

<a id="cli-recommend"></a>
`recommend` (`runner recommend`) lists the model files of
[the support list](docs/model-support.md) that fit this machine, largest resident
weights first, and makes no network request. A candidate is a listed text model in one
`.gguf` file, no larger than the RAM. It fits when its
resident weights are within a share of the RAM, half by default (`--ram-share F`).
Resident means the whole file, or, for a file whose per-layer token table is read by
row (Gemma E-series), the hot set `--info fit` reports. The rule is the one the Dojo
model picker applies, so the two give the same list. Each entry gives:

- the resident size and the file's id;
- the `-hf REPO:STEM` spelling to run it;
- the fidelity line: `measured`, with the first sentence of its numerical anchor; or
  `unmeasured`, with why;
- the link to its entry in docs/model-support.md.

```
$ runner recommend --memory 8
recommend: 24 listed files are no larger than 8.00 GiB, the --memory figure; 16 keep their resident weights within 4.00 GiB, 0.5 of 8.00 GiB. Largest first:
  3.99 GiB  qwen3-4b-runner-tooluse-merged-q8_0  -hf Joakimpalm-Zen/Qwen3-4B-Runner-ToolUse-Q4_K_M:merged-Q8_0
      measured: Family: Qwen3-4B bf16 against Qwen's float32 reference, 100% margin-qualified top-1 (...)
      docs/model-support.md#qwen3-4b-runner-tooluse-merged-q8_0
  3.40 GiB  ministral-3-3b-instruct-2512-q8_0  -hf mistralai/Ministral-3-3B-Instruct-2512-GGUF:Ministral-3-3B-Instruct-2512-Q8_0
      measured: Both files against Mistral AI's BF16 weights computed in float32 on the CPU (...)
      docs/model-support.md#ministral-3-3b-instruct-2512-q8_0
  2.97 GiB  nemotron-3.5-bolt-e4b-q4_k_m  hot set (5.76 GiB file)  -hf nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB:Nemotron-3.5-Bolt-E4B-Q4_K_M
      unmeasured: a publisher float32 comparison is feasible and owed
      docs/model-support.md#nemotron-3.5-bolt-e4b-q4_k_m
  ...
```

The list comes from the roster this binary was built with. `--roster FILE` reads
another copy, such as a newer `docs/model-tiers.json`. `--memory GIB` plans for
another machine. Context and KV cache are not chosen here: they depend on the file's
header, and `runner --fit FILE -c N` answers them per context.

<a id="cli-type-plan"></a>
#### `--type-plan PLAN.json`

Per-tensor rewrite plan. A rule is `{"match": S, "type": T}`, which applies to every tensor
whose name holds S, or `{"name": N, "type": T}`, which applies to the one tensor named N.
The first rule that applies wins, whichever kind it is. A `match` is a substring:
`{"match":"output.weight"}` also takes every `blk.N.attn_output.weight`; to take the head
alone, write `{"name":"output.weight"}`. A rule with both keys or neither is refused, and a
key a rule does not read is named in a warning. Each run warns, and `--type-plan-strict`
refuses:
- when a `match` is the whole role of a tensor (its name after `blk.N.`) yet also takes
  tensors of another role;
- when a `name` names no tensor in the file.

A `match` that takes nothing is only warned about, so a generic plan still works under
`--type-plan-strict` on a smaller file.

`-m FILE --type-plan PLAN.json --type-plan-show` writes nothing. It prints a JSON line per
tensor: the rule that applied, the type asked, the type the rewrite would write, and why.
That decision is the rewrite's own, fallbacks and declines included. It then prints a line
per rule with the tensors it took and its warning, and one for the default. It exits 0, or
under `--type-plan-strict` as the real run would.

Types are `keep`, `q8_0`, `q4_0`,
`q5_1`, `q3_k`, `q4_k`, `q5_k`, `q6_k`, `iq3_xxs`, `iq4_nl`, `mxfp4`, `nvfp4`, `f16`, and `bf16`. Example:
`{"default":"keep","rules":[{"match":"_exps.weight","type":"q3_k"}]}`. Requires
`--rewrite`. A rule whose type's block does not divide the row width is honoured in the
32-block fallback type (reported BY NAME with the type asked for and the type written);
a rule that would not make the tensor smaller leaves that tensor at its source type and
is reported the same way, so the built file can differ from the plan as written.
`scripts/type-plan-size.py` predicts the exact size and per-type histogram, including
fallbacks and declines, before you build. For example, use
`{"name":"output.weight","type":"q5_k"}` to select just the output head.
The estimate includes generated NVFP4 scale tensors and respects the
precision floor for NemoChonk indexer weights.

<a id="cli-merge-lora"></a>
#### `--rewrite OUT --merge-lora`

Fold `--lora` into the base weights and write a standalone GGUF that runs in any GGUF
runtime: `W' = W + (alpha/r)·B·A` per adapted projection, each tensor requantized to its
own type (or `--quant T`), untouched tensors copied byte-verbatim, `OUT.merge.json`
provenance (base/adapter/merged sha256s) written beside it. Both text models (`-m model.gguf`,
folding `blk.*` tensors) and multimodal vision projectors (`-m mmproj.gguf` with
`general.architecture = "clip"`, folding `v.blk.*` and `mm.*` tensors) are supported:
a joint text + vision adapter GGUF automatically filters to the target file's domain so
the same `adapter.gguf` can be merged into `model.gguf` and `mmproj.gguf` in two passes.
Deterministic: same inputs,
byte-identical merged file. Merging into a quantized type rounds the delta through that
type's grid - the merged artifact's fidelity is a measurement, not a given; `base +
--lora` remains the exact form.

Runner takes that measurement on every merge. Each adapted row is also written from the
base alone at the same type, and the two are compared: `delta_retained` is the
projection of (merged - base alone) onto the intended delta (1 = all of it kept, 0 =
rounded away), and `bytes_changed` counts the adapted bytes that differ. Both are
printed and recorded under `survival` in `OUT.merge.json`. A merge that keeps under 50%
of the delta is refused, the destination left untouched: merged back onto the 4-bit
grid its base already sits on, the study's adapter kept 1.8% of its delta (8.9% at 8x
scale), and the file scored like the base; into Q8_0 it kept 99.5%. The same holds on any
grid: a 20-step adapter on Qwen3-0.6B Q8_0, merged back into Q8_0, kept 18.2%, and into
F16 all of it ([lineage walkthrough](docs/lineage-walkthrough.md)). Merge into a wider
type, serve `base + --lora`, or pass `--merge-allow-erased` to write it anyway (the
record then shows `"min_retained": null`). A merge onto a different 4-bit grid (a
Q4_K_M base into `--quant q4_0`) keeps the delta on average, because the base weights
no longer sit on that grid's steps; its effect on behaviour is not measured.

<a id="cli-lora"></a>
#### `--lora FILE`, `--lora-scale F`

Load one or more LoRA adapter GGUFs (repeatable up to 8 stacked adapters on inference/serve routes, applied sequentially in CLI order; positional `--lora-scale F` pairs per `--lora` or broadcasts a single scale across the stack) beside the frozen quantized base (llama.cpp adapter naming:
`blk.N.<proj>.weight.lora_a/_b`, plus `v.blk.N.<proj>.weight.lora_a/_b` and
`mm.<proj>.weight.lora_a/_b` for multimodal Vision LoRA when `--mmproj` is loaded, +
`adapter.lora.alpha`; F32, F16 or BF16 tensors - F16
is what llama.cpp's `convert_lora_to_gguf` emits, and a community adapter in that format
loads and serves, measured). When `--mmproj` is active, any vision LoRA tensors in the
adapter are applied across CPU, CUDA (resident or `<40 MiB` streamed), and Apple Silicon
Metal 4 / Metal 3; when `--mmproj` is not loaded, an adapter carrying `v.blk.*` or `mm.*`
vision tensors is refused by name rather than silently ignoring half the adapter.

**Import row order.** An external adapter must match the base GGUF's
converter order. If the converter permutes the attention q and k output
rows, an adapter trained in torch against unpermuted weights must apply the
same permutation to the output rows of its q and k **LoRA B matrices**
before export; A is unchanged, since `P(BA) = (PB)A`. Use the query-head
count for q and the KV-head count for k. For Xyntetik-Kvist-14B these are
24 and 2 respectively. The
[TD-001 preregistration, Amendment 1 item 3](https://huggingface.co/datasets/Joakimpalm-Zen/Xyntetik-Typed-Decisions-record/blob/main/typed-decisions/prereg/TD-001.md)
records base-weight checks on blocks 0, 3 and 51: cosine similarity against
BF16 weights was about 0.02 before matching the permutation and 0.99998
after it. Runner checks tensor targets, types, ranks and shapes, but does
not infer or repair row order: both orders can load and run. Adapters
trained by Runner itself are already in the base file's order and need no
extra permutation.

Interop runs the other way too: an adapter runner trained
scores identically (1.000 on its held-out eval) when served by stock llama.cpp. Applied
as `y += scale·B(Ax)` on the dense projections (attention q/k/v/output, FFN
gate/up/down), and on a Gated DeltaNet model (`qwen35`, `qwen35moe`, `qwen4exp`, `clef`)
also on each Gated DeltaNet layer's input and output projections (`attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha`, `ssm_out`:
PEFT's `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a` and `out_proj` as llama.cpp's
converter names them; a full-attention layer's `attn_q` spans the query and its output
gate, which share one projection); `--merge-lora` folds the same set. A `qwen35` adapter, which is what the converter writes
from Clef's backbone, serves on a `clef` file. On Metal the device applies
the adapter to all five Gated DeltaNet projections, the combined query and gate
before they split, and the other attention and feed-forward projections. Clef's
decision head reads the adapted hidden rows on the CPU. LFM2 does not support
LoRA adapters.

On CUDA and Metal, an offloaded block applies the delta from adapter weights held in device
memory (36.9 MB at rank 8 on a 1.5B), a partial split lets each half apply its own
blocks, and the CPU-versus-GPU gap with the adapter is no wider than without it (CUDA:
max |Δlogprob| 1.110e-3 against 1.255e-3, Qwen2.5-1.5B Q4_K_M, RTX 3070; Metal: mean
3.0e-4 against 3.1e-4, SmolLM2-135M Q8_0 with a rank-8 adapter on all 210 projections,
Apple M1). On CUDA a decode with an adapter replays its graph as one without does (since
R6.68.25b; before, an adapter turned the graph off): Qwen3-4B Q4_K_M with a rank-8 adapter
decodes at 128 tok/s, against 90 before and 155 without the adapter, with the same greedy
bytes (RTX 5070). On Metal a block with an adapter decodes on the split path, without the fused
front kernel, so decode slows: 117 to 44 tok/s on that 135M (still above the CPU's 37),
and 9.8 to 8.3 tok/s on Llama-3.2-3B Q4_K_M with a rank-16 adapter on Q and V of every
block (the CPU decodes it at 5.7). Prefill barely moves in either case. On Gemma 4 MoE, CPU and Metal
apply adapters to attention and the dense feed-forward branch. On Granite 4.0 H
and Nemotron-H, CPU and Metal also apply adapters to the Mamba-2
projections `ssm_in` and `ssm_out`. Use `--gpu off` on CUDA builds for
these adapters. On LFM2 and LFM2.5 (`lfm2`, `lfm2moe`), CPU and Metal also apply
adapters to each convolution block's `shortconv.in_proj` and `shortconv.out_proj`,
under those names. Per-request adapters (`--adapter`) run directly on the device
on CUDA (`SoloSpec` per-slot binding with decode and verify CUDA graphs), as well
as on Inkling 2 (CUDA and Metal), NemoChonk (`sm_120+` CUDA and Metal), and Qwen4
text exports (Metal); Metal standard transformer routes use `--gpu off`.
Runner rejects mismatched shapes or ranks, unknown targets
and adapters targeting routed experts. A zero adapter is gated byte-identical to the bare base; a real
adapter is gated against the merged-weights reference. The adapter id joins the engine's
model identity, so cached prefixes never cross an adapter boundary. The adapter and
scale apply to every serving slot and every reload after `/unload` or TTL expiry,
including named registry entries; an incompatible or missing adapter refuses that load.
Draft models do not inherit the target adapter.

<a id="cli-adapter"></a>
#### `--adapter NAME=PATH`

Per-request adapters for a served model. Each `--adapter` (repeatable, up to 16)
is parsed once, by the same refusals `--lora` applies, and a request selects one by
naming it after the model: `"model": "base.gguf:NAME"` (or an alias such as
`"runner:NAME"`); a request without a suffix runs the bare base, and `/v1/models`
lists every `<model>:NAME`. The slot's model borrows the adapter for that request
only, so parallel slots serve different adapters side by side. Switching adapters
re-keys the slot's prefix identity and drops the KV the slot holds, so no row
computed under one adapter serves another (the test caught exactly that: a bare
request after an adapted one reused the slot's rows until this reset). Each
response's `runner_telemetry.adapter` names the adapter and its sha256, and
`/v1/runner/provenance` lists the loaded set. CUDA standard transformer routes
(`SoloSpec` per-slot device binding), Inkling 2 (CUDA and Metal), NemoChonk (`sm_120+`
CUDA and Metal), and Qwen4 text exports (Metal) apply per-request `--adapter`
deltas directly on the device (Metal standard transformer routes use `--gpu off`);
one model served by path (not a swap registry), exclusive with `--lora`;
`--lora-scale` applies to every adapter. A routed request answers exactly as a
server started with `--lora` on the same adapter, and the zero adapter exactly as
the bare base (`tests/test_adapter_routing.py`).

<a id="cli-train"></a>
#### `runner train DATA`

AdamW LoRA training in the serving binary (position-batched and threaded under a
byte-exact contract - 4B trains at ~15 s/step on 12 threads of a many-core host; `--train-gpu` puts
every weight product of a step (and a Gated DeltaNet model's recurrence) on an NVIDIA GPU, within rounding of the CPU run (on Metal, supported weight products run on the Apple GPU and the optimizer stays on the CPU) -
Qwen2.5-7B Q4_K_M at 9.4 s/step against 90 s for the CPU trainer on the same 4 threads,
RTX 3070; the optional `RUNNER_TRAIN_GPU=1` CUDA assist (a Metal build says it has no such kernel and trains on the CPU, byte for byte) moves only the backward's
transposed products and keeps the CPU's bytes; the CPU adapter bytes are gated
invariant across thread counts, round widths and the assist): plain-text corpora or
`.jsonl` lines `{"prompt","completion","weight"}`
with the prompt masked from the loss and per-example weights (the policy-gradient hook
`scripts/train-grpo-lite.py` drives). A `.jsonl` line can give token ids instead of text,
`{"prompt_tokens":[...],"completion_tokens":[...],"weight":w}`, used exactly as given (no
BOS added, nothing re-tokenized): the form for training on what a sampler produced, since
decoding sampled ids and tokenizing the text again is not an identity (a byte token that
ends mid-character decodes to U+FFFD). `--logprobs FILE` writes one JSON line per
step, `{"step","example","first","logprobs"}`: the logprob of every target token from
`first` on, under the forward that step trains through, before its update, through the
same normalizer as the server's logprobs, so the two compare bit for bit. `--teacher DIR`
fits each completion position to a teacher's top-k distribution (KL, with the rest of the
vocabulary as one tail bucket) instead of the next token: distillation, for bringing a
quantized file back toward its parent ([guide](docs/lora.md#6-distillation-toward-a-parent-model)), with a
learning-rate schedule, batches, held-out evals, a kill rule and a stop file
when a distillation pipeline's recipe needs them. `--save-every` checkpoints
carry the optimizer state, and `--resume` continues such a run exactly (recording `resumed_at_step` and the starting `resume_optim_sha256`, hashed before step 1). Fresh adapters start as an exact no-op (A seeded,
B zero); checkpoints are adapter GGUFs that `--lora` loads back. `runner train` with `--lora`
continues that adapter: it keeps its rank and alpha, AdamW starts fresh (`--lora` loads
the weights only; `--resume` loads a checkpoint's optimizer state too), and the record names it as `from_adapter`, hashed before the
first step, with `lora_scale`, `no_bos`, `kv_cache` (`"f16"` or `"f32"`), `build.flavor`, `build.commit`, `build.dirty`, `determinism` (`"cpu-t3-exact"`, `"cpu-same-binary"`, or `"gpu-within-tolerance"`) with `determinism_reasons` naming why it is not exact, and what else decided the bytes: `model_overrides` (`--rope-base`, `--rope-scale`, `--yarn-factor`) and `environment` (every `RUNNER_` variable this binary reads, outside a short inert set, and `XR_SSM_CHUNK` / `XR_SSM_SERIAL`; a `RUNNER_` name it does not read is left out, and a replay refuses a record that names one). A dirty or unstamped build, or one such variable, keeps the word at `"cpu-same-binary"`, so `runner attest lineage` walks back through every earlier run. Deterministic by
default: same data + same seed produce a byte-identical adapter file, gated in `make
test`. One example per step, cycled in file order; before the first step `runner train`
warned when the run is likely to memorize (more than three passes over fewer than 200
examples, one completion shared by more than half of them, `--lr` above twice the
default, short completions without an end-of-turn token; see
[Train the GGUF you actually serve](#train-the-gguf-you-actually-serve)).

**Multimodal and Vision LoRA (`--mmproj` + `--vision-lora`).** Passing `--mmproj FILE`
to `runner train vlm.jsonl -m MODEL` enables end-to-end multimodal cross-entropy LoRA
across all five vision families (`inkling2v`, non-deepstack `qwen3vl_merger` with 3D
M-RoPE, `pixtral` 2D RoPE, `muse-glimmer-1.5` pairwise 2D RoPE + bicubic position
embeddings, and `kimi-k3` `MoonViT-V2` + `PatchMergerMLPV2`; projectors declaring deepstack visual residual layers are refused at load).
Each `.jsonl` row may attach `"image": "path.png"` or `"images": [...]` (relative paths
are resolved strictly against the `.jsonl` file's directory, never shadowed by the
caller's launch directory; absolute paths, `file://` URIs, and `data:image/...;base64,...`
strings are also accepted, and if the prompt text omits explicit image markers Runner
prepends one family vision marker per image automatically). `--vision-lora all` (default)
trains text `blk.*`, vision tower `v.blk.*` (`attn_qkv`/`q`/`k`/`v`, `attn_out`,
`ffn_up`/`gate`/`down`), and projector `mm.*` tensors (`mm.patch_merger`, `mm.0`, `mm.1`,
`mm.2`) into one joint `adapter.gguf`; `--vision-lora projector` freezes `v.blk.*` and
adapts text + `mm.*`; `--vision-lora off` freezes the entire vision tower and projector
while still training text LoRA on multimodal contexts (when continuing from `--lora`,
non-targeted vision sites remain frozen at their loaded weights).

Kimi LoRA training runs on CPU with frozen routers and experts. Use `--gpu off`,
omit `--train-gpu` and leave `RUNNER_TRAIN_GPU` unset. For Inkling 2, Qwen4,
NemoChonk and Muse, adding `--train-gpu`
offloads base vision linear forward and backward-input GEMMs (`gpu_vision_linear_fwd`,
`gpu_vision_linear_bwd_x`) to CUDA or Metal across all four families (on Metal, text
backbone products also offload across all four families; on CUDA, dense/Muse text
backbones offload while Inkling 2, Qwen4, and NemoChonk text trunks stay on CPU, recorded
separately under `products.vision`), while keeping LoRA `dA`/`dB` accumulation and AdamW
deterministic on the host (persisting per-site trainability and vision AdamW moments in
`.optim` across `--save-every` / `--resume`). The `.train.json` provenance record records
`mmproj` (`path`, `sha256`), the effective `vision_lora` scope (`"all"`, `"projector"`, or
`"off"`), and `images_sha256` binding the decoded pixel content of all dataset images for
`runner attest replay`.

**Qwen4 LoRA on CPU and Metal.** A checked `qwen4exp` text export can train with
`runner train DATA -m MODEL --gpu off` using next-token cross-entropy.
Adapters attach to the Gated DeltaNet projections and attention Q, K, V and
output projections, including the gate rows interleaved with Q. The base
weights, expert routers, PLE table and sparse attention indexer stay frozen.
The backward uses each row's selected groups and the incomplete tail from
the forward. KV defaults to f16. Use `--kv-f32` with `runner train` or
`--train-kv-f32` with `--train` for f32 KV on the CPU.

On Metal, use `runner train DATA -m MODEL --gpu off --train-gpu`.
`--gpu off` keeps the inference backend off while `--train-gpu` runs the
supported weight products on Metal. A smaller `--gpu-budget` can leave
some weights on the CPU. The training receipt counts both placements.
The CPU handles the recurrence, attention, residual streams and optimizer.
The checkpoint tests resume in both directions between CPU and Metal.

Training uses the main model. Omit `--mtp` and `--mtp-file` even if the
file contains a draft head. Check the same configuration with
`--info adapter --gpu off`. Runner refuses training with a loaded draft
head, full-weight updates, teacher distillation, DPO and CUDA device
training on this family. The CUDA assist `RUNNER_TRAIN_GPU` is unavailable.

`--info fit --gpu off --train-ctx N --lora-rank R` estimates the additional
CPU training workspace, including the four-stream activation tape, PLE and
sparse selection tapes, scratch and optimizer state. Choose a window that
leaves this much RAM once the model and KV are loaded. The training command
checks the estimate against available RAM before the first step.

`--full` (`--train-full`) trains the weights themselves in place of an adapter: every
dense projection (attention q/k/v/o, FFN gate/up/down) of an F32 file gets an f32 master
with AdamW state, and `--out` is a variant, the `-m` file with the trained tensors
replaced and every other byte unchanged. The parent is not touched; the same data and
seed give a byte-identical variant; the record names the base's and the data's sha256,
the trained tensors (`full_weight`) and the `variant`. A quantized `-m` is refused: train
the float file, then quantize the variant with `--rewrite --quant`. Not with `--full`
yet, each refused by name: `--train-gpu`, DPO, a teacher, checkpoints (`--save-every`,
`--resume`), kill rules, held-out evals, a stop file, `--logprobs`, recurrent (Gated
DeltaNet) layers and MoE expert banks. `--kv-f32` (`--train-kv-f32`) gives a
training run an f32 KV cache: on the default f16 cache the full-weight gradient matches
PyTorch fp32 autograd to 2.7e-3 relative L2, because K and V are rounded to f16; with the
f32 cache it matches to 6.9e-6 over all 196 matrices of Qwen3-0.6B, and the record
writes `"kv_cache":"f32"` (`"f16"` otherwise). Training with `--kv q8`, `--kv k8v4` or `--kv fp4` is refused by name
(`use --kv f16`): the backward reads K and V rows as f16, or f32 with `--kv-f32`.

Design, gates and measured results:
[docs/adaptation-engine.md](docs/adaptation-engine.md).

<a id="cli-score"></a>
#### `--score`

Teacher-forced scoring: per-token log P(token|prefix) over the raw `-p`/`-f` text - no
template, no sampling - printed as JSON (`xyntetik.runner.score.v1`) with per-position
logprobs, the per-position `argmax` ids, NLL, perplexity, and the absolute next-token
`top1`/`top1_rate` beside `n_vocab`. The default path scores one forward per position, the exact numerics the
sampler sees at decode time; `RUNNER_SCORE_CHUNKED=1` opts into a faster batched pass
whose deviation from solo is measured and test-pinned (max |Δlogprob| ~1e-6 on the
fixtures and 4.2e-3 over 165 positions of MiniCPM5-1B Q4_K_M - the CPU batched forward
is not bit-identical to solo, and scoring defaults to exactness over speed). `top1` exists so a harness can check the run instead of trusting
it: a token with probability above 0.5 must be the argmax and an argmax token must carry
at least `1/n_vocab`, so the reported count is bracketed by the reported logprobs, and a
scorer that disagrees with itself fails loudly rather than returning a confident wrong
perplexity. `n_special` is 1 when the tokenizer prepended BOS and 0 otherwise, so a
reader can line positions of the text up across files: position `pos` of the text is
predicted by row `n_special + pos - 1`.

`--score N` adds each position's distribution head: `top[i]` lists the N most likely
next tokens after position i as `[id, logprob]`, best first, ties to the lower id, from the
same logits as `logprobs` and `argmax`. A distribution-level comparison (KL divergence
against a reference such as the publisher's float32 model, `scripts/gold-logits.py
--score-a`) then needs one pass over the text instead of a request per position, and with
`RUNNER_SCORE_CHUNKED=1` every position comes from the batched prefill route,
in chunks of 16 rows; `RUNNER_SPEC_BATCH=N` (up to 64 on CUDA) widens them,
so a MoE model's batched expert paths, which a wider prompt window admits,
are the ones scored. On the CPU each chunk is a prefill pass, as a prompt's feed is
(the batch route at every width), so a row's score does not depend on `-b` or
`RUNNER_SPEC_BATCH`: a short last chunk, a one-row chunk included, is computed as a
full one is. A device's batch kernels make no such claim.

`RUNNER_SCORE_MICRO=N` (2 to 8) scores every position as one column of an N-wide decode
microbatch: the text in column 0 and N-1 more instances of the same file decoding the same
text beside it. It is how a microbatch route such as `RUNNER_METAL_BATCH_TILES` is measured
against the publisher's model. On the default route the scores are solo's bytes. A backend
that declines the microbatch for the model is refused rather than scored solo, and the mode
cannot be combined with `RUNNER_SCORE_CHUNKED`. `paths` reads `micro`.

The run ends with one line on stderr, `score: route {...}`: the paths its forwards took
(with counts and widest rows) and the counted kernels, the object `--bench-json` reports as
`route`. The JSON's last field, `score_route`, carries the part a comparison needs: the
model file (`file`, `bytes`; a split set's first part and the whole set's bytes), the `paths` (`solo`, `keep` or `micro`, each with `forwards` and
`rows_max`), `backend` and `backend_detail`. A byte comparison of two score files leaves
`score_route` out (`scripts/score_record.py`), since it differs whenever a route switch is
on.

`--score-ids F` scores a JSON array of token ids in place of a text: no tokenizer runs and no
BOS is added (`n_special` is 0), so a reference's own ids are scored position for position and
no tokenizer sits in the arithmetic being compared.

`RUNNER_SCORE_ROWS=N` with `RUNNER_SCORE_CHUNKED=1` is the wide route, N rows a forward (at most
`-b`), host route only (`--gpu off`). Each row's head is computed after a plain batch forward.
The chunked route above stops at 64 rows because it also files every row's recurrent state for
a speculative rollback, which scoring never takes; that state is 60 MB a row on Qwen4. A file
larger than memory reads its experts once a forward, so the forward's width sets the run's time.
At equal width the two routes give the same bytes. `paths` reads `batch`.

`RUNNER_SCORE_SOLO_FROM=N` with `RUNNER_SCORE_CHUNKED=1` scores the positions from N on one
token a forward, the decode step's route, after a chunked prefill of the first N: generation
after a long context, scored against the same reference.

A `--score-ref` manifest of format `topk` names a reference that kept each row's K most likely
ids: `logits.path` holds their log-probabilities ([N, K] float32), `logits.ids_path` the ids
([N, K] int32, descending), `logits.tail_path` the log of the mass outside them ([N] float32),
each with its sha256, `logits.shape` [N, K] and `n_vocab` the model's vocabulary.
`scripts/qwen4-reference.py` writes this format for Qwen4-35B-A3B and Qwen3.8-Flash-Next.
Use `--plan DIR` to check the text model against the checkpoint index and list the files
each module reads. This needs only `config.json` and `model.safetensors.index.json`.
The `pooled-topK-f64` method computes KL divergence over the
reference's K ids, each side's log-probability, plus one bucket holding the reference's tail mass
against the candidate's own mass outside those ids, in float64. The reference row is normalized
by its own total first: a file written from a float32 log-softmax is off by one constant per row
(up to a few 1e-4 nats over a large vocabulary), which the KL would otherwise read. Merging outcomes cannot raise a
KL divergence, so it is a lower bound on the full KL. Top-1 is the reference's first id;
`max_abs` is the largest log-probability difference on the reference's ids.

**A prefill-route reading needs `RUNNER_SCORE_CHUNKED=1`.** A solo score never reaches a
prefill GEMM (a tensor-core route, a batched MoE kernel), so two solo scores of one file
with and without such a route are the same bytes and measure nothing. `RUNNER_SPEC_BATCH`
alone does nothing: it sets the chunk width of a chunked score and is ignored without
`RUNNER_SCORE_CHUNKED=1`. `scripts/gold-logits.py` refuses two score files with the same
scores, and, when both sides scored the same model file, a side scored solo, unless
`--solo-ok` names a deliberate decode-route comparison (it says so in its output and
report). Two different files scored solo are a file comparison (a quant against its
parent), where solo is the right mode, and pass; the model file in `score_route` is what
lets the script tell the two cases apart.

<a id="cli-gpu-route"></a>
#### `--gpu-route R`

A few CUDA kernels compute the same quantities as the reference kernels in
another order or at another precision, each held to a tolerance gate
rather than to byte identity: the pipelined tensor-core GEMM (`tc2`), its
compute capability 8.0 build (`sm80`), the tiled prefill attention
(`attn-tile`), the grouped decode attention (`attn-dec`), the
tensor-core prefill attention for f16 caches (`attn-tc`), and for the MoE
families measured for them the tensor-core GEMMs on their dense projections
(`moe-tc`: qwen3moe and gpt-oss) and the grouped expert prefill
(`moe-grouped`: qwen3moe), and gemma-4's Q4_0 experts through int8
activation limbs (`moe-limb`, whose prefill rows are a lone decode's bits at
any width). The default set is `attn-tile,attn-dec`, plus
`attn-tc` on the llama, qwen2, qwen3 and granite families without a sliding
window, plus `tc2,sm80` on compute capability 8.0 and newer, plus the MoE
routes on their families, plus `moe-limb` on a gemma-4 MoE file whose routed
expert products are all Q4_0 with every routed expert on the device
(`RUNNER_MOE_LIMB` below): the attention and MoE routes measured no further from the
publisher's float32 model than the kernels they replace, and the compute_80
GEMM kernels add in the tensor-core route's order and gave its bytes on
every device measured; each stays a named route so that a replay cannot
substitute other arithmetic. A record names `moe-tc` only for a model of its
families, and `moe-grouped` wherever the grouped prefill ran: by default its
family's measured expert types, and any MoE model whose expert types it admits when asked for. `--gpu-route`
names the set for the process: `reference` runs none of them, a comma list
runs those. It overrides `RUNNER_CUDA_ROUTE` (the same set from the
environment, which the CPU-against-GPU harnesses set to `reference`) and the
per-route `RUNNER_CUDA_*` diagnostics. The set in force
goes into transcripts and receipts as `profile.gpu_route`, and `--verify`
replays with the record's set whatever the command line says; a record
without the field predates these kernels and replays with `reference`.
The set is the configuration, not a trace: where a route does not apply,
the kernel it replaces runs (`attn-tc` with a quantized KV cache or a head
width it does not take runs the tiled attention), and a replay with the
same set falls back the same way; the stderr route line and `--bench-json`'s kernel
counters say what ran.
Kernels that only move bytes (the KV gather, the whole-tile recurrent
prefill) are not routes in this sense: they cannot change a token, and they
are on by default (`RUNNER_CUDA_KV_GATHER=0` and `RUNNER_CUDA_RECUR_SEQ=0`
switch them off for a comparison). CUDA by-expert MoE prefill produces
the same bytes as fused prefill. It is enabled by default for Gemma-4 MoE,
gpt-oss, and fully offloaded Qwen4 when every routed bank is IQ3_XXS without
a per-tensor scale companion and the workspace fits. Fit includes that
workspace for Qwen4 when it enables the default. Qwen4 files with IQ2_S or
IQ3_S routed banks use fused prefill by default. Set `RUNNER_MOE_TWIN=1`
to opt in on models with matching kernels, including Qwen4 with unscaled
IQ2_S, IQ3_XXS, or IQ3_S routed banks. Set `RUNNER_MOE_TWIN=0` to use fused
prefill wherever the by-expert path would apply. The prompt window and expert
reuse determine which tiles use the by-expert path. Other backends ignore
this switch.

<a id="cli-transcript"></a>
#### `--record FILE`

Record a one-shot `-p` run as `xyntetik.runner.transcript.v2`: the model and adapter by
base name and sha256, never by host path (a receipt is evidence you may post), with
`model.source` (`hf:<owner>/<repo>@<revision>`) for a file fetched with `-hf` and, for a
file a step on this machine made, the step's record as `record` (base name and sha256);
the binary's hash; the effective execution profile, with the route the run took
(`profile.route`: the backend, the CPU's activation `cpu_act` and the backend's
`backend_detail` line, the same words as the route line and `--bench-json`, and on CUDA `tc_types`, the weight types whose prompt products the tensor cores took) (including fallback KV type, GPU layer
count and, on CUDA, the prompt window); the exact 64-bit seed (the state the
sampler started from: `-s N` mixed through splitmix64, which `--verify`
installs as it is, so a record written before seeds were mixed, when the
state was `N` itself, still replays) and sampling config; prompt/output text and token ids; the exact streamed output bytes as
`output.bytes_hex` (tokenizer pieces need not
individually be valid UTF-8); a `speculation` object naming the draft source (`model`,
`mtp` or `lookup`) with its round, drafted and accepted counts when one was configured,
and `"default": true` when the workload default chose it (absent for plain decoding, so
those records are unchanged); and a chain hash over the serialized record body.
`--verify` replays an `mtp` or `lookup` record with that same source, the record winning
over `--draft` as it does over `--gpu-route`. Where the replay's route cannot draft from
that source, it decodes plain. A `model` record still needs `--draft PATH`.
`--verify`, `--lineage`, bundles and packs read v1 records too,
whose `model` and `adapter` held the `path` they were loaded from; a v1 record replays with
an explicit `-m`.

<a id="cli-model-sig"></a>
#### `--model-sig FILE`

An OpenSSF Model Signing (OMS) bundle for `-m`, verified at load against
`--model-pubkey`: the ECDSA signature over the DSSE pre-authentication encoding
(P-256/384/521, SHA-256 first, then the curve-matched digest), the in-toto statement and
predicate type, the `files`/`sha256` serialization, and the loaded file's digest against
the manifest entry naming it (`.` for a single-file model). A split GGUF is loaded from
every part, so every part is a model file: each `-NNNNN-of-MMMMM.gguf` must be named in the
manifest and match its digest, and the verdict says how many parts were checked. An
explicit bundle that does not verify refuses the load. Without the flag, `<model>.sig` beside the model is picked
up when it exists: verified when a key is given, reported as unverified otherwise. The
receipt records the verdict as `model_signature`. Key method only; certificate and
keyless bundles are refused as unsupported, never passed. Measured 2026-09-02 against
bundles written by the reference signer (`model_signing` 1.1.1, key method, P-256) and
against RFC 6979 vectors for all three curves.

An adapter changes the model that serves, so it answers to the same policy: the
`--lora` adapter's bundle (`--lora-sig FILE`, else `<adapter>.sig`) and every
`--adapter NAME=PATH` bundle (`PATH.sig`) are verified with `--model-pubkey`,
checked again on every reload, and required by `--require-signed-model`; a bundle
that does not verify, or an adapter whose bytes changed, refuses the load (the
server's start for `--adapter`). The verdict is recorded as `adapter_signature` in
receipts and as the adapter's `signature` in `/v1/runner/provenance`.

<a id="cli-watermark"></a>
#### `--watermark KEY`

Machine-readable marking of generated text (the kind EU AI Act Article 50 asks for),
with no second model and, averaged over keys, no change to the output distribution:

```
runner attest watermark-keygen wm.key                     # once per deployment
runner -m model.gguf -p "..." --watermark wm.key --record run.json
runner attest detect run.json --watermark wm.key    # WATERMARKED, z and p
runner --serve -m model.gguf --watermark wm.key --record receipts/
```

The construction is SynthID-Text's tournament sampling (Dathathri et al., Nature 2024):
30 layers of pairwise matches among 2^30 candidates drawn from the filtered
distribution, won by the larger keyed g-value. Its winner distribution has a closed
form, so the sampler reweights the candidates that survived top-k, top-p and min-p and
draws once, exactly as before. The g-values of a token are the bits of SipHash-2-4 over
its id, keyed by SHA-256 of the key and the 4 tokens before it; a context that already
occurred in the same generation is left unmarked and is not scored, so repeated text
neither locks onto one bias nor counts twice. The detector's z is the g-value count
against a fair coin. Greedy and near-deterministic spans carry no mark, so how many
tokens a text needs depends on how much entropy the model spends: on the test fixture
(random weights, high entropy) 50 sampled tokens gave z 12.5; a real model spends less
per token, so measure it on yours before relying on a threshold. Records name the key by id only (the first 8
bytes of SHA-256 over a domain and the key); `--verify` needs the key itself to replay
a marked run, which is what makes the mark verifiable rather than only detectable.
Speculative decoding marks the same tokens as plain decoding (each verified row sees its
own context). Anchored in `tests/test_watermark.c` (SipHash reference vectors, the closed
form against a literal enumerated tournament, unbiasedness over 4000 keys, the
detector's null on random streams) and `tests/test_watermark.py` (the detector
re-implemented from this description with its SipHash checked against openssl, counting
the same g-values; detection with the key, none with another key or on unmarked
output, `--verify`, serve receipts, text).

<a id="cli-sign-model"></a>
#### `runner attest sign-model FILE`

Signs a model so `--model-pubkey` (or the reference `model_signing verify key`) can
check it, without Python or openssl on the signing machine:

```
runner attest sign-model model.gguf --key signing.pem        # writes model.gguf.sig
openssl pkey -in signing.pem -pubout -out signing.pub.pem     # what verifiers are given
runner -m model.gguf --model-pubkey signing.pub.pem --require-signed-model
```

The bundle is the key method of the OMS spec as the reference signer writes it: a DSSE
envelope over an in-toto Statement v1 (`https://model_signing/signature/v1.0`, `files`
serialization, sha256), the file named `.`, the subject the file name with the sha256 of
its digest; for a split GGUF every `-NNNNN-of-MMMMM.gguf` part is named, the subject is
the parts' directory, and a missing part refuses the signature. The key hint is the
sha256 of the PEM public key, the reference's identifier. The digest is the curve's own
(SHA-256, -384, -512), and the signature is deterministic ECDSA (RFC 6979): signing the
same model with the same key twice gives the same bytes, so a bundle can be re-derived
and compared instead of trusted. Encrypted keys, other curves and RSA keys are refused,
and so is a key that gives its curve as explicit parameters instead of by name: macOS's
own `/usr/bin/openssl` (LibreSSL) writes such keys from `genpkey` unless it is given
`-pkeyopt ec_param_enc:named_curve`, and the refusal says so.
The signer runs the same sequence of point operations for every key, but the field
arithmetic is not constant-time: sign on a machine you control, not a shared host.
Anchored in `tests/test_ecdsa.c` (the RFC 6979 appendix A.2.5-A.2.7 signatures from the
private keys, r and s exact) and `tests/test_sign_model.py` (openssl verifies each
signature over the PAE with the key it derived; the reference `model_signing` 1.1.1
verifier accepts single-file and split bundles and refuses a changed model).

<a id="cli-session-images"></a>
#### `--session-out FILE`, `--suspend-after N`, `--resume FILE`, `--fork-seed N`

A generation can stop part-way and continue later, in another process, exactly as if it
had never stopped:

```
runner -m model.gguf -p "..." -n 400 -s 7 --suspend-after 150 --session-out s.img
runner -m model.gguf --resume s.img                                 # the other 250
runner -m model.gguf --resume s.img --fork-seed 11                  # or a fork of them
```

The image is one file: a `xyntetik.runner.session.v2` JSON header (`runner.session.2`; an image of version 1 still resumes) (the model's sha256
and the engine's model key, context length, KV type, prompt length, token count, the
`-n` budget and how much of it is spent, the sampler's settings and rng state, the
`--json` / `--json` constraint by digest, `--ignore-eos`, the runner version and
the binary's sha256, `route`: the route identity of the rows (the arithmetic that wrote
them: backend and device, layer split, the CPU's activation, the switches set and the
prompt pass), and `scored_from`: the first position whose KV row a scoring feed wrote,
`null` for none. A version 1 image, or a resume into another route, has rows that serve
that resume but are never published or reused by a later request. A reader of version 1
refuses a version 2 image), then
the token ids, the KV of every position plus a recurrent
model's fold state (the prefix cache's entry layout), and the next token's logits,
closed by a SHA-256 over every byte before it. What the state does not hold (the
repeat-penalty window, the constraint validator, the reasoning and loop trackers) is
rebuilt on resume by replaying the generated tokens through the step's own bookkeeping.
It carries no timestamp, so the same state is the same bytes. That is the gate: a run
straight through to `-n` imaged at its end, and the same run suspended half way, resumed
and imaged at its end, write the identical file. `tests/test_session_images.py` checks
this under seeded sampling with a repeat penalty, greedy, `--json`, `--json` and a
Mamba-2 hybrid, and through a chain of two suspensions.

`--resume` takes the sampler, context length, KV type, budget and constraint from the
image, and refuses `-s`, `-n`, `-c`, `--kv`, `--temp`, `--top-k`, `--top-p`, `--min-p`
and `--repeat-penalty` rather than silently overriding them, as it refuses `--json` or
`--ignore-eos` on an image made without them. It also refuses a model whose sha256 or engine model key differs from the image's (the refusal names the
context length or KV type when one differs, with the image's value and this run's, else the model geometry), an
image whose trailer does not match its bytes, and a schema image without the same
`--json` (the schema itself is not in the image, only its digest). Resumed by a
different binary, it warns: the continuation is exact only on the build that suspended
it. `--fork-seed N` replaces the image's rng state with `N` mixed as `-s` is, so a fork is reproducible
and shares the image's tokens as its prefix. `--session-out` refuses an existing file
before loading anything. A generation that ends (end of text, a closed document) before
its image point has nothing to resume: no image is written and the run exits 1.
Images are CPU-only and use the solo step loop, so no `--draft`, `--draft mtp` or
`--draft lookup`. They cannot be combined with `--serve`, `-i`, `--verify`,
`--record` or `--watermark` (an image does not carry the watermark key a marked
continuation would need). A model whose KV cache is a ring with a gap below its span, or `inkling2_loop`'s own
cache (Inkling 2 Mini), cannot be saved as a session image: `--session-out`, `--suspend-after` and `--resume` refuse it.
A session image or a KV snapshot of a hybrid model (the Gated DeltaNet and Mamba-2
families) written by 1.15.0 or earlier does not resume: 1.16.0 stopped storing KV rows
and recurrent state for the layers that have none, so the layout is smaller. Such a file
is refused by name, never misread (a session image is told "an earlier runner wrote it",
a KV snapshot gets 409 `snapshot_kv_layout`); `RUNNER_KV_RECURRENT_ROWS=1` keeps the old
layout and resumes them.

A server started with `--sessions DIR` does the same over HTTP, on whatever backend it
serves from:

```
POST   /v1/runner/sessions              {"prompt": "...", "max_tokens": 400, "seed": 7,
                                          "temperature": 0.8, "suspend_after": 150}
POST   /v1/runner/sessions/{id}/resume  {}  |  {"suspend_after": 300}  |  {"fork_seed": 11}
GET    /v1/runner/sessions/{id}         the image's header
DELETE /v1/runner/sessions/{id}
```

A session is a raw prompt (no chat template) with the sampler fields a completion takes
and `ignore_eos`. With `suspend_after` it stops after that many tokens and writes the
image into `DIR`; the answer carries the text so far and the `id`, which is the image's
own sha256, so the same state is the same id. A resume continues it exactly: on the
8 GB Apple M1 serving Llama-3.2-3B on Metal, a 60-token sampled generation suspended at 25 and
resumed, and one suspended at 25 and again at 40, both returned the uninterrupted run's
text byte for byte. `fork_seed` continues under another seed, the same text every time it
is asked for; like a session's own `seed`, it is a whole number from 0 to 2^53 - 1. The images are the CLI's format. A served session holds the device from
prefill to its last token, so it does not share batches with other slots, and a resume
is exact on the backend and build that suspended it. A recurrent model on a device
cannot be imaged (its state is not the host's to restore; serve it with `--gpu off`), and
an image made under `--json` or `--json` is resumed by the CLI, not the server.
Gate: `tests/test_server_sessions.py`, red when a resume does not restore the image's
rng state. `scripts/session-demo.py` runs the whole cycle (suspend, exact resume, eight
forks, keep one) and [docs/session-images.md](docs/session-images.md) says what it
proves.

<a id="cli-v"></a>
#### `-v`

Print verbose model and memory information. On a sliding-window model this includes a
`kv reachable` line beside `kv cache`: every layer is allocated `n_ctx` rows, but a
sliding layer never attends further back than its window, so the rest is written once
and never read. The gap is large enough to decide a context length - gemma-3-4b at `-c
32768` allocates 4563 MB and can reach 793 MB of it - and it is a ceiling, not a
correctness problem: answers are unaffected, the cache is simply bigger than the model
can use.

#### Deciding before you download

`--info fit` answers "will this run here" from a model's GGUF **header**, which is
the first few megabytes of the file:

```console
$ runner -m Trinity-Nano-Preview-Q4_K_M.gguf --info fit
fit: Trinity-Nano-Preview-Q4_K_M.gguf
  model         afmoe, 56 layers, MoE 128 experts, 8 used
  weights       3.53 GiB
  hot set       0.66 GiB  (only the routed experts a token actually uses)
  kv cache      0.22 GiB at ctx 4096, f16   |  0.12 GiB with --kv q8
  available RAM 3.25 GiB right now
  verdict       FITS — 2.37 GiB to spare at ctx 4096
  note          the verdict uses the hot set; a sparse MoE runs usefully while the file exceeds RAM
```

The KV line charges each layer its own rows, as a load allocates them: per-layer KV heads,
the sliding layers' own head width on gemma-4, nothing for a layer whose attention was
removed or that reads another layer's cache (gemma-4 E-series). On a sliding-window model a
note says the figure is the flat cache, which a load shrinks with the KV ring when the
weights and that cache do not fit ([`--kv-ring auto`](#cli-kv-ring)).

The verdict is `FITS`, `FITS WITH --kv q8` (or `k8v4`, or `fp4`), or `PAGES`, always with the
arithmetic that produced it. The geometry behind it is the loader's own: the fit runs the
binders a load runs, over the header alone, the tensor binders included (every tensor the
load would find, type and shape-check, none read), so a file the loader would refuse gets
`WILL NOT LOAD` with the loader's reason, and `--info fit` exits 1. The one refusal it cannot
give is one a tensor's stored values decide (a Clef head's `decision.scales` out of range),
since a header carries no values. When the loader keeps a model on CPU, the
fit report explains why. For LFM2 on Metal, it also gives the layer count
to request when automatic placement or a partial split would use CPU.
On CUDA `--info fit` and the loader charge the same bytes, the small per-layer
tensors and the f32 tables made from them included.

Pass `--mtp` for a built-in predictor or `--mtp-file HEAD.gguf` for a companion
predictor, just as for a load. The fit reads only the headers, charges the
companion's additional tensors (shared tensor names use the trunk's copy), and
includes the head's cache. When the whole model and head run on Metal,
`metal_mtp_workspace_bytes` totals the head's staging, logits, norms and row
buffers across all slots. A host head needs no Metal workspace.
MTP can draft on the CPU, on Metal or with full CUDA offload. If the requested cache format
and slot count leave only some CUDA layers on the card, the fit says
`WILL NOT LOAD` and exits 1, even when host RAM is sufficient. Try fewer
`--parallel` slots, a smaller `-c`, `--gpu off`, or omit MTP. A split with no
device layers can still draft on the CPU. The CUDA MTP verdict is `UNKNOWN`
with `--kv f32`, which the split estimate does not model.

For Gemma 4 E-series, `weights` remains the whole file size, while `hot set`
excludes `per_layer_token_embd.weight`. That table is reported as `row-gathered`:
the CPU reads only the selected token rows, and Metal leaves it outside its
weight buffers. The verdict uses the hot set, including the tied output head
and per-layer model projection. It is an estimate, so allow extra RAM for
touched embedding rows, runtime scratch and other processes. The same exclusion
applies to the host memory estimate for a discrete GPU split.

On a discrete CUDA GPU the leading layers go to the card, so RAM only has to
hold the rest. `--info fit` then reads the same offload budget the loader splits
against (the driver's free memory, the OS video-memory budget on Windows,
`--reserve vram=P` and the loader's headroom), computes the loader's split from
the header for each KV format, and gives the verdict from what stays on the
host. The card holds only what the forward reads there: the layers' weights,
the output head on a full split (a tied head is the embedding table) and the
scratch; the token embedding stays in RAM (the forward reads each token's row
there) and so does a per-layer embedding table. Measured against the loader's
own split on an RTX 3070 (2026-10-21, six models from 4B to 14B, contexts 4k
and 16k, all four KV formats): the same layer count in 48 of 48 cases. On
Apple silicon and integrated CUDA devices the GPU shares RAM. Count the
RAM estimate once. On Apple silicon the Metal line also reports how the
model is expected to run. The GPU working set limits the initial mapping.
Later cache growth or allocation failures can still change the outcome.

```console
$ runner -m granite-4.2-8b-Q4_K_M.gguf --info fit -c 16384
  ...
  available RAM 9.43 GiB right now
  gpu           NVIDIA GeForce RTX 3070, offload budget 6.95 GiB right now (0.64 GiB of it for scratch and headroom)
  split         f16: 36 of 40 layers on the GPU, 3.50 GiB in RAM  | --kv q8: 40 of 40 layers on the GPU, 1.55 GiB in RAM  | --kv k8v4: 40 of 40 ...
  full offload  --kv q8 puts all 40 layers on the GPU at ctx 16384; the default cache holds 36. ...
  verdict       FITS — 36 of 40 layers on the GPU, 5.92 GiB of RAM to spare at ctx 16384
```

The `full offload` line appears when the default cache leaves layers on the CPU and a smaller cache format holds
them all; it names the first that does. It is there because a split costs speed even when it is small. Measured on
a 31B dense model on a 24 GB CUDA card (one file, one prompt, the split made by reserving part of the card): with
every layer on the card 275 tokens a second reading a prompt and 16.7 generating; one layer of 60 on the CPU 172 and
13.3 (1.6x and 1.26x slower); three layers 136 and 12.0; 25 layers 29 and 5.5 (9.3x and 3.0x). Most of a near miss is
the fixed cost of being split at all. The compressed formats are not free either: [`--kv`](#cli-kv) gives their
measured cost. From the headers of the support list's files at 8 and 12 GB budgets, six reach full offload this way,
all at contexts of 8,192 tokens or more, and none by a shorter context alone. The line is not printed under
`--gpu-layers`, where the split is yours.

The answer is "right now": a server already holding the GPU or the RAM is
counted against the budget, so ask before starting one. `-c N` sizes the KV estimate for the context you
actually intend to run, and `--parallel N` for that many server slots: the
weights are counted once, a KV cache (and, on a discrete GPU, the per-instance
device buffers) once per slot, which is how the server's load bills them. On a
CUDA GPU the per-instance charge is summed from the same buffer table the loader
allocates (activations, attention and MoE staging, recurrent state, TC2/Q8X
scratch, per-layer KV and KV gather, and `moe-limb` scratch on full-offload
candidates that take it) plus an allowance for the driver's 2 MiB allocation
rounding (on Linux driver 595 it matched the measured take to within the 2 MiB
step the driver reports free memory in, over seven instances, with the load's
headroom covering the rest; Windows uses the same form until measured), and
when `--parallel` is
greater than 1 the shared decode microbatch buffers are charged once. Training
(`--train-gpu`) is a separate mode with its own buffers and is not part of
serving's instance table. On a
discrete GPU the RAM figure includes the whole KV cache, offloaded layers too,
because the host keeps the authoritative copy of every layer's cache. When the
weights and that flat cache do not fit the budget, a load gives sliding-window
layers only their window plus the prompt batch (`--kv-ring auto`); the split
then charges those rows and reads `with the KV ring`, while the `kv cache` line
stays the flat figure. For a sparse MoE the verdict uses the **hot set**, not
the file size, because only the routed experts a token selects are touched -
which is why a 3.53 GiB file can be a comfortable fit in 3.25 GiB. Its split
marks the RAM figure `hot set` for the same reason.

A model published in several parts (`NAME-00001-of-0000N.gguf`) is answered as one model: give any part's path and
keep the parts side by side. The report reads every part's header, says `parts N files`, and its sizes are the whole
set's. A part that is missing is named, and no verdict is given without it.

`--info fit` does not download anything. Fetch a header yourself with a ranged read - 16 MiB covers a large
vocabulary; smaller models need far less:

```sh
curl -r 0-16777215 -L -o head.gguf \
  https://huggingface.co/ORG/REPO/resolve/main/MODEL.gguf
runner -m head.gguf --info fit
```

The sizes reported from a truncated header are the **whole** model's, because
they come from the tensor descriptors rather than from how many bytes arrived.
Loading such a file still fails, as it should: the normal loader refuses a GGUF
whose data section does not cover the tensors it declares, and `--info fit` reads
through a separate path rather than relaxing that check.

#### Fit check as JSON

`--format json` (with `--info fit`, or with `--fit PATH`) writes the same answer as one JSON object on stdout, for a
client that should not parse the text report. `--format text` is the report above and the default. `--format` shapes
the fit's output only; `--json` keeps its generation meaning.

```sh
runner -m MODEL.gguf --info fit -c 16384 --format json
```

The object is computed from the same plan as the text report, and the exit status is the text report's: 0 for an
answer, 1 when the file will not load, its header cannot be read, `-m` is missing, or (for `inkling2_loop`) the
fit says the file does not fit or the device route cannot place it. Every object is written whole. stdout holds
that one object and nothing else, including on a refusal; diagnostics such as which split part is missing stay on
stderr. A command-line error that is not the fit's (an unknown flag, `--format` without a fit, a value other than
`text` or `json`) is the usual CLI error: a message on stderr, exit 1, nothing on stdout.

Every byte figure is the planner's **estimate** from the header, not a measurement of a load: the same estimate,
with the same limits, as the text report (the KV ring, partial `--cpu-moe`, and the row-gathered table, each named
in `notes` when it applies). File facts (`model`, the trained context and the cap) are kept apart from this
machine's state right now (`machine`).

Schema `xyntetik.runner.fit.v1`. Every key below is present in every object; a value that is not known, or not
reached because the fit refused, is `null` (an empty list for `gates` and `notes`). Byte counts are integers.

| key | type | meaning |
|---|---|---|
| `schema_version` | string | `"xyntetik.runner.fit.v1"` |
| `runner_version` | string | this build's version |
| `path` | string or null | the path as given on the command line, not resolved; `null` when `-m` was not given |
| `model` | object or null | the file: `architecture`, `layers` (the trunk), `experts` and `experts_used` (null for a dense model), `sparse` (a routed MoE whose verdict uses the hot set), `nextn_blocks_declared`, `nextn_blocks_charged` (true when a head is bound by `--mtp` or `--mtp-file`), `split_parts` (1 for a single trunk file) |
| `context` | object or null | `requested` (`-c`, null when not given), `effective` (the context the estimate is for), `trained` (the file's), `cap` (the largest context the loader admits for this file, null when it sets none) |
| `estimate` | object or null | `weights_bytes` (the whole file plus any additional companion tensors), `hot_set_bytes` (what a token streams; null where the planner prices none), `row_gathered_bytes` (Gemma E-series, null otherwise), `slots` (`--parallel`), `kv_flat_bytes` (each KV format's flat cache across every slot, keyed by format; null for a format this file cannot use) |
| `machine` | object or null | `available_ram_bytes` (null when it could not be read), `gpu` (the GPU's name when the fit saw one, else null; always null with `--gpu off`) |
| `verdict` | object | `code`, `plan` (`host` or `device`: which plan the verdict is), `kv_format` (the cache that plan needs; for `pages`, the smallest it tried), `spare_bytes` (the plan's spare host RAM, negative for a shortfall, null when unknown or not stated) |
| `plans` | object or null | `host` and `device`, below |
| `refusal` | object or null | why the requested load is refused or the input is missing: `code`, `message`, and `part` and `part_count` for a split part (else null) |
| `gates` | list | inference gates that hold this file even when it fits; each with `code` and `message` |
| `notes` | list | qualifications of the estimate; each with `code` and `message` (the text report's words) |
| `detail` | object or null | a planner's own breakdown, keyed by architecture; null for the common planner |

`estimate.training`, when present, gives the CPU LoRA workspace for Qwen4
or DeepSeek-V2-Lite at `window` tokens. Add `activation_tape_bytes`,
`ple4_tape_bytes`, `qsa_tape_bytes`, `scratch_bytes`, `adapter_bytes`
and any `kv_naive_form_bytes` to get `workspace_bytes`. This memory
is additional to the inference estimate. For DeepSeek2 the last field
counts the extra K and V storage for expanded MLA over the full context
at the requested precision. It is absent when plain inference already
uses expanded MLA. For f32 KV, double the f16 cache figure before adding
the workspace. The ordinary fit verdict does not model f32 KV.

**Plans.** `plans.host` gives the RAM estimate and `plans.device` the plan a GPU load
would make (null when there is none: no GPU, `--gpu off`, or a file the load runs on the CPU, which a
`runs_on_cpu` note then says). Each plan has `code`, `kv_format`, `required_host_bytes`, `available_host_bytes` and
`spare_host_bytes`: both plans are judged by the RAM the host must hold, since the device's own budget decides the
split itself. `plans.device.placement` holds the split: `backend` (`cuda` or `metal`), `device` (its name), `budget_bytes`
(the offload budget), `scratch_and_headroom_bytes` (the planner's one figure for both) and `headroom_bytes` (the
loader's headroom within it), `per_kv_format` (for each format the file can use: `gpu_layers` of `layers`,
`kv_ring` when that split is charged the ring, `host_bytes`, `device_bytes`, `device_weight_bytes`; null for a
format it cannot use), `full_offload_kv_format` (the first smaller cache that puts every layer on the GPU when the
default does not, as the `full offload` line), and `experts_on_host` (`default` for a router the load keeps on the
host, `cpu_moe` under `--cpu-moe`, else null).

For a generic Metal plan, `placement.memory` is `unified` and `budget_bytes`
is the recommended GPU working set. The host and device plans share the same
RAM estimate, including any Metal workspace. Do not add them. The per-format
`host_bytes` includes the shared weights and cache. Separate device byte
counts are null. `placement.mode` is `full` or `partial` for the requested
cache. A mixed Qwen4 graph uses Metal operations inside the host graph
(`mode: mixed`) with no layer split or `per_kv_format` table.
Earlier versions can report a host plan for a Metal run.

**Closed lists.** v1 uses these values only; a later release can add to them, and a client reads an unknown
value as it reads an unknown key.

- `verdict.code` and a plan's `code`: `fits`, `fits_with_kv` (fits only with the compressed `kv_format`), `pages`
  (does not fit; the host would page from disk), `does_not_fit` (`inkling2_loop`), `unknown` (RAM unreadable, a
  device plan not sized, or no input), `will_not_load` (a refusal).
- `kv_format`: `f16`, `q8`, `k8v4`, `fp4`; `inkling2_loop` also `f32` and `f32_round_trip`.
- `refusal.code`: `no_model` (no `-m`; the verdict is `unknown`), `unreadable`, `invalid_split`, `missing_part`,
  `inconsistent_part`, `no_memory`, `loader_refuses` (the loader's own reason as `message`), `no_geometry` (the
  header lacks the architecture, block count or head counts), `invalid_setting` (an environment setting the
  planner cannot use), `mtp_partial_split` (the requested CUDA split cannot draft with MTP).
- `gates[].code`: `qwen4_unverified`, with `switch` (the setting that lifts it, `RUNNER_ALLOW_UNVERIFIED_QWEN4=1`)
  and `context_cap` (the file's cap). It appears for a Qwen4 text export whose geometry is not a checked one (on
  every route), and for a checked one where a device route is possible; its `message` says which. A checked
  geometry on the CPU route (`--gpu off`) has no gate. The Qwen4 gate does not change the memory verdict.
  `mtp_partial_split` names the MTP refusal for a requested partial CUDA split, with the same `message` in
  `refusal` and the text report. Its verdict is `will_not_load`; the estimates and alternative placements are
  still reported, and the command exits 1.
- `notes[].code`: `runs_on_cpu`, `available_ram_unknown`, `cpu_moe_partial` (R3.58: under `--cpu-moe N` or `auto`
  the device plan sizes a full offload), `sparse_hot_set`, `row_gathered_excluded`, `kv_ring_charged`,
  `kv_ring_cannot_form`, `kv_ring_possible` (R3.50: the cache figures are the flat cache; a load may ring the
  sliding layers), `mtp_kv_unmodelled` (a CUDA MTP estimate with `--kv f32`), and for `inkling2_loop`: `kv_format_fallback` (the asked `--kv` is not one of its formats, so
  it kept the one named), `kv_ring_always`, `device_not_requested`, `device_route_cpu_only`, `device_unknown`.

**`inkling2_loop`.** Its own planner answers: `detail.inkling2_loop` holds `applications`, `route` (`fast` or
`reference`), `batch`, `mapped_bytes`, `dense_f32_bytes` and `expert_cache_bytes` (the reference route's; null on
the fast route), `small_f32_bytes`, `cache_bytes` and `cache_kv_format`, `sliding_applications`, `window`,
`logits_bytes`, `total_bytes`, and `device`: the Metal or opt-in CUDA route's placement
(`placed`: `all_weights`, `experts_on_host` or `cpu`; `device_weight_bytes`, `host_weight_bytes`, `host_tensors`,
`ladder_bytes`, `ladder_stacks`, `buffer_bytes`, `small_bytes`, `prompt_bytes`, `slot_bytes`, `kept_bytes`,
`reserve_bytes`, `non_weight_bytes`, `free_bytes`, `total_bytes`, `os_budget_bytes`, `os_usage_bytes`,
`os_budget_bound`), else null; `plans.device.placement.budget_bytes` holds the effective device budget the fit
used. The legacy `placed` names the strategy. Even `all_weights` can leave
individual products or expert stacks on the host. Read `placement.mode`
(`full`, `mixed` or `cpu`) for the resulting placement and `placement.device`
for the GPU name. Its host plan charges `total_bytes`
against available RAM. Its device plan is judged by device memory, so its host-byte fields are null, and so is
the verdict's `spare_bytes` when the verdict is the device plan's.

Compatibility follows [docs/versioning.md](docs/versioning.md): within v1 a key keeps its name, type and meaning,
new keys and new code values can appear in any release, and a client ignores what it does not know. A change that
cannot be made that way gets `xyntetik.runner.fit.v2`.

### Usage behavior

Use chat mode or an API chat surface to judge an instruction-tuned model.
Raw `-p` completion deliberately bypasses chat framing and is primarily useful
for benchmarks and deterministic comparison gates.

Sampling defaults come from a per-family preset selected from the detected
chat template, model metadata and filename. The chosen preset is logged at
load, `--info caps` publishes the full preset table with each preset's source,
and explicit sampling flags always win. At `--temp 0`, runner returns the
model argmax without applying repeat penalty. The presets are the
publishers' pinned `generation_config.json` values where a publisher ships
them (Gemma 3 and Gemma 4: temperature 1.0, top_k 64, top_p 0.95, no
repetition penalty; Qwen 3.8: 1.0 / 0.95 / 20; Qwen3-Coder: 0.7 / 0.8 / 20
with 1.05; Granite 4.2: 1.0 / 0.95; the audit is in
`docs/cross-family-remedy-2026-09-14.md`), and the model card's
recommendation where only the card speaks (Qwen 3.5: 1.0 / 0.95 / 20, or
1.0 / 1.0 / 20 on the 0.8B, whose thinking is off by default; Nemotron Nano
9B v2: 0.6 / 0.95; Apertus: 0.8 / 0.9). What every publisher says, per family and per mode, is
recorded in `docs/serving-guidance.json`; the envelope certifier sets it
beside the served preset in each manifest and names the knobs that differ
(`docs/envelope-manifests/README.md`). A GGUF that carries the publisher's
defaults itself (`general.sampling.temp`, `top_p`, `top_k`, `min_p`, which
converters copy from `generation_config.json`) is served at them: the order
is request, then CLI flag, then the file, then the family preset, and the
load banner prints a second `sampling:` line naming what came from the file.
The file's repeat penalty is not read; the presets' penalty is calibration
(below), and a publisher's 1.05 measured as corrupting a tool protocol in
this sampler. Where a preset carries a value
the publisher never stated, its source says so: the `repeat_penalty 1.10`
of the llama3, mistral, smollm2, lucie and teuken presets is runner's own
calibration, not the vendor's. Gemma 4 carries no repeat penalty: at the
family's temperature 1.0 a penalty of 1.10 turned every native tool call
into special-token soup (12B QAT Q4_0: 0 of 4 tool cases with it, 4 of 4
without). The penalty window holds the tokens the model generated, never
the prompt: a tool schema in a raw `/v1/completions` prompt holds exactly
the tokens a call must re-type, and a penalty over the prompt turned every
sampled call into schema-avoiding spellings while greedy stayed perfect
(`tests/test_penalty_window.c`). The penalty applies once per distinct
token in the window however often it recurs there, as transformers and
llama.cpp apply it (`tests/test_sampler.c`). A request can read back
what it was served with: `runner_telemetry.sampling` carries the preset,
the five effective values, the seed and each value's source (`preset`,
`file`, `cli` or `request`), and `runner_telemetry.tool_protocol` the template, the
tool-protocol family, whether tools were declared, whether a grammar
constrained the turn and whether a native protocol was parsed without one.
`GET /v1/capabilities` reports the resident model's `template` and
`tool_protocol` beside its `sampling` block. Gate:
`tests/test_sampling_defaults.py` (positive-temperature family defaults
with a fixed seed, explicit penalty 1.0 and 1.1, the greedy control,
request isolation, CLI precedence).

Interactive chat keeps its KV state across turns and auto-detects the template
from metadata and vocabulary. Thinking channels are displayed separately.
The server additionally reuses the longest shared prompt prefix across
requests.


### Older spellings

Every spelling below is still accepted and means exactly what the spelling that
replaced it means; scripts written against it keep working. The reference above
and `runner --help` present the current one.

| Current | Replaces |
|---|---|
| `--json FILE` | `--json-schema FILE` |
| `--think off` | `--no-think` |
| `--gpu N` | `--gpu-layers N` |
| `--reserve vram=P,ram=P,cpu=P` | `--reserve-vram P`, `--reserve-ram P`, `--reserve-cpu P` |
| `--rope linear=F,yarn=F,base=F` | `--rope-scale F`, `--yarn-factor F`, `--rope-base F` |
| `--draft mtp`, `--draft mtp:FILE`, `--draft lookup` | `--mtp`, `--mtp-file FILE`, `--draft-lookup` |
| `--score N` | `--score-top N` |
| `--record PATH` | `--transcript FILE` (one-shot), `--receipts DIR` (`--serve`) |
| `--record-keep N` | `--receipts-keep N` |
| `--record-prev FILE` | `--transcript-prev FILE` |
| `--rewrite OUT`, with `--merge-lora` or `--context-surgery` as the trigger | `--quantize OUT`, `--merge-lora OUT`, `--context-surgery OUT` |
| `--info caps`, `--info tools`, `--info adapter`, `--info doctor`, `--info fit` | `--caps`, `--tool-info`, `--adapt-info`, `--doctor`, `--fit PATH` (with `--info fit` the path is `-m`'s) |
| `runner train DATA` and its options | `--train DATA`, `--train-dpo DATA`, `--train-steps`, `--train-ctx`, `--train-out`, `--train-batch`, `--train-resume`, `--train-eval`, `--train-teacher`, `--train-logprobs`, `--train-eot`, `--train-gpu-budget` |
| `runner attest <verb>` | `--keygen`, `--keygen-algo`, `--sign-record`, `--record-prev`, `--check-record`, `--lineage`, `--export-bundle` with `--bundle-out`, `--check-bundle`, `--export-pack` with `--pack-out`, `--pack-envelope`, `--pack-attach`, `--check-pack`, `--sign-model` with `--model-key`, `--watermark-keygen`, `--detect-watermark` |
| `--wait-for-vram 0` | the former default for `--serve` (refuse at once; a server now queues 300 s unless told otherwise) |
| `--yield-on-request off` | the former default for `--serve` (keep the model; a server now yields on request unless told otherwise) |

## Serving and APIs

Start a single-model server:

```sh
./runner -m model.gguf --serve --port 8080 --parallel 2
```

The server is HTTP on loopback only, with no TLS or authentication. Binding to
`127.0.0.1` is an invariant rather than a default: there is no host flag,
environment variable, config key, or local-network toggle that can expose it.
Put it behind an authenticated reverse proxy or tunnel when remote access is
needed; do not forward the port directly. Host and Origin validation rejects
non-loopback authorities.

The [Caddy/Compose PoC recipe](docs/reverse-proxy.md) supplies TLS and a
bearer API key outside the engine, with an executable fixture test. It uses
Linux host networking so the proxy can reach Runner's loopback address,
rewrites upstream authority only after authentication, and leaves the
engine's listener and security model unchanged.

### Endpoints

| Method and path | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions, including SSE, tools, structured output, logprobs, and stop strings. |
| `POST /v1/responses` | OpenAI Responses translation over the same engine and tool envelope. |
| `POST /v1/completions` | Legacy raw prompt completions; `prompt` is a string or an array of token ids. |
| `POST /v1/embeddings` | L2-normalized embeddings, pooled as the GGUF declares in `{arch}.pooling_type`: the mean over every token (also when the key is absent, as on generative models), or the last token (embedding models such as Qwen3-Embedding), with the end token appended first when `tokenizer.ggml.add_eos_token` is set. A model declaring CLS or rank pooling is refused with 400 naming it. Inkling 2 Mini (`inkling2_loop`) has no embedding readout and is refused with 400 `embeddings_unsupported`. |
| `POST /v1/rerank` | Documents ranked against a `query` with no reranker model: each document is put to the served model as a question with exactly two answers (`yes`, `no`) and scored with `/v1/decide`'s exact in-context readout. `relevance_score` is P(yes) renormalized over the two answers, `logit` is log P(yes) - log P(no), and `margin` is the logit gap to the next-ranked document, so a client can tell a decisive order from a near tie. Accepts `documents` as strings or `{"text": ...}` objects, `top_n`, `return_documents`, an `instruction` replacing the default ("Judge whether the document answers the query. Answer yes or no."), and `rendering`: `chat-v1` (default; the model's own chat template, thinking off, refused for harmony's channel protocol) or `raw-v1` (`{instruction}\n\nQuery: {query}\nDocument: {document}\nRelevant:` with answers ` yes`/` no`, for base models). The `envelope` carries digests of the query, documents and instruction. The score is the served model's judgement, not a trained reranker's. |
| `POST /v1/decide` | Typed decisions read off the served model's own next-token probabilities: a state, questions with verbatim option strings, one distribution per question (`--decide FILE` is the CLI form; the contract is `src/decide.h`). |
| `POST /v1/systemone` | A Clef model's decisions, the Jev/SystemOne body: `model`, `state`, `questions` in; `answers`, `usage` and an `envelope` out ([Clef decisions](#clef-decisions-v1systemone)). Other models get `400`. |
| `POST /v1/messages` | Anthropic Messages translation. |
| `POST /v1/messages/count_tokens` | Token count for the matching Messages request. |
| `GET /v1/models` | Registered models and current residency. A single model's id is its file name (a split set's: the first part's, whichever part was given). Each entry carries `context_window`, the context the server runs at (the resident model's, else the configured `-c`), so a client plans its prompts from the server's figure rather than a default of its own; the field is absent only on a registry that has loaded nothing yet and was given no `-c`. |
| `GET /v1/capabilities` | The build (`version`, the `--version` string, `math` (`portable` or `libc`), plus `build_flavor` on a T3 build), server process ID, active model, sampling preset, optional Xyntetik agent profile, and the EFFECTIVE execution mode: `slots` (the slot count actually running) and `draft` (`requested`/`active`, the `source` when active: `model`, `mtp` or `lookup`, plus a `reason` when a requested draft was refused). `active` reflects a configured draft in at least one resident slot, including multi-slot serving, and becomes false while the target is unloaded. `mtp.consumed` likewise reflects resident engines using the head; per-request telemetry separately reports whether that request speculated. |
| `GET /v1/runner/prefix-cache` | Prefix-cache size, limits, and counters. Takes no request body and remains available while inference is active. |
| `GET /v1/runner/provenance` | What the server can vouch for about itself, in the receipt's vocabulary: `build.binary_sha256` (the executable, hashed at start), `build.commit` and `build.dirty` (the git commit the binary was built from and whether its tracked files differed from it, stamped at build time; both `null` for a build outside git), the resident `model` (`sha256` of the file, hashed in the background when something first needs it: this route, an `expect_resident` digest, or, from the load on, a server with `--record`, `--sessions` or `--kv-snapshots`; a reload of the same unchanged file reuses its digest. `sha256_state` reads `hashing` until it is known, and `changed_since_load` with the digest withheld when the file on disk no longer has the size and timestamps it had at load), the load-time OMS `signature` verdict and `envelope` state, the `adapter` and its digest (or an ordered array of `{path, sha256, scale, signature}` objects when multiple `--lora` adapters are stacked), the `profile` (device, threads, context, KV type, slots) and the effective `config`. `model` and `profile` are `null` while nothing is resident. Not an attestation: a process can only report on itself. Takes no request body. |
| `POST /v1/runner/prefix-cache/clear` | Release cached prefixes without unloading the model. Takes no request body and remains available while inference is active. |
| `POST /v1/runner/contexts` | Pin a named context: `{"id": ..., "prompt": ...}` (raw text) or `{"id": ..., "messages": [...], "tools": [...]}` (rendered by the model's template WITHOUT the assistant generation prompt, so it is exactly what a later request with the same leading messages renders first). The prompt is prefilled once and its KV snapshot pinned: no TTL, never evicted by traffic, counted in `RUNNER_PREFIX_CACHE_MB` (`507` with code `context_budget` when it does not fit beside the other pins). Re-pinning an id replaces it. A model the prefix cache does not serve is refused with `409` (`context_unsupported`), saying why: a ring KV layout, an `inkling2_loop` model (Inkling 2 Mini), whose cache is its engine's own, or a Qwen4 text export whose sparse-attention index lives beside the KV rows (at a context past the indexer's budget), which a snapshot does not carry. A recurrent model (qwen35, qwen4exp, granite hybrid, nemotron-H, and lfm2 where it runs on the device) pins on CUDA and on the Metal backend as on the CPU: the pin prefills its prompt in the shape a completion's prefill takes (all but the last token, then that token alone), and the pin and each request naming it move the recurrent state through host memory, so a request naming the context answers as the automatic prefix cache does, bit for bit (R4.48.22, R4.48.22.2). On the Metal backend a cold prefill of the same prompt is not held to those bits: its one batch takes the prefill GEMM, a tolerance class against the decode matvec (measured up to `6.7e-6` in logprobs on F32 weights, `3.5e-3` on Q4_K). A request carrying `"context_id": id` must start with the context's tokens: it is refused with `404` (`context_not_found`) or `409` (`context_mismatch`, naming the first differing token) rather than served cold, and `runner_telemetry.context` reports `{id, tokens}` beside the usual `prompt_cached_tokens`. `context_id` needs the prefix cache (`cache_prompt`/`prefix_cache` not false) and is refused with `echo`/`prompt_logprobs`. A model whose template folds the system turn into the first user turn renders nothing for system messages alone and says so. Ids are 1 to 64 characters of `[A-Za-z0-9._:-]`. |
| `GET /v1/runner/contexts` | The pinned contexts: `id`, `tokens`, `bytes`, `hits`, `age_seconds`. Takes no request body. |
| `DELETE /v1/runner/contexts/{id}` | Release one context (`404` when there is none). `POST /v1/runner/prefix-cache/clear` and `/unload` release every context with the rest of the cache. |
| `POST /v1/runner/contexts/{id}/snapshot` | With `--kv-snapshots DIR`: write context `id` to `DIR/<name>.kv` (the prefix cache's own `runner.prefix.v1` format, one entry) and `DIR/<name>.kv.json`, a `xyntetik.runner.kv_snapshot.v1` manifest naming the KV file's sha256 and size, the token count and the sha256 of the token ids, the served model's sha256 and the engine's model key, the KV type and context length, the binary's sha256, and `producer.receipt` when the body names one (`{"receipt": "receipt-<n>.json"}`, a receipt this server wrote whose chain recomputes). The manifest is chained like any record and signed with `--sign-key` (`runner attest check` verifies it). Body `{}` or `{"name", "receipt"}`; `name` defaults to the id; an existing snapshot is never overwritten (`409 snapshot_exists`). Loading is `POST /v1/runner/contexts` with `{"id": ..., "snapshot": "<name>"}`: the manifest must recompute and verify, the `.kv` bytes must be the ones it names, the model and KV type must be this server's, and the snapshot's tokens must fit this server's context, else `409` (`snapshot_record_invalid`, `snapshot_digest_mismatch`, `snapshot_model_mismatch`, `snapshot_kv_type_mismatch`). A request built on a loaded context names the snapshot in its receipt (`serve.kv_snapshot`: name, KV sha256, manifest chain hash) and replays from its prompt tokens like any other. |
| `GET /health` | Server and resident-model health, the build (`version`, `math`, and `build_flavor` on a T3 build), plus this process's `rss_bytes`/`peak_rss_bytes` (and on macOS `phys_footprint_bytes`) and cumulative `tokens_prompt`, `tokens_generated`, `generate_seconds`, `batch_steps`, `batch_sequences`, and `batch_solo_fallbacks`. |
| `GET /metrics` | The same process counters in Prometheus text exposition 0.0.4 (`text/plain; version=0.0.4`), under the `runner_` prefix, with the prefix-cache and speculation counters alongside. Always on with `--serve`, takes no request body, and remains available while inference is active. |
| `POST /v1/runner/requests/{id}/cancel` | Cancel a running completion request (chat, completions, Responses, Messages) by its response id (`chatcmpl-`, `cmpl-`, `resp_`, `msg_`, from a streamed reply's first chunk) or by the `X-Request-Id` header the client sent with it. A client-chosen id is 1 to 64 characters from `A-Z a-z 0-9 . _ : -`, sent once (`400 invalid_request_id` otherwise); an id that an active request already holds is refused with `409 duplicate_request_id`. Answered from the accept loop, so it never queues behind the request it cancels, and the reply comes once that request has stopped: `200 {"id","request_id","cancelled":true,"phase","generated"}` (`phase` is where the request was when the cancel arrived: `loading`, `starting`, `prefill` or `generate`; `request_id` is `null` for one cancelled while its model loaded, which has no response id yet). The `X-Request-Id` is taken before the request's model is swapped in, so a cancel reaches a request while its load waits or runs: in the `--wait-for-vram` queue it stops the wait unless a live client is queued behind (the rule a disconnect follows); a load already past the queue is not stopped, it finishes and stays resident, and the request ends before its prompt, answering `409` with code `cancelled`. `404 request_not_found` for an id no active request holds, including one still waiting for a slot; `504 cancel_pending` if the request has not stopped within 30 s, which a long load past the queue can cause. The cancelled request's own reply: a cut during generation keeps what was generated, with `finish_reason` `length` and `runner_telemetry.finish_detail: "cancelled"`, and its receipt records `serve.cut: "cancelled"`; a cut while the prompt was processed answers `409` with code `cancelled`. The server stays up. Takes no body. Request ids are not listed in `/health`: the server has no key of its own, so anything on loopback reads `/health`, and a listed response id would name a stored response. |
| `POST /unload` | Release resident model, draft and prefix-cache memory; the next request reloads on demand. Deferred to the next safe point while a load or generation is in flight (the reply says `"deferred":true`). Needs the registry: a server without one refuses with `409` rather than reporting a success it cannot deliver - see the residency note below. |

`GET /unload` is deliberately refused with `405`; unloading is a state change.

Chat history roles are `system`, `developer`, `user`, `assistant`, and `tool`;
`developer` is rendered as a system instruction on local templates. Every turn
must be an object with an explicit role and a string or content-part array
(assistant tool-call/reasoning turns may omit visible content). Malformed turns
are rejected with HTTP 400 rather than defaulted or removed from the prompt.
With a matching vision projector loaded, Chat Completions accepts `image_url`
parts and Responses accepts `input_image` parts. Use a base64 image data URI.
Without a projector, image requests receive HTTP 400. Unsupported file and
other unrenderable content parts also receive HTTP 400.

Legacy Completions scores the prompt teacher-forced.
`echo: true` returns the prompt in front of the completion in `text`, and with
`logprobs: N` the logprob arrays cover the prompt's tokens first, then the
generated ones; the first prompt token has nothing before it, so its
`token_logprobs`, `top_logprobs` and `top_token_ids` entries are `null`, as
OpenAI's echo spells them. A `top_logprobs` entry is a JSON object keyed by
the candidate's text, so candidates whose text is the same (a byte-level
vocabulary renders every lone partial UTF-8 byte as `�`) share one key
holding the log of their summed probability. `top_token_ids` still lists
every candidate id, and `top_token_logprobs`, aligned with it, carries each
id's own logprob, so an id-keyed comparison loses nothing. `max_tokens: 0`
scores without generating, which is the loglikelihood request an evaluation
harness sends. `prompt_logprobs: K` (0 to 20, vLLM's spelling) adds `choices[0].prompt_logprobs`: `null`, then per
position a map from token id to `{logprob, rank, decoded_token}` holding the
actual token and the top K alternatives. The prompt is fed one token at a time
from position 0 with no prefix reuse, the solo forward `--score` uses, so the
numbers are `--score`'s bit for bit; that costs one forward per prompt token.
Every logprob a response carries (`token_logprobs`, `top_logprobs`, the chat
`logprob` fields, `stop_logprobs`, `prompt_logprobs`) is the engine's f32 at
nine significant digits, which round-trips it exactly, so two runs or two
paths compare bit for bit from the responses alone.
Both are buffered-only (a stream refuses them with 400) and remain refused on
the chat surfaces, whose prompt is a render the caller did not write.

The `usage` object carries OpenAI's cached-prompt breakdown:
`usage.prompt_tokens_details.cached_tokens` on Chat Completions and legacy
Completions (buffered, and in the `stream_options.include_usage` chunk), and
`usage.input_tokens_details.cached_tokens` on Responses. It counts the prompt
tokens served from a reused KV prefix, and it is INCLUDED in `prompt_tokens`
exactly as OpenAI includes it, so a caller billing on `prompt_tokens` sees no
change. Anthropic Messages deliberately does not carry it: `cache_read_input_tokens`
describes Anthropic's own caching product, whose `input_tokens` EXCLUDES what
it covers, so reporting Runner's figure there would misstate a client's
accounting. Every surface reports the same number as
`runner_telemetry.prompt_cached_tokens`.

Buffered generation responses include `runner_telemetry` with prompt tokens
reused/evaluated, generation timing, paging counters, and structured or
speculative mode flags. `timing.prefill_seconds` and `timing.prefill_tokens`
are the prefill measured over the tokens it actually evaluated (the cached
prefix costs nothing), apart from `generation_seconds`, which has always been
the decode; a client does not need wall minus generation to tell a slow
prompt from a slow decode. The stages around it are measured too:
`timing.queue_seconds` (the wait on the accept queue for a free slot),
`timing.tokenize_seconds` (the rendered prompt through the tokenizer),
`timing.device_wait_seconds` (the wait for the device turn before prefill,
which is where a request queues behind another slot's prefill on a shared
GPU) and `timing.first_visible_seconds` (the first non-reasoning byte, from
the moment the slot took the request; `null` for a turn that produced none,
a reasoning-only or empty turn). Tool execution is the client's time, not
the server's, and is not reported. `prompt_reuse` says HOW the slot arrived at
`prompt_cached_tokens`: `extended` (the prompt continues the slot's history
verbatim), `kv` (attention rows kept up to the first differing token),
`turn_anchor` (a recurrent fold resumed where the previous chat request's
generation prompt began, see below), `turn_mark` (the same for a request
with no such boundary, resumed one token short of the previous prompt's
end), `snapshot`, `prefix_cache` (forked from the shared tier), `preamble_snapshot` (the slot's rows were loaded from a snapshot of the request's preamble, see `--kv-snapshots-auto`),
`scored_rows` (the slot held rows a scoring request wrote on the decode route, echo or `/v1/decide`'s scored tokens, and kept only the rows below them),
`recurrent_reset` (the fold could not be restored where the history
diverged, so the whole prompt was folded again), `ring_reset`, `rope_set`
(a LongRoPE model whose prompt takes the other factor set than the slot's
rows were made with: nothing is kept), `mismatch`
(the prompt differs at its first token) or `none` (`cache_prompt:false` or
a fresh slot); the server's start line carries the same word, and
`RUNNER_REWIND_TRACE=1` prints the token at which the prompt left the
history, decoded, which is what turns "0 cached" on a prompt the client
just sent into a diagnosis (it found the thought-block finding above).
`major_page_faults` comes with
`page_fault_counter`: `major` where the OS separates page-ins from disk
(POSIX), `all` where it counts soft faults too (Windows `PageFaultCount`),
so the million faults a Windows first request reports are read as what they
are, not as a disk stall. `speculative` reports whether that request used the
speculative walk, not merely whether the server has a draft loaded; logprob and
choice-logprob capture use the solo walk and therefore report it as false.
When it is true a `speculation` object follows: the `source` (`model`, `mtp`,
`lookup`, or `grammar` when only grammar fast-forward drafted), the request's
`rounds`, `drafted` and `accepted` counts (the same numbers the three
`runner_speculation_*` counters on `/metrics` accumulate across sources), and
the prompt lookup's share as `lookup_drafted`/`lookup_accepted`, so a
per-source acceptance rate is one division.
A streamed chat or legacy completions turn carries the same
`runner_telemetry` object on its `finish_reason` chunk (the opt-in
`stream_options.include_usage` chunk carries it too), so a streaming client reads what the turn was served with, its
closure and its decision summary without opting in.
`GET /v1/capabilities` reports `features.request_telemetry` as
`{"buffered": true, "streamed": true}`. Set request field `"cache_prompt": false` to bypass prefix reuse. Which
kernels read a prompt's rows depends on how they arrive: a fresh slot reads
the prompt in batches through the prefill kernels, a request that continues
a cached prefix reads only its new tokens, and on several routes the batched
and the one-token kernels add in another order (the dequantized f32 tile on
the CPU, the tensor-core routes on CUDA: [kernel routes](docs/kernel-routes.md)).
So the same request can return slightly different logprobs from a warm slot
and from a fresh one (measured on the CPU route: at most 4.7e-4 on a
Qwen2.5-0.5B Q4_K_M file, 4e-5 on SmolLM2-135M Q8_0, none on BF16), and
with `"cache_prompt": false` it reads the prompt as a fresh slot does.
Streaming clients
whose writes fail cancel generation. An orderly client socket close on any
completion surface also cancels at the next complete prefill chunk or decode
step, so an abandoned long prompt does not keep its slot busy; the probe is
non-consuming, so an alive quiet client or readable pipelined bytes are not a
cancellation signal.
An orderly close also stops `/v1/decide` and `/v1/rerank` between scoring
forwards, and `/v1/embeddings` between complete forward chunks or inputs.
The unfinished response is discarded and the slot is released for reuse.

Every generating endpoint also accepts a per-request `"timeout"` in seconds
(`0`–`86400`), which overrides `RUNNER_REQUEST_TIMEOUT` for that request; `0`
means no limit and an out-of-range value is a `400`. The bound covers the
whole request, prompt processing included: it is polled at each complete
prefill chunk and at each decode step. Expiry during GENERATION is a
truncation, not an error: generation ends, `finish_reason` is `"length"`, and
constrained output is closed to a legal document exactly as a token-ceiling
hit would be. Expiry during PREFILL has no tokens to truncate and answers
`408` instead, naming the prompt as what to shorten.

A recurrent or hybrid model (Qwen 3.5/3.8, Ornith, Granite-4 h-series,
Nemotron-H) keeps a fold over its whole prefix rather than per-position
rows, so a slot's own rewind can only resume where a checkpoint of that fold
exists. Every prefill leaves one, the turn mark. A chat, Responses or
Messages request leaves it at the last message boundary, where the
generation prompt begins: an agent client's next request, which replays the
messages, the reply as the template re-renders it and a new turn, resumes
at the mark and folds only what follows, the few tokens of the generation
prompt included. The generation prompt itself is not behind the mark
because the next request need not replay it: Qwen 3.5's opens a think block
that its history renders without, and with the mark inside it such a slot
re-folded the whole conversation on every turn, on every backend (the
2026-11-09 agent loop on Qwen3.5-4B: 70% of a CUDA turn's time was
re-prefill). The boundary is found per request by rendering the messages
without the generation prompt and requiring those tokens to be the prompt's
first; a family whose template gives none (the `[INST]` families, Phi) and
a raw `/v1/completions` prompt mark one token short of the prompt end, so a
verbatim replay resumes there. A history rewritten before the last message
boundary (a compacted tool result, an edited earlier turn) still resets the
fold. Before the mark such a slot re-folded its entire prompt on every
turn on CUDA, where the shared tier does not apply to a device-resident
fold (the 2026-09-15 OpenCode loop on Qwen 3.8 27B: 7.5K prompt, "0 cached"
every turn). The mark lives on the slot (one fold-sized copy of host RAM,
moved through PCIe on CUDA), is dropped whenever the history below it
changes, and the resumed decode is gated bit-identical to a cold one
(`tests/test_recurrent_rewind.c`, `tests/test_turn_mark.py`);
`scripts/turn-mark-check.py` runs the agent-turn shape against a live server
and records what the second turn kept.

Inkling 2 keeps the convolution histories at one prompt boundary per
server slot. A repeated prompt or a follow-up that shares that boundary
can reuse the resident attention rows. If the sliding window has evicted
a required row, the slot processes the prompt from the beginning. An
adapter disables this optimization.

With `--parallel`, NemoChonk Nano slots share the dense weights and hot
experts on CUDA and Metal when the file identity and placement match.
Each slot has its own attention cache, GDP ring, adapter buffers and
workspace. `--info fit` charges these per slot. If file identity cannot
be verified, each slot needs a separate upload and the server may need
more memory than the shared plan predicts.

NemoChonk Nano keeps its prompt boundary in a spare slot of the existing
five-slot GDP ring. The attention rows stay in place. A matching request
on the same server slot can resume at that boundary, even if a chat
client omits the previous reasoning. The mark stays on the device when
the trunk runs there. Speculative verification needs the ring and drops
the mark. With the MTP predictor loaded the slot still recomputes on
rewind. This optimization does not enable named contexts or snapshots
on disk.

Prefix reuse lives in this process only. The cache is host RAM bounded by
`RUNNER_PREFIX_CACHE_MB`. Unset, that is 512 MB raised to what one
full-context entry of the served model needs (an entry over half the budget is
not stored whole: a recurrent model's not at all), capped at an eighth of RAM,
and the server says so at startup. It is released by `POST /unload`, by
`POST /v1/runner/prefix-cache/clear`, by a `keep_alive: 0` request, and at
exit. A model swap deliberately keeps it - surviving a swap is the point of
snapshotting a prefix rather than holding a slot - and every entry is bound to
the model, geometry, tokenizer, context length and KV element type it was
taken from, so another model cannot install one. There is no on-disk warm
start: a restarted server prefills from cold. A reused prefix is
bit-identical to a cold prefill only when the two runs put each row in a chunk
of the same geometry, on any backend: a row's arithmetic can depend on its
chunk's width (the CPU's batched dots on x86 and arm64, and on Metal the GEMM
tiles from 4 rows against the identity matvec under that). So a forked
prefix's next logits stay within a bound of a cold prefill's
(`tests/test_prefix.c`, at chunks of 4 and 64, on the CPU and the device), and
a `--record` receipt of such a turn can read `DIVERGED` at a near-tie (see
`--record`).

A snapshot holds the prefix's KV, so size the budget to the prefixes you
reuse. At f16 KV a token costs 2 x layers x KV heads x head width x 2 bytes:
114 KB on Llama-3.2-3B, so a 4,000-token system prompt and tool list is
about 460 MB, and the default 512 MB holds one. Measured on an Apple M1 with
three conversations sharing such a prefix over two slots (`--parallel 2`,
nine turns): 294 s with no cache, 232 s at 512 MB, 115 s at 1,024 MB, where
the later turns ran 4.1 times faster than uncached.

`--parallel N` creates independent KV caches and thread pools while sharing
mapped weights. Threads are divided across slots. On CUDA the slots share one
device upload, and its layer split is planned for all N of them (each its own
KV cache and scratch), so every slot runs the same split; a server may put
fewer layers on the card than a single slot would, and the `gpu-split` line
says how many slots it planned for. The weights then go to the device from
the model file's mapping at the speed the storage delivers them: on a warm page
cache that is seconds and silent; on a cold file over a slow or throttled disk
it can be minutes, and after two seconds a `gpu: weights X of Y GB on the
device` line every five seconds reports the bytes placed, the rate read from
the file and the time left (an 8 GB file at 15 MB/s is nine minutes, not a
hang). Multi-model swap mode uses
one slot because only one model is resident at a time, and accepts up to 16
registered models:

```sh
./runner -m "code=qwen3-14b.gguf,fast=qwen3-4b.gguf" \
  --serve --ttl 300
```

Each request selects the registered name in its `model` field.

Residency control - `--ttl`, `POST /unload`, and the per-request `keep_alive`
(seconds; `0` unloads at the next safe point, negative pins the model) - needs
the model registry, which is not the same line as "swap mode": a single model
served with the default `--parallel 1` joins the registry as a one-entry set,
so all three work there exactly as they do for a swap set. The exception is a
multi-slot single-model server (`--parallel N` with `N > 1`): its slots hold
the model directly, with no registry to unload it from. There `POST /unload`
**refuses** with `409` and an error naming the configuration, rather than
reporting success while every byte stays resident. A completion that carries a `keep_alive` field there is
**refused** with `400` for the same reason: the field is well-formed but not
satisfiable without a registry, and `keep_alive: 0` would free nothing. A completion with no
`keep_alive` field is the normal case and is unaffected.
`POST /v1/runner/prefix-cache/clear` works everywhere and is what both
refusals point at; serve with `--parallel 1` if you need an unloadable
server.

A client of a server it does not manage can ask for the opposite guarantee:
that its request is served by the load it already looked at, or not at all.
`/health` and `GET /v1/runner/provenance` carry `load_generation`, a count
of the loads this process has made; it moves on every load, reload and swap,
and an unload leaves it alone. A generation request may carry

```json
"expect_resident": {"load_generation": 3, "model_sha256": "<64 hex>"}
```

with either field or both. The server checks it under the lock every load,
unload and swap takes. When what is resident is something else, or nothing,
the request is **refused** with `409` and `resident_mismatch`, and the
refusal changes nothing: no model is loaded or swapped and a pending unload
stays pending. While the model file's digest is still being taken, or after
the file changed on disk, a `model_sha256` expectation is refused with
`resident_identity_unknown` rather than guessed. A request without the
field behaves as before, loading on demand.

**A client that reads a speculative stream too slowly is cut off.** On a GPU
server with `--parallel` above 1 and speculation on (`--draft`, or
`RUNNER_GRAMMAR_FF`), a generation keeps the device for its whole length, so
its stream is queued rather than waited on: a client that stops reading cannot
stop the other slots. **Limit:** the queue holds 4 MiB a stream. A client that
far behind is cut off, and the generation stops. It then receives everything
queued, followed by its surface's own terminator, so it is told rather than
left waiting:

- OpenAI surfaces: a final chunk with `finish_reason: "error"` and
  `runner_telemetry.finish_detail: "client_too_slow"`, then `data: [DONE]`.
- Responses: `response.incomplete` with reason `client_too_slow`.
- Anthropic: an `error` event whose `runner_telemetry.finish_detail` is
  `client_too_slow`.

The text is partial and should not be read as an answer. The server log says
`client cut off for being too slow`. A slow client under the limit gets every
byte, and ties up only its own slot until it has them. A stream on plain
decoding has no queue and no such limit, because it never holds the device
while it writes. A reading client's speculative generation still keeps the
other slots waiting for its length; this limit does not change that.

### Health and metrics

`/health` lists what each busy slot is doing, because a reply's headers are
only sent once prefill is over and a client waiting on a long prompt cannot
otherwise tell prefill from a hang:

```json
"requests": [{"slot": 0, "phase": "prefill", "prompt_tokens": 4190,
              "prompt_done": 1024, "generated": 0}]
```

`phase` is `loading` (its model is being swapped in, waiting in the
`--wait-for-vram` queue or loading; the token counts are 0), `prefill` or
`generate`; `prompt_done` counts the prompt tokens
already in the cache (reused ones included) and advances a batch at a time.
An idle server lists nothing. A request whose client closed its connection
leaves the list when the server has actually stopped working on it, which is
the confirmation the closed socket cannot give; with one request in flight,
`"requests": []` and `"active_requests": 0` mean the compute is free.

`/health` also carries what a supervisor needs to budget several runners on
one machine. `rss_bytes` is this **process's** resident set - weights, KV
cache, activations and allocator overhead together - which is the number a
machine is sized against and which no per-mapping measure accounts for;
`peak_rss_bytes` is its high-water mark. On macOS `phys_footprint_bytes` stands
beside them: the kernel's physical footprint for the process, the figure
Activity Monitor and `footprint` show. It counts what the resident set leaves
out, the GPU driver's memory for the process (Metal's buffers, the KV cache
among them) and its compressed pages, and leaves out clean mapped pages the
resident set counts, such as weights read from the file; neither contains the
other. On Metal it is the number that shows a device-memory leak: a serving
process has read 13 MB resident at a 638 MB footprint, 598 MB of it Metal. The
field is absent on Linux and Windows, which have no one figure that adds device
memory to RAM; their GPU memory is reported apart. `tokens_prompt`, `tokens_generated`
and `generate_seconds` are cumulative monotonic totals across every API
surface. `batch_steps` and `batch_sequences` count only decode microbatch
steps that actually ran batched on the device (width >= 2) and the sequences
evaluated inside them, so `batch_sequences / batch_steps` is the mean batched
width over your own window; both stay `0` whenever microbatching is off (a
single slot, swap mode, CPU route, or a declined model). Solo sequence decode
steps (width-1 rounds, sequential fallbacks on declined models or after a
runtime GPU failure, and speculative verify rounds) increment
`batch_solo_fallbacks` instead (one per solo sequence decode step or verify
round). When `--parallel` > 1 declines microbatching, the startup banner
prints `batching off (<reason>)` instead of `continuous batching`, and both
`GET /v1/capabilities` (`batching.engaged`, `batching.reason`) and
`GET /metrics` (`runner_batch_engaged` gauge and its `# HELP` line) expose the
same status and decline reason (naming every distinct tensor type lacking a
batched kernel, e.g. `Q2_K, IQ1_M`). On CUDA microbatching stays off for a
model whose weights use a quantization the batched path has no bitwise-identical
kernel for - a batched step must return, per sequence, the bits a lone step
would have, so such a model decodes its sequences one at a time rather than
batching them into different numbers. The current CUDA
microbatch loop covers gated dense transformer layers, supported Qwen3.5
mixer layers, fully offloaded Gemma-4 dual-branch MoE layers, and compatible
separate gate/up/down sparse experts such as Mellum 2.1. Gemma-4 batches its
dense branch and the standard sparse path batches the router and any
compatible shared expert. Sparse expert dispatch retains the solo expert
kernels and slot-order sum, including the mixed Q5_0 and Q8_0 down banks
in Mellum. The device router supports softmax with or without selected-weight
renormalization; routers requiring sigmoid, selection bias, expert groups
or weight scaling stay on their existing host path. Banks requiring host
experts, eager or split routing, route trace or replay, or unsupported
per-layer embeddings use sequential forwards. Other incompatible MoE,
unsupported recurrent, NoPE, attention-gated and ungated xIELU models
continue to use sequential GPU forwards. Fully offloaded CUDA slots with
the same startup `--lora` adapter and effective scales can share a decode microbatch.
The batched projections apply the same adapter deltas as solo decoding,
including the supported Qwen3.5 mixer projections. Slots with different
adapter bindings or scales decline batching; a binding changed after batch
creation uses sequential forwards for affected steps. MoE models with LoRA
adapters use sequential forwards. Per-request adapters remain CPU-only.
Metal's LoRA route still uses sequential forwards. Within
the covered family F32, F16, BF16, Q8_0, Q4_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS,
MXFP4 and the codebook i-quants (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S)
batch; the rest (Q2_K, Q2_0, Q4_1, Q5_0, Q5_1, IQ4_NL, the IQ1 types, NVFP4) do
not.

Those are deliberately raw counters rather than a tokens-per-second field: a
rate needs an averaging window, and the runner has no business choosing one for
a consumer whose window differs. Difference them over your own interval. The
endpoint does not count its own requests, so polling it on a timer does not
show up as work.

`GET /metrics` answers the same facts in Prometheus text exposition 0.0.4, so a
monitoring stack ingests them without a translator. Every name carries the
`runner_` prefix and every sample is preceded by its own `# HELP` and `# TYPE`:
`runner_requests_total`, `runner_prompt_tokens_total`,
`runner_prompt_cached_tokens_total`, `runner_generated_tokens_total`,
`runner_generate_seconds_total`, `runner_batch_steps_total`,
`runner_batch_sequences_total`, `runner_batch_solo_fallbacks_total`, the six
`runner_prefix_cache_*` counters and their three gauges, the three
`runner_speculation_*` counters, and the gauges `runner_batch_engaged`,
`runner_active_requests`, `runner_resident_memory_bytes` and
`runner_peak_resident_memory_bytes`, and on macOS `runner_phys_footprint_bytes`
(the footprint above). It is on whenever `--serve` is, needs no
flag, and computes nothing: there is no hit-rate and no tokens-per-second here
for the same reason `/health` has none. Like `/health` it does not count its
own requests, so a scraper on a timer does not measure itself.
`GET /v1/capabilities` reports it as `features.prometheus_metrics`.

Note for existing dashboards and log parsers: earlier releases incremented
`runner_batch_steps_total` and `runner_batch_sequences_total` (and `/health`'s
`batch_steps` and `batch_sequences`) on every scheduler round, including
single-sequence rounds and sequential fallbacks on declined models, and printed
`, continuous batching` in the startup banner whenever `--parallel > 1`. Those
two counters now advance only on multi-sequence device microbatch steps
(width >= 2), so dashboards built on the old meaning will see them drop to `0`
on declined or single-stream workloads; monitor `runner_batch_engaged` and
`runner_batch_solo_fallbacks_total` (one per solo sequence decode step or
speculative verify round) alongside them. When microbatching is declined on
`--parallel > 1`, the startup banner now prints `, batching off (<reason>)`
instead of `, continuous batching`.

### Server environment

These environment variables are operator controls rather than hidden feature
switches. A `RUNNER_` variable this binary does not read is named once on
stderr at startup (`warning: RUNNER_GPU is not a Runner switch; ignored`) and
changes nothing: not the output, not the route identity of persisted rows, not
a training record.

| Variable | Default | Purpose |
|---|---:|---|
| `RUNNER_MAX_QUEUE` | `512` | Lower the fixed admission queue capacity. |
| `RUNNER_REQUEST_TIMEOUT` | `0` | Default generation wall-clock limit in seconds; `0` disables it. |
| `RUNNER_PREFIX_CACHE_MB` | unset: `512`, raised per loaded model | Host-RAM budget for shared prompt prefixes; `0` disables storage. Unset, each model a server loads raises it to hold one of its own full-context entries under the half-budget rule (twice the entry), at most an eighth of the RAM the process may use; set, it is used as given. |
| `RUNNER_PREFIX_CACHE_TTL` | `600` | Prefix idle lifetime in seconds. |
| `RUNNER_TTL_POLL_S` | `5` | How often the idle reaper checks `--ttl` and `--yield-on-request` (seconds, `0.05` to `3600`). A TTL expires within one poll of falling due. The test suite sets it low so reload gates do not wait five seconds per expiry. |
| `RUNNER_REPEAT_COUNT` | unset | `1` counts exact repeats for `/metrics`: per request one 64-bit fingerprint of the model, the rendered prompt, the sampling settings, the seed and the token cap, held in memory (at most 65,536) and never written; no content is kept. `runner_repeat_requests_exact_total` counts the requests seen before, and `runner_repeat_requests_cacheable_total` those of them that were greedy or seeded. The evidence an answer cache would need first. |
| `RUNNER_MOE_PREFETCH` | per-machine auto | Compatibility fallback for `--moe-prefetch`; the CLI flag has precedence. `0`/`off` disables it and other non-empty values enable it. |
| `RUNNER_ALLOW_UNKNOWN_ARCH` | unset | Admit a GGUF whose `general.architecture` this binary does not implement, running it through llama-style math. Unset, such a file is refused at load. Set, the load is attempted and a warning says the output may be silently wrong. Experimental, not a supported configuration. |
| `RUNNER_ALLOW_UNVERIFIED_QWEN4` | unset | Set to `1` for developer tests that run a Qwen4 text export where it is not checked against the publisher's reference: a geometry other than a checked one, on any route, or a device backend without checked QSA. A checked geometry runs on CPU and CUDA up to 33,215 tokens without it. By default unchecked loads are refused, and `--info fit` reports the gate beside its memory estimate. |
| `RUNNER_QWEN4_METAL` | unset (auto) | On macOS 15 or later, unset selects Metal for Qwen4 text exports under `--gpu auto`. Set to `0` for CPU inference or `1` to request the hybrid route explicitly. Remove this compatibility switch after migration to `--gpu auto` and `--gpu off`. |
| `RUNNER_QWEN4_METAL_CPU_ORDER` | `0` | Set to `1` for Metal projections, DeltaNet recurrence and attention products in CPU reduction order for the same scoring mode. The CPU computes beta, decay and attention softmax. Use f16 or f32 KV for this mode. This can be slower. The diagnostic `check` also compares each device projection with the CPU and fails on a bit mismatch. CPU int8 activation paths and batched scale companions are unsupported in this mode. |
| `RUNNER_QWEN4_CTX_CAP` | 33215 | A developer switch for tests: the context a Qwen4 text export's sparse attention is admitted to on checked routes (CPU and CUDA). The default is the longest context checked against the publisher's reference so far; a result claims no context that was not run. |
| `RUNNER_ATTN_BATCH` | on | CPU prefill attention runs a batch's rows in one thread-pool pass over (query row, head) items, instead of one pass per row. Bit-identical either way (each row and head computes in the same order); `0` restores the per-row passes, for an A/B. Measured on a 64-core Threadripper with Qwen3-0.6B Q8_0 on a shared, loaded host: the attention stage of a 588-token prefill at 16 threads took 1.3 s against 3.7 s, where the per-row passes had stopped gaining past 4 threads; end to end, interleaved 512-token rounds read 1.0x to 1.4x. |
| `RUNNER_VRAM_PRIORITY` | `0` | Baseline for `--vram-priority`; the flag overrides it. |
| `RUNNER_TEST_SESSION_WRITE_UNRESUMABLE` | unset | Test-only. `1` lets `--session-out` write an image for a model this binary will NOT resume (`--resume` refuses it, with the switch or without), as 1.22.0 and 1.22.1 did; it exists so the tests can hold `--resume`'s refusal of such images. Never set it to keep a session. |
| `RUNNER_TEST_CGROUP_ROOT` | unset | Test-only. Read cgroup limits from this directory as if it were the process's own cgroup, on any platform, instead of `/sys/fs/cgroup` on Linux and none elsewhere. `tests/test_caps.py` points it at fixture trees; nothing else should set it. |
| `RUNNER_VRAM_REGISTRY_DIR` | the platform runtime dir | Where the cross-process VRAM ledger files live, one per GPU. Point every cooperating runner at the same directory when the default runtime directory is not shared between them (containers, service accounts); the tests use it to isolate a ledger. |
| `RUNNER_KV_RING` | unset | Override [`--kv-ring`](#cli-kv-ring): `1` or `on` gives sliding-window layers only the KV rows they can read, `0` or `off` keeps the flat cache, `auto` is the flag's default rule (on when the weights and the flat cache do not fit). On gemma-3-4b at `-c 32768` the ring takes the cache from 4563 MB to 800 MB, within 1% of the theoretical floor. Output is unchanged, gated as bit-identical `--score` logprobs and server continuations against the flat cache across many ring wraps on the CPU, CUDA (`kv_slot()`; an RTX 3070 at a partial split and a full offload, 2121 scored positions each, max \|Δlogprob\| exactly 0) and Metal (`kv_row_off`) paths (`tests/test_kv_ring.py`, mutation-proven). Rewind and the prefix cache resume from what the ring still holds ([the rule](docs/kv-ring.md)). Dense and full-attention-only models ignore it. |
| `RUNNER_POPULATE` | `cached` (Linux) | Linux only (R18.13). After binding weights, prefault host-used weight ranges into process page tables with `madvise(MADV_POPULATE_READ)` (falling back to a page-stride read loop on Linux < 5.14) to protect mapped weights under multi-gen LRU (`mglru`); under the classic two-list LRU (`classic`), an idle model under tight reclaim loses mapped pages at roughly the same rate as unpopulated loads (measured limit on LFM2.5-8B-A1B Q4_K_M: under MGLRU, `main` dropped to 0.613 resident / 4,987 first-prompt major faults / 4.56 s while `cached` held 1.000 / 0 / 0.77 s; under classic LRU, `cached` read 0.621 / 4,971 with `smaps` Rss 4,917 to 3,054 MB). Default (`cached`, unset, `1`, `on`): runs `mincore(2)` first and populates only contiguous runs already resident in the page cache (zero new disk I/O, no `MADV_SEQUENTIAL` toggle). Per Linux kernel commit `134fca9063ad` (`can_do_mincore`), when the caller neither owns the file nor has write permission (e.g., a root-owned read-only model), `mincore` is untrusted, so `cached` skips the pass, stays lazy, states why on the load line, and never falls back to `full`. Set `RUNNER_POPULATE=full` to opt into a blocking full populate (`MADV_SEQUENTIAL` + `MADV_POPULATE_READ` + `MADV_NORMAL`; note that `full` measured slightly worse under classic LRU on one run: 5,829 vs ~4,900 major faults), or `RUNNER_POPULATE=0` / `off` to disable. Prints a load line naming the kernel's LRU mode from `/sys/kernel/mm/lru_gen/enabled` (`populate: <mode> [mglru|classic], <mapped> mapped, <lazy> lazy (<sec> s)`). Skips the GGUF header prefix, header-only paths (`--info`), device-uploaded weights (full CUDA, Metal, and Inkling 2 CUDA), oversubscribed or cgroup-tight models (gated against the tighter of host `MemAvailable` and cgroup v2 `memory.max`/`memory.high` or v1 `memory.limit_in_bytes` headroom), `--mlock`, `--moe-prefetch`, and repeat `--parallel N` slots (populated once per loaded file). Under `--cpu-moe` (generic CUDA and Inkling 2 CUDA), populates only the host-computed expert stacks (excluding `RUNNER_MOE_HOT` experts on VRAM) and any CPU-side layers. No-op on macOS and Windows. |
| `RUNNER_TOK_REPAIR` | on | BPE tokenizers (R4.50.13). At load, demotes any `CONTROL`-typed token (excluding `bos`, `eos`, `unk`, and declared `eog_token_ids`) whose string is a merge output in `tokenizer.ggml.merges` to `USER_DEFINED` (fixing conversions such as `LiquidAI/LFM2.5-350M-GGUF` where non-special added words `64011` `"Mathias"` and `64014` `"python"` were typed `CONTROL`, hiding them on decode and masking them in JSON/schema mode while keeping match-first encode parity). Prints a load line naming each repaired id and string and records `profile.route.tok_repair` on receipts. Set `RUNNER_TOK_REPAIR=0`, `off`, or `false` to keep the raw GGUF token types. Under `--verify`, the record's `profile.route.tok_repair` wins over this variable so pre-fix receipts replay without repair and repaired receipts replay with it. |
| `RUNNER_INKLING2_CUDA` | unset (on) | Inkling 2 Mini only: unset or `1` runs the fast weight route on CUDA under `--gpu auto` when a usable GPU is present (`0` forces CPU; `RUNNER_INKLING2_ROUTE=reference` always stays on the CPU). At `-c >= 32768` (`32k`) without an explicit `--kv`, Runner auto-selects `q8` KV rings. Fit may keep expert stacks on the host (as `--cpu-moe`) or select CPU with a reason; eligible whole-device files decode on the resident device step (`step=on`) by default, while active `--lora` / `--adapter` updates run on the CUDA device via `k_ink2_lora_a` and `k_ink2_lora_b` on the per-op device route (`step=off`). A device operation failure refuses the instance's later forwards. [Placement and limits](#inkling-2-mini). |
| `RUNNER_INKLING2_METAL` | unset (auto) | On macOS 15 or later, unset selects Metal for the fast Inkling 2 Mini text route under `--gpu auto`. Set to `0` for CPU inference or `1` to request Metal explicitly. Remove this compatibility switch after migration to `--gpu auto` and `--gpu off`. |
| `RUNNER_INKLING2_CUDA_DENSE_RB` | unset (on) | Inkling 2 Mini on CUDA only: the prompt's dense Q6_K products in one row-blocked launch, every output bit kept. `0` turns it off and says so once at load; unset, empty or `1` leaves it on. [Kernel routes](docs/kernel-routes.md). |
| `RUNNER_INKLING2_CUDA_DECODE_WIDE` | unset (on) | Inkling 2 Mini on CUDA only: the wide decode attention core over a q8 ring, every output bit kept. `0` turns it off and says so once at load; unset, empty or `1` leaves it on. [Kernel routes](docs/kernel-routes.md). |
| `RUNNER_INKLING2_CUDA_DENSE_GROUP` | unset (on) | Inkling 2 Mini on CUDA only: the five independent decode projections grouped in one launch, every output bit kept. `0` turns it off and says so once at load; unset, empty or `1` leaves it on. [Kernel routes](docs/kernel-routes.md). |
| `RUNNER_INKLING2_CUDA_UPLOAD_MERGE` | unset (on) | Inkling 2 Mini on CUDA only: a decode step's uploads merged where they share a buffer, every output bit kept. `0` turns it off and says so once at load; unset, empty or `1` leaves it on. [Kernel routes](docs/kernel-routes.md). |
| `RUNNER_INKLING2_ROUTE` | `fast` | Inkling 2 Mini (`inkling2_loop`) only: `fast` keeps every weight in its file format, decoded at use, with float32 activations and the CPU kernels' vectorized sums (the file plus the cache in RAM); `reference` selects the serial float32 engine of the admission, bit for bit the publisher-checked order, for fidelity work (the matrices decoded to float32 once, an expert cache). Anything else refuses the load. A training load (`--train`, `--train-dpo`, a training record's replay) takes the reference route whatever this says, since the LoRA backward reads float32 matrices, and says so. `--info fit` names the route. |
| `RUNNER_INKLING2_EXPERT_CACHE` | `4G` | Inkling 2 Mini (`inkling2_loop`) on the reference route (`RUNNER_INKLING2_ROUTE=reference`) only: the bytes of decoded float32 experts its engine keeps between tokens (suffix `K`, `M` or `G`, powers of 1024; `0` decodes every expert on use). The cache changes speed, never a logit: every Nth hit is compared with a fresh decode. `--info fit` counts it. |
| `RUNNER_INK2_DECODE_FUSE` | on | Inkling 2 Mini fast route. On CPU, independent projections and selected experts share thread-pool barriers. During single-token decode on Metal, independent projections share a command buffer within each attention, message or expert stage. Each product keeps its own kernel and output range. Products run separately on their original backends if any weight in a group is on the host, the weights belong to different device instances or the group exceeds staging space. A failed submission fails the forward. Set `0` to restore separate barriers and submissions. Read once at first use. Tested in `tests/test_inkling2_fast.c` and `tests/test_inkling2_cuda.c`. |
| `RUNNER_INKLING2_ACT8` | unset | Test-only, the fast route's control: `1` quantizes every activation row to 8 bits before each product, as llama.cpp's CPU kernels do, so the gate can show the fidelity bar detects that loss. Never for use. |
| `RUNNER_INKLING2_ROWS` | unset | Test-only: append every Inkling 2 Mini forward's full float32 logits rows to this file, for the bit-for-bit comparison against the engine's read harness, and one line a chunk to `FILE.threads`: the thread count and what the engine's pool did (loops split over more than one thread, the threads the last one ran on). |
| `RUNNER_METAL_FUSE` | on | Decode-path kernel fusion, up to the attention-front megakernel: norm + Q/K/V (Q8_0/Q4_0/Q4_K/Q6_K rosters) + qk-norm + rope + KV-store as ONE dispatch, whole heads per threadgroup, the normed row staged in threadgroup memory; plus rope+store, residual-add+rmsnorm and MoE gate+up+activation fusions on the paths the megakernel does not cover. −52% dispatches per token; +5–6% decode on the 120B and 30B, byte-identical. The post-FFN residual add rides the MoE expert sum on layers where it isn't already deferred into the next norm. The megakernel admits MoE models only — it recovers dispatch-chain latency, and a fast dense model is matvec-bound and measured slower under it (`RUNNER_METAL_FRONT=all` lifts that for tests; `RUNNER_METAL_FRONT=0` disables just the megakernel while keeping the other fusions, the isolation lever the q4_0 contraction hunt was run with). Every fused kernel reproduces the unfused arithmetic element for element — **byte-identical**, gated across a six-architecture roster in `make test` (`test-metal-fuse`). q8 KV, NoPE layers, sandwich norms and the gemma dual branch keep the unfused path automatically; `0` restores it everywhere. |
| `RUNNER_METAL_MOE_MM` | on | Grouped simdgroup-MMA MoE prefill (default): per-expert GEMM tiles over gathered token columns, float-staged operands, +21-31% measured prefill on 30B/120B-class MoE, decode untouched. Judged by the house fidelity bar (`test-moe-mm-ab`), not byte identity — top-k routing flips near-ties under any reassociation, so `0` restores the matvec path and is pinned by every byte-identity gate; `half` selects the half-staged comparison arm. Dense models unaffected. |
| `RUNNER_CPU_MOE_DEFAULT` | unset/on | CUDA (R3.43a.2). A GPU load of a `nemotron_h_moe` file that names no `--cpu-moe` keeps its experts and their routing on the host and runs the rest on the device (its router has no device kernel). `0` runs such a file on the CPU instead, the earlier default. |
| `RUNNER_MOE_HOT` | unset | Experimental, opt-in, CUDA (R3.30). A file of `layer expert` pairs, one a line (`#` starts a comment), naming the experts of `--cpu-moe` host layers to keep in a device hot bank, sized by the file. A host layer with experts listed runs mixed: the device norms and routes, runs the listed experts' gate, up and down on the bank with the fused path's kernels, and the host runs the rest with the CPU path's own expert function at the same time; the slots are summed on the device in the router's order. **Limits:** v1 covers the plain top-k SiLU expert FFN only (no shared expert, expert biases or scales, dual branch or hyper-connections, at most 256 experts a layer); anything else, a malformed file, or the knob without `--cpu-moe`, is refused at load. The file comes from a routing trace (`RUNNER_MOE_TRACE`): it is fitted to the text the trace saw, and its gain is the measured one for one file on one card, not a property of the knob. Measured: Mellum2.1-12B-A2.5B-Thinking Q8_0 on an RTX 3070 with 768 slots (5.07 GB) from six traced prompts, warm decode in one long-lived process on a prompt the trace never saw at 1.52x `--cpu-moe auto` (40.69 against 26.75 tok/s, medians of three interleaved rounds). The first request in a process reads 26 to 33 tok/s while it pages the mapped file in; the 1.96x published earlier (27.82 against 14.19) was a fresh-process reading ([report](docs/compat-reports/r3.30-moe-hot-placement-2026-11-04/README.md)). With every expert of a layer listed, the scores are `--cpu-moe 0`'s bytes; a mixed layer's sum is neither placement's bytes and is within gpu-identity's tolerance (`tests/test_moe_hot.py`). `RUNNER_MOE_HOT_PROF=1` prints, at exit, each mixed layer's time per call: `route` (router, sync, read-back, remap), `host` (the host experts), `wait` (the sync after both), `fill` (the host terms' upload and the sum), and its hit share. The host copies of the experts held on the device are given back to the OS after the upload (the load prints how many): on Mellum 2.1 Q8_0's 768-slot hot file, one Windows host, the working set after warm decode read 5.39 GB against 10.44 GB. A RAM change, not a speed claim; the load itself still peaks at the full size. |
| `RUNNER_MOE_KV_LEND` | unset (`off`) | Opt-in, CUDA (`--cpu-moe`). Set to `1` or `on` to lend unused high-position rows of resident flat GPU KV caches (`g->kc` and `g->vc`, above a 256–2,048-row protected prefix) to host-resident `--cpu-moe` MoE layers (`<= 256` experts/layer, plain softmax/norm top-k SiLU expert FFN, including ungated and scalar-sigmoid-gated shared-expert models) without allocating extra VRAM buffers. Lent experts pack at 256-byte alignment across all offloaded flat KV layers' tails in round-robin layer order, evict in LIFO watermark order before any `kv_upload` or attention write touches their rows, and refill on sequence reset or rewind (`RUNNER_TEST_MOE_KV_LEND_MIN_ROWS` is a test-only seam overriding the protected row floor). When every expert of the offloaded layers fits in the lent KV tail (without a host shared expert), scores match `--cpu-moe 0` byte for byte; mixed CPU/GPU sums and mid-sequence watermark transitions stay within `gpu-identity` float32 tolerance (`tests/test_moe_hot.py`). |
| `RUNNER_NC_KV_LEND` | unset (`on`) | NemoChonk (`sm_120+` CUDA) only: paginate trunk Sparse-MQA FP8 K/V/scales — and 1-layer BF16 MTP Sparse-MQA K/V when `--draft mtp` is bound — in `16,384`-token slabs (`66 MiB` plain, `82 MiB` with `--draft mtp`) and share one refcounted elastic GDDR7 pool across sibling `--parallel N` slots between active KV slabs (top-down, overflowing to zero-copy pinned host RAM past GDDR7 capacity) and pinned double-buffered async GPU warm-expert rungs (bottom-up, with O(1) LIFO eviction across 16K boundaries and rewind/reset refill), `0-ULP` bit-identical to flat Sparse-MQA. Set `0` or `off` to keep the legacy flat MQA arena and static warm split. |
| `RUNNER_NC_VRAM_FLOOR_MIB` | `640` | NemoChonk (`sm_120+` CUDA) only: integer MiB of discrete GPU memory kept untouched as a driver/desktop safety floor (`0` to `8192`) when sizing the opportunistic GDDR7 elastic KV-to-MoE pool (after accounting for `--reserve vram`, OS video-memory budgets, and sibling server slots). |
| `RUNNER_NC_WARM_PROMOTE` | unset (`on`) | NemoChonk (`sm_120+` CUDA) only: dynamic per-block Clock/frequency warm-expert promotion inside the elastic GDDR7 warm pool on single-slot runs (`0-ULP` bit-identical to static warm placement and CPU VNNI evaluation across solo and Tensor Core batched forwards). Set `0` or `off` to keep the initial contiguous warm-expert rung assignment static between KV watermark transitions. |
| `RUNNER_CUDA_HEAD_FAST` | unset (`on`) | CUDA only: non-mutating device head readout (`4`-byte exact `fp_argmax_f32` Argmax for greedy decoding and `512`-byte exact Bitonic Top-64 for unconstrained `temp == 1.0, top_k <= 64` sampling) across generic identity-head models, `inkling2_loop`, `nemochonk`, and device MTP drafting, preserving raw device logits for lazy host fallback whenever filters, penalties, logprobs, reasoning samplers, or diagnostics require full vocabulary vectors. Set `0` or `off` to force full-vocabulary `float[n_vocab]` host copies on every step. |
| `RUNNER_CUDA_HEAD_TOPK` | unset (`off`) | Opt-in, CUDA only: extend `RUNNER_CUDA_HEAD_FAST`'s `512`-byte Bitonic Top-64 device readout to unconstrained `temp != 1.0` (`1 <= top_k <= 64`, `repeat_penalty == 1.0`) sampling. Off by default so `temp != 1.0` seeded runs retain exact host `-ffast-math` reciprocal tie-breaking. |
| `RUNNER_CUDA_TC_DECODE` | unset (`off`) | Opt-in, CUDA (`sm_80+`): route both single-token (`batch == 1`) solo decode and small-batch (`W = 2..8`) speculative verify through unified register-B Tensor-Core GEMMs (`k_stage_xh_sb` + `k_gemm2_sb_80_*` and `k_gemm2_moe_sb_80_*`), preserving `0-ULP` column parity between `W = 1` solo decode and `W = 2..8` speculative verification. Off by default so default solo decode retains scalar GEMV identity while non-verify small batches (MTP draft tiles, short prompts, tail tiles) take `k_gemm2_sb_80_*` automatically. |
| `RUNNER_CUDA_ATTN_DEC_TC` | unset (`on`) | CUDA (`sm_80+`): Tensor-Core GQA-16 grouped FlashDecoding (`k_attn_dec_gqa16_tc_80` / `_seq`, `mma.m16n8k16.f32` with dual-FP16 Q & P) for `head_dim == 128` and GQA ratio `>= 8` across `f16`, `q8`, `fp4`, and `k8v4` KV caches on quantized models, matching solo decode, speculative verify, and slot microbatch bit for bit (`0-ULP`). Set `0` or `off` to keep scalar `k_attn_dec_gqa`. |
| `RUNNER_SPEC_ALWAYS` | unset (`off`) | Speculative decoding (`--draft`, `--mtp`, `--draft-lookup`): set `1` or `on` to keep speculation active on every round and disable the online EMA `tok/ms` throughput governor (which otherwise auto-pauses drafting for 32-token intervals when low-acceptance rounds measure net-slower than solo decoding; also disabled automatically during `--record`, `--verify`, and `--receipts`). |
| `RUNNER_SPEC_TREE` | unset (`off`) | Opt-in, dense-KV speculative decoding (`--draft`, `--draft-lookup`, `--mtp` on CPU and full-offload CUDA): set `1` or `on` to draft and verify multi-sibling prefix tries (`W <= 16` nodes per verify pass) using branch-private physical KV slots, `0-ULP` ancestor-mapped FlashDecoding, exact SpecInfer sequential residual rejection (`temp > 0`), and selected-ancestry KV compaction (`0-ULP` multi-turn continuation). Automatically falls back to linear speculation on recurrent, QSA, Inkling 2, NemoChonk, partial offload, or Metal routes. |
| `RUNNER_CUDA_VMM` | unset (`off`) | Opt-in, CUDA (`cuMemCreate` / `cuMemMap`, dynamically querying device allocation granularity via `cuMemGetAllocationGranularity`): back resident flat KV caches and KV-to-MoE lent expert pools (`RUNNER_MOE_KV_LEND=1` on generic `--cpu-moe`, and NemoChonk `sm_120+` elastic GDDR7 pools) with single-owner physical VMM handles under stable virtual address reservations so KV virtual pointers stay invariant across dynamic page remaps and `--info fit` charges physical pages once (`RUNNER_TEST_CUDA_VMM_FAIL_AT` is a test-only fault-injection seam). |
| `RUNNER_MOE_WARM_SHARE` | unset (`off`) | Opt-in, CUDA (`--cpu-moe` and NemoChonk `sm_120+`): fraction (`0.0` to `0.90`; `1` or `on` = `0.20`; `auto` = calibrated `FreeToken` split $q^\star = \text{clamp}(B_{\text{PCIe}} / (B_{\text{PCIe}} + B_{\text{Host}}), 0.05, 0.85)$ measured once per device via pinned H2D vs host read bandwidth, `0.20` fallback) of routed host/warm MoE expert groups streamed asynchronously onto a secondary non-blocking CUDA stream overlapping CPU thread-pool execution (`0-ULP` bit-identical on NemoChonk `sm_120+`, and within `gpu-identity` float32 tolerance on generic `--cpu-moe`; `RUNNER_TEST_MOE_WARM_SHARE_FAIL_AT` is a test-only fault-injection seam). |
| `RUNNER_VISION_CACHE_MB` | `128` | Multimodal (`--mmproj`): maximum MiB per loaded vision encoder reserved for the thread-safe LRU cache of immutable post-projector `runner_vision_embed` tensors keyed by SHA-256 over image RGBA pixels, geometry, preprocessor parameters, active backend, and Vision LoRA epoch/scales. Set `0` to disable caching; requests with `"cache_prompt": false` and active training runs bypass the cache automatically. |
| `RUNNER_DEBUG_ROUTE` | unset/off | Print one stderr line describing the route a forward actually took whenever it changes, written after the forward, so a device forward that fell back is reported on the CPU it finished on: `backend` and `device`, the layer `split`, `experts_on_host` under `--cpu-moe`, `moe_hot` (the expert slots `RUNNER_MOE_HOT` holds on the device), the `rows` and `path` (`solo`, `batch`, `keep` for speculative verification, `mtp`, `micro` for a slot microbatch), the `kv` type, the `weights` types by share, the CPU's activation (`cpu_act`: `f32`, with `+int8-prefill` appended under `RUNNER_CPU_I8_PREFILL` and `+int8k-decode` under `RUNNER_CPU_I8K`), the backend's own selections (CUDA `graph`, `tc`, `q8x`, `i8`, `small_batch`, `moe`; Metal `fusion`, `mm`, `mv`, `attn`, `moe_mm`, `tensor`), the reason for a CPU `fallback` when a GPU was asked for, the `build` with its codegen flags, and every `RUNNER_*` variable set (`tuning`; a name containing KEY, TOKEN, SECRET or PASS shows only that it is set). Off, a forward costs two stores and a compare. `--bench-json` reports the run's record as its `route` object. |
| `RUNNER_DEBUG_TIME` | unset/off | Print the forwards' CPU wall time per block stage at the end of a run, summed over every forward: `ple`, `hc_mix`, `attention` (the mixer through its post-norm, so the Q/K/V and output projections are inside it), `deltanet/ssm`, `moe_route`, `experts`, `shared_expert`, `dense_ffn`, `hc_combine` and `head`, each with its share of the total. Under `attention` an `attn core` line times only the scores, softmax and values pass, the part an attention kernel can change. CUDA and Metal time their phases with their own profilers. Off, a stage costs one cached flag test. |
| `RUNNER_MOE_LIMB` | unset (on where it applies) | CUDA only: gemma-4's Q4_0 routed expert products through int8 activation limbs (the `moe-limb` route), the default for a gemma-4 MoE file whose routed expert products are all Q4_0 with every routed expert on the device. `0` or `off` keeps today's expert route and today's bytes (the kill switch); `1` also takes it on the device's layers of a partial offload. A `--gpu-route` set, `RUNNER_CUDA_ROUTE` or a replayed record decides first. Not inert either way: the route changes output bytes, is recorded as `profile.gpu_route`, and is part of the identity that names stored rows, so caches and sessions made with the other setting are recomputed. A gemma-4 MoE file that does not take it says why once on stderr. [Details](docs/kernel-routes.md). |

Beyond these, the binary reads a number of development switches -
`RUNNER_DEBUG_TOKENS`, `RUNNER_DEBUG_ACT`, `RUNNER_MOE_TRACE`,
`RUNNER_LAYER_SIM`, `RUNNER_GRAMMAR_TRACE`, `RUNNER_SCHEMA_TRACE`,
`RUNNER_SPEC_STATS` / `RUNNER_SPEC_PROF` (the speculative walk's round
summary and per-phase timing),
`RUNNER_SCHEMA_ALLOW_WS` (the pre-fix whitespace behaviour, for A/B runs),
`RUNNER_SCHEMA_ORDERED` (`1` restores declaration key order on closed `SN_OBJ` objects instead of free key order),
`RUNNER_MOE_GROUPED` (`1` runs the grouped CUDA MoE prefill on any MoE model whose expert types it admits, `0` or `off` on none; unset, the family and expert types measured for it, qwen3moe with Q4_K or Q6_K experts, take it),
`RUNNER_GPU_FALLBACK=fail` (a device forward that fails at runtime ends the process
with exit status 3 instead of releasing the GPU and continuing on the CPU; the
comparison and certification harnesses set it, so a device fault part-way through a
run cannot be recorded as a device result),
`RUNNER_REQUANT_ONLY` / `RUNNER_FORCE_REQUANT` (substring-scoped and
size-check-bypassing requantization for experiments),
`RUNNER_CUDA_ATTN_DUMP=<dir>` (each CUDA prompt tile's attention Q, fp16 K/V cache rows, output and geometry, with which kernel ran, for `scripts/attn-dump-compare.py` to check against a float64 reference), the
`RUNNER_METAL_*`/`RUNNER_CUDA_*` kernel knobs and failure injectors. They print
or dump internals for the tools under `scripts/` (`moe-prune-plan.py` consumes
`RUNNER_MOE_TRACE`, `classify-grammar-trace.py` consumes
`RUNNER_GRAMMAR_TRACE`) and are read at first use. They are instrumentation,
not interface: names, formats and defaults change without notice, and nothing
outside this repository should depend on them.

Kernel knobs and A/B arms, and two environment controls:

| Switch | What it does |
|---|---|
| `RUNNER_CUDA_WINDOW=N` | Caps the CUDA prompt window at `N` columns: a multiple of 64, never wider than the plan allows, as `-b` caps it. A diagnostic and A/B control; `--verify` restores a record's window itself. |
| `RUNNER_METAL_MOE_BATCH=0` | Routes a Metal MoE prompt batch one token per routing dispatch instead of the whole batch in one. The same bytes either way. |
| `RUNNER_MV_FUSE=0` | Sends CPU projections that read the same input (Q, K and V; gate and up) as one pool dispatch each instead of one together. The same bytes either way. |
| `RUNNER_METAL_COL_TILE=N` | Columns per threadgroup in Metal's batched matmul (default 8), tunable without a rebuild. |
| `RUNNER_METAL_ATT_BYTES=N` | Bounds Metal's attention score scratch at `N` bytes, so a test fixture's batch spans several attention dispatches. |
| `RUNNER_METAL_RESIDENCY=0` | Disables `MTLResidencySet` pre-wiring on the hybrid Metal product handle (`inkling2_loop` / `qwen4exp`), for comparison. The same bytes either way. |
| `RUNNER_TRAIN_RESIDENT=0` | Keeps a `--train-gpu` step on its per-piece device path instead of the resident one, for comparison. A resident step runs each taped forward round's layers and the backward's layers wholly on the device, on the step's tape and K/V rows there; the head's adjoint goes up once and the adapters' gradients come back once. The run says once on stderr why a step stays on the per-piece path when it does: a model outside the resident scope, or planes the device cannot hold beside the weights. A resident step that fails on the device fails the run with an error (the host holds no tape to resume from). The two give different bits within the tolerance in the default build, and the same bits in a T3 build. |
| `RUNNER_TRAIN_RES_HEAD=0` | Keeps a resident `--train-gpu` step's head (the output norm, the logits, the loss and its adjoint) on the host, for comparison. Without it a resident step runs the head on the device as well, on each round's scored rows only, unless a teacher's targets (`--train-teacher`) or `--train-logprobs` needs every row's logits on the host; the run says once on stderr why the head stays on the host when it does. The two give the same bits in a T3 build and different bits within the tolerance in the default build. |
| `RUNNER_TRAIN_RES_ADAM=0` | Keeps a resident `--train-gpu` step's optimizer (the mean's scale and AdamW) on the host, for comparison. Without it a step every window of which ran resident takes them on the device, the gradient norms and their finite check from the host's code on its copy of the gradients, with the moments kept on the device across steps and A and B coming back to the host once a step (66 MB on Qwen3-4B at rank 8); a host step reads the device's moments back first, and so does a checkpoint, before it installs anything (a pull that fails leaves the previous checkpoint's adapter and `.optim` as they were and fails the run), and `--train-resume` takes them up. A gradient that is not finite fails the step before anything is updated, as on the host. With the optimizer on the device a build whose host math is portable (`--caps` `"math": "portable"`: a Windows default build, or `PORTABLE_MATH=1`) has a T3 build's adapter, byte for byte (including `--lr-schedule` / `--lr-warmup`, R8.29); a libc-math build (a Linux or macOS default) trains a correct adapter of its own on any model whose libc-math forward/backward differs, not those bytes. The run says once on stderr why the optimizer stays on the host when it does. |
| `RUNNER_TRAIN_DEVICE_STEP=0` | Keeps `--train-gpu`'s FFN on the host: its products on the device, the adapter's passes and the activation on the CPU, as before the device-resident FFN. For comparison; the two give different bits within the tolerance. Without it, a dense gated SiLU FFN runs on the device when the device holds every tensor, and the run says so once on stderr, or why not. |
| `RUNNER_TRAIN_MM_KERNEL=warp`, `RUNNER_TRAIN_MVT_KERNEL=chain` | `--train-gpu`'s kernel families, for comparison: `warp` takes the per-warp training matmuls instead of the register-blocked ones (the arithmetic before R8.20), and `chain` the CPU chain's transpose matvec in device mode. Within a family every column gets the same bits; across families they differ, so one family serves a whole run. Read per call, so the training gate can compare them. |
| `RUNNER_CURL=PATH` | The curl program Hub downloads run (default `curl` on `PATH`). The tests point it at a stand-in. |
| `RUNNER_NVFP4_IMATRIX=1` | Opt-in (`--rewrite`, `runner derive`): weights the 8-candidate UE4M3 sub-block scale scan for NVFP4 by the `--imatrix` column squares instead of plain unweighted sub-block MSE (preserving `static-6` tie order and outer `.scale` companions). Default `0` / unset keeps unweighted NVFP4 scale selection. |
| `RUNNER_KQUANT_REFINE=1` | Opt-in (`--rewrite`, `runner derive` with `--imatrix`): runs coordinate-descent discrete `(sc, mn)` sub-block and FP16 `(d, dmin)` super-scale ULP refinement on weighted `Q4_K` and `Q5_K` super-blocks (strictly reducing activation-weighted reconstruction error at zero byte or format change). Default `0` / unset keeps reference `quantize_row_q4_K_impl` / `quantize_row_q5_K_impl` byte identity. |
| `RUNNER_KIMI_LRU_EXPERTS=N` | `kimi` cold-expert runtime: uniform override for 4,096-byte aligned DDR5 `W-TinyLFU` expert cache slots per MoE layer (default unset auto-sizes unequal router-concentration per-layer capacities from available host RAM after `8 GiB` OS reserve; `0` forces every cold expert pick through `O_DIRECT` `io_uring` / `pread`). Removed once unified host expert cache sizing (`--moe-cache`) covers `kimi`. |
| `RUNNER_KIMI_WORKSET=PATH` | `kimi` cold-expert runtime: loads and atomically persists a `KMWS0001` per-layer expert frequency sketch across sessions, pre-warming top-frequency cold experts into DDR5 `W-TinyLFU` slots via LBA-sorted sequential `O_DIRECT` reads at model load. Removed once `--moe-workset` is promoted to a unified CLI option. |
| `RUNNER_KIMI_VRAM_MIB=MIB` | `kimi` CUDA runtime (`sm_86+`): optional MiB ceiling on device memory used for Protected Spine and KV placement. Removed once `--reserve vram` governs `kimi` device placement directly. |
| `RUNNER_KIMI_FORCE_PREAD=1` | `kimi` cold-expert runtime: diagnostic fallback forcing `pread` instead of Linux `io_uring` + `O_DIRECT` (`0-ULP` bit-identical). Removed once `io_uring` and `pread` share a unified cold-cache CLI selector. |
| `RUNNER_KIMI_CED_THETA=F` | Experimental `kimi` cold-expert routing: unnormalized prefix-mass deferral threshold (`0.0` default off) skipping low-mass cold tail experts outside the deterministic pre-touch logical PSR window (`!was_in_psr`) without renormalizing surviving mixture weights (`0-ULP` invariant to physical DDR5 LRU capacity and `KMWS` prewarming). Removed when folded into a first-class CLI/request routing policy after real-checkpoint certification. |
| `RUNNER_KIMI_ASYNC_IO=1` | Experimental `kimi` cold-expert scheduling: enables non-deterministic asynchronous `io_uring` completion ordering; refuses `--record` / `--receipts` and classifies `--verify` as `UNVERIFIABLE` (exit status 3). Removed when async cold-expert scheduling is controlled by a CLI flag. |
| `RUNNER_KIMI_DSPARK_CONF_MIN=P` | `kimi` embedded DSpark speculative drafter: cumulative `[D + MR, 1]` ConfidenceHead probability floor (`0.0` default off; `auto` / `bellman` runs Marginal-I/O Bellman Renewal-Reward optimal stopping from logical PSR + intra-batch expert overlap with 4-sentinel-router cache-steered near-tie candidate selection; `auto:steer=MARGIN` overrides the near-tie logit window and `auto:nosteer` disables near-tie steering) truncating low-payoff draft suffixes early while preserving `VERIFIED (T1)` replay. Removed once `--draft-conf-min` subsumes embedded DSpark confidence gating directly. |
| `RUNNER_KIMI_STRIPE_DIRS=DIRS` | `kimi` multipart and cold-expert runtime: colon/semicolon-separated alternate shard and `.kmstripe` directories for RAID-free multi-path `io_uring` / `pread` striping across independent NVMe drives (files `<= 64 MiB` verify full-file byte digests; shards `> 64 MiB` bind companions to `runner derive`'s full-payload `split.shard_id`, disabling unbound lanes; in-place binary edits retaining an un-updated large-file `split.shard_id` are unsupported). Removed once multi-directory shard striping is promoted to a CLI option. |
| `RUNNER_KIMI_COLD_RANS=1` | `runner derive` (`kimi` foundry): enables lossless 12-bit static-table chunked rANS cold-capsule compression (`KMR1`/`KMR0`). Removed once the `+rans` / `_rans` suffix on `--warm-quant` is the sole foundry spelling. |
| `RUNNER_KIMI_DSPARK_DIR=DIR`, `RUNNER_KIMI_STREAM_REPO=REPO`, `RUNNER_KIMI_SCRATCH_DIR=DIR` | `runner derive` (`kimi` foundry): path to the companion `Kimi-K3.1-Pro-DSpark` safetensors directory, optional Hugging Face repository ID for one-shard-at-a-time streaming ingestion, and scratch directory for streamed shards. Removed once `runner derive` exposes dedicated `--dspark-dir`, `--stream-repo`, and `--scratch-dir` CLI options. |
| `RUNNER_KIMI_SPLIT_MAX_BYTES=BYTES`, `RUNNER_KIMI_SPLIT_MAX_GB=GB` | `runner derive` (`kimi` foundry): maximum per-shard byte or decimal-GB ceiling emitting multipart `<stem>-00001-of-000NN.gguf` archives in a single upstream-shard-grouped pass. Removed once `runner derive` exposes a first-class `--split-max-size` CLI flag. |
| `RUNNER_KIMI_SPINE_OVERRIDE=PATHS` | `kimi` 3-tier execution and `--info fit`: overlays up to 4 semicolon-separated companion Zone-1 spine sidecar `.gguf` files in order (supporting asymmetric Cholesky GPTQ types, head-wise ASVD KDA factorizations, SVDP shared-expert contextual sparsity predictors, and distilled domain router overrides), releasing replaced base `mmap` pages and reallocating saved DDR5 to the expert cache. Removed once `--spine-override` is exposed as a first-class CLI flag. |
| `RUNNER_KIMI_PSR_TAU=TAU`, `RUNNER_KIMI_APRO_TAU=TAU`, `RUNNER_KIMI_SEQMOE=0\|1`, `RUNNER_KIMI_LR_ATTNRES=0\|1` | `kimi` 3-tier routing and offload tuning: deterministic Prefetch-Steered Routing (`arXiv:2610.34721`) logical-cache steering bonus, `APRO-MoE` (`arXiv:2612.16084`) progressive Plane-0 base threshold on 2-plane `Dual-E8` capsules, `SeqMoE` (`arXiv:2609.12978`) multi-layer cross-shard `io_uring` lookahead prefetching (`1` default), and `LR-AttnRes` (`arXiv:2607.09694v2`) depth-wise `r = D/8` key norm slicing. Removed once unified MoE routing/prefetch CLI flags land. |
| `RUNNER_UNVERIFIED_LEASE_TTL=SECONDS` | How long a lease record whose owner can be neither proven alive nor dead is honoured (default 900). An older one ages out, so a crashed owner does not hold its instance for ever. The Python client reads it; the engine no longer takes the lease (R25.1). |

The diagnostics, each on stderr unless it names a file:

| Switch | What it prints or writes |
|---|---|
| `RUNNER_CUDA_PROFILE` | A table of where a CUDA run's time went, at exit: GPU time per stage, the host-side copies, and the rest as launch and host overhead. |
| `RUNNER_DEBUG_MOE` | The first routings' expert choices and weights, in hex. On CUDA the decode then runs eagerly, since a captured graph cannot read them back. |
| `RUNNER_METAL_MOE_ROUTE_TRACE=1` | Each Metal MoE layer's routing, per token (`metal-moe-route` lines). |
| `RUNNER_METAL_NAN_TRACE=1` | The first layer whose residual carries a NaN or Inf on Metal; `2` also probes inside the layer, to name the stage. One command buffer per probe, so a slow run. |
| `RUNNER_METAL_STATS=1` | Each Metal pipeline's threadgroup memory and thread limit, and the scratch sizes a batch takes (`metal-pipeline`, `metal-scratch` lines). |
| `RUNNER_SAMPLE_STATS=1` | Why the sampler's fast path over the head of the distribution was or was not usable, per sampled token (`[smp ...]` markers). |
| `RUNNER_TOOL_TRACE=1` | The document a native tool-call mapper was handed, and its verdict: the bytes a client never sees when the call is refused. |
| `RUNNER_MTP_DUMP=PATH` | One line per NextN/MTP draft-head logits vector (position, argmax, logit, top-2 gap, sum and FNV-1a 64 hash of the float32 row), for comparing device and CPU heads. |
| `RUNNER_TRAIN_FULL_DUMP=PREFIX` | A full fine-tune's first-step gradient: `PREFIX.norms.json` with each tensor's gradient norm, and `PREFIX.NAME.f32` for each tensor `RUNNER_TRAIN_FULL_DUMP_TENSORS` lists (comma-separated names). |

`RUNNER_ACT_TRACE=trace.jsonl` with `RUNNER_ACT_TRACE_POS=0,7,31` (a
comma-separated list of 1 to 64 token positions, required) records, at those
positions, where a forward's residual stream stands: after the embedding
(`embd`, layer -1), after each layer's mixer branch was added (`mixer`; none
on a block without a mixer or on hyper-connections), after each layer
(`resid`), the head's output when the position is the last row of a forward
(`logits`, layer n_layer), and each MoE layer's selection (`route`, with
`experts` and `gates`). One JSON object per line, `"v":1`, with `pass` (the
forward call, from 1), `pos`, `layer`, `point`, `n`, `hash` (FNV-1a 64 over
the row's float32 bytes, so equal hashes are equal rows) and `l2`;
`RUNNER_ACT_TRACE_VALUES=1` adds `values`, the row itself. Unlike the switches
above, this format is versioned for use outside the repository. It sees the
host forward only, so trace with `--gpu off`; at exit it says how many records
it wrote. `scripts/act-trace-diff.py A B` walks two traces in forward order
and prints the first point where they part and the branch it belongs to (a
`mixer` point is that layer's attention or recurrent branch, a `resid` point
whose `mixer` matched is its FFN), exit 1; bit-exact on hashes between two
traces of one build, within `--rtol` on values, which a comparison across
runtimes needs. `scripts/act-trace-hf.py` writes the same records from a
transformers model in float32, for a comparison against the publisher's
reference. Its `mixer` point is the input of the norm in front of the FFN,
picked by the block's norm layout: `pre_feedforward_layernorm` on Gemma's
sandwich-norm blocks (whose `post_attention_layernorm` normalizes the attention
output before the add), `post_attention_layernorm` on pre-norm blocks, and none
on a post-norm block, where no norm reads that residual.

`RUNNER_MOE_REPLAY=routes.jsonl` reads a `RUNNER_MOE_TRACE` file from an
earlier run and makes the CPU routers choose, at each recorded position and
layer, the experts that run chose. Only the choice is pinned: the routing
weights are this run's own router probabilities for those experts, so two
builds or kernels compared under one replay differ by their arithmetic and
never by a discrete routing flip. At exit it prints how many routings it forced
and how many of those differed from this run's own choice, and how many
(position, layer) pairs the trace did not cover. Those routed as usual, so a
pinned reading is valid only when that count is 0. A trace of a model with
another expert count is refused, and so is a trace that records a (position,
layer) twice (a served run with several sequences, or a re-prefill): a replay
trace comes from one sequence. On CUDA the device routers record and replay
the same way since 2026-10-31 (the fused, grouped, by-expert and eager paths;
a traced or replayed run decodes without CUDA graphs, and its trace records
carry no `norms`); Metal's since 2026-11-03 (its one router, both the
batched and the per-column route). Off by default, and nothing changes
without it.

The exit report also counts per layer, on the CPU routers: the routings forced, how many of them
forced another expert SET than this run's own choice (the count above is per expert slot, so a set
chosen in another order counts there too), and the experts swapped. A replay that forced nothing
on a layer measured nothing there.

**Qwen4's sparse attention (QSA): `RUNNER_QSA_TRACE` and `RUNNER_QSA_REPLAY`.** The same pair for
the indexer's group selection, in the reference driver's own layout so one script reads both sides.
`RUNNER_QSA_TRACE=dir` writes, for every layer with an indexer, `groups-LL.i32` (a row a position of
budget / ratio int32 group ids: the complete groups the row attends, ascending, `-1` after the last)
and `group-gap-LL.f32` (a float32 a position: this run's last kept minus its first dropped group
score, NaN where nothing was dropped), and Runner's own `group-cut-LL.f32` (a float32 a position: this
run's cut, the budget-th largest group score, NaN where nothing was dropped, so a gap reads in units
of its cut's ulp; the driver writes none), and the scores' own inputs: `q-LL.f32` (heads times dim
float32 a position, the row's index query as the scores read it) and `group-keys-LL.f32` (dim float32
a group, at its offset: the group's key as the scores read it). `RUNNER_QSA_REPLAY=dir` reads
`groups-LL.i32` files of that layout and makes every sparse row attend the recorded groups in place
of its own choice. Only a row
with more complete groups than the budget selects anything, and only those count. At exit it prints,
per layer, the selections imposed, how many differed from this run's own, the groups swapped, and the
sparse rows that found no recorded row. A file that is not whole rows of this model's selection, a
group outside a row's complete groups, or a group recorded twice is refused. Both see the host
forward; a row is written at its position's offset, so they read and write one sequence.
With `--mtp` the head's block selects as the trunk's layers do (the publisher's configuration makes
the MTP layer indexed, with the trunk's budget and ratio) and is traced as its own layer, numbered
after the trunk's; a draft step's row is written at its position's offset and overwritten when that
position's known pair runs. The replay pins the trunk's layers only: the publisher ships no MTP
forward, so a reference trace has no layer for the head, and the head's selection is always its own.

`RUNNER_REPLAY_DIFFS=path` writes one JSONL line for every routing or selection a replay changed from
this run's own choice, before the pin is applied: `kind` (`experts` or `groups`), `pos`, `layer`,
`own_only` and `imposed_only`, and this run's own values at its cut (experts: `own_logprob` of each
id in either list and `own_cut`, the log-probabilities of its last kept and first dropped expert;
groups: `own_score`, `own_last_kept` and `own_gap`). It is how a near-tie at a cut is told from a
defect while the replay holds everything else fixed.

`test-gpu-identity` runs a MoE file twice on the device: with its own
routing, and with the CPU run's expert choices replayed (the same pin, from
memory). A top-8 router turns any cross-backend rounding into another expert
where two gates nearly tie (Qwen3-30B-A3B: 3 of 1,872 routings on one
prompt), so the pinned run, which measures the arithmetic alone, is the
verdict, at 1e-3 of the logit range like a dense file. The free run is
reported against 2e-3 and does not fail by itself: on Qwen3.8-Flash-Next,
three tipped expert slots of 45,600 moved it past 2e-3 while every attention
call matched a float64 reference to 1.7e-6. It prints how many expert slots
the pin forced and how many of those differed from the device's own choice,
and fails when more than 1% differed (a router that computes something else,
which the pin alone would hide) or when the pin did not reach every routing.

On Metal, `RUNNER_MOE_TRACE=routes.jsonl` snapshots every MoE layer's complete
pre-softmax router-logit vector on the device before the live scratch is reused,
then writes it with the selected experts and gates after the command buffer
finishes. Capture adds one device copy dispatch per MoE layer and a
`batch × layers × experts` shared buffer only while enabled; the unset path
allocates neither. This is an experiment instrument, not a serving default.

GGUF exports may opt into the versioned `gridcore.agent.*` profile. Runner
validates its protocol/tokenizer versions, schema identity, digest, and
required runtime features before allocating model state; unknown requirements
fail closed. `GET /v1/capabilities` returns the admitted profile. See
[docs/agent-profile.md](docs/agent-profile.md).

### Stopping the server

The first SIGINT (Ctrl-C) or SIGTERM starts a bounded drain:

- No new request is admitted, and requests still waiting in the queue are
  answered `503 server shutting down`.
- Requests already running get 2 seconds to finish on their own.
- After that, each one ends at its next prompt chunk or generated token. A
  request that was already generating returns what it has as a cut turn:
  `finish_reason` is `length` and `runner_telemetry.finish_detail` is
  `shutdown`. A request still processing its prompt is answered
  `503 server shutting down`.
- The server then exits with code 0.

A request is only stopped between steps, and one step can take a long time,
for example a prompt whose weights are still being read from a slow disk. If
the server has not exited 10 seconds after the signal, it exits without
waiting, with exit code 128 plus the signal number (143 for SIGTERM, 130 for
SIGINT). That holds whatever it was waiting on: work still inside a step, or
a log line blocked because the server's output is a pipe nobody reads. The
budget includes queued-client cleanup and the final shutdown diagnostic; it
also applies while an admission-path handler is still running. A
second signal during the drain exits at once with code 130. When the final
diagnostic can be written, it names the active shutdown stage.

### OpenAI Chat Completions

Chat supports buffered and SSE responses, part-array content, assistant
`tool_calls` history, `role:"tool"` results, `stream_options.include_usage`,
`logprobs`/`top_logprobs`, `min_p`, `repeat_penalty`, up to four stop strings (one that spells a control token exactly, such as `<|eom|>`, stops on that token) and `stop_token_ids` (up to eight ids), `ignore_eos` (a boolean, as vLLM's and llama.cpp's servers take it: the end-of-text token does not end the turn, so it runs to `max_tokens`; the server's `--ignore-eos` is the default, and a grammar's completed document still ends the turn),
and `keep_alive` on a registry-backed server. Tool declarations are rendered into the model
prompt in the resident model's native tool protocol - identically on
`/v1/chat/completions`, `/v1/responses`, and `/v1/messages`, down to the
caller's system text (Chat `messages[0]`, Responses `instructions`, Messages
`system`), which Ornith and Granite 4.2 fold into their declaration turn the
way their references do on every surface - and constrained
back into well-formed `tool_calls`. Qwen2.5 and Qwen3 use their trained
`# Tools` / `<tools>` declaration block and JSON `<tool_call>` turns; Runner
constrains tool names and argument schemas directly in that native grammar and
maps buffered and streaming output back to the OpenAI shape.

Stop strings and tool declarations cannot be combined: a request carrying both
`stop` (or Anthropic's `stop_sequences`, or `stop_token_ids`) and `tools` is refused with HTTP 400.
A stop string is a rule about the model's visible text, but under the tool
envelope the model generates protocol - Harmony channel markers and recipient
headers, Muse's `<atem:invoke>` blocks, gemma-4's `<|tool_call>` blocks, Qwen's
JSON `<tool_call>` blocks, or the generic envelope's own JSON syntax - and the caller receives
only the demultiplexed result. Matching stop strings against that document
fires on framing nobody wrote (`["\n\n"]`, `["}"]` and `["<|"]` all hit).
Runner refuses the request rather than ignoring the field. The refusal is a
semantic one: a stop match cannot corrupt the document - under a plain
`response_format` it truncates the constraint validator with it, described
under [structured output](#structured-output) - but a rule the caller wrote about visible text
cannot be honoured against protocol the caller never sees.

A model's own terminators are its eos token, the ids its file lists in
`tokenizer.ggml.eog_token_ids` (a key some publishers' converters write), and
the turn ends Runner knows by spelling (`<|im_end|>`, `<|eot_id|>`,
`<end_of_turn>`, `<turn|>` and others). A spelling counts only when the
vocabulary marks that token control or user-defined: Qwen3's and Gemma 4's
vocabularies also hold `</s>` as an ordinary token, which their tokenizers
never produce from text, and a model that samples it gets `</s>` printed
rather than its turn ended.

Two runner extensions on the OpenAI shape, both for harnesses that score the
wire format rather than the rendered answer. When a turn ends on a stop token
(the model's own terminator, a `stop` string that spells one, or an id from
`stop_token_ids`), the choice carries `stop_token_id` and its spelling
`stop_token` beside `finish_reason`, buffered and on the final streamed chunk,
so a caller can tell Muse's `<|eom|>` from its `<|eot|>`; a stop string, a
budget end or a completed constrained document carries neither. On
`/v1/completions`, `special_tokens: true` renders control tokens as their
vocabulary spellings in `text` and in `logprobs.tokens` (with `text_offset`
following the rendered text) instead of dropping them; the default stays the
OpenAI shape, the flag is refused on the other surfaces and together with
`response_format`. `prompt` may also be an array of token ids, as on OpenAI's
API: the ids are used exactly as sent (no BOS added, nothing re-tokenized),
so a receipt records them and `--verify` replays them, and the record's
prompt text is their decode. An empty array, an id outside the vocabulary,
a non-integer, and a batch (strings or nested arrays) are refused.

A request that leaves `parallel_tool_calls` out gets several calls per turn,
as OpenAI's API does. On every native protocol a parallel turn is one to eight
calls, each followed by the model's own stop or the next call; Gemma 4 and
Muse forced a fixed pair until after 1.2.0, and kept one call when the flag
was absent. Gemma 4 ends a turn of calls with `<|tool_response>`, which
Google's generation_config lists as end of generation. Muse separates calls
with `<|eom|><|start|>assistant` and ends the turn with `<|eot|>`; asked for
three cities' weather it writes "one at a time" in its reasoning and makes
one call per turn, which the grammar now leaves to it. A `tool_choice` that names one function also gets
one call when the flag is absent, as OpenAI's forced function does (on
`/v1/messages` a named `tool` choice follows Anthropic's default and allows
several). `false` always means one call.
`parallel_tool_calls:true` compiles the generic JSON tool envelope into a
bounded `{"calls":[...]}` array (up to 8 entries) over the same discriminated
union, instead of a single object; a direct answer is just a one-element
array holding the `final` branch. Buffered and streaming requests map it the
same way: each call gets its own `tool_calls[].index`, announced and closed
before the next one opens, so a client reassembles a parallel SSE turn with
the identical per-index accumulation it already uses for one call. A budget
that truncates mid-call still closes to a legal, executable document -
`sval_close` guarantees that - but `finish_reason` stays `"length"`, never
`"tool_calls"`, when the closer rather than the model finished the entry.

gpt-oss uses its trained Harmony tool protocol instead of that generic
envelope. Runner renders the official TypeScript `# Tools` namespace in the
Harmony **developer** turn - the slot the reference reserves for OpenAI
function tools, after `# Instructions` and separated from it by a blank line,
or alone in a developer turn of its own when the caller sent no system
message. The system turn has a second `# Tools` slot that renders identical
bytes, but it is for the model's built-in browser/python tools and Runner
never uses it. Declaring tools also appends `Calls to these tools must go to
the commentary channel: 'functions'.` to the system turn, on the line after
`# Valid channels`; that channel list is the constant `analysis, commentary,
final` whether or not tools are declared. Runner then constrains the
generated recipient to `functions.NAME`,
constrains the JSON after `<|constrain|>` against that function's declared
parameters, and maps the native `commentary`/`<|call|>` turn back to ordinary
OpenAI `tool_calls`. `tool_choice` (`auto`, `required`, named, and `none`),
JSON-schema `response_format` on the auto/final branch, buffered replies, SSE,
reasoning, visible commentary before a call, tool-result replay, and histories
containing several prior calls all use the same native path. Harmony ends one
sampled turn at its first `<|call|>`; therefore `parallel_tool_calls:true`
permits a call but does not fabricate several calls inside one Harmony turn.
Multiple calls are replayed as consecutive native turns when the client sends
them in history. A replayed tool result is spelled
`<|start|>functions.NAME to=assistant<|channel|>commentary`: the recipient is
not decoration, because the reference resolves the author token before the
channel and accepts a namespaced author as the tool role only through that
`to=` branch. It must also be attributable, because the turn is authored by the
function that ran: runner resolves that name from the call the result answers -
`tool_call_id` on Chat, `call_id` on Responses, `tool_use_id` on Messages - and
falls back to the sole declared function when exactly one tool is declared,
since there is no other function in the namespace the result could be from.
When the lookup finds nothing and two or more tools are declared, the request is
refused with a 400 naming the field that would fix it, rather than rendering a
turn shape gpt-oss was never trained on or a function name invented from an
identifier. Runner is stateless, so a client that keeps its own history has to
send the call item back alongside its result. The `# Tools` TypeScript follows
the openai-harmony reference renderer rather than TypeScript validity, so that
one tool schema yields one prompt across engines instead of a per-engine
spelling. Only the tool-level description is split into one `// ` comment per
line; an object schema's own description, a property title, and a property
description each take a single `// ` prefix, which leaves a multi-line value's
continuation as a bare uncommented line. That is the reference's own quirk,
reproduced deliberately and pinned by goldens rendered through openai-harmony
0.0.8 (abd677f7) via `DeveloperContent.with_function_tools` - the
function-tool slot, named in each golden's comment because the builtin-tool
slot renders the same bytes in the wrong turn - and cross-checked against the
`chat_template` embedded in the official gpt-oss GGUF. Strict Harmony tool turns bound a pre-call analysis or visible
commentary message to 192 UTF-8 bytes; at that boundary the trained assistant
handoff is forced, preserving enough output budget for model-generated
arguments instead of letting a turn narrate its intent forever. The bound is
what ends that narration whenever a call is legal - not only under
`tool_choice:"required"` - and it is not free: a tool result the model wants to
quote back, typically a JSON document, can be cut mid-quotation, and gpt-oss
then repeats the call it was just answered before replying on the next round. A
prose tool result fits inside the bound and answers directly. The bound is part of the current native-turn contract; changing it requires
checking the full tool-result/continuation loop and the closure budget.

For example, the usual OpenAI request needs no Runner-specific switch:

```json
{
  "model": "gpt-oss-20b",
  "messages": [{"role": "user", "content": "What is the weather in Oslo?"}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather",
    "parameters": {"type": "object", "properties": {
      "city": {"type": "string"}
    }, "required": ["city"]}
  }}],
  "tool_choice": "required"
}
```

Muse's native atem format carries string parameter values as raw text rather
than JSON strings. Consequently a string value cannot contain the literal
`</atem:parameter>` sequence: atem itself uses that sentinel as the value
boundary and its reference template describes the output as regex-parsed,
not XML-escaped. Numbers, booleans, null, arrays and objects retain their JSON
spelling and are compiled against their declared types and bounds. Declared
parameters retain their schema optionality: members listed in `required` are
forced, while other members may be omitted in their declared order.

For Muse, the recipient header is part of the constrained turn: `to=user`
selects a plain answer and a declared tool recipient pins the matching
`<atem:invoke>` name. Buffered and SSE parsing collect consecutive native
calls separated by `<|eom|>` into ordered OpenAI `tool_calls`; the separator
is not treated as a global stop token.

Native atem calling is selected automatically when a loaded Muse Glimmer
model receives `tools` and every parameter constraint is representable in that
syntax. Raw strings support the unconstrained and string-enum/const forms; a
length, pattern, or otherwise unrepresentable string schema switches that
request to Runner's generic JSON-schema envelope. Set `atem_tool_calling:false`
on a Chat Completions request to select the same generic path explicitly. Its
payload remains constrained behind Muse's `to=user` recipient header, so the
override does not leak prompt syntax into `content`. `tool_choice` (`auto`,
`required`, named, and `none`) still controls the allowed recipients.
`parallel_tool_calls:true` with a required/named native choice constrains a
bounded two-call turn. With native `tool_choice:"auto"`, the same flag retains
the auto turn and therefore permits at most one call. Families without a native
constrained-generation protocol keep the generic JSON-schema output path.
gpt-oss, Muse Glimmer and gemma-4 have native constrained-generation paths;
Apertus uses its reference template's native declarations and history framing,
while its generated output remains on the generic strict envelope.

When native `tool_choice:"auto"` is combined with a JSON-schema
`response_format`, the `to=user` alternative is compiled against that final
schema; choosing not to call a tool therefore does not weaken structured
output.

Muse's own protocol tokens satisfy the constraint's spelled markers: when the
model emits a control token such as `<|message|>` where the automaton expects
that literal, the engine advances the automaton and the output stream with its
spelling, so constrained generation follows the model's trained header format
instead of forcing it to type protocol out as text.

An explicit `enable_thinking:true` starts Muse's self-addressed reasoning turn
before the recipient constraint. If generation is cut at the token limit,
the atem automaton closes the current parameter/invoke/function-call tail;
raw scalar recovery uses the declared parameter type so the resulting OpenAI
arguments document remains executable, and an incomplete string enum is
completed to the member sharing its longest prefix. Missing numeric text is
recovered within the parameter's declared bounds. A native `to=user` text answer ends at
the model's own end-of-turn token and reports `finish_reason:"stop"`; only a
genuine token-limit cut reports `"length"`.

### Thinking budgets and what happens when they run out

A model that opens a thinking block is bounded differently depending on whether
the request asked for a structured deliverable, and the asymmetry is
deliberate:

- **With a constraint** - `response_format` (`json_object` / `json_schema`) or
  `tools` - the thinking prelude is capped at half the token budget. Hitting
  that cap does not end the turn: the prelude is closed and the remaining
  budget goes on the payload that was actually requested. `finish_reason` is
  the standard `"length"`, and `runner_telemetry.finish_detail` carries
  `"reasoning_limit"` so the specific cause stays recoverable. This is the
  shape Anthropic's extended thinking uses - thinking has its own budget under
  `max_tokens`, and the answer is still produced.
- **Without one**, there is no prelude cap. The turn runs to `max_tokens` like
  any other and `finish_reason` is a plain `"length"` with no `finish_detail`.
  This resembles OpenAI's reasoning models, where reasoning and output share
  one ceiling and a reasoning-heavy turn can return little or nothing.

The reason for the split: under a constraint the caller is owed a document, and
returning an empty one is a worse answer than a shorter thought. Measured on
gemma-4-E2B, two of four tool prompts opened a thinking block and never closed
it - with `-n 200` that burned 100 tokens and returned a single newline.

### gemma4 native tool calling

A loaded gemma-4 model that receives `tools` declares them the way its own
chat template does - `<|tool>declaration:NAME{description:<|"|>...<|"|>,
parameters:{...}}<tool|>`, inside the caller's system turn rather than in a
prepended one - and calls them as `<|tool_call>call:NAME{city:<|"|>Oslo<|"|>}
<tool_call|>`, with results replayed as `<|tool_response>response:NAME{...}
<tool_response|>` from inside the model turn that made the call. Those bytes
are compared against the reference template case by case in
`scripts/template-conformance.py`.

When the schema is representable in the native syntax, the generated turn
remains constrained: the tool name comes from an enumeration of the declared
functions, each argument key, type, literal and numeric/array bound comes from
that function's schema, and `tool_choice` (`auto`, `required`, named, `none`)
selects which branches exist at all - `required` removes the prose branch,
which is what enforcement means here. A call cut off by the token limit is
closed to the smallest legal
ending and still reports `finish_reason:"length"`. What the client receives is
ordinary JSON: `arguments` is translated out of gemma4's `<|"|>` spelling on
both the buffered and the streamed path, so no native framing reaches an
OpenAI client.

Declared parameters retain their schema optionality: members listed in
`required` are forced, while other members may be omitted without changing
gemma4's dict-sorted native order. Gemma4's delimiter-based raw strings cannot
enforce length or pattern constraints, and its native call syntax has no
spelling for a free-form value. A request containing either uses the generic
JSON envelope instead, switching the prompt declaration and output grammar
together so the schema remains enforced.

### Apertus tool rendering

Apertus tool prompts follow
`swiss-ai/Apertus-8B-Instruct-2509`'s `chat_template.jinja` at revision
`b946d40447b2b597999b9c86d44bee0b452c919f`: declarations are
TypeScript under `Tool Capabilities:` in the developer turn, assistant calls
use `<|tools_prefix|>...<|tools_suffix|>`, and raw tool results form a bracketed
list inside the assistant turn that made the call. A text-plus-calls turn keeps
the text immediately before the call block, and an answer after the result
continues that same assistant turn. The conformance gate proves these rendered
bytes against the upstream template. No Apertus checkpoint/tokenizer was
available for this change, so token identity and checkpoint behavior remain
unmeasured.

### Qwen3-Coder native tool calling

`Qwen/Qwen3-Coder-30B-A3B-Instruct` is detected as its own template family
(`qwen3-coder`): non-thinking ChatML whose tool declarations and calls are
the publisher's function/parameter XML, rendered from its
`tokenizer_config.json` template (20 of 20 reference cases text- and
token-identical against the checkpoint's own tokenizer). A call is
constrained by a grammar built from the declared parameter schemas, so a
string parameter is raw text (a value spelled `001` stays the string `001`)
and a typed one is JSON, and parsed back into the OpenAI `tool_calls`
shape by those same declarations: parameters in any order, undeclared or
missing required ones refused, framing never reaching the content. Prose
before a call is kept as content and a call after prose is still a call,
on the Chat, Responses and Anthropic surfaces, buffered and streamed;
the same holds for Qwen2.5/Qwen3's JSON `<tool_call>` protocol, whose
grammar hands off from free text to a constrained call at the full opener
and admits as many calls as `parallel_tool_calls` allows. `--info tools`
reports `qwen3_xml` for this family and `qwen_json` for the ChatML JSON
protocol, both native. Not measured here: any checkpoint's task quality.

By default, Runner parses an XML `tool_choice: auto` turn without constraining
generation. Under the XML grammar Qwen3-Coder-30B read 2 of 6 cases at its
own temperature on 2026-09-14. On the default path the parser alone
decides what the model's framing means. One tolerance, on that path only: a
call whose function block is complete (every parameter closed and valid
against its declaration, then `</function>`) may be closed by the next call's
`<tool_call>` instead of its own `</tool_call>`, which Nemotron 3.5 Lightning
writes at temperature 0 (three openers, one closer at the end). Each such call
stands, and `runner_telemetry.finish_detail` says
`tool_call_implicit_close`. A last call with no closer, a parameter in another
spelling (`<parameter pattern="...">`) and anything on a `required` or named
turn's grammar stay faults (`envelope_unmapped`). vLLM's Python parser, its
0.11.0 release, recovers these calls; its Rust parser and llama.cpp's require
the closer, and llama.cpp constrains the turn after its first opener. Because
the two newest parsers require it, the tolerance exists for the model's
benefit, not as a format: a model author should fix the envelope.

Nemotron Nano (`nemotron`) speaks its own protocol: the declarations as one
`<AVAILABLE_TOOLS>[...]` JSON list after the caller's system text, and a
turn's calls as one `<TOOLCALL>[{"name": ..., "arguments": {...}}, ...]</TOOLCALL>`
block, as NVIDIA's template writes them (template conformance 20 of 20 cases,
text and tokens). A `tool_choice: auto` turn is parsed, a `required` or named
one is held by a grammar of one entry, or one to eight when parallel. Before
2026-10-09 its tools rode the generic JSON envelope; on agent-torture with the
real 9B Q8_0 file the generic envelope scored 39 of 40 and the native protocol
39 of 39 with one case excused
([evidence](docs/compat-reports/nemotron-nano-native-tools-2026-10-09/README.md)).
`--info tools` reports `nemotron_json`.

Mistral v0.3 (`mistral`) and Mistral-Nemo (`mistral-nemo`) speak their own
protocol: the declarations as one `[AVAILABLE_TOOLS] [...]` list before the
last user turn, a turn's calls as `[TOOL_CALLS]` and a JSON list of
`{"name": ..., "arguments": {...}}`, and a result as a `[TOOL_RESULTS]` block
naming its call, all in the publisher templates' bytes (template conformance:
both families clean in text and tokens). The templates require 9-character
alphanumeric call ids; any other id (OpenAI's `call_...`) is mapped to one
from its hash, the same for a call and its result, on all three surfaces.

Trinity Nano (`trinity`) is Qwen2.5's ChatML and Hermes tool calls with one
difference its template makes by accident of whitespace: the assistant span
sits in `{% generation %}` tags that do not trim around them, and read as
transformers reads them they leave a blank line after each assistant header
and after each assistant turn (`<|im_start|>assistant` + two newlines +
content + `<|im_end|>` + two newlines). Runner writes the same; the
generation prompt keeps the single newline, as the template does. Detected
by an untrimmed `{% generation %}` in a ChatML template. Template
conformance: 21 of 21 cases, text and tokens, against
`arcee-ai/Trinity-Nano-Preview`.

MiMo (`mimo`, XiaomiMiMo's MiMo-V2.6-Distill-Qwen-9B) is ChatML joined with no
newline after `<|im_end|>`: every assistant turn opens with
`<think>`reasoning`</think>`, empty when the turn carries none; a tool result
keeps its own `tool` turn; declared tools are a system turn of their own ahead
of the caller's; and calls are Qwen3-Coder's function/parameter XML written
compact, `<tool_call><function=N><parameter=K>V</parameter></function></tool_call>`
(template conformance: 23 of 23 cases, text and tokens, against the
publisher's template, which the GGUF carries byte for byte). It was detected
as `qwen3-coder` before, which framed every turn with newlines and wrote no
thought blocks. `enable_thinking: false` closes an empty block; true and
absent leave the reply open. A `tool_choice: auto` turn is parsed by the
Qwen3-Coder parser; a `required` or named choice takes the generic JSON
envelope, since the XML grammar writes the newline-framed form. `--info tools`
reports `qwen3_xml`. Its tokenizer.json splits with the qwen2 rule, letters
without their combining marks, though the GGUF says `qwen35`; a file carrying
MiMo's template is read with the qwen2 split, as Clef is (0 of 721 corpus
strings differ, 3 under the declared rule).

Spark (`spark` for XHToken's X2.6 files, `spark25` for X2.5) opens every turn
with `<｜start▁of▁sentence｜>` and a role tag (`<|System|>`, `<|User|>`,
`<|Bot|>`, `<|Tool|>`) and always writes a system block: a default sentence,
on X2.6 the thinking-effort text, the declared tools as JSON, then the
caller's first system message. Thinking is on unless `enable_thinking` is
false: the reply opens with `<think>`, or with `</think>` when it is off. X2.6
takes `reasoning_effort` `high` (the default) or `low` and refuses anything
else, `xhigh` included, as its template does. Calls are
`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`; the
template escapes nothing, so a value ends at the first `</arg_value>` that a
valid continuation follows. A `tool_choice: auto` turn is parsed on the way
out, buffered and streamed, and a truncated call is never completed; a
`required` or named choice takes the generic JSON envelope. `--info tools`
reports `argkv_xml`. Template conformance: 23 of 23 cases each, text and
tokens, against `XHToken/Spark-X2.6-4B` and `XHToken/Spark-X2.5-4B`. The
tokenizer pre `spark2_5` splits every digit alone, CJK runs apart, and
newlines one at a time (0 of 721 corpus strings differ from the publisher's
tokenizer.json).

K2-Horizon (`k2-horizon`, detected by its `<|ifm|im_start|>` turn token)
follows the template IFM embeds in its K2-Horizon GGUFs, which is a revision
older than the repositories' own chat_template.jinja. Turns are
`<|ifm|im_start|>ROLE` + newline + content + `<|ifm|im_end|>` with nothing
between them. Declared tools become the system turn: a fixed preamble, the
tools as markdown (each schema branch as the template writes it), the
call-format text, then the caller's system message. When one schema uses a
construct the markdown renderer does not handle (`$ref`, a `type` that is an
object, a container-valued key it does not know), the whole set is written as
one JSON line per tool, as the template does. A schema the template refuses
(a `required` that is not a list or names an undefined property, a tool
without `parameters`) is refused with a 400 that quotes the template's
reason, on all three surfaces. Every assistant turn carries a think block:
the turn's reasoning field (`reasoning_content`, `reasoning`, or IFM's own
`think`, `think_fast`, `think_faster`), else the block the content holds, else
an empty `<ifm|think>` block, which is what this template writes for a turn
without reasoning, so a client that never sends reasoning back is served the
template's own render. Thinking is on unless `enable_thinking` is false: the
reply opens with `<ifm|think>`, or with a closed empty block when it is off.
`reasoning_effort` `high` is the default and the only effort served: the
template opens `medium` and `low` as `<ifm|think_fast>` and
`<ifm|think_faster>`, which this build does not split from the answer yet,
so those two are refused with a 400 that says so. Calls are
`<ifm|tool_calls>` blocks holding `<ifm|tool_call>NAME` and
`<ifm|arg_key>K</ifm|arg_key>` `<ifm|arg_value>V</ifm|arg_value>` pairs; a
`tool_choice: auto` turn is parsed on the way out, buffered and streamed, and
a `required` or named choice takes the generic JSON envelope. `--info tools`
reports `ifm_argkv_xml`. Template conformance: 23 of 23 cases, text and
tokens, against the GGUF's template, and a 44-case tool-schema set byte for
byte against the same template's renders
(`tests/fixtures/k2-horizon-tool-schemas.json`). The template's json and xml
presentations and its json and xml_typed call formats are template options
this build does not take.

flint (`flint`, detected by its `flint_text` macro) writes GLM-style role
tokens (`<|system|>`, `<|developer|>`, `<|user|>`, `<|assistant|>`,
`<|observation|>`) with nothing between turns. The caller's text goes through
the template's filter: NUL and `<think>`/`</think>` are dropped and the role
tokens are HTML-escaped, so a message cannot open a turn. Declared tools are a
`<|system|>` turn of their own ahead of the first non-system message, and an
assistant turn writes `<think>`reasoning`</think>` only when it carries
reasoning. Calls are Spark's `<tool_call>NAME<arg_key>K</arg_key><arg_value>V
</arg_value></tool_call>`, parsed by the same parser (`--info tools` reports
`argkv_xml`); results are `<|observation|><tool_response>`...`</tool_response>`.
Generation stops at `<|user|>`, `<|observation|>` and `<|developer|>` as well
as `<|end_of_text|>`, as the file lists them. A `developer` message keeps its
own `<|developer|>` turn on the chat and Responses surfaces: flint is the one
family whose template writes one, and every other family serves `developer` as
its system turn. Template conformance: 23 of 23 cases, text and tokens, against
`RecursiveSI/flint` at `2a247be0`, a developer turn at the start and in
mid-history among them.

MiniCPM5 (`minicpm5`, detected from the example call its template's own
guideline text spells) is Qwen3's ChatML and think shape with its own rules:
a thought block on every historical assistant turn (empty when the turn
carries none), `enable_thinking: true` pre-seeding the reply with an open
`<think>` and `false` closing an empty one (an absent value leaves the
header bare, as the template's `is defined` test does), and tool calls as
`<function name="N"><param name="K">V</param></function>` under the
template's guideline text, a string value wrapped in CDATA where it holds
`<`, `&` or a newline (template conformance: 23 of 23 cases, text and
tokens, against `openbmb/MiniCPM5-2B`). A `tool_choice: auto` turn is the
model's free turn in that syntax, parsed on the way out, buffered and
streamed: a call is typed by its declaration, a truncated call is dropped and
never completed, a CDATA value keeps an inner `]]>` that no `</param>`
follows, and a bare `<` in an unwrapped value is text. A `required` or named
choice has no grammar in this syntax yet and takes the generic JSON envelope
for that request, prompt and grammar together. `--info tools` reports
`minicpm5_xml`. Its tokenizer pre (`minicpm5`) is the Llama 3 split applied
after the digit groups are cut out, so a whitespace run ending at a digit
stays whole; 0 of 721 corpus strings differ from the publisher's
tokenizer.json. Every prompt starts with `<s>`, as the publisher's tokenizer
prepends it on every encode and the template spells it: the file's
`add_bos_token=false` is the converter's copy of a flag for a tokenizer the
publisher does not ship, and it yields.

LFM2 and LFM2.5 (`lfm2`, detected by `List of tools: [` beside the
`<|tool_call_start|>` marker) are ChatML with three rules of their own. The
declared tools are one `List of tools: [...]` line in the system turn, each
declaration's JSON joined by `, `. A thought is written as
`<think>...</think>` on the last assistant turn only, read as the template
reads it: the first of `thinking`, `reasoning` and `reasoning_content` that is
set and not empty, and nothing when that one is not a string. An earlier turn
keeps what follows its last `</think>`, trimmed. A tool result is a `tool` turn of
its own. A turn's calls are one Python list,
`<|tool_call_start|>[name(key=value, ...)]<|tool_call_end|>`, each value as
the template spells it (a single-quoted string with its backslashes, quotes
and line breaks escaped, a list or object as JSON, `True`, `False`, `None`,
a number). Template conformance: 29 of 29 cases, text and tokens, against
`LiquidAI/LFM2.5-1.2B-Instruct`. The two markers are control tokens, which
decode to nothing; while this family's protocol is in force they are spelled,
and the reply is parsed on the way out, buffered and streamed, by a strict
literal reader that evaluates nothing: strings in either quote style with
Python's escapes, numbers, `True`/`False`/`None` (and JSON's
`true`/`false`/`null`), lists and dicts. A name, a call, an operator, a
positional argument or any other expression where a value belongs means the
block is not a call, and it is served as text; brackets, quotes and the
closing marker inside a string are part of the string. A block cut by a
budget is dropped and the turn keeps `length`; one the model abandoned is a
protocol fault. A `required` or named choice takes the generic JSON envelope
for that request. `--info tools` reports `lfm2_python`.

LFM2.5-8B-A1B's GGUF carries an earlier revision of that template, served as
`lfm2-8b` and detected by the line that writes a string argument raw. The
framing is LFM2's. A string argument is written between single quotes as it
is, with no escaping, and a list or scalar as Python's `str()` of it (a
mapping stays JSON). The thought is read from `thinking` alone, written
whenever the turn defines it (an empty one too), and kept on every assistant
turn after the last user turn; `CONTINUE_FINAL_MESSAGE_TAG` moves only on a
turn with `tool_calls`. Because the template writes strings raw, the model
does too, and its replies are read raw (`--info tools` reports
`lfm2_python_raw`): a single-quoted value is taken byte for byte, quotes,
backslashes and line breaks included, up to the first quote that a valid
continuation follows (`, KEY =`, or `)` and then the next call or `]` and the
closing marker). That is also its one limit: a value whose own text spells
such a continuation, `x', n='y` for instance, reads as two arguments, as it
would to any reader of what the template writes. Strings inside a list or
mapping keep Python's and JSON's escapes. The model thinks on every turn
whatever `enable_thinking` says (the template has no switch), and the reply's
`<think>` block is split out as reasoning.

LFM2.5-24B-A2B's template, the same bytes in its repository and its GGUF, is
a third revision, served as `lfm2-24b` and detected by its generation prompt,
which opens the thought: `<|im_start|>assistant` and a newline, then
`<think>`, whatever `enable_thinking` says. The reply therefore begins inside
the thought; the reasoning split starts there, so the reply's reasoning and
its answer come back apart with no tag in the content. Otherwise it is the
1.2B's template, its escaped string arguments and its `lfm2_python` calls
included, except that a history turn's thought is kept on every assistant
turn after the last user turn rather than on the last assistant turn only.
`[TOOL_CALLS]` is a control token that decodes to nothing unless a grammar
admits it by its spelling, so every choice is constrained, `auto` included:
prose that ends at the model's stop or hands off to the list at the marker.
The list ends the turn at its `]` (v0.3 writes no end-of-turn after it).
When the caller sends its own system prompt it is kept on the last user turn
beside the declarations; the reference template drops it when the
conversation ends in a tool result, mistral-common keeps it as Runner does.
Agent-torture on the real Q4_K_M files is 40 of 40 on both arms
([evidence](docs/compat-reports/mistral-native-tools-2026-10-09/README.md)).
The v0.1 framing (`mistral-v1`) has no tool protocol and stays generic.
v0.3 files converted before the publisher replaced its template embed the
v0.1 form; detection reads the vocabulary for that case (v0.1 and v0.2 have
no `[AVAILABLE_TOOLS]` token, v0.3 does) and serves such a file the v0.3
framing and its tools without a flag. `--info tools` reports `mistral_json`.

The `mistral3` files (Ministral 3 2512) embed Mistral's newer `[SYSTEM_PROMPT]`
template, rendered as `mistral-sys`. In the bytes of the template the GGUF carries
(template conformance: clean in text and tokens):

- the system text sits in `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`;
- a conversation without one gets the template's own long default, read from the
  file's template (it names the model, and its `{today}` and `{yesterday}` stay
  literal, as the template leaves them);
- the tools are one `[AVAILABLE_TOOLS]` JSON list right after it;
- a call is `[TOOL_CALLS]name[ARGS]{arguments}`, each call with its own marker, and
  the turn ends at `</s>`;
- a result is `[TOOL_RESULTS]...[/TOOL_RESULTS]`, naming no call.

The markers are control tokens, so every tool choice is constrained, auto included,
and a turn holds one call or up to eight with `parallel_tool_calls`. `--info tools`
reports `mistral_args`.

The publisher's repository carries a later revision of the template than its GGUF
files embed, and Runner serves the GGUF's. On the same valid conversation, tool
rounds included, the two render the same bytes. They differ in three places:

- the default system message repeats one sentence in the GGUF's revision ("You
  also cannot transcribe audio files or videos." then "You cannot read nor
  transcribe audio files or videos."), where the later revision has the second
  alone;
- consecutive turns of one role are refused here, as the GGUF's template refuses
  them; the later revision joins them with a blank line;
- a user turn straight after tool results renders here as the later revision
  renders it, where the GGUF's template raises (it wants an assistant answer first).

<a id="conditional-tool-calls"></a>

**Conditional XML tool calls.** On `POST /v1/chat/completions`, add
`"conditional_tool_calls": true` alongside `tools` and `"tool_choice": "auto"`
(or omit `tool_choice`). This option defaults to false. It works with the
`qwen4`, `qwen38` and `qwen3-coder` templates.

A turn can end with ordinary prose. When the model emits `<tool_call>`
followed by optional whitespace and `<function=`, Runner limits generation
to declared functions and their parameter schemas. Mentioning the first
tag alone stays prose. The full sequence starts a call even in a quoted
example. The model still decides whether to call, which tool to use and
which values to supply. A valid call can still be the wrong action.

The default allows up to eight calls. Set `"parallel_tool_calls": false`
to allow at most one. A token limit keeps completed calls, drops the
unfinished one and reports `length` in both buffered and streamed responses.
Runner never supplies missing argument values on this path. Check
`runner_telemetry.tool_protocol` for `constrained: true` and
`parse_only: false`. On thinking turns the constraint reserves half the
token budget for the answer.

Use object parameters with named properties. Unsupported XML schemas
(including raw strings with length or pattern restrictions), JSON answer
formats, missing tools and other tool choices return HTTP 400. The option
also returns 400 on the Responses, Messages and text completions endpoints.

Qwen3-Coder, Qwen 3.8, Qwen4, Granite 4.2 and Ornith speak the same
function/parameter XML and share a default contract. A `tool_choice: auto` turn
(the shipped default, what every agent client sends) is the model's own free
turn in the syntax its template teaches, parsed by the same demultiplexer
buffered and streamed, on the Chat, Responses and Anthropic surfaces; a
`required` or named choice keeps the grammar above, because a prompt alone
cannot enforce a choice the caller insisted on. Under that grammar a turn is
one to eight calls, each followed by either the model's own stop token or
the next call, the same contract the Qwen JSON protocol keeps;
`parallel_tool_calls:false` holds it to exactly one. The first call may
follow up to two newlines, the blank line a reasoning model writes after
`</think>`, and nothing else. Parallel calls matter on agent work: on the
33-task agent bank (Qwen3.8-Flash-Next), llama.cpp's turns carried several
calls in 123 of 396 and another engine's in 103 of 375, which a one-call-per-turn
rule would have lost. A parameter value in this
syntax is raw text up to its closing tag, so the grammar cannot enforce a
string's `minLength`, `maxLength` or `pattern`; a `required` or named
request that declares one uses the generic JSON envelope instead, prompt and
grammar switching together, and
`runner_telemetry.tool_protocol.family` then reads `generic` for that
request. Parsing does not depend on a grammar being active, so a family
without one still streams its calls as calls, not prose. Qwen3-Coder's default auto
turn is unconstrained: under the grammar the 30B-A3B Q4_K_M at its
temperature 0.7 read 2 of 6 cases, the model fighting the raw-string
closers, and reads clean unconstrained.
Gemma 4's own format is call-first, but a turn asked for a word before
acting writes the prose and then its native call: the prose branch of its
turn grammar hands off to the call at `<|tool_call>call:` (the model's
own control token is admitted there), and the demultiplexer and the buffered
map read a call after prose. With `tool_choice:"auto"`, the grammar permits
one to eight native calls when `parallel_tool_calls` is true or absent;
`false` permits one. The same bound applies after prose or a thought block.
Prose before, between and after calls is kept
as content on every protocol, buffered turns included (the buffered turn used
to discard the words before a call on every protocol but Harmony), each
block is its own `tool_calls` index, and the reasoning block is split into
`reasoning_content` (Granite 4.2 had no splitter at all, since the tags are
the template's, not the architecture's). With no grammar bounding the turn
the parser's own contract applies: a block that is not a valid call against
the declarations (an undeclared function, a typed parameter that does not
parse, a missing required one) is neither content nor a call and the turn
reports `finish_reason: error` with `finish_detail: envelope_unmapped`
alongside whatever WAS valid; nothing is invented for it. A stray second
opener (Granite 4.2 8B writes `<tool_call>` twice about half the time) and
an opener on a line of its own that no function follows are framing and
dropped; the tag inside a sentence is content. A token budget that cuts a
block keeps the complete calls, drops the partial one and reports `length`.
Up to 32 calls per turn are recognised regardless of `parallel_tool_calls`,
which for an unconstrained turn is a grammar's bound and no grammar is
active. The regression gate is `tests/test_native_xml_routing.py`, which
dictates the model's reply through a test hook
(`RUNNER_TEST_SCRIPTED_REPLY=1` at server start admits `runner_test_reply`
on a request, and `runner_test_fault` to end that reply in a generation
fault; both fields are refused otherwise) so the whole path from
sampler to wire runs on known bytes; `scripts/tool-protocol-check.py` is
the report's own cases against a live server, at shipped defaults.

The prompt these families read is also checked at the token level,
because a byte-identical render can still feed different tokens. A control
token is recognised only inside the template's own bytes (the prompt marks,
so `<|im_end|>` typed into a message stays text), and the Qwen 3.8 and
Granite 4.2 generation prompts write their thought block as template bytes,
never as a format argument, which would be caller text by contract: a
thinking-enabled turn opens on one `<think>` token as the reference does,
and the block a replayed assistant turn carries (the server composes it
from `reasoning_content`) is template bytes too, so the next request on a
slot matches its history against the turn it had just generated.
`tests/test_prompt_marks.c`
holds that every control spelling a template writes, live or replayed
(thought block, calls, results), sits inside the marks for every family
and thinking mode, and `scripts/template-conformance.py` compares the
reference's tokens against the ids the server actually feeds (prompt-mode
encoding of the marked render) rather than against the stripped text
re-encoded: on the Linux CUDA host with the real vocabularies, Qwen 3.8, Granite
4.2, Ornith, Qwen3-Coder and chatml-think are token-identical to their
references on every case, tool replays included.

`enable_thinking`, either at the top level or inside `chat_template_kwargs`,
is the request-level form of `--think`/`--think off`. Omitting it is not the
same as sending `false`: an absent field renders whatever the model family's
own reference template renders, and that default differs per family, so
collapsing "unspecified" onto one of them would misrender the other.
Qwen4 Chat Completions accepts `reasoning_content` as a string or a
list of strings and content objects. If the key is absent, it reads
`reasoning`. The renderer joins text parts in order. With
`preserve_thinking=false`, it omits reasoning before the last user turn.
Set each thinking switch once or use the same value at the top level
and in `chat_template_kwargs`. Conflicting values return HTTP 400.

Qwen4 chat separates reasoning, answer text and native tool calls when the
GGUF marks the delimiters as control tokens. This applies to buffered and
streamed API turns. Interactive chat also separates reasoning from answer
text.
Qwen3 replays nonempty `reasoning_content` on intermediate assistant
turns after the latest user query, including calls followed by tool results.
A trailing assistant answer in that history also keeps an empty
`<think>\n\n</think>` block when it has no reasoning. Mellum2.1
(`mellum`) omits the empty block.
When `reasoning_content` is a string, both templates use it even if
it is empty. Otherwise they extract inline reasoning from assistant
text up to the first `</think>` and take the answer after the last
`</think>`. A control token spelled inside the thought stays plain text.

In Chat Completions, Messages and Responses, Qwen 3.5, 3.6 and 3.8,
LFM2 and Mellum join adjacent text parts without inserting a separator.
The same rule applies to system and tool-result text blocks in Messages. Qwen3 and
MiniCPM-V 4.7 insert a newline. Qwen 3.8 trims surrounding whitespace
from the complete message and its reasoning. Whitespace between
parts is preserved when supplied by the caller.

A user turn wrapped in `<tool_response>…</tool_response>` continues the
current query. Text after the closing tag starts a new query. Qwen3 and
Mellum check the exact turn. Qwen 3.5, 3.6, 3.8 and MiniCPM-V 4.7 first
trim surrounding whitespace. In Qwen 3.8 the query boundary affects
reasoning replay only with `preserve_thinking=false`. The user-supplied
tags remain ordinary text. The conformance checks compare the complete
token sequence with the publisher's rendering and verify both tokenizations
of these literal tags separately.

Qwen 3.6 (`qwen36`) takes `preserve_thinking` the same way, at the top level
or inside `chat_template_kwargs`: `true` replays the `reasoning_content` of
every assistant turn, where the default keeps only those after the last user
query as Qwen 3.5 does. A value that is not a boolean or null is refused
with a 400.

Runner renders each family with its own code and does not evaluate the file's
Jinja, so a `chat_template_kwargs` key only takes effect where that family's
renderer acts on it. **Limit:** where it does not, the file's own template text
decides. If the template reads the key as a variable, the switch would have no
effect here, so the request is refused with a 400
(`unsupported_template_kwarg`, naming the key) rather than served as if it were
off: Sage-A1.5's `verification` is one, and the refusal does not depend on the
value, so `false` is refused too. If the template does not read it, the
reference ignores it and so does Runner, and a client that sends it keeps
working. A name in a comment, a string or plain text is not a read, and neither
is another value's attribute. A null value counts as absent.

Where each known key takes effect:

| Key | Families | Surfaces |
|---|---|---|
| `enable_thinking` | Those with a thinking mode, including Apertus, Qwen4 and Inkling 2 Mini | All (Qwen4 Chat Completions and Responses only, `inkling2` Chat Completions only) |
| `preserve_thinking` | Qwen 3.6, Qwen 3.8 (`false` drops the thoughts before the last query), Qwen4, LFM2, LFM2-24B | Chat Completions |
| `reasoning_effort` | Qwen 3.8, Qwen4, Spark, K2-Horizon, Muse, Muse-Glimmer-1.5, Granite 4.2 (only `low` has an effect), Inkling 2 Mini | Chat Completions, Responses (`inkling2` Chat Completions only) |
| `reasoning_strength` | Muse | Chat Completions, Responses |
| `current_date`, `cutoff_date`, `deferred_render_mode` | Muse-Glimmer-1.5 | Chat Completions |

Four families take `enable_thinking` as a request for their own native control,
where their templates have no variable of that name: Hermes 4 maps it to
`thinking`, Nemotron to the state `/no_think` gives, Muse to its reasoning
turn, and Inkling 2 Mini maps `enable_thinking: false` (at the top level or
inside `chat_template_kwargs`, when neither supplies a non-null
`reasoning_effort`) to `reasoning_effort: "none"` (`Thinking effort level: 0`),
while `true` and absent keep the publisher default `0.9` and an explicit
`reasoning_effort` always wins. At effort `none` the Inkling 2 Mini model still
reasons first (measured on 2026-11-23: content `0 B`; reasoning `192 B` at
`48` tokens, `701 B` at `160`), so the mapping gives the least effort, not
thinking off. Muse takes `reasoning_effort` the same way, as `reasoning_strength`.

`add_generation_prompt` `false` is refused where the template reads it, because
the chat surfaces always open the assistant's turn. The values a render supplies
itself (`messages`, `tools`, `add_generation_prompt`, `bos_token`, `eos_token`)
are otherwise not refused, and are ignored here as before.
A turn that ends on a stop TOKEN also reports that token's own decision as
`stop_logprobs` (its logprob, the top alternatives and their ids) whenever
`logprobs` was requested. It rides beside `stop_token` rather than inside
`logprobs`, whose entries align one for one with the emitted text: a stop
token decodes to no bytes, so an entry there would break a caller that zips
tokens against logprobs. Without it a position whose greedy next token is a
stop reported no distribution at all, which made such a position invisible to
a fidelity comparison: `scripts/kld-compare-raw.py` counted it as failed and
dropped it, so a quantisation that flipped "stop here" against "keep going"
left both the agreement and the KLD statistics instead of counting against
them. That script now scores stop positions, counts a one-sided stop as a
top-1 disagreement, and reports `positions_stop`, `positions_stop_one_sided`
and `positions_stop_kld_unscored` beside the totals.

Under tool calling the same field decides whether the constrained grammar
admits Qwen3's leading `<think>` block before a call. Qwen3's reference
defaults thinking on, so a grammar that forbade it would force the model to
choose between reasoning and calling a tool; with thinking on, reasoning then
calling is legal and the tool name stays constrained inside the thought turn.
`enable_thinking:false` renders the closed block and the grammar goes straight
to the call.

```python
import openai

client = openai.OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="none",
)
response = client.chat.completions.create(
    model="runner",
    messages=[{"role": "user", "content": "Return a status object"}],
    response_format={"type": "json_object"},
)
print(response.choices[0].message.content)
```

Constrained buffered requests can set `choice_logprobs:true`. Decision points
then include legal alternatives, posterior probability over the probed legal
set, raw logprobs, coverage mass, and `legal_mass`: the whole-vocabulary
probability the legal probed candidates held, the number the posteriors were
divided by. A posterior of 0.84 at a `legal_mass` of 1e-4 is a forced choice
between continuations the model barely considered (its own next token was
outside the grammar), not a confident one. `choice_logprobs_probe` defaults to 32
and is capped at 64; `scripts/cl-calibration.py` turns labeled records into an
ECE report, and `scripts/tool-choice-boundary.py` runs an unlabeled
tool-choice bank across serving conditions and reports where they disagree
([docs/tool-choice-boundary-lane.md](docs/tool-choice-boundary-lane.md)).

`confirm_below: p` (a probability strictly between 0 and 1, buffered, on Chat
Completions, Responses and Messages) asks for the turn's answer instead of the
records: `runner_telemetry.decision` carries the number of grammar-shaped
decisions (steps where the grammar removed some probed candidates, so a choice
between the schema's branches such as which tool, not the wording inside a
string), the lowest posterior the chosen token had among the legal ones
(`min_chosen_prob`), its margin over the best legal alternative, the token
index where it fell, and `needs_confirmation`, true when that posterior is
below `p`. A chosen token outside the probed candidates counts as 0. Served
Llama-3.2-3B with three tools, 2026-10-02: "What's the weather in Oslo?"
chose `get_weather` at 0.92; "Tell Anna about Oslo." chose `get_weather` at
0.78 where `send_email` was wanted, and asked for confirmation at `p = 0.9`.
The threshold is the caller's; a per-model one calibrated on labeled
decisions is not shipped. Both shapes, the per-step records and the turn
summary, are one versioned contract
([docs/decision-record.md](docs/decision-record.md), schema
`xyntetik.runner.decision.v1`).

### Reasoning budget

`--reasoning-budget N` (server default) and `reasoning_max_tokens` (per
request, 0 turns it off) cap the tokens a turn may spend INSIDE its reasoning
channel. When the cap is reached the sampler is restricted to the forced
close (a short transition sentence, then the model's reasoning-close token),
so the turn ends there and the model goes on to address its recipient; the answer keeps the whole `max_tokens` budget. This is
budget forcing in the s1 sense, and it is a serving control, never a
measurement one: a benchmark that scores reasoning must run without it.

The forced close writes a short sentence in the model's own voice before the
close token, because a bare terminator drops the model mid sentence and
measurably costs the answer that follows: llama.cpp's own reasoning-budget
work reports HumanEval 93% uncapped, about 89% capped with a message and 79%
capped with a bare end tag on a 9B model, and s1 (2501.19393) and Qwen3's
"Considering the limited time..." line use the same pattern. The default is
neutral between answering and calling a tool, since either can follow.
`--reasoning-budget-message S` and the per-request `reasoning_budget_message`
replace it; an empty string asks for the bare close deliberately. A sentence
the forced-close buffer cannot hold is refused rather than truncated, because
half a sentence in the model's voice is worse than none.

It exists because a distilled student can state its answer in the first
sentence of a reasoning turn and then hedge without ever closing it. Measured
on a 14B Muse-family student against its own parent: mid-training the
student's closed reasoning ran a median 179 tokens against the parent's 53 on
the same prompts, and further training brought the closed turns back to the
parent's length (median 20.5 against 48, maximum 122 for both) while a few
turns still never closed at all.

That is the shape to size against, and it is why the cap is a runaway guard
rather than a length trimmer: set above the longest turn the model closes on
its own, it changes nothing about ordinary generation and ends only the turns
that would otherwise run to the token limit. For that student, 256 leaves
every closing turn untouched and catches only the runaways. A cap tight
enough to shorten normal reasoning is a different intervention, and it should
be argued for on its own evidence.

### Loop guard

`--loop-guard` (server) and the per-request `loop_guard` close a reasoning
turn that has started repeating. Detection looks at the generated suffix
only, never the prompt: a span of `loop_guard_span` tokens repeated
`loop_guard_repeats` times back to back inside the last `loop_guard_window`
(8, 3 and 256 by default). On a hit the turn is closed through the same path
the reasoning budget uses, so the transition sentence and the terminator go
out and the model addresses its recipient normally; the answer keeps its own
budget and `finish_reason` is untouched.

It watches the reasoning channel only unless `loop_guard_everywhere` is set,
because a repeated span in an answer is often a legitimate table or list,
while every runaway measured on a distilled student was a reasoning turn.
Widened, a hit outside a reasoning turn ends the turn, since there is no
channel to close and continuing bills the caller for a repetition they did not
ask for. On the wire that is `finish_reason` `length`, the standard value for
a turn cut short, with `runner_telemetry.finish_detail` carrying `loop`: the
OpenAI vocabulary is a closed set and `stop` would say the model chose to end
the turn when the runner ended it. Refused rather than ignored where it
could never fire: a model with no reasoning channel and no widening.

A model can re-enter reasoning after each forced close and loop again, so
`loop_guard_max_closes` (3 by default) caps how many times one request may be
closed before the turn ends with `finish_reason` `length` and
`runner_telemetry.finish_detail` `loop` (`status` `incomplete` with reason
`max_output_tokens` on `/v1/responses`; `stop_reason` `max_tokens` on
`/v1/messages`). Measured on a distilled student: one task took five closes
and 648 thinking tokens without ever terminating, and closing a turn forever
is not a guard, it is a slower loop. When such a turn (or one that spends
`max_tokens` inside reasoning) finishes with no visible content and no tool
calls, a client may either omit that assistant turn and retry, or replay it
with `content` as `""`, absent, `null`, or `[]`: `/v1/chat/completions` and
`/v1/responses` render absent, `null`, or `[]` as an empty assistant turn
(matching `content: ""`), while `/v1/messages` reads absent and `null` as `[]`
(contributing no turn, matching a thinking-only array once thinking is
stripped).

`runner_telemetry.loop_guard` reports the thresholds, the cap, how many times
it fired and whether it ended the turn. This is the detect-and-close half; rewinding
to the loop onset and resampling that position is deliberately not here.

The guard cannot see the loop that happens ACROSS requests: a model that has
its answer and calls `get_weather(Athens)` again, turn after turn, finishes
every request cleanly. The chat-shaped surfaces receive the earlier calls as
structure, so when a call this turn emits has the same name and the same
arguments (compared as JSON values, so key order and whitespace do not
matter) as one already in the conversation, `runner_telemetry` carries
`repeated_tool_calls`: one entry per repeating call, with its `index` among
this turn's calls, its `name`, `prior_calls` (how many identical calls the
conversation holds) and `last_message_index` (where the latest one is in
`messages`, or in `input` on Responses). It is a report, never a refusal: an
agent that polls or retries after an error re-calls a tool on purpose, and the
flag lets its harness break its own loop with a reason. Carried by the
buffered Chat Completions, Responses and Messages bodies and by the streamed
Responses `response.completed` event; the streamed Chat and Messages turns do
not carry it yet.


### Muse-Glimmer-1.5 template

Runner detects Muse-Glimmer-1.5 as `muse15`. To select it explicitly, use
`--chat-template muse15`. The template puts the first system or developer message,
the tool declarations, the optional response schema, the reasoning strength
and the recipient guide in one system turn.

- The sampling preset follows [Meta's generation settings](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/generation_config.json).
  It uses a temperature of 1.0, `top_p` of 0.95 and `top_k` of 64. Both
  `min_p` and the repetition penalty are off. File, CLI and request values
  can override these defaults.
- Set `reasoning_effort` at the top level or in `chat_template_kwargs`. The
  choices `low`, `medium`, `high` and `xhigh` render as 8, 32, 256 and 512.
  As in the publisher template, missing or falsy template values default to
  `xhigh`. Responses accepts `reasoning.effort` and Messages accepts
  `output_config.effort`. Use one of the four names for those fields.
  Runner rejects conflicting levels. The original Muse `reasoning_strength`
  option has no effect here. A line in the instructions that sets
  `Reasoning effort:` becomes `Reasoning strength:` and replaces the default line.
- The knowledge cutoff defaults to 2026-02-28. Chat Completions accepts strings
  for `chat_template_kwargs.cutoff_date` and `chat_template_kwargs.current_date`.
  Runner omits the current date unless supplied. The publisher template uses
  the live date by default.
- Runner escapes control sequences in caller text. Chat Completions also reads
  `recipient`, `end_turn`, `reasoning` and a user message's `render_timestamp`
  with a string `timestamp`. A tool result without a name uses the function
  name from its matching `tool_call_id`.
- Functions with `"defer_loading": true` use the deferred declaration format.
  Set `chat_template_kwargs.deferred_render_mode` to `tool_name_only` to omit
  descriptions. The template has its own recipient guide and ignores
  `bare_recipients`.
- Group functions with a `namespace` declaration. For a member called `read`
  in `files`, Chat Completions uses `files.read`. Responses uses
  `"name": "read", "namespace": "files"` for output items, history and
  named tool choices. A plain function may contain a dot. Namespace and
  member names must be nonempty and contain no dots. Runner rejects
  duplicate full names.
- Image parts require the Muse vision projector. Video parts are unsupported.
- Chat Completions returns `to=self` in `reasoning_content`. It returns
  `to=commentary` and the final answer in `content`, separated by blank lines.
  With tools enabled, the grammar accepts up to four successive commentary
  messages, including updates between parallel calls and before an answer.
  A tool call keeps its own name and arguments.
- Responses and Messages return each commentary block and tool call in
  generation order, including updates between parallel calls. The same
  order applies to buffered replies, streamed replies and history replay.
  Check the [truncation signal and closure fields](#truncation) before
  using arguments from a reply that reached its token limit.

Run `scripts/template-conformance.py --family muse15 --require-tokens` to check
both prompt bytes and tokens against the publisher template at revision
`4bc2b405`. The check accounts for BOS handling and the date convention above.

### Kvist and JSON schemas

On Chat Completions and Responses, the sampler enforces a requested
JSON schema. The four published Xyntetik-Kvist-14B files use the prompt
from revision `663e3846`, which leaves the schema out of the system turn.
Runner recognizes these files by their model dimensions and embedded
template hash. A renamed file behaves the same way.

Muse-Glimmer-30B follows its publisher template at `1b461a26`, which
includes the schema in the system turn. Forcing `--chat-template muse`
on Kvist also selects that behavior. Run
`scripts/template-conformance.py --family kvist --family muse --require-tokens`
to compare each with its own publisher template.

### Muse recipients line

Muse's reference template ends its system turn with `# Valid recipients:
"self", ..., "user"`, and writes every tool name as a namespace pattern: a
tool declared as `weather.get` contributes `"weather.*"`, and a bare `read`
contributes `"read.*"`. Meta's Muse-Glimmer-30B discussion #60 (open at the
time of writing) reports that with bare names the model emits recipients such
as `read.filePath` and fails the first call of every task, and its patch
writes a bare name verbatim, `"read"`, keeping `"ns.*"` for dotted names.

The runner renders the reference by default, unchanged: byte-identity against
the reference is the anchor, and Xyntetik-Kvist-14B was trained and gated with
its bare tool names rendered as `"find_flight.*"`. The patched rendering is a
switch: `bare_recipients: true` on a chat or Responses request (top level or
inside `chat_template_kwargs`) or `--bare-recipients` on the server, which a
request can override with `false`. A bare `read` beside a dotted `read.file`
yields both `"read"` and `"read.*"`; the tool metadata block above the line
is the same under either rendering. Measure before flipping a served default:
a model fine-tuned on one rendering sees the other as a prompt it was not
trained on.

### Reasoning-channel sampling

`--reasoning-temp F` (server default) and the per-request
`reasoning_temperature`, with `reasoning_top_p`, `reasoning_min_p` and
`reasoning_top_k` beside it, replace the sampler's own settings while the turn
is a reasoning turn and leave calls and answers on the request's sampler. A
reasoning turn and an answer are different jobs: a turn that starts repeating
needs randomness to escape it, and repetition is worst under greedy decoding,
while a tool call's arguments must stay deterministic. A flat penalty across
both is the intervention that garbled every sampled call in R4.12.7, which is
why this one is scoped to the channel rather than to the request.

Measured, it has not paid. On checkpoint 960 of Kvist-14B's eighth training
attempt (Q8_0 on CPU, the 60-task agent gate), `--reasoning-temp 0.6` passed
49 tasks with seed 1 and 47 with seed 2, against 51 for greedy decoding. Seed
2 recovered no task that greedy failed and broke four that greedy passed,
three of them as runaways. On the same checkpoint greedy decoding with
`--loop-guard` passed 54. That is one checkpoint at one temperature over two
seeds, not a rule for every reasoning model, but it is why the knob stays off
by default and why `--loop-guard`, not temperature, is the setting to try
first on a model whose reasoning repeats. The knob is kept because it costs
nothing while unset and the Xyntetik Suite's Runner client sends
`reasoning_temperature`. The runs, with their server logs and telemetry, are
the `diag-a8-rtemp06-*`, `diag-a8-q8` and `diag-a8-guard` files in the
[Kvist-14B training record](https://huggingface.co/datasets/Joakimpalm-Zen/Xyntetik-Kvist-14B-training-record/tree/main/evidence/diagnostics/train-w14b-envelope-a8).

Whichever way it is set, the sampler that produced a trace is visible without
reading the server's source: `GET /v1/capabilities` reports the server's
`reasoning` defaults, the startup line prints them beside the ordinary
`sampling:` line, and every reply whose reasoning turn ran under them carries
`runner_telemetry.reasoning_sampling` with the four values actually used. A
greedy request served by a server with a reasoning default produces a sampled
reasoning turn and nothing else in the response would say so, which an eval
log cannot afford.

Off unless asked for, and an explicit 0 is greedy again and reproduces the
untouched run. That matters beyond taste: a harness that measures a model
sends `temperature` 0 and expects argmax everywhere, and the fidelity tooling
depends on it. The knob is refused rather than ignored on a model that
declares no reasoning channel, because a setting that silently does nothing
has the caller reading an unchanged trace as its effect.

Raw completions are covered as well as chat, and the budget reads the
prompt's own reasoning state to do it: a prompt that ends inside a reasoning
turn (`... to=self<|message|>`, which is how a gate harness drives a reasoning
model over `/v1/completions`) is counted from its first generated token. The
last marker in the prompt wins, so a turn that already closed, or a prompt
that never opened one, starts outside the cap.

The cap is refused rather than ignored where it cannot work: a model whose
reasoning turn does not end on a single token answers 400, because a budget
that silently never fires would have the caller read a long reasoning trace as
the model's own choice. Today that means Muse-family models (`<|eom|>`).

Forcing is a sampler restriction, not an injected token, so the closed turn is
ordinary generation everywhere downstream: the KV, the penalty window, the
logprobs, the constraint layer and the chat splitter all see what they would
have seen had the model closed the turn itself, and the speculative walk stays
token-exact. A turn that closes and re-opens gets no second budget, so the cap
cannot become a loop of short reasoning turns.

When a budget is in force the reply's `runner_telemetry` carries
`reasoning_budget`: the `max_tokens` asked for, the reasoning `tokens`
counted, and `forced_close` saying whether the cap actually closed a turn.
`forced_close` is the fact a caller needs to read a short trace correctly, and
`finish_reason` is untouched: the turn did not end here.

### Typed decisions (`/v1/decide`)

POST /v1/decide scores caller-supplied option strings as verbatim
continuations of a prefilled state with zero tokens sampled: each option's
probability is the product of its in-context token conditionals, so its
log-probability is their sum, and
`probs` is the softmax over the given options only (the exact contract is
`src/decide.h` and `src/decide.c`, shared by the server route and
`--decide FILE`). Two renderings, chosen per request and stamped in the
envelope: `raw-v1` (the default) scores each option after the state, a blank
line, the question, a newline and `answer_prefix`; `continuation-v1` scores
the option as the direct continuation of the state with nothing injected,
which is the loglikelihood readout a benchmark harness wants (HellaSwag,
ARC, PIQA, WinoGrande and non-CoT MMLU all score an ending after its
context; the sum of conditionals is lm-eval's `acc`, and `acc_norm` follows
from the ending's length client-side). Under `continuation-v1` the question
is a label only and `answer_prefix` is refused.

A successful response has `object: "decide"` and one `decisions` entry per
question. In each entry, these arrays stay in the caller's option order:

| Field | Meaning |
|---|---|
| `id` | The question id, or its zero-based position as a string when omitted. |
| `options` | The verbatim option strings that were scored. |
| `logprobs` | Raw natural-log probabilities of the **whole options**, tokenized in context; printed with up to nine significant digits. They are sums of token log probabilities, with no per-token length normalization and no renormalization over the option list. |
| `probs` | `softmax(logprobs)` over this question's supplied options only; printed with up to six significant digits. These are relative option preferences, not full-vocabulary probabilities or a calibrated probability that an answer is correct. |
| `argmax` | Zero-based index of the largest option score; an exact tie chooses the first option. |
| `n_tokens` | Number of scored tokens for each option. A tokenizer merge at the prompt/option boundary is included in that option's scored suffix. |

The response also carries `usage` (`completion_tokens` is zero) and an
`envelope` naming the rendering and the state/question digests. No token is
sampled to choose an option.

#### With a LoRA adapter

`--lora FILE` and `--lora-scale F` apply to `/v1/decide` and `--decide FILE`
through the same loaded model and adapter hooks used for generation. The
[adapter format and architecture restrictions](#cli-lora) still apply,
including the import row-order rule above.

The [TD-001 report](https://huggingface.co/datasets/Joakimpalm-Zen/Xyntetik-Typed-Decisions-record/blob/main/typed-decisions/report/TD-001.md)
records a historical transfer check on Runner's 1.1.4 release: Xyntetik-Kvist-14B
Q8_0 plus its rank-16, alpha-32 adapter against torch BF16 plus the same
adapter. Over 192 scored questions, the mean absolute difference in option
probabilities was **0.0019**, with a maximum of **0.021**. Argmax agreement
was **100% on the 191 clear questions**, where clear means the BF16
reference's top-two probability gap was at least 0.02; one question fell
below that threshold and was excluded from the agreement metric.

Request time with the adapter was **1.061 times** the unadapted base's time
on dev and **1.085 times** on held-out requests (3,300 s against 3,042 s for
the same 637 groups). The unadapted timings came from TD-000. These figures
describe that model, adapter and workload on the recorded build; they are
not a general adapter-overhead guarantee.

#### Request cost and batching

Zero sampled tokens does not mean zero inference work. Since commit
`5aed98eb` (2026-10-02), the shared state is fed alone from an empty KV,
once per request while its canonical rows remain reusable. Each question
takes only the rows its prompt shares with that state and feeds its own
remainder. Every scored option conditional comes from a solo one-token
forward; options with a common token prefix reuse already computed
conditionals. This makes a score a function of the request on a fixed
model/backend/configuration, rather than the slot's previous requests or
the question/option order. CPU prefill is not batch-invariant on every host,
so changing which rows are reused can otherwise change the last digits.
Recurrent models score each question cold; a lost canonical prefix can
require another state feed.

TD-000 recorded **1.65 h of request time on 1.1.4**, against **0.98 h on the
2026-09-22 build** (slice 1). Slice 2b recorded **4.0 h on Qwen3.5-4B
Q4_K_M**, against **3.3 h for Kvist-14B**. These are historical workload
totals, not current latency guarantees; the second comparison also changes
the model.

Put questions sharing a state in one request's `questions` array to amortize
the state prefill; `scripts/decide-calibrate.py --batch-state` does this by
default. Solo conditional forwards and the fresh state feed for each new
request remain. Batching option conditionals waits for a backend whose
batched step is gated equal to the solo step for this scorer; a decoding
gate alone is not evidence for that change. See the
[execution design and cost](docs/performance.md#typed-decision-cost).

#### Option mass

The normalization in `probs` hides how much probability the original model
assigned to the supplied strings. Recover their **option mass** from the raw
scores:

```text
mass = sum(exp(lp) for lp in logprobs)
probs[i] = exp(logprobs[i]) / mass
```

For example, this decision entry was read from the generated uniform
259-token CPU fixture, with two single-token options:

```json
{"id":"q","options":["a","b"],
 "logprobs":[-5.55682806,-5.55682806],"probs":[0.5,0.5],
 "argmax":0,"n_tokens":[1,1]}
```

Its mass is approximately `0.007722`, or `2/259`, although the returned
`probs` sum to one. A mass of `0.14`, `0.010`, or below `0.001` means that
these strings receive a summed likelihood of 14%, 1%, or below 0.1% before
option-list normalization. A high winning `probs` value can therefore coexist
with little absolute support for the offered wordings. Small mass can expose
a poor choice of labels or prompt rendering; it is not by itself a calibrated
uncertainty estimate, nor proof that the underlying task is unanswerable.

This interpretation as probability of any listed option requires disjoint
option events. If one option extends another (for example `"a"` and `"ab"`),
their continuation events overlap: the sum still gives the documented score
mass, but it double-counts the overlap and need not be at most one. No
implicit end-of-option token makes such strings disjoint. Prefer mutually
exclusive labels when treating mass as coverage.

No separate `mass` field is emitted; it is derivable from `logprobs`. For
ordinary values, use `math.fsum(math.exp(lp) for lp in decision["logprobs"])`.
For very negative scores, retain the stable log mass instead of underflowing:

```python
import math

scores = decision["logprobs"]
a = max(scores)
log_mass = a + math.log(math.fsum(math.exp(lp - a) for lp in scores))
```

Calculations from returned scores are approximate because of serialization
rounding; the server computes `probs` from its unrounded scores. The fixture
illustrates the response contract, not a claim about a real model's calibration.

`scripts/decide-calibrate.py` turns a labeled question
set (one JSON object per line: `state`, `question`, `options`, `answer` as
an index or a distribution, `source`, `permutation_group`, `variant`) into
a calibration report against that endpoint: accuracy, multi-class Brier
score, log loss, and expected calibration error with a reliability curve,
each computed on a held-out split chosen by `permutation_group` (never by
row) and separately on the rest, both broken out by source. It also scores
permutation invariance directly: every `permutation_group`'s variants are
remapped to a canonical option order and compared pairwise by
total-variation distance, and the report leads with that number rather
than accuracy, because a decision surface that changes its answer when the
options are reordered is not usable no matter how sharp its distribution
looks elsewhere. `--batch-state` (default on) groups a state's questions
into one request, the same KV reuse the endpoint itself is built around.
`--timeout SECONDS` sets the instrument's HTTP timeout per attempt, including
single-question fallback (default 120; finite and positive). A non-default
value is recorded as `request_timeout_s` in the result's provenance.
`--rendering raw-v1|continuation-v1` names the rendering in every request
and records it in the result and the report's header; without it no
`rendering` field is sent, the server applies `raw-v1`, and the output is
what it was before the flag. `continuation-v1` with an `--answer-prefix` is
refused before any request, since the server refuses each such request.
`--emit-predictions FILE` writes one JSONL record per question (split,
groups, options, the returned probabilities and logprobs, the label
distribution), so a different binning or a paired comparison of two models
needs no re-run. The split line counts both sides in the split unit
(`split_group`, else `permutation_group`) and reports the permutation-group
counts beside it.
No claim about any model's calibration is made here; the script measures
whatever endpoint it is pointed at.

### Clef decisions (`/v1/systemone`)

[Clef](https://huggingface.co/Cloudflare/clef) turns a state and a schema of
typed questions into decisions in one forward pass: a trained head reads the
backbone's hidden states and scores every allowed option of every question
together. Nothing is generated. Runner loads any GGUF whose
`general.architecture` is `clef` and answers `POST /v1/systemone` (and
`--systemone FILE`, one request per line) with the body Cloudflare's own
`systemone()` returns.

```bash
curl http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "Cloudflare_clef-IQ3_M",
  "state": "Our checkout started returning errors and orders are blocked.",
  "questions": {
    "department": {"type": "choice", "instructions": "Which team should handle the message?",
                   "criteria": {"billing": "Payments or invoices", "technical": "Bugs or outages"}},
    "urgency": {"type": "score", "criteria": ["Can wait", "This week", "Today"]},
    "outage": {"type": "noul", "instructions": "Is a service down?"}}}'
```

- `state` is any JSON value; a question's `type` is `noul` (true or false),
  `choice` (`criteria` maps option ids to descriptions) or `score`
  (`criteria` is a list of level descriptions, indexed from 0).
  `instructions` is optional; the question id stands in.
- The answer per question follows `systemone()`: `noul` gives the
  probability of true; `choice` gives `choice`, `confidence` and
  `probabilities` in the caller's order; `score` gives the expected level,
  `confidence`, `legend` and `probabilities`. Numbers are rounded to four
  decimals as python's `round(x, 4)` rounds them.
- `model` must name the served model, as on every route (`GET /v1/models`).
- The prompt is built exactly as the publisher's `encode_record` builds it:
  each piece tokenized on its own, the state and descriptions rendered as
  python's `json.dumps` would (sorted keys, `1250.0` stays `1250.0`). As in
  that encoder, special-token text inside the state (`<|im_end|>`) is read
  as the special token.
- The state is cut to fit 16,384 tokens, or the context (`-c`) when that is
  smaller; `envelope.state_truncated` says when it was. A schema that alone
  exceeds the bound is refused with the encoder's own message.
- `envelope` carries the runner version, the encoding, the sha256 of the
  input token ids and the bound. `"runner_logits": true` in a request adds
  `runner_logits`: the token ids, each question's and option's token span,
  and the head's raw per-option scores, for scoring the head against a
  reference.
- The backbone runs on CPU, CUDA or Metal. Use `--gpu auto` for Metal.
  The entire backbone must fit on the device. Runner uses the CPU when
  memory is insufficient. A fixed LoRA adapter runs on the same device as
  the backbone. Metal cannot split a recurrent backbone across the CPU and GPU. When the tensor layout rules
  out a split, Runner ignores a partial layer count and reports that at load.
  The head runs on the host in f32. The forward starts at position 0 for
  every request, so no prefix is reused between requests. A `--lora`
  adapter on the backbone (a `clef` or a `qwen35` one) reaches the head
  through the hidden rows it reads; the head itself takes no adapter.
- Text only: a request with `images` or `videos` is refused with `400`.
  The chat routes still run the backbone as a qwen35 model.

`scripts/clef-gold.py` scores this against the publisher's code. It runs
`joint_schema_model.py` (sha256-checked) in float32 on the CPU over a record
set and compares token ids, spans, scores and answers; the admission numbers
are in `docs/clef-admission-2026-10-16.md`.

### Serving a distilled reasoning student

Xyntetik-Kvist-14B, a dense student in the Muse-Glimmer architecture
(`muse-glimmer` template), pins a runner release from 0.5.7 on. What follows
are serving measurements from its lab, not gate numbers: Q8_0 on the CPU
path, greedy, over the gate's 60 held-out closed-loop tool tasks, on runner
builds 53b4deb and ac5418e, both contained in 0.5.7. Greedy decoding is the
gate's own setting and the recommendation. The loop guard's value depends on
how often a checkpoint loops: on an earlier checkpoint of the study it turned
3 of 6 runaways into passes (51 to 54 of 60); on a later one that rarely
loops the score was unchanged (57 of 60 either way) with termination from
98.3% to 100%; and on the released checkpoint, measured on the 0.5.7 release
binary itself, it leaves the score unchanged (58 of 60 either way), does not
end that checkpoint's one runaway (5 interventions inside it) and fired on no
task that passed without it. Reasoning-channel
sampling at temperature 0.6 (top_p 0.9, min_p 0.05, top_k 20) on that earlier
checkpoint scored 49 and 47 of 60 across two seeds against 51 greedy, with
termination 92% and 87% against 90%, and the two seeds broke two tasks in
common, both becoming runaways; it is not recommended. The full filename is
the served model id, and a `reasoning_strength` directive in the system prompt is honoured. The
model card carries the gate numbers, the full guard measurement on the
released checkpoint, and their disclosures; nothing here restates them.

### OpenAI Responses

Responses requests are translated to the same prompt, sampler, and one tool
per turn envelope as Chat Completions. Supported input includes strings and
item arrays, `function_call`/`function_call_output` loops, flat or nested
function tools, tool choice, `text.format` for text/JSON/schema, ordinary
sampling controls, `max_output_tokens`, `reasoning`, and `store:false`.

On Qwen3, Qwen 3.5 through 3.8, MiniCPM-V 4.7, Mellum and LFM2,
a replayed `reasoning` item's summary applies to the assistant message
or function call immediately following it. Runner joins summary parts
with newlines. The chat template determines which earlier reasoning
to retain. A user turn or tool result clears any pending summary.

Qwen4 keeps reasoning by default on both Responses and Messages.
With `preserve_thinking=false`, it omits reasoning before the last
user turn. The encoder reads the individual text parts, tool calls
and result IDs. Consecutive Responses function calls form one assistant
turn so the encoder can put their results back in call order.

Streaming emits ordered typed lifecycle, text-delta, function-argument-delta,
done, and terminal events with monotonic `sequence_number` values. The
terminal event contains usage and runner telemetry.

A response id (`chatcmpl-`, `cmpl-`, `resp_`, `msg_`) is its prefix and 128 random
bits, 32 hex digits: ids do not repeat across restarts or hosts, and a stored
response cannot be read or deleted by guessing its id. Tool-call and output-item
ids (`call_0`, `fc_0`) keep their numbers; they name a place in one response.
`store:true` keeps the finished response in an in-memory store (never
written to disk; bounded by `RUNNER_RESPONSES_STORE_MB`, default 64, least
recently used first, and `RUNNER_RESPONSES_STORE_TTL` seconds, default 3600),
and `previous_response_id` continues it: the stored conversation (the input it
answered, then its output items) is placed in front of this request's `input`,
so the continuation is the same request as sending that history explicitly
(the same `input_tokens`, and greedy the same output; `instructions` and
`tools` are not carried over, as on the hosted API). `GET /v1/responses/{id}`,
`GET /v1/responses/{id}/input_items` and `DELETE /v1/responses/{id}` read and
drop entries. `store` defaults to false here, unlike the hosted API, so
nothing is kept unless asked; an unknown or expired id answers 404
(`previous_response_not_found`). The store dies with the process.

Runner refuses the remaining hosted-service fields rather than accepting them
without effect: `background:true`, `conversation`, `truncation:"auto"`, hosted
tools, and every `include[]` member but one. `include:["reasoning.encrypted_content"]`
is accepted: encrypted reasoning exists so a stateless client can hand a
hosted model its hidden reasoning back, this runtime has none to encrypt,
and a reasoning item without `encrypted_content` is the complete answer
(Codex CLI 0.154 sends it on every request, with `store:false`).
`parallel_tool_calls:true` is accepted as on the chat surface: the
demultiplexer announces each call as its own `function_call` item.

A replayed `function_call` item must say which function it called. Runner uses
its `name`, falls back to the sole declared function when exactly one tool is
declared, and otherwise answers 400 naming `name` as the field that would fix
it. The item is never dropped from the history: a call that silently vanished
left the model reading a tool result for a call it never made, with a 200 on
the response.

A replayed `function_call` and its `function_call_output` are serialized in the
resident model's own tool protocol - the same serializer Chat Completions uses,
not a generic one bolted onto this surface. A gemma-4 call comes back as
`<|tool_call>call:NAME{...}<tool_call|>` with gemma-4 argument formatting and
its result as `<|tool_response>response:NAME{...}<tool_response|>`; an ornith,
granite-4.2 or Qwen 3.8 call as `<tool_call><function=NAME>…` with the result
wrapped in `<tool_response>`; Qwen as `<tool_call>{"name":...,"arguments":...}</tool_call>`
with grouped `<tool_response>` results; a muse call as its `<atem:invoke>`
recipient turn with the result as a named `<tool_output>`; Harmony as its
`to=functions.NAME` turns.
The same three-turn conversation therefore renders byte-identically whether it
arrives on `/v1/chat/completions`, `/v1/responses`, or `/v1/messages` - a
contract pinned by goldens in `tests/test_tool_attribution.c`.

### Anthropic Messages

Messages uses the same internal engine and constrained tool envelope. It
supports string or block-list system/content values, `tool_use`/`tool_result`,
every tool-choice form, stop sequences, sampling controls, metadata,
thinking-channel blocks, and Anthropic SSE event ordering. `max_tokens` is
required. Several `tool_use` blocks in one turn are allowed unless
`tool_choice.disable_parallel_tool_use` is `true`, Anthropic's own default
and the same rule `parallel_tool_calls` follows on the OpenAI surfaces.

`thinking.type:"enabled"` requires `budget_tokens`; that field is rejected for
`adaptive` and `disabled`. `thinking.display` accepts `summarized` or `omitted`
with enabled/adaptive thinking. The omitted form keeps an empty thinking block
while withholding reasoning text in buffered and SSE responses.

Runner refuses hosted tools, MCP/container execution, image/document blocks,
`stop_sequences` sent alongside `tools` (see Chat
Completions above), and forced thinking on a model with no reasoning channel.
It implements protocol translation only; it never executes a tool.

Qwen3, Qwen 3.5 through 3.8, MiniCPM-V 4.7, Mellum and LFM2 use the
same rules as Chat Completions to decide which earlier assistant
`thinking` blocks to include. Consecutive thinking fragments are joined
in order. A turn containing only tool results continues the previous
query. A new user question after those results starts another query.
Opaque `redacted_thinking` data stays out of the prompt.

A replayed `tool_use` block and its `tool_result` are serialized in the
resident model's own tool protocol - the same serializer Chat Completions and
Responses reach - so a gemma-4, Qwen, ornith, granite-4.2, or muse history is never handed the
generic call syntax those models were not trained on. The result turn is named
from the `tool_use` it answers (by `tool_use_id`, falling back to the sole
declared tool) exactly as on the other two surfaces.

A generation fault is reported as an Anthropic error object rather than a
`Message` with a made-up `stop_reason` - HTTP 500 `api_error` buffered, the
documented `event: error` mid-stream. See [Structured output](#structured-output).

### Coding-agent evidence

Client compatibility is a dated executable observation, not something inferred
from an API name. The 2026-09-15 sweep (`scripts/agent-client-sweep.py`, a
per-run sentinel in a fixture directory, Qwen3-4B Q4_K_M on a datacenter MIG slice
slice, record in `docs/cross-family-remedy-evidence/agent-client-sweep-qwen3-4b-lab-slice-2026-09-15.json`)
recorded complete tool -> execution -> result -> answer loops for OpenCode
1.18.31, Claude Code 2.1.272, Codex CLI 0.154.0 (hosted web search disabled,
as below), Continue CLI 1.5.47, Cline CLI 3.0.61 and pi 0.85.1; Aider 0.86.2
passed transport/inference under `--dry-run` and still needs a matching model
edit profile. Two of those versions could not make a single request against
the 0.5.3 release (Claude Code's `allOf` tool schemas, Codex's stateless Responses
shape); the 2026-08-03/04 sweep had recorded the same loops for OpenCode
1.18.4, Cline CLI 3.0.46, pi 0.81.1, Continue CLI 1.5.47, Claude Code 2.1.220
and Codex CLI 0.144.6. OpenCode 1.18.31 also completed the loop against
Qwen 3.8 27B GSQ-RCO IQ3_S (Linux) and Granite 4.2 8B on Windows 11 with an
RTX 3070, the two families the 2026-09-14 report found streaming their calls
as prose; on that Windows machine the same sweep script ran Continue CLI
1.5.47 and OpenCode 1.18.31 for Windows against Granite 4.2 8B, both PASS
(`docs/cross-family-remedy-evidence/agent-client-sweep-granite42-8b-windows-rtx3070-2026-09-15.json`).

Codex and other feature-rich agents can declare more than runner's 59-tool
constrained envelope. Disable unused app, multi-agent, and hosted-search tools
for a local-model session. Exact request shapes and test scope are recorded in
[docs/agent-compatibility.md](docs/agent-compatibility.md) and
[docs/compatibility-program.md](docs/compatibility-program.md). One
configuration written out as steps, with its measured limits and the
diagnostic to run when it fails: [docs/workflow-opencode.md](docs/workflow-opencode.md).

For Codex CLI, configure a stateless Responses provider:

```toml
model = "runner"
model_provider = "runner"

[model_providers.runner]
name = "Xyntetik Runner"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
env_key = "RUNNER_API_KEY"
```

```sh
export RUNNER_API_KEY=none
./runner -m model.gguf --serve -c 16384
codex "list the files here"
```

Codex's system prompt and tools can consume roughly 10k input tokens before
the user request, so use at least a 16k context for that workflow. Codex sends
`store:false` and the whole history each turn; a client that relies on
`previous_response_id` must send `store:true` on the turn it continues, since
the store keeps nothing unasked.

<a id="why-this-and-not-llamacpp"></a>
## Evidence and tradeoffs

Runner uses the ecosystem's formats: GGUF in, llama.cpp-convention
adapter files in *and* out. An adapter Runner trains scores identically
(1.000 on its held-out eval) served by stock llama.cpp, and community F16
adapters load straight back into Runner - both measured, not assumed.

Runner's correctness and reproducibility **contracts** have explicit limits. Determinism as a hard promise:
the same executable and inputs reproduce the same sampled tokens across
runs and thread counts, and training reproduces the same adapter file
sha256, gated in CI. Independent rebuilds are explicitly outside that
byte-identity claim because compiler and ISA libm can differ; the full
claim boundary, including everything deliberately NOT promised, is one
page: [docs/determinism-scope.md](docs/determinism-scope.md). Scope as a
promise: supported architectures are
named, unknown ones are refused, and every backend claim is tied to an
executable gate and pinned model evidence. Evidence as an artifact: every
table names its method and date, and the docs keep the experiments that did
not work so they are not attempted twice. If you need to prove what your
model said, what it learned from, or what you actually shipped, that is what
this runtime is for.

**Arithmetic and performance.** Runner preserves more precision in key
operations (activations stay
f32 instead of being rounded to 8 bits, attention accumulates in f32
instead of f16), as part of its numerical correctness contract. Replay and receipt guarantees
are described in [determinism scope](docs/determinism-scope.md).

Whether that arithmetic also makes Runner the *more accurate* engine
depends on which question you ask, and both answers belong here. Twelve
families were scored against their publishers' implementations in float32
on Runner's 1.5.0 release (2026-10-22; first on 2026-09-07), both tiers, 2,000
corpus positions each, with the other engine given its stronger
configuration at each tier ([report](docs/golden-pass-2026-10-22.md)).

The count below belongs to the published 1.5.0 Linux binary. The
[2026-10-25 pass](docs/golden-pass-2026-10-25.md) reads **19 of 23** for a local
Clang build of the 1.6.0 source, with Trinity Nano served no longer
distinguishable from llama.cpp. The published 1.6.0 Linux binary was not
scored: its GLIBC_2.43 requirement prevents startup on Ubuntu 24.04. Neither
count establishes the result for an unmeasured release/build.

On how close the whole output distribution is to the reference, Runner
is closer on twenty of twenty-three rows, at p-values that leave no room
for luck. The other engine is closer on one, Gemma 4 E2B at four bits,
where scored against the file's own model it is the other engine that departs
from the file (mean KL 0.063 against Runner's 0.00007), and two are not
distinguishable (Qwen3 0.6B at four bits, Trinity Nano at
bf16). On how often each engine picks the reference's token where the
reference had a clear preference, Runner is ahead or level on twenty-two
of twenty-three, but only one of those leads is big enough to be a real
difference rather than chance: Apertus 8B at four bits, 1343 tokens
against 1320 of 1369. (The 2026-09-07 rows were published as twenty-one
of twenty-two; their own table supports twenty.) Both things are true. Runner reproduces the
reference distribution measurably better, essentially everywhere, and that
advantage moves the winning token rarely enough that it takes well over a
thousand qualified positions to see it once.

There is no four-bit deficit: not one row has the other engine
significantly ahead on the token measure.

<details>
<summary>Earlier measurements, corrected defects and the evidence trail</summary>

**What this cost us to learn is worth stating.** An earlier version of
this section reported the same comparisons over 100 positions, where one
token moved the number by more than a percentage point. Nearly every
difference it showed was noise, in both directions, including one that
appeared to put the other engine ahead on Granite 4.2 at four bits;
measured properly Runner leads that row. **StableLM was the exception and
it was a real defect of ours**: the architecture normalises with LayerNorm
and Runner was applying RMSNorm, and its pre-tokenizer had no entry so a
third of the corpus tokenized differently from the publisher's own
tokenizer. Both are fixed and the family now reproduces the reference
exactly. It survived because it was named as supported here with no pinned
file and therefore no gate, so there is now a test that fails whenever an
architecture is claimed without one. It found four more. Evidence:
[docs/golden-pass-2026-09-07.md](docs/golden-pass-2026-09-07.md).

</details>

### Designed to stay on

There is a cost benchmarks rarely show: what a resident inference server
does to the machine while it serves nothing. We measured it - four-state
lifecycle (loaded idle, post-inference idle, after unload), granite-4.1-3b
Q8_0 at c=4096, stock defaults, engines run sequentially, llama.cpp from
the prebuilt b10639 release. Reproduce it with
[`scripts/idle_coexistence.py`](scripts/idle_coexistence.py).

On an 8 GB Apple M1 (quiet machine), while loaded and idle:

| while idle | runner | llama-server b10639 |
|---|---|---|
| wired (unevictable) memory | +8 MB | +3,819 MB |
| CPU wakeups per second | 0.5 | 161 |
| CPU time per idle minute | ~0.00 s | 0.2-0.3 s |
| give the memory back | `POST /unload` (360 MB to 24 MB) | kill the process |

llama-server wires the whole model into unified memory and holds it until
the process dies, and its idle loop ticks at ~160 Hz. Runner keeps weights
as evictable zero-copy mappings the OS can reclaim whenever another app
needs the RAM, wakes about once every two seconds, and hands everything
back on `/unload` (or automatically with `--ttl`). What that costs is the
first token after the memory has been reclaimed, which waits for the weights
to be read back: 3.2 s on the pressured Apple M1. On a discrete-GPU box (RTX 3070)
both engines hold ~4 GB of VRAM loaded, and Runner's differences are idle
discipline (0.00 vs 0.3-0.6 CPU seconds per minute) and lifecycle control
(`/unload` returned all 4 GB of VRAM; llama-server has no unload).

Runner is built to be left running all day next to your actual work: an
engine that wires down half your RAM and ticks 160 times a second while idle
is the reason people kill it every time, and the reason Runner does not need
killing.

The same lifecycle measured on a 128 GB Apple Silicon Mac with gpt-oss-120b (63 GB)
says abundance does not dissolve the difference, it scales it: loaded idle,
llama-server (`010be968`) wires **+60.8 GB**, half the machine held by an
idle process, against Runner's **+35 MB**, and `/unload` hands everything
back (RSS 229 MB). A cold first token there takes 10.1 s. Full table and method:
[docs/idle-coexistence-120b-128gb-mac-2026-09-01.md](docs/idle-coexistence-120b-128gb-mac-2026-09-01.md).

For release history and benchmark narratives, see [CHANGELOG.md](CHANGELOG.md)
and [docs/benchmarks.md](docs/benchmarks.md) (speed tables per host, last
re-measured 2026-10-03 on an RTX 3070 with the 1.0.0 binary; the 2026-09-02
three-host tables are kept beside it).

## Compatibility evidence

The [model manifest](tests/compatibility/models.json) pins artifact hashes,
reference revisions, and independently declared checks. The
[coverage inventory](tests/compatibility/coverage.json) separates PASS,
FAIL, NOT RUN, and UNSUPPORTED; an admitted family does not certify every
artifact or backend. Read [the current verification method](docs/compatibility-program.md)
and [model admission evidence](docs/model-evidence.md) for the contracts.

The publisher's float32 implementation is the primary numerical anchor;
[the reference comparison](docs/golden-pass-2026-09-07.md) records exact
model/dtype/attention/device/position coverage and limitations. Tokenizer
and template conformance use pinned publisher assets, with offline ID
captures where provided. Scalar/eager CPU/GPU identity and faster
matrix/routing tolerance routes are distinct checks.

Each release needs an executed `<version>-<date>.json` compatibility report
under `docs/compat-reports/`; `scripts/check-release.py` refuses a missing
or wholly unexecuted report. Device verification is tracked separately by
[the ledger](docs/device-evidence.json) and [CI/device procedures](docs/ci.md).
A documentation update does not refresh an old run's version or date.

```sh
python3 scripts/compat_matrix.py --models-root /path/to/models \
  --runner ./runner --reference /path/to/llama-server \
  --verify-files --execute-checks --out docs/compat-reports/<release>-<date>.json
```

Checks without their pinned model, reference, client, or device are reported
as `not_executed`, not inherited passes. Current API conformance, client
loops, malformed-input, ownership, numerical, and build/configuration gates
remain executable tests. The current docs index links the published evidence
behind retained claims rather than a chronology of old certification campaigns.

## How it works

```text
src/gguf.c            GGUF metadata and tensor-table parser
src/tokenizer.c       SPM/BPE tokenization and family pre-tokenizers
src/quants.c          scalar, AVX2/FMA, and NEON quantized dot kernels
src/model.c           tensor admission, weight wiring, and forward pass
src/sample.c          sampling filters and token selection
src/jsonmode.c        incremental JSON-prefix validation
src/schema.c          JSON-Schema compiler and streaming validator
src/schema_tools.c    native tool-call grammars for each model family
src/template.c        chat templates, thinking channels, and tool syntax
src/engine.c          prompt feeding, prefix cache, constrained sampling, speculative decode
src/quantize.c        requantization and stacked-MoE expert pruning
src/scheduler.c       persistent worker scheduling
src/cuda.c            CUDA driver backend; kernels.cu becomes embedded PTX
src/metal.m           Metal backend; kernels.metal is embedded at build time
src/server.c          loopback HTTP server, slots, routing, and lifecycle
src/completion.c      shared completion request/response path
src/api_responses.c   OpenAI Responses translation
src/api_anthropic.c   Anthropic Messages translation
src/registry.c        model swap and unload lifecycle
src/vramreg.c         cross-process VRAM ownership and bounded waiting
src/compat.c          platform process, memory, mmap, clock, and socket helpers;
                      the UTF-8 doors to file names, argv and the environment
src/runner.rc         Windows resources: the UTF-8 application manifest
src/main.c            CLI parsing, utility modes, and --info caps
python/               supported Python client and subprocess integration
```

Host weights remain quantized in the mapped GGUF and are dequantized while
computing. CPU memory is approximately mapped weights plus KV and scratch.
CUDA copies selected weights and compute/KV buffers to VRAM; Metal wraps mapped
weights in unified memory. The load log and `--info caps` are the sizing sources for
an exact model/machine combination.
