# Model admission evidence

Use the [support matrix](../MANUAL.md#support-matrix), `--info caps`, and
`--info doctor` for current architecture/layout/backend admission. A model-family
label does not certify every quantization, context/cache layout, adapter,
or device. The [coverage inventory](../tests/compatibility/coverage.json)
separates executed evidence from missing checks.

The primary numerical anchor is the publisher's float32 implementation.
The [golden reference comparison](golden-pass-2026-10-22.md) (first pass
[2026-09-07](golden-pass-2026-09-07.md)) and its
[evidence](golden-pass-evidence/) record the measured model/configuration
rows. The [Granite 4.2/Qwen 3.8 admission](granite-42-qwen38-cert-2026-09-06.md)
records the corresponding tokenizer/template/reference cases.
[Qwen4 experimental admission](qwen4exp-admission-evidence/) records the
Qwen3.8-Flash-Next CPU and CUDA checks. The [Qwen4-35B-A3B comparison](compat-reports/qwen4-recovered-2026-12-14/README.md)
reports v7U, v9A and UD-IQ2_S against Qwen's float32 reference, with
separate results for F16 and FP4 KV. The [NemoChonk Nano measurements](compat-reports/nemochonk-2026-12-18/README.md)
report agreement with an independent float32 implementation of the source
checkpoint; the publisher's own comparison is owed. No unmeasured
configuration inherits a PASS from a neighboring row.

## AFMoE

Trinity/AFMoE uses gated attention and routed experts with per-branch
normalization. CPU execution is admitted; CUDA/Metal refuse unsupported
layout properties explicitly. The publisher-reference rows are in the
golden comparison. Strict greedy disagreement between quantized engines
can amplify a near-tie; it is not by itself a diagnosis of an incorrect
operation. Report logits, tie classification, and the exact reference
alongside the strict token count.

## Granite

Dense Granite and the admitted hybrid variants have separate topology and
backend rules. The four muP scalars, tokenizer/template choice, recurrent
state, and dense versus sparse/shared-expert FFNs are interpreted from the
actual file. Use the publisher-reference rows and current support table;
a quantized artifact failing a fidelity bar does not imply its higher
precision sibling failed or that the architecture is unsupported.

## gpt-oss

The text path preserves attention sinks, router/expert biases, MXFP4 scale
semantics, YaRN, and Harmony framing. Scalar/eager identity and default
fused/matrix routes carry different numerical obligations. Discrete MoE
routing can amplify a near-tie; inspect reference logits and the tested
route rather than calling every greedy mismatch a wrong operation.

## Gemma sparse and shared-KV layouts

Gemma 4 dense, sparse dual-branch, and E-series shared-KV/embedding layouts
have different geometry and numerical sensitivity. Preserve the artifact
hash and layout, the backend, and the scalar/tolerance route when checking
them. A QAT artifact is not interchangeable with a separately published
PTQ file. Current executable fixtures and the pinned manifest carry those
shape/refusal obligations; an old derivative/pruning campaign is not a live
support matrix.

## Muse Glimmer

The text backbone and native atem tool protocol are implemented; the vision
encoder remains outside the admitted text path. Current native declarations,
results, recipient grammar, bounded parallel calls, reasoning transitions,
truncation closure, and buffered/streamed mapping are covered by template,
tool/attribution, and API conformance gates. The publisher-reference rows
and explicit backend restrictions remain separate from tool-task quality.

### Metal checks on the 30B text files

On the first 144 tokens of `tests/fixtures/gold-corpus-2k.txt`, Metal
and CPU picked the same next token at all 143 positions on every file,
both one row at a time and with batched prefill. The table counts exact
matches. The long run compares 2,176 batched predictions with CPU,
including 128 after the 2,048-token local window. The llama.cpp column
uses the same 144 token IDs on CPU at revision `b344b48`. These checks
measure agreement between engines. The file links give the separate
BF16 evidence and the limits of the publisher comparison.

| File | CPU, long (2,176) | CPU, past window (128) | llama.cpp (143) | Tool checks |
|---|---:|---:|---:|---:|
| [KQuant](model-support.md#muse-glimmer-30b-kquant) | 2,172 | 128 | 142 | 4/6 |
| [Surgical 4p75 Q4_K](model-support.md#muse-glimmer-30b-surgical-4p75-q4_k) | 2,176 | 128 | 141 | 4/6 |
| [Surgical 6p34 Q4_K recovered](model-support.md#muse-glimmer-30b-surgical-6p34-q4_k-recovered) | 2,175 | 127 | 141 | 4/6 |
| [Surgical 6p34 Q8_0](model-support.md#muse-glimmer-30b-surgical-6p34-q8_0) | 2,175 | 128 | 141 | 4/6 |

The long run used `RUNNER_SCORE_CHUNKED=1`, `--score 20`, `--score-tokens 2177`,
`-c 2177 -b 64` and both `--gpu off` and `--gpu auto`. All 52 layers ran
on Metal in the device run. The CPU assigned each Metal choice a log
probability within 0.5 nats of its top choice. The KLD in each file's
record uses the renormalized union of the two top-20 distributions.

The live server ran `scripts/tool-protocol-check.py` at default sampling
with `-c 4096 -b 64`. Each of three prompts ran buffered and streamed.
Case C requires introductory prose and a parsed call in the same turn.
All four files failed case C in both modes. Each reply omitted either
the prose or the call. At temperature zero, CPU and Metal returned
the same incomplete replies for each file. The test inspects responses
without executing the proposed tool.

`scripts/metal-train-smoke.py --corpus-tokens` checked four rank-8
LoRA updates on eight tokens. In each run the losses and adapter bytes
matched CPU, including a separate Metal resume from CPU step two.
These short runs check the training path. For a numerical check of the
backward pass, `tests/test_muse_autograd.py` compares 112 gradient
buffers against float64 PyTorch using a five-token local window.

## Quantization and backends

NVFP4 is decoded on CPU and supported on CUDA with its scale companions.
Metal admits the codebook i-quants through its current dense kernels and
retains separate NVFP4/MoE/layout refusals. There is no blanket IQ1/IQ2/IQ3
CPU-only rule on Metal. The codebook grids in `src/quants_iq_grids.h` are frozen reference data,
transcribed from the pinned ggml definitions; never regenerate them from
the decoder under test. Independent quantizer-boundary and model-reference
gates protect their use. Use the manual's backend table and actual capability
response rather than a historical artifact-status note.

Model files, reference revisions, corpus/tokenizer hashes, command/settings,
executed checks, and limitations belong in evidence records. Keep frozen
reference captures and deterministic numerical fixtures. Update a missing
or failed disposition only from a relevant verified run; documentation
maintenance does not certify new models or hardware.
