# Inkling 2 Mini and Qwen4 on Metal, 2026-12-12

Apple M5 Max, 128 GiB unified memory, macOS 27.0.1, Apple clang 21.0.0.
The build used `make STRICT=1 runner`. Metal was enabled with
`RUNNER_INKLING2_METAL=1` or `RUNNER_QWEN4_METAL=1`. Every Metal run below
recorded `backend=metal` and device projection dispatches.

## Teacher-forced score

CPU and Metal scored the same 24 token IDs with `-c 128 -b 8 -t 10` and
`RUNNER_SCORE_CHUNKED=1`. The first token primes the model. The table shows
absolute differences in the 23 scored log probabilities and agreement of the
most likely next token.

| GGUF | K/V | Mean absolute difference | Maximum absolute difference | Top-1 agreement |
|---|---|---:|---:|---:|
| Inkling 2 Mini selective Q6_K / IQ3_XXS | f32 | 2.73e-6 | 1.14e-5 | 23/23 |
| Inkling 2 Mini selective Q6_K / NVFP4 | f32 | 1.41e-6 | 5.72e-6 | 23/23 |
| Inkling 2 Mini UD-Q4_K_XL | f32 | 1.70e-6 | 9.60e-6 | 23/23 |
| Inkling 2 Mini UD-Q8_K_XL | f32 | 1.88e-6 | 3.90e-6 | 23/23 |
| Qwen4-35B-A3B Q4_K, three GGUF parts | f16 | 4.82e-5 | 2.35e-4 | 23/23 |
| Inkling 2 Mini selective Q6_K / IQ3_XXS | q8 | 0.0593 | 0.340 | 22/23 |
| Inkling 2 Mini selective Q6_K / NVFP4 | q8 | 0.0334 | 0.153 | 22/23 |
| Inkling 2 Mini UD-Q4_K_XL | q8 | 0.0823 | 0.506 | 23/23 |

For the IQ3_XXS file, CPU f32 versus CPU q8 reached a maximum difference of
0.293. With Metal projections and CPU attention, CPU q8 versus that mixed
route reached 0.276. The q8 measurements show sensitivity to precision and
to which backend computes the projections and attention.

Save these token IDs to the file supplied to `--score-ids`.

```json
[1,5,9,2,7,3,8,4,6,0,11,13,17,19,23,29,31,37,41,43,47,53,59,61]
```

## Qwen4 sparse attention, MTP and serving

- Qwen4-35B-A3B Q4_K prefilled 2,703 tokens and generated two greedy tokens
  with the host's sparse selection and Metal attention and DeltaNet.
  The selection trace recorded group indices through 675 at each of its ten
  indexed layers, beyond the 512-group selection budget. The prompt was the
  first 10,000 bytes of `MANUAL.md` at commit `4258832`.
- On the same trunk at `-c 128 -b 16`, the companion Q8_0 MTP head at draft
  depth two proposed 20 tokens and accepted six. The 16-token greedy completion
  matched the same Metal trunk with MTP disabled byte for byte.
- Two concurrent requests to each model's two-slot server returned identical
  completions while recording the Metal backend.
- Inkling 2's pinned publisher template and tokenizer comparison matched
  all 37 text and token cases.

## Gates and scope

`make STRICT=1 test-metal`, including the shared Metal shader check and the
Inkling 2 fixture. `make STRICT=1 test-metal-qwen4` covers f16 and f32 K/V,
selection past the fixture's budget, and MTP at depth two. The Inkling 2
fixture anchors Q2_0 and NVFP4 products to hand-computed values and checks
causal attention, the sink, ring wrap, and ring restoration for both cache
types.

The scored rows compare two Runner backends on the same GGUF. The published
float32 reference and llama.cpp evidence remains in the family records
for [Inkling 2 Mini](../inkling2-mini-selective-q6_k-expiq3_xxs-mix-2026-12-08/README.md)
and [Qwen4-35B-A3B](../../model-support.md#qwen4-35b-a3b-ud-q8_k_xl). The Metal runs here
are scoped smoke tests. Publisher float32 fidelity, llama.cpp comparisons,
and the full context limits have their own validation requirements.

## Roster checks on the 1.25.0 baseline, 2026-12-13

The Inkling 2 checks used a clean source build of `834b17a` with
`make STRICT=1 runner`. The smoke hashed the published GGUF bytes, served
one greedy chat turn at context 1,024 and batch size 64, and checked that
the answer named Mercury. It captured the Metal weight bind and device
attention core from the server log. The [roster](../../model-support.md#inkling-2-mini-ud-q8_k_xl)
links each file to the exact output and build provenance.

Each Inkling file was also compared with llama.cpp `b344b48` on all 16
prompts in `scripts/token_divergence.py`, for eight greedy tokens per
prompt. Runner used `--kv f32 -c 512 -b 16 -t 8` with Metal enabled.
llama.cpp used `-c 512 -t 8 -ngl 99 -fa on -np 1` with its default f16 K/V.
The prior float32 comparison used the publisher's eager CPU forward
from Transformers PR 51050 at `6173a2f6`. The chat KLD column reproduces
the recorded float32 comparisons from the linked reports.

| Published Inkling 2 Mini GGUF | Publisher f32 chat mean KLD, prior CPU result | llama.cpp greedy match | Ties / other divergences | Max matched-token logprob delta |
|---|---:|---:|---:|---:|
| [UD-Q8_K_XL](../inkling2-mini-reference-2026-11-22/README.md) | 1.3e-6 | 16/16 | 0 / 0 | 0.00288 |
| [UD-Q4_K_XL](../inkling2-mini-reference-2026-11-22/README.md) | 0.0042 | 16/16 | 0 / 0 | 0.01575 |
| [Selective Q6_K / NVFP4](../inkling2-mini-selective-q6_k-expnvfp4-mix-2026-12-01/README.md) | 0.009192 | 16/16 | 0 / 0 | 0.03856 |
| [Selective Q6_K / IQ3_XXS](../inkling2-mini-selective-q6_k-expiq3_xxs-mix-2026-12-08/README.md) | 0.01994 | 16/16 | 0 / 0 | 0.10998 |

`scripts/template-conformance.py --family inkling2 --require-tokens`
matched all 37 publisher cases token for token. All four GGUF headers had
identical values and types for their 12 `tokenizer.*` metadata keys.

### Qwen4-35B-A3B

The same build ran the Qwen4 chat smoke at context 512 and batch size 64
with `RUNNER_QWEN4_METAL=1`. The smoke hashed every shard and checked the
banner for Metal projections, attention and DeltaNet recurrence.
The llama.cpp check used the same settings and tie classification as
the Inkling comparison. The first column cites the existing publisher
float32 comparisons from Transformers 5.27.0 on the corresponding GGUFs.
The final column compares the CPU and Metal scores over the 24 token IDs
above with f16 K/V. Both files agreed on the argmax at all 23 positions.

| Published Qwen4-35B-A3B GGUF | Publisher f32 chat mean KLD, prior CUDA result | llama.cpp greedy match | Ties / other divergences | CPU / Metal max score delta |
|---|---:|---:|---:|---:|
| [Unsloth UD-IQ2_S](../../model-support.md#qwen4-35b-a3b-ud-iq2_s) | 0.1238 | 16/16 | 0 / 0 | 2.21e-4 |
| [Bartowski Q2_K](../../model-support.md#qwen4-35b-a3b-q2_k-bartowski) | 0.2330 | 16/16 | 0 / 0 | 1.26e-4 |

With the included MTP heads and draft depth two, UD-IQ2_S accepted 8 of 14
drafted tokens and Q2_K accepted 7 of 18. Each 16-token greedy completion
was byte-identical to its own completion with MTP disabled.

UD-IQ2_S also ran the 2,703-token prompt described above at context 4,096
and batch size 64. Its two greedy tokens matched CPU. All ten sparse
attention layers recorded selected group index 675 with a budget of 512
groups per query.

The server-side renderer from `scripts/template-conformance-render.c`
matched the publisher's `Qwen4ChatEncoder` and tokenizer at revision
`e45bb9529f2e` on all 30 cases for each of the four roster tokenizer
headers. The cases include system and user turns, split text parts,
assistant continuation, tool calls and results, reasoning controls,
and text containing literal control-token spellings.
