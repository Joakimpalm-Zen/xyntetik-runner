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
and [Qwen4](../../qwen4exp-admission-evidence/README.md). The Metal runs here
are scoped smoke tests. Publisher float32 fidelity, llama.cpp comparisons,
and the full context limits have their own validation requirements.
