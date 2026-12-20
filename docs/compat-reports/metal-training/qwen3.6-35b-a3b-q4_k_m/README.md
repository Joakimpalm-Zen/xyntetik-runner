# Qwen3.6 35B A3B Q4_K_M text on Metal

**Single-row Metal passed the original 300-position test. Batched Metal
and CPU exceeded the divergence limit. All three exceeded it on the
2,000-position sample.** The pinned chat and [LoRA training](../qwen3.6-35b-a3b-q4_k_m.json)
checks both passed.

The reference is [Qwen's BF16 checkpoint](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/995ad96eacd98c81ed38be0c5b274b04031597b0)
in float32 on CPU. Transformers 5.16.1 ran Qwen3_5MoeForCausalLM with SDPA
and PyTorch 2.16.0, casting weights at use per block. The comparison covers
the text model. The [fidelity method](../../../fidelity-method.md)
requires mean KLD at most 0.05 and at least 97% agreement when the
reference's top two tokens differ by more than 0.5 nats.

## Measurements

Runner at `3731e38` scored 4,509 predictions with 40 blocks on Metal
and no host experts. The single-row run processed one token at a time.
The batched run used `RUNNER_SCORE_CHUNKED=1` with up to 16 rows per
forward. A second batched run reproduced every score byte.

The 300 positions start at 8 with stride 15 on `gold-corpus-2k.txt`.
The 2,000 positions start at 8 with stride 2. Both samples compare
top-20 distributions by token ID. A full vocabulary projection at
every input row reproduced the direct reference measurements on all
300 original positions. The larger sample and routing tests reuse those
full float32 logits. The new reference and the [archived comparison](../../qwen3.6-35b-a3b-reference-2026-10-31/gold-logits-q8-q4.json)
differ in their winning token at positions 2,213 and 4,118.

| Scoring mode | Matching top tokens | High-margin matches | Mean KLD | Result |
|---|---:|---:|---:|---|
| Metal single-row | 268/300 | 209/214 | 0.0455695 | Pass |
| Metal batched | 270/300 | 209/214 | 0.0965599 | Miss |
| CPU batched | 273/300 | 210/214 | 0.0685068 | Miss |
| Metal, both GEMMs off | 268/300 | 209/214 | 0.0452917 | Pass |
| Metal, dense GEMM off | 271/300 | 211/214 | 0.0512231 | Diagnostic |
| Metal, expert GEMM off | 270/300 | 210/214 | 0.0625419 | Diagnostic |
| Metal, publisher routes | 279/300 | 212/214 | 0.0297253 | Diagnostic |
| Metal, CPU routes | 273/300 | 210/214 | 0.069697 | Diagnostic |
| Metal single-row | 1,843/2,000 | 1,525/1,559 | 0.072603 | Miss |
| Metal batched | 1,831/2,000 | 1,522/1,559 | 0.0759962 | Miss |
| CPU batched | 1,837/2,000 | 1,523/1,559 | 0.07265 | Miss |
| Metal, both GEMMs off | 1,844/2,000 | 1,525/1,559 | 0.0725602 | Miss |
| Metal, dense GEMM off | 1,843/2,000 | 1,524/1,559 | 0.0710708 | Diagnostic |
| Metal, expert GEMM off | 1,830/2,000 | 1,519/1,559 | 0.0712928 | Diagnostic |
| Metal, publisher routes | 1,890/2,000 | 1,537/1,559 | 0.0397718 | Diagnostic |
| Metal, CPU routes | 1,838/2,000 | 1,523/1,559 | 0.0719843 | Diagnostic |

The two largest contributions to the batched result at stride 15
accounted for over half the total divergence. At position 3,608 the
reference preferred `/m` by 8.53 nats. Batched CPU and batched Metal
both picked `/docs`. Single-row Metal and the Metal run with both
matrix-matrix kernels disabled picked `/m`. At position 1,133 the
top token was unchanged but the distribution differed substantially.

## Routing controls

Disabling dense or grouped expert matrix multiplication separately
changed the result. Neither change alone brought the batched run under
the original divergence limit. The controls set `RUNNER_METAL_MM=0`
and `RUNNER_METAL_MOE_MM=0` individually and together.

For the replay diagnostic, a forward hook recorded the eight expert
IDs from each publisher router. Runner used `RUNNER_MOE_REPLAY` to
apply the recorded selections while computing its own weights.
Of 1,442,880 ordered expert slots, 245,635 changed under publisher
replay and 3,412 changed under CPU replay. These are counts during
each replay, including changes in order. With CPU routes, Metal
matched 4,505 of the CPU's 4,509 choices and all remaining picks
were within 0.5 nats. Replaying the publisher selections reduced
divergence against the publisher on both samples. Replay depends on
external decisions and cannot qualify an independent run.

The [original sample](gold-metal.json) and [its controls](gold-controls.json)
are separate from the [larger sample](gold-metal-2000.json) and
[its controls](gold-controls-2000.json).
