# Qwen4-35B-A3B with recovered scales, 2026-12-14

Choose [v7U](../../model-support.md#qwen4-35b-a3b-iq2_s-iq3-mix-recovered)
for the larger FP4 cache or [v9A](../../model-support.md#qwen4-35b-a3b-iq3-640k-recovered)
for closer agreement with the parent on the six comparisons below. Both are
two-part text models derived from [Qwen's checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d).
The second part holds the same 21,771,435,840-byte Q8_0 embedding table
on the host. See the [manual](../../../MANUAL.md#published-artifacts) for usage.

## Placement with Runner 1.25.0

On Linux x86-64, a GeForce RTX 5060 Ti 16 GB with driver 595.112.07 held
all 40 layers. The following measurements used paged FP4 KV, batch 64
and a 512 MiB reserve. Free space refers to Runner's remaining budget
after that reserve. Other GPU users can change the result.

| Build and pinned measurements | Configured positions | GPU weights (bytes) | Free space |
|---|---:|---:|---:|
| [v7U](https://huggingface.co/Joakimpalm-Zen/Qwen4-35B-A3B-IQ2_S-IQ3-mix-recovered-GGUF/blob/f6d9c8b7d221bf3e3794467fbe357217bb7df5be/RECOVERY.json) | 1,048,576 | 13,776,867,840 | 44.02 MiB |
| [v9A](https://huggingface.co/Joakimpalm-Zen/Qwen4-35B-A3B-IQ3-640K-recovered-GGUF/blob/f39b0a945e15f39b59bb6c73f8c182befe5c236c/RECOVERY.json) | 640,000 | 14,280,184,320 | 73.58 MiB |

v9A spends another 480 MiB to upgrade 30 routed gate and up tensors in
layers 1–15 from IQ2_S to IQ3_XXS. All 120 routed tensors then use IQ3_XXS
or IQ3_S. Both configurations loaded and generated short answers. The
longest scored stream had 32,773 predictions. Retrieval and fidelity at
the full configured lengths remain unmeasured.

## Mean KL against Qwen's float32 reference

Lower is closer to the parent. Runner 1.25.0 scored the same tokens for
each model, including [Unsloth UD-IQ2_S](../../model-support.md#qwen4-35b-a3b-ud-iq2_s).
Raw text and chat compare the full vocabulary. Code compares the top 256
reference tokens and one bucket for the remaining probability mass.
F16 used batch 64 with context 4,096 for raw text and chat and 32,774 for
code. FP4 used batch 32 with 640,000 positions on all three models.

| KV | Input | Predictions | UD-IQ2_S | v7U | v9A |
|---|---|---:|---:|---:|---:|
| F16 | Raw text | 1,999 | 0.1285768 | 0.1278316 | 0.1187404 |
| F16 | Chat | 1,881 | 0.1237769 | 0.1214940 | 0.1158246 |
| F16 | Code | 32,773 | 0.0544670 | 0.0534351 | 0.0484421 |
| FP4 | Raw text | 1,999 | 0.1322569 | 0.1329591 | 0.1215535 |
| FP4 | Chat | 1,881 | 0.1260356 | 0.1215450 | 0.1156643 |
| FP4 | Code | 32,773 | 0.0582821 | 0.0569803 | 0.0523768 |

Only v9A on F16 code met both targets of mean KL at most 0.05 and
top-1 agreement of at least 97% when the reference lead was at least
0.5 nats (28,245 of 28,981, or 97.46%). Lower KL does not guarantee
lower perplexity. On FP4 chat, v9A scored 3.5652 perplexity against
3.4364 for UD-IQ2_S.

On eight separate technical excerpts (1,023 predictions each), v9A
reduced document-mean KL by 11.88% versus UD-IQ2_S and 5.40% versus v7U.
Those comparisons use a local BF16 reference with float32 inference.
Keep them separate from the table. The [v9A repository](https://huggingface.co/Joakimpalm-Zen/Qwen4-35B-A3B-IQ3-640K-recovered-GGUF)
includes the paired scores in `positions.csv.gz`. Run `python3 verify.py`
there to recompute the means and agreement counts.

## Chat validation with Runner 1.25.1

The [roster](../../model-support.md#overview) records release binary and
output hashes for each file and backend. The [chat smoke](../../../scripts/tier-smoke.py)
checks both shards, serves one greedy request at context 512 and batch 64
with thinking off, checks for Mercury in the response and compares the
reply byte for byte with the saved answer. The [Metal report](../inkling2-qwen4-metal-2026-12-12/README.md)
covers four other Qwen4 files. Neither recovered build has a Metal result.
