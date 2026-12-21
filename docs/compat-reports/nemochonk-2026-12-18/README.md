# NemoChonk Nano 95B A7B Preview: measurements and release pin

This page summarizes what was measured for the
[Q8_0 and MXFP4 file](https://huggingface.co/Joakimpalm-Zen/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-GGUF/tree/c9f422c4295c5980382bf16da7179d6a467ac3a9)
(`665402a6e147818dce7bf86423c3665c0b0d7bc9fbec5b9444882eabe08d953b`,
55,111,639,040 bytes), converted from
[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6).
The file's card has the full tables. Two kinds of result are kept apart
here: measurements made before the release on builds of the development
branch, and the pin made afterwards on the published 1.26.0 binary.

The original measurements ran on Linux x86-64 with a GeForce RTX 5060 Ti 16 GB, driver
595.112.07, an AMD Ryzen 9 9900X and 64 GB of DDR5. Those runs did not cover Metal,
Windows or a second inference engine.

## Measured before the release

The sparse attention, draft prediction and signed replay checks ran at
[`020d98c0`](https://github.com/Joakimpalm-Zen/xyntetik-runner/commit/020d98c02d132d9f265e05af2471a3fa6b77d744),
which has the same source tree as the merge into main. The long-context and
coding measurements used earlier builds of the same branch.

**Agreement with the source checkpoint.** The reference is an independent CPU
float32 implementation in PyTorch that read the original checkpoint shards.
It is not the publisher's code. On the first 2,048 tokens of
`tests/fixtures/gold-corpus-2k.txt`, with 2,047 next-token predictions:

| Positions included | Same top prediction as the reference | Agreement |
|---|---:|---:|
| All | 1,976 / 2,047 | 96.53% |
| Margin at least 0.05 | 1,929 / 1,963 | 98.27% |
| Margin at least 0.10 | 1,885 / 1,903 | 99.05% |

Mean KL divergence was 0.003425, the median 0.001422 and the 99th percentile
0.025567. At this length every causal key fits inside the 2,048-key attention
limit, so this sample does not exercise sparse selection.

**Sparse attention.** On a 2,304-token input, Runner and the reference with a
simulated FP8 cache chose the same top token at all 16 positions from 2,288
through 2,303. Mean KL divergence was 0.002696 and the maximum 0.006760.

**Long context.** One session without drafting, with `-c 262144 -b 512 -t 24`,
retrieved three values planted near the start, one each at 32,768, 131,072
and 262,144 tokens. GPU memory use was 12.72 GiB at all three points. This
checks retrieval on three short spans. It is not a quality measurement over
the whole window.

**Tokenizer.** Tekken v15 was byte-exact on 26 of 26 text vectors and 13 of 13
chat vectors. The chat vectors use a community Jinja template. The
publisher's formatter was checked separately below.

**Drafting.** The draft head matched all three reference predictions after a
64-token prompt, with mean KL divergence 0.006105. On eight coding prompts
with greedy decoding, plain and three-draft decoding produced the same 998
tokens. Plain decoding averaged 27.43 tokens/s and drafting 25.77, with 616
of 1,140 drafts accepted. Drafting was faster on three of the eight prompts.

## Pinned on the published 1.26.0 binary

The [roster row](../../model-support.md#nemochonk-nano-95b-a7b-preview-q8_0-mxfp4)
carries the chat smoke made after the release with the published Linux
binary: its command, the reply's digest, the date and the binary's build
record. That run shows that the released binary loads the published file
and answers one chat turn. It does not repeat the measurements above.

## Tekken v15 and the publisher's chat formatter

On 2026-12-19, Runner at `d557edb` matched Mistral's `mistral-common`
1.13.1 on 28 raw text examples and 16 chat prompts. The raw checks
compare token IDs and decoded bytes, including embedded zeros, long
numbers and literal control markers. Four conversations ran with the
default reasoning effort and with `low`, `high` and `max`. The chat gate
checked the rendered text and all 484 token IDs. The server renderer
in `template-conformance-render` also matched those IDs. This comparison
covers text and chat formatting. It does not evaluate model predictions
or tool calls.

Use the publisher's [tekken.json](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/9cd610c3f4de49ebdaed5ca745acee74757713d6/tekken.json)
and set `MODEL` to the GGUF above. The generator verifies the tokenizer
digest and needs `mistral-common==1.13.1` with `tiktoken==0.14.0`.
Run from the root of the repository.

```sh
python3 scripts/nemochonk-vectors.py tekken.json > vectors.json &&
make STRICT=1 test-nemochonk-m2 NEMOCHONK_GGUF="$MODEL" NEMOCHONK_M2_VECTORS=vectors.json
```

## Comparing the full vocabulary on CPU and Metal

On 2026-12-19, the published text GGUF ran on an M5 Mac 128 GB with
all 40 trunk blocks and all 14,336 routed experts on Metal. This was
first checked through the test path at `4925a63` and repeated with
default Metal dispatch at `e9667fa`. Both runs used `--hot-experts 512`
and disabled the drafter. The reference was the CPU path from
`d557edb`. This checks agreement between two
executions of the same quantized file. The publisher's float32 model
remains a separate comparison.

The first 2,304 token IDs of `tests/fixtures/gold-corpus-2k.txt`,
including BOS, matched Mistral's Tekken v15 formatter. With batches of
64, every raw float32 logit matched CPU byte for byte. The digest below
covers the raw bytes in position order, then vocabulary order, on a
little-endian host.

| Attention | Positions | Identical logits | SHA-256 of raw logits |
|---|---:|---:|---|
| Dense | 0–2,047 | 536,870,912 | `443302c16fea7b75da457d24f15c37415a9a5656be1317031f2fc9eb9a24713d` |
| Sparse | 2,048–2,303 | 67,108,864 | `ef427dcf450c0529b34b06779f35368f04accd0c922257962c4d3f11b00ada75` |

The optional check uses the same rows. It hashes each row individually,
then hashes the binary digests in each range so it can discard every
batch after checking it. It verifies the file digest, token IDs, backend,
layer count and expert placement before comparing the two ranges.
From the repository root with `MODEL` set to the published GGUF, run

```sh
make STRICT=1 test-nemochonk-m3-bin
./test-nemochonk-m3-bin --check-95b-logits cpu "$MODEL"
./test-nemochonk-m3-bin --check-95b-logits metal "$MODEL"
```

With 60 of 512 experts per layer on Metal, 1,680 were on the device
and 12,656 stayed on CPU. Both this split and full device placement
matched the CPU's top 20 and target log probabilities at all 143
positions in single-row and batched scoring. Full device placement
also reproduced the 354-token CPU chat response and the 779 bytes of
answer text pinned on CUDA.

## Drafting and memory on Metal

At `e9667fa` the same 95B file ran with `--draft mtp --draft-k 3`
and `--hot-experts 512`. The 512 experts in the draft block also ran
on Metal. The CPU and Metal servers produced the same 354 tokens as
greedy decoding, with 203 of 453 proposed tokens accepted in 151
rounds. This comparison covers one pinned chat prompt.

A separate check fed the first 91 corpus tokens including BOS, then
the next corpus token as the seed for the drafter. The second and
third drafts used the preceding draft's highest-scoring token.
With batches of 7 and 64, the target row and the three draft rows
matched the CPU's four full vocabulary rows byte for byte. Their
concatenated float32 bytes have SHA-256
`c309263bb69f9a6572d656ba4a236f4142d2a5e4c1f5250fc7fdb3aeb346b8bd`.

The same four rows also matched CPU byte for byte with these settings
for the trunk experts. The draft block stayed on Metal in all three runs.

| Experts resident on Metal per layer | `--pcie-frac` | Batch size |
|---:|---:|---:|
| 60 | 0 | 64 |
| 60 | 0.25 | 7 |
| 0 | 1 | 64 |

With all experts on Metal and `-c 2304 -b 64 --draft mtp`, the device
buffers requested 55,375,384,080 bytes. An instrumented build measured
55,375,413,264 bytes of Metal allocations after rounding. The fit
estimate counts the requested lengths, including the draft block,
against the device working set and available system RAM. Process
memory also includes host allocations and driver overhead.

## Serving a trained 95B adapter

The rank-eight adapter targets 320 projections. Four cross-entropy
steps used the first eight corpus tokens after BOS, with three prompt
tokens and five completion tokens. The seed was 19 and the context
was 16. The training example was

```json
{"prompt_tokens":[19089,1263,21867],"completion_tokens":[1044,41017,43889,1476,1263]}
```

The saved adapter has SHA-256
`80a9a4c40c613164a13610f01a63c0cfa559eee6c3c541971edf50856804d3fe`.

A separate full-vocabulary comparison used this adapter on CPU and
Metal at `31494f2`. Both runs used the same 2,304 token IDs as the
base check, with batches of 64, context 2,308 and the drafter enabled.
The Metal run placed all 512 experts per layer on the device. It applied
the 320 adapter pairs in all 36 batches, with 11,520 device calls and
no host calls.

After the final batch, the drafter took BOS as a seed. Each of the next
two drafts took the previous draft's highest-scoring token. The 2,304
target rows and three draft rows matched across backends, covering
604,766,208 float32 logits. The SHA-256 of their concatenated binary
row digests, in that order, was
`88d405d77878feaacbe6d6c4cf7ddfaa2d8dd0c03d23316b830d7190c86866c2`.

## Training the 95B adapter

At `0479c3a`, CPU and Metal training produced the adapter above.
The four losses were identical at the precision reported by the trainer
(3.730372, 3.304477, 2.850328, 2.321631). Starting from the CPU checkpoint after step
two and finishing on Metal produced the same adapter bytes again.

The [training report](../metal-training/nemochonk-nano-95b-a7b-preview-q8_0-mxfp4.json)
counts calls over all four steps, including recomputation. Metal handled
all 3,087 distinct weight tensors and selected expert slices used by
these products.

| Weights | Forward calls on Metal | Transposed calls on Metal |
|---|---:|---:|
| Trunk and output head | 3,300 | 1,620 |
| Routed experts | 20,140 | 15,866 |

The optimizer, adapter deltas during training and expert activations
ran on CPU. When serving the saved adapters, Metal applied all
320 pairs. Both adapters changed the base scores and gave identical
scores on reload. This short run checks placement and reproducibility.
It cannot measure how well the adapter generalizes.

## Not measured

- The publisher's own float32 implementation, and any other engine.
- Quality across the full 262,144-token window, and any context above it.
- Windows and the full context window on Metal.
- The quality of generated code. The coding comparison measured speed and
  token agreement only.
