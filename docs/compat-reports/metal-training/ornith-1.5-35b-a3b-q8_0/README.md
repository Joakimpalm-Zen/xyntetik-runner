# Ornith 1.5 35B A3B Q8_0 on Metal

**The file exceeds the publisher divergence limit on CPU and Metal.** The
pinned chat reply matched and [LoRA training](../ornith-1.5-35b-a3b-q8_0.json)
reproduced the CPU adapter. Neither check establishes model fidelity.

The reference is [ornith-ai's BF16 checkpoint](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/tree/10fbf86fed7ecee4a061f8b499a618f46001cac1)
computed in float32 on CPU with Transformers 5.16.1, PyTorch 2.16.0 and SDPA.
The [fidelity method](../../../fidelity-method.md) requires mean KLD at
most 0.05 and at least 97% agreement where the reference top two log
probabilities differ by more than 0.5 nats. The larger sample covers
positions 8 through 4,006 at stride 2. The original sample uses 8 through
4,493 at stride 15. We evaluated each sample separately.

| Scoring mode | Matching top tokens | Qualified matches | Mean KLD | Result |
|---|---:|---:|---:|---|
| Metal single-row | 1827/2000 | 1548/1594 | 0.074872 | Miss |
| Metal batched | 1824/2000 | 1544/1594 | 0.074055 | Miss |
| CPU batched | 1831/2000 | 1549/1594 | 0.077208 | Miss |
| Metal batched matvec | 1825/2000 | 1548/1594 | 0.075007 | Miss |
| Metal single-row | 269/300 | 233/239 | 0.051124 | Miss |
| Metal batched | 275/300 | 231/239 | 0.047968 | Miss |
| CPU batched | 271/300 | 232/239 | 0.055253 | Miss |
| Metal batched matvec | 271/300 | 233/239 | 0.049693 | Pass |
| Metal with publisher routes | 297/300 | 239/239 | 0.002505 | Diagnostic |
| Metal with CPU routes | 271/300 | 232/239 | 0.055276 | Diagnostic |

The [earlier CPU run](../../ornith-1.5-35b-a3b-2026-11-05/README.md) passed
narrowly. Its reference and this one differ in the winning token at
positions 3,008, 3,683, 4,268, 4,358 and 4,463. The number of qualified
positions also changed from 240 to 239. The comparison above grades all
modes against the same reference for each sample.

## Reproducing the measurements

At Runner revision `dfe19b1`, set `MODEL` to the GGUF identified in
[the score record](gold-metal.json) and `HF` to the pinned checkpoint
directory. Run from the repository root.

```sh
score() {
    ./runner -m "$MODEL" --gpu "$1" --score 20 --score-tokens 4510 \
        -c 4608 -b 64 -f tests/fixtures/gold-corpus-2k.txt
}
score 99 > metal-wide.json
RUNNER_SCORE_CHUNKED=1 score 99 > metal-batched.json
RUNNER_SCORE_CHUNKED=1 score off > cpu-wide.json
RUNNER_SCORE_CHUNKED=1 RUNNER_METAL_MM=0 RUNNER_METAL_MOE_MM=0 score 99 > matvec-wide.json

compare_scores() {
    python3 scripts/gold-logits.py --hf "$HF" --upcast-at-use --threads 5 \
        --corpus tests/fixtures/gold-corpus-2k.txt --top-n 20 --min-prefix 8 \
        --score-a "$1" --score-b "$2" --solo-ok --stride "$3" \
        --max-positions "$4" --out "$5"
}
compare_scores metal-wide.json metal-batched.json 2 2000 gold-metal-2000.json
compare_scores cpu-wide.json matvec-wide.json 2 2000 gold-controls-2000.json
compare_scores metal-wide.json metal-batched.json 15 300 gold-metal.json
compare_scores cpu-wide.json matvec-wide.json 15 300 gold-controls.json
```

The records include the GGUF identity, route, score-file digests and
reference versions. Every comparison used token IDs with zero dropped
positions. The matrix-vector control passed only on the short sample.

## Routing diagnostic

A read-only forward hook on each of the 40 `model.model.layers[i].mlp.gate`
modules captured the third return value, the eight selected expert IDs
per position. Capturing the choices left all 300 reference rows unchanged.
Each line of the replay file contained `pos` (zero based), `layer` and
`experts` (the ordered list of eight IDs). Running the batched Metal
command with `RUNNER_MOE_REPLAY` set to this file supplied all 4,509
positions and left the weights to Runner. The run counted 73,942
differences from its own choices in 1,442,880 slots. This count is
conditional on earlier layers already using the supplied choices.

Replaying the CPU GGUF routes instead changed 3,252 slots and left the
error against the publisher substantially higher. The publisher replay
shows that the scores are sensitive to expert selection. It cannot
establish why the choices diverge or how an unassisted run would recover
them. Both replay runs are excluded from the fidelity index.
