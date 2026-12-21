# Nemotron 3.5 Super VL 120B A12B Q4_0 text fidelity

CPU and Metal both passed with NVIDIA’s declared time-step limits and both missed the thresholds with the floor used by stock Transformers 5.16.1.

The reference is the text model inside [NVIDIA’s BF16 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/tree/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe).
The [earlier record](../../nemotron-3.5-super-vl-120b-a12b-2026-11-10/README.md)
compared two engines on the same GGUF. Loading one block at a time made
a direct float32 comparison possible without holding the entire model
in memory.

## Results

The [fidelity method](../../../fidelity-method.md) requires mean KLD
at most 0.05 and agreement of at least 97% where the reference's first
two tokens differ by more than 0.5 nats. The 300-position sample
starts at 8 with stride 15. The other sample covers all predictions
on the same sequence. Both compare top-20 probabilities by token ID.

| Reference | Runner | Matching top tokens | Qualified matches | Mean KLD | Result |
|---|---|---:|---:|---:|---|
| [Declared](gold-declared-300.json) | Metal | 274/300 | 237/242 | 0.034345 | Pass |
| [Declared](gold-declared-300.json) | CPU | 278/300 | 237/242 | 0.0333134 | Pass |
| [Declared](gold-declared-4509.json) | Metal | 4,119/4,509 | 3,460/3,517 | 0.0379953 | Pass |
| [Declared](gold-declared-4509.json) | CPU | 4,128/4,509 | 3,464/3,517 | 0.0383627 | Pass |
| [Stock](gold-stock-300.json) | Metal | 257/300 | 218/233 | 0.187794 | Miss |
| [Stock](gold-stock-300.json) | CPU | 256/300 | 220/233 | 0.186223 | Miss |
| [Stock](gold-stock-4509.json) | Metal | 3,783/4,509 | 3,228/3,490 | 0.170791 | Miss |
| [Stock](gold-stock-4509.json) | CPU | 3,765/4,509 | 3,210/3,490 | 0.171686 | Miss |

**Declared** uses the checkpoint's `time_step_limit` of zero to infinity.
**Stock** uses Transformers 5.16.1 as shipped. Its Mamba-2 mixer uses
`time_step_min` (0.001) as the lower bound. That setting also appears
in the configuration as an initialization parameter. Both evaluations
use the same input, tensors, attention, expert selection algorithm and
output projection. Only the time-step bound changes. The runs use CPU
float32 arithmetic, eager attention and eager experts, with no KV reuse.

## Reference construction

The multimodal wrapper builds its text model from `llm_config`.
The measurement used the built-in Transformers `NemotronHForCausalLM`
directly. The vision tower and separate draft head are outside this
comparison. The index matched all 41,643 text tensors, including the
experts packed in numeric order from their individual projections.
The tokenizer matched all 4,510 input IDs. Runner used batched scoring
with independent expert choices on both CPU and Metal at `fcff95a`.

The run verified each of the 61 required shards before use and freed
it after the last block that referenced it. The [reproduction script](super_reference.py)
uses an existing local snapshot, checks [the same SHA-256 values](text-shards.json)
and leaves the files intact. Its five-block control splits weights
across three files, checks both bounds against full in-memory forwards
and requires the bounds to produce different logits. Running without
`--out` checks the control, tensor mapping and token span using only
the configuration, index and tokenizer.

## Reproduction

Use PyTorch 2.16.0, Transformers 5.16.1 and safetensors. Set `HF` to
the pinned snapshot, `MODEL` to the GGUF identified in the reports
and `REPORT` to this directory. From the repository root run

```sh
python3 "$REPORT/super_reference.py" "$HF" --out reference
for backend in auto off
do
    RUNNER_SCORE_CHUNKED=1 ./runner --gpu "$backend" -m "$MODEL" \
        --score 20 --score-tokens 4510 -f tests/fixtures/gold-corpus-2k.txt \
        -c 4510 -b 64 -t 4 > "$backend.json"
done
for setting in declared stock
do
    python3 scripts/gold-logits.py --hf "$HF" --corpus tests/fixtures/gold-corpus-2k.txt \
        --gold-ids reference/gold.ids --gold-rows "reference/$setting.f32" \
        --score-a auto.json --score-b off.json --top-n 20 --min-prefix 8 \
        --stride 15 --max-positions 300 --threads 4 --out "gold-$setting-300.json"
done
```

For all predictions first run
`head -c 16706 tests/fixtures/gold-corpus-2k.txt > reference/span.txt`.
This prefix re-encodes to exactly 4,510 IDs. Pass
`--corpus reference/span.txt --min-prefix 1 --stride 1 --max-positions 4509`
and a new output name. The shorter text keeps the scoring tool's extra
lookahead token inside the precomputed span. The committed records add the checkpoint and
GGUF identities, versions, route and digests. The [training
record](../nemotron-3.5-super-vl-120b-a12b-q4_0.json) covers a separate
four-step LoRA comparison.
