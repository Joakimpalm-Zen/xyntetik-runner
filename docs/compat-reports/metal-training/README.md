# Repeating a Metal check

Each report covers a base model and, when specified, an initial LoRA
adapter. The base can span multiple GGUF parts. The [support table](../../model-support.md#overview) links
the chat and training results separately. The chat test compares one
greedy answer to a saved answer. The training test compares four LoRA
updates on the same weights and data, then reloads the adapters. It uses
the supplied adapter’s rank when continuing training and rank 8 otherwise.
Neither check measures task quality. See the file's numerical anchor in
the support table for comparisons with publisher checkpoints and other
engines.

## Reproduce a standalone text run

On a Mac with Metal, start at the repository root with a clean checkout.
The training report gives the build commit for a successful training
run. The Metal cell gives the commit for the chat comparison. When
these differ, use the chat commit to include the saved response.

```sh
make -j6 STRICT=1 runner test-gpu-identity test-train-gpu
./test-train-gpu
row=gemma-4-12b-it-qat-q4_0
model=models/gemma-4-12b-it-qat-q4_0.gguf
./runner --info adapter -m "$model"
python3 scripts/tier-smoke.py --row "$row" --model "$model" --backend metal
./test-gpu-identity "$model" 99 32
python3 scripts/metal-train-smoke.py --row "$row" --model "$model" --corpus-tokens
```

For a split GGUF keep all parts together, repeat `--model` in part order
for the chat check and give the other commands the first part. The
identity check skips a CPU fallback. A skip supplies no device evidence.
For expert models with routing replay, inspect both the free routing
numbers and the arithmetic comparison using the CPU's expert choices.
Inkling 2 uses independent routing. Run its identity check with
`GPU_ID_LIMIT=1e-5` and check for the device weight placement message.

The training check uses the first eight text tokens from
`tests/fixtures/gold-corpus-2k.txt` with `--corpus-tokens`. Omit that
option to repeat a report with IDs 21, 31, 41, 51, 61, 71, 81 and 91.
The script verifies the file hashes and recipe, checks every step for
finite loss and a positive finite gradient norm, and requires Metal
products in both directions on every step. The largest relative loss
difference must be at most 0.0001. The script removes temporary adapters
after checking that both change the scores. For DeepSeek2 the control
uses the same adapter at `--lora-scale 0` so all three scores use the
expanded attention cache. Plain inference uses a different layout.

- For OLMo 2 and OLMo 3, the script requests `--train-kv-f32` on
  both paths. It checks both training records for `kv_cache` set to
  `f32` before recording the cache precision in the report.
- `weight_placement` describes the recorded weight products. The host
  handles the optimizer. A mixed run leaves some weights on CPU.
- When a report includes `reload_gpu_layers`, pass that number to
  `--reload-gpu-layers`. All three scores (both adapters and the
  zero-scale control) must run with every layer and expert on Metal.
  This option only changes adapter reloads.
- `adapter_backend` shows where the reloaded adapters ran. A model can
  train with Metal and serve an adapter on CPU. For Inkling 2 the
  scorer reports where it applies the low-rank updates separately.
  The script requires the same positive `adapter_device_calls` count
  for each adapter and zero `adapter_host_calls`.
- For Qwen4, both reloaded adapters and the zero-scale control must
  apply every pair on Metal on every forward pass. The verifier
  checks the pair count and device bytes against the saved matrices.
  It rejects host updates and allocation failures.
- For NemoChonk, the verifier requires all selected base weights on
  Metal and checks the four windows against the product counts under
  `nemochonk`. It checks the trunk and head separately from the routed
  experts. The CPU applies the adapter deltas during training. Reload
  uses Metal for the adapter pairs and all experts, including the
  scale-zero control. The losses, adapter bytes and reloaded scores
  must match exactly. For full-vocabulary comparisons use the
  [NemoChonk check](../nemochonk-2026-12-18/README.md#comparing-the-full-vocabulary-on-cpu-and-metal)
  in place of the generic identity test.
- For Inkling 2, the verifier checks the losses and adapter bytes
  for equality. It rejects any failed product or a run in which the
  CPU recomputes all device outputs. The `inkling2` fields report the
  placement and the number of outputs recomputed by the CPU.
  The expert stacks reside on CPU, so placement remains mixed even
  when Metal runs all the expert products. The check requires positive
  `expert_device_calls`, zero `expert_host_calls` and a peak within
  `expert_device_bytes_cap`. A smaller training budget or expert
  cache can move products to CPU and fail this check.
- `adapter_score_delta` measures the largest absolute difference in
  token log probability between the two adapters after reload.
- For a row that refuses LoRA training, replace `--corpus-tokens` with
  `--expect-refusal`. The two requests must report the reason from
  `--info adapter` and leave both output directories empty.

## Continue a published LoRA adapter

Use the companion’s row ID with the base named in its support entry.
Set `base` and `adapter` to the paths of those two files.

```sh
python3 scripts/metal-train-smoke.py --row qwen3-4b-runner-tooluse-lora \
    --model "$base" --initial-adapter "$adapter" --corpus-tokens
```

The verifier checks both file hashes against the roster. CPU and Metal
start from the same adapter with fresh optimizers. The report records
the base under `model_sha256` and the input under `initial_adapter_sha256`.
The verifier checks each training receipt against that input. It measures
the input adapter’s effect relative to zero scale, then checks that each
trained adapter changes the input adapter’s scores on Metal.

## Compare scoring routes

For rows reporting the 143-position comparison, run both modes with
the same input. Adjust the token and context counts for longer runs.

```sh
for mode in off auto
do
    ./runner -m "$model" --gpu "$mode" --score 5 --score-tokens 144 \
        -f tests/fixtures/gold-corpus-2k.txt -c 512 -b 64 > "$mode-solo.json"
    RUNNER_SCORE_CHUNKED=1 ./runner -m "$model" --gpu "$mode" \
        --score 20 --score-tokens 144 -f tests/fixtures/gold-corpus-2k.txt \
        -c 768 -b 64 > "$mode-batch.json"
done
```

Check the route on stderr. The Metal arm must report Metal, every
layer on device and no fallback for a full-device result. Check
`paths.keep.rows_max` exceeds one in the batch run. Compare token IDs
before comparing the picks. For each position, the
[distribution comparison](../../../scripts/kld-compare-raw.py) uses the
Metal distribution first and the CPU distribution second. A pick
within 0.5 nats of the CPU's first choice counts toward margin agreement.

## Additional Tier 2 checks

These files have no standalone chat gate. The reports below cover real
weights without changing admission or publisher quality ratings. For text
scores, compare the first 144 tokens of `tests/fixtures/gold-corpus-2k.txt`
with `--score 20 --score-tokens 144 -c 512 -b 64 -t 4`, once with
`--gpu off` and once with `--gpu 99`. Repeat both with
`RUNNER_SCORE_CHUNKED=1`. For recovery adapters, supply the listed base
and `--lora` on both arms. The native decision model and split Flash Next
trunk have their own checks described in their reports.

| File | Inference | LoRA training |
| --- | --- | --- |
| cloudflare-clef-iq3_s-recovered | [Comparison](cloudflare-clef-iq3_s-recovered/inference.json) | [Four steps](cloudflare-clef-iq3_s-recovered.json) |
| cloudflare-clef-iq3_s-recovery-qr-001b-lora | [Comparison](cloudflare-clef-iq3_s-recovery-qr-001b-lora/inference.json) | [Four steps](cloudflare-clef-iq3_s-recovery-qr-001b-lora.json) |
| cloudflare-clef-iq3_s-recovery-qr-001e-lora | [Comparison](cloudflare-clef-iq3_s-recovery-qr-001e-lora/inference.json) | [Four steps](cloudflare-clef-iq3_s-recovery-qr-001e-lora.json) |
| gpt-oss-20b-mxfp4 | [Comparison](gpt-oss-20b-mxfp4/inference.json) | [Four steps](gpt-oss-20b-mxfp4.json) |
| gpt-oss-20b-keep30-mxfp4 | [Comparison](gpt-oss-20b-keep30-mxfp4/inference.json) | [Four steps](gpt-oss-20b-keep30-mxfp4.json) |
| qwen3.8-flash-next-gsq-rco-iq3_s | [Comparison](qwen3.8-flash-next-gsq-rco-iq3_s/inference.json) | [Four steps](qwen3.8-flash-next-gsq-rco-iq3_s.json) |
| cloudflare-clef-iq3_s-native | [Comparison](cloudflare-clef-iq3_s-native/inference.json) | [Four steps](cloudflare-clef-iq3_s-native.json) |
