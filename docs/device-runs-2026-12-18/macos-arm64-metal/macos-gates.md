# Runner 1.26.0 macOS gate record

Status: PASS. The flavor preparation and all eight ordered macOS gates (docs/release-checklist.md section 3) passed on engine commit `75764505`. The first release head, `bd83d05a`, stopped at the first flavor build; that result is recorded below.

## Provenance

- Engine commit: `75764505acfb08584cb588a246733c4cfae06150`, release/1.26.0. It is the version pin `980dd15e4d95b895f4ea6ef263a0ad53e9b81b53`, the folded changelog `bd83d05a`, and one fix: the four `sprintf` calls in `src/nemochonk_derive.c` became `snprintf` with the allocated size. No other file changed.
- Apple M1, 8 GiB RAM, macOS 27.0.1, Apple clang 21.0.0. Python 3.14.8 virtual environments (the step 1 suite environment: the gold-logits requirements plus pytest-xdist, the OpenAI and Anthropic SDKs, sentencepiece, cryptography, model-signing, pyopenssl and certifi; step 7 used its own environment built from the pinned file alone). Node 24.15.0 for the AI SDK.
- Every gate ran from the clean commit (build stamp dirty flag 0). The evidence files were committed after the last gate, so no binary was rebuilt for a moved HEAD. No push, merge, tag or PR-state change was performed for this verification.
- `./runner --version`: `runner 1.26.0`; T3: `runner 1.26.0 (t3)`.

Binary SHA-256 values, unchanged from the flavor builds through the last gate:

- default: `310510a6d5585598caf4d63eec25eb44b00073e37b734494113b1310c09e39d0`.
- t3: `1d5a53f136d9b3a75486f0fe0da61ff41c759ffe8d7a7d138bd2be61b7686dff`.
- debug: `5de1e8e6fe6baeb0dec21ac56bb3077bd49809ed6e7220943f2328406cb43a87`.

## First head bd83d05a: stopped at the sanitizer flavor

`make STRICT=1 debug` failed with four errors, one per call: `src/nemochonk_derive.c:2147`, `2506`, `2507` and `2583`, `'sprintf' is deprecated ... [-Werror,-Wdeprecated-declarations]`. The macOS SDK declares `sprintf` deprecated; in an optimized build `_FORTIFY_SOURCE` routes it to `__sprintf_chk` and hides the declaration, and the sanitizer flags turn fortification off, so only the sanitizer flavor saw it. `make STRICT=1 T3=1 runner` and `make STRICT=1 runner` built on that head with zero warnings. Without `runner-debug` the release-gated root suite cannot pass (its tests skip unlisted), so no gate ran on `bd83d05a`. A record-mode diagnostic of step 1 was started on that head and stopped after 126 s, inside the C gates, with no finding; it is not a gate result. The fix is commit `75764505`.

## Preparation and guard

The real models directory used hard links, all checked against the checklist's table before the gates and again after them:

- `models/gemma-4-E4B_q4_0-it.gguf`: 5,154,941,280 bytes; SHA-256 `676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee`.
- `models/SmolLM2-135M-Instruct-Q8_0.gguf`: 144,811,360 bytes; SHA-256 `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`.
- `models/SmolLM2-360M-Instruct-IQ3_XS.gguf`: 218,674,080 bytes; SHA-256 `c8182ac657e26aa2d7d2ab93fad4f38c7c28c5436e9c69cfdf8dbe1a902ef2c0`.

The soak's model, not in the table, was also a hard link: `models/SmolLM2-1.7B-Instruct-Q4_K_M.gguf`, 1,055,609,824 bytes, SHA-256 `77665ea4815999596525c636fbeb56ba8b080b46ae85efef4f0d986a139834d7`, the model of the 1.21.0 to 1.24.0 soaks. Nothing was fetched.

Flavors, in the checklist's order: `make STRICT=1 debug`, `make STRICT=1 T3=1 runner` (copied to `.build/release-runner-t3`, exported as `XR_T3_TEST_BIN`), `make STRICT=1 runner`. All exit 0 in 67.5 s, with zero warnings and zero errors.

The guard sampled `vm.swapusage` and `kern.memorystatus_vm_pressure_level` every 15 seconds around every step, with a stop at a rise of 1,500,000,000 bytes over each step's start or at pressure level 4. Starting swap was 257.12 MiB (257.44 MiB from step 5); the peak rise was 0.32 MiB (step 3); the maximum pressure was level 1. No level 2 warning or level 4 critical sample occurred, and no step was stopped by the guard.

## Step 1: make test under the release gate

`RUNNER_RELEASE_GATE=1 make STRICT=1 test` with `set -o pipefail`: make exit status 0, 1,667.1 s.

- Root pytest: `4289 passed, 248 skipped, 44 subtests passed in 1037.66s`.
- Root release-gate summary: `4330 passed, 248 skipped-listed, 0 skipped-unlisted`.
- Python client: `56 passed`, zero skipped.
- `python3 scripts/release_gate_skips.py --c-log`: exit 0; `64 skip line(s), 64 listed, 0 unlisted`; `535 list entries, 0 problem(s)`.
- Compiler warnings: 0. The sixteen `warning:` lines in the log are the runner's own runtime notices (for example the unverified-Qwen4 switch and the mlock fallback).

## Ordered macOS gates

- Conformance: `576 passed in 57.53s`, zero skips. The OpenAI (2.47.0) and Anthropic (0.118.0) SDKs were installed in the environment for the run, and the AI SDK came from `npm install --ignore-scripts` in `tests/aisdk`.
- Gemma CPU compat matrix: exit 0; file checksum, load and chat each passed; complete=true. The report names `loaded models/gemma-4-E4B_q4_0-it.gguf`, with no home-directory path. Report SHA-256: `379f99702f8de6f6948dca5fe8888f7f3e8d7be2da65eaeca7215a1618668f03`.
- release-check (`make STRICT=1 release-check`, the gate's build configuration; a plain `make` would relink the runner from another object directory): exit 2, naming only the pending CUDA receipt: `no full CUDA gate recorded for 1.26.0 (CUDA classes in the ledger: windows-x86_64-cuda, linux-x86_64-cuda)`. Scan proof, with `-o runner` so the README edit did not relink a dirty binary: with the README's `Version` line set to `1.25.1`, exit 2 with `README does not identify the 1.26.0 banner` and `README contains stale release string '1.25.1'`; with the pin restored, no stale-string line, only the CUDA line. The run at the branch's final head follows the CUDA receipt.
- Metal soak, on the Metal backend: `soak: 0 finding(s) in 302.3 s; device memory measured (phys_footprint)`. Identity 100/100. Cancellation counts: close-prefill 20 (20 landed), id-prefill 20, close-decode 20, id-decode 20, late counts 0/0. Context walk: 4,096 and 4,097 prompt tokens refused with 400 `context_length_exceeded`; 4,095 plus one token and 4,088 plus 64 answered 200 with `length`. Concurrent requests 143/143 HTTP 200, zero mismatches and invalid replies.
- Real-file tolerance: all five cases ended `ok` within the existing absolute bounds. No bound was changed. Matvec `twin refusals : 0 (load probes; 0 off Metal; expected 0)`.

| Case | max absolute dlogit | Absolute bound |
|---|---:|---:|
| mv-q8 (`k_mvf_q8_0`) | 0.00542855 | 0.608 |
| attn-coop | 0.00641823 | 0.798 |
| attn-coop-q8 | 0.150784 | 1.48 |
| attn-chunk | 0.00764185 | 0.406 |
| attn-gqa | 0.00764185 | 0.406 |

- Gold-logits harness on the CPU (`CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1`, a fresh environment from `tests/compatibility/gold-logits-requirements.txt` at commit `d550e5fdc75dd6a13738ceb6943083b7680793c6`, torch 2.14.0, transformers 5.27.0): `25 passed in 4.33s`, zero failed and zero skipped. The run added `-p no:cacheprovider` to keep pytest's cache out of the tree.
- Canonical T3 Metal suite: `make STRICT=1 T3=1 test-metal` exit 0 in 201 seconds, zero compiler warnings, then `make STRICT=1 runner` relinked the default binary to the same SHA-256. Its pytest parts: metal-kv-grow 77 passed, metal-qwen4 9 passed and metal-iquants 40 passed, zero skips. Its four skip lines are all listed for darwin:metal.

T3 compact-cache identity details. The make recipe prints only each case's last line, so the `before the replay` and logits lines below were printed by running the same T3 `test-gpu-identity` binary again on fixtures regenerated with the recipe's generator and arguments, with the recipe's settings (`GPU_ID_KV`, `GPU_ID_LIMIT=1e-5`, n_batch 7 then 1); each final line matches the gate's. The n_batch 1 figures:

KV q8, OLMo2 head-32:

```text
  before the replay: 0.00015 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5703 differ, mean|dlogit| 2.57e-07 = 6.13e-08 of mean range 4.19 (limit 1e-05), worst 1.64e-06
```

KV q8, OLMo2 head-32 GQA:

```text
  before the replay: 5.16e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5647 differ, mean|dlogit| 2.3e-07 = 5.16e-08 of mean range 4.47 (limit 1e-05), worst 1.43e-06
```

KV k8v4, OLMo2 head-32:

```text
  before the replay: 5.97e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5738 differ, mean|dlogit| 2.5e-07 = 5.97e-08 of mean range 4.2 (limit 1e-05), worst 1.43e-06
```

KV k8v4, OLMo2 head-32 GQA:

```text
  before the replay: 5.04e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5650 differ, mean|dlogit| 2.27e-07 = 5.04e-08 of mean range 4.5 (limit 1e-05), worst 1.43e-06
```

KV fp4, OLMo2 head-32 GQA:

```text
  before the replay: 5.08e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5627 differ, mean|dlogit| 2.3e-07 = 5.08e-08 of mean range 4.52 (limit 1e-05), worst 1.31e-06
```

KV fp4, OLMo2 GQA:

```text
  before the replay: 5.9e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5721 differ, mean|dlogit| 2.32e-07 = 5.9e-08 of mean range 3.93 (limit 1e-05), worst 1.58e-06
```

## NemoChonk Nano (not a gate)

`make STRICT=1 test-nemochonk-m1 test-nemochonk-m2` on `75764505`: exit 0, zero warnings. `test-nemochonk-m1: PASS (vision strip, qscale_weight skip, >=8-bit floors, bit-exact MXFP4 repack, uint16 bijection, 4K page alignment)`; `test-nemochonk-m2: PASS (tekken-num3 BPE, mistral-v15 low/high/max + tool closure, pre-temp min_p sampler)`. m2 ran without `NEMOCHONK_GGUF` and the reference vectors, so only its built-in synthetic cases ran. The family has no Metal route.

## Scope and retained evidence

Raw logs remain private. The sanitized compatibility report and the macOS device row are committed beside this record. Linux CUDA and the previous-release Linux CPU replay are separate receipts, and release-check at the branch's final head follows them.
