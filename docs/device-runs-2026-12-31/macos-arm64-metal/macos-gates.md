# Runner 1.31.0 macOS gate record

Apple M5, 128 GB, macOS 27.0.1, arm64 Metal. Times are local CET in 2026.

## Source and build

The release pin is `d167584754367474409493d871d774b58028be48`, tree `3043263844d9add5e2bfa250efdea3adf3f8deeb`. Apple clang 21.0.0 (clang-2100.3.34.2) built all three strict binaries with zero compiler warnings. The default reported `runner 1.31.0` and the build recorded `RUNNER_BUILD_DIRTY=0`.

The earlier pin `28d36ea5160fa772a3d29ce21f58966da2ae3542` stopped at Gate 1 after 534.30 s with make exit 2. Q3_K training forward disagreed with the fused CPU dot product on all five shapes. The C audit of the incomplete run exited 1. Commit `d8ead91ebe50a1bc8fb8391590c73a6dbb2ea8fc` aligned the Metal accumulation order with NEON. The release suite restarted from scratch on the new pin.

A separate T3 train-gpu diagnostic outside the release gates failed both before and after the fix on scaled NVFP4 bias (97 differences). Continuing past that check in a diagnostic harness showed Q3_K forward moving from 0/5 to 5/5, with the other failure lines unchanged. This standalone diagnostic remains red. Gate 8 uses the checklist's T3 test-metal target.

Commands run in the pin checkout unless specified. `$R` is the run directory, `$D` the isolated dependencies and `$MODELS` the model cache. Inputs were verified hard links in a real models directory.

```text
make STRICT=1 debug
make STRICT=1 T3=1 runner
cp runner .build/release-runner-t3
export XR_T3_TEST_BIN="$PWD/.build/release-runner-t3"
make STRICT=1 runner
cp runner .build/release-pin
```

| Check | Start CET | End CET | Seconds | Exit | Swap start MiB | Max rise MiB | Peak pressure |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| debug | 12-31 16:59:19 | 12-31 16:59:34 | 14.57 | 0 | 1912.00 | 0.00 | 1 |
| t3 | 12-31 16:59:34 | 12-31 17:00:01 | 27.10 | 0 | 1912.00 | 0.00 | 1 |
| default | 12-31 17:00:01 | 12-31 17:00:29 | 27.85 | 0 | 1912.00 | 0.00 | 1 |

No level 2 samples.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| release-runner-t3 | 6321848 | 4ab5c6ccf58d499875d40b2a1e288a29014955fbbb02c86e74089093f32a84a4 |
| runner | 6405704 | 426a3de9b4fb957d57af6e0a44d2d16d4c1a5f34cbe89d56ea96f0c24910a503 |
| runner-debug | 42077168 | 2b84cabe8f30d9bd4145c75b464801b3c0579a38fe752d5ab21585529894050a |
| SmolLM2-135M-Instruct-Q8_0.gguf | 144811360 | 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83 |
| gemma-4-E4B_q4_0-it.gguf | 5154941280 | 676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee |
| SmolLM2-360M-Instruct-IQ3_XS.gguf | 218674080 | c8182ac657e26aa2d7d2ab93fad4f38c7c28c5436e9c69cfdf8dbe1a902ef2c0 |

## Environment and guard

Both environments passed pip dependency checks. All 45 applicable gold pins matched requirements commit `d550e5fdc75dd6a13738ceb6943083b7680793c6`. Python 3.14.11, pytest 9.1.1, torch 2.14.0, transformers 5.27.0, accelerate 1.16.0 and kernels 0.19.1. OpenSSL 3.6.2 was on PATH. The SDK environment had OpenAI 3.74.1 and Anthropic 2.23.0. Node 22.24.0 and npm 10.9.9 loaded ai 7.0.48, @ai-sdk/openai 3.0.0 and zod 4.1.8.

The guard sampled vm.swapusage and kern.memorystatus_vm_pressure_level at start, every 15 seconds and at completion. It stops on a rise above 1,500 MiB from the individual command's starting swap or pressure level 4.

```text
export G="$D/gold/bin/python" SDK="$D/sdk/bin/python"
export PYTHON="$G" PATH="$D/gold/bin:$OPENSSL_BIN:$PATH" HF_HUB_OFFLINE=1 HF_HOME="$R/cache/hf"
```

## 1. Strict suite and C skip audit

Root pytest counted 5,349 passed cases and 44 passed subtests. The hook counted 5,390 passed call reports. All 257 root skips and all 52 C skip lines were listed. Both commands exited 0.

```text
RUNNER_RELEASE_GATE=1 make STRICT=1 ROOT_PYTEST_TIMEOUT=7200 test PYTHON="$G"
"$G" scripts/release_gate_skips.py --runner ./runner --c-log "$R/gate1.log"
```


```text
train-gpu metal q3_K  5 shapes: transposed and forward batch-invariant, err 3.1e-07 / 4.6e-08 of the double reference (bound 1.5e-05); transposed the CPU chain's bytes in 5 of 5, forward vec_dot's in 5 of 5 (required: the CPU-order kernel)
release gate on darwin:metal (a release platform): 5390 passed, 257 skipped-listed, 0 skipped-unlisted (failures)
5349 passed, 257 skipped, 44 subtests passed in 2021.49s (0:33:41)
root-pytest: 2022.95s, exit 0, timeout=False
.build/ci/root.xml {"tests": 5606, "skipped": 257, "failed": 0}
release gate (C) on darwin:metal (a release platform): 52 skip line(s), 52 listed, 0 unlisted
release gate: 1037 list entries, 0 problem(s)
```

## 2. SDK conformance

All client suites ran with zero skips. The OpenAI legacy completions call emitted a deprecation warning. The wrapper's summary filter expected no warning and returned 1 after the gate exited 0. The log and exit status were checked directly. No rerun.

```text
PATH="$D/node/bin:$D/sdk/bin:$PATH" npm_config_update_notifier=false RUNNER_EXE="$PWD/runner" PYTHON="$SDK" scripts/conformance.sh
```


```text
576 passed, 1 warning in 56.69s
```

## 3. Gemma CPU compatibility

File digest, CPU load and chat passed. The report uses the relative models path. Size 1896 bytes, SHA-256 `b80df868bad449d738ef34adcc95cd34e678650bc3bdea7877143000eb2bf15f`.

```text
export report=1.31.0-2026-12-31-macos-gemma-4-e4b-qat.json
"$G" scripts/compat_matrix.py --runner ./runner --models-root . --gpu off --execute-checks --verify-files --model gemma-4-e4b-it-qat-q4_0 --out docs/compat-reports/"$report"
```

| Check | Start CET | End CET | Seconds | Exit | Swap start MiB | Max rise MiB | Peak pressure |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| gate1 | 12-31 17:00:29 | 12-31 17:49:37 | 2947.35 | 0 | 1912.00 | 0.00 | 1 |
| audit1 | 12-31 17:49:37 | 12-31 17:49:37 | 0.63 | 0 | 1317.06 | 0.00 | 1 |
| gate2 | 12-31 17:49:39 | 12-31 17:50:36 | 57.42 | 0 | 1317.06 | 0.00 | 1 |
| gate3 | 12-31 17:50:42 | 12-31 17:50:45 | 3.26 | 0 | 1317.06 | 0.00 | 1 |

No level 2 samples.

## 4. Release scan

The separate checkout at `5ef952a132b4636e04a61b0e19b2633084b3e447` contained the folded changelog, Linux CUDA evidence and the byte-identical Gemma report. Its src/ and Makefile matched the pin. The saved pin executable was copied to .build/release-pin and runner. The negative control used README.md from `3e3c86afa5979a3e7c5861fc50b2599a3c11791c`. Restoring the current README gave exit 0 with no stale release string. The coordinator handles the final head check.

```text
make STRICT=1 RUNNER_COPY_FROM=.build/release-pin release-check PYTHON="$G"
release-check: README does not identify the 1.31.0 banner
release-check: README's Published release line does not name 1.31.0
release-check: README contains stale release string '1.30.0'
release-check: README contains stale release string 'v1.30.0'
Old README exit 2
make STRICT=1 RUNNER_COPY_FROM=.build/release-pin release-check PYTHON="$G"
Current README exit 0, no stale release string
```

## 5. Metal server soak

SmolLM2 135M Q8_0 passed 100 identity cycles. As in 1.30.0, cancellation requested immediately on observing the phase used --cancel-delay 0. All 1,686 concurrent requests returned HTTP 200 with zero mismatches or invalid responses. The report path is relative to the run directory.

```text
"$G" scripts/soak-serve.py --runner ./runner --model models/SmolLM2-135M-Instruct-Q8_0.gguf --cycles 100 --cancels 20 --concurrent-seconds 120 --cancel-delay 0 --workdir "$R/soak"
```


```text
cancel 10/20 {'close_prefill': 10, 'close_prefill_landed': 10, 'id_prefill': 10, 'close_decode': 10, 'id_decode': 10, 'id_prefill_too_late': 0, 'id_decode_too_late': 0}
cancel 20/20 {'close_prefill': 20, 'close_prefill_landed': 20, 'id_prefill': 20, 'close_decode': 20, 'id_decode': 20, 'id_prefill_too_late': 0, 'id_decode_too_late': 0}
soak: 0 finding(s) in 147.1 s; device memory measured (phys_footprint); report $R/soak/report.json
```

## 6. Metal tolerances

```text
export F=models/SmolLM2-135M-Instruct-Q8_0.gguf
shasum -a 256 "$F"
5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83  models/SmolLM2-135M-Instruct-Q8_0.gguf
```


```text
./test-mv-tol "$F" --kernel k_mvf_q8_0 --require-abs
  twin refusals       : 0 (load probes; 0 off Metal; expected 0)
  max|dlogit|         : 0.00525117, not bit-identical to scalar
  absolute bound      : 0.608 = clean max 0.00608 x 100 (limit)
mv-tol: ok
```


```text
./test-attn-tol "$F" --arm coop --require-abs
  max|dlogit|         : 0.00637341, not bit-identical to scalar
  absolute bound      : 0.798 = clean max 0.00798 x 100 (limit)
attn-tol: ok
```


```text
./test-attn-tol "$F" --arm coop q8 --require-abs
  max|dlogit|         : 0.215874, not bit-identical to scalar
  absolute bound      : 1.48 = clean max 0.148 x 10 (limit)
attn-tol: ok
```


```text
./test-attn-tol "$F" --arm chunk --require-abs
  max|dlogit|         : 0.00648975, not bit-identical to scalar
  absolute bound      : 0.406 = clean max 0.00406 x 100 (limit)
attn-tol: ok
```


```text
./test-attn-tol "$F" --arm gqa --require-abs
  max|dlogit|         : 0.00648975, not bit-identical to scalar
  absolute bound      : 0.406 = clean max 0.00406 x 100 (limit)
attn-tol: ok
```

## 7. Offline CPU gold logits

26 passed, zero failed and zero skipped. Requirements commit `d550e5fdc75dd6a13738ceb6943083b7680793c6`.

```text
CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 "$D/gold/bin/pytest" -ra tests/test_gold_logits.py
============================== 26 passed in 2.42s ==============================
```

| Check | Start CET | End CET | Seconds | Exit | Swap start MiB | Max rise MiB | Peak pressure |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| stale4make | 12-31 17:55:22 | 12-31 17:55:53 | 31.53 | 2 | 1317.06 | 0.00 | 1 |
| gate4 | 12-31 17:55:53 | 12-31 17:55:57 | 3.72 | 0 | 1317.06 | 0.00 | 1 |
| gate5 | 12-31 17:56:00 | 12-31 17:58:27 | 147.27 | 0 | 1317.06 | 0.00 | 1 |
| gate6-mv | 12-31 17:58:28 | 12-31 17:58:29 | 1.14 | 0 | 1317.06 | 0.00 | 1 |
| gate6-coop | 12-31 17:58:29 | 12-31 17:58:30 | 0.93 | 0 | 1317.06 | 0.00 | 1 |
| gate6-coop-q8 | 12-31 17:58:30 | 12-31 17:58:31 | 0.93 | 0 | 1317.06 | 0.00 | 1 |
| gate6-chunk | 12-31 17:58:31 | 12-31 17:58:32 | 0.70 | 0 | 1317.06 | 0.00 | 1 |
| gate6-gqa | 12-31 17:58:32 | 12-31 17:58:32 | 0.77 | 0 | 1317.06 | 0.00 | 1 |
| gate7 | 12-31 17:58:33 | 12-31 17:58:36 | 2.99 | 0 | 1317.06 | 0.00 | 1 |

No level 2 samples.

## 8. T3 Metal

The strict target exited 0 with zero compiler warnings. Four runtime warnings identified the explicitly unverified Qwen4 test exports. The four pytest groups passed 139 cases with zero skips. All four C skip lines matched the darwin:metal list.

```text
make STRICT=1 T3=1 test-metal
```


```text
metal shaders: 571 kernels present, 0 skipped (roster read from src/metal.m)
77 passed in 37.18s
.build/ci/metal-kv-grow.xml {"tests": 77, "skipped": 0, "failed": 0}
Metal training products: 7322 forward and 5418 transposed
Qwen4 T3 mixer: CPU tape 204.9343563625589, solo 204.9343563625589, Metal tape 204.93435631878674, |gap| 4.377216100692749e-08
Metal training products: 7784 forward and 5421 transposed
Qwen4 T3 mixer: CPU tape 204.9343563625589, solo 204.9343563625589, Metal tape 204.93435631878674, |gap| 4.377216100692749e-08
Metal training products: 7800 forward and 5421 transposed
Qwen4 T3 mixer: CPU tape 204.9416036605835, solo 204.9416036605835, Metal tape 204.9416032359004, |gap| 4.246830940246582e-07
16 passed in 12.29s
.build/ci/metal-qwen4.xml {"tests": 16, "skipped": 0, "failed": 0}
test-olmo2-h32.gguf, KV q8: gpu-identity: ok (mean|dlogit| 2.37e-07 = 5.66e-08 of mean range, limit 1e-05, worst 1.25e-06)
test-olmo2-h32.gguf, KV k8v4: gpu-identity: ok (mean|dlogit| 2.45e-07 = 5.85e-08 of mean range, limit 1e-05, worst 1.37e-06)
test-olmo2-h32-gqa.gguf, KV q8: gpu-identity: ok (mean|dlogit| 2.3e-07 = 5.15e-08 of mean range, limit 1e-05, worst 1.28e-06)
test-olmo2-h32-gqa.gguf, KV k8v4: gpu-identity: ok (mean|dlogit| 2.46e-07 = 5.46e-08 of mean range, limit 1e-05, worst 1.4e-06)
test-olmo2-h32-gqa.gguf, KV fp4: gpu-identity: ok (mean|dlogit| 2.27e-07 = 5.01e-08 of mean range, limit 1e-05, worst 1.19e-06)
test-olmo2-gqa.gguf, KV fp4: gpu-identity: ok (mean|dlogit| 2.17e-07 = 5.51e-08 of mean range, limit 1e-05, worst 1.04e-06)
40 passed in 7.84s
.build/ci/metal-iquants.xml {"tests": 40, "skipped": 0, "failed": 0}
=== Vision LoRA Metal: 233 passed, 0 failed ===
6 passed in 52.41s
.build/ci/metal-dflash.xml {"tests": 6, "skipped": 0, "failed": 0}
```


```text
C skips 4 failed steps 0
785 f32-gpu skipped (asked kv_q8=0 kv_fp4=0 k8v4=0 f32=1 gpu=1, got kv_q8=0 kv_fp4=0 k8v4=0 f32=0 gpu=30/30 layers)
786 f32 tolerance gate : skipped (f32 or GPU unavailable)
785 f32-gpu skipped (asked kv_q8=0 kv_fp4=0 k8v4=0 f32=1 gpu=1, got kv_q8=0 kv_fp4=0 k8v4=0 f32=0 gpu=30/30 layers)
786 f32 tolerance gate : skipped (f32 or GPU unavailable)
C listed 4 unlisted 0
```

### Supplementary compact-cache measurements

The recipe removes the fixtures and prints the final line only. Regenerating three fixtures with the recipe commands let us capture all replay and logits lines using the same T3 binary. No skips or f16 downgrades occurred. All six n_batch 1 final lines matched the checklist gate byte for byte.

```text
"$G" scripts/make-test-olmo2.py test-olmo2-gqa.gguf --gqa
"$G" scripts/make-test-olmo2.py test-olmo2-h32.gguf --head-dim 32
"$G" scripts/make-test-olmo2.py test-olmo2-h32-gqa.gguf --head-dim 32 --gqa
e9038fa43735ae888cfd408fb200bce7c647076938eec0907afaea177fe6c586  test-olmo2-gqa.gguf
9d9f14a228864169fc573f1ef5c50e6197ecc2634383a16bd937331f405cf959  test-olmo2-h32.gguf
3eca2d375fb12f778c69849e21c1950938e57905962ee8e0636d8b0bf8757c21  test-olmo2-h32-gqa.gguf
52ebf577ff8d0347824f3c8e3d9ae233c5a2279ca363607347959dfcedfe9927  test-gpu-identity
```


```text
GPU_ID_KV=q8 GPU_ID_LIMIT=1e-5 ./test-gpu-identity test-olmo2-h32.gguf 0 7
  before the replay: 0.000148 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5707 differ, mean|dlogit| 2.37e-07 = 5.66e-08 of mean range 4.19 (limit 1e-05), worst 1.25e-06
gpu-identity: ok (mean|dlogit| 2.37e-07 = 5.66e-08 of mean range, limit 1e-05, worst 1.25e-06)
```


```text
GPU_ID_KV=q8 GPU_ID_LIMIT=1e-5 ./test-gpu-identity test-olmo2-h32.gguf 0 1
  before the replay: 0.000148 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5707 differ, mean|dlogit| 2.37e-07 = 5.66e-08 of mean range 4.19 (limit 1e-05), worst 1.25e-06
gpu-identity: ok (mean|dlogit| 2.37e-07 = 5.66e-08 of mean range, limit 1e-05, worst 1.25e-06)
```


```text
GPU_ID_KV=k8v4 GPU_ID_LIMIT=1e-5 ./test-gpu-identity test-olmo2-h32.gguf 0 7
  before the replay: 5.85e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5727 differ, mean|dlogit| 2.45e-07 = 5.85e-08 of mean range 4.2 (limit 1e-05), worst 1.37e-06
gpu-identity: ok (mean|dlogit| 2.45e-07 = 5.85e-08 of mean range, limit 1e-05, worst 1.37e-06)
```


```text
GPU_ID_KV=k8v4 GPU_ID_LIMIT=1e-5 ./test-gpu-identity test-olmo2-h32.gguf 0 1
  before the replay: 5.85e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5727 differ, mean|dlogit| 2.45e-07 = 5.85e-08 of mean range 4.2 (limit 1e-05), worst 1.37e-06
gpu-identity: ok (mean|dlogit| 2.45e-07 = 5.85e-08 of mean range, limit 1e-05, worst 1.37e-06)
```


```text
GPU_ID_KV=q8 GPU_ID_LIMIT=1e-5 ./test-gpu-identity test-olmo2-h32-gqa.gguf 0 7
  before the replay: 5.15e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5691 differ, mean|dlogit| 2.3e-07 = 5.15e-08 of mean range 4.47 (limit 1e-05), worst 1.28e-06
gpu-identity: ok (mean|dlogit| 2.3e-07 = 5.15e-08 of mean range, limit 1e-05, worst 1.28e-06)
```


```text
GPU_ID_KV=q8 GPU_ID_LIMIT=1e-5 ./test-gpu-identity test-olmo2-h32-gqa.gguf 0 1
  before the replay: 5.15e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5691 differ, mean|dlogit| 2.3e-07 = 5.15e-08 of mean range 4.47 (limit 1e-05), worst 1.28e-06
gpu-identity: ok (mean|dlogit| 2.3e-07 = 5.15e-08 of mean range, limit 1e-05, worst 1.28e-06)
```


```text
GPU_ID_KV=k8v4 GPU_ID_LIMIT=1e-5 ./test-gpu-identity test-olmo2-h32-gqa.gguf 0 7
  before the replay: 5.46e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5686 differ, mean|dlogit| 2.46e-07 = 5.46e-08 of mean range 4.5 (limit 1e-05), worst 1.4e-06
gpu-identity: ok (mean|dlogit| 2.46e-07 = 5.46e-08 of mean range, limit 1e-05, worst 1.4e-06)
```


```text
GPU_ID_KV=k8v4 GPU_ID_LIMIT=1e-5 ./test-gpu-identity test-olmo2-h32-gqa.gguf 0 1
  before the replay: 5.46e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5686 differ, mean|dlogit| 2.46e-07 = 5.46e-08 of mean range 4.5 (limit 1e-05), worst 1.4e-06
gpu-identity: ok (mean|dlogit| 2.46e-07 = 5.46e-08 of mean range, limit 1e-05, worst 1.4e-06)
```


```text
GPU_ID_KV=fp4 GPU_ID_LIMIT=1e-5 ./test-gpu-identity test-olmo2-h32-gqa.gguf 0 7
  before the replay: 5.08e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5665 differ, mean|dlogit| 2.3e-07 = 5.08e-08 of mean range 4.52 (limit 1e-05), worst 1.19e-06
gpu-identity: ok (mean|dlogit| 2.3e-07 = 5.08e-08 of mean range, limit 1e-05, worst 1.19e-06)
```


```text
GPU_ID_KV=fp4 GPU_ID_LIMIT=1e-5 ./test-gpu-identity test-olmo2-h32-gqa.gguf 0 1
  before the replay: 5.01e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5645 differ, mean|dlogit| 2.27e-07 = 5.01e-08 of mean range 4.52 (limit 1e-05), worst 1.19e-06
gpu-identity: ok (mean|dlogit| 2.27e-07 = 5.01e-08 of mean range, limit 1e-05, worst 1.19e-06)
```


```text
GPU_ID_KV=fp4 GPU_ID_LIMIT=1e-5 ./test-gpu-identity test-olmo2-gqa.gguf 0 7
  before the replay: 5.51e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5687 differ, mean|dlogit| 2.17e-07 = 5.51e-08 of mean range 3.93 (limit 1e-05), worst 1.04e-06
gpu-identity: ok (mean|dlogit| 2.17e-07 = 5.51e-08 of mean range, limit 1e-05, worst 1.04e-06)
```


```text
GPU_ID_KV=fp4 GPU_ID_LIMIT=1e-5 ./test-gpu-identity test-olmo2-gqa.gguf 0 1
  before the replay: 5.51e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5687 differ, mean|dlogit| 2.17e-07 = 5.51e-08 of mean range 3.93 (limit 1e-05), worst 1.04e-06
gpu-identity: ok (mean|dlogit| 2.17e-07 = 5.51e-08 of mean range, limit 1e-05, worst 1.04e-06)
```

### Default runner restoration

The restored default matched the saved pin byte for byte.

```text
make STRICT=1 runner
```

| Check | Start CET | End CET | Seconds | Exit | Swap start MiB | Max rise MiB | Peak pressure |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| gate8 | 12-31 17:58:36 | 12-31 18:02:19 | 223.35 | 0 | 1317.06 | 0.00 | 1 |
| cc-h32-q8-7 | 12-31 18:02:22 | 12-31 18:02:23 | 0.17 | 0 | 1317.06 | 0.00 | 1 |
| cc-h32-q8-1 | 12-31 18:02:23 | 12-31 18:02:23 | 0.23 | 0 | 1317.06 | 0.00 | 1 |
| cc-h32-k8v4-7 | 12-31 18:02:23 | 12-31 18:02:23 | 0.17 | 0 | 1317.06 | 0.00 | 1 |
| cc-h32-k8v4-1 | 12-31 18:02:23 | 12-31 18:02:23 | 0.23 | 0 | 1317.06 | 0.00 | 1 |
| cc-h32-gqa-q8-7 | 12-31 18:02:23 | 12-31 18:02:24 | 0.17 | 0 | 1317.06 | 0.00 | 1 |
| cc-h32-gqa-q8-1 | 12-31 18:02:24 | 12-31 18:02:24 | 0.23 | 0 | 1317.06 | 0.00 | 1 |
| cc-h32-gqa-k8v4-7 | 12-31 18:02:24 | 12-31 18:02:24 | 0.17 | 0 | 1317.06 | 0.00 | 1 |
| cc-h32-gqa-k8v4-1 | 12-31 18:02:24 | 12-31 18:02:24 | 0.17 | 0 | 1317.06 | 0.00 | 1 |
| cc-h32-gqa-fp4-7 | 12-31 18:02:24 | 12-31 18:02:25 | 0.18 | 0 | 1317.06 | 0.00 | 1 |
| cc-h32-gqa-fp4-1 | 12-31 18:02:25 | 12-31 18:02:25 | 0.23 | 0 | 1317.06 | 0.00 | 1 |
| cc-gqa-fp4-7 | 12-31 18:02:25 | 12-31 18:02:25 | 0.17 | 0 | 1317.06 | 0.00 | 1 |
| cc-gqa-fp4-1 | 12-31 18:02:25 | 12-31 18:02:25 | 0.17 | 0 | 1317.06 | 0.00 | 1 |
| restore | 12-31 18:02:25 | 12-31 18:02:26 | 0.23 | 0 | 1317.06 | 0.00 | 1 |

No level 2 samples.

## Supplementary Tier 1 checks

All six Metal replies matched the committed pins. Each model served with RUNNER_GPU_FALLBACK=fail and returned the requested fact. The checks verified the same pin binary and the roster file hashes. Each invocation wrote a separate JSON document. The original files remain private.

| Row | Backend | Status | Tokens | Reply SHA-256 |
| --- | --- | --- | ---: | --- |
| inkling-2-mini-selective-q6_k-expiq3_xxs-mix | metal | match | 438 | a34e40e2dcd0e63e691a2e71318713987ab03799439c1422edfcd97e93ac47eb |
| inkling-2-mini-selective-q6_k-expnvfp4-mix | metal | match | 352 | 20737069d50095a959cb178a3a23a0f8ff9a18c677da9dd849cf6434431709e5 |
| qwen4-35b-a3b-q2_k-bartowski | metal | match | 48 | 6e14354eb14ab927044eff4614739c7e9927987fe5076b88c1425d504078b21d |
| qwen4-35b-a3b-iq3-640k-recovered | metal | match | 48 | 4adabaca0163deaf305d85d4825ca5fd940547b475939bd2d044dd1496ce1f87 |
| nemochonk-nano-95b-a7b-preview-q8_0-mxfp4 | metal | match | 332 | 3310c36c1351c93a5d150e431f8bed8c0aa47c8e768010b097be77cf8a435ad1 |
| muse-glimmer-1.5-30b-ud-q5_k_xl | metal | match | 48 | da37b52d6e9a9f88d32a32bb3868a838a6e8acf7a04936565aa5632d3ba7fd06 |


```text
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row inkling-2-mini-selective-q6_k-expiq3_xxs-mix --model "$MODELS/Inkling-2-Mini-selective-q6_k-expiq3_xxs-mix.gguf" --out ../smokes/tier-metal-inkling-2-mini-selective-q6_k-expiq3_xxs-mix.json
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row inkling-2-mini-selective-q6_k-expnvfp4-mix --model "$MODELS/inkling2-metal/Inkling-2-Mini-selective-q6_k-expnvfp4-mix.gguf" --out ../smokes/tier-metal-inkling-2-mini-selective-q6_k-expnvfp4-mix.json
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row qwen4-35b-a3b-q2_k-bartowski --model "$MODELS/metal-admission/qwen4-35b-a3b-q2_k-bartowski/Qwen4-35B-A3B-Q2_K.gguf" --out ../smokes/tier-metal-qwen4-35b-a3b-q2_k-bartowski.json
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row qwen4-35b-a3b-iq3-640k-recovered --model "$MODELS/decouple/Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00001-of-00002.gguf" --model "$MODELS/decouple/Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00002-of-00002.gguf" --out ../smokes/tier-metal-qwen4-35b-a3b-iq3-640k-recovered.json
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row nemochonk-nano-95b-a7b-preview-q8_0-mxfp4 --model "$MODELS/decouple/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf" --out ../smokes/tier-metal-nemochonk-nano-95b-a7b-preview-q8_0-mxfp4.json
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row muse-glimmer-1.5-30b-ud-q5_k_xl --model "$MODELS/decouple/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf" --out ../smokes/tier-metal-muse-glimmer-1.5-30b-ud-q5_k_xl.json
```

| Check | Start CET | End CET | Seconds | Exit | Swap start MiB | Max rise MiB | Peak pressure |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| tier-metal-inkling-2-mini-selective-q6_k-expiq3_xxs-mix | 12-31 18:02:31 | 12-31 18:02:44 | 13.28 | 0 | 1317.06 | 0.00 | 1 |
| tier-metal-inkling-2-mini-selective-q6_k-expnvfp4-mix | 12-31 18:02:44 | 12-31 18:02:56 | 12.43 | 0 | 1317.06 | 0.00 | 1 |
| tier-metal-qwen4-35b-a3b-q2_k-bartowski | 12-31 18:02:56 | 12-31 18:03:07 | 10.71 | 0 | 1317.06 | 0.00 | 1 |
| tier-metal-qwen4-35b-a3b-iq3-640k-recovered | 12-31 18:03:07 | 12-31 18:03:22 | 14.32 | 0 | 1317.06 | 0.00 | 1 |
| tier-metal-nemochonk-nano-95b-a7b-preview-q8_0-mxfp4 | 12-31 18:03:22 | 12-31 18:03:54 | 32.34 | 0 | 1317.06 | 0.00 | 1 |
| tier-metal-muse-glimmer-1.5-30b-ud-q5_k_xl | 12-31 18:03:54 | 12-31 18:04:06 | 11.79 | 0 | 1317.06 | 0.00 | 1 |

No level 2 samples.

### Separate CPU reproducibility check

There were no existing macos-arm64-metal/cpu pins for these rows. An isolated archive used the saved default runner and --backend cpu. The first Inkling IQ3_XXS control exited 1 after 50.39 s because --pin required the local build flags. It wrote no pin. After supplying --build-flags from the main.c compiler line, all six controls recorded the required fact and all six fresh loads reproduced the answers byte for byte. Peak swap rise was zero and peak pressure was 1. These controls measure same-build reproducibility only. The CPU controls and their generated pins remain private. No committed answer or roster entry changed.
