# Runner 1.30.0 macOS gate record

Apple M5, 128 GB, macOS 27.0.1, arm64 Metal. Times are CET on 2026-12-27 and 2026-12-28. All eight macOS gates passed.

## Fresh checkout and identity

The engine pin was `e8d4623a49e4ad082d38275fe9016be8e895c695` (tree `8d750d1728b3b7add9793c70d0a1365f54166ee1`) on `release/1.30.0`. The build recorded `RUNNER_BUILD_DIRTY=0`. Apple clang 21.0.0 (clang-2100.3.34.2) built the three executables with strict warnings enabled. The strict builds produced zero compiler warnings. The default executable returned `runner 1.30.0`. Its saved copy and the restored binary matched byte for byte.

Here `$R` is the isolated run directory, `$D` the private dependency directory and `$MODELS` the local model cache. Commands ran in `$R/tree` unless noted. The three model files were hard links in a real `models/` directory, verified against the checklist before use.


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
| debug | 12-27 23:27:24 | 12-27 23:27:41 | 16.94 | 0 | 765.06 | 0.00 | 1 |
| t3 | 12-27 23:27:41 | 12-27 23:28:05 | 23.95 | 0 | 765.06 | 0.00 | 1 |
| default | 12-27 23:28:05 | 12-27 23:28:29 | 24.72 | 0 | 765.06 | 0.00 | 1 |

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| runner | 5831480 | 78d4aa714686e9cff47d836902d722eb8dc8c88b7554e1e66eb0e4766a78f3fd |
| runner-debug | 37350160 | 07d5c0466493c8ecc672cb04a55a2ac2c4887e89db83f3166f57a7f80f9acb75 |
| release-runner-t3 | 5747656 | df18f03aa0712af7fb69667091c242c3c347d45b1dd9f7f39b436e0ac2dce14f |
| SmolLM2-135M-Instruct-Q8_0.gguf | 144811360 | 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83 |
| SmolLM2-360M-Instruct-IQ3_XS.gguf | 218674080 | c8182ac657e26aa2d7d2ab93fad4f38c7c28c5436e9c69cfdf8dbe1a902ef2c0 |
| gemma-4-E4B_q4_0-it.gguf | 5154941280 | 676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee |

## Release environment

The existing private environments passed pip dependency checks. All 45 applicable gold pins matched requirements commit `d550e5fdc75dd6a13738ceb6943083b7680793c6`. The run required no new downloads or global installations.

- Python 3.14.11, Unicode 16.0.0, pytest 9.1.1, torch 2.14.0, transformers 5.27.0, accelerate 1.16.0 and kernels 0.19.1.
- cryptography 51.0.1, model-signing 1.1.1, pyOpenSSL 26.5.1 and certifi 2026.11.20.
- OpenSSL 3.6.2 with the mac command on PATH for these processes.
- The separate client environment used OpenAI 3.74.1 and Anthropic 2.23.0. Node 22.24.0 and npm 10.9.9 loaded ai 7.0.48, @ai-sdk/openai 3.0.0 and zod 4.1.8.


```text
export G="$D/gold/bin/python" SDK="$D/sdk/bin/python"
export PYTHON="$G" PATH="$D/gold/bin:$OPENSSL_BIN:$PATH"
export HF_HUB_OFFLINE=1 HF_HOME="$R/cache/hf"
```

Every guarded command sampled `sysctl -n vm.swapusage` and `sysctl -n kern.memorystatus_vm_pressure_level` at start, every 15 seconds and at completion. The stop thresholds were a rise over 1,500 MiB from the command’s start and pressure level 4. No level 2 or critical sample occurred. The logs retained the process exit codes directly.

## 1. Strict suite and C scan

The 7,200-second root timeout matched the previous release. The release hook counts passed call reports. Pytest and JUnit separately count test cases. The final hook line covers the root suite. The earlier lines describe the component runs.


```text
RUNNER_RELEASE_GATE=1 make STRICT=1 ROOT_PYTEST_TIMEOUT=7200 test PYTHON="$G"
"$G" scripts/release_gate_skips.py --runner ./runner --c-log "$R/gate1.log"
```


```text
release gate on darwin:metal (a release platform): 1 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 7 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 77 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 16 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 40 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 6 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 26 passed, 3 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 18 passed, 4 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 45 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 70 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 5371 passed, 257 skipped-listed, 0 skipped-unlisted (failures)
5330 passed, 257 skipped, 44 subtests passed in 2140.41s (0:35:40)
root-pytest: 2141.93s, exit 0, timeout=False
.build/ci/root.xml {"tests": 5587, "skipped": 257, "failed": 0}
release gate (C) on darwin:metal (a release platform): 52 skip line(s), 52 listed, 0 unlisted
release gate: 1037 list entries, 0 problem(s)
```

## 2. SDK conformance

The optional client SDKs were added for this run from the private cache. The temporary node_modules directory was moved back out afterward. The OpenAI legacy completions test emitted one deprecation warning. The wrapper expected a warning-free summary and stopped after pytest exited 0. The summary was checked manually, with zero skipped or failed tests. No rerun was needed.


```text
PATH="$D/node/bin:$D/sdk/bin:$PATH" npm_config_update_notifier=false RUNNER_EXE="$PWD/runner" PYTHON="$SDK" scripts/conformance.sh
```


```text
576 passed, 1 warning in 76.70s (0:01:16)
```

## 3. Gemma CPU compatibility

File digest, CPU load and chat passed. The original report contains `loaded models/gemma-4-E4B_q4_0-it.gguf` and no home path. Local date 2026-12-28, generated UTC 2026-12-27T23:21:37Z. File size 1896 bytes, SHA-256 `fb66d363c4530e4c909540146ac648714830c62ea4541b1f531459ceaad9c282`.


```text
export report=1.30.0-2026-12-28-macos-gemma-4-e4b-qat.json
"$G" scripts/compat_matrix.py --runner ./runner --models-root . --gpu off --execute-checks --verify-files --model gemma-4-e4b-it-qat-q4_0 --out docs/compat-reports/"$report"
```

## 4. Release check

A separate checkout at `51aeaf844d42bd1645eb0da507473af1e8dcfaf8` included the Linux evidence. Both src/ and Makefile matched the engine pin. The report and saved engine executable were copied byte for byte. For the negative control the direct scanner on a separate README with an added old release tag returned 1. The make target in a disposable copy returned 2. The clean release check passed on its first attempt with no stale string.


```text
export CHECK=51aeaf844d42bd1645eb0da507473af1e8dcfaf8
"$G" scripts/check-release.py --tag v1.30.0 --binary ./runner --build-info ../prep/build-info --commit "$CHECK" --manual MANUAL.md --readme ../prep/stale-README.md
release-check: README contains stale release string 'v1.29.0'
make STRICT=1 RUNNER_COPY_FROM=.build/release-pin release-check PYTHON="$G"
release-check: README contains stale release string 'v1.29.0'
Stale control make exit 2
Clean make exit 0
```

## 5. Metal server soak

The server loaded the SmolLM2 135M Q8_0 file on Metal. The zero delay cancels as soon as the requested phase is visible, matching the successful 1.29.0 protocol. All 100 cycles passed. All 1,679 concurrent requests returned HTTP 200, with zero invalid replies or mismatches.


```text
"$G" scripts/soak-serve.py --runner ./runner --model models/SmolLM2-135M-Instruct-Q8_0.gguf --cycles 100 --cancels 20 --concurrent-seconds 120 --cancel-delay 0 --workdir "$R/soak"
```


```text
cancel 10/20 {'close_prefill': 10, 'close_prefill_landed': 10, 'id_prefill': 10, 'close_decode': 10, 'id_decode': 10, 'id_prefill_too_late': 0, 'id_decode_too_late': 0}
cancel 20/20 {'close_prefill': 20, 'close_prefill_landed': 20, 'id_prefill': 20, 'close_decode': 20, 'id_decode': 20, 'id_prefill_too_late': 0, 'id_decode_too_late': 0}
soak: 0 finding(s) in 146.5 s; device memory measured (phys_footprint); report $R/soak/report.json
```

## 6. Metal tolerance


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

## 7. CPU gold-logits

The complete pinned suite passed with zero failures and zero skips. Requirements commit `d550e5fdc75dd6a13738ceb6943083b7680793c6`.


```text
CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 "$D/gold/bin/pytest" -ra tests/test_gold_logits.py
============================== 25 passed in 9.91s ==============================
```

| Check | Start CET | End CET | Seconds | Exit | Swap start MiB | Max rise MiB | Peak pressure |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| gate1 | 12-27 23:28:34 | 12-28 00:20:13 | 3099.00 | 0 | 765.06 | 0.00 | 1 |
| audit1 | 12-28 00:20:13 | 12-28 00:20:14 | 0.64 | 0 | 765.06 | 0.00 | 1 |
| gate2 | 12-28 00:20:15 | 12-28 00:21:34 | 78.93 | 0 | 765.06 | 0.00 | 1 |
| gate3 | 12-28 00:21:37 | 12-28 00:21:40 | 3.42 | 0 | 765.06 | 0.00 | 1 |
| stale4 | 12-28 00:21:50 | 12-28 00:21:54 | 4.21 | 1 | 765.06 | 0.00 | 1 |
| stale4make | 12-28 00:22:12 | 12-28 00:22:42 | 29.74 | 2 | 765.06 | 0.00 | 1 |
| gate4 | 12-28 00:22:42 | 12-28 00:23:11 | 28.84 | 0 | 765.06 | 0.00 | 1 |
| gate5 | 12-28 00:23:11 | 12-28 00:25:38 | 146.65 | 0 | 765.06 | 0.00 | 1 |
| gate6-mv | 12-28 00:25:42 | 12-28 00:25:43 | 1.16 | 0 | 765.06 | 0.00 | 1 |
| gate6-coop | 12-28 00:25:43 | 12-28 00:25:44 | 0.94 | 0 | 765.06 | 0.00 | 1 |
| gate6-coop-q8 | 12-28 00:25:44 | 12-28 00:25:45 | 0.98 | 0 | 765.06 | 0.00 | 1 |
| gate6-chunk | 12-28 00:25:45 | 12-28 00:25:46 | 0.70 | 0 | 765.06 | 0.00 | 1 |
| gate6-gqa | 12-28 00:25:46 | 12-28 00:25:46 | 0.77 | 0 | 765.06 | 0.00 | 1 |
| gate7 | 12-28 00:25:47 | 12-28 00:25:57 | 10.54 | 0 | 765.06 | 0.00 | 1 |

## 8. Canonical T3 Metal suite

The full strict Metal target passed on its first attempt with zero compiler warnings. The four pytest groups passed 139 cases in total with no skips. The four C skip lines matched entries for darwin:metal.


```text
make STRICT=1 T3=1 test-metal
```


```text
metal shaders: 571 kernels present, 0 skipped (roster read from src/metal.m)
77 passed in 39.14s
.build/ci/metal-kv-grow.xml {"tests": 77, "skipped": 0, "failed": 0}
Metal training products: 7322 forward and 5418 transposed
Qwen4 T3 mixer: CPU tape 204.9343563625589, solo 204.9343563625589, Metal tape 204.93435631878674, |gap| 4.377216100692749e-08
Metal training products: 7784 forward and 5421 transposed
Qwen4 T3 mixer: CPU tape 204.9343563625589, solo 204.9343563625589, Metal tape 204.93435631878674, |gap| 4.377216100692749e-08
Metal training products: 7800 forward and 5421 transposed
Qwen4 T3 mixer: CPU tape 204.9416036605835, solo 204.9416036605835, Metal tape 204.9416032359004, |gap| 4.246830940246582e-07
16 passed in 12.15s
.build/ci/metal-qwen4.xml {"tests": 16, "skipped": 0, "failed": 0}
test-olmo2-h32.gguf, KV q8: gpu-identity: ok (mean|dlogit| 2.37e-07 = 5.66e-08 of mean range, limit 1e-05, worst 1.25e-06)
test-olmo2-h32.gguf, KV k8v4: gpu-identity: ok (mean|dlogit| 2.45e-07 = 5.85e-08 of mean range, limit 1e-05, worst 1.37e-06)
test-olmo2-h32-gqa.gguf, KV q8: gpu-identity: ok (mean|dlogit| 2.3e-07 = 5.15e-08 of mean range, limit 1e-05, worst 1.28e-06)
test-olmo2-h32-gqa.gguf, KV k8v4: gpu-identity: ok (mean|dlogit| 2.46e-07 = 5.46e-08 of mean range, limit 1e-05, worst 1.4e-06)
test-olmo2-h32-gqa.gguf, KV fp4: gpu-identity: ok (mean|dlogit| 2.27e-07 = 5.01e-08 of mean range, limit 1e-05, worst 1.19e-06)
test-olmo2-gqa.gguf, KV fp4: gpu-identity: ok (mean|dlogit| 2.17e-07 = 5.51e-08 of mean range, limit 1e-05, worst 1.04e-06)
40 passed in 7.68s
.build/ci/metal-iquants.xml {"tests": 40, "skipped": 0, "failed": 0}
=== Vision LoRA Metal: 209 passed, 0 failed ===
6 passed in 49.09s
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

### Supplementary compact-cache output

The recipe removes the fixtures and prints the final decode line only. The same generator and options recreated the three fixtures. The 12 supplementary invocations used the same T3 test executable and produced no skips or f16 downgrades. All six n_batch 1 final lines matched the gate byte for byte.


```text
"$G" scripts/make-test-olmo2.py test-olmo2-gqa.gguf --gqa
"$G" scripts/make-test-olmo2.py test-olmo2-h32.gguf --head-dim 32
"$G" scripts/make-test-olmo2.py test-olmo2-h32-gqa.gguf --head-dim 32 --gqa
e9038fa43735ae888cfd408fb200bce7c647076938eec0907afaea177fe6c586  test-olmo2-gqa.gguf
9d9f14a228864169fc573f1ef5c50e6197ecc2634383a16bd937331f405cf959  test-olmo2-h32.gguf
3eca2d375fb12f778c69849e21c1950938e57905962ee8e0636d8b0bf8757c21  test-olmo2-h32-gqa.gguf
e6414fa58d52cc763688e7dd3a37c9d6f0836365f18ad5f88e0551a60f558a55  test-gpu-identity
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

### Restored default


```text
make STRICT=1 runner
```

| Check | Start CET | End CET | Seconds | Exit | Swap start MiB | Max rise MiB | Peak pressure |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| gate8 | 12-28 00:25:57 | 12-28 00:29:40 | 222.72 | 0 | 765.06 | 0.00 | 1 |
| cc-h32-q8-7 | 12-28 00:29:40 | 12-28 00:29:40 | 0.17 | 0 | 765.06 | 0.00 | 1 |
| cc-h32-q8-1 | 12-28 00:29:40 | 12-28 00:29:41 | 0.22 | 0 | 765.06 | 0.00 | 1 |
| cc-h32-k8v4-7 | 12-28 00:29:41 | 12-28 00:29:41 | 0.17 | 0 | 765.06 | 0.00 | 1 |
| cc-h32-k8v4-1 | 12-28 00:29:41 | 12-28 00:29:41 | 0.17 | 0 | 765.06 | 0.00 | 1 |
| cc-h32-gqa-q8-7 | 12-28 00:29:41 | 12-28 00:29:41 | 0.16 | 0 | 765.06 | 0.00 | 1 |
| cc-h32-gqa-q8-1 | 12-28 00:29:41 | 12-28 00:29:41 | 0.23 | 0 | 765.06 | 0.00 | 1 |
| cc-h32-gqa-k8v4-7 | 12-28 00:29:42 | 12-28 00:29:42 | 0.17 | 0 | 765.06 | 0.00 | 1 |
| cc-h32-gqa-k8v4-1 | 12-28 00:29:42 | 12-28 00:29:42 | 0.23 | 0 | 765.06 | 0.00 | 1 |
| cc-h32-gqa-fp4-7 | 12-28 00:29:42 | 12-28 00:29:42 | 0.17 | 0 | 765.06 | 0.00 | 1 |
| cc-h32-gqa-fp4-1 | 12-28 00:29:42 | 12-28 00:29:42 | 0.23 | 0 | 765.06 | 0.00 | 1 |
| cc-gqa-fp4-7 | 12-28 00:29:43 | 12-28 00:29:43 | 0.18 | 0 | 765.06 | 0.00 | 1 |
| cc-gqa-fp4-1 | 12-28 00:29:43 | 12-28 00:29:43 | 0.17 | 0 | 765.06 | 0.00 | 1 |
| restore | 12-28 00:29:43 | 12-28 00:29:43 | 0.23 | 0 | 765.06 | 0.00 | 1 |

## 9. Supplementary Tier 1 Metal smoke checks

All six served on Metal with `RUNNER_GPU_FALLBACK=fail`. The smoke script checked every model part against the roster SHA-256 and every expected fact was present. The original JSON files remain local. The handoff omits the core count and device name and uses the public hardware description in banners. No pin or roster entry was written.

| Model | Status | Tokens | Reply SHA-256 |
| --- | --- | ---: | --- |
| inkling-2-mini-selective-q6_k-expiq3_xxs-mix | match | 438 | a34e40e2dcd0e63e691a2e71318713987ab03799439c1422edfcd97e93ac47eb |
| inkling-2-mini-selective-q6_k-expnvfp4-mix | match | 352 | 20737069d50095a959cb178a3a23a0f8ff9a18c677da9dd849cf6434431709e5 |
| qwen4-35b-a3b-q2_k-bartowski | mismatch | 48 | 6e14354eb14ab927044eff4614739c7e9927987fe5076b88c1425d504078b21d |
| qwen4-35b-a3b-iq3-640k-recovered | mismatch | 48 | 4adabaca0163deaf305d85d4825ca5fd940547b475939bd2d044dd1496ce1f87 |
| nemochonk-nano-95b-a7b-preview-q8_0-mxfp4 | match | 332 | 3310c36c1351c93a5d150e431f8bed8c0aa47c8e768010b097be77cf8a435ad1 |
| muse-glimmer-1.5-30b-ud-q5_k_xl | match | 48 | da37b52d6e9a9f88d32a32bb3868a838a6e8acf7a04936565aa5632d3ba7fd06 |


```text
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row inkling-2-mini-selective-q6_k-expiq3_xxs-mix --model "$T/models/Inkling-2-Mini-selective-q6_k-expiq3_xxs-mix.gguf" --out ../smokes/tier-metal-inkling-2-mini-selective-q6_k-expiq3_xxs-mix.json
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row inkling-2-mini-selective-q6_k-expnvfp4-mix --model "$T/models/inkling2-metal/Inkling-2-Mini-selective-q6_k-expnvfp4-mix.gguf" --out ../smokes/tier-metal-inkling-2-mini-selective-q6_k-expnvfp4-mix.json
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row qwen4-35b-a3b-q2_k-bartowski --model "$T/models/metal-admission/qwen4-35b-a3b-q2_k-bartowski/Qwen4-35B-A3B-Q2_K.gguf" --out ../smokes/tier-metal-qwen4-35b-a3b-q2_k-bartowski.json
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row qwen4-35b-a3b-iq3-640k-recovered --model "$T/models/decouple/Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00001-of-00002.gguf" --model "$T/models/decouple/Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00002-of-00002.gguf" --out ../smokes/tier-metal-qwen4-35b-a3b-iq3-640k-recovered.json
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row nemochonk-nano-95b-a7b-preview-q8_0-mxfp4 --model "$T/models/decouple/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf" --out ../smokes/tier-metal-nemochonk-nano-95b-a7b-preview-q8_0-mxfp4.json
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row muse-glimmer-1.5-30b-ud-q5_k_xl --model "$T/models/decouple/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf" --out ../smokes/tier-metal-muse-glimmer-1.5-30b-ud-q5_k_xl.json
```

| Check | Start CET | End CET | Seconds | Exit | Swap start MiB | Max rise MiB | Peak pressure |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| tier-inkling-2-mini-selective-q6_k-expiq3_xxs-mix | 12-28 00:29:47 | 12-28 00:30:01 | 13.49 | 0 | 765.06 | 0.00 | 1 |
| tier-inkling-2-mini-selective-q6_k-expnvfp4-mix | 12-28 00:30:01 | 12-28 00:30:14 | 12.56 | 0 | 765.06 | 0.00 | 1 |
| tier-qwen4-35b-a3b-q2_k-bartowski | 12-28 00:30:14 | 12-28 00:30:24 | 10.80 | 1 | 765.06 | 0.00 | 1 |
| tier-qwen4-35b-a3b-iq3-640k-recovered | 12-28 00:30:24 | 12-28 00:30:39 | 14.69 | 1 | 765.06 | 0.00 | 1 |
| tier-nemochonk-nano-95b-a7b-preview-q8_0-mxfp4 | 12-28 00:30:39 | 12-28 00:31:12 | 33.13 | 0 | 765.06 | 0.00 | 1 |
| tier-muse-glimmer-1.5-30b-ud-q5_k_xl | 12-28 00:31:12 | 12-28 00:31:24 | 12.07 | 0 | 765.06 | 0.00 | 1 |

### Qwen4 comparison and isolated pin review

The other four rows matched their original pins. Both Qwen4 comparisons exited 1 with the expected fact present. Each test used a fresh server. Each 48-token answer was reproduced by a second ordinary request and a separate request with `logprobs=true` and `top_logprobs=5`. The requests otherwise used the manifest settings. The 1.29.0 runner reproduced both old pins. A clean intermediate runner at `4500ebcd1154520fa46e844ffba89051552aab29` already reproduced both new answers.

| Model | First differing index (zero-based) | 1.29.0 winner vs runner-up | Margin | 1.30.0 winner vs runner-up | Margin |
| --- | ---: | --- | ---: | --- | ---: |
| Q2_K | 13 | ` it` vs ` with` | 0.869777675 | ` with` vs ` it` | 0.749633786 |
| v9A | 4 | ` the` vs ` The` | 0.241365433 | ` The` vs ` the` | 1.417331698 |

The selected log probabilities differed from the first position. The cache invalidation from `6eecba0d` explains both changes. A strict scratch build of `ebdf759a4cd2d9050d2560460e30aa0cf3d05209` with only `g->xh_src = nil;` after replacement of the scale buffer in `metal_ensure_xsc` reproduced both new 48-token replies byte for byte. The stale source pointer previously allowed a cache hit after the scale buffer had been replaced. The invalidation makes the encoder repack the input and its column scales.

The one-line control and the three scale-buffer hunks together gave identical top-five records at 48/48 positions for each model. Against the 1.30.0 pin the one-line control had the same text and maximum selected log probability differences of 0.000076294 for Q2_K and 0.000041970 for v9A. These measurements establish output agreement on the two requests only.

- `old` executable SHA-256 `fb743fb0c444aa0bf8743830c529e7bc6219823da3d6f7d28f4a2ef25d1966af`
- `frontier` executable SHA-256 `37d0ad8ea82c71e0bd0195f8c177b30525c9015a4b3e1866616633a699866a43`
- `inval` executable SHA-256 `41922158682981d85ba945fd7bbd72470cefb72c25dfc4182e63e68f1b9c8292`
- `xsc` executable SHA-256 `0db33dec4cf4553ad0d3e3f8259cb1beb759d9cb389a084d91ad36ad5245a84d`
- `new` executable SHA-256 `78d4aa714686e9cff47d836902d722eb8dc8c88b7554e1e66eb0e4766a78f3fd`

Fresh pin checks ran in a separate disposable copy of the release pin. The first Q2_K pin attempt refused to write because the command omitted the build flags. The retry supplied the exact flags from the main.c compiler line. Both new Metal pins matched the original 1.30.0 smoke replies byte for byte. The subsequent standard comparisons returned 0 and found the expected fact. No release gate needed a retry.


```text
"$G" scripts/tier-smoke.py --retire --row qwen4-35b-a3b-q2_k-bartowski --backend metal --device-class macos-arm64-metal
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row qwen4-35b-a3b-q2_k-bartowski --model "$T/models/metal-admission/qwen4-35b-a3b-q2_k-bartowski/Qwen4-35B-A3B-Q2_K.gguf" --pin --out ../newsmokes/pin-qwen4-35b-a3b-q2_k-bartowski.json
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row qwen4-35b-a3b-q2_k-bartowski --model "$T/models/metal-admission/qwen4-35b-a3b-q2_k-bartowski/Qwen4-35B-A3B-Q2_K.gguf" --build-flags='-Werror -Wshadow -O3 -ffast-math -std=gnu11 -Wall -Wextra -Wno-unused-parameter -mcpu=apple-m1 -O3 -ffast-math -std=gnu11 -mcpu=apple-m1 -Werror=nan-infinity-disabled -Werror=unknown-attributes -DRUNNER_GPU_METAL' --pin --out ../newsmokes/pin-qwen4-35b-a3b-q2_k-bartowski.json
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row qwen4-35b-a3b-q2_k-bartowski --model "$T/models/metal-admission/qwen4-35b-a3b-q2_k-bartowski/Qwen4-35B-A3B-Q2_K.gguf" --build-flags='-Werror -Wshadow -O3 -ffast-math -std=gnu11 -Wall -Wextra -Wno-unused-parameter -mcpu=apple-m1 -O3 -ffast-math -std=gnu11 -mcpu=apple-m1 -Werror=nan-infinity-disabled -Werror=unknown-attributes -DRUNNER_GPU_METAL' --out ../newsmokes/tier-metal-qwen4-35b-a3b-q2_k-bartowski.json
"$G" scripts/tier-smoke.py --retire --row qwen4-35b-a3b-iq3-640k-recovered --backend metal --device-class macos-arm64-metal
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row qwen4-35b-a3b-iq3-640k-recovered --model "$T/models/decouple/Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00001-of-00002.gguf" --model "$T/models/decouple/Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00002-of-00002.gguf" --build-flags='-Werror -Wshadow -O3 -ffast-math -std=gnu11 -Wall -Wextra -Wno-unused-parameter -mcpu=apple-m1 -O3 -ffast-math -std=gnu11 -mcpu=apple-m1 -Werror=nan-infinity-disabled -Werror=unknown-attributes -DRUNNER_GPU_METAL' --pin --out ../newsmokes/pin-qwen4-35b-a3b-iq3-640k-recovered.json
"$G" scripts/tier-smoke.py --runner ./runner --backend metal --row qwen4-35b-a3b-iq3-640k-recovered --model "$T/models/decouple/Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00001-of-00002.gguf" --model "$T/models/decouple/Qwen4-35B-A3B-IQ3-640K-recovered-v9A-00002-of-00002.gguf" --build-flags='-Werror -Wshadow -O3 -ffast-math -std=gnu11 -Wall -Wextra -Wno-unused-parameter -mcpu=apple-m1 -O3 -ffast-math -std=gnu11 -mcpu=apple-m1 -Werror=nan-infinity-disabled -Werror=unknown-attributes -DRUNNER_GPU_METAL' --out ../newsmokes/tier-metal-qwen4-35b-a3b-iq3-640k-recovered.json
```


```text
retired qwen4-35b-a3b-q2_k-bartowski macos-arm64-metal/metal and its metal cell (1.29.0 on 2026-12-25)
qwen4-35b-a3b-q2_k-bartowski macos-arm64-metal/metal: not pinned: no build flags recorded (verify with BUILD-INFO.txt + SHA256SUMS via --build-info PATH, or pass --build-flags FLAGS for a local build), so the pin would not identify the binary that produced its bytes
pinned   qwen4-35b-a3b-q2_k-bartowski macos-arm64-metal metal (1.84 s, fact found)
match    qwen4-35b-a3b-q2_k-bartowski macos-arm64-metal metal (6.4 s, fact found)
retired qwen4-35b-a3b-iq3-640k-recovered macos-arm64-metal/metal and its metal cell (1.29.0 on 2026-12-25)
pinned   qwen4-35b-a3b-iq3-640k-recovered macos-arm64-metal metal (1.88 s, fact found)
match    qwen4-35b-a3b-iq3-640k-recovered macos-arm64-metal metal (1.81 s, fact found)
```

| Check | Start CET | End CET | Seconds | Exit | Swap start MiB | Max rise MiB | Peak pressure |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| retire-q2_k | 12-28 00:34:00 | 12-28 00:34:00 | 0.28 | 0 | 765.06 | 0.00 | 1 |
| pin-q2_k | 12-28 00:34:00 | 12-28 00:34:14 | 14.06 | 1 | 765.06 | 0.00 | 1 |
| pin-flags-q2_k | 12-28 00:34:45 | 12-28 00:34:55 | 10.46 | 0 | 765.06 | 0.00 | 1 |
| compare-q2_k | 12-28 00:34:56 | 12-28 00:35:11 | 15.34 | 0 | 765.06 | 0.00 | 1 |
| retire-640k | 12-28 00:35:11 | 12-28 00:35:11 | 0.11 | 0 | 765.06 | 0.00 | 1 |
| pin-flags-640k | 12-28 00:35:11 | 12-28 00:35:25 | 14.31 | 0 | 765.06 | 0.00 | 1 |
| compare-640k | 12-28 00:35:25 | 12-28 00:35:39 | 13.90 | 0 | 765.06 | 0.00 | 1 |

The diagnostic probes and their build checks ran separately. Each name identifies the executable and the quantization. The suffix top means a separate top-five request. The suffix plain means the ordinary request.

| Check | Start CET | End CET | Seconds | Exit | Swap start MiB | Max rise MiB | Peak pressure |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| probe-old-q2_k-orig-plain | 12-28 00:31:49 | 12-28 00:31:55 | 5.98 | 0 | 765.06 | 0.00 | 1 |
| probe-old-q2_k-orig-top | 12-28 00:31:55 | 12-28 00:32:00 | 4.86 | 0 | 765.06 | 0.00 | 1 |
| probe-new-q2_k-orig-plain | 12-28 00:32:00 | 12-28 00:32:02 | 2.04 | 0 | 765.06 | 0.00 | 1 |
| probe-new-q2_k-orig-top | 12-28 00:32:02 | 12-28 00:32:07 | 5.67 | 0 | 765.06 | 0.00 | 1 |
| probe-frontier-q2_k-orig-plain | 12-28 00:32:07 | 12-28 00:32:09 | 2.00 | 0 | 765.06 | 0.00 | 1 |
| probe-old-640k-orig-plain | 12-28 00:32:10 | 12-28 00:32:13 | 3.22 | 0 | 765.06 | 0.00 | 1 |
| probe-old-640k-orig-top | 12-28 00:32:13 | 12-28 00:32:15 | 2.02 | 0 | 765.06 | 0.00 | 1 |
| probe-new-640k-orig-plain | 12-28 00:32:15 | 12-28 00:32:17 | 2.60 | 0 | 765.06 | 0.00 | 1 |
| probe-new-640k-orig-top | 12-28 00:32:17 | 12-28 00:32:24 | 6.70 | 0 | 765.06 | 0.00 | 1 |
| probe-frontier-640k-orig-plain | 12-28 00:32:24 | 12-28 00:32:30 | 6.27 | 0 | 765.06 | 0.00 | 1 |
| build-xsc | 12-28 00:32:56 | 12-28 00:33:20 | 24.19 | 0 | 765.06 | 0.00 | 1 |
| probe-xsc-q2_k-orig-top | 12-28 00:33:20 | 12-28 00:33:23 | 2.98 | 0 | 765.06 | 0.00 | 1 |
| probe-xsc-640k-orig-top | 12-28 00:33:23 | 12-28 00:33:25 | 1.96 | 0 | 765.06 | 0.00 | 1 |
| build-inval | 12-28 00:33:30 | 12-28 00:33:32 | 2.25 | 0 | 765.06 | 0.00 | 1 |
| probe-inval-q2_k-orig-top | 12-28 00:33:32 | 12-28 00:33:35 | 3.05 | 0 | 765.06 | 0.00 | 1 |
| probe-inval-640k-orig-top | 12-28 00:33:35 | 12-28 00:33:39 | 3.90 | 0 | 765.06 | 0.00 | 1 |

## Final checkout status

Both the engine and release-check checkouts retained only the untracked Gemma report. The negative control used its own disposable checkout. No tracked changes or commits were made to the pin or the evidence head.

## Log checksums

The original logs and 15-second memory samples are retained locally.


```text
35e4e8a3a4ebf9201b5a2980e61cdc50a229a2ed24a07c7824c336eee3700a96  debug.log
b33f394c0631afeb1d05011c425076ebac31a157bd47a7fc113dab83a4c7cb51  t3.log
706886e80239963d7ada07afe7008c6d22eb4e000b790addd0a935badb001bf9  default.log
beb2dd3543f12b70898604ece9f219422f49e2648b8d039b2fc02af05d6a19b4  gate1.log
09c799009798590627d915312b7f2b4e1a062422fbd442618c1ef68b122c2077  audit1.log
ed80bd6c3a13972ba006bee141382f6b606a7bca8b774b74e557d22ee99ac7fc  gate2.log
fb66d363c4530e4c909540146ac648714830c62ea4541b1f531459ceaad9c282  gate3.log
b683ae33512cb75be143620bacc7c102e9ec2936c04d0195daccfc3c7088618f  stale4.log
972e80751536c7d583ddd9f199051cea725a1e3e9c6e92b62af4134e992ff6f3  stale4make.log
87ff5a0b389e475e39134be88853770c8b76ae6a14f6c5de767b8a7ae41289e8  gate4.log
423813c8452d5b619df2cbf73a565ddccdfd8f82bb1b6a476d5453857c09ddbd  gate5.log
5d534ae9bc6d769339b3d5919818cd2dd72c67f3afa7d2b38b82c999cad910cd  gate6-mv.log
657b6aec73bc6efcb3f026b66fe925ff8a1b12a7c8670fa87a8e3eaa45a0e5af  gate6-coop.log
ee32d99fac7a79f673b5f37296d0e5703b1ef2d7e90d98f101ddb0542409e416  gate6-coop-q8.log
d394e0cf3804746227d1a60aa9098d655ad6a2be5ff2e6dc6f7261f7bff67e4a  gate6-chunk.log
4777bda1152ee3b312754a014c2e509fac59054dd119763bb6701d75cef9c29c  gate6-gqa.log
e2e61df63f32a1946c624b7c03ba79924fa2c9ec57490204571248f8724be49e  gate7.log
65ba7ec34cacbbe3f6ea6e36014f78eeb41e405fad6f555d255b1c5e3d505262  gate8.log
ecd68801d1d8cda2f469446b43a38d35929011b4df4f23f01691d9b0c6bc6b18  cc-h32-q8-7.log
4c3c9a230f51a4ac3680ba9e0d50efd2388c71ce3f8320f390fcd51ef74ae902  cc-h32-q8-1.log
39dee652b19a3113e82c16f5907a23de52e0b8319edb92b865a447d426fc91db  cc-h32-k8v4-7.log
e5c13544ece6ca4797a659fc5011012a16183b7d7822f2b39d6ba0b6f30110bc  cc-h32-k8v4-1.log
76c4491b11c7eff9d309eb1f3b948f8cc2a5230375c417d5b11b6dbce2528b6e  cc-h32-gqa-q8-7.log
2987aa2407837b35774647633590d271870935a4c81620ebf7b304ef16c341b1  cc-h32-gqa-q8-1.log
27225fbd5ec9ffd68afb817216e609c8e45aba54b3d62e54dd1b5a3ef0650c67  cc-h32-gqa-k8v4-7.log
e7889bbe2a9579e40d33952e29e9f32b55853e290e905895bc888b791ebca9b4  cc-h32-gqa-k8v4-1.log
73628e81e85e4a73ed73c9077f3340f3e35476a8fc16db0a3c0c6339ff0dceaf  cc-h32-gqa-fp4-7.log
d88b7be25212f8d2a0aecf94c4daf2e1da008efd79148f30e788505a1efee54f  cc-h32-gqa-fp4-1.log
30f9daf200d4d7d47eeb114545633f5f0fb704bb479c6db2529058b00ad26341  cc-gqa-fp4-7.log
d5679b8ae8b657a51e5e165629f93f8f3f14282a1dd7190c95e66590024f60f2  cc-gqa-fp4-1.log
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  restore.log
985a78a4e95ab5a4ea62688f773927260d9a7a2dda33f01555e3d0c76a8201fc  tier-inkling-2-mini-selective-q6_k-expiq3_xxs-mix.log
4334e84d6d5929ee79599417ccac091645fc4f15c24cfe550f4970ce82949859  tier-inkling-2-mini-selective-q6_k-expnvfp4-mix.log
cde0aaf0792f3acbc46db6df0115f27caf68b488a3b288a6b35132bfd23d157b  tier-qwen4-35b-a3b-q2_k-bartowski.log
9e3d97b9a120106bc6e80770b1dc65e251602c04096c39a664245c9e8c38f782  tier-qwen4-35b-a3b-iq3-640k-recovered.log
1330acff050091c9e43b0d046eb32723e34e6b5c894a15dfb83a83b893e03454  tier-nemochonk-nano-95b-a7b-preview-q8_0-mxfp4.log
cc8d50e150b20070a68cea32695ab33c029fc09914ac089a37cd345598dd46a3  tier-muse-glimmer-1.5-30b-ud-q5_k_xl.log
9814913c1d7273457a10d601bac93c05f69720cf636477eba0dfc10b0747c98c  probe-old-q2_k-orig-plain.log
52e0afdd4dad510dcdbb790954667d4ff4f09b5125920b689e1a2bf25585d3a4  probe-old-q2_k-orig-top.log
608d619c8bd28b0b8cd22d635d86bd78caeb7174e7b8c3a64d54fee0e21c52e4  probe-new-q2_k-orig-plain.log
475c20bbc5a94909d47407cf8414ae0b2b5f293f1a274183a30307a67bf5a020  probe-new-q2_k-orig-top.log
2d5107508f0fc9afc55f862cd482c7d0f98ce57604a7f7019cc254ead571563e  probe-frontier-q2_k-orig-plain.log
3d1591ef41d7af7dfca5f555bc5198c9d5922d53b2c52b8cec4dff0ea8445244  probe-old-640k-orig-plain.log
781f55eb18ac8147cb7a8845efc32ad72d27fe461cf25c6b049408274b4f1470  probe-old-640k-orig-top.log
0e01398e363494018a5e1c4b2db621afd68797eea9cd7634a2e1b7c378810666  probe-new-640k-orig-plain.log
b17027d24b26e57a3cc14e6136bd89864ee8c6fe0cd3d78e32df706ec0014ecf  probe-new-640k-orig-top.log
947d333be8dff0dacaa423f3faf345efe750919402c91651bb702df5dbad6cdb  probe-frontier-640k-orig-plain.log
41752d3aa4847326a2329be2083adb3dbb6253181ba8b246aa18debf812445f4  build-xsc.log
ddd8e253def6adff21c03f007ec3e862eb73df01e6a9d760edd957880c7d1fc4  probe-xsc-q2_k-orig-top.log
163b2d6ef46ddad2b12e247513effe4f0a129c80b8be1df11f823aab9958cffa  probe-xsc-640k-orig-top.log
dee086af243714a761cf4036f04a46931f8f3ead6c826a1a1dd475fc1a69eed7  build-inval.log
fd88ba73e66f5fbefb85cbbb6100325a0a4db79e2cfbbcd476bcecc459b047dc  probe-inval-q2_k-orig-top.log
5b9c45e235ab8b921733d85252895be1adfa34e5eae0141c92392d417d8d4cdc  probe-inval-640k-orig-top.log
d4c4b5829b119a3d2c7bce41af4af5e879d9139b74592e6a1320c63004712a23  retire-q2_k.log
470c08a3ed8b034a68b9c168423bc0359433b89109a92ecd9ccf8323d5216243  pin-q2_k.log
aa85c7b5289091e3662b385e03fade8fa02c8dc1f871ef6ccfaf7a012dba8a0e  pin-flags-q2_k.log
af954e028c1e06d897c59f18934b8683f09467b48bf18828d6b154407bf0592d  compare-q2_k.log
442ebf85856ff284e59cb4c2eaad0fe4947b127834efbe0dfe18d02cdcd93b74  retire-640k.log
8644d7272039a5ea59d1abc4d60ed5ed9b7abf6e35bcd361ac4829ed25ab6539  pin-flags-640k.log
db9d83bf98c69ba6faf0734f4a25ee6ec474f159e3eb3614f539ca8ccc684e70  compare-640k.log
```
