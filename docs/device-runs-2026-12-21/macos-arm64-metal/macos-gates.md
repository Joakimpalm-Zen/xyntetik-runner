# Runner 1.27.0 macOS gate record

**All eight macOS gates passed.** The first T3 run stopped at the Qwen4 loss comparison. Step 8 passed on the same engine after a test-only update.

**Apple M5, 128 GB, macOS 27.0.1, arm64 Metal. Times are CET on 2026-12-21.**

The tools checkout for steps 1 and 4 is `f21bcadafdad48d59f3fdb00f2c5048dd888e0c0`. The engine pin for all steps is `684915dbf8af341ed932db6b69bca011c67ec367`. Step 8 used the engine checkout first and then tools `9a32dbb9ffdcb2d0485c7c96a69291d5604e47e9`. Both tools commits match the engine pin under src/ and in the Makefile.

The original gate record has SHA-256 `b690015bba46758600d6d40e9068e577051715b8bc6427fce740a681c3a7484e`. This copy removes local routing details and adds comparisons with the previous release.

## Fresh checkout and identity

The diff from the engine pin contains no changes to src/ or Makefile. Relative to the previous tools commit 9f2a5993, the only helper change surrounds its implementation with an Apple compile guard. The seven added skip entries target Linux or Windows CUDA. See logs/diffstat.txt, logs/previous-diffstat.txt and logs/helper.diff.

The top-level runner and .build/release-pin were copied from the saved strict engine build. The provenance endpoint returned the engine commit with dirty=false before and after the checks. The debug executable was copied afresh and was 11.099858908 seconds newer than the newest of the 188 source files. The T3 executable's digest and version matched the pinned build. Both cached SmolLM2 files were hard-linked into a real models directory and verified against the checklist.

| File | SHA-256 |
| --- | --- |
| runner and .build/release-pin | 748220ab5cb64a296609e95122f34ff59426318917dadea473911ffd4e1cf172 |
| runner-debug | fedf1744b4bc8c53a556b58b3b400400b65392561645594203c787ac91d99041 |
| T3 runner | ce618381f538a535ce902816009de3a2c546a76374faf28d9f30aeb68daffc9d |
| tests/footprint_macos.c | 6d367a04383628fecba42a0f5d9c9afb7a6873908f88729a3e1b83f8f0a714a1 |
| test.gguf | a642d28cfdce219d9f005d366cd41fa88d5e3c616c8212d66889522207910f36 |

## Focused tests

Each file ran once using Python 3.12.16 and pytest 9.1.1 with the release gate unset. The command for each was `python -m pytest -p no:cacheprovider -vv -ra --basetemp <dedicated-directory> --junitxml <report.xml> tests/<file>.py`.

| Module | Passed | Failed | Skipped | Exit | Pytest | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| test_phys_footprint | 1 | 0 | 0 | 0 | 1.78 s | 2.209 s |
| test_check_portability | 25 | 0 | 0 | 0 | 5.73 s | 5.848 s |

Both the Metal server and the CPU-only control generated four tokens. Only the Metal server logged the Metal backend. The whole-tree portability check passed. The checkout remained clean, and binary and helper hashes were unchanged. Logs and JUnit reports are in logs/ under the module names.

## Release environment

Release dependencies used private directories. In the commands below, R means macos-684915db, U means macos-tools-f21bcada, D means macos-deps-127. W means macos-tools-9a32dbb9. N means W/negative, a disposable source archive. Raw logs remain outside the repository. Each watch file records swap and pressure every 15 seconds and at completion. Local XML contains machine metadata and stays private. Paths below use these directory variables.

Apple clang 21.0.0 (clang-2100.3.34.2). The pin tree built the three executables in order. All returned 0.

```text
2026-12-21T11:34:23.525851+01:00 debug START ['make', 'STRICT=1', 'debug']
2026-12-21T11:34:35.151845+01:00 debug rc=0 startMiB=1361.44 peakRiseMiB=0.00 warnings=0 seconds=11.6
2026-12-21T11:34:35.180302+01:00 t3 START ['make', 'STRICT=1', 'T3=1', 'runner']
2026-12-21T11:34:56.036821+01:00 t3 rc=0 startMiB=1361.44 peakRiseMiB=0.00 warnings=0 seconds=20.9
2026-12-21T11:34:56.066251+01:00 default START ['make', 'STRICT=1', 'runner']
2026-12-21T11:35:17.633010+01:00 default rc=0 startMiB=1361.44 peakRiseMiB=0.00 warnings=0 seconds=21.6
```
The build endpoint returned the following before and after the full test suite.

```text
{"arch": "arm64", "binary_sha256": "748220ab5cb64a296609e95122f34ff59426318917dadea473911ffd4e1cf172", "commit": "684915dbf8af341ed932db6b69bca011c67ec367", "compiler": "Apple LLVM 21.0.0 (clang-2100.3.34.2)", "dirty": false, "os": "macos"}
```

Before the checks, disk free was 894 GiB and CPU idle was 94.1%. GPU utilization settled to 0%. Python 3.14.11 reported Unicode 16.0.0. The Python archive of 24,283,713 bytes matched the publisher release and SHA256SUMS. The private Node archive matched nodejs.org SHASUMS256.txt. The model files matched the checklist. The two SmolLM2 files were cached. The pin runner fetched Gemma with --pull google/gemma-4-E4B-it-qat-q4_0-gguf:q4_0 --json. Each file was hard-linked under a real models directory.

```text
1484d8e95022ead98930a7adb668a33f318c23e99ac148b416d8b9c31f37fcd9  cpython-3.14.11+20261215-aarch64-apple-darwin-install_only.tar.gz
3c50870c74752340f1413be9b5005f1b1d71dbbe8e1a890a9425568614a75b5b  node-v22.24.0-darwin-arm64.tar.gz
5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83  models/SmolLM2-135M-Instruct-Q8_0.gguf
c8182ac657e26aa2d7d2ab93fad4f38c7c28c5436e9c69cfdf8dbe1a902ef2c0  models/SmolLM2-360M-Instruct-IQ3_XS.gguf
676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee  models/gemma-4-E4B_q4_0-it.gguf
```

The gold venv used tests/compatibility/gold-logits-requirements.txt at d550e5fdc75dd6a13738ceb6943083b7680793c6 with pytest 9.1.1. Its freeze constrained the addition of cryptography, model-signing, pyOpenSSL and certifi. OpenSSL 3.6.2 was first on PATH for the checks. The SDKs were added for this run. The separate SDK venv has pytest 9.1.1, openai 3.74.1 and anthropic 2.23.0. Both pip checks passed. Private Node 22.24.0 and npm 10.9.9 installed ai 7.0.48, @ai-sdk/openai 3.0.0 and zod 4.1.8 using npm install --ignore-scripts --prefix tests/aisdk. No package lock was written. Dependency manifests and install logs are under D/logs. The focused Python 3.14 preflight passed all seven tests with zero skips, exit 0 in 18.28 seconds.

## 1. Strict suite and C scan

PY is $D/gold/bin/python. XR_T3_TEST_BIN is $R/tree/.build/release-runner-t3. ROOT_PYTEST_TIMEOUT=7200 was set for the full suite. The scanner and list came from the f21bcada tools checkout. Swap started at 1149.12 MiB, peak rise 0.00 MiB, no level 2 or critical readings. Make and the scan both exited 0. The earlier preliminary run at fe70972f used a different environment and does not count. All listed skip counts below describe their own run and can overlap. The release plugin counts passing call reports. Pytest also prints a separate subtest tally. The identity self-test's nonfinite and disagreement failures were expected controls.

```text
release gate on darwin:metal (a release platform): 1 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 7 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 77 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 12 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 40 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 26 passed, 3 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 18 passed, 4 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 45 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 70 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
============================== 56 passed in 2.58s ==============================
release gate on darwin:metal (a release platform): 5301 passed, 248 skipped-listed, 0 skipped-unlisted (failures)
5260 passed, 248 skipped, 44 subtests passed in 2059.16s (0:34:19)
root-pytest: 2060.93s, exit 0, timeout=False
release gate (C) on darwin:metal (a release platform): 50 skip line(s), 50 listed, 0 unlisted
release gate: 1031 list entries, 0 problem(s)
```

## 2. SDK conformance

The optional OpenAI, Anthropic and AI SDK dependencies were installed in isolated directories for this run.

Exit 0. All 576 passed with zero failures or skips. One DeprecationWarning came from the legacy OpenAI completions call in test_openai_sdk.py.

## 3. Gemma CPU compatibility

Exit 0. One model, one file verified, load and chat both passed. Zero failures or skips. The 1,896-byte JSON contains the relative loaded models path. The tools checkout received the identical file for step 4.

```text
265a844f3a3d5bda463f304a15ebf7904104f3415659c978218bd1ae7694791a  docs/compat-reports/1.27.0-2026-12-21-macos-gemma-4-e4b-qat.json
```

## 4. Release check

The separate negative control supplied the unmodified README from 35d64fae to check-release.py. The script rejected the stale version with exit 1, its documented-in-code failure return. The direct Python control was outside make, so it did not produce make’s exit 2. The actual make release-check on f21bcada exited 0 with empty output and no stale strings. The control was separate from the passing gate.

```text
release-check: README does not identify the 1.27.0 banner
release-check: README's Published release line does not name 1.27.0
release-check: README contains stale release string '1.26.0'
make release-check rc=0
```

## 5. Metal server soak

The [1.26.0 soak](../../device-runs-2026-12-18/macos-arm64-metal/macos-gates.md) used SmolLM2 1.7B Q4_K_M. This run used SmolLM2 135M Q8_0. The throughput and memory figures are not directly comparable.

The pin checkout used the verified SmolLM2-135M-Instruct-Q8_0.gguf. The server announced Metal. There was no fallback in the log. The 100 identity cycles, cancellation checks, context boundary checks and 120-second concurrency run passed, exit 0. No skips. The 1,553 concurrent replies all returned 200 with zero mismatches or invalid responses. The raw report stays local because its argument list contains the absolute work directory.

```text
cancel 10/20 {'close_prefill': 10, 'close_prefill_landed': 10, 'id_prefill': 10, 'close_decode': 10, 'id_decode': 10, 'id_prefill_too_late': 0, 'id_decode_too_late': 0}
cancel 20/20 {'close_prefill': 20, 'close_prefill_landed': 20, 'id_prefill': 20, 'close_decode': 20, 'id_decode': 20, 'id_prefill_too_late': 0, 'id_decode_too_late': 0}
soak: 0 finding(s) in 149.0 s; device memory measured (phys_footprint); report $U/soak/report.json
```

## 6. Metal tolerance

The pin checkout built the two default tolerance executables with STRICT=1 and verified the SmolLM2-135M file digest. All five commands passed with zero skips, no twin refusals and no top-1 differences across 64 positions per arm.

### mv

```text
twin refusals       : 0 (load probes; 0 off Metal; expected 0)
  max|dlogit|         : 0.00512218, not bit-identical to scalar
  absolute bound      : 0.608 = clean max 0.00608 x 100 (limit)
mv-tol: ok
```

### coop

```text
max|dlogit|         : 0.00592828, not bit-identical to scalar
  absolute bound      : 0.798 = clean max 0.00798 x 100 (limit)
attn-tol: ok
```

### coop-q8

The maximum absolute logit gap rose from 0.150784 on Apple M1 in 1.26.0 to 0.201595 on Apple M5. Hardware and software both changed. The bound stayed at 1.48 and all 64 top choices matched.

```text
max|dlogit|         : 0.201595, not bit-identical to scalar
  absolute bound      : 1.48 = clean max 0.148 x 10 (limit)
attn-tol: ok
```

### chunk

```text
max|dlogit|         : 0.00566101, not bit-identical to scalar
  absolute bound      : 0.406 = clean max 0.00406 x 100 (limit)
attn-tol: ok
```

### gqa

```text
max|dlogit|         : 0.00566101, not bit-identical to scalar
  absolute bound      : 0.406 = clean max 0.00406 x 100 (limit)
attn-tol: ok
```

## 7. CPU gold-logits

The pinned environment at requirements commit d550e5fdc75dd6a13738ceb6943083b7680793c6 ran offline with CUDA hidden. Exit 0, no failures or skips.

```text
============================= 25 passed in 16.12s ==============================
```


### Commands and measurements for steps 1–7

The commands use directory abbreviations defined above. GATE_PATH includes OpenSSL 3 and the gold venv. The before/after labels refer to the full binary digests in the table. All measured gates, repetitions and controls had zero peak swap rise and pressure level 1 at every reading. The 15-second guard also sampled at start and finish. Stop conditions were a rise greater than 1,536 MiB or pressure level 4. No compiler warnings were found in the strict builds. There was one SDK deprecation warning in step 2.

```text
Start–end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
13:27:24.129–14:16:03.719 | 2919.6 | 0 | default/default | 1149.12 | $U/tree  bash -c 'set -o pipefail; RUNNER_RELEASE_GATE=1 make STRICT=1 RUNNER_COPY_FROM=.build/release-pin ROOT_PYTEST_TIMEOUT=7200 PYTHON="$PY" test 2>&1 | tee "$U/gates-macos.log"; result=$?; echo "make exit status: $result"; exit "$result"'
14:16:03.770–14:16:04.413 | 0.7 | 0 | default/default | 1141.12 | $U/tree  $D/gold/bin/python scripts/release_gate_skips.py --runner $U/tree/runner --c-log $U/gates-macos.log
14:16:27.213–14:17:43.319 | 76.1 | 0 | default/default | 1141.12 | $R/tree  env PATH=$D/node/bin:$D/sdk/bin:$GATE_PATH npm_config_prefix=$D/npm-prefix npm_config_cache=$D/npm-cache npm_config_update_notifier=false RUNNER_EXE=$R/tree/runner PYTHON=$D/sdk/bin/python scripts/conformance.sh
14:17:50.388–14:17:53.740 | 3.4 | 0 | default/default | 1141.12 | $R/tree  $D/gold/bin/python scripts/compat_matrix.py --runner ./runner --models-root . --gpu off --execute-checks --verify-files --model gemma-4-e4b-it-qat-q4_0 --out docs/compat-reports/1.27.0-2026-12-21-macos-gemma-4-e4b-qat.json
14:18:32.055–14:18:35.790 | 3.7 | 1 | default/default | 1141.12 | $U/tree  $D/gold/bin/python scripts/check-release.py --readme $U/previous-readme.md --manual MANUAL.md --tag v1.27.0 --binary ./runner --build-info $U/scan-build-info --commit f21bcadafdad48d59f3fdb00f2c5048dd888e0c0
14:18:43.718–14:18:47.403 | 3.7 | 0 | default/default | 1141.12 | $U/tree  make STRICT=1 RUNNER_COPY_FROM=.build/release-pin release-check PYTHON=$D/gold/bin/python
14:18:56.124–14:21:25.281 | 149.2 | 0 | default/default | 1141.12 | $R/tree  $D/gold/bin/python scripts/soak-serve.py --runner ./runner --model models/SmolLM2-135M-Instruct-Q8_0.gguf --cycles 100 --cancels 20 --concurrent-seconds 120 --workdir $U/soak
14:21:38.267–14:21:39.994 | 1.7 | 0 | default/default | 1141.12 | $R/tree  make STRICT=1 test-mv-tol test-attn-tol
14:21:40.039–14:21:40.373 | 0.3 | 0 | default/default | 1141.12 | $R/tree  shasum -a 256 models/SmolLM2-135M-Instruct-Q8_0.gguf
14:21:40.422–14:21:41.763 | 1.4 | 0 | default/default | 1141.12 | $R/tree  ./test-mv-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --kernel k_mvf_q8_0 --require-abs
14:21:41.805–14:21:43.016 | 1.2 | 0 | default/default | 1141.12 | $R/tree  ./test-attn-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --arm coop --require-abs
14:21:43.057–14:21:43.986 | 0.9 | 0 | default/default | 1141.12 | $R/tree  ./test-attn-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --arm coop q8 --require-abs
14:21:44.028–14:21:44.714 | 0.7 | 0 | default/default | 1141.12 | $R/tree  ./test-attn-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --arm chunk --require-abs
14:21:44.757–14:21:45.475 | 0.7 | 0 | default/default | 1141.12 | $R/tree  ./test-attn-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --arm gqa --require-abs
14:21:51.868–14:22:09.520 | 17.7 | 0 | default/default | 1141.12 | $R/tree  env CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 $D/gold/bin/pytest -ra tests/test_gold_logits.py
```


## 8. Canonical T3 Metal suite

### First attempt on the engine pin

Exit 2. Metal KV grow passed 77 tests with zero failures or skips. The four C skip lines were two pairs for unsupported f32 KV, matching the darwin:metal entries. The Qwen4 admission case passed. Split failed the exact double comparison before any mixer direction check. Fused, sparse and the later gates did not run in this attempt. The test binary and all inputs were preserved before diagnostics.

```text
Start–end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
14:22:16.019–14:24:03.136 | 107.1 | 2 | default/T3 | 1141.12 | $R/tree  make STRICT=1 T3=1 test-metal
```


```text
RUNNER_TEST_TRAIN_DEV=1 RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=.build/1624854279/test-qwen4-train-routes.jsonl \
	    ./test-qwen4-train-grad .build/1624854279/test-qwen4-train-split.gguf .build/1624854279/test-qwen4-train-adapter.full.gguf
ok: HC combine anchor and 384 HC finite differences
Metal training products: 7322 forward and 5418 transposed
Qwen4 mixer tape loss 204.9343563, solo loss 204.9343564
Qwen4 gradient check failed
make[1]: *** [test-metal-qwen4] Error 1
make: *** [test-metal] Error 2
```


### Diagnostics on the unchanged T3 build

Each of the three split repetitions and the extra CPU-order run reproduced the same printed losses, with 7,322 forward and 5,418 transposed Metal products. The CPU control used scaled experts and passed the equality check. Its absolute loss is not comparable. Each command ran in the pin checkout, T3 before and after. The last two columns give starting and ending swap in MiB.

```text
split1 14:26:20.694–14:26:22.628 rc 1 seconds 1.936 1085.06 1085.06
env -u RUNNER_TEST_TRAIN_DEV RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=.build/1624854279/test-qwen4-train-routes.jsonl RUNNER_TEST_TRAIN_DEV=1 ./test-qwen4-train-grad .build/1624854279/test-qwen4-train-split.gguf .build/1624854279/test-qwen4-train-adapter.full.gguf
split2 14:26:22.640–14:26:24.513 rc 1 seconds 1.873 1085.06 1077.06
env -u RUNNER_TEST_TRAIN_DEV RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=.build/1624854279/test-qwen4-train-routes.jsonl RUNNER_TEST_TRAIN_DEV=1 ./test-qwen4-train-grad .build/1624854279/test-qwen4-train-split.gguf .build/1624854279/test-qwen4-train-adapter.full.gguf
split3 14:26:24.525–14:26:26.448 rc 1 seconds 1.923 1077.06 1077.06
env -u RUNNER_TEST_TRAIN_DEV RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=.build/1624854279/test-qwen4-train-routes.jsonl RUNNER_TEST_TRAIN_DEV=1 ./test-qwen4-train-grad .build/1624854279/test-qwen4-train-split.gguf .build/1624854279/test-qwen4-train-adapter.full.gguf
ordered 14:26:26.461–14:26:28.388 rc 1 seconds 1.927 1077.06 1077.06
env -u RUNNER_TEST_TRAIN_DEV RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=.build/1624854279/test-qwen4-train-routes.jsonl RUNNER_TEST_TRAIN_DEV=1 RUNNER_QWEN4_METAL_CPU_ORDER=1 ./test-qwen4-train-grad .build/1624854279/test-qwen4-train-split.gguf .build/1624854279/test-qwen4-train-adapter.full.gguf
cpu-scaled 14:26:28.402–14:26:29.103 rc 0 seconds 0.701 1077.06 1077.06
env -u RUNNER_TEST_TRAIN_DEV RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=.build/1624854279/test-qwen4-train-routes.jsonl ./test-qwen4-train-grad .build/1624854279/test-qwen4-train-split.gguf .build/1624854279/test-qwen4-train-adapter.full.gguf
```


The direct fused and sparse cases failed the same loss check. Both scaled CPU controls passed all 40 mixer and 13 PLE4 directions. Direct Qwen4 pytest passed all 12 cases. The diagnostic make -k reported only test-metal-qwen4 failing. Its KV grow and iquants groups passed 77 and 40 tests with zero skips. The four listed f32 KV lines recurred. The T3 runner and Qwen4 program were unchanged. Seven new test binaries were built for previously unreached targets, with no change to the T3 engine objects.

```text
Start–end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
14:27:31.431–14:27:33.544 | 2.1 | 1 | T3/T3 | 1069.06 | $R/tree  env RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=.build/1624854279/test-qwen4-train-routes.jsonl RUNNER_TRAIN_ROWS=5 RUNNER_TEST_TRAIN_DEV=1 ./test-qwen4-train-grad .build/1624854279/test-qwen4-train-fused.gguf .build/1624854279/test-qwen4-train-adapter.full.gguf
14:27:33.784–14:27:35.919 | 2.1 | 1 | T3/T3 | 1069.06 | $R/tree  env RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=.build/1624854279/test-qwen4-train-routes.jsonl RUNNER_TRAIN_ROWS=5 RUNNER_TEST_TRAIN_DEV=1 RUNNER_QSA_REPLAY=.build/1624854279/test-qwen4-train-qsa ./test-qwen4-train-grad .build/1624854279/test-qwen4-train-sparse.gguf .build/1624854279/test-qwen4-train-adapter.full.gguf sparse
14:27:36.159–14:27:36.847 | 0.7 | 0 | T3/T3 | 1069.06 | $R/tree  env RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=.build/1624854279/test-qwen4-train-routes.jsonl RUNNER_TRAIN_ROWS=5 ./test-qwen4-train-grad .build/1624854279/test-qwen4-train-fused.gguf .build/1624854279/test-qwen4-train-adapter.full.gguf
14:27:37.087–14:27:37.718 | 0.6 | 0 | T3/T3 | 1069.06 | $R/tree  env RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=.build/1624854279/test-qwen4-train-routes.jsonl RUNNER_TRAIN_ROWS=5 RUNNER_QSA_REPLAY=.build/1624854279/test-qwen4-train-qsa ./test-qwen4-train-grad .build/1624854279/test-qwen4-train-sparse.gguf .build/1624854279/test-qwen4-train-adapter.full.gguf sparse
14:27:37.954–14:27:47.667 | 9.7 | 0 | T3/T3 | 1069.06 | $R/tree  $D/gold/bin/python -m pytest -q -rs tests/test_metal_qwen4.py
14:27:59.776–14:30:22.619 | 142.9 | 2 | T3/T3 | 1069.06 | $R/tree  make -k STRICT=1 T3=1 test-metal
```


```text
metal-fused
Metal training products: 7784 forward and 5421 transposed
Qwen4 mixer tape loss 204.9343563, solo loss 204.9343564
Qwen4 gradient check failed
metal-sparse
Metal training products: 7800 forward and 5421 transposed
Qwen4 mixer tape loss 204.9416032, solo loss 204.9416037
Qwen4 gradient check failed
```


### Revised checks on 9a32dbb9

The test now compares canonical CPU tape and solo losses exactly on the same unscaled inputs. It clears gradients before running the Metal tape, checks that the finite Metal and solo losses agree in binary32, then checks the Metal gradients by finite differences. The default build retains exact double equality. The Metal training kernel `k_tmm_neon_f32` uses the native arm64 reduction order. The T3 CPU kernel `canon_dot_f32` uses the canonical eight-lane reduction tree.

Strict targeted T3 and default builds each recompiled test-qwen4-train-grad. Both passed admission, split, fused and sparse, and each passed 12 pytest cases with zero skips. The default batch-tile test passed for both parallel 1 and 8. Each build's six fixture digests matched the failed build. An initial postprocessing filter also selected the binary. The corrected six-file check ran on the same files without repeating the test.

```text
Start–end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
14:32:32.922–14:33:16.750 | 43.8 | 0 | T3/T3 | 1069.06 | $W/tree  make STRICT=1 T3=1 RUNNER_COPY_FROM=.build/release-pin-t3 test-metal-qwen4
14:33:28.873–14:34:09.791 | 40.9 | 0 | T3/default | 1069.06 | $W/tree  make STRICT=1 RUNNER_COPY_FROM=.build/release-pin test-metal-qwen4
14:34:14.124–14:34:15.956 | 1.8 | 0 | default/default | 1069.06 | $W/tree  $D/gold/bin/pytest -vv -rs tests/test_metal_batch_tiles.py::test_receipt_names_actual_tiles_and_refuses_missing_schedule
```


```text
T3 and default programs respectively
0b5dc0fd28672c8a1260da1b43d3ca9d86c3efe395849d7869de8e59cc172a54  test-qwen4-train-grad
ce618381f538a535ce902816009de3a2c546a76374faf28d9f30aeb68daffc9d  runner
42971552b74d346d7c14f39b713921b4cb7685ee73c1d642bbda9f166beefce4  test-qwen4-train-grad
748220ab5cb64a296609e95122f34ff59426318917dadea473911ffd4e1cf172  runner
Six common fixture hashes
f92dcfad316a8470df2419d2e5013b700e7ba89415c49a736cfce56e5431cca0  .build/1624854279/test-qwen4-train-split.gguf
5f129539af5f2b410e48de3683a72d591a67dce63e78f55ea8cd1f53ea8c50db  .build/1624854279/test-qwen4-train-fused.gguf
16377b0507c701032678a01f2a6b35713a7530d2cba70c996d76158810a42bcd  .build/1624854279/test-qwen4-train-sparse.gguf
a8d6153296734f457db34fa368a58d55cdc361d1d0f6de70ddce5e9358909c62  .build/1624854279/test-qwen4-train-adapter.full.gguf
f7b779984f37c07f540723676c4f91eff0b9a5758c8bd4b8d8d501468c301685  .build/1624854279/test-qwen4-train-routes.jsonl
78a331b613d96f470c92967beea94b459b48200edcb0c2c7c70f7d123305c1a5  .build/1624854279/test-qwen4-train-qsa/groups-03.i32
```


### Official rerun

Exit 0. All 275 shader entries were present. KV grow passed 77, Qwen4 passed 12 and iquants passed 40, all without failures or pytest skips. Four C skip lines covered the unavailable f32 KV checks, two instances of each listed `./test-metal-ownership` skip for `darwin:metal`. No unlisted skips or compiler warnings. Split, fused and sparse produced the following results in order, identical to the targeted T3 check.

```text
Start–end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
14:34:26.898–14:37:11.938 | 165.1 | 0 | default/T3 | 1069.06 | $W/tree  make STRICT=1 T3=1 RUNNER_COPY_FROM=.build/release-pin-t3 test-metal
```


```text
Metal training products: 7322 forward and 5418 transposed
Qwen4 T3 mixer: CPU tape 204.9343563625589, solo 204.9343563625589, Metal tape 204.93435631878674, |gap| 4.377216100692749e-08
ok: 40 dense mixer directions through 256-expert top-8 and gated shared experts
ok: 13 PLE4 directions, dilated history, round identity and clamped gate
Metal training products: 7784 forward and 5421 transposed
Qwen4 T3 mixer: CPU tape 204.9343563625589, solo 204.9343563625589, Metal tape 204.93435631878674, |gap| 4.377216100692749e-08
ok: 40 dense mixer directions through 256-expert top-8 and gated shared experts
ok: 13 PLE4 directions, dilated history, round identity and clamped gate
Metal training products: 7800 forward and 5421 transposed
Qwen4 T3 mixer: CPU tape 204.9416036605835, solo 204.9416036605835, Metal tape 204.9416032359004, |gap| 4.246830940246582e-07
ok: 40 sparse QSA mixer directions through 256-expert top-8 and gated shared experts
ok: 13 PLE4 directions, dilated history, round identity and clamped gate
```


### Supplementary compact-cache output

The official recipe overwrites its output and cleans up its fixtures. The first attempt to collect extra lines returned 1 for the missing h32 file (fixture removed by the recipe, no test ran). The original generator and arguments recreated only the three required files. All 12 repetitions then passed without a skip or retention of f16. Each n_batch 1 result matched its official gate line verbatim. The same test-gpu-identity executable was verified by hash before and after. The three regenerated files were removed after verification.

```text
Start–end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
14:37:18.886–14:37:18.909 | 0.0 | 1 | T3/T3 | 1069.06 | $W/tree  env GPU_ID_KV=q8 GPU_ID_LIMIT=1e-5 ./test-gpu-identity test-olmo2-h32.gguf 0 7
14:38:10.544–14:38:10.597 | 0.1 | 0 | T3/T3 | 1069.06 | $W/tree  $D/gold/bin/python scripts/make-test-olmo2.py test-olmo2-gqa.gguf --gqa
14:38:10.638–14:38:10.698 | 0.1 | 0 | T3/T3 | 1069.06 | $W/tree  $D/gold/bin/python scripts/make-test-olmo2.py test-olmo2-h32.gguf --head-dim 32
14:38:10.738–14:38:10.798 | 0.1 | 0 | T3/T3 | 1069.06 | $W/tree  $D/gold/bin/python scripts/make-test-olmo2.py test-olmo2-h32-gqa.gguf --head-dim 32 --gqa
```


```text
1207fdc09590629e60a38e4c7f36d3420df639a557bf278d992a32f8fc2ca726  test-gpu-identity
e9038fa43735ae888cfd408fb200bce7c647076938eec0907afaea177fe6c586  test-olmo2-gqa.gguf
9d9f14a228864169fc573f1ef5c50e6197ecc2634383a16bd937331f405cf959  test-olmo2-h32.gguf
3eca2d375fb12f778c69849e21c1950938e57905962ee8e0636d8b0bf8757c21  test-olmo2-h32-gqa.gguf
```


Each repetition used the command below, replacing KV, FILE and NB in the recorded order. All ran in W/tree with the T3 executable unchanged, starting swap 1069.06 MiB.

```text
GPU_ID_KV=$KV GPU_ID_LIMIT=1e-5 ./test-gpu-identity "$FILE" 0 "$NB"
```


```text
14:38:10.919–14:38:11.082  0.2s  exit 0  test-olmo2-h32-q8-7
14:38:11.149–14:38:11.369  0.2s  exit 0  test-olmo2-h32-q8-1
14:38:11.449–14:38:11.654  0.2s  exit 0  test-olmo2-h32-k8v4-7
14:38:11.723–14:38:11.950  0.2s  exit 0  test-olmo2-h32-k8v4-1
14:38:12.025–14:38:12.179  0.2s  exit 0  test-olmo2-h32-gqa-q8-7
14:38:12.238–14:38:12.403  0.2s  exit 0  test-olmo2-h32-gqa-q8-1
14:38:12.470–14:38:12.632  0.2s  exit 0  test-olmo2-h32-gqa-k8v4-7
14:38:12.699–14:38:12.924  0.2s  exit 0  test-olmo2-h32-gqa-k8v4-1
14:38:13.002–14:38:13.167  0.2s  exit 0  test-olmo2-h32-gqa-fp4-7
14:38:13.231–14:38:13.391  0.2s  exit 0  test-olmo2-h32-gqa-fp4-1
14:38:13.451–14:38:13.614  0.2s  exit 0  test-olmo2-gqa-fp4-7
14:38:13.683–14:38:13.902  0.2s  exit 0  test-olmo2-gqa-fp4-1
```


```text
test-olmo2-h32.gguf KV q8 n_batch=7
  before the replay: 0.000148 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5707 differ, mean|dlogit| 2.37e-07 = 5.66e-08 of mean range 4.19 (limit 1e-05), worst 1.25e-06
gpu-identity: ok (mean|dlogit| 2.37e-07 = 5.66e-08 of mean range, limit 1e-05, worst 1.25e-06)
test-olmo2-h32.gguf KV q8 n_batch=1
  before the replay: 0.000148 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5707 differ, mean|dlogit| 2.37e-07 = 5.66e-08 of mean range 4.19 (limit 1e-05), worst 1.25e-06
gpu-identity: ok (mean|dlogit| 2.37e-07 = 5.66e-08 of mean range, limit 1e-05, worst 1.25e-06)
test-olmo2-h32.gguf KV k8v4 n_batch=7
  before the replay: 5.85e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5727 differ, mean|dlogit| 2.45e-07 = 5.85e-08 of mean range 4.2 (limit 1e-05), worst 1.37e-06
gpu-identity: ok (mean|dlogit| 2.45e-07 = 5.85e-08 of mean range, limit 1e-05, worst 1.37e-06)
test-olmo2-h32.gguf KV k8v4 n_batch=1
  before the replay: 5.85e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5727 differ, mean|dlogit| 2.45e-07 = 5.85e-08 of mean range 4.2 (limit 1e-05), worst 1.37e-06
gpu-identity: ok (mean|dlogit| 2.45e-07 = 5.85e-08 of mean range, limit 1e-05, worst 1.37e-06)
test-olmo2-h32-gqa.gguf KV q8 n_batch=7
  before the replay: 5.15e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5691 differ, mean|dlogit| 2.3e-07 = 5.15e-08 of mean range 4.47 (limit 1e-05), worst 1.28e-06
gpu-identity: ok (mean|dlogit| 2.3e-07 = 5.15e-08 of mean range, limit 1e-05, worst 1.28e-06)
test-olmo2-h32-gqa.gguf KV q8 n_batch=1
  before the replay: 5.15e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5691 differ, mean|dlogit| 2.3e-07 = 5.15e-08 of mean range 4.47 (limit 1e-05), worst 1.28e-06
gpu-identity: ok (mean|dlogit| 2.3e-07 = 5.15e-08 of mean range, limit 1e-05, worst 1.28e-06)
test-olmo2-h32-gqa.gguf KV k8v4 n_batch=7
  before the replay: 5.46e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5686 differ, mean|dlogit| 2.46e-07 = 5.46e-08 of mean range 4.5 (limit 1e-05), worst 1.4e-06
gpu-identity: ok (mean|dlogit| 2.46e-07 = 5.46e-08 of mean range, limit 1e-05, worst 1.4e-06)
test-olmo2-h32-gqa.gguf KV k8v4 n_batch=1
  before the replay: 5.46e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5686 differ, mean|dlogit| 2.46e-07 = 5.46e-08 of mean range 4.5 (limit 1e-05), worst 1.4e-06
gpu-identity: ok (mean|dlogit| 2.46e-07 = 5.46e-08 of mean range, limit 1e-05, worst 1.4e-06)
test-olmo2-h32-gqa.gguf KV fp4 n_batch=7
  before the replay: 5.08e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5665 differ, mean|dlogit| 2.3e-07 = 5.08e-08 of mean range 4.52 (limit 1e-05), worst 1.19e-06
gpu-identity: ok (mean|dlogit| 2.3e-07 = 5.08e-08 of mean range, limit 1e-05, worst 1.19e-06)
test-olmo2-h32-gqa.gguf KV fp4 n_batch=1
  before the replay: 5.01e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5645 differ, mean|dlogit| 2.27e-07 = 5.01e-08 of mean range 4.52 (limit 1e-05), worst 1.19e-06
gpu-identity: ok (mean|dlogit| 2.27e-07 = 5.01e-08 of mean range, limit 1e-05, worst 1.19e-06)
test-olmo2-gqa.gguf KV fp4 n_batch=7
  before the replay: 5.51e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5687 differ, mean|dlogit| 2.17e-07 = 5.51e-08 of mean range 3.93 (limit 1e-05), worst 1.04e-06
gpu-identity: ok (mean|dlogit| 2.17e-07 = 5.51e-08 of mean range, limit 1e-05, worst 1.04e-06)
test-olmo2-gqa.gguf KV fp4 n_batch=1
  before the replay: 5.51e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5687 differ, mean|dlogit| 2.17e-07 = 5.51e-08 of mean range 3.93 (limit 1e-05), worst 1.04e-06
gpu-identity: ok (mean|dlogit| 2.17e-07 = 5.51e-08 of mean range, limit 1e-05, worst 1.04e-06)
```


### Restored default

The default runner returned to its original digest. Provenance after relinking follows.

```text
Start–end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
14:38:24.872–14:38:25.094 | 0.2 | 0 | T3/default | 1069.06 | $R/tree  make STRICT=1 runner
```


```text
{"arch": "arm64", "binary_sha256": "748220ab5cb64a296609e95122f34ff59426318917dadea473911ffd4e1cf172", "commit": "684915dbf8af341ed932db6b69bca011c67ec367", "compiler": "Apple LLVM 21.0.0 (clang-2100.3.34.2)", "dirty": false, "os": "macos"}
```


### Negative control, not a gate

A disposable git archive of 9a32dbb9 changed just the first token of the device tape. The canonical CPU tape and solo still agreed. The device loss differed by more than one binary32 step. The split command correctly returned 1 before any mixer direction line. No tested checkout was changed.

```text
Start–end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
14:38:43.196–14:38:56.327 | 13.1 | 0 | T3/T3 | 1069.06 | $N  make STRICT=1 T3=1 RUNNER_COPY_FROM=.build/release-pin-t3 test-qwen4-train-grad
14:38:56.474–14:38:59.473 | 3.0 | 1 | T3/T3 | 1069.06 | $N  env RUNNER_TEST_TRAIN_DEV=1 RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=.build/1624854279/test-qwen4-train-routes.jsonl ./test-qwen4-train-grad .build/1624854279/test-qwen4-train-split.gguf .build/1624854279/test-qwen4-train-adapter.full.gguf
```


```text
--- a/tests/test_qwen4_train_grad.c
+++ b/tests/test_qwen4_train_grad.c
@@ -285 +285 @@
-    bool ok = mixer_backward(m, tokens, &taped);
+    int32_t shifted[MIX_T]; memcpy(shifted, tokens, sizeof shifted); shifted[0] = device ? (shifted[0] + 1) % m->n_vocab : shifted[0]; bool ok = mixer_backward(m, shifted, &taped);
659ae68ab7ccdf14b028ef74418ae1743cc4077d28c95b6d45bf13b0a9769075  test-qwen4-train-grad
ce618381f538a535ce902816009de3a2c546a76374faf28d9f30aeb68daffc9d  runner
Metal training products: 7322 forward and 5418 transposed
Qwen4 T3 mixer: CPU tape 204.9343563625589, solo 204.9343563625589, Metal tape 205.19423872418702, |gap| 0.25988236162811518
Qwen4 mixer tape loss 205.19423872418702, solo loss 204.9343563625589
Qwen4 gradient check failed
```


## Final checkout status

There were no tracked changes. The engine pin and the f21bcada checkout each had only the identical untracked compatibility JSON. The 9a32dbb9 checkout was clean. Neither the XML reports containing local metadata nor any unedited logs belong in the repository.

```text
R/tree  git status --porcelain
?? docs/compat-reports/1.27.0-2026-12-21-macos-gemma-4-e4b-qat.json
U/tree  git status --porcelain
?? docs/compat-reports/1.27.0-2026-12-21-macos-gemma-4-e4b-qat.json
W/tree  git status --porcelain
(empty)
```

## Additional Metal comparisons after the release gates

Five cases passed on the M5 Mac and failed on the hosted Apple GPU.
Both systems produced identical CPU target scores for all 177 positions
in the three diagnostic fixtures. The Metal runs had no top-1 changes.
These checks use the same engine source as 684915db.

### Mellum Q5_0

One of 516 routing decisions changed. At position 44 in layer 2, both
backends picked expert 2. The CPU chose expert 3 for the other slot and
Metal chose expert 1. Their leads were about 0.000017 and 0.000105 in
router log scores. The hosted target gap fell from 0.03582239 to
0.00013733 on replay of the CPU routes. Forcing the Metal choices on
the CPU reproduced the jump. Scalar attention on the M5 Mac also
reproduced the switch. On that run the maximum gaps with matching
routes were 0.00014591 and 0.00014496.

The revised test checks the original 0.002 limit directly when routes
agree. It permits only that one switch, with both margins below 0.001,
and checks the original limit on both sets of routes against the
independent unforced runs. The grouped prefill checks are unchanged.

### Nemotron hybrid fixtures

Each of the latent and heterogeneous models had two adjacent FP16
differences in 768 cached values on the hosted GPU. All codes matched
the conversion of their own inputs. The largest pre-conversion
difference was 7 ULP of the row maximum against a limit of 64.
Replaying the validated cache codes reduced the maximum target
log probability gap from 0.00017732 to 0.00000049 for the latent model
and from 0.00014689 to 0.00000089 for the heterogeneous model.

The first diagnostic reported incomplete coverage because it counted
recurrent and expert-only layers with zero cache width. The revised
check requires all 48 key and value rows and all 768 values in each
fixture. With one position deliberately omitted, both negative controls
failed at 46 rows and 736 values on the M5 Mac. The two base models
and their composed or padded counterparts now check both original CLI
score vectors against the identity harness within 0.000001, then apply
the original 0.0001 target limit after the bounded cache replay. The
identity harness also checks the logits across the vocabulary.

The M5 Mac passed all 46 Nemotron and 15 Mellum cases with the revised
tests and the original default release binary. The Windows device
checks preceded this test-only change.

The [hosted diagnostic](https://github.com/Joakimpalm-Zen/xyntetik-runner/actions/runs/50826354899)
also passed all 61 cases. Both fixtures stored adjacent codes at the
same locations in layer 1. Position 1, V[0] had 0xbd6b and 0xbd6c.
Position 20, V[7] had 0x2d1a and 0x2d1b. The pre-conversion differences
were 4 and 1.03 ULP of the row maximum. Both deliberate omissions failed
the hosted coverage check at 46 rows.

The physical Mac repeated `test-metal` on both builds with the four
test files from 57faca81, the saved binaries and the same two SmolLM2
files. The default run took 189.5 s and T3 took 184.1 s. Each returned 0
on its first attempt, with 275 kernels, 77 + 12 + 40 Python cases passed,
zero pytest skips and four listed f32 KV skip lines. Neither run raised
swap or exceeded pressure level 1. Both saved binary hashes were unchanged.
