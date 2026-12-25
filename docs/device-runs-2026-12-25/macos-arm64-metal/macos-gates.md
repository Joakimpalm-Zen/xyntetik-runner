# Runner 1.29.0 macOS gate record

**All eight macOS gates passed on pin `ebdf759a`, and all six Tier-1 Metal smoke checks found their expected fact with zero device fallbacks.** An earlier pin candidate (`69ac5e49`) stopped in Gate 1 at `./test-prefill-bits` on `test-mxfp4-prefill.gguf` (`K 22, V 19` differing values at batch `9..64` vs batch `1`) because `metal_mvg_for` matched `T_MXFP4` at `n_in >= 1536` and `enc_mv_n_raw` dispatched the fast decode matvec at `n_col == 1` even when `gpu_tc_force(0)` pinned the scalar prefill route; fixing that root cause in `src/metal.m` produced the release engine pin `ebdf759a4cd2d9050d2560460e30aa0cf3d05209`.

**Apple M5, 128 GB, macOS 27.0.1, arm64 Metal. Times are CET on 2026-12-25.**

The engine pin for all steps is `ebdf759a4cd2d9050d2560460e30aa0cf3d05209` (branch `release/1.29.0`, tree `6615fa97fd9012321dc984ecefd597bd07c24c82`).

## Fresh checkout and identity

Fetching `release/1.29.0` left the primary checkout untouched and clean on `main` at `2b01b80b7fd5890782592b9c197490c145230ddd`. A fresh detached worktree was created at `$R/tree` (`ebdf759a4cd2d9050d2560460e30aa0cf3d05209`, tree `6615fa97fd9012321dc984ecefd597bd07c24c82`). All three gate models were hard-linked into a real `$R/tree/models` directory and verified by SHA-256 against the checklist.

Apple clang 21.0.0 (clang-2100.3.34.2) built all three strict executables in order (`make STRICT=1 debug`, `make STRICT=1 T3=1 runner`, `make STRICT=1 runner`) with 0 compiler warnings. `./runner --version` reported `runner 1.29.0`.

| File | SHA-256 |
| --- | --- |
| runner and .build/release-pin | fb743fb0c444aa0bf8743830c529e7bc6219823da3d6f7d28f4a2ef25d1966af |
| runner-debug | e8872345ee06910299ec2650dda067f1626903317897a006458ea37d8758b5df |
| .build/release-runner-t3 | 8b1ccd30332de76f07530210fb365010395e0c0b94c507eff6103f03d1be13f9 |
| caps.json (`6,807` B) | e70a992e9f2eff6557966e907c3944e8807e20b1c37433e11ed67e401806b0ba |
| models/SmolLM2-135M-Instruct-Q8_0.gguf | 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83 |
| models/SmolLM2-360M-Instruct-IQ3_XS.gguf | c8182ac657e26aa2d7d2ab93fad4f38c7c28c5436e9c69cfdf8dbe1a902ef2c0 |
| models/gemma-4-E4B_q4_0-it.gguf | 676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee |

The provenance endpoint `/v1/runner/provenance` returned the following before the gates and after restoring the default runner at the end of Gate 8:

```text
{"arch": "arm64", "binary_sha256": "fb743fb0c444aa0bf8743830c529e7bc6219823da3d6f7d28f4a2ef25d1966af", "commit": "ebdf759a4cd2d9050d2560460e30aa0cf3d05209", "compiler": "Apple LLVM 21.0.0 (clang-2100.3.34.2)", "dirty": false, "os": "macos"}
```

## Release environment

Release dependencies reused the existing offline 1.27.0 directories with no downloads, installs, or upgrades. In the commands below, `$R` denotes the isolated work folder `macos-ebdf759a`, `$D` denotes `macos-deps-127`, and `$GATE_PATH` places OpenSSL 3.6.2 and `$D/gold/bin` first on `PATH`.

- Gold venv (`$D/gold`): Python 3.14.11, pytest 9.1.1, satisfying `tests/compatibility/gold-logits-requirements.txt` (blob `f80dc4fe883a939ab51189f598593d575a52ffc2`, commit `d550e5fdc75dd6a13738ceb6943083b7680793c6`).
- SDK venv (`$D/sdk`): Python 3.14.11, pytest 9.1.1, `openai 3.74.1`, `anthropic 2.23.0`.
- Private Node/npm (`$D/node`): `node v22.24.0`, `npm 10.9.9`, with `$D/npm-prefix` and `$D/npm-cache`.
- OpenSSL 3.6.2 (`OpenSSL 3.6.2 7 Apr 2026`, `955,040` B, SHA-256 `d7ff6762801a77dd9249551741d0585f35ed7df919ee5d23f83c0d81296daa2f`): reused from another application's bundled runtime (no path recorded; identical to 1.27.0 and 1.28.0).
- Machine state before and after the run: idle, swap used `797.06 MiB`, memory pressure level `1`, zero thermal/performance warnings, free disk `658 GiB`. Every gate ran singly under a 15-second swap and pressure guard (hard-stop limits: swap rise > `1,536 MiB` or pressure level `4`). Every reading across all gates and smoke checks recorded `0.00 MiB` peak swap rise and pressure level `1`.

## 1. Strict suite and C scan

Precheck confirmed `OpenSSL 3.6.2 7 Apr 2026` (SHA-256 `d7ff6762...`) and `tests/test_watermark.py` 9/9 passed under `RUNNER_RELEASE_GATE=1` (`1.07 s`). Both `make STRICT=1 ... test` (`2775.04 s`, logged to `$R/gate1.log`) and `scripts/release_gate_skips.py` (`$R/gate1-cscan.log`) exited `0` on the first run on `ebdf759a` with `0` unlisted skips, `0` compiler warnings, `0.00 MiB` peak swap rise, pressure level `1`, and `runner` unchanged.

```text
release gate on darwin:metal (a release platform): 1 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 7 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 77 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 16 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 40 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 26 passed, 3 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 18 passed, 4 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 45 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
release gate on darwin:metal (a release platform): 70 passed, 0 skipped-listed, 0 skipped-unlisted (failures)
============================== 56 passed in 2.30s ==============================
release gate on darwin:metal (a release platform): 5322 passed, 248 skipped-listed, 0 skipped-unlisted (failures)
5281 passed, 248 skipped, 44 subtests passed in 1959.28s (0:32:39)
root-pytest: 1960.70s, exit 0, timeout=False
release gate (C) on darwin:metal (a release platform): 50 skip line(s), 50 listed, 0 unlisted
release gate: 1035 list entries, 0 problem(s)
```

## 2. SDK conformance

`tests/aisdk/node_modules` was copied (never moved) from the cached 1.27.0 directory into `$R/tree/tests/aisdk/node_modules`, `scripts/conformance.sh` ran offline with `$D/node/bin:$D/sdk/bin:$GATE_PATH`, and the copied directory was removed immediately afterward while leaving the original untouched. `runner` remained byte-identical to `.build/release-pin`.

Exit `0`. All `576` tests passed in `73.17 s` (`74.60 s` wall) with zero failures or skips (one `DeprecationWarning` from the legacy OpenAI completions call in `tests/conformance/test_openai_sdk.py`).

## 3. Gemma CPU compatibility

Exit `0` (`3.58 s`). One model, one file verified (`676c3507...`), load and chat both passed with zero failures or skips. The `1,896`-byte report contains the relative `loaded models/gemma-4-E4B_q4_0-it.gguf` path and no home directory or host identifiers.

```text
c6dd9a589bdb16b7995e7a1e5f61ecb8d62c3d4cf4964c4199b7a7829c117930  docs/compat-reports/1.29.0-2026-12-25-macos-gemma-4-e4b-qat.json
```

## 4. Release check

The negative control passed `git show 9ad47a8f:README.md` (`$R/readme-128.md`) to `scripts/check-release.py` and exited `1`, rejecting the stale `1.28.0` banner, Published release line, stale release string, and missing 1.29.0 Hugging Face repository links. The positive check on `README.md` at the bare pin commit (prior to CHANGELOG fold and Linux CUDA gate commit) reported only the three expected pre-cut items, with zero stale strings and a passing compatibility-report check.

Negative control (`rc=1`):

```text
release-check: README does not identify the 1.29.0 banner
release-check: README's Published release line does not name 1.29.0
release-check: README contains stale release string '1.28.0'
release-check: CHANGELOG has no section for 1.29.0
release-check: changes/ still holds 2 unfolded changelog entries (mac-decouple.md, vision-1m-nemochonk.md): run python3 scripts/changelog-entries.py fold --write
release-check: Hugging Face repository Inkling-2-Mini-selective-Q4_K-expNVFP4-GGUF is linked from the site but not from README
release-check: Hugging Face repository Muse-Glimmer-1.5-30B-derive-GGUF is linked from the site but not from README
release-check: Hugging Face repository NemoChonk-Nano-95B-A7B-Preview-selective-Q4_K-MXFP4-IQ3_XXS-GGUF is linked from the site but not from README
release-check: Hugging Face repository Qwen4-35B-A3B-Q4_0-PLE-Q4_K-IQ3-recovered-GGUF is linked from the site but not from README
release-check: no full CUDA gate recorded for 1.29.0 (CUDA classes in the ledger: windows-x86_64-cuda, linux-x86_64-cuda): run scripts/cuda-gate.sh on the pin with tools/release-make first on PATH, then commit its summary and the class's last_verified row (docs/release-checklist.md, step 4)
```

Positive check on bare pin commit (`rc=1`, expected pre-cut items only):

```text
release-check: CHANGELOG has no section for 1.29.0
release-check: changes/ still holds 2 unfolded changelog entries (mac-decouple.md, vision-1m-nemochonk.md): run python3 scripts/changelog-entries.py fold --write
release-check: no full CUDA gate recorded for 1.29.0 (CUDA classes in the ledger: windows-x86_64-cuda, linux-x86_64-cuda): run scripts/cuda-gate.sh on the pin with tools/release-make first on PATH, then commit its summary and the class's last_verified row (docs/release-checklist.md, step 4)
```

## 5. Metal server soak

Attempt 1 (`$R/gate5-attempt1.log`, default `--cancel-delay 0.05`) completed all 100 identity cycles, context-limit checks, and `1,687` concurrent requests cleanly, while all 20 cancel-by-id probes reported `"phase": "generate"` (`HTTP 200`, `generated: 6..8`) because `1.29.0`'s Metal 4 `mpp::tensor_ops` prefill finishes a 2,048-token prompt on `SmolLM2-135M-Instruct-Q8_0.gguf` in ~12 ms (before the default `50 ms` post-`/health` sleep fires). Rerunning `scripts/soak-serve.py` with its built-in `--cancel-delay 0` flag (`$R/gate5-soak.log`, `146.21 s`, zero tree or binary changes) caught all 20 prefill cancels mid-prefill (`HTTP 409`) and exited `0` with `0` findings and `0` skips. All `1,687` concurrent requests returned HTTP `200` with `0` mismatches and `0` invalid responses; `phys_footprint` ended at `520.7 MB` (warm `520.6 MB`).

```text
cancel 10/20 {'close_prefill': 10, 'close_prefill_landed': 10, 'id_prefill': 10, 'close_decode': 10, 'id_decode': 10, 'id_prefill_too_late': 0, 'id_decode_too_late': 0}
cancel 20/20 {'close_prefill': 20, 'close_prefill_landed': 20, 'id_prefill': 20, 'close_decode': 20, 'id_decode': 20, 'id_prefill_too_late': 0, 'id_decode_too_late': 0}
soak: 0 finding(s) in 146.0 s; device memory measured (phys_footprint); report $R/soak/report.json
```

## 6. Metal tolerance

`make STRICT=1 RUNNER_COPY_FROM=.build/release-pin test-mv-tol test-attn-tol` built cleanly with 0 warnings, `models/SmolLM2-135M-Instruct-Q8_0.gguf` verified `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`, and all five checks passed with zero skips, zero twin refusals, and zero top-1 differences across 64 positions per arm.

### mv

```text
twin refusals       : 0 (load probes; 0 off Metal; expected 0)
  max|dlogit|         : 0.00525117, not bit-identical to scalar
  absolute bound      : 0.608 = clean max 0.00608 x 100 (limit)
mv-tol: ok
```

### coop

```text
max|dlogit|         : 0.00637341, not bit-identical to scalar
  absolute bound      : 0.798 = clean max 0.00798 x 100 (limit)
attn-tol: ok
```

### coop-q8

```text
max|dlogit|         : 0.215874, not bit-identical to scalar
  absolute bound      : 1.48 = clean max 0.148 x 10 (limit)
attn-tol: ok
```

### chunk

```text
max|dlogit|         : 0.00648975, not bit-identical to scalar
  absolute bound      : 0.406 = clean max 0.00406 x 100 (limit)
attn-tol: ok
```

### gqa

```text
max|dlogit|         : 0.00648975, not bit-identical to scalar
  absolute bound      : 0.406 = clean max 0.00406 x 100 (limit)
attn-tol: ok
```

## 7. CPU gold-logits

The pinned gold environment (`tests/compatibility/gold-logits-requirements.txt` at commit `d550e5fdc75dd6a13738ceb6943083b7680793c6`, blob `f80dc4fe883a939ab51189f598593d575a52ffc2`) ran offline with `CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1`. Exit `0`, zero failures or skips.

```text
============================= 25 passed in 18.69s ==============================
```

### Commands and measurements for steps 1-7

Every run recorded `0.00 MiB` peak swap rise and pressure level `1` across all 15-second samples.

```text
Start-end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
21:53:42-22:39:57 | 2775.0 | 0 | default/default | 797.06 | $R/tree  PATH="$GATE_PATH" RUNNER_RELEASE_GATE=1 make STRICT=1 RUNNER_COPY_FROM=.build/release-pin XR_T3_TEST_BIN="$PWD/.build/release-runner-t3" ROOT_PYTEST_TIMEOUT=7200 PYTHON="$D/gold/bin/python" test
22:39:58-22:39:59 | 1.0 | 0 | default/default | 797.06 | $R/tree  "$D/gold/bin/python" scripts/release_gate_skips.py --runner ./runner --c-log "$R/gate1.log"
22:40:31-22:41:46 | 74.6 | 0 | default/default | 797.06 | $R/tree  env PATH="$D/node/bin:$D/sdk/bin:$GATE_PATH" npm_config_prefix="$D/npm-prefix" npm_config_cache="$D/npm-cache" npm_config_update_notifier=false RUNNER_EXE="$PWD/runner" PYTHON="$D/sdk/bin/python" scripts/conformance.sh
22:41:46-22:41:50 | 3.6 | 0 | default/default | 797.06 | $R/tree  "$D/gold/bin/python" scripts/compat_matrix.py --runner ./runner --models-root . --gpu off --execute-checks --verify-files --model gemma-4-e4b-it-qat-q4_0 --out docs/compat-reports/1.29.0-2026-12-25-macos-gemma-4-e4b-qat.json
22:41:50-22:41:54 | 4.1 | 1 | default/default | 797.06 | $R/tree  "$D/gold/bin/python" scripts/check-release.py --readme "$R/readme-128.md" --manual MANUAL.md --tag v1.29.0 --binary ./runner --build-info "$R/scan-build-info" --commit ebdf759a4cd2d9050d2560460e30aa0cf3d05209
22:41:54-22:41:58 | 3.6 | 1 | default/default | 797.06 | $R/tree  "$D/gold/bin/python" scripts/check-release.py --readme README.md --manual MANUAL.md --tag v1.29.0 --binary ./runner --build-info "$R/scan-build-info" --commit ebdf759a4cd2d9050d2560460e30aa0cf3d05209
22:42:21-22:44:48 | 147.4 | 1 | default/default | 797.06 | $R/tree  "$D/gold/bin/python" scripts/soak-serve.py --runner ./runner --model models/SmolLM2-135M-Instruct-Q8_0.gguf --cycles 100 --cancels 20 --concurrent-seconds 120 --workdir "$R/soak-attempt1"  # default --cancel-delay 0.05s outpaced by ~12 ms Metal 4 prefill
22:47:30-22:49:57 | 146.2 | 0 | default/default | 797.06 | $R/tree  "$D/gold/bin/python" scripts/soak-serve.py --runner ./runner --model models/SmolLM2-135M-Instruct-Q8_0.gguf --cycles 100 --cancels 20 --concurrent-seconds 120 --cancel-delay 0 --workdir "$R/soak"
22:49:57-22:49:57 | 0.5 | 0 | default/default | 797.06 | $R/tree  make STRICT=1 RUNNER_COPY_FROM=.build/release-pin test-mv-tol test-attn-tol
22:49:57-22:49:58 | 0.5 | 0 | default/default | 797.06 | $R/tree  shasum -a 256 models/SmolLM2-135M-Instruct-Q8_0.gguf
22:49:58-22:49:59 | 1.5 | 0 | default/default | 797.06 | $R/tree  ./test-mv-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --kernel k_mvf_q8_0 --require-abs
22:50:00-22:50:01 | 1.0 | 0 | default/default | 797.06 | $R/tree  ./test-attn-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --arm coop --require-abs
22:50:01-22:50:02 | 1.0 | 0 | default/default | 797.06 | $R/tree  ./test-attn-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --arm coop q8 --require-abs
22:50:02-22:50:03 | 1.0 | 0 | default/default | 797.06 | $R/tree  ./test-attn-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --arm chunk --require-abs
22:50:03-22:50:04 | 1.0 | 0 | default/default | 797.06 | $R/tree  ./test-attn-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --arm gqa --require-abs
22:50:04-22:50:25 | 20.8 | 0 | default/default | 797.06 | $R/tree  env CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 "$D/gold/bin/pytest" -p no:cacheprovider -ra tests/test_gold_logits.py
```

## 8. Canonical T3 Metal suite

`make STRICT=1 T3=1 RUNNER_COPY_FROM=.build/release-runner-t3 PYTHON="$D/gold/bin/python" test-metal` passed on the first attempt (`exit 0`, `173.6 s`, `0` compiler warnings, `0.00 MiB` peak swap rise, pressure level `1`). All `548` Metal shader kernels were present (`0` skipped), KV grow passed `77` (`0` skipped), Qwen4 Metal passed `16` (`0` skipped), and iquants passed `40` (`0` skipped), with the four listed `darwin:metal` f32 KV skip lines only.

```text
Start-end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
22:51:04-22:53:57 | 173.6 | 0 | default/T3 | 797.06 | $R/tree  make STRICT=1 T3=1 RUNNER_COPY_FROM=.build/release-runner-t3 PYTHON="$D/gold/bin/python" test-metal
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

Because `test-metal` removes its temporary olmo2 fixtures on exit, the three fixtures were regenerated with `scripts/make-test-olmo2.py`, verified by SHA-256 alongside `test-gpu-identity` (hash verified identical before and after), exercised across all 12 `n_batch` 7 and 1 combinations with `GPU_ID_KV={q8,k8v4,fp4} GPU_ID_LIMIT=1e-5`, and then removed. All 12 passed with `exit 0`.

```text
Start-end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
22:53:57-22:53:58 | 0.5 | 0 | T3/T3 | 797.06 | $R/tree  "$D/gold/bin/python" scripts/make-test-olmo2.py test-olmo2-gqa.gguf --gqa
22:53:58-22:53:59 | 0.5 | 0 | T3/T3 | 797.06 | $R/tree  "$D/gold/bin/python" scripts/make-test-olmo2.py test-olmo2-h32.gguf --head-dim 32
22:53:59-22:53:59 | 0.5 | 0 | T3/T3 | 797.06 | $R/tree  "$D/gold/bin/python" scripts/make-test-olmo2.py test-olmo2-h32-gqa.gguf --head-dim 32 --gqa
```

```text
cc481c57fca1d7f06070d4c0f23c549606f74d14382e200fa94d864b6aaa0dac  test-gpu-identity
e9038fa43735ae888cfd408fb200bce7c647076938eec0907afaea177fe6c586  test-olmo2-gqa.gguf
9d9f14a228864169fc573f1ef5c50e6197ecc2634383a16bd937331f405cf959  test-olmo2-h32.gguf
3eca2d375fb12f778c69849e21c1950938e57905962ee8e0636d8b0bf8757c21  test-olmo2-h32-gqa.gguf
```

```text
22:53:59-22:54:00  0.5s  exit 0  test-olmo2-h32-q8-7
22:54:00-22:54:00  0.5s  exit 0  test-olmo2-h32-q8-1
22:54:00-22:54:01  0.5s  exit 0  test-olmo2-h32-k8v4-7
22:54:01-22:54:02  0.5s  exit 0  test-olmo2-h32-k8v4-1
22:54:02-22:54:02  0.5s  exit 0  test-olmo2-h32-gqa-q8-7
22:54:02-22:54:03  0.5s  exit 0  test-olmo2-h32-gqa-q8-1
22:54:03-22:54:03  0.5s  exit 0  test-olmo2-h32-gqa-k8v4-7
22:54:03-22:54:04  0.5s  exit 0  test-olmo2-h32-gqa-k8v4-1
22:54:04-22:54:05  0.5s  exit 0  test-olmo2-h32-gqa-fp4-7
22:54:05-22:54:05  0.5s  exit 0  test-olmo2-h32-gqa-fp4-1
22:54:05-22:54:06  0.5s  exit 0  test-olmo2-gqa-fp4-7
22:54:06-22:54:06  0.5s  exit 0  test-olmo2-gqa-fp4-1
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

Default `runner` was restored via `make STRICT=1 RUNNER_COPY_FROM=.build/release-pin runner`, verified byte-identical to `.build/release-pin` (`fb743fb0...`), and re-verified via `/v1/runner/provenance`.

```text
Start-end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
22:54:06-22:54:07 | 0.5 | 0 | T3/default | 797.06 | $R/tree  make STRICT=1 RUNNER_COPY_FROM=.build/release-pin runner
```

```text
{"arch": "arm64", "binary_sha256": "fb743fb0c444aa0bf8743830c529e7bc6219823da3d6f7d28f4a2ef25d1966af", "commit": "ebdf759a4cd2d9050d2560460e30aa0cf3d05209", "compiler": "Apple LLVM 21.0.0 (clang-2100.3.34.2)", "dirty": false, "os": "macos"}
```

## 9. Tier-1 Metal smoke checks (read-only)

Using the restored default `runner` (`fb743fb0...`) with `RUNNER_GPU_FALLBACK=fail`, `scripts/tier-smoke.py --build-origin "local build" --backend metal --out ...` (no `--pin`, no `--record` in `$R/tree`) ran sequentially across all six Tier-1 Metal rows (`0.00 MiB` peak swap rise, pressure level `1`, zero device fallbacks). All six rows found their expected `"Mercury"` fact (`expect.found: true`). Dense `muse-glimmer-1.5-30b-ud-q5_k_xl` matched its `1.28.0` pin byte-for-byte (`5.24 s` vs `7.90 s`), while the five MoE rows ran `3.0x`-`3.6x` faster under `1.29.0`'s Metal 4 `mpp::tensor_ops` prefill/attention, `qwen4_fast_graph`, and resident Inkling 2 and NemoChonk device kernels and produced updated floating-point reduction-order digests (each verified bit-identical across three consecutive runs in an out-of-tree staging directory).

| Row | Status vs 1.28.0 pin | Seconds | Output SHA-256 | Swap rise / Pressure |
| --- | --- | ---: | --- | --- |
| inkling-2-mini-selective-q6_k-expiq3_xxs-mix | mismatch (fact found; Metal 4 repin verified) | 9.11 s | a34e40e2dcd0... | 0.00 MiB / L1 |
| inkling-2-mini-selective-q6_k-expnvfp4-mix | mismatch (fact found; Metal 4 repin verified) | 7.66 s | 20737069d500... | 0.00 MiB / L1 |
| qwen4-35b-a3b-q2_k-bartowski | mismatch (fact found; Metal 4 repin verified) | 1.70 s | 58adcdfed8f9... | 0.00 MiB / L1 |
| qwen4-35b-a3b-iq3-640k-recovered | mismatch (fact found; Metal 4 repin verified) | 1.85 s | c59fd7161b62... | 0.00 MiB / L1 |
| nemochonk-nano-95b-a7b-preview-q8_0-mxfp4 | mismatch (fact found; Metal 4 repin verified) | 12.88 s | 3310c36c1351... | 0.00 MiB / L1 |
| muse-glimmer-1.5-30b-ud-q5_k_xl | match | 5.24 s | da37b52d6e9a... | 0.00 MiB / L1 |

## Final checkout status

The primary checkout remained clean on `main` (`2b01b80b7fd5890782592b9c197490c145230ddd`). `$R/tree` had zero tracked changes and only the untracked Gate 3 compatibility JSON (plus gitignored `models/` and `.build/`).

```text
$R/tree  git status --porcelain
?? docs/compat-reports/1.29.0-2026-12-25-macos-gemma-4-e4b-qat.json
```
