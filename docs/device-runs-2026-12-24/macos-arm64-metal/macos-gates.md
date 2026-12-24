# Runner 1.28.0 macOS gate record

**All eight macOS gates passed, and all six Tier-1 Metal smoke checks matched their pins.** Gate 1 attempt 1 stopped on a single unlisted skip (`tests/test_watermark.py::test_python_siphash_is_openssls`) because default `PATH` resolved `/usr/bin/openssl` (LibreSSL 3.3.6). Gate 1 attempt 2 passed on the exact same tree and binary after placing the local OpenSSL 3.6.2 binary first on `PATH`, matching 1.27.0.

**Apple M5, 128 GB, macOS 27.0.1, arm64 Metal. Times are CET on 2026-12-24.**

The engine pin for all steps is `9ad47a8fcc4f21bb59489a9a3d19e8d58f75b318` (branch `release/1.28.0`, tree `c97aa1da899990553ff9bbe6820d4c365fd03bd7`).

The original gate record has SHA-256 `e3f3c1dab95a99e82f463f1f308231b1f25e13e40644702d0b9f7342fcd09759`. This copy removes local directory layout details.

## Fresh checkout and identity

`git fetch origin release/1.28.0` left the primary checkout untouched and clean on `main` at `2b01b80b7fd5890782592b9c197490c145230ddd`. A fresh detached worktree was created at `$R/tree` (`9ad47a8fcc4f21bb59489a9a3d19e8d58f75b318`, tree `c97aa1da899990553ff9bbe6820d4c365fd03bd7`). All three gate models were hard-linked into a real `$R/tree/models` directory and verified by SHA-256 against the checklist.

Apple clang 21.0.0 (clang-2100.3.34.2) built all three strict executables in order (`make STRICT=1 debug`, `make STRICT=1 T3=1 runner`, `make STRICT=1 runner`) with 0 compiler warnings. `./runner --version` reported `runner 1.28.0`.

| File | SHA-256 |
| --- | --- |
| runner and .build/release-pin | be23d6546bc923481637c8fad469fd624ad9f104743db34c6dee48f83ab1d800 |
| runner-debug | ce9b868f2208faa660a46c9fafa1d90bf402849db65afcaac9b83832daaff4a1 |
| .build/release-runner-t3 | 110892296236fefc6ab318471211012bc97a463edbc467698750bf72af85715b |
| caps.json (`6,807` B) | 1e57eb0dbfceae499a3ff92389f294c7d3e7f474fe735e1363d30a77093817ca |
| models/SmolLM2-135M-Instruct-Q8_0.gguf | 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83 |
| models/SmolLM2-360M-Instruct-IQ3_XS.gguf | c8182ac657e26aa2d7d2ab93fad4f38c7c28c5436e9c69cfdf8dbe1a902ef2c0 |
| models/gemma-4-E4B_q4_0-it.gguf | 676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee |

The provenance endpoint `/v1/runner/provenance` returned the following before the gates and after restoring the default runner at the end of Gate 8:

```text
{"arch": "arm64", "binary_sha256": "be23d6546bc923481637c8fad469fd624ad9f104743db34c6dee48f83ab1d800", "commit": "9ad47a8fcc4f21bb59489a9a3d19e8d58f75b318", "compiler": "Apple LLVM 21.0.0 (clang-2100.3.34.2)", "dirty": false, "os": "macos"}
```

## Release environment

Release dependencies reused the existing offline 1.27.0 directories with no downloads, installs, or upgrades. In the commands below, `$R` denotes the isolated work folder `macos-9ad47a8f`, `$D` denotes `macos-deps-127`, and `$GATE_PATH` places OpenSSL 3.6.2 and `$D/gold/bin` first on `PATH`.

- Gold venv (`$D/gold`): Python 3.14.11, pytest 9.1.1, satisfying `tests/compatibility/gold-logits-requirements.txt` (blob `f80dc4fe883a939ab51189f598593d575a52ffc2`, commit `d550e5fdc75dd6a13738ceb6943083b7680793c6`).
- SDK venv (`$D/sdk`): Python 3.14.11, pytest 9.1.1, `openai 3.74.1`, `anthropic 2.23.0`.
- Private Node/npm (`$D/node`): `node v22.24.0`, `npm 10.9.9`, with `$D/npm-prefix` and `$D/npm-cache`.
- OpenSSL 3.6.2 (`OpenSSL 3.6.2 7 Apr 2026`, `955,040` B, SHA-256 `d7ff6762801a77dd9249551741d0585f35ed7df919ee5d23f83c0d81296daa2f`): reused from another application's bundled runtime (no path recorded; identical to 1.27.0).
- Machine state before and after the run: idle, swap used `813.06 MiB`, memory pressure level `1`, zero thermal/performance warnings, free disk `766 GiB`. Every gate ran singly under a 15-second swap and pressure guard (hard-stop limits: swap rise > `1,536 MiB` or pressure level `4`). Every reading across all gates and smoke checks recorded `0.00 MiB` peak swap rise and pressure level `1`.

## 1. Strict suite and C scan

**Attempt 1 (default `PATH`, stopped and preserved as `$R/gates-macos.log`, `1,138,301` B):** With default `PATH`, `openssl` resolved to `/usr/bin/openssl` (LibreSSL 3.3.6, lacking `openssl mac`). Every C test, all 9 earlier pytest groups, C skip scan (`50 skip line(s), 50 listed, 0 unlisted`), and `5,278` of `5,279` non-skipped root-pytest cases passed (`44 subtests passed`, `248 skipped-listed`). The sole failure was the unlisted skip in `tests/test_watermark.py::test_python_siphash_is_openssls` (`exit 2`, `2,804.1 s`). No tree or binary change was made; the failure was reported and rerun authorization was obtained.

**Attempt 2 (`PATH="$GATE_PATH"` with OpenSSL 3.6.2 first, logged to `$R/gates-macos-2.log`):** Precheck confirmed `OpenSSL 3.6.2 7 Apr 2026` (SHA-256 `d7ff6762...`), `Usage: mac`, and `tests/test_watermark.py` 9/9 passed under `RUNNER_RELEASE_GATE=1` (`0.90 s`). Both `make STRICT=1 ... test` and `scripts/release_gate_skips.py` then exited `0` with `0` unlisted skips, `0` compiler warnings, `0.00 MiB` peak swap rise, pressure level `1`, and `runner` unchanged.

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
============================== 56 passed in 2.34s ==============================
release gate on darwin:metal (a release platform): 5320 passed, 248 skipped-listed, 0 skipped-unlisted (failures)
5279 passed, 248 skipped, 44 subtests passed in 1942.44s (0:32:22)
root-pytest: 1943.80s, exit 0, timeout=False
release gate (C) on darwin:metal (a release platform): 50 skip line(s), 50 listed, 0 unlisted
release gate: 1031 list entries, 0 problem(s)
```

## 2. SDK conformance

`tests/aisdk/node_modules` was copied (never moved) from the cached 1.27.0 directory into `$R/tree/tests/aisdk/node_modules`, `scripts/conformance.sh` ran offline with `$D/node/bin:$D/sdk/bin:$GATE_PATH`, and the copied directory was removed immediately afterward while leaving the original untouched. `runner` remained byte-identical to `.build/release-pin`.

Exit `0`. All `576` tests passed in `73.30 s` with zero failures or skips (one `DeprecationWarning` from the legacy OpenAI completions call in `tests/conformance/test_openai_sdk.py`).

## 3. Gemma CPU compatibility

Exit `0` (`3.58 s`). One model, one file verified (`676c3507...`), load and chat both passed with zero failures or skips. The `1,896`-byte report contains the relative `loaded models/gemma-4-E4B_q4_0-it.gguf` path and no home directory or host identifiers.

```text
48f4174be2c5d44aa69a13ed0221ade894e29e24fb122860899dcec980b00db1  docs/compat-reports/1.28.0-2026-12-24-macos-gemma-4-e4b-qat.json
```

## 4. Release check

The negative control passed `git show 684915db:README.md` (`$R/readme-127.md`) to `scripts/check-release.py` and exited `1`, rejecting the stale `1.27.0` banner, Published release line, and release string. The positive check on `README.md` at the bare pin commit (prior to CHANGELOG fold and Linux CUDA gate commit) reported only the three expected pre-cut items, with zero stale strings and a passing compatibility-report check.

Negative control (`rc=1`):

```text
release-check: README does not identify the 1.28.0 banner
release-check: README's Published release line does not name 1.28.0
release-check: README contains stale release string '1.27.0'
release-check: CHANGELOG has no section for 1.28.0
release-check: changes/ still holds 2 unfolded changelog entries (decouple.md, decouple2-cuda-overhaul.md): run python3 scripts/changelog-entries.py fold --write
release-check: no full CUDA gate recorded for 1.28.0 (CUDA classes in the ledger: windows-x86_64-cuda, linux-x86_64-cuda): run scripts/cuda-gate.sh on the pin with tools/release-make first on PATH, then commit its summary and the class's last_verified row (docs/release-checklist.md, step 4)
```

Positive check on bare pin commit (`rc=1`, expected pre-cut items only):

```text
release-check: CHANGELOG has no section for 1.28.0
release-check: changes/ still holds 2 unfolded changelog entries (decouple.md, decouple2-cuda-overhaul.md): run python3 scripts/changelog-entries.py fold --write
release-check: no full CUDA gate recorded for 1.28.0 (CUDA classes in the ledger: windows-x86_64-cuda, linux-x86_64-cuda): run scripts/cuda-gate.sh on the pin with tools/release-make first on PATH, then commit its summary and the class's last_verified row (docs/release-checklist.md, step 4)
```

## 5. Metal server soak

The pin checkout ran `scripts/soak-serve.py` against `models/SmolLM2-135M-Instruct-Q8_0.gguf` for 100 identity cycles, 20 cancel cycles, context-limit boundary checks, and 120 seconds of concurrency. Exit `0`, `0` findings, `0` skips. All `1,593` concurrent requests returned HTTP `200` with `0` mismatches and `0` invalid responses; `phys_footprint` ended at `502.1 MB` (warm `518.0 MB`).

```text
cancel 10/20 {'close_prefill': 10, 'close_prefill_landed': 10, 'id_prefill': 10, 'close_decode': 10, 'id_decode': 10, 'id_prefill_too_late': 0, 'id_decode_too_late': 0}
cancel 20/20 {'close_prefill': 20, 'close_prefill_landed': 20, 'id_prefill': 20, 'close_decode': 20, 'id_decode': 20, 'id_prefill_too_late': 0, 'id_decode_too_late': 0}
soak: 0 finding(s) in 148.7 s; device memory measured (phys_footprint); report $R/soak/report.json
```

## 6. Metal tolerance

`make STRICT=1 RUNNER_COPY_FROM=.build/release-pin test-mv-tol test-attn-tol` built cleanly with 0 warnings, `models/SmolLM2-135M-Instruct-Q8_0.gguf` verified `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`, and all five checks passed with zero skips, zero twin refusals, and zero top-1 differences across 64 positions per arm.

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

The pinned gold environment (`tests/compatibility/gold-logits-requirements.txt` at commit `d550e5fdc75dd6a13738ceb6943083b7680793c6`, blob `f80dc4fe883a939ab51189f598593d575a52ffc2`) ran offline with `CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1`. Exit `0`, zero failures or skips.

```text
============================== 25 passed in 2.87s ==============================
```

### Commands and measurements for steps 1–7

Every run recorded `0.00 MiB` peak swap rise and pressure level `1` across all 15-second samples.

```text
Start–end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
20:26:44–21:13:28 | 2804.1 | 2 | default/default | 813.06 | $R/tree  RUNNER_RELEASE_GATE=1 make STRICT=1 RUNNER_COPY_FROM=.build/release-pin XR_T3_TEST_BIN="$PWD/.build/release-runner-t3" ROOT_PYTEST_TIMEOUT=7200 PYTHON="$D/gold/bin/python" test  # attempt 1 (default PATH -> LibreSSL 3.3.6)
21:17:27–22:00:41 | 2593.6 | 0 | default/default | 813.06 | $R/tree  PATH="$GATE_PATH" RUNNER_RELEASE_GATE=1 make STRICT=1 RUNNER_COPY_FROM=.build/release-pin XR_T3_TEST_BIN="$PWD/.build/release-runner-t3" ROOT_PYTEST_TIMEOUT=7200 PYTHON="$D/gold/bin/python" test  # attempt 2 (OpenSSL 3.6.2)
22:00:41–22:00:42 | 1.0 | 0 | default/default | 813.06 | $R/tree  "$D/gold/bin/python" scripts/release_gate_skips.py --runner ./runner --c-log "$R/gates-macos-2.log"
22:01:04–22:02:19 | 75.1 | 0 | default/default | 813.06 | $R/tree  env PATH="$D/node/bin:$D/sdk/bin:$GATE_PATH" npm_config_prefix="$D/npm-prefix" npm_config_cache="$D/npm-cache" npm_config_update_notifier=false RUNNER_EXE="$PWD/runner" PYTHON="$D/sdk/bin/python" scripts/conformance.sh
22:02:19–22:02:23 | 3.6 | 0 | default/default | 813.06 | $R/tree  "$D/gold/bin/python" scripts/compat_matrix.py --runner ./runner --models-root . --gpu off --execute-checks --verify-files --model gemma-4-e4b-it-qat-q4_0 --out docs/compat-reports/1.28.0-2026-12-24-macos-gemma-4-e4b-qat.json
22:02:52–22:02:56 | 3.6 | 1 | default/default | 813.06 | $R/tree  "$D/gold/bin/python" scripts/check-release.py --readme "$R/readme-127.md" --manual MANUAL.md --tag v1.28.0 --binary ./runner --build-info "$R/scan-build-info" --commit 9ad47a8fcc4f21bb59489a9a3d19e8d58f75b318
22:02:56–22:03:00 | 3.6 | 1 | default/default | 813.06 | $R/tree  "$D/gold/bin/python" scripts/check-release.py --readme README.md --manual MANUAL.md --tag v1.28.0 --binary ./runner --build-info "$R/scan-build-info" --commit 9ad47a8fcc4f21bb59489a9a3d19e8d58f75b318
22:03:00–22:05:29 | 149.0 | 0 | default/default | 813.06 | $R/tree  "$D/gold/bin/python" scripts/soak-serve.py --runner ./runner --model models/SmolLM2-135M-Instruct-Q8_0.gguf --cycles 100 --cancels 20 --concurrent-seconds 120 --workdir "$R/soak"
22:05:29–22:05:29 | 0.5 | 0 | default/default | 813.06 | $R/tree  make STRICT=1 RUNNER_COPY_FROM=.build/release-pin test-mv-tol test-attn-tol
22:05:29–22:05:30 | 0.5 | 0 | default/default | 813.06 | $R/tree  shasum -a 256 models/SmolLM2-135M-Instruct-Q8_0.gguf
22:05:30–22:05:32 | 1.6 | 0 | default/default | 813.06 | $R/tree  ./test-mv-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --kernel k_mvf_q8_0 --require-abs
22:05:32–22:05:33 | 1.0 | 0 | default/default | 813.06 | $R/tree  ./test-attn-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --arm coop --require-abs
22:05:33–22:05:34 | 1.0 | 0 | default/default | 813.06 | $R/tree  ./test-attn-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --arm coop q8 --require-abs
22:05:34–22:05:35 | 1.0 | 0 | default/default | 813.06 | $R/tree  ./test-attn-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --arm chunk --require-abs
22:05:35–22:05:36 | 1.0 | 0 | default/default | 813.06 | $R/tree  ./test-attn-tol models/SmolLM2-135M-Instruct-Q8_0.gguf --arm gqa --require-abs
22:05:36–22:05:40 | 3.6 | 0 | default/default | 813.06 | $R/tree  env CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 "$D/gold/bin/pytest" -p no:cacheprovider -ra tests/test_gold_logits.py
```

## 8. Canonical T3 Metal suite

`make STRICT=1 T3=1 RUNNER_COPY_FROM=.build/release-runner-t3 PYTHON="$D/gold/bin/python" test-metal` passed on the first attempt (`exit 0`, `176.9 s`, `0` compiler warnings, `0.00 MiB` peak swap rise, pressure level `1`). All `278` Metal shader kernels were present (`0` skipped), KV grow passed `77` (`0` skipped), Qwen4 Metal passed `16` (`0` skipped), and iquants passed `40` (`0` skipped), with the four listed `darwin:metal` f32 KV skip lines only.

```text
Start–end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
22:05:51–22:08:48 | 176.9 | 0 | default/T3 | 813.06 | $R/tree  make STRICT=1 T3=1 RUNNER_COPY_FROM=.build/release-runner-t3 PYTHON="$D/gold/bin/python" test-metal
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
Start–end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
22:09:06–22:09:06 | 0.5 | 0 | T3/T3 | 813.06 | $R/tree  "$D/gold/bin/python" scripts/make-test-olmo2.py test-olmo2-gqa.gguf --gqa
22:09:06–22:09:07 | 0.5 | 0 | T3/T3 | 813.06 | $R/tree  "$D/gold/bin/python" scripts/make-test-olmo2.py test-olmo2-h32.gguf --head-dim 32
22:09:07–22:09:07 | 0.5 | 0 | T3/T3 | 813.06 | $R/tree  "$D/gold/bin/python" scripts/make-test-olmo2.py test-olmo2-h32-gqa.gguf --head-dim 32 --gqa
```

```text
75dbea74b26bba2656b9a80c2c609489da68b9d5567ef6037c714dbe91b25c0e  test-gpu-identity
e9038fa43735ae888cfd408fb200bce7c647076938eec0907afaea177fe6c586  test-olmo2-gqa.gguf
9d9f14a228864169fc573f1ef5c50e6197ecc2634383a16bd937331f405cf959  test-olmo2-h32.gguf
3eca2d375fb12f778c69849e21c1950938e57905962ee8e0636d8b0bf8757c21  test-olmo2-h32-gqa.gguf
```

```text
22:09:08–22:09:08  0.5s  exit 0  test-olmo2-h32-q8-7
22:09:08–22:09:09  0.5s  exit 0  test-olmo2-h32-q8-1
22:09:09–22:09:09  0.5s  exit 0  test-olmo2-h32-k8v4-7
22:09:09–22:09:10  0.5s  exit 0  test-olmo2-h32-k8v4-1
22:09:10–22:09:11  0.5s  exit 0  test-olmo2-h32-gqa-q8-7
22:09:11–22:09:11  0.5s  exit 0  test-olmo2-h32-gqa-q8-1
22:09:11–22:09:12  0.5s  exit 0  test-olmo2-h32-gqa-k8v4-7
22:09:12–22:09:12  0.5s  exit 0  test-olmo2-h32-gqa-k8v4-1
22:09:13–22:09:13  0.5s  exit 0  test-olmo2-h32-gqa-fp4-7
22:09:13–22:09:14  0.5s  exit 0  test-olmo2-h32-gqa-fp4-1
22:09:14–22:09:14  0.5s  exit 0  test-olmo2-gqa-fp4-7
22:09:14–22:09:15  0.5s  exit 0  test-olmo2-gqa-fp4-1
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

Default `runner` was restored via `make STRICT=1 RUNNER_COPY_FROM=.build/release-pin runner`, verified byte-identical to `.build/release-pin` (`be23d654...`), and re-verified via `/v1/runner/provenance`.

```text
Start–end CET | seconds | exit | runner before/after | starting swap MiB | directory and command
22:09:15–22:09:16 | 0.5 | 0 | T3/default | 813.06 | $R/tree  make STRICT=1 RUNNER_COPY_FROM=.build/release-pin runner
```

```text
{"arch": "arm64", "binary_sha256": "be23d6546bc923481637c8fad469fd624ad9f104743db34c6dee48f83ab1d800", "commit": "9ad47a8fcc4f21bb59489a9a3d19e8d58f75b318", "compiler": "Apple LLVM 21.0.0 (clang-2100.3.34.2)", "dirty": false, "os": "macos"}
```

## 9. Tier-1 Metal smoke checks (read-only)

Using the restored default `runner` (`be23d654...`) with `RUNNER_GPU_FALLBACK=fail`, `scripts/tier-smoke.py --build-origin "local build" --backend metal --out ...` (no `--pin`, no `--record`) ran sequentially across all six Tier-1 Metal rows. All six matched their committed pins (`6/6 match`, `0` mismatches, `0.00 MiB` peak swap rise, pressure level `1`). All six records reported zero fallbacks and matching reply digests.

| Row | Status | Seconds | Output SHA-256 | Swap rise / Pressure |
| --- | --- | ---: | --- | --- |
| inkling-2-mini-selective-q6_k-expiq3_xxs-mix | match | 27.15 s | 334395d32505... | 0.00 MiB / L1 |
| inkling-2-mini-selective-q6_k-expnvfp4-mix | match | 26.32 s | fe50eaa7d85e... | 0.00 MiB / L1 |
| qwen4-35b-a3b-q2_k-bartowski | match | 6.19 s | 89e097d2a9cb... | 0.00 MiB / L1 |
| qwen4-35b-a3b-iq3-640k-recovered | match | 6.42 s | 4adabaca0163... | 0.00 MiB / L1 |
| nemochonk-nano-95b-a7b-preview-q8_0-mxfp4 | match | 43.36 s | 731fb5792e53... | 0.00 MiB / L1 |
| muse-glimmer-1.5-30b-ud-q5_k_xl | match | 7.90 s | da37b52d6e9a... | 0.00 MiB / L1 |

## Final checkout status

The primary checkout remained clean on `main` (`2b01b80b7fd5890782592b9c197490c145230ddd`). `$R/tree` had zero tracked changes and only the untracked Gate 3 compatibility JSON (plus gitignored `models/` and `.build/`).

```text
$R/tree  git status --porcelain
?? docs/compat-reports/1.28.0-2026-12-24-macos-gemma-4-e4b-qat.json
```
