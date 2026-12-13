# Runner 1.25.1 macOS gate record

Status: PASS. The complete corrected full Step 1 and all ordered macOS device gates passed. The original full run remains recorded separately as failing.

## Provenance

- Source pin: `e9033499e22744260e2d948b90a721d7a60a34e9`.
- Focused harness: `8c4f50c3821a58be5f5b5617f4a141a2aff84543`. Full corrected harness: `0f8cdcd4b0b1ef1f8202cbfd1e0be643311d8016`, using `XR_T3_TEST_BIN` with the old setting unset. Only eight tests/scripts files were overlaid after clean-pin binaries were built. No engine, Makefile or Python client change.
- Apple M1, 8 GiB RAM, macOS 27.0.1, Apple clang 21.0.0. Strict default, T3 and sanitizer builds reported zero compiler warnings.
- The draft release remains under coordinator review. No push, merge, tag or PR-state change was performed for this verification.

Binary SHA-256 values:

- default: `7ff599c58adc2aa07e4f360be76e5b5cda596eafde251f57177698bb4fc15a75`.
- t3: `8846bbdfb59a86e54d68d1c692e8d823ddc3ae39c4a7145bbaf6d70eba1309c1`.
- debug: `91021ed4913d7f0d69258a05c8738cb7c491a62fe7d22c55145c781c131c4fba`.

## Preparation and guard

There were zero open scheduled-ci-red issues at preflight. The cut commit had no failed CI checks. The real models directory used hard links, with all three files checked against the checklist:

- `models/gemma-4-E4B_q4_0-it.gguf`: 5,154,941,280 bytes; SHA-256 `676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee`.
- `models/SmolLM2-135M-Instruct-Q8_0.gguf`: 144,811,360 bytes; SHA-256 `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`.
- `models/SmolLM2-360M-Instruct-IQ3_XS.gguf`: 218,674,080 bytes; SHA-256 `c8182ac657e26aa2d7d2ab93fad4f38c7c28c5436e9c69cfdf8dbe1a902ef2c0`.

The guard sampled swap and pressure every 15 seconds. Initial swap was 1,855.56 MiB; peak rise was 0 MiB; maximum pressure was level 1. No level 2 warning or level 4 critical sample occurred. The stop threshold was a 1,500,000,000-byte rise over each run's start, or critical pressure. No run was stopped by the guard.

## Step 1 and corrected harness

Original `RUNNER_RELEASE_GATE=1 make STRICT=1 test` on the clean pin: exit 2. Client Python: 56 passed, zero skips. Root pytest: `14 failed, 4270 passed, 246 skipped, 4 errors, 44 subtests passed`. Release-gate summary: 4,311 passed reports, 246 listed skips, 18 unlisted skips. All 14 failures and four setup errors were unlisted-skip refusals, rather than engine or numerical failures.

The original C checker exited 1: 64 skips, 63 listed and one unlisted. It carried stale command context for the raw-PTX skip emitted by `scripts/check-generated.py`.

With the corrected harness and the same clean-pin default, T3 and sanitizer binaries, the focused suite passed: `254 passed, 11 skipped, 40 subtests passed in 104.69s`. Release-gate summary: 291 passed reports, 11 listed skips, zero unlisted skips. The scope was canon gaps, hostile geometry, Inkling KV, training replay, training segments, release-skip checks and CI contracts. The 16 flavor-dependent cases now ran; the two platform-specific cases are correctly listed.

The corrected checker passed the retained C/batch prefix: 64 skips, 64 listed, zero unlisted. The corrected checker still rejects the original full failed log. The original raw log is retained unchanged and privately. The complete corrected rerun is recorded below.

## Corrected full Step 1

The complete `RUNNER_RELEASE_GATE=1 make STRICT=1 test` passed with harness `0f8cdcd4` and the clean pin binaries. `XR_T3_TEST_BIN` selected the preserved canonical binary, `RUNNER_COPY_FROM` preserved the default pin runner, and the old `RUNNER_TEST_T3_BIN` setting was unset.

- Make exit: 0. Total elapsed: 1,579.5 seconds.
- Root pytest: `4287 passed, 248 skipped, 44 subtests passed in 1027.80s`.
- Root release-gate summary: 4,328 passed reports, 248 listed skips, zero unlisted skips.
- Python client: 56 passed, zero skipped.
- C skip checker exit: 0; 64 skips, 64 listed, zero unlisted; 533 list entries, zero problems.
- Compiler warnings: 0. Starting swap: 1,855.56 MiB; peak rise: 0 MiB; maximum pressure: level 1; no guard stop.
- The default, canonical and sanitizer pin binary SHA-256 values above remained unchanged. The real fixture sizes and checksums were reverified after all gates.

An earlier corrected attempt was stopped after 87.1 seconds to replace the test-only environment setting with `XR_T3_TEST_BIN`. It is archived as an operator-requested restart, not a memory-guard event. The focused result remains tied to its original harness SHA. The original full failed run remains unchanged and is not reclassified as passing.

## Ordered macOS gates

- Conformance: `576 passed in 58.48s`, zero skips. OpenAI, Anthropic and AI SDK dependencies were present; AI SDK installation used `npm install --ignore-scripts`.
- Gemma CPU compat matrix: file checksum, load and chat passed; complete=true. The report names `loaded models/gemma-4-E4B_q4_0-it.gguf`, with no home-directory path. Report SHA-256: `0a7abf11edea8b61c67ffbb2a69ecf5288667d1091ba467e6c81a2f7f411de20`.
- Local candidate-content release-check, using the folded candidate changelog and sanitized compat report, named only the pending full CUDA receipt. The stale README scan rejected version 1.25.0 with exit 1; the current version had no stale-version error. Branch-wide release-check with both receipts was reported passing separately.
- Metal soak: `soak: 0 finding(s) in 185.6 s; device memory measured (phys_footprint)`; private output path omitted. Identity 100/100. Cancellation counts: close-prefill 20 (20 landed), id-prefill 20, close-decode 20, id-decode 20, late counts 0/0. Concurrent requests 580/580 HTTP 200, zero mismatches and invalid replies.
- Real-file tolerance: all five cases passed the existing absolute bounds. No bound was changed. Matvec twin refusals: 0.

| Case | max absolute dlogit | Absolute bound |
|---|---:|---:|
| mv-q8 | 0.00542855 | 0.608 |
| attn-coop | 0.00641823 | 0.798 |
| attn-coop-q8 | 0.150784 | 1.48 |
| attn-chunk | 0.00764185 | 0.406 |
| attn-gqa | 0.00764185 | 0.406 |

- Canonical T3 Metal suite: exit 0 in 223.0 seconds; zero compiler warnings. Both default and T3 runs of the release-gated Qwen4 target passed native CPU-only LoRA admission and seven pytest cases, with zero skips or deselections.

T3 compact-cache identity details on the generated OLMo2 head-32 GQA fixture:

KV q8:

```text
  before the replay: 5.16e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5647 differ, mean|dlogit| 2.3e-07 = 5.16e-08 of mean range 4.47 (limit 1e-05), worst 1.43e-06
```

KV k8v4:

```text
  before the replay: 5.04e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5650 differ, mean|dlogit| 2.27e-07 = 5.04e-08 of mean range 4.5 (limit 1e-05), worst 1.43e-06
```

KV fp4:

```text
  before the replay: 5.08e-08 of mean range (printed, not gated); below, the device against the CPU's replay
  6216 logits over 24 positions | 5627 differ, mean|dlogit| 2.3e-07 = 5.08e-08 of mean range 4.52 (limit 1e-05), worst 1.31e-06
```

## Scope and retained evidence

Raw logs remain private. The sanitized compatibility report and macOS device row are provided separately. Linux CUDA, pinned CPU gold-logits and previous-release Linux CPU replay are separate receipts. Windows CUDA hardware validation was waived for this release. The original failed full Step 1 is not relabelled as a pass. A separate complete corrected full run passed as recorded above.
