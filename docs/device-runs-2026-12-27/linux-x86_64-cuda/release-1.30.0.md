# Runner 1.30.0 Linux verification

The release pin is `e8d4623a49e4ad082d38275fe9016be8e895c695`. The Linux host used an NVIDIA GeForce RTX 5060 Ti with 16 GB of VRAM and driver 595.112.07. Physical Windows CUDA was unavailable. The Windows device record remains dated 2026-12-21.

## Builds

GCC 15.2.0 built the default, debug and T3 executables with `STRICT=1` and `tools/release-make` first on `PATH`. All three build logs were free of compiler warnings. The device gate checked that the default executable stayed unchanged.

| Executable | SHA-256 |
| --- | --- |
| Default | `38242120162f200a743e2cf7fb847db04b0d044db6b2a11251f7722a05d8bb48` |
| Debug | `ebe1c93f1f8dfadc7534d06d58198be77c1aafe5c4181b61dc3f656985983dfc` |
| T3 | `421a04d4a362562489f0d67cc15fdf46fed53ee6287b2baf5b6f9c87ea9aa15b` |

## CUDA

- All 39 [device gate steps](cuda-gate-20261227T223920Z.json) passed, including MoE replay in 46 seconds, lazy KV synchronization under sanitizers, head readout and speculative verification. The Qwen3 64-token CPU/CUDA comparison produced eight exact matches and one near-tie within the two-sided tolerance. The separate 128-token comparison of the merged source at `20aeaf23` and the earlier build at `da513057` produced the same reports, including the same near-tie at token 23.
- The [smoke test](../../compat-reports/cuda-smoke-1.30.0-2026-12-27-sm120-16gb.json) passed 13 checks. The [activation probe](../../compat-reports/cuda-act-probe-1.30.0-2026-12-27-sm120-16gb.json) returned finite, exact values at all 16 inputs. All five NemoChonk device targets passed.
- Qwen3.5 4B NVFP4 ran with all 32 layers on the GPU. The 1,971-token prompt measured 2,306.21 tokens/s with the default tensor-core path and 90.91 tokens/s with `RUNNER_CUDA_TC_NVFP4=0`. The 32 generated tokens were byte-identical. The prompt was `tests/fixtures/nvfp4-prefill-prompt.txt`, SHA-256 `a25ab76dfd7ba46f22a8e2c94a7ee0ad91dcf997336bc77786ae23a825136f3d`. This was a single paired run on a desktop with no competing inference job.
- Both Inkling 2 Mini memory-pressure tests used `-c 65536 --kv q8 --kv-ring on -b 256 --parallel 2` and a 300-second allocation guard. Fit reserved 268,435,456 bytes in both cases. The community 16GB-96K file held 14,672 MiB and UD-Q8_K_XL held 14,658 MiB after loading. Both servers kept their allocations constant through rewind and generation, returned HTTP 200 with the same answer bytes as the plain run, stayed healthy and showed no new allocation errors or fallback. A second process could not reclaim GPU memory during either run.

## CPU and replay

The offline CPU reference suite using the requirements from `d550e5fdc75dd6a13738ceb6943083b7680793c6` reported `25 passed in 3.08s` with no skips. With CUDA hidden, the training replay check across the 1.24.0 boundary reported `1 passed, 14 deselected in 0.27s` with no skips. The SHA-256 check for the 1.24.0 executable returned `runner-linux-x86_64: OK` against `16340f21080120af2674056f81fec73bb44aecf722fac6e2dd1cbbd5fa82b905`.

## Release checks

With CUDA visible, both `RUNNER_RELEASE_GATE=1 make STRICT=1 test-gates-core test-python` and the C log audit returned 0. The Python release hook reported `5036 passed, 592 skipped-listed, 0 skipped-unlisted`. Pytest separately reported `4995 passed, 592 skipped, 44 subtests passed in 1523.75s`. The C audit reported `76 skip line(s), 76 listed, 0 unlisted` and `1037 list entries, 0 problem(s)`.

With the previous README, `make release-check` returned 2 and printed `release-check: README contains stale release string '1.29.0'`. With the 1.30.0 README at `bf087ad1`, it returned 0.

## Tier 1 models

The [Linux compatibility candidate](https://github.com/Joakimpalm-Zen/xyntetik-runner/actions/runs/52180833272) used Ubuntu 24.04, GCC 13.3.0 and `-march=x86-64-v3`. Its binary SHA-256 was `4dc87672ec7d873ac3d2344609920939533b2321066e0ff5d2f19c09a51c450e`. Both files in the candidate checksum list verified. Each smoke result cites the candidate's build information. All six CPU answers matched their previous pins. CUDA reproduced both Inkling answers, the Qwen4 IQ3 answer and the Muse answer. All twelve replies included the expected fact.

Two CUDA answers changed. The 1.29.0 release reproduced each previous pin. Three independent 1.30.0 runs for each file produced the same new reply, and asking for the five leading token scores preserved the output. Both releases agreed byte for byte with `-b 1`. The standard settings use `-b 64`. The margins below compare each release's chosen token with the other release's choice at the first differing position, counted from zero.

| File | Position | 1.29.0 margin (nats) | 1.30.0 margin (nats) | Controlled comparison |
| --- | ---: | ---: | ---: | --- |
| Qwen4 Q2_K | 2 | 0.013729 | 0.079441 | `3124d19f` matched the old answer and `d4cbda29` matched the new one. Disabling only the small-batch MoE tensor-core path in a diagnostic build of the pin restored the old answer. Disabling only its dense counterpart preserved the new answer. |
| Nano Q8_0 MXFP4 | 43 | 0.071423 | 0.195339 | `21d66a10` matched the old answer. Disabling only the grouped tensor-core prefill for the warm expert bank in that revision reproduced the new answer. The current elastic pool keeps this bank off that grouped path. |

The Qwen4 answer begins with Mercury and Venus in order and reaches the configured 48-token limit. The Nano answer lists all eight planets in order and stops normally. The standard smoke test checked both answers again after replacing their previous references. Diagnostic executables were used only to isolate the changes. The pins and comparisons use the checksum-verified compatibility candidate.
