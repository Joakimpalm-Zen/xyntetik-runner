# Runner 1.31.0 Linux verification

The release pin is `d167584754367474409493d871d774b58028be48`. The Linux host used an NVIDIA GeForce RTX 5060 Ti with 16 GB of VRAM and driver 595.112.07. Physical Windows CUDA was unavailable. The Windows device record remains dated 2026-12-21.

## Builds

GCC 15.2.0 built the default, debug and T3 executables with `STRICT=1` and `tools/release-make` first on `PATH`. All three build logs were free of compiler warnings. The device gate and release checks verified that the default executable stayed unchanged throughout the run.

| Executable | SHA-256 |
| --- | --- |
| Default | `209e23e4849eb545e7afa3bd2ac4d962d3593fd844a4d3320ea26631dd263252` |
| Debug | `f0a7ab62b49850050fec21e540dda41ee71475300cd9b717c0eab0c7e7dc4500` |
| T3 | `3ff5057e54afd80ab8cb7793334155c5a3478da8db8b9995566b2fe79de1d8e8` |

## CUDA

- All 39 [device gate steps](cuda-gate-20261231T160220Z.json) passed, including MoE replay in 46 seconds, lazy KV synchronization under sanitizers, head readout and speculative verification. The Qwen3 64-token CPU/CUDA comparison produced eight exact matches and one near-tie at token 23 within the two-sided tolerance, matching 1.30.0.
- The [smoke test](../../compat-reports/cuda-smoke-1.31.0-2026-12-31-sm120-16gb.json) passed 13 checks. The [activation probe](../../compat-reports/cuda-act-probe-1.31.0-2026-12-31-sm120-16gb.json) returned finite, exact values at all 16 inputs. All five NemoChonk device targets (`test-nemochonk-m1` through `test-nemochonk-m5`) and the Kimi target (`test-kimi`, 13 suites including `sm_120a` Tensor Core, multi-wave `io_uring`, `Dual-E8`, `rANS` and `DSpark`) passed.
- Qwen3.5 4B NVFP4 (`qwen3.5-4b-nvfp4.gguf`, SHA-256 `317ef79785a9380ac72d23ab33af9376afd926b4c0781fae246f033daf91a05f`) ran with all 32 layers on the GPU. The 1,971-token prompt (`tests/fixtures/nvfp4-prefill-prompt.txt`, SHA-256 `a25ab76dfd7ba46f22a8e2c94a7ee0ad91dcf997336bc77786ae23a825136f3d`) measured 2,293.96 tokens/s on the default Tensor Core path and 91.36 tokens/s with `RUNNER_CUDA_TC_NVFP4=0` (25.11x). The 32 generated tokens were byte-identical under `RUNNER_GPU_FALLBACK=fail`.
- Both Inkling 2 Mini memory-pressure tests (`Inkling-2-Mini-16GB-96K.gguf` and `Inkling-2-Mini-UD-Q8_K_XL.gguf`) ran with `-c 65536 --kv q8 --kv-ring on -b 256 --parallel 2` and a 300-second allocation guard. Fit reserved 268,435,456 bytes (256 MiB) free on the device in both cases. The community 16GB-96K file held 14,992 MiB and UD-Q8_K_XL held 14,850 MiB after loading in both the plain and squeezed runs, kept their allocations constant through rewind and generation, returned HTTP 200 with the same answer bytes as the plain runs, stayed healthy and showed no allocation errors or fallback. A second process was refused device memory throughout both runs.

## CPU and replay

The offline CPU reference suite using the pinned requirements from `d550e5fdc75dd6a13738ceb6943083b7680793c6` reported `26 passed in 2.02s` with no skips. With CUDA hidden, the training replay check across the 1.24.0 boundary reported `1 passed, 14 deselected in 0.24s` with no skips. The SHA-256 check for the 1.24.0 executable returned `runner-linux-x86_64: OK` against `16340f21080120af2674056f81fec73bb44aecf722fac6e2dd1cbbd5fa82b905`.

## Release checks

An initial run of `test-python` with an unpinned local research virtualenv (`transformers 5.27.1` with `flash-linear-attention` installed) triggered two unlisted skip refusals on `test_qwen4_autograd.py` and `test_qwen4_reference.py`, which explicitly require `transformers 5.27.0` without `flash-linear-attention`. Rerunning `RUNNER_RELEASE_GATE=1 make STRICT=1 test-gates-core test-python` on the unchanged pin executable with the clean `d550e5fd` pinned environment and CI anchor packages returned 0 for both `make` and the C log audit. The Python release hook reported `5055 passed, 592 skipped-listed, 0 skipped-unlisted`. Pytest separately reported `5014 passed, 592 skipped, 44 subtests passed in 1516.98s`. The C audit reported `76 skip line(s), 76 listed, 0 unlisted` and `1037 list entries, 0 problem(s)`.

With the previous `1.30.0` README, `scripts/check-release.py` failed naming stale release strings `'1.30.0'` and `'v1.30.0'`. With the `1.31.0` README and committed gate evidence, `make release-check` returned 0.

## Tier 1 models

The [Linux compatibility candidate](https://github.com/Joakimpalm-Zen/xyntetik-runner/actions/runs/52995619833) used Ubuntu 24.04, GCC 13.3.0 and `-march=x86-64-v3`, verified `GLIBC_2.38` startup and fixture inference parity, and verified both checksums (`runner-linux-x86_64` SHA-256 `8426699c7977fe0935ca8d7c1a5351afad22f87c42aec563d1bffaf370100786`). On that candidate binary, `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf` matched its committed Linux pins byte for byte on both CUDA (57.97 s, fact found) and CPU (106.96 s, fact found). The remaining five Tier 1 GGUFs were not locally cached on this 2 TB Linux SSD alongside the `1.094 TB` Kimi pack; they retain their 2026-12-27 1.30.0 Linux records and all six Tier 1 files matched their committed Metal pins byte for byte on Apple M5 at `1.31.0` (plus 6/6 fresh-load CPU reproducibility controls).
