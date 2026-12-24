## Linux CUDA release verification for Runner 1.28.0

All results below use engine commit `9ad47a8fcc4f21bb59489a9a3d19e8d58f75b318`. An initial device-gate run passed 36 of 37 steps and flagged `tests/test_batch_truth.py`'s multi-type CUDA decline fixture because `Q2_K` gained width-classed CUDA microbatch twin kernels (`k_gemvb_q2_K_x4`, `k_gemvb_q2_K_x8`, `k_gemvb_q2_K_x16`) in `8c049858` and now engages continuous batching on CUDA. Test-only commit `552fbc11` updated that fixture to verify `Q2_K` continuous batching on CUDA and use `IQ4_NL` alongside `IQ1_M` for the multi-type decline check, with no changes under `src/` or `Makefile`.

The local build used GCC 15.2.0, `STRICT=1`, the pinned PTX headers and the release recipe with `tools/release-make` first on PATH. The GPU was a GeForce RTX 5060 Ti with 16 GB of memory and driver 595.112.07. The local binary SHA-256 was `5110a42d117633a568d253b03c4eba756690f96f5a74dfacb298073ba1f81c00`. The debug (`b1b429a6a32aa59aeb28928d813c19c2bacfa95873aadff3370dc638074546b6`) and T3 (`5b4be4c4b4197e2a912116744c55c91d89b7235b5e3fe28a7ad75ef2a2044d5f`) builds were prepared separately from the same engine pin.

### Device and CPU results

- All 37 [CUDA device checks](cuda-gate-20261224T194422Z.json) passed on the saved pin executable, including MoE replay (`44 s`). The [smoke test](../../compat-reports/cuda-smoke-1.28.0-2026-12-24-sm120-16gb.json) passed 13 checks with zero warnings. Every value in the [activation probe](../../compat-reports/cuda-act-probe-1.28.0-2026-12-24-sm120-16gb.json) was finite and exact.
- All five additional NemoChonk targets, `test-nemochonk-m1` through `test-nemochonk-m5`, passed. They cover derivation and repacking, tokenizer and chat template, forward comparisons, sparse attention, drafting and rollback.
- Qwen3.5 4B NVFP4 processed the 1,971-token prompt at 2,271.38 tokens/s by default and 91.71 tokens/s with `RUNNER_CUDA_TC_NVFP4=0`. The 32-token replies were byte-identical with fallback set to fail. Prompt SHA-256 was `a25ab76dfd7ba46f22a8e2c94a7ee0ad91dcf997336bc77786ae23a825136f3d`.
- Inkling 2 Mini 16GB-96K and UD-Q8_K_XL each passed all ten squeeze checks with two slots, 65,536 tokens, q8 KV, ring on, batch 256 and a 300-second hold. Both fit plans kept 268,435,456 bytes. Under pressure the replies matched the plain run byte for byte, the rewind ran, the second process was refused memory and Runner device memory stayed constant.
- The independent CPU gold-logits run passed 25 tests without skips using the requirements at `d550e5fd` with torch 2.14.0 and transformers 5.27.0. Training replay passed against the checksum-verified 1.24.0 release binary (`16340f21080120af2674056f81fec73bb44aecf722fac6e2dd1cbbd5fa82b905`).

### Release suite

The suite used `RUNNER_RELEASE_GATE=1 make STRICT=1 test-gates-core test-python` with CUDA visible, Python 3.14.4, pytest 9.1.1 and a 7,200-second root suite timeout on the saved `9ad47a8f` pin executable. An initial run at `552fbc11` passed all 74 C skips, 55 Python client tests and 4,924 root tests while flagging four new macOS-only grouped-projection cases in `tests/test_metal_qwen4.py` that lacked `linux:cuda, win32:cuda` entries in `tests/release-gate-skips.txt`. Commit `73f43e44` listed those four platform skips while keeping them active on `darwin:metal`.

On `73f43e44`, `make` and the C skip audit both exited 0. Root pytest reported 4,924 passed, 44 subtests passed and 603 listed skips, with zero unlisted skips (`4,965` passing call reports). The Python client reported 55 passed and 1 listed skip. All 74 C skip lines were listed across 1,035 entries with zero problems. The release binary checksum matched before and after every step, and the kernel log showed no NVRM or Xid events during verification.

### Tier 1 retests

The [Linux release candidate](https://github.com/Joakimpalm-Zen/xyntetik-runner/actions/runs/51651524255) was built from `9ad47a8fcc4f21bb59489a9a3d19e8d58f75b318` on Ubuntu 24.04 with GCC 13.3.0 and `-march=x86-64-v3`. Its binary SHA-256 was `77a61b53443e17eb5b1e47d7f775d4dd5d3e53640a6df44abf29623684fcfd16`. All 12 Linux Tier 1 cells ran on that binary with its `BUILD-INFO.txt` and `RUNNER_GPU_FALLBACK=fail`.

| Backend | Model | Result |
|---|---|---|
| CPU | `inkling-2-mini-selective-q6_k-expiq3_xxs-mix` | Matched |
| CPU | `inkling-2-mini-selective-q6_k-expnvfp4-mix` | Matched |
| CPU | `muse-glimmer-1.5-30b-ud-q5_k_xl` | Matched |
| CPU | `nemochonk-nano-95b-a7b-preview-q8_0-mxfp4` | Matched |
| CPU | `qwen4-35b-a3b-iq3-640k-recovered` | Matched |
| CPU | `qwen4-35b-a3b-q2_k-bartowski` | Matched |
| CUDA | `inkling-2-mini-selective-q6_k-expiq3_xxs-mix` | Matched |
| CUDA | `inkling-2-mini-selective-q6_k-expnvfp4-mix` | Matched |
| CUDA | `muse-glimmer-1.5-30b-ud-q5_k_xl` | Matched |
| CUDA | `nemochonk-nano-95b-a7b-preview-q8_0-mxfp4` | Re-pinned and verified (intentional CUDA device routing and `sm_120` Tensor Core prefill reduction order) |
| CUDA | `qwen4-35b-a3b-iq3-640k-recovered` | Matched |
| CUDA | `qwen4-35b-a3b-q2_k-bartowski` | Re-pinned and verified (intentional CUDA device routing and grouped Tensor Core MoE reduction order) |
