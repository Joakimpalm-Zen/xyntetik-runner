## Linux CUDA release verification for Runner 1.27.0

All results below use engine commit `684915dbf8af341ed932db6b69bca011c67ec367`. The first candidate failed the Spark CUDA gradient check on Windows and Linux. The f16 attention backward kernel had read f32 cache rows. The replacement uses the host attention backward path for those rows and retains CUDA weight products. Results from the first candidate are excluded.

The local build used GCC 15.2.0, `STRICT=1`, the pinned PTX headers and the release recipe with `tools/release-make` first on PATH. The GPU was a GeForce RTX 5060 Ti with 16 GB of memory and driver 595.112.07. The local binary SHA-256 was `581d5de10651c4f2cd535a2538af8999ba41bb6f2c8c2f006f2375659f0206aa`. The debug and T3 builds were prepared separately.

### Device and CPU results

- All 37 [CUDA device checks](cuda-gate-20261221T102118Z.json) passed, including MoE replay. The [smoke test](../../compat-reports/cuda-smoke-1.27.0-2026-12-21-sm120-16gb.json) passed 13 checks with zero warnings. Every value in the [activation probe](../../compat-reports/cuda-act-probe-1.27.0-2026-12-21-sm120-16gb.json) was finite and exact.
- All five additional NemoChonk targets, `test-nemochonk-m1` through `test-nemochonk-m5`, passed. They cover derivation and repacking, tokenizer and chat template, forward comparisons, sparse attention, drafting and rollback.
- Qwen3.5 4B NVFP4 processed the 1,971-token prompt at 1,604.87 tokens/s by default and 90.63 tokens/s with `RUNNER_CUDA_TC_NVFP4=0`. The 32-token replies were byte-identical with fallback set to fail. Prompt SHA-256 was `a25ab76dfd7ba46f22a8e2c94a7ee0ad91dcf997336bc77786ae23a825136f3d`.
- Inkling 2 Mini 16GB-96K and UD-Q8_K_XL each passed all ten squeeze checks with two slots, 65,536 tokens, q8 KV, ring on and batch 256. Both fit plans kept 268,435,456 bytes. Under pressure the replies matched the plain run byte for byte, the rewind ran, the second process was refused memory and Runner device memory stayed constant.
- The independent CPU gold-logits run passed 25 tests without skips using the requirements at `d550e5fd` with torch 2.14.0 and transformers 5.27.0. Training replay passed against the checksum-verified 1.24.0 release binary.

### Release suite

The suite used `RUNNER_RELEASE_GATE=1 make STRICT=1 test-gates-core test-python` with CUDA visible, Python 3.14.4, pytest 9.1.1 and a 7,200-second root suite timeout. Both skip checks used the list from `b854eaea`, which accounts for the three Metal placement tests on CUDA. The device training test passed all 25 types. The dense and Spark f32 cache gradient checks passed.

Make exited 0. Root pytest reported 4,908 passed, 44 subtests passed and 599 listed skips. The Python client reported 55 passed and one listed skip. The release hook reported zero unlisted Python skips. The first C log audit flagged five new macOS-only messages. After checking the non-Metal recipes in the Makefile, the same full log was rescanned with the updated CUDA list from `92048269`. All 74 C skips were listed and the audit exited 0. The release binary checksum still matched.

A separate run of the updated slot, footprint and portability tests from `f21bcada` passed all 40 cases on the same saved executable. The binary hash matched before and after the tests. The kernel log showed no NVRM or Xid events during verification.

### Tier 1 retests

The [Linux release candidate](https://github.com/Joakimpalm-Zen/xyntetik-runner/actions/runs/50779132747) was built from the same commit on Ubuntu 24.04 with GCC 13.3.0 and `-march=x86-64-v3`. Its binary SHA-256 was `1015d75e3d3791d79a61f58044c8da64061ad8749ef31ee36732366ea93beff7`. The checks used that binary with its BUILD-INFO.txt and `RUNNER_GPU_FALLBACK=fail`.

| Backend | Model | Result |
|---|---|---|
| CPU | `inkling-2-mini-selective-q6_k-expiq3_xxs-mix` | Matched |
| CPU | `inkling-2-mini-selective-q6_k-expnvfp4-mix` | Matched |
| CPU | `olmo-3-7b-think-q8_0` | Matched |
| CPU | `qwen3-4b-runner-tooluse-lora` | Matched |
| CPU | `qwen3.8-flash-next-mtp-q8_0` | Untested here. The two-part Flash Next IQ3_S base was unavailable. The earlier recorded pass is for another build. |
| CPU | `smollm2-135m-instruct-q8_0` | Matched |
| CUDA | `inkling-2-mini-selective-q6_k-expiq3_xxs-mix` | Matched |
| CUDA | `inkling-2-mini-selective-q6_k-expnvfp4-mix` | Matched |
| CUDA | `olmo-3-7b-think-q8_0` | Matched |
| CUDA | `qwen3.8-27b-mtp-q8_0` | Matched |
| CUDA | `qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head` | Matched |
| CUDA | `smollm2-135m-instruct-q8_0` | Matched |
