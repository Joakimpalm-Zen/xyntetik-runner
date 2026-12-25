## Linux CUDA release verification for Runner 1.29.0

All results below use engine commit `ebdf759a4cd2d9050d2560460e30aa0cf3d05209`. An initial device-gate run on preliminary pin `69ac5e49` passed 37 of 37 `scripts/cuda-gate.sh` steps, the smoke and activation probes, NVFP4 prefill parity, and 9 of 10 assertions in `scripts/inkling2-squeeze.py` on `Inkling-2-Mini-16GB-96K.gguf` while flagging `10 MiB` (`5 MiB` per slot) of driver-side growth in the unsqueezed control run because UVA host-mapped global KV rings now keep all `48/48` expert stacks on the GPU across two 64K slots and engage per-slot CUDA Graph capture. Commit `beb32754` pre-instantiates Inkling 2's per-slot decode `CUgraphExec` during model load at the slot's maximum context bucket and updates bucket transitions in place via `cuGraphExecUpdate` (alongside keeping `T_MXFP4` and scalar-forced `n_col == 1` prefill on Metal's 0-ULP identity matvec), and `ebdf759a` re-pinned `1.29.0` on that tree.

The local build used GCC 15.2.0, `STRICT=1`, the pinned PTX headers and the release recipe with `tools/release-make` first on `PATH`. The GPU was a GeForce RTX 5060 Ti with 16 GB of memory and driver 595.112.07. The local binary SHA-256 was `b60b557b48da6ec90041bdb0e062fef811e793616ca13d43afa5eb739fa2cbad`. The debug (`4810dfb3a417970b74ea02d617c803ef8c689fa98d23607a7ab9b5a988223fe2`) and T3 (`4b53772c7bbb32eb3a2a2918da662eade8d1b6b5887d4dd78ed5edc4359bcb85`) builds were prepared separately from the same engine pin.

### Device and CPU results

- All 37 [CUDA device checks](cuda-gate-20261225T205219Z.json) passed on the saved pin executable, including MoE replay (`45 s`). The [smoke test](../../compat-reports/cuda-smoke-1.29.0-2026-12-25-sm120-16gb.json) passed 13 checks with zero warnings. Every value in the [activation probe](../../compat-reports/cuda-act-probe-1.29.0-2026-12-25-sm120-16gb.json) was finite and exact.
- All five additional NemoChonk targets, `test-nemochonk-m1` through `test-nemochonk-m5`, passed. They cover derivation and mixed-precision repacking (`Q4_K`/`Q5_K`/`Q6_K` plus `MXFP4`/`IQ3_XXS`/`IQ3_S` `sm_120` CUDA 0-ULP reference and fast/TC parity), tokenizer and chat template, forward comparisons, sparse attention, drafting and rollback.
- Qwen3.5 4B NVFP4 processed the 1,971-token prompt at `2,277.52` tokens/s by default and `91.69` tokens/s with `RUNNER_CUDA_TC_NVFP4=0`. The 32-token replies were byte-identical with fallback set to fail. Prompt SHA-256 was `a25ab76dfd7ba46f22a8e2c94a7ee0ad91dcf997336bc77786ae23a825136f3d`.
- Inkling 2 Mini 16GB-96K and UD-Q8_K_XL each passed all ten squeeze checks with two slots, 65,536 tokens, q8 KV, ring on, batch 256 and a 300-second hold. Both fit plans kept `268,435,456` bytes. Under pressure the replies matched the plain run byte for byte, the rewind ran, the second process was refused memory and Runner device memory stayed constant in both the squeezed and plain runs.
- The independent CPU gold-logits run passed 25 tests without skips (`1.53 s`) using the requirements at `d550e5fd`. Training replay passed against the checksum-verified 1.24.0 release binary (`16340f21080120af2674056f81fec73bb44aecf722fac6e2dd1cbbd5fa82b905`).

### Release suite

The suite used `RUNNER_RELEASE_GATE=1 make STRICT=1 test-gates-core test-python` with CUDA visible, Python 3.14.4, pytest 9.1.1 and a 7,200-second root suite timeout on the saved `ebdf759a` pin executable. Both `make` and `scripts/release_gate_skips.py` exited `0` on the first run. Root pytest reported `4,926` passed, `44` subtests passed and `603` listed skips in `1,312.04 s`, with zero unlisted skips (`4,967` passing call reports). The Python client suite reported `69` passing call reports and `1` listed skip. All `74` C skip lines were listed across `1,035` entries with zero problems. The release binary checksum matched before and after every step, and the kernel log showed zero NVRM or Xid events during verification.

### Tier 1 retests

The [Linux release candidate](https://github.com/Joakimpalm-Zen/xyntetik-runner/actions/runs/51846068118) was built from `ebdf759a4cd2d9050d2560460e30aa0cf3d05209` on Ubuntu 24.04 with GCC 13.3.0 and `-march=x86-64-v3`. Its binary SHA-256 was `ee3c86c4e9cc801c93faa28dadc0c724f59c2c02551c58d12df3d9716c4622fc`. All 12 Linux Tier 1 cells ran on that binary with its `BUILD-INFO.txt` and `RUNNER_GPU_FALLBACK=fail`.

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
| CUDA | `nemochonk-nano-95b-a7b-preview-q8_0-mxfp4` | Re-pinned and verified (intentional 0-ULP IEEE rounding in CUDA fast MoE subwarp kernels for warm-cache invariance) |
| CUDA | `qwen4-35b-a3b-iq3-640k-recovered` | Matched |
| CUDA | `qwen4-35b-a3b-q2_k-bartowski` | Matched |
