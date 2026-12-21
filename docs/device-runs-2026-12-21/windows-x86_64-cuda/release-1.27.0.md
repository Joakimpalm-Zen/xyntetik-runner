## Windows CUDA release verification

The Windows release build used the pinned PTX headers, GCC 16.2.0 under MSYS2 UCRT64, the x86-64-v3 release flags and `STRICT=1`. The test device was an NVIDIA GeForce RTX 5070 with 12 GB of memory and driver 610.88. The executable built at `684915dbf8af341ed932db6b69bca011c67ec367` reported Runner 1.27.0. Its SHA-256 was `0b79f9c74633f19e5227c1a52c2640093a3d94764bc4f3faf39d3a3dde61d250`.

### Device checks

- Qwen3 0.6B Q8_0 ran with 28 of 28 layers on CUDA and fallback set to fail. The server returned HTTP 200 on the health endpoint and completed a chat request.
- All 13 [release smoke checks](../../compat-reports/cuda-smoke-1.27.0-2026-12-21-sm120-12gb.json) passed. The [activation probe](../../compat-reports/cuda-act-probe-1.27.0-2026-12-21-sm120-12gb.json) returned finite, exact values. The executable hash matched after both checks.
- CUDA training passed on the Spark and dense fixtures with f32 KV. Each reported a gradient cosine of 1.000000. The dense f16 control reported 0.999968. The earlier Spark failure with nonfinite gradients reproduced on Linux before the fix.
- Both selective Inkling 2 Mini models returned host plans with a CUDA opt-in note by default. With `RUNNER_INKLING2_CUDA=1` and 4,096 tokens, both fit with mixed device placement. The IQ3_XXS and NVFP4 variants kept 8 and 12 expert stacks on the host respectively. These were fit checks only.
- All 37 [CUDA device checks](cuda-gate-20261221T120419Z.json) passed. The script recorded its clean tools checkout `f21bcadafdad48d59f3fdb00f2c5048dd888e0c0`. The executable came from `684915db` via `RUNNER_COPY_FROM` and retained the release hash. The Windows kv-lazy-asan target runs without sanitizer instrumentation. Linux covered the instrumented target.

The public summary omits the local temporary directory path. The original summary SHA-256 was `8c50596a1615d000745b1a96c4bdeb53fa283e196ef9e2d77f7a9ba542b8eb20`.

### Test tools and release suite

All nine hostile geometry cases passed on the separate strict Clang AddressSanitizer and UndefinedBehaviorSanitizer build. Windows has no LeakSanitizer. The Python preflight used Python 3.14.10 and pytest 9.1.1. It passed 493 cases, including the independent Unicode and signature checks. All 14 slot tests passed after changing the output capture. With an unread 4 KiB pipe, the server could block while logging before it listened.

The release suite used `RUNNER_COPY_FROM` to test the saved executable. The tools checkout was at `92048269`. During compilation, the macOS-only test helper acquired the Apple preprocessor guard from `f21bcada`. This was the only file change, at 11:10:13 UTC, before the first core gate at 11:10:43 UTC and the Python suite at 11:19:55 UTC. The resulting tracked files matched `f21bcada`, with no engine source or Makefile change from the pin. The helper SHA-256 was `6d367a04383628fecba42a0f5d9c9afb7a6873908f88729a3e1b83f8f0a714a1`.

With CUDA visible and `STRICT=1` exported, `RUNNER_RELEASE_GATE=1 make test-gates-core test-python` ran serially and exited 0 in 3,468 seconds. The root suite reported 4,852 passed, 33 subtests passed and 662 listed skips. The Python client reported 54 passed and two listed skips. The C log audit exited 0 with all 81 skips listed. No unlisted skips occurred. The executable SHA-256 matched before the suite, at the beginning of the Python step and after the suite.
