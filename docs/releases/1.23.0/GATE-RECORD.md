# 1.23.0 gate record

## macOS gates (an Apple M1, 8 GB; Apple clang 21.0.0; the project venv's Python 3.14.8)

All five gates pass on the new pin `53d050a5`. Gates 1 to 3 ran on `53d050a5`; release-check, the soak and the
tier-smoke cell ran at `e3ac155a`, which adds no code over it.

**The pin moved.** The first pin was `ddf3f793`, and all five macOS gates passed on it (summary below). The sanitized
suite then found an exit-time leak on #1083's refusal path: the `--session-out` refusal returned without releasing
the model. #1100 adds that one cleanup call in `src/main.c`. `release/1.23.0` merged it from main as `53d050a5`, the
new pin, and every macOS gate ran again on it.

- `53d050a5` is the first pin's branch (through `6e5625e8`) plus #1100: one line in `src/main.c` and its `changes/`
  entry.
- `fb58513b` folds that entry into the CHANGELOG and changes no source, Makefile, script or test.
- The compat report commit (`f73d2064` on `53d050a5`) was re-applied on top of `fb58513b` as `e3ac155a`, with the
  same diff. It replaces the first pin's report at the same path; the file name carries the same date.
- The gates ran in the checklist's order, one at a time, in the same worktree, fast-forwarded to the new pin.
  `./runner --version` reads `runner 1.23.0`.
- A memory guard read `vm.swapusage` and the pressure level every 15 s under the checklist's rule: stop on a swap
  rise over 1.5 GB or at level 4, log level 2. No gate was stopped, and each ran once.

1. **`make -j2 STRICT=1 test PYTEST_WORKERS=4`: pass.**
   - Root pytest: 3,899 passed, 304 skipped, 44 subtests passed, 5 warnings.
   - 0 compiler warnings, 646 s (pytest 261 s).
   - Swap used at the start: 1,932 MB. Peak rise: 0 MB. Level 1 at all 42 readings.
   - **The 5 warnings** are one Python 3.14 DeprecationWarning, `forkpty()` in a multi-threaded process, in
     test_tray_not_raised_on_refusal, as in 1.22.0 and 1.22.1.
   - **The 304 skips** are the same list as on the first pin:
     - 191 need a CUDA device;
     - 35 need llama.cpp's quantize and imatrix tools;
     - 27 are fit cases with no answer for the file;
     - 12 need torch;
     - 12 are Linux-only and 5 Windows-only;
     - 9 need the sanitizer build;
     - 6 need a T3 build;
     - 2 are qwen4exp's CPU run under Metal;
     - 2 are fit GPU lines that need a device;
     - 2 are carried by the clef fixture;
     - 1 is an OS self-connect case.
2. **Conformance: 539 passed, 0 skipped,** in 55 s of tests (60 s in all).
   - The openai (3.46.0) and anthropic (2.6.0) SDKs were present in the venv.
   - The AI SDK packages were added to `tests/aisdk` for the run, not committed, so nothing skipped.
   - Swap rise 0 MB, level 1 throughout.
3. **Compat matrix on gemma-4 E4B QAT Q4_0, CPU: complete.**
   - Before the first pin's run, the file rehashed to its pinned SHA256 `676c3507...` and 5,154,941,280 bytes. It is
     hard-linked into a real `models/` directory. The report's `actual_sha256` equals the pin.
   - Files pass, load pass and chat pass.
   - The report reads `loaded models/gemma-4-E4B_q4_0-it.gguf` and carries no home path. It is committed as
     `e3ac155a`.
   - 30 s, with the file in the page cache from the run before. Swap rise 3 MB, level 1.
4. **release-check: exit 0 at `e3ac155a`.**
   - The build it links states that commit, with `RUNNER_BUILD_DIRTY=0`. It took 15 s, ending before the guard's first
     reading.
   - Scan proof: with README's version banner set back to `1.22.1` it reports
     `release-check: README contains stale release string '1.22.1'` and exits 2. With the pin restored it exits 0.
   - The first run, at `f73d2064`, exited 2 with one failure: `changes/` still held #1100's unfolded entry. The fold
     arrived in `fb58513b`. The soak waited for the exit 0, keeping the order.
   - It is run again at the head that adds this record.
5. **Serve soak on Metal (SmolLM2-1.7B Q4_K_M, as in 1.21.0 to 1.22.1): `soak: 0 finding(s) in 301.3 s`.**
   - Identity: 100 of 100, 0 mismatches.
   - Cancels: 20 each of close in prefill (20 landed), by id in prefill, close in decode and by id in decode,
     none too late.
   - The limit walk as expected: at the window and one token over, 400 `context_length_exceeded`. One under with one
     token asked, and a generation that runs into the window, both 200 with finish `length`.
   - 145 concurrent requests (plain, stream, schema, tool), all 200, 0 mismatches.
   - Device memory is unmeasured on Metal: the soak reads it from nvidia-smi.
   - The model-swap phase needs a second model and was not run; the checklist's command gives none.
   - Swap 1,935 MB at the start, peak rise 0 MB. Level 1 at 13 readings and level 2 at 7, logged under the rule.

**Token repair on Metal (#1049): one tier-smoke cell in compare mode, SAME.**

- The cell: `scripts/tier-smoke.py --row lfm2.5-350m-q4_k_m --backend metal`, device class `macos-arm64-metal`, on
  the `e3ac155a` build (not dirty).
- The file hashed to the row's `7e6f7264...` and 229,312,224 bytes.
- The reply matches the pin byte for byte: SHA256 `a3dd7b51...`, 138 bytes, 34 tokens, finish `stop`, and it names
  Mercury.
- The pinned reply contains neither repaired token (`python`, `Mathias`), so SAME was the expected result. The
  E-series Metal cells were not run; nothing changed for them.
- 0.61 s for the reply. Swap rise 0 MB.

**On the first pin `ddf3f793`**, recorded at `6e5625e8`, all five passed as well:

- Gates 1 to 3 ran on `20214890`; release-check, the soak and the tier-smoke cell ran at `ebb50aa4`.
- `make STRICT=1 test`: 3,899 passed, 304 skipped, 0 compiler warnings, 736 s, swap rise 0 MB, level 2 at 1 reading.
- Conformance: 539 passed, 0 skipped.
- Compat: complete, 165 s.
- release-check: exit 0, after the CUDA gate evidence (`977cc546`) reached the branch.
- Soak: `soak: 0 finding(s) in 301.2 s`, peak swap rise 352 MB, level 2 at 12 readings.
- Tier-smoke: SAME.
