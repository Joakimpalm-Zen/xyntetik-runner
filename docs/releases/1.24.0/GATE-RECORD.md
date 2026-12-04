# 1.24.0 gate record

## macOS gates (an Apple M1, 8 GB; macOS 27.0.1; Apple clang 21.0.0; the project venv's Python 3.14.8)

All five gates pass on the pin `96d0ad51`. Gates 1 to 3 ran on `96d0ad51`, and the soak on `f8a1cd7b`, which adds
only the compat report. release-check ran at `3f9a19cc`, the same report commit re-applied on top of the fold and
the CUDA records.

**The pin moved** from `aab18b8d` to `96d0ad51` for a test fix (#1126). Under `src/` it changes comments only;
the rest is the test, checklist and script edits. Every macOS gate ran again on the new pin. The first pin's macOS
results are summarized below.

- `1ebff501` adds the changelog fold, the Linux CUDA evidence and release-notes edits to `96d0ad51`. Its `src/`
  tree is the pin's (`da37febb`).
- The compat report commit (`f8a1cd7b` on `96d0ad51`) was re-applied on top of `1ebff501` as `3f9a19cc`, with the
  same diff and the same report file (SHA256 `aca3e081...`).
- The gates ran in the checklist's order, one at a time, in a fresh worktree on the pin. `./runner --version`
  reads `runner 1.24.0`. Each build states its commit with `RUNNER_BUILD_DIRTY=0`.
- A memory guard read `vm.swapusage` and the pressure level every 15 s under the checklist's rule: stop on a swap
  rise over 1.5 GB or at level 4, log level 2. No gate was stopped.

1. **`make -j2 STRICT=1 test PYTEST_WORKERS=4`: pass.**
   - Built at `96d0ad51`.
   - Root pytest: 3,895 passed, 317 skipped, 44 subtests passed, 5 warnings.
   - 0 compiler warnings, 706 s (pytest 265 s).
   - Swap used at the start: 1,901 MB. Peak rise: 0 MB. Level 1 at all 46 readings.
   - **The 5 warnings** are one Python 3.14 DeprecationWarning, `forkpty()` in a multi-threaded process, as in 1.23.0.
   - **The 317 skips:**
     - 203 need a CUDA device;
     - 35 need llama.cpp's quantize and imatrix tools;
     - 27 are fit cases with no answer for the file;
     - 13 are Linux-only and 5 Windows-only;
     - 12 need torch;
     - 9 need the sanitizer build;
     - 6 need a T3 build;
     - 2 are carried by the clef fixture;
     - 5 needed SmolLM2-135M, which this worktree's `models/` did not hold at first.
   - Those last 5 ran after the model was hard-linked in, at `3f9a19cc`. `tests/test_draft_lookup.py` and
     `tests/test_kld_compare.py` gave 39 passed and 1 skipped (an OS self-connect case), in 17 s.
2. **Conformance: 539 passed, 0 skipped,** in 55 s of tests (90 s in all).
   - The openai (3.46.0) and anthropic (2.6.0) SDKs were present in the venv.
   - The AI SDK packages (`ai` 7.0.48, `@ai-sdk/openai` 3.0.0, `zod` 4.1.8, the versions in `tests/aisdk/package.json`)
     were copied into `tests/aisdk` for the run, not installed or committed, so nothing skipped.
   - Swap rise 0 MB, level 1 throughout.
3. **Compat matrix on gemma-4 E4B QAT Q4_0, CPU: complete.**
   - The file rehashed to its pinned SHA256 `676c3507...` and 5,154,941,280 bytes before the window. It is
     hard-linked into a real `models/` directory. The report's `actual_sha256` equals the pin.
   - Files pass, load pass and chat pass.
   - The report reads `loaded models/gemma-4-E4B_q4_0-it.gguf` and carries no home path. It is committed as
     `3f9a19cc`.
   - 45 s. Swap rise 1 MB, level 1.
4. **release-check: exit 0 at `3f9a19cc`.**
   - The build it links states that commit, with `RUNNER_BUILD_DIRTY=0`. It took 15 s.
   - Scan proof: with README's version banner set back to `1.23.0` it reports
     `release-check: README contains stale release string '1.23.0'` and exits 2. With the pin restored it exits 0.
   - The first run, at `f8a1cd7b`, exited 2 on exactly the three records not yet on the branch: the CHANGELOG section
     for 1.24.0, 15 unfolded `changes/` entries, and the CUDA gate record.
     All three are on the branch at `1ebff501`.
   - It is run again at the head that adds this record.
5. **Serve soak on Metal (SmolLM2-1.7B Q4_K_M, as in 1.21.0 to 1.23.0): `soak: 0 finding(s) in 300.5 s`.**
   - Binary: built at `f8a1cd7b`, SHA256 `73dcf525...`.
   - Identity: 100 of 100, 0 mismatches.
   - Cancels: 20 each of close in prefill (20 landed), by id in prefill, close in decode and by id in decode,
     none too late.
   - The limit walk as expected: at the window and one token over, 400 `context_length_exceeded`. One under with one
     token asked, and a generation that runs into the window, both 200 with finish `length`.
   - 144 concurrent requests (plain, stream, schema, tool), all 200, 0 mismatches.
   - Device memory is unmeasured on Metal: the soak reads it from nvidia-smi.
   - The model-swap phase needs a second model and was not run; the checklist's command gives none.
   - Swap 1,901 MB at the start, peak rise 0 MB, level 1 at all 20 readings.

**On the first pin `aab18b8d`** (gates 1 to 3 on `aab18b8d`, the soak at `2840e40b`, its report commit):

- `make STRICT=1 test`: 3,895 passed, 317 skipped, 0 compiler warnings, 706 s, swap rise 0 MB.
- Conformance: 539 passed, 0 skipped.
- Compat: complete, 30 s.
- release-check: exit 2 on the same three records, before they reached the branch.
- Soak: `soak: 0 finding(s) in 301.4 s`, peak swap rise 123 MB, level 2 at 10 readings.
