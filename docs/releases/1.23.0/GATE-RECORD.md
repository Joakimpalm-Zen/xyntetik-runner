# 1.23.0 gate record

## macOS gates (an Apple M1, 8 GB; Apple clang 21.0.0; the project venv's Python 3.14.8)

All five gates pass. Gates 1 to 3 ran on `20214890`; release-check, the soak and the tier-smoke cell ran at
`ebb50aa4`, which adds no code over it.

- `20214890` is the pin `ddf3f793` plus the folded CHANGELOG.
- The branch then moved to `977cc546`. That adds the README and CHANGELOG corrections and the CUDA gate evidence,
  and changes no source, Makefile, script or test.
- The compat report commit (`d8bcabaf` on `20214890`) was re-applied on top of `977cc546` as `ebb50aa4`, with the
  same diff.
- The gates ran in the checklist's order, one at a time, in a fresh worktree. `./runner --version` reads
  `runner 1.23.0`.
- A memory guard read `vm.swapusage` and the pressure level every 15 s under the checklist's rule: stop on a swap
  rise over 1.5 GB or at level 4, log level 2. No gate was stopped, and each ran once.

1. **`make -j2 STRICT=1 test PYTEST_WORKERS=4`: pass.**
   - Root pytest: 3,899 passed, 304 skipped, 44 subtests passed, 5 warnings.
   - 0 compiler warnings, 736 s (pytest 265 s).
   - Swap used at the start: 1,604 MB. Peak rise: 0 MB. Level 1 at 47 readings, level 2 at 1 (logged).
   - **The 5 warnings** are one Python 3.14 DeprecationWarning, `forkpty()` in a multi-threaded process, in
     test_tray_not_raised_on_refusal, as in 1.22.0 and 1.22.1.
   - **The 304 skips:**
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
2. **Conformance: 539 passed, 0 skipped,** in 55 s of tests (90 s in all).
   - The openai (3.46.0) and anthropic (2.6.0) SDKs were present in the venv.
   - The AI SDK packages were added to `tests/aisdk` for the run, not committed, so nothing skipped.
   - Swap rise 0 MB, level 1 throughout.
3. **Compat matrix on gemma-4 E4B QAT Q4_0, CPU: complete.**
   - Before the run, the file rehashed to its pinned SHA256 `676c3507...` and 5,154,941,280 bytes. It was
     hard-linked into a real `models/` directory.
   - Files pass, load pass and chat pass.
   - The report reads `loaded models/gemma-4-E4B_q4_0-it.gguf` and carries no home path. It is committed as
     `ebb50aa4`.
   - 165 s. Swap rise 0 MB, level 1.
4. **release-check: exit 0 at `ebb50aa4`.**
   - The build it links states that commit, with `RUNNER_BUILD_DIRTY=0`. It took 15 s, ending before the guard's first
     reading.
   - Scan proof: with README's version banner set back to `1.22.1` it reports
     `release-check: README contains stale release string '1.22.1'` and exits 2. With the pin restored it exits 0.
   - The first run, at `d8bcabaf`, exited 2 with one failure: `no full CUDA gate recorded for 1.23.0`. That evidence
     was not on the branch yet; it arrived in `977cc546`. The soak waited for the exit 0, keeping the order.
   - It is run again at the head that adds this record.
5. **Serve soak on Metal (SmolLM2-1.7B Q4_K_M, as in 1.21.0 to 1.22.1): `soak: 0 finding(s) in 301.2 s`.**
   - Identity: 100 of 100, 0 mismatches.
   - Cancels: 20 each of close in prefill (20 landed), by id in prefill, close in decode and by id in decode,
     none too late.
   - The limit walk as expected: at the window and one token over, 400 `context_length_exceeded`. One under with one
     token asked, and a generation that runs into the window, both 200 with finish `length`.
   - 145 concurrent requests (plain, stream, schema, tool), all 200, 0 mismatches.
   - Device memory is unmeasured on Metal: the soak reads it from nvidia-smi.
   - The model-swap phase needs a second model and was not run; the checklist's command gives none.
   - Swap 1,604 MB at the start, peak rise 352 MB, under the 1.5 GB rule. Level 1 at 8 readings and level 2 at 12,
     logged under the rule.

**Token repair on Metal (#1049): one tier-smoke cell in compare mode, SAME.**

- The cell: `scripts/tier-smoke.py --row lfm2.5-350m-q4_k_m --backend metal`, device class `macos-arm64-metal`, on
  the `ebb50aa4` build (not dirty).
- The file hashed to the row's `7e6f7264...` and 229,312,224 bytes.
- The reply matches the pin byte for byte: SHA256 `a3dd7b51...`, 138 bytes, 34 tokens, finish `stop`, and it names
  Mercury.
- The pinned reply contains neither repaired token (`python`, `Mathias`), so SAME was the expected result. The
  E-series Metal cells were not run; nothing changed for them.
- 0.61 s for the reply. Swap rise 0 MB.
