# Release checklist

How a Runner release is cut, gated and published, written so a session with no
memory of earlier cycles can run it. The worked example throughout is 1.13.0
(2026-11-04, PR #624, tag on d0b0672f).

A release has two halves. The **worker half** prepares the release branch and runs
the macOS gates. The **CUDA host** runs the CUDA gate on the pin commit while the
macOS gates run. The **coordinator half** merges, tags and publishes. One person
may do all three, but the order holds.

## Artifact promotion from the lab

Before publishing a file, report, record or card, check the existing rules
for that artifact. A research record and a validated model file make
different claims; their evidence and exclusions stay with them.

- **Publisher.** For a Runner release, the worker prepares the branch and
  runs gates; the coordinator merges, tags and publishes after CI and main
  are green. Follow the [coordinator half](#6-coordinator-half), including
  the post-publish verification, rather than treating a local build as a
  release. For the Hub, the lab stages a file, record or card and the
  coordinator uploads it after comparing the remote listing, so nothing
  already published is replaced without that being the stated intent.
  That comparison is `scripts/hub-upload-check.py REPO_ID FOLDER`, run
  before every model, card or record upload: it refuses any replacement or
  deletion not named with `--replace` or `--delete` (`--partial` for an
  upload that deletes nothing), and its plan names the remote commit to
  pass as the upload's `parent_commit`. A new model repository, and any file below the admission bar, is
  published only on the owner's decision; its limit is stated first on its
  card. This is coordinator practice stated on 2026-11-11.
- **Checksums and destination.** The [release workflow](../.github/workflows/release.yml)
  writes `SHA256SUMS`; the coordinator checks the downloaded asset against
  it. For research-record packages, the existing record package checker in
  the private research repository
  refuses missing, extra or mismatched manifest entries, a missing card,
  and credential/identity patterns. The record uploader in that repository
  checks the package before sending anything. Its dry run compares local
  bytes with the Hub; creation refuses an existing dataset, and a revision
  requires the expected remote parent. Check the additions,
  replacements and deletions; a revision is an explicit update, not an
  unchecked overwrite.
- **Model evidence.** Use the file's own
  [admission evidence bar](model-support.md#the-envelope-and-the-evidence-bar):
  a pinned upstream checkpoint, file sha256 and quantization; the numerical
  anchor against the publisher's float32 implementation on at least the
  family's smallest member where feasible; tokenizer/template and relevant
  tool-protocol checks; a pinned greedy output; and a recorded real-device
  run. Where no float32 reference is feasible, label the anchor as agreement
  with another engine, not fidelity. Keep limits beside claims, and do not
  inherit a pass from another file or backend. The same page separates
  numerical correctness, protocol correctness and task quality. There is
  no universal quantization threshold: evidence is per file, and a file
  below the bar is published only under the Publisher clause above.
- **Record and card.** Commit Runner device-gate summaries and their
  evidence pointers as [step 4](#4-cuda-gate-cuda-host-on-the-pin-commit)
  specifies. Keep the source record distinct from its public copy: the
  typed-decisions card names shade as the source record and its Hub dataset
  as the public copy. Published records carry provenance, dates, checksums,
  exclusions and failures: see the
  [Cognition record card](https://huggingface.co/datasets/Joakimpalm-Zen/Xyntetik-Cognition-record#what-is-in-this-record)
  and [typed-decisions record card](https://huggingface.co/datasets/Joakimpalm-Zen/Xyntetik-Typed-Decisions-record#public-copy).
  The Cognition card records dated corrections without rewriting closed
  reports. For a card change, check the README, manual and site impact under
  [the existing documentation rule](../AGENTS.md#4-readme-manual-site-and-model-cards-move-together).
- **Excluded material.** Apply the
  [publication rule](../AGENTS.md#5-never-publish-conversation-content-or-session-identifiers)
  to private conversation content, session links/IDs, host paths and
  machine/session identifiers, with the committed message/content hygiene
  checks. The record package guard above also refuses credentials. Honor
  the particular record's documented exclusions: the typed-decisions card
  lists excluded source data and the public-copy changes; it labels the
  dataset as research evidence with no model weights.

## 0. Before the cut

- Every PR meant for the release is merged into main. Note the cut SHA: the merge
  commit of the last one (1.13.0: 3b9c0726, the #623 merge).
- Main's CI runs for the last merges may still be queued. Start anyway; a red run
  for a real cause stops the release.
- **No issue labelled `scheduled-ci-red` is open.**
  - A scheduled run that ends red opens one per workflow, or comments on the one already open. This covers the
    daily `ci` suite, competitor freshness and the deterministic-CI example
    (`.github/workflows/scheduled-alert.yml`, `scripts/scheduled-ci-alert.py`).
  - The issue names each failed job, its failed step and that step's first failing log line. A green run of the
    same workflow closes it.
  - An open one is a red scheduled suite: settle it before the cut.
- The macOS compat gate needs its model file present before you start:
  `models/gemma-4-E4B_q4_0-it.gguf` (5,154,941,280 bytes, sha256
  `676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee`), from
  `https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf/resolve/main/gemma-4-E4B_q4_0-it.gguf`.
  Check it at prep time, not at gate time.
- The Metal tolerance gates' real file (section 3, step 6) is present too:
  `models/SmolLM2-135M-Instruct-Q8_0.gguf` (144,811,360 bytes, sha256
  `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`), bartowski's
  `SmolLM2-135M-Instruct-GGUF` at revision `09816acd5d99df7be770d85ea30822623dab342c`.
- Read the whole `## Unreleased` section of CHANGELOG.md, and the entries waiting in
  `changes/` (`python3 scripts/changelog-entries.py fold` prints them without writing).
  Merges can keep both sides of a rewritten entry, or leave a stub heading. Fix those
  in the release branch.

## 1. Branch and pins (worker)

```sh
git fetch origin
git switch -c release/X.Y.Z <cut SHA>
```

Eight pins move to the new version. `scripts/check-release.py` checks all of them.

| File | Line pattern |
|---|---|
| `src/runner.h` | `#define RUNNER_VERSION "X.Y.Z"` |
| `python/pyproject.toml` | `version = "X.Y.Z"` |
| `README.md` | `> **Published release: X.Y.Z.** ...` (rewrite the paragraph for this release: what it is for first, a limit after its claim) |
| `README.md` | ``> **Version `X.Y.Z`.** The command line, ...`` |
| `README.md` | `./runner --version   # -> runner X.Y.Z` |
| `MANUAL.md` | ``> **Version `X.Y.Z`.** The command line, ...`` (the banner near the top) |
| `MANUAL.md` | `./runner --version   # -> runner X.Y.Z` and the docker tag example ``e.g. `:vX.Y.Z` `` |
| `docs/moe-support.md` | `Runner: X.Y.Z (core support plus the follow-ups at the end of this doc)` |

The MANUAL banner became the seventh pin in 1.13.0. The scan read a version only
after the word Runner, so that banner said 1.6.0 through six releases until a fourth
regex alternative (``Version `X.Y.Z` ``) was added. The site has no pin:
`site/build.py` takes the version and date from the CHANGELOG's first released
heading.

Older versions must not appear in the scanned files (README, MANUAL, the release
workflow, SECURITY.md, CONTRIBUTING.md, docs/moe-support.md) in the forms
`vX.Y.Z`, `Runner X.Y.Z` or ``Version `X.Y.Z` ``. Write history as "Runner's 0.2.0
release" or "its 0.11.0 release".

Commit the pins alone, push, and send the pin commit's SHA (read it back with
`gh api repos/<owner>/<repo>/branches/release%2FX.Y.Z -q .commit.sha`) to the CUDA
host straight away, so the CUDA gate runs in parallel with the macOS gates
(1.13.0: 2d34685b).

## 2. CHANGELOG (worker)

- Fold the waiting entries in first:
  `python3 scripts/changelog-entries.py fold --write`, then
  `git add CHANGELOG.md changes/`. It puts every `changes/*.md` entry at the top of
  `## Unreleased`, newest first, and deletes the files (`changes/README.md` stays).
  `scripts/check-release.py` refuses a release that leaves an entry behind.
- Retitle `## Unreleased` to `## vX.Y.Z - YYYY-MM-DD`, with a fresh empty
  `## Unreleased` above it. Every entry merged before the cut goes under the release
  heading.
- Apply the record fixes found in step 0. Keep history strings in the CHANGELOG
  itself: it is not scanned for stale versions.
- Run `python3 scripts/check-content-hygiene.py --staged` before each commit. It refuses
  a home path with a tree under it in a record: a record keeps `~/<file>` or
  `models/<file>`. Commit
  the CHANGELOG and docs fixes as their own commit and push. A docs commit does not
  change the sources of the CUDA gate's binary, but the binary states the commit it
  was built from, so a build at any later commit differs from the pin's in that
  stamp: the gate's binary is the build of the pin commit. A gate step repeated
  after the pin (1.18.0: one step, after a fix to the gate's skip checker) runs on
  a rebuild of the pin commit, whose sha256 must be the gate's, and the record names
  the commit a later script came from.

## The real files the gates need

A test run never goes to the network: a gate whose real file is missing skips with a
"not present" line, and under `RUNNER_RELEASE_GATE=1` that skip FAILS (an environment
gap is never listed). Each release host holds these files before its gates, fetched
with Runner's own download (`--pull` verifies each file against the Hub's LFS sha256
and prints it; check it against this table). `--pull` fetches the repository's current
revision: the revision below is the one each sha256 was read at, and a file whose
sha256 differs is not the gate's file.

| File (in `models/`) | Repository @ revision | sha256 | Bytes | Needed by | Fetch |
|---|---|---|---|---|---|
| `SmolLM2-135M-Instruct-Q8_0.gguf` | `bartowski/SmolLM2-135M-Instruct-GGUF` @ `09816acd5d99df7be770d85ea30822623dab342c` | `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` | 144,811,360 | root pytest (five tests), `test-metal-kv-q8` and `-fp4`, the Metal tolerance gates (macOS step 6) | `runner --pull bartowski/SmolLM2-135M-Instruct-GGUF:Q8_0 --json` |
| `gemma-4-E4B_q4_0-it.gguf` | `google/gemma-4-E4B-it-qat-q4_0-gguf` @ `4b4a2c1d584be7264f87aac328a1bc739ce81b6c` | `676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee` | 5,154,941,280 | the compat matrix (macOS step 3) | `runner --pull google/gemma-4-E4B-it-qat-q4_0-gguf:q4_0 --json` |
| `Qwen3-0.6B-Q8_0.gguf` (the CUDA gate's `GATE_MODEL`) | `Qwen/Qwen3-0.6B-GGUF` @ `23749fefcc72300e3a2ad315e1317431b06b590a` | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` | 639,446,688 | `scripts/cuda-gate.sh`'s cpu-cuda step (CUDA hosts) | `runner --pull Qwen/Qwen3-0.6B-GGUF:Q8_0 --json` |
| `SmolLM2-360M-Instruct-IQ3_XS.gguf` | `bartowski/SmolLM2-360M-Instruct-GGUF` @ `7be6f65f1db715fe5dc5a4634c0d459b4eed42ec` | `c8182ac657e26aa2d7d2ab93fad4f38c7c28c5436e9c69cfdf8dbe1a902ef2c0` | 218,674,080 | `test-metal-kquant` (the Metal quant parity on a real file; it prints and asserts the file's tensor types: F32, IQ3_S, IQ4_NL, Q8_0) | `runner --pull bartowski/SmolLM2-360M-Instruct-GGUF:IQ3_XS --json` |

`--pull` puts a file in Runner's cache and prints its path; link it into `models/` as a
hard link (`ln <path> models/<file>`), as the compat step asks.

Where each quantized type's Metal parity runs, since the real-file check moved to that
one published file (R6.152.4; the three files it named before had no recorded origin and
covered Q2_K, IQ3_S and IQ1_M on real checkpoints):

| Type | Metal parity against the CPU |
|---|---|
| IQ3_S | the real file above (`test-metal-kquant`), and generated blocks (`test-metal-kquants`) |
| IQ4_NL | the real file above |
| Q8_0 | the real file above, and generated blocks |
| Q2_K | generated blocks only (`test-metal-kquants`) |
| IQ1_M | generated blocks only (`test-metal-kquants`) |

## Prepare the release suite's additional build flavors

Before running the release-gated root pytest suite, build the sanitizer and
T3 runners from the pin. The geometry tests use `runner-debug`. The canonical
route and exact replay tests use the separate T3 executable. Keep the default
runner in place for the rest of the release suite. On Linux, put
`tools/release-make` first on `PATH` before these builds, as in section 4.

```sh
make STRICT=1 debug
make STRICT=1 T3=1 runner
cp runner .build/release-runner-t3
export RUNNER_TEST_T3_BIN="$PWD/.build/release-runner-t3"
make STRICT=1 runner
```

On Linux, export `XR_RELEASE_1_24_0_BIN` to the verified previous-release
binary described in section 4 before the root suite starts. Prepare the Python
environment with the gold-logits requirements and the reference-test packages
used by the CI `anchors` job, so missing dependencies surface at setup.

## 3. macOS gates (worker), in this order, one at a time

Run them on Apple Silicon, in the release worktree, with a Python that has pytest (a
project venv, not the system python3).

1. **make test**, under a swap guard and the release gate:

   ```sh
   set -o pipefail   # the pipeline's status is make's, not tee's
   RUNNER_RELEASE_GATE=1 make STRICT=1 test PYTHON=<venv>/bin/python 2>&1 | tee ../gates-macos.log
   echo "make exit status: $?"
   python3 scripts/release_gate_skips.py --c-log ../gates-macos.log
   ```

   Both must exit 0: make's status is the first line's (without `pipefail` it was
   tee's, 0 whatever make did), and the C check fails a log that shows a failed
   step (make's `***` line, a pytest failure or error, a step's nonzero exit).

   Under `RUNNER_RELEASE_GATE=1` a root pytest skip is a failure unless
   `tests/release-gate-skips.txt` lists it for this platform (`darwin:metal`) with
   its reason (a file skipped while it is collected and a deselected test count
   too), and an entry for this platform that matches nothing it collected fails.
   The second line holds the C gates' skip lines to the same list. Quote both
   summaries (passed, skipped-listed, skipped-unlisted) in the gate record. A
   skip that is not this platform's or by design is never listed: the host gets
   what the case needs (a package, a tool, a build, a fixture), or the case is
   fixed.

   The [compiler-warning rule](../AGENTS.md#3-gates-and-evidence) covers
   every test binary built here, including specialized compile recipes.
   A handover's zero-warning claim uses `STRICT=1` and names the targets
   and toolchain actually rebuilt. GitHub's `CI=true` also enables the policy.

   Every 15 s, read `sysctl -n vm.swapusage` and
   `sysctl -n kern.memorystatus_vm_pressure_level`. Stop the run if swap used rises
   more than 1.5 GB over its value at the start of the run, or if the pressure
   reaches level 4 (critical). Log level 2 (warning), the starting swap use and
   the peak swap rise in the PR's gate record. Do not use an absolute swap
   figure: macOS keeps the swap file allocated after a spike, so an absolute
   stop trips on memory that is not under pressure. In 1.13.0 the first run was stopped at an absolute 1,900 MB
   (2,245 MB, with 73% of memory free). The rerun under the rise rule started at
   2,141 MB and rose 55 MB: 2,227 passed, 115 skipped, exit 0.
2. **conformance**, with the optional client SDKs installed for the run so nothing
   skips:

   ```sh
   PYTHON=<python with openai and anthropic installed> scripts/conformance.sh
   ```

   Install the AI SDK packages in `tests/aisdk/` (`npm install --ignore-scripts`).
   `tests/aisdk/node_modules` is not ignored by git: stage files by explicit path and
   never commit it.
   Without the SDKs the suite skips 17 cases. 1.13.0: 526 passed, 0 skipped. State
   in the notes that the SDKs were added for the run.
3. **compat matrix** on the gemma-4 E4B QAT file, on the CPU:

   ```sh
   <venv>/bin/python scripts/compat_matrix.py --runner ./runner --models-root . \
     --gpu off --execute-checks --verify-files --model gemma-4-e4b-it-qat-q4_0 \
     --out docs/compat-reports/X.Y.Z-YYYY-MM-DD-macos-gemma-4-e4b-qat.json
   ```

   `models/` must be a real directory in the worktree. Put the file there as a hard
   link (`ln <main checkout>/models/<file> models/<file>`), never as a symlink: the
   runner prints the resolved path of a symlinked file, and the report's
   `stderr_tail` then carries a home-directory path. The content hygiene check did
   not catch that in 1.13.0. Before committing, check that the report reads
   `loaded models/<file>`. The script refuses to overwrite an existing report
   unless you pass `--force`; use that only over your own uncommitted output.
   Commit the report.
4. **release-check**, which must exit 0:

   ```sh
   make release-check PYTHON=<venv>/bin/python; echo rc=$?
   ```

   It is silent on success, so read the exit code, not the output. Before the
   compat report exists it exits 2 naming the missing report; that is expected.
   When a pin or the scan changes, prove the scan: run it once with the old string
   in place (exit 2, naming the stale string) and once with the pin (no stale
   string). Put both lines in the PR's gate record. Run it again at the branch's
   final head.

5. **serve soak** on one real model on Metal, after release-check:

   ```sh
   python3 scripts/soak-serve.py --runner ./runner --model models/<file> \
     --cycles 100 --cancels 20 --concurrent-seconds 120 --workdir <out dir>
   ```

   It starts its own server on port 18431, repeats one greedy request, cancels
   requests mid-prefill and mid-decode in four ways, walks the context limit and
   runs four clients at once, and exits 0 only with no finding. Quote its last
   line and the cancel counts in the gate record. A finding is fixed or explained
   before the PR, like a failed test. On an 8 GB Mac under memory pressure the
   process's resident size is not a measurement; say so if a growth finding is
   the only one, and rerun on a quiet machine.
6. **Metal tolerance gates on a real small file**, after make test (which runs them on
   the toy fixtures). The file is bartowski's SmolLM2-135M-Instruct Q8_0, the one
   `docs/model-tiers.json` names: `models/SmolLM2-135M-Instruct-Q8_0.gguf`, sha256
   `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`. Check the hash
   first; the gates' absolute bounds for it are keyed to that file.

   ```sh
   F=models/SmolLM2-135M-Instruct-Q8_0.gguf
   shasum -a 256 $F   # must print the sha256 above
   ./test-mv-tol   $F --kernel k_mvf_q8_0 --require-abs
   ./test-attn-tol $F --arm coop --require-abs
   ./test-attn-tol $F --arm coop q8 --require-abs
   ./test-attn-tol $F --arm chunk --require-abs
   ./test-attn-tol $F --arm gqa --require-abs
   ```

   Each must end `ok`. The toy fixtures are too small to show what a fast route does at
   real widths (R6.149): a fault there can sit inside a bound that a real model breaks at
   once. A clean run over a bound is a finding, reported with its figures in the gate
   record; the bound is never raised to make it pass. Quote each gate's `max|dlogit|` and
   `absolute bound` lines in the gate record. `test-mv-tol` also prints `twin refusals`,
   which must be 0 (R6.160): a refused twin matvec keeps the bits but is a kernel or
   driver fault on that machine, and the gate fails on it. Quote that line too.
7. **gold-logits harness on the CPU** (`tests/test_gold_logits.py`, R6.152.7). CI runs
   without PyTorch and skips the 10 `torch`/`transformers` tests in `tests/test_gold_logits.py`
   (which verify `scripts/gold-logits.py` against publishers' `transformers` classes:
   `--upcast-at-use`, float32 init checks, FP8 CPU dequantization, `--offload-dir`, and
   precomputed `--gold-rows`). Run the whole file on the CPU in a venv built from its
   pinned requirements file (`tests/compatibility/gold-logits-requirements.txt`), which
   pins `torch`, `transformers`, `accelerate`, `safetensors`, `tokenizers`, `kernels`,
   `numpy`, and `pytest` at exact versions:

   ```sh
   python3 -m venv <gold-venv>
   <gold-venv>/bin/pip install -r tests/compatibility/gold-logits-requirements.txt
   CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 <gold-venv>/bin/pytest -ra tests/test_gold_logits.py
   ```

   Every test builds tiny in-memory synthetic models (no model files on disk, no network
   access, no GPU). The run must pass with **0 failed and 0 skipped**; quote the pytest
   summary line and the `tests/compatibility/gold-logits-requirements.txt` commit in the
   PR's gate record. Any failure in the pinned environment is a real defect and stops the
   release.

8. **The Metal gates on the canonical (T3) build**, after the steps above (R6.161.1). A T3
   build's CPU arithmetic is not the default build's, and the device gates hold the device
   to whichever CPU they were built with: `make T3=1 test-metal-olmo2` failed on main on an
   Apple M1 (the q8 identity case, 1.48e-04 of range), unseen, because only default builds
   ran the Metal gates. The objects are kept per build flavor (`.build/<id>`), so the T3
   run needs no clean; relink the default binaries after it, for anything that follows:

   ```sh
   make STRICT=1 T3=1 test-metal
   make STRICT=1 runner
   ```

   It must exit 0. Quote the identity cases' `before the replay` and logits lines for the
   compact caches (`KV q8`, `KV k8v4`, `KV fp4`) in the gate record.

## 4. CUDA gate (CUDA host), on the pin commit

Build the binary at the pin commit with the pinned PTX and the release recipe
(release.yml's make line), then run the full device gate on that build, and the release
gate beside it:

```sh
sha256sum runner > ../runner.sha256
PATH="$PWD/tools/release-make:$PATH" GATE_MODEL=qwen3-0.6b-q8_0.gguf \
  scripts/cuda-gate.sh . <out dir>
sha256sum -c ../runner.sha256
python scripts/release-cuda-gate.py --binary ./runner \
  --model qwen3-0.6b-q8_0.gguf --version X.Y.Z [--card rtx3070]
```

- **The full gate** (`scripts/cuda-gate.sh`) runs every device target the Makefile has,
  and writes the class's `last_verified` row and the run's summary. Commit the summary
  under `docs/device-runs-DATE/CLASS/`, and the row in `docs/device-evidence.json` with its
  `evidence` pointing at that summary. `scripts/check-release.py` refuses the tag without a
  passing row for the version and its committed summary (R6.44).
  - The smoke and probe alone cannot see a device target gone red. test-cuda-qwen4exp's
    MTP check was red from 2026-11-04 to 2026-11-10, through 1.14.0 and 1.15.0, and no
    release gate ran it (R3.56).
  - 1.16.0: 23 of 23 steps, about 14 minutes on the lab's CUDA MIG slice.
- Run `make test-gates-core` and root pytest with CUDA visible on the same host and
  pin, under the release gate, and record them alongside the named device targets
  from `scripts/cuda-gate.sh`. Both CUDA release platforms (`linux:cuda`,
  `win32:cuda`) run this, with the same rules as the macOS step:

  ```sh
  set -o pipefail   # the pipeline's status is make's, not tee's
  RUNNER_RELEASE_GATE=1 make test-gates-core test-python 2>&1 | tee ../gates-cuda.log
  echo "make exit status: $?"
  python3 scripts/release_gate_skips.py --c-log ../gates-cuda.log
  ```

  Both must exit 0, as on macOS. On Windows, run the check with the Windows Python
  (`sys.platform` `win32`), not MSYS2's or Cygwin's: the gate refuses an OS it does
  not know.
- **`tools/release-make` first on PATH:** every make a gate step runs gets the release
  recipe's CFLAGS on its command line.
  - Without it a step relinks a different runner. A CFLAGS from the environment is
    extended by the Makefile's `+=` lines and lands in another `.build/<id>`: 54
    recompiles in the check that found it, 2026-11-10.
  - The gate fails a run whose binary changed (its `binary-unchanged` step). The two
    sha256 lines are the operator's own check of the same.
- **`release-cuda-gate.py`** runs the smoke (`--expect-version`) and the activation probe,
  and writes `docs/compat-reports/cuda-smoke-X.Y.Z-DATE-CARD.json` and
  `cuda-act-probe-X.Y.Z-DATE-CARD.json`.
  - They are written with LF line endings. The model and the binary are named relative
    to the checkout, or by their file names when outside it, and any other home path is
    written as `~/` (an absolute `--model` once left `~/<dir>/<file>` in a report).
  - Exit 0 only when both pass. 1.13.0: smoke pass, 13 checks, 0 warnings; probe 16/16
    finite and within float rounding.

**Inkling CUDA memory squeeze (required when the release carries that route).**
On the Linux CUDA host, reserve the card exclusively and run the squeeze on
the same release recipe binary from the pin commit. Use the 96K community
file and the admitted UD-Q8_K_XL file, one at a time. Record each file's fit
at 64K with two slots and check that the fit reports 256 MiB kept. The
squeeze script starts its own server with two slots for each run.

```sh
# MODEL is the path to the file for this run.
RUNNER_INKLING2_CUDA=1 ./runner -m "$MODEL" -c 65536 \
  --kv q8 --kv-ring on -b 256 --parallel 2 --info fit

python3 scripts/inkling2-squeeze.py ./runner "<96K community model>" \
  --ctx 65536 --extra "--kv q8 --kv-ring on -b 256" --out "<community result dir>" --hold 300
python3 scripts/inkling2-squeeze.py ./runner "<UD-Q8_K_XL model>" \
  --ctx 65536 --extra "--kv q8 --kv-ring on -b 256" --out "<admitted result dir>" --hold 300
```

Both runs must exit 0. The squeezed server must return the same answer bytes
as the plain run, complete the rewind, stay healthy, and serve without new
allocation failures or fallback. Runner's device memory must stay unchanged
after load, and the second process must be refused memory while Runner
serves. Record the two results, the fit and the pin binary's SHA256 in the
gate record.

**When it runs:** the full CUDA gate runs on the release pin, at release time. Between
releases, a PR that changes a CUDA code path runs the gate steps covering it on a device
([AGENTS.md](../AGENTS.md), section 3).

Two reads on the same binary:

- **NVFP4 prefill**: `qwen3.5-4b-nvfp4.gguf`, `-f tests/fixtures/nvfp4-prefill-prompt.txt`
  (1,971 tokens on that file), `-n 32 --temp 0 -c 4096`, every layer on the card. Run
  it by default and with `RUNNER_CUDA_TC_NVFP4=0`; the default must be far faster (the
  tensor-core path is engaged). Read it with the card alone; a shared card is not a
  speed read. Record the prompt's sha256 in the report, as the gate prints it
  (`a25ab76dfd7ba46f22a8e2c94a7ee0ad91dcf997336bc77786ae23a825136f3d`): tok/s compares
  only between reports with the same hash. The fixture is the shortest head of
  `tests/fixtures/gold-corpus-2k.txt` that encodes to 1,971 tokens: 7,555 characters,
  7,598 bytes. 1.14.0 is the first read on it, on a shared slice: 826.16 against 19.38
  tok/s. 1.13.0 (1,326.99 against 21.71) and 1.12.0 (1,200.84 and 22.68) named their
  prompt only by its length, so they compare with neither.
- **MoE replay**: `make test-cuda-moe-replay`, exit 0, every case within the gate. Budget about 80 minutes on an RTX 3070
  (1.13.0: 4,696 s for the 24 cases); set `CUDA_CACHE_MAXSIZE=4294967296` first so the
  compiled kernels are not evicted between the fixtures. Start it with the gate, not after.
  1.13.0: 24 cases, 4,696 s. It is long. If it is not done by the merge, the
  release ships on the CUDA gate and the record follows on main (1.13.0: #626).

Commit the reports to the release branch, or to main if they arrive after the cut.

**Previous-release training replay boundary (Linux CPU, required).**
Fetch the released `runner-linux-x86_64` asset for the previous replay boundary
(`v1.24.0`, sha256 `16340f21080120af2674056f81fec73bb44aecf722fac6e2dd1cbbd5fa82b905`
from that release's `SHA256SUMS`), verify its hash, and run the cross-release
replay gate on CPU with `XR_RELEASE_1_24_0_BIN` pointing at it:

```sh
# Fetch once into a temporary directory outside the checkout and check its sha256:
# gh release download v1.24.0 -p runner-linux-x86_64 -p SHA256SUMS -D <tmp dir>
# (cd <tmp dir> && sha256sum -c --ignore-missing SHA256SUMS) && chmod +x <tmp dir>/runner-linux-x86_64
CUDA_VISIBLE_DEVICES=-1 XR_RELEASE_1_24_0_BIN=<tmp dir>/runner-linux-x86_64 \
  <venv>/bin/python -m pytest -ra tests/test_train_replay.py \
  -k test_replay_across_the_1_24_0_boundary_is_unchanged
```

The run must end `1 passed` with 0 skipped and 0 failed (R6.152.5). Quote the
pytest summary line and the `sha256sum -c` check in the gate record.

**Tier 1 Linux tier-smoke cells (release-recipe binary, R6.147.3).**
Re-make or verify the Linux Tier 1 `scripts/tier-smoke.py` cells using the
release-recipe binary from `.github/workflows/linux-candidate.yml` (Ubuntu 24.04,
gcc 13.3, `-march=x86-64-v3`) with its `BUILD-INFO.txt` beside it, so no Tier 1
cell rests on a local build or an unrecorded binary. Record the binary sha256
and cell results in the gate record.

## 5. The PR (worker)

- Open the PR from `release/X.Y.Z` to main as non-draft. The body lists the
  commits and the gates.
- First comment: the release notes. The first sentence says what the release is for;
  then What changed, Behaviour changes, Gates, and Known limits LAST, in that order.
  Release notes lead with the features and collect every limit in the final Known
  limits section, each still stated plainly (owner, 2026-11-26, replacing 2026-11-10's
  order; 1.16.0's notes were reordered after publishing). The CHANGELOG section for
  the version, which becomes the draft release body, takes the same order. Scan the text before posting: no em dashes, no
  machine or host names, no host paths, and the chip as "Apple M1", never the bare
  model number.
- Second comment: the gate record (swap figures, the scan proof lines, anything
  rerun and why).
- When a late record arrives, update the notes comment's gates section and rerun
  release-check at the final head.

## 6. Coordinator half

1. Merge the PR once its CI is green and main is idle and green. Do not dispatch
   ci.yml while a main run is in flight.
2. Watch main's CI for the merge commit until it is green.
3. Tag the merge commit with an annotated tag and push it:
   `git tag -a vX.Y.Z -m "Runner X.Y.Z" <merge SHA> && git push origin vX.Y.Z`.
   `.github/workflows/release.yml` builds the platform binaries, checks that each
   binary's `--version` matches the tag, smoke-tests them, writes SHA256SUMS, drafts
   the release from the CHANGELOG, and pushes the container image.
4. Replace the draft body with the notes comment, and drop the PR footer:
   `gh release edit vX.Y.Z --notes-file <notes.md> --draft=false --latest`.
5. Verify:
   - the macOS asset: download it, check its sha256 against SHA256SUMS, and run
     `--version` (prints `runner X.Y.Z`);
   - the container: `ghcr.io/joakimpalm-zen/xyntetik-runner` tags `vX.Y.Z` and
     `latest` share one digest (check anonymously: token from
     `https://ghcr.io/token?scope=repository:joakimpalm-zen/xyntetik-runner:pull`,
     then `/v2/joakimpalm-zen/xyntetik-runner/tags/list`);
   - the site: the pages workflow rebuilds on a CHANGELOG change to main, and
     xyntetik.com reads "vX.Y.Z, released YYYY-MM-DD".
6. Delete the merged release branch.
7. Update the Homebrew tap (`Joakimpalm-Zen/homebrew-xyntetik`), after the release
   is published so its `SHA256SUMS` exists: `tools/update-formula.py X.Y.Z` there
   writes the formula with the checksums read from the release, then commit and
   push. Check it as a user would: `brew trust --formula joakimpalm-zen/xyntetik/xyntetik-runner`
   (Homebrew 7.0.16 refuses an untrusted tap's formula; with `XDG_CONFIG_HOME` set to a
   temporary directory the trust lands there, not in the host's `~/.homebrew/trust.json`),
   then `brew install joakimpalm-zen/xyntetik/xyntetik-runner`,
   `runner --version` prints `runner X.Y.Z`, and the installed binary's sha256 is
   the release asset's. Uninstall with `HOMEBREW_NO_AUTOREMOVE=1` on a machine
   whose other formulae matter. The tap began with 1.18.0.
8. Update the scoop and winget manifests, after the release is published:
   `scripts/package-manifests.py --write X.Y.Z` reads the release's `SHA256SUMS`
   (with `gh`) and rewrites `bucket/xyntetik-runner.json` and
   `packaging/winget/manifests/x/Xyntetik/Runner/X.Y.Z/`; `--check` must pass, and
   the change goes to main by PR. scoop reads the bucket from this repository
   (`scoop bucket add xyntetik https://github.com/Joakimpalm-Zen/xyntetik-runner`,
   then `scoop install xyntetik/xyntetik-runner`). winget reads microsoft/winget-pkgs:
   copy the version folder into a fork of it and open one PR for that version. Check
   each as a user would on Windows: `runner --version` prints `runner X.Y.Z`. The
   manifests began with 1.18.0.

1.13.0's coordinator half: tag on d0b0672f, release run green, 9 assets, notes from
the PR comment, marked latest; container `v1.13.0` and `latest` on one digest; site
"v1.13.0, released 2026-11-04".
