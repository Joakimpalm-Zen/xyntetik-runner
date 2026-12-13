# CI coverage and execution

`make test` is the aggregate engine gate, and CI runs it on Linux for every
pull request. The hosted Mac and Windows runners take twenty to thirty
minutes for the whole suite, so on a pull request they run what is specific
to them. macOS runs only what needs a Mac, in two jobs side by side: `macos`
runs the Metal gates of `make test` as the one named target `make test-metal`
and the server conformance suite on the Metal path, and
`macos-suite-metal-pytest` runs the suite's Metal pytest files
(`tests/test_metal_*.py`) under pytest-xdist (`-n auto --dist loadfile`,
one file per worker, with `--timeout 1800`). They were inside `macos`
until R6.89 (20 to 32 minutes against a limit of 45) and later ran in one
process for 10 to 16 minutes against a 1200 s limit (R6.95).
Windows runs the build, its platform-only steps, the client tests and the
server conformance suite. The whole suite runs on Windows on every
engine push to main, and on both platforms on the daily schedule and on
dispatch, as three parallel jobs per platform (`macos-suite-gates-core`,
`macos-suite-gates-batch`, `macos-suite-python`, and the `windows-suite-`
three), with `macos-suite-metal-pytest` beside the macOS three, as on a
pull request. Since 2026-11-12 a pull request that is not prose alone also runs
`windows-suite-python`, so a test's Windows behaviour is seen before its
merge. The macOS suite left the push trigger on 2026-11-04: GitHub's hosted
macOS arm64 pool is capacity-limited, and four macOS jobs a push, queued
behind the pull request's own, were cancelled by the pool often enough to
keep main red for hours (28 cancellations against 4 real failures on main
over the previous two weeks, all four in the Metal pytest files that a
pull request now runs). Here `make test` is the union of the targets `test-gates-core` (the C
self-checks), `test-gates-batch` (the microbatch identity family and the
attention split, the longest gates) and `test-python` (the client tests and
the root pytest, which the jobs run under pytest-xdist with
`PYTEST_WORKERS=auto`, whole files per worker). A local `make test` runs
the three in that order in one process, as before. No numerical test or
tolerance is removed to shorten either path.

Until 2026-10-13 a `unix` job carried some 450 lines of shell smokes beside
`make test`, repeated by hand for Windows and drifting from that copy. Those
smokes are tests now: `tests/test_cli_smokes.py` (flag domains, malformed
tensor metadata, suppression, JSON mode and schema refusals, the write
failure), `tests/conformance/test_server_smokes.py` (control routes past a
pinned slot, the 408 reaper, model swap, a self-drafting server against the
plain one) and the torture-harness unit tests, all wired into `make test`.
What stays a workflow step is what the suite cannot own: the strict client
type check, the Windows backslash path, the Windows parent-pid
watch (the test skips there), and the sanitizer and ThreadSanitizer lanes.

Superseded PR runs are cancelled. Main and scheduled runs have distinct
concurrency identities. Jobs and network smokes have explicit deadlines;
failed shell smokes clean up their background servers. Tests that must
demonstrate graceful shutdown fail if they escalate to a forced kill.

## What a run decides first

The `changes` job runs ahead of everything else and answers two questions.

- **Did the change touch the engine?** A change confined to `site/`,
  `docs/`, `changes/`, `README.md` and `CHANGELOG.md` skips every engine job in seconds.
  This is a job-level skip, not a workflow path filter: a workflow that never
  starts leaves its required checks pending and blocks the merge, while a
  skipped job satisfies them. `metadata.yml` still checks the prose.
- **Was this tree already green?** A pull-request run tests the merge of the
  branch into main and records the tree it tested as an empty artifact named
  `tested-tree-<hash>`. A push to main whose merge produced the same tree
  (main did not move between the run and the merge) finds that artifact on a
  successful run of the merge's second parent and skips the engine jobs; the
  full Windows and macOS suites still run, because the pull request never ran
  them. A direct push, or a merge after main moved, runs everything.

`main` is protected. Four checks are required: `changes` itself (so a
failure there blocks the merge rather than skipping the rest), `pr-gate`,
`check` and `commit-hygiene`. `pr-gate` runs after every engine job with
`if: always()` and fails when any of them failed or was cancelled; a skipped
job passes it. The engine jobs are not required one by one, because a
skipped matrix job reports under its unexpanded name and its per-group
checks never appear, which left a docs-only pull request unmergeable. The
rules apply to administrators, and force pushes are refused. A red pull
request cannot be merged; a docs-only one is merged on skipped checks.

`commit-hygiene` also holds the changelog rule (R6.21). A pull request adds
exactly one entry as `changes/<ID>.md`, or says why it has none with a line
`Changelog: none, <why>` in its description or a commit message
(`scripts/changelog-entries.py check`). Entries live in files of their own so
that pull requests stop conflicting with each other on CHANGELOG.md; the
release folds them in ([changes/README.md](../changes/README.md)). A merge
train (a pull request with a line `Changelog: train` whose first-parent commits
are all merges of reviewed pull requests) is checked per member instead: each
merge must pass the rule on its own.

## Timing and test execution

`scripts/ci-run.py NAME -- COMMAND ...` retains elapsed time and exit status
under `.build/ci/`, including failures and timeouts. Pytest reports its slow
tests; the main root suite and dedicated integration lanes emit JUnit XML.
`scripts/check-junit.py --no-skips FILE` rejects an empty, failed, or skipped
mandatory lane. Platform/device-dependent checks in the broad suite still
report their scoped skips rather than claiming device coverage.

`scripts/check-ci-roster.py` checks that new root test files have an
execution entry and that the fuzz job groups cover every registered target
exactly once. This inventory check does not turn runtime skips into passes.

The SDK lane installs the pinned Python consumers and Vercel dependencies,
then explicitly runs the SDK conformance modules. It must execute those
tests; a missing dependency is not a successful compatibility check.

To inspect actual Actions bottlenecks with the existing GitHub CLI login:

```sh
python3 scripts/ci-timings.py --limit 20 --out .build/ci-history.json
```

The report separates events, job/step execution and scheduling delays. Use
these measurements before sharding more tests. Many tests share generated
files or servers; unqualified pytest worker parallelism is not safe. Engine
builds reuse the existing compiler/flag-keyed objects, while sanitizer
builds compile every translation unit with their own flags.

## Sanitizers and deterministic execution

`make debug` instruments quantization as well as inference with ASan and
fatal UBSan. `scripts/check-sanitizers.py` verifies both instruments against
known invalid C operations. One sanitized build serves the whole lane: the
conformance suite (leak detection off, servers are killed), the CLI leak
gate on three fixtures (leak detection on), the CLI transformation and
lifecycle tests, the shared-ownership gate and the swap race. TSan runs the
tokenizer, shared-pool and registry/shutdown races in its own job; it is not
combined with ASan.

The `suite-sanitized` job (daily and on dispatch) runs the whole python half,
the root pytest list and the client tests, against that build with leak
detection on in two parallel file-level shards (`SAN_PYTEST_SHARD=1/2` and
`2/2`, keeping every test of each file together and every shard gated by
`tests/sanitizer_reports.py`): `make test-python-sanitized` copies
`runner-debug` over `./runner` for the run and puts the optimized one back
afterwards.
`tests/sanitizer_reports.py` sends each child's ASan and UBSan report to a
file named after the test that started it (under
`.build/ci/sanitizer-reports`, uploaded with the job), and fails the run on
any file, even when every test passed. Most tests never read a child's
stderr for a report, and a server's log can be deleted along with the report
in it; a leak in the muse fixture's think path passed the plain suite for
that reason (R6.68.20). The run is CPU only. Under ASan the CUDA driver's
init fails unless `ASAN_OPTIONS` has `protect_shadow_gap=0`, and the driver
keeps process-lifetime allocations, which `tests/lsan.supp` suppresses. The
-O0 build is several times slower, so absolute waits in timing tests scale
by `RUNNER_TEST_TIMEOUT_SCALE`, while their pass/fail gates stay relative to
a control from the same run. A case that needs a kernel this build lacks
(the AVX2 int8 dot) skips and says so.

The T3 lane builds the actual configured executable, checks its flavor,
and tests generation records, training and session continuation. The
CUDA-only training case belongs to device verification, not a hosted CPU
T3 job.

## Fuzzing

The PR fuzz jobs run bounded libFuzzer mutation in two groups. Scheduled
runs allocate five minutes per target, minimize successful discoveries and
export source coverage. Corpora are restored across runs; only main-history
runs save shared cache entries. Artifacts retain inputs, crashes, sanitizer
logs and timings. Findings live outside the mutation input directories, so
ASan logs and timeout artifacts never become ordinary corpus seeds. Corpus discoveries are not automatically committed:
minimize and review a failure before adding its regression case.

Targets cover JSON/schema state, HTTP parsers, GGUF parsing, bounded CPU
model loading, multipart GGUF sets and tokenizer behavior. The model-loader
target deliberately bounds geometry and focuses on Llama/Qwen2; the raw
parser and hostile-geometry tests retain extreme-input coverage. Its exit
statistics report whether inputs reached binding and successful loading.
HTTP socket-fragment/EOF/limit behavior is tested against the actual server
by the conformance suite, alongside the in-memory parser fuzzer.

```sh
make fuzz FUZZ_TIME=30
python3 scripts/fuzz-seeds.py fuzz-corpus
make fuzz-replay-tokenizer
./fuzz-replay-tokenizer tests/fuzz/corpus/tokenizer/*
```

The replay executable is for sanitizer-capable Clang installations without
the libFuzzer runtime. It replays the identical harness, but does not claim
coverage-guided mutation. Source coverage requires matching Clang,
llvm-profdata and llvm-cov tools. AFL++ and additional persistent-artifact
fuzz targets can supplement this set after coverage identifies useful gaps;
they are not substitutes for the existing targets.

## Device evidence

Hosted runners have no GPU. The device classes the README claims are
verified on lab machines and recorded in `docs/device-evidence.json` by
`scripts/device-evidence.py --record` from the runner's own `--info caps` output;
`scripts/check-release.py` refuses a tag while any owned class is stale,
failing or never recorded (`docs/compatibility-program.md`); a class the
ledger marks borrowed (lent with no terms) is reported the same way, and only
a recorded failure on it refuses, because the project may use a lent machine
and must not depend on one. `scripts/cuda-gate.sh`
is the CUDA gate a CUDA host runs from a fresh build, and
`scripts/check-ptx-source.py` compares regenerated PTX against the committed
header with the pinned nvcc; both are run by hand on the box and their
records committed. There is no hosted or self-hosted device workflow. The
PTX itself needs no device: the `ptx-reproducible` workflow builds the pinned
toolchain from `tools/ptx-toolchain/ptx-linux-64.lock` on a hosted runner,
regenerates both headers with `tools/ptx-toolchain/make-ptx.sh` and fails on
any byte difference from the committed ones.
`scripts/cuda-gate.sh BUILD_DIR [OUT_DIR]` reads its settings
(`GATE_MODEL`, `GATE_PYTHON`, `RUNNER_LLAMA_CPP_BIN` and the others its
header lists) from the environment and from `cuda-gate.env` beside the
script, or the file `GATE_ENV` names. When one it needs is missing it
finishes not-run and says which env file it looked for, whether it loaded
it, the settings it ended up with and the shell running it: a variable
exported in another shell (Git Bash, say) does not reach the MSYS2 bash a
scheduled task starts, so a box's settings belong in the env file, saved
with LF line endings. Before its first step it asks its own python for the
temp directory and the user, and finishes not-run in a degraded launch
environment (a temp directory under the Windows directory or one python
could not write, no user name at all, an MSYS2 bash without `MSYSTEM`, or
without `HOME` outside a login shell), naming each check, the values it saw
and the remedy; `GATE_ALLOW_DEGRADED_ENV=1` makes that a warning, and an
empty `USERNAME` or `USER` that python's `getpass.getuser()` still resolves
is only a warning. A tool shell on the Windows CUDA host that started MSYS2
bash without `USERNAME`, `TEMP` or `TMP` sent every fixture through
`C:\Windows\Temp` and the gate ran about 27 times slower, so the summary
JSON records the temp directory, whether a user resolved (never the login
name: the file is committed as device evidence) and the shell each run had. A scheduler
that starts a bare shell needs `TEMP`/`TMP`, `USERNAME` or `USER` and
`MSYSTEM` in `cuda-gate.env`, or `GATE_ALLOW_DEGRADED_ENV=1` there. Its steps
that quantize fixtures run `llama-quantize` or `llama-quantize.exe` from
`RUNNER_LLAMA_CPP_BIN` by name, never by glob (a llama.cpp Windows release
directory's `llama-quantize-impl.dll` sorts first under C collation);
`make llama-quantize-path` prints the one they run.
A Linux CUDA gate host runs the gate and `make test` with one python. That
python is the gate's `GATE_PYTHON` (default `python3`), and the same one is
first on `PATH`, so make's `PYTHON` resolves to it too. On top of
`tests/ci/requirements.txt` it carries:
- torch and transformers, plus accelerate, for the gold-logits cases
  (transformers loads an FP8 checkpoint only with accelerate);
- model-signing and pyopenssl, for the reference signer and verifier in
  `test_oms.py` and `test_sign_model.py`.
The host also keeps `models/SmolLM2-135M-Instruct-Q8_0.gguf` in the build
tree, for the real-model cases of `test_kld_compare.py` and
`test_draft_lookup.py`. Without these the cases skip. A hosted runner skips
them as well, so on the gate host a skip there is coverage nothing else
provides.
`scripts/cuda-nightly.sh` is the entry point a scheduled task on the Windows
CUDA host runs every night (a copy of it pulls main, builds and runs
`cuda-gate.sh`). No workflow or document in this repository calls it, so its
consumer is that scheduler: `tests/test_ci_contracts.py` keeps it present and
working, because removing it turns every night red without any check here
noticing (it was removed on 2026-10-13 as uncited and the nightly failed at
startup for a week).

`metadata.yml` runs on documentation-only changes too, checking generated
source/document agreement and the existence of referenced evidence files.
These checks do not assert that historical evidence has been remeasured.

There is no job that watches the Hugging Face cards: since 2026-10-27 a
card links to its file's row in [docs/model-support.md](model-support.md)
instead of carrying a copy of its marks ([the README, the cards and the
site](model-support.md#cards-and-site)), so nothing there can drift.
