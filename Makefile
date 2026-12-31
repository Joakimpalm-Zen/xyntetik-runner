CC      ?= cc
# Our CI toolchains and explicit STRICT=1 builds reject compiler warnings.
# Keep this at the invocation boundary so specialized test flags cannot
# drop it; ordinary source builds retain their existing platform policy.
# -Wshadow joins it (R6.68.17): an inner declaration that hides an outer one
# of the same name is a trap for the next edit in that scope.
STRICT_BUILD := $(if $(strip $(CI)$(filter 1,$(STRICT))),1,)
ifneq ($(STRICT_BUILD),)
override CC := $(strip $(CC) $(if $(filter -Werror,$(CC)),,-Werror) $(if $(filter -Wshadow,$(CC)),,-Wshadow))
export CC
endif
# Probe by RUNNING the interpreter, not by looking it up: on Windows a
# python3 "app execution alias" stub exists on PATH but exits non-zero with
# a Store advert, so `command -v python3` picks an interpreter that cannot run.
# Prefer an interpreter that can run the mandatory pytest gates; only fall
# back to a merely runnable one so non-test targets retain their stdlib-only
# dependency contract and `test-python-deps` can give one precise error.
PYTHON  ?= $(shell if python3 -c "import pytest" >/dev/null 2>&1; then echo python3; \
                    elif python -c "import pytest" >/dev/null 2>&1; then echo python; \
                    elif python3 -c "" >/dev/null 2>&1; then echo python3; \
                    else echo python; fi)
# gnu11 (not c11): strict ISO mode hides M_PI and POSIX symbols on glibc/MinGW
# -march=native unlocks the AVX2/FMA/F16C dot kernels in quants.c on x86.
# Apple Silicon takes -mcpu=apple-m1 instead, the floor of every Apple Silicon
# Mac: on a macOS virtual machine (GitHub's macos runners) -march=native
# reports generic armv8-a, which drops the dot-product extension, so the int8
# SDOT kernels (RUNNER_CPU_I8_PREFILL) were #if-compiled out of
# CI and of the 1.11.0 macOS release binary (0 SDOT instructions, found
# 2026-11-02). The source tests only DOTPROD, FMA and SHA2, all in the M1.
HOST_ARCH_FLAGS := $(if $(and $(filter Darwin,$(shell uname -s 2>/dev/null)),$(filter arm64,$(shell uname -m 2>/dev/null))),-mcpu=apple-m1,-march=native)
CFLAGS  ?= -O3 -ffast-math -std=gnu11 -Wall -Wextra -Wno-unused-parameter $(HOST_ARCH_FLAGS)
# Mandatory engine codegen, appended so it survives a hostile *environment*
# CFLAGS. A conda/distro toolchain that exports CFLAGS=-march=nocona -O2
# otherwise silently defeats the `?=` default above: __AVX2__ goes undefined,
# every AVX2/FMA/F16C dot kernel in quants.c is `#if`-compiled out, and the
# runner ships a SCALAR binary on AVX-512 hardware (measured: zero ymm/zmm
# instructions, ~6x slower end-to-end). Plain `+=` (NOT `override`) is exactly
# right here: it appends to an environment-set CFLAGS so the last -O/-march wins
# and the conda clobber is undone, but it is ignored for a *command-line* CFLAGS
# so the release build's portable `make CFLAGS="... -march=x86-64-v3"` pin is
# preserved (a release must not bake in the build host's -march=native).
# Cross-compile a local build with ARCH_FLAGS=-march=<target>. NB: do NOT name
# this RUNNER_ARCH — GitHub Actions sets RUNNER_ARCH=X64/ARM64 in the build
# environment, which a `?=` inherits and then leaks as a bogus bare compiler arg.
ARCH_FLAGS ?= $(HOST_ARCH_FLAGS)
CFLAGS += -O3 -ffast-math -std=gnu11 $(ARCH_FLAGS)
LDFLAGS  = -lm -lpthread
# The build platform, decided once from the shell the build runs in. Windows
# is what that shell's uname reports there: the MSYS2 runtime prints
# MSYS_NT-<ver> with MSYSTEM unset and MINGW64_NT-<ver> or MINGW32_NT-<ver>
# under any other MSYSTEM (UCRT64 and CLANG64 included), Git for Windows
# MINGW64_NT-<ver>, Cygwin CYGWIN_NT-<ver>, the busybox-w32 uname Windows_NT.
# OS=Windows_NT, which Windows puts in a full environment, still counts for a
# make started without a uname (mingw32-make from cmd.exe) and on the command
# line. It is not enough alone: a bash.exe started directly gets a minimal
# environment without it, and the build took the POSIX branch, linking a
# `runner` with no .exe against -ldl, which MinGW does not have.
# tests/test_ci_contracts.py (PlatformDetection) holds each case.
UNAME_S := $(shell uname -s 2>/dev/null)
ifneq ($(filter MINGW% MSYS% CYGWIN% Windows_NT,$(UNAME_S))$(filter Windows_NT,$(OS)),)
BUILD_OS := Windows
else
BUILD_OS := $(UNAME_S)
endif
ifeq ($(BUILD_OS),Windows)
# -static: link winpthread/libgcc into the exe so it runs outside an MSYS2
# shell (otherwise it dies at load with STATUS_DLL_NOT_FOUND on libwinpthread-1.dll)
CFLAGS += -Werror=format-truncation -Werror=cpp
LDFLAGS += -lws2_32 -lpsapi -static   # psapi: QueryWorkingSetEx / GetProcessMemoryInfo
# R20: a content-derived build id in the image's CodeView record, which a dirty
# build's route identity reads from memory (compat.c plat_running_image_id)
LDFLAGS += -Wl,--build-id
# shell32/advapi32 are in the MinGW default lib set but stay explicit
LDFLAGS += -lshell32 -ladvapi32
# The Python suites read and write UTF-8 (the runner's output, fixtures,
# records); without UTF-8 mode Windows decodes them as cp1252 and a test
# fails on whatever bytes the model happened to print. CI sets it per job;
# here a local `make test` gets it too.
export PYTHONUTF8 = 1
# runner.exe's application manifest (src/runner.manifest, linked through
# src/runner.rc) makes UTF-8 the process code page. windres is part of
# binutils, which the MSYS2 gcc package depends on.
WINDRES ?= windres
GPU_SRC  = src/cuda.c
GPU_BACKEND_DEF = -DRUNNER_GPU_CUDA
RUNNER_EXE = runner.exe
TEST_JSON_SCHEMA = test-json-schema.exe
TEST_SVAL_WALK = test-sval-walk.exe
TEST_JSRE = test-jsre.exe
TEST_TOKENIZER = test-tokenizer.exe
TEST_TEMPLATE = test-template.exe
TEST_PROMPT_MARKS = test-prompt-marks.exe
TEST_TOOLS = test-tools.exe
TEST_JSON_OOM = test-json-oom.exe
TEST_MICRO_SCHED = test-micro-sched.exe
TEST_TOKENIZER_OOM = test-tokenizer-oom.exe
TEST_TOK_CLASSES = test-tokenizer-classes.exe
TEST_TEMPLATE_OOM = test-template-oom.exe
TEST_ATEM_OOM = test-atem-oom.exe
TEST_TEMPLATE_FAMILIES = test-template-families.exe
TEST_SCHEMA_OOM = test-schema-oom.exe
TEST_SAMPLER = test-sampler.exe
TEST_SHARED = test-shared-weights.exe
TEST_MLOCK = test-mlock.exe
TEST_WILLNEED = test-willneed.exe
TEST_POPULATE = test-populate.exe
TEST_BATCH = test-batch.exe
DIFFTOK = difftok.exe
TEST_BIND = test-bind.exe
else ifeq ($(BUILD_OS),Darwin)
GPU_SRC  = src/metal.m src/vision_metal.m
GPU_BACKEND_DEF = -DRUNNER_GPU_METAL
# Compiler-specific correctness annotations must not silently disappear.  The
# Mamba-2 recurrence, in particular, relies on precise FP semantics and an
# ignored attribute lets both sides of its identity gate agree on the wrong
# arithmetic regime.
CFLAGS += -Werror=nan-infinity-disabled -Werror=unknown-attributes
LDFLAGS += -framework Metal -framework Foundation
RUNNER_EXE = runner
TEST_JSON_SCHEMA = test-json-schema
TEST_SVAL_WALK = test-sval-walk
TEST_JSRE = test-jsre
TEST_TOKENIZER = test-tokenizer
TEST_TEMPLATE = test-template
TEST_PROMPT_MARKS = test-prompt-marks
TEST_TOOLS = test-tools
TEST_JSON_OOM = test-json-oom
TEST_MICRO_SCHED = test-micro-sched
TEST_TOKENIZER_OOM = test-tokenizer-oom
TEST_TOK_CLASSES = test-tokenizer-classes
TEST_TEMPLATE_OOM = test-template-oom
TEST_ATEM_OOM = test-atem-oom
TEST_TEMPLATE_FAMILIES = test-template-families
TEST_SCHEMA_OOM = test-schema-oom
TEST_SAMPLER = test-sampler
TEST_SHARED = test-shared-weights
TEST_MLOCK = test-mlock
TEST_WILLNEED = test-willneed
TEST_POPULATE = test-populate
TEST_BATCH = test-batch
DIFFTOK = difftok
TEST_BIND = test-bind
else
GPU_SRC  = src/cuda.c
GPU_BACKEND_DEF = -DRUNNER_GPU_CUDA
LDFLAGS += -ldl
RUNNER_EXE = runner
TEST_JSON_SCHEMA = test-json-schema
TEST_SVAL_WALK = test-sval-walk
TEST_JSRE = test-jsre
TEST_TOKENIZER = test-tokenizer
TEST_TEMPLATE = test-template
TEST_PROMPT_MARKS = test-prompt-marks
TEST_TOOLS = test-tools
TEST_JSON_OOM = test-json-oom
TEST_MICRO_SCHED = test-micro-sched
TEST_TOKENIZER_OOM = test-tokenizer-oom
TEST_TOK_CLASSES = test-tokenizer-classes
TEST_TEMPLATE_OOM = test-template-oom
TEST_ATEM_OOM = test-atem-oom
TEST_TEMPLATE_FAMILIES = test-template-families
TEST_SCHEMA_OOM = test-schema-oom
TEST_SAMPLER = test-sampler
TEST_SHARED = test-shared-weights
TEST_MLOCK = test-mlock
TEST_WILLNEED = test-willneed
TEST_POPULATE = test-populate
TEST_BATCH = test-batch
DIFFTOK = difftok
TEST_BIND = test-bind
endif

# Workers for the root pytest (make test-python PYTEST_WORKERS=auto): empty
# runs pytest in one process, as a local `make test` always has.
PYTEST_WORKERS ?=
PYTEST_XDIST = $(if $(PYTEST_WORKERS),-n $(PYTEST_WORKERS) --dist loadfile,)
# Hooks for a different run of the same root list (test-python-sanitized):
# environment ahead of the run, extra pytest arguments, and its time limit.
ROOT_PYTEST_ENV ?=
ROOT_PYTEST_ARGS ?=
ROOT_PYTEST_TIMEOUT ?= 2400

# Which GPU backend this build links. It was previously visible only to
# test-split-guard, so source could not tell CUDA from Metal -- and the two
# differ in what their attention kernels can address (see RUNNER_KV_RING).
# `override` is intentional and narrowly scoped to this required identity:
# tagged releases set CFLAGS on make's command line, which otherwise suppresses
# an ordinary `+=` and would compile out the Metal safety refusal.
override CFLAGS += $(GPU_BACKEND_DEF)

# T3 build (opt-in, `make T3=1`): the portable bit-exact configuration from
# docs/portable-bitexact-2026-09-05.md. Strict float (no fast-math, no
# contraction), portable transcendental functions and canonical-order dot
# kernels, so the decode path produces the same bytes on arm64, x86-64 and
# riscv64 (measured 165/165 positions on three ISAs). Costs 7-17% decode;
# the default build keeps fast-math. `override` for the same reason as the
# backend define: a release sets CFLAGS on the command line. Objects land in
# their own .build/ directory because BUILD_ID hashes the final flags.
T3 ?= 0
ifeq ($(T3),1)
override CFLAGS := $(filter-out -ffast-math,$(CFLAGS)) -fno-fast-math -ffp-contract=off \
                   -DRUNNER_PORTABLE_MATH -DRUNNER_CANON_KERNELS -DRUNNER_T3_BUILD
endif

# R6.86: pmath.h redirects expf, logf, sinf, cosf, tanhf and powf by macro,
# so it reaches only the code the compiler reads after it. Included source by
# source, it came after act.h and model.h in model.c, and cuda.c and clef.c
# never took it, so their sigmoid, SiLU, softplus, attention temperature and
# softmax kept the C library's functions (make T3=1 test-portable-imports).
# A portable build, T3=1 or the define given by hand, now has the compiler
# read it first in every unit. The system headers it includes then come
# before a source's own feature macros, so the two compat.c sets
# (sched_getaffinity on Linux, rand_s on Windows) are given here too.
# R6.85: a Windows build takes the portable math by default. The Windows C
# runtime's expf and logf differ in their last bits between ucrtbase
# versions, so one runner.exe gave two hosts two replies; the portable
# functions are the same bits on every host. Linux and macOS keep the C
# library's (their default build is one libm per binary). PORTABLE_MATH=0
# opts out, PORTABLE_MATH=1 opts in anywhere; `override` because a release
# sets CFLAGS on make's command line. T3=1 is portable whatever this says.
PORTABLE_MATH_DEFAULT_Windows = 1
PORTABLE_MATH ?= $(or $(PORTABLE_MATH_DEFAULT_$(BUILD_OS)),0)
ifeq ($(PORTABLE_MATH),1)
ifeq ($(filter -DRUNNER_PORTABLE_MATH,$(CFLAGS)),)
override CFLAGS += -DRUNNER_PORTABLE_MATH
endif
endif
PMATH_FEATURES_Linux = -D_GNU_SOURCE
PMATH_FEATURES_Windows = -D_CRT_RAND_S=
ifneq ($(filter -DRUNNER_PORTABLE_MATH,$(CFLAGS)),)
override CFLAGS += -include src/pmath.h $(PMATH_FEATURES_$(BUILD_OS))
endif

# Objects are keyed by the exact compiler command prefix (see the object
# layer below). Defined here, right after CFLAGS is final and BEFORE any rule
# names $(OBJDIR): a target line expands immediately, and an empty BUILD_ID
# at that point would have named `.build//quants.o`, leaving the real quant
# object to the generic pattern rule -- with -ffast-math. test-makefile-sane
# caught exactly that.
BUILD_ID := $(firstword $(shell printf '%s' '$(CC) $(CFLAGS) $(LDFLAGS)' | cksum))
OBJDIR = .build/$(BUILD_ID)

# The test binaries in the repository root are not keyed by configuration the
# way the objects are, so a switch of T3, PORTABLE_MATH, STRICT, CC or CFLAGS
# left them in place: an earlier default build's binary is newer than the
# configuration's older objects, make called it up to date, and `make T3=1`
# ran default-built gates (R6.161.7). Every root test binary (ROOT_TEST_BINS,
# at the end of this file) depends on CONFIG_STAMP, which holds the BUILD_ID of
# the configuration last built. Reading the makefile only compares: when the
# stamp names another configuration, every root binary a run builds is out of
# date by FORCE (not by mtime: make compares whole seconds, and a stamp
# rewritten in the second a binary was linked would not be newer than it), and
# the stamp's rule (beside ROOT_TEST_BINS) rewrites it. A make that builds no
# root binary (a probe compiling one object for another platform) leaves it
# alone, a dry run prints the rewrite and does not do it, and `make -n` plans
# exactly the relinks a real run makes, none when the configuration has not
# changed.
CONFIG_STAMP = .build/config.stamp
ifneq ($(shell cat $(CONFIG_STAMP) 2>/dev/null),$(BUILD_ID))
CONFIG_SWITCH = FORCE
endif

# The gate targets built as one chained recipe run each line through
# scripts/gate-shell.sh (R6.161.6): /bin/sh, the status unchanged, so a plain
# make stops at the first failing gate as before; under make -k a failing gate
# is recorded in GATE_FAILURES and the recipe goes on, and its last line
# (scripts/gate-summary.sh) names every failed gate and fails the target.
GATE_SHELL = $(CURDIR)/scripts/gate-shell.sh
GATE_FAILURES_DIR = $(CURDIR)/.build

# same .exe suffix rule as every other test binary, without repeating the
# three-way platform branch above
TEST_PREFIX = $(TEST_BATCH:test-batch%=test-prefix%)
TEST_RECURRENT = $(TEST_BATCH:test-batch%=test-recurrent-rewind%)
TEST_LONGROPE = $(TEST_BATCH:test-batch%=test-longrope-sequence%)
TEST_PREFILL_BATCH = $(TEST_BATCH:test-batch%=test-prefill-batch-identity%)
# the binary is not named as the target that runs it (test-cuda-longrope): with
# TEST_BATCH's empty suffix outside Windows the two collide, make drops the
# compile recipe and the binary is never built
TEST_CUDA_LONGROPE = $(TEST_BATCH:test-batch%=test-longrope-cuda%)
TEST_CUDA_BATCH_COLS = $(TEST_BATCH:test-batch%=test-batch-columns-cuda%)
TEST_CUDA_BATCH_Q35 = $(TEST_BATCH:test-batch%=test-batch-q35-cuda%)
TEST_PENALTY_WINDOW = $(TEST_BATCH:test-batch%=test-penalty-window%)
TEST_ROPE_YARN = $(TEST_BATCH:test-batch%=test-rope-yarn%)
TEST_ATTN_SCALE = $(TEST_BATCH:test-batch%=test-attn-scale%)
TEST_DOT_ROUTE = $(TEST_BATCH:test-batch%=test-dot-route%)
TEST_REQUEST_STOP = $(TEST_BATCH:test-batch%=test-request-stop%)
TEST_HOST_HEADER = $(TEST_BATCH:test-batch%=test-host-header%)
TEST_GRAMMAR_FF = $(TEST_BATCH:test-batch%=test-grammar-ff%)
TEST_LOOKUP_DRAFT = $(TEST_BATCH:test-batch%=test-lookup-draft%)
TEST_CHOICE_MASS = $(TEST_BATCH:test-batch%=test-choice-mass%)
TEST_VRAMREG = $(TEST_BATCH:test-batch%=test-vram-registry%)
TEST_UPLOAD_REPORT = $(TEST_BATCH:test-batch%=test-upload-report%)
TEST_KV_TOL = $(TEST_BATCH:test-batch%=test-kv-tol%)
TEST_PREFILL_BITS = $(TEST_BATCH:test-batch%=test-prefill-bits%)
TEST_KV_FP4 = $(TEST_BATCH:test-batch%=test-kv-fp4%)
TEST_METAL_KVFP4 = $(TEST_BATCH:test-batch%=test-metal-kvfp4%)
TEST_QUANTS_SIMD = $(TEST_BATCH:test-batch%=test-quants-simd%)
TEST_METAL_ADMISSION = $(TEST_BATCH:test-batch%=test-metal-admission%)
TEST_UTF8_CONSOLE = $(TEST_BATCH:test-batch%=test-utf8-console%)
TEST_TC_TOL = $(TEST_BATCH:test-batch%=test-tc-tol%)
TEST_QSA_SCORE = $(TEST_BATCH:test-batch%=test-qsa-score%)
TEST_LORA_GRAD = $(TEST_BATCH:test-batch%=test-lora-grad%)
TEST_QWEN4_TRAIN_GRAD = $(TEST_BATCH:test-batch%=test-qwen4-train-grad%)
TEST_INKLING2_GRAD = $(TEST_BATCH:test-batch%=test-inkling2-grad%)
TEST_FULL_GRAD = $(TEST_BATCH:test-batch%=test-full-grad%)
TEST_DPO_GRAD = $(TEST_BATCH:test-batch%=test-dpo-grad%)
TEST_KD_GRAD = $(TEST_BATCH:test-batch%=test-kd-grad%)
TEST_MVT = $(TEST_BATCH:test-batch%=test-mvt%)
TEST_TRAIN_GPU = $(TEST_BATCH:test-batch%=test-train-gpu%)
TEST_MVCANON = $(TEST_BATCH:test-batch%=test-mvcanon%)
TEST_MV_TOL = $(TEST_BATCH:test-batch%=test-mv-tol%)
TEST_ATTN_TOL = $(TEST_BATCH:test-batch%=test-attn-tol%)
TEST_GPU_ID = $(TEST_BATCH:test-batch%=test-gpu-identity%)
TEST_MOE_MM_AB = $(TEST_BATCH:test-batch%=test-moe-mm-ab%)
TEST_BATCH_ID = $(TEST_BATCH:test-batch%=test-batch-identity%)
TEST_SPEC_ID = $(TEST_BATCH:test-batch%=test-spec-identity%)
TEST_INKLING2_VERIFY = $(TEST_BATCH:test-batch%=test-inkling2-verify%)
TEST_ATTN_SPLIT = $(TEST_BATCH:test-batch%=test-attn-split-bin%)
TEST_MOE_TOL = $(TEST_BATCH:test-batch%=test-moe-tol%)
TEST_MOE_ROUTER = $(TEST_BATCH:test-batch%=test-moe-router%)
TEST_PAGING_WARN = $(TEST_BATCH:test-batch%=test-paging-warn%)
TEST_AUTOFIT = $(TEST_BATCH:test-batch%=test-autofit%)
TEST_RESP_SM = $(TEST_BATCH:test-batch%=test-responses-sm%)
TEST_BUDGET = $(TEST_BATCH:test-batch%=test-prompt-budget%)
TEST_ATTRIB = $(TEST_BATCH:test-batch%=test-tool-attribution%)
# R6.144: a session the device cuts answers 500 device_failed (handle_session_start over a socketpair)
TEST_SESSION_DF = $(TEST_BATCH:test-batch%=test-session-device-fail%)
TEST_STOP_CONSTRAINT = $(TEST_BATCH:test-batch%=test-stop-constraint%)
# not a test: the runner-side driver scripts/template-conformance.py renders
# through. Built here rather than by the script so it links the SAME object
# set the server does (see the template-conformance target near the bottom).
TMPL_CONF_RENDER = $(TEST_BATCH:test-batch%=template-conformance-render%)
# test_responses_sm drives the framer through a POSIX socketpair(); winsock
# has none, so on Windows the suite skips it LOUDLY (it runs in Linux CI and
# on the POSIX dev boxes) rather than shimming the transport under the test.
# test_tool_attribution reads its refusals back off the same kind of pair, so
# it skips on the same terms.
ifeq ($(BUILD_OS),Windows)
TEST_RESP_SM_DEP =
TEST_RESP_SM_RUN = @echo "skip: test-responses-sm (POSIX socketpair; covered by Linux CI)"
TEST_ATTRIB_DEP =
TEST_ATTRIB_RUN = @echo "skip: test-tool-attribution (POSIX socketpair; covered by Linux CI)"
TEST_MSG_OOM_DEP =
TEST_MSG_OOM_RUN = @echo "skip: test-prompt-oom (POSIX socketpair; covered by Linux CI)"
TEST_SESSION_DF_DEP =
TEST_SESSION_DF_RUN = @echo "skip: test-session-device-fail (POSIX socketpair; covered by Linux CI)"
TEST_UTF8_CONSOLE_DEP = $(TEST_UTF8_CONSOLE)
TEST_UTF8_CONSOLE_RUN = ./$(TEST_UTF8_CONSOLE)
else
TEST_RESP_SM_DEP = $(TEST_RESP_SM)
TEST_RESP_SM_RUN = ./$(TEST_RESP_SM)
TEST_ATTRIB_DEP = $(TEST_ATTRIB)
TEST_ATTRIB_RUN = ./$(TEST_ATTRIB)
TEST_MSG_OOM_DEP = $(TEST_MSG_OOM)
TEST_MSG_OOM_RUN = ./$(TEST_MSG_OOM)
TEST_SESSION_DF_DEP = $(TEST_SESSION_DF)
TEST_SESSION_DF_RUN = ./$(TEST_SESSION_DF)
TEST_UTF8_CONSOLE_DEP =
TEST_UTF8_CONSOLE_RUN = @echo "skip: test-utf8-console (Windows console code page; covered by the Windows job)"
endif
TEST_QUANTIZE = $(TEST_BATCH:test-batch%=test-quantize%)
TEST_QUANTIZE_OOM = $(TEST_BATCH:test-batch%=test-quantize-oom%)
TEST_LINEAGE_OOM = $(TEST_BATCH:test-batch%=test-lineage-oom%)
TEST_DERIVE_OOM = $(TEST_BATCH:test-batch%=test-derive-oom%)
TEST_VRAM_ROLLBACK = $(TEST_BATCH:test-batch%=test-vram-rollback%)
TEST_GGUF_GETTERS = $(TEST_BATCH:test-batch%=test-gguf-getters%)
TEST_HFHUB = $(TEST_BATCH:test-batch%=test-hfhub%)
TEST_GGUF_SPLIT = $(TEST_BATCH:test-batch%=test-gguf-split-load%)
TEST_PARSE = $(TEST_BATCH:test-batch%=test-parse%)
TEST_ENVELOPE = $(TEST_BATCH:test-batch%=test-envelope%)
TEST_TRAIN_RECORD = $(TEST_BATCH:test-batch%=test-train-record%)
TEST_SHA256 = $(TEST_BATCH:test-batch%=test-sha256%)
TEST_ED25519 = $(TEST_BATCH:test-batch%=test-ed25519%)
TEST_MLDSA = $(TEST_BATCH:test-batch%=test-mldsa%)
TEST_PMATH = $(TEST_BATCH:test-batch%=test-pmath%)
TEST_PMATH_EXPF = $(TEST_BATCH:test-batch%=test-pmath-expf%)
TEST_PMATH_EXPF_DEFAULT = $(TEST_BATCH:test-batch%=test-pmath-expf-default%)
BENCH_PMATH_LOOPS = $(TEST_BATCH:test-batch%=bench-pmath-loops-bin%)
TEST_PMATH_CALLERS_D = $(TEST_BATCH:test-batch%=test-pmath-callers-default%)
TEST_PMATH_SOFTMAX = $(TEST_BATCH:test-batch%=test-pmath-softmax%)
TEST_PMATH_CALLERS_P = $(TEST_BATCH:test-batch%=test-pmath-callers-portable%)
TEST_PMATH_GATE = $(TEST_BATCH:test-batch%=test-pmath-gate%)
TEST_FPCLASS = $(TEST_BATCH:test-batch%=test-fpclass%)
TEST_ACT = $(TEST_BATCH:test-batch%=test-act%)
TEST_ECDSA = $(TEST_BATCH:test-batch%=test-ecdsa%)
TEST_WATERMARK = $(TEST_BATCH:test-batch%=test-watermark%)
TEST_METAL_OWNERSHIP = $(TEST_BATCH:test-batch%=test-metal-ownership%)
TEST_METAL_SHADERS = $(TEST_BATCH:test-batch%=test-metal-shaders%)
TEST_METAL_ACT = $(TEST_BATCH:test-batch%=test-metal-act%)
TEST_METAL_KQUANTS = $(TEST_BATCH:test-batch%=test-metal-kquants%)
TEST_METAL_SOFTF64 = $(TEST_BATCH:test-batch%=test-metal-softf64%)
TEST_METAL_DN_SUBNORMAL = $(TEST_BATCH:test-batch%=test-metal-dn-subnormal%)
TEST_MODEL_LOAD_FAILURE = $(TEST_BATCH:test-batch%=test-model-load-failure%)
TEST_MODEL_LOAD_OOM = $(TEST_BATCH:test-batch%=test-model-load-oom%)
TEST_MV_SCRATCH = $(TEST_BATCH:test-batch%=test-mv-scratch%)
TEST_MOE_HOST_BRIDGE = $(TEST_BATCH:test-batch%=test-moe-host-bridge%)
TEST_LORA_CHAINS = $(TEST_BATCH:test-batch%=test-lora-chains%)
TEST_MVT_CHAINS = $(TEST_BATCH:test-batch%=test-mvt-chains%)
TEST_DN_RECURRENCE = $(TEST_BATCH:test-batch%=test-dn-recurrence%)
TEST_ATTN_BW = $(TEST_BATCH:test-batch%=test-attn-bw%)
TEST_THREAD_DEFAULT = $(TEST_BATCH:test-batch%=test-thread-default%)
TEST_TPOOL_SPIN = $(TEST_BATCH:test-batch%=test-tpool-spin-bin%)
TEST_CUDA_VMM = $(TEST_BATCH:test-batch%=test-cuda-vmm-bin%)
TEST_INKLING2_THREADS = $(TEST_BATCH:test-batch%=test-inkling2-threads%)
TEST_INKLING2_FAST = $(TEST_BATCH:test-batch%=test-inkling2-fast%)
TEST_INKLING2_REQUANT = $(TEST_BATCH:test-batch%=test-inkling2-requant%)
TEST_INKLING2_KVQ8 = $(TEST_BATCH:test-batch%=test-inkling2-kvq8%)
TEST_INK2_POOL_BENCH_BIN = $(TEST_BATCH:test-batch%=test-ink2-pool-bench-bin%)
TEST_NVFP4_DOT = $(TEST_BATCH:test-batch%=test-nvfp4-dot%)
TEST_URING_ECACHE = $(TEST_BATCH:test-batch%=test-uring-ecache%)
TEST_RANS = $(TEST_BATCH:test-batch%=test-rans%)
TEST_INKLING2_VMATH = $(TEST_BATCH:test-batch%=test-inkling2-vmath%)
TEST_SEND_ERROR = $(TEST_BATCH:test-batch%=test-send-error%)
TEST_INKLING2_CUDA = test-inkling2-cuda-bin
BENCH_INKLING2_CUDA_CORE = bench-inkling2-cuda-core-bin
TEST_SLOW_NOTE = $(TEST_BATCH:test-batch%=test-slow-note%)
TEST_NEMOCHONK_M1 = $(TEST_BATCH:test-batch%=test-nemochonk-m1-bin%)
TEST_NEMOCHONK_M2 = $(TEST_BATCH:test-batch%=test-nemochonk-m2-bin%)
TEST_NEMOCHONK_M3 = $(TEST_BATCH:test-batch%=test-nemochonk-m3-bin%)
TEST_NEMOCHONK_M4 = $(TEST_BATCH:test-batch%=test-nemochonk-m4-bin%)
TEST_NEMOCHONK_M5 = $(TEST_BATCH:test-batch%=test-nemochonk-m5-bin%)
TEST_KIMI = $(TEST_BATCH:test-batch%=test-kimi-bin%)
TEST_VISION_ENCODERS = $(TEST_BATCH:test-batch%=test-vision-encoders-bin%)
TEST_VISION_LORA_GRAD = $(TEST_BATCH:test-batch%=test-vision-lora-grad-bin%)

# Every module header, so a change to any of them rebuilds. runner.h was one
# file until 0.1.5; the split (RNR-018) would otherwise have quietly narrowed
# what `make` considers a dependency.
HDR = $(wildcard src/*.h)

# Quant arithmetic is the numerical identity boundary.  Keep it in a separate
# translation unit with fast-math explicitly disabled; the rest of the engine
# retains -ffast-math.  The final -fno-fast-math also defeats a hostile or
# distro-supplied CFLAGS that enabled it before our filtered flags.
QUANTS_OBJ = $(OBJDIR)/quants.o
QUANTS_CFLAGS = $(filter-out -ffast-math,$(CFLAGS)) -fno-fast-math

# The offline GGUF quantizer (--quantize) is quant arithmetic too: its
# writers port ggml's algorithms, and their rounding must be the IEEE
# arithmetic those algorithms are written for, not -ffast-math's.
# Under -ffast-math the reciprocal id=1/d and the roundf boundary drifted,
# tipping ~1-code-per-block differences vs ggml on identical input while the
# fp16 block scale still matched. Build it fast-math-free, like quants.o.
QUANTIZE_OBJ = $(OBJDIR)/quantize.o
# ... and without floating-point contraction. A compiler that fuses a
# multiply and an add into one FMA rounds once where ggml's reference rounds
# twice; clang does that by default (and GCC more), and on a real BF16 tensor
# it moved 88 of 27,648 q4_0 blocks, 34 of 3,456 q4_k and 8 of 3,456 q6_k
# super-blocks off ggml's bytes by one rounding step. Uncontracted, every
# compiler gives the same bytes, and test_quantize's ggml golden checks the
# writers agree with ggml's built the same way on its rows (Runner keeps its
# own evaluation order where it differs: R4.56). The object depends on this
# Makefile so a change of these flags rebuilds it.
QUANTIZE_CFLAGS = $(QUANTS_CFLAGS) -ffp-contract=off
# R8.29: the learning-rate schedule (warmup + cosine) must agree bit for bit
# between default and T3 builds; build it without fast-math or FMA contraction.
TRAIN_LR_OBJ = $(OBJDIR)/train_lr.o
TRAIN_LR_CFLAGS = $(filter-out -ffast-math,$(CFLAGS)) -fno-fast-math -ffp-contract=off
# R22.11 PR 3b: Qwen4's indexer scores and selection (src/qsa_score.c), one fixed arithmetic on every build, so
# its own object with fast-math and FMA contraction off, as train_lr.o is; it rides beside the Inkling objects
# wherever model.c is linked. test-makefile-sane checks its compile line, default and T3.
QSA_SCORE_OBJ = $(OBJDIR)/qsa_score.o
QSA_SCORE_CFLAGS = $(filter-out -ffast-math,$(CFLAGS)) -fno-fast-math -ffp-contract=off
# R6.164: portable math lives in ONE strictly compiled object (src/pmath.c).
# Every other file sees declarations only (src/pmath.h), so -ffast-math can
# never fold Cody-Waite reductions or contract Horner steps at inlined sites.
# -fno-trapping-math keeps strict IEEE-754 values (zero reassociation, zero
# FMA contraction, bit-exact to T3) while allowing GCC/Clang to vectorize
# p_expf_arr / p_expf_sub_arr across independent lanes.
PMATH_STRICT_FLAGS = -fno-fast-math -ffp-contract=off
PMATH_STRICT_DEFS = -DRUNNER_PMATH_STRICT_BODIES -DRUNNER_PMATH_IMPL
PMATH_STRICT = $(PMATH_STRICT_FLAGS) $(PMATH_STRICT_DEFS)
PMATH_OBJ = $(OBJDIR)/pmath.o
PMATH_CFLAGS = $(filter-out -ffast-math,$(CFLAGS)) $(PMATH_STRICT_FLAGS) -fno-trapping-math $(PMATH_STRICT_DEFS)
PMATH_SAN_OBJ = $(OBJDIR)/pmath-san.o
PMATH_ASAN_OBJ = $(OBJDIR)/pmath-asan.o
PMATH_TSAN_OBJ = $(OBJDIR)/pmath-tsan.o
PMATH_FUZZ_OBJ = $(OBJDIR)/pmath-fuzz.o
PMATH_FUZZ_REPLAY_OBJ = $(OBJDIR)/pmath-fuzz-replay.o

# These used to carry FORCE (rebuild on every invocation) because the
# requested CC/CFLAGS were not encoded anywhere, and reusing a native
# developer object in a portable release or cross build would be a
# correctness bug. The object directory is now keyed by CC and CFLAGS (see
# the object layer below; QUANTS_CFLAGS derives from CFLAGS), so a different
# flag set is a different object and FORCE, which had each of `make test`'s
# 17 sub-makes recompile both objects and relink `runner`, is not needed.
#
# .DEFAULT_GOAL, because this rule sits ABOVE `runner` and a rule is make's
# default goal by position: without the pin, bare `make` built ONE object
# file and exited 0. Local flows always name a target, so only CI's bare
# `make` jobs (windows smoke, consumer-compatibility) caught it.
.DEFAULT_GOAL := runner
$(QUANTS_OBJ): src/quants.c $(HDR)
	mkdir -p $(dir $@)
	$(CC) $(QUANTS_CFLAGS) -I src -c src/quants.c -o $@

# R4.48.6: Inkling 2 Mini's engine, its GGUF weight source, its decoded-expert cache and the model_t seam. The engine's
# claim is a serial, uncontracted float32 order (bit for bit against the publisher's reference), so these build with
# fast-math off and contraction off, as the engine's own test targets do; the rest of the binary keeps -ffast-math.
INKLING2_CFLAGS = $(filter-out -ffast-math,$(CFLAGS)) -fno-fast-math -ffp-contract=off -DRUNNER_PMATH_STRICT_BODIES
INKLING2_SRC = src/inkling2.c src/inkling2_bwd.c src/inkling2_gguf.c src/inkling2_ecache.c src/inkling2_model.c src/nemochonk_fit.c src/nemochonk_model.c src/kimi_uring.c src/kimi_fit.c src/kimi_model.c src/vision.c
INKLING2_OBJS = $(OBJDIR)/inkling2.o $(OBJDIR)/inkling2_bwd.o $(OBJDIR)/inkling2_gguf.o $(OBJDIR)/inkling2_ecache.o $(OBJDIR)/inkling2_model.o $(OBJDIR)/nemochonk_fit.o $(OBJDIR)/nemochonk_model.o $(OBJDIR)/kimi_uring.o $(OBJDIR)/kimi_fit.o $(OBJDIR)/kimi_model.o $(OBJDIR)/vision.o
$(OBJDIR)/inkling2.o: src/inkling2.c $(HDR)
	mkdir -p $(dir $@)
	$(CC) $(INKLING2_CFLAGS) -I src -c src/inkling2.c -o $@
$(OBJDIR)/inkling2_bwd.o: src/inkling2_bwd.c $(HDR)
	mkdir -p $(dir $@)
	$(CC) $(INKLING2_CFLAGS) -I src -c src/inkling2_bwd.c -o $@
$(OBJDIR)/inkling2_gguf.o: src/inkling2_gguf.c $(HDR)
	mkdir -p $(dir $@)
	$(CC) $(INKLING2_CFLAGS) -I src -c src/inkling2_gguf.c -o $@
$(OBJDIR)/inkling2_ecache.o: src/inkling2_ecache.c $(HDR)
	mkdir -p $(dir $@)
	$(CC) $(INKLING2_CFLAGS) -I src -c src/inkling2_ecache.c -o $@
$(OBJDIR)/inkling2_model.o: src/inkling2_model.c $(HDR)
	mkdir -p $(dir $@)
	$(CC) $(INKLING2_CFLAGS) -I src -c src/inkling2_model.c -o $@

$(QUANTIZE_OBJ): src/quantize.c $(HDR) Makefile
	mkdir -p $(dir $@)
	$(CC) $(QUANTIZE_CFLAGS) -I src -c src/quantize.c -o $@

$(OBJDIR)/nemochonk_derive.o: src/nemochonk_derive.c $(HDR) Makefile
	mkdir -p $(dir $@)
	$(CC) $(QUANTIZE_CFLAGS) -I src -c src/nemochonk_derive.c -o $@

$(OBJDIR)/nemochonk_fit.o: src/nemochonk_fit.c $(HDR) Makefile
	mkdir -p $(dir $@)
	$(CC) $(INKLING2_CFLAGS) -I src -c src/nemochonk_fit.c -o $@

$(OBJDIR)/nemochonk_model.o: src/nemochonk_model.c $(HDR) Makefile
	mkdir -p $(dir $@)
	$(CC) $(INKLING2_CFLAGS) -I src -c src/nemochonk_model.c -o $@

$(OBJDIR)/kimi_derive.o: src/kimi_derive.c $(HDR) Makefile
	mkdir -p $(dir $@)
	$(CC) $(QUANTIZE_CFLAGS) -I src -c src/kimi_derive.c -o $@

$(OBJDIR)/kimi_uring.o: src/kimi_uring.c $(HDR) Makefile
	mkdir -p $(dir $@)
	$(CC) $(INKLING2_CFLAGS) -I src -c src/kimi_uring.c -o $@

$(OBJDIR)/kimi_fit.o: src/kimi_fit.c $(HDR) Makefile
	mkdir -p $(dir $@)
	$(CC) $(INKLING2_CFLAGS) -I src -c src/kimi_fit.c -o $@

$(OBJDIR)/kimi_model.o: src/kimi_model.c $(HDR) Makefile
	mkdir -p $(dir $@)
	$(CC) $(INKLING2_CFLAGS) -I src -c src/kimi_model.c -o $@

$(OBJDIR)/vision.o: src/vision.c $(HDR) Makefile
	mkdir -p $(dir $@)
	$(CC) $(INKLING2_CFLAGS) -I src -c src/vision.c -o $@

$(TRAIN_LR_OBJ): src/train_lr.c $(HDR) Makefile
	mkdir -p $(dir $@)
	$(CC) $(TRAIN_LR_CFLAGS) -I src -c src/train_lr.c -o $@

$(QSA_SCORE_OBJ): src/qsa_score.c $(HDR) Makefile
	mkdir -p $(dir $@)
	$(CC) $(QSA_SCORE_CFLAGS) -I src -c src/qsa_score.c -o $@
$(PMATH_OBJ): src/pmath.c src/pmath.h Makefile
	mkdir -p $(dir $@)
	$(CC) $(PMATH_CFLAGS) -I src -c src/pmath.c -o $@

$(PMATH_SAN_OBJ): src/pmath.c src/pmath.h Makefile
	mkdir -p $(dir $@)
	$(CC) $(SAN_FLAGS) $(PMATH_STRICT) -I src -c src/pmath.c -o $@

$(PMATH_ASAN_OBJ): src/pmath.c src/pmath.h Makefile
	mkdir -p $(dir $@)
	$(CC) -O1 -g $(TEST_BATCH_OWNER_SAN) -fno-omit-frame-pointer $(PMATH_STRICT) -std=gnu11 -Wall -I src -c src/pmath.c -o $@

$(PMATH_TSAN_OBJ): src/pmath.c src/pmath.h Makefile
	mkdir -p $(dir $@)
	$(CC) $(TSAN_FLAGS) $(PMATH_STRICT) -I src -c src/pmath.c -o $@

$(PMATH_FUZZ_OBJ): src/pmath.c src/pmath.h Makefile
	mkdir -p $(dir $@)
	$(FUZZ_CLANG) $(FUZZ_FLAGS) $(FUZZ_EXTRA_FLAGS) $(PMATH_STRICT) -c src/pmath.c -o $@

$(PMATH_FUZZ_REPLAY_OBJ): src/pmath.c src/pmath.h Makefile
	mkdir -p $(dir $@)
	$(FUZZ_CLANG) $(filter-out $(FUZZ_INSTRUMENTATION),$(FUZZ_FLAGS)) -fsanitize=address,undefined $(PMATH_STRICT) -c src/pmath.c -o $@

# ---------------------------------------------------------------- object layer
# Every test binary used to recompile the engine from source (model.c alone
# 49 times per `make test`, ~13 of its 19 CI minutes). The shared engine
# sources are now compiled ONCE with exactly $(CFLAGS) and the standard test
# rules link the objects: the same flags, the same code, one compile.
# What stays on sources, deliberately: `runner` itself and its -D test
# variants (SRC), the sanitizer builds, the QUANTS_CFLAGS kernels
# and the -O0 interface stub -- every rule
# whose flags differ from $(CFLAGS) keeps compiling what it links.
#
# The objects live under a directory keyed by CC and CFLAGS (a cksum of the
# exact command prefix), so a native developer build, a portable release
# build and a cross build never share an object: a different flag set is a
# different directory, not a timestamp comparison that GNU make 3.81 (the
# macOS default) resolves to whole seconds. The hazard the quant objects'
# old FORCE guarded is answered by construction rather than by rebuilding
# them in every one of `make test`'s 17 sub-makes.
ENGINE_OBJ_NAMES = gguf compat uring_io rans tokenizer model sample vramreg template \
                   jsonmode schema schema_tools jsre engine json envelope ed25519 ecdsa oms http \
                   registry provenance respstore receipts watermark kvsnap session scheduler completion api_responses api_anthropic server hfhub
# ML-DSA-44 receipt signatures. Define the object list before the
# NemoChonk targets, since make expands prerequisites as it reads them.
MLDSA_SRC = src/mldsa.c $(wildcard src/mldsa/*.c)
MLDSA_OBJ = $(OBJDIR)/mldsa.o $(patsubst src/mldsa/%.c,$(OBJDIR)/mldsa_%.o,$(wildcard src/mldsa/*.c))
ENGINE_OBJ = $(ENGINE_OBJ_NAMES:%=$(OBJDIR)/%.o) $(MLDSA_OBJ)
# the schema compiler and validator, and the native tool grammars built on them
SCHEMA_SRC = src/schema.c src/schema_tools.c src/jsre.c
SCHEMA_OBJ = $(OBJDIR)/schema.o $(OBJDIR)/schema_tools.o $(OBJDIR)/jsre.o
ifneq ($(filter src/metal.m,$(GPU_SRC)),)
GPU_OBJ = $(OBJDIR)/metal.o $(OBJDIR)/vision_metal.o
else
GPU_OBJ = $(OBJDIR)/cuda.o
endif

TEST_NEMOCHONK_M1_SRC = tests/test_nemochonk_m1.c $(OBJDIR)/nemochonk_derive.o $(OBJDIR)/nemochonk_fit.o \
                        $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(OBJDIR)/json.o $(OBJDIR)/envelope.o \
                        $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(QUANTS_OBJ) $(PMATH_OBJ) src/gpu_none.c
$(TEST_NEMOCHONK_M1): $(TEST_NEMOCHONK_M1_SRC) $(HDR)
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_NEMOCHONK_M1_SRC) -o $@ $(LDFLAGS)

.PHONY: test-nemochonk-m1 test-nemochonk-m2 test-nemochonk-m3 test-nemochonk-m4 test-nemochonk-m5
test-nemochonk-m1: $(TEST_NEMOCHONK_M1)
	./$(TEST_NEMOCHONK_M1)

TEST_NEMOCHONK_M2_SRC = tests/test_nemochonk_m2.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                        $(OBJDIR)/tokenizer.o $(OBJDIR)/template.o $(OBJDIR)/sample.o \
                        $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o $(QUANTS_OBJ) $(PMATH_OBJ)
$(TEST_NEMOCHONK_M2): $(TEST_NEMOCHONK_M2_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_NEMOCHONK_M2_SRC) -o $@ $(LDFLAGS)

test-nemochonk-m2: $(TEST_NEMOCHONK_M2)
	./$(TEST_NEMOCHONK_M2) $(NEMOCHONK_GGUF) $(NEMOCHONK_M2_VECTORS)

TEST_NEMOCHONK_M3_SRC = tests/test_nemochonk_m3.c $(OBJDIR)/nemochonk_derive.o $(OBJDIR)/rans.o \
                        $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o \
                        $(OBJDIR)/sample.o $(OBJDIR)/vramreg.o $(OBJDIR)/json.o $(OBJDIR)/envelope.o \
                        $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(QUANTS_OBJ) $(PMATH_OBJ) $(GPU_OBJ)
$(TEST_NEMOCHONK_M3): $(TEST_NEMOCHONK_M3_SRC) $(HDR)
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_NEMOCHONK_M3_SRC) -o $@ $(LDFLAGS)

test-nemochonk-m3: $(TEST_NEMOCHONK_M3)
	./$(TEST_NEMOCHONK_M3)

TEST_NEMOCHONK_M4_SRC = tests/test_nemochonk_m4.c $(OBJDIR)/nemochonk_derive.o $(OBJDIR)/rans.o \
                        $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o \
                        $(OBJDIR)/sample.o $(OBJDIR)/vramreg.o $(OBJDIR)/json.o $(OBJDIR)/envelope.o \
                        $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(QUANTS_OBJ) $(PMATH_OBJ) $(GPU_OBJ)
$(TEST_NEMOCHONK_M4): $(TEST_NEMOCHONK_M4_SRC) $(HDR)
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_NEMOCHONK_M4_SRC) -o $@ $(LDFLAGS)

test-nemochonk-m4: $(TEST_NEMOCHONK_M4)
	./$(TEST_NEMOCHONK_M4)

TEST_NEMOCHONK_M5_SRC = tests/test_nemochonk_m5.c $(OBJDIR)/nemochonk_derive.o $(OBJDIR)/rans.o \
                        $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o \
                        $(OBJDIR)/sample.o $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/engine.o \
                        $(OBJDIR)/vramreg.o $(OBJDIR)/json.o $(OBJDIR)/envelope.o \
                        $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(QUANTS_OBJ) $(PMATH_OBJ) $(GPU_OBJ)
$(TEST_NEMOCHONK_M5): $(TEST_NEMOCHONK_M5_SRC) $(HDR)
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_NEMOCHONK_M5_SRC) -o $@ $(LDFLAGS)

test-nemochonk-m5: $(TEST_NEMOCHONK_M5)
	./$(TEST_NEMOCHONK_M5)

TEST_KIMI_SRC = tests/test_kimi.c $(OBJDIR)/kimi_derive.o $(OBJDIR)/uring_io.o $(OBJDIR)/rans.o \
                $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o \
                $(OBJDIR)/sample.o $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/engine.o \
                $(OBJDIR)/vramreg.o $(OBJDIR)/json.o $(OBJDIR)/envelope.o \
                $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(QUANTS_OBJ) $(QUANTIZE_OBJ) $(PMATH_OBJ) $(GPU_OBJ)
$(TEST_KIMI): $(TEST_KIMI_SRC) $(HDR)
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_KIMI_SRC) -o $@ $(LDFLAGS)

.PHONY: test-kimi
test-kimi: $(TEST_KIMI)
	./$(TEST_KIMI)

TEST_VISION_ENCODERS_SRC = tests/test_vision_encoders.c $(OBJDIR)/npy.o $(filter-out tests/test_nemochonk_m3.c,$(TEST_NEMOCHONK_M3_SRC))
$(TEST_VISION_ENCODERS): $(TEST_VISION_ENCODERS_SRC) tests/test_stdout.h $(HDR)
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_VISION_ENCODERS_SRC) -o $@ $(LDFLAGS)

test-vision-encoders: $(TEST_VISION_ENCODERS)
	./$(TEST_VISION_ENCODERS) $(VISION_MMPROJ_DIR) $(VISION_GOLD_DIR)

TEST_VISION_LORA_GRAD_SRC = tests/test_vision_lora_grad.c $(filter-out tests/test_nemochonk_m3.c,$(TEST_NEMOCHONK_M3_SRC))
$(TEST_VISION_LORA_GRAD): $(TEST_VISION_LORA_GRAD_SRC) tests/test_stdout.h $(HDR)
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_VISION_LORA_GRAD_SRC) -o $@ $(LDFLAGS)

test-vision-lora-grad: $(TEST_VISION_LORA_GRAD)
	./$(TEST_VISION_LORA_GRAD)

TEST_VISION_METAL = $(TEST_BATCH:test-batch%=test-vision-metal-bin%)
TEST_VISION_LORA_METAL = $(TEST_BATCH:test-batch%=test-vision-lora-metal-bin%)
TEST_NC_METAL_MIXED = $(TEST_BATCH:test-batch%=test-nemochonk-metal-mixed-bin%)
ifeq ($(BUILD_OS),Darwin)
TEST_VISION_METAL_SRC = tests/test_vision_metal.m $(OBJDIR)/npy.o $(filter-out tests/test_nemochonk_m3.c,$(TEST_NEMOCHONK_M3_SRC))
$(TEST_VISION_METAL): $(TEST_VISION_METAL_SRC) tests/test_stdout.h $(HDR) src/kernels_metal_vision.h
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_VISION_METAL_SRC) -o $@ $(LDFLAGS)

TEST_VISION_LORA_METAL_SRC = tests/test_vision_lora_metal.m $(OBJDIR)/npy.o $(filter-out tests/test_nemochonk_m3.c,$(TEST_NEMOCHONK_M3_SRC))
$(TEST_VISION_LORA_METAL): $(TEST_VISION_LORA_METAL_SRC) tests/test_stdout.h $(HDR) src/kernels_metal_vision.h
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_VISION_LORA_METAL_SRC) -o $@ $(LDFLAGS)

TEST_NC_METAL_MIXED_SRC = tests/test_nemochonk_metal_mixed.m $(filter-out tests/test_nemochonk_m3.c,$(TEST_NEMOCHONK_M3_SRC))
$(TEST_NC_METAL_MIXED): $(TEST_NC_METAL_MIXED_SRC) tests/test_stdout.h $(HDR) src/kernels_metal_nc.h src/kernels_metal_mpp.h
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_NC_METAL_MIXED_SRC) -o $@ $(LDFLAGS)

test-vision-metal: $(TEST_VISION_METAL)
	RUNNER_VISION_MMPROJ_DIR="$(VISION_MMPROJ_DIR)" ./$(TEST_VISION_METAL)

test-vision-lora-metal: $(TEST_VISION_LORA_METAL)
	./$(TEST_VISION_LORA_METAL)

test-nemochonk-metal-mixed: $(TEST_NC_METAL_MIXED)
	./$(TEST_NC_METAL_MIXED)
else
test-vision-metal:
	@echo "test-vision-metal: skipped (not a Metal build)"
test-vision-lora-metal:
	@echo "test-vision-lora-metal: skipped (not a Metal build)"
test-nemochonk-metal-mixed:
	@echo "test-nemochonk-metal-mixed: skipped (not a Metal build)"
endif
.PHONY: test-vision-encoders test-vision-lora-grad test-vision-metal test-vision-lora-metal test-nemochonk-metal-mixed

# Require the Metal device route, its expert placement and zero live buffers on teardown.
# Compare the CPU and Metal trunk, ring restores and all three draft depths under dense
# and sparse attention.
TEST_NC_METAL_SPANS = $(TEST_BATCH:test-batch%=test-nc-metal-spans-bin%)
TEST_NC_METAL_SPANS_SRC = tests/test_nc_metal_spans.c $(filter-out tests/test_nemochonk_m3.c,$(TEST_NEMOCHONK_M3_SRC))
$(TEST_NC_METAL_SPANS): $(TEST_NC_METAL_SPANS_SRC) tests/test_stdout.h $(HDR)
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_NC_METAL_SPANS_SRC) -o $@ $(LDFLAGS)

# The launch contract first (tests/test_nc_metal_spans.c: every argument must hold the whole span its kernel reads or
# writes, the grid and threadgroup must be the kernel's, within the device's limits, or the launch is refused)
test-nemochonk-metal: $(TEST_NC_METAL_SPANS) $(TEST_NEMOCHONK_M3) $(TEST_NEMOCHONK_M4) $(TEST_NEMOCHONK_M5)
ifeq ($(BUILD_OS),Darwin)
	./$(TEST_NC_METAL_SPANS) > test-nemochonk-metal.out 2>&1 || { cat test-nemochonk-metal.out; exit 1; }
	grep -q "nc metal spans: every launch that does not fit" test-nemochonk-metal.out || \
	  { cat test-nemochonk-metal.out; echo "test-nemochonk-metal: the launch-contract checks did not run"; exit 1; }
	./$(TEST_NEMOCHONK_M3) > test-nemochonk-metal.out 2>&1 || { cat test-nemochonk-metal.out; exit 1; }
	grep -q "ok: Metal device trunk (experts on the CPU) == CPU 0-ULP, solo and batched; hot experts on the device" \
	  test-nemochonk-metal.out || \
	  { cat test-nemochonk-metal.out; echo "test-nemochonk-metal: m3's device arms did not run"; exit 1; }
	grep -q "backend=metal, hot=16/16 experts, .*routed experts: 32 on the device, 0 on the CPU" test-nemochonk-metal.out && \
	  grep -q "backend=metal+cpu(warm), hot=6/16 experts, .*routed experts: 12 on the device, 20 on the CPU" \
	  test-nemochonk-metal.out || \
	  { cat test-nemochonk-metal.out; echo "test-nemochonk-metal: the load line does not name the expert placement"; exit 1; }
	grep -q "ref == SIMD == Metal" test-nemochonk-metal.out || \
	  { cat test-nemochonk-metal.out; echo "test-nemochonk-metal: missing MXFP4 expert comparison"; exit 1; }
	grep -q "Metal == C-ref 0-ULP" test-nemochonk-metal.out || \
	  { cat test-nemochonk-metal.out; echo "test-nemochonk-metal: missing GDP comparison"; exit 1; }
	./$(TEST_NEMOCHONK_M4) > test-nemochonk-metal.out 2>&1 || { cat test-nemochonk-metal.out; exit 1; }
	grep -q "262,144-key CPU == Metal 0-ULP" test-nemochonk-metal.out || \
	  { cat test-nemochonk-metal.out; echo "test-nemochonk-metal: missing radix selection comparison"; exit 1; }
	./$(TEST_NEMOCHONK_M5) > test-nemochonk-metal.out 2>&1 || { cat test-nemochonk-metal.out; exit 1; }
	grep -q "ok: Metal device trunk with DSA sparse attention" test-nemochonk-metal.out && \
	  grep -q "ok: Metal device Depth-3 MTP drafts .* == CPU 0-ULP at every depth" test-nemochonk-metal.out && \
	  grep -q "ok: 5-slot GDP ring on the Metal device path" test-nemochonk-metal.out || \
	  { cat test-nemochonk-metal.out; echo "test-nemochonk-metal: m5's device checks did not run"; exit 1; }
	@echo "test-nemochonk-metal: ok (launch contract; device trunk, hot experts and MTP drafts == CPU 0-ULP; placement named; dense and sparse attention; GDP ring)"
else
	@echo "test-nemochonk-metal: skipped (not a Metal build)"
endif

# R6.115: SSM_PRECISE in src/model.c uses float_control(precise, on) plus clang fp contract(off). Under -ffast-math
# (which implies -ffp-contract=fast) clang ignores contraction pragmas unless -ffp-contract=fast-honor-pragmas is
# given. Apply it ONLY to model.o on clang when -ffast-math is active (never global CFLAGS, where it leaks into
# QUANTS_CFLAGS and breaks i8_quant_act), leaving GCC (which uses optimize attributes) and all other units untouched.
CC_IS_CLANG := $(if $(findstring clang,$(shell $(CC) --version 2>/dev/null)),1,)
MODEL_CFLAGS = $(CFLAGS) $(if $(and $(CC_IS_CLANG),$(filter -ffast-math,$(CFLAGS)),$(if $(filter -ffp-contract=off,$(CFLAGS)),,1)),-ffp-contract=fast-honor-pragmas -Wno-overriding-option)

HEAD_SOFTCAP_CHECK = $(PYTHON) scripts/check-head-softcap.py $(OBJDIR)/model.o \
                     $(if $(filter -DRUNNER_PORTABLE_MATH%,$(MODEL_CFLAGS)),portable,libm) $(CC)

$(OBJDIR)/model.o: src/model.c $(HDR) Makefile scripts/check-head-softcap.py
	@mkdir -p $(dir $@)
	$(CC) $(MODEL_CFLAGS) -I src -c $< -o $@
ifeq ($(BUILD_OS),Linux)
ifeq ($(CC_IS_CLANG),)
ifneq ($(CI),)
	$(HEAD_SOFTCAP_CHECK)
endif
endif
endif

$(OBJDIR)/%.o: src/%.c $(HDR)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I src -c $< -o $@

# R6.67: the commit this build is made from, and whether its tracked files
# differ from it, stamped into provenance.o alone and stated by GET
# /v1/runner/provenance, so a record that pins a binary's bytes names the
# source that made them (scripts/tier-smoke.py) and not the checkout that
# happens to run the script. Only provenance.o is keyed to it: a new commit
# recompiles one file, and BUILD_ID (the flags' key) does not move. The stamp
# is rewritten only when its content changes. A tree without git stamps
# nothing, and the route says null.
# R6.99: actions/checkout and Git for Windows check out text files with CRLF
# under core.autocrlf=true, while MSYS2's own git leaves core.autocrlf unset
# and flags every text file as modified. Running the diff with
# core.autocrlf=true on Windows matches the checkout git (and stays clean if
# files on disk are already LF).
BUILD_GIT_DIFF = git$(if $(filter Windows,$(BUILD_OS)), -c core.autocrlf=true,)
BUILD_COMMIT := $(shell git rev-parse HEAD 2>/dev/null)
BUILD_DIRTY  := $(if $(BUILD_COMMIT),$(shell $(BUILD_GIT_DIFF) diff --quiet HEAD -- 2>/dev/null && echo 0 || echo 1),0)
$(OBJDIR)/build-commit.stamp: FORCE
	@mkdir -p $(dir $@)
	@want='$(BUILD_COMMIT) $(BUILD_DIRTY)'; \
	[ "$$(cat $@ 2>/dev/null)" = "$$want" ] || printf '%s\n' "$$want" > $@
# Every binary that compiles src/provenance.c takes the stamp: the object
# below, and each binary built from $(SRC) in one command (the sanitized
# runner-debug and the negative controls), which the stamp file also rebuilds.
# The sanitized suite's runner said commit null until they did.
BUILD_STAMP = -DRUNNER_BUILD_COMMIT='"$(BUILD_COMMIT)"' -DRUNNER_BUILD_DIRTY=$(BUILD_DIRTY)
$(OBJDIR)/provenance.o: src/provenance.c $(HDR) $(OBJDIR)/build-commit.stamp
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I src $(BUILD_STAMP) -c $< -o $@

$(OBJDIR)/mldsa_%.o: src/mldsa/%.c $(wildcard src/mldsa/*.h) src/mldsa.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I src -c $< -o $@

# cuda.c embeds kernels_ptx.h, metal.m the shader headers: a regenerated
# header must rebuild the backend object (the same rule `runner` carries)
$(OBJDIR)/cuda.o: src/cuda.c $(HDR) src/kernels_ptx.h src/kimi_ptx.h src/kimi_ptx120.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I src -c $< -o $@
$(OBJDIR)/metal.o: src/metal.m $(HDR) src/kernels_metal.h src/kernels_metal_ink2.h src/kernels_metal_nc.h src/kernels_metal_mpp.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I src -c $< -o $@
$(OBJDIR)/vision_metal.o: src/vision_metal.m $(HDR) src/kernels_metal_vision.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I src -c $< -o $@

SRC = src/gguf.c src/compat.c src/uring_io.c src/rans.c $(QUANTS_OBJ) $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) src/tokenizer.c src/model.c src/sample.c src/dpo.c \
      src/vramreg.c src/npy.c src/ref_logits.c \
      src/template.c src/jsonmode.c $(SCHEMA_SRC) $(QUANTIZE_OBJ) $(TRAIN_LR_OBJ) src/engine.c src/decide.c src/clef.c src/json.c src/envelope.c src/ed25519.c $(MLDSA_SRC) src/ecdsa.c src/oms.c src/http.c src/registry.c src/provenance.c src/lineage.c src/train_record.c src/respstore.c src/receipts.c src/watermark.c src/kvsnap.c src/session.c src/scheduler.c src/completion.c src/api_responses.c src/api_anthropic.c src/server.c src/hfhub.c src/bundle.c \
      src/nemochonk_derive.c src/kimi_derive.c src/derive_task.c src/derive.c src/main.c $(GPU_SRC)

# Cross-compile a static riscv64 binary with zig (no toolchain install;
# https://ziglang.org, `ZIG=path/to/zig`): the bit-exact configuration from
# docs/portable-bitexact-2026-09-05.md, strict float, portable math and
# canonical kernels, CUDA backend compiled in but dormant.
# Runs under qemu-riscv64 (user mode) or on an RVA20+ board; not a release
# target. `make cross-riscv64 && qemu-riscv64 ./runner-riscv64 --help`.
ZIG ?= zig
CROSS_TARGET ?= riscv64-linux-musl
CROSS_CFLAGS = -O3 -fno-fast-math -ffp-contract=off -std=gnu11 -Wno-unused-parameter \
               -DRUNNER_GPU_CUDA -DRUNNER_PORTABLE_MATH -DRUNNER_CANON_KERNELS \
               -include src/pmath.h -D_GNU_SOURCE
CROSS_SRC = $(filter-out $(GPU_SRC),$(filter %.c,$(SRC))) $(INKLING2_SRC) src/qsa_score.c \
            src/quants.c src/quantize.c src/train_lr.c src/pmath.c src/cuda.c
cross-riscv64:
	@rm -rf .build/cross-$(CROSS_TARGET) && mkdir -p .build/cross-$(CROSS_TARGET)
	@for f in $(CROSS_SRC); do \
	  extra=""; [ "$$f" = "src/pmath.c" ] && extra="$(PMATH_STRICT) -fno-trapping-math"; \
	  $(ZIG) cc -target $(CROSS_TARGET) $(CROSS_CFLAGS) $$extra -I src -c $$f \
	    -o .build/cross-$(CROSS_TARGET)/$$(basename $$f .c).o || exit 1; done
	$(ZIG) cc -target $(CROSS_TARGET) -static .build/cross-$(CROSS_TARGET)/*.o \
	  -o runner-$(CROSS_TARGET:%-linux-musl=%) -lm -lpthread
	@echo "runner-$(CROSS_TARGET:%-linux-musl=%): $$(wc -c < runner-$(CROSS_TARGET:%-linux-musl=%)) bytes"
.PHONY: cross-riscv64

# kernels_ptx.h is embedded into the binary by cuda.c — a pull that changes
# ONLY the regenerated PTX header must rebuild, or benchmarks silently run
# yesterday's kernels (this bit a publication run on 2026-07-29).
# Reuse the flag-keyed objects that focused tests already link. Special
# quantization and crypto objects keep their existing compilation rules.
RUNNER_OBJ = $(patsubst src/%.c,$(OBJDIR)/%.o,$(filter-out $(MLDSA_SRC),$(filter %.c,$(SRC)))) \
             $(patsubst src/%.m,$(OBJDIR)/%.o,$(filter %.m,$(SRC))) \
             $(QUANTS_OBJ) $(QUANTIZE_OBJ) $(TRAIN_LR_OBJ) $(MLDSA_OBJ) $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ)
# The Windows executable's resources: the UTF-8 application manifest. A build
# without it is a runner that reads a non-ASCII -p prompt in the ANSI code
# page (cp1252 on a Western European system, "?" for what that cannot
# spell), so a missing windres stops the build instead of quietly dropping
# the manifest.
ifeq ($(BUILD_OS),Windows)
RUNNER_RES_OBJ = $(OBJDIR)/win_manifest.o
RUNNER_OBJ += $(RUNNER_RES_OBJ)
$(RUNNER_RES_OBJ): src/runner.rc src/runner.manifest
	@mkdir -p $(dir $@)
	@command -v $(WINDRES) > /dev/null 2>&1 || { \
	  echo "error: '$(WINDRES)' not found. It embeds runner.exe's UTF-8 manifest (src/runner.rc)," >&2; \
	  echo "       without which non-ASCII prompts, paths and environment values are misread." >&2; \
	  echo "       Install binutils (MSYS2 UCRT64: pacman -S mingw-w64-ucrt-x86_64-binutils)" >&2; \
	  echo "       or name the resource compiler with WINDRES=<path>." >&2; exit 1; }
	$(WINDRES) -I src -O coff -i src/runner.rc -o $@
# The same executable without that manifest: what an older Windows, or one
# whose manifest was stripped, runs, in the machine's ANSI code page.
# tests/test_utf8_io.py holds it to the same tokens, paths and cache as
# runner.exe, which is what tests compat.c's own wide reads.
RUNNER_NO_MANIFEST = runner-no-manifest.exe
$(RUNNER_NO_MANIFEST): $(filter-out $(RUNNER_RES_OBJ),$(RUNNER_OBJ)) $(HDR) src/kernels_ptx.h
	$(CC) $(CFLAGS) $(filter-out $(RUNNER_RES_OBJ),$(RUNNER_OBJ)) -o $@ $(LDFLAGS)
else
RUNNER_NO_MANIFEST =
endif
$(OBJDIR)/%.o: src/%.m $(HDR)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I src -c $< -o $@
# The executable is keyed too: switching back from T3 must not keep a newer
# T3 runner merely because the default objects are older. Comparison keeps no-op
# builds cheap while selecting the exact configured executable on every call.
# The copy lands under a temporary name and is renamed over the old file, so
# it is a new file and never the old one rewritten: on macOS, a process still
# running from the old file (a server left up) gets every later launch of a
# file rewritten under it SIGKILLed at exec, which every test then reports as
# "runner exited during startup", returncode -9, no log.
$(OBJDIR)/$(RUNNER_EXE): $(RUNNER_OBJ) $(HDR) src/kernels_ptx.h
	$(CC) $(CFLAGS) $(RUNNER_OBJ) -o $@ $(LDFLAGS)
# ./runner is a copy of the build-tree binary, refreshed whenever the two
# differ; test-python-sanitized points it at runner-debug for its run.
RUNNER_COPY_FROM ?= $(OBJDIR)/$(RUNNER_EXE)
runner: $(OBJDIR)/$(RUNNER_EXE) FORCE
	@$(PYTHON) -c "import filecmp,os,shutil; src='$(RUNNER_COPY_FROM)'; dst='$(RUNNER_EXE)'; same=os.path.exists(dst) and filecmp.cmp(src,dst,shallow=False); same or (shutil.copy2(src,dst+'.tmp'), os.replace(dst+'.tmp',dst))"

# Local negative controls for scripts/write-stall.py. These compile from the
# same sources and embedded kernels as runner; they are not release artifacts.
runner-no-write-timeout: $(SRC) $(HDR) src/kernels_ptx.h $(OBJDIR)/build-commit.stamp
	$(CC) $(CFLAGS) $(BUILD_STAMP) -DRUNNER_TEST_NO_WRITE_TIMEOUT $(SRC) -o $@ $(LDFLAGS)

runner-sigpipe-default: $(SRC) $(HDR) src/kernels_ptx.h $(OBJDIR)/build-commit.stamp
	$(CC) $(CFLAGS) $(BUILD_STAMP) -DRUNNER_TEST_SIGPIPE_DEFAULT $(SRC) -o $@ $(LDFLAGS)

# The rule that no blocking client write happens under the device turn, as a
# build: send_all ends the process if one does, and the turn runs without a GPU.
runner-turn-guard: $(SRC) $(HDR) src/kernels_ptx.h $(OBJDIR)/build-commit.stamp
	$(CC) $(CFLAGS) $(BUILD_STAMP) -DRUNNER_TEST_TURN_GUARD $(SRC) -o $@ $(LDFLAGS)

# Every translation unit, including quantization, must carry instrumentation.
# An optimized object linked into this binary silently loses its sanitizer gate.
SAN_FLAGS = -O0 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
            -fno-omit-frame-pointer -fno-fast-math -std=gnu11 -Wall $(GPU_BACKEND_DEF)
SAN_SRC = $(filter-out $(QUANTS_OBJ) $(PMATH_OBJ) $(QUANTIZE_OBJ) $(TRAIN_LR_OBJ) $(INKLING2_OBJS) $(QSA_SCORE_OBJ),$(SRC)) src/quants.c src/quantize.c src/train_lr.c $(INKLING2_SRC) src/qsa_score.c
debug: $(PMATH_SAN_OBJ) $(SAN_SRC) $(HDR) $(OBJDIR)/build-commit.stamp
	$(CC) $(SAN_FLAGS) $(BUILD_STAMP) $(PMATH_SAN_OBJ) $(SAN_SRC) -o runner-debug $(LDFLAGS)

# $(CFLAGS), not a hand-rolled flag list: schema bounds compile in the same
# -ffast-math configuration as the shipped binary. Building this test without
# those flags once gated behavior in a configuration that does not ship.
$(TEST_JSON_SCHEMA): tests/test_json_schema.c tests/jsre_cases.h $(OBJDIR)/json.o $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_json_schema.c $(OBJDIR)/json.o $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) -o $@ -lm

$(TEST_SVAL_WALK): tests/test_sval_walk.c $(OBJDIR)/json.o $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_sval_walk.c $(OBJDIR)/json.o $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) -o $@ -lm

# R2.18: the pattern automaton and the schema validator under ASan and UBSan:
# an overflow (a maxLength of INT_MAX) or a stray read in the automaton only
# fails loudly here. CI runs it in the sanitized conformance job.
test-schema-san: tests/test_jsre.c tests/jsre_cases.h tests/test_json_schema.c src/jsre.c $(SCHEMA_SRC) $(HDR)
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer \
	    -fno-fast-math -std=gnu11 -Wall -I src tests/test_jsre.c -o test-jsre-san $(LDFLAGS)
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer \
	    -fno-fast-math -std=gnu11 -Wall -I src tests/test_json_schema.c src/json.c src/jsonmode.c $(SCHEMA_SRC) \
	    -o test-json-schema-san -lm
	./test-jsre-san
	./test-json-schema-san

# R2.18: the pattern automaton against ECMA-262's verdicts (tests/jsre_cases.h,
# from scripts/gen-jsre-cases.py), its DFA cache under three pool budgets, its
# lengths against a forward search; pthread for the second-thread fill check.
# src/jsre.c is compiled into the test, under an allocator that counts bytes.
$(TEST_JSRE): tests/test_jsre.c tests/jsre_cases.h src/jsre.c $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_jsre.c -o $@ $(LDFLAGS)

# quants.c is needed for the ggml_type_* helpers gguf.c links against; CFLAGS
# (not the plainer flags above) so the AVX2 paths match a real build
TEST_TOK_SRC = tests/test_tokenizer.c $(OBJDIR)/gguf.o $(OBJDIR)/tokenizer.o $(OBJDIR)/compat.o $(QUANTS_OBJ)
$(TEST_TOKENIZER): $(TEST_TOK_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_TOK_SRC) -o $@ -lm

# the two merge implementations must agree on every input; see the test's header
TEST_TOK_MERGE = $(TEST_BATCH:test-batch%=test-tokenizer-merge%)
TEST_TOK_MERGE_SRC = tests/test_tokenizer_merge.c $(OBJDIR)/gguf.o $(OBJDIR)/tokenizer.o \
                     $(OBJDIR)/compat.o $(QUANTS_OBJ)
$(TEST_TOK_MERGE): $(TEST_TOK_MERGE_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_TOK_MERGE_SRC) -o $@ -lm

$(TEST_GGUF_SPLIT): tests/test_gguf_split_load.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_gguf_split_load.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) -o $@ $(LDFLAGS)

# difftok: tokenizer differential harness. Not part of `make test` -- it needs a
# real multi-GB model GGUF, which models/ is gitignored for. scripts/difftok.py
# builds it on demand and compares against the HuggingFace reference.
DIFFTOK_SRC = tests/difftok.c $(OBJDIR)/gguf.o $(OBJDIR)/tokenizer.o $(OBJDIR)/compat.o $(QUANTS_OBJ)
$(DIFFTOK): $(DIFFTOK_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(DIFFTOK_SRC) -o $@ -lm

TEST_TMPL_SRC = tests/test_template.c $(OBJDIR)/gguf.o $(OBJDIR)/tokenizer.o $(OBJDIR)/template.o $(SCHEMA_OBJ) $(OBJDIR)/jsonmode.o \
                $(OBJDIR)/json.o $(OBJDIR)/compat.o $(QUANTS_OBJ)
$(TEST_TEMPLATE): $(TEST_TMPL_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_TMPL_SRC) -o $@ -lm

TEST_PROMPT_MARKS_SRC = tests/test_prompt_marks.c $(OBJDIR)/gguf.o $(OBJDIR)/tokenizer.o $(OBJDIR)/template.o $(SCHEMA_OBJ) $(OBJDIR)/jsonmode.o \
                $(OBJDIR)/json.o $(OBJDIR)/compat.o $(QUANTS_OBJ)
$(TEST_PROMPT_MARKS): $(TEST_PROMPT_MARKS_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_PROMPT_MARKS_SRC) -o $@ -lm

# the strict tool envelope is only meaningful if the schema engine enforces
# it, so schema.c/jsonmode.c compile in and the tests drive the real validator
TEST_TOOLS_SRC = tests/test_tools.c $(OBJDIR)/gguf.o $(OBJDIR)/tokenizer.o $(OBJDIR)/template.o \
                 $(SCHEMA_OBJ) $(OBJDIR)/jsonmode.o $(OBJDIR)/json.o $(OBJDIR)/compat.o $(QUANTS_OBJ)
$(TEST_TOOLS): $(TEST_TOOLS_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_TOOLS_SRC) -o $@ -lm

# sampler presets and the greedy/penalty contract need no model, so the test
# links src/sample.c alone
$(TEST_SAMPLER): tests/test_sampler.c $(OBJDIR)/sample.o $(PMATH_OBJ) $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_sampler.c $(OBJDIR)/sample.o $(PMATH_OBJ) -o $@ -lm

# R4.48.50: the sampler's ranked order and its cost (tests/test_sample_order.c): no full-vocabulary comparison sort on
# the unfiltered overflow, and every pick equal to the sampler's before the change (a recorded golden table)
TEST_SAMPLE_ORDER = $(TEST_SAMPLER:test-sampler%=test-sample-order%)
$(TEST_SAMPLE_ORDER): tests/test_sample_order.c $(OBJDIR)/sample.o $(PMATH_OBJ) $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_sample_order.c $(OBJDIR)/sample.o $(PMATH_OBJ) -o $@ -lm

# compiles src/json.c directly into the test with instrumented allocators
$(TEST_JSON_OOM): tests/test_json_oom.c src/json.c src/json.h
	$(CC) $(CFLAGS) -I src tests/test_json_oom.c -o $@ -lm

# R3.72: a tiled turn's decode schedule (src/micro_sched.h, header-only): the
# recorder, the receipt's JSON and the --verify read, without a model
$(TEST_MICRO_SCHED): tests/test_micro_sched.c src/micro_sched.h src/json.c src/json.h
	$(CC) $(CFLAGS) -I src tests/test_micro_sched.c src/json.c -o $@ -lm

# compiles src/tokenizer.c into the test with instrumented allocators; gguf.c
# and friends link normally so their allocations stay outside the failure window
TEST_TOK_OOM_SRC = tests/test_tokenizer_oom.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ)
$(TEST_TOKENIZER_OOM): $(TEST_TOK_OOM_SRC) src/tokenizer.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_TOK_OOM_SRC) -o $@ -lm
# The code-point classes the BPE pre-tokenizers split on, against the Unicode
# charts; it includes src/tokenizer.c to reach the static classifiers.
TEST_TOK_CLASSES_SRC = tests/test_tokenizer_classes.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ)
$(TEST_TOK_CLASSES): $(TEST_TOK_CLASSES_SRC) src/tokenizer.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_TOK_CLASSES_SRC) -o $@ -lm

# same shape for the renderer: json.c and template.c are compiled into the test
# with instrumented allocators, tokenizer.c/gguf.c link normally
TEST_TMPL_OOM_SRC = tests/test_template_oom.c $(OBJDIR)/tokenizer.o $(OBJDIR)/gguf.o \
                    $(SCHEMA_OBJ) $(OBJDIR)/jsonmode.o $(OBJDIR)/compat.o $(QUANTS_OBJ)
$(TEST_TEMPLATE_OOM): $(TEST_TMPL_OOM_SRC) src/template.c src/json.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_TMPL_OOM_SRC) -o $@ -lm

# the atem tool-call mapper (R2.19.1): json.c, the schema units and template.c
# compiled into the test with instrumented allocators, so a failure anywhere in
# a mapping (the resolution, the compile, the fill, the stream) is injected
TEST_ATEM_OOM_SRC = tests/test_atem_oom.c $(OBJDIR)/tokenizer.o $(OBJDIR)/gguf.o \
                    $(OBJDIR)/jsonmode.o $(OBJDIR)/compat.o $(QUANTS_OBJ)
$(TEST_ATEM_OOM): $(TEST_ATEM_OOM_SRC) src/template.c src/json.c $(SCHEMA_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_ATEM_OOM_SRC) -o $@ -lm

# Every family's render contract at once: empty conversations, tools and
# thinking reach, the tool protocol, and capacity at every buffer size.
TEST_TMPL_FAMILIES_SRC = tests/test_template_families.c $(OBJDIR)/gguf.o $(OBJDIR)/tokenizer.o $(OBJDIR)/template.o \
                $(SCHEMA_OBJ) $(OBJDIR)/jsonmode.o $(OBJDIR)/json.o $(OBJDIR)/compat.o $(QUANTS_OBJ)
$(TEST_TEMPLATE_FAMILIES): $(TEST_TMPL_FAMILIES_SRC) tests/inkling_template_cases.h $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_TMPL_FAMILIES_SRC) -o $@ -lm

# schema.c, schema_tools.c and json.c compile into the test: enum/const
# literals are serialised through jv_dump, so builder failures are schema
# failure paths
$(TEST_SCHEMA_OOM): tests/test_schema_oom.c $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/jsonmode.o $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_schema_oom.c $(OBJDIR)/jsonmode.o -o $@ -lm

# shared model weights: needs the real model + backend, so it links the same
# sources the runner does minus the CLI/server front end
TEST_SHARED_SRC = tests/test_shared_weights.c src/gguf.c src/compat.c \
                  $(QUANTS_OBJ) src/model.c $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) src/vramreg.c $(GPU_SRC)
$(TEST_SHARED): $(TEST_SHARED_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_SHARED_SRC) -o $@ $(LDFLAGS)

# --mlock over the real load path: which ranges a load wires, the rollback of
# a lock that fails halfway, and a shared lock's lifetime, measured against
# the kernel's locked-memory limit. The fixture's per-layer token table sits
# between hot ranges, several pages wide at either page size.
TEST_MLOCK_SRC = tests/test_mlock.c src/gguf.c src/compat.c \
                 $(QUANTS_OBJ) src/model.c $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) src/vramreg.c $(GPU_SRC)
$(TEST_MLOCK): $(TEST_MLOCK_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_MLOCK_SRC) -o $@ $(LDFLAGS)
# R3.41: plat_willneed brings a whole unaligned range in on Linux
$(TEST_WILLNEED): tests/test_willneed.c src/compat.c $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_willneed.c src/compat.c -o $@ $(LDFLAGS)
# R18.13: post-bind Linux PTE population (MADV_POPULATE_READ)
TEST_POPULATE_SRC = tests/test_populate.c src/gguf.c src/compat.c \
                    $(QUANTS_OBJ) src/model.c $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) src/vramreg.c $(GPU_SRC)
$(TEST_POPULATE): $(TEST_POPULATE_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_POPULATE_SRC) -o $@ $(LDFLAGS)
test-es-mlock.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --eseries 3,256 test-es-mlock.gguf

# ASAN_MODEL selects the fixture for the sharing / split / no-identity gates.
# It was UNSET, so all three silently fell back to the 370 KB test.gguf —
# which is physically incapable of moving a VRAM budget, overflowing a
# file-size field, or forcing an eviction. The gates were not weak; their input
# was, and a green run said nothing about that. Prefer a real model when one is
# on the box; fall back to the fixture otherwise, and SAY WHICH either way, so
# a pass is never mistaken for coverage it did not have.
ASAN_MODEL ?= $(firstword $(wildcard models/SmolLM2-135M-Instruct-Q8_0.gguf \
                                     models/e2b-q40.gguf))

.PHONY: fixture-scale-note
fixture-scale-note:
	@if [ -z "$(ASAN_MODEL)" ]; then \
	  echo "note: gates below run against the 370 KB test.gguf — too small to"; \
	  echo "      exercise VRAM budgets, eviction or file-size limits. Set"; \
	  echo "      ASAN_MODEL=<real .gguf> to make those contracts testable."; \
	else \
	  echo "note: gates below run against $(ASAN_MODEL)"; \
	fi

# same test under ASan/UBSan: the free-exactly-once half of it only fails
# loudly here. Kept out of `make test` because a sanitized model load is slow.
test-shared-asan: $(PMATH_ASAN_OBJ) $(TEST_SHARED_SRC) $(HDR) test.gguf fixture-scale-note
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer \
	    -std=gnu11 -Wall $(GPU_BACKEND_DEF) -I src $(filter-out $(QUANTS_OBJ) $(PMATH_OBJ) $(INKLING2_OBJS) $(QSA_SCORE_OBJ),$(TEST_SHARED_SRC)) src/quants.c $(PMATH_ASAN_OBJ) $(INKLING2_SRC) src/qsa_score.c -o test-shared-asan-bin $(LDFLAGS)
	RUNNER_TEST_GPU_OFF=1 LSAN_OPTIONS=suppressions=tests/lsan.supp \
	    ./test-shared-asan-bin $(ASAN_MODEL)

# Prove the sharing gate is not vacuous, at fixture scale and on any backend.
# With the file identity unavailable both instances load privately, so
# test-shared-weights MUST go red — and it must go red for the sharing reason,
# not something incidental. A green run here means the gate can no longer
# detect lost sharing, which is the state it was in for its whole life before
# 2026-08-04 (see the CHANGELOG entries for the shared-weights split fix).
test-shared-noid: $(TEST_SHARED) fixture-scale-note
	@set -e; \
	if RUNNER_TEST_NO_FILE_ID=1 ./$(TEST_SHARED) $(ASAN_MODEL) > shared-noid.out 2>&1; then \
		echo "FAIL: test-shared-weights passed with no file identity —"; \
		echo "      the sharing gate cannot detect lost sharing and is vacuous."; \
		cat shared-noid.out; exit 1; \
	fi; \
	grep -q "cannot be keyed by file identity" shared-noid.out || { \
		echo "FAIL: nothing on stderr named the lost file identity"; \
		cat shared-noid.out; exit 1; }; \
	grep -q "instances share one layer array" shared-noid.out || { \
		echo "FAIL: red, but not for the lost-sharing reason"; \
		cat shared-noid.out; exit 1; }; \
	echo "shared-weights no-identity gate ok (red as required, and said why)"

# file identity at real-checkpoint size: model_file_identity() must key a
# 5 GB file, because losing the identity is what silently unshares weights
# (the fixture-scale gates can never see the >2 GB stat() cliff that did it)
TEST_FILE_ID = $(TEST_BATCH:test-batch%=test-file-identity%)
TEST_FILE_ID_SRC = tests/test_file_identity.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                   $(QUANTS_OBJ) $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_FILE_ID): $(TEST_FILE_ID_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_FILE_ID_SRC) -o $@ $(LDFLAGS)

TEST_SPAWN_EINTR = $(TEST_BATCH:test-batch%=test-spawn-eintr%)
$(TEST_SPAWN_EINTR): tests/test_spawn_eintr.c src/compat.c $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_spawn_eintr.c src/compat.c -o $@ $(LDFLAGS)

# A bare `runner` prints usage and fails: a script that probes the binary
# with no arguments gets text, never a hang.
# The binary must carry the kernels currently in the tree. check-generated.py
# compares src/kernels_metal.h to src/kernels.metal, but neither can see a
# STALE BINARY, and a kernel measured against one looks exactly like an honest
# result: on 2026-08-07 a q4_K change measured as no effect and a q5_K change
# as +4.6%, both against builds that did not contain them. make rebuilds
# correctly on a header change; the hazard is an A/B whose two builds land in
# the same second, where make's newer-than test keeps the old binary.
# Skips cleanly on a build with no embedded shader source (CUDA/CPU-only).
test-shader-embed: runner
	@set -e; \
	command -v $(PYTHON) >/dev/null 2>&1 || { \
		echo "shader embed: skip (no $(PYTHON) on this box)"; exit 0; }; \
	caps=$$(./runner --caps 2>/dev/null); \
	have=$$(printf '%s' "$$caps" | $(PYTHON) -c "import sys,json; g=json.load(sys.stdin).get('gpu') or {}; print(g.get('shader_source_sha256') or '')"); \
	if [ -z "$$have" ]; then echo "shader embed: skip (no embedded shader source in this build)"; exit 0; fi; \
	want=$$($(PYTHON) -c "import hashlib;print(hashlib.sha256(open('src/kernels.metal',encoding='utf-8').read().encode()).hexdigest())"); \
	if [ "$$have" != "$$want" ]; then \
		echo "FAIL: runner was built from different Metal shaders than src/kernels.metal"; \
		echo "  binary: $$have"; echo "  source: $$want"; \
		echo "  re-run scripts/embed-metal.py and rebuild"; exit 1; fi; \
	echo "shader embed ok (binary carries src/kernels.metal, $${have}...)"

test-bare-invocation: runner
	@set -e; \
	rc=0; out=$$(echo "" | ./runner 2>&1) || rc=$$?; \
	echo "$$out" | grep -q "usage:" || { \
		echo "FAIL: bare runner with piped stdin did not print usage"; exit 1; }; \
	[ $$rc -ne 0 ] || { echo "FAIL: bare runner exited 0 without doing anything"; exit 1; }; \
	echo "bare invocation ok (usage, nonzero exit)"

# RI-6: requested help is an ANSWER, not a diagnostic. `runner --help` is how
# a script or a package manifest discovers this binary's interface, so it goes
# to stdout and exits 0, stderr stays reserved for things that went wrong, and
# the help flags appear in the list they head. The parity gate below then keeps
# that list and the manual (MANUAL.md) from drifting apart.
test-help-interface: runner
	@set -e; \
	out=$$(./runner --help 2>/dev/null); \
	echo "$$out" | grep -q "usage:" || { \
		echo "FAIL: --help wrote no usage to stdout"; exit 1; }; \
	err=$$(./runner --help 2>&1 >/dev/null); \
	[ -z "$$err" ] || { \
		echo "FAIL: --help wrote to stderr: $$err"; exit 1; }; \
	./runner --help >/dev/null 2>&1 || { \
		echo "FAIL: --help exited non-zero"; exit 1; }; \
	echo "$$out" | grep -q -- "-h, --help" || { \
		echo "FAIL: --help omits -h/--help from its own option list"; exit 1; }; \
	err=$$(./runner --definitely-not-a-flag 2>&1 >/dev/null || true); \
	echo "$$err" | grep -q "unknown option" || { \
		echo "FAIL: an unknown option did not report on stderr"; exit 1; }; \
	rc=0; ./runner --definitely-not-a-flag >/dev/null 2>&1 || rc=$$?; \
	[ $$rc -ne 0 ] || { \
		echo "FAIL: an unknown option exited 0"; exit 1; }; \
	$(PYTHON) scripts/help-parity.py --binary ./$(RUNNER_EXE) --readme MANUAL.md; \
	echo "help interface ok (stdout, exit 0, flags listed, MANUAL.md in parity)"

# split-guard harness: same link as the shared-weights test — the guard lives
# in the GPU registry, so it needs the real backend
# NOT `test-split-guard%`: on POSIX $(TEST_BATCH) is `test-batch`, so that
# substitution produced `test-split-guard` — colliding with the .PHONY test
# target of the same name below. make then dropped this compile recipe
# ("overriding commands"), reported a circular self-dependency, and the guard
# binary was never built. The guard whose comment says "delete the guard and
# this goes red" could not go red, and `make test` never referenced it at all.
# Windows was unaffected only because `test-batch.exe` yields a distinct name.
TEST_SPLIT_GUARD = $(TEST_BATCH:test-batch%=test-split-guard-bin%)
TEST_SPLIT_GUARD_SRC = tests/test_split_guard.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                       $(QUANTS_OBJ) $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_SPLIT_GUARD): $(TEST_SPLIT_GUARD_SRC) $(HDR)
	$(CC) $(CFLAGS) $(GPU_BACKEND_DEF) -I src $(TEST_SPLIT_GUARD_SRC) -o $@ $(LDFLAGS)

# The split guard must be able to fire: a no-identity load of an already-
# resident path, forced to a different split, must be reported loudly. The
# harness self-skips (exit 0, says so) without a GPU backend; when it does
# run, the report line is the gate — delete the guard and this goes red.
# A harness that itself fails (a crash, or a missing device R6.90's gate
# turns into a failure) prints its log too: under set -e the bare call ended
# the recipe before any cat, and the failure came with no output at all.
test-split-guard: $(TEST_SPLIT_GUARD) test.gguf
	@set -e; rc=0; \
	./$(TEST_SPLIT_GUARD) $(ASAN_MODEL) > split-guard.out 2>&1 || rc=$$?; \
	if [ $$rc -ne 0 ]; then echo "FAIL: the split-guard harness exited $$rc"; cat split-guard.out; exit 1; fi; \
	if grep -q "^skip:" split-guard.out; then cat split-guard.out; exit 0; fi; \
	grep -q "re-decided the CPU/GPU split without a file identity" split-guard.out || { \
		echo "FAIL: forced split disagreement produced no loud report"; \
		cat split-guard.out; exit 1; }; \
	echo "split guard ok (no-identity split disagreement is reported loudly)"

# batched decode: same sources as the shared-weights test (real model +
# backend), because the property under test is a backend property
TEST_BATCH_SRC = tests/test_batch.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                 $(QUANTS_OBJ) $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_BATCH): $(TEST_BATCH_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_BATCH_SRC) -o $@ $(LDFLAGS)

# the loopback-only bind. Links nothing: it reads src/server.c and src/main.c
# and interrogates the built ./runner, so a bind address introduced anywhere --
# constant, flag, env var -- trips it. Depends on `runner` because the CLI half
# of the check needs the shipped binary rather than a comment about it.
$(TEST_BIND): tests/test_bind.c src/server.c src/main.c
	$(CC) $(CFLAGS) -I src tests/test_bind.c -o $@

$(TEST_HOST_HEADER): tests/test_host_header.c $(OBJDIR)/http.o $(OBJDIR)/json.o $(OBJDIR)/compat.o $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_host_header.c $(OBJDIR)/http.o $(OBJDIR)/json.o \
		$(OBJDIR)/compat.o -o $@ $(LDFLAGS)

# R4.48.25.1: every served error carries its whole message (src/http.c send_error_detail, over a socketpair)
$(TEST_SEND_ERROR): tests/test_send_error.c $(OBJDIR)/http.o $(OBJDIR)/json.o $(OBJDIR)/compat.o $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_send_error.c $(OBJDIR)/http.o $(OBJDIR)/json.o \
		$(OBJDIR)/compat.o -o $@ $(LDFLAGS)

# forkable KV prefixes: needs the real model, the real tokenizer and the real
# engine, because the property under test is that a forked cache produces the
# same logits the model would have produced by prefilling
TEST_PREFIX_SRC = tests/test_prefix.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o $(OBJDIR)/jsonmode.o \
                  $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_PREFIX): $(TEST_PREFIX_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_PREFIX_SRC) -o $@ $(LDFLAGS)

# recurrent-state cache seam (SSM tracer 4): same real-object link set as the
# prefix gate, because the property under test is the same — bit-identical
# logits — but on the recurrent (SSM) fold that a rewind must snapshot/restore.
TEST_RECURRENT_SRC = tests/test_recurrent_rewind.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o $(OBJDIR)/jsonmode.o \
                  $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o $(OBJDIR)/vramreg.o $(GPU_OBJ)
TEST_PENALTY_WINDOW_SRC = tests/test_penalty_window.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o $(OBJDIR)/jsonmode.o \
                  $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_PENALTY_WINDOW): $(TEST_PENALTY_WINDOW_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_PENALTY_WINDOW_SRC) -o $@ $(LDFLAGS)

# YaRN's frequency table against the publishers' reference ramps (gpt-oss
# unrounded, transformers' default rounded); the same link set as the
# penalty-window gate, since model_load is the interface under test
TEST_ROPE_YARN_SRC = tests/test_rope_yarn.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o $(OBJDIR)/jsonmode.o \
                  $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_ROPE_YARN): $(TEST_ROPE_YARN_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_ROPE_YARN_SRC) -o $@ $(LDFLAGS)

# per-family attention scales against the published configs (Gemma 3 27B's
# query_pre_attn_scalar is not its head width); same link set as above
TEST_ATTN_SCALE_SRC = $(TEST_ROPE_YARN_SRC:tests/test_rope_yarn.c=tests/test_attn_scale.c)
$(TEST_ATTN_SCALE): $(TEST_ATTN_SCALE_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_ATTN_SCALE_SRC) -o $@ $(LDFLAGS)

# the CPU dot route gate: dispatch of the one-row and small-batch matvec, and
# a same-process ratio canary for the multi-column dot (tests/test_dot_route.c)
TEST_DOT_ROUTE_SRC = $(TEST_ROPE_YARN_SRC:tests/test_rope_yarn.c=tests/test_dot_route.c)
$(TEST_DOT_ROUTE): $(TEST_DOT_ROUTE_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_DOT_ROUTE_SRC) -o $@ $(LDFLAGS)

$(TEST_RECURRENT): $(TEST_RECURRENT_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_RECURRENT_SRC) -o $@ $(LDFLAGS)

# phi3 LongRoPE: the factor set follows the sequence (R4.40). The fixture's
# original context is 32; the gate loads it at 96.
TEST_LONGROPE_SRC = $(TEST_RECURRENT_SRC:tests/test_recurrent_rewind.c=tests/test_longrope_sequence.c)
$(TEST_LONGROPE): $(TEST_LONGROPE_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_LONGROPE_SRC) -o $@ $(LDFLAGS)

# R3.60: on a CPU-only run a prompt's KV rows and logits do not depend on -b
# (tests/test_prefill_batch_identity.c). Its fixtures, made at run time: the
# 256-wide dense file in Q4_K and Q6_K, a MoE of 32 experts with 2 used in
# Q8_0, and gpt-oss with MXFP4 experts and sliding layers.
TEST_PREFILL_BATCH_SRC = $(TEST_RECURRENT_SRC:tests/test_recurrent_rewind.c=tests/test_prefill_batch_identity.c)
$(TEST_PREFILL_BATCH): $(TEST_PREFILL_BATCH_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_PREFILL_BATCH_SRC) -o $@ $(LDFLAGS)

test-phi3-longrope.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --arch phi3 --longrope-orig 32 test-phi3-longrope.gguf

# Its device arm (R4.40.2), every comparison CUDA against CUDA on the same
# fixture: G1 to G5 and the live controls L1 and L2 (tests/test_cuda_longrope.c),
# under RUNNER_REQUIRE_GRAPH_CAPTURE=1 so a decode graph that did not capture
# fails instead of passing eagerly. Without a CUDA device it fails as skipped.
TEST_CUDA_LONGROPE_SRC = $(TEST_RECURRENT_SRC:tests/test_recurrent_rewind.c=tests/test_cuda_longrope.c)
$(TEST_CUDA_LONGROPE): $(TEST_CUDA_LONGROPE_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_CUDA_LONGROPE_SRC) -o $@ $(LDFLAGS)

test-cuda-longrope: runner $(TEST_CUDA_LONGROPE) test-phi3-longrope.gguf
	RUNNER_REQUIRE_GRAPH_CAPTURE=1 ./$(TEST_CUDA_LONGROPE) test-phi3-longrope.gguf

# The premise the microbatch's column order rests on (R4.40.3): a batch on one
# factor set decoded in reversed column order (RUNNER_TEST_BATCH_REVERSE=1)
# gives every sequence the bits of the caller's order, at widths 2 to 8, on two
# dense fixtures, the phi3 one at its original context, and the wide fixture's
# Q4_K and Q6_K files
# (tests/test_cuda_batch_columns.c). Without a CUDA device it fails as skipped.
TEST_CUDA_BATCH_COLS_SRC = $(TEST_RECURRENT_SRC:tests/test_recurrent_rewind.c=tests/test_cuda_batch_columns.c)
$(TEST_CUDA_BATCH_COLS): $(TEST_CUDA_BATCH_COLS_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_CUDA_BATCH_COLS_SRC) -o $@ $(LDFLAGS)

# R3.82: qwen35 in the CUDA decode microbatch. Each sequence's logits AND its
# recurrent state (every DeltaNet state and conv history) after every step are
# the bits of that sequence decoded alone, at widths 2, 4 and 8, with membership
# and column order varying between rounds; RUNNER_BATCH_QWEN35=0 (the kill
# switch) declines the batch with the same bytes (tests/test_cuda_batch_q35.c).
# On the generated qwen35 fixture, a state-64 one (whose one-token step takes
# the column-split k_q35_delta1), and that one's Q8_0 and Q4_K quantizations
# (its 256-wide rows, ORNITH_TEST_FF=256, take Q4_K; the default fixture's 32
# and 64 fall back to Q5_0, which has no twin and declines the batch), which
# reach the quantized twins. Then the failure paths on the Q8_0 file
# (R3.82's second read): a member decoded alone with its first decode step
# failing (RUNNER_CUDA_INJECT_FAILURE) is the reference; an engaged batch
# reduced to one member, and a 2-member step, failing at the same step must
# give each member that reference's logits and state, and a 2-member step
# whose rollback copy fails too (RUNNER_TEST_Q35_ROLLBACK_FAIL=1 for the first
# member, 2 for the second after the first was rescued) must fail without
# serving logits or stepping a member again. After each fault run every device
# allocation must come back when the batch and the models are freed, and after
# a 2-member recovery the batch must hold none (it owns its reference to the
# members' upload: test-batch-owner-asan, run first).
# Without a CUDA build or device each run prints "ok (skipped)" and exits 0, as
# test-prefill-bits does; scripts/cuda-gate.sh fails the step if it skipped there.
TEST_CUDA_BATCH_Q35_SRC = $(TEST_RECURRENT_SRC:tests/test_recurrent_rewind.c=tests/test_cuda_batch_q35.c)
$(TEST_CUDA_BATCH_Q35): $(TEST_CUDA_BATCH_Q35_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_CUDA_BATCH_Q35_SRC) -o $@ $(LDFLAGS)

test-cuda-batch-q35: runner $(TEST_CUDA_BATCH_Q35) test-ornith.gguf
	$(MAKE) --no-print-directory test-batch-owner-asan
	@set -e; \
	ORNITH_TEST_STATE=64 ORNITH_TEST_FF=256 $(PYTHON) scripts/make-test-ornith.py test-ornith-batch-s64.gguf > /dev/null; \
	for q in q8_0 q4_k; do \
	  ./$(RUNNER_EXE) -m test-ornith-batch-s64.gguf --quantize test-ornith-batch-$$q.gguf --quant $$q > /dev/null 2>&1; \
	done; \
	for f in test-ornith.gguf test-ornith-batch-s64.gguf test-ornith-batch-q8_0.gguf test-ornith-batch-q4_k.gguf; do \
	  ./$(TEST_CUDA_BATCH_Q35) $$f 128 40; \
	  RUNNER_BATCH_QWEN35=0 ./$(TEST_CUDA_BATCH_Q35) $$f 128 12; \
	done; \
	f=test-ornith-batch-q8_0.gguf; \
	for k in 0 1; do RUNNER_CUDA_INJECT_FAILURE=2 ./$(TEST_CUDA_BATCH_Q35) $$f 128 3 fault-ref $$k test-batch-q35-ref$$k.txt; done; \
	RUNNER_CUDA_INJECT_FAILURE=3 ./$(TEST_CUDA_BATCH_Q35) $$f 128 3 fault-one test-batch-q35-ref0.txt; \
	RUNNER_CUDA_INJECT_FAILURE=3 ./$(TEST_CUDA_BATCH_Q35) $$f 128 3 fault-multi test-batch-q35-ref0.txt test-batch-q35-ref1.txt; \
	for nth in 1 2; do \
	  RUNNER_TEST_Q35_ROLLBACK_FAIL=$$nth RUNNER_CUDA_INJECT_FAILURE=3 \
	    ./$(TEST_CUDA_BATCH_Q35) $$f 128 3 fault-rollback test-batch-q35-ref0.txt test-batch-q35-ref1.txt; \
	done

# A decode microbatch owns its reference to the device data its members share:
# the members' backends can all be released while the batch lives (a failed
# qwen35 step's recovery), and the batch is freed after (tests/test_batch_owner.c).
# It includes src/cuda.c and needs no driver or device, so it runs on any host,
# under ASan and UBSan; a borrowed reference is a use-after-free there and an
# unreturned one a leak. test-cuda-batch-q35 runs it first.
TEST_BATCH_OWNER_SRC = tests/test_batch_owner.c src/gguf.c src/compat.c src/quants.c src/model.c $(INKLING2_SRC) src/qsa_score.c src/vramreg.c
# MinGW's gcc ships no sanitizer runtime (it stops at 'cannot read spec file
# libsanitizer.spec'), so a Windows build runs the same test without the
# sanitizers: its reference-count checks still fail a missing retain or release
# there, and the sanitized run is Linux's and macOS's.
TEST_BATCH_OWNER_SAN = $(if $(filter Windows,$(BUILD_OS)),,-fsanitize=address,undefined -fno-sanitize-recover=undefined)
test-batch-owner-asan: $(PMATH_ASAN_OBJ) $(TEST_BATCH_OWNER_SRC) src/cuda.c $(HDR) src/kernels_ptx.h
	$(CC) -O1 -g $(TEST_BATCH_OWNER_SAN) -fno-omit-frame-pointer \
	    -fno-fast-math -std=gnu11 -Wall -Wextra -Wno-unused-parameter -DRUNNER_GPU_CUDA -I src \
	    $(TEST_BATCH_OWNER_SRC) $(PMATH_ASAN_OBJ) -o test-batch-owner-asan-bin $(LDFLAGS)
	@# LeakSanitizer does not exist on macOS (ASan aborts on detect_leaks=1 there): the
	@# reference-count checks in the test still fail a missing release on that host.
	$(if $(filter Windows,$(BUILD_OS)),@echo "test-batch-owner-asan: no sanitizer runtime on this host: running the reference-count checks only",@true)
	ASAN_OPTIONS=detect_leaks=$(if $(filter Darwin,$(BUILD_OS)),0,1) ./test-batch-owner-asan-bin

# The K-quant twins the measured Phi-3.5-mini Q4_K_M runs (GEMVB_KQ) are sampled
# on the wide fixture's Q4_K and Q6_K files, made as test-cuda-batch-identity
# makes them.
test-cuda-batch-columns: runner $(TEST_CUDA_BATCH_COLS) test.gguf test-q8.gguf test-phi3-longrope.gguf test-ornith.gguf
	@set -e; \
	$(PYTHON) scripts/make-test-model.py --wide test-batch-wide.gguf > /dev/null; \
	for q in q4_k q6_k; do \
	  ./$(RUNNER_EXE) -m test-batch-wide.gguf --quantize test-batch-wide-$$q.gguf --quant $$q > /dev/null 2>&1; \
	done; \
	for f in "test.gguf 64" "test-q8.gguf 64" "test-phi3-longrope.gguf 32" \
	         "test-batch-wide-q4_k.gguf 64" "test-batch-wide-q6_k.gguf 64"; do \
	  RUNNER_REQUIRE_GRAPH_CAPTURE=1 ./$(TEST_CUDA_BATCH_COLS) $$f; done
	@set -e; \
	for f in test.gguf test-q8.gguf test-batch-wide-q4_k.gguf; do \
	  LORA_TARGETS=all LORA_ONLY= $(PYTHON) scripts/make-test-lora.py $$f test-batch-lora > /dev/null; \
	  RUNNER_REQUIRE_GRAPH_CAPTURE=1 ./$(TEST_CUDA_BATCH_COLS) $$f 64 test-batch-lora.adapter.gguf; \
	done
	LORA_TARGETS=qwen35 LORA_ONLY= $(PYTHON) scripts/make-test-lora.py test-ornith.gguf test-batch-lora-q35 > /dev/null
	./$(TEST_CUDA_BATCH_COLS) test-ornith.gguf 64 test-batch-lora-q35.adapter.gguf
	RUNNER_BATCH_QWEN35=0 ./$(TEST_CUDA_BATCH_COLS) test-ornith.gguf 64 test-batch-lora-q35.adapter.gguf decline
	$(PYTHON) scripts/make-test-moe.py test-batch-moe > /dev/null
	./$(RUNNER_EXE) --gpu off -m test-batch-moe.gemma4-moe.gguf --quantize test-batch-moe-q8.gguf --quant q8_0 > /dev/null 2>&1
	./$(RUNNER_EXE) --gpu off -m test-batch-moe.gemma4-moe.gguf --quantize test-batch-moe-q40.gguf --quant q4_0 > /dev/null 2>&1
	@set -e; \
	for f in test-batch-moe.gemma4-moe.gguf test-batch-moe.gemma4-moe-hetero.gguf test-batch-moe-q8.gguf test-batch-moe-q40.gguf; do \
	  RUNNER_REQUIRE_GRAPH_CAPTURE=1 ./$(TEST_CUDA_BATCH_COLS) $$f 64 moe 32; done
	RUNNER_MOE_TWIN=0 RUNNER_REQUIRE_GRAPH_CAPTURE=1 ./$(TEST_CUDA_BATCH_COLS) test-batch-moe-q40.gguf 64 moe 32
	RUNNER_MOE_LIMB=0 RUNNER_REQUIRE_GRAPH_CAPTURE=1 ./$(TEST_CUDA_BATCH_COLS) test-batch-moe-q40.gguf 64 moe 32
	$(PYTHON) scripts/make-test-mellum.py test-batch-mellum
	./$(RUNNER_EXE) --gpu off -m test-batch-mellum.gguf --quantize test-batch-mellum-q4k.gguf --quant q4_k > /dev/null 2>&1
	./$(RUNNER_EXE) --gpu off -m test-batch-mellum.gguf --quantize test-batch-mellum-q8.gguf --quant q8_0 > /dev/null 2>&1
	@set -e; \
	for f in test-batch-mellum.gguf test-batch-mellum-mixed.gguf test-batch-mellum-q4k.gguf test-batch-mellum-q8.gguf \
	         test-batch-moe.moe4.gguf test-batch-moe.gnonorm.gguf test-batch-moe.shexp.gguf test-batch-moe.shexpg.gguf test-batch-moe.gptoss-mxfp4.gguf; do \
	  RUNNER_MOE_TWIN=1 RUNNER_REQUIRE_GRAPH_CAPTURE=1 ./$(TEST_CUDA_BATCH_COLS) $$f 64 moe 32; done
	RUNNER_MOE_TWIN=0 RUNNER_REQUIRE_GRAPH_CAPTURE=1 ./$(TEST_CUDA_BATCH_COLS) test-batch-mellum-q4k.gguf 64 moe 32

# Request cancellation at the engine's prefill/decode poll boundaries.  The
# scheduler is included so its private batched loop is exercised without
# widening that loop into a public test API; the generated recurrent fixture
# makes stale-fold reuse observable as byte divergence.
TEST_REQUEST_STOP_SRC = tests/test_request_stop.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                  $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o \
                  $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o \
                  $(OBJDIR)/vramreg.o $(OBJDIR)/http.o $(GPU_OBJ)
$(TEST_REQUEST_STOP): $(TEST_REQUEST_STOP_SRC) src/scheduler.c $(HDR) test-ornith.gguf test-ornith-draft.gguf
	$(CC) $(CFLAGS) -I src $(TEST_REQUEST_STOP_SRC) -o $@ $(LDFLAGS)

# grammar fast-forward: same full-engine link as the prefix test — the gate
# is byte identity of a real constrained generation with the walk on and off
TEST_GRAMMAR_FF_SRC = tests/test_grammar_ff.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                  $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o \
                  $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o \
                  $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_GRAMMAR_FF): $(TEST_GRAMMAR_FF_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_GRAMMAR_FF_SRC) -o $@ $(LDFLAGS)

# the decision record's legal mass on hand-written logits (one engine step
# under an enum): the same full-engine link as the fast-forward gate
TEST_CHOICE_MASS_SRC = tests/test_choice_mass.c $(filter-out tests/test_grammar_ff.c,$(TEST_GRAMMAR_FF_SRC))
$(TEST_CHOICE_MASS): $(TEST_CHOICE_MASS_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_CHOICE_MASS_SRC) -o $@ $(LDFLAGS)

# The prompt-lookup search pinned against hand-computed proposals (the
# absolute anchor of --draft-lookup; the CLI identity gate is in
# tests/test_draft_lookup.py). Links the engine, so it takes engine.c's deps.
TEST_LOOKUP_DRAFT_SRC = tests/test_lookup_draft.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                  $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o \
                  $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o \
                  $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_LOOKUP_DRAFT): $(TEST_LOOKUP_DRAFT_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_LOOKUP_DRAFT_SRC) -o $@ $(LDFLAGS)

# the cross-process VRAM registry. Links only vramreg.c and compat.c: the
# free-VRAM figure arrives through a callback, so the whole module is drivable
# with synthetic numbers and the test needs no GPU, no model and no driver --
# which is what lets it run in CI.
$(TEST_VRAMREG): tests/test_vram_registry.c $(OBJDIR)/vramreg.o $(OBJDIR)/compat.o $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_vram_registry.c $(OBJDIR)/vramreg.o $(OBJDIR)/compat.o -o $@ $(LDFLAGS)

# weight-upload progress policy (src/upload_report.h), header only, no device
$(TEST_UPLOAD_REPORT): tests/test_upload_report.c src/upload_report.h
	$(CC) $(CFLAGS) -I src tests/test_upload_report.c -o $@ $(LDFLAGS)

# q8 KV tolerance gate: needs the tokenizer too, because it teacher-forces a
# fixed piece of real text rather than synthetic token ids
TEST_KV_TOL_SRC = tests/test_kv_tol.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_KV_TOL): $(TEST_KV_TOL_SRC) $(HDR) tests/kv_straddle.h
	$(CC) $(CFLAGS) -I src $(TEST_KV_TOL_SRC) -o $@ $(LDFLAGS)

# R6.41: a prompt's layer-0 KV rows are a batch-1 prefill's on CUDA's scalar route
TEST_PREFILL_BITS_SRC = tests/test_prefill_bits.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                        $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_PREFILL_BITS): $(TEST_PREFILL_BITS_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_PREFILL_BITS_SRC) -o $@ $(LDFLAGS)

# the --kv fp4 cache codec (UE4M3 ceiling scale + E2M1 nibbles) against its
# inverse and the dequantised dot; the reference every backend's cache bytes
# are held to
$(TEST_KV_FP4): tests/test_kv_fp4.c $(QUANTS_OBJ) $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_kv_fp4.c $(QUANTS_OBJ) -o $@ $(LDFLAGS)

# the CUDA KV store kernel against the CPU encoders, byte for byte (the twin
# of test-metal-kv-fp4): loads the driver API dynamically and JITs the
# committed PTX, so it builds without a CUDA toolkit and skips without a driver
TEST_CUDA_KVFP4 = $(TEST_BATCH:test-batch%=test-cuda-kvfp4%)
$(TEST_CUDA_KVFP4): tests/test_cuda_kvfp4.c src/kernels_ptx.h $(QUANTS_OBJ) $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_cuda_kvfp4.c $(QUANTS_OBJ) -o $@ $(LDFLAGS)
test-cuda-kv-fp4: $(TEST_CUDA_KVFP4)
	./$(TEST_CUDA_KVFP4)

# Bit-identity gate for k_qknorm_full against shipped k_qknorm (R18.12.8):
# standalone driver API test, builds without a CUDA toolkit and skips without a driver
TEST_CUDA_QKNORM_FULL = $(TEST_BATCH:test-batch%=test-cuda-qknorm-full-bin%)
$(TEST_CUDA_QKNORM_FULL): tests/test_cuda_qknorm_full.c src/kernels_ptx.h src/kernels_params.h
	$(CC) $(CFLAGS) -I src tests/test_cuda_qknorm_full.c -o $@ $(LDFLAGS)
test-cuda-qknorm-full: $(TEST_CUDA_QKNORM_FULL)
	./$(TEST_CUDA_QKNORM_FULL)

# Direct IQ MoE parity against the bundled indirect and by-expert kernels.
TEST_CUDA_MOE_TWIN_IQ = $(TEST_BATCH:test-batch%=test-cuda-moe-twin-iq%)
$(TEST_CUDA_MOE_TWIN_IQ): tests/test_cuda_moe_twin_iq.c tests/test_stdout.h src/kernels_ptx.h src/kernels_params.h src/kernel_args.h
	$(CC) $(CFLAGS) -I src tests/test_cuda_moe_twin_iq.c -o $@ $(LDFLAGS)

# G1a (R22.11 PR 3c): Qwen4's indexer kernels, k_qsa_score and k_qsa_select, bit for bit against the strict CPU
# function (qsa_score.o) on identical inputs: generated rows (the admitted geometry, ties at the cut, ties across
# the selection's scan blocks, the zero plateau, a tail, 8,304 groups, injected faults) and the toy's own traced
# queries and group keys, which must first give the forward's own traced selection. Standalone driver-API test, as
# test-cuda-qknorm-full: builds without a CUDA toolkit and skips without a driver.
TEST_CUDA_QSA = $(TEST_BATCH:test-batch%=test-cuda-qsa%)
$(TEST_CUDA_QSA): tests/test_cuda_qsa.c src/kernels_ptx.h src/kernels_params.h src/qsa_score.h $(QSA_SCORE_OBJ)
	$(CC) $(CFLAGS) -I src tests/test_cuda_qsa.c $(QSA_SCORE_OBJ) -o $@ $(LDFLAGS) -lm
test-cuda-qwen4: runner $(TEST_CUDA_QSA)
	@rm -rf .build/qsa-trace && mkdir -p .build/qsa-trace
	QWEN4EXP_TEST_FUSED=1 QWEN4EXP_TEST_TOPK=8 $(PYTHON) scripts/make-test-qwen4exp.py .build/qsa-trace/q4.gguf > /dev/null
	CUDA_VISIBLE_DEVICES=-1 RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_QSA_TRACE=.build/qsa-trace/t ./$(RUNNER_EXE) \
	  -m .build/qsa-trace/q4.gguf --score --gpu off -c 256 \
	  -p "hello world one two three four five six seven eight nine ten hello world one two three four five six seven eight nine ten" > /dev/null
	./$(TEST_CUDA_QSA) --trace .build/qsa-trace/t --heads 2 --dim 8 --ratio 4 --budget 2 --layers 3

# S2 (R18.12.2): lazy host KV copy-back on CUDA prefill (dirty span tracking,
# ASan poisoning net, per-slot isolation/eviction/prefix-restore, sync failure
# handling, and named scope guards); skips cleanly when no CUDA device is present
TEST_CUDA_KV_LAZY = $(TEST_BATCH:test-batch%=test-cuda-kv-lazy-bin%)
TEST_CUDA_KV_LAZY_SRC = tests/test_cuda_kv_lazy.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                        $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o \
                        $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o \
                        $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_CUDA_KV_LAZY): $(TEST_CUDA_KV_LAZY_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_CUDA_KV_LAZY_SRC) -o $@ $(LDFLAGS)

TEST_CUDA_HEAD_EPILOGUE = $(TEST_BATCH:test-batch%=test-cuda-head-epilogue-bin%)
TEST_CUDA_HEAD_EPILOGUE_SRC = tests/test_cuda_head_epilogue.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                              $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o \
                              $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o \
                              $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_CUDA_HEAD_EPILOGUE): $(TEST_CUDA_HEAD_EPILOGUE_SRC) $(HDR) src/kernels_ptx.h
	$(CC) $(CFLAGS) -I src $(TEST_CUDA_HEAD_EPILOGUE_SRC) -o $@ $(LDFLAGS)
test-cuda-head-epilogue: $(TEST_CUDA_HEAD_EPILOGUE) $(OBJDIR)/test-kv-lazy-h32.gguf
	./$(TEST_CUDA_HEAD_EPILOGUE) $(OBJDIR)/test-kv-lazy-h32.gguf

TEST_CUDA_VMM_SRC = tests/test_cuda_vmm.c $(filter-out tests/test_nemochonk_m3.c,$(TEST_NEMOCHONK_M3_SRC))
$(TEST_CUDA_VMM): $(TEST_CUDA_VMM_SRC) $(HDR) src/kernels_ptx.h
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_CUDA_VMM_SRC) -o $@ $(LDFLAGS)
$(OBJDIR)/test-vmm-moe256-q8.gguf: scripts/make-test-moe.py $(GGUF_FIXTURE_LIB) runner
	@mkdir -p $(dir $@)
	MOE_TEST_DIMS=256,256 $(PYTHON) scripts/make-test-moe.py $(OBJDIR)/test-vmm-moe256 > /dev/null
	./$(RUNNER_EXE) --gpu off -m $(OBJDIR)/test-vmm-moe256.moe4.gguf --quantize $@ --quant q8_0 > /dev/null 2>&1
$(OBJDIR)/test-vmm-nc64.gguf: $(TEST_NEMOCHONK_M3)
	@mkdir -p $(dir $@)
	./$(TEST_NEMOCHONK_M3) --write-fixture-e64 $@ > /dev/null
test-cuda-vmm: $(TEST_CUDA_VMM) $(OBJDIR)/test-vmm-moe256-q8.gguf $(OBJDIR)/test-vmm-nc64.gguf
	@set -e; \
	./$(TEST_CUDA_VMM) $(OBJDIR)/test-vmm-moe256-q8.gguf $(OBJDIR)/test-vmm-nc64.gguf > $(OBJDIR)/test-cuda-vmm.out 2>&1 || \
	  { cat $(OBJDIR)/test-cuda-vmm.out; exit 1; }; \
	cat $(OBJDIR)/test-cuda-vmm.out; \
	if grep -q '^skip:' $(OBJDIR)/test-cuda-vmm.out; then \
	  echo "test-cuda-vmm: skipped (no CUDA VMM device)"; exit 1; fi
$(OBJDIR)/test-kv-lazy-h32.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	@mkdir -p $(dir $@)
	$(PYTHON) scripts/make-test-model.py --head-dim 32 $@ > /dev/null
# R18.12.2.1: the speculative walk's reference (test-spec-identity's lazy case) after a prefill that deferred its
# copy-back, so a change to the deferred copy-back meets that caller's shape in this step
test-cuda-kv-lazy: $(TEST_CUDA_KV_LAZY) $(TEST_SPEC_ID) $(OBJDIR)/test-kv-lazy-h32.gguf
	./$(TEST_CUDA_KV_LAZY) $(OBJDIR)/test-kv-lazy-h32.gguf
	RUNNER_TEST_KV_DUMP=20,0 ./$(TEST_CUDA_KV_LAZY) $(OBJDIR)/test-kv-lazy-h32.gguf --kv-dump
	./$(TEST_SPEC_ID) $(OBJDIR)/test-kv-lazy-h32.gguf lazy

# S2 (R18.12.2) poisoned host-KV gate under ASan+UBSan (every TU instrumented;
# MinGW ships no libasan, so Windows runs the same gate without sanitizers).
TEST_KV_LAZY_SAN_SRC = tests/test_cuda_kv_lazy.c src/gguf.c src/compat.c src/quants.c \
                       src/tokenizer.c src/model.c $(INKLING2_SRC) src/qsa_score.c src/sample.c \
                       src/jsonmode.c $(SCHEMA_SRC) src/json.c src/engine.c \
                       src/vramreg.c $(GPU_SRC)
TEST_KV_LAZY_SAN = $(if $(filter Windows,$(BUILD_OS)),,-fsanitize=address,undefined -fno-sanitize-recover=undefined -DTEST_ASAN)
TEST_KV_LAZY_SAN_ENV = $(if $(filter Windows,$(BUILD_OS)),,ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1)
$(OBJDIR)/test-cuda-kv-lazy-asan$(if $(filter Windows,$(BUILD_OS)),.exe): $(PMATH_ASAN_OBJ) $(TEST_KV_LAZY_SAN_SRC) $(HDR) src/kernels_ptx.h
	@mkdir -p $(dir $@)
	$(CC) -O1 -g $(TEST_KV_LAZY_SAN) -fno-omit-frame-pointer -fno-fast-math -std=gnu11 \
	    -Wall -Wextra -Wno-unused-parameter $(GPU_BACKEND_DEF) -I src \
	    $(TEST_KV_LAZY_SAN_SRC) $(PMATH_ASAN_OBJ) -o $@ $(LDFLAGS)
test-cuda-kv-lazy-asan: $(OBJDIR)/test-cuda-kv-lazy-asan$(if $(filter Windows,$(BUILD_OS)),.exe) $(OBJDIR)/test-kv-lazy-h32.gguf
	$(TEST_KV_LAZY_SAN_ENV) ./$(OBJDIR)/test-cuda-kv-lazy-asan$(if $(filter Windows,$(BUILD_OS)),.exe) $(OBJDIR)/test-kv-lazy-h32.gguf
	RUNNER_TEST_KV_DUMP=20,0 $(TEST_KV_LAZY_SAN_ENV) ./$(OBJDIR)/test-cuda-kv-lazy-asan$(if $(filter Windows,$(BUILD_OS)),.exe) $(OBJDIR)/test-kv-lazy-h32.gguf --kv-dump

# --kv f32 on CUDA (R6.33): the device stores the source bytes (test-cuda-kv-fp4's
# f32 layout), its f32 cache answers to f16's contracts against the CPU's f32 on
# every route a row width sizes (KV_TOL_F32_ROUTES names the routes each
# fixture's run must dispatch: tiled prefill, grouped decode, the absorbed MLA
# decode; the wide MLA rows, and head_dim 256 in the decode, take the generic
# kernels, past the decode tiles' shared memory), and the microbatch stays
# byte-identical over it. A run that did not reach the device fails.
test-cuda-kv-f32: runner $(TEST_KV_TOL) $(TEST_CUDA_KVFP4) $(TEST_BATCH_ID) test.gguf test-q8.gguf test-deepseek2.gguf
	@set -e; \
	$(PYTHON) scripts/make-test-model.py --arch deepseek2 --mla-wide test-attn-wide-mla.gguf > /dev/null; \
	$(PYTHON) scripts/make-test-model.py --wide test-batch-wide.gguf > /dev/null; \
	$(PYTHON) scripts/make-test-model.py --head-dim 256 --heads 4:2 test-attn-wide-256-4x2.gguf > /dev/null; \
	./$(TEST_CUDA_KVFP4) > test-cuda-kv-f32.out 2>&1 || { cat test-cuda-kv-f32.out; exit 1; }; \
	if grep -q 'skipped' test-cuda-kv-f32.out; then cat test-cuda-kv-f32.out; \
	  echo "test-cuda-kv-f32: skipped (no CUDA device)"; exit 1; fi; \
	echo "store: $$(tail -1 test-cuda-kv-f32.out)"; \
	for fr in test.gguf:tiled,gqa test-q8.gguf:tiled,gqa test-deepseek2.gguf:tiled,mla test-attn-wide-mla.gguf: \
	          test-attn-wide-256-4x2.gguf:tiled; do \
	  f=$${fr%%:*}; r=$${fr#*:}; \
	  KV_TOL_F32_ROUTES=$$r ./$(TEST_KV_TOL) $$f > test-cuda-kv-f32.out 2>&1 || { cat test-cuda-kv-f32.out; exit 1; }; \
	  grep -q 'f32-gpu   vs f32-cpu' test-cuda-kv-f32.out || { cat test-cuda-kv-f32.out; \
	    echo "test-cuda-kv-f32: $$f: the f32 GPU arm did not run"; exit 1; }; \
	  echo "$$f: $$(grep 'f32-gpu   vs f32-cpu' test-cuda-kv-f32.out | sed 's/^ *//')"; \
	done; \
	for f in test.gguf test-batch-wide.gguf; do \
	  for dec in 1 0; do \
	    BATCH_ID_KV=f32 RUNNER_CUDA_ATTN_DEC=$$dec ./$(TEST_BATCH_ID) $$f > test-cuda-kv-f32.out 2>&1 || \
	      { cat test-cuda-kv-f32.out; echo "test-cuda-kv-f32: $$f attn-dec=$$dec microbatch FAILED"; exit 1; }; \
	    echo "$$f attn-dec=$$dec: $$(tail -1 test-cuda-kv-f32.out)"; \
	  done; \
	done

# SIMD (AVX2/NEON) dot and dequant kernels vs an independent double-precision
# reference; also pins q8_quant_row byte-identical to its scalar definition
TEST_QUANTS_SIMD_SRC = tests/test_quants_simd.c $(QUANTS_OBJ)
# The codebook decode primitives the CUDA kernels compile (src/iq_decode.h),
# executed on the host against the tables in quants_iq_grids.h, exhaustively.
# QUANTS_CFLAGS for the same reason as the quant tests: this is arithmetic
# the numerical identity rests on.
TEST_IQ_DECODE = $(TEST_BATCH:test-batch%=test-iq-decode%)
$(TEST_IQ_DECODE): tests/test_iq_decode.c src/iq_decode.h src/quants_iq_grids.h $(QUANTS_OBJ)
	$(CC) $(QUANTS_CFLAGS) -I src tests/test_iq_decode.c $(QUANTS_OBJ) -o $@ -lm -lpthread
# The same for the tensor-core stagers of the K-quants and legacy quants
# without a raw-register loader (src/kq_stage.h): every element of random and
# corner blocks against dequant_row(), bit for bit.
TEST_KQ_STAGE = $(TEST_BATCH:test-batch%=test-kq-stage%)
$(TEST_KQ_STAGE): tests/test_kq_stage.c src/kq_stage.h src/iq_decode.h $(QUANTS_OBJ)
	$(CC) $(QUANTS_CFLAGS) -I src tests/test_kq_stage.c $(QUANTS_OBJ) -o $@ -lm -lpthread
# Known-answer dequantization vectors (R6.159): Runner's dequant_row()
# bit for bit against committed reference outputs from unmodified ggml-quants.c
# across all 14 i-quant, K-quant and legacy-quant types (no external binary).
TEST_QUANT_KAT = $(TEST_BATCH:test-batch%=test-quant-kat%)
$(TEST_QUANT_KAT): tests/test_quant_kat.c $(QUANTS_OBJ) $(HDR)
	$(CC) $(QUANTS_CFLAGS) -I src tests/test_quant_kat.c $(QUANTS_OBJ) -o $@ -lm -lpthread
# R4.48.47 stage B: the NVFP4 expert tile's order (src/nvfp4_segt.h, compiled into k_mvsegt_nvfp4 and here) against
# the decode body k_mvseg_nvfp4's, emulated lane by lane and shuffle by shuffle, bit for bit. Uncontracted, so the
# host adds what the kernel's explicit operations add.
TEST_NVFP4_SEGT = $(TEST_BATCH:test-batch%=test-nvfp4-segt%)
$(TEST_NVFP4_SEGT): tests/test_nvfp4_segt.c src/nvfp4_segt.h
	$(CC) $(QUANTS_CFLAGS) -ffp-contract=off -I src tests/test_nvfp4_segt.c -o $@ -lm

# QUANTS_CFLAGS, not CFLAGS: this test carries inline scalar REFERENCE
# implementations of the quant kernels, and a reference compiled under
# -ffast-math is checking the confined -fno-fast-math engine against a
# differently-rounded definition of itself. Caught on ARM the day the
# int8 activation quantizer (built on x86) met the fast-math confinement
# (built the same night): identical scalar source, two float regimes,
# constructed half-way ties diverged. The verifier must share the
# engine's float semantics or it verifies nothing.
$(TEST_QUANTS_SIMD): $(TEST_QUANTS_SIMD_SRC) $(HDR)
	$(CC) $(QUANTS_CFLAGS) -I src $(TEST_QUANTS_SIMD_SRC) -o $@ -lm -lpthread

# Canonical-order kernels (RUNNER_CANON_KERNELS, experiment R12.1): the
# SIMD kernel on this host must equal the tree definition bit for bit. quants.c
# is compiled here with the define, in the engine's strict float regime, not
# taken from the shared object (which is built without it).
TEST_CANON_KERNELS = $(TEST_BATCH:test-batch%=test-canon-kernels%)
$(TEST_CANON_KERNELS): tests/test_canon_kernels.c src/quants.c $(HDR)
	$(CC) $(QUANTS_CFLAGS) -ffp-contract=off -DRUNNER_CANON_KERNELS -I src \
	    tests/test_canon_kernels.c src/quants.c -o $@ -lm -lpthread

# Pure policy seam: simulates a Mac whose model is larger than one MTLBuffer
# but still inside the aggregate Metal working set.
$(TEST_METAL_ADMISSION): tests/test_metal_admission.c src/metal_admission.h
	$(CC) $(CFLAGS) -I src tests/test_metal_admission.c -o $@

# plat_utf8_startup and the console's output code page: set to UTF-8 for a
# console on stdout or stderr, left alone when both are redirected, restored
# at exit. Windows only, like the menu readback above (TEST_UTF8_CONSOLE_RUN).
$(TEST_UTF8_CONSOLE): tests/test_utf8_console.c $(OBJDIR)/compat.o $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_utf8_console.c $(OBJDIR)/compat.o -o $@ $(LDFLAGS)

# TC tolerance gate: same shape as the q8-KV gate — teacher-forced logits,
# top-1 + bounded-deviation criteria, per (type, arch) via the model argument
# NaN/Inf detection for the gates, compiled fast-math-free (QUANTS_CFLAGS)
# because a fast-math TU folds every such test to false: see
# tests/finite_check.c.
FINITE_CHECK_OBJ = $(OBJDIR)/finite_check.o
$(FINITE_CHECK_OBJ): tests/finite_check.c tests/finite_check.h
	mkdir -p $(dir $@)
	$(CC) $(QUANTS_CFLAGS) -I tests -c tests/finite_check.c -o $@

TEST_TC_TOL_SRC = tests/test_tc_tol.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ) \
                  $(FINITE_CHECK_OBJ)
$(TEST_TC_TOL): $(TEST_TC_TOL_SRC) $(HDR) tests/finite_check.h
	$(CC) $(CFLAGS) -I src -I tests $(TEST_TC_TOL_SRC) -o $@ $(LDFLAGS)

# R22.11 PR 3b: the harness tests/test_qsa_score.py holds to an exact reference, linked against the strict object
# itself (the bits under test are the object's, whatever this harness is built with)
$(TEST_QSA_SCORE): tests/test_qsa_score.c $(QSA_SCORE_OBJ) src/qsa_score.h
	$(CC) $(CFLAGS) -I src tests/test_qsa_score.c $(QSA_SCORE_OBJ) -o $@ -lm

# adaptation D3: finite-difference gradient gate over the full-coverage
# adapter fixture (rank-2 pairs on every hooked projection of every layer)
TEST_LORA_GRAD_SRC = tests/test_lora_grad.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                  $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o \
                  $(GPU_OBJ)
$(TEST_LORA_GRAD): $(TEST_LORA_GRAD_SRC) $(HDR) test.gguf test-lora.full.gguf test-apertus-train.gguf test-lora-apertus.full.gguf test-apertus-wide.gguf test-lora-apertus-wide.full.gguf test-q8.gguf test-lora-q8.full.gguf test-qk.gguf test-lora-qk.full.gguf test-nope.gguf test-lora-nope.full.gguf test-prope.gguf test-lora-prope.full.gguf test-prope-neox.gguf test-lora-prope-neox.full.gguf test-ornith.gguf test-lora-ornith.full.gguf test-clef.gguf test-lora-clef.full.gguf test-granite.gguf test-lora-granite.full.gguf test-muse.gguf test-lora-muse.full.gguf test-stablelm.gguf test-lora-stablelm.full.gguf test-spark.gguf test-lora-spark.full.gguf test-spark-swa.gguf test-lora-spark-swa.full.gguf test-gemma3.gguf test-lora-gemma3.full.gguf test-gemma4.gguf test-lora-gemma4.full.gguf test-g4v.gguf test-lora-g4v.full.gguf test-es8.gguf test-lora-es8.full.gguf test-moe-train.moe4-train.gguf test-lora-moe4.full.gguf test-moe-train.moe4-train-nonorm.gguf test-lora-moe4n.full.gguf test-lora-gptoss.full.gguf test-lora-gptoss-mxfp4.full.gguf test-lora-gptoss-top1.full.gguf test-lora-gptoss-yarn.full.gguf test-deepseek2.gguf test-lora-ds2.full.gguf test-ds2moe.gguf test-lora-ds2moe.full.gguf test-lora-ds2moe-a4.full.gguf test-lora-shexp.full.gguf test-lora-shexpg.full.gguf test-flint-train.gguf test-lora-flint.full.gguf test-lora-flint-a4.full.gguf test-flint-train-sb.gguf test-lora-flint-sb.full.gguf test-flint-train-w82sb.gguf test-lora-flint-w82sb.full.gguf test-lora-g4moe.full.gguf test-lora-g4moeh.full.gguf test-g4rm-attn1.gguf test-lora-g4rm-attn1.full.gguf test-g4rm-mlp1.gguf test-lora-g4rm-mlp1.full.gguf test-g4rm-attn1mlp0.gguf test-lora-g4rm-attn1mlp0.full.gguf test-g4rm-attn0.gguf test-lora-g4rm-attn0.full.gguf test-g4rm-both1.gguf test-lora-g4rm-both1.full.gguf test-m2t-s8g1.gguf test-lora-m2t-s8g1.full.gguf test-m2t-s40g2.gguf test-lora-m2t-s40g2.full.gguf test-m2t-s72g4.gguf test-lora-m2t-s72g4.full.gguf test-m2t-s128g1.gguf test-lora-m2t-s128g1.full.gguf test-m2t-sparse.gguf test-lora-m2t-sparse.full.gguf test-nht-s8g2.gguf test-lora-nht-s8g2.full.gguf test-nht-s40g1.gguf test-lora-nht-s40g1.full.gguf test-nht-s72g4.gguf test-lora-nht-s72g4.full.gguf test-nht-s128g2.gguf test-lora-nht-s128g2.full.gguf test-nhm-moe.gguf test-lora-nhm-moe.full.gguf test-nhm-lat.gguf test-lora-nhm-lat.full.gguf test-nhm-het.gguf test-lora-nhm-het.full.gguf test-nhm-r128.gguf test-lora-nhm-r128.full.gguf test-olmo2.gguf test-lora-olmo2.full.gguf test-olmo2-plain.gguf test-lora-olmo2-plain.full.gguf test-k2h-g1.gguf test-lora-k2h-g1.full.gguf test-k2h-g2.gguf test-lora-k2h-g2.full.gguf test-k2h-g4.gguf test-lora-k2h-g4.full.gguf test-lfm2t-d2.gguf test-lora-lfm2t-d2.full.gguf test-lfm2t-d3.gguf test-lora-lfm2t-d3.full.gguf test-lfm2t-d8.gguf test-lora-lfm2t-d8.full.gguf test-lfm2t-m2.gguf test-lora-lfm2t-m2.full.gguf test-lfm2t-m3.gguf test-lora-lfm2t-m3.full.gguf test-lfm2t-m8.gguf test-lora-lfm2t-m8.full.gguf test-mellum-train.gguf test-lora-mellum-train.full.gguf test-mellum-train-mixed.gguf test-lora-mellum-train-mixed.full.gguf test-mellum-train-q5_0.gguf test-lora-mellum-train-q5_0.full.gguf test-ornith-mimo-train.gguf test-lora-ornith-mimo.full.gguf test-ornith-moe-train.gguf test-lora-ornith-moe.full.gguf test-ornith-moe-wide-train.gguf test-lora-ornith-moe-wide.full.gguf test-ministral3-train.gguf test-lora-ministral3.full.gguf test-afmoe-train.gguf test-lora-afmoe.full.gguf
	$(CC) $(CFLAGS) -I src $(TEST_LORA_GRAD_SRC) -o $@ $(LDFLAGS)

# R4.48.10: finite-difference gradient, recompute bit-identity and control gate for inkling2_loop
test-inkling2-train.gguf: tests/test_inkling2_hardening.py
	$(PYTHON) -c "import pathlib, sys; sys.path.insert(0, 'tests'); import test_inkling2_hardening as h; h._write(pathlib.Path('$@'), h._kvs(), h._tensors())"

TEST_INKLING2_GRAD_SRC = tests/test_inkling2_grad.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                       $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o \
                       $(GPU_OBJ)
$(TEST_INKLING2_GRAD): $(TEST_INKLING2_GRAD_SRC) $(HDR) test-inkling2-train.gguf
	$(CC) $(CFLAGS) -I src $(TEST_INKLING2_GRAD_SRC) -o $@ $(LDFLAGS)

# R8.25.2 gate A1: full-weight training's dense gradient against finite
# differences, its determinism, and the Q8_0 read copy after a step
TEST_FULL_GRAD_SRC = tests/test_full_grad.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                  $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o \
                  $(GPU_OBJ)
$(TEST_FULL_GRAD): $(TEST_FULL_GRAD_SRC) $(HDR) test.gguf test-q8.gguf
	$(CC) $(CFLAGS) -I src $(TEST_FULL_GRAD_SRC) -o $@ $(LDFLAGS)

# Every fixture generator imports this module for the GGUF byte encoding, so a
# fixture is stale when it changes: it is a prerequisite beside each generator.
GGUF_FIXTURE_LIB = scripts/gguf_fixture.py

test-lora.full.gguf: test.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test.gguf test-lora

# DPO gate: the pairwise objective and its gradient, checked three ways
# (independent loss formula, the grad = coeff*(gCE_w - gCE_l) identity, and a
# directional derivative against central differences of the actual loss)
# before any training wall clock is spent on the objective.
TEST_DPO_GRAD_SRC = tests/test_dpo_grad.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                  $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) \
                  $(OBJDIR)/dpo.o $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_DPO_GRAD): $(TEST_DPO_GRAD_SRC) $(HDR) test.gguf test-lora.full.gguf
	$(CC) $(CFLAGS) -I src $(TEST_DPO_GRAD_SRC) -o $@ $(LDFLAGS)

# R8.15 gate: the distillation objective (KL to a teacher's top-k plus a tail
# bucket) against the weighted cross-entropy it must equal for a one-hot
# teacher, an independent loss formula, and central differences of the loss,
# on the plain, logit-scaled (granite) and soft-capped (gemma4) heads
TEST_KD_GRAD_SRC = tests/test_kd_grad.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                  $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) \
                  $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_KD_GRAD): $(TEST_KD_GRAD_SRC) $(HDR) test.gguf test-lora.full.gguf test-granite.gguf test-lora-granite.full.gguf test-gemma4.gguf test-lora-gemma4.full.gguf
	$(CC) $(CFLAGS) -I src $(TEST_KD_GRAD_SRC) -o $@ $(LDFLAGS)

TEST_HEAD_POOL = $(OBJDIR)/test-head-pool$(if $(filter Windows,$(BUILD_OS)),.exe)
ifeq ($(BUILD_OS),Linux)
TEST_HEAD_POOL_QUANTS = $(QUANTS_OBJ)
TEST_HEAD_POOL_FLAGS = -DTEST_WRAP_TPOOL -Xlinker --wrap=tpool_run
else
TEST_HEAD_POOL_QUANTS = $(OBJDIR)/quants-wrap.o
TEST_HEAD_POOL_FLAGS = -DTEST_WRAP_TPOOL -DTEST_WRAP_TPOOL_DIRECT
$(OBJDIR)/quants-wrap.o: src/quants.c $(HDR)
	@mkdir -p $(dir $@)
	$(CC) $(QUANTS_CFLAGS) -Dtpool_run=__real_tpool_run -I src -c src/quants.c -o $@
endif
$(TEST_HEAD_POOL): tests/test_head_pool.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(TEST_HEAD_POOL_QUANTS) \
                   $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ) $(HDR)
	$(CC) $(CFLAGS) $(TEST_HEAD_POOL_FLAGS) -I src $(filter-out $(HDR),$^) -o $@ $(LDFLAGS)

$(OBJDIR)/head-pool.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	mkdir -p $(OBJDIR)
	$(PYTHON) scripts/make-test-model.py --eseries 3,16 --specials 4096 $@

.PHONY: test-head-pool
test-head-pool: $(TEST_HEAD_POOL) $(OBJDIR)/head-pool.gguf
	./$(TEST_HEAD_POOL) $(OBJDIR)/head-pool.gguf

# Exercise the release flags and inspect the resulting Linux GCC head worker.
.PHONY: test-head-pool-release
test-head-pool-release: test-head-pool
ifeq ($(BUILD_OS),Linux)
ifeq ($(CC_IS_CLANG),)
	$(HEAD_SOFTCAP_CHECK)
endif
endif

test-lora-q8.full.gguf: test-q8.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-q8.gguf test-lora-q8

# D8 slice 1: device transposed matvec vs the CPU trainer's chain (skips
# without a CUDA device; the three fixture runs cover F32, Q8_0 and BF16)
TEST_MVT_SRC = tests/test_mvt.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_MVT): $(TEST_MVT_SRC) $(HDR) test.gguf test-q8.gguf test-bf16.gguf
	$(CC) $(CFLAGS) -I src $(TEST_MVT_SRC) -o $@ $(LDFLAGS)

# R8.19: the training context's products for every weight type on random
# blocks: the transposed product the CPU chain's bytes, the forward product
# batch-invariant; on a Metal build its Metal arm (the supported types against
# double references and the CPU kernels); skips without a device
TEST_TRAIN_GPU_SRC = tests/test_train_gpu.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ) $(TRAIN_LR_OBJ)
$(TEST_TRAIN_GPU): $(TEST_TRAIN_GPU_SRC) $(HDR) tests/dn_ref.h tests/attn_ref.h
	$(CC) $(CFLAGS) -I src $(TEST_TRAIN_GPU_SRC) -o $@ $(LDFLAGS)

# The canonical-order forward (R8.7.1 slice 1). quants.c is compiled in HERE
# with RUNNER_CANON_KERNELS and the strict float regime -- not taken from the
# shared object, which is built without it and would answer a different
# question -- for the same reason test-canon-kernels does it that way.
# QUANTS_CFLAGS, not CFLAGS: under -ffast-math gcc reassociates the host
# Q4_K kernel, and the reference stops being the canonical order (R12.1b).
TEST_MVCANON_SRC = tests/test_mvcanon.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                   $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o \
                   $(GPU_OBJ)
$(TEST_MVCANON): $(TEST_MVCANON_SRC) src/quants.c $(HDR) test.gguf test-q8.gguf
	$(CC) $(QUANTS_CFLAGS) -ffp-contract=off -DRUNNER_CANON_KERNELS -I src \
	    $(TEST_MVCANON_SRC) src/quants.c -o $@ $(LDFLAGS)

test-yarn.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --yarn 32,4096 test-yarn.gguf

# the sliding layers' rope base declared under both spellings, 500 and 20000
# (test-rope-yarn: rope.local.freq_base is the one read)
test-rope-local.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --swa 32,2 --rope-local-base 500 --rope-swa-base 20000 $@ > /dev/null

# qwen4exp (R4.26.1, experimental): hyper-connection streams, the Engram
# n-gram PLE block, Gated DeltaNet + full-attention blocks, routed + shared
# experts. Random weights; the gate is "loads, binds every tensor, the CPU
# forward runs and every logit is finite". The reference anchor is the
# llama.cpp and fp32 comparisons in R4.26.3, not this.
test-qwen4exp.gguf: scripts/make-test-qwen4exp.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-qwen4exp.py test-qwen4exp.gguf

# gemma3 at the 27B's block count and at the 1B's, both with heads narrower
# than n_embd / n_head so the two attention-scale rules disagree
test-gemma3-62.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --gemma3 --layers 62 --head-dim 8 test-gemma3-62.gguf
test-gemma3-26.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --gemma3 --layers 26 --head-dim 8 test-gemma3-26.gguf

test-qk.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --qk-norm test-qk.gguf

# NoPE every layer with a live attention temperature (floor 1): the LoRA
# backward must skip the rotation and apply the temperature's adjoint
test-nope.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py test-nope.gguf --attn-knobs 1,0.5,1

test-lora-nope.full.gguf: test-nope.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-nope.gguf test-lora-nope

# R8.16: partial-dimension rope, half of each 16-wide head rotated, in the
# interleaved-pair (llama) and the split-half (neox, qwen3) layouts
test-prope.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py test-prope.gguf --rope-dim 8

test-lora-prope.full.gguf: test-prope.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-prope.gguf test-lora-prope

test-prope-neox.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py test-prope-neox.gguf --arch qwen3 --rope-dim 8

test-lora-prope-neox.full.gguf: test-prope-neox.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-prope-neox.gguf test-lora-prope-neox

# R8.9.4 dense-shape variants in the backward: granite's muP scalars
# (embedding, fixed attention, residual and divided logit scale, tied
# embeddings) and muse-glimmer's attention output gate, QK and sandwich
# norms, 3-local:1-global sliding pattern with NoPE full layers, scaled and
# softcapped logits
test-granite.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --granite test-granite.gguf

test-lora-granite.full.gguf: test-granite.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-granite.gguf test-lora-granite

test-muse.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --muse-glimmer test-muse.gguf

# R4.50.3: olmo2's post-norm-only blocks and full-width QK norm (OLMo 3: sliding window, YaRN on the full layers;
# plain: OLMo 2, neither), from the family's own generator
test-olmo2.gguf: scripts/make-test-olmo2.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-olmo2.py test-olmo2.gguf > /dev/null

test-olmo2-plain.gguf: scripts/make-test-olmo2.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-olmo2.py test-olmo2-plain.gguf --plain > /dev/null

test-lora-olmo2.full.gguf: test-olmo2.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-olmo2.gguf test-lora-olmo2

test-lora-olmo2-plain.full.gguf: test-olmo2-plain.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-olmo2-plain.gguf test-lora-olmo2-plain

test-lora-muse.full.gguf: test-muse.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-muse.gguf test-lora-muse
# spark2_5: the per-head output gate in the backward, the adapters on the fused attn_qkv's Q, K and V slices
test-lora-spark.full.gguf: test-spark.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-spark.gguf test-lora-spark
test-lora-spark-swa.full.gguf: test-spark-swa.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-spark-swa.gguf test-lora-spark-swa
# stablelm: LayerNorm (and its biases) in the backward, the Q, K and V biases, rope over a quarter of each head
test-stablelm.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --stablelm test-stablelm.gguf > /dev/null
test-lora-stablelm.full.gguf: test-stablelm.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-stablelm.gguf test-lora-stablelm

# R17.3: router-sensitive MoE fixtures (written together by one run) and
# their attention-only adapters, for the LoRA backward's strict FD gate
test-moe-train.moe4-train.gguf: scripts/make-test-moe.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-moe.py test-moe-train > /dev/null
test-moe-train.moe4-train-nonorm.gguf: test-moe-train.moe4-train.gguf
# make-test-moe.py writes test-moe-train.shexp.gguf and .shexpg.gguf beside moe4-train
test-lora-shexp.full.gguf: test-moe-train.moe4-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-moe-train.shexp.gguf test-lora-shexp > /dev/null
test-lora-shexpg.full.gguf: test-moe-train.moe4-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-moe-train.shexpg.gguf test-lora-shexpg > /dev/null
test-lora-moe4.full.gguf: test-moe-train.moe4-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-moe-train.moe4-train.gguf test-lora-moe4 > /dev/null
test-lora-moe4n.full.gguf: test-moe-train.moe4-train-nonorm.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-moe-train.moe4-train-nonorm.gguf test-lora-moe4n > /dev/null
# gpt-oss: make-test-moe.py writes test-moe-train.gptoss-{train,mxfp4,top1,yarn}.gguf beside moe4-train
test-lora-gptoss.full.gguf: test-moe-train.moe4-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-moe-train.gptoss-train.gguf test-lora-gptoss > /dev/null
test-lora-gptoss-%.full.gguf: test-moe-train.moe4-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-moe-train.gptoss-$*.gguf test-lora-gptoss-$* > /dev/null

# R8.9.5: gemma3's GELU (not SiLU) gated FFN, the first refusal gemma3 and
# gemma4 hit under --train. No SWA keys are written -- that adjoint is
# already covered by the muse fixture above -- so this isolates ACT_GELU.
test-gemma3.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --gemma3 test-gemma3.gguf

test-lora-gemma3.full.gguf: test-gemma3.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-gemma3.gguf test-lora-gemma3

# R8.27: Apertus's ungated up -> xIELU -> down FFN in the backward, on per-layer
# xIELU parameters; the WIDE fixture's layer 1 eps reaches the piece between eps and 0
test-apertus-train.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --apertus LAYERS test-apertus-train.gguf

test-lora-apertus.full.gguf: test-apertus-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-apertus-train.gguf test-lora-apertus

test-apertus-wide.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --apertus WIDE test-apertus-wide.gguf

test-lora-apertus-wide.full.gguf: test-apertus-wide.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-apertus-wide.gguf test-lora-apertus-wide

# R8.9.6: gemma-4 shapes in the backward. Dense (weightless V norm), the
# absent-V layers gemma-4's full attention ships (V is the raw K
# projection), and the E-series (shared KV, per-layer embeddings; 3 sharing
# layers, PLE width 8: wide enough to exercise every adjoint, narrow enough
# that the gate's directional derivative resolves it).
test-gemma4.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --arch gemma4 test-gemma4.gguf

test-lora-gemma4.full.gguf: test-gemma4.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-gemma4.gguf test-lora-gemma4

test-g4v.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --arch gemma4 --drop-v 1 test-g4v.gguf

test-lora-g4v.full.gguf: test-g4v.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-g4v.gguf test-lora-g4v

test-es8.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --eseries 3,8 --drop-kv shared test-es8.gguf

test-lora-es8.full.gguf: test-es8.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-es8.gguf test-lora-es8

test-qkw.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --qk-norm --wide test-qkw.gguf

test-lora-qk.full.gguf: test-qk.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-qk.gguf test-lora-qk

# tolerance-gated Metal decode matvec: teacher-forced logits, 0/64 top-1 flips
# forced logits, 0/64 top-1 flips + bounded deviation, per (type, model) via
# the model argument. Self-skips on backends with no fast matvec kernel.
TEST_MV_TOL_SRC = tests/test_mv_tol.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_MV_TOL): $(TEST_MV_TOL_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_MV_TOL_SRC) -o $@ $(LDFLAGS)

# cooperative-KV attention read: same shape as the fast-matvec gate, for the
# other reassociating Metal route. Self-skips where it never dispatches.
TEST_ATTN_TOL_SRC = tests/test_attn_tol.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                    $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_ATTN_TOL): $(TEST_ATTN_TOL_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_ATTN_TOL_SRC) -o $@ $(LDFLAGS)

# CPU/GPU byte identity at LOGIT precision. The text-comparison gates
# (test-metal-kquant and friends) are sound on real models and blind on toy
# fixtures, where greedy argmax absorbs large numeric differences -- so a
# fixture-scale backend feature could be wrong and pass everything. This
# compares the logit vectors themselves.
TEST_CUDA_TEARDOWN = $(TEST_BATCH:test-batch%=test-cuda-teardown%)
TEST_CUDA_TEARDOWN_SRC = tests/test_cuda_teardown.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_CUDA_TEARDOWN): $(TEST_CUDA_TEARDOWN_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src -I tests $(TEST_CUDA_TEARDOWN_SRC) -o $@ $(LDFLAGS)

# moe-limb (R3.81): a gemma-4 Q4_0 expert's product is the decode's bits at any
# width and order, on a real file's tensors (tests/test_cuda_moe_limb.c, which
# says what it checks). MOE_LIMB_MODEL=<gemma-4 MoE Q4_0 .gguf>, the file whose
# experts are the route's scope; MOE_LIMB_LAYERS=all (default) or 0,15,29.
TEST_CUDA_MOE_LIMB = $(TEST_BATCH:test-batch%=test-moe-limb-cuda%)
TEST_CUDA_MOE_LIMB_SRC = tests/test_cuda_moe_limb.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_CUDA_MOE_LIMB): $(TEST_CUDA_MOE_LIMB_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src -I tests $(TEST_CUDA_MOE_LIMB_SRC) -o $@ $(LDFLAGS)
MOE_LIMB_LAYERS ?= all
# The same gate on a generated gemma-4 MoE (scripts/make-test-moe.py at
# MOE_TEST_DIMS=1280,384, requantized to Q4_0: 9 MB, blocks enough for every
# lane and special column), on the int8 tile and on its fallback without the
# compute_80 module (RUNNER_CUDA_SM80=0): a cuda-gate step, no real file.
# R3.83, the route is the default: those two runs take it with no switch set,
# and two more hold it off (RUNNER_MOE_LIMB=0, RUNNER_CUDA_ROUTE=reference),
# where the load must choose today's route and its bits.
test-cuda-moe-limb-fixture: runner $(TEST_CUDA_MOE_LIMB)
	@set -e; \
	MOE_TEST_DIMS=1280,384 $(PYTHON) scripts/make-test-moe.py test-moe-limb > /dev/null; \
	./$(RUNNER_EXE) -m test-moe-limb.gemma4-moe.gguf --quantize test-moe-limb-g4q40.gguf --quant q4_0 > /dev/null 2>&1; \
	./$(TEST_CUDA_MOE_LIMB) test-moe-limb-g4q40.gguf all; \
	RUNNER_CUDA_SM80=0 ./$(TEST_CUDA_MOE_LIMB) test-moe-limb-g4q40.gguf all; \
	RUNNER_MOE_LIMB=0 ./$(TEST_CUDA_MOE_LIMB) test-moe-limb-g4q40.gguf all; \
	RUNNER_CUDA_ROUTE=reference ./$(TEST_CUDA_MOE_LIMB) test-moe-limb-g4q40.gguf all
test-cuda-moe-limb: $(TEST_CUDA_MOE_LIMB)
	@if [ -z "$(MOE_LIMB_MODEL)" ]; then echo "moe-limb gate skipped: set MOE_LIMB_MODEL=<path.gguf>"; \
	elif [ ! -f "$(MOE_LIMB_MODEL)" ]; then echo "moe-limb gate skipped: $(MOE_LIMB_MODEL) not found"; \
	else ./$(TEST_CUDA_MOE_LIMB) "$(MOE_LIMB_MODEL)" $(MOE_LIMB_LAYERS); fi

TEST_GPU_ID_SRC = tests/test_gpu_identity.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ) \
                  $(FINITE_CHECK_OBJ)
$(TEST_GPU_ID): $(TEST_GPU_ID_SRC) $(HDR) tests/finite_check.h tests/kv_straddle.h
	$(CC) $(CFLAGS) -I src -I tests $(TEST_GPU_ID_SRC) -o $@ $(LDFLAGS)

# GPU-matvec vs GPU-grouped-MMA on the house fidelity columns (the routing
# half of the account is scripts/moe-mm-flips.py). Same link as gpu-identity.
TEST_MOE_MM_AB_SRC = tests/test_moe_mm_ab.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                     $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_MOE_MM_AB): $(TEST_MOE_MM_AB_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_MOE_MM_AB_SRC) -o $@ $(LDFLAGS)

# Metal microbatch decode vs sequential: byte identity or bust, with an
# engagement check so a declined batch cannot pass by comparing the
# sequential path against itself.
TEST_BATCH_ID_SRC = tests/test_batch_identity.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                    $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_BATCH_ID): $(TEST_BATCH_ID_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_BATCH_ID_SRC) -o $@ $(LDFLAGS)

# Speculative verify rows vs solo decode steps: byte identity on every row of
# rounds 2..16 wide with rewinds (tests/test_spec_identity.c).
TEST_SPEC_ID_SRC = tests/test_spec_identity.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                   $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_SPEC_ID): $(TEST_SPEC_ID_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_SPEC_ID_SRC) -o $@ $(LDFLAGS)
TEST_QWEN4_SPEED := $(TEST_SPEC_ID:test-spec-identity%=test-qwen4-speed%)
TEST_QWEN4_SPEED_SRC = $(TEST_SPEC_ID_SRC:tests/test_spec_identity.c=tests/test_qwen4_speed.c)
$(TEST_QWEN4_SPEED): $(TEST_QWEN4_SPEED_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_QWEN4_SPEED_SRC) -o $@ $(LDFLAGS)
TEST_INKLING2_VERIFY_SRC = $(TEST_SPEC_ID_SRC:tests/test_spec_identity.c=tests/test_inkling2_verify.c)
$(TEST_INKLING2_VERIFY): $(TEST_INKLING2_VERIFY_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_INKLING2_VERIFY_SRC) -o $@ $(LDFLAGS)
INKLING2_VERIFY_FIXTURE = test-inkling2-verify.gguf
$(INKLING2_VERIFY_FIXTURE): tests/inkling2_tiny.py
	$(PYTHON) tests/inkling2_tiny.py $@ --dense q8_0 --verify

# Internal Stage 2a gate (not a public speculative decoding capability).
.PHONY: test-ink2-verify-cpu test-ink2-verify-cuda
test-ink2-verify-cpu: $(TEST_INKLING2_VERIFY) $(INKLING2_VERIFY_FIXTURE)
	./$(TEST_INKLING2_VERIFY) $(INKLING2_VERIFY_FIXTURE) cpu f32
	./$(TEST_INKLING2_VERIFY) $(INKLING2_VERIFY_FIXTURE) cpu q8

# Run only in the assigned CUDA slot. The binary refuses CPU fallback.
test-ink2-verify-cuda: $(TEST_INKLING2_VERIFY) $(INKLING2_VERIFY_FIXTURE)
	RUNNER_INKLING2_CUDA=1 RUNNER_INKLING2_CUDA_TEST_STEP=1 ./$(TEST_INKLING2_VERIFY) $(INKLING2_VERIFY_FIXTURE) cuda f32
	RUNNER_INKLING2_CUDA=1 RUNNER_INKLING2_CUDA_TEST_STEP=1 ./$(TEST_INKLING2_VERIFY) $(INKLING2_VERIFY_FIXTURE) cuda q8
	RUNNER_INKLING2_CUDA=1 RUNNER_INKLING2_CUDA_TEST_STEP=0 ./$(TEST_INKLING2_VERIFY) $(INKLING2_VERIFY_FIXTURE) cuda-op f32
	RUNNER_INKLING2_CUDA=1 RUNNER_INKLING2_CUDA_TEST_STEP=0 ./$(TEST_INKLING2_VERIFY) $(INKLING2_VERIFY_FIXTURE) cuda-op q8


# Split attention (R3.1.7): the (head, chunk) / (head, slice) split is
# bit-identical to the head-parallel path at 1-7 threads, forced and
# automatic, solo and batched, on every cache kind and attention variant:
# f16 and fp4 (test.gguf), q8_0 and k8v4 (head width 32), heads cut into
# two 32-channel slices (width 64, every cache kind) and three 16-channel
# ones (width 48, f16 and fp4), a width no slice divides (muse, 24), a
# sliding-window ring, gemma4-hetero's V-less layers and attention sinks (gpt-oss).
TEST_ATTN_SPLIT_SRC = tests/test_attn_split.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                      $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) \
                      $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_ATTN_SPLIT): $(TEST_ATTN_SPLIT_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_ATTN_SPLIT_SRC) -o $@ $(LDFLAGS)

# the cases go to the binary as a list file (@FILE, see check_list in the
# test): twenty file:mode arguments on one command line are what Defender's
# behaviour monitoring takes for malware on Windows
ATTN_SPLIT_CASES = test.gguf test.gguf:fp4 attn-split-hd32.gguf \
	attn-split-hd32.gguf:q8 attn-split-hd32.gguf:k8v4 test-muse.gguf \
	attn-split-hd64.gguf attn-split-hd64.gguf:q8 attn-split-hd64.gguf:fp4 \
	attn-split-hd64.gguf:k8v4 attn-split-hd48.gguf attn-split-hd48.gguf:fp4 \
	attn-split-swa.gguf:ring attn-split-g4h.gguf \
	attn-split-moe.gptoss-top1.gguf
test-attn-split: $(TEST_ATTN_SPLIT) test.gguf test-muse.gguf attn-split-hd32.gguf \
                 attn-split-hd64.gguf attn-split-hd48.gguf attn-split-swa.gguf \
                 attn-split-g4h.gguf attn-split-moe.gptoss-top1.gguf
	@set -e; \
	printf '%s\n' $(ATTN_SPLIT_CASES) > attn-split.list; \
	./$(TEST_ATTN_SPLIT) @attn-split.list 2> attn-split.err || { \
		tail -40 attn-split.err; exit 1; }; \
	rm -f attn-split.list

# fused-vs-eager MoE routing tolerance: same full-engine link as tc-tol, and
# the same self-skipping shape (no GPU / not MoE / no full offload / the fused
# router never engaged all skip rather than pass)
TEST_MOE_TOL_SRC = tests/test_moe_tol.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_MOE_TOL): $(TEST_MOE_TOL_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_MOE_TOL_SRC) -o $@ $(LDFLAGS)

TEST_MOE_ROUTER_SRC = tests/test_moe_router.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_MOE_ROUTER): $(TEST_MOE_ROUTER_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_MOE_ROUTER_SRC) -o $@ $(LDFLAGS)

# residency-warning wording: needs the loader (the hot-set estimate has to
# agree with the actual tensor set), so it takes the same link as the two above
TEST_PAGING_WARN_SRC = tests/test_paging_warn.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_PAGING_WARN): $(TEST_PAGING_WARN_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_PAGING_WARN_SRC) -o $@ $(LDFLAGS)
# reservation auto-fit arithmetic: no model file, no GPU, no fixture -- the
# regime it covers is unreachable on a dev machine, so it is fed real 7B/24 GB
# numbers directly. See the header of tests/test_autofit.c.
TEST_AUTOFIT_SRC = tests/test_autofit.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                  $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
TEST_QWEN4_PLE_SRC = $(TEST_AUTOFIT_SRC:tests/test_autofit.c=tests/test_qwen4_ple.c)
test-qwen4-ple: $(TEST_QWEN4_PLE_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_QWEN4_PLE_SRC) -o $@ $(LDFLAGS)
TEST_QWEN4_TRAIN_GRAD_SRC = $(TEST_AUTOFIT_SRC:tests/test_autofit.c=tests/test_qwen4_train_grad.c)
QWEN4_TRAIN_TOY = $(OBJDIR)/test-qwen4-train
$(QWEN4_TRAIN_TOY)-split.gguf: scripts/make-test-qwen4exp.py $(GGUF_FIXTURE_LIB) | $(OBJDIR)
	QWEN4EXP_TEST_EXPERTS=256 QWEN4EXP_TEST_USED=8 QWEN4EXP_TEST_TOPK=40 $(PYTHON) $< $@
$(QWEN4_TRAIN_TOY)-fused.gguf: scripts/make-test-qwen4exp.py $(GGUF_FIXTURE_LIB) | $(OBJDIR)
	QWEN4EXP_TEST_EXPERTS=256 QWEN4EXP_TEST_USED=8 QWEN4EXP_TEST_TOPK=40 QWEN4EXP_TEST_FUSED=1 $(PYTHON) $< $@
$(QWEN4_TRAIN_TOY)-sparse.gguf: scripts/make-test-qwen4exp.py $(GGUF_FIXTURE_LIB) | $(OBJDIR)
	QWEN4EXP_TEST_EXPERTS=256 QWEN4EXP_TEST_USED=8 QWEN4EXP_TEST_TOPK=8 QWEN4EXP_TEST_FUSED=1 $(PYTHON) $< $@
$(QWEN4_TRAIN_TOY)-adapter.full.gguf: $(QWEN4_TRAIN_TOY)-split.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=qwen35 $(PYTHON) scripts/make-test-lora.py $< $(QWEN4_TRAIN_TOY)-adapter
# Finite differences stay within the same discrete selection while the
# selected experts' mixture weights respond to the perturbed router input.
$(QWEN4_TRAIN_TOY)-routes.jsonl: tests/test_qwen4_train_grad.c | $(OBJDIR)
	$(PYTHON) -c 'import json; print("\n".join(json.dumps(dict(pos=p, layer=l, experts=[0, 31, 63, 95, 127, 159, 207, 255])) for p in range(38) for l in range(4)))' > $@
$(QWEN4_TRAIN_TOY)-qsa/groups-03.i32: tests/test_qwen4_train_grad.c | $(OBJDIR)
	mkdir -p $(dir $@)
	$(PYTHON) -c 'import pathlib, struct; pathlib.Path("$@").write_bytes(b"".join(struct.pack("<2i", 0, (p + 1) // 4 - 1) for p in range(38)))'
$(TEST_QWEN4_TRAIN_GRAD): $(TEST_QWEN4_TRAIN_GRAD_SRC) $(HDR) test-fit-qwen4mtp.gguf \
                         $(QWEN4_TRAIN_TOY)-fused.gguf $(QWEN4_TRAIN_TOY)-adapter.full.gguf $(QWEN4_TRAIN_TOY)-routes.jsonl \
                         $(QWEN4_TRAIN_TOY)-sparse.gguf $(QWEN4_TRAIN_TOY)-qsa/groups-03.i32
	$(CC) $(CFLAGS) -I src $(TEST_QWEN4_TRAIN_GRAD_SRC) -o $@ $(LDFLAGS)
$(TEST_AUTOFIT): $(TEST_AUTOFIT_SRC) $(HDR) test-fit-mtp.gguf test-fit-qwen4mtp.gguf test-fit-qwen4mtp-paged.gguf
	$(CC) $(CFLAGS) -I src $(TEST_AUTOFIT_SRC) -o $@ $(LDFLAGS)
# the Responses framing state machine, driven directly over a socketpair.
# Includes completion.c (the framer is static there) and links the engine
# around it — the runner's object set minus main.c, server.c and the file the
# test itself includes.
TEST_RESP_SM_SRC = tests/test_responses_sm.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                  $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o \
                  $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o \
                  $(OBJDIR)/template.o $(OBJDIR)/vramreg.o $(OBJDIR)/http.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/ecdsa.o $(OBJDIR)/oms.o $(OBJDIR)/registry.o $(OBJDIR)/provenance.o $(OBJDIR)/respstore.o $(OBJDIR)/receipts.o $(OBJDIR)/watermark.o $(OBJDIR)/kvsnap.o $(OBJDIR)/scheduler.o $(OBJDIR)/decide.o $(OBJDIR)/clef.o $(GPU_OBJ)
$(TEST_RESP_SM): $(TEST_RESP_SM_SRC) src/completion.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_RESP_SM_SRC) -o $@ $(LDFLAGS)

# a client "stop" sequence under constrained output. Same link as the framing
# test above and for the same reason -- gen_ctx and stop_feed are static in
# completion.c, and the property under test is that the engine's validator and
# that sink agree on what the client received, so neither side may be stubbed.
TEST_STOP_CONSTRAINT_SRC = tests/test_stop_constraint.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                  $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o \
                  $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o \
                  $(OBJDIR)/template.o $(OBJDIR)/vramreg.o $(OBJDIR)/http.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/ecdsa.o $(OBJDIR)/oms.o $(OBJDIR)/registry.o $(OBJDIR)/provenance.o $(OBJDIR)/respstore.o $(OBJDIR)/receipts.o $(OBJDIR)/watermark.o $(OBJDIR)/kvsnap.o \
                  $(OBJDIR)/scheduler.o $(OBJDIR)/decide.o $(OBJDIR)/clef.o $(GPU_OBJ)
$(TEST_STOP_CONSTRAINT): $(TEST_STOP_CONSTRAINT_SRC) src/completion.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_STOP_CONSTRAINT_SRC) -o $@ $(LDFLAGS)

# the per-request prompt BUDGET, on all three tool-calling surfaces. The
# renderer truncates silently at its cap, so a buffer estimate that misses a
# term drops the tail of the prompt -- the user's own turn -- with no error.
# handle_chat is static in server.c, so that TU is #included by the test and
# left out of the link; completion.c is out too, because the test captures the
# prompt instead of generating from it.
TEST_BUDGET_SRC = tests/test_prompt_budget.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                  $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o \
                  $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o \
                  $(OBJDIR)/template.o $(OBJDIR)/vramreg.o $(OBJDIR)/http.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/ecdsa.o $(OBJDIR)/oms.o $(OBJDIR)/registry.o $(OBJDIR)/provenance.o $(OBJDIR)/respstore.o $(OBJDIR)/receipts.o $(OBJDIR)/watermark.o $(OBJDIR)/kvsnap.o \
                  $(OBJDIR)/scheduler.o $(OBJDIR)/decide.o $(OBJDIR)/clef.o $(OBJDIR)/api_responses.o $(OBJDIR)/api_anthropic.o \
                  $(OBJDIR)/session.o $(GPU_OBJ)
$(TEST_BUDGET): $(TEST_BUDGET_SRC) src/server.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_BUDGET_SRC) -o $@ $(LDFLAGS)

# a replayed tool result must name the function it came from, on all three
# tool-calling surfaces. Same recipe as the budget test -- handle_chat is
# static in server.c, so that TU is #included by the test and left out of the
# link -- plus a socketpair, because half of what is asserted is the 400 a
# request that cannot be attributed gets back.
TEST_ATTRIB_SRC = tests/test_tool_attribution.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                  $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o \
                  $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o \
                  $(OBJDIR)/template.o $(OBJDIR)/vramreg.o $(OBJDIR)/http.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/ecdsa.o $(OBJDIR)/oms.o $(OBJDIR)/registry.o $(OBJDIR)/provenance.o $(OBJDIR)/respstore.o $(OBJDIR)/receipts.o $(OBJDIR)/watermark.o $(OBJDIR)/kvsnap.o \
                  $(OBJDIR)/scheduler.o $(OBJDIR)/decide.o $(OBJDIR)/clef.o $(OBJDIR)/api_responses.o $(OBJDIR)/api_anthropic.o \
                  $(OBJDIR)/session.o $(GPU_OBJ)
$(TEST_ATTRIB): $(TEST_ATTRIB_SRC) src/server.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_ATTRIB_SRC) -o $@ $(LDFLAGS)

# The same inbound translations under injected allocation failure. Same source
# set minus the three files that DO the translating -- server.c, api_responses.c
# and api_anthropic.c are compiled INTO the test with substituted allocators.
TEST_MSG_OOM = $(TEST_BATCH:test-batch%=test-prompt-oom%)
TEST_MSG_OOM_SRC = tests/test_prompt_oom.c \
                   $(filter-out $(OBJDIR)/api_anthropic.o $(OBJDIR)/api_responses.o \
                                $(OBJDIR)/json.o,\
                     $(TEST_ATTRIB_SRC:tests/test_tool_attribution.c=))
$(TEST_MSG_OOM): $(TEST_MSG_OOM_SRC) src/server.c src/api_anthropic.c \
                 src/api_responses.c src/json.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_MSG_OOM_SRC) -o $@ $(LDFLAGS)

# R6.144: a session whose generation the device cuts answers 500 device_failed, on a model whose sessions still save
# (test.gguf). The same recipe as the attribution test (handle_session_start is static in server.c, so that TU is
# #included and left out of the link), minus session.o: session.c is compiled INTO the test with model_forward
# substituted, the way the OOM test substitutes the allocators, so no switch is added to the shipped binary.
TEST_SESSION_DF_SRC = tests/test_session_device_fail.c \
                      $(filter-out $(OBJDIR)/session.o,$(TEST_ATTRIB_SRC:tests/test_tool_attribution.c=))
$(TEST_SESSION_DF): $(TEST_SESSION_DF_SRC) src/server.c src/session.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_SESSION_DF_SRC) -o $@ $(LDFLAGS)

# The runner side of the template-conformance gate. Same recipe as the two
# tests above, and for the same reason: the flattening from an OpenAI request
# to the renderer's flat turns is handle_chat's, it is static in server.c, and
# a harness that RE-IMPLEMENTED it would be comparing jinja against a copy of
# runner rather than against runner. So server.c is #included and the
# generation path is stubbed out of the link -- the prompt is the artifact,
# nothing is generated from it.
#
# api_responses.c / api_anthropic.c are additionally left out: only server.c's
# route table refers to them, the gate never reaches it, and dropping them
# keeps the add_generation_prompt interception (see the driver's header
# comment) confined to one translation unit.
TMPL_CONF_RENDER_SRC = scripts/template-conformance-render.c $(OBJDIR)/gguf.o \
                  $(OBJDIR)/compat.o $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) \
                  $(OBJDIR)/sample.o $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o \
                  $(OBJDIR)/engine.o $(OBJDIR)/template.o $(OBJDIR)/vramreg.o $(OBJDIR)/http.o \
                  $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/ecdsa.o $(OBJDIR)/oms.o $(OBJDIR)/registry.o $(OBJDIR)/provenance.o $(OBJDIR)/respstore.o $(OBJDIR)/receipts.o $(OBJDIR)/watermark.o $(OBJDIR)/kvsnap.o $(OBJDIR)/scheduler.o $(OBJDIR)/decide.o $(OBJDIR)/clef.o $(OBJDIR)/session.o $(GPU_OBJ)
$(TMPL_CONF_RENDER): $(TMPL_CONF_RENDER_SRC) src/server.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TMPL_CONF_RENDER_SRC) -o $@ $(LDFLAGS)

# server_run twice in one process: the property a once-per-process global can
# hide forever, because nothing ever asks the state to come back.
TEST_RESTART = $(TEST_BATCH:test-batch%=test-server-restart%)
TEST_RESTART_SRC = tests/test_server_restart.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                   $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o \
                   $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o \
                   $(OBJDIR)/template.o $(OBJDIR)/vramreg.o $(OBJDIR)/http.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/ecdsa.o $(OBJDIR)/oms.o $(OBJDIR)/registry.o $(OBJDIR)/provenance.o $(OBJDIR)/respstore.o $(OBJDIR)/receipts.o $(OBJDIR)/watermark.o $(OBJDIR)/kvsnap.o \
                   $(OBJDIR)/scheduler.o $(OBJDIR)/completion.o $(OBJDIR)/decide.o $(OBJDIR)/clef.o $(OBJDIR)/api_responses.o \
                   $(OBJDIR)/api_anthropic.o $(OBJDIR)/session.o $(OBJDIR)/server.o $(GPU_OBJ)
$(TEST_RESTART): $(TEST_RESTART_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_RESTART_SRC) -o $@ $(LDFLAGS)

# /v1/capabilities is answered on the accept thread and dereferences the
# resident model; a slot thread frees that model on any swap. Only ASan makes
# the read of freed bytes loud, so this gate is BUILT sanitized rather than
# added to `make test` -- same shape as test-shared-asan above. Kept out of the
# default run because it starts a real server and drives it for a few seconds.
TEST_SWAP_RACE_SRC = tests/test_swap_race.c src/gguf.c src/compat.c \
                     src/quants.c src/tokenizer.c src/model.c $(INKLING2_SRC) src/qsa_score.c src/sample.c \
                     src/jsonmode.c $(SCHEMA_SRC) src/json.c src/engine.c \
                     src/template.c src/vramreg.c src/http.c src/envelope.c src/ed25519.c $(MLDSA_SRC) src/ecdsa.c src/oms.c src/registry.c src/provenance.c src/lineage.c src/respstore.c src/receipts.c src/watermark.c src/kvsnap.c \
                     src/scheduler.c src/completion.c src/api_responses.c \
                     src/api_anthropic.c src/session.c src/server.c src/decide.c src/clef.c $(GPU_SRC)
# Parallel slots share one tokenizer and encode on their own threads; under
# ThreadSanitizer any per-call state left in the shared struct is a report,
# and TSan exits non-zero on one. Not in `make test` (MinGW has no TSan); CI
# runs it beside test-swap-race.
TEST_TOKENIZER_RACE_SRC = tests/test_tokenizer_race.c src/tokenizer.c src/gguf.c \
                          src/compat.c src/quants.c
test-tokenizer-race: $(TEST_TOKENIZER_RACE_SRC) $(HDR) test.gguf
	$(CC) -O1 -g -fsanitize=thread -fno-omit-frame-pointer -fno-fast-math \
	    -std=gnu11 -Wall -Wno-unused-const-variable $(GPU_BACKEND_DEF) -I src \
	    $(TEST_TOKENIZER_RACE_SRC) -o test-tokenizer-race-bin -lm -lpthread
	TSAN_OPTIONS=halt_on_error=1 ./test-tokenizer-race-bin test.gguf

test-swap-race: $(PMATH_ASAN_OBJ) $(TEST_SWAP_RACE_SRC) tests/test_cancel_race.c $(HDR) test.gguf
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer \
	    -fno-fast-math -std=gnu11 -Wall $(GPU_BACKEND_DEF) -I src $(TEST_SWAP_RACE_SRC) $(PMATH_ASAN_OBJ) \
	    -o test-swap-race-bin $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=0 ./test-swap-race-bin test.gguf
	$(MAKE) test-cancel-race

# Same sanitized server gate, with a compile-time barrier that forces the
# cancel waiter to resume only after its slot has been reused or stopped
# (R6.68.8, R6.68.9). The stop case runs on its own port: a waiter that reads
# its slot after the stop freed it is a heap-use-after-free here.
test-cancel-race: $(PMATH_ASAN_OBJ) tests/test_cancel_race.c $(TEST_SWAP_RACE_SRC) $(HDR) test.gguf
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer \
	    -fno-fast-math -std=gnu11 -Wall $(GPU_BACKEND_DEF) -I src -DRUNNER_TEST_CANCEL_WAIT \
	    tests/test_cancel_race.c $(filter-out tests/test_swap_race.c,$(TEST_SWAP_RACE_SRC)) $(PMATH_ASAN_OBJ) \
	    -o test-cancel-race-bin $(LDFLAGS)
	ASAN_OPTIONS=detect_leaks=0 ./test-cancel-race-bin test.gguf 18107
	ASAN_OPTIONS=detect_leaks=0 ./test-cancel-race-bin test.gguf 18108 stop

# the weight-residency platform layer: mlock, mincore, major faults, available
# RAM. compat.c only -- these are platform shims, not engine code.
TEST_RESIDENCY = $(TEST_BATCH:test-batch%=test-residency%)
$(TEST_RESIDENCY): tests/test_residency.c $(OBJDIR)/compat.o $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_residency.c $(OBJDIR)/compat.o -o $@ $(LDFLAGS)

# what this process may use: the host's CPUs and RAM narrowed by the cgroup
# limits (cpu.max, memory.max), read from fixture trees the test writes
TEST_CAPACITY = $(TEST_BATCH:test-batch%=test-capacity%)
$(TEST_CAPACITY): tests/test_capacity.c $(OBJDIR)/compat.o $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_capacity.c $(OBJDIR)/compat.o -o $@ $(LDFLAGS)

# the device turn is FIFO, not just exclusive. scheduler.c is #included by the
# test (the turnstile is static) so it is NOT linked here.
TEST_SCHED_TURN = $(TEST_BATCH:test-batch%=test-sched-turn%)
TEST_SCHED_TURN_SRC = tests/test_sched_turn.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                      $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o \
                      $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o \
                      $(OBJDIR)/template.o $(OBJDIR)/vramreg.o $(OBJDIR)/http.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/ecdsa.o $(OBJDIR)/oms.o $(OBJDIR)/registry.o $(OBJDIR)/provenance.o $(OBJDIR)/respstore.o $(OBJDIR)/receipts.o $(OBJDIR)/watermark.o $(OBJDIR)/kvsnap.o $(GPU_OBJ)
$(TEST_SCHED_TURN): $(TEST_SCHED_TURN_SRC) src/scheduler.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_SCHED_TURN_SRC) -o $@ $(LDFLAGS)

# the writer a stream uses under the device turn: never blocks, loses nothing
TEST_STREAM_OUT = $(TEST_BATCH:test-batch%=test-stream-out%)
$(TEST_STREAM_OUT): tests/test_stream_out.c $(OBJDIR)/http.o $(OBJDIR)/json.o $(OBJDIR)/compat.o $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_stream_out.c $(OBJDIR)/http.o $(OBJDIR)/json.o $(OBJDIR)/compat.o -o $@ $(LDFLAGS)

# no blocking client write under the device turn, on a CPU server
test-turn-guard: runner-turn-guard test.gguf
	RUNNER_REQUIRE_TURN_GUARD=1 $(PYTHON) -m pytest -q -rs --junitxml=.build/ci/turn-guard.xml tests/test_turn_write_guard.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/turn-guard.xml

# snapshot persistence: the round trip, and the refusals that matter more
TEST_PFX_PERSIST = $(TEST_BATCH:test-batch%=test-prefix-persist%)
TEST_PFX_PERSIST_SRC = tests/test_prefix_persist.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                       $(QUANTS_OBJ) $(OBJDIR)/tokenizer.o $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/sample.o \
                       $(OBJDIR)/jsonmode.o $(SCHEMA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/engine.o \
                       $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_PFX_PERSIST): $(TEST_PFX_PERSIST_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_PFX_PERSIST_SRC) -o $@ $(LDFLAGS)

# R6.101: kvsnap manifest replacement (Windows-visible overwrite + symlink refusal)
TEST_KVSNAP_REPLACE = $(TEST_BATCH:test-batch%=test-kvsnap-replace%)
TEST_KVSNAP_REPLACE_SRC = tests/test_kvsnap_replace.c $(filter-out tests/test_sched_turn.c,$(TEST_SCHED_TURN_SRC)) $(OBJDIR)/scheduler.o
$(TEST_KVSNAP_REPLACE): $(TEST_KVSNAP_REPLACE_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_KVSNAP_REPLACE_SRC) -o $@ $(LDFLAGS)

TEST_PARTIAL_FDOPEN = $(TEST_BATCH:test-batch%=test-partial-fdopen%)
$(TEST_PARTIAL_FDOPEN): tests/test_partial_fdopen.c src/compat.c $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_partial_fdopen.c -o $@ $(LDFLAGS)

TEST_QUANTIZE_SRC = tests/test_quantize.c $(QUANTIZE_OBJ) $(OBJDIR)/gguf.o \
                    $(OBJDIR)/compat.o $(QUANTS_OBJ) $(PMATH_OBJ) $(OBJDIR)/json.o
$(TEST_QUANTIZE): $(TEST_QUANTIZE_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_QUANTIZE_SRC) -o $@ $(LDFLAGS)

# Every allocation of a file transformation failed in turn, and the refusals
# between its stages (tests/test_quantize_oom.c): quantize.c is compiled into
# the test with its allocators substituted, under QUANTS_CFLAGS as quantize.o
# is, so it links what quantize.o would and not quantize.o itself.
TEST_QUANTIZE_OOM_SRC = tests/test_quantize_oom.c $(OBJDIR)/gguf.o \
                        $(OBJDIR)/compat.o $(QUANTS_OBJ) $(OBJDIR)/json.o
$(TEST_QUANTIZE_OOM): $(TEST_QUANTIZE_OOM_SRC) src/quantize.c $(HDR)
	$(CC) $(QUANTS_CFLAGS) -I src $(TEST_QUANTIZE_OOM_SRC) -o $@ $(LDFLAGS)

# R6.68.5: every allocation of `runner lineage DIR` failed in turn
# (tests/test_lineage_oom.c). lineage.c is compiled into the test with its
# allocators substituted, so the test links every other runner object and
# not lineage.o (nor main.o: the test has its own main).
TEST_LINEAGE_OOM_OBJ = $(filter-out $(OBJDIR)/lineage.o $(OBJDIR)/main.o,$(RUNNER_OBJ))
$(TEST_LINEAGE_OOM): tests/test_lineage_oom.c src/lineage.c $(TEST_LINEAGE_OOM_OBJ) $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_lineage_oom.c $(TEST_LINEAGE_OOM_OBJ) -o $@ $(LDFLAGS)

# R6.68.5: every allocation of derive's --target-size planning failed in turn
# (tests/test_derive_oom.c), built the same way with derive.c compiled in.
TEST_DERIVE_OOM_OBJ = $(filter-out $(OBJDIR)/derive.o $(OBJDIR)/main.o,$(RUNNER_OBJ))
$(TEST_DERIVE_OOM): tests/test_derive_oom.c src/derive.c $(TEST_DERIVE_OOM_OBJ) $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_derive_oom.c $(TEST_DERIVE_OOM_OBJ) -o $@ $(LDFLAGS)

# vramreg.c is #included (calloc-hooked) by the test, so it is not linked here
$(TEST_VRAM_ROLLBACK): tests/test_vram_rollback.c $(OBJDIR)/compat.o $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_vram_rollback.c $(OBJDIR)/compat.o -o $@ $(LDFLAGS)

$(TEST_GGUF_GETTERS): tests/test_gguf_getters.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_gguf_getters.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) -o $@ $(LDFLAGS)

$(TEST_PARSE): tests/test_parse.c $(OBJDIR)/compat.o src/compat.h
	$(CC) $(CFLAGS) -I src tests/test_parse.c $(OBJDIR)/compat.o -o $@ $(LDFLAGS)

$(TEST_HFHUB): tests/test_hfhub.c $(OBJDIR)/hfhub.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/compat.o src/hfhub.h
	$(CC) $(CFLAGS) -I src tests/test_hfhub.c $(OBJDIR)/hfhub.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/compat.o -o $@ $(LDFLAGS)

$(TEST_ENVELOPE): tests/test_envelope.c $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/compat.o src/envelope.h src/json.h src/runner.h
	$(CC) $(CFLAGS) -I src tests/test_envelope.c $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/compat.o -o $@ $(LDFLAGS)

# R6.137: the platform JSON helper (well-formed whatever it is handed), the one
# enum-keyed table of determinism reasons that name a C-library call, and the
# replay's platform verdict with the host's facts injected (every known and
# unknown combination, escaping). The reader/writer stay linked in so a
# signature change in train_record.h fails the build, not the test.
$(TEST_TRAIN_RECORD): tests/test_train_record.c $(OBJDIR)/train_record.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/compat.o src/train_record.h src/json.h src/runner.h
	$(CC) $(CFLAGS) -I src tests/test_train_record.c $(OBJDIR)/train_record.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/compat.o -o $@ $(LDFLAGS)

# SHA-256 on every backend the host has (the CPU's instructions and the
# portable code) against reference digests (tests/test_sha256.c, envelope.c
# compiled in to reach the backend switch).
$(TEST_SHA256): tests/test_sha256.c src/envelope.c $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/compat.o src/envelope.h src/json.h src/runner.h
	$(CC) $(CFLAGS) -I src tests/test_sha256.c $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/compat.o -o $@ $(LDFLAGS)

# receipt and model-signature primitives: RFC 8032 / RFC 6979 known answers
$(TEST_ED25519): tests/test_ed25519.c $(OBJDIR)/ed25519.o src/ed25519.h
	$(CC) $(CFLAGS) -I src tests/test_ed25519.c $(OBJDIR)/ed25519.o -o $@ $(LDFLAGS)

# portable math (T3) against libm: accuracy bounds and special values; built
# without RUNNER_PORTABLE_MATH so both implementations are visible
# fpclass.h under the engine's own CFLAGS (-ffast-math): the class tests must
# hold on whatever compiler builds the runner (see the header)
$(TEST_FPCLASS): tests/test_fpclass.c src/fpclass.h
	$(CC) $(CFLAGS) -I src tests/test_fpclass.c -o $@ $(LDFLAGS)

# act.h's sigmoid and SiLU under the engine's own CFLAGS (-ffast-math): the
# plain forms return NaN below about -88 on x86-64 (see the header)
$(TEST_ACT): tests/test_act.c src/act.h src/fpclass.h $(PMATH_OBJ)
	$(CC) $(CFLAGS) -I src tests/test_act.c $(PMATH_OBJ) -o $@ $(LDFLAGS)

$(TEST_PMATH): tests/test_pmath.c $(PMATH_OBJ) src/pmath.h
	$(CC) -O2 -fno-fast-math -ffp-contract=off -std=gnu11 -Wall -I src tests/test_pmath.c $(PMATH_OBJ) -o $@ -lm

# R6.86 / R6.164: pmath.h's p_expf against (float)pm_exp_d, bit for bit.
# Since R6.164 both bodies live in $(PMATH_OBJ) (strict float).
$(TEST_PMATH_EXPF): tests/test_pmath_expf.c $(PMATH_OBJ) src/pmath.h
	$(CC) $(QUANTS_CFLAGS) -ffp-contract=off -I src tests/test_pmath_expf.c $(PMATH_OBJ) -o $@ -lm
$(TEST_PMATH_EXPF_DEFAULT): tests/test_pmath_expf.c $(PMATH_OBJ) src/pmath.h
	$(CC) $(CFLAGS) -I src tests/test_pmath_expf.c $(PMATH_OBJ) -o $@ -lm
.PHONY: test-pmath-expf-all test-pmath-expf-all-default
test-pmath-expf-all: $(TEST_PMATH_EXPF)
	./$(TEST_PMATH_EXPF) --all
test-pmath-expf-all-default: $(TEST_PMATH_EXPF_DEFAULT)
	./$(TEST_PMATH_EXPF_DEFAULT) --all

# R6.164 gate (a) and (c): every pmath float function (array + scalar loops
# compiled with the build's DEFAULT -ffast-math flags) and every double helper
# against a strict T3 reference object compiled with -fno-fast-math -ffp-contract=off
# (without -fno-trapping-math). Linked without -ffast-math so crtfastmath.o
# never flushes subnormals during the bit-exact check.
$(OBJDIR)/test_pmath_strict_ref.o: tests/test_pmath_strict_ref.c src/pmath.h Makefile
	@mkdir -p $(dir $@)
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -fno-fast-math -ffp-contract=off -DRUNNER_PMATH_STRICT_BODIES -I src -c tests/test_pmath_strict_ref.c -o $@
$(OBJDIR)/test_pmath_loop_caller.o: tests/test_pmath_loop_caller.c src/pmath.h Makefile
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I src -c tests/test_pmath_loop_caller.c -o $@
$(TEST_PMATH_GATE): tests/test_pmath_gate.c $(OBJDIR)/test_pmath_loop_caller.o $(OBJDIR)/test_pmath_strict_ref.o $(PMATH_OBJ)
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -fno-fast-math -ffp-contract=off -I src \
	    tests/test_pmath_gate.c $(OBJDIR)/test_pmath_loop_caller.o $(OBJDIR)/test_pmath_strict_ref.o $(PMATH_OBJ) -o $@ $(LDFLAGS)
.PHONY: test-pmath-gate-all test-pmath-one-copy
test-pmath-gate-all: $(TEST_PMATH_GATE)
	./$(TEST_PMATH_GATE) --all

# R6.164 gate (b): structural check across every object runner links.
# Verifies: (1) pmath.h rejects -ffast-math + -DRUNNER_PMATH_STRICT_BODIES;
# (2) pmath bodies may exist ONLY in strict objects ($(PMATH_OBJ) and
# $(INKLING2_OBJS)), never in any other object; (3) each strict object has 0
# fused double operations (0 FMA of any kind in $(PMATH_OBJ)) and preserves
# unfolded two-constant Cody-Waite reductions.
test-pmath-one-copy: $(RUNNER_OBJ) scripts/check-pmath-one-copy.py
	$(PYTHON) scripts/check-pmath-one-copy.py --nm "$(NM)" --cc "$(CC)" --pmath-obj $(PMATH_OBJ) $(foreach o,$(INKLING2_OBJS),--strict-obj $(o)) -- $(RUNNER_OBJ)

# R6.86 / R6.164: the compiler's own report that the strict portable exp array
# loops in src/pmath.c (p_expf_arr, p_expf_sub_arr) are vectorized under
# PMATH_CFLAGS, and that src/softmax.h delegates to p_expf_sub_arr().
PMATH_VEC_FLAGS = $(CFLAGS) $(if $(filter -DRUNNER_PORTABLE_MATH,$(CFLAGS)),,-DRUNNER_PORTABLE_MATH -include src/pmath.h $(PMATH_FEATURES_$(BUILD_OS)))
.PHONY: test-pmath-vec
test-pmath-vec:
	@mkdir -p $(OBJDIR)
	$(PYTHON) scripts/check-pmath-vec.py --cc "$(CC)" --source src/pmath.c -- $(PMATH_CFLAGS) -I src -c src/pmath.c -o $(OBJDIR)/pmath-vec-pmath.o

# R6.86: what a NaN does at the portable exp's callers (tests/test_pmath_callers.c):
# the engine's sampler and softmax built with the default flags (the C
# library's expf) and as a portable build of them (pmath.h's), each printing
# its answers for NaN inputs; the two must be identical, so that a portable
# default changes nothing for a poisoned value. In make test. Not for T3=1,
# whose flags are already portable: both builds would be the same.
$(TEST_PMATH_CALLERS_D): tests/test_pmath_callers.c src/sample.c src/sample.h src/softmax.h $(PMATH_OBJ)
	$(CC) $(CFLAGS) -I src tests/test_pmath_callers.c src/sample.c $(PMATH_OBJ) -o $@ -lm
$(TEST_PMATH_CALLERS_P): tests/test_pmath_callers.c src/sample.c src/sample.h src/softmax.h src/pmath.h $(PMATH_OBJ)
	$(CC) $(PMATH_VEC_FLAGS) -I src tests/test_pmath_callers.c src/sample.c $(PMATH_OBJ) -o $@ -lm
.PHONY: test-pmath-callers
test-pmath-callers: $(TEST_PMATH_CALLERS_D) $(TEST_PMATH_CALLERS_P)
	@case " $(CFLAGS) " in *" -DRUNNER_PORTABLE_MATH "*) \
	  echo "test-pmath-callers: not run: these flags are portable already, so both builds are one"; exit 0;; esac; \
	./$(TEST_PMATH_CALLERS_D) > test-pmath-callers-default.out && ./$(TEST_PMATH_CALLERS_P) > test-pmath-callers-portable.out \
	  || { echo "FAIL: a caller test binary failed"; exit 1; }; \
	$(PYTHON) -c "import sys; d = open(sys.argv[1], 'rb').read().splitlines(); p = open(sys.argv[2], 'rb').read().splitlines(); bad = [(a, b) for a, b in zip(d, p) if a != b]; \
	  ok = d and len(d) == len(p) and not bad; \
	  print('pmath-callers: ok: the sampler and the softmax give the default build\'s answers for %d NaN cases in a portable build' % len(d) if ok else 'FAIL: a NaN at the exp\'s callers gives other answers in a portable build than in the default build:'); \
	  [print('  default:  %s\n  portable: %s' % (a.decode(), b.decode())) for a, b in bad]; sys.exit(0 if ok else 1)" \
	  test-pmath-callers-default.out test-pmath-callers-portable.out

# R6.86: the attention softmax's OUTPUT in a portable build of the default
# flags, bit for bit, against the softmax before R6.86 (main's fused loop with
# main's expf), over every length to 300 and around the SIMD steps to 4096;
# with a live control (the fused loop with the vector-friendly exp must
# differ under -ffast-math). In make test (tests/test_pmath_softmax.c).
$(TEST_PMATH_SOFTMAX): tests/test_pmath_softmax.c src/softmax.h src/pm_order.h src/pmath.h $(PMATH_OBJ)
	$(CC) $(PMATH_VEC_FLAGS) -I src tests/test_pmath_softmax.c $(PMATH_OBJ) -o $@ -lm

# R6.86: the softmax and SwiGLU loops timed with the p_expf this change
# replaced and with the new one, interleaved, in one binary built as
# test-pmath-vec compiles the engine (tests/bench_pmath_loops.c). A
# measurement for the record, not a gate.
$(BENCH_PMATH_LOOPS): tests/bench_pmath_loops.c src/pmath.h $(PMATH_OBJ)
	$(CC) $(PMATH_VEC_FLAGS) -I src tests/bench_pmath_loops.c $(PMATH_OBJ) -o $@ -lm
.PHONY: bench-pmath-loops
bench-pmath-loops: $(BENCH_PMATH_LOOPS)
	./$(BENCH_PMATH_LOOPS)

# R6.86: a portable build (T3=1, or -DRUNNER_PORTABLE_MATH in CFLAGS) calls
# none of the C library's expf, logf, sinf, cosf, tanhf and powf, whose last
# bits differ by platform. Every object `runner` links is read with nm -u.
# sincosf and __sincosf_stret are the names a compiler gives a sinf and a cosf
# of one angle that it fuses, and __imp_ is how a Windows object names a DLL
# import. The live control: some object must import malloc, or nm listed
# nothing and the check would pass on nothing. The ci t3 job runs it after
# its T3 build.
NM ?= nm
PMATH_LIBM_RE = ^_*(imp_)?_*(expf|logf|sinf|cosf|tanhf|powf|sincosf|sincosf_stret)$$
.PHONY: test-portable-imports
test-portable-imports: $(RUNNER_OBJ)
	@case " $(CFLAGS) " in *" -DRUNNER_PORTABLE_MATH "*) ;; \
	  *) echo "FAIL: not a portable build; run make T3=1 test-portable-imports"; exit 1;; esac; \
	syms=$$(for o in $(RUNNER_OBJ); do \
	  out=$$($(NM) -u "$$o") || exit 1; \
	  printf '%s\n' "$$out" | awk -v o="$$o" 'NF {print o, $$NF}'; done) \
	  || { echo "FAIL: $(NM) could not read the objects"; exit 1; }; \
	printf '%s\n' "$$syms" | awk '$$2 ~ /^_*(imp_)?_*malloc$$/ {n++} END {exit !(n > 0)}' \
	  || { echo "FAIL: nm listed no import of malloc in $(words $(RUNNER_OBJ)) objects: the scan read nothing"; exit 1; }; \
	bad=$$(printf '%s\n' "$$syms" | awk '$$2 ~ /$(PMATH_LIBM_RE)/'); \
	if [ -n "$$bad" ]; then \
	  echo "FAIL: a portable build imports the C library's transcendental functions:"; \
	  printf '%s\n' "$$bad" | sed 's/^/  /'; exit 1; fi; \
	echo "portable imports ok: $(words $(RUNNER_OBJ)) objects, none imports expf, logf, sinf, cosf, tanhf or powf"

# ML-DSA-44: NIST ACVP FIPS 204 known answers (key generation from a seed,
# deterministic signature), then sign/verify/tamper on the wrapper
$(TEST_MLDSA): tests/test_mldsa.c tests/mldsa_kat.h $(MLDSA_OBJ) src/mldsa.h
	$(CC) $(CFLAGS) -I src -I tests tests/test_mldsa.c $(MLDSA_OBJ) -o $@ $(LDFLAGS)

$(TEST_WATERMARK): tests/test_watermark.c $(OBJDIR)/watermark.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/compat.o src/watermark.h
	$(CC) $(CFLAGS) -I src tests/test_watermark.c $(OBJDIR)/watermark.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/compat.o -o $@ $(LDFLAGS)

$(TEST_ECDSA): tests/test_ecdsa.c $(OBJDIR)/ecdsa.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/compat.o src/ecdsa.h
	$(CC) $(CFLAGS) -I src tests/test_ecdsa.c $(OBJDIR)/ecdsa.o $(OBJDIR)/envelope.o $(OBJDIR)/ed25519.o $(MLDSA_OBJ) $(OBJDIR)/json.o $(OBJDIR)/compat.o -o $@ $(LDFLAGS)

# quants.c joins for tpool_create/tpool_destroy: the test now also pins that an
# over-large -t is clamped to TP_MAX rather than silently discarded.
$(TEST_THREAD_DEFAULT): tests/test_thread_default.c $(OBJDIR)/compat.o src/compat.h $(QUANTS_OBJ)
	$(CC) $(CFLAGS) -I src tests/test_thread_default.c $(OBJDIR)/compat.o $(QUANTS_OBJ) -o $@ $(LDFLAGS)
$(TEST_TPOOL_SPIN): tests/test_tpool_spin.c $(OBJDIR)/compat.o src/compat.h src/tpool.h $(QUANTS_OBJ)
	$(CC) $(CFLAGS) -I src tests/test_tpool_spin.c $(OBJDIR)/compat.o $(QUANTS_OBJ) -o $@ $(LDFLAGS)
test-tpool-spin: $(TEST_TPOOL_SPIN)
	./$(TEST_TPOOL_SPIN)
# R10.29: the note a silent wait says (the GPU kernels' first JIT), checked without a GPU
$(TEST_SLOW_NOTE): tests/test_slow_note.c $(OBJDIR)/compat.o src/compat.h $(QUANTS_OBJ)
	$(CC) $(CFLAGS) -I src tests/test_slow_note.c $(OBJDIR)/compat.o $(QUANTS_OBJ) -o $@ $(LDFLAGS)

# R4.48.6: Inkling 2 Mini's forward runs at its instance's pool size (a server swaps the slot's load pool), and two
# slots' forwards at once give one thread's bits; on the committed tiny inkling2_loop file
TEST_INKLING2_THREADS_SRC = tests/test_inkling2_threads.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                            $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
INKLING2_TINY = tests/fuzz/corpus/inkling_open/tiny-valid.gguf
$(TEST_INKLING2_THREADS): $(TEST_INKLING2_THREADS_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_INKLING2_THREADS_SRC) -o $@ $(LDFLAGS)
# R4.48.15: Inkling 2 Mini's fast CPU route against its reference route, on the tiny file with each dense type the
# real files carry (written by tests/inkling2_tiny.py); and the NVFP4 kernels it takes
TEST_INKLING2_FAST_SRC = tests/test_inkling2_fast.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                         $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
INKLING2_TINY_DENSE = test-inkling2-tiny-f32.gguf test-inkling2-tiny-bf16.gguf test-inkling2-tiny-q8_0.gguf
test-inkling2-tiny-%.gguf: tests/inkling2_tiny.py
	$(PYTHON) tests/inkling2_tiny.py $@ --dense $*
$(TEST_INKLING2_FAST): $(TEST_INKLING2_FAST_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_INKLING2_FAST_SRC) -o $@ $(LDFLAGS)
# R4.48.8.1: the rewrite's decode of an inkling2_loop expert stack, (code * block_scale) * f[e], against the loader's
# reference route value for value (tests/test_inkling2_requant.c), on a tiny file with varied NVFP4 scales and factors
# that are not powers of two; quantize.c is compiled into the test under quantize.o's own flags
INKLING2_TINY_VARIED = test-inkling2-varied.gguf
$(INKLING2_TINY_VARIED): tests/inkling2_tiny.py
	$(PYTHON) tests/inkling2_tiny.py $@ --varied
TEST_INKLING2_REQUANT_SRC = tests/test_inkling2_requant.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) $(PMATH_OBJ) \
                            $(OBJDIR)/json.o $(OBJDIR)/inkling2_gguf.o $(OBJDIR)/inkling2.o
$(TEST_INKLING2_REQUANT): $(TEST_INKLING2_REQUANT_SRC) src/quantize.c $(HDR)
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_INKLING2_REQUANT_SRC) -o $@ $(LDFLAGS)
# R4.48.8.5 gate (a): the q8 K/V cache gives the float32 cache's logits over the round-tripped rows, bit for bit, on
# both CPU routes and across the sliding buffers' slide (tests/test_inkling2_kvq8.c)
$(TEST_INKLING2_KVQ8): $(TEST_INKLING2_FAST_SRC:tests/test_inkling2_fast.c=tests/test_inkling2_kvq8.c) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_INKLING2_FAST_SRC:tests/test_inkling2_fast.c=tests/test_inkling2_kvq8.c) -o $@ $(LDFLAGS)
# R4.48.25: the fast route's own vector kernels (exp, tanh, the SwiGLU block, the attention core) each against
# pmath's double forms, to a bound a few roundings wide (tests/test_inkling2_vmath.c states each rule)
TEST_INKLING2_VMATH_SRC = tests/test_inkling2_vmath.c $(OBJDIR)/inkling2.o $(OBJDIR)/inkling2_ecache.o \
                          $(OBJDIR)/compat.o $(QUANTS_OBJ) $(PMATH_OBJ)
$(TEST_INKLING2_VMATH): $(TEST_INKLING2_VMATH_SRC) $(HDR)
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -fno-fast-math -ffp-contract=off -I src $(TEST_INKLING2_VMATH_SRC) -o $@ $(LDFLAGS)
$(TEST_NVFP4_DOT): tests/test_nvfp4_dot.c $(OBJDIR)/compat.o src/compat.h $(QUANTS_OBJ)
	$(CC) $(CFLAGS) -I src tests/test_nvfp4_dot.c $(OBJDIR)/compat.o $(QUANTS_OBJ) -o $@ $(LDFLAGS)
$(TEST_URING_ECACHE): tests/test_uring_ecache.c $(OBJDIR)/uring_io.o $(OBJDIR)/inkling2_ecache.o $(OBJDIR)/compat.o src/gpu_none.c $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_uring_ecache.c $(OBJDIR)/uring_io.o $(OBJDIR)/inkling2_ecache.o $(OBJDIR)/compat.o src/gpu_none.c -o $@ $(LDFLAGS)
TEST_RANS_SRC = tests/test_rans.c $(filter-out tests/test_nemochonk_m3.c,$(TEST_NEMOCHONK_M3_SRC))
$(TEST_RANS): $(TEST_RANS_SRC) $(HDR)
	$(CC) $(QUANTIZE_CFLAGS) -I src $(TEST_RANS_SRC) -o $@ $(LDFLAGS)

# R4.48.20: TEST-ONLY microbenchmark comparing ink2_par (src/inkling2.c) against
# the house tpool (src/quants.c) on empty barriers and a 2304x2304 BF16 product
# across 1, 4, 8, and 16 threads; timed before switching ink2_par onto tpool.
TEST_INK2_POOL_BENCH_SRC = tests/test_ink2_pool_bench.c $(OBJDIR)/inkling2.o $(OBJDIR)/inkling2_ecache.o \
                           $(OBJDIR)/compat.o $(QUANTS_OBJ) $(PMATH_OBJ)
$(TEST_INK2_POOL_BENCH_BIN): $(TEST_INK2_POOL_BENCH_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_INK2_POOL_BENCH_SRC) -o $@ $(LDFLAGS)
.PHONY: test-ink2-pool-bench
test-ink2-pool-bench: $(TEST_INK2_POOL_BENCH_BIN)
	./$(TEST_INK2_POOL_BENCH_BIN)

# R4.48.9: Inkling 2 Mini on CUDA, G1 (the weights on the device) and G2 (the forward against the CPU engine) on the
# tiny file with each dense type (tests/inkling2_tiny.py). A device target, as the other test-cuda-* ones: not in
# make test; exit 77 without the CUDA backend or a CUDA device. On a CUDA build RUNNER_GPU_LOCK names the lock file held
# with flock for the run (the lab box's protocol: one CUDA process at a time), and the cgroup's memory.current is
# logged first; another backend's build says SKIP (CUDA-only backend) and exits 0 without running the binary or
# flock (stock macOS has none), as the house's other backend-only targets do.
TEST_INKLING2_CUDA_SRC = tests/test_inkling2_cuda.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                         $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
# R4.48.54: the f32 tiny file at a 4096 training context, for the route's reservations at a chunk of 2048
INKLING2_TINY_CTX4K = test-inkling2-ctx4k.gguf
$(INKLING2_TINY_CTX4K): tests/inkling2_tiny.py
	$(PYTHON) tests/inkling2_tiny.py $@ --dense f32 --ctx 4096
# R4.48.64.22.6.1: the wide tiny file (H 256, 2 K/V heads of 64: a K/V row of 128) and its twin with the 20 attention
# projections and the head in Q6_K, written by Runner's own rewrite from the committed plan: the shape on which all four
# Inkling CUDA switches (DENSE_RB, DECODE_WIDE, DENSE_GROUP, UPLOAD_MERGE) reach the model, for the suite's (wq)
INKLING2_WIDE = test-inkling2-wide-f32.gguf
INKLING2_WIDE_Q6K = test-inkling2-wide-q6k.gguf
$(INKLING2_WIDE): tests/inkling2_tiny.py
	$(PYTHON) tests/inkling2_tiny.py $@ --wide
$(INKLING2_WIDE_Q6K): $(INKLING2_WIDE) tests/inkling2_tiny_wide_q6k.json | runner
	./$(RUNNER_EXE) -m $(INKLING2_WIDE) --gpu off -t 4 --type-plan tests/inkling2_tiny_wide_q6k.json \
	  --type-plan-strict --rewrite $@
INKLING2_E32 = test-inkling2-e32.gguf
$(INKLING2_E32): tests/inkling2_tiny.py
	$(PYTHON) tests/inkling2_tiny.py $@ --dense q8_0 --ctx 4096 --experts 32
INKLING2_TINY_CUDA = $(INKLING2_TINY_DENSE) test-inkling2-tiny-f16.gguf test-inkling2-tiny-lora.gguf $(INKLING2_TINY_CTX4K) \
                     $(INKLING2_WIDE_Q6K) $(INKLING2_E32)
# the tiny model's LoRA adapter (an explicit rule: it is not a --dense variant)
test-inkling2-tiny-lora.gguf: tests/inkling2_tiny.py
	$(PYTHON) tests/inkling2_tiny.py $@ --lora
# R4.48.71: on a Metal build the suite compiles without fast math (Apple clang rejects its NaN and infinity constants
# under fast math, -Wnan-infinity-disabled); a CUDA build's flags are unchanged
TEST_INKLING2_CUDA_CFLAGS = $(if $(filter -DRUNNER_GPU_METAL,$(GPU_BACKEND_DEF)),$(filter-out -ffast-math,$(CFLAGS)) -fno-fast-math -ffp-contract=off,$(CFLAGS))
$(TEST_INKLING2_CUDA): $(TEST_INKLING2_CUDA_SRC) $(HDR)
	$(CC) $(TEST_INKLING2_CUDA_CFLAGS) -I src $(TEST_INKLING2_CUDA_SRC) -o $@ $(LDFLAGS)
.PHONY: test-inkling2-cuda
test-inkling2-cuda: $(TEST_INKLING2_CUDA) $(INKLING2_TINY_CUDA)
	@awk '{printf "memory.current %.2f GiB\n", $$1 / 1073741824}' /sys/fs/cgroup/memory.current 2>/dev/null || true
ifeq ($(GPU_BACKEND_DEF),-DRUNNER_GPU_CUDA)
	flock $${RUNNER_GPU_LOCK:-/tmp/runner-gpu.lock} ./$(TEST_INKLING2_CUDA) $(INKLING2_TINY_CUDA)
else
	@echo "inkling2 cuda: SKIP (CUDA-only backend)"
endif
# The shared harness tests the Metal handle, float32 contraction, and
# prefill/decode parity for the formats exercised by the tiny Inkling files.
.PHONY: test-inkling2-metal
test-inkling2-metal: $(TEST_GPU_ID) $(TEST_INKLING2_CUDA) $(INKLING2_TINY_CUDA)
ifeq ($(GPU_BACKEND_DEF),-DRUNNER_GPU_METAL)
	./$(TEST_INKLING2_CUDA) $(INKLING2_TINY_CUDA)
	@set -e; for f in test-inkling2-tiny-q8_0.gguf test-inkling2-wide-q6k.gguf; do \
	  result=$$($(GPU_ID_TIGHT) ./$(TEST_GPU_ID) $$f 99 32 2>&1) || { printf '%s\n' "$$result"; exit 1; }; \
	  printf '%s\n' "$$result" | grep -q 'gpu-identity: ok (mean' || { printf '%s\n' "$$result"; exit 1; }; \
	  echo "$$f: $$(printf '%s\n' "$$result" | tail -1)"; \
	done
else
	@echo "inkling2 metal: SKIP (Metal-only backend)"
endif
# R4.48.9: a BENCH, not a test (not in make test): the device attention core at a decode step on Inkling 2 Mini's
# attention shape, the production pair against the TEST-ONLY reference kernel (tests/bench_inkling2_cuda_core.c)
BENCH_INKLING2_CUDA_CORE_SRC = tests/bench_inkling2_cuda_core.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                               $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(BENCH_INKLING2_CUDA_CORE): $(BENCH_INKLING2_CUDA_CORE_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(BENCH_INKLING2_CUDA_CORE_SRC) -o $@ $(LDFLAGS)
.PHONY: bench-inkling2-cuda-core
bench-inkling2-cuda-core: $(BENCH_INKLING2_CUDA_CORE)
ifeq ($(GPU_BACKEND_DEF),-DRUNNER_GPU_CUDA)
	flock $${RUNNER_GPU_LOCK:-/tmp/runner-gpu.lock} ./$(BENCH_INKLING2_CUDA_CORE)
else
	@echo "inkling2 cuda core bench: SKIP (CUDA-only backend)"
endif

TEST_MODEL_LOAD_FAILURE_SRC = tests/test_model_load_failure.c $(OBJDIR)/gguf.o \
                              $(OBJDIR)/compat.o $(QUANTS_OBJ) $(OBJDIR)/model.o $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) \
                              $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_MODEL_LOAD_FAILURE): $(TEST_MODEL_LOAD_FAILURE_SRC) $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_MODEL_LOAD_FAILURE_SRC) -o $@ $(LDFLAGS)

# Every allocation of a model load failed in turn (tests/test_model_load_oom.c):
# model.c is compiled into the test with its allocators substituted, so it
# links every other engine object model.o would, and not model.o itself.
TEST_MODEL_LOAD_OOM_SRC = $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) tests/test_model_load_oom.c $(OBJDIR)/gguf.o \
                          $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                          $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_MODEL_LOAD_OOM): $(TEST_MODEL_LOAD_OOM_SRC) src/model.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_MODEL_LOAD_OOM_SRC) -o $@ $(LDFLAGS)

TEST_MV_SCRATCH_SRC = $(TEST_MODEL_LOAD_OOM_SRC:tests/test_model_load_oom.c=tests/test_mv_scratch.c)
$(TEST_MV_SCRATCH): $(TEST_MV_SCRATCH_SRC) src/model.c $(HDR)
	$(CC) $(CFLAGS) $(MV_TEST_FLAGS) -I src $(TEST_MV_SCRATCH_SRC) -o $@ $(LDFLAGS)

# The host MoE bridge (--cpu-moe on CUDA) against the CPU forward's FFN
# (tests/test_moe_host_bridge.c), built the same way: model.c compiled in.
TEST_MOE_HOST_BRIDGE_SRC = $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) tests/test_moe_host_bridge.c $(OBJDIR)/gguf.o \
                           $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                           $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_MOE_HOST_BRIDGE): $(TEST_MOE_HOST_BRIDGE_SRC) src/model.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_MOE_HOST_BRIDGE_SRC) -o $@ $(LDFLAGS)

# The adapter delta (lora_apply's blocked chains) against the serial loop it
# replaced (tests/test_lora_chains.c), model.c compiled in the same way, with
# -fno-associative-math: the test checks the source's fmaf chains, and gcc's
# -ffast-math may reassociate an fmaf chain into a vector reduction (it did
# at -march=native on a Zen 5, each loop its own way; the release ISAs and
# clang keep the chains). See the test's header.
TEST_LORA_CHAINS_SRC = $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) tests/test_lora_chains.c $(OBJDIR)/gguf.o \
                       $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                       $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_LORA_CHAINS): $(TEST_LORA_CHAINS_SRC) src/model.c $(HDR)
	$(CC) $(CFLAGS) -fno-associative-math -I src $(TEST_LORA_CHAINS_SRC) -o $@ $(LDFLAGS)

# The trainer's transposed product (matvec_t's tiles) against its per-element
# contract on every weight type (tests/test_mvt_chains.c), model.c compiled in.
TEST_MVT_CHAINS_SRC = $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) tests/test_mvt_chains.c $(OBJDIR)/gguf.o \
                      $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                      $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_MVT_CHAINS): $(TEST_MVT_CHAINS_SRC) src/model.c $(HDR)
	$(CC) $(CFLAGS) -I src $(TEST_MVT_CHAINS_SRC) -o $@ $(LDFLAGS)

# The CPU trainer's Gated DeltaNet recurrence (the recompute and the sweep
# through time) against a double-precision reference (tests/dn_ref.h, the
# device's reference too), model.c compiled in (tests/test_dn_recurrence.c).
TEST_DN_RECURRENCE_SRC = $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) tests/test_dn_recurrence.c $(OBJDIR)/gguf.o \
                         $(OBJDIR)/compat.o $(QUANTS_OBJ) \
                         $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_DN_RECURRENCE): $(TEST_DN_RECURRENCE_SRC) src/model.c $(HDR) tests/dn_ref.h
	$(CC) $(CFLAGS) -I src $(TEST_DN_RECURRENCE_SRC) -o $@ $(LDFLAGS)

# The CPU trainer's attention backward against a double-precision reference
# (tests/attn_ref.h, the device's reference too), model.c compiled in.
TEST_ATTN_BW_SRC = $(INKLING2_OBJS) $(QSA_SCORE_OBJ) $(PMATH_OBJ) tests/test_attn_bw.c $(OBJDIR)/gguf.o $(OBJDIR)/compat.o \
                   $(QUANTS_OBJ) $(OBJDIR)/vramreg.o $(GPU_OBJ)
$(TEST_ATTN_BW): $(TEST_ATTN_BW_SRC) src/model.c $(HDR) tests/attn_ref.h
	$(CC) $(CFLAGS) -I src $(TEST_ATTN_BW_SRC) -o $@ $(LDFLAGS)

# The CPU-only backend stub must be able to STAND IN for a real backend --
# that is the entire claim in its own header comment ("CUDA (cuda.c) and Metal
# (metal.m) implement this same interface"). It could not: gpu_max_working_set,
# gpu_tc_force and gpu_moe_eager_force are declared in gpu.h and were missing
# from it, so a link with this file in place of $(GPU_SRC) failed outright.
#
# Nothing in the Makefile builds src/gpu_none.c -- every platform branch picks
# cuda.c or metal.m -- which is exactly how it rotted, so the gate has to be
# the link itself. -O0 because what is under test is the interface, not the
# code generation, and this is the one build in the tree nobody else pays for.
# Compile the Inkling model with the stub flags too. Its Metal object
# references device-only KV verification routines.
CPU_STUB_SRC = $(filter-out $(GPU_SRC) $(OBJDIR)/inkling2_model.o,$(SRC)) src/inkling2_model.c src/gpu_none.c
test-gpu-stub: $(CPU_STUB_SRC) $(HDR)
	$(CC) -O0 -std=gnu11 -Wall -Wextra -Wno-unused-parameter -I src \
	    $(CPU_STUB_SRC) -o runner-gpu-stub $(LDFLAGS)
	@./runner-gpu-stub --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); assert d.get('gpu') is None, d.get('gpu'); print('cpu-only backend stub ok (links a runner, and --caps reports no GPU)')"

test.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py test.gguf

test-fit-mtp.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --mtp-layers 1 test-fit-mtp.gguf

test-fit-qwen4mtp.gguf: scripts/make-test-qwen4exp.py $(GGUF_FIXTURE_LIB)
	QWEN4EXP_TEST_FUSED=1 QWEN4EXP_TEST_TOPK=8 QWEN4EXP_TEST_MTP=1 $(PYTHON) scripts/make-test-qwen4exp.py test-fit-qwen4mtp.gguf

test-fit-qwen4mtp-paged.gguf: scripts/make-test-qwen4exp.py $(GGUF_FIXTURE_LIB)
	QWEN4EXP_TEST_FUSED=1 QWEN4EXP_TEST_TOPK=8 QWEN4EXP_TEST_MTP=1 QWEN4EXP_TEST_HEAD_DIM=64 QWEN4EXP_TEST_CTX=1048576 $(PYTHON) scripts/make-test-qwen4exp.py $@

# R6.161.9: the gemma4 heterogeneous fixture tests/test_hostile_geometry.py names, as a file target (a Metal gate
# writes it inline too, and no other target did on Linux or Windows)
test-g4h.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --gemma4-hetero test-g4h.gguf

# R6.161.9: one fixture of each model family only a gate had written inline, as a file target, so that
# tests/test_fit_matches_load.py declares it and test-python builds it: MLA (deepseek2), an attention-split head
# width, the Mamba-2 hybrids (Granite, Nemotron-H and Nemotron-H MoE; each script writes its .missing-ssm_d copy
# beside it) and Spark 2.5. The gates that wrote them inline depend on these targets now; each keeps one generator
# line.
test-deepseek2.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --arch deepseek2 test-deepseek2.gguf > /dev/null
# gemma-4's dual-branch FFN (make-test-moe.py writes test-moe-train.gemma4-moe{,-hetero}.gguf beside moe4-train), the
# adapters at alpha 2 (at 8 the doubled expert weights curve a coordinate's finite difference past 0.5% at eps 1e-2)
test-lora-g4moe.full.gguf: test-moe-train.moe4-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_ALPHA=2 $(PYTHON) scripts/make-test-lora.py test-moe-train.gemma4-moe.gguf test-lora-g4moe > /dev/null
test-lora-g4moeh.full.gguf: test-moe-train.moe4-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_ALPHA=2 $(PYTHON) scripts/make-test-lora.py test-moe-train.gemma4-moe-hetero.gguf test-lora-g4moeh > /dev/null
# gemma-4 with removed sublayers (--remove-sublayer): the last block's attention, its FFN, one of each across the
# blocks, the first block's attention, and both of one block
test-g4rm-attn1.gguf: runner test-gemma4.gguf
	./$(RUNNER_EXE) --gpu off -m test-gemma4.gguf --quantize $@ --remove-sublayer attn:1 > /dev/null 2>&1
test-lora-g4rm-attn1.full.gguf: test-g4rm-attn1.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-g4rm-attn1.gguf test-lora-g4rm-attn1 > /dev/null
test-g4rm-mlp1.gguf: runner test-gemma4.gguf
	./$(RUNNER_EXE) --gpu off -m test-gemma4.gguf --quantize $@ --remove-sublayer mlp:1 > /dev/null 2>&1
test-lora-g4rm-mlp1.full.gguf: test-g4rm-mlp1.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-g4rm-mlp1.gguf test-lora-g4rm-mlp1 > /dev/null
test-g4rm-attn1mlp0.gguf: runner test-gemma4.gguf
	./$(RUNNER_EXE) --gpu off -m test-gemma4.gguf --quantize $@ --remove-sublayer attn:1,mlp:0 > /dev/null 2>&1
test-lora-g4rm-attn1mlp0.full.gguf: test-g4rm-attn1mlp0.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-g4rm-attn1mlp0.gguf test-lora-g4rm-attn1mlp0 > /dev/null
test-g4rm-attn0.gguf: runner test-gemma4.gguf
	./$(RUNNER_EXE) --gpu off -m test-gemma4.gguf --quantize $@ --remove-sublayer attn:0 > /dev/null 2>&1
test-lora-g4rm-attn0.full.gguf: test-g4rm-attn0.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-g4rm-attn0.gguf test-lora-g4rm-attn0 > /dev/null
test-g4rm-both1.gguf: runner test-gemma4.gguf
	./$(RUNNER_EXE) --gpu off -m test-gemma4.gguf --quantize $@ --remove-sublayer attn:1,mlp:1 > /dev/null 2>&1
test-lora-g4rm-both1.full.gguf: test-g4rm-both1.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-g4rm-both1.gguf test-lora-g4rm-both1 > /dev/null
test-flint-train.gguf: scripts/make-test-flint.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-flint.py test-flint-train.gguf > /dev/null
# afmoe (Arcee Trinity) with a 16-expert top-4 router (the finite differences' cost; tests/test_afmoe.py runs 128 top 8)
test-afmoe-train.gguf: scripts/make-test-afmoe.py $(GGUF_FIXTURE_LIB)
	AFMOE_TEST_EXPERTS=16 AFMOE_TEST_USED=4 $(PYTHON) scripts/make-test-afmoe.py test-afmoe-train.gguf > /dev/null
test-lora-afmoe.full.gguf: test-afmoe-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-afmoe-train.gguf test-lora-afmoe > /dev/null
test-flint-train-sb.gguf: scripts/make-test-flint.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-flint.py test-flint-train-sb.gguf --sel-bias > /dev/null
test-flint-train-w82sb.gguf: scripts/make-test-flint.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-flint.py test-flint-train-w82sb.gguf --wide --experts 8:2 --sel-bias > /dev/null
test-lora-flint.full.gguf: test-flint-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-flint-train.gguf test-lora-flint > /dev/null
test-lora-flint-a4.full.gguf: test-flint-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_ALPHA=4 $(PYTHON) scripts/make-test-lora.py test-flint-train.gguf test-lora-flint-a4 > /dev/null
test-lora-flint-sb.full.gguf: test-flint-train-sb.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-flint-train-sb.gguf test-lora-flint-sb > /dev/null
test-lora-flint-w82sb.full.gguf: test-flint-train-w82sb.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-flint-train-w82sb.gguf test-lora-flint-w82sb > /dev/null
# granitehybrid's Mamba-2 blocks (make-test-hybrid.py, HYBRID_TEST_AMP 0.9 so an adapter moves the loss past the
# finite difference's float noise): states 8, 40, 72 and 128 with 1, 2, 4 and 1 groups (rope at 72), the dense
# FFN, and the sparse experts with the shared one
test-m2t-s8g1.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	HYBRID_TEST_AMP=0.9 HYBRID_TEST_STATE=8 HYBRID_TEST_GROUPS=1 $(PYTHON) scripts/make-test-hybrid.py test-m2t-s8g1 --dense > /dev/null
test-lora-m2t-s8g1.full.gguf: test-m2t-s8g1.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=mamba2 $(PYTHON) scripts/make-test-lora.py test-m2t-s8g1.gguf test-lora-m2t-s8g1 > /dev/null
test-m2t-s40g2.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	HYBRID_TEST_AMP=0.9 HYBRID_TEST_STATE=40 HYBRID_TEST_GROUPS=2 $(PYTHON) scripts/make-test-hybrid.py test-m2t-s40g2 --dense > /dev/null
test-lora-m2t-s40g2.full.gguf: test-m2t-s40g2.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=mamba2 $(PYTHON) scripts/make-test-lora.py test-m2t-s40g2.gguf test-lora-m2t-s40g2 > /dev/null
test-m2t-s72g4.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	HYBRID_TEST_AMP=0.9 HYBRID_TEST_STATE=72 HYBRID_TEST_GROUPS=4 $(PYTHON) scripts/make-test-hybrid.py test-m2t-s72g4 --dense --rope > /dev/null
test-lora-m2t-s72g4.full.gguf: test-m2t-s72g4.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=mamba2 $(PYTHON) scripts/make-test-lora.py test-m2t-s72g4.gguf test-lora-m2t-s72g4 > /dev/null
test-m2t-s128g1.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	HYBRID_TEST_AMP=0.9 HYBRID_TEST_STATE=128 HYBRID_TEST_GROUPS=1 $(PYTHON) scripts/make-test-hybrid.py test-m2t-s128g1 --dense > /dev/null
test-lora-m2t-s128g1.full.gguf: test-m2t-s128g1.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=mamba2 $(PYTHON) scripts/make-test-lora.py test-m2t-s128g1.gguf test-lora-m2t-s128g1 > /dev/null
test-m2t-sparse.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	HYBRID_TEST_AMP=0.9 HYBRID_TEST_EXTRA_SSM=1 $(PYTHON) scripts/make-test-hybrid.py test-m2t-sparse > /dev/null
test-lora-m2t-sparse.full.gguf: test-m2t-sparse.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=mamba2 $(PYTHON) scripts/make-test-lora.py test-m2t-sparse.gguf test-lora-m2t-sparse > /dev/null
# dense Nemotron-H (make-test-nemotron.py: SSM, MLP, attention, SSM blocks, each one sublayer; NEMOTRON_TEST_AMP
# 0.9): states 8, 40, 72 and 128 with 2, 1, 4 and 2 groups. Alpha 4: at alpha 8 the 72-state file's curvature puts
# one ssm_in coordinate's central difference 3.6% off at the gate's step (0.9% at half the step, as a second-order
# error falls), past the strict bound
# k2-horizon (make-test-model.py --k2-horizon G: the embedding's slices scaled 1x, 8x, 64x, 512x, so a full-width norm
# adjoint misses): 1, 2 and 4 hidden-norm groups, the default adapter on both layers' projections
test-k2h-g1.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --k2-horizon 1 test-k2h-g1.gguf > /dev/null
test-lora-k2h-g1.full.gguf: test-k2h-g1.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-k2h-g1.gguf test-lora-k2h-g1 > /dev/null
test-k2h-g2.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --k2-horizon 2 test-k2h-g2.gguf > /dev/null
test-lora-k2h-g2.full.gguf: test-k2h-g2.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-k2h-g2.gguf test-lora-k2h-g2 > /dev/null
test-k2h-g4.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --k2-horizon 4 test-k2h-g4.gguf > /dev/null
test-lora-k2h-g4.full.gguf: test-k2h-g4.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-k2h-g4.gguf test-lora-k2h-g4 > /dev/null
# qwen35moe under training (MiniCPM-V 4.7, Qwen3.5-35B-A3B): the toy, and 256 wide with 256-wide routed and shared
# experts
test-ornith-moe-train.gguf: scripts/make-test-ornith.py $(GGUF_FIXTURE_LIB)
	ORNITH_TEST_MOE=1 $(PYTHON) scripts/make-test-ornith.py test-ornith-moe-train.gguf > /dev/null
test-lora-ornith-moe.full.gguf: test-ornith-moe-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-ornith-moe-train.gguf test-lora-ornith-moe > /dev/null
test-ornith-moe-wide-train.gguf: scripts/make-test-ornith.py $(GGUF_FIXTURE_LIB)
	ORNITH_TEST_MOE=1 ORNITH_TEST_STATE=64 ORNITH_TEST_FF=256 ORNITH_TEST_FFE=256 $(PYTHON) scripts/make-test-ornith.py test-ornith-moe-wide-train.gguf > /dev/null
test-lora-ornith-moe-wide.full.gguf: test-ornith-moe-wide-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-ornith-moe-wide-train.gguf test-lora-ornith-moe-wide > /dev/null
# Ministral 3 3B's shape under training: 16 query heads on 4 KV heads of 64 (the query wider than the model), YaRN and
# the attention temperature live from position 8
test-ministral3-train.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py test-ministral3-train.gguf --arch mistral3 --mistral3-rope 0.1,8,16,1 --n-embd 768 --heads 16:4 --head-dim 64 --n-ff 2304 --layers 4 > /dev/null
test-lora-ministral3.full.gguf: test-ministral3-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-ministral3-train.gguf test-lora-ministral3 > /dev/null
# the MiMo-V2.6-Distill / Qwen3.5-9B shape at fixture scale under training: 256 wide, 16 of each 64-wide attention
# head rotated with MRoPE sections [3, 3, 2, 0] (ORNITH_TEST_ROPE)
test-ornith-mimo-train.gguf: scripts/make-test-ornith.py $(GGUF_FIXTURE_LIB)
	ORNITH_TEST_STATE=64 ORNITH_TEST_FF=256 ORNITH_TEST_ROPE=16 $(PYTHON) scripts/make-test-ornith.py test-ornith-mimo-train.gguf > /dev/null
test-lora-ornith-mimo.full.gguf: test-ornith-mimo-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-ornith-mimo-train.gguf test-lora-ornith-mimo > /dev/null
# Mellum under training: F32, the Q5_0 / Q8_0 down banks on alternate layers, and every expert bank Q5_0 (one
# script run writes all three)
test-mellum-train.gguf: scripts/make-test-mellum.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-mellum.py test-mellum-train > /dev/null
test-mellum-train-mixed.gguf test-mellum-train-q5_0.gguf: test-mellum-train.gguf
test-lora-mellum-train.full.gguf: test-mellum-train.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-mellum-train.gguf test-lora-mellum-train > /dev/null
test-lora-mellum-train-mixed.full.gguf: test-mellum-train-mixed.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-mellum-train-mixed.gguf test-lora-mellum-train-mixed > /dev/null
test-lora-mellum-train-q5_0.full.gguf: test-mellum-train-q5_0.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-mellum-train-q5_0.gguf test-lora-mellum-train-q5_0 > /dev/null
# lfm2's short-convolution blocks under training, dense and lfm2moe, at kernel lengths 2, 3 and 8
test-lfm2t-d2.gguf: scripts/make-test-lfm2.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lfm2.py test-lfm2t-d2.gguf --l-cache 2 > /dev/null
test-lora-lfm2t-d2.full.gguf: test-lfm2t-d2.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-lfm2t-d2.gguf test-lora-lfm2t-d2 > /dev/null
test-lfm2t-d3.gguf: scripts/make-test-lfm2.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lfm2.py test-lfm2t-d3.gguf --l-cache 3 > /dev/null
test-lora-lfm2t-d3.full.gguf: test-lfm2t-d3.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-lfm2t-d3.gguf test-lora-lfm2t-d3 > /dev/null
test-lfm2t-d8.gguf: scripts/make-test-lfm2.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lfm2.py test-lfm2t-d8.gguf --l-cache 8 > /dev/null
test-lora-lfm2t-d8.full.gguf: test-lfm2t-d8.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-lfm2t-d8.gguf test-lora-lfm2t-d8 > /dev/null
test-lfm2t-m2.gguf: scripts/make-test-lfm2.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lfm2.py test-lfm2t-m2.gguf --moe --l-cache 2 > /dev/null
test-lora-lfm2t-m2.full.gguf: test-lfm2t-m2.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-lfm2t-m2.gguf test-lora-lfm2t-m2 > /dev/null
test-lfm2t-m3.gguf: scripts/make-test-lfm2.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lfm2.py test-lfm2t-m3.gguf --moe --l-cache 3 > /dev/null
test-lora-lfm2t-m3.full.gguf: test-lfm2t-m3.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-lfm2t-m3.gguf test-lora-lfm2t-m3 > /dev/null
test-lfm2t-m8.gguf: scripts/make-test-lfm2.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lfm2.py test-lfm2t-m8.gguf --moe --l-cache 8 > /dev/null
test-lora-lfm2t-m8.full.gguf: test-lfm2t-m8.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-lfm2t-m8.gguf test-lora-lfm2t-m8 > /dev/null
test-nht-s8g2.gguf: scripts/make-test-nemotron.py $(GGUF_FIXTURE_LIB)
	NEMOTRON_TEST_AMP=0.9 NEMOTRON_TEST_STATE=8 NEMOTRON_TEST_GROUPS=2 $(PYTHON) scripts/make-test-nemotron.py test-nht-s8g2 > /dev/null
test-lora-nht-s8g2.full.gguf: test-nht-s8g2.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=mamba2 LORA_ALPHA=4 $(PYTHON) scripts/make-test-lora.py test-nht-s8g2.gguf test-lora-nht-s8g2 > /dev/null
test-nht-s40g1.gguf: scripts/make-test-nemotron.py $(GGUF_FIXTURE_LIB)
	NEMOTRON_TEST_AMP=0.9 NEMOTRON_TEST_STATE=40 NEMOTRON_TEST_GROUPS=1 $(PYTHON) scripts/make-test-nemotron.py test-nht-s40g1 > /dev/null
test-lora-nht-s40g1.full.gguf: test-nht-s40g1.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=mamba2 LORA_ALPHA=4 $(PYTHON) scripts/make-test-lora.py test-nht-s40g1.gguf test-lora-nht-s40g1 > /dev/null
test-nht-s72g4.gguf: scripts/make-test-nemotron.py $(GGUF_FIXTURE_LIB)
	NEMOTRON_TEST_AMP=0.9 NEMOTRON_TEST_STATE=72 NEMOTRON_TEST_GROUPS=4 $(PYTHON) scripts/make-test-nemotron.py test-nht-s72g4 > /dev/null
test-lora-nht-s72g4.full.gguf: test-nht-s72g4.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=mamba2 LORA_ALPHA=4 $(PYTHON) scripts/make-test-lora.py test-nht-s72g4.gguf test-lora-nht-s72g4 > /dev/null
test-nht-s128g2.gguf: scripts/make-test-nemotron.py $(GGUF_FIXTURE_LIB)
	NEMOTRON_TEST_AMP=0.9 NEMOTRON_TEST_STATE=128 NEMOTRON_TEST_GROUPS=2 $(PYTHON) scripts/make-test-nemotron.py test-nht-s128g2 > /dev/null
test-lora-nht-s128g2.full.gguf: test-nht-s128g2.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=mamba2 LORA_ALPHA=4 $(PYTHON) scripts/make-test-lora.py test-nht-s128g2.gguf test-lora-nht-s128g2 > /dev/null
# nemotron_h_moe (make-test-hybrid.py, HYBRID_TEST_AMP 0.9): SSM, attention, MoE (gate-less squared-ReLU routed and
# shared experts), SSM at 2 groups; the same with LatentMoE; Bolt's per-layer widths with the latent pair; and 6 of 128
# experts under the sigmoid router with its weight scale and a selection bias on the last expert
test-nhm-moe.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	HYBRID_TEST_AMP=0.9 HYBRID_TEST_EXTRA_SSM=1 HYBRID_TEST_GROUPS=2 $(PYTHON) scripts/make-test-hybrid.py test-nhm-moe --arch nemotron_h_moe > /dev/null
test-lora-nhm-moe.full.gguf: test-nhm-moe.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=mamba2 LORA_ALPHA=4 $(PYTHON) scripts/make-test-lora.py test-nhm-moe.gguf test-lora-nhm-moe > /dev/null
test-nhm-lat.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	HYBRID_TEST_AMP=0.9 HYBRID_TEST_EXTRA_SSM=1 HYBRID_TEST_GROUPS=2 $(PYTHON) scripts/make-test-hybrid.py test-nhm-lat --arch nemotron_h_moe --latent 16 > /dev/null
test-lora-nhm-lat.full.gguf: test-nhm-lat.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=mamba2 LORA_ALPHA=4 $(PYTHON) scripts/make-test-lora.py test-nhm-lat.gguf test-lora-nhm-lat > /dev/null
test-nhm-het.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	HYBRID_TEST_AMP=0.9 $(PYTHON) scripts/make-test-hybrid.py test-nhm-het --arch nemotron_h_moe --hetero --latent 16 > /dev/null
test-lora-nhm-het.full.gguf: test-nhm-het.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=mamba2 LORA_ALPHA=4 $(PYTHON) scripts/make-test-lora.py test-nhm-het.gguf test-lora-nhm-het > /dev/null
test-nhm-r128.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	HYBRID_TEST_AMP=0.9 HYBRID_TEST_EXTRA_SSM=1 HYBRID_TEST_GROUPS=2 HYBRID_TEST_EXPERTS=128,6 HYBRID_TEST_GATING=2 HYBRID_TEST_WSCALE=5 HYBRID_TEST_SELB=last $(PYTHON) scripts/make-test-hybrid.py test-nhm-r128 --arch nemotron_h_moe > /dev/null
test-lora-nhm-r128.full.gguf: test-nhm-r128.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=mamba2 LORA_ALPHA=4 $(PYTHON) scripts/make-test-lora.py test-nhm-r128.gguf test-lora-nhm-r128 > /dev/null
test-ds2moe.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --arch deepseek2 --ds2-moe test-ds2moe.gguf > /dev/null
test-lora-ds2.full.gguf: test-deepseek2.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-deepseek2.gguf test-lora-ds2 > /dev/null
test-lora-ds2moe.full.gguf: test-ds2moe.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lora.py test-ds2moe.gguf test-lora-ds2moe > /dev/null
test-lora-ds2moe-a4.full.gguf: test-ds2moe.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_ALPHA=4 $(PYTHON) scripts/make-test-lora.py test-ds2moe.gguf test-lora-ds2moe-a4 > /dev/null
attn-split-hd32.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --head-dim 32 attn-split-hd32.gguf > /dev/null
test-spec-cpu-granite.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-hybrid.py test-spec-cpu-granite > /dev/null
test-spec-cpu-nemotron.gguf: scripts/make-test-nemotron.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-nemotron.py test-spec-cpu-nemotron > /dev/null
test-bridge-nemo.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-hybrid.py test-bridge-nemo --arch nemotron_h_moe > /dev/null
test-spark.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --spark2-5 test-spark.gguf > /dev/null

# R6.161.10: the remaining inline gate fixtures promoted to file targets so
# tests/test_fit_matches_load.py declares every model fixture built by the
# gates and test-python builds the exact same set in a fresh tree:
# attn-split variants, test-load-oom-*, test-deepseek2-wide, SSM-hybrid
# variants, test-spark-swa, test-apertus-batch, test-noisy-norms, test-fp16ovf.
attn-split-hd64.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --head-dim 64 attn-split-hd64.gguf > /dev/null
attn-split-hd48.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --head-dim 48 attn-split-hd48.gguf > /dev/null
attn-split-swa.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --swa 32,2 attn-split-swa.gguf > /dev/null
attn-split-g4h.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --gemma4-hetero attn-split-g4h.gguf > /dev/null
MOE_FIXTURE_VARIANTS = afmoe-plain dense gemma4-moe-hetero gemma4-moe ggroup gnonorm gprobsb \
                       gptoss-mxfp4 gptoss-top1 gptoss-yarn gscale gsigmoid gsmw gsqrtsp \
                       moe1 moe2 moe3 moe4-train-nonorm moe4-train moe4 pruneprobe-bias \
                       pruneprobe rsigmoid rsmw rsoft rsoftnn rsqrtsp shexp shexpg
ATTN_SPLIT_MOE_SIBLINGS = $(addprefix attn-split-moe.,$(addsuffix .gguf,$(filter-out gptoss-top1,$(MOE_FIXTURE_VARIANTS))))
TEST_LOAD_OOM_MOE_SIBLINGS = $(addprefix test-load-oom-moe.,$(addsuffix .gguf,$(filter-out moe4,$(MOE_FIXTURE_VARIANTS))))
attn-split-moe.gptoss-top1.gguf: scripts/make-test-moe.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-moe.py attn-split-moe > /dev/null
$(ATTN_SPLIT_MOE_SIBLINGS): attn-split-moe.gptoss-top1.gguf
	@if [ ! -f "$@" ] || [ "$@" -ot scripts/make-test-moe.py ] || [ "$@" -ot $(GGUF_FIXTURE_LIB) ]; then \
		$(PYTHON) scripts/make-test-moe.py attn-split-moe > /dev/null; \
	fi
test-noisy-norms.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --noisy-norms --qk-norm test-noisy-norms.gguf > /dev/null
test-deepseek2-wide.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --arch deepseek2 --mla-wide test-deepseek2-wide.gguf > /dev/null
test-spark-swa.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --spark2-5 --spark-all-swa test-spark-swa.gguf > /dev/null
test-load-oom-g4h.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --gemma4-hetero test-load-oom-g4h.gguf > /dev/null
test-load-oom-mtp.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --mtp-layers 1 test-load-oom-mtp.gguf > /dev/null
test-load-oom-ffw.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --ffn-widths 128,96 test-load-oom-ffw.gguf > /dev/null
test-load-oom-moe.moe4.gguf: scripts/make-test-moe.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-moe.py test-load-oom-moe > /dev/null
$(TEST_LOAD_OOM_MOE_SIBLINGS): test-load-oom-moe.moe4.gguf
	@if [ ! -f "$@" ] || [ "$@" -ot scripts/make-test-moe.py ] || [ "$@" -ot $(GGUF_FIXTURE_LIB) ]; then \
		$(PYTHON) scripts/make-test-moe.py test-load-oom-moe > /dev/null; \
	fi
test-load-oom-hybrid.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-hybrid.py test-load-oom-hybrid > /dev/null
test-load-oom-nemotron.gguf: scripts/make-test-nemotron.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-nemotron.py test-load-oom-nemotron > /dev/null
test-load-oom-cut.gguf: test.gguf runner
	./$(RUNNER_EXE) -m test.gguf --quantize test-load-oom-cut.gguf --remove-sublayer attn:1 > /dev/null 2>&1
test-spec-cpu-granite-dense.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-hybrid.py test-spec-cpu-granite-dense --dense --rope > /dev/null
test-hybrid-batch.gguf: scripts/make-test-hybrid.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-hybrid.py test-hybrid-batch --dense --rope
test-apertus-batch.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --apertus REAL test-apertus-batch.gguf
test-fp16ovf.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --wide --quant q8_0 --act-fp16-overflow test-fp16ovf.gguf > /dev/null

# tiny qwen35 recurrent (SSM) fixture — 3 recurrent + 1 attention layer — for
# the recurrent-state cache-seam gate (make-test-model.py cannot emit an SSM arch)
test-ornith.gguf: scripts/make-test-ornith.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-ornith.py test-ornith.gguf

# tiny lfm2 short-convolution hybrids, dense and MoE, for the same
# recurrent-state gates (the convolution ring is lfm2's whole state)
test-lfm2.gguf: scripts/make-test-lfm2.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lfm2.py test-lfm2.gguf
test-lfm2-moe.gguf: scripts/make-test-lfm2.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-lfm2.py test-lfm2-moe.gguf --moe

# R8.16: full-coverage adapters on the qwen35 and clef fixtures (every
# DeltaNet projection, the fused Q/gate and K/V/output of the attention
# layer, every FFN) for the backward through the recurrence
test-lora-ornith.full.gguf: test-ornith.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=qwen35 $(PYTHON) scripts/make-test-lora.py test-ornith.gguf test-lora-ornith

test-clef.gguf: scripts/make-test-clef.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-clef.py test-clef.gguf

test-lora-clef.full.gguf: test-clef.gguf scripts/make-test-lora.py $(GGUF_FIXTURE_LIB)
	LORA_TARGETS=qwen35 $(PYTHON) scripts/make-test-lora.py test-clef.gguf test-lora-clef

# same geometry/vocab, different weights: a draft model that genuinely diverges
# from the target, so the speculative fold-rollback gate exercises rejection
test-ornith-draft.gguf: scripts/make-test-ornith.py $(GGUF_FIXTURE_LIB)
	ORNITH_TEST_SEED=0x2b992ddf $(PYTHON) scripts/make-test-ornith.py test-ornith-draft.gguf

# The same fixture with its matmul weights stored Q8_0. test.gguf is F32, and
# F32 is the ONE case where a backend's batched matvec is its own batch-1
# kernel's twin by construction — so a batch gate run only on test.gguf proves
# nothing about any model anyone ships. That is not hypothetical: the CUDA
# decode microbatch stopped being bit-identical on every quantized model on
# 2026-07-28 and `make test` stayed green for three weeks
# (docs/cuda-microbatch-identity-2026-08-18.md). This fixture is what makes the
# gate mean something.
test-q8.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --quant q8_0 test-q8.gguf

# Q4_K reaches Metal's default fast decode matvec (k_mvf_q4_K, the owner's
# 2026-10-23 promotion), whose microbatch columns must be the solo step's
# bits: the batch and spec identity gates run on it. 256-wide rows, so the
# K-quant superblocks tile, and a 2048-wide FFN, so ffn_down's input reaches
# the fast kernel's width floor (R3.28.1) while the 256-wide projections
# keep the identity kernel: both routes in one file. Written by the
# runner's own quantizer.
test-q4k.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB) runner
	$(PYTHON) scripts/make-test-model.py --wide --n-ff 2048 test-q4k-src.gguf > /dev/null
	./$(RUNNER_EXE) -m test-q4k-src.gguf --quantize test-q4k.gguf --quant q4_k > /dev/null
	rm -f test-q4k-src.gguf

# R6.54: test-q4k.gguf's shape in Q3_K, for test-prefill-bits. Its own name:
# test-cuda-q3k builds a --wide test-q3k.gguf inline for its alignment check.
test-q3k-prefill.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB) runner
	$(PYTHON) scripts/make-test-model.py --wide --n-ff 2048 test-q3k-prefill-src.gguf > /dev/null
	./$(RUNNER_EXE) -m test-q3k-prefill-src.gguf --quantize test-q3k-prefill.gguf --quant q3_k > /dev/null
	rm -f test-q3k-prefill-src.gguf

# R6.57: the codebook i-quants in test-q4k.gguf's shape, for test-prefill-bits.
# Their k_mv_*_b tiles sum in another order than the batch-1 GEMVs: before the
# route, 23 to 36 of 16,384 layer-0 K values differed from a batch-1 prefill.
PREFILL_IQ_FIXTURES = test-iq2xxs-prefill.gguf test-iq2xs-prefill.gguf test-iq2s-prefill.gguf \
                      test-iq3xxs-prefill.gguf test-iq3s-prefill.gguf
$(PREFILL_IQ_FIXTURES): test-%-prefill.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --wide --n-ff 2048 \
	    --quant $(patsubst iq2%,iq2_%,$(patsubst iq3%,iq3_%,$*)) $@ > /dev/null

# R6.57: MXFP4 for test-prefill-bits, in rows 2,048 values long. k_mv_mxfp4
# (batch 1) sums each 32-value block before its power-of-two scale (s += d * t)
# and the tile k_mv_mxfp4_b scales each term into one running sum, so the two
# agree bit for bit while each of a warp's 32 lanes holds one block: rows of
# up to 1,024 values. In test-q4k.gguf's 256-wide rows they read 0 before the
# route; in these, 27 or 28 K and 11 or 12 V values of 16,384 differ.
test-mxfp4-prefill.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB) runner
	$(PYTHON) scripts/make-test-model.py --wide --n-embd 2048 --head-dim 64 --n-ff 512 \
	    test-mxfp4-prefill-src.gguf > /dev/null
	./$(RUNNER_EXE) -m test-mxfp4-prefill-src.gguf --quantize test-mxfp4-prefill.gguf --quant mxfp4 > /dev/null
	rm -f test-mxfp4-prefill-src.gguf

# R6.58: the types with no 16-wide twin, for test-prefill-bits. Their tile
# kernels (k_mv_q5_0_b, _q5_1_b, _iq4_nl_b, _nvfp4_b) fold the block scale per
# term and sum in another order than the batch-1 kernels: before the route, 4
# to 37 layer-0 K values differed from a batch-1 prefill at every width. Q5_0
# has no quantizer target: it is q4_k's 32-block fallback on the default
# shape's 64-wide rows. NVFP4's tensors carry a per-tensor scale companion, so
# a chunk of 2 to 8 columns (batch 24's last 8) skips the small-batch branch.
test-q50-prefill.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB) runner
	$(PYTHON) scripts/make-test-model.py --n-ff 2048 test-q50-prefill-src.gguf > /dev/null
	./$(RUNNER_EXE) -m test-q50-prefill-src.gguf --quantize test-q50-prefill.gguf --quant q4_k > /dev/null
	rm -f test-q50-prefill-src.gguf
test-q51-prefill.gguf test-iq4nl-prefill.gguf: test-%-prefill.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB) runner
	$(PYTHON) scripts/make-test-model.py --wide --n-ff 2048 test-$*-prefill-src.gguf > /dev/null
	./$(RUNNER_EXE) -m test-$*-prefill-src.gguf --quantize $@ --quant $(if $(filter q51,$*),q5_1,iq4_nl) > /dev/null
	rm -f test-$*-prefill-src.gguf
test-nvfp4-prefill.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --wide --n-ff 2048 --quant nvfp4 $@ > /dev/null
# R6.62: qwen4exp with BF16 hyper-connection mixers, for test-prefill-bits' split-K
# check: at a 512-wide residual the mixers are 2,048 -> 16 and 2,048 -> 4 (the
# split-K shape), with a low rank of 512 also 2,048 -> 512, and at 256 they are
# 1,024 wide, outside it (the live control)
PREFILL_SPLITK_FIXTURES = test-q4e-splitk.gguf test-q4e-splitk-lr512.gguf test-q4e-splitk-1024.gguf
test-q4e-splitk.gguf: scripts/make-test-qwen4exp.py $(GGUF_FIXTURE_LIB)
	QWEN4EXP_TEST_EMBD=512 QWEN4EXP_TEST_HC_BF16=1 $(PYTHON) scripts/make-test-qwen4exp.py $@ > /dev/null
test-q4e-splitk-lr512.gguf: scripts/make-test-qwen4exp.py $(GGUF_FIXTURE_LIB)
	QWEN4EXP_TEST_EMBD=512 QWEN4EXP_TEST_HC_BF16=1 QWEN4EXP_TEST_HC_LOWRANK=512 \
	    $(PYTHON) scripts/make-test-qwen4exp.py $@ > /dev/null
test-q4e-splitk-1024.gguf: scripts/make-test-qwen4exp.py $(GGUF_FIXTURE_LIB)
	QWEN4EXP_TEST_EMBD=256 QWEN4EXP_TEST_HC_BF16=1 $(PYTHON) scripts/make-test-qwen4exp.py $@ > /dev/null

PREFILL_PERCOL_FIXTURES = test-q50-prefill.gguf test-q51-prefill.gguf test-iq4nl-prefill.gguf \
                          test-nvfp4-prefill.gguf

# Q6_K reaches the narrow-slice Q6_K decode matvec (k_mvg_q6_K, R3.28.3) at
# inputs of at least 1536: the same 256-wide rows and 2048-wide FFN as
# test-q4k.gguf, so ffn_down takes the new kernel and the projections keep
# k_mv2_q6_K. The batch and spec identity gates run on it.
test-q6k.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB) runner
	$(PYTHON) scripts/make-test-model.py --wide --n-ff 2048 test-q6k-src.gguf > /dev/null
	./$(RUNNER_EXE) -m test-q6k-src.gguf --quantize test-q6k.gguf --quant q6_k > /dev/null
	rm -f test-q6k-src.gguf

# Q5_K and Q4_0 at the same shapes, written by the runner's own quantizer:
# with test-q4k.gguf and test-q6k.gguf they give the device canonical-order
# matvecs (R12.1b) one fixture per type to match the host on.
test-q5k.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB) runner
	$(PYTHON) scripts/make-test-model.py --wide --n-ff 2048 test-q5k-src.gguf > /dev/null
	./$(RUNNER_EXE) -m test-q5k-src.gguf --quantize test-q5k.gguf --quant q5_k > /dev/null
	rm -f test-q5k-src.gguf
test-q40.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB) runner
	$(PYTHON) scripts/make-test-model.py --wide --n-ff 2048 test-q40-src.gguf > /dev/null
	./$(RUNNER_EXE) -m test-q40-src.gguf --quantize test-q40.gguf --quant q4_0 > /dev/null
	rm -f test-q40-src.gguf

# A 200-wide FFN, so ffn_down's rows are not a whole 32 (F32) or 16 (F16)
# stride: they reach the canonical kernels' scalar tail, which nvcc fused
# into an fma until the tails were spelled __fmul_rn/__fadd_rn (R12.1b).
# F16 comes from the generator: the runner's quantizer writes no type for a
# row that is not a whole 32-block.
test-oddff.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --n-ff 200 test-oddff.gguf > /dev/null
test-oddff-f16.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --n-ff 200 --quant f16 test-oddff-f16.gguf > /dev/null

# BF16 reaches its own CUDA decode-microbatch twins. The F32 and Q8_0 runs do
# not execute k_gemvb_bf16_x4/_x8, so neither can hold their identity contract.
test-bf16.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --quant bf16 test-bf16.gguf

# Ornith/Qwen3.5 CPU tracer: a committed generator builds a tiny hybrid model
# with three recurrent DeltaNet blocks and one full-attention block.
test-ornith-cpu: runner
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/ornith-cpu.xml tests/test_ornith_cpu.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/ornith-cpu.xml

test-apertus: runner
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/apertus.xml tests/test_apertus.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/apertus.xml

test-moe: runner
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/moe.xml tests/test_moe.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/moe.xml

# deepseek2 (R4.4.5): the CPU multi-head latent attention against a plain-Python
# forward of the publisher's math on a two-layer fixture, and the family's refusals
test-deepseek2: runner
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/deepseek2.xml tests/test_deepseek2.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/deepseek2.xml

# --prune-experts: stacked-layout MoE expert pruning in the quantize path.
test-prune-experts: runner
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/prune-experts.xml tests/test_prune_experts.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/prune-experts.xml

test-weight-io-bench:
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/weight-io-bench.xml tests/test_weight_io_bench.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/weight-io-bench.xml

$(TEST_METAL_SHADERS): tests/test_metal_shaders.m src/metal_library.h src/kernels_metal.h src/kernels_metal_ink2.h src/kernels_metal_nc.h src/kernels_metal_mpp.h
	$(CC) -std=gnu11 -Wall -Wextra -Wno-unused-parameter -I src \
	    tests/test_metal_shaders.m -o $@ -framework Metal -framework Foundation

# R6.123: the activation kernels' SiLU and sigmoid against a correctly rounded
# reference, on whatever Apple GPU runs it (tests/test_metal_act.m).
$(TEST_METAL_ACT): tests/test_metal_act.m src/kernels_metal.h
	$(CC) -std=gnu11 -Wall -Wextra -Wno-unused-parameter -I src \
	    tests/test_metal_act.m -o $@ -lm -framework Metal -framework Foundation

$(TEST_METAL_KVFP4): tests/test_metal_kvfp4.m src/kernels_metal.h $(QUANTS_OBJ) $(HDR)
	$(CC) -std=gnu11 -Wall -Wextra -Wno-unused-parameter -I src \
	    tests/test_metal_kvfp4.m $(QUANTS_OBJ) -o $@ -lm -lpthread \
	    -framework Metal -framework Foundation

$(TEST_METAL_KQUANTS): tests/test_metal_kquants.m src/kernels_metal.h $(QUANTS_OBJ) $(HDR)
	$(CC) -std=gnu11 -Wall -Wextra -Wno-unused-parameter -I src \
	    tests/test_metal_kquants.m $(QUANTS_OBJ) -o $@ -lm -lpthread \
	    -framework Metal -framework Foundation

# NemoChonk's software binary64 (kernels_nc.metal) against the host's: the host's reference is compiled without fast
# math and without contraction, so it is the plain IEEE result
$(TEST_METAL_SOFTF64): tests/test_metal_softf64.m src/metal_library.h src/kernels_metal.h src/kernels_metal_ink2.h \
                       src/kernels_metal_nc.h src/kernels_metal_mpp.h tests/test_stdout.h
	$(CC) -std=gnu11 -O2 -Wall -Wextra -Wno-unused-parameter $(filter -Werror,$(CFLAGS)) $(PMATH_STRICT_FLAGS) -I src \
	    tests/test_metal_softf64.m -o $@ -lm -framework Metal -framework Foundation

# The Qwen4 route's CPU-order DeltaNet heads where a float32 subnormal decides a bit (tests/test_metal_dn_subnormal.m):
# the host's reference is compiled without fast math and without contraction, so it is the plain IEEE result
$(TEST_METAL_DN_SUBNORMAL): tests/test_metal_dn_subnormal.m src/metal_library.h src/kernels_metal.h \
                            src/kernels_metal_ink2.h src/kernels_metal_nc.h src/kernels_metal_mpp.h tests/test_stdout.h
	$(CC) -std=gnu11 -O2 -Wall -Wextra -Wno-unused-parameter $(filter -Werror,$(CFLAGS)) $(PMATH_STRICT_FLAGS) -I src \
	    tests/test_metal_dn_subnormal.m -o $@ -lm -framework Metal -framework Foundation

# compat.c joins the link because the partial-offload residency guard in
# metal.m calls plat_ram_available_bytes(): deciding whether a split pays
# needs to know how much RAM the CPU tail would have to stream through.
$(TEST_METAL_OWNERSHIP): tests/test_metal_ownership.m src/metal.m src/compat.c $(HDR)
	$(CC) -std=gnu11 -Wall -Wextra -Wno-unused-parameter $(GPU_BACKEND_DEF) -I src \
	    tests/test_metal_ownership.m src/compat.c -o $@ $(LDFLAGS)

# Runs inside `make test` on macOS: a shader that does not compile makes every
# run fall back to the CPU silently, which no correctness gate can see.
test-metal-shader-gate:
ifeq ($(BUILD_OS),Darwin)
	@$(MAKE) --no-print-directory $(TEST_METAL_SHADERS) $(TEST_METAL_KQUANTS) $(TEST_METAL_KVFP4) $(TEST_METAL_ACT) \
	    $(TEST_METAL_SOFTF64) $(TEST_METAL_DN_SUBNORMAL) >/dev/null
	@./$(TEST_METAL_SHADERS)
	@./$(TEST_METAL_ACT)
	@./$(TEST_METAL_KQUANTS)
	@./$(TEST_METAL_KVFP4)
	@./$(TEST_METAL_SOFTF64)
	@./$(TEST_METAL_DN_SUBNORMAL)
else
	@echo "metal shader gate skipped: macOS-only backend"
endif

test-metal-fallback: runner test.gguf
ifeq ($(BUILD_OS),Darwin)
	$(MAKE) --no-print-directory $(TEST_METAL_OWNERSHIP)
	./$(TEST_METAL_OWNERSHIP)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		./$(RUNNER_EXE) -m test.gguf -p "hello" -n 8 --temp 0 --gpu off > metal-cpu.out 2>/dev/null; \
		env RUNNER_METAL_INJECT_FAILURE=once MallocScribble=1 MallocGuardEdges=1 \
		    env RUNNER_METAL_MM=0 RUNNER_METAL_ATTN_COOP=0 RUNNER_METAL_MV=0 RUNNER_METAL_MOE_MM=0 ./$(RUNNER_EXE) -m test.gguf -p "hello" -n 8 --temp 0 --gpu auto > metal-fallback.out 2> metal-fallback.err; \
		cmp -s metal-cpu.out metal-fallback.out || { echo "FAIL: metal fallback output differed from CPU"; cat metal-fallback.err; exit 1; }; \
		grep -q "falling back to CPU" metal-fallback.err || { echo "FAIL: missing falling back to CPU"; cat metal-fallback.err; exit 1; }; \
		grep -q "finished on the CPU (forward failed at runtime: command buffer failed)" metal-fallback.err || { echo "FAIL: gpu_lost_note missing runtime error detail"; cat metal-fallback.err; exit 1; }; \
		test $$(grep -c "^gpu: command buffer failed" metal-fallback.err) -eq 1 || { echo "FAIL: expected 1 command-buffer failure line, got $$(grep -c '^gpu: command buffer failed' metal-fallback.err)"; cat metal-fallback.err; exit 1; }; \
		env RUNNER_METAL_INIT_INJECT_FAILURE=after-kv MallocScribble=1 MallocGuardEdges=1 \
		    env RUNNER_METAL_MM=0 RUNNER_METAL_ATTN_COOP=0 RUNNER_METAL_MV=0 RUNNER_METAL_MOE_MM=0 ./$(RUNNER_EXE) -m test.gguf -p "hello" -n 8 --temp 0 --gpu auto > metal-init-fallback.out 2> metal-init-fallback.err; \
		cmp -s metal-cpu.out metal-init-fallback.out; \
		grep -q "Metal initialization failed" metal-init-fallback.err; \
		env RUNNER_METAL_INIT_INJECT_FAILURE=device ./$(RUNNER_EXE) -m test.gguf -p "hello" -n 8 --temp 0 --gpu auto > metal-init-fallback.out 2> metal-init-fallback.err; \
		cmp -s metal-cpu.out metal-init-fallback.out; \
		grep -q "no Metal device is available — using CPU" metal-init-fallback.err; \
		echo "metal fallback ownership ok"; \
	else \
		echo "metal fallback runtime smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal fallback tests skipped: macOS-only backend"
endif

# Byte-identity for the Metal paths that only just got new kernels or widening:
# q2_K/q3_K/iq4_xs tiled+matvec coverage, and f16/bf16 matvec widening.
#
# They are tested TOGETHER because a checkpoint exercising only one does not
# exist in the wild: every real "Q2_K" GGUF is a mix, and llama.cpp's mix pairs
# q2_K with q3_K (measured: tinyllama-1.1b Q2_K is 45 q2_K + 110 q3_K tensors).
# Shipping q2_K alone would have run exactly nothing. f16 and bf16 are included
# here because their widened decode kernels carry the broadest blast radius.
#
# Short AND long prompts, because they take different code paths: a batch of
# more than one token uses the tiled GEMM (k_mm_*) and decode uses the matvec
# (k_mv_*), so a short-prompt-only check leaves half of each format's kernels
# ungated. A long prompt also spans several K-tiles and column-tiles rather
# than one.
#
# The checkpoint is not in the repo, so this skips loudly rather than passing
# vacuously -- and if the model IS present but falls back to CPU, that is a
# FAILURE, not a skip: a parity check with both sides on the CPU compares
# nothing at all, which is the exact defect class the 2026-08-09 gate audit
# found three times over.
# Never glob every downloaded model into `make test`. A split part makes the
# Metal arm fall back to CPU, a routed MoE may legitimately answer to a
# sensitivity floor rather than byte identity, and a 235B checkpoint turns a
# focused kernel smoke into an unbounded multi-hour gate. The small pinned
# file is the automatic fixture; operators can still opt a specific
# standalone dense artifact in with KQUANT_MODELS=/path/model.gguf, and must
# then name the tensor types it holds too (KQUANT_TYPES="..."): every file's
# types are asserted, so a file cannot stand in for another unnoticed.
# R6.152.4: ONE published file, pinned in the release checklist's real-file
# table (bartowski's SmolLM2-360M-Instruct IQ3_XS, which holds IQ3_S, IQ4_NL,
# Q8_0 and F32 tensors). Its tensor types are printed and asserted, so the
# record says what the real-file parity covered and another file cannot stand
# in unnoticed. The three files named here before had no recorded origin;
# their Q2_K and IQ1_M parity is test-metal-kquants' (generated blocks).
KQUANT_PINNED = SmolLM2-360M-Instruct-IQ3_XS.gguf
KQUANT_TYPES ?= F32 IQ3_S IQ4_NL Q8_0
KQUANT_MODELS ?= $(wildcard models/$(KQUANT_PINNED))
test-metal-kquant: runner
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if [ -z "$(KQUANT_MODELS)" ]; then \
	  echo "metal quant parity: SKIP (models/$(KQUANT_PINNED) not present; the release checklist's real-file table fetches it)"; \
	  exit 0; fi; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
	  long=$$($(PYTHON) -c "print(' '.join(['the quick brown fox jumps over the lazy dog']*40))"); \
	  for m in $(KQUANT_MODELS); do \
	    types=$$($(PYTHON) scripts/gguf-inspect.py $$m | $(PYTHON) -c "import ast,sys; l=[x for x in sys.stdin if x.startswith('tensor type histogram')][0]; print(' '.join(sorted(ast.literal_eval(l.split(': ',1)[1]))))"); \
	    echo "  metal quant parity: $$m holds $$types"; \
	    if [ "$$types" != "$(KQUANT_TYPES)" ]; then \
	      echo "FAIL: $$m holds $$types, not the asserted $(KQUANT_TYPES) (set KQUANT_TYPES with KQUANT_MODELS)"; exit 1; fi; \
	    for which in short long; do \
	      if [ $$which = short ]; then prompt="The capital of France is"; \
	      else prompt="$$long"; fi; \
	      ./$(RUNNER_EXE) -m $$m -p "$$prompt" -n 12 --temp 0 --gpu off \
	        > metal-kquant-cpu.out 2>/dev/null; \
	      env RUNNER_METAL_ATTN_COOP=0 RUNNER_METAL_MV=0 ./$(RUNNER_EXE) -m $$m -p "$$prompt" -n 12 --temp 0 --gpu auto \
	        > metal-kquant-gpu.out 2> metal-kquant-gpu.err; \
	      if grep -q "without a Metal kernel" metal-kquant-gpu.err; then \
	        echo "FAIL: $$m fell back to CPU — this parity check would compare"; \
	        echo "  the CPU against itself and pass for the wrong reason"; \
	        exit 1; fi; \
	      grep -q "Metal backend" metal-kquant-gpu.err; \
	      cmp -s metal-kquant-cpu.out metal-kquant-gpu.out || { \
	        echo "FAIL: $$m Metal output differs from CPU ($$which prompt)"; \
	        exit 1; }; \
	    done; \
	    echo "  metal quant parity ok ($$m, byte-identical, short+long)"; \
	  done; \
	else \
	  echo "metal quant parity: SKIP (no Metal device reported by --caps)"; \
	fi
else
	@echo "metal quant parity: SKIP (macOS-only backend)"
endif

test-metal-prefill: runner test.gguf
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		prompt="alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"; \
		./$(RUNNER_EXE) -m test.gguf -p "$$prompt" -n 8 -b 8 --temp 0 --gpu off > metal-prefill-cpu.out 2>/dev/null; \
		env RUNNER_METAL_STATS=1 RUNNER_METAL_MM=0 ./$(RUNNER_EXE) -m test.gguf -p "$$prompt" -n 8 -b 8 --temp 0 --gpu auto > metal-prefill-native.out 2> metal-prefill-native.err; \
		cmp -s metal-prefill-cpu.out metal-prefill-native.out; \
		grep -q "metal: native prompt batch" metal-prefill-native.err; \
		grep -q "Metal backend" metal-prefill-native.err; \
		echo "metal prompt batch ok"; \
	else \
		echo "metal prompt batch smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal prompt batch smoke skipped: macOS-only backend"
endif

# A session in which EVERY forward is a single token. metal_ensure_batch()
# short-circuits at n <= batch_cap and gpu_init leaves batch_cap at 1, so such
# a session never enters it -- and any device buffer allocated only there stays
# nil for the whole run while the kernels that read it still dispatch. Every
# other Metal gate here prefills a multi-token batch and therefore cannot see
# that state. -b 1 is the smallest way to hold a real run in it; a single-token
# prompt or a prefix-cache hit that leaves one new token reaches it too.
#
# The generation is long enough to cross METAL_ATTN_MIN_CHUNK so the chunked
# decode attention -- the one path whose scratch lives only in ensure_batch --
# actually engages: test.gguf is ctx 256 with 4 heads, so the split starts at
# position 128 and the census must report attn_chunk > 0 or this gate is
# passing on a path it never took.
test-metal-decode-only: runner test.gguf
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		./$(RUNNER_EXE) -m test.gguf -p "hello" -n 200 -b 1 --temp 0 --gpu off > metal-decode1-cpu.out 2>/dev/null; \
		env RUNNER_METAL_STATS=1 ./$(RUNNER_EXE) -m test.gguf -p "hello" -n 200 -b 1 --temp 0 --gpu auto > metal-decode1-gpu.out 2> metal-decode1-gpu.err; \
		grep -q "Metal backend" metal-decode1-gpu.err || { \
			echo "FAIL: Metal never engaged — this would compare the CPU with itself"; exit 1; }; \
		nch=$$(grep -oE "attn_chunk=[0-9]+" metal-decode1-gpu.err | grep -oE "[0-9]+" | tail -1); \
		[ -n "$$nch" ] && [ "$$nch" -gt 0 ] || { \
			echo "FAIL: chunked decode attention never dispatched (attn_chunk=$${nch:-none})"; \
			echo "      the gate would pass without exercising the path it exists for"; exit 1; }; \
		cmp -s metal-decode1-cpu.out metal-decode1-gpu.out || { \
			echo "FAIL: batch-1-only Metal output differs from CPU"; \
			echo "  cpu: "; head -c 300 metal-decode1-cpu.out; echo; \
			echo "  gpu: "; head -c 300 metal-decode1-gpu.out; echo; \
			exit 1; }; \
		echo "metal decode-only ok (every forward n=1, $$nch chunked dispatches, byte-identical)"; \
	else \
		echo "metal decode-only smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal decode-only smoke skipped: macOS-only backend"
endif

# A split GGUF is mapped one region PER PART, and gguf.h is explicit that
# A split GGUF has one mapping PER PART, and the weight wraps are keyed by
# host address, so each part's mapping gets its own tensor-boundary wraps and
# a multi-part set takes a FULL Metal offload like a single file. What cannot
# work is a partial layer split across parts (the prefix arithmetic is
# file-offset-based and parts are separate mappings), so --gpu-layers on a
# split set refuses to CPU rather than guessing.
#
# The gate: the split set offloads and its output is byte-identical BOTH to
# its own CPU run and to the single-file model it was split from — the same
# weights through two mapping layouts must be the same model. The forced
# --gpu-layers arm pins the loud refusal, and the single-file control keeps
# the multi-part path from quietly widening.
test-metal-split: runner
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		mkdir -p test-gguf-split; \
		$(PYTHON) scripts/make-test-model.py test-gguf-split/whole.gguf; \
		$(PYTHON) scripts/gguf-split.py test-gguf-split/whole.gguf test-gguf-split/part 3; \
		part=test-gguf-split/part-00001-of-00003.gguf; \
		./$(RUNNER_EXE) -m $$part -p "hello" -n 12 --temp 0 --gpu off > metal-split-cpu.out 2>/dev/null; \
		./$(RUNNER_EXE) -m $$part -p "hello" -n 12 --temp 0 --gpu auto > metal-split-gpu.out 2> metal-split-gpu.err; \
		if grep -q "not trustworthy" metal-split-gpu.err; then \
			echo "FAIL: the backend addressed weights it has not wrapped and computed anyway"; \
			cat metal-split-gpu.err; exit 1; fi; \
		grep -q "Metal backend" metal-split-gpu.err || { \
			echo "FAIL: a split GGUF did not engage the Metal backend"; \
			cat metal-split-gpu.err; exit 1; }; \
		grep -q "weights copied" metal-split-gpu.err && { \
			echo "FAIL: the split set fell back to a copied buffer"; exit 1; }; \
		cmp -s metal-split-cpu.out metal-split-gpu.out || { \
			echo "FAIL: split-set Metal output differs from --gpu off"; exit 1; }; \
		./$(RUNNER_EXE) -m test-gguf-split/whole.gguf -p "hello" -n 12 --temp 0 --gpu auto \
			> metal-split-whole.out 2> metal-split-whole.err; \
		grep -q "Metal backend" metal-split-whole.err || { \
			echo "FAIL: the single-file control did not offload"; \
			cat metal-split-whole.err; exit 1; }; \
		cmp -s metal-split-gpu.out metal-split-whole.out || { \
			echo "FAIL: the split set and the file it was split from disagree"; exit 1; }; \
		./$(RUNNER_EXE) -m $$part -p "hello" -n 12 --temp 0 --gpu auto --gpu-layers 1 \
			> metal-split-partial.out 2> metal-split-partial.err; \
		grep -q "split GGUF" metal-split-partial.err || { \
			echo "FAIL: --gpu-layers on a split set did not refuse by name"; \
			cat metal-split-partial.err; exit 1; }; \
		cmp -s metal-split-cpu.out metal-split-partial.out || { \
			echo "FAIL: the partial-split refusal did not land on the CPU path"; exit 1; }; \
		echo "metal split GGUF ok (full offload byte-identical to CPU and to the unsplit file; --gpu-layers refuses)"; \
	else \
		echo "metal split GGUF smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal split GGUF smoke skipped: macOS-only backend"
endif

# A weight range no wrap holds must END the offload, not decorate it.
#
# metal_bind_weights() used to print "results from this model are not
# trustworthy", bind buffer 0 at the unresolvable offset and let the forward
# run — which is how a split GGUF produced numbers for as long as that path
# existed. The split case is refused at load now, so the remaining ways in are
# internal, and an internal bug is the LAST place to keep computing. This is
# the shape every other failure here already has: fail, fall back, be loud.
#
# RUNNER_METAL_INJECT_BIND_FAILURE is the only way to reach it deterministically
# — the same deliberate-hook approach docs/metal-fallback.md documents for the
# command-buffer failure it cannot induce on real hardware.
test-metal-bind-failure: runner test.gguf
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		./$(RUNNER_EXE) -m test.gguf -p "hello" -n 12 --temp 0 --gpu off > metal-bind-cpu.out 2>/dev/null; \
		env RUNNER_METAL_INJECT_BIND_FAILURE=1 ./$(RUNNER_EXE) -m test.gguf -p "hello" -n 12 \
			--temp 0 --gpu auto > metal-bind-gpu.out 2> metal-bind-gpu.err; \
		grep -q "falling back to CPU" metal-bind-gpu.err || { \
			echo "FAIL: an unresolvable weight binding did not end the offload"; \
			cat metal-bind-gpu.err; exit 1; }; \
		if grep -q "not trustworthy" metal-bind-gpu.err; then \
			echo "FAIL: the backend announced untrustworthy results instead of failing"; \
			exit 1; fi; \
		cmp -s metal-bind-cpu.out metal-bind-gpu.out || { \
			echo "FAIL: the fallback result differs from --gpu off"; exit 1; }; \
		echo "metal bind failure ok (offload ends, run completes on the CPU)"; \
	else \
		echo "metal bind failure smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal bind failure smoke skipped: macOS-only backend"
endif

# The fp4 KV cache on Metal: the store kernel byte-identical to the CPU
# encoder (test_metal_kvfp4.m), the banner proving the fp4 cache was in
# use, and the tolerance gate's fp4 arms (GPU fp4 against CPU fp4 within the
# reassociation floor). Like test-metal-kv-q8 it wants a real small model.
# the store-kernel binary is Objective-C: a prerequisite only on Darwin, so
# test-metal (which make test runs everywhere) skips cleanly elsewhere
ifeq ($(BUILD_OS),Darwin)
TEST_METAL_KV_FP4_DEPS = $(TEST_METAL_KVFP4)
else
TEST_METAL_KV_FP4_DEPS =
endif
test-metal-kv-fp4: runner $(TEST_KV_TOL) $(TEST_METAL_KV_FP4_DEPS)
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		./$(TEST_METAL_KVFP4); \
		model="$${ASAN_MODEL:-models/SmolLM2-135M-Instruct-Q8_0.gguf}"; \
		if [ ! -f "$$model" ]; then echo "metal fp4 KV smoke skipped: $$model not found"; exit 0; fi; \
		./$(RUNNER_EXE) -m "$$model" -p "hello" -n 1 --kv fp4 --gpu auto -v 2> metal-kv-fp4.err >/dev/null; \
		grep -q "(fp4)" metal-kv-fp4.err || { echo "FAIL: the fp4 cache was not in use on Metal"; cat metal-kv-fp4.err; exit 1; }; \
		./$(TEST_KV_TOL) "$$model"; \
		rm -f metal-kv-fp4.err; \
	else \
		echo "metal fp4 KV smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal fp4 KV smoke skipped: macOS-only backend"
endif

test-metal-kv-q8: runner $(TEST_KV_TOL)
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		model="$${ASAN_MODEL:-models/SmolLM2-135M-Instruct-Q8_0.gguf}"; \
		if [ ! -f "$$model" ]; then echo "metal q8 KV smoke skipped: $$model not found"; exit 0; fi; \
		./$(RUNNER_EXE) -m "$$model" -p "hello" -n 1 --kv q8 --gpu auto -v 2> metal-kv-q8.err >/dev/null; \
		grep -q "q8_0" metal-kv-q8.err; \
		./$(TEST_KV_TOL) "$$model"; \
		echo "metal q8 KV ok"; \
	else \
		echo "metal q8 KV smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal q8 KV smoke skipped: macOS-only backend"
endif

test-metal-moe: runner
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		$(PYTHON) scripts/make-test-moe.py test-moe-fixture; \
		./$(RUNNER_EXE) -m test-moe-fixture.dense.gguf -p "hello world" -n 12 --temp 0 --gpu off > metal-moe-dense.out 2>/dev/null; \
		env RUNNER_METAL_MM=0 RUNNER_METAL_ATTN_COOP=0 RUNNER_METAL_MV=0 RUNNER_METAL_MOE_MM=0 ./$(RUNNER_EXE) -m test-moe-fixture.moe1.gguf -p "hello world" -n 12 --temp 0 --gpu auto > metal-moe1.out 2> metal-moe1.err; \
		cmp -s metal-moe-dense.out metal-moe1.out; \
		grep -q "Metal backend" metal-moe1.err; \
		env RUNNER_METAL_MM=0 RUNNER_METAL_ATTN_COOP=0 RUNNER_METAL_MV=0 RUNNER_METAL_MOE_MM=0 ./$(RUNNER_EXE) -m test-moe-fixture.moe2.gguf -p "hello world" -n 12 --temp 0 --gpu auto > metal-moe2.out 2> metal-moe2.err; \
		cmp -s metal-moe-dense.out metal-moe2.out; \
		grep -q "Metal backend" metal-moe2.err; \
		echo "metal MoE ok"; \
	else \
		echo "metal MoE smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal MoE smoke skipped: macOS-only backend"
endif

test-metal-gptoss-moe: runner
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		$(PYTHON) scripts/make-test-moe.py test-moe-fixture; \
		./$(RUNNER_EXE) -m test-moe-fixture.gptoss-mxfp4.gguf -p "hello world" -n 8 --temp 0 --gpu off > metal-gptoss-moe-cpu.out 2>/dev/null; \
		env RUNNER_METAL_MM=0 RUNNER_METAL_ATTN_COOP=0 RUNNER_METAL_MV=0 RUNNER_METAL_MOE_MM=0 ./$(RUNNER_EXE) -m test-moe-fixture.gptoss-mxfp4.gguf -p "hello world" -n 8 --temp 0 --gpu auto > metal-gptoss-moe-gpu.out 2> metal-gptoss-moe-gpu.err; \
		cmp -s metal-gptoss-moe-cpu.out metal-gptoss-moe-gpu.out; \
		grep -q "Metal backend" metal-gptoss-moe-gpu.err; \
		echo "metal gpt-oss MoE ok"; \
	else \
		echo "metal gpt-oss MoE smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal gpt-oss MoE smoke skipped: macOS-only backend"
endif

# CUDA codebook i-quants: the device decoders against the CPU ones at logit
# precision on the self-contained fixtures of all nine types (tests/test_iquants.py:
# IQ3_XXS and IQ4_NL from Runner's own quantizer, the remaining seven and the
# odd-row fixtures from scripts/make-test-model.py), REQUIRED rather than
# skippable: a box that lacks a device or the gate binaries FAILS this target
# instead of reading green. Part of the release evidence on both CUDA classes
# since 0.5.3.
# Builds both binaries tests/test_iquants.py runs and requires both legs: without
# test-tc-tol the forced-TC leg skipped its 9 cases while the target read green
# (R6.65; cuda-gate.sh only ran them because its tc-overflow step builds it first).
test-cuda-iquants: runner $(TEST_GPU_ID) $(TEST_TC_TOL)
	RUNNER_REQUIRE_IQ_GATES=gpu,tc $(PYTHON) -m pytest -q -rs --junitxml=.build/ci/cuda-iquants.xml tests/test_iquants.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/cuda-iquants.xml

# CUDA Q3_K decode (k_gemv_q3_K): a fixture quantized to Q3_K, the device
# against the CPU at logit precision. Q3_K's 110-byte blocks put three of
# every four at an address that is not 8-byte aligned; the GEMV read them
# with 8-byte loads and faulted, every Q3_K file then decoded on the CPU
# (Qwen2.5-32B Q3_K_S at 0.85 tok/s on the datacenter MIG slice), and no
# gate saw it because the identity run finished on the CPU and compared it
# with itself. test-gpu-identity now fails a run that loses its backend.
test-cuda-q3k: runner $(TEST_GPU_ID)
	@set -e; \
	$(PYTHON) scripts/make-test-model.py --wide test-q3k-src.gguf > /dev/null; \
	./$(RUNNER_EXE) -m test-q3k-src.gguf --quantize test-q3k.gguf --quant q3_k > /dev/null 2>&1; \
	./$(TEST_GPU_ID) test-q3k.gguf

# The int8 tensor-core prefill (R3.14, RUNNER_CUDA_I8=1, kernels_i8.cuh),
# through test-tc-tol's teacher-forced tolerance gate on a 256-wide fixture at
# Q8_0, Q4_K and Q6_K (runner --quantize): the measured arm must run the int8
# kernels (test-tc-tol fails an arm that set RUNNER_CUDA_I8 and never did).
# The route detail a receipt carries must say i8=on under the flag and i8=off
# without, so a replay on the other route refuses instead of diverging.
# A device below compute capability 8.0 has no int8 kernels: the step says so
# and passes, as the compute_80 TC2 leg does there.
test-cuda-i8: runner $(TEST_TC_TOL)
	@set -e; \
	cc=$$(./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; g=json.load(sys.stdin).get('gpu') or {}; print(g.get('compute_capability') or '0')"); \
	if [ "$${cc%%.*}" -lt 8 ]; then echo "test-cuda-i8: compute capability $$cc has no int8 kernels; not applicable"; exit 0; fi; \
	$(PYTHON) scripts/make-test-model.py --wide test-i8-wide.gguf > /dev/null; \
	files=""; \
	for q in q8_0 q4_k q6_k; do \
	  ./$(RUNNER_EXE) -m test-i8-wide.gguf --quantize test-i8-$$q.gguf --quant $$q > /dev/null 2>&1; \
	  files="$$files test-i8-$$q.gguf"; \
	done; \
	for f in $$files; do \
	  RUNNER_CUDA_I8=1 ./$(TEST_TC_TOL) $$f > test-cuda-i8.out 2>&1 || \
	    { cat test-cuda-i8.out; echo "test-cuda-i8: $$f FAILED"; exit 1; }; \
	  if ! grep -q 'tc-tol: ok' test-cuda-i8.out || grep -q 'skipped' test-cuda-i8.out; then \
	    cat test-cuda-i8.out; echo "test-cuda-i8: $$f did not run"; exit 1; fi; \
	  echo "$$f: $$(grep 'int8' test-cuda-i8.out | head -1 | sed 's/^ *//') $$(grep 'tc-tol: ok' test-cuda-i8.out)"; \
	done; \
	for v in 1 0; do \
	  want=$$([ $$v = 1 ] && echo on || echo off); \
	  RUNNER_CUDA_I8=$$v ./$(RUNNER_EXE) -m test-i8-q8_0.gguf --gpu auto --score -p "the int8 route names itself" \
	    2> /dev/null | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin)['score_route']['backend_detail']; \
	    sys.exit(0 if ' i8=$$want ' in d else 'test-cuda-i8: RUNNER_CUDA_I8=$$v route detail lacks i8=$$want: ' + d)"; \
	done; \
	echo "test-cuda-i8: the route detail says i8=on under RUNNER_CUDA_I8=1, i8=off without"

# The tensor-core prefill of the K-quants and legacy quants that had none
# until 2026-10-21 (kernels_kq_stage.cuh, decoders held to dequant_row by
# test-kq-stage), through test-tc-tol's teacher-forced tolerance gate: a
# 256-wide fixture at Q3_K, Q5_K and Q5_1 (runner --quantize) and at NVFP4,
# Q2_K, Q4_1 and Q5_0 (make-test-model.py --wide --quant), each on the TC2
# kernels TC2's auto mode picks (compute_80 at 8.0 and up), on the
# compute_75 TC2 kernels and on the TC route's kernels. test-tc-tol forces
# the tensor-core route on, so the legs run whether or not a type is
# promoted.
test-cuda-tc-kq: runner $(TEST_TC_TOL)
	@set -e; \
	$(PYTHON) scripts/make-test-model.py --wide test-tckq-wide.gguf > /dev/null; \
	files=""; \
	for q in q3_k q5_k q5_1; do \
	  ./$(RUNNER_EXE) -m test-tckq-wide.gguf --quantize test-tckq-$$q.gguf --quant $$q > /dev/null 2>&1; \
	  files="$$files test-tckq-$$q.gguf"; \
	done; \
	for q in nvfp4 q2_k q4_1 q5_0; do \
	  $(PYTHON) scripts/make-test-model.py --wide --quant $$q test-tckq-$$q.gguf > /dev/null; \
	  files="$$files test-tckq-$$q.gguf"; \
	done; \
	for f in $$files; do \
	  for leg in default "RUNNER_CUDA_TC2=1 RUNNER_CUDA_SM80=0" RUNNER_CUDA_TC2=0; do \
	    e=$$leg; [ "$$leg" = default ] && e=; \
	    env $$e ./$(TEST_TC_TOL) $$f > test-cuda-tc-kq.out 2>&1 || \
	      { cat test-cuda-tc-kq.out; echo "test-cuda-tc-kq: $$f [$$leg] FAILED"; exit 1; }; \
	    if ! grep -q 'tc-tol: ok' test-cuda-tc-kq.out || grep -q 'skipped' test-cuda-tc-kq.out; then \
	      cat test-cuda-tc-kq.out; echo "test-cuda-tc-kq: $$f [$$leg] did not run"; exit 1; fi; \
	    echo "$$f $$leg: $$(grep 'tc-tol: ok' test-cuda-tc-kq.out)"; \
	  done; \
	done

# MoE experts in the 32-element legacy types on the fused device routing
# (k_moe_mv_q5_0 / q4_1 / q5_1, 2026-10-21; until then a model with such
# experts ran its MoE layers on the eager path): the moe4 fixture quantized to
# Q5_1 with Runner's own quantizer and to Q5_0 and Q4_1 with make-test-moe.py
# --quant-moe4, held to the eager path by test-moe-tol's teacher-forced gate.
# test-moe-tol skips when the two paths are bit-identical, which here means the
# fused path never engaged, so a skip fails the step.
test-cuda-moe-legacy: runner $(TEST_MOE_TOL)
	@set -e; \
	$(PYTHON) scripts/make-test-moe.py test-moe-legacy > /dev/null; \
	./$(RUNNER_EXE) -m test-moe-legacy.moe4.gguf --quantize test-moe-legacy-Q5_1.gguf --quant q5_1 > /dev/null 2>&1; \
	$(PYTHON) scripts/make-test-moe.py test-moe-legacy --quant-moe4 q5_0 > /dev/null; \
	$(PYTHON) scripts/make-test-moe.py test-moe-legacy --quant-moe4 q4_1 > /dev/null; \
	for pair in Q5_0:test-moe-legacy.moe4-q5_0.gguf Q4_1:test-moe-legacy.moe4-q4_1.gguf Q5_1:test-moe-legacy-Q5_1.gguf; do \
	  q=$${pair%%:*}; f=$${pair#*:}; \
	  ./$(TEST_MOE_TOL) $$f > test-cuda-moe-legacy.out 2>&1 || \
	    { cat test-cuda-moe-legacy.out; echo "test-cuda-moe-legacy: $$q FAILED"; exit 1; }; \
	  if ! grep -q 'moe-tol: ok' test-cuda-moe-legacy.out || grep -qi 'skip' test-cuda-moe-legacy.out; then \
	    cat test-cuda-moe-legacy.out; echo "test-cuda-moe-legacy: $$q did not run the fused path"; exit 1; fi; \
	  echo "$$f: $$(grep 'moe-tol: ok' test-cuda-moe-legacy.out)"; \
	done

# The by-expert MoE prefill (moe_twin) against the fused per-token path it
# must reproduce byte for byte, on a 32-row prefill: the routed top-2-of-4
# fixture with its experts requantized to Q8_0, the gpt-oss fixture (MXFP4
# experts, per-expert gate, up and down biases) and gemma-4's dual-branch
# fixture at Q8_0 (dense shared MLP plus routed experts), and both again at
# Q4_0, whose fused expert kernel is the lane-per-block k_mv_q4_0 body rather
# than the coalesced GEMV the other types share (gemma-4-26B-A4B's Q4_0
# experts once came out of the by-expert path with other bytes). The Q8_0
# pair runs once more under RUNNER_MOE_GROUPED=1: the grouped prefill takes a
# tile ahead of both routes, so the pair holds it off for its own runs (a
# gate with every opt-in on once found the pair with nothing to compare).
# RUNNER_MOE_TRACE and RUNNER_MOE_REPLAY on the CUDA routers (R3.21.2): on
# the routed top-2-of-4 fixture at Q8_0, gpt-oss's top-1-of-2 fixture (MXFP4
# experts, a router bias) and gemma-4's dual-branch fixture at Q8_0 (2 of 2,
# where a moved trace only reorders), through the fused, eager, grouped and
# by-expert paths, scored solo and in 64-row chunks: the device's trace must
# be the CPU's, its own trace replayed must leave the scores and override
# nothing, and a moved trace must be followed and agree with the CPU
# replaying it (scripts/cuda-moe-replay.py).
# Until 2026-10-31 the device routers neither wrote a trace nor took one.
test-cuda-moe-replay: runner
	@set -e; \
	$(PYTHON) scripts/make-test-moe.py test-moe-replay > /dev/null; \
	./$(RUNNER_EXE) -m test-moe-replay.moe4.gguf --quantize test-moe-replay-q8.gguf --quant q8_0 > /dev/null 2>&1; \
	./$(RUNNER_EXE) -m test-moe-replay.gemma4-moe.gguf --quantize test-moe-replay-g4.gguf --quant q8_0 > /dev/null 2>&1; \
	$(PYTHON) scripts/cuda-moe-replay.py ./$(RUNNER_EXE) test-moe-replay-q8.gguf \
	  test-moe-replay.gptoss-top1.gguf test-moe-replay-g4.gguf

# A pruned MoE (--prune-experts, keep-N) gives its layers their own expert
# counts, below the model's declared one; CUDA refused such files until
# 2026-10-31 (R4.7.4). The routed top-2-of-4 fixture pruned to 3 experts in
# blk.0, and to 3 and 2 in the two blocks, in F32, Q8_0 and Q4_0, the device
# against the CPU at logit precision on a 32-row prefill and one row at a
# time; the Q8_0 pair also on the by-expert and grouped prefills.
test-cuda-keepn: runner $(TEST_GPU_ID)
	@set -e; \
	$(PYTHON) scripts/make-test-moe.py test-keepn > /dev/null; \
	echo '{"layer_0":[0,2,3]}' > test-keepn-1.json; \
	echo '{"layer_0":[0,2,3],"layer_1":[1,3]}' > test-keepn-2.json; \
	files=""; \
	for k in 1 2; do \
	  ./$(RUNNER_EXE) -m test-keepn.moe4.gguf --rewrite test-keepn-$$k.gguf --prune-experts test-keepn-$$k.json > /dev/null 2>&1; \
	  for q in q8_0 q4_0; do \
	    ./$(RUNNER_EXE) -m test-keepn.moe4.gguf --rewrite test-keepn-$$k-$$q.gguf --prune-experts test-keepn-$$k.json --quant $$q > /dev/null 2>&1; \
	  done; \
	  files="$$files test-keepn-$$k.gguf test-keepn-$$k-q8_0.gguf test-keepn-$$k-q4_0.gguf"; \
	done; \
	for f in $$files; do \
	  ./$(TEST_GPU_ID) $$f; \
	  ./$(TEST_GPU_ID) $$f 0 1; \
	done; \
	for k in 1 2; do \
	  GPU_ID_MOE_TWIN=1 ./$(TEST_GPU_ID) test-keepn-$$k-q8_0.gguf; \
	  RUNNER_MOE_GROUPED=1 ./$(TEST_GPU_ID) test-keepn-$$k-q8_0.gguf; \
	done

test-cuda-moe-twin: runner $(TEST_GPU_ID) $(TEST_CUDA_MOE_TWIN_IQ)
	./$(TEST_CUDA_MOE_TWIN_IQ)
	@set -e; \
	$(PYTHON) scripts/make-test-moe.py test-moe-twin > /dev/null; \
	./$(RUNNER_EXE) -m test-moe-twin.moe4.gguf --quantize test-moe-twin-q8.gguf --quant q8_0 > /dev/null 2>&1; \
	GPU_ID_MOE_TWIN=1 ./$(TEST_GPU_ID) test-moe-twin-q8.gguf; \
	RUNNER_MOE_GROUPED=1 GPU_ID_MOE_TWIN=1 ./$(TEST_GPU_ID) test-moe-twin-q8.gguf; \
	GPU_ID_MOE_TWIN=1 ./$(TEST_GPU_ID) test-moe-twin.gptoss-mxfp4.gguf; \
	./$(RUNNER_EXE) -m test-moe-twin.gemma4-moe.gguf --quantize test-moe-twin-g4.gguf --quant q8_0 > /dev/null 2>&1; \
	GPU_ID_MOE_TWIN=1 ./$(TEST_GPU_ID) test-moe-twin-g4.gguf; \
	./$(RUNNER_EXE) -m test-moe-twin.moe4.gguf --quantize test-moe-twin-q40.gguf --quant q4_0 > /dev/null 2>&1; \
	GPU_ID_MOE_TWIN=1 ./$(TEST_GPU_ID) test-moe-twin-q40.gguf; \
	./$(RUNNER_EXE) -m test-moe-twin.gemma4-moe.gguf --quantize test-moe-twin-g4q40.gguf --quant q4_0 > /dev/null 2>&1; \
	GPU_ID_MOE_TWIN=1 ./$(TEST_GPU_ID) test-moe-twin-g4q40.gguf

# The decode microbatch on CUDA, byte for byte against sequential decode
# (docs/cuda-microbatch-identity-2026-08-18.md) on the F32, Q8_0 and BF16
# fixtures, a 256-wide model at Q4_K, Q5_K, Q6_K, Q4_0 and Q3_K (runner
# --quantize), and the six codebook i-quants (make-test-model.py --quant,
# including IQ4_XS), with the default routes and with the grouped decode
# attention off (the two decode attentions the microbatch twins). `make test`
# runs the F32 case where it builds, which on a Mac is Metal, so until
# 2026-10-21 no gate held the CUDA microbatch: making the grouped decode
# attention the default left the microbatch on the old kernel, and no gate saw
# it; IQ4_XS's twins were the lane kernels' twins while its single step ran the
# coalesced GEMV (since #243), and no gate had an IQ4_XS file; a codebook
# i-quant file never batched at all. A host without a CUDA device fails here,
# as a gate that did not run.
test-cuda-batch-identity: runner $(TEST_BATCH_ID) test.gguf test-q8.gguf test-bf16.gguf
	@set -e; \
	$(PYTHON) scripts/make-test-model.py --wide test-batch-wide.gguf > /dev/null; \
	files="test.gguf test-q8.gguf test-bf16.gguf"; \
	for q in q4_k q5_k q6_k q4_0 q3_k; do \
	  ./$(RUNNER_EXE) -m test-batch-wide.gguf --quantize test-batch-wide-$$q.gguf --quant $$q > /dev/null 2>&1; \
	  files="$$files test-batch-wide-$$q.gguf"; \
	done; \
	for q in iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_xs; do \
	  $(PYTHON) scripts/make-test-model.py --quant $$q test-batch-$$q.gguf > /dev/null; \
	  files="$$files test-batch-$$q.gguf"; \
	done; \
	for f in $$files; do \
	  for dec in 1 0; do \
	    RUNNER_CUDA_ATTN_DEC=$$dec ./$(TEST_BATCH_ID) $$f > test-cuda-batch-identity.out 2>&1 || \
	      { cat test-cuda-batch-identity.out; echo "test-cuda-batch-identity: $$f attn-dec=$$dec FAILED"; exit 1; }; \
	    if grep -q 'skipped' test-cuda-batch-identity.out; then \
	      echo "test-cuda-batch-identity: skipped (no CUDA device)"; exit 1; fi; \
	    echo "$$f attn-dec=$$dec: $$(tail -1 test-cuda-batch-identity.out)"; \
	  done; \
	done; \
	MOE_TEST_DIMS=256,256 $(PYTHON) scripts/make-test-moe.py test-batch-moe256 > /dev/null; \
	./$(RUNNER_EXE) --gpu off -m test-batch-moe256.moe4.gguf --quantize test-batch-moe256-q8.gguf --quant q8_0 > /dev/null 2>&1; \
	./$(RUNNER_EXE) --gpu off -m test-batch-moe256.gemma4-moe.gguf --quantize test-batch-moe256-g4.gguf --quant q8_0 > /dev/null 2>&1; \
	for f in test-batch-moe256-q8.gguf test-batch-moe256-g4.gguf; do \
	  for tc in 0 1; do \
	    RUNNER_CUDA_TC_DECODE=$$tc ./$(TEST_BATCH_ID) $$f > test-cuda-batch-identity.out 2>&1 || \
	      { cat test-cuda-batch-identity.out; echo "test-cuda-batch-identity: $$f tc-decode=$$tc FAILED"; exit 1; }; \
	    if grep -q 'skipped' test-cuda-batch-identity.out; then \
	      echo "test-cuda-batch-identity: skipped (no CUDA device)"; exit 1; fi; \
	    echo "$$f tc-decode=$$tc: $$(tail -1 test-cuda-batch-identity.out)"; \
	  done; \
	done; \
	rm -f test-batch-moe256.*.gguf test-batch-moe256-q8.gguf test-batch-moe256-g4.gguf

# A speculative verify round's rows on CUDA, byte for byte against solo
# decode steps (tests/test_spec_identity.c, rounds 2 to 16 rows with the
# walk's rollback): the dense fixtures (F32, Q8_0, BF16), a 256-wide model at
# Q4_K, Q5_K, Q6_K and Q3_K (runner --quantize), the codebook i-quants
# IQ2_XXS, IQ3_S and IQ4_XS (make-test-model.py --quant), the MoE ones (Q8_0,
# Q4_0, gpt-oss MXFP4, gemma-4's dual branch), the Gated DeltaNet tracer and a
# dense Mamba-2 hybrid, with the default routes, then the grouped MoE prefill
# and the grouped decode attention forced each way. Until 2026-10-21 a CUDA
# verify row ran the prompt kernels, so a drafted run equalled the plain one
# only up to near-ties (4 of 12 runs differed on the MoE pairs).
SPEC_ID_RUN = ./$(TEST_SPEC_ID) $$f > test-cuda-spec-identity.out 2>&1 || { cat test-cuda-spec-identity.out; exit 1; }; \
	  if grep -q 'cpu,\|skipped' test-cuda-spec-identity.out; then \
	    cat test-cuda-spec-identity.out; echo "test-cuda-spec-identity: skipped (no CUDA device for $$f)"; exit 1; fi; \
	  echo "$$f $$env: $$(tail -1 test-cuda-spec-identity.out)"
test-cuda-spec-identity: runner $(TEST_SPEC_ID) test.gguf test-q8.gguf test-bf16.gguf test-ornith-draft.gguf
	@set -e; \
	$(PYTHON) scripts/make-test-moe.py test-spec-moe > /dev/null; \
	./$(RUNNER_EXE) -m test-spec-moe.moe4.gguf --quantize test-spec-moe-q8.gguf --quant q8_0 > /dev/null 2>&1; \
	./$(RUNNER_EXE) -m test-spec-moe.moe4.gguf --quantize test-spec-moe-q40.gguf --quant q4_0 > /dev/null 2>&1; \
	./$(RUNNER_EXE) -m test-spec-moe.gemma4-moe.gguf --quantize test-spec-moe-g4.gguf --quant q8_0 > /dev/null 2>&1; \
	$(PYTHON) scripts/make-test-model.py --wide test-spec-wide.gguf > /dev/null; \
	./$(RUNNER_EXE) -m test-spec-wide.gguf --quantize test-spec-wide-q4k.gguf --quant q4_k > /dev/null 2>&1; \
	./$(RUNNER_EXE) -m test-spec-wide.gguf --quantize test-spec-wide-q5k.gguf --quant q5_k > /dev/null 2>&1; \
	./$(RUNNER_EXE) -m test-spec-wide.gguf --quantize test-spec-wide-q6k.gguf --quant q6_k > /dev/null 2>&1; \
	./$(RUNNER_EXE) -m test-spec-wide.gguf --quantize test-spec-wide-q3k.gguf --quant q3_k > /dev/null 2>&1; \
	$(PYTHON) scripts/make-test-model.py --quant iq2_xxs test-spec-iq2_xxs.gguf > /dev/null; \
	$(PYTHON) scripts/make-test-model.py --quant iq3_s test-spec-iq3_s.gguf > /dev/null; \
	$(PYTHON) scripts/make-test-model.py --quant iq4_xs test-spec-iq4_xs.gguf > /dev/null; \
	$(PYTHON) scripts/make-test-hybrid.py test-spec-hybrid --dense --rope > /dev/null; \
	files="test.gguf test-q8.gguf test-bf16.gguf test-spec-wide-q4k.gguf test-spec-wide-q5k.gguf \
	       test-spec-wide-q6k.gguf test-spec-wide-q3k.gguf test-spec-iq2_xxs.gguf test-spec-iq3_s.gguf \
	       test-spec-iq4_xs.gguf test-spec-moe-q8.gguf test-spec-moe-q40.gguf \
	       test-spec-moe.gptoss-mxfp4.gguf test-spec-moe-g4.gguf \
	       test-ornith-draft.gguf test-spec-hybrid.gguf"; \
	env=default; for f in $$files; do $(SPEC_ID_RUN); done; \
	env=RUNNER_MOE_GROUPED=1; f=test-spec-moe-q8.gguf; export RUNNER_MOE_GROUPED=1; $(SPEC_ID_RUN); unset RUNNER_MOE_GROUPED; \
	export RUNNER_CUDA_ATTN_DEC=0; env=RUNNER_CUDA_ATTN_DEC=0; \
	for f in test-q8.gguf test-spec-moe.gptoss-mxfp4.gguf; do $(SPEC_ID_RUN); done; \
	unset RUNNER_CUDA_ATTN_DEC; \
	MOE_TEST_DIMS=256,256 $(PYTHON) scripts/make-test-moe.py test-spec-moe256 > /dev/null; \
	./$(RUNNER_EXE) --gpu off -m test-spec-moe256.moe4.gguf --quantize test-spec-moe256-q8.gguf --quant q8_0 > /dev/null 2>&1; \
	export RUNNER_CUDA_TC_DECODE=1; env=RUNNER_CUDA_TC_DECODE=1; \
	for f in test-spec-wide-q4k.gguf test-spec-moe-g4.gguf test-spec-moe256-q8.gguf; do $(SPEC_ID_RUN); done; \
	unset RUNNER_CUDA_TC_DECODE; \
	for tf in test.gguf test-q8.gguf; do \
	  for tkv in "" fp4; do \
	    ./$(TEST_SPEC_ID) $$tf tree $$tkv > test-cuda-spec-identity.out 2>&1 || { cat test-cuda-spec-identity.out; exit 1; }; \
	    if grep -q 'cpu,\|skipped' test-cuda-spec-identity.out; then \
	      cat test-cuda-spec-identity.out; echo "test-cuda-spec-identity: skipped (no CUDA device for tree $$tf)"; exit 1; fi; \
	    echo "$$tf tree $${tkv:-f16}: $$(tail -1 test-cuda-spec-identity.out)"; \
	  done; \
	done; \
	for tf in test-spec-wide-q4k.gguf test-spec-moe256-q8.gguf; do \
	  for tkv in "" q8 k8v4 fp4; do \
	    ./$(TEST_SPEC_ID) $$tf tree $$tkv > test-cuda-spec-identity.out 2>&1 || { cat test-cuda-spec-identity.out; exit 1; }; \
	    if grep -q 'cpu,\|skipped' test-cuda-spec-identity.out; then \
	      cat test-cuda-spec-identity.out; echo "test-cuda-spec-identity: skipped (no CUDA device for tree $$tf)"; exit 1; fi; \
	    echo "$$tf tree $${tkv:-f16}: $$(tail -1 test-cuda-spec-identity.out)"; \
	  done; \
	done; \
	./$(TEST_SPEC_ID) test-spec-wide-q4k.gguf tree-cpu q8 > test-cuda-spec-identity.out 2>&1 || { cat test-cuda-spec-identity.out; exit 1; }; \
	echo "test-spec-wide-q4k.gguf tree-cpu q8: $$(tail -1 test-cuda-spec-identity.out)"; \
	rm -f test-spec-moe256.*.gguf test-spec-moe256-q8.gguf; \
	QWEN4EXP_TEST_FUSED=1 QWEN4EXP_TEST_PLE_SCALE=1 QWEN4EXP_TEST_TOPK=8 QWEN4EXP_TEST_MTP=1 \
	  QWEN4EXP_TEST_CTX=256 QWEN4EXP_TEST_HEAD_DIM=32 \
	  $(PYTHON) scripts/make-test-qwen4exp.py test-spec-qwen4-mtp.gguf > /dev/null; \
	export RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_GPU_FALLBACK=fail; \
	for spec in "mtp:" "mtp:1" "mtp-cpumoe:" "mtp-cpumoe:1" "mtp:1:q8" "mtp:1:fp4"; do \
	  m=$${spec%%:*}; rest=$${spec#*:}; p=$${rest%%:*}; kv=$${rest#*:}; \
	  [ "$$rest" = "$$p" ] && kv=""; \
	  if [ -n "$$p" ]; then export RUNNER_TEST_QSA_PAGED=$$p; else unset RUNNER_TEST_QSA_PAGED; fi; \
	  ./$(TEST_SPEC_ID) test-spec-qwen4-mtp.gguf $$m $$kv > test-cuda-spec-identity.out 2>&1 || { cat test-cuda-spec-identity.out; exit 1; }; \
	  if grep -q 'cpu,\|skipped' test-cuda-spec-identity.out; then \
	    cat test-cuda-spec-identity.out; echo "test-cuda-spec-identity: skipped (no CUDA device for qwen4-mtp)"; exit 1; fi; \
	  echo "test-spec-qwen4-mtp.gguf $$spec: $$(tail -1 test-cuda-spec-identity.out)"; \
	done; \
	unset RUNNER_ALLOW_UNVERIFIED_QWEN4 RUNNER_GPU_FALLBACK RUNNER_TEST_QSA_PAGED; \
	rm -f test-spec-qwen4-mtp.gguf

# Per-layer FFN widths on CUDA (the gemma-4 E2B export shape: widths that
# alternate between layers, an ARRAY-typed feed_forward_length): the device
# runs each layer at its own width against the CPU at logit precision, in
# f32 and requantized to q8_0 (the tensor-core prefill and the q8 decode
# kernels). Until 2026-10-20 CUDA refused these files and they ran on the CPU.
test-cuda-varff: runner $(TEST_GPU_ID)
	@set -e; \
	$(PYTHON) scripts/make-test-model.py --eseries 3,16 --ffn-widths 96,96,192,96,96,192 test-varff.gguf > /dev/null; \
	./$(RUNNER_EXE) -m test-varff.gguf --quantize test-varff-q8.gguf --quant q8_0 > /dev/null 2>&1; \
	./$(TEST_GPU_ID) test-varff.gguf; \
	./$(TEST_GPU_ID) test-varff-q8.gguf

# TC2, on by default on compute capability 8.0+ (its compute_80 kernels),
# against the tensor-core route on the device the gate runs on: chunked
# --score byte for byte on a Q8_0 and a Q4_K fixture, with the launch counts
# (scripts/cuda-tc2-bytes.py). The CPU-against-GPU harnesses pin the
# reference route, so this is the step that checks the default kernels on a
# card nobody has measured. Skips itself without a CUDA device.
test-cuda-tc2-bytes: runner
	@set -e; \
	$(PYTHON) scripts/make-test-model.py --wide --quant q8_0 test-tc2b-q8.gguf > /dev/null; \
	$(PYTHON) scripts/make-test-model.py --wide test-tc2b-src.gguf > /dev/null; \
	./$(RUNNER_EXE) -m test-tc2b-src.gguf --quantize test-tc2b-q4k.gguf --quant q4_k > /dev/null 2>&1; \
	$(PYTHON) scripts/cuda-tc2-bytes.py ./$(RUNNER_EXE) test-tc2b-q8.gguf test-tc2b-q4k.gguf

# The same gate on a Mac: the Metal codebook i-quant kernels (2026-09-17)
# against the CPU decoders at logit precision on the self-contained fixture set
# (tests/test_iquants.py, zero external quantizer).
test-metal-iquants: runner $(TEST_GPU_ID)
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
	  RUNNER_REQUIRE_IQ_GATES=gpu $(PYTHON) -m pytest -q -rs --junitxml=.build/ci/metal-iquants.xml tests/test_iquants.py; \
	  $(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/metal-iquants.xml; \
	else \
	  echo "metal i-quant gate skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal i-quant gate skipped: macOS-only backend"
endif

# The fp16 range of the tensor-core operands: a fixture whose FFN activation
# is 1e7 at the ffn_down input (finite in fp32, far past fp16's 65504)
# through the forced tensor-core gate. Every CUDA TC kernel stages each
# token column scaled to fp16's range since 2026-09-14; before that the
# staged operand was Inf and every logit NaN, which the gate now fails
# outright. Runs on any CUDA box (the gate skips itself, and this target
# passes, where there is no device). Metal's tiled path stages activations
# the same way and was the last unscaled one until 2026-09-17 (k_colabsmax
# + the scaled MM_BODY in kernels.metal), so the gate runs on Darwin too.
test-tc-overflow: runner $(TEST_TC_TOL) test-fp16ovf.gguf
	@set -e; \
	./$(TEST_TC_TOL) test-fp16ovf.gguf > tc-overflow.out 2>&1 || { cat tc-overflow.out; exit 1; }; \
	grep -q "tc-tol: ok" tc-overflow.out || { cat tc-overflow.out; exit 1; }; \
	grep -q "ok (skipped)" tc-overflow.out && echo "tc overflow gate: skipped (no CUDA device)" || \
	  { grep -q "TC dispatches: Q8_0=" tc-overflow.out || { cat tc-overflow.out; exit 1; }; echo "tc overflow gate ok"; }

# MiniCPM5 at fixture scale keeps 8 query heads per KV head, a 128-wide head and a 3x FFN.
# Ministral 3 uses a 1,024-wide query over a 768-wide model and scales attention from position 8.
# The Q4_K_M mix uses Q6_K for half the layers' attn_v and ffn_down projections.
# test-tc-tol compares tiled and scalar Metal prefill. Require actual dispatches for each type.
# test-gpu-identity separately compares the scalar route with CPU at the tight bound.
.PHONY: test-metal-mm-tol
MM_Q4KM_PLAN = {"default":"keep","rules":[{"match":"blk.0.attn_v","type":"q6_k"},{"match":"blk.2.attn_v","type":"q6_k"},{"match":"blk.0.ffn_down","type":"q6_k"},{"match":"blk.2.ffn_down","type":"q6_k"},{"match":"blk.","type":"q4_k"},{"match":"token_embd","type":"$(1)"}]}
test-metal-mm-tol: runner $(TEST_TC_TOL) $(TEST_GPU_ID)
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	$(PYTHON) scripts/make-test-model.py test-metal-mm-minicpm5.gguf --n-embd 1024 --heads 8:1 --head-dim 128 --n-ff 3072 --layers 4 > /dev/null; \
	$(PYTHON) scripts/make-test-model.py test-metal-mm-ministral3.gguf --arch mistral3 --mistral3-rope 0.1,8,16,1 --n-embd 768 --heads 16:4 --head-dim 64 --n-ff 2304 --layers 4 > /dev/null; \
	echo '$(call MM_Q4KM_PLAN,q4_k)' > test-metal-mm-minicpm5-q4km.json; \
	echo '$(call MM_Q4KM_PLAN,q6_k)' > test-metal-mm-ministral3-q4km.json; \
	for m in minicpm5 ministral3; do \
	  base=test-metal-mm-$$m; \
	  ./$(RUNNER_EXE) -m $$base.gguf --quantize $$base-q4km.gguf --type-plan $$base-q4km.json > /dev/null 2>&1; \
	  ./$(RUNNER_EXE) -m $$base.gguf --quantize $$base-q8.gguf --quant q8_0 > /dev/null 2>&1; \
	  for q in q4km q8; do \
	    f=$$base-$$q.gguf; \
	    if test "$$q" = q4km; then types="Q4_K Q6_K"; else types="Q8_0"; fi; \
	    ./$(TEST_TC_TOL) $$f > test-metal-mm-tol.out 2>&1 || { cat test-metal-mm-tol.out; exit 1; }; \
	    grep -q "tc-tol: ok" test-metal-mm-tol.out && ! grep -q "ok (skipped)" test-metal-mm-tol.out || \
	      { cat test-metal-mm-tol.out; echo "test-metal-mm-tol: $$f did not run on the device"; exit 1; }; \
	    for t in $$types; do \
	      grep -Eq "tc-b64 +TC dispatches:.* $$t=[1-9]" test-metal-mm-tol.out || \
	        { cat test-metal-mm-tol.out; echo "test-metal-mm-tol: no $$t dispatch on $$f"; exit 1; }; \
	    done; \
	    echo "$$f ($$types)"; grep -E 'tc-b64 +vs scalar-b64' test-metal-mm-tol.out; \
	    $(GPU_ID_TIGHT) ./$(TEST_GPU_ID) $$f > test-metal-mm-tol.out 2>&1 || { cat test-metal-mm-tol.out; exit 1; }; \
	    ! grep -q 'skipped' test-metal-mm-tol.out || { cat test-metal-mm-tol.out; exit 1; }; \
	    echo "$$f identity: $$(tail -1 test-metal-mm-tol.out)"; \
	  done; \
	done
else
	@echo "test-metal-mm-tol: skipped (not a Metal build)"
endif

# CUDA qwen4exp (Qwen3.8-Flash-Next): the device path against the CPU path at
# logit precision on the family fixture, in the three placements the slice
# runs it in. Each arm pins a defect the greedy-64 identity check of
# 2026-10-06 did not see (2026-10-07): the 512-expert fixture pins the eager
# router's expert bound (it selected among the first 256 of 512, on the
# eager path a fused-ineligible expert type forces: the "eager" arm runs it
# through RUNNER_MOE_EAGER=1, the #243 binary flips 3 of 56 there); the forced
# partial split (--gpu-layers 2) pins the boundary hand-off of the wide
# hyper-connection residual (the CPU layers continued from a stale stream);
# device experts and host experts both run; and a 2-slot server on the
# fixture split in two parts must share one device copy (a split GGUF had
# no shared-weights identity, so slot 2 built privately, found no VRAM and
# fell to the CPU: two slots, two answers); and the NextN/MTP head on the
# device must draft the CPU head's logits step for step (same argmax,
# top logit and top-2 gap within reduction-order residue) and leave the
# text identical (RUNNER_MTP_DUMP on the fixture's MTP block, an
# 86-token prompt so the head's queue drains in two tiles), at draft widths
# 2 and 4 set on both sides: the default width is per backend since R3.3.7
# (2 for the NextN head on CUDA, 4 on the CPU), and a width left to the
# defaults compared a 4-wide CPU run with a 2-wide device one (R3.56); and
# the BF16 split-K decode GEMV, on a fixture widened to reach it (512-wide residual,
# BF16 hc mixers: a 2,048-wide mixer input), must launch, stay inside the
# CPU bound, and give the same bytes on a second device run. Skips itself
# without a CUDA device. 2e-5 is reduction-order residue on the fixture
# (measured 4.8e-7).
test-cuda-qwen4exp: runner $(TEST_GPU_ID) $(TEST_CUDA_TEARDOWN) test.gguf
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'cuda' else 1)"; then \
		$(PYTHON) tests/cuda_qwen4_q2.py ./$(RUNNER_EXE); \
		$(PYTHON) scripts/make-test-qwen4exp.py test-qwen4exp.gguf > /dev/null; \
		QWEN4EXP_TEST_EXPERTS=512 $(PYTHON) scripts/make-test-qwen4exp.py test-qwen4exp-512.gguf > /dev/null; \
		for f in test-qwen4exp.gguf test-qwen4exp-512.gguf; do \
		  ./$(RUNNER_EXE) -b 1 -m $$f --score -p "hello world one two three four five six" --gpu off -c 128 2>/dev/null > cuda-q4e-cpu.score; \
		  for arm in "" "--cpu-moe" "--gpu-layers 2" "--gpu-layers 2 --cpu-moe" "eager"; do \
		    E=""; if [ "$$arm" = eager ]; then E="RUNNER_MOE_EAGER=1"; arm=""; fi; \
		    env $$E ./$(RUNNER_EXE) -b 1 -m $$f --score -p "hello world one two three four five six" $$arm -c 128 2>cuda-q4e-gpu.err > cuda-q4e-gpu.score; \
		    [ -n "$$E" ] && arm="eager experts"; \
		    grep -q "CUDA backend" cuda-q4e-gpu.err || { echo "FAIL: $$f [$$arm] did not run on the device"; cat cuda-q4e-gpu.err; exit 1; }; \
		    $(PYTHON) -c "import json,sys; a=json.load(open('cuda-q4e-cpu.score')); b=json.load(open('cuda-q4e-gpu.score')); d=max(abs(x-y) for x,y in zip(a['logprobs'],b['logprobs'])); am=sum(1 for x,y in zip(a['argmax'],b['argmax']) if x!=y); assert len(a['logprobs'])==len(b['logprobs'])==56 and d < 2e-5 and am == 0, (len(a['logprobs']), len(b['logprobs']), d, am); print('%s [%s]: cpu/cuda logprob max diff %.2e, argmax flips %d' % (sys.argv[1], sys.argv[2], d, am))" $$f "$$arm"; \
		  done; \
		done; \
		rm -f cuda-q4e-cpu.score cuda-q4e-gpu.score cuda-q4e-gpu.err test-qwen4exp-512.gguf; \
		./$(TEST_CUDA_TEARDOWN) test.gguf test-qwen4exp.gguf 3; \
		QWEN4EXP_TEST_MTP=1 $(PYTHON) scripts/make-test-qwen4exp.py test-q4e-mtp.gguf > /dev/null; \
		P="hello world one two three four five six seven eight nine ten"; \
		for k in 2 4; do \
		rm -f cuda-q4e-mtp-cpu.dump cuda-q4e-mtp-gpu.dump; \
		RUNNER_MTP_DUMP=cuda-q4e-mtp-cpu.dump ./$(RUNNER_EXE) -m test-q4e-mtp.gguf -p "$$P" -n 24 --temp 0 --gpu off --mtp --draft-k $$k -c 128 > cuda-q4e-mtp-cpu.out 2>/dev/null; \
		for arm in "" "--cpu-moe"; do \
		  rm -f cuda-q4e-mtp-gpu.dump; \
		  RUNNER_MTP_DUMP=cuda-q4e-mtp-gpu.dump ./$(RUNNER_EXE) -m test-q4e-mtp.gguf -p "$$P" -n 24 --temp 0 --mtp --draft-k $$k $$arm -c 128 > cuda-q4e-mtp-gpu.out 2>cuda-q4e-mtp-gpu.err; \
		  grep -q "CUDA backend" cuda-q4e-mtp-gpu.err || { echo "FAIL: --mtp [$$arm --draft-k $$k] did not run on the device"; cat cuda-q4e-mtp-gpu.err; exit 1; }; \
		  $(PYTHON) -c "import sys; a=open('cuda-q4e-mtp-cpu.out','rb').read(); b=open('cuda-q4e-mtp-gpu.out','rb').read(); assert a and a == b, 'generated text differs'; da=[l.split() for l in open('cuda-q4e-mtp-cpu.dump') if l.strip()]; db=[l.split() for l in open('cuda-q4e-mtp-gpu.dump') if l.strip()]; assert len(da) == len(db) > 10, (len(da), len(db)); bad=[(x,y) for x,y in zip(da,db) if x[:3] != y[:3] or x[4] != y[4] or abs(float(x[5])-float(y[5])) > 1e-5 or abs(float(x[7])-float(y[7])) > 1e-5]; assert not bad, 'head logits differ: %s' % bad[:2]; print('mtp head [%s]: %d draft steps, device head == CPU head (argmax, logit and gap within 1e-5), text identical' % (sys.argv[1], len(da)))" "$$arm --draft-k $$k"; \
		done; \
		done; \
		rm -f test-q4e-mtp.gguf cuda-q4e-mtp-*; \
		QWEN4EXP_TEST_EMBD=512 QWEN4EXP_TEST_HC_BF16=1 $(PYTHON) scripts/make-test-qwen4exp.py test-q4e-bf16.gguf > /dev/null; \
		GPU_ID_REQUIRE_SPLITK=1 ./$(TEST_GPU_ID) test-q4e-bf16.gguf; \
		rm -f test-q4e-bf16.gguf; \
		$(PYTHON) scripts/gguf-split.py test-qwen4exp.gguf test-q4e-split 2 > /dev/null; \
		./$(RUNNER_EXE) --serve --port 18840 -m test-q4e-split-00001-of-00002.gguf --parallel 2 -c 256 > cuda-q4e-serve.log 2>&1 & pid=$$!; \
		for i in $$(seq 1 60); do curl -sf http://127.0.0.1:18840/health > /dev/null 2>&1 && break; sleep 1; done; \
		kill $$pid 2>/dev/null; wait $$pid 2>/dev/null || true; \
		grep -q "reusing resident weights" cuda-q4e-serve.log || { echo "FAIL: the second slot of a split GGUF did not share the first slot's device weights"; cat cuda-q4e-serve.log; exit 1; }; \
		echo "split GGUF, 2 slots: device weights shared"; \
		rm -f test-q4e-split-0000?-of-00002.gguf cuda-q4e-serve.log; \
	else echo "cuda qwen4exp gate: skipped (no CUDA device)"; fi

# qwen35moe on CUDA (R4.27 A2): the toy (Gated DeltaNet trunk, routed experts
# and a sigmoid-gated shared expert on every block) at head widths 8, 40, 72
# and 128, and the gated shared expert alone (shexpg), to the CPU's logits at
# 1e-5 of range: free routing and the CPU's routing pinned, batched and one
# token at a time, on the fused, eager and grouped expert routes; then the
# placements by --score (experts on the host, a two-layer split, both) at
# 2e-5 in logprob with no argmax flip, and speculative identity. Skips itself
# without a CUDA device.
# R6.68.25a: with routed experts fused on the device the decode replays its
# graph. Under RUNNER_REQUIRE_GRAPH_CAPTURE (exported for test-cuda-%) a
# capture that fails ends the run and an eager-by-design decode prints why, so
# a fused or grouped arm whose only note is the pinned arm's route replay
# compared captured decode steps to the CPU's logits at 1e-5 (the anchor: the
# CPU forward, itself held to the publisher's reference at admission). The
# eager arm must name its cause, which also proves the switch is on. Then the
# CLI decode: the route line says graph=replay, and its 32 greedy tokens are
# the eager decode's and the CPU's (the toy repeats one token after the
# prompt, so this is the route's smoke; the logits above are the measurement).
test-cuda-qwen35moe: runner $(TEST_GPU_ID) $(TEST_SPEC_ID)
	@set -e; \
	if ! ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'cuda' else 1)"; then \
	  echo "test-cuda-qwen35moe skipped: no CUDA device"; exit 0; fi; \
	$(PYTHON) scripts/make-test-moe.py test-moe-fixture > /dev/null; \
	ORNITH_TEST_MOE=1 $(PYTHON) scripts/make-test-ornith.py test-ornith-moe.gguf > /dev/null; \
	for w in 40 72 128; do \
	  ORNITH_TEST_MOE=1 ORNITH_TEST_STATE=$$w $(PYTHON) scripts/make-test-ornith.py test-ornith-moe-s$$w.gguf > /dev/null; done; \
	for f in test-moe-fixture.shexpg.gguf test-ornith-moe.gguf test-ornith-moe-s40.gguf \
	         test-ornith-moe-s72.gguf test-ornith-moe-s128.gguf; do \
	  for E in "" RUNNER_MOE_EAGER=1 RUNNER_MOE_GROUPED=1; do \
	    for a in "" "0 1"; do \
	      env $$E GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f $$a > test-cuda-qwen35moe.out 2>&1 || { cat test-cuda-qwen35moe.out; exit 1; }; \
	      if grep -q 'skipped' test-cuda-qwen35moe.out; then cat test-cuda-qwen35moe.out; \
	        echo "test-cuda-qwen35moe: $$f did not run on the device"; exit 1; fi; \
	      grep -q 'routing pin:.* 0 of them' test-cuda-qwen35moe.out || { cat test-cuda-qwen35moe.out; \
	        echo "test-cuda-qwen35moe: $$f [$$E $$a] has no pinned arm, or the pin differed"; exit 1; }; \
	      if [ "$$E" = RUNNER_MOE_EAGER=1 ]; then \
	        grep -q 'decode graph off by design: MoE routing read back' test-cuda-qwen35moe.out || { \
	          grep 'off by design' test-cuda-qwen35moe.out; echo "test-cuda-qwen35moe: $$f [$$E $$a]: the eager MoE decode did not name its cause (is RUNNER_REQUIRE_GRAPH_CAPTURE set?)"; exit 1; }; \
	      elif grep 'decode graph off by design' test-cuda-qwen35moe.out | grep -qv 'RUNNER_MOE_REPLAY'; then \
	        grep 'off by design' test-cuda-qwen35moe.out; echo "test-cuda-qwen35moe: $$f [$${E:-fused} $$a]: the free-routing decode did not replay its graph"; exit 1; \
	      fi; \
	      echo "$$f [$${E:-fused}$${a:+, one token at a time}]: $$(grep 'routing pin' test-cuda-qwen35moe.out | sed 's/^ *//'); $$(tail -1 test-cuda-qwen35moe.out)"; \
	    done; \
	  done; \
	  ./$(TEST_SPEC_ID) $$f | tail -1 | grep -q 'ok (gpu' || { ./$(TEST_SPEC_ID) $$f; exit 1; }; \
	done; \
	P="hello world one two three four five six"; \
	./$(RUNNER_EXE) -b 1 -m test-ornith-moe-s40.gguf --score -p "$$P" --gpu off -c 128 2>/dev/null > cuda-q35m-cpu.score; \
	for arm in "" "--cpu-moe" "--gpu-layers 2" "--gpu-layers 2 --cpu-moe"; do \
	  ./$(RUNNER_EXE) -b 1 -m test-ornith-moe-s40.gguf --score -p "$$P" $$arm -c 128 2>cuda-q35m-gpu.err > cuda-q35m-gpu.score; \
	  grep -q "CUDA backend" cuda-q35m-gpu.err || { echo "FAIL: [$$arm] did not run on the device"; cat cuda-q35m-gpu.err; exit 1; }; \
	  $(PYTHON) -c "import json,sys; a=json.load(open('cuda-q35m-cpu.score')); b=json.load(open('cuda-q35m-gpu.score')); d=max(abs(x-y) for x,y in zip(a['logprobs'],b['logprobs'])); am=sum(1 for x,y in zip(a['argmax'],b['argmax']) if x!=y); assert len(a['logprobs'])==len(b['logprobs'])>0 and d < 2e-5 and am == 0, (len(a['logprobs']), len(b['logprobs']), d, am); print('test-ornith-moe-s40.gguf [%s]: cpu/cuda logprob max diff %.2e, argmax flips %d' % (sys.argv[1] or 'all on device', d, am))" "$$arm"; \
	done; \
	for f in test-ornith-moe.gguf test-ornith-moe-s40.gguf test-ornith-moe-s72.gguf test-ornith-moe-s128.gguf; do \
	  ./$(RUNNER_EXE) -m $$f -p "$$P" -n 32 --temp 0 --ignore-eos --gpu off -c 128 > cuda-q35m-cpu.out 2>/dev/null; \
	  RUNNER_CUDA_GRAPH_OFF=1 ./$(RUNNER_EXE) -m $$f -p "$$P" -n 32 --temp 0 --ignore-eos -c 128 > cuda-q35m-eager.out 2>/dev/null; \
	  RUNNER_DEBUG_ROUTE=1 ./$(RUNNER_EXE) -m $$f -p "$$P" -n 32 --temp 0 --ignore-eos -c 128 > cuda-q35m-graph.out 2> cuda-q35m-graph.err || { cat cuda-q35m-graph.err; exit 1; }; \
	  grep -a ' rows=1 ' cuda-q35m-graph.err | grep -q 'graph=replay' || { grep -a 'rows=1 \|off by design' cuda-q35m-graph.err; \
	    echo "FAIL: $$f: the decode did not replay a captured graph"; exit 1; }; \
	  $(PYTHON) -c "import sys; a, b, c = (open(p, 'rb').read() for p in sys.argv[1:]); sys.exit(0 if a and a == b == c else 1)" \
	    cuda-q35m-graph.out cuda-q35m-eager.out cuda-q35m-cpu.out || { \
	    echo "FAIL: $$f: the replayed decode's tokens differ from the eager decode's or the CPU's"; exit 1; }; \
	  echo "$$f: decode replays its graph, 32 greedy tokens identical to the eager decode's and the CPU's"; \
	done; \
	rm -f cuda-q35m-cpu.score cuda-q35m-gpu.score cuda-q35m-gpu.err cuda-q35m-cpu.out cuda-q35m-eager.out cuda-q35m-graph.out cuda-q35m-graph.err; \
	echo "test-cuda-qwen35moe: ok"

# CUDA NVFP4 (ModelOpt two-level export): the device kernels and the companion
# scale in their tails against the CPU seam. Token identity on a generated
# fixture and on any real NVFP4 file named in NVFP4_MODEL, logprob agreement
# to reduction-order residue, and proof the device actually ran the layers.
# The generated fixture's residue is 9.6e-7 and is held to 1e-4: at the 2e-2
# a real file needs, the norm's eps dropped (4.1e-3), the FFN activation
# swapped (8.4e-3) and K left unrotated (7.9e-3) all passed (R3.25 CUDA half).
# Skips itself on a box whose --caps report no CUDA device.
test-cuda-nvfp4: runner
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'cuda' else 1)"; then \
		$(PYTHON) scripts/make-test-model.py test-nvfp4.gguf --quant nvfp4 > /dev/null; \
		for f in test-nvfp4.gguf $(NVFP4_MODEL); do \
		  ./$(RUNNER_EXE) -m $$f -p "The capital of France is" -n 16 --temp 0 --gpu off > cuda-nvfp4-cpu.out 2>/dev/null; \
		  ./$(RUNNER_EXE) -m $$f -p "The capital of France is" -n 16 --temp 0 --gpu auto --transcript cuda-nvfp4-gpu.json > cuda-nvfp4-gpu.out 2>cuda-nvfp4-gpu.err; \
		  $(PYTHON) -c "import sys; a=open('cuda-nvfp4-cpu.out','rb').read(); b=open('cuda-nvfp4-gpu.out','rb').read(); sys.exit(0 if a == b and a else 1)" || { echo "FAIL: $$f CPU and CUDA tokens differ"; cat cuda-nvfp4-cpu.out; echo; cat cuda-nvfp4-gpu.out; echo; exit 1; }; \
		  $(PYTHON) -c "import json,sys; p=json.load(open('cuda-nvfp4-gpu.json'))['profile']; assert p['gpu_layers'] > 0, 'CUDA declined ' + sys.argv[1]" $$f; \
		  ./$(RUNNER_EXE) -m $$f --score -p "The capital of France is Paris, and the runner trains the model on hardware you own." --gpu off 2>/dev/null > cuda-nvfp4-cpu.score; \
		  ./$(RUNNER_EXE) -m $$f --score -p "The capital of France is Paris, and the runner trains the model on hardware you own." --gpu auto 2>/dev/null > cuda-nvfp4-gpu.score; \
		  $(PYTHON) -c "import json,sys; a=json.load(open('cuda-nvfp4-cpu.score'))['logprobs']; b=json.load(open('cuda-nvfp4-gpu.score'))['logprobs']; d=max(abs(x-y) for x,y in zip(a,b)); assert len(a)==len(b)>3 and d < (1e-4 if sys.argv[1] == 'test-nvfp4.gguf' else 2e-2), (len(a), len(b), d); print(sys.argv[1], 'cpu/cuda logprob max diff %.2e over %d positions' % (d, len(a)))" $$f; \
		done; \
		echo "cuda nvfp4 ok"; \
	else \
		echo "cuda nvfp4 smoke skipped: no CUDA device reported by --caps"; \
	fi

# The recurrent hybrids on CUDA (R3.25 CUDA half): no other CUDA gate holds
# the Mamba-2 scan, the gated norm or the Gated DeltaNet mixer to the CPU's
# logits, and the D skip dropped from the scan passed all of them. These are
# test-metal-mamba2's and test-metal-qwen35's fixtures at their 1e-5 (CUDA
# residue 1.2e-8 to 5.2e-7; the dropped D skip 8.2e-4 on test-m2-s40-g1).
# Skips itself on a box whose --caps report no CUDA device.
test-cuda-hybrids: runner $(TEST_GPU_ID) test-ornith.gguf
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'cuda' else 1)"; then \
	  for c in 40:1 72:2 128:2; do w=$${c%%:*}; gr=$${c##*:}; \
	    HYBRID_TEST_AMP=1 HYBRID_TEST_STATE=$$w HYBRID_TEST_GROUPS=$$gr \
	      $(PYTHON) scripts/make-test-hybrid.py test-m2-s$$w-g$$gr --dense --rope > /dev/null; done; \
	  $(PYTHON) scripts/make-test-nemotron.py test-m2-nemotron > /dev/null; \
	  for w in 40 72 128; do \
	    ORNITH_TEST_STATE=$$w $(PYTHON) scripts/make-test-ornith.py test-ornith-s$$w.gguf > /dev/null; done; \
	  for f in test-m2-s40-g1.gguf test-m2-s72-g2.gguf test-m2-s128-g2.gguf test-m2-nemotron.gguf \
	           test-ornith.gguf test-ornith-s40.gguf test-ornith-s72.gguf test-ornith-s128.gguf; do \
	    GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f > test-cuda-hybrids.out 2>&1 || { cat test-cuda-hybrids.out; exit 1; }; \
	    if grep -q 'skipped' test-cuda-hybrids.out; then cat test-cuda-hybrids.out; \
	      echo "test-cuda-hybrids: $$f did not run on the device"; exit 1; fi; \
	    echo "$$f: $$(tail -1 test-cuda-hybrids.out)"; \
	  done; \
	  echo "cuda hybrids ok"; \
	else \
	  echo "cuda hybrids skipped: no CUDA device reported by --caps"; \
	fi

# olmo2 on CUDA (R4.50.5): post-norm-only blocks (no attention or MLP pre-norm,
# each branch's output normed), one RMS norm over the whole q and k projections,
# OLMo 3's sliding window on 3 of every 4 layers at the global base and YaRN on
# the full layers. scripts/make-test-olmo2.py's fixtures (OLMo 3, OLMo 2 with
# --plain, --gqa, and the 32-wide heads of --head-dim 32 with and without
# --gqa) held to the CPU by gpu-identity at 1e-5: prefill batch 32 and 1, a
# partial offload (2 of 4 layers); and with f32 KV rows in both arms at 1e-6,
# where the healthy residue is 7e-8 to 8e-8 (the f16 rows' rounding takes it to
# 1.9e-6 to 7.9e-6, the residue Metal measured too). Then the microbatch and
# speculative verify identities. Measured (R4.50.5, sm_120): the QK norm taken
# per head, the K norm dropped, a norm read at the wrong place, the sliding
# window dropped, and the sliding layers rotated with the full layers' YaRN
# table or magnitude each fail it, at 247x the bound and more.
# The compact KV caches run where they engage: q8 and k8v4 need a head width a
# multiple of 32 (at 16 the load keeps f16 with a note), fp4 one of 16. An arm
# whose cache did not engage FAILS: gpu-identity checks the load took it, and a
# 'keeping f16' note fails here. Each at prefill batch 32, 7 and 1, the CPU
# arm's two paths: gpu-identity calls the model without the engine's
# prefill_pass, so at MV_SMALL_BATCH (8) columns or more its products take the
# f32 tile, and below it the native dot.
# On these toys a compact cache turns any reassociation of the K and V products
# into a whole code step: h32's q8 rows moved the CPU's own logits by 6.25e-5 of
# range between batch 32 and 7, and gqa's fp4 rows by 3.19e-5, so from 11-24
# those two arms held 1e-3. Since R6.161.1 the device is judged against a CPU
# replay that takes the device's code at each rounding straddle (the harness's
# straddle stage, tests/kv_straddle.h), so a code step that is a straddle no
# longer reaches the logits, and every arm holds 1e-5.
# Skips itself on a box whose --caps report no CUDA device.
OLMO2_ID_RUN = > test-cuda-olmo2.out 2>&1 || { cat test-cuda-olmo2.out; echo "test-cuda-olmo2: $$f ($$what) FAILED"; exit 1; }; \
	  if grep -q 'skipped\|cpu,\|keeping f16' test-cuda-olmo2.out; then cat test-cuda-olmo2.out; \
	    echo "test-cuda-olmo2: $$f ($$what) did not run on the device, or not with its KV cache"; exit 1; fi; \
	  echo "$$f ($$what): $$(tail -1 test-cuda-olmo2.out)"
# file:cache:bound, the compact KV caches' arms
OLMO2_KV_ARMS = h32:q8:1e-5 h32:k8v4:1e-5 h32-gqa:q8:1e-5 h32-gqa:k8v4:1e-5 h32-gqa:fp4:1e-5 \
                gqa:fp4:1e-5 olmo3:fp4:1e-5
test-cuda-olmo2: runner $(TEST_GPU_ID) $(TEST_BATCH_ID) $(TEST_SPEC_ID)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'cuda' else 1)"; then \
	  $(PYTHON) scripts/make-test-olmo2.py test-cuda-olmo2-olmo3.gguf > /dev/null; \
	  $(PYTHON) scripts/make-test-olmo2.py test-cuda-olmo2-plain.gguf --plain > /dev/null; \
	  $(PYTHON) scripts/make-test-olmo2.py test-cuda-olmo2-gqa.gguf --gqa > /dev/null; \
	  $(PYTHON) scripts/make-test-olmo2.py test-cuda-olmo2-h32.gguf --head-dim 32 > /dev/null; \
	  $(PYTHON) scripts/make-test-olmo2.py test-cuda-olmo2-h32-gqa.gguf --head-dim 32 --gqa > /dev/null; \
	  for x in olmo3 plain gqa h32 h32-gqa; do f=test-cuda-olmo2-$$x.gguf; \
	    what="prefill batch 32"; GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f 0 32 $(OLMO2_ID_RUN); \
	    what="prefill batch 1"; GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f 0 1 $(OLMO2_ID_RUN); \
	    what="2 of 4 layers on the device"; GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f 2 32 $(OLMO2_ID_RUN); \
	    what="f32 KV rows at 1e-6"; GPU_ID_KV=f32 GPU_ID_LIMIT=1e-6 ./$(TEST_GPU_ID) $$f 0 32 $(OLMO2_ID_RUN); \
	    what="microbatch"; ./$(TEST_BATCH_ID) $$f $(OLMO2_ID_RUN); \
	    what="speculative verify"; ./$(TEST_SPEC_ID) $$f $(OLMO2_ID_RUN); \
	  done; \
	  for arm in $(OLMO2_KV_ARMS); do \
	    x=$${arm%%:*}; r=$${arm#*:}; kv=$${r%%:*}; lim=$${r#*:}; f=test-cuda-olmo2-$$x.gguf; \
	    for nb in 32 7 1; do \
	      what="KV $$kv at $$lim, prefill batch $$nb"; GPU_ID_KV=$$kv GPU_ID_LIMIT=$$lim ./$(TEST_GPU_ID) $$f 0 $$nb $(OLMO2_ID_RUN); \
	    done; \
	  done; \
	  rm -f test-cuda-olmo2*.gguf test-cuda-olmo2.out; \
	  echo "cuda olmo2 ok"; \
	else \
	  echo "cuda olmo2 skipped: no CUDA device reported by --caps"; \
	fi

# The wide-head tensor-core prefill attention (R3.6.3.1, k_attn_tcw) against
# the CPU on fixtures with 256- and 512-wide heads (make-test-model.py
# --head-dim; four query heads on two KV heads, and 24 on 2 at 256 wide, the
# G = 12 grouping of Qwen3.8-Flash-Next that leaves a 16-row block 12 heads of
# one token), forced on with RUNNER_CUDA_ATTN_TC_WIDE=1 since the fixtures are
# not gemma-4 E-series. The route record must say attn_wide=on, so the
# identity bound is the kernel's. Then deepseek2's absorbed MLA row
# (--mla-wide: 16 heads on one 576-wide [k_pe | latent] row) through
# k_attn_tcw_mla (R3.32), its dispatch counted, at 512 tokens.
test-cuda-attn-wide: runner $(TEST_GPU_ID)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'cuda' else 1)"; then \
	  for c in 256:4:2 512:4:2 256:24:2; do \
	    w=$${c%%:*}; h=$${c#*:}; h=$$(echo $$h | tr : x); \
	    $(PYTHON) scripts/make-test-model.py --head-dim $$w --heads $${c#*:} test-attn-wide-$$w-$$h.gguf > /dev/null; \
	    RUNNER_CUDA_ATTN_TC_WIDE=1 ./$(RUNNER_EXE) -m test-attn-wide-$$w-$$h.gguf --gpu auto --score \
	      -p "the quick brown fox jumps over the lazy dog and keeps running past the mill" 2> /dev/null | \
	      $(PYTHON) -c "import json,sys; d=json.load(sys.stdin)['score_route']['backend_detail']; \
	      sys.exit(0 if ' attn_wide=on ' in d else 'test-cuda-attn-wide: no attn_wide=on in ' + d)"; \
	    RUNNER_CUDA_ATTN_TC_WIDE=1 GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) test-attn-wide-$$w-$$h.gguf > test-cuda-attn-wide.out 2>&1 || \
	      { cat test-cuda-attn-wide.out; exit 1; }; \
	    if grep -q 'skipped' test-cuda-attn-wide.out; then cat test-cuda-attn-wide.out; \
	      echo "test-cuda-attn-wide: head_dim $$w heads $$h did not run on the device"; exit 1; fi; \
	    echo "head_dim $$w heads $$h: $$(grep 'mean range' test-cuda-attn-wide.out | sed 's/^ *//')"; \
	  done; \
	  $(PYTHON) scripts/make-test-model.py --arch deepseek2 --mla-wide test-attn-wide-mla.gguf > /dev/null; \
	  RUNNER_CUDA_ATTN_TC_WIDE=1 ./$(RUNNER_EXE) -m test-attn-wide-mla.gguf --gpu auto --bench-json 2> /dev/null | \
	    $(PYTHON) -c "import json,sys; r=json.loads(next(l for l in sys.stdin if l.startswith('{')))['route']; \
	    sys.exit(0 if ' attn_wide=on ' in r['backend_detail'] and r['kernels']['cuda_attn_tcw_mla'] > 0 \
	    else 'test-cuda-attn-wide: k_attn_tcw_mla did not run on the absorbed MLA fixture')"; \
	  RUNNER_CUDA_ATTN_TC_WIDE=1 GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) test-attn-wide-mla.gguf 99 32 512 > test-cuda-attn-wide.out 2>&1 || \
	    { cat test-cuda-attn-wide.out; exit 1; }; \
	  echo "absorbed MLA 576 (k_attn_tcw_mla): $$(grep 'mean range' test-cuda-attn-wide.out | sed 's/^ *//')"; \
	  echo "cuda attn-wide ok"; \
	else \
	  echo "cuda attn-wide skipped: no CUDA device reported by --caps"; \
	fi

test-metal-gemma4-moe: runner
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		$(PYTHON) scripts/make-test-moe.py test-moe-fixture; \
		./$(RUNNER_EXE) -m test-moe-fixture.gemma4-moe.gguf -p "hello world" -n 8 --temp 0 --gpu off > metal-gemma4-moe-cpu.out 2>/dev/null; \
		env RUNNER_METAL_MM=0 RUNNER_METAL_ATTN_COOP=0 RUNNER_METAL_MV=0 RUNNER_METAL_MOE_MM=0 ./$(RUNNER_EXE) -m test-moe-fixture.gemma4-moe.gguf -p "hello world" -n 8 --temp 0 --gpu auto > metal-gemma4-moe-gpu.out 2> metal-gemma4-moe-gpu.err; \
		cmp -s metal-gemma4-moe-cpu.out metal-gemma4-moe-gpu.out; \
		grep -q "Metal backend" metal-gemma4-moe-gpu.err; \
		echo "metal gemma4 MoE ok"; \
	else \
		echo "metal gemma4 MoE smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal gemma4 MoE smoke skipped: macOS-only backend"
endif

test-metal-gemma4-hetero: runner
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		$(PYTHON) scripts/make-test-model.py --gemma4-hetero test-g4h.gguf; \
		./$(RUNNER_EXE) -m test-g4h.gguf -p "hello world" -n 8 --temp 0 --gpu off > metal-g4h-dense-cpu.out 2>/dev/null; \
		env RUNNER_METAL_MM=0 RUNNER_METAL_ATTN_COOP=0 RUNNER_METAL_MV=0 RUNNER_METAL_MOE_MM=0 ./$(RUNNER_EXE) -m test-g4h.gguf -p "hello world" -n 8 --temp 0 --gpu auto > metal-g4h-dense-gpu.out 2> metal-g4h-dense-gpu.err; \
		cmp -s metal-g4h-dense-cpu.out metal-g4h-dense-gpu.out; \
		grep -q "Metal backend" metal-g4h-dense-gpu.err; \
		$(PYTHON) scripts/make-test-moe.py test-moe-fixture; \
		./$(RUNNER_EXE) -m test-moe-fixture.gemma4-moe-hetero.gguf -p "hello world" -n 8 --temp 0 --gpu off > metal-g4h-moe-cpu.out 2>/dev/null; \
		env RUNNER_METAL_MM=0 RUNNER_METAL_ATTN_COOP=0 RUNNER_METAL_MV=0 RUNNER_METAL_MOE_MM=0 ./$(RUNNER_EXE) -m test-moe-fixture.gemma4-moe-hetero.gguf -p "hello world" -n 8 --temp 0 --gpu auto > metal-g4h-moe-gpu.out 2> metal-g4h-moe-gpu.err; \
		cmp -s metal-g4h-moe-cpu.out metal-g4h-moe-gpu.out; \
		grep -q "Metal backend" metal-g4h-moe-gpu.err; \
		echo "metal gemma4 heterogeneous ok"; \
	else \
		echo "metal gemma4 hetero smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal gemma4 hetero smoke skipped: macOS-only backend"
endif

# Big-model Metal identity. The fixture gates above prove the gemma4/gpt-oss
# MoE wiring at sub-1 MiB geometry; they cannot prove the kernels at real
# expert-bundle geometry. On 2026-08-31 a real artifact diverged on a host
# where every fixture gate passed (the 2026-08-31 record is archived in Shade
# under research/runner-engine/archive/runner-docs-2026-10-13b/). Opt-in by path, so a
# checkout without weights stays green:
#   make test-metal-bigmodel BIGMODEL=models/gpt-oss-20b-MXFP4.gguf
# The prompt matters. A raw completion fed to an instruction-tuned model can
# walk into a degenerate loop where adjacent logits tie, and token identity
# there measures chaos rather than correctness: gemma-4-26B-A4B on
# "The capital of France is" diverges at token 14 on a near-tie, and the CPU
# arm disagrees with ITSELF on the same prompt under --kv q8. Default to a
# realistic instruction, override for a specific investigation.
BIGMODEL ?=
BIGPROMPT ?= Explain photosynthesis in two sentences.
test-metal-bigmodel: runner
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if [ -z "$(BIGMODEL)" ]; then \
		echo "metal big-model identity skipped: set BIGMODEL=<path.gguf>"; \
	elif [ ! -f "$(BIGMODEL)" ]; then \
		echo "metal big-model identity skipped: $(BIGMODEL) not found"; \
	elif ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		./$(RUNNER_EXE) -m "$(BIGMODEL)" -p "$(BIGPROMPT)" -n 32 --temp 0 --gpu off > metal-bigmodel-cpu.out 2>/dev/null; \
		env RUNNER_METAL_MM=0 RUNNER_METAL_ATTN_COOP=0 RUNNER_METAL_MV=0 RUNNER_METAL_MOE_MM=0 \
		  ./$(RUNNER_EXE) -m "$(BIGMODEL)" -p "$(BIGPROMPT)" -n 32 --temp 0 --gpu auto > metal-bigmodel-gpu.out 2>/dev/null; \
		if cmp -s metal-bigmodel-cpu.out metal-bigmodel-gpu.out; then \
			echo "metal big-model identity ok: $(BIGMODEL)"; \
		else \
			echo "FAIL: CPU/Metal divergence on $(BIGMODEL)"; \
			echo "  cpu: $$(head -c 120 metal-bigmodel-cpu.out)"; \
			echo "  gpu: $$(head -c 120 metal-bigmodel-gpu.out)"; \
			exit 1; \
		fi; \
	else \
		echo "metal big-model identity skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal big-model identity skipped: macOS-only backend"
endif

# Grouped-MMA MoE prefill (RUNNER_METAL_MOE_MM): stages operands in half and reassociates the
# k-sum, so its contract is the tolerance bound, not byte identity — the
# same deal dense RUNNER_METAL_MM already has. The gate runs the full-model
# identity bound with the feature engaged (engagement grep keeps it
# non-vacuous) plus a greedy smoke that must complete coherently.
# The test-gpu-identity leg below pins RUNNER_METAL_MOE_MM=0 inside the tool
# (the grouped path is not byte-identical by design), so it measures the
# matvec path on the MoE fixture; the grouped path answers to the byte
# comparison at fixture scale and to TEST_MOE_MM_AB, including the
# half-staged twins on the fp16-overflow fixture (2026-09-17).
test-metal-moe-mm: runner $(TEST_GPU_ID) $(TEST_MOE_MM_AB) test-moe-fixture.gptoss-mxfp4.gguf
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ! ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
	  echo "metal moe grouped-mma: SKIP (no Metal device)"; exit 0; fi; \
	RUNNER_METAL_MOE_MM=1 ./$(RUNNER_EXE) -m test-moe-fixture.gptoss-mxfp4.gguf \
	  -p "The quick brown fox jumps over the lazy dog again" -n 16 -b 32 \
	  --temp 0 > moe-mm.out 2> moe-mm.err; \
	grep -q "grouped-MMA prefill kernels on" moe-mm.err || { \
	  echo "FAIL: grouped-MMA never engaged — vacuous"; exit 1; }; \
	RUNNER_METAL_MOE_MM=0 ./$(RUNNER_EXE) -m test-moe-fixture.gptoss-mxfp4.gguf \
	  -p "The quick brown fox jumps over the lazy dog again" -n 16 -b 32 \
	  --temp 0 > moe-mm-ref.out 2>/dev/null; \
	cmp -s moe-mm.out moe-mm-ref.out || { \
	  echo "FAIL: grouped-MMA diverges from the matvec path at fixture scale"; \
	  echo "  (empirically byte-identical there: values are small enough that"; \
	  echo "  the half staging rounds losslessly. A legitimate future change"; \
	  echo "  that alters this prints THIS message — recalibrate consciously,"; \
	  echo "  do not delete the leg: it is what catches a wrong scale or a"; \
	  echo "  misrouted column, which the fixture-scale identity bound cannot.)"; \
	  exit 1; }; \
	RUNNER_METAL_MOE_MM=1 ./$(TEST_GPU_ID) test-moe-fixture.gptoss-mxfp4.gguf || { \
	  echo "FAIL: the MoE fixture breaches the identity bound on the matvec path"; exit 1; }; \
	./$(TEST_MOE_MM_AB) test-moe-fixture.gptoss-mxfp4.gguf || { \
	  echo "FAIL: grouped-MMA fails the house fidelity bar at fixture scale"; exit 1; }; \
	$(PYTHON) scripts/make-test-moe.py test-moe-ovf --act-fp16-overflow > /dev/null; \
	./$(RUNNER_EXE) -m test-moe-ovf.moe1.gguf --quantize test-moe-ovf.moe1-q8 --quant q8_0 > /dev/null 2>&1; \
	mv -f test-moe-ovf.moe1-q8 test-moe-ovf.moe1-q8.gguf 2>/dev/null || true; \
	RUNNER_METAL_MOE_MM=half ./$(TEST_MOE_MM_AB) test-moe-ovf.moe1-q8.gguf half > moe-mmh-ovf.out 2>&1 || { \
	  cat moe-mmh-ovf.out; echo "FAIL: the half-staged expert GEMM fails the house bar on the fp16-overflow fixture"; \
	  echo "  (unscaled staging read <unk> for every token here, 0/24 top-1)"; exit 1; }; \
	grep -q "half-staged" moe-mmh-ovf.out || { \
	  echo "FAIL: the half-staged twins never engaged on the overflow fixture, vacuous"; exit 1; }; \
	echo "  metal moe grouped-mma ok (engaged, fixture-identical, house bar held; half twins finite past fp16 range)"; \
	rm -f moe-mm.out moe-mm-ref.out moe-mm.err moe-mmh-ovf.out test-moe-ovf.*.gguf
else
	@echo "metal moe grouped-mma: SKIP (macOS-only backend)"
endif

# Decode fusion (RUNNER_METAL_FUSE): rope+store, add+norm and MoE
# gate+up+act each fold into one dispatch on the decode path, and every one
# of them claims BYTE IDENTITY against the unfused kernels — so that is the
# gate, across the architecture roster (dense, swa, E-series, gpt-oss MoE
# with biases and swiglu_oai, q8-requantized experts), with the engagement
# grep keeping a fallen-back build from passing on self-agreement.
# test-swa.gguf and test-es.gguf are otherwise generated inside the metal-swa
# and metal-eseries recipes, which leaves standalone `make test-metal-fuse`
# with a prerequisite and no rule. Neither of those recipes runs in `make
# test`, so on a fresh tree test-es.gguf never existed at all and `make test`
# stopped here with "No rule to make target test-es.gguf".
test-swa.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --arch qwen3 --swa 8,2 test-swa.gguf

# The E-series fixture the fuse roster (and the sanitizer fixture list in
# tests/test_hostile_geometry.py) names by that exact path: shared_kv=3,
# ple_dim=16, the richest of the three configs test-metal-eseries sweeps and
# the one that recipe used to leave behind as its last iteration. The eseries
# loop now writes its own scratch file, so this rule is the only producer of
# test-es.gguf and its config cannot silently change under the fuse gate.
test-es.gguf: scripts/make-test-model.py $(GGUF_FIXTURE_LIB)
	$(PYTHON) scripts/make-test-model.py --eseries 3,16 test-es.gguf

# The fixture prerequisites are macOS-only: on Linux the recipe body is a
# skip line, and naming Darwin fixtures as prerequisites there stops the
# whole `make test` with "No rule to make target" instead of skipping.
ifeq ($(BUILD_OS),Darwin)
TEST_METAL_FUSE_DEPS = test-swa.gguf test-es.gguf test-moe-fixture.gptoss-mxfp4.gguf test-moe-fixture.gemma4-moe.gguf test-qk.gguf test-qkw.gguf
else
TEST_METAL_FUSE_DEPS =
endif
test-metal-fuse: runner $(TEST_METAL_FUSE_DEPS)
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ! ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
	  echo "metal decode fusion: SKIP (no Metal device)"; exit 0; fi; \
	prompt="The quick brown fox jumps over the lazy dog"; \
	./$(RUNNER_EXE) -m test-moe-fixture.moe4.gguf \
	  --quantize test-moe-fixture.moe4-q8.gguf --quant q8_0 >/dev/null 2>&1; \
	for f in test.gguf test-swa.gguf test-es.gguf \
	         test-moe-fixture.gptoss-mxfp4.gguf \
	         test-moe-fixture.moe4-q8.gguf \
	         test-moe-fixture.gemma4-moe.gguf; do \
	  RUNNER_METAL_FUSE=0 ./$(RUNNER_EXE) -m $$f -p "$$prompt" -n 24 \
	    --temp 0 > fuse-off.out 2>/dev/null; \
	  ./$(RUNNER_EXE) -m $$f -p "$$prompt" -n 24 --temp 0 \
	    > fuse-on.out 2> fuse-on.err; \
	  grep -q "decode fusion on" fuse-on.err || { \
	    echo "FAIL: $$f never dispatched a fused kernel — vacuous"; exit 1; }; \
	  cmp -s fuse-off.out fuse-on.out || { \
	    echo "FAIL: $$f fused decode differs from unfused"; exit 1; }; \
	  echo "  metal decode fusion ok ($$f, byte-identical)"; \
	done; \
	RUNNER_METAL_FUSE=0 ./$(RUNNER_EXE) -m test-moe-fixture.moe4-q8.gguf \
	  --score -p "$$prompt $$prompt $$prompt" > fuse-sc-off.json 2>/dev/null; \
	./$(RUNNER_EXE) -m test-moe-fixture.moe4-q8.gguf \
	  --score -p "$$prompt $$prompt $$prompt" > fuse-sc-on.json 2>/dev/null; \
	$(PYTHON) scripts/score_record.py fuse-sc-off.json fuse-sc-on.json || { \
	  echo "FAIL: fused teacher-forced logprobs differ from unfused"; exit 1; }; \
	echo "  metal decode fusion ok (score logprobs byte-identical)"; \
	./$(RUNNER_EXE) -m test-qk.gguf \
	  --quantize test-qk-q8.gguf --quant q8_0 >/dev/null 2>&1; \
	./$(RUNNER_EXE) -m test-qkw.gguf \
	  --quantize test-qkw-q4k.gguf --quant q4_k >/dev/null 2>&1; \
	./$(RUNNER_EXE) -m test-qkw.gguf \
	  --quantize test-qkw-q6k.gguf --quant q6_k >/dev/null 2>&1; \
	./$(RUNNER_EXE) -m test-moe-fixture.moe4.gguf \
	  --quantize test-moe-fixture.moe4-q4.gguf --quant q4_0 >/dev/null 2>&1; \
	for spec in "test-qk-q8.gguf:(q8_0)" "test-qkw-q4k.gguf:(q4_k)" \
	            "test-qkw-q6k.gguf:(q6_k)" \
	            "test-moe-fixture.moe4-q4.gguf:(q4_0)"; do \
	  f=$${spec%%:*}; want=$${spec##*:}; \
	  RUNNER_METAL_MV=0 RUNNER_METAL_FUSE=0 ./$(RUNNER_EXE) -m $$f -p "$$prompt" -n 24 \
	    --temp 0 > fuse-off.out 2>/dev/null; \
	  RUNNER_METAL_MV=0 RUNNER_METAL_FRONT=all ./$(RUNNER_EXE) -m $$f -p "$$prompt" -n 24 \
	    --temp 0 > fuse-on.out 2> fuse-on.err; \
	  grep -qF "attention front on $$want" fuse-on.err || { \
	    echo "FAIL: $$f never engaged the $$want front kernel — vacuous"; \
	    exit 1; }; \
	  cmp -s fuse-off.out fuse-on.out || { \
	    echo "FAIL: $$f front-fused decode differs from unfused"; exit 1; }; \
	  echo "  attention front ok ($$f $$want, byte-identical)"; \
	done; \
	./$(RUNNER_EXE) -m test-moe-fixture.moe4-q4.gguf -p "$$prompt" -n 4 \
	  --temp 0 2> fuse-on.err >/dev/null; \
	grep -qF "attention front on (q4_0)" fuse-on.err || { \
	  echo "FAIL: MoE fixture no longer front-admitted by DEFAULT"; exit 1; }; \
	RUNNER_METAL_MV=0 RUNNER_METAL_FUSE=0 ./$(RUNNER_EXE) -m test-qkw-q4k.gguf \
	  --score -p "$$prompt $$prompt $$prompt" > fuse-sc-off.json 2>/dev/null; \
	RUNNER_METAL_MV=0 RUNNER_METAL_FRONT=all ./$(RUNNER_EXE) -m test-qkw-q4k.gguf \
	  --score -p "$$prompt $$prompt $$prompt" > fuse-sc-on.json 2>/dev/null; \
	$(PYTHON) scripts/score_record.py fuse-sc-off.json fuse-sc-on.json || { \
	  echo "FAIL: front (q4_k+qk-norm) teacher-forced logprobs differ"; exit 1; }; \
	echo "  attention front ok (qk-norm score logprobs byte-identical)"; \
	for spec in "test-moe-fixture.moe4-q4.gguf:" "test-qkw-q6k.gguf:all" \
	            "test-moe-fixture.gptoss-mxfp4.gguf:"; do \
	  f=$${spec%%:*}; fr=$${spec##*:}; \
	  RUNNER_METAL_FUSE=0 ./$(RUNNER_EXE) -m $$f \
	    --score -p "$$prompt $$prompt $$prompt" \
	    > fuse-sc-off.json 2>/dev/null; \
	  RUNNER_METAL_FRONT=$$fr ./$(RUNNER_EXE) -m $$f \
	    --score -p "$$prompt $$prompt $$prompt" \
	    > fuse-sc-on.json 2>/dev/null; \
	  $(PYTHON) scripts/score_record.py fuse-sc-off.json fuse-sc-on.json || { \
	    echo "FAIL: $$f fused teacher-forced logprobs differ (per-type"\
	         "contraction — see the F6/front fma notes in kernels.metal)"; \
	    exit 1; }; \
	  echo "  fusion score ok ($$f, logprobs byte-identical)"; \
	done; \
	rm -f fuse-off.out fuse-on.out fuse-on.err fuse-sc-off.json fuse-sc-on.json
else
	@echo "metal decode fusion: SKIP (macOS-only backend)"
endif

# Multi-buffer wrap at real-checkpoint size. test-metal-multibuf forces the
# split on sub-GB fixtures; this arm forces multi-GB buffers on a real model,
# because the 128 GB Apple Silicon measurement (2026-09-01) showed no on-disk artifact
# crosses the real ceiling naturally: maxBufferLength there is 80.6 GiB and
# the largest single file is 79.8 GiB. A 16 GiB forced cap on a 17 GB+ model
# is the closest honest exercise: several real multi-GB wraps, cuts on real
# tensor boundaries, byte-identical output demanded. Opt-in by path:
#   make test-metal-bigmodel-multibuf BIGMODEL=models/Llama-3.3-70B-Instruct-Q4_0.gguf
test-metal-bigmodel-multibuf: runner
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if [ -z "$(BIGMODEL)" ]; then \
		echo "metal big-model multibuf skipped: set BIGMODEL=<path.gguf>"; \
	elif [ ! -f "$(BIGMODEL)" ]; then \
		echo "metal big-model multibuf skipped: $(BIGMODEL) not found"; \
	elif ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		./$(RUNNER_EXE) -m "$(BIGMODEL)" -p "$(BIGPROMPT)" -n 32 --temp 0 \
		  --gpu auto > metal-bigmb-one.out 2>/dev/null; \
		RUNNER_METAL_MAX_BUF=17179869184 ./$(RUNNER_EXE) -m "$(BIGMODEL)" \
		  -p "$(BIGPROMPT)" -n 32 --temp 0 --gpu auto \
		  > metal-bigmb-many.out 2> metal-bigmb-many.err; \
		grep -q "Metal backend" metal-bigmb-many.err || { \
		  echo "FAIL: $(BIGMODEL) did not engage Metal under the 16 GiB cap"; exit 1; }; \
		grep -q "weights copied" metal-bigmb-many.err && { \
		  echo "FAIL: $(BIGMODEL) fell back to a copied buffer"; exit 1; }; \
		n=$$(grep -oE "wrapped in [0-9]+" metal-bigmb-many.err | grep -oE "[0-9]+" | head -1); \
		[ -n "$$n" ] && [ "$$n" -ge 2 ] || { \
		  echo "FAIL: $(BIGMODEL) did not split (wrapped in $${n:-1})"; exit 1; }; \
		cmp -s metal-bigmb-one.out metal-bigmb-many.out || { \
		  echo "FAIL: $(BIGMODEL) output differs across a $$n-buffer split"; exit 1; }; \
		echo "metal big-model multibuf ok ($(BIGMODEL), $$n buffers, byte-identical)"; \
		rm -f metal-bigmb-one.out metal-bigmb-many.out metal-bigmb-many.err; \
	else \
		echo "metal big-model multibuf skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal big-model multibuf skipped: macOS-only backend"
endif

test-metal-gelu-overflow: runner
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		$(PYTHON) scripts/make-test-model.py --arch gemma3 --act-overflow test-actovf.gguf; \
		./$(RUNNER_EXE) -m test-actovf.gguf -p "hello world" -n 8 --temp 0 --gpu off > metal-actovf-cpu.out 2>/dev/null; \
		env RUNNER_METAL_MM=0 RUNNER_METAL_ATTN_COOP=0 RUNNER_METAL_MV=0 RUNNER_METAL_MOE_MM=0 ./$(RUNNER_EXE) -m test-actovf.gguf -p "hello world" -n 8 --temp 0 --gpu auto > metal-actovf-gpu.out 2> metal-actovf-gpu.err; \
		cmp -s metal-actovf-cpu.out metal-actovf-gpu.out; \
		grep -q "Metal backend" metal-actovf-gpu.err; \
		echo "metal GELU overflow ok"; \
	else \
		echo "metal GELU overflow smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal GELU overflow smoke skipped: macOS-only backend"
endif

test-metal-eseries: runner
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		for cfg in 0,16 3,0 3,16; do \
		  $(PYTHON) scripts/make-test-model.py --eseries $$cfg test-es-cfg.gguf; \
		  ./$(RUNNER_EXE) -m test-es-cfg.gguf -p "hello world" -n 8 --temp 0 --gpu off > metal-es-cpu.out 2>/dev/null; \
		  env RUNNER_METAL_MM=0 RUNNER_METAL_ATTN_COOP=0 RUNNER_METAL_MV=0 RUNNER_METAL_MOE_MM=0 ./$(RUNNER_EXE) -m test-es-cfg.gguf -p "hello world" -n 8 --temp 0 --gpu auto > metal-es-gpu.out 2> metal-es-gpu.err; \
		  cmp -s metal-es-cpu.out metal-es-gpu.out || { echo "eseries $$cfg differs"; exit 1; }; \
		  grep -q "Metal backend" metal-es-gpu.err || { echo "eseries $$cfg: Metal never engaged"; exit 1; }; \
		  case $$cfg in *,0) ;; *) grep -q "per-layer embedding table stays on the host" metal-es-gpu.err || { echo "eseries $$cfg: the per-layer embedding table was wrapped"; exit 1; };; esac; \
		done; \
		echo "metal E-series ok"; \
	else \
		echo "metal E-series smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal E-series smoke skipped: macOS-only backend"
endif

# Gemma 4 identity at the f16 codes (Metal parity). The heterogeneous MoE (the 26B-A4B's global and sliding
# layers) and the E-series (per-layer embeddings, shared KV) read 1.2e-5 to 2.6e-5 of the logit range against
# the CPU (limit 1e-5): f16 rounding straddles of the K and V rows (two backends' floats a few ulps apart either
# side of an f16 rounding boundary), 25 to 35 of 9,120 to 18,240 stored values, which every later position of a
# global layer reads. Metal holds no f32 rows (gpu_kv_f32_ok), so GPU_ID_KV=f32 cannot take the rounding away;
# GPU_ID_F16_REPLAY=1 (an opt-in for these lines only) replays the CPU adopting the device's code at each
# adjacent straddle under tests/kv_straddle.h's rules F1-F5 (pre-store floats within 64 ulps of the row amax on
# every value, Poisson and 1-in-256 count caps, nothing nonfinite or non-adjacent adopted, every stored row
# judged) and holds the 1e-5 limit against that replay, the direct arm at 1e-3. GPU_ID_LORA serves the
# E-series adapter on both arms. Negative controls: each GPU_ID_F16_REPLAY_PERTURB kind must fail.
# The MoE fixture stores only half as many KV elements per position as the E-series. On the 96-token
# trace the Q4_0 count varied from 31 to 37 adjacent roundings across GPUs (35 allowed). Use its full
# 256 context including the harness's eight spare slots. Keep the 72-token prefill and first 24 logit
# checks, then test each additional window independently. The same F1-F5 limits apply to all 23,712 values.
test-metal-gemma4-identity: runner $(TEST_GPU_ID)
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		$(PYTHON) scripts/make-test-moe.py test-g4id-moe > /dev/null; \
		cp test-g4id-moe.gemma4-moe-hetero.gguf test-g4id-moeh.gguf; \
		$(PYTHON) scripts/make-test-model.py --eseries 3,8 --drop-kv shared test-g4id-eser.gguf > /dev/null; \
		for x in moeh eser; do \
		  ./$(RUNNER_EXE) --gpu off -m test-g4id-$$x.gguf --quantize test-g4id-$$x-q40.gguf --quant q4_0 > /dev/null 2>&1; \
		done; \
		$(PYTHON) scripts/make-test-lora.py test-g4id-eser.gguf test-g4id-ad > /dev/null; \
		for arm in moeh moeh-q40 eser eser-q40 eser+lora eser-q40+lora; do \
		  f=test-g4id-$${arm%+lora}.gguf; lora=; case $$arm in *+lora) lora=test-g4id-ad.full.gguf;; esac; \
		  case $$arm in moeh*) set -- 0 32 248 176;; *) set --;; esac; \
		  GPU_ID_LORA=$$lora GPU_ID_F16_REPLAY=1 GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f "$$@" > test-metal-g4id.out 2>&1 || \
		    { cat test-metal-g4id.out; echo "test-metal-gemma4-identity: $$arm failed"; exit 1; }; \
		  if [ "$$#" -gt 0 ] && ! grep -q '248 tokens, 176 teacher-forced positions, prefill batch 32' test-metal-g4id.out; then \
		    cat test-metal-g4id.out; echo "test-metal-gemma4-identity: $$arm missed the extended trace"; exit 1; fi; \
		  if grep -q 'skipped' test-metal-g4id.out || ! grep -q '^  f16 replay ' test-metal-g4id.out; then \
		    cat test-metal-g4id.out; echo "test-metal-gemma4-identity: $$arm did not run the device and the f16 replay"; exit 1; fi; \
		  if [ -n "$$lora" ] && ! grep -q 'adapter on device' test-metal-g4id.out; then \
		    cat test-metal-g4id.out; echo "test-metal-gemma4-identity: $$arm did not serve the adapter on the device"; exit 1; fi; \
		  echo "$$arm: direct $$(grep -m1 'mean|dlogit|' test-metal-g4id.out | sed 's/.* = //; s/ of mean range.*//'), $$(tail -1 test-metal-g4id.out)"; \
		done; \
		for pt in float code step nan nanfloat partial; do \
		  if GPU_ID_F16_REPLAY=1 GPU_ID_F16_REPLAY_PERTURB=$$pt GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) test-g4id-moeh.gguf > test-metal-g4id.out 2>&1 || \
		     ! grep -q "perturbation $$pt:" test-metal-g4id.out || ! grep -q '^gpu-identity: FAILED' test-metal-g4id.out || \
		     ! grep -qE 'first failure|coverage \(F5\)' test-metal-g4id.out; then \
		    cat test-metal-g4id.out; echo "test-metal-gemma4-identity: the $$pt perturbation was not caught"; exit 1; fi; \
		  echo "perturbation $$pt: caught ($$(grep -m1 -E 'first failure|coverage \(F5\)' test-metal-g4id.out | sed 's/^ *//' | cut -c1-90))"; \
		done; \
		echo "metal gemma4 identity ok"; \
	else \
		echo "metal gemma4 identity skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal gemma4 identity skipped: macOS-only backend"
endif

# Multi-buffer weight wrap, forced. Every model this is developed on fits a
# single MTLBuffer, so the split path would otherwise ship untested:
# RUNNER_METAL_MAX_BUF shrinks the per-buffer ceiling until a fixture has to
# span several wraps. What is being gated is that the split changes NOTHING --
# the wrap is at tensor boundaries, so output must stay byte-identical.
test-metal-multibuf: runner $(TEST_GPU_ID) test.gguf
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ! ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
	  echo "metal multi-buffer: SKIP (no Metal device)"; exit 0; fi; \
	prompt="The city of Lisbon sits on seven hills above the Tagus estuary"; \
	for pair in test.gguf:262144 \
	            $(if $(wildcard test-moe-fixture.moe1.gguf),test-moe-fixture.moe1.gguf:65536) \
	            $(if $(wildcard models/SmolLM2-135M-Instruct-Q8_0.gguf),models/SmolLM2-135M-Instruct-Q8_0.gguf:33554432); do \
	  m=$${pair%%:*}; cap=$${pair##*:}; \
	  ./$(RUNNER_EXE) -m $$m -p "$$prompt" -n 12 -b 8 --temp 0 --gpu auto \
	    > mb-one.out 2>/dev/null; \
	  RUNNER_METAL_MAX_BUF=$$cap ./$(RUNNER_EXE) -m $$m -p "$$prompt" -n 12 -b 8 \
	    --temp 0 --gpu auto > mb-many.out 2> mb-many.err; \
	  grep -q "Metal backend" mb-many.err || { \
	    echo "FAIL: $$m did not engage Metal under a forced buffer cap"; exit 1; }; \
	  grep -q "weights copied" mb-many.err && { \
	    echo "FAIL: $$m fell back to a copied buffer — the split path was not exercised"; exit 1; }; \
	  n=$$(grep -oE "wrapped in [0-9]+" mb-many.err | grep -oE "[0-9]+" | head -1); \
	  [ -n "$$n" ] && [ "$$n" -ge 2 ] || { \
	    echo "FAIL: $$m did not split (wrapped in $${n:-1}) — the gate would pass vacuously"; exit 1; }; \
	  cmp -s mb-one.out mb-many.out || { \
	    echo "FAIL: $$m output differs across a $$n-buffer split"; exit 1; }; \
	  echo "  metal multi-buffer ok ($$m, $$n buffers, byte-identical)"; \
	done; \
	RUNNER_METAL_MAX_BUF=262144 ./$(TEST_GPU_ID) test.gguf; \
	rm -f mb-one.out mb-many.out mb-many.err
else
	@echo "metal multi-buffer: SKIP (macOS-only backend)"
endif

test-metal-swa: runner
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
		$(PYTHON) scripts/make-test-model.py --arch qwen3 --swa 8,2 test-swa.gguf; \
		./$(RUNNER_EXE) -m test-swa.gguf -p "abcdefghijklmnopqrstuvwxyz0123456789" -n 12 --temp 0 --gpu off > metal-swa-cpu.out 2>/dev/null; \
		env RUNNER_METAL_MM=0 RUNNER_METAL_ATTN_COOP=0 RUNNER_METAL_MV=0 RUNNER_METAL_MOE_MM=0 ./$(RUNNER_EXE) -m test-swa.gguf -p "abcdefghijklmnopqrstuvwxyz0123456789" -n 12 --temp 0 --gpu auto > metal-swa-gpu.out 2> metal-swa-gpu.err; \
		cmp -s metal-swa-cpu.out metal-swa-gpu.out; \
		grep -q "Metal backend" metal-swa-gpu.err; \
		echo "metal SWA ok"; \
	else \
		echo "metal SWA smoke skipped: no Metal device reported by --caps"; \
	fi
else
	@echo "metal SWA smoke skipped: macOS-only backend"
endif

# The Metal gates of `make test`, as one named target: every backend check
# that needs an Apple GPU, in the order `make test` runs them. On any other
# platform each self-skips with a printed reason. CI runs this target on the
# hosted macOS runner for every pull request, where the whole suite would
# take half an hour; `make test` runs it on the merge and on a lab Mac.
# The two KV-cache smokes run their model half only where
# models/SmolLM2-135M-Instruct-Q8_0.gguf (or ASAN_MODEL) exists.
#
# Every test-metal-* target is called here and every test-cuda-* target is a
# step of scripts/cuda-gate.sh, except the ones DEVICE_OPT_IN names, each for
# the input it needs that no lane has (scripts/check-ci-roster.py holds this:
# ten Metal smokes went two months with no caller, and three CUDA gates):
#   test-metal-bigmodel           BIGMODEL=, a real multi-GB GGUF
#   test-metal-bigmodel-multibuf  BIGMODEL=, the same
#   test-cuda-moe-limb            MOE_LIMB_MODEL=, a real gemma-4 MoE Q4_0 GGUF (14 GB)
DEVICE_OPT_IN = test-metal-bigmodel test-metal-bigmodel-multibuf test-cuda-moe-limb
.PHONY: test-metal
test-metal:
	@mkdir -p $(GATE_FAILURES_DIR) && : > "$$GATE_FAILURES"
	@[ -f test-moe-fixture.moe1.gguf ] || $(PYTHON) scripts/make-test-moe.py test-moe-fixture
	$(MAKE) --no-print-directory test-metal-shader-gate
	$(MAKE) --no-print-directory test-metal-fallback PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-metal-kquant
	$(MAKE) --no-print-directory test-metal-decode-only
	$(MAKE) --no-print-directory test-metal-split
	$(MAKE) --no-print-directory test-metal-kv-grow PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-metal-bind-failure
	$(MAKE) --no-print-directory test-metal-multibuf
	$(MAKE) --no-print-directory test-metal-moe-mm
	$(MAKE) --no-print-directory test-metal-fuse
	$(MAKE) --no-print-directory test-metal-prefill
	$(MAKE) --no-print-directory test-metal-moe
	$(MAKE) --no-print-directory test-metal-gptoss-moe
	$(MAKE) --no-print-directory test-metal-gemma4-moe
	$(MAKE) --no-print-directory test-metal-gemma4-hetero
	$(MAKE) --no-print-directory test-metal-eseries
	$(MAKE) --no-print-directory test-metal-gemma4-identity
	$(MAKE) --no-print-directory test-metal-swa
	$(MAKE) --no-print-directory test-metal-gelu-overflow
	$(MAKE) --no-print-directory test-metal-kv-fp4
	$(MAKE) --no-print-directory test-metal-kv-q8
	$(MAKE) --no-print-directory test-metal-qwen35 PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-metal-qwen35moe PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-metal-qwen4 PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-inkling2-metal PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-metal-mamba2 PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-metal-lfm2 PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-metal-mellum PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-metal-mm-tol PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-metal-muse PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-nemochonk-metal PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-metal-olmo2 PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-metal-iquants PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-vision-lora-metal PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-metal-dflash PYTHON="$(PYTHON)"
	@sh scripts/gate-summary.sh "$$GATE_FAILURES" test-metal
test-metal: SHELL := $(GATE_SHELL)
test-metal: export GATE_FAILURES := $(GATE_FAILURES_DIR)/gate-failures-test-metal

# Other tests put alternate implementations in OBJDIR. The standalone
# DFlash probes supply their own main and need only the runner's objects.
.PHONY: print-dflash-objects
print-dflash-objects:
	@printf '%s\n' $(filter-out $(OBJDIR)/main.o,$(RUNNER_OBJ))

.PHONY: test-metal-dflash
test-metal-dflash: runner $(TEST_SPEC_ID) $(TEST_INKLING2_VERIFY)
ifeq ($(GPU_BACKEND_DEF),-DRUNNER_GPU_METAL)
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/metal-dflash.xml tests/test_dflash_metal.py
	$(PYTHON) scripts/check-junit.py --no-skips .build/ci/metal-dflash.xml
else
	@echo "dflash metal: SKIP (Metal-only backend)"
endif

.PHONY: test-metal-qwen4
test-metal-qwen4: runner
ifeq ($(GPU_BACKEND_DEF),-DRUNNER_GPU_METAL)
test-metal-qwen4: $(TEST_QWEN4_TRAIN_GRAD)
	env -u RUNNER_QWEN4_METAL RUNNER_ALLOW_UNVERIFIED_QWEN4=1 ./$(TEST_QWEN4_TRAIN_GRAD) $(QWEN4_TRAIN_TOY)-sparse.gguf metal-admission $(QWEN4_TRAIN_TOY)-adapter.full.gguf
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=$(QWEN4_TRAIN_TOY)-routes.jsonl \
	    ./$(TEST_QWEN4_TRAIN_GRAD) $(QWEN4_TRAIN_TOY)-split.gguf $(QWEN4_TRAIN_TOY)-adapter.full.gguf
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=$(QWEN4_TRAIN_TOY)-routes.jsonl RUNNER_TRAIN_ROWS=5 \
	    ./$(TEST_QWEN4_TRAIN_GRAD) $(QWEN4_TRAIN_TOY)-fused.gguf $(QWEN4_TRAIN_TOY)-adapter.full.gguf
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=$(QWEN4_TRAIN_TOY)-routes.jsonl RUNNER_TRAIN_ROWS=5 \
	    RUNNER_QSA_REPLAY=$(QWEN4_TRAIN_TOY)-qsa \
	    ./$(TEST_QWEN4_TRAIN_GRAD) $(QWEN4_TRAIN_TOY)-sparse.gguf $(QWEN4_TRAIN_TOY)-adapter.full.gguf sparse
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/metal-qwen4.xml tests/test_metal_qwen4.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/metal-qwen4.xml
else
	@echo "qwen4 metal: SKIP (Metal-only backend)"
endif

# olmo2 (OLMo 2 / OLMo 3) on Metal (R4.50.4): post-norm-only blocks (no pre-norms,
# residual stream fed directly to Q/K/V and SwiGLU), full-width QK-norm over
# q_dim / kv_dim via in-place k_rmsnorm, 3-in-4 sliding window with YaRN on full
# layers only, F1 decode fusion (k_rope_store) byte-identity, quantized
# RUNNER_METAL_FRONT=all megakernel refusal, partial offload, microbatch, and
# speculative verify. Healthy f16-KV residue on the F32 fixtures: 7.16e-6
# (OLMo 3), 8.35e-7 (OLMo 3 GQA), 1.78e-6 (OLMo 2 plain), held to 1e-5.
# The quantized KV caches run on head_dim-32 files (make-test-olmo2.py
# --head-dim 32: at 16, q8 and k8v4 keep f16 with a note, which fails here),
# fp4 on the GQA file too. Each runs at n_batch 7 and decode-only, never at 8
# or more. The gate's CPU arm calls the model without the engine's prefill_pass,
# so at MV_SMALL_BATCH (8) columns or more its products take the f32 tile, which
# sums in another order than the native dot below it and than the device. A
# quantized row turns that reassociation into whole steps: 3.19e-5 on fp4 and
# 1.27e-4 on q8 at n_batch 32 on these toy files, with the CPU arm alone moving
# and the device byte-identical at every width. Below 8 both arms take the
# native dot (5e-8). The front-megakernel refusal has a control: the pre-norm
# twin (--llama --gqa), quantized the same way, must engage the megakernel.
test-metal-olmo2: runner $(TEST_GPU_ID) $(TEST_BATCH_ID) $(TEST_SPEC_ID)
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	if ! ./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'metal' else 1)"; then \
	  echo "test-metal-olmo2: skipped (no Metal device reported by --caps)"; exit 0; fi; \
	$(PYTHON) scripts/make-test-olmo2.py test-olmo2.gguf > /dev/null; \
	$(PYTHON) scripts/make-test-olmo2.py test-olmo2-gqa.gguf --gqa > /dev/null; \
	$(PYTHON) scripts/make-test-olmo2.py test-olmo2-plain.gguf --plain > /dev/null; \
	$(PYTHON) scripts/make-test-olmo2.py test-olmo2-h32.gguf --head-dim 32 > /dev/null; \
	$(PYTHON) scripts/make-test-olmo2.py test-olmo2-h32-gqa.gguf --head-dim 32 --gqa > /dev/null; \
	for f in test-olmo2.gguf test-olmo2-gqa.gguf test-olmo2-plain.gguf test-olmo2-h32.gguf test-olmo2-h32-gqa.gguf; do \
	  GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f > test-metal-olmo2.out 2>&1 || { cat test-metal-olmo2.out; exit 1; }; \
	  if grep -q 'skipped' test-metal-olmo2.out; then cat test-metal-olmo2.out; \
	    echo "test-metal-olmo2: $$f did not run on the device"; exit 1; fi; \
	  echo "$$f: $$(tail -1 test-metal-olmo2.out)"; \
	  GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f 0 1 > test-metal-olmo2.out 2>&1 || { cat test-metal-olmo2.out; exit 1; }; \
	  if grep -q 'skipped' test-metal-olmo2.out; then cat test-metal-olmo2.out; \
	    echo "test-metal-olmo2: $$f decode-only did not run on the device"; exit 1; fi; \
	  ./$(TEST_SPEC_ID) $$f | tail -1 | grep -q 'ok (gpu' || { ./$(TEST_SPEC_ID) $$f; exit 1; }; \
	done; \
	for spec in test-olmo2-h32.gguf:q8 test-olmo2-h32.gguf:k8v4 test-olmo2-h32-gqa.gguf:q8 \
	            test-olmo2-h32-gqa.gguf:k8v4 test-olmo2-h32-gqa.gguf:fp4 test-olmo2-gqa.gguf:fp4; do \
	  f=$${spec%%:*}; kv=$${spec##*:}; \
	  for nb in 7 1; do \
	    GPU_ID_KV=$$kv GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f 0 $$nb > test-metal-olmo2.out 2>&1 || { cat test-metal-olmo2.out; exit 1; }; \
	    if grep -Eq 'skipped|keeping f16' test-metal-olmo2.out; then cat test-metal-olmo2.out; \
	      echo "test-metal-olmo2: $$f at n_batch $$nb did not run the $$kv cache on the device"; exit 1; fi; \
	  done; \
	  echo "$$f, KV $$kv: $$(tail -1 test-metal-olmo2.out)"; \
	done; \
	GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) test-olmo2-gqa.gguf 2 > test-metal-olmo2.out 2>&1 || { cat test-metal-olmo2.out; exit 1; }; \
	if grep -q 'skipped' test-metal-olmo2.out; then cat test-metal-olmo2.out; \
	  echo "test-metal-olmo2: partial offload did not run on the device"; exit 1; fi; \
	prompt="The quick brown fox jumps over the lazy dog"; \
	RUNNER_METAL_FUSE=0 ./$(RUNNER_EXE) -m test-olmo2-gqa.gguf -p "$$prompt" -n 24 --temp 0 > test-metal-olmo2-fuse0.out 2>/dev/null; \
	./$(RUNNER_EXE) -m test-olmo2-gqa.gguf -p "$$prompt" -n 24 --temp 0 > test-metal-olmo2-fuse1.out 2> test-metal-olmo2-fuse1.err; \
	grep -q "decode fusion on" test-metal-olmo2-fuse1.err || { cat test-metal-olmo2-fuse1.err; echo "test-metal-olmo2: F1 decode fusion did not run"; exit 1; }; \
	cmp -s test-metal-olmo2-fuse0.out test-metal-olmo2-fuse1.out || { echo "test-metal-olmo2: F1 decode fusion diverged"; exit 1; }; \
	$(PYTHON) scripts/make-test-olmo2.py test-olmo2-llama-gqa.gguf --llama --gqa > /dev/null; \
	./$(RUNNER_EXE) -m test-olmo2-llama-gqa.gguf --quantize test-olmo2-llama-gqa-q8.gguf --quant q8_0 > /dev/null 2>&1; \
	RUNNER_METAL_FRONT=all ./$(TEST_GPU_ID) test-olmo2-llama-gqa-q8.gguf > test-metal-olmo2.out 2>&1 || { cat test-metal-olmo2.out; exit 1; }; \
	grep -q 'attention front on' test-metal-olmo2.out || { cat test-metal-olmo2.out; \
	  echo "test-metal-olmo2: CONTROL: the front megakernel must engage on the pre-norm twin, or the refusal check below is vacuous"; exit 1; }; \
	./$(RUNNER_EXE) -m test-olmo2-gqa.gguf --quantize test-olmo2-gqa-q8.gguf --quant q8_0 > /dev/null 2>&1; \
	RUNNER_METAL_FRONT=all ./$(TEST_GPU_ID) test-olmo2-gqa-q8.gguf > test-metal-olmo2.out 2>&1 || { cat test-metal-olmo2.out; exit 1; }; \
	if grep -q 'skipped' test-metal-olmo2.out; then cat test-metal-olmo2.out; \
	  echo "test-metal-olmo2: quantized front-guard run did not stay on device"; exit 1; fi; \
	if grep -q 'attention front on' test-metal-olmo2.out; then cat test-metal-olmo2.out; \
	  echo "test-metal-olmo2: attention front megakernel must refuse olmo2"; exit 1; fi; \
	./$(TEST_BATCH_ID) test-olmo2-plain.gguf > test-metal-olmo2.out 2>&1 || { cat test-metal-olmo2.out; exit 1; }; \
	rm -f test-olmo2.gguf test-olmo2-gqa.gguf test-olmo2-plain.gguf test-olmo2-gqa-q8.gguf \
	      test-olmo2-h32.gguf test-olmo2-h32-gqa.gguf test-olmo2-llama-gqa.gguf test-olmo2-llama-gqa-q8.gguf \
	      test-metal-olmo2.out test-metal-olmo2-fuse0.out test-metal-olmo2-fuse1.out test-metal-olmo2-fuse1.err; \
	echo "test-metal-olmo2: ok"
else
	@echo "test-metal-olmo2: skipped (not a Metal build)"
endif

# qwen35 on Metal (R4.10): the Gated DeltaNet mixer and the gated attention on
# the device, to the CPU's logits within reduction-order rounding at prefill
# and decode, at head widths 8 (narrower than one 32-lane simdgroup), 40 and
# 72 (the kernels' lane tails) and 128 (Qwen3.5's own); then the verify walk
# on the device, its rows byte-identical to solo steps across partial rounds
# (the host rollback and re-fold). The anchor beyond the CPU is the CPU's own
# gold against the publisher's float32 reference (docs/model-support.md).
# LFM2 on Metal (R3.42): the short convolution (B*x through the
# window, gated by C) and its window's slide on the device, to the CPU's
# logits within the cross-backend bound, at l_cache 3 (the publisher's files),
# 4 and 2 (other window lengths); then the verify walk on the device, its rows
# byte-identical to solo steps across partial rounds (the ring's rollback).
# The fixtures are the wide form stored as Q4_K: the Apple GPU path is lfm2's
# default only where the layer weights are mostly Q4_K (model_gpu_weights_why),
# so an F32 fixture now runs on the CPU (tests/test_lfm2.py holds that line).
test-metal-lfm2: runner $(TEST_GPU_ID) $(TEST_SPEC_ID)
ifeq ($(BUILD_OS),Darwin)
	@set -e; for k in 3 4 2; do \
	  f=test-lfm2-k$$k.gguf; \
	  $(PYTHON) scripts/make-test-lfm2.py test-lfm2-k$$k-f32.gguf --wide --l-cache $$k > /dev/null; \
	  ./$(RUNNER_EXE) -m test-lfm2-k$$k-f32.gguf --quantize $$f --quant q4_k > /dev/null 2>&1; \
	  GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f > test-metal-lfm2.out 2>&1 || { cat test-metal-lfm2.out; exit 1; }; \
	  if grep -q 'skipped' test-metal-lfm2.out; then cat test-metal-lfm2.out; \
	    echo "test-metal-lfm2: $$f did not run on the device"; exit 1; fi; \
	  echo "$$f: $$(tail -1 test-metal-lfm2.out)"; \
	  ./$(TEST_SPEC_ID) $$f | tail -1 | grep -q 'ok (gpu' || { ./$(TEST_SPEC_ID) $$f; exit 1; }; \
	done
	@# Explicit placement also serves dense Q8_0 and the sigmoid-routed MoE.
	@set -e; for arch in dense moe; do \
	  opt=""; if test "$$arch" = moe; then opt=--moe; fi; \
	  for k in 2 3 8; do \
	    base=test-lfm2-$$arch-k$$k; \
	    $(PYTHON) scripts/make-test-lfm2.py $$base-f32.gguf --wide --l-cache $$k $$opt > /dev/null; \
	    types=f32; if test $$k = 3; then types="f32 q8_0 q4_k"; fi; \
	    for type in $$types; do \
	      f=$$base-$$type.gguf; \
	      if test $$type != f32; then ./$(RUNNER_EXE) -m $$base-f32.gguf --quantize $$f --quant $$type > /dev/null 2>&1; fi; \
	      for batch in 32 1; do \
	        GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f 99 $$batch > test-metal-lfm2.out 2>&1 && \
	          grep -q '^gpu-identity: ok' test-metal-lfm2.out || { cat test-metal-lfm2.out; exit 1; }; \
	        echo "$$f batch $$batch: $$(tail -1 test-metal-lfm2.out)"; \
	      done; \
	    done; \
	  done; \
	done
else
	@echo "test-metal-lfm2: skipped (not a Metal build)"
endif

# Mellum on Metal: 3:1 sliding/global attention, full-layer YaRN and Q/K norm beside a routed separate-bank MoE,
# with the expert types the published files carry. --type-plan writes the Q4_K_M file's mix (gate and up Q4_K,
# down Q5_0 on alternate layers and Q8_0 on the rest, attention Q4_K with attn_v Q6_K), the Q5_K_S file's (gate
# and up Q5_K, down Q5_1, attention Q5_K) and the selective file's (attention Q8_0, the same experts); the q5_0
# sibling and an all-Q5_1 rewrite put every expert bank in one legacy type, so the fused gate-up (k_moe_gua_q5_0 /
# _q5_1) and the grouped GEMM twins (k_moe_mm_q5_0 / _q5_1) are reached as well as the matvec. Each file runs on the
# device (no fallback), to the CPU's logits within the tight bound, whole and at 2 of 4 layers; the grouped GEMM
# answers to the house fidelity bar against the matvec path (test-moe-mm-ab; the identity tool pins it off).
# Anchor: the CPU's logits; the CPU path's own absolute anchor is the publisher's BF16 parent in float32
# (transformers' mellum code, gold-logits.py: docs/model-support.md, Mellum 2.1's numerical anchors).
MELLUM_PLAN_Q4KM = {"default":"keep","rules":[{"match":"ffn_down_exps","type":"keep"},{"match":"_exps.weight","type":"q4_k"},{"match":"attn_v.weight","type":"q6_k"},{"match":"blk.","type":"q4_k"}]}
MELLUM_PLAN_Q5KS = {"default":"keep","rules":[{"match":"ffn_down_exps","type":"q5_1"},{"match":"_exps.weight","type":"q5_k"},{"match":"ffn_gate_inp","type":"keep"},{"match":"_norm","type":"keep"},{"match":"blk.","type":"q5_k"}]}
MELLUM_PLAN_SEL = {"default":"keep","rules":[{"match":"ffn_down_exps","type":"q5_1"},{"match":"_exps.weight","type":"q5_k"},{"match":"ffn_gate_inp","type":"keep"},{"match":"_norm","type":"keep"},{"match":"blk.","type":"q8_0"}]}
MELLUM_PLAN_Q51 = {"default":"keep","rules":[{"match":"_exps.weight","type":"q5_1"}]}
.PHONY: test-metal-mellum
test-metal-mellum: runner $(TEST_GPU_ID) $(TEST_MOE_MM_AB)
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	$(PYTHON) scripts/make-test-mellum.py test-metal-mellum > /dev/null; \
	echo '$(MELLUM_PLAN_Q4KM)' > test-metal-mellum-q4km.json; \
	echo '$(MELLUM_PLAN_Q5KS)' > test-metal-mellum-q5ks.json; \
	echo '$(MELLUM_PLAN_SEL)' > test-metal-mellum-sel.json; \
	echo '$(MELLUM_PLAN_Q51)' > test-metal-mellum-q51.json; \
	./$(RUNNER_EXE) -m test-metal-mellum-mixed.gguf --quantize test-metal-mellum-q4km.gguf --type-plan test-metal-mellum-q4km.json > /dev/null 2>&1; \
	for v in q5ks sel q51; do \
	  ./$(RUNNER_EXE) -m test-metal-mellum.gguf --quantize test-metal-mellum-$$v.gguf --type-plan test-metal-mellum-$$v.json > /dev/null 2>&1; \
	done; \
	for v in "" -mixed -q4km -q5ks -sel -q5_0 -q51; do \
	  f=test-metal-mellum$$v.gguf; \
	  for layers in "" 2; do \
	    GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f $$layers > test-metal-mellum.out 2>&1 || { cat test-metal-mellum.out; exit 1; }; \
	    if grep -q 'skipped' test-metal-mellum.out || ! grep -q '^gpu-identity: ok' test-metal-mellum.out; then cat test-metal-mellum.out; \
	      echo "test-metal-mellum: $$f did not run on the device"; exit 1; fi; \
	    echo "$$f $${layers:+(2 of 4 layers) }$$(tail -1 test-metal-mellum.out)"; \
	  done; \
	done; \
	for v in -q5_0 -q51 -q4km -q5ks -sel; do \
	  ./$(TEST_MOE_MM_AB) test-metal-mellum$$v.gguf > test-metal-mellum.out 2>&1 || { cat test-metal-mellum.out; exit 1; }; \
	  grep -q 'grouped-MMA prefill kernels on' test-metal-mellum.out || { cat test-metal-mellum.out; \
	    echo "test-metal-mellum: the grouped GEMM never engaged on test-metal-mellum$$v.gguf"; exit 1; }; \
	  echo "test-metal-mellum$$v.gguf grouped GEMM: $$(tail -1 test-metal-mellum.out)"; \
	done
else
	@echo "test-metal-mellum: skipped (not a Metal build)"
endif

# Muse Glimmer uses attention gates, sandwich norms, a scaled softcapped head and
# three local layers per global layer. The wide fixture keeps the query narrower
# than the embedding. Its 96-wide attention output uses Q5_0 in the Q4_K file.
# Compare scalar logits with CPU, speculative verification with solo steps and
# tiled prefill with scalar Metal. Each matrix type must actually run.
.PHONY: test-metal-muse
test-metal-muse: runner $(TEST_GPU_ID) $(TEST_SPEC_ID) $(TEST_TC_TOL)
ifeq ($(BUILD_OS),Darwin)
	@set -e; \
	$(PYTHON) scripts/make-test-model.py --muse-glimmer --wide test-metal-muse.gguf > /dev/null; \
	for q in q8_0 q4_k; do \
	  ./$(RUNNER_EXE) -m test-metal-muse.gguf --quantize test-metal-muse-$$q.gguf --quant $$q > /dev/null 2>&1; done; \
	for pair in "test-metal-muse.gguf:F32" "test-metal-muse-q8_0.gguf:Q8_0" "test-metal-muse-q4_k.gguf:Q4_K Q5_0"; do \
	  f=$${pair%%:*}; want=$${pair#*:}; \
	  $(GPU_ID_TIGHT) ./$(TEST_GPU_ID) $$f > test-metal-muse.out 2>&1 || { cat test-metal-muse.out; exit 1; }; \
	  ! grep -q 'skipped' test-metal-muse.out || { cat test-metal-muse.out; echo "test-metal-muse: $$f did not run on the device"; exit 1; }; \
	  echo "$$f: $$(tail -1 test-metal-muse.out)"; \
	  ./$(TEST_SPEC_ID) $$f | tail -1 | grep -q 'ok (gpu' || { ./$(TEST_SPEC_ID) $$f; exit 1; }; \
	  ./$(TEST_TC_TOL) $$f > test-metal-muse.out 2>&1 || { cat test-metal-muse.out; exit 1; }; \
	  grep -q "tc-tol: ok" test-metal-muse.out && ! grep -q "skipped" test-metal-muse.out || \
	    { cat test-metal-muse.out; exit 1; }; \
	  for t in $$want; do \
	    grep -Eq "tc-b64 +TC dispatches:.* $$t=[1-9]" test-metal-muse.out || \
	      { cat test-metal-muse.out; echo "test-metal-muse: no $$t dispatch on $$f"; exit 1; }; \
	  done; \
	done; echo "test-metal-muse: ok"
else
	@echo "test-metal-muse: skipped (not a Metal build)"
endif

# The Mamba-2 hybrids on Metal (R4.10, dense granitehybrid): the scan, the
# conv and the gated norm on the device, to the CPU's logits. The default toy
# barely moves its logits through the recurrent branch (range ~0.07), so the
# gate draws wider weights (HYBRID_TEST_AMP=1) and holds them to a bound 200x
# under the cross-backend one (GPU_ID_LIMIT=1e-5; healthy residue ~1.4e-8, a
# dropped D skip 4.9e-4), at d_state 40 (one group) and 72 and 128 (two
# groups: the head-to-group map), and nemotron_h's fixture (its grouped scan
# and gate-less squared-ReLU MLP blocks); then the verify walk on the device.
test-metal-mamba2: runner $(TEST_GPU_ID) $(TEST_SPEC_ID)
ifeq ($(BUILD_OS),Darwin)
	@set -e; for c in 40:1 72:2 128:2; do w=$${c%%:*}; gr=$${c##*:}; \
	  HYBRID_TEST_AMP=1 HYBRID_TEST_STATE=$$w HYBRID_TEST_GROUPS=$$gr \
	    $(PYTHON) scripts/make-test-hybrid.py test-m2-s$$w-g$$gr --dense --rope > /dev/null; \
	  f=test-m2-s$$w-g$$gr.gguf; \
	  GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f > test-metal-mamba2.out 2>&1 || { cat test-metal-mamba2.out; exit 1; }; \
	  if grep -q 'skipped' test-metal-mamba2.out; then cat test-metal-mamba2.out; \
	    echo "test-metal-mamba2: $$f did not run on the device"; exit 1; fi; \
	  echo "$$f: $$(tail -1 test-metal-mamba2.out)"; \
	  ./$(TEST_SPEC_ID) $$f | tail -1 | grep -q 'ok (gpu' || { ./$(TEST_SPEC_ID) $$f; exit 1; }; \
	done; \
	$(PYTHON) scripts/make-test-nemotron.py test-m2-nemotron > /dev/null; f=test-m2-nemotron.gguf; \
	GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f > test-metal-mamba2.out 2>&1 || { cat test-metal-mamba2.out; exit 1; }; \
	if grep -q 'skipped' test-metal-mamba2.out; then cat test-metal-mamba2.out; \
	  echo "test-metal-mamba2: $$f did not run on the device"; exit 1; fi; \
	echo "$$f: $$(tail -1 test-metal-mamba2.out)"; \
	./$(TEST_SPEC_ID) $$f | tail -1 | grep -q 'ok (gpu' || { ./$(TEST_SPEC_ID) $$f; exit 1; }; \
	echo "test-metal-mamba2: ok"
else
	@echo "test-metal-mamba2 skipped: macOS-only backend"
endif

# The shared expert and qwen35moe on Metal (R4.27): the gated shared expert
# (Qwen2-MoE form, with and without its scalar router: the dense-equivalent
# shexp and shexpg fixtures) and the qwen35moe toy (the Gated DeltaNet trunk,
# routed experts and a sigmoid-gated shared expert on every block) at head
# widths 8, 40, 72 and 128, to the CPU's logits at 1e-5 of range. A dropped
# sigmoid or a dropped shared-expert add fails every gated fixture by 2.7e-3
# or more (measured 2026-11-02). The wide fixture also rotates one quarter of each attention head.
# Its 256-wide routed and shared experts, ssm_alpha and ssm_beta can all be quantized to Q8_0
# as in MiniCPM-V 4.7, or to Q4_K.
test-metal-qwen35moe: runner $(TEST_GPU_ID) $(TEST_SPEC_ID)
ifeq ($(BUILD_OS),Darwin)
	@set -e; $(PYTHON) scripts/make-test-moe.py test-moe-fixture > /dev/null; \
	ORNITH_TEST_MOE=1 $(PYTHON) scripts/make-test-ornith.py test-ornith-moe.gguf > /dev/null; \
	for w in 40 72 128; do \
	  ORNITH_TEST_MOE=1 ORNITH_TEST_STATE=$$w $(PYTHON) scripts/make-test-ornith.py test-ornith-moe-s$$w.gguf > /dev/null; done; \
	ORNITH_TEST_MOE=1 ORNITH_TEST_STATE=64 ORNITH_TEST_FF=256 ORNITH_TEST_FFE=256 ORNITH_TEST_ROPE=16 $(PYTHON) scripts/make-test-ornith.py test-ornith-moe-wide.gguf > /dev/null; \
	for q in q8_0 q4_k; do \
	  ./$(RUNNER_EXE) -m test-ornith-moe-wide.gguf --quantize test-ornith-moe-wide-$$q.gguf --quant $$q > /dev/null 2>&1; done; \
	for f in test-moe-fixture.shexp.gguf test-moe-fixture.shexpg.gguf test-ornith-moe.gguf \
	         test-ornith-moe-s40.gguf test-ornith-moe-s72.gguf test-ornith-moe-s128.gguf \
	         test-ornith-moe-wide.gguf test-ornith-moe-wide-q8_0.gguf test-ornith-moe-wide-q4_k.gguf; do \
	  GPU_ID_LIMIT=1e-5 ./$(TEST_GPU_ID) $$f > test-metal-qwen35moe.out 2>&1 || { cat test-metal-qwen35moe.out; exit 1; }; \
	  if grep -q 'skipped' test-metal-qwen35moe.out; then cat test-metal-qwen35moe.out; \
	    echo "test-metal-qwen35moe: $$f did not run on the device"; exit 1; fi; \
	  echo "$$f: $$(tail -1 test-metal-qwen35moe.out)"; \
	  ./$(TEST_SPEC_ID) $$f | tail -1 | grep -q 'ok (gpu' || { ./$(TEST_SPEC_ID) $$f; exit 1; }; \
	done; echo "test-metal-qwen35moe: ok"
else
	@echo "test-metal-qwen35moe skipped: macOS-only backend"
endif

# The dense qwen35 hybrid on Metal, every file held to the tight bound (its residue is 1.2e-8 to 6e-7 of the
# range): the toy and state widths 40, 72 and 128; then the MiMo-V2.6-Distill / Qwen3.5-9B shape at fixture scale,
# 256 wide with a 256 FFN, whole-head RoPE and ORNITH_TEST_ROPE=16 (16 of each 64-wide head rotated, MRoPE sections
# [3, 3, 2, 0], the published 64-of-256 with [11, 11, 10, 0] scaled), and that file rewritten in the Q4_K_M file's
# per-tensor mix (--type-plan: the DeltaNet's attn_qkv Q4_K and Q8_0, attn_gate Q4_K, Q6_K and Q8_0, ssm_out Q8_0
# and Q6_K, alpha and beta F32 as published; the attention's q Q4_K, k, v and output Q8_0; the FFN Q4_K, Q6_K and
# Q8_0). A partial split of qwen35 is not served (the whole model takes the CPU), so no partial run here.
test-metal-qwen35: runner $(TEST_GPU_ID) $(TEST_SPEC_ID) test-ornith.gguf
ifeq ($(BUILD_OS),Darwin)
	@set -e; for w in 40 72 128; do \
	  ORNITH_TEST_STATE=$$w $(PYTHON) scripts/make-test-ornith.py test-ornith-s$$w.gguf > /dev/null; done; \
	ORNITH_TEST_STATE=64 ORNITH_TEST_FF=256 $(PYTHON) scripts/make-test-ornith.py test-ornith-mimo-full.gguf > /dev/null; \
	ORNITH_TEST_STATE=64 ORNITH_TEST_FF=256 ORNITH_TEST_ROPE=16 $(PYTHON) scripts/make-test-ornith.py test-ornith-mimo.gguf > /dev/null; \
	./$(RUNNER_EXE) -m test-ornith-mimo.gguf --quantize test-ornith-mimo-q4km.gguf --type-plan tests/fixtures/mimo-q4km.json > /dev/null 2>&1; \
	for f in test-ornith.gguf test-ornith-s40.gguf test-ornith-s72.gguf test-ornith-s128.gguf \
	         test-ornith-mimo-full.gguf test-ornith-mimo.gguf test-ornith-mimo-q4km.gguf; do \
	  $(GPU_ID_TIGHT) ./$(TEST_GPU_ID) $$f > test-metal-qwen35.out 2>&1 || { cat test-metal-qwen35.out; exit 1; }; \
	  if grep -q 'skipped' test-metal-qwen35.out; then cat test-metal-qwen35.out; \
	    echo "test-metal-qwen35: $$f did not run on the device"; exit 1; fi; \
	  echo "$$f: $$(tail -1 test-metal-qwen35.out)"; \
	  ./$(TEST_SPEC_ID) $$f | tail -1 | grep -q 'ok (gpu' || { ./$(TEST_SPEC_ID) $$f; exit 1; }; \
	done; echo "test-metal-qwen35: ok"
else
	@echo "test-metal-qwen35 skipped: macOS-only backend"
endif

# R3.25: the toy fixtures' honest device residue is 1e-8 to 2e-6 of the logit
# range on Metal and 1e-8 to 3.7e-6 on CUDA, and structural mistakes move them
# 2e-5 to 2e-3: rope skipped or one position off, K unrotated, the attention
# scale x1.05, the norm's eps dropped, the activation swapped all passed
# test-gpu-identity's cross-backend 2e-3 on one backend or both. A GPU host
# holds these fixtures to bounds well over their residue (GPU_ID_LIMIT only
# tightens): 1e-5 (30x and more on CUDA), and 2e-5 for spark (CUDA residue
# 3.7e-6). k_temp_live's decode crosses six temperature steps, so its 1e-5
# also holds the CUDA decode graph to each token's own temperature: a graph
# that replayed its capture position's factor measured 8.0e-4 there (R3.25
# CUDA half, 2026-11-02).
GPU_ID_TIGHT = GPU_ID_LIMIT=1e-5
GPU_ID_TIGHT_SPARK = GPU_ID_LIMIT=2e-5
ifeq ($(BUILD_OS),Darwin)
# test-prefix compares a reused prefix's last row with a cold prefill's, and
# a row the GEMM tiles computed differs from the identity matvec's by about
# 1.6e-5 of range on test.gguf (the tiles stage activations at half
# precision): its Metal bound is 1e-4 (R3.24 (b), 2026-10-31)
METAL_PREFIX_TIGHT = GPU_ID_LIMIT=1e-4
endif

# `make test` is three targets run one after another: the C gates, the batch
# gates (the microbatch byte-identity family, long and independent), and the
# python target (the client tests and the root pytest). A local run keeps the
# same order and load as the one recipe this used to be; CI runs the three as
# parallel jobs on macOS and Windows (R6.13 step 2), where the root pytest
# also runs under pytest-xdist when PYTEST_WORKERS is set.
test:
	@mkdir -p $(GATE_FAILURES_DIR) && : > "$$GATE_FAILURES"
	$(MAKE) --no-print-directory test-gates PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-python PYTHON="$(PYTHON)"
	@sh scripts/gate-summary.sh "$$GATE_FAILURES" test
test: SHELL := $(GATE_SHELL)
test: export GATE_FAILURES := $(GATE_FAILURES_DIR)/gate-failures-test

test-gates:
	@mkdir -p $(GATE_FAILURES_DIR) && : > "$$GATE_FAILURES"
	$(MAKE) --no-print-directory test-gates-core PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-gates-batch PYTHON="$(PYTHON)"
	@sh scripts/gate-summary.sh "$$GATE_FAILURES" test-gates
test-gates: SHELL := $(GATE_SHELL)
test-gates: export GATE_FAILURES := $(GATE_FAILURES_DIR)/gate-failures-test-gates

# R6.68.15: in the gates a CUDA decode graph that does not capture or launch
# ends the run (RUNNER_REQUIRE_GRAPH_CAPTURE, src/cuda.c) instead of falling
# back to plain launches with one stderr line no gate reads: a shared-expert
# MoE decoded without its graph that way. A decode that is eager by design
# (experts on the host, eager MoE routing, a recurrent family not captured)
# prints why and runs. No effect on CPU and Metal builds.
test-gates-core test-gates-batch test-cuda-%: export RUNNER_REQUIRE_GRAPH_CAPTURE = 1

# R3.68: the KV restores on the Apple GPU at a 16-row step
# (tests/test_metal_kv_restores.py: a preamble snapshot and a named-context
# snapshot loaded into a fresh process, whose cache must grow past them, and a
# prefix-cache fork), and the grow tests themselves. The prefix, named-context,
# snapshot and session files run again at that step too, though most of their
# cases pass --gpu off and so reach no Metal path. RUNNER_TEST_METAL_KV_STEP is the gate arm;
# the Metal lane (test-metal) runs it, and on a host without Metal it changes
# nothing, so the target says NOT RUN there.
.PHONY: test-metal-kv-grow
test-metal-kv-grow: runner test.gguf test-python-deps
ifeq ($(UNAME_S),Darwin)
	RUNNER_TEST_METAL_KV_STEP=16 $(PYTHON) -m pytest -q -rs -p no:cacheprovider --junitxml=.build/ci/metal-kv-grow.xml \
	  tests/test_kv_snapshots.py tests/test_prefix_budget.py tests/test_named_contexts.py \
	  tests/test_server_sessions.py tests/test_metal_kv_grow.py tests/test_metal_kv_restores.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/metal-kv-grow.xml
else
	@echo "test-metal-kv-grow: NOT RUN, the Metal backend's growing KV cache (this host has no Metal)"
endif

# R6.91: the sampler gives a NaN logit no mass, in the default, a portable and a
# strict (T3 float flags) build: tests/test_sample_nan.c compiled three ways and
# R20: the PE build-id walker (src/pe_buildid.h) on crafted header buffers
# (tests/test_pe_buildid.c): every inconsistency gives false, never a fault.
# Under ASan and UBSan where the toolchain has them (MinGW has neither), so a
# read past a buffer fails the test instead of passing by luck.
PE_SAN := $(if $(filter Windows,$(BUILD_OS)),,-fsanitize=address,undefined -fno-omit-frame-pointer)
.PHONY: test-pe-buildid
test-pe-buildid: tests/test_pe_buildid.c src/pe_buildid.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) $(PE_SAN) -I src tests/test_pe_buildid.c -o test-pe-buildid$(if $(filter Windows,$(BUILD_OS)),.exe,)
	./test-pe-buildid$(if $(filter Windows,$(BUILD_OS)),.exe,)

# checked by scripts/check-sample-nan.sh, whose control is the finite picks of
# main's sampler at SN_BASE.
SN_EXT := $(if $(filter %.exe,$(RUNNER_EXE)),.exe,)
# a portable build has the compiler read pmath.h first in every unit (R6.86)
SN_PMATH := -include src/pmath.h $(if $(filter Linux,$(BUILD_OS)),-D_GNU_SOURCE,) \
            $(if $(filter Windows,$(BUILD_OS)),-D_CRT_RAND_S=,)
SN_PORTABLE := $(CFLAGS) -DRUNNER_PORTABLE_MATH $(SN_PMATH)
SN_STRICT := $(filter-out -ffast-math,$(CFLAGS)) -fno-fast-math -ffp-contract=off \
             -DRUNNER_PORTABLE_MATH -DRUNNER_CANON_KERNELS -DRUNNER_T3_BUILD $(SN_PMATH)
SN_BASE := 6e035a770e5952c873c6170c37e1a857985eb48f
test-sample-nan: tests/test_sample_nan.c src/sample.c scripts/check-sample-nan.sh $(PMATH_OBJ) $(HDR)
	$(CC) $(CFLAGS) -I src tests/test_sample_nan.c src/sample.c $(PMATH_OBJ) -o test-sample-nan-default$(SN_EXT) $(LDFLAGS)
	$(CC) $(SN_PORTABLE) -I src tests/test_sample_nan.c src/sample.c $(PMATH_OBJ) -o test-sample-nan-portable$(SN_EXT) $(LDFLAGS)
	$(if $(filter Windows,$(BUILD_OS)),,$(CC) $(CFLAGS) -fsanitize=address -fno-omit-frame-pointer -I src tests/test_sample_nan.c src/sample.c $(PMATH_OBJ) -o test-sample-nan-asan $(LDFLAGS))
	$(CC) $(SN_STRICT) -I src tests/test_sample_nan.c src/sample.c $(PMATH_OBJ) -o test-sample-nan-strict$(SN_EXT) $(LDFLAGS)
	sh scripts/check-sample-nan.sh "$(SN_EXT)" $(SN_BASE) $(CC) $(CFLAGS) -- $(PMATH_OBJ) $(LDFLAGS)

test-gates-core: $(TEST_QWEN4_TRAIN_GRAD) $(OBJDIR)/test-kv-lazy-h32.gguf test-deepseek2.gguf test-deepseek2-wide.gguf test-spec-cpu-granite.gguf \
                 test-spec-cpu-granite-dense.gguf test-spec-cpu-nemotron.gguf test-bridge-nemo.gguf test-spark.gguf \
                 test-spark-swa.gguf test-noisy-norms.gguf test-load-oom-g4h.gguf test-load-oom-mtp.gguf \
                 test-load-oom-ffw.gguf test-load-oom-moe.afmoe-plain.gguf test-load-oom-moe.gemma4-moe.gguf \
                 test-load-oom-moe.ggroup.gguf test-load-oom-moe.gptoss-mxfp4.gguf test-load-oom-moe.moe4.gguf \
                 test-load-oom-moe.rsigmoid.gguf test-load-oom-moe.shexp.gguf test-load-oom-moe.shexpg.gguf \
                 test-load-oom-hybrid.gguf test-load-oom-nemotron.gguf \
                 test-load-oom-cut.gguf test-head-pool test-python-deps test-sample-nan test-pe-buildid $(TEST_SAMPLE_ORDER) $(TEST_JSON_SCHEMA) $(TEST_SVAL_WALK) $(TEST_JSRE) $(TEST_JSON_OOM) $(TEST_MICRO_SCHED) $(TEST_SCHEMA_OOM) $(TEST_SAMPLER) $(TEST_LORA_GRAD) $(TEST_INKLING2_GRAD) $(TEST_VISION_LORA_GRAD) $(TEST_FULL_GRAD) $(TEST_DPO_GRAD) $(TEST_KD_GRAD) $(TEST_MVT) $(TEST_TRAIN_GPU) $(TEST_MVCANON) \
      $(TEST_TOKENIZER) $(TEST_TOK_MERGE) $(TEST_TOKENIZER_OOM) $(TEST_TOK_CLASSES) $(TEST_TEMPLATE) $(TEST_PROMPT_MARKS) \
      $(TEST_TEMPLATE_OOM) $(TEST_ATEM_OOM) $(TEST_TEMPLATE_FAMILIES) \
      $(OBJDIR)/test-kv-lazy-h32.gguf \
      $(TEST_TOOLS) $(TEST_SHARED) $(TEST_MLOCK) test-es-mlock.gguf $(TEST_WILLNEED) $(TEST_POPULATE) $(TEST_SPAWN_EINTR) $(TEST_FILE_ID) $(TEST_SPEC_ID) $(TEST_BIND) $(TEST_HOST_HEADER) \
      $(TEST_PREFIX) $(TEST_GRAMMAR_FF) $(TEST_CHOICE_MASS) $(TEST_LOOKUP_DRAFT) $(TEST_VRAMREG) $(TEST_UPLOAD_REPORT) $(TEST_KV_TOL) $(TEST_PREFILL_BITS) $(TEST_KV_FP4) $(TEST_CUDA_KVFP4) $(TEST_CUDA_QKNORM_FULL) $(TEST_CUDA_KV_LAZY) $(TEST_CUDA_HEAD_EPILOGUE) $(TEST_CUDA_VMM) $(OBJDIR)/test-vmm-moe256-q8.gguf $(TEST_TC_TOL) $(TEST_MV_TOL) $(TEST_ATTN_TOL) $(TEST_GPU_ID) $(TEST_MOE_TOL) $(TEST_MOE_ROUTER) $(TEST_PAGING_WARN) $(TEST_AUTOFIT) $(TEST_RESP_SM_DEP) \
      $(TEST_QUANTS_SIMD) $(TEST_IQ_DECODE) $(TEST_KQ_STAGE) $(TEST_QUANT_KAT) $(TEST_NVFP4_SEGT) $(TEST_METAL_ADMISSION) $(TEST_UTF8_CONSOLE_DEP) $(RUNNER_NO_MANIFEST) \
      $(TEST_QUANTIZE) $(TEST_QUANTIZE_OOM) $(TEST_LINEAGE_OOM) $(TEST_DERIVE_OOM) test-lora.full.gguf \
      $(TEST_VRAM_ROLLBACK) $(TEST_GGUF_GETTERS) $(TEST_HFHUB) $(TEST_GGUF_SPLIT) $(TEST_PARSE) $(TEST_ENVELOPE) $(TEST_TRAIN_RECORD) $(TEST_SHA256) $(TEST_ED25519) $(TEST_MLDSA) $(TEST_PMATH) $(TEST_PMATH_EXPF) $(TEST_PMATH_EXPF_DEFAULT) $(TEST_PMATH_SOFTMAX) $(TEST_PMATH_GATE) $(TEST_FPCLASS) $(TEST_ACT) $(TEST_ECDSA) $(TEST_WATERMARK) $(TEST_CANON_KERNELS) \
      $(TEST_THREAD_DEFAULT) $(TEST_TPOOL_SPIN) $(TEST_SLOW_NOTE) $(TEST_INKLING2_THREADS) $(TEST_INKLING2_FAST) $(INKLING2_TINY_DENSE) $(TEST_INKLING2_REQUANT) $(INKLING2_TINY_VARIED) $(TEST_INKLING2_KVQ8) $(TEST_INKLING2_VERIFY) $(INKLING2_VERIFY_FIXTURE) $(TEST_NVFP4_DOT) $(TEST_URING_ECACHE) $(TEST_RANS) $(TEST_INKLING2_VMATH) $(TEST_SEND_ERROR) \
      $(TEST_INKLING2) $(TEST_INKLING2_PROVIDER) $(TEST_INKLING2_GGUF) $(INKLING2_READ) $(TEST_KIMI) \
      $(TEST_MODEL_LOAD_FAILURE) $(TEST_MODEL_LOAD_OOM) $(TEST_MV_SCRATCH) $(TEST_MOE_HOST_BRIDGE) $(TEST_LORA_CHAINS) $(TEST_MVT_CHAINS) $(TEST_DN_RECURRENCE) $(TEST_ATTN_BW) $(TEST_RESTART) $(TEST_PFX_PERSIST) $(TEST_KVSNAP_REPLACE) $(TEST_PARTIAL_FDOPEN) \
      $(TEST_SCHED_TURN) $(TEST_STREAM_OUT) $(TEST_RESIDENCY) $(TEST_CAPACITY) $(TEST_BUDGET) $(TEST_ATTRIB_DEP) \
      $(TEST_STOP_CONSTRAINT) $(TEST_MSG_OOM_DEP) $(TEST_SESSION_DF_DEP) $(TEST_RECURRENT) $(TEST_LONGROPE) $(TEST_PREFILL_BATCH) test-phi3-longrope.gguf $(TEST_PENALTY_WINDOW) $(TEST_ROPE_YARN) $(TEST_ATTN_SCALE) $(TEST_DOT_ROUTE) $(TEST_REQUEST_STOP) \
      runner test.gguf test-q8.gguf test-bf16.gguf test-q4k.gguf test-q5k.gguf test-q6k.gguf test-q40.gguf test-q3k-prefill.gguf $(PREFILL_IQ_FIXTURES) $(PREFILL_SPLITK_FIXTURES) test-mxfp4-prefill.gguf $(PREFILL_PERCOL_FIXTURES) test-oddff.gguf test-oddff-f16.gguf test-ornith.gguf test-clef.gguf test-ornith-draft.gguf test-yarn.gguf test-rope-local.gguf \
      test-qk.gguf test-gemma3.gguf test-gemma4.gguf test-es.gguf test-muse.gguf test-granite.gguf \
      test-gemma3-62.gguf test-gemma3-26.gguf test-qwen4exp.gguf test-lfm2.gguf test-lfm2-moe.gguf
	$(MAKE) --no-print-directory test-gates-core-run PYTHON="$(PYTHON)"
# test-gates-core's gates, in their order, under the gate shell (R6.161.6): its prerequisites
# above are built by the ordinary shell, this target has none, so the shell is
# never inherited by a compile.
.PHONY: test-gates-core-run
test-gates-core-run: SHELL := $(GATE_SHELL)
test-gates-core-run: export GATE_FAILURES := $(GATE_FAILURES_DIR)/gate-failures-test-gates-core-run
test-gates-core-run:
	@mkdir -p $(GATE_FAILURES_DIR) && : > "$$GATE_FAILURES"
	./$(TEST_RECURRENT)
	RECURRENT_FIXTURE=test-lfm2.gguf ./$(TEST_RECURRENT)
	RECURRENT_FIXTURE=test-lfm2-moe.gguf ./$(TEST_RECURRENT)
	./$(TEST_URING_ECACHE)
	./$(TEST_RANS)
	./$(TEST_LONGROPE)
	./$(TEST_KIMI)
	@set -e; \
	$(PYTHON) scripts/make-test-model.py --wide test-prefill-wide.gguf > /dev/null; \
	for q in q4_k q6_k; do \
	  ./$(RUNNER_EXE) -m test-prefill-wide.gguf --quantize test-prefill-wide-$$q.gguf --quant $$q > /dev/null 2>&1; \
	done; \
	MOE_TEST_WIDE=32 $(PYTHON) scripts/make-test-moe.py test-prefill-moe > /dev/null; \
	./$(RUNNER_EXE) -m test-prefill-moe.wide.gguf --quantize test-prefill-moe-q8.gguf --quant q8_0 > /dev/null 2>&1; \
	$(PYTHON) scripts/make-test-nemotron.py test-prefill-rec-nemotron > /dev/null; \
	$(PYTHON) scripts/make-test-hybrid.py test-prefill-rec-hybrid > /dev/null; \
	$(PYTHON) scripts/make-test-ornith.py test-prefill-rec-ornith.gguf > /dev/null; \
	$(PYTHON) scripts/make-test-qwen4exp.py test-prefill-rec-qwen4exp.gguf > /dev/null; \
	QWEN4EXP_TEST_FUSED=1 QWEN4EXP_TEST_TOPK=8 $(PYTHON) scripts/make-test-qwen4exp.py test-prefill-qsa-qwen4exp.gguf > /dev/null; \
	$(PYTHON) scripts/make-test-model.py --eseries 0,16 test-prefill-eseries-ple.gguf > /dev/null; \
	echo "./$(TEST_PREFILL_BATCH) test-prefill-*.gguf"; \
	./$(TEST_PREFILL_BATCH) test-prefill-wide-q4_k.gguf test-prefill-wide-q6_k.gguf \
	  test-prefill-moe-q8.gguf test-prefill-moe.gptoss-mxfp4.gguf \
	  test-prefill-rec-nemotron.gguf test-prefill-rec-hybrid.gguf test-prefill-rec-ornith.gguf \
	  test-prefill-rec-qwen4exp.gguf test-prefill-eseries-ple.gguf; \
	RUNNER_ALLOW_UNVERIFIED_QWEN4=1 ./$(TEST_PREFILL_BATCH) --qsa-verify-state test-prefill-qsa-qwen4exp.gguf; \
	rm -f test-prefill-wide*.gguf test-prefill-moe*.gguf test-prefill-rec-* test-prefill-qsa-qwen4exp.gguf test-prefill-eseries-ple.gguf
	@# qwen4exp: chunked prefill must equal the single-shot prefill (the PLE
	@# conv history carries across batches; llama.cpp's does not), and a row
	@# scored out of a batch (the per-row hyper-connection head) must equal
	@# the same row scored alone. Found: the conv kernel scratch overran its
	@# region at every batch size, and the per-row head read the stream mean.
	./runner -m test-qwen4exp.gguf -p "hello world one two three four" -n 4 --temp 0 --gpu off -c 128 > test-qwen4exp.a.out 2>/dev/null
	./runner -b 3 -m test-qwen4exp.gguf -p "hello world one two three four" -n 4 --temp 0 --gpu off -c 128 > test-qwen4exp.b.out 2>/dev/null
	@# bytes, via python: the Windows CI shell (MSYS2) has no cmp
	$(PYTHON) -c "import sys; a=open('test-qwen4exp.a.out','rb').read(); b=open('test-qwen4exp.b.out','rb').read(); print('qwen4exp chunked vs single-shot prefill: %s' % ('identical' if a==b else 'DIFFER')); sys.exit(0 if a==b else 1)"
	@# a row scored out of a batch (the per-row hyper-connection head) equals the
	@# same row scored alone, bytes: on the CPU a chunked score is a prefill pass at
	@# every width (R4.51), so one-row chunks (RUNNER_SPEC_BATCH=1) are the row alone
	@# on the same route, and a wider chunk (-b 8) moves no row either. The verify
	@# round's own identity with the solo step is tests/test_spec_identity.c's.
	RUNNER_SCORE_CHUNKED=1 ./runner -b 3 -m test-qwen4exp.gguf --score -p "hello world one two three four five six" --gpu off -c 128 > test-qwen4exp.a.out 2>/dev/null
	RUNNER_SCORE_CHUNKED=1 RUNNER_SPEC_BATCH=1 ./runner -b 3 -m test-qwen4exp.gguf --score -p "hello world one two three four five six" --gpu off -c 128 > test-qwen4exp.b.out 2>/dev/null
	RUNNER_SCORE_CHUNKED=1 ./runner -b 8 -m test-qwen4exp.gguf --score -p "hello world one two three four five six" --gpu off -c 128 > test-qwen4exp.c.out 2>/dev/null
	$(PYTHON) -c "import json,sys; r=[json.load(open('test-qwen4exp.%s.out' % k)) for k in 'abc']; rows=[x['score_route']['paths']['keep']['rows_max'] for x in r]; same=r[0]['logprobs']==r[1]['logprobs']==r[2]['logprobs']; print('qwen4exp chunked score, 3-row chunks against one-row and 8-row: %d positions, rows %s, %s' % (len(r[0]['logprobs']), rows, 'identical' if same else 'DIFFER')); sys.exit(0 if same and rows==[3,1,8] and len(r[0]['logprobs'])==56 else 1)"
	rm -f test-qwen4exp.a.out test-qwen4exp.b.out test-qwen4exp.c.out
	./$(TEST_ATTN_SCALE) test-gemma3-62.gguf test-gemma3-26.gguf
	./$(TEST_DOT_ROUTE) test-q8.gguf
	$(PYTHON) scripts/check-ptx-roster.py src/cuda.c src/kernels_ptx.h
	$(PYTHON) scripts/check-ptx-isa.py --self-test src/kernels_ptx.h src/kernels_ptx80.h src/kimi_ptx.h
	$(PYTHON) scripts/ptx-param-counts.py --check
	$(PYTHON) scripts/check-ci-roster.py
	$(PYTHON) scripts/check-fpclass.py
	$(PYTHON) scripts/template-conformance.py --cites-only
	$(PYTHON) scripts/check-agent-docs.py --self-test
	$(PYTHON) scripts/check-agent-docs.py AGENTS.md CLAUDE.md
	./$(TEST_PENALTY_WINDOW) test.gguf
	./$(TEST_REQUEST_STOP)
	./$(TEST_LORA_GRAD)
	./$(TEST_FULL_GRAD) test.gguf test-q8.gguf
	./$(TEST_DPO_GRAD)
	./$(TEST_KD_GRAD)
	./$(TEST_KD_GRAD) test-granite.gguf test-lora-granite.full.gguf
	./$(TEST_KD_GRAD) test-gemma4.gguf test-lora-gemma4.full.gguf
	@# and against a QUANTIZED base: the transposed quantized matvec (dx =
	@# W^T dy through frozen Q8_0 rows) is the one genuinely new kernel
	@# family here, so it gets its own gradient gate
	./$(TEST_LORA_GRAD) test-q8.gguf test-lora-q8.full.gguf
	@# and on NoPE layers with the attention temperature live: the recompute
	@# and the backward must match the serving forward (no rope, Q scaled)
	./$(TEST_LORA_GRAD) test-nope.gguf test-lora-nope.full.gguf
	@# and with partial-dimension rope (R8.16): the transpose rotates only
	@# the rope_dim dims, pairs (llama) and split halves (neox)
	./$(TEST_LORA_GRAD) test-prope.gguf test-lora-prope.full.gguf
	./$(TEST_LORA_GRAD) test-prope-neox.gguf test-lora-prope-neox.full.gguf
	@# and through the Gated DeltaNet recurrence (R8.16), qwen35 and clef:
	@# per-slot directions and the exact-zero probe on top ("slots"), since
	@# the whole-adapter direction missed a dropped decay or gate term
	./$(TEST_LORA_GRAD) test-ornith.gguf test-lora-ornith.full.gguf slots
	./$(TEST_LORA_GRAD) test-clef.gguf test-lora-clef.full.gguf slots
	@# R8.9.4: granite's muP scalars (residual and logit scale, fixed
	@# attention scale, tied output) and muse-glimmer's output gate, sandwich
	@# norms, sliding window and softcapped head, all through the adjoint
	./$(TEST_LORA_GRAD) test-granite.gguf test-lora-granite.full.gguf
	./$(TEST_LORA_GRAD) test-muse.gguf test-lora-muse.full.gguf
	./$(TEST_LORA_GRAD) test-spark.gguf test-lora-spark.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-spark-swa.gguf test-lora-spark-swa.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-stablelm.gguf test-lora-stablelm.full.gguf strict,kvf32,slots
	@# R4.50.3: olmo2's post-norm-only blocks (identity input adjoints, the post-norms' adjoints) and its
	@# full-width QK norm (one group over q_dim / kv_dim), per slot; on a full-width QK norm the gate also runs its
	@# live control, a per-head QK-norm adjoint it must fail
	@# with f32 KV rows (kvf32): f16 rows' rounding, amplified by the branch norms, leaves a third of the per-
	@# coordinate differences unresolved there and blurs the live control's k slot
	./$(TEST_LORA_GRAD) test-olmo2.gguf test-lora-olmo2.full.gguf slots,kvf32
	./$(TEST_LORA_GRAD) test-olmo2-plain.gguf test-lora-olmo2-plain.full.gguf slots,kvf32
	@# R8.9.5: gemma3's tanh-GELU gated FFN, the first refusal gemma3/gemma4
	@# hit under --train -- act_f/act_d beside the SiLU pair, gated_act
	@# itself recomputed at the tape site so serving and training agree
	./$(TEST_LORA_GRAD) test-gemma3.gguf test-lora-gemma3.full.gguf
	@# R8.27: Apertus's ungated xIELU FFN at the published eps (every coordinate),
	@# then with a wide eps that feeds the middle piece: xIELU jumps at 0 there, a
	@# finite difference crossing it is noise, so the directional derivative and
	@# the cosine are its checks (stiff)
	./$(TEST_LORA_GRAD) test-apertus-train.gguf test-lora-apertus.full.gguf
	./$(TEST_LORA_GRAD) test-apertus-wide.gguf test-lora-apertus-wide.full.gguf stiff
	@# R8.9.6: gemma-4 dense (weightless V norm), absent-V layers, and the
	@# E-series (shared KV + per-layer embeddings) as a stiff fixture: the
	@# whole-adapter directional derivative and the cosine are its checks
	./$(TEST_LORA_GRAD) test-gemma4.gguf test-lora-gemma4.full.gguf
	@# R17.3: an attention-only adapter on a sparse-MoE model, the backward
	@# through the frozen experts and the router (renormalized top-k, and the
	@# plain softmax over all experts), held per coordinate to 0.5%
	./$(TEST_LORA_GRAD) test-moe-train.moe4-train.gguf test-lora-moe4.full.gguf strict
	./$(TEST_LORA_GRAD) test-moe-train.moe4-train-nonorm.gguf test-lora-moe4n.full.gguf strict
	@# R6.68.92: the same two under RUNNER_MOE_REPLAY, the trace forcing
	@# experts 3 and 0 at each of the window's 14 positions and 2 layers. The
	@# taped forward routes as pinned, and so must the backward's recompute,
	@# or the gradient is taken through other experts than the loss
	$(PYTHON) -c "import json; print('\n'.join(json.dumps({'pos': p, 'layer': l, 'experts': [3, 0]}) for p in range(14) for l in range(2)))" > test-moe4-replay.jsonl
	RUNNER_MOE_REPLAY=test-moe4-replay.jsonl ./$(TEST_LORA_GRAD) test-moe-train.moe4-train.gguf test-lora-moe4.full.gguf strict
	RUNNER_MOE_REPLAY=test-moe4-replay.jsonl ./$(TEST_LORA_GRAD) test-moe-train.moe4-train-nonorm.gguf test-lora-moe4n.full.gguf strict
	@# GPT-OSS, live routing. The F32 fixture exercises the clamps and biases.
	@# With MXFP4 experts the default 1e-2 step has 4% truncation error at
	@# attention output B[0]. At 1.25e-3 all 48 samples per file resolve.
	./$(TEST_LORA_GRAD) test-moe-train.gptoss-train.gguf test-lora-gptoss.full.gguf strict,kvf32,slots
	RUNNER_FD_EPS=0.00125 ./$(TEST_LORA_GRAD) test-moe-train.gptoss-mxfp4.gguf test-lora-gptoss-mxfp4.full.gguf strict,kvf32,slots
	RUNNER_FD_EPS=0.00125 ./$(TEST_LORA_GRAD) test-moe-train.gptoss-top1.gguf test-lora-gptoss-top1.full.gguf strict,kvf32,slots
	RUNNER_FD_EPS=0.00125 ./$(TEST_LORA_GRAD) test-moe-train.gptoss-yarn.gguf test-lora-gptoss-yarn.full.gguf strict,kvf32,slots
	@# deepseek2's naive multi-head latent attention (attn_q, attn_kv_a_mqa, attn_kv_b, attn_output: the rope key
	@# read by every head, the latent norm), dense and with V2-Lite's FFN (a dense lead, routed experts with the
	@# router widened, a shared expert), and the shared expert on a llama MoE ungated and sigmoid-gated: f32 KV rows
	@# (kvf32: the f16 rows staircase a layer-0 coordinate by 0.04 on the MoE file) and the MoE file's routing
	@# pinned (unpinned at alpha 8, one coordinate's difference crosses a routing flip), held to 0.5% per coordinate
	@# and per slot
	./$(TEST_LORA_GRAD) test-deepseek2.gguf test-lora-ds2.full.gguf strict,kvf32,slots
	$(PYTHON) -c "import json; print('\n'.join(json.dumps({'pos': p, 'layer': l, 'experts': [3, 0]}) for p in range(14) for l in (1, 2)))" > test-ds2moe-replay.jsonl
	RUNNER_MOE_REPLAY=test-ds2moe-replay.jsonl ./$(TEST_LORA_GRAD) test-ds2moe.gguf test-lora-ds2moe.full.gguf strict,kvf32,slots
	@# unpinned too, at alpha 4, where no coordinate's difference crosses a routing flip
	./$(TEST_LORA_GRAD) test-ds2moe.gguf test-lora-ds2moe-a4.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-moe-train.shexp.gguf test-lora-shexp.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-moe-train.shexpg.gguf test-lora-shexpg.full.gguf strict,kvf32,slots
	@# granitehybrid's Mamba-2 blocks: in_proj and out_proj's adapters through the conv, dt's softplus, the scan (its
	@# states checkpointed every sqrt(T) positions and recomputed a segment at a time) and the gated grouped norm
	./$(TEST_LORA_GRAD) test-m2t-s8g1.gguf test-lora-m2t-s8g1.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-m2t-s40g2.gguf test-lora-m2t-s40g2.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-m2t-s72g4.gguf test-lora-m2t-s72g4.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-m2t-s128g1.gguf test-lora-m2t-s128g1.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-m2t-sparse.gguf test-lora-m2t-sparse.full.gguf strict,kvf32,slots
	@# k2-horizon's grouped RMSNorm: each slice's adjoint against its slice of the weight (xnorm_bw) at the attention,
	@# FFN and final norms
	./$(TEST_LORA_GRAD) test-k2h-g1.gguf test-lora-k2h-g1.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-k2h-g2.gguf test-lora-k2h-g2.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-k2h-g4.gguf test-lora-k2h-g4.full.gguf strict,kvf32,slots
	@# qwen35moe: every Gated DeltaNet and attention site's adapter, the backward through the softmax router, the
	@# routed experts and the sigmoid-gated shared expert on the DeltaNet blocks as on the attention block. Routing
	@# pinned (experts 3, 0 and 5 at each of the window's 14 positions and 4 layers): unpinned, a coordinate's
	@# difference crosses a routing flip (the toy's attn_output 4% off), as on the deepseek2 MoE file
	$(PYTHON) -c "import json; print('\n'.join(json.dumps({'pos': p, 'layer': l, 'experts': [3, 0, 5]}) for p in range(14) for l in range(4)))" > test-qwen35moe-replay.jsonl
	RUNNER_MOE_REPLAY=test-qwen35moe-replay.jsonl ./$(TEST_LORA_GRAD) test-ornith-moe-train.gguf test-lora-ornith-moe.full.gguf strict,kvf32,slots
	RUNNER_MOE_REPLAY=test-qwen35moe-replay.jsonl ./$(TEST_LORA_GRAD) test-ornith-moe-wide-train.gguf test-lora-ornith-moe-wide.full.gguf strict,kvf32,slots
	@# Ministral 3's shape: the query wider than the model (16 heads of 64 over 768) on 4 KV heads, the YaRN rope and
	@# the attention temperature scaling Q from position 8 on
	./$(TEST_LORA_GRAD) test-ministral3-train.gguf test-lora-ministral3.full.gguf strict,kvf32,slots
	@# the MiMo-V2.6-Distill / Qwen3.5-9B shape: a partial RoPE (16 of 64 dims, MRoPE sections [3, 3, 2, 0]) on the
	@# full-attention block beside the DeltaNet blocks' attn_qkv, attn_gate, ssm_beta, ssm_alpha and ssm_out adapters
	./$(TEST_LORA_GRAD) test-ornith-mimo-train.gguf test-lora-ornith-mimo.full.gguf strict,kvf32,slots
	@# Mellum: 3:1 sliding/global attention, YaRN on the full layers only, Q/K norm and a renormalized softmax top-2
	@# router, the gradient through the frozen experts in F32, in the Q5_0 / Q8_0 down banks and in Q5_0 throughout.
	@# Routing pinned (experts 3 and 0 at each of the window's 14 positions and 4 layers): unpinned, a slot's
	@# directional step crosses a routing flip on the F32 file (attn_v off by 6%), as on the deepseek2 MoE file
	$(PYTHON) -c "import json; print('\n'.join(json.dumps({'pos': p, 'layer': l, 'experts': [3, 0]}) for p in range(14) for l in range(4)))" > test-mellum-replay.jsonl
	RUNNER_MOE_REPLAY=test-mellum-replay.jsonl ./$(TEST_LORA_GRAD) test-mellum-train.gguf test-lora-mellum-train.full.gguf strict,kvf32,slots
	RUNNER_MOE_REPLAY=test-mellum-replay.jsonl ./$(TEST_LORA_GRAD) test-mellum-train-mixed.gguf test-lora-mellum-train-mixed.full.gguf strict,kvf32,slots
	RUNNER_MOE_REPLAY=test-mellum-replay.jsonl ./$(TEST_LORA_GRAD) test-mellum-train-q5_0.gguf test-lora-mellum-train-q5_0.full.gguf strict,kvf32,slots
	@# lfm2's short-convolution blocks: shortconv.in_proj and shortconv.out_proj's adapters through B x, the causal
	@# depthwise convolution (kernel lengths 2, 3 and 8, a window from a zero ring) and the C gate, beside the
	@# attention blocks (QK norms), the final token_embd_norm, dense FFNs and lfm2moe's sigmoid router (its selection
	@# bias picks, the forward's own selection)
	./$(TEST_LORA_GRAD) test-lfm2t-d2.gguf test-lora-lfm2t-d2.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-lfm2t-d3.gguf test-lora-lfm2t-d3.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-lfm2t-d8.gguf test-lora-lfm2t-d8.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-lfm2t-m2.gguf test-lora-lfm2t-m2.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-lfm2t-m3.gguf test-lora-lfm2t-m3.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-lfm2t-m8.gguf test-lora-lfm2t-m8.full.gguf strict,kvf32,slots
	@# dense Nemotron-H: its Mamba-2 blocks without an FFN, its MLP blocks without a mixer (the squared ReLU's
	@# adjoint) and its NoPE attention blocks without an FFN
	./$(TEST_LORA_GRAD) test-nht-s8g2.gguf test-lora-nht-s8g2.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-nht-s40g1.gguf test-lora-nht-s40g1.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-nht-s72g4.gguf test-lora-nht-s72g4.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-nht-s128g2.gguf test-lora-nht-s128g2.full.gguf strict,kvf32,slots
	@# nemotron_h_moe: the first SSM block's adapters upstream of the MoE block, so their gradient crosses the frozen
	@# sigmoid router and the gate-less experts (routed and shared), plain, latent, with per-layer widths, and at 6 of 128
	./$(TEST_LORA_GRAD) test-nhm-moe.gguf test-lora-nhm-moe.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-nhm-lat.gguf test-lora-nhm-lat.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-nhm-het.gguf test-lora-nhm-het.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-nhm-r128.gguf test-lora-nhm-r128.full.gguf strict,kvf32,slots
	@# flint: attention sinks (one more logit in each softmax's denominator) on sliding and NoPE full layers with
	@# per-head QK norms, the sigmoid router renormalised over the top 2, the selection-only bias, the shared
	@# expert: the narrow file at alpha 8 with routing pinned (unpinned, a difference crosses a routing flip) and
	@# at alpha 4 unpinned, the selection bias, and 8 experts top 2 with the bias, wide
	$(PYTHON) -c "import json; print('\n'.join(json.dumps({'pos': p, 'layer': l, 'experts': [3, 0]}) for p in range(14) for l in (2, 3)))" > test-flint-replay.jsonl
	RUNNER_MOE_REPLAY=test-flint-replay.jsonl ./$(TEST_LORA_GRAD) test-flint-train.gguf test-lora-flint.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-flint-train.gguf test-lora-flint-a4.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-flint-train-sb.gguf test-lora-flint-sb.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-flint-train-w82sb.gguf test-lora-flint-w82sb.full.gguf strict,kvf32,slots
	@# afmoe (Arcee Trinity): the dense lead, the elementwise attention gate, per-head QK norms, NoPE global layers,
	@# the four sandwich norms, and the routed FFN behind its post-FFN norm (the experts' weighted sum and the
	@# ungated shared expert, then the norm's adjoint) under the sigmoid router's selection bias, renormalised and
	@# scaled weights; routing pinned (unpinned, a difference crosses a routing flip), f32 KV rows (the post-norms
	@# amplify the f16 rows' rounding into the loss, as on olmo2)
	@set -e; trap 'rm -f test-afmoe-replay.jsonl' EXIT; \
	$(PYTHON) -c "import json; print('\n'.join(json.dumps({'pos': p, 'layer': l, 'experts': [0, 5, 10, 15]}) for p in range(14) for l in range(2, 6)))" > test-afmoe-replay.jsonl; \
	RUNNER_MOE_REPLAY=test-afmoe-replay.jsonl ./$(TEST_LORA_GRAD) test-afmoe-train.gguf test-lora-afmoe.full.gguf strict,kvf32,slots
	@# gemma-4's dual-branch FFN: the dense branch's adapters through post_norm1, the routed branch through the frozen
	@# experts (pre_norm2, fused gate_up, the down scale, post_norm2) and the router (a softmax over the selected
	@# logits, its input the residual's weightless norm), plain and with the 31B's heterogeneous attention; and
	@# removed sublayers, whose branches the backward omits as the forward does
	./$(TEST_LORA_GRAD) test-moe-train.gemma4-moe.gguf test-lora-g4moe.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-moe-train.gemma4-moe-hetero.gguf test-lora-g4moeh.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-g4rm-attn1.gguf test-lora-g4rm-attn1.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-g4rm-mlp1.gguf test-lora-g4rm-mlp1.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-g4rm-attn1mlp0.gguf test-lora-g4rm-attn1mlp0.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-g4rm-attn0.gguf test-lora-g4rm-attn0.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-g4rm-both1.gguf test-lora-g4rm-both1.full.gguf strict,kvf32,slots
	./$(TEST_LORA_GRAD) test-g4v.gguf test-lora-g4v.full.gguf
	./$(TEST_LORA_GRAD) test-es8.gguf test-lora-es8.full.gguf stiff
	@# and with qwen3-style per-head QK norms in the layer: the norm adjoint
	@# sits between the rope adjoint and the projection backward
	./$(TEST_LORA_GRAD) test-qk.gguf test-lora-qk.full.gguf
	./$(TEST_INKLING2_GRAD) test-inkling2-train.gguf
	RUNNER_TEST_QWEN4_CHECKED_TOY=1 ./$(TEST_QWEN4_TRAIN_GRAD) test-fit-qwen4mtp.gguf
	RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=$(QWEN4_TRAIN_TOY)-routes.jsonl \
	    ./$(TEST_QWEN4_TRAIN_GRAD) $(QWEN4_TRAIN_TOY)-split.gguf $(QWEN4_TRAIN_TOY)-adapter.full.gguf
	RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=$(QWEN4_TRAIN_TOY)-routes.jsonl RUNNER_TRAIN_ROWS=5 \
	    ./$(TEST_QWEN4_TRAIN_GRAD) $(QWEN4_TRAIN_TOY)-fused.gguf $(QWEN4_TRAIN_TOY)-adapter.full.gguf
	RUNNER_ALLOW_UNVERIFIED_QWEN4=1 RUNNER_MOE_REPLAY=$(QWEN4_TRAIN_TOY)-routes.jsonl RUNNER_TRAIN_ROWS=5 \
	    RUNNER_QSA_REPLAY=$(QWEN4_TRAIN_TOY)-qsa \
	    ./$(TEST_QWEN4_TRAIN_GRAD) $(QWEN4_TRAIN_TOY)-sparse.gguf $(QWEN4_TRAIN_TOY)-adapter.full.gguf sparse
	./$(TEST_VISION_LORA_GRAD)
	@# R8.19: the same gates in --train-gpu's device mode (every weight
	@# product on the GPU, batch-invariant, not the CPU's bits): its own
	@# central differences hold its gradient only if the taped forward and
	@# the recompute see the same values. Forward rounds (and the head's rows
	@# with them) of 5 against the recompute's 14-position window, so a
	@# product whose columns depend on the batch shows. Runs on a CUDA device,
	@# or on Metal (the weight products alone there); skips without either.
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD)
	@# The same layer would be resident with f16. Its f32 K/V rows need the host attention backward.
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test.gguf test-lora.full.gguf kvf32
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-q8.gguf test-lora-q8.full.gguf
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-qk.gguf test-lora-qk.full.gguf
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-nope.gguf test-lora-nope.full.gguf
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-prope.gguf test-lora-prope.full.gguf
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-ornith.gguf test-lora-ornith.full.gguf slots
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-clef.gguf test-lora-clef.full.gguf slots
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-granite.gguf test-lora-granite.full.gguf
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-muse.gguf test-lora-muse.full.gguf
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-spark.gguf test-lora-spark.full.gguf strict,kvf32,slots
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-spark-swa.gguf test-lora-spark-swa.full.gguf strict,kvf32,slots
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-stablelm.gguf test-lora-stablelm.full.gguf strict,kvf32,slots
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-gemma3.gguf test-lora-gemma3.full.gguf
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-gemma4.gguf test-lora-gemma4.full.gguf
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-moe-train.moe4-train.gguf test-lora-moe4.full.gguf strict
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-moe-train.moe4-train-nonorm.gguf test-lora-moe4n.full.gguf strict
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-g4v.gguf test-lora-g4v.full.gguf
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-es8.gguf test-lora-es8.full.gguf stiff
ifneq ($(filter src/metal.m,$(GPU_SRC)),)
	@# Metal training, its first families: Apertus's gate-less xIELU FFN in
	@# device mode (the CPU lines above have both fixtures)
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-apertus-train.gguf test-lora-apertus.full.gguf
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-apertus-wide.gguf test-lora-apertus-wide.full.gguf stiff
	@# olmo2 (OLMo 2 and OLMo 3): Metal's trainer runs the weight products alone and attention on the host's
	@# KV rows, f32 under kvf32 (--train-kv-f32 beside --train-gpu), so its CPU gate holds a device step's gradient
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-olmo2.gguf test-lora-olmo2.full.gguf strict,kvf32,slots
	RUNNER_TEST_TRAIN_DEV=1 RUNNER_TRAIN_ROWS=5 ./$(TEST_LORA_GRAD) test-olmo2-plain.gguf test-lora-olmo2-plain.full.gguf strict,kvf32,slots
endif
	./$(TEST_MVT)
	./$(TEST_MVT) test-q8.gguf
	./$(TEST_MVT) test-bf16.gguf
	./$(TEST_TRAIN_GPU)
	./$(TEST_MVCANON) test.gguf F32
	./$(TEST_MVCANON) test-q8.gguf Q8_0
	./$(TEST_MVCANON) test-q4k.gguf Q4_K
	./$(TEST_MVCANON) test-q5k.gguf Q5_K
	./$(TEST_MVCANON) test-q6k.gguf Q6_K
	./$(TEST_MVCANON) test-q40.gguf Q4_0
	./$(TEST_MVCANON) test-oddff.gguf F32
	./$(TEST_MVCANON) test-oddff-f16.gguf F16
	./$(TEST_BIND)
	./$(TEST_HOST_HEADER)
	./$(TEST_SEND_ERROR)
	./$(TEST_RESIDENCY)
	./$(TEST_CAPACITY)
	./$(TEST_RESTART)
	./$(TEST_PFX_PERSIST)
	./$(TEST_KVSNAP_REPLACE)
	./$(TEST_PARTIAL_FDOPEN)
	./$(TEST_SCHED_TURN)
	./$(TEST_STREAM_OUT)
	./$(TEST_VRAMREG)
	./$(TEST_UPLOAD_REPORT)
	./$(TEST_JSON_SCHEMA)
	./$(TEST_SVAL_WALK)
	./$(TEST_JSRE)
	./$(TEST_JSON_OOM)
	./$(TEST_MICRO_SCHED)
	./$(TEST_SCHEMA_OOM)
	./$(TEST_SAMPLER)
	./$(TEST_SAMPLE_ORDER)
	./$(TEST_TOKENIZER)
	./$(TEST_TOK_MERGE)
	./$(TEST_TOKENIZER_OOM)
	./$(TEST_TOK_CLASSES)
	./$(TEST_TEMPLATE)
	./$(TEST_PROMPT_MARKS) test.gguf
	./$(TEST_TEMPLATE_OOM)
	./$(TEST_ATEM_OOM)
	./$(TEST_TEMPLATE_FAMILIES)
	./$(TEST_TOOLS)
	./$(TEST_BUDGET)
	$(TEST_ATTRIB_RUN)
	$(TEST_MSG_OOM_RUN)
	$(TEST_SESSION_DF_RUN)
	./$(TEST_SHARED)
	./$(TEST_MLOCK) test-es-mlock.gguf
	@# R6.73: the OS refusing to wire (EAGAIN under memory pressure) is retried, and named as the
	@# machine when it persists; a wrong lock is never retried. RUNNER_TEST_MLOCK_REFUSE=N refuses
	@# the next N wire calls; TEST_MLOCK_DEFECT_ONCE injects one defect in the first attempt
	@mkdir -p .build; RUNNER_TEST_MLOCK_REFUSE=6 ./$(TEST_MLOCK) test-es-mlock.gguf > .build/test-mlock-transient.out 2>&1; rc=$$?; \
	if grep -q '^test-mlock: NOT RUN' .build/test-mlock-transient.out; then \
	  echo 'test-mlock refusal cases: NOT RUN, the lock lifecycle cannot run on this host'; grep '^test-mlock: NOT RUN' .build/test-mlock-transient.out; \
	elif [ $$rc -ne 0 ] || ! grep -q 'retrying' .build/test-mlock-transient.out; then \
	  echo 'FAIL: a transient refusal to wire was not retried to a pass'; tail -5 .build/test-mlock-transient.out; exit 1; \
	elif RUNNER_TEST_MLOCK_REFUSE=1000000 ./$(TEST_MLOCK) test-es-mlock.gguf > .build/test-mlock-persistent.out 2>&1; then \
	  echo 'FAIL: test-mlock passed though the OS refused every lock'; exit 1; \
	elif ! grep -q 'the machine is short of wireable memory' .build/test-mlock-persistent.out; then \
	  echo 'FAIL: a persistent refusal to wire was not named as the machine'; tail -5 .build/test-mlock-persistent.out; exit 1; \
	elif TEST_MLOCK_DEFECT_ONCE=1 ./$(TEST_MLOCK) test-es-mlock.gguf > .build/test-mlock-defect.out 2>&1; then \
	  echo 'FAIL: a wrong lock in the first attempt was retried away'; exit 1; \
	elif ! grep -q 'not retried' .build/test-mlock-defect.out; then \
	  echo 'FAIL: a wrong lock was not named as one'; tail -5 .build/test-mlock-defect.out; exit 1; \
	else echo 'test-mlock refusal cases: a transient refusal retried to a pass, a persistent one named as the machine, a wrong lock failed at once'; fi
	./$(TEST_WILLNEED)
	./$(TEST_POPULATE)
	./$(TEST_SPAWN_EINTR)
	./$(TEST_FILE_ID)
	$(METAL_PREFIX_TIGHT) ./$(TEST_PREFIX)
	$(METAL_PREFIX_TIGHT) ./$(TEST_PREFIX) test.gguf 64
	@# the CPU at chunk 64 on every host, against its own bound: its batched
	@# dots differ from the chunk-4 run's in the last bits (1.95e-8 of range
	@# measured on arm64, 2026-10-31; x86 reads it in this line's output)
	TEST_PREFIX_CPU=1 PREFIX_LIMIT=1e-6 ./$(TEST_PREFIX) test.gguf 64
	./$(TEST_GRAMMAR_FF)
	./$(TEST_GRAMMAR_FF) test-ornith.gguf
	./$(TEST_CHOICE_MASS)
	./$(TEST_LOOKUP_DRAFT)
	./$(TEST_STOP_CONSTRAINT)
	$(TEST_RESP_SM_RUN)
	./$(TEST_KV_TOL)
	@# R6.30: on test.gguf (head_dim 16, F32) the q8 and k8v4 arms and the TC
	@# GEMM never engage on CUDA; test-q4k.gguf's head_dim and Q4_K weights make
	@# them run, and test-q8.gguf the fused i8 route (its Q4_K and Q4_0 legs are
	@# the opt-in route's failing bar, docs/speed-defaults.md)
	./$(TEST_KV_TOL) test-q4k.gguf
	@# R6.35: Q4_0 weights, whose prefill on the scalar route runs the batch-1
	@# GEMV's twins; before that its q8 arm read 10.7x the reassociation floor
	./$(TEST_KV_TOL) test-q40.gguf
	@# R6.150: F32 weights with 32-wide heads (the CUDA KV-lazy fixture), so the
	@# q8 and k8v4 (split) arms activate on any backend whose q8 cache wants
	@# 32-element blocks, as test.gguf's 16-wide heads never let them
	./$(TEST_KV_TOL) $(OBJDIR)/test-kv-lazy-h32.gguf
	@# R6.41, R6.50, R6.54, R6.57, R6.58: on the scalar route a prompt's layer-0
	@# KV rows are a batch-1 prefill's, byte for byte, at batch 9, 17, 24 and 64
	@# (f16 cache), and every type's prefill runs its 16-wide twin, the batch-1
	@# kernel per column, or (F32, F16, BF16) its own tile, the batch-1 twin
	@# R6.62: on the qwen4exp fixtures (BF16 hyper-connection mixers) every BF16
	@# tensor's product over 2 to 64 columns against batch-1 calls, the split-K
	@# shape the claim and the 1,024-wide mixers its live control
	./$(TEST_PREFILL_BITS) test-q4k.gguf test-q5k.gguf test-q6k.gguf test-q40.gguf test-q8.gguf test-q3k-prefill.gguf \
	    $(PREFILL_IQ_FIXTURES) test-mxfp4-prefill.gguf test-bf16.gguf $(PREFILL_PERCOL_FIXTURES) \
	    $(PREFILL_SPLITK_FIXTURES)
	./$(TEST_KV_FP4)
	./$(TEST_CUDA_KVFP4)
	./$(TEST_CUDA_QKNORM_FULL)
	./$(TEST_CUDA_KV_LAZY) $(OBJDIR)/test-kv-lazy-h32.gguf
	./$(TEST_CUDA_HEAD_EPILOGUE) $(OBJDIR)/test-kv-lazy-h32.gguf
	./$(TEST_CUDA_VMM) $(OBJDIR)/test-vmm-moe256-q8.gguf
	./$(TEST_TC_TOL) --self-test
	./$(TEST_TC_TOL)
	./$(TEST_TC_TOL) test-q4k.gguf
	$(MAKE) --no-print-directory test-tc-overflow
	@# A named float-only fixture must fail instead of quietly skipping.
	@if ./$(TEST_MV_TOL) test.gguf > test-mv-tol-missing.out 2>&1; then \
	  cat test-mv-tol-missing.out; echo "FAIL: named unsuitable fixture passed"; exit 1; \
	else grep -q '^FAIL: named fixture' test-mv-tol-missing.out; fi
	./$(TEST_MV_TOL) test-q8.gguf --kernel k_mvf_q8_0 --require-abs
	./$(TEST_MV_TOL) test-q4k.gguf --kernel k_mvg_q4_K --require-abs
	./$(TEST_MV_TOL) test-q40.gguf --kernel k_mvf_q4_0 --require-abs
	RUNNER_METAL_MVG=0 ./$(TEST_MV_TOL) test-q4k.gguf --kernel k_mvf_q4_K --require-abs
	./$(TEST_MV_TOL) test-q6k.gguf --kernel k_mvg_q6_K --require-abs
	RUNNER_METAL_MVG=0 ./$(TEST_MV_TOL) test-q4k.gguf --batch 2 --kernel k_mvfc_q4_K --require-abs
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/metal-twin-refuse.xml tests/test_metal_twin_refuse.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/metal-twin-refuse.xml
	./$(TEST_ATTN_TOL) test-q4k.gguf --arm coop --require-abs
	./$(TEST_ATTN_TOL) test-q4k.gguf --arm coop q8 --require-abs
	./$(TEST_ATTN_TOL) test-q4k.gguf --arm chunk --require-abs
	./$(TEST_ATTN_TOL) test-q4k.gguf --arm gqa --require-abs
	./$(TEST_GPU_ID) --self-test
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID)
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-noisy-norms.gguf
	./$(TEST_QUANTS_SIMD)
	./$(TEST_IQ_DECODE)
	./$(TEST_KQ_STAGE)
	./$(TEST_QUANT_KAT)
	./$(TEST_NVFP4_SEGT)
	./$(TEST_METAL_ADMISSION)
	$(TEST_UTF8_CONSOLE_RUN)
	@# the CPU-only backend stub, which no platform branch ever builds
	$(MAKE) --no-print-directory test-gpu-stub
	@# The split guard was absent from this list entirely, which is how a
	@# target-name collision kept it unbuilt and unnoticed. It self-skips
	@# without CUDA, so it costs a Mac nothing and actually fires on the boxes
	@# that have the backend it guards.
	$(MAKE) --no-print-directory test-split-guard
	$(MAKE) --no-print-directory test-makefile-sane
	@# the fused-vs-eager routing gate needs a fixture whose router is not
	@# zero: the dense-oracle MoE fixtures are 0.5/0.5 either way and can only
	@# compare a routing path with itself (it self-skips on those, correctly)
	$(PYTHON) scripts/make-test-moe.py test-moe-fixture
	./$(TEST_ROPE_YARN) test-moe-fixture.gptoss-yarn.gguf test-yarn.gguf test-rope-local.gguf
	./$(TEST_MOE_TOL) test-moe-fixture.moe4.gguf
	@# CPU/GPU agreement on a router that has a BIAS and routes top-1, so the
	@# bias decides which expert runs. Every other MoE fixture here either has
	@# no router bias or selects all its experts, and both hide a dropped bias
	@# under the tolerances -- which is exactly how the CUDA fused path shipped
	@# without one. See the fixture's comment in scripts/make-test-moe.py.
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-moe-fixture.gptoss-top1.gguf
	@# k_moe_route's renorm flag (R4.4.5): one shared router renormalised
	@# (rsoft) and not (rsoftnn, expert_weights_norm false), and the
	@# dense-oracle gnonorm, CPU against the device. A device that ignored the
	@# flag would give rsoftnn rsoft's weights; test-moe-router holds the two
	@# apart on the host
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-moe-fixture.rsoft.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-moe-fixture.rsoftnn.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-moe-fixture.gnonorm.gguf
	@# the ungated (DeepSeek-style) shared expert on the device (R4.4.5 c0b):
	@# zero routed experts and the dense FFN as the shared one, CPU against the
	@# device, exact on the host against the dense oracle by construction
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-moe-fixture.shexp.gguf
	@# deepseek2's multi-head latent attention on the device (R4.4.5 c1, c2),
	@# CPU against the device (CUDA, or Metal) on the toy fixture in both
	@# forms: the absorbed one (the default) and the naive one (RUNNER_MLA_NAIVE=1)
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-deepseek2.gguf
	RUNNER_MLA_NAIVE=1 $(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-deepseek2.gguf
ifneq ($(filter src/metal.m,$(GPU_SRC)),)
	@# flint on the Apple GPU: sinks with a sliding window, NoPE full layers, sigmoid routing (with the
	@# selection-only bias) and the shared expert, F32 and the published Q4_1, CPU against the device with the
	@# routing free and pinned (the prefill and the teacher-forced decode)
	$(PYTHON) scripts/make-test-flint.py test-flint.gguf > /dev/null
	$(PYTHON) scripts/make-test-flint.py test-flint-wide-bias.gguf --wide --experts 8:2 --sel-bias > /dev/null
	$(PYTHON) scripts/make-test-flint.py test-flint-q4_1-bias.gguf --wide --experts 8:2 --sel-bias --q4_1 > /dev/null
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-flint.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-flint-wide-bias.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-flint-q4_1-bias.gguf
	@# The last 24 positions all lie past Flint's 513-token window.
	$(PYTHON) scripts/make-test-flint.py test-flint-window.gguf --wide --experts 256:6 --window 513 --q4_1 > /dev/null
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-flint-window.gguf 99 32 544
	@# k2-horizon's grouped RMSNorm on the device (1, 2 and 4 groups; make-test-model scales the embedding's slices so
	@# a full-width norm cannot pass): the prefill, the teacher-forced decode (its fused add and norm), and one layer
	@# on each side with the final norm on the host
	$(PYTHON) scripts/make-test-model.py --k2-horizon 1 test-k2h-g1-metal.gguf > /dev/null
	$(PYTHON) scripts/make-test-model.py --k2-horizon 2 test-k2h-g2-metal.gguf > /dev/null
	$(PYTHON) scripts/make-test-model.py --k2-horizon 4 test-k2h-g4-metal.gguf > /dev/null
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-k2h-g1-metal.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-k2h-g2-metal.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-k2h-g4-metal.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-k2h-g4-metal.gguf 0 1
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-k2h-g4-metal.gguf 1 32
	@# Granite 4.2's dense granite (the muP scalars: embedding, attention, residual, divided logit) on the device,
	@# the prefill and the teacher-forced decode
	$(PYTHON) scripts/make-test-model.py --granite --wide test-granite-metal.gguf > /dev/null
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-granite-metal.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-granite-metal.gguf 0 1
	@# the router's other options on the device, on make-test-moe's routers: sigmoid scores (rsigmoid,
	@# gsigmoid), the selection-only bias (gprobsb) and the weight scale (gscale)
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-moe-fixture.rsigmoid.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-moe-fixture.gsigmoid.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-moe-fixture.gprobsb.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-moe-fixture.gscale.gguf
endif
	@# the absorbed MLA decode (R3.31): DeepSeek-V2-Lite's geometry, 16 heads
	@# on one 576-wide row, the shape k_attn_dec_mla's fast tile takes, at the
	@# fp16 cache and at q8 (the toy's 24-wide row keeps f16), 512 tokens
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-deepseek2-wide.gguf 99 32 512
	GPU_ID_KV=q8 $(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-deepseek2-wide.gguf 99 32 512
	RUNNER_MLA_NAIVE=1 $(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-deepseek2-wide.gguf 99 32 512
ifneq ($(filter src/metal.m,$(GPU_SRC)),)
	@# The expanded cache repeats a rope key across heads. Compare both
	@# sides of the split cache with the CPU, including the scale checks.
	RUNNER_MLA_NAIVE=1 GPU_ID_KV=k8v4 $(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-deepseek2-wide.gguf 99 32 512
endif
	@# the same fixture at the default bounds: free routing answers to 2e-3,
	@# the pinned run to 1e-3 (a min() against 1e-3 once held both to 1e-3,
	@# and every fixture run sets GPU_ID_LIMIT, so only a real file showed it)
	@./$(TEST_GPU_ID) test-moe-fixture.gptoss-top1.gguf > test-gpu-id-bounds.out 2>&1 || { cat test-gpu-id-bounds.out; exit 1; }; \
	if ! grep -q 'skipped' test-gpu-id-bounds.out; then \
	  { grep -A1 'free routing' test-gpu-id-bounds.out | grep -q '(limit 0.002)' && \
	    grep -A1 'pinned routing' test-gpu-id-bounds.out | grep -q '(limit 0.001)'; } || { \
	    cat test-gpu-id-bounds.out; echo "FAIL: gpu-identity's default bounds are not 2e-3 free, 1e-3 pinned"; exit 1; }; \
	  echo "gpu-identity default bounds: 2e-3 free, 1e-3 pinned"; fi
	./$(TEST_MOE_ROUTER) test-moe-fixture
	./$(TEST_PAGING_WARN) test-moe-fixture
	./$(TEST_AUTOFIT) test.gguf
	@# Llama-4 attention knobs: NoPE and the position-dependent temperature
	@mkdir -p test-attn
	$(PYTHON) scripts/make-test-model.py test-attn/k_off.gguf
	$(PYTHON) scripts/make-test-model.py --attn-knobs 1,0.0 test-attn/k_nope.gguf
	$(PYTHON) scripts/make-test-model.py --attn-knobs 2,0.0 test-attn/k_half.gguf
	$(PYTHON) scripts/make-test-model.py --attn-knobs 1,0.1 test-attn/k_temp.gguf
	@# floor_scale 4 instead of llama-4's 8192: at 8192 the temperature is
	@# exactly 1.0 for every position a test prompt reaches, so the knob's
	@# arithmetic is never actually exercised. This fixture makes it live.
	$(PYTHON) scripts/make-test-model.py --attn-knobs 1,5.0,4 test-attn/k_temp_live.gguf
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/attn-knobs.xml tests/test_attn_knobs.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/attn-knobs.xml
	@# CPU/GPU agreement at logit precision on each knob. Token identity (the
	@# text gates) is blind at fixture scale -- see the test's header.
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-attn/k_off.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-attn/k_nope.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-attn/k_half.gguf
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test-attn/k_temp_live.gguf
	@# The same comparison with every forward a single token. That is a
	@# backend STATE, not a slower schedule: scratch sized lazily on the first
	@# multi-token batch stays nil for such a run, and the text gates above are
	@# blind to what that does at fixture scale.
	$(GPU_ID_TIGHT) ./$(TEST_GPU_ID) test.gguf 0 1
	@# spark2_5 on the device (2026-10-30): Q, K and V as row slices of one
	@# fused tensor, the per-head output gate, the exact-erf GELU and two rope
	@# widths and bases, against the CPU at logit precision, batched and one
	@# token at a time, and with every layer sliding
	$(GPU_ID_TIGHT_SPARK) ./$(TEST_GPU_ID) test-spark.gguf
	$(GPU_ID_TIGHT_SPARK) ./$(TEST_GPU_ID) test-spark.gguf 0 1
	$(GPU_ID_TIGHT_SPARK) ./$(TEST_GPU_ID) test-spark-swa.gguf
	./$(TEST_QUANTIZE)
	./$(TEST_VRAM_ROLLBACK)
	./$(TEST_GGUF_GETTERS)
	./$(TEST_HFHUB)
	@mkdir -p test-gguf-split
	$(PYTHON) scripts/make-test-model.py test-gguf-split/whole.gguf
	$(PYTHON) scripts/gguf-split.py test-gguf-split/whole.gguf test-gguf-split/part 3
	./$(TEST_GGUF_SPLIT) test-gguf-split/whole.gguf test-gguf-split/part-00001-of-00003.gguf
	./$(TEST_PARSE)
	./$(TEST_ENVELOPE)
	./$(TEST_TRAIN_RECORD)
	./$(TEST_SHA256)
	./$(TEST_ED25519)
	./$(TEST_MLDSA)
	./$(TEST_CANON_KERNELS)
	./$(TEST_PMATH)
	./$(TEST_PMATH_EXPF)
	./$(TEST_PMATH_EXPF_DEFAULT)
	./$(TEST_PMATH_SOFTMAX)
	./$(TEST_PMATH_GATE)
	$(MAKE) --no-print-directory test-pmath-one-copy
	$(MAKE) --no-print-directory test-pmath-vec
	$(MAKE) --no-print-directory test-pmath-callers
	./$(TEST_FPCLASS)
	./$(TEST_ACT)
	./$(TEST_ECDSA)
	./$(TEST_WATERMARK)
	./$(TEST_THREAD_DEFAULT)
	./$(TEST_TPOOL_SPIN)
	./$(TEST_SLOW_NOTE)
	./$(TEST_INKLING2_THREADS) $(INKLING2_TINY) > test-inkling2-threads.out 2>&1 || { cat test-inkling2-threads.out; exit 1; }
	./$(TEST_NVFP4_DOT) > test-nvfp4-dot.out 2>&1 || { cat test-nvfp4-dot.out; exit 1; }
	./$(TEST_INKLING2_VMATH) > test-inkling2-vmath.out 2>&1 || { cat test-inkling2-vmath.out; exit 1; }
	./$(TEST_INKLING2_FAST) $(INKLING2_TINY_DENSE) > test-inkling2-fast.out 2>&1 || { cat test-inkling2-fast.out; exit 1; }
	./$(TEST_INKLING2_REQUANT) $(INKLING2_TINY_VARIED) > test-inkling2-requant.out 2>&1 || { cat test-inkling2-requant.out; exit 1; }
	./$(TEST_INKLING2_KVQ8) test-inkling2-tiny-f32.gguf > test-inkling2-kvq8.out 2>&1 || { cat test-inkling2-kvq8.out; exit 1; }
	./$(TEST_INKLING2_VERIFY) $(INKLING2_VERIFY_FIXTURE) cpu f32
	./$(TEST_INKLING2_VERIFY) $(INKLING2_VERIFY_FIXTURE) cpu q8
	./$(TEST_MODEL_LOAD_FAILURE)
	@# a model load with each of its allocations failed in turn, alone and
	@# beside an instance holding the shared weights, over one fixture per
	@# binding shape: dense, qk-norm, sliding, Gemma 4 (plain, mixed heads,
	@# E-series), Muse, Granite, the recurrent hybrids, PLE/MTP, three MoE
	@# routings, a trunk MTP head, a removed sublayer, per-layer FFN widths
	./$(TEST_MODEL_LOAD_OOM) test.gguf test-qk.gguf test-gemma3.gguf test-gemma4.gguf \
	    test-load-oom-g4h.gguf test-es.gguf test-muse.gguf test-granite.gguf \
	    test-ornith.gguf test-clef.gguf test-qwen4exp.gguf test-load-oom-moe.gptoss-mxfp4.gguf \
	    test-load-oom-moe.shexpg.gguf test-load-oom-moe.gemma4-moe.gguf \
	    test-load-oom-hybrid.gguf test-load-oom-nemotron.gguf test-load-oom-mtp.gguf \
	    test-load-oom-cut.gguf test-load-oom-ffw.gguf 2> test-model-load-oom.err || \
	    { tail -40 test-model-load-oom.err; exit 1; }
	@tail -1 test-model-load-oom.err
	./$(TEST_MV_SCRATCH) - test.gguf
	@# every allocation of eight file transformations (requant, type plan,
	@# sublayer removal, expert prune, merge, context surgery, an inkling2_loop
	@# fold, NVFP4 .scale synthesis) failed in turn, and four refusals between their stages
	./$(TEST_QUANTIZE_OOM) . test.gguf test-load-oom-moe.moe4.gguf test-yarn.gguf \
	    test-lora.full.gguf $(INKLING2_TINY_VARIED) 2> test-quantize-oom.err || \
	    { tail -40 test-quantize-oom.err; exit 1; }
	@tail -1 test-quantize-oom.err
	@# every allocation of the receipts walk failed in turn (R6.68.5)
	./$(TEST_LINEAGE_OOM) . 2> test-lineage-oom.err || { tail -40 test-lineage-oom.err; exit 1; }
	@tail -1 test-lineage-oom.err
	@# every allocation of derive's --target-size planning failed in turn (R6.68.5)
	./$(TEST_DERIVE_OOM) . ./$(RUNNER_EXE) test.gguf 2> test-derive-oom.err || \
	    { tail -40 test-derive-oom.err; exit 1; }
	@tail -1 test-derive-oom.err
	@# the host MoE bridge equals the forward's FFN on every MoE layer: the
	@# routings above, Granite's residual scale, Nemotron-H's gate-less
	@# shared expert
	./$(TEST_MOE_HOST_BRIDGE) test-load-oom-moe.gptoss-mxfp4.gguf test-load-oom-moe.shexpg.gguf \
	    test-load-oom-moe.shexp.gguf test-load-oom-moe.gemma4-moe.gguf test-load-oom-moe.moe4.gguf \
	    test-load-oom-moe.afmoe-plain.gguf test-load-oom-moe.ggroup.gguf test-load-oom-moe.rsigmoid.gguf \
	    test-load-oom-hybrid.gguf test-bridge-nemo.gguf 2> test-moe-host-bridge.err || \
	    { tail -20 test-moe-host-bridge.err; exit 1; }
	@tail -1 test-moe-host-bridge.err
	./$(TEST_LORA_CHAINS)
	./$(TEST_MVT_CHAINS)
	./$(TEST_DN_RECURRENCE)
	./$(TEST_ATTN_BW)
	$(MAKE) --no-print-directory test-bare-invocation
	$(MAKE) --no-print-directory test-help-interface
	$(MAKE) --no-print-directory test-shader-embed
	$(MAKE) --no-print-directory test-metal PYTHON="$(PYTHON)"
	@for f in test.gguf test-q8.gguf test-bf16.gguf test-q4k.gguf test-q6k.gguf; do \
	  ./$(TEST_SPEC_ID) $$f || exit 1; ./$(TEST_SPEC_ID) $$f cpu || exit 1; done
	@# the host files a per-row recurrent checkpoint on every verify forward
	@# for qwen35 and the Mamba-2 hybrids (Granite MoE and dense, Nemotron-H's
	@# grouped scan): a partial round restores the state after its last kept
	@# row, and the next round's rows must still be the plain path's bits;
	@# qwen4exp (R4.48.22.1): a fold reloaded with no tokens named is refused,
	@# and the reference's reloads, naming them, stay the verify rows' bits
	@for f in test-ornith.gguf test-spec-cpu-granite.gguf test-spec-cpu-granite-dense.gguf \
	  test-spec-cpu-nemotron.gguf test-qwen4exp.gguf; do ./$(TEST_SPEC_ID) $$f cpu || exit 1; done
	@# R4.51: the verify round under each quantized cache on the CPU is the solo step's bits, on OLMo-2 at head_dim
	@# 32 (where q8 and k8v4 engage). A chunked score's narrow chunks no longer hold this (they are prefill passes),
	@# so this is where a decode-route batch under a quantized cache stays pinned to the solo step.
	$(PYTHON) scripts/make-test-olmo2.py test-spec-cpu-olmo2-h32.gguf --head-dim 32 --gqa > /dev/null
	@for kv in q8 k8v4 fp4; do ./$(TEST_SPEC_ID) test-spec-cpu-olmo2-h32.gguf cpu $$kv || exit 1; done
	rm -f test-spec-cpu-olmo2-h32.gguf
	$(PYTHON) scripts/check-generated.py
	$(MAKE) --no-print-directory test-moe PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-deepseek2 PYTHON="$(PYTHON)"
	$(MAKE) --no-print-directory test-prune-experts PYTHON="$(PYTHON)"
	@sh scripts/gate-summary.sh "$$GATE_FAILURES" test-gates-core

# The microbatch gates: byte identity of the batched forward against the
# sequential one on the F32, Q8_0, BF16, Q4_K, Q5_K and Q6_K fixtures (plus
# the two declines), the Metal microbatch identity on two fixtures, and the
# attention split.
# They are the longest gates and share nothing with the rest, so CI runs them
# as their own job.
test-gates-batch: runner $(TEST_BATCH) $(TEST_BATCH_ID) $(TEST_ATTN_SPLIT) test.gguf test-q8.gguf test-bf16.gguf test-q4k.gguf test-q5k.gguf test-q6k.gguf test-muse.gguf test-hybrid-batch.gguf test-apertus-batch.gguf
	$(MAKE) --no-print-directory test-gates-batch-run PYTHON="$(PYTHON)"
# test-gates-batch's gates, in their order, under the gate shell (R6.161.6): its prerequisites
# above are built by the ordinary shell, this target has none, so the shell is
# never inherited by a compile.
.PHONY: test-gates-batch-run
test-gates-batch-run: SHELL := $(GATE_SHELL)
test-gates-batch-run: export GATE_FAILURES := $(GATE_FAILURES_DIR)/gate-failures-test-gates-batch-run
test-gates-batch-run:
	@mkdir -p $(GATE_FAILURES_DIR) && : > "$$GATE_FAILURES"
	./$(TEST_BATCH)
	@# and again on a QUANTIZED fixture: the F32 run above cannot reach a
	@# quantized matvec at all, so on its own it gates nothing real
	./$(TEST_BATCH) test-q8.gguf
	@# BF16 has separate width-classed CUDA twins; cover both x4 and x8.
	./$(TEST_BATCH) test-bf16.gguf
	@# R6.39: the K-quant CUDA twins (GEMVB_KQ, GEMVB_Q6_K) the microbatch runs
	@# carry their batch-1 GEMV's bits. Not covered here: the K-quant prefill
	@# GEMMs (k_gemm_q4_K/_q5_K/_q6_K, over 8 columns), which do not.
	./$(TEST_BATCH) test-q4k.gguf
	./$(TEST_BATCH) test-q5k.gguf
	./$(TEST_BATCH) test-q6k.gguf
	@# A rope-enabled dense Mamba-2 hybrid must decline the CUDA microbatch:
	@# fwd_batch has no recurrent/skip-layer path and would treat its NULL
	@# attention projections as dense weights. The sequential fallback remains
	@# the byte-identity reference until a real recurrent batch loop exists.
	./$(TEST_BATCH) test-hybrid-batch.gguf 2
	@# Apertus is dense but ungated: fwd_batch's gated FFN would pass its NULL
	@# w_gate to enc_mv_batch. It must use the sequential GPU fallback until
	@# that loop grows an explicit xIELU branch.
	./$(TEST_BATCH) test-apertus-batch.gguf 2
	./$(TEST_BATCH_ID) test.gguf
	./$(TEST_BATCH_ID) test-q4k.gguf
	./$(TEST_BATCH_ID) test-q6k.gguf
	$(MAKE) --no-print-directory test-attn-split
	@sh scripts/gate-summary.sh "$$GATE_FAILURES" test-gates-batch

# The python half: the client tests and the root pytest. Its prerequisites
# are the fixtures and gate binaries the root tests read by name: they skip,
# not fail, without them (a local -n 3 run without test-tc-tol lost cases
# to skips), so they are listed here instead of
# being left to the old recipe's order.
# PYTEST_WORKERS=N (or auto) runs the root pytest under pytest-xdist, whole
# files per worker: every module's server fixture starts once per file.
# The gate binaries the root tests drive or skip without: test-tc-tol
# (TC eligibility, iquants), test-gpu-identity
# (iquants), test-lora-grad (DeltaNet autograd), the manifest-less runner
# (Windows console tests).
# Root pytest files run by test-python, one file per line and sorted
# (R6.96) so concurrent PRs adding tests stop colliding on one line.
ROOT_PYTEST_TESTS = \
    tests/test_act_trace.py \
    tests/test_adapt_info.py \
    tests/test_adapter_routing.py \
    tests/test_adapter_signature.py \
    tests/test_afmoe.py \
    tests/test_afmoe_autograd.py \
    tests/test_agent_torture.py \
    tests/test_agent_transcripts.py \
    tests/test_agents_worktrees.py \
    tests/test_apertus.py \
    tests/test_apertus_thinking.py \
    tests/test_arch_admission.py \
    tests/test_attn_dec_repeat.py \
    tests/test_attn_wide_repeat.py \
    tests/test_batch_bench.py \
    tests/test_batch_default_widths.py \
    tests/test_batch_rows_match_cpu.py \
    tests/test_batch_truth.py \
    tests/test_bench_corpus.py \
    tests/test_bench_json.py \
    tests/test_build_math.py \
    tests/test_bundle.py \
    tests/test_cached.py \
    tests/test_cancel_handles.py \
    tests/test_cancel_route.py \
    tests/test_canon_gaps.py \
    tests/test_caps.py \
    tests/test_cert_greedy_identity.py \
    tests/test_certify_envelope.py \
    tests/test_chat_template_flag.py \
    tests/test_check_mtp_companion.py \
    tests/test_check_portability.py \
    tests/test_ci_contracts.py \
    tests/test_ci_rerun_cancelled.py \
    tests/test_clef.py \
    tests/test_cli_files.py \
    tests/test_cli_lifecycle.py \
    tests/test_cli_smokes.py \
    tests/test_cli_surface.py \
    tests/test_closure_provenance.py \
    tests/test_comment_only_check.py \
    tests/test_commit_hygiene.py \
    tests/test_compare_llamacpp.py \
    tests/test_compat_matrix.py \
    tests/test_competitor_freshness.py \
    tests/test_completion_sequences.py \
    tests/test_completion_token_ids.py \
    tests/test_confirm_below.py \
    tests/test_context_full.py \
    tests/test_coverage_inventory.py \
    tests/test_cpu_cuda_margin.py \
    tests/test_cpu_i8_prefill.py \
    tests/test_cpu_run_no_driver.py \
    tests/test_cuda_act_probe.py \
    tests/test_cuda_buffer_lifetime.py \
    tests/test_cuda_fit_full_offload.py \
    tests/test_cuda_fit_hybrid.py \
    tests/test_cuda_fit_ring.py \
    tests/test_cuda_iq_grids.py \
    tests/test_cuda_plan_runs.py \
    tests/test_cuda_rec_slots.py \
    tests/test_cuda_tensor_roles.py \
    tests/test_cuda_upload_report.py \
    tests/test_decide.py \
    tests/test_decide_calibrate.py \
    tests/test_deepseek2_autograd.py \
    tests/test_deltanet_autograd.py \
    tests/test_depth_slice.py \
    tests/test_derive.py \
    tests/test_derive_ref_logits.py \
    tests/test_derive_tokenizer_gguf.py \
    tests/test_device_evidence.py \
    tests/test_device_writers.py \
    tests/test_difftok.py \
    tests/test_doc_counts.py \
    tests/test_doctor.py \
    tests/test_documented_controls.py \
    tests/test_draft_defaults.py \
    tests/test_draft_k_defaults.py \
    tests/test_draft_lookup.py \
    tests/test_draft_recurrent_refeed.py \
    tests/test_draft_required.py \
    tests/test_echo_logprobs.py \
    tests/test_embeddings_pooling.py \
    tests/test_envelope_gate.py \
    tests/test_envelope_swap.py \
    tests/test_error_messages_whole.py \
    tests/test_eseries.py \
    tests/test_eval_record.py \
    tests/test_evidence_pack.py \
    tests/test_exclusive_bounds.py \
    tests/test_expect_resident.py \
    tests/test_family_fixtures.py \
    tests/test_fidelity_index.py \
    tests/test_fit_check.py \
    tests/test_fit_json.py \
    tests/test_fit_matches_load.py \
    tests/test_flint.py \
    tests/test_flint_autograd.py \
    tests/test_flint_train.py \
    tests/test_full_train.py \
    tests/test_gate_scripts.py \
    tests/test_gemma4_auto_toolchoice.py \
    tests/test_gemma4_autograd.py \
    tests/test_gemma4_lora.py \
    tests/test_gemma4_metal.py \
    tests/test_gemma4_quant_error.py \
    tests/test_gemma4_template_fixtures.py \
    tests/test_gemma4_untyped_fallback.py \
    tests/test_gen_quality_metrics.py \
    tests/test_generation_fault_framing.py \
    tests/test_gguf_blockorder.py \
    tests/test_gguf_truncated.py \
    tests/test_glibc_release.py \
    tests/test_gold_logits.py \
    tests/test_gpt_oss_train.py \
    tests/test_gptoss_autograd.py \
    tests/test_gpu_declines.py \
    tests/test_gpu_split_order.py \
    tests/test_granite.py \
    tests/test_granite_metal.py \
    tests/test_health_requests.py \
    tests/test_hermes_json_families.py \
    tests/test_hf_fetch.py \
    tests/test_hf_spec_bounds.py \
    tests/test_hostile_geometry.py \
    tests/test_hostile_records.py \
    tests/test_hub_upload_check.py \
    tests/test_hybrid_admission.py \
    tests/test_idle_coexistence.py \
    tests/test_ignore_eos_request.py \
    tests/test_inkling2_device_fail.py \
    tests/test_inkling2_fast.py \
    tests/test_inkling2_hardening.py \
    tests/test_inkling2_iq4nl_align.py \
    tests/test_inkling2_kept.py \
    tests/test_inkling2_kv.py \
    tests/test_inkling2_ladder.py \
    tests/test_inkling2_lora_metal.py \
    tests/test_inkling2_prompt_dev.py \
    tests/test_inkling2_protocol.py \
    tests/test_inkling2_rewrite.py \
    tests/test_inkling2_train.py \
    tests/test_iquants.py \
    tests/test_k2_horizon.py \
    tests/test_k2_horizon_autograd.py \
    tests/test_kimi_reference.py \
    tests/test_kld_compare.py \
    tests/test_kld_margin.py \
    tests/test_known_kwargs.py \
    tests/test_kv_dump.py \
    tests/test_kv_f32.py \
    tests/test_kv_quality.py \
    tests/test_kv_reachable.py \
    tests/test_kv_ring.py \
    tests/test_kv_snapshots.py \
    tests/test_kvist_metal.py \
    tests/test_launch_ux.py \
    tests/test_lfm2.py \
    tests/test_lfm2_autograd.py \
    tests/test_lineage.py \
    tests/test_lineage_unlearn.py \
    tests/test_loop_guard.py \
    tests/test_lora.py \
    tests/test_lora_deepseek2.py \
    tests/test_lora_identity_alpha.py \
    tests/test_lora_qwen35.py \
    tests/test_mamba2_autograd.py \
    tests/test_mamba2_lora.py \
    tests/test_mellum.py \
    tests/test_mellum_autograd.py \
    tests/test_merge.py \
    tests/test_metal_attn_gqa.py \
    tests/test_metal_attn_tile.py \
    tests/test_metal_batch_tiles.py \
    tests/test_metal_coverage.py \
    tests/test_metal_iq_kernels.py \
    tests/test_metal_kv_grow.py \
    tests/test_metal_kv_restores.py \
    tests/test_metal_memory.py \
    tests/test_metal_microbatch_profile.py \
    tests/test_metal_moe_batch.py \
    tests/test_metal_mv_default.py \
    tests/test_metal_qwen4.py \
    tests/test_metal_qwen_mtp.py \
    tests/test_metal_split_budget.py \
    tests/test_metal_split_layout.py \
    tests/test_metal_train_smoke.py \
    tests/test_mimo.py \
    tests/test_mistral3.py \
    tests/test_model_id_long_name.py \
    tests/test_model_tiers.py \
    tests/test_moe_hot.py \
    tests/test_moe_limb_default.py \
    tests/test_moe_lora.py \
    tests/test_moe_mm_flips.py \
    tests/test_moe_prune_plan.py \
    tests/test_moe_replay.py \
    tests/test_mtp_admission.py \
    tests/test_mtp_consume.py \
    tests/test_muse15_model.py \
    tests/test_muse15_serving.py \
    tests/test_muse15_template.py \
    tests/test_muse_auto_toolchoice.py \
    tests/test_muse_autograd.py \
    tests/test_muse_glimmer.py \
    tests/test_muse_glimmer_reference.py \
    tests/test_muse_student_schema.py \
    tests/test_mv_fuse.py \
    tests/test_named_contexts.py \
    tests/test_native_xml_routing.py \
    tests/test_nemochonk_lora.py \
    tests/test_nemochonk_reference.py \
    tests/test_nemotron_hetero_moe.py \
    tests/test_nemotron_latent_moe.py \
    tests/test_nemotron_metal.py \
    tests/test_no_device.py \
    tests/test_nonfinite_records.py \
    tests/test_nonfinite_responses.py \
    tests/test_nvfp4_scale.py \
    tests/test_olmo2_autograd.py \
    tests/test_olmo2_cpu.py \
    tests/test_olmo2_template.py \
    tests/test_olmo3_template.py \
    tests/test_oms.py \
    tests/test_ornith_cpu.py \
    tests/test_ornith_reference.py \
    tests/test_owned_fields.py \
    tests/test_package_manifests.py \
    tests/test_parent_pid.py \
    tests/test_partial_outputs.py \
    tests/test_pattern_automaton.py \
    tests/test_pe_buildid_link.py \
    tests/test_phi3_autograd.py \
    tests/test_phi3_rope.py \
    tests/test_phi3_train_metal.py \
    tests/test_phys_footprint.py \
    tests/test_ple_fork_history.py \
    tests/test_port_in_use.py \
    tests/test_prefix_budget.py \
    tests/test_prefix_scored.py \
    tests/test_prompt_file_crlf.py \
    tests/test_provenance.py \
    tests/test_ptx_entry_compare.py \
    tests/test_pull.py \
    tests/test_qsa_score.py \
    tests/test_quant_fidelity.py \
    tests/test_quant_surgery_switches.py \
    tests/test_queued_load_disconnect.py \
    tests/test_qwen35_kv_rows.py \
    tests/test_qwen35moe.py \
    tests/test_qwen35moe_train.py \
    tests/test_qwen36_preserve_thinking.py \
    tests/test_qwen38_text_parts.py \
    tests/test_qwen3_autograd.py \
    tests/test_qwen3_coder_tools.py \
    tests/test_qwen3_inline_thought.py \
    tests/test_qwen3_metal.py \
    tests/test_qwen4_autograd.py \
    tests/test_qwen4_control_tags.py \
    tests/test_qwen4_lora_metal.py \
    tests/test_qwen4_metal_attention.py \
    tests/test_qwen4_metal_check.py \
    tests/test_qwen4_metal_cpu_order.py \
    tests/test_qwen4_metal_deltanet.py \
    tests/test_qwen4_qsa.py \
    tests/test_qwen4_reference.py \
    tests/test_qwen4_reference_compare.py \
    tests/test_qwen4_switches.py \
    tests/test_qwen4_train_metal.py \
    tests/test_qwen_last_query.py \
    tests/test_reasoning_budget.py \
    tests/test_reasoning_reserve.py \
    tests/test_reasoning_sampling.py \
    tests/test_reasoning_start.py \
    tests/test_receipts.py \
    tests/test_recommend.py \
    tests/test_record_sign.py \
    tests/test_recurrent_device_contexts.py \
    tests/test_recurrent_prefix_pick.py \
    tests/test_release_check.py \
    tests/test_release_gate_skips.py \
    tests/test_remove_sublayer.py \
    tests/test_repeat_count.py \
    tests/test_repeated_tool_calls.py \
    tests/test_request_disconnect.py \
    tests/test_rerank.py \
    tests/test_responses_store.py \
    tests/test_retired_switches.py \
    tests/test_rewind_under_refused_prefix.py \
    tests/test_rollout_identity.py \
    tests/test_route_identity_running_image.py \
    tests/test_sampling_defaults.py \
    tests/test_scheduled_ci_alert.py \
    tests/test_schema_annotations.py \
    tests/test_schema_close_api.py \
    tests/test_schema_refs.py \
    tests/test_score.py \
    tests/test_score_route.py \
    tests/test_seams_say_so.py \
    tests/test_serve_receipts.py \
    tests/test_server_banner.py \
    tests/test_server_log_kept.py \
    tests/test_server_penalty_exemptions.py \
    tests/test_server_sessions.py \
    tests/test_server_shared_pool.py \
    tests/test_session_image_refusal.py \
    tests/test_session_images.py \
    tests/test_sign_model.py \
    tests/test_site_tiers.py \
    tests/test_slot_affinity_and_pfx.py \
    tests/test_slot_device_state.py \
    tests/test_soak_serve.py \
    tests/test_spark2_5.py \
    tests/test_spark_autograd.py \
    tests/test_spec_gpu.py \
    tests/test_spec_telemetry.py \
    tests/test_split_gguf.py \
    tests/test_ssm_precise.py \
    tests/test_stablelm.py \
    tests/test_stablelm_autograd.py \
    tests/test_stop_latency.py \
    tests/test_stop_replay.py \
    tests/test_stop_specials.py \
    tests/test_stream_utf8.py \
    tests/test_stress_context.py \
    tests/test_stress_models.py \
    tests/test_surface_text_parts.py \
    tests/test_surface_thoughts.py \
    tests/test_switches_documented.py \
    tests/test_tc_clef_promotion.py \
    tests/test_tc_gate_eligibility.py \
    tests/test_tc_olmo2_promotion.py \
    tests/test_tc_route_label.py \
    tests/test_tc_spark_promotion.py \
    tests/test_template_conformance_refusal.py \
    tests/test_template_conformance_token_only.py \
    tests/test_template_conformance_tokenizer_sources.py \
    tests/test_template_kwargs.py \
    tests/test_think_replay.py \
    tests/test_tier_smoke.py \
    tests/test_token_divergence.py \
    tests/test_tokenizer_corpus.py \
    tests/test_tool_choice_boundary.py \
    tests/test_tool_info.py \
    tests/test_tool_replay.py \
    tests/test_tool_schema_validity.py \
    tests/test_tooluse_shifted.py \
    tests/test_top_logprobs_keys.py \
    tests/test_torture_compare.py \
    tests/test_train.py \
    tests/test_train_gpu_types.py \
    tests/test_train_kv_refusal.py \
    tests/test_train_recipe.py \
    tests/test_train_replay.py \
    tests/test_train_segments.py \
    tests/test_train_teacher.py \
    tests/test_train_unlearn.py \
    tests/test_transcript.py \
    tests/test_truncation_benchmark.py \
    tests/test_ttl_releases_draft.py \
    tests/test_tulu3_template.py \
    tests/test_turn_mark.py \
    tests/test_turn_write_guard.py \
    tests/test_type_plan.py \
    tests/test_type_plan_by_sensitivity.py \
    tests/test_type_plan_exact.py \
    tests/test_type_plan_size.py \
    tests/test_unicode_classes.py \
    tests/test_unknown_switches.py \
    tests/test_unload_honesty.py \
    tests/test_utf8_io.py \
    tests/test_verify_gguf.py \
    tests/test_verify_tc_compat.py \
    tests/test_vision_lora.py \
    tests/test_vision_multimodal.py \
    tests/test_watermark.py \
    tests/test_wave_a_frontier.py \
    tests/test_wave_b_frontier.py \
    tests/test_wave_c_frontier.py \
    tests/test_weight_io_bench.py \
    tests/test_worktree_identity_hook.py \
    tests/test_write_stall_experiment.py \
    tests/test_xml_schema_fallback.py \
    tests/test_yarn_betas.py
# Root tests/test_*.py excluded from ROOT_PYTEST_TESTS (each runs via
# its own Makefile target or fixture block instead of the root batch):
#   tests/test_attn_knobs.py     test (after generating test-attn/*.gguf)
#   tests/test_deepseek2.py      test-deepseek2
#   tests/test_dflash_metal.py   test-metal-dflash (via test-metal)
#   tests/test_inkling2_decode_core.py test-cuda-ink2-decode-core (a CUDA host's, scripts/cuda-gate.sh)
#   tests/test_inkling2_dense_group.py test-cuda-ink2-dense-group (a CUDA host's, scripts/cuda-gate.sh)
#   tests/test_inkling2_prompt_core.py test-cuda-ink2-prompt-core (a CUDA host's, scripts/cuda-gate.sh)
#   tests/test_metal_twin_refuse.py test-gates-core, and CI's macos-suite metal-pytest part (needs test-mv-tol)
#   tests/test_moe.py            test-moe / test-cuda-gated
#   tests/test_prune_experts.py  test-prune-experts
ROOT_PYTEST_EXCLUDE = \
    tests/test_attn_knobs.py \
    tests/test_deepseek2.py \
    tests/test_dflash_metal.py \
    tests/test_inkling2_decode_core.py \
    tests/test_inkling2_dense_group.py \
    tests/test_inkling2_prompt_core.py \
    tests/test_metal_twin_refuse.py \
    tests/test_moe.py \
    tests/test_prune_experts.py
# R6.161.17: targets that run root-collected pytest files on their own, for a quick local run. Nothing calls them:
# the root suite (test-python) runs their files, with the same environment. scripts/check-ci-roster.py holds that
# every make target with a pytest run is reached from a workflow step or a CUDA gate step, or is listed here with
# every file it runs collected by the root suite. (tests/test_weight_io_bench.py sat in ROOT_PYTEST_EXCLUDE from
# R6.96 on as run under test-weight-io-bench, which nothing called: nothing ran it.)
PYTEST_SHORTCUTS = test-apertus test-ornith-cpu test-turn-guard test-weight-io-bench
# R6.161.9: what the root pytest covers must not depend on what an earlier target left in the tree. test-python builds
# every fixture a root test opens from the tree root by name (ROOT_PYTEST_FIXTURES: test_canon_gaps, test_prefix_scored,
# test_train, test_train_replay, test_merge, test_moe_lora and test_hostile_geometry's sanitizer list; test-lora.full.gguf
# and test-moe-train.moe4-train.gguf also write the test-lora.* and test-moe-train.* files those tests read), and every
# fixture tests/test_fit_matches_load.py declares or lists (FIT_FIXTURE_TARGETS, those with a target of their own; the rest are
# the test-moe-fixture.* run below and the files the targets above write beside theirs). A root test that skips because
# its fixture was "not generated" fails the run (check-junit.py at the end).
ROOT_PYTEST_FIXTURES = test.gguf test-q8.gguf test-q4k.gguf test-bf16.gguf test-es.gguf test-g4h.gguf test-lora.full.gguf \
                       test-moe-train.moe4-train.gguf
FIT_FIXTURE_TARGETS = attn-split-g4h.gguf attn-split-hd32.gguf attn-split-hd48.gguf attn-split-hd64.gguf \
                      attn-split-moe.gptoss-top1.gguf attn-split-swa.gguf test-apertus-batch.gguf test-apertus-train.gguf \
                      test-apertus-wide.gguf test-bridge-nemo.gguf test-clef.gguf test-deepseek2-wide.gguf \
                      test-deepseek2.gguf test-es-mlock.gguf test-es8.gguf test-fp16ovf.gguf test-g4v.gguf \
                      test-gemma3-26.gguf test-gemma3-62.gguf test-gemma3.gguf test-gemma4.gguf test-granite.gguf \
                      test-hybrid-batch.gguf test-inkling2-tiny-bf16.gguf test-inkling2-tiny-f32.gguf \
                      test-inkling2-tiny-q8_0.gguf test-inkling2-train.gguf test-inkling2-varied.gguf \
                      test-iq2s-prefill.gguf test-iq2xs-prefill.gguf test-iq2xxs-prefill.gguf test-iq3s-prefill.gguf \
                      test-iq3xxs-prefill.gguf test-iq4nl-prefill.gguf test-lfm2-moe.gguf test-lfm2.gguf \
                      test-load-oom-cut.gguf test-load-oom-ffw.gguf test-load-oom-g4h.gguf test-load-oom-hybrid.gguf \
                      test-load-oom-moe.moe4.gguf test-load-oom-mtp.gguf test-load-oom-nemotron.gguf \
                      test-moe-train.moe4-train-nonorm.gguf test-muse.gguf test-mxfp4-prefill.gguf test-noisy-norms.gguf \
                      test-nope.gguf test-nvfp4-prefill.gguf test-oddff-f16.gguf test-oddff.gguf test-olmo2-plain.gguf \
                      test-olmo2.gguf test-ornith-draft.gguf test-ornith.gguf test-phi3-longrope.gguf test-prope-neox.gguf \
                      test-prope.gguf test-q3k-prefill.gguf test-q40.gguf test-q4e-splitk-1024.gguf \
                      test-q4e-splitk-lr512.gguf test-q4e-splitk.gguf test-q50-prefill.gguf test-q51-prefill.gguf \
                      test-q5k.gguf test-q6k.gguf test-qk.gguf test-qwen4exp.gguf test-rope-local.gguf \
                      test-spark-swa.gguf test-spark.gguf test-spec-cpu-granite-dense.gguf test-spec-cpu-granite.gguf \
                      test-spec-cpu-nemotron.gguf test-yarn.gguf
test-python: test-python-deps runner runner-turn-guard $(TMPL_CONF_RENDER) $(DIFFTOK) $(TEST_TC_TOL) $(TEST_QSA_SCORE) $(TEST_GPU_ID) $(TEST_LORA_GRAD) $(RUNNER_NO_MANIFEST) \
             $(TEST_NEMOCHONK_M3) \
             $(ROOT_PYTEST_FIXTURES) $(FIT_FIXTURE_TARGETS) $(ATTN_SPLIT_MOE_SIBLINGS) $(TEST_LOAD_OOM_MOE_SIBLINGS)
	@[ -f test-moe-fixture.moe4.gguf ] || $(PYTHON) scripts/make-test-moe.py test-moe-fixture > /dev/null
	RUNNER_RELEASE_GATE_SUITE=python PYTHONPATH=python/src $(PYTHON) -m pytest -rs --junitxml=.build/ci/client-python.xml python/tests/
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/client-python.xml
	RUNNER_RELEASE_GATE_SUITE=root RUNNER_REQUIRE_TURN_GUARD=1 $(ROOT_PYTEST_ENV) $(PYTHON) scripts/ci-run.py --timeout $(ROOT_PYTEST_TIMEOUT) root-pytest -- $(PYTHON) -m pytest $(PYTEST_XDIST) $(ROOT_PYTEST_ARGS) --durations=25 -ra --junitxml=.build/ci/root.xml -q $(ROOT_PYTEST_TESTS)
	$(PYTHON) scripts/check-junit.py --no-skips-matching 'not generated' .build/ci/root.xml

# The python half again, against the ASan+UBSan build (R6.68.21): `make
# debug`, copied over ./runner for the run (RUNNER_COPY_FROM, so the
# `runner` prerequisite inside test-python keeps it there instead of
# restoring the optimized copy) and put back after it, pass or fail. tests/sanitizer_reports.py moves every child's report into a file
# named after its test, and the run fails on any file even when every test
# passed: most tests never read a child's stderr for a report, and a server's
# log can be deleted with its report in it (R6.68.20). CPU only: under ASan,
# cuInit fails unless ASAN_OPTIONS has protect_shadow_gap=0, and the driver
# keeps process-lifetime allocations (tests/lsan.supp). -O0 is several times
# slower than the optimized build, hence the scale on absolute test timeouts
# (RUNNER_TEST_TIMEOUT_SCALE) and the longer limit. No device is visible
# through CUDA_VISIBLE_DEVICES=-1, the value tests/_no_device.py holds: an
# empty value hides nothing on Windows (R6.152.8.1).
SAN_PYTEST_ENV = CUDA_VISIBLE_DEVICES=-1 RUNNER_TEST_TIMEOUT_SCALE=8 \
                 ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1 \
                 LSAN_OPTIONS=suppressions=$(CURDIR)/tests/lsan.supp PYTHONPATH=tests
SAN_PYTEST_SHARD ?=
SAN_PYTEST_SHARD_ARG = $(if $(SAN_PYTEST_SHARD),--sanitizer-shard=$(SAN_PYTEST_SHARD),)
test-python-sanitized: debug
	@rc=0; $(MAKE) --no-print-directory test-python RUNNER_COPY_FROM=runner-debug \
	    ROOT_PYTEST_ENV="$(SAN_PYTEST_ENV)" ROOT_PYTEST_ARGS="-p sanitizer_reports $(SAN_PYTEST_SHARD_ARG)" \
	    ROOT_PYTEST_TIMEOUT=$(SAN_PYTEST_TIMEOUT) || rc=$$?; \
	  $(MAKE) --no-print-directory runner; exit $$rc
SAN_PYTEST_TIMEOUT ?= 7200

# --------------------------------------------------------------------------
# Template conformance: runner's native C chat renderer vs the model's OWN
# jinja chat template, byte for byte.
#
# Runner renders chat templates in C rather than executing jinja. That is
# deliberate, but it makes silent drift the DEFAULT failure mode, and
# tests/test_template.c cannot catch it: its goldens were written from
# runner's own output, so they prove self-consistency and nothing else. This
# target is the missing oracle.
#
# NOT part of `make test`, on purpose. Three reasons, in order of weight:
#
#   1. It needs an oracle that is not in the tree. The HF-backed families are
#      fetched over the network; the rest are read out of multi-GB GGUFs under
#      models/. `make test` is the offline gate, and a gate that goes red
#      because huggingface.co blinked is a gate people learn to ignore --
#      which is exactly how the goldens rotted in the first place.
#   2. The cache cannot rescue it either: the oracles live under .build/, and
#      `make clean` wipes .build. `make clean && make test` would therefore
#      always need the network back.
#   3. It reports THREE outcomes, not two (exit 2 = "not checked"), because an
#      unavailable oracle must never be counted as conformance. `make test` is
#      binary. Folding a three-state gate into it loses the state that matters.
#
# So it gets its own target, and CI runs it as its own job (.github/workflows/
# ci.yml, job `template-conformance`) restricted to the network-backed
# families, where a red is unambiguous.
#
#   make template-conformance           run the gate (fetches missing oracles)
#   make template-conformance-refresh   re-fetch every oracle first
#   make template-conformance-baseline  re-record the known-difference backlog
#
# The backlog (scripts/template-conformance-baseline.json) holds the
# differences that are BUGS. The gate fails on NEW drift; the backlog keeps
# the existing ones counted and visible instead of quietly allowlisted.
# Intentional deviations go in scripts/template-conformance-allowlist.json,
# and only with a source citation the harness re-verifies on every run.
TEMPLATE_CONFORMANCE = scripts/template-conformance.py

template-conformance:
	$(PYTHON) $(TEMPLATE_CONFORMANCE)

template-conformance-refresh:
	$(PYTHON) $(TEMPLATE_CONFORMANCE) --refresh

template-conformance-baseline:
	$(PYTHON) $(TEMPLATE_CONFORMANCE) --write-baseline

# Harmony's oracle is the openai-harmony LIBRARY, not the jinja in the GGUF:
# that jinja is a reimplementation of the spec with gaps it structurally
# cannot close (no content_type field, so it can never emit <|constrain|>).
# This target records the library's renders so a machine without it still
# checks harmony instead of skipping it. Needs `pip install openai-harmony`,
# or RUNNER_HARMONY_PYTHON pointing at an interpreter that has it.
template-conformance-harmony-oracle:
	$(PYTHON) $(TEMPLATE_CONFORMANCE) --write-harmony-oracle

smoke: runner test.gguf
	./$(RUNNER_EXE) --version
	./$(RUNNER_EXE) --caps
	./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; p=json.load(sys.stdin)['sampling_presets']; assert {x['name'] for x in p} >= {'generic','qwen3','llama3','gemma3','phi3'} and all(x['source'] for x in p); print('preset table ok')"
	./$(RUNNER_EXE) -m test.gguf -p "hello" -n 8 --temp 0 --gpu off
	./$(RUNNER_EXE) -m test.gguf -p "hi" -n 24 --temp 0 --json --gpu off 2>/dev/null | $(PYTHON) -c "import json,sys; json.load(sys.stdin); print('valid json')"
	./$(RUNNER_EXE) --caps | $(PYTHON) -c "import json,sys; c=json.load(sys.stdin); assert c['kv_types'] == ['f16','q8','k8v4','fp4'], c['kv_types']; assert c['kv_type_default'] == 'f16', 'q8 KV is lossy: f16 must stay the default'; print('kv cache types ok')"
	./$(RUNNER_EXE) -m test.gguf -p "hello" -n 8 --temp 0 --gpu off --kv q8 2>&1 | grep -q "head_dim not a multiple of 32" && echo "kv q8 fallback ok"

release-check: runner
	@set -e; \
	tag="$${TAG:-v$$(./$(RUNNER_EXE) --version | sed 's/^runner //')}"; \
	tmp="$$(mktemp)"; \
	trap 'rm -f "$$tmp"' EXIT; \
	printf '%s\n' "$$(./$(RUNNER_EXE) --version)" > "$$tmp"; \
	printf 'tag:        %s\ncommit:     %s\nbuilt:      local\n' "$$tag" "$$(git rev-parse HEAD 2>/dev/null || echo unknown)" >> "$$tmp"; \
	$(PYTHON) scripts/check-release.py --tag "$$tag" --binary ./$(RUNNER_EXE) \
		--build-info "$$tmp" --commit "$$(git rev-parse HEAD 2>/dev/null || echo unknown)"

# Truncation-recovery regression gate. Runner's headline is that a schema-
# constrained tool call stays a parseable tool_calls entry when the token
# budget runs out mid-object (finish_reason "length"), and completes at the
# 64-token control. This spawns Runner on the CPU fixture, drives the pinned
# token ladder, and fails red if any rung loses the property. The property is
# an engine guarantee (grammar + closer), not model quality, so the tiny
# fixture exhibits it with no GPU or competitor. See docs/truncation-benchmark.md
# for the full head-to-head recipe and the committed raw results.
test-truncation: runner test.gguf
	$(PYTHON) scripts/truncation-benchmark.py --model test.gguf --assert

# Real models through every surface (scripts/family-sweep.py). Not part of
# `make test`: it needs a shelf of real GGUFs and, for the gpu rows, a device.
# The roster is the set of families whose behaviour a fixture cannot model:
# thinking blocks, native tool protocols, constrained turns (R4.12.27; every
# defect of 2026-10-02 passed every fixture test). Exit 0 clean, 1 an engine
# FAIL, 2 a model missing from the shelf.
#   make sweep-thinking RUNNER_SWEEP_MODELS=/path/to/models SWEEP_BACKENDS=cpu,gpu
SWEEP_BACKENDS ?= cpu
SWEEP_OUT      ?= family-sweep-out
SWEEP_THREADS  ?= 0
.PHONY: sweep-thinking
sweep-thinking: runner
	@test -n "$(RUNNER_SWEEP_MODELS)" || { echo "error: set RUNNER_SWEEP_MODELS to the model shelf"; exit 2; }
	RUNNER_SWEEP_MODELS="$(RUNNER_SWEEP_MODELS)" $(PYTHON) scripts/family-sweep.py \
		--roster scripts/sweep-rosters/thinking.json --only $(SWEEP_BACKENDS) \
		--threads $(SWEEP_THREADS) --out-dir $(SWEEP_OUT)

# Optional ecosystem gate. Install the pinned Python and Node dependencies in
# tests/compatibility first; Runner itself remains dependency-free.
compat-consumers: runner test.gguf
	$(PYTHON) scripts/consumer_compat.py

# ---------------------------------------------------------------- fuzzing
#
# libFuzzer harnesses for the hand-written parsers that eat untrusted input.
# clang-only: `make fuzz` prints a notice and succeeds when clang is absent
# (the Windows dev box is msys2/gcc), so it never breaks a normal build.
#
# Runs are deliberately short and memory-capped so CI can afford them. Seeds
# are the committed corpora under tests/fuzz/corpus/<target>/; libFuzzer's own
# discoveries and any crash artifacts go to the throwaway fuzz-corpus/ tree
# rather than dirtying the checkout.
FUZZ_CLANG   ?= clang
FUZZ_TIME    ?= 20
FUZZ_RSS_MB  ?= 2048
FUZZ_TARGETS = json_parse schema_compile sval_feed sval_trial jsonv_feed \
               gguf_open http_request tokenizer model_load gguf_split \
               tool_stream record_check session_read train_record inkling_open
# -O1 -g: libFuzzer wants speed but ASan reports want frames.
# No -march=native and no -ffast-math: the point here is defined behaviour,
# and UBSan must abort rather than warn or the run cannot gate anything.
FUZZ_INSTRUMENTATION = -fsanitize=fuzzer,address,undefined
FUZZ_FLAGS = -g -O1 -std=gnu11 -Wall -Wextra -Wno-unused-parameter -I src \
             -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=undefined \
             -fno-omit-frame-pointer
ifneq ($(STRICT_BUILD),)
override FUZZ_FLAGS += -Werror -Wshadow
endif

FUZZ_SRC_json_parse     = src/json.c
FUZZ_SRC_schema_compile = src/json.c $(SCHEMA_SRC) src/jsonmode.c
FUZZ_SRC_sval_feed      = src/json.c $(SCHEMA_SRC) src/jsonmode.c
FUZZ_SRC_sval_trial     = src/json.c $(SCHEMA_SRC) src/jsonmode.c
FUZZ_SRC_jsonv_feed     = src/jsonmode.c
FUZZ_SRC_gguf_open      = src/gguf.c src/compat.c src/quants.c
FUZZ_SRC_http_request   = src/http.c src/json.c src/compat.c
FUZZ_SRC_tokenizer      = src/tokenizer.c src/gguf.c src/compat.c src/quants.c
FUZZ_SRC_model_load     = src/model.c $(INKLING2_SRC) src/qsa_score.c src/gguf.c src/compat.c src/quants.c src/vramreg.c src/gpu_none.c
FUZZ_SRC_gguf_split     = src/gguf.c src/compat.c src/quants.c
FUZZ_SRC_inkling_open  = src/inkling2_gguf.c src/inkling2.c src/gguf.c src/compat.c src/quants.c
FUZZ_SRC_tool_stream    = src/template.c src/gguf.c src/tokenizer.c $(SCHEMA_SRC) src/jsonmode.c \
                          src/json.c src/compat.c src/quants.c
FUZZ_SRC_record_check   = src/envelope.c src/ed25519.c $(MLDSA_SRC) src/json.c src/compat.c
FUZZ_SRC_train_record   = src/train_record.c src/envelope.c src/ed25519.c $(MLDSA_SRC) src/json.c src/compat.c
# session.c's writer half calls the engine, so its reader links the server's
# whole source set, as the thread-sanitizer gates do
FUZZ_SRC_session_read   = $(filter-out tests/test_swap_race.c $(GPU_SRC),$(TEST_SWAP_RACE_SRC)) src/gpu_none.c

fuzz-%: tests/fuzz/fuzz_%.c tests/fuzz/fuzz_files.h $(PMATH_FUZZ_OBJ) $(wildcard src/*.c) $(HDR)
	$(FUZZ_CLANG) $(FUZZ_FLAGS) $(FUZZ_EXTRA_FLAGS) tests/fuzz/fuzz_$*.c $(FUZZ_SRC_$*) $(PMATH_FUZZ_OBJ) -o $@ -lm -lpthread $(FUZZ_EXTRA_FLAGS)

# the registered targets, one per line, for a job that shards them itself
fuzz-targets:
	@printf '%s\n' $(FUZZ_TARGETS)

# build only; useful on its own to check the harnesses still compile
fuzz-build: $(addprefix fuzz-,$(FUZZ_TARGETS))

# allocator_may_return_null: a size read straight out of an untrusted file can
# ask for tens of GB. Aborting on that turns every run into the same
# already-known resource finding and hides everything behind it; returning NULL
# instead makes the allocation *fail*, which is the behaviour on any host
# without memory overcommit and which these parsers are supposed to handle. It
# also means the OOM paths get fuzzed rather than skipped.
FUZZ_SAN_OPTS = allocator_may_return_null=1:max_allocation_size_mb=1024

# gguf_open mutes its own stderr per call (see the harness); log_path keeps
# sanitizer reports that are raised inside the muted window.
FUZZ_ENV_gguf_open = ASAN_OPTIONS=$(FUZZ_SAN_OPTS):log_path=.build/fuzz-findings/gguf_open/asan \
                     UBSAN_OPTIONS=log_path=.build/fuzz-findings/gguf_open/ubsan
# a valid GGUF header is ~8 KB; without a cap libFuzzer sizes inputs from the
# largest seed and spends the budget copying weights instead of parsing
FUZZ_ARGS_gguf_open = -max_len=16384 -dict=tests/fuzz/gguf.dict
# a request header is kilobytes at most; without a cap the mutator spends the
# budget on multi-megabyte buffers that reach no branch the small ones miss
FUZZ_ARGS_http_request = -max_len=16384 -dict=tests/fuzz/http.dict
FUZZ_ARGS_tokenizer = -max_len=8192
FUZZ_ARGS_model_load = -max_len=1048576 -dict=tests/fuzz/gguf.dict
FUZZ_ARGS_gguf_split = -max_len=1048576
# a model's turn is kilobytes; the split-point property is found on short ones
FUZZ_ARGS_tool_stream = -max_len=4096 -dict=tests/fuzz/tool_stream.dict
FUZZ_ARGS_record_check = -max_len=16384 -dict=tests/fuzz/record.dict
FUZZ_ARGS_train_record = -max_len=32768 -dict=tests/fuzz/train_record.dict
FUZZ_ARGS_session_read = -max_len=65536
FUZZ_ENV_record_check = ASAN_OPTIONS=$(FUZZ_SAN_OPTS):log_path=.build/fuzz-findings/record_check/asan UBSAN_OPTIONS=halt_on_error=1:log_path=.build/fuzz-findings/record_check/ubsan
FUZZ_ENV_train_record = ASAN_OPTIONS=$(FUZZ_SAN_OPTS):log_path=.build/fuzz-findings/train_record/asan UBSAN_OPTIONS=halt_on_error=1:log_path=.build/fuzz-findings/train_record/ubsan
FUZZ_ENV_session_read = ASAN_OPTIONS=$(FUZZ_SAN_OPTS):log_path=.build/fuzz-findings/session_read/asan UBSAN_OPTIONS=halt_on_error=1:log_path=.build/fuzz-findings/session_read/ubsan
FUZZ_ENV_model_load = ASAN_OPTIONS=$(FUZZ_SAN_OPTS):log_path=.build/fuzz-findings/model_load/asan UBSAN_OPTIONS=halt_on_error=1:log_path=.build/fuzz-findings/model_load/ubsan
FUZZ_ENV_gguf_split = ASAN_OPTIONS=$(FUZZ_SAN_OPTS):log_path=.build/fuzz-findings/gguf_split/asan UBSAN_OPTIONS=halt_on_error=1:log_path=.build/fuzz-findings/gguf_split/ubsan

# $(foreach) not a shell loop: the per-target FUZZ_ENV_*/FUZZ_ARGS_* lookups
# have to happen while make is expanding, which `for t in ...; $(VAR_$$t)`
# cannot do (make would resolve the name before the shell ever sets $t)
fuzz-run: fuzz-build
	$(PYTHON) scripts/fuzz-seeds.py fuzz-corpus
	@$(foreach t,$(FUZZ_TARGETS), \
		echo "== fuzzing $(t) for $(FUZZ_TIME)s =="; \
		mkdir -p fuzz-corpus/$(t) .build/fuzz-findings/$(t); \
		env ASAN_OPTIONS=$(FUZZ_SAN_OPTS) $(FUZZ_ENV_$(t)) \
		    ./fuzz-$(t) fuzz-corpus/$(t) tests/fuzz/corpus/$(t) \
			-max_total_time=$(FUZZ_TIME) -rss_limit_mb=$(FUZZ_RSS_MB) \
			-malloc_limit_mb=1024 \
			-timeout=25 -artifact_prefix=.build/fuzz-findings/$(t)/ \
			-print_final_stats=1 $(FUZZ_ARGS_$(t)) \
			|| { cat .build/fuzz-findings/$(t)/asan.* .build/fuzz-findings/$(t)/ubsan.* 2>/dev/null; exit 1; }; \
	)
	@echo "fuzz: all targets clean"

fuzz:
	@if command -v $(FUZZ_CLANG) > /dev/null 2>&1; then \
		$(MAKE) --no-print-directory fuzz-run; \
	else \
		echo "make fuzz: skipped -- '$(FUZZ_CLANG)' is not on PATH."; \
		echo "            libFuzzer needs clang; install it or set FUZZ_CLANG=<path>."; \
	fi

clean:
	rm -f test-moe-fixture.*.gguf test-q8.gguf test-bf16.gguf test-inkling2-train.gguf runner runner-debug runner-no-manifest.exe $(TEST_INKLING2_GRAD) $(TEST_UTF8_CONSOLE) $(TEST_JSON_SCHEMA) $(TEST_SVAL_WALK) $(TEST_JSRE) $(TEST_JSON_OOM) $(TEST_MICRO_SCHED) \
		$(TEST_TEMPLATE_OOM) $(TEST_ATEM_OOM) $(TEST_TEMPLATE_FAMILIES) \
	      $(TEST_SCHEMA_OOM) $(TEST_SAMPLER) $(TEST_TOKENIZER) \
	      $(TEST_TOKENIZER_OOM) $(TEST_TOK_CLASSES) $(TEST_TEMPLATE) $(TEST_PROMPT_MARKS) $(TEST_SHARED) $(TEST_MLOCK) $(TEST_WILLNEED) $(TEST_POPULATE) $(TEST_SPAWN_EINTR) \
	      $(TEST_BATCH) $(TEST_QWEN4_SPEED) $(TEST_BIND) $(TEST_HOST_HEADER) $(TEST_VRAMREG) $(TEST_UPLOAD_REPORT) $(TEST_TRAIN_GPU) $(TEST_TRAIN_RECORD) test-shared-asan-bin \
	      $(TEST_KV_TOL) $(TEST_PREFILL_BITS) $(TEST_KV_FP4) $(TEST_CUDA_KVFP4) $(TEST_CUDA_QKNORM_FULL) $(TEST_CUDA_MOE_TWIN_IQ) $(TEST_CUDA_KV_LAZY) $(TEST_CUDA_HEAD_EPILOGUE) $(TEST_CUDA_VMM) $(TEST_TC_TOL) $(TEST_MV_TOL) $(TEST_ATTN_TOL) $(TEST_GPU_ID) $(TEST_MOE_TOL) $(TEST_MOE_ROUTER) $(TEST_PAGING_WARN) $(TEST_AUTOFIT) test-qwen4-ple $(TEST_QWEN4_TRAIN_GRAD) $(TEST_RESP_SM) $(TEST_PREFIX) $(TEST_GRAMMAR_FF) $(TEST_CHOICE_MASS) $(TEST_TOOLS) $(DIFFTOK) \
	      $(TEST_QUANTS_SIMD) $(TEST_IQ_DECODE) $(TEST_KQ_STAGE) $(TEST_QUANT_KAT) $(TEST_METAL_ADMISSION) \
	      $(TEST_QUANTIZE) $(TEST_KVSNAP_REPLACE) $(TEST_PARTIAL_FDOPEN) $(TEST_VRAM_ROLLBACK) $(TEST_GGUF_GETTERS) $(TEST_HFHUB) \
	      $(TEST_PARSE) $(TEST_PMATH_GATE) $(TEST_THREAD_DEFAULT) $(TEST_TPOOL_SPIN) test-tpool-spin-tsan-bin $(TEST_SLOW_NOTE) $(TEST_INKLING2_THREADS) test-inkling2-threads.out $(TEST_INKLING2_FAST) test-inkling2-fast.out $(TEST_INKLING2_REQUANT) test-inkling2-requant.out $(TEST_INKLING2_KVQ8) test-inkling2-kvq8.out $(TEST_INKLING2_VERIFY) $(INKLING2_VERIFY_FIXTURE) $(TEST_INKLING2_VMATH) test-inkling2-vmath.out $(INKLING2_TINY_DENSE) $(INKLING2_TINY_CTX4K) $(INKLING2_WIDE) $(INKLING2_WIDE_Q6K) $(INKLING2_WIDE_Q6K).quant.json $(INKLING2_E32) $(TEST_INK2_POOL_BENCH_BIN) test-inkling2-tiny-f16.gguf test-inkling2-tiny-lora.gguf $(TEST_INKLING2_CUDA) $(BENCH_INKLING2_CUDA_CORE) $(TEST_NVFP4_DOT) test-nvfp4-dot.out $(TEST_INKLING2) $(TEST_INKLING2_PROVIDER) $(TEST_INKLING2_GGUF) $(INKLING2_READ) $(TEST_CAPACITY) $(TEST_METAL_OWNERSHIP) $(TEST_METAL_SHADERS) $(TEST_METAL_ACT) $(TEST_METAL_KQUANTS) $(TEST_MODEL_LOAD_FAILURE) $(TEST_MODEL_LOAD_OOM) $(TEST_MV_SCRATCH) test-load-oom-* test-model-load-oom.err $(TEST_QUANTIZE_OOM) test-quantize-oom* $(TEST_MOE_HOST_BRIDGE) test-bridge-nemo* test-moe-host-bridge.err $(TEST_LORA_CHAINS) $(TEST_MVT_CHAINS) $(TEST_DN_RECURRENCE) $(TEST_ATTN_BW) \
	      $(TEST_FILE_ID) test-file-identity.tmp \
	      $(TEST_BUDGET) $(TEST_ATTRIB) $(TEST_MSG_OOM) $(TEST_SESSION_DF) $(TEST_STOP_CONSTRAINT) $(TEST_ROPE_YARN) $(TEST_LONGROPE) $(TEST_PREFILL_BATCH) $(TEST_CUDA_LONGROPE) $(TEST_CUDA_BATCH_COLS) $(TEST_CUDA_BATCH_Q35) $(TEST_ATTN_SCALE) $(TEST_DOT_ROUTE) \
	      $(TMPL_CONF_RENDER) \
	      $(TEST_SPLIT_GUARD) split-guard.out test-swap-race-bin test-tokenizer-race-bin test-inkling2-threads-tsan-bin test-decide-race-bin test-decide-race-gpu-bin \
	      runner-gpu-stub $(TEST_NEMOCHONK_M1) $(TEST_NEMOCHONK_M2) $(TEST_NEMOCHONK_M3) $(TEST_NEMOCHONK_M4) $(TEST_NEMOCHONK_M5) $(TEST_KIMI) $(TEST_NC_METAL_SPANS) $(TEST_VISION_ENCODERS) $(TEST_VISION_LORA_GRAD) $(TEST_VISION_METAL) $(TEST_VISION_LORA_METAL) $(TEST_NC_METAL_MIXED)
	rm -rf test-attn
	rm -rf .build
	rm -f shared-noid.out
	rm -f metal-cpu.out metal-fallback.out metal-fallback.err
	rm -f metal-init-fallback.out metal-init-fallback.err
	rm -f metal-prefill-loop.out metal-prefill-native.out metal-prefill-native.err
	rm -f metal-decode1-cpu.out metal-decode1-gpu.out metal-decode1-gpu.err
	rm -f metal-split-cpu.out metal-split-gpu.out metal-split-gpu.err
	rm -f metal-split-whole.out metal-split-whole.err
	rm -f metal-bind-cpu.out metal-bind-gpu.out metal-bind-gpu.err
	rm -f metal-kv-q8.err metal-moe-dense.out metal-moe1.out metal-moe1.err
	rm -f metal-moe2.out metal-moe2.err
	rm -f metal-gptoss-moe-cpu.out metal-gptoss-moe-gpu.out metal-gptoss-moe-gpu.err
	rm -f metal-gemma4-moe-cpu.out metal-gemma4-moe-gpu.out metal-gemma4-moe-gpu.err
	rm -f metal-swa-cpu.out metal-swa-gpu.out metal-swa-gpu.err test-swa.gguf
	rm -f test-spark.gguf test-spark-swa.gguf test-spark-q8.gguf test-spark-q40.gguf test-deepseek2.gguf test-deepseek2-wide.gguf
	rm -f attn-split-hd32.gguf attn-split-hd48.gguf attn-split-hd64.gguf attn-split-swa.gguf attn-split-g4h.gguf attn-split-moe.*.gguf \
	      test-g4h.gguf test-noisy-norms.gguf test-apertus-batch.gguf test-fp16ovf.gguf \
	      test-spec-cpu-granite.gguf test-spec-cpu-granite.missing-ssm_d.gguf \
	      test-spec-cpu-granite-dense.gguf test-spec-cpu-granite-dense.missing-ssm_d.gguf \
	      test-spec-cpu-nemotron.gguf test-spec-cpu-nemotron.missing-ssm_d.gguf \
	      test-hybrid-batch.gguf test-hybrid-batch.missing-ssm_d.gguf
	rm -f test-g4id-*.gguf test-metal-g4id.out
	rm -f metal-es-cpu.out metal-es-gpu.out metal-es-gpu.err test-es.gguf test-es-cfg.gguf
	rm -f $(addprefix fuzz-,$(FUZZ_TARGETS))
	rm -rf fuzz-corpus

# regenerate the committed PTX headers. Normal builds and CI use the committed
# src/kernels_ptx.h and src/kernels_ptx80.h. Run it through
# tools/ptx-toolchain/make-ptx.sh, which builds the pinned toolchain
# (tools/ptx-toolchain/ptx-linux-64.lock) and reproduces the committed headers
# byte for byte; another nvcc, other runtime headers or another host compiler
# change kernels (R8.23). The ptx-reproducible workflow checks it.
NVCC ?= nvcc
NVCC_CCBIN ?=
# the ptxas beside that nvcc (make ptx assembles the embedded strings with it)
PTXAS ?= $(if $(findstring /,$(NVCC)),$(dir $(NVCC))ptxas,ptxas)
ptx: src/kernels.cu src/kernels_ple4.cuh src/ple4_trace.h src/kernels_sm80.cu src/kernels_tc2.cuh src/kernels_tc2_iq.cuh \
     src/kernels_iq4_table.cuh src/kernels_iq_grids.cuh src/kernels_iq_stage.cuh src/iq_decode.h \
     src/kernels_kq_stage.cuh src/kernels_tc2_kq.cuh src/kq_stage.h src/nvfp4_segt.h src/kernels_train.cuh \
     src/kernel_args.h \
     src/tdn_args.h src/train_args.h src/kernels_i8.cuh
	$(NVCC) $(if $(NVCC_CCBIN),-ccbin $(NVCC_CCBIN)) -ptx -arch=compute_75 -O3 -o src/kernels.ptx src/kernels.cu
	$(NVCC) $(if $(NVCC_CCBIN),-ccbin $(NVCC_CCBIN)) -ptx -arch=compute_80 -O3 -o src/kernels_sm80.ptx src/kernels_sm80.cu
	python3 scripts/embed-ptx.py || python scripts/embed-ptx.py
	EMBED_IN=src/kernels_sm80.ptx EMBED_OUT=src/kernels_ptx80.h EMBED_NAME=k_ptx80_src python3 scripts/embed-ptx.py || \
	EMBED_IN=src/kernels_sm80.ptx EMBED_OUT=src/kernels_ptx80.h EMBED_NAME=k_ptx80_src python scripts/embed-ptx.py
	@# R6.161.2: each kernel's parameter count, which a hand launch in tests is held to
	python3 scripts/ptx-param-counts.py --write || python scripts/ptx-param-counts.py --write
	@# R6.90: nothing in the embedded strings above their pinned .version (the
	@# driver's JIT rejects a module whole for one such line); ptxas, for the
	@# target each names, decides, beside the scan of the features we know
	python3 scripts/check-ptx-isa.py --ptxas "$(PTXAS)" src/kernels_ptx.h src/kernels_ptx80.h || \
	python scripts/check-ptx-isa.py --ptxas "$(PTXAS)" src/kernels_ptx.h src/kernels_ptx80.h

# A duplicate target name makes make DISCARD one recipe and say so — but only
# as a warning, scrolling past in the build noise. That is exactly how
# test-split-guard sat unbuilt and unreferenced for as long as it existed: the
# diagnosis was printed on every single build and nobody was reading it.
#
# "overriding commands for target" is never benign. It always means a recipe
# was silently thrown away. Promote it to a failure rather than a warning.
#
# -n on a do-nothing target is enough: these warnings are emitted while make
# PARSES the makefile, before any recipe runs, so this costs a parse and no
# work at all.
makefile-noop:
	@:

FORCE:
	@:

test-python-deps:
	@$(PYTHON) -c "import pytest" >/dev/null 2>&1 || { \
		echo "error: make test requires pytest for $(PYTHON)"; \
		echo "install it with '$(PYTHON) -m pip install pytest' or set PYTHON to an interpreter that already has it"; \
		exit 1; \
	}
	@[ -z "$(PYTEST_WORKERS)" ] || $(PYTHON) -c "import xdist" >/dev/null 2>&1 || { \
		echo "error: PYTEST_WORKERS=$(PYTEST_WORKERS) needs pytest-xdist for $(PYTHON) (tests/ci/requirements.txt)"; \
		exit 1; \
	}
	@echo "python test dependencies ok ($(PYTHON))"

# Local commit-msg hook for the publication rule (AGENTS.md); CI runs the same
# script over every pull request, this only moves the refusal to commit time.
hooks:
	git config core.hooksPath .githooks
	@echo "commit-msg and pre-commit hooks installed (core.hooksPath = .githooks)"

test-makefile-sane:
	@out=$$($(MAKE) -n --no-print-directory makefile-noop 2>&1); \
	case "$$out" in \
	  *"overriding commands"*) \
	    echo "FAIL: duplicate make target — a recipe is being discarded:"; \
	    echo "$$out" | grep -E "overriding commands|ignoring old commands"; \
	    exit 1;; \
	esac; \
	qline=$$($(MAKE) -Bn --no-print-directory runner | grep -- ' -c src/quants.c '); \
	test -n "$$qline" || { echo "FAIL: quants.c is not a separate translation unit"; exit 1; }; \
	echo "$$qline" | grep -q -- ' -fno-fast-math ' || { echo "FAIL: quants.c lacks -fno-fast-math"; exit 1; }; \
	case "$$qline" in *" -ffast-math "*) echo "FAIL: quants.c still has -ffast-math"; exit 1;; esac; \
	zline=$$($(MAKE) -Bn --no-print-directory runner | grep -- ' -c src/quantize.c '); \
	test -n "$$zline" || { echo "FAIL: quantize.c is not a separate translation unit"; exit 1; }; \
	echo "$$zline" | grep -q -- ' -fno-fast-math ' || { echo "FAIL: quantize.c lacks -fno-fast-math"; exit 1; }; \
	case "$$zline" in *" -ffast-math "*) echo "FAIL: quantize.c still has -ffast-math"; exit 1;; esac; \
	tline=$$($(MAKE) -Bn --no-print-directory runner | grep -- ' -c src/train_lr.c '); \
	test -n "$$tline" || { echo "FAIL: train_lr.c is not a separate translation unit"; exit 1; }; \
	echo "$$tline" | grep -q -- ' -fno-fast-math ' || { echo "FAIL: train_lr.c lacks -fno-fast-math"; exit 1; }; \
	echo "$$tline" | grep -q -- ' -ffp-contract=off' || { echo "FAIL: train_lr.c lacks -ffp-contract=off"; exit 1; }; \
	case "$$tline" in *" -ffast-math "*) echo "FAIL: train_lr.c still has -ffast-math"; exit 1;; esac; \
	sline=$$($(MAKE) -Bn --no-print-directory runner | grep -- ' -c src/qsa_score.c '); \
	test -n "$$sline" || { echo "FAIL: qsa_score.c is not a separate translation unit"; exit 1; }; \
	echo "$$sline" | grep -q -- ' -fno-fast-math ' || { echo "FAIL: qsa_score.c lacks -fno-fast-math"; exit 1; }; \
	echo "$$sline" | grep -q -- ' -ffp-contract=off' || { echo "FAIL: qsa_score.c lacks -ffp-contract=off"; exit 1; }; \
	case "$$sline" in *" -ffast-math "*) echo "FAIL: qsa_score.c still has -ffast-math"; exit 1;; esac; \
	sline=$$($(MAKE) -Bn --no-print-directory T3=1 runner | grep -- ' -c src/qsa_score.c '); \
	echo "$$sline" | grep -q -- ' -ffp-contract=off' || { echo "FAIL: the T3 build's qsa_score.c lacks -ffp-contract=off"; exit 1; }; \
	case "$$sline" in *" -ffast-math "*) echo "FAIL: the T3 build's qsa_score.c has -ffast-math"; exit 1;; esac; \
	for tgt in runner debug test-batch-owner-asan test-inkling2-threads-tsan fuzz-gguf_open fuzz-replay-gguf_open; do \
	  pline=$$($(MAKE) -Bn --no-print-directory $$tgt | grep -- ' -c src/pmath.c '); \
	  test -n "$$pline" || { echo "FAIL: $$tgt does not compile src/pmath.c as a separate translation unit"; exit 1; }; \
	  for flag in -fno-fast-math -ffp-contract=off -DRUNNER_PMATH_STRICT_BODIES -DRUNNER_PMATH_IMPL; do \
	    echo "$$pline" | grep -q -- " $$flag" || { echo "FAIL: $$tgt pmath.c lacks $$flag"; exit 1; }; \
	  done; \
	  echo "$$pline" | grep -qE -- '(^|[[:space:]])-ffast-math([[:space:]]|$$)' && { echo "FAIL: $$tgt pmath.c still has -ffast-math"; exit 1; } || true; \
	done; \
	xline=$$($(MAKE) -Bn --no-print-directory cross-riscv64 | grep -- 'src/pmath.c'); \
	test -n "$$xline" || { echo "FAIL: cross-riscv64 has no src/pmath.c compile rule"; exit 1; }; \
	for flag in -fno-fast-math -ffp-contract=off -DRUNNER_PMATH_STRICT_BODIES -DRUNNER_PMATH_IMPL; do \
	  echo "$$xline" | grep -q -- "$$flag" || { echo "FAIL: cross-riscv64 pmath.c lacks $$flag"; exit 1; }; \
	done; \
	echo "$$xline" | grep -qE -- '(^|[[:space:]])-ffast-math([[:space:]]|$$)' && { echo "FAIL: cross-riscv64 pmath.c has -ffast-math"; exit 1; } || true; \
	bline=$$($(MAKE) -Bn --no-print-directory CFLAGS=-O0 runner | grep -- ' src/model.c '); \
	test -n "$$bline" || { echo "FAIL: release-style build has no model.c compile line"; exit 1; }; \
	echo "$$bline" | grep -q -- ' $(GPU_BACKEND_DEF) ' || { \
		echo "FAIL: command-line CFLAGS dropped backend identity $(GPU_BACKEND_DEF)"; \
		exit 1; \
	}; \
	for f in src/model.c src/engine.c src/completion.c src/server.c src/scheduler.c src/registry.c src/provenance.c src/lineage.c src/train_record.c src/respstore.c src/receipts.c src/watermark.c src/kvsnap.c src/session.c src/api_responses.c src/api_anthropic.c src/template.c $(SCHEMA_SRC) src/jsonmode.c src/tokenizer.c src/sample.c src/envelope.c src/oms.c src/http.c src/json.c src/gguf.c; do \
	  $(CC) -fsyntax-only -std=gnu11 -Werror=vla -DRUNNER_GPU_CUDA -I src $$f 2>/dev/null || { \
	    echo "FAIL: $$f declares a variable-length stack array (the forward runs on 512 KB server threads; size by file values goes on the heap)"; exit 1; }; done; \
	tline=$$($(MAKE) -Bn --no-print-directory T3=1 CFLAGS="-O3 -ffast-math" runner | grep -- ' src/model.c '); \
	test -n "$$tline" || { echo "FAIL: T3 build has no model.c compile line"; exit 1; }; \
	case "$$tline" in *" -ffast-math "*) echo "FAIL: T3=1 left -ffast-math in the engine build"; exit 1;; esac; \
	for f in -fno-fast-math -ffp-contract=off -DRUNNER_PORTABLE_MATH -DRUNNER_CANON_KERNELS -DRUNNER_T3_BUILD; do \
	  echo "$$tline" | grep -q -- " $$f " || { echo "FAIL: T3=1 build lacks $$f"; exit 1; }; done; \
	echo "$$tline" | grep -q -- " -include src/pmath.h " || { echo "FAIL: T3=1 build does not read pmath.h first in every unit (R6.86)"; exit 1; }; \
	rplan=$$($(MAKE) -n --no-print-directory CC="$(CC) -DRUNNER_R6161_7_SWITCH" $(TEST_NVFP4_DOT)); \
	printf '%s\n' "$$rplan" | grep -q -- "> $(CONFIG_STAMP)" || { echo "FAIL: a configuration switch does not rewrite $(CONFIG_STAMP) (R6.161.7)"; exit 1; }; \
	printf '%s\n' "$$rplan" | grep -- "> $(CONFIG_STAMP)" | grep -q -- "sleep 1 &&" || { echo "FAIL: a configuration switch writes $(CONFIG_STAMP) without the one-second wait, so a binary linked in that second stays the old configuration's (R6.161.7)"; exit 1; }; \
	printf '%s\n' "$$rplan" | grep -q -- "-o $(TEST_NVFP4_DOT)" || { echo "FAIL: a configuration switch does not relink $(TEST_NVFP4_DOT), a root test binary (R6.161.7)"; exit 1; }; \
	if [ -z "$(CONFIG_SWITCH)" ]; then \
	  $(MAKE) -n --no-print-directory $(TEST_NVFP4_DOT) | grep -q -- "> $(CONFIG_STAMP)" && { echo "FAIL: $(CONFIG_STAMP) is rewritten with no configuration switch (R6.161.7)"; exit 1; }; \
	else \
	  echo "note: $(CONFIG_STAMP) names another configuration than this run's, so the no-switch case is not checked here"; \
	fi; \
	echo "makefile ok (no discarded recipes; T3 switch reaches the engine; a configuration switch relinks the root test binaries)"


.PHONY: template-conformance template-conformance-refresh template-conformance-baseline template-conformance-harmony-oracle
# The pytest cases that skip without a CUDA device, which hosted CI never has,
# for a CUDA host: a case still skipped there for want of CUDA fails the
# target. scripts/cuda-gate.sh runs it as a step. (Until it did, a failing
# split-order test went three weeks without a run.)
CUDA_GATED_TESTS = tests/test_apertus.py tests/test_gpu_declines.py tests/test_attn_wide_repeat.py \
                   tests/test_moe_hot.py tests/test_gpu_split_order.py tests/test_hybrid_admission.py \
                   tests/test_moe.py tests/test_ornith_cpu.py tests/test_train.py \
                   tests/test_train_teacher.py tests/test_bench_json.py tests/test_clef.py \
                   tests/test_remove_sublayer.py tests/test_lora_qwen35.py \
                   tests/test_transcript.py tests/test_spec_gpu.py \
                   tests/test_server_sessions.py tests/test_draft_k_defaults.py \
                   tests/test_draft_defaults.py tests/test_tc_spark_promotion.py tests/test_tc_clef_promotion.py tests/test_tc_olmo2_promotion.py tests/test_tc_route_label.py tests/test_verify_tc_compat.py tests/test_cuda_plan_runs.py tests/test_cuda_fit_hybrid.py tests/test_cuda_fit_ring.py tests/test_cuda_fit_full_offload.py tests/test_cuda_rec_slots.py tests/test_attn_dec_repeat.py tests/test_qwen35_kv_rows.py \
                   tests/test_phi3_rope.py tests/test_moe_limb_default.py tests/test_recurrent_device_contexts.py \
                   tests/test_ple_fork_history.py tests/test_recurrent_prefix_pick.py \
                   tests/test_slot_device_state.py tests/test_batch_truth.py
# test_slot_device_state.py refuses one --parallel slot's device instance
# (RUNNER_TEST_GPU_INSTANCE_OOM) and holds that the start ends, in time, and
# answers nothing (R3.82.6); the stub backend cannot refuse an instance, so
# every case needs a CUDA device and must not skip here.
# test_batch_truth.py verifies truthful decode-microbatch banners, decline reasons
# and honest batch vs solo-fallback counters across eligible and declined fixtures
# (R3.82.1): its 9 GPU cases (the dense engage, 7 declines, the backend-specific
# engage) must run on a CUDA host without skipping.
# test_recurrent_prefix_pick.py's CUDA cases fork a recurrent model's named
# context and automatic tier on the device (R4.48.22.4); they must not skip here.
# test_ple_fork_history.py's CUDA case forks qwen4exp's automatic prefix tier
# on the device after a longer prompt (R4.48.22.1); it must not skip here.
# test_moe_limb_default.py holds moe-limb's selection as the default for
# gemma-4's Q4_0 experts (R3.83): every case needs a CUDA device.
# test_recurrent_device_contexts.py pins, forks and imports a recurrent
# model's named context on CUDA and on the Metal backend (R4.48.22,
# R4.48.22.2): its device cases need a CUDA or Metal device and must not
# skip here; its CPU case of the messages pin runs everywhere.
# test_phi3_rope.py serves a phi3 LongRoPE sequence across its original
# context on the device (R4.40.2); its GPU case must not skip on a CUDA host.
# test_qwen35_kv_rows.py holds every partial CUDA split of the hybrid fixtures
# (R3.54): until it ran here, no gate but two make targets split a hybrid.
# test_attn_dec_repeat.py holds k_attn_dec_mla's rescale: only its long case
# (over 1,000 positions, several tiles a slice) sees it, which the 512-token
# gpu-identity cannot (R3.31).
# test_draft_defaults.py takes its CUDA branch there (a hinted request takes
# the lookup by default, the next one decodes plain); it skips nothing.
# The gate builds every fixture its tests open from the tree root by name (CUDA_GATED_FIXTURES; the others
# build theirs in a temporary directory), so what it runs does not depend on what an earlier target left in
# the tree: test_spec_gpu.py, test_draft_k_defaults.py and test_draft_defaults.py read test.gguf (on a fresh
# tree the three spec cases failed), and test_train.py reads test.gguf, test-q8.gguf and test-bf16.gguf. Four
# test_train.py cases skipped as "not generated" on a fresh tree, and the lane let them pass (R6.161.12): a
# skip for a fixture "not generated" now fails the lane like a skip for want of the device.
# tests/test_ci_contracts.py holds both.
CUDA_GATED_FIXTURES = test.gguf test-q8.gguf test-bf16.gguf
test-cuda-gated: runner $(CUDA_GATED_FIXTURES)
	@mkdir -p .build/ci
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/cuda-gated.xml $(CUDA_GATED_TESTS)
	$(PYTHON) scripts/check-junit.py --no-skips-matching '(?i)cuda|device|gpu|not generated' \
	    --allow-skip 'CUDA runtime is available' .build/ci/cuda-gated.xml

# R6.144 (b): the Inkling 2 pytest files that run only on a CUDA host (each skips itself without a device, so CPU CI
# never runs them), as one gate step: device failures and their answers, the kept KV and its rings, the ladder, the
# resident prompt, the IQ4_NL alignment. A skip for want of the device fails the step (scripts/cuda-gate.sh's
# ink2-pytest step); about 50 s on a 16 GB card.
INK2_CUDA_PYTEST = tests/test_inkling2_device_fail.py tests/test_inkling2_iq4nl_align.py tests/test_inkling2_kept.py \
                   tests/test_inkling2_kv.py tests/test_inkling2_ladder.py tests/test_inkling2_lora_metal.py \
                   tests/test_inkling2_prompt_dev.py
test-cuda-ink2-pytest: runner
	@mkdir -p .build/ci
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/ink2-pytest.xml $(INK2_CUDA_PYTEST)
	$(PYTHON) scripts/check-junit.py --no-skips-matching '(?i)cuda|device|gpu|not generated' .build/ci/ink2-pytest.xml

# R4.48.64.20: Inkling 2 Mini's decode attention by K/V head against the pair it replaced (TEST-ONLY
# RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE=1): the CLI's rows byte for byte on the tiny inkling2_loop file, float32 and
# q8 rings, the resident step and the per-op route. No skip for want of the device (scripts/cuda-gate.sh's
# ink2-decode-core step).
test-cuda-ink2-decode-core: runner
	@mkdir -p .build/ci
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/ink2-decode-core.xml tests/test_inkling2_decode_core.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching '(?i)cuda|device|gpu|not generated' .build/ci/ink2-decode-core.xml

# R4.48.64.21: Inkling 2 Mini's prompt attention in two passes against the pair it replaced (TEST-ONLY
# RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE=1): the CLI's rows byte for byte on the tiny inkling2_loop file written at
# that attention shape (head_dim 128, 3 heads a K/V head), float32 and q8 rings, chunks of 8 and 64. No skip for want
# of the device (scripts/cuda-gate.sh's ink2-prompt-core step).
test-cuda-ink2-prompt-core: runner
	@mkdir -p .build/ci
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/ink2-prompt-core.xml tests/test_inkling2_prompt_core.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching '(?i)cuda|device|gpu|not generated' .build/ci/ink2-prompt-core.xml

# The grouped attention products preserve the solo launches' rows and reduce their count.
test-cuda-ink2-dense-group: runner
	@mkdir -p .build/ci
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/ink2-dense-group.xml tests/test_inkling2_dense_group.py
	$(PYTHON) scripts/check-junit.py --no-skips-matching '(?i)cuda|device|gpu|not generated' .build/ci/ink2-dense-group.xml

# The tests anchored outside this repository (R6.68.11): torch's float32
# forward and autograd, transformers' activations, Hugging Face tokenizers,
# an independent Ed25519, sigstore's model signing, and one real model file.
# Each of them skips where its package or the file is missing, so `make test`
# passes without ever running them; this target provides the file, requires
# the packages and allows no skip but the one macOS-only refusal.
ANCHOR_TESTS = tests/test_afmoe_autograd.py tests/test_gptoss_autograd.py tests/test_gold_logits.py tests/test_act_trace.py tests/test_deepseek2_autograd.py tests/test_deltanet_autograd.py tests/test_flint_autograd.py tests/test_gemma4_autograd.py tests/test_k2_horizon_autograd.py tests/test_lfm2_autograd.py tests/test_mamba2_autograd.py tests/test_mellum_autograd.py \
               tests/test_muse_autograd.py tests/test_muse_glimmer_reference.py tests/test_olmo2_autograd.py tests/test_phi3_autograd.py tests/test_qwen3_autograd.py tests/test_spark_autograd.py tests/test_stablelm_autograd.py tests/test_kld_compare.py tests/test_draft_lookup.py \
               tests/test_difftok.py tests/test_receipts.py tests/test_sign_model.py \
               tests/test_oms.py
test-anchors: runner test.gguf $(TEST_LORA_GRAD) $(DIFFTOK)
	@$(PYTHON) -c "import pytest, torch, transformers, accelerate, tokenizers, cryptography, model_signing" || { \
		echo "error: make test-anchors needs pytest, torch, transformers, accelerate, tokenizers, cryptography and model-signing for $(PYTHON)"; exit 1; }
	sh download-model.sh
	@mkdir -p .build/ci
	$(PYTHON) -m pytest -q -rs --junitxml=.build/ci/anchors.xml $(ANCHOR_TESTS)
	$(PYTHON) scripts/check-junit.py --no-skips-matching '.' \
	    --allow-skip 'this OS refuses a deliberate self-connect' .build/ci/anchors.xml

.PHONY: test-anchors
.PHONY: test-gpu-stub test-tpool-spin test-cuda-nvfp4 test-cuda-hybrids test-cuda-olmo2 test-cuda-qknorm-full test-cuda-qwen4 test-cuda-kv-lazy test-cuda-kv-lazy-asan test-cuda-head-epilogue test-cuda-vmm test-cuda-qwen4exp test-cuda-qwen35moe test-ts-client test-cuda-gated test-cuda-batch-identity test-cuda-spec-identity test-cuda-longrope test-cuda-batch-columns test-cuda-batch-q35
.PHONY: test-gates test-gates-core test-gates-batch test-python
.PHONY: test-deepseek2 test-metal-kv-fp4 test-metal-olmo2 FORCE makefile-noop test-python-deps test-makefile-sane test-cuda-iquants test-tc-overflow fixture-scale-note clean debug ptx test test-bare-invocation test-help-interface test-shader-embed test-metal-shader-gate test-apertus test-moe test-prune-experts test-metal-fallback test-metal-prefill test-metal-kquant test-metal-decode-only test-metal-split test-metal-bind-failure test-metal-kv-q8 test-metal-moe test-metal-gptoss-moe test-metal-gemma4-moe test-metal-gemma4-hetero test-metal-bigmodel test-metal-bigmodel-multibuf test-metal-moe-mm test-metal-fuse test-metal-gelu-overflow test-metal-eseries test-metal-gemma4-identity test-metal-swa smoke release-check test-truncation fuzz fuzz-build fuzz-run test-shared-asan test-shared-noid test-split-guard test-swap-race

# The TypeScript client (R10.7): type-checked with the pinned compiler and run
# against a live runner on the CI fixture. Needs Node 18+ and npm (the pinned
# typescript is fetched by `npm ci`), so it is its own target and a CI step in
# the consumer-compatibility job rather than part of `make test`.
test-ts-client: $(RUNNER_EXE)
	cd clients/typescript && npm ci --ignore-scripts && npx tsc -p tsconfig.json && \
	  node --test test/client.test.mjs

# Soak harness for the startup/SIGTERM race (test_signal_during_startup). Not
# in `make test` — it is a diagnostic soak (thousands of spawns), run on demand
# or as a CI soak job. Exits 1 on a survivor, retaining its startup output.
.PHONY: repro-startup-signal
repro-startup-signal: runner test.gguf
	$(PYTHON) scripts/repro-startup-signal.py --iterations 6000 --concurrency 12 --load

# CI-only race lanes: CPU stub avoids driver-owned threads and allocations.
TSAN_FLAGS = -O1 -g -fsanitize=thread -fno-omit-frame-pointer -fno-fast-math -std=gnu11 -Wall -I src
test-pool-race:
	$(CC) $(TSAN_FLAGS) tests/test_thread_default.c src/compat.c src/quants.c -o test-pool-race-bin $(LDFLAGS)
	TSAN_OPTIONS=halt_on_error=1 ./test-pool-race-bin
	$(CC) $(TSAN_FLAGS) tests/test_tpool_spin.c src/compat.c src/quants.c -o test-tpool-spin-tsan-bin $(LDFLAGS)
	TSAN_OPTIONS=halt_on_error=1 ./test-tpool-spin-tsan-bin

# R4.48.6: the Inkling 2 Mini engine's process-wide pool under two slots with different counts
test-inkling2-threads-tsan: $(PMATH_TSAN_OBJ)
	$(CC) $(TSAN_FLAGS) -ffp-contract=off tests/test_inkling2_threads.c src/model.c $(INKLING2_SRC) src/qsa_score.c src/gguf.c \
	    src/compat.c src/quants.c $(PMATH_TSAN_OBJ) src/vramreg.c src/gpu_none.c -o test-inkling2-threads-tsan-bin $(LDFLAGS)
	TSAN_OPTIONS=halt_on_error=1 ./test-inkling2-threads-tsan-bin $(INKLING2_TINY)

test-server-race-tsan: $(PMATH_TSAN_OBJ) test.gguf
	$(CC) $(TSAN_FLAGS) $(filter-out $(GPU_SRC),$(TEST_SWAP_RACE_SRC)) $(PMATH_TSAN_OBJ) src/gpu_none.c -o test-server-race-tsan-bin $(LDFLAGS)
	TSAN_OPTIONS=halt_on_error=1 ./test-server-race-tsan-bin test.gguf
	@# the cancel ticket and the waiter count under TSan (R6.68.8, R6.68.9)
	$(CC) $(TSAN_FLAGS) -DRUNNER_TEST_CANCEL_WAIT tests/test_cancel_race.c \
	    $(filter-out tests/test_swap_race.c $(GPU_SRC),$(TEST_SWAP_RACE_SRC)) $(PMATH_TSAN_OBJ) src/gpu_none.c \
	    -o test-cancel-race-tsan-bin $(LDFLAGS)
	TSAN_OPTIONS=halt_on_error=1 ./test-cancel-race-tsan-bin test.gguf 18117
	TSAN_OPTIONS=halt_on_error=1 ./test-cancel-race-tsan-bin test.gguf 18118 stop

# /v1/decide and /v1/rerank number their answers from counters every slot
# shares; slots answer on their own threads. TSan halting on an unguarded
# increment is the gate (tests/test_decide_race.c). CI runs it beside the two
# above; MinGW has no TSan.
test-decide-race: $(PMATH_TSAN_OBJ) test.gguf
	$(CC) $(TSAN_FLAGS) tests/test_decide_race.c $(filter-out tests/test_swap_race.c $(GPU_SRC),$(TEST_SWAP_RACE_SRC)) $(PMATH_TSAN_OBJ) src/gpu_none.c -o test-decide-race-bin $(LDFLAGS)
	TSAN_OPTIONS=halt_on_error=1 ./test-decide-race-bin test.gguf
# The same with the build's GPU backend under the four engines (Metal on a
# Mac, CUDA where the build has it), so the backend's own first-use state is
# raced too: kernel-selection flags, dispatch counters, once-only notices,
# the driver load. Needs the device, so CI's hosted runners cannot run it.
# MinGW has no TSan: there it builds plain and is the functional half only
# (four engines on the GPU at once, every answer and every id distinct).
ifeq ($(BUILD_OS),Windows)
DECIDE_RACE_GPU_FLAGS = -O1 -g -std=gnu11 -Wall -I src
DECIDE_RACE_GPU_RUN   =
DECIDE_RACE_GPU_PMATH = $(PMATH_OBJ)
else
DECIDE_RACE_GPU_FLAGS = $(TSAN_FLAGS)
DECIDE_RACE_GPU_RUN   = TSAN_OPTIONS=halt_on_error=1
DECIDE_RACE_GPU_PMATH = $(PMATH_TSAN_OBJ)
endif
test-decide-race-gpu: $(DECIDE_RACE_GPU_PMATH) test.gguf
	$(CC) $(DECIDE_RACE_GPU_FLAGS) $(GPU_BACKEND_DEF) tests/test_decide_race.c $(filter-out tests/test_swap_race.c,$(TEST_SWAP_RACE_SRC)) $(DECIDE_RACE_GPU_PMATH) -o test-decide-race-gpu-bin $(LDFLAGS)
	$(DECIDE_RACE_GPU_RUN) ./test-decide-race-gpu-bin test.gguf gpu

.PHONY: test-pool-race test-inkling2-threads-tsan test-server-race-tsan test-decide-race test-decide-race-gpu

# the sources it links, as fuzz-% has them: a replay binary older than a
# changed src/*.c replayed the old code
fuzz-replay-%: tests/fuzz/fuzz_%.c tests/fuzz/replay.c tests/fuzz/fuzz_files.h $(PMATH_FUZZ_REPLAY_OBJ) $(wildcard src/*.c) $(HDR)
	$(FUZZ_CLANG) $(filter-out $(FUZZ_INSTRUMENTATION),$(FUZZ_FLAGS)) -fsanitize=address,undefined tests/fuzz/replay.c tests/fuzz/fuzz_$*.c $(FUZZ_SRC_$*) $(PMATH_FUZZ_REPLAY_OBJ) -o $@ -lm -lpthread


# R4.48: the Inkling2Loop fixture harness (tests/test_inkling2_fixture.c). It checks the structure and every piece of
# src/inkling2.c against the reference fixture from the record store (weights, dumps, inputs, the float64 truth,
# the engagement table), given as INKLING2_FIXTURE=<dir>; without it the target says so and does nothing. Built strict
# (-fno-fast-math -ffp-contract=off): inkling2.c's claim is a serial, uncontracted order. Not part of `make test` until
# the fixture ships with the repository.
TEST_INKLING2 = test-inkling2-fixture-bin
$(TEST_INKLING2): tests/test_inkling2_fixture.c src/inkling2_ecache.c src/inkling2_ecache.h src/inkling2.c src/inkling2.h src/json.c $(QUANTS_OBJ) $(PMATH_OBJ) $(HDR)
	$(CC) $(CFLAGS) -fno-fast-math -ffp-contract=off -I src -I tests tests/test_inkling2_fixture.c src/inkling2_ecache.c src/inkling2.c src/json.c $(QUANTS_OBJ) $(PMATH_OBJ) -o $@ $(LDFLAGS)
.PHONY: test-inkling2-fixture
test-inkling2-fixture: $(TEST_INKLING2)
	@if [ -z "$(INKLING2_FIXTURE)" ]; then echo "test-inkling2-fixture: no fixture (set INKLING2_FIXTURE=<dir>)"; \
	else ./$(TEST_INKLING2) $(INKLING2_FIXTURE); fi
# R4.48: the test-side weight provider for the real Inkling-2-Mini checkpoint (tests/inkling2_provider.c: the
# reference loader's name map from tests/inkling2_provider_map.py, decode on lookup) and its identity test against
# the reference loader (tests/test_inkling2_provider.c + tests/inkling2_provider_ref.py). Built strict, as inkling2.c.
TEST_INKLING2_PROVIDER = test-inkling2-provider-bin
$(TEST_INKLING2_PROVIDER): tests/test_inkling2_provider.c tests/inkling2_provider.c tests/inkling2_provider.h src/inkling2_ecache.c src/inkling2_ecache.h src/inkling2.h src/json.c $(HDR)
	$(CC) $(CFLAGS) -fno-fast-math -ffp-contract=off -I src -I tests tests/test_inkling2_provider.c tests/inkling2_provider.c src/inkling2_ecache.c src/json.c -o $@ $(LDFLAGS)
# R4.48.6: the inkling2_loop GGUF as the engine's weight source (src/inkling2_gguf.c) against the test-side provider on
# the publisher's safetensors, every tensor and every expert bit for bit, with three controls that must fail
# (tests/test_inkling2_gguf.c); and the read harness (tests/inkling2_read.c: ids in, full logits rows out, from either
# source). Both need the real files, so neither is part of `make test`:
#   make test-inkling2-gguf INKLING2_GGUF=<file.gguf> INKLING2_CKPT=<model.safetensors> INKLING2_MAP=<map> INKLING2_SHAPES=<shapes>
INKLING2_GGUF_SRC = src/inkling2_gguf.c src/gguf.c src/compat.c src/quants.c tests/inkling2_provider.c src/inkling2.c src/json.c
TEST_INKLING2_GGUF = test-inkling2-gguf-bin
$(TEST_INKLING2_GGUF): tests/test_inkling2_gguf.c src/inkling2_gguf.h $(INKLING2_GGUF_SRC) $(PMATH_OBJ) tests/inkling2_provider.h src/inkling2.h $(HDR)
	$(CC) $(CFLAGS) -fno-fast-math -ffp-contract=off -I src -I tests tests/test_inkling2_gguf.c $(INKLING2_GGUF_SRC) $(PMATH_OBJ) -o $@ $(LDFLAGS)
INKLING2_READ = inkling2-read-bin
$(INKLING2_READ): tests/inkling2_read.c src/inkling2_gguf.h $(INKLING2_GGUF_SRC) $(PMATH_OBJ) src/inkling2_ecache.c src/inkling2_ecache.h tests/inkling2_provider.h src/inkling2.h $(HDR)
	$(CC) $(CFLAGS) -fno-fast-math -ffp-contract=off -I src -I tests tests/inkling2_read.c $(INKLING2_GGUF_SRC) src/inkling2_ecache.c $(PMATH_OBJ) -o $@ $(LDFLAGS)
# R4.48.17: the read harness under ASan and UBSan in its prefill mode with a prefill wider than its chunk (8 against
# 4) on the committed tiny inkling2_loop file: its logits buffer must hold the widest call. CI runs it in the
# sanitized conformance job.
test-inkling2-read-san: $(PMATH_ASAN_OBJ) tests/inkling2_read.c $(INKLING2_GGUF_SRC) src/inkling2_ecache.c tests/fuzz/corpus/inkling_open/tiny-valid.gguf $(HDR)
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer \
	    -fno-fast-math -ffp-contract=off -std=gnu11 -Wall -I src -I tests tests/inkling2_read.c $(INKLING2_GGUF_SRC) \
	    src/inkling2_ecache.c $(PMATH_ASAN_OBJ) -o test-inkling2-read-san -lm -lpthread -ldl
	printf '1 5 9 2 7 3 8 4 6 10 11 13\n' > test-inkling2-read-san.ids
	INK2_READ_PREFILL=8 INK2_READ_CHUNK=4 ./test-inkling2-read-san gguf tests/fuzz/corpus/inkling_open/tiny-valid.gguf \
	    test-inkling2-read-san.ids test-inkling2-read-san.out 12
.PHONY: test-inkling2-gguf
test-inkling2-gguf: $(TEST_INKLING2_GGUF)
	@if [ -z "$(INKLING2_GGUF)" ]; then echo "test-inkling2-gguf: no files (set INKLING2_GGUF, INKLING2_CKPT, INKLING2_MAP, INKLING2_SHAPES)"; \
	else ./$(TEST_INKLING2_GGUF) $(INKLING2_GGUF) $(INKLING2_CKPT) $(INKLING2_MAP) $(INKLING2_SHAPES); fi

# R6.161.7: the binaries built in the repository root by a compile-and-link rule
# (`$(CC) ... -o $@`), each relinked when the build configuration changes (see
# CONFIG_STAMP beside BUILD_ID). tests/test_ci_contracts.py holds this list to
# every such rule in the file, so a new one cannot be left out; a name that
# expands into the object directory is keyed by configuration already and is
# dropped. Root binaries a rule links under another name than its target
# (test-sample-nan's four, test-pe-buildid, runner-gpu-stub) are rebuilt on every
# run of that target, and the runner is copied from its object directory on
# every run (`runner: ... FORCE`), so neither can go stale.
ROOT_TEST_BINS = $(RUNNER_NO_MANIFEST) runner-no-write-timeout runner-sigpipe-default runner-turn-guard \
    $(TEST_JSON_SCHEMA) $(TEST_SVAL_WALK) $(TEST_JSRE) $(TEST_TOKENIZER) $(TEST_TOK_MERGE) $(TEST_GGUF_SPLIT) \
    $(DIFFTOK) $(TEST_TEMPLATE) $(TEST_PROMPT_MARKS) $(TEST_TOOLS) $(TEST_SAMPLER) $(TEST_SAMPLE_ORDER) \
    $(TEST_JSON_OOM) $(TEST_MICRO_SCHED) $(TEST_TOKENIZER_OOM) $(TEST_TOK_CLASSES) $(TEST_TEMPLATE_OOM) \
    $(TEST_ATEM_OOM) $(TEST_TEMPLATE_FAMILIES) $(TEST_SCHEMA_OOM) $(TEST_SHARED) $(TEST_MLOCK) \
    $(TEST_WILLNEED) $(TEST_POPULATE) $(TEST_FILE_ID) $(TEST_SPAWN_EINTR) $(TEST_SPLIT_GUARD) $(TEST_BATCH) \
    $(TEST_BIND) $(TEST_HOST_HEADER) $(TEST_SEND_ERROR) $(TEST_PREFIX) $(TEST_PENALTY_WINDOW) \
    $(TEST_ROPE_YARN) $(TEST_ATTN_SCALE) $(TEST_DOT_ROUTE) $(TEST_RECURRENT) $(TEST_LONGROPE) \
    $(TEST_PREFILL_BATCH) $(TEST_CUDA_LONGROPE) $(TEST_CUDA_BATCH_COLS) $(TEST_CUDA_BATCH_Q35) \
    $(TEST_REQUEST_STOP) $(TEST_GRAMMAR_FF) $(TEST_CHOICE_MASS) $(TEST_LOOKUP_DRAFT) $(TEST_VRAMREG) \
    $(TEST_UPLOAD_REPORT) $(TEST_KV_TOL) $(TEST_PREFILL_BITS) $(TEST_KV_FP4) $(TEST_CUDA_KVFP4) \
    $(TEST_CUDA_QKNORM_FULL) $(TEST_CUDA_MOE_TWIN_IQ) $(TEST_CUDA_QSA) $(TEST_CUDA_KV_LAZY) $(TEST_CUDA_HEAD_EPILOGUE) $(TEST_CUDA_VMM) $(TEST_IQ_DECODE) $(TEST_KQ_STAGE) \
    $(TEST_QUANT_KAT) $(TEST_NVFP4_SEGT) $(TEST_QUANTS_SIMD) $(TEST_CANON_KERNELS) $(TEST_METAL_ADMISSION) \
    $(TEST_UTF8_CONSOLE) $(TEST_TC_TOL) $(TEST_QSA_SCORE) $(TEST_LORA_GRAD) $(TEST_INKLING2_GRAD) \
    $(TEST_FULL_GRAD) $(TEST_DPO_GRAD) $(TEST_KD_GRAD) $(TEST_HEAD_POOL) $(TEST_MVT) $(TEST_TRAIN_GPU) \
    $(TEST_MVCANON) $(TEST_MV_TOL) $(TEST_ATTN_TOL) $(TEST_CUDA_TEARDOWN) $(TEST_CUDA_MOE_LIMB) \
    $(TEST_GPU_ID) $(TEST_MOE_MM_AB) $(TEST_BATCH_ID) $(TEST_SPEC_ID) $(TEST_QWEN4_SPEED) $(TEST_ATTN_SPLIT) $(TEST_MOE_TOL) \
    $(TEST_MOE_ROUTER) $(TEST_PAGING_WARN) $(TEST_AUTOFIT) test-qwen4-ple $(TEST_QWEN4_TRAIN_GRAD) $(TEST_RESP_SM) $(TEST_STOP_CONSTRAINT) \
    $(TEST_BUDGET) $(TEST_ATTRIB) $(TEST_MSG_OOM) $(TEST_SESSION_DF) $(TMPL_CONF_RENDER) $(TEST_RESTART) \
    $(TEST_RESIDENCY) $(TEST_CAPACITY) $(TEST_SCHED_TURN) $(TEST_STREAM_OUT) $(TEST_PFX_PERSIST) \
    $(TEST_KVSNAP_REPLACE) $(TEST_PARTIAL_FDOPEN) $(TEST_QUANTIZE) $(TEST_QUANTIZE_OOM) $(TEST_LINEAGE_OOM) \
    $(TEST_DERIVE_OOM) $(TEST_VRAM_ROLLBACK) $(TEST_GGUF_GETTERS) $(TEST_PARSE) $(TEST_HFHUB) \
    $(TEST_ENVELOPE) $(TEST_TRAIN_RECORD) $(TEST_SHA256) $(TEST_ED25519) $(TEST_FPCLASS) $(TEST_ACT) \
    $(TEST_PMATH) $(TEST_PMATH_EXPF) $(TEST_PMATH_EXPF_DEFAULT) $(TEST_PMATH_GATE) $(TEST_PMATH_CALLERS_D) \
    $(TEST_PMATH_CALLERS_P) $(TEST_PMATH_SOFTMAX) $(BENCH_PMATH_LOOPS) $(TEST_MLDSA) $(TEST_WATERMARK) \
    $(TEST_ECDSA) $(TEST_THREAD_DEFAULT) $(TEST_TPOOL_SPIN) $(TEST_SLOW_NOTE) $(TEST_INKLING2_THREADS) $(TEST_INKLING2_FAST) \
    $(TEST_INKLING2_REQUANT) $(TEST_INKLING2_KVQ8) $(TEST_INKLING2_VERIFY) $(TEST_INKLING2_VMATH) $(TEST_NVFP4_DOT) $(TEST_URING_ECACHE) $(TEST_RANS) \
    $(TEST_INK2_POOL_BENCH_BIN) $(TEST_INKLING2_CUDA) $(BENCH_INKLING2_CUDA_CORE) $(TEST_MODEL_LOAD_FAILURE) \
    $(TEST_MODEL_LOAD_OOM) $(TEST_MV_SCRATCH) $(TEST_MOE_HOST_BRIDGE) $(TEST_LORA_CHAINS) $(TEST_MVT_CHAINS) \
    $(TEST_DN_RECURRENCE) $(TEST_ATTN_BW) $(TEST_METAL_SHADERS) $(TEST_METAL_ACT) $(TEST_METAL_KVFP4) $(TEST_METAL_KQUANTS) $(TEST_METAL_SOFTF64) $(TEST_METAL_DN_SUBNORMAL) \
    $(TEST_METAL_OWNERSHIP) $(TEST_INKLING2) $(TEST_INKLING2_PROVIDER) $(TEST_INKLING2_GGUF) $(INKLING2_READ) $(TEST_NEMOCHONK_M1) $(TEST_NEMOCHONK_M2) $(TEST_NEMOCHONK_M3) $(TEST_NEMOCHONK_M4) $(TEST_NEMOCHONK_M5) $(TEST_KIMI) $(TEST_NC_METAL_SPANS) $(TEST_VISION_ENCODERS) $(TEST_VISION_LORA_GRAD) $(TEST_VISION_METAL) $(TEST_VISION_LORA_METAL) $(TEST_NC_METAL_MIXED)
# The wait: make compares whole seconds, so a root binary of the old
# configuration linked in the second the stamp is written (and not rebuilt by
# the run that switched) would be as new as the stamp and called up to date in
# the next run of the new configuration. Written a second later, the stamp is
# strictly newer than everything linked before the switch; a switch costs that
# second.
$(CONFIG_STAMP): $(CONFIG_SWITCH)
	@mkdir -p .build && sleep 1 && printf '%s\n' "$(BUILD_ID)" > $@
$(foreach b,$(ROOT_TEST_BINS),$(if $(findstring /,$(b)),,$(b))): $(CONFIG_STAMP) $(CONFIG_SWITCH)
