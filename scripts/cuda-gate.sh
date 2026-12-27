#!/bin/bash
# The scheduled CUDA gate (R6.9): the device checks hosted CI cannot run, as
# one script a CUDA host runs from a fresh build of main.
#
#   scripts/cuda-gate.sh BUILD_DIR [OUT_DIR]
#
# BUILD_DIR is a checkout whose `runner` is already built with CUDA. Exit 0
# when every step passed, 1 when a step failed, 2 when the gate could not run
# (no CUDA device, no model, no python): a gate that cannot run is not a pass.
#
# Steps, each with its own log under OUT_DIR/cuda-gate-<stamp>/:
#   caps         --caps reports a CUDA device
#   tc-overflow  make test-tc-overflow (fp16 range of the tensor-core operands)
#   iquants      make test-cuda-iquants (device codebook decoders vs the CPU)
#   cuda-gated   make test-cuda-gated (the pytest cases that skip without CUDA,
#                none of them allowed to skip here for want of it)
#   kv-fp4       make test-cuda-kv-fp4 (the device fp4 KV store vs the CPU codec)
#   kv-f32       make test-cuda-kv-f32 (--kv f32 on the device: the store, the f32
#                cache against the CPU's on each sized route, the microbatch; R6.33)
#   nvfp4        make test-cuda-nvfp4 (NVFP4 kernels and their scale companion)
#   qwen4exp     make test-cuda-qwen4exp (the family's placements, the shared
#                split GGUF, the MTP head, the BF16 split-K decode route)
#   qwen35moe    make test-cuda-qwen35moe (the qwen35moe toy and the gated
#                shared expert, free and pinned routing; the placements)
#   q3k          make test-cuda-q3k (the Q3_K decode GEMV on a Q3_K fixture)
#   tc-kq        make test-cuda-tc-kq (the tensor-core prefill of Q5_K, Q3_K,
#                Q2_K, Q4_1, Q5_0 and Q5_1, teacher-forced tolerance)
#   moe-legacy   make test-cuda-moe-legacy (MoE experts in Q5_0, Q4_1 and
#                Q5_1 on the fused device routing, against the eager path)
#   varff        make test-cuda-varff (per-layer FFN widths, the gemma-4 E2B shape)
#   moe-twin     make test-cuda-moe-twin (by-expert MoE prefill == the fused path)
#   keepn        make test-cuda-keepn (pruned MoE: per-layer expert counts)
#   i8           make test-cuda-i8 (the int8 tensor-core prefill, RUNNER_CUDA_I8)
#   moe-replay   make test-cuda-moe-replay (expert trace and replay on the device routers)
#   batch-id     make test-cuda-batch-identity (the decode microbatch == sequential
#                decode, byte for byte, on the F32, Q8_0 and BF16 fixtures)
#   hybrids      make test-cuda-hybrids (the Mamba-2, Nemotron-H and Qwen3.5
#                hybrids on CUDA against the CPU, R3.25)
#   olmo2        make test-cuda-olmo2 (OLMo 2 and OLMo 3 on CUDA against the CPU:
#                post-norm-only blocks, the full-width QK norm, R4.50.5)
#   qknorm-full  make test-cuda-qknorm-full (k_qknorm_full staged form vs shipped
#                k_qknorm, bit for bit across block sizes and edge rows, R18.12.8)
#   qwen4        make test-cuda-qwen4 (Qwen4's indexer kernels k_qsa_score and
#                k_qsa_select vs the strict CPU function, bit for bit, on
#                generated rows and the toy's own trace, R22.11 PR 3c)
#   kv-lazy      make test-cuda-kv-lazy (deferred CUDA prefill KV copy-back,
#                per-slot dirty span, sync failure, scope guards, R18.12.2; and
#                the speculative walk's reference after a deferred prefill,
#                test-spec-identity's lazy case, R18.12.2.1)
#   kv-lazy-asan make test-cuda-kv-lazy-asan (ASan+UBSan poisoned host KV rows
#                with shadow-poisoning assertions on CUDA, R18.12.2)
#   head-epilogue make test-cuda-head-epilogue (non-mutating CUDA head Argmax /
#                Bitonic Top-64 PTX edge cases and lazy full-row host fallback)
#   vmm          make test-cuda-vmm (opt-in dynamic CUDA VMM physical-page pool,
#                VA invariance, single-owner invariants, and fault rollback)
#   attn-wide    make test-cuda-attn-wide (the wide-head tensor-core prefill
#                attention against the CPU at head_dim 256 and 512, R3.6.3.1)
#   spec-id      make test-cuda-spec-identity (a speculative verify round's rows
#                == solo decode steps, byte for byte, dense, MoE and hybrid)
#   longrope     make test-cuda-longrope (phi3 LongRoPE: the factor set follows
#                the sequence on the device, byte for byte, R4.40.2)
#   batch-cols   make test-cuda-batch-columns (a microbatch column's place moves
#                no bits: one-set batches in reversed order, R4.40.3)
#   batch-q35    make test-cuda-batch-q35 (qwen35 in the microbatch: each
#                sequence's logits and recurrent state are its solo bits, R3.82)
#   moe-limb     make test-cuda-moe-limb-fixture (gemma-4's Q4_0 experts through the
#                moe-limb route, the default since R3.83: the prefill is the decode's
#                bits at every width, on the int8 tile and on its no-compute_80
#                fallback, R3.81; held off by RUNNER_MOE_LIMB=0 and by the reference
#                route, the load takes today's route and its bits)
#   ink2-decode-core  make test-cuda-ink2-decode-core (Inkling 2 Mini's decode
#                attention by K/V head == the pair it replaced, TEST-ONLY
#                RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE=1: the CLI's rows byte for
#                byte on the tiny inkling2_loop file, R4.48.64.20)
#   ink2-prompt-core  make test-cuda-ink2-prompt-core (Inkling 2 Mini's prompt
#                attention in two passes == the pair it replaced, TEST-ONLY
#                RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE=1: the CLI's rows byte for
#                byte on the tiny inkling2_loop file at that shape, R4.48.64.21)
#   ink2-pytest  make test-cuda-ink2-pytest (the Inkling 2 pytest files that run only
#                on a CUDA host: device failures and their answers, the kept KV, the
#                ladder, the resident prompt, the IQ4_NL alignment; no device skip
#                allowed, R6.144)
#   ink2-dense-group  make test-cuda-ink2-dense-group (counted grouped and solo row bytes)
#   cpu-cuda     scripts/cpu_cuda_check.py on one small model (byte identity)
#   binary-unchanged  the runner's sha256 after every step equals the one before
# Every make target the steps name is in DEVICE_STEPS below, and every
# test-cuda-* target in the Makefile has to be there (tests/test_ci_contracts.py):
# a device target no step runs is a gate nothing runs. A step whose log says
# it skipped itself for want of a device or driver fails, since it did not run.
# and a summary cuda-gate-<stamp>.json plus, on a pass, the device-evidence
# row written by scripts/device-evidence.py into a COPY of the ledger, so the
# checkout is never modified. A person or a pull request carries the row into
# docs/device-evidence.json.
#
# Everything a box differs in is an environment variable:
#   GATE_CLASS       device-evidence class id (default by uname)
#   GATE_PYTHON      python with pytest (default python3)
#   GATE_MODEL       GGUF for the cpu-cuda step
#   GATE_MAKE_ARGS   extra make arguments, e.g. CC=... or -j4
#   GATE_LOCK        lock file to hold while running (optional)
#   GATE_SKIP_IF     shell command; when it exits 0 the gate SKIPS, logged
#   GATE_ALLOW_DEGRADED_ENV=1   run in a degraded launch environment (below)
#                    with a warning instead of refusing
# A box keeps its values in a file beside its copy of this script
# (cuda-gate.env, plain VAR=value lines with LF line endings) or in the file
# GATE_ENV names. A gate that cannot run for want of a setting says which env
# file it looked for, whether it loaded it, the settings it ended up with and
# the shell running it: a variable exported in another shell does not reach
# this one (on the Windows CUDA host, a Git Bash export never reached the
# MSYS2 bash the gate ran under), and the env file is the one place that does.
#
# Before its first step the gate also asks its own python (GATE_PYTHON) for
# its temp directory and the user, and finishes not-run when the launch
# environment is degraded: a temp directory under the Windows directory, or
# on POSIX one that is / or not writable, or a TMPDIR/TEMP/TMP python could
# not use; no user name at all, an empty USERNAME (Windows) or USER (POSIX)
# and a getuser() that raises (an empty variable alone is a warning: a Linux
# container without USER still has a user python resolves); under MSYS2, no
# MSYSTEM, or no HOME outside a login shell. On the
# Windows CUDA host a tool shell that started MSYS2 bash without USERNAME,
# TEMP or TMP sent every fixture through C:\Windows\Temp (python's last
# resort) and the gate ran about 27 times slower, with subprocess timeouts
# that were not hangs. The summary JSON records the temp directory, whether a
# user resolved (never the name: the file is committed as device evidence)
# and the shell the run had.
set -u
GATE_ENV=${GATE_ENV:-$(dirname "$0")/cuda-gate.env}
GATE_ENV_STATE="not found"
if [ -f "$GATE_ENV" ]; then
  set -a
  # shellcheck disable=SC1090
  if . "$GATE_ENV"; then GATE_ENV_STATE="found and loaded"
  else GATE_ENV_STATE="found, but sourcing it failed"; fi
  set +a
fi
BUILD=${1:?usage: cuda-gate.sh BUILD_DIR [OUT_DIR]}
OUT=${2:-${GATE_OUT:-$BUILD/cuda-gate-out}}
cd "$BUILD" || exit 2
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
DIR=$OUT/cuda-gate-$STAMP
mkdir -p "$DIR" || exit 2
SUMMARY=$OUT/cuda-gate-$STAMP.json

UNAME=$(uname -s)
case "$UNAME" in
  Linux)            DEF_CLASS=linux-x86_64-cuda; EXE=./runner ;;
  MINGW*|MSYS*|CYGWIN*) DEF_CLASS=windows-x86_64-cuda; EXE=./runner.exe ;;
  *)                DEF_CLASS=none; EXE=./runner ;;
esac
CLASS=${GATE_CLASS:-$DEF_CLASS}
PY=${GATE_PYTHON:-python3}
MAKE_ARGS=${GATE_MAKE_ARGS:-}

MODEL=${GATE_MODEL:-}

# R6.68.15: every step's decode must capture its CUDA graph where the route
# captures one; a capture or launch that fails ends that step instead of
# falling back to plain launches (src/cuda.c, graph_capture_required). The
# make targets set it too; this covers the steps that run the binary directly.
export RUNNER_REQUIRE_GRAPH_CAPTURE=1

note() { echo "[cuda-gate $(date -u +%H:%M:%S)] $*"; }
STEPS=""
add_step() { STEPS="$STEPS${STEPS:+,}{\"step\":\"$1\",\"result\":\"$2\",\"seconds\":$3}"; }
json_str() { printf '"%s"' "$(printf '%s' "$1" | tr -d '\000-\037' | sed 's/[\\"]/\\&/g')"; }
ENV_TMP="" ENV_USER="" ENV_ACCT_HOME="" ENV_DEGRADED="" ENV_WARNED="" ENV_LOGIN=false
shopt -q login_shell && ENV_LOGIN=true
finish() {  # result exit_code
  # the summary is committed as device evidence, so it says whether a user
  # resolved, never who: the name stays in the console notes
  local user_ok=false; [ -n "$ENV_USER" ] && user_ok=true
  printf '{"schema":"xyntetik.runner.cuda-gate.v2","stamp":"%s","class":"%s","commit":"%s","result":"%s","env":{"tempdir":%s,"user_resolved":%s,"shell":%s,"login_shell":%s,"msystem":%s,"degraded":[%s],"warned":[%s]},"steps":[%s]}\n' \
    "$STAMP" "$CLASS" "$(git rev-parse HEAD 2>/dev/null || echo unknown)" "$1" \
    "$(json_str "$(evidence_path "$ENV_TMP")")" "$user_ok" "$(json_str "${BASH:-}")" "$ENV_LOGIN" \
    "$(json_str "${MSYSTEM:-}")" "$ENV_DEGRADED" "$ENV_WARNED" "$STEPS" > "$SUMMARY"
  note "result: $1 ($SUMMARY)"
  [ -n "${GATE_LOCK:-}" ] && [ -n "${LOCKED:-}" ] && rm -f "$GATE_LOCK"
  exit "$2"
}

if [ -n "${GATE_SKIP_IF:-}" ] && bash -c "$GATE_SKIP_IF" > "$DIR/skip-check.log" 2>&1; then
  note "skipped: GATE_SKIP_IF held (see $DIR/skip-check.log)"
  finish skipped 0
fi
if [ -n "${GATE_LOCK:-}" ]; then
  # One step, not a test and then a create: with noclobber the redirection is
  # an O_EXCL open, so of two gates started together exactly one takes the
  # lock, and an existing lock is never overwritten (R6.68.5).
  if ( set -o noclobber; echo $$ > "$GATE_LOCK" ) 2> /dev/null; then
    LOCKED=1
  else
    note "skipped: $GATE_LOCK exists"; finish skipped 0
  fi
fi

run_step() {  # name command...
  local name=$1; shift
  local t0=$SECONDS
  note "$name: $*"
  if "$@" > "$DIR/$name.log" 2>&1; then
    add_step "$name" pass $((SECONDS - t0)); note "$name: pass"
    return 0
  fi
  add_step "$name" fail $((SECONDS - t0)); note "$name: FAIL (tail of $DIR/$name.log)"
  tail -n 25 "$DIR/$name.log"
  return 1
}

# Everything the gate needs before a step runs, every gap reported at once,
# then where the settings came from.
SETTINGS="GATE_MODEL GATE_PYTHON"
env_report() {
  local v val list="" crs="" root=""
  note "env file: $GATE_ENV ($GATE_ENV_STATE)"
  for v in $SETTINGS; do
    val=${!v:-}
    case $val in
      "") list="$list, $v unset"; [ "$v" = GATE_PYTHON ] && list="$list ($PY assumed)" ;;
      *$'\r') list="$list, $v=${val%$'\r'}\\r"; crs="$crs $v" ;;
      *) list="$list, $v=$val" ;;
    esac
  done
  note "settings:${list#,}"
  [ -z "$crs" ] || note "${crs# } end in a carriage return: an env file with CRLF line endings ends every value with one; save it with LF"
  command -v cygpath > /dev/null 2>&1 && root=", root $(cygpath -m / 2> /dev/null)"
  note "shell: ${BASH:-unknown} (bash ${BASH_VERSION:-?}${MSYSTEM:+, MSYSTEM=$MSYSTEM}$root)"
  note "a variable exported in another shell does not reach this one: set it in $GATE_ENV"
}
PROBLEMS=0
problem() { note "not run: $*"; PROBLEMS=$((PROBLEMS + 1)); }

# The launch environment, as the gate's own python sees it (the header says
# why). Each failed check is a problem, or with GATE_ALLOW_DEGRADED_ENV=1 a
# warning, and the summary JSON lists it under "degraded"; a check that only
# warns is listed under "warned".
listed() { case ",$1," in *",\"$2\","*) echo "$1" ;; *) echo "$1${1:+,}\"$2\"" ;; esac; }
degraded() {  # check detail
  ENV_DEGRADED=$(listed "$ENV_DEGRADED" "$1")
  if [ "${GATE_ALLOW_DEGRADED_ENV:-}" = 1 ]; then note "warning: $1: $2 (GATE_ALLOW_DEGRADED_ENV=1: going on)"
  else problem "$1: $2"; fi
}
warned() { ENV_WARNED=$(listed "$ENV_WARNED" "$1"); note "warning: $1: $2"; }
# Seven lines, from python's stdin (no multi-line argument for MSYS2 to quote
# for a Windows python): the temp directory, the TMPDIR/TEMP/TMP (the first
# set, in python's order) it did not use, whether it is writable, the user,
# why getuser() raised, SYSTEMROOT as a child process gets it, and the
# account's home directory in the passwd database (empty where there is none:
# Windows, or a uid with no entry).
ENV_PROBE='import getpass, os, sys, tempfile
try: t = tempfile.gettempdir()
except Exception: t = ""
named = [(k, os.environ[k]) for k in ("TMPDIR", "TEMP", "TMP") if os.environ.get(k)][:1]
unused = ""
if named and os.path.normcase(os.path.abspath(named[0][1])) != os.path.normcase(t):
    unused = "%s=%s" % named[0]
try: u, why = getpass.getuser(), ""
except Exception as e: u, why = "", "%s: %s" % (type(e).__name__, e)
root = os.environ.get("SYSTEMROOT") or os.environ.get("WINDIR") or ""
try:
    import pwd
    acct = pwd.getpwuid(os.getuid()).pw_dir
except Exception: acct = ""
w = "1" if t and os.access(t, os.W_OK) else "0"
lines = (str(x).replace("\n", " ") for x in (t, unused, w, u, why, root, acct))
sys.stdout.buffer.write(("\n".join(lines) + "\n").encode("utf-8", "replace"))
'
path_key() { printf '%s' "$1" | tr '\\' / | tr '[:upper:]' '[:lower:]' | sed 's:/*$::'; }
# The summary is committed as evidence: a temp directory under the user's home
# (HOME, or USERPROFILE on Windows, or the account's home in the passwd
# database, which HOME need not be: a launch that points HOME elsewhere can
# still have its TMPDIR under the account's home folder) is written from ~, so
# the record names no login and no home layout. The console notes keep the
# path as it is.
evidence_path() {
  local p="$1" h hk
  for h in "${HOME:-}" "${USERPROFILE:-}" "${ENV_ACCT_HOME:-}"; do
    hk=$(path_key "$h")
    [ -n "$hk" ] || continue
    case "$(path_key "$p")" in
      "$hk") printf '~'; return ;;
      "$hk"/*) printf '~%s' "$(printf '%s' "${p:${#hk}}" | tr '\\' /)"; return ;;
    esac
  done
  printf '%s' "$p"
}
env_check() {
  local probe unused writable why root win="" uvar=USER uval login
  case $UNAME in MINGW*|MSYS*|CYGWIN*) win=1; uvar=USERNAME ;; esac
  if ! probe=$(printf '%s\n' "$ENV_PROBE" | "$PY" - 2> /dev/null); then
    problem "$PY could not report its temp directory and user"; return
  fi
  { IFS= read -r ENV_TMP; IFS= read -r unused; IFS= read -r writable
    IFS= read -r ENV_USER; IFS= read -r why; IFS= read -r root
    IFS= read -r ENV_ACCT_HOME; } <<< "$probe"
  if [ -z "$ENV_TMP" ]; then degraded "temp directory" "python finds no usable one"
  elif [ -n "$win" ]; then
    # compared without regard to case or slash direction: C:\WINDOWS holds
    # C:\Windows\Temp
    [ -z "$root" ] || case "$(path_key "$ENV_TMP")/" in
      "$(path_key "$root")"/*) degraded "temp directory" "$ENV_TMP is under the Windows directory $root" ;;
    esac
  elif [ "$ENV_TMP" = / ]; then degraded "temp directory" "it is /"
  elif [ "$writable" != 1 ]; then degraded "temp directory" "$ENV_TMP is not writable"
  fi
  [ -z "$unused" ] || degraded "temp directory" "$unused is missing or not writable, so python uses $ENV_TMP"
  uval=${!uvar:-}
  if [ -z "$uval" ] && [ -n "$why" ]; then degraded "user name" "$uvar is empty and python's getpass.getuser() raises ($why)"
  elif [ -z "$uval" ]; then warned "user name" "$uvar is empty, python's getpass.getuser() resolves $ENV_USER"
  elif [ -n "$why" ]; then warned "user name" "python's getpass.getuser() raises ($why)"
  fi
  case $UNAME in MINGW*|MSYS*)
    [ -n "${MSYSTEM:-}" ] || degraded "MSYS2 shell" "MSYSTEM is not set"
    [ "$ENV_LOGIN" = true ] || [ -n "${HOME:-}" ] || degraded "MSYS2 shell" "not a login shell and HOME is not set" ;;
  esac
  [ -n "$ENV_DEGRADED$ENV_WARNED" ] || return 0
  login="not a login shell"; [ "$ENV_LOGIN" = true ] && login="login shell"
  note "launch environment: temp directory ${ENV_TMP:-none}, user ${ENV_USER:-none} ($uvar ${uval:-empty}), shell ${BASH:-unknown} ($login), MSYSTEM ${MSYSTEM:-unset}"
  if [ -n "$win" ]; then
    note "remedy: launch from a login shell (PowerShell: C:\\msys64\\usr\\bin\\bash.exe -lc '...') or set TEMP/TMP and USERNAME"
  else
    note "remedy: launch from a login shell (bash -lc '...') or set TMPDIR and USER"
  fi
}

[ -x "$EXE" ] || problem "no $EXE in $BUILD"
if ! command -v "$PY" > /dev/null 2>&1; then problem "no $PY on PATH (GATE_PYTHON)"
else
  "$PY" -c 'import pytest' 2> /dev/null || problem "$PY has no pytest (GATE_PYTHON)"
  env_check
fi
if [ -z "$MODEL" ]; then problem "GATE_MODEL is not set: the cpu-cuda step needs a GGUF"
elif [ ! -f "$MODEL" ]; then problem "GATE_MODEL $MODEL does not exist"; fi
[ "$PROBLEMS" = 0 ] || { env_report; finish not-run 2; }

"$EXE" --caps > "$DIR/caps.json" 2> "$DIR/caps.err"
if ! "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if (d.get('gpu') or {}).get('backend') == 'cuda' else 1)" "$DIR/caps.json"; then
  note "caps reports no CUDA device"; add_step caps fail 0; finish not-run 2
fi
add_step caps pass 0

FAIL=0
# The binary under test must be the one every step ran: a step's make that
# relinks it (an environment CFLAGS on a release-recipe build lands in another
# .build/<id>) would test a different runner than the one this gate records.
# Run the gate on a release build with tools/release-make first on PATH.
exe_sha() { "$PY" -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$EXE"; }
SHA0=$(exe_sha)
DEVICE_STEPS="tc-overflow:test-tc-overflow iquants:test-cuda-iquants cuda-gated:test-cuda-gated kv-fp4:test-cuda-kv-fp4 kv-f32:test-cuda-kv-f32 nvfp4:test-cuda-nvfp4 qwen4exp:test-cuda-qwen4exp qwen35moe:test-cuda-qwen35moe q3k:test-cuda-q3k tc-kq:test-cuda-tc-kq i8:test-cuda-i8 moe-legacy:test-cuda-moe-legacy varff:test-cuda-varff tc2-bytes:test-cuda-tc2-bytes moe-twin:test-cuda-moe-twin keepn:test-cuda-keepn moe-replay:test-cuda-moe-replay batch-id:test-cuda-batch-identity hybrids:test-cuda-hybrids olmo2:test-cuda-olmo2 qknorm-full:test-cuda-qknorm-full qwen4:test-cuda-qwen4 kv-lazy:test-cuda-kv-lazy kv-lazy-asan:test-cuda-kv-lazy-asan head-epilogue:test-cuda-head-epilogue vmm:test-cuda-vmm attn-wide:test-cuda-attn-wide spec-id:test-cuda-spec-identity longrope:test-cuda-longrope batch-cols:test-cuda-batch-columns batch-q35:test-cuda-batch-q35 moe-limb:test-cuda-moe-limb-fixture ink2-decode-core:test-cuda-ink2-decode-core ink2-prompt-core:test-cuda-ink2-prompt-core ink2-pytest:test-cuda-ink2-pytest ink2-dense-group:test-cuda-ink2-dense-group"
for pair in $DEVICE_STEPS; do
  name=${pair%%:*}; target=${pair#*:}
  # shellcheck disable=SC2086
  run_step "$name" make $MAKE_ARGS PYTHON="$PY" "$target" || FAIL=1
  if grep -qE "skipped[ :(]+(no CUDA|driver API|cuInit)" "$DIR/$name.log" 2>/dev/null; then
    note "$name skipped itself: the device was not used"; FAIL=1
  fi
done
run_step cpu-cuda "$PY" scripts/cpu_cuda_check.py "$MODEL" --runner "$EXE" --tokens 64 || FAIL=1
if [ "$(exe_sha)" = "$SHA0" ]; then add_step binary-unchanged pass 0
else note "$EXE changed during the gate: a step rebuilt it, so the steps did not all test one binary"
  add_step binary-unchanged fail 0; FAIL=1; fi

[ "$FAIL" = 0 ] || finish fail 1

cp docs/device-evidence.json "$DIR/device-evidence.json"
if "$PY" scripts/device-evidence.py --json "$DIR/device-evidence.json" \
     --record "$CLASS" --result pass --caps "$DIR/caps.json" \
     --ran "scripts/cuda-gate.sh: $(for pair in $DEVICE_STEPS; do printf '%s, ' "${pair#*:}"; done)cpu_cuda_check ($(basename "$MODEL"), 64 tokens)" \
     > "$DIR/record.log" 2>&1; then
  note "device-evidence row written to $DIR/device-evidence.json"
else
  note "the gates passed but the row could not be recorded (see $DIR/record.log)"
  finish fail 1
fi
finish pass 0
