#!/usr/bin/env python3
"""The per-release smoke over the model roster (docs/model-tiers.json).

For each Tier 1 file the roster gates on this machine's device class (or the
one row named with --row, which may be a Tier 2 row whose run is dated
evidence and gates nothing): hash the file and refuse it unless it is the
row's, ask the binary for its --caps and for the file's --adapt-info answer,
serve the file and ask it one user turn through its own chat template (POST
/v1/chat/completions, temperature 0, max_tokens n_predict, not streamed),
and byte-compare the reply's content to the pin committed under
tests/compatibility/tier-smoke/. --record writes the result into the row's
cell for the backend it ran on, and the --adapt-info answer into the row's
lora field, through scripts/model-tiers.py's own record().

    scripts/tier-smoke.py --row ID --model FILE --backend metal --pin
    scripts/tier-smoke.py --row ID --model FILE --backend metal --record
    scripts/tier-smoke.py --models DIR --record      # every row for this class
    scripts/tier-smoke.py --retire --row ID --backend metal --device-class C

The device class is matched from this machine's --caps against
docs/device-evidence.json, or named with --device-class. A CPU cell of a GPU
class runs with the GPU visible and --backend cpu: the smoke serves it with
--gpu off itself, and a hidden GPU (CUDA_VISIBLE_DEVICES=-1; an empty value
hides it on Linux but not on Windows) leaves --caps with no GPU, which matches
no GPU class. When no class matches, the refusal
lists every class with the caps fields it expected otherwise.

Why the chat path: `runner -p` is a raw one-shot prompt with no chat
template, and an instruct model given one continues the text instead of
answering it (the Windows CUDA host's first run pinned Granite 4.2
continuing the prompt with its own "Constraints:"). A user turn is what a
client sends, so it is what the gate measures. The request sends
enable_thinking false by default: a thinking family would otherwise spend
the whole budget on reasoning_content and leave no answer to pin.

What the gate proves, and against what. Its absolute anchors are the file's
sha256 (the row's, read from the publisher's Hugging Face listing, so the run
is on the published bytes) and the fact the prompt asks for (the reply to
"List the eight planets ... in order" must name "Mercury"). The byte pin is
not an anchor: it was written by an earlier run of this engine, so a match
proves this build reproduces that one, and a mismatch says something
changed. Generated tokens may change between releases on purpose
(docs/versioning.md); a mismatch is then read, the reason written in a
commit, the pin retired and pinned again. This script never overwrites a pin.

A pin belongs to one device class and one backend. CPU and Metal kernels
differ in summation order, so neither inherits the other's pin; a backend
with no pin of its own has not been run.

A row's backend_env maps a backend to environment strings for its served
process. These overrides are part of the pin's settings and the recorded
command. Changing them requires a new pin. On Metal and CUDA the gate
always sets RUNNER_GPU_FALLBACK=fail after applying the overrides. It also
checks the server log for the requested backend and any switch to CPU
before saving or comparing a reply.

A pin holds the fact and is long enough to catch a change: a reply that does
not name the fact, or is shorter than the manifest's min_generated_bytes,
is not pinned (the reply is printed), and an existing pin under the minimum
is not compared against. A pin is the reply's UTF-8 bytes as sent, written
in binary, and every JSON file is written with LF on every host. --retire
removes a pin, its manifest entry and the roster cell that cites it,
together.
"""

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "tests", "compatibility", "tier-smoke.json")
PINS = os.path.join(ROOT, "tests", "compatibility", "tier-smoke")
MANIFEST_SCHEMA = "xyntetik.runner.tier-smoke.v1"

_spec = importlib.util.spec_from_file_location(
    "model_tiers", os.path.join(ROOT, "scripts", "model-tiers.py"))
mt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mt)

# the tests' own server start: a free port, /health, SIGTERM and a log of
# the server's stdout and stderr, where the backend banner is read
sys.path.insert(0, os.path.join(ROOT, "tests", "conformance"))
from _process import RunnerServer  # noqa: E402

# the shared helpers live beside this script; a test that loads this file by
# path has not put the directory on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from file_digest import sha256_file  # noqa: E402

# Match a release, not the healthy load notice that a future KV grow
# which does not fit "continues on the CPU".
DEVICE_FALLBACK_RE = re.compile(
    r"^gpu: [^\r\n]*(?:continuing on (?:the )?CPU|falling back to CPU|finished on the CPU"
    r"|RUNNER_GPU_FALLBACK=fail ends the process)[^\r\n]*", re.M)
BANNER_RE = re.compile(r"^gpu: (Metal|CUDA) backend on .*$", re.M)
# Inkling has its own loader. This is its successful bind, not the note
# that an unrequested or refused opt-in stayed on the CPU.
INKLING_BANNER_RE = re.compile(
    r"^inkling2_loop: the weights on (Metal|CUDA) \([^\r\n]+\): [1-9][0-9]* tensors, .*$", re.M)
# NemoChonk has its own loader as well, and prints no generic backend line.
# This is its load summary when the dense blocks and the hot experts are on
# the card. On the host route the same line says backend=cpu, which is no
# statement that a device took the model.
NEMOCHONK_BANNER_RE = re.compile(
    r"^nemochonk: [^\r\n]*, backend=(cuda)\(sm_(?:8[6-9]|9[0-9]|1[0-9]{2})\+?\)(?:\+cpu\(warm\))?, [^\r\n]*$", re.M)
# The Metal pin runs the entire trunk and every routed expert on the device.
# A generic GPU banner or the mixed backend cannot establish that placement.
NEMOCHONK_METAL_BANNER_RE = re.compile(
    r"^nemochonk: [^\r\n]*, backend=(metal), hot=(?P<experts>[1-9][0-9]*)/(?P=experts) experts, "
    r"[^\r\n]*, routed experts: (?P<placed>[1-9][0-9]*) on the device, 0 on the CPU "
    r"\((?P<layers>[1-9][0-9]*) MoE layers x (?P=experts)\)(?:; MTP block: (?P=experts) on the device)?$", re.M)
QWEN4_METAL_BANNER_RE = re.compile(
    r"^gpu: Qwen4 (Metal) projections active; Metal attention and Metal DeltaNet recurrence$", re.M)
THREADS_RE = re.compile(r"^loaded .*\| (\d+) threads\b", re.M)


def runner_cmd(path):
    # a .py runner is the tests' stand-in process; the real one is a binary
    return [sys.executable, path] if path.endswith(".py") else [path]


def run(cmd, timeout):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout)


def rel(path):
    """Repo-relative when the path is inside this checkout."""
    p = os.path.abspath(path)
    r = os.path.relpath(p, ROOT)
    return p if r.startswith("..") else r.replace(os.sep, "/")


_WARNED = set()


def build_commit(build):
    """(commit, why): the commit the serving binary was built from, as the
    binary states it (GET /v1/runner/provenance's build.commit, stamped at
    build time, R6.67), or None and the reason it names none: a binary that
    reports no commit (older than the stamp, or built outside a git tree), or
    one built from a tree whose tracked files differed from that commit.
    Never the HEAD of the checkout running this script: a binary built in
    another worktree or on a branch pinned a commit that never produced its
    bytes (the mellum2.1 q5_k_s CUDA pin of 2026-11-04)."""
    c = (build or {}).get("commit")
    if not c:
        return None, "the --runner binary reports no build commit"
    if (build or {}).get("dirty"):
        return None, f"the --runner binary was built from {c[:12]} with tracked changes"
    return c, None


def warn_once(why):
    if why not in _WARNED:
        _WARNED.add(why)
        print(f"warning: {why}; the record says commit null rather than name a "
              f"commit that did not produce it", file=sys.stderr)


def caps_of(runner):
    p = run(runner + ["--caps"], 60)
    if p.returncode != 0:
        raise SystemExit("runner --caps failed: " + p.stderr.decode(errors="replace"))
    caps = json.loads(p.stdout)
    gpu = caps.get("gpu") or {}
    # the fields scripts/device-evidence.py fingerprints a machine with
    return {"version": caps.get("version"), "os": caps.get("os"),
            "arch": caps.get("arch"), "cpu_cores": caps.get("cpu_cores"),
            "gpu_backend": gpu.get("backend"), "gpu_name": gpu.get("name")}


def _caps_field(key, value):
    """One caps field as the refusal reads it: a GPU that --caps does not
    report (src/main.c prints "gpu": null) is "no GPU", not "gpu_backend None"."""
    if value is None:
        return "no GPU" if key == "gpu_backend" else f"no {key}"
    return f"{key} {value}"


def no_class_message(caps, classes, where):
    """Why no class matched: every class the ledger has, the caps fields each
    one expected otherwise, and how a GPU class's CPU cell is run. A bare
    "matches device classes []" sent the operator of a CPU row on the Linux
    CUDA host, run with the GPU hidden, to read the script."""
    if not classes:
        return f"{where} names no device classes"
    keys = []
    for exp in classes.values():
        keys += [k for k in exp if k not in keys]
    lines = [f"no device class in {where} matches this machine's --caps "
             f"({', '.join(_caps_field(k, caps.get(k)) for k in keys)}):"]
    hidden_gpu = []
    for cid, exp in classes.items():
        diff = [k for k, v in exp.items() if caps.get(k) != v]
        lines.append(f"  - caps report {', '.join(_caps_field(k, caps.get(k)) for k in diff)}; "
                     f"class {cid} expects {', '.join(f'{k} {exp[k]}' for k in diff)}")
        if diff == ["gpu_backend"] and caps.get("gpu_backend") is None:
            hidden_gpu.append(cid)
    if caps.get("gpu_backend") is None:
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            lines.append(f"CUDA_VISIBLE_DEVICES is {os.environ['CUDA_VISIBLE_DEVICES']!r} "
                         f"in this environment, and -1 or an index with no device hides "
                         f"the GPU from the runner (an empty value does on Linux, not on "
                         f"Windows).")
        named = " or ".join(f"--device-class {c}" for c in hidden_gpu) or "--device-class ID"
        lines.append("A CPU cell of a GPU class is run on that class's machine with the "
                     "GPU visible and --backend cpu (the smoke serves with --gpu off "
                     f"itself), or with the class named: {named}.")
    else:
        lines.append("If this machine is one of these classes, name it with --device-class.")
    return "\n".join(lines)


def this_class(caps, devices, override=None, where="docs/device-evidence.json"):
    """The device class this machine is, by its own --caps."""
    classes = mt.device_classes(devices)
    if override:
        if override not in classes:
            raise SystemExit(f"unknown device class {override!r}; {where} names "
                             f"{', '.join(classes) or 'none'}")
        return override
    hits = [cid for cid, exp in classes.items()
            if all(caps.get(k) == v for k, v in exp.items())]
    if not hits:
        raise SystemExit(no_class_message(caps, classes, where))
    if len(hits) > 1:
        raise SystemExit(f"this machine matches device classes {hits}; name one "
                         f"with --device-class")
    return hits[0]


def write_json(obj, path):
    """JSON as the repository keeps it: UTF-8 and LF on every host. A text-mode
    write on Windows turns every newline into CRLF and the whole manifest into
    a diff."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def chat(port, body, timeout):
    """One buffered chat turn: the reply's content as UTF-8 bytes, how the turn
    ended, its completion tokens, and any reasoning_content beside it."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        doc = json.loads(r.read().decode("utf-8"))
    choice = doc["choices"][0]
    msg = choice.get("message") or {}
    return ((msg.get("content") or "").encode("utf-8"), choice.get("finish_reason"),
            (doc.get("usage") or {}).get("completion_tokens"),
            msg.get("reasoning_content") or "")


BUILD_INFO_KEYS = {
    "tag": "tag",
    "candidate": "candidate",
    "runner-os": "runner_os",
    "image": "image",
    "compiler": "compiler",
    "libc": "libc",
    "arch": "arch_flags",
    "cflags": "cflags",
}
ARCH_FLAG_RE = re.compile(r"-(?:march|mcpu)=[^\s]+")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def read_build_info(path, expected_commit=None):
    """Parse a release or candidate BUILD-INFO.txt into safe provenance fields.

    Refuses a BUILD-INFO.txt whose commit line disagrees with the serving
    binary's own build commit, so a stale sibling file can never attach
    another binary's flags to a pin (R6.147.3)."""
    info = {}
    file_commit = None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or ":" not in line:
                continue
            k, _, v = line.partition(":")
            key = k.strip().lower()
            val = v.strip()
            if not val:
                continue
            if key == "commit":
                file_commit = val
                continue
            dest = BUILD_INFO_KEYS.get(key)
            if dest:
                info[dest] = val
    if expected_commit and file_commit and file_commit != expected_commit:
        raise SystemExit(f"{path}: commit {file_commit} disagrees with the serving "
                         f"binary's commit {expected_commit}; refusing stale BUILD-INFO.txt")
    if "arch_flags" not in info and "cflags" in info:
        m = ARCH_FLAG_RE.search(info["cflags"])
        if m:
            info["arch_flags"] = m.group(0)
    return info or None


VALID_PROVENANCE = ("release binary", "release-recipe build", "local build")
PROVENANCE_RANK = {"local build": 0, "release-recipe build": 1, "release binary": 2}
ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".zip", ".txt", ".sha256", ".md", ".json")


def read_sha256sums(sums_path):
    """Return the set of 64-hex binary digests listed in a release/candidate
    SHA256SUMS file (ignoring archives and notice/text files)."""
    digests = set()
    with open(sums_path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            digest, name = parts[0].lower(), parts[1].lstrip("*").strip()
            if not SHA256_RE.match(digest):
                continue
            if name.lower().endswith(ARCHIVE_SUFFIXES):
                continue
            digests.add(digest)
    return digests


def elf_comment_compiler(runner_path):
    """Read the ELF .comment section of a real Linux binary (via readelf if
    available), returning its compiler string(s) or None."""
    if not runner_path or str(runner_path).endswith(".py") or not os.path.isfile(runner_path):
        return None
    try:
        with open(runner_path, "rb") as f:
            if f.read(4) != b"\x7fELF":
                return None
    except OSError:
        return None
    try:
        p = subprocess.run(["readelf", "-p", ".comment", runner_path],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    lines = []
    for raw in p.stdout.splitlines():
        m = re.search(r"\]\s+(.+)$", raw)
        if m:
            lines.append(m.group(1).strip())
    return "\n".join(lines) or None


def compilers_agree(bi_compiler, prov_compiler, comment_text=None):
    """True iff BUILD-INFO.txt's compiler line agrees with the compiler the
    binary itself reports (/v1/runner/provenance and, on ELF binaries, .comment)."""
    if not isinstance(bi_compiler, str) or not bi_compiler.strip():
        return False
    if not isinstance(prov_compiler, str) or not prov_compiler.strip():
        return False
    pat = re.compile(rf"(?<![0-9.]){re.escape(prov_compiler.strip())}(?![0-9.])")
    if not pat.search(bi_compiler):
        return False
    if comment_text:
        if not pat.search(comment_text):
            return False
        for vendor in re.findall(r"\([^)]+\)", bi_compiler):
            if vendor not in comment_text:
                return False
    return True


def build_of(port, timeout, runner_path=None, build_info_path=None,
             build_flags=None, build_origin=None, release_tag=None):
    """The serving binary's own statement of its build: its sha256, compiler,
    flags, and MEASURED provenance (R6.46, R6.147.3).

    'release binary' and 'release-recipe build' are recorded ONLY when verified:
    the binary's sha256 appears in the SHA256SUMS file in BUILD-INFO.txt's
    folder, BUILD-INFO's commit matches the binary's commit, and BUILD-INFO's
    compiler agrees with the compiler the binary itself reports (provenance and
    ELF .comment). Anything else is 'local build'. --build-origin may only lower
    the label, never raise it.

    Returns None from a stand-in runner that has no provenance route."""
    doc = None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/runner/provenance",
                                    timeout=timeout) as r:
            doc = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    is_real_bin = bool(runner_path) and not str(runner_path).endswith(".py")
    file_sha = sha256_file(runner_path) if is_real_bin and os.path.isfile(runner_path) else None
    b = (doc or {}).get("build") or {}
    if doc is None:
        if not file_sha:
            return None
        out = {"binary_sha256": file_sha, "compiler": None}
    else:
        prov_sha = b.get("binary_sha256")
        if file_sha and prov_sha and prov_sha != file_sha:
            raise SystemExit(f"{runner_path}: file sha256 {file_sha} disagrees with "
                             f"/v1/runner/provenance binary_sha256 {prov_sha}")
        out = {"binary_sha256": prov_sha or file_sha, "compiler": b.get("compiler")}
        # the source it was built from, where the build stamped it (R6.67)
        if "commit" in b:
            out["commit"], out["dirty"] = b.get("commit"), b.get("dirty")
        for key in ("os", "arch", "flavor"):
            if b.get(key):
                out[key] = b[key]
        if doc.get("math"):
            out["math"] = doc["math"]
        if not out.get("flavor") and doc.get("build_flavor"):
            out["flavor"] = doc["build_flavor"]

    bi_path = build_info_path
    if not bi_path and is_real_bin:
        sibling = os.path.join(os.path.dirname(os.path.abspath(runner_path)), "BUILD-INFO.txt")
        if os.path.isfile(sibling):
            bi_path = sibling
    verified_bi = None
    verified_origin = "local build"
    verified_tag = None
    verify_why = None
    if bi_path:
        if not os.path.isfile(bi_path):
            raise SystemExit(f"{bi_path}: no such BUILD-INFO file")
        bi = read_build_info(bi_path, expected_commit=out.get("commit"))
        bi_dir = os.path.dirname(os.path.abspath(bi_path))
        sums_path = os.path.join(bi_dir, "SHA256SUMS")
        sha = out.get("binary_sha256")
        comment = elf_comment_compiler(runner_path) if is_real_bin else b.get("comment")
        if not bi:
            verify_why = f"{bi_path} carried no recognized build fields"
        elif not os.path.isfile(sums_path):
            verify_why = f"no SHA256SUMS beside {bi_path}"
        elif not sha or sha not in read_sha256sums(sums_path):
            verify_why = (f"binary sha256 {(sha or 'none')[:16]} is not listed in "
                          f"{sums_path}")
        elif not compilers_agree(bi.get("compiler"), out.get("compiler"), comment):
            verify_why = (f"BUILD-INFO compiler ({bi.get('compiler')!r}) disagrees "
                          f"with binary compiler ({out.get('compiler')!r})")
        elif bi.get("tag"):
            verified_bi = bi
            verified_origin = "release binary"
            verified_tag = bi["tag"]
        elif "candidate" in bi:
            verified_bi = bi
            verified_origin = "release-recipe build"
        else:
            verify_why = f"{bi_path} names neither a release tag nor a candidate build"
        if verify_why:
            print(f"warning: {bi_path} did not verify this binary ({verify_why}); "
                  f"recording provenance as 'local build'", file=sys.stderr)
    if verified_bi:
        out["build_info"] = verified_bi

    # Build flags: explicit --build-flags, else verified BUILD-INFO.txt, else provenance
    flags = (build_flags or (verified_bi or {}).get("cflags")
             or (verified_bi or {}).get("arch_flags") or b.get("flags"))
    if isinstance(flags, str) and flags.strip():
        out["flags"] = flags.strip()

    # Provenance is measured, never raised by a flag (R6.147.3).
    origin = verified_origin
    if build_origin is not None:
        if build_origin not in VALID_PROVENANCE:
            raise SystemExit(f"invalid build provenance {build_origin!r}; expected one of {VALID_PROVENANCE}")
        if PROVENANCE_RANK[build_origin] > PROVENANCE_RANK[verified_origin]:
            why = verify_why or "no verified BUILD-INFO.txt + SHA256SUMS for this binary"
            raise SystemExit(f"refusing --build-origin {build_origin!r}: binary provenance "
                             f"verified only as {verified_origin!r} ({why}); --build-origin "
                             f"may only lower provenance, never raise it")
        origin = build_origin
    if release_tag is not None:
        if origin != "release binary" or (verified_tag and release_tag != verified_tag):
            why = verify_why or f"verified provenance is {origin!r} (tag {verified_tag!r})"
            raise SystemExit(f"refusing --release-tag {release_tag!r}: {why}")
    rel_asset = (origin == "release binary")
    out["release_asset"] = rel_asset
    out["provenance"] = origin
    if rel_asset and verified_tag:
        out["release_tag"] = verified_tag
    return out


def build_missing_reason(build):
    """Why a build dict is insufficient to identify a pin's maker binary, or None.

    Every new pin must record binary_sha256, compiler, flags, and release_asset
    (whether the binary is a published release asset or a build of a later
    commit), per R6.147.3."""
    if not isinstance(build, dict):
        return "the --runner binary reported no build provenance"
    sha = build.get("binary_sha256")
    if not isinstance(sha, str) or not SHA256_RE.match(sha):
        return f"the --runner binary reported invalid binary_sha256 ({sha!r})"
    comp = build.get("compiler")
    if not isinstance(comp, str) or not comp.strip():
        return "the --runner binary reported no compiler"
    flags = build.get("flags")
    if not isinstance(flags, str) or not flags.strip():
        return ("no build flags recorded (verify with BUILD-INFO.txt + SHA256SUMS "
                "via --build-info PATH, or pass --build-flags FLAGS for a local build)")
    rel_asset = build.get("release_asset")
    prov = build.get("provenance")
    if not isinstance(rel_asset, bool) or prov not in VALID_PROVENANCE:
        return ("binary release-asset provenance not recorded")
    if rel_asset != (prov == "release binary"):
        return f"build release_asset ({rel_asset}) disagrees with provenance ({prov!r})"
    return None


def retire(row_id, backend, dc, roster_path, manifest, manifest_path, pins_dir, devices):
    """Remove a pin, its manifest entry and the roster cell whose evidence it
    is. The cell goes because its evidence does; nothing else in the row
    (the other backends, the --adapt-info answer) cites the pin."""
    doc = mt.load(roster_path)
    key = f"{dc}/{backend}"
    pin_path = os.path.join(pins_dir, f"{row_id}.{dc}.{backend}.txt")
    entry = (manifest.get("rows", {}).get(row_id) or {}).get("pins", {})
    if key not in entry and not os.path.exists(pin_path):
        raise SystemExit(f"{row_id} {key} has no pin to retire")
    entry.pop(key, None)
    if os.path.exists(pin_path):
        os.remove(pin_path)
    retired = None
    for row in doc["rows"]:
        cell = (row.get("backends") or {}).get(backend)
        if row["id"] == row_id and (cell or {}).get("evidence") == rel(pin_path):
            row["backends"][backend] = None
            retired = cell
    errs = mt.validate(doc, devices)
    if errs:
        raise SystemExit("refusing to write a roster that does not validate:\n"
                         + "\n".join(errs))
    mt.save(doc, roster_path)
    if mt.is_committed_roster(roster_path):
        mt.write_docs(doc)
    write_json(manifest, manifest_path)
    print(f"retired {row_id} {key}" + (f" and its {backend} cell ({retired['runner_version']} "
                                       f"on {retired['date']})" if retired else ""))


def find_file(name, models_dir):
    for dirpath, _, files in os.walk(models_dir):
        if name in files:
            return os.path.join(dirpath, name)
    return None


def resolve_files(target_row, explicit, flag, models_dir):
    """Resolve target_row's files from explicit --model/--with-model paths or --models.

    Separates a part-count mismatch from a missing file on disk so a partial
    sharded invocation is never misreported as 'file not found' (R6.163).
    """
    want = len(target_row["files"])
    if explicit:
        got = len(explicit)
        if got != want:
            noun = "part" if want == 1 else "parts"
            return None, f"row {target_row['id']} has {want} {noun}; {got} given with {flag}"
        for p in explicit:
            if not os.path.exists(p):
                return None, f"{p}: no such file"
            if not os.path.isfile(p):
                return None, f"{p}: not a file"
        return explicit, None
    paths = [find_file(f["name"], models_dir) for f in target_row["files"]]
    missing = [f["name"] for f, p in zip(target_row["files"], paths) if not p]
    if missing:
        return None, f"{missing[0]}: no such file in {models_dir}"
    return paths, None


def hash_files(row, paths):
    """The files' digests, refusing any file that is not the row's."""
    hashed = []
    for want, path in zip(row["files"], paths):
        got = sha256_file(path)
        if got != want["sha256"]:
            raise SystemExit(f"{row['id']}: {path} has sha256 {got}, the row names "
                             f"{want['sha256']}; refusing to run on another file")
        hashed.append({"sha256": got, "bytes": os.path.getsize(path)})
    return hashed


# how a companion file joins the run of the model it names (runs_with.as)
COMPANION_FLAG = {"mtp-file": "--mtp-file", "lora": "--lora"}


def smoke_one(row, backend, dc, model_paths, runner, caps, manifest, pins_dir,
              pin, timeout, with_row=None, with_paths=None, allow_unknown_commit=False,
              runner_path=None, build_info_path=None, build_flags=None,
              build_origin=None, release_tag=None):
    """One gate run; returns the result document (schema tier-smoke-result.v1).

    A companion row (runs_with) is run as the model it names plus this file:
    `-m TRUNK --mtp-file HEAD` or `-m BASE --lora ADAPTER`. Both files are
    hashed against their rows first, and the pin is the composed run's,
    under the companion's own row id.
    """
    # the files first: a run on other bytes is not this row's evidence
    hashed = hash_files(row, model_paths)
    companion = []
    with_hashed = None
    if with_row is not None:
        with_hashed = hash_files(with_row, with_paths)
        companion = [COMPANION_FLAG[row["runs_with"]["as"]], model_paths[0]]
        model = with_paths[0]
    else:
        model = model_paths[0]

    # --adapt-info answers for the model the configuration trains and serves
    # on: for a companion, the trunk or base it runs with
    p = run(runner + ["-m", model, "--adapt-info"], timeout)
    if p.returncode != 0:
        raise SystemExit("--adapt-info failed: " + p.stderr.decode(errors="replace"))
    adapt = json.loads(p.stdout)

    spec = dict(manifest.get("defaults") or {})
    spec.update({k: v for k, v in (manifest.get("rows", {}).get(row["id"]) or {}).items()
                 if k != "pins"})
    for k in ("prompt", "n_predict", "ctx", "min_generated_bytes"):
        if k not in spec:
            raise SystemExit(f"{row['id']}: the manifest names no {k}")
    extra = companion + list(spec.get("server_args") or [])
    if backend == "cpu":
        extra += ["--gpu", "off"]
    # a row's arguments for one backend only, e.g. the layer split of a file
    # larger than the card: {"cuda": ["--gpu", "30"]}
    backend_args = list((spec.get("backend_args") or {}).get(backend) or [])
    extra += backend_args
    envs = spec.get("backend_env") or {}
    if not isinstance(envs, dict):
        raise SystemExit(f"{row['id']}: backend_env must map backends to environment objects")
    backend_env = envs.get(backend) or {}
    if not isinstance(backend_env, dict) or any(
            not isinstance(k, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k)
            or not isinstance(v, str) or "\0" in v for k, v in backend_env.items()):
        raise SystemExit(f"{row['id']}: backend_env[{backend}] needs environment names and string values")
    # A runtime release can produce the expected bytes entirely on the CPU.
    # Enforce this after both caller and manifest overrides. The guard affects
    # failed runs only, so it leaves the response spec of existing pins intact.
    server_env = backend_env.copy()
    if backend != "cpu":
        server_env["RUNNER_GPU_FALLBACK"] = "fail"
    body = {"messages": [{"role": "user", "content": spec["prompt"]}],
            "temperature": 0, "max_tokens": spec["n_predict"], "stream": False}
    body.update(spec.get("request") or {})

    # the model's own chat template: the file is served and asked one user
    # turn, as a client would; the CLI's -p is a raw continuation, which an
    # instruct model answers by continuing the prompt rather than replying
    with tempfile.TemporaryDirectory() as td:
        log = os.path.join(td, "server.log")
        t0 = time.monotonic()
        try:
            with RunnerServer(runner, model, extra_args=extra, ctx=spec["ctx"],
                              start_timeout=timeout, log_path=log,
                              env=dict(os.environ, **server_env) if server_env else None) as srv:
                out, finish, ctoks, reasoning = chat(srv.port, body, timeout)
                build = build_of(srv.port, timeout, runner_path=runner_path,
                                 build_info_path=build_info_path,
                                 build_flags=build_flags,
                                 build_origin=build_origin,
                                 release_tag=release_tag)
        except SystemExit:
            raise
        except Exception as e:  # TransportError, HTTP errors: the gate did not run
            tail = open(log, "rb").read()[-2000:].decode("utf-8", "replace") \
                if os.path.exists(log) else ""
            raise SystemExit(f"{row['id']} {backend}: the server run failed: {e}\n{tail}")
        seconds = round(time.monotonic() - t0, 2)
        with open(log, encoding="utf-8", errors="replace") as f:
            server_log = f.read()
    commit, commit_why = build_commit(build)

    # the backend's own statement that it took the model; a fallback line
    # means it did not, whatever printed before it
    m = BANNER_RE.search(server_log)
    if backend == "metal" and row.get("architecture") == "inkling2_loop":
        m = INKLING_BANNER_RE.search(server_log)
    if backend == "cuda" and row.get("architecture") == "inkling2_loop":
        m = INKLING_BANNER_RE.search(server_log) if backend_env.get("RUNNER_INKLING2_CUDA") != "0" else None
    if backend == "metal" and row.get("architecture") == "qwen4exp":
        m = QWEN4_METAL_BANNER_RE.search(server_log)
    if backend == "metal" and row.get("architecture") == "nemochonk":
        m = NEMOCHONK_METAL_BANNER_RE.search(server_log)
        if m and int(m["placed"]) != int(m["layers"]) * int(m["experts"]):
            m = None
    if backend == "cuda" and row.get("architecture") == "nemochonk":
        m = NEMOCHONK_BANNER_RE.search(server_log)
    if m and backend != "cpu" and m[1].lower() != backend:
        m = None
    banner = m.group(0) if m else None
    t = THREADS_RE.search(server_log)

    minimum = spec["min_generated_bytes"]
    expect = spec.get("expect")
    found = bool(expect) and expect.encode("utf-8") in out

    key = f"{dc}/{backend}"
    name = f"{row['id']}.{dc}.{backend}.txt"
    pin_path = os.path.join(pins_dir, name)
    entry = manifest.setdefault("rows", {}).setdefault(row["id"], {}).setdefault("pins", {})
    out_sha = hashlib.sha256(out).hexdigest()
    # what produced the bytes: a pin compared under other settings would
    # report the manifest's change as the engine's
    made_with = {"prompt": spec["prompt"], "n_predict": spec["n_predict"],
                 "ctx": spec["ctx"], "server_args": list(spec.get("server_args") or []),
                 "request": dict(spec.get("request") or {})}
    if backend_args:
        made_with["backend_args"] = backend_args
    if backend_env:
        made_with["backend_env"] = backend_env
    if not pin and key in entry and entry[key].get("spec") != made_with:
        raise SystemExit(f"{rel(pin_path)} was pinned with different settings "
                         f"({entry[key].get('spec')}) than the manifest's now "
                         f"({made_with}): retire it (--retire) and pin again")
    # Also check older binaries that ignore the guard. Reject before writing
    # even a first pin, as well as on comparison and record.
    if backend != "cpu":
        release = DEVICE_FALLBACK_RE.search(server_log)
        if release or "using CPU" in server_log:
            reason = release.group(0) if release else "using CPU"
            raise SystemExit(f"{row['id']} {backend}: CPU fallback invalidates the device banner: {reason}")
        if not m:
            raise SystemExit(f"{row['id']} {backend}: missing required device banner")
    if pin:
        if os.path.exists(pin_path) or key in entry:
            raise SystemExit(f"{row['id']} {key} is already pinned ({rel(pin_path)}); "
                             f"retire it (--retire), with the reason in the commit, "
                             f"to re-pin")
        # A pin is the record an admission rests on, so it is not written
        # without the commit that produced its bytes (R6.67), unless told to
        if commit_why and not allow_unknown_commit:
            raise SystemExit(f"{row['id']} {key}: not pinned: {commit_why}, so the pin "
                             f"would name no commit that produced its bytes. Build the "
                             f"runner from a clean checkout of a commit (git status "
                             f"clean, then make) and pin again, or pass "
                             f"--allow-unknown-commit to write it with commit null")
        # Every new pin must name the binary (sha256 and compiler) that made it
        # (R6.147.3), unless --allow-unknown-commit was given for a legacy binary
        # that lacks the provenance route altogether.
        build_why = build_missing_reason(build)
        if build_why and not (allow_unknown_commit and build is None):
            raise SystemExit(f"{row['id']} {key}: not pinned: {build_why}, so the pin "
                             f"would not identify the binary that produced its bytes")
        shown = out.decode("utf-8", "replace")
        if not found:
            raise SystemExit(f"{row['id']} {key}: the reply does not name {expect!r}, so "
                             f"it is not pinned (a pin always holds the fact). The "
                             f"reply, finish_reason {finish}, {ctoks} tokens; "
                             f"reasoning_content held {len(reasoning.encode('utf-8'))} UTF-8 bytes:\n{shown}")
        if len(out) < minimum:
            why = (f"; reasoning_content held {len(reasoning)} bytes" if reasoning else "")
            raise SystemExit(f"{row['id']} {key}: the reply is {len(out)} bytes, under "
                             f"the manifest's minimum of {minimum}{why}; a pin that "
                             f"short catches almost no change. Give the row a prompt, "
                             f"n_predict or request that keeps the model answering.")
        os.makedirs(pins_dir, exist_ok=True)
        with open(pin_path, "wb") as f:
            f.write(out)
        entry[key] = {"path": rel(pin_path), "sha256": out_sha, "bytes": len(out),
                      "finish_reason": finish, "completion_tokens": ctoks,
                      "spec": made_with,
                      "pinned": {"date": datetime.datetime.now(datetime.timezone.utc)
                                 .date().isoformat(),
                                 "runner_version": caps["version"],
                                 "commit": commit}}
        if commit_why:
            entry[key]["pinned"]["commit_unknown"] = commit_why
            print(f"warning: {commit_why}; pinned with commit null "
                  f"(--allow-unknown-commit)", file=sys.stderr)
        if build:
            entry[key]["pinned"]["build"] = build
            if build.get("provenance"):
                entry[key]["pinned"]["provenance"] = build["provenance"]
        status = "pinned"
    else:
        if not os.path.exists(pin_path) or key not in entry:
            raise SystemExit(f"{row['id']} {key}: no pin to compare against; run once "
                             f"with --pin and commit the pin")
        with open(pin_path, "rb") as f:
            want = f.read()
        if hashlib.sha256(want).hexdigest() != entry[key]["sha256"]:
            raise SystemExit(f"{rel(pin_path)} does not match its manifest digest")
        if len(want) < minimum:
            raise SystemExit(f"{rel(pin_path)} holds {len(want)} bytes, under the "
                             f"minimum of {minimum}: retire it (--retire) and pin "
                             f"again rather than compare against it")
        status = "match" if out == want else "mismatch"
        if commit_why:
            warn_once(commit_why)
    shown_args = ["-m", os.path.basename(model)] + \
        [os.path.basename(a) if a in companion[1:] else a for a in companion] + \
        ["--serve", "-c", str(spec["ctx"])] + extra[len(companion):]
    prefix = (["env"] + [f"{k}={v}" for k, v in sorted(server_env.items())]
              if server_env else [])
    ran = (" ".join(shlex.quote(a) for a in prefix + ["runner"] + shown_args)
           + "; POST /v1/chat/completions "
           + " ".join(f"{k}={json.dumps(v)}" for k, v in body.items() if k != "messages"))
    return {
        "schema": mt.RESULT_SCHEMA,
        "row": row["id"],
        "backend": backend,
        "device_class": dc,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc)
        .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": commit,
        "ran": ran,
        "caps": caps,
        "build": build,
        "banner": banner,
        "threads": int(t.group(1)) if t else None,
        "seconds": seconds,
        "files": hashed,
        "with": ({"row": with_row["id"], "files": with_hashed}
                 if with_row is not None else None),
        "status": status,
        "output": {"sha256": out_sha, "bytes": len(out), "finish_reason": finish,
                   "completion_tokens": ctoks},
        "pin": {"path": rel(pin_path), "sha256": entry[key]["sha256"]},
        "expect": {"substring": expect, "found": found},
        "adapt_info": adapt,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runner", default=os.path.join(ROOT, "runner"))
    ap.add_argument("--build-info",
                    help="BUILD-INFO.txt describing --runner (default: sibling BUILD-INFO.txt beside --runner if present)")
    ap.add_argument("--build-flags",
                    help="compile/target flags that built --runner when no BUILD-INFO.txt is beside it")
    ap.add_argument("--build-origin", choices=list(VALID_PROVENANCE),
                    help="whether --runner is a published release binary, release-recipe build, or local build")
    ap.add_argument("--release-tag",
                    help="published release tag (e.g. v1.24.0) when --runner is a release asset")
    ap.add_argument("--roster", default=mt.ROSTER)
    ap.add_argument("--device-evidence", default=mt.DEVICE_EVIDENCE)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--pins", default=PINS)
    ap.add_argument("--row", help="one Tier 1 row (default: every row this class gates)")
    ap.add_argument("--model", action="append",
                    help="the row's file (repeat for each part of a sharded set)")
    ap.add_argument("--with-model", action="append",
                    help="the file of the row a companion runs with (runs_with), "
                         "repeat for each part")
    ap.add_argument("--models", help="a directory searched for the rows' file names")
    ap.add_argument("--backend", choices=mt.BACKENDS,
                    help="default: the backend the row's smoke names")
    ap.add_argument("--device-class", help="default: matched from this machine's --caps")
    ap.add_argument("--pin", action="store_true",
                    help="write the pin (a row and backend with none yet)")
    ap.add_argument("--allow-unknown-commit", action="store_true",
                    help="with --pin: write the pin although the binary names no clean "
                         "build commit (commit null, and the pin says why)")
    ap.add_argument("--record", action="store_true",
                    help="write the result into docs/model-tiers.json")
    ap.add_argument("--retire", action="store_true",
                    help="remove the pin of --row/--backend, its manifest entry and "
                         "the roster cell that cites it")
    ap.add_argument("--out", help="also write the result document here")
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()
    if args.pin and args.record:
        raise SystemExit("--pin compares nothing, so it records nothing; pin, "
                         "commit the pin, then run with --record")

    doc = mt.load(args.roster)
    with open(args.device_evidence, encoding="utf-8") as f:
        devices = json.load(f)
    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise SystemExit(f"{args.manifest}: schema {manifest.get('schema')!r}")
    if args.retire:
        if not (args.row and args.backend and args.device_class):
            raise SystemExit("--retire needs --row, --backend and --device-class")
        this_class({}, devices, args.device_class, rel(args.device_evidence))
        retire(args.row, args.backend, args.device_class, args.roster, manifest,
               args.manifest, args.pins, devices)
        return 0
    runner = runner_cmd(args.runner)
    caps = caps_of(runner)
    dc = this_class(caps, devices, args.device_class, rel(args.device_evidence))

    tier1 = [r for r in doc["rows"] if r["tier"] == "tier1"]
    if args.row:
        # a named row may be Tier 2: its run is dated evidence that gates
        # nothing, and a Tier 2 admission records the pass that admitted it
        todo = [r for r in doc["rows"] if r["id"] == args.row
                and r["tier"] in ("tier1", "tier2") and r.get("smoke")]
        if not todo:
            raise SystemExit(f"{args.row!r} is not a Tier 1 or Tier 2 row with a smoke")
    else:
        todo = [r for r in tier1 if r["smoke"]["device_class"] == dc]
    failed = 0
    for row in todo:
        backend = args.backend or row["smoke"]["backend"]
        if not args.model and not args.models:
            raise SystemExit("name the file with --model or a directory with --models")
        with_row = with_paths = None
        if row.get("runs_with"):
            with_row = next(r for r in doc["rows"] if r["id"] == row["runs_with"]["row"])
            if not args.with_model and not args.models:
                raise SystemExit(f"{row['id']} runs with {with_row['id']}: name its file "
                                 f"with --with-model or a directory with --models")
            with_paths, err = resolve_files(with_row, args.with_model, "--with-model", args.models)
            if err:
                print(f"SKIP  {row['id']}: {err}", file=sys.stderr)
                failed += 1
                continue
        paths, err = resolve_files(row, args.model, "--model", args.models)
        if err:
            print(f"SKIP  {row['id']}: {err}", file=sys.stderr)
            failed += 1
            continue
        res = smoke_one(row, backend, dc, paths, runner, caps, manifest, args.pins,
                        args.pin, args.timeout, with_row, with_paths,
                        args.allow_unknown_commit,
                        runner_path=args.runner, build_info_path=args.build_info,
                        build_flags=args.build_flags, build_origin=args.build_origin,
                        release_tag=args.release_tag)
        if args.pin:
            write_json(manifest, args.manifest)
        if args.out:
            write_json(res, args.out)
        line = (f"{res['status']:<8} {row['id']} {dc} {backend} "
                f"({res['seconds']} s, fact {'found' if res['expect']['found'] else 'MISSING'})")
        print(line)
        if args.record:
            mt.record(doc, row["id"], res, devices)
            errs = mt.validate(doc, devices)
            if errs:
                raise SystemExit("refusing to write a roster that does not validate:\n"
                                 + "\n".join(errs))
            mt.save(doc, args.roster)
            if mt.is_committed_roster(args.roster):
                mt.write_docs(doc)
            cell = next(r for r in doc["rows"] if r["id"] == row["id"])["backends"][backend]
            print(f"recorded {row['id']} {backend}: {cell['result']}")
        if res["status"] == "mismatch" or (res["status"] == "match" and not res["expect"]["found"]):
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
