#!/usr/bin/env python3
"""Structural gate for R6.164: portable math lives in ONE strictly compiled object.

Usage:
  check-pmath-one-copy.py --nm NM --cc CC --pmath-obj OBJ [--objdump OBJDUMP] -- OBJ1 OBJ2 ...

Verifies four invariants on every platform (Linux, macOS, Windows):
  1. Header guard negative control: requesting RUNNER_PMATH_STRICT_BODIES under
     -ffast-math fails to compile with the header's #error.
  2. Symbol table (nm): all exported pmath symbols are defined (T/t) in pmath.o
     (live control) and ZERO pmath symbols (defined T/t/W/w) exist in any other
     linked object.
  3. Object bytes (constant pool): the signature Cody-Waite split constants
     (ln2_hi, ln2_lo, pio2_lo) appear in pmath.o (live control) and in ZERO
     other linked objects (catches inlined or hand-copied bodies with no symbol).
  4. Disassembly (when objdump is available): pmath.o contains ZERO fused
     multiply-add instructions (proves -ffp-contract=off held).
"""
import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REQUIRED_SYMBOLS = {
    "pm_ldexp2",
    "pm_exp_d",
    "pm_log_d",
    "pm_sincos_d",
    "p_expf",
    "p_logf",
    "p_sinf",
    "p_cosf",
    "p_tanhf",
    "p_powf",
    "p_expf_arr",
    "p_expf_sub_arr",
    "p_logf_arr",
    "p_sinf_arr",
    "p_cosf_arr",
    "p_tanhf_arr",
    "p_powf_arr",
}

FORBIDDEN_SYM_RE = re.compile(
    r"^(pm_(ldexp2|exp_d|log_d|sincos_d)|p_(exp|log|sin|cos|tanh|pow)f(_arr|_sub_arr)?)(_body)?(\.\w+)?$"
)

# Signature double constants of pmath's Cody-Waite reductions (both signs, LE + BE).
SIGNATURE_CONSTANTS = {
    "ln2_hi":  (0x3FE62E42FEE00000, 0xBFE62E42FEE00000),
    "ln2_lo":  (0x3DEA39EF35793C76, 0xBDEA39EF35793C76),
    "pio2_lo": (0x3C91A62633145C07, 0xBC91A62633145C07),
}

FMA_RE = re.compile(
    r"\b(v?fm(?:add|sub|nadd|nsub)(?:132|213|231)?(?:pd|ps|sd|ss)|"
    r"f(?:madd|msub|nmadd|nmsub|mla|mls))\b",
    re.IGNORECASE,
)


def strip_symbol(sym):
    # macOS Mach-O prefixes C symbols with a single leading underscore.
    return sym[1:] if sym.startswith("_") and not sym.startswith("__") else sym


def defined_symbols(nm_cmd, obj_path):
    r = subprocess.run(nm_cmd + ["-P", str(obj_path)], capture_output=True, text=True)
    if r.returncode != 0:
        r = subprocess.run(nm_cmd + [str(obj_path)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"nm failed on {obj_path}: {r.stderr.strip()}")
    defined = set()
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        # Handle both POSIX (-P: name type [val size]) and BSD ([addr] type name)
        if len(parts[1]) == 1 and parts[1].isalpha():
            sym, kind = parts[0], parts[1]
        elif len(parts) >= 3 and len(parts[1]) == 1:
            sym, kind = parts[2], parts[1]
        elif len(parts) >= 2 and len(parts[0]) == 1:
            sym, kind = parts[1], parts[0]
        else:
            continue
        if kind in ("T", "t", "W", "w"):
            defined.add(strip_symbol(sym))
    return defined


def find_signature_constants(obj_path):
    raw = Path(obj_path).read_bytes()
    found = []
    for name, vals in SIGNATURE_CONSTANTS.items():
        hit = False
        for v in vals:
            if struct.pack("<Q", v) in raw or struct.pack(">Q", v) in raw:
                hit = True
                break
        if hit:
            found.append(name)
    return found


def check_header_guard(cc_cmd, inc_dir):
    with tempfile.TemporaryDirectory() as td:
        out_o = Path(td) / "guard.o"
        cmd = cc_cmd + [
            "-O3", "-ffast-math", "-DRUNNER_PMATH_STRICT_BODIES",
            "-I", str(inc_dir), "-x", "c", "-c", "-", "-o", str(out_o),
        ]
        r = subprocess.run(cmd, input='#include "pmath.h"\nint r6164_guard_probe(void){return 0;}\n',
                           capture_output=True, text=True)
        if r.returncode == 0:
            return "header guard FAILED: compiling pmath.h with -ffast-math -DRUNNER_PMATH_STRICT_BODIES succeeded"
        if "strict pmath bodies" not in r.stderr and "-ffast-math" not in r.stderr:
            return f"header guard failed for an unexpected reason: {r.stderr.strip()[:300]}"
    return None


def check_no_fma_in_pmath(objdump_cmd, pmath_obj):
    if not objdump_cmd:
        return None, "skipped (objdump unavailable)"
    exe = shutil.which(objdump_cmd[0])
    if not exe:
        return None, f"skipped ({objdump_cmd[0]} not found)"
    r = subprocess.run(objdump_cmd + ["-d", str(pmath_obj)], capture_output=True, text=True)
    if r.returncode != 0:
        return f"objdump -d failed on {pmath_obj}: {r.stderr.strip()}", None
    insns = [ln for ln in r.stdout.splitlines() if "\t" in ln]
    if len(insns) < 20:
        return f"objdump -d returned too few instructions ({len(insns)}) on {pmath_obj}", None
    hits = [ln.strip() for ln in insns if FMA_RE.search(ln)]
    if hits:
        return f"{pmath_obj} contains {len(hits)} fused multiply-add instructions (first: {hits[0]})", None
    return None, f"0 FMA across {len(insns)} instructions"


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nm", default="nm")
    ap.add_argument("--cc", required=True)
    ap.add_argument("--pmath-obj", required=True)
    ap.add_argument("--objdump", default="objdump")
    ap.add_argument("--inc-dir", default="src")
    ap.add_argument("objects", nargs="+")
    ns = ap.parse_args(argv)

    pmath_path = os.path.abspath(ns.pmath_obj)
    nm_cmd = ns.nm.split()
    cc_cmd = ns.cc.split()
    objdump_cmd = ns.objdump.split() if ns.objdump else []

    errors = []

    # 1. Negative control: header must refuse __FAST_MATH__ + RUNNER_PMATH_STRICT_BODIES
    guard_err = check_header_guard(cc_cmd, ns.inc_dir)
    if guard_err:
        errors.append(guard_err)

    # 2 & 3. Symbol table + Cody-Waite constant pool across every object
    seen_pmath = False
    other_count = 0
    for obj in ns.objects:
        if not os.path.isfile(obj):
            errors.append(f"object missing: {obj}")
            continue
        is_pmath = os.path.abspath(obj) == pmath_path
        syms = defined_symbols(nm_cmd, obj)
        consts = find_signature_constants(obj)
        if is_pmath:
            seen_pmath = True
            missing_syms = sorted(REQUIRED_SYMBOLS - syms)
            if missing_syms:
                errors.append(f"{obj}: missing expected pmath symbols: {', '.join(missing_syms)}")
            missing_consts = sorted(set(SIGNATURE_CONSTANTS) - set(consts))
            if missing_consts:
                errors.append(f"{obj}: live control failed; missing Cody-Waite constants: {', '.join(missing_consts)}")
        else:
            other_count += 1
            bad_syms = sorted(s for s in syms if FORBIDDEN_SYM_RE.match(s))
            if bad_syms:
                errors.append(f"{obj}: defines pmath symbol(s) outside pmath.o: {', '.join(bad_syms)}")
            if consts:
                errors.append(f"{obj}: contains pmath Cody-Waite constant(s) outside pmath.o: {', '.join(consts)}")

    if not seen_pmath:
        errors.append(f"pmath object {ns.pmath_obj} was not among the {len(ns.objects)} scanned objects")

    # 4. Disassembly: 0 FMA instructions in pmath.o
    fma_err, fma_note = check_no_fma_in_pmath(objdump_cmd, ns.pmath_obj)
    if fma_err:
        errors.append(fma_err)

    if errors:
        print("FAIL: pmath one-copy structural check failed:", file=sys.stderr)
        for e in errors:
            print("  " + e, file=sys.stderr)
        return 1

    print(
        f"pmath-one-copy: ok: {len(REQUIRED_SYMBOLS)} symbols and 3 Cody-Waite constants confined to "
        f"{ns.pmath_obj} ({fma_note}); 0 bodies across {other_count} other objects; "
        f"-ffast-math header guard rejected"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
