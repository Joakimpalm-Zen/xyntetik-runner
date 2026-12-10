#!/usr/bin/env python3
"""Structural gate for R6.164: portable math bodies live ONLY in strict objects.

Usage:
  check-pmath-one-copy.py --nm NM --cc CC --pmath-obj OBJ [--strict-obj OBJ ...]
                          [--objdump OBJDUMP] [--inc-dir DIR] -- OBJ1 OBJ2 ...

Verifies four invariants on every platform (Linux, macOS, Windows):
  1. Header guard negative control: requesting RUNNER_PMATH_STRICT_BODIES under
     -ffast-math fails to compile with the header's #error.
  2. Symbol table (nm): all 17 exported pmath symbols are defined in pmath.o
     (live control) and ZERO pmath symbols (defined T/t/W/w) exist in any
     non-strict object.
  3. Constants (the object's bytes, and the doubles its AArch64 code builds from
     MOVZ/MOVN/MOVK immediates, which leave no eight-byte copy in the object):
     - pmath.o carries all four unfolded Cody-Waite constants (ln2_hi, ln2_lo,
       pio2_hi, pio2_lo);
     - every other strict object (--strict-obj, e.g. the five Inkling objects)
       that inlines an exp or sincos body keeps BOTH constants of its Cody-Waite
       reduction unfolded (inv_ln2 => ln2_hi & ln2_lo; inv_pio2 => pio2_hi &
       pio2_lo);
     - ZERO non-strict objects carry any pmath Cody-Waite or reduction constant
       (ln2_hi, ln2_lo, pio2_lo, inv_ln2, inv_pio2), catching inlined or
       fast-math-folded bodies even when no symbol is emitted.
  4. Disassembly (when objdump is available):
     - pmath.o contains ZERO fused multiply-add instructions (any precision);
     - every other strict object contains ZERO fused DOUBLE operations
       (explicit single-precision fmaf() is permitted where intended, e.g.
       inkling2_bwd.c, while double contraction in pmath reductions/Horner
       chains is forbidden).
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
# inv_ln2 and inv_pio2 stay present even when -ffast-math folds ln2_hi+ln2_lo or
# drops pio2_lo, so checking them catches fast-math-folded bodies too.
PMATH_CONSTANTS = {
    "ln2_hi":   (0x3FE62E42FEE00000, 0xBFE62E42FEE00000),
    "ln2_lo":   (0x3DEA39EF35793C76, 0xBDEA39EF35793C76),
    "inv_ln2":  (0x3FF71547652B82FE, 0xBFF71547652B82FE),
    "pio2_hi":  (0x3FF921FB54442D18, 0xBFF921FB54442D18),
    "pio2_lo":  (0x3C91A62633145C07, 0xBC91A62633145C07),
    "inv_pio2": (0x3FE45F306DC9C883, 0xBFE45F306DC9C883),
}

# Constants forbidden in any non-strict object (pio2_hi is pi/2, so only the
# pmath-specific split / reciprocal constants are forbidden outside strict objs).
FORBIDDEN_NON_STRICT_CONSTANTS = ("ln2_hi", "ln2_lo", "pio2_lo", "inv_ln2", "inv_pio2")

FMA_ANY_RE = re.compile(
    r"\b(v?fm(?:add|sub|nadd|nsub)(?:132|213|231)?(?:pd|ps|sd|ss)|"
    r"f(?:madd|msub|nmadd|nmsub|mla|mls))\b",
    re.IGNORECASE,
)

FMA_DOUBLE_RE = re.compile(
    r"\b(v?fm(?:add|sub|nadd|nsub)(?:132|213|231)?(?:pd|sd)|"
    r"f(?:madd|msub|nmadd|nmsub)\s+d\d+|"
    r"f(?:mla|mls)\s+v\d+\.2d|"
    r"f(?:madd|msub|nmadd|nmsub)\.d)\b",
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


# An AArch64 move of a 16-bit immediate into a register, as llvm-objdump and GNU
# objdump print it: `mov x9, #0xfee00000` (MOVZ, or MOVN / ORR, printed with the
# whole value), `movz x9, #0xfee0, lsl #16`, `movk x9, #0x2e42, lsl #32`.
_A64_MOVE = re.compile(
    r"\b(mov|movz|movn|movk)\s+([xw])(\d+),\s*#(-?(?:0x[0-9a-f]+|\d+))(?:,\s*lsl\s*#(\d+))?",
    re.IGNORECASE,
)
# a function's first line (`0000000000000478 <_p_expf>:`, `_p_expf:`): register
# contents do not carry across it
_FUNCTION_START = re.compile(r"^(?:[0-9a-f]+ )?<?[\w.$]+>?:\s*$", re.IGNORECASE)


def object_machine(obj_path):
    """The instruction set an object file holds, from its own header: "aarch64",
    "x86_64", or None when the header is none this check knows (Mach-O, ELF,
    COFF)."""
    head = Path(obj_path).read_bytes()[:64]
    if head[:4] in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf"):          # Mach-O 64
        order = "<" if head[:4] == b"\xcf\xfa\xed\xfe" else ">"
        cpu = struct.unpack(order + "I", head[4:8])[0]
        return {0x0100000C: "aarch64", 0x01000007: "x86_64"}.get(cpu)
    if head[:4] == b"\x7fELF" and len(head) >= 20:
        order = "<" if head[5] == 1 else ">"
        machine = struct.unpack(order + "H", head[18:20])[0]
        return {183: "aarch64", 62: "x86_64"}.get(machine)
    if len(head) >= 2:                                                         # COFF (Windows)
        return {0xAA64: "aarch64", 0x8664: "x86_64"}.get(struct.unpack("<H", head[:2])[0])
    return None


_INSN_LINE = re.compile(r"^\s*[0-9a-f]+:\s", re.IGNORECASE)


def immediate_doubles(objdump_cmd, obj_path):
    """The 64-bit values an AArch64 object builds in general registers from
    immediates, read from its disassembly. Returns (values, error).

    Where the compiler keeps a double in a constant pool its eight bytes are in
    the object and the byte search finds them. AArch64 clang more often builds
    the double in a register, 16 bits at a time (MOVZ, then MOVK into the other
    halves, then FMOV to the FP register), and then no eight bytes of it exist
    anywhere in the object: the byte search alone reported pmath.o's Cody-Waite
    constants missing on every Apple Silicon build, and could never see a body
    inlined into a non-strict object. This replays each register's
    MOVZ/MOVN/MOVK run and returns every value the x registers hold along the
    way.

    A disassembler that is missing, exits non-zero or prints no instruction is
    an ERROR naming the object, never an empty set: an empty set would read as
    "no constant built here", the blindness this search exists to remove."""
    tool = objdump_cmd[0] if objdump_cmd else "objdump"
    if not objdump_cmd or not shutil.which(objdump_cmd[0]):
        return set(), (f"{obj_path}: the constant search could not read this AArch64 object: "
                       f"no disassembler ({tool} is not on PATH)")
    r = subprocess.run(objdump_cmd + ["-d", str(obj_path)], capture_output=True, text=True)
    if r.returncode != 0:
        return set(), (f"{obj_path}: the constant search could not read this AArch64 object: "
                       f"{tool} -d exited {r.returncode}: {r.stderr.strip()[:300]}")
    regs, values, insns = {}, set(), 0
    for line in r.stdout.splitlines():
        if _FUNCTION_START.match(line.strip()):
            regs.clear()
            continue
        if _INSN_LINE.match(line):
            insns += 1
        m = _A64_MOVE.search(line)
        if not m:
            continue
        op, kind, reg, imm, shift = m.group(1).lower(), m.group(2).lower(), m.group(3), m.group(4), m.group(5)
        width = 64 if kind == "x" else 32
        mask = (1 << width) - 1
        imm, shift = int(imm, 0), int(shift or 0)
        if op == "movk":
            field = 0xFFFF << shift
            value = (regs.get(reg, 0) & ~field) | ((imm & 0xFFFF) << shift)
        elif op == "movn":
            value = ~(imm << shift)
        else:   # movz, or the `mov` alias printed with its whole (possibly negative) value
            value = imm << shift
        value &= mask
        regs[reg] = value
        if kind == "x":
            values.add(value)
    if not insns:
        return set(), (f"{obj_path}: the constant search could not read this AArch64 object: "
                       f"{tool} -d printed no instruction")
    return values, None


def read_constants(obj_path, objdump_cmd):
    """(constants, how, error) for one object. The OBJECT decides how it is
    read, not the host: an AArch64 object by its bytes and its disassembly
    (immediate_doubles, required); an x86-64 object by its bytes alone, since
    x86-64 compilers keep a double's eight bytes in the object (a constant
    pool, or the imm64 of a movabs), so no disassembly is needed or required.
    An object whose machine this check does not know is an error."""
    machine = object_machine(obj_path)
    if machine == "aarch64":
        imms, err = immediate_doubles(objdump_cmd, obj_path)
        return find_pmath_constants(obj_path, imms), "disassembly", err
    if machine == "x86_64":
        return find_pmath_constants(obj_path), "bytes", None
    return set(), "unknown", (f"{obj_path}: the constant search could not read this object: "
                              f"its header names no machine this check knows (AArch64, x86-64)")


def find_pmath_constants(obj_path, immediates=frozenset()):
    """The pmath constants an object carries: as eight bytes anywhere in it,
    or built from immediates in a register (immediate_doubles)."""
    raw = Path(obj_path).read_bytes()
    found = set()
    for name, vals in PMATH_CONSTANTS.items():
        for v in vals:
            if struct.pack("<Q", v) in raw or struct.pack(">Q", v) in raw or v in immediates:
                found.add(name)
                break
    return found


def check_unfolded_reductions(obj_path, consts, require_all=False):
    errs = []
    if require_all:
        missing = sorted({"ln2_hi", "ln2_lo", "pio2_hi", "pio2_lo"} - consts)
        if missing:
            errs.append(f"{obj_path}: live control failed; missing Cody-Waite constants: {', '.join(missing)}")
        return errs
    if consts & {"inv_ln2", "ln2_hi", "ln2_lo"}:
        missing_exp = sorted({"ln2_hi", "ln2_lo"} - consts)
        if missing_exp:
            errs.append(
                f"{obj_path}: exp Cody-Waite reduction folded (missing {', '.join(missing_exp)} "
                f"while present={sorted(consts & {'inv_ln2', 'ln2_hi', 'ln2_lo'})})"
            )
    if consts & {"inv_pio2", "pio2_hi", "pio2_lo"}:
        if "inv_pio2" in consts or "pio2_lo" in consts:
            missing_sc = sorted({"pio2_hi", "pio2_lo"} - consts)
            if missing_sc:
                errs.append(
                    f"{obj_path}: sincos Cody-Waite reduction folded (missing {', '.join(missing_sc)} "
                    f"while present={sorted(consts & {'inv_pio2', 'pio2_hi', 'pio2_lo'})})"
                )
    return errs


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


def check_no_fma(objdump_cmd, obj_path, double_only=False):
    if not objdump_cmd:
        return None, "skipped (objdump unavailable)"
    exe = shutil.which(objdump_cmd[0])
    if not exe:
        return None, f"skipped ({objdump_cmd[0]} not found)"
    r = subprocess.run(objdump_cmd + ["-d", str(obj_path)], capture_output=True, text=True)
    if r.returncode != 0:
        return f"objdump -d failed on {obj_path}: {r.stderr.strip()}", None
    insns = [ln for ln in r.stdout.splitlines() if "\t" in ln]
    pat = FMA_DOUBLE_RE if double_only else FMA_ANY_RE
    kind = "fused double" if double_only else "FMA"
    hits = [ln.strip() for ln in insns if pat.search(ln)]
    if hits:
        return f"{obj_path} contains {len(hits)} {kind} instructions (first: {hits[0]})", None
    return None, f"0 {kind} across {len(insns)} insns"


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nm", default="nm")
    ap.add_argument("--cc", required=True)
    ap.add_argument("--pmath-obj", required=True)
    ap.add_argument("--strict-obj", action="append", default=[],
                    help="additional object built with -DRUNNER_PMATH_STRICT_BODIES (e.g. Inkling objects)")
    ap.add_argument("--objdump", default="objdump")
    ap.add_argument("--inc-dir", default="src")
    ap.add_argument("objects", nargs="+")
    ns = ap.parse_args(argv)

    pmath_path = os.path.abspath(ns.pmath_obj)
    extra_strict_paths = {os.path.abspath(p) for p in ns.strict_obj}
    strict_paths = {pmath_path} | extra_strict_paths
    nm_cmd = ns.nm.split()
    cc_cmd = ns.cc.split()
    objdump_cmd = ns.objdump.split() if ns.objdump else []

    errors = []
    read_by = {}

    # 1. Negative control: header must refuse __FAST_MATH__ + RUNNER_PMATH_STRICT_BODIES
    guard_err = check_header_guard(cc_cmd, ns.inc_dir)
    if guard_err:
        errors.append(guard_err)

    # 2, 3, 4. Symbol table, Cody-Waite constant pool, and disassembly across every object
    seen_strict = set()
    strict_with_bodies = 0
    other_count = 0
    pmath_fma_note = ""
    strict_fma_checked = 0

    for obj in ns.objects:
        if not os.path.isfile(obj):
            errors.append(f"object missing: {obj}")
            continue
        abs_obj = os.path.abspath(obj)
        syms = defined_symbols(nm_cmd, obj)
        consts, how, read_err = read_constants(obj, objdump_cmd)
        read_by[how] = read_by.get(how, 0) + 1
        if read_err:
            errors.append(read_err)

        if abs_obj == pmath_path:
            seen_strict.add(abs_obj)
            missing_syms = sorted(REQUIRED_SYMBOLS - syms)
            if missing_syms:
                errors.append(f"{obj}: missing expected pmath symbols: {', '.join(missing_syms)}")
            errors.extend(check_unfolded_reductions(obj, consts, require_all=True))
            fma_err, pmath_fma_note = check_no_fma(objdump_cmd, obj, double_only=False)
            if fma_err:
                errors.append(fma_err)
            strict_fma_checked += 1
        elif abs_obj in extra_strict_paths:
            seen_strict.add(abs_obj)
            if consts & set(FORBIDDEN_NON_STRICT_CONSTANTS):
                strict_with_bodies += 1
            errors.extend(check_unfolded_reductions(obj, consts, require_all=False))
            fma_err, _ = check_no_fma(objdump_cmd, obj, double_only=True)
            if fma_err:
                errors.append(fma_err)
            strict_fma_checked += 1
        else:
            other_count += 1
            bad_syms = sorted(s for s in syms if FORBIDDEN_SYM_RE.match(s))
            if bad_syms:
                errors.append(f"{obj}: defines pmath symbol(s) outside strict objects: {', '.join(bad_syms)}")
            bad_consts = sorted(consts & set(FORBIDDEN_NON_STRICT_CONSTANTS))
            if bad_consts:
                errors.append(f"{obj}: contains pmath reduction constant(s) outside strict objects: {', '.join(bad_consts)}")

    missing_strict = sorted(strict_paths - seen_strict)
    if missing_strict:
        errors.append(f"strict object(s) not among the {len(ns.objects)} scanned objects: {', '.join(missing_strict)}")

    if errors:
        print("FAIL: pmath strict-objects structural check failed:", file=sys.stderr)
        for e in errors:
            print("  " + e, file=sys.stderr)
        return 1

    print(
        f"pmath-one-copy: ok: {len(REQUIRED_SYMBOLS)} symbols and unfolded Cody-Waite reductions in "
        f"{ns.pmath_obj} ({pmath_fma_note}) + {len(extra_strict_paths)} strict objects "
        f"({strict_with_bodies} with inline pmath bodies, 0 fused double ops across all {strict_fma_checked} strict objects); "
        f"0 bodies across {other_count} non-strict objects; constants read by disassembly in "
        f"{read_by.get('disassembly', 0)} objects, by bytes alone in {read_by.get('bytes', 0)}; "
        f"-ffast-math header guard rejected"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
