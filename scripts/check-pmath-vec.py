#!/usr/bin/env python3
"""The portable exp array loops in src/pmath.c are vectorized, by the compiler's own report (R6.86 / R6.164).

Usage: check-pmath-vec.py --cc CC --source src/pmath.c -- <PMATH_CFLAGS compile arguments>

Since R6.164, portable math lives in ONE strictly compiled object (src/pmath.c,
built with -fno-fast-math -ffp-contract=off -fno-trapping-math
-DRUNNER_PMATH_STRICT_BODIES), and src/softmax.h calls p_expf_sub_arr(). This
check verifies both that:
  1. src/softmax.h still delegates its portable exp loops to p_expf_sub_arr();
  2. compiling src/pmath.c with PMATH_CFLAGS vectorizes both p_expf_arr() and
     p_expf_sub_arr() (by clang's -Rpass=loop-vectorize or gcc's
     -fopt-info-vec-optimized).
"""
import re
import subprocess
import sys

SOFTMAX_CALL = ("src/softmax.h", "p_expf_sub_arr(x, x, mx, n);", 2)

LOOPS = [
    ("p_expf_arr in-place loop", "src/pmath.c",
     "for (int i = 0; i < n; i++) p[i] = p_expf_body(p[i]);", 1, True),
    ("p_expf_arr out-of-place loop", "src/pmath.c",
     "for (int i = 0; i < n; i++) dst[i] = p_expf_body(src[i]);", 1, True),
    ("p_expf_sub_arr in-place loop (softmax, softmax_sink)", "src/pmath.c",
     "for (int i = 0; i < n; i++) p[i] = p_expf_body(p[i] - bias);", 1, True),
    ("p_expf_sub_arr out-of-place loop", "src/pmath.c",
     "for (int i = 0; i < n; i++) dst[i] = p_expf_body(src[i] - bias);", 1, True),
]


def family(cc):
    out = subprocess.run(cc.split() + ["--version"], capture_output=True, text=True).stdout
    if "clang" in out:
        return "clang"
    if re.search(r"\bgcc\b|GCC|Free Software Foundation", out):
        return "gcc"
    return None


def main(argv):
    if "--" not in argv:
        print(__doc__)
        return 2
    i = argv.index("--")
    opts, args = argv[:i], argv[i + 1:]
    cc = opts[opts.index("--cc") + 1]
    if "-DRUNNER_PMATH_STRICT_BODIES" not in args:
        print("FAIL: arguments must carry -DRUNNER_PMATH_STRICT_BODIES (PMATH_CFLAGS)")
        return 1
    if "-ffast-math" in args:
        print("FAIL: src/pmath.c must never be compiled with -ffast-math")
        return 1
    if "-fno-fast-math" not in args or "-ffp-contract=off" not in args:
        print("FAIL: src/pmath.c must be compiled with -fno-fast-math -ffp-contract=off")
        return 1

    sm_path, sm_text, sm_count = SOFTMAX_CALL
    sm_lines = [n for n, ln in enumerate(open(sm_path, encoding="utf-8").read().splitlines(), 1)
                if ln.strip() == sm_text]
    if len(sm_lines) != sm_count:
        print("FAIL: %s: expected %d calls to %s, found %d" % (sm_path, sm_count, sm_text, len(sm_lines)))
        return 1

    fam = family(cc)
    if fam is None:
        print("FAIL: %s is neither clang nor gcc; the check reads only their remarks" % cc)
        return 1
    flags = (["-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize"] if fam == "clang"
             else ["-fopt-info-vec-optimized", "-fopt-info-vec-missed"])
    want = {}
    for what, path, loop, count, required in LOOPS:
        text = open(path, encoding="utf-8").read().split("\n")
        lines = [n for n, ln in enumerate(text, 1) if ln.strip() == loop]
        if len(lines) != count:
            print("FAIL: %s: its loop is on %d line(s) of %s, not %d: %s" % (what, len(lines), path, count, loop))
            return 1
        want[what] = (path, lines, required)
    r = subprocess.run(cc.split() + args + flags, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout + r.stderr)
        print("FAIL: the compile with remarks failed")
        return 1
    at = {}
    for ln in (r.stdout + r.stderr).split("\n"):
        m = re.match(r"^(.*?):(\d+):\d+: (.*)$", ln.replace("\\", "/"))
        if m:
            base = m.group(1).rsplit("/", 1)[-1]
            at.setdefault((base, int(m.group(2))), []).append(m.group(3).strip())
    vec = (re.compile(r"remark: vectorized loop") if fam == "clang"
           else re.compile(r"optimized: +loop vectorized"))
    bad = []
    for what, (path, lines, required) in want.items():
        for n in lines:
            said = at.get((path.rsplit("/", 1)[-1], n), [])
            ok = any(vec.search(s) for s in said)
            print("pmath-vec: %s, %s:%d (%s): %s%s" % (what, path, n, fam, "vectorized" if ok else "NOT vectorized",
                                                       "" if required else " (reported, not required)"))
            for s in sorted(set(said)):
                print("    " + s)
            if required and not ok:
                bad.append("%s at %s:%d" % (what, path, n))
    if bad:
        print("FAIL: these strict pmath array loops are not vectorized:")
        for b in bad:
            print("  " + b)
        return 1
    print("pmath-vec: ok (%s): every strict pmath exp array loop is vectorized (and src/softmax.h calls p_expf_sub_arr)" % fam)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
