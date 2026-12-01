#!/usr/bin/env python3
"""Check the compiler's tanhf calls within the final-logit pool worker."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path


WORKER = "head_transform_range"
VECTOR_TANH = re.compile(r"\b_ZGV\w*tanhf\b")
SCALAR_TANH = re.compile(r"\btanhf\b")
CONTROL = """\
typedef float lanes __attribute__((vector_size(16)));
extern lanes _ZGVbN4v_tanhf(lanes x);
lanes head_transform_range(lanes x) { return _ZGVbN4v_tanhf(x); }
"""


def check(path, mode):
    disassembly = subprocess.check_output(
        ["objdump", "-dr", f"--disassemble={WORKER}", str(path)], text=True
    )
    label = re.search(rf"^[0-9a-f]+ <{WORKER}>:\n", disassembly, re.MULTILINE)
    if label is None:
        return "worker symbol missing"
    body = disassembly[label.end():]
    if VECTOR_TANH.search(body):
        return "worker calls vector tanhf"
    scalar = SCALAR_TANH.search(body) is not None
    if mode == "libm" and not scalar:
        return "worker has no scalar tanhf call"
    if mode == "portable" and scalar:
        return "portable worker calls libm tanhf"
    return None


def main():
    path, mode, *compiler = sys.argv[1:]
    if mode not in ("libm", "portable") or not compiler:
        raise SystemExit("usage: check-head-softcap.py OBJECT {libm|portable} CC [CC_ARGS...]")
    with tempfile.TemporaryDirectory() as temp:
        control = Path(temp) / "control.o"
        subprocess.run(
            [*compiler, "-O3", "-x", "c", "-c", "-o", str(control), "-"],
            input=CONTROL, text=True, check=True,
        )
        if check(control, "libm") != "worker calls vector tanhf":
            raise SystemExit("head softcap gate failed to reject the vector-call control")
    error = check(path, mode)
    if error:
        raise SystemExit(f"{path}: {error}")
    print(f"head softcap ({mode}): scalar worker; vector-call control rejected")


if __name__ == "__main__":
    main()
