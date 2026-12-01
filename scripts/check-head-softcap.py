#!/usr/bin/env python3
"""Check math calls within the final-logit worker and its scalar helper."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path


WORKER = "head_transform_range"
HELPER = "head_scalar_tanh"
VECTOR_TANH = re.compile(r"\b_ZGV\w*tanhf\b")
SCALAR_TANH = re.compile(r"\btanhf\b")
CONTROL = """\
typedef float lanes __attribute__((vector_size(16)));
extern lanes _ZGVbN4v_tanhf(lanes x);
lanes {symbol}(lanes x) {{ return _ZGVbN4v_tanhf(x); }}
"""


def function(path, symbol):
    disassembly = subprocess.check_output(
        ["objdump", "-dr", f"--disassemble={symbol}", str(path)], text=True
    )
    label = re.search(rf"^[0-9a-f]+ <{symbol}>:\n", disassembly, re.MULTILINE)
    if label is None:
        raise ValueError(f"{symbol}: symbol missing")
    body = disassembly[label.end():]
    if VECTOR_TANH.search(body):
        raise ValueError(f"{symbol}: calls vector tanhf")
    return body


def check(path, mode):
    worker = function(path, WORKER)
    if not re.search(rf"\b{HELPER}\b", worker) or SCALAR_TANH.search(worker):
        raise ValueError(f"{WORKER}: must use the scalar helper")
    helper = function(path, HELPER)
    scalar = SCALAR_TANH.search(helper) is not None
    if mode == "libm" and not scalar:
        raise ValueError(f"{HELPER}: has no scalar tanhf call")
    if mode == "portable" and scalar:
        raise ValueError(f"{HELPER}: portable helper calls libm tanhf")


def main():
    path, mode, *compiler = sys.argv[1:]
    if mode not in ("libm", "portable") or not compiler:
        raise SystemExit("usage: check-head-softcap.py OBJECT {libm|portable} CC [CC_ARGS...]")
    with tempfile.TemporaryDirectory() as temp:
        for symbol in (WORKER, HELPER):
            control = Path(temp) / "control.o"
            subprocess.run(
                [*compiler, "-O3", "-x", "c", "-c", "-o", str(control), "-"],
                input=CONTROL.format(symbol=symbol), text=True, check=True,
            )
            try:
                function(control, symbol)
            except ValueError as error:
                if str(error) == f"{symbol}: calls vector tanhf":
                    continue
                raise
            raise SystemExit(f"head softcap gate accepted the vector-call control for {symbol}")
    try:
        check(path, mode)
    except ValueError as error:
        raise SystemExit(f"{path}: {error}") from None
    print(f"head softcap ({mode}): scalar helper; vector-call controls rejected")


if __name__ == "__main__":
    main()
