"""R6.160: a twin matvec refused at load keeps the bits.

A refusal says the base kernel "serves instead, with the same bits". On a
device where every twin passes its probe the refusal path never runs, so the
test seam RUNNER_TEST_TWIN_REFUSE=<twin> refuses one twin's first shape
without a probe. Under it, on the Q4_K fixture decoded two sequences at a time
(the only way k_mvfc_q4_K is reached), the run prints the seam's line once,
counts one refusal, never runs k_mvfc_q4_K, and its fast arm's logits are the
unforced run's bit for bit. The unforced run is the live control: it must
have run k_mvfc_q4_K, or the comparison would be of a route against itself.

It reads test-mv-tol and test-q4k.gguf from the tree: `make test-gates-core` builds both before it runs this
file, and CI's macos-suite metal-pytest part builds both in its build step.
"""
import os
import pathlib
import platform
import re
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(platform.system() != "Darwin",
                                reason="the load-time twin admission is Metal's")

TWIN = "k_mvfc_q4_K"


def _run(dump, forced):
    env = {k: v for k, v in os.environ.items() if k != "RUNNER_TEST_TWIN_REFUSE"}
    env["RUNNER_METAL_MVG"] = "0"   # Q4_K decode on k_mvf_q4_K, whose batch twin is k_mvfc_q4_K
    if forced:
        env["RUNNER_TEST_TWIN_REFUSE"] = TWIN
    exe = ROOT / ("test-mv-tol.exe" if os.name == "nt" else "test-mv-tol")
    p = subprocess.run([str(exe), "test-q4k.gguf", "--batch", "2",
                        "--expect-refusals", "1" if forced else "0", "--dump", str(dump)],
                       cwd=ROOT, env=env, capture_output=True, text=True, errors="replace", timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    return p


def _fast_kernels(stdout):
    line = next(ln for ln in stdout.splitlines() if ln.strip().startswith("fast kernels run"))
    return dict((k, int(n)) for k, n in re.findall(r"(k_\w+) (\d+)", line))


def test_a_refused_twin_serves_the_base_kernels_bits(tmp_path):
    clean = _run(tmp_path / "clean.bin", forced=False)
    forced = _run(tmp_path / "forced.bin", forced=True)

    assert _fast_kernels(clean.stdout).get(TWIN, 0) > 0, clean.stdout   # the control ran the twin
    assert TWIN not in _fast_kernels(forced.stdout), forced.stdout       # the refused twin never ran
    assert "twin refusals       : 0" in clean.stdout, clean.stdout
    assert "twin refusals       : 1" in forced.stdout, forced.stdout
    assert forced.stderr.count("by the test seam RUNNER_TEST_TWIN_REFUSE") == 1, forced.stderr
    assert clean.stderr.count("RUNNER_TEST_TWIN_REFUSE") == 0, clean.stderr

    a, b = (tmp_path / "clean.bin").read_bytes(), (tmp_path / "forced.bin").read_bytes()
    assert len(a) > 0 and len(a) == len(b)
    assert a == b, "the refused twin's run did not give the twin's logits bit for bit"
