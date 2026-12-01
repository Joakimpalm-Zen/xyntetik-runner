"""R4.48.53.1: the device memory the Inkling CUDA route keeps free beyond every term its fit counts, on a CUDA host.

Linux keeps 256 MiB: its driver never moves a process's plain device allocations, so what the route holds once loaded
stays its own. Windows keeps 512 MiB: its driver can move a process's device memory to shared memory.
tests/test_inkling2_fast.c (p) pins both figures on every platform make test runs on. Here the three places a user
reads the figure print the one the build used, read from the build and never written into a string: --info fit's
`dev kept` line, the load line, and the sentence when nothing fits. The fit's own threshold moves with it: the whole
placement fits at exactly its terms with the kept figure, and one byte under it does not.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling2_tiny import _kvs, _tensors, _write  # noqa: E402

CTX = 512
# the figure by hand: 256 MiB and 512 MiB in bytes
KEPT = 268435456 if sys.platform.startswith("linux") else 536870912


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("ink2kept")
    return _write(d / "tiny.gguf", _kvs(), _tensors())


def _env(**extra):
    e = dict(os.environ, RUNNER_INKLING2_CUDA="1")
    e.pop("RUNNER_INKLING2_ROUTE", None)
    for k in ("RUNNER_INKLING2_CUDA_TEST_FREE", "RUNNER_INKLING2_CUDA_TEST_PLACEMENT",
              "RUNNER_INKLING2_CUDA_TEST_HOST_VIEWS", "RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV"):
        e.pop(k, None)
    e.update({k: v for k, v in extra.items() if v is not None})
    return e


def _fit(runner_bin, model, free=None):
    out = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", str(CTX), "-b", "16", "--kv", "q8",
                          "--info", "fit"], capture_output=True, encoding="utf-8", errors="replace",
                         env=_env(RUNNER_INKLING2_CUDA_TEST_FREE=None if free is None else str(free)), timeout=600).stdout
    if "CUDA route:" not in out:
        pytest.skip("no CUDA device here: the device fit is a CUDA host's")
    f = {}
    for k in ("dev weights", "dev small", "dev slots", "dev kept"):
        m = re.search(re.escape(k) + r"\s+[0-9.]+ GiB \((\d+) bytes", out)
        assert m, (k, out)
        f[k] = int(m.group(1))
    f["whole"] = "CUDA route: every weight on the device" in out
    m = re.search(r"; (\d+) expert stacks on the host by the ladder", out)
    f["ladder"] = int(m.group(1)) if m else 0
    return f, out


def _load(runner_bin, model, free=None):
    return subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", str(CTX), "-b", "16", "--kv", "q8",
                           "-p", "hello", "-n", "1", "--temp", "0"], capture_output=True, encoding="utf-8",
                          errors="replace", env=_env(RUNNER_INKLING2_CUDA_TEST_FREE=None if free is None else str(free)),
                          timeout=600)


def test_info_fit_keeps_the_platforms_figure_and_its_threshold_moves_with_it(runner_bin, tiny):
    f, out = _fit(runner_bin, tiny)
    assert f["dev kept"] == KEPT, out
    assert re.search(r"dev kept\s+0\.25 GiB \(268435456 bytes" if KEPT == 268435456 else
                     r"dev kept\s+0\.50 GiB \(536870912 bytes", out), out
    assert f["whole"], out
    base = f["dev weights"] + f["dev small"] + f["dev slots"] + KEPT
    at, out_at = _fit(runner_bin, tiny, free=base)
    assert at["whole"] and at["ladder"] == 0, out_at
    under, out_under = _fit(runner_bin, tiny, free=base - 1)
    assert under["ladder"] == 1, out_under


def test_the_load_line_says_what_it_kept(runner_bin, tiny):
    r = _load(runner_bin, tiny)
    if "inkling2_loop: the weights on CUDA" not in r.stderr:
        pytest.skip("no CUDA device here")
    assert r.returncode == 0, r.stderr[-2000:]
    m = re.search(r"inkling2_loop: the weights on CUDA .*; (\d+) MiB of the device kept free", r.stderr)
    assert m and int(m.group(1)) * 1048576 == KEPT, r.stderr[-2000:]


def test_the_sentence_when_nothing_fits_reads_the_figure(runner_bin, tiny):
    f, _ = _fit(runner_bin, tiny)   # skips on a host with no CUDA device
    r = _load(runner_bin, tiny, free=1)
    assert r.returncode == 0, r.stderr[-2000:]
    m = re.search(r"do not fit the [0-9.]+ GB free on .* with ([0-9.]+) GB kept\), not with its expert stacks", r.stderr)
    assert m and m.group(1) == f"{KEPT / 1e9:.2f}", r.stderr[-2000:]
    assert "running on the CPU" in r.stderr, r.stderr[-2000:]
