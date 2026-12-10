"""R6.152.8.1: the no-device environment hides the CUDA card, held on a host that has one.

tests/_no_device.py is the one place tests and scripts take a no-device
environment from. A value that did not hide the card would let a "CPU only"
test run with the device visible, as the empty CUDA_VISIBLE_DEVICES did on
Windows (the CUDA driver reads an empty value as unset there): such a test
then passes on nothing, or fails for a reason it does not name. So the
value is checked against the device itself, through runner --caps: with
the card visible the caps name it, and under no_device_env() they name no
GPU.

The absolute anchor is the device: the caps without the environment must
report a CUDA GPU, or the test has nothing to hide and skips (a host with no
CUDA device, a Metal build). On such a host it cannot judge, and its skip is
a platform entry in the release gate's list.

It never un-hides the card. If the caller's environment sets
CUDA_VISIBLE_DEVICES at all, the caller has decided what the suite may see,
and the test skips without touching it: opening the driver on a card someone
hid (a measurement holding it under the lock) is what the lock rule forbids.
That skip is not a release-gate condition, since the gate runs with the card
visible.
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from _no_device import NO_DEVICE_VALUE, no_device_env  # noqa: E402

CUDA = "CUDA_VISIBLE_DEVICES"


@pytest.fixture(scope="module")
def runner_bin():
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    if not exe.exists():
        pytest.skip("runner binary not built")
    return exe


def caps_gpu(runner_bin, env):
    p = subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=120)
    assert p.returncode == 0, p.stderr[-600:]
    return json.loads(p.stdout).get("gpu")


def test_the_no_device_environment_hides_the_cuda_card(runner_bin):
    # Never un-hide the card: a caller that hid it (a make test run with the card hidden, a measurement holding
    # it) is not overruled from inside the suite. The test judges only when the caller left the card visible,
    # as a gated run on a card host does, under the lock.
    if CUDA in os.environ:
        pytest.skip("the caller's environment hides the device; run with the card visible to judge")
    seen = caps_gpu(runner_bin, dict(os.environ))   # the card as the caller left it: the variable unset
    if not seen or seen.get("backend") != "cuda":
        pytest.skip("no CUDA device visible to this build: nothing for the no-device environment to hide")
    hidden = caps_gpu(runner_bin, no_device_env())
    assert hidden is None, (
        f"{CUDA}={NO_DEVICE_VALUE!r} (tests/_no_device.py) left the CUDA device visible to runner --caps: {hidden}")
