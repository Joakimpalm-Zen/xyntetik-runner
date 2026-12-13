"""Fixtures shared by every test module in this directory.

`runner_bin` is the built engine at the repository root, or a skip when it is
not built: the one fixture nearly every module here needs, so it is defined
once instead of being pasted into each file. A module that needs a different
binary (a parametrised set, or one that also wants a fixture model) defines
its own and shadows this one.
"""
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def runner_bin():
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    if not exe.exists():
        pytest.skip("runner binary not built")
    return exe


@pytest.fixture(scope="module")
def t3_runner_bin(runner_bin):
    """Use the separately built T3 runner when a release suite supplies it."""
    configured = os.environ.get("RUNNER_TEST_T3_BIN")
    exe = pathlib.Path(configured).resolve() if configured else runner_bin
    version = subprocess.check_output([str(exe), "--version"], text=True, timeout=30)
    if "(t3)" not in version:
        if configured:
            pytest.fail("RUNNER_TEST_T3_BIN must point to a canonical (T3) build")
        pytest.skip("needs a canonical (T3) build: make T3=1 runner")
    return exe


# the release gate (R6.152.8): tests/release_gate_plugin.py; nothing changes without RUNNER_RELEASE_GATE=1
sys.path.insert(0, str(ROOT / "tests"))
pytest_plugins = ["release_gate_plugin"]
