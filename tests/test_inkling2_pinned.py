"""R4.48.47.3 (a4): the CUDA route's copies through a pinned staging buffer made at load, on a CUDA host.

Every download of the serving path, and every upload of 16 KiB or more, goes through one page-locked host buffer the
load makes (the largest download a decode makes). The bytes copied are the same, so the rows are the same. If the
driver refuses the buffer (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_PIN_FAIL=1 says it did), the copies stay in pageable
memory as before, the load says so once, and every row is the same as with the buffer.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling2_tiny import _kvs, _tensors, _write  # noqa: E402

NOTE = "no pinned staging on"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return _write(tmp_path_factory.mktemp("ink2pin") / "tiny.gguf", _kvs(), _tensors())


def _run(runner_bin, model, rows, extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_INKLING2_")}
    env.update({"RUNNER_INKLING2_CUDA": "1", "RUNNER_INKLING2_ROWS": str(rows)}, **(extra or {}))
    return subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", "256", "-b", "16", "--kv", "q8",
                           "-p", "the quick brown fox jumps over the lazy dog", "-n", "12", "--temp", "0"],
                          capture_output=True, encoding="utf-8", errors="replace", env=env, timeout=600)


def test_a_refused_pinned_staging_keeps_the_copies_pageable_and_the_rows(runner_bin, tiny, tmp_path):
    a = _run(runner_bin, tiny, tmp_path / "pinned.f32")
    if "inkling2_loop: the weights on CUDA" not in a.stderr:
        pytest.skip("no CUDA device here")
    b = _run(runner_bin, tiny, tmp_path / "pageable.f32", {"RUNNER_INKLING2_CUDA_TEST_PIN_FAIL": "1"})
    assert a.returncode == 0 and b.returncode == 0, (a.stderr[-1500:], b.stderr[-1500:])
    assert NOTE not in a.stderr, a.stderr[-1500:]
    assert b.stderr.count(NOTE) == 1, b.stderr[-1500:]
    assert "its copies stay in pageable memory" in b.stderr, b.stderr[-1500:]
    pa, pb = (tmp_path / "pinned.f32").read_bytes(), (tmp_path / "pageable.f32").read_bytes()
    assert pa and pa == pb, (len(pa), len(pb))
    assert a.stdout == b.stdout
