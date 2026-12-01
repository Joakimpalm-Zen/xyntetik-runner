"""R4.48.47.4: an IQ4_NL tensor on the device is read only from an even address, on a CUDA host.

Every device read of an IQ4_NL block (the decode body's k_mvseg_iq4_nl, the tile's k_mvsegt_iq4_nl, the dense
product's k_mv_iq4_nl) takes the block's f16 scale as one 2-byte load, which an odd address faults. cuMemAlloc's
addresses are even, and an IQ4_NL tensor's rows and expert stride are multiples of its 18-byte block, so in a load
they always are. TEST-ONLY RUNNER_INKLING2_CUDA_TEST_ODD_IQ4NL=1 puts each IQ4_NL tensor one byte off. The load then
leaves those views on the host and says so once; the forward runs them there with no device error, and its rows are
the rows of the same file with its expert stacks held on the host, byte for byte.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling2_tiny import _kvs, _tensors, _write  # noqa: E402

NOTE = "IQ4_NL tensors at an odd device address stay on the host"


@pytest.fixture(scope="module")
def tiny_iq4nl(tmp_path_factory):
    return _write(tmp_path_factory.mktemp("ink2odd") / "iq4nl.gguf", _kvs(), _tensors(iq4nl_experts=True))


def _run(runner_bin, model, rows, extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_INKLING2_")}
    env.update({"RUNNER_INKLING2_CUDA": "1", "RUNNER_INKLING2_ROWS": str(rows)})
    env.update(extra)
    return subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", "256", "-b", "16", "--kv", "q8",
                           "-p", "the quick brown fox jumps over the lazy dog", "-n", "12", "--temp", "0"],
                          capture_output=True, encoding="utf-8", errors="replace", env=env, timeout=600)


def test_an_odd_iq4nl_address_is_declined_to_the_host(runner_bin, tiny_iq4nl, tmp_path):
    plain = _run(runner_bin, tiny_iq4nl, tmp_path / "plain.f32", {})
    if "inkling2_loop: the weights on CUDA" not in plain.stderr:
        pytest.skip("no CUDA device here")
    assert plain.returncode == 0 and NOTE not in plain.stderr, plain.stderr[-1500:]
    odd = _run(runner_bin, tiny_iq4nl, tmp_path / "odd.f32", {"RUNNER_INKLING2_CUDA_TEST_ODD_IQ4NL": "1"})
    host = _run(runner_bin, tiny_iq4nl, tmp_path / "host.f32", {"RUNNER_INKLING2_CUDA_TEST_HOST_VIEWS": ".mlp.experts."})
    assert odd.returncode == 0 and host.returncode == 0, (odd.stderr[-1500:], host.stderr[-1500:])
    assert odd.stderr.count(NOTE) == 1, odd.stderr[-1500:]
    assert "failed on the device" not in odd.stderr and "device failed" not in odd.stderr, odd.stderr[-1500:]
    a, b = (tmp_path / "odd.f32").read_bytes(), (tmp_path / "host.f32").read_bytes()
    assert a and a == b, (len(a), len(b))
    assert odd.stdout == host.stdout
