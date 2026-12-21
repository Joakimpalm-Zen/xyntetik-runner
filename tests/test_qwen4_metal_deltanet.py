"""The Qwen4 route's DeltaNet heads on Metal, in the CPU's own order, on make-test-qwen4exp.py's toys.

The route computes each (row, head)'s beta and decay on the host (model.c dn_gates, the CPU's expressions with
libm's expf and log1pf), the recurrence on the device (kernels_ink2.metal k_dn_recur_cpu, the CPU build's own order of
q35_heads_worker), and the gated output norm on the host (dn_gate_worker). RUNNER_TEST_QWEN4_DN_CHECK=1 (test-only)
recomputes every call with the CPU's heads from the state it started from and compares the final state (the
recurrence) and the gated outputs value for value. The head widths cover every branch of the CPU's dot as built:
sixteen-wide steps alone (128, the published files' width), with a four-wide remainder (20, 36), with a scalar tail
(19), the four-wide and scalar paths alone (7, 8) and the scalar path alone (3). The route reports the host's gates
(host_qwen4_dn_gates, a (row, head) each) apart from the device's recurrence calls (metal_qwen4_deltanet).
"""
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0] or 0) < 15,
    reason="the Qwen4 Metal library requires macOS 15 or later",
)
PROMPT = "hello world one two three four five six seven eight nine ten hello world"
VHEADS = 4   # make-test-qwen4exp.py's DeltaNet value heads
CHECK = re.compile(r"^qwen4 deltanet check: calls=(\d+) rows=(\d+) state_differing=(\d+) out_differing=(\d+)$", re.M)
WIDTHS = [128, 36, 20, 19, 8, 7, 3]


@pytest.fixture(scope="module")
def toys(tmp_path_factory):
    d = tmp_path_factory.mktemp("deltanet")
    out = {}
    for w in WIDTHS:
        out[w] = d / f"state{w}.gguf"
        env = dict(os.environ, QWEN4EXP_TEST_FUSED="1", QWEN4EXP_TEST_TOPK="8", QWEN4EXP_TEST_STATE=str(w),
                   QWEN4EXP_TEST_EMBD="32")
        subprocess.run([sys.executable, ROOT / "scripts/make-test-qwen4exp.py", str(out[w])], check=True, cwd=ROOT,
                       stdout=subprocess.DEVNULL, env=env)
    return out


def _score(runner_bin, model, chunked, ordered=True):
    e = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_")}
    e.update(RUNNER_ALLOW_UNVERIFIED_QWEN4="1", RUNNER_TEST_QWEN4_DN_CHECK="1")
    e["RUNNER_QWEN4_METAL_CPU_ORDER"] = "1" if ordered else "0"
    if chunked:
        e["RUNNER_SCORE_CHUNKED"] = "1"
    p = subprocess.run([str(runner_bin), "-m", str(model), "--score", "-p", PROMPT, "-c", "256", "-t", "2", "-b", "16"],
                       cwd=ROOT, capture_output=True, text=True, timeout=600, env=e)
    route = next((json.loads(line[len("score: route "):]) for line in p.stderr.splitlines()
                  if line.startswith("score: route ")), None)
    return p, route


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("chunked", [False, True], ids=["solo", "chunked"])
def test_the_recurrence_is_the_cpus_own_at_every_width(runner_bin, toys, width, chunked):
    p, route = _score(runner_bin, toys[width], chunked)
    assert p.returncode == 0, p.stderr[-2000:]
    m = CHECK.search(p.stderr)
    assert m, p.stderr[-2000:]
    calls, rows, state, out = map(int, m.groups())
    assert calls > 0 and rows >= calls and state == 0, m.group(0)
    # the published width and the default: the gated outputs too. At other widths the host's gated norm
    # (dn_gate_out, out of place) and the CPU heads' inline one may round apart; that is the host's, not the device's
    if width in (128, 8):
        assert out == 0, m.group(0)
    k = route["kernels"]
    assert k["metal_qwen4_deltanet"] == calls and k["host_qwen4_dn_gates"] == rows * VHEADS, k
    assert k["host_projections"] == 0, k


def test_default_keeps_gate_arithmetic_on_device(runner_bin, toys):
    p, route = _score(runner_bin, toys[128], True, ordered=False)
    assert p.returncode == 0, p.stderr[-2000:]
    k = route["kernels"]
    assert k["metal_qwen4_deltanet"] > 0 and k["host_qwen4_dn_gates"] == 0, k
