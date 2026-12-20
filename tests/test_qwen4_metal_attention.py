"""The Qwen4 route's exact attention on Metal, on make-test-qwen4exp.py's toys.

RUNNER_QWEN4_METAL_CPU_ORDER=1 runs scores and values on the device and softmax on the host.
RUNNER_TEST_QWEN4_ATTN_CHECK=1 (test-only) compares every exact call's output with the CPU's own
attention over the same rows and cache. Covered: head dims 8, 36, 64 and 256 (the f16 dot's scalar, four-wide and
thirty-two-wide paths), solo and chunked, rows past the indexer's top_k (QSA selections, qsa_softmax), the draft head
(--draft mtp), --cpu-moe, the device-only choice, and a failure that fails the step rather than falling back.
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
HEADS = 4   # make-test-qwen4exp.py's attention heads
CHECK = re.compile(r"^qwen4 attention check: calls=(\d+) rows=(\d+) out_differing=(\d+)$", re.M)
DIMS = [8, 36, 64, 256]


def _make(path, **env):
    subprocess.run([sys.executable, ROOT / "scripts/make-test-qwen4exp.py", str(path)], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL, env=dict(os.environ, **env))
    return path


@pytest.fixture(scope="module")
def toys(tmp_path_factory):
    d = tmp_path_factory.mktemp("attention")
    fused = {"QWEN4EXP_TEST_FUSED": "1", "QWEN4EXP_TEST_TOPK": "8"}   # top_k 8: the rows past it take a selection
    out = {f"hd{hd}": _make(d / f"hd{hd}.gguf", QWEN4EXP_TEST_HEAD_DIM=str(hd), **fused) for hd in DIMS}
    out["mtp"] = _make(d / "mtp.gguf", QWEN4EXP_TEST_MTP="1", **fused)
    return out


def _run(runner_bin, model, args, chunked=False, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_")}
    e.update(RUNNER_ALLOW_UNVERIFIED_QWEN4="1", RUNNER_TEST_QWEN4_ATTN_CHECK="1", RUNNER_QWEN4_METAL_CPU_ORDER="1")
    if chunked:
        e["RUNNER_SCORE_CHUNKED"] = "1"
    e.update(env)
    # a toy's generated text is any bytes at all
    p = subprocess.run([str(runner_bin), "-m", str(model), *args, "-c", "256", "-t", "2", "-b", "16"], cwd=ROOT,
                       capture_output=True, text=True, errors="replace", timeout=600, env=e)
    route = next((json.loads(line[len("score: route "):]) for line in p.stderr.splitlines()
                  if line.startswith("score: route ")), None)
    return p, route


def _score(runner_bin, model, chunked=False, extra=(), **env):
    return _run(runner_bin, model, ["--score", "-p", PROMPT, *extra], chunked, **env)


@pytest.mark.parametrize("hd", DIMS)
@pytest.mark.parametrize("chunked", [False, True], ids=["solo", "chunked"])
def test_the_exact_attention_is_the_cpus_own(runner_bin, toys, hd, chunked):
    p, route = _score(runner_bin, toys[f"hd{hd}"], chunked)
    assert p.returncode == 0, p.stderr[-2000:]
    m = CHECK.search(p.stderr)
    assert m, p.stderr[-2000:]
    calls, rows, differing = map(int, m.groups())
    assert calls > 0 and differing == 0, m.group(0)
    k = route["kernels"]
    # the device's tiles and the host's softmaxes, a (row, head) each; the rows past top_k took their selection
    assert k["metal_qwen4_attention_exact"] == k["metal_qwen4_attention"] == calls, k
    assert k["host_qwen4_attn_softmax"] == rows * HEADS and 0 < k["host_qwen4_attn_softmax_qsa"] < rows * HEADS, k
    assert k["host_qwen4_attention"] == 0 and k["host_projections"] == 0, k


def test_the_device_only_attention_stays_a_choice(runner_bin, toys):
    p, route = _score(runner_bin, toys["hd64"], RUNNER_QWEN4_METAL_CPU_ORDER="0")
    assert p.returncode == 0, p.stderr[-2000:]
    k = route["kernels"]
    assert k["metal_qwen4_attention"] > 0 and "metal_qwen4_attention_exact" not in k, k
    assert k["host_qwen4_attention"] == 0 and "qwen4 attention check" not in p.stderr


# "exact" fails the exact path alone, after its scores: the device-only kernel would succeed, so a fallback shows
@pytest.mark.parametrize("fault", ["workspace", "encoder", "command", "exact"])
def test_a_failed_exact_attention_fails_the_step_and_falls_back_to_nothing(runner_bin, toys, fault):
    p, route = _score(runner_bin, toys["hd64"], RUNNER_TEST_METAL_QWEN4_ATTN_FAILURE=fault)
    assert p.returncode != 0, p.stderr[-1500:]
    assert f"error: Qwen4 Metal attention failed at {fault}" in p.stderr, p.stderr[-1500:]
    # neither the device-only kernel nor the host attention took the layer
    assert route is None or (route["kernels"].get("metal_qwen4_attention", 0) == 0 and
                             route["kernels"].get("host_qwen4_attention", 0) == 0), route


def test_a_kv_kind_without_a_cpu_order_twin_is_refused(runner_bin, toys):
    p, route = _score(runner_bin, toys["hd64"], extra=("--kv", "q8"))
    assert p.returncode != 0 and "exact K/V kind" in p.stderr, (p.returncode, p.stderr[-1500:])
    q, _ = _score(runner_bin, toys["hd64"], extra=("--kv", "f32"))
    m = CHECK.search(q.stderr)
    assert q.returncode == 0 and m and int(m.group(3)) == 0, q.stderr[-1500:]


def test_the_draft_heads_attention_is_exact(runner_bin, toys):
    p, _ = _run(runner_bin, toys["mtp"], ["-p", PROMPT, "-n", "16", "--temp", "0", "--draft", "mtp", "--draft-k", "2"],
                RUNNER_QWEN4_METAL="1")
    assert p.returncode == 0, p.stderr[-2000:]
    head = re.search(r"mtp-head: Qwen4 products route: (\d+) runs, (\d+) failed; projections \d+ on Metal, \d+ on the "
                     r"host; block attention (\d+) on Metal, (\d+) on the host", p.stderr)
    assert head and int(head.group(1)) > 0 and int(head.group(2)) == 0, p.stderr[-2000:]
    assert int(head.group(3)) > 0 and int(head.group(4)) == 0, head.group(0)
    m = CHECK.search(p.stderr)
    assert m and int(m.group(1)) > 0 and int(m.group(3)) == 0, p.stderr[-2000:]


@pytest.mark.parametrize("chunked", [False, True], ids=["solo", "chunked"])
def test_the_exact_attention_with_experts_on_the_host(runner_bin, toys, chunked):
    p, route = _score(runner_bin, toys["hd64"], chunked, extra=("--cpu-moe",))
    assert p.returncode == 0, p.stderr[-2000:]
    m = CHECK.search(p.stderr)
    assert m and int(m.group(3)) == 0, p.stderr[-2000:]
    k = route["kernels"]
    assert route["experts_on_host"] > 0 and k["metal_qwen4_attention_exact"] > 0, route
