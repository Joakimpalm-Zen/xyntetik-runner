"""RUNNER_METAL_TIMING=2: the decode microbatch's GPU time by stage (R3.24).

The profile commits and waits at each stage boundary of the Metal decode
microbatch (the --parallel slots that decode together) and prints one line a
step: the total and qkv, attn, o, gate_up, down, head. A single ready slot
takes the microbatch encoder too under the profile, so one slot and N slots
are measured at the same boundaries.

The anchor is the microbatch's own claim, that it is bit-identical to
sequential decode: the profiled server's replies must equal an unprofiled
server's byte for byte, for one slot (which the profile routes through the
microbatch, where the unprofiled server decodes it solo) and for two.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import pathlib
import re
import subprocess
import sys
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from harness import RunnerServer  # noqa: E402

STAGES = ("qkv", "attn", "o", "gate_up", "down", "head")


@pytest.fixture(scope="module")
def runner_bin():
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    if not exe.exists():
        pytest.skip("runner binary not built")
    caps = json.loads(subprocess.run([str(exe), "--caps"], capture_output=True, text=True).stdout)
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("no Metal device")
    return exe


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("mbprof")
    f = d / "wide.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--wide", str(f)],
                   check=True, cwd=ROOT, capture_output=True)
    return f


def _serve(runner_bin, model, tmp_path, timing, n_req, extra_env=None):
    log = tmp_path / f"server-{timing}-{n_req}-{len(extra_env or {})}.log"
    env = {"RUNNER_METAL_TIMING": timing} if timing else {}
    env.update(extra_env or {})

    with RunnerServer(runner_bin, model, ctx=512, parallel=2,
                      log_path=str(log), env=env) as srv:
        def ask(i):
            body = json.dumps({"prompt": f"the quick brown fox {i}", "max_tokens": 12,
                               "temperature": 0, "ignore_eos": True}).encode()
            req = urllib.request.Request(srv.base_url + "/v1/completions", body,
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as reply:
                return json.load(reply)["choices"][0]["text"]

        with ThreadPoolExecutor(max_workers=n_req) as pool:
            out = list(pool.map(ask, range(n_req)))
    return out, log.read_text(errors="replace")


def test_waits_for_the_listener_before_requesting_completions(tmp_path):
    runner = [sys.executable, str(ROOT / "tests" / "fixtures" / "tier_smoke_fake_runner.py")]
    out, _ = _serve(runner, tmp_path / "fake.gguf", tmp_path, None, 2, {
        "FAKE_RUNNER_START_DELAY": "12",
        "FAKE_RUNNER_TEXT": "ready",
    })
    assert out == ["ready", "ready"]


@pytest.mark.parametrize("n_req", [1, 2])
def test_profile_prints_stages_and_keeps_the_bytes(runner_bin, model, tmp_path, n_req):
    plain, _ = _serve(runner_bin, model, tmp_path, None, n_req)
    prof, log = _serve(runner_bin, model, tmp_path, "2", n_req)
    assert prof == plain
    lines = re.findall(r"metal-microbatch n=(\d+) gpu=([\d.]+)ms (.*)", log)
    assert lines, log[-800:]
    widths = {int(n) for n, _, _ in lines}
    # a lone slot is profiled at the same boundaries as two
    assert widths == {1} if n_req == 1 else 2 in widths, widths
    for n, gpu, rest in lines:
        parts = dict(kv.split("=") for kv in rest.split())
        assert tuple(parts) == STAGES
        assert abs(sum(float(v) for v in parts.values()) - float(gpu)) < 1e-2


@pytest.mark.parametrize("nth", ["1", "3"])
def test_a_slot_that_lost_its_gpu_leaves_the_microbatch(runner_bin, model, tmp_path, nth):
    """R6.68.93: a forward that fails at runtime releases its slot's backend,
    after the microbatch was made over every slot. The batch went on taking
    that slot's columns and read its device cache through a NULL backend:
    the server died (SIGSEGV) under two concurrent requests. A sequence
    without its backend now takes no part in a device batch; the step is the
    sequential one, the lost slot on the CPU."""
    plain, _ = _serve(runner_bin, model, tmp_path, None, 2)
    out, log = _serve(runner_bin, model, tmp_path, None, 2,
                      {"RUNNER_METAL_INJECT_FAILURE": nth})
    assert "forward failed at runtime" in log, log[-800:]
    assert out == plain

