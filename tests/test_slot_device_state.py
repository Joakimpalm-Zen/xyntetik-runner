"""A server slot that cannot get its device state ends the start (R3.82.6).

Each --parallel slot after the first allocates its own device instance (its KV,
scratch and state beside the shared weights). Up to 1.24.0 a slot whose instance
could not be allocated fell back to the CPU, the server kept it, and every
request that slot took was answered on the CPU, saying nothing: on an RTX 5060 Ti
with gemma-4-26B at --parallel 8 one request in eight ran there.

The refusal is injected with RUNNER_TEST_GPU_INSTANCE_OOM=K (src/cuda.c,
cuda_alloc_instance): the K-th device instance the process begins has its last
buffer refused as out of memory, without allocating it. Slot 0 is instance 1,
slot N instance N+1.

Both halves of the rule are asserted: the start ends, within a time limit, with
a message that names the slot, what its buffers needed and what was free; and
no request is ever answered, since the port is bound only after the last slot
loads (src/server.c), so every connection is refused until the process is gone.
The edges: a one-slot load whose device init fails runs on the CPU as before;
slot 0 refused with a later slot placed is the same mismatch reversed; every
slot on the CPU by choice is one route and serves. A slot on the device on
another placement (another split, other experts on the host) is another route
and ends the start too: the route compared is the receipt's (model_route_text).

The stub backend (src/gpu_none.c) has no device, so no instance of it can be
refused: these cases need a CUDA device and run in the CUDA gate.
"""
import json
import os
import pathlib
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

# A refused start releases what it loaded and exits; seconds on the gate's
# fixture. An exit that hangs is the fault this guards against in a new place.
EXIT_LIMIT_S = 60


@pytest.fixture(scope="module")
def cuda_runner(runner_bin):
    caps = subprocess.run([runner_bin, "--caps"], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, timeout=60)
    gpu = json.loads(caps.stdout.decode()).get("gpu") or {}
    if gpu.get("backend") != "cuda":
        pytest.skip("needs a CUDA device: the stub backend cannot refuse an instance")
    return runner_bin


@pytest.fixture(scope="module")
def moe_model(tmp_path_factory):
    base = tmp_path_factory.mktemp("slotsmoe") / "m"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-moe.py", str(base)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return pathlib.Path(str(base) + ".moe4.gguf")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    out = tmp_path_factory.mktemp("slots") / "m.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(out)],
                   check=True, stdout=subprocess.DEVNULL)
    return out


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _connects(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _serve(exe, model, port, parallel, oom=None, extra=(), env_extra=None):
    env = dict(os.environ)
    env.pop("RUNNER_TEST_GPU_INSTANCE_OOM", None)
    env.pop("RUNNER_TEST_NO_FILE_ID", None)
    if oom is not None:
        env["RUNNER_TEST_GPU_INSTANCE_OOM"] = str(oom)
    env.update(env_extra or {})
    args = [exe, "-m", str(model), "--serve", "--port", str(port), "-t", "2",
            "--parallel", str(parallel), "-c", "256", *extra]
    return subprocess.Popen(args, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def _refused_start(exe, model, parallel, oom, extra=(), env_extra=None):
    """Start a server whose instance `oom` is refused; return (rc, seconds, stdout,
    stderr, connections seen) once it exits, failing if it outlives EXIT_LIMIT_S."""
    port = _free_port()
    t0 = time.monotonic()
    p = _serve(exe, model, port, parallel, oom=oom, extra=extra, env_extra=env_extra)
    seen = 0
    while p.poll() is None and time.monotonic() - t0 < EXIT_LIMIT_S:
        seen += _connects(port)
        time.sleep(0.05)
    if p.poll() is None:
        p.kill()
        out, err = p.communicate()
        pytest.fail(f"the refused start did not exit within {EXIT_LIMIT_S} s:\n{err[-4000:]}")
    secs = time.monotonic() - t0
    out, err = p.communicate()
    seen += _connects(port)
    return p.returncode, secs, out, err, seen


def _completes(port, deadline_s=120):
    body = json.dumps({"prompt": "the quick brown fox", "max_tokens": 4,
                       "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=deadline_s) as r:
        return r.status


def _served(exe, model, parallel, oom=None, extra=(), env_extra=None):
    """Start a server that must come up; return (status of one completion, stderr)."""
    port = _free_port()
    p = _serve(exe, model, port, parallel, oom=oom, extra=extra, env_extra=env_extra)
    try:
        t0 = time.monotonic()
        while not _connects(port):
            if p.poll() is not None:
                pytest.fail(f"the server exited ({p.returncode}):\n{p.communicate()[1][-4000:]}")
            if time.monotonic() - t0 > 120:
                pytest.fail("the server did not listen within 120 s")
            time.sleep(0.1)
        status = _completes(port)
    finally:
        p.terminate()
        try:
            _, err = p.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
            _, err = p.communicate()
    return status, err


def test_a_slot_without_its_device_state_ends_the_start(cuda_runner, model):
    rc, secs, out, err, seen = _refused_start(cuda_runner, model, parallel=4, oom=3)
    assert rc == 1, err[-4000:]
    assert secs < EXIT_LIMIT_S
    assert "error: slot 2 could not get its device state: its buffers need" in err, err[-4000:]
    assert " MB was free (" in err and ", was refused)" in err, err[-4000:]
    # no request is ever answered: nothing listened, and no slot took one
    assert seen == 0
    assert "server listening" not in out + err
    assert "[slot " not in err


def test_slot_0_refused_and_a_later_slot_placed_ends_the_start(cuda_runner, model):
    rc, secs, out, err, seen = _refused_start(cuda_runner, model, parallel=2, oom=1)
    assert rc == 1, err[-4000:]
    assert "error: slot 1 runs on the device but slot 0 could not get its device state" in err, err[-4000:]
    assert seen == 0 and "server listening" not in out + err


def test_one_slot_whose_device_init_fails_runs_on_the_cpu_as_before(cuda_runner, model):
    # today's behaviour, kept: a load whose device instance is refused says so
    # and runs on the CPU, one route for every request
    status, err = _served(cuda_runner, model, parallel=1, oom=1)
    assert status == 200
    assert "gpu: this instance's device buffers need" in err, err[-4000:]
    assert "error: slot" not in err


def test_every_slot_on_the_cpu_by_choice_serves(cuda_runner, model):
    # --gpu off makes no device instance, so the seam never fires and no slot differs
    status, err = _served(cuda_runner, model, parallel=4, oom=3, extra=("--gpu", "off"))
    assert status == 200
    assert "error: slot" not in err and "device buffers need" not in err


def test_every_slot_on_the_device_serves(cuda_runner, model):
    status, err = _served(cuda_runner, model, parallel=4)
    assert status == 200
    assert "error: slot" not in err and "device buffers need" not in err
    assert "CUDA backend on" in err, err[-4000:]


# A slot on the device but on ANOTHER PLACEMENT is another route too. Slots of a
# file with an identity share one upload, so one placement, by construction; a
# slot without one (RUNNER_TEST_NO_FILE_ID) builds its own. Under --cpu-moe auto
# an init that fails retries with one more expert bank on the host (model.c), so
# refusing slot 1's first instance places it with its experts split differently
# from slot 0's, on the device.
NO_ID = {"RUNNER_TEST_NO_FILE_ID": "1"}


def test_a_slot_on_another_placement_ends_the_start(cuda_runner, moe_model):
    rc, secs, out, err, seen = _refused_start(cuda_runner, moe_model, parallel=2, oom=2,
                                              extra=("--cpu-moe", "auto"), env_extra=NO_ID)
    assert rc == 1, err[-4000:]
    assert "error: slot 1 does not run the route slot 0 runs (layers on the device/layers/MoE layers/" \
           "MoE layers with experts on the host/hot expert slots: slot 0 '" in err, err[-4000:]
    assert seen == 0 and "server listening" not in out + err


def test_slots_without_an_identity_on_one_placement_serve(cuda_runner, moe_model):
    # the control: each slot builds its own upload and they land alike
    status, err = _served(cuda_runner, moe_model, parallel=2, extra=("--cpu-moe", "auto"), env_extra=NO_ID)
    assert status == 200
    assert "error: slot" not in err, err[-4000:]
