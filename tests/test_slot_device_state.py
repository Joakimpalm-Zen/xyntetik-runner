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
from contextlib import contextmanager
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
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


def _output(log):
    log.seek(0)
    return log.read().decode("utf-8", errors="replace")


@contextmanager
def _serve(exe, model, port, parallel, oom=None, extra=(), env_extra=None):
    env = dict(os.environ)
    env.pop("RUNNER_TEST_GPU_INSTANCE_OOM", None)
    env.pop("RUNNER_TEST_NO_FILE_ID", None)
    if oom is not None:
        env["RUNNER_TEST_GPU_INSTANCE_OOM"] = str(oom)
    env.update(env_extra or {})
    args = [exe, "-m", str(model), "--serve", "--port", str(port), "-t", "2",
            "--parallel", str(parallel), "-c", "256", *extra]
    # We poll the port before reading the logs. An unread pipe can fill
    # before listen() (4 KiB on Windows), blocking the server mid-startup.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        with subprocess.Popen(args, env=env, stdout=out, stderr=err) as p:
            try:
                yield p, out, err
            finally:
                if p.poll() is None:
                    p.kill()


def _refused_start(exe, model, parallel, oom, extra=(), env_extra=None):
    """Start a server whose instance `oom` is refused; return (rc, seconds, stdout,
    stderr, connections seen) once it exits, failing if it outlives EXIT_LIMIT_S."""
    port = _free_port()
    t0 = time.monotonic()
    with _serve(exe, model, port, parallel, oom, extra, env_extra) as (p, out, err):
        seen = 0
        while p.poll() is None and time.monotonic() - t0 < EXIT_LIMIT_S:
            seen += _connects(port)
            time.sleep(0.05)
        if p.poll() is None:
            p.kill()
            p.wait(timeout=10)
            pytest.fail(f"the refused start did not exit within {EXIT_LIMIT_S} s:\n{_output(err)[-4000:]}")
        secs = time.monotonic() - t0
        seen += _connects(port)
        return p.returncode, secs, _output(out), _output(err), seen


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
    with _serve(exe, model, port, parallel, oom, extra, env_extra) as (p, _, err):
        t0 = time.monotonic()
        while not _connects(port):
            if p.poll() is not None:
                pytest.fail(f"the server exited ({p.returncode}):\n{_output(err)[-4000:]}")
            if time.monotonic() - t0 > 120:
                p.kill()
                p.wait(timeout=10)
                pytest.fail(f"the server did not listen within 120 s:\n{_output(err)[-4000:]}")
            time.sleep(0.1)
        status = _completes(port)
        p.terminate()
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=10)
        return status, _output(err)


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


# R3.82.6 PR-B: per-slot driver take vs plan charge across shapes (dense, MoE,
# and partial-split) at --parallel 4. One-sided first: driver take <= charge +
# epsilon, and charge is not above driver take by more than a stated bound.
_AFTER_INST_RE = re.compile(r"vram: after instance buffers\s+free [0-9.]+ GB \((\d+) bytes\)")
_CHARGE_RE = re.compile(
    r"gpu-split: prompt window \d+ columns \([^)]*?; instance ([0-9.]+) MB \+ ([0-9.]+) MB driver allowance\)"
)
_INIT_RAW_ALLOW_RE = re.compile(r"gpu-init: \(shape: [^)]*\braw=(\d+)\s+allow=(\d+)\)")


@pytest.mark.parametrize("shape_id,extra", [
    ("dense-full", ()),
    ("moe-full", ()),
    ("dense-partial", ("--gpu-layers", "1")),
])
def test_per_slot_charge_holds_driver_take_across_shapes(cuda_runner, model, moe_model, shape_id, extra):
    mpath = moe_model if shape_id == "moe-full" else model
    status, err = _served(cuda_runner, mpath, parallel=4, extra=extra,
                          env_extra={"RUNNER_DEBUG_VRAM": "1"})
    assert status == 200
    cm = _CHARGE_RE.search(err)
    assert cm, f"{shape_id}: missing instance charge/allowance line:\n{err[-3000:]}"
    rm = _INIT_RAW_ALLOW_RE.search(err)
    assert rm, f"{shape_id}: missing gpu-init shape raw/allow bytes:\n{err[-3000:]}"
    charge_b = int(rm.group(1)) + int(rm.group(2))
    frees = [int(m.group(1)) for m in _AFTER_INST_RE.finditer(err)]
    assert len(frees) == 4, f"{shape_id}: expected 4 slot probes, got {len(frees)}:\n{err[-3000:]}"
    # Slots 1..3 share the resident weights, so free[0] - free[-1] is the pure
    # driver allocation take across the 3 added slots (driver sub-allocator
    # grabs 2 MiB chunks unevenly per slot, e.g. [4, 0, 0] or [2, 2, 0] MiB).
    # Assert strictly (eps = 0) across all added slots: total_take <= 3 * charge,
    # and per-slot within one driver pool quantum (eps = 4 MiB), plus an upper
    # bound (16 MiB) against bloated charges.
    total_take_b = frees[0] - frees[-1]
    n_added = len(frees) - 1
    assert total_take_b <= n_added * charge_b, (
        f"{shape_id}: total take across {n_added} added slots ({total_take_b} B) "
        f"exceeded {n_added} * charge ({n_added * charge_b} B); frees={frees}"
    )
    eps_b = 4 * 1024 * 1024
    max_over_b = 16 * 1024 * 1024
    for i in range(1, len(frees)):
        take_b = frees[i - 1] - frees[i]
        assert take_b <= charge_b + eps_b, (
            f"{shape_id} slot {i}: driver take {take_b} B exceeded charge "
            f"{charge_b} B + {eps_b} B"
        )
        assert charge_b - take_b <= max_over_b, (
            f"{shape_id} slot {i}: charge {charge_b} B exceeded driver take "
            f"{take_b} B by more than {max_over_b} B"
        )


def test_lazy_lora_oom_refuses_load(cuda_runner, model, tmp_path):
    """R3.82.6 PR-B: a LoRA VRAM allocation failure refuses the load loudly (never serves unadapted)."""
    prefix = tmp_path / "ltest"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(model), str(prefix)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    adapter = tmp_path / "ltest.adapter.gguf"
    env = {**os.environ, "RUNNER_TEST_GPU_LORA_OOM": "1"}
    p = subprocess.run([cuda_runner, "-m", str(model), "--lora", str(adapter),
                        "-p", "hi", "-n", "1", "--temp", "0", "-t", "2"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode != 0, p.stderr[-2000:]
    assert "cannot place the adapter in VRAM" in p.stderr, p.stderr[-2000:]


def test_lazy_mamba_snap_oom_refolds_same_route(cuda_runner, tmp_path):
    """R3.82.6 PR-B: a Mamba verify-checkpoint allocation failure logs and re-folds on the same CUDA route."""
    stem = tmp_path / "mh"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-hybrid.py", str(stem), "--dense"],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    mpath = tmp_path / "mh.gguf"
    base_cmd = [cuda_runner, "-m", str(mpath), "--draft", str(mpath),
                "-p", "the quick brown fox", "-n", "16", "--temp", "0", "-c", "128", "-t", "2"]
    p_ok = subprocess.run(base_cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert p_ok.returncode == 0 and "CUDA backend on" in p_ok.stderr, p_ok.stderr[-2000:]
    env = {**os.environ, "RUNNER_TEST_GPU_MAMBA_SNAP_OOM": "1"}
    p_oom = subprocess.run(base_cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p_oom.returncode == 0, p_oom.stderr[-2000:]
    assert "no room for the verify checkpoints" in p_oom.stderr, p_oom.stderr[-2000:]
    assert "re-folds its kept rows" in p_oom.stderr, p_oom.stderr[-2000:]
    assert p_oom.stdout == p_ok.stdout


@pytest.mark.parametrize("free_mb", [400, 1], ids=["below-512m-margin", "below-kv-claim"])
def test_parallel_startup_does_not_self_wait_on_vram_claim(runner_bin, model, tmp_path, free_mb):
    """R3.82.6 PR-C: --serve --parallel N startup slots must not wait out the
    300 s default --wait-for-vram behind this same server's earlier startup
    slots when free VRAM is below (kv_claim + 512 MiB) or below kv_claim.
    """
    reg_dir = tmp_path / f"vram-{free_mb}"
    reg_dir.mkdir()
    port = _free_port()
    env_extra = {
        "RUNNER_TEST_VRAM_FREE_MB": str(free_mb),
        "RUNNER_VRAM_REGISTRY_DIR": str(reg_dir),
    }
    # Slots load in series. Allow slow device initialization while staying
    # well below the 300 s claim wait this test guards against.
    startup_limit_s = 30
    t0 = time.monotonic()
    with _serve(runner_bin, model, port, parallel=2, extra=("-c", "4096"),
                env_extra=env_extra) as (p, _, err):
        deadline = t0 + startup_limit_s
        ready = False
        while time.monotonic() < deadline and p.poll() is None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as r:
                    if r.status == 200 and '"status":"ok"' in r.read().decode():
                        ready = True
                        break
            except Exception:
                time.sleep(0.05)
        elapsed = time.monotonic() - t0
        if not ready:
            p.kill()
            p.wait(timeout=10)
            pytest.fail(
                f"free_mb={free_mb}: --serve --parallel 2 did not reach /health "
                f"within {startup_limit_s}s (elapsed={elapsed:.2f}s, rc={p.returncode}):\n"
                f"{_output(err)[-2500:]}"
            )
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)
