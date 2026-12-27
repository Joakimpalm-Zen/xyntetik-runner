"""Metal memory comes back (R6.17).

Metal's command buffers and encoders are autoreleased, and they retain what they
use. Runner calls Metal from plain C threads, which have no autorelease pool, so
nothing drained them: each load left about 113 MB in the GPU driver until the
process exited, and POST /unload reported a model gone with that memory still
held. Every Objective-C entry point of src/metal.m now drains its own pool.

The leak test reads what THIS server process holds, because the GPU driver's
"In use system memory" (ioreg) covers the whole machine: it failed the test
twice on 2026-11-14 (237 MB "held") while no Metal process of ours ran, moved by
something else on the machine (a browser), and passed each time alone. It stays
in the output as a note. The two figures the test asserts on, after each
/unload, measured over 32 cycles of the fixture:

- the Metal device's currentAllocatedSize, which the server prints after each
  free under RUNNER_TEST_METAL_HELD_AFTER_FREE: flat (0 bytes of growth) on a
  sound build, +1,130,496 bytes when the free path keeps one weight buffer.
  It does NOT see the leak R6.17 fixed (all 14 pools removed: flat at
  1,966,080 bytes while the machine-wide figure grew 124 MB a cycle);
- the process's own footprint (/health phys_footprint_bytes), from the first
  of 32 unloads to the last: at most 20.2 MB of movement on a sound build (the
  GPU driver's pool inside the process, see FOOTPRINT_GROWTH), 55.6 MB with
  the pools removed;
- the KV cache's host allocations (R3.68: one vm_allocate per cache, wrapped by
  per-region no-copy buffers), counted where they are made and freed and
  printed under the same seam: 0 left after every free. Neither figure above
  sees an unload that releases the region buffers but not the allocation under
  them: the device figure does not move, and at -c 256 the touched rows are
  kilobytes, far under the footprint's margin. On a real model that is the
  whole context's reservation leaked per load. Measured with that unload: 2
  allocations (65,536 bytes) more left after each cycle while the device figure
  stayed at 917,504 bytes; on a sound build 0 left after every free.

On the Apple Paravirtual device (the hosted macOS CI runners' GPU, named by the
runner's own "Metal backend on" line) the device figure and the footprint are
printed, not asserted: there they grow by about 1.5 MiB a load with every one
of our objects released, and the growth is the driver's, not ours. Measured on
macos-latest (macOS 26.7.2, AppleParavirtDevice, runs 43673598433 and
43673917267, a throwaway debug/ branch):
- 32 unload cycles: the device figure rose +2 and +1 MiB alternately per free,
  linear to 48 MiB, the footprint with it (14.4 to 39.0 MB over 16);
- every Metal object this process made (each load: 66 length, 34 byte and 5
  no-copy buffers, 144 pipelines, 2 libraries, 5 queues) was counted released
  after every free, and 0 KV host allocations were left;
- created and released alone in a loop: queues, devices, 100 MiB of buffers,
  dispatches and the library compiled from source keep 0 bytes; the library
  with a pipeline for each of its functions keeps about 1.44 MiB a round (8
  rounds, 13.6 MB). Each MTLComputePipelineState we release keeps memory in
  that driver.
On an Apple M1 the same 32 cycles hold 917,504 bytes after every free, and the
footprint stays between 12.32 and 12.65 MB when the machine is short of memory;
with memory to spare the driver's pool takes it up to about 32.8 MB. What is ours is asserted on every
device: the seam reported every free and no KV host allocation outlived its
model. Compiling the pipelines once per process is R3.70.

test_every_entry_point_drains_its_own_pool keeps R6.17 out at the source.
"""
import json
import os
import pathlib
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from _process import RunnerServer, find_runner  # noqa: E402

CYCLES = 32
# The device's held bytes do not move from the first /unload to the last on a
# sound build (one held weight buffer adds 377 KB a cycle).
HELD_GROWTH = 256 * 1024
# The footprint's growth from the first /unload to the last, over 32 cycles.
# It cannot be read over a few unloads: the GPU driver keeps a pool of the
# allocations a process released, INSIDE that process (vmmap: "IOAccelerator
# (graphics)", 1.2 MB after one unload, 17.1 MB after six, with the device
# figure flat and every object of ours released), and it fills and trims that
# pool as the machine's memory allows. On one sound build on one Apple M1 on
# 2026-11-15 the footprint read 12.3 to 12.7 MB flat in the morning; 12.6,
# 18.4, 22.6, 31.0 and then 31.1 to 32.8 MB in the afternoon; and, inside the
# full suite, back and forth between 12.7 and 29.8 MB from one unload to the
# next. The most it moved from a first unload to any later one was 20.2 MB.
# The leak this test exists for does not stop and is not trimmed: without the
# autorelease pools the footprint rose 13.4 to 69.1 MB over the 32 unloads
# (55.6 and 55.9 MB in two runs, about 1.8 MB a cycle). The line sits between.
FOOTPRINT_GROWTH = 32 << 20
SEAM = "RUNNER_TEST_METAL_HELD_AFTER_FREE"

# Every exported function of src/metal.m that sends a message, directly or through
# a helper. Exported functions that send none need no pool.
ENTRY_POINTS = ["gpu_available", "gpu_max_working_set", "gpu_metal_placement", "gpu_init", "gpu_lora_bind", "gpu_lora_unbind",
                "gpu_free", "gpu_forward_batch", "gpu_mtp_run", "gpu_batch_create", "gpu_batch_free", "gpu_batch_decode",
                "gpu_rope_changed", "gpu_kv_reserve", "gpu_kv_rows", "gpu_rope_table_in_use",
                "gpu_ink2_bind", "gpu_ink2_put", "gpu_ink2_test_contract", "gpu_ink2_reserve",
                "gpu_ink2_free", "gpu_ink2_kv_new", "gpu_ink2_kv_free", "gpu_ink2_reserve_attn",
                "gpu_ink2_attn", "gpu_ink2_lin_group", "gpu_ink2_lin_chain", "gpu_qwen4_metal_bind", "gpu_qwen4_metal_dn", "gpu_qwen4_metal_attn", "gpu_qwen4_metal_attn_exact",
                "gpu_qwen4_metal_mm_parts", "gpu_qwen4_metal_lora", "gpu_qwen4_metal_mm_ordered", "gpu_train_init", "gpu_train_nc_mxfp4", "gpu_train_mm", "gpu_train_ple_mm",
                "gpu_train_ink2_place", "gpu_train_ink2_rows", "gpu_train_ink2_mvT", "gpu_train_ink2_demote",
                "gpu_ink2_lora", "gpu_ink2_lora_pair_new", "gpu_ink2_lora_pair_free",
                "gpu_qwen4_metal_forward_batch", "gpu_qwen4_metal_head_rows",
                "gpu_ink2_experts", "gpu_ink2_msg_steps", "gpu_ink2_route_experts",
                "gpu_ink2_test_route", "gpu_ink2_test_ptanh", "gpu_ink2_test_pexpf",
                "gpu_ink2_test_swiglu", "gpu_ink2_test_scaled_clip", "gpu_ink2_test_rms_rows",
                "gpu_ink2_test_depth_attn", "gpu_ink2_test_depth_attn_ix", "gpu_ink2_test_short_conv",
                "gpu_ink2_test_add_softcap", "gpu_ink2_attn_block", "gpu_ink2_kv_post_init",
                "gpu_ink2_step", "gpu_ink2_prompt", "gpu_ink2_test_kv_store_q8", "gpu_ink2_kv_verify_enable",
                "gpu_nc_max_buffer_bytes",
                "gpu_nc_attach_weights", "gpu_nc_detach_weights",
                "gpu_nc_open", "gpu_nc_close", "gpu_nc_alloc", "gpu_nc_free_ptr", "gpu_nc_launch", "gpu_nc_lora_apply",
                "gpu_nc_htod", "gpu_nc_dtoh", "gpu_nc_dtod_async", "gpu_nc_memset_zero", "gpu_nc_sync", "gpu_nc_submit"]


def _body(source, name):
    m = re.search(r"^[a-z][^\n;]*\b" + name + r"\([^;{]*\{", source, re.M)
    assert m, name
    depth, i = 1, m.end()
    while depth:
        depth += {"{": 1, "}": -1}.get(source[i], 0)
        i += 1
    return source[m.end():i]


def test_every_entry_point_drains_its_own_pool():
    source = (ROOT / "src" / "metal.m").read_text(encoding="utf-8")
    bare = [n for n in ENTRY_POINTS if not _body(source, n).lstrip().startswith("@autoreleasepool")]
    assert bare == []


def test_no_exported_function_sends_a_message_outside_the_list():
    source = (ROOT / "src" / "metal.m").read_text(encoding="utf-8")
    exported = re.findall(r"^(?!static)[a-z][\w \*]*?\b(gpu_\w+)\([^;{]*\{", source, re.M)
    send = re.compile(r"\[\s*[A-Za-z_][\w\->\.]*\s+[a-zA-Z]")
    strays = [n for n in exported if n not in ENTRY_POINTS and send.search(_body(source, n))]
    assert strays == []


def _driver_mb():
    """The machine-wide GPU driver figure, a note only (None without ioreg)."""
    if not shutil.which("ioreg"):
        return None
    out = subprocess.run(["ioreg", "-rc", "AGXAccelerator", "-d1"], capture_output=True, text=True).stdout
    m = re.search(r'"In use system memory"=(\d+)', out)
    return int(m.group(1)) >> 20 if m else None


@pytest.mark.skipif(sys.platform != "darwin", reason="the Metal device and the macOS footprint")
def test_this_process_returns_its_memory_across_unload(tmp_path):
    model = ROOT / "test.gguf"
    assert model.exists(), "build the generated fixture with make test.gguf"
    log = tmp_path / "server.log"
    with RunnerServer(find_runner(str(ROOT)), f"a={model},b={model}", ctx=256, parallel=1,
                      log_path=str(log), env={SEAM: "1"}) as srv:
        machine0 = _driver_mb()
        body = json.dumps({"model": "a", "messages": [{"role": "user", "content": "hi"}],
                           "max_tokens": 4, "temperature": 0}).encode()
        footprint = []
        for _ in range(CYCLES):
            urllib.request.urlopen(urllib.request.Request(
                srv.base_url + "/v1/chat/completions", data=body,
                headers={"Content-Type": "application/json"}), timeout=60).read()
            urllib.request.urlopen(urllib.request.Request(srv.base_url + "/unload", data=b""), timeout=10).read()
            time.sleep(0.3)
            health = json.loads(urllib.request.urlopen(srv.base_url + "/health", timeout=10).read())
            footprint.append(health["phys_footprint_bytes"])
        machine = _driver_mb()
        text = log.read_text(errors="replace")
    if "Metal backend" not in text:
        pytest.skip("this host served on the CPU")
    # the device by the runner's own line, not by an environment guess
    devices = set(re.findall(r"Metal backend on ([^(\n]+?) \(", text))
    paravirtual = any(d.startswith("Apple Paravirtual device") for d in devices)
    held = [int(x) for x in re.findall(r"the Metal device holds (\d+) bytes after the model is freed", text)]
    # live: the seam reported at every free, or the assertion below says nothing
    assert len(held) >= CYCLES, f"the seam reported {len(held)} frees for {CYCLES} unloads"
    held = held[-CYCLES:]
    kv = [(int(n), int(b), int(made)) for n, b, made in re.findall(
        r"(\d+) KV host allocations \((\d+) bytes\) remain after the model is freed, of (\d+) made", text)]
    assert len(kv) >= CYCLES, f"the KV host count reported {len(kv)} frees for {CYCLES} unloads"
    kv = kv[-CYCLES:]
    print(f"note: device bytes after each free {held}; KV host allocations left, bytes, made {kv}")
    # live: every load made its allocations, so the count below is of something
    assert all(b[2] > a[2] for a, b in zip(kv, kv[1:])), f"no KV host allocation was counted between frees: {kv}"
    assert all(n == 0 and b == 0 for n, b, _ in kv), \
        f"KV host allocations outlived the model they belonged to (count, bytes, made): {kv}"
    if machine is not None and machine0 is not None:
        print(f"note: the machine-wide GPU driver figure moved {machine - machine0} MB across the cycles "
              "(every process on the machine counts there; not asserted)")
    if paravirtual:
        # the driver keeps memory for each pipeline we release (docstring): print the
        # run-varying figures and skip with fixed text rather than silently passing
        # without running the HELD_GROWTH / FOOTPRINT_GROWTH assertions (R6.152.10)
        print(f"note: {sorted(devices)}: the device figure grew {held[-1] - held[0]} B and the footprint "
              f"{footprint[-1] - footprint[0]} B across {CYCLES} unloads, the driver's (not asserted here)")
        pytest.skip("paravirtual Metal device: driver keeps released pipeline memory")
    assert held[-1] - held[0] < HELD_GROWTH, \
        f"this process's Metal device holds {held[-1] - held[0]} more bytes after {CYCLES} unloads: {held}"
    assert footprint[-1] - footprint[0] < FOOTPRINT_GROWTH, \
        f"this process's footprint grew {footprint[-1] - footprint[0]} bytes across {CYCLES} unloads: {footprint}"


@pytest.mark.skipif(
    sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0] or 0) < 15,
    reason="the hybrid Metal libraries require macOS 15 or later",
)
def test_inkling2_metal_fit_reports_cpu_when_device_budget_is_too_small(runner_bin, tmp_path, monkeypatch):
    from inkling2_tiny import _kvs, _tensors, _write

    model = _write(tmp_path / "toy.gguf", _kvs(), _tensors(dense="bf16"))
    for name in ("RUNNER_INKLING2_CUDA", "RUNNER_INKLING2_METAL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RUNNER_INKLING2_CUDA_TEST_FREE", "1")
    args = [runner_bin, "-m", model, "--gpu", "auto", "-c", "128", "-b", "8", "-t", "2", "--kv", "f32"]
    fit = subprocess.run([*args, "--info", "fit", "--format", "json"], capture_output=True, timeout=60)
    data = json.loads(fit.stdout)
    placement = data["plans"]["device"]["placement"]
    assert placement["mode"] == "cpu" and placement["memory"] == "unified"
    assert placement["device"] and placement["device"] == data["machine"]["gpu"]
    assert data["detail"]["inkling2_loop"]["device"]["placed"] == "cpu"
    assert data["plans"]["host"]["code"] == "fits"
    assert data["plans"]["device"]["code"] == "does_not_fit"
    assert (fit.returncode, data["verdict"]["code"], data["verdict"]["plan"]) == (0, "fits", "host")

    score = subprocess.run([*args, "--score", "-p", "hello world one two three"],
                           capture_output=True, timeout=60)
    assert score.returncode == 0 and json.loads(score.stdout)["logprobs"], score.stderr
    assert b"running on the CPU" in score.stderr, score.stderr


@pytest.mark.skipif(
    sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0] or 0) < 15,
    reason="the hybrid Metal libraries require macOS 15 or later",
)
@pytest.mark.parametrize("family", ["inkling2", "qwen4", "qwen4-cpu-order"])
@pytest.mark.parametrize("fault", [False, True], ids=["healthy", "failed"])
def test_hybrid_metal_returns_its_memory_across_unload(runner_bin, tmp_path, monkeypatch, family, fault):
    monkeypatch.delenv("RUNNER_INKLING2_METAL", raising=False)
    monkeypatch.delenv("RUNNER_QWEN4_METAL", raising=False)
    model = tmp_path / "toy.gguf"
    env = {SEAM: "1"}
    if family == "inkling2":
        from inkling2_tiny import _kvs, _tensors, _write
        _write(model, _kvs(), _tensors(dense="bf16"))
        if fault:
            env["RUNNER_INKLING2_CUDA_TEST_ATTN_FAIL"] = "0"
        banner = "inkling2_loop: the weights on Metal"
    else:
        from test_qwen4_qsa import make
        make(model)
        env["RUNNER_ALLOW_UNVERIFIED_QWEN4"] = "1"
        if family == "qwen4-cpu-order":
            # RUNNER_QWEN4_METAL_CPU_ORDER's twins, both orders built by each load (the prompt a prefill pass, the
            # steps after it native) and released with it
            env["RUNNER_QWEN4_METAL_CPU_ORDER"] = "1"
        if fault:
            env["RUNNER_TEST_METAL_QWEN4_ATTN_FAILURE"] = "command"
        banner = "Qwen4 Metal projections active; Metal attention"
    log = tmp_path / "server.log"
    pattern = r"test: hybrid Metal device (.+) holds (\d+) bytes after release"
    body = json.dumps({"model": "a", "prompt": "hello world one two three four five six",
                       "max_tokens": 4, "temperature": 0}).encode()
    # On a physical Apple GPU the driver settled after three hybrid loads,
    # retaining one extra 256 KiB block across both healthy and failed runs.
    warmup, measured = 3, 8
    held = []
    with RunnerServer(runner_bin, f"a={model},b={model}", ctx=512, env=env,
                      extra_args=["--gpu", "auto", "-b", "8", "-t", "2"], log_path=str(log)) as srv:
        for _ in range(warmup + measured):
            req = urllib.request.Request(srv.base_url + "/v1/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            if fault:
                with pytest.raises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(req, timeout=60).close()
                assert error.value.code == 500
                with error.value as response:
                    assert json.load(response)["error"]["code"] == "device_failed"
            else:
                with urllib.request.urlopen(req, timeout=60) as response:
                    assert json.load(response)["usage"]["completion_tokens"] > 0
            before = len(re.findall(pattern, log.read_text(errors="replace")))
            req = urllib.request.Request(srv.base_url + "/unload", data=b"")
            with urllib.request.urlopen(req, timeout=10) as response:
                assert json.load(response)["status"] == "ok"
            text = log.read_text(errors="replace")
            releases = re.findall(pattern, text)[before:]
            assert releases, text
            if family == "qwen4-cpu-order" and not fault:
                twins = re.findall(r"test: the CPU-order products released (\d+) native and (\d+) batched pipelines",
                                   text)
                assert len(twins) >= len(held) + 1 and all(int(n) > 0 and int(b) > 0 for n, b in twins), twins
            dev, size = releases[-1]
            held.append(int(size))
        assert text.count(banner) >= len(held), text
    if dev.startswith("Apple Paravirtual device"):
        print(f"note: the paravirtual driver retains released pipelines, device bytes after unload {held}")
    else:
        assert max(held[warmup:]) - held[warmup] < HELD_GROWTH, held
