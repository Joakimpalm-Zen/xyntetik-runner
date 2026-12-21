"""/health and /metrics report the process's physical footprint on macOS
(R6.68.12).

A serve soak on Metal read rss_bytes at 13 to 16 MB while the process's
footprint was 638 MB, 598 MB of it IOAccelerator: the resident size of
MACH_TASK_BASIC_INFO leaves out the GPU driver's memory for the process (Metal
buffers) and falls as the system compresses pages, so a device-memory leak on
Metal was invisible. phys_footprint_bytes is the kernel's phys_footprint
(TASK_VM_INFO), the figure Activity Monitor and footprint(1) show.

Read the same child's kernel ledger through libproc and sum dirty pages in
its IOAccelerator regions. The footprint CLI can wait indefinitely for access
to inspect a process. Neither libproc call needs a debugger. On Linux and
Windows the field is absent because GPU memory is reported separately.
"""
import ctypes
import json
import os
import pathlib
import re
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from _process import RunnerServer, find_runner  # noqa: E402


def _probe(tmp_path):
    lib = tmp_path / "footprint.dylib"
    subprocess.run(["cc", "-dynamiclib", "-Wall", "-Wextra", "-Werror",
                    str(ROOT / "tests" / "footprint_macos.c"), "-o", str(lib)],
                   timeout=60, check=True)
    probe = ctypes.CDLL(str(lib))
    for fn in (probe.kernel_footprint, probe.accelerator_dirty):
        fn.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_uint64))
        fn.restype = ctypes.c_int
    return probe


def _read(fn, pid):
    value = ctypes.c_uint64()
    err = fn(pid, ctypes.byref(value))
    if err:
        raise OSError(err, os.strerror(err), fn.__name__)
    return value.value


def _get(srv, path):
    with urllib.request.urlopen(srv.base_url + path, timeout=30) as r:
        return r.read().decode("utf-8")


def _check_reading(srv, probe, path, on_metal):
    # A driver pool can drain between requests. Bracket each endpoint
    # separately and retry a moving sample instead of widening the bounds.
    pid = srv.proc.pid
    for _ in range(3):
        before = _read(probe.kernel_footprint, pid)
        response = _get(srv, path)
        after = _read(probe.kernel_footprint, pid)
        if abs(before - after) <= 1024 ** 2:
            break
    assert abs(before - after) <= 1024 ** 2, (path, before, after)
    if path == "/health":
        health = json.loads(response)
        assert "rss_bytes" in health
        fp = health.get("phys_footprint_bytes")
    else:
        line = re.search(r"^runner_phys_footprint_bytes (\d+)$", response, re.M)
        assert line, "the gauge is in /metrics"
        fp = int(line.group(1))
    assert isinstance(fp, int) and fp > 0, (path, fp)
    # Allow for transient allocations made while serving the request.
    assert min(before, after) - 1024 ** 2 <= fp <= max(before, after) + 1024 ** 2, (
        path, before, fp, after)
    io = _read(probe.accelerator_dirty, pid)
    if on_metal:
        assert io > 0, "a Metal load holds IOAccelerator memory"
    assert fp >= io * 0.95, (path, fp, io)
    return io


def _exercise(tmp_path, probe, cpu_only=False):
    log = tmp_path / ("cpu.log" if cpu_only else "server.log")
    with RunnerServer(find_runner(str(ROOT)), str(ROOT / "test.gguf"), ctx=256, parallel=1,
                      extra_args=["--gpu", "off"] if cpu_only else (), log_path=str(log)) as srv:
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4,
                           "temperature": 0}).encode()
        req = urllib.request.Request(srv.base_url + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            assert r.status == 200
        if probe is None:
            assert "phys_footprint_bytes" not in json.loads(_get(srv, "/health"))
            assert "runner_phys_footprint_bytes" not in _get(srv, "/metrics")
            return False
        on_metal = "Metal backend" in log.read_text(errors="replace")
        for path in ("/health", "/metrics"):
            io = _check_reading(srv, probe, path, on_metal)
            if cpu_only:
                assert not on_metal and io == 0, (path, io)
        return on_metal


def test_the_physical_footprint_is_reported_where_the_os_has_one(tmp_path):
    probe = _probe(tmp_path) if sys.platform == "darwin" else None
    if _exercise(tmp_path, probe):
        _exercise(tmp_path, probe, cpu_only=True)
