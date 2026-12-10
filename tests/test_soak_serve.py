"""The serve soak, run small against the fixture model.

Two things are held here. The instrument: every phase of scripts/soak-serve.py
runs and reports through its public interface, the command line and the JSON
report. And the server, on the paths the soak walks: a greedy reply repeats,
a cancel in each of the four ways leaves the server idle and answering the
same, the context limit is refused with a 400 that names it, and concurrent
clients get the replies they got alone.

No absolute anchor of its own: the replies of a random-weight fixture are
compared with themselves. The anchors are the HTTP statuses the manual
documents (400 context_length_exceeded, 409 for a cancelled request).
"""
import http.server
import importlib.util
import json
import os
import pathlib
import socket
import stat
import subprocess
import sys
import threading

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from _no_device import no_device_env  # noqa: E402
RUNNER = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
MODEL = ROOT / "test.gguf"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def soak(tmp_path, *extra):
    cmd = [sys.executable, str(ROOT / "scripts" / "soak-serve.py"),
           "--runner", str(RUNNER), "--model", str(MODEL), "--port", str(free_port()),
           "--workdir", str(tmp_path), "--filler-base", "3", "--filler-vocab", "20",
           "--cycles", "8", "--cancels", "2", "--clients", "4",
           "--concurrent-seconds", "2", "--cancel-prompt-tokens", "96",
           # the fixture prefills in microseconds: a small batch and the test
           # hooks give a cancel something to land in
           "--server-arg=-b", "--server-arg=8",
           "--server-env", "RUNNER_TEST_PREFILL_DELAY_MS=40",
           "--server-env", "RUNNER_TEST_STEP_DELAY_MS=5", *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    report = json.loads((tmp_path / "report.json").read_text())
    return p, report


@pytest.mark.skipif(not RUNNER.exists() or not MODEL.exists(),
                    reason="runner or test.gguf not built")
def test_the_soak_runs_every_phase_clean_on_the_fixture(tmp_path):
    p, r = soak(tmp_path)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    assert r["findings"] == []
    ph = r["phases"]
    assert ph["identity"]["cycles"] == 8 and ph["identity"]["mismatches"] == 0
    c = ph["cancel"]["counts"]
    # each kind was sent, and cancels by id landed while the request ran
    assert c["close_prefill"] == 2 and c["close_decode"] == 2
    assert c["id_prefill"] >= 1 and c["id_decode"] >= 1
    limit = {row["case"]: row for row in ph["limit"]}
    assert limit["one token over"]["status"] == 400
    assert limit["one token over"]["code"] == "context_length_exceeded"
    assert limit["one under, one token asked"]["status"] == 200
    run_in = limit["generation runs into the window"]
    assert run_in["status"] == 200 and run_in["completion_tokens"] <= 8
    conc = ph["concurrent"]
    assert conc["requests"] > 0 and conc["mismatch"] == 0 and conc["invalid"] == 0
    assert set(conc["status"]) == {"200"}


@pytest.mark.skipif(not RUNNER.exists() or not MODEL.exists(),
                    reason="runner or test.gguf not built")
def test_a_cancel_phase_that_lands_nothing_is_a_finding(tmp_path):
    """The negative control: a soak that cannot fail proves nothing. With a
    delay longer than the request, no cancel by id can land mid-prefill, and
    the soak must say the phase measured nothing instead of passing."""
    p, r = soak(tmp_path, "--skip", "identity", "--skip", "limit", "--skip", "concurrent",
                "--cancels", "1", "--cancel-delay", "6")
    assert p.returncode == 1
    assert r["phases"]["cancel"]["counts"]["id_prefill"] == 0
    assert any("measured nothing" in f["what"] for f in r["findings"])


def test_device_memory_is_read_from_the_plain_table_when_the_queries_refuse():
    """A MIG slice answers nvidia-smi CSV queries "[Insufficient Permissions]".
    The plain table still carries per-process rows; parse_smi_table must read
    ONLY the requested pid's own row and never fall back to device totals."""
    spec = importlib.util.spec_from_file_location("soak_serve", ROOT / "scripts" / "soak-serve.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    table = """
|   0  NVIDIA GPU                     On  |   00000000:01:00.0 Off |                   On |
|=========================================+========================+======================|
|  0    3   0   0  |              81MiB / 24192MiB    | 14      0 |  1   0    0    0    0 |
|                  |              12MiB /  8317MiB    |           |                       |
| Processes:                                                                              |
|    0    3    0             4242      C   ./runner                                 118MiB |
|    0    3    0             7777      C   ./other                                  512MiB |
"""
    assert mod.parse_smi_table(table, "4242") == 118      # the server's own row
    assert mod.parse_smi_table(table, "999") is None      # absent pid: never device total
    assert mod.parse_smi_table(table, "3") is None        # GI column must not match as pid
    assert mod.parse_smi_table(table) is None             # no pid: never device total
    assert mod.parse_smi_table("[Insufficient Permissions], [Insufficient Permissions]") is None
    # Windows WDDM reports N/A for per-process memory
    win_table = "|    0   N/A  N/A     4242      C   C:\\runner.exe                     N/A |"
    assert mod.parse_smi_table(win_table, "4242") is None
    # Older nvidia-smi format without GI/CI columns, and multi-GPU sum for one pid
    multi = (
        "|    0     4242      C   ./runner                                   100MiB |\n"
        "|    1     4242      C   ./runner                                   200MiB |\n"
    )
    assert mod.parse_smi_table(multi, "4242") == 300


@pytest.mark.skipif(not RUNNER.exists() or not MODEL.exists(),
                    reason="runner or test.gguf not built")
def test_the_swap_phase_holds_each_model_to_its_fresh_reply(tmp_path):
    """Two models alternated: every reply equals the one a fresh process gave
    for that model, and memory is compared between readings that hold the
    same model (the first run on a real pair reported the two models' size
    difference as growth)."""
    second = tmp_path / "second.gguf"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make-test-model.py"), str(second)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    p, r = soak(tmp_path, "--model2", str(second), "--swaps", "12",
                "--skip", "identity", "--skip", "cancel", "--skip", "limit",
                "--skip", "concurrent")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-1000:]
    mem = r["phases"]["swap"]["memory"]
    assert set(mem) == {"a", "b"}
    # each model was resident for half the swaps, and each has its own series
    assert len(mem["a"]) == 6 and len(mem["b"]) == 6
    assert not set(mem["a"]) & set(mem["b"])


def test_a_later_turn_may_equal_the_fresh_or_the_reused_reference():
    # R6.68.44: on a device route where a fresh prefill and the same turn over
    # reused cache rows reply differently, every later turn equals the reused
    # reply and the soak used to report each as a changed reference. A stub
    # server: the first reply is one text, every later one another.
    spec = importlib.util.spec_from_file_location("soak_serve", ROOT / "scripts" / "soak-serve.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class Args:
        prompt = "x"
    s = mod.Soak.__new__(mod.Soak)
    s.a, s.report, s.findings = Args(), {}, []
    replies = iter(["fresh reply"] + ["reused reply"] * 4 + ["a third reply"])
    s.chat_body = lambda prompt, model=None: {}
    s.ask = lambda body: (200, {"text": next(replies)}, "")
    s.reply_key = lambda j: j["text"]
    s.finding = lambda phase, what, **d: s.findings.append((phase, what, d))
    ref = s.reference("start")
    assert (ref.fresh, ref.reused) == ("fresh reply", "reused reply")
    assert s.report["reference"]["default"] == {"fresh_equals_reused": False}
    assert s.same_as("identity", ref, "at cycle 1") and s.same_as("identity", ref, "at cycle 2")
    assert s.same_as("identity", ref, "at cycle 3") and not s.findings
    # a reply that is neither is still a finding
    assert not s.same_as("identity", ref, "at cycle 4")
    assert len(s.findings) == 1 and "changed" in s.findings[0][1]


def _start_stub_server(gpu=True, device="NVIDIA Test GPU", phys_footprint_bytes=None):
    port = free_port()
    pid = os.getpid()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                h = {"status": "ok", "active_requests": 0, "rss_bytes": 64 * 1024 * 1024}
                if phys_footprint_bytes is not None:
                    h["phys_footprint_bytes"] = phys_footprint_bytes
                self._send(200, h)
            elif self.path == "/v1/models":
                self._send(200, {"data": [{"id": "stub", "context_window": 256}]})
            elif self.path == "/v1/capabilities":
                self._send(200, {"object": "runner.capabilities", "pid": pid, "slots": 1})
            elif self.path == "/v1/runner/provenance":
                self._send(200, {"object": "runner.provenance",
                                 "profile": {"gpu": gpu, "device": device if gpu else "cpu"}})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            if ln:
                self.rfile.read(ln)
            self._send(200, {
                "id": "cmpl-stub",
                "choices": [{"message": {"role": "assistant", "content": "red, green, blue"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4},
            })

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port, pid


def _install_fake_nvidia_smi(bin_dir, state_file, mode, server_pid):
    bin_dir.mkdir(parents=True, exist_ok=True)
    impl = bin_dir / "fake_smi.py"
    impl.write_text(f"""import sys
from pathlib import Path

state = Path({str(state_file)!r})
n = (int(state.read_text()) if state.exists() else 0) + 1
state.write_text(str(n))
mode = {mode!r}
args = " ".join(sys.argv[1:])
if "--query-compute-apps" in args:
    if mode == "other_grows_server_flat":
        print("{server_pid}, 200")
        print(f"999999, {{600 + n * 100}}")
    elif mode == "mig_other_grows_server_flat":
        print("[Insufficient Permissions], [Insufficient Permissions]")
    elif mode == "server_grows":
        print(f"{server_pid}, {{200 + n * 100}}")
    elif mode == "server_na_other_grows":
        print("{server_pid}, [N/A]")
        print(f"999999, {{600 + n * 100}}")
    elif mode == "no_row_flat_device":
        print("999999, 628")
    elif mode == "other_grows_no_row":
        print(f"999999, {{600 + n * 100}}")
elif "--query-gpu=memory.used" in args:
    if mode == "no_row_flat_device":
        print("628")
    else:
        print(f"{{800 + n * 100}}")
else:
    used = 628 if mode == "no_row_flat_device" else 800 + n * 100
    print("|   0  NVIDIA Test GPU         On  | 00000000:01:00.0 Off | N/A |")
    print(f"|  0   N/A  N/A  |  {{used}}MiB / 16384MiB | 0% Default |")
    print("| Processes: |")
    if mode in ("other_grows_server_flat", "mig_other_grows_server_flat"):
        print("|    0   N/A  N/A  {server_pid}  C  ./runner  200MiB |")
    elif mode == "server_grows":
        print(f"|    0   N/A  N/A  {server_pid}  C  ./runner  {{200 + n * 100}}MiB |")
    elif mode == "server_na_other_grows":
        print("|    0   N/A  N/A  {server_pid}  C  ./runner  N/A |")
    print(f"|    0   N/A  N/A  999999  C  other  {{used}}MiB |")
""")
    if sys.platform == "win32":
        wrapper = bin_dir / "nvidia-smi.cmd"
        wrapper.write_text(f'@"{sys.executable}" "{impl}" %*\r\n')
    else:
        wrapper = bin_dir / "nvidia-smi"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{impl}" "$@"\n')
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _run_stub_soak(tmp_path, name, port, pid, mode, *extra, env_override=None):
    case_dir = tmp_path / name
    bin_dir = case_dir / "bin"
    state_file = case_dir / "smi_calls"
    workdir = case_dir / "out"
    if mode is not None:
        _install_fake_nvidia_smi(bin_dir, state_file, mode, pid)
    env = dict(os.environ)
    if mode is not None:
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    if env_override:
        for k, v in env_override.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    cmd = [sys.executable, str(ROOT / "scripts" / "soak-serve.py"),
           "--attach", "--port", str(port), "--workdir", str(workdir),
           "--skip", "cancel", "--skip", "limit", "--skip", "concurrent",
           "--cycles", "4", *extra]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    rep = json.loads((workdir / "report.json").read_text())
    calls = int(state_file.read_text()) if state_file.exists() else 0
    return p, rep, calls


def test_gpu_memory_ignores_other_process_growth_and_catches_server_growth(tmp_path):
    """R6.161.15: gpu_mem_mb reads ONLY the server process's own row.
    Another process growing while the server stays flat must pass; the server's
    own row growing must remain a finding."""
    srv, port, pid = _start_stub_server(gpu=True)
    try:
        # 1. Another process grows while server's own row is flat at 200 MiB
        p, r, calls = _run_stub_soak(tmp_path, "other_grows", port, pid, "other_grows_server_flat")
        assert p.returncode == 0, p.stdout + p.stderr
        assert r["findings"] == []
        assert r["start"]["gpu_mb"] == 200 and r["end"]["gpu_mb"] == 200
        assert r["gpu_memory"] == "measured (per-process)"
        assert calls > 0

        # 2. MIG slice where CSV query refuses, device total grows, plain table has server flat
        p, r, _ = _run_stub_soak(tmp_path, "mig_flat", port, pid, "mig_other_grows_server_flat")
        assert p.returncode == 0, p.stdout + p.stderr
        assert r["findings"] == []
        assert r["start"]["gpu_mb"] == 200 and r["end"]["gpu_mb"] == 200
        assert r["gpu_memory"] == "measured (per-process)"

        # 3. Server's own row grows -> finding
        p, r, _ = _run_stub_soak(tmp_path, "server_grows", port, pid, "server_grows")
        assert p.returncode == 1
        assert any("gpu_mb kept growing" in f["what"] for f in r["findings"])
    finally:
        srv.shutdown()


def test_gpu_memory_missing_or_na_is_not_measured_and_fails_when_required(tmp_path):
    """R6.161.15: when the server's pid has no row (container hiding pids) or
    reads [N/A] (Windows WDDM), gpu_mb is None (never device total, never 0),
    the leak phase says device memory was not measured, and --require-gpu-memory
    fails the run."""
    srv, port, pid = _start_stub_server(gpu=True)
    try:
        # Container / missing pid row: default reports not measured, never 628
        p, r, _ = _run_stub_soak(tmp_path, "no_row_default", port, pid, "no_row_flat_device")
        assert p.returncode == 0, p.stdout + p.stderr
        assert r["start"]["gpu_mb"] is None and r["end"]["gpu_mb"] is None
        assert r["gpu_memory"].startswith("not measured")
        assert "device memory was not measured" in p.stdout
        assert r["phases"]["identity"]["gpu_memory"].startswith("not measured")

        # Missing pid row with --require-gpu-memory -> fails
        p, r, _ = _run_stub_soak(tmp_path, "no_row_req", port, pid, "no_row_flat_device",
                                 "--require-gpu-memory")
        assert p.returncode == 1
        assert r["start"]["gpu_mb"] is None
        assert any(f["what"] == "device memory was not measured" for f in r["findings"])

        # Windows WDDM [N/A] while another process grows: no false growth finding
        p, r, _ = _run_stub_soak(tmp_path, "na_default", port, pid, "server_na_other_grows")
        assert p.returncode == 0, p.stdout + p.stderr
        assert r["findings"] == []
        assert r["start"]["gpu_mb"] is None
        assert "[N/A]" in r["gpu_memory"]
        assert "device memory was not measured" in p.stdout

        # Windows WDDM [N/A] with --require-gpu-memory -> fails
        p, r, _ = _run_stub_soak(tmp_path, "na_req", port, pid, "server_na_other_grows",
                                 "--require-gpu-memory")
        assert p.returncode == 1
        assert any(f["what"] == "device memory was not measured" for f in r["findings"])
    finally:
        srv.shutdown()


def test_macos_phys_footprint_satisfies_require_gpu_memory(tmp_path):
    """On macOS Metal (unified memory), /health phys_footprint_bytes accounts
    for Metal buffers per process and satisfies --require-gpu-memory without
    nvidia-smi."""
    srv, port, pid = _start_stub_server(gpu=True, device="Apple M1",
                                        phys_footprint_bytes=512 * 1024 * 1024)
    try:
        empty_bin = tmp_path / "empty_bin"
        empty_bin.mkdir()
        p, r, _ = _run_stub_soak(tmp_path, "metal_req", port, pid, None,
                                 "--require-gpu-memory",
                                 env_override={"PATH": str(empty_bin)})
        assert p.returncode == 0, p.stdout + p.stderr
        assert r["findings"] == []
        assert r["gpu_memory"] == "measured (phys_footprint)"
        assert r["start"]["footprint_mb"] == 512.0
    finally:
        srv.shutdown()


@pytest.mark.skipif(not RUNNER.exists() or not MODEL.exists(),
                    reason="runner or test.gguf not built")
def test_cpu_only_soak_does_not_call_nvidia_smi(tmp_path):
    """R6.161.15: a CPU-only soak (--gpu off or CUDA_VISIBLE_DEVICES=-1)
    must never call nvidia-smi and must not report another process's VRAM."""
    base = [sys.executable, str(ROOT / "scripts" / "soak-serve.py"),
            "--runner", str(RUNNER), "--model", str(MODEL),
            "--filler-base", "3", "--filler-vocab", "20",
            "--skip", "cancel", "--skip", "limit", "--skip", "concurrent",
            "--cycles", "4"]

    # 1. No visible CUDA device (CUDA_VISIBLE_DEVICES=-1) with growing stand-in nvidia-smi
    d1 = tmp_path / "cvd_hidden"
    st1 = d1 / "smi_calls"
    _install_fake_nvidia_smi(d1 / "bin", st1, "other_grows_no_row", 0)
    env1 = no_device_env(PATH=f"{d1 / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}")
    p1 = subprocess.run([*base, "--port", str(free_port()), "--workdir", str(d1 / "out")],
                        env=env1, capture_output=True, text=True, timeout=120)
    r1 = json.loads((d1 / "out" / "report.json").read_text())
    assert p1.returncode == 0, p1.stdout + p1.stderr
    assert not st1.exists(), "nvidia-smi was called during CUDA_VISIBLE_DEVICES=-1 soak"
    assert r1["findings"] == []
    assert r1["start"]["gpu_mb"] is None
    assert r1["gpu_memory"].startswith("skipped")

    # 2. --gpu off with growing stand-in nvidia-smi first on PATH
    d2 = tmp_path / "gpu_off"
    st2 = d2 / "smi_calls"
    _install_fake_nvidia_smi(d2 / "bin", st2, "other_grows_no_row", 0)
    env2 = dict(os.environ, PATH=f"{d2 / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}")
    env2.pop("CUDA_VISIBLE_DEVICES", None)
    p2 = subprocess.run([*base, "--port", str(free_port()), "--workdir", str(d2 / "out"),
                         "--server-arg=--gpu", "--server-arg=off"],
                        env=env2, capture_output=True, text=True, timeout=120)
    r2 = json.loads((d2 / "out" / "report.json").read_text())
    assert p2.returncode == 0, p2.stdout + p2.stderr
    assert not st2.exists(), "nvidia-smi was called during --gpu off soak"
    assert r2["findings"] == []
    assert r2["start"]["gpu_mb"] is None
    assert r2["gpu_memory"].startswith("skipped")

    # 3. CPU-only with --require-gpu-memory fails without calling nvidia-smi
    d3 = tmp_path / "gpu_off_req"
    st3 = d3 / "smi_calls"
    _install_fake_nvidia_smi(d3 / "bin", st3, "other_grows_no_row", 0)
    env3 = dict(os.environ, PATH=f"{d3 / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}")
    env3.pop("CUDA_VISIBLE_DEVICES", None)
    p3 = subprocess.run([*base, "--port", str(free_port()), "--workdir", str(d3 / "out"),
                         "--server-arg=--gpu", "--server-arg=off", "--require-gpu-memory"],
                        env=env3, capture_output=True, text=True, timeout=120)
    r3 = json.loads((d3 / "out" / "report.json").read_text())
    assert p3.returncode == 1
    assert not st3.exists(), "nvidia-smi was called during --gpu off --require-gpu-memory soak"
    assert any(f["what"] == "device memory was not measured" for f in r3["findings"])

