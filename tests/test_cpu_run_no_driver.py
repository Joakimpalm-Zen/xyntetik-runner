"""A --gpu off run never tries to load the GPU driver (R4.48.70).

The route fingerprint probed the device (gpu_available: on CUDA the driver
library's dlopen, cuInit and the device name; on Metal a device and a shader
compile) before it knew whether the model was on the GPU, and used the answer
only when it was. So a CPU-only run loaded the driver and opened the device
nodes (24 opens under strace on a card machine). Now every attempt is counted
(gpu_driver_load_attempts: CUDA's dlopen counts whether or not the library is
there, Metal's device creations count), and RUNNER_TEST_DRIVER_LOADS=1 prints
the count at exit. Generation, --score, training and a server start under
--gpu off leave it at 0, on any host: one without a driver library, as hosted
CI is, still counts the attempt. A default (--gpu auto) run is the live
control: it attempts the load. Every runner build these tests run against
has a backend: the platform builds compile cuda.c (Linux, Windows) or metal.m
(macOS), and so does `make debug`, the sanitizer lane's binary. Only the
link check `test-gpu-stub` and the fuzz and TSan targets use src/gpu_none.c,
whose count is always 0, and none of them runs this file; on such a build the
control below would fail, which is the point of having one.
"""
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from harness import RunnerServer  # noqa: E402

LINE = re.compile(r"^test: driver load attempts (\d+)$", re.M)


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_") and not k.startswith("XR_")}
    env["RUNNER_TEST_DRIVER_LOADS"] = "1"
    return env


def _attempts(stderr):
    found = LINE.findall(stderr)
    assert len(found) == 1, stderr
    return int(found[0])


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    d = tmp_path_factory.mktemp("no-driver")
    model = d / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(model)], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)
    corpus = d / "corpus.txt"
    corpus.write_text("the cat sat on the mat. the dog lay on the rug. " * 40, encoding="utf-8")
    return {"d": d, "model": model, "corpus": corpus}


def _run(runner_bin, args):
    return subprocess.run([str(runner_bin), *map(str, args)], cwd=ROOT, env=_env(), capture_output=True, text=True,
                          errors="replace", timeout=300)


@pytest.mark.parametrize("command", ["generate", "score", "train"])
def test_a_cpu_run_makes_no_driver_load(runner_bin, fx, command):
    base = ["-m", fx["model"], "--gpu", "off", "-t", "2"]
    args = {
        "generate": [*base, "-p", "the cat", "-n", "4", "--temp", "0"],
        "score": [*base, "--score", "-p", "the cat sat on the mat"],
        "train": [*base, "--train", fx["corpus"], "--train-steps", "1", "--lora-rank", "4",
                  "--train-out", fx["d"] / f"{command}.gguf"],
    }[command]
    p = _run(runner_bin, args)
    assert p.returncode == 0, p.stderr
    assert _attempts(p.stderr) == 0, p.stderr


def test_a_cpu_server_makes_no_driver_load(runner_bin, fx, tmp_path):
    log = tmp_path / "server.log"
    with RunnerServer(runner_bin, fx["model"], ctx=256, env=_env(), log_path=log,
                      extra_args=["--gpu", "off", "-t", "2"]) as srv:
        import json
        import urllib.request
        req = urllib.request.Request(srv.base_url + "/v1/completions", data=json.dumps({
            "prompt": "the cat", "max_tokens": 2, "temperature": 0}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            assert r.status == 200
        # the count is printed at exit, so a clean, asked-for exit is part of the check: SIGTERM, and on
        # Windows CTRL_BREAK, which the runner takes as SIGTERM. A server the harness had to terminate prints
        # nothing, and strict says so instead of reading a missing line as no count
        srv.stop(strict=True)
    assert _attempts(log.read_text(encoding="utf-8", errors="replace")) == 0


def test_a_default_run_attempts_the_load(runner_bin, fx):
    """The live control: without --gpu off the run looks for a device, so the count moves (an absent CUDA
    library still counts the attempt)."""
    p = _run(runner_bin, ["-m", fx["model"], "-t", "2", "-p", "the cat", "-n", "2", "--temp", "0"])
    assert p.returncode == 0, p.stderr
    assert _attempts(p.stderr) >= 1, p.stderr
