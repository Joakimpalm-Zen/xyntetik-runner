"""LoRA training on flint (FlintForCausalLM): the CPU backward and --train-gpu on the Apple GPU.

flint's layers carry what the backward had refused: attention sinks (one learned logit per head in each softmax's
denominator, with no value row), a sigmoid router renormalised over its top k, and a selection-only bias that picks
experts and weighs none; beside them per-head QK norms, a sliding window with rope on some layers and NoPE full
attention on the others, and an always-on shared expert after the leading dense blocks. The gradients are
test-lora-grad's (finite differences: make test-lora-grad's flint lines). Here: the CPU trains and resumes from a
checkpoint bit for bit; --train-gpu writes the CPU's adapter byte for byte with every weight product on the device
(F32 and the published file's Q4_1, in the CPU's own order: make test-train-gpu); the adapter is served again on
both backends.
"""
import json
import math
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNNER = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
TEXT = "the quick brown fox jumps over the lazy dog and then the dog sleeps under the old oak tree"
ROUTES = {"solo": {"RUNNER_SCORE_CHUNKED": "0"},
          "chunked": {"RUNNER_SCORE_CHUNKED": "1", "RUNNER_METAL_MM": "0"}}
SHAPES = {"narrow": (), "sel-bias": ("--sel-bias",), "wide": ("--wide", "--experts", "8:2", "--sel-bias"),
          "q4_1": ("--wide", "--experts", "8:2", "--sel-bias", "--q4_1")}


def _run(args, env=None, timeout=300):
    return subprocess.run([str(RUNNER), *map(str, args)], cwd=ROOT, capture_output=True, timeout=timeout,
                          env={**os.environ, **(env or {})})


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    if not RUNNER.exists():
        pytest.skip("runner binary not built")
    d = tmp_path_factory.mktemp("flint-train")
    out = {"corpus": d / "corpus.txt"}
    out["corpus"].write_text("the runner trains the adapter and the adapter learns the corpus. " * 4)
    for k, args in SHAPES.items():
        out[k] = d / f"{k}.gguf"
        subprocess.run([sys.executable, ROOT / "scripts/make-test-flint.py", str(out[k]), *args], check=True,
                       cwd=ROOT, stdout=subprocess.DEVNULL)
    return out


def _metal():
    caps = json.loads(_run(["--caps"]).stdout)
    return (caps.get("gpu") or {}).get("backend") == "metal"


def _train(fx, shape, out, *extra):
    p = _run(["train", fx["corpus"], "-m", fx[shape], "--steps", "4", "--save-every", "2", "--lr", "3e-3",
              "-s", "19", "-t", "2", "--train-ctx", "16", "--out", out, *extra],
             env={"RUNNER_TRAIN_PROF": "1"}, timeout=300)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = json.loads(pathlib.Path(str(out) + ".train.json").read_text())
    return pathlib.Path(out).read_bytes(), [json.loads(l)["loss"] for l in p.stdout.splitlines() if l], err, rec


def _score(model, out, gpu, *extra, env=None):
    p = _run(["-m", model, "--gpu", gpu, "-t", "2", "-c", "256", *extra, "--score", "-p", TEXT,
              "--score-out", out], env=env)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    route = next((json.loads(l[len("score: route "):]) for l in err.splitlines() if l.startswith("score: route ")),
                 None)
    return json.loads(pathlib.Path(out).read_text()), route, err


def _gap(a, b):
    assert a["tokens"] == b["tokens"]
    assert len(a["logprobs"]) == len(b["logprobs"]) > 0
    return max(abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"]))


@pytest.mark.parametrize("shape", ["narrow", "sel-bias", "wide", "q4_1"])
def test_cpu_trains_flint_and_resumes(fx, tmp_path, shape):
    out = tmp_path / "a.gguf"
    adapter, losses, _, _ = _train(fx, shape, out)
    assert len(losses) == 4 and all(math.isfinite(x) for x in losses), losses
    resumed, tail, _, _ = _train(fx, shape, tmp_path / "r.gguf", "--resume", str(out) + ".step-00002")
    assert tail == losses[2:] and resumed == adapter
    base, _, _ = _score(fx[shape], tmp_path / "base.json", "off")
    served, _, _ = _score(fx[shape], tmp_path / "served.json", "off", "--lora", out)
    assert _gap(base, served) > 1e-6, _gap(base, served)


@pytest.mark.parametrize("shape", ["narrow", "wide", "q4_1"])
def test_metal_trains_flint_on_the_device_as_the_cpu_does(fx, tmp_path, shape):
    """--train-gpu: every weight product of every step on the device (positive counts, Metal placement, no tensor
    on the CPU; the sink layers' attention stays on the host), the CPU run's losses and adapter byte for byte,
    the same tail from the step-2 checkpoint, and the adapter served on the device within 1e-4 of the CPU."""
    if not _metal():
        pytest.skip("no Metal backend on this machine")
    cpu, lc, _, _ = _train(fx, shape, tmp_path / "cpu.gguf")
    gpu, lg, err, rec = _train(fx, shape, tmp_path / "gpu.gguf", "--train-gpu")
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert len(counts) == 4 and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-800:]
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    assert lg == lc and gpu == cpu
    resumed, tail, _, _ = _train(fx, shape, tmp_path / "r.gguf", "--train-gpu", "--resume",
                                 str(tmp_path / "gpu.gguf") + ".step-00002")
    assert tail == lg[2:] and resumed == gpu
    for route_name in ("solo", "chunked"):
        env = ROUTES[route_name]
        c, _, _ = _score(fx[shape], tmp_path / "c.json", "off", "--lora", tmp_path / "gpu.gguf", env=env)
        g, route, serr = _score(fx[shape], tmp_path / "g.json", "99", "--lora", tmp_path / "gpu.gguf", env=env)
        assert route["backend"] == "metal" and "adapter on device" in serr, serr[-800:]
        assert route["gpu_layers"] == route["layers"] == 4 and not route["fallback"]
        assert route["experts_on_host"] == 0
        if route_name == "chunked":
            assert route["paths"]["keep"]["rows_max"] > 1
        else:
            assert set(route["paths"]) == {"solo"}
        assert _gap(c, g) < 1e-4, (route_name, _gap(c, g))
