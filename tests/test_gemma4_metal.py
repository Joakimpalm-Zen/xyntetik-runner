"""Gemma 4 on the Apple GPU (Metal parity): inference, training and serving coverage on fixtures shaped like the
roster's rows, F32 and Q4_0 (the published QAT files' type):

  dense      make-test-model.py --arch gemma4 (12B, 31B)
  hetero     --gemma4-hetero: per-layer head widths and KV heads (the 31B's global and sliding layers)
  e-series   --eseries 3,8 --drop-kv shared: per-layer embeddings and shared KV (E2B)
  moe        make-test-moe.py's gemma4-moe: the dual-branch FFN (26B-A4B)
  removed    --remove-sublayer attn:1 on the dense fixture (the attn48-removed artifact)

The CPU anchors the comparisons. The independent numerical checks
for weight products live in test_train_gpu.c. Half-precision rounding
can change individual KV entries. The test-metal-gemma4-identity
target checks the entries and logits for the E-series with an adapter
and the heterogeneous MoE.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

from _metal_score import check_prefill

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNNER = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
TEXT = ("the quick brown fox jumps over the lazy dog and then the dog sleeps under the old oak tree by the river")
CORPUS = "the runner trains the adapter and the adapter learns the corpus. " * 3


def _run(args, env=None, timeout=300):
    return subprocess.run([str(RUNNER), *map(str, args)], cwd=ROOT, capture_output=True, timeout=timeout,
                          env={**os.environ, **(env or {})})


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    if not RUNNER.exists():
        pytest.skip("runner binary not built")
    caps = json.loads(_run(["--caps"]).stdout)
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("no Metal backend on this machine")
    d = tmp_path_factory.mktemp("gemma4-metal")
    gen = lambda script, *a: subprocess.run([sys.executable, ROOT / "scripts" / script, *map(str, a)],
                                            check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    out = {"dense": d / "dense.gguf", "hetero": d / "hetero.gguf", "e-series": d / "eser.gguf"}
    gen("make-test-model.py", "--arch", "gemma4", out["dense"])
    gen("make-test-model.py", "--gemma4-hetero", out["hetero"])
    gen("make-test-model.py", "--eseries", "3,8", "--drop-kv", "shared", out["e-series"])
    gen("make-test-moe.py", d / "moe")
    out["moe"] = d / "moe.gemma4-moe.gguf"
    out["removed"] = d / "removed.gguf"
    p = _run(["--gpu", "off", "-m", out["dense"], "--quantize", out["removed"], "--remove-sublayer", "attn:1"])
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    for k in ("dense", "hetero", "e-series", "moe"):
        out[k + "-q4_0"] = d / f"{k}-q4_0.gguf"
        p = _run(["--gpu", "off", "-m", out[k], "--quantize", out[k + "-q4_0"], "--quant", "q4_0"])
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    return out


def _score(model, out, gpu, *extra, env=None):
    p = _run(["-m", model, "--gpu", gpu, "-t", "2", "-c", "256", *extra, "--score", "-p", TEXT,
              "--score-out", out], env=env)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    route = None
    for line in err.splitlines():
        if line.startswith("score: route "):
            route = json.loads(line[len("score: route "):])
    return json.loads(pathlib.Path(out).read_text()), route, err


def _gap(a, b):
    assert a["tokens"] == b["tokens"]
    assert len(a["tokens"]) - 1 == len(a["logprobs"]) == len(b["logprobs"]) > 0
    return max(abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"]))


@pytest.mark.parametrize("route_name", ["solo", "chunked"])
@pytest.mark.parametrize("shape", ["dense", "dense-q4_0", "hetero", "hetero-q4_0", "moe-q4_0", "removed"])
def test_metal_scores_match_cpu(fx, tmp_path, shape, route_name):
    if route_name == "chunked":
        check_prefill(RUNNER, fx[shape], TEXT)
        return
    env = {"RUNNER_SCORE_CHUNKED": "0"}
    cpu, _, _ = _score(fx[shape], tmp_path / "cpu.json", "off", env=env)
    gpu, route, err = _score(fx[shape], tmp_path / "gpu.json", "99", env=env)
    assert route and route["backend"] == "metal" and route["gpu_layers"] == route["layers"] > 0, err[-800:]
    assert not route["fallback"] and not route["experts_on_host"], route
    assert set(route["paths"]) == {"solo"} and route["paths"]["solo"]["rows_max"] == 1, route
    assert _gap(cpu, gpu) < 1e-4, (shape, route_name, _gap(cpu, gpu))


def _train(model, out, gpu, ctx=None):
    corpus = pathlib.Path(out).with_suffix(".txt")
    corpus.write_text(CORPUS)
    common = ["-m", model, "--train-steps", "3", "--lr", "3e-3", "--train-out", out, "-t", "2"]
    # --train-ctx is the train subcommand's
    cmd = (["train", corpus, *common, "--train-ctx", ctx] if ctx else ["--train", corpus, *common])
    p = _run(cmd + (["--train-gpu"] if gpu else []), env={"RUNNER_TRAIN_PROF": "1"}, timeout=600)
    losses = [json.loads(l)["loss"] for l in p.stdout.splitlines() if l]
    return p, losses


@pytest.mark.parametrize("shape", ["dense-q4_0", "hetero-q4_0", "e-series-q4_0", "moe-q4_0", "removed"])
def test_metal_training(fx, tmp_path, shape):
    pc, lc = _train(fx[shape], tmp_path / "cpu.gguf", False)
    pg, lg = _train(fx[shape], tmp_path / "gpu.gguf", True)
    assert pc.returncode == 0 and pg.returncode == 0, (pc.stderr + pg.stderr).decode(errors="replace")[-800:]
    err = pg.stderr.decode(errors="replace")
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert len(counts) == 3 and all(int(a) > 0 and int(b) > 0 for a, b in counts), counts
    prod = json.loads(pathlib.Path(str(tmp_path / "gpu.gguf") + ".train.json").read_text())["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    assert lc == lg and len(lg) == 3, (lc, lg)
    assert (tmp_path / "cpu.gguf").read_bytes() == (tmp_path / "gpu.gguf").read_bytes()


@pytest.mark.parametrize("ctx", [7, 8])
def test_metal_eseries_training_at_tile_boundary(fx, tmp_path, ctx):
    """At eight columns, the backward switches to the CPU float tile order."""
    pc, lc = _train(fx["e-series-q4_0"], tmp_path / "cpu.gguf", False, ctx)
    pg, lg = _train(fx["e-series-q4_0"], tmp_path / "gpu.gguf", True, ctx)
    assert pc.returncode == 0 and pg.returncode == 0, (pc.stderr + pg.stderr).decode(errors="replace")[-800:]
    steps = [json.loads(l) for l in pc.stdout.splitlines() if l]
    assert [st["tokens"] for st in steps] == [ctx] * 3, steps
    prod = json.loads(pathlib.Path(str(tmp_path / "gpu.gguf") + ".train.json").read_text())["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    assert lc == lg and len(lg) == 3, (lc, lg)
    assert (tmp_path / "cpu.gguf").read_bytes() == (tmp_path / "gpu.gguf").read_bytes()


@pytest.mark.parametrize("shape", ["dense", "hetero", "e-series"])
def test_metal_serves_an_adapter_on_the_device(fx, tmp_path, shape):
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(fx[shape]), str(tmp_path / "ad")],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    lora = ("--lora", str(tmp_path / "ad.full.gguf"))
    base, _, _ = _score(fx[shape], tmp_path / "base.json", "off")
    cpu, _, _ = _score(fx[shape], tmp_path / "cpu.json", "off", *lora)
    gpu, route, err = _score(fx[shape], tmp_path / "gpu.json", "99", *lora)
    assert route and route["backend"] == "metal" and not route["fallback"], err[-800:]
    assert route["gpu_layers"] == route["layers"] > 0
    assert re.search(r"gpu: adapter on device for \d+ blocks", err), err[-800:]
    assert _gap(cpu, gpu) < (1e-3 if shape == "e-series" else 1e-4), _gap(cpu, gpu)
    assert _gap(base, cpu) > 1e-2, _gap(base, cpu)


def test_metal_counts_the_two_expert_slices_once(fx, tmp_path, monkeypatch):
    # The fixture selects both experts on every token. Every matrix,
    # including the tied head and both fused gate/up banks, is used.
    import math
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from gguf_fixture import read_header, T_F32

    with fx["moe"].open("rb") as f:
        meta, tensors, _ = read_header(f)
    assert meta["gemma4.expert_count"] == meta["gemma4.expert_used_count"] == 2
    assert all(t == T_F32 for _, _, t, _ in tensors)
    budget = sum(4 * math.prod(dims) for _, dims, _, _ in tensors if len(dims) > 1)
    count = sum(dims[2] if len(dims) == 3 else 1 for _, dims, _, _ in tensors if len(dims) > 1)
    data = tmp_path / "corpus.txt"
    data.write_text(CORPUS)
    out = tmp_path / "adapter.gguf"
    p = _run(["train", data, "-m", fx["moe"], "--steps", "1", "--train-ctx", "8",
              "--train-gpu", "--gpu-budget", budget, "--out", out])
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-800:]
    products = json.loads(pathlib.Path(str(out) + ".train.json").read_text())["products"]
    assert products["device"] == "metal" and products["budget_bytes"] == budget
    assert products["tensors_on_cpu"] == 0, products
    assert products["tensors_on_device"] == count and products["device_bytes"] == budget, products
