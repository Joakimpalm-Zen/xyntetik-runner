"""spark2_5 (XHToken Spark 2.5 / 2.6): a dense transformer with Q/K/V fused in
attn_qkv, a per-HEAD sigmoid output gate, a 3-sliding:1-full bool pattern
whose two layer types rope different widths at different bases, and a gated
exact-GELU FFN.

The fixtures scale the real geometry down but keep its shape (head_dim
decoupled from n_embd/n_head, the gate n_embd x n_head, the real pattern).
These tests check the gate, the sliding pattern, the placement of weight
products during LoRA training and serving the resulting adapter on Metal.
The float64 reference in test_spark_autograd checks the gate derivative.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _make(tmp_path, name, *extra):
    path = tmp_path / f"{name}.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py",
                    "--spark2-5", *extra, str(path)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return path


def _decode(runner_bin, model, n=24):
    p = subprocess.run([runner_bin, "-m", model, "-p", "hello world, again and again", "-n", str(n),
                        "--temp", "0", "--gpu", "off", "-c", "256"],
                       cwd=ROOT, capture_output=True, timeout=60)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    return p.stdout


def test_loads_and_decodes_deterministically(runner_bin, tmp_path):
    m = _make(tmp_path, "spark")
    a = _decode(runner_bin, m)
    assert a and a == _decode(runner_bin, m)


def test_the_per_head_gate_participates(runner_bin, tmp_path):
    gated = _decode(runner_bin, _make(tmp_path, "gated"))
    flat = _decode(runner_bin, _make(tmp_path, "flat", "--spark-gate-flat"))
    assert gated != flat, "a flat gate decoded the same text: the gate is not applied"


def test_the_sliding_pattern_is_read(runner_bin, tmp_path):
    mixed = _decode(runner_bin, _make(tmp_path, "mixed"))
    slid = _decode(runner_bin, _make(tmp_path, "slid", "--spark-all-swa"))
    assert mixed != slid, "an all-sliding pattern decoded the same text: the pattern is ignored"


def test_training_is_admitted(runner_bin, tmp_path):
    m = _make(tmp_path, "spark")
    p = subprocess.run([runner_bin, "-m", m, "--adapt-info"],
                       cwd=ROOT, capture_output=True, timeout=60)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    info = json.loads(p.stdout)
    assert info["training"] == {"supported": True, "reason": None, "host": "cpu"}


def _metal(runner_bin):
    out = subprocess.run([runner_bin, "--caps"], cwd=ROOT, stdout=subprocess.PIPE, check=True, text=True).stdout
    if (json.loads(out).get("gpu") or {}).get("backend") != "metal":
        pytest.skip("no Metal backend on this machine")


def _train(runner_bin, model, rows, out, *extra):
    p = subprocess.run([runner_bin, "-m", model, "--train", rows, "--train-steps", "3", "--lora-rank", "4",
                        "--lr", "3e-2", "-t", "2", "--gpu", "off", "--train-out", out, *map(str, extra)],
                       cwd=ROOT, capture_output=True, timeout=600, env={**os.environ, "RUNNER_TRAIN_PROF": "1"})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-600:]
    losses = [json.loads(row)["loss"] for row in p.stdout.splitlines() if row]
    assert len(losses) == 3
    return (pathlib.Path(out).read_bytes(), losses), err, json.loads(pathlib.Path(f"{out}.train.json").read_text())


def _rows(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text('{"prompt": "hello world", "completion": ", again and again"}\n'
                    '{"prompt": "the gate", "completion": " opens per head"}\n')
    return rows


@pytest.mark.parametrize("quant", [None, "q8_0"])
def test_train_gpu_trains_the_cpu_adapter_with_every_product_on_the_device(runner_bin, tmp_path, quant):
    _metal(runner_bin)
    m = _make(tmp_path, "spark")
    if quant:
        q = tmp_path / f"spark-{quant}.gguf"
        subprocess.run([runner_bin, "-m", m, "--rewrite", q, "--quant", quant], cwd=ROOT, check=True,
                       capture_output=True, timeout=300)
        m = q
    rows = _rows(tmp_path)
    cpu, _, _ = _train(runner_bin, m, rows, tmp_path / "cpu.gguf")
    gpu, err, rec = _train(runner_bin, m, rows, tmp_path / "gpu.gguf", "--train-gpu")
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert counts and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-600:]
    assert gpu == cpu


def test_the_trained_adapter_serves_on_metal(runner_bin, tmp_path):
    _metal(runner_bin)
    m = _make(tmp_path, "spark")
    _train(runner_bin, m, _rows(tmp_path), tmp_path / "a.gguf")

    def score(*extra):
        p = subprocess.run([runner_bin, "-m", m, "-p", "hello world, the gate opens", "--score", "8", "-t", "2",
                            *map(str, extra)], cwd=ROOT, capture_output=True, timeout=300)
        err = p.stderr.decode(errors="replace")
        assert p.returncode == 0, err[-600:]
        route = next(json.loads(ln[len("score: route "):]) for ln in err.splitlines()
                     if ln.startswith("score: route "))
        return json.loads(p.stdout)["logprobs"], route
    base, _ = score("--gpu", "off")
    cpu, _ = score("--gpu", "off", "--lora", tmp_path / "a.gguf")
    metal, route = score("--lora", tmp_path / "a.gguf")
    assert route["backend"] == "metal" and route["gpu_layers"] == route["layers"] > 0, route
    assert max(abs(a - b) for a, b in zip(base, cpu)) > 1e-2
    assert max(abs(a - b) for a, b in zip(cpu, metal)) < 1e-4
