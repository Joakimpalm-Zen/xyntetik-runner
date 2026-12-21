"""Check both training losses, device placement and adapter bytes on wide quantized models.

The C product tests cover edge blocks and accumulation order for individual kernels.
These runs exercise the same formats through the CLI, including the transposed products.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
# make-test-model.py --wide --quant writes these itself; the runner's own writer gives the rest from F32
GENERATED = ("q2_k", "iq2_xs", "iq2_s", "iq1_s", "iq1_m", "iq4_xs", "iq3_xxs", "q2_0")
REWRITTEN = ("q3_k", "iq4_nl")


def _caps(runner_bin):
    out = subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE, check=True, text=True).stdout
    return (json.loads(out).get("gpu") or {}).get("backend")


@pytest.fixture(scope="module")
def fx(tmp_path_factory, runner_bin):
    if _caps(runner_bin) != "metal":
        pytest.skip("no Metal backend on this machine")
    d = tmp_path_factory.mktemp("train-gpu-types")
    gen = lambda *a: subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--wide", *map(str, a)],
                                    check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    out = {}
    for t in GENERATED:
        out[t] = d / f"{t}.gguf"
        gen("--quant", t, out[t])
    base = d / "f32.gguf"
    gen(base)
    for t in REWRITTEN:
        out[t] = d / f"{t}.gguf"
        subprocess.run([str(runner_bin), "-m", str(base), "--rewrite", str(out[t]), "--quant", t], check=True,
                       cwd=ROOT, capture_output=True, timeout=300)
    return out


def _train(runner_bin, model, out, *extra):
    rows = out.parent / "rows.jsonl"
    rows.write_text(json.dumps({"prompt": "the runner", "completion": " trains the adapter"}) + "\n")
    p = subprocess.run([str(runner_bin), "-m", str(model), "--train", str(rows), "--train-steps", "2", "--lora-rank",
                        "4", "--train-out", str(out), "-t", "2", *extra], cwd=ROOT, capture_output=True, timeout=600,
                       env=dict(os.environ, RUNNER_TRAIN_PROF="1"))
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    losses = [json.loads(line)["loss"] for line in p.stdout.splitlines() if line]
    assert len(losses) == 2
    return losses, out.read_bytes(), err, json.loads(pathlib.Path(str(out) + ".train.json").read_text())


@pytest.mark.parametrize("qtype", GENERATED + REWRITTEN)
def test_train_gpu_runs_the_type_on_the_device_in_the_cpus_order(runner_bin, fx, tmp_path, qtype):
    """The fixture really carries the type, every tensor's products run on the device (forward and transposed, each
    window counting both), no tensor is left on the CPU, and the adapter is the CPU training's to the byte."""
    p = subprocess.run([str(runner_bin), "-m", str(fx[qtype]), "-p", "hi", "--score", "8"], cwd=ROOT,
                       capture_output=True, timeout=120)
    assert p.returncode == 0, p.stderr[-400:]
    assert qtype.upper() in p.stderr.decode(errors="replace"), p.stderr[-400:]   # the route's weights line
    cpu_loss, cpu, _, _ = _train(runner_bin, fx[qtype], tmp_path / "cpu.gguf")
    gpu_loss, gpu, err, rec = _train(runner_bin, fx[qtype], tmp_path / "gpu.gguf", "--train-gpu")
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] == 15 and prod["tensors_on_cpu"] == 0, prod
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert len(counts) == 2 and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-800:]
    assert "has no Metal training product" not in err, err[-800:]
    assert gpu_loss == cpu_loss
    assert gpu == cpu
