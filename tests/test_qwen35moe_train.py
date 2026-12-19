"""LoRA on the qwen35moe text backbone used by MiniCPM-V 4.7.

The adapter covers attention and Gated DeltaNet projections. The
backward pass differentiates through the frozen router and experts.
Check the training decision, checkpoint, served scores and Metal
weight placement with quantized routed and shared experts.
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
EXE = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
TEXT = "the quick brown fox jumps over the lazy dog and then the dog sleeps under the old oak tree"
CORPUS = "the runner trains the adapter and the adapter learns the corpus. " * 4
DELTANET_SITES = {"attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "ssm_out"}
ATTENTION_SITES = {"attn_q", "attn_k", "attn_v", "attn_output"}


@pytest.fixture(scope="module")
def runner_bin():
    if not EXE.exists():
        pytest.skip("runner binary not built")
    return EXE


def _fixture(path, **env):
    subprocess.run([sys.executable, ROOT / "scripts/make-test-ornith.py", str(path)], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL, env={**os.environ, "ORNITH_TEST_MOE": "1", **env})
    return path


def _train(runner_bin, model, out, *extra):
    corpus = pathlib.Path(out).parent / "corpus.txt"
    corpus.write_text(CORPUS)
    p = subprocess.run([str(runner_bin), "train", str(corpus), "-m", str(model), "--steps", "4", "--save-every", "2",
                        "--lr", "3e-3", "-s", "19", "-t", "2", "--train-ctx", "16", "--gpu", "off", "--out", str(out),
                        *map(str, extra)], cwd=ROOT, capture_output=True, timeout=300,
                       env={**os.environ, "RUNNER_TRAIN_PROF": "1"})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = json.loads(pathlib.Path(str(out) + ".train.json").read_text())
    return pathlib.Path(out).read_bytes(), [json.loads(l)["loss"] for l in p.stdout.splitlines() if l], err, rec


def _sites(path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from gguf_fixture import read_header
    with open(path, "rb") as f:
        _, tensors, _ = read_header(f)
    out = {}
    for n, *_ in tensors:
        _, layer, site = n.split(".weight")[0].split(".", 2)
        out.setdefault(int(layer), set()).add(site)
    return out


def _score(runner_bin, model, out, *extra):
    p = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "off", "-t", "2", "-c", "256", *map(str, extra),
                        "--score", "-p", TEXT, "--score-out", str(out)], cwd=ROOT, capture_output=True, timeout=120)
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    return json.loads(pathlib.Path(out).read_text())["logprobs"]


def test_info_says_qwen35moe_trains(runner_bin, tmp_path):
    m = _fixture(tmp_path / "m.gguf")
    p = subprocess.run([str(runner_bin), "-m", str(m), "--adapt-info", "--gpu", "off"], cwd=ROOT, capture_output=True,
                       timeout=60)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    info = json.loads(p.stdout)
    assert info["architecture"] == "qwen35moe" and info["training"]["supported"] is True, info


def test_cpu_trains_every_site_resumes_and_serves(runner_bin, tmp_path):
    """Blocks 0-2 are Gated DeltaNet blocks, block 3 the full-attention block; each has the routed FFN and the
    shared expert, which carry no adapter."""
    m = _fixture(tmp_path / "m.gguf", ORNITH_TEST_STATE="64", ORNITH_TEST_FF="256", ORNITH_TEST_FFE="256",
                 ORNITH_TEST_ROPE="16")
    adapter, losses, _, _ = _train(runner_bin, m, tmp_path / "a.gguf")
    assert len(losses) == 4 and all(map(math.isfinite, losses)), losses
    assert _sites(tmp_path / "a.gguf") == {0: DELTANET_SITES, 1: DELTANET_SITES, 2: DELTANET_SITES,
                                           3: ATTENTION_SITES}, _sites(tmp_path / "a.gguf")
    resumed, tail, _, _ = _train(runner_bin, m, tmp_path / "r.gguf", "--resume", str(tmp_path / "a.gguf") + ".step-00002")
    assert tail == losses[2:] and resumed == adapter
    base = _score(runner_bin, m, tmp_path / "b.json")
    served = _score(runner_bin, m, tmp_path / "s.json", "--lora", tmp_path / "a.gguf")
    assert max(abs(x - y) for x, y in zip(base, served)) > 1e-6


@pytest.mark.parametrize("quant", ["q8_0", "q4_k"])
def test_metal_device_training_is_the_cpu_runs_bytes(runner_bin, tmp_path, quant):
    caps = json.loads(subprocess.run([str(runner_bin), "--caps"], capture_output=True, text=True).stdout)
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("no Metal backend on this machine")
    f32 = _fixture(tmp_path / "f32.gguf", ORNITH_TEST_STATE="64", ORNITH_TEST_FF="256", ORNITH_TEST_FFE="256",
                 ORNITH_TEST_ROPE="16")
    m = tmp_path / f"{quant}.gguf"
    p = subprocess.run([str(runner_bin), "-m", str(f32), "--quantize", str(m), "--quant", quant], cwd=ROOT,
                       capture_output=True, timeout=120)
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-400:]
    sys.path.insert(0, str(ROOT / "scripts"))
    from gguf_fixture import read_header_typed
    with open(m, "rb") as fh:
        meta, tensors, _ = read_header_typed(fh)
    assert dict(meta)["qwen35moe.rope.dimension_count"][1] == 16
    want = {"q8_0": 8, "q4_k": 12}[quant]
    types = {name: dtype for name, _, dtype, _ in tensors}
    for i in range(4):
        for suffix in ("exps", "shexp"):
            for proj in ("gate", "up", "down"):
                assert types[f"blk.{i}.ffn_{proj}_{suffix}.weight"] == want
        assert types[f"blk.{i}.ffn_gate_inp.weight"] == 0
        if i < 3:
            assert types[f"blk.{i}.ssm_alpha.weight"] == types[f"blk.{i}.ssm_beta.weight"] == want
    cpu, lc, _, _ = _train(runner_bin, m, tmp_path / "cpu.gguf")
    dev, ld, err, rec = _train(runner_bin, m, tmp_path / "dev.gguf", "--train-gpu")
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert len(counts) == 4 and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-800:]
    assert len(ld) == 4 and ld == lc and dev == cpu
    resumed, tail, _, _ = _train(runner_bin, m, tmp_path / "r.gguf", "--train-gpu", "--resume",
                                 str(tmp_path / "cpu.gguf") + ".step-00002")
    assert tail == ld[2:] and resumed == dev
