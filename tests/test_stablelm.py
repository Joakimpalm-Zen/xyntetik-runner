"""stablelm (StableLM 2): LayerNorm with a bias beside every norm weight, Q, K and V biases, rope over a quarter of
each head, MHA, an untied head.

scripts/make-test-model.py --stablelm writes the shape scaled down, its biases ordered as the published file orders
them (so a partial device split is possible); its F32 form and a Q8_0 rewrite (the published file is Q8_0). Metal runs
it (k_layernorm / k_add_layernorm, each norm's weight and bias one buffer [w | b]) and is held to the CPU: single-row
scores within 1e-4 with every layer on the device, the decode fusion on and off byte for byte, the attention front
(which normalises inline with RMSNorm) kept off it even when forced, a partial split, both prefill routes
(tests/_metal_score.py), and an adapter served on the device. LoRA trains: the LayerNorm adjoint is in the backward
(test-lora-grad's finite differences on this fixture), and --train-gpu trains the CPU's adapter to the byte with every
weight product on the device.
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _metal_score import check_prefill  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT = "the quick brown fox jumps over the lazy dog and the runner normalises every layer " * 2


def _caps(runner_bin):
    out = subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE, check=True, text=True).stdout
    return (json.loads(out).get("gpu") or {}).get("backend")


@pytest.fixture(scope="module")
def fx(tmp_path_factory, runner_bin):
    d = tmp_path_factory.mktemp("stablelm")
    f = {"f32": d / "f32.gguf", "q8_0": d / "q8_0.gguf"}
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--stablelm", str(f["f32"])], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL)
    subprocess.run([str(runner_bin), "-m", str(f["f32"]), "--rewrite", str(f["q8_0"]), "--quant", "q8_0"],
                   check=True, cwd=ROOT, capture_output=True, timeout=300)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(f["q8_0"]), str(d / "lora")], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL)
    f["adapter"] = d / "lora.full.gguf"
    f["rows"] = d / "rows.jsonl"
    f["rows"].write_text('{"prompt": "hello world", "completion": ", again and again"}\n'
                         '{"prompt": "the norm", "completion": " has a bias"}\n')
    return f


def _score(runner_bin, model, *extra, gpu, env=None):
    p = subprocess.run([str(runner_bin), "-m", str(model), "-p", TEXT, "--score", "20", "-t", "2", "-c", "512",
                        "--gpu", gpu, *map(str, extra)], cwd=ROOT, capture_output=True, timeout=300,
                       env={**os.environ, "RUNNER_SCORE_CHUNKED": "0", **(env or {})})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-600:]
    route = next(json.loads(ln[len("score: route "):]) for ln in err.splitlines() if ln.startswith("score: route "))
    return json.loads(p.stdout)["logprobs"], route


def _gap(a, b):
    assert len(a) == len(b) > 0
    return max(abs(x - y) for x, y in zip(a, b))


def test_training_is_admitted(runner_bin, fx):
    p = subprocess.run([str(runner_bin), "-m", str(fx["f32"]), "--info", "adapter"], cwd=ROOT, capture_output=True,
                       timeout=60)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    assert json.loads(p.stdout)["training"] == {"supported": True, "reason": None, "host": "cpu"}


@pytest.mark.parametrize("quant", ["f32", "q8_0"])
def test_metal_runs_every_layer_and_matches_the_cpu(runner_bin, fx, quant):
    if _caps(runner_bin) != "metal":
        pytest.skip("no Metal backend on this machine")
    m = fx[quant]
    cpu, _ = _score(runner_bin, m, gpu="off")
    fused, route = _score(runner_bin, m, gpu="99")
    assert route["backend"] == "metal" and not route["fallback"] and route["gpu_layers"] == route["layers"] > 0, route
    assert _gap(cpu, fused) < 1e-4
    unfused, _ = _score(runner_bin, m, gpu="99", env={"RUNNER_METAL_FUSE": "0"})
    assert unfused == fused
    front, _ = _score(runner_bin, m, gpu="99", env={"RUNNER_METAL_FRONT": "all"})
    assert _gap(cpu, front) < 1e-4
    part, proute = _score(runner_bin, m, "--gpu-layers", "1", gpu="99")
    assert proute["backend"] == "metal" and proute["gpu_layers"] == 1 < proute["layers"], proute
    assert _gap(cpu, part) < 1e-4


@pytest.mark.parametrize("quant", ["f32", "q8_0"])
def test_both_prefill_routes(runner_bin, fx, quant):
    if _caps(runner_bin) != "metal":
        pytest.skip("no Metal backend on this machine")
    check_prefill(str(runner_bin), str(fx[quant]), TEXT)


def test_an_adapter_serves_on_the_device(runner_bin, fx):
    if _caps(runner_bin) != "metal":
        pytest.skip("no Metal backend on this machine")
    base, _ = _score(runner_bin, fx["q8_0"], gpu="off")
    cpu, _ = _score(runner_bin, fx["q8_0"], "--lora", fx["adapter"], gpu="off")
    assert _gap(base, cpu) > 1e-2
    check_prefill(str(runner_bin), str(fx["q8_0"]), TEXT, "--lora", str(fx["adapter"]))


@pytest.mark.parametrize("quant", ["f32", "q8_0"])
def test_train_gpu_trains_the_cpu_adapter(runner_bin, fx, tmp_path, quant):
    if _caps(runner_bin) != "metal":
        pytest.skip("no Metal backend on this machine")

    def train(out, *extra):
        p = subprocess.run([str(runner_bin), "-m", str(fx[quant]), "--train", str(fx["rows"]), "--train-steps", "3",
                            "--lora-rank", "4", "--lr", "3e-2", "-t", "2", "--gpu", "off", "--train-out", str(out),
                            *extra], cwd=ROOT, capture_output=True, timeout=600)
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
        losses = [json.loads(row)["loss"] for row in p.stdout.splitlines() if row]
        assert len(losses) == 3
        return (out.read_bytes(), losses), json.loads(pathlib.Path(f"{out}.train.json").read_text())
    cpu, _ = train(tmp_path / "cpu.gguf")
    gpu, rec = train(tmp_path / "gpu.gguf", "--train-gpu")
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    assert gpu == cpu


def test_optional_post_norms_remain_rmsnorm(runner_bin, tmp_path):
    """Only the main LayerNorms own paired buffers. Post norms own a single vector."""
    if _caps(runner_bin) != "metal":
        pytest.skip("no Metal backend on this machine")
    model = tmp_path / "post.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--stablelm", "--post-norms", model],
                   check=True, stdout=subprocess.DEVNULL)
    cpu, _ = _score(runner_bin, model, gpu="off")
    device, route = _score(runner_bin, model, gpu="99")
    assert route["backend"] == "metal" and route["gpu_layers"] == route["layers"] > 0
    assert _gap(cpu, device) < 1e-4


def test_full_head_width_and_checked_norm_upload(runner_bin, tmp_path):
    if _caps(runner_bin) != "metal":
        pytest.skip("no Metal backend on this machine")
    model = tmp_path / "wide.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--stablelm", "--wide",
                    "--rope-dim", "16", model], check=True, stdout=subprocess.DEVNULL)
    cpu, _ = _score(runner_bin, model, gpu="off")
    device, route = _score(runner_bin, model, gpu="99")
    assert route["backend"] == "metal" and route["gpu_layers"] == route["layers"] > 0
    assert _gap(cpu, device) < 1e-4
    for table in ("attn_norm", "ffn_norm"):
        got, r = _score(runner_bin, model, gpu="99", env={"RUNNER_METAL_INIT_INJECT_FAILURE": "const:" + table})
        assert r["backend"] == "cpu" and got == cpu


def test_parallel_flag_without_second_norm_is_refused(runner_bin, fx, tmp_path):
    """The converter sets the flag on sequential exports too. Check the actual tensors."""
    raw = fx["f32"].read_bytes()
    key = b"blk.0.ffn_norm.weight"
    assert raw.count(key) == 1
    model = tmp_path / "missing.gguf"
    model.write_bytes(raw.replace(key, b"blk.0.zzz_norm.weight"))
    p = subprocess.run([runner_bin, "-m", model, "--gpu", "off", "-p", TEXT, "--score", "5"],
                       capture_output=True, timeout=60)
    assert p.returncode and b"missing tensor " + key in p.stderr, p.stderr[-500:]
