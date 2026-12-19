"""Metal inference, adapter serving and training for a small MiMo V2.6 Distill Qwen 9B fixture.

The fixture keeps the published ratio of two value heads per key head,
rotates a quarter of each attention head and mixes Q4_K, Q6_K and Q8_0.
The DeltaNet alpha and beta projections stay in F32. The CPU supplies the
score and adapter references. The model support table also compares the
published GGUF with its float32 parent.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT = "the quick brown fox jumps over the lazy dog and then the dog sleeps under the old oak tree"
CORPUS = "the runner trains the adapter and the adapter learns the corpus. " * 4
PLAN = ROOT / "tests/fixtures/mimo-q4km.json"


@pytest.fixture(scope="module")
def runner_bin():
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    if not exe.exists():
        pytest.skip("runner binary not built")
    caps = json.loads(subprocess.run([str(exe), "--caps"], capture_output=True, text=True).stdout)
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("no Metal backend on this machine")
    return exe


@pytest.fixture(scope="module")
def mimo(runner_bin, tmp_path_factory):
    d = tmp_path_factory.mktemp("mimo")
    env = {**os.environ, "ORNITH_TEST_STATE": "64", "ORNITH_TEST_FF": "256", "ORNITH_TEST_ROPE": "16"}
    subprocess.run([sys.executable, ROOT / "scripts/make-test-ornith.py", str(d / "f32.gguf")], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL, env=env)
    p = subprocess.run([str(runner_bin), "-m", str(d / "f32.gguf"), "--quantize", str(d / "q4km.gguf"),
                        "--type-plan", str(PLAN)], capture_output=True, cwd=ROOT, timeout=120)
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-400:]
    sys.path.insert(0, str(ROOT / "scripts"))
    from gguf_fixture import read_header_typed
    with open(d / "q4km.gguf", "rb") as f:
        kv, tensors, _ = read_header_typed(f)
    types = {name: dtype for name, _, dtype, _ in tensors}
    assert [types[f"blk.{i}.attn_qkv.weight"] for i in range(3)] == [8, 12, 12]
    assert [types[f"blk.{i}.attn_gate.weight"] for i in range(3)] == [12, 14, 8]
    assert [types[f"blk.{i}.ssm_out.weight"] for i in range(3)] == [8, 14, 8]
    for i in range(3):
        assert types[f"blk.{i}.ssm_alpha.weight"] == types[f"blk.{i}.ssm_beta.weight"] == 0
    assert [types[f"blk.3.attn_{proj}.weight"] for proj in ("q", "k", "v", "output")] == [12, 8, 8, 8]
    assert dict(kv)["qwen35.rope.dimension_count"][1] == 16
    assert list(dict(kv)["qwen35.rope.dimension_sections"][1]) == [3, 3, 2, 0]
    return d / "q4km.gguf"


def _score(runner_bin, model, out, gpu, chunked, *extra):
    env = {**os.environ, "RUNNER_SCORE_CHUNKED": "1" if chunked else "0", **({"RUNNER_METAL_MM": "0"} if chunked else {})}
    p = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", gpu, "-t", "2", "-c", "256", *map(str, extra),
                        "--score", "-p", TEXT, "--score-out", str(out)], cwd=ROOT, capture_output=True, timeout=120,
                       env=env)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = next((json.loads(l[len("score: route "):]) for l in err.splitlines() if l.startswith("score: route ")), None)
    return json.loads(pathlib.Path(out).read_text())["logprobs"], rec, err


def _gap(a, b):
    assert len(a) == len(b) > 0
    return max(abs(x - y) for x, y in zip(a, b))


@pytest.mark.parametrize("chunked", [False, True])
def test_every_qwen35_adapter_site_serves_on_the_device_in_the_published_mix(runner_bin, mimo, tmp_path, chunked):
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(mimo), str(tmp_path / "ad")], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL, env={**os.environ, "LORA_TARGETS": "qwen35", "LORA_ALPHA": "16"})
    adapter = tmp_path / "ad.adapter.gguf"
    base, _, _ = _score(runner_bin, mimo, tmp_path / "b.json", "off", chunked)
    cpu, _, _ = _score(runner_bin, mimo, tmp_path / "c.json", "off", chunked, "--lora", adapter)
    dev, rec, err = _score(runner_bin, mimo, tmp_path / "d.json", "99", chunked, "--lora", adapter)
    assert rec["backend"] == "metal" and rec["gpu_layers"] == rec["layers"] and not rec["fallback"], rec
    if chunked:
        assert rec["paths"]["keep"]["rows_max"] > 1, rec
    else:
        assert set(rec["paths"]) == {"solo"} and rec["paths"]["solo"]["rows_max"] == 1, rec
    assert "adapter on device" in err, err[-800:]
    assert _gap(cpu, dev) < 1e-4 and _gap(base, cpu) > 1e-2, (_gap(cpu, dev), _gap(base, cpu))


def _train(runner_bin, model, out, *extra):
    corpus = pathlib.Path(out).parent / "corpus.txt"
    corpus.write_text(CORPUS)
    p = subprocess.run([str(runner_bin), "train", str(corpus), "-m", str(model), "--steps", "4", "--save-every", "2",
                        "--lr", "3e-3", "-s", "19", "-t", "2", "--train-ctx", "16", "--out", str(out), *map(str, extra)],
                       cwd=ROOT, capture_output=True, timeout=300, env={**os.environ, "RUNNER_TRAIN_PROF": "1"})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = json.loads(pathlib.Path(str(out) + ".train.json").read_text())
    return pathlib.Path(out).read_bytes(), [json.loads(l)["loss"] for l in p.stdout.splitlines() if l], err, rec


def test_device_training_is_the_cpu_runs_bytes_in_the_published_mix(runner_bin, mimo, tmp_path):
    cpu, lc, _, _ = _train(runner_bin, mimo, tmp_path / "cpu.gguf")
    dev, ld, err, rec = _train(runner_bin, mimo, tmp_path / "dev.gguf", "--train-gpu")
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert len(counts) == 4 and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-800:]
    assert len(ld) == 4 and ld == lc and dev == cpu
    resumed, tail, _, _ = _train(runner_bin, mimo, tmp_path / "r.gguf", "--train-gpu", "--resume",
                                 str(tmp_path / "cpu.gguf") + ".step-00002")
    assert tail == ld[2:] and resumed == dev
