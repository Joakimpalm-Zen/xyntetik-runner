"""muse-glimmer (Meta Muse Glimmer 30B): dense, afmoe-style gated attention,
QK norms, sandwich norms at a fixed 1e-8 eps, SWA with a bool pattern array
whose full-attention layers are NoPE, a scaled+softcapped logit head, and an
UNTIED output projection.

The fixtures scale the real geometry down but keep its shape: head_dim is
deliberately decoupled from n_embd/n_head (the real model is 32x128 = 4096
against n_embd 6656), the sliding pattern is the real 3-local:1-global array,
and logit_scale/softcapping are declared. Real-model math is gated separately
against llama.cpp b10353 (greedy identity); these tests pin the structural
behaviors a green build cannot fake: the file loads through admission, decoding
is deterministic, and the gate/pattern tensors actually participate. On Metal
(the wide fixture: 256 wide, heads 24 wide), an adapter on all seven supported projections of block zero
serves on the device as the CPU scores it, and --train-gpu gives the CPU run's
adapter and losses with every product on the device (make test-metal-muse holds
the logits to the tight bound).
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
                    "--muse-glimmer", *extra, str(path)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return path


def _gen(runner_bin, model):
    proc = subprocess.run(
        [runner_bin, "-m", str(model), "-p", "hello world", "-n", "12",
         "--temp", "0", "--gpu", "off"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    return proc.stdout


def test_loads_and_decodes_deterministically(runner_bin, tmp_path):
    """Admission plus a stable greedy decode: same file, same output."""
    model = _make(tmp_path, "muse")
    assert _gen(runner_bin, model) == _gen(runner_bin, model)


def test_attention_gate_participates(runner_bin, tmp_path):
    """A zeroed attn_gate (sigmoid -> flat 0.5) must change the output; a
    build that loads the tensor but never multiplies it in would pass the
    determinism test and fail here."""
    gated = _gen(runner_bin, _make(tmp_path, "muse_gate"))
    flat = _gen(runner_bin, _make(tmp_path, "muse_flat", "--muse-gate-flat"))
    assert gated != flat


def test_swa_pattern_array_is_read(runner_bin, tmp_path):
    """The default fixture's 4th layer is full-attention AND NoPE (the muse
    rule: rope only on sliding layers). An all-sliding pattern array ropes
    every layer, so ignoring the array collapses the two fixtures."""
    patterned = _gen(runner_bin, _make(tmp_path, "muse_pat"))
    all_swa = _gen(runner_bin, _make(tmp_path, "muse_allswa", "--muse-all-swa"))
    assert patterned != all_swa


def _metal(runner_bin):
    caps = json.loads(subprocess.run([str(runner_bin), "--caps"], capture_output=True, text=True).stdout)
    return (caps.get("gpu") or {}).get("backend") == "metal"


def _wide(runner_bin, tmp_path, quant):
    f32 = _make(tmp_path, "muse_wide", "--wide")
    if quant == "f32":
        return f32
    out = tmp_path / f"muse_wide_{quant}.gguf"
    p = subprocess.run([str(runner_bin), "-m", str(f32), "--quantize", str(out), "--quant", quant], cwd=ROOT,
                       capture_output=True, timeout=120)
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-400:]
    return out


LONG = "the quick brown fox jumps over the lazy dog and then the dog sleeps under the old oak tree while the cat watches"


def _score(runner_bin, model, out, gpu, chunked, *extra):
    env = {**os.environ, "RUNNER_SCORE_CHUNKED": "1" if chunked else "0", "RUNNER_METAL_MM": "0"}
    p = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", gpu, "-t", "2", "-c", "256", *map(str, extra),
                        "--score", "-p", LONG, "--score-out", str(out)], cwd=ROOT, capture_output=True, timeout=120,
                       env=env)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = next((json.loads(l[len("score: route "):]) for l in err.splitlines() if l.startswith("score: route ")), None)
    return json.loads(pathlib.Path(out).read_text())["logprobs"], rec, err


@pytest.mark.parametrize("quant", ["f32", "q4_k"])
def test_metal_serves_all_seven_block_zero_projections(runner_bin, tmp_path, quant):
    if not _metal(runner_bin):
        pytest.skip("no Metal backend on this machine")
    m = _wide(runner_bin, tmp_path, quant)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(m), str(tmp_path / "ad")], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL, env={**os.environ, "LORA_TARGETS": "all", "LORA_ALPHA": "16"})
    for chunked in (False, True):
        base, _, _ = _score(runner_bin, m, tmp_path / "b.json", "off", chunked)
        cpu, _, _ = _score(runner_bin, m, tmp_path / "c.json", "off", chunked, "--lora", tmp_path / "ad.adapter.gguf")
        dev, rec, err = _score(runner_bin, m, tmp_path / "d.json", "99", chunked, "--lora", tmp_path / "ad.adapter.gguf")
        assert rec["backend"] == "metal" and rec["gpu_layers"] == rec["layers"] and not rec["fallback"], rec
        assert len(cpu) == len(dev) == len(base) > 0
        if chunked:
            assert rec["paths"]["keep"]["rows_max"] > 1, rec
        else:
            assert set(rec["paths"]) == {"solo"} and rec["paths"]["solo"]["rows_max"] == 1, rec
        assert "adapter on device" in err, err[-800:]
        gap = max(abs(x - y) for x, y in zip(cpu, dev))
        assert gap < 1e-4 and max(abs(x - y) for x, y in zip(base, cpu)) > 1e-2, (chunked, gap)


@pytest.mark.parametrize("quant", ["f32", "q8_0", "q4_k"])
def test_metal_training_gives_the_cpus_adapter(runner_bin, tmp_path, quant):
    if not _metal(runner_bin):
        pytest.skip("no Metal backend on this machine")
    m = _wide(runner_bin, tmp_path, quant)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("the runner trains the adapter and the adapter learns the corpus. " * 4)
    runs = {}
    for arm, extra in (("cpu", ()), ("dev", ("--train-gpu",))):
        out = tmp_path / f"{arm}.gguf"
        p = subprocess.run([str(runner_bin), "train", str(corpus), "-m", str(m), "--steps", "4", "--lr", "3e-3",
                            "-s", "19", "-t", "2", "--train-ctx", "16", "--out", str(out), *extra], cwd=ROOT,
                           capture_output=True, timeout=300, env={**os.environ, "RUNNER_TRAIN_PROF": "1"})
        err = p.stderr.decode(errors="replace")
        assert p.returncode == 0, err[-800:]
        runs[arm] = (out.read_bytes(), [json.loads(l)["loss"] for l in p.stdout.splitlines() if l], err, out)
    (ac, lc, _, _), (ad, ld, ed, od) = runs["cpu"], runs["dev"]
    assert len(ld) == 4 and ld == lc and ad == ac
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", ed)
    assert len(counts) == 4 and all(int(a) > 0 and int(b) > 0 for a, b in counts), ed[-800:]
    prod = json.loads(pathlib.Path(str(od) + ".train.json").read_text())["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] == 65 and prod["tensors_on_cpu"] == 0, prod
