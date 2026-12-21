"""mistral3 (R4.4): Ministral 3, Devstral Small 2 and Magistral Small 1.2.

The architecture is llama with two additions, both read from the converter's
keys (llama.cpp conversion/mistral3.py):

- the llama 4 attention temperature (transformers' llama_4_scaling_beta,
  attention.temperature_scale) on EVERY layer's Q after its rope, at
  1 + beta * ln(1 + floor(pos / original context)); llama 4 applies the same
  factor only on the layers that skip rope;
- YaRN whose magnitude factor comes from transformers' mscale_all_dim
  (rope.scaling.yarn_log_multiplier): get_mscale(f, 1) / get_mscale(f, m),
  which is 1 for Ministral 3, not the default 1 + 0.1 ln f.

Neither is visible in a short toy's text. The gates read the post-rope Q of
layer 0 (RUNNER_DEBUG_ACT), whose input is the same embedding in every
fixture, so the ratio of two fixtures' Q sums is exactly the factor that
differs between them.
"""
import json
import math
import os
import pathlib
import re
import subprocess
import sys

import pytest

from _metal_score import check_prefill

ROOT = pathlib.Path(__file__).resolve().parents[1]


def make(tmp, name, *extra):
    out = tmp / f"{name}.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(out), *extra],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return out


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mistral3")
    return {
        # BETA,ORIG,FACTOR,LOGMUL; a 2-position original context makes the
        # temperature live from position 2
        "temp": make(tmp, "temp", "--arch", "mistral3", "--mistral3-rope", "0.5,2,16,1"),
        "notemp": make(tmp, "notemp", "--arch", "mistral3", "--mistral3-rope", "0,2,16,1"),
        "nolog": make(tmp, "nolog", "--arch", "mistral3", "--mistral3-rope", "0,2,16,0"),
    }


def q_layer0(runner_bin, model, extra_env=None):
    """(last position, layer 0's post-rope Q sum) for the prompt's last row."""
    p = subprocess.run([str(runner_bin), "-m", str(model), "-p", "hello world", "-n", "1",
                        "--temp", "0", "--gpu", "off"], cwd=ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120,
                       env={**os.environ, "RUNNER_DEBUG_ACT": "1", **(extra_env or {})})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-600:]
    head = re.search(r"^ACT ==== forward n=(\d+) pos=(\d+) arch=mistral3", err, re.M)
    q0 = re.search(r"^ACT L0\s+q-post-rope\s+.*?sum=([+-][0-9.]+)", err, re.M)
    assert head and q0, err[-600:]
    return int(head.group(1)) + int(head.group(2)) - 1, float(q0.group(1))


def test_the_temperature_scales_every_layers_q_after_rope(runner_bin, fx):
    pos, with_t = q_layer0(runner_bin, fx["temp"])
    pos2, without = q_layer0(runner_bin, fx["notemp"])
    assert pos == pos2 and pos >= 2
    want = 1.0 + 0.5 * math.log(1.0 + math.floor(pos / 2))
    # layer 0 ropes (mistral3 has no NoPE layers): under llama 4's rule the
    # factor would not apply here at all and the ratio would be 1
    assert with_t / without == pytest.approx(want, rel=2e-5)


def test_yarn_log_multiplier_sets_the_magnitude_factor(runner_bin, fx):
    _, log1 = q_layer0(runner_bin, fx["notemp"])
    _, nolog = q_layer0(runner_bin, fx["nolog"])
    f = 16.0
    # with mscale_all_dim 1 the factor is 1; without the key, 1 + 0.1 ln f
    assert log1 / nolog == pytest.approx(1.0 / (1.0 + 0.1 * math.log(f)), rel=2e-5)


def test_a_temperature_without_its_original_context_is_refused(runner_bin, tmp_path):
    bad = make(tmp_path, "bad", "--arch", "mistral3", "--mistral3-rope", "0.5,0,16,1")
    p = subprocess.run([str(runner_bin), "-m", str(bad), "-p", "hi", "-n", "1", "--gpu", "off"],
                       cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    assert p.returncode != 0
    assert "original_context_length" in p.stderr.decode(errors="replace")


def test_metal_matches_cpu_with_the_temperature_live(runner_bin, fx):
    caps = json.loads(subprocess.run([str(runner_bin), "--caps"], cwd=ROOT,
                                     stdout=subprocess.PIPE, timeout=120).stdout.decode())
    if ((caps.get("gpu") or {}).get("backend")) != "metal":
        pytest.skip("no Metal backend on this machine")
    outs = {}
    for gpu in ("off", "auto"):
        p = subprocess.run([str(runner_bin), "-m", str(fx["temp"]), "-p", "hello world", "-n", "12",
                            "--temp", "0", "--gpu", gpu], cwd=ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
        assert p.returncode == 0
        outs[gpu] = (p.stdout, p.stderr.decode(errors="replace"))
    assert "Metal backend" in outs["auto"][1], outs["auto"][1][-400:]
    assert outs["off"][0] == outs["auto"][0], "Metal output differs from CPU"


# ---- Devstral Small 2 on the Apple GPU (Metal parity): the real files are Q4_K_M (Q4_K and Q6_K) and Q8_0 at a
# 5120 width; these fixtures give mistral3's temperature a live range in a short text (beta 0.1, Devstral's
# llama_4_scaling_beta, over an 8-position original context, so it grows from position 8 on) and rows long
# enough for the K-quants (width 256, FFN 512, heads of 64), in F32 and quantized by the runner itself.
LONG = ("the quick brown fox jumps over the lazy dog and then the dog sleeps under the old oak tree by the river "
        "while the fox runs far away into the hills where the wind blows cold and the night falls slowly over the "
        "quiet valley")
DEV_TYPES = ("f32", "q8_0", "q4_k", "q6_k")


def _backend(runner_bin):
    caps = json.loads(subprocess.run([str(runner_bin), "--caps"], cwd=ROOT,
                                     stdout=subprocess.PIPE, timeout=120).stdout.decode())
    return (caps.get("gpu") or {}).get("backend")


@pytest.fixture(scope="module")
def dev(runner_bin, tmp_path_factory):
    if _backend(runner_bin) != "metal":
        pytest.skip("no Metal backend on this machine")
    tmp = tmp_path_factory.mktemp("devstral")
    shape = ("--n-embd", "256", "--n-ff", "512", "--head-dim", "64")
    out = {"f32": make(tmp, "m3", "--arch", "mistral3", "--mistral3-rope", "0.1,8,16,1", *shape),
           "notemp": make(tmp, "m3-notemp", "--arch", "mistral3", "--mistral3-rope", "0,8,16,1", *shape)}
    for q in DEV_TYPES[1:]:
        out[q] = tmp / f"m3-{q}.gguf"
        p = subprocess.run([str(runner_bin), "--gpu", "off", "-m", str(out["f32"]), "--quantize", str(out[q]),
                            "--quant", q], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    return out


def _score(runner_bin, model, out, gpu, *extra):
    p = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", gpu, "-t", "2", "-c", "512", *extra,
                        "--score", "-p", LONG, "--score-out", str(out)], cwd=ROOT,
                       env={**os.environ, "RUNNER_SCORE_CHUNKED": "0"},
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    route = None
    for line in err.splitlines():
        if line.startswith("score: route "):
            route = json.loads(line[len("score: route "):])
    assert route and route["paths"]["solo"]["rows_max"] == 1, route
    result = json.loads(out.read_text())
    expected = "cpu" if gpu == "off" else "metal"
    assert result["n_scored"] == len(result["logprobs"]) == 312
    assert len(result["tokens"]) == 313
    assert all(math.isfinite(x) and x <= 0 for x in result["logprobs"])
    assert route and route["backend"] == result["score_route"]["backend"] == expected, err[-800:]
    assert route["layers"] == 2 and route["gpu_layers"] == (0 if gpu == "off" else 2)
    assert not route.get("fallback"), route
    return result, err


def _gap(a, b):
    assert a["tokens"] == b["tokens"]
    return max(abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"]))


@pytest.mark.parametrize("qtype", DEV_TYPES)
def test_metal_scores_match_cpu_with_the_temperature_live(runner_bin, dev, tmp_path, qtype):
    """312 positions in solo and batched scoring, the temperature changing from position 8 on, every layer on the
    Apple GPU. Solo and matvec scores stay within 1e-4 of CPU. The optimized prefill uses the distribution
    comparison in check_prefill. The CPU's
    temperature is anchored by the gates above; the control shows this one can see it: dropping the temperature
    (beta 0) moves the CPU's scores by more than 100 times the bound."""
    cpu, _ = _score(runner_bin, dev[qtype], tmp_path / "cpu.json", "off")
    gpu, err = _score(runner_bin, dev[qtype], tmp_path / "gpu.json", "99")
    assert _gap(cpu, gpu) < 1e-4, (qtype, _gap(cpu, gpu))
    check_prefill(runner_bin, dev[qtype], LONG)
    if qtype == "f32":
        notemp, _ = _score(runner_bin, dev["notemp"], tmp_path / "notemp.json", "off")
        assert _gap(cpu, notemp) > 100 * 1e-4, _gap(cpu, notemp)


def test_metal_serves_a_lora_with_the_temperature_live(runner_bin, dev, tmp_path):
    """An adapter on every projection, applied on the device (the load says so) with the temperature live:
    within 1e-4 of the CPU serving the same adapter (measured 9.5e-6), while the adapter itself moves the scores
    by far more."""
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(dev["f32"]), str(tmp_path / "ad")],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    lora = ("--lora", str(tmp_path / "ad.full.gguf"))
    base, _ = _score(runner_bin, dev["f32"], tmp_path / "base.json", "off")
    cpu, _ = _score(runner_bin, dev["f32"], tmp_path / "cpu.json", "off", *lora)
    gpu, err = _score(runner_bin, dev["f32"], tmp_path / "gpu.json", "99", *lora)
    assert "gpu: adapter on device for 2 blocks" in err, err[-800:]
    assert _gap(cpu, gpu) < 1e-4, _gap(cpu, gpu)
    assert _gap(base, cpu) > 1e-2, _gap(base, cpu)
    check_prefill(runner_bin, dev["f32"], LONG, *lora)


@pytest.mark.parametrize("qtype", DEV_TYPES)
def test_metal_training_gives_the_cpus_adapter(runner_bin, dev, tmp_path, qtype):
    """--train-gpu on the Apple GPU: the weight products of every step on the device (the profile's counts, the
    record's placement) and, for these four weight types, each product in the CPU's own order (test-train-gpu
    holds it byte for byte), so four steps give the CPU run's losses and its adapter's bytes."""
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("the runner trains the adapter and the adapter learns the corpus. " * 3)
    runs = {}
    for arm in ("cpu", "gpu"):
        out = tmp_path / f"{arm}.gguf"
        cmd = [str(runner_bin), "-m", str(dev[qtype]), "--train", str(corpus), "--train-steps", "4",
               "--lr", "3e-3", "--train-out", str(out), "-t", "2"] + (["--train-gpu"] if arm == "gpu" else [])
        p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600,
                           env={**os.environ, "RUNNER_TRAIN_PROF": "1"})
        err = p.stderr.decode(errors="replace")
        assert p.returncode == 0, err[-800:]
        runs[arm] = ([json.loads(l)["loss"] for l in p.stdout.splitlines() if l], out, err)
    (lc, ac, _), (lg, ag, eg) = runs["cpu"], runs["gpu"]
    assert len(lc) == 4 and lc == lg, (lc, lg)
    assert all(math.isfinite(loss) and loss > 0 for loss in lg)
    assert ac.stat().st_size > 0 and ac.read_bytes() == ag.read_bytes()
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", eg)
    assert len(counts) == 4 and all(int(a) > 0 and int(b) > 0 for a, b in counts), counts
    prod = json.loads(pathlib.Path(str(ag) + ".train.json").read_text())["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] == 15 and prod["tensors_on_cpu"] == 0, prod
