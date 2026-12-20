"""Metal inference and LoRA checks for Kvist's Muse Glimmer variants.

The 384-wide model has the published 12:1 GQA ratio, a query narrower
than the residual, a 128-aligned width, and Kvist's RoPE base, logit
scale and softcap. Use a separate 256-wide fixture for IQ3_S blocks.
The real mixed files use IQ3_S on aligned FFN down and attention output
matrices. Each fixture checks the format on a live projection.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _metal_score import check_prefill  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT = "the quick brown fox jumps over the lazy dog and the gate opens on every head of every layer " * 2
KVIST = ["--muse-glimmer", "--kvist-shape"]
CASES = {"f32": (KVIST, None), "bf16": (KVIST, "bf16"), "iq4_nl": (KVIST, "iq4_nl"), "q8_0": (KVIST, "q8_0"),
         "q5_0": (KVIST + ["--quant", "q5_0"], None), "iq3_s": (["--muse-glimmer", "--quant", "iq3_s"], None)}


@pytest.fixture(scope="module")
def fx(tmp_path_factory, runner_bin):
    out = subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE, check=True, text=True).stdout
    if (json.loads(out).get("gpu") or {}).get("backend") != "metal":
        pytest.skip("Metal only")
    d = tmp_path_factory.mktemp("kvist")
    sys.path.insert(0, str(ROOT / "scripts"))
    from gguf_fixture import read_header_typed

    expected = {"f32": 0, "bf16": 30, "iq4_nl": 20, "q8_0": 8, "q5_0": 6, "iq3_s": 21}
    files = {}
    for name, (args, rewrite) in CASES.items():
        src = d / f"{name}-src.gguf"
        subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", *args, str(src)], check=True, cwd=ROOT,
                       stdout=subprocess.DEVNULL)
        files[name] = src
        if rewrite:
            files[name] = d / f"{name}.gguf"
            subprocess.run([str(runner_bin), "-m", str(src), "--rewrite", str(files[name]), "--quant", rewrite],
                           check=True, cwd=ROOT, capture_output=True, timeout=300)
        with files[name].open("rb") as f:
            _, tensors, _ = read_header_typed(f)
        assert [t[2] for t in tensors if t[0].endswith(".ffn_down.weight")] == [expected[name]] * 8
    files["rows"] = d / "rows.jsonl"
    files["rows"].write_text('{"prompt": "hello world", "completion": ", again and again"}\n')
    return files


def _score(runner_bin, model, gpu):
    p = subprocess.run([str(runner_bin), "-m", str(model), "-p", TEXT, "--score", "20", "-t", "2", "-c", "512",
                        "--gpu", gpu], cwd=ROOT, capture_output=True, timeout=300,
                       env={**os.environ, "RUNNER_SCORE_CHUNKED": "0"})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-600:]
    route = next(json.loads(ln[len("score: route "):]) for ln in err.splitlines() if ln.startswith("score: route "))
    return json.loads(p.stdout)["logprobs"], route


@pytest.mark.parametrize("name", list(CASES))
def test_every_layer_on_the_device_and_the_cpus_scores(runner_bin, fx, name):
    cpu, _ = _score(runner_bin, fx[name], "off")
    metal, route = _score(runner_bin, fx[name], "99")
    assert route["backend"] == "metal" and not route["fallback"] and route["gpu_layers"] == route["layers"] > 0, route
    assert len(cpu) == len(metal) > 32 and set(route["paths"]) == {"solo"}
    assert max(abs(a - b) for a, b in zip(cpu, metal)) < 1e-4
    check_prefill(str(runner_bin), str(fx[name]), TEXT)


@pytest.mark.parametrize("name", list(CASES))
def test_train_gpu_trains_the_cpu_adapter(runner_bin, fx, tmp_path, name):
    def train(out, *extra):
        p = subprocess.run([str(runner_bin), "-m", str(fx[name]), "--train", str(fx["rows"]), "--train-steps", "2",
                            "--lora-rank", "4", "-t", "2", "--gpu", "off", "--train-out", str(out), *extra],
                           cwd=ROOT, capture_output=True, timeout=600,
                           env=dict(os.environ, RUNNER_TRAIN_PROF="1"))
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
        losses = [json.loads(line)["loss"] for line in p.stdout.splitlines() if line]
        assert len(losses) == 2
        counts = re.findall(rb"device: mm [0-9.]+s/([0-9]+) .*?mvt [0-9.]+s/([0-9]+)", p.stderr)
        if "--train-gpu" in extra:
            assert len(counts) == 2 and all(int(a) > 0 and int(b) > 0 for a, b in counts)
        else:
            assert not counts
        return (out.read_bytes(), losses), json.loads(pathlib.Path(f"{out}.train.json").read_text())
    cpu, _ = train(tmp_path / "cpu.gguf")
    gpu, rec = train(tmp_path / "gpu.gguf", "--train-gpu")
    assert gpu == cpu
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] == 65 and prod["tensors_on_cpu"] == 0, prod
