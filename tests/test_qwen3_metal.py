"""Qwen3 and Qwen3MoE on the Apple GPU, in the published files' shapes.

scripts/make-test-qwen3moe.py writes an F32 pair; the runner's own --rewrite derives the rows' layouts from it:

- selective: qwen3moe, 128 experts top 8, Q4_0 experts, Q8_0 attention, embedding and untied output
  (Qwen3-30B-A3B-expq4_0-attnq8_0);
- keep120: 120 experts, Q4_K gate and up banks, Q6_K and Q4_K down banks, Q4_K / Q8_0 / Q6_K / Q5_K attention,
  a Q4_K embedding and a Q6_K output (Qwen3-Coder-30B-A3B keep-120 Q4_K_M), both as --prune-experts writes it
  (a per-layer count) and as the export declares it (a scalar count);
- merged: dense qwen3 with a tied output, Q8_0 throughout (the merged Qwen3-4B ToolUse export).

Each runs whole on Metal (every layer, no expert on the host) and is checked against the CPU for single-row scores within
1e-4, both prefill routes (tests/_metal_score.py: the matvec route within 1e-4, the tiled route by the top-20
criteria, the grouped expert MMA on the MoE layouts), an adapter trained on the CPU served on the device, and
--train-gpu training the CPU's adapter to the byte with every tensor on the device and products in both directions.

These layout comparisons detect regressions. test_qwen3_autograd.py checks the model equations independently.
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
TEXT = "the quick brown fox jumps over the lazy dog and the runner trains the adapter on the device " * 3
ATTN = [{"match": "attn_q.weight", "type": "q4_k"}, {"match": "attn_k.weight", "type": "q8_0"},
        {"match": "attn_v.weight", "type": "q6_k"}, {"match": "attn_output.weight", "type": "q5_k"},
        {"name": "output.weight", "type": "q6_k"}, {"name": "token_embd.weight", "type": "q4_k"}]
PLANS = {
    "selective": [{"match": "_exps.weight", "type": "q4_0"}] +
                 [{"match": f"attn_{p}.weight", "type": "q8_0"} for p in ("q", "k", "v", "output")] +
                 [{"name": "output.weight", "type": "q8_0"}, {"name": "token_embd.weight", "type": "q8_0"}],
    "keep120": [{"match": "blk.0.ffn_down_exps", "type": "q6_k"}, {"match": "_exps.weight", "type": "q4_k"}] + ATTN,
}
MOE = ("selective", "keep120", "keep120-scalar")
ALL = MOE + ("merged",)


@pytest.fixture(scope="module")
def fx(tmp_path_factory, runner_bin):
    out = subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE, check=True, text=True).stdout
    if (json.loads(out).get("gpu") or {}).get("backend") != "metal":
        pytest.skip("no Metal backend on this machine")
    d = tmp_path_factory.mktemp("qwen3-metal")
    gen = [sys.executable, str(ROOT / "scripts/make-test-qwen3moe.py")]
    subprocess.run(gen + [str(d / "f32")], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    subprocess.run(gen + [str(d / "f32-120")], check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
                   env={**os.environ, "QWEN3MOE_TEST_EXPERTS": "120"})
    keep = d / "keep.json"   # an uneven survivor set per layer, as a pruning pass leaves
    keep.write_text(json.dumps({f"layer_{layer}": [e for e in range(128) if (e * 37 + layer * 11) % 16 != 3]
                                for layer in range(2)}))
    assert all(len(v) == 120 for v in json.loads(keep.read_text()).values())
    files = {}

    def rewrite(name, src, *extra):
        files[name] = d / f"{name}.gguf"
        subprocess.run([str(runner_bin), "-m", str(src), "--rewrite", str(files[name]), *extra], check=True,
                       cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for name, plan in PLANS.items():
        (d / f"{name}.json").write_text(json.dumps({"default": "keep", "rules": plan}))
    rewrite("selective", d / "f32-moe.gguf", "--type-plan", d / "selective.json", "--type-plan-strict")
    rewrite("keep120", d / "f32-moe.gguf", "--type-plan", d / "keep120.json", "--type-plan-strict",
            "--prune-experts", keep)
    rewrite("keep120-scalar", d / "f32-120-moe.gguf", "--type-plan", d / "keep120.json", "--type-plan-strict")
    rewrite("merged", d / "f32-dense.gguf", "--quant", "q8_0")
    for f in d.glob("f32*.gguf"):
        f.unlink()   # the F32 sources are 200 MB; the rows are 30 MB
    rows = d / "rows.jsonl"
    rows.write_text('{"prompt": "the quick brown", "completion": " fox jumps over"}\n'
                    '{"prompt": "the runner", "completion": " trains the adapter"}\n')
    files["rows"] = rows
    files["adapter"] = {}
    for name in ALL:
        files["adapter"][name] = d / f"{name}-lora.gguf"
        p = subprocess.run([str(runner_bin), "-m", str(files[name]), "--train", str(rows), "--train-steps", "3",
                            "--lora-rank", "4", "-t", "2", "--gpu", "off", "--train-out",
                            str(files["adapter"][name])], cwd=ROOT, capture_output=True, timeout=600)
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    return files


def _score(runner_bin, model, *extra, gpu):
    p = subprocess.run([str(runner_bin), "-m", str(model), "-p", TEXT, "--score", "20", "-t", "2", "-c", "512", "--gpu", gpu,
                        *map(str, extra)], cwd=ROOT, capture_output=True, timeout=300,
                       env={**os.environ, "RUNNER_SCORE_CHUNKED": "0"})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-600:]
    route = next(json.loads(s[len("score: route "):]) for s in err.splitlines() if s.startswith("score: route "))
    return json.loads(p.stdout)["logprobs"], route


@pytest.mark.parametrize("name", ALL)
def test_single_row_scores_match_the_cpu_on_a_whole_device_load(runner_bin, fx, name):
    cpu, _ = _score(runner_bin, fx[name], gpu="off")
    metal, route = _score(runner_bin, fx[name], gpu="99")
    assert route["backend"] == "metal" and not route["fallback"], route
    assert route["gpu_layers"] == route["layers"] > 0 and not route["experts_on_host"], route
    assert route["moe_layers"] == (route["layers"] if name in MOE else 0), route
    assert len(cpu) == len(metal) > 0
    assert max(abs(a - b) for a, b in zip(cpu, metal)) < 1e-4


@pytest.mark.parametrize("name", ALL)
def test_both_prefill_routes(runner_bin, fx, name):
    check_prefill(str(runner_bin), str(fx[name]), TEXT, grouped=name in MOE)


@pytest.mark.parametrize("name", ALL)
def test_an_adapter_trained_on_the_cpu_serves_on_the_device(runner_bin, fx, name):
    base, _ = _score(runner_bin, fx[name], gpu="off")
    adapted, _ = _score(runner_bin, fx[name], "--lora", fx["adapter"][name], gpu="off")
    assert len(base) == len(adapted) > 0
    assert max(abs(a - b) for a, b in zip(base, adapted)) > 1e-2
    check_prefill(str(runner_bin), str(fx[name]), TEXT, "--lora", str(fx["adapter"][name]),
                  grouped=name in MOE)


@pytest.mark.parametrize("name", ALL)
def test_train_gpu_trains_the_cpu_adapter_with_every_tensor_on_the_device(runner_bin, fx, tmp_path, name):
    out = tmp_path / "gpu.gguf"
    p = subprocess.run([str(runner_bin), "-m", str(fx[name]), "--train", str(fx["rows"]), "--train-steps", "3",
                        "--lora-rank", "4", "-t", "2", "--gpu", "off", "--train-gpu", "--train-out", str(out)],
                       cwd=ROOT, capture_output=True, timeout=600, env={**os.environ, "RUNNER_TRAIN_PROF": "1"})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-600:]
    prod = json.loads(pathlib.Path(str(out) + ".train.json").read_text())["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert len(counts) >= 3 and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-600:]
    assert out.read_bytes() == fx["adapter"][name].read_bytes()
