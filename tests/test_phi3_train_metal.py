"""Phi-3.5-mini LoRA training on Metal with the published weight types and both LongRoPE factor sets."""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

from _metal_score import check_prefill

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
KQ_PLAN = {"default": "keep", "rules": [{"match": "attn_qkv.weight", "type": "q5_k"},
                                        {"match": "ffn_up.weight", "type": "q4_k"},
                                        {"match": "attn_output.weight", "type": "q4_k"},
                                        {"match": "ffn_down.weight", "type": "q6_k"}]}
# Keep the token IDs fixed across cache precision and device choices. LongRoPE switches by sequence length.
ROWS = {ctx: {"prompt_tokens": [21, 31, 41], "completion_tokens": list(range(51, 51 + n))}
        for ctx, n in [(32, 16), (128, 48)]}


def _caps(runner_bin):
    out = subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE, check=True, text=True).stdout
    return (json.loads(out).get("gpu") or {}).get("backend")


@pytest.fixture(scope="module")
def fx(tmp_path_factory, runner_bin):
    if _caps(runner_bin) != "metal":
        pytest.skip("the Metal training smoke needs an Apple GPU")
    d = tmp_path_factory.mktemp("phi3-train")
    from gguf_fixture import read_header
    out = {}
    for mini in (False, True):
        base = d / ("mini.gguf" if mini else "phi3.gguf")
        shape = ["--phi3-mini"] if mini else ["--arch", "phi3", "--wide"]
        subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", *shape,
                        "--longrope-orig", "32", base], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        # One down projection of each type, plus a separate output head.
        rules = [{"name": "output.weight", "type": "q6_k"}, {"name": "token_embd.weight", "type": "q4_k"},
                 {"name": "blk.1.ffn_down.weight", "type": "q4_k"}] if mini else []
        plan = d / "kq.json"
        plan.write_text(json.dumps({**KQ_PLAN, "rules": rules + KQ_PLAN["rules"]}))
        for name, args in (("q4_k_m", ["--type-plan", plan]), ("q8_0", ["--quant", "q8_0"])):
            key = "mini-" + name if mini else name
            dst = d / f"phi3-{key}.gguf"
            subprocess.run([runner_bin, "-m", base, "--rewrite", dst, *args], check=True, cwd=ROOT,
                           capture_output=True, timeout=300)
            if mini:
                with dst.open("rb") as f:
                    meta, tensors, _ = read_header(f)
                assert meta["phi3.attention.head_count"] == meta["phi3.attention.head_count_kv"] == 8
                types = {k: t for k, shape, t, _ in tensors if len(shape) == 2}
                assert len(types) == 10
                expected = {"token_embd.weight": 12, "output.weight": 14}
                for layer in (0, 1):
                    for proj, dtype in (("attn_qkv", 13), ("attn_output", 12), ("ffn_up", 12),
                                        ("ffn_down", 12 if layer else 14)):
                        expected[f"blk.{layer}.{proj}.weight"] = dtype
                assert types == (expected if name == "q4_k_m" else dict.fromkeys(expected, 8))
            out[key] = dst
    return out


def _train(runner_bin, model, out, ctx, *extra):
    rows = out.parent / f"rows-{ctx}.jsonl"
    rows.write_text(json.dumps(ROWS[ctx]) + "\n")
    p = subprocess.run([str(runner_bin), "-m", str(model), "--train", str(rows), "--train-steps", "2", "--lora-rank",
                        "4", "--train-ctx", str(ctx), "--train-out", str(out), "-t", "2", *extra], cwd=ROOT,
                       capture_output=True, timeout=600, env=dict(os.environ, RUNNER_TRAIN_PROF="1"))
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    losses = [json.loads(line)["loss"] for line in p.stdout.splitlines() if line]
    assert len(losses) == 2
    return losses, out.read_bytes(), err, json.loads(pathlib.Path(str(out) + ".train.json").read_text())


def _score(runner_bin, model, gpu, *extra):
    p = subprocess.run([str(runner_bin), "-m", str(model), "-p", "the runner trains the adapter on the device",
                        "--score", "8", "--gpu", gpu, *extra], cwd=ROOT, capture_output=True, timeout=300,
                       env=dict(os.environ, RUNNER_SCORE_CHUNKED="0"))
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    doc = json.loads(p.stdout)
    route = next(json.loads(line.removeprefix("score: route ")) for line in p.stderr.decode().splitlines()
                 if line.startswith("score: route "))
    assert doc["score_route"]["backend"] == route["backend"]
    assert route["backend"] == ("cpu" if gpu == "off" else "metal") and not route["fallback"]
    if gpu != "off":
        assert b"gpu: adapter on device for 2 blocks" in p.stderr and route["gpu_layers"] == 2
    return doc["logprobs"]


@pytest.mark.parametrize("name", ["q4_k_m", "q8_0", "mini-q4_k_m", "mini-q8_0"])
@pytest.mark.parametrize("ctx", [32, 128], ids=["short-factors", "long-factors"])
def test_train_gpu_is_the_cpu_training_on_the_published_types(runner_bin, fx, tmp_path, name, ctx):
    from gguf_fixture import read_header
    ref, cpu, _, _ = _train(runner_bin, fx[name], tmp_path / "cpu.gguf", ctx)
    got, gpu, err, rec = _train(runner_bin, fx[name], tmp_path / "gpu.gguf", ctx, "--train-gpu")
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] == 15 and prod["tensors_on_cpu"] == 0, prod
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert len(counts) == 2 and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-800:]
    assert ref == got and gpu == cpu
    with (tmp_path / "gpu.gguf").open("rb") as f:
        _, tensors, _ = read_header(f)
    slots = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
    assert {t[0] for t in tensors} == {f"blk.{layer}.{slot}.weight.lora_{ab}" for layer in range(2)
                                       for slot in slots for ab in "ab"}
    # the adapter's slots are the split projections over the fused tensors, and Metal serves it as the CPU does
    base = _score(runner_bin, fx[name], "off")
    served_cpu = _score(runner_bin, fx[name], "off", "--lora", str(tmp_path / "gpu.gguf"))
    served_gpu = _score(runner_bin, fx[name], "auto", "--lora", str(tmp_path / "gpu.gguf"))
    assert max(abs(a - b) for a, b in zip(base, served_cpu)) > 1e-6
    assert max(abs(a - b) for a, b in zip(served_cpu, served_gpu)) < 1e-4
    check_prefill(runner_bin, fx[name], "the runner trains the adapter on the device",
                  "--lora", str(tmp_path / "gpu.gguf"))
