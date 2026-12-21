"""gpt-oss LoRA training on the CPU and with --train-gpu, in the published files' types.

scripts/make-test-moe.py's gptoss-train fixture (4 experts routed top 2, the router, gate, up and down biases, the
attention sinks, the alternating window) rewritten to the published gpt-oss-20b file's types: Q8_0 attention, embedding
and head, the F32 router, MXFP4 experts. Its keep30-style sibling drops one expert per layer with --prune-experts, which
slices the router, its bias and the three expert biases along with the banks (3 of 4 kept, still top 2), as the 30-expert
file keeps 30 of 32 at top 4.

The gradient itself is test-lora-grad's (the gptoss lines: finite differences through the clamped GLU, the biases, the
sinks and YaRN). Here: the CPU trains both files, and --train-gpu trains the CPU's adapter and losses to the byte with
every weight product on the device, the MXFP4 experts through the generic MXFP4 training kernels (k_tmm_neon_mxfp4,
k_tmvt_mxfp4: make test-train-gpu holds their bytes against vec_dot and the CPU chain). With those kernels hidden the
expert slices train on the CPU, counted there, and with a small budget the split falls across both: the adapter is the
CPU's either way. Both files stay unadmitted; this is runtime coverage.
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
ROWS = ('{"prompt": "hello world", "completion": ", again and again"}\n'
        '{"prompt": "the router", "completion": " picks two of four"}\n')


def _backend(runner_bin):
    out = subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE, check=True, text=True).stdout
    return (json.loads(out).get("gpu") or {}).get("backend")


@pytest.fixture(scope="module")
def fx(tmp_path_factory, runner_bin):
    d = tmp_path_factory.mktemp("gptoss")
    subprocess.run([sys.executable, ROOT / "scripts/make-test-moe.py", str(d / "m")], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)
    plan = d / "plan.json"
    plan.write_text(json.dumps({"default": "q8_0", "rules": [{"match": "ffn_gate_inp", "type": "keep"},
                                                             {"match": "_exps.weight", "type": "mxfp4"}]}))
    f = {"pub": d / "pub.gguf", "keep": d / "keep.gguf", "rows": d / "rows.jsonl"}
    subprocess.run([str(runner_bin), "-m", str(d / "m.gptoss-train.gguf"), "--rewrite", str(f["pub"]),
                    "--type-plan", str(plan)], check=True, cwd=ROOT, capture_output=True, timeout=600)
    keep = d / "keep.json"
    keep.write_text(json.dumps({"layer_0": [0, 1, 3], "layer_1": [0, 2, 3]}))
    subprocess.run([str(runner_bin), "-m", str(f["pub"]), "--rewrite", str(f["keep"]), "--prune-experts", str(keep)],
                   check=True, cwd=ROOT, capture_output=True, timeout=600)
    f["rows"].write_text(ROWS)
    return f


def _train(runner_bin, fx, model, out, *extra, env=None):
    p = subprocess.run([str(runner_bin), "-m", str(fx[model]), "--train", str(fx["rows"]), "--train-steps", "3",
                        "--lora-rank", "4", "--lr", "3e-2", "-t", "2", "--gpu", "off", "--train-out", str(out),
                        *extra], cwd=ROOT, capture_output=True, timeout=900,
                       env=dict(os.environ, RUNNER_TRAIN_PROF="1", **(env or {})))
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    losses = [json.loads(line)["loss"] for line in p.stdout.splitlines() if line.strip()]
    assert len(losses) == 3 and all(math.isfinite(v) for v in losses), losses
    counts = [(int(a), int(b)) for a, b in re.findall(r"device: mm [0-9.]+s/([0-9]+) .*?mvt [0-9.]+s/([0-9]+)", err)]
    rec = json.loads(pathlib.Path(f"{out}.train.json").read_text())
    return out.read_bytes(), losses, counts, rec, err


@pytest.mark.parametrize("model", ["pub", "keep"])
def test_the_cpu_trains_both_files(runner_bin, fx, tmp_path, model):
    _, losses, counts, _, _ = _train(runner_bin, fx, model, tmp_path / "cpu.gguf")
    assert not counts
    assert losses[-1] < losses[0], losses


@pytest.mark.parametrize("model", ["pub", "keep"])
def test_train_gpu_trains_the_cpu_adapter(runner_bin, fx, tmp_path, model):
    if _backend(runner_bin) != "metal":
        pytest.skip("Metal only")
    cpu = _train(runner_bin, fx, model, tmp_path / "cpu.gguf")
    gpu = _train(runner_bin, fx, model, tmp_path / "gpu.gguf", "--train-gpu")
    counts, prod = gpu[2], gpu[3]["products"]
    assert len(counts) == 3 and all(mm > 0 and mvt > 0 for mm, mvt in counts), gpu[4][-800:]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    assert gpu[:2] == cpu[:2]


@pytest.mark.parametrize("model", ["pub", "keep"])
def test_hiding_mxfp4_moves_expert_products_to_cpu(runner_bin, fx, tmp_path, model):
    """Hiding the MXFP4 training kernels moves exactly the expert slices to the CPU; the adapter stays the CPU's."""
    if _backend(runner_bin) != "metal":
        pytest.skip("Metal only")
    cpu = _train(runner_bin, fx, model, tmp_path / "cpu.gguf")
    full = _train(runner_bin, fx, model, tmp_path / "full.gguf", "--train-gpu")[3]["products"]
    hid = _train(runner_bin, fx, model, tmp_path / "hid.gguf", "--train-gpu",
                 env={"RUNNER_METAL_INIT_INJECT_FAILURE": "no-kernel:MXFP4"})
    prod = hid[3]["products"]
    # each layer's gate, up and down for at least the two experts a token uses
    assert prod["tensors_on_cpu"] >= 2 * 3 * 2, prod
    assert prod["tensors_on_device"] + prod["tensors_on_cpu"] == full["tensors_on_device"], (prod, full)
    assert prod["device_bytes"] + prod["cpu_bytes"] == full["device_bytes"], (prod, full)
    assert "(MXFP4) has no Metal training product here" in hid[4], hid[4][-800:]
    assert hid[:2] == cpu[:2]


def test_a_budget_split_trains_the_cpu_adapter(runner_bin, fx, tmp_path):
    if _backend(runner_bin) != "metal":
        pytest.skip("Metal only")
    cpu = _train(runner_bin, fx, "pub", tmp_path / "cpu.gguf")
    full = _train(runner_bin, fx, "pub", tmp_path / "full.gguf", "--train-gpu")[3]["products"]
    budget = full["device_bytes"] // 2
    split = _train(runner_bin, fx, "pub", tmp_path / "split.gguf", "--train-gpu", "--train-gpu-budget", str(budget))
    prod = split[3]["products"]
    assert prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] > 0, prod
    assert prod["device_bytes"] <= budget and prod["device_bytes"] + prod["cpu_bytes"] == full["device_bytes"], prod
    assert split[:2] == cpu[:2]
