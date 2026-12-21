"""Qwen4 Metal training on split and fused projections with 256 experts, top 8.

Check device placement and CPU agreement through the CLI, including checkpoints,
partial budgets, missing kernels, sparse attention and the draft-only MTP head.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ENV = {"RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"}
TOY = {"split": {"QWEN4EXP_TEST_EXPERTS": "256", "QWEN4EXP_TEST_USED": "8", "QWEN4EXP_TEST_TOPK": "40"},
       "sparse": {"QWEN4EXP_TEST_EXPERTS": "256", "QWEN4EXP_TEST_USED": "8", "QWEN4EXP_TEST_TOPK": "8",
                  "QWEN4EXP_TEST_FUSED": "1"}}
ROW = {"prompt": "the run", "completion": "ner trains"}


def _caps(runner_bin):
    out = subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE, check=True, text=True).stdout
    return (json.loads(out).get("gpu") or {}).get("backend")


@pytest.fixture(scope="module")
def fx(tmp_path_factory, runner_bin):
    if _caps(runner_bin) != "metal":
        pytest.skip("no Metal backend on this machine")
    d = tmp_path_factory.mktemp("qwen4-train-metal")
    out = {}
    for name, env in (*TOY.items(), ("mtp", {**TOY["split"], "QWEN4EXP_TEST_MTP": "1"})):
        out[name] = d / f"{name}.gguf"
        subprocess.run([sys.executable, ROOT / "scripts/make-test-qwen4exp.py", str(out[name])], check=True,
                       cwd=ROOT, stdout=subprocess.DEVNULL, env={**os.environ, **env})
    out["q8_0"] = d / "q8_0.gguf"
    subprocess.run([str(runner_bin), "-m", str(out["split"]), "--rewrite", str(out["q8_0"]), "--quant", "q8_0"],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   env={**os.environ, **ENV})
    out["rows"] = d / "rows.jsonl"
    out["rows"].write_text(json.dumps(ROW) + "\n")
    out["mixed"] = d / "mixed.jsonl"
    out["mixed"].write_text("".join(json.dumps(r) + "\n" for r in (
        {"prompt": "a", "completion": "b"}, {"prompt": "the run", "completion": "ner trains it"},
        {"prompt": "the runner", "completion": " trains the ad"})))
    out["corpus"] = d / "corpus.txt"
    out["corpus"].write_text("the runner trains the adapter and the adapter learns the corpus. " * 2)
    return out


def _run(runner_bin, *args, timeout=900, env=None):
    p = subprocess.run([str(runner_bin), *map(str, args)], cwd=ROOT, capture_output=True, timeout=timeout,
                       env={**os.environ, **ENV, "RUNNER_TRAIN_PROF": "1", **(env or {})})
    return p.returncode, p.stdout.decode(errors="replace"), p.stderr.decode(errors="replace")


def _train(runner_bin, model, rows, out, *extra, steps=2, env=None):
    rc, raw, err = _run(runner_bin, "-m", model, "--train", rows, "--train-steps", steps, "--lora-rank", 4, "-t", 2,
                      "--gpu", "off", "--train-out", out, *extra, env=env)
    assert rc == 0, err[-800:]
    losses = [json.loads(line)["loss"] for line in raw.splitlines() if line]
    assert len(losses) == steps
    return (out.read_bytes(), losses), err, json.loads(pathlib.Path(str(out) + ".train.json").read_text())


@pytest.mark.parametrize("toy", ["split", "sparse"])
def test_train_gpu_is_the_cpu_training_with_every_tensor_on_the_device(runner_bin, fx, tmp_path, toy):
    cpu, _, _ = _train(runner_bin, fx[toy], fx["rows"], tmp_path / "cpu.gguf")
    gpu, err, rec = _train(runner_bin, fx[toy], fx["rows"], tmp_path / "gpu.gguf", "--train-gpu")
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert len(counts) == 2 and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-800:]
    assert gpu == cpu


def test_checkpoints_resume_across_the_cpu_and_the_device(runner_bin, fx, tmp_path):
    def run(out, *extra):
        rc, _, err = _run(runner_bin, "train", fx["corpus"], "-m", fx["split"], "--steps", 4, "--save-every", 2,
                          "--lr", "3e-3", "-s", 19, "-t", 2, "--train-ctx", 16, "--gpu", "off", "--out", out, *extra)
        assert rc == 0, err[-800:]
        return out.read_bytes()
    gpu = run(tmp_path / "gpu.gguf", "--train-gpu")
    cpu = run(tmp_path / "cpu.gguf")
    assert gpu == cpu
    assert run(tmp_path / "r1.gguf", "--resume", str(tmp_path / "gpu.gguf") + ".step-00002") == gpu
    assert run(tmp_path / "r2.gguf", "--resume", str(tmp_path / "cpu.gguf") + ".step-00002", "--train-gpu") == cpu


@pytest.mark.parametrize("budget", [1, 400000])
def test_a_partial_budget_keeps_the_bytes_and_names_the_split(runner_bin, fx, tmp_path, budget):
    cpu, _, _ = _train(runner_bin, fx["split"], fx["rows"], tmp_path / "cpu.gguf")
    gpu, _, rec = _train(runner_bin, fx["split"], fx["rows"], tmp_path / "gpu.gguf", "--train-gpu",
                         "--train-gpu-budget", budget)
    prod = rec["products"]
    assert prod["budget_bytes"] == budget and prod["budget_from"] == "--train-gpu-budget", prod
    assert prod["tensors_on_cpu"] > 0 and (budget == 1) == (prod["tensors_on_device"] == 0), prod
    assert gpu == cpu


@pytest.mark.parametrize("model,hidden", [("q8_0", "Q8_0"), ("split", "F32")])
def test_a_type_without_its_kernel_trains_on_the_cpu_and_keeps_the_bytes(runner_bin, fx, tmp_path, model, hidden):
    cpu, _, _ = _train(runner_bin, fx[model], fx["rows"], tmp_path / "cpu.gguf")
    full, _, whole = _train(runner_bin, fx[model], fx["rows"], tmp_path / "all.gguf", "--train-gpu")
    gpu, _, rec = _train(runner_bin, fx[model], fx["rows"], tmp_path / "gpu.gguf", "--train-gpu",
                         env={"RUNNER_METAL_INIT_INJECT_FAILURE": "no-kernel:" + hidden})
    assert whole["products"]["tensors_on_cpu"] == 0, whole["products"]
    prod = rec["products"]
    assert prod["tensors_on_cpu"] > 0 and (hidden == "F32") == (prod["tensors_on_device"] == 0), prod
    assert full == cpu and gpu == cpu


def test_mixed_rows_and_the_f32_cache_the_user_asks_for(runner_bin, fx, tmp_path):
    assert (_train(runner_bin, fx["split"], fx["mixed"], tmp_path / "a.gguf", steps=3)[0] ==
            _train(runner_bin, fx["split"], fx["mixed"], tmp_path / "b.gguf", "--train-gpu", steps=3)[0])
    cpu, _, _ = _train(runner_bin, fx["split"], fx["rows"], tmp_path / "c.gguf", "--kv", "f32")
    gpu, _, rec = _train(runner_bin, fx["split"], fx["rows"], tmp_path / "d.gguf", "--kv", "f32", "--train-gpu")
    assert rec["kv_cache"] == "f32" and gpu == cpu, rec.get("kv_cache")


def test_the_trained_adapter_serves_on_metal(runner_bin, fx, tmp_path):
    _train(runner_bin, fx["split"], fx["rows"], tmp_path / "a.gguf", "--train-gpu")

    def score(*extra, metal=False):
        env = {**os.environ, **ENV, **({"RUNNER_QWEN4_METAL": "1"} if metal else {})}
        p = subprocess.run([str(runner_bin), "-m", str(fx["split"]), "-p", "the runner trains", "--score", "8",
                            *extra], cwd=ROOT, capture_output=True, timeout=300, env=env)
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
        return (json.loads(next(ln for ln in p.stdout.decode().splitlines() if ln.startswith("{")))["logprobs"],
                p.stderr.decode(errors="replace"))
    base, _ = score("--gpu", "off")
    cpu, _ = score("--gpu", "off", "--lora", tmp_path / "a.gguf")
    gpu, err = score("--lora", tmp_path / "a.gguf", metal=True)
    assert '"backend":"metal"' in err, err[-600:]
    assert max(abs(a - b) for a, b in zip(base, cpu)) > 1e-3
    assert max(abs(a - b) for a, b in zip(cpu, gpu)) < 1e-4


def test_a_loaded_draft_head_is_refused_and_the_trunk_alone_trains(runner_bin, fx, tmp_path):
    need = "Qwen4 LoRA training does not use MTP (omit --mtp and --mtp-file)"
    # a file that carries the head trains its trunk (the head is not loaded without --mtp), on the device as on the CPU
    assert (_train(runner_bin, fx["mtp"], fx["rows"], tmp_path / "a.gguf")[0] ==
            _train(runner_bin, fx["mtp"], fx["rows"], tmp_path / "b.gguf", "--train-gpu")[0])
    rc, out, err = _run(runner_bin, "-m", fx["mtp"], "--gpu", "off", "--info", "adapter")
    assert rc == 0 and json.loads(out)["training"]["supported"], err
    for extra in (("-m", fx["mtp"], "--mtp"), ("-m", fx["split"], "--mtp-file", fx["mtp"])):
        rc, out, err = _run(runner_bin, *extra, "--gpu", "off", "--info", "adapter")
        assert rc == 0, err[-600:]
        training = json.loads(out)["training"]
        assert training == {"supported": False, "host": "cpu", "reason": need}, training
        rc, _, err = _run(runner_bin, *extra, "--train", fx["rows"], "--train-steps", 1, "--gpu", "off",
                          "--train-gpu", "--train-out", tmp_path / "c.gguf")
        assert rc != 0 and need in err and not (tmp_path / "c.gguf").exists(), err[-600:]
    rc, _, err = _run(runner_bin, "-m", fx["split"], "--train", fx["rows"], "--train-steps", 1, "--gpu", 99,
                      "--train-gpu", "--train-out", tmp_path / "d.gguf")
    assert rc != 0 and "Qwen4 LoRA training requires a CPU-only model load" in err, err[-600:]
