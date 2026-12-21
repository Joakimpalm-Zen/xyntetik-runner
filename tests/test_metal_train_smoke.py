"""Public checks for the four-step Metal LoRA verification script."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "metal-train-smoke.py"


def test_rejects_an_unrelated_file_before_training(tmp_path):
    model = tmp_path / "fake.gguf"
    model.write_bytes(b"not the roster file")
    p = subprocess.run([sys.executable, SCRIPT, "--model", model, "--row",
                        "apertus-v1.5-8b-text-q8_0"], capture_output=True)
    assert p.returncode and b"sha256" in p.stderr and not p.stdout


def test_apertus_updates_and_reloads_an_adapter(runner_bin, tmp_path):
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("the Metal training smoke needs an Apple GPU")
    model = tmp_path / "test.gguf"
    subprocess.run([sys.executable, ROOT / "scripts" / "make-test-model.py",
                    "--apertus", "REAL", model], check=True)
    p = subprocess.run([sys.executable, SCRIPT, "--model", model, "--runner", runner_bin],
                       capture_output=True, timeout=180, cwd=tmp_path)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    report = json.loads(p.stdout)
    assert report["status"] == "pass"
    assert report["device"] == report["adapter_backend"] == "metal"
    assert len(report["loss_metal"]) == len(report["loss_cpu"]) == 4
    assert report["max_relative_loss_delta"] <= 1e-4
    assert report["min_mm_calls"] > 0 and report["min_mvt_calls"] > 0
    assert report["tensors_on_device"] > 0 and report["tensors_on_cpu"] == 0
    assert report["adapter_effect"] > 0
    assert not list(tmp_path.glob("*.train.json"))
    # Explicit reloads must cover every layer. A working adapter on a
    # CPU suffix would not prove the same device path.
    reload_cmd = [sys.executable, SCRIPT, "--model", model, "--runner", runner_bin,
                  "--reload-gpu-layers"]
    explicit = json.loads(subprocess.check_output([*reload_cmd, "99"], timeout=180, cwd=tmp_path))
    assert explicit["reload_gpu_layers"] == 99 and explicit["adapter_backend"] == "metal"
    assert explicit["adapter_sha256"] == report["adapter_sha256"]
    partial = subprocess.run([*reload_cmd, "1"], capture_output=True, timeout=180, cwd=tmp_path)
    assert partial.returncode and b"full Metal reload" in partial.stderr and not partial.stdout
    # Reserved token IDs vary across families. The alternative data
    # recipe takes ordinary text tokens after the tokenizer's prefix.
    corpus = ROOT / "tests" / "fixtures" / "gold-corpus-2k.txt"
    raw = subprocess.check_output([runner_bin, "-m", model, "--score", "5", "-f", corpus,
                                   "--score-tokens", "16", "--gpu", "off", "-c", "512"])
    ref = json.loads(raw)
    first = ref["n_special"]
    text = json.loads(subprocess.check_output([sys.executable, SCRIPT, "--model", model,
                      "--runner", runner_bin, "--corpus-tokens"], timeout=180, cwd=tmp_path))
    assert text["token_ids"] == ref["tokens"][first:first + 8]
    assert text["token_ids"] != report["token_ids"]
    assert text["loss_cpu"] != report["loss_cpu"] and text["status"] == "pass"

    # The loader discovers the second part by name. Both parts must be
    # covered by the smoke evidence even though the recipe names only part 1.
    subprocess.run([sys.executable, ROOT / "scripts" / "gguf-split.py",
                    model, tmp_path / "parts", "2"], check=True)
    parts = sorted(tmp_path.glob("parts-*.gguf"))
    assert len(parts) == 2
    cmd = [sys.executable, SCRIPT, "--model", parts[0], "--runner", runner_bin]
    split = json.loads(subprocess.check_output(cmd, timeout=180, cwd=tmp_path))
    assert split["part_sha256"] == [hashlib.sha256(f.read_bytes()).hexdigest() for f in parts]
    assert split["model_sha256"] == split["part_sha256"][0]
    assert split["loss_metal"] == report["loss_metal"]
    parts[1].unlink()
    missing = subprocess.run(cmd, capture_output=True, timeout=180, cwd=tmp_path)
    assert missing.returncode and b"missing GGUF part 2" in missing.stderr and not missing.stdout

    wrong = subprocess.run([sys.executable, SCRIPT, "--model", model, "--runner", runner_bin,
                            "--expect-refusal"], capture_output=True, timeout=180, cwd=tmp_path)
    assert wrong.returncode and b"expected a training refusal" in wrong.stderr and not wrong.stdout


def test_group_routing_refusal_is_distinct_from_a_training_pass(runner_bin, tmp_path):
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("the Metal training smoke needs an Apple GPU")
    model = tmp_path / "moe.ggroup.gguf"
    subprocess.run([sys.executable, ROOT / "scripts" / "make-test-moe.py",
                    tmp_path / "moe"], check=True)
    p = subprocess.run([sys.executable, SCRIPT, "--model", model, "--runner", runner_bin,
                        "--expect-refusal"], capture_output=True, timeout=180, cwd=tmp_path)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    report = json.loads(p.stdout)
    assert report["status"] == "refused"
    assert report["reason"] == "group-limited MoE routing"
    assert report["refused_requests"] == ["cpu", "metal"]
    assert "tensors_on_device" not in report and "adapter_sha256" not in report
    assert not list(tmp_path.glob("*.train.json"))


def test_mla_effect_measured_on_the_same_cache_layout(runner_bin, tmp_path):
    """The control has a zero LoRA multiplier. Plain inference folds kv_b into attention
    and can give different logprobs even when every adapter update is zero.
    """
    caps = json.loads(subprocess.check_output([runner_bin, "--caps"]))
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("the Metal training smoke needs an Apple GPU")
    model = tmp_path / "moe.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--arch", "deepseek2",
                    "--ds2-moe", model], check=True, stdout=subprocess.DEVNULL)
    report = json.loads(subprocess.check_output([sys.executable, SCRIPT, "--model", model,
                        "--runner", runner_bin], timeout=180, cwd=tmp_path))
    assert report["status"] == "pass" and report["adapter_backend"] == "metal"
    assert report["adapter_sha256"] == report["cpu_adapter_sha256"]
    tokens = report["token_ids"]
    data, adapter, ids = (tmp_path / name for name in ("data.jsonl", "cpu.gguf", "ids.json"))
    ids.write_text(json.dumps(tokens))
    data.write_text(json.dumps({"prompt_tokens": tokens[:3], "completion_tokens": tokens[3:]}) + "\n")
    subprocess.run([runner_bin, "train", data, "-m", model, "--steps", "4", "--ctx", "16",
                    "--lora-rank", "8", "-s", "19", "--out", adapter], check=True, timeout=180)
    assert hashlib.sha256(adapter.read_bytes()).hexdigest() == report["adapter_sha256"]

    def scores(scale):
        raw = subprocess.check_output([runner_bin, "-m", model, "--gpu", "auto", "--score", "5",
                                       "--score-ids", ids, "-c", "512", "-b", "64", "--lora", adapter,
                                       "--lora-scale", scale], timeout=120)
        return json.loads(raw)["logprobs"]

    expected = max(abs(a - b) for a, b in zip(scores("0"), scores("1")))
    assert expected > 0 and report["adapter_effect"] == expected


def test_inkling_host_recovery_is_not_device_evidence(runner_bin, tmp_path):
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("the Metal training smoke needs an Apple GPU")
    model = tmp_path / "ink.gguf"
    subprocess.run([sys.executable, ROOT / "tests/inkling2_tiny.py", model, "--dense", "q8_0"], check=True)
    cmd = [sys.executable, SCRIPT, "--model", model, "--runner", runner_bin, "--corpus-tokens"]
    # A failed call can be recomputed exactly on CPU. The losses, adapter
    # bytes and remaining device calls can all look like a successful run.
    bad = subprocess.run(cmd, env=dict(os.environ, RUNNER_TEST_INK2_TRAIN_FAIL="2"),
                         capture_output=True, timeout=180, cwd=tmp_path)
    assert bad.returncode and b"failed Metal product" in bad.stderr and not bad.stdout
    guarded = subprocess.run(cmd, env=dict(os.environ, RUNNER_TEST_INK2_TRAIN_FLAG_ALL="1"),
                             capture_output=True, timeout=180, cwd=tmp_path)
    assert guarded.returncode and b"no retained Metal outputs" in guarded.stderr and not guarded.stdout
    report = json.loads(subprocess.check_output(cmd, timeout=180, cwd=tmp_path))
    assert report["status"] == "pass" and report["weight_placement"] == "mixed"
    ink = report["inkling2"]
    for key in ("EXP_FAIL", "EXP_UPLOAD_FAIL", "EXP_STAGE_FAIL"):
        env = {**os.environ, "RUNNER_TEST_INK2_TRAIN_" + key: "2"}
        failed = subprocess.run(cmd, env=env, capture_output=True, timeout=180, cwd=tmp_path)
        assert failed.returncode and b"failed Metal product" in failed.stderr and not failed.stdout
    # Dense products alone can report Metal activity when every expert ran on CPU.
    host_experts = subprocess.run(cmd, env=dict(os.environ, RUNNER_INKLING2_EXPERT_CACHE="0"),
                                  capture_output=True, timeout=180, cwd=tmp_path)
    assert host_experts.returncode and b"expert products" in host_experts.stderr and not host_experts.stdout
    assert ink["experts"] == "device" and ink["expert_device_calls"] > 0 and ink["expert_host_calls"] == 0
    assert 0 < ink["expert_device_bytes_peak"] <= ink["expert_device_bytes_cap"]
    assert ink["expert_failed_calls"] == ink["failed_calls"] == 0
    assert 0 <= ink["guard_host_outputs"] < ink["device_outputs"]
    assert ink["matrices_on_device"] == report["tensors_on_device"] > 0
    assert ink["expert_stacks_on_cpu"] == report["tensors_on_cpu"] > 0
    assert report["loss_metal"] == report["loss_cpu"]
    assert report["adapter_sha256"] == report["cpu_adapter_sha256"]
    # The base model can be on Metal while the CPU applies the adapter.
    # Require evidence for each reload, independently of training placement.
    host = subprocess.run(cmd, env=dict(os.environ, RUNNER_TEST_INK2_HOST_DELTA="1"),
                          capture_output=True, timeout=180, cwd=tmp_path)
    assert host.returncode and b"adapter deltas" in host.stderr and not host.stdout
    assert report["adapter_device_calls"] > 0 and report["adapter_host_calls"] == 0


def test_lfm2_moe_trains_and_reloads_with_explicit_placement(runner_bin, tmp_path):
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("the Metal training smoke needs an Apple GPU")
    model = tmp_path / "moe.gguf"
    subprocess.run([sys.executable, ROOT / "scripts" / "make-test-lfm2.py", model, "--moe"],
                   check=True)
    report = json.loads(subprocess.check_output(
        [sys.executable, SCRIPT, "--model", model, "--runner", runner_bin,
         "--reload-gpu-layers", "99", "--corpus-tokens"], timeout=180, cwd=tmp_path))
    assert report["status"] == "pass" and report["reload_gpu_layers"] == 99
    assert report["weight_placement"] == report["adapter_backend"] == "metal"
    assert report["tensors_on_device"] > 0 and report["tensors_on_cpu"] == 0
    assert report["adapter_effect"] > 0 and report["loss_metal"] == report["loss_cpu"]
    assert report["adapter_sha256"] == report["cpu_adapter_sha256"]


def test_nemochonk_reloads_every_expert_on_metal(runner_bin, tmp_path):
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("the Metal training smoke needs an Apple GPU")
    model = tmp_path / "nc.gguf"
    writer = ROOT / ("test-nemochonk-m3-bin" + runner_bin.suffix)
    subprocess.run([writer, "--write-fixture", model], cwd=tmp_path, check=True, timeout=60)
    # The file default leaves some experts on CPU. Check the same full
    # placement as the inference smoke, including the scale-zero control.
    report = json.loads(subprocess.check_output(
        [sys.executable, SCRIPT, "--model", model, "--runner", runner_bin],
        cwd=tmp_path, timeout=300))
    assert report["status"] == "pass" and report["adapter_backend"] == "metal"
    assert report["reload_hot_experts"] == 16
    assert report["adapter_device_calls"] > 0 and report["adapter_host_calls"] == 0
    assert report["adapter_device_pairs"] == 31
    assert report["loss_metal"] == report["loss_cpu"]
    assert report["adapter_sha256"] == report["cpu_adapter_sha256"]
    assert report["adapter_effect"] > 0
    assert report["min_mm_calls"] > 0 and report["min_mvt_calls"] > 0


def test_nemochonk_rejects_an_incomplete_device_route(tmp_path, monkeypatch):
    """Two rank-three pairs over two forwards must issue four calls, with all four factors resident."""
    import runpy
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    smoke = runpy.run_path(str(SCRIPT))
    import gguf_fixture as gf
    adapter = tmp_path / "adapter.gguf"
    tensors = []
    for layer in (0, 1):
        for side, dims in (("a", [5, 3]), ("b", [3, 7])):
            tensors.append((f"blk.{layer}.attn_q.weight.lora_{side}", dims, bytes(4 * dims[0] * dims[1])))
    gf.write_gguf(str(adapter), tensors, [], announce=False)
    # 2 x 3 x (5+7) float weights and a shared 64 x 3 float workspace.
    route = dict(paths={"solo": {"forwards": 2}}, backend_detail="lora=dev:4,host:0,pairs:2,bytes:1056")
    check = smoke["check_nemochonk_adapter"]
    assert check(route, adapter, 64) == 2
    for old, new in (("dev:4", "dev:3"), ("host:0", "host:1"), ("pairs:2", "pairs:1"), ("1056", "1052")):
        bad = dict(route, backend_detail=route["backend_detail"].replace(old, new))
        with pytest.raises(SystemExit, match="adapter"):
            check(bad, adapter, 64)


def test_nemochonk_rejects_host_or_unreported_expert_products(monkeypatch):
    """The sum over all four profiled windows must agree with the receipt."""
    import runpy
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    check = runpy.run_path(str(SCRIPT))["check_nemochonk_products"]
    counts = [("121", "92"), ("125", "96")] * 2
    nc = {"adapter_deltas": "cpu"}
    for kind, total in (("forward", 308), ("transposed", 152),
                        ("expert_forward", 184), ("expert_transposed", 224)):
        nc[kind + "_device_calls"] = total
        nc[kind + "_host_calls"] = 0
    prod = dict(nemochonk=nc, tensors_on_cpu=0, cpu_bytes=0)
    assert check(prod, counts) == nc
    for field in nc:
        invalid = dict(nc)
        invalid[field] = "metal" if field == "adapter_deltas" else nc[field] + 1
        with pytest.raises(SystemExit, match="NemoChonk"):
            check(dict(prod, nemochonk=invalid), counts)
    for invalid in (dict(prod, tensors_on_cpu=1), dict(prod, cpu_bytes=17), {}):
        with pytest.raises(SystemExit, match="NemoChonk"):
            check(invalid, counts)


def test_olmo2_keeps_f32_kv_rows_on_both_training_paths(runner_bin, tmp_path):
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("the Metal training smoke needs an Apple GPU")
    model = tmp_path / "olmo.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-olmo2.py", model], check=True)
    p = subprocess.run([sys.executable, SCRIPT, "--model", model, "--runner", runner_bin],
                       capture_output=True, timeout=180, cwd=tmp_path)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    report = json.loads(p.stdout)
    assert report["status"] == "pass" and report["kv_cache"] == "f32"
    assert report["device"] == report["adapter_backend"] == "metal"
    assert report["tensors_on_device"] > 0 and report["tensors_on_cpu"] == 0
    assert report["loss_metal"] == report["loss_cpu"]
    assert report["adapter_sha256"] == report["cpu_adapter_sha256"]


def test_lora_companion_requires_its_published_bytes(tmp_path):
    wrong = tmp_path / "fake.gguf"
    wrong.write_bytes(b"wrong adapter")
    p = subprocess.run([sys.executable, SCRIPT, "--row", "qwen3-4b-runner-tooluse-lora",
                        "--model", tmp_path / "absent.gguf", "--initial-adapter", wrong], capture_output=True)
    assert p.returncode and b"adapter sha256 differs" in p.stderr and not p.stdout


def test_continues_the_supplied_adapter_on_cpu_and_metal(runner_bin, tmp_path):
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("the Metal training smoke needs an Apple GPU")
    model = tmp_path / "base.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", model], check=True)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", model, tmp_path / "initial"], check=True)
    adapter = tmp_path / "initial.full.gguf"
    initial = hashlib.sha256(adapter.read_bytes()).hexdigest()
    report = json.loads(subprocess.check_output([sys.executable, SCRIPT, "--model", model, "--runner", runner_bin,
                                                "--initial-adapter", adapter], cwd=tmp_path, timeout=180))
    assert hashlib.sha256(adapter.read_bytes()).hexdigest() == initial == report["initial_adapter_sha256"]
    assert report["initial_rank"] == 2
    assert report["initial_adapter_effect"] > 0 and report["update_effect"] > 0
    assert report["loss_cpu"] == report["loss_metal"]
    assert report["adapter_sha256"] == report["cpu_adapter_sha256"] != initial
    assert report["adapter_backend"] == report["device"] == "metal"
    assert not list(tmp_path.glob("*.train.json"))
