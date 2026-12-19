"""R4.48.10: End-to-end LoRA training, serving, --info adapter, determinism,
resume replay, and scope refusals for Inkling 2 Mini (inkling2_loop).

--train-gpu: on Metal the reference route's float32 matrices run their products on the device
in the CPU route's exact arithmetic (src/kernels_ink2.metal k_ink2_tr_rows / k_ink2_tr_mvT, a
guard sending any output that could leave the range both sides compute alike back to the host's
loop), so the adapter is the CPU route's byte for byte at any thread count, whatever the budget
places, whatever call fails (recomputed whole on the host, the matrix demoted, counted). The
expert stacks remain on CPU while a bounded cache lets Metal run their products.
The kernels' own gate, every input
class and the calls' contract, is make test-train-gpu's Metal arm. Elsewhere --train-gpu has no
effect on Inkling (its CPU reference route, the reason in the record).
"""
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
import test_inkling2_hardening as h  # noqa: E402
import score_record  # noqa: E402
from _no_device import no_device_env  # noqa: E402

TEXT = "the quick brown fox jumps over the lazy dog and keeps on running.\n"


@pytest.fixture(scope="module")
def runner_bin():
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    if not exe.exists():
        pytest.skip("runner binary not built")
    return exe


@pytest.fixture(scope="module")
def tiny_ink2(tmp_path_factory):
    d = tmp_path_factory.mktemp("ink2_train_fx")
    m = d / "tiny.gguf"
    h._write(m, h._kvs(), h._tensors())
    return m


def _run(exe, args, cwd, expect_ok=True, env=None):
    p = subprocess.run([str(exe), *map(str, args)], cwd=cwd, capture_output=True,
                       text=True, timeout=180, env=env)
    if expect_ok:
        assert p.returncode == 0, f"cmd={args} rc={p.returncode}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
    return p


def test_info_adapter_admits_inkling2(runner_bin, tiny_ink2, tmp_path):
    p = _run(runner_bin, ["-m", tiny_ink2, "--info", "adapter"], tmp_path)
    info = json.loads(p.stdout)
    assert info["architecture"] == "inkling2_loop"
    assert info["adapter_serving"]["supported"] is True
    assert info["adapter_serving"]["reason"] is None
    # Metal's fast route adds the adapter's deltas on the device (tests/test_inkling2_lora_metal.py); elsewhere they
    # are host code
    assert info["adapter_serving"]["device_kernels"] == ("metal" if _backend(runner_bin) == "metal" else None)
    assert info["training"]["supported"] is True
    assert info["training"]["reason"] is None
    assert info["training"]["host"] == "cpu"


def _backend(exe):
    caps = json.loads(subprocess.run([str(exe), "--caps"], capture_output=True, text=True, timeout=60).stdout)
    return (caps.get("gpu") or {}).get("backend")


def test_train_gpu_reports_inkling2_cpu_reference(runner_bin, tiny_ink2, tmp_path):
    if _backend(runner_bin) == "metal":
        pytest.skip("Metal trains Inkling's products on the device: the --train-gpu tests below")
    model = tmp_path / "tiny.gguf"
    shutil.copy(tiny_ink2, model)
    corpus = tmp_path / "data.txt"
    corpus.write_text(TEXT * 4)
    args = ["-m", model, "--train", corpus, "--train-steps", "2",
            "--lora-rank", "4", "-s", "7", "--gpu", "off"]
    cpu = tmp_path / "cpu.gguf"
    requested = tmp_path / "requested.gguf"
    env = no_device_env()
    _run(runner_bin, [*args, "--train-out", cpu], tmp_path, env=env)
    run = _run(runner_bin, [*args, "--train-gpu", "--train-out", requested], tmp_path, env=env)
    reason = "inkling2_loop uses the serial float32 CPU reference route for training"
    assert run.stderr.count(f"train-gpu: {reason}; --train-gpu has no effect") == 1
    assert "every weight product on the GPU" not in run.stderr
    assert requested.read_bytes() == cpu.read_bytes()
    receipt = tmp_path / "requested.gguf.train.json"
    record = json.loads(receipt.read_text())
    cpu_record = json.loads((tmp_path / "cpu.gguf.train.json").read_text())
    assert record["determinism"] == cpu_record["determinism"]
    assert record["products"] == {"device": "cpu", "reason": reason}
    assert "--train-gpu: products ran on the GPU" not in record.get("determinism_reasons", [])
    replay_flags = ["--allow-same-binary"] if record["determinism"] == "cpu-same-binary" else []
    replay = _run(runner_bin, ["attest", "replay", receipt, *replay_flags], tmp_path, env=env)
    assert "VERIFIED" in replay.stdout


def test_train_loss_drops_determinism_resume_and_serve(runner_bin, tiny_ink2, tmp_path):
    model = tmp_path / "tiny.gguf"
    shutil.copy(tiny_ink2, model)
    corpus = tmp_path / "data.txt"
    corpus.write_text(TEXT * 4)

    base_args = ["-m", model, "--train", corpus, "--train-steps", "4",
                 "--lora-rank", "4", "--lr", "3e-3", "-s", "7", "--gpu", "off"]

    _run(runner_bin, [*base_args, "-t", "2", "--train-out", tmp_path / "a1.gguf"], tmp_path)
    _run(runner_bin, [*base_args, "-t", "2", "--train-out", tmp_path / "a2.gguf"], tmp_path)
    _run(runner_bin, [*base_args, "-t", "1", "--train-out", tmp_path / "at1.gguf"], tmp_path)
    _run(runner_bin, [*base_args, "-t", "4", "--train-out", tmp_path / "at4.gguf"], tmp_path)

    sha = lambda name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    assert sha("a1.gguf") == sha("a2.gguf")
    assert sha("a1.gguf") == sha("at1.gguf")
    assert sha("a1.gguf") == sha("at4.gguf")

    rec = json.loads((tmp_path / "a1.gguf.train.json").read_text())
    assert rec["loss_last"] < rec["loss_first"]
    assert rec["lora_rank"] == 4
    assert rec["steps"] == 4

    # Checkpoint + resume must reproduce the uninterrupted adapter bytes cleanly.
    _run(runner_bin, ["-m", model, "--train", corpus, "--train-steps", "2",
                      "--save-every", "2", "--lora-rank", "4", "--lr", "3e-3",
                      "-s", "7", "--gpu", "off", "-t", "2", "--train-out", tmp_path / "r.gguf"],
         tmp_path)
    assert (tmp_path / "r.gguf.optim").exists()
    _run(runner_bin, ["-m", model, "--train", corpus,
                      "--train-resume", tmp_path / "r.gguf", "--train-steps", "4", "--lora-rank", "4",
                      "--lr", "3e-3", "-s", "7", "--gpu", "off", "-t", "2",
                      "--train-out", tmp_path / "r_resumed.gguf"],
         tmp_path)
    assert sha("r_resumed.gguf") == sha("a1.gguf")

    # Training record replay reproduces a1.gguf byte for byte.
    replay_flags = ["--allow-same-binary"] if rec.get("determinism") == "cpu-same-binary" else []
    _run(runner_bin, ["attest", "replay", tmp_path / "a1.gguf.train.json", *replay_flags, "-t", "1"], tmp_path)

    # Serving: zero-scale adapter scores byte-identical to bare base; trained adapter shifts logits.
    base_score = _run(runner_bin, ["-m", model, "--score", "-p", TEXT.strip(), "-t", "2", "--gpu", "off"],
                      tmp_path).stdout.encode()
    zero_score = _run(runner_bin, ["-m", model, "--lora", tmp_path / "a1.gguf", "--lora-scale", "0",
                                   "--score", "-p", TEXT.strip(), "-t", "2", "--gpu", "off"],
                      tmp_path).stdout.encode()
    assert score_record.body_bytes(zero_score) == score_record.body_bytes(base_score)

    adapted_1 = _run(runner_bin, ["-m", model, "--lora", tmp_path / "a1.gguf", "--score",
                                  "-p", TEXT.strip(), "-t", "2", "--gpu", "off"],
                     tmp_path).stdout.encode()
    adapted_2 = _run(runner_bin, ["-m", model, "--lora", tmp_path / "a1.gguf", "--score",
                                  "-p", TEXT.strip(), "-t", "1", "--gpu", "off"],
                     tmp_path).stdout.encode()
    assert score_record.body_bytes(adapted_1) != score_record.body_bytes(base_score)
    assert score_record.body_bytes(adapted_1) == score_record.body_bytes(adapted_2)


def test_out_of_scope_modes_refused_with_sentence(runner_bin, tiny_ink2, tmp_path):
    corpus = tmp_path / "data.txt"
    corpus.write_text(TEXT * 2)
    jcorpus = tmp_path / "data.jsonl"
    jcorpus.write_text(json.dumps({"text": TEXT}) + "\n")

    # 1. --train-full refused
    p_full = _run(runner_bin, ["-m", tiny_ink2, "--train", str(corpus), "--train-full",
                               "--train-steps", "1", "--gpu", "off", "--train-out", "full.gguf"],
                  tmp_path, expect_ok=False)
    assert p_full.returncode != 0
    assert "full-weight training does not cover inkling2_loop" in p_full.stderr

    # 2. --train-dpo refused
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(json.dumps({"prompt": "hi", "chosen": "yes", "rejected": "no"}) + "\n")
    p_dpo = _run(runner_bin, ["-m", tiny_ink2, "--train-dpo", str(pairs),
                              "--train-steps", "1", "--gpu", "off", "--train-out", "dpo.gguf"],
                 tmp_path, expect_ok=False)
    assert p_dpo.returncode != 0
    assert "DPO training does not cover inkling2_loop" in p_dpo.stderr

    # 3. --train-teacher (KD) refused
    tdir = tmp_path / "teacher"
    tdir.mkdir()
    p_kd = _run(runner_bin, ["-m", tiny_ink2, "--train", str(jcorpus), "--train-teacher", str(tdir),
                             "--train-steps", "1", "--gpu", "off", "--train-out", "kd.gguf"],
                tmp_path, expect_ok=False)
    assert p_kd.returncode != 0
    assert "distillation" in p_kd.stderr and "inkling2_loop" in p_kd.stderr


def test_admission_limits_and_oom_propagation(runner_bin, tiny_ink2, tmp_path):
    corpus = tmp_path / "data.txt"
    corpus.write_text(TEXT * 2)

    # LoRA rank > 256 refused cleanly at training init with a sentence.
    p_rank = _run(runner_bin, ["-m", tiny_ink2, "--train", str(corpus), "--train-steps", "1",
                               "--lora-rank", "257", "--gpu", "off", "--train-out", "r257.gguf"],
                  tmp_path, expect_ok=False)
    assert p_rank.returncode != 0
    assert "256" in p_rank.stderr and "inkling2_loop" in p_rank.stderr
    assert not (tmp_path / "r257.gguf").exists()

    # head_dim > 128 refused at model bind/load with a sentence.
    kvs = [(k, t, 256 if k in ("inkling2_loop.attention.key_length", "inkling2_loop.attention.value_length") else v)
           for k, t, v in h._kvs()]
    bad_hd = tmp_path / "bad_hd.gguf"
    h._write(bad_hd, kvs, h._tensors())
    p_hd = _run(runner_bin, ["-m", bad_hd, "-p", "hello", "-n", "1", "--gpu", "off"],
                tmp_path, expect_ok=False)
    assert p_hd.returncode != 0
    assert "128" in p_hd.stderr and "head_dim" in p_hd.stderr

    # Injected allocation failures in backward propagate cleanly with a stderr sentence and write no adapter.
    bwd_sites = ("lora_proj", "f_lora_apply", "ckpt", "bscr", "layer", "msg_fwd", "msg_bwd",
                 "scaled_clip", "depth_attn", "kv_conv", "attn_fwd", "attn_bwd")
    for site in bwd_sites:
        env_bwd_oom = dict(os.environ, RUNNER_TEST_INK2_ALLOC_FAIL=site)
        out_oom = tmp_path / f"oom_bwd_{site}.gguf"
        p_oom = _run(runner_bin, ["-m", tiny_ink2, "--train", str(corpus), "--train-steps", "1",
                                  "--lora-rank", "4", "--gpu", "off", "--train-out", out_oom],
                     tmp_path, expect_ok=False, env=env_bwd_oom)
        assert p_oom.returncode != 0, f"OOM site {site} succeeded"
        assert "error: inkling2_loop" in p_oom.stderr and "out of memory" in p_oom.stderr.lower(), (
            f"OOM site {site} missing error sentence in stderr: {p_oom.stderr!r}")
        assert not out_oom.exists()

    # Injected allocation failure in serving LoRA forward fails loudly rather than dropping deltas.
    good_a = tmp_path / "good_a.gguf"
    _run(runner_bin, ["-m", tiny_ink2, "--train", str(corpus), "--train-steps", "1",
                      "--lora-rank", "4", "--gpu", "off", "--train-out", good_a],
         tmp_path)
    env_fwd_oom = dict(os.environ, RUNNER_TEST_INK2_ALLOC_FAIL="lora_apply")
    p_foom = _run(runner_bin, ["-m", tiny_ink2, "--lora", good_a, "--score", "-p", TEXT.strip(),
                               "--gpu", "off"],
                  tmp_path, expect_ok=False, env=env_fwd_oom)
    assert p_foom.returncode != 0
    assert "error: inkling2_loop" in p_foom.stderr and "out of memory" in p_foom.stderr.lower()


def test_adapter_long_tensor_name_handling(runner_bin, tiny_ink2, tmp_path):
    """Adapter tensor names > 95 bytes never truncate silently: valid <= 127-byte names
    parse cleanly and malformed/overlong names are refused with a sentence."""
    import struct
    kvs = [
        ("general.architecture", h.STR, "inkling2_loop"),
        ("general.type", h.STR, "adapter"),
        ("adapter.type", h.STR, "lora"),
        ("adapter.lora.alpha", h.F32, 8.0),
    ]
    q_dim = h.NH * h.HD
    zeros_a = struct.pack(f"<{h.H * 4}f", *([0.0] * (h.H * 4)))
    zeros_b = struct.pack(f"<{4 * q_dim}f", *([0.0] * (4 * q_dim)))

    # 1. Valid >95-byte (100-byte) tensor names fit gguf_tensor.name[128] and parse cleanly.
    prefix_100 = f"blk.{'0' * 75}.attn_q.weight.lora_"
    assert 95 < len(prefix_100 + "a") < 128
    valid_long = tmp_path / "valid_long_name.gguf"
    h._write(valid_long, kvs, [
        (prefix_100 + "a", [h.H, 4], h.T_F32, zeros_a),
        (prefix_100 + "b", [4, q_dim], h.T_F32, zeros_b),
    ])
    _run(runner_bin, ["-m", tiny_ink2, "--lora", valid_long, "--score", "-p", "hi", "--gpu", "off"],
         tmp_path)

    # 2. >95-byte name with trailing suffix after lora_a must be refused cleanly, not silently accepted.
    suffixed = tmp_path / "suffixed_long_name.gguf"
    suf_a = "blk.0.attn_q.weight.lora_a_" + ("x" * 75)
    suf_b = "blk.0.attn_q.weight.lora_b_" + ("x" * 75)
    assert 95 < len(suf_a) < 128
    h._write(suffixed, kvs, [
        (suf_a, [h.H, 4], h.T_F32, zeros_a),
        (suf_b, [4, q_dim], h.T_F32, zeros_b),
    ])
    p_suf = _run(runner_bin, ["-m", tiny_ink2, "--lora", suffixed, "--score", "-p", "hi", "--gpu", "off"],
                 tmp_path, expect_ok=False)
    assert p_suf.returncode != 0
    assert "does not name a hooked projection" in p_suf.stderr

    # 3. >95-byte unknown slot name (100 bytes) is refused with a sentence.
    bad_slot = tmp_path / "bad_long_slot.gguf"
    h._write(bad_slot, kvs, [(f"blk.0.{'q' * 80}.weight.lora_a", [h.H, 4], h.T_F32, zeros_a)])
    p_bad = _run(runner_bin, ["-m", tiny_ink2, "--lora", bad_slot, "--score", "-p", "hi", "--gpu", "off"],
                 tmp_path, expect_ok=False)
    assert p_bad.returncode != 0
    assert "does not name a hooked projection" in p_bad.stderr

    # 4. >=128-byte tensor name exceeds gguf_tensor.name[128] and is refused by the GGUF reader.
    too_long = tmp_path / "too_long_128.gguf"
    h._write(too_long, kvs, [(f"blk.{'0' * 105}.attn_q.weight.lora_a", [h.H, 4], h.T_F32, zeros_a)])
    p_128 = _run(runner_bin, ["-m", tiny_ink2, "--lora", too_long, "--score", "-p", "hi", "--gpu", "off"],
                 tmp_path, expect_ok=False)
    assert p_128.returncode != 0
    assert "too long" in p_128.stderr


# ---- --train-gpu on Metal

PROF_DEVICE = re.compile(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)")


@pytest.fixture(scope="module")
def metal(runner_bin):
    if _backend(runner_bin) != "metal":
        pytest.skip("no Metal backend on this machine")
    return True


def _train_args(model, corpus, out, *extra, steps=4):
    return ["-m", model, "--train", corpus, "--train-steps", str(steps), "--lora-rank", "4", "--lr", "3e-3",
            "-s", "7", "--gpu", "off", *extra, "--train-out", out]


def _setup(tiny_ink2, tmp_path):
    model = tmp_path / "tiny.gguf"
    shutil.copy(tiny_ink2, model)
    corpus = tmp_path / "data.txt"
    corpus.write_text(TEXT * 4)
    return model, corpus


def _products(out):
    return json.loads(pathlib.Path(str(out) + ".train.json").read_text())["products"]


def test_metal_train_gpu_is_the_cpu_route_byte_for_byte(runner_bin, metal, tiny_ink2, tmp_path):
    """Every float32 matrix on the device, the 8 expert stacks resident on the CPU and every expert product on the
    device (their slots within the cache's bound), the adapter and the losses the CPU route's at 1, 2 and 4 threads,
    every step's device counts in the PROF line's format, the record's split and the two host paths (no guard fired
    on this data, no call failed)."""
    model, corpus = _setup(tiny_ink2, tmp_path)
    _run(runner_bin, _train_args(model, corpus, tmp_path / "cpu.gguf", "-t", "2"), tmp_path)
    cpu = (tmp_path / "cpu.gguf").read_bytes()
    cpu_rec = json.loads((tmp_path / "cpu.gguf.train.json").read_text())
    for t in ("1", "2", "4"):
        out = tmp_path / f"gpu{t}.gguf"
        run = _run(runner_bin, _train_args(model, corpus, out, "-t", t, "--train-gpu"), tmp_path,
                   env={**os.environ, "RUNNER_TRAIN_PROF": "1"})
        assert out.read_bytes() == cpu, t
        rec = json.loads(pathlib.Path(str(out) + ".train.json").read_text())
        assert (rec["loss_first"], rec["loss_last"]) == (cpu_rec["loss_first"], cpu_rec["loss_last"])
        counts = PROF_DEVICE.findall(run.stderr)
        assert len(counts) == 4 and all(int(a) > 0 and int(b) > 0 for a, b in counts), run.stderr[-800:]
        p = rec["products"]
        k = p["inkling2"]
        assert p["device"] == "metal" and p["tensors_on_device"] == k["matrices_on_device"] == k["matrices"] > 0, p
        assert p["tensors_on_cpu"] == k["expert_stacks_on_cpu"] == 8 and k["experts"] == "device", p
        assert k["expert_device_calls"] > 0 and k["expert_host_calls"] == 0 and k["expert_failed_calls"] == 0, k
        assert k["expert_uploads"] > 0 and 0 < k["expert_device_bytes_peak"] <= k["expert_device_bytes_cap"], k
        assert not k["experts_device_off"], k
        assert p["device_bytes"] > 0 and p["cpu_bytes"] == k["expert_bytes"] > 0, p
        assert k["device_outputs"] > 0 and k["guard_host_outputs"] == 0 and k["failed_calls"] == 0, k
        assert f"{k['matrices']} of {k['matrices']} float32 matrices on the device" in run.stderr, run.stderr[-800:]
        assert "has no effect" not in run.stderr


def test_metal_train_gpu_budget_split(runner_bin, metal, tiny_ink2, tmp_path):
    """A budget that holds part of the matrices places them in file order, skipping the ones that do not fit, the
    same split every run, and the adapter stays the CPU route's; a budget that holds none places nothing and says
    so (no device product, never a Metal run), still the CPU route's adapter."""
    model, corpus = _setup(tiny_ink2, tmp_path)
    _run(runner_bin, _train_args(model, corpus, tmp_path / "cpu.gguf", "-t", "2"), tmp_path)
    cpu = (tmp_path / "cpu.gguf").read_bytes()
    _run(runner_bin, _train_args(model, corpus, tmp_path / "full.gguf", "-t", "2", "--train-gpu"), tmp_path)
    full = _products(tmp_path / "full.gguf")
    half = str(full["device_bytes"] // 2)
    recs = []
    for i in range(2):
        out = tmp_path / f"half{i}.gguf"
        _run(runner_bin, _train_args(model, corpus, out, "-t", "2", "--train-gpu", "--train-gpu-budget", half), tmp_path)
        assert out.read_bytes() == cpu
        recs.append(_products(out))
    p = recs[0]
    assert p == recs[1]
    assert 0 < p["tensors_on_device"] < full["tensors_on_device"] and p["device_bytes"] <= int(half), p
    assert p["tensors_on_cpu"] == 8 + full["tensors_on_device"] - p["tensors_on_device"], p
    assert p["budget_from"] == "--train-gpu-budget" and p["budget_bytes"] == int(half), p
    out = tmp_path / "none.gguf"
    run = _run(runner_bin, _train_args(model, corpus, out, "-t", "2", "--train-gpu", "--train-gpu-budget", "1"), tmp_path)
    assert out.read_bytes() == cpu
    p = _products(out)
    assert p["tensors_on_device"] == 0 and p["device_bytes"] == 0 and p["inkling2"]["device_outputs"] == 0, p
    assert "device mode was on; no product was recorded on the device" in run.stderr, run.stderr[-800:]


@pytest.mark.parametrize("seam", ["RUNNER_TEST_INK2_TRAIN_FAIL=2", "RUNNER_TEST_INK2_TRAIN_FAIL_MVT_NZ=1",
                                  "RUNNER_TEST_INK2_TRAIN_FAIL_MVT_NZ=3"])
def test_metal_train_gpu_failure_falls_back(runner_bin, metal, tiny_ink2, tmp_path, seam):
    """A failed device call (a forward product, or a transposed product whose dx already holds the other terms'
    sums) is recomputed whole on the host from the caller's untouched input: the adapter is the CPU route's, the
    matrix leaves the device for the rest of the run and the record counts the failure."""
    model, corpus = _setup(tiny_ink2, tmp_path)
    _run(runner_bin, _train_args(model, corpus, tmp_path / "cpu.gguf", "-t", "2"), tmp_path)
    _run(runner_bin, _train_args(model, corpus, tmp_path / "full.gguf", "-t", "2", "--train-gpu"), tmp_path)
    full = _products(tmp_path / "full.gguf")
    name, value = seam.split("=")
    out = tmp_path / "fail.gguf"
    _run(runner_bin, _train_args(model, corpus, out, "-t", "2", "--train-gpu"), tmp_path, env={**os.environ, name: value})
    assert out.read_bytes() == (tmp_path / "cpu.gguf").read_bytes()
    p = _products(out)
    assert p["inkling2"]["failed_calls"] == 1, p
    assert p["tensors_on_device"] == full["tensors_on_device"] - 1 and p["tensors_on_cpu"] == full["tensors_on_cpu"] + 1, p


def test_metal_train_gpu_guard_recomputes_on_the_host(runner_bin, metal, tiny_ink2, tmp_path):
    """Every output flagged (TEST-ONLY): each recomputed by the host's loop, the adapter the CPU route's, and the
    record says the guard took every one of them."""
    model, corpus = _setup(tiny_ink2, tmp_path)
    _run(runner_bin, _train_args(model, corpus, tmp_path / "cpu.gguf", "-t", "2"), tmp_path)
    out = tmp_path / "flag.gguf"
    _run(runner_bin, _train_args(model, corpus, out, "-t", "2", "--train-gpu"), tmp_path,
         env={**os.environ, "RUNNER_TEST_INK2_TRAIN_FLAG_ALL": "1"})
    assert out.read_bytes() == (tmp_path / "cpu.gguf").read_bytes()
    k = _products(out)["inkling2"]
    assert k["guard_host_outputs"] == k["device_outputs"] > 0 and k["failed_calls"] == 0, k


def test_metal_train_gpu_resumes_and_serves(runner_bin, metal, tiny_ink2, tmp_path):
    """A --train-gpu run checkpointed at step 2 and resumed on the device writes the uninterrupted CPU adapter; the
    adapter serves (scale 0 is the bare base, the adapter moves the scores), and --info adapter names Metal's delta
    kernels (serving's, tests/test_inkling2_lora_metal.py)."""
    model, corpus = _setup(tiny_ink2, tmp_path)
    _run(runner_bin, _train_args(model, corpus, tmp_path / "cpu.gguf", "-t", "2"), tmp_path)
    _run(runner_bin, _train_args(model, corpus, tmp_path / "r.gguf", "-t", "2", "--train-gpu", "--save-every", "2",
                                 steps=2), tmp_path)
    _run(runner_bin, ["-m", model, "--train", corpus, "--train-resume", tmp_path / "r.gguf", "--train-steps", "4",
                      "--lora-rank", "4", "--lr", "3e-3", "-s", "7", "--gpu", "off", "-t", "2", "--train-gpu",
                      "--train-out", tmp_path / "resumed.gguf"], tmp_path)
    assert (tmp_path / "resumed.gguf").read_bytes() == (tmp_path / "cpu.gguf").read_bytes()
    score = lambda *extra: score_record.body_bytes(_run(
        runner_bin, ["-m", model, *extra, "--score", "-p", TEXT.strip(), "-t", "2", "--gpu", "off"],
        tmp_path).stdout.encode())
    base = score()
    assert score("--lora", tmp_path / "resumed.gguf", "--lora-scale", "0") == base
    assert score("--lora", tmp_path / "resumed.gguf") != base
    info = json.loads(_run(runner_bin, ["-m", model, "--info", "adapter"], tmp_path).stdout)
    assert info["adapter_serving"]["device_kernels"] == "metal", info


def test_metal_train_gpu_without_a_device_is_an_error(runner_bin, metal, tiny_ink2, tmp_path):
    """--train-gpu asks for the device by name: with none usable the run stops with the sentence and writes nothing."""
    model, corpus = _setup(tiny_ink2, tmp_path)
    out = tmp_path / "x.gguf"
    p = _run(runner_bin, _train_args(model, corpus, out, "--train-gpu"), tmp_path, expect_ok=False,
             env={**os.environ, "RUNNER_METAL_INIT_INJECT_FAILURE": "device"})
    assert p.returncode != 0 and "--train-gpu needs a usable Metal GPU" in p.stderr, p.stderr[-600:]
    assert not out.exists()



@pytest.mark.parametrize("case", ["thrash", "no_room", "host_bypass", "device_call_fails", "upload_fails",
                                  "staging_fails"])
def test_metal_train_gpu_experts_controls(runner_bin, metal, tiny_ink2, tmp_path, case):
    """The expert products' device slots under pressure and failure, each run the CPU route's adapter byte for byte:
    a budget that leaves two slots (every expert re-uploaded, evicted, still the device's); one that leaves none (every
    expert product the host's, "cpu"); a host cache so small its decodes come from the bypass buffers (the slots copy
    what they are handed, the large stack too big for them: "mixed"); a failed device call, a failed upload and a
    failed host staging (each recomputed on the host, the device experts off for the rest of the run, the failure
    counted, "mixed")."""
    model, corpus = _setup(tiny_ink2, tmp_path)
    _run(runner_bin, _train_args(model, corpus, tmp_path / "cpu.gguf", "-t", "2"), tmp_path)
    _run(runner_bin, _train_args(model, corpus, tmp_path / "full.gguf", "-t", "2", "--train-gpu"), tmp_path)
    dense = _products(tmp_path / "full.gguf")["device_bytes"]
    extra, env = {
        "thrash": (["--train-gpu-budget", str(dense + 50000)], {}),
        "no_room": (["--train-gpu-budget", str(dense)], {}),
        "host_bypass": ([], {"RUNNER_INKLING2_EXPERT_CACHE": "30K"}),
        "device_call_fails": ([], {"RUNNER_TEST_INK2_TRAIN_EXP_FAIL": "40"}),
        "upload_fails": ([], {"RUNNER_TEST_INK2_TRAIN_EXP_UPLOAD_FAIL": "3"}),
        "staging_fails": ([], {"RUNNER_TEST_INK2_TRAIN_EXP_STAGE_FAIL": "60"}),
    }[case]
    out = tmp_path / "x.gguf"
    _run(runner_bin, _train_args(model, corpus, out, "-t", "2", "--train-gpu", *extra), tmp_path,
         env={**os.environ, **env})
    assert out.read_bytes() == (tmp_path / "cpu.gguf").read_bytes()
    p = _products(out)
    k = p["inkling2"]
    assert p["tensors_on_cpu"] >= k["expert_stacks_on_cpu"] == 8, p
    assert k["expert_device_bytes_peak"] <= k["expert_device_bytes_cap"], k
    assert k["expert_device_calls"] + k["expert_host_calls"] == 1024, k
    if case == "thrash":
        assert k["experts"] == "device" and k["expert_evictions"] > 0 and k["expert_device_bytes_cap"] == 50000, k
    elif case == "no_room":
        assert k["experts"] == "cpu" and k["expert_device_calls"] == 0 and k["expert_device_bytes_cap"] == 0, k
    elif case == "host_bypass":
        assert k["experts"] == "mixed" and k["expert_device_bytes_cap"] == 30 * 1024 and k["expert_failed_calls"] == 0, k
    else:
        assert k["experts"] == "mixed" and k["expert_failed_calls"] == 1 and k["failed_calls"] >= 1, k
        assert k["experts_device_off"], k



def test_metal_train_gpu_three_experts_a_token(runner_bin, metal, tmp_path):
    """Three experts a token (two terms added to 0 commute, three do not): the device's expert-major order still adds
    each position's experts in ascending order, in the forward's output and the backward's running dx, so the adapter
    is the CPU route's byte for byte with every expert product on the device."""
    import inkling2_tiny as tiny
    model = tmp_path / "used3.gguf"
    tiny._write(model, tiny._kvs(used=3), tiny._tensors())
    corpus = tmp_path / "data.txt"
    corpus.write_text(TEXT * 4)
    _run(runner_bin, _train_args(model, corpus, tmp_path / "cpu.gguf", "-t", "2"), tmp_path)
    out = tmp_path / "gpu.gguf"
    _run(runner_bin, _train_args(model, corpus, out, "-t", "2", "--train-gpu"), tmp_path)
    assert out.read_bytes() == (tmp_path / "cpu.gguf").read_bytes()
    k = _products(out)["inkling2"]
    assert k["experts"] == "device" and k["expert_device_calls"] > 0 and k["expert_failed_calls"] == 0, k
