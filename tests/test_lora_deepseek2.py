"""LoRA adapters on deepseek2's multi-head latent attention (MLA): served and trained on the CPU, served and
trained (--train-gpu: the weight products on the device) on the Apple GPU.

An adapter names MLA's own projections, attn_q, attn_kv_a_mqa (the joint latent and rope-key down-projection),
attn_kv_b (the per-head decompression of the normed latent into K's nope part and V) and attn_output, each
checked against its base tensor's shape; deepseek2 has no attn_k or attn_v, and an adapter naming them is
refused, not bound to some other projection. The absorbed form (the default) folds attn_kv_b into the query and
the output and cannot carry an adapter on it, so a load that serves an adapter (or trains one) takes the naive
form, and says why; plain inference keeps the absorbed form.

Training takes the naive form too, through the same four projections and the dense blocks' FFN, the routed and
shared experts frozen (their input gradients only); its gradients are test-lora-grad's (finite differences on the
dense and the --ds2-moe fixture, make test-lora-grad). Here: an adapter that names MLA's projections, resumed from
a checkpoint bit for bit, served again on both backends, and --train-gpu writing the CPU's adapter byte for byte.

The absolute anchor for serving: make-test-lora.py merges W += (alpha / r) B A into the base's F32 tensors in Python, and the
merged file, served without an adapter, is what base plus adapter must score.
"""
import json
import math
import os
import re
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNNER = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
TEXT = "the quick brown fox jumps over the lazy dog and then the dog sleeps under the old oak tree"
NAIVE = "the naive MLA form"
ROUTES = {"solo": {"RUNNER_SCORE_CHUNKED": "0"},
          "chunked": {"RUNNER_SCORE_CHUNKED": "1", "RUNNER_METAL_MM": "0"}}


def _run(args, env=None, timeout=300):
    e = {**os.environ, **(env or {})}
    e.pop("RUNNER_MLA_NAIVE", None)
    return subprocess.run([str(RUNNER), *map(str, args)], cwd=ROOT, capture_output=True, timeout=timeout, env=e)


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    if not RUNNER.exists():
        pytest.skip("runner binary not built")
    d = tmp_path_factory.mktemp("lora-ds2")
    base = d / "ds.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--arch", "deepseek2", str(base)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(base), str(d / "ad")], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL, env={**os.environ, "LORA_TARGETS": "mla"})
    # the same adapter under the names deepseek2 does not have (attn_q -> attn_k, attn_kv_b -> attn_v_b is not a
    # name either; one alias is enough): byte-for-byte renames of equal length
    raw = (d / "ad.adapter.gguf").read_bytes()
    (d / "ad.kalias.gguf").write_bytes(raw.replace(b"blk.0.attn_q.weight", b"blk.0.attn_k.weight"))
    moe = d / "dsm.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--arch", "deepseek2", "--ds2-moe",
                    str(moe)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    out = {"base": base, "adapter": d / "ad.adapter.gguf", "merged": d / "ad.merged.gguf",
           "zero": d / "ad.zero.gguf", "badshape": d / "ad.badshape.gguf", "kalias": d / "ad.kalias.gguf",
           "dense": base, "moe": moe, "corpus": d / "corpus.txt"}
    for k in ("dense", "moe"):
        q = d / f"{k}-q8_0.gguf"
        p = _run(["--gpu", "off", "-m", out[k], "--quantize", q, "--quant", "q8_0"])
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
        out[k + "-q8_0"] = q
    out["corpus"].write_text("the runner trains the adapter and the adapter learns the corpus. " * 4)
    return out


def _metal():
    caps = json.loads(_run(["--caps"]).stdout)
    return (caps.get("gpu") or {}).get("backend") == "metal"


def _score(model, out, gpu, *extra, env=None):
    p = _run(["-m", model, "--gpu", gpu, "-t", "2", "-c", "256", *extra, "--score", "-p", TEXT,
              "--score-out", out], env=env)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    route = next((json.loads(l[len("score: route "):]) for l in err.splitlines() if l.startswith("score: route ")),
                 None)
    return json.loads(pathlib.Path(out).read_text()), route, err


def _gap(a, b):
    assert a["tokens"] == b["tokens"] and len(a["logprobs"]) == len(b["logprobs"])
    return max(abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"]))


def test_cpu_serves_an_mla_adapter_as_its_merged_weights(fx, tmp_path):
    base, _, err_base = _score(fx["base"], tmp_path / "base.json", "off")
    merged, _, _ = _score(fx["merged"], tmp_path / "merged.json", "off")
    served, _, err = _score(fx["base"], tmp_path / "served.json", "off", "--lora", fx["adapter"])
    assert NAIVE in err and "adapter" in err.split(NAIVE, 1)[1].splitlines()[0], err[-800:]
    assert NAIVE not in err_base, err_base[-800:]
    assert _gap(served, merged) < 1e-4, _gap(served, merged)
    assert _gap(base, served) > 1e-2, _gap(base, served)


def test_a_zero_adapter_on_the_naive_form_scores_the_absorbed_base(fx, tmp_path):
    base, _, _ = _score(fx["base"], tmp_path / "base.json", "off")
    zero, _, err = _score(fx["base"], tmp_path / "zero.json", "off", "--lora", fx["zero"])
    assert NAIVE in err
    assert _gap(base, zero) < 1e-4, _gap(base, zero)


@pytest.mark.parametrize("which, needle", [("badshape", b"attn_q"), ("kalias", b"attn_k")])
def test_an_adapter_mla_does_not_have_is_refused_naming_the_tensor(fx, which, needle):
    p = _run(["--gpu", "off", "-m", fx["base"], "--lora", fx[which], "-p", "hi", "-n", "1"])
    assert p.returncode != 0
    assert needle in p.stderr, p.stderr.decode(errors="replace")[-600:]


def test_info_adapter_answers_for_the_load_an_adapter_gets(fx):
    """--info adapter reports serving as supported (from the naive form a load with an adapter takes), and a plain
    run keeps the absorbed form."""
    p = _run(["-m", fx["base"], "--info", "adapter"])
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    info = json.loads(next(l for l in p.stdout.decode().splitlines() if l.startswith("{")))
    assert info["adapter_serving"]["supported"] is True, info
    assert info["adapter_serving"]["device_kernels"] == ("metal" if _metal() else None)
    assert info["training"]["supported"] is True, info
    assert NAIVE in p.stderr.decode()
    plain = _run(["--gpu", "off", "-m", fx["base"], "-p", "hi", "-n", "1"])
    assert plain.returncode == 0 and NAIVE.encode() not in plain.stderr


@pytest.mark.parametrize("route_name", ["solo", "chunked"])
def test_metal_serves_an_mla_adapter_on_the_device(fx, tmp_path, route_name):
    if not _metal():
        pytest.skip("no Metal backend on this machine")
    env = ROUTES[route_name]
    cpu, _, _ = _score(fx["base"], tmp_path / "cpu.json", "off", "--lora", fx["adapter"], env=env)
    gpu, route, err = _score(fx["base"], tmp_path / "gpu.json", "99", "--lora", fx["adapter"], env=env)
    assert route and route["backend"] == "metal" and route["gpu_layers"] == route["layers"], err[-800:]
    assert "adapter on device" in err and NAIVE in err, err[-800:]
    if route_name == "solo":
        assert set(route["paths"]) == {"solo"}, route
    else:
        assert route["paths"]["keep"]["rows_max"] > 1, route
    assert _gap(cpu, gpu) < 1e-4, (route_name, _gap(cpu, gpu))
    merged, _, _ = _score(fx["merged"], tmp_path / "merged.json", "99", env=env)
    assert _gap(merged, gpu) < 1e-4, (route_name, _gap(merged, gpu))


def test_metal_latent_projections_inside_an_expert_block(tmp_path):
    """The expert block's attention is still MLA. Only its FFN is frozen."""
    if not _metal():
        pytest.skip("no Metal backend on this machine")
    base = tmp_path / "routed.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--arch", "deepseek2",
                    "--ds2-moe", base], check=True, stdout=subprocess.DEVNULL)
    ref, _, _ = _score(base, tmp_path / "bare.json", "off")
    for slot in ("attn_kv_a_mqa", "attn_kv_b"):
        subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / slot],
                       env=dict(os.environ, LORA_ONLY=slot), check=True, stdout=subprocess.DEVNULL)
        adapter = tmp_path / f"{slot}.adapter.gguf"
        # Block 0 is dense. Block 1 has the same attention geometry and routed experts.
        data = adapter.read_bytes()
        assert data.count(b"blk.0.") == 2
        adapter.write_bytes(data.replace(b"blk.0.", b"blk.1."))
        cpu, _, _ = _score(base, tmp_path / "cpu.json", "off", "--lora", adapter)
        gpu, route, err = _score(base, tmp_path / "gpu.json", "99", "--lora", adapter)
        assert route["backend"] == "metal" and route["moe_layers"] == 2
        assert route["gpu_layers"] == 3 and "adapter on device" in err
        assert _gap(cpu, ref) > 1e-3
        assert _gap(cpu, gpu) < 1e-4


def _train(fx, shape, out, *extra):
    p = _run(["train", fx["corpus"], "-m", fx[shape], "--steps", "4", "--save-every", "2", "--lr", "3e-3",
              "-s", "19", "-t", "2", "--train-ctx", "16", "--out", out, *extra],
             env={"RUNNER_TRAIN_PROF": "1"}, timeout=300)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = json.loads(pathlib.Path(str(out) + ".train.json").read_text())
    return pathlib.Path(out).read_bytes(), [json.loads(l)["loss"] for l in p.stdout.splitlines() if l], err, rec


def _adapter_slots(path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from gguf_fixture import read_header
    with open(path, "rb") as f:
        _, tensors, _ = read_header(f)
    return {n.split(".", 2)[2].rsplit(".", 2)[0] for n, *_ in tensors if n.startswith("blk.")}


@pytest.mark.parametrize("shape", ["dense", "moe"])
def test_cpu_trains_mla_resumes_and_serves_the_adapter(fx, tmp_path, shape):
    out = tmp_path / "a.gguf"
    adapter, losses, err, _ = _train(fx, shape, out)
    assert NAIVE in err and "training" in err.split(NAIVE, 1)[1].splitlines()[0], err[-800:]
    assert len(losses) == 4 and all(math.isfinite(x) and x >= 0 for x in losses), losses
    slots = _adapter_slots(out)
    assert {"attn_q", "attn_kv_a_mqa", "attn_kv_b", "attn_output"} <= slots, slots
    assert not slots & {"attn_k", "attn_v"}, slots
    resumed, tail, _, _ = _train(fx, shape, tmp_path / "r.gguf", "--resume", str(out) + ".step-00002")
    assert tail == losses[2:] and resumed == adapter
    base, _, _ = _score(fx[shape], tmp_path / "base.json", "off", "--lora", out, "--lora-scale", "0")
    served, _, serr = _score(fx[shape], tmp_path / "served.json", "off", "--lora", out)
    assert NAIVE in serr
    assert _gap(base, served) > 1e-6, _gap(base, served)


@pytest.mark.parametrize("shape", ["dense", "dense-q8_0", "moe", "moe-q8_0"])
def test_metal_trains_mla_on_the_device_as_the_cpu_does(fx, tmp_path, shape):
    """--train-gpu: every weight product of every step on the device (positive counts, Metal placement, no tensor
    kept on the CPU) in the CPU's own order, so the losses and the adapter are the CPU run's byte for byte; a
    resume from the step-2 checkpoint gives the same tail; the adapter served on the device within 1e-4 of the
    CPU serving it."""
    if not _metal():
        pytest.skip("no Metal backend on this machine")
    cpu, lc, _, _ = _train(fx, shape, tmp_path / "cpu.gguf")
    gpu, lg, err, rec = _train(fx, shape, tmp_path / "gpu.gguf", "--train-gpu")
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert len(counts) == 4 and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-800:]
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    assert lg == lc and gpu == cpu and len(lg) == 4
    assert all(math.isfinite(x) and x >= 0 for x in lg)
    resumed, tail, _, _ = _train(fx, shape, tmp_path / "r.gguf", "--train-gpu", "--resume",
                                 str(tmp_path / "gpu.gguf") + ".step-00002")
    assert tail == lg[2:] and resumed == gpu
    for route_name in ("solo", "chunked"):
        env = ROUTES[route_name]
        c, _, _ = _score(fx[shape], tmp_path / "c.json", "off", "--lora", tmp_path / "gpu.gguf", env=env)
        g, route, serr = _score(fx[shape], tmp_path / "g.json", "99", "--lora", tmp_path / "gpu.gguf", env=env)
        assert route["backend"] == "metal" and "adapter on device" in serr, serr[-800:]
        assert route["gpu_layers"] == route["layers"] and not route["fallback"]
        if route_name == "chunked":
            assert route["paths"]["keep"]["rows_max"] > 1
        else:
            assert set(route["paths"]) == {"solo"}
        assert _gap(c, g) < 1e-4, (route_name, _gap(c, g))


@pytest.mark.parametrize("extra, env, elem", [((), {}, 2), (("--train-kv-f32",), {}, 4),
                                              ((), {"RUNNER_MLA_NAIVE": "1"}, 0)],
                         ids=["f16", "f32-rows", "plain-load-naive"])
def test_fit_charges_the_naive_kv_a_training_load_takes(fx, extra, env, elem):
    """--info fit's training estimate on deepseek2 includes the KV the naive form adds over the absorbed rows the
    plain load's KV line counts. The anchor is the geometry by hand: per layer, the naive K and V are each
    head_count * key_length wide, the absorbed row kv_lora_rank + rope wide, at the rows' width (f16, or f32 for
    --train-kv-f32), times the context; nothing when the plain load is itself naive (RUNNER_MLA_NAIVE=1)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from gguf_fixture import read_header
    with open(fx["moe"], "rb") as f:
        kv, _, _ = read_header(f)
    a = "deepseek2."
    L, H, qk = kv[a + "block_count"], kv[a + "attention.head_count"], kv[a + "attention.key_length"]
    r, rd = kv[a + "attention.kv_lora_rank"], kv[a + "rope.dimension_count"]
    n_ctx = 256
    e = dict(RUNNER_MLA_NAIVE="0")
    e.update(env)
    p = subprocess.run([str(RUNNER), "--info", "fit", "--gpu", "off", "-m", str(fx["moe"]), "-c", str(n_ctx),
                        "--train-ctx", "64", "--format", "json", *extra], cwd=ROOT, capture_output=True,
                       timeout=120, env={**os.environ, **e})
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    tr = json.loads(p.stdout)["estimate"]["training"]
    want = L * (2 * H * qk - (r + rd)) * elem * n_ctx
    assert tr.get("kv_naive_form_bytes", 0) == want, (tr, want)
    assert tr["window"] == 64
    assert tr["activation_tape_bytes"] == 4 * (L + 1) * 64 * kv[a + "embedding_length"]
    assert tr["workspace_bytes"] == sum(n for k, n in tr.items() if k.endswith("_bytes") and k != "workspace_bytes")
    assert tr["scratch_bytes"] > 0 and tr["adapter_bytes"] > 0
