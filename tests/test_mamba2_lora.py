"""LoRA serving on Granite 4.0 H and Nemotron-H, plus CPU and Metal training on Granite.

The gradient tests cover the Mamba-2 scan, causal convolution, time steps
and grouped normalization with dense and sparse feed-forward layers.

A Mamba-2 block takes adapters on its in_proj (ssm_in) and out_proj (ssm_out) under those names; the attention
blocks take theirs on q/k/v/output, and the FFN (granite's gated SiLU, nemotron_h's gate-less squared-ReLU MLP) on
its projections. A name a block does not have (ssm_in on an attention block) is refused by name. The granite
fixture is make-test-hybrid.py's (block 0 Mamba-2 with a dense FFN, block 1 attention with one; HYBRID_TEST_AMP
widens its weights so an adapter moves the scores clearly), the nemotron_h fixture make-test-nemotron.py's (one kind
of block each: Mamba-2, MLP, attention, Mamba-2; a grouped scan).

The absolute anchor: make-test-lora.py merges W += (alpha / r) B A into the base's F32 tensors in Python, and the
merged file, served without an adapter, is what base plus adapter must score.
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
sys.path.insert(0, str(ROOT / "scripts"))
RUNNER = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
TEXT = "the quick brown fox jumps over the lazy dog and then the dog sleeps under the old oak tree"
ROUTES = {"solo": {"RUNNER_SCORE_CHUNKED": "0"},
          "chunked": {"RUNNER_SCORE_CHUNKED": "1", "RUNNER_METAL_MM": "0"}}


def _run(args, env=None, timeout=300):
    return subprocess.run([str(RUNNER), *map(str, args)], cwd=ROOT, capture_output=True, timeout=timeout,
                          env={**os.environ, **(env or {})})


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    if not RUNNER.exists():
        pytest.skip("runner binary not built")
    d = tmp_path_factory.mktemp("mamba2-lora")
    gen = lambda script, *a, env=None: subprocess.run([sys.executable, ROOT / "scripts" / script, *map(str, a)],
                                                      check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
                                                      env={**os.environ, **(env or {})})
    gen("make-test-hybrid.py", d / "granite", "--dense", "--rope", env={"HYBRID_TEST_AMP": "1"})
    gen("make-test-nemotron.py", d / "nemotron")
    gen("make-test-hybrid.py", d / "sparse", env={"HYBRID_TEST_AMP": "1"})
    # nemotron_h_moe: SSM, attention, MoE (gate-less squared-ReLU routed and shared experts, the sigmoid router), SSM;
    # and Bolt's shape, LatentMoE with per-layer expert widths. At amplitude 0.6: at 1 the squared ReLU squares values
    # large enough that the device's served scores read 4.4e-4 from the CPU's with no adapter at all (5.2e-6 at 0.6)
    gen("make-test-hybrid.py", d / "nhmoe", "--arch", "nemotron_h_moe",
        env={"HYBRID_TEST_AMP": "0.6", "HYBRID_TEST_EXTRA_SSM": "1", "HYBRID_TEST_GROUPS": "2"})
    gen("make-test-hybrid.py", d / "nhlat", "--arch", "nemotron_h_moe", "--hetero", "--latent", "16",
        env={"HYBRID_TEST_AMP": "0.6"})
    dense42 = d / "granite42.gguf"
    gen("make-test-model.py", "--granite", dense42)
    out = {"granite": d / "granite.gguf", "nemotron": d / "nemotron.gguf", "sparse": d / "sparse.gguf",
           "nemotron_moe": d / "nhmoe.gguf", "nemotron_latent": d / "nhlat.gguf",
           "granite42": dense42, "corpus": d / "corpus.txt"}
    out["corpus"].write_text("the runner trains the adapter and the adapter learns the corpus. " * 4)
    for k in ("granite", "nemotron"):
        gen("make-test-lora.py", out[k], d / f"ad-{k}", env={"LORA_TARGETS": "mamba2"})
        out[k + "-adapter"] = d / f"ad-{k}.adapter.gguf"
        out[k + "-merged"] = d / f"ad-{k}.merged.gguf"
        for proj in ("ssm_in", "ssm_out"):
            gen("make-test-lora.py", out[k], d / f"ad-{k}-{proj}", env={"LORA_ONLY": proj})
            out[f"{k}-{proj}"] = d / f"ad-{k}-{proj}.adapter.gguf"
            out[f"{k}-{proj}-merged"] = d / f"ad-{k}-{proj}.merged.gguf"
    # ssm_in on a block without one: granite's block 1 and nemotron_h's block 2 are attention blocks
    for k, b in (("granite", 1), ("nemotron", 2)):
        raw = out[k + "-ssm_in"].read_bytes()
        out[k + "-absent"] = d / f"ad-{k}.absent.gguf"
        out[k + "-absent"].write_bytes(raw.replace(b"blk.0.ssm_in.weight", f"blk.{b}.ssm_in.weight".encode()))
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
    assert a["tokens"] == b["tokens"]
    return max(abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"]))


@pytest.mark.parametrize("shape", ["granite", "nemotron"])
def test_info_adapter_serves_the_mamba2_hybrids(fx, shape):
    p = _run(["-m", fx[shape], "--info", "adapter"])
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    info = json.loads(next(l for l in p.stdout.decode().splitlines() if l.startswith("{")))
    assert info["adapter_serving"]["supported"] is True, info
    assert info["training"]["supported"] is True, info
    assert info["adapter_serving"]["device_kernels"] == ("metal" if _metal() else None), info


@pytest.mark.parametrize("which", ["adapter", "ssm_in", "ssm_out"])
@pytest.mark.parametrize("shape", ["granite", "nemotron"])
def test_cpu_serves_the_adapter_as_its_merged_weights(fx, tmp_path, shape, which):
    """Every projection (the Mamba-2 blocks' ssm_in and ssm_out, attention, FFN), and ssm_in or ssm_out alone: the
    served scores are the merged file's, --lora-scale 0 is the base, and the adapter moves them."""
    ad = fx[f"{shape}-adapter"] if which == "adapter" else fx[f"{shape}-{which}"]
    merged = fx[f"{shape}-merged"] if which == "adapter" else fx[f"{shape}-{which}-merged"]
    base, _, _ = _score(fx[shape], tmp_path / "base.json", "off")
    m, _, _ = _score(merged, tmp_path / "merged.json", "off")
    served, _, _ = _score(fx[shape], tmp_path / "served.json", "off", "--lora", ad)
    zero, _, _ = _score(fx[shape], tmp_path / "zero.json", "off", "--lora", ad, "--lora-scale", "0")
    assert _gap(served, m) < 1e-4, _gap(served, m)
    assert _gap(base, zero) < 1e-6, _gap(base, zero)
    assert _gap(base, served) > 1e-4, _gap(base, served)


@pytest.mark.parametrize("shape", ["granite", "nemotron"])
def test_an_adapter_naming_an_absent_mamba2_projection_is_refused(fx, shape):
    for gpu in (["off", "99"] if _metal() else ["off"]):
        p = _run(["--gpu", gpu, "-m", fx[shape], "--lora", fx[shape + "-absent"], "-p", "hi", "-n", "1"])
        assert p.returncode != 0
        assert b".ssm_in" in p.stderr, p.stderr.decode(errors="replace")[-600:]


@pytest.mark.parametrize("route_name", ["solo", "chunked"])
@pytest.mark.parametrize("shape", ["granite", "nemotron"])
def test_metal_serves_the_adapter_on_the_device(fx, tmp_path, shape, route_name):
    """The adapter on the device (the Mamba-2 blocks' deltas in metal_enc_m2), against the merged file on the device
    and the CPU serving the same adapter."""
    if not _metal():
        pytest.skip("no Metal backend on this machine")
    env = ROUTES[route_name]
    merged, _, _ = _score(fx[shape + "-merged"], tmp_path / "merged.json", "99", env=env)
    served, route, err = _score(fx[shape], tmp_path / "served.json", "99", "--lora", fx[shape + "-adapter"],
                                env=env)
    assert route["backend"] == "metal" and route["gpu_layers"] == route["layers"], err[-800:]
    assert "adapter on device" in err, err[-800:]
    if route_name == "solo":
        assert set(route["paths"]) == {"solo"}, route
    else:
        assert route["paths"]["keep"]["rows_max"] > 1, route
    assert _gap(served, merged) < 1e-4, (route_name, _gap(served, merged))
    cpu, _, _ = _score(fx[shape], tmp_path / "cpu.json", "off", "--lora", fx[shape + "-adapter"], env=env)
    assert _gap(cpu, served) < 1e-4, (route_name, _gap(cpu, served))


@pytest.mark.parametrize("arch", ["granitehybrid", "nemotron_h_moe"])
def test_mamba2_experts_leave_the_mixer_adapter_live(tmp_path, arch):
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-hybrid.py", tmp_path / "model", "--arch", arch],
                   env=dict(os.environ, HYBRID_TEST_AMP=".4"), check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   env=dict(os.environ, LORA_TARGETS="mamba2"), check=True, stdout=subprocess.DEVNULL)
    info = json.loads(_run(["-m", base, "--info", "adapter"]).stdout)["adapter_serving"]
    assert info["supported"]
    metal = _metal()   # granitehybrid and nemotron_h_moe (its gate-less experts) both run on the device
    assert info["device_kernels"] == ("metal" if metal else None)
    bare, _, _ = _score(base, tmp_path / "base.json", "off")
    merged, _, _ = _score(tmp_path / "ad.merged.gguf", tmp_path / "merged.json", "off")
    assert _gap(bare, merged) > 1e-4
    for gpu in (["off", "99"] if _metal() else ["off"]):
        scores, route, err = _score(base, tmp_path / "served.json", gpu, "--lora", tmp_path / "ad.adapter.gguf")
        assert route["backend"] == ("metal" if metal and gpu == "99" else "cpu"), err[-800:]
        assert _gap(scores, merged) < 1e-4


def test_nemotron_h_moe_training_is_supported(tmp_path):
    """nemotron_h_moe's MoE blocks take the shared MoE backward through the frozen sigmoid router and the frozen
    gate-less experts, routed and shared, the latent pair and per-layer widths included (the finite-difference lines
    in make test's lora-grad run): --info says training is supported, with no reason."""
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-hybrid.py", tmp_path / "model", "--arch",
                    "nemotron_h_moe"], check=True, stdout=subprocess.DEVNULL)
    info = json.loads(_run(["-m", base, "--info", "adapter"]).stdout)["training"]
    assert info["supported"] is True and info["reason"] is None, info


def _train(fx, shape, out, *extra):
    p = _run(["train", fx["corpus"], "-m", fx[shape], "--steps", "4", "--save-every", "2", "--lr", "3e-3",
              "-s", "19", "-t", "2", "--train-ctx", "16", "--out", out, *extra],
             env={"RUNNER_TRAIN_PROF": "1"}, timeout=300)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = json.loads(pathlib.Path(str(out) + ".train.json").read_text())
    return pathlib.Path(out).read_bytes(), [json.loads(l)["loss"] for l in p.stdout.splitlines() if l], err, rec


def _slots(path):
    from gguf_fixture import read_header
    with open(path, "rb") as f:
        _, tensors, _ = read_header(f)
    return {n.rsplit(".", 2)[0] for n, *_ in tensors if n.startswith("blk.")}


@pytest.mark.parametrize("shape", ["granite", "sparse", "granite42", "nemotron", "nemotron_moe", "nemotron_latent"])
def test_cpu_trains_and_resumes(fx, tmp_path, shape):
    """The adapter covers the Mamba-2 blocks' ssm_in and ssm_out (and every other projection the file has),
    resumes from the step-2 checkpoint bit for bit, and moves the scores when served. Nemotron-H's blocks are one
    sublayer each (SSM, MLP, attention, SSM): its MLP block carries up and down (no gate), its attention block its
    four projections."""
    out = tmp_path / "a.gguf"
    adapter, losses, _, _ = _train(fx, shape, out)
    assert len(losses) == 4 and all(math.isfinite(x) for x in losses), losses
    if shape != "granite42":
        assert {"blk.0.ssm_in", "blk.0.ssm_out"} <= _slots(out), _slots(out)
    if shape == "nemotron":
        assert _slots(out) == {"blk.0.ssm_in", "blk.0.ssm_out", "blk.1.ffn_up", "blk.1.ffn_down", "blk.2.attn_q",
                               "blk.2.attn_k", "blk.2.attn_v", "blk.2.attn_output", "blk.3.ssm_in",
                               "blk.3.ssm_out"}, _slots(out)
    if shape in ("nemotron_moe", "nemotron_latent"):
        # the adapted projections: the Mamba-2 blocks' ssm_in and ssm_out and the attention block's four; every
        # product of an MoE block (router, routed and shared experts, the latent pair) is frozen, differentiated
        # through (test_nemotron_h_moe_adapters_stay_off_the_moe_blocks)
        assert _slots(out) == {"blk.0.ssm_in", "blk.0.ssm_out", "blk.1.attn_q", "blk.1.attn_k", "blk.1.attn_v",
                               "blk.1.attn_output", "blk.3.ssm_in", "blk.3.ssm_out"}, _slots(out)
    resumed, tail, _, _ = _train(fx, shape, tmp_path / "r.gguf", "--resume", str(out) + ".step-00002")
    assert tail == losses[2:] and resumed == adapter
    base, _, _ = _score(fx[shape], tmp_path / "base.json", "off")
    served, _, _ = _score(fx[shape], tmp_path / "served.json", "off", "--lora", out)
    assert _gap(base, served) > 1e-6, _gap(base, served)


@pytest.mark.parametrize("shape", ["sparse", "granite42", "granite", "nemotron", "nemotron_moe", "nemotron_latent"])
def test_metal_trains_on_the_device(fx, tmp_path, shape):
    """Match CPU bytes, resume the same run and serve the trained adapter on Metal."""
    if not _metal():
        pytest.skip("no Metal backend on this machine")
    cpu, lc, _, _ = _train(fx, shape, tmp_path / "cpu.gguf")
    gpu, lg, err, rec = _train(fx, shape, tmp_path / "gpu.gguf", "--train-gpu")
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert counts and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-800:]
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    assert "the FFN stays on the host" not in err
    assert "Metal placement is per weight product" in err
    if shape == "nemotron":
        # Two SSM input/output pairs, four attention matrices, FFN up/down and the output head.
        assert prod["tensors_on_device"] == 2 * 2 + 4 + 2 + 1
    assert len(lg) == 4 and lg == lc and gpu == cpu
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
            assert route["paths"]["keep"]["rows_max"] > 1, route
        else:
            assert set(route["paths"]) == {"solo"}, route
        assert _gap(c, g) < 1e-4, (route_name, _gap(c, g))


@pytest.mark.parametrize("proj", ["ffn_gate_inp", "ffn_up_exps", "ffn_down_exps", "ffn_up_shexp", "ffn_down_shexp",
                                  "ffn_latent_down", "ffn_latent_up"])
def test_nemotron_h_moe_adapters_stay_off_the_moe_blocks(fx, tmp_path, proj):
    """An MoE block of nemotron_h_moe takes no adapter: its router, routed experts, gate-less shared expert and
    latent pair are frozen products the backward differentiates through. An adapter on any of them is refused by
    name, served or trained from."""
    ad = tmp_path / "ad"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", fx["nemotron_latent"], ad], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL, env={**os.environ, "LORA_ONLY": f"blk.2.{proj}"})
    needle = f"adapter tensor 'blk.2.{proj}.weight.lora_a' targets a projection this model/path does not carry"
    p = _run(["-m", fx["nemotron_latent"], "-p", "hi", "--score", "8", "--gpu", "off", "--lora",
              str(ad) + ".adapter.gguf"])
    assert p.returncode != 0 and needle in p.stderr.decode(errors="replace"), p.stderr[-600:]
    p = _run(["train", fx["corpus"], "-m", fx["nemotron_latent"], "--steps", "1", "--train-ctx", "16", "--lora",
              str(ad) + ".adapter.gguf", "--out", tmp_path / "t.gguf"])
    assert p.returncode != 0 and needle in p.stderr.decode(errors="replace"), p.stderr[-600:]
