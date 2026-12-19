"""LoRA adapters on deepseek2's multi-head latent attention (MLA), served on the CPU and the Apple GPU.

An adapter names MLA's own projections, attn_q, attn_kv_a_mqa (the joint latent and rope-key down-projection),
attn_kv_b (the per-head decompression of the normed latent into K's nope part and V) and attn_output, each
checked against its base tensor's shape; deepseek2 has no attn_k or attn_v, and an adapter naming them is
refused, not bound to some other projection. The absorbed form (the default) folds attn_kv_b into the query and
the output and cannot carry an adapter on it, so a load that serves an adapter (or trains one) takes the naive
form, and says why; plain inference keeps the absorbed form.

The absolute anchor: make-test-lora.py merges W += (alpha / r) B A into the base's F32 tensors in Python, and the
merged file, served without an adapter, is what base plus adapter must score.
"""
import json
import os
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
    return {"base": base, "adapter": d / "ad.adapter.gguf", "merged": d / "ad.merged.gguf",
            "zero": d / "ad.zero.gguf", "badshape": d / "ad.badshape.gguf", "kalias": d / "ad.kalias.gguf"}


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
