"""LoRA on gemma-4's dual-branch MoE FFN (26B-A4B's layers) and on files with removed sublayers (the attn48-removed
artifact), served on the CPU and on the Apple GPU.

The dual-branch FFN takes adapters on its dense branch (ffn_gate, ffn_up, ffn_down of the shared MLP); the routed
experts carry none. A file with removed sublayers takes adapters on every projection its blocks still have: a
removed block's projections are absent, an adapter naming one is refused by name, and the blocks with and without
their attention serve side by side.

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
ROUTES = {"solo": {"RUNNER_SCORE_CHUNKED": "0"},
          "chunked": {"RUNNER_SCORE_CHUNKED": "1", "RUNNER_METAL_MM": "0"}}


def _run(args, env=None, timeout=300):
    return subprocess.run([str(RUNNER), *map(str, args)], cwd=ROOT, capture_output=True, timeout=timeout,
                          env={**os.environ, **(env or {})})


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    if not RUNNER.exists():
        pytest.skip("runner binary not built")
    d = tmp_path_factory.mktemp("gemma4-lora")
    gen = lambda script, *a, env=None: subprocess.run([sys.executable, ROOT / "scripts" / script, *map(str, a)],
                                                      check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
                                                      env={**os.environ, **(env or {})})
    gen("make-test-moe.py", d / "mo")
    dense = d / "g4.gguf"
    gen("make-test-model.py", "--arch", "gemma4", dense)
    removed = d / "removed.gguf"
    p = _run(["--gpu", "off", "-m", dense, "--quantize", removed, "--remove-sublayer", "attn:1"])
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    out = {"dual": d / "mo.gemma4-moe.gguf", "removed": removed}
    for k in ("dual", "removed"):
        gen("make-test-lora.py", out[k], d / f"ad-{k}", env={"LORA_TARGETS": "all"})
        out[k + "-adapter"] = d / f"ad-{k}.adapter.gguf"
        out[k + "-merged"] = d / f"ad-{k}.merged.gguf"
        out[k + "-full"] = d / f"ad-{k}.full.gguf"
    # an adapter naming a projection the removed block does not have: block 0's attn_q renamed to block 1's
    raw = out["removed-adapter"].read_bytes()
    out["removed-absent"] = d / "ad-removed.absent.gguf"
    out["removed-absent"].write_bytes(raw.replace(b"blk.0.attn_q.weight", b"blk.1.attn_q.weight"))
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
    assert len(a["logprobs"]) == len(b["logprobs"]) > 0
    return max(abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"]))


@pytest.mark.parametrize("shape", ["dual", "removed"])
def test_cpu_serves_the_adapter_as_its_merged_weights(fx, tmp_path, shape):
    """Block 0's attention and FFN adapted (the dual branch's dense MLP; the removed file's ordinary block): the
    served scores are the merged file's; at --lora-scale 0 the adapter is the base, and at 1 it moves them."""
    base, _, _ = _score(fx[shape], tmp_path / "base.json", "off")
    merged, _, _ = _score(fx[shape + "-merged"], tmp_path / "merged.json", "off")
    served, _, _ = _score(fx[shape], tmp_path / "served.json", "off", "--lora", fx[shape + "-adapter"])
    zero, _, _ = _score(fx[shape], tmp_path / "zero.json", "off", "--lora", fx[shape + "-adapter"],
                        "--lora-scale", "0")
    assert _gap(served, merged) < 1e-4, _gap(served, merged)
    assert _gap(base, served) > 1e-2, _gap(base, served)
    assert _gap(base, zero) < 1e-6, _gap(base, zero)


def test_a_dense_ffn_adapter_alone_moves_the_dual_branch_scores(fx, tmp_path):
    """The dense branch's ffn_down by itself (LORA_ONLY): its hook is live on the dual-branch layer."""
    ad = tmp_path / "down"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(fx["dual"]), str(ad)], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL, env={**os.environ, "LORA_ONLY": "ffn_down"})
    base, _, _ = _score(fx["dual"], tmp_path / "base.json", "off")
    zero, _, _ = _score(fx["dual"], tmp_path / "zero.json", "off", "--lora", str(ad) + ".adapter.gguf",
                        "--lora-scale", "0")
    served, _, _ = _score(fx["dual"], tmp_path / "served.json", "off", "--lora", str(ad) + ".adapter.gguf")
    merged, _, _ = _score(str(ad) + ".merged.gguf", tmp_path / "merged.json", "off")
    assert _gap(base, zero) < 1e-6 and _gap(zero, served) > 1e-3, (_gap(base, zero), _gap(zero, served))
    assert _gap(served, merged) < 1e-4, _gap(served, merged)


def test_an_adapter_naming_a_removed_projection_is_refused(fx):
    for gpu in ("off", "99"):
        p = _run(["--gpu", gpu, "-m", fx["removed"], "--lora", fx["removed-absent"], "-p", "hi", "-n", "1"])
        assert p.returncode != 0
        assert b"blk.1.attn_q" in p.stderr, p.stderr.decode(errors="replace")[-600:]


@pytest.mark.parametrize("route_name", ["solo", "chunked"])
@pytest.mark.parametrize("shape", ["dual", "removed"])
def test_metal_serves_the_adapter_on_the_device(fx, tmp_path, shape, route_name):
    """The block-0 adapter against the merged file on the device, and the full adapter (every projection of every
    block that has it: the removed file's block 1 has its FFN and no attention) against the CPU."""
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
    c, _, _ = _score(fx[shape], tmp_path / "c.json", "off", "--lora", fx[shape + "-full"], env=env)
    g, actual, err = _score(fx[shape], tmp_path / "g.json", "99", "--lora", fx[shape + "-full"], env=env)
    assert actual["backend"] == "metal" and actual["gpu_layers"] == actual["layers"] > 0
    assert not actual["fallback"] and actual["experts_on_host"] == 0
    assert "adapter on device" in err, err[-800:]
    if route_name == "chunked":
        assert actual["paths"]["keep"]["rows_max"] > 1
    else:
        assert set(actual["paths"]) == {"solo"}
    assert _gap(c, g) < 1e-4, (route_name, _gap(c, g))
