"""Dense Granite on Metal, with the four muP scalars active.

The wide fixture has 64 values per attention head. Its fixed scale
of 0.25 differs from the default 1/sqrt(64). Its 256-wide rows fit
the Q4_K and Q6_K blocks used in the Q4_K_M exports.

Compare a live adapter against weights merged in Python. Training and
resume are covered separately in test_mamba2_lora.py.
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest

from _metal_score import check_prefill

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
    caps = json.loads(_run(["--caps"]).stdout)
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("no Metal backend on this machine")
    d = tmp_path_factory.mktemp("granite-metal")
    base = d / "granite.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--granite", "--wide", str(base)], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(base), str(d / "ad")], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL, env={**os.environ, "LORA_TARGETS": "all"})
    files = {"f32": base, "adapter": d / "ad.adapter.gguf", "merged": d / "ad.merged.gguf"}
    for kind in ("q8_0", "q4_k", "q6_k"):
        files[kind] = d / f"granite-{kind}.gguf"
        p = _run(["--gpu", "off", "-m", base, "--quantize", files[kind], "--quant", kind])
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    return files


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


def _route_ok(route, route_name, err):
    assert route and route["backend"] == "metal" and route["gpu_layers"] == route["layers"] > 0 and not route["fallback"], err[-800:]
    if route_name == "solo":
        assert set(route["paths"]) == {"solo"}, route
    else:
        assert route["paths"]["keep"]["rows_max"] > 1, route


@pytest.mark.parametrize("route_name", ["solo", "chunked"])
@pytest.mark.parametrize("dtype", ["f32", "q8_0", "q4_k", "q6_k"])
def test_metal_scores_match_cpu(fx, tmp_path, dtype, route_name):
    env = ROUTES[route_name]
    cpu, _, _ = _score(fx[dtype], tmp_path / "cpu.json", "off", env=env)
    gpu, route, err = _score(fx[dtype], tmp_path / "gpu.json", "99", env=env)
    _route_ok(route, route_name, err)
    assert dtype.upper() in route["weights"], route["weights"]
    if route_name == "chunked":
        check_prefill(RUNNER, fx[dtype], TEXT)
    assert _gap(cpu, gpu) < 1e-4, (dtype, route_name, _gap(cpu, gpu))


@pytest.mark.parametrize("route_name", ["solo", "chunked"])
def test_metal_serves_an_adapter_as_its_merged_weights(fx, tmp_path, route_name):
    """Compare every block 0 adapter with a CPU run of the merged weights."""
    env = ROUTES[route_name]
    merged, _, _ = _score(fx["merged"], tmp_path / "merged.json", "off", env=env)
    served, route, err = _score(fx["f32"], tmp_path / "served.json", "99", "--lora", fx["adapter"], env=env)
    _route_ok(route, route_name, err)
    assert "adapter on device" in err, err[-800:]
    if route_name == "chunked":
        check_prefill(RUNNER, fx["f32"], TEXT, "--lora", fx["adapter"])
    assert _gap(served, merged) < 1e-4, (route_name, _gap(served, merged))
    cpu, _, _ = _score(fx["f32"], tmp_path / "cpu.json", "off", "--lora", fx["adapter"], env=env)
    assert _gap(cpu, served) < 1e-4, (route_name, _gap(cpu, served))
    base, _, _ = _score(fx["f32"], tmp_path / "base.json", "off", env=env)
    assert _gap(base, served) > 1e-3, _gap(base, served)
