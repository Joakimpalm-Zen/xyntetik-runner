"""nemotron_h_moe on the Apple GPU (Metal parity): the gate-less squared-ReLU routed and shared experts, the scaled
sigmoid router with its selection bias up to 512 experts (the real files route 6 of 128, 9 of 496 and 22 of 512),
the grouped Mamba-2 norm ([inner/groups, groups]), and dense Nemotron-H beside them. Each fixture's scores on Metal
are the CPU's within the cross-backend bound; the controls show the bound can see what it gates."""
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROMPT = "the runner trains"
BOUND = 1e-5
GEN = ROOT / "scripts/make-test-hybrid.py"
# the router geometries of the published files (experts, picks), all sigmoid, scale 5, the last expert biased in
ROUTERS = ((128, 6), (496, 9), (512, 22))


def _caps(runner_bin):
    out = subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE, check=True, text=True).stdout
    return (json.loads(out).get("gpu") or {}).get("backend")


@pytest.fixture(scope="module")
def metal(runner_bin):
    if _caps(runner_bin) != "metal":
        pytest.skip("no Metal backend on this machine")
    return runner_bin


def _gen(out, *args, **env):
    subprocess.run([sys.executable, str(GEN), str(out), *args], cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, **{k: str(v) for k, v in env.items()}))
    return pathlib.Path(str(out) + ".gguf")


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    d = tmp_path_factory.mktemp("nhm")
    out = {"moe": _gen(d / "moe", "--arch", "nemotron_h_moe"),
           "grouped": _gen(d / "grp", "--arch", "nemotron_h_moe", HYBRID_TEST_GROUPS=2)}
    for n, k in ROUTERS:
        env = dict(HYBRID_TEST_EXPERTS=f"{n},{k}", HYBRID_TEST_GATING=2, HYBRID_TEST_WSCALE=5,
                   HYBRID_TEST_SELB="last", HYBRID_TEST_GROUPS=2)
        out[f"r{n}"] = _gen(d / f"r{n}", "--arch", "nemotron_h_moe", **env)
        out[f"r{n}-zero-last"] = _gen(d / f"r{n}z", "--arch", "nemotron_h_moe", HYBRID_TEST_ZERO_LAST=1, **env)
    subprocess.run([sys.executable, str(ROOT / "scripts/make-test-nemotron.py"), str(d / "dense")], cwd=ROOT,
                   check=True, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, NEMOTRON_TEST_AMP="0.9", NEMOTRON_TEST_STATE="8", NEMOTRON_TEST_GROUPS="2"))
    out["dense"] = d / "dense.gguf"
    return out


def _score(runner_bin, model, gpu):
    p = subprocess.run([str(runner_bin), "-m", str(model), "-p", PROMPT, "--score", "8", "--gpu", gpu], cwd=ROOT,
                       capture_output=True, timeout=300, check=False)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = json.loads(next(line for line in p.stdout.decode().splitlines() if line.startswith("{")))
    route = json.loads(next(line.split("score: route ", 1)[1] for line in err.splitlines()
                            if line.startswith("score: route ")))
    return rec["logprobs"], route, err


def _gap(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


@pytest.mark.parametrize("name", ["moe", "grouped", "dense"] + [f"r{n}" for n, _ in ROUTERS])
def test_metal_runs_the_model_on_the_device_within_the_bound(metal, fx, name):
    """Every block on the device (no CPU fallback line), the experts with it, the scores the CPU's within the bound:
    the gate-less experts (relu(up)^2) routed and shared, the sigmoid router with its weight scale and selection bias
    at the published counts, and the grouped norm."""
    cpu, _, _ = _score(metal, fx[name], "off")
    gpu, route, err = _score(metal, fx[name], "auto")
    assert route["backend"] == "metal" and route["gpu_layers"] == route["layers"], (route, err[-600:])
    assert route["experts_on_host"] == 0 and not route.get("fallback"), route
    assert "using CPU" not in err, err[-600:]
    assert _gap(cpu, gpu) < BOUND, (name, _gap(cpu, gpu))


@pytest.mark.parametrize("n", [n for n, _ in ROUTERS])
def test_the_last_expert_routes_on_both_backends(metal, fx, n):
    """The bias puts the highest-index expert in every token's choice: zeroing it moves the CPU's scores and the
    device's by the same amount, far past the bound (a router whose arrays or counts stop short never reaches it),
    and the twin is the CPU's on the device too."""
    cpu, _, _ = _score(metal, fx[f"r{n}"], "off")
    gpu, _, _ = _score(metal, fx[f"r{n}"], "auto")
    zc, _, _ = _score(metal, fx[f"r{n}-zero-last"], "off")
    zg, route, _ = _score(metal, fx[f"r{n}-zero-last"], "auto")
    assert route["backend"] == "metal", route
    assert _gap(cpu, zc) > 100 * BOUND and _gap(gpu, zg) > 100 * BOUND, (_gap(cpu, zc), _gap(gpu, zg))
    assert _gap(zc, zg) < BOUND


def _gen_text(runner_bin, model, gpu, **env):
    e = {k: v for k, v in os.environ.items() if k not in ("RUNNER_MOE_TRACE", "RUNNER_MOE_REPLAY")}
    e.update({k: str(v) for k, v in env.items()})
    p = subprocess.run([str(runner_bin), "-m", str(model), "-p", "The quick brown fox", "-n", "8", "--temp", "0",
                        "--gpu", gpu, "-t", "2"], cwd=ROOT, capture_output=True, timeout=300, env=e, check=False)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    return p.stdout, err


@pytest.mark.parametrize("n", [496, 512])
def test_the_replay_router_takes_the_bias_and_the_counts(metal, fx, tmp_path, n):
    """Both router kernels: the CPU's routing recorded, then replayed on the device (k_moe_route_replay): every
    (position, layer) is forced and none differs from the device's own choice with the selection bias, and the
    text is the CPU's; the plain device router writes the same text."""
    trace = tmp_path / "trace.jsonl"
    cpu, _ = _gen_text(metal, fx[f"r{n}"], "off", RUNNER_MOE_TRACE=trace)
    rep, err = _gen_text(metal, fx[f"r{n}"], "auto", RUNNER_MOE_REPLAY=trace)
    plain, _ = _gen_text(metal, fx[f"r{n}"], "auto")
    line = next(ln for ln in err.splitlines() if ln.startswith("moe-replay: ") and "forced" in ln)
    nums = [int(w) for w in line.replace(",", " ").split() if w.isdigit()]
    assert nums[0] > 0 and nums[1] == 0 and nums[2] == 0, line
    assert "Metal backend" in err, err[-600:]
    assert rep == cpu == plain


def test_grouped_prefill_includes_expert_511(metal, tmp_path):
    """Use quantized up and down banks so the device groups picks by expert."""
    from _metal_score import check_prefill

    base = _gen(tmp_path / "wide", "--arch", "nemotron_h_moe", HYBRID_TEST_EXPERTS="512,22",
                HYBRID_TEST_GATING=2, HYBRID_TEST_WSCALE=5, HYBRID_TEST_SELB="last",
                HYBRID_TEST_GROUPS=4, HYBRID_TEST_Q4=1)
    quant = tmp_path / "q4.gguf"
    subprocess.run([metal, "-m", base, "--gpu", "off", "--quantize", quant, "--quant", "q4_0"],
                   check=True, capture_output=True, timeout=120)
    check_prefill(metal, quant, "The runner trains on the selected experts. " * 6, grouped=True)
