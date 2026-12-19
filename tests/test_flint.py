"""flint (RecursiveSI): QK norms and attention sinks on every block, a
sliding window with rope on the blocks the boolean pattern marks and NoPE
full attention elsewhere, two leading dense blocks, then sigmoid-routed
experts with an always-on shared expert.

The arithmetic is checked against transformers' own flint in float32 on a
converted random model (docs/compat-reports/flint-2026-10-30/README.md);
these fixtures pin the binding: the file loads and decodes deterministically,
the sinks and the window take part, the two pattern arrays must agree, the
Metal path agrees with CPU scores, and the trainer advertises CPU support.
"""
import json
import math
import os
import pathlib
import subprocess
import sys

import pytest

from _metal_score import check_prefill

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _make(tmp_path, name, *extra):
    path = tmp_path / f"{name}.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-flint.py", str(path), *extra],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return path


def _run(runner_bin, model, *extra):
    return subprocess.run([runner_bin, "-m", model, "-p", "hello world, again and again",
                           "-n", "24", "--temp", "0", "-c", "256", *extra],
                          cwd=ROOT, capture_output=True, timeout=60)


def _decode(runner_bin, model):
    p = _run(runner_bin, model, "--gpu", "off")
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    return p.stdout


def test_loads_and_decodes_deterministically(runner_bin, tmp_path):
    m = _make(tmp_path, "flint")
    a = _decode(runner_bin, m)
    assert a and a == _decode(runner_bin, m)


def test_the_sinks_take_part(runner_bin, tmp_path):
    with_sinks = _decode(runner_bin, _make(tmp_path, "sinks"))
    without = _decode(runner_bin, _make(tmp_path, "nosinks", "--sinks-off"))
    assert with_sinks != without, "sinks at -1e4 decoded the same text: the sinks are not applied"


def test_the_window_takes_part(runner_bin, tmp_path):
    narrow = _decode(runner_bin, _make(tmp_path, "w4"))
    wide = _decode(runner_bin, _make(tmp_path, "w256", "--window", "256"))
    assert narrow != wide, "a window wider than the prompt decoded the same text: the window is ignored"


def test_the_rope_pattern_must_be_the_sliding_pattern(runner_bin, tmp_path):
    p = _run(runner_bin, _make(tmp_path, "mismatch", "--rope-mismatch"), "--gpu", "off")
    assert p.returncode != 0
    assert b"only files that rope exactly their sliding layers are supported" in p.stderr
    p = _run(runner_bin, _make(tmp_path, "norope", "--no-rope-pattern"), "--gpu", "off")
    assert p.returncode != 0 and b"rope_pattern arrays" in p.stderr


def _backend(runner_bin):
    caps = json.loads(subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE,
                                     timeout=60).stdout)
    return (caps.get("gpu") or {}).get("backend")


def test_cuda_keeps_it_on_the_cpu(runner_bin, tmp_path):
    # CUDA has no flint path (sinks with a sliding window, NoPE full layers, sigmoid routing with a shared expert);
    # the Apple GPU's is below
    if _backend(runner_bin) == "metal":
        return
    p = _run(runner_bin, _make(tmp_path, "auto"))
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    if b"gpu:" in p.stderr and b"using CPU" in p.stderr:
        assert b"flint is validated on the CPU" in p.stderr


def test_training_is_supported(runner_bin, tmp_path):
    # the three pieces the backward once lacked (the sigmoid router, the shared expert, the attention sinks) are
    # in it now: tests/test_flint_train.py trains, and make test-lora-grad checks the gradients
    m = _make(tmp_path, "flint")
    p = subprocess.run([runner_bin, "-m", m, "--adapt-info"],
                       cwd=ROOT, capture_output=True, timeout=60)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    info = json.loads(p.stdout)
    assert info["training"]["supported"] is True and info["training"]["host"] == "cpu", info
    assert info["adapter_serving"]["supported"] is True


# ---- flint on the Apple GPU (Metal parity). The published file is RecursiveSI's Q4_1: 256 experts, top 6 by
# sigmoid score, a shared expert, sinks and a sliding window on the roped blocks, NoPE full attention elsewhere. These
# fixtures carry each of those (the --wide ones in rows that store as Q4_1, 8 experts top 2, and --sel-bias's
# selection-only bias); a prompt far past the 4-position window keeps the window and the sinks in play.
LONG = ("hello world, again and again, the quick brown fox jumps over the lazy dog while the river runs past the "
        "old mill and the night comes slowly over the quiet valley")
VARIANTS = {
    "base": (),
    "wide": ("--wide", "--experts", "8:2"),
    "wide-bias": ("--wide", "--experts", "8:2", "--sel-bias"),
    "q4_1": ("--wide", "--experts", "8:2", "--q4_1"),
    "q4_1-bias": ("--wide", "--experts", "8:2", "--sel-bias", "--q4_1"),
}


@pytest.fixture(scope="module")
def metal_fx(runner_bin, tmp_path_factory):
    if _backend(runner_bin) != "metal":
        pytest.skip("no Metal backend on this machine")
    tmp = tmp_path_factory.mktemp("flint-metal")
    return {k: _make(tmp, k, *v) for k, v in VARIANTS.items()}


def _score(runner_bin, model, out, gpu):
    p = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", gpu, "-t", "2", "-c", "256", "--score",
                        "-p", LONG, "--score-out", str(out)], cwd=ROOT, env={**os.environ, "RUNNER_SCORE_CHUNKED": "0"}, capture_output=True, timeout=120)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    route = None
    for line in err.splitlines():
        if line.startswith("score: route "):
            route = json.loads(line[len("score: route "):])
    assert route and route["paths"]["solo"]["rows_max"] == 1, route
    result = json.loads(out.read_text())
    assert result["n_scored"] == len(result["logprobs"]) == len(result["tokens"]) - 1
    assert result["n_scored"] > 4 and all(math.isfinite(x) and x <= 0 for x in result["logprobs"])
    assert route and route["backend"] == result["score_route"]["backend"]
    if gpu == "off":
        assert route["backend"] == "cpu"
    return result, route, err


def _gap(a, b):
    assert a["tokens"] == b["tokens"]
    return max(abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"]))


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_metal_scores_match_cpu(runner_bin, metal_fx, tmp_path, variant):
    """Every layer on the Apple GPU (the route line), the sigmoid router (with its selection bias where the file
    has one) and the Q4_1 experts on the device: the log-probabilities within 1e-4 of the CPU's. The CPU's flint is
    checked against transformers' own (the module docstring); this gate holds the device to it."""
    cpu, _, _ = _score(runner_bin, metal_fx[variant], tmp_path / "cpu.json", "off")
    gpu, route, err = _score(runner_bin, metal_fx[variant], tmp_path / "gpu.json", "99")
    assert route and route["backend"] == "metal" and route["gpu_layers"] == route["layers"], err[-800:]
    assert route["experts_on_host"] == 0 and route["moe_layers"] > 0, route
    assert not route.get("fallback"), route
    assert _gap(cpu, gpu) < 1e-4, (variant, _gap(cpu, gpu))
    check_prefill(runner_bin, metal_fx[variant], LONG, grouped=variant != "base")


def test_metal_router_capacity(runner_bin, metal_fx, tmp_path):
    """The router's selection arrays hold 512 experts (Nemotron 3.5 Super VL's count; the published top-6 of 256
    runs well inside them). One more expert must take the CPU path."""
    for experts, backend in ((512, "metal"), (513, "cpu")):
        model = _make(tmp_path, f"top6-{experts}", "--wide", "--q4_1", "--sel-bias",
                      "--experts", f"{experts}:6")
        _, route, err = _score(runner_bin, model, tmp_path / f"{experts}.json", "auto")
        assert route["backend"] == backend and route["moe_layers"] == 2, route
        if backend == "metal":
            assert route["gpu_layers"] == 4 and route["experts_on_host"] == 0, route
        else:
            assert route["gpu_layers"] == 0 and "routes at most 512 of 512" in err, err[-800:]


def test_the_controls_move_the_scores_far_past_the_bound(runner_bin, metal_fx, tmp_path):
    """The bound above can see what it gates: the selection bias, and the sinks, each move the CPU's own scores
    by more than 100 times it."""
    wide, _, _ = _score(runner_bin, metal_fx["wide"], tmp_path / "wide.json", "off")
    bias, _, _ = _score(runner_bin, metal_fx["wide-bias"], tmp_path / "bias.json", "off")
    assert _gap(wide, bias) > 100 * 1e-4, _gap(wide, bias)
    off = _make(tmp_path, "sinks-off", "--sinks-off")
    base, _, _ = _score(runner_bin, metal_fx["base"], tmp_path / "base.json", "off")
    nos, _, _ = _score(runner_bin, off, tmp_path / "nos.json", "off")
    assert _gap(base, nos) > 100 * 1e-4, _gap(base, nos)


@pytest.mark.parametrize("variant", ["base"])
def test_metal_prefill_and_decode_give_the_cpus_text(runner_bin, metal_fx, variant):
    """Greedy text across the batched prefill and the decode steps. Only where the CPU's own margins are wide: on
    the Q4_1 fixture with the selection bias one decode step's top two candidates sit 8.0e-5 apart, inside the
    scores' bound, so its decode is held by the tie-aware gate instead (test-gpu-identity on every variant,
    teacher-forced decode with the routing free and pinned; the Makefile's Metal lines)."""
    text = {}
    for gpu in ("off", "99"):
        p = _run(runner_bin, metal_fx[variant], "--gpu", gpu)
        err = p.stderr.decode(errors="replace")
        assert p.returncode == 0, err[-800:]
        if gpu == "99":
            assert "gpu: Metal backend on" in err and "using CPU" not in err, err[-800:]
        text[gpu] = p.stdout
    assert text["99"] == text["off"], text
