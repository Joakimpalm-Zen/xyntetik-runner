"""k2-horizon (IFM K2-Horizon, the dense members): a llama-shaped decoder
whose RMSNorms normalise the hidden vector in attention.group_norm_groups
equal slices before one full-width weight.

The fixture scales the embedding table's slices 1x, 8x, 64x and 512x, so one
RMS over the whole vector (the full-width norm) is dominated by the last slice
and the grouped norm is not: the two must decode differently. The real
model's math is gated separately on the publisher's files; these tests pin
the group boundary, the refusals and the device routes.

Metal normalises the hidden vector one group at a time. Compare single-row
and batched scores with CPU, check partial offload, and verify that the
full-width attention kernel only runs for a single group. CUDA builds
use the CPU for grouped inference.
"""
import json
import math
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _make(tmp_path, name, *extra):
    path = tmp_path / f"{name}.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py",
                    *extra, str(path)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return path


def _decode(runner_bin, model, n=24):
    p = subprocess.run([runner_bin, "-m", model, "-p", "hello world, again and again",
                        "-n", str(n), "--temp", "0", "--gpu", "off", "-c", "256"],
                       cwd=ROOT, capture_output=True, timeout=60)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    return p.stdout


def test_grouped_norm_is_not_the_full_width_norm(runner_bin, tmp_path):
    grouped = _decode(runner_bin, _make(tmp_path, "g4", "--k2-horizon", "4"))
    full = _decode(runner_bin, _make(tmp_path, "g1", "--k2-horizon", "4",
                                     "--k2-declare-groups", "1"))
    assert grouped and full
    assert grouped != full, "4 groups decoded like 1: the groups are not applied"
    assert grouped == _decode(runner_bin, _make(tmp_path, "g4b", "--k2-horizon", "4"))


def test_a_group_count_that_does_not_divide_the_width_is_refused(runner_bin, tmp_path):
    m = _make(tmp_path, "g3", "--k2-horizon", "4", "--k2-declare-groups", "3")
    p = subprocess.run([runner_bin, "-m", m, "-p", "hi", "-n", "1", "--gpu", "off"],
                       cwd=ROOT, capture_output=True, timeout=60)
    assert p.returncode != 0
    assert b"norm groups do not divide" in p.stderr


def test_training_is_admitted(runner_bin, tmp_path):
    """The backward's norm adjoints are grouped as the forward's norms (xnorm_bw; make test-lora-grad's k2-horizon
    lines hold the gradients to finite differences at 1, 2 and 4 groups)."""
    m = _make(tmp_path, "g4", "--k2-horizon", "4")
    p = subprocess.run([runner_bin, "-m", m, "--adapt-info"],
                       cwd=ROOT, capture_output=True, timeout=60)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    info = json.loads(p.stdout)
    assert info["training"]["supported"] is True, info


def _train(runner_bin, model, corpus, out, *extra):
    p = subprocess.run([runner_bin, "train", corpus, "-m", model, "--steps", "4", "--save-every", "2", "--lr", "3e-3",
                        "-s", "11", "-t", "2", "--train-ctx", "16", "--out", out, *extra], cwd=ROOT,
                       capture_output=True, timeout=300, env={**os.environ, "RUNNER_TRAIN_PROF": "1"})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = json.loads(pathlib.Path(str(out) + ".train.json").read_text())
    return pathlib.Path(out).read_bytes(), [json.loads(l)["loss"] for l in p.stdout.splitlines() if l], err, rec


def test_cpu_trains_resumes_and_serves(runner_bin, tmp_path):
    m = _make(tmp_path, "g4", "--k2-horizon", "4")
    corpus = tmp_path / "c.txt"
    corpus.write_text("the runner trains the adapter and the adapter learns the corpus. " * 4)
    adapter, losses, _, _ = _train(runner_bin, m, corpus, tmp_path / "a.gguf")
    assert len(losses) == 4 and all(math.isfinite(x) for x in losses), losses
    resumed, tail, _, _ = _train(runner_bin, m, corpus, tmp_path / "r.gguf", "--resume",
                                 str(tmp_path / "a.gguf") + ".step-00002")
    assert tail == losses[2:] and resumed == adapter
    base, _, _ = _score(runner_bin, m, tmp_path / "b.json", "off")
    zero, _, _ = _score_lora(runner_bin, m, tmp_path / "z.json", "off", tmp_path / "a.gguf", "0")
    served, _, _ = _score_lora(runner_bin, m, tmp_path / "s.json", "off", tmp_path / "a.gguf")
    assert zero == base and _gap(base, served) > 1e-6


# ---- Metal: the grouped norm on the device

TEXT = "the quick brown fox jumps over the lazy dog and then the dog sleeps under the old oak tree"
ROUTES = {"solo": {"RUNNER_SCORE_CHUNKED": "0"}, "chunked": {"RUNNER_SCORE_CHUNKED": "1", "RUNNER_METAL_MM": "0"}}


def _metal(runner_bin):
    caps = json.loads(subprocess.run([runner_bin, "--caps"], cwd=ROOT, capture_output=True, timeout=60).stdout)
    return (caps.get("gpu") or {}).get("backend") == "metal"


def _score(runner_bin, model, out, gpu, route="solo", env=None):
    p = subprocess.run([runner_bin, "-m", model, "--gpu", gpu, "-t", "2", "-c", "256", "--score", "-p", TEXT,
                        "--score-out", out], cwd=ROOT, capture_output=True, timeout=120,
                       env={**os.environ, **ROUTES[route], **(env or {})})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = next((json.loads(l[len("score: route "):]) for l in err.splitlines() if l.startswith("score: route ")), None)
    return json.loads(pathlib.Path(out).read_text())["logprobs"], rec, err


def _gap(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("route", ["solo", "chunked"])
@pytest.mark.parametrize("groups", [1, 2, 4])
def test_metal_scores_match_cpu(runner_bin, tmp_path, groups, route):
    if not _metal(runner_bin):
        pytest.skip("no Metal backend on this machine")
    m = _make(tmp_path, f"g{groups}", "--k2-horizon", str(groups))
    cpu, _, _ = _score(runner_bin, m, tmp_path / "c.json", "off", route)
    dev, rec, err = _score(runner_bin, m, tmp_path / "d.json", "99", route)
    assert rec and rec["backend"] == "metal" and rec["gpu_layers"] == rec["layers"] and not rec["fallback"], err[-800:]
    assert "normalises in groups" not in err
    if route == "chunked":
        assert rec["paths"]["keep"]["rows_max"] > 1, rec
    else:
        assert set(rec["paths"]) == {"solo"}, rec
    assert _gap(cpu, dev) < 1e-4, (groups, route, _gap(cpu, dev))


def test_metal_partial_offload_keeps_the_groups_on_both_sides(runner_bin, tmp_path):
    """One layer on the device, one on the CPU, the final norm on the host: the CPU's scores."""
    if not _metal(runner_bin):
        pytest.skip("no Metal backend on this machine")
    m = _make(tmp_path, "g4", "--k2-horizon", "4")
    cpu, _, _ = _score(runner_bin, m, tmp_path / "c.json", "off")
    dev, rec, err = _score(runner_bin, m, tmp_path / "d.json", "1")
    assert rec and rec["backend"] == "metal" and rec["gpu_layers"] == 1 < rec["layers"], err[-800:]
    assert _gap(cpu, dev) < 1e-4, _gap(cpu, dev)


def test_metal_grouped_norm_is_not_the_full_width_norm(runner_bin, tmp_path):
    """The same weights declared with one group score differently on the device: the device applies the groups."""
    if not _metal(runner_bin):
        pytest.skip("no Metal backend on this machine")
    g4, first, _ = _score(runner_bin, _make(tmp_path, "g4", "--k2-horizon", "4"), tmp_path / "a.json", "99")
    g1, second, _ = _score(runner_bin, _make(tmp_path, "g1", "--k2-horizon", "4", "--k2-declare-groups", "1"),
                      tmp_path / "b.json", "99")
    assert first["backend"] == second["backend"] == "metal"
    assert _gap(g4, g1) > 1e-2, _gap(g4, g1)


def test_metal_decode_fusion_changes_no_token(runner_bin, tmp_path):
    """The fused residual add and norm (k_add_rmsnorm, its groups' slices) against the split path: the same greedy
    tokens, and the CPU's."""
    if not _metal(runner_bin):
        pytest.skip("no Metal backend on this machine")
    m = _make(tmp_path, "g4", "--k2-horizon", "4")
    def gen(gpu, fuse):
        p = subprocess.run([runner_bin, "-m", m, "-p", "hello world, again and again", "-n", "24", "--temp", "0",
                            "--gpu", gpu, "-c", "256"], cwd=ROOT, capture_output=True, timeout=60,
                           env={**os.environ, "RUNNER_METAL_FUSE": fuse})
        assert p.returncode == 0, p.stderr.decode(errors="replace")
        return p.stdout, p.stderr.decode(errors="replace")
    fused, err = gen("99", "1")
    split, _ = gen("99", "0")
    assert "decode fusion on" in err and fused == split == gen("off", "1")[0]


def test_metal_info_names_the_device(runner_bin, tmp_path):
    """--info adapter offers the device's adapter kernels and --info fit predicts no CPU fallback for a grouped file."""
    if not _metal(runner_bin):
        pytest.skip("no Metal backend on this machine")
    m = _make(tmp_path, "g4", "--k2-horizon", "4")
    info = json.loads(subprocess.run([runner_bin, "-m", m, "--info", "adapter"], cwd=ROOT, capture_output=True,
                                     timeout=60).stdout)
    assert info["adapter_serving"]["supported"] and info["adapter_serving"]["device_kernels"] == "metal", info
    fit = json.loads(subprocess.run([runner_bin, "--info", "fit", "-m", m, "--format", "json", "-c", "256"], cwd=ROOT,
                                    capture_output=True, timeout=60).stdout)
    assert not any("runs_on_cpu" in json.dumps(n) for n in fit.get("notes", [])), fit.get("notes")
    text = subprocess.run([runner_bin, "--info", "fit", "-m", m, "-c", "256"], cwd=ROOT, capture_output=True,
                          timeout=60, text=True)
    assert "runs on the CPU" not in text.stdout, text.stdout


def _score_lora(runner_bin, model, out, gpu, lora, scale=None, route="solo"):
    extra = ["--lora", str(lora)] + (["--lora-scale", scale] if scale is not None else [])
    p = subprocess.run([runner_bin, "-m", model, "--gpu", gpu, "-t", "2", "-c", "256", *extra, "--score", "-p", TEXT,
                        "--score-out", out], cwd=ROOT, capture_output=True, timeout=120,
                       env={**os.environ, **ROUTES[route]})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = next((json.loads(l[len("score: route "):]) for l in err.splitlines() if l.startswith("score: route ")), None)
    return json.loads(pathlib.Path(out).read_text())["logprobs"], rec, err


@pytest.mark.parametrize("groups", [1, 4])
def test_metal_trains_on_the_device_and_serves_there(runner_bin, tmp_path, groups):
    """--train-gpu: every weight product on the device (the CPU-order kernels), the CPU's adapter byte for byte, a
    resume from step 2 the same; the trained adapter served on the device within 1e-4 of the CPU on both routes."""
    if not _metal(runner_bin):
        pytest.skip("no Metal backend on this machine")
    m = _make(tmp_path, f"g{groups}", "--k2-horizon", str(groups))
    corpus = tmp_path / "c.txt"
    corpus.write_text("the runner trains the adapter and the adapter learns the corpus. " * 4)
    cpu, lc, _, _ = _train(runner_bin, m, corpus, tmp_path / "cpu.gguf")
    gpu, lg, err, rec = _train(runner_bin, m, corpus, tmp_path / "gpu.gguf", "--train-gpu")
    p = rec["products"]
    assert p["device"] == "metal" and p["tensors_on_device"] > 0 and p["tensors_on_cpu"] == 0, p
    assert len(lg) == 4 and all(math.isfinite(x) for x in lg)
    assert lg == lc and gpu == cpu
    resumed, tail, _, _ = _train(runner_bin, m, corpus, tmp_path / "r.gguf", "--train-gpu", "--resume",
                                 str(tmp_path / "gpu.gguf") + ".step-00002")
    assert tail == lg[2:] and resumed == gpu
    for route in ROUTES:
        c, _, _ = _score_lora(runner_bin, m, tmp_path / "c.json", "off", tmp_path / "gpu.gguf", route=route)
        g, rec, serr = _score_lora(runner_bin, m, tmp_path / "g.json", "99", tmp_path / "gpu.gguf", route=route)
        assert rec["backend"] == "metal" and "adapter on device" in serr, serr[-800:]
        if route == "chunked":
            assert rec["paths"]["keep"]["rows_max"] > 1
        else:
            assert set(rec["paths"]) == {"solo"}
        assert _gap(c, g) < 1e-4, (route, _gap(c, g))


@pytest.mark.parametrize("kind", ["q8_0", "q4_k", "q6_k"])
def test_metal_front_respects_groups(runner_bin, tmp_path, kind):
    """The fused attention front normalises the whole row. Only the single-group control can use it."""
    if not _metal(runner_bin):
        pytest.skip("no Metal backend on this machine")
    for groups in (1, 4):
        base = _make(tmp_path, f"wide{groups}", "--wide", "--k2-horizon", "4", "--k2-declare-groups", str(groups))
        model = tmp_path / f"quant{groups}.gguf"
        subprocess.run([runner_bin, "--gpu", "off", "-m", base, "--quantize", model, "--quant", kind],
                       cwd=ROOT, check=True, capture_output=True, timeout=120)
        cpu, _, _ = _score(runner_bin, model, tmp_path / "c.json", "off")
        dev, route, err = _score(runner_bin, model, tmp_path / "d.json", "99",
                                 env={"RUNNER_METAL_FRONT": "all", "RUNNER_METAL_FUSE": "1"})
        assert route["backend"] == "metal" and set(route["paths"]) == {"solo"}
        assert ("gpu: attention front on" in err) == (groups == 1), err[-1200:]
        assert _gap(cpu, dev) < 1e-4
