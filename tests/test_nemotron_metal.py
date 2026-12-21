"""nemotron_h_moe on the Apple GPU (Metal parity): the gate-less squared-ReLU routed and shared experts, the scaled
sigmoid router with its selection bias up to 512 experts (the real files route 6 of 128, 9 of 496 and 22 of 512),
the grouped Mamba-2 norm ([inner/groups, groups]), and dense Nemotron-H beside them. Each fixture's scores on Metal
are the CPU's within the cross-backend bound; the controls show the bound can see what it gates."""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROMPT = "the runner trains"
BOUND = 1e-5
# The amplitude-0.6 fixtures (the latent family): their squared-ReLU experts square up-projection values large enough
# that the backends' different dot orders show past 1e-5 (1.4e-5 measured at 4 groups; the dense 4-group Nemotron-H
# fixture at amplitude 0.9 reads 3.2e-5 on the path before these experts), so they take the latent suite's 1e-4, which
# their controls still clear by more than 1000 times (0.18 and 0.19)
AMP_BOUND = 1e-4
AMP = {"latent", "latent-composed", "hetero", "hetero-padded", "latent-g4", "latent-r512",
       # the 256-wide typed experts at amplitude 0.2: 1.2e-5 measured; zeroing them moves the scores by 0.6 to 0.9
       "q4_0", "q5_0", "iq2_xxs", "q4_0-latent", "iq2_xxs-hetero", "nvfp4", "nvfp4-base"}


def _bound(name):
    return AMP_BOUND if name in AMP else BOUND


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
def fx(tmp_path_factory, runner_bin):
    d = tmp_path_factory.mktemp("nhm")
    out = {"moe": _gen(d / "moe", "--arch", "nemotron_h_moe"),
           "grouped": _gen(d / "grp", "--arch", "nemotron_h_moe", HYBRID_TEST_GROUPS=2)}
    for n, k in ROUTERS:
        env = dict(HYBRID_TEST_EXPERTS=f"{n},{k}", HYBRID_TEST_GATING=2, HYBRID_TEST_WSCALE=5,
                   HYBRID_TEST_SELB="last", HYBRID_TEST_GROUPS=2)
        out[f"r{n}"] = _gen(d / f"r{n}", "--arch", "nemotron_h_moe", **env)
        out[f"r{n}-zero-last"] = _gen(d / f"r{n}z", "--arch", "nemotron_h_moe", HYBRID_TEST_ZERO_LAST=1, **env)
    # LatentMoE (Super, Bolt) with its composed twin, per-layer widths with the zero-padded twin, the two controls,
    # and the latent shape at 4 groups and at 512 experts, 22 a token; at amplitude 0.6 (tests/test_nemotron_latent_moe
    # .py's), where the experts move the scores far past the bound
    amp = dict(HYBRID_TEST_AMP="0.6")
    out["latent"] = _gen(d / "lat", "--arch", "nemotron_h_moe", "--latent", "16", **amp)
    out["latent-composed"] = pathlib.Path(str(d / "lat") + ".composed.gguf")
    out["hetero"] = _gen(d / "het", "--arch", "nemotron_h_moe", "--hetero", "--latent", "16", **amp)
    out["hetero-padded"] = pathlib.Path(str(d / "het") + ".padded.gguf")
    out["latent-zero-experts"] = _gen(d / "latz", "--arch", "nemotron_h_moe", "--latent", "16",
                                      HYBRID_TEST_LATENT_BREAK="zero-experts", **amp)
    out["hetero-zero-narrow"] = _gen(d / "hetz", "--arch", "nemotron_h_moe", "--hetero", "--latent", "16",
                                     HYBRID_TEST_HETERO_BREAK="zero-narrow", **amp)
    out["latent-g4"] = _gen(d / "latg4", "--arch", "nemotron_h_moe", "--latent", "16", HYBRID_TEST_GROUPS=4, **amp)
    out["latent-r512"] = _gen(d / "latr", "--arch", "nemotron_h_moe", "--latent", "16", HYBRID_TEST_EXPERTS="512,22",
                              HYBRID_TEST_GATING=2, HYBRID_TEST_WSCALE=5, HYBRID_TEST_GROUPS=2, **amp)
    # the published expert types at 256-wide rows: Q5_0 (Nano), Q4_0 (Lightning, Super) and IQ2_XXS (Bolt, routed and
    # shared), Q4_0 and IQ2_XXS also with the latent pair (256) and IQ2_XXS with per-layer widths (256 and 512); at
    # amplitude 0.2, where the experts carry the scores (the default leaves them below the bound)
    wide = dict(HYBRID_TEST_WIDE=1, HYBRID_TEST_AMP="0.2")
    for t in ("q4_0", "q5_0", "iq2_xxs"):
        out[t] = _gen(d / t, "--arch", "nemotron_h_moe", HYBRID_TEST_EXPERT_TYPE=t, **wide)
    out["q4_0-latent"] = _gen(d / "q4l", "--arch", "nemotron_h_moe", "--latent", "256", HYBRID_TEST_EXPERT_TYPE="q4_0",
                              **wide)
    out["q4_0-latent-zero-experts"] = _gen(d / "q4lz", "--arch", "nemotron_h_moe", "--latent", "256",
                                           HYBRID_TEST_EXPERT_TYPE="q4_0", HYBRID_TEST_LATENT_BREAK="zero-experts",
                                           **wide)
    out["iq2_xxs-hetero"] = _gen(d / "iq2h", "--arch", "nemotron_h_moe", "--hetero", "--latent", "256",
                                 HYBRID_TEST_EXPERT_TYPE="iq2_xxs", **wide)
    out["iq2_xxs-hetero-zero-narrow"] = _gen(d / "iq2hz", "--arch", "nemotron_h_moe", "--hetero", "--latent", "256",
                                             HYBRID_TEST_EXPERT_TYPE="iq2_xxs", HYBRID_TEST_HETERO_BREAK="zero-narrow",
                                             **wide)
    # Bolt's shape: IQ2_XXS experts at latent 256, 4 groups, and the SSM projections (ssm_in, ssm_out) rewritten to
    # two-level NVFP4 with their per-tensor scale companions (the runner's own writer)
    out["nvfp4-base"] = _gen(d / "nvb", "--arch", "nemotron_h_moe", "--latent", "256", HYBRID_TEST_EXPERT_TYPE="iq2_xxs",
                             HYBRID_TEST_GROUPS=4, **wide)
    plan = d / "nvfp4-plan.json"
    plan.write_text(json.dumps({"default": "keep", "rules": [{"match": "ssm_in.weight", "type": "nvfp4"},
                                                             {"match": "ssm_out.weight", "type": "nvfp4"}]}))
    rw = d / "nvfp4.gguf"
    subprocess.run([str(runner_bin), "-m", str(out["nvfp4-base"]), "--rewrite", str(rw), "--type-plan", str(plan)],
                   cwd=ROOT, check=True, capture_output=True, timeout=300)
    out["nvfp4"] = rw
    subprocess.run([sys.executable, str(ROOT / "scripts/make-test-nemotron.py"), str(d / "dense")], cwd=ROOT,
                   check=True, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, NEMOTRON_TEST_AMP="0.9", NEMOTRON_TEST_STATE="8", NEMOTRON_TEST_GROUPS="2"))
    out["dense"] = d / "dense.gguf"
    return out


def _score(runner_bin, model, gpu, prompt=PROMPT, **env):
    p = subprocess.run([str(runner_bin), "-m", str(model), "-p", prompt, "--score", "8", "--gpu", gpu], cwd=ROOT,
                       capture_output=True, timeout=300, check=False,
                       env=dict(os.environ, **{k: str(v) for k, v in env.items()}))
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = json.loads(next(line for line in p.stdout.decode().splitlines() if line.startswith("{")))
    route = json.loads(next(line.split("score: route ", 1)[1] for line in err.splitlines()
                            if line.startswith("score: route ")))
    return rec["logprobs"], route, err


def _gap(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def _check_f16_scores(model, cpu, gpu, bound):
    # A single f16 rounding boundary in the attention block can move a
    # later target past the expert bound. Match both unmodified CLI runs
    # first. The replay accepts only adjacent, correctly rounded codes
    # within the pre-store ULP, frequency and coverage gates.
    env = dict(os.environ, GPU_ID_F16_REPLAY="1", GPU_ID_LIMIT="1e-5", GPU_ID_SCORE_TEXT=PROMPT)
    p = subprocess.run([ROOT / "test-gpu-identity", model, "0", "1"], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0 and "gpu-identity: ok" in p.stdout, (p.stdout, p.stderr[-800:])
    assert "48 rows, 768 values" in p.stdout, p.stdout
    rows = [line.split() for line in p.stdout.splitlines() if line.startswith("target-score ")]
    assert len(rows) == len(cpu) == len(gpu) == 24, p.stdout
    for i, (_, pos, host, device, replay) in enumerate(rows):
        assert int(pos) == i
        assert abs(cpu[i] - float(host)) < 1e-6 and abs(gpu[i] - float(device)) < 1e-6, (i, cpu[i], gpu[i], rows[i])
        assert abs(gpu[i] - float(replay)) < bound, (i, rows[i])


@pytest.mark.parametrize("name", ["moe", "grouped", "dense"] + [f"r{n}" for n, _ in ROUTERS] +
                         ["latent", "latent-composed", "hetero", "hetero-padded", "latent-g4", "latent-r512"] +
                         ["q4_0", "q5_0", "iq2_xxs", "q4_0-latent", "iq2_xxs-hetero", "nvfp4"])
def test_metal_runs_the_model_on_the_device_within_the_bound(metal, fx, name):
    """Every block on the device (no CPU fallback line), the experts with it, the scores the CPU's within the bound:
    the gate-less experts (relu(up)^2) routed and shared, the sigmoid router with its weight scale and selection bias
    at the published counts, and the grouped norm."""
    cpu, _, _ = _score(metal, fx[name], "off")
    gpu, route, err = _score(metal, fx[name], "auto")
    assert route["backend"] == "metal" and route["gpu_layers"] == route["layers"], (route, err[-600:])
    assert route["experts_on_host"] == 0 and not route.get("fallback"), route
    assert "using CPU" not in err, err[-600:]
    if name in ("latent", "latent-composed", "hetero", "hetero-padded"):
        _check_f16_scores(fx[name], cpu, gpu, _bound(name))
    else:
        assert _gap(cpu, gpu) < _bound(name), (name, _gap(cpu, gpu))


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


@pytest.mark.parametrize("name,twin", [("latent", "latent-composed"), ("hetero", "hetero-padded")])
def test_the_twins_are_one_function_on_the_device(metal, fx, name, twin):
    """The latent file and its composed twin (no latent pair, the experts composed with it), and the per-layer widths
    file and its zero-padded twin, compute one function: on the device each pair agrees within the bound, so a latent
    pair applied in the wrong place or a layer run at the wrong width shows as a disagreement."""
    a, ra, _ = _score(metal, fx[name], "auto")
    b, rb, _ = _score(metal, fx[twin], "auto")
    assert ra["backend"] == rb["backend"] == "metal", (ra, rb)
    assert _gap(a, b) < _bound(name), (name, _gap(a, b))


@pytest.mark.parametrize("name,control", [("latent", "latent-zero-experts"), ("hetero", "hetero-zero-narrow"),
                                          ("q4_0-latent", "q4_0-latent-zero-experts"),
                                          ("iq2_xxs-hetero", "iq2_xxs-hetero-zero-narrow")])
def test_the_controls_reach_the_logits_on_the_device(metal, fx, name, control):
    """The latent experts zeroed, and the narrower layer's experts zeroed, each move the device's scores by more than
    100 times the bound: the twins above can see what they gate."""
    a, _, _ = _score(metal, fx[name], "auto")
    b, route, _ = _score(metal, fx[control], "auto")
    assert route["backend"] == "metal", route
    assert _gap(a, b) > 100 * _bound(name), (name, _gap(a, b))


def _fit(runner_bin, model, *extra):
    p = subprocess.run([str(runner_bin), "-m", str(model), "--info", "fit", "-c", "512", "-b", "64", *extra], cwd=ROOT,
                       capture_output=True, timeout=120, check=False)
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    return p.stdout.decode(errors="replace")


def test_the_fit_reads_per_layer_pick_counts(runner_bin, fx):
    """Bolt publishes expert_used_count as a per-layer array (0 on the blocks without experts): the fit reports the
    loader's count, not the header scalar's 0, in text and JSON alike, on any backend."""
    text = _fit(runner_bin, fx["hetero"])
    assert "MoE 6 experts, 2 used" in text, text
    rec = json.loads(_fit(runner_bin, fx["hetero"], "--format", "json"))
    assert rec["model"]["experts"] == 6 and rec["model"]["experts_used"] == 2, rec["model"]


@pytest.mark.parametrize("name", ["latent", "hetero"])
def test_the_metal_fit_takes_latent_and_per_layer_widths(metal, fx, name):
    """The fit's admission follows the load's: on Metal a LatentMoE file and one whose expert widths vary by layer are
    the device's, so the fit names no CPU route for them (CUDA's still does: cuda_admit refuses both)."""
    text = _fit(metal, fx[name])
    assert "runs on the CPU" not in text and "has no device path" not in text, text
    rec = json.loads(_fit(metal, fx[name], "--format", "json"))
    assert not any(note["code"] == "runs_on_cpu" for note in rec["notes"]), rec["notes"]


def test_metal_fit_keeps_cpu_note_when_the_scan_exceeds_the_device_limit(metal, tmp_path):
    """The latent width is valid, but the Metal Mamba-2 kernel covers at most 256 state elements."""
    large = _gen(tmp_path / "large", "--arch", "nemotron_h_moe", "--latent", "16", HYBRID_TEST_STATE=257)
    _, route, err = _score(metal, large, "auto")
    assert route["backend"] == "cpu" and "state wider than 256" in err, err
    report = json.loads(_fit(metal, large, "--format", "json"))
    assert any(note["code"] == "runs_on_cpu" for note in report["notes"]), report["notes"]


LONG = "the runner trains the adapter on the device while the host keeps the cache warm for the next request"


@pytest.mark.parametrize("name,grouped", [("q4_0", True), ("q4_0-latent", True), ("iq2_xxs", False),
                                          ("iq2_xxs-hetero", False), ("nvfp4", False)])
def test_batched_prefill_runs_the_experts_on_the_device(metal, fx, name, grouped):
    """Chunked scoring (16-row prefill batches): Q4_0 experts take the grouped-MMA prefill route, the latent ones too,
    and match the CPU's batched scores and the slot matvec's (RUNNER_METAL_MOE_MM=0); IQ2_XXS's slots take the
    matvec. The dense projections are pinned to the identity prefill route (RUNNER_METAL_MM=0): the promoted
    tolerance-class GEMM's differences, squared by these experts' ReLU, are that route's own bound, not the experts'."""
    cpu, _, _ = _score(metal, fx[name], "off", LONG, RUNNER_SCORE_CHUNKED=1)
    gpu, route, err = _score(metal, fx[name], "auto", LONG, RUNNER_SCORE_CHUNKED=1, RUNNER_METAL_MM=0)
    mv, _, _ = _score(metal, fx[name], "auto", LONG, RUNNER_SCORE_CHUNKED=1, RUNNER_METAL_MM=0, RUNNER_METAL_MOE_MM=0)
    assert route["backend"] == "metal" and route["experts_on_host"] == 0, route
    assert max(v.get("rows_max", 1) for v in route["paths"].values()) > 1, route["paths"]   # batched rows
    assert ("MoE grouped-MMA prefill kernels on" in err) == grouped, err[-600:]
    assert _gap(cpu, gpu) < _bound(name) and _gap(gpu, mv) < _bound(name), (name, _gap(cpu, gpu), _gap(gpu, mv))


def test_iq2_xxs_gated_experts_agree_with_unfused_decode(metal, tmp_path):
    """Use a gated Granite hybrid to exercise the gate and up kernel that Nemotron skips."""
    model = _gen(tmp_path / "gated", HYBRID_TEST_EXPERT_TYPE="iq2_xxs", HYBRID_TEST_WIDE=1, HYBRID_TEST_AMP=".1")
    cpu, _, _ = _score(metal, model, "off", LONG)
    plain, a, _ = _score(metal, model, "auto", LONG, RUNNER_METAL_FUSE=0, RUNNER_SCORE_CHUNKED=0)
    fused, b, _ = _score(metal, model, "auto", LONG, RUNNER_METAL_FUSE=1, RUNNER_SCORE_CHUNKED=0)
    for route in (a, b):
        assert route["backend"] == "metal" and route["experts_on_host"] == 0
        assert route["paths"]["solo"]["rows_max"] == 1
    assert plain == fused
    assert _gap(cpu, fused) < BOUND


def test_the_nvfp4_projections_carry_their_scale_on_the_device(metal, fx):
    """The rewrite gave ssm_in and ssm_out two-level NVFP4 with a per-tensor companion far from 1 (an unscaled device
    run would be off by that factor), the quantization moves the CPU's scores far past the bound, and the device runs
    the file whole, the CPU's within the bound (the companion scales each completed dot before any bias)."""
    probe = subprocess.run([sys.executable, str(ROOT / "scripts/nvfp4-probe.py"), str(fx["nvfp4"])], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout
    sc = [float(line.split("=", 1)[1]) for line in probe.splitlines() if ".scale =" in line]
    assert sc and all(abs(v - 1.0) > 0.5 for v in sc), probe
    base, _, _ = _score(metal, fx["nvfp4-base"], "off")
    cpu, _, _ = _score(metal, fx["nvfp4"], "off")
    gpu, route, err = _score(metal, fx["nvfp4"], "auto")
    assert _gap(base, cpu) > 100 * AMP_BOUND, _gap(base, cpu)
    assert route["backend"] == "metal" and route["gpu_layers"] == route["layers"], (route, err[-600:])
    assert "NVFP4" in route.get("weights", ""), route
    assert _gap(cpu, gpu) < AMP_BOUND, _gap(cpu, gpu)


def test_metal_checks_the_shared_expert_kernel_and_scale(metal, tmp_path):
    """Only the shared expert uses NVFP4. Its kernels must be checked before placement."""
    source = _gen(tmp_path / "shared", "--arch", "nemotron_h_moe", HYBRID_TEST_AMP=".2", HYBRID_TEST_WIDE=1)
    plan = tmp_path / "shared.json"
    plan.write_text(json.dumps({"default": "keep", "rules": [{"match": "_shexp.weight", "type": "nvfp4"}]}))
    quant = tmp_path / "shared-nv.gguf"
    subprocess.run([metal, "-m", source, "--rewrite", quant, "--type-plan", plan],
                   cwd=ROOT, check=True, capture_output=True, timeout=120)
    cpu, _, _ = _score(metal, quant, "off", LONG, RUNNER_SCORE_CHUNKED=1)
    out, route, _ = _score(metal, quant, "auto", LONG, RUNNER_SCORE_CHUNKED=1, RUNNER_METAL_MM=0)
    assert route["backend"] == "metal" and route["experts_on_host"] == 0
    assert _gap(cpu, out) < AMP_BOUND
    fallback, route, err = _score(metal, quant, "auto", LONG, RUNNER_SCORE_CHUNKED=1,
                                  RUNNER_METAL_INIT_INJECT_FAILURE="no-kernel:NVFP4")
    assert route["backend"] == "cpu" and fallback == cpu
    assert "_shexp.weight uses NVFP4" in err


def _train(runner_bin, model, out, *extra):
    rows = out.parent / "rows.jsonl"
    rows.write_text(json.dumps({"prompt": "the runner", "completion": " trains the adapter"}) + "\n")
    p = subprocess.run([str(runner_bin), "-m", str(model), "--train", str(rows), "--train-steps", "2", "--lora-rank",
                        "4", "--train-out", str(out), "-t", "2", *extra], cwd=ROOT, capture_output=True, timeout=600,
                       check=False, env=dict(os.environ, RUNNER_TRAIN_PROF="1"))
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    return out.read_bytes(), err, json.loads(pathlib.Path(str(out) + ".train.json").read_text())


@pytest.mark.parametrize("name", ["iq2_xxs", "iq2_xxs-hetero", "q4_0-latent", "nvfp4"])
def test_train_gpu_runs_every_product_on_the_device(metal, fx, tmp_path, name):
    """--train-gpu on Bolt's types (IQ2_XXS routed and shared experts, its per-layer widths and latent pair, and the
    two-level NVFP4 SSM projections with their scale companion) and Super's (Q4_0 at the latent width): every weight
    tensor's products on the device, forward and transposed (each window counts both), in the CPU trainer's order,
    so the adapter is the CPU training's to the byte."""
    cpu, _, _ = _train(metal, fx[name], tmp_path / "cpu.gguf")
    gpu, err, rec = _train(metal, fx[name], tmp_path / "gpu.gguf", "--train-gpu")
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert counts and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-800:]
    assert "has no Metal training product" not in err, err[-800:]
    assert gpu == cpu
