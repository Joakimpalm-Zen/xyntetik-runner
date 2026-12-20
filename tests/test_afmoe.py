"""afmoe (Arcee Trinity) on the Apple GPU and in LoRA training, in the published file's shape.

scripts/make-test-afmoe.py writes the shape checked against the publisher's modeling_afmoe.py: muP embeddings, per-head
QK norms, rope on the sliding layers only (the globals NoPE), the elementwise attention gate, four sandwich norms, a
dense lead, then 128 experts top 8 under a sigmoid router with a selection-only bias, renormalised and scaled weights
and an ungated shared expert. Its F32 form and a Q8_0 rewrite with the router kept F32 (the published file's types).

The comparisons hold one routing: the CPU's single-row run records its expert choices (RUNNER_MOE_TRACE) and every
other run replays them (RUNNER_MOE_REPLAY), so a near-tie among 128 sigmoid scores, which the CPU's own single-row and
chunked routes break differently, cannot stand in for a defect. Under it the device answers to twice the CPU's own
single-row/chunked spread (at least 1e-4): the post-norms rescale small branch outputs to unit size and so amplify
rounding on either backend alike. Checked: every layer and expert on the device, the matvec prefill route, the tiled
route by the top-20 criteria, the decode fusion on and off byte for byte, an adapter served on the device, and
--train-gpu training the CPU's adapter to the byte with every weight product on the device.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _metal_score import score_pair  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT = "the quick brown fox jumps over the lazy dog and the router picks eight experts every token " * 2


def _backend(runner_bin):
    out = subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE, check=True, text=True).stdout
    return (json.loads(out).get("gpu") or {}).get("backend")


@pytest.fixture(scope="module")
def fx(tmp_path_factory, runner_bin):
    d = tmp_path_factory.mktemp("afmoe")
    f = {"f32": d / "f32.gguf", "q8_0": d / "q8_0.gguf"}
    subprocess.run([sys.executable, ROOT / "scripts/make-test-afmoe.py", str(f["f32"])], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)
    plan = d / "plan.json"
    plan.write_text(json.dumps({"default": "q8_0", "rules": [{"match": "ffn_gate_inp", "type": "keep"}]}))
    subprocess.run([str(runner_bin), "-m", str(f["f32"]), "--rewrite", str(f["q8_0"]), "--type-plan", str(plan)],
                   check=True, cwd=ROOT, capture_output=True, timeout=600)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(f["q8_0"]), str(d / "lora")], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL)
    f["adapter"] = d / "lora.full.gguf"
    f["rows"] = d / "rows.jsonl"
    f["rows"].write_text('{"prompt": "hello world", "completion": ", again and again"}\n'
                         '{"prompt": "the router", "completion": " picks eight"}\n')
    f["dir"] = d
    return f


def _score(runner_bin, model, *extra, gpu, chunked="0", env=None):
    p = subprocess.run([str(runner_bin), "-m", str(model), "-p", TEXT, "--score", "20", "-t", "2", "-c", "512",
                        "-b", "64", "--gpu", gpu, *map(str, extra)], cwd=ROOT, capture_output=True, timeout=600,
                       env={**os.environ, "RUNNER_SCORE_CHUNKED": chunked, **(env or {})})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-600:]
    route = next(json.loads(ln[len("score: route "):]) for ln in err.splitlines() if ln.startswith("score: route "))
    if chunked == "1":
        assert route["paths"]["keep"]["rows_max"] > 1, route
    else:
        assert set(route["paths"]) == {"solo"}, route
    if gpu != "off":
        assert route["backend"] == "metal" and not route["fallback"], route
        assert route["gpu_layers"] == route["layers"] > 0 and not route["experts_on_host"], route
    return json.loads(p.stdout), route, err


def _gap(a, b):
    assert len(a) == len(b) > 0
    return max(abs(x - y) for x, y in zip(a, b))


def _reference(runner_bin, fx, quant, *extra):
    """The CPU's single-row scores and its routing trace, then the CPU's chunked scores under that routing."""
    trace = fx["dir"] / f"trace-{quant}-{len(extra)}.jsonl"
    if trace.exists():
        trace.unlink()
    ref, _, _ = _score(runner_bin, fx[quant], *extra, gpu="off", env={"RUNNER_MOE_TRACE": str(trace)})
    pin = {"RUNNER_MOE_REPLAY": str(trace)}
    chunk, _, _ = _score(runner_bin, fx[quant], *extra, gpu="off", chunked="1", env=pin)
    spread = _gap(ref["logprobs"], chunk["logprobs"])
    assert spread < 1e-3, spread   # the fixture's own sensitivity stays small
    return ref, pin, max(1e-4, 2 * spread)


def _routes(path):
    out = {}
    for ln in pathlib.Path(path).read_text().splitlines():
        r = json.loads(ln)
        out[(r["pos"], r["layer"])] = sorted(r["experts"])
    return out


def test_training_is_admitted(runner_bin, fx):
    p = subprocess.run([str(runner_bin), "-m", str(fx["f32"]), "--info", "adapter"], cwd=ROOT, capture_output=True,
                       timeout=120)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    assert json.loads(p.stdout)["training"] == {"supported": True, "reason": None, "host": "cpu"}


@pytest.mark.parametrize("quant", ["f32", "q8_0"])
def test_metal_matches_the_cpu_under_one_routing(runner_bin, fx, quant):
    if _backend(runner_bin) != "metal":
        pytest.skip("Metal only")
    ref, pin, bound = _reference(runner_bin, fx, quant)
    # unpinned, the device chooses the CPU's experts but at a rare near-tie (the selection bias, the sigmoid scores)
    own = fx["dir"] / f"metal-{quant}.jsonl"
    if own.exists():
        own.unlink()
    _score(runner_bin, fx[quant], gpu="99", env={"RUNNER_MOE_TRACE": str(own)})
    cpu_routes, dev_routes = _routes(pin["RUNNER_MOE_REPLAY"]), _routes(own)
    assert cpu_routes.keys() == dev_routes.keys() and cpu_routes
    flips = sum(cpu_routes[k] != dev_routes[k] for k in cpu_routes)
    assert flips <= len(cpu_routes) // 100, (flips, len(cpu_routes))
    solo, route, _ = _score(runner_bin, fx[quant], gpu="99", env=pin)
    assert route["moe_layers"] == route["layers"] - 2, route
    assert _gap(ref["logprobs"], solo["logprobs"]) < bound
    unfused, _, _ = _score(runner_bin, fx[quant], gpu="99", env={**pin, "RUNNER_METAL_FUSE": "0"})
    assert unfused["logprobs"] == solo["logprobs"]
    matvec, _, _ = _score(runner_bin, fx[quant], gpu="99", chunked="1", env={**pin, "RUNNER_METAL_MM": "0"})
    assert _gap(ref["logprobs"], matvec["logprobs"]) < bound
    tiled, _, _ = _score(runner_bin, fx[quant], gpu="99", chunked="1", env={**pin, "RUNNER_METAL_MOE_MM": "1"})
    rows = [score_pair(dict(a), dict(b)) for a, b in zip(tiled["top"], ref["top"])]
    kld = sum(r[0] for r in rows) / len(rows)
    agreement = sum(r[2] for r in rows) / len(rows)
    assert agreement >= 0.97 and kld <= 0.05, (agreement, kld)


def test_an_adapter_serves_on_the_device(runner_bin, fx):
    if _backend(runner_bin) != "metal":
        pytest.skip("Metal only")
    base, _ = _reference(runner_bin, fx, "q8_0")[:2]
    ref, pin, bound = _reference(runner_bin, fx, "q8_0", "--lora", fx["adapter"])
    assert _gap(base["logprobs"], ref["logprobs"]) > 1e-2
    dev, route, err = _score(runner_bin, fx["q8_0"], "--lora", fx["adapter"], gpu="99", env=pin)
    assert route["backend"] == "metal" and "gpu: adapter on device" in err, err[-600:]
    assert _gap(ref["logprobs"], dev["logprobs"]) < bound


@pytest.mark.parametrize("quant", ["f32", "q8_0"])
def test_train_gpu_trains_the_cpu_adapter(runner_bin, fx, tmp_path, quant):
    if _backend(runner_bin) != "metal":
        pytest.skip("Metal only")

    def train(out, *extra):
        p = subprocess.run([str(runner_bin), "-m", str(fx[quant]), "--train", str(fx["rows"]), "--train-steps", "3",
                            "--lora-rank", "4", "--lr", "3e-2", "-t", "2", "--gpu", "off", "--train-out", str(out),
                            *extra], cwd=ROOT, capture_output=True, timeout=900,
                            env=dict(os.environ, RUNNER_TRAIN_PROF="1"))
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
        err = p.stderr.decode(errors="replace")
        counts = re.findall(r"device: mm [0-9.]+s/([0-9]+) .*?mvt [0-9.]+s/([0-9]+)", err)
        losses = [json.loads(line)["loss"] for line in p.stdout.splitlines() if line]
        assert len(losses) == 3
        if "--train-gpu" in extra:
            assert len(counts) == 3 and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-800:]
        else:
            assert not counts
        return (out.read_bytes(), losses), json.loads(pathlib.Path(f"{out}.train.json").read_text())
    cpu, _ = train(tmp_path / "cpu.gguf")
    gpu, rec = train(tmp_path / "gpu.gguf", "--train-gpu")
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    assert gpu == cpu
