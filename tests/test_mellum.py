"""Mellum 2.1 expert formats on Metal.

Exercise alternate Q5_0 and Q8_0 output banks with Q4_K gate and up
weights, plus Q5_1 output banks with Q5_K gate and up weights. Check
placement, scoring, LoRA serving and training, including checkpoint
resume. The independent float64 reference is in test_mellum_autograd.
The real checkpoint comparisons are in docs/model-support.md.
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest

from _metal_score import score_pair

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT = "the quick brown fox jumps over the lazy dog and then the dog sleeps under the old oak tree"

PLANS = {
    "q4km": ("mixed", {"default": "keep", "rules": [
        {"match": "ffn_down_exps", "type": "keep"}, {"match": "_exps.weight", "type": "q4_k"},
        {"match": "attn_v.weight", "type": "q6_k"}, {"match": "blk.", "type": "q4_k"}]}),
    "q5ks": ("", {"default": "keep", "rules": [
        {"match": "ffn_down_exps", "type": "q5_1"}, {"match": "_exps.weight", "type": "q5_k"},
        {"match": "ffn_gate_inp", "type": "keep"}, {"match": "_norm", "type": "keep"},
        {"match": "blk.", "type": "q5_k"}]}),
    "sel": ("", {"default": "keep", "rules": [
        {"match": "ffn_down_exps", "type": "q5_1"}, {"match": "_exps.weight", "type": "q5_k"},
        {"match": "ffn_gate_inp", "type": "keep"}, {"match": "_norm", "type": "keep"},
        {"match": "blk.", "type": "q8_0"}]}),
    "q51": ("", {"default": "keep", "rules": [{"match": "_exps.weight", "type": "q5_1"}]}),
}
# the expert types each file must carry, so a plan that stops matching fails here rather than testing F32
EXPERT_TYPES = {"f32": {0}, "mixed": {0, 6, 8}, "q5_0": {6}, "q4km": {6, 8, 12}, "q5ks": {7, 13}, "sel": {7, 13},
                "q51": {7}}


@pytest.fixture(scope="module")
def runner_bin():
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    if not exe.exists():
        pytest.skip("runner binary not built")
    caps = json.loads(subprocess.run([str(exe), "--caps"], capture_output=True, text=True).stdout)
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("no Metal backend on this machine")
    return exe


@pytest.fixture(scope="module")
def mixes(runner_bin, tmp_path_factory):
    d = tmp_path_factory.mktemp("mellum")
    subprocess.run([sys.executable, ROOT / "scripts/make-test-mellum.py", str(d / "m")], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)
    out = {"f32": d / "m.gguf", "mixed": d / "m-mixed.gguf", "q5_0": d / "m-q5_0.gguf"}
    for name, (src, plan) in PLANS.items():
        (d / f"{name}.json").write_text(json.dumps(plan))
        base = d / (f"m-{src}.gguf" if src else "m.gguf")
        p = subprocess.run([str(runner_bin), "-m", str(base), "--quantize", str(d / f"m-{name}.gguf"),
                            "--type-plan", str(d / f"{name}.json")], capture_output=True, cwd=ROOT, timeout=120)
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-400:]
        out[name] = d / f"m-{name}.gguf"
    return out


def _expert_types(path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from gguf_fixture import read_header_typed
    with open(path, "rb") as f:
        _, tensors, _ = read_header_typed(f)
    return {t[2] for t in tensors if "_exps." in t[0]}


def _score(runner_bin, model, out, gpu, *extra, **env):
    p = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", gpu, "-t", "2", "-c", "256", *map(str, extra),
                        "--score", "-p", TEXT, "--score-out", str(out)], cwd=ROOT, capture_output=True, timeout=120,
                       env={**os.environ, **env})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = next((json.loads(l[len("score: route "):]) for l in err.splitlines() if l.startswith("score: route ")), None)
    return json.loads(pathlib.Path(out).read_text())["logprobs"], rec, err


def _gap(a, b):
    assert len(a) == len(b) > 16
    return max(abs(x - y) for x, y in zip(a, b))


def _check_grouped(runner, model, *extra):
    # Hold dense tiling off to compare the two expert kernels. With an
    # f16 cache even two CPU paths on this fixture can differ by 3e-4
    # in a single log probability. Keep the solo per-token bound, check
    # the mean over the batch and use the same distribution checks as
    # test-moe-mm-ab for both grouped and fully tiled scoring.
    def score(gpu, grouped, tiled):
        env = dict(os.environ, RUNNER_SCORE_CHUNKED="1", RUNNER_METAL_MOE_MM=str(grouped),
                   RUNNER_METAL_MM=str(tiled))
        p = subprocess.run([runner, "-m", model, "--gpu", gpu, "-c", "512", "-b", "64", "-t", "2",
                            *extra, "--score", "20", "-p", TEXT], env=env, capture_output=True,
                           cwd=ROOT, timeout=120, check=True)
        err = p.stderr.decode(errors="replace")
        route = next(json.loads(l[len("score: route "):]) for l in err.splitlines()
                     if l.startswith("score: route "))
        assert route["paths"]["keep"]["rows_max"] > 1 and not route["fallback"]
        assert route["backend"] == ("cpu" if gpu == "off" else "metal")
        if gpu != "off":
            assert route["gpu_layers"] == route["layers"] == 4 and not route["experts_on_host"]
            assert ("MoE grouped-MMA prefill kernels on" in err) == bool(grouped)
            if extra:
                assert "adapter on device" in err
        doc = json.loads(p.stdout)
        assert len(doc["top"]) == len(doc["logprobs"]) == len(doc["tokens"]) - 1
        return doc

    cpu = score("off", 0, 0)
    mv, mm, tiled = score("99", 0, 0), score("99", 1, 0), score("99", 1, 1)
    assert cpu["tokens"] == mv["tokens"] == mm["tokens"] == tiled["tokens"]
    for arm in (mv, mm):
        assert _gap(cpu["logprobs"], arm["logprobs"]) < 2e-3
    diffs = [abs(a - b) for a, b in zip(mm["logprobs"], mv["logprobs"])]
    assert max(diffs) < 2e-3 and sum(diffs) / len(diffs) < 1e-4
    for actual, ref in ((mm, mv), (tiled, cpu)):
        rows = [score_pair(dict(a), dict(b)) for a, b in zip(actual["top"], ref["top"])]
        assert sum(r[2] for r in rows) >= .97 * len(rows)
        assert sum(r[0] for r in rows) / len(rows) <= .05


def _check_q5_routing(runner, model, directory, cpu, dev):
    # At (44, 2) the CPU picks 3 over 1 by 1.67e-5. Scalar Metal
    # picks 1 over 3 by 7.78e-5. Each changes the other's score by
    # about 0.036 when forced to take the other path. Bound the router
    # disagreement itself, then enforce the original score bound on
    # both choices, each against an independent unforced run.
    def routes(side):
        records = [json.loads(line) for line in (directory / side).read_text().splitlines()]
        assert len(records) == 4 * len(cpu)
        return {(r["pos"], r["layer"]): r for r in records}

    c, d = routes("cpu.jsonl"), routes("metal.jsonl")
    assert len(c) == 4 * len(cpu) and c.keys() == d.keys()
    changed = [k for k in c if set(c[k]["experts"]) != set(d[k]["experts"])]
    if not changed:
        assert _gap(cpu, dev) < 2e-3, _gap(cpu, dev)
        return
    assert changed == [(44, 2)], changed
    key = changed[0]
    kept, picked = set(c[key]["experts"]), set(d[key]["experts"])
    assert kept & picked == {2} and kept ^ picked == {1, 3}, (kept, picked)
    logits = d[key]["logits"]
    assert abs(logits[1] - logits[3]) < 1e-3, logits
    differences = directory / "differences.jsonl"
    on_cpu, _, _ = _score(runner, model, directory / "cpu-replay.json", "off",
                          RUNNER_MOE_REPLAY=str(directory / "metal.jsonl"),
                          RUNNER_REPLAY_DIFFS=str(differences))
    diff, = [json.loads(line) for line in differences.read_text().splitlines()]
    assert (diff["pos"], diff["layer"]) == key
    assert abs(diff["own_logprob"]["1"] - diff["own_logprob"]["3"]) < 1e-3, diff
    on_dev, route, err = _score(runner, model, directory / "metal-replay.json", "99",
                                RUNNER_MOE_REPLAY=str(directory / "cpu.jsonl"))
    assert route["backend"] == "metal" and not route["fallback"], err[-800:]
    assert route["gpu_layers"] == 4 and not route["experts_on_host"], route
    assert _gap(cpu, on_dev) < 2e-3, _gap(cpu, on_dev)
    assert _gap(on_cpu, dev) < 2e-3, _gap(on_cpu, dev)


@pytest.mark.parametrize("mix", ["f32", "mixed", "q5_0", "q4km", "q5ks", "sel", "q51"])
def test_every_published_expert_mix_runs_on_the_device(runner_bin, mixes, tmp_path, mix):
    assert _expert_types(mixes[mix]) == EXPERT_TYPES[mix], _expert_types(mixes[mix])
    def trace(name):
        return {"RUNNER_MOE_TRACE": str(tmp_path / name)} if mix == "q5_0" else {}

    cpu, _, _ = _score(runner_bin, mixes[mix], tmp_path / "c.json", "off", **trace("cpu.jsonl"))
    dev, rec, err = _score(runner_bin, mixes[mix], tmp_path / "d.json", "99", **trace("metal.jsonl"))
    assert rec["backend"] == "metal" and rec["gpu_layers"] == rec["layers"] and not rec["fallback"], rec
    assert rec["paths"]["solo"]["rows_max"] == 1 and not rec["experts_on_host"]
    assert "has no Metal" not in err, err[-800:]
    if mix == "q5_0":
        _check_q5_routing(runner_bin, mixes[mix], tmp_path, cpu, dev)
    else:
        assert _gap(cpu, dev) < 2e-3, _gap(cpu, dev)
    _check_grouped(runner_bin, mixes[mix])


@pytest.mark.parametrize("mix", ["q4km", "q5ks"])
def test_an_attention_adapter_serves_on_the_device_beside_the_q5_experts(runner_bin, mixes, tmp_path, mix):
    """The adapter's deltas on the device (beside the Q5_0 / Q5_1 down banks' products) score as the CPU's, and
    move the scores."""
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(mixes[mix]), str(tmp_path / "ad")],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    adapter = tmp_path / "ad.adapter.gguf"
    base, _, _ = _score(runner_bin, mixes[mix], tmp_path / "b.json", "off")
    cpu, _, _ = _score(runner_bin, mixes[mix], tmp_path / "c.json", "off", "--lora", adapter)
    dev, rec, err = _score(runner_bin, mixes[mix], tmp_path / "d.json", "99", "--lora", adapter)
    assert rec["backend"] == "metal" and not rec["fallback"] and "adapter on device" in err, err[-800:]
    assert _gap(cpu, dev) < 2e-3 and _gap(base, cpu) > 1e-3, (_gap(cpu, dev), _gap(base, cpu))
    _check_grouped(runner_bin, mixes[mix], "--lora", adapter)


CORPUS = "the runner trains the adapter and the adapter learns the corpus. " * 4


def _train(runner_bin, model, out, *extra):
    corpus = pathlib.Path(out).parent / "corpus.txt"
    corpus.write_text(CORPUS)
    p = subprocess.run([str(runner_bin), "train", str(corpus), "-m", str(model), "--steps", "4", "--save-every", "2",
                        "--lr", "3e-3", "-s", "19", "-t", "2", "--train-ctx", "16", "--out", str(out), *map(str, extra)],
                       cwd=ROOT, capture_output=True, timeout=300, env={**os.environ, "RUNNER_TRAIN_PROF": "1"})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = json.loads(pathlib.Path(str(out) + ".train.json").read_text())
    return pathlib.Path(out).read_bytes(), [json.loads(l)["loss"] for l in p.stdout.splitlines() if l], err, rec


@pytest.mark.parametrize("mix", ["mixed", "q5_0", "q4km", "q5ks", "sel", "q51"])
def test_device_training_takes_every_q5_expert_product_in_cpu_order(runner_bin, mixes, tmp_path, mix):
    import re
    cpu, lc, _, _ = _train(runner_bin, mixes[mix], tmp_path / "cpu.gguf")
    dev, ld, err, rec = _train(runner_bin, mixes[mix], tmp_path / "dev.gguf", "--train-gpu")
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert counts and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-800:]
    assert len(ld) == 4 and ld == lc and dev == cpu
    resumed, tail, _, _ = _train(runner_bin, mixes[mix], tmp_path / "r.gguf", "--train-gpu", "--resume",
                                 str(tmp_path / "dev.gguf") + ".step-00002")
    assert tail == ld[2:] and resumed == dev
