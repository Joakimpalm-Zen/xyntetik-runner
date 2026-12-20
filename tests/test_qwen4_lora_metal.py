"""Qwen4 (qwen4exp) LoRA serving on Metal's hybrid route: the adapter's deltas on the device.

Each adapted projection's delta (the DeltaNet and full-attention projections training adapts) runs on the device
beside its base product (src/kernels_ink2.metal k_ink2_lora_a / k_ink2_lora_b, lora_apply's chains output for output),
from this instance's own copy of the adapter. The checks, on both scoring routes where it applies:
  * the device's deltas against the host-delta control (TEST-ONLY RUNNER_TEST_QWEN4_HOST_DELTA=1, every delta on the
    host beside the same device products): byte for byte, the route record counting each side;
  * --lora-scale 0 scores the bare base byte for byte, the device still adding the deltas;
  * against the merged weights (runner --merge-lora) on the device and on the CPU, and the adapter served on the CPU:
    within 1e-4, the adapter moving the scores far more;
  * --info adapter's device_kernels "metal" where the route adds the deltas, null under the control and with the
    route off;
  * the device copies: one pair per adapted projection, both buffers freed when either cannot be made (TEST-ONLY
    RUNNER_TEST_INK2_LORA_PAIR_FAIL; the projection then the host's, counted), all freed with the instance; a server's
    two slots (two instances, each its own pairs) switching per-request adapters (a new adapter identity drops the
    old pairs) answer as the host-delta control's server does, token log-probabilities byte for byte.
"""
import concurrent.futures as cf
import json
import os
import pathlib
import re
import subprocess
import sys
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from harness import RunnerServer  # noqa: E402

ENV = {"RUNNER_ALLOW_UNVERIFIED_QWEN4": "1", "RUNNER_QWEN4_METAL": "1"}
HOST = {"RUNNER_TEST_QWEN4_HOST_DELTA": "1"}
ROUTES = {"solo": {"RUNNER_SCORE_CHUNKED": "0"}, "chunked": {"RUNNER_SCORE_CHUNKED": "1"}}
PAIRS = re.compile(r"lora=dev:(\d+),host:(\d+),pairs:(\d+),bytes:(\d+),fail:(\d+)")
ALIVE = "qwen4: adapter device pairs alive after this instance's free: "
OWN = re.compile(r"qwen4: this instance's adapter deltas: dev:(\d+),host:(\d+),fail:(\d+)")
# a query wider than the residual (64 over 32), as the published files' is: the host graph's rows are then xdim apart,
# wider than the projections they feed or take, and the device stages them strided
TOY = {"QWEN4EXP_TEST_EXPERTS": "256", "QWEN4EXP_TEST_USED": "8", "QWEN4EXP_TEST_TOPK": "40",
       "QWEN4EXP_TEST_HEAD_DIM": "16"}
ADAPTED = 19   # the toy's adapted projections (4 layers)


@pytest.fixture(scope="module", autouse=True)
def require_metal(runner_bin):
    out = subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE, check=True, text=True).stdout
    if (json.loads(out).get("gpu") or {}).get("backend") != "metal":
        pytest.skip("no Metal backend on this machine")


@pytest.fixture(scope="module")
def fx(tmp_path_factory, runner_bin):
    d = tmp_path_factory.mktemp("qwen4-lora-metal")
    f = {"model": d / "split.gguf", "adapter": d / "one.gguf", "adapter2": d / "two.gguf", "merged": d / "merged.gguf"}
    subprocess.run([sys.executable, ROOT / "scripts/make-test-qwen4exp.py", str(f["model"])], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL, env={**os.environ, **TOY})
    for name, row, seed in (("adapter", {"prompt": "the run", "completion": "ner trains"}, 19),
                            ("adapter2", {"prompt": "a dog", "completion": " runs far"}, 7)):
        rows = d / f"{name}.jsonl"
        rows.write_text(json.dumps(row) + "\n")
        p = subprocess.run([str(runner_bin), "-m", str(f["model"]), "--train", str(rows), "--train-steps", "3",
                            "--lora-rank", "4", "--lr", "3e-2", "-s", str(seed), "-t", "2", "--gpu", "off",
                            "--train-out", str(f[name])], cwd=ROOT, capture_output=True, timeout=600,
                           env={**os.environ, **ENV})
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    p = subprocess.run([str(runner_bin), "-m", str(f["model"]), "--lora", str(f["adapter"]), "--merge-lora",
                        "--rewrite", str(f["merged"])], cwd=ROOT, capture_output=True, timeout=600,
                       env={**os.environ, **ENV})
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    return f


def _score(runner_bin, model, route, *extra, env=None, gpu=None):
    e = {**os.environ, **ENV, **ROUTES[route], **(env or {})}
    args = [str(runner_bin), "-m", str(model), "-p", "the runner trains", "--score", "8", "-c", "40", "-t", "2"]
    p = subprocess.run(args + (["--gpu", gpu] if gpu else []) + list(map(str, extra)), cwd=ROOT,
                       capture_output=True, timeout=300, env=e)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = next(json.loads(s[len("score: route "):]) for s in err.splitlines() if s.startswith("score: route "))
    return json.loads(p.stdout)["logprobs"], rec, err


def _gap(a, b):
    assert len(a) == len(b) > 0
    return max(abs(x - y) for x, y in zip(a, b))


@pytest.mark.parametrize("route", ROUTES)
def test_metal_adds_the_deltas_on_the_device(runner_bin, fx, route):
    got, rec, _ = _score(runner_bin, fx["model"], route, "--lora", fx["adapter"])
    control, ref, _ = _score(runner_bin, fx["model"], route, "--lora", fx["adapter"], env=HOST)
    assert rec["backend"] == ref["backend"] == "metal" and "metal-projections" in rec["backend_detail"], rec
    dev, host, pairs, nbytes, nfail = map(int, PAIRS.search(rec["backend_detail"]).groups())
    forwards = sum(v["forwards"] for v in rec["paths"].values())
    assert set(rec["paths"]) == ({"solo"} if route == "solo" else {"keep"})
    assert dev == ADAPTED * forwards > 0 and host == 0 and pairs == ADAPTED and nfail == 0, rec
    # Rank 4, three DeltaNet blocks (QKV, Z, beta, alpha, output), one
    # attention block (fused Q/gate, K/V and output with a wider query).
    assert nbytes == 4 * 4 * (3 * (96 + 64 + 36 + 36 + 64) + 160 + 64 + 64 + 96)
    cdev, chost, cpairs = map(int, PAIRS.search(ref["backend_detail"]).groups()[:3])
    assert cdev == 0 and chost == dev and cpairs == 0, ref["backend_detail"]
    assert got == control
    bare, _, _ = _score(runner_bin, fx["model"], route)
    zero, zrec, _ = _score(runner_bin, fx["model"], route, "--lora", fx["adapter"], "--lora-scale", "0")
    assert zero == bare and int(PAIRS.search(zrec["backend_detail"])[1]) == dev
    assert _gap(got, bare) > 1e-2


def test_against_the_merged_weights_and_the_cpu(runner_bin, fx):
    got, _, _ = _score(runner_bin, fx["model"], "solo", "--lora", fx["adapter"])
    merged_dev, _, _ = _score(runner_bin, fx["merged"], "solo")
    merged_cpu, _, _ = _score(runner_bin, fx["merged"], "solo", gpu="off")
    cpu, crec, _ = _score(runner_bin, fx["model"], "solo", "--lora", fx["adapter"], gpu="off")
    assert crec["backend"] == "cpu"
    for ref in (merged_dev, merged_cpu, cpu):
        assert _gap(got, ref) < 1e-4


@pytest.mark.parametrize("env, want", [({}, "metal"), (HOST, None), ({"RUNNER_QWEN4_METAL": "0"}, None)])
def test_info_adapter_names_the_device_only_where_the_deltas_run_there(runner_bin, fx, env, want):
    p = subprocess.run([str(runner_bin), "-m", str(fx["model"]), "--lora", str(fx["adapter"]), "--info", "adapter"],
                       cwd=ROOT, capture_output=True, timeout=300, env={**os.environ, **ENV, **env})
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    assert json.loads(p.stdout)["adapter_serving"]["device_kernels"] == want


@pytest.mark.parametrize("fail", [None, "a", "b", "table"])
def test_the_pairs_are_owned_and_freed(runner_bin, fx, fail):
    env = {"RUNNER_TEST_QWEN4_LORA_LIVE": "1", **({"RUNNER_TEST_INK2_LORA_PAIR_FAIL": fail} if fail else {})}
    if fail == "table":
        env["RUNNER_TEST_QWEN4_LORA_TABLE_FAIL"] = "1"
    got, rec, err = _score(runner_bin, fx["model"], "solo", "--lora", fx["adapter"], env=env)
    dev, host, pairs, nbytes, nfail = map(int, PAIRS.search(rec["backend_detail"]).groups())
    assert [ln for ln in err.splitlines() if ln.startswith(ALIVE)][-1] == ALIVE + "0", err[-800:]
    control, _, _ = _score(runner_bin, fx["model"], "solo", "--lora", fx["adapter"], env=HOST)
    assert got == control
    if fail:
        assert dev == 0 and host > 0 and pairs == 0 and nbytes == 0 and nfail == (1 if fail == "table" else ADAPTED), rec
    else:
        assert dev > 0 and host == 0 and pairs == ADAPTED and nbytes > 0 and nfail == 0, rec


def _complete(srv, model):
    body = {"prompt": "the runner", "max_tokens": 6, "temperature": 0, "logprobs": 1}
    if model:
        body["model"] = model
    req = urllib.request.Request(srv.base_url + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        ch = json.load(r)["choices"][0]
    return ch["text"], ch["logprobs"]["token_logprobs"]


def _served(runner_bin, fx, env, log):
    args = ["-t", "2", "--adapter", f"one={fx['adapter']}", "--adapter", f"two={fx['adapter2']}"]
    env = {**os.environ, **ENV, "RUNNER_TEST_QWEN4_LORA_LIVE": "1", **env}
    with RunnerServer(str(runner_bin), str(fx["model"]), ctx=40, parallel=2, extra_args=args, env=env,
                      log_path=str(log)) as srv:
        order = ["split.gguf:one", "split.gguf:two", "split.gguf:one", None, "split.gguf:two"]
        serial = [_complete(srv, mdl) for mdl in order]
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            both = list(ex.map(lambda mdl: _complete(srv, mdl), ["split.gguf:one", "split.gguf:two"] * 2))
    lines = pathlib.Path(log).read_text(errors="replace").splitlines()
    return (serial, both), [tuple(map(int, OWN.search(ln).groups())) for ln in lines if OWN.search(ln)], \
        [ln for ln in lines if ln.startswith(ALIVE)]


def test_two_slots_switch_adapters_as_the_host_does(runner_bin, fx, tmp_path):
    """Two slots, each an instance with its own pairs, per-request adapters switched back and forth (each switch a
    new adapter identity, dropping that slot's pairs), sequential and concurrent: the host-delta control's answers."""
    dev, own, alive = _served(runner_bin, fx, {}, tmp_path / "dev.log")
    host, hown, _ = _served(runner_bin, fx, HOST, tmp_path / "host.log")
    assert dev == host
    serial, both = dev
    assert serial[0] == serial[2] and serial[1] == serial[4] and serial[0] != serial[1] != serial[3]
    assert both[0] == both[2] == serial[0] and both[1] == both[3] == serial[1]
    assert len(own) == len(hown) == 2 and all(d > 0 and h == 0 for d, h, _ in own), own
    assert all(d == 0 and h > 0 for d, h, _ in hown), hown
    assert alive and alive[-1] == ALIVE + "0", alive


def test_training_receipt_requires_both_reloads_to_apply_every_pair_on_metal(runner_bin, tmp_path):
    model = tmp_path / "sparse.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-qwen4exp.py", model], check=True,
                   env={**os.environ, **TOY, "QWEN4EXP_TEST_FUSED": "1", "QWEN4EXP_TEST_TOPK": "8"})
    cmd = [sys.executable, ROOT / "scripts/metal-train-smoke.py", "--runner", runner_bin,
           "--model", model, "--corpus-tokens"]
    for flags in ({}, HOST):
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=600,
                           env={**os.environ, **ENV, **flags, "RUNNER_SCORE_CHUNKED": "0"})
        if flags:
            assert p.returncode and b"Qwen4 adapter" in p.stderr, p.stderr[-500:]
            continue
        assert p.returncode == 0, p.stderr[-500:]
        report = json.loads(p.stdout)
        assert report["adapter_device_calls"] == 7 * ADAPTED
        assert report["adapter_device_pairs"] == ADAPTED
        assert report["adapter_host_calls"] == 0
        assert report["adapter_device_bytes"] == 8 * 4 * (3 * 296 + 384)
