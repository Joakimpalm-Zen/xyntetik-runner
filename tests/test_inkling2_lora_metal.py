"""Inkling 2 Mini (inkling2_loop) LoRA serving on Metal's fast route: the adapter's deltas on the device.

Each adapted projection's delta (attention q, k, v, output) runs on the device beside its base product
(src/kernels_ink2.metal k_ink2_lora_a / k_ink2_lora_b, ink2_lora_apply's chains output for output), its A and B
placed once. The checks, on both scoring routes:
  * --lora-scale 0 scores the bare base byte for byte;
  * the device's deltas against the host-delta control (TEST-ONLY RUNNER_TEST_INK2_HOST_DELTA=1, every delta on the
    host beside the same device base products): byte for byte, the route record counting each side's deltas;
  * against the merged weights (runner --merge-lora) on the device and on the CPU, and the adapter served on the
    CPU: within 1e-4 (measured under 6e-6), the adapter moving the scores far more;
  * --info adapter's device_kernels "metal" where the fast Metal route adds the deltas, null where they run on the
    host (the control, the reference route, the Metal route turned off);
  * the device copies: each instance's own A/B pairs (never the shared handle's tensor table), both freed when either
    cannot be made (that projection then the host's, counted), all freed with the instance; a server's two slots
    sharing one device copy, switching per-request adapters (a new adapter identity drops the old pairs), answer as
    the host-delta control's server does, token log-probabilities byte for byte.
"""
import concurrent.futures as cf
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
import test_inkling2_hardening as h  # noqa: E402
import urllib.request  # noqa: E402

sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from harness import RunnerServer  # noqa: E402

TEXT = "the quick brown fox jumps over the lazy dog and keeps on running"
ROUTES = {"solo": {"RUNNER_SCORE_CHUNKED": "0"}, "chunked": {"RUNNER_SCORE_CHUNKED": "1"}}
LORA = re.compile(r"lora=dev:(\d+),host:(\d+)")


@pytest.fixture(scope="module")
def runner_bin():
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    if not exe.exists():
        pytest.skip("runner binary not built")
    caps = json.loads(subprocess.run([str(exe), "--caps"], capture_output=True, text=True, timeout=60).stdout)
    gpu = caps.get("gpu") or {}
    if gpu.get("backend") not in ("metal", "cuda") or not gpu.get("available", True):
        pytest.skip("no Metal or CUDA backend on this machine")
    return exe, gpu["backend"]


@pytest.fixture(scope="module")
def fx(runner_bin, tmp_path_factory):
    exe, _ = runner_bin
    d = tmp_path_factory.mktemp("ink2_lora_dev")
    model = d / "tiny.gguf"
    h._write(model, h._kvs(), h._tensors())
    corpus = d / "data.txt"
    corpus.write_text("the quick brown fox jumps over the lazy dog and keeps on running.\n" * 4)
    adapter = d / "ad.gguf"
    p = subprocess.run([str(exe), "-m", str(model), "--train", str(corpus), "--train-steps", "4",
                        "--lora-rank", "4", "--lr", "3e-3", "-s", "7", "--gpu", "off", "-t", "2",
                        "--train-out", str(adapter)], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-800:]
    adapter2 = d / "ad2.gguf"   # a second adapter (another seed): the per-request switch
    p = subprocess.run([str(exe), "-m", str(model), "--train", str(corpus), "--train-steps", "4",
                        "--lora-rank", "4", "--lr", "3e-3", "-s", "13", "--gpu", "off", "-t", "2",
                        "--train-out", str(adapter2)], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-800:]
    merged = d / "merged.gguf"
    p = subprocess.run([str(exe), "-m", str(model), "--lora", str(adapter), "--merge-lora", str(merged)],
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-800:]
    return {"model": model, "adapter": adapter, "adapter2": adapter2, "merged": merged}


def _score(exe, model, out, gpu, route, *extra, env=None):
    p = subprocess.run([str(exe), "-m", str(model), "--gpu", gpu, "-t", "2", "-c", "256", *map(str, extra),
                        "--score", "-p", TEXT, "--score-out", str(out)], capture_output=True, text=True, timeout=300,
                       env={**os.environ, **ROUTES[route], **(env or {})})
    assert p.returncode == 0, p.stderr[-800:]
    rec = next((json.loads(l[len("score: route "):]) for l in p.stderr.splitlines() if l.startswith("score: route ")),
               None)
    return json.loads(pathlib.Path(out).read_text())["logprobs"], rec, p.stderr


def _gap(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("route", ["solo", "chunked"])
def test_metal_adds_the_deltas_on_the_device(runner_bin, fx, tmp_path, route):
    exe, backend = runner_bin
    base, rec, _ = _score(exe, fx["model"], tmp_path / "b.json", "auto", route)
    assert rec["backend"] == backend, rec
    zero, _, _ = _score(exe, fx["model"], tmp_path / "z.json", "auto", route, "--lora", fx["adapter"],
                        "--lora-scale", "0")
    assert zero == base
    raw_dev, raw_host = tmp_path / "device.f32", tmp_path / "host.f32"
    dev, rec, err = _score(exe, fx["model"], tmp_path / "d.json", "auto", route, "--lora", fx["adapter"],
                           env={"RUNNER_INKLING2_ROWS": str(raw_dev)})
    m = LORA.search(rec["backend_detail"])
    assert rec["backend"] == backend and m and int(m.group(1)) > 0 and int(m.group(2)) == 0, rec
    count = int(m.group(1))
    if route == "solo":
        assert set(rec["paths"]) == {"solo"}
    else:
        assert rec["paths"]["keep"]["rows_max"] > 1
    host, rec, _ = _score(exe, fx["model"], tmp_path / "h.json", "auto", route, "--lora", fx["adapter"],
                          env={"RUNNER_TEST_INK2_HOST_DELTA": "1", "RUNNER_INKLING2_ROWS": str(raw_host)})
    m = LORA.search(rec["backend_detail"])
    assert rec["backend"] == backend and m and int(m.group(1)) == 0 and int(m.group(2)) > 0, rec
    assert count == int(m.group(2))
    assert raw_dev.stat().st_size > 0 and raw_dev.read_bytes() == raw_host.read_bytes()
    assert dev == host, _gap(dev, host)
    merged_dev, _, _ = _score(exe, fx["merged"], tmp_path / "md.json", "auto", route)
    merged_cpu, _, _ = _score(exe, fx["merged"], tmp_path / "mc.json", "off", route)
    cpu, _, _ = _score(exe, fx["model"], tmp_path / "c.json", "off", route, "--lora", fx["adapter"])
    assert _gap(dev, merged_dev) < 1e-4 and _gap(dev, merged_cpu) < 1e-4 and _gap(dev, cpu) < 1e-4, \
        (_gap(dev, merged_dev), _gap(dev, merged_cpu), _gap(dev, cpu))
    assert _gap(dev, base) > 1e-2, _gap(dev, base)


@pytest.mark.parametrize("kind", ["default", "host_delta", "reference", "off_env"])
def test_info_adapter_names_the_device_only_where_the_deltas_run_there(runner_bin, fx, kind):
    exe, backend = runner_bin
    off_key = "RUNNER_INKLING2_METAL" if backend == "metal" else "RUNNER_INKLING2_CUDA"
    env, want = {
        "default": ({}, backend),
        "host_delta": ({"RUNNER_TEST_INK2_HOST_DELTA": "1"}, None),
        "reference": ({"RUNNER_INKLING2_ROUTE": "reference"}, None),
        "off_env": ({off_key: "0"}, None),
    }[kind]
    p = subprocess.run([str(exe), "-m", str(fx["model"]), "--info", "adapter"], capture_output=True,
                       text=True, timeout=120, env={**os.environ, **env})
    assert p.returncode == 0, p.stderr[-600:]
    info = json.loads(p.stdout)["adapter_serving"]
    assert info["supported"] and info["device_kernels"] == want, (env, info)


PAIRS = re.compile(r"lora=dev:(\d+),host:(\d+),pairs:(\d+),bytes:(\d+),fail:(\d+)")
ALIVE = "inkling2_loop: adapter device pairs alive after this instance's free: "


@pytest.mark.parametrize("fail", [None, "a", "b"])
def test_the_pairs_are_owned_and_freed(runner_bin, fx, tmp_path, fail):
    """Normal: one pair per adapted projection, their bytes counted, all freed with the instance. A pair whose A or B
    cannot be made (TEST-ONLY): neither kept, that projection's deltas the host's (counted), the scores the host-delta
    control's byte for byte, nothing left alive."""
    exe, _ = runner_bin
    env = {"RUNNER_TEST_INK2_LORA_LIVE": "1", **({"RUNNER_TEST_INK2_LORA_PAIR_FAIL": fail} if fail else {})}
    got, rec, err = _score(exe, fx["model"], tmp_path / "g.json", "auto", "solo", "--lora", fx["adapter"],
                           env=env)
    dev, host, pairs, nbytes, nfail = map(int, PAIRS.search(rec["backend_detail"]).groups())
    assert err.splitlines()[-1].startswith(ALIVE) or ALIVE in err, err[-800:]
    assert [l for l in err.splitlines() if l.startswith(ALIVE)][-1] == ALIVE + "0", err[-800:]
    control, _, _ = _score(exe, fx["model"], tmp_path / "h.json", "auto", "solo", "--lora", fx["adapter"],
                           env={"RUNNER_TEST_INK2_HOST_DELTA": "1"})
    assert got == control
    if fail:
        assert dev == 0 and host > 0 and nbytes == 0 and nfail == pairs > 0, rec["backend_detail"]
    else:
        assert dev > 0 and host == 0 and nfail == 0 and pairs > 0 and nbytes > 0, rec["backend_detail"]


def _complete(srv, model):
    body = {"prompt": TEXT, "max_tokens": 6, "temperature": 0, "logprobs": 1}
    if model:
        body["model"] = model
    req = urllib.request.Request(srv.base_url + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        ch = json.load(r)["choices"][0]
    return ch["text"], ch["logprobs"]["token_logprobs"]


def _served(exe, fx, env):
    args = ["--gpu", "auto", "-t", "2", "--adapter", f"one={fx['adapter']}", "--adapter", f"two={fx['adapter2']}"]
    with RunnerServer(str(exe), str(fx["model"]), ctx=256, parallel=2, extra_args=args, env=env) as srv:
        order = ["tiny.gguf:one", "tiny.gguf:two", "tiny.gguf:one", None, "tiny.gguf:two"]
        serial = [_complete(srv, mdl) for mdl in order]
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            both = list(ex.map(lambda mdl: _complete(srv, mdl), ["tiny.gguf:one", "tiny.gguf:two"] * 2))
    return serial, both


def test_shared_slots_switch_adapters_as_the_host_does(runner_bin, fx):
    """Two slots sharing the file's device copy, per-request adapters switched back and forth (each switch a new
    adapter identity, dropping the slot's pairs), sequential and concurrent: the host-delta control's answers."""
    exe, _ = runner_bin
    dev = _served(exe, fx, {**os.environ})
    host = _served(exe, fx, {**os.environ, "RUNNER_TEST_INK2_HOST_DELTA": "1"})
    assert dev == host
    serial, both = dev
    assert serial[0] == serial[2] and serial[1] == serial[4] and serial[0] != serial[1] != serial[3]
    assert both[0] == both[2] == serial[0] and both[1] == both[3] == serial[1]


def test_host_only_projection_is_counted(runner_bin, fx, tmp_path):
    """Leaving Q on the host must still count its adapter on every invocation."""
    exe, backend = runner_bin
    args = ["--lora", fx["adapter"]]
    held = {"RUNNER_INKLING2_CUDA_TEST_HOST_VIEWS": "self_attn.q_proj.linear.weight"}
    dev, rec, _ = _score(exe, fx["model"], tmp_path / "device.json", "auto", "chunked", *args, env=held)
    control, ref, _ = _score(exe, fx["model"], tmp_path / "control.json", "auto", "chunked", *args,
                             env={"RUNNER_TEST_INK2_HOST_DELTA": "1"})
    assert rec["backend"] == ref["backend"] == backend
    assert _gap(dev, control) < 1e-4
    device, host = map(int, LORA.search(rec["backend_detail"]).groups())
    total = int(LORA.search(ref["backend_detail"])[2])
    assert 0 < host < total and device + host == total, (device, host, total)
