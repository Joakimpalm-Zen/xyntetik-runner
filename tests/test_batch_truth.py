"""R3.82.1: the server tells the truth about decode microbatching.

Verifies:
  (a) the startup banner prints ', continuous batching' ONLY when the model's
      microbatch actually engages; otherwise it prints 'batching off (<reason>)'.
  (b) batch_eligible and the scheduler expose the decline reason as text in the
      startup banner, GET /v1/capabilities (batching.engaged / batching.reason),
      and GET /metrics (runner_batch_engaged gauge + HELP text).
  (c) batch_steps / batch_sequences (and runner_batch_steps_total /
      runner_batch_sequences_total) count ONLY steps that really ran batched
      (width >= 2); solo fallbacks advance batch_solo_fallbacks /
      runner_batch_solo_fallbacks_total instead.
  (e) the missing-twin decline names EVERY distinct tensor type lacking a
      batched kernel (e.g. 'Q2_K, IQ1_M').
"""
import contextlib
import json
import os
import pathlib
import random
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import gguf_fixture as gf  # noqa: E402
from _no_device import NO_DEVICE  # noqa: E402
from inkling2_tiny import _kvs as ink2_kvs, _tensors as ink2_tensors, _write as ink2_write  # noqa: E402

REQUIRE_GPU = (
    os.environ.get("RUNNER_REQUIRE_BATCH_TRUTH_GPU", "") == "1"
    or os.environ.get("RUNNER_REQUIRE_BATCH_TRUTH_CUDA", "") == "1"
)


def _free_port():
    with contextlib.closing(socket.socket()) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _get_json(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
        assert r.status == 200
        return json.loads(r.read().decode("utf-8"))


def _get_metrics(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
        assert r.status == 200
        text = r.read().decode("utf-8")
    helps, samples = {}, {}
    for line in text.splitlines():
        if line.startswith("# HELP "):
            name, _, doc = line[len("# HELP "):].partition(" ")
            helps[name] = doc
        elif line and not line.startswith("#"):
            name, raw = line.split(" ", 1)
            samples[name] = float(raw)
    return helps, samples


def _post_completion(port, prompt="hello", max_tokens=12):
    body = json.dumps({
        "model": "test",
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": max_tokens,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        assert r.status == 200
        return json.loads(r.read().decode("utf-8"))


def _concurrent_completions(port, n=2, max_tokens=16):
    errs = []
    out = [None] * n
    barrier = threading.Barrier(n)

    prompts = ["hello", "the number is", "once upon a", "def f(x):"]

    def work(i):
        try:
            barrier.wait(timeout=10)
            out[i] = _post_completion(port, prompt=prompts[i % len(prompts)], max_tokens=max_tokens)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"[{i}] {exc!r}")

    threads = [threading.Thread(target=work, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs, "; ".join(errs)
    return out


@contextlib.contextmanager
def _run_server(runner_bin, model, extra_args, env=None):
    port = _free_port()
    cmd = [
        str(runner_bin), "-m", str(model), "--serve",
        "--port", str(port), "--parallel", "2", "-c", "128", "-t", "2",
        *extra_args,
    ]
    run_env = dict(os.environ)
    run_env.pop("RUNNER_REQUIRE_BATCH_TRUTH_CUDA", None)
    run_env.pop("RUNNER_REQUIRE_BATCH_TRUTH_GPU", None)
    if env:
        run_env.update(env)
    proc = subprocess.Popen(
        cmd, cwd=ROOT, env=run_env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    banner_lines = []
    try:
        deadline = time.time() + 45
        while time.time() < deadline:
            if proc.poll() is not None:
                err = proc.stderr.read().decode(errors="replace")
                raise AssertionError(f"server exited early ({proc.returncode}):\n{err}")
            try:
                _get_json(port, "/health")
                break
            except (urllib.error.URLError, OSError):
                time.sleep(0.05)
        else:
            raise AssertionError("server did not become healthy in time")
        yield port, proc, banner_lines
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        banner_lines.append(proc.stderr.read().decode(errors="replace"))


def _make_mixed_q2k_iq1m_gguf(base_wide_path, out_path):
    """Rewrite blk.0.ffn_down.weight -> Q2_K and blk.1.ffn_down.weight -> IQ1_M
    from a 256-wide F32 GGUF so CUDA's batch_eligible sees two distinct tensor
    types lacking batched kernels while every other tensor (F32) has twins."""
    raw = pathlib.Path(base_wide_path).read_bytes()
    pos = 0
    magic, version, n_tensors, n_kv = struct.unpack_from("<IIQQ", raw, pos)
    assert magic == gf.GGUF_MAGIC
    pos = 24

    def skip_val(t):
        nonlocal pos
        if t == gf.STR:
            n = struct.unpack_from("<Q", raw, pos)[0]
            pos += 8 + n
        elif t == gf.ARR:
            at, n = struct.unpack_from("<IQ", raw, pos)
            pos += 12
            for _ in range(n):
                skip_val(at)
        else:
            pos += struct.calcsize(gf._SCALAR[t])

    for _ in range(n_kv):
        klen = struct.unpack_from("<Q", raw, pos)[0]
        pos += 8 + klen
        vt = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        skip_val(vt)
    kv_blob = raw[24:pos]

    tinfo = []
    for _ in range(n_tensors):
        nlen = struct.unpack_from("<Q", raw, pos)[0]
        name = raw[pos + 8:pos + 8 + nlen].decode("utf-8")
        pos += 8 + nlen
        nd = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        dims = list(struct.unpack_from(f"<{nd}Q", raw, pos))
        pos += 8 * nd
        ttype, off = struct.unpack_from("<IQ", raw, pos)
        pos += 12
        tinfo.append((name, dims, ttype, off))
    data_start = (pos + gf.ALIGN - 1) & ~(gf.ALIGN - 1)

    T_Q2_K, T_IQ1_M = 10, 29
    rng = random.Random(3821)

    def zero_q2k(n_elems):
        # 84 bytes per 256 elements: scales[16], qs[64], f16 d, f16 dmin
        assert n_elems % 256 == 0
        blk = bytes([0x11] * 16) + bytes([0x55] * 64) + struct.pack("<ee", 0.01, 0.005)
        return blk * (n_elems // 256)

    def zero_iq1m(n_elems):
        # 56 bytes per 256 elements: qs[32], qh[16], scales[8] (scattered f16 d = 0.01)
        assert n_elems % 256 == 0
        sd = struct.unpack("<H", struct.pack("<e", 0.01))[0]
        sc = [(0x111 | (((sd >> (4 * k)) & 0xF) << 12)) for k in range(4)]
        blk = rng.randbytes(48) + struct.pack("<4H", *sc)
        return blk * (n_elems // 256)

    out_tensors = []
    for name, dims, ttype, off in tinfo:
        n_elems = 1
        for d in dims:
            n_elems *= d
        assert ttype == gf.T_F32
        payload = raw[data_start + off:data_start + off + n_elems * 4]
        if name == "blk.0.ffn_down.weight":
            out_tensors.append((name, dims, zero_q2k(n_elems), T_Q2_K))
        elif name == "blk.1.ffn_down.weight":
            out_tensors.append((name, dims, zero_iq1m(n_elems), T_IQ1_M))
        else:
            out_tensors.append((name, dims, payload, ttype))

    info = bytearray()
    cur_off = 0
    for name, dims, payload, ttype in out_tensors:
        info += gf.s(name) + struct.pack("<I", len(dims))
        for d in dims:
            info += struct.pack("<Q", d)
        info += struct.pack("<IQ", ttype, cur_off)
        cur_off = (cur_off + len(payload) + gf.ALIGN - 1) & ~(gf.ALIGN - 1)

    head = struct.pack("<IIQQ", gf.GGUF_MAGIC, version, len(out_tensors), n_kv) + kv_blob + bytes(info)
    with open(out_path, "wb") as f:
        f.write(head + b"\0" * ((-len(head)) % gf.ALIGN))
        for _, _, payload, _ in out_tensors:
            f.write(payload)
            f.write(b"\0" * ((-len(payload)) % gf.ALIGN))


def _gpu_backend(runner_bin):
    env = {k: v for k, v in os.environ.items()
           if k not in ("RUNNER_REQUIRE_BATCH_TRUTH_CUDA", "RUNNER_REQUIRE_BATCH_TRUTH_GPU")}
    caps = json.loads(subprocess.run(
        [str(runner_bin), "--caps"], cwd=ROOT, env=env, stdout=subprocess.PIPE,
        check=True).stdout)
    gpu = caps.get("gpu")
    backend = gpu.get("backend") if isinstance(gpu, dict) else None
    return backend if backend in ("cuda", "metal") else None


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    d = tmp_path_factory.mktemp("batch_truth")
    dense = d / "dense.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(dense)],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    lora_pfx = d / "lora"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(dense), str(lora_pfx)],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    moe_pfx = d / "moe"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-moe.py", str(moe_pfx)],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    mtp = d / "mtp.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--mtp-layers", "1", str(mtp)],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    ornith = d / "ornith.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-ornith.py", str(ornith)],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    ink2 = ink2_write(d / "ink2.gguf", ink2_kvs(), ink2_tensors())
    wide = d / "wide.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--wide", str(wide)],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    mixed = d / "mixed-q2k-iq1m.gguf"
    _make_mixed_q2k_iq1m_gguf(wide, mixed)
    return {
        "dense": dense,
        "lora": d / "lora.adapter.gguf",
        "moe": d / "moe.moe4.gguf",
        "moe_split": d / "moe.moe3.gguf",
        "gemma4_moe": d / "moe.gemma4-moe.gguf",
        "mtp": mtp,
        "ornith": ornith,
        "ink2": ink2,
        "mixed": mixed,
    }


def _expected_solo_steps(responses):
    # Every emitted token is forwarded through sched_forward to populate its KV row,
    # so a non-speculative generation of N tokens runs N solo decode steps.
    return sum(resp["usage"]["completion_tokens"] for resp in responses)


def _assert_start_refused(runner_bin, model, extra_args, expected_substrings, env=None):
    port = _free_port()
    cmd = [
        str(runner_bin), "-m", str(model), "--serve",
        "--port", str(port), "--parallel", "2", "-c", "128", "-t", "2",
        *extra_args,
    ]
    run_env = dict(os.environ)
    run_env.pop("RUNNER_REQUIRE_BATCH_TRUTH_CUDA", None)
    run_env.pop("RUNNER_REQUIRE_BATCH_TRUTH_GPU", None)
    if env:
        run_env.update(env)
    proc = subprocess.run(
        cmd, cwd=ROOT, env=run_env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
        timeout=45,
    )
    assert proc.returncode == 1, (proc.returncode, proc.stdout, proc.stderr)
    assert ", continuous batching" not in proc.stderr, proc.stderr
    for sub in expected_substrings:
        assert sub in proc.stderr, f"expected {sub!r} in stderr:\n{proc.stderr}"


def _assert_declined(runner_bin, model, extra_args, expected_substrings, env=None,
                     concurrent=True, speculative=False):
    with _run_server(runner_bin, model, extra_args, env=env) as (port, _proc, banner_box):
        caps = _get_json(port, "/v1/capabilities")
        assert caps["batching"]["engaged"] is False, caps["batching"]
        reason = caps["batching"].get("reason", "")
        for sub in expected_substrings:
            assert sub in reason, f"expected {sub!r} in capabilities reason {reason!r}"

        helps, samples = _get_metrics(port)
        assert samples["runner_batch_engaged"] == 0.0, samples
        for sub in expected_substrings:
            assert sub in helps["runner_batch_engaged"], (
                f"expected {sub!r} in metrics HELP {helps['runner_batch_engaged']!r}")
        assert samples["runner_batch_steps_total"] == 0.0
        assert samples["runner_batch_sequences_total"] == 0.0
        assert samples["runner_batch_solo_fallbacks_total"] == 0.0

        if concurrent:
            resps = _concurrent_completions(port, n=2, max_tokens=10)
        else:
            resps = [_post_completion(port, max_tokens=8)]

        h = _get_json(port, "/health")
        _, m_after = _get_metrics(port)
        assert h["batch_steps"] == 0, h
        assert h["batch_sequences"] == 0, h
        if speculative:
            # Speculative walks count target verify rounds (same step unit as
            # non-speculative solo forwards), never 1 per whole generation.
            spec_rounds = int(m_after["runner_speculation_rounds_total"])
            assert spec_rounds > 1, (spec_rounds, m_after, resps)
            assert h["batch_solo_fallbacks"] == spec_rounds, (h, m_after)
        else:
            expected_solo = _expected_solo_steps(resps)
            assert expected_solo > 0, resps
            assert h["batch_solo_fallbacks"] == expected_solo, (h, expected_solo, resps)
        assert m_after["runner_batch_steps_total"] == 0.0, m_after
        assert m_after["runner_batch_sequences_total"] == 0.0, m_after
        assert m_after["runner_batch_solo_fallbacks_total"] == float(h["batch_solo_fallbacks"]), (
            m_after, h)

    banner = banner_box[0]
    assert ", continuous batching" not in banner, banner
    assert "batching off (" in banner, banner
    for sub in expected_substrings:
        assert sub in banner, f"expected {sub!r} in banner:\n{banner}"


def _assert_engaged(runner_bin, model, extra_args=(), env=None):
    with _run_server(runner_bin, model, list(extra_args), env=env) as (port, _proc, banner_box):
        caps = _get_json(port, "/v1/capabilities")
        assert caps["batching"] == {"engaged": True}, caps["batching"]

        _, samples = _get_metrics(port)
        assert samples["runner_batch_engaged"] == 1.0, samples

        # Keep both slots saturated across a synchronized burst so microbatch
        # steps (width >= 2) are guaranteed to overlap.
        _concurrent_completions(port, n=4, max_tokens=48)

        h = _get_json(port, "/health")
        _, m_after = _get_metrics(port)
        assert h["batch_steps"] > 0, h
        assert h["batch_sequences"] >= 2 * h["batch_steps"], h
        assert m_after["runner_batch_steps_total"] == float(h["batch_steps"]), (m_after, h)
        assert m_after["runner_batch_sequences_total"] == float(h["batch_sequences"]), (m_after, h)
        assert m_after["runner_batch_solo_fallbacks_total"] == float(h["batch_solo_fallbacks"]), (
            m_after, h)

    banner = banner_box[0]
    assert ", continuous batching" in banner, banner
    assert "batching off (" not in banner, banner


# ------------------------------------------------------------ CPU CI tests


def test_cpu_route_declines_truthfully_and_counts_solo_fallbacks(runner_bin, fixtures):
    _assert_declined(
        runner_bin, fixtures["dense"], ["--gpu", "off"],
        ["no GPU offload"],
        env=NO_DEVICE,
    )


def test_inkling2_declines_truthfully_on_cpu(runner_bin, fixtures):
    _assert_declined(
        runner_bin, fixtures["ink2"], ["--gpu", "off"],
        ["Inkling 2"],
        env=NO_DEVICE,
        concurrent=False,
    )


@pytest.mark.parametrize("kind,flags,expected", [
    ("mtp", ["--mtp", "--draft-k", "1"], "speculative decoding (mtp)"),
    ("lookup", ["--draft-lookup"], "speculative decoding (lookup)"),
])
def test_speculative_declines_truthfully_on_cpu(runner_bin, fixtures, kind, flags, expected):
    model = fixtures["mtp"] if kind == "mtp" else fixtures["dense"]
    _assert_declined(
        runner_bin, model, ["--gpu", "off", *flags],
        [expected],
        env=NO_DEVICE,
        concurrent=False,
        speculative=True,
    )


# ------------------------------------------------------------ GPU tests (CUDA & Metal)


def _require_gpu(runner_bin):
    backend = _gpu_backend(runner_bin)
    if backend is None:
        if REQUIRE_GPU:
            pytest.fail("GPU backend not available (RUNNER_REQUIRE_BATCH_TRUTH_GPU/CUDA=1)")
        pytest.skip("no CUDA or Metal backend on this host")
    return backend


def test_gpu_eligible_dense_engages_and_counts_real_batched_steps(runner_bin, fixtures):
    _require_gpu(runner_bin)
    _assert_engaged(runner_bin, fixtures["dense"])


@pytest.mark.parametrize("case", [
    "lora",
    "moe",
    "gemma4_moe",
    "ink2",
    "mtp",
    "partial_offload",
    "backend_kill_switch",
    "backend_specific_decline",
])
def test_gpu_flat_rows_report_route_and_counts_truthfully(runner_bin, fixtures, case):
    backend = _require_gpu(runner_bin)
    env = None
    speculative = False
    if case == "lora":
        model, args = fixtures["dense"], ["--lora", str(fixtures["lora"])]
        if backend == "cuda":
            _assert_engaged(runner_bin, model, args)
            return
        conc, expected = True, ["LoRA"]
    elif case == "moe":
        model = fixtures["moe"]
        if backend == "cuda":
            _assert_engaged(runner_bin, model)
            _assert_declined(runner_bin, model, ["--cpu-moe"], ["host-spilled experts"])
            _assert_declined(runner_bin, model, ["--gpu-layers", "1"], ["partial GPU offload (1/2"])
            _assert_declined(runner_bin, model, [], ["fused device expert routing"],
                             env={"RUNNER_MOE_EAGER": "1"})
            _assert_declined(runner_bin, fixtures["moe_split"], [],
                             ["fused device expert routing"])
            return
        args, conc, expected = [], True, ["MoE"]
    elif case == "gemma4_moe":
        model = fixtures["gemma4_moe"]
        if backend == "cuda":
            _assert_engaged(runner_bin, model)
            _assert_declined(runner_bin, model, ["--cpu-moe"], ["host-spilled experts"])
            _assert_declined(runner_bin, model, ["--gpu-layers", "1"], ["partial GPU offload (1/2"])
            return
        args, conc, expected = [], True, ["MoE"]
    elif case == "ink2":
        model, args, conc, expected = fixtures["ink2"], [], False, ["Inkling 2"]
    elif case == "mtp":
        if backend == "metal":
            # Metal binds no device MTP head (gpu_mtp_bound is false), so
            # model_mtp_ready refuses --mtp at server start before the
            # scheduler runs (src/server.c).
            _assert_start_refused(
                runner_bin, fixtures["mtp"], ["--mtp", "--draft-k", "1"],
                ["error: --mtp: slot 0 needs the CPU path (rerun with --gpu off)"],
            )
            return
        model, args, conc, expected = fixtures["mtp"], ["--mtp", "--draft-k", "1"], False, ["speculative decoding (mtp)"]
        speculative = True
    elif case == "partial_offload":
        model, args, conc, expected = fixtures["dense"], ["--gpu-layers", "1"], True, ["partial GPU offload (1/2"]
    elif case == "backend_kill_switch":
        if backend == "cuda":
            model, args, conc, expected = fixtures["ornith"], [], True, ["disabled by RUNNER_BATCH_QWEN35=0"]
            env = {"RUNNER_BATCH_QWEN35": "0"}
        else:
            model, args, conc, expected = fixtures["dense"], [], True, ["disabled by RUNNER_METAL_BATCH=0"]
            env = {"RUNNER_METAL_BATCH": "0"}
    elif case == "backend_specific_decline":
        if backend == "cuda":
            model, args, conc = fixtures["mixed"], [], True
            expected = ["tensor types lack batched kernels:", "Q2_K", "IQ1_M"]
        else:
            model, args, conc = fixtures["ornith"], [], True
            expected = ["recurrent/hybrid architecture has no Metal microbatch path"]
    else:
        raise AssertionError(case)

    _assert_declined(runner_bin, model, args, expected, env=env, concurrent=conc, speculative=speculative)


def test_gpu_backend_specific_eligible_model_engages(runner_bin, fixtures):
    backend = _require_gpu(runner_bin)
    # CUDA batches Qwen3.5 hybrids (ornith); Metal has identity matvec kernels
    # for both Q2_K and IQ1_M so mixed-q2k-iq1m engages on Metal.
    model = fixtures["ornith"] if backend == "cuda" else fixtures["mixed"]
    _assert_engaged(runner_bin, model)
