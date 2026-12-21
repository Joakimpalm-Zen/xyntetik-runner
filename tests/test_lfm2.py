"""lfm2 / lfm2moe (Liquid LFM2, LFM2.5): short-convolution layers interleaved
with GQA attention, typed per layer off the attention.head_count_kv array.

The arithmetic is checked against transformers' float32 reference on the
publisher's files (docs/compat-reports/lfm2.5-reference-2026-10-30/README.md);
these fixtures pin the binding: the dense and MoE files load and decode
deterministically, the convolution takes part and its kernel length is read,
a convolution bias and an all-attention file are refused, and Metal
placement follows the requested layer count. The state
gates (a restored, rewound or prefix-forked ring decoding bit for bit as a
cold one) run in tests/test_recurrent_rewind.c on the same fixtures.
"""
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _make(tmp_path, name, *extra):
    path = tmp_path / f"{name}.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lfm2.py", str(path), *extra],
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


def test_dense_and_moe_load_and_decode_deterministically(runner_bin, tmp_path):
    for name, extra in (("lfm2", ()), ("lfm2moe", ("--moe",))):
        m = _make(tmp_path, name, *extra)
        a = _decode(runner_bin, m)
        assert a and a == _decode(runner_bin, m), name


def test_the_kernel_length_is_read(runner_bin, tmp_path):
    three = _decode(runner_bin, _make(tmp_path, "l3"))
    four = _decode(runner_bin, _make(tmp_path, "l4", "--l-cache", "4"))
    assert three != four, "a four-tap kernel decoded the same text: l_cache is ignored"


def test_a_convolution_bias_and_an_all_attention_file_are_refused(runner_bin, tmp_path):
    p = _run(runner_bin, _make(tmp_path, "bias", "--conv-bias"), "--gpu", "off")
    assert p.returncode != 0
    assert b"only conv_bias=false files are supported" in p.stderr
    p = _run(runner_bin, _make(tmp_path, "attn", "--all-attention"), "--gpu", "off")
    assert p.returncode != 0
    assert b"needs both attention and short-convolution layers" in p.stderr


def _backend(runner_bin):
    caps = json.loads(subprocess.run([runner_bin, "--caps"], cwd=ROOT,
                                     stdout=subprocess.PIPE, timeout=60).stdout)
    return (caps.get("gpu") or {}).get("backend")


def _route(p):
    """The route line's fields (RUNNER_DEBUG_ROUTE=1), as a dict of the first line."""
    for line in p.stderr.decode(errors="replace").splitlines():
        if line.startswith("route: "):
            return dict(f.split("=", 1) for f in line[7:].split(" ") if "=" in f)
    return {}


def test_cuda_does_not_take_it_yet(runner_bin, tmp_path):
    # Only a host with a usable device reaches the routing that keeps lfm2 on
    # the CPU by name; a CUDA build without a driver stops at the probe with
    # its own line, as tests/test_remove_sublayer.py's GPU checks skip there.
    if _backend(runner_bin) != "cuda":
        pytest.skip("no CUDA device in this build or host")
    p = _run(runner_bin, _make(tmp_path, "auto"))
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    assert b"lfm2 is validated on the CPU and the Apple GPU only" in p.stderr


def test_the_apple_gpu_takes_it_where_the_layer_weights_are_q4_k(runner_bin, tmp_path):
    """R3.42: lfm2's Apple GPU path is the default only where its layer weights are mostly Q4_K
    by bytes, the shape measured to pass (LFM2.5-350M and 1.2B Q4_K_M); an F32 file, like the
    measured Q8_0 ones, stays on the CPU and the route line says why."""
    if _backend(runner_bin) != "metal":
        pytest.skip("no Metal device in this build or host")
    f32 = _make(tmp_path, "wide-f32", "--wide")
    q4k = tmp_path / "wide-q4_k.gguf"
    subprocess.run([runner_bin, "-m", f32, "--quantize", str(q4k), "--quant", "q4_k"], cwd=ROOT,
                   check=True, capture_output=True, timeout=120)
    env = {"RUNNER_DEBUG_ROUTE": "1"}
    import os
    for model, backend, said in ((f32, "cpu", True), (q4k, "metal", False)):
        p = subprocess.run([runner_bin, "-m", str(model), "-p", "hello world, again and again", "-n", "4",
                            "--temp", "0"], cwd=ROOT, capture_output=True, timeout=60,
                           env=dict(os.environ, **env))
        assert p.returncode == 0, p.stderr.decode(errors="replace")
        why = b"lfm2 selects Metal automatically for predominantly Q4_K layer weights"
        assert (why in p.stderr) == said, (model, p.stderr.decode(errors="replace")[-600:])
        assert _route(p).get("backend") == backend, (model, _route(p))
    assert b"This file uses F32" in _run(runner_bin, f32).stderr


@pytest.mark.parametrize("moe", [False, True])
def test_adapters_serve_and_train(runner_bin, tmp_path, moe):
    m = _make(tmp_path, "lfm2", *(("--moe",) if moe else ()))
    p = subprocess.run([runner_bin, "-m", m, "--adapt-info"],
                       cwd=ROOT, capture_output=True, timeout=60)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    info = json.loads(p.stdout)
    assert info["adapter_serving"]["supported"] is True, info
    expected_device = "metal" if _backend(runner_bin) == "metal" else None
    assert info["adapter_serving"]["device_kernels"] == expected_device
    assert info["training"]["supported"] is True and info["training"]["reason"] is None, info


LONG = "the quick brown fox jumps over the lazy dog and then the dog sleeps under the old oak tree"


def _score(runner_bin, model, out, gpu, chunked):
    import os
    p = subprocess.run([runner_bin, "-m", str(model), "--gpu", gpu, "-t", "2", "-c", "256", "--score", "-p", LONG,
                        "--score-out", str(out)], cwd=ROOT, capture_output=True, timeout=120,
                       env=dict(os.environ, RUNNER_SCORE_CHUNKED="1" if chunked else "0",
                                # the chunked route's identity form: the tiled prefill GEMM reassociates by design
                                # and answers to its own tolerance gates (test_tc_tol.c)
                                **({"RUNNER_METAL_MM": "0"} if chunked else {})))
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = next((json.loads(l[len("score: route "):]) for l in err.splitlines() if l.startswith("score: route ")), None)
    return json.loads(pathlib.Path(out).read_text())["logprobs"], rec, err


@pytest.mark.parametrize("quant", [None, "q8_0"])
@pytest.mark.parametrize("moe", [False, True])
def test_an_explicit_gpu_count_takes_the_apple_gpu(runner_bin, tmp_path, moe, quant):
    """The measured rule (R3.42) decides only the automatic choice: lfm2 off Q4_K and lfm2moe (unmeasured) stay on the
    CPU under it, with the reason in the load and in --info fit; --gpu N asks for the Apple GPU by name and gets it for
    any type its kernels serve, the fit predicting no CPU fallback, the scores the CPU's within 1e-4 on both scoring
    routes (the device's identity at 1e-5 of the range: make test-gates-core-run's lfm2 lines)."""
    if _backend(runner_bin) != "metal":
        pytest.skip("no Metal device in this build or host")
    m = _make(tmp_path, "m", "--wide", *(("--moe",) if moe else ()))
    if quant:
        q = tmp_path / f"m-{quant}.gguf"
        subprocess.run([runner_bin, "-m", str(m), "--quantize", str(q), "--quant", quant], cwd=ROOT, check=True,
                       capture_output=True, timeout=120)
        m = q
    why = b"lfm2moe defaults to CPU" if moe else \
        b"lfm2 selects Metal automatically for predominantly Q4_K layer weights"
    import os
    auto = subprocess.run([runner_bin, "-m", str(m), "-p", "hello world", "-n", "2", "--temp", "0", "-c", "256"],
                          cwd=ROOT, capture_output=True, timeout=60, env=dict(os.environ, RUNNER_DEBUG_ROUTE="1"))
    asked = subprocess.run([runner_bin, "-m", str(m), "-p", "hello world", "-n", "2", "--temp", "0", "-c", "256",
                            "--gpu", "99"], cwd=ROOT, capture_output=True, timeout=60,
                           env=dict(os.environ, RUNNER_DEBUG_ROUTE="1"))
    assert auto.returncode == 0 and asked.returncode == 0, asked.stderr.decode(errors="replace")[-600:]
    assert why in auto.stderr and _route(auto).get("backend") == "cpu", auto.stderr.decode(errors="replace")[-600:]
    assert why not in asked.stderr and _route(asked).get("backend") == "metal", asked.stderr.decode(errors="replace")[-600:]
    fit_auto = subprocess.run([runner_bin, "--info", "fit", "-m", str(m), "-c", "256"], cwd=ROOT, capture_output=True,
                              text=True, timeout=60)
    fit_asked = subprocess.run([runner_bin, "--info", "fit", "-m", str(m), "-c", "256", "--gpu", "99"], cwd=ROOT,
                               capture_output=True, text=True, timeout=60)
    opt_in = f"--gpu {_route(asked)['split'].split('/')[1]}"
    assert opt_in in fit_auto.stdout and opt_in.encode() in auto.stderr
    assert "runs on the CPU" in fit_auto.stdout and why.decode() in fit_auto.stdout, fit_auto.stdout
    assert "runs on the CPU" not in fit_asked.stdout, fit_asked.stdout
    from _metal_score import check_prefill
    check_prefill(runner_bin, m, LONG)
    for chunked in (False, True):
        cpu, _, _ = _score(runner_bin, m, tmp_path / "c.json", "off", chunked)
        dev, rec, err = _score(runner_bin, m, tmp_path / "d.json", "99", chunked)
        assert rec and rec["backend"] == "metal" and rec["gpu_layers"] == rec["layers"], err[-800:]
        assert len(cpu) == len(dev) > 1
        if chunked:
            assert rec["paths"]["keep"]["rows_max"] > 1
        else:
            assert set(rec["paths"]) == {"solo"} and rec["paths"]["solo"]["rows_max"] == 1
        assert max(abs(a - b) for a, b in zip(cpu, dev)) < 1e-4, (chunked, max(abs(a - b) for a, b in zip(cpu, dev)))
    # The short convolution cannot split its state across a device prefix
    # and a CPU suffix. Fit must disclose that the explicit cap is too low.
    partial = subprocess.run([runner_bin, "--info", "fit", "-m", m, "--gpu", "1", "-c", "256"],
                             cwd=ROOT, capture_output=True, text=True, timeout=60, check=True)
    _, route, err = _score(runner_bin, m, tmp_path / "partial.json", "1", False)
    assert route["backend"] == "cpu" and "partial split" in err
    assert "runs on the CPU" in partial.stdout and "partial split" in partial.stdout


# ---- adapters: shortconv.in_proj and shortconv.out_proj (under the file's names), attention and FFN

def _lora(base, prefix, **env):
    import os
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(base), str(prefix)], cwd=ROOT,
                   check=True, stdout=subprocess.DEVNULL, env={**os.environ, "LORA_ALPHA": "16", **env})


def _score_lora(runner_bin, model, out, gpu, chunked, *extra):
    import os
    p = subprocess.run([runner_bin, "-m", str(model), "--gpu", gpu, "-t", "2", "-c", "256", *map(str, extra),
                        "--score", "-p", LONG, "--score-out", str(out)], cwd=ROOT, capture_output=True, timeout=120,
                       env=dict(os.environ, RUNNER_SCORE_CHUNKED="1" if chunked else "0",
                                **({"RUNNER_METAL_MM": "0"} if chunked else {})))
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = next((json.loads(l[len("score: route "):]) for l in err.splitlines() if l.startswith("score: route ")), None)
    return json.loads(pathlib.Path(out).read_text())["logprobs"], rec, err


def _gap(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


@pytest.mark.parametrize("moe", [False, True])
def test_an_adapter_serves_as_its_merged_weights(runner_bin, tmp_path, moe):
    """Every projection lfm2 hooks (LORA_TARGETS=lfm2: each convolution block's shortconv.in_proj and out_proj, the
    attention block's q/k/v/output, every dense FFN): served on the CPU it scores as the weights make-test-lora.py
    merged in Python; scale 0 and the zero adapter score the bare base byte for byte; on Metal (--gpu 99) the
    adapter's deltas run on the device beside their products, the merged file's scores within 1e-4 on both routes."""
    m = _make(tmp_path, "m", "--wide", *(("--moe",) if moe else ()))
    _lora(m, tmp_path / "ad", LORA_TARGETS="lfm2")
    if _backend(runner_bin) == "metal":
        from _metal_score import check_prefill
        for quant in ("q4_k", "q8_0"):
            q = tmp_path / f"model-{quant}.gguf"
            subprocess.run([runner_bin, "-m", m, "--quantize", q, "--quant", quant],
                           capture_output=True, check=True, timeout=120)
            check_prefill(runner_bin, q, LONG, "--lora", tmp_path / "ad.adapter.gguf")
    for chunked in (False, True):
        merged, _, _ = _score_lora(runner_bin, tmp_path / "ad.merged.gguf", tmp_path / "mg.json", "off", chunked)
        base, _, _ = _score_lora(runner_bin, m, tmp_path / "b.json", "off", chunked)
        cpu, _, _ = _score_lora(runner_bin, m, tmp_path / "c.json", "off", chunked, "--lora", tmp_path / "ad.adapter.gguf")
        zero, _, _ = _score_lora(runner_bin, m, tmp_path / "z.json", "off", chunked, "--lora", tmp_path / "ad.zero.gguf")
        s0, _, _ = _score_lora(runner_bin, m, tmp_path / "s.json", "off", chunked, "--lora", tmp_path / "ad.adapter.gguf",
                               "--lora-scale", "0")
        assert _gap(cpu, merged) < 1e-4 and zero == base and s0 == base and _gap(cpu, base) > 1e-2
        if _backend(runner_bin) == "metal":
            dev, rec, err = _score_lora(runner_bin, m, tmp_path / "d.json", "99", chunked, "--lora",
                                        tmp_path / "ad.adapter.gguf")
            assert rec["backend"] == "metal" and "adapter on device" in err, err[-800:]
            assert _gap(dev, merged) < 1e-4 and _gap(dev, cpu) < 1e-4, (chunked, _gap(dev, merged))


@pytest.mark.parametrize("proj", ["blk.0.shortconv.in_proj", "blk.0.shortconv.out_proj", "blk.2.attn_q",
                                  "blk.1.ffn_down"])
def test_each_projection_alone(runner_bin, tmp_path, proj):
    """One projection adapted: the CPU and the device each add that delta (a missing hook scores the base, far from
    the merged reference)."""
    m = _make(tmp_path, "m", "--wide")
    _lora(m, tmp_path / "one", LORA_ONLY=proj)
    merged, _, _ = _score_lora(runner_bin, tmp_path / "one.merged.gguf", tmp_path / "mg.json", "off", False)
    base, _, _ = _score_lora(runner_bin, m, tmp_path / "b.json", "off", False)
    cpu, _, _ = _score_lora(runner_bin, m, tmp_path / "c.json", "off", False, "--lora", tmp_path / "one.adapter.gguf")
    assert _gap(cpu, merged) < 1e-4 and _gap(base, merged) > 1e-3, (_gap(cpu, merged), _gap(base, merged))
    if _backend(runner_bin) == "metal":
        for chunked in (False, True):
            dev, rec, _ = _score_lora(runner_bin, m, tmp_path / "d.json", "99", chunked, "--lora",
                                      tmp_path / "one.adapter.gguf")
            assert rec["backend"] == "metal" and _gap(dev, merged) < 1e-4, (proj, chunked, _gap(dev, merged))


def test_the_convolution_projections_take_only_their_own_names(runner_bin, tmp_path):
    """lfm2's convolution projections are blk.N.shortconv.in_proj / out_proj: the Mamba-2 names (ssm_in, ssm_out) are
    refused on lfm2 (no alias), and an lfm2 adapter's shortconv names on a Mamba-2 hybrid."""
    m = _make(tmp_path, "m", "--wide")
    for proj, alias in (("blk.0.shortconv.in_proj", "blk.0.ssm_in"), ("blk.0.shortconv.out_proj", "blk.0.ssm_out")):
        _lora(m, tmp_path / "al", LORA_ONLY=proj, LORA_RENAME=f"{proj}={alias}")
        p = subprocess.run([runner_bin, "-m", str(m), "--gpu", "off", "--lora", str(tmp_path / "al.adapter.gguf"),
                            "-p", "hi", "-n", "1"], cwd=ROOT, capture_output=True, timeout=60)
        assert p.returncode != 0 and b"targets a projection this model/path does not carry" in p.stderr, \
            p.stderr.decode(errors="replace")[-400:]
    _lora(m, tmp_path / "ok", LORA_ONLY="blk.0.shortconv.in_proj")
    hy = tmp_path / "hy"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-hybrid.py", str(hy), "--dense"], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    p = subprocess.run([runner_bin, "-m", str(hy) + ".gguf", "--gpu", "off", "--lora", str(tmp_path / "ok.adapter.gguf"),
                        "-p", "hi", "-n", "1"], cwd=ROOT, capture_output=True, timeout=60)
    assert p.returncode != 0, p.stderr.decode(errors="replace")[-400:]


def test_per_request_adapters_switch_safely(runner_bin, tmp_path):
    """Per-request adapters run on the CPU hooks (every family's rule): a server of two slots with two adapters chosen
    per request, switched back and forth, sequential and concurrent, answers each request as a server holding that
    adapter alone does, byte for byte; a server whose slots have a device path (Metal, --gpu 99) refuses them by name
    instead of serving one adapter's terms under another's."""
    import concurrent.futures as cf
    import os
    import urllib.request
    sys.path.insert(0, str(ROOT / "tests" / "conformance"))
    from harness import RunnerServer
    m = _make(tmp_path, "m", "--wide")
    _lora(m, tmp_path / "a1", LORA_TARGETS="lfm2")
    _lora(m, tmp_path / "a2", LORA_TARGETS="lfm2", LORA_ALPHA="4")   # another adapter: another scale

    def complete(srv, model):
        body = {"prompt": LONG, "max_tokens": 6, "temperature": 0, "logprobs": 1}
        if model:
            body["model"] = model
        req = urllib.request.Request(srv.base_url + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            ch = json.load(r)["choices"][0]
        return ch["text"], ch["logprobs"]["token_logprobs"]

    def alone(extra):
        with RunnerServer(str(runner_bin), str(m), ctx=256, parallel=1, extra_args=["--gpu", "off", "-t", "2", *extra],
                          env=dict(os.environ)) as srv:
            return complete(srv, None)

    want = {"m.gguf:one": alone(["--lora", str(tmp_path / "a1.adapter.gguf")]),
            "m.gguf:two": alone(["--lora", str(tmp_path / "a2.adapter.gguf")]), None: alone([])}
    args = ["--gpu", "off", "-t", "2", "--adapter", f"one={tmp_path / 'a1.adapter.gguf'}",
            "--adapter", f"two={tmp_path / 'a2.adapter.gguf'}"]
    with RunnerServer(str(runner_bin), str(m), ctx=256, parallel=2, extra_args=args, env=dict(os.environ)) as srv:
        order = ["m.gguf:one", "m.gguf:two", "m.gguf:one", None, "m.gguf:two"]
        for x in order:
            assert complete(srv, x) == want[x], x
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            conc = ["m.gguf:one", "m.gguf:two"] * 2
            for x, got in zip(conc, ex.map(lambda y: complete(srv, y), conc)):
                assert got == want[x], x
    assert want["m.gguf:one"] != want["m.gguf:two"] != want[None]
    if _backend(runner_bin) == "metal":
        import socket
        with socket.socket() as so:   # a free port: the refusal comes before any bind, but --port must parse
            so.bind(("127.0.0.1", 0))
            port = so.getsockname()[1]
        p = subprocess.run([runner_bin, "-m", str(m), "--serve", "--port", str(port), "-c", "256", "--gpu", "99", "-t", "2",
                            "--adapter", f"one={tmp_path / 'a1.adapter.gguf'}"], cwd=ROOT, capture_output=True,
                           timeout=60)
        assert p.returncode != 0 and b"--adapter runs on the CPU hooks" in p.stderr, p.stderr.decode(errors="replace")[-400:]



# ---- training: the short-convolution blocks' backward (lora_layer_bw_lfm2), saved under the file's names

CORPUS = "the runner trains the adapter and the adapter learns the corpus. " * 4


def _train(runner_bin, model, out, *extra, steps=4):
    import os
    corpus = pathlib.Path(out).parent / "corpus.txt"
    corpus.write_text(CORPUS)
    p = subprocess.run([runner_bin, "train", str(corpus), "-m", str(model), "--steps", str(steps), "--save-every", "2",
                        "--lr", "3e-3", "-s", "19", "-t", "2", "--train-ctx", "16", "--out", str(out), *map(str, extra)],
                       cwd=ROOT, capture_output=True, timeout=300, env={**os.environ, "RUNNER_TRAIN_PROF": "1"})
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err[-800:]
    rec = json.loads(pathlib.Path(str(out) + ".train.json").read_text())
    return pathlib.Path(out).read_bytes(), [json.loads(l)["loss"] for l in p.stdout.splitlines() if l], err, rec


def _names(path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from gguf_fixture import read_header
    with open(path, "rb") as f:
        _, tensors, _ = read_header(f)
    return {n for n, *_ in tensors}


def _projections(base):
    """What a fresh adapter covers on an lfm2 file: each convolution block's shortconv.in_proj and out_proj, each
    attention block's q/k/v/output, every dense FFN (lfm2moe's routed experts carry none)."""
    own = ("shortconv.in_proj", "shortconv.out_proj", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate",
           "ffn_up", "ffn_down")
    return {n[:-len(".weight")] for n in _names(base)
            if n.startswith("blk.") and n.endswith(".weight") and n.split(".", 2)[2][:-len(".weight")] in own}


@pytest.mark.parametrize("moe", [False, True])
def test_cpu_trains_saves_under_the_file_names_and_reloads(runner_bin, tmp_path, moe):
    """Four CPU steps: the adapter on disk names the convolution projections blk.N.shortconv.in_proj / out_proj (no
    ssm_in or ssm_out anywhere), one lora_a and one lora_b on every projection the file has; the step-2 checkpoint
    resumes to the same bytes and losses; the saved file loads back (--lora) and moves the scores, on the CPU and on
    Metal alike."""
    m = _make(tmp_path, "m", *(("--moe",) if moe else ()))
    out = tmp_path / "a.gguf"
    adapter, losses, _, _ = _train(runner_bin, m, out)
    assert len(losses) == 4 and all(x == x for x in losses), losses
    names = _names(out)
    want = _projections(m)
    assert {"blk.0.shortconv.in_proj", "blk.0.shortconv.out_proj"} <= want
    assert names == {f"{p}.weight.lora_{s}" for p in want for s in "ab"}, sorted(names ^ {f"{p}.weight.lora_{s}"
                                                                                           for p in want for s in "ab"})
    assert not any(".ssm_in." in n or ".ssm_out." in n for n in names), sorted(names)
    resumed, tail, _, _ = _train(runner_bin, m, tmp_path / "r.gguf", "--resume", str(out) + ".step-00002")
    assert tail == losses[2:] and resumed == adapter
    base, _, _ = _score_lora(runner_bin, m, tmp_path / "b.json", "off", False)
    served, _, _ = _score_lora(runner_bin, m, tmp_path / "s.json", "off", False, "--lora", out)
    assert _gap(base, served) > 1e-6, _gap(base, served)
    if _backend(runner_bin) == "metal":
        dev, rec, err = _score_lora(runner_bin, m, tmp_path / "d.json", "99", False, "--lora", out)
        assert rec["backend"] == "metal" and "adapter on device" in err and _gap(dev, served) < 1e-4, err[-600:]


def test_a_half_pair_and_a_short_optimizer_state_name_the_convolution_projection(runner_bin, tmp_path):
    """The pair check and --resume's moment reader say shortconv.in_proj / shortconv.out_proj, as the file does."""
    m = _make(tmp_path, "m")
    _lora(m, tmp_path / "h", LORA_ONLY="blk.0.shortconv.in_proj")
    p = subprocess.run([runner_bin, "-m", str(m), "--gpu", "off", "--lora", str(tmp_path / "h.halfpair.gguf"), "-p",
                        "hi", "-n", "1"], cwd=ROOT, capture_output=True, timeout=60)
    assert p.returncode != 0 and b"lora_a/lora_b pair for blk.0.shortconv.in_proj" in p.stderr, p.stderr[-400:]
    import shutil
    import struct
    out = tmp_path / "a.gguf"
    _train(runner_bin, m, out, steps=2)
    ck = tmp_path / "ck.gguf"
    shutil.copy(str(out) + ".step-00002", ck)
    state = pathlib.Path(str(out) + ".step-00002.optim").read_bytes()
    at = state.find(struct.pack("<II", 0, 11))   # layer 0's ssm_out record: shortconv.out_proj
    assert at > 0 and state.find(struct.pack("<II", 0, 11), at + 1) < 0
    pathlib.Path(str(ck) + ".optim").write_bytes(state[:at + 16 + 8])
    corpus = tmp_path / "corpus.txt"
    p = subprocess.run([runner_bin, "train", str(corpus), "-m", str(m), "--steps", "4", "--save-every", "2", "--lr",
                        "3e-3", "-s", "19", "-t", "2", "--train-ctx", "16", "--out", str(tmp_path / "r.gguf"),
                        "--resume", str(ck)], cwd=ROOT, capture_output=True, timeout=120)
    assert p.returncode != 0 and b"it ends inside layer 0's shortconv.out_proj" in p.stderr, p.stderr[-400:]


@pytest.mark.parametrize("quant", [None, "q4_k", "q8_0", "q5_k", "q6_k"])
@pytest.mark.parametrize("moe", [False, True])
def test_metal_trains_on_the_device(runner_bin, tmp_path, moe, quant):
    """--train-gpu: every base product on the device, CPU order (the adapter and the losses are the CPU run's bytes),
    resumed the same way; F32, and the 256-wide file stored as Q4_K, Q8_0, Q5_K and Q6_K (the types the LFM2 and
    LFM2.5 files carry)."""
    import re
    if _backend(runner_bin) != "metal":
        pytest.skip("no Metal backend on this machine")
    m = _make(tmp_path, "m", "--wide", *(("--moe",) if moe else ()))
    if quant:
        q = tmp_path / f"m-{quant}.gguf"
        p = subprocess.run([runner_bin, "-m", m, "--quantize", str(q), "--quant", quant], cwd=ROOT,
                           capture_output=True, timeout=120)
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-400:]
        m = str(q)
    cpu, lc, _, _ = _train(runner_bin, m, tmp_path / "cpu.gguf")
    gpu, lg, err, rec = _train(runner_bin, m, tmp_path / "gpu.gguf", "--train-gpu")
    counts = re.findall(r"device: mm [0-9.]+s/(\d+) \(kernel [0-9.]+\) mvt [0-9.]+s/(\d+)", err)
    assert counts and all(int(a) > 0 and int(b) > 0 for a, b in counts), err[-800:]
    prod = rec["products"]
    assert prod["device"] == "metal" and prod["tensors_on_device"] > 0 and prod["tensors_on_cpu"] == 0, prod
    assert len(lg) == 4 and lg == lc and gpu == cpu
    resumed, tail, _, _ = _train(runner_bin, m, tmp_path / "r.gguf", "--train-gpu", "--resume",
                                 str(tmp_path / "gpu.gguf") + ".step-00002")
    assert tail == lg[2:] and resumed == gpu
