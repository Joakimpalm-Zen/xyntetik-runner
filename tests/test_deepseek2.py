"""deepseek2's CPU path against an independent reference of the publisher's math (R4.4.5).

A two-layer multi-head latent attention fixture (make-test-model.py --arch deepseek2: four heads of 8 nope + 8 rope
dims, an 8-wide value, a 16-wide latent, YaRN at factor 40) is scored by the runner on the CPU, and the same weights
run through a plain-Python forward written the way modeling_deepseek.py states it: Q per head [q_nope | q_pe], one
latent [kv_lora] and one rope key per token from attn_kv_a_mqa, the latent RMS-normed, kv_b decompressing it per head
into [k_nope | v], rope on the pe halves (consecutive pairs, the publisher's permute-then-rotate_half), the softmax
scale mscale^2 / sqrt(key_length) with mscale = 1 + 0.1 * mscale_all_dim * ln(factor). The runner's layout tricks
(heads as [pe | nope], V padded with zeros, the value width packed before attn_output) do not appear here, so a
mistake in them shows as a difference.
"""
import json
import math
import os
import pathlib
import re
import struct
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gguf_fixture import read_header  # noqa: E402

TEXT = "the quick brown fox jumps over the lazy dog"
# 176 tokens: past a 64-row chunk, so a forward carries the scratch's full batch
LONG = ("the quick brown fox jumps over the lazy dog and then the dog sleeps under the old oak tree by the "
        "river while the fox runs")


def _score(exe, model, out, naive, gpu="off", route=False):
    env = dict(os.environ, RUNNER_MLA_NAIVE="1" if naive else "0")
    p = subprocess.run([str(exe), "-m", str(model), "--gpu", gpu, "-t", "2", "-c", "256", "--score", "-p", TEXT,
                        "--score-out", str(out)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0, err
    score = json.loads(out.read_text())
    if route:   # the stderr route line names the device layers the score file leaves out
        line = next(x for x in err.splitlines() if x.startswith("score: route "))
        score["route_line"] = json.loads(line[len("score: route "):])
    return score


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    if not exe.exists():
        pytest.skip("runner binary not built")
    d = tmp_path_factory.mktemp("ds2")
    model = d / "ds2.gguf"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make-test-model.py"), "--arch", "deepseek2", str(model)],
                   check=True, stdout=subprocess.DEVNULL)
    # the absorbed form (the default) and the naive one (RUNNER_MLA_NAIVE=1)
    return model, {False: _score(exe, model, d / "absorbed.json", False), True: _score(exe, model, d / "naive.json", True)}


def load(model):
    with open(model, "rb") as f:
        kv, tensors, end = read_header(f)
        align = kv.get("general.alignment", 32)
        base = (end + align - 1) // align * align
        w = {}
        for name, dims, gtype, off in tensors:
            assert gtype == 0, name                      # F32 throughout
            n = 1
            for x in dims:
                n *= x
            f.seek(base + off)
            w[name] = (list(dims), struct.unpack("<%df" % n, f.read(4 * n)))
    return kv, w


def matvec(t, x):
    (n_in, n_out), data = t[0][:2], t[1]
    return [sum(data[o * n_in + i] * x[i] for i in range(n_in)) for o in range(n_out)]


def rmsnorm(x, wt, eps):
    r = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v * r * g for v, g in zip(x, wt)]


def yarn_inv_freq(dim, base, factor, orig, beta_fast=32.0, beta_slow=1.0):
    # the publisher's yarn_find_correction_range (floor and ceil) and linear ramp
    def corr(rot):
        return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))
    lo, hi = max(math.floor(corr(beta_fast)), 0), min(math.ceil(corr(beta_slow)), dim - 1)
    out = []
    for j in range(dim // 2):
        extra = base ** (-2.0 * j / dim)
        ramp = min(1.0, max(0.0, (j - lo) / max(hi - lo, 0.001)))
        keep = 1.0 - ramp
        out.append(extra * keep + extra / factor * (1.0 - keep))
    return out


def rope(v, pos, inv):
    v = list(v)
    for j, fr in enumerate(inv):
        c, s = math.cos(pos * fr), math.sin(pos * fr)
        a, b = v[2 * j], v[2 * j + 1]
        v[2 * j], v[2 * j + 1] = a * c - b * s, a * s + b * c
    return v


def reference_logprobs(kv, w, tokens):
    A = "deepseek2"
    n_head = kv[A + ".attention.head_count"]
    hd = kv[A + ".attention.key_length"]
    vd = kv[A + ".attention.value_length"]
    r = kv[A + ".attention.kv_lora_rank"]
    rd = kv[A + ".rope.dimension_count"]
    nope = hd - rd
    eps = kv[A + ".attention.layer_norm_rms_epsilon"]
    factor = kv[A + ".rope.scaling.factor"]
    log_mul = kv[A + ".rope.scaling.yarn_log_multiplier"]
    inv = yarn_inv_freq(rd, kv[A + ".rope.freq_base"], factor, kv[A + ".rope.scaling.original_context_length"])
    mscale = 1.0 + 0.1 * (log_mul / 0.1) * math.log(factor)      # yarn_get_mscale(factor, mscale_all_dim)
    scale = mscale * mscale / math.sqrt(hd)
    n_layer = kv[A + ".block_count"]
    n_embd = kv[A + ".embedding_length"]
    emb = w["token_embd.weight"][1]
    xs = [list(emb[t * n_embd:(t + 1) * n_embd]) for t in tokens]
    for l in range(n_layer):
        g = lambda name: w["blk.%d.%s.weight" % (l, name)]     # noqa: E731
        qs, ks, vs = [], [], []
        for pos, x in enumerate(xs):
            xn = rmsnorm(x, g("attn_norm")[1], eps)
            q = matvec(g("attn_q"), xn)
            kva = matvec(g("attn_kv_a_mqa"), xn)
            lat = rmsnorm(kva[:r], g("attn_kv_a_norm")[1], eps)
            kpe = rope(kva[r:], pos, inv)
            kvo = matvec(g("attn_kv_b"), lat)
            qs.append([(q[h * hd:h * hd + nope], rope(q[h * hd + nope:(h + 1) * hd], pos, inv)) for h in range(n_head)])
            ks.append([(kvo[h * (nope + vd):h * (nope + vd) + nope], kpe) for h in range(n_head)])
            vs.append([kvo[h * (nope + vd) + nope:(h + 1) * (nope + vd)] for h in range(n_head)])
        new = []
        for pos, x in enumerate(xs):
            att = []
            for h in range(n_head):
                qn, qp = qs[pos][h]
                sc = [(sum(a * b for a, b in zip(qn, ks[t][h][0])) + sum(a * b for a, b in zip(qp, ks[t][h][1]))) * scale
                      for t in range(pos + 1)]
                m = max(sc)
                e = [math.exp(s - m) for s in sc]
                z = sum(e)
                att += [sum(e[t] / z * vs[t][h][d] for t in range(pos + 1)) for d in range(vd)]
            o = matvec(g("attn_output"), att)
            x = [a + b for a, b in zip(x, o)]
            xn = rmsnorm(x, g("ffn_norm")[1], eps)
            gt, up = matvec(g("ffn_gate"), xn), matvec(g("ffn_up"), xn)
            h_ = [gv / (1.0 + math.exp(-gv)) * uv for gv, uv in zip(gt, up)]
            x = [a + b for a, b in zip(x, matvec(g("ffn_down"), h_))]
            new.append(x)
        xs = new
    out = []
    head = w.get("output.weight", w["token_embd.weight"])
    for pos in range(len(tokens) - 1):
        xn = rmsnorm(xs[pos], w["output_norm.weight"][1], eps)
        lg = matvec(head, xn)
        m = max(lg)
        lse = m + math.log(sum(math.exp(v - m) for v in lg))
        out.append(lg[tokens[pos + 1]] - lse)
    return out


@pytest.mark.parametrize("naive", [False, True], ids=["absorbed", "naive"])
def test_mla_matches_the_publishers_math(fixture, naive):
    model, scores = fixture
    score = scores[naive]
    kv, w = load(model)
    tokens = score["tokens"]
    ref = reference_logprobs(kv, w, tokens)
    got = score["logprobs"]
    assert len(got) == len(ref)
    worst = max(abs(a - b) for a, b in zip(got, ref))
    # measured 4.0e-5 on 62 positions; the same reference with transformers' built-in scale (no mscale^2) reads
    # 2.1e-3, so the bound separates the two by 4x on each side
    assert worst < 5e-4, "max |runner - reference| logprob %.3g over %d positions" % (worst, len(ref))


@pytest.mark.parametrize("projection", ["attn_q", "attn_kv_a_mqa", "attn_kv_b", "attn_output"])
def test_mla_adapter_matches_merged_reference(fixture, tmp_path, projection):
    """The Python forward sees a single W + (alpha/rank) B A matrix.
    Runner sees separate factors. Check each projection in isolation so
    a working output adapter cannot mask a missing latent projection.
    """
    base, scores = fixture
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    prefix = tmp_path / "mla"
    subprocess.run([sys.executable, ROOT / "scripts" / "make-test-lora.py", base, prefix],
                   check=True, env=dict(os.environ, LORA_ONLY=projection))
    kv, weights = load(prefix.with_suffix(".merged.gguf"))
    tokens = scores[True]["tokens"]
    expected = reference_logprobs(kv, weights, tokens)
    baseline = scores[True]["logprobs"]
    assert max(abs(x - y) for x, y in zip(expected, baseline)) > 5e-4
    caps = json.loads(subprocess.check_output([exe, "--caps"]))
    metal = (caps.get("gpu") or {}).get("backend") == "metal"
    for gpu in (["off", "99"] if metal else ["off"]):
        for suffix, target in [("adapter", expected), ("zero", baseline)]:
            adapter = prefix.with_suffix(f".{suffix}.gguf")
            p = subprocess.run([exe, "-m", base, "--gpu", gpu, "-c", "256", "-t", "2",
                                "--lora", adapter, "--score", "5", "-p", TEXT],
                               env=dict(os.environ, RUNNER_MLA_NAIVE="0"), capture_output=True)
            err = p.stderr.decode(errors="replace")
            assert p.returncode == 0, err[-900:]
            score = json.loads(p.stdout)
            assert score["tokens"] == tokens and len(score["logprobs"]) == len(target)
            assert max(abs(x - y) for x, y in zip(score["logprobs"], target)) < 5e-4
            if gpu != "off":
                assert score["score_route"]["backend"] == "metal" and "adapter on device" in err, err[-900:]


def test_absorbed_equals_naive(fixture):
    # the same function re-associated: q.k = q_pe.k_pe + (k_b^T q_nope).latent, and
    # v_b applied after the weighted sum of latents rather than before
    _, scores = fixture
    a, b = scores[False], scores[True]
    assert a["tokens"] == b["tokens"]
    worst = max(abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"]))
    assert worst < 1e-4, "absorbed against naive: max |dlogprob| %.3g" % worst


@pytest.fixture(scope="module")
def cuda_scores(fixture, tmp_path_factory):
    # both forms on the CUDA device (R4.4.5 c1 naive, c2 absorbed)
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    caps = json.loads(subprocess.run([str(exe), "--caps"], stdout=subprocess.PIPE).stdout)
    if (caps.get("gpu") or {}).get("backend") != "cuda":
        pytest.skip("no CUDA backend")
    model, _ = fixture
    d = tmp_path_factory.mktemp("ds2cuda")
    out = {}
    for naive in (False, True):
        score = _score(exe, model, d / ("cuda-%s.json" % naive), naive, gpu="99", route=True)
        route = score["route_line"]
        assert route["backend"] == "cuda" and route["gpu_layers"] == route["layers"], route
        out[naive] = score
    return out


@pytest.mark.parametrize("naive", [False, True], ids=["absorbed", "naive"])
def test_cuda_matches_the_publishers_math(fixture, cuda_scores, naive):
    model, _ = fixture
    kv, w = load(model)
    got = cuda_scores[naive]
    ref = reference_logprobs(kv, w, got["tokens"])
    worst = max(abs(a - b) for a, b in zip(got["logprobs"], ref))
    # the CPU's bound (PLAN-c G1)
    assert worst < 5e-4, "max |cuda - reference| logprob %.3g" % worst


@pytest.mark.parametrize("naive", [False, True], ids=["absorbed", "naive"])
def test_cuda_equals_the_cpu(fixture, cuda_scores, naive):
    _, scores = fixture
    cpu, got = scores[naive], cuda_scores[naive]
    assert cpu["tokens"] == got["tokens"]
    worst = max(abs(a - b) for a, b in zip(cpu["logprobs"], got["logprobs"]))
    assert worst < 1e-4, "max |cuda - cpu| logprob %.3g" % worst


@pytest.fixture(scope="module")
def metal_scores(fixture, tmp_path_factory):
    # both forms on the Apple GPU: the whole model on the device (the route line's layers), so a backend that
    # declined it and scored on the CPU would match trivially
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    caps = json.loads(subprocess.run([str(exe), "--caps"], stdout=subprocess.PIPE).stdout)
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("no Metal backend")
    model, _ = fixture
    d = tmp_path_factory.mktemp("ds2metal")
    out = {}
    for naive in (False, True):
        score = _score(exe, model, d / ("metal-%s.json" % naive), naive, gpu="99", route=True)
        route = score["route_line"]
        assert route["backend"] == "metal" and route["gpu_layers"] == route["layers"], route
        assert not route.get("fallback"), route
        out[naive] = score
    return out


@pytest.mark.parametrize("naive", [False, True], ids=["absorbed", "naive"])
def test_metal_matches_the_publishers_math(fixture, metal_scores, naive):
    # the independent reference above is the anchor; the CPU's bound
    model, _ = fixture
    kv, w = load(model)
    got = metal_scores[naive]
    ref = reference_logprobs(kv, w, got["tokens"])
    worst = max(abs(a - b) for a, b in zip(got["logprobs"], ref))
    assert worst < 5e-4, "max |metal - reference| logprob %.3g" % worst


@pytest.mark.parametrize("naive", [False, True], ids=["absorbed", "naive"])
def test_metal_equals_the_cpu(fixture, metal_scores, naive):
    _, scores = fixture
    cpu, got = scores[naive], metal_scores[naive]
    assert cpu["tokens"] == got["tokens"]
    worst = max(abs(a - b) for a, b in zip(cpu["logprobs"], got["logprobs"]))
    assert worst < 1e-4, "max |metal - cpu| logprob %.3g" % worst


def test_metal_prefill_and_decode_in_both_forms(fixture):
    # a prompt past a 64-row chunk (the device's batched prefill) and then decode steps, in both forms, on the Apple
    # GPU: the greedy text is the CPU's, and the load names the device with every layer on it
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    caps = json.loads(subprocess.run([str(exe), "--caps"], stdout=subprocess.PIPE).stdout)
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("no Metal backend")
    model, _ = fixture
    for naive in (False, True):
        env = dict(os.environ, RUNNER_MLA_NAIVE="1" if naive else "0", RUNNER_GPU_FALLBACK="fail")
        text = {}
        for gpu in ("off", "99"):
            p = subprocess.run([str(exe), "-m", str(model), "--gpu", gpu, "-t", "2", "-c", "256", "-p", LONG,
                                "-n", "12", "--temp", "0"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            err = p.stderr.decode(errors="replace")
            assert p.returncode == 0, err[-2000:]
            if gpu == "99":
                assert "gpu: Metal backend on" in err and "using CPU" not in err, err[-2000:]
            text[gpu] = p.stdout
        assert text["99"] == text["off"], (naive, text)


def test_a_full_batch_prefill_in_both_forms(fixture):
    # a prompt prefill feeds forwards of the scratch's full batch (n_batch
    # rows): the absorbed form once computed kv_b's width from its 576-wide
    # head, put qa and qr past the MLA scratch whenever a forward carried more
    # than about half the batch, and aborted on glibc's heap check here
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    model, _ = fixture
    out = {}
    for naive in (False, True):
        env = dict(os.environ, RUNNER_MLA_NAIVE="1" if naive else "0")
        p = subprocess.run([str(exe), "-m", str(model), "--gpu", "off", "-t", "2", "-c", "256", "-p", LONG,
                            "-n", "8", "--temp", "0"], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE)
        err = p.stderr.decode(errors="replace")
        assert p.returncode == 0, err[-2000:]
        assert re.search(r"prompt: (\d+) tok", err) and int(re.search(r"prompt: (\d+) tok", err).group(1)) > 128, err
        out[naive] = p.stdout
    assert out[False] == out[True]


def test_the_family_template_and_refusals(fixture):
    model, _ = fixture
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    info = subprocess.run([str(exe), "--info", "adapter", "-m", str(model)], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE)
    rec = json.loads(info.stdout)
    assert rec["architecture"] == "deepseek2"
    # serving answers for the naive form a load with an adapter takes (tests/test_lora_deepseek2.py)
    assert rec["adapter_serving"]["supported"] is True, rec
    assert rec["training"]["supported"] is False and "latent" in rec["training"]["reason"]


def test_the_absorbed_cache_is_one_table(fixture):
    # R3.31: the absorbed form's V is its K row ([k_pe | latent]; the output
    # reads V's latent slice), so its cache is one 24-wide table, not a K table
    # and a V copy beside it (twice the bytes until then). The naive form keeps
    # its K and padded-V tables of every head.
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    model, _ = fixture
    kv = load(model)[0]
    n_layer, ctx = kv["deepseek2.block_count"], 16384
    r, rd = kv["deepseek2.attention.kv_lora_rank"], kv["deepseek2.rope.dimension_count"]
    n_head, qk = kv["deepseek2.attention.head_count"], kv["deepseek2.attention.key_length"]
    got = {}
    for naive in (False, True):
        env = dict(os.environ, RUNNER_MLA_NAIVE="1" if naive else "0")
        p = subprocess.run([str(exe), "-m", str(model), "--gpu", "off", "-t", "2", "-c", str(ctx), "-p", TEXT,
                            "-n", "1", "-v"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        err = p.stderr.decode(errors="replace")
        assert p.returncode == 0, err[-2000:]
        got[naive] = (re.search(r"^kv cache\s+([0-9.]+) MB", err, re.M).group(1),
                      "one table: V reads the K row" in err)
    assert got[False] == ("%.1f" % (n_layer * ctx * (r + rd) * 2 / 1e6), True), got
    assert got[True] == ("%.1f" % (n_layer * ctx * n_head * qk * 2 * 2 / 1e6), False), got


@pytest.fixture(scope="module")
def metal_mla_wide(tmp_path_factory):
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    caps = json.loads(subprocess.check_output([exe, "--caps"]))
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("no Metal backend")
    model = tmp_path_factory.mktemp("mla") / "wide.gguf"
    subprocess.run([sys.executable, ROOT / "scripts" / "make-test-model.py", "--arch", "deepseek2",
                    "--mla-wide", model], check=True, stdout=subprocess.DEVNULL)
    return exe, model


@pytest.mark.parametrize("naive", [False, True], ids=["absorbed", "naive"])
def test_metal_mla_grow_and_handoff(metal_mla_wide, naive):
    """Cover 576-wide shared KV and 192-wide per-head KV, including a failed grow after prefill."""
    exe, model = metal_mla_wide

    def generate(gpu, step, fail_at=None):
        env = dict(os.environ, RUNNER_MLA_NAIVE=str(int(naive)), RUNNER_TEST_METAL_KV_STEP=str(step))
        if fail_at:
            env["RUNNER_TEST_METAL_KV_GROW_FAILS_AT"] = str(fail_at)
            env.pop("RUNNER_GPU_FALLBACK", None)
        elif gpu != "off":
            env["RUNNER_GPU_FALLBACK"] = "fail"
        p = subprocess.run([exe, "-m", model, "--gpu", gpu, "-c", "256", "-b", "32", "-p", LONG,
                            "-n", "24", "--temp", "0"], env=env, capture_output=True, timeout=180)
        err = p.stderr.decode(errors="replace")
        assert p.returncode == 0 and p.stdout, err[-1200:]
        if gpu != "off":
            assert "gpu: Metal backend" in err, err[-1200:]
        return p.stdout, err

    cpu, _ = generate("off", 256)
    whole, _ = generate("99", 256)
    grown, err = generate("99", 16)
    assert whole == grown == cpu
    assert "the KV cache grew" in err
    prompt = int(re.search(r"prompt: (\d+) tok", err).group(1))
    over = (prompt + 15) // 16 * 16 + 16
    handoff, err = generate("99", 16, over)
    assert "rows does not fit" in err and "continuing on the CPU" in err, err[-1200:]
    assert handoff == cpu


def test_metal_mla_charges_only_one_shared_table(metal_mla_wide):
    # 256 more rows * 2 layers * 576 floats at f16 = 589824 bytes.
    # This fits 1 MiB with the allocator's margin. Counting V twice fails.
    exe, model = metal_mla_wide
    env = dict(os.environ, RUNNER_MLA_NAIVE="0", RUNNER_TEST_METAL_KV_STEP="256",
               RUNNER_TEST_RAM_AVAILABLE_MB="1", RUNNER_GPU_FALLBACK="fail")
    p = subprocess.run([exe, "-m", model, "--gpu", "99", "-c", "512", "-b", "32",
                        "-p", "the quick brown fox " * 12, "-n", "2", "--temp", "0"],
                       env=env, capture_output=True, timeout=180)
    err = p.stderr.decode(errors="replace")
    assert p.returncode == 0 and "gpu: Metal backend" in err, err[-1200:]
    assert "the KV cache grew 1 time, to 512 of 512 rows" in err, err[-1200:]
