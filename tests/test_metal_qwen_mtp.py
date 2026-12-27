"""Qwen NextN/MTP draft consumption on Metal, on generated fixtures: the head embedded in the model file, and the same
head as an external companion (--draft mtp:FILE). Each generator draws the trunk identically with and without the
head, so the MTP fixture is its plain twin's companion (the published Flash Next and Qwen3.8 27B companions are such
files: the block at index n_layer, the embedding and LM head beside it).

Two routes. The Qwen4 products route (qwen4exp, as Flash Next runs): the host runs the graph, Metal the projections,
attention and DeltaNet, and the head runs there as the host's head with its products and its block's attention on
Metal. The whole-model route (qwen35, qwen35moe and a llama block): the trunk whole on the device and the head's block
run by the same layer encoder over its own KV region (gpu_mtp_*). The engine's mtp-head line counts the head's work
where it happens (Metal, or the host for a declined product such as a host expert; the device head's runs, rows and
failures beside the host head's, none), so a head that fell to the host is never claimed as the device's.

Checked on both routes: drafts never change greedy output and are driven at widths 1 to 4 (chained steps), rejected
drafts rolled back; draft rows against the CPU head's (RUNNER_MTP_DUMP), the companion's byte for byte the embedded
head's, with distinct head norms so a swapped norm shows; a failed head run counted and harmless; a second prompt and
a reused prefix (the head reset onto it) in one server, and two slots drafting at once; the fit charging the head's KV
region and, on the device, exactly the buffers the load allocates. On the whole-model route also: crafted companions
whose drafts the target accepts, whole rounds and first drafts only, with the CPU head's counts; drafting across KV
grows; a partial split never claiming the device head; and a trunk adapter beside the head (the adapted text with and
without drafts, the adapter never reaching the head's block), with training covering the backbone alone.
"""
import json
import os
import platform
import re
import struct
import subprocess
import sys
import threading
import urllib.request

import pytest

from test_qwen4_qsa import ROOT, make, run  # noqa: F401

sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from harness import RunnerServer  # noqa: E402

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0] or 0) < 15,
    reason="the Metal routes these drafts run on require macOS 15 or later",
)

PROMPT = "hello world one two three four five six seven eight nine ten hello world one two"
GEN = ("-p", PROMPT, "-n", "16", "--temp", "0", "-c", "128", "-b", "8", "-t", "2")


@pytest.fixture(autouse=True)
def clear_metal_override(monkeypatch):
    monkeypatch.delenv("RUNNER_QWEN4_METAL", raising=False)


@pytest.fixture(scope="module")
def q4(tmp_path_factory):
    d = tmp_path_factory.mktemp("q4mtp")
    return {"full": make(d / "full.gguf", QWEN4EXP_TEST_MTP="1"), "trunk": make(d / "trunk.gguf"), "dir": d}


def _source(q4, source):
    """The model and draft arguments of one head source: embedded, or the MTP file as the trunk's companion."""
    if source == "embedded":
        return q4["full"], ("--draft", "mtp")
    return q4["trunk"], ("--draft", f"mtp:{q4['full']}")


def _spec(err):
    for line in err.splitlines():
        if line.startswith("spec:"):
            parts = line.replace(",", " ").split()
            return int(parts[1]), int(parts[3]), int(parts[5])
    raise AssertionError(err[-800:])


def _head_counts(drafted, accepted, lookup_drafted, lookup_accepted):
    """These unconstrained MTP requests can also draft from repeated text by lookup."""
    assert 0 <= lookup_accepted <= lookup_drafted
    proposed = drafted - lookup_drafted
    kept = accepted - lookup_accepted
    assert proposed > 0 and 0 <= kept <= proposed
    return proposed, kept


def _mtp_counts(err):
    _, drafted, accepted = _spec(err)
    lookup = re.search(r"^spec: .*?, lookup (\d+)/(\d+),", err, re.MULTILINE)
    assert lookup, err[-800:]
    return _head_counts(drafted, accepted, int(lookup[2]), int(lookup[1]))


def _head(err):
    """The products route's mtp-head line: (projections on Metal, on the host, attention on Metal, on the host)."""
    return _head_line(err)[2:]


def _head_line(err):
    """The products route's mtp-head counts: (runs, failed, projections on Metal, on the host, attention on Metal,
    on the host)."""
    for line in err.splitlines():
        if line.startswith("mtp-head: Qwen4 products route:"):
            return tuple(int(w) for w in line.replace(",", " ").replace(";", " ").split() if w.isdigit())
    raise AssertionError(err[-800:])


def _dump(path):
    rows = []
    for line in path.read_text().splitlines():
        f = line.split()
        rows.append((f[0], int(f[2]), int(f[4]), float(f[5]), float(f[7]), float(f[9])))
    return rows


@pytest.mark.parametrize("k", ["1", "2", "4"])
@pytest.mark.parametrize("source", ["embedded", "external"])
def test_qwen4_head_drafts_on_metal(runner_bin, q4, source, k):
    model, draft = _source(q4, source)
    rc, plain, err = run(runner_bin, model, *GEN)
    assert rc == 0 and "Qwen4 Metal projections active" in err, err[-800:]
    rc, cpu, err = run(runner_bin, model, *GEN, "--gpu", "off")
    assert rc == 0 and cpu == plain, err[-800:]
    rc, got, err = run(runner_bin, model, *GEN, *draft, "--draft-k", k)
    assert rc == 0 and "Qwen4 Metal projections active" in err, err[-800:]
    assert got == plain, "the head must only propose, never decide"
    assert "mtp: drafting from the model's NextN head" in err, err[-800:]
    rounds, drafted, accepted = _spec(err)
    assert rounds > 0 and 0 < drafted <= rounds * int(k) and accepted <= drafted
    runs, failed, metal_proj, host_proj, metal_attn, host_attn = _head_line(err)
    assert runs >= drafted and failed == 0, err[-400:]
    assert metal_proj > 0 and host_proj == 0 and metal_attn > 0 and host_attn == 0, err[-400:]


def test_qwen4_metal_head_rows_are_the_cpu_heads(runner_bin, q4):
    d = q4["dir"]
    dumps = {}
    for source in ("embedded", "external"):
        model, draft = _source(q4, source)
        for where, extra in (("metal", ()), ("cpu", ("--gpu", "off"))):
            path = d / f"dump-{source}-{where}.txt"
            path.unlink(missing_ok=True)
            rc, _, err = run(runner_bin, model, *GEN, *draft, "--draft-k", "2", *extra, RUNNER_MTP_DUMP=path)
            assert rc == 0, err[-800:]
            dumps[source, where] = path
    # the companion's head is the embedded head's, row for row and bit for bit (the hash covers the whole row)
    assert dumps["embedded", "metal"].read_bytes() == dumps["external", "metal"].read_bytes()
    metal, cpu = _dump(dumps["embedded", "metal"]), _dump(dumps["embedded", "cpu"])
    assert len(metal) == len(cpu) > 4 and any(r[0] == "step" for r in metal)
    for a, b in zip(metal, cpu):
        assert a[:3] == b[:3], (a, b)   # kind, position, argmax
        assert abs(a[3] - b[3]) <= 1e-4 and abs(a[4] - b[4]) <= 1e-4, (a, b)
        assert abs(a[5] - b[5]) <= 1e-2 * max(1.0, abs(b[5])), (a, b)


def test_qwen4_head_experts_on_the_host_are_counted_there(runner_bin, q4):
    model, draft = _source(q4, "external")
    rc, plain, err = run(runner_bin, model, *GEN)
    assert rc == 0, err[-800:]
    rc, got, err = run(runner_bin, model, *GEN, *draft, "--draft-k", "2", "--cpu-moe")
    assert rc == 0 and got == plain, err[-800:]
    metal_proj, host_proj, metal_attn, host_attn = _head(err)
    assert metal_proj > 0 and host_proj > 0 and metal_attn > 0 and host_attn == 0, err[-400:]


def _complete(srv, prompt):
    body = json.dumps({"prompt": prompt, "max_tokens": 12, "temperature": 0, "seed": 1}).encode()
    req = urllib.request.Request(srv.base_url + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)


def test_qwen4_head_serves_repeated_prompts(runner_bin, q4):
    """Requests in one process, the second sharing the first's prefix and the third repeating the first: the head is
    reset onto each kept prefix and still never changes the text."""
    model, draft = _source(q4, "external")
    prompts = [PROMPT, PROMPT[:30] + " seven eight", PROMPT]
    env = {"RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"}
    common = ["-t", "2", "-b", "8"]
    with RunnerServer(runner_bin, model, ctx=128, extra_args=common, env=env) as srv:
        plain = [_complete(srv, p)["choices"] for p in prompts]
    with RunnerServer(runner_bin, model, ctx=128, extra_args=common + [*draft, "--draft-k", "2"], env=env) as srv:
        got = [_complete(srv, p) for p in prompts]
    assert [g["choices"] for g in got] == plain
    for g in got:
        spec = g["runner_telemetry"]["speculation"]
        assert spec["source"] == "mtp" and spec["drafted"] > 0, g["runner_telemetry"]


def test_qwen4_fit_charges_the_head_where_it_binds(runner_bin, q4):
    def fit(model, *extra):
        rc, out, err = run(runner_bin, model, "--info", "fit", "--format", "json", "-c", "128", "-b", "8", "-t", "2",
                           *extra)
        assert rc == 0, err[-800:]
        return json.loads(out)
    none = fit(q4["full"])
    for model, draft in (_source(q4, "embedded"), _source(q4, "external")):
        got = fit(model, *draft)
        assert got["verdict"]["code"] == none["verdict"]["code"] == "fits", got["verdict"]
        assert got["estimate"]["kv_flat_bytes"]["f16"] > none["estimate"]["kv_flat_bytes"]["f16"]
        assert got["plans"]["host"]["required_host_bytes"] > none["plans"]["host"]["required_host_bytes"]


# ---- the whole-model Metal device head (qwen35, qwen35moe and a llama block) -------------------------------------
# The trunk whole on the device and the head's block, index n_layer, run by the same layer encoder over its own KV
# region (gpu_mtp_*); the mtp-head line counts the device head's runs and rows. Every family embedded and external.

sys.path.insert(0, str(ROOT / "scripts"))
FAMILIES = ["qwen35", "qwen35moe", "llama"]
WGEN = ("-n", "40", "--temp", "0", "-t", "2")


def _gen_family(d, family, mtp):
    out = d / f"{family}-{'mtp' if mtp else 'trunk'}.gguf"
    if family == "llama":
        args = ["--mtp-layers", "1"] if mtp else []
        subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", *args, str(out)], check=True,
                       cwd=ROOT, stdout=subprocess.DEVNULL)
    else:
        env = dict(os.environ, **({"ORNITH_TEST_MTP": "1"} if mtp else {"ORNITH_TEST_TRUNK": "1"}),
                   **({"ORNITH_TEST_MOE": "1"} if family == "qwen35moe" else {}))
        subprocess.run([sys.executable, ROOT / "scripts/make-test-ornith.py", str(out)], check=True, cwd=ROOT,
                       env=env, stdout=subprocess.DEVNULL)
    return out


def _f32_tensors(path):
    """A fixture's metadata (one opaque span and its count) and its F32 tensors as lists."""
    import io
    import math
    from gguf_fixture import read_header
    raw = path.read_bytes()
    kv, ts, end = read_header(io.BytesIO(raw))
    meta_end = end - sum(8 + len(n.encode()) + 4 + 8 * len(d) + 4 + 8 for n, d, t, o in ts)
    data = (end + 31) // 32 * 32
    tensors = {}
    for name, dims, typ, off in ts:
        assert typ == 0, (name, typ)
        n = math.prod(dims)
        tensors[name] = (list(dims), list(struct.unpack(f"<{n}f", raw[data + off:data + off + 4 * n])))
    return dict(kv), raw[24:meta_end], struct.unpack("<Q", raw[16:24])[0], tensors


def _write_f32(dst, meta, n_kv, t):
    from gguf_fixture import write_gguf
    write_gguf(dst, [(n, dims, struct.pack(f"<{len(v)}f", *v), 0) for n, (dims, v) in t.items()], [meta],
               announce=False)
    with open(dst, "r+b") as f:
        f.seek(16)
        f.write(struct.pack("<Q", n_kv))
    return dst


def _norms_head(src, dst):
    """The MTP file with its head's three norms (enorm, hnorm, the head norm) distinct and away from one, as the
    published heads' are and the generated ones (all ones, like the output norm) are not: a norm swapped or replaced
    moves the head's logits"""
    kv, meta, n_kv, t = _f32_tensors(src)
    blk = kv[kv["general.architecture"] + ".block_count"] - 1
    for i, name in enumerate(("enorm", "hnorm", "shared_head_norm")):
        vals = t[f"blk.{blk}.nextn.{name}.weight"][1]
        vals[:] = [0.6 + 0.8 * (((j * 7 + i * 13) % 17) / 16.0) for j in range(len(vals))]
    return _write_f32(dst, meta, n_kv, t)


def _craft_head(src, dst, token, partial):
    """The MTP file `src` with a head that drafts `token` whenever its pair's token is `token`: the residual's dim 0
    after eh_proj is the sum of |enorm(embed(token))| for that token (every projection writing the residual has its
    row 0 cleared), the head norm keeps dim 0 alone and an LM head of its own maps dim 0 to `token`. `partial`: a
    chained step's h (the head's own hidden, dim 0 alone) pulls dim 0 below zero, so a round's first draft is the
    token and the rest are not -- partly accepted rounds. The trunk's tensors are untouched."""
    import math
    kv, meta, n_kv, t = _f32_tensors(src)
    blk = kv[kv["general.architecture"] + ".block_count"] - 1
    (E, V), table = t["token_embd.weight"]
    e = [table[token * E + j] * t[f"blk.{blk}.nextn.enorm.weight"][1][j] for j in range(E)]
    row = [math.copysign(1.0, v) if v else 0.0 for v in e] + [0.0] * E
    if partial:
        rms = math.sqrt(sum(v * v for v in e) / E)
        row[E] = -2.0 * sum(abs(v) for v in e) / rms / math.sqrt(E)
    t[f"blk.{blk}.nextn.eh_proj.weight"][1][0:2 * E] = row
    for name, (dims, vals) in t.items():
        if not name.startswith(f"blk.{blk}."):
            continue
        if name.endswith(("attn_output.weight", "ffn_down.weight", "ffn_down_shexp.weight")):
            vals[0:dims[0]] = [0.0] * dims[0]
        elif name.endswith("ffn_down_exps.weight"):
            for x in range(dims[2]):
                vals[x * dims[0] * dims[1]:x * dims[0] * dims[1] + dims[0]] = [0.0] * dims[0]
    t[f"blk.{blk}.nextn.shared_head_norm.weight"][1][:] = [1.0] + [0.0] * (E - 1)
    head = [0.0] * (E * V)
    head[token * E] = 1.0
    t[f"blk.{blk}.nextn.shared_head_head.weight"] = ([E, V], head)
    return _write_f32(dst, meta, n_kv, t)


def _wrun(runner_bin, *args, env=None):
    p = subprocess.run([str(runner_bin), *map(str, args)], cwd=ROOT, capture_output=True, timeout=300,
                       env=dict(os.environ, **(env or {})))
    return p.returncode, p.stdout, p.stderr.decode(errors="replace")


@pytest.fixture(scope="module")
def whole(tmp_path_factory, runner_bin):
    d = tmp_path_factory.mktemp("wmtp")
    out = {}
    for family in FAMILIES:
        mtp, trunk = _gen_family(d, family, True), _gen_family(d, family, False)
        # the token the target repeats after "hello": the head crafted below drafts it
        rc, text, err = _wrun(runner_bin, "-m", trunk, "-p", "hello", "-n", "30", "--temp", "0", "-t", "2",
                              "--gpu", "off")
        assert rc == 0, err[-600:]
        rc, sc, err = _wrun(runner_bin, "-m", trunk, "--score", "-p", text.decode(), "--gpu", "off", "-t", "2")
        assert rc == 0, err[-600:]
        tail = json.loads(sc)["tokens"][-8:]
        token = max(set(tail), key=tail.count)
        out[family] = {"mtp": mtp, "trunk": trunk, "norms": _norms_head(mtp, d / f"{family}-norms.gguf"),
                       "accept": _craft_head(mtp, d / f"{family}-accept.gguf", token, False),
                       "partial": _craft_head(mtp, d / f"{family}-partial.gguf", token, True)}
    out["dir"] = d
    return out


def _wsource(whole, family, source, head="mtp"):
    f = whole[family]
    if source == "embedded":
        return f[head], ("--draft", "mtp")
    return f["trunk"], ("--draft", f"mtp:{f[head]}")


def _device_head(err):
    """The device head's mtp-head counts: (runs, rows, failed, host head runs, host head failed)."""
    for line in err.splitlines():
        if line.startswith("mtp-head: Metal device head:"):
            return tuple(int(w) for w in line.replace(",", " ").replace(";", " ").split() if w.isdigit())
    raise AssertionError(err[-800:])


@pytest.mark.parametrize("k", ["1", "4"])
@pytest.mark.parametrize("source", ["embedded", "external"])
@pytest.mark.parametrize("family", FAMILIES)
def test_device_head_drafts_with_the_trunk_on_metal(runner_bin, whole, family, source, k):
    model, draft = _wsource(whole, family, source)
    prompt = ("-p", "hello there hello there friend hello there")
    rc, plain, err = _wrun(runner_bin, "-m", model, *prompt, *WGEN)
    assert rc == 0 and "Metal backend" in err, err[-800:]
    rc, cpu, err = _wrun(runner_bin, "-m", model, *prompt, *WGEN, "--gpu", "off")
    assert rc == 0 and cpu == plain, err[-800:]
    rc, got, err = _wrun(runner_bin, "-m", model, *prompt, *WGEN, *draft, "--draft-k", k,
                         env={"RUNNER_DEBUG_ROUTE": "1"})
    assert rc == 0 and got == plain, err[-800:]
    routes = [line for line in err.splitlines() if line.startswith("route: ")]
    assert routes and all("backend=metal" in r and "draft=mtp" in r for r in routes), routes[:3]
    rounds, drafted, accepted = _spec(err)
    # The random head proposes rejected drafts even when lookup supplies accepted ones.
    assert rounds > 0 and 0 < drafted <= rounds * int(k) and drafted - accepted > 0
    runs, rows, failed, host_runs, host_failed = _device_head(err)
    head_drafted, head_accepted = _mtp_counts(err)
    assert head_accepted < head_drafted
    assert runs >= head_drafted and rows >= runs and failed == host_runs == host_failed == 0, err[-400:]


@pytest.mark.parametrize("head", ["mtp", "norms"])
@pytest.mark.parametrize("family", FAMILIES)
def test_device_head_rows_are_the_cpu_heads(runner_bin, whole, family, head):
    d = whole["dir"]
    dumps = {}
    for source in ("embedded", "external"):
        model, draft = _wsource(whole, family, source, head=head)
        for where, extra in (("metal", ()), ("cpu", ("--gpu", "off"))):
            path = d / f"dump-{family}-{head}-{source}-{where}.txt"
            path.unlink(missing_ok=True)
            rc, _, err = _wrun(runner_bin, "-m", model, "-p", "hello there friend", *WGEN, *draft, "--draft-k", "2",
                               *extra, env={"RUNNER_MTP_DUMP": str(path)})
            assert rc == 0, err[-800:]
            dumps[source, where] = path
    assert dumps["embedded", "metal"].read_bytes() == dumps["external", "metal"].read_bytes()
    metal, cpu = _dump(dumps["embedded", "metal"]), _dump(dumps["embedded", "cpu"])
    assert len(metal) == len(cpu) > 8 and any(r[0] == "step" for r in metal)
    for a, b in zip(metal, cpu):
        assert a[:3] == b[:3], (a, b)
        assert abs(a[3] - b[3]) <= 1e-3 and abs(a[4] - b[4]) <= 1e-3, (a, b)
        assert abs(a[5] - b[5]) <= 1e-2 * max(1.0, abs(b[5])), (a, b)


@pytest.mark.parametrize("source", ["embedded", "external"])
@pytest.mark.parametrize("mode", ["accept", "partial"])
@pytest.mark.parametrize("family", FAMILIES)
def test_device_head_accepted_drafts(runner_bin, whole, family, mode, source):
    """Drafts the target accepts, all of a round (accept) or its first only (partial: the rest rejected and the
    verify rolled back past the accepted row): the same rounds and counts as the CPU head, the same text."""
    model, draft = _wsource(whole, family, source, head=mode)
    args = ("-m", model, "-p", "oh hello", *WGEN)
    rc, plain, err = _wrun(runner_bin, *args)
    assert rc == 0, err[-800:]
    rc, got, err = _wrun(runner_bin, *args, *draft, "--draft-k", "3")
    assert rc == 0 and got == plain, err[-800:]
    rc, cpu, cerr = _wrun(runner_bin, *args, *draft, "--draft-k", "3", "--gpu", "off")
    assert rc == 0 and cpu == plain, cerr[-800:]
    stats = _spec(err)
    assert stats == _spec(cerr), (stats, _spec(cerr))
    rounds, drafted, accepted = stats
    head_drafted, head_accepted = _mtp_counts(err)
    assert (head_drafted, head_accepted) == _mtp_counts(cerr)
    if mode == "accept":
        assert head_accepted == head_drafted
        assert accepted == drafted > 0
    else:
        assert 0 < accepted < drafted and accepted >= rounds - 1
        assert 0 < head_accepted < head_drafted
    assert _device_head(err)[0] >= head_drafted


@pytest.mark.parametrize("family", FAMILIES)
def test_device_head_serves_a_second_prompt(runner_bin, whole, family):
    """One server: a prompt whose drafts are partly accepted, one whose head drafts are all rejected, then the first again
    (the head reset onto each prompt's kept prefix): the text without drafts, every request drafting."""
    model, draft = _wsource(whole, family, "external", head="partial")
    prompts = ["oh hello", "the quick brown fox", "oh hello"]
    common = ["-t", "2"]
    with RunnerServer(runner_bin, model, ctx=256, extra_args=common) as srv:
        plain = [_complete(srv, p)["choices"] for p in prompts]
    with RunnerServer(runner_bin, model, ctx=256, extra_args=common + [*draft, "--draft-k", "3"]) as srv:
        got = [_complete(srv, p) for p in prompts]
    assert [g["choices"] for g in got] == plain
    specs = [g["runner_telemetry"]["speculation"] for g in got]
    assert all(s["source"] == "mtp" and s["drafted"] > 0 for s in specs), specs
    assert specs[2]["accepted"] == specs[0]["accepted"], specs
    heads = [_head_counts(s["drafted"], s["accepted"], s["lookup_drafted"], s["lookup_accepted"]) for s in specs]
    assert heads[0][1] > 0 and heads[1][1] == 0 and heads[2] == heads[0], specs


@pytest.mark.parametrize("family", FAMILIES)
def test_device_head_drafts_across_kv_grows(runner_bin, whole, family):
    model, draft = _wsource(whole, family, "embedded")
    env = {"RUNNER_TEST_METAL_KV_STEP": "8", "RUNNER_DEBUG_ROUTE": "1"}
    args = ("-m", model, "-p", "hello there", "-n", "60", "--temp", "0", "-t", "2")
    rc, plain, err = _wrun(runner_bin, *args, env=env)
    assert rc == 0, err[-800:]
    rc, got, err = _wrun(runner_bin, *args, *draft, "--draft-k", "4", env=env)
    assert rc == 0 and got == plain, err[-800:]
    assert "backend=cpu" not in err and _device_head(err)[0] > 0, err[-800:]


@pytest.mark.parametrize("family", ["qwen35", "qwen35moe"])
def test_trunk_lora_drafting_and_head_training_stay_apart(runner_bin, whole, family, tmp_path):
    """A trunk adapter on the device beside the device head: the adapted text with and without drafts (the adapter
    never reaches the head's block, on the CPU or here). Training covers the backbone alone: with the head bound, the
    trained adapter holds no tensor of the head's block, so the head is drafted from and never trained."""
    f = whole[family]
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(f["trunk"]), str(tmp_path / "lora")],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    lora = ("--lora", tmp_path / "lora.full.gguf", "--lora-scale", "8")
    for source in ("embedded", "external"):
        model, draft = _wsource(whole, family, source)
        args = ("-m", model, "-p", "hello there friend", *WGEN)
        rc, base, err = _wrun(runner_bin, *args)
        assert rc == 0, err[-800:]
        rc, adapted, err = _wrun(runner_bin, *args, *lora)
        assert rc == 0 and "adapter on device" in err and adapted != base, err[-800:]
        rc, got, err = _wrun(runner_bin, *args, *lora, *draft, "--draft-k", "2")
        assert rc == 0 and got == adapted and _device_head(err)[0] > 0, err[-800:]
        rc, cpu, err = _wrun(runner_bin, *args, *lora, "--gpu", "off")
        assert rc == 0 and cpu == adapted, err[-800:]
    rows = tmp_path / "rows.jsonl"
    rows.write_text('{"prompt": "hello there", "completion": " friend"}\n')
    out = tmp_path / "trained.gguf"
    rc, _, err = _wrun(runner_bin, "-m", f["mtp"], "--train", rows, "--train-steps", "1", "--lora-rank", "2",
                       "--gpu", "off", "-t", "2", "--train-out", out, "--draft", "mtp")
    assert rc == 0, err[-800:]
    from gguf_fixture import read_header
    import io
    _, ts, _ = read_header(io.BytesIO(out.read_bytes()))
    blocks = {int(n.split(".")[1]) for n, *_ in ts if n.startswith("blk.")}
    assert blocks and max(blocks) < 4, sorted(blocks)   # the backbone's four blocks; the head's is block 4


def test_a_split_keeps_the_head_off_the_device(runner_bin, whole):
    """No partial split claims the device head: qwen35 refuses one on Metal (the whole model and its head on the CPU),
    and a companion's separate mapping takes a full offload only (the same)."""
    cases = [(family, source, "2") for family in ("qwen35", "qwen35moe") for source in ("embedded", "external")]
    for family, source, cap in [*cases, ("llama", "external", "1")]:
        model, draft = _wsource(whole, family, source)
        args = ("-m", model, "--gpu-layers", cap, *draft)
        rc, got, err = _wrun(runner_bin, *args, "-p", "hello there", *WGEN, env={"RUNNER_DEBUG_VRAM": "1"})
        assert "Metal MTP head workspace:" not in err, err[-800:]
        assert rc == 0, err[-800:]
        rounds, drafted, _ = _spec(err)
        assert drafted > 0 and "mtp-head: host" in err and "Metal device head" not in err, err[-800:]
        rc, out, err = _wrun(runner_bin, *args, "-c", "256", "--parallel", "2", "--info", "fit", "--format", "json")
        assert rc == 0, err[-800:]
        assert "metal_mtp_workspace_bytes" not in json.loads(out)["estimate"], (family, source)



@pytest.mark.parametrize("family", FAMILIES)
def test_device_fit_charges_the_head_region(runner_bin, whole, family):
    def fit(*args):
        rc, out, err = _wrun(runner_bin, *args, "--info", "fit", "--format", "json", "-c", "256", "-t", "2")
        assert rc == 0, err[-800:]
        return json.loads(out)
    f = whole[family]
    none = fit("-m", f["mtp"])
    for got in (fit("-m", f["mtp"], "--draft", "mtp"), fit("-m", f["trunk"], "--draft", f"mtp:{f['mtp']}")):
        assert got["verdict"]["code"] == none["verdict"]["code"] == "fits"
        assert got["estimate"]["kv_flat_bytes"]["f16"] > none["estimate"]["kv_flat_bytes"]["f16"]


# ---- failures, concurrent streams, reused prefixes, the fit's account and the adapter verdict ---------------------

@pytest.mark.parametrize("route", ["products", "device"])
def test_a_failed_head_run_is_counted_and_changes_nothing(runner_bin, q4, whole, route):
    """RUNNER_TEST_MTP_HEAD_FAIL=3: the head's third run fails before its work. Its drafts stop for the round, the
    text is the target's, and the line counts the failure beside the host's share (none)."""
    if route == "products":
        model, draft = _source(q4, "external")
        args = (runner_bin, model, *GEN)
        rc, plain, err = run(*args)
        rc2, got, err = run(*args, *draft, "--draft-k", "2", RUNNER_TEST_MTP_HEAD_FAIL="3")
        assert rc == rc2 == 0 and got == plain, err[-800:]
        runs, failed, metal_proj, host_proj, metal_attn, host_attn = _head_line(err)
        assert failed == 1 and runs > 0 and metal_proj > 0 and host_proj == 0 and host_attn == 0, err[-400:]
    else:
        model, draft = _wsource(whole, "qwen35", "external")
        args = ("-m", model, "-p", "hello there friend", *WGEN)
        rc, plain, err = _wrun(runner_bin, *args)
        rc2, got, err = _wrun(runner_bin, *args, *draft, "--draft-k", "2", env={"RUNNER_TEST_MTP_HEAD_FAIL": "3"})
        assert rc == rc2 == 0 and got == plain, err[-800:]
        runs, rows, failed, host_runs, host_failed = _device_head(err)
        assert failed == 1 and runs > 0 and host_runs == host_failed == 0, err[-400:]
        assert "the MTP head's device run failed" not in err   # the seam fails before the run, as an allocation would
    assert _spec(err)[1] > 0


def _concurrent(srv, prompts):
    out = [None] * len(prompts)

    def one(i):
        out[i] = _complete(srv, prompts[i])
    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


@pytest.mark.parametrize("family", ["qwen35", "qwen35moe", "llama", "qwen4exp"])
def test_two_slots_draft_concurrently(runner_bin, q4, whole, family, tmp_path):
    """Two slots, four requests at once (partly accepted, rejected, and a repeat): each stream drafts alone (the
    server keeps speculative streams out of its decode microbatch), every slot's head on its route, the text the plain
    server gives."""
    if family == "qwen4exp":
        model, draft = _source(q4, "external")
        prompts = [PROMPT, PROMPT[:30] + " seven eight", "hello world one two", PROMPT]
        env, common = {"RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"}, ["-t", "2", "-b", "8"]
    else:
        model, draft = _wsource(whole, family, "external", head="partial")
        prompts = ["oh hello", "the quick brown fox", "hello there", "oh hello"]
        env, common = None, ["-t", "2"]
    with RunnerServer(runner_bin, model, ctx=256, parallel=2, extra_args=common, env=env) as srv:
        plain = [r["choices"] for r in _concurrent(srv, prompts)]
    log = tmp_path / "server.log"
    with RunnerServer(runner_bin, model, ctx=256, parallel=2, extra_args=common + [*draft, "--draft-k", "3"],
                      env=env, log_path=log) as srv:
        got = _concurrent(srv, prompts)
    assert [g["choices"] for g in got] == plain
    specs = [g["runner_telemetry"]["speculation"] for g in got]
    assert all(s["source"] == "mtp" and s["drafted"] > s["accepted"] for s in specs), specs
    text = log.read_text(errors="replace")
    assert "speculative decoding (mtp) runs each stream alone" in text
    heads = [line for line in text.splitlines() if line.startswith("mtp-head: ")]
    assert len(heads) == len(prompts), heads
    if family == "qwen4exp":
        assert all(_head_line(h)[1] == 0 and _head_line(h)[3] == 0 for h in heads), heads
    else:
        assert all(_device_head(h)[0] > 0 and _device_head(h)[2:] == (0, 0, 0) for h in heads), heads
        assert specs[0]["accepted"] > 0 and specs[3]["accepted"] == specs[0]["accepted"], specs


def test_a_reused_prefix_resets_the_head_onto_it(runner_bin, whole, tmp_path):
    """One slot, prompts sharing a long prefix (llama: its KV rows are reused, unlike a recurrent fold's): the head is
    reset onto each kept prefix (model_mtp_reset at a position past zero) and drafts again, the text unchanged."""
    model, draft = _wsource(whole, "llama", "external", head="partial")
    base = "oh hello there my good friend"
    prompts = [base + " oh hello", base + " the quick brown fox", base + " oh hello"]
    with RunnerServer(runner_bin, model, ctx=256, extra_args=["-t", "2"]) as srv:
        plain = [_complete(srv, p)["choices"] for p in prompts]
    log = tmp_path / "server.log"
    with RunnerServer(runner_bin, model, ctx=256, extra_args=["-t", "2", *draft, "--draft-k", "3"],
                      log_path=log) as srv:
        got = [_complete(srv, p) for p in prompts]
    assert [g["choices"] for g in got] == plain
    specs = [g["runner_telemetry"]["speculation"] for g in got]
    assert all(s["drafted"] > 0 for s in specs) and specs[0]["accepted"] > 0 and specs[2]["accepted"] > 0, specs
    cached = [int(w.split()[0]) for w in re.findall(r"\((\d+) cached, ", log.read_text(errors="replace"))]
    assert len(cached) == 3 and cached[0] == 0 and cached[1] > 0 and cached[2] > 0, cached


@pytest.mark.parametrize("source", ["embedded", "external"])
def test_device_head_fit_is_its_allocation(runner_bin, whole, source):
    """The fit's metal_mtp_workspace_bytes is what the load allocates for the head (staging, logits, norms, rows: the
    RUNNER_DEBUG_VRAM line), per slot, and is charged with the block's KV region in the host requirement."""
    model, draft = _wsource(whole, "qwen35moe", source)
    base = ("-m", model, "-c", "256", "-t", "2")
    for parallel in ("1", "2"):
        rc, out, err = _wrun(runner_bin, *base, *draft, "--parallel", parallel, "--info", "fit", "--format", "json")
        assert rc == 0, err[-800:]
        est = json.loads(out)["estimate"]
        rc, out, err = _wrun(runner_bin, *base, "--parallel", parallel, "--info", "fit", "--format", "json")
        assert rc == 0, err[-800:]
        none = json.loads(out)
        assert "metal_mtp_workspace_bytes" not in none["estimate"]
        rc, _, err = _wrun(runner_bin, *base, *draft, "-p", "hi", "-n", "2", "--temp", "0",
                           env={"RUNNER_DEBUG_VRAM": "1"})
        assert rc == 0, err[-800:]
        actual = int(re.search(r"Metal MTP head workspace: (\d+) bytes per slot", err).group(1))
        assert est["metal_mtp_workspace_bytes"] == actual * int(parallel), (est, actual)


@pytest.mark.parametrize("family", FAMILIES + ["qwen4exp"])
def test_info_adapter_answers_for_the_trunk_when_a_head_binds(runner_bin, q4, whole, family):
    """A bound head changes nothing the trunk's adapters do: serving on the device, and (whole-model families)
    training the backbone. Qwen4 training refuses a bound head by name (its trainer reads no MTP), so its training
    verdict there is the command's, not the trunk's: the trunk's is the one without the flag."""
    if family == "qwen4exp":
        def info(model, *extra):
            rc, out, err = run(runner_bin, model, *extra, "--info", "adapter")
            assert rc == 0, err[-800:]
            return json.loads(out)
        f = {"mtp": q4["full"], "trunk": q4["trunk"]}
    else:
        def info(model, *extra):
            rc, out, err = _wrun(runner_bin, "-m", model, *extra, "--info", "adapter")
            assert rc == 0, err[-800:]
            return json.loads(out)
        f = whole[family]
    bare = info(f["mtp"])
    assert bare["adapter_serving"]["supported"] and bare["adapter_serving"]["device_kernels"] == "metal"
    assert bare["training"]["supported"]
    assert info(f["trunk"]) == bare
    for got in (info(f["mtp"], "--draft", "mtp"), info(f["trunk"], "--draft", f"mtp:{f['mtp']}")):
        assert got["adapter_serving"] == bare["adapter_serving"]
        if family == "qwen4exp":
            assert not got["training"]["supported"] and "does not use MTP" in got["training"]["reason"]
        else:
            assert got == bare


def test_moe_head_at_full_tile_capacity(runner_bin, whole, tmp_path):
    """The extra layer needs its own expert slots, including the last row of a full tile."""
    model, draft = _wsource(whole, "qwen35moe", "embedded")
    args = ("-m", model, "-p", "abcde " * 28, "-b", "64", "-c", "512", "-n", "16", "--temp", "0", "-t", "2")
    rc, plain, err = _wrun(runner_bin, *args)
    assert rc == 0, err[-800:]
    trace = tmp_path / "moe.trace"
    rc, got, err = _wrun(runner_bin, *args, *draft, "--draft-k", "4", env={"RUNNER_MOE_TRACE": str(trace)})
    assert rc == 0 and got == plain, err[-800:]
    runs, rows, failed, host, host_failed = _device_head(err)
    assert rows >= 128 and runs > 0 and failed == host == host_failed == 0, err[-800:]
    assert trace.stat().st_size > 0
