"""Check NemoChonk adapter capabilities against loading, serving, training and offline merging.

The m3 fixture has GDP, indexed MQA, dense and routed FFNs and an MTP block.
Use a rank-four adapter on the first GDP query and a control with a zero B matrix, and one on all 31 projections
the engine hooks on the CPU route (each GDP block's attn_q/k/v, attn_gate, attn_output, ssm_alpha, ssm_beta; the
MQA block's attn_q/k/v/output; the dense FFN's up/down; each MoE block's shared expert up/down).

Serving is held three ways: a zero adapter and scale 0 leave the scores bit-equal, every site alone moves them, and
each site served lands where the same pair folded into the weights by --merge-lora lands (the merge requantizes the
folded weights, so within a stated share of the site's own effect; a hook on the wrong buffer lands near or past the
whole effect). Solo and batched scoring agree to the bit, a server's per-request adapter is the --lora one, and a
Metal load applies the adapter on the device.
"""

import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gguf_fixture as gf  # noqa: E402

sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from harness import RunnerServer  # noqa: E402
PROMPT = "hello world, the runner"
CPU = ["-t", "2", "--gpu", "off"]


@pytest.fixture(scope="module")
def fx(tmp_path_factory, runner_bin):
    d = tmp_path_factory.mktemp("nc-lora")
    m3 = ROOT / ("test-nemochonk-m3-bin" + runner_bin.suffix)
    assert m3.is_file(), "build the fixture writer with make test-nemochonk-m3-bin"
    model = d / "nc.gguf"
    subprocess.run(
        [str(m3), "--write-fixture", str(model)], cwd=d, check=True, stdout=subprocess.DEVNULL, timeout=300
    )
    env = dict(os.environ, LORA_ONLY="blk.0.attn_q")
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-lora.py", str(model), str(d / "lq")],
        check=True,
        stdout=subprocess.DEVNULL,
        env=env,
        timeout=300,
    )
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-lora.py", str(model), str(d / "all")],
        check=True,
        stdout=subprocess.DEVNULL,
        env=dict(os.environ, LORA_TARGETS="nemochonk"),
        timeout=300,
    )
    rows = d / "rows.jsonl"
    rows.write_text(json.dumps({"prompt": "the runner", "completion": " trains"}) + "\n")
    return {
        "dir": d,
        "model": model,
        "adapter": d / "lq.adapter.gguf",
        "zero": d / "lq.zero.gguf",
        "all": d / "all.adapter.gguf",
        "all_zero": d / "all.zero.gguf",
        "rows": rows,
    }


# the 31 projections the CPU route hooks on the fixture (blocks 0, 1, 3 GDP; 2 MQA; 0 dense FFN; 2, 3 MoE)
SITES = [f"blk.{b}.{p}" for b in (0, 1, 3) for p in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output",
                                                      "ssm_alpha", "ssm_beta")] + \
        [f"blk.2.{p}" for p in ("attn_q", "attn_k", "attn_v", "attn_output")] + \
        ["blk.0.ffn_up", "blk.0.ffn_down"] + \
        [f"blk.{b}.{p}" for b in (2, 3) for p in ("ffn_up_shexp", "ffn_down_shexp")]


def _run(runner_bin, fx, *args):
    return subprocess.run(
        [runner_bin, "-m", str(fx["model"]), *args, *CPU],
        cwd=ROOT,
        capture_output=True,
        timeout=300,
        check=False,
    )


def _info(runner_bin, fx):
    p = _run(runner_bin, fx, "--info", "adapter")
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    return json.loads(p.stdout)


def _refused(p, reason):
    err = p.stderr.decode(errors="replace")
    assert p.returncode > 0, err[-600:]
    assert reason in err, f"want the verdict's own reason {reason!r}:\n{err[-600:]}"


def test_the_adapter_verdicts_name_the_engine(runner_bin, fx):
    info = _info(runner_bin, fx)
    assert info["architecture"] == "nemochonk"
    serving, training = info["adapter_serving"], info["training"]
    assert serving["supported"] is True and serving["reason"] is None, info   # the CPU route's hooks
    # the Metal device route applies the adapter itself; CUDA's serves it on the host
    want_dev = "metal" if _backend(runner_bin, fx) == "metal" else None
    assert serving["device_kernels"] == want_dev, info
    assert training["supported"] is True and training["reason"] is None, info   # the CPU route's backward


def test_cpu_checkpoint_resume_matches_uninterrupted(runner_bin, fx, tmp_path):
    data = tmp_path / "pairs.jsonl"
    ids = [3 + (i * 7) % 124 for i in range(80)]
    data.write_text(json.dumps({"prompt_tokens": ids[:65], "completion_tokens": ids[65:]}) + "\n")
    full, resumed = tmp_path / "full.gguf", tmp_path / "resumed.gguf"

    def train(out, *args):
        p = subprocess.run(
            [runner_bin, "train", data, "-m", fx["model"], "--steps", "4", "--ctx", "128",
             "--lora-rank", "4", "-s", "19", "--out", out, *CPU, *args],
            env=dict(os.environ, RUNNER_TRAIN_PROF="1"), capture_output=True, check=True, timeout=300,
        )
        steps = [json.loads(row) for row in p.stdout.splitlines() if row]
        reports = re.findall(rb"window T=80, workspace bytes (\d+) \(window (\d+), largest block (\d+)\)", p.stderr)
        assert len(reports) == len(steps)
        for report in reports:
            total, window, block = map(int, report)
            assert total == window + block
            # Five checkpoints plus working streams and the stream gradient.
            assert window >= 7 * 80 * 3 * 64 * 4
            assert block > 0
        return [s["loss"] for s in steps]

    losses = train(full, "--save-every", "2")
    assert len(losses) == 4
    assert train(resumed, "--resume", str(full) + ".step-00002") == losses[2:]
    assert resumed.read_bytes() == full.read_bytes()


def _scores(runner_bin, model, *extra):
    p = subprocess.run(
        [runner_bin, "-m", str(model), "--score", "-p", PROMPT, *extra, *CPU],
        cwd=ROOT,
        capture_output=True,
        timeout=300,
        check=False,
    )
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    return json.loads(p.stdout)["logprobs"]


def test_a_merged_adapter_is_effective(runner_bin, fx):
    """--merge-lora folds the pair into the weights (no engine hook involved), and the merged file serves it."""
    out = {}
    for name in ("adapter", "zero"):
        out[name] = fx["dir"] / f"merged-{name}.gguf"
        p = _run(runner_bin, fx, "--lora", str(fx[name]), "--merge-lora", str(out[name]))
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    base = _scores(runner_bin, fx["model"])
    assert _scores(runner_bin, out["zero"]) == base, "merging a zero adapter changed the scores"
    assert _scores(runner_bin, out["adapter"]) != base, "the merged adapter changed nothing"


def _gap(x, y):
    return max(abs(a - b) for a, b in zip(x, y))


def test_every_site_serves_as_merged(runner_bin, fx):
    """Each of the 31 sites alone moves the scores, and lands where its pair folded into the weights lands."""
    assert len(SITES) == 31
    base = _scores(runner_bin, fx["model"])
    worst = []
    for site in SITES + ["all"]:
        if site == "all":
            adapter = fx["all"]
        else:
            pre = fx["dir"] / f"site-{site}"
            subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(fx["model"]), str(pre)],
                           check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, LORA_ONLY=site), timeout=300)
            adapter = pathlib.Path(str(pre) + ".adapter.gguf")
        merged = fx["dir"] / f"merged-{site}.gguf"
        p = _run(runner_bin, fx, "--lora", str(adapter), "--merge-lora", str(merged))
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
        served = _scores(runner_bin, fx["model"], "--lora", str(adapter))
        effect, gap = _gap(served, base), _gap(served, _scores(runner_bin, merged))
        assert effect > 1e-3, f"{site}: the adapter changed nothing"
        bound = 0.15 if site == "all" else 0.5   # measured: 0.05 for all; at most 0.33 for one site
        assert gap <= bound * effect, f"{site}: served {gap:.6f} from merged against an effect of {effect:.6f}"
        worst.append((gap / effect, site))
    print("served vs merged, worst share of the effect:", max(worst))


def test_solo_and_batched_serve_the_same(runner_bin, fx):
    """The scores with the 31-site adapter: every position its own forward, or the whole prompt in one (bit-equal)."""
    long = PROMPT + " and its batched prefill over every row"
    solo = subprocess.run([runner_bin, "-m", str(fx["model"]), "--score", "-p", long, "--lora", str(fx["all"]), *CPU],
                          cwd=ROOT, capture_output=True, timeout=300, check=True)
    batch = subprocess.run([runner_bin, "-m", str(fx["model"]), "--score", "-p", long, "--lora", str(fx["all"]), *CPU],
                           cwd=ROOT, capture_output=True, timeout=300, check=True,
                           env=dict(os.environ, RUNNER_SCORE_CHUNKED="1"))
    s, b = json.loads(solo.stdout), json.loads(batch.stdout)
    assert s["score_route"]["paths"]["solo"]["rows_max"] == 1
    assert max(v["rows_max"] for v in b["score_route"]["paths"].values()) > 1
    assert s["logprobs"] == b["logprobs"]


def _post(srv, payload):
    req = urllib.request.Request(srv.base_url + "/v1/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def _answer(srv, model=None):
    body = _post(srv, {"prompt": PROMPT, "max_tokens": 6, "temperature": 0, "logprobs": 1,
                       **({"model": model} if model else {})})
    ch = body["choices"][0]
    return ch["text"], ch["logprobs"]["token_logprobs"]


def test_a_routed_adapter_is_the_owned_one(runner_bin, fx):
    """A server's per-request adapter answers as the same adapter given with --lora; the base answers without it."""
    args = ["--gpu", "off", "-t", "2", "--lora-scale", "8"]
    with RunnerServer(runner_bin, fx["model"], extra_args=args) as srv:
        bare = _answer(srv)
    with RunnerServer(runner_bin, fx["model"], extra_args=[*args, "--lora", str(fx["all"])]) as srv:
        owned = _answer(srv)
    with RunnerServer(runner_bin, fx["model"], extra_args=[*args, "--adapter", f"t={fx['all']}"]) as srv:
        routed = _answer(srv, f"{fx['model'].name}:t")
        again_bare = _answer(srv)
    assert owned != bare, "the adapter must change the answer"
    assert routed == owned and again_bare == bare


def _backend(runner_bin, fx):
    probe = subprocess.run([runner_bin, "-m", str(fx["model"]), "--score", "-p", PROMPT, "-t", "2"], cwd=ROOT,
                           capture_output=True, timeout=300, check=True)
    for name in (b"metal", b"cuda", b"cpu"):
        if b"backend=" + name in probe.stderr:
            return name.decode()
    return "cpu"


def _score_route(runner_bin, fx, *extra, env=None):
    p = subprocess.run([runner_bin, "-m", str(fx["model"]), "--score", "-p", PROMPT + " and its batched prefill", "-t",
                        "2", *extra], cwd=ROOT, capture_output=True, timeout=300, check=False,
                       env=dict(os.environ, **(env or {})))
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-600:]
    d = json.loads(p.stdout)
    return d["logprobs"], d["score_route"].get("backend_detail", "")


def _lora_counts(detail):
    m = re.search(r"lora=dev:(\d+),host:(\d+),pairs:(\d+)", detail)
    assert m, detail
    return tuple(int(v) for v in m.groups())


def test_a_device_load_serves_or_refuses_the_adapter(runner_bin, fx):
    """Metal applies every delta on the device. CUDA falls back for --lora and refuses per-request adapters."""
    backend = _backend(runner_bin, fx)
    if backend == "metal":
        for extra in ([], ["--hot-experts", "16"]):
            for env in ({}, {"RUNNER_SCORE_CHUNKED": "1"}):
                dev, ddet = _score_route(runner_bin, fx, "--lora", str(fx["all"]), *extra, env=env)
                cpu, cdet = _score_route(runner_bin, fx, "--lora", str(fx["all"]), "--gpu", "off", *extra, env=env)
                assert dev == cpu, (extra, env)
                nd, nh, pairs = _lora_counts(ddet)
                assert nd > 0 and nh == 0 and pairs == 31, ddet
                cd, ch, cp = _lora_counts(cdet)
                assert cd == 0 and ch == nd and cp == 0, cdet   # the same deltas, the host's
        # the Depth-3 drafter (unadapted) proposing and the adapted trunk verifying, on the device: the CPU's text
        gen = [subprocess.run([runner_bin, "-m", str(fx["model"]), "--lora", str(fx["all"]), "-p", PROMPT, "-n", "24",
                               "--temp", "0", "--draft", "mtp", "-t", "2", *gpu], cwd=ROOT, capture_output=True,
                              timeout=300, check=True).stdout for gpu in ([], ["--gpu", "off"])]
        assert gen[0] == gen[1] and len(gen[0]) > len(PROMPT)
        return
    p = subprocess.run([runner_bin, "-m", str(fx["model"]), "--score", "-p", PROMPT, "-t", "2", "--lora",
                        str(fx["all"])], cwd=ROOT, capture_output=True, timeout=300, check=True)
    assert json.loads(p.stdout)["logprobs"] == _scores(runner_bin, fx["model"], "--lora", str(fx["all"]))
    fit = json.loads(subprocess.check_output(
        [runner_bin, "-m", fx["model"], "--info", "fit", "--format", "json", "--lora", fx["all"]], timeout=60
    ))
    assert fit["plans"]["device"] is None and fit["detail"]["nemochonk"]["vram_total_bytes"] == 0
    assert b"backend=cpu," in p.stderr
    if backend == "cuda":
        route = next(line for line in p.stderr.splitlines() if line.startswith(b"score: route "))
        assert "served on the CPU route" in json.loads(route[len(b"score: route "):])["fallback"]
        s = subprocess.run([runner_bin, "-m", str(fx["model"]), "--serve", "--port", "1", "-t", "2", "--adapter",
                            f"t={fx['all']}"], cwd=ROOT, capture_output=True, timeout=30, check=False)
        assert s.returncode > 0 and b"applies no adapter yet (load with --gpu off)" in s.stderr, s.stderr[-600:]


def test_a_trained_adapter_runs_on_the_metal_device(runner_bin, fx):
    """A trained adapter and a second adapter can alternate on the same server without changing the base."""
    metal = _backend(runner_bin, fx) == "metal"
    one = fx["dir"] / "one-dev.jsonl"
    one.write_text(json.dumps({"prompt": "the runner 1", "completion": " trains for the device 1"}) + "\n")
    out = fx["dir"] / "trained-dev.gguf"
    p = subprocess.run([runner_bin, "-m", str(fx["model"]), "--train", str(one), "--train-steps", "12", "--lora-rank",
                        "4", "--lr", "0.01", "--train-out", str(out), "-t", "2"], cwd=ROOT, capture_output=True,
                       timeout=600, check=False)
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-800:]
    if metal:
        dev, ddet = _score_route(runner_bin, fx, "--lora", str(out))
        cpu, _ = _score_route(runner_bin, fx, "--lora", str(out), "--gpu", "off")
        assert dev == cpu
        nd, nh, pairs = _lora_counts(ddet)
        assert nd > 0 and nh == 0 and pairs == 31, ddet
    args = ["-t", "2"]
    expected = []
    for adapter in (out, fx["all"], None):
        extra = ["--lora", str(adapter)] if adapter else []
        with RunnerServer(runner_bin, fx["model"], extra_args=[*args, "--gpu", "off", *extra]) as srv:
            expected.append(_answer(srv))
    assert expected[0] != expected[1] and expected[0] != expected[2]
    gpu = [] if metal else ["--gpu", "off"]
    with RunnerServer(runner_bin, fx["model"], extra_args=[
        *args, *gpu, "--adapter", f"t={out}", "--adapter", f"u={fx['all']}"
    ]) as srv:
        for i in (0, 1, 0, 2, 1, 2, 0):
            name = None if i == 2 else f"{fx['model'].name}:{'tu'[i]}"
            assert _answer(srv, name) == expected[i]


def test_cpu_training_learns_saves_and_reloads(runner_bin, fx):
    """--train on the CPU route: fresh rank-4 adapters on the 31 projections, the loss of one repeated example falls
    by more than half in 12 steps, the saved file names every pair as the engine does (the shared experts' _shexp
    names), and the reloaded adapter scores that example better than the base. Without --gpu off the load trains on
    the CPU route as well."""
    one = fx["dir"] / "one.jsonl"
    one.write_text(json.dumps({"prompt": "the runner 0", "completion": " trains on the cpu route 0"}) + "\n")
    out = fx["dir"] / "trained.gguf"
    p = subprocess.run([runner_bin, "-m", str(fx["model"]), "--train", str(one), "--train-steps", "12", "--lora-rank",
                        "4", "--lr", "0.01", "--train-out", str(out), "-t", "2"], cwd=ROOT, capture_output=True,
                       timeout=600, check=False)
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-800:]
    lines = (p.stdout + p.stderr).decode().splitlines()   # the step records, wherever the build prints them
    losses = [json.loads(line)["loss"] for line in lines if line.startswith('{"step"')]
    assert len(losses) == 12 and losses[-1] < 0.5 * losses[0], losses
    with out.open("rb") as f:
        _, tensors, _ = gf.read_header_typed(f)
    names = [entry[0] for entry in tensors]
    assert len(names) == 62
    assert set(names) == {f"{site}.weight.lora_{side}" for site in SITES for side in "ab"}
    text = "the runner 0 trains on the cpu route 0"
    nll = lambda *a: json.loads(subprocess.run(  # noqa: E731
        [runner_bin, "-m", str(fx["model"]), "--score", "-p", text, *a, *CPU], cwd=ROOT, capture_output=True,
        timeout=300, check=True).stdout)["nll_total"]
    assert nll("--lora", str(out)) < nll()


def test_unsupported_training_modes_refuse_before_any_step(runner_bin, fx):
    """Full training must refuse before the first step, writing nothing."""
    out = fx["dir"] / "refused.gguf"
    p = subprocess.run([runner_bin, "-m", str(fx["model"]), "--train", str(fx["rows"]), "--train-steps", "1",
                        "--train-out", str(out), "-t", "2", "--train-full"], cwd=ROOT, capture_output=True, timeout=300,
                       check=False)
    assert p.returncode > 0 and b"trains adapters only" in p.stderr, p.stderr.decode(errors="replace")[-600:]
    assert b'"step"' not in p.stdout + p.stderr and not out.exists()


def test_train_gpu_is_the_cpu_training_to_the_byte(runner_bin, fx):
    """Check product placement with chunked rows, including a partial and an exhausted budget."""
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    if (caps.get("gpu") or {}).get("backend") != "metal":
        out = fx["dir"] / "refused-device.gguf"
        for extra, env in [(["--train-gpu"], {}), ([], {"RUNNER_TRAIN_GPU": "1"})]:
            p = subprocess.run([runner_bin, "-m", str(fx["model"]), "--train", str(fx["rows"]), "--train-steps",
                                "1", "--train-out", str(out), "-t", "2", *extra], cwd=ROOT, capture_output=True,
                               timeout=300, env=dict(os.environ, **env))
            assert p.returncode and b"requires Metal for --train-gpu" in p.stderr, p.stderr[-500:]
            assert b'"step"' not in p.stdout + p.stderr and not out.exists()
        return
    rec_re = re.compile(rb"forward: trunk device (\d+) host (\d+), experts device (\d+) host (\d+); transposed: "
                        rb"trunk device (\d+) host (\d+), experts device (\d+) host (\d+)")
    runs = {}
    for name, extra, env in (("cpu", [], {}), ("gpu", ["--train-gpu"], {}),
                             ("host", ["--train-gpu", "--train-gpu-budget", "1"], {}),
                             ("split", ["--train-gpu", "--train-gpu-budget", "20000"], {}),
                             ("gpu-noexp", ["--train-gpu"], {"RUNNER_METAL_INIT_INJECT_FAILURE": "no-kernel:MXFP4"})):
        out = fx["dir"] / f"tg-{name}.gguf"
        p = subprocess.run([runner_bin, "-m", str(fx["model"]), "--train", str(fx["rows"]), "--train-steps", "4",
                            "--lora-rank", "4", "--lr", "0.01", "--train-out", str(out), "-t", "2", *extra], cwd=ROOT,
                           capture_output=True, timeout=600, check=False,
                           env=dict(os.environ, RUNNER_TRAIN_PROF="1", RUNNER_TEST_NC_TRAIN_ROWS="8", **env))
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-800:]
        recs = [tuple(int(v) for v in r) for r in rec_re.findall(p.stderr)]
        prod = json.loads((fx["dir"] / f"tg-{name}.gguf.train.json").read_text()).get("products", {})
        runs[name] = (out.read_bytes(), recs, prod, p.stderr)
    assert runs["cpu"][0] == runs["gpu"][0] == runs["gpu-noexp"][0]
    assert len(runs["cpu"][1]) == 4 and not any(any(r) for r in runs["cpu"][1]), runs["cpu"][1]   # nothing counted
    assert "nemochonk" not in runs["cpu"][2], runs["cpu"][2]
    for case in ("host", "split"):
        data, recs, prod, _ = runs[case]
        assert data == runs["cpu"][0] and len(recs) == 4 and prod["tensors_on_cpu"] > 0
        if case == "host":
            assert prod["tensors_on_device"] == prod["device_bytes"] == 0
            assert all(not any(r[::2]) and all(r[1::2]) for r in recs)
        else:
            assert 0 < prod["device_bytes"] <= 20000
            assert all(any(r[::2]) and any(r[1::2]) for r in recs)
    _, recs, prod, err = runs["gpu"]
    assert prod["tensors_on_cpu"] == prod["cpu_bytes"] == 0
    assert len(recs) == 4, err.decode(errors="replace")[-800:]
    for fd, fh, xd, xh, td, th, yd, yh in recs:
        assert fd > 0 and xd > 0 and td > 0 and yd > 0 and fh == xh == th == yh == 0, recs
    nc = prod["nemochonk"]
    assert nc["adapter_deltas"] == "cpu", nc
    sums = [sum(r[i] for r in recs) for i in range(8)]
    assert [nc["forward_device_calls"], nc["forward_host_calls"], nc["expert_forward_device_calls"],
            nc["expert_forward_host_calls"], nc["transposed_device_calls"], nc["transposed_host_calls"],
            nc["expert_transposed_device_calls"], nc["expert_transposed_host_calls"]] == sums, (nc, sums)
    _, recs, prod, err = runs["gpu-noexp"]
    assert len(recs) == 4, err.decode(errors="replace")[-800:]
    for fd, fh, xd, xh, td, th, yd, yh in recs:
        assert fd > 0 and td > 0 and fh == th == 0 and xd == yd == 0 and xh > 0 and yh > 0, recs
    assert prod["nemochonk"]["expert_forward_device_calls"] == 0 < prod["nemochonk"]["expert_forward_host_calls"]


def test_a_served_claim_is_an_effect(runner_bin, fx):
    """Serving claimed means a nonzero adapter moves the scores and the zero one leaves them alone (equal)."""
    info = _info(runner_bin, fx)
    if not info["adapter_serving"]["supported"]:
        p = _run(runner_bin, fx, "--score", "-p", PROMPT, "--lora", str(fx["adapter"]))
        _refused(p, info["adapter_serving"]["reason"])
        return

    def scores(*extra):
        return _scores(runner_bin, fx["model"], *extra)

    base = scores()
    assert scores("--lora", str(fx["zero"])) == base, "a zero adapter changed the scores"
    assert scores("--lora", str(fx["adapter"])) != base, "serving is claimed, yet the adapter changes nothing"
    assert scores("--lora", str(fx["adapter"]), "--lora-scale", "0") == base, "scale 0 changed the scores"


@pytest.mark.parametrize("site,width", [
    ("blk.4.attn_q", 128), ("blk.2.indexer.attn_k", 32), ("blk.2.attn_gate", 64),
    ("blk.2.ffn_up", 64), ("blk.0.ffn_up_shexp", 128), ("blk.1.ffn_up", 128),
    ("blk.2.ffn_gate_inp", 16), ("blk.2.ffn_latent_down", 32),
])
def test_unserved_site_rejected_by_name(runner_bin, fx, tmp_path, site, width):
    """The final block is the drafter. An adapter may only target a live trunk projection."""
    path = tmp_path / "unsupported.gguf"
    meta = [gf.ks("general.architecture", "nemochonk"), gf.ks("general.type", "adapter"),
            gf.ks("adapter.type", "lora"), gf.kf("adapter.lora.alpha", 1.0)]
    tensors = [(f"{site}.weight.lora_{side}", shape, gf.pack([0.0] * (shape[0] * shape[1])))
               for side, shape in (("a", [64, 1]), ("b", [1, width]))]
    gf.write_gguf(str(path), tensors, meta, announce=False)
    for args in (["--score", "-p", PROMPT], ["--merge-lora", tmp_path / "bad.gguf"]):
        p = _run(runner_bin, fx, "--lora", path, *args)
        _refused(p, site)
        assert not (tmp_path / "bad.gguf").exists()


def test_fit_charges_the_live_adapter_buffers(runner_bin, fx, tmp_path):
    """Two ranks and F16 storage. The host and Metal each keep F32 pairs. Metal also needs chunk x max rank."""
    with fx["all"].open("rb") as f:
        _, tensors, _ = gf.read_header_typed(f)
    meta = [gf.ks("general.architecture", "nemochonk"), gf.ks("general.type", "adapter"),
            gf.ks("adapter.type", "lora"), gf.kf("adapter.lora.alpha", 1.0)]
    pairs = []
    size = 0
    for name, dims, _, _ in tensors:
        shape = list(dims)
        shape[1 if name.endswith("_a") else 0] = 7 if ".attn_q." in name else 3
        elements = shape[0] * shape[1]
        pairs.append((name, shape, bytes(2 * elements), gf.T_F16))
        size += 4 * elements
    path = tmp_path / "vary.gguf"
    gf.write_gguf(str(path), pairs, meta, announce=False)
    assert len(pairs) == 62
    for batch in (1, 23):
        def fit(*args):
            return json.loads(subprocess.check_output(
                [runner_bin, "-m", fx["model"], "--info", "fit", "--format", "json", "-c", "128",
                 "-b", str(batch), "-t", "2", *args], timeout=60
            ))["plans"]

        off = fit("--gpu", "off", "--lora", path)
        plain = fit()
        active = fit("--lora", path)
        assert off["device"] is None and off["host"]["required_host_bytes"] == active["host"]["required_host_bytes"]
        host = active["host"]["required_host_bytes"] - plain["host"]["required_host_bytes"]
        assert host >= size
        if _backend(runner_bin, fx) != "metal":
            assert active["device"] is None
            continue
        _, detail = _score_route(runner_bin, fx, "--lora", str(path), "-c", "128", "-b", str(batch))
        expected = size + 4 * batch * 7
        assert _lora_counts(detail)[2] == 31 and f"bytes:{expected}" in detail, detail
        before, after = plain["device"], active["device"]
        assert after["placement"]["device_bytes"] - before["placement"]["device_bytes"] == expected
        assert after["placement"]["device_weight_bytes"] - before["placement"]["device_weight_bytes"] == size
        assert after["required_host_bytes"] - before["required_host_bytes"] == host + expected
        single = fit("--lora", fx["adapter"])
        routed = fit("--adapter", f"wide={path}", "--adapter", f"small={fx['adapter']}")
        small_host = single["host"]["required_host_bytes"] - plain["host"]["required_host_bytes"]
        assert routed["host"]["required_host_bytes"] == active["host"]["required_host_bytes"] + small_host
        assert routed["device"]["placement"]["device_bytes"] == after["placement"]["device_bytes"]
        assert routed["device"]["required_host_bytes"] == after["required_host_bytes"] + small_host


def test_host_experts_report_the_cpu_kernel(runner_bin, fx):
    """Host experts report the CPU kernel selected by the portable build."""
    scores, detail = _score_route(runner_bin, fx, "--gpu", "off")
    assert scores
    kernel = re.search(r"host_mx=(avx512vnni|avx2|neon|neon_dot|scalar)\b", detail)
    assert kernel, detail
    if sys.platform == "darwin" and platform.machine() == "arm64":
        assert kernel[1] in ("neon", "neon_dot")
    if sys.platform == "linux" and pathlib.Path("/proc/cpuinfo").is_file():
        flags = [set(line.split()) for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("flags")]
        required = {"avx512f", "avx512bw", "avx512vl", "avx512_vnni"}
        if flags and all(required <= f for f in flags):
            assert kernel[1] == "avx512vnni"
