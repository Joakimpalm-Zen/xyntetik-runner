"""Check NemoChonk adapter capabilities against loading, serving, training and offline merging.

The m3 fixture has GDP, indexed MQA, dense and routed FFNs and an MTP block.
Use a rank-four adapter on the first GDP query and a control with a zero B matrix, and one on all 31 projections
the engine hooks on the CPU route (each GDP block's attn_q/k/v, attn_gate, attn_output, ssm_alpha, ssm_beta; the
MQA block's attn_q/k/v/output; the dense FFN's up/down; each MoE block's shared expert up/down).

Serving is held three ways: a zero adapter and scale 0 leave the scores bit-equal, every site alone moves them, and
each site served lands where the same pair folded into the weights by --merge-lora lands (the merge requantizes the
folded weights, so within a stated share of the site's own effect; a hook on the wrong buffer lands near or past the
whole effect). Solo and batched scoring agree to the bit, a server's per-request adapter is the --lora one, and a
load that took the device moves an adapter to the CPU route (said) or refuses it (a server's per-request adapters).
"""

import json
import os
import pathlib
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
    assert serving["device_kernels"] is None, info  # the device routes apply no adapter delta yet
    assert training["supported"] is False and "nemochonk" in training["reason"], info
    assert "backward" in training["reason"], info  # the real reason, not the first generic check that failed


def test_every_adapter_entry_refuses_with_the_verdict(runner_bin, fx):
    info = _info(runner_bin, fx)
    serve_why, train_why = info["adapter_serving"]["reason"], info["training"]["reason"]
    a, z = str(fx["adapter"]), str(fx["zero"])
    if not info["adapter_serving"][
        "supported"
    ]:  # (a served claim is held by test_a_served_claim_is_an_effect)
        _refused(_run(runner_bin, fx, "--score", "-p", PROMPT, "--lora", a), serve_why)
        _refused(
            _run(runner_bin, fx, "--score", "-p", PROMPT, "--lora", z), serve_why
        )  # even a no-op adapter
        _refused(_run(runner_bin, fx, "--serve", "--port", "1", "--adapter", f"t={a}"), serve_why)
    if not info["training"]["supported"]:
        for extra in ([], ["--train-gpu"]):
            target = fx["dir"] / "t.gguf"
            _refused(
                _run(
                    runner_bin,
                    fx,
                    "--train",
                    str(fx["rows"]),
                    "--train-steps",
                    "1",
                    "--train-out",
                    str(target),
                    *extra,
                ),
                train_why,
            )
            assert not target.exists()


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


def test_a_device_load_moves_or_refuses_the_adapter(runner_bin, fx):
    """Fit, scoring and the live server must agree on which device can apply the adapter."""
    probe = subprocess.run([runner_bin, "-m", str(fx["model"]), "--score", "-p", PROMPT, "-t", "2"], cwd=ROOT,
                           capture_output=True, timeout=300, check=True)
    on_device = b"backend=cpu," not in probe.stderr
    p = subprocess.run([runner_bin, "-m", str(fx["model"]), "--score", "-p", PROMPT, "-t", "2", "--lora",
                        str(fx["all"])], cwd=ROOT, capture_output=True, timeout=300, check=True)
    assert json.loads(p.stdout)["logprobs"] == _scores(runner_bin, fx["model"], "--lora", str(fx["all"]))
    fit = json.loads(subprocess.check_output(
        [runner_bin, "-m", fx["model"], "--info", "fit", "--format", "json", "--lora", fx["all"]], timeout=60
    ))
    assert fit["plans"]["device"] is None and fit["detail"]["nemochonk"]["vram_total_bytes"] == 0
    assert b"backend=cpu," in p.stderr
    if on_device:
        route = next(line for line in p.stderr.splitlines() if line.startswith(b"score: route "))
        assert "served on the CPU route" in json.loads(route[len(b"score: route "):])["fallback"]
        s = subprocess.run([runner_bin, "-m", str(fx["model"]), "--serve", "--port", "1", "-t", "2", "--adapter",
                            f"t={fx['all']}"], cwd=ROOT, capture_output=True, timeout=30, check=False)
        assert s.returncode > 0 and b"applies no adapter yet (load with --gpu off)" in s.stderr, s.stderr[-600:]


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
