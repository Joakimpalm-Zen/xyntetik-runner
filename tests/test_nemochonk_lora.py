"""Check NemoChonk adapter capabilities against loading, serving, training and offline merging.

The m3 fixture has GDP, indexed MQA, dense and routed FFNs and an MTP block.
Use a rank-four adapter on the first GDP query and a control with a zero B matrix.
"""

import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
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
    rows = d / "rows.jsonl"
    rows.write_text(json.dumps({"prompt": "the runner", "completion": " trains"}) + "\n")
    return {
        "dir": d,
        "model": model,
        "adapter": d / "lq.adapter.gguf",
        "zero": d / "lq.zero.gguf",
        "rows": rows,
    }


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
    assert serving["supported"] is False and "nemochonk" in serving["reason"], info
    assert serving["device_kernels"] is None, info  # the device routes apply no adapter delta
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
