"""--info fit predicts the geometry a load lays out, on every fixture family (R6.68.29).

The fit answers from a header what a load would allocate, and R3.44 to R3.58 were
each a fix of the form "the fit predicted one thing and the load did another".
Under RUNNER_DEBUG_VRAM both print one geometry line of the same shape, the fit
`fit: (geometry: ...)` from the header and the load `load: (geometry: ...)` from
the model it built: the trunk's block count, the NextN/MTP blocks bound, the KV
bytes a token costs, the sliding layers and their window, and the layers that
carry recurrent state. This test holds the two equal on every fixture it declares
(FIXTURES), and on each KV format the fit says the file takes.

R6.161.9: the cases are DECLARED, the same in every tree. They were every *.gguf
the tree held, so a tree where the gates had run gave 126 more cases than a fresh
one after `make test-python`, and a fixture that did not load skipped. Now
`make test-python` builds every declared fixture (the Makefile's
FIT_FIXTURE_TARGETS and ROOT_PYTEST_FIXTURES, and the files those targets write
beside theirs); a declared one that is missing, that the fit gives no geometry line for,
or that does not load fails. The adapters and the deliberately broken LoRA files
test-lora.full.gguf writes beside its merged model are not models and are not
declared.

Absolute anchor: test.gguf's KV row, from make-test-model.py's declared shape
(2 layers, 2 KV heads of 16 channels, K and V in f16: 2 * 2 * 16 * 2 * 2 bytes).
"""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

FIT = re.compile(r"^fit: \(geometry: layers (\d+), mtp (\d+), kv f16 (\d+), q8 (\d+), "
                 r"k8v4 (\d+), fp4 (\d+) per token, sliding (\d+) at window (\d+), recurrent (\d+)\)$",
                 re.M)
LOAD = re.compile(r"^load: \(geometry: layers (\d+), mtp (\d+), kv (\d+) per token as (\w+), "
                  r"sliding (\d+) at window (\d+), recurrent (\d+)\)$", re.M)
FORMATS = ("f16", "q8", "k8v4", "fp4")


def _env():
    return {**{k: v for k, v in os.environ.items() if k != "RUNNER_MLA_NAIVE"}, "RUNNER_DEBUG_VRAM": "1"}


def _text(raw):
    # Windows writes stderr in text mode: every line ends CRLF, and a pattern
    # anchored with $ then matches nothing. The anchor row failed there and
    # every per-fixture case skipped as "the fit has no answer" (R6.68.46).
    return raw.decode(errors="replace").replace("\r\n", "\n")


def _line(text, side):
    found = list((FIT if side == "fit" else LOAD).finditer(text))
    return found[-1] if found else None


FIXTURES = [
    "attn-split-g4h.gguf",
    "attn-split-hd32.gguf",
    "attn-split-hd48.gguf",
    "attn-split-hd64.gguf",
    "attn-split-moe.afmoe-plain.gguf",
    "attn-split-moe.dense.gguf",
    "attn-split-moe.gemma4-moe-hetero.gguf",
    "attn-split-moe.gemma4-moe.gguf",
    "attn-split-moe.ggroup.gguf",
    "attn-split-moe.gnonorm.gguf",
    "attn-split-moe.gprobsb.gguf",
    "attn-split-moe.gptoss-mxfp4.gguf",
    "attn-split-moe.gptoss-top1.gguf",
    "attn-split-moe.gptoss-yarn.gguf",
    "attn-split-moe.gscale.gguf",
    "attn-split-moe.gsigmoid.gguf",
    "attn-split-moe.gsmw.gguf",
    "attn-split-moe.gsqrtsp.gguf",
    "attn-split-moe.moe1.gguf",
    "attn-split-moe.moe2.gguf",
    "attn-split-moe.moe3.gguf",
    "attn-split-moe.moe4-train-nonorm.gguf",
    "attn-split-moe.moe4-train.gguf",
    "attn-split-moe.moe4.gguf",
    "attn-split-moe.pruneprobe-bias.gguf",
    "attn-split-moe.pruneprobe.gguf",
    "attn-split-moe.rsigmoid.gguf",
    "attn-split-moe.rsmw.gguf",
    "attn-split-moe.rsoft.gguf",
    "attn-split-moe.rsoftnn.gguf",
    "attn-split-moe.rsqrtsp.gguf",
    "attn-split-moe.shexp.gguf",
    "attn-split-moe.shexpg.gguf",
    "attn-split-swa.gguf",
    "test-apertus-batch.gguf",
    "test-apertus-train.gguf",
    "test-apertus-wide.gguf",
    "test-bf16.gguf",
    "test-bridge-nemo.gguf",
    "test-clef.gguf",
    "test-deepseek2-wide.gguf",
    "test-deepseek2.gguf",
    "test-es-mlock.gguf",
    "test-es.gguf",
    "test-es8.gguf",
    "test-fp16ovf.gguf",
    "test-g4h.gguf",
    "test-g4v.gguf",
    "test-gemma3-26.gguf",
    "test-gemma3-62.gguf",
    "test-gemma3.gguf",
    "test-gemma4.gguf",
    "test-granite.gguf",
    "test-hybrid-batch.gguf",
    "test-iq2s-prefill.gguf",
    "test-iq2xs-prefill.gguf",
    "test-iq2xxs-prefill.gguf",
    "test-iq3s-prefill.gguf",
    "test-iq3xxs-prefill.gguf",
    "test-iq4nl-prefill.gguf",
    "test-lfm2-moe.gguf",
    "test-lfm2.gguf",
    "test-load-oom-cut.gguf",
    "test-load-oom-ffw.gguf",
    "test-load-oom-g4h.gguf",
    "test-load-oom-hybrid.gguf",
    "test-load-oom-moe.afmoe-plain.gguf",
    "test-load-oom-moe.dense.gguf",
    "test-load-oom-moe.gemma4-moe-hetero.gguf",
    "test-load-oom-moe.gemma4-moe.gguf",
    "test-load-oom-moe.ggroup.gguf",
    "test-load-oom-moe.gnonorm.gguf",
    "test-load-oom-moe.gprobsb.gguf",
    "test-load-oom-moe.gptoss-mxfp4.gguf",
    "test-load-oom-moe.gptoss-top1.gguf",
    "test-load-oom-moe.gptoss-yarn.gguf",
    "test-load-oom-moe.gscale.gguf",
    "test-load-oom-moe.gsigmoid.gguf",
    "test-load-oom-moe.gsmw.gguf",
    "test-load-oom-moe.gsqrtsp.gguf",
    "test-load-oom-moe.moe1.gguf",
    "test-load-oom-moe.moe2.gguf",
    "test-load-oom-moe.moe3.gguf",
    "test-load-oom-moe.moe4-train-nonorm.gguf",
    "test-load-oom-moe.moe4-train.gguf",
    "test-load-oom-moe.moe4.gguf",
    "test-load-oom-moe.pruneprobe-bias.gguf",
    "test-load-oom-moe.pruneprobe.gguf",
    "test-load-oom-moe.rsigmoid.gguf",
    "test-load-oom-moe.rsmw.gguf",
    "test-load-oom-moe.rsoft.gguf",
    "test-load-oom-moe.rsoftnn.gguf",
    "test-load-oom-moe.rsqrtsp.gguf",
    "test-load-oom-moe.shexp.gguf",
    "test-load-oom-moe.shexpg.gguf",
    "test-load-oom-mtp.gguf",
    "test-load-oom-nemotron.gguf",
    "test-lora.merged.gguf",
    "test-moe-fixture.afmoe-plain.gguf",
    "test-moe-fixture.dense.gguf",
    "test-moe-fixture.gemma4-moe-hetero.gguf",
    "test-moe-fixture.gemma4-moe.gguf",
    "test-moe-fixture.ggroup.gguf",
    "test-moe-fixture.gnonorm.gguf",
    "test-moe-fixture.gprobsb.gguf",
    "test-moe-fixture.gptoss-mxfp4.gguf",
    "test-moe-fixture.gptoss-top1.gguf",
    "test-moe-fixture.gptoss-yarn.gguf",
    "test-moe-fixture.gscale.gguf",
    "test-moe-fixture.gsigmoid.gguf",
    "test-moe-fixture.gsmw.gguf",
    "test-moe-fixture.gsqrtsp.gguf",
    "test-moe-fixture.moe1.gguf",
    "test-moe-fixture.moe2.gguf",
    "test-moe-fixture.moe3.gguf",
    "test-moe-fixture.moe4-train-nonorm.gguf",
    "test-moe-fixture.moe4-train.gguf",
    "test-moe-fixture.moe4.gguf",
    "test-moe-fixture.pruneprobe-bias.gguf",
    "test-moe-fixture.pruneprobe.gguf",
    "test-moe-fixture.rsigmoid.gguf",
    "test-moe-fixture.rsmw.gguf",
    "test-moe-fixture.rsoft.gguf",
    "test-moe-fixture.rsoftnn.gguf",
    "test-moe-fixture.rsqrtsp.gguf",
    "test-moe-fixture.shexp.gguf",
    "test-moe-fixture.shexpg.gguf",
    "test-moe-train.afmoe-plain.gguf",
    "test-moe-train.dense.gguf",
    "test-moe-train.gemma4-moe-hetero.gguf",
    "test-moe-train.gemma4-moe.gguf",
    "test-moe-train.ggroup.gguf",
    "test-moe-train.gnonorm.gguf",
    "test-moe-train.gprobsb.gguf",
    "test-moe-train.gptoss-mxfp4.gguf",
    "test-moe-train.gptoss-top1.gguf",
    "test-moe-train.gptoss-train.gguf",
    "test-moe-train.gptoss-yarn.gguf",
    "test-moe-train.gscale.gguf",
    "test-moe-train.gsigmoid.gguf",
    "test-moe-train.gsmw.gguf",
    "test-moe-train.gsqrtsp.gguf",
    "test-moe-train.moe1.gguf",
    "test-moe-train.moe2.gguf",
    "test-moe-train.moe3.gguf",
    "test-moe-train.moe4-train-nonorm.gguf",
    "test-moe-train.moe4-train.gguf",
    "test-moe-train.moe4.gguf",
    "test-moe-train.pruneprobe-bias.gguf",
    "test-moe-train.pruneprobe.gguf",
    "test-moe-train.rsigmoid.gguf",
    "test-moe-train.rsmw.gguf",
    "test-moe-train.rsoft.gguf",
    "test-moe-train.rsoftnn.gguf",
    "test-moe-train.rsqrtsp.gguf",
    "test-moe-train.shexp.gguf",
    "test-moe-train.shexpg.gguf",
    "test-muse.gguf",
    "test-mxfp4-prefill.gguf",
    "test-noisy-norms.gguf",
    "test-nope.gguf",
    "test-nvfp4-prefill.gguf",
    "test-oddff-f16.gguf",
    "test-oddff.gguf",
    "test-olmo2-plain.gguf",
    "test-olmo2.gguf",
    "test-ornith-draft.gguf",
    "test-ornith.gguf",
    "test-phi3-longrope.gguf",
    "test-prope-neox.gguf",
    "test-prope.gguf",
    "test-q3k-prefill.gguf",
    "test-q40.gguf",
    "test-q4e-splitk-1024.gguf",
    "test-q4e-splitk-lr512.gguf",
    "test-q4e-splitk.gguf",
    "test-q4k.gguf",
    "test-q50-prefill.gguf",
    "test-q51-prefill.gguf",
    "test-q5k.gguf",
    "test-q6k.gguf",
    "test-q8.gguf",
    "test-qk.gguf",
    "test-qwen4exp.gguf",
    "test-rope-local.gguf",
    "test-spark-swa.gguf",
    "test-spark.gguf",
    "test-spec-cpu-granite-dense.gguf",
    "test-spec-cpu-granite.gguf",
    "test-spec-cpu-nemotron.gguf",
    "test-yarn.gguf",
    "test.gguf",
]


# R6.161.9 / R6.161.10: fixtures whose fit prints no geometry line yet, declared so their family stays in the test.
# The fit answers for them (exit 0, its report and verdict); the `fit: (geometry: ...)` line this test compares with
# the load's is what it lacks. Each must exist and must still print none; once it prints one, the case fails until
# the file moves into FIXTURES.
FIT_NO_GEOMETRY = {
    "test-inkling2-tiny-bf16.gguf": "the fit prints no geometry line for an Inkling 2 file yet",
    "test-inkling2-tiny-f32.gguf": "the fit prints no geometry line for an Inkling 2 file yet",
    "test-inkling2-tiny-q8_0.gguf": "the fit prints no geometry line for an Inkling 2 file yet",
    "test-inkling2-train.gguf": "the fit prints no geometry line for an Inkling 2 file yet",
    "test-inkling2-varied.gguf": "the fit prints no geometry line for an Inkling 2 file yet",
}


def _make_list(var):
    """A Makefile variable's words (a backslash-continued assignment)."""
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    m = re.search(rf"^{var} = ((?:[^\n]*\\\n)*[^\n]*)$", text, re.M)
    assert m, f"no {var} in the Makefile"
    return m.group(1).replace("\\\n", " ").split()


def _fit(runner_bin, name, ctx):
    p = subprocess.run([runner_bin, "-m", name, "--info", "fit", "--gpu", "off", "-c", str(ctx)],
                       cwd=ROOT, capture_output=True, timeout=120, env=_env())
    return p.returncode, _line(_text(p.stderr), "fit")


def _fit_json(runner_bin, name, ctx):
    p = subprocess.run([runner_bin, "-m", name, "--info", "fit", "--gpu", "off", "-c", str(ctx),
                        "--format", "json"], cwd=ROOT, capture_output=True, timeout=120, env=_env())
    assert p.returncode == 0, p.stderr[-1500:]
    return json.loads(p.stdout)


def _load(runner_bin, name, ctx, kv):
    p = subprocess.run([runner_bin, "-m", name, "-p", "hi", "-n", "1", "--gpu", "off", "-t", "1",
                        "-c", str(ctx), "--kv", kv], cwd=ROOT, capture_output=True, timeout=120,
                       env=_env())
    err = _text(p.stderr)
    return p.returncode, _line(err, "load"), err


def test_the_anchor_row(runner_bin):
    assert (ROOT / "test.gguf").exists(), "test.gguf is missing: make test-python builds it"
    rc, fit = _fit(runner_bin, "test.gguf", 256)
    assert rc == 0 and fit, "no fit geometry line"
    assert int(fit.group(3)) == 2 * 2 * 16 * 2 * 2


def test_the_declared_fixtures_are_the_ones_test_python_builds():
    """Every declared fixture with a target of its own is a prerequisite of test-python, and the rest are files
    those prerequisites (or its test-moe-fixture run) write beside their own, so no tree's leftovers decide the cases."""
    built = set(_make_list("ROOT_PYTEST_FIXTURES")) | set(_make_list("FIT_FIXTURE_TARGETS"))
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = {t for m in re.finditer(r"^([^\s:#=][^:=]*?):(?!=)", text, re.M) for t in m.group(1).split()}
    for name in [*FIXTURES, *FIT_NO_GEOMETRY]:
        if name in built:
            continue
        assert name not in targets, f"{name} has a target but test-python does not build it"
        assert re.match(r"(?:attn-split-moe|test-load-oom-moe|test-moe-fixture|test-moe-train)\.|test-lora\.merged\.gguf$", name), \
            f"{name} is not built by test-python and is not a file a test-python prerequisite writes"
    assert len(FIXTURES) == len(set(FIXTURES)) and not set(FIXTURES) & set(FIT_NO_GEOMETRY)


@pytest.mark.parametrize("name", sorted(FIT_NO_GEOMETRY))
def test_a_declared_file_whose_fit_prints_no_geometry_yet(runner_bin, name):
    """Verify the three checks we can make today (file exists, fit exits 0, no
    geometry line yet); the fit is not compared with the load for these files
    until the fit prints its geometry line."""
    assert (ROOT / name).exists(), f"{name} is a declared fixture and is missing: make test-python builds it"
    rc, fit = _fit(runner_bin, name, 256)
    assert rc == 0, f"the fit refuses {name} (exit {rc}): it answered an Inkling 2 file, with no geometry line"
    assert fit is None, f"the fit now prints a geometry line for {name}: move it from FIT_NO_GEOMETRY into FIXTURES"
    # Reason kept in FIT_NO_GEOMETRY[name]: the fit is not compared with the load until it prints a geometry line.
    assert FIT_NO_GEOMETRY[name]


@pytest.mark.parametrize("name", FIXTURES)
def test_the_fit_predicts_the_load(runner_bin, name):
    assert (ROOT / name).exists(), f"{name} is a declared fixture and is missing: make test-python builds it"
    ctx = 256
    rc, fit = _fit(runner_bin, name, ctx)
    # a declared fixture is a model the load takes, so the fit owes it an answer: an assertion, not a skip
    # (R6.152.2: this read as a skip, on 9 to 22 files a platform, none of them models)
    assert rc == 0 and fit is not None, f"the fit gives no geometry line for the declared fixture {name} (exit {rc})"
    per_tok = dict(zip(FORMATS, (int(fit.group(i)) for i in range(3, 7))))
    checked = 0
    for kv in FORMATS:
        if not per_tok[kv]:
            continue   # the fit says this format does not apply; the load keeps f16
        rc, load, err = _load(runner_bin, name, ctx, kv)
        assert rc == 0 and load is not None, (name, kv, "the declared fixture does not load",
                                               err.strip().splitlines()[-1:])
        want = {"layers": fit.group(1), "mtp": fit.group(2), "kv": str(per_tok[kv]), "as": kv,
                "sliding": fit.group(7), "window": fit.group(8), "recurrent": fit.group(9)}
        got = {"layers": load.group(1), "mtp": load.group(2), "kv": load.group(3), "as": load.group(4),
               "sliding": load.group(5), "window": load.group(6), "recurrent": load.group(7)}
        assert got == want, (name, kv, "fit", want, "load", got)
        checked += 1
    assert checked, "no KV format to compare"
    # R10.32: the JSON form states the same file: the trunk the load built, the
    # blocks it bound, and each format's flat cache as the per-token row the
    # load allocates times the context
    obj = _fit_json(runner_bin, name, ctx)
    assert obj["model"]["layers"] == int(fit.group(1)), obj["model"]
    assert obj["model"]["nextn_blocks_charged"] == (int(fit.group(2)) > 0), obj["model"]
    assert obj["context"]["effective"] == ctx, obj["context"]
    flat = obj["estimate"]["kv_flat_bytes"]
    for kv in FORMATS:
        want = per_tok[kv] * ctx if per_tok[kv] or kv == "f16" else None
        assert flat[kv] == want, (name, kv, flat, per_tok)


def test_a_crlf_stderr_is_read_like_an_lf_one():
    # the Windows form of the two lines this file reads
    fit = (b"fit: (geometry: layers 2, mtp 0, kv f16 256, q8 0, k8v4 0, fp4 0 per token, "
           b"sliding 0 at window 0, recurrent 0)\r\nnext line\r\n")
    load = (b"load: (geometry: layers 2, mtp 0, kv 256 per token as f16, sliding 0 at window 0, "
            b"recurrent 0)\r\n")
    assert _line(_text(fit), "fit").group(3) == "256"
    assert _line(_text(load), "load").group(4) == "f16"
    # and the raw CRLF text is what the patterns do not match
    assert _line(fit.decode(), "fit") is None

