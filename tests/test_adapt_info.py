"""`runner --adapt-info`: adapter eligibility of a model file as JSON (R8.9.1).

Inference, serving an adapter and training one are three admission lists.
The command reads the last two from the checks `--lora` and `--train` run, so
the tests check the declared backend and compare a refusal with the loader.
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from harness import find_runner  # noqa: E402


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    exe = find_runner(ROOT)
    if not pathlib.Path(exe).exists():
        pytest.skip("runner not built")
    d = tmp_path_factory.mktemp("adapt")
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(d / "dense.gguf")],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-moe.py", str(d / "moe")],
                   check=True, stdout=subprocess.DEVNULL)
    return exe, d


def _info(exe, model):
    p = subprocess.run([exe, "-m", str(model), "--adapt-info"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    return json.loads(p.stdout)


def test_a_dense_model_serves_and_trains(fx):
    exe, d = fx
    info = _info(exe, d / "dense.gguf")
    assert info["architecture"] == "llama"
    assert info["adapter_serving"]["supported"] is True
    assert info["adapter_serving"]["reason"] is None
    assert info["training"] == {"supported": True, "reason": None, "host": "cpu"}


def test_a_routed_expert_model_serves_and_trains_on_its_attention(fx):
    # R17.3 (2026-10-08): softmax-routed MoE trains an attention-only adapter
    # (the strict FD gate pins this fixture's backward, router term included)
    exe, d = fx
    info = _info(exe, d / "moe.afmoe-plain.gguf")
    assert info["adapter_serving"]["supported"] is True
    assert info["training"]["supported"] is True


def test_a_moe_router_outside_the_backward_does_not_train(fx):
    exe, d = fx
    info = _info(exe, d / "moe.ggroup.gguf")
    assert info["training"]["supported"] is False
    assert info["training"]["reason"] == "group-limited MoE routing"


def test_dual_branch_adapters_report_the_serving_backend(fx):
    exe, d = fx
    info = _info(exe, d / "moe.gemma4-moe-hetero.gguf")
    caps = json.loads(subprocess.check_output([exe, "--caps"]))
    metal = (caps.get("gpu") or {}).get("backend") == "metal"
    assert info["adapter_serving"]["supported"] is True
    assert info["adapter_serving"]["reason"] is None
    assert info["adapter_serving"]["device_kernels"] == ("metal" if metal else None)


def test_the_verdict_is_the_loaders_own(fx):
    """--info adapter and the loader share one verdict (model_lora_serve_supported). lfm2, the family this test once
    held as the refused example, now serves adapters (its convolution blocks' shortconv.in_proj and out_proj): --info
    says so, and --lora loads an lfm2 adapter; an adapter that declares another architecture is refused by its own
    header, which --info (a property of the model) cannot see."""
    exe, d = fx
    model = d / "lfm2.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lfm2.py", model],
                   check=True, stdout=subprocess.DEVNULL)
    info = _info(exe, model)
    assert info["adapter_serving"]["supported"] is True and info["adapter_serving"]["reason"] is None, info
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", str(model), str(d / "lf")], check=True,
                   stdout=subprocess.DEVNULL, env={**os.environ, "LORA_TARGETS": "lfm2"})
    p = subprocess.run([exe, "-m", str(model), "--lora", str(d / "lf.adapter.gguf"), "-p", "hi", "-n", "1",
                        "--gpu", "off"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-400:]
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(d / "b.gguf")],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py",
                    str(d / "b.gguf"), str(d / "fx")], check=True, stdout=subprocess.DEVNULL)
    p = subprocess.run([exe, "-m", str(model), "--lora", str(d / "fx.adapter.gguf"),
                        "-p", "hi", "-n", "1", "--gpu", "off"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    assert p.returncode != 0 and b"does not match the model's" in p.stderr, p.stderr.decode(errors="replace")[-400:]


def _banner(exe, model):
    p = subprocess.run([exe, "-m", str(model), "--adapt-info"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    return p.stderr.decode(errors="replace")


def test_the_gemma4_banner_names_what_the_file_was_verified_on(fx):
    """The MoE variant printed the dense variant's line, a llama.cpp
    token-identity claim it never earned (lab, 2026-10-17)."""
    exe, d = fx
    err = _banner(exe, d / "moe.gemma4-moe.gguf")
    assert "gemma4: MoE variant" in err and "dense variant verified" not in err, err
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--arch", "gemma4",
                    str(d / "g4.gguf")], check=True, stdout=subprocess.DEVNULL)
    err = _banner(exe, d / "g4.gguf")
    assert "gemma4: dense variant verified" in err and "MoE variant" not in err, err


# R8.16: partial-dimension rope trains (the backward's rope transpose rotates
# the same rope_dim dims the forward does, gated in make test on a llama and a
# neox fixture). That refusal was what had kept stablelm out, whose LayerNorm
# the backward has no adjoint for, so LayerNorm is refused by name.
@pytest.mark.parametrize("arch", ["llama", "qwen3"])
def test_partial_dimension_rope_trains(fx, arch):
    exe, d = fx
    f = d / f"{arch}-rope8.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--arch", arch,
                    "--rope-dim", "8", str(f)], check=True, stdout=subprocess.DEVNULL)
    assert _info(exe, f)["training"] == {"supported": True, "reason": None, "host": "cpu"}


def test_apertus_trains_and_gpt_oss_keeps_its_refusal(fx):
    """R8.27: Apertus's ungated xIELU FFN is in the backward; gpt-oss's OAI
    SwiGLU is not, and its refusal now names gpt-oss alone."""
    exe, d = fx
    f = d / "apertus.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--apertus", "LAYERS",
                    str(f)], check=True, stdout=subprocess.DEVNULL)
    assert _info(exe, f)["training"] == {"supported": True, "reason": None, "host": "cpu"}
    info = _info(exe, d / "moe.gptoss-mxfp4.gguf")
    assert info["training"]["supported"] is False
    assert info["training"]["reason"] == "FFN activation not in the backward (gpt-oss)"


def test_layernorm_trains(fx):
    # stablelm's LayerNorm is in the backward (layernorm_bw; tests/test_stablelm.py and test-lora-grad hold it)
    exe, d = fx
    f = d / "stablelm.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--stablelm", str(f)], check=True,
                   stdout=subprocess.DEVNULL)
    info = _info(exe, f)
    assert info["adapter_serving"]["supported"] is True
    assert info["training"] == {"supported": True, "reason": None, "host": "cpu"}


def test_deltanet_adapter_capability_follows_metal_model_admission(fx):
    exe, d = fx
    caps = json.loads(subprocess.check_output([exe, "--caps"]))
    metal = (caps.get("gpu") or {}).get("backend") == "metal"
    for script, eligible in (("ornith", True), ("clef", True), ("qwen4exp", False)):
        base = d / f"{script}.gguf"
        subprocess.run([sys.executable, ROOT / f"scripts/make-test-{script}.py", base],
                       check=True, stdout=subprocess.DEVNULL)
        serving = _info(exe, base)["adapter_serving"]
        assert serving["supported"] is True
        if metal:
            assert serving["device_kernels"] == ("metal" if eligible else None), script
