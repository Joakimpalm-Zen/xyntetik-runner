"""Qwen4 mixer gradients against the publisher implementation in Transformers 5.27.0.

Use unmodified sparse selection and routing. A finite difference on a fixed
route cannot detect a forward and a backward that share an indexing error.
"""

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.27.0":
    pytest.skip("Qwen4 reference requires Transformers 5.27.0", allow_module_level=True)

from test_deltanet_autograd import SLOT_NAMES, read_gguf
from transformers.models.qwen4_moe import modeling_qwen4_moe as q

ROOT = Path(__file__).resolve().parents[1]


def fixture_config():
    c = q.Qwen4MoeTextConfig(
        output_gate_type="sigmoid",
        vocab_size=259,
        hidden_size=32,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["indexed_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [2, 1, 1],
        },
        hc_count=4,
        hc_lowrank=16,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=4,
        bos_token_id=1,
        eos_token_id=2,
        ple_layer_ids=[2],
        ple_embed_dim=32,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=37,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=2,
    )
    c._attn_implementation = "eager"
    c._experts_implementation = "eager"
    return c


def reference_weights(base, adapter, sparse):
    conf = fixture_config()
    if not sparse:
        conf.indexer_budget = 40
    m = q.Qwen4MoeForCausalLM(conf).eval().requires_grad_(False)
    assert conf._attn_implementation == conf._experts_implementation == "eager"
    metadata, w = read_gguf(base)
    meta, factors = read_gguf(adapter)
    for k, v in factors.items():
        factors[k] = v.float().requires_grad_()
    for k, v in factors.items():
        if not k.endswith(".lora_a"):
            continue
        name = k[:-7]
        b = factors[name + ".lora_b"]
        w[name] = w[name].float() + (meta["adapter.lora.alpha"] / len(v)) * (b @ v)
    weights = {}

    def put(n, v):
        assert n not in weights
        weights[n] = v.float() if v.is_floating_point() else v

    put("model.embed_tokens.weight", w["token_embd.weight"])
    put("lm_head.weight", w["output.weight"])
    # GGUF folds the unit offset into the RMS weights. The gated
    # DeltaNet normalization alone uses a direct multiplier.
    for l in range(4):
        pre = f"model.layers.{l}."

        def W(n, l=l):
            return w[f"blk.{l}.{n}.weight"]

        for mod, key in [("attn_hyper_connection.", "hc_attn_"), ("mlp_hyper_connection.", "hc_ffn_")] + (
            [("output", "output_hc_")] if not l else []
        ):
            out = mod == "output"
            for dest, part in [
                ("hc_norm", "norm"),
                ("input_mix_weight_down", "down"),
                ("input_mix_weight_up", "up"),
                ("block_inject_weight", "inject"),
            ]:
                if out and part == "inject":
                    continue
                v = w[key + part + ".weight"] if out else W(key + part)
                put(
                    ("model.hyper_connection_mixer." if out else pre + mod) + dest + ".weight",
                    v - 1 if part == "norm" else v,
                )
        put(pre + "mlp.gate.weight", W("ffn_gate_inp"))
        put(pre + "mlp.experts.gate_up_proj", torch.cat([W("ffn_gate_exps"), W("ffn_up_exps")], 1))
        put(pre + "mlp.experts.down_proj", W("ffn_down_exps"))
        put(pre + "mlp.shared_expert_gate.weight", W("ffn_gate_inp_shexp")[None])
        for part in ("gate", "up", "down"):
            put(pre + "mlp.shared_expert." + part + "_proj.weight", W("ffn_" + part + "_shexp"))
        if l == 1:
            ple = pre + "ple."
            for a, b in [
                ("key_proj", "key"),
                ("value_proj", "value"),
                ("norm_key", "norm_key"),
                ("norm_query", "norm_query"),
                ("norm_conv", "norm_conv"),
                ("conv1d", "conv1d"),
            ]:
                v = W("ple_" + b)
                put(
                    ple + a + ".weight",
                    v - 1 if b.startswith("norm") else v.unsqueeze(1) if b == "conv1d" else v,
                )
            emb = ple + "ple_embedding."
            put(emb + "ngram_embedding.weight", w["per_layer_token_embd.weight"])
            for a, b in [
                ("layer_multipliers", "layer_multipliers"),
                ("ngram_heads_vocab_sizes", "head_vocab_sizes"),
                ("ngram_heads_offsets", "head_offsets"),
            ]:
                put(emb + a, torch.tensor(metadata["qwen4exp.ple." + b]))
        if l < 3:
            lin = pre + "linear_attn."
            put(lin + "A_log", torch.log(-w[f"blk.{l}.ssm_a"]))
            put(lin + "dt_bias", w[f"blk.{l}.ssm_dt.bias"])
            put(lin + "conv1d.weight", W("ssm_conv1d").unsqueeze(1))
            for a, b in [
                ("norm", "ssm_norm"),
                ("out_proj", "ssm_out"),
                ("in_proj_a", "ssm_alpha"),
                ("in_proj_b", "ssm_beta"),
                ("in_proj_z", "attn_gate"),
                ("in_proj_qkv", "attn_qkv"),
            ]:
                put(lin + a + ".weight", W(b))
        else:
            attn = pre + "self_attn."
            for a, b in [
                ("q_proj", "attn_q"),
                ("k_proj", "attn_k"),
                ("v_proj", "attn_v"),
                ("o_proj", "attn_output"),
                ("q_norm", "attn_q_norm"),
                ("k_norm", "attn_k_norm"),
                ("indexer.q_layernorm", "indexer.q_norm"),
                ("indexer.k_layernorm", "indexer.k_norm"),
            ]:
                put(attn + a + ".weight", W(b) - 1 if b.endswith("_norm") else W(b))
            put(attn + "indexer.index_qk_proj.weight", torch.cat([W("indexer.q_proj"), W("indexer.k_proj")]))
    # GGUF stores DeltaNet value heads in (multiplier, group) order.
    # The publisher groups consecutive values under each key. Undo the
    # permutation on every value axis, including conv and output columns,
    # after folding the adapter so its gradients stay in GGUF order.
    def reindex(t):
        return t.reshape(2, 2, -1).transpose(0, 1).reshape(t.shape)

    for l in range(3):
        pre = f"model.layers.{l}.linear_attn."
        for proj in [
            "in_proj_qkv.weight",
            "in_proj_z.weight",
            "in_proj_b.weight",
            "in_proj_a.weight",
            "dt_bias",
            "A_log",
            "conv1d.weight",
            "out_proj.weight",
        ]:
            z = weights[pre + proj]
            if proj == "out_proj.weight":
                z = z.T

            if proj in ["in_proj_qkv.weight", "conv1d.weight"]:
                z = torch.cat([z[:32], reindex(z[32:])])
            else:
                z = reindex(z)
            weights[pre + proj] = z.T if proj == "out_proj.weight" else z
    assert weights.keys() == m.state_dict().keys(), weights.keys() ^ m.state_dict().keys()
    for k, v in m.state_dict().items():
        assert weights[k].shape == v.shape, (k, weights[k].shape, v.shape)
    return m, weights, factors


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    d = tmp_path_factory.mktemp("qwen4-reference")
    env = {**os.environ, "QWEN4EXP_TEST_EXPERTS": "256", "QWEN4EXP_TEST_USED": "8"}
    for kind in ("split", "fused", "sparse"):
        opts = {
            **env,
            "QWEN4EXP_TEST_FUSED": str(int(kind != "split")),
            "QWEN4EXP_TEST_TOPK": "8" if kind == "sparse" else "40",
        }
        subprocess.run(
            [sys.executable, ROOT / "scripts/make-test-qwen4exp.py", d / f"{kind}.gguf"],
            check=True,
            env=opts,
            stdout=subprocess.DEVNULL,
        )
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-lora.py", d / "split.gguf", d / "ad"],
        check=True,
        env=dict(os.environ, LORA_TARGETS="qwen35"),
        stdout=subprocess.DEVNULL,
    )
    return d


def gradient_dump(base, adapter, path, device):
    exe = ROOT / ("test-qwen4-train-grad.exe" if sys.platform == "win32" else "test-qwen4-train-grad")
    if not exe.exists():
        pytest.skip("build test-qwen4-train-grad first")
    env = {**os.environ, "RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"}
    for key in ("RUNNER_MOE_REPLAY", "RUNNER_QSA_REPLAY", "RUNNER_TEST_TRAIN_DEV"):
        env.pop(key, None)
    if device:
        env["RUNNER_TEST_TRAIN_DEV"] = "1"
    subprocess.run([exe, base, adapter, "dump", path], check=True, cwd=ROOT, env=env, timeout=240)
    return path.read_bytes()


@pytest.mark.parametrize("sparse", [False, True])
def test_mixer_gradients_match_publisher(fixtures, tmp_path, runner_bin, sparse):
    adapter = fixtures / "ad.full.gguf"
    base = fixtures / ("sparse.gguf" if sparse else "fused.gguf")
    raw = gradient_dump(base, adapter, tmp_path / "cpu.bin", False)
    caps = json.loads(subprocess.check_output([runner_bin, "--caps"]))
    if (caps.get("gpu") or {}).get("backend") == "metal":
        assert gradient_dump(base, adapter, tmp_path / "metal.bin", True) == raw
    if not sparse:
        assert gradient_dump(fixtures / "split.gguf", adapter, tmp_path / "split.bin", False) == raw
    # The fused and split fixtures carry identical weights. Reading the
    # unfused version avoids duplicating Runner's projection splitter.
    m, weights, factors = reference_weights(fixtures / "split.gguf", adapter, sparse)
    ids = torch.tensor([([3, 73, 81, 33, 2, 55, 17, 81, 9, 3, 65, 16, 97] * 3)[:38]])
    out = torch.func.functional_call(m, weights, (), {"input_ids": ids, "use_cache": False})
    loss = torch.nn.functional.cross_entropy(out.logits[0, :-1], ids.flatten()[1:], reduction="sum")
    loss.backward()
    assert abs(float(loss.detach()) - struct.unpack_from("<d", raw)[0]) < 0.0002
    assert len(factors) == 38
    errors = {}
    idx = 8
    while idx < len(raw):
        l, s, b, n = struct.unpack_from("<4i", raw, idx)
        idx += 16
        key = f"blk.{l}.{SLOT_NAMES[s]}.weight.lora_" + ("ab"[b])
        g = torch.tensor(struct.unpack_from(f"<{n}f", raw, idx))
        idx += n * 4
        y = factors.pop(key).grad.flatten()
        assert torch.isfinite(y).all() and y.norm() > 0
        errors[key] = float((g - y).norm() / y.norm())
    assert idx == len(raw) and not factors
    assert max(errors.values()) < 1e-3, errors
    print(f"{len(errors)} gradients, worst relative error {max(errors.values()):.3g}")
