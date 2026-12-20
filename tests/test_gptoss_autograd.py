"""Differentiate the native Transformers GPT-OSS decoder on a small biased expert model."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers", minversion="5.16.1")
from transformers import GptOssConfig, GptOssForCausalLM  # noqa: E402
from test_deltanet_autograd import T, SLOT_NAMES, read_gguf, runner_grads  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def reference(base, adapter):
    cfg, w = read_gguf(base)
    meta, factors = read_gguf(adapter)
    for tensor in factors.values():
        tensor.requires_grad_()
    for name, a in factors.items():
        if name.endswith(".lora_a"):
            key = name[:-7]
            b = factors[key + ".lora_b"]
            w[key] = w[key] + (meta["adapter.lora.alpha"] / len(a)) * (b @ a)

    emb = w["token_embd.weight"]
    size = emb.shape[1]
    heads = cfg["gpt-oss.attention.head_count"]
    config = GptOssConfig(
        vocab_size=len(emb), hidden_size=size, intermediate_size=cfg["gpt-oss.expert_feed_forward_length"],
        num_hidden_layers=cfg["gpt-oss.block_count"], num_attention_heads=heads,
        num_key_value_heads=cfg["gpt-oss.attention.head_count_kv"], head_dim=size // heads,
        num_local_experts=cfg["gpt-oss.expert_count"], num_experts_per_tok=cfg["gpt-oss.expert_used_count"],
        sliding_window=cfg["gpt-oss.attention.sliding_window"], max_position_embeddings=256,
        rope_parameters={"rope_type": "default", "rope_theta": cfg["gpt-oss.rope.freq_base"]},
        rms_norm_eps=cfg["gpt-oss.attention.layer_norm_rms_epsilon"],
        attn_implementation="eager", experts_implementation="eager")
    model = GptOssForCausalLM(config).double().eval()
    assert config.layer_types == ["sliding_attention", "full_attention"] and T > config.sliding_window
    state = {"model.embed_tokens.weight": emb, "lm_head.weight": emb, "model.norm.weight": w["output_norm.weight"]}
    for i in range(config.num_hidden_layers):
        src, dst = f"blk.{i}.", f"model.layers.{i}."
        state[dst + "input_layernorm.weight"] = w[src + "attn_norm.weight"]
        state[dst + "post_attention_layernorm.weight"] = w[src + "post_attention_norm.weight"]
        state[dst + "self_attn.sinks"] = w[src + "attn_sinks.weight"]
        for proj, slot in zip("qkvo", ("q", "k", "v", "output")):
            key = dst + f"self_attn.{proj}_proj."
            weight = w[src + f"attn_{slot}.weight"]
            state[key + "weight"] = weight
            state[key + "bias"] = w[src + f"attn_{slot}.bias"]
        for suffix, ending in (("weight", ""), ("bias", "_bias")):
            state[dst + "mlp.router." + suffix] = w[src + "ffn_gate_inp." + suffix]
            # Transformers interleaves gate and up channels along the output dimension.
            gate, up, down = [w[src + f"ffn_{part}_exps.{suffix}"] for part in ("gate", "up", "down")]
            if suffix == "weight":
                gate, up, down = (t.transpose(1, 2) for t in (gate, up, down))
            state[dst + "mlp.experts.gate_up_proj" + ending] = torch.stack((gate, up), -1).flatten(-2)
            state[dst + "mlp.experts.down_proj" + ending] = down
    assert state.keys() == dict(model.named_parameters()).keys()
    tokens = torch.tensor([[3 + (t * 7) % (len(emb) - 4) for t in range(T)]])
    routes = []

    def capture(module, args, output):
        layer = len(routes) // T
        routes.extend(dict(pos=t, layer=layer, experts=ids) for t, ids in enumerate(output[2].tolist()))

    for layer in model.model.layers:
        layer.mlp.router.register_forward_hook(capture)
    logits = torch.func.functional_call(model, state, (tokens,), {"use_cache": False}).logits
    loss = torch.nn.functional.cross_entropy(logits[0, :-1], tokens[0, 1:], reduction="sum")
    loss.backward()
    return routes, loss.item(), {name: tensor.grad.flatten() for name, tensor in factors.items()}


def test_gptoss_backward(runner_bin, tmp_path, monkeypatch):
    base = tmp_path / "moe.gptoss-train.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-moe.py", tmp_path / "moe"],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   check=True, stdout=subprocess.DEVNULL)
    adapter = tmp_path / "ad.full.gguf"
    routes, loss, ref = reference(base, adapter)
    assert len(routes) == 2 * T
    replay = tmp_path / "routes.jsonl"
    replay.write_text("".join(json.dumps(r) + "\n" for r in routes))
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    for device in (False, True) if (caps.get("gpu") or {}).get("backend") == "metal" else (False,):
        if device:
            monkeypatch.setenv("RUNNER_TEST_TRAIN_DEV", "1")
        else:
            monkeypatch.delenv("RUNNER_TEST_TRAIN_DEV", raising=False)
        monkeypatch.delenv("RUNNER_MOE_REPLAY", raising=False)
        actual, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
        monkeypatch.setenv("RUNNER_MOE_REPLAY", str(replay))
        fixed, pinned = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
        assert actual == fixed and grads.keys() == pinned.keys()
        assert all(torch.equal(grads[key], pinned[key]) for key in grads)
        assert abs(actual - loss) < 1e-5 * abs(loss), (actual, loss)
        buffers = {f"blk.{layer}.{SLOT_NAMES[slot]}.weight.lora_{'ab'[side]}": grad
                   for (layer, slot, side), grad in grads.items()}
        assert buffers.keys() == ref.keys() and len(ref) == 16
        errors = {key: ((buffers[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
        print(f"GPT-OSS device={device}, {len(ref)} buffers, worst relative L2 error {max(errors.values()):.3g}")
        assert max(errors.values()) <= 1e-4, errors
