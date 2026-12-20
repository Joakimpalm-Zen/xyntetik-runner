"""StableLM 2 LoRA through the publisher architecture with both LayerNorms."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "StableLmForCausalLM"):
    pytest.skip("requires Transformers with StableLM support", allow_module_level=True)

from test_deltanet_autograd import T, SLOT_NAMES, read_gguf, runner_grads  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def reference(base, adapter):
    info, w = read_gguf(base)
    meta, factors = read_gguf(adapter)
    for tensor in factors.values():
        tensor.requires_grad_()
    for name, a in factors.items():
        if name.endswith(".lora_a"):
            key = name[:-7]
            b = factors[key + ".lora_b"]
            w[key] = w[key] + (meta["adapter.lora.alpha"] / len(a)) * (b @ a)

    cfg = {key.removeprefix("stablelm."): v for key, v in info.items()}
    vocab, width = w["token_embd.weight"].shape
    # The GGUF flag conflicts with its two norms. The publisher's config
    # at f3fe6705 leaves use_parallel_residual at its default (False).
    assert cfg["use_parallel_residual"]
    config = transformers.StableLmConfig(
        vocab_size=vocab, hidden_size=width, intermediate_size=cfg["feed_forward_length"],
        num_hidden_layers=cfg["block_count"], num_attention_heads=cfg["attention.head_count"],
        num_key_value_heads=cfg["attention.head_count_kv"], use_qkv_bias=True,
        partial_rotary_factor=0.25, layer_norm_eps=cfg["attention.layer_norm_epsilon"],
        hidden_act="silu", tie_word_embeddings=False, attn_implementation="eager",
    )
    assert not config.use_parallel_residual
    model = transformers.StableLmForCausalLM(config).double().eval()
    params = {"model.embed_tokens.weight": w["token_embd.weight"], "lm_head.weight": w["output.weight"],
              "model.norm.weight": w["output_norm.weight"], "model.norm.bias": w["output_norm.bias"]}
    for layer in range(config.num_hidden_layers):
        for key, dest in (("attn_norm", "input_layernorm"), ("ffn_norm", "post_attention_layernorm"),
                          ("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"),
                          ("attn_v", "self_attn.v_proj"), ("attn_output", "self_attn.o_proj"),
                          ("ffn_gate", "mlp.gate_proj"), ("ffn_up", "mlp.up_proj"),
                          ("ffn_down", "mlp.down_proj")):
            for field in ("weight", "bias"):
                src = f"blk.{layer}.{key}.{field}"
                if src in w:
                    params[f"model.layers.{layer}.{dest}.{field}"] = w[src]
    assert set(dict(model.named_parameters())) == set(params)
    ids = torch.tensor([[3 + (i * 7) % (vocab - 4) for i in range(T)]])
    pred = torch.func.functional_call(model, params, (), {"input_ids": ids, "use_cache": False})
    loss = torch.nn.functional.cross_entropy(pred.logits[0, :-1], ids[0, 1:], reduction="sum")
    loss.backward()
    scores = pred.logits.detach()[0, :-1].log_softmax(dim=-1)
    grads = {name: tensor.grad.flatten() for name, tensor in factors.items()}
    return ids[0].tolist(), scores, loss.item(), grads


def test_layernorm_backward(runner_bin, tmp_path, monkeypatch):
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--stablelm", base],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   check=True, stdout=subprocess.DEVNULL)
    adapter = tmp_path / "ad.full.gguf"
    tokens, scores, loss, ref = reference(base, adapter)
    ids = tmp_path / "tokens.json"
    ids.write_text(json.dumps(tokens))
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    for device in (False, True) if (caps.get("gpu") or {}).get("backend") == "metal" else (False,):
        if device:
            monkeypatch.setenv("RUNNER_TEST_TRAIN_DEV", "1")
        else:
            monkeypatch.delenv("RUNNER_TEST_TRAIN_DEV", raising=False)
        # Exercise the serving kernels independently of the training products.
        # Public scoring rounds the KV cache to fp16, the reference keeps doubles.
        gpu = "99" if device else "off"
        cmd = [runner_bin, "--gpu", gpu, "-m", base, "--lora", adapter, "--score", "256", "--score-ids", ids]
        run = subprocess.run(cmd, capture_output=True, check=True, timeout=120,
                             env=dict(os.environ, RUNNER_SCORE_CHUNKED="1", RUNNER_METAL_MM="0"))
        doc = json.loads(run.stdout)
        route = json.loads(next(line.removeprefix("score: route ") for line in run.stderr.decode().splitlines()
                                if line.startswith("score: route ")))
        assert route["backend"] == ("metal" if device else "cpu") and not route["fallback"]
        assert route["paths"]["keep"]["rows_max"] > 1
        assert doc["tokens"] == tokens and len(doc["top"]) == len(scores) == T - 1
        assert all(len(dict(row)) == 256 for row in doc["top"])
        worst = max(abs(value - expected[token].item()) for row, expected in zip(doc["top"], scores)
                    for token, value in row)
        print(f"StableLM device={device}, worst log-probability error {worst:.3g}")
        assert worst < 0.001
        actual, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
        assert abs(actual - loss) < 1e-5 * abs(loss), (actual, loss)
        buffers = {f"blk.{layer}.{SLOT_NAMES[slot]}.weight.lora_{'ab'[side]}": grad
                   for (layer, slot, side), grad in grads.items()}
        assert buffers.keys() == ref.keys() and len(ref) == 28
        errors = {key: ((buffers[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
        print(f"StableLM device={device}, {len(ref)} buffers, worst relative L2 error {max(errors.values()):.3g}")
        assert max(errors.values()) <= 1e-3, errors
