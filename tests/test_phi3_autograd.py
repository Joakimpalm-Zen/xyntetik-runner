"""Differentiate Phi-3's fused projections on both sides of the LongRoPE boundary."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
from test_deltanet_autograd import T, SLOT_NAMES, read_gguf, rms, runner_grads  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
F = torch.nn.functional


def reference(base, adapter):
    cfg, w = read_gguf(base)
    meta, params = read_gguf(adapter)
    for tensor in params.values():
        tensor.requires_grad_()
    emb = w["token_embd.weight"]
    tokens = [3 + (i * 7) % (len(emb) - 4) for i in range(T)]
    x = emb[tokens]
    heads, kv = cfg["phi3.attention.head_count"], cfg["phi3.attention.head_count_kv"]
    hd = x.size(1) // heads
    eps = cfg["phi3.attention.layer_norm_rms_epsilon"]
    which = "long" if T > cfg["phi3.rope.scaling.original_context_length"] else "short"
    factors = w[f"rope_factors_{which}.weight"]
    freq = cfg["phi3.rope.freq_base"] ** (-torch.arange(0, hd, 2, dtype=x.dtype) / hd) / factors
    scale = cfg["phi3.rope.scaling.attn_factor"]
    rot = torch.polar(torch.full_like(freq, scale), torch.arange(T)[:, None, None] * freq)

    def rotate(z):
        phases = torch.complex(*z.chunk(2, dim=-1)) * rot
        return torch.cat((phases.real, phases.imag), -1).transpose(0, 1)

    for layer in range(cfg["phi3.block_count"]):
        def weight(name):
            return w[f"blk.{layer}.{name}.weight"]

        def update(name):
            prefix = f"blk.{layer}.{name}.weight"
            a, b = params[prefix + ".lora_a"], params[prefix + ".lora_b"]
            return (meta["adapter.lora.alpha"] / len(a)) * (b @ a)

        # Stack adapter updates into one matrix for each fused projection.
        qkv = weight("attn_qkv") + torch.cat([update("attn_" + p) for p in "qkv"])
        y = rms(x, weight("attn_norm"), eps) @ qkv.T
        q, k, v = y.view(T, heads + 2 * kv, hd).split([heads, kv, kv], dim=1)
        att = F.scaled_dot_product_attention(rotate(q), rotate(k).repeat_interleave(heads // kv, 0),
                                             v.transpose(0, 1).repeat_interleave(heads // kv, 0), is_causal=True)
        x = x + att.transpose(0, 1).flatten(1) @ (weight("attn_output") + update("attn_output")).T
        gu = weight("ffn_up") + torch.cat([update("ffn_gate"), update("ffn_up")])
        gate, up = (rms(x, weight("ffn_norm"), eps) @ gu.T).chunk(2, dim=-1)
        x = x + (F.silu(gate) * up) @ (weight("ffn_down") + update("ffn_down")).T
    logits = rms(x, w["output_norm.weight"], eps) @ emb.T
    loss = F.cross_entropy(logits[:-1], torch.tensor(tokens[1:]), reduction="sum")
    loss.backward()
    return loss.item(), {name: tensor.grad.flatten() for name, tensor in params.items()}


@pytest.mark.parametrize("original", [T, T - 1], ids=["last-short", "first-long"])
def test_phi3_adapter_gradients(tmp_path, original):
    base = tmp_path / "phi3.gguf"
    # The unfused twin gives make-test-lora the seven logical tensor names and shapes.
    twin = tmp_path / "unfused.gguf"
    generator = [sys.executable, ROOT / "scripts/make-test-model.py"]
    subprocess.run([*generator, "--arch", "phi3", "--longrope-orig", str(original), base],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([*generator, twin], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", twin, tmp_path / "ad"],
                   env=dict(os.environ, LORA_ARCH="phi3"), check=True, stdout=subprocess.DEVNULL)
    adapter = tmp_path / "ad.full.gguf"
    expected, ref = reference(base, adapter)
    loss, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
    assert abs(loss - expected) < 1e-5 * abs(expected), (loss, expected)
    actual = {f"blk.{layer}.{SLOT_NAMES[slot]}.weight.lora_{'ab'[side]}": grad
              for (layer, slot, side), grad in grads.items()}
    assert actual.keys() == ref.keys() and len(ref) == 28
    errors = {key: ((actual[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
    print(f"{len(errors)} gradients, worst relative error {max(errors.values()):.3g}")
    assert max(errors.values()) <= 1e-3, errors
