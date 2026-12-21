"""DeepSeek-V2-Lite LoRA against an independent float64 PyTorch backward.

The dense and MoE fixtures exercise all MLA projections. The latter also
checks gradients flowing through the shared expert, the selected experts
and the softmax over all experts. Top-k membership comes from the forward.
The finite difference harness uses f32 cache rows to avoid half rounding.
"""
import math
import os
import pathlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
from test_deltanet_autograd import T, read_gguf, rms, runner_grads  # noqa: E402
from test_deepseek2 import yarn_inv_freq  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
SLOTS = {0: "attn_q", 3: "attn_output", 4: "ffn_gate", 5: "ffn_up", 6: "ffn_down",
         12: "attn_kv_a_mqa", 13: "attn_kv_b"}


def reference(base, adapter):
    meta, weights = read_gguf(base)
    cfg, factors = read_gguf(adapter)
    for tensor in factors.values():
        tensor.requires_grad_()

    def field(name):
        return meta["deepseek2." + name]

    def linear(x, layer, name):
        key = f"blk.{layer}.{name}.weight"
        weight = weights[key]
        if key + ".lora_a" in factors:
            a = factors[key + ".lora_a"]
            b = factors[key + ".lora_b"]
            weight = weight + (cfg["adapter.lora.alpha"] / a.shape[0]) * (b @ a)
        return x @ weight.T

    eps = field("attention.layer_norm_rms_epsilon")
    heads = field("attention.head_count")
    hd, vd = field("attention.key_length"), field("attention.value_length")
    rd = field("rope.dimension_count")
    factor = field("rope.scaling.factor")
    scale = (1 + field("rope.scaling.yarn_log_multiplier") * math.log(factor)) ** 2 / math.sqrt(hd)
    freq = yarn_inv_freq(rd, field("rope.freq_base"), factor, field("rope.scaling.original_context_length"))
    angles = torch.outer(torch.arange(T, dtype=torch.float64), torch.tensor(freq, dtype=torch.float64))
    rotation = torch.polar(torch.ones_like(angles), angles)

    def rotate(x):
        z = torch.view_as_complex(x.contiguous().reshape(*x.shape[:-1], rd // 2, 2))
        return torch.view_as_real(z * rotation[:, None, :]).flatten(-2)

    emb = weights["token_embd.weight"]
    tokens = [3 + (i * 7) % (len(emb) - 4) for i in range(T)]
    x = emb[tokens]
    for layer in range(field("block_count")):
        def weight(name):
            return weights[f"blk.{layer}.{name}.weight"]

        norm = rms(x, weight("attn_norm"), eps)
        q = linear(norm, layer, "attn_q").view(T, heads, hd)
        q = torch.cat((q[..., :-rd], rotate(q[..., -rd:])), dim=-1)
        down = linear(norm, layer, "attn_kv_a_mqa")
        latent = rms(down[:, :-rd], weight("attn_kv_a_norm"), eps)
        up = linear(latent, layer, "attn_kv_b").view(T, heads, hd - rd + vd)
        shared = rotate(down[:, None, -rd:]).expand(-1, heads, -1)
        k = torch.cat((up[..., :-vd], shared), dim=-1)
        scores = torch.einsum("ihd,jhd->hij", q, k) * scale
        causal = torch.ones(T, T, dtype=torch.bool).triu(1)
        probs = torch.softmax(scores.masked_fill(causal, -torch.inf), dim=-1)
        attn = torch.einsum("hij,jhd->ihd", probs, up[..., -vd:])
        x = x + linear(attn.flatten(1), layer, "attn_output")
        norm = rms(x, weight("ffn_norm"), eps)
        if f"blk.{layer}.ffn_gate_inp.weight" not in weights:
            hidden = torch.nn.functional.silu(linear(norm, layer, "ffn_gate")) * linear(norm, layer, "ffn_up")
            x = x + linear(hidden, layer, "ffn_down")
            continue
        router = torch.softmax(linear(norm, layer, "ffn_gate_inp"), dim=-1)
        top, ids = router.topk(field("expert_used_count"), dim=-1)
        gate = torch.einsum("te,xfe->txf", norm, weight("ffn_gate_exps"))
        up = torch.einsum("te,xfe->txf", norm, weight("ffn_up_exps"))
        experts = torch.einsum("txf,xef->txe", torch.nn.functional.silu(gate) * up, weight("ffn_down_exps"))
        # V2-Lite keeps the selected probabilities without normalizing them again.
        routed = (experts[torch.arange(T)[:, None], ids] * top[..., None]).sum(1)
        sg = torch.nn.functional.silu(linear(norm, layer, "ffn_gate_shexp"))
        shared = linear(sg * linear(norm, layer, "ffn_up_shexp"), layer, "ffn_down_shexp")
        x = x + routed + shared
    logits = rms(x, weights["output_norm.weight"], eps) @ weights.get("output.weight", emb).T
    loss = torch.nn.functional.cross_entropy(logits[:-1], torch.tensor(tokens[1:]), reduction="sum")
    loss.backward()
    return loss.item(), {name: tensor.grad.flatten() for name, tensor in factors.items()}


@pytest.mark.parametrize("moe", [False, True])
def test_mla_backward_against_autograd(tmp_path, moe):
    base = tmp_path / "ds.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--arch", "deepseek2",
                    *(["--ds2-moe"] if moe else []), base], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   env=dict(os.environ, LORA_TARGETS="mla", LORA_ALPHA="4" if moe else "8"),
                   check=True, stdout=subprocess.DEVNULL)
    adapter = tmp_path / "ad.full.gguf"
    loss, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
    expected, ref = reference(base, adapter)
    assert abs(loss - expected) < 1e-5 * abs(expected), (loss, expected)
    actual = {f"blk.{layer}.{SLOTS[slot]}.weight.lora_{'ab'[side]}": grad
              for (layer, slot, side), grad in grads.items()}
    assert actual.keys() == ref.keys()
    errors = {key: ((actual[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
    worst = max(errors, key=errors.get)
    print(f"MLA MoE={moe} loss {loss:.8g} vs {expected:.8g}, {len(errors)} buffers, worst {worst} {errors[worst]:.3g}")
    assert errors[worst] <= 1e-3, errors
