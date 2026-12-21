"""Float64 autograd check for Flint's dense and sparse blocks.

The sink absorbs probability mass and contributes no value. Selection bias
changes membership only. The shared expert has unit weight. The reference
differentiates the live sigmoid scores while holding the selected set fixed.
"""
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
from test_deltanet_autograd import T, SLOT_NAMES, read_gguf, rms, runner_grads  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def reference(base, adapter, *, router_input=False, check_clamp=False):
    cfg, w = read_gguf(base)
    meta, factors = read_gguf(adapter)
    for tensor in factors.values():
        tensor.requires_grad_()
    for name in factors:
        if name.endswith(".lora_a"):
            key = name[:-7]
            a, b = factors[name], factors[key + ".lora_b"]
            w[key] = w[key] + (meta["adapter.lora.alpha"] / len(a)) * (b @ a)

    h, kv = cfg["flint.attention.head_count"], cfg["flint.attention.head_count_kv"]
    hd = cfg["flint.attention.key_length"]
    eps = cfg["flint.attention.layer_norm_rms_epsilon"]
    pos = torch.arange(T)
    freq = cfg["flint.rope.freq_base"] ** (-torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    theta = (pos[:, None] * freq)[:, None, :]

    def rotate(x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat([a * theta.cos() - b * theta.sin(), b * theta.cos() + a * theta.sin()], -1)

    emb = w["token_embd.weight"]
    tokens = [3 + (i * 7) % (len(emb) - 4) for i in range(T)]
    x = emb[tokens]
    for layer, sliding in enumerate(cfg["flint.attention.sliding_window_pattern"]):
        def weight(name):
            return w[f"blk.{layer}.{name}.weight"]

        norm = rms(x, weight("attn_norm"), eps)
        q = rms((norm @ weight("attn_q").T).view(T, h, hd), weight("attn_q_norm"), eps)
        k = rms((norm @ weight("attn_k").T).view(T, kv, hd), weight("attn_k_norm"), eps)
        v = (norm @ weight("attn_v").T).view(T, kv, hd)
        delta = pos[:, None] - pos
        mask = delta < 0
        if sliding:
            q, k = rotate(q), rotate(k)
            mask |= delta >= cfg["flint.attention.sliding_window"]
        k, v = (t.repeat_interleave(h // kv, dim=1) for t in (k, v))
        logits = torch.einsum("ihd,jhd->hij", q, k) / math.sqrt(hd)
        sinks = weight("attn_sinks")[:, None, None].expand(-1, T, 1)
        dist = torch.softmax(torch.cat([logits.masked_fill(mask, -torch.inf), sinks], -1), -1)
        att = torch.einsum("hij,jhd->ihd", dist[..., :-1], v)
        x = x + att.flatten(1) @ weight("attn_output").T
        norm = rms(x, weight("ffn_norm"), eps)

        def ffn(suffix):
            gate = torch.nn.functional.silu(norm @ weight("ffn_gate" + suffix).T)
            up = norm @ weight("ffn_up" + suffix).T
            return (gate * up) @ weight("ffn_down" + suffix).T

        if layer < cfg["flint.leading_dense_block_count"]:
            x = x + ffn("")
            continue
        if router_input:
            return norm[0].detach(), weight("ffn_gate_inp")
        scores = torch.sigmoid(norm @ weight("ffn_gate_inp").T)
        bias = w.get(f"blk.{layer}.exp_probs_b.bias", 0.0)
        ids = (scores + bias).topk(cfg["flint.expert_used_count"], dim=-1).indices
        prob = scores.gather(1, ids)
        if check_clamp and layer == cfg["flint.leading_dense_block_count"]:
            assert 0 < prob[0].sum() < 2**-14
        if cfg["flint.expert_weights_norm"]:
            prob = prob / prob.sum(-1, keepdim=True).clamp_min(2**-14)
        prob = prob * cfg["flint.expert_weights_scale"]
        g = torch.einsum("te,xfe->txf", norm, weight("ffn_gate_exps"))
        u = torch.einsum("te,xfe->txf", norm, weight("ffn_up_exps"))
        all_experts = torch.einsum("txf,xef->txe", torch.nn.functional.silu(g) * u, weight("ffn_down_exps"))
        x = x + (all_experts[pos[:, None], ids] * prob[..., None]).sum(1) + ffn("_shexp")
    logits = rms(x, w["output_norm.weight"], eps) @ w["output.weight"].T
    loss = torch.nn.functional.cross_entropy(logits[:-1], torch.tensor(tokens[1:]), reduction="sum")
    loss.backward()
    return loss.item(), {name: tensor.grad.flatten() for name, tensor in factors.items()}


def force_clamp(base, adapter):
    # Shift each router row along the first token's input so all logits
    # are below -10.9. The selected pair then sums to less than 2^-14.
    x, w = reference(base, adapter, router_input=True)
    target = -10.9 - 0.1 * torch.arange(len(w), dtype=x.dtype)
    new = w + ((target - w @ x) / x.square().sum())[:, None] * x

    def raw(t):
        return struct.pack(f"<{t.numel()}f", *t.flatten().tolist())

    blob = base.read_bytes()
    assert blob.count(raw(w)) == 1
    base.write_bytes(blob.replace(raw(w), raw(new)))


@pytest.mark.parametrize("mode", ["renorm", "scaled", "clamped"])
def test_flint_gradients(tmp_path, mode, monkeypatch):
    base = tmp_path / "flint.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-flint.py", base, "--sel-bias"],
                   check=True, stdout=subprocess.DEVNULL)
    if mode == "scaled":
        monkeypatch.syspath_prepend(str(ROOT / "scripts"))
        from gguf_fixture import kb, kf
        blob = base.read_bytes()
        fields = [(kb, "expert_weights_norm", True, False), (kf, "expert_weights_scale", 1.0, 0.75)]
        for pack, field, before, after in fields:
            old = pack("flint." + field, before)
            assert blob.count(old) == 1
            blob = blob.replace(old, pack("flint." + field, after))
        base.write_bytes(blob)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   env=dict(os.environ, LORA_ALPHA="4"), check=True, stdout=subprocess.DEVNULL)
    adapter = tmp_path / "ad.full.gguf"
    if mode == "clamped":
        force_clamp(base, adapter)
    expected, ref = reference(base, adapter, check_clamp=mode == "clamped")
    loss, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
    assert abs(loss - expected) < 1e-5 * abs(expected), (loss, expected)
    actual = {f"blk.{layer}.{SLOT_NAMES[slot]}.weight.lora_{'ab'[side]}": grad
              for (layer, slot, side), grad in grads.items()}
    assert actual.keys() == ref.keys()
    errors = {key: ((actual[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
    worst = max(errors, key=errors.get)
    print(f"Flint loss {loss:.8g} vs {expected:.8g}, {len(errors)} buffers, worst {worst} {errors[worst]:.3g}")
    assert errors[worst] <= 1e-3, errors
