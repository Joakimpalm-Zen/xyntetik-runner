"""Differentiate Gemma 4's two FFN branches and removed-attention blocks in float64.

Read the fixture weights directly, folding each LoRA update into its base
matrix. The reference uses ordinary tensor operations and autograd, and
compares every adapter gradient to the runner's loss with float32 KV.
"""
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
from test_deltanet_autograd import T, SLOT_NAMES, read_gguf, rms, runner_grads  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def reference(base, adapter):
    meta, w = read_gguf(base)
    cfg = {k[7:]: v for k, v in meta.items() if k.startswith("gemma4.")}
    info, factors = read_gguf(adapter)
    for t in factors.values():
        t.requires_grad_()
    for name, a in factors.items():
        if name.endswith(".lora_a"):
            key = name[:-7]
            b = factors[key + ".lora_b"]
            w[key] = w[key] + (info["adapter.lora.alpha"] / len(a)) * (b @ a)

    emb = w["token_embd.weight"]
    tokens = [3 + (i * 7) % (len(emb) - 4) for i in range(T)]
    x = emb[tokens] * math.sqrt(emb.shape[1])

    def heads(key, layer):
        counts = cfg["attention." + key]
        return counts[layer] if isinstance(counts, list) else counts

    eps = cfg["attention.layer_norm_rms_epsilon"]
    sliding = cfg.get("attention.sliding_window_pattern", [False] * cfg["block_count"])

    def rotate(t):
        hd = t.shape[-1]
        freq = cfg["rope.freq_base"] ** (-torch.arange(0, hd, 2, dtype=torch.float64) / hd)
        theta = (torch.arange(T)[:, None] * freq)[:, None, :]
        a, b = t.chunk(2, dim=-1)
        return torch.cat([a * theta.cos() - b * theta.sin(), b * theta.cos() + a * theta.sin()], -1)

    def gelu(y):
        return torch.nn.functional.gelu(y, approximate="tanh")

    for layer in range(cfg["block_count"]):
        prefix = f"blk.{layer}."

        def weight(name, suffix="weight"):
            return w[prefix + name + "." + suffix]

        def norm(y, name):
            return rms(y, weight(name), eps) if prefix + name + ".weight" in w else y

        h, kv = heads("head_count", layer), heads("head_count_kv", layer)
        if h:
            hd = cfg["attention.key_length_swa" if sliding[layer] else "attention.key_length"]
            y = norm(x, "attn_norm")
            q = rotate(norm((y @ weight("attn_q").T).view(T, h, hd), "attn_q_norm"))
            raw = (y @ weight("attn_k").T).view(T, kv, hd)
            k = rotate(norm(raw, "attn_k_norm"))
            # The full layers of the heterogeneous fixture share the
            # unnormalized projection for keys and values.
            value = (y @ weight("attn_v").T).view(T, kv, hd) if prefix + "attn_v.weight" in w else raw
            v = rms(value, 1.0, eps)
            k, v = (t.repeat_interleave(h // kv, dim=1) for t in (k, v))
            scores = torch.einsum("ihd,jhd->hij", q, k)
            delta = torch.arange(T)[:, None] - torch.arange(T)
            masked = delta < 0
            if sliding[layer]:
                masked |= delta >= cfg["attention.sliding_window"]
            probs = torch.softmax(scores.masked_fill(masked, -torch.inf), -1)
            att = torch.einsum("hij,jhd->ihd", probs, v).flatten(1)
            x = x + norm(att @ weight("attn_output").T, "post_attention_norm")
        if prefix + "ffn_gate.weight" not in w:
            x = x * w.get(prefix + "layer_output_scale.weight", 1.0)
            continue
        y = norm(x, "ffn_norm")
        dense = (gelu(y @ weight("ffn_gate").T) * (y @ weight("ffn_up").T)) @ weight("ffn_down").T
        if "expert_count" in cfg:
            router = rms(x, weight("ffn_gate_inp", "scale"), eps) / math.sqrt(x.shape[1])
            logits = router @ weight("ffn_gate_inp").T
            values, ids = logits.topk(cfg["expert_used_count"], dim=-1)
            weights = values.softmax(-1) * weight("ffn_down_exps", "scale")[ids]
            y = norm(x, "pre_ffw_norm_2")
            gu = torch.einsum("te,xfe->txf", y, weight("ffn_gate_up_exps"))
            gate, up = gu.chunk(2, dim=-1)
            experts = torch.einsum("txf,xef->txe", gelu(gate) * up, weight("ffn_down_exps"))
            routed = (experts[torch.arange(T)[:, None], ids] * weights[..., None]).sum(1)
            dense = norm(dense, "post_ffw_norm_1") + norm(routed, "post_ffw_norm_2")
        x = (x + norm(dense, "post_ffw_norm")) * w.get(prefix + "layer_output_scale.weight", 1.0)
    logits = rms(x, w["output_norm.weight"], eps) @ w.get("output.weight", emb).T
    cap = cfg.get("final_logit_softcapping")
    if cap:
        logits = torch.tanh(logits / cap) * cap
    loss = torch.nn.functional.cross_entropy(logits[:-1], torch.tensor(tokens[1:]), reduction="sum")
    loss.backward()
    return loss.item(), {name: t.grad.flatten() for name, t in factors.items()}


@pytest.mark.parametrize("shape", ["dual", "top2", "hetero", "attn:1", "mlp:1", "attn:1,mlp:0", "attn:0,mlp:0"])
def test_gemma_gradients(tmp_path, shape, monkeypatch):
    def generate(script, *args):
        subprocess.run([sys.executable, ROOT / "scripts" / script, *args],
                       check=True, stdout=subprocess.DEVNULL)

    if shape in ("dual", "top2", "hetero"):
        if shape == "top2":
            monkeypatch.setenv("MOE_TEST_GEMMA4_FOUR", "1")
        # Use the same alpha as the strict finite-difference fixtures.
        # The full buffer comparison includes every coordinate.
        monkeypatch.setenv("LORA_ALPHA", "2")
        generate("make-test-moe.py", tmp_path / "moe")
        base = tmp_path / ("moe.gemma4-moe-hetero.gguf" if shape == "hetero" else "moe.gemma4-moe.gguf")
    else:
        runner = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
        dense, base = tmp_path / "dense.gguf", tmp_path / "removed.gguf"
        generate("make-test-model.py", "--arch", "gemma4", dense)
        subprocess.run([runner, "--gpu", "off", "-m", dense, "--quantize", base,
                        "--remove-sublayer", shape], check=True, capture_output=True)
    generate("make-test-lora.py", base, tmp_path / "ad")
    adapter = tmp_path / "ad.full.gguf"
    if shape == "top2":
        meta, tensors = read_gguf(base)
        assert "blk.1.post_ffw_norm.weight" not in tensors
        assert meta["gemma4.expert_count"] == 4 and meta["gemma4.expert_used_count"] == 2
    expected, ref = reference(base, adapter)
    loss, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
    assert abs(loss - expected) < 1e-5 * abs(expected), (loss, expected)
    actual = {f"blk.{layer}.{SLOT_NAMES[slot]}.weight.lora_{'ab'[side]}": grad
              for (layer, slot, side), grad in grads.items()}
    assert actual.keys() == ref.keys()
    errors = {key: ((actual[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
    worst = max(errors, key=errors.get)
    print(f"Gemma 4 {shape} loss {loss:.8g} vs {expected:.8g}, {len(errors)} buffers, "
          f"worst {worst} {errors[worst]:.3g}")
    assert errors[worst] <= 1e-3, errors
