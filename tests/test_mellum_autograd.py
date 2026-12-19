"""Mellum gradients through local attention, global YaRN and softmax routing."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
from test_deltanet_autograd import T, SLOT_NAMES, read_gguf, rms, runner_grads  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def reference(base, adapter, *, serving=False):
    cfg, w = read_gguf(base)
    meta, factors = read_gguf(adapter)
    for tensor in factors.values():
        tensor.requires_grad_()
    for name in factors:
        if name.endswith(".lora_a"):
            key = name[:-7]
            a, b = factors[name], factors[key + ".lora_b"]
            w[key] = w[key] + (meta["adapter.lora.alpha"] / len(a)) * (b @ a)

    h, kv = cfg["mellum.attention.head_count"], cfg["mellum.attention.head_count_kv"]
    hd = cfg["mellum.attention.key_length"]
    eps = cfg["mellum.attention.layer_norm_rms_epsilon"]
    pos = torch.arange(T)
    emb = w["token_embd.weight"]
    tokens = [3 + (i * 7) % (len(emb) - 4) for i in range(T)]
    x = emb[tokens]
    for layer, sliding in enumerate(cfg["mellum.attention.sliding_window_pattern"]):
        def weight(name):
            return w[f"blk.{layer}.{name}.weight"]

        norm = rms(x, weight("attn_norm"), eps)
        q = rms((norm @ weight("attn_q").T).view(T, h, hd), weight("attn_q_norm"), eps)
        k = rms((norm @ weight("attn_k").T).view(T, kv, hd), weight("attn_k_norm"), eps)
        v = (norm @ weight("attn_v").T).view(T, kv, hd)
        delta = pos[:, None] - pos
        mask = delta >= 0
        base_freq = cfg["mellum.rope.freq_base_swa" if sliding else "mellum.rope.freq_base"]
        index = torch.arange(hd // 2, dtype=torch.float64)
        freq = base_freq ** (-2 * index / hd)
        scale = 1.0
        if sliding:
            mask &= delta < cfg["mellum.attention.sliding_window"]
        else:
            def rope(field):
                return cfg["mellum.rope.scaling." + field]

            def dim(beta):
                return hd * math.log(rope("original_context_length") / (math.tau * beta)) / (2 * math.log(base_freq))

            low = max(math.floor(dim(rope("yarn_beta_fast"))), 0)
            high = min(math.ceil(dim(rope("yarn_beta_slow"))), hd - 1)
            blend = ((index - low) / (high - low)).clamp(0, 1)
            freq = torch.lerp(freq, freq / rope("factor"), blend)
            scale = rope("yarn_attn_factor")
        rot = torch.polar(torch.full_like(freq, scale), pos[:, None, None] * freq)

        def rotate(x):
            z = torch.complex(*x.chunk(2, dim=-1)) * rot
            return torch.cat((z.real, z.imag), -1).transpose(0, 1)

        k = rotate(k)
        if serving:
            k, v = k.half().double(), v.half().double()
        att = torch.nn.functional.scaled_dot_product_attention(
            rotate(q), k.repeat_interleave(h // kv, dim=0),
            v.transpose(0, 1).repeat_interleave(h // kv, dim=0), attn_mask=mask)
        x = x + att.transpose(0, 1).flatten(1) @ weight("attn_output").T
        norm = rms(x, weight("ffn_norm"), eps)
        scores, ids = (norm @ weight("ffn_gate_inp").T).topk(cfg["mellum.expert_used_count"])
        prob = torch.softmax(scores, -1)
        g = torch.einsum("te,xfe->txf", norm, weight("ffn_gate_exps"))
        u = torch.einsum("te,xfe->txf", norm, weight("ffn_up_exps"))
        experts = torch.einsum("txf,xef->txe", torch.nn.functional.silu(g) * u, weight("ffn_down_exps"))
        x = x + (experts[pos[:, None], ids] * prob[..., None]).sum(1)
    logits = rms(x, w["output_norm.weight"], eps) @ w["output.weight"].T
    loss = torch.nn.functional.cross_entropy(logits[:-1], torch.tensor(tokens[1:]), reduction="sum")
    if serving:
        return loss.item()
    loss.backward()
    return tokens, loss.item(), {name: tensor.grad.flatten() for name, tensor in factors.items()}


def test_mellum_gradients(tmp_path, monkeypatch, runner_bin):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from gguf_fixture import ku
    subprocess.run([sys.executable, ROOT / "scripts/make-test-mellum.py", tmp_path / "m"],
                   check=True, stdout=subprocess.DEVNULL)
    base = tmp_path / "m.gguf"
    # Cross the local window with the gradient probe's 14 tokens.
    field = "mellum.attention.sliding_window"
    blob = base.read_bytes()
    assert blob.count(ku(field, 16)) == 1
    base.write_bytes(blob.replace(ku(field, 16), ku(field, 5)))
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, LORA_ALPHA="4"))
    adapter = tmp_path / "ad.full.gguf"
    tokens, expected, ref = reference(base, adapter)
    serving = reference(base, adapter, serving=True)
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(tokens))
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    metal = (caps.get("gpu") or {}).get("backend") == "metal"
    for gpu in (("off", "99") if metal else ("off",)):
        doc = json.loads(subprocess.check_output(
            [runner_bin, "-m", base, "--lora", adapter, "--gpu", gpu, "-c", "256",
             "--score", "5", "--score-ids", ids], stderr=subprocess.DEVNULL, timeout=120))
        assert doc["score_route"]["backend"] == ("cpu" if gpu == "off" else "metal")
        assert doc["tokens"] == tokens and len(doc["logprobs"]) == T - 1
        # The serving cache rounds to f16. The gradient probe uses f32.
        score = -sum(doc["logprobs"])
        print(gpu, score, serving, expected)
        assert abs(score - serving) < .001
    loss, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
    assert abs(loss - expected) < 1e-5 * abs(expected), (loss, expected)
    actual = {f"blk.{layer}.{SLOT_NAMES[slot]}.weight.lora_{'ab'[side]}": grad
              for (layer, slot, side), grad in grads.items()}
    assert actual.keys() == ref.keys() and len(ref) == 32
    errors = {key: ((actual[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
    print(f"{len(errors)} gradients, worst relative error {max(errors.values()):.3g}")
    assert max(errors.values()) <= 1e-3, errors
