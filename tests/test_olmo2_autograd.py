"""OLMo 2 and 3 LoRA gradients against merged projections in float64."""
import math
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
    meta, factors = read_gguf(adapter)
    for param in factors.values():
        param.requires_grad_()
    for name, a in factors.items():
        if name.endswith(".lora_a"):
            key = name[:-7]
            b = factors[key + ".lora_b"]
            w[key] = w[key] + (meta["adapter.lora.alpha"] / len(a)) * (b @ a)

    emb = w["token_embd.weight"]
    tokens = [3 + (i * 7) % (len(emb) - 4) for i in range(T)]
    x = emb[tokens]
    heads, kv = cfg["olmo2.attention.head_count"], cfg["olmo2.attention.head_count_kv"]
    hd = x.size(1) // heads
    eps = cfg["olmo2.attention.layer_norm_rms_epsilon"]
    pos = torch.arange(T)
    delta = pos[:, None] - pos
    base_freq = cfg["olmo2.rope.freq_base"]
    idx = torch.arange(hd // 2, dtype=x.dtype)
    plain = base_freq ** (-2 * idx / hd)
    pattern = cfg.get("olmo2.attention.sliding_window_pattern", [False] * cfg["olmo2.block_count"])
    for layer, sliding in enumerate(pattern):
        def weight(name):
            return w[f"blk.{layer}.{name}.weight"]

        mask = delta >= 0
        freq, scale = plain, 1.0
        if sliding:
            assert T > cfg["olmo2.attention.sliding_window"]
            mask &= delta < cfg["olmo2.attention.sliding_window"]
        elif cfg.get("olmo2.rope.scaling.type") == "yarn":
            origin = cfg["olmo2.rope.scaling.original_context_length"]
            factor = cfg["olmo2.rope.scaling.factor"]

            def dim(beta):
                return hd * math.log(origin / (math.tau * beta)) / (2 * math.log(base_freq))

            lo = max(math.floor(dim(32)), 0)
            hi = min(math.ceil(dim(1)), hd - 1)
            blend = ((idx - lo) / max(hi - lo, .001)).clamp(0, 1)
            freq = torch.lerp(plain, plain / factor, blend)
            scale = 1.0 + .1 * math.log(factor)
        rot = torch.polar(torch.full_like(freq, scale), pos[:, None, None] * freq)

        def project(name, count):
            full = rms(x @ weight(name).T, weight(name + "_norm"), eps)
            z = torch.complex(*full.view(T, count, hd).chunk(2, dim=-1)) * rot
            return torch.cat((z.real, z.imag), -1).transpose(0, 1)

        q, k = project("attn_q", heads), project("attn_k", kv)
        v = (x @ weight("attn_v").T).view(T, kv, hd).transpose(0, 1)
        att = F.scaled_dot_product_attention(q, k.repeat_interleave(heads // kv, 0),
                                             v.repeat_interleave(heads // kv, 0), attn_mask=mask)
        out = att.transpose(0, 1).flatten(1) @ weight("attn_output").T
        x = x + rms(out, weight("post_attention_norm"), eps)
        mlp = F.silu(x @ weight("ffn_gate").T) * (x @ weight("ffn_up").T)
        x = x + rms(mlp @ weight("ffn_down").T, weight("post_ffw_norm"), eps)
    logits = rms(x, w["output_norm.weight"], eps) @ w["output.weight"].T
    loss = F.cross_entropy(logits[:-1], torch.tensor(tokens[1:]), reduction="sum")
    loss.backward()
    return loss.item(), {name: tensor.grad.flatten() for name, tensor in factors.items()}


@pytest.mark.parametrize("options", [("--plain",), (), ("--gqa",), ("--wide", "--head-dim", "32")])
def test_olmo2_gradients(tmp_path, options):
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-olmo2.py", base, *options],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   check=True, stdout=subprocess.DEVNULL)
    adapter = tmp_path / "ad.full.gguf"
    expected, ref = reference(base, adapter)
    loss, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
    assert abs(loss - expected) < 1e-5 * abs(expected), (loss, expected)
    actual = {f"blk.{layer}.{SLOT_NAMES[slot]}.weight.lora_{'ab'[side]}": grad
              for (layer, slot, side), grad in grads.items()}
    assert actual.keys() == ref.keys() and len(ref) == 56
    errors = {key: ((actual[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
    print(f"{len(errors)} gradients, worst relative error {max(errors.values()):.3g}")
    assert max(errors.values()) <= 1e-3, errors
