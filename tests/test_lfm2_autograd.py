"""LFM2 short convolution and attention in float64 using depthwise conv1d."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
from test_deltanet_autograd import T, read_gguf, runner_grads

F = torch.nn.functional
ROOT = Path(__file__).resolve().parents[1]


def reference(base, adapter):
    info, weights = read_gguf(base)
    meta, factors = read_gguf(adapter)
    for t in factors.values():
        t.requires_grad_()
    for name, a in factors.items():
        if name.endswith(".lora_a"):
            key = name[:-7]
            b = factors[key + ".lora_b"]
            weights[key] = weights[key] + (meta["adapter.lora.alpha"] / len(a)) * (b @ a)
    arch = info["general.architecture"]
    cfg = {key.removeprefix(arch + "."): v for key, v in info.items()}
    emb = weights["token_embd.weight"]
    tokens = [3 + (i * 7) % (len(emb) - 4) for i in range(T)]
    heads = cfg["attention.head_count"]
    width = emb.shape[1] // heads
    freq = cfg["rope.freq_base"] ** (-torch.arange(0, width, 2, dtype=emb.dtype) / width)
    phase = torch.arange(T)[:, None, None] * freq

    def norm(x, w):
        return F.rms_norm(x, (x.size(-1),), weight=w, eps=cfg["attention.layer_norm_rms_epsilon"])

    def rotate(x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * phase.cos() - b * phase.sin(), a * phase.sin() + b * phase.cos()), dim=-1)

    x = emb[tokens]
    for layer, kv in enumerate(cfg["attention.head_count_kv"]):
        def w(name, layer=layer):
            return weights[f"blk.{layer}.{name}.weight"]

        y = norm(x, w("attn_norm"))
        if kv:
            q = rotate(norm((y @ w("attn_q").T).view(T, heads, width), w("attn_q_norm")))
            k = rotate(norm((y @ w("attn_k").T).view(T, kv, width), w("attn_k_norm")))
            v = (y @ w("attn_v").T).view(T, kv, width)
            k, v = (t.repeat_interleave(heads // kv, 1) for t in (k, v))
            attn = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
                                                 is_causal=True)
            x = x + attn.transpose(0, 1).flatten(1) @ w("attn_output").T
        else:
            b, c, u = (y @ w("shortconv.in_proj").T).chunk(3, dim=-1)
            kernel = w("shortconv.conv")
            history = F.pad((u * b).T, (kernel.shape[1] - 1, 0))
            z = F.conv1d(history, kernel[:, None], groups=kernel.shape[0])
            x = x + (c * z.T) @ w("shortconv.out_proj").T
        y = norm(x, w("ffn_norm"))
        if layer < cfg.get("leading_dense_block_count", cfg["block_count"]):
            x = x + (F.silu(y @ w("ffn_gate").T) * (y @ w("ffn_up").T)) @ w("ffn_down").T
        else:
            scores = (y @ w("ffn_gate_inp").T).sigmoid()
            bias = weights[f"blk.{layer}.exp_probs_b.bias"]
            selected = (scores + bias).topk(cfg["expert_used_count"]).indices
            gates = scores.gather(1, selected)
            if cfg.get("expert_weights_norm", True):
                gates = gates / gates.sum(1, keepdim=True).clamp_min(2**-14)

            def project(name, t):
                return torch.einsum("tkoi,tki->tko", w(f"ffn_{name}_exps")[selected], t)
            z = y[:, None].expand(-1, selected.shape[1], -1)
            hidden = F.silu(project("gate", z)) * project("up", z)
            x = x + (gates[..., None] * project("down", hidden)).sum(1)
    logits = norm(x, weights["token_embd_norm.weight"]) @ emb.T
    loss = F.cross_entropy(logits[:-1], torch.tensor(tokens[1:]), reduction="sum")
    loss.backward()
    return tokens, loss.item(), {name: t.grad.flatten() for name, t in factors.items()}


@pytest.mark.parametrize("kernel", [2, 3, 8])
@pytest.mark.parametrize("moe", [False, True])
def test_shortconv(runner_bin, tmp_path, kernel, moe):
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lfm2.py", base, "--l-cache", str(kernel),
                    *(["--moe"] if moe else [])], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   check=True, stdout=subprocess.DEVNULL,
                   env={**os.environ, "LORA_TARGETS": "lfm2", "LORA_ALPHA": "4"})
    adapter = tmp_path / "ad.adapter.gguf"
    tokens, expected, ref = reference(base, adapter)
    assert len(ref) == (34 if moe else 58)
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(tokens))
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    metal = (caps.get("gpu") or {}).get("backend") == "metal"
    # Serving uses a half-precision cache. The derivative check uses float32.
    for gpu in (("off", "99") if metal else ("off",)):
        raw = subprocess.check_output([runner_bin, "--gpu", gpu, "-m", base, "--lora", adapter,
                                       "--score", "5", "--score-ids", ids, "-c", "256"],
                                      stderr=subprocess.DEVNULL, timeout=120)
        score = json.loads(raw)
        assert score["tokens"] == tokens and len(score["logprobs"]) == T - 1
        diff = abs(-sum(score["logprobs"]) - expected)
        assert score["score_route"]["backend"] == ("metal" if gpu == "99" else "cpu")
        assert diff < 0.001
    loss, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
    assert abs(loss - expected) < 1e-5 * abs(expected), (loss, expected)
    names = dict(enumerate(["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]))
    names.update({11: "shortconv.out_proj", 14: "shortconv.in_proj"})
    actual = {f"blk.{layer}.{names[slot]}.weight.lora_{'ab'[side]}": grad
              for (layer, slot, side), grad in grads.items()}
    assert actual.keys() == ref.keys()
    errors = {key: ((actual[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
    print(f"kernel {kernel}, MoE {moe}, {len(errors)} gradients, worst relative error {max(errors.values()):.3g}")
    assert max(errors.values()) <= 1e-3, errors
