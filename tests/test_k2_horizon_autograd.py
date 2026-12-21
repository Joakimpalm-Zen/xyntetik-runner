"""Dense K2-Horizon, using per-group RMS and NeoX rotary pairs in float64."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
from test_deltanet_autograd import T, read_gguf, runner_grads  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
F = torch.nn.functional


def reference(base, adapter):
    info, weights = read_gguf(base)
    meta, factors = read_gguf(adapter)
    for tensor in factors.values():
        tensor.requires_grad_()
    for name, a in factors.items():
        if name.endswith(".lora_a"):
            key = name[:-7]
            b = factors[key + ".lora_b"]
            weights[key] = weights[key] + (meta["adapter.lora.alpha"] / len(a)) * (b @ a)
    cfg = {key.removeprefix("k2-horizon."): v for key, v in info.items()}
    emb = weights["token_embd.weight"]
    tokens = [3 + (i * 7) % (len(emb) - 4) for i in range(T)]
    groups = cfg["attention.group_norm_groups"]
    heads, kv = cfg["attention.head_count"], cfg["attention.head_count_kv"]
    width = emb.shape[1] // heads
    freq = cfg["rope.freq_base"] ** (-torch.arange(0, width, 2, dtype=emb.dtype) / width)
    phase = torch.arange(T)[:, None, None] * freq

    def norm(x, w):
        block = x.reshape(T, groups, -1)
        return F.rms_norm(block, (block.size(-1),), eps=cfg["attention.layer_norm_rms_epsilon"]).reshape_as(x) * w

    def rotate(x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * phase.cos() - b * phase.sin(), a * phase.sin() + b * phase.cos()), dim=-1)

    x = emb[tokens]
    for layer in range(cfg["block_count"]):
        def w(name):
            return weights[f"blk.{layer}.{name}.weight"]
        y = norm(x, w("attn_norm"))
        q = rotate((y @ w("attn_q").T).view(T, heads, width))
        k = rotate((y @ w("attn_k").T).view(T, kv, width))
        v = (y @ w("attn_v").T).view(T, kv, width)
        k, v = (t.repeat_interleave(heads // kv, 1) for t in (k, v))
        attn = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
                                             is_causal=True)
        x = x + attn.transpose(0, 1).flatten(1) @ w("attn_output").T
        y = norm(x, w("ffn_norm"))
        x = x + (F.silu(y @ w("ffn_gate").T) * (y @ w("ffn_up").T)) @ w("ffn_down").T
    logits = norm(x, weights["output_norm.weight"]) @ weights["output.weight"].T
    loss = F.cross_entropy(logits[:-1], torch.tensor(tokens[1:]), reduction="sum")
    loss.backward()
    return tokens, loss.item(), {name: t.grad.flatten() for name, t in factors.items()}


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_group_norm_gradients(runner_bin, tmp_path, groups):
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--k2-horizon", str(groups), base],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   check=True, stdout=subprocess.DEVNULL)
    adapter = tmp_path / "ad.full.gguf"
    tokens, expected, ref = reference(base, adapter)
    assert len(ref) == 28
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(tokens))
    # The public scorer uses half-precision K/V, unlike the derivative check.
    for gpu in ("off", "auto"):
        raw = subprocess.check_output([runner_bin, "--gpu", gpu, "-m", base, "--lora", adapter,
                                       "--score", "5", "--score-ids", ids, "-c", "256"],
                                      stderr=subprocess.DEVNULL, timeout=120)
        score = json.loads(raw)
        assert score["tokens"] == tokens and len(score["logprobs"]) == T - 1
        assert abs(-sum(score["logprobs"]) - expected) < 0.001
    loss, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
    assert abs(loss - expected) < 1e-5 * abs(expected), (loss, expected)
    names = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
    actual = {f"blk.{layer}.{names[slot]}.weight.lora_{'ab'[side]}": grad
              for (layer, slot, side), grad in grads.items()}
    assert actual.keys() == ref.keys()
    errors = {key: ((actual[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
    assert max(errors.values()) <= 1e-3, errors
