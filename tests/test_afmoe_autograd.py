"""Differentiate Trinity's published equations with a live top-k router.

Arcee's modeling_afmoe.py at e2ef4a3b defines the four norms, gated
attention, and expert combination. Compute all experts before gathering
the selected rows. No routing choices or activations come from Runner.
"""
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

    h, kv = cfg["afmoe.attention.head_count"], cfg["afmoe.attention.head_count_kv"]
    hd = cfg["afmoe.attention.key_length"]
    eps = cfg["afmoe.attention.layer_norm_rms_epsilon"]
    pos = torch.arange(T)
    freq = cfg["afmoe.rope.freq_base"] ** (-torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    theta = (pos[:, None] * freq)[:, None, :]

    def rotate(x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat([a * theta.cos() - b * theta.sin(), b * theta.cos() + a * theta.sin()], -1)

    emb = w["token_embd.weight"]
    tokens = [3 + (i * 7) % (len(emb) - 4) for i in range(T)]
    x = emb[tokens] * math.sqrt(emb.shape[1])
    delta = pos[:, None] - pos
    window = cfg["afmoe.attention.sliding_window"]
    assert T > window
    routes = []
    for layer in range(cfg["afmoe.block_count"]):
        def weight(name):
            return w[f"blk.{layer}.{name}.weight"]

        norm = rms(x, weight("attn_norm"), eps)
        q = rms((norm @ weight("attn_q").T).view(T, h, hd), weight("attn_q_norm"), eps)
        k = rms((norm @ weight("attn_k").T).view(T, kv, hd), weight("attn_k_norm"), eps)
        v = (norm @ weight("attn_v").T).view(T, kv, hd)
        mask = delta >= 0
        if (layer + 1) % 4:
            q, k = rotate(q), rotate(k)
            mask &= delta < window
        att = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1), k.repeat_interleave(h // kv, 1).transpose(0, 1),
            v.repeat_interleave(h // kv, 1).transpose(0, 1), attn_mask=mask)
        gate = torch.sigmoid(norm @ weight("attn_gate").T)
        att = att.transpose(0, 1).flatten(1) * gate
        x = x + rms(att @ weight("attn_output").T, weight("post_attention_norm"), eps)
        norm = rms(x, weight("ffn_norm"), eps)

        def ffn(suffix):
            g = torch.nn.functional.silu(norm @ weight("ffn_gate" + suffix).T)
            up = norm @ weight("ffn_up" + suffix).T
            return (g * up) @ weight("ffn_down" + suffix).T

        if layer < cfg["afmoe.leading_dense_block_count"]:
            branch = ffn("")
        else:
            scores = torch.sigmoid(norm @ weight("ffn_gate_inp").T)
            bias = w[f"blk.{layer}.exp_probs_b.bias"]
            ids = (scores + bias).topk(cfg["afmoe.expert_used_count"], dim=-1).indices
            routes.extend(dict(pos=i, layer=layer, experts=selected) for i, selected in enumerate(ids.tolist()))
            prob = scores.gather(1, ids)
            prob = cfg["afmoe.expert_weights_scale"] * prob / (prob.sum(-1, keepdim=True) + 1e-20)
            g = torch.einsum("te,xfe->txf", norm, weight("ffn_gate_exps"))
            u = torch.einsum("te,xfe->txf", norm, weight("ffn_up_exps"))
            all_down = torch.einsum("txf,xef->txe", torch.nn.functional.silu(g) * u, weight("ffn_down_exps"))
            branch = (all_down[pos[:, None], ids] * prob[..., None]).sum(1) + ffn("_shexp")
        x = x + rms(branch, weight("post_ffw_norm"), eps)
    logits = rms(x, w["output_norm.weight"], eps) @ w["output.weight"].T
    loss = torch.nn.functional.cross_entropy(logits[:-1], torch.tensor(tokens[1:]), reduction="sum")
    loss.backward()
    return routes, loss.item(), {name: tensor.grad.flatten() for name, tensor in factors.items()}


def test_trinity_backward(runner_bin, tmp_path, monkeypatch):
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-afmoe.py", base],
                   env=dict(os.environ, AFMOE_TEST_EXPERTS="16", AFMOE_TEST_USED="4"),
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   check=True, stdout=subprocess.DEVNULL)
    adapter = tmp_path / "ad.full.gguf"
    monkeypatch.delenv("RUNNER_MOE_REPLAY", raising=False)
    routes, loss, ref = reference(base, adapter)
    assert len(routes) == 4 * T
    replay = tmp_path / "routes.jsonl"
    replay.write_text("".join(json.dumps(r) + "\n" for r in routes))
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    for device in (False, True) if (caps.get("gpu") or {}).get("backend") == "metal" else (False,):
        if device:
            monkeypatch.setenv("RUNNER_TEST_TRAIN_DEV", "1")
        else:
            monkeypatch.delenv("RUNNER_TEST_TRAIN_DEV", raising=False)
        # Directional probes can cross the top-k boundary. Fix only membership
        # for those probes, and require the analytic gradients to be unchanged.
        monkeypatch.delenv("RUNNER_MOE_REPLAY", raising=False)
        actual, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32")
        monkeypatch.setenv("RUNNER_MOE_REPLAY", str(replay))
        fixed, pinned = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
        assert fixed == actual and pinned.keys() == grads.keys()
        assert all(torch.equal(grads[key], pinned[key]) for key in grads)
        assert abs(actual - loss) < 1e-5 * abs(loss), (actual, loss)
        buffers = {f"blk.{layer}.{SLOT_NAMES[slot]}.weight.lora_{'ab'[side]}": grad
                   for (layer, slot, side), grad in grads.items()}
        assert buffers.keys() == ref.keys() and len(ref) == 60
        errors = {key: ((buffers[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
        print(f"Trinity device={device}, {len(ref)} buffers, worst relative L2 error {max(errors.values()):.3g}")
        assert max(errors.values()) <= 1e-4, errors
