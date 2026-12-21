"""Independent Qwen3 LoRA gradients through grouped attention and top-eight routing."""
import json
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

    arch = cfg["general.architecture"]
    h, kv = cfg[arch + ".attention.head_count"], cfg[arch + ".attention.head_count_kv"]
    hd = cfg[arch + ".attention.key_length"]
    eps = cfg[arch + ".attention.layer_norm_rms_epsilon"]
    pos = torch.arange(T)
    emb = w["token_embd.weight"]
    tokens = [3 + (i * 7) % (len(emb) - 4) for i in range(T)]
    x = emb[tokens]
    freq = cfg[arch + ".rope.freq_base"] ** (-torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    rot = torch.polar(torch.ones_like(freq), pos[:, None, None] * freq)

    def rotate(x):
        z = torch.complex(*x.chunk(2, dim=-1)) * rot
        return torch.cat((z.real, z.imag), -1).transpose(0, 1)

    for layer in range(cfg[arch + ".block_count"]):
        def weight(name):
            return w[f"blk.{layer}.{name}.weight"]

        norm = rms(x, weight("attn_norm"), eps)
        q = rms((norm @ weight("attn_q").T).view(T, h, hd), weight("attn_q_norm"), eps)
        k = rms((norm @ weight("attn_k").T).view(T, kv, hd), weight("attn_k_norm"), eps)
        v = (norm @ weight("attn_v").T).view(T, kv, hd)
        k = rotate(k)
        if serving:
            k, v = k.half().double(), v.half().double()
        att = torch.nn.functional.scaled_dot_product_attention(
            rotate(q), k.repeat_interleave(h // kv, dim=0),
            v.transpose(0, 1).repeat_interleave(h // kv, dim=0), is_causal=True)
        x = x + att.transpose(0, 1).flatten(1) @ weight("attn_output").T
        norm = rms(x, weight("ffn_norm"), eps)

        if arch == "qwen3":
            activated = torch.nn.functional.silu(norm @ weight("ffn_gate").T)
            x = x + (activated * (norm @ weight("ffn_up").T)) @ weight("ffn_down").T
            continue
        assert arch == "qwen3moe" and cfg["qwen3moe.expert_used_count"] == 8
        scores, ids = (norm @ weight("ffn_gate_inp").T).topk(8)
        prob = torch.softmax(scores, -1)
        g = torch.einsum("te,xfe->txf", norm, weight("ffn_gate_exps"))
        u = torch.einsum("te,xfe->txf", norm, weight("ffn_up_exps"))
        experts = torch.einsum("txf,xef->txe", torch.nn.functional.silu(g) * u, weight("ffn_down_exps"))
        x = x + (experts[pos[:, None], ids] * prob[..., None]).sum(1)
    logits = rms(x, w["output_norm.weight"], eps) @ w.get("output.weight", emb).T
    loss = torch.nn.functional.cross_entropy(logits[:-1], torch.tensor(tokens[1:]), reduction="sum")
    if serving:
        return loss.item()
    loss.backward()
    return tokens, loss.item(), {name: tensor.grad.flatten() for name, tensor in factors.items()}


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen3")
    subprocess.run([sys.executable, ROOT / "scripts/make-test-qwen3moe.py", path / "q"],
                   check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, QWEN3MOE_TEST_EXPERTS="16"))
    return path


@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_qwen3_gradients(tmp_path, models, runner_bin, kind, monkeypatch):
    base = models / f"q-{kind}.gguf"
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
    if kind == "moe":
        # At 1e-2 the finite differences cross expert selection boundaries.
        # At 2.5e-3 all 48 samples resolve without freezing the router.
        monkeypatch.setenv("RUNNER_FD_EPS", "0.0025")
    loss, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
    assert abs(loss - expected) < 1e-5 * abs(expected), (loss, expected)
    actual = {f"blk.{layer}.{SLOT_NAMES[slot]}.weight.lora_{'ab'[side]}": grad
              for (layer, slot, side), grad in grads.items()}
    assert actual.keys() == ref.keys() and len(ref) == (28 if kind == "dense" else 16)
    errors = {key: ((actual[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
    print(f"{len(errors)} gradients, worst relative error {max(errors.values()):.3g}")
    assert max(errors.values()) <= 1e-3, errors
