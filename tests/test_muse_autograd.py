"""Muse Glimmer against float64 PyTorch with the local window active."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
from test_deltanet_autograd import T, SLOT_NAMES, read_gguf, rms, runner_grads  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
F = torch.nn.functional


def reference(base, adapter, *, serving=False):
    info, w = read_gguf(base)
    meta, factors = read_gguf(adapter)
    for tensor in factors.values():
        tensor.requires_grad_()
    for name, a in factors.items():
        if name.endswith(".lora_a"):
            key = name[:-7]
            b = factors[key + ".lora_b"]
            w[key] = w[key] + (meta["adapter.lora.alpha"] / len(a)) * (b @ a)

    cfg = {key.removeprefix("muse-glimmer."): v for key, v in info.items()}
    emb = w["token_embd.weight"]
    tokens = [3 + (i * 7) % (len(emb) - 4) for i in range(T)]
    heads, kv = cfg["attention.head_count"], cfg["attention.head_count_kv"]
    width = cfg["attention.key_length"]
    eps = cfg["attention.layer_norm_rms_epsilon"]
    pos = torch.arange(T)
    age = pos[:, None] - pos
    window = cfg["attention.sliding_window"]
    assert 1 < window < T
    freq = cfg["rope.freq_base"] ** (-torch.arange(0, width, 2, dtype=emb.dtype) / width)
    phase = pos[:, None, None] * freq

    def rotate(x):
        pairs = torch.view_as_complex(x.reshape(T, -1, width // 2, 2))
        return torch.view_as_real(pairs * torch.exp(1j * phase)).flatten(-2)

    x = rms(emb[tokens], 1, eps)
    for layer, local in enumerate(cfg["attention.sliding_window_pattern"]):
        def weight(name):
            return w[f"blk.{layer}.{name}.weight"]

        y = rms(x, weight("attn_norm"), eps)
        q = rms((y @ weight("attn_q").T).view(T, heads, width), weight("attn_q_norm"), eps)
        k = rms((y @ weight("attn_k").T).view(T, kv, width), weight("attn_k_norm"), eps)
        v = (y @ weight("attn_v").T).view(T, kv, width)
        mask = age >= 0
        if local:
            mask &= age < window
            q, k = rotate(q), rotate(k)
        if serving:
            k, v = k.half().double(), v.half().double()
        k, v = (t.repeat_interleave(heads // kv, 1) for t in (k, v))
        attn = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
                                             attn_mask=mask)
        gate = torch.sigmoid(y @ weight("attn_gate").T)
        branch = (attn.transpose(0, 1).flatten(1) * gate) @ weight("attn_output").T
        x = x + rms(branch, weight("post_attention_norm"), 1e-8)
        y = rms(x, weight("ffn_norm"), eps)
        branch = (F.silu(y @ weight("ffn_gate").T) * (y @ weight("ffn_up").T)) @ weight("ffn_down").T
        x = x + rms(branch, weight("post_ffw_norm"), 1e-8)

    cap = cfg["final_logit_softcapping"]
    logits = rms(x, w["output_norm.weight"], eps) @ w["output.weight"].T
    logits = cap * torch.tanh(logits * cfg["logit_scale"] / cap)
    loss = F.cross_entropy(logits[:-1], torch.tensor(tokens[1:]), reduction="sum")
    if serving:
        return tokens, loss.item()
    loss.backward()
    return loss.item(), {name: tensor.grad.flatten() for name, tensor in factors.items()}


@pytest.mark.parametrize("extra", [[], ["--kvist-shape"]], ids=["muse", "kvist"])
def test_muse_gradients(runner_bin, tmp_path, monkeypatch, extra):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from gguf_fixture import ku
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--muse-glimmer", *extra, base],
                   check=True, stdout=subprocess.DEVNULL)
    # Cross the local window in the 14-token gradient probe.
    key = "muse-glimmer.attention.sliding_window"
    src = base.read_bytes()
    old = ku(key, 32)
    assert src.count(old) == 1
    base.write_bytes(src.replace(old, ku(key, 5)))
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   check=True, stdout=subprocess.DEVNULL)
    adapter = tmp_path / "ad.full.gguf"
    tokens, expected = reference(base, adapter, serving=True)
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(tokens))
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    metal = (caps.get("gpu") or {}).get("backend") == "metal"
    for gpu in (("off", "99") if metal else ("off",)):
        raw = subprocess.check_output([runner_bin, "--gpu", gpu, "-m", base, "--lora", adapter,
                                       "--score", "5", "--score-ids", ids, "-c", "256"],
                                      stderr=subprocess.DEVNULL, timeout=120)
        score = json.loads(raw)
        assert score["score_route"]["backend"] == ("cpu" if gpu == "off" else "metal")
        assert score["tokens"] == tokens and len(score["logprobs"]) == T - 1
        assert abs(-sum(score["logprobs"]) - expected) < 0.001
    expected, ref = reference(base, adapter)
    loss, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
    assert abs(loss - expected) < 1e-5 * abs(expected), (loss, expected)
    actual = {f"blk.{layer}.{SLOT_NAMES[slot]}.weight.lora_{'ab'[side]}": grad
              for (layer, slot, side), grad in grads.items()}
    assert actual.keys() == ref.keys() and len(ref) == 112
    errors = {key: ((actual[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
    print(f"Muse Glimmer, {len(ref)} gradient buffers, worst relative L2 error {max(errors.values()):.3g}")
    assert max(errors.values()) <= 1e-3, errors
