"""Spark LoRA against float64 PyTorch, including the frozen per-head gate."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
from test_deltanet_autograd import T, SLOT_NAMES, read_gguf, rms, runner_grads  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
F = torch.nn.functional


def reference(base, adapter, *, serving):
    info, w = read_gguf(base)
    meta, factors = read_gguf(adapter)
    cfg = {key.removeprefix("spark2_5."): value for key, value in info.items()}
    heads, kv = cfg["attention.head_count"], cfg["attention.head_count_kv"]
    width = cfg["attention.key_length"]
    eps = cfg["attention.layer_norm_rms_epsilon"]
    pattern = cfg["attention.sliding_window_pattern"]
    window = cfg["attention.sliding_window"]
    assert 1 < window < T
    for tensor in factors.values():
        tensor.requires_grad_()
    emb = w["token_embd.weight"]
    tokens = [3 + (i * 7) % (len(emb) - 4) for i in range(T)]
    pos = torch.arange(T)
    age = pos[:, None] - pos
    x = emb[tokens]
    for layer, local in enumerate(pattern):
        prefix = f"blk.{layer}."
        suffix = "_swa" if local else ""
        dim = cfg["rope.dimension_count" + suffix]
        theta = cfg["rope.freq_base" + suffix]
        phase = pos[:, None, None] * theta ** (-torch.arange(0, dim, 2, dtype=x.dtype) / dim)

        def rotate(t):
            a, b = t[..., :dim].chunk(2, -1)
            z = torch.complex(a, b) * torch.exp(1j * phase)
            return torch.cat((z.real, z.imag, t[..., dim:]), -1)

        def weight(name):
            return w[prefix + name + ".weight"]

        def update(name, mat=None):
            key = prefix + name + ".weight"
            a, b = (factors[key + ".lora_" + s] for s in "ab")
            return (weight(name) if mat is None else mat) + (meta["adapter.lora.alpha"] / len(a)) * (b @ a)

        qkv = weight("attn_qkv").split([heads * width, kv * width, kv * width])
        y = rms(x, weight("attn_norm"), eps)
        q, k, v = [(y @ update("attn_" + name, mat).T).reshape(T, -1, width)
                   for name, mat in zip("qkv", qkv)]
        q, k = rotate(q), rotate(k)
        if serving:
            k, v = k.half().double(), v.half().double()
        k, v = (t.repeat_interleave(heads // kv, 1) for t in (k, v))
        mask = age >= 0
        if local:
            mask &= age < window
        att = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
                                             attn_mask=mask)
        gate = torch.sigmoid(y @ weight("attn_gate").T).unsqueeze(-1)
        x = x + (att.transpose(0, 1) * gate).flatten(1) @ update("attn_output").T
        y = rms(x, weight("ffn_norm"), eps)
        x = x + (F.gelu(y @ update("ffn_gate").T) * (y @ update("ffn_up").T)) @ update("ffn_down").T

    logits = rms(x, w["output_norm.weight"], eps) @ w.get("output.weight", emb).T
    loss = F.cross_entropy(logits[:-1], torch.tensor(tokens[1:]), reduction="sum")
    if serving:
        return tokens, loss.item()
    loss.backward()
    return loss.item(), {name: tensor.grad.flatten() for name, tensor in factors.items()}


@pytest.mark.parametrize("extra", [["--spark-tied"], ["--spark-all-swa"]], ids=["mixed", "local"])
def test_spark_gradients(runner_bin, tmp_path, monkeypatch, extra):
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--spark2-5", *extra, base],
                   check=True, stdout=subprocess.DEVNULL)
    # The source fixtures normally use the same base in both layer types.
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from gguf_fixture import kf
    old = kf("spark2_5.rope.freq_base", 10000.0)
    data = base.read_bytes()
    assert data.count(old) == 1
    base.write_bytes(data.replace(old, kf("spark2_5.rope.freq_base", 500000.0)))
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   check=True, stdout=subprocess.DEVNULL)
    adapter = tmp_path / "ad.full.gguf"
    assert ("output.weight" in read_gguf(base)[1]) == ("--spark-tied" not in extra)
    tokens, expected = reference(base, adapter, serving=True)
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(tokens))
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    metal = (caps.get("gpu") or {}).get("backend") == "metal"
    target, ref = reference(base, adapter, serving=False)
    for gpu in (("off", "99") if metal else ("off",)):
        raw = subprocess.check_output([runner_bin, "--gpu", gpu, "-m", base, "--lora", adapter,
                                       "--score", "5", "--score-ids", ids, "-c", "256"],
                                      stderr=subprocess.DEVNULL, timeout=120)
        score = json.loads(raw)
        assert score["score_route"]["backend"] == ("cpu" if gpu == "off" else "metal")
        assert score["tokens"] == tokens and len(score["logprobs"]) == T - 1
        assert abs(-sum(score["logprobs"]) - expected) < 0.001
        if gpu == "off":
            monkeypatch.delenv("RUNNER_TEST_TRAIN_DEV", raising=False)
        else:
            monkeypatch.setenv("RUNNER_TEST_TRAIN_DEV", "1")
        loss, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
        assert abs(loss - target) < 1e-5 * abs(target), (loss, target)
        actual = {f"blk.{layer}.{SLOT_NAMES[slot]}.weight.lora_{'ab'[side]}": grad
                  for (layer, slot, side), grad in grads.items()}
        assert actual.keys() == ref.keys() and len(ref) == 112
        errors = {key: ((actual[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
        print(f"Spark gpu={gpu}, {len(ref)} gradient buffers, worst relative L2 error {max(errors.values()):.3g}")
        assert max(errors.values()) <= 1e-3, errors
