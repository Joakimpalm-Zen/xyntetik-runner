"""Compare every NemoChonk log probability with an independent PyTorch model.

The synthetic model uses three residual streams, recurrent GDP blocks,
indexed multi-query attention and routed MXFP4 experts. The last 15
positions need the sparse selector. Decode the weights into float64,
including the expert permutation. Use PyTorch's FP8 conversions, causal
masks and convolution. Treat FP8 and Q8 activation
rounding steps as straight-through in the differentiable reference.
"""

import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gguf_fixture as gf


def load(model):
    with model.open("rb") as f:
        m, infos, end = gf.read_header(f)
    align = m.get("general.alignment", 32)
    base = (end + align - 1) // align * align
    buf = bytearray(model.read_bytes())
    w = {}
    for name, dims, typ, toff in infos:
        if name.startswith(f"blk.{m['nemochonk.block_count'] - 1}."):  # MTP head
            continue

        def data(count, dtype, offset=base + toff):
            return torch.frombuffer(buf, dtype=dtype, count=count, offset=offset)

        n = math.prod(dims)
        if typ in [gf.T_F32, gf.T_BF16]:
            x = data(n, torch.float32 if typ == gf.T_F32 else torch.bfloat16)
        elif typ == gf.T_Q8_0:
            block = data(n // 32 * 34, torch.uint8).reshape(-1, 34)
            x = block[:, 2:].view(torch.int8) * block[:, :2].view(torch.float16).double()
        else:
            assert typ == gf.T_MXFP4
            block = data(n // 32 * 17, torch.uint8).reshape(-1, 17)
            val = torch.cat([block[:, 1:] % 16, block[:, 1:] // 16], 1).long()
            grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.double)
            x = (1 - 2 * (val // 8)) * grid[val % 8] * torch.exp2(block[:, 0:1].double() - 127)
        w[name.removesuffix(".weight")] = x.double().reshape(dims[::-1])
    return {k.removeprefix("nemochonk."): v for k, v in m.items() if k.startswith("nemochonk.")}, w


def rms(x, scale, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * scale


def gdp(x, w, m, eps):
    # Three ordered Householder updates for each decayed state.
    n = len(x)
    h = m["ssm.group_count"]
    k = m["ssm.state_size"]
    v = m["ssm.inner_size"] // h
    rows = torch.cat([F.linear(x, w["attn_" + key]) for key in "qkv"], dim=1)
    kernel = w["ssm_conv1d"]
    y = F.conv1d(F.pad(rows.T[None], (kernel.shape[1] - 1, 0)), kernel[:, None], groups=rows.size(1))
    q, keys, values = F.silu(y[0].T).split([h * k, 3 * h * k, 3 * h * v], dim=-1)

    def unit(z):
        return z * torch.rsqrt(z.square().sum(-1, keepdim=True) + 1e-6)

    q = unit(q.view(n, h, k)) / math.sqrt(k)
    keys = unit(keys.reshape(n, 3, h, k))
    values = values.reshape(n, 3, h, v)
    decay = (w["ssm_a"] * F.softplus(F.linear(x, w["ssm_alpha"], w["ssm_dt.bias"]))).exp()
    beta = F.linear(x, w["ssm_beta"]).sigmoid().reshape(n, 3, h)
    state = x.new_zeros(h, k, v)
    out = []
    for i in range(n):
        state = state * decay[i, :, None, None]
        for j in range(3):
            key = keys[i, j, :, None, :]
            error = values[i, j, :, None, :] - key @ state
            state = state + beta[i, j, :, None, None] * (key.transpose(1, 2) @ error)
        out.append((q[i, :, None, :] @ state).squeeze(1))
    z = torch.stack(out) * F.silu(F.linear(x, w["attn_gate"])).reshape(n, h, v)
    return F.linear(rms(z, w["ssm_norm"].view(h, v), eps).flatten(1), w["attn_output"])


def fp8(x):
    scale = torch.exp2((x.abs().amax(-1, keepdim=True) / 448).log2().ceil()).clamp_min(2**-126)
    y = (x / scale).to(torch.float8_e4m3fn).double() * scale
    return x + (y - x).detach()


def mqa(x, w, m):
    nh = m["attention.head_count"]
    top = m["attention.indexer.top_k"]
    q = F.linear(x, w["attn_q"]).view(len(x), nh, -1)
    k, v = [fp8(F.linear(x, w["attn_" + s])) for s in "kv"]
    mask = torch.ones(len(x), len(x), dtype=torch.bool).tril()
    if len(x) > top:
        # Only the selected set matters. Stable ties favor earlier keys.
        ih = m["attention.indexer.head_count"]

        def ln(y, s):
            key = "indexer." + s + "_norm"
            return F.layer_norm(y, (y.size(-1),), w[key], w[key + ".bias"], m["attention.layer_norm_epsilon"])

        ik = fp8(ln(F.linear(x, w["indexer.attn_k"]), "k"))
        iq = fp8(F.linear(ln(x, "q"), w["indexer.attn_q_b"]).view(len(x), ih, -1))
        weight = F.linear(x, w["indexer.proj"])
        scores = torch.einsum("thk,th->tk", (iq @ ik.T).relu(), weight)
        selected = scores.masked_fill(~mask, -torch.inf).argsort(dim=-1, descending=True, stable=True)[
            :, :top
        ]
        mask = mask & torch.zeros_like(mask).scatter(1, selected, True)
    y = F.scaled_dot_product_attention(q.transpose(0, 1), k[None], v[None], attn_mask=mask)
    return F.linear(y.transpose(0, 1).flatten(1), w["attn_output"])


def activate(x):
    return (16 * torch.tanh(x.relu() / 16)).square()


def quantize(x):
    block = x.unflatten(-1, (-1, 32))
    scale = (block.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-30)
    q = block.sign() * torch.floor(block.abs() / scale + 0.5) * scale
    return x + (q.flatten(-2) - x).detach()


def moe(x, w, m, b, eps):
    scores = F.linear(x, w["ffn_gate_inp"]).sigmoid()
    winners = (scores + w["exp_probs_b.bias"]).argsort(dim=-1, stable=True, descending=True)[
        :, : m["expert_used_count"]
    ]
    weights = F.normalize(scores.gather(1, winners), p=1, dim=1) * m["expert_weights_scale"]
    perm = torch.tensor(m["expert_permutation"]).reshape(-1, m["expert_count"])[b]

    def stack(which):
        return torch.cat([w["ffn_" + which + "_exps_" + key] for key in ("hot", "warm")])[perm[winners]]

    z = quantize(F.linear(x, w["ffn_latent_down"]))
    hidden = activate(torch.einsum("tkei,ti->tke", stack("up"), z))
    outputs = torch.einsum("tkie,tke->tki", stack("down"), quantize(hidden))
    routed = torch.einsum("tki,tk->ti", outputs, weights)
    return F.linear(rms(routed, w["ffn_routed_norm"], eps), w["ffn_latent_up"])


def forward(m, weights, ids):
    eps = m["attention.layer_norm_rms_epsilon"]
    state = weights["token_embd"][ids, None, :].expand(-1, 3, -1)

    def read(w, s, n):
        return rms(w["hc_" + s + "_read"] @ state, w[n + "_norm"], eps)

    def write(w, s, delta):
        return w["hc_" + s + "_mix"] @ state + w["hc_" + s + "_write"][:, None] * delta[:, None]

    for b in range(m["block_count"] - m["nextn_predict_layers"]):
        prefix = f"blk.{b}."
        w = {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
        # The router reads the streams before the mixer, the shared expert after it.
        shortcut = read(w, "moe", "ffn_pre_exp") if "hc_moe_read" in w else None
        x = read(w, "attn", "attn")
        y = gdp(x, w, m, eps) if "ssm_a" in w else mqa(x, w, m)
        state = write(w, "attn", y)
        if "ffn_norm" in w:
            x = read(w, "ffn", "ffn")
            suffix = "_shexp" if shortcut is not None else ""
            y = F.linear(activate(F.linear(x, w["ffn_up" + suffix])), w["ffn_down" + suffix])
            if shortcut is not None:
                y = y + moe(shortcut, w, m, b, eps)
            state = write(w, "ffn", y)
    return F.linear(read(weights, "head", "output"), weights["output"])


def with_adapter(path, weights):
    # The sparse indexer chooses a set of keys. Its own attn_k is frozen.
    names = {"attn_q", "attn_k", "attn_v", "attn_output", "ssm_alpha", "ssm_beta", "attn_gate",
             "ffn_up", "ffn_down", "ffn_up_shexp", "ffn_down_shexp"}
    targets = sorted(k for k in weights if len(k.split(".")) == 3 and k.split(".")[-1] in names)
    assert len(targets) == 31
    generator = torch.Generator().manual_seed(1973)
    rank, alpha = 2, 4.0
    meta = [gf.ks("general.architecture", "nemochonk"), gf.ks("general.type", "adapter"),
            gf.ks("adapter.type", "lora"), gf.kf("adapter.lora.alpha", alpha)]
    tensors, factors, updated = [], {}, weights.copy()

    def factor(key, side, rows, cols):
        name = f"{key}.weight.lora_{side}"
        x = torch.randn((rows, cols), generator=generator) * 0.04
        tensors.append((name, [cols, rows], gf.pack(x.flatten().tolist())))
        factors[name] = x.double().requires_grad_()
        return factors[name]

    for key in targets:
        rows, cols = weights[key].shape
        a = factor(key, "a", rank, cols)
        b = factor(key, "b", rows, rank)
        updated[key] = weights[key] + (alpha / rank) * (b @ a)
    gf.write_gguf(str(path), tensors, meta, announce=False)
    return updated, factors


@pytest.mark.parametrize("adapted", [False, True])
def test_nemochonk_all_logprobs(runner_bin, tmp_path, adapted):
    writer = ROOT / ("test-nemochonk-m3-bin" + runner_bin.suffix)
    model = tmp_path / "base.gguf"
    subprocess.run([writer, "--write-fixture", model], cwd=tmp_path, check=True, timeout=60)
    m, weights = load(model)
    top = m["attention.indexer.top_k"]
    assert top == 64
    ids = torch.tensor([(17 * i + 19) % m["vocab_size"] for i in range(top + 16)])
    ids_path = tmp_path / "ids.json"
    ids_path.write_text(json.dumps(ids.tolist()))
    args = ["-m", model, "--score", str(m["vocab_size"]), "--score-ids", ids_path]
    with torch.no_grad():
        expected = forward(m, weights, ids[:-1]).log_softmax(-1)
        if adapted:
            adapter = tmp_path / "adapter.gguf"
            weights, _ = with_adapter(adapter, weights)
            args.extend(["--lora", adapter])
            original = expected
            expected = forward(m, weights, ids[:-1]).log_softmax(-1)
            assert (expected - original).abs().max() > 0.01
    raw = subprocess.check_output([runner_bin, "--gpu", "off", *args], timeout=120)
    data = json.loads(raw)
    assert data["tokens"] == ids.tolist()
    actual = torch.full_like(expected, torch.nan)
    for index, row in enumerate(data["top"]):
        for token, value in row:
            actual[index, token] = value
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("window", ["14", "80", "80-masked"])
def test_nemochonk_backward_against_autograd(runner_bin, tmp_path, window):
    """Check all 62 buffers with dense attention and across the sparse boundary."""
    from test_deltanet_autograd import SLOT_NAMES

    helper = ROOT / ("test-nemochonk-m3-bin" + runner_bin.suffix)
    base, adapter, dump = [tmp_path / f for f in ("base.gguf", "adapter.gguf", "grads.bin")]
    subprocess.run([helper, "--write-fixture", base], cwd=tmp_path, check=True, timeout=60)
    m, w = load(base)
    assert m["attention.indexer.top_k"] == 64
    updated, factors = with_adapter(adapter, w)
    n = int(window.split("-")[0])
    ids = torch.tensor([3 + (i * 7) % (m["vocab_size"] - 4) for i in range(n)])
    terms = F.cross_entropy(forward(m, updated, ids)[:-1], ids[1:], reduction="none")
    if window.endswith("-masked"):
        positions = torch.arange(n - 1)
        terms = terms * (positions >= 64) * torch.where(positions % 2 == 0, 1.5, 0.25)
    loss = terms.sum()
    loss.backward()
    expected = {}
    for name, value in factors.items():
        _, layer, projection, _, side = name.split(".")
        key = int(layer), SLOT_NAMES.index(projection.removesuffix("_shexp")), int(side == "lora_b")
        assert key not in expected and value.grad.norm() > 0
        expected[key] = name, value.grad.flatten()
    assert len(expected) == 62

    # The helper reads the counters after the backward pass. Profiling
    # would consume and reset them first.
    env = os.environ.copy()
    env.pop("RUNNER_TRAIN_PROF", None)
    subprocess.run([helper, "--dump-lora-grad", base, adapter, window, dump], cwd=tmp_path,
                   check=True, timeout=120, env=env)
    data = dump.read_bytes()
    actual_loss, = struct.unpack_from("<d", data)
    assert actual_loss == pytest.approx(loss.item(), rel=1e-5)
    offset = 8
    errors = {}
    while offset < len(data):
        layer, slot, side, count = struct.unpack_from("<4i", data, offset)
        offset += 16
        name, grad = expected.pop((layer, slot, side))
        assert count == grad.numel(), name
        actual = torch.tensor(struct.unpack_from(f"<{count}f", data, offset), dtype=torch.float64)
        offset += 4 * count
        errors[name] = ((actual - grad).norm() / grad.norm()).item()
        assert errors[name] < 1e-3, (name, errors[name])
    assert not expected and offset == len(data)
    print(f"{window} tokens, {len(errors)} gradients, worst relative L2 {max(errors.values()):.3g}")
