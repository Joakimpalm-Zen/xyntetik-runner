"""Granite and Nemotron-H LoRA gradients against a dense PyTorch reference.

Express the Mamba-2 scan as a causal matrix over all token pairs in
float64. This avoids the runner's state updates, checkpoint recomputation
and explicit backward recurrence. Differentiate the merged model with
respect to every low-rank factor.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
from test_deltanet_autograd import T, read_gguf, rms, runner_grads  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
F = torch.nn.functional


def mixer(y, cfg, w):
    heads = cfg["ssm.time_step_rank"]
    groups = cfg["ssm.group_count"]
    state = cfg["ssm.state_size"]
    inner = cfg["ssm.inner_size"]
    kernel = cfg["ssm.conv_kernel"]
    group_width = state * groups
    channels = inner + 2 * group_width
    z, xbc, raw_dt = (y @ w["ssm_in.weight"].T).split([inner, channels, heads], -1)
    convolved = F.conv1d(F.pad(xbc.T[None], (kernel - 1, 0)), w["ssm_conv1d.weight"][:, None],
                         w["ssm_conv1d.bias"], groups=channels)
    x, b, c = F.silu(convolved[0].T).split([inner, group_width, group_width], -1)
    b, c = (t.reshape(T, groups, state).repeat_interleave(heads // groups, 1) for t in (b, c))
    dt = F.softplus(raw_dt + w["ssm_dt.bias"])
    # The contribution from j to i decays at j+1 through i, inclusive.
    prefix = (dt * w["ssm_a"].flatten()).cumsum(0).T
    log_decay = prefix[:, :, None] - prefix[:, None, :]
    future = torch.ones(T, T, dtype=torch.bool).triu(1)
    decay = log_decay.masked_fill(future, -torch.inf).exp()
    weights = torch.einsum("ihs,jhs->hij", c, b) * decay * dt.T[:, None, :]
    x = x.reshape(T, heads, -1)
    values = torch.einsum("hij,jhd->ihd", weights, x) + x * w["ssm_d"].reshape(1, heads, 1)
    gated = (values.flatten(1) * F.silu(z)).reshape(T, groups, -1)
    normed = rms(gated, w["ssm_norm.weight"].reshape(groups, -1), cfg["attention.layer_norm_rms_epsilon"])
    return normed.flatten(1) @ w["ssm_out.weight"].T


def attention(y, cfg, w, kv):
    heads = cfg["attention.head_count"]
    hd = cfg.get("attention.key_length", cfg["embedding_length"] // heads)
    q = (y @ w["attn_q.weight"].T).view(T, heads, hd)
    k = (y @ w["attn_k.weight"].T).view(T, kv, hd)
    v = (y @ w["attn_v.weight"].T).view(T, kv, hd)
    if cfg.get("rope.scaling.finetuned", True):
        freq = cfg["rope.freq_base"] ** (-torch.arange(0, hd, 2, dtype=y.dtype) / hd)
        angles = torch.arange(T)[:, None, None] * freq
        rot = torch.polar(torch.ones_like(angles), angles)

        def rotate(t):
            pairs = torch.view_as_complex(t.reshape(T, -1, hd // 2, 2))
            return torch.view_as_real(pairs * rot).flatten(2)

        q, k = rotate(q), rotate(k)
    if cfg.get("round_cache"):
        k, v = k.half().double(), v.half().double()
    k, v = (t.repeat_interleave(heads // kv, 1) for t in (k, v))
    scores = torch.einsum("ihd,jhd->hij", q, k) * cfg.get("attention.scale", hd ** -0.5)
    probs = scores.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), -torch.inf).softmax(-1)
    return torch.einsum("hij,jhd->ihd", probs, v).flatten(1) @ w["attn_output.weight"].T


def experts(y, w, count):
    scores, ids = (y @ w["ffn_gate_inp.weight"].T).topk(count)
    # Compute all experts and select their outputs. The shared expert has unit weight.
    logits = torch.einsum("td,ehd->teh", y, w["ffn_gate_exps.weight"])
    values = torch.einsum("td,ehd->teh", y, w["ffn_up_exps.weight"])
    outputs = torch.einsum("teh,edh->ted", F.silu(logits) * values, w["ffn_down_exps.weight"])
    chosen = outputs[torch.arange(T)[:, None], ids]
    shared = F.silu(y @ w["ffn_gate_shexp.weight"].T) * (y @ w["ffn_up_shexp.weight"].T)
    return (chosen * scores.softmax(-1).unsqueeze(-1)).sum(1) + shared @ w["ffn_down_shexp.weight"].T


def nemotron_experts(y, cfg, w, layer, routes):
    # Evaluate every expert and use the selected probabilities only after
    # the projection. The bias affects membership but never the weights.
    used = cfg["expert_used_count"]
    count = used[layer] if isinstance(used, list) else used
    logits = y @ w["ffn_gate_inp.weight"].T
    gate = cfg.get("expert_gating_func", 2)
    assert gate in (1, 2)
    probs = logits.sigmoid() if gate == 2 else logits.softmax(dim=-1)
    bias = w.get("exp_probs_b.bias", w.get("exp_probs_b.weight", 0))
    keep = (probs + bias).argsort(dim=-1, descending=True, stable=True)[:, :count]
    if routes is not None:
        routes.extend({"pos": pos, "layer": layer, "experts": ids} for pos, ids in enumerate(keep.tolist()))
    mixing = probs * torch.zeros_like(probs).scatter_(1, keep, 1)
    if cfg.get("expert_weights_norm", True):
        mixing = mixing / mixing.sum(-1, keepdim=True)
    mixing *= cfg.get("expert_weights_scale", 1.0)
    latent = "ffn_latent_down.weight" in w
    x = y @ w["ffn_latent_down.weight"].T if latent else y
    hidden = torch.einsum("td,ehd->teh", x, w["ffn_up_exps.weight"])
    values = torch.einsum("teh,edh->ted", hidden.relu().square(), w["ffn_down_exps.weight"])
    routed = torch.einsum("te,ted->td", mixing, values)
    if latent:
        routed = routed @ w["ffn_latent_up.weight"].T
    shared = (y @ w["ffn_up_shexp.weight"].T).relu().square()
    return routed + shared @ w["ffn_down_shexp.weight"].T


def reference(base, adapter=None, *, scores=False, round_cache=False, routes=None):
    info, weights = read_gguf(base)
    arch = info["general.architecture"]
    cfg = {k.removeprefix(arch + "."): v for k, v in info.items() if k.startswith(arch + ".")}
    cfg["round_cache"] = round_cache
    if arch == "nemotron_h_moe":
        # The hybrid fixture also carries scaling metadata for Granite.
        # Nemotron uses unit stream scales and 1/sqrt(head width).
        for key in ("attention.scale", "embedding_scale", "logit_scale"):
            cfg.pop(key, None)
    factors = {}
    if adapter is not None:
        meta, factors = read_gguf(adapter)
        for t in factors.values():
            t.requires_grad_()
        for name, a in factors.items():
            if name.endswith(".lora_a"):
                key = name[:-7]
                b = factors[key + ".lora_b"]
                weights[key] = weights[key] + (meta["adapter.lora.alpha"] / len(a)) * (b @ a)
    emb = weights["token_embd.weight"]
    tokens = [3 + (i * 7) % (len(emb) - 4) for i in range(T)]
    x = emb[tokens] * cfg.get("embedding_scale", 1.0)
    eps = cfg["attention.layer_norm_rms_epsilon"]
    counts = cfg["attention.head_count_kv"]
    if isinstance(counts, int):
        counts = [counts] * cfg["block_count"]
    for l, kv in enumerate(counts):
        prefix = f"blk.{l}."
        w = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
        y = rms(x, w["attn_norm.weight"], eps)
        if arch == "nemotron_h_moe" and "ffn_gate_inp.weight" in w:
            x = x + nemotron_experts(y, cfg, w, l, routes)
            continue
        if arch == "nemotron_h" and "ffn_up.weight" in w:
            x = x + F.relu(y @ w["ffn_up.weight"].T).square() @ w["ffn_down.weight"].T
            continue
        branch = attention(y, cfg, w, kv) if kv else mixer(y, cfg, w)
        if arch in ("nemotron_h", "nemotron_h_moe"):
            x = x + branch
            continue
        x = x + cfg["residual_scale"] * branch
        y = rms(x, w["ffn_norm.weight"], eps)
        if "ffn_gate_inp.weight" in w:
            x = x + cfg["residual_scale"] * experts(y, w, cfg["expert_used_count"])
            continue
        ff = F.silu(y @ w["ffn_gate.weight"].T) * (y @ w["ffn_up.weight"].T)
        x = x + cfg["residual_scale"] * (ff @ w["ffn_down.weight"].T)
    logits = rms(x, weights["output_norm.weight"], eps) @ weights.get("output.weight", emb).T / cfg.get("logit_scale", 1.0)
    if scores:
        return tokens, logits.log_softmax(-1).detach()
    loss = F.cross_entropy(logits[:-1], torch.tensor(tokens[1:]), reduction="sum")
    if factors:
        loss.backward()
    return tokens, loss.item(), {name: t.grad.flatten() for name, t in factors.items()}


def fixture(tmp_path, state, groups, rope, dense=True):
    env = dict(os.environ, HYBRID_TEST_AMP=".9", HYBRID_TEST_STATE=str(state), HYBRID_TEST_GROUPS=str(groups))
    if not dense:
        env["HYBRID_TEST_EXTRA_SSM"] = "1"
    args = (["--dense"] if dense else []) + (["--rope"] if rope else [])
    subprocess.run([sys.executable, ROOT / "scripts/make-test-hybrid.py", tmp_path / "model", *args],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   env=dict(env, LORA_TARGETS="mamba2"), check=True, stdout=subprocess.DEVNULL)
    return base, tmp_path / "ad.full.gguf"


@pytest.mark.parametrize("state, groups, rope", [(8, 1, False), (40, 2, False), (72, 4, True), (128, 1, False)])
def test_granite_gradients(tmp_path, state, groups, rope):
    base, adapter = fixture(tmp_path, state, groups, rope)
    check_gradients(tmp_path, base, adapter, 24)


def test_granite_expert_gradients(tmp_path):
    base, adapter = fixture(tmp_path, 8, 1, False, dense=False)
    check_gradients(tmp_path, base, adapter, 16)


def test_dense_granite_gradients(tmp_path):
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--granite", base],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   check=True, stdout=subprocess.DEVNULL)
    check_gradients(tmp_path, base, tmp_path / "ad.full.gguf", 28)


@pytest.mark.parametrize("state, groups", [(8, 2), (40, 1), (72, 4), (128, 2)])
def test_nemotron_gradients(tmp_path, state, groups):
    env = dict(os.environ, NEMOTRON_TEST_STATE=str(state), NEMOTRON_TEST_GROUPS=str(groups),
               NEMOTRON_TEST_AMP=".9", LORA_ALPHA="4", LORA_TARGETS="mamba2")
    subprocess.run([sys.executable, ROOT / "scripts/make-test-nemotron.py", tmp_path / "model"],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    check_gradients(tmp_path, base, tmp_path / "ad.full.gguf", 20)


def check_gradients(tmp_path, base, adapter, count):
    _, expected, ref = reference(base, adapter)
    assert len(ref) == count
    loss, grads = runner_grads(base, adapter, tmp_path, "strict,kvf32,slots")
    assert abs(loss - expected) < 1e-5 * abs(expected), (loss, expected)
    names = {0: "attn_q", 1: "attn_k", 2: "attn_v", 3: "attn_output", 4: "ffn_gate",
             5: "ffn_up", 6: "ffn_down", 11: "ssm_out", 14: "ssm_in"}
    actual = {f"blk.{layer}.{names[slot]}.weight.lora_{'ab'[side]}": grad
              for (layer, slot, side), grad in grads.items()}
    assert actual.keys() == ref.keys()
    errors = {key: ((actual[key] - v).norm() / v.norm().clamp_min(1e-30)).item() for key, v in ref.items()}
    worst = max(errors, key=errors.get)
    print(f"loss {loss:.8g} vs {expected:.8g}, {len(errors)} buffers, "
          f"worst {worst} {errors[worst]:.3g}")
    assert errors[worst] <= 1e-3, errors


@pytest.mark.parametrize("experts, picks, scale", [(128, 6, 2.5), (496, 9, 5), (512, 22, 5)])
def test_nemotron_expert_scores(tmp_path, runner_bin, experts, picks, scale):
    """Compare every reported score to the independent float64 calculation."""
    env = dict(os.environ, HYBRID_TEST_AMP=".2", HYBRID_TEST_STATE="128", HYBRID_TEST_GROUPS="4",
               HYBRID_TEST_EXPERTS=f"{experts},{picks}", HYBRID_TEST_WSCALE=str(scale),
               HYBRID_TEST_SELB="last", HYBRID_TEST_GATING="2", LORA_ALPHA="4", LORA_TARGETS="mamba2")
    subprocess.run([sys.executable, ROOT / "scripts/make-test-hybrid.py", tmp_path / "model",
                    "--arch", "nemotron_h_moe"], env=env, check=True, stdout=subprocess.DEVNULL)
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    caps = json.loads(subprocess.check_output([runner_bin, "--info", "caps"]))
    metal = (caps.get("gpu") or {}).get("backend") == "metal"
    for adapter in (None, tmp_path / "ad.full.gguf"):
        tokens, expected = reference(base, adapter, scores=True, round_cache=True)
        ids = tmp_path / "ids.json"
        ids.write_text(json.dumps(tokens))
        for gpu in (("off", "99") if metal else ("off",)):
            cmd = [runner_bin, "-m", base, "--gpu", gpu, "--score", "256", "--score-ids", ids]
            if adapter:
                cmd.extend(["--lora", adapter])
            run = subprocess.run(cmd, env=dict(env, RUNNER_SCORE_CHUNKED="1", RUNNER_METAL_MM="0"),
                                 capture_output=True, check=True, timeout=120)
            doc = json.loads(run.stdout)
            route = json.loads(next(line.removeprefix("score: route ") for line in run.stderr.decode().splitlines()
                                    if line.startswith("score: route ")))
            assert route["backend"] == doc["score_route"]["backend"] == ("cpu" if gpu == "off" else "metal")
            assert route["paths"]["keep"]["rows_max"] > 1
            if gpu != "off":
                assert route["gpu_layers"] == route["layers"] and not route["experts_on_host"]
            assert doc["tokens"] == tokens and len(doc["top"]) == T - 1
            errors = []
            for row, ref in zip(doc["top"], expected[:-1]):
                assert len(dict(row)) == 256
                errors.extend(abs(value - ref[token].item()) for token, value in row)
            print(experts, gpu, bool(adapter), max(errors))
            assert max(errors) < 1e-4


@pytest.mark.parametrize("extra, groups, scale, router", [
    ([], 2, 2.5, None),
    ([], 4, 2.5, "128,6"),
    (["--latent", "16"], 2, 5, None),
    (["--hetero", "--latent", "16"], 4, 5, None),
    (["--latent", "16"], 4, 5, "512,22"),
])
def test_nemotron_moe_gradients(tmp_path, monkeypatch, extra, groups, scale, router):
    """Check all four attention and both pairs of SSM projections across the frozen expert blocks."""
    env = dict(os.environ, HYBRID_TEST_AMP=".45", HYBRID_TEST_STATE="8", HYBRID_TEST_GROUPS=str(groups),
               HYBRID_TEST_EXTRA_SSM="1", HYBRID_TEST_GATING="2", HYBRID_TEST_WSCALE=str(scale),
               LORA_ALPHA="4", LORA_TARGETS="mamba2")
    if router:
        env.update(HYBRID_TEST_EXPERTS=router, HYBRID_TEST_SELB="last")
    subprocess.run([sys.executable, ROOT / "scripts/make-test-hybrid.py", tmp_path / "model",
                    "--arch", "nemotron_h_moe", *extra], env=env, check=True, stdout=subprocess.DEVNULL)
    base = tmp_path / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-lora.py", base, tmp_path / "ad"],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    adapter = tmp_path / "ad.full.gguf"
    if router == "512,22":
        # The finite-difference perturbations cross the top-22 boundary.
        # Hold the reference picks fixed while still differentiating the scores.
        routes = []
        reference(base, adapter, routes=routes)
        assert len(routes) == T and all(len(r["experts"]) == 22 for r in routes)
        replay = tmp_path / "routes.jsonl"
        replay.write_text("".join(json.dumps(r) + "\n" for r in routes))
        monkeypatch.setenv("RUNNER_MOE_REPLAY", str(replay))
    check_gradients(tmp_path, base, adapter, 16)
