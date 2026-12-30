"""Independent PyTorch FP64 reference, VERIFIED/UNVERIFIABLE replay, and LoRA
byte-reproducibility gate for moonshotai/Kimi-K3.1-Pro (ARCH_KIMI / "kimi").
"""

import base64
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request
import zlib
from pathlib import Path

try:
    import pytest
    torch = pytest.importorskip("torch")
except ImportError:
    import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from harness import RunnerServer  # noqa: E402


def _write_safetensors(tensors, path):
    header = {}
    chunks = []
    off = 0
    for name, (dtype_s, shape, raw) in tensors.items():
        end = off + len(raw)
        header[name] = {"dtype": dtype_s, "shape": list(shape), "data_offsets": [off, end]}
        chunks.append(raw)
        off = end
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def _bf16_tensor(gen, shape, scale=0.12, offset=0.0):
    t = (torch.randn(shape, generator=gen, dtype=torch.float32) * scale + offset).to(torch.bfloat16)
    raw = bytes(t.view(torch.uint16).numpy().tobytes())
    return t.to(torch.float64), ("BF16", shape, raw)


def _f32_tensor(gen, shape, scale=0.12, offset=0.0):
    t = torch.randn(shape, generator=gen, dtype=torch.float32) * scale + offset
    raw = bytes(t.numpy().tobytes())
    return t.to(torch.float64), ("F32", shape, raw)


def _ct_mxfp4_tensor(gen, rows, cols):
    grid = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float64,
    )
    nblk = cols // 32
    nibbles = torch.randint(0, 16, (rows, cols), generator=gen, dtype=torch.uint8)
    exps = torch.randint(122, 125, (rows, nblk), generator=gen, dtype=torch.uint8)
    # compressed-tensors packs consecutive pairs (2k, 2k+1)!
    packed = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).contiguous()
    scales = torch.exp2(exps.to(torch.float64) - 127.0).repeat_interleave(32, dim=1)
    deq = grid[nibbles.long()] * scales
    return (
        deq,
        ("U8", (rows, cols // 2), bytes(packed.numpy().tobytes())),
        ("U8", (rows, nblk), bytes(exps.numpy().tobytes())),
    )


def _rmsnorm(x, w, eps=1e-5):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w


def _attn_res(prefix, blocks, norm_w, proj_w, eps=1e-5):
    if not blocks:
        return prefix.clone()
    V = torch.stack(blocks + [prefix], dim=0)  # [N, T, D]
    K = _rmsnorm(V, norm_w, eps)
    logits = torch.einsum("d,ntd->nt", proj_w, K)
    alpha = logits.softmax(dim=0)
    return torch.einsum("nt,ntd->td", alpha, V)


def _situ(gate, up, beta=4.0, lin_beta=25.0):
    g_act = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    u_act = lin_beta * torch.tanh(up / lin_beta)
    return g_act * u_act


def _pytorch_kimi_forward(tokens_idx, cfg, W, mm_overrides=None):
    T = len(tokens_idx)
    D = cfg["hidden_size"]
    eps = cfg["rms_norm_eps"]
    bs = cfg["attn_res_block_size"]

    prefix = W["embed"][tokens_idx].clone()  # [T, D]
    if mm_overrides:
        for pos_start, vis_emb in mm_overrides.items():
            prefix[pos_start : pos_start + vis_emb.shape[0]] = vis_emb.to(torch.float64)
    blocks = []

    for l in range(cfg["num_hidden_layers"]):
        lw = W["layers"][l]
        # Exact Kimi-K3.1-Pro _pre_attn_norm: mix FIRST, THEN append completed block at l % bs == 0!
        h = _attn_res(prefix, blocks, lw["attn_res_norm"], lw["attn_res_proj"], eps)
        if bs > 0 and (l % bs) == 0:
            blocks.append(prefix)
            prefix = torch.zeros_like(prefix)

        xn = _rmsnorm(h, lw["in_norm"], eps)
        if l != 2:
            # Kimi Delta Attention (KDA) with gate_lower_bound = -5.0
            H, K = 2, 32
            q_raw = F.linear(xn, lw["q"])
            k_raw = F.linear(xn, lw["k"])
            v_raw = F.linear(xn, lw["v"])
            qc = F.silu(F.conv1d(F.pad(q_raw.T[None], (3, 0)), lw["q_conv"][:, None, :], groups=H * K)[0].T)
            kc = F.silu(F.conv1d(F.pad(k_raw.T[None], (3, 0)), lw["k_conv"][:, None, :], groups=H * K)[0].T)
            vc = F.silu(F.conv1d(F.pad(v_raw.T[None], (3, 0)), lw["v_conv"][:, None, :], groups=H * K)[0].T)

            raw_g = F.linear(F.linear(xn, lw["fa"]), lw["fb"]) + lw["dt_bias"]
            A = lw["a_log"].exp().repeat_interleave(K)
            gate = -5.0 * torch.sigmoid(A * raw_g)
            decay = gate.exp().view(T, H, K)
            beta = F.linear(xn, lw["b"]).sigmoid()

            S = torch.zeros((H, K, K), dtype=torch.float64)
            outs = []
            for t in range(T):
                qt = qc[t].view(H, K)
                kt = kc[t].view(H, K)
                vt = vc[t].view(H, K)
                qt = qt * torch.rsqrt(qt.square().sum(-1, keepdim=True) + 1e-6) / math.sqrt(K)
                kt = kt * torch.rsqrt(kt.square().sum(-1, keepdim=True) + 1e-6)
                S = S * decay[t, :, :, None]
                pred = torch.einsum("hk,hkv->hv", kt, S)
                delta = beta[t, :, None] * (vt - pred)
                S = S + torch.einsum("hk,hv->hkv", kt, delta)
                outs.append(torch.einsum("hk,hkv->hv", qt, S))
            o = torch.stack(outs, dim=0)  # [T, H, K]
            g_out = torch.sigmoid(F.linear(xn, lw["g"]).view(T, H, K))
            on = _rmsnorm(o, lw["o_norm"], eps) * g_out
            attn_out = F.linear(on.reshape(T, H * K), lw["o"])
        else:
            # Gated DSA (Absorbed NoPE MLA + FP32 LayerNorm top-k indexer + g_proj sigmoid gate)
            NH, QN, QR, VH, QLR, KVLR = 2, 32, 32, 32, 64, 64
            IH, ID, TOPK = 2, 32, 4
            qa = _rmsnorm(F.linear(xn, lw["q_a"]), lw["q_a_norm"], eps)
            qb = F.linear(qa, lw["q_b"]).view(T, NH, QN + QR)
            q_nope, q_pe = qb[:, :, :QN], qb[:, :, QN:]

            kva = F.linear(xn, lw["kv_a"])
            kvc = _rmsnorm(kva[:, :KVLR], lw["kv_a_norm"], eps).to(torch.float16).to(torch.float64)
            kpe = kva[:, KVLR:].to(torch.float16).to(torch.float64)

            kvb = lw["kv_b"].view(NH, QN + VH, KVLR)
            wk_b = kvb[:, :QN, :]
            wv_b = kvb[:, QN:, :]
            q_abs = torch.einsum("thn,hnc->thc", q_nope, wk_b)  # [T, NH, KVLR]

            iq = F.linear(qa, lw["idx_wq_b"]).view(T, IH, ID)
            ik = F.layer_norm(F.linear(xn, lw["idx_wk"]), (ID,), lw["idx_kn_w"], lw["idx_kn_b"], 1e-5)
            ik = ik.to(torch.float16).to(torch.float64)
            iw = F.linear(xn, lw["idx_w"])
            idx_sc = (1.0 / math.sqrt(IH)) * (1.0 / math.sqrt(ID))
            sm_sc = 1.0 / math.sqrt(QN + QR)

            y_abs = torch.zeros((T, NH, KVLR), dtype=torch.float64)
            for t in range(T):
                slen = t + 1
                if slen > TOPK:
                    dots = torch.einsum("hd,sd->hs", iq[t], ik[:slen]).relu()
                    sc = torch.einsum("h,hs->s", iw[t], dots) * idx_sc
                    sel = sc.argsort(descending=True, stable=True)[:TOPK]
                else:
                    sel = torch.arange(slen)
                scores = (
                    torch.einsum("hc,sc->hs", q_abs[t], kvc[sel])
                    + torch.einsum("hr,sr->hs", q_pe[t], kpe[sel])
                ) * sm_sc
                probs = scores.softmax(dim=-1)
                y_abs[t] = torch.einsum("hs,sc->hc", probs, kvc[sel])
            o_heads = torch.einsum("thc,hvc->thv", y_abs, wv_b).reshape(T, NH * VH)
            attn_out = F.linear(o_heads * torch.sigmoid(F.linear(xn, lw["g"])), lw["o"])

        prefix = prefix + attn_out

        # FFN / Stable LatentMoE
        hm = _attn_res(prefix, blocks, lw["ffn_res_norm"], lw["ffn_res_proj"], eps)
        xf = _rmsnorm(hm, lw["post_norm"], eps)
        if l == 0:
            mlp_out = F.linear(_situ(F.linear(xf, lw["fg"]), F.linear(xf, lw["fu"])), lw["fd"])
        else:
            raw_p = F.linear(xf, lw["gate"]).sigmoid()
            sel_p = raw_p + lw["bias"]
            topk_idx = sel_p.argsort(dim=-1, descending=True, stable=True)[:, :3]
            topk_w = raw_p.gather(1, topk_idx)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
            z = F.linear(xf, lw["lat_down"])
            lat_acc = torch.zeros_like(z)
            for t in range(T):
                for k_i in range(3):
                    e = int(topk_idx[t, k_i])
                    wt = topk_w[t, k_i]
                    ew1, ew3, ew2 = lw["exps"][e]
                    ey = F.linear(_situ(F.linear(z[t], ew1), F.linear(z[t], ew3)), ew2)
                    lat_acc[t] += wt * ey
            routed_out = F.linear(_rmsnorm(lat_acc, lw["lat_norm"], eps), lw["lat_up"])
            sh_out = F.linear(_situ(F.linear(xf, lw["sh_g"]), F.linear(xf, lw["sh_u"])), lw["sh_d"])
            mlp_out = routed_out + sh_out
        prefix = prefix + mlp_out

    hout = _attn_res(prefix, blocks, W["out_res_norm"], W["out_res_proj"], eps)
    return F.linear(_rmsnorm(hout, W["out_norm"], eps), W["lm_head"])


def test_kimi_pytorch_reference_and_replay_and_lora_determinism(tmp_path):
    assert RUNNER.exists(), "Build ./runner before running test_kimi_reference.py"

    ckpt = tmp_path / "kimi_ckpt"
    ckpt.mkdir()
    V, D, FFD = 264, 64, 128
    cfg = {
        "architectures": ["KimiK31ForConditionalGeneration"],
        "model_type": "kimi_k31",
        "hidden_size": D,
        "intermediate_size": FFD,
        "num_hidden_layers": 3,
        "vocab_size": V,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-5,
        "attn_res_block_size": 2,
        "activation_situ_beta": 4.0,
        "activation_situ_linear_beta": 25.0,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "kda_gate_rank": 32,
        "linear_attn_config": {
            "num_heads": 2,
            "head_dim": 32,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "full_attn_layers": [3],
        },
        "num_attention_heads": 2,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32,
        "v_head_dim": 32,
        "q_lora_rank": 64,
        "kv_lora_rank": 64,
        "mla_use_nope": True,
        "mla_use_output_gate": True,
        "dsa_config": {"dsa_layers": [3], "index_num_heads": 2, "index_head_dim": 32, "index_topk": 4},
        "num_experts": 8,
        "num_experts_per_token": 3,
        "num_shared_experts": 1,
        "moe_intermediate_size": 64,
        "routed_expert_hidden_size": 64,
        "latent_moe_use_norm": True,
        "moe_renormalize": True,
        "routed_scaling_factor": 1.0,
    }
    (ckpt / "config.json").write_text(json.dumps(cfg))
    lines = [f"{base64.b64encode(bytes([b])).decode()} {b}" for b in range(256)]
    (ckpt / "tiktoken.model").write_text("\n".join(lines) + "\n")
    (ckpt / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "add_bos_token": False,
                "bos_token": "[BOS]",
                "eos_token": "[EOS]",
                "added_tokens_decoder": {
                    str(256 + i): {"content": tok, "special": True}
                    for i, tok in enumerate(
                        ["[BOS]", "[EOS]", "<|open|>", "<|close|>", "<|attr|>", "<|content|>", "<|delim|>", "<|mask|>"]
                    )
                },
            }
        )
    )

    gen = torch.Generator().manual_seed(20261230)
    st = {}
    W = {"layers": []}
    W["embed"], st["language_model.model.embed_tokens.weight"] = _bf16_tensor(gen, (V, D))
    W["out_norm"], st["language_model.model.norm.weight"] = _bf16_tensor(gen, (D,), 0.1, 1.0)
    W["lm_head"], st["language_model.lm_head.weight"] = _bf16_tensor(gen, (V, D))
    W["out_res_norm"], st["language_model.model.output_attn_res_norm.weight"] = _bf16_tensor(gen, (D,), 0.1, 1.0)
    t_orp, st["language_model.model.output_attn_res_proj.weight"] = _bf16_tensor(gen, (1, D), 0.15)
    W["out_res_proj"] = t_orp.squeeze(0)

    for l in range(3):
        p = f"language_model.model.layers.{l}"
        lw = {}
        lw["in_norm"], st[f"{p}.input_layernorm.weight"] = _bf16_tensor(gen, (D,), 0.1, 1.0)
        lw["post_norm"], st[f"{p}.post_attention_layernorm.weight"] = _bf16_tensor(gen, (D,), 0.1, 1.0)
        lw["attn_res_norm"], st[f"{p}.self_attention_res_norm.weight"] = _bf16_tensor(gen, (D,), 0.1, 1.0)
        t_arp, st[f"{p}.self_attention_res_proj.weight"] = _bf16_tensor(gen, (1, D), 0.15)
        lw["attn_res_proj"] = t_arp.squeeze(0)
        lw["ffn_res_norm"], st[f"{p}.mlp_res_norm.weight"] = _bf16_tensor(gen, (D,), 0.1, 1.0)
        t_mrp, st[f"{p}.mlp_res_proj.weight"] = _bf16_tensor(gen, (1, D), 0.15)
        lw["ffn_res_proj"] = t_mrp.squeeze(0)

        if l != 2:
            lw["q"], st[f"{p}.self_attn.q_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["k"], st[f"{p}.self_attn.k_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["v"], st[f"{p}.self_attn.v_proj.weight"] = _bf16_tensor(gen, (64, D))
            for cn in ("q", "k", "v"):
                t, item = _bf16_tensor(gen, (64, 1, 4), 0.2)
                lw[f"{cn}_conv"] = t[:, 0, :]
                st[f"{p}.self_attn.{cn}_conv1d.weight"] = item
            lw["fa"], st[f"{p}.self_attn.f_a_proj.weight"] = _bf16_tensor(gen, (32, D))
            lw["fb"], st[f"{p}.self_attn.f_b_proj.weight"] = _bf16_tensor(gen, (64, 32))
            lw["dt_bias"], st[f"{p}.self_attn.dt_bias"] = _f32_tensor(gen, (64,), 0.1, 0.05)
            a_full, st[f"{p}.self_attn.A_log"] = _f32_tensor(gen, (2,), 0.2, -0.5)
            lw["a_log"] = a_full
            lw["b"], st[f"{p}.self_attn.b_proj.weight"] = _bf16_tensor(gen, (2, D))
            lw["g"], st[f"{p}.self_attn.g_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["o_norm"], st[f"{p}.self_attn.o_norm.weight"] = _f32_tensor(gen, (32,), 0.1, 1.0)
            lw["o"], st[f"{p}.self_attn.o_proj.weight"] = _bf16_tensor(gen, (D, 64))
        else:
            lw["q_a"], st[f"{p}.self_attn.q_a_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["q_a_norm"], st[f"{p}.self_attn.q_a_layernorm.weight"] = _bf16_tensor(gen, (64,), 0.1, 1.0)
            lw["q_b"], st[f"{p}.self_attn.q_b_proj.weight"] = _bf16_tensor(gen, (128, 64))
            lw["kv_a"], st[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = _bf16_tensor(gen, (96, D))
            lw["kv_a_norm"], st[f"{p}.self_attn.kv_a_layernorm.weight"] = _bf16_tensor(gen, (64,), 0.1, 1.0)
            lw["kv_b"], st[f"{p}.self_attn.kv_b_proj.weight"] = _bf16_tensor(gen, (128, 64))
            lw["g"], st[f"{p}.self_attn.g_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["o"], st[f"{p}.self_attn.o_proj.weight"] = _bf16_tensor(gen, (D, 64))
            lw["idx_wq_b"], st[f"{p}.self_attn.indexer.wq_b.weight"] = _bf16_tensor(gen, (64, 64))
            lw["idx_wk"], st[f"{p}.self_attn.indexer.wk.weight"] = _bf16_tensor(gen, (32, D))
            lw["idx_kn_w"], st[f"{p}.self_attn.indexer.k_norm.weight"] = _bf16_tensor(gen, (32,), 0.1, 1.0)
            lw["idx_kn_b"], st[f"{p}.self_attn.indexer.k_norm.bias"] = _bf16_tensor(gen, (32,), 0.05)
            lw["idx_w"], st[f"{p}.self_attn.indexer.weights_proj.weight"] = _bf16_tensor(gen, (2, D))

        if l == 0:
            lw["fg"], st[f"{p}.mlp.gate_proj.weight"] = _bf16_tensor(gen, (FFD, D))
            lw["fu"], st[f"{p}.mlp.up_proj.weight"] = _bf16_tensor(gen, (FFD, D))
            lw["fd"], st[f"{p}.mlp.down_proj.weight"] = _bf16_tensor(gen, (D, FFD))
        else:
            mp = f"{p}.block_sparse_moe"
            lw["gate"], st[f"{mp}.gate.weight"] = _bf16_tensor(gen, (8, D), 0.25)
            lw["bias"], st[f"{mp}.gate.e_score_correction_bias"] = _f32_tensor(gen, (8,), 0.05)
            lw["sh_g"], st[f"{mp}.shared_experts.gate_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["sh_u"], st[f"{mp}.shared_experts.up_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["sh_d"], st[f"{mp}.shared_experts.down_proj.weight"] = _bf16_tensor(gen, (D, 64))
            lw["lat_down"], st[f"{mp}.routed_expert_down_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["lat_up"], st[f"{mp}.routed_expert_up_proj.weight"] = _bf16_tensor(gen, (D, 64))
            lw["lat_norm"], st[f"{mp}.routed_expert_norm.weight"] = _bf16_tensor(gen, (64,), 0.1, 1.0)
            lw["exps"] = []
            for e in range(8):
                w1, p1, s1 = _ct_mxfp4_tensor(gen, 64, 64)
                w3, p3, s3 = _ct_mxfp4_tensor(gen, 64, 64)
                w2, p2, s2 = _ct_mxfp4_tensor(gen, 64, 64)
                st[f"{mp}.experts.{e}.w1.weight_packed"], st[f"{mp}.experts.{e}.w1.weight_scale"] = p1, s1
                st[f"{mp}.experts.{e}.w3.weight_packed"], st[f"{mp}.experts.{e}.w3.weight_scale"] = p3, s3
                st[f"{mp}.experts.{e}.w2.weight_packed"], st[f"{mp}.experts.{e}.w2.weight_scale"] = p2, s2
                lw["exps"].append((w1, w3, w2))
        W["layers"].append(lw)

    _write_safetensors(st, ckpt / "model.safetensors")

    gguf_path = tmp_path / "kimi_ref.gguf"
    subprocess.run(
        [
            str(RUNNER),
            "derive",
            "-m",
            str(ckpt),
            "-o",
            str(gguf_path),
            "--quant",
            "bf16",
            "--embd-quant",
            "bf16",
            "--gate-quant",
            "bf16",
            "--warm-quant",
            "mxfp4",
            "--license",
            "Apache-2.0",
        ],
        check=True,
    )

    # 1. Compare runner --score (--gpu off AND --gpu auto) against independent PyTorch FP64
    #    and verify --info fit --format json KV & device-route consistency!
    fit_off = json.loads(
        subprocess.run(
            [str(RUNNER), "-m", str(gguf_path), "--gpu", "off", "-c", "128", "--info", "fit", "--format", "json"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    fit_auto = json.loads(
        subprocess.run(
            [str(RUNNER), "-m", str(gguf_path), "--gpu", "auto", "-c", "128", "--info", "fit", "--format", "json"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    assert fit_off["estimate"]["kv_flat_bytes"]["f16"] > 0
    assert fit_off["estimate"]["kv_flat_bytes"]["f16"] == fit_auto["estimate"]["kv_flat_bytes"]["f16"]
    assert fit_off["plans"]["device"] is None
    if sys.platform == "darwin":
        assert fit_auto["plans"]["device"] is None
        assert fit_auto["detail"]["kimi"]["vram_spine_layers"] == 0

    prompt = "Kimi-K3.1-Pro exact parity!"
    toks = list(prompt.encode("utf-8"))
    ref_logits = _pytorch_kimi_forward(toks, cfg, W)
    ref_logp = F.log_softmax(ref_logits[:-1], dim=-1)
    ref_lp = [float(ref_logp[i, toks[i + 1]]) for i in range(len(toks) - 1)]
    ref_arg = [int(ref_logits[i].argmax()) for i in range(len(toks) - 1)]

    for gpu_flag in ("off", "auto"):
        res = subprocess.run(
            [str(RUNNER), "-m", str(gguf_path), "--gpu", gpu_flag, "-c", "128", "-t", "4", "--score", "-p", prompt],
            check=True,
            capture_output=True,
            text=True,
        )
        doc = json.loads(res.stdout)
        assert doc["tokens"] == toks
        assert doc["argmax"] == ref_arg, f"argmax mismatch on gpu={gpu_flag}"
        max_lp_diff = max(abs(a - b) for a, b in zip(doc["logprobs"], ref_lp))
        assert max_lp_diff < 5e-5, f"logprob diff {max_lp_diff} >= 5e-5 on gpu={gpu_flag}"

    # 2. Receipts & replay honesty: VERIFIED T1 replay vs UNVERIFIABLE (exit 3) under RUNNER_KIMI_ASYNC_IO=1
    rec_path = tmp_path / "run.transcript.json"
    subprocess.run(
        [
            str(RUNNER),
            "-m",
            str(gguf_path),
            "-c",
            "128",
            "-t",
            "4",
            "-s",
            "42",
            "--temp",
            "0",
            "-n",
            "12",
            "-p",
            "Hello Kimi",
            "--record",
            str(rec_path),
        ],
        check=True,
    )
    v_ok = subprocess.run(
        [str(RUNNER), "-m", str(gguf_path), "--verify", str(rec_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "VERIFIED" in (v_ok.stdout + v_ok.stderr)

    env_async = dict(os.environ, RUNNER_KIMI_ASYNC_IO="1")
    rec_bad = subprocess.run(
        [
            str(RUNNER),
            "-m",
            str(gguf_path),
            "-c",
            "128",
            "-t",
            "4",
            "-n",
            "4",
            "-p",
            "Hello",
            "--record",
            str(tmp_path / "bad.json"),
        ],
        env=env_async,
        capture_output=True,
        text=True,
    )
    assert rec_bad.returncode != 0 and "UNVERIFIABLE" in rec_bad.stderr

    ver_bad = subprocess.run(
        [str(RUNNER), "-m", str(gguf_path), "--verify", str(rec_path)],
        env=env_async,
        capture_output=True,
        text=True,
    )
    assert ver_bad.returncode == 3 and "UNVERIFIABLE" in ver_bad.stderr

    # 3. Two-run CPU LoRA training byte-identical SHA-256 check!
    corpus = tmp_path / "train.txt"
    corpus.write_text("def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n" * 4)
    shas = []
    for run_idx in range(2):
        lora_out = tmp_path / f"kimi_lora_{run_idx}.gguf"
        subprocess.run(
            [
                str(RUNNER),
                "train",
                str(corpus),
                "-m",
                str(gguf_path),
                "--out",
                str(lora_out),
                "--steps",
                "3",
                "--lora-rank",
                "2",
                "--lr",
                "1e-3",
                "--ctx",
                "64",
                "-t",
                "2",
                "-s",
                "777",
            ],
            check=True,
        )
        shas.append(hashlib.sha256(lora_out.read_bytes()).hexdigest())
    assert shas[0] == shas[1], f"LoRA training runs were not byte-identical: {shas}"


def _write_rgba_png(path: Path, width: int, height: int):
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    raw = bytearray()
    rgba = torch.zeros((height, width, 4), dtype=torch.uint8)
    for y in range(height):
        raw.append(0)
        for x in range(width):
            r = (37 * x + 19 * y + 41) & 0xFF
            g = (73 * x + 53 * y + 97) & 0xFF
            b = (11 * x + 89 * y + 163) & 0xFF
            a = 255 if ((x + y) % 3 == 0) else (96 + ((29 * x + 17 * y) % 140))
            raw.extend((r, g, b, a))
            rgba[y, x] = torch.tensor([r, g, b, a], dtype=torch.uint8)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)
    return rgba


def _pytorch_moonvit_v2_forward(rgba_u8: torch.Tensor, vcfg: dict, VW: dict) -> torch.Tensor:
    H, W = rgba_u8.shape[0], rgba_u8.shape[1]
    P = vcfg["patch_size"]
    M = vcfg["merge_kernel_size"][0]
    D = vcfg["vt_hidden_size"]
    QD = vcfg["qkv_hidden_size"]
    NH = vcfg["vt_num_attention_heads"]
    HD = QD // NH
    vit_eps = float(torch.finfo(torch.float32).eps)
    proj_eps = float(vcfg["projector_ln_eps"])

    # 1. NaViT geometry (scale=1.0 for small images) + post-resize 8x8 255/180 chessboard alpha + 0 right/bottom pad
    factor = P * M
    pad_h = (factor - (H % factor)) % factor
    pad_w = (factor - (W % factor)) % factor
    th, tw = H + pad_h, W + pad_w

    chw = torch.full((3, th, tw), -1.0, dtype=torch.float64)  # (0.0 - 0.5) / 0.5 == -1.0
    for y in range(H):
        for x in range(W):
            af = float(int(rgba_u8[y, x, 3])) / 255.0
            bg = 180.0 if (((y // 8) + (x // 8)) % 2 == 1) else 255.0
            for c in range(3):
                comp_u8 = int(math.floor(af * float(int(rgba_u8[y, x, c])) + (1.0 - af) * bg)) & 0xFF
                vf = float(comp_u8) / 255.0
                chw[c, y, x] = (vf - 0.5) / 0.5

    # 2. Patch Conv2d + bilinear pos_emb (align_corners=False)
    hp, wp = th // P, tw // P
    hm, wm = hp // M, wp // M
    patches = F.conv2d(chw.unsqueeze(0), VW["patch_proj"], stride=P)[0]  # [D, hp, wp]
    patches = patches.permute(1, 2, 0).reshape(hp * wp, D)

    pos_src = VW["pos_emb"].permute(2, 0, 1).unsqueeze(0)  # [1, D, pos_h, pos_w]
    pos_interp = F.interpolate(pos_src, size=(hp, wp), mode="bilinear", align_corners=False)[0]
    hidden = patches + pos_interp.permute(1, 2, 0).reshape(hp * wp, D)

    # 3. Interleaved (x_cis, y_cis) 2D RoPE (Rope2DPosEmbRepeated)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, HD, 4, dtype=torch.float64) / float(HD)))
    rows = torch.arange(hp, dtype=torch.float64).repeat_interleave(wp)
    cols = torch.arange(wp, dtype=torch.float64).repeat(hp)
    ang_x = torch.outer(cols, inv_freq)  # [N, HD//4]
    ang_y = torch.outer(rows, inv_freq)  # [N, HD//4]
    # Pair 2*m rotates by column x; pair 2*m+1 rotates by row y
    cos_pairs = torch.stack([ang_x.cos(), ang_y.cos()], dim=-1).reshape(hp * wp, HD // 2)
    sin_pairs = torch.stack([ang_x.sin(), ang_y.sin()], dim=-1).reshape(hp * wp, HD // 2)

    def apply_rope2d(t_nhd):
        t_even = t_nhd[:, :, 0::2]
        t_odd = t_nhd[:, :, 1::2]
        c = cos_pairs[:, None, :]
        s = sin_pairs[:, None, :]
        out = torch.empty_like(t_nhd)
        out[:, :, 0::2] = t_even * c - t_odd * s
        out[:, :, 1::2] = t_odd * c + t_even * s
        return out

    # 4. MoonViT transformer blocks (QD != D, RMSNorm(FLT_EPSILON), gelu_tanh)
    for blk in VW["blocks"]:
        xn = _rmsnorm(hidden, blk["norm0"], vit_eps)
        qkv = F.linear(xn, blk["wqkv"])  # [N, 3*QD]
        q, k, v = qkv.split(QD, dim=-1)
        q = apply_rope2d(q.view(-1, NH, HD)).permute(1, 0, 2)  # [NH, N, HD]
        k = apply_rope2d(k.view(-1, NH, HD)).permute(1, 0, 2)
        v = v.view(-1, NH, HD).permute(1, 0, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(HD)
        att = torch.matmul(scores.softmax(dim=-1), v).permute(1, 0, 2).reshape(-1, QD)
        hidden = hidden + F.linear(att, blk["wo"])

        xm = _rmsnorm(hidden, blk["norm1"], vit_eps)
        ff = F.gelu(F.linear(xm, blk["fc0"]), approximate="tanh")
        hidden = hidden + F.linear(ff, blk["fc1"])

    hidden = _rmsnorm(hidden, VW["final_ln"], vit_eps)

    # 5. sd2_tpool: raster (hp, wp, D) -> (hm, wm, M, M, D)
    merged = (
        hidden.view(hm, M, wm, M, D)
        .permute(0, 2, 1, 3, 4)
        .reshape(hm * wm, D * M * M)
    )

    # 6. PatchMergerMLPV2: Linear -> exact GELU -> Linear -> RMSNorm(proj_eps)
    p0 = F.gelu(F.linear(merged, VW["mm0"]), approximate="none")
    p2 = F.linear(p0, VW["mm2"])
    return _rmsnorm(p2, VW["mm_post_norm"], proj_eps)


def test_kimi_moonvit_v2_pytorch_reference_multimodal_and_vision_lora(tmp_path):
    assert RUNNER.exists(), "Build ./runner before running test_kimi_reference.py"

    ckpt = tmp_path / "kimi_vlm_ckpt"
    ckpt.mkdir()
    specials = [
        "[BOS]",
        "[EOS]",
        "<|open|>",
        "<|close|>",
        "<|sep|>",
        "<|end_of_msg|>",
        "<|media_begin|>",
        "<|media_content|>",
        "<|media_end|>",
        "<|media_pad|>",
        "<|kimi_image_placeholder|>",
    ]
    V, D, FFD = 256 + len(specials), 64, 128
    vcfg = {
        "model_type": "moonvit",
        "vt_num_hidden_layers": 2,
        "vt_hidden_size": 16,
        "qkv_hidden_size": 24,  # exercises non-square QKV projection (QD=24 != D=16, head_dim=12)!
        "vt_num_attention_heads": 2,
        "vt_intermediate_size": 32,
        "text_hidden_size": D,
        "patch_size": 4,
        "init_pos_emb_height": 4,
        "init_pos_emb_width": 4,
        "merge_kernel_size": [2, 2],
        "projector_ln_eps": 1e-5,
    }
    cfg = {
        "architectures": ["KimiK31ForConditionalGeneration"],
        "model_type": "kimi_k31",
        "hidden_size": D,
        "intermediate_size": FFD,
        "num_hidden_layers": 3,
        "vocab_size": V,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-5,
        "attn_res_block_size": 2,
        "activation_situ_beta": 4.0,
        "activation_situ_linear_beta": 25.0,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "kda_gate_rank": 32,
        "linear_attn_config": {
            "num_heads": 2,
            "head_dim": 32,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "full_attn_layers": [3],
        },
        "num_attention_heads": 2,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32,
        "v_head_dim": 32,
        "q_lora_rank": 64,
        "kv_lora_rank": 64,
        "mla_use_nope": True,
        "mla_use_output_gate": True,
        "dsa_config": {"dsa_layers": [3], "index_num_heads": 2, "index_head_dim": 32, "index_topk": 4},
        "num_experts": 8,
        "num_experts_per_token": 3,
        "num_shared_experts": 1,
        "moe_intermediate_size": 64,
        "routed_expert_hidden_size": 64,
        "latent_moe_use_norm": True,
        "moe_renormalize": True,
        "routed_scaling_factor": 1.0,
        "vision_config": vcfg,
    }
    (ckpt / "config.json").write_text(json.dumps(cfg))
    (ckpt / "preprocessor_config.json").write_text(
        json.dumps({"media_proc_cfg": {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}})
    )
    lines = [f"{base64.b64encode(bytes([b])).decode()} {b}" for b in range(256)]
    (ckpt / "tiktoken.model").write_text("\n".join(lines) + "\n")
    tok_id = {tok: 256 + i for i, tok in enumerate(specials)}
    (ckpt / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "add_bos_token": False,
                "bos_token": "[BOS]",
                "eos_token": "<|end_of_msg|>",
                "added_tokens_decoder": {
                    str(256 + i): {"content": tok, "special": True} for i, tok in enumerate(specials)
                },
            }
        )
    )

    gen = torch.Generator().manual_seed(20261231)
    st = {}
    W = {"layers": []}
    W["embed"], st["language_model.model.embed_tokens.weight"] = _bf16_tensor(gen, (V, D))
    W["out_norm"], st["language_model.model.norm.weight"] = _bf16_tensor(gen, (D,), 0.1, 1.0)
    W["lm_head"], st["language_model.lm_head.weight"] = _bf16_tensor(gen, (V, D))
    W["out_res_norm"], st["language_model.model.output_attn_res_norm.weight"] = _bf16_tensor(gen, (D,), 0.1, 1.0)
    t_orp, st["language_model.model.output_attn_res_proj.weight"] = _bf16_tensor(gen, (1, D), 0.15)
    W["out_res_proj"] = t_orp.squeeze(0)

    for l in range(3):
        p = f"language_model.model.layers.{l}"
        lw = {}
        lw["in_norm"], st[f"{p}.input_layernorm.weight"] = _bf16_tensor(gen, (D,), 0.1, 1.0)
        lw["post_norm"], st[f"{p}.post_attention_layernorm.weight"] = _bf16_tensor(gen, (D,), 0.1, 1.0)
        lw["attn_res_norm"], st[f"{p}.self_attention_res_norm.weight"] = _bf16_tensor(gen, (D,), 0.1, 1.0)
        t_arp, st[f"{p}.self_attention_res_proj.weight"] = _bf16_tensor(gen, (1, D), 0.15)
        lw["attn_res_proj"] = t_arp.squeeze(0)
        lw["ffn_res_norm"], st[f"{p}.mlp_res_norm.weight"] = _bf16_tensor(gen, (D,), 0.1, 1.0)
        t_mrp, st[f"{p}.mlp_res_proj.weight"] = _bf16_tensor(gen, (1, D), 0.15)
        lw["ffn_res_proj"] = t_mrp.squeeze(0)

        if l != 2:
            lw["q"], st[f"{p}.self_attn.q_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["k"], st[f"{p}.self_attn.k_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["v"], st[f"{p}.self_attn.v_proj.weight"] = _bf16_tensor(gen, (64, D))
            for cn in ("q", "k", "v"):
                t, item = _bf16_tensor(gen, (64, 1, 4), 0.2)
                lw[f"{cn}_conv"] = t[:, 0, :]
                st[f"{p}.self_attn.{cn}_conv1d.weight"] = item
            lw["fa"], st[f"{p}.self_attn.f_a_proj.weight"] = _bf16_tensor(gen, (32, D))
            lw["fb"], st[f"{p}.self_attn.f_b_proj.weight"] = _bf16_tensor(gen, (64, 32))
            lw["dt_bias"], st[f"{p}.self_attn.dt_bias"] = _f32_tensor(gen, (64,), 0.1, 0.05)
            lw["a_log"], st[f"{p}.self_attn.A_log"] = _f32_tensor(gen, (2,), 0.2, -0.5)
            lw["b"], st[f"{p}.self_attn.b_proj.weight"] = _bf16_tensor(gen, (2, D))
            lw["g"], st[f"{p}.self_attn.g_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["o_norm"], st[f"{p}.self_attn.o_norm.weight"] = _f32_tensor(gen, (32,), 0.1, 1.0)
            lw["o"], st[f"{p}.self_attn.o_proj.weight"] = _bf16_tensor(gen, (D, 64))
        else:
            lw["q_a"], st[f"{p}.self_attn.q_a_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["q_a_norm"], st[f"{p}.self_attn.q_a_layernorm.weight"] = _bf16_tensor(gen, (64,), 0.1, 1.0)
            lw["q_b"], st[f"{p}.self_attn.q_b_proj.weight"] = _bf16_tensor(gen, (128, 64))
            lw["kv_a"], st[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = _bf16_tensor(gen, (96, D))
            lw["kv_a_norm"], st[f"{p}.self_attn.kv_a_layernorm.weight"] = _bf16_tensor(gen, (64,), 0.1, 1.0)
            lw["kv_b"], st[f"{p}.self_attn.kv_b_proj.weight"] = _bf16_tensor(gen, (128, 64))
            lw["g"], st[f"{p}.self_attn.g_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["o"], st[f"{p}.self_attn.o_proj.weight"] = _bf16_tensor(gen, (D, 64))
            lw["idx_wq_b"], st[f"{p}.self_attn.indexer.wq_b.weight"] = _bf16_tensor(gen, (64, 64))
            lw["idx_wk"], st[f"{p}.self_attn.indexer.wk.weight"] = _bf16_tensor(gen, (32, D))
            lw["idx_kn_w"], st[f"{p}.self_attn.indexer.k_norm.weight"] = _bf16_tensor(gen, (32,), 0.1, 1.0)
            lw["idx_kn_b"], st[f"{p}.self_attn.indexer.k_norm.bias"] = _bf16_tensor(gen, (32,), 0.05)
            lw["idx_w"], st[f"{p}.self_attn.indexer.weights_proj.weight"] = _bf16_tensor(gen, (2, D))

        if l == 0:
            lw["fg"], st[f"{p}.mlp.gate_proj.weight"] = _bf16_tensor(gen, (FFD, D))
            lw["fu"], st[f"{p}.mlp.up_proj.weight"] = _bf16_tensor(gen, (FFD, D))
            lw["fd"], st[f"{p}.mlp.down_proj.weight"] = _bf16_tensor(gen, (D, FFD))
        else:
            mp = f"{p}.block_sparse_moe"
            lw["gate"], st[f"{mp}.gate.weight"] = _bf16_tensor(gen, (8, D), 0.25)
            lw["bias"], st[f"{mp}.gate.e_score_correction_bias"] = _f32_tensor(gen, (8,), 0.05)
            lw["sh_g"], st[f"{mp}.shared_experts.gate_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["sh_u"], st[f"{mp}.shared_experts.up_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["sh_d"], st[f"{mp}.shared_experts.down_proj.weight"] = _bf16_tensor(gen, (D, 64))
            lw["lat_down"], st[f"{mp}.routed_expert_down_proj.weight"] = _bf16_tensor(gen, (64, D))
            lw["lat_up"], st[f"{mp}.routed_expert_up_proj.weight"] = _bf16_tensor(gen, (D, 64))
            lw["lat_norm"], st[f"{mp}.routed_expert_norm.weight"] = _bf16_tensor(gen, (64,), 0.1, 1.0)
            lw["exps"] = []
            for e in range(8):
                w1, p1, s1 = _ct_mxfp4_tensor(gen, 64, 64)
                w3, p3, s3 = _ct_mxfp4_tensor(gen, 64, 64)
                w2, p2, s2 = _ct_mxfp4_tensor(gen, 64, 64)
                st[f"{mp}.experts.{e}.w1.weight_packed"], st[f"{mp}.experts.{e}.w1.weight_scale"] = p1, s1
                st[f"{mp}.experts.{e}.w3.weight_packed"], st[f"{mp}.experts.{e}.w3.weight_scale"] = p3, s3
                st[f"{mp}.experts.{e}.w2.weight_packed"], st[f"{mp}.experts.{e}.w2.weight_scale"] = p2, s2
                lw["exps"].append((w1, w3, w2))
        W["layers"].append(lw)

    # MoonViT-V2 + PatchMergerMLPV2 weights (QD=24 != D_vt=16, mdim=64)
    D_vt, QD_vt, FF_vt = 16, 24, 32
    mdim = D_vt * 4
    VW = {"blocks": []}
    VW["patch_proj"], st["vision_tower.patch_embed.proj.weight"] = _bf16_tensor(gen, (D_vt, 3, 4, 4), 0.18)
    VW["pos_emb"], st["vision_tower.patch_embed.pos_emb.weight"] = _bf16_tensor(gen, (4, 4, D_vt), 0.08)
    for b in range(2):
        vp = f"vision_tower.encoder.blocks.{b}"
        vb = {}
        vb["norm0"], st[f"{vp}.norm0.weight"] = _bf16_tensor(gen, (D_vt,), 0.1, 1.0)
        vb["wqkv"], st[f"{vp}.wqkv.weight"] = _bf16_tensor(gen, (3 * QD_vt, D_vt), 0.16)
        vb["wo"], st[f"{vp}.wo.weight"] = _bf16_tensor(gen, (D_vt, QD_vt), 0.16)
        vb["norm1"], st[f"{vp}.norm1.weight"] = _bf16_tensor(gen, (D_vt,), 0.1, 1.0)
        vb["fc0"], st[f"{vp}.mlp.fc0.weight"] = _bf16_tensor(gen, (FF_vt, D_vt), 0.16)
        vb["fc1"], st[f"{vp}.mlp.fc1.weight"] = _bf16_tensor(gen, (D_vt, FF_vt), 0.16)
        VW["blocks"].append(vb)
    VW["final_ln"], st["vision_tower.encoder.final_layernorm.weight"] = _bf16_tensor(gen, (D_vt,), 0.1, 1.0)
    VW["mm0"], st["mm_projector.proj.0.weight"] = _bf16_tensor(gen, (mdim, mdim), 0.15)
    VW["mm2"], st["mm_projector.proj.2.weight"] = _bf16_tensor(gen, (D, mdim), 0.15)
    VW["mm_post_norm"], st["mm_projector.post_norm.weight"] = _bf16_tensor(gen, (D,), 0.1, 1.0)

    _write_safetensors(st, ckpt / "model.safetensors")

    out_dir = tmp_path / "kimi_mm_bundle"
    out_dir.mkdir()
    base_gguf = out_dir / "kimi_vlm.gguf"
    mmproj_gguf = out_dir / "kimi_vlm-mmproj-BF16.gguf"

    subprocess.run(
        [
            str(RUNNER),
            "derive",
            "-m",
            str(ckpt),
            "-o",
            str(base_gguf),
            "--quant",
            "bf16",
            "--embd-quant",
            "bf16",
            "--gate-quant",
            "bf16",
            "--warm-quant",
            "mxfp4",
            "--license",
            "Apache-2.0",
        ],
        check=True,
    )
    # Automatic MoonViT-V2 mmproj conversion when -o contains 'mmproj' (default BF16 AND explicit --quant f32)
    subprocess.run(
        [str(RUNNER), "derive", "-m", str(ckpt), "-o", str(mmproj_gguf)],
        check=True,
    )
    assert mmproj_gguf.is_file() and mmproj_gguf.stat().st_size > 1024
    mmproj_f32 = tmp_path / "kimi_vlm-mmproj-F32.gguf"
    subprocess.run(
        [str(RUNNER), "derive", "-m", str(ckpt), "-o", str(mmproj_f32), "--quant", "f32"],
        check=True,
    )
    assert mmproj_f32.is_file() and mmproj_f32.stat().st_size > mmproj_gguf.stat().st_size

    # Negative controls on mmproj conversion: mismatched config shape, non-multiple-of-4 head_dim, & unsupported dtype!
    bad_shape_dir = tmp_path / "bad_shape_ckpt"
    bad_shape_dir.mkdir()
    bad_cfg = json.loads(json.dumps(cfg))
    bad_cfg["vision_config"]["qkv_hidden_size"] = 32  # mismatches [72, 16] wqkv in safetensors!
    (bad_shape_dir / "config.json").write_text(json.dumps(bad_cfg))
    shutil.copyfile(ckpt / "model.safetensors", bad_shape_dir / "model.safetensors")
    r_bad_shape = subprocess.run(
        [str(RUNNER), "derive", "-m", str(bad_shape_dir), "-o", str(tmp_path / "bad_shape_mmproj.gguf")],
        capture_output=True,
        text=True,
    )
    assert r_bad_shape.returncode != 0 and "shape mismatch" in r_bad_shape.stderr

    bad_hd_dir = tmp_path / "bad_hd_ckpt"
    bad_hd_dir.mkdir()
    bad_hd_cfg = json.loads(json.dumps(cfg))
    bad_hd_cfg["vision_config"]["qkv_hidden_size"] = 20  # head_dim = 10 (% 4 != 0)
    (bad_hd_dir / "config.json").write_text(json.dumps(bad_hd_cfg))
    shutil.copyfile(ckpt / "model.safetensors", bad_hd_dir / "model.safetensors")
    r_bad_hd = subprocess.run(
        [str(RUNNER), "derive", "-m", str(bad_hd_dir), "-o", str(tmp_path / "bad_hd_mmproj.gguf")],
        capture_output=True,
        text=True,
    )
    assert r_bad_hd.returncode != 0 and "invalid vision_config geometry" in r_bad_hd.stderr

    bad_dt_dir = tmp_path / "bad_dt_ckpt"
    bad_dt_dir.mkdir()
    (bad_dt_dir / "config.json").write_text(json.dumps(cfg))
    st_bad_dt = dict(st)
    st_bad_dt["mm_projector.post_norm.weight"] = ("I8", (D,), bytes([1] * D))
    _write_safetensors(st_bad_dt, bad_dt_dir / "model.safetensors")
    r_bad_dt = subprocess.run(
        [str(RUNNER), "derive", "-m", str(bad_dt_dir), "-o", str(tmp_path / "bad_dt_mmproj.gguf")],
        capture_output=True,
        text=True,
    )
    assert r_bad_dt.returncode != 0 and "unsupported safetensors dtype" in r_bad_dt.stderr

    # Non-multiple-of-8 RGBA PNG (19x13 -> padded to 24x16 -> 6x4 patches -> 3x2 = 6 visual tokens)
    img_path = tmp_path / "alpha_19x13.png"
    rgba_u8 = _write_rgba_png(img_path, 19, 13)
    img_b64 = "data:image/png;base64," + base64.b64encode(img_path.read_bytes()).decode("ascii")
    ref_vis = _pytorch_moonvit_v2_forward(rgba_u8, vcfg, VW)
    assert ref_vis.shape == (6, D)

    def encode_xtml(parts):
        ids = []
        for item in parts:
            if isinstance(item, int):
                ids.append(item)
            elif item in tok_id:
                ids.append(tok_id[item])
            else:
                ids.extend(item.encode("utf-8"))
        return ids

    # 1. Exact PyTorch FP64 multimodal parity on HTTP /v1/chat/completions (render_kimi_k3 + MoonViT-V2)
    #    with --no-think (reasoning_effort="none") across CPU (--gpu off) and GPU (--gpu auto),
    #    using sibling *mmproj*.gguf auto-discovery (no explicit --mmproj passed!).
    chat_parts_pre = [
        "<|open|>",
        'message role="user"',
        "<|sep|>",
        "<|media_begin|>",
        "image 19x13",
        "<|media_content|>",
    ]
    pre_ids = encode_xtml(chat_parts_pre)
    pos_start = len(pre_ids)
    full_ids = (
        pre_ids
        + [tok_id["<|media_pad|>"]] * 6
        + encode_xtml(
            [
                "<|media_end|>",
                "What?",
                "<|close|>",
                "message",
                "<|sep|>",
                "<|end_of_msg|>",
                "<|open|>",
                'message role="assistant"',
                "<|sep|>",
                "<|open|>",
                "response",
                "<|sep|>",
            ]
        )
    )
    ref_logits_last = _pytorch_kimi_forward(full_ids, cfg, W, mm_overrides={pos_start: ref_vis})[-1]
    ref_logp_last = F.log_softmax(ref_logits_last, dim=-1)
    ref_top1 = int(ref_logits_last.argmax())

    for gpu_flag in ("off", "auto"):
        with RunnerServer(
            str(RUNNER),
            base_gguf,
            ctx=256,
            parallel=1,
            extra_args=["--gpu", gpu_flag, "-t", "2"],
        ) as srv:
            with urllib.request.urlopen(srv.base_url + "/v1/models", timeout=30) as r:
                mid = json.load(r)["data"][0]["id"]
            req = urllib.request.Request(
                srv.base_url + "/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": mid,
                        "max_tokens": 1,
                        "temperature": 0,
                        "enable_thinking": False,
                        "logprobs": True,
                        "top_logprobs": 8,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": img_b64}},
                                    {"type": "text", "text": "What?"},
                                ],
                            }
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                doc = json.load(r)
            assert doc["usage"]["prompt_tokens"] == len(full_ids), (
                f"prompt_tokens {doc['usage']['prompt_tokens']} != {len(full_ids)} on gpu={gpu_flag}"
            )
            top_list = doc["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            # Verify top-1 byte/token and tight logprob match against PyTorch FP64 MoonViT-V2 + Kimi-K3.1-Pro!
            got_tok0 = top_list[0]["token"]
            exp_tok0 = specials[ref_top1 - 256] if ref_top1 >= 256 else bytes([ref_top1]).decode("latin-1")
            if ref_top1 < 128 and 32 <= ref_top1 < 127:
                assert got_tok0 == exp_tok0, f"top1 token {got_tok0!r} != {exp_tok0!r} on gpu={gpu_flag}"
            max_dlp = abs(float(top_list[0]["logprob"]) - float(ref_logp_last[ref_top1]))
            assert max_dlp < 5e-4, f"multimodal top-1 logprob diff {max_dlp} >= 5e-4 on gpu={gpu_flag}"

    # 2. Joint Vision + Text LoRA training (--vision-lora all) through Kimi-K3.1-Pro AttnRes:
    #    descending loss, v.blk.* + mm.* + blk.* adaptation, 2-run byte-identical SHA-256, and VERIFIED replay!
    vlm_jsonl = tmp_path / "kimi_vlm_train.jsonl"
    vlm_jsonl.write_text(
        json.dumps({"image": str(img_path), "prompt": "What?", "completion": " Kimi logo"}) + "\n" * 1
        + json.dumps({"image": img_b64, "prompt": "Check", "completion": " MoonViT ok"}) + "\n",
        encoding="utf-8",
    )
    vlm_shas = []
    for run_idx in range(2):
        ad_out = tmp_path / f"kimi_vlm_lora_{run_idx}.gguf"
        tr = subprocess.run(
            [
                str(RUNNER),
                "train",
                str(vlm_jsonl),
                "-m",
                str(base_gguf),
                "--mmproj",
                str(mmproj_gguf),
                "--vision-lora",
                "all",
                "--out",
                str(ad_out),
                "--steps",
                "4",
                "--lora-rank",
                "2",
                "--lr",
                "5e-3",
                "--ctx",
                "192",
                "-t",
                "2",
                "-s",
                "2026",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        step_docs = [json.loads(ln) for ln in tr.stdout.splitlines() if ln.strip().startswith("{") and '"loss"' in ln]
        assert len(step_docs) == 4
        assert step_docs[2]["loss"] < step_docs[0]["loss"] and step_docs[3]["loss"] < step_docs[1]["loss"], step_docs
        vlm_shas.append(hashlib.sha256(ad_out.read_bytes()).hexdigest())

    assert vlm_shas[0] == vlm_shas[1], f"Multimodal Vision+Text LoRA runs were not byte-identical: {vlm_shas}"
    rep = subprocess.run(
        [
            str(RUNNER),
            "attest",
            "replay",
            str(tmp_path / "kimi_vlm_lora_0.gguf.train.json"),
            "-m",
            str(base_gguf),
            "--mmproj",
            str(mmproj_gguf),
            "--data",
            str(vlm_jsonl),
            "--allow-same-binary",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "VERIFIED" in (rep.stdout + rep.stderr)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "t1").mkdir()
        test_kimi_pytorch_reference_and_replay_and_lora_determinism(Path(td) / "t1")
        (Path(td) / "t2").mkdir()
        test_kimi_moonvit_v2_pytorch_reference_multimodal_and_vision_lora(Path(td) / "t2")
    print("test_kimi_reference.py: ALL CHECKS PASSED")
