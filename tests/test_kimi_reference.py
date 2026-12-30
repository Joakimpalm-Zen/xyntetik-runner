"""Independent PyTorch FP64 reference, VERIFIED/UNVERIFIABLE replay, and LoRA
byte-reproducibility gate for moonshotai/Kimi-K3.1-Pro (ARCH_KIMI / "kimi").
"""

import base64
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import pytest
    torch = pytest.importorskip("torch")
except ImportError:
    import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")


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


def _pytorch_kimi_forward(tokens_idx, cfg, W):
    T = len(tokens_idx)
    D = cfg["hidden_size"]
    eps = cfg["rms_norm_eps"]
    bs = cfg["attn_res_block_size"]

    prefix = W["embed"][tokens_idx].clone()  # [T, D]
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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        test_kimi_pytorch_reference_and_replay_and_lora_determinism(Path(td))
    print("test_kimi_reference.py: ALL CHECKS PASSED")
