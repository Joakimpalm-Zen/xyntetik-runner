#!/usr/bin/env python3
"""Small separate-bank Mellum MoE with Q/K norm, wider Q than embedding,
3:1 sliding/global attention and full-layer YaRN. The mixed sibling uses
legacy Q5_0 and Q8_0 down banks on alternating layers, as the release file
does; its other matrices stay F32 for an independent fixture. The q5_0 sibling
stores all three expert banks (gate, up, down) as Q5_0, for the fused gate-up
and the grouped GEMM of that type.
"""
import random
import struct
import sys

from gguf_fixture import (
    T_Q5_0, T_Q8_0, kab, kaf, kai, kas, kb, kf, ks, ku, ones,
    pack, q5_0_row, write_gguf,
)

if len(sys.argv) != 2:
    raise SystemExit("usage: make-test-mellum.py OUTPUT_PREFIX")
prefix = sys.argv[1]
rng = random.Random(3825)
E, F, H, KV, D, X, K, L = 256, 256, 8, 2, 64, 4, 2, 4
V = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
T = [2, 3, 3] + [6] * 256


def weights(n, amp=.12):
    return [rng.uniform(-amp, amp) for _ in range(n)]


def q8_row(values):
    result = bytearray()
    for i in range(0, len(values), 32):
        row = values[i:i+32]
        d = max(abs(v) for v in row) / 127
        q = [max(-127, min(127, round(v / d))) if d else 0 for v in row]
        result.extend(struct.pack("<e32b", d, *q))
    return bytes(result)


tensors = [
    ("token_embd.weight", [E, len(V)], pack(weights(E * len(V)))),
    ("output_norm.weight", [E], ones(E)),
    ("output.weight", [E, len(V)], pack(weights(E * len(V)))),
]
mixed_down = {}
q5_0_banks = {}
for l in range(L):
    pre = f"blk.{l}."
    tensors.extend([
        (pre + "attn_norm.weight", [E], ones(E)),
        (pre + "attn_q.weight", [E, H * D], pack(weights(E * H * D))),
        (pre + "attn_k.weight", [E, KV * D], pack(weights(E * KV * D))),
        (pre + "attn_v.weight", [E, KV * D], pack(weights(E * KV * D))),
        (pre + "attn_output.weight", [H * D, E], pack(weights(H * D * E))),
        (pre + "attn_q_norm.weight", [D], ones(D)),
        (pre + "attn_k_norm.weight", [D], ones(D)),
        (pre + "ffn_norm.weight", [E], ones(E)),
        (pre + "ffn_gate_inp.weight", [E, X], pack(weights(E * X, .24))),
    ])
    for bank in ("gate", "up"):
        vals = weights(E * F * X)
        name = pre + f"ffn_{bank}_exps.weight"
        tensors.append((name, [E, F, X], pack(vals)))
        q5_0_banks[name] = (name, [E, F, X], b"".join(q5_0_row(vals[i:i+E]) for i in range(0, len(vals), E)), T_Q5_0)
    # Distinct experts, including negative and positive extrema; a real router
    # selects among them on different residuals. Down-bank types alternate.
    down = weights(F * E * X)
    down[:4] = [-.2, 0.0, .2, -.1]
    name = pre + "ffn_down_exps.weight"
    tensors.append((name, [F, E, X], pack(down)))
    quant = q5_0_row if l % 2 else q8_row
    kind = T_Q5_0 if l % 2 else T_Q8_0
    payload = b"".join(quant(down[i:i+F]) for i in range(0, len(down), F))
    mixed_down[name] = (name, [F, E, X], payload, kind)
    q5_0_banks[name] = (name, [F, E, X], b"".join(q5_0_row(down[i:i+F]) for i in range(0, len(down), F)), T_Q5_0)

kv = [
    ks("general.architecture", "mellum"),
    ku("mellum.block_count", L), ku("mellum.context_length", 256),
    ku("mellum.embedding_length", E), ku("mellum.feed_forward_length", F),
    ku("mellum.attention.head_count", H), ku("mellum.attention.head_count_kv", KV),
    ku("mellum.attention.key_length", D), ku("mellum.attention.value_length", D),
    kf("mellum.attention.layer_norm_rms_epsilon", 1e-6),
    ku("mellum.rope.dimension_count", D), kf("mellum.rope.freq_base", 50000),
    kf("mellum.rope.freq_base_swa", 10000), ks("mellum.rope.scaling.type", "yarn"),
    kf("mellum.rope.scaling.factor", 4), ku("mellum.rope.scaling.original_context_length", 64),
    kf("mellum.rope.scaling.yarn_attn_factor", 1.2),
    kf("mellum.rope.scaling.yarn_beta_fast", 32), kf("mellum.rope.scaling.yarn_beta_slow", 1),
    ku("mellum.attention.sliding_window", 16),
    kab("mellum.attention.sliding_window_pattern", [True, True, True, False]),
    ku("mellum.expert_count", X), ku("mellum.expert_used_count", K),
    ku("mellum.expert_feed_forward_length", F), kb("mellum.expert_weights_norm", True),
    ks("tokenizer.ggml.model", "llama"), kas("tokenizer.ggml.tokens", V),
    kaf("tokenizer.ggml.scores", [0.0] * len(V)), kai("tokenizer.ggml.token_type", T),
    ku("tokenizer.ggml.bos_token_id", 1), ku("tokenizer.ggml.eos_token_id", 2),
    kb("tokenizer.ggml.add_bos_token", True),
]
write_gguf(prefix + ".gguf", tensors, kv)
write_gguf(prefix + "-mixed.gguf", [mixed_down.get(t[0], t) for t in tensors], kv)
write_gguf(prefix + "-q5_0.gguf", [q5_0_banks.get(t[0], t) for t in tensors], kv)
