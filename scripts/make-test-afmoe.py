#!/usr/bin/env python3
"""Small F32 afmoe (Arcee Trinity) in the published file's shape, for the device and training gates.

Checked against the publisher's own modeling_afmoe.py (arcee-ai/Trinity-Nano-Preview, remote code) and the
Trinity-Nano-Preview GGUF header:
  * muP: the embeddings times sqrt(n_embd) (no key; the runner's afmoe rule);
  * GQA with per-head Q/K RMS norms before rope, rope only on the sliding layers: three sliding to one global, the
    global layers NoPE (the afmoe default no_rope step 4);
  * the output gate: a separate attn_gate projection of the normed input, sigmoid, elementwise before attn_output;
  * four norms a block: attn_norm, post_attention_norm on the attention output before its residual add, ffn_norm,
    post_ffw_norm on the FFN output before its add;
  * the first leading_dense_block_count blocks dense; then a sigmoid router over 128 experts top 8 whose selection
    alone takes the bias (exp_probs_b.bias), the selected weights renormalised and scaled (expert_weights_scale
    2.826, Trinity's), and one ungated shared expert of the expert width added beside them;
  * an untied head.

The widths are multiples of 32, so the runner's --rewrite --quant q8_0 writes the published file's type.
AFMOE_TEST_EXPERTS and AFMOE_TEST_USED (default 128 and 8, Trinity's) narrow the router for the finite-difference
gate, whose cost the expert count drives.
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
from gguf_fixture import kai, kaf, kas, kb, kf, ks, ku, ones, pack, write_gguf  # noqa: E402

if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
    raise SystemExit("usage: make-test-afmoe.py OUTPUT")
rng = random.Random(1425)
E, H, KV, D, L, LEAD = 256, 4, 1, 64, 6, 2
X, K = int(os.environ.get("AFMOE_TEST_EXPERTS", "128")), int(os.environ.get("AFMOE_TEST_USED", "8"))
F, FD, WIN, CTX = 64, 512, 8, 256
V = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
TT = [2, 3, 3] + [6] * 256


def weights(n, amp=.06):
    return [rng.uniform(-amp, amp) for _ in range(n)]


def norm(n, spread=.2):
    return pack([1 + rng.uniform(-spread, spread) for _ in range(n)])


q_dim, kv_dim = H * D, KV * D
tensors = [("token_embd.weight", [E, len(V)], pack(weights(E * len(V), .06 / math.sqrt(E) * 4))),
           ("output_norm.weight", [E], norm(E)),
           ("output.weight", [E, len(V)], pack(weights(E * len(V))))]
for layer in range(L):
    pre = f"blk.{layer}."
    tensors += [
        (pre + "attn_norm.weight", [E], norm(E)),
        (pre + "attn_q.weight", [E, q_dim], pack(weights(E * q_dim))),
        (pre + "attn_k.weight", [E, kv_dim], pack(weights(E * kv_dim))),
        (pre + "attn_v.weight", [E, kv_dim], pack(weights(E * kv_dim))),
        (pre + "attn_q_norm.weight", [D], norm(D)),
        (pre + "attn_k_norm.weight", [D], norm(D)),
        (pre + "attn_gate.weight", [E, q_dim], pack(weights(E * q_dim, .2))),
        (pre + "attn_output.weight", [q_dim, E], pack(weights(q_dim * E))),
        (pre + "post_attention_norm.weight", [E], norm(E)),
        (pre + "ffn_norm.weight", [E], norm(E)),
        (pre + "post_ffw_norm.weight", [E], norm(E)),
    ]
    if layer < LEAD:
        tensors += [(pre + "ffn_gate.weight", [E, FD], pack(weights(E * FD))),
                    (pre + "ffn_up.weight", [E, FD], pack(weights(E * FD))),
                    (pre + "ffn_down.weight", [FD, E], pack(weights(FD * E)))]
        continue
    tensors += [
        (pre + "ffn_gate_inp.weight", [E, X], pack(weights(E * X, .3))),
        (pre + "exp_probs_b.bias", [X], pack(weights(X, .1))),
        (pre + "ffn_gate_exps.weight", [E, F, X], pack(weights(E * F * X))),
        (pre + "ffn_up_exps.weight", [E, F, X], pack(weights(E * F * X))),
        (pre + "ffn_down_exps.weight", [F, E, X], pack(weights(F * E * X))),
        (pre + "ffn_gate_shexp.weight", [E, F], pack(weights(E * F))),
        (pre + "ffn_up_shexp.weight", [E, F], pack(weights(E * F))),
        (pre + "ffn_down_shexp.weight", [F, E], pack(weights(F * E))),
    ]

A = "afmoe"
kv = [
    ks("general.architecture", A),
    ku(f"{A}.block_count", L), ku(f"{A}.context_length", CTX), ku(f"{A}.embedding_length", E),
    ku(f"{A}.feed_forward_length", FD), ku(f"{A}.attention.head_count", H), ku(f"{A}.attention.head_count_kv", KV),
    kf(f"{A}.rope.freq_base", 10000.0), kf(f"{A}.attention.layer_norm_rms_epsilon", 1e-5),
    ku(f"{A}.expert_used_count", K), ku(f"{A}.expert_group_count", 1), ku(f"{A}.expert_group_used_count", 1),
    ku(f"{A}.expert_gating_func", 2), ku(f"{A}.attention.key_length", D), ku(f"{A}.attention.value_length", D),
    ku(f"{A}.vocab_size", len(V)), ku(f"{A}.rope.dimension_count", D), ku(f"{A}.expert_count", X),
    ku(f"{A}.expert_shared_count", 1), ku(f"{A}.expert_feed_forward_length", F),
    ku(f"{A}.leading_dense_block_count", LEAD), kb(f"{A}.expert_weights_norm", True),
    kf(f"{A}.expert_weights_scale", 2.826), ku(f"{A}.attention.sliding_window", WIN),
    ks("tokenizer.ggml.model", "llama"), kas("tokenizer.ggml.tokens", V),
    kaf("tokenizer.ggml.scores", [0.0] * len(V)), kai("tokenizer.ggml.token_type", TT),
    ku("tokenizer.ggml.bos_token_id", 1), ku("tokenizer.ggml.eos_token_id", 2),
    kb("tokenizer.ggml.add_bos_token", False),
]
write_gguf(sys.argv[1], tensors, kv)
