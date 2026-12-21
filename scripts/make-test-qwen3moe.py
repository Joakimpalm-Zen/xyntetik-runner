#!/usr/bin/env python3
"""Small F32 Qwen3 pair in the published files' shape, for the device gates.

  PREFIX-moe.gguf    qwen3moe: per-head Q/K RMS norms, GQA 8:1 with a query
                     wider than the embedding (as Qwen3-30B-A3B's 32 x 128 over
                     2048), 128 routed experts top 8 (a real router, distinct
                     experts), no shared expert, an untied output, and only
                     the keys the published exports carry (no rope dimension,
                     no expert weight norm key, so the family's defaults rule).
  PREFIX-dense.gguf  qwen3: the same attention at GQA 4:1 with a dense SwiGLU
                     FFN and a tied output (no output.weight, as the merged
                     Qwen3-4B export).

Widths are multiples of 256, so the runner's --rewrite with --type-plan writes
every K-quant block the published files use, and --prune-experts derives an
expert count that is not a power of two (the keep-120 export).
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
from gguf_fixture import kai, kaf, kas, kb, kf, ks, ku, ones, pack, write_gguf  # noqa: E402

if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
    raise SystemExit("usage: make-test-qwen3moe.py OUTPUT_PREFIX")
prefix = sys.argv[1]
rng = random.Random(3307)
E, D, L, CTX = 256, 64, 2, 256
V = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
TT = [2, 3, 3] + [6] * 256


# The amplitude keeps the router clear of near-ties on the gates' texts: at .04 two experts tie to 1e-5 at a few
# positions of the CPU's own solo and chunked scores (RUNNER_MOE_TRACE), at .12 the CPU's two routes part by 1.5e-4
def weights(n, amp=.06):
    return [rng.uniform(-amp, amp) for _ in range(n)]


def attention(pre, h, kv):
    return [
        (pre + "attn_norm.weight", [E], ones(E)),
        (pre + "attn_q.weight", [E, h * D], pack(weights(E * h * D))),
        (pre + "attn_k.weight", [E, kv * D], pack(weights(E * kv * D))),
        (pre + "attn_v.weight", [E, kv * D], pack(weights(E * kv * D))),
        (pre + "attn_output.weight", [h * D, E], pack(weights(h * D * E))),
        (pre + "attn_q_norm.weight", [D], pack([1 + rng.uniform(-.2, .2) for _ in range(D)])),
        (pre + "attn_k_norm.weight", [D], pack([1 + rng.uniform(-.2, .2) for _ in range(D)])),
        (pre + "ffn_norm.weight", [E], ones(E)),
    ]


def header(arch, h, kv, ff, extra):
    return [
        ks("general.architecture", arch),
        ku(f"{arch}.block_count", L), ku(f"{arch}.context_length", CTX),
        ku(f"{arch}.embedding_length", E), ku(f"{arch}.feed_forward_length", ff),
        ku(f"{arch}.attention.head_count", h), ku(f"{arch}.attention.head_count_kv", kv),
        ku(f"{arch}.attention.key_length", D), ku(f"{arch}.attention.value_length", D),
        kf(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6), kf(f"{arch}.rope.freq_base", 1e6),
        *extra,
        ks("tokenizer.ggml.model", "llama"), kas("tokenizer.ggml.tokens", V),
        kaf("tokenizer.ggml.scores", [0.0] * len(V)), kai("tokenizer.ggml.token_type", TT),
        ku("tokenizer.ggml.bos_token_id", 1), ku("tokenizer.ggml.eos_token_id", 2),
        kb("tokenizer.ggml.add_bos_token", False),
    ]


# qwen3moe: 128 experts of width 256, top 8 (QWEN3MOE_TEST_EXPERTS sets the count, a scalar expert_count as the
# keep-120 export declares it, where --prune-experts writes the per-layer array)
H, KV, X, K, F = 16, 2, int(os.environ.get("QWEN3MOE_TEST_EXPERTS", "128")), 8, 256
moe = [("token_embd.weight", [E, len(V)], pack(weights(E * len(V)))),
       ("output_norm.weight", [E], ones(E)),
       ("output.weight", [E, len(V)], pack(weights(E * len(V))))]
for layer in range(L):
    pre = f"blk.{layer}."
    moe += attention(pre, H, KV)
    moe.append((pre + "ffn_gate_inp.weight", [E, X], pack(weights(E * X, .3))))
    moe.append((pre + "ffn_gate_exps.weight", [E, F, X], pack(weights(E * F * X))))
    moe.append((pre + "ffn_up_exps.weight", [E, F, X], pack(weights(E * F * X))))
    moe.append((pre + "ffn_down_exps.weight", [F, E, X], pack(weights(F * E * X))))
write_gguf(prefix + "-moe.gguf", moe, header("qwen3moe", H, KV, 768, [
    ku("qwen3moe.expert_count", X), ku("qwen3moe.expert_used_count", K),
    ku("qwen3moe.expert_feed_forward_length", F)]))

# qwen3 dense, tied output
H, KV, F = 16, 4, 512
dense = [("token_embd.weight", [E, len(V)], pack(weights(E * len(V)))),
         ("output_norm.weight", [E], ones(E))]
for layer in range(L):
    pre = f"blk.{layer}."
    dense += attention(pre, H, KV)
    dense.append((pre + "ffn_gate.weight", [E, F], pack(weights(E * F))))
    dense.append((pre + "ffn_up.weight", [E, F], pack(weights(E * F))))
    dense.append((pre + "ffn_down.weight", [F, E], pack(weights(F * E))))
write_gguf(prefix + "-dense.gguf", dense, header("qwen3", H, KV, F, []))
