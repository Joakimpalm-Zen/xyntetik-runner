"""Tiny paired Inkling 2 / DSpark fixture: real DFlash layout, Q8_0 matrices."""
import argparse
from pathlib import Path
import math
import struct

import inkling2_tiny as ik


def make(path, *, vocab_mismatch=False, bad_tap=False):
    H, F, Q, C, HD, R, V = 64, 64, 64, 32, 32, 32, ik.VUSED
    A = "dflash."
    kv = [("general.architecture", ik.STR, "dflash"),
          ("general.alignment", ik.U32, 32)]
    for k, v in {
        "block_count": 3, "context_length": 512, "embedding_length": H,
        "feed_forward_length": F, "attention.head_count": 2,
        "attention.head_count_kv": 1, "attention.key_length": HD,
        "attention.value_length": HD, "rope.dimension_count": HD,
        "attention.sliding_window": 17, "block_size": 8,
    }.items():
        kv.append((A + k, ik.U32, v))
    kv.extend([(A + "rope.freq_base", ik.F32, 1000000.0),
               (A + "attention.layer_norm_rms_epsilon", ik.F32, 1e-6),
               (A + "final_logit_softcapping", ik.F32, 30.0),
               (A + "attention.sliding_window_pattern", ik.ARR, (ik.BOOL, [True, False, True])),
               (A + "target_layers", ik.ARR, (ik.I32, [5, 23, 40 if bad_tap else 41, 48])),
               (A + "sample_from_anchor", ik.BOOL, False),
               (A + "has_confidence_head", ik.BOOL, False),
               (A + "has_markov_context", ik.BOOL, True)])
    for key, ty, value in ik._kvs():
        if key.startswith("tokenizer."):
            if key == "tokenizer.ggml.tokens" and vocab_mismatch:
                subtype, tokens = value
                value = (subtype, ["wrong"] + tokens[1:])
            kv.append((key, ty, value))
    ts = []

    def add(name, dims, *, norm=False, mix=False, bias=False):
        n = math.prod(dims)
        data = (struct.pack(f"<{n}f", *([1.0] * n)) if norm else
                struct.pack("<4f", .1, .2, .3, .4) if mix else
                ik._f32(n, .05 if bias else .15, len(ts) + 3001))
        ty = ik.T_F32
        if len(dims) == 2:
            data, ty = ik._q8_0(data), ik.T_Q8_0
        ts.append((name, dims, ty, data))

    for l in range(3):
        p = f"blk.{l}."
        add(p + "ctx_mix.weight", [4], mix=True)
        for field in ("ctx_norm", "attn_norm", "ffn_norm"):
            add(p + field + ".weight", [H], norm=True)
        for field in ("attn_q_norm", "attn_k_norm", "attn_k_ctx_norm"):
            add(p + field + ".weight", [HD], norm=True)
        for field, dims in {
            "attn_q": [H, Q], "attn_k": [H, C], "attn_v": [H, C],
            "attn_k_ctx": [H, C], "attn_v_ctx": [H, C],
            "attn_output": [Q, H], "ffn_gate": [H, F],
            "ffn_up": [H, F], "ffn_down": [F, H],
        }.items():
            add(p + field + ".weight", dims)
    add("markov_ctx_mix.weight", [4], mix=True)
    add("markov_ctx_norm.weight", [H], norm=True)
    add("markov_w1.weight", [R, V])
    add("markov_w2.weight", [R, V])
    add("markov_w2.bias", [V], bias=True)
    add("joint_proj.weight", [2*H+2*R, 3*R])
    add("joint_proj.bias", [3*R], bias=True)
    add("mask_embd.weight", [H, 7])
    add("output_norm.weight", [H], norm=True)
    add("token_embd_norm.weight", [H], norm=True)
    assert len(ts) == 58
    return ik._write(Path(path), kv, ts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--vocab-mismatch", action="store_true")
    p.add_argument("--bad-tap", action="store_true")
    a = p.parse_args()
    make(a.out, vocab_mismatch=a.vocab_mismatch, bad_tap=a.bad_tap)
