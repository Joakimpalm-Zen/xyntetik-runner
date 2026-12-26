#!/usr/bin/env python3
"""A tiny qwen4exp (Qwen3.8-Flash-Next shaped) GGUF for the CPU forward gate.

Every tensor and key llama.cpp b11433's qwen4exp loader requires, at toy
dims and F32, so the same file loads in both engines and the greedy-agreement
anchor runs without the 84 GB release file. Gated DeltaNet blocks every
block but each full_attention_interval-th, routed experts with a gated shared
expert on every block, hyper-connections (HC streams), a PLE n-gram block at
block 1 with a hashed table sized to its head ranges, and the indexer tensors
on the attention blocks with compress_ratios 0 (dense attention in both
engines). Environment: QWEN4EXP_TEST_LAYERS (default 4), QWEN4EXP_TEST_SEED,
QWEN4EXP_TEST_EXPERTS (default 8; 512 is the release file's count),
QWEN4EXP_TEST_EMBD (default 32), QWEN4EXP_TEST_FF_EXP (default 16),
QWEN4EXP_TEST_STATE (the DeltaNet head width, default 8),
and QWEN4EXP_TEST_HC_BF16=1 (below).
QWEN4EXP_TEST_FUSED=1 writes the published projection layout.
QWEN4EXP_TEST_TOPK sets the indexer's top_k (default 2048).
QWEN4EXP_TEST_Q2_EXPERTS=1 writes Q2_K expert stacks (256-aligned widths).
QWEN4EXP_TEST_USED sets the routed top-k (default 2).
QWEN4EXP_TEST_PLE_SCALE=1 stores half-size table values and a scale of two.
QWEN4EXP_TEST_CONTROL_TAGS=1 adds the chat delimiters as control tokens and
makes greedy chat emit R, the thinking close, A and EOS from the primed prompt.
QWEN4EXP_TEST_METADATA_SPLIT=1 writes three parts at the output prefix,
with metadata in part 1, trunk tensors in part 2 and the table in part 3.
"""
import os
import struct
import sys

from gguf_fixture import T_Q2_K, q2_k_row, ku, kf, ks, kb, kas, kaf, kai, kau, kau64, kab, ones, write_gguf

OUT = sys.argv[1] if len(sys.argv) > 1 else "test-qwen4exp.gguf"
# the first argument is the output path: an option there (`--help`) used to
# be taken as a file name prefix and wrote a set of "--help.*" files
if str(OUT).startswith("-"):
    sys.exit(f"usage: {sys.argv[0]} [OUTPUT]: writes test fixtures to OUTPUT (got {str(OUT)!r})")
E, HEADS, KV, HD = 32, 4, 2, int(os.environ.get("QWEN4EXP_TEST_HEAD_DIM", "8"))  # HD multiple of 4
# QWEN4EXP_TEST_EMBD widens the residual and QWEN4EXP_TEST_HC_BF16=1 stores the
# hyper-connection mixers in BF16, as the release file does. At 512 a mixer's
# input is 4 * 512 = 2,048 wide: the shape CUDA's BF16 split-K decode kernel
# takes (enc_mv: BF16, at most 1,024 rows of at least 2,048), which the F32
# 128-wide default never reaches.
E = int(os.environ.get("QWEN4EXP_TEST_EMBD", str(E)))
HC_BF16 = os.environ.get("QWEN4EXP_TEST_HC_BF16", "") not in ("", "0")
PLE_BF16 = os.environ.get("QWEN4EXP_TEST_PLE_BF16") == "1"
LAYERS = int(os.environ.get("QWEN4EXP_TEST_LAYERS", "4"))
STATE, GROUPS, VHEADS, CONV = int(os.environ.get("QWEN4EXP_TEST_STATE", "8")), 2, 4, 4
# QWEN4EXP_TEST_HC_LOWRANK sets the mixers' low rank (default 16): at 512 with
# QWEN4EXP_TEST_EMBD=512 and QWEN4EXP_TEST_HC_BF16=1 a mixer's down projection is
# 2,048 -> 512, a wide split-K shape for test-prefill-bits (R6.62)
HC, HC_LR = 4, int(os.environ.get("QWEN4EXP_TEST_HC_LOWRANK", "16"))
# QWEN4EXP_TEST_EXPERTS raises the expert count (the release file has 512; a
# device path that clamped its router to 256 passed every 8-expert fixture)
N_EXP, N_USED, FF_SHEXP = (int(os.environ.get("QWEN4EXP_TEST_EXPERTS", "8")),
                          int(os.environ.get("QWEN4EXP_TEST_USED", "2")), 16)
FF_EXP = int(os.environ.get("QWEN4EXP_TEST_FF_EXP", "16"))
# QWEN4EXP_TEST_TOPK: the indexer's token budget. With QWEN4EXP_TEST_FUSED=1
# (compress ratio 4, a text export) a budget of 8 makes rows from position
# 11 on select 2 of their complete groups: the sparse attention at toy size.
IDX_HEADS, IDX_DIM = 2, (128 if HD >= 64 else max(8, HD))
IDX_TOPK = int(os.environ.get("QWEN4EXP_TEST_TOPK", "2048"))
PLE_LAYER, PLE_NGRAM, PLE_PER, PLE_K, PLE_DIM = 1, 3, 2, 4, 8
PLE_HEADS = (PLE_NGRAM - 1) * PLE_PER
PLE_VOCAB = [37, 41, 43, 47]              # one small prime per head
PLE_OFF = [sum(PLE_VOCAB[:h]) for h in range(PLE_HEADS)]
PLE_ROWS = PLE_OFF[-1] + PLE_VOCAB[-1]
PLE_MULT = [23703573157769, 20109073645365, 8052911324071]   # the release file's
VOCAB = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
TTYPE = [2, 3, 3] + [6] * 256
CONTROL_TAGS = os.environ.get("QWEN4EXP_TEST_CONTROL_TAGS") == "1"
if CONTROL_TAGS:
    tags = ["<tool_call>", "</tool_call>", "<think>", "</think>", "<|im_start|>", "<|im_end|>"]
    VOCAB += tags
    TTYPE += [3] * len(tags)  # GGUF_TOKEN_TYPE_CONTROL
if os.environ.get("QWEN4EXP_TEST_VISION_TAGS") == "1":
    vtags = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
    VOCAB += vtags
    TTYPE += [3] * len(vtags)


seed = int(os.environ.get("QWEN4EXP_TEST_SEED", "0x4e"), 0)
def rnd():
    global seed
    seed = (seed * 1103515245 + 12345) & 0x7fffffff
    return (seed / 0x7fffffff - .5) * .08
def data(n): return struct.pack(f"<{n}f", *(rnd() for _ in range(n)))
def vals(xs): return struct.pack(f"<{len(xs)}f", *xs)
# QWEN4EXP_TEST_ZERO=ple,hc,moe,attn,lin zeroes a component's output so a
# two-engine comparison can name the component that disagrees: the PLE table
# (its block adds nothing), the hc mixers (down/up/inject zero: the mix is
# mean/2, the combine weight 1), the expert and shared-expert down
# projections, the attention output projection, the DeltaNet out projection.
ZERO = set(filter(None, os.environ.get("QWEN4EXP_TEST_ZERO", "").split(",")))
if CONTROL_TAGS:
    ZERO.update(("ple", "hc", "moe", "attn", "lin"))
# QWEN4EXP_TEST_MTP=1 appends the NextN/MTP block (a full-attention block at
# index LAYERS plus the head's eh_proj/enorm/hnorm/hc_head mixer), declared
# with nextn_predict_layers 1 as llama.cpp's converter does; block_count
# counts it. The CPU head is then the oracle for the device head.
MTP = os.environ.get("QWEN4EXP_TEST_MTP", "") not in ("", "0")
ZERO_NAMES = {
    "ple":  ("per_layer_token_embd.weight",),
    "hc":   ("hc_attn_down", "hc_attn_up", "hc_attn_inject", "hc_ffn_down",
             "hc_ffn_up", "hc_ffn_inject", "output_hc_down", "output_hc_up"),
    "moe":  ("ffn_down_exps", "ffn_down_shexp"),
    "attn": ("attn_output.weight",),
    "lin":  ("ssm_out.weight",),
}
GGML_F32, GGML_BF16 = 0, 30
def bf16(payload):
    # round to nearest even, the conversion llama.cpp's writer applies
    out = bytearray()
    for (u,) in struct.iter_unpack("<I", payload):
        out += struct.pack("<H", ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF)
    return bytes(out)
HC_MIXERS = ZERO_NAMES["hc"] + ("nextn.hc_head_down", "nextn.hc_head_up")
def add(ts, name, dims, payload=None):
    n = 1
    for d in dims: n *= d
    if payload is None:
        payload = data(n)
        for z in ZERO:
            if any(k in name for k in ZERO_NAMES[z]):
                payload = struct.pack(f"<{n}f", *([0.] * n))
    if os.environ.get("QWEN4EXP_TEST_Q2_EXPERTS") == "1" and name.endswith("_exps.weight"):
        if dims[0] % 256:
            sys.exit("Q2_K expert rows require multiples of 256 columns")
        ts.append((name, dims, q2_k_row(struct.unpack(f"<{n}f", payload)), T_Q2_K))
    elif (HC_BF16 and any(k in name for k in HC_MIXERS)) or (
            PLE_BF16 and name.endswith((".ple_key.weight", ".ple_value.weight"))):
        ts.append((name, dims, bf16(payload), GGML_BF16))
    else:
        ts.append((name, dims, payload, GGML_F32))


HCD = HC * E
t = []
if CONTROL_TAGS:
    # Each input token has one distinct nonzero embedding coordinate. Only
    # its successor reads that coordinate in the otherwise zero output head.
    chain = [VOCAB.index("<think>"), ord("R") + 3, VOCAB.index("</think>"), ord("A") + 3, 2]
    embd = [0.] * (E * len(VOCAB))
    output = [0.] * len(embd)
    for i, (token, successor) in enumerate(zip(chain, chain[1:])):
        embd[E * token + i] = 1.
        output[E * successor + i] = 1.
    add(t, "token_embd.weight", [E, len(VOCAB)], vals(embd))
    add(t, "output.weight", [E, len(VOCAB)], vals(output))
else:
    add(t, "token_embd.weight", [E, len(VOCAB)])
    add(t, "output.weight", [E, len(VOCAB)])
# the head mixer replaces output_norm; gammas are stored (1 + w) folded
add(t, "output_hc_norm.weight", [HCD], ones(HCD))
add(t, "output_hc_down.weight", [HCD, HC_LR])
add(t, "output_hc_up.weight", [HC_LR, HCD])
add(t, "per_layer_token_embd.weight", [PLE_DIM, PLE_ROWS])
def block(i):
    for part in ("attn", "ffn"):
        add(t, f"blk.{i}.hc_{part}_norm.weight", [HCD], ones(HCD))
        add(t, f"blk.{i}.hc_{part}_down.weight", [HCD, HC_LR])
        add(t, f"blk.{i}.hc_{part}_up.weight", [HC_LR, HCD])
        add(t, f"blk.{i}.hc_{part}_inject.weight", [HCD, HC])
    if (i + 1) % 4 and i < LAYERS:
        keydim, valuedim = STATE * GROUPS, STATE * VHEADS
        add(t, f"blk.{i}.attn_qkv.weight", [E, keydim * 2 + valuedim])
        add(t, f"blk.{i}.attn_gate.weight", [E, valuedim])
        add(t, f"blk.{i}.ssm_conv1d.weight", [CONV, keydim * 2 + valuedim])
        add(t, f"blk.{i}.ssm_dt.bias", [VHEADS], vals([0.] * VHEADS))
        add(t, f"blk.{i}.ssm_a", [VHEADS], vals([-1.] * VHEADS))
        add(t, f"blk.{i}.ssm_beta.weight", [E, VHEADS])
        add(t, f"blk.{i}.ssm_alpha.weight", [E, VHEADS])
        add(t, f"blk.{i}.ssm_norm.weight", [STATE], ones(STATE))
        add(t, f"blk.{i}.ssm_out.weight", [valuedim, E])
    else:
        kvdim = HD * KV
        add(t, f"blk.{i}.attn_q.weight", [E, HD * HEADS * 2])
        add(t, f"blk.{i}.attn_k.weight", [E, kvdim])
        add(t, f"blk.{i}.attn_v.weight", [E, kvdim])
        add(t, f"blk.{i}.attn_output.weight", [HD * HEADS, E])
        add(t, f"blk.{i}.attn_q_norm.weight", [HD], ones(HD))
        add(t, f"blk.{i}.attn_k_norm.weight", [HD], ones(HD))
        add(t, f"blk.{i}.indexer.q_proj.weight", [E, IDX_HEADS * IDX_DIM])
        add(t, f"blk.{i}.indexer.k_proj.weight", [E, IDX_DIM])
        add(t, f"blk.{i}.indexer.q_norm.weight", [IDX_DIM], ones(IDX_DIM))
        add(t, f"blk.{i}.indexer.k_norm.weight", [IDX_DIM], ones(IDX_DIM))
    if i == PLE_LAYER:
        add(t, f"blk.{i}.ple_key.weight", [PLE_HEADS * PLE_DIM, HCD])
        add(t, f"blk.{i}.ple_value.weight", [PLE_HEADS * PLE_DIM, E])
        add(t, f"blk.{i}.ple_norm_key.weight", [HCD], ones(HCD))
        add(t, f"blk.{i}.ple_norm_query.weight", [HCD], ones(HCD))
        add(t, f"blk.{i}.ple_norm_conv.weight", [HCD], ones(HCD))
        add(t, f"blk.{i}.ple_conv1d.weight", [PLE_K, HCD])
    add(t, f"blk.{i}.ffn_gate_inp.weight", [E, N_EXP])
    add(t, f"blk.{i}.ffn_gate_exps.weight", [E, FF_EXP, N_EXP])
    add(t, f"blk.{i}.ffn_up_exps.weight", [E, FF_EXP, N_EXP])
    add(t, f"blk.{i}.ffn_down_exps.weight", [FF_EXP, E, N_EXP])
    add(t, f"blk.{i}.ffn_gate_inp_shexp.weight", [E])
    add(t, f"blk.{i}.ffn_gate_shexp.weight", [E, FF_SHEXP])
    add(t, f"blk.{i}.ffn_up_shexp.weight", [E, FF_SHEXP])
    add(t, f"blk.{i}.ffn_down_shexp.weight", [FF_SHEXP, E])

for i in range(LAYERS):
    block(i)
if MTP:
    i = LAYERS
    block(i)
    add(t, f"blk.{i}.nextn.eh_proj.weight", [2 * E, E])
    add(t, f"blk.{i}.nextn.enorm.weight", [E], ones(E))
    add(t, f"blk.{i}.nextn.hnorm.weight", [HCD], ones(HCD))
    add(t, f"blk.{i}.nextn.hc_head_norm.weight", [HCD], ones(HCD))
    add(t, f"blk.{i}.nextn.hc_head_down.weight", [HCD, HC_LR])
    add(t, f"blk.{i}.nextn.hc_head_up.weight", [HC_LR, HCD])

A = "qwen4exp"
FUSED = os.environ.get("QWEN4EXP_TEST_FUSED") == "1"
if FUSED:
    weights = {tensor[0]: tensor for tensor in t}
    for i in range(LAYERS + int(MTP)):
        for left, right, fused in (
            ("hc_attn_down", "hc_attn_inject", "hc_attn_down_inject"),
            ("hc_ffn_down", "hc_ffn_inject", "hc_ffn_down_inject"),
            ("attn_qkv", "attn_gate", "attn_qkv_gate"),
            ("ssm_beta", "ssm_alpha", "ssm_beta_alpha"),
        ):
            prefix = f"blk.{i}."
            if prefix + left + ".weight" not in weights:
                continue
            a = weights.pop(prefix + left + ".weight")
            b = weights.pop(prefix + right + ".weight")
            assert a[1][0] == b[1][0] and a[3] == b[3]
            name = prefix + fused + ".weight"
            weights[name] = (name, [a[1][0], a[1][1] + b[1][1]], a[2] + b[2], a[3])
    table = weights.pop("per_layer_token_embd.weight")
    t = [*weights.values(), table]
if os.environ.get("QWEN4EXP_TEST_PLE_SCALE") == "1":
    i = next(i for i, tensor in enumerate(t) if tensor[0] == "per_layer_token_embd.weight")
    name, dims, payload, ty = t[i]
    half = vals([x[0] * 0.5 for x in struct.iter_unpack("<f", payload)])
    t[i] = (name, dims, half, ty)
    add(t, "per_layer_token_embd.scale", [1], vals([2.0]))

recurrent = [(i + 1) % 4 != 0 and i < LAYERS for i in range(LAYERS + int(MTP))]
kvs = [
    ks("general.architecture", A), ku(f"{A}.block_count", LAYERS + (1 if MTP else 0)),
    # QWEN4EXP_TEST_CTX: a trained context past the indexer's top_k, for the
    # context cap a load holds a default context to (R6.68.55)
    ku(f"{A}.context_length", int(os.environ.get("QWEN4EXP_TEST_CTX", "256"))),
    ku(f"{A}.embedding_length", E),
    ku(f"{A}.attention.head_count", HEADS), ku(f"{A}.attention.head_count_kv", KV),
    ku(f"{A}.attention.key_length", HD), ku(f"{A}.attention.value_length", HD),
    ku(f"{A}.rope.dimension_count", 64 if HD >= 64 else HD), # [t, h, w, extra] must give every rotary pair a live section: llama.cpp's
    # interleaved M-RoPE sends pair p to section p % 3 and a pair whose section
    # is empty falls to the 4th position, which is 0 for text (unrotated).
    # [2, 2, 0, 0] left pair 2 unrotated there; the release file's
    # [11, 11, 10, 0] has no such pair.
    kau(f"{A}.rope.dimension_sections", [11, 11, 10, 0] if HD >= 64 else [HD // 4, HD // 8, HD // 2 - HD // 4 - HD // 8, 0]),
    kf(f"{A}.rope.freq_base", float(os.environ.get("QWEN4EXP_TEST_FREQ_BASE", "10000"))), kf(f"{A}.attention.layer_norm_rms_epsilon", 1e-6),
    ku(f"{A}.expert_count", N_EXP), ku(f"{A}.expert_used_count", N_USED),
    ku(f"{A}.expert_feed_forward_length", FF_EXP),
    ku(f"{A}.expert_shared_feed_forward_length", FF_SHEXP),
    ku(f"{A}.ssm.conv_kernel", CONV), ku(f"{A}.ssm.state_size", STATE),
    ku(f"{A}.ssm.group_count", GROUPS), ku(f"{A}.ssm.time_step_rank", VHEADS),
    # the DeltaNet value width (v_heads * head_v_dim), equal to E only at the default
    ku(f"{A}.ssm.inner_size", STATE * VHEADS), ku(f"{A}.full_attention_interval", 4),
    ku(f"{A}.hyper_connection.count", HC), ku(f"{A}.hyper_connection.low_rank", HC_LR),
    ku(f"{A}.attention.indexer.head_count", IDX_HEADS),
    ku(f"{A}.attention.indexer.key_length", IDX_DIM),
    ku(f"{A}.attention.indexer.top_k", IDX_TOPK),
    kau(f"{A}.attention.compress_ratios", [4 if FUSED and not r else 0 for r in recurrent]),
] + ([ku(f"{A}.nextn_predict_layers", 1)] if MTP else []) + [
    kau(f"{A}.ple.layers", [PLE_LAYER]), ku(f"{A}.ple.ngram_size", PLE_NGRAM),
    ku(f"{A}.ple.heads_per_ngram", PLE_PER), ku(f"{A}.ple.conv_kernel", PLE_K),
    ku(f"{A}.ple.eos_token_id", 2), ku(f"{A}.embedding_length_per_layer_input", PLE_DIM),
    kau64(f"{A}.ple.layer_multipliers", PLE_MULT),
    kau64(f"{A}.ple.head_offsets", PLE_OFF), kau64(f"{A}.ple.head_vocab_sizes", PLE_VOCAB),
    ks("tokenizer.ggml.model", "llama"),
    kas("tokenizer.ggml.tokens", VOCAB), kaf("tokenizer.ggml.scores", [0.] * len(VOCAB)),
    kai("tokenizer.ggml.token_type", TTYPE), ku("tokenizer.ggml.bos_token_id", 1),
    ku("tokenizer.ggml.eos_token_id", 2), kb("tokenizer.ggml.add_bos_token", True),
]
if FUSED:
    kvs.extend([kab(f"{A}.attention.recurrent_layers", recurrent), ks("tokenizer.ggml.pre", "qwen4")])
if CONTROL_TAGS:
    kvs.append(ks("tokenizer.chat_template", "{# Qwen4 Jinja chat template for compatibility only #}"))
if os.environ.get("QWEN4EXP_TEST_METADATA_SPLIT") == "1":
    table = [tensor for tensor in t if tensor[0].startswith("per_layer_token_embd.")]
    trunk = [tensor for tensor in t if not tensor[0].startswith("per_layer_token_embd.")]
    for i, group in enumerate(([], trunk, table)):
        split = [ku("split.no", i), ku("split.count", 3), ku("split.tensors.count", len(t))]
        write_gguf(f"{OUT}-{i + 1:05d}-of-00003.gguf", group, (kvs if i == 0 else []) + split)
else:
    write_gguf(OUT, t, kvs)
