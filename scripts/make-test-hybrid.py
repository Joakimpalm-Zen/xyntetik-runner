#!/usr/bin/env python3
"""Generate tiny Mamba-2 hybrid GGUF fixtures for the SSM path.

The runner now RUNS `granitehybrid` (Granite-4 h-series) — its Mamba-2 decode
step, the granite muP scaling and the NoPE attention are implemented and gated
token-identically against llama.cpp b10353 on the real granite-4.0-h-small
(tracer 2). `nemotron_h_moe` (Nemotron-3.5 Lightning) shares the Mamba-2 tensor
set but adds a grouped scan this tracer has not certified, so it is still
RECOGNIZED and refused with a specific "forward not yet implemented" message.

This fixture is structurally faithful to a real granite-4.0-h GGUF (confirmed
off the file on the box): a sparse-MoE hybrid where a minority of layers are
GQA attention (attention.head_count_kv != 0) and the rest are Mamba-2 recurrent
mixers (head_count_kv == 0), every layer carrying a routed MoE FFN plus an
always-on shared expert. It is small but honors the load-bearing invariants:

  * ssm.inner_size == 2 * embedding_length  (the Mamba-2 expansion factor),
  * ssm_in.weight [E, 2*inner + 2*groups*state + heads]  the zxBCdt projection,
  * ssm_conv1d.{weight,bias} over conv_dim = inner + 2*groups*state,
  * ssm_a, ssm_d [1, heads]; ssm_dt.bias [heads]; ssm_norm.weight [inner] or [inner/groups, groups];
    ssm_out.weight [inner, E],
  * the four granite scalars (embedding/attention/residual/logit),
  * rope.scaling.finetuned = false, so the attention layers are NoPE.

Both architectures load and decode. The `.missing-ssm_d` variant drops one SSM
tensor so admission must FAIL CLOSED naming it (the hostile-GGUF discipline).

`--dense` builds the granite-4.0-h-micro shape instead: expert_count 0, no
router or expert tensors, and a plain gated MLP (ffn_gate/up/down) on EVERY
layer, recurrent and attention alike. The dense variant is what caught the
loader binding gate/up only inside the attention branch, so recurrent layers
decoded with NULL FFN weights (segfault on real h-micro).

`--rope` flips the Granite export's certified rope switch on. It exists to
exercise the rope-enabled hybrid admission path; the default remains the real
granite-4.0-h NoPE layout.

`--prune-fixture` gives `nemotron_h_moe` two MoE layers with selection biases
under both real on-disk spellings. It is the source fixture for the non-uniform
per-layer expert-count prune gate.

`--latent L` gives `nemotron_h_moe` the LatentMoE layout of Nemotron 3.5 Super
and Bolt: moe_latent_size L, ffn_latent_down [E, L] and ffn_latent_up [L, E] on
each MoE block, and routed experts at width L. It also writes
<out>.composed.gguf, the same model without the latent pair, whose experts are
the latent ones composed with it (up . down_proj, up_proj . down). The router,
the shared expert and every other tensor are the same bytes. By linearity the
two compute the same function, so their logits agree to f32 rounding, and a
latent pair applied in the wrong place or order shows as a disagreement.
HYBRID_TEST_LATENT_BREAK breaks the latent file for the loader's refusals:
`no-up` drops ffn_latent_up, `no-key` drops moe_latent_size, `wide` declares a
latent width past E, and `short-down` writes ffn_latent_down one row short.
`zero-experts` zeroes the routed experts, the control that shows they reach
the logits.

`--hetero` gives `nemotron_h_moe` the per-layer geometry of Nemotron 3.5 Bolt:
two MoE blocks with different expert counts (4 and 6) and widths (16 and 24),
expert_used_count and expert_feed_forward_length as per-layer arrays with 0 on
the blocks without experts. With `--latent L` the experts run at the latent
width, as Bolt's do. It also writes <out>.padded.gguf, the same model with every
block's experts zero-padded to the widest width and the two keys as scalars:
relu(0)^2 is 0 and a zero column of down adds nothing, so the two compute the
same function, and a layer run at the wrong width shows as a disagreement.
HYBRID_TEST_HETERO_BREAK breaks the hetero file for the loader's refusals:
`topk` gives the second block top-k 3, `nonzero` puts a top-k on a block with
no experts, `short-array` writes the arrays one entry short, and `width`
writes the wider block's experts at the narrower width. `zero-narrow` zeroes
the narrower block's experts, the control that shows that block reaches the
logits.

Usage:  make-test-hybrid.py <out-prefix> [--arch granitehybrid] [--dense] [--rope]
                                      [--prune-fixture] [--latent L] [--hetero]
Writes <out>.gguf (valid) and <out>.missing-ssm_d.gguf (drops one SSM tensor).
"""
import os
import random
import struct
import sys

from gguf_fixture import ku, kf, ks, kb, kas, kaf, kai, kau, pack, ones, write_gguf, q5_0_row

OUT = sys.argv[1] if len(sys.argv) > 1 else "test-hybrid"
# the first argument is the output path: an option there (`--help`) used to
# be taken as a file name prefix and wrote a set of "--help.*" files
if str(OUT).startswith("-"):
    sys.exit(f"usage: {sys.argv[0]} [OUTPUT]: writes test fixtures to OUTPUT (got {str(OUT)!r})")
ARCH = "granitehybrid"
if "--arch" in sys.argv:
    ARCH = sys.argv[sys.argv.index("--arch") + 1]
DENSE = "--dense" in sys.argv
ROPE = "--rope" in sys.argv
PRUNE_FIXTURE = "--prune-fixture" in sys.argv
if PRUNE_FIXTURE and ARCH != "nemotron_h_moe":
    sys.exit("--prune-fixture requires --arch nemotron_h_moe")
LATENT = int(sys.argv[sys.argv.index("--latent") + 1]) if "--latent" in sys.argv else 0
BREAK = os.environ.get("HYBRID_TEST_LATENT_BREAK", "")
if LATENT and (ARCH != "nemotron_h_moe" or PRUNE_FIXTURE or DENSE):
    sys.exit("--latent requires --arch nemotron_h_moe, without --prune-fixture or --dense")
HETERO = "--hetero" in sys.argv
HBREAK = os.environ.get("HYBRID_TEST_HETERO_BREAK", "")
if HETERO and (ARCH != "nemotron_h_moe" or PRUNE_FIXTURE or DENSE):
    sys.exit("--hetero requires --arch nemotron_h_moe, without --prune-fixture or --dense")

# HYBRID_TEST_Q4=1 makes the input widths multiples of 32 for Q4_0 expert banks.
# tiny geometry (structurally faithful to Mamba-2, not to any real size)
Q4 = os.environ.get("HYBRID_TEST_Q4") == "1"
# Block-256 formats require 256-wide expert rows.
WIDE = os.environ.get("HYBRID_TEST_WIDE") == "1"
E = 256 if WIDE else 64 if Q4 else 32      # embedding_length
HEADS, KV = 4, 2          # attention head counts (attention layers only)
HEAD_DIM = E // HEADS     # 8
N_SSM_HEADS = 4           # ssm.time_step_rank
SSM_INNER = 2 * E         # ssm.inner_size == 2*E (Mamba-2 expansion), = 64
SSM_STATE = 8             # ssm.state_size
SSM_GROUPS = 1            # ssm.group_count
# HYBRID_TEST_STATE=N / HYBRID_TEST_GROUPS=G: a scan state N wide and G
# groups of heads. A device scan keeps the state across 32-lane simdgroups,
# so its lane tails need N past 32 and 64 (R4.10's Metal gate takes 40 and
# 72), and the head-to-group map needs G > 1 (granite ships 1).
SSM_STATE = int(os.environ.get("HYBRID_TEST_STATE", SSM_STATE))
SSM_GROUPS = int(os.environ.get("HYBRID_TEST_GROUPS", SSM_GROUPS))
SSM_CONV = 4              # ssm.conv_kernel
SSM_HDIM = SSM_INNER // N_SSM_HEADS                  # 16 (mamba head dim)
CONV_DIM = SSM_INNER + 2 * SSM_GROUPS * SSM_STATE    # x, B, C convolved together
INPROJ = 2 * SSM_INNER + 2 * SSM_GROUPS * SSM_STATE + N_SSM_HEADS  # z, xBC, dt
# MoE
N_EXPERT, N_USED = 4, 2
# HYBRID_TEST_EXPERTS=N,K (nemotron_h_moe, one width): N experts, K a token (the real files route 6 of 128, 9 of
# 496 and 22 of 512); HYBRID_TEST_WSCALE=S writes expert_weights_scale S with expert_weights_norm true;
# HYBRID_TEST_SELB=last writes a selection bias (exp_probs_b) that puts the last expert in every token's choice
if os.environ.get("HYBRID_TEST_EXPERTS"):
    if ARCH != "nemotron_h_moe" or HETERO or PRUNE_FIXTURE or DENSE:
        sys.exit("HYBRID_TEST_EXPERTS requires --arch nemotron_h_moe, without --hetero, --prune-fixture or --dense")
    N_EXPERT, N_USED = (int(v) for v in os.environ["HYBRID_TEST_EXPERTS"].split(","))
WSCALE = float(os.environ.get("HYBRID_TEST_WSCALE", "0"))
SELB = os.environ.get("HYBRID_TEST_SELB", "")
FF_EXP = 256 if WIDE else 64 if Q4 else 16  # per-expert FFN width
FF_SHEXP = FF_EXP  # shared-expert FFN width
# Q5_0 for Nano, Q4_0 for Lightning and Super, IQ2_XXS for Bolt.
# IQ2_XXS draws decodable blocks using each source block's magnitude.
EXPERT_TYPE = os.environ.get("HYBRID_TEST_EXPERT_TYPE", "")
if EXPERT_TYPE and EXPERT_TYPE not in ("q4_0", "q5_0", "iq2_xxs"):
    sys.exit(f"HYBRID_TEST_EXPERT_TYPE={EXPERT_TYPE!r}: q4_0, q5_0 or iq2_xxs")
# layer types. granitehybrid: recurrent (head_count_kv==0) + attention layers,
# each ALSO carrying an MoE FFN. nemotron_h is three-way instead — each block is
# EXACTLY one of SSM / attention / MoE-MLP, typed off per-layer head_count_kv (0)
# and feed_forward_length (0), with the FFN on the MLP block only.
if ARCH == "nemotron_h_moe" and HETERO:
    # SSM, attention, MoE (4 experts, 16 wide), SSM, MoE (6 experts, 24 wide)
    LAYER_KV = [0, KV, 0, 0, 0]
    LAYER_NE = [0, 0, 4, 0, 6]
    LAYER_EFF = [0, 0, 256, 0, 512] if WIDE else [0, 0, 16, 0, 24]
    LAYER_FF = LAYER_EFF
elif ARCH == "nemotron_h_moe":
    LAYER_KV = [0, KV, 0, 0] if PRUNE_FIXTURE else [0, KV, 0]
    # SSM, attention, then one or two MoE-MLP blocks. The prune fixture needs
    # two MoE layers so its post-prune expert counts can deliberately disagree.
    LAYER_FF = [0, 0, FF_EXP, FF_EXP] if PRUNE_FIXTURE else [0, 0, FF_EXP]
    if os.environ.get("HYBRID_TEST_EXTRA_SSM") == "1" and not PRUNE_FIXTURE:
        # a second Mamba-2 block after the MoE (SSM, attention, MoE, SSM): adapters on every kind of block a LoRA
        # gradient gate counts, the first SSM's upstream of the MoE so its gradient crosses the experts
        LAYER_KV, LAYER_FF = [0, KV, 0, 0], [0, 0, FF_EXP, 0]
else:
    # HYBRID_TEST_EXTRA_SSM=1: a third block, a second Mamba-2 one after the attention (SSM, attention, SSM), so a
    # sparse file still has adapters on every kind of block a LoRA gradient gate counts (16 buffers)
    LAYER_KV = [0, KV, 0] if os.environ.get("HYBRID_TEST_EXTRA_SSM") == "1" else [0, KV]
    LAYER_FF = None
LAYERS = len(LAYER_KV)

VOCAB = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
TTYPE = [2, 3, 3] + [6] * 256


_seed = 0x5510
# HYBRID_TEST_AMP=A: weights drawn from +-A/2 instead of +-0.04. At the
# default a recurrent branch barely moves the logits (their range is about
# 0.07), so a gate comparing two backends there cannot see a broken scan;
# R4.10's Metal gate takes a wider draw.
AMP = float(os.environ.get("HYBRID_TEST_AMP", ".08"))
def rnd():
    global _seed
    _seed = (_seed * 1103515245 + 12345) & 0x7fffffff
    return (_seed / 0x7fffffff - .5) * AMP


def flist(n): return [rnd() for _ in range(n)]
def zeros(n): return pack([0.0] * n)
# ssm_a is stored as the (negative) decay coefficient A, used directly as
# exp(dt*A); make it plausibly negative so the recurrence is a decay.
def negs(n): return pack([-(0.5 + abs(rnd())) for _ in range(n)])


def meta():
    p = ARCH
    return [
        ks("general.architecture", ARCH),
        ku(f"{p}.block_count", LAYERS), ku(f"{p}.context_length", 256),
        ku(f"{p}.embedding_length", E),
        (kau(f"{p}.feed_forward_length",
             [max(LAYER_FF) if f else 0 for f in LAYER_FF] if HETERO and PADDED else LAYER_FF)
         if LAYER_FF else ku(f"{p}.feed_forward_length", FF_EXP)),
        ku(f"{p}.attention.head_count", HEADS),
        kau(f"{p}.attention.head_count_kv", LAYER_KV),
        kf(f"{p}.attention.layer_norm_rms_epsilon", 1e-5),
        ku(f"{p}.rope.dimension_count", HEAD_DIM),
        kf(f"{p}.rope.freq_base", 10000.0),
        # granite-4.0-h uses rope_finetuned as an on/off switch for rope; false
        # means the attention layers are NoPE (position comes from the mixers).
        kb(f"{p}.rope.scaling.finetuned", ROPE),
        # sparse-MoE FFN with an always-on shared expert (granite MoE shared);
        # the dense variant (h-micro shape) carries none of these keys
        *([] if DENSE or HETERO else [
            ku(f"{p}.expert_count", N_EXPERT),
            ku(f"{p}.expert_used_count", N_USED),
            ku(f"{p}.expert_feed_forward_length", FF_EXP),
            ku(f"{p}.expert_shared_feed_forward_length", FF_SHEXP)]),
        *(hetero_meta() if HETERO else []),
        *([kf(f"{p}.expert_weights_scale", WSCALE), kb(f"{p}.expert_weights_norm", True)] if WSCALE else []),
        # HYBRID_TEST_GATING=N writes expert_gating_func (1 softmax, 2 sigmoid,
        # llama.cpp's numbering); unset writes none, as the published
        # nemotron_h_moe GGUFs do
        *([ku(f"{p}.expert_gating_func", int(os.environ["HYBRID_TEST_GATING"]))]
          if os.environ.get("HYBRID_TEST_GATING") else []),
        # HYBRID_TEST_EXPERT_GROUPS=G,U writes expert_group_count G and
        # expert_group_used_count U (the router's grouping, which the loader
        # validates); unset writes neither
        *([ku(f"{p}.expert_group_count", int(os.environ["HYBRID_TEST_EXPERT_GROUPS"].split(",")[0])),
           ku(f"{p}.expert_group_used_count", int(os.environ["HYBRID_TEST_EXPERT_GROUPS"].split(",")[1]))]
          if os.environ.get("HYBRID_TEST_EXPERT_GROUPS") else []),
        # Mamba-2 SSM block
        *([ku(f"{p}.moe_latent_size", E + 1 if BREAK == "wide" else LATENT)]
          if LATENT and not COMPOSED and BREAK != "no-key" else []),
        ku(f"{p}.ssm.conv_kernel", SSM_CONV),
        ku(f"{p}.ssm.inner_size", SSM_INNER),
        ku(f"{p}.ssm.state_size", SSM_STATE),
        ku(f"{p}.ssm.group_count", SSM_GROUPS),
        ku(f"{p}.ssm.time_step_rank", N_SSM_HEADS),
        # granite scaling multipliers (load-bearing; forward is wrong without them)
        kf(f"{p}.embedding_scale", 12.0), kf(f"{p}.logit_scale", 16.0),
        kf(f"{p}.residual_scale", 0.22), kf(f"{p}.attention.scale", 0.0078125),
        ks("tokenizer.ggml.model", "llama"), kas("tokenizer.ggml.tokens", VOCAB),
        kaf("tokenizer.ggml.scores", [0.0] * len(VOCAB)),
        kai("tokenizer.ggml.token_type", TTYPE), ku("tokenizer.ggml.bos_token_id", 1),
        ku("tokenizer.ggml.eos_token_id", 2), kb("tokenizer.ggml.add_bos_token", True),
    ]


def dense_ffn(i):
    # granite-4.0-h-micro shape: plain gated MLP, no router, no experts
    return [
        (f"blk.{i}.ffn_norm.weight", [E], ones(E)),
        (f"blk.{i}.ffn_gate.weight", [E, FF_EXP], pack(flist(E * FF_EXP))),
        (f"blk.{i}.ffn_up.weight", [E, FF_EXP], pack(flist(E * FF_EXP))),
        (f"blk.{i}.ffn_down.weight", [FF_EXP, E], pack(flist(FF_EXP * E))),
    ]


# --latent: each MoE block's latent tensors, drawn once and kept, so the
# composed file is built from the same draws
_latent = {}


def matmul(a, b, n, k, m):
    """a [n][k] times b [k][m], row-major flat lists."""
    return [sum(a[r * k + j] * b[j * m + c] for j in range(k))
            for r in range(n) for c in range(m)]


def latent_moe(i):
    L = LATENT
    if i not in _latent:
        _latent[i] = {
            "gate_inp": flist(E * N_EXPERT),
            "down_proj": flist(L * E),       # rows k of length E: lat = D x
            "up_proj": flist(E * L),         # rows i of length L: out = U s
            "up": [flist(FF_EXP * L) for _ in range(N_EXPERT)],    # rows j, length L
            "down": [flist(L * FF_EXP) for _ in range(N_EXPERT)],  # rows k, length FF
            "up_shexp": flist(E * FF_SHEXP), "down_shexp": flist(FF_SHEXP * E),
        }
    t = _latent[i]
    if COMPOSED:
        # up_e . D: [FF, L] x [L, E]; U . down_e: [E, L] x [L, FF]
        up = sum((matmul(t["up"][e], t["down_proj"], FF_EXP, L, E)
                  for e in range(N_EXPERT)), [])
        down = sum((matmul(t["up_proj"], t["down"][e], E, L, FF_EXP)
                    for e in range(N_EXPERT)), [])
        ed, extra = E, []
    else:
        up, down = sum(t["up"], []), sum(t["down"], [])
        if BREAK == "zero-experts":
            up, down = [0.0] * len(up), [0.0] * len(down)
        ed = L
        short = 1 if BREAK == "short-down" else 0
        extra = [(f"blk.{i}.ffn_latent_down.weight", [E, L - short],
                  pack(t["down_proj"][:(L - short) * E]))]
        if BREAK != "no-up":
            extra.append((f"blk.{i}.ffn_latent_up.weight", [L, E], pack(t["up_proj"])))
    return [
        (f"blk.{i}.ffn_norm.weight", [E], ones(E)),
        (f"blk.{i}.ffn_gate_inp.weight", [E, N_EXPERT], pack(t["gate_inp"])),
        (f"blk.{i}.ffn_up_exps.weight", [ed, FF_EXP, N_EXPERT], pack(up)),
        (f"blk.{i}.ffn_down_exps.weight", [FF_EXP, ed, N_EXPERT], pack(down)),
        (f"blk.{i}.ffn_up_shexp.weight", [E, FF_SHEXP], pack(t["up_shexp"])),
        (f"blk.{i}.ffn_down_shexp.weight", [FF_SHEXP, E], pack(t["down_shexp"])),
    ] + extra


def hetero_meta():
    p = ARCH
    if PADDED:
        return [ku(f"{p}.expert_count", max(LAYER_NE)), ku(f"{p}.expert_used_count", N_USED),
                ku(f"{p}.expert_feed_forward_length", max(LAYER_EFF)),
                ku(f"{p}.expert_shared_feed_forward_length", FF_SHEXP)]
    used = [N_USED if ff else 0 for ff in LAYER_EFF]
    if HBREAK == "topk":
        used[4] = N_USED + 1
    if HBREAK == "nonzero":
        used[0] = 1
    eff = list(LAYER_EFF)
    if HBREAK == "short-array":
        used, eff = used[:-1], eff[:-1]
    return [ku(f"{p}.expert_count", max(LAYER_NE)), kau(f"{p}.expert_used_count", used),
            kau(f"{p}.expert_feed_forward_length", eff),
            ku(f"{p}.expert_shared_feed_forward_length", FF_SHEXP)]


def hetero_moe(i):
    """One --hetero MoE block: its own expert count and width, drawn in the
    same order for the file and its padded twin; the twin's experts are
    zero-padded to the widest width after the draw."""
    L = LATENT or E                      # the width the experts read and write
    ne, ff = LAYER_NE[i], LAYER_EFF[i]
    fw = max(LAYER_EFF) if PADDED else ff
    gate_inp = flist(E * ne)
    down_proj, up_proj = (flist(L * E), flist(E * L)) if LATENT else (None, None)
    up = [flist(ff * L) for _ in range(ne)]          # rows j of length L
    down = [flist(L * ff) for _ in range(ne)]        # rows k of length ff
    up_shexp, down_shexp = flist(E * FF_SHEXP), flist(FF_SHEXP * E)
    if HBREAK == "zero-narrow" and ff < max(LAYER_EFF):
        up = [[0.0] * len(u) for u in up]
        down = [[0.0] * len(d) for d in down]
    if HBREAK == "width" and ff == max(LAYER_EFF):
        fw = min(f for f in LAYER_EFF if f)          # the wider block, written narrow
        up = [u[:fw * L] for u in up]
        down = [sum((d[k * ff:k * ff + fw] for k in range(L)), []) for d in down]
        ff = fw
    if fw > ff:
        up = [u + [0.0] * ((fw - ff) * L) for u in up]
        down = [sum((d[k * ff:(k + 1) * ff] + [0.0] * (fw - ff) for k in range(L)), [])
                for d in down]
    extra = []
    if LATENT:
        extra = [(f"blk.{i}.ffn_latent_down.weight", [E, L], pack(down_proj)),
                 (f"blk.{i}.ffn_latent_up.weight", [L, E], pack(up_proj))]
    return [
        (f"blk.{i}.ffn_norm.weight", [E], ones(E)),
        (f"blk.{i}.ffn_gate_inp.weight", [E, ne], pack(gate_inp)),
        (f"blk.{i}.ffn_up_exps.weight", [L, fw, ne], pack(sum(up, []))),
        (f"blk.{i}.ffn_down_exps.weight", [fw, L, ne], pack(sum(down, []))),
        (f"blk.{i}.ffn_up_shexp.weight", [E, FF_SHEXP], pack(up_shexp)),
        (f"blk.{i}.ffn_down_shexp.weight", [FF_SHEXP, E], pack(down_shexp)),
    ] + extra


def moe(i):
    if DENSE:
        return dense_ffn(i)
    if HETERO:
        return hetero_moe(i)
    if LATENT:
        return latent_moe(i)
    # routed experts (fused 3D: {E, FF_EXP, N_EXPERT} etc.) + shared expert
    tensors = [
        (f"blk.{i}.ffn_norm.weight", [E], ones(E)),
        (f"blk.{i}.ffn_gate_inp.weight", [E, N_EXPERT],
         zeros(E * N_EXPERT) if PRUNE_FIXTURE else pack(flist(E * N_EXPERT))),
        (f"blk.{i}.ffn_gate_exps.weight", [E, FF_EXP, N_EXPERT], pack(flist(E * FF_EXP * N_EXPERT))),
        (f"blk.{i}.ffn_up_exps.weight", [E, FF_EXP, N_EXPERT], pack(flist(E * FF_EXP * N_EXPERT))),
        (f"blk.{i}.ffn_down_exps.weight", [FF_EXP, E, N_EXPERT], pack(flist(FF_EXP * E * N_EXPERT))),
        (f"blk.{i}.ffn_gate_shexp.weight", [E, FF_SHEXP], pack(flist(E * FF_SHEXP))),
        (f"blk.{i}.ffn_up_shexp.weight", [E, FF_SHEXP], pack(flist(E * FF_SHEXP))),
        (f"blk.{i}.ffn_down_shexp.weight", [FF_SHEXP, E], pack(flist(FF_SHEXP * E))),
    ]
    if os.environ.get("HYBRID_TEST_ZERO_LAST") == "1":
        # the control twin: the last expert's up and down zeroed after the draws (every other byte the same), so a
        # router that picks it moves the output and one that never reaches it does not
        n_up, n_down = E * FF_EXP, FF_EXP * E
        for k, n_e in ((3, n_up), (4, n_down)):
            name, shape, data = tensors[k]
            vals = list(struct.unpack(f"<{len(data) // 4}f", data))
            vals[(N_EXPERT - 1) * n_e:] = [0.0] * n_e
            tensors[k] = (name, shape, pack(vals))
    if SELB == "last":
        # the last expert's score lifted past every sigmoid probability: it is in every token's choice (the
        # router's highest index, where an array or a count stopping one short drops it)
        tensors.append((f"blk.{i}.exp_probs_b.bias", [N_EXPERT],
                        pack([2.0 if j + 1 == N_EXPERT else ((j * 31) % 17 - 8) * 0.03125 for j in range(N_EXPERT)])))
    if PRUNE_FIXTURE:
        # Zero router: this bias alone selects original experts 2 and 3 for
        # every token. Layer 2 uses the generic `.weight` spelling and layer 3
        # the spelling shipped by nemotron_h_moe. The prune plan keeps {2,3}
        # versus {1,2,3}; slicing/remapping either bias incorrectly changes the
        # exact output, rather than merely changing an inert descriptor.
        suffix = "weight" if i == 2 else "bias"
        tensors.append((f"blk.{i}.exp_probs_b.{suffix}", [N_EXPERT],
                        pack([0.0, 500.0, 1000.0, 900.0])))
    return tensors


def ssm_layer(i, drop=None):
    t = [
        (f"blk.{i}.attn_norm.weight", [E], ones(E)),
        (f"blk.{i}.ssm_in.weight", [E, INPROJ], pack(flist(E * INPROJ))),
        (f"blk.{i}.ssm_conv1d.weight", [SSM_CONV, CONV_DIM], pack(flist(SSM_CONV * CONV_DIM))),
        (f"blk.{i}.ssm_conv1d.bias", [CONV_DIM], pack(flist(CONV_DIM))),
        (f"blk.{i}.ssm_a", [1, N_SSM_HEADS], negs(N_SSM_HEADS)),
        (f"blk.{i}.ssm_d", [1, N_SSM_HEADS], pack(flist(N_SSM_HEADS))),
        (f"blk.{i}.ssm_dt.bias", [N_SSM_HEADS], pack(flist(N_SSM_HEADS))),
        # nemotron_h_moe's is [inner/groups, groups] (make-test-nemotron's layout), granite's [inner]; both
        # flatten to the same inner floats
        (f"blk.{i}.ssm_norm.weight",
         [SSM_INNER // SSM_GROUPS, SSM_GROUPS] if ARCH == "nemotron_h_moe" else [SSM_INNER], ones(SSM_INNER)),
        (f"blk.{i}.ssm_out.weight", [SSM_INNER, E], pack(flist(SSM_INNER * E))),
    ] + (moe(i) if LAYER_FF is None else [])
    if drop:
        t = [x for x in t if not x[0].endswith("." + drop)]
    return t


def attn_layer(i):
    kv_dim = HEAD_DIM * KV
    return [
        (f"blk.{i}.attn_norm.weight", [E], ones(E)),
        (f"blk.{i}.attn_q.weight", [E, HEAD_DIM * HEADS], pack(flist(E * HEAD_DIM * HEADS))),
        (f"blk.{i}.attn_k.weight", [E, kv_dim], pack(flist(E * kv_dim))),
        (f"blk.{i}.attn_v.weight", [E, kv_dim], pack(flist(E * kv_dim))),
        (f"blk.{i}.attn_output.weight", [HEAD_DIM * HEADS, E], pack(flist(HEAD_DIM * HEADS * E))),
    ] + (moe(i) if LAYER_FF is None else [])


def mlp_moe_layer(i):
    # nemotron MoE-MLP block: no mixer, just the pre-norm and the MoE FFN.
    return [(f"blk.{i}.attn_norm.weight", [E], ones(E))] + moe(i)


def build(drop=None):
    ts = [
        ("token_embd.weight", [E, len(VOCAB)], pack(flist(E * len(VOCAB)))),
        ("output_norm.weight", [E], ones(E)),
    ]
    for i, kv in enumerate(LAYER_KV):
        if LAYER_FF is None:
            # granitehybrid: recurrent + attention layers, each with an MoE FFN
            ts += ssm_layer(i, drop) if kv == 0 else attn_layer(i)
        elif kv > 0:
            ts += attn_layer(i)
        elif LAYER_FF[i] > 0:
            ts += mlp_moe_layer(i)      # nemotron three-way: FFN on MLP block only
        else:
            ts += ssm_layer(i, drop)
    return ts


COMPOSED = False
PADDED = False
def _q4_0_row(vals):
    """One row of floats -> ggml Q4_0 blocks (f16 d, 16 nibble bytes per 32; a value is (q - 8) * d)."""
    out = bytearray()
    for b in range(0, len(vals), 32):
        blk = vals[b:b + 32]
        m = max(blk, key=abs)
        d = struct.unpack("<e", struct.pack("<e", m / -8.0))[0]
        inv = 1.0 / d if d else 0.0
        q = [max(0, min(15, int(v * inv + 8.5))) for v in blk]
        out += struct.pack("<e", d) + bytes(q[j] | (q[j + 16] << 4) for j in range(16))
    return bytes(out)


def _typed(tensors):
    """The experts (routed and shared) in EXPERT_TYPE; every other tensor as it is."""
    if not EXPERT_TYPE:
        return tensors
    blk, tid = {"q4_0": (32, 2), "q5_0": (32, 6), "iq2_xxs": (256, 16)}[EXPERT_TYPE]
    out = []
    for name, dims, payload, *rest in tensors:
        if rest or not (name.endswith("_exps.weight") or name.endswith("_shexp.weight")):
            out.append((name, dims, payload, *rest))
            continue
        n = dims[0]
        if n % blk:
            sys.exit(f"{name}: rows of {n} are not whole {EXPERT_TYPE} blocks (HYBRID_TEST_WIDE=1)")
        vals = struct.unpack(f"<{len(payload) // 4}f", payload)
        rows = [vals[r:r + n] for r in range(0, len(vals), n)]
        if EXPERT_TYPE == "q4_0":
            data = b"".join(_q4_0_row(r) for r in rows)
        elif EXPERT_TYPE == "q5_0":
            data = b"".join(q5_0_row(r) for r in rows)
        else:
            rng = random.Random(name)
            data = b"".join(struct.pack("<e", max(abs(v) for v in r[b:b + 256]) / 128) + rng.randbytes(64)
                            for r in rows for b in range(0, n, 256))
        out.append((name, dims, data, tid))
    return out


write_gguf(f"{OUT}.gguf", _typed(build()), meta())
write_gguf(f"{OUT}.missing-ssm_d.gguf", build(drop="ssm_d"), meta())
if HETERO:
    # the same draws in the same order, padded to the widest width
    _seed = 0x5510
    PADDED = True
    write_gguf(f"{OUT}.padded.gguf", _typed(build()), meta())
elif LATENT:
    # the same draws in the same order: rebuild after resetting the stream
    _seed, _latent = 0x5510, {}
    COMPOSED = True
    write_gguf(f"{OUT}.composed.gguf", _typed(build()), meta())
