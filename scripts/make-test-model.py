#!/usr/bin/env python3
"""Generate a tiny random llama-architecture GGUF for CI smoke tests.

The model is ~1 MB of random weights with a byte-fallback SPM vocabulary:
output is gibberish, but loading, tokenization, the forward pass, sampling,
and JSON-constrained decoding all execute the same code paths as a real model.
"""
import random
import struct
import sys

from gguf_fixture import (
    s, ku, ki, kf, ks, kb, kas, kaf, kai, kau, kab, ones, write_atomic,
    T_Q4_1, T_Q5_0, T_Q2_0, T_Q2_K, T_IQ1_S, T_IQ4_XS, T_IQ1_M,
    q4_1_row, q5_0_row, q2_k_row, iq4_xs_row, iq1_s_row, iq1_m_row,
)

OUT = "test.gguf"
SUPPRESS_ALL_BUT_EOS = False
ZERO_FIRST_DIM = False
WRAP_FIRST_OFFSET = False
ARCH = "llama"
ALPHA_ORDER = False
MOVE_LAST = []      # --move-last NAME: that tensor stored after every other
EXTRA_TAIL = []     # --extra-tail NAME: a 4-float tensor no loader reads, stored last
DROP_V = set()      # --drop-v: layers whose attn_v.weight is omitted (V = raw K)  # --alpha-order: tensors stored in name order, not block order
AGENT_PROFILE = False
AGENT_FEATURES = ["dense", "json_schema"]
AGENT_DIGEST = "a" * 64   # --agent-digest writes another, for the loader's refusal
MTP_LAYERS = 0   # extra trailing blocks declared as NextN/MTP predictor heads
# Extra USER_DEFINED tokens appended to the vocabulary, in two length classes.
# The tokenizer sorts its special list by length; two large equal-length runs
# in ascending order are the worst case for any quadratic sort, and n_special
# is the FILE's choice, so this is the shape a hostile GGUF takes to make a
# load cost minutes of CPU. Not a model feature -- a load-cost fixture.
SPECIALS = 0
CONTROL = []  # --control: named control tokens appended to the vocabulary
EOS_TOKEN = None  # --eos-token: set tokenizer.ggml.eos_token_id to this vocab piece
CHAT_TEMPLATE = None  # --chat-template-file: tokenizer.chat_template text
# Gemma-4 E-series: per-layer embeddings plus a tail of layers that own no KV
# cache. Both mechanisms are structural, so a tiny random model exercises the
# load-time geometry, the aliased cache reads and the extra forward stage
# without needing the 5 GB real file.
APERTUS = None
ATTN_NOPE_STEP = 0
ATTN_TEMP_SCALE = 0.0
# Llama-4's own floor_scale. At 8192 the temperature is exactly 1.0 for every
# position below 8191, which is correct and makes the knob untestable on a
# short prompt -- so it is overridable, and a small value gives a fixture where
# the temperature is actually live at position 0.
ATTN_TEMP_FLOOR = 8192
SWA_WINDOW = 0
SWA_WINDOW_ONLY = 0  # --swa-window: a window with no pattern key (phi3 exports)
LONGROPE_ORIG = 256  # --longrope-orig: phi3's original context, past which the long factors apply
POST_NORMS = False
SWA_PATTERN = 0
ESERIES_SHARED_KV = 0
ESERIES_PLE = 0
# --drop-kv: omit attn_k.weight, attn_v.weight and attn_k_norm.weight from
# some layers. "shared" is the shape every current Gemma-4 E-series export
# takes -- a shared-KV layer computes no K/V at all, so the conversion leaves
# the three tensors out (E4B: 666 tensors where the BF16 export has 720). A
# comma-separated list of layer indices is the HOSTILE form: a layer that
# OWNS a cache, missing the projections it is required to compute.
DROP_KV = None
FFN_WIDTHS = None  # per-layer FFN widths -> ARRAY-typed feed_forward_length
G4HETERO = False   # gemma4 heterogeneous attention geometry (26B/12B shape)
ACT_OVERFLOW = 0   # scale on ffn_gate weights, to drive the activation extreme
UP_SCALE = 1.0     # scale on ffn_up weights (--act-fp16-overflow)
MUSE = False       # muse-glimmer: gated attention + QK/sandwich norms + NoPE
MUSE_GATE_FLAT = False  # zero the attn_gate weights (sigmoid -> flat 0.5)
DECLARE_REMOVED = []    # --declare-removed: (part, block) pairs, see below
MUSE_ALL_SWA = False    # pattern array all-sliding (every layer ropes)
MUSE_SWA_BASE = None    # --muse-swa-base F: declared rope.freq_base_swa ("main": the main base, as Meta's 1.5 file)
MUSE_VOCAB_SIZE = None  # --muse-vocab-size N: declared {arch}.vocab_size ("actual": the vocabulary's own size)
KVIST_SHAPE = False     # --kvist-shape: with --muse-glimmer, Xyntetik-Kvist-14B's proportions (see the option)
K2H_GROUPS = 0          # k2-horizon: the hidden-state norm groups (0: not k2h)
K2H_DECLARE = None      # the group count the file declares (default K2H_GROUPS)
SPARK = False           # spark2_5: fused attn_qkv, per-head gate, SWA pattern,
                        # per-type rope widths, exact-GELU FFN
SPARK_TIED = False      # reuse token embeddings for the output, as in the publisher files
SPARK_GATE_FLAT = False # zero the per-head gate weights (sigmoid -> 0.5)
SPARK_ALL_SWA = False   # pattern array all-sliding
GRANITE = False    # granite: four muP scalars, tied embeddings
GRANITE_RESID = 0.5  # residual_scale for the fixture (CLI-overridable)
QUANT = None       # --quant q8_0/bf16/f16: store the 2-D matmul weights converted
YARN_FACTOR = None # optional native YaRN metadata for CLI/rope tests
YARN_ORIG_CTX = 0
YARN_BETAS = None  # (fast, slow) declared as rope.scaling.yarn_beta_fast/_slow
YARN_ATTN = None   # declared rope.scaling.yarn_attn_factor
ROPE_LOCAL_BASE = None  # --rope-local-base: declared rope.local.freq_base
ROPE_SWA_BASE = None    # --rope-swa-base: declared rope.freq_base_swa
QK_NORM = False    # --qk-norm: per-head attn_q_norm/attn_k_norm (qwen3-style)
# --noisy-norms: the output, attention and FFN norm weights drawn around 1
# (1 +- 0.5) instead of all ones. With ones, a kernel that ignores the norm
# weight gives the same logits (R3.25's Metal audit, 2026-10-31).
NOISY_NORMS = False
PHI3_MINI = False  # --phi3-mini: equal Q and KV head counts, 96-wide heads, untied output
WIDE = False       # 256-wide rows, large enough for an i-quant test block
MLA_WIDE = False   # --mla-wide: deepseek2 at DeepSeek-V2-Lite's attention geometry (R3.31)
DS2_MOE = False    # --ds2-moe: deepseek2 with DeepSeek-V2-Lite's FFN layout (a dense lead, routed + shared experts)
# --quant for the codebook i-quants: GGML type id and bytes per 256-value block
CODEBOOK = {"iq2_xxs": (16, 66), "iq2_xs": (17, 74), "iq2_s": (22, 82),
            "iq3_xxs": (18, 98), "iq3_s": (21, 110)}
WIDE_QUANTS = (*CODEBOOK, "q2_k", "iq1_s", "iq1_m", "iq4_xs")
LEGACY_QUANTS = ("q4_1", "q5_0", "q2_0")   # q2_0: Qwen3.8-Flash-Next's routed type (64-value blocks)
N_FF_SET = None    # --n-ff N: FFN width (an odd N gives odd ffn_gate/ffn_up row counts)
N_EMBD_SET = None  # --n-embd N: model width
GPU_UNSUPPORTED = None  # one named tensor stored as CPU-only IQ2_XXS
ZERO_BRANCHES = False  # --zero-branches: attn_output/ffn_down all zero
LICENSE = None         # --license ID: general.license (runner derive copies it)
SCALE_TENSOR = None    # --scale-tensor NAME:FACTOR (act-trace mismatch fixture)
MISTRAL3_ROPE = None   # --mistral3-rope BETA,ORIG,FACTOR,LOGMUL
POOLING = None     # --pooling N: {arch}.pooling_type (llama.cpp's enum)
ADD_EOS = False    # --add-eos: tokenizer.ggml.add_eos_token = true
BPE_PRE = None     # --bpe-pre NAME: a GPT-2 byte-level BPE vocabulary declaring that split
LAYERS = None      # --layers N: block count (a family's size tells some rules)
CTX_LEN = 256      # --ctx N: declared {arch}.context_length (default 256)
HEAD_DIM = None    # --head-dim N: decouple head_dim from N_EMBD / N_HEAD
OMIT_HEAD_KEYS = False  # --omit-head-keys: no attention.key_length / value_length / key_length_swa
ROPE_DIM = None    # --rope-dim N: rotate only the first N dims of each head
STABLELM = False   # --stablelm: StableLM 2's LayerNorm block (see the option)
HEADS = None       # --heads Q:KV: query and KV head counts (with --head-dim)
SAMPLING = None
PRISM_HADAMARD = False
args = sys.argv[1:]
i = 0
while i < len(args):
    a = args[i]
    if a == "--suppress-all-but-eos":
        SUPPRESS_ALL_BUT_EOS = True
    elif a == "--qk-norm":
        QK_NORM = True
    elif a == "--noisy-norms":
        NOISY_NORMS = True
    elif a == "--zero-first-dim":
        ZERO_FIRST_DIM = True
    elif a == "--wrap-first-offset":
        WRAP_FIRST_OFFSET = True
    elif a == "--arch":
        i += 1
        ARCH = args[i]
    elif a == "--agent-profile":
        AGENT_PROFILE = True
    elif a == "--agent-feature":
        i += 1
        AGENT_PROFILE = True
        AGENT_FEATURES.append(args[i])
    elif a == "--agent-digest":
        i += 1
        AGENT_PROFILE = True
        AGENT_DIGEST = args[i]
    elif a == "--apertus":
        # ungated MLP + xIELU. "IDENT" makes xIELU the identity
        # (alpha_p=0, alpha_n=0, beta=1) so the FFN is a plain up->down
        # linear map, which the runner's own dense path can be checked against.
        # "LAYERS" writes the four parameters as per-layer arrays, as the
        # published files do, each layer different and one with a raw alpha_n
        # small enough that the softplus transform changes it many times
        # over: a backward that reads the wrong layer's values, or the raw
        # ones, then fails the gradient gate. "WIDE" is the same with layer
        # 1's eps at -0.002, so the piece between eps and 0 catches real
        # pre-activations; xIELU then jumps by expm1(eps) * alpha_n at 0,
        # which a finite difference crossing it sees (the gate runs it stiff).
        i += 1
        APERTUS = args[i]
        ARCH = "apertus"
    elif a == "--attn-knobs":
        # "STEP,TEMPSCALE[,FLOOR]" — NoPE every STEP-th layer, and the
        # Llama-4 attention temperature on those layers (0 disables the
        # temperature). FLOOR defaults to llama-4's 8192, which makes the
        # temperature a no-op below position 8191; pass a small FLOOR for a
        # fixture where it is live immediately.
        i += 1
        _parts = args[i].split(",")
        _st, _ts = _parts[0], _parts[1]
        ATTN_NOPE_STEP, ATTN_TEMP_SCALE = int(_st), float(_ts)
        if len(_parts) > 2:
            ATTN_TEMP_FLOOR = int(_parts[2])
    elif a == "--post-norms":
        # sandwich norms on a plain llama fixture: post_attention_norm and
        # post_ffw_norm with non-trivial weights, read by every arch but
        # qwen35/gptoss, so the adjoint is testable without Gemma's GELU
        POST_NORMS = True
    elif a == "--swa":
        # "WINDOW,PATTERN" — every PATTERN-th layer is full attention, the
        # others slide. This is intentionally arch-neutral so small Qwen-style
        # fixtures can exercise SWA without Gemma's unrelated GELU/norms.
        i += 1
        _win, _pat = args[i].split(",")
        SWA_WINDOW, SWA_PATTERN = int(_win), int(_pat)
    elif a == "--swa-window":
        # a sliding window with NO pattern key, as phi3 exports publish it
        # (Phi-3.5: 262144 over a 131072 context): the architecture, not a
        # pattern, decides which layers it covers
        i += 1
        SWA_WINDOW_ONLY = int(args[i])
    elif a == "--phi3-mini":
        ARCH = "phi3"
        PHI3_MINI = True
    elif a == "--longrope-orig":
        i += 1
        LONGROPE_ORIG = int(args[i])
    elif a == "--eseries":
        # --eseries SHARED_KV,PLE_DIM  (e.g. "3,16" on the default 6 layers)
        i += 1
        shared, ple = args[i].split(",")
        ESERIES_SHARED_KV, ESERIES_PLE = int(shared), int(ple)
        ARCH = "gemma4"
    elif a == "--prism-hadamard":
        # a Prism ML rotated-basis declaration (prism.hadamard.*), the keys
        # Ternary-Bonsai-2 files carry; the loader must refuse such a file
        PRISM_HADAMARD = True
    elif a == "--sampling":
        # "TEMP,TOP_P,TOP_K[,MIN_P]": the publisher sampling defaults a
        # converter copies into general.sampling.* (R4.12.6); TOP_K is
        # written as an i32 the way llama.cpp's converter writes it
        i += 1
        SAMPLING = args[i].split(",")
    elif a == "--act-fp16-overflow":
        # Drive the FFN activation, the ffn_down input, past fp16's 65504
        # while every fp32 value stays finite: gate 4e4x and up 4e2x on
        # +/-0.04 weights over 64 inputs gives a gated activation of the
        # order of 1e6. A GEMM that stages activations as fp16 operands
        # (the CUDA tensor-core and Metal tiled paths) turns that into
        # Inf, then NaN logits, unless it scales each column first; this
        # fixture is the regression for that scaling.
        ACT_OVERFLOW = 40000.0
        UP_SCALE = 400.0
    elif a == "--act-overflow":
        # Scale ffn_gate so the gated activation's input is large. The GELU
        # tanh argument grows as x^3, and a fast-math tanh evaluated through
        # exp(2a) overflows to inf (then inf/inf = NaN) well before fp32 runs
        # out of range — a real gemma-3-4b hit exactly this on Metal and
        # emitted only token 0. Real models reach these magnitudes; the
        # default fixture weights (±0.04) never do.
        ACT_OVERFLOW = 400.0
    elif a == "--muse-glimmer":
        # muse-glimmer scaled down but shape-preserving: head_dim decoupled
        # from n_embd/n_head (real: 32x128=4096 vs n_embd 6656), afmoe-style
        # attn_gate, QK norms, sandwich norms, the real 3-local:1-global bool
        # pattern array (full layers NoPE), scaled+softcapped logits, and an
        # untied output tensor.
        MUSE = True
        ARCH = "muse-glimmer"
    elif a == "--declare-removed":
        # HOSTILE fixture: "attn:N,mlp:M" zeros the per-layer head_count /
        # head_count_kv / feed_forward_length entries for those blocks while
        # every tensor stays in the file — the declaration and the bytes
        # contradict, and the loader must refuse rather than pick one.
        i += 1
        for ent in args[i].split(","):
            part, n = ent.split(":")
            DECLARE_REMOVED.append((part, int(n)))
    elif a == "--k2-horizon":
        # IFM K2-Horizon's dense shape: llama-like with RMSNorms over
        # GROUPS equal slices of the hidden vector. The embedding table's
        # slices are scaled 1x, 8x, 64x, ... so a full-width norm (one RMS
        # for all of them) differs from the grouped one by construction.
        i += 1
        K2H_GROUPS = int(args[i])
        ARCH = "k2-horizon"
    elif a == "--k2-declare-groups":
        # the file DECLARES this many groups over the same weights, so a
        # test can compare the grouped norm against the full-width one
        i += 1
        K2H_DECLARE = int(args[i])
    elif a == "--spark2-5":
        # XHToken Spark 2.5 scaled down, shape-preserving: head_dim decoupled
        # from n_embd/n_head, Q/K/V fused in attn_qkv, a per-HEAD attn_gate
        # (n_embd x n_head), the 3-sliding:1-full bool pattern with full
        # layers rotating fewer dims at a different base, and an untied head
        # so the logits are direction-sensitive (the real files are tied; that
        # layout is gated on the real model)
        SPARK = True
        ARCH = "spark2_5"
    elif a == "--spark-tied":
        SPARK_TIED = True
    elif a == "--spark-gate-flat":
        SPARK_GATE_FLAT = True
    elif a == "--spark-all-swa":
        SPARK_ALL_SWA = True
    elif a == "--kvist-shape":
        # with --muse-glimmer: Xyntetik-Kvist-14B's proportions scaled down (its 5760 is a multiple of 128 and not of
        # 256, GQA 24:2, the query narrower than the residual): 384 wide, 12 query heads over one KV head of 16
        KVIST_SHAPE = True
    elif a == "--muse-gate-flat":
        MUSE_GATE_FLAT = True
    elif a == "--muse-all-swa":
        MUSE_ALL_SWA = True
    elif a == "--muse15-keys":
        # with --muse-glimmer: the keys Meta's Muse-Glimmer-1.5 INT4-Q4_K file declares beyond Unsloth's, at the values
        # it declares them: rope.freq_base_swa equal to the main base and vocab_size equal to the vocabulary
        # (rope.dimension_count, its third, every muse fixture writes)
        MUSE_SWA_BASE = "main"
        MUSE_VOCAB_SIZE = "actual"
    elif a == "--muse-swa-base":
        i += 1
        MUSE_SWA_BASE = float(args[i])
    elif a == "--muse-vocab-size":
        i += 1
        MUSE_VOCAB_SIZE = int(args[i])
    elif a == "--granite":
        # IBM Granite dense: embedding_scale, a FIXED attention scale,
        # residual_scale on both branch outputs, divided logit scale, tied
        # embeddings (no output tensor). Scaled-down but shape-preserving.
        GRANITE = True
        ARCH = "granite"
    elif a == "--drop-v":
        # --drop-v L1,L2: omit attn_v.weight on those layers only. gemma-4's
        # full-attention layers ship no V projection and reuse the raw K
        # projection as V under the weightless V norm; this reproduces that
        # shape on the fixture so the backward's absent-V path is gated.
        i += 1
        DROP_V = {int(x) for x in args[i].split(",")}
    elif a == "--extra-tail":
        # Append a small tensor no architecture names, after every other
        # (repeatable): a layout check that cannot know whether a tensor is
        # read must refuse it.
        i += 1
        EXTRA_TAIL.append(args[i])
    elif a == "--move-last":
        # Store the named tensor last, after the layers (repeatable), as
        # Qwen's Qwen2.5-1.5B-Instruct Q8_0 stores output_norm.weight; the
        # model is the same.
        i += 1
        MOVE_LAST.append(args[i])
    elif a == "--alpha-order":
        # Store the tensors in name order (blk.0, blk.1, blk.10, ..., output,
        # token_embd) instead of block order. Real files come out this way
        # from some writers, and a partial GPU split that uploads one file
        # prefix through the farthest tensor of its layers then reaches
        # nearly the whole file (the lab's 14B bf16 on a 24 GB slice,
        # 2026-09-23). The runner resolves tensors by name, so the model is
        # the same; only the layout differs.
        ALPHA_ORDER = True
    elif a == "--gemma3":
        # Gemma-3 dense: scaled embeddings and a GELU (not SiLU) gated FFN,
        # tied output (no output tensor, same as the plain llama default).
        # No SWA/GQA-specific keys are written, so every layer loads as full
        # attention -- that adjoint is already covered by the muse-glimmer
        # fixture, and this one exists only to reach ACT_GELU in
        # lora_bw_supported/the backward's gate/up derivative (R8.9.5).
        ARCH = "gemma3"
    elif a == "--granite-resid":
        i += 1
        GRANITE_RESID = float(args[i])
    elif a == "--quant":
        # Store the 2-D matmul weights in a block-quantized type instead of
        # F32. An F32 fixture cannot reach a backend's quantized matvec at
        # all, so gates run on one are silent about every kernel that matters
        # for a real model -- see the CUDA decode-microbatch identity break,
        # which survived three weeks of a green `make test` because the only
        # model the batch gate ran on was F32.
        i += 1
        QUANT = args[i].lower()
        if QUANT not in ("q8_0", "bf16", "f16", "nvfp4", "nvfp4-dequant", "nvfp4-fork40",
                         *WIDE_QUANTS, *LEGACY_QUANTS):
            sys.exit(f"--quant: unsupported type {QUANT!r} "
                     f"(have: q8_0, bf16, f16, nvfp4, {', '.join((*WIDE_QUANTS, *LEGACY_QUANTS))})")
        if QUANT in WIDE_QUANTS:
            WIDE = True
    elif a == "--yarn":
        i += 1
        YARN_FACTOR, YARN_ORIG_CTX = map(float, args[i].split(","))
        if YARN_FACTOR <= 1 or YARN_ORIG_CTX < 1 or not YARN_ORIG_CTX.is_integer():
            sys.exit("--yarn expects FACTOR>1,ORIGINAL_CONTEXT")
        YARN_ORIG_CTX = int(YARN_ORIG_CTX)
    elif a == "--yarn-betas":
        i += 1
        YARN_BETAS = tuple(map(float, args[i].split(",")))
    elif a == "--yarn-attn-factor":
        i += 1
        YARN_ATTN = float(args[i])
    elif a == "--rope-local-base":
        # the sliding layers' rope base under its two spellings: a file that
        # declares both reads rope.local.freq_base first (rope_setup)
        i += 1
        ROPE_LOCAL_BASE = float(args[i])
    elif a == "--rope-swa-base":
        i += 1
        ROPE_SWA_BASE = float(args[i])
    elif a == "--n-ff":
        # the FFN width: an odd count gives ffn_gate/ffn_up an odd number of
        # output rows, the tail of the two-rows-per-warp and exact-width GEMV
        # kernels (ffn_down's input is then not a whole i-quant block and the
        # quantizer keeps it in a fallback type)
        i += 1
        N_FF_SET = int(args[i])
    elif a == "--n-embd":
        # the model width, so a projection's row can be longer than one
        # lane's block in a one-lane-per-block matvec (k_mv_mxfp4: 32 lanes of
        # 32 values, 1,024; R6.57); with --head-dim the heads keep their width
        i += 1
        N_EMBD_SET = int(args[i])
    elif a == "--wide":
        WIDE = True
    elif a == "--mla-wide":
        MLA_WIDE = True
    elif a == "--ds2-moe":
        DS2_MOE = True
    elif a == "--gpu-unsupported":
        # Admission-diagnostic fixture: IQ2_XXS is a supported CPU type with
        # no Metal kernel (CUDA has one since 2026-09-14; there the test
        # names the type through RUNNER_CUDA_INIT_INJECT_FAILURE). Its
        # 256-value block also forces --wide, keeping the file valid.
        i += 1
        GPU_UNSUPPORTED = args[i]
        WIDE = True
    elif a == "--gemma4-hetero":
        # the real gemma-4 26B/12B attention shape, scaled down: sliding
        # layers (i%3 != 2) rotate fewer dims on smaller heads with fewer KV
        # heads; full layers are V-LESS (no attn_v tensor — V is the raw K
        # projection under the weightless per-head V RMS norm). Exercises
        # per-layer head_dim/head_count_kv/rope_dim + V-less + sandwich
        # norms + per-layer output scale + logit softcap.
        G4HETERO = True
        ARCH = "gemma4"
    elif a == "--drop-kv":
        # "shared" (the real export shape) or "0,4,..." (hostile)
        i += 1
        DROP_KV = args[i]
    elif a == "--ffn-widths":
        # "W0,W1,..." one width per layer — emitted as an ARRAY-typed
        # feed_forward_length, the gemma-4 E2B export shape (real per-layer
        # variation 6144/12288); tensor shapes follow the per-layer widths
        i += 1
        FFN_WIDTHS = [int(w) for w in args[i].split(",")]
    elif a == "--specials":
        i += 1
        SPECIALS = int(args[i])
    elif a == "--control":
        # named CONTROL tokens appended to the vocabulary (comma-separated), so
        # a fixture can carry a family's turn markers (<|start|>, <|eom|>, ...)
        # and a scripted reply can spell them: a control token decodes to no
        # bytes, which is the whole point of testing it
        i += 1
        CONTROL = [x for x in args[i].split(",") if x]
    elif a == "--eos-token":
        i += 1
        EOS_TOKEN = args[i]
    elif a == "--chat-template-file":
        # embed this file's text as tokenizer.chat_template, so a test can
        # pin template detection on a vocabulary it chose (--control)
        i += 1
        with open(args[i], encoding="utf-8") as f:
            CHAT_TEMPLATE = f.read()
    elif a == "--scale-tensor":
        # NAME:FACTOR multiplies one float tensor by FACTOR after every draw,
        # so the file differs from the plain one in that tensor alone: the
        # shape of an export that dropped (or added) one edit, which
        # tests/test_act_trace.py localizes from the activation trace
        i += 1
        name, _, factor = args[i].rpartition(":")
        SCALE_TENSOR = (name, float(factor))
    elif a == "--mistral3-rope":
        # BETA,ORIG,FACTOR,LOGMUL: Ministral 3's rope as its converter writes
        # it, YaRN at FACTOR over ORIG positions, transformers' mscale_all_dim
        # as rope.scaling.yarn_log_multiplier (omitted when LOGMUL is 0) and
        # llama_4_scaling_beta as attention.temperature_scale (omitted when
        # BETA is 0); pair with --arch mistral3
        i += 1
        _b, _o, _f, _lm = args[i].split(",")
        MISTRAL3_ROPE = (float(_b), int(_o), float(_f), float(_lm))
    elif a == "--license":
        i += 1
        LICENSE = args[i]
    elif a == "--zero-branches":
        # Every block's attention and FFN write zero into the residual
        # stream, so each position's final hidden state IS its token's
        # embedding row. That gives the embeddings gate an answer computed
        # from the file alone, independent of the forward it is checking.
        ZERO_BRANCHES = True
    elif a == "--pooling":
        # the embedding pooling a GGUF declares: 0 none, 1 mean, 2 cls,
        # 3 last, 4 rank (llama.cpp's LLAMA_POOLING_TYPE)
        i += 1
        POOLING = int(args[i])
    elif a == "--add-eos":
        ADD_EOS = True
    elif a == "--bpe-pre":
        # the same three specials and 256 byte pieces, as a GPT-2 byte-level
        # BPE vocabulary (each byte its own token, no merges) that declares
        # tokenizer.ggml.pre NAME: the tensors do not change, and the loader's
        # handling of the split name can be checked end to end
        i += 1
        BPE_PRE = args[i]
    elif a == "--layers":
        # Some reference rules key on the model's SIZE, which a loader can
        # only read off its block count: Gemma 3 27B (62 blocks) scales its
        # attention by n_embd / n_head where the smaller sizes use head_dim.
        i += 1
        LAYERS = int(args[i])
    elif a == "--ctx":
        i += 1
        CTX_LEN = int(args[i])
    elif a == "--omit-head-keys":
        # a header that leaves the head width to the loader's default (gemma4
        # takes 512; R6.68.29's fit asks the loader's plan, which knows that)
        OMIT_HEAD_KEYS = True
    elif a == "--head-dim":
        # a head width other than N_EMBD / N_HEAD, published as key_length,
        # value_length and rope.dimension_count (the plain and gemma3 shapes)
        i += 1
        HEAD_DIM = int(args[i])
    elif a == "--heads":
        # query and KV head counts other than 4 and 2, so a kernel's grouping
        # of query heads per KV head (G = Q / KV) can be set: Qwen3.8-Flash-
        # Next's 24 on 2 (G = 12) is a row split no other fixture reaches.
        # Only with --head-dim, whose shape sizes the heads from HEAD_DIM;
        # the rest still read N_EMBD / N_HEAD.
        i += 1
        try:
            HEADS = tuple(int(x) for x in args[i].split(":"))
        except ValueError:
            HEADS = ()
        if len(HEADS) != 2 or HEADS[0] < 1 or HEADS[1] < 1 or HEADS[0] % HEADS[1]:
            sys.exit(f"make-test-model: --heads wants Q:KV with KV dividing Q, got {args[i]!r}")
    elif a == "--stablelm":
        # Stability AI StableLM 2 (stablelm) scaled down, shape-preserving: LayerNorm with a bias beside every norm
        # weight (noisy weights, so the adjoint's w terms show), Q, K and V biases, MHA, NeoX rope over a quarter of
        # each head, its own attention.layer_norm_epsilon key and the use_parallel_residual flag the published export
        # declares (true, with both norms present), and an untied head
        STABLELM = True
        ARCH = "stablelm"
        ROPE_DIM = 4
        NOISY_NORMS = True
    elif a == "--rope-dim":
        # partial-dimension rope (Qwen3.5's full-attention layers rotate a
        # quarter of each head): rope.dimension_count below the head width
        i += 1
        ROPE_DIM = int(args[i])
    elif a == "--mtp-layers":
        # emit N extra blocks and declare them as training-only MTP predictor
        # heads; the runner must exclude them and decode exactly as without
        i += 1
        MTP_LAYERS = int(args[i])
    elif a.startswith("-"):
        # Every unrecognised token used to become the output filename, so one
        # typo silently produced a DIFFERENT fixture: `--quant-type q8_0 x.gguf`
        # wrote an F32 x.gguf and exited 0, and the gate downstream then ran on
        # a model that reaches no quantized kernel at all. That is verbatim the
        # blindness --quant exists to prevent (see its comment above).
        sys.exit(f"make-test-model: unknown option {a!r}")
    else:
        OUT = a
    i += 1

N_EMBD, N_HEAD, N_KV, N_FF, N_LAYER = 64, 4, 2, 128, 2
if STABLELM:
    N_KV = N_HEAD
# --arch deepseek2: multi-head latent attention (R4.4.5). Per head 8 nope + 8 rope
# dims of Q and K (key_length 16) and 8 of V, one 16-wide latent and one 8-wide
# rope key per token, every head its own KV (the legacy unsplit attn_kv_b), YaRN
# metadata so the publisher's mscale^2 scale is exercised. Dense FFN: no experts.
MLA_NOPE, MLA_ROPE, MLA_V, MLA_R = 8, 8, 8, 16
if MLA_WIDE:
    # --mla-wide (R3.31): DeepSeek-V2-Lite's attention, 16 heads of 128 nope +
    # 64 rope and a 128-wide value over a 512-wide latent, so the absorbed
    # form's one KV row is 576 wide: the shape k_attn_dec_mla's fast tile and
    # the q8 and fp4 caches take (the default fixture's 24 takes neither)
    if ARCH != "deepseek2":
        sys.exit("make-test-model: --mla-wide is a deepseek2 shape")
    N_HEAD = 16
    MLA_NOPE, MLA_ROPE, MLA_V, MLA_R = 128, 64, 128, 512
if ARCH == "deepseek2":
    N_KV = N_HEAD
# --ds2-moe: block 0 dense (leading_dense_block_count 1), then MoE blocks: 4 routed experts, top 2 by softmax
# without renormalisation (V2-Lite's norm_topk_prob false), drawn independently and with the router's logits
# widened (x6), so the routing weights and the router's share of a gradient are not small; and one shared expert
# beside them (expert_shared_count 1). For the LoRA backward's finite-difference gate.
DS2_EXP, DS2_USED, DS2_FF_EXP = 4, 2, 32
if DS2_MOE:
    if ARCH != "deepseek2":
        sys.exit("make-test-model: --ds2-moe is a deepseek2 shape")
    N_LAYER = 3
if HEADS:
    # the plain llama shape, and mistral3's (Ministral 3: 32 query heads on 8 KV heads of 128, a query 4,096 wide
    # over a 3,072-wide model)
    if not HEAD_DIM or QK_NORM or ARCH not in ("llama", "mistral3") or ESERIES_SHARED_KV or ESERIES_PLE or G4HETERO:
        sys.exit("make-test-model: --heads needs --head-dim on the plain llama or mistral3 shape")
    N_HEAD, N_KV = HEADS
if WIDE:
    N_EMBD, N_FF = 256, 512
if (MUSE_SWA_BASE is not None or MUSE_VOCAB_SIZE is not None) and not MUSE:
    sys.exit("--muse15-keys, --muse-swa-base and --muse-vocab-size require --muse-glimmer")
if KVIST_SHAPE:
    if not MUSE:
        sys.exit("--kvist-shape requires --muse-glimmer")
    N_EMBD, N_HEAD, N_KV, N_FF = 384, 12, 1, 768
if PHI3_MINI:
    # Quarter widths preserve Phi-3.5-mini's head size and FFN ratio and keep whole K-quant blocks.
    N_EMBD, N_HEAD, N_KV, N_FF = 768, 8, 8, 2048
if N_FF_SET is not None:
    N_FF = N_FF_SET
if N_EMBD_SET is not None:
    N_EMBD = N_EMBD_SET
if ESERIES_SHARED_KV or ESERIES_PLE or G4HETERO:
    # enough layers for a sliding/full pattern (with a shared-KV tail for
    # the E-series variants)
    N_LAYER = 6
MUSE_HD = 16 if KVIST_SHAPE else 24   # The query width differs from the residual width.
if MUSE:
    N_LAYER = 8      # two full periods of the 3-sliding:1-full pattern
def muse_swa(i):  return True if MUSE_ALL_SWA else (i % 4) != 3
SPARK_HD = 24
if SPARK:
    N_LAYER = 8
def spark_swa(i): return True if SPARK_ALL_SWA else (i % 4) != 3
if LAYERS is not None:
    N_LAYER = LAYERS

# gemma4-hetero per-layer geometry: full-attention layers (i%3 == 2) use
# head_dim 32 / 2 KV heads / no V tensor; sliding layers head_dim 16 /
# 1 KV head / V present. Q width therefore varies 128 vs 64.
def g4_swa(i):  return (i % 3) != 2
def g4_hd(i):   return 32 if not g4_swa(i) else 16
def g4_kv(i):   return 1 if g4_swa(i) else 2

# Layers whose K/V/K-norm tensors are left out of the file entirely.
if DROP_KV is None:
    DROPPED_KV = set()
elif DROP_KV == "shared":
    if not ESERIES_SHARED_KV:
        sys.exit("--drop-kv shared needs --eseries SHARED_KV,PLE with "
                 "SHARED_KV > 0")
    DROPPED_KV = set(range(N_LAYER - ESERIES_SHARED_KV, N_LAYER))
else:
    DROPPED_KV = {int(x) for x in DROP_KV.split(",")}
    if any(l < 0 or l >= N_LAYER for l in DROPPED_KV):
        sys.exit(f"--drop-kv: layer index out of range for {N_LAYER} layers")
VOCAB = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
TTYPE = [2, 3, 3] + [6] * 256  # unknown, control, control, bytes
if SPECIALS:
    half = SPECIALS // 2
    VOCAB += [f"{i:06d}" for i in range(half)]
    VOCAB += [f"{i:07d}" for i in range(SPECIALS - half)]
    TTYPE += [4] * SPECIALS      # user-defined: they join the special list
if CONTROL:
    VOCAB += CONTROL
    TTYPE += [3] * len(CONTROL)  # control: they join the special list and decode to nothing
if BPE_PRE is not None:
    # GPT-2's bytes_to_unicode: printable Latin-1 bytes stand for themselves,
    # the rest map to code points from U+0100 up, in byte order
    keep = (list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) +
            list(range(0xAE, 0x100)))
    b2u, extra = {}, 0
    for b in range(256):
        if b in keep:
            b2u[b] = chr(b)
        else:
            b2u[b] = chr(0x100 + extra)
            extra += 1
    VOCAB[3:3 + 256] = [b2u[b] for b in range(256)]
    TTYPE[3:3 + 256] = [1] * 256  # normal tokens
N_VOCAB = len(VOCAB)


# deterministic pseudo-random floats (no numpy dependency)
_state = 0x12345678


def rnd():
    global _state
    _state = (_state * 1103515245 + 12345) & 0x7FFFFFFF
    return (_state / 0x7FFFFFFF - 0.5) * 0.08


def norm_w(n):
    """A norm's weight: ones, or with --noisy-norms 1 +- 0.5."""
    if not NOISY_NORMS:
        return ones(n)
    return struct.pack(f"<{n}f", *(1.0 + rnd() * 12.5 for _ in range(n)))


def tensor_data(n, scale=1.0):
    # --specials makes the embedding table enormous, and a per-float LCG in
    # Python then dominates the generator's runtime (36 s for one fixture).
    # Tile a random block instead once the tensor is large: the numbers are
    # gibberish either way, and no fixture below this size changes at all.
    if n > (1 << 20):
        block = [rnd() * scale for _ in range(1 << 16)]
        raw = struct.pack(f"<{1 << 16}f", *block)
        return (raw * (n // (1 << 16) + 1))[:n * 4]
    return struct.pack(f"<{n}f", *(rnd() * scale for _ in range(n)))


def _k2h_embd():
    raw = struct.unpack(f"<{N_EMBD * N_VOCAB}f", tensor_data(N_EMBD * N_VOCAB))
    gs = N_EMBD // K2H_GROUPS
    return struct.pack(f"<{N_EMBD * N_VOCAB}f",
                       *[v * (8.0 ** ((j % N_EMBD) // gs)) for j, v in enumerate(raw)])
tensors = [("token_embd.weight", [N_EMBD, N_VOCAB],
            _k2h_embd() if K2H_GROUPS > 1 else tensor_data(N_EMBD * N_VOCAB)),
           ("output_norm.weight", [N_EMBD], norm_w(N_EMBD))]
# MTP predictor heads are counted inside block_count by the exports that carry
# them, exactly like the Qwen3.5 NextN blocks; the runner must strip them back
# off and decode as if they were never there.
if FFN_WIDTHS is not None and len(FFN_WIDTHS) != N_LAYER + MTP_LAYERS:
    sys.exit(f"--ffn-widths needs {N_LAYER + MTP_LAYERS} entries, "
             f"got {len(FFN_WIDTHS)}")

for i in range(N_LAYER + MTP_LAYERS):
    if G4HETERO:
        q_dim  = N_HEAD * g4_hd(i)
        kv_dim = g4_kv(i) * g4_hd(i)
    elif MUSE:
        q_dim  = N_HEAD * MUSE_HD
        kv_dim = N_KV * MUSE_HD
    elif SPARK:
        q_dim  = N_HEAD * SPARK_HD
        kv_dim = N_KV * SPARK_HD
    elif HEAD_DIM:
        q_dim  = N_HEAD * HEAD_DIM
        kv_dim = N_KV * HEAD_DIM
    else:
        q_dim  = N_EMBD
        kv_dim = N_KV * (N_EMBD // N_HEAD)
    N_FF_I = FFN_WIDTHS[i] if FFN_WIDTHS else N_FF
    # Draw the projection weights BEFORE deciding what to emit: the generator's
    # LCG is one global stream, so skipping a draw would shift every later
    # tensor in the file and make a --drop-kv fixture incomparable with the
    # full one. Drawn in the emission order the file has always used.
    q_data = tensor_data(N_EMBD * q_dim)
    k_data = tensor_data(N_EMBD * kv_dim)
    v_data = (None if (G4HETERO and not g4_swa(i))
              else tensor_data(N_EMBD * kv_dim))
    o_data = tensor_data(q_dim * N_EMBD)
    if ZERO_BRANCHES:
        o_data = struct.pack(f"<{q_dim * N_EMBD}f", *([0.0] * (q_dim * N_EMBD)))
    drop_kv = i in DROPPED_KV
    if ARCH == "deepseek2":
        hd = MLA_NOPE + MLA_ROPE
        tensors += [
            (f"blk.{i}.attn_norm.weight", [N_EMBD], norm_w(N_EMBD)),
            (f"blk.{i}.attn_q.weight", [N_EMBD, N_HEAD * hd], tensor_data(N_EMBD * N_HEAD * hd)),
            (f"blk.{i}.attn_kv_a_mqa.weight", [N_EMBD, MLA_R + MLA_ROPE],
             tensor_data(N_EMBD * (MLA_R + MLA_ROPE))),
            (f"blk.{i}.attn_kv_a_norm.weight", [MLA_R], norm_w(MLA_R)),
            (f"blk.{i}.attn_kv_b.weight", [MLA_R, N_HEAD * (MLA_NOPE + MLA_V)],
             tensor_data(MLA_R * N_HEAD * (MLA_NOPE + MLA_V))),
            (f"blk.{i}.attn_output.weight", [N_HEAD * MLA_V, N_EMBD], tensor_data(N_HEAD * MLA_V * N_EMBD)),
            (f"blk.{i}.ffn_norm.weight", [N_EMBD], norm_w(N_EMBD)),
        ]
        if DS2_MOE and i >= 1:
            F, X = DS2_FF_EXP, DS2_EXP
            tensors += [
                (f"blk.{i}.ffn_gate_inp.weight", [N_EMBD, X], tensor_data(N_EMBD * X, 6.0)),
                (f"blk.{i}.ffn_gate_exps.weight", [N_EMBD, F, X], tensor_data(N_EMBD * F * X)),
                (f"blk.{i}.ffn_up_exps.weight", [N_EMBD, F, X], tensor_data(N_EMBD * F * X)),
                (f"blk.{i}.ffn_down_exps.weight", [F, N_EMBD, X], tensor_data(F * N_EMBD * X)),
                (f"blk.{i}.ffn_gate_shexp.weight", [N_EMBD, F], tensor_data(N_EMBD * F)),
                (f"blk.{i}.ffn_up_shexp.weight", [N_EMBD, F], tensor_data(N_EMBD * F)),
                (f"blk.{i}.ffn_down_shexp.weight", [F, N_EMBD], tensor_data(F * N_EMBD)),
            ]
            continue
        tensors += [
            (f"blk.{i}.ffn_gate.weight", [N_EMBD, N_FF_I], tensor_data(N_EMBD * N_FF_I)),
            (f"blk.{i}.ffn_up.weight", [N_EMBD, N_FF_I], tensor_data(N_EMBD * N_FF_I)),
            (f"blk.{i}.ffn_down.weight", [N_FF_I, N_EMBD], tensor_data(N_FF_I * N_EMBD)),
        ]
        continue
    tensors += [
        (f"blk.{i}.attn_norm.weight", [N_EMBD], norm_w(N_EMBD)),
        (f"blk.{i}.attn_q.weight", [N_EMBD, q_dim], q_data),
        *([] if drop_kv else
          [(f"blk.{i}.attn_k.weight", [N_EMBD, kv_dim], k_data)]),
        *([] if (v_data is None or drop_kv or i in DROP_V) else
          [(f"blk.{i}.attn_v.weight", [N_EMBD, kv_dim], v_data)]),
        (f"blk.{i}.attn_output.weight", [q_dim, N_EMBD], o_data),
        *([] if not QK_NORM else
          [(f"blk.{i}.attn_q_norm.weight", [N_EMBD // N_HEAD],
            tensor_data(N_EMBD // N_HEAD)),
           (f"blk.{i}.attn_k_norm.weight", [N_EMBD // N_HEAD],
            tensor_data(N_EMBD // N_HEAD))]),
        (f"blk.{i}.ffn_norm.weight", [N_EMBD], norm_w(N_EMBD)),
        *([] if APERTUS else
          [(f"blk.{i}.ffn_gate.weight", [N_EMBD, N_FF_I],
            tensor_data(N_EMBD * N_FF_I, ACT_OVERFLOW or 1.0))]),
        (f"blk.{i}.ffn_up.weight", [N_EMBD, N_FF_I], tensor_data(N_EMBD * N_FF_I, UP_SCALE)),
        (f"blk.{i}.ffn_down.weight", [N_FF_I, N_EMBD],
         (lambda d: struct.pack(f"<{N_FF_I * N_EMBD}f", *([0.0] * (N_FF_I * N_EMBD)))
          if ZERO_BRANCHES else d)(tensor_data(N_FF_I * N_EMBD))),
    ]
    if i >= N_LAYER:
        # NextN/MTP predictor block: the backbone's block shape plus the
        # head-only tensors (eh_proj over concat(enorm e, hnorm h), the two
        # input norms, the head norm); embeddings and LM head are shared
        tensors += [
            (f"blk.{i}.nextn.eh_proj.weight", [2 * N_EMBD, N_EMBD],
             tensor_data(2 * N_EMBD * N_EMBD)),
            (f"blk.{i}.nextn.enorm.weight", [N_EMBD], ones(N_EMBD)),
            (f"blk.{i}.nextn.hnorm.weight", [N_EMBD], ones(N_EMBD)),
            (f"blk.{i}.nextn.shared_head_norm.weight", [N_EMBD], ones(N_EMBD)),
        ]
    if ESERIES_SHARED_KV or ESERIES_PLE or G4HETERO:
        head_dim = g4_hd(i) if G4HETERO else HEAD_DIM or N_EMBD // N_HEAD
        # G4HETERO varies the K-norm weights, so all-ones cannot hide a
        # forgotten multiply. Drawn unconditionally, for the reason the
        # projections are.
        kn_data = tensor_data(head_dim) if G4HETERO else ones(head_dim)
        tensors += [
            (f"blk.{i}.attn_q_norm.weight", [head_dim], ones(head_dim)),
            *([] if drop_kv else
              [(f"blk.{i}.attn_k_norm.weight", [head_dim], kn_data)]),
            (f"blk.{i}.post_attention_norm.weight", [N_EMBD], ones(N_EMBD)),
            (f"blk.{i}.post_ffw_norm.weight", [N_EMBD], ones(N_EMBD)),
            (f"blk.{i}.layer_output_scale.weight", [1],
             struct.pack("<f", 0.91 + 0.02 * i) if G4HETERO else ones(1)),
        ]
    if POST_NORMS:
        pw = struct.pack("<%df" % N_EMBD, *[0.8 + 0.4 * ((j * 7) % 5) / 4.0 for j in range(N_EMBD)])
        tensors += [
            (f"blk.{i}.post_attention_norm.weight", [N_EMBD], pw),
            (f"blk.{i}.post_ffw_norm.weight", [N_EMBD], pw),
        ]
    if SPARK:
        # Q/K/V fused, rows in that order: drop the three separate tensors
        # appended above and emit one attn_qkv of their concatenated rows
        names = {f"blk.{i}.attn_q.weight", f"blk.{i}.attn_k.weight",
                 f"blk.{i}.attn_v.weight"}
        tensors = [t for t in tensors if t[0] not in names]
        tensors += [
            (f"blk.{i}.attn_qkv.weight", [N_EMBD, q_dim + 2 * kv_dim],
             q_data + k_data + v_data),
            (f"blk.{i}.attn_gate.weight", [N_EMBD, N_HEAD],
             struct.pack(f"<{N_EMBD * N_HEAD}f", *([0.0] * (N_EMBD * N_HEAD)))
             if SPARK_GATE_FLAT else tensor_data(N_EMBD * N_HEAD, 8.0)),
        ]
    if MUSE:
        tensors += [
            (f"blk.{i}.attn_q_norm.weight", [MUSE_HD], ones(MUSE_HD)),
            (f"blk.{i}.attn_k_norm.weight", [MUSE_HD], ones(MUSE_HD)),
            (f"blk.{i}.attn_gate.weight", [N_EMBD, q_dim],
             struct.pack(f"<{N_EMBD * q_dim}f", *([0.0] * (N_EMBD * q_dim)))
             if MUSE_GATE_FLAT else tensor_data(N_EMBD * q_dim)),
            (f"blk.{i}.post_attention_norm.weight", [N_EMBD], ones(N_EMBD)),
            (f"blk.{i}.post_ffw_norm.weight", [N_EMBD], ones(N_EMBD)),
        ]
    if ESERIES_PLE:
        tensors += [
            (f"blk.{i}.inp_gate.weight", [N_EMBD, ESERIES_PLE],
             tensor_data(N_EMBD * ESERIES_PLE)),
            (f"blk.{i}.proj.weight", [ESERIES_PLE, N_EMBD],
             tensor_data(ESERIES_PLE * N_EMBD)),
            (f"blk.{i}.post_norm.weight", [N_EMBD], ones(N_EMBD)),
        ]

if STABLELM or MUSE or GRANITE or (SPARK and not SPARK_TIED) or K2H_GROUPS or PHI3_MINI:
    # muse: the real model's lm head is untied from the embeddings.
    # granite: the real models ARE tied, but a tied byte-vocab fixture locks
    # greedy argmax onto the input's last token (embedding self-similarity
    # survives any residual perturbation — even residual_scale 0), which
    # made the scalar-differential test vacuous. A random untied head makes
    # logits direction-sensitive; the tied layout is covered at real-model
    # certification.
    tensors.append(("output.weight", [N_EMBD, N_VOCAB],
                    tensor_data(N_EMBD * N_VOCAB)))

if ESERIES_PLE:
    width = ESERIES_PLE * N_LAYER
    tensors += [
        ("per_layer_token_embd.weight", [width, N_VOCAB],
         tensor_data(width * N_VOCAB)),
        ("per_layer_model_proj.weight", [N_EMBD, width],
         tensor_data(N_EMBD * width)),
        ("per_layer_proj_norm.weight", [ESERIES_PLE], ones(ESERIES_PLE)),
    ]

if ARCH == "phi3":
    # phi3 fuses Q/K/V into attn_qkv and gate/up into ffn_up (gate rows
    # first), and ships LongRoPE: two per-frequency factor sets, chosen by
    # context, and an attention factor on the rotation. The factors are not
    # identity (as the real short factors are not), so a layer that ropes
    # without them is visible in the logits.
    fused = []
    by = {t[0]: t for t in tensors}
    for i in range(N_LAYER):
        q, k, v = (by.pop(f"blk.{i}.attn_{x}.weight") for x in "qkv")
        g, u = by.pop(f"blk.{i}.ffn_gate.weight"), by.pop(f"blk.{i}.ffn_up.weight")
        fused += [(f"blk.{i}.attn_qkv.weight", [N_EMBD, q[1][1] + k[1][1] + v[1][1]], q[2] + k[2] + v[2]),
                  (f"blk.{i}.ffn_up.weight", [N_EMBD, 2 * g[1][1]], g[2] + u[2])]
    tensors = [t for t in tensors if t[0] in by] + fused
    half = (N_EMBD // N_HEAD) // 2
    tensors += [
        ("rope_factors_short.weight", [half],
         struct.pack(f"<{half}f", *[1.0 + 0.75 * j / half for j in range(half)])),
        ("rope_factors_long.weight", [half],
         struct.pack(f"<{half}f", *[2.0 + 3.0 * j / half for j in range(half)])),
    ]

meta_kvs = [
    ks("general.architecture", ARCH),
    ku(f"{ARCH}.block_count", N_LAYER + MTP_LAYERS),
    ku(f"{ARCH}.context_length", CTX_LEN),
    ku(f"{ARCH}.embedding_length", N_EMBD),
    (kau(f"{ARCH}.feed_forward_length",
                [0 if ("mlp", l) in DECLARE_REMOVED else N_FF
                 for l in range(N_LAYER + MTP_LAYERS)])
     if any(p == "mlp" for p, _ in DECLARE_REMOVED) else
     kau(f"{ARCH}.feed_forward_length", FFN_WIDTHS) if FFN_WIDTHS
     else ku(f"{ARCH}.feed_forward_length", N_FF)),
    (kau(f"{ARCH}.attention.head_count",
                [0 if ("attn", l) in DECLARE_REMOVED else N_HEAD
                 for l in range(N_LAYER + MTP_LAYERS)])
     if any(p == "attn" for p, _ in DECLARE_REMOVED) else
     ku(f"{ARCH}.attention.head_count", N_HEAD)),
    # G4HETERO publishes head_count_kv as a per-layer ARRAY below instead
    *([] if G4HETERO else
      [kau(f"{ARCH}.attention.head_count_kv",
                  [0 if ("attn", l) in DECLARE_REMOVED else N_KV
                   for l in range(N_LAYER + MTP_LAYERS)])
       if any(p == "attn" for p, _ in DECLARE_REMOVED) else
       ku(f"{ARCH}.attention.head_count_kv", N_KV)]),
    kf(f"{ARCH}.attention.layer_norm_rms_epsilon", 1e-5),
    kf(f"{ARCH}.rope.freq_base", 500000.0 if KVIST_SHAPE else 10000.0),
    ks("tokenizer.ggml.model", "gpt2" if BPE_PRE is not None else "llama"),
    kas("tokenizer.ggml.tokens", VOCAB),
    kaf("tokenizer.ggml.scores", [0.0] * N_VOCAB),
    kai("tokenizer.ggml.token_type", TTYPE),
    ku("tokenizer.ggml.bos_token_id", 1),
    ku("tokenizer.ggml.eos_token_id", VOCAB.index(EOS_TOKEN) if EOS_TOKEN else 2),
    kb("tokenizer.ggml.add_bos_token", True),
]
if ARCH == "deepseek2":
    meta_kvs += [
        ku(f"{ARCH}.attention.key_length", MLA_NOPE + MLA_ROPE),
        ku(f"{ARCH}.attention.value_length", MLA_V),
        ku(f"{ARCH}.attention.kv_lora_rank", MLA_R),
        ku(f"{ARCH}.rope.dimension_count", MLA_ROPE),
        ks(f"{ARCH}.rope.scaling.type", "yarn"),
        kf(f"{ARCH}.rope.scaling.factor", 40.0),
        ku(f"{ARCH}.rope.scaling.original_context_length", 64),
        kf(f"{ARCH}.rope.scaling.yarn_log_multiplier", 0.0707),
    ]
    if DS2_MOE:
        meta_kvs += [
            ku(f"{ARCH}.expert_count", DS2_EXP), ku(f"{ARCH}.expert_used_count", DS2_USED),
            ku(f"{ARCH}.expert_feed_forward_length", DS2_FF_EXP),
            ku(f"{ARCH}.expert_shared_count", 1), ku(f"{ARCH}.leading_dense_block_count", 1),
            kf(f"{ARCH}.expert_weights_scale", 1.0), kb(f"{ARCH}.expert_weights_norm", False),
            ku(f"{ARCH}.expert_gating_func", 1),
        ]
elif HEAD_DIM and not (ESERIES_SHARED_KV or ESERIES_PLE):   # the E-series branch publishes its own
    meta_kvs += [
        ku(f"{ARCH}.attention.key_length", HEAD_DIM),
        ku(f"{ARCH}.attention.value_length", HEAD_DIM),
        ku(f"{ARCH}.rope.dimension_count", ROPE_DIM or HEAD_DIM),
    ]
elif ROPE_DIM:
    meta_kvs.append(ku(f"{ARCH}.rope.dimension_count", ROPE_DIM))
if LICENSE:
    meta_kvs.append(ks("general.license", LICENSE))
if POOLING is not None:
    meta_kvs.append(ku(f"{ARCH}.pooling_type", POOLING))
if PRISM_HADAMARD:
    meta_kvs += [ku("prism.hadamard.version", 2),
                 ku("prism.hadamard.block_size", 64),
                 ks("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard"),
                 kas("prism.hadamard.weight_names", ["blk.0.attn_q.weight"])]
if SAMPLING:
    meta_kvs += [kf("general.sampling.temp", float(SAMPLING[0])),
                 kf("general.sampling.top_p", float(SAMPLING[1])),
                 ki("general.sampling.top_k", int(SAMPLING[2]))]
    if len(SAMPLING) > 3:
        meta_kvs.append(kf("general.sampling.min_p", float(SAMPLING[3])))
if ADD_EOS:
    meta_kvs.append(kb("tokenizer.ggml.add_eos_token", True))
if BPE_PRE is not None:
    meta_kvs += [ks("tokenizer.ggml.pre", BPE_PRE),
                 kas("tokenizer.ggml.merges", [])]
if CHAT_TEMPLATE is not None:
    meta_kvs.append(ks("tokenizer.chat_template", CHAT_TEMPLATE))
if YARN_FACTOR is not None:
    meta_kvs += [
        ks(f"{ARCH}.rope.scaling.type", "yarn"),
        kf(f"{ARCH}.rope.scaling.factor", YARN_FACTOR),
        ku(f"{ARCH}.rope.scaling.original_context_length", YARN_ORIG_CTX),
    ]
    if YARN_BETAS is not None:
        meta_kvs += [kf(f"{ARCH}.rope.scaling.yarn_beta_fast", YARN_BETAS[0]),
                     kf(f"{ARCH}.rope.scaling.yarn_beta_slow", YARN_BETAS[1])]
    if YARN_ATTN is not None:
        meta_kvs.append(kf(f"{ARCH}.rope.scaling.yarn_attn_factor", YARN_ATTN))
if ESERIES_SHARED_KV or ESERIES_PLE:
    # every third layer is a full-attention layer, the rest slide
    # (--head-dim widens every layer's heads, sliding and full alike)
    pattern = [(i % 3) != 2 for i in range(N_LAYER)]
    ehd = HEAD_DIM or N_EMBD // N_HEAD
    meta_kvs += [
        ku(f"{ARCH}.attention.key_length", ehd),
        ku(f"{ARCH}.attention.value_length", ehd),
        ku(f"{ARCH}.attention.key_length_swa", ehd),
        ku(f"{ARCH}.attention.sliding_window", 32),
        kab(f"{ARCH}.attention.sliding_window_pattern", pattern),
        ku(f"{ARCH}.rope.dimension_count", ROPE_DIM or ehd),
        kf(f"{ARCH}.final_logit_softcapping", 30.0),
    ]
# (--head-dim publishes these keys itself, above)
if ARCH == "gemma4" and not (ESERIES_SHARED_KV or ESERIES_PLE or G4HETERO or HEAD_DIM):
    # gemma4's loader defaults attention.key_length to 512 when the key is
    # absent, because every official gemma-4 export publishes it. This
    # generator did not, so a plain `--arch gemma4` fixture declared a
    # geometry (4 heads x 512 = 2048) that its own attn_output tensor
    # ([64,64]) contradicted, and the loader refused it:
    #
    #   error: tensor attn_output in blk.0 has shape [64,64],
    #          expected [2048,>=64] for this model geometry
    #
    # So dense gemma4 had no working fixture at all — and because BOTH the
    # CPU and GPU arms failed identically, a cpu-vs-metal `cmp` of their
    # (empty) output passed. The --eseries and --gemma4-hetero branches below
    # publish these keys already, which is why only the plain arch was dark.
    meta_kvs += [
        ku(f"{ARCH}.attention.key_length", N_EMBD // N_HEAD),
        ku(f"{ARCH}.attention.value_length", N_EMBD // N_HEAD),
        ku(f"{ARCH}.attention.key_length_swa", N_EMBD // N_HEAD),
        ku(f"{ARCH}.rope.dimension_count", N_EMBD // N_HEAD),
    ]
if G4HETERO:
    pattern = [g4_swa(i) for i in range(N_LAYER)]
    meta_kvs += [
        # every gemma-4 export carries both E-series keys; the dense 12B/26B/
        # 31B files publish them with value 0 (only a non-zero value makes a
        # file E-series, and a loader or writer keying on presence is wrong)
        ku(f"{ARCH}.embedding_length_per_layer_input", 0),
        ku(f"{ARCH}.attention.shared_kv_layers", 0),
        ku(f"{ARCH}.attention.key_length", 32),
        ku(f"{ARCH}.attention.key_length_swa", 16),
        kau(f"{ARCH}.attention.head_count_kv",
                   [g4_kv(i) for i in range(N_LAYER)]),
        ku(f"{ARCH}.attention.sliding_window", 32),
        kab(f"{ARCH}.attention.sliding_window_pattern", pattern),
        ku(f"{ARCH}.rope.dimension_count", 32),
        ku(f"{ARCH}.rope.dimension_count_swa", 16),
        kf(f"{ARCH}.final_logit_softcapping", 30.0),
    ]
if GRANITE:
    # same keys and code paths as the real exports, but fixture-sane
    # magnitudes: the real muP values (embedding x12, attention x0.0078)
    # collapse a 64-dim random model into single-token degeneracy, which
    # made the residual-scale differential test vacuously pass-or-fail
    meta_kvs += [
        kf(f"{ARCH}.embedding_scale", 2.0),
        kf(f"{ARCH}.attention.scale", 0.25),
        kf(f"{ARCH}.residual_scale", GRANITE_RESID),
        kf(f"{ARCH}.logit_scale", 16.0),
    ]
if K2H_GROUPS:
    meta_kvs.append(ku(f"{ARCH}.attention.group_norm_groups",
                       K2H_DECLARE if K2H_DECLARE is not None else K2H_GROUPS))
if SPARK:
    meta_kvs += [
        ku(f"{ARCH}.attention.key_length", SPARK_HD),
        ku(f"{ARCH}.attention.value_length", SPARK_HD),
        ku(f"{ARCH}.rope.dimension_count", 8),
        ku(f"{ARCH}.rope.dimension_count_swa", SPARK_HD),
        kf(f"{ARCH}.rope.freq_base_swa", 10000.0),
        # short enough that a test prompt crosses it, so the pattern decides
        # which layers see the whole context
        ku(f"{ARCH}.attention.sliding_window", 4),
        kab(f"{ARCH}.attention.sliding_window_pattern",
            [spark_swa(i) for i in range(N_LAYER)]),
    ]
if MUSE:
    meta_kvs += [
        ku(f"{ARCH}.attention.key_length", MUSE_HD),
        ku(f"{ARCH}.attention.value_length", MUSE_HD),
        ku(f"{ARCH}.rope.dimension_count", MUSE_HD),
        ku(f"{ARCH}.attention.sliding_window", 32),
        kab(f"{ARCH}.attention.sliding_window_pattern",
                    [muse_swa(i) for i in range(N_LAYER)]),
        kf(f"{ARCH}.logit_scale", 0.19611613513818404 if KVIST_SHAPE else 0.5),
        kf(f"{ARCH}.final_logit_softcapping", 20.0 if KVIST_SHAPE else 30.0),
    ]
    if MUSE_SWA_BASE is not None:
        meta_kvs.append(kf(f"{ARCH}.rope.freq_base_swa",
                           (500000.0 if KVIST_SHAPE else 10000.0) if MUSE_SWA_BASE == "main" else MUSE_SWA_BASE))
    if MUSE_VOCAB_SIZE is not None:
        meta_kvs.append(ku(f"{ARCH}.vocab_size", N_VOCAB if MUSE_VOCAB_SIZE == "actual" else MUSE_VOCAB_SIZE))
if ESERIES_SHARED_KV:
    meta_kvs.append(
        ku(f"{ARCH}.attention.shared_kv_layers", ESERIES_SHARED_KV))
if ESERIES_PLE:
    meta_kvs.append(
        ku(f"{ARCH}.embedding_length_per_layer_input", ESERIES_PLE))
if APERTUS in ("LAYERS", "WIDE"):
    # raw values, as the file stores them (the loader applies softplus):
    # layer 0's alpha_n of 0.003 becomes beta + 0.695, layer 1's 2.5 stays
    # near itself; the betas and alpha_p differ by layer too. eps is the
    # published -1e-6, except WIDE's layer 1 (-0.002, with a raw alpha_n of
    # 0.4 so the jump at 0 stays small against the finite difference's steps)
    _wide = APERTUS == "WIDE"
    _an = [0.003, 0.4 if _wide else 2.5, 0.4, 1.2]
    _ap = [0.8, 3.0, 0.2, 1.5]
    _b = [0.5, 0.35, 0.6, 0.45]
    _eps = [-1e-6, -0.002 if _wide else -1e-6, -1e-6, -1e-6]
    meta_kvs += [
        kaf("xielu.alpha_n", [_an[i % 4] for i in range(N_LAYER)]),
        kaf("xielu.alpha_p", [_ap[i % 4] for i in range(N_LAYER)]),
        kaf("xielu.beta", [_b[i % 4] for i in range(N_LAYER)]),
        kaf("xielu.eps", [_eps[i % 4] for i in range(N_LAYER)]),
    ]
elif APERTUS:
    _id = APERTUS == "IDENT"
    meta_kvs += [
        kf("xielu.alpha_n", 0.0 if _id else 0.8),
        kf("xielu.alpha_p", 0.0 if _id else 0.8),
        kf("xielu.beta",    1.0 if _id else 0.5),
        kf("xielu.eps",     -1e-6),
    ]
if ATTN_NOPE_STEP:
    meta_kvs += [
        ku(f"{ARCH}.attention.no_rope_layer_step", ATTN_NOPE_STEP),
        ku(f"{ARCH}.attention.attn_temp_floor_scale", ATTN_TEMP_FLOOR),
        kf(f"{ARCH}.attention.attn_temp_scale", ATTN_TEMP_SCALE),
        kf(f"{ARCH}.attention.attn_temp_offset", 1.0),
    ]
if MISTRAL3_ROPE:
    _b, _o, _f, _lm = MISTRAL3_ROPE
    meta_kvs += [
        ks(f"{ARCH}.rope.scaling.type", "yarn"),
        kf(f"{ARCH}.rope.scaling.factor", _f),
        ku(f"{ARCH}.rope.scaling.original_context_length", _o),
        *([kf(f"{ARCH}.rope.scaling.yarn_log_multiplier", _lm)] if _lm else []),
        *([kf(f"{ARCH}.attention.temperature_scale", _b)] if _b else []),
    ]
if ARCH == "phi3":
    meta_kvs += [
        ku(f"{ARCH}.rope.scaling.original_context_length", LONGROPE_ORIG),
        kf(f"{ARCH}.rope.scaling.attn_factor", 1.19),
        ku(f"{ARCH}.rope.dimension_count", N_EMBD // N_HEAD),
    ]
if ROPE_LOCAL_BASE is not None:
    meta_kvs.append(kf(f"{ARCH}.rope.local.freq_base", ROPE_LOCAL_BASE))
if ROPE_SWA_BASE is not None:
    meta_kvs.append(kf(f"{ARCH}.rope.freq_base_swa", ROPE_SWA_BASE))
if SWA_WINDOW_ONLY:
    meta_kvs.append(ku(f"{ARCH}.attention.sliding_window", SWA_WINDOW_ONLY))
if SWA_WINDOW:
    meta_kvs += [
        ku(f"{ARCH}.attention.sliding_window", SWA_WINDOW),
        ku(f"{ARCH}.attention.sliding_window_pattern", SWA_PATTERN or 2),
    ]
if MTP_LAYERS:
    meta_kvs.append(ku(f"{ARCH}.nextn_predict_layers", MTP_LAYERS))
if AGENT_PROFILE:
    meta_kvs += [
        ku("gridcore.agent.protocol_version", 1),
        ku("gridcore.agent.tokenizer_version", 1),
        ks("gridcore.agent.schema_id", "gridcore.agent.action.v1"),
        ks("gridcore.agent.schema_digest", AGENT_DIGEST),
        kas("gridcore.agent.required_features", AGENT_FEATURES),
    ]
if SUPPRESS_ALL_BUT_EOS:
    # every token except </s> is suppressed: greedy generation must emit EOS
    # immediately, so a completion prints only the echoed prompt
    meta_kvs.append(kai("tokenizer.ggml.suppress_tokens",
                               [i for i in range(N_VOCAB) if i != 2]))
if OMIT_HEAD_KEYS:
    # each entry starts with its key: a u64 length, then the bytes
    def _key(kv): return kv[8:8 + struct.unpack("<Q", kv[:8])[0]].decode()
    _omit = (".attention.key_length", ".attention.value_length", ".attention.key_length_swa")
    meta_kvs = [kv for kv in meta_kvs if not _key(kv).endswith(_omit)]
if STABLELM:
    def _kname(kv): return kv[8:8 + struct.unpack("<Q", kv[:8])[0]].decode()
    meta_kvs = [kv for kv in meta_kvs if not _kname(kv).endswith(".attention.layer_norm_rms_epsilon")]
    meta_kvs += [kf(f"{ARCH}.attention.layer_norm_epsilon", 1e-5), kb(f"{ARCH}.use_parallel_residual", True)]
    # each bias right after its weight, as the published file orders them (a layer's tensors together, the output
    # norm's before the first layer: a partial device split needs that)
    _sl = []
    for _t in tensors:
        _n, _d = _t[0], _t[1]
        _sl.append(_t)
        if _n.endswith(("attn_norm.weight", "ffn_norm.weight")) or _n == "output_norm.weight":
            _sl.append((_n[:-len("weight")] + "bias", [_d[0]], tensor_data(_d[0], 0.5)))
        elif _n.endswith(("attn_q.weight", "attn_k.weight", "attn_v.weight")):
            _sl.append((_n[:-len("weight")] + "bias", [_d[1]], tensor_data(_d[1], 0.5)))
    tensors = _sl
meta = b"".join(meta_kvs)

# ---------------------------------------------------------------- quantization
GGML_F32, GGML_F16, GGML_Q8_0, GGML_IQ2_XXS, GGML_BF16 = 0, 1, 8, 16, 30


def q8_0_row(vals):
    """One row of floats -> ggml q8_0 blocks (f16 scale + 32 int8 per 32)."""
    out = bytearray()
    for b in range(0, len(vals), 32):
        blk = vals[b:b + 32]
        amax = max(abs(v) for v in blk)
        d = amax / 127.0
        inv = (1.0 / d) if d else 0.0
        out += struct.pack("<e", d)
        for v in blk:
            q = int(round(v * inv))
            out.append(struct.pack("<b", -128 if q < -128 else 127 if q > 127 else q)[0])
    return bytes(out)


def bf16_data(data):
    """F32 bytes -> GGML BF16 (the high 16 bits of each stored float)."""
    words = struct.unpack(f"<{len(data) // 4}I", data)
    return struct.pack(f"<{len(words)}H", *(word >> 16 for word in words))


def f16_data(data):
    """F32 bytes -> IEEE half, at any row width: the runner's quantizer
    writes no type for a row that is not a whole 32-block, and converters
    that do write F16 there are what reach a kernel's scalar tail."""
    vals = struct.unpack(f"<{len(data) // 4}f", data)
    return struct.pack(f"<{len(vals)}e", *vals)


# NVIDIA FP4 is TWO-LEVEL: a UE4M3 scale per 16 elements inside the block AND
# a per-tensor F32 companion `<base>.scale` beside the weight (ModelOpt export
# convention; llama.cpp applies the companion in the compute graph). A fixture
# in this format is what proves the loader applies the companion: the same
# LCG data written as `nvfp4-dequant` (F32 holding block-decode x companion)
# must score identically, and a runner that skips the companion is off by 1/ts.
GGML_NVFP4 = 40
NVFP4_TS = 2.0 ** -8            # the companion scale every NVFP4 tensor carries
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_UE4M3 = sorted({(m * 2.0 ** -9) for m in range(8)} |
                {((1.0 + m / 8.0) * 2.0 ** (e - 7)) for e in range(1, 16) for m in range(8)})


def ue4m3_byte(v):
    """Encode v as the UE4M3 byte that decodes to it (v must be representable)."""
    if v == 0.0:
        return 0
    for e in range(0, 16):
        for m in range(8):
            d = (m * 2.0 ** -9) if e == 0 else ((1.0 + m / 8.0) * 2.0 ** (e - 7))
            if d == v:
                return (e << 3) | m
    raise ValueError(v)


def ue4m3_value(b):
    if b == 0 or b == 0x7F: return 0.0
    e, m = (b >> 3) & 0xF, b & 0x7
    return m * 2.0 ** -9 if e == 0 else (1.0 + m / 8.0) * 2.0 ** (e - 7)


def nvfp4_encode_row(vals, ts, fork40=False):
    """One row -> NVFP4 blocks (4 UE4M3 sub-block scales + 32 nibble bytes per
    64), the values understood as code * sub-scale * ts. fork40 writes the
    layout a third-party quantizer ships under the same type id: the four
    sub-block scales as fp16 (8 bytes) before the 32 nibble bytes, 40 per
    block, which the runner must refuse rather than decode as ggml's 36."""
    out = bytearray()
    for b in range(0, len(vals), 64):
        blk = vals[b:b + 64]
        scales, nibbles = [], []
        for sb in range(4):
            sub = blk[sb * 16:(sb + 1) * 16]
            amax = max(abs(v) for v in sub) / ts
            d = 0.0 if amax == 0.0 else min(x for x in _UE4M3 if x > 0 and x * 6.0 >= amax)
            scales.append(ue4m3_byte(d))
            codes = []
            for v in sub:
                q = 0.0 if d == 0.0 else abs(v) / (ts * d)
                k = min(range(8), key=lambda i: abs(E2M1[i] - q))
                codes.append(k | (8 if v < 0 and k else 0))
            nibbles += [codes[j] | (codes[j + 8] << 4) for j in range(8)]
        if fork40:
            out += b"".join(struct.pack("<e", ue4m3_value(sc)) for sc in scales) + bytes(nibbles)
        else:
            out += bytes(scales) + bytes(nibbles)
    return bytes(out)


def nvfp4_decode_row(raw, n, ts):
    """Mirror of the runner's dq_nvfp4 with the companion folded in."""
    vals = []
    for b in range(n // 64):
        blk = raw[b * 36:(b + 1) * 36]
        for sb in range(4):
            x = blk[sb]
            if x == 0 or x == 0x7F:
                d = 0.0
            else:
                e, m = (x >> 3) & 0xF, x & 7
                d = (m * 2.0 ** -9) if e == 0 else ((1.0 + m / 8.0) * 2.0 ** (e - 7))
            q = blk[4 + sb * 8:4 + sb * 8 + 8]
            lo = [E2M1[c & 7] * (-1.0 if c & 8 else 1.0) * d * ts for c in (x & 0xF for x in q)]
            hi = [E2M1[c & 7] * (-1.0 if c & 8 else 1.0) * d * ts for c in (x >> 4 for x in q)]
            vals += lo + hi
    return vals


_companions = []


def quantize(name, ne, data):
    """(type, data) for one tensor under QUANT.

    Only the 2-D matmul weights are converted, and only when the row length is
    a whole number of blocks. token_embd stays F32 deliberately: this fixture
    exists to reach the quantized MATVEC kernels, and the fixture arch ties the
    lm head to the embedding, so quantizing it would drag the embedding-lookup
    dequant into a gate that is not about it. Norms are 1-D and never eligible.
    """
    if name == GPU_UNSUPPORTED:
        if len(ne) != 2 or ne[0] % 256:
            sys.exit(f"--gpu-unsupported tensor {name!r} needs 256-wide rows")
        # A zero-scale IQ2_XXS block dequantizes to exact zero regardless of
        # its codebook indices. 66 bytes per 256 values: f16 scale + 32 u16.
        return GGML_IQ2_XXS, bytes((ne[0] // 256) * ne[1] * 66)
    if QUANT is None or len(ne) != 2 or name == "token_embd.weight":
        return GGML_F32, data
    if QUANT in CODEBOOK:
        # Random grid indices, signs and sub-block scales under an f16 block
        # scale: every bit pattern of these blocks decodes (each index field
        # addresses its whole grid), so the file reaches the codebook kernels
        # with no external quantizer. The scale follows the block's float
        # absmax, keeping the fixture's weight magnitude to within a few times.
        if ne[0] % 256:
            return GGML_F32, data
        ttype, bs = CODEBOOK[QUANT]
        vals = struct.unpack(f"<{len(data) // 4}f", data)
        rng = random.Random(name)
        return ttype, b"".join(
            struct.pack("<e", max(abs(v) for v in vals[b:b + 256]) / 128) +
            rng.randbytes(bs - 2) for b in range(0, len(vals), 256))
    if QUANT in ("iq1_s", "iq1_m", "q2_k", "iq4_xs"):
        if ne[0] % 256:
            return GGML_F32, data
        vals = struct.unpack(f"<{len(data) // 4}f", data)
        rows = [vals[r * ne[0]:(r + 1) * ne[0]] for r in range(ne[1])]
        if QUANT == "q2_k":
            return T_Q2_K, b"".join(q2_k_row(r) for r in rows)
        if QUANT == "iq4_xs":
            return T_IQ4_XS, b"".join(iq4_xs_row(r) for r in rows)
        rng = random.Random(name)
        if QUANT == "iq1_s":
            return T_IQ1_S, b"".join(iq1_s_row(r, rng) for r in rows)
        return T_IQ1_M, b"".join(iq1_m_row(r, rng) for r in rows)
    if QUANT == "q2_0":
        # 64-value blocks of an fp16 d and 16 bytes of 2-bit codes, value (code - 1) * d: random codes under the
        # block's absmax / 2 keep the decoded magnitudes within the original range.
        if ne[0] % 64:
            return GGML_F32, data
        vals = struct.unpack(f"<{len(data) // 4}f", data)
        rng = random.Random(name)
        return T_Q2_0, b"".join(struct.pack("<e", max(abs(v) for v in vals[b:b + 64]) / 2) + rng.randbytes(16)
                            for b in range(0, len(vals), 64))
    if QUANT in ("q4_1", "q5_0"):
        if ne[0] % 32:
            return GGML_F32, data
        vals = struct.unpack(f"<{len(data) // 4}f", data)
        rows = [vals[r * ne[0]:(r + 1) * ne[0]] for r in range(ne[1])]
        if QUANT == "q4_1":
            return T_Q4_1, b"".join(q4_1_row(r) for r in rows)
        return T_Q5_0, b"".join(q5_0_row(r) for r in rows)
    if QUANT == "bf16":
        return GGML_BF16, bf16_data(data)
    if QUANT == "f16":
        return GGML_F16, f16_data(data)
    if QUANT in ("nvfp4", "nvfp4-dequant", "nvfp4-fork40"):
        if ne[0] % 64:
            return GGML_F32, data
        vals = struct.unpack(f"<{len(data) // 4}f", data)
        rows = [nvfp4_encode_row(vals[r * ne[0]:(r + 1) * ne[0]], NVFP4_TS, QUANT == "nvfp4-fork40")
                for r in range(ne[1])]
        if QUANT == "nvfp4-dequant":
            flat = [v for r in rows for v in nvfp4_decode_row(r, ne[0], NVFP4_TS)]
            return GGML_F32, struct.pack(f"<{len(flat)}f", *flat)
        base = name[:-len(".weight")]
        _companions.append((base + ".scale", [1], struct.pack("<f", NVFP4_TS), GGML_F32))
        return GGML_NVFP4, b"".join(rows)
    if ne[0] % 32:
        return GGML_F32, data
    vals = struct.unpack(f"<{len(data) // 4}f", data)
    rows = [vals[r * ne[0]:(r + 1) * ne[0]] for r in range(ne[1])]
    return GGML_Q8_0, b"".join(q8_0_row(r) for r in rows)


if SCALE_TENSOR:
    hit = [t for t in tensors if t[0] == SCALE_TENSOR[0]]
    if len(hit) != 1:
        sys.exit(f"--scale-tensor {SCALE_TENSOR[0]!r} names {len(hit)} tensors")
    tensors = [(n, ne, struct.pack(f"<{len(d) // 4}f",
                                   *(v * SCALE_TENSOR[1] for v in struct.unpack(f"<{len(d) // 4}f", d))))
               if n == SCALE_TENSOR[0] else (n, ne, d) for n, ne, d in tensors]

_typed = []
for name, ne, data in tensors:
    ttype, data = quantize(name, ne, data)
    _typed.append((name, ne, data, ttype))
_typed += _companions
if QUANT in ("nvfp4", "nvfp4-fork40") and not any(
        t[3] == GGML_NVFP4 for t in _typed):
    sys.exit("--quant nvfp4 produced no NVFP4 tensor")
tensors = _typed
if ALPHA_ORDER:
    tensors = sorted(tensors, key=lambda t: t[0])
for _name in EXTRA_TAIL:
    tensors.append((_name, [4], struct.pack("<4f", 0.0, 0.0, 0.0, 0.0), 0))   # F32
for _name in MOVE_LAST:
    if not any(t[0] == _name for t in tensors):
        sys.exit(f"--move-last {_name!r} names no tensor")
    tensors = [t for t in tensors if t[0] != _name] + [t for t in tensors if t[0] == _name]
if GPU_UNSUPPORTED and not any(t[0] == GPU_UNSUPPORTED for t in tensors):
    sys.exit(f"--gpu-unsupported tensor {GPU_UNSUPPORTED!r} was not generated")

header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(meta_kvs))

info = b""
offset = 0
for index, (name, ne, data, ttype) in enumerate(tensors):
    if index == 0 and ZERO_FIRST_DIM:
        ne = [0, *ne[1:]]
    info += s(name) + struct.pack("<I", len(ne))
    for d in ne:
        info += struct.pack("<Q", d)
    stored_offset = (2**64 - 16) if index == 0 and WRAP_FIRST_OFFSET else offset
    info += struct.pack("<IQ", ttype, stored_offset)
    offset += len(data)
    offset = (offset + 31) & ~31

head = header + meta + info
pad = (-len(head)) % 32

def _write_model(f):
    f.write(head + b"\0" * pad)
    for _, _, data, _ in tensors:
        f.write(data)
        f.write(b"\0" * ((-len(data)) % 32))


write_atomic(OUT, _write_model)

print(f"wrote {OUT}")
