#!/usr/bin/env python3
"""Generate LoRA-adapter fixtures against a make-test-model.py base (F32).

Writes, next to the given output prefix:
  <out>.adapter.gguf      rank-4 adapters on blk.0 attn_q + ffn_down, small
                          deterministic values (llama.cpp adapter naming:
                          blk.N.<proj>.weight.lora_a/_b, adapter.lora.alpha)
  <out>.zero.gguf         the same shapes with lora_b == 0 (a no-op adapter)
  <out>.merged.gguf       the BASE file with W += (alpha/r) * (B @ A) merged
                          into the targeted F32 tensors — the mathematical
                          reference the adapter run must approximate
  <out>.badshape.gguf     lora_a whose in-dim disagrees with the base (must
                          be refused, naming the tensor)
  <out>.extradim.gguf     lora_a with the expected first two axes plus an
                          extra third axis (must be refused)
  <out>.halfpair.gguf     lora_a without its lora_b (must be refused)
  <out>.dupside.gguf      two tensors naming the same lora_a slot (must be
                          refused: one of them would silently win)
  <out>.inf.gguf          the adapter with one lora_b value +inf, and
  <out>.nan.gguf          with one lora_a value NaN: both refused, naming
                          the tensor (R6.68.116)
  <out>.f16.gguf          the same adapter with F16 tensors — the format
                          llama.cpp's convert_lora_to_gguf emits, which the
                          loader must accept (converted to f32 at load)

Usage: make-test-lora.py <base.gguf> <out-prefix>

LORA_TARGETS=all puts the adapter on all seven dense projections of block 0;
LORA_TARGETS=qwen35 on a qwen35 (or clef) base puts it on the first Gated
DeltaNet layer's five projections (attn_qkv, attn_gate, ssm_beta, ssm_alpha,
ssm_out) and its FFN, and on the first full-attention layer's q/k/v/output.
LORA_TARGETS=mla on a deepseek2 base puts it on block 0's multi-head latent attention projections under their
own names (attn_q, attn_kv_a_mqa, attn_kv_b, attn_output) and its dense FFN.
LORA_TARGETS=mamba2 on a granitehybrid or nemotron_h base puts it on every projection of every block that has
it: the Mamba-2 blocks' ssm_in and ssm_out, the attention blocks' q/k/v/output, and the FFN.
LORA_TARGETS=nemochonk on a nemochonk base puts it on every trunk projection the engine hooks: each GDP block's
seven (attn_q, attn_k, attn_v, attn_gate, attn_output, ssm_alpha, ssm_beta), the MQA block's four, the dense FFN's
up/down and each MoE block's shared expert up/down (ffn_up_shexp, ffn_down_shexp); not the MTP block.
LORA_ARCH overrides the architecture the adapter declares (a qwen35 adapter
for a clef base is what llama.cpp's converter writes from the backbone).
"""
import io
import os
import struct
import sys

from gguf_fixture import kf, ks, read_header, write_atomic, write_gguf, T_F32, T_F16

BASE, OUT = sys.argv[1], sys.argv[2]
BASE_ARCH = "llama"
# LORA_ALPHA lets a test build two adapters that differ only in alpha
ALPHA = float(os.environ.get("LORA_ALPHA", "8.0"))
RANK = 4


_seed = 0x1234


def rnd():
    global _seed
    _seed = (_seed * 1103515245 + 12345) & 0x7FFFFFFF
    return (_seed / 0x7FFFFFFF - 0.5) * 0.2


# ---- read the base: header walk sufficient for F32 fixture tensors
def read_base(path):
    d = open(path, "rb").read()
    kv, directory, end = read_header(io.BytesIO(d))
    global BASE_ARCH
    arch = kv.get("general.architecture")
    if isinstance(arch, str):
        # the adapter must name the base's architecture (the loader
        # refuses a mismatch); granite and muse-glimmer fixtures are not llama
        BASE_ARCH = arch
    tens = [[name, dims, ttype, toff] for name, dims, ttype, toff in directory]
    if BASE_ARCH == "spark2_5":
        # spark2_5 fuses [Q rows | K rows | V rows] in attn_qkv; the loader slices it, and an adapter names the
        # slices attn_q / attn_k / attn_v: each a view of its rows (an F32 base's merged reference lands in them)
        hd = kv[f"{arch}.attention.key_length"]
        q_rows, kv_rows = kv[f"{arch}.attention.head_count"] * hd, kv[f"{arch}.attention.head_count_kv"] * hd
        for name, dims, ttype, toff in list(tens):
            if name.endswith(".attn_qkv.weight") and dims[1] == q_rows + 2 * kv_rows:
                pre, row = name[:-len("attn_qkv.weight")], dims[0] * 4
                tens += [[pre + "attn_q.weight", [dims[0], q_rows], ttype, toff],
                         [pre + "attn_k.weight", [dims[0], kv_rows], ttype, toff + q_rows * row],
                         [pre + "attn_v.weight", [dims[0], kv_rows], ttype, toff + (q_rows + kv_rows) * row]]
    data0 = (end + 31) & ~31
    return d, tens, data0


raw, tens, data0 = read_base(BASE)
Q35_SLOTS = ("attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "ssm_out")
# A model with the first attention removed may still have the first FFN.
# The full adapter below follows the individual projections in each block.
first_q = min((int(name.split(".")[1]) for name, *_ in tens
               if name.startswith("blk.") and name.endswith(".attn_q.weight")), default=0)
targets = {f"blk.{first_q}.attn_q.weight": None, "blk.0.ffn_down.weight": None}
# LORA_TARGETS=all puts the adapter (and so the merged reference) on every
# projection a backend hooks in block 0, so a device path is held to the
# definition at all seven sites and not only at the default two.
if os.environ.get("LORA_TARGETS") == "all":
    targets = {f"blk.0.{n}.weight": None
               for n in ("attn_q", "attn_k", "attn_v", "attn_output",
                         "ffn_gate", "ffn_up", "ffn_down")}
if os.environ.get("LORA_TARGETS") == "qwen35":
    present = {t[0] for t in tens}
    blocks = sorted({int(n.split(".")[1]) for n in present if n.startswith("blk.")})
    dn = next(b for b in blocks if f"blk.{b}.attn_qkv.weight" in present)
    fa = next(b for b in blocks if f"blk.{b}.attn_q.weight" in present)
    # the block's dense FFN where it has one (a qwen35moe block routes experts)
    targets = {f"blk.{dn}.{n}.weight": None
               for n in Q35_SLOTS + ("ffn_gate", "ffn_up", "ffn_down")
               if n in Q35_SLOTS or f"blk.{dn}.{n}.weight" in present}
    targets.update({f"blk.{fa}.{n}.weight": None
                    for n in ("attn_q", "attn_k", "attn_v", "attn_output")})
if os.environ.get("LORA_TARGETS") == "mla":
    targets = {f"blk.0.{n}.weight": None
               for n in ("attn_q", "attn_kv_a_mqa", "attn_kv_b", "attn_output",
                         "ffn_gate", "ffn_up", "ffn_down")}
if os.environ.get("LORA_TARGETS") == "mamba2":
    present = {t[0] for t in tens}
    targets = {n: None for n in sorted(present) if n.startswith("blk.") and n.rsplit(".", 2)[-2] in
               ("ssm_in", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
               and n.endswith(".weight")}
if os.environ.get("LORA_TARGETS") == "lfm2":
    # every lfm2 block's own projections: a convolution block's shortconv.in_proj and shortconv.out_proj, an
    # attention block's q/k/v/output, every dense FFN (an lfm2moe block's routed experts carry none)
    present = {t[0] for t in tens}
    targets = {n: None for n in sorted(present) if n.startswith("blk.") and n.endswith(".weight") and
               (n.split(".", 2)[2][:-len(".weight")] in ("shortconv.in_proj", "shortconv.out_proj") or
                n.rsplit(".", 2)[-2] in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up",
                                         "ffn_down"))}
if os.environ.get("LORA_TARGETS") == "nemochonk":
    # every trunk block's hooked projections: a GDP block's attn_q/k/v, attn_gate, attn_output, ssm_alpha, ssm_beta;
    # an MQA block's attn_q/k/v/output; a dense FFN's up/down; a MoE block's shared expert up/down. The MTP block
    # (the one carrying nextn.*) has none
    present = {t[0] for t in tens}
    mtp = {n.split(".")[1] for n in present if n.startswith("blk.") and ".nextn." in n}
    targets = {n: None for n in sorted(present) if n.startswith("blk.") and n.endswith(".weight") and
               len(n.split(".")) == 4 and n.split(".")[1] not in mtp and   # blk.N.<proj>.weight, not the indexer's
               n.rsplit(".", 2)[-2] in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ssm_alpha",
                                        "ssm_beta", "ffn_up", "ffn_down", "ffn_up_shexp", "ffn_down_shexp")}
targets_f32 = True
for name, dims, ttype, toff in tens:
    if name in targets:
        targets[name] = (dims, toff)
        if ttype != T_F32:
            targets_f32 = False   # quantized base: adapters still written,
                                  # the merged F32 reference is skipped
# a sparse-MoE base has no dense FFN tensors: its adapter is attention-only
# (R17.3), so a default target the base lacks is dropped, not refused --
# but attn_q, the one every base carries, must be there
# LORA_ONLY=<proj> targets that one projection of block 0 alone (a test of
# what a loader does with a single name, hooked or not); LORA_ONLY=blk.<N>.<proj>
# names the block too (a projection block 0 lacks: a hybrid's attention block)
if os.environ.get("LORA_ONLY"):
    o = os.environ["LORA_ONLY"]
    only = f"{o}.weight" if o.startswith("blk.") else f"blk.0.{o}.weight"
    targets = {only: next(((t[1], t[3]) for t in tens if t[0] == only), None)}
    assert targets[only], f"base lacks {only}"
    targets_f32 = next(t[2] for t in tens if t[0] == only) == T_F32
if os.environ.get("LORA_TARGETS") in ("qwen35", "mla", "mamba2", "lfm2", "nemochonk") or os.environ.get("LORA_ONLY"):
    missing = [k for k, v in targets.items() if not v]
    assert not missing, f"base lacks {missing}"
else:
    assert any(v for k, v in targets.items() if k.endswith(".attn_q.weight")), "base lacks an attn_q"
targets = {k: v for k, v in targets.items() if v}
ANCHOR = next(iter(targets))   # the hostile variants' tensor


def pack_f(vals):
    return struct.pack("<%df" % len(vals), *vals)


# LORA_RENAME=OLD=NEW writes the adapter of the base's OLD projection under NEW (a loader's refusal of a name the
# model does not take, e.g. lfm2's blk.0.shortconv.in_proj written as blk.0.ssm_in)
RENAME = dict([os.environ["LORA_RENAME"].split("=", 1)]) if os.environ.get("LORA_RENAME") else {}


def adapter_tensors(zero_b):
    out = []
    for name, (dims, _) in targets.items():
        nin, nout = dims[0], dims[1]
        a = [rnd() for _ in range(RANK * nin)]
        b = [0.0 if zero_b else rnd() for _ in range(nout * RANK)]
        base = name[:-len(".weight")]
        base = RENAME.get(base, base)
        out.append((f"{base}.weight.lora_a", [nin, RANK], pack_f(a)))
        out.append((f"{base}.weight.lora_b", [RANK, nout], pack_f(b)))
    return out


meta = [ks("general.architecture", os.environ.get("LORA_ARCH", BASE_ARCH)),
        ks("general.type", "adapter"),
        ks("adapter.type", "lora"), kf("adapter.lora.alpha", ALPHA)]

_seed = 0x1234
adap = adapter_tensors(zero_b=False)
write_gguf(OUT + ".adapter.gguf", adap, meta)

_seed = 0x1234
write_gguf(OUT + ".zero.gguf", adapter_tensors(zero_b=True), meta)

# the F16 twin: identical values rounded to half precision, T_F16 tensors
f16 = [(n, d, struct.pack("<%de" % (len(p_) // 4),
                          *struct.unpack("<%df" % (len(p_) // 4), p_)), T_F16)
       for n, d, p_ in adap]
write_gguf(OUT + ".f16.gguf", f16, meta)


# one value that is not finite in the otherwise valid adapter: +inf in a
# lora_b, NaN in a lora_a (the first tensor of each side the list holds)
def poisoned(side, value):
    out, done = [], False
    for n, d, p_ in adap:
        if not done and n.endswith(".lora_" + side):
            vals = list(struct.unpack("<%df" % (len(p_) // 4), p_))
            vals[len(vals) // 2] = value
            p_, done = pack_f(vals), True
        out.append((n, d, p_))
    return out


write_gguf(OUT + ".inf.gguf", poisoned("b", float("inf")), meta)
write_gguf(OUT + ".nan.gguf", poisoned("a", float("nan")), meta)

# merged reference: base bytes with W += (alpha/r) * B @ A on the targets,
# using the SAME adapter values (same seed replay)
merged = bytearray(raw) if targets_f32 else None
_seed = 0x1234
for name, (dims, toff) in (targets.items() if targets_f32 else []):
    nin, nout = dims[0], dims[1]
    a = [rnd() for _ in range(RANK * nin)]     # a[k*nin + i]
    b = [rnd() for _ in range(nout * RANK)]    # b[j*RANK + k]
    scale = ALPHA / RANK
    base_off = data0 + toff
    for j in range(nout):
        row = base_off + j * nin * 4
        w = list(struct.unpack_from("<%df" % nin, merged, row))
        for i in range(nin):
            delta = 0.0
            for k in range(RANK):
                delta += b[j * RANK + k] * a[k * nin + i]
            w[i] += scale * delta
        struct.pack_into("<%df" % nin, merged, row, *w)
if targets_f32:
    write_atomic(OUT + ".merged.gguf", lambda f: f.write(merged))
    print(f"wrote {OUT}.merged.gguf")

# full-coverage adapter for the D3 gradient gate: rank-2 pairs on EVERY
# hooked slot of EVERY layer (attention q/k/v/output + ffn gate/up/down)
def all_target_dims():
    names = {}
    for name, dims, ttype, toff in tens:
        names[name] = dims
    n_layers = 1 + max(int(n.split(".")[1]) for n in names if n.startswith("blk."))
    slots = ["attn_q", "attn_k", "attn_v", "attn_output",
             "ffn_gate", "ffn_up", "ffn_down"]
    if BASE_ARCH in ("qwen35", "qwen35moe", "clef", "qwen4exp"):
        # hooked only on that backbone; afmoe's own attn_gate is not
        slots += list(Q35_SLOTS)
    if BASE_ARCH == "deepseek2":
        # multi-head latent attention's own projections (it has no attn_k or attn_v)
        slots += ["attn_kv_a_mqa", "attn_kv_b"]
    if BASE_ARCH in ("granitehybrid", "nemotron_h", "nemotron_h_moe"):
        # the Mamba-2 blocks' in_proj and out_proj
        slots += ["ssm_in", "ssm_out"]
    if BASE_ARCH in ("lfm2", "lfm2moe"):
        # the short-convolution blocks' in_proj and out_proj, under the file's names
        slots += ["shortconv.in_proj", "shortconv.out_proj"]
    out = []
    for l in range(n_layers):
        for sname in slots:
            key = f"blk.{l}.{sname}.weight"
            if key in names:
                out.append((key, names[key]))
    return out


_seed = 0x7777
full = []
FULL_RANK = 2
for name, dims in all_target_dims():
    nin, nout = dims[0], dims[1]
    a = [rnd() for _ in range(FULL_RANK * nin)]
    b = [rnd() for _ in range(nout * FULL_RANK)]
    base = name[:-len(".weight")]
    full.append((f"{base}.weight.lora_a", [nin, FULL_RANK], pack_f(a)))
    full.append((f"{base}.weight.lora_b", [FULL_RANK, nout], pack_f(b)))
write_gguf(OUT + ".full.gguf", full, meta)

# hostile variants
nin, nout = targets[ANCHOR][0][0], targets[ANCHOR][0][1]
AW = ANCHOR   # "blk.N.<proj>.weight"
bad = [(f"{AW}.lora_a", [nin + 2, RANK], pack_f([0.1] * (RANK * (nin + 2)))),
       (f"{AW}.lora_b", [RANK, nout], pack_f([0.1] * (nout * RANK)))]
write_gguf(OUT + ".badshape.gguf", bad, meta)
extra = [(f"{AW}.lora_a", [nin, RANK, 2],
          pack_f([0.1] * (2 * RANK * nin))),
         (f"{AW}.lora_b", [RANK, nout],
          pack_f([0.1] * (nout * RANK)))]
write_gguf(OUT + ".extradim.gguf", extra, meta)
half = [(f"{AW}.lora_a", [nin, RANK], pack_f([0.1] * (RANK * nin)))]
write_gguf(OUT + ".halfpair.gguf", half, meta)
# A second tensor for the SAME (projection, side). The name is distinct, so
# gguf's duplicate-name rule does not see it, and the merge loader's
# name parse read the trailing "2" as nothing at all -- both landed in the one
# slot and the second silently won, emitting a merged model that is not
# base + adapter.
dup = [(f"{AW}.lora_a", [nin, RANK], pack_f([0.1] * (RANK * nin))),
       (f"{AW}.lora_a2", [nin, RANK], pack_f([0.9] * (RANK * nin))),
       (f"{AW}.lora_b", [RANK, nout], pack_f([0.1] * (nout * RANK)))]
write_gguf(OUT + ".dupside.gguf", dup, meta)
