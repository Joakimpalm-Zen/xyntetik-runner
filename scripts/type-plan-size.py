#!/usr/bin/env python3
"""What will this `--type-plan` actually produce? Answer from the header.

The first matching rule wins. Use `name` for one complete tensor name.
A substring rule like `{"match": "output.weight"}` also claims every
`attn_output.weight`. The quantizer can decline a target block width
that does not divide the row (`type_fits_row`, 256 for the K-quants, 32 for
q8_0/q4_0) or a target that would grow the tensor (the never-grow rule). Both
declines produce a successful build and a file that is not what the plan said.
On a 30B parent that is a wasted hour per mistake.

This reads only the GGUF header and tensor directory — never the tensor data —
applies the same rules `src/quantize.c` applies, and prints the resulting byte
size, the per-type histogram the quantizer will print, and every rule it will
decline.

    scripts/type-plan-size.py MODEL.gguf PLAN.json [--json]

Prune plans change the tensor directory's contents and are not modelled here;
this answers the precision question only.
"""
import argparse
import json
import math
import sys

from gguf_fixture import get_u32, read_header_typed

# ggml type -> (block elements, bytes per block). Only the types this quantizer
# can read as a source or write as a target need to be here.
BLOCK = {
    0: (1, 4, "F32"), 1: (1, 2, "F16"), 2: (32, 18, "Q4_0"), 3: (32, 20, "Q4_1"),
    6: (32, 22, "Q5_0"), 7: (32, 24, "Q5_1"), 8: (32, 34, "Q8_0"),
    10: (256, 84, "Q2_K"), 11: (256, 110, "Q3_K"), 12: (256, 144, "Q4_K"),
    13: (256, 176, "Q5_K"), 14: (256, 210, "Q6_K"), 20: (32, 18, "IQ4_NL"),
    16: (256, 66, "IQ2_XXS"), 17: (256, 74, "IQ2_XS"),
    18: (256, 98, "IQ3_XXS"), 19: (256, 50, "IQ1_S"),
    21: (256, 110, "IQ3_S"), 22: (256, 82, "IQ2_S"),
    23: (256, 136, "IQ4_XS"), 29: (256, 56, "IQ1_M"),
    30: (1, 2, "BF16"), 39: (32, 17, "MXFP4"), 40: (64, 36, "NVFP4"),
}
BY_NAME = {v[2]: k for k, v in BLOCK.items()}
FILE_TYPE_KEY = "general.file_type"
PLAN_TYPE = {"q8_0": "Q8_0", "q4_0": "Q4_0", "q3_k": "Q3_K", "q4_k": "Q4_K",
             "q5_k": "Q5_K", "q5_1": "Q5_1", "q6_k": "Q6_K", "f16": "F16",
             "bf16": "BF16", "iq3_xxs": "IQ3_XXS", "iq4_xs": "IQ4_XS",
             "iq4_nl": "IQ4_NL", "mxfp4": "MXFP4", "nvfp4": "NVFP4"}


def _read(f):
    """Keep the unaligned end until any generated scale entries are known."""
    try:
        kv, directory, pos = read_header_typed(f)
    except ValueError:
        sys.exit("not a GGUF file")
    # general.alignment as the quantizer reads it (gguf_get_u32: a bool,
    # string, negative or out-of-range value is the default), and refused
    # as the quantizer refuses it, so the prediction is never for a file the
    # rewrite would not write
    alignment = get_u32(kv, "general.alignment", 32)
    if alignment == 0 or alignment & (alignment - 1):
        sys.exit(f"general.alignment={alignment} is not a power of two")
    tensors = [(name, ttype, ne) for name, ne, ttype, _offset in directory]
    # The rewrite copies every KV and SETS general.file_type. A source without
    # that key therefore grows by one entry, which can push data_start a whole
    # alignment unit further and make an otherwise exact prediction 32 bytes
    # short (observed on the make-test-moe fixtures, which carry no file_type).
    if FILE_TYPE_KEY not in kv:
        pos += 8 + len(FILE_TYPE_KEY) + 4 + 4    # str len + key + kv type + u32
    return tensors, pos, alignment, kv.get("general.architecture", (None, ""))[1]


def row_bytes(ttype, n):
    blk, sz, _ = BLOCK[ttype]
    return (n // blk) * sz


def should_quantize(name, ne):
    """src/quantize.c:should_quantize"""
    if len(ne) < 2 or ne[0] % 32 or not name.endswith(".weight"):
        return False
    return "_norm." not in name and "rope_freqs" not in name


def resolve(name, plan):
    for rule in plan.get("rules", []):
        matched = rule["name"] == name if "name" in rule else rule["match"] in name
        if matched:
            return rule["type"]
    return plan.get("default", "keep")


def nvfp4_allowed(arch, name, ne, scales):
    """Match nvfp4_allowed_for_tensor, including learned expert scales."""
    if arch == "inkling2_loop":
        return len(ne) == 3 and name.endswith("_exps.weight")
    old = scales.get(name[:-7] + ".scale")
    return old is None or (math.prod(old) == 1 and
                           not (arch == "gemma4" and name.endswith(".ffn_down_exps.weight")))


def directory_bytes(name, ne):
    # Length-prefixed UTF-8 name, dimension count, extents, type and offset.
    return 8 + len(name.encode()) + 4 + 8 * len(ne) + 4 + 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("plan")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    with open(a.model, "rb") as f:
        tensors, header_end, alignment, arch = _read(f)
    with open(a.plan) as f:
        plan = json.load(f)
    for i, rule in enumerate(plan.get("rules", [])):
        if ("match" in rule) == ("name" in rule):
            ap.error(f'rule {i} needs exactly one of "match" and "name"')

    # The quantizer's 32-block fallback (width_fallback in src/quantize.c):
    # a 256-wide K-quant or i-quant that does not divide the row is written
    # as the 32-block type of the nearest bit budget, reported per tensor.
    # Only a type with no such cousin is still declined.
    FALLBACK = {"Q2_K": "Q4_0", "Q3_K": "Q4_0", "IQ1_S": "Q4_0", "IQ1_M": "Q4_0",
                "IQ2_XXS": "Q4_0", "IQ2_XS": "Q4_0", "IQ2_S": "Q4_0",
                "IQ3_XXS": "Q4_0", "IQ3_S": "Q4_0",
                "Q4_K": "Q5_0", "IQ4_XS": "Q5_0", "IQ4_NL": "Q5_0",
                "Q5_K": "Q5_1", "Q6_K": "Q8_0"}
    data, hist, declined, never_grew, fell_back = 0, {}, [], [], []
    scales = {name: ne for name, _, ne in tensors if name.endswith(".scale")}
    generated = {}
    outputs = []
    protected = []
    for name, src, ne in tensors:
        if src not in BLOCK:
            sys.exit(f"unsupported source type {src} on {name}")
        out = src
        want = resolve(name, plan)
        if arch == "nemochonk":
            if src == BY_NAME["MXFP4"] and "_exps" in name:
                want = "keep"
            elif want not in ("keep", "f16", "bf16", "q8_0") and any(
                    part in name for part in (".ssm_alpha.", ".ssm_beta.", ".indexer.")):
                want = "q8_0"
        if want != "keep":
            if "ffn_gate_inp" in name:
                pass                                   # keep_source_type
            elif not should_quantize(name, ne):
                # The writer preserves F16 here but promotes every other
                # non-quantizable source to F32 (norms/biases stay precise).
                # This includes BF16, so leaving `out = src` understates both
                # the file size and the histogram for BF16 checkpoints.
                out = 1 if src == 1 else 0
            elif want == "nvfp4" and not nvfp4_allowed(arch, name, ne, scales):
                protected.append(name)
            else:
                w = BY_NAME[PLAN_TYPE[want]]
                wanted = PLAN_TYPE[want]
                if ne[0] % BLOCK[w][0]:
                    fb = FALLBACK.get(BLOCK[w][2].upper())
                    if fb and ne[0] % BLOCK[BY_NAME[fb]][0] == 0:
                        fell_back.append({"tensor": name, "wanted": wanted,
                                          "wrote": fb, "row": ne[0]})
                        w = BY_NAME[fb]
                    else:
                        declined.append({"tensor": name, "type": wanted,
                                         "row": ne[0], "block": BLOCK[w][0]})
                        w = None
                if w is None:
                    pass
                elif src == w:
                    pass
                elif row_bytes(src, ne[0]) <= row_bytes(w, ne[0]):
                    never_grew.append({"tensor": name, "type": PLAN_TYPE[want],
                                       "source": BLOCK[src][2]})
                else:
                    out = w
        outputs.append((name, out, ne))
        if out == BY_NAME["NVFP4"] and src != out:
            count = ne[2] if arch == "inkling2_loop" else 1
            generated[name[:-7] + ".scale"] = (count,)

    # The writer replaces existing companions and appends the new ones last.
    # This can change both directory padding and the final unpadded tensor.
    if generated:
        outputs = [entry for entry in outputs if entry[0] not in generated]
        for name, ne in generated.items():
            if name in scales:
                header_end -= directory_bytes(name, scales[name])
            header_end += directory_bytes(name, ne)
            outputs.append((name, BY_NAME["F32"], ne))
    data_start = (header_end + alignment - 1) // alignment * alignment
    for index, (_, out, ne) in enumerate(outputs):
        rows = 1
        for d in ne[1:]:
            rows *= d
        n = row_bytes(out, ne[0]) * rows
        data += n
        # GGUF aligns the NEXT tensor's offset. The writer does not append
        # padding after the final tensor, so rounding every tensor (including
        # the last) overstates files whose last tensor is not alignment-sized.
        if index + 1 < len(outputs):
            data = (data + alignment - 1) // alignment * alignment
        hist[BLOCK[out][2]] = hist.get(BLOCK[out][2], 0) + 1

    total = data_start + data
    report = {"model": a.model, "plan": a.plan, "predicted_bytes": total,
              "histogram": hist, "declined_row_width": declined,
              "fallback_row_width": fell_back,
              "declined_never_grow": never_grew, "declined_nvfp4": protected}
    if a.json:
        print(json.dumps(report, indent=1))
        return
    print(f"{a.model}\nplan {a.plan}")
    print(f"  predicted size  {total:,} B  ({total / 1e9:.2f} GB / {total / 2 ** 30:.2f} GiB)")
    print(f"  histogram       {hist}")
    for name in protected:
        print(f"  DECLINED (NVFP4 layout or existing scale) {name}")
    for d in declined:
        print(f"  DECLINED (row width) {d['tensor']}: {d['type']} needs "
              f"ne[0] %% {d['block']} == 0, row is {d['row']}")
    for d in never_grew:
        print(f"  DECLINED (never grow) {d['tensor']}: already {d['source']}, "
              f"{d['type']} would be larger")


if __name__ == "__main__":
    main()
