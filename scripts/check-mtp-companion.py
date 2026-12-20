#!/usr/bin/env python3
"""Check an MTP companion GGUF's head tensors against the publisher's checkpoint, byte by byte where it can.

Checks conversion, without assuming the publisher specifies a draft forward or a fused input order.
Missing tensors and incomplete samples cause a nonzero exit. The remainder of a projection is not tested.

Reads the publisher's safetensors by HTTP byte range only: model.safetensors.index.json, each needed shard's JSON
header, and the few kilobytes of each compared tensor (a norm vector, the first --rows rows of a projection). No
weights are downloaded whole. The companion is read from the local file; a tensor whose bytes the file does not hold
(a header capture) is reported as not held.

The two conventions a converter applies to these heads, checked against the publisher's own tensors:
  * every RMS-norm gamma of the head is treated like the publisher's trunk norms (Qwen3_5RMSNorm, Qwen4ExpTextRMSNorm:
    x * (1 + w)), so the companion stores w + 1, compared as float32(bf16 w) + 1;
  * eh_proj's input axis is the publisher's [embedding | hidden]: one mtp.fc (qwen35), or mtp.fc_embedding beside
    mtp.fc_hidden (qwen4exp), compared row by row (BF16 and F32 storage exactly, Q8_0 within its block scale).
The architecture and the head block's index come from the companion's header (nextn_predict_layers, block_count).
"""
import argparse
import json
import math
import pathlib
import struct
import sys
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_fixture import read_header  # noqa: E402

T_F32, T_Q8_0, T_BF16 = 0, 8, 30

# companion tensor (block-relative) -> publisher tensor, and the rule between them
MAPS = {
    "qwen35": {
        "nextn.enorm.weight": ("mtp.pre_fc_norm_embedding.weight", "plus1"),
        "nextn.hnorm.weight": ("mtp.pre_fc_norm_hidden.weight", "plus1"),
        "nextn.shared_head_norm.weight": ("mtp.norm.weight", "plus1"),
        "attn_norm.weight": ("mtp.layers.0.input_layernorm.weight", "plus1"),
        "post_attention_norm.weight": ("mtp.layers.0.post_attention_layernorm.weight", "plus1"),
        "attn_q_norm.weight": ("mtp.layers.0.self_attn.q_norm.weight", "plus1"),
        "attn_k_norm.weight": ("mtp.layers.0.self_attn.k_norm.weight", "plus1"),
        "nextn.eh_proj.weight": (("mtp.fc.weight",), "rows"),
    },
    "qwen4exp": {
        "nextn.enorm.weight": ("mtp.pre_fc_norm_embedding.weight", "plus1"),
        "nextn.hnorm.weight": ("mtp.pre_fc_norm_hidden.weight", "plus1"),
        "nextn.hc_head_norm.weight": ("mtp.hyper_connection_mixer.hc_norm.weight", "plus1"),
        "attn_q_norm.weight": ("mtp.layers.0.self_attn.q_norm.weight", "plus1"),
        "attn_k_norm.weight": ("mtp.layers.0.self_attn.k_norm.weight", "plus1"),
        "indexer.q_norm.weight": ("mtp.layers.0.self_attn.indexer.q_layernorm.weight", "plus1"),
        "indexer.k_norm.weight": ("mtp.layers.0.self_attn.indexer.k_layernorm.weight", "plus1"),
        "hc_attn_norm.weight": ("mtp.layers.0.attn_hyper_connection.hc_norm.weight", "plus1"),
        "hc_ffn_norm.weight": ("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", "plus1"),
        "nextn.eh_proj.weight": (("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"), "rows"),
    },
}


def bf16_to_f32(raw):
    return [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in struct.unpack(f"<{len(raw) // 2}H", raw)]


def f32_round(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


class Publisher:
    def __init__(self, repo, revision, fetch=None):
        self.base = f"https://huggingface.co/{repo}/resolve/{revision}/"
        self.fetch = fetch or self._fetch
        self.weight_map = json.loads(self.fetch("model.safetensors.index.json"))["weight_map"]
        self.headers = {}

    @staticmethod
    def _get(url, rng=None):
        req = urllib.request.Request(url, headers={"User-Agent": "metadata-client", **({"Range": rng} if rng else {})})
        with urllib.request.urlopen(req, timeout=120) as r:
            if rng and r.status != 206:
                raise ValueError("publisher did not honor the byte range")
            return r.read()

    def _fetch(self, name, start=None, end=None):
        return self._get(self.base + name, None if start is None else f"bytes={start}-{end}")

    def _range(self, shard, offset, length):
        data = self.fetch(shard, offset, offset + length - 1)
        if len(data) != length:
            raise ValueError(f"{shard}: expected {length} bytes at {offset}, received {len(data)}")
        return data

    def _header(self, shard):
        if shard not in self.headers:
            n = struct.unpack("<Q", self._range(shard, 0, 8))[0]
            self.headers[shard] = (n, json.loads(self._range(shard, 8, n)))
        return self.headers[shard]

    def tensor(self, name, rows=None):
        """(shape, values as float32) for a BF16 tensor: the whole vector, or its first `rows` rows."""
        shard = self.weight_map[name]
        n, h = self._header(shard)
        meta = h[name]
        if meta["dtype"] != "BF16":
            sys.exit(f"{name}: publisher dtype {meta['dtype']}, expected BF16")
        shape = meta["shape"]
        if len(shape) != (1 if rows is None else 2) or min(shape) <= 0:
            raise ValueError(f"{name}: unexpected shape {shape}")
        if rows is not None and not 1 <= rows <= shape[0]:
            raise ValueError(f"{name}: cannot sample {rows} rows from {shape}")
        start, end = meta["data_offsets"]
        if start < 0 or end - start != 2 * math.prod(shape):
            raise ValueError(f"{name}: wrong byte extent for {shape}")
        count = shape[-1] * (rows or 1)
        return shape, bf16_to_f32(self._range(shard, 8 + n + start, 2 * count))


class Companion:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        with open(self.path, "rb") as f:
            self.kv, tensors, end = read_header(f)
        align = self.kv.get("general.alignment", 32)
        self.data0 = (end + align - 1) // align * align
        self.size = self.path.stat().st_size
        self.t = {name: (dims, ty, off) for name, dims, ty, off in tensors}
        self.arch = self.kv["general.architecture"]
        nextn = self.kv.get(f"{self.arch}.nextn_predict_layers", 0)
        if nextn != 1:
            sys.exit(f"{path}: nextn_predict_layers {nextn}, expected 1")
        self.block = self.kv[f"{self.arch}.block_count"] - 1

    def read(self, name, nvals, ty):
        _, _, off = self.t[name]
        width = {T_F32: 4, T_BF16: 2}.get(ty)
        if ty == T_Q8_0:
            nbytes = nvals // 32 * 34
        else:
            nbytes = nvals * width
        a = self.data0 + off
        if a + nbytes > self.size:
            return None
        with open(self.path, "rb") as f:
            f.seek(a)
            raw = f.read(nbytes)
        if ty == T_F32:
            return list(struct.unpack(f"<{nvals}f", raw))
        if ty == T_BF16:
            return bf16_to_f32(raw)
        out = []
        for b in range(0, nbytes, 34):
            d = struct.unpack("<e", raw[b:b + 2])[0]
            out += [d * q for q in struct.unpack("<32b", raw[b + 2:b + 34])]
        return out


def check(comp, pub, rows=4):
    """[(companion tensor, verdict, detail)]: verdict ok / DIFF / not held / absent."""
    maps = MAPS.get(comp.arch)
    if maps is None:
        sys.exit(f"{comp.path}: no map for architecture {comp.arch!r} (have {sorted(MAPS)})")
    out = []
    for rel, (src, rule) in maps.items():
        name = f"blk.{comp.block}.{rel}"
        if name not in comp.t:
            out.append((name, "absent", ""))
            continue
        dims, ty, _ = comp.t[name]
        if rule == "plus1":
            shape, w = pub.tensor(src)
            if list(dims) != shape or ty != T_F32:
                out.append((name, "DIFF", f"expected F32 {shape}, found type {ty} {dims}"))
                continue
            got = comp.read(name, dims[0], ty)
            if got is None:
                out.append((name, "not held", "incomplete norm"))
                continue
            want = [f32_round(x + 1.0) for x in w]
            ok = all(math.isfinite(a) and a == b for a, b in zip(got, want, strict=True))
            diff = max(abs(a - b) for a, b in zip(got, want))
            out.append((name, "ok" if ok else "DIFF", f"against {src} + 1 (max diff {diff:.3g})"))
            continue

        parts = [pub.tensor(s, rows) for s in src]
        width = sum(shape[1] for shape, _ in parts)
        if len(dims) != 2 or dims[0] != width or any(dims[1] != shape[0] for shape, _ in parts):
            out.append((name, "DIFF", f"shape {dims} vs {[p[0] for p in parts]}"))
            continue
        if ty not in (T_Q8_0, T_F32, T_BF16) or (ty == T_Q8_0 and width % 32):
            out.append((name, "DIFF", f"unsupported type {ty} or width {width}"))
            continue
        got = comp.read(name, width * rows, ty)
        if got is None:
            out.append((name, "not held", "incomplete sample"))
            continue

        ok, reversed_ok, worst = True, len(parts) > 1, 0.0
        for r in range(rows):
            slices = [values[r * shape[1]:(r + 1) * shape[1]] for shape, values in parts]
            row = got[r * width:(r + 1) * width]
            matches, error = compare_row(row, sum(slices, []), ty)
            worst = max(worst, error)
            ok &= matches
            if reversed_ok:
                reversed_ok, _ = compare_row(row, sum(reversed(slices), []), ty)
        detail = f"rows 0..{rows - 1} against [{' | '.join(src)}] (max diff {worst:.3g})"
        if len(parts) > 1:
            detail += f", reversed order matches: {reversed_ok}"
        out.append((name, "ok" if ok and not reversed_ok else "DIFF", detail))
    return out


def compare_row(row, want, ty):
    """Bound Q8_0 within each block, including rounding of its fp16 scale."""
    if not all(map(math.isfinite, row)) or not all(map(math.isfinite, want)):
        return False, math.inf
    ok, worst = True, 0.0
    for start in range(0, len(want), 32):
        block = want[start:start + 32]
        tol = 0.6 * max(map(abs, block)) / 127 if ty == T_Q8_0 else 0.0
        error = max(abs(a - b) for a, b in zip(row[start:start + 32], block, strict=True))
        worst = max(worst, error)
        ok &= error <= tol
    return ok, worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("companion", help="the MTP companion GGUF (or a capture of its first bytes)")
    ap.add_argument("--repo", required=True, help="the publisher's Hub repository, e.g. Qwen/Qwen3.8-27B")
    ap.add_argument("--revision", required=True, help="the publisher commit the companion was built from")
    ap.add_argument("--rows", type=int, default=4, help="eh_proj rows compared (default 4)")
    ap.add_argument("--json", help="write the verdicts here")
    args = ap.parse_args(argv)
    if args.rows < 1:
        ap.error("--rows must be positive")
    if args.json and pathlib.Path(args.json).resolve() == pathlib.Path(args.companion).resolve():
        ap.error("choose a separate JSON output file")
    try:
        comp = Companion(args.companion)
        res = check(comp, Publisher(args.repo, args.revision), args.rows)
    except (OSError, KeyError, ValueError, struct.error) as exc:
        ap.error(str(exc))
    for name, verdict, detail in res:
        print(f"{verdict:9s} {name}  {detail}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(
            {"companion": comp.path.name, "architecture": comp.arch, "head_block": comp.block, "repo": args.repo,
             "revision": args.revision, "results": [dict(tensor=n, verdict=v, detail=d) for n, v, d in res]},
            indent=1) + "\n")
    return 1 if any(v != "ok" for _, v, _ in res) else 0


if __name__ == "__main__":
    sys.exit(main())
