#!/usr/bin/env python3
"""Stream a GGUF into llama.cpp-compatible shards without slicing tensors.

    gguf-split.py in.gguf out-prefix [n_shards] [--sparse-metadata]
    gguf-split.py in.gguf out-prefix --max-shard-gb 50 \\
        --isolate-tensor per_layer_token_embd.weight [--manifest parts.json]

The maximum is decimal GB and includes headers and padding. A tensor that
cannot fit intact is refused. With a positional count, the old equal tensor
count grouping is retained; isolated tensors occupy one shard each. Metadata
is copied verbatim (except the new split keys); sparse parts retain alignment.
All temporary files are written and validated before publishing any shard.
Memory scales with the tensor directory, not with the payload or vocabulary.
"""
import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import NamedTuple

from gguf_fixture import s

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL = range(8)
T_STR, T_ARR, T_U64, T_I64, T_F64 = 8, 9, 10, 11, 12
SCALAR = {T_U8: 1, T_I8: 1, T_U16: 2, T_I16: 2, T_U32: 4, T_I32: 4,
          T_F32: 4, T_BOOL: 1, T_U64: 8, T_I64: 8, T_F64: 8}
# GGML block width and bytes (src/quants.c, and standard scalar types).
BLOCK = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22),
    7: (32, 24), 8: (32, 34), 9: (32, 36), 10: (256, 84),
    11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
    15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98),
    19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8),
    28: (1, 8), 29: (256, 56), 30: (1, 2), 39: (32, 17),
    40: (64, 36), 41: (128, 18), 42: (64, 18),
}
CHUNK = 8 * 1024 * 1024


def up(n, align):
    return (n + align - 1) // align * align


class Reader:
    def __init__(self, f):
        self.f = f
        self.size = os.fstat(f.fileno()).st_size

    def take(self, n):
        if n > self.size - self.f.tell():
            raise ValueError("truncated GGUF")
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF")
        return b

    def skip(self, n):
        if n > self.size - self.f.tell():
            raise ValueError("truncated GGUF")
        self.f.seek(n, os.SEEK_CUR)

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def name(self):
        n = self.u64()
        if n > 1024 * 1024:
            raise ValueError("GGUF name is too long")
        return self.take(n).decode("utf-8")

    def skip_value(self, t):
        if t == T_STR:
            self.skip(self.u64())
        elif t == T_ARR:
            at, n = self.u32(), self.u64()
            if at == T_STR:
                for _ in range(n):
                    self.skip_value(at)
            elif at in SCALAR:
                self.skip(SCALAR[at] * n)
            else:
                raise ValueError("unsupported GGUF array type")
        elif t in SCALAR:
            self.skip(SCALAR[t])
        else:
            raise ValueError("unsupported GGUF metadata type")


class Tensor(NamedTuple):
    name: str
    dims: tuple
    typ: int
    offset: int
    size: int

    def directory(self, offset):
        return (s(self.name) + struct.pack("<I", len(self.dims)) +
                struct.pack(f"<{len(self.dims)}Q", *self.dims) +
                struct.pack("<IQ", self.typ, offset))

    @property
    def dir_size(self):
        return len(self.directory(0))


class Header(NamedTuple):
    version: int
    n_kv: int
    meta_size: int
    align: int
    alignment_entry: tuple
    tensors: list
    data_start: int
    split: dict


def header(f):
    r = Reader(f)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = r.u32()
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version}")
    nt, nk = r.u64(), r.u64()
    align, alignment_entry, split = 32, (0, 0), {}
    for _ in range(nk):
        start = f.tell()
        key, typ = r.name(), r.u32()
        if key == "general.alignment":
            if typ != T_U32:
                raise ValueError("general.alignment must be u32")
            align = r.u32()
            if not 0 < align <= 1024 * 1024 or align & (align - 1):
                raise ValueError("invalid GGUF alignment")
            alignment_entry = (start, f.tell() - start)
        elif key in ("split.no", "split.count", "split.tensors.count"):
            want = T_I32 if key == "split.tensors.count" else T_U16
            if typ != want or key in split:
                raise ValueError(f"invalid {key}")
            split[key] = struct.unpack("<i" if typ == T_I32 else "<H", r.take(SCALAR[typ]))[0]
        else:
            r.skip_value(typ)
    meta_size = f.tell() - 24
    tensors, names = [], set()
    for _ in range(nt):
        name, nd = r.name(), r.u32()
        if not 1 <= nd <= 4 or name in names:
            raise ValueError(f"invalid or duplicate tensor {name}")
        names.add(name)
        dims = tuple(r.u64() for _ in range(nd))
        typ, off = r.u32(), r.u64()
        if typ not in BLOCK:
            raise ValueError(f"cannot validate tensor {name}: unknown GGML type {typ}")
        block, nb = BLOCK[typ]
        if not all(dims) or dims[0] % block or off % align:
            raise ValueError(f"invalid shape or alignment of tensor {name}")
        tensors.append(Tensor(name, dims, typ, off, math.prod(dims) // block * nb))
    data_start = up(f.tell(), align)
    end = 0
    ordered = sorted(tensors, key=lambda t: t.offset)
    for i, t in enumerate(ordered):
        if t.offset < end or data_start + t.offset + t.size > r.size:
            raise ValueError(f"overlapping or truncated tensor {t.name}")
        end = t.offset + t.size
        # Match gguf.c's refusal of the incompatible 40-byte NVFP4 block
        # layout. Never silently discard its extra bytes as source padding.
        if t.typ == 40:
            next_off = ordered[i + 1].offset if i + 1 < len(ordered) else r.size - data_start
            variant = t.size // 36 * 40
            if next_off - t.offset >= variant > t.size + align:
                raise ValueError(f"unsupported 40-byte NVFP4 layout in {t.name}")
    if data_start > r.size:
        raise ValueError("truncated GGUF header padding")
    return Header(version, nk, meta_size, align, alignment_entry, tensors, data_start, split)


def split_keys(i, n, nt):
    return (s("split.no") + struct.pack("<IH", T_U16, i) +
            s("split.count") + struct.pack("<IH", T_U16, n) +
            s("split.tensors.count") + struct.pack("<Ii", T_I32, nt))


def part_meta(h, i, sparse):
    if i == 0 or not sparse:
        return 24, h.meta_size, h.n_kv
    start, size = h.alignment_entry
    return start, size, int(size > 0)


def shard_size(h, group, i, sparse):
    _, meta, _ = part_meta(h, i, sparse)
    return (up(24 + meta + len(split_keys(0, 1, len(h.tensors))) +
               sum(t.dir_size for t in group), h.align) +
            sum(up(t.size, h.align) for t in group))


def groups(h, count, limit, isolate, sparse):
    by_name = {t.name: t for t in h.tensors}
    if len(set(isolate)) != len(isolate) or any(n not in by_name for n in isolate):
        raise ValueError("isolate-tensor names must be distinct existing tensors")
    rest = [t for t in h.tensors if t.name not in isolate]
    dedicated = [[by_name[n]] for n in isolate]
    if limit is not None:
        result, current = [], []
        for t in rest:
            if current and shard_size(h, current + [t], len(result), sparse) > limit:
                result.append(current)
                current = []
            current.append(t)
        if current:
            result.append(current)
    else:
        count = count if count is not None else 2
        remaining = count - len(dedicated)
        if not 1 <= count <= len(h.tensors) or remaining < 0 or (rest and remaining < 1):
            raise ValueError(f"cannot make {count} shards from {len(h.tensors)} tensors and isolation rules")
        per = (len(rest) + remaining - 1) // remaining if rest else 1
        result = [rest[i:i + per] for i in range(0, len(rest), per)]
    result += dedicated
    if not 1 <= len(result) <= 65535:
        raise ValueError("invalid shard count")
    for i, group in enumerate(result):
        if limit is not None and shard_size(h, group, i, sparse) > limit:
            raise ValueError(f"tensor {group[0].name} cannot fit intact within max shard size")
    return result


def copy_span(src, dst, offset, size):
    src.seek(offset)
    while size:
        b = src.read(min(size, CHUNK))
        if not b:
            raise ValueError("source was truncated while copying")
        dst.write(b)
        size -= len(b)


def pad(dst, align):
    dst.write(b"\0" * (-dst.tell() % align))


def write_shard(src, dst, h, group, i, n, sparse):
    start, size, nk = part_meta(h, i, sparse)
    dst.write(b"GGUF" + struct.pack("<IQQ", h.version, len(group), nk + 3))
    copy_span(src, dst, start, size)
    dst.write(split_keys(i, n, len(h.tensors)))
    off = 0
    for t in group:
        dst.write(t.directory(off))
        off += up(t.size, h.align)
    pad(dst, h.align)
    for t in group:
        copy_span(src, dst, h.data_start + t.offset, t.size)
        pad(dst, h.align)


def validate(path, h, group, i, n, sparse):
    with path.open("rb") as f:
        part = header(f)
    want = dict(zip(("split.no", "split.count", "split.tensors.count"),
                    (i, n, len(h.tensors))))
    off = 0
    expected = []
    for t in group:
        expected.append(t._replace(offset=off))
        off += up(t.size, h.align)
    _, _, nk = part_meta(h, i, sparse)
    if (part.version != h.version or part.n_kv != nk + 3 or part.split != want or
            part.align != h.align or part.tensors != expected or
            path.stat().st_size != shard_size(h, group, i, sparse)):
        raise ValueError(f"shard validation failed: {path.name}")


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage(path):
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    return Path(tmp), os.fdopen(fd, "wb")


def publish(staged):
    # Atomic per file; keep originals until every staged shard is ready.
    # Roll back ordinary publication errors, not a process or machine crash.
    backups, done = [], []
    try:
        for tmp, path in staged:
            if os.path.lexists(path):
                backup, f = stage(path)
                f.close()
                try:
                    os.replace(path, backup)
                except OSError:
                    backup.unlink()
                    raise
                backups.append((backup, path))
            os.replace(tmp, path)
            done.append(path)
    except BaseException:
        for path in reversed(done):
            path.unlink()
        for backup, path in reversed(backups):
            os.replace(backup, path)
        raise
    else:
        for backup, _ in backups:
            backup.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("prefix")
    ap.add_argument("n_shards", type=int, nargs="?")
    ap.add_argument("--sparse-metadata", action="store_true")
    ap.add_argument("--max-shard-gb", type=Decimal)
    ap.add_argument("--isolate-tensor", action="append", default=[])
    ap.add_argument("--manifest", type=Path, help="write a JSON manifest with each shard's SHA256")
    args = ap.parse_args()
    limit = args.max_shard_gb
    if limit is not None:
        if args.n_shards is not None or not limit.is_finite() or limit <= 0:
            ap.error("--max-shard-gb must be positive and replaces n_shards")
    staged = []
    try:
        if limit is not None:
            limit = int(limit * 10**9)
        with args.src.open("rb") as src:
            h = header(src)
            if h.split or not h.tensors or len(h.tensors) > 2**31 - 1:
                raise ValueError("expected a single unsplit GGUF with tensors")
            parts = groups(h, args.n_shards, limit, args.isolate_tensor, args.sparse_metadata)
            n = len(parts)
            paths = [Path(f"{args.prefix}-{i+1:05d}-of-{n:05d}.gguf") for i in range(n)]
            outputs = paths + ([args.manifest] if args.manifest else [])
            resolved = [p.resolve() for p in outputs]
            if len(set(resolved)) != len(resolved) or args.src.resolve() in resolved:
                raise ValueError("output paths must be distinct from the input and each other")
            if any(p.is_dir() or (p.exists() and p.samefile(args.src)) for p in outputs):
                raise ValueError("output path is a directory or the input")
            for i, (path, part) in enumerate(zip(paths, parts)):
                tmp, dst = stage(path)
                staged.append((tmp, path))
                with dst:
                    write_shard(src, dst, h, part, i, n, args.sparse_metadata)
                validate(tmp, h, part, i, n, args.sparse_metadata)
            if args.manifest:
                manifest = {"shards": [{"file": path.name, "bytes": tmp.stat().st_size,
                                       "sha256": hash_file(tmp)} for tmp, path in staged]}
                tmp, dst = stage(args.manifest)
                staged.append((tmp, args.manifest))
                with dst:
                    dst.write((json.dumps(manifest, indent=2) + "\n").encode())
        publish(staged)
        for path, part in zip(paths, parts):
            print(f"{path}: {len(part)} tensors")
    except (OSError, ValueError, InvalidOperation, OverflowError) as exc:
        ap.exit(1, f"error: {exc}\n")
    finally:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
