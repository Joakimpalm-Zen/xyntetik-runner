#!/usr/bin/env python3
"""Make a vocab-only GGUF from a pinned published GGUF (R6.166).

The template-conformance tool's token check reads a tokenizer from a GGUF's header only
(scripts/template-conformance-render.c opens it with gguf_open_header and reads the tokenizer
metadata, never a tensor). So the file it needs is the published file's own KV metadata, byte for
byte, with no tensors: a few megabytes where the model is several gigabytes. This script writes
exactly that, from a published file pinned by repository, revision and sha256:

    scripts/derive-tokenizer-gguf.py --repo bartowski/SmolLM2-135M-Instruct-GGUF \\
        --revision 09816acd5d99df7be770d85ea30822623dab342c \\
        --file SmolLM2-135M-Instruct-Q8_0.gguf --out models/SmolLM2-135M-Instruct-tokenizer.gguf

reads the KV section by HTTP range requests on the Hub's immutable content at that revision; with
--from-file PATH it reads a local copy instead, after checking that copy's sha256 against
--sha256. The output is the GGUF magic, the source's version, a tensor count of 0, the source's KV
count and its KV bytes unchanged, padded to the alignment the metadata names (32 when it names
none): the same input always gives the same bytes, and its sha256 is printed for the record
(tests/compatibility/tokenizer-sources.json). For split GGUFs, omit split.no, split.count and
split.tensors.count and adjust the KV count. Otherwise gguf_open_set expects a numbered set
when opening the standalone tokenizer. All other metadata entries keep their original bytes.
"""
import argparse
import hashlib
import json
import struct
import sys
import urllib.request

CHUNK = 1 << 22          # 4 MiB per range request
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
UA = "gguf-header-reader"   # a generic client name; public files need no account token
STRING, ARRAY, U32, U64 = 8, 9, 4, 10


class RangeReader:
    """The bytes of a Hub file at a revision, fetched on demand in CHUNK-sized ranges."""

    def __init__(self, url):
        self.url, self.buf = url, b""

    def need(self, end):
        while len(self.buf) < end:
            start = len(self.buf)
            req = urllib.request.Request(self.url, headers={
                "Range": f"bytes={start}-{start + CHUNK - 1}", "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                part = r.read()
            if not part:
                raise SystemExit(f"{self.url}: the file ended inside its header at byte {start}")
            self.buf += part
        return self.buf


class FileReader:
    def __init__(self, path):
        self.f, self.buf = open(path, "rb"), b""

    def need(self, end):
        while len(self.buf) < end:
            part = self.f.read(max(CHUNK, end - len(self.buf)))
            if not part:
                raise SystemExit("the file ended inside its header")
            self.buf += part
        return self.buf


def kv_section(reader):
    """(version, n_kv, the raw KV bytes, the alignment the metadata names)."""
    b = reader.need(24)
    if b[:4] != b"GGUF":
        raise SystemExit("not a GGUF file")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", b, 4)
    # refuse what this script does not understand rather than write a tokenizer from part of it
    if version not in (2, 3):
        raise SystemExit(f"GGUF version {version} is not one this script reads (2 or 3)")
    if n_tensors > 1 << 24 or n_kv > 1 << 16:
        raise SystemExit(f"a tensor count of {n_tensors} or a key count of {n_kv} is not a GGUF header this script trusts")
    pos, align = 24, 32

    def u32(p):
        return struct.unpack_from("<I", reader.need(p + 4), p)[0], p + 4

    def u64(p):
        return struct.unpack_from("<Q", reader.need(p + 8), p)[0], p + 8

    def string(p):
        n, p = u64(p)
        return reader.need(p + n)[p:p + n], p + n

    def value(t, p):
        if t in SCALAR:
            reader.need(p + SCALAR[t])
            return p + SCALAR[t]
        if t == STRING:
            return string(p)[1]
        if t == ARRAY:
            et, p = u32(p)
            n, p = u64(p)
            if et in SCALAR:
                reader.need(p + n * SCALAR[et])
                return p + n * SCALAR[et]
            for _ in range(n):
                p = value(et, p)
            return p
        raise SystemExit(f"unknown GGUF value type {t}")

    kept, begin, dropped = [], pos, 0
    for _ in range(n_kv):
        entry = pos
        key, pos = string(pos)
        t, pos = u32(pos)
        start = pos
        pos = value(t, pos)
        if key == b"general.alignment":
            if t not in (U32, U64):
                raise SystemExit(f"general.alignment has value type {t}, not an unsigned integer")
            align = struct.unpack_from("<I" if t == U32 else "<Q", reader.buf, start)[0]
            if align < 1 or align > 1 << 16 or align & (align - 1):
                raise SystemExit(f"general.alignment {align} is not a power of two up to 65536")
        if key in SPLIT_KEYS:
            kept.append(reader.buf[begin:entry])
            begin = pos
            dropped += 1
    kept.append(reader.buf[begin:pos])
    return version, n_kv - dropped, b"".join(kept), align, pos


# the entries that describe a multi-part set (src/quantize.c kv_is_reauthored drops them from a whole file too)
SPLIT_KEYS = (b"split.no", b"split.count", b"split.tensors.count")


def derive(reader):
    """(the derived bytes, the end of the source's KV section): the bytes read are [0, end)."""
    version, n_kv, kv, align, end = kv_section(reader)
    out = b"GGUF" + struct.pack("<IQQ", version, 0, n_kv) + kv
    return out + b"\0" * ((-len(out)) % align), end


def hub_record(repo, revision, path):
    """The Hub's own record of a file at a revision: (sha256, size)."""
    d, _, base = path.rpartition("/")
    url = f"https://huggingface.co/api/models/{repo}/tree/{revision}" + (f"/{d}" if d else "")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
        for e in json.load(r):
            if e.get("path") == path:
                lfs = e.get("lfs") or {}
                if not lfs.get("oid"):
                    raise SystemExit(f"{repo}@{revision}/{path} has no LFS sha256 on the Hub")
                return lfs["oid"], e.get("size")
    raise SystemExit(f"{repo}@{revision} has no file {path}")


def from_record(record, shelf):
    """Make every file a record pins (tests/compatibility/tokenizer-sources.json) on a shelf, each by range
    reads of its pinned source, and check each against its pinned derived sha256. Exit 1 on any miss."""
    with open(record, encoding="utf-8") as f:
        fams = json.load(f)["families"]
    pins = {}
    for r in fams.values():
        for p in (r, r.get("template")):
            if isinstance(p, dict):
                pins[p["file"]] = p
    bad = 0
    for name, p in sorted(pins.items()):
        out = f"{shelf}/{name}"
        try:
            with open(out, "rb") as fh:
                if hashlib.sha256(fh.read()).hexdigest() == p["derived_sha256"]:
                    print(f"ok (present)  {name}")
                    continue
        except FileNotFoundError:
            pass
        s = p["source"]
        data, _ = derive(RangeReader(f"https://huggingface.co/{s['repo']}/resolve/{s['revision']}/{s['file']}"))
        got = hashlib.sha256(data).hexdigest()
        if got != p["derived_sha256"]:
            print(f"MISMATCH      {name}: derived {got}, pinned {p['derived_sha256']} (nothing written)")
            bad += 1
            continue
        with open(out, "wb") as fh:
            fh.write(data)
        print(f"ok (made)     {name}")
    print(f"{len(pins) - bad} of {len(pins)} pinned files on {shelf}")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from-record", metavar="RECORD",
                    help="make every file RECORD pins on --shelf (default models), each checked against its pin")
    ap.add_argument("--shelf", default="models")
    ap.add_argument("--repo")
    ap.add_argument("--revision", help="the commit the source is pinned at (40 hex)")
    ap.add_argument("--file", help="the source GGUF's path in the repository")
    ap.add_argument("--sha256", help="the source's pinned sha256 (required with --from-file)")
    ap.add_argument("--from-file", help="read a local copy of the source instead of the Hub")
    ap.add_argument("--out")
    ap.add_argument("--record", help="write the pin record (JSON) here as well as printing it")
    a = ap.parse_args(argv)
    if a.from_record:
        return from_record(a.from_record, a.shelf)
    if not (a.repo and a.revision and a.file and a.out):
        ap.error("--repo, --revision, --file and --out are required (or --from-record)")
    if len(a.revision) != 40 or any(c not in "0123456789abcdef" for c in a.revision):
        raise SystemExit("--revision must be a 40-hex commit: a branch name moves")
    sha, size = hub_record(a.repo, a.revision, a.file) if not a.from_file else (a.sha256, None)
    if a.sha256 and sha != a.sha256:
        raise SystemExit(f"the Hub records sha256 {sha} for {a.file} at {a.revision}, not the pinned {a.sha256}")
    if a.from_file:
        if not a.sha256:
            raise SystemExit("--from-file needs --sha256: a local copy is the source only if it is the pinned file")
        h = hashlib.sha256()
        with open(a.from_file, "rb") as f:
            for part in iter(lambda: f.read(1 << 22), b""):
                h.update(part)
        if h.hexdigest() != a.sha256:
            raise SystemExit(f"{a.from_file}: sha256 {h.hexdigest()} is not the pinned {a.sha256}")
        reader = FileReader(a.from_file)
    else:
        reader = RangeReader(f"https://huggingface.co/{a.repo}/resolve/{a.revision}/{a.file}")
    data, end = derive(reader)   # a SystemExit above leaves no output file
    rec = {"repo": a.repo, "revision": a.revision, "file": a.file, "sha256": sha, "bytes": size,
           "read_range": [0, end], "read_sha256": hashlib.sha256(reader.buf[:end]).hexdigest(),
           "derived_sha256": hashlib.sha256(data).hexdigest(), "derived_bytes": len(data)}
    with open(a.out, "wb") as f:
        f.write(data)
    if a.record:
        with open(a.record, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
