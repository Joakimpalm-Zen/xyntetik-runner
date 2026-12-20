"""GGUF byte encoding shared by the fixture generators (scripts/make-test-*.py,
scripts/make-vocab-fixture.py) and by the scripts that read a GGUF header back.

The generators are deliberately dependency-free (struct only) and
deterministic: a fixture's bytes are part of what the tests pin, so every
helper here must keep producing exactly the bytes the generators used to
produce on their own. The Makefile lists this module beside each generator
as a prerequisite, so a change here rebuilds every fixture.

Metadata encoders return the bytes of one key-value entry:

    ku(k, v)   uint32        kau(k, xs)    array of uint32
    ki(k, v)   int32         kai(k, xs)    array of int32
    kf(k, v)   float32       kaf(k, xs)    array of float32
    ks(k, v)   string        kas(k, xs)    array of string
    kb(k, v)   bool          kab(k, xs)    array of bool
                             kau64(k, xs)  array of uint64

write_gguf(path, tensors, kvs) lays out a version-3 file with 32-byte
alignment; a tensor is (name, dims, payload) for F32 or (name, dims,
payload, ggml_type). read_header(f) is the inverse for the header part;
read_header_typed(f) keeps each value's metadata type, and get_u32 reads a
u32 key the way Runner's gguf_get_u32 does.
"""
import math
import os
import struct
import tempfile

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
ALIGN = 32

# gguf metadata value types (gguf.h: gguf_type)
U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)

# ggml tensor types the fixtures write (quants.h)
T_F32, T_F16, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_0 = 0, 1, 3, 6, 7, 8
T_Q2_K, T_IQ1_S, T_IQ4_NL, T_IQ4_XS, T_IQ1_M = 10, 19, 20, 23, 29
T_Q2_0 = 42
T_BF16, T_MXFP4, T_NVFP4 = 30, 39, 40

KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10,
                 1, 13, 25, 38, 53, 69, 89, 113)


def _f16_round(v):
    return struct.unpack("<e", struct.pack("<e", v))[0]


def q4_1_row(vals):
    """One row of floats -> ggml Q4_1 blocks (f16 d, f16 m, 16 nibble bytes per 32)."""
    assert len(vals) % 32 == 0
    out = bytearray()
    for b in range(0, len(vals), 32):
        blk = vals[b:b + 32]
        mn, mx = min(blk), max(blk)
        d = _f16_round((mx - mn) / 15.0)
        m = _f16_round(mn)
        inv = (1.0 / d) if d else 0.0
        q = [max(0, min(15, int(round((v - m) * inv)))) for v in blk]
        out += struct.pack("<ee", d, m)
        out += bytes(q[j] | (q[j + 16] << 4) for j in range(16))
    return bytes(out)


def q5_0_row(vals):
    """One row of floats -> ggml Q5_0 blocks (f16 d, u32 qh, 16 nibble bytes per 32)."""
    assert len(vals) % 32 == 0
    out = bytearray()
    for b in range(0, len(vals), 32):
        blk = vals[b:b + 32]
        amax = max(abs(v) for v in blk)
        d = _f16_round(amax / 15.0)
        inv = (1.0 / d) if d else 0.0
        q = [max(0, min(31, int(round(v * inv)) + 16)) for v in blk]
        qh = 0
        for j in range(16):
            if q[j] & 16:
                qh |= 1 << j
            if q[j + 16] & 16:
                qh |= 1 << (j + 16)
        out += struct.pack("<eI", d, qh)
        out += bytes((q[j] & 0xF) | ((q[j + 16] & 0xF) << 4) for j in range(16))
    return bytes(out)


def q2_k_row(vals):
    """One row of floats -> ggml Q2_K blocks (scales[16], qs[64], f16 d, f16 dmin per 256)."""
    assert len(vals) % 256 == 0
    out = bytearray()
    for b in range(0, len(vals), 256):
        blk = vals[b:b + 256]
        neg_min = []
        dl_raw = []
        for s_i in range(16):
            sub = blk[s_i * 16:(s_i + 1) * 16]
            nm = max(0.0, -min(sub))
            neg_min.append(nm)
            dl_raw.append(max(0.0, max(sub) + nm) / 3.0)
        d = _f16_round(max(dl_raw) / 15.0)
        dmin = _f16_round(max(neg_min) / 15.0)
        scales = bytearray(16)
        sub_q = []
        for s_i in range(16):
            is_d = max(0, min(15, int(round(dl_raw[s_i] / d)))) if d else 0
            is_m = max(0, min(15, int(round(neg_min[s_i] / dmin)))) if dmin else 0
            scales[s_i] = (is_m << 4) | is_d
            dl = d * is_d
            ml = dmin * is_m
            inv = (1.0 / dl) if dl else 0.0
            sub = blk[s_i * 16:(s_i + 1) * 16]
            sub_q.append([max(0, min(3, int(round((v + ml) * inv)))) for v in sub])
        qs = bytearray(64)
        for half in range(2):
            q_off = half * 32
            s_base = half * 8
            for j in range(4):
                shift = 2 * j
                q0 = sub_q[s_base + 2 * j]
                q1 = sub_q[s_base + 2 * j + 1]
                for l in range(16):
                    qs[q_off + l] |= q0[l] << shift
                    qs[q_off + l + 16] |= q1[l] << shift
        out += bytes(scales) + bytes(qs) + struct.pack("<ee", d, dmin)
    return bytes(out)


def iq4_xs_row(vals):
    """One row of floats -> ggml IQ4_XS blocks (f16 d, u16 scales_h, scales_l[4], qs[128] per 256)."""
    assert len(vals) % 256 == 0
    out = bytearray()
    for b in range(0, len(vals), 256):
        blk = vals[b:b + 256]
        dl_raw = []
        for ib in range(8):
            sub = blk[ib * 32:(ib + 1) * 32]
            vmax = max(sub, key=abs)
            dl_raw.append(vmax / -127.0)
        d = _f16_round(max(abs(x) for x in dl_raw) / 31.0)
        scales_l = bytearray(4)
        scales_h = 0
        qs = bytearray(128)
        for ib in range(8):
            ls = max(0, min(63, int(round(dl_raw[ib] / d)) + 32)) if d else 32
            scales_l[ib // 2] |= (ls & 0xF) << (4 * (ib % 2))
            scales_h |= ((ls >> 4) & 3) << (2 * ib)
            dl = d * (ls - 32)
            sub = blk[ib * 32:(ib + 1) * 32]
            if dl == 0.0:
                k = [8] * 32
            else:
                k = [min(range(16), key=lambda idx: abs(dl * KVALUES_IQ4NL[idx] - v))
                     for v in sub]
            q_off = ib * 16
            for j in range(16):
                qs[q_off + j] = k[j] | (k[j + 16] << 4)
        out += struct.pack("<eH", d, scales_h) + bytes(scales_l) + bytes(qs)
    return bytes(out)


def iq1_s_row(vals, rng):
    """One row of floats -> ggml IQ1_S blocks (f16 d, qs[32], qh[8] u16 per 256)."""
    assert len(vals) % 256 == 0
    out = bytearray()
    for b in range(0, len(vals), 256):
        amax = max(abs(v) for v in vals[b:b + 256])
        d = _f16_round(amax / 16.0)
        out += struct.pack("<e", d) + rng.randbytes(48)
    return bytes(out)


def iq1_m_row(vals, rng):
    """One row of floats -> ggml IQ1_M blocks (qs[32], qh[16], scales[8] with scattered f16 d per 256)."""
    assert len(vals) % 256 == 0
    out = bytearray()
    for b in range(0, len(vals), 256):
        amax = max(abs(v) for v in vals[b:b + 256])
        d = _f16_round(amax / 16.0)
        sd = struct.unpack("<H", struct.pack("<e", d))[0]
        sc = [(rng.randrange(4096) | (((sd >> (4 * k)) & 0xF) << 12)) for k in range(4)]
        out += rng.randbytes(48) + struct.pack("<4H", *sc)
    return bytes(out)


def s(x):
    """A GGUF string: uint64 byte length, then the UTF-8 bytes (no NUL)."""
    b = x if isinstance(x, bytes) else x.encode()
    return struct.pack("<Q", len(b)) + b


def ku(k, v): return s(k) + struct.pack("<II", U32, v)
def ki(k, v): return s(k) + struct.pack("<Ii", I32, v)
def kf(k, v): return s(k) + struct.pack("<If", F32, v)
def ks(k, v): return s(k) + struct.pack("<I", STR) + s(v)
def kb(k, v): return s(k) + struct.pack("<IB", BOOL, 1 if v else 0)


def kas(k, xs):
    # one join, not repeated bytes concatenation: a 250k-entry special list
    # (the quadratic-sort regression fixture) took 12 s to write that way
    return s(k) + struct.pack("<IIQ", ARR, STR, len(xs)) + b"".join(s(x) for x in xs)


def kaf(k, xs): return s(k) + struct.pack("<IIQ", ARR, F32, len(xs)) + struct.pack(f"<{len(xs)}f", *xs)
def kai(k, xs): return s(k) + struct.pack("<IIQ", ARR, I32, len(xs)) + struct.pack(f"<{len(xs)}i", *xs)
def kau(k, xs): return s(k) + struct.pack("<IIQ", ARR, U32, len(xs)) + struct.pack(f"<{len(xs)}I", *xs)
def kau64(k, xs): return s(k) + struct.pack("<IIQ", ARR, U64, len(xs)) + struct.pack(f"<{len(xs)}Q", *xs)
def kab(k, xs): return s(k) + struct.pack("<IIQ", ARR, BOOL, len(xs)) + bytes(1 if x else 0 for x in xs)


def pack(xs):
    """float32 little-endian payload"""
    return struct.pack(f"<{len(xs)}f", *xs)


def ones(n):
    return pack([1.0] * n)


def write_atomic(path, write_fn):
    """Write via a same-directory temp file and atomic os.replace so concurrent
    make -j writers never expose a truncated or half-written fixture."""
    path = os.fspath(path)
    parent = os.path.dirname(path) or "."
    base = os.path.basename(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{base}.tmp.", dir=parent)
    try:
        with os.fdopen(fd, "wb") as f:
            write_fn(f)
        mask = os.umask(0o022)
        os.umask(mask)
        os.chmod(tmp, 0o666 & ~mask)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_gguf(path, tensors, kvs, *, announce=True):
    """Write a GGUF v3 file: `kvs` are encoded metadata entries, `tensors`
    are (name, dims, payload) or (name, dims, payload, ggml_type) with the
    payload already in that type's byte layout. Prints "wrote <path>" unless
    announce is False."""
    meta = b"".join(kvs)
    info, off = b"", 0
    for name, dims, payload, *rest in tensors:
        info += s(name) + struct.pack("<I", len(dims))
        info += b"".join(struct.pack("<Q", d) for d in dims)
        info += struct.pack("<IQ", rest[0] if rest else T_F32, off)
        off = (off + len(payload) + ALIGN - 1) & ~(ALIGN - 1)
    head = struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kvs)) + meta + info

    def _write(f):
        f.write(head + b"\0" * ((-len(head)) % ALIGN))
        for _, _, payload, *_ in tensors:
            f.write(payload)
            f.write(b"\0" * ((-len(payload)) % ALIGN))

    write_atomic(path, _write)
    if announce:
        print(f"wrote {path}")


_SCALAR = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
           F32: "<f", BOOL: "<?", U64: "<Q", I64: "<q", F64: "<d"}


def read_header_typed(f):
    """Parse the header of an open GGUF file: (kv, tensors, end).

    `kv` maps every metadata key to (gguf_type, value): the value decoded to
    Python (arrays as lists, strings decoded with replacement) beside the
    type it was stored as, which a reader needs to apply Runner's rules for
    a key (get_u32). `tensors` is a list of (name, dims, ggml_type, offset)
    in file order, and `end` is the byte offset just past the tensor
    directory; the data section begins at the next multiple of the file's
    alignment. Raises ValueError when the magic is not GGUF."""
    def u32():
        return struct.unpack("<I", f.read(4))[0]

    def u64():
        return struct.unpack("<Q", f.read(8))[0]

    def rstr():
        return f.read(u64()).decode("utf-8", "replace")

    def val(t):
        if t == STR:
            return rstr()
        if t == ARR:
            at, n = u32(), u64()
            return [val(at) for _ in range(n)]
        fmt = _SCALAR[t]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    magic, _version, n_tensors, n_kv = struct.unpack("<IIQQ", f.read(24))
    if magic != GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    kv = {}
    for _ in range(n_kv):
        key = rstr()
        t = u32()
        kv[key] = (t, val(t))
    tensors = []
    for _ in range(n_tensors):
        name = rstr()
        dims = [u64() for _ in range(u32())]
        ttype, offset = u32(), u64()
        tensors.append((name, dims, ttype, offset))
    return kv, tensors, f.tell()


def read_header(f):
    """read_header_typed without the types: (kv, tensors, end) with `kv`
    mapping each key to its value alone."""
    kv, tensors, end = read_header_typed(f)
    return {k: v for k, (_t, v) in kv.items()}, tensors, end


def get_u32(kv, key, default):
    """A u32 metadata value as Runner reads it (gguf.c: gguf_get_u32), from
    a read_header_typed `kv`: an unsigned type within u32 range, a signed
    type that is non-negative and within range, or a finite, non-negative,
    integral float within range; anything else, a bool, string or array
    included, is the default."""
    if key not in kv:
        return default
    t, v = kv[key]
    if t in (U8, U16, U32, U64):
        return v if v <= 0xFFFFFFFF else default
    if t in (I8, I16, I32, I64):
        return v if 0 <= v <= 0xFFFFFFFF else default
    if t in (F32, F64):
        if not math.isfinite(v) or math.copysign(1.0, v) < 0 or v > 0xFFFFFFFF or v != int(v):
            return default
        return int(v)
    return default

