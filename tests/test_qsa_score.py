"""R22.11 PR 3b: Qwen4's canonical indexer scores and selection, bit for bit.

src/qsa_score.c is the one copy of the score every route's selection is held to, a strict object (fast math and
contraction off) on every build. These tests hold its every output bit to an exact reference: the tree written in
src/qsa_score.h evaluated here with exact rationals, each operation rounded once to float32 (round half to even), as
IEEE-754 specifies for fmaf, +, * and /. A build whose object reorders, contracts or uses a reciprocal fails here,
whatever its flags, so every build that runs this test computes the same bits.

The rows cover what a selection turns on: exact ties at the cut (equal keys give bit-equal scores, and the lowest
indices are kept), the zero plateau relu makes (many scores exactly +0, the lowest-index rule deciding), a dot of
negative zero, and a width with a tail past the last 32-wide step.
"""
import math
import os
import pathlib
import struct
import subprocess
import sys
from fractions import Fraction

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXE = ROOT / ("test-qsa-score.exe" if sys.platform == "win32" else "test-qsa-score")

pytestmark = pytest.mark.skipif(not EXE.exists(), reason="test-qsa-score not built (make test builds it)")


def f32(x):
    """A Python float or an exact rational, rounded once to the nearest float32 (ties to even)."""
    x = Fraction(x)
    if x == 0:
        return 0.0
    neg, a = x < 0, abs(x)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    while Fraction(2) ** e > a:
        e -= 1
    while Fraction(2) ** (e + 1) <= a:
        e += 1
    e = max(e, -126)                      # below it the quantum is 2^-149 (subnormals)
    ulp = Fraction(2) ** (e - 23)
    m = a / ulp
    n = m.numerator // m.denominator
    r = m - n
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and n % 2 == 1):
        n += 1
    v = n * ulp
    assert v < Fraction(2) ** 128, "overflow in a test input"
    return -float(v) if neg else float(v)


def fma(a, b, c):
    return f32(Fraction(a) * Fraction(b) + Fraction(c))


def add(a, b):
    return f32(Fraction(a) + Fraction(b))


def mul(a, b):
    return f32(Fraction(a) * Fraction(b))


def div(a, b):
    return f32(Fraction(a) / Fraction(b))


def sqrt_f32(n):
    """sqrtf of an integer, correctly rounded: an irrational root is never exactly halfway, so a floor at 2^-200 decides."""
    s = math.isqrt(n << 400)
    if s * s == n << 400:
        return f32(Fraction(s, 1 << 200))
    lo, hi = f32(Fraction(s, 1 << 200)), f32(Fraction(s + 1, 1 << 200))
    assert lo == hi, "the root sits too near a rounding boundary to decide at this precision"
    return lo


def dot(q, k):
    """The tree in src/qsa_score.h."""
    D = len(q)
    a, b, c, d = [0.0] * 8, [0.0] * 8, [0.0] * 8, [0.0] * 8
    i = 0
    while i + 32 <= D:
        for l in range(8):
            a[l] = fma(q[i + l], k[i + l], a[l])
            b[l] = fma(q[i + 8 + l], k[i + 8 + l], b[l])
            c[l] = fma(q[i + 16 + l], k[i + 16 + l], c[l])
            d[l] = fma(q[i + 24 + l], k[i + 24 + l], d[l])
        i += 32
    v = [add(add(a[l], b[l]), add(c[l], d[l])) for l in range(8)]
    s = add(add(add(v[0], v[4]), add(v[2], v[6])), add(add(v[1], v[5]), add(v[3], v[7])))
    for j in range(i, D):
        s = add(s, mul(q[j], k[j]))
    return s


def score(q, key, H, D):
    s = 0.0
    for h in range(H):
        t = dot(q[h * D:(h + 1) * D], key)
        s = add(s, t if t > 0 else 0.0)
    return div(s, sqrt_f32(D))


def select(q, keys, H, D, gb):
    sc = [score(q, k, H, D) for k in keys]
    cut = sorted(sc, reverse=True)[gb - 1]
    at_cut = gb - sum(1 for s in sc if s > cut)
    keep, dropped = [], -3.4028234663852886e38
    for s in sc:
        kept = s > cut
        if not kept and s == cut and at_cut > 0:
            kept, at_cut = True, at_cut - 1
        keep.append(1 if kept else 0)
        if not kept and s > dropped:
            dropped = s
    return sc, keep, add(cut, -dropped)


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def run(q, keys, H, D, gb):
    cg = len(keys)
    blob = struct.pack("<4i", H, D, cg, gb) + struct.pack(f"<{H * D}f", *q) + \
        b"".join(struct.pack(f"<{D}f", *k) for k in keys)
    p = subprocess.run([str(EXE)], input=blob, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    out = p.stdout
    assert len(out) == 4 * cg + cg + 4
    sc = list(struct.unpack(f"<{cg}I", out[:4 * cg]))
    keep = list(out[4 * cg:5 * cg])
    gap = struct.unpack("<I", out[5 * cg:])[0]
    return sc, keep, gap


def check(q, keys, H, D, gb):
    q = [f32(x) for x in q]
    keys = [[f32(x) for x in k] for k in keys]
    want_sc, want_keep, want_gap = select(q, keys, H, D, gb)
    got_sc, got_keep, got_gap = run(q, keys, H, D, gb)
    wrong = [g for g in range(len(keys)) if got_sc[g] != bits(want_sc[g])]
    assert not wrong, f"scores differ at groups {wrong[:8]}: got {[hex(got_sc[g]) for g in wrong[:4]]}, " \
                      f"want {[hex(bits(want_sc[g])) for g in wrong[:4]]}"
    assert got_keep == want_keep
    assert got_gap == bits(want_gap)
    return want_sc, want_keep


def rng_vals(seed, n, scale=1.0):
    """A fixed pseudo-random stream (an LCG), so the cases need nothing beyond the standard library."""
    x, out = seed & 0xFFFFFFFF, []
    for _ in range(n):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        out.append(scale * ((x / 2**32) * 2 - 1))
    return out


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_rows_match_the_exact_tree(seed):
    H, D, cg, gb = 4, 128, 37, 8          # the admitted geometry's head count and width
    q = rng_vals(seed, H * D)
    keys = [rng_vals(seed * 1000 + g, D) for g in range(cg)]
    check(q, keys, H, D, gb)


def test_exact_ties_at_the_cut_keep_the_lowest_indices():
    H, D, gb = 4, 128, 5
    q = rng_vals(11, H * D)
    a, b, c = rng_vals(21, D), rng_vals(22, D), rng_vals(23, D)
    by = {name: score([f32(x) for x in q], [f32(x) for x in k], H, D) for name, k in (("a", a), ("b", b), ("c", c))}
    hi, mid, lo = sorted(by, key=by.get, reverse=True)
    keyof = {"a": a, "b": b, "c": c}
    pattern = [lo, mid, hi, mid, lo, mid, hi, mid, lo, mid, hi, mid]   # 3 above the cut, 6 at it, 3 below
    sc, keep = check(q, [keyof[n] for n in pattern], H, D, gb)
    cut = sorted(sc, reverse=True)[gb - 1]
    tied = [g for g, s in enumerate(sc) if s == cut]
    assert len(tied) == 6 and sum(keep[g] for g in tied) == 2, "the case must straddle the cut with a tie"
    assert [keep[g] for g in tied] == [1, 1, 0, 0, 0, 0]


def test_the_zero_plateau_keeps_the_lowest_indices():
    H, D, gb = 4, 128, 6
    q = [abs(x) + 0.01 for x in rng_vals(31, H * D)]           # every query element positive
    neg = [-(abs(x) + 0.01) for x in rng_vals(32, D)]           # every dot negative: the score is +0
    pos = [abs(x) + 0.01 for x in rng_vals(33, D)]
    keys = [neg, pos, neg, neg, pos, neg, neg, neg, neg, neg]   # 2 positive, 8 on the plateau
    sc, keep = check(q, keys, H, D, gb)
    assert sum(1 for s in sc if s == 0.0) == 8 and sorted(sc, reverse=True)[gb - 1] == 0.0
    assert keep == [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]   # both positives, then the four lowest zeros (0, 2, 3, 5)


def test_a_dot_of_negative_zero_scores_positive_zero():
    H, D, gb = 2, 32, 1
    q = [-0.0] * (H * D)
    keys = [[0.0] * D, rng_vals(41, D), [-0.0] * D]
    got_sc, _, _ = run(q, keys, H, D, gb)
    assert got_sc[0] == 0 and got_sc[2] == 0, "a zero score is +0"
    check(q, keys, H, D, gb)


def test_a_width_with_a_tail_past_the_last_step():
    H, D, cg, gb = 2, 40, 9, 3            # 32 by the tree, then 8 in index order
    q = rng_vals(51, H * D, scale=3.0)
    keys = [rng_vals(60 + g, D, scale=0.5) for g in range(cg)]
    check(q, keys, H, D, gb)
