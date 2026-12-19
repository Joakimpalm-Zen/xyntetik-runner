#pragma METAL fp contract(off)
// NemoChonk computes norms, some activations and attention weights in binary64.
// Keep the pragma first. The device library uses safe math with precise functions
// and no contraction. Encode each binary64 value in an unsigned 64-bit integer.
// Each arithmetic operation rounds once to nearest, ties to even. This preserves
// the CPU and CUDA order of operations, including subnormals and signed zeros.
//
// Arithmetic produces a canonical quiet NaN. Conversions between float formats
// may preserve payload bits. The integer conversion truncates and saturates
// outside the int32 range and returns zero for NaN.
#include <metal_stdlib>
using namespace metal;

typedef ulong nc_f64;
constant constexpr ulong NC_F64_SIGN = 0x8000000000000000ul;
constant constexpr ulong NC_F64_INF  = 0x7FF0000000000000ul;
constant constexpr ulong NC_F64_QNAN = 0x7FF8000000000000ul;
constant constexpr ulong NC_F64_FRAC = 0x000FFFFFFFFFFFFFul;

static inline int nc_bitlen64(ulong m) { return 64 - int(clz(m)); }

// a finite nonzero binary64's value as m * 2^e (m < 2^53)
static inline void nc_f64_unpack(nc_f64 a, thread ulong &m, thread int &e) {
    const int ex = int((a >> 52) & 0x7FFul);
    const ulong f = a & NC_F64_FRAC;
    if (ex == 0) { m = f; e = -1074; } else { m = f | (1ul << 52); e = ex - 1075; }
}

// The one rounding step: the binary64 nearest m * 2^e (ties to even), with the sign given. m carries the exact value
// down to its lowest bit, or a "jam" there (the lowest bit set when nonzero bits were shifted out below it): every
// caller leaves that bit below the half-ulp position, so it decides only ties, as a sticky bit does.
static inline nc_f64 nc_f64_round_pack(ulong sign, int e, ulong m) {
    if (m == 0) return sign;
    const int L = nc_bitlen64(m);
    const int s = max(L - 53, -1074 - e);   // the bits dropped: to 53, or to the subnormal quantum 2^-1074
    ulong q;
    if (s <= 0) {
        q = m << (-s);
    } else if (s >= 64) {
        q = (s == 64 && m > 0x8000000000000000ul) ? 1ul : 0ul;
    } else {
        q = m >> s;
        const ulong rem = m & ((1ul << s) - 1ul), hb = 1ul << (s - 1);   // hb: the half-ulp bit
        if (rem > hb || (rem == hb && (q & 1ul))) q += 1ul;
    }
    int E = e + s;
    if (q >= (1ul << 53)) { q >>= 1; E += 1; }   // the round up carried into a new bit (q was all ones: exact)
    if (q >= (1ul << 52)) {
        const int biased = E + 52 + 1023;
        if (biased >= 2047) return sign | NC_F64_INF;
        return sign | (ulong(biased) << 52) | (q & NC_F64_FRAC);
    }
    return sign | q;   // subnormal (E is -1074 here) or an underflow to zero
}

static inline bool nc_f64_isnan(nc_f64 a) { return (a & ~NC_F64_SIGN) > NC_F64_INF; }

static inline nc_f64 nc_f64_add(nc_f64 a, nc_f64 b) {
    ulong sa = a & NC_F64_SIGN, sb = b & NC_F64_SIGN;
    const ulong aa = a & ~NC_F64_SIGN, ab = b & ~NC_F64_SIGN;
    if (aa > NC_F64_INF || ab > NC_F64_INF) return NC_F64_QNAN;
    if (aa == NC_F64_INF) return (ab == NC_F64_INF && sa != sb) ? NC_F64_QNAN : a;
    if (ab == NC_F64_INF) return b;
    if (aa == 0) return ab == 0 ? (sa & sb) : b;   // +0 + -0 is +0, -0 + -0 is -0
    if (ab == 0) return a;
    ulong ma, mb; int ea, eb;
    nc_f64_unpack(a, ma, ea);
    nc_f64_unpack(b, mb, eb);
    // both leading bits at bit 61: a 53-bit significand's lowest bit then sits at bit 9, so an alignment shift of up to
    // 9 is exact, and a longer one (jammed) leaves the difference at 2^60 or more, the jam far below the half ulp
    int la = nc_bitlen64(ma), lb = nc_bitlen64(mb);
    ma <<= (62 - la); ea -= (62 - la);
    mb <<= (62 - lb); eb -= (62 - lb);
    if (eb > ea || (eb == ea && mb > ma)) {
        ulong tm = ma; ma = mb; mb = tm;
        int te = ea; ea = eb; eb = te;
        ulong ts = sa; sa = sb; sb = ts;
    }
    const int d = ea - eb;
    ulong mbj;
    if (d == 0) mbj = mb;
    else if (d >= 64) mbj = 1ul;
    else mbj = (mb >> d) | (((mb & ((1ul << d) - 1ul)) != 0) ? 1ul : 0ul);
    if (sa == sb) return nc_f64_round_pack(sa, ea, ma + mbj);
    const ulong diff = ma - mbj;
    if (diff == 0) return 0ul;   // x - x is +0 in round-to-nearest
    return nc_f64_round_pack(sa, ea, diff);
}

static inline nc_f64 nc_f64_neg(nc_f64 a) { return a ^ NC_F64_SIGN; }
static inline nc_f64 nc_f64_sub(nc_f64 a, nc_f64 b) {
    if (nc_f64_isnan(b)) return NC_F64_QNAN;
    return nc_f64_add(a, nc_f64_neg(b));
}

// the 128-bit product of two 64-bit integers, from 32-bit limbs
static inline void nc_mul64x64(ulong a, ulong b, thread ulong &hi, thread ulong &lo) {
    const ulong a0 = a & 0xFFFFFFFFul, a1 = a >> 32, b0 = b & 0xFFFFFFFFul, b1 = b >> 32;
    const ulong p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const ulong mid = (p00 >> 32) + (p01 & 0xFFFFFFFFul) + (p10 & 0xFFFFFFFFul);
    lo = (p00 & 0xFFFFFFFFul) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

static inline nc_f64 nc_f64_mul(nc_f64 a, nc_f64 b) {
    const ulong s = (a ^ b) & NC_F64_SIGN;
    const ulong aa = a & ~NC_F64_SIGN, ab = b & ~NC_F64_SIGN;
    if (aa > NC_F64_INF || ab > NC_F64_INF) return NC_F64_QNAN;
    if (aa == NC_F64_INF) return ab == 0 ? NC_F64_QNAN : (s | NC_F64_INF);
    if (ab == NC_F64_INF) return aa == 0 ? NC_F64_QNAN : (s | NC_F64_INF);
    if (aa == 0 || ab == 0) return s;
    ulong ma, mb; int ea, eb;
    nc_f64_unpack(a, ma, ea);
    nc_f64_unpack(b, mb, eb);
    ulong hi, lo;
    nc_mul64x64(ma, mb, hi, lo);
    int e = ea + eb;
    ulong m;
    if (hi == 0) {
        m = lo;
    } else {
        // keep the top 64 bits, the rest jammed into the lowest (below the half-ulp bit)
        const int k = nc_bitlen64(hi);
        m = (hi << (64 - k)) | (lo >> k);
        if ((lo & ((1ul << k) - 1ul)) != 0) m |= 1ul;
        e += k;
    }
    return nc_f64_round_pack(s, e, m);
}

static inline nc_f64 nc_f64_div(nc_f64 a, nc_f64 b) {
    const ulong s = (a ^ b) & NC_F64_SIGN;
    const ulong aa = a & ~NC_F64_SIGN, ab = b & ~NC_F64_SIGN;
    if (aa > NC_F64_INF || ab > NC_F64_INF) return NC_F64_QNAN;
    if (aa == NC_F64_INF) return ab == NC_F64_INF ? NC_F64_QNAN : (s | NC_F64_INF);
    if (ab == NC_F64_INF) return s;
    if (ab == 0) return aa == 0 ? NC_F64_QNAN : (s | NC_F64_INF);
    if (aa == 0) return s;
    ulong ma, mb; int ea, eb;
    nc_f64_unpack(a, ma, ea);
    nc_f64_unpack(b, mb, eb);
    int la = nc_bitlen64(ma), lb = nc_bitlen64(mb);
    ma <<= (53 - la); ea -= (53 - la);   // both significands in [2^52, 2^53)
    mb <<= (53 - lb); eb -= (53 - lb);
    ulong r = ma;
    int e = ea - eb;
    if (r < mb) { r <<= 1; e -= 1; }
    // 57 quotient bits by restoring division (r stays under 2 mb < 2^54), the remainder jammed into the lowest
    ulong q = 0;
    for (int i = 0; i < 57; i++) {
        q <<= 1;
        if (r >= mb) { r -= mb; q |= 1ul; }
        r <<= 1;
    }
    if (r != 0) q |= 1ul;
    return nc_f64_round_pack(s, e - 56, q);
}

// (double)f: exact
static inline nc_f64 nc_f64_from_f32(float f) {
    const uint u = as_type<uint>(f);
    const ulong s = ulong(u & 0x80000000u) << 32;
    const uint ex = (u >> 23) & 0xFFu, fr = u & 0x7FFFFFu;
    if (ex == 255u) return fr ? (s | NC_F64_QNAN | (ulong(fr) << 29)) : (s | NC_F64_INF);
    if (ex == 0u) return fr ? nc_f64_round_pack(s, -149, ulong(fr)) : s;
    return s | (ulong(ex + 896u) << 52) | (ulong(fr) << 29);
}

// (double)i: exact
static inline nc_f64 nc_f64_from_i32(int i) {
    if (i == 0) return 0ul;
    const ulong s = i < 0 ? NC_F64_SIGN : 0ul;
    const ulong m = i < 0 ? ulong(-long(i)) : ulong(i);
    return nc_f64_round_pack(s, 0, m);
}

// __double2float_rn: round to nearest, ties to even, float subnormals included
static inline float nc_f64_to_f32(nc_f64 d) {
    const uint sf = uint((d & NC_F64_SIGN) >> 32);
    const ulong ad = d & ~NC_F64_SIGN;
    if (ad > NC_F64_INF) return as_type<float>(sf | 0x7FC00000u | uint((ad >> 29) & 0x3FFFFFul));
    if (ad == NC_F64_INF) return as_type<float>(sf | 0x7F800000u);
    if (ad == 0) return as_type<float>(sf);
    ulong m; int e;
    nc_f64_unpack(d, m, e);
    const int L = nc_bitlen64(m);
    const int s = max(L - 24, -149 - e);
    ulong q;
    if (s <= 0) {
        q = m << (-s);
    } else if (s >= 64) {
        q = (s == 64 && m > 0x8000000000000000ul) ? 1ul : 0ul;
    } else {
        q = m >> s;
        const ulong rem = m & ((1ul << s) - 1ul), hb = 1ul << (s - 1);   // hb: the half-ulp bit
        if (rem > hb || (rem == hb && (q & 1ul))) q += 1ul;
    }
    int E = e + s;
    if (q >= (1ul << 24)) { q >>= 1; E += 1; }
    if (q >= (1ul << 23)) {
        const int biased = E + 23 + 127;
        if (biased >= 255) return as_type<float>(sf | 0x7F800000u);
        return as_type<float>(sf | (uint(biased) << 23) | uint(q & 0x7FFFFFul));
    }
    return as_type<float>(sf | uint(q));
}

// (int)d: toward zero; saturating out of range and 0 for a NaN (limits above)
static inline int nc_f64_to_i32(nc_f64 d) {
    const ulong ad = d & ~NC_F64_SIGN;
    const bool neg = (d & NC_F64_SIGN) != 0;
    if (ad > NC_F64_INF) return 0;
    if (ad == NC_F64_INF) return neg ? int(0x80000000u) : 0x7FFFFFFF;
    if (ad == 0) return 0;
    ulong m; int e;
    nc_f64_unpack(d, m, e);
    ulong v;
    if (e >= 0) {
        if (e > 31) v = 0xFFFFFFFFFFFFFFFFul;
        else { v = m << e; if ((v >> e) != m) v = 0xFFFFFFFFFFFFFFFFul; }
    } else {
        v = (-e >= 64) ? 0ul : (m >> (-e));
    }
    if (neg) return v >= 0x80000000ul ? int(0x80000000u) : -int(v);
    return v >= 0x7FFFFFFFul ? 0x7FFFFFFF : int(v);
}

static inline bool nc_f64_lt(nc_f64 a, nc_f64 b) {
    if (nc_f64_isnan(a) || nc_f64_isnan(b)) return false;
    const ulong aa = a & ~NC_F64_SIGN, ab = b & ~NC_F64_SIGN;
    if (aa == 0 && ab == 0) return false;
    const bool sa = (a & NC_F64_SIGN) != 0, sb = (b & NC_F64_SIGN) != 0;
    if (sa != sb) return sa;
    return sa ? (aa > ab) : (aa < ab);
}
static inline bool nc_f64_gt(nc_f64 a, nc_f64 b) { return nc_f64_lt(b, a); }
static inline bool nc_f64_eq(nc_f64 a, nc_f64 b) {
    if (nc_f64_isnan(a) || nc_f64_isnan(b)) return false;
    return a == b || ((a | b) & ~NC_F64_SIGN) == 0;
}
static inline bool nc_f64_le(nc_f64 a, nc_f64 b) { return nc_f64_lt(a, b) || nc_f64_eq(a, b); }
static inline bool nc_f64_ge(nc_f64 a, nc_f64 b) { return nc_f64_gt(a, b) || nc_f64_eq(a, b); }

// The device flushes subnormal operands and results to zero. Inspect
// the bits directly and recompute those operations in software on the
// device. Binary64 has enough precision to round these two-float
// operations to binary32. Square root uses an integer root below.
static inline bool nc_f32_subn(uint u) { return (u & 0x7F800000u) == 0u && (u & 0x007FFFFFu) != 0u; }
static inline bool nc_f32_nz(uint u)   { return (u & 0x7FFFFFFFu) != 0u; }
static inline bool nc_f32_tiny(uint u) { return (u & 0x7F800000u) <= 0x00800000u; }   // exponent field 0 or 1
static inline bool nc_f32_nan(uint u)  { return (u & 0x7FFFFFFFu) > 0x7F800000u; }

static inline float nc_fneg(float a) { return as_type<float>(as_type<uint>(a) ^ 0x80000000u); }
static inline float nc_fabs(float a) { return as_type<float>(as_type<uint>(a) & 0x7FFFFFFFu); }

static inline float nc_fadd(float a, float b) {
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    const float r = a + b;
    if (nc_f32_subn(ua) || nc_f32_subn(ub) || (nc_f32_tiny(as_type<uint>(r)) && nc_f32_nz(ua) && nc_f32_nz(ub)))
        return nc_f64_to_f32(nc_f64_add(nc_f64_from_f32(a), nc_f64_from_f32(b)));
    return r;
}
static inline float nc_fsub(float a, float b) { return nc_fadd(a, nc_fneg(b)); }
static inline float nc_fmul(float a, float b) {
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    const float r = a * b;
    if (nc_f32_subn(ua) || nc_f32_subn(ub) || (nc_f32_tiny(as_type<uint>(r)) && nc_f32_nz(ua) && nc_f32_nz(ub)))
        return nc_f64_to_f32(nc_f64_mul(nc_f64_from_f32(a), nc_f64_from_f32(b)));
    return r;
}
static inline float nc_fdiv(float a, float b) {
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    const float r = a / b;
    if (nc_f32_subn(ua) || nc_f32_subn(ub) || (nc_f32_tiny(as_type<uint>(r)) && nc_f32_nz(ua)))
        return nc_f64_to_f32(nc_f64_div(nc_f64_from_f32(a), nc_f64_from_f32(b)));
    return r;
}
// sqrt of a subnormal: m 2^-149 = M 2^E with E even and M under 2^62, so sqrt = isqrt(M) 2^(E/2), the remainder a
// sticky bit; the 31-bit root and that bit make an exact binary64 that rounds once to the float
static inline float nc_fsqrt(float a) {
    const uint ua = as_type<uint>(a);
    if (!nc_f32_subn(ua)) return sqrt(a);
    if (ua & 0x80000000u) return as_type<float>(0x7FC00000u);
    ulong m = ulong(ua & 0x007FFFFFu);
    int e = -149;
    int sh = 62 - nc_bitlen64(m);
    if (((e - sh) & 1) != 0) sh -= 1;
    m <<= sh; e -= sh;
    ulong root = 0, rem = 0;
    for (int i = 31; i >= 0; i--) {   // bit-by-bit integer square root of m (< 2^62): 31 root bits
        rem = (rem << 2) | ((m >> (2 * i)) & 3ul);
        const ulong t = (root << 2) | 1ul;
        root <<= 1;
        if (rem >= t) { rem -= t; root |= 1ul; }
    }
    const ulong q = (root << 1) | (rem != 0 ? 1ul : 0ul);
    return nc_f64_to_f32(nc_f64_round_pack(0ul, e / 2 - 1, q));
}
// a > b, a < b, max: as IEEE compares them, subnormals included
static inline bool nc_fgt(float a, float b) {
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    if (nc_f32_nan(ua) || nc_f32_nan(ub)) return false;
    if (!nc_f32_nz(ua) && !nc_f32_nz(ub)) return false;
    const bool sa = (ua & 0x80000000u) != 0u, sb = (ub & 0x80000000u) != 0u;
    if (sa != sb) return sb;
    return sa ? ((ua & 0x7FFFFFFFu) < (ub & 0x7FFFFFFFu)) : ((ua & 0x7FFFFFFFu) > (ub & 0x7FFFFFFFu));
}
static inline bool nc_flt(float a, float b) { return nc_fgt(b, a); }

// The arithmetic gate's entry point (tests/test_metal_softf64.m): op over n pairs of bit patterns. Float and int
// operands and results ride in the low 32 bits.
kernel void k_nc_f64_ops(device const ulong *a [[buffer(0)]], device const ulong *b [[buffer(1)]],
                         device ulong *y [[buffer(2)]], constant uint &op [[buffer(3)]],
                         constant uint &n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const ulong x = a[i], z = b[i];
    ulong r = 0;
    switch (op) {
    case 0: r = nc_f64_add(x, z); break;
    case 1: r = nc_f64_sub(x, z); break;
    case 2: r = nc_f64_mul(x, z); break;
    case 3: r = nc_f64_div(x, z); break;
    case 4: r = nc_f64_from_f32(as_type<float>(uint(x))); break;
    case 5: r = ulong(as_type<uint>(nc_f64_to_f32(x))); break;
    case 6: r = nc_f64_from_i32(as_type<int>(uint(x))); break;
    case 7: r = ulong(as_type<uint>(nc_f64_to_i32(x))); break;
    case 8:
        r = ulong(nc_f64_lt(x, z)) | (ulong(nc_f64_gt(x, z)) << 1) | (ulong(nc_f64_le(x, z)) << 2) |
            (ulong(nc_f64_ge(x, z)) << 3) | (ulong(nc_f64_eq(x, z)) << 4) | (ulong(!nc_f64_eq(x, z)) << 5);
        break;
    // the native single-precision operations the kernels use, held to IEEE round-to-nearest by the same gate
    case 9:  r = ulong(as_type<uint>(as_type<float>(uint(x)) / as_type<float>(uint(z)))); break;
    case 10: r = ulong(as_type<uint>(sqrt(as_type<float>(uint(x))))); break;
    case 11: r = ulong(as_type<uint>(as_type<float>(uint(x)) + as_type<float>(uint(z)))); break;
    case 12: r = ulong(as_type<uint>(as_type<float>(uint(x)) * as_type<float>(uint(z)))); break;
    // the guarded forms, which must match everywhere
    case 13: r = ulong(as_type<uint>(nc_fdiv(as_type<float>(uint(x)), as_type<float>(uint(z))))); break;
    case 14: r = ulong(as_type<uint>(nc_fsqrt(as_type<float>(uint(x))))); break;
    case 15: r = ulong(as_type<uint>(nc_fadd(as_type<float>(uint(x)), as_type<float>(uint(z))))); break;
    case 16: r = ulong(as_type<uint>(nc_fmul(as_type<float>(uint(x)), as_type<float>(uint(z))))); break;
    case 17: r = ulong(as_type<uint>(nc_fsub(as_type<float>(uint(x)), as_type<float>(uint(z))))); break;
    case 18: {   // compares: native (low bits) and guarded (high bits)
        const float fa = as_type<float>(uint(x)), fz = as_type<float>(uint(z));
        r = ulong(fa > fz) | (ulong(fa < fz) << 1) | (ulong(nc_fgt(fa, fz)) << 8) | (ulong(nc_flt(fa, fz)) << 9);
        break;
    }
    case 19: {
        const float f = as_type<float>(uint(x));
        r = ulong(as_type<uint>(nc_fneg(f))) | (ulong(as_type<uint>(nc_fabs(f))) << 32);
        break;
    }
    default: break;
    }
    y[i] = r;
}
