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

// ---- guarded binary32 begin: binary64 in software and the binary32 operations it guards. The Inkling library
// splices this section, its text, ahead of its own kernels (metal_library.h ink2_library), whose CPU-order
// DeltaNet heads need the CPU's subnormals; keep it self-contained.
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
// fmaf: a * b + c rounded once. The native fma where it is exact (normal operands, a result clear of the subnormal
// range); otherwise the product exact in binary64 (24 x 24 bits), the sum rounded to odd there (53 >= 24 + 2 bits, so
// the final rounding to binary32 is the correctly rounded one) and rounded once to binary32
static inline nc_f64 nc_f64_round_pack_odd(ulong sign, int e, ulong m) {
    if (m == 0) return sign;
    const int L = nc_bitlen64(m);
    const int s = max(L - 53, -1074 - e);
    ulong q;
    if (s <= 0) q = m << (-s);
    else if (s >= 64) q = 1ul;   // nonzero below the smallest quantum: the odd one
    else q = (m >> s) | (((m & ((1ul << s) - 1ul)) != 0) ? 1ul : 0ul);
    const int E = e + s;
    if (q >= (1ul << 52)) {
        const int biased = E + 52 + 1023;
        if (biased >= 2047) return sign | NC_F64_INF;
        return sign | (ulong(biased) << 52) | (q & NC_F64_FRAC);
    }
    return sign | q;
}
static inline nc_f64 nc_f64_add_odd(nc_f64 a, nc_f64 b) {   // finite operands (nc_ffma's soft path)
    ulong sa = a & NC_F64_SIGN, sb = b & NC_F64_SIGN;
    const ulong aa = a & ~NC_F64_SIGN, ab = b & ~NC_F64_SIGN;
    if (aa == 0) return ab == 0 ? (sa & sb) : b;
    if (ab == 0) return a;
    ulong ma, mb; int ea, eb;
    nc_f64_unpack(a, ma, ea);
    nc_f64_unpack(b, mb, eb);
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
    if (sa == sb) return nc_f64_round_pack_odd(sa, ea, ma + mbj);   // both under 2^62: no carry out
    const ulong diff = ma - mbj;
    if (diff == 0) return 0ul;
    return nc_f64_round_pack_odd(sa, ea, diff);
}
static inline float nc_ffma(float a, float b, float c) {
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b), uc = as_type<uint>(c);
    const float r = fma(a, b, c);
    if (nc_f32_subn(ua) || nc_f32_subn(ub) || nc_f32_subn(uc) || nc_f32_tiny(as_type<uint>(r))) {
        const nc_f64 p = nc_f64_mul(nc_f64_from_f32(a), nc_f64_from_f32(b)), pc = nc_f64_from_f32(c);
        if ((p & ~NC_F64_SIGN) >= NC_F64_INF || (pc & ~NC_F64_SIGN) >= NC_F64_INF)   // an infinity or NaN: exact
            return nc_f64_to_f32(nc_f64_add(p, pc));
        return nc_f64_to_f32(nc_f64_add_odd(p, pc));
    }
    return r;
}
// ---- guarded binary32 end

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
    // fma: a in x's low half, c in its high half, b in z's low half; native (20) and guarded (21)
    case 20: r = ulong(as_type<uint>(fma(as_type<float>(uint(x)), as_type<float>(uint(z)), as_type<float>(uint(x >> 32))))); break;
    case 21: r = ulong(as_type<uint>(nc_ffma(as_type<float>(uint(x)), as_type<float>(uint(z)), as_type<float>(uint(x >> 32))))); break;
    default: break;
    }
    y[i] = r;
}

// ---------------------------------------------------------------------------------------------------------------------
// NemoChonk's device kernels. Each is nemochonk_cuda.cu's kernel of the same name, operation for operation: its
// binary64 arithmetic in nc_f64, its float arithmetic through the guarded forms, its compares on the bits, and its
// reductions in the CUDA kernel's own order (a simdgroup is a warp: 32 lanes, the same shuffle tree). The parameters
// are the CUDA kernel's, in order, one buffer index each (metal.m's gpu_nc_launch binds them).
// ---------------------------------------------------------------------------------------------------------------------

static __attribute__((noinline)) float nc_fadd_slow(float a, float b) {
    return nc_f64_to_f32(nc_f64_add(nc_f64_from_f32(a), nc_f64_from_f32(b)));
}
static __attribute__((noinline)) float nc_fmul_slow(float a, float b) {
    return nc_f64_to_f32(nc_f64_mul(nc_f64_from_f32(a), nc_f64_from_f32(b)));
}
static inline float nc_fadd_mv(float a, float b) {
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    const float r = a + b;
    if (nc_f32_subn(ua) || nc_f32_subn(ub) || (nc_f32_tiny(as_type<uint>(r)) && nc_f32_nz(ua) && nc_f32_nz(ub)))
        return nc_fadd_slow(a, b);
    return r;
}
static inline float nc_fsub_mv(float a, float b) { return nc_fadd_mv(a, nc_fneg(b)); }
static inline float nc_fmul_mv(float a, float b) {
    const uint ua = as_type<uint>(a), ub = as_type<uint>(b);
    const float r = a * b;
    if (nc_f32_subn(ua) || nc_f32_subn(ub) || (nc_f32_tiny(as_type<uint>(r)) && nc_f32_nz(ua) && nc_f32_nz(ub)))
        return nc_fmul_slow(a, b);
    return r;
}
static inline float nc_fmul_q8(float q, float x) {
    const uint ux = as_type<uint>(x);
    const float r = q * x;
    if (nc_f32_subn(ux) || (nc_f32_tiny(as_type<uint>(r)) && q != 0.0f && nc_f32_nz(ux)))
        return nc_fmul_slow(q, x);
    return r;
}

constant constexpr nc_f64 NC_D_LN2_HI = 0x3FE62E42FEE00000ul;
constant constexpr nc_f64 NC_D_LN2_LO = 0x3DEA39EF35793C76ul;
constant constexpr nc_f64 NC_D_INV_LN2 = 0x3FF71547652B82FEul;
constant constexpr nc_f64 NC_D_C13 = 0x3DE6124613A86D09ul;   // 1/13!
constant constexpr nc_f64 NC_D_C12 = 0x3E21EED8EFF8D898ul;
constant constexpr nc_f64 NC_D_C11 = 0x3E5AE64567F544E4ul;
constant constexpr nc_f64 NC_D_C10 = 0x3E927E4FB7789F5Cul;
constant constexpr nc_f64 NC_D_C9 = 0x3EC71DE3A556C734ul;
constant constexpr nc_f64 NC_D_C8 = 0x3EFA01A01A01A01Aul;
constant constexpr nc_f64 NC_D_C7 = 0x3F2A01A01A01A01Aul;
constant constexpr nc_f64 NC_D_C6 = 0x3F56C16C16C16C17ul;
constant constexpr nc_f64 NC_D_C5 = 0x3F81111111111111ul;
constant constexpr nc_f64 NC_D_C4 = 0x3FA5555555555555ul;
constant constexpr nc_f64 NC_D_C3 = 0x3FC5555555555555ul;   // 1/3!
constant constexpr nc_f64 NC_D_HALF = 0x3FE0000000000000ul;
constant constexpr nc_f64 NC_D_MHALF = 0xBFE0000000000000ul;
constant constexpr nc_f64 NC_D_ONE = 0x3FF0000000000000ul;
constant constexpr nc_f64 NC_D_TWO = 0x4000000000000000ul;
constant constexpr nc_f64 NC_D_ZERO = 0x0000000000000000ul;
constant constexpr nc_f64 NC_D_THIRD = 0x3FD5555555555555ul;
constant constexpr nc_f64 NC_D_X709 = 0x4086280000000000ul;
constant constexpr nc_f64 NC_D_XM745 = 0xC087480000000000ul;
constant constexpr nc_f64 NC_D_X89 = 0x4056400000000000ul;
constant constexpr nc_f64 NC_D_XM104 = 0xC05A000000000000ul;
constant constexpr nc_f64 NC_D_X20 = 0x4034000000000000ul;
constant constexpr nc_f64 NC_D_XM20 = 0xC034000000000000ul;
constant constexpr nc_f64 NC_D_E4 = 0x3F1A36E2EB1C432Dul;    // 1e-4
constant constexpr nc_f64 NC_D_XM_E4 = 0xBF1A36E2EB1C432Dul;
constant constexpr nc_f64 NC_D_SQRT2 = 0x3FF6A09E667F3BCDul;
constant constexpr nc_f64 NC_D_L15 = 0x3FC1111111111111ul;   // 2/15
constant constexpr nc_f64 NC_D_L13 = 0x3FC3B13B13B13B14ul;
constant constexpr nc_f64 NC_D_L11 = 0x3FC745D1745D1746ul;
constant constexpr nc_f64 NC_D_L9 = 0x3FCC71C71C71C71Cul;
constant constexpr nc_f64 NC_D_L7 = 0x3FD2492492492492ul;
constant constexpr nc_f64 NC_D_L5 = 0x3FD999999999999Aul;
constant constexpr nc_f64 NC_D_L3 = 0x3FE5555555555555ul;    // 2/3
constant constexpr nc_f64 NC_D_LN2 = 0x3FE62E42FEFA39EFul;

static inline float nc_bf16_to_f32(ushort h) { return as_type<float>(uint(h) << 16); }
static inline float nc_f16_to_f32(ushort h) {
    uint sign = uint(h & 0x8000u) << 16, ex = (uint(h) >> 10) & 0x1Fu, mant = uint(h) & 0x03FFu;
    if (ex == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        while ((mant & 0x0400u) == 0u) { mant <<= 1; ex--; }
        ex++;
        mant &= ~0x0400u;
        return as_type<float>(sign | ((ex + (127u - 15u)) << 23) | (mant << 13));
    }
    if (ex == 31u) return as_type<float>(mant ? (sign | 0x7FC00000u | (mant << 13)) : (sign | 0x7F800000u));
    return as_type<float>(sign | ((ex + (127u - 15u)) << 23) | (mant << 13));
}

// the exp polynomial's 14 steps (pmath.h's, as the CUDA twins write them)
static inline nc_f64 nc_exp_poly(nc_f64 r) {
    nc_f64 p = NC_D_C13;
    p = nc_f64_add(nc_f64_mul(p, r), NC_D_C12);
    p = nc_f64_add(nc_f64_mul(p, r), NC_D_C11);
    p = nc_f64_add(nc_f64_mul(p, r), NC_D_C10);
    p = nc_f64_add(nc_f64_mul(p, r), NC_D_C9);
    p = nc_f64_add(nc_f64_mul(p, r), NC_D_C8);
    p = nc_f64_add(nc_f64_mul(p, r), NC_D_C7);
    p = nc_f64_add(nc_f64_mul(p, r), NC_D_C6);
    p = nc_f64_add(nc_f64_mul(p, r), NC_D_C5);
    p = nc_f64_add(nc_f64_mul(p, r), NC_D_C4);
    p = nc_f64_add(nc_f64_mul(p, r), NC_D_C3);
    p = nc_f64_add(nc_f64_mul(p, r), NC_D_HALF);
    p = nc_f64_add(nc_f64_mul(p, r), NC_D_ONE);
    p = nc_f64_add(nc_f64_mul(p, r), NC_D_ONE);
    return p;
}

static inline nc_f64 nc_pm_ldexp2_d(nc_f64 x, int k) {
    while (k > 1000) { x = nc_f64_mul(x, ulong(1000 + 1023) << 52); k -= 1000; }
    while (k < -1000) { x = nc_f64_mul(x, ulong(-1000 + 1023) << 52); k += 1000; }
    return nc_f64_mul(x, ulong(long(k + 1023)) << 52);
}

static inline nc_f64 nc_pm_exp_d(nc_f64 x) {
    if (nc_f64_isnan(x)) return x;
    if (nc_f64_gt(x, NC_D_X709)) return NC_F64_INF;
    if (nc_f64_lt(x, NC_D_XM745)) return NC_D_ZERO;
    const nc_f64 kd = nc_f64_mul(x, NC_D_INV_LN2);
    const int k = nc_f64_to_i32(nc_f64_ge(kd, NC_D_ZERO) ? nc_f64_add(kd, NC_D_HALF) : nc_f64_sub(kd, NC_D_HALF));
    const nc_f64 dk = nc_f64_from_i32(k);
    const nc_f64 r = nc_f64_sub(nc_f64_sub(x, nc_f64_mul(dk, NC_D_LN2_HI)), nc_f64_mul(dk, NC_D_LN2_LO));
    return nc_pm_ldexp2_d(nc_exp_poly(r), k);
}

static inline float nc_p_expf(float x) {
    const nc_f64 xd = nc_f64_from_f32(x);
    nc_f64 xc = nc_f64_lt(xd, NC_D_X89) ? xd : NC_D_X89;
    xc = nc_f64_gt(xc, NC_D_XM104) ? xc : NC_D_XM104;
    const nc_f64 kd = nc_f64_mul(xc, NC_D_INV_LN2);
    const int k = nc_f64_to_i32(nc_f64_add(kd, nc_f64_ge(kd, NC_D_ZERO) ? NC_D_HALF : NC_D_MHALF));
    const nc_f64 dk = nc_f64_from_i32(k);
    const nc_f64 r = nc_f64_sub(nc_f64_sub(xc, nc_f64_mul(dk, NC_D_LN2_HI)), nc_f64_mul(dk, NC_D_LN2_LO));
    const float ef = nc_f64_to_f32(nc_f64_mul(nc_exp_poly(r), ulong(long(k + 1023)) << 52));
    const uint xb = as_type<uint>(x);
    return nc_f32_nan(xb) ? as_type<float>(xb | 0x00400000u) : ef;
}

static inline float nc_p_tanhf(float x) {
    const nc_f64 xd = nc_f64_from_f32(x);
    if (nc_f64_gt(xd, NC_D_X20)) return 1.0f;
    if (nc_f64_lt(xd, NC_D_XM20)) return -1.0f;
    if (nc_f64_lt(xd, NC_D_E4) && nc_f64_gt(xd, NC_D_XM_E4)) {
        const nc_f64 x2 = nc_f64_mul(xd, xd);
        return nc_f64_to_f32(nc_f64_mul(xd, nc_f64_sub(NC_D_ONE, nc_f64_mul(x2, NC_D_THIRD))));
    }
    const nc_f64 e = nc_pm_exp_d(nc_f64_mul(NC_D_TWO, xd));
    return nc_f64_to_f32(nc_f64_div(nc_f64_sub(e, NC_D_ONE), nc_f64_add(e, NC_D_ONE)));
}

static inline float nc_silu_f32(float x) { return nc_fdiv(x, nc_fadd(1.0f, nc_p_expf(nc_fneg(x)))); }
static inline float nc_sigmoid_f32(float x) { return nc_fdiv(1.0f, nc_fadd(1.0f, nc_p_expf(nc_fneg(x)))); }

static inline float nc_softplus_f32(float x) {
    if (nc_fgt(x, 20.0f)) return x;
    const nc_f64 e = nc_pm_exp_d(nc_f64_from_f32(x));
    const nc_f64 y = nc_f64_add(NC_D_ONE, e);
    int k = int((y >> 52) & 0x7FFul) - 1023;
    nc_f64 m = (y & NC_F64_FRAC) | 0x3FF0000000000000ul;
    if (nc_f64_gt(m, NC_D_SQRT2)) { m = nc_f64_mul(m, NC_D_HALF); k++; }
    const nc_f64 f = nc_f64_div(nc_f64_sub(m, NC_D_ONE), nc_f64_add(m, NC_D_ONE));
    const nc_f64 f2 = nc_f64_mul(f, f);
    nc_f64 p = NC_D_L15;
    p = nc_f64_add(nc_f64_mul(p, f2), NC_D_L13);
    p = nc_f64_add(nc_f64_mul(p, f2), NC_D_L11);
    p = nc_f64_add(nc_f64_mul(p, f2), NC_D_L9);
    p = nc_f64_add(nc_f64_mul(p, f2), NC_D_L7);
    p = nc_f64_add(nc_f64_mul(p, f2), NC_D_L5);
    p = nc_f64_add(nc_f64_mul(p, f2), NC_D_L3);
    p = nc_f64_add(nc_f64_mul(p, f2), NC_D_TWO);
    const nc_f64 ln_m = nc_f64_mul(f, p);
    return nc_f64_to_f32(nc_f64_add(nc_f64_mul(nc_f64_from_i32(k), NC_D_LN2), ln_m));
}

static inline float nc_clamped_relu2_val(float x) {
    if (!nc_fgt(x, 0.0f)) return 0.0f;
    const float t = nc_p_tanhf(nc_fmul(x, 0.0625f));
    const float c = nc_fmul(16.0f, t);
    return nc_fgt(c, 0.0f) ? nc_fmul(c, c) : 0.0f;
}

// round half away from zero, clamped to 127 (C99 roundf on these finite values)
static inline char nc_round_i8_clamped(float v) {
    const float a = nc_fabs(v);
    int iv = int(nc_fadd(a, 0.5f));
    if (nc_fgt(nc_fsub(float(iv), a), 0.5f)) iv--;
    if (iv > 127) iv = 127;
    return char(nc_flt(v, 0.0f) ? -iv : iv);
}

struct nc_q8_block { float d; int sum_q; char qs[32]; };   // 40 bytes, as nc_q8_block_dev

static inline void nc_quantize_one_q8_block(device const float *xp, device nc_q8_block *dst) {
    float amax = 0.0f;
    for (int j = 0; j < 32; j++) {
        const float av = nc_fabs(xp[j]);
        if (nc_fgt(av, amax)) amax = av;
    }
    const float d = nc_fdiv(amax, 127.0f);
    const float id = nc_f32_nz(as_type<uint>(d)) ? nc_fdiv(1.0f, d) : 0.0f;
    int sq = 0;
    for (int j = 0; j < 32; j++) {
        const char q = nc_round_i8_clamped(nc_fmul(xp[j], id));
        dst->qs[j] = q;
        sq += int(q);
    }
    dst->d = d;
    dst->sum_q = sq;
}

// shuffles move bits (no float or double is read in transit)
static inline float nc_shfl_down_f(float v, ushort d) { return as_type<float>(simd_shuffle_down(as_type<uint>(v), d)); }
static inline float nc_bcast_f(float v, ushort l) { return as_type<float>(simd_broadcast(as_type<uint>(v), l)); }
static inline nc_f64 nc_shfl_down_d(nc_f64 v, ushort d) { return as_type<ulong>(simd_shuffle_down(as_type<uint2>(v), d)); }
static inline nc_f64 nc_bcast_d(nc_f64 v, ushort l) { return as_type<ulong>(simd_broadcast(as_type<uint2>(v), l)); }

#define NC_IDS uint3 tgp [[threadgroup_position_in_grid]], uint3 tpt [[thread_position_in_threadgroup]], \
               uint3 ntg [[threads_per_threadgroup]]

static inline void nc_get_scale_min_k4(int j, device const uchar *q, thread uchar &d, thread uchar &m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = uchar((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = uchar((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

static inline float nc_deq_q4k_elem(device const uchar *blk, int ib, int l) {
    const float dall = nc_f16_to_f32(ushort(blk[0]) | ushort(ushort(blk[1]) << 8));
    const float dmin = nc_f16_to_f32(ushort(blk[2]) | ushort(ushort(blk[3]) << 8));
    uchar sc = 0, mn = 0;
    nc_get_scale_min_k4(ib, blk + 4, sc, mn);
    const uchar qb = blk[16 + (ib >> 1) * 32 + l];
    const uint qv = (ib & 1) ? uint(qb >> 4) : uint(qb & 0xFu);
    return nc_fsub_mv(nc_fmul_mv(nc_fmul_mv(dall, float(sc)), float(qv)), nc_fmul_mv(dmin, float(mn)));
}

static inline float nc_deq_q5k_elem(device const uchar *blk, int ib, int l) {
    const float dall = nc_f16_to_f32(ushort(blk[0]) | ushort(ushort(blk[1]) << 8));
    const float dmin = nc_f16_to_f32(ushort(blk[2]) | ushort(ushort(blk[3]) << 8));
    uchar sc = 0, mn = 0;
    nc_get_scale_min_k4(ib, blk + 4, sc, mn);
    const uchar qb = blk[48 + (ib >> 1) * 32 + l];
    const uint qv = ((ib & 1) ? uint(qb >> 4) : uint(qb & 0xFu)) + ((blk[16 + l] & uchar(1u << ib)) ? 16u : 0u);
    return nc_fsub_mv(nc_fmul_mv(nc_fmul_mv(dall, float(sc)), float(qv)), nc_fmul_mv(dmin, float(mn)));
}

static inline float nc_deq_q6k_elem(device const uchar *blk, int ib, int l) {
    const float dall = nc_f16_to_f32(ushort(blk[208]) | ushort(ushort(blk[209]) << 8));
    const int half_i = ib >> 2, sub4 = ib & 3;
    const uchar qlb = blk[half_i * 64 + ((sub4 & 1) ? 32 : 0) + l];
    const uchar qhb = blk[128 + half_i * 32 + l];
    const uint qlo = (sub4 >= 2) ? uint(qlb >> 4) : uint(qlb & 0xFu);
    const uint qhi = uint(qhb >> (2 * sub4)) & 3u;
    const int qv = int(qlo | (qhi << 4)) - 32;
    const int sc = int(as_type<char>(blk[192 + ib * 2 + (l >> 4)]));
    return nc_fmul_mv(nc_fmul_mv(dall, float(sc)), float(qv));
}

static inline float nc_emb_elem_val(device const uchar *emb, int emb_type, int tok, int D, int d) {
    if (emb_type == 8) {
        const ulong row_bytes = ulong(D / 32) * 34ul;
        device const uchar *blk = emb + ulong(tok) * row_bytes + ulong(d >> 5) * 34ul;
        const ushort dh = ushort(blk[0]) | ushort(ushort(blk[1]) << 8);
        return nc_fmul(nc_f16_to_f32(dh), float(as_type<char>(blk[2 + (d & 31)])));
    }
    if (emb_type == 12) {
        const ulong row_bytes = ulong(D >> 8) * 144ul;
        const int sb = d >> 8, rem = d & 255;
        return nc_deq_q4k_elem(emb + ulong(tok) * row_bytes + ulong(sb) * 144ul, rem >> 5, rem & 31);
    }
    if (emb_type == 13) {
        const ulong row_bytes = ulong(D >> 8) * 176ul;
        const int sb = d >> 8, rem = d & 255;
        return nc_deq_q5k_elem(emb + ulong(tok) * row_bytes + ulong(sb) * 176ul, rem >> 5, rem & 31);
    }
    if (emb_type == 14) {
        const ulong row_bytes = ulong(D >> 8) * 210ul;
        const int sb = d >> 8, rem = d & 255;
        return nc_deq_q6k_elem(emb + ulong(tok) * row_bytes + ulong(sb) * 210ul, rem >> 5, rem & 31);
    }
    if (emb_type == 30) return nc_bf16_to_f32(((device const ushort *)(emb + ulong(tok) * ulong(D) * 2ul))[d]);
    return ((device const float *)(emb + ulong(tok) * ulong(D) * 4ul))[d];
}

kernel void nc_embed_init_streams(device const int *tokens [[buffer(0)]], device const uchar *emb [[buffer(1)]],
                                  constant int &emb_type [[buffer(2)]], device float *H_out [[buffer(3)]],
                                  constant int &D [[buffer(4)]], constant int &T [[buffer(5)]], NC_IDS) {
    const int t = int(tgp.y), d = int(tgp.x * ntg.x + tpt.x);
    if (t >= T || d >= D) return;
    const float val = nc_emb_elem_val(emb, emb_type, tokens[t], D, d);
    const ulong base = ulong(t) * 3ul * ulong(D) + ulong(d);
    H_out[base] = val;
    H_out[base + ulong(D)] = val;
    H_out[base + 2ul * ulong(D)] = val;
}

kernel void nc_hc_read_rmsnorm(device const float *H [[buffer(0)]], device const ushort *hc_read_bf16 [[buffer(1)]],
                               device const ushort *norm_bf16 [[buffer(2)]], device float *x_out [[buffer(3)]],
                               constant float &eps [[buffer(4)]], constant int &D [[buffer(5)]],
                               constant int &T [[buffer(6)]], NC_IDS) {
    threadgroup nc_f64 sm_part[256];
    threadgroup float sm_inv;
    const int t = int(tgp.x), tid = int(tpt.x);
    if (t >= T) return;
    const float r0 = nc_bf16_to_f32(hc_read_bf16[0]), r1 = nc_bf16_to_f32(hc_read_bf16[1]),
                r2 = nc_bf16_to_f32(hc_read_bf16[2]);
    device const float *H0 = H + ulong(t) * 3ul * ulong(D);
    device const float *H1 = H0 + D;
    device const float *H2 = H1 + D;
    nc_f64 ss = NC_D_ZERO;
    for (int d = tid; d < D; d += 256) {
        const float u = nc_fadd(nc_fadd(nc_fmul(r0, H0[d]), nc_fmul(r1, H1[d])), nc_fmul(r2, H2[d]));
        const nc_f64 ud = nc_f64_from_f32(u);
        ss = nc_f64_add(ss, nc_f64_mul(ud, ud));
    }
    sm_part[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        nc_f64 tot = NC_D_ZERO;
        for (int i = 0; i < 256; i++) tot = nc_f64_add(tot, sm_part[i]);
        const float mean_sq = nc_f64_to_f32(nc_f64_div(tot, nc_f64_from_i32(D)));
        sm_inv = nc_fdiv(1.0f, nc_fsqrt(nc_fadd(mean_sq, eps)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sm_inv;
    device float *xo = x_out + ulong(t) * ulong(D);
    for (int d = tid; d < D; d += 256) {
        const float u = nc_fadd(nc_fadd(nc_fmul(r0, H0[d]), nc_fmul(r1, H1[d])), nc_fmul(r2, H2[d]));
        xo[d] = nc_fmul(nc_fmul(u, inv), nc_bf16_to_f32(norm_bf16[d]));
    }
}

kernel void nc_rmsnorm_rows(device const float *x_in [[buffer(0)]], device const ushort *norm_bf16 [[buffer(1)]],
                            device float *x_out [[buffer(2)]], constant float &eps [[buffer(3)]],
                            constant int &C [[buffer(4)]], constant int &T [[buffer(5)]], NC_IDS) {
    threadgroup nc_f64 sm_part[256];
    threadgroup float sm_inv;
    const int t = int(tgp.x), tid = int(tpt.x);
    if (t >= T) return;
    device const float *xi = x_in + ulong(t) * ulong(C);
    nc_f64 ss = NC_D_ZERO;
    for (int c = tid; c < C; c += 256) {
        const nc_f64 vd = nc_f64_from_f32(xi[c]);
        ss = nc_f64_add(ss, nc_f64_mul(vd, vd));
    }
    sm_part[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        nc_f64 tot = NC_D_ZERO;
        for (int i = 0; i < 256; i++) tot = nc_f64_add(tot, sm_part[i]);
        const float mean_sq = nc_f64_to_f32(nc_f64_div(tot, nc_f64_from_i32(C)));
        sm_inv = nc_fdiv(1.0f, nc_fsqrt(nc_fadd(mean_sq, eps)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sm_inv;
    device float *xo = x_out + ulong(t) * ulong(C);
    for (int c = tid; c < C; c += 256) xo[c] = nc_fmul(nc_fmul(xi[c], inv), nc_bf16_to_f32(norm_bf16[c]));
}

kernel void nc_hc_write(device float *H [[buffer(0)]], device const float *delta [[buffer(1)]],
                        device const float *hc_mix_f32 [[buffer(2)]], device const ushort *hc_write_bf16 [[buffer(3)]],
                        constant int &D [[buffer(4)]], constant int &T [[buffer(5)]], NC_IDS) {
    const int idx = int(tgp.x * ntg.x + tpt.x), total = T * D;
    if (idx >= total) return;
    const int t = idx / D, d = idx - t * D;
    device float *H0 = H + ulong(t) * 3ul * ulong(D) + ulong(d);
    device float *H1 = H0 + D;
    device float *H2 = H1 + D;
    const float h0 = *H0, h1 = *H1, h2 = *H2, del = delta[idx];
    const float w0 = nc_bf16_to_f32(hc_write_bf16[0]), w1 = nc_bf16_to_f32(hc_write_bf16[1]),
                w2 = nc_bf16_to_f32(hc_write_bf16[2]);
    const float m0 = nc_fadd(nc_fadd(nc_fmul(hc_mix_f32[0], h0), nc_fmul(hc_mix_f32[1], h1)), nc_fmul(hc_mix_f32[2], h2));
    const float m1 = nc_fadd(nc_fadd(nc_fmul(hc_mix_f32[3], h0), nc_fmul(hc_mix_f32[4], h1)), nc_fmul(hc_mix_f32[5], h2));
    const float m2 = nc_fadd(nc_fadd(nc_fmul(hc_mix_f32[6], h0), nc_fmul(hc_mix_f32[7], h1)), nc_fmul(hc_mix_f32[8], h2));
    *H0 = nc_fadd(m0, nc_fmul(w0, del));
    *H1 = nc_fadd(m1, nc_fmul(w1, del));
    *H2 = nc_fadd(m2, nc_fmul(w2, del));
}

kernel void nc_add_inplace(device float *dst [[buffer(0)]], device const float *src [[buffer(1)]],
                           constant int &n [[buffer(2)]], NC_IDS) {
    const int i = int(tgp.x * ntg.x + tpt.x);
    if (i < n) dst[i] = nc_fadd(dst[i], src[i]);
}

kernel void nc_clamped_relu2(device const float *x_in [[buffer(0)]], device float *y_out [[buffer(1)]],
                             constant int &n [[buffer(2)]], NC_IDS) {
    const int i = int(tgp.x * ntg.x + tpt.x);
    if (i < n) y_out[i] = nc_clamped_relu2_val(x_in[i]);
}

// 8 lanes a row, 32 rows a threadgroup of 256, up to 8 columns a tile; each lane's 32-wide block dot in order, the
// 8 lanes' partials reduced by the shuffle tree (+4, +2, +1), all inside one row's 8-lane segment
kernel void nc_matvec_q8_0(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                           device float *Y [[buffer(2)]], constant int &n_in [[buffer(3)]],
                           constant int &n_out [[buffer(4)]], constant int &T [[buffer(5)]], NC_IDS) {
    const int lane8 = int(tpt.x & 7u), row = int(tgp.x) * 32 + int(tpt.x >> 3), t0 = int(tgp.y) * 8;
    if (row >= n_out || t0 >= T) return;
    const int n_blocks = n_in >> 5;
    device const uchar *wrow = W + ulong(row) * ulong(n_blocks) * 34ul;
    if (T == 1) {
        float acc0 = 0.0f;
        for (int b = lane8; b < n_blocks; b += 8) {
            device const uchar *blk = wrow + ulong(b) * 34ul;
            const float wd = nc_f16_to_f32(ushort(blk[0]) | ushort(ushort(blk[1]) << 8));
            device const uchar *qp = blk + 2;
            device const float *xp = X + ulong(b) * 32ul;
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                const packed_char4 q4 = *(device const packed_char4 *)(qp + k * 4);
                const packed_float4 x4 = *(device const packed_float4 *)(xp + k * 4);
                s = nc_fadd_mv(s, nc_fmul_q8(float(q4.x), x4.x));
                s = nc_fadd_mv(s, nc_fmul_q8(float(q4.y), x4.y));
                s = nc_fadd_mv(s, nc_fmul_q8(float(q4.z), x4.z));
                s = nc_fadd_mv(s, nc_fmul_q8(float(q4.w), x4.w));
            }
            acc0 = nc_fadd_mv(acc0, nc_fmul_mv(wd, s));
        }
        acc0 = nc_fadd_mv(acc0, nc_shfl_down_f(acc0, 4));
        acc0 = nc_fadd_mv(acc0, nc_shfl_down_f(acc0, 2));
        acc0 = nc_fadd_mv(acc0, nc_shfl_down_f(acc0, 1));
        if (lane8 == 0) Y[ulong(row)] = acc0;
        return;
    }
    const int nc = min(T - t0, 8);
    const ulong in_s = ulong(n_in);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        device const uchar *blk = wrow + ulong(b) * 34ul;
        const float wd = nc_f16_to_f32(ushort(blk[0]) | ushort(ushort(blk[1]) << 8));
        device const uchar *qp = blk + 2;
        device const float *x_base = X + ulong(t0) * in_s + ulong(b) * 32ul;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const packed_char4 q4 = *(device const packed_char4 *)(qp + k * 4);
            const float w0 = float(q4.x), w1 = float(q4.y), w2 = float(q4.z), w3 = float(q4.w);
            const ulong ko = ulong(k * 4);
            {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + ko);
                s0 = nc_fadd_mv(s0, nc_fmul_q8(w0, x4.x));
                s0 = nc_fadd_mv(s0, nc_fmul_q8(w1, x4.y));
                s0 = nc_fadd_mv(s0, nc_fmul_q8(w2, x4.z));
                s0 = nc_fadd_mv(s0, nc_fmul_q8(w3, x4.w));
            }
            if (nc > 1) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + in_s + ko);
                s1 = nc_fadd_mv(s1, nc_fmul_q8(w0, x4.x));
                s1 = nc_fadd_mv(s1, nc_fmul_q8(w1, x4.y));
                s1 = nc_fadd_mv(s1, nc_fmul_q8(w2, x4.z));
                s1 = nc_fadd_mv(s1, nc_fmul_q8(w3, x4.w));
            }
            if (nc > 2) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + 2ul * in_s + ko);
                s2 = nc_fadd_mv(s2, nc_fmul_q8(w0, x4.x));
                s2 = nc_fadd_mv(s2, nc_fmul_q8(w1, x4.y));
                s2 = nc_fadd_mv(s2, nc_fmul_q8(w2, x4.z));
                s2 = nc_fadd_mv(s2, nc_fmul_q8(w3, x4.w));
            }
            if (nc > 3) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + 3ul * in_s + ko);
                s3 = nc_fadd_mv(s3, nc_fmul_q8(w0, x4.x));
                s3 = nc_fadd_mv(s3, nc_fmul_q8(w1, x4.y));
                s3 = nc_fadd_mv(s3, nc_fmul_q8(w2, x4.z));
                s3 = nc_fadd_mv(s3, nc_fmul_q8(w3, x4.w));
            }
            if (nc > 4) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + 4ul * in_s + ko);
                s4 = nc_fadd_mv(s4, nc_fmul_q8(w0, x4.x));
                s4 = nc_fadd_mv(s4, nc_fmul_q8(w1, x4.y));
                s4 = nc_fadd_mv(s4, nc_fmul_q8(w2, x4.z));
                s4 = nc_fadd_mv(s4, nc_fmul_q8(w3, x4.w));
            }
            if (nc > 5) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + 5ul * in_s + ko);
                s5 = nc_fadd_mv(s5, nc_fmul_q8(w0, x4.x));
                s5 = nc_fadd_mv(s5, nc_fmul_q8(w1, x4.y));
                s5 = nc_fadd_mv(s5, nc_fmul_q8(w2, x4.z));
                s5 = nc_fadd_mv(s5, nc_fmul_q8(w3, x4.w));
            }
            if (nc > 6) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + 6ul * in_s + ko);
                s6 = nc_fadd_mv(s6, nc_fmul_q8(w0, x4.x));
                s6 = nc_fadd_mv(s6, nc_fmul_q8(w1, x4.y));
                s6 = nc_fadd_mv(s6, nc_fmul_q8(w2, x4.z));
                s6 = nc_fadd_mv(s6, nc_fmul_q8(w3, x4.w));
            }
            if (nc > 7) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + 7ul * in_s + ko);
                s7 = nc_fadd_mv(s7, nc_fmul_q8(w0, x4.x));
                s7 = nc_fadd_mv(s7, nc_fmul_q8(w1, x4.y));
                s7 = nc_fadd_mv(s7, nc_fmul_q8(w2, x4.z));
                s7 = nc_fadd_mv(s7, nc_fmul_q8(w3, x4.w));
            }
        }
        acc0 = nc_fadd_mv(acc0, nc_fmul_mv(wd, s0));
        if (nc > 1) acc1 = nc_fadd_mv(acc1, nc_fmul_mv(wd, s1));
        if (nc > 2) acc2 = nc_fadd_mv(acc2, nc_fmul_mv(wd, s2));
        if (nc > 3) acc3 = nc_fadd_mv(acc3, nc_fmul_mv(wd, s3));
        if (nc > 4) acc4 = nc_fadd_mv(acc4, nc_fmul_mv(wd, s4));
        if (nc > 5) acc5 = nc_fadd_mv(acc5, nc_fmul_mv(wd, s5));
        if (nc > 6) acc6 = nc_fadd_mv(acc6, nc_fmul_mv(wd, s6));
        if (nc > 7) acc7 = nc_fadd_mv(acc7, nc_fmul_mv(wd, s7));
    }
    const ulong out_s = ulong(n_out);
    {
        float a = acc0;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0) * out_s + ulong(row)] = a;
    }
    if (nc > 1) {
        float a = acc1;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 1) * out_s + ulong(row)] = a;
    }
    if (nc > 2) {
        float a = acc2;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 2) * out_s + ulong(row)] = a;
    }
    if (nc > 3) {
        float a = acc3;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 3) * out_s + ulong(row)] = a;
    }
    if (nc > 4) {
        float a = acc4;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 4) * out_s + ulong(row)] = a;
    }
    if (nc > 5) {
        float a = acc5;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 5) * out_s + ulong(row)] = a;
    }
    if (nc > 6) {
        float a = acc6;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 6) * out_s + ulong(row)] = a;
    }
    if (nc > 7) {
        float a = acc7;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 7) * out_s + ulong(row)] = a;
    }
}

kernel void nc_matvec_bf16(device const ushort *W [[buffer(0)]], device const float *X [[buffer(1)]],
                           device float *Y [[buffer(2)]], constant int &n_in [[buffer(3)]],
                           constant int &n_out [[buffer(4)]], constant int &T [[buffer(5)]], NC_IDS) {
    const int lane8 = int(tpt.x & 7u), row = int(tgp.x) * 32 + int(tpt.x >> 3), t0 = int(tgp.y) * 8;
    if (row >= n_out || t0 >= T) return;
    const int n_blocks = n_in >> 5;
    device const ushort *wrow = W + ulong(row) * ulong(n_in);
    if (T == 1) {
        float acc0 = 0.0f;
        for (int b = lane8; b < n_blocks; b += 8) {
            device const ushort *wb = wrow + ulong(b) * 32ul;
            device const float *xp = X + ulong(b) * 32ul;
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                const packed_ushort4 w4 = *(device const packed_ushort4 *)(wb + k * 4);
                const packed_float4 x4 = *(device const packed_float4 *)(xp + k * 4);
                s = nc_fadd_mv(s, nc_fmul_mv(nc_bf16_to_f32(w4.x), x4.x));
                s = nc_fadd_mv(s, nc_fmul_mv(nc_bf16_to_f32(w4.y), x4.y));
                s = nc_fadd_mv(s, nc_fmul_mv(nc_bf16_to_f32(w4.z), x4.z));
                s = nc_fadd_mv(s, nc_fmul_mv(nc_bf16_to_f32(w4.w), x4.w));
            }
            acc0 = nc_fadd_mv(acc0, s);
        }
        acc0 = nc_fadd_mv(acc0, nc_shfl_down_f(acc0, 4));
        acc0 = nc_fadd_mv(acc0, nc_shfl_down_f(acc0, 2));
        acc0 = nc_fadd_mv(acc0, nc_shfl_down_f(acc0, 1));
        if (lane8 == 0) Y[ulong(row)] = acc0;
        return;
    }
    const int nc = min(T - t0, 8);
    const ulong in_s = ulong(n_in);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        device const ushort *wb = wrow + ulong(b) * 32ul;
        device const float *x_base = X + ulong(t0) * in_s + ulong(b) * 32ul;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const packed_ushort4 w4 = *(device const packed_ushort4 *)(wb + k * 4);
            const float w0 = nc_bf16_to_f32(w4.x), w1 = nc_bf16_to_f32(w4.y),
                        w2 = nc_bf16_to_f32(w4.z), w3 = nc_bf16_to_f32(w4.w);
            const ulong ko = ulong(k * 4);
            {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + ko);
                s0 = nc_fadd_mv(s0, nc_fmul_mv(w0, x4.x));
                s0 = nc_fadd_mv(s0, nc_fmul_mv(w1, x4.y));
                s0 = nc_fadd_mv(s0, nc_fmul_mv(w2, x4.z));
                s0 = nc_fadd_mv(s0, nc_fmul_mv(w3, x4.w));
            }
            if (nc > 1) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + in_s + ko);
                s1 = nc_fadd_mv(s1, nc_fmul_mv(w0, x4.x));
                s1 = nc_fadd_mv(s1, nc_fmul_mv(w1, x4.y));
                s1 = nc_fadd_mv(s1, nc_fmul_mv(w2, x4.z));
                s1 = nc_fadd_mv(s1, nc_fmul_mv(w3, x4.w));
            }
            if (nc > 2) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + 2ul * in_s + ko);
                s2 = nc_fadd_mv(s2, nc_fmul_mv(w0, x4.x));
                s2 = nc_fadd_mv(s2, nc_fmul_mv(w1, x4.y));
                s2 = nc_fadd_mv(s2, nc_fmul_mv(w2, x4.z));
                s2 = nc_fadd_mv(s2, nc_fmul_mv(w3, x4.w));
            }
            if (nc > 3) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + 3ul * in_s + ko);
                s3 = nc_fadd_mv(s3, nc_fmul_mv(w0, x4.x));
                s3 = nc_fadd_mv(s3, nc_fmul_mv(w1, x4.y));
                s3 = nc_fadd_mv(s3, nc_fmul_mv(w2, x4.z));
                s3 = nc_fadd_mv(s3, nc_fmul_mv(w3, x4.w));
            }
            if (nc > 4) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + 4ul * in_s + ko);
                s4 = nc_fadd_mv(s4, nc_fmul_mv(w0, x4.x));
                s4 = nc_fadd_mv(s4, nc_fmul_mv(w1, x4.y));
                s4 = nc_fadd_mv(s4, nc_fmul_mv(w2, x4.z));
                s4 = nc_fadd_mv(s4, nc_fmul_mv(w3, x4.w));
            }
            if (nc > 5) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + 5ul * in_s + ko);
                s5 = nc_fadd_mv(s5, nc_fmul_mv(w0, x4.x));
                s5 = nc_fadd_mv(s5, nc_fmul_mv(w1, x4.y));
                s5 = nc_fadd_mv(s5, nc_fmul_mv(w2, x4.z));
                s5 = nc_fadd_mv(s5, nc_fmul_mv(w3, x4.w));
            }
            if (nc > 6) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + 6ul * in_s + ko);
                s6 = nc_fadd_mv(s6, nc_fmul_mv(w0, x4.x));
                s6 = nc_fadd_mv(s6, nc_fmul_mv(w1, x4.y));
                s6 = nc_fadd_mv(s6, nc_fmul_mv(w2, x4.z));
                s6 = nc_fadd_mv(s6, nc_fmul_mv(w3, x4.w));
            }
            if (nc > 7) {
                const packed_float4 x4 = *(device const packed_float4 *)(x_base + 7ul * in_s + ko);
                s7 = nc_fadd_mv(s7, nc_fmul_mv(w0, x4.x));
                s7 = nc_fadd_mv(s7, nc_fmul_mv(w1, x4.y));
                s7 = nc_fadd_mv(s7, nc_fmul_mv(w2, x4.z));
                s7 = nc_fadd_mv(s7, nc_fmul_mv(w3, x4.w));
            }
        }
        acc0 = nc_fadd_mv(acc0, s0);
        if (nc > 1) acc1 = nc_fadd_mv(acc1, s1);
        if (nc > 2) acc2 = nc_fadd_mv(acc2, s2);
        if (nc > 3) acc3 = nc_fadd_mv(acc3, s3);
        if (nc > 4) acc4 = nc_fadd_mv(acc4, s4);
        if (nc > 5) acc5 = nc_fadd_mv(acc5, s5);
        if (nc > 6) acc6 = nc_fadd_mv(acc6, s6);
        if (nc > 7) acc7 = nc_fadd_mv(acc7, s7);
    }
    const ulong out_s = ulong(n_out);
    {
        float a = acc0;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0) * out_s + ulong(row)] = a;
    }
    if (nc > 1) {
        float a = acc1;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 1) * out_s + ulong(row)] = a;
    }
    if (nc > 2) {
        float a = acc2;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 2) * out_s + ulong(row)] = a;
    }
    if (nc > 3) {
        float a = acc3;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 3) * out_s + ulong(row)] = a;
    }
    if (nc > 4) {
        float a = acc4;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 4) * out_s + ulong(row)] = a;
    }
    if (nc > 5) {
        float a = acc5;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 5) * out_s + ulong(row)] = a;
    }
    if (nc > 6) {
        float a = acc6;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 6) * out_s + ulong(row)] = a;
    }
    if (nc > 7) {
        float a = acc7;
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + 7) * out_s + ulong(row)] = a;
    }
}

template <int KT>
static inline void nc_matvec_kquant_core(device const uchar *W, device const float *X, device float *Y,
                                         int n_in, int n_out, int T, uint3 tgp, uint3 tpt) {
    const int lane8 = int(tpt.x & 7u), row = int(tgp.x) * 32 + int(tpt.x >> 3), t0 = int(tgp.y) * 8;
    if (row >= n_out || t0 >= T) return;
    const int n_blocks = n_in >> 5;
    const int n_sb = n_in >> 8;
    const ulong sb_bytes = (KT == 12) ? 144ul : (KT == 13 ? 176ul : 210ul);
    device const uchar *wrow = W + ulong(row) * ulong(n_sb) * sb_bytes;
    const int nc = min(T - t0, 8);
    const ulong in_s = ulong(n_in);
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (int b = lane8; b < n_blocks; b += 8) {
        const int sb = b >> 3, ib = b & 7;
        device const uchar *blk = wrow + ulong(sb) * sb_bytes;
        device const float *x_base = X + ulong(t0) * in_s + ulong(b) * 32ul;
        float s[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (int j = 0; j < 32; j++) {
            const float wv = (KT == 12) ? nc_deq_q4k_elem(blk, ib, j)
                           : (KT == 13) ? nc_deq_q5k_elem(blk, ib, j)
                                        : nc_deq_q6k_elem(blk, ib, j);
            for (int c = 0; c < nc; c++)
                s[c] = nc_fadd_mv(s[c], nc_fmul_mv(wv, x_base[ulong(c) * in_s + ulong(j)]));
        }
        for (int c = 0; c < nc; c++) acc[c] = nc_fadd_mv(acc[c], s[c]);
    }
    const ulong out_s = ulong(n_out);
    for (int c = 0; c < nc; c++) {
        float a = acc[c];
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 4));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 2));
        a = nc_fadd_mv(a, nc_shfl_down_f(a, 1));
        if (lane8 == 0) Y[ulong(t0 + c) * out_s + ulong(row)] = a;
    }
}

kernel void nc_matvec_q4_K(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                           device float *Y [[buffer(2)]], constant int &n_in [[buffer(3)]],
                           constant int &n_out [[buffer(4)]], constant int &T [[buffer(5)]], NC_IDS) {
    (void)ntg;
    nc_matvec_kquant_core<12>(W, X, Y, n_in, n_out, T, tgp, tpt);
}

kernel void nc_matvec_q5_K(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                           device float *Y [[buffer(2)]], constant int &n_in [[buffer(3)]],
                           constant int &n_out [[buffer(4)]], constant int &T [[buffer(5)]], NC_IDS) {
    (void)ntg;
    nc_matvec_kquant_core<13>(W, X, Y, n_in, n_out, T, tgp, tpt);
}

kernel void nc_matvec_q6_K(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                           device float *Y [[buffer(2)]], constant int &n_in [[buffer(3)]],
                           constant int &n_out [[buffer(4)]], constant int &T [[buffer(5)]], NC_IDS) {
    (void)ntg;
    nc_matvec_kquant_core<14>(W, X, Y, n_in, n_out, T, tgp, tpt);
}

kernel void nc_gdp_conv_silu(device const float *q_raw [[buffer(0)]], device const float *k_raw [[buffer(1)]],
                             device const float *v_raw [[buffer(2)]], device const ushort *conv_w_bf16 [[buffer(3)]],
                             device uchar *conv_ring_base [[buffer(4)]], constant ulong &slot_stride_bytes [[buffer(5)]],
                             constant int &slot_in [[buffer(6)]], constant int &verify_ring [[buffer(7)]],
                             device float *conv_out [[buffer(8)]], constant int &qdim [[buffer(9)]],
                             constant int &kdim [[buffer(10)]], constant int &vdim [[buffer(11)]],
                             constant int &T [[buffer(12)]], constant int &reset_state [[buffer(13)]], NC_IDS) {
    const int c = int(tgp.x * ntg.x + tpt.x), cdim = qdim + kdim + vdim;
    if (c >= cdim) return;
    device const ushort *kw = conv_w_bf16 + ulong(c) * 4ul;
    const float w0 = nc_bf16_to_f32(kw[0]), w1 = nc_bf16_to_f32(kw[1]), w2 = nc_bf16_to_f32(kw[2]),
                w3 = nc_bf16_to_f32(kw[3]);
    device float *conv_in = (device float *)(conv_ring_base + ulong(slot_in) * slot_stride_bytes);
    float h0 = reset_state ? 0.0f : conv_in[c];
    float h1 = reset_state ? 0.0f : conv_in[cdim + c];
    float h2 = reset_state ? 0.0f : conv_in[2 * cdim + c];
    for (int t = 0; t < T; t++) {
        float zt;
        if (c < qdim) zt = q_raw[ulong(t) * ulong(qdim) + ulong(c)];
        else if (c < qdim + kdim) zt = k_raw[ulong(t) * ulong(kdim) + ulong(c - qdim)];
        else zt = v_raw[ulong(t) * ulong(vdim) + ulong(c - qdim - kdim)];
        const float acc = nc_fadd(nc_fadd(nc_fmul(w0, h0), nc_fmul(w1, h1)), nc_fadd(nc_fmul(w2, h2), nc_fmul(w3, zt)));
        conv_out[ulong(t) * ulong(cdim) + ulong(c)] = nc_silu_f32(acc);
        h0 = h1; h1 = h2; h2 = zt;
        if (verify_ring) {
            const int dst_slot = (slot_in + 1 + t) % 5;
            device float *conv_dst = (device float *)(conv_ring_base + ulong(dst_slot) * slot_stride_bytes);
            conv_dst[c] = h0;
            conv_dst[cdim + c] = h1;
            conv_dst[2 * cdim + c] = h2;
        }
    }
    if (!verify_ring) {
        conv_in[c] = h0;
        conv_in[cdim + c] = h1;
        conv_in[2 * cdim + c] = h2;
    }
}

// one simdgroup a (head, token): the two squared-norm sums in binary64, reduced by the warp's shuffle tree
kernel void nc_gdp_prep_qkv_gates(device const float *conv_out [[buffer(0)]], device const float *alpha_raw [[buffer(1)]],
                                  device const float *beta_raw [[buffer(2)]], device const float *ssm_a [[buffer(3)]],
                                  device const ushort *ssm_dt_bf16 [[buffer(4)]], device float *q_out [[buffer(5)]],
                                  device float *k_out [[buffer(6)]], device float *v_out [[buffer(7)]],
                                  device float *decay_out [[buffer(8)]], device float *beta_out [[buffer(9)]],
                                  constant int &H [[buffer(10)]], constant int &K_qk [[buffer(11)]],
                                  constant int &V_dim [[buffer(12)]], constant int &T [[buffer(13)]], NC_IDS) {
    const int h = int(tgp.x), t = int(tgp.y), l = int(tpt.x);
    if (h >= H || t >= T) return;
    const int qdim = H * K_qk, kdim = 3 * qdim, vdim = 3 * H * V_dim, cdim = qdim + kdim + vdim;
    device const float *crow = conv_out + ulong(t) * ulong(cdim);
    device const float *qsrc = crow + h * K_qk;
    device float *qdst = q_out + (ulong(t) * ulong(H) + ulong(h)) * ulong(K_qk);
    nc_f64 qss = NC_D_ZERO;
    for (int p = l; p < K_qk; p += 32) {
        const nc_f64 v = nc_f64_from_f32(qsrc[p]);
        qss = nc_f64_add(qss, nc_f64_mul(v, v));
    }
    for (ushort off = 16; off > 0; off >>= 1) qss = nc_f64_add(qss, nc_shfl_down_d(qss, off));
    const float q_sum_sq = nc_f64_to_f32(nc_bcast_d(qss, 0));
    const float q_scale = nc_fdiv(1.0f, nc_fmul(nc_fsqrt(nc_fadd(q_sum_sq, 1e-6f)), nc_fsqrt(float(K_qk))));
    for (int p = l; p < K_qk; p += 32) qdst[p] = nc_fmul(qsrc[p], q_scale);
    for (int u = 0; u < 3; u++) {
        device const float *ksrc = crow + qdim + (u * H + h) * K_qk;
        device float *kdst = k_out + ((ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)) * ulong(K_qk);
        nc_f64 kss = NC_D_ZERO;
        for (int p = l; p < K_qk; p += 32) {
            const nc_f64 v = nc_f64_from_f32(ksrc[p]);
            kss = nc_f64_add(kss, nc_f64_mul(v, v));
        }
        for (ushort off = 16; off > 0; off >>= 1) kss = nc_f64_add(kss, nc_shfl_down_d(kss, off));
        const float k_sum_sq = nc_f64_to_f32(nc_bcast_d(kss, 0));
        const float k_scale = nc_fdiv(1.0f, nc_fsqrt(nc_fadd(k_sum_sq, 1e-6f)));
        for (int p = l; p < K_qk; p += 32) kdst[p] = nc_fmul(ksrc[p], k_scale);
    }
    for (int u = 0; u < 3; u++) {
        device const float *vsrc = crow + qdim + kdim + (u * H + h) * V_dim;
        device float *vdst = v_out + ((ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)) * ulong(V_dim);
        for (int p = l; p < V_dim; p += 32) vdst[p] = vsrc[p];
    }
    if (l == 0) {
        const float al = alpha_raw[ulong(t) * ulong(H) + ulong(h)];
        const float dt = nc_bf16_to_f32(ssm_dt_bf16[h]);
        const float g = nc_fmul(ssm_a[h], nc_softplus_f32(nc_fadd(al, dt)));
        decay_out[ulong(t) * ulong(H) + ulong(h)] = nc_p_expf(g);
        for (int u = 0; u < 3; u++) {
            const float bl = beta_raw[ulong(t) * 3ul * ulong(H) + ulong(u * H + h)];
            beta_out[(ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)] = nc_sigmoid_f32(bl);
        }
    }
}

// a head per threadgroup of 32 x 8 (each row of 32 a simdgroup), S_h in registers: 8 rows of the value side per
// simdgroup, up to 4 columns of 32 per lane
kernel void nc_gdp_recur_fused(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                               device const float *v [[buffer(2)]], device const float *decay [[buffer(3)]],
                               device const float *beta [[buffer(4)]], device const float *gate_raw [[buffer(5)]],
                               device const ushort *ssm_norm_bf16 [[buffer(6)]], device uchar *S_ring_base [[buffer(7)]],
                               constant ulong &slot_stride_bytes [[buffer(8)]], constant int &slot_in [[buffer(9)]],
                               constant int &verify_ring [[buffer(10)]], device float *gdp_out [[buffer(11)]],
                               constant float &rms_eps [[buffer(12)]], constant int &H [[buffer(13)]],
                               constant int &K_qk [[buffer(14)]], constant int &V_dim [[buffer(15)]],
                               constant int &T [[buffer(16)]], constant int &reset_state [[buffer(17)]], NC_IDS) {
    threadgroup float sm_oz[64];
    threadgroup float sm_inv;
    const int h = int(tgp.x), l = int(tpt.x), w = int(tpt.y);
    if (h >= H) return;
    const int ck = K_qk >> 5;
    const ulong head_off = ulong(h) * ulong(V_dim) * ulong(K_qk);
    device float *Sh_in = (device float *)(S_ring_base + ulong(slot_in) * slot_stride_bytes) + head_off;
    float s[8][4];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        const int uv = w * 8 + r;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            const int col = c * 32 + l;
            s[r][c] = (!reset_state && uv < V_dim && c < ck) ? Sh_in[uv * K_qk + col] : 0.0f;
        }
    }
    for (int t = 0; t < T; t++) {
        const float dec = decay[ulong(t) * ulong(H) + ulong(h)];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            #pragma unroll
            for (int c = 0; c < 4; c++) s[r][c] = nc_fmul_mv(s[r][c], dec);
        }
        for (int u = 0; u < 3; u++) {
            device const float *ku = k + ((ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)) * ulong(K_qk);
            device const float *vu = v + ((ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)) * ulong(V_dim);
            const float bet = beta[(ulong(t) * 3ul + ulong(u)) * ulong(H) + ulong(h)];
            float kj[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (int c = 0; c < 4; c++) if (c < ck) kj[c] = ku[c * 32 + l];
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                const int uv = w * 8 + r;
                if (uv < V_dim) {
                    float p = nc_fmul_mv(s[r][0], kj[0]);
                    if (ck > 1) p = nc_fadd_mv(p, nc_fmul_mv(s[r][1], kj[1]));
                    if (ck > 2) p = nc_fadd_mv(p, nc_fmul_mv(s[r][2], kj[2]));
                    if (ck > 3) p = nc_fadd_mv(p, nc_fmul_mv(s[r][3], kj[3]));
                    p = nc_fadd_mv(p, nc_shfl_down_f(p, 16));
                    p = nc_fadd_mv(p, nc_shfl_down_f(p, 8));
                    p = nc_fadd_mv(p, nc_shfl_down_f(p, 4));
                    p = nc_fadd_mv(p, nc_shfl_down_f(p, 2));
                    p = nc_fadd_mv(p, nc_shfl_down_f(p, 1));
                    p = nc_bcast_f(p, 0);
                    const float err = nc_fmul_mv(nc_fsub_mv(vu[uv], p), bet);
                    s[r][0] = nc_fadd_mv(s[r][0], nc_fmul_mv(err, kj[0]));
                    if (ck > 1) s[r][1] = nc_fadd_mv(s[r][1], nc_fmul_mv(err, kj[1]));
                    if (ck > 2) s[r][2] = nc_fadd_mv(s[r][2], nc_fmul_mv(err, kj[2]));
                    if (ck > 3) s[r][3] = nc_fadd_mv(s[r][3], nc_fmul_mv(err, kj[3]));
                }
            }
        }
        device const float *qh = q + (ulong(t) * ulong(H) + ulong(h)) * ulong(K_qk);
        device const float *gh = gate_raw + (ulong(t) * ulong(H) + ulong(h)) * ulong(V_dim);
        float qj[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        #pragma unroll
        for (int c = 0; c < 4; c++) if (c < ck) qj[c] = qh[c * 32 + l];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            const int uv = w * 8 + r;
            if (uv < V_dim) {
                float op = nc_fmul_mv(s[r][0], qj[0]);
                if (ck > 1) op = nc_fadd_mv(op, nc_fmul_mv(s[r][1], qj[1]));
                if (ck > 2) op = nc_fadd_mv(op, nc_fmul_mv(s[r][2], qj[2]));
                if (ck > 3) op = nc_fadd_mv(op, nc_fmul_mv(s[r][3], qj[3]));
                op = nc_fadd_mv(op, nc_shfl_down_f(op, 16));
                op = nc_fadd_mv(op, nc_shfl_down_f(op, 8));
                op = nc_fadd_mv(op, nc_shfl_down_f(op, 4));
                op = nc_fadd_mv(op, nc_shfl_down_f(op, 2));
                op = nc_fadd_mv(op, nc_shfl_down_f(op, 1));
                if (l == 0) sm_oz[uv] = nc_fmul_mv(op, nc_silu_f32(gh[uv]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (w == 0 && l == 0) {
            nc_f64 ss = NC_D_ZERO;
            for (int uv = 0; uv < V_dim; uv++) {
                const nc_f64 vd = nc_f64_from_f32(sm_oz[uv]);
                ss = nc_f64_add(ss, nc_f64_mul(vd, vd));
            }
            const float mean_sq = nc_f64_to_f32(nc_f64_div(ss, nc_f64_from_i32(V_dim)));
            sm_inv = nc_fdiv(1.0f, nc_fsqrt(nc_fadd_mv(mean_sq, rms_eps)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (w == 0) {
            const float inv = sm_inv;
            device float *odst = gdp_out + (ulong(t) * ulong(H) + ulong(h)) * ulong(V_dim);
            device const ushort *nw = ssm_norm_bf16 + h * V_dim;
            for (int uv = l; uv < V_dim; uv += 32) odst[uv] = nc_fmul_mv(nc_fmul_mv(sm_oz[uv], inv), nc_bf16_to_f32(nw[uv]));
        }
        if (verify_ring) {
            const int dst_slot = (slot_in + 1 + t) % 5;
            device float *Sh_dst = (device float *)(S_ring_base + ulong(dst_slot) * slot_stride_bytes) + head_off;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                const int uv = w * 8 + r;
                if (uv < V_dim) {
                    #pragma unroll
                    for (int c = 0; c < 4; c++) if (c < ck) Sh_dst[uv * K_qk + c * 32 + l] = s[r][c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    if (!verify_ring) {
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            const int uv = w * 8 + r;
            if (uv < V_dim) {
                #pragma unroll
                for (int c = 0; c < 4; c++) if (c < ck) Sh_in[uv * K_qk + c * 32 + l] = s[r][c];
            }
        }
    }
}

kernel void nc_layernorm_rows(device const float *x_in [[buffer(0)]], device const ushort *w_bf16 [[buffer(1)]],
                              device const ushort *b_bf16 [[buffer(2)]], device float *x_out [[buffer(3)]],
                              constant float &eps [[buffer(4)]], constant int &C [[buffer(5)]],
                              constant int &T [[buffer(6)]], NC_IDS) {
    threadgroup nc_f64 sm_part[256];
    threadgroup float sm_mean, sm_inv;
    const int t = int(tgp.x), tid = int(tpt.x);
    if (t >= T) return;
    device const float *xi = x_in + ulong(t) * ulong(C);
    nc_f64 s1 = NC_D_ZERO;
    for (int c = tid; c < C; c += 256) s1 = nc_f64_add(s1, nc_f64_from_f32(xi[c]));
    sm_part[tid] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        nc_f64 tot = NC_D_ZERO;
        for (int i = 0; i < 256; i++) tot = nc_f64_add(tot, sm_part[i]);
        sm_mean = nc_f64_to_f32(nc_f64_div(tot, nc_f64_from_i32(C)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sm_mean;
    nc_f64 s2 = NC_D_ZERO;
    for (int c = tid; c < C; c += 256) {
        const nc_f64 df = nc_f64_from_f32(nc_fsub(xi[c], mean));
        s2 = nc_f64_add(s2, nc_f64_mul(df, df));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm_part[tid] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        nc_f64 tot2 = NC_D_ZERO;
        for (int i = 0; i < 256; i++) tot2 = nc_f64_add(tot2, sm_part[i]);
        const float var = nc_f64_to_f32(nc_f64_div(tot2, nc_f64_from_i32(C)));
        sm_inv = nc_fdiv(1.0f, nc_fsqrt(nc_fadd(var, eps)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sm_inv;
    device float *xo = x_out + ulong(t) * ulong(C);
    for (int c = tid; c < C; c += 256) {
        const float n = nc_fmul(nc_fsub(xi[c], mean), inv);
        xo[c] = nc_fadd(nc_fmul(n, nc_bf16_to_f32(w_bf16[c])), nc_bf16_to_f32(b_bf16[c]));
    }
}

// the smallest power of two at least amax / 448 (0 for an all-zero group), on the quotient's bits
static inline float nc_fp8_group_scale(float amax) {
    const uint qb = as_type<uint>(nc_fdiv(amax, 448.0f));
    return as_type<float>((qb + 0x007FFFFFu) & 0x7F800000u);
}
static inline float nc_e4m3fn_to_f32(uchar b) {
    const uint sign = uint(b & 0x80u) << 24, em = uint(b & 0x7Fu);
    if (em == 0u) return as_type<float>(sign);
    if (em == 0x7Fu) return as_type<float>(sign | 0x7FC00000u);
    const uint e = em >> 3;
    uint m = em & 7u;
    if (e == 0u) {
        int se = 1;
        while ((m & 8u) == 0u) { m <<= 1; se--; }
        return as_type<float>(sign | (uint(se + 120) << 23) | ((m & 7u) << 20));
    }
    return as_type<float>(sign | ((e + 120u) << 23) | (m << 20));
}
static inline uchar nc_f32_to_e4m3fn(float x) {
    const uint bits = as_type<uint>(x);
    const uchar sign = uchar((bits >> 24) & 0x80u);
    const uint abs_b = bits & 0x7FFFFFFFu;
    if (abs_b > 0x7F800000u) return uchar(sign | 0x7Fu);
    if (abs_b >= 0x43E00000u) return uchar(sign | 0x7Eu);
    const int fexp = int((abs_b >> 23) & 0xFFu) - 127;
    if (fexp < -10) return sign;
    if (fexp < -6) {
        const uint fmant = (abs_b & 0x007FFFFFu) | 0x00800000u;
        const int shift = 14 - fexp;
        uint qv = fmant >> shift;
        const uint rem = fmant & ((1u << shift) - 1u), hb = 1u << (shift - 1);
        if (rem > hb || (rem == hb && (qv & 1u))) qv++;
        return uchar(sign | uchar(qv));
    }
    uint e8 = uint(fexp + 7);
    const uint frac = abs_b & 0x007FFFFFu;
    uint m8 = frac >> 20;
    const uint rem = frac & 0x000FFFFFu;
    if (rem > 0x00080000u || (rem == 0x00080000u && (m8 & 1u))) {
        m8++;
        if (m8 == 8u) { m8 = 0u; e8++; }
    }
    uint em = (e8 << 3) | m8;
    if (em > 0x7Eu) em = 0x7Eu;
    return uchar(sign | uchar(em));
}
static inline float nc_fmax_into(float acc, float v) { return nc_fgt(v, acc) ? v : acc; }

kernel void nc_mqa_store_fp8(device const float *k_in [[buffer(0)]], device const float *v_in [[buffer(1)]],
                             device const float *idx_k_in [[buffer(2)]], device uchar *k_fp8_cache [[buffer(3)]],
                             device uchar *v_fp8_cache [[buffer(4)]], device float *kv_scales_cache [[buffer(5)]],
                             device uchar *idx_k_fp8_cache [[buffer(6)]], device float *idx_k_scale_cache [[buffer(7)]],
                             constant int &head_dim [[buffer(8)]], constant int &idx_dim [[buffer(9)]],
                             constant int &pos [[buffer(10)]], constant int &T [[buffer(11)]], NC_IDS) {
    threadgroup float sm_abs[256];
    threadgroup float sm_sc[5];
    threadgroup float sm_isc[5];
    const int t = int(tgp.x), tid = int(tpt.x);
    if (t >= T) return;
    const int gw = head_dim < 128 ? head_dim : 128;
    device const float *kt = k_in + ulong(t) * ulong(head_dim);
    device const float *vt = v_in + ulong(t) * ulong(head_dim);
    device const float *ikt = idx_k_in + ulong(t) * ulong(idx_dim);
    sm_abs[tid] = (tid < head_dim) ? nc_fabs(kt[tid]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int i = 0; i < gw; i++) a0 = nc_fmax_into(a0, sm_abs[i]);
        for (int i = gw; i < head_dim; i++) a1 = nc_fmax_into(a1, sm_abs[i]);
        sm_sc[0] = nc_fp8_group_scale(a0);
        sm_sc[1] = (head_dim > gw) ? nc_fp8_group_scale(a1) : 0.0f;
        sm_isc[0] = nc_f32_nz(as_type<uint>(sm_sc[0])) ? nc_fdiv(1.0f, sm_sc[0]) : 0.0f;
        sm_isc[1] = nc_f32_nz(as_type<uint>(sm_sc[1])) ? nc_fdiv(1.0f, sm_sc[1]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm_abs[tid] = (tid < head_dim) ? nc_fabs(vt[tid]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int i = 0; i < gw; i++) a0 = nc_fmax_into(a0, sm_abs[i]);
        for (int i = gw; i < head_dim; i++) a1 = nc_fmax_into(a1, sm_abs[i]);
        sm_sc[2] = nc_fp8_group_scale(a0);
        sm_sc[3] = (head_dim > gw) ? nc_fp8_group_scale(a1) : 0.0f;
        sm_isc[2] = nc_f32_nz(as_type<uint>(sm_sc[2])) ? nc_fdiv(1.0f, sm_sc[2]) : 0.0f;
        sm_isc[3] = nc_f32_nz(as_type<uint>(sm_sc[3])) ? nc_fdiv(1.0f, sm_sc[3]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm_abs[tid] = (tid < idx_dim) ? nc_fabs(ikt[tid]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ai = 0.0f;
        for (int i = 0; i < idx_dim; i++) ai = nc_fmax_into(ai, sm_abs[i]);
        sm_sc[4] = nc_fp8_group_scale(ai);
        sm_isc[4] = nc_f32_nz(as_type<uint>(sm_sc[4])) ? nc_fdiv(1.0f, sm_sc[4]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong row_pos = ulong(pos + t);
    if (tid < 4) kv_scales_cache[row_pos * 4ul + ulong(tid)] = sm_sc[tid];
    if (tid == 0) idx_k_scale_cache[row_pos] = sm_sc[4];
    for (int d = tid; d < head_dim; d += 256) {
        const int g = (d >= gw) ? 1 : 0;
        k_fp8_cache[row_pos * ulong(head_dim) + ulong(d)] = nc_f32_to_e4m3fn(nc_fmul(kt[d], sm_isc[g]));
        v_fp8_cache[row_pos * ulong(head_dim) + ulong(d)] = nc_f32_to_e4m3fn(nc_fmul(vt[d], sm_isc[2 + g]));
    }
    for (int d = tid; d < idx_dim; d += 256)
        idx_k_fp8_cache[row_pos * ulong(idx_dim) + ulong(d)] = nc_f32_to_e4m3fn(nc_fmul(ikt[d], sm_isc[4]));
}

kernel void nc_dsa_prep_q_fp8(device const float *q_idx_raw [[buffer(0)]], device const float *w_idx_raw [[buffer(1)]],
                              device float *q_e4m3_out [[buffer(2)]], device float *w_scaled_out [[buffer(3)]],
                              constant int &idx_heads [[buffer(4)]], constant int &idx_dim [[buffer(5)]],
                              constant int &n_q [[buffer(6)]], NC_IDS) {
    threadgroup float sm_abs[256];
    threadgroup float sm_iqs;
    const int qr = int(tgp.x), tid = int(tpt.x);
    if (qr >= n_q) return;
    const float inv_sqrt = nc_fdiv(1.0f, nc_fsqrt(float(idx_heads * idx_dim)));
    for (int h = 0; h < idx_heads; h++) {
        device const float *qh = q_idx_raw + (ulong(qr) * ulong(idx_heads) + ulong(h)) * ulong(idx_dim);
        device float *qo = q_e4m3_out + (ulong(qr) * ulong(idx_heads) + ulong(h)) * ulong(idx_dim);
        sm_abs[tid] = (tid < idx_dim) ? nc_fabs(qh[tid]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float am = 0.0f;
            for (int i = 0; i < idx_dim; i++) am = nc_fmax_into(am, sm_abs[i]);
            const float qs = nc_fp8_group_scale(am);
            sm_iqs = nc_f32_nz(as_type<uint>(qs)) ? nc_fdiv(1.0f, qs) : 0.0f;
            const float a_h = nc_fmul(w_idx_raw[ulong(qr) * ulong(idx_heads) + ulong(h)], inv_sqrt);
            w_scaled_out[ulong(qr) * ulong(idx_heads) + ulong(h)] = nc_fmul(a_h, qs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float iqs = sm_iqs;
        for (int d = tid; d < idx_dim; d += 256) qo[d] = nc_e4m3fn_to_f32(nc_f32_to_e4m3fn(nc_fmul(qh[d], iqs)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// a key per simdgroup (8 a threadgroup of 32 x 8); the queries and weights read where they lie (CUDA stages them in
// 32 KB of shared memory, past the device's threadgroup limit; the values read and the arithmetic are the same)
kernel void nc_dsa_score_keys(device const float *q_e4m3_batch [[buffer(0)]], device const float *w_scaled_batch [[buffer(1)]],
                              device const uchar *idx_k_fp8_cache [[buffer(2)]], device const float *idx_k_scale_cache [[buffer(3)]],
                              device float *scores_batch [[buffer(4)]], constant int &idx_heads [[buffer(5)]],
                              constant int &idx_dim [[buffer(6)]], constant int &base_slen [[buffer(7)]],
                              constant int &scores_stride [[buffer(8)]], constant int &nbq [[buffer(9)]], NC_IDS) {
    const int lane = int(tpt.x), warp = int(tpt.y);
    const int qtot = idx_heads * idx_dim, max_slen = base_slen + nbq - 1;
    const int s = int(tgp.x) * 8 + warp;
    if (s >= max_slen) return;
    const float ks = idx_k_scale_cache[s];
    if (!nc_f32_nz(as_type<uint>(ks))) {
        if (lane == 0)
            for (int qb = 0; qb < nbq; qb++)
                if (s < base_slen + qb) scores_batch[ulong(qb) * ulong(scores_stride) + ulong(s)] = 0.0f;
        return;
    }
    device const uchar *krow = idx_k_fp8_cache + ulong(s) * ulong(idx_dim);
    float kf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const int ck = (idx_dim + 31) >> 5;
    for (int c = 0; c < 4; c++) {
        const int d = c * 32 + lane;
        if (c < ck && d < idx_dim) kf[c] = nc_e4m3fn_to_f32(krow[d]);
    }
    for (int qb = 0; qb < nbq; qb++) {
        if (s >= base_slen + qb) continue;
        device const float *q_row = q_e4m3_batch + qb * qtot;
        device const float *w_row = w_scaled_batch + qb * idx_heads;
        float tot = 0.0f;
        for (int h = 0; h < idx_heads; h++) {
            device const float *qhh = q_row + h * idx_dim;
            float dot = 0.0f;
            for (int c = 0; c < 4; c++) {
                const int d = c * 32 + lane;
                if (c < ck && d < idx_dim) dot = nc_fadd(dot, nc_fmul(qhh[d], kf[c]));
            }
            dot = nc_fadd(dot, nc_shfl_down_f(dot, 16));
            dot = nc_fadd(dot, nc_shfl_down_f(dot, 8));
            dot = nc_fadd(dot, nc_shfl_down_f(dot, 4));
            dot = nc_fadd(dot, nc_shfl_down_f(dot, 2));
            dot = nc_fadd(dot, nc_shfl_down_f(dot, 1));
            if (lane == 0 && nc_fgt(dot, 0.0f)) tot = nc_fadd(tot, nc_fmul(w_row[h], dot));
        }
        if (lane == 0) scores_batch[ulong(qb) * ulong(scores_stride) + ulong(s)] = nc_fmul(tot, ks);
    }
}

static inline uint nc_float_to_ord_u32(float x) {
    const uint u = as_type<uint>(x);
    if (!nc_f32_nz(u)) return 0x80000000u;
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

// 4-pass radix select; the keys at or above the cutoff emitted in position order (thread order within each chunk of
// 256, as CUDA's ballots and bit scan emit them), the cutoff's ties taken lowest position first
kernel void nc_dsa_topk_select(device const float *scores_batch [[buffer(0)]], device int *sel_batch [[buffer(1)]],
                               constant int &base_slen [[buffer(2)]], constant int &scores_stride [[buffer(3)]],
                               constant int &K_top [[buffer(4)]], NC_IDS) {
    threadgroup atomic_uint sm_hist[256];
    threadgroup uint sm_prefix, sm_mask;
    threadgroup int sm_rem_k;
    threadgroup uchar sm_flag[256];
    const int qb = int(tgp.x), tid = int(tpt.x);
    const int seq_len = base_slen + qb;
    device const float *scores = scores_batch + ulong(qb) * ulong(scores_stride);
    device int *sel_out = sel_batch + ulong(qb) * ulong(K_top);
    if (seq_len <= K_top) {
        for (int s = tid; s < seq_len; s += 256) sel_out[s] = s;
        return;
    }
    if (tid == 0) { sm_prefix = 0u; sm_mask = 0u; sm_rem_k = K_top; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - 8 * pass;
        const uint pref = sm_prefix, msk = sm_mask;
        atomic_store_explicit(&sm_hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s = tid; s < seq_len; s += 256) {
            const uint ord = nc_float_to_ord_u32(scores[s]);
            if ((ord & msk) == pref) atomic_fetch_add_explicit(&sm_hist[(ord >> shift) & 0xFFu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int rem = sm_rem_k;
            uint chosen = 0u;
            for (int b = 255; b >= 0; b--) {
                const int cnt = int(atomic_load_explicit(&sm_hist[b], memory_order_relaxed));
                if (cnt >= rem) { chosen = uint(b); break; }
                rem -= cnt;
            }
            sm_rem_k = rem;
            sm_prefix = pref | (chosen << shift);
            sm_mask = msk | (0xFFu << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint cutoff_ord = sm_prefix;
    int ties_left = sm_rem_k, out_pos = 0;
    for (int s0 = 0; s0 < seq_len; s0 += 256) {
        const int s = s0 + tid;
        uchar f = 0;
        if (s < seq_len) {
            const uint ord = nc_float_to_ord_u32(scores[s]);
            f = ord > cutoff_ord ? 1 : (ord == cutoff_ord ? 2 : 0);
        }
        sm_flag[tid] = f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            for (int i = 0; i < 256; i++) {
                if (sm_flag[i] == 1) sel_out[out_pos++] = s0 + i;
                else if (sm_flag[i] == 2 && ties_left > 0) { sel_out[out_pos++] = s0 + i; ties_left--; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// a selected key row inside the query's causal window [0, seq_len), as the top-K kernel writes them; any other value
// is reported in the error word (the host voids the queued work at its next drain) and row 0 is read in its place, so
// nothing outside the caches is touched. A valid key passes unchanged
static inline int nc_causal_key(int tau, int seq_len, device atomic_uint *err) {
    if (uint(tau) < uint(seq_len)) return tau;
    atomic_fetch_or_explicit(err, 1u, memory_order_relaxed);
    return 0;
}

kernel void nc_mqa_sparse_attn(device const float *q_in [[buffer(0)]], device const uchar *k_fp8_cache [[buffer(1)]],
                               device const uchar *v_fp8_cache [[buffer(2)]], device const float *kv_scales_cache [[buffer(3)]],
                               device const int *sel_keys [[buffer(4)]], device float *attn_out [[buffer(5)]],
                               constant int &n_head [[buffer(6)]], constant int &head_dim [[buffer(7)]],
                               constant int &idx_topk [[buffer(8)]], constant int &pos [[buffer(9)]],
                               constant int &T [[buffer(10)]], device atomic_uint *err [[buffer(11)]],
                               threadgroup float *sm_scores [[threadgroup(0)]], NC_IDS) {
    threadgroup float sm_wmax[8];
    threadgroup float sm_gmax, sm_inv_sum;
    const int h = int(tgp.x), t = int(tgp.y), tid = int(tpt.x), warp = tid >> 5, lane = tid & 31;
    if (h >= n_head || t >= T) return;
    const int seq_len = pos + t + 1;
    const bool is_sparse = seq_len > idx_topk;
    const int n_keys = is_sparse ? idx_topk : seq_len;
    const int gw = head_dim < 128 ? head_dim : 128;
    const float scale = nc_fdiv(1.0f, nc_fsqrt(float(head_dim)));
    device const float *qh = q_in + (ulong(t) * ulong(n_head) + ulong(h)) * ulong(head_dim);
    device const int *tkeys = sel_keys + ulong(t) * ulong(idx_topk);
    float local_max = -1e38f;
    for (int i = warp; i < n_keys; i += 8) {
        const int tau = nc_causal_key(is_sparse ? tkeys[i] : i, seq_len, err);
        device const uchar *kt = k_fp8_cache + ulong(tau) * ulong(head_dim);
        const float ks0 = kv_scales_cache[ulong(tau) * 4ul + 0ul], ks1 = kv_scales_cache[ulong(tau) * 4ul + 1ul];
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            const float kv = nc_fmul(nc_e4m3fn_to_f32(kt[d]), (d >= gw) ? ks1 : ks0);
            dot = nc_fadd(dot, nc_fmul(qh[d], kv));
        }
        dot = nc_fadd(dot, nc_shfl_down_f(dot, 16));
        dot = nc_fadd(dot, nc_shfl_down_f(dot, 8));
        dot = nc_fadd(dot, nc_shfl_down_f(dot, 4));
        dot = nc_fadd(dot, nc_shfl_down_f(dot, 2));
        dot = nc_fadd(dot, nc_shfl_down_f(dot, 1));
        if (lane == 0) {
            const float sc = nc_fmul(dot, scale);
            sm_scores[i] = sc;
            local_max = nc_fmax_into(local_max, sc);
        }
    }
    if (lane == 0) sm_wmax[warp] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float gm = sm_wmax[0];
        for (int w = 1; w < 8; w++) gm = nc_fmax_into(gm, sm_wmax[w]);
        sm_gmax = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gm = sm_gmax;
    for (int i = tid; i < n_keys; i += 256) sm_scores[i] = nc_p_expf(nc_fsub(sm_scores[i], gm));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        nc_f64 zsum = NC_D_ZERO;
        for (int i = 0; i < n_keys; i++) zsum = nc_f64_add(zsum, nc_f64_from_f32(sm_scores[i]));
        sm_inv_sum = nc_fdiv(1.0f, nc_f64_to_f32(zsum));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_z = sm_inv_sum;
    device float *odst = attn_out + (ulong(t) * ulong(n_head) + ulong(h)) * ulong(head_dim);
    for (int d = tid; d < head_dim; d += 256) {
        const int vg = (d >= gw) ? 3 : 2;
        float acc = 0.0f;
        for (int i = 0; i < n_keys; i++) {
            const int tau = nc_causal_key(is_sparse ? tkeys[i] : i, seq_len, err);
            const float vs = kv_scales_cache[ulong(tau) * 4ul + ulong(vg)];
            const float vv = nc_fmul(nc_e4m3fn_to_f32(v_fp8_cache[ulong(tau) * ulong(head_dim) + ulong(d)]), vs);
            acc = nc_fadd(acc, nc_fmul(sm_scores[i], vv));
        }
        odst[d] = nc_fmul(acc, inv_z);
    }
}

// exp_probs_b: NULL in CUDA means a zero bias; gpu_nc_launch binds a zeroed buffer for a NULL there (the same + 0.0f)
kernel void nc_moe_route_and_quant(device const float *gate_logits [[buffer(0)]], device const float *exp_probs_b [[buffer(1)]],
                                   device const ushort *perm_layer [[buffer(2)]], device const float *z_in [[buffer(3)]],
                                   device ushort *slots_out [[buffer(4)]], device float *weights_out [[buffer(5)]],
                                   device nc_q8_block *zq_out [[buffer(6)]], constant float &routed_scale [[buffer(7)]],
                                   constant int &E [[buffer(8)]], constant int &K_used [[buffer(9)]],
                                   constant int &moe_latent [[buffer(10)]], constant int &T [[buffer(11)]],
                                   device atomic_uint *err [[buffer(12)]], NC_IDS) {
    threadgroup float sm_score[512];
    threadgroup float sm_sel[512];
    threadgroup int sm_win[32];
    threadgroup float sm_rw[32];
    const int t = int(tgp.x), tid = int(tpt.x);
    if (t >= T) return;
    device const float *gl = gate_logits + ulong(t) * ulong(E);
    for (int e = tid; e < E; e += 256) {
        const float sc = nc_sigmoid_f32(gl[e]);
        sm_score[e] = sc;
        sm_sel[e] = nc_fadd(sc, exp_probs_b[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float wsum = 0.0f;
        for (int kk = 0; kk < K_used; kk++) {
            int best_e = -1;
            float best_v = -1e38f;
            for (int e = 0; e < E; e++) {
                const float vv = sm_sel[e];
                if (nc_fgt(vv, best_v)) { best_v = vv; best_e = e; }
            }
            if (best_e < 0) {   // nothing left above -1e38 (a NaN or -inf logit or bias): reported, expert 0 read instead
                atomic_fetch_or_explicit(err, 2u, memory_order_relaxed);
                best_e = 0;
            }
            sm_win[kk] = best_e;
            sm_sel[best_e] = -1e38f;
            const float uw = sm_score[best_e];
            sm_rw[kk] = uw;
            wsum = nc_fadd(wsum, uw);
        }
        const float inv_w = nc_fgt(wsum, 0.0f) ? nc_fdiv(routed_scale, wsum) : 0.0f;
        for (int kk = 0; kk < K_used; kk++) {
            slots_out[ulong(t) * ulong(K_used) + ulong(kk)] = perm_layer[sm_win[kk]];
            weights_out[ulong(t) * ulong(K_used) + ulong(kk)] = nc_fmul(sm_rw[kk], inv_w);
        }
    }
    const int n_blocks = moe_latent >> 5;
    device const float *zt = z_in + ulong(t) * ulong(moe_latent);
    device nc_q8_block *zqt = zq_out + ulong(t) * ulong(n_blocks);
    for (int b = tid; b < n_blocks; b += 256) nc_quantize_one_q8_block(zt + b * 32, &zqt[b]);
}

kernel void nc_quantize_q8_rows(device const float *x_in [[buffer(0)]], device nc_q8_block *xq_out [[buffer(1)]],
                                constant int &n_cols [[buffer(2)]], constant int &n_rows [[buffer(3)]], NC_IDS) {
    const int idx = int(tgp.x * ntg.x + tpt.x), total_blocks = n_rows * (n_cols >> 5);
    if (idx >= total_blocks) return;
    nc_quantize_one_q8_block(x_in + ulong(idx) * 32ul, &xq_out[idx]);
}

kernel void nc_moe_combine_topk(device const float *exp_out [[buffer(0)]], device const float *weights [[buffer(1)]],
                                device float *routed_lat_out [[buffer(2)]], constant int &K_used [[buffer(3)]],
                                constant int &moe_latent [[buffer(4)]], constant int &T [[buffer(5)]], NC_IDS) {
    const int idx = int(tgp.x * ntg.x + tpt.x), total = T * moe_latent;
    if (idx >= total) return;
    const int t = idx / moe_latent, d = idx - t * moe_latent;
    device const float *wt = weights + ulong(t) * ulong(K_used);
    device const float *et = exp_out + ulong(t) * ulong(K_used) * ulong(moe_latent) + ulong(d);
    float acc = 0.0f;
    for (int kk = 0; kk < K_used; kk++) acc = nc_fadd(acc, nc_fmul(wt[kk], et[ulong(kk) * ulong(moe_latent)]));
    routed_lat_out[idx] = acc;
}

// MXFP4 expert products (the device-hot experts): E2M1 codes doubled and biased (+12) in a byte table, the block's
// integer dot with the canonical Q8 activation exact (dp4a's sum in plain integers: no product or sum rounds), less
// 12 times the activation's code sum; then CUDA's 8-lane float chain and shuffle tree
struct nc_hot_task { int tok_idx; int pick_k; int slot; int pad; };

static inline uint nc_e2m1_u8(uint c) {
    const ulong lut_lo = 0x181412100F0E0D0Cul, lut_hi = 0x00040608090A0B0Cul;
    const ulong w = (c & 8u) ? lut_hi : lut_lo;
    return uint((w >> ((c & 7u) * 8u)) & 0xFFul);
}
static inline float nc_e8m0_half_to_f32(uchar e) {
    if (e == 0u) return as_type<float>(0x00200000u);
    if (e == 1u) return as_type<float>(0x00400000u);
    if (e == 255u) return as_type<float>(0x7F800000u);
    return as_type<float>(uint(e - 1u) << 23);
}
static inline int nc_mxfp4_block_dot_i32(device const uchar *qs16, device const nc_q8_block *xb) {
    int acc = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const packed_uchar4 q4 = *(device const packed_uchar4 *)(qs16 + k * 4);
        const packed_char4 xlo = *(device const packed_char4 *)(xb->qs + k * 4);
        const packed_char4 xhi = *(device const packed_char4 *)(xb->qs + 16 + k * 4);
        acc += int(nc_e2m1_u8(uint(q4.x) & 0xFu)) * int(xlo.x) + int(nc_e2m1_u8(uint(q4.x) >> 4)) * int(xhi.x);
        acc += int(nc_e2m1_u8(uint(q4.y) & 0xFu)) * int(xlo.y) + int(nc_e2m1_u8(uint(q4.y) >> 4)) * int(xhi.y);
        acc += int(nc_e2m1_u8(uint(q4.z) & 0xFu)) * int(xlo.z) + int(nc_e2m1_u8(uint(q4.z) >> 4)) * int(xhi.z);
        acc += int(nc_e2m1_u8(uint(q4.w) & 0xFu)) * int(xlo.w) + int(nc_e2m1_u8(uint(q4.w) >> 4)) * int(xhi.w);
    }
    return acc - 12 * xb->sum_q;
}

kernel void nc_mxfp4_hot_w1_act(device const uchar *w1_hot [[buffer(0)]], device const nc_q8_block *zq [[buffer(1)]],
                                device const nc_hot_task *tasks [[buffer(2)]], device float *hot_h_out [[buffer(3)]],
                                constant int &moe_latent [[buffer(4)]], constant int &n_ff_exp [[buffer(5)]],
                                constant int &n_tasks [[buffer(6)]], NC_IDS) {
    const int lane8 = int(tpt.x & 7u), row = int(tgp.x) * 32 + int(tpt.x >> 3), task_id = int(tgp.y);
    if (row >= n_ff_exp || task_id >= n_tasks) return;
    const nc_hot_task tk = tasks[task_id];
    const int n_blocks = moe_latent >> 5;
    const ulong row_bytes = ulong(n_blocks) * 17ul, slice_bytes = ulong(n_ff_exp) * row_bytes;
    device const uchar *wrow = w1_hot + ulong(tk.slot) * slice_bytes + ulong(row) * row_bytes;
    device const nc_q8_block *xb_row = zq + ulong(tk.tok_idx) * ulong(n_blocks);
    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        device const uchar *wb = wrow + ulong(b) * 17ul;
        const int ib = nc_mxfp4_block_dot_i32(wb + 1, &xb_row[b]);
        const float sc = nc_fmul_mv(nc_e8m0_half_to_f32(wb[0]), xb_row[b].d);
        acc = nc_fadd_mv(acc, nc_fmul_mv(float(ib), sc));
    }
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 4));
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 2));
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 1));
    if (lane8 == 0) hot_h_out[ulong(task_id) * ulong(n_ff_exp) + ulong(row)] = nc_clamped_relu2_val(acc);
}

kernel void nc_mxfp4_hot_w2(device const uchar *w2_hot [[buffer(0)]], device const nc_q8_block *hot_hq [[buffer(1)]],
                            device const nc_hot_task *tasks [[buffer(2)]], device float *exp_out [[buffer(3)]],
                            constant int &n_ff_exp [[buffer(4)]], constant int &moe_latent [[buffer(5)]],
                            constant int &K_used [[buffer(6)]], constant int &n_tasks [[buffer(7)]], NC_IDS) {
    const int lane8 = int(tpt.x & 7u), row = int(tgp.x) * 32 + int(tpt.x >> 3), task_id = int(tgp.y);
    if (row >= moe_latent || task_id >= n_tasks) return;
    const nc_hot_task tk = tasks[task_id];
    const int n_blocks = n_ff_exp >> 5;
    const ulong row_bytes = ulong(n_blocks) * 17ul, slice_bytes = ulong(moe_latent) * row_bytes;
    device const uchar *wrow = w2_hot + ulong(tk.slot) * slice_bytes + ulong(row) * row_bytes;
    device const nc_q8_block *xb_row = hot_hq + ulong(task_id) * ulong(n_blocks);
    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        device const uchar *wb = wrow + ulong(b) * 17ul;
        const int ib = nc_mxfp4_block_dot_i32(wb + 1, &xb_row[b]);
        const float sc = nc_fmul_mv(nc_e8m0_half_to_f32(wb[0]), xb_row[b].d);
        acc = nc_fadd_mv(acc, nc_fmul_mv(float(ib), sc));
    }
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 4));
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 2));
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 1));
    if (lane8 == 0)
        exp_out[(ulong(tk.tok_idx) * ulong(K_used) + ulong(tk.pick_k)) * ulong(moe_latent) + ulong(row)] = acc;
}

static inline int nc_iq3_xxs_subblock_dot_i32(device const uchar *blk, int ib, device const nc_q8_block *xb,
                                              thread float &db_out) {
    const float d = nc_f16_to_f32(ushort(blk[0]) | ushort(ushort(blk[1]) << 8));
    const uint aux = iq_ld32(blk + 66 + 4 * ib);
    db_out = nc_fmul_mv(nc_fmul_mv(d, nc_fadd_mv(0.5f, float(aux >> 28))), 0.5f);
    device const uchar *qs = blk + 2 + 8 * ib;
    int acc = 0;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint g1 = kiq3xxs_grid[qs[2 * l]];
        const uint g2 = kiq3xxs_grid[qs[2 * l + 1]];
        const uint signs = iq_signs7((aux >> (7 * l)) & 127u);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int m0 = int((g1 >> (8 * j)) & 0xFFu);
            int m1 = int((g2 >> (8 * j)) & 0xFFu);
            if ((signs >> j) & 1u) m0 = -m0;
            if ((signs >> (4 + j)) & 1u) m1 = -m1;
            acc += m0 * int(xb->qs[8 * l + j]) + m1 * int(xb->qs[8 * l + 4 + j]);
        }
    }
    return acc;
}

static inline int nc_iq3_s_subblock_dot_i32(device const uchar *blk, int ib, device const nc_q8_block *xb,
                                            thread float &db_out) {
    const float d = nc_f16_to_f32(ushort(blk[0]) | ushort(ushort(blk[1]) << 8));
    const int p = ib >> 1, h = ib & 1;
    const uint scb = blk[106 + p];
    db_out = nc_fmul_mv(d, float(1 + 2 * int(h ? (scb >> 4) : (scb & 0xFu))));
    const uint hb = blk[66 + 2 * p + h];
    device const uchar *q = blk + 2 + 16 * p + 8 * h;
    device const uchar *sgn = blk + 74 + 8 * p + 4 * h;
    int acc = 0;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint g1 = kiq3s_grid[uint(q[2 * l])     | ((hb << (8 - 2 * l)) & 256u)];
        const uint g2 = kiq3s_grid[uint(q[2 * l + 1]) | ((hb << (7 - 2 * l)) & 256u)];
        const uint signs = sgn[l];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int m0 = int((g1 >> (8 * j)) & 0xFFu);
            int m1 = int((g2 >> (8 * j)) & 0xFFu);
            if ((signs >> j) & 1u) m0 = -m0;
            if ((signs >> (4 + j)) & 1u) m1 = -m1;
            acc += m0 * int(xb->qs[8 * l + j]) + m1 * int(xb->qs[8 * l + 4 + j]);
        }
    }
    return acc;
}

kernel void nc_iq3_xxs_hot_w1_act(device const uchar *w1_hot [[buffer(0)]], device const nc_q8_block *zq [[buffer(1)]],
                                  device const nc_hot_task *tasks [[buffer(2)]], device float *hot_h_out [[buffer(3)]],
                                  constant int &moe_latent [[buffer(4)]], constant int &n_ff_exp [[buffer(5)]],
                                  constant int &n_tasks [[buffer(6)]], NC_IDS) {
    (void)ntg;
    const int lane8 = int(tpt.x & 7u), row = int(tgp.x) * 32 + int(tpt.x >> 3), task_id = int(tgp.y);
    if (row >= n_ff_exp || task_id >= n_tasks) return;
    const nc_hot_task tk = tasks[task_id];
    const int n_blocks = moe_latent >> 5, n_sb = moe_latent >> 8;
    const ulong row_bytes = ulong(n_sb) * 98ul, slice_bytes = ulong(n_ff_exp) * row_bytes;
    device const uchar *wrow = w1_hot + ulong(tk.slot) * slice_bytes + ulong(row) * row_bytes;
    device const nc_q8_block *xb_row = zq + ulong(tk.tok_idx) * ulong(n_blocks);
    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        float db = 0.0f;
        const int ib = nc_iq3_xxs_subblock_dot_i32(wrow + ulong(b >> 3) * 98ul, b & 7, &xb_row[b], db);
        acc = nc_fadd_mv(acc, nc_fmul_mv(float(ib), nc_fmul_mv(db, xb_row[b].d)));
    }
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 4));
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 2));
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 1));
    if (lane8 == 0) hot_h_out[ulong(task_id) * ulong(n_ff_exp) + ulong(row)] = nc_clamped_relu2_val(acc);
}

kernel void nc_iq3_xxs_hot_w2(device const uchar *w2_hot [[buffer(0)]], device const nc_q8_block *hot_hq [[buffer(1)]],
                              device const nc_hot_task *tasks [[buffer(2)]], device float *exp_out [[buffer(3)]],
                              constant int &n_ff_exp [[buffer(4)]], constant int &moe_latent [[buffer(5)]],
                              constant int &K_used [[buffer(6)]], constant int &n_tasks [[buffer(7)]], NC_IDS) {
    (void)ntg;
    const int lane8 = int(tpt.x & 7u), row = int(tgp.x) * 32 + int(tpt.x >> 3), task_id = int(tgp.y);
    if (row >= moe_latent || task_id >= n_tasks) return;
    const nc_hot_task tk = tasks[task_id];
    const int n_blocks = n_ff_exp >> 5, n_sb = n_ff_exp >> 8;
    const ulong row_bytes = ulong(n_sb) * 98ul, slice_bytes = ulong(moe_latent) * row_bytes;
    device const uchar *wrow = w2_hot + ulong(tk.slot) * slice_bytes + ulong(row) * row_bytes;
    device const nc_q8_block *xb_row = hot_hq + ulong(task_id) * ulong(n_blocks);
    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        float db = 0.0f;
        const int ib = nc_iq3_xxs_subblock_dot_i32(wrow + ulong(b >> 3) * 98ul, b & 7, &xb_row[b], db);
        acc = nc_fadd_mv(acc, nc_fmul_mv(float(ib), nc_fmul_mv(db, xb_row[b].d)));
    }
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 4));
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 2));
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 1));
    if (lane8 == 0)
        exp_out[(ulong(tk.tok_idx) * ulong(K_used) + ulong(tk.pick_k)) * ulong(moe_latent) + ulong(row)] = acc;
}

kernel void nc_iq3_s_hot_w1_act(device const uchar *w1_hot [[buffer(0)]], device const nc_q8_block *zq [[buffer(1)]],
                                device const nc_hot_task *tasks [[buffer(2)]], device float *hot_h_out [[buffer(3)]],
                                constant int &moe_latent [[buffer(4)]], constant int &n_ff_exp [[buffer(5)]],
                                constant int &n_tasks [[buffer(6)]], NC_IDS) {
    (void)ntg;
    const int lane8 = int(tpt.x & 7u), row = int(tgp.x) * 32 + int(tpt.x >> 3), task_id = int(tgp.y);
    if (row >= n_ff_exp || task_id >= n_tasks) return;
    const nc_hot_task tk = tasks[task_id];
    const int n_blocks = moe_latent >> 5, n_sb = moe_latent >> 8;
    const ulong row_bytes = ulong(n_sb) * 110ul, slice_bytes = ulong(n_ff_exp) * row_bytes;
    device const uchar *wrow = w1_hot + ulong(tk.slot) * slice_bytes + ulong(row) * row_bytes;
    device const nc_q8_block *xb_row = zq + ulong(tk.tok_idx) * ulong(n_blocks);
    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        float db = 0.0f;
        const int ib = nc_iq3_s_subblock_dot_i32(wrow + ulong(b >> 3) * 110ul, b & 7, &xb_row[b], db);
        acc = nc_fadd_mv(acc, nc_fmul_mv(float(ib), nc_fmul_mv(db, xb_row[b].d)));
    }
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 4));
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 2));
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 1));
    if (lane8 == 0) hot_h_out[ulong(task_id) * ulong(n_ff_exp) + ulong(row)] = nc_clamped_relu2_val(acc);
}

kernel void nc_iq3_s_hot_w2(device const uchar *w2_hot [[buffer(0)]], device const nc_q8_block *hot_hq [[buffer(1)]],
                            device const nc_hot_task *tasks [[buffer(2)]], device float *exp_out [[buffer(3)]],
                            constant int &n_ff_exp [[buffer(4)]], constant int &moe_latent [[buffer(5)]],
                            constant int &K_used [[buffer(6)]], constant int &n_tasks [[buffer(7)]], NC_IDS) {
    (void)ntg;
    const int lane8 = int(tpt.x & 7u), row = int(tgp.x) * 32 + int(tpt.x >> 3), task_id = int(tgp.y);
    if (row >= moe_latent || task_id >= n_tasks) return;
    const nc_hot_task tk = tasks[task_id];
    const int n_blocks = n_ff_exp >> 5, n_sb = n_ff_exp >> 8;
    const ulong row_bytes = ulong(n_sb) * 110ul, slice_bytes = ulong(moe_latent) * row_bytes;
    device const uchar *wrow = w2_hot + ulong(tk.slot) * slice_bytes + ulong(row) * row_bytes;
    device const nc_q8_block *xb_row = hot_hq + ulong(task_id) * ulong(n_blocks);
    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        float db = 0.0f;
        const int ib = nc_iq3_s_subblock_dot_i32(wrow + ulong(b >> 3) * 110ul, b & 7, &xb_row[b], db);
        acc = nc_fadd_mv(acc, nc_fmul_mv(float(ib), nc_fmul_mv(db, xb_row[b].d)));
    }
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 4));
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 2));
    acc = nc_fadd_mv(acc, nc_shfl_down_f(acc, 1));
    if (lane8 == 0)
        exp_out[(ulong(tk.tok_idx) * ulong(K_used) + ulong(tk.pick_k)) * ulong(moe_latent) + ulong(row)] = acc;
}

// The Depth-3 MTP block's own kernels (its experts and projections use the trunk's). The embedding row and the hidden
// source are RMS-normed in CUDA's order (binary64 squares per thread, thread 0 sums the 256 partials), embedding first
static inline ushort nc_f32_to_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

kernel void nc_mtp_prep_concat(device const int *toks [[buffer(0)]], device const int *h_rows [[buffer(1)]],
                               device const uchar *emb [[buffer(2)]], constant int &emb_type [[buffer(3)]],
                               device const float *target_h [[buffer(4)]], device const float *pend_h [[buffer(5)]],
                               device const float *chain_h [[buffer(6)]], device const ushort *enorm_bf16 [[buffer(7)]],
                               device const ushort *hnorm_bf16 [[buffer(8)]], device float *cat_out [[buffer(9)]],
                               constant float &eps [[buffer(10)]], constant int &D [[buffer(11)]],
                               constant int &T [[buffer(12)]], NC_IDS) {
    threadgroup nc_f64 sm_part[256];
    threadgroup float sm_inv;
    const int t = int(tgp.x), tid = int(tpt.x);
    if (t >= T) return;
    const int tok = toks[t];
    device float *co_e = cat_out + ulong(t) * 2ul * ulong(D);
    device float *co_h = co_e + D;

    nc_f64 ss_e = NC_D_ZERO;
    for (int d = tid; d < D; d += 256) {
        const nc_f64 vd = nc_f64_from_f32(nc_emb_elem_val(emb, emb_type, tok, D, d));
        ss_e = nc_f64_add(ss_e, nc_f64_mul(vd, vd));
    }
    sm_part[tid] = ss_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        nc_f64 tot = NC_D_ZERO;
        for (int i = 0; i < 256; i++) tot = nc_f64_add(tot, sm_part[i]);
        const float mean_sq = nc_f64_to_f32(nc_f64_div(tot, nc_f64_from_i32(D)));
        sm_inv = nc_fdiv(1.0f, nc_fsqrt(nc_fadd(mean_sq, eps)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_e = sm_inv;
    for (int d = tid; d < D; d += 256)
        co_e[d] = nc_fmul(nc_fmul(nc_emb_elem_val(emb, emb_type, tok, D, d), inv_e), nc_bf16_to_f32(enorm_bf16[d]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int hr = h_rows[t];
    device const float *hs = (hr >= 0) ? (target_h + ulong(hr) * ulong(D)) : (hr == -1) ? pend_h : chain_h;
    nc_f64 ss_h = NC_D_ZERO;
    for (int d = tid; d < D; d += 256) {
        const nc_f64 vd = nc_f64_from_f32(hs[d]);
        ss_h = nc_f64_add(ss_h, nc_f64_mul(vd, vd));
    }
    sm_part[tid] = ss_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        nc_f64 tot = NC_D_ZERO;
        for (int i = 0; i < 256; i++) tot = nc_f64_add(tot, sm_part[i]);
        const float mean_sq = nc_f64_to_f32(nc_f64_div(tot, nc_f64_from_i32(D)));
        sm_inv = nc_fdiv(1.0f, nc_fsqrt(nc_fadd(mean_sq, eps)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_h = sm_inv;
    for (int d = tid; d < D; d += 256) co_h[d] = nc_fmul(nc_fmul(hs[d], inv_h), nc_bf16_to_f32(hnorm_bf16[d]));
}

// The MTP block's K/V rows in BF16 (round to nearest even) and its indexer key in FP8 with one group scale
kernel void nc_mtp_mqa_store_bf16(device const float *k_in [[buffer(0)]], device const float *v_in [[buffer(1)]],
                                  device const float *idx_k_ln [[buffer(2)]], device ushort *k_bf16_cache [[buffer(3)]],
                                  device ushort *v_bf16_cache [[buffer(4)]], device uchar *idx_k_fp8_cache [[buffer(5)]],
                                  device float *idx_k_scale_cache [[buffer(6)]], constant int &head_dim [[buffer(7)]],
                                  constant int &idx_dim [[buffer(8)]], constant int &pos [[buffer(9)]],
                                  constant int &T [[buffer(10)]], NC_IDS) {
    threadgroup float sm_abs[256];
    threadgroup float sm_inv_sc;
    const int t = int(tgp.x), tid = int(tpt.x);
    if (t >= T) return;
    const int p = pos + t;
    device const float *kr = k_in + ulong(t) * ulong(head_dim);
    device const float *vr = v_in + ulong(t) * ulong(head_dim);
    device ushort *kdst = k_bf16_cache + ulong(p) * ulong(head_dim);
    device ushort *vdst = v_bf16_cache + ulong(p) * ulong(head_dim);
    for (int d = tid; d < head_dim; d += 256) {
        kdst[d] = nc_f32_to_bf16_rne(kr[d]);
        vdst[d] = nc_f32_to_bf16_rne(vr[d]);
    }
    device const float *ikr = idx_k_ln + ulong(t) * ulong(idx_dim);
    sm_abs[tid] = (tid < idx_dim) ? nc_fabs(ikr[tid]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float am = 0.0f;
        for (int i = 0; i < idx_dim; i++) am = nc_fmax_into(am, sm_abs[i]);
        const float sc = nc_fp8_group_scale(am);
        idx_k_scale_cache[p] = sc;
        sm_inv_sc = nc_f32_nz(as_type<uint>(sc)) ? nc_fdiv(1.0f, sc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float isc = sm_inv_sc;
    device uchar *ik_dst = idx_k_fp8_cache + ulong(p) * ulong(idx_dim);
    for (int d = tid; d < idx_dim; d += 256) ik_dst[d] = nc_f32_to_e4m3fn(nc_fmul(ikr[d], isc));
}

// The MTP block's attention over its BF16 caches, dense up to idx_topk keys and over the selected keys past that:
// CUDA's warp-per-key dot (32-lane tree), the max, binary64-twin exps, a binary64 sum by thread 0, then each output
// lane's own chain over the keys in order. Selected keys outside the causal window are reported (nc_causal_key)
kernel void nc_mtp_mqa_attn_bf16(device const float *q_in [[buffer(0)]], device const ushort *k_bf16_cache [[buffer(1)]],
                                 device const ushort *v_bf16_cache [[buffer(2)]], device const int *sel_keys [[buffer(3)]],
                                 device float *attn_out [[buffer(4)]], constant int &n_head [[buffer(5)]],
                                 constant int &head_dim [[buffer(6)]], constant int &idx_topk [[buffer(7)]],
                                 constant int &pos [[buffer(8)]], constant int &T [[buffer(9)]],
                                 device atomic_uint *err [[buffer(10)]], threadgroup float *sm_scores [[threadgroup(0)]],
                                 NC_IDS) {
    threadgroup float sm_wmax[8];
    threadgroup float sm_gmax, sm_inv_sum;
    const int h = int(tgp.x), t = int(tgp.y), tid = int(tpt.x), warp = tid >> 5, lane = tid & 31;
    if (h >= n_head || t >= T) return;
    const int seq_len = pos + t + 1;
    const bool is_sparse = seq_len > idx_topk;
    const int n_keys = is_sparse ? idx_topk : seq_len;
    const float scale = nc_fdiv(1.0f, nc_fsqrt(float(head_dim)));
    device const float *qh = q_in + (ulong(t) * ulong(n_head) + ulong(h)) * ulong(head_dim);
    device const int *tkeys = sel_keys + ulong(t) * ulong(idx_topk);

    float local_max = -1e38f;
    for (int i = warp; i < n_keys; i += 8) {
        const int tau = nc_causal_key(is_sparse ? tkeys[i] : i, seq_len, err);
        device const ushort *kt = k_bf16_cache + ulong(tau) * ulong(head_dim);
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) dot = nc_fadd(dot, nc_fmul(qh[d], nc_bf16_to_f32(kt[d])));
        dot = nc_fadd(dot, nc_shfl_down_f(dot, 16));
        dot = nc_fadd(dot, nc_shfl_down_f(dot, 8));
        dot = nc_fadd(dot, nc_shfl_down_f(dot, 4));
        dot = nc_fadd(dot, nc_shfl_down_f(dot, 2));
        dot = nc_fadd(dot, nc_shfl_down_f(dot, 1));
        if (lane == 0) {
            const float sc = nc_fmul(dot, scale);
            sm_scores[i] = sc;
            local_max = nc_fmax_into(local_max, sc);
        }
    }
    if (lane == 0) sm_wmax[warp] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float gm = sm_wmax[0];
        for (int w = 1; w < 8; w++) gm = nc_fmax_into(gm, sm_wmax[w]);
        sm_gmax = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gm = sm_gmax;
    for (int i = tid; i < n_keys; i += 256) sm_scores[i] = nc_p_expf(nc_fsub(sm_scores[i], gm));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        nc_f64 zsum = NC_D_ZERO;
        for (int i = 0; i < n_keys; i++) zsum = nc_f64_add(zsum, nc_f64_from_f32(sm_scores[i]));
        sm_inv_sum = nc_fdiv(1.0f, nc_f64_to_f32(zsum));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_z = sm_inv_sum;
    device float *odst = attn_out + (ulong(t) * ulong(n_head) + ulong(h)) * ulong(head_dim);
    for (int d = tid; d < head_dim; d += 256) {
        float acc = 0.0f;
        for (int i = 0; i < n_keys; i++) {
            const int tau = nc_causal_key(is_sparse ? tkeys[i] : i, seq_len, err);
            acc = nc_fadd(acc, nc_fmul(sm_scores[i], nc_bf16_to_f32(v_bf16_cache[ulong(tau) * ulong(head_dim) + ulong(d)])));
        }
        odst[d] = nc_fmul(acc, inv_z);
    }
}

// An adapter's delta on the device, y[T][n_out] += s * B (A x[T][n_in]) with model.c lora_apply's chains: t[k] a fmaf
// chain over i ascending from 0 (nc_lora_t), then each output's chain over k ascending and one fmaf with s onto y
// (nc_lora_y); A is [r][n_in], B [n_out][r], t [T][r], all float
kernel void nc_lora_t(device const float *x [[buffer(0)]], device const float *A [[buffer(1)]], device float *tb [[buffer(2)]],
                      constant int &n_in [[buffer(3)]], constant int &r [[buffer(4)]], constant int &T [[buffer(5)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const int k = int(gid.x), t = int(gid.y);
    if (k >= r || t >= T) return;
    device const float *xr = x + ulong(t) * ulong(n_in);
    device const float *ar = A + ulong(k) * ulong(n_in);
    float acc = 0.0f;
    for (int i = 0; i < n_in; i++) acc = nc_ffma(ar[i], xr[i], acc);
    tb[ulong(t) * ulong(r) + ulong(k)] = acc;
}

kernel void nc_lora_y(device const float *tb [[buffer(0)]], device const float *B [[buffer(1)]], device float *y [[buffer(2)]],
                      constant int &r [[buffer(3)]], constant int &n_out [[buffer(4)]], constant int &T [[buffer(5)]],
                      constant float &s [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    const int j = int(gid.x), t = int(gid.y);
    if (j >= n_out || t >= T) return;
    device const float *br = B + ulong(j) * ulong(r);
    device const float *tr = tb + ulong(t) * ulong(r);
    float acc = 0.0f;
    for (int k = 0; k < r; k++) acc = nc_ffma(br[k], tr[k], acc);
    device float *yo = y + ulong(t) * ulong(n_out) + ulong(j);
    *yo = nc_ffma(s, acc, *yo);
}

// Training uses the CPU's ascending row order with an incoming gradient. Metal's native
// compare would skip a subnormal dy, and native fma can flush the product or running sum.
// Match tmvt_args and TMVT_COLS in metal.m.
struct nc_grad_args { int n_in, n_out, nb, row_bytes; ulong w_off; };

constant float nc_tr_kv_mxfp4[16] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                      0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };
static inline float nc_e8m0_to_f32(uchar e) {
    if (e == 0u) return as_type<float>(0x00400000u);
    if (e == 255u) return as_type<float>(0x7F800000u);
    return as_type<float>(uint(e) << 23);
}

enum { NC_GRAD_Q8, NC_GRAD_BF16, NC_GRAD_MXFP4 };
template<int kind>
static inline void nc_grad_rows(device const uchar *wb, device const float *dy, device float *dx,
                                constant nc_grad_args &a, uint2 gid) {
    const int i = int(gid.x), t0 = int(gid.y) * 8;
    if (i >= a.n_in || t0 >= a.nb) return;
    const int n = min(8, a.nb - t0);
    float acc[8];
    for (int k = 0; k < n; k++) acc[k] = dx[ulong(t0 + k) * a.n_in + i];
    device const uchar *row = wb + a.w_off;
    for (int j = 0; j < a.n_out; j++, row += a.row_bytes) {
        float w;
        if (kind == NC_GRAD_MXFP4) {
            device const uchar *b = row + (i / 32) * 17;
            const uint packed = b[1 + (i & 15)];
            const uint code = (i & 16) ? packed >> 4 : packed & 15u;
            w = nc_fmul(nc_tr_kv_mxfp4[code], nc_e8m0_to_f32(b[0]));
        } else if (kind == NC_GRAD_Q8) {
            device const uchar *b = row + (i / 32) * 34;
            const float scale = nc_f16_to_f32(ushort(b[0]) | ushort(ushort(b[1]) << 8));
            w = scale * float(as_type<char>(b[2 + i % 32]));
        } else {
            w = nc_bf16_to_f32(((device const ushort *)row)[i]);
        }
        for (int k = 0; k < n; k++) {
            const float d = dy[ulong(t0 + k) * a.n_out + j];
            if (nc_f32_nz(as_type<uint>(d))) acc[k] = nc_ffma(w, d, acc[k]);
        }
    }
    for (int k = 0; k < n; k++) dx[ulong(t0 + k) * a.n_in + i] = acc[k];
}

kernel void nc_grad_q8_0(device const uchar *w [[buffer(0)]], device const float *dy [[buffer(1)]],
                         device float *dx [[buffer(2)]], constant nc_grad_args &a [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    nc_grad_rows<NC_GRAD_Q8>(w, dy, dx, a, gid);
}

kernel void nc_grad_bf16(device const uchar *w [[buffer(0)]], device const float *dy [[buffer(1)]],
                         device float *dx [[buffer(2)]], constant nc_grad_args &a [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    nc_grad_rows<NC_GRAD_BF16>(w, dy, dx, a, gid);
}

kernel void nc_tr_tmvt_mxfp4(device const uchar *w [[buffer(0)]], device const float *dy [[buffer(1)]],
                         device float *dx [[buffer(2)]], constant nc_grad_args &a [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    nc_grad_rows<NC_GRAD_MXFP4>(w, dy, dx, a, gid);
}

// --train-gpu's expert products (train_mtl, gpu_train_nc_mxfp4): y[r][o] = W[o] . xq[r] for an MXFP4 slice W ([n_out
// rows of n_in / 32 blocks]) on canonical Q8 rows, nc_mxfp4_hot_w1_act's arithmetic (CUDA's and the CPU's: the exact
// integer block dot, the 8-lane guarded float chain, the 4/2/1 tree) with the clamped ReLU^2 when act; the slice at
// byte w_off of buffer 0
struct nc_tr_mx_args { int n_in; int n_out; int rows; int act; ulong w_off; };
kernel void nc_tr_mxfp4_q8(device const uchar *wb [[buffer(0)]], device const nc_q8_block *xq [[buffer(1)]],
                           device float *y [[buffer(2)]], constant nc_tr_mx_args &a [[buffer(3)]], NC_IDS) {
    const int lane8 = int(tpt.x & 7u), row = int(tgp.x) * 32 + int(tpt.x >> 3), r = int(tgp.y);
    if (row >= a.n_out || r >= a.rows) return;
    const int n_blocks = a.n_in >> 5;
    device const uchar *wrow = wb + a.w_off + ulong(row) * ulong(n_blocks) * 17ul;
    device const nc_q8_block *xr = xq + ulong(r) * ulong(n_blocks);
    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        device const uchar *blk = wrow + ulong(b) * 17ul;
        const int ib = nc_mxfp4_block_dot_i32(blk + 1, &xr[b]);
        const float sc = nc_fmul(nc_e8m0_half_to_f32(blk[0]), xr[b].d);
        acc = nc_fadd(acc, nc_fmul(float(ib), sc));
    }
    acc = nc_fadd(acc, nc_shfl_down_f(acc, 4));
    acc = nc_fadd(acc, nc_shfl_down_f(acc, 2));
    acc = nc_fadd(acc, nc_shfl_down_f(acc, 1));
    if (lane8 == 0) y[ulong(r) * ulong(a.n_out) + ulong(row)] = a.act ? nc_clamped_relu2_val(acc) : acc;
}

// Qwen4 3D Interleaved Multimodal RoPE ([11, 11, 10] across half_dim = 32, axis = j % 3)
struct nc_mrope_args { int head_dim, n_heads, half_dim, pos, neox; float mscale; int stride; };
static inline float2 nc_mrope_rot(float x0, float x1, float ang, float mscale) {
#pragma clang fp contract(off)
    float c = precise::cos(ang) * mscale, s = precise::sin(ang) * mscale;
    return float2(x0 * c - x1 * s, x0 * s + x1 * c);
}
kernel void nc_q4_mrope_3d(device float       *v_all [[buffer(0)]],
                           device const float *fr    [[buffer(1)]],
                           device const int   *pos3  [[buffer(2)]],
                           constant nc_mrope_args &a [[buffer(3)]],
                           uint3 gid [[thread_position_in_grid]]) {
    int j = int(gid.x), h = int(gid.y), col = int(gid.z);
    if (j >= a.half_dim || h >= a.n_heads) return;
    int rpos = pos3[3 * col + (j % 3)];
    float ang = float(rpos) * fr[j];
    device float *p = v_all + ulong(col) * ulong(a.stride) + ulong(h * a.head_dim);
    int i0 = a.neox ? j : 2 * j;
    int i1 = a.neox ? j + a.half_dim : i0 + 1;
    float2 y = nc_mrope_rot(p[i0], p[i1], ang, a.mscale);
    p[i0] = y.x;
    p[i1] = y.y;
}
