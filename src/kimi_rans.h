// Lossless 12-bit static-table chunked rANS wire codec for 4096-byte aligned
// O_DIRECT cold expert capsules (SSD-LLaMA, arXiv:2609.18110).
//
// Supports:
//  - Plane Mode 1 (T_MXFP4): lossless 2-plane split into E8M0 block exponents
//    (H ~= 0.79 bits/B) and canonical E2M1 nibble pairs (-0.0 -> +0.0, H ~= 7.29 bits/B).
//  - Plane Mode 2 (KIMI_EXP_DUAL_E8 = 251): 2-plane split of 25B/64-weight Hadamard
//    Dual-E8 superblocks into Plane 0 (17B Stage-1 E8-S2 + 4-bit Stage-2 ratio scales)
//    and Plane 1 (8B Stage-2 E8-S1 sparse residual symbols, ~2.45-2.62 bpw wire).
//  - Plane Mode 0 (generic): 1-plane byte stream for T_Q3_K, T_IQ3_XXS, T_Q4_K, T_Q8_0, T_BF16.
//  - Mode 0xFF ("KMR0"): raw uncompressed passthrough if entropy coding does not shrink
//    the 4096-byte page count, guaranteeing bounded worst-case capsule size.
#ifndef RUNNER_KIMI_RANS_H
#define RUNNER_KIMI_RANS_H

#include "fp16.h"
#include "fpclass.h"
#include "tpool.h"

#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define KM_RANS_MAGIC_COMP   0x31524D4Bu // "KMR1"
#define KM_RANS_MAGIC_RAW    0x30524D4Bu // "KMR0"
#define KM_RANS_PROB_BITS    12u
#define KM_RANS_PROB_SCALE   (1u << KM_RANS_PROB_BITS) // 4096
#define KM_RANS_CHUNK_SHIFT  12u
#define KM_RANS_CHUNK_SYMS   (1u << KM_RANS_CHUNK_SHIFT) // 4096 bytes/chunk
#define KM_RANS_BYTE_L       (1u << 23)

typedef struct {
    uint32_t magic;       // KM_RANS_MAGIC_COMP or KM_RANS_MAGIC_RAW
    uint8_t  plane_mode;  // 0 = 1-plane raw bytes, 1 = 2-plane MXFP4 (e + qs), 0xFF = raw passthrough
    uint8_t  n_planes;    // 1 or 2 (0 for raw passthrough)
    uint16_t chunk_shift; // KM_RANS_CHUNK_SHIFT (12)
    uint32_t raw_bytes;   // exact uncompressed w1+w3+w2 bytes
    uint32_t comp_bytes;  // exact total packet bytes (<= 4096-aligned capsule length)
    uint32_t plane0_len;  // uncompressed bytes in plane 0
    uint32_t plane1_len;  // uncompressed bytes in plane 1
    uint32_t plane0_off;  // byte offset of plane 0 sub-stream inside packet
    uint32_t plane1_off;  // byte offset of plane 1 sub-stream inside packet
} km_rans_hdr;

_Static_assert(sizeof(km_rans_hdr) == 32, "km_rans_hdr must be 32 bytes");

// Normalize 256 byte counts into positive 12-bit frequencies summing to 4096.
static inline void km_rans_build_freqs(const uint8_t *src, size_t len, uint16_t freq[256]) {
    uint64_t cnt[256];
    memset(cnt, 0, sizeof(cnt));
    for (size_t i = 0; i < len; i++) cnt[src[i]]++;

    memset(freq, 0, 256 * sizeof(uint16_t));
    if (len == 0) {
        freq[0] = (uint16_t)KM_RANS_PROB_SCALE;
        return;
    }

    int n_nz = 0;
    for (int s = 0; s < 256; s++) if (cnt[s] > 0) n_nz++;
    if (n_nz <= 1) {
        for (int s = 0; s < 256; s++) {
            if (cnt[s] > 0) { freq[s] = (uint16_t)KM_RANS_PROB_SCALE; return; }
        }
    }

    uint32_t sum = 0;
    int max_s = 0;
    uint64_t max_c = 0;
    for (int s = 0; s < 256; s++) {
        if (cnt[s] == 0) continue;
        if (cnt[s] > max_c) { max_c = cnt[s]; max_s = s; }
        uint64_t scaled = (cnt[s] * (uint64_t)KM_RANS_PROB_SCALE + (len >> 1)) / len;
        if (scaled < 1ULL) scaled = 1ULL;
        if (scaled > (uint64_t)(KM_RANS_PROB_SCALE - (uint32_t)(n_nz - 1)))
            scaled = (uint64_t)(KM_RANS_PROB_SCALE - (uint32_t)(n_nz - 1));
        freq[s] = (uint16_t)scaled;
        sum += (uint32_t)scaled;
    }

    while (sum > KM_RANS_PROB_SCALE) {
        // Reduce largest frequency > 1
        int best = -1;
        uint16_t best_f = 1;
        for (int s = 0; s < 256; s++) {
            if (freq[s] > best_f) { best_f = freq[s]; best = s; }
        }
        if (best < 0) break;
        freq[best]--;
        sum--;
    }
    if (sum < KM_RANS_PROB_SCALE) {
        freq[max_s] = (uint16_t)(freq[max_s] + (uint16_t)(KM_RANS_PROB_SCALE - sum));
    }
}

// Encode one plane into dst[0..dst_cap-1]. Returns encoded byte length, or 0 on overflow.
// Layout:
//   [0..511]   : uint16_t freq[256] (sum == 4096)
//   [512..515] : uint32_t n_chunks
//   [516..519] : uint32_t raw_len
//   [520 .. 520 + 4*(n_chunks+1) - 1]: uint32_t chunk_off[n_chunks + 1] (relative to payload_base)
//   payload_base + chunk_off[c]: [uint32_t final_state_le | renorm_bytes_forward...]
static inline size_t km_rans_encode_plane(const uint8_t *src, size_t len,
                                          uint8_t *dst, size_t dst_cap) {
    uint32_t n_chunks = (uint32_t)((len + KM_RANS_CHUNK_SYMS - 1u) >> KM_RANS_CHUNK_SHIFT);
    size_t hdr_b = 520u + 4u * ((size_t)n_chunks + 1u);
    if (hdr_b > dst_cap) return 0;

    uint16_t freq[256];
    uint16_t cum[256];
    km_rans_build_freqs(src, len, freq);
    uint16_t acc = 0;
    for (int s = 0; s < 256; s++) {
        cum[s] = acc;
        acc = (uint16_t)(acc + freq[s]);
    }

    memcpy(dst, freq, 512u);
    uint32_t raw_u32 = (uint32_t)len;
    memcpy(dst + 512u, &n_chunks, 4u);
    memcpy(dst + 516u, &raw_u32, 4u);

    uint32_t *chunk_off = (uint32_t *)(dst + 520u);
    uint8_t  *pay_base  = dst + hdr_b;
    size_t    pay_cap   = dst_cap - hdr_b;
    size_t    pay_pos   = 0;

    uint8_t rev_buf[KM_RANS_CHUNK_SYMS * 2u + 16u];

    for (uint32_t c = 0; c < n_chunks; c++) {
        chunk_off[c] = (uint32_t)pay_pos;
        size_t s0 = (size_t)c << KM_RANS_CHUNK_SHIFT;
        size_t clen = (s0 + KM_RANS_CHUNK_SYMS <= len) ? KM_RANS_CHUNK_SYMS : (len - s0);
        const uint8_t *cs = src + s0;

        uint32_t x = KM_RANS_BYTE_L;
        size_t rpos = sizeof(rev_buf);

        for (size_t i = clen; i > 0; i--) {
            uint8_t sym = cs[i - 1u];
            uint32_t fs = (uint32_t)freq[sym];
            uint32_t cs_v = (uint32_t)cum[sym];
            uint32_t x_max = ((KM_RANS_BYTE_L >> KM_RANS_PROB_BITS) << 8) * fs;
            while (x >= x_max) {
                if (rpos == 0) return 0;
                rev_buf[--rpos] = (uint8_t)(x & 0xFFu);
                x >>= 8;
            }
            x = ((x / fs) << KM_RANS_PROB_BITS) + (x % fs) + cs_v;
        }

        size_t stream_b = sizeof(rev_buf) - rpos;
        if (pay_pos + 4u + stream_b > pay_cap) return 0;
        memcpy(pay_base + pay_pos, &x, 4u);
        if (stream_b > 0)
            memcpy(pay_base + pay_pos + 4u, rev_buf + rpos, stream_b);
        pay_pos += 4u + stream_b;
    }
    chunk_off[n_chunks] = (uint32_t)pay_pos;
    return hdr_b + pay_pos;
}

// Encode a full expert capsule `{w1, w3, w2}` (`raw_bytes` bytes) into `dst` (capacity `max_stride`,
// a multiple of 4096). Zero-pads up to the 4096-byte page boundary and returns the exact 4096-aligned
// capsule byte size (`>= 4096`, `<= max_stride`), or 0 on error.
static inline size_t km_rans_encode_capsule_ex(const uint8_t *raw_src, size_t raw_bytes,
                                               int qtype, bool single_plane_e8,
                                               uint8_t *dst, size_t max_stride) {
    size_t raw_need_4k = (32u + raw_bytes + 4095u) & ~(size_t)4095u;
    if (max_stride < raw_need_4k || raw_bytes == 0) return 0;

    bool is_mxfp4   = (qtype == 39)  && ((raw_bytes % 17u) == 0);
    bool is_dual_e8 = (qtype == 251) && ((raw_bytes % 25u) == 0);
    size_t tmp_cap = max_stride;
    uint8_t *comp_buf = (uint8_t *)malloc(tmp_cap);
    if (!comp_buf) return 0;

    size_t comp_tot = 0;
    bool comp_ok = false;

    if (is_dual_e8 && single_plane_e8) {
        size_t n_blk  = raw_bytes / 25u;
        size_t len0   = n_blk * 17u;
        uint8_t *p0   = (uint8_t *)malloc(len0);
        if (p0) {
            for (size_t b = 0; b < n_blk; b++) {
                memcpy(p0 + b * 17u, raw_src + b * 25u, 16u);
                p0[b * 17u + 16u] = 0u;
            }
            size_t p0_off = 32u;
            size_t p0_b = km_rans_encode_plane(p0, len0, comp_buf + p0_off, tmp_cap - p0_off);
            if (p0_b > 0) {
                comp_tot = p0_off + p0_b;
                km_rans_hdr hdr;
                memset(&hdr, 0, sizeof(hdr));
                hdr.magic       = KM_RANS_MAGIC_COMP;
                hdr.plane_mode  = 2u;
                hdr.n_planes    = 1u;
                hdr.chunk_shift = (uint16_t)KM_RANS_CHUNK_SHIFT;
                hdr.raw_bytes   = (uint32_t)raw_bytes;
                hdr.comp_bytes  = (uint32_t)comp_tot;
                hdr.plane0_len  = (uint32_t)len0;
                hdr.plane1_len  = 0u;
                hdr.plane0_off  = (uint32_t)p0_off;
                hdr.plane1_off  = 0u;
                memcpy(comp_buf, &hdr, sizeof(hdr));
                comp_ok = true;
            }
            free(p0);
        }
    } else if (is_mxfp4 || is_dual_e8) {
        size_t stride_sb = is_mxfp4 ? 17u : 25u;
        size_t p0_unit   = is_mxfp4 ? 1u  : 17u;
        size_t p1_unit   = is_mxfp4 ? 16u : 8u;
        uint8_t pmode    = is_mxfp4 ? 1u  : 2u;
        size_t n_blk     = raw_bytes / stride_sb;
        uint8_t *planes  = (uint8_t *)malloc(raw_bytes);
        if (planes) {
            size_t len0 = n_blk * p0_unit;
            size_t len1 = n_blk * p1_unit;
            uint8_t *p0 = planes;
            uint8_t *p1 = planes + len0;
            for (size_t b = 0; b < n_blk; b++) {
                memcpy(p0 + b * p0_unit, raw_src + b * stride_sb, p0_unit);
                memcpy(p1 + b * p1_unit, raw_src + b * stride_sb + p0_unit, p1_unit);
            }
            size_t p0_off = 32u;
            size_t p0_b = km_rans_encode_plane(p0, len0, comp_buf + p0_off, tmp_cap - p0_off);
            if (p0_b > 0) {
                size_t p1_off = (p0_off + p0_b + 7u) & ~(size_t)7u;
                for (size_t z = p0_off + p0_b; z < p1_off && z < tmp_cap; z++) comp_buf[z] = 0;
                if (p1_off < tmp_cap) {
                    size_t p1_b = km_rans_encode_plane(p1, len1, comp_buf + p1_off, tmp_cap - p1_off);
                    if (p1_b > 0) {
                        comp_tot = p1_off + p1_b;
                        km_rans_hdr hdr;
                        memset(&hdr, 0, sizeof(hdr));
                        hdr.magic       = KM_RANS_MAGIC_COMP;
                        hdr.plane_mode  = pmode;
                        hdr.n_planes    = 2u;
                        hdr.chunk_shift = (uint16_t)KM_RANS_CHUNK_SHIFT;
                        hdr.raw_bytes   = (uint32_t)raw_bytes;
                        hdr.comp_bytes  = (uint32_t)comp_tot;
                        hdr.plane0_len  = (uint32_t)len0;
                        hdr.plane1_len  = (uint32_t)len1;
                        hdr.plane0_off  = (uint32_t)p0_off;
                        hdr.plane1_off  = (uint32_t)p1_off;
                        memcpy(comp_buf, &hdr, sizeof(hdr));
                        comp_ok = true;
                    }
                }
            }
            free(planes);
        }
    } else {
        size_t p0_off = 32u;
        size_t p0_b = km_rans_encode_plane(raw_src, raw_bytes, comp_buf + p0_off, tmp_cap - p0_off);
        if (p0_b > 0) {
            comp_tot = p0_off + p0_b;
            km_rans_hdr hdr;
            memset(&hdr, 0, sizeof(hdr));
            hdr.magic       = KM_RANS_MAGIC_COMP;
            hdr.plane_mode  = 0u;
            hdr.n_planes    = 1u;
            hdr.chunk_shift = (uint16_t)KM_RANS_CHUNK_SHIFT;
            hdr.raw_bytes   = (uint32_t)raw_bytes;
            hdr.comp_bytes  = (uint32_t)comp_tot;
            hdr.plane0_len  = (uint32_t)raw_bytes;
            hdr.plane1_len  = 0u;
            hdr.plane0_off  = (uint32_t)p0_off;
            hdr.plane1_off  = 0u;
            memcpy(comp_buf, &hdr, sizeof(hdr));
            comp_ok = true;
        }
    }

    size_t comp_4k = comp_ok ? ((comp_tot + 4095u) & ~(size_t)4095u) : SIZE_MAX;
    if (comp_ok && comp_4k < raw_need_4k) {
        memcpy(dst, comp_buf, comp_tot);
        if (comp_4k > comp_tot) memset(dst + comp_tot, 0, comp_4k - comp_tot);
        free(comp_buf);
        return comp_4k;
    }

    free(comp_buf);
    km_rans_hdr raw_hdr;
    memset(&raw_hdr, 0, sizeof(raw_hdr));
    raw_hdr.magic       = KM_RANS_MAGIC_RAW;
    raw_hdr.plane_mode  = 0xFFu;
    raw_hdr.n_planes    = 0u;
    raw_hdr.chunk_shift = (uint16_t)KM_RANS_CHUNK_SHIFT;
    raw_hdr.raw_bytes   = (uint32_t)raw_bytes;
    raw_hdr.comp_bytes  = (uint32_t)(32u + raw_bytes);
    memcpy(dst, &raw_hdr, 32u);
    memcpy(dst + 32u, raw_src, raw_bytes);
    if (raw_need_4k > 32u + raw_bytes)
        memset(dst + 32u + raw_bytes, 0, raw_need_4k - (32u + raw_bytes));
    return raw_need_4k;
}

static inline size_t km_rans_encode_capsule(const uint8_t *raw_src, size_t raw_bytes,
                                            int qtype, uint8_t *dst, size_t max_stride) {
    return km_rans_encode_capsule_ex(raw_src, raw_bytes, qtype, false, dst, max_stride);
}

// Width-aware Dual-E8 / Single-E8 capsule encoder: only uses 25-byte pair splitting
// (plane_mode 1 / 2) when both row widths are multiples of 64 (zero 13-byte half-pair
// row tails); for 32-mod-64 row widths, falls back to lossless 1-plane byte rANS
// (plane_mode 0) so single-stage and dual-stage row tails roundtrip bit-identically.
static inline size_t km_rans_encode_capsule_dual_e8(const uint8_t *raw_src, size_t raw_bytes,
                                                    int exp_in, int n_ff_exp,
                                                    bool single_plane_e8,
                                                    uint8_t *dst, size_t max_stride) {
    bool pair_aligned = (exp_in > 0) && (n_ff_exp > 0) &&
                        ((exp_in & 63) == 0) && ((n_ff_exp & 63) == 0);
    if (!pair_aligned)
        return km_rans_encode_capsule_ex(raw_src, raw_bytes, 0, false, dst, max_stride);
    return km_rans_encode_capsule_ex(raw_src, raw_bytes, 251, single_plane_e8, dst, max_stride);
}

typedef struct {
    const uint8_t  *plane_base;
    size_t          plane_avail;
    const uint16_t *freq;
    const uint16_t *cum;
    const uint8_t  *sym_lut;
    const uint32_t *chunk_off;
    const uint8_t  *pay_base;
    size_t          pay_avail;
    uint32_t        n_chunks;
    uint32_t        raw_len;
    int             scatter_mode; // 0 = direct dst[i], 1 = MXFP4 e (dst[i*17]), 2 = MXFP4 qs (dst[(i>>4)*17 + 1 + (i&15)])
    uint8_t        *dst;
    bool            ok;
} km_rans_dec_ctx;

static inline void km_rans_dec_worker(void *arg, int c0, int c1) {
    km_rans_dec_ctx *ctx = (km_rans_dec_ctx *)arg;
    for (int ci = c0; ci < c1; ci++) {
        uint32_t c = (uint32_t)ci;
        if (c >= ctx->n_chunks) break;
        uint32_t o0 = ctx->chunk_off[c];
        uint32_t o1 = ctx->chunk_off[c + 1u];
        if (o1 < o0 || (o1 - o0) < 4u || (size_t)o1 > ctx->pay_avail) {
            ctx->ok = false;
            return;
        }
        const uint8_t *p = ctx->pay_base + o0;
        const uint8_t *pend = ctx->pay_base + o1;
        uint32_t x = 0;
        memcpy(&x, p, 4u);
        p += 4u;

        size_t s0 = (size_t)c << KM_RANS_CHUNK_SHIFT;
        size_t clen = (s0 + KM_RANS_CHUNK_SYMS <= (size_t)ctx->raw_len)
                    ? KM_RANS_CHUNK_SYMS : ((size_t)ctx->raw_len - s0);

        if (ctx->scatter_mode == 0) {
            uint8_t *out = ctx->dst + s0;
            for (size_t i = 0; i < clen; i++) {
                uint32_t slot = x & 4095u;
                uint8_t sym = ctx->sym_lut[slot];
                x = (uint32_t)ctx->freq[sym] * (x >> 12) + slot - (uint32_t)ctx->cum[sym];
                while (x < KM_RANS_BYTE_L && p < pend) x = (x << 8) | (*p++);
                out[i] = sym;
            }
        } else if (ctx->scatter_mode == 1) {
            for (size_t i = 0; i < clen; i++) {
                uint32_t slot = x & 4095u;
                uint8_t sym = ctx->sym_lut[slot];
                x = (uint32_t)ctx->freq[sym] * (x >> 12) + slot - (uint32_t)ctx->cum[sym];
                while (x < KM_RANS_BYTE_L && p < pend) x = (x << 8) | (*p++);
                ctx->dst[(s0 + i) * 17u] = sym;
            }
        } else if (ctx->scatter_mode == 2) {
            for (size_t i = 0; i < clen; i++) {
                uint32_t slot = x & 4095u;
                uint8_t sym = ctx->sym_lut[slot];
                x = (uint32_t)ctx->freq[sym] * (x >> 12) + slot - (uint32_t)ctx->cum[sym];
                while (x < KM_RANS_BYTE_L && p < pend) x = (x << 8) | (*p++);
                size_t idx = s0 + i;
                ctx->dst[(idx >> 4) * 17u + 1u + (idx & 15u)] = sym;
            }
        } else if (ctx->scatter_mode == 3) {
            size_t dst_off = (s0 / 17u) * 25u;
            size_t rem17   = s0 % 17u;
            for (size_t i = 0; i < clen; i++) {
                uint32_t slot = x & 4095u;
                uint8_t sym = ctx->sym_lut[slot];
                x = (uint32_t)ctx->freq[sym] * (x >> 12) + slot - (uint32_t)ctx->cum[sym];
                while (x < KM_RANS_BYTE_L && p < pend) x = (x << 8) | (*p++);
                ctx->dst[dst_off + rem17] = sym;
                if (++rem17 == 17u) {
                    rem17 = 0u;
                    dst_off += 25u;
                }
            }
        } else {
            for (size_t i = 0; i < clen; i++) {
                uint32_t slot = x & 4095u;
                uint8_t sym = ctx->sym_lut[slot];
                x = (uint32_t)ctx->freq[sym] * (x >> 12) + slot - (uint32_t)ctx->cum[sym];
                while (x < KM_RANS_BYTE_L && p < pend) x = (x << 8) | (*p++);
                size_t idx = s0 + i;
                ctx->dst[(idx >> 3) * 25u + 17u + (idx & 7u)] = sym;
            }
        }
        if (p != pend || x != KM_RANS_BYTE_L) {
            ctx->ok = false;
            return;
        }
    }
}

static inline bool km_rans_validate_plane_hdr(const uint8_t *pbuf, size_t pavail,
                                              uint32_t expect_raw_len,
                                              uint32_t *n_chunks_out) {
    if (pavail < 524u) return false;
    uint32_t sum = 0;
    for (int s = 0; s < 256; s++) {
        uint16_t fs = 0;
        memcpy(&fs, pbuf + (size_t)s * 2u, 2u);
        if (sum + (uint32_t)fs > 4096u) return false;
        sum += (uint32_t)fs;
    }
    if (sum != 4096u) return false;

    uint32_t n_chunks = 0, raw_len = 0;
    memcpy(&n_chunks, pbuf + 512u, 4u);
    memcpy(&raw_len,  pbuf + 516u, 4u);
    if (raw_len != expect_raw_len) return false;
    if (n_chunks != (uint32_t)((expect_raw_len + KM_RANS_CHUNK_SYMS - 1u) >> KM_RANS_CHUNK_SHIFT))
        return false;
    size_t hdr_b = 520u + 4u * ((size_t)n_chunks + 1u);
    if (hdr_b > pavail) return false;

    size_t pay_avail = pavail - hdr_b;
    uint32_t o_prev = 0;
    memcpy(&o_prev, pbuf + 520u, 4u);
    if (n_chunks > 0 && o_prev != 0u) return false;
    for (uint32_t c = 0; c < n_chunks; c++) {
        uint32_t o_next = 0;
        memcpy(&o_next, pbuf + 520u + 4u * (size_t)(c + 1u), 4u);
        if (o_next < o_prev || (o_next - o_prev) < 4u || (size_t)o_next > pay_avail)
            return false;
        o_prev = o_next;
    }
    if (n_chunks_out) *n_chunks_out = n_chunks;
    return true;
}

static inline bool km_rans_decode_plane_cpu(const uint8_t *pbuf, size_t pavail,
                                            uint32_t expect_raw_len, int scatter_mode,
                                            uint8_t *dst, tpool *tp) {
    if (pavail < 524u) return false;
    uint16_t freq[256];
    uint16_t cum[256];
    uint8_t  sym_lut[4096];
    memcpy(freq, pbuf, 512u);

    uint32_t sum = 0;
    for (int s = 0; s < 256; s++) {
        cum[s] = (uint16_t)sum;
        uint32_t fs = freq[s];
        if (sum + fs > 4096u) return false;
        for (uint32_t k = 0; k < fs; k++) sym_lut[sum + k] = (uint8_t)s;
        sum += fs;
    }
    if (sum != 4096u) return false;

    uint32_t n_chunks = 0;
    if (!km_rans_validate_plane_hdr(pbuf, pavail, expect_raw_len, &n_chunks))
        return false;
    uint32_t raw_len = expect_raw_len;
    size_t hdr_b = 520u + 4u * ((size_t)n_chunks + 1u);

    km_rans_dec_ctx ctx = {
        .plane_base   = pbuf,
        .plane_avail  = pavail,
        .freq         = freq,
        .cum          = cum,
        .sym_lut      = sym_lut,
        .chunk_off    = (const uint32_t *)(pbuf + 520u),
        .pay_base     = pbuf + hdr_b,
        .pay_avail    = pavail - hdr_b,
        .n_chunks     = n_chunks,
        .raw_len      = raw_len,
        .scatter_mode = scatter_mode,
        .dst          = dst,
        .ok           = true
    };
    if (tp && n_chunks >= 32u)
        tpool_run(tp, km_rans_dec_worker, &ctx, (int)n_chunks);
    else
        km_rans_dec_worker(&ctx, 0, (int)n_chunks);
    return ctx.ok;
}

static inline bool km_rans_decode_capsule_cpu_ex(const uint8_t *pkt, size_t pkt_cap,
                                                 size_t expect_raw_bytes,
                                                 bool plane0_only,
                                                 uint8_t *dst_raw, tpool *tp) {
    if (pkt_cap < 32u) return false;
    km_rans_hdr hdr;
    memcpy(&hdr, pkt, 32u);
    if (hdr.raw_bytes != (uint32_t)expect_raw_bytes) return false;
    if (hdr.magic == KM_RANS_MAGIC_RAW && hdr.plane_mode == 0xFFu) {
        if (32u + expect_raw_bytes > pkt_cap) return false;
        memcpy(dst_raw, pkt + 32u, expect_raw_bytes);
        return true;
    }
    if (hdr.magic != KM_RANS_MAGIC_COMP || hdr.chunk_shift != KM_RANS_CHUNK_SHIFT)
        return false;
    bool do_p0_only = plane0_only && (hdr.plane_mode == 2u) && (hdr.n_planes == 2u);
    if (!do_p0_only && hdr.comp_bytes > pkt_cap)
        return false;

    if (hdr.plane_mode == 0u && hdr.n_planes == 1u) {
        if (hdr.plane0_off < 32u || hdr.plane0_off >= hdr.comp_bytes ||
            hdr.plane0_len != (uint32_t)expect_raw_bytes)
            return false;
        return km_rans_decode_plane_cpu(pkt + hdr.plane0_off,
                                        (size_t)(hdr.comp_bytes - hdr.plane0_off),
                                        hdr.plane0_len, 0, dst_raw, tp);
    }
    if (hdr.plane_mode == 2u && hdr.n_planes == 1u) {
        if ((expect_raw_bytes % 25u) != 0) return false;
        size_t n_blk = expect_raw_bytes / 25u;
        if (hdr.plane0_len != (uint32_t)(n_blk * 17u) || hdr.plane1_len != 0u ||
            hdr.plane0_off < 32u || hdr.plane0_off >= hdr.comp_bytes)
            return false;
        if (!km_rans_decode_plane_cpu(pkt + hdr.plane0_off,
                                      (size_t)(hdr.comp_bytes - hdr.plane0_off),
                                      hdr.plane0_len, 3, dst_raw, tp))
            return false;
        for (size_t b = 0; b < n_blk; b++)
            memset(dst_raw + b * 25u + 16u, 0, 9u);
        return true;
    }
    if ((hdr.plane_mode == 1u || hdr.plane_mode == 2u) && hdr.n_planes == 2u) {
        size_t stride_sb = (hdr.plane_mode == 1u) ? 17u : 25u;
        size_t p0_unit   = (hdr.plane_mode == 1u) ? 1u  : 17u;
        size_t p1_unit   = (hdr.plane_mode == 1u) ? 16u : 8u;
        int    sm0       = (hdr.plane_mode == 1u) ? 1   : 3;
        int    sm1       = (hdr.plane_mode == 1u) ? 2   : 4;
        if ((expect_raw_bytes % stride_sb) != 0) return false;
        size_t n_blk = expect_raw_bytes / stride_sb;
        if (hdr.plane0_len != (uint32_t)(n_blk * p0_unit) ||
            hdr.plane1_len != (uint32_t)(n_blk * p1_unit))
            return false;
        if (hdr.plane0_off < 32u || hdr.plane1_off <= hdr.plane0_off ||
            hdr.plane1_off >= hdr.comp_bytes)
            return false;
        if (do_p0_only) {
            if ((size_t)hdr.plane1_off > pkt_cap) return false;
            if (!km_rans_decode_plane_cpu(pkt + hdr.plane0_off,
                                          (size_t)(hdr.plane1_off - hdr.plane0_off),
                                          hdr.plane0_len, sm0, dst_raw, tp))
                return false;
            // Zero 4-bit Stage-2 scale nibbles (byte 16) + S1 symbols (bytes 17..24) so s2 == 0.0f
            for (size_t b = 0; b < n_blk; b++)
                memset(dst_raw + b * 25u + 16u, 0, 9u);
            return true;
        }
        return km_rans_decode_plane_cpu(pkt + hdr.plane0_off,
                                        (size_t)(hdr.plane1_off - hdr.plane0_off),
                                        hdr.plane0_len, sm0, dst_raw, tp) &&
               km_rans_decode_plane_cpu(pkt + hdr.plane1_off,
                                        (size_t)(hdr.comp_bytes - hdr.plane1_off),
                                        hdr.plane1_len, sm1, dst_raw, tp);
    }
    return false;
}

static inline bool km_rans_decode_capsule_cpu(const uint8_t *pkt, size_t pkt_cap,
                                              size_t expect_raw_bytes,
                                              uint8_t *dst_raw, tpool *tp) {
    return km_rans_decode_capsule_cpu_ex(pkt, pkt_cap, expect_raw_bytes, false, dst_raw, tp);
}

// -----------------------------------------------------------------------------
// Clean-Room Hadamard Dual-E8 (S2 + S1 4-bit Ratio Scale) Sub-IQ3_XXS Codec
//   - Code: KIMI_EXP_DUAL_E8 = 251
//   - Unpacked layout: 25 bytes per 64 weights (3.125 bpw; 13 bytes for odd tail 32-block):
//       [0..7]   : Block 0 Stage-1 E8-S2 (2B FP16 s1_0 + 6B four 12-bit E8-S2 syms 0..2400)
//       [8..15]  : Block 1 Stage-1 E8-S2 (2B FP16 s1_1 + 6B four 12-bit E8-S2 syms 0..2400)
//       [16]     : 4-bit Stage-2 ratio scales u0 | (u1 << 4), s2_k = fp16(s1_k * (u_k / 24.0f))
//       [17..20] : Block 0 Stage-2 E8-S1 residual syms 0..240 (4 bytes)
//       [21..24] : Block 1 Stage-2 E8-S1 residual syms 0..240 (4 bytes)
//   - Every Gosset E8 coordinate p_k in {0, +-0.5, +-1.0, +-1.5, +-2.0} is an exact
//     OCP FP4 E2M1 nibble (2 * p_k in [-4..+4]).
// -----------------------------------------------------------------------------
#define KM_E8_S1_COUNT  241
#define KM_E8_S2_COUNT  2401
#define KM_E8_HASH_SIZE 8192u
#define KM_E8_HASH_MASK (KM_E8_HASH_SIZE - 1u)

typedef struct {
    int8_t   coords2[KM_E8_S2_COUNT][8]; // 2 * p_k in [-4..+4]
    uint32_t nib8[KM_E8_S2_COUNT];       // 8 packed 4-bit E2M1 nibbles of p_k
    uint8_t  norm2[KM_E8_S2_COUNT];      // ||p||^2 in {0, 2, 4}
    uint64_t hash_keys[KM_E8_HASH_SIZE];
    uint16_t hash_vals[KM_E8_HASH_SIZE];
    uint8_t  hash_used[KM_E8_HASH_SIZE];
} km_e8_lut;

static inline size_t km_dual_e8_row_bytes(int n_in) {
    if (n_in <= 0 || (n_in & 31) != 0) return 0u;
    int nb = n_in >> 5;
    return (size_t)(nb >> 1) * 25u + (size_t)(nb & 1) * 13u;
}

static inline uint32_t km_dual_e8_block_signs32(int blk32_idx) {
    uint64_t z = 0x517CC1B727220A95ULL + ((uint64_t)(uint32_t)blk32_idx * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (uint32_t)z;
}

// Orthonormal block-32 signed Walsh-Hadamard transform Q_b * v_b:
// <Q_b w_b, Q_b x_b> == <w_b, x_b> with zero output inverse-Hadamard needed!
static inline void km_dual_e8_hadamard32_row_scalar(const float *src, float *dst, int n_cols) {
    const float inv_sqrt32 = 0.17677669529663689f;
    int nb = n_cols >> 5;
    for (int b = 0; b < nb; b++) {
        uint32_t sbits = km_dual_e8_block_signs32(b);
        const float *sv = src + (size_t)b * 32u;
        float *dv = dst + (size_t)b * 32u;
        for (int j = 0; j < 32; j++) {
            float sgn = ((sbits >> j) & 1u) ? -1.0f : 1.0f;
            dv[j] = sv[j] * sgn;
        }
        for (int stride = 1; stride < 32; stride <<= 1) {
            for (int base = 0; base < 32; base += (stride << 1)) {
                for (int j = 0; j < stride; j++) {
                    float a = dv[base + j];
                    float c = dv[base + j + stride];
                    dv[base + j]          = a + c;
                    dv[base + j + stride] = a - c;
                }
            }
        }
        for (int j = 0; j < 32; j++) dv[j] *= inv_sqrt32;
    }
}

#if defined(__AVX2__)
// 0-ULP IEEE-754 bit-identical in-register 4-YMM AVX2 block-32 signed Walsh-Hadamard transform
// (executes the exact sign-mul, 5 butterfly add/sub stages, and final inv_sqrt32 mul without FMA).
static inline __m256 km_had32_avx2_stage123(__m256 v) {
    // Stage 1 (stride 1): (0,1), (2,3), (4,5), (6,7)
    __m256 ev1 = _mm256_moveldup_ps(v);
    __m256 od1 = _mm256_movehdup_ps(v);
    v = _mm256_blend_ps(_mm256_add_ps(ev1, od1), _mm256_sub_ps(ev1, od1), 0xAA);
    // Stage 2 (stride 2): (0,2), (1,3), (4,6), (5,7)
    __m256 lo2 = _mm256_permute_ps(v, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 hi2 = _mm256_permute_ps(v, _MM_SHUFFLE(3, 2, 3, 2));
    v = _mm256_blend_ps(_mm256_add_ps(lo2, hi2), _mm256_sub_ps(lo2, hi2), 0xCC);
    // Stage 3 (stride 4): (0,4), (1,5), (2,6), (3,7)
    __m256 lo4 = _mm256_permute2f128_ps(v, v, 0x00);
    __m256 hi4 = _mm256_permute2f128_ps(v, v, 0x11);
    return _mm256_blend_ps(_mm256_add_ps(lo4, hi4), _mm256_sub_ps(lo4, hi4), 0xF0);
}

static inline void km_dual_e8_hadamard32_row(const float *src, float *dst, int n_cols) {
    const __m256  scale    = _mm256_set1_ps(0.17677669529663689f);
    const __m256  pos_one  = _mm256_set1_ps(1.0f);
    const __m256  neg_one  = _mm256_set1_ps(-1.0f);
    const __m256i bit_mask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    int nb = n_cols >> 5;
    for (int b = 0; b < nb; b++) {
        uint32_t sbits = km_dual_e8_block_signs32(b);
        const float *sv = src + (size_t)b * 32u;
        float *dv = dst + (size_t)b * 32u;

        __m256i m0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)(sbits & 0xFFu)), bit_mask), bit_mask);
        __m256i m1 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)((sbits >> 8) & 0xFFu)), bit_mask), bit_mask);
        __m256i m2 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)((sbits >> 16) & 0xFFu)), bit_mask), bit_mask);
        __m256i m3 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)((sbits >> 24) & 0xFFu)), bit_mask), bit_mask);

        __m256 v0 = km_had32_avx2_stage123(_mm256_mul_ps(_mm256_loadu_ps(sv +  0), _mm256_blendv_ps(pos_one, neg_one, _mm256_castsi256_ps(m0))));
        __m256 v1 = km_had32_avx2_stage123(_mm256_mul_ps(_mm256_loadu_ps(sv +  8), _mm256_blendv_ps(pos_one, neg_one, _mm256_castsi256_ps(m1))));
        __m256 v2 = km_had32_avx2_stage123(_mm256_mul_ps(_mm256_loadu_ps(sv + 16), _mm256_blendv_ps(pos_one, neg_one, _mm256_castsi256_ps(m2))));
        __m256 v3 = km_had32_avx2_stage123(_mm256_mul_ps(_mm256_loadu_ps(sv + 24), _mm256_blendv_ps(pos_one, neg_one, _mm256_castsi256_ps(m3))));

        // Stage 4 (stride 8)
        __m256 t0 = _mm256_add_ps(v0, v1);
        __m256 t1 = _mm256_sub_ps(v0, v1);
        __m256 t2 = _mm256_add_ps(v2, v3);
        __m256 t3 = _mm256_sub_ps(v2, v3);

        // Stage 5 (stride 16) + orthonormal scale
        _mm256_storeu_ps(dv +  0, _mm256_mul_ps(_mm256_add_ps(t0, t2), scale));
        _mm256_storeu_ps(dv +  8, _mm256_mul_ps(_mm256_add_ps(t1, t3), scale));
        _mm256_storeu_ps(dv + 16, _mm256_mul_ps(_mm256_sub_ps(t0, t2), scale));
        _mm256_storeu_ps(dv + 24, _mm256_mul_ps(_mm256_sub_ps(t1, t3), scale));
    }
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
static inline float32x4_t km_had32_neon_stage12(float32x4_t q, uint32_t sb4) {
    static const uint32_t bmask_arr[4] = { 1u, 2u, 4u, 8u };
    uint32x4_t bmask = vld1q_u32(bmask_arr);
    uint32x4_t tst   = vceqq_u32(vandq_u32(vdupq_n_u32(sb4), bmask), bmask);
    float32x4_t sgn  = vbslq_f32(tst, vdupq_n_f32(-1.0f), vdupq_n_f32(1.0f));
    q = vmulq_f32(q, sgn);
    // Stage 1 (stride 1)
    float32x4_t ev = vtrn1q_f32(q, q);
    float32x4_t od = vtrn2q_f32(q, q);
    q = vtrn1q_f32(vaddq_f32(ev, od), vsubq_f32(ev, od));
    // Stage 2 (stride 2)
    float32x2_t lo = vget_low_f32(q);
    float32x2_t hi = vget_high_f32(q);
    return vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));
}

static inline void km_dual_e8_hadamard32_row(const float *src, float *dst, int n_cols) {
    const float inv_sqrt32 = 0.17677669529663689f;
    int nb = n_cols >> 5;
    for (int b = 0; b < nb; b++) {
        uint32_t sbits = km_dual_e8_block_signs32(b);
        const float *sv = src + (size_t)b * 32u;
        float *dv = dst + (size_t)b * 32u;

        float32x4_t q0 = km_had32_neon_stage12(vld1q_f32(sv +  0), (sbits >>  0) & 0xFu);
        float32x4_t q1 = km_had32_neon_stage12(vld1q_f32(sv +  4), (sbits >>  4) & 0xFu);
        float32x4_t q2 = km_had32_neon_stage12(vld1q_f32(sv +  8), (sbits >>  8) & 0xFu);
        float32x4_t q3 = km_had32_neon_stage12(vld1q_f32(sv + 12), (sbits >> 12) & 0xFu);
        float32x4_t q4 = km_had32_neon_stage12(vld1q_f32(sv + 16), (sbits >> 16) & 0xFu);
        float32x4_t q5 = km_had32_neon_stage12(vld1q_f32(sv + 20), (sbits >> 20) & 0xFu);
        float32x4_t q6 = km_had32_neon_stage12(vld1q_f32(sv + 24), (sbits >> 24) & 0xFu);
        float32x4_t q7 = km_had32_neon_stage12(vld1q_f32(sv + 28), (sbits >> 28) & 0xFu);

        // Stage 3 (stride 4)
        float32x4_t a0 = vaddq_f32(q0, q1), a1 = vsubq_f32(q0, q1);
        float32x4_t a2 = vaddq_f32(q2, q3), a3 = vsubq_f32(q2, q3);
        float32x4_t a4 = vaddq_f32(q4, q5), a5 = vsubq_f32(q4, q5);
        float32x4_t a6 = vaddq_f32(q6, q7), a7 = vsubq_f32(q6, q7);

        // Stage 4 (stride 8)
        float32x4_t b0 = vaddq_f32(a0, a2), b1 = vaddq_f32(a1, a3);
        float32x4_t b2 = vsubq_f32(a0, a2), b3 = vsubq_f32(a1, a3);
        float32x4_t b4 = vaddq_f32(a4, a6), b5 = vaddq_f32(a5, a7);
        float32x4_t b6 = vsubq_f32(a4, a6), b7 = vsubq_f32(a5, a7);

        // Stage 5 (stride 16) + orthonormal scale
        vst1q_f32(dv +  0, vmulq_n_f32(vaddq_f32(b0, b4), inv_sqrt32));
        vst1q_f32(dv +  4, vmulq_n_f32(vaddq_f32(b1, b5), inv_sqrt32));
        vst1q_f32(dv +  8, vmulq_n_f32(vaddq_f32(b2, b6), inv_sqrt32));
        vst1q_f32(dv + 12, vmulq_n_f32(vaddq_f32(b3, b7), inv_sqrt32));
        vst1q_f32(dv + 16, vmulq_n_f32(vsubq_f32(b0, b4), inv_sqrt32));
        vst1q_f32(dv + 20, vmulq_n_f32(vsubq_f32(b1, b5), inv_sqrt32));
        vst1q_f32(dv + 24, vmulq_n_f32(vsubq_f32(b2, b6), inv_sqrt32));
        vst1q_f32(dv + 28, vmulq_n_f32(vsubq_f32(b3, b7), inv_sqrt32));
    }
}
#else
static inline void km_dual_e8_hadamard32_row(const float *src, float *dst, int n_cols) {
    km_dual_e8_hadamard32_row_scalar(src, dst, n_cols);
}
#endif

static inline uint64_t km_e8_pack_coords2(const int8_t c[8]) {
    uint64_t k = 0ULL;
    for (int i = 0; i < 8; i++)
        k |= ((uint64_t)(uint8_t)(c[i] + 8)) << (i * 8);
    return k;
}

static inline uint32_t km_e8_hash64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xFF51AFD7ED558CCDULL;
    k ^= k >> 33;
    return (uint32_t)k;
}

static inline uint8_t km_e8_coord2_to_e2m1(int8_t c2) {
    if (c2 == 0) return 0u;
    uint8_t sign = (c2 < 0) ? 0x8u : 0x0u;
    int a = (c2 < 0) ? -(int)c2 : (int)c2;
    return (uint8_t)(sign | (uint8_t)a);
}

static inline void km_e8_record_pt(km_e8_lut *lut, int *cur, const int8_t c[8], uint8_t n2) {
    int idx = (*cur)++;
    uint32_t nib = 0u;
    for (int k = 0; k < 8; k++) {
        lut->coords2[idx][k] = c[k];
        nib |= ((uint32_t)km_e8_coord2_to_e2m1(c[k])) << (k * 4);
    }
    lut->nib8[idx]  = nib;
    lut->norm2[idx] = n2;
    uint64_t key = km_e8_pack_coords2(c);
    uint32_t sl  = km_e8_hash64(key) & KM_E8_HASH_MASK;
    while (lut->hash_used[sl]) sl = (sl + 1u) & KM_E8_HASH_MASK;
    lut->hash_used[sl] = 1u;
    lut->hash_keys[sl] = key;
    lut->hash_vals[sl] = (uint16_t)idx;
}

static inline const km_e8_lut *km_e8_get_lut(void) {
    static km_e8_lut s_lut;
    static atomic_int s_state = 0; // 0=uninit, 1=building, 2=ready
    int st = atomic_load_explicit(&s_state, memory_order_acquire);
    if (st == 2) return &s_lut;
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(&s_state, &expected, 1,
                                                memory_order_acq_rel, memory_order_acquire)) {
        memset(&s_lut, 0, sizeof(s_lut));
        int cur = 0;
        int8_t zero[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        km_e8_record_pt(&s_lut, &cur, zero, 0u);

        static const int8_t ev[5] = { -4, -2, 0, 2, 4 };
        static const int8_t od[4] = { -3, -1, 1, 3 };
        for (int shell = 1; shell <= 2; shell++) {
            int tsq = (shell == 1) ? 8 : 16;
            uint8_t n2 = (uint8_t)(shell * 2);
            int8_t c[8];
            for (int i0 = 0; i0 < 5; i0++) { c[0] = ev[i0]; int s0 = c[0]*c[0]; if (s0 > tsq) continue;
            for (int i1 = 0; i1 < 5; i1++) { c[1] = ev[i1]; int s1 = s0 + c[1]*c[1]; if (s1 > tsq) continue;
            for (int i2 = 0; i2 < 5; i2++) { c[2] = ev[i2]; int s2 = s1 + c[2]*c[2]; if (s2 > tsq) continue;
            for (int i3 = 0; i3 < 5; i3++) { c[3] = ev[i3]; int s3 = s2 + c[3]*c[3]; if (s3 > tsq) continue;
            for (int i4 = 0; i4 < 5; i4++) { c[4] = ev[i4]; int s4 = s3 + c[4]*c[4]; if (s4 > tsq) continue;
            for (int i5 = 0; i5 < 5; i5++) { c[5] = ev[i5]; int s5 = s4 + c[5]*c[5]; if (s5 > tsq) continue;
            for (int i6 = 0; i6 < 5; i6++) { c[6] = ev[i6]; int s6 = s5 + c[6]*c[6]; if (s6 > tsq) continue;
            for (int i7 = 0; i7 < 5; i7++) { c[7] = ev[i7];
                if (s6 + c[7]*c[7] == tsq && ((c[0]+c[1]+c[2]+c[3]+c[4]+c[5]+c[6]+c[7]) & 3) == 0)
                    km_e8_record_pt(&s_lut, &cur, c, n2);
            }}}}}}}}
            for (int i0 = 0; i0 < 4; i0++) { c[0] = od[i0]; int s0 = c[0]*c[0]; if (s0 > tsq) continue;
            for (int i1 = 0; i1 < 4; i1++) { c[1] = od[i1]; int s1 = s0 + c[1]*c[1]; if (s1 > tsq) continue;
            for (int i2 = 0; i2 < 4; i2++) { c[2] = od[i2]; int s2 = s1 + c[2]*c[2]; if (s2 > tsq) continue;
            for (int i3 = 0; i3 < 4; i3++) { c[3] = od[i3]; int s3 = s2 + c[3]*c[3]; if (s3 > tsq) continue;
            for (int i4 = 0; i4 < 4; i4++) { c[4] = od[i4]; int s4 = s3 + c[4]*c[4]; if (s4 > tsq) continue;
            for (int i5 = 0; i5 < 4; i5++) { c[5] = od[i5]; int s5 = s4 + c[5]*c[5]; if (s5 > tsq) continue;
            for (int i6 = 0; i6 < 4; i6++) { c[6] = od[i6]; int s6 = s5 + c[6]*c[6]; if (s6 > tsq) continue;
            for (int i7 = 0; i7 < 4; i7++) { c[7] = od[i7];
                if (s6 + c[7]*c[7] == tsq && ((c[0]+c[1]+c[2]+c[3]+c[4]+c[5]+c[6]+c[7]) & 3) == 0)
                    km_e8_record_pt(&s_lut, &cur, c, n2);
            }}}}}}}}
        }
        atomic_store_explicit(&s_state, 2, memory_order_release);
        return &s_lut;
    }
    while (atomic_load_explicit(&s_state, memory_order_acquire) != 2) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }
    return &s_lut;
}

static inline uint16_t km_e8_nearest_vec8(const km_e8_lut *lut, const float z[8], int max_idx) {
    float az[8];
    int8_t sgn[8];
    int ord[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    for (int k = 0; k < 8; k++) {
        az[k]  = fabsf(z[k]);
        sgn[k] = (z[k] >= 0.0f) ? (int8_t)1 : (int8_t)-1;
    }
    for (int i = 1; i < 8; i++) {
        int key = ord[i];
        float kv = az[key];
        int j = i - 1;
        while (j >= 0 && az[ord[j]] < kv) { ord[j + 1] = ord[j]; j--; }
        ord[j + 1] = key;
    }

    float best_sc = 0.0f;
    int8_t best_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    {
        float sc = 2.0f - 2.0f * (az[ord[0]] + az[ord[1]]);
        if (sc < best_sc) {
            best_sc = sc;
            memset(best_c, 0, 8);
            best_c[ord[0]] = (int8_t)(2 * sgn[ord[0]]);
            best_c[ord[1]] = (int8_t)(2 * sgn[ord[1]]);
        }
    }
    {
        int8_t c[8];
        int sum_c = 0;
        float dot2 = 0.0f;
        for (int k = 0; k < 8; k++) { c[k] = sgn[k]; sum_c += c[k]; dot2 += az[k]; }
        if ((sum_c & 3) != 0) {
            int last = ord[7];
            c[last] = (int8_t)(-c[last]);
            dot2 -= 2.0f * az[last];
        }
        float sc = 2.0f - dot2;
        if (sc < best_sc) { best_sc = sc; memcpy(best_c, c, 8); }
    }

    if (max_idx > KM_E8_S1_COUNT) {
        {
            float sc = 4.0f - 4.0f * az[ord[0]];
            if (sc < best_sc) {
                best_sc = sc;
                memset(best_c, 0, 8);
                best_c[ord[0]] = (int8_t)(4 * sgn[ord[0]]);
            }
        }
        {
            float sc = 4.0f - 2.0f * (az[ord[0]] + az[ord[1]] + az[ord[2]] + az[ord[3]]);
            if (sc < best_sc) {
                best_sc = sc;
                memset(best_c, 0, 8);
                for (int r = 0; r < 4; r++) best_c[ord[r]] = (int8_t)(2 * sgn[ord[r]]);
            }
        }
        {
            int m = ord[0];
            int8_t c[8];
            int sum_c = 0;
            float dot2 = 0.0f;
            for (int k = 0; k < 8; k++) {
                if (k == m) { c[k] = (int8_t)(3 * sgn[k]); dot2 += 3.0f * az[k]; }
                else        { c[k] = sgn[k];               dot2 += az[k]; }
                sum_c += c[k];
            }
            if ((sum_c & 3) != 0) {
                int min_k = (ord[7] != m) ? ord[7] : ord[6];
                c[min_k] = (int8_t)(-c[min_k]);
                dot2 -= 2.0f * az[min_k];
            }
            float sc = 4.0f - dot2;
            if (sc < best_sc) { best_sc = sc; memcpy(best_c, c, 8); }
        }
    }

    uint64_t key = km_e8_pack_coords2(best_c);
    uint32_t sl  = km_e8_hash64(key) & KM_E8_HASH_MASK;
    while (lut->hash_used[sl]) {
        if (lut->hash_keys[sl] == key) return lut->hash_vals[sl];
        sl = (sl + 1u) & KM_E8_HASH_MASK;
    }
    return 0u;
}

static inline void km_dual_e8_encode_blk32(const km_e8_lut *lut, const float wb[32],
                                           uint8_t s2_out8[8], uint8_t *u4_out, uint8_t s1_out4[4]) {
    static const float mults[13] = {
        0.55f, 0.65f, 0.75f, 0.82f, 0.88f, 0.94f, 1.00f,
        1.06f, 1.12f, 1.20f, 1.30f, 1.45f, 1.65f
    };
    float amax = 0.0f;
    for (int j = 0; j < 32; j++) {
        float av = fabsf(wb[j]);
        if (av > amax) amax = av;
    }
    if (amax == 0.0f) {
        memset(s2_out8, 0, 8u);
        *u4_out = 0u;
        memset(s1_out4, 0, 4u);
        return;
    }

    float d0 = amax / 1.75f;
    float best_err = 1e30f;
    f16_t best_h = 0u;
    uint16_t best_s2[4] = {0u, 0u, 0u, 0u};

    for (int c = 0; c < 13; c++) {
        f16_t hc = f32_to_f16(d0 * mults[c]);
        float dc = f16_to_f32(hc);
        if (dc <= 0.0f) continue;
        float inv_dc = 1.0f / dc;
        uint16_t csyms[4];
        float wp_dot = 0.0f, pp_dot = 0.0f;
        for (int m = 0; m < 4; m++) {
            float z[8];
            for (int k = 0; k < 8; k++) z[k] = wb[m * 8 + k] * inv_dc;
            uint16_t sym = km_e8_nearest_vec8(lut, z, KM_E8_S2_COUNT);
            csyms[m] = sym;
            for (int k = 0; k < 8; k++)
                wp_dot += wb[m * 8 + k] * (0.5f * (float)lut->coords2[sym][k]);
            pp_dot += (float)lut->norm2[sym];
        }
        f16_t try_h[2] = { hc, hc };
        int n_try = 1;
        if (pp_dot > 0.0f && wp_dot > 0.0f) {
            try_h[1] = f32_to_f16(wp_dot / pp_dot);
            if (try_h[1] != hc) n_try = 2;
        }
        for (int ti = 0; ti < n_try; ti++) {
            float hdt = 0.5f * f16_to_f32(try_h[ti]);
            float err = 0.0f;
            for (int m = 0; m < 4; m++) {
                const int8_t *c2 = lut->coords2[csyms[m]];
                for (int k = 0; k < 8; k++) {
                    float df = wb[m * 8 + k] - (float)c2[k] * hdt;
                    err += df * df;
                }
            }
            if (err < best_err) {
                best_err = err;
                best_h   = try_h[ti];
                memcpy(best_s2, csyms, sizeof(best_s2));
            }
        }
    }

    s2_out8[0] = (uint8_t)(best_h & 0xFFu);
    s2_out8[1] = (uint8_t)(best_h >> 8);
    s2_out8[2] = (uint8_t)(best_s2[0] & 0xFFu);
    s2_out8[3] = (uint8_t)(((best_s2[0] >> 8) & 0x0Fu) | ((best_s2[1] & 0x0Fu) << 4));
    s2_out8[4] = (uint8_t)((best_s2[1] >> 4) & 0xFFu);
    s2_out8[5] = (uint8_t)(best_s2[2] & 0xFFu);
    s2_out8[6] = (uint8_t)(((best_s2[2] >> 8) & 0x0Fu) | ((best_s2[3] & 0x0Fu) << 4));
    s2_out8[7] = (uint8_t)((best_s2[3] >> 4) & 0xFFu);

    float s1_f = f16_to_f32(best_h);
    float hs1  = 0.5f * s1_f;
    float res[32];
    float best_rerr = 0.0f;
    for (int m = 0; m < 4; m++) {
        const int8_t *c2 = lut->coords2[best_s2[m]];
        for (int k = 0; k < 8; k++) {
            float rv = wb[m * 8 + k] - (float)c2[k] * hs1;
            res[m * 8 + k] = rv;
            best_rerr += rv * rv;
        }
    }
    uint8_t best_u = 0u;
    uint8_t best_s1[4] = {0u, 0u, 0u, 0u};
    if (s1_f > 0.0f && best_rerr > 0.0f) {
        for (uint8_t u = 1u; u <= 15u; u++) {
            float sc2 = f16_to_f32(f32_to_f16(s1_f * ((float)u / 24.0f)));
            if (sc2 <= 0.0f) continue;
            float inv2 = 1.0f / sc2;
            float hsc2 = 0.5f * sc2;
            uint8_t cand_s1[4];
            float err = 0.0f;
            for (int m = 0; m < 4; m++) {
                float z[8];
                for (int k = 0; k < 8; k++) z[k] = res[m * 8 + k] * inv2;
                uint16_t sym = km_e8_nearest_vec8(lut, z, KM_E8_S1_COUNT);
                cand_s1[m] = (uint8_t)sym;
                const int8_t *c2 = lut->coords2[sym];
                for (int k = 0; k < 8; k++) {
                    float df = res[m * 8 + k] - (float)c2[k] * hsc2;
                    err += df * df;
                }
            }
            if (err < best_rerr) {
                best_rerr = err;
                best_u    = u;
                memcpy(best_s1, cand_s1, 4u);
            }
        }
    }
    *u4_out = best_u;
    memcpy(s1_out4, best_s1, 4u);
}

static inline bool km_dual_e8_encode_row(const float *src, uint8_t *dst, int n_in) {
    if (!src || !dst || n_in < 32 || (n_in & 31) != 0) return false;
    const km_e8_lut *lut = km_e8_get_lut();
    float rot_stk[4096];
    float *rot = (n_in <= 4096) ? rot_stk : (float *)malloc((size_t)n_in * sizeof(float));
    if (!rot) return false;
    km_dual_e8_hadamard32_row(src, rot, n_in);

    int nb = n_in >> 5;
    int n_pairs = nb >> 1;
    for (int p = 0; p < n_pairs; p++) {
        uint8_t *sb = dst + (size_t)p * 25u;
        uint8_t u0 = 0u, u1 = 0u;
        km_dual_e8_encode_blk32(lut, rot + (size_t)(2 * p + 0) * 32u, sb + 0,  &u0, sb + 17);
        km_dual_e8_encode_blk32(lut, rot + (size_t)(2 * p + 1) * 32u, sb + 8,  &u1, sb + 21);
        sb[16] = (uint8_t)((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));
    }
    if (nb & 1) {
        uint8_t *tb = dst + (size_t)n_pairs * 25u;
        uint8_t u0 = 0u;
        km_dual_e8_encode_blk32(lut, rot + (size_t)(nb - 1) * 32u, tb + 0, &u0, tb + 9);
        tb[8] = (uint8_t)(u0 & 0x0Fu);
    }
    if (rot != rot_stk) free(rot);
    return true;
}

// -----------------------------------------------------------------------------
// Block-32 Rotated Cholesky GPTQ Encoder for Hadamard Dual-E8 & 1-Plane Single-E8 Tail:
//   Minimizes true activation-weighted output error (w - \hat{w})^T (Q_b diag(h_b) Q_b^T) (w - \hat{w})
//   with exact Schur/Cholesky error feedback across the four 8D Gosset E8 sub-vectors m = 0..3.
// -----------------------------------------------------------------------------
typedef struct {
    bool  is_aniso;
    float G[32][32];
    float S[4][8][8];   // Exact 8x8 Schur-complement subblock metrics S_m = G_{mm} - G_{m,>m} B_m
    float s_inv_max[4]; // 1 / max_diag(S_m) for projected-gradient Babai proposals
    float B0[24][8];    // G_{8..31, 8..31}^{-1}  * G_{8..31, 0..7}
    float B1[16][8];    // G_{16..31, 16..31}^{-1}* G_{16..31, 8..15}
    float B2[8][8];     // G_{24..31, 24..31}^{-1}* G_{24..31, 16..23}
} km_dual_e8_blk_gptq;

typedef struct {
    int                  n_in;
    int                  nb;
    bool                 has_aniso;
    km_dual_e8_blk_gptq *blks;
} km_dual_e8_gptq_plan;

static inline bool km_gptq_solve_spd(int n, const double *A, const double *Rhs, int nrhs, float *Out) {
    double L[32 * 32];
    memset(L, 0, sizeof(L));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[i * n + j];
            for (int k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (s <= 1e-12) return false;
                L[i * n + j] = sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    for (int col = 0; col < nrhs; col++) {
        double y[32], x[32];
        for (int i = 0; i < n; i++) {
            double s = Rhs[i * nrhs + col];
            for (int k = 0; k < i; k++) s -= L[i * n + k] * y[k];
            y[i] = s / L[i * n + i];
        }
        for (int i = n - 1; i >= 0; i--) {
            double s = y[i];
            for (int k = i + 1; k < n; k++) s -= L[k * n + i] * x[k];
            x[i] = s / L[i * n + i];
        }
        for (int i = 0; i < n; i++)
            Out[i * nrhs + col] = (float)x[i];
    }
    return true;
}

static inline void km_dual_e8_gptq_plan_free(km_dual_e8_gptq_plan *p) {
    if (!p) return;
    free(p->blks);
    memset(p, 0, sizeof(*p));
}

static inline bool km_dual_e8_gptq_plan_init(km_dual_e8_gptq_plan *p, int n_in,
                                             const float *in_hess_diag) {
    if (!p || n_in < 32 || (n_in & 31) != 0) return false;
    memset(p, 0, sizeof(*p));
    p->n_in = n_in;
    p->nb   = n_in >> 5;
    if (!in_hess_diag) return true;

    bool any_aniso = false;
    for (int b = 0; b < p->nb && !any_aniso; b++) {
        float hmin = 1e30f, hmax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float v = in_hess_diag[b * 32 + j];
            if (v > 0.0f && fp_isfinite(v)) {
                if (v < hmin) hmin = v;
                if (v > hmax) hmax = v;
            }
        }
        if (hmax > 1.25f * (hmin > 1e-30f ? hmin : 1e-30f))
            any_aniso = true;
    }
    if (!any_aniso) return true;

    p->blks = (km_dual_e8_blk_gptq *)calloc((size_t)p->nb, sizeof(km_dual_e8_blk_gptq));
    if (!p->blks) return false;

    const double inv32 = 1.0 / 32.0;
    for (int b = 0; b < p->nb; b++) {
        km_dual_e8_blk_gptq *gb = &p->blks[b];
        const float *hb = in_hess_diag + (size_t)b * 32u;
        double mean_h = 0.0;
        for (int j = 0; j < 32; j++) {
            double v = (hb[j] > 0.0f && fp_isfinite(hb[j])) ? (double)hb[j] : 0.0;
            mean_h += v;
        }
        mean_h *= inv32;
        double d[32];
        double dmin = 1e30, dmax = 0.0;
        if (mean_h <= 1e-20) {
            for (int j = 0; j < 32; j++) d[j] = 1.0;
            dmin = dmax = 1.0;
        } else {
            for (int j = 0; j < 32; j++) {
                double r = ((hb[j] > 0.0f && fp_isfinite(hb[j])) ? (double)hb[j] : 0.0) / mean_h;
                if (r < 1e-3) r = 1e-3;
                if (r > 1e3)  r = 1e3;
                d[j] = r;
                if (r < dmin) dmin = r;
                if (r > dmax) dmax = r;
            }
        }
        gb->is_aniso = (dmax > 1.25 * dmin);
        if (!gb->is_aniso) continue;

        // Build Q_b[32][32] = (1/sqrt(32)) * H_32 * diag(sbits)
        uint32_t sbits = km_dual_e8_block_signs32(b);
        double Q[32][32];
        for (int col = 0; col < 32; col++) {
            double v[32];
            memset(v, 0, sizeof(v));
            v[col] = ((sbits >> col) & 1u) ? -1.0 : 1.0;
            for (int stride = 1; stride < 32; stride <<= 1) {
                for (int base = 0; base < 32; base += (stride << 1)) {
                    for (int j = 0; j < stride; j++) {
                        double a = v[base + j], c = v[base + j + stride];
                        v[base + j]          = a + c;
                        v[base + j + stride] = a - c;
                    }
                }
            }
            for (int row = 0; row < 32; row++)
                Q[row][col] = v[row] * 0.17677669529663689;
        }

        double Gd[32][32];
        for (int r = 0; r < 32; r++) {
            for (int c = r; c < 32; c++) {
                double s = 0.0;
                for (int k = 0; k < 32; k++) s += Q[r][k] * d[k] * Q[c][k];
                if (r == c) s += 0.02;
                Gd[r][c] = Gd[c][r] = s;
                gb->G[r][c] = gb->G[c][r] = (float)s;
            }
        }

        // Precompute exact Schur/Cholesky feedback matrices B0 (24x8), B1 (16x8), B2 (8x8)
        // and exact 8x8 intra-subblock Schur metrics S_m (so e^T G e == sum_m e_tilde_m^T S_m e_tilde_m)
        for (int m = 0; m < 3; m++) {
            int r0 = (m + 1) * 8;
            int nr = 32 - r0;
            int c0 = m * 8;
            double SubA[24 * 24], SubRhs[24 * 8];
            for (int i = 0; i < nr; i++) {
                for (int j = 0; j < nr; j++)
                    SubA[i * nr + j] = Gd[r0 + i][r0 + j];
                for (int j = 0; j < 8; j++)
                    SubRhs[i * 8 + j] = Gd[r0 + i][c0 + j];
            }
            float *dst_B = (m == 0) ? &gb->B0[0][0] : (m == 1) ? &gb->B1[0][0] : &gb->B2[0][0];
            if (!km_gptq_solve_spd(nr, SubA, SubRhs, 8, dst_B)) {
                memset(dst_B, 0, (size_t)nr * 8u * sizeof(float));
            }
            float smax = 1e-6f;
            for (int i = 0; i < 8; i++) {
                for (int j = 0; j < 8; j++) {
                    double sc = Gd[c0 + i][c0 + j];
                    for (int r = 0; r < nr; r++)
                        sc -= Gd[c0 + i][r0 + r] * (double)dst_B[r * 8 + j];
                    if (i == j && sc < 1e-6) sc = 1e-6;
                    gb->S[m][i][j] = (float)sc;
                    if (i == j && (float)sc > smax) smax = (float)sc;
                }
            }
            gb->s_inv_max[m] = 1.0f / smax;
        }
        {
            float smax = 1e-6f;
            for (int i = 0; i < 8; i++) {
                for (int j = 0; j < 8; j++) {
                    float sc = (float)Gd[24 + i][24 + j];
                    gb->S[3][i][j] = sc;
                    if (i == j && sc > smax) smax = sc;
                }
            }
            gb->s_inv_max[3] = 1.0f / smax;
        }
    }
    p->has_aniso = true;
    return true;
}

static inline uint16_t km_e8_lookup_coords2_bounded(const km_e8_lut *lut,
                                                    const int8_t c2[8], int max_idx) {
    uint64_t key = km_e8_pack_coords2(c2);
    uint32_t sl  = km_e8_hash64(key) & KM_E8_HASH_MASK;
    while (lut->hash_used[sl]) {
        if (lut->hash_keys[sl] == key) {
            uint16_t v = lut->hash_vals[sl];
            return ((int)v < max_idx) ? v : UINT16_MAX;
        }
        sl = (sl + 1u) & KM_E8_HASH_MASK;
    }
    return UINT16_MAX;
}

static inline float km_e8_schur_quad8(const float S[8][8], const float r[8]) {
    float tot = 0.0f;
    for (int i = 0; i < 8; i++) {
        float rs = 0.0f;
        for (int j = 0; j < 8; j++) rs += S[i][j] * r[j];
        tot += r[i] * rs;
    }
    return tot;
}

// Anisotropic 8D Gosset E8 quantizer under Schur metric S[8][8]:
//   Minimizes (z - 0.5*c2)^T S (z - 0.5*c2) via Conway-Sloane anchor + projected-gradient
//   Babai proposals + O(1)-delta E8 minimal-root (D8 + half-spinor) Voronoi neighbor descent.
static inline uint16_t km_e8_nearest_schur_vec8(const km_e8_lut *lut, const float z[8],
                                                int max_idx, const float S[8][8],
                                                float inv_smax) {
    uint16_t best_sym = km_e8_nearest_vec8(lut, z, max_idx);
    float r[8];
    for (int k = 0; k < 8; k++)
        r[k] = z[k] - 0.5f * (float)lut->coords2[best_sym][k];
    float best_q = km_e8_schur_quad8(S, r);
    if (best_q <= 1e-16f) return best_sym;

    float g[8];
    for (int i = 0; i < 8; i++) {
        float s = 0.0f;
        for (int j = 0; j < 8; j++) s += S[i][j] * r[j];
        g[i] = s;
    }
    static const float pg_alphas[2] = { 0.65f, 1.15f };
    for (int ai = 0; ai < 2; ai++) {
        float a = pg_alphas[ai];
        float z_pg[8];
        for (int k = 0; k < 8; k++)
            z_pg[k] = 0.5f * (float)lut->coords2[best_sym][k] + (1.0f - a) * r[k] + (a * inv_smax) * g[k];
        uint16_t csym = km_e8_nearest_vec8(lut, z_pg, max_idx);
        if (csym != best_sym) {
            float cr[8];
            for (int k = 0; k < 8; k++)
                cr[k] = z[k] - 0.5f * (float)lut->coords2[csym][k];
            float cq = km_e8_schur_quad8(S, cr);
            if (cq < best_q) {
                best_q   = cq;
                best_sym = csym;
                memcpy(r, cr, sizeof(r));
            }
        }
    }

    // 2-pass O(1)-delta E8 minimal-root Voronoi neighbor descent
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < 8; i++) {
            float s = 0.0f;
            for (int j = 0; j < 8; j++) s += S[i][j] * r[j];
            g[i] = s;
        }
        int i0 = 0, i_min = 0;
        float amx = fabsf(g[0]), amn = amx;
        for (int k = 1; k < 8; k++) {
            float ak = fabsf(g[k]);
            if (ak > amx) { amx = ak; i0 = k; }
            if (ak < amn) { amn = ak; i_min = k; }
        }
        if (amx <= 1e-12f) break;

        uint16_t step_sym = best_sym;
        float    best_dq  = -1e-14f;
        const int8_t *bc  = lut->coords2[best_sym];
        int8_t s0  = (g[i0] >= 0.0f) ? (int8_t)2 : (int8_t)-2;
        float  fs0 = (float)s0;
        float  s_i0_i0 = S[i0][i0];

        // 14 D8 roots touching dominant gradient coordinate i0, plus +/-4*e_{i0}:
        // Exact delta_q = -(d^T g) + 0.25 * (d^T S d) computed in O(1) before hash lookup!
        for (int j = 0; j < 8; j++) {
            for (int sg = -1; sg <= 1; sg += 2) {
                if (j == i0 && sg < 0) continue;
                float dq;
                if (j == i0) {
                    float d0f = 2.0f * fs0;
                    dq = -d0f * g[i0] + 0.25f * d0f * d0f * s_i0_i0;
                } else {
                    float djf = 2.0f * (float)sg;
                    dq = -(fs0 * g[i0] + djf * g[j]) +
                         0.25f * (fs0 * fs0 * s_i0_i0 + djf * djf * S[j][j] + 2.0f * fs0 * djf * S[i0][j]);
                }
                if (dq >= best_dq) continue;
                int8_t cand[8];
                memcpy(cand, bc, 8);
                if (j == i0) {
                    cand[i0] = (int8_t)(cand[i0] + 2 * s0);
                } else {
                    cand[i0] = (int8_t)(cand[i0] + s0);
                    cand[j]  = (int8_t)(cand[j] + 2 * sg);
                }
                uint16_t csym = km_e8_lookup_coords2_bounded(lut, cand, max_idx);
                if (csym != UINT16_MAX) {
                    best_dq  = dq;
                    step_sym = csym;
                }
            }
        }
        // Greedy sign-aligned half-spinor root (+/-1)^8 (sum divisible by 4)
        {
            int8_t hs[8];
            int hsum = 0;
            for (int k = 0; k < 8; k++) {
                hs[k] = (g[k] >= 0.0f) ? (int8_t)1 : (int8_t)-1;
                hsum += hs[k];
            }
            if ((hsum & 3) != 0) hs[i_min] = (int8_t)(-hs[i_min]);
            float dg = 0.0f, dsd = 0.0f;
            for (int i = 0; i < 8; i++) {
                float hi = (float)hs[i];
                dg += hi * g[i];
                float rs = 0.0f;
                for (int j = 0; j < 8; j++) rs += S[i][j] * (float)hs[j];
                dsd += hi * rs;
            }
            float dq = -dg + 0.25f * dsd;
            if (dq < best_dq) {
                int8_t cand[8];
                for (int k = 0; k < 8; k++) cand[k] = (int8_t)(bc[k] + hs[k]);
                uint16_t csym = km_e8_lookup_coords2_bounded(lut, cand, max_idx);
                if (csym != UINT16_MAX) {
                    best_dq  = dq;
                    step_sym = csym;
                }
            }
        }
        if (step_sym == best_sym) break;
        best_sym = step_sym;
        best_q  += best_dq;
        for (int k = 0; k < 8; k++)
            r[k] = z[k] - 0.5f * (float)lut->coords2[best_sym][k];
    }
    return best_sym;
}

static inline float km_dual_e8_quad_err32(const km_dual_e8_blk_gptq *gb, const float e[32]) {
    if (!gb) {
        float s = 0.0f;
        for (int i = 0; i < 32; i++) s += e[i] * e[i];
        return s;
    }
    float tot = 0.0f;
    for (int i = 0; i < 32; i++) {
        float row_s = 0.0f;
        const float *gr = gb->G[i];
        for (int j = 0; j < 32; j++) row_s += gr[j] * e[j];
        tot += e[i] * row_s;
    }
    return tot;
}

static inline void km_dual_e8_encode_blk32_gptq(const km_e8_lut *lut, const float wb[32],
                                                const km_dual_e8_blk_gptq *gb_in,
                                                bool single_stage,
                                                uint8_t s2_out8[8], uint8_t *u4_out, uint8_t s1_out4[4]) {
    static const float mults[9] = {
        0.52f, 0.64f, 0.76f, 0.88f, 1.00f, 1.13f, 1.28f, 1.46f, 1.68f
    };
    const km_dual_e8_blk_gptq *gb = (gb_in && gb_in->is_aniso) ? gb_in : NULL;
    if (!gb && !single_stage) {
        km_dual_e8_encode_blk32(lut, wb, s2_out8, u4_out, s1_out4);
        return;
    }

    float amax = 0.0f;
    for (int j = 0; j < 32; j++) {
        float av = fabsf(wb[j]);
        if (av > amax) amax = av;
    }
    if (amax == 0.0f) {
        memset(s2_out8, 0, 8u);
        *u4_out = 0u;
        memset(s1_out4, 0, 4u);
        return;
    }

    float d0 = amax / 1.75f;
    float best_err = 1e30f;
    f16_t best_h = 0u;
    uint16_t best_s2[4] = {0u, 0u, 0u, 0u};

    // Fast coarse Stage-1 scale scan using O(1) Conway-Sloane + exact Schur-complement sum_m delta_m^T S_m delta_m
    int top_c[2] = { -1, -1 };
    float top_ce[2] = { 1e30f, 1e30f };
    for (int c = 0; c < 9; c++) {
        f16_t hc = f32_to_f16(d0 * mults[c]);
        float dc = f16_to_f32(hc);
        if (dc <= 0.0f) continue;
        float inv_dc = 1.0f / dc;
        float hdt0 = 0.5f * dc;
        float w_work[32];
        memcpy(w_work, wb, sizeof(w_work));
        uint16_t csyms[4];
        float cerr = 0.0f;
        for (int m = 0; m < 4; m++) {
            float z[8];
            for (int k = 0; k < 8; k++) z[k] = w_work[m * 8 + k] * inv_dc;
            uint16_t sym = km_e8_nearest_vec8(lut, z, KM_E8_S2_COUNT);
            csyms[m] = sym;
            const int8_t *c2 = lut->coords2[sym];
            float delta[8];
            for (int k = 0; k < 8; k++) delta[k] = w_work[m * 8 + k] - (float)c2[k] * hdt0;
            if (gb) {
                cerr += km_e8_schur_quad8(gb->S[m], delta);
                if (m < 3) {
                    int r0 = (m + 1) * 8, nr = 32 - r0;
                    const float *Bm = (m == 0) ? &gb->B0[0][0] : (m == 1) ? &gb->B1[0][0] : &gb->B2[0][0];
                    for (int i = 0; i < nr; i++) {
                        float fb = 0.0f;
                        const float *br = Bm + i * 8;
                        for (int k = 0; k < 8; k++) fb += br[k] * delta[k];
                        w_work[r0 + i] += fb;
                    }
                }
            } else {
                for (int k = 0; k < 8; k++) cerr += delta[k] * delta[k];
            }
        }
        if (cerr < best_err) {
            best_err = cerr;
            best_h   = hc;
            memcpy(best_s2, csyms, sizeof(best_s2));
        }
        if (cerr < top_ce[0]) {
            top_ce[1] = top_ce[0]; top_c[1] = top_c[0];
            top_ce[0] = cerr;      top_c[0] = c;
        } else if (cerr < top_ce[1]) {
            top_ce[1] = cerr;      top_c[1] = c;
        }
    }

    // Anisotropic Voronoi polish + closed-form WLS scale refinement ONLY on top-2 coarse winners!
    for (int wi = 0; wi < 2; wi++) {
        int c = top_c[wi];
        if (c < 0) continue;
        f16_t hc = f32_to_f16(d0 * mults[c]);
        float dc = f16_to_f32(hc);
        if (dc <= 0.0f) continue;
        float inv_dc = 1.0f / dc;
        float hdt0 = 0.5f * dc;
        float w_work[32];
        memcpy(w_work, wb, sizeof(w_work));
        uint16_t csyms[4];
        float cerr = 0.0f;
        for (int m = 0; m < 4; m++) {
            float z[8];
            for (int k = 0; k < 8; k++) z[k] = w_work[m * 8 + k] * inv_dc;
            uint16_t sym = gb
                         ? km_e8_nearest_schur_vec8(lut, z, KM_E8_S2_COUNT, gb->S[m], gb->s_inv_max[m])
                         : km_e8_nearest_vec8(lut, z, KM_E8_S2_COUNT);
            csyms[m] = sym;
            const int8_t *c2 = lut->coords2[sym];
            float delta[8];
            for (int k = 0; k < 8; k++) delta[k] = w_work[m * 8 + k] - (float)c2[k] * hdt0;
            if (gb) {
                cerr += km_e8_schur_quad8(gb->S[m], delta);
                if (m < 3) {
                    int r0 = (m + 1) * 8, nr = 32 - r0;
                    const float *Bm = (m == 0) ? &gb->B0[0][0] : (m == 1) ? &gb->B1[0][0] : &gb->B2[0][0];
                    for (int i = 0; i < nr; i++) {
                        float fb = 0.0f;
                        const float *br = Bm + i * 8;
                        for (int k = 0; k < 8; k++) fb += br[k] * delta[k];
                        w_work[r0 + i] += fb;
                    }
                }
            } else {
                for (int k = 0; k < 8; k++) cerr += delta[k] * delta[k];
            }
        }
        if (cerr < best_err) {
            best_err = cerr;
            best_h   = hc;
            memcpy(best_s2, csyms, sizeof(best_s2));
        }

        float p_vec[32];
        for (int m = 0; m < 4; m++) {
            const int8_t *c2 = lut->coords2[csyms[m]];
            for (int k = 0; k < 8; k++) p_vec[m * 8 + k] = 0.5f * (float)c2[k];
        }
        float num = 0.0f, den = 0.0f;
        if (gb) {
            for (int i = 0; i < 32; i++) {
                float gp = 0.0f;
                const float *gr = gb->G[i];
                for (int j = 0; j < 32; j++) gp += gr[j] * p_vec[j];
                num += wb[i] * gp;
                den += p_vec[i] * gp;
            }
        } else {
            for (int i = 0; i < 32; i++) {
                num += wb[i] * p_vec[i];
                den += p_vec[i] * p_vec[i];
            }
        }
        if (den > 1e-20f && num > 0.0f) {
            f16_t hwls = f32_to_f16(num / den);
            float hdt  = 0.5f * f16_to_f32(hwls);
            if (hwls != hc && hdt > 0.0f) {
                uint16_t eval_syms[4];
                float werr = 0.0f;
                if (gb) {
                    float inv_t = 0.5f / hdt;
                    memcpy(w_work, wb, sizeof(w_work));
                    for (int m = 0; m < 4; m++) {
                        float z[8];
                        for (int k = 0; k < 8; k++) z[k] = w_work[m * 8 + k] * inv_t;
                        eval_syms[m] = km_e8_nearest_schur_vec8(lut, z, KM_E8_S2_COUNT, gb->S[m], gb->s_inv_max[m]);
                        const int8_t *c2 = lut->coords2[eval_syms[m]];
                        float delta[8];
                        for (int k = 0; k < 8; k++) delta[k] = w_work[m * 8 + k] - (float)c2[k] * hdt;
                        werr += km_e8_schur_quad8(gb->S[m], delta);
                        if (m < 3) {
                            int r0 = (m + 1) * 8, nr = 32 - r0;
                            const float *Bm = (m == 0) ? &gb->B0[0][0] : (m == 1) ? &gb->B1[0][0] : &gb->B2[0][0];
                            for (int i = 0; i < nr; i++) {
                                float fb = 0.0f;
                                const float *br = Bm + i * 8;
                                for (int k = 0; k < 8; k++) fb += br[k] * delta[k];
                                w_work[r0 + i] += fb;
                            }
                        }
                    }
                } else {
                    memcpy(eval_syms, csyms, sizeof(eval_syms));
                    for (int m = 0; m < 4; m++) {
                        const int8_t *c2 = lut->coords2[eval_syms[m]];
                        for (int k = 0; k < 8; k++) {
                            float df = wb[m * 8 + k] - (float)c2[k] * hdt;
                            werr += df * df;
                        }
                    }
                }
                if (werr < best_err) {
                    best_err = werr;
                    best_h   = hwls;
                    memcpy(best_s2, eval_syms, sizeof(best_s2));
                }
            }
        }
    }

    s2_out8[0] = (uint8_t)(best_h & 0xFFu);
    s2_out8[1] = (uint8_t)(best_h >> 8);
    s2_out8[2] = (uint8_t)(best_s2[0] & 0xFFu);
    s2_out8[3] = (uint8_t)(((best_s2[0] >> 8) & 0x0Fu) | ((best_s2[1] & 0x0Fu) << 4));
    s2_out8[4] = (uint8_t)((best_s2[1] >> 4) & 0xFFu);
    s2_out8[5] = (uint8_t)(best_s2[2] & 0xFFu);
    s2_out8[6] = (uint8_t)(((best_s2[2] >> 8) & 0x0Fu) | ((best_s2[3] & 0x0Fu) << 4));
    s2_out8[7] = (uint8_t)((best_s2[3] >> 4) & 0xFFu);

    if (single_stage) {
        *u4_out = 0u;
        memset(s1_out4, 0, 4u);
        return;
    }

    float s1_f = f16_to_f32(best_h);
    float hs1  = 0.5f * s1_f;
    float res[32];
    for (int m = 0; m < 4; m++) {
        const int8_t *c2 = lut->coords2[best_s2[m]];
        for (int k = 0; k < 8; k++)
            res[m * 8 + k] = wb[m * 8 + k] - (float)c2[k] * hs1;
    }
    float best_rerr = km_dual_e8_quad_err32(gb, res);
    uint8_t best_u = 0u;
    uint8_t best_s1[4] = {0u, 0u, 0u, 0u};
    if (s1_f > 0.0f && best_rerr > 0.0f) {
        uint8_t top_u[2] = { 0u, 0u };
        float   top_ue[2] = { 1e30f, 1e30f };
        for (uint8_t u = 1u; u <= 15u; u++) {
            float sc2 = f16_to_f32(f32_to_f16(s1_f * ((float)u / 24.0f)));
            if (sc2 <= 0.0f) continue;
            float inv2 = 1.0f / sc2;
            float hsc2 = 0.5f * sc2;
            float r_work[32];
            memcpy(r_work, res, sizeof(r_work));
            uint8_t cand_s1[4];
            float uerr = 0.0f;
            for (int m = 0; m < 4; m++) {
                float z[8];
                for (int k = 0; k < 8; k++) z[k] = r_work[m * 8 + k] * inv2;
                uint16_t sym = km_e8_nearest_vec8(lut, z, KM_E8_S1_COUNT);
                cand_s1[m] = (uint8_t)sym;
                const int8_t *c2 = lut->coords2[sym];
                float delta[8];
                for (int k = 0; k < 8; k++) delta[k] = r_work[m * 8 + k] - (float)c2[k] * hsc2;
                if (gb) {
                    uerr += km_e8_schur_quad8(gb->S[m], delta);
                    if (m < 3) {
                        int r0 = (m + 1) * 8, nr = 32 - r0;
                        const float *Bm = (m == 0) ? &gb->B0[0][0] : (m == 1) ? &gb->B1[0][0] : &gb->B2[0][0];
                        for (int i = 0; i < nr; i++) {
                            float fb = 0.0f;
                            const float *br = Bm + i * 8;
                            for (int k = 0; k < 8; k++) fb += br[k] * delta[k];
                            r_work[r0 + i] += fb;
                        }
                    }
                } else {
                    for (int k = 0; k < 8; k++) uerr += delta[k] * delta[k];
                }
            }
            if (uerr < best_rerr) {
                best_rerr = uerr;
                best_u    = u;
                memcpy(best_s1, cand_s1, 4u);
            }
            if (uerr < top_ue[0]) {
                top_ue[1] = top_ue[0]; top_u[1] = top_u[0];
                top_ue[0] = uerr;      top_u[0] = u;
            } else if (uerr < top_ue[1]) {
                top_ue[1] = uerr;      top_u[1] = u;
            }
        }
        if (gb) {
            for (int wi = 0; wi < 2; wi++) {
                uint8_t u = top_u[wi];
                if (u == 0u) continue;
                float sc2 = f16_to_f32(f32_to_f16(s1_f * ((float)u / 24.0f)));
                if (sc2 <= 0.0f) continue;
                float inv2 = 1.0f / sc2;
                float hsc2 = 0.5f * sc2;
                float r_work[32];
                memcpy(r_work, res, sizeof(r_work));
                uint8_t cand_s1[4];
                float uerr = 0.0f;
                for (int m = 0; m < 4; m++) {
                    float z[8];
                    for (int k = 0; k < 8; k++) z[k] = r_work[m * 8 + k] * inv2;
                    uint16_t sym = km_e8_nearest_schur_vec8(lut, z, KM_E8_S1_COUNT, gb->S[m], gb->s_inv_max[m]);
                    cand_s1[m] = (uint8_t)sym;
                    const int8_t *c2 = lut->coords2[sym];
                    float delta[8];
                    for (int k = 0; k < 8; k++) delta[k] = r_work[m * 8 + k] - (float)c2[k] * hsc2;
                    uerr += km_e8_schur_quad8(gb->S[m], delta);
                    if (m < 3) {
                        int r0 = (m + 1) * 8, nr = 32 - r0;
                        const float *Bm = (m == 0) ? &gb->B0[0][0] : (m == 1) ? &gb->B1[0][0] : &gb->B2[0][0];
                        for (int i = 0; i < nr; i++) {
                            float fb = 0.0f;
                            const float *br = Bm + i * 8;
                            for (int k = 0; k < 8; k++) fb += br[k] * delta[k];
                            r_work[r0 + i] += fb;
                        }
                    }
                }
                if (uerr < best_rerr) {
                    best_rerr = uerr;
                    best_u    = u;
                    memcpy(best_s1, cand_s1, 4u);
                }
            }
        }
    }
    *u4_out = best_u;
    memcpy(s1_out4, best_s1, 4u);
}

static inline bool km_dual_e8_encode_row_gptq(const float *src,
                                              const km_dual_e8_gptq_plan *gp,
                                              bool single_stage,
                                              uint8_t *dst, int n_in) {
    if (!src || !dst || n_in < 32 || (n_in & 31) != 0) return false;
    bool use_aniso = (gp && gp->has_aniso && gp->blks && gp->n_in == n_in);
    if (!use_aniso && !single_stage)
        return km_dual_e8_encode_row(src, dst, n_in);

    const km_e8_lut *lut = km_e8_get_lut();
    float rot_stk[4096];
    float *rot = (n_in <= 4096) ? rot_stk : (float *)malloc((size_t)n_in * sizeof(float));
    if (!rot) return false;
    km_dual_e8_hadamard32_row(src, rot, n_in);

    int nb = n_in >> 5;
    int n_pairs = nb >> 1;
    for (int p = 0; p < n_pairs; p++) {
        uint8_t *sb = dst + (size_t)p * 25u;
        uint8_t u0 = 0u, u1 = 0u;
        const km_dual_e8_blk_gptq *g0 = use_aniso ? &gp->blks[2 * p + 0] : NULL;
        const km_dual_e8_blk_gptq *g1 = use_aniso ? &gp->blks[2 * p + 1] : NULL;
        km_dual_e8_encode_blk32_gptq(lut, rot + (size_t)(2 * p + 0) * 32u, g0, single_stage, sb + 0, &u0, sb + 17);
        km_dual_e8_encode_blk32_gptq(lut, rot + (size_t)(2 * p + 1) * 32u, g1, single_stage, sb + 8, &u1, sb + 21);
        sb[16] = (uint8_t)((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));
    }
    if (nb & 1) {
        uint8_t *tb = dst + (size_t)n_pairs * 25u;
        uint8_t u0 = 0u;
        const km_dual_e8_blk_gptq *g0 = use_aniso ? &gp->blks[nb - 1] : NULL;
        km_dual_e8_encode_blk32_gptq(lut, rot + (size_t)(nb - 1) * 32u, g0, single_stage, tb + 0, &u0, tb + 9);
        tb[8] = (uint8_t)(u0 & 0x0Fu);
    }
    if (rot != rot_stk) free(rot);
    return true;
}

// Scalar reference multi-column dot product against pre-rotated activation rows
// `x_rot[0..nc-1][0..n_in-1]`, matching CUDA km_matvec_universal lane reduction order!
static inline void km_dual_e8_dot_prerot_multi_scalar(const uint8_t *w_row,
                                                      const float *const *x_rot,
                                                      int nc, int n_in, float *out) {
    const km_e8_lut *lut = km_e8_get_lut();
    float lane_acc[8][32];
    for (int c = 0; c < nc; c++)
        for (int l = 0; l < 32; l++) lane_acc[c][l] = 0.0f;

    int nb = n_in >> 5;
    int n_pairs = nb >> 1;
    for (int b = 0; b < nb; b++) {
        const uint8_t *s2p;
        const uint8_t *s1p;
        uint8_t u_nib;
        if (b < (n_pairs << 1)) {
            const uint8_t *sb = w_row + (size_t)(b >> 1) * 25u;
            int odd = b & 1;
            s2p   = sb + (size_t)odd * 8u;
            u_nib = odd ? (sb[16] >> 4) : (sb[16] & 0x0Fu);
            s1p   = sb + 17u + (size_t)odd * 4u;
        } else {
            const uint8_t *tb = w_row + (size_t)n_pairs * 25u;
            s2p   = tb;
            u_nib = tb[8] & 0x0Fu;
            s1p   = tb + 9u;
        }
        f16_t h1 = (f16_t)((uint16_t)s2p[0] | ((uint16_t)s2p[1] << 8));
        float s1 = f16_to_f32(h1);
        float hs1 = 0.5f * s1;
        float hs2 = (u_nib > 0u) ? (0.5f * f16_to_f32(f32_to_f16(s1 * ((float)u_nib / 24.0f)))) : 0.0f;

        uint16_t sym2[4];
        sym2[0] = (uint16_t)s2p[2] | (((uint16_t)s2p[3] & 0x0Fu) << 8);
        sym2[1] = ((uint16_t)s2p[3] >> 4) | ((uint16_t)s2p[4] << 4);
        sym2[2] = (uint16_t)s2p[5] | (((uint16_t)s2p[6] & 0x0Fu) << 8);
        sym2[3] = ((uint16_t)s2p[6] >> 4) | ((uint16_t)s2p[7] << 4);

        float w32[32];
        for (int m = 0; m < 4; m++) {
            uint16_t id2 = sym2[m] < KM_E8_S2_COUNT ? sym2[m] : 0u;
            uint8_t  id1 = s1p[m]  < KM_E8_S1_COUNT ? s1p[m]  : 0u;
            const int8_t *c2a = lut->coords2[id2];
            const int8_t *c2b = lut->coords2[id1];
            for (int k = 0; k < 8; k++)
                w32[m * 8 + k] = (float)c2a[k] * hs1 + (float)c2b[k] * hs2;
        }
        int col0 = b << 5;
        for (int c = 0; c < nc; c++) {
            const float *xr = x_rot[c] + col0;
            for (int l = 0; l < 32; l++)
                lane_acc[c][l] += w32[l] * xr[l];
        }
    }

    for (int c = 0; c < nc; c++) {
        float *v = lane_acc[c];
        for (int off = 16; off > 0; off >>= 1)
            for (int l = 0; l < off; l++) v[l] += v[l + off];
        out[c] = v[0];
    }
}

// 0-ULP bit-identical SIMD Dual-E8 dot product (unfused mul+add & exact 32->16->8->4->2->1 tree reduction!)
static inline void km_dual_e8_dot_prerot_multi(const uint8_t *w_row,
                                               const float *const *x_rot,
                                               int nc, int n_in, float *out) {
#if defined(__AVX2__)
    const km_e8_lut *lut = km_e8_get_lut();
    __m256 acc[8][4];
    for (int c = 0; c < nc; c++) {
        acc[c][0] = _mm256_setzero_ps();
        acc[c][1] = _mm256_setzero_ps();
        acc[c][2] = _mm256_setzero_ps();
        acc[c][3] = _mm256_setzero_ps();
    }
    int nb = n_in >> 5;
    int n_pairs = nb >> 1;
    for (int b = 0; b < nb; b++) {
        const uint8_t *s2p;
        const uint8_t *s1p;
        uint8_t u_nib;
        if (b < (n_pairs << 1)) {
            const uint8_t *sb = w_row + (size_t)(b >> 1) * 25u;
            int odd = b & 1;
            s2p   = sb + (size_t)odd * 8u;
            u_nib = odd ? (sb[16] >> 4) : (sb[16] & 0x0Fu);
            s1p   = sb + 17u + (size_t)odd * 4u;
        } else {
            const uint8_t *tb = w_row + (size_t)n_pairs * 25u;
            s2p   = tb;
            u_nib = tb[8] & 0x0Fu;
            s1p   = tb + 9u;
        }
        f16_t h1 = (f16_t)((uint16_t)s2p[0] | ((uint16_t)s2p[1] << 8));
        float s1 = f16_to_f32(h1);
        __m256 v_hs1 = _mm256_set1_ps(0.5f * s1);
        float hs2 = (u_nib > 0u) ? (0.5f * f16_to_f32(f32_to_f16(s1 * ((float)u_nib / 24.0f)))) : 0.0f;
        __m256 v_hs2 = _mm256_set1_ps(hs2);

        uint16_t sym2[4];
        sym2[0] = (uint16_t)s2p[2] | (((uint16_t)s2p[3] & 0x0Fu) << 8);
        sym2[1] = ((uint16_t)s2p[3] >> 4) | ((uint16_t)s2p[4] << 4);
        sym2[2] = (uint16_t)s2p[5] | (((uint16_t)s2p[6] & 0x0Fu) << 8);
        sym2[3] = ((uint16_t)s2p[6] >> 4) | ((uint16_t)s2p[7] << 4);

        __m256 vw[4];
        for (int m = 0; m < 4; m++) {
            uint16_t id2 = sym2[m] < KM_E8_S2_COUNT ? sym2[m] : 0u;
            uint8_t  id1 = s1p[m]  < KM_E8_S1_COUNT ? s1p[m]  : 0u;
            __m256 va = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)lut->coords2[id2])));
            __m256 vb = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)lut->coords2[id1])));
            vw[m] = _mm256_add_ps(_mm256_mul_ps(va, v_hs1), _mm256_mul_ps(vb, v_hs2));
        }
        int col0 = b << 5;
        for (int c = 0; c < nc; c++) {
            const float *xr = x_rot[c] + col0;
            acc[c][0] = _mm256_add_ps(acc[c][0], _mm256_mul_ps(vw[0], _mm256_loadu_ps(xr + 0)));
            acc[c][1] = _mm256_add_ps(acc[c][1], _mm256_mul_ps(vw[1], _mm256_loadu_ps(xr + 8)));
            acc[c][2] = _mm256_add_ps(acc[c][2], _mm256_mul_ps(vw[2], _mm256_loadu_ps(xr + 16)));
            acc[c][3] = _mm256_add_ps(acc[c][3], _mm256_mul_ps(vw[3], _mm256_loadu_ps(xr + 24)));
        }
    }
    for (int c = 0; c < nc; c++) {
        __m256 s16_0 = _mm256_add_ps(acc[c][0], acc[c][2]);
        __m256 s16_1 = _mm256_add_ps(acc[c][1], acc[c][3]);
        __m256 s8    = _mm256_add_ps(s16_0, s16_1);
        __m128 s4    = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
        __m128 s2    = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        __m128 s1    = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        out[c] = _mm_cvtss_f32(s1);
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    const km_e8_lut *lut = km_e8_get_lut();
    float32x4_t acc[8][8];
    for (int c = 0; c < nc; c++)
        for (int g = 0; g < 8; g++) acc[c][g] = vdupq_n_f32(0.0f);

    int nb = n_in >> 5;
    int n_pairs = nb >> 1;
    for (int b = 0; b < nb; b++) {
        const uint8_t *s2p;
        const uint8_t *s1p;
        uint8_t u_nib;
        if (b < (n_pairs << 1)) {
            const uint8_t *sb = w_row + (size_t)(b >> 1) * 25u;
            int odd = b & 1;
            s2p   = sb + (size_t)odd * 8u;
            u_nib = odd ? (sb[16] >> 4) : (sb[16] & 0x0Fu);
            s1p   = sb + 17u + (size_t)odd * 4u;
        } else {
            const uint8_t *tb = w_row + (size_t)n_pairs * 25u;
            s2p   = tb;
            u_nib = tb[8] & 0x0Fu;
            s1p   = tb + 9u;
        }
        f16_t h1 = (f16_t)((uint16_t)s2p[0] | ((uint16_t)s2p[1] << 8));
        float s1 = f16_to_f32(h1);
        float32x4_t v_hs1 = vdupq_n_f32(0.5f * s1);
        float hs2 = (u_nib > 0u) ? (0.5f * f16_to_f32(f32_to_f16(s1 * ((float)u_nib / 24.0f)))) : 0.0f;
        float32x4_t v_hs2 = vdupq_n_f32(hs2);

        uint16_t sym2[4];
        sym2[0] = (uint16_t)s2p[2] | (((uint16_t)s2p[3] & 0x0Fu) << 8);
        sym2[1] = ((uint16_t)s2p[3] >> 4) | ((uint16_t)s2p[4] << 4);
        sym2[2] = (uint16_t)s2p[5] | (((uint16_t)s2p[6] & 0x0Fu) << 8);
        sym2[3] = ((uint16_t)s2p[6] >> 4) | ((uint16_t)s2p[7] << 4);

        float32x4_t vw[8];
        for (int m = 0; m < 4; m++) {
            uint16_t id2 = sym2[m] < KM_E8_S2_COUNT ? sym2[m] : 0u;
            uint8_t  id1 = s1p[m]  < KM_E8_S1_COUNT ? s1p[m]  : 0u;
            int16x8_t a16 = vmovl_s8(vld1_s8(lut->coords2[id2]));
            int16x8_t b16 = vmovl_s8(vld1_s8(lut->coords2[id1]));
            float32x4_t alo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(a16)));
            float32x4_t ahi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(a16)));
            float32x4_t blo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b16)));
            float32x4_t bhi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(b16)));
            vw[2 * m + 0] = vaddq_f32(vmulq_f32(alo, v_hs1), vmulq_f32(blo, v_hs2));
            vw[2 * m + 1] = vaddq_f32(vmulq_f32(ahi, v_hs1), vmulq_f32(bhi, v_hs2));
        }
        int col0 = b << 5;
        for (int c = 0; c < nc; c++) {
            const float *xr = x_rot[c] + col0;
            for (int g = 0; g < 8; g++)
                acc[c][g] = vaddq_f32(acc[c][g], vmulq_f32(vw[g], vld1q_f32(xr + g * 4)));
        }
    }
    for (int c = 0; c < nc; c++) {
        float32x4_t s16_0 = vaddq_f32(acc[c][0], acc[c][4]);
        float32x4_t s16_1 = vaddq_f32(acc[c][1], acc[c][5]);
        float32x4_t s16_2 = vaddq_f32(acc[c][2], acc[c][6]);
        float32x4_t s16_3 = vaddq_f32(acc[c][3], acc[c][7]);
        float32x4_t s8_0  = vaddq_f32(s16_0, s16_2);
        float32x4_t s8_1  = vaddq_f32(s16_1, s16_3);
        float32x4_t s4    = vaddq_f32(s8_0, s8_1);
        float32x2_t s2    = vadd_f32(vget_low_f32(s4), vget_high_f32(s4));
        out[c] = vget_lane_f32(s2, 0) + vget_lane_f32(s2, 1);
    }
#else
    km_dual_e8_dot_prerot_multi_scalar(w_row, x_rot, nc, n_in, out);
#endif
}

// Fused Dual-Row (Gate w1 + Up w3) 0-ULP SIMD dot product sharing activation loads across both projections!
static inline void km_dual_e8_dot2_prerot_multi(const uint8_t *w1_row, const uint8_t *w3_row,
                                                const float *const *x_rot,
                                                int nc, int n_in,
                                                float *out1, float *out3) {
#if defined(__AVX2__)
    const km_e8_lut *lut = km_e8_get_lut();
    __m256 acc1[8][4], acc3[8][4];
    for (int c = 0; c < nc; c++) {
        for (int m = 0; m < 4; m++) {
            acc1[c][m] = _mm256_setzero_ps();
            acc3[c][m] = _mm256_setzero_ps();
        }
    }
    int nb = n_in >> 5;
    int n_pairs = nb >> 1;
    for (int b = 0; b < nb; b++) {
        const uint8_t *s2p1, *s1p1, *s2p3, *s1p3;
        uint8_t u1, u3;
        if (b < (n_pairs << 1)) {
            size_t poff = (size_t)(b >> 1) * 25u;
            int odd = b & 1;
            const uint8_t *sb1 = w1_row + poff, *sb3 = w3_row + poff;
            s2p1 = sb1 + (size_t)odd * 8u;
            u1   = odd ? (sb1[16] >> 4) : (sb1[16] & 0x0Fu);
            s1p1 = sb1 + 17u + (size_t)odd * 4u;
            s2p3 = sb3 + (size_t)odd * 8u;
            u3   = odd ? (sb3[16] >> 4) : (sb3[16] & 0x0Fu);
            s1p3 = sb3 + 17u + (size_t)odd * 4u;
        } else {
            size_t toff = (size_t)n_pairs * 25u;
            const uint8_t *tb1 = w1_row + toff, *tb3 = w3_row + toff;
            s2p1 = tb1; u1 = tb1[8] & 0x0Fu; s1p1 = tb1 + 9u;
            s2p3 = tb3; u3 = tb3[8] & 0x0Fu; s1p3 = tb3 + 9u;
        }
        float s1_1 = f16_to_f32((f16_t)((uint16_t)s2p1[0] | ((uint16_t)s2p1[1] << 8)));
        float s1_3 = f16_to_f32((f16_t)((uint16_t)s2p3[0] | ((uint16_t)s2p3[1] << 8)));
        __m256 v_hs1_1 = _mm256_set1_ps(0.5f * s1_1);
        __m256 v_hs2_1 = _mm256_set1_ps((u1 > 0u) ? (0.5f * f16_to_f32(f32_to_f16(s1_1 * ((float)u1 / 24.0f)))) : 0.0f);
        __m256 v_hs1_3 = _mm256_set1_ps(0.5f * s1_3);
        __m256 v_hs2_3 = _mm256_set1_ps((u3 > 0u) ? (0.5f * f16_to_f32(f32_to_f16(s1_3 * ((float)u3 / 24.0f)))) : 0.0f);

        uint16_t sym2_1[4] = {
            (uint16_t)s2p1[2] | (((uint16_t)s2p1[3] & 0x0Fu) << 8),
            ((uint16_t)s2p1[3] >> 4) | ((uint16_t)s2p1[4] << 4),
            (uint16_t)s2p1[5] | (((uint16_t)s2p1[6] & 0x0Fu) << 8),
            ((uint16_t)s2p1[6] >> 4) | ((uint16_t)s2p1[7] << 4)
        };
        uint16_t sym2_3[4] = {
            (uint16_t)s2p3[2] | (((uint16_t)s2p3[3] & 0x0Fu) << 8),
            ((uint16_t)s2p3[3] >> 4) | ((uint16_t)s2p3[4] << 4),
            (uint16_t)s2p3[5] | (((uint16_t)s2p3[6] & 0x0Fu) << 8),
            ((uint16_t)s2p3[6] >> 4) | ((uint16_t)s2p3[7] << 4)
        };

        __m256 vw1[4], vw3[4];
        for (int m = 0; m < 4; m++) {
            uint16_t id2_1 = sym2_1[m] < KM_E8_S2_COUNT ? sym2_1[m] : 0u;
            uint8_t  id1_1 = s1p1[m]   < KM_E8_S1_COUNT ? s1p1[m]   : 0u;
            __m256 va1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)lut->coords2[id2_1])));
            __m256 vb1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)lut->coords2[id1_1])));
            vw1[m] = _mm256_add_ps(_mm256_mul_ps(va1, v_hs1_1), _mm256_mul_ps(vb1, v_hs2_1));

            uint16_t id2_3 = sym2_3[m] < KM_E8_S2_COUNT ? sym2_3[m] : 0u;
            uint8_t  id1_3 = s1p3[m]   < KM_E8_S1_COUNT ? s1p3[m]   : 0u;
            __m256 va3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)lut->coords2[id2_3])));
            __m256 vb3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)lut->coords2[id1_3])));
            vw3[m] = _mm256_add_ps(_mm256_mul_ps(va3, v_hs1_3), _mm256_mul_ps(vb3, v_hs2_3));
        }
        int col0 = b << 5;
        for (int c = 0; c < nc; c++) {
            const float *xr = x_rot[c] + col0;
            __m256 x0 = _mm256_loadu_ps(xr + 0);
            __m256 x1 = _mm256_loadu_ps(xr + 8);
            __m256 x2 = _mm256_loadu_ps(xr + 16);
            __m256 x3 = _mm256_loadu_ps(xr + 24);
            acc1[c][0] = _mm256_add_ps(acc1[c][0], _mm256_mul_ps(vw1[0], x0));
            acc1[c][1] = _mm256_add_ps(acc1[c][1], _mm256_mul_ps(vw1[1], x1));
            acc1[c][2] = _mm256_add_ps(acc1[c][2], _mm256_mul_ps(vw1[2], x2));
            acc1[c][3] = _mm256_add_ps(acc1[c][3], _mm256_mul_ps(vw1[3], x3));
            acc3[c][0] = _mm256_add_ps(acc3[c][0], _mm256_mul_ps(vw3[0], x0));
            acc3[c][1] = _mm256_add_ps(acc3[c][1], _mm256_mul_ps(vw3[1], x1));
            acc3[c][2] = _mm256_add_ps(acc3[c][2], _mm256_mul_ps(vw3[2], x2));
            acc3[c][3] = _mm256_add_ps(acc3[c][3], _mm256_mul_ps(vw3[3], x3));
        }
    }
    for (int c = 0; c < nc; c++) {
        __m256 s8_1 = _mm256_add_ps(_mm256_add_ps(acc1[c][0], acc1[c][2]), _mm256_add_ps(acc1[c][1], acc1[c][3]));
        __m128 s4_1 = _mm_add_ps(_mm256_castps256_ps128(s8_1), _mm256_extractf128_ps(s8_1, 1));
        __m128 s2_1 = _mm_add_ps(s4_1, _mm_movehl_ps(s4_1, s4_1));
        out1[c] = _mm_cvtss_f32(_mm_add_ss(s2_1, _mm_shuffle_ps(s2_1, s2_1, 1)));

        __m256 s8_3 = _mm256_add_ps(_mm256_add_ps(acc3[c][0], acc3[c][2]), _mm256_add_ps(acc3[c][1], acc3[c][3]));
        __m128 s4_3 = _mm_add_ps(_mm256_castps256_ps128(s8_3), _mm256_extractf128_ps(s8_3, 1));
        __m128 s2_3 = _mm_add_ps(s4_3, _mm_movehl_ps(s4_3, s4_3));
        out3[c] = _mm_cvtss_f32(_mm_add_ss(s2_3, _mm_shuffle_ps(s2_3, s2_3, 1)));
    }
#else
    km_dual_e8_dot_prerot_multi(w1_row, x_rot, nc, n_in, out1);
    km_dual_e8_dot_prerot_multi(w3_row, x_rot, nc, n_in, out3);
#endif
}

// Allocation-free block-32 stack-rotated Dual-E8 dot product (0-ULP identical to
// km_dual_e8_hadamard32_row + km_dual_e8_dot_prerot_multi; never allocates heap memory).
static inline void km_dual_e8_dot_unrot_multi(const uint8_t *w_row,
                                              const float *const *x_unrot,
                                              int nc, int n_in, float *out) {
    const km_e8_lut *lut = km_e8_get_lut();
    const float inv_sqrt32 = 0.17677669529663689f;
    float lane_acc[8][32];
    for (int c = 0; c < nc; c++)
        for (int l = 0; l < 32; l++) lane_acc[c][l] = 0.0f;

    int nb = n_in >> 5;
    int n_pairs = nb >> 1;
    for (int b = 0; b < nb; b++) {
        const uint8_t *s2p;
        const uint8_t *s1p;
        uint8_t u_nib;
        if (b < (n_pairs << 1)) {
            const uint8_t *sb = w_row + (size_t)(b >> 1) * 25u;
            int odd = b & 1;
            s2p   = sb + (size_t)odd * 8u;
            u_nib = odd ? (sb[16] >> 4) : (sb[16] & 0x0Fu);
            s1p   = sb + 17u + (size_t)odd * 4u;
        } else {
            const uint8_t *tb = w_row + (size_t)n_pairs * 25u;
            s2p   = tb;
            u_nib = tb[8] & 0x0Fu;
            s1p   = tb + 9u;
        }
        f16_t h1 = (f16_t)((uint16_t)s2p[0] | ((uint16_t)s2p[1] << 8));
        float s1 = f16_to_f32(h1);
        float hs1 = 0.5f * s1;
        float hs2 = (u_nib > 0u) ? (0.5f * f16_to_f32(f32_to_f16(s1 * ((float)u_nib / 24.0f)))) : 0.0f;

        uint16_t sym2[4];
        sym2[0] = (uint16_t)s2p[2] | (((uint16_t)s2p[3] & 0x0Fu) << 8);
        sym2[1] = ((uint16_t)s2p[3] >> 4) | ((uint16_t)s2p[4] << 4);
        sym2[2] = (uint16_t)s2p[5] | (((uint16_t)s2p[6] & 0x0Fu) << 8);
        sym2[3] = ((uint16_t)s2p[6] >> 4) | ((uint16_t)s2p[7] << 4);

        float w32[32];
        for (int m = 0; m < 4; m++) {
            uint16_t id2 = sym2[m] < KM_E8_S2_COUNT ? sym2[m] : 0u;
            uint8_t  id1 = s1p[m]  < KM_E8_S1_COUNT ? s1p[m]  : 0u;
            const int8_t *c2a = lut->coords2[id2];
            const int8_t *c2b = lut->coords2[id1];
            for (int k = 0; k < 8; k++)
                w32[m * 8 + k] = (float)c2a[k] * hs1 + (float)c2b[k] * hs2;
        }
        uint32_t sbits = km_dual_e8_block_signs32(b);
        int col0 = b << 5;
        for (int c = 0; c < nc; c++) {
            const float *sv = x_unrot[c] + col0;
            float xr[32];
            for (int j = 0; j < 32; j++)
                xr[j] = sv[j] * (((sbits >> j) & 1u) ? -1.0f : 1.0f);
            for (int stride = 1; stride < 32; stride <<= 1) {
                for (int base = 0; base < 32; base += (stride << 1)) {
                    for (int j = 0; j < stride; j++) {
                        float a = xr[base + j];
                        float d = xr[base + j + stride];
                        xr[base + j]          = a + d;
                        xr[base + j + stride] = a - d;
                    }
                }
            }
            for (int l = 0; l < 32; l++)
                lane_acc[c][l] += w32[l] * (xr[l] * inv_sqrt32);
        }
    }

    for (int c = 0; c < nc; c++) {
        float *v = lane_acc[c];
        for (int off = 16; off > 0; off >>= 1)
            for (int l = 0; l < off; l++) v[l] += v[l + off];
        out[c] = v[0];
    }
}

static inline void km_dual_e8_copy_plane0_raw(uint8_t *dst, const uint8_t *src, size_t raw_bytes) {
    size_t n_blk = raw_bytes / 25u;
    for (size_t b = 0; b < n_blk; b++) {
        memcpy(dst + b * 25u, src + b * 25u, 16u);
        memset(dst + b * 25u + 16u, 0, 9u);
    }
}

// Inverse-Hadamard full-row dequantizer for KIMI_EXP_DUAL_E8 (used by LoRA backward dx = W^T dy)
static inline void km_dual_e8_dequant_row(const uint8_t *w_row, float *dst, int n_in) {
    const km_e8_lut *lut = km_e8_get_lut();
    const float inv_sqrt32 = 0.17677669529663689f;
    int nb = n_in >> 5;
    int n_pairs = nb >> 1;
    for (int b = 0; b < nb; b++) {
        const uint8_t *s2p;
        const uint8_t *s1p;
        uint8_t u_nib;
        if (b < (n_pairs << 1)) {
            const uint8_t *sb = w_row + (size_t)(b >> 1) * 25u;
            int odd = b & 1;
            s2p   = sb + (size_t)odd * 8u;
            u_nib = odd ? (sb[16] >> 4) : (sb[16] & 0x0Fu);
            s1p   = sb + 17u + (size_t)odd * 4u;
        } else {
            const uint8_t *tb = w_row + (size_t)n_pairs * 25u;
            s2p   = tb;
            u_nib = tb[8] & 0x0Fu;
            s1p   = tb + 9u;
        }
        f16_t h1 = (f16_t)((uint16_t)s2p[0] | ((uint16_t)s2p[1] << 8));
        float s1 = f16_to_f32(h1);
        float hs1 = 0.5f * s1;
        float hs2 = (u_nib > 0u) ? (0.5f * f16_to_f32(f32_to_f16(s1 * ((float)u_nib / 24.0f)))) : 0.0f;

        uint16_t sym2[4];
        sym2[0] = (uint16_t)s2p[2] | (((uint16_t)s2p[3] & 0x0Fu) << 8);
        sym2[1] = ((uint16_t)s2p[3] >> 4) | ((uint16_t)s2p[4] << 4);
        sym2[2] = (uint16_t)s2p[5] | (((uint16_t)s2p[6] & 0x0Fu) << 8);
        sym2[3] = ((uint16_t)s2p[6] >> 4) | ((uint16_t)s2p[7] << 4);

        float *v = dst + (size_t)b * 32u;
        for (int m = 0; m < 4; m++) {
            uint16_t id2 = sym2[m] < KM_E8_S2_COUNT ? sym2[m] : 0u;
            uint8_t  id1 = s1p[m]  < KM_E8_S1_COUNT ? s1p[m]  : 0u;
            const int8_t *c2a = lut->coords2[id2];
            const int8_t *c2b = lut->coords2[id1];
            for (int k = 0; k < 8; k++)
                v[m * 8 + k] = (float)c2a[k] * hs1 + (float)c2b[k] * hs2;
        }
        // Inverse Q_b^T = diag(s_b) * (1/sqrt(32)) * H_32
        for (int stride = 1; stride < 32; stride <<= 1) {
            for (int base = 0; base < 32; base += (stride << 1)) {
                for (int j = 0; j < stride; j++) {
                    float a = v[base + j];
                    float c = v[base + j + stride];
                    v[base + j]          = a + c;
                    v[base + j + stride] = a - c;
                }
            }
        }
        uint32_t sbits = km_dual_e8_block_signs32(b);
        for (int j = 0; j < 32; j++) {
            float sgn = ((sbits >> j) & 1u) ? -1.0f : 1.0f;
            v[j] *= (sgn * inv_sqrt32);
        }
    }
}

#endif // RUNNER_KIMI_RANS_H
