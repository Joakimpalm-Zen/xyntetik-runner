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
#include "tpool.h"

#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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
static inline size_t km_rans_encode_capsule(const uint8_t *raw_src, size_t raw_bytes,
                                            int qtype, uint8_t *dst, size_t max_stride) {
    size_t raw_need_4k = (32u + raw_bytes + 4095u) & ~(size_t)4095u;
    if (max_stride < raw_need_4k || raw_bytes == 0) return 0;

    bool is_mxfp4   = (qtype == 39)  && ((raw_bytes % 17u) == 0);
    bool is_dual_e8 = (qtype == 251) && ((raw_bytes % 25u) == 0);
    size_t tmp_cap = max_stride;
    uint8_t *comp_buf = (uint8_t *)malloc(tmp_cap);
    if (!comp_buf) return 0;

    size_t comp_tot = 0;
    bool comp_ok = false;

    if (is_mxfp4 || is_dual_e8) {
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
            for (size_t i = 0; i < clen; i++) {
                uint32_t slot = x & 4095u;
                uint8_t sym = ctx->sym_lut[slot];
                x = (uint32_t)ctx->freq[sym] * (x >> 12) + slot - (uint32_t)ctx->cum[sym];
                while (x < KM_RANS_BYTE_L && p < pend) x = (x << 8) | (*p++);
                size_t idx = s0 + i;
                ctx->dst[(idx / 17u) * 25u + (idx % 17u)] = sym;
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
static inline void km_dual_e8_hadamard32_row(const float *src, float *dst, int n_cols) {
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
    float *rot = (float *)malloc((size_t)n_in * sizeof(float));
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
    free(rot);
    return true;
}

// Multi-column dot product against pre-rotated activation rows `x_rot[0..nc-1][0..n_in-1]`,
// matching CUDA km_matvec_universal lane reduction order!
static inline void km_dual_e8_dot_prerot_multi(const uint8_t *w_row,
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
