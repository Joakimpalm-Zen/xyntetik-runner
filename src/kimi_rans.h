// Lossless 12-bit static-table chunked rANS wire codec for 4096-byte aligned
// O_DIRECT cold expert capsules (SSD-LLaMA, arXiv:2609.18110).
//
// Supports:
//  - Plane Mode 1 (T_MXFP4): lossless 2-plane split into E8M0 block exponents
//    (H ~= 0.79 bits/B) and canonical E2M1 nibble pairs (-0.0 -> +0.0, H ~= 7.29 bits/B).
//  - Plane Mode 0 (generic): 1-plane byte stream for T_Q3_K, T_IQ3_XXS, T_Q4_K, T_Q8_0, T_BF16.
//  - Mode 0xFF ("KMR0"): raw uncompressed passthrough if entropy coding does not shrink
//    the 4096-byte page count, guaranteeing bounded worst-case capsule size.
#ifndef RUNNER_KIMI_RANS_H
#define RUNNER_KIMI_RANS_H

#include "tpool.h"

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

    bool is_mxfp4 = (qtype == 39) && ((raw_bytes % 17u) == 0);
    size_t tmp_cap = max_stride;
    uint8_t *comp_buf = (uint8_t *)malloc(tmp_cap);
    if (!comp_buf) return 0;

    size_t comp_tot = 0;
    bool comp_ok = false;

    if (is_mxfp4) {
        size_t n_blk = raw_bytes / 17u;
        uint8_t *planes = (uint8_t *)malloc(raw_bytes);
        if (planes) {
            uint8_t *p0 = planes;
            uint8_t *p1 = planes + n_blk;
            for (size_t b = 0; b < n_blk; b++) {
                p0[b] = raw_src[b * 17u];
                memcpy(p1 + b * 16u, raw_src + b * 17u + 1u, 16u);
            }
            size_t p0_off = 32u;
            size_t p0_b = km_rans_encode_plane(p0, n_blk, comp_buf + p0_off, tmp_cap - p0_off);
            if (p0_b > 0) {
                size_t p1_off = (p0_off + p0_b + 7u) & ~(size_t)7u;
                for (size_t z = p0_off + p0_b; z < p1_off && z < tmp_cap; z++) comp_buf[z] = 0;
                if (p1_off < tmp_cap) {
                    size_t p1_b = km_rans_encode_plane(p1, n_blk * 16u, comp_buf + p1_off, tmp_cap - p1_off);
                    if (p1_b > 0) {
                        comp_tot = p1_off + p1_b;
                        km_rans_hdr hdr;
                        memset(&hdr, 0, sizeof(hdr));
                        hdr.magic       = KM_RANS_MAGIC_COMP;
                        hdr.plane_mode  = 1u;
                        hdr.n_planes    = 2u;
                        hdr.chunk_shift = (uint16_t)KM_RANS_CHUNK_SHIFT;
                        hdr.raw_bytes   = (uint32_t)raw_bytes;
                        hdr.comp_bytes  = (uint32_t)comp_tot;
                        hdr.plane0_len  = (uint32_t)n_blk;
                        hdr.plane1_len  = (uint32_t)(n_blk * 16u);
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
        } else {
            for (size_t i = 0; i < clen; i++) {
                uint32_t slot = x & 4095u;
                uint8_t sym = ctx->sym_lut[slot];
                x = (uint32_t)ctx->freq[sym] * (x >> 12) + slot - (uint32_t)ctx->cum[sym];
                while (x < KM_RANS_BYTE_L && p < pend) x = (x << 8) | (*p++);
                size_t idx = s0 + i;
                ctx->dst[(idx >> 4) * 17u + 1u + (idx & 15u)] = sym;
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

static inline bool km_rans_decode_capsule_cpu(const uint8_t *pkt, size_t pkt_cap,
                                              size_t expect_raw_bytes,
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
    if (hdr.magic != KM_RANS_MAGIC_COMP || hdr.comp_bytes > pkt_cap ||
        hdr.chunk_shift != KM_RANS_CHUNK_SHIFT)
        return false;

    if (hdr.plane_mode == 0u && hdr.n_planes == 1u) {
        if (hdr.plane0_off < 32u || hdr.plane0_off >= hdr.comp_bytes ||
            hdr.plane0_len != (uint32_t)expect_raw_bytes)
            return false;
        return km_rans_decode_plane_cpu(pkt + hdr.plane0_off,
                                        (size_t)(hdr.comp_bytes - hdr.plane0_off),
                                        hdr.plane0_len, 0, dst_raw, tp);
    }
    if (hdr.plane_mode == 1u && hdr.n_planes == 2u) {
        if ((expect_raw_bytes % 17u) != 0) return false;
        size_t n_blk = expect_raw_bytes / 17u;
        if (hdr.plane0_len != (uint32_t)n_blk || hdr.plane1_len != (uint32_t)(n_blk * 16u))
            return false;
        if (hdr.plane0_off < 32u || hdr.plane1_off <= hdr.plane0_off ||
            hdr.plane1_off >= hdr.comp_bytes)
            return false;
        return km_rans_decode_plane_cpu(pkt + hdr.plane0_off,
                                        (size_t)(hdr.plane1_off - hdr.plane0_off),
                                        hdr.plane0_len, 1, dst_raw, tp) &&
               km_rans_decode_plane_cpu(pkt + hdr.plane1_off,
                                        (size_t)(hdr.comp_bytes - hdr.plane1_off),
                                        hdr.plane1_len, 2, dst_raw, tp);
    }
    return false;
}

#endif // RUNNER_KIMI_RANS_H
