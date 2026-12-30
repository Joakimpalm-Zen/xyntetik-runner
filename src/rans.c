// Lossless 12-bit static-table chunked rANS codec for 4 KiB-aligned expert capsules.
#include "rans.h"
#include "quants.h"

#include <stdlib.h>
#include <string.h>

void rans_build_freqs(const uint8_t *src, size_t len, uint16_t freq[256]) {
    uint64_t cnt[256];
    memset(cnt, 0, sizeof(cnt));
    for (size_t i = 0; i < len; i++) cnt[src[i]]++;

    memset(freq, 0, 256u * sizeof(uint16_t));
    if (len == 0) {
        freq[0] = (uint16_t)RANS_PROB_SCALE;
        return;
    }

    int n_nz = 0;
    for (int s = 0; s < 256; s++) if (cnt[s] > 0) n_nz++;
    if (n_nz <= 1) {
        for (int s = 0; s < 256; s++) {
            if (cnt[s] > 0) { freq[s] = (uint16_t)RANS_PROB_SCALE; return; }
        }
    }

    uint32_t sum = 0;
    int max_s = 0;
    uint64_t max_c = 0;
    for (int s = 0; s < 256; s++) {
        if (cnt[s] == 0) continue;
        if (cnt[s] > max_c) { max_c = cnt[s]; max_s = s; }
        uint64_t scaled = (cnt[s] * (uint64_t)RANS_PROB_SCALE + (len >> 1)) / len;
        if (scaled < 1ULL) scaled = 1ULL;
        if (scaled > (uint64_t)(RANS_PROB_SCALE - (uint32_t)(n_nz - 1)))
            scaled = (uint64_t)(RANS_PROB_SCALE - (uint32_t)(n_nz - 1));
        freq[s] = (uint16_t)scaled;
        sum += (uint32_t)scaled;
    }

    while (sum > RANS_PROB_SCALE) {
        int best = -1;
        uint16_t best_f = 1;
        for (int s = 0; s < 256; s++) {
            if (freq[s] > best_f) { best_f = freq[s]; best = s; }
        }
        if (best < 0) break;
        freq[best]--;
        sum--;
    }
    if (sum < RANS_PROB_SCALE) {
        freq[max_s] = (uint16_t)(freq[max_s] + (uint16_t)(RANS_PROB_SCALE - sum));
    }
}

size_t rans_encode_plane(const uint8_t *src, size_t len, uint8_t *dst, size_t dst_cap) {
    if (!src || !dst || len == 0 || len > UINT32_MAX) return 0;
    uint32_t n_chunks = (uint32_t)((len + RANS_CHUNK_SYMS - 1u) >> RANS_CHUNK_SHIFT);
    size_t hdr_b = 520u + 4u * ((size_t)n_chunks + 1u);
    if (hdr_b > dst_cap) return 0;

    uint16_t freq[256];
    uint16_t cum[256];
    rans_build_freqs(src, len, freq);
    uint16_t acc = 0;
    for (int s = 0; s < 256; s++) {
        cum[s] = acc;
        acc = (uint16_t)(acc + freq[s]);
    }

    memcpy(dst, freq, 512u);
    uint32_t raw_u32 = (uint32_t)len;
    memcpy(dst + 512u, &n_chunks, 4u);
    memcpy(dst + 516u, &raw_u32, 4u);

    uint8_t *off_base = dst + 520u;
    uint8_t *pay_base = dst + hdr_b;
    size_t   pay_cap  = dst_cap - hdr_b;
    size_t   pay_pos  = 0;

    uint8_t rev_buf[RANS_CHUNK_SYMS * 2u + 16u];

    for (uint32_t c = 0; c < n_chunks; c++) {
        if (pay_pos > UINT32_MAX) return 0;
        uint32_t off_c = (uint32_t)pay_pos;
        memcpy(off_base + (size_t)c * 4u, &off_c, 4u);
        size_t s0 = (size_t)c << RANS_CHUNK_SHIFT;
        size_t clen = (s0 + RANS_CHUNK_SYMS <= len) ? RANS_CHUNK_SYMS : (len - s0);
        const uint8_t *cs = src + s0;

        uint32_t x = RANS_BYTE_L;
        size_t rpos = sizeof(rev_buf);

        for (size_t i = clen; i > 0; i--) {
            uint8_t sym = cs[i - 1u];
            uint32_t fs = (uint32_t)freq[sym];
            uint32_t cs_v = (uint32_t)cum[sym];
            uint32_t x_max = ((RANS_BYTE_L >> RANS_PROB_BITS) << 8) * fs;
            while (x >= x_max) {
                if (rpos == 0) return 0;
                rev_buf[--rpos] = (uint8_t)(x & 0xFFu);
                x >>= 8;
            }
            x = ((x / fs) << RANS_PROB_BITS) + (x % fs) + cs_v;
        }

        size_t stream_b = sizeof(rev_buf) - rpos;
        if (pay_pos + 4u + stream_b > pay_cap) return 0;
        memcpy(pay_base + pay_pos, &x, 4u);
        if (stream_b > 0)
            memcpy(pay_base + pay_pos + 4u, rev_buf + rpos, stream_b);
        pay_pos += 4u + stream_b;
    }
    if (pay_pos > UINT32_MAX) return 0;
    uint32_t off_end = (uint32_t)pay_pos;
    memcpy(off_base + (size_t)n_chunks * 4u, &off_end, 4u);
    return hdr_b + pay_pos;
}

static inline uint8_t canon_e2m1_pair(uint8_t b) {
    uint8_t lo = b & 0x0Fu;
    uint8_t hi = b >> 4;
    if (lo == 0x08u) lo = 0x00u;
    if (hi == 0x08u) hi = 0x00u;
    return (uint8_t)(lo | (hi << 4));
}

size_t rans_encode_capsule(const uint8_t *raw_src, size_t raw_bytes, int qtype,
                           bool canon_mxfp4_zero, uint8_t *dst, size_t max_stride) {
    if (!raw_src || !dst || raw_bytes == 0 || raw_bytes > UINT32_MAX - 4096u) return 0;
    size_t raw_need_4k = rans_capsule_bound(raw_bytes);
    if (max_stride < raw_need_4k) return 0;

    bool is_mxfp4 = (qtype == T_MXFP4) && ((raw_bytes % 17u) == 0);
    uint8_t *comp_buf = (uint8_t *)malloc(raw_need_4k);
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
                const uint8_t *sb = raw_src + b * 17u;
                p0[b] = sb[0];
                if (canon_mxfp4_zero) {
                    uint8_t *qdst = p1 + b * 16u;
                    for (size_t j = 0; j < 16u; j++) qdst[j] = canon_e2m1_pair(sb[1u + j]);
                } else {
                    memcpy(p1 + b * 16u, sb + 1u, 16u);
                }
            }
            size_t p0_off = 32u;
            size_t p0_b = rans_encode_plane(p0, n_blk, comp_buf + p0_off, raw_need_4k - p0_off);
            if (p0_b > 0) {
                size_t p1_off = (p0_off + p0_b + 7u) & ~(size_t)7u;
                for (size_t z = p0_off + p0_b; z < p1_off && z < raw_need_4k; z++) comp_buf[z] = 0;
                if (p1_off < raw_need_4k) {
                    size_t p1_b = rans_encode_plane(p1, n_blk * 16u, comp_buf + p1_off, raw_need_4k - p1_off);
                    if (p1_b > 0) {
                        comp_tot = p1_off + p1_b;
                        rans_capsule_hdr hdr;
                        memset(&hdr, 0, sizeof(hdr));
                        hdr.magic       = RANS_MAGIC_COMP;
                        hdr.plane_mode  = 1u;
                        hdr.n_planes    = 2u;
                        hdr.chunk_shift = (uint16_t)RANS_CHUNK_SHIFT;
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
        size_t p0_b = rans_encode_plane(raw_src, raw_bytes, comp_buf + p0_off, raw_need_4k - p0_off);
        if (p0_b > 0) {
            comp_tot = p0_off + p0_b;
            rans_capsule_hdr hdr;
            memset(&hdr, 0, sizeof(hdr));
            hdr.magic       = RANS_MAGIC_COMP;
            hdr.plane_mode  = 0u;
            hdr.n_planes    = 1u;
            hdr.chunk_shift = (uint16_t)RANS_CHUNK_SHIFT;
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
    rans_capsule_hdr raw_hdr;
    memset(&raw_hdr, 0, sizeof(raw_hdr));
    raw_hdr.magic       = RANS_MAGIC_RAW;
    raw_hdr.plane_mode  = 0xFFu;
    raw_hdr.n_planes    = 0u;
    raw_hdr.chunk_shift = (uint16_t)RANS_CHUNK_SHIFT;
    raw_hdr.raw_bytes   = (uint32_t)raw_bytes;
    raw_hdr.comp_bytes  = (uint32_t)(32u + raw_bytes);
    memcpy(dst, &raw_hdr, 32u);
    if (is_mxfp4 && canon_mxfp4_zero) {
        size_t n_blk = raw_bytes / 17u;
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *sb = raw_src + b * 17u;
            uint8_t *db = dst + 32u + b * 17u;
            db[0] = sb[0];
            for (size_t j = 0; j < 16u; j++) db[1u + j] = canon_e2m1_pair(sb[1u + j]);
        }
    } else {
        memcpy(dst + 32u, raw_src, raw_bytes);
    }
    if (raw_need_4k > 32u + raw_bytes)
        memset(dst + 32u + raw_bytes, 0, raw_need_4k - (32u + raw_bytes));
    return raw_need_4k;
}

typedef struct {
    const uint16_t *freq;
    const uint16_t *cum;
    const uint8_t  *sym_lut;
    const uint8_t  *off_base;
    const uint8_t  *pay_base;
    size_t          pay_avail;
    uint32_t        n_chunks;
    uint32_t        raw_len;
    int             scatter_mode;
    uint8_t        *dst;
    _Atomic bool    failed;
} rans_dec_ctx;

static void rans_dec_worker(void *arg, int c0, int c1) {
    rans_dec_ctx *ctx = (rans_dec_ctx *)arg;
    for (int ci = c0; ci < c1; ci++) {
        uint32_t c = (uint32_t)ci;
        if (c >= ctx->n_chunks) break;
        uint32_t o0 = 0, o1 = 0;
        memcpy(&o0, ctx->off_base + (size_t)c * 4u, 4u);
        memcpy(&o1, ctx->off_base + (size_t)(c + 1u) * 4u, 4u);
        if (o1 < o0 || (o1 - o0) < 4u || (size_t)o1 > ctx->pay_avail) {
            ctx->failed = true;
            return;
        }
        const uint8_t *p = ctx->pay_base + o0;
        const uint8_t *pend = ctx->pay_base + o1;
        uint32_t x = 0;
        memcpy(&x, p, 4u);
        p += 4u;

        size_t s0 = (size_t)c << RANS_CHUNK_SHIFT;
        size_t clen = (s0 + RANS_CHUNK_SYMS <= (size_t)ctx->raw_len)
                    ? RANS_CHUNK_SYMS : ((size_t)ctx->raw_len - s0);

        for (size_t i = 0; i < clen; i++) {
            uint32_t slot = x & 4095u;
            uint8_t sym = ctx->sym_lut[slot];
            x = (uint32_t)ctx->freq[sym] * (x >> 12) + slot - (uint32_t)ctx->cum[sym];
            while (x < RANS_BYTE_L && p < pend) x = (x << 8) | (*p++);
            size_t idx = s0 + i;
            if (ctx->scatter_mode == 0) {
                ctx->dst[idx] = sym;
            } else if (ctx->scatter_mode == 1) {
                ctx->dst[idx * 17u] = sym;
            } else {
                ctx->dst[(idx >> 4) * 17u + 1u + (idx & 15u)] = sym;
            }
        }
        if (p != pend || x != RANS_BYTE_L) {
            ctx->failed = true;
            return;
        }
    }
}

bool rans_decode_plane_cpu(const uint8_t *pbuf, size_t pavail, uint32_t expect_raw_len,
                           int scatter_mode, uint8_t *dst, tpool *tp) {
    if (!pbuf || !dst || expect_raw_len == 0 || pavail < 524u) return false;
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

    uint32_t n_chunks = 0, raw_len = 0;
    memcpy(&n_chunks, pbuf + 512u, 4u);
    memcpy(&raw_len,  pbuf + 516u, 4u);
    if (raw_len != expect_raw_len) return false;
    if (n_chunks != (uint32_t)((expect_raw_len + RANS_CHUNK_SYMS - 1u) >> RANS_CHUNK_SHIFT))
        return false;
    size_t hdr_b = 520u + 4u * ((size_t)n_chunks + 1u);
    if (hdr_b > pavail) return false;

    rans_dec_ctx ctx = {
        .freq         = freq,
        .cum          = cum,
        .sym_lut      = sym_lut,
        .off_base     = pbuf + 520u,
        .pay_base     = pbuf + hdr_b,
        .pay_avail    = pavail - hdr_b,
        .n_chunks     = n_chunks,
        .raw_len      = raw_len,
        .scatter_mode = scatter_mode,
        .dst          = dst,
        .failed       = false,
    };
    if (tp && n_chunks >= 8u)
        tpool_run(tp, rans_dec_worker, &ctx, (int)n_chunks);
    else
        rans_dec_worker(&ctx, 0, (int)n_chunks);
    return !ctx.failed;
}

bool rans_decode_capsule_cpu(const uint8_t *pkt, size_t pkt_cap,
                             size_t expect_raw_bytes, uint8_t *dst_raw, tpool *tp) {
    if (!pkt || !dst_raw || pkt_cap < 32u || expect_raw_bytes == 0) return false;
    rans_capsule_hdr hdr;
    memcpy(&hdr, pkt, 32u);
    if ((size_t)hdr.raw_bytes != expect_raw_bytes) return false;
    if (hdr.magic == RANS_MAGIC_RAW && hdr.plane_mode == 0xFFu) {
        if (32u + expect_raw_bytes > pkt_cap) return false;
        memcpy(dst_raw, pkt + 32u, expect_raw_bytes);
        return true;
    }
    if (hdr.magic != RANS_MAGIC_COMP || hdr.comp_bytes > pkt_cap ||
        hdr.chunk_shift != RANS_CHUNK_SHIFT)
        return false;

    if (hdr.plane_mode == 0u && hdr.n_planes == 1u) {
        if (hdr.plane0_off < 32u || hdr.plane0_off >= hdr.comp_bytes ||
            (size_t)hdr.plane0_len != expect_raw_bytes)
            return false;
        return rans_decode_plane_cpu(pkt + hdr.plane0_off,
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
        return rans_decode_plane_cpu(pkt + hdr.plane0_off,
                                     (size_t)(hdr.plane1_off - hdr.plane0_off),
                                     hdr.plane0_len, 1, dst_raw, tp) &&
               rans_decode_plane_cpu(pkt + hdr.plane1_off,
                                     (size_t)(hdr.comp_bytes - hdr.plane1_off),
                                     hdr.plane1_len, 2, dst_raw, tp);
    }
    return false;
}
