// Multimodal vision encoder (--mmproj): GGUF loader, zero-dependency image
// decoder (PNG, JPEG, PPM/PGM, BMP, base64 data URIs), publisher-exact image
// preprocessors, and multi-threaded SIMD CPU + GPU (CUDA / Metal) ViT + merger
// across Inkling 2 (inkling2v), Qwen4 (qwen3vl_merger), NemoChonk (pixtral),
// Muse-Glimmer-1.5 (muse-glimmer-1.5), and Kimi-K3 / Kimi-K3.1-Pro (kimi-k3).
#include "vision.h"

#include "act.h"
#include "compat.h"
#include "fp16.h"
#include "fpclass.h"
#include "json.h"
#include "pmath.h"
#include "quants.h"
#include "tokenizer.h"
#include "tpool.h"

#include <stdatomic.h>

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Atomic uint64_t g_vis_load_id = 1;

typedef struct vis_embed_cache_entry {
    uint8_t                       key[32];
    runner_vision_embed           emb;
    size_t                        bytes;
    struct vis_embed_cache_entry *prev;
    struct vis_embed_cache_entry *next;
} vis_embed_cache_entry;

typedef struct {
    uint32_t h[8];
    uint8_t  buf[64];
    size_t   buf_len;
    uint64_t total_len;
} vis_sha256_ctx;

static inline uint32_t vis_rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void vis_sha256_block(uint32_t h[8], const uint8_t blk[64]) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[4 * i + 0] << 24) |
               ((uint32_t)blk[4 * i + 1] << 16) |
               ((uint32_t)blk[4 * i + 2] <<  8) |
               ((uint32_t)blk[4 * i + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = vis_rotr32(w[i - 15], 7) ^ vis_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = vis_rotr32(w[i - 2], 17) ^ vis_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = vis_rotr32(e, 6) ^ vis_rotr32(e, 11) ^ vis_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
        uint32_t S0 = vis_rotr32(a, 2) ^ vis_rotr32(a, 13) ^ vis_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        hh = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

static void vis_sha256_init(vis_sha256_ctx *ctx) {
    ctx->h[0] = 0x6a09e667u; ctx->h[1] = 0xbb67ae85u;
    ctx->h[2] = 0x3c6ef372u; ctx->h[3] = 0xa54ff53au;
    ctx->h[4] = 0x510e527fu; ctx->h[5] = 0x9b05688cu;
    ctx->h[6] = 0x1f83d9abu; ctx->h[7] = 0x5be0cd19u;
    ctx->buf_len = 0;
    ctx->total_len = 0;
}

static void vis_sha256_update(vis_sha256_ctx *ctx, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    ctx->total_len += (uint64_t)len;
    if (ctx->buf_len > 0) {
        size_t take = 64u - ctx->buf_len;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buf_len, p, take);
        ctx->buf_len += take;
        p += take;
        len -= take;
        if (ctx->buf_len == 64u) {
            vis_sha256_block(ctx->h, ctx->buf);
            ctx->buf_len = 0;
        }
    }
    while (len >= 64u) {
        vis_sha256_block(ctx->h, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0) {
        memcpy(ctx->buf, p, len);
        ctx->buf_len = len;
    }
}

static void vis_sha256_final(vis_sha256_ctx *ctx, uint8_t out[32]) {
    uint64_t bits = ctx->total_len * 8u;
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        memset(ctx->buf + ctx->buf_len, 0, 64u - ctx->buf_len);
        vis_sha256_block(ctx->h, ctx->buf);
        ctx->buf_len = 0;
    }
    memset(ctx->buf + ctx->buf_len, 0, 56u - ctx->buf_len);
    for (int i = 0; i < 8; i++)
        ctx->buf[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
    vis_sha256_block(ctx->h, ctx->buf);
    for (int i = 0; i < 8; i++) {
        out[4 * i + 0] = (uint8_t)(ctx->h[i] >> 24);
        out[4 * i + 1] = (uint8_t)(ctx->h[i] >> 16);
        out[4 * i + 2] = (uint8_t)(ctx->h[i] >>  8);
        out[4 * i + 3] = (uint8_t)(ctx->h[i]);
    }
}

static void vis_set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

// ============================================================================
// 1. Base64 & Zero-Dependency Image Decoders (PPM/PGM, BMP, PNG, JPEG)
// ============================================================================

static bool vis_b64_decode(const char *s, size_t len, uint8_t **out_buf, size_t *out_len) {
    static const int8_t lut[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    size_t cap = (len / 4 + 1) * 3 + 4;
    uint8_t *dst = malloc(cap);
    if (!dst) return false;
    size_t o = 0;
    uint32_t val = 0;
    int bits = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        int8_t d = lut[c];
        if (d == -2) break;
        if (d < 0) { free(dst); return false; }
        val = (val << 6) | (uint32_t)d;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            dst[o++] = (uint8_t)((val >> bits) & 0xFFu);
        }
    }
    *out_buf = dst;
    *out_len = o;
    return true;
}

static bool vis_alloc_rgba(int w, int h, bool had_alpha, runner_vision_image *out,
                           char *err, size_t err_cap) {
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384 || (uint64_t)w * (uint64_t)h > 67108864ULL) {
        vis_set_err(err, err_cap, "invalid image dimensions %dx%d", w, h);
        return false;
    }
    uint8_t *rgba = malloc((size_t)w * (size_t)h * 4u);
    if (!rgba) {
        vis_set_err(err, err_cap, "out of memory allocating %dx%d RGBA image", w, h);
        return false;
    }
    out->rgba = rgba;
    out->width = w;
    out->height = h;
    out->had_alpha = had_alpha;
    return true;
}

// ---- PPM (P6) / PGM (P5) ----
static bool vis_decode_pnm(const uint8_t *buf, size_t len, runner_vision_image *out,
                           char *err, size_t err_cap) {
    if (len < 7 || buf[0] != 'P' || (buf[1] != '5' && buf[1] != '6')) return false;
    int ch = (buf[1] == '6') ? 3 : 1;
    size_t pos = 2;
    int vals[3] = {0, 0, 0};
    for (int k = 0; k < 3; k++) {
        while (pos < len) {
            if (buf[pos] == '#') {
                while (pos < len && buf[pos] != '\n') pos++;
            } else if (isspace(buf[pos])) {
                pos++;
            } else {
                break;
            }
        }
        if (pos >= len || !isdigit(buf[pos])) {
            vis_set_err(err, err_cap, "truncated PNM header");
            return false;
        }
        int v = 0;
        while (pos < len && isdigit(buf[pos])) {
            v = v * 10 + (int)(buf[pos] - '0');
            if (v > 65535) { vis_set_err(err, err_cap, "PNM header value overflow"); return false; }
            pos++;
        }
        vals[k] = v;
    }
    if (pos >= len || !isspace(buf[pos])) {
        vis_set_err(err, err_cap, "missing whitespace after PNM maxval");
        return false;
    }
    pos++;
    int w = vals[0], h = vals[1], maxv = vals[2];
    if (maxv <= 0 || maxv > 255) {
        vis_set_err(err, err_cap, "unsupported PNM maxval %d", maxv);
        return false;
    }
    size_t need = (size_t)w * (size_t)h * (size_t)ch;
    if (len - pos < need) {
        vis_set_err(err, err_cap, "truncated PNM pixel payload");
        return false;
    }
    if (!vis_alloc_rgba(w, h, false, out, err, err_cap)) return false;
    const uint8_t *src = buf + pos;
    uint8_t *dst = out->rgba;
    size_t npix = (size_t)w * (size_t)h;
    for (size_t i = 0; i < npix; i++) {
        uint8_t r = (ch == 3) ? src[i * 3 + 0] : src[i];
        uint8_t g = (ch == 3) ? src[i * 3 + 1] : src[i];
        uint8_t b = (ch == 3) ? src[i * 3 + 2] : src[i];
        if (maxv != 255) {
            r = (uint8_t)((r * 255 + maxv / 2) / maxv);
            g = (uint8_t)((g * 255 + maxv / 2) / maxv);
            b = (uint8_t)((b * 255 + maxv / 2) / maxv);
        }
        dst[i * 4 + 0] = r;
        dst[i * 4 + 1] = g;
        dst[i * 4 + 2] = b;
        dst[i * 4 + 3] = 255;
    }
    return true;
}

// ---- BMP (24-bit & 32-bit uncompressed BI_RGB / BI_BITFIELDS) ----
static uint16_t rd_le16(const uint8_t *p) { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); }
static uint32_t rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint32_t rd_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
static uint16_t rd_be16(const uint8_t *p) { return (uint16_t)(((uint16_t)p[0] << 8) | p[1]); }

static bool vis_decode_bmp(const uint8_t *buf, size_t len, runner_vision_image *out,
                           char *err, size_t err_cap) {
    if (len < 54 || buf[0] != 'B' || buf[1] != 'M') return false;
    uint32_t off = rd_le32(buf + 10);
    uint32_t dib = rd_le32(buf + 14);
    if (dib < 40 || off >= len) { vis_set_err(err, err_cap, "invalid BMP header"); return false; }
    int32_t w = (int32_t)rd_le32(buf + 18);
    int32_t h_raw = (int32_t)rd_le32(buf + 22);
    bool top_down = h_raw < 0;
    int32_t h = top_down ? -h_raw : h_raw;
    uint16_t bpp = rd_le16(buf + 28);
    uint32_t comp = rd_le32(buf + 30);
    if ((bpp != 24 && bpp != 32) || (comp != 0 && !(comp == 3 && bpp == 32))) {
        vis_set_err(err, err_cap, "unsupported BMP bpp=%u comp=%u", (unsigned)bpp, (unsigned)comp);
        return false;
    }
    size_t row_stride = (((size_t)w * (bpp / 8) + 3u) & ~3u);
    if (len - off < row_stride * (size_t)h) {
        vis_set_err(err, err_cap, "truncated BMP pixel data");
        return false;
    }
    if (!vis_alloc_rgba(w, h, bpp == 32, out, err, err_cap)) return false;
    for (int y = 0; y < h; y++) {
        int sy = top_down ? y : (h - 1 - y);
        const uint8_t *sr = buf + off + (size_t)sy * row_stride;
        uint8_t *dr = out->rgba + (size_t)y * (size_t)w * 4u;
        for (int x = 0; x < w; x++) {
            const uint8_t *px = sr + (size_t)x * (bpp / 8);
            dr[x * 4 + 0] = px[2];
            dr[x * 4 + 1] = px[1];
            dr[x * 4 + 2] = px[0];
            dr[x * 4 + 3] = (bpp == 32) ? px[3] : 255;
        }
    }
    return true;
}

// ---- RFC 1951 DEFLATE / zlib + PNG Decoder ----
typedef struct {
    const uint8_t *src;
    size_t len, pos;
    uint32_t bitbuf;
    int bitcnt;
} vis_bitreader;

static bool vis_br_ensure(vis_bitreader *br, int n) {
    while (br->bitcnt < n) {
        if (br->pos >= br->len) return false;
        br->bitbuf |= (uint32_t)br->src[br->pos++] << br->bitcnt;
        br->bitcnt += 8;
    }
    return true;
}

static uint32_t vis_br_read(vis_bitreader *br, int n) {
    uint32_t v = br->bitbuf & ((1u << n) - 1u);
    br->bitbuf >>= n;
    br->bitcnt -= n;
    return v;
}

typedef struct {
    uint16_t counts[16];
    uint16_t symbols[320];
} vis_huff;

static bool vis_huff_build(vis_huff *h, const uint8_t *lengths, int n_syms) {
    memset(h->counts, 0, sizeof h->counts);
    for (int i = 0; i < n_syms; i++) {
        if (lengths[i] > 15) return false;
        h->counts[lengths[i]]++;
    }
    h->counts[0] = 0;
    uint16_t offs[16];
    uint16_t sum = 0;
    for (int b = 1; b <= 15; b++) {
        offs[b] = sum;
        sum = (uint16_t)(sum + h->counts[b]);
    }
    for (int i = 0; i < n_syms; i++) {
        uint8_t l = lengths[i];
        if (l != 0) h->symbols[offs[l]++] = (uint16_t)i;
    }
    return true;
}

static int vis_huff_decode(vis_bitreader *br, const vis_huff *h) {
    int code = 0, first = 0, idx = 0;
    for (int b = 1; b <= 15; b++) {
        if (!vis_br_ensure(br, 1)) return -1;
        code |= (int)vis_br_read(br, 1);
        int cnt = h->counts[b];
        if (code - cnt < first) return h->symbols[idx + (code - first)];
        idx += cnt;
        first = (first + cnt) << 1;
        code <<= 1;
    }
    return -1;
}

static bool vis_zlib_inflate(const uint8_t *src, size_t len, size_t expected_out,
                             uint8_t **out_buf, size_t *out_len) {
    if (len < 6) return false;
    uint8_t cmf = src[0], flg = src[1];
    if ((cmf & 0x0Fu) != 8u || ((cmf << 8) + flg) % 31u != 0u || (flg & 0x20u)) return false;
    size_t cap = expected_out > 64 ? expected_out : 4096;
    uint8_t *dst = malloc(cap);
    if (!dst) return false;
    size_t o = 0;

    vis_bitreader br = { src, len - 4, 2, 0, 0 };
    static const uint16_t len_base[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static const uint8_t len_extra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static const uint16_t dist_base[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,
        1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static const uint8_t dist_extra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static const uint8_t cl_order[19] = {
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
    };

    uint32_t bfinal = 0;
    while (!bfinal) {
        if (!vis_br_ensure(&br, 3)) { free(dst); return false; }
        bfinal = vis_br_read(&br, 1);
        uint32_t btype = vis_br_read(&br, 2);
        if (btype == 0) {
            br.bitbuf = 0;
            br.bitcnt = 0;
            if (br.pos + 4 > br.len) { free(dst); return false; }
            uint16_t blen = rd_le16(br.src + br.pos);
            uint16_t nlen = rd_le16(br.src + br.pos + 2);
            br.pos += 4;
            if ((uint16_t)~nlen != blen || br.pos + blen > br.len) { free(dst); return false; }
            if (o + blen > cap) {
                while (o + blen > cap) cap *= 2;
                uint8_t *nd = realloc(dst, cap);
                if (!nd) { free(dst); return false; }
                dst = nd;
            }
            memcpy(dst + o, br.src + br.pos, blen);
            br.pos += blen;
            o += blen;
        } else if (btype == 1 || btype == 2) {
            vis_huff h_lit, h_dist;
            if (btype == 1) {
                uint8_t ll[288], dl[32];
                for (int i = 0; i < 144; i++) ll[i] = 8;
                for (int i = 144; i < 256; i++) ll[i] = 9;
                for (int i = 256; i < 280; i++) ll[i] = 7;
                for (int i = 280; i < 288; i++) ll[i] = 8;
                for (int i = 0; i < 32; i++) dl[i] = 5;
                vis_huff_build(&h_lit, ll, 288);
                vis_huff_build(&h_dist, dl, 32);
            } else {
                if (!vis_br_ensure(&br, 14)) { free(dst); return false; }
                int hlit = (int)vis_br_read(&br, 5) + 257;
                int hdist = (int)vis_br_read(&br, 5) + 1;
                int hclen = (int)vis_br_read(&br, 4) + 4;
                if (hlit > 286 || hdist > 30) { free(dst); return false; }
                uint8_t cl[19];
                memset(cl, 0, sizeof cl);
                for (int i = 0; i < hclen; i++) {
                    if (!vis_br_ensure(&br, 3)) { free(dst); return false; }
                    cl[cl_order[i]] = (uint8_t)vis_br_read(&br, 3);
                }
                vis_huff h_cl;
                if (!vis_huff_build(&h_cl, cl, 19)) { free(dst); return false; }
                uint8_t lengths[320];
                memset(lengths, 0, sizeof lengths);
                int total = hlit + hdist, idx = 0;
                while (idx < total) {
                    int sym = vis_huff_decode(&br, &h_cl);
                    if (sym < 0) { free(dst); return false; }
                    if (sym < 16) {
                        lengths[idx++] = (uint8_t)sym;
                    } else if (sym == 16) {
                        if (idx == 0 || !vis_br_ensure(&br, 2)) { free(dst); return false; }
                        int rep = (int)vis_br_read(&br, 2) + 3;
                        uint8_t prev = lengths[idx - 1];
                        if (idx + rep > total) { free(dst); return false; }
                        while (rep--) lengths[idx++] = prev;
                    } else if (sym == 17) {
                        if (!vis_br_ensure(&br, 3)) { free(dst); return false; }
                        int rep = (int)vis_br_read(&br, 3) + 3;
                        if (idx + rep > total) { free(dst); return false; }
                        while (rep--) lengths[idx++] = 0;
                    } else {
                        if (!vis_br_ensure(&br, 7)) { free(dst); return false; }
                        int rep = (int)vis_br_read(&br, 7) + 11;
                        if (idx + rep > total) { free(dst); return false; }
                        while (rep--) lengths[idx++] = 0;
                    }
                }
                if (!vis_huff_build(&h_lit, lengths, hlit) ||
                    !vis_huff_build(&h_dist, lengths + hlit, hdist)) {
                    free(dst);
                    return false;
                }
            }
            for (;;) {
                int sym = vis_huff_decode(&br, &h_lit);
                if (sym < 0) { free(dst); return false; }
                if (sym < 256) {
                    if (o + 1 > cap) {
                        cap *= 2;
                        uint8_t *nd = realloc(dst, cap);
                        if (!nd) { free(dst); return false; }
                        dst = nd;
                    }
                    dst[o++] = (uint8_t)sym;
                } else if (sym == 256) {
                    break;
                } else {
                    int li = sym - 257;
                    if (li >= 29) { free(dst); return false; }
                    int eb = len_extra[li];
                    if (eb && !vis_br_ensure(&br, eb)) { free(dst); return false; }
                    size_t mlen = (size_t)len_base[li] + (eb ? vis_br_read(&br, eb) : 0u);
                    int dsym = vis_huff_decode(&br, &h_dist);
                    if (dsym < 0 || dsym >= 30) { free(dst); return false; }
                    int deb = dist_extra[dsym];
                    if (deb && !vis_br_ensure(&br, deb)) { free(dst); return false; }
                    size_t mdist = (size_t)dist_base[dsym] + (deb ? vis_br_read(&br, deb) : 0u);
                    if (mdist > o) { free(dst); return false; }
                    if (o + mlen > cap) {
                        while (o + mlen > cap) cap *= 2;
                        uint8_t *nd = realloc(dst, cap);
                        if (!nd) { free(dst); return false; }
                        dst = nd;
                    }
                    for (size_t k = 0; k < mlen; k++) {
                        dst[o] = dst[o - mdist];
                        o++;
                    }
                }
            }
        } else {
            free(dst);
            return false;
        }
    }
    *out_buf = dst;
    *out_len = o;
    return true;
}

static uint8_t vis_paeth(int a, int b, int c) {
    int p = a + b - c;
    int pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    if (pa <= pb && pa <= pc) return (uint8_t)a;
    if (pb <= pc) return (uint8_t)b;
    return (uint8_t)c;
}

static bool vis_decode_png(const uint8_t *buf, size_t len, runner_vision_image *out,
                           char *err, size_t err_cap) {
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (len < 33 || memcmp(buf, sig, 8) != 0) return false;

    int w = 0, h = 0, depth = 0, ctype = 0, interlace = 0;
    bool got_ihdr = false;
    uint8_t plte[256 * 3];
    uint8_t trns[256];
    int n_plte = 0, n_trns = 0;
    memset(trns, 255, sizeof trns);

    uint8_t *idat = NULL;
    size_t idat_len = 0, idat_cap = 0;

    size_t pos = 8;
    while (pos + 12 <= len) {
        uint32_t clen = rd_be32(buf + pos);
        const uint8_t *ctag = buf + pos + 4;
        pos += 8;
        if (clen > len - pos - 4) { free(idat); vis_set_err(err, err_cap, "truncated PNG chunk"); return false; }
        const uint8_t *cdata = buf + pos;
        if (!memcmp(ctag, "IHDR", 4)) {
            if (clen < 13) { free(idat); vis_set_err(err, err_cap, "invalid PNG IHDR"); return false; }
            w = (int)rd_be32(cdata);
            h = (int)rd_be32(cdata + 4);
            depth = cdata[8];
            ctype = cdata[9];
            interlace = cdata[12];
            got_ihdr = true;
        } else if (!memcmp(ctag, "PLTE", 4)) {
            n_plte = (int)(clen / 3);
            if (n_plte > 256) n_plte = 256;
            memcpy(plte, cdata, (size_t)n_plte * 3u);
        } else if (!memcmp(ctag, "tRNS", 4)) {
            n_trns = (int)(clen < 256 ? clen : 256);
            memcpy(trns, cdata, (size_t)n_trns);
        } else if (!memcmp(ctag, "IDAT", 4)) {
            if (idat_len + clen > idat_cap) {
                size_t ncap = idat_cap ? idat_cap * 2 : (clen + 4096);
                while (ncap < idat_len + clen) ncap *= 2;
                uint8_t *ni = realloc(idat, ncap);
                if (!ni) { free(idat); vis_set_err(err, err_cap, "out of memory reading PNG IDAT"); return false; }
                idat = ni;
                idat_cap = ncap;
            }
            memcpy(idat + idat_len, cdata, clen);
            idat_len += clen;
        } else if (!memcmp(ctag, "IEND", 4)) {
            break;
        }
        pos += (size_t)clen + 4u;
    }

    if (!got_ihdr || !idat || interlace != 0 || (depth != 8 && depth != 16)) {
        free(idat);
        vis_set_err(err, err_cap, "unsupported PNG format (depth=%d ctype=%d interlace=%d)", depth, ctype, interlace);
        return false;
    }
    int spp = (ctype == 0) ? 1 : (ctype == 2) ? 3 : (ctype == 3) ? 1 : (ctype == 4) ? 2 : (ctype == 6) ? 4 : 0;
    if (spp == 0 || (ctype == 3 && (depth != 8 || n_plte == 0))) {
        free(idat);
        vis_set_err(err, err_cap, "unsupported PNG color type %d", ctype);
        return false;
    }

    size_t bpp = (size_t)spp * (size_t)(depth / 8);
    size_t row_bytes = (size_t)w * bpp;
    size_t want_raw = (size_t)h * (1u + row_bytes);
    uint8_t *raw = NULL;
    size_t raw_len = 0;
    bool inf_ok = vis_zlib_inflate(idat, idat_len, want_raw, &raw, &raw_len);
    free(idat);
    if (!inf_ok || raw_len < want_raw) {
        free(raw);
        vis_set_err(err, err_cap, "PNG zlib inflate failed");
        return false;
    }

    bool had_alpha = (ctype == 4 || ctype == 6 || (ctype == 3 && n_trns > 0));
    if (!vis_alloc_rgba(w, h, had_alpha, out, err, err_cap)) {
        free(raw);
        return false;
    }

    uint8_t *prev = calloc(row_bytes, 1);
    uint8_t *curr = malloc(row_bytes);
    if (!prev || !curr) {
        free(prev); free(curr); free(raw);
        runner_vision_image_free(out);
        vis_set_err(err, err_cap, "out of memory unfiltering PNG");
        return false;
    }

    for (int y = 0; y < h; y++) {
        const uint8_t *sr = raw + (size_t)y * (1u + row_bytes);
        uint8_t filt = sr[0];
        const uint8_t *sdata = sr + 1;
        for (size_t i = 0; i < row_bytes; i++) {
            int a = (i >= bpp) ? curr[i - bpp] : 0;
            int b = prev[i];
            int c = (i >= bpp) ? prev[i - bpp] : 0;
            uint8_t x = sdata[i];
            if (filt == 0)      curr[i] = x;
            else if (filt == 1) curr[i] = (uint8_t)(x + a);
            else if (filt == 2) curr[i] = (uint8_t)(x + b);
            else if (filt == 3) curr[i] = (uint8_t)(x + ((a + b) >> 1));
            else if (filt == 4) curr[i] = (uint8_t)(x + vis_paeth(a, b, c));
            else {
                free(prev); free(curr); free(raw);
                runner_vision_image_free(out);
                vis_set_err(err, err_cap, "invalid PNG filter %u", (unsigned)filt);
                return false;
            }
        }
        uint8_t *dr = out->rgba + (size_t)y * (size_t)w * 4u;
        int step = depth / 8;
        for (int x = 0; x < w; x++) {
            const uint8_t *p = curr + (size_t)x * bpp;
            if (ctype == 0) {
                dr[x * 4 + 0] = dr[x * 4 + 1] = dr[x * 4 + 2] = p[0];
                dr[x * 4 + 3] = 255;
            } else if (ctype == 2) {
                dr[x * 4 + 0] = p[0];
                dr[x * 4 + 1] = p[1 * step];
                dr[x * 4 + 2] = p[2 * step];
                dr[x * 4 + 3] = 255;
            } else if (ctype == 3) {
                int idx = p[0];
                if (idx >= n_plte) idx = 0;
                dr[x * 4 + 0] = plte[idx * 3 + 0];
                dr[x * 4 + 1] = plte[idx * 3 + 1];
                dr[x * 4 + 2] = plte[idx * 3 + 2];
                dr[x * 4 + 3] = (idx < n_trns) ? trns[idx] : 255;
            } else if (ctype == 4) {
                dr[x * 4 + 0] = dr[x * 4 + 1] = dr[x * 4 + 2] = p[0];
                dr[x * 4 + 3] = p[1 * step];
            } else {
                dr[x * 4 + 0] = p[0];
                dr[x * 4 + 1] = p[1 * step];
                dr[x * 4 + 2] = p[2 * step];
                dr[x * 4 + 3] = p[3 * step];
            }
        }
        memcpy(prev, curr, row_bytes);
    }
    free(prev);
    free(curr);
    free(raw);
    return true;
}

// ---- Baseline & Extended-Sequential JPEG Decoder (SOF0 / SOF1) ----
typedef struct {
    int maxcode[18];
    int valptr[17];
    uint8_t huffval[256];
    bool valid;
} vis_jpg_huff;

typedef struct {
    int id, h, v, tq, td, ta;
    int dc_pred;
} vis_jpg_comp;

typedef struct {
    const uint8_t *src;
    size_t len, pos;
    uint32_t bitbuf;
    int bitcnt;
    bool hit_marker;
} vis_jpg_bits;

static int vis_jpg_next_bit(vis_jpg_bits *jb) {
    if (jb->bitcnt == 0) {
        if (jb->hit_marker || jb->pos >= jb->len) return -1;
        uint8_t b = jb->src[jb->pos++];
        if (b == 0xFFu) {
            if (jb->pos >= jb->len) return -1;
            uint8_t nxt = jb->src[jb->pos];
            if (nxt == 0x00u) {
                jb->pos++;
            } else {
                jb->pos--;
                jb->hit_marker = true;
                return -1;
            }
        }
        jb->bitbuf = b;
        jb->bitcnt = 8;
    }
    int bit = (int)((jb->bitbuf >> (jb->bitcnt - 1)) & 1u);
    jb->bitcnt--;
    return bit;
}

static int vis_jpg_read_bits(vis_jpg_bits *jb, int n) {
    int v = 0;
    for (int i = 0; i < n; i++) {
        int b = vis_jpg_next_bit(jb);
        if (b < 0) return -1;
        v = (v << 1) | b;
    }
    return v;
}

static int vis_jpg_decode_sym(vis_jpg_bits *jb, const vis_jpg_huff *h) {
    int code = 0;
    for (int l = 1; l <= 16; l++) {
        int b = vis_jpg_next_bit(jb);
        if (b < 0) return -1;
        code = (code << 1) | b;
        if (code <= h->maxcode[l]) {
            int idx = h->valptr[l] + code;
            if (idx < 0 || idx >= 256) return -1;
            return h->huffval[idx];
        }
    }
    return -1;
}

static int vis_jpg_extend(int v, int t) {
    int vt = 1 << (t - 1);
    return (v < vt) ? (v - ((1 << t) - 1)) : v;
}

static void vis_idct_8x8(const float *in_blk, uint8_t *out_px, int stride) {
    static const float c[8] = {
        0.35355339f, 0.49039264f, 0.46193977f, 0.41573481f,
        0.35355339f, 0.27778512f, 0.19134172f, 0.09754516f
    };
    static bool cos_ready = false;
    static float cos_lut[8][8];
    if (!cos_ready) {
        for (int x = 0; x < 8; x++)
            for (int u = 0; u < 8; u++)
                cos_lut[x][u] = c[u] * cosf(((2.0f * (float)x + 1.0f) * (float)u * 3.14159265358979323846f) / 16.0f);
        cos_ready = true;
    }
    float tmp[64];
    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 8; x++) {
            float s = 0.0f;
            for (int u = 0; u < 8; u++) s += in_blk[y * 8 + u] * cos_lut[x][u];
            tmp[y * 8 + x] = s;
        }
    }
    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {
            float s = 0.0f;
            for (int v = 0; v < 8; v++) s += tmp[v * 8 + x] * cos_lut[y][v];
            int iv = (int)floorf(s + 128.5f);
            if (iv < 0) iv = 0;
            if (iv > 255) iv = 255;
            out_px[y * stride + x] = (uint8_t)iv;
        }
    }
}

static bool vis_decode_jpeg(const uint8_t *buf, size_t len, runner_vision_image *out,
                            char *err, size_t err_cap) {
    if (len < 4 || buf[0] != 0xFFu || buf[1] != 0xD8u) return false;
    static const uint8_t zigzag[64] = {
         0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    };

    float qtab[4][64];
    bool qvalid[4] = {false, false, false, false};
    vis_jpg_huff hdc[4], hac[4];
    memset(hdc, 0, sizeof hdc);
    memset(hac, 0, sizeof hac);
    vis_jpg_comp comp[3];
    memset(comp, 0, sizeof comp);
    int n_comp = 0, w = 0, h = 0, dri = 0;
    bool got_sof = false;

    size_t pos = 2;
    while (pos + 2 <= len) {
        if (buf[pos] != 0xFFu) { pos++; continue; }
        while (pos < len && buf[pos] == 0xFFu) pos++;
        if (pos >= len) break;
        uint8_t mk = buf[pos++];
        if (mk == 0xD9u) break;
        if (mk == 0xD8u || (mk >= 0xD0u && mk <= 0xD7u)) continue;
        if (pos + 2 > len) break;
        uint16_t slen = rd_be16(buf + pos);
        if (slen < 2 || pos + slen > len) { vis_set_err(err, err_cap, "truncated JPEG segment"); return false; }
        const uint8_t *seg = buf + pos + 2;
        size_t pay = (size_t)slen - 2u;
        pos += slen;

        if (mk == 0xDBu) { // DQT
            size_t qpos = 0;
            while (qpos < pay) {
                uint8_t info = seg[qpos++];
                int pq = info >> 4, tq = info & 0x0F;
                if (tq >= 4 || qpos + (pq ? 128u : 64u) > pay) { vis_set_err(err, err_cap, "invalid JPEG DQT"); return false; }
                for (int i = 0; i < 64; i++) {
                    int qv = pq ? (int)rd_be16(seg + qpos + (size_t)i * 2u) : (int)seg[qpos + (size_t)i];
                    qtab[tq][zigzag[i]] = (float)qv;
                }
                qvalid[tq] = true;
                qpos += pq ? 128u : 64u;
            }
        } else if (mk == 0xC4u) { // DHT
            size_t hpos = 0;
            while (hpos + 17 <= pay) {
                uint8_t info = seg[hpos++];
                int tc = info >> 4, th = info & 0x0F;
                if (tc > 1 || th >= 4) { vis_set_err(err, err_cap, "invalid JPEG DHT"); return false; }
                uint8_t bits[17];
                int total = 0;
                for (int l = 1; l <= 16; l++) { bits[l] = seg[hpos++]; total += bits[l]; }
                if (total > 256 || hpos + (size_t)total > pay) { vis_set_err(err, err_cap, "corrupt JPEG DHT"); return false; }
                vis_jpg_huff *dst = (tc == 0) ? &hdc[th] : &hac[th];
                memcpy(dst->huffval, seg + hpos, (size_t)total);
                hpos += (size_t)total;
                int code = 0, k = 0;
                for (int l = 1; l <= 16; l++) {
                    if (bits[l] == 0) {
                        dst->maxcode[l] = -1;
                    } else {
                        dst->valptr[l] = k - code;
                        code += bits[l];
                        dst->maxcode[l] = code - 1;
                        k += bits[l];
                    }
                    code <<= 1;
                }
                dst->valid = true;
            }
        } else if (mk == 0xDDu) { // DRI
            if (pay >= 2) dri = (int)rd_be16(seg);
        } else if (mk == 0xC0u || mk == 0xC1u) { // SOF0 / SOF1
            if (pay < 6 || seg[0] != 8) { vis_set_err(err, err_cap, "unsupported JPEG precision"); return false; }
            h = (int)rd_be16(seg + 1);
            w = (int)rd_be16(seg + 3);
            n_comp = seg[5];
            if ((n_comp != 1 && n_comp != 3) || pay < 6u + (size_t)n_comp * 3u) {
                vis_set_err(err, err_cap, "unsupported JPEG components %d", n_comp);
                return false;
            }
            for (int c = 0; c < n_comp; c++) {
                comp[c].id = seg[6 + c * 3];
                comp[c].h  = seg[6 + c * 3 + 1] >> 4;
                comp[c].v  = seg[6 + c * 3 + 1] & 0x0F;
                comp[c].tq = seg[6 + c * 3 + 2];
                if (comp[c].h < 1 || comp[c].h > 2 || comp[c].v < 1 || comp[c].v > 2 || comp[c].tq >= 4) {
                    vis_set_err(err, err_cap, "unsupported JPEG sampling factor");
                    return false;
                }
            }
            got_sof = true;
        } else if (mk == 0xC2u) {
            vis_set_err(err, err_cap, "progressive JPEG (SOF2) not supported; convert to baseline JPEG or PNG");
            return false;
        } else if (mk == 0xDAu) { // SOS
            if (!got_sof || pay < 1u + (size_t)n_comp * 2u) {
                vis_set_err(err, err_cap, "invalid JPEG SOS");
                return false;
            }
            int ns = seg[0];
            if (ns != n_comp) {
                vis_set_err(err, err_cap, "multi-scan JPEG not supported");
                return false;
            }
            for (int s = 0; s < ns; s++) {
                int cid = seg[1 + s * 2];
                uint8_t tdta = seg[1 + s * 2 + 1];
                int cidx = -1;
                for (int c = 0; c < n_comp; c++) if (comp[c].id == cid) cidx = c;
                if (cidx < 0) { vis_set_err(err, err_cap, "unknown JPEG SOS component"); return false; }
                comp[cidx].td = tdta >> 4;
                comp[cidx].ta = tdta & 0x0F;
                if (comp[cidx].td >= 4 || comp[cidx].ta >= 4 ||
                    !hdc[comp[cidx].td].valid || !hac[comp[cidx].ta].valid || !qvalid[comp[cidx].tq]) {
                    vis_set_err(err, err_cap, "missing JPEG Huffman/quant table");
                    return false;
                }
            }

            int hmax = 1, vmax = 1;
            for (int c = 0; c < n_comp; c++) {
                if (comp[c].h > hmax) hmax = comp[c].h;
                if (comp[c].v > vmax) vmax = comp[c].v;
                comp[c].dc_pred = 0;
            }
            int mcu_w = hmax * 8, mcu_h = vmax * 8;
            int mcus_x = (w + mcu_w - 1) / mcu_w;
            int mcus_y = (h + mcu_h - 1) / mcu_h;

            if (!vis_alloc_rgba(w, h, false, out, err, err_cap)) return false;

            vis_jpg_bits jb = { buf, len, pos, 0, 0, false };
            int mcu_cnt = 0;
            uint8_t plane[3][16 * 16];

            for (int my = 0; my < mcus_y; my++) {
                for (int mx = 0; mx < mcus_x; mx++) {
                    if (dri > 0 && mcu_cnt > 0 && (mcu_cnt % dri) == 0) {
                        jb.bitbuf = 0;
                        jb.bitcnt = 0;
                        jb.hit_marker = false;
                        while (jb.pos + 1 < jb.len && jb.src[jb.pos] == 0xFFu) {
                            uint8_t rmk = jb.src[jb.pos + 1];
                            jb.pos += 2;
                            if (rmk >= 0xD0u && rmk <= 0xD7u) break;
                        }
                        for (int c = 0; c < n_comp; c++) comp[c].dc_pred = 0;
                    }
                    mcu_cnt++;

                    for (int c = 0; c < n_comp; c++) {
                        int cw = comp[c].h * 8;
                        for (int bv = 0; bv < comp[c].v; bv++) {
                            for (int bh = 0; bh < comp[c].h; bh++) {
                                float coeff[64];
                                memset(coeff, 0, sizeof coeff);
                                int t = vis_jpg_decode_sym(&jb, &hdc[comp[c].td]);
                                if (t < 0) { runner_vision_image_free(out); vis_set_err(err, err_cap, "corrupt JPEG DC"); return false; }
                                int diff = 0;
                                if (t > 0) {
                                    int bits = vis_jpg_read_bits(&jb, t);
                                    if (bits < 0) { runner_vision_image_free(out); vis_set_err(err, err_cap, "truncated JPEG DC"); return false; }
                                    diff = vis_jpg_extend(bits, t);
                                }
                                comp[c].dc_pred += diff;
                                coeff[0] = (float)comp[c].dc_pred * qtab[comp[c].tq][0];

                                int k = 1;
                                while (k < 64) {
                                    int rs = vis_jpg_decode_sym(&jb, &hac[comp[c].ta]);
                                    if (rs < 0) { runner_vision_image_free(out); vis_set_err(err, err_cap, "corrupt JPEG AC"); return false; }
                                    int r = rs >> 4, s = rs & 0x0F;
                                    if (s == 0) {
                                        if (r == 15) { k += 16; continue; }
                                        break;
                                    }
                                    k += r;
                                    if (k >= 64) { runner_vision_image_free(out); vis_set_err(err, err_cap, "JPEG AC overrun"); return false; }
                                    int abits = vis_jpg_read_bits(&jb, s);
                                    if (abits < 0) { runner_vision_image_free(out); vis_set_err(err, err_cap, "truncated JPEG AC"); return false; }
                                    int aval = vis_jpg_extend(abits, s);
                                    coeff[zigzag[k]] = (float)aval * qtab[comp[c].tq][zigzag[k]];
                                    k++;
                                }
                                vis_idct_8x8(coeff, plane[c] + (bv * 8) * cw + (bh * 8), cw);
                            }
                        }
                    }

                    for (int py = 0; py < mcu_h; py++) {
                        int iy = my * mcu_h + py;
                        if (iy >= h) break;
                        uint8_t *dr = out->rgba + (size_t)iy * (size_t)w * 4u;
                        for (int px = 0; px < mcu_w; px++) {
                            int ix = mx * mcu_w + px;
                            if (ix >= w) break;
                            if (n_comp == 1) {
                                uint8_t yv = plane[0][py * 8 + px];
                                dr[ix * 4 + 0] = dr[ix * 4 + 1] = dr[ix * 4 + 2] = yv;
                                dr[ix * 4 + 3] = 255;
                            } else {
                                float yv  = (float)plane[0][(py * comp[0].v / vmax) * (comp[0].h * 8) + (px * comp[0].h / hmax)];
                                float cbv = (float)plane[1][(py * comp[1].v / vmax) * (comp[1].h * 8) + (px * comp[1].h / hmax)] - 128.0f;
                                float crv = (float)plane[2][(py * comp[2].v / vmax) * (comp[2].h * 8) + (px * comp[2].h / hmax)] - 128.0f;
                                int rv = (int)floorf(yv + 1.402f * crv + 0.5f);
                                int gv = (int)floorf(yv - 0.344136f * cbv - 0.714136f * crv + 0.5f);
                                int bv = (int)floorf(yv + 1.772f * cbv + 0.5f);
                                dr[ix * 4 + 0] = (uint8_t)(rv < 0 ? 0 : rv > 255 ? 255 : rv);
                                dr[ix * 4 + 1] = (uint8_t)(gv < 0 ? 0 : gv > 255 ? 255 : gv);
                                dr[ix * 4 + 2] = (uint8_t)(bv < 0 ? 0 : bv > 255 ? 255 : bv);
                                dr[ix * 4 + 3] = 255;
                            }
                        }
                    }
                }
            }
            return true;
        }
    }
    vis_set_err(err, err_cap, "missing JPEG SOS scan");
    return false;
}

bool runner_vision_decode_image_bytes(const uint8_t *bytes, size_t len,
                                      runner_vision_image *out, char *err, size_t err_cap) {
    if (!out) return false;
    memset(out, 0, sizeof *out);
    if (!bytes || len < 4) {
        vis_set_err(err, err_cap, "empty or truncated image buffer");
        return false;
    }
    if (len > 5 && !memcmp(bytes, "data:", 5)) {
        const char *comma = memchr(bytes, ',', len);
        if (!comma) {
            vis_set_err(err, err_cap, "malformed data: URI (missing comma)");
            return false;
        }
        size_t hdr_len = (size_t)(comma - (const char *)bytes);
        bool is_b64 = false;
        for (size_t i = 0; i + 7 <= hdr_len; i++) {
            if (!memcmp(bytes + i, ";base64", 7)) { is_b64 = true; break; }
        }
        if (!is_b64) {
            vis_set_err(err, err_cap, "data: image URI must be ;base64 encoded");
            return false;
        }
        uint8_t *dec = NULL;
        size_t dec_len = 0;
        if (!vis_b64_decode(comma + 1, len - hdr_len - 1, &dec, &dec_len)) {
            vis_set_err(err, err_cap, "invalid base64 payload in data: image URI");
            return false;
        }
        bool ok = runner_vision_decode_image_bytes(dec, dec_len, out, err, err_cap);
        free(dec);
        return ok;
    }

    if (len >= 8 && !memcmp(bytes, "\x89PNG\r\n\x1a\n", 8))
        return vis_decode_png(bytes, len, out, err, err_cap);
    if (len >= 3 && bytes[0] == 0xFFu && bytes[1] == 0xD8u)
        return vis_decode_jpeg(bytes, len, out, err, err_cap);
    if (len >= 7 && bytes[0] == 'P' && (bytes[1] == '5' || bytes[1] == '6'))
        return vis_decode_pnm(bytes, len, out, err, err_cap);
    if (len >= 54 && bytes[0] == 'B' && bytes[1] == 'M')
        return vis_decode_bmp(bytes, len, out, err, err_cap);

    vis_set_err(err, err_cap, "unrecognized image format (expected PNG, JPEG, PPM/PGM, BMP, or data:image/...;base64)");
    return false;
}

bool runner_vision_decode_image_file(const char *path_or_data_uri,
                                     runner_vision_image *out, char *err, size_t err_cap) {
    if (!path_or_data_uri || !*path_or_data_uri) {
        vis_set_err(err, err_cap, "empty image path");
        return false;
    }
    if (!strncmp(path_or_data_uri, "data:", 5))
        return runner_vision_decode_image_bytes((const uint8_t *)path_or_data_uri,
                                                strlen(path_or_data_uri), out, err, err_cap);
    if (!strncmp(path_or_data_uri, "http://", 7) || !strncmp(path_or_data_uri, "https://", 8)) {
        vis_set_err(err, err_cap, "remote http(s) image URLs are not fetched; use a local file path or data:image/...;base64,... URI");
        return false;
    }
    if (!strncmp(path_or_data_uri, "file://", 7)) path_or_data_uri += 7;
    FILE *f = plat_fopen(path_or_data_uri, "rb");
    if (!f) {
        vis_set_err(err, err_cap, "cannot open image '%s': %s", path_or_data_uri, strerror(errno));
        return false;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        vis_set_err(err, err_cap, "cannot seek image '%s'", path_or_data_uri);
        return false;
    }
    long sz = ftell(f);
    if (sz <= 0 || sz > 268435456L || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        vis_set_err(err, err_cap, "invalid image file size on '%s'", path_or_data_uri);
        return false;
    }
    uint8_t *buf = malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        vis_set_err(err, err_cap, "out of memory reading '%s'", path_or_data_uri);
        return false;
    }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (n != (size_t)sz) {
        free(buf);
        vis_set_err(err, err_cap, "short read on '%s'", path_or_data_uri);
        return false;
    }
    bool ok = runner_vision_decode_image_bytes(buf, n, out, err, err_cap);
    free(buf);
    return ok;
}

void runner_vision_image_free(runner_vision_image *img) {
    if (!img) return;
    free(img->rgba);
    memset(img, 0, sizeof *img);
}

void runner_vision_embed_free(runner_vision_embed *emb) {
    if (!emb) return;
    free(emb->data);
    memset(emb, 0, sizeof *emb);
}

// ============================================================================
// 2. GGUF mmproj Loader & Validator
// ============================================================================

static void vis_read_arr_f32_3(gguf_file *g, const char *key, float out[3], float dflt) {
    out[0] = out[1] = out[2] = dflt;
    gguf_kv *kv = gguf_get(g, key);
    if (kv && kv->type == GGUF_T_ARR && kv->arr_type == GGUF_T_F32 && kv->arr_n >= 3 && kv->arr_raw) {
        memcpy(out, kv->arr_raw, 3 * sizeof(float));
    }
}

runner_vision_model *runner_vision_load(const char *mmproj_path, int n_threads,
                                        bool use_gpu, char *err, size_t err_cap) {
    f16_init();
    if (!mmproj_path || !*mmproj_path) {
        vis_set_err(err, err_cap, "empty --mmproj path");
        return NULL;
    }
    runner_vision_model *vm = calloc(1, sizeof *vm);
    if (!vm) {
        vis_set_err(err, err_cap, "out of memory allocating vision model");
        return NULL;
    }
    vm->load_id = atomic_fetch_add_explicit(&g_vis_load_id, 1, memory_order_relaxed);
    if (pthread_mutex_init(&vm->gpu_mu, NULL) == 0) vm->gpu_mu_init = true;
    if (pthread_mutex_init(&vm->cache_mu, NULL) == 0) vm->cache_mu_init = true;
    if (!gguf_open(&vm->gf, mmproj_path)) {
        vis_set_err(err, err_cap, "cannot open mmproj GGUF '%s'", mmproj_path);
        runner_vision_free(vm);
        return NULL;
    }

    const char *arch = gguf_get_str(&vm->gf, "general.architecture", "");
    if (strcmp(arch, "clip") != 0) {
        vis_set_err(err, err_cap, "mmproj '%s' has architecture '%s' (expected 'clip')", mmproj_path, arch);
        runner_vision_free(vm);
        return NULL;
    }
    const char *ptype = gguf_get_str(&vm->gf, "clip.vision.projector_type", NULL);
    if (!ptype || !*ptype) ptype = gguf_get_str(&vm->gf, "clip.projector_type", "");
    snprintf(vm->proj_type, sizeof vm->proj_type, "%s", ptype);

    if (!strcmp(ptype, "inkling2v"))            vm->kind = RUNNER_VIS_INKLING2V;
    else if (!strcmp(ptype, "qwen3vl_merger"))  vm->kind = RUNNER_VIS_QWEN3VL;
    else if (!strcmp(ptype, "pixtral"))         vm->kind = RUNNER_VIS_PIXTRAL;
    else if (!strcmp(ptype, "muse-glimmer-1.5"))vm->kind = RUNNER_VIS_MUSE15;
    else if (!strcmp(ptype, "kimi-k3"))         vm->kind = RUNNER_VIS_KIMI_K3;
    else {
        vis_set_err(err, err_cap, "unsupported mmproj projector_type '%s'", ptype);
        runner_vision_free(vm);
        return NULL;
    }

    // Refuse deepstack visual-residual projectors explicitly rather than silently dropping intermediate injections.
    {
        bool has_ds = false;
        gguf_kv *dskv = gguf_get(&vm->gf, "clip.vision.is_deepstack_layers");
        if (dskv && dskv->type == GGUF_T_ARR && dskv->arr_raw && dskv->arr_n > 0) {
            size_t esz = (dskv->arr_type == GGUF_T_BOOL || dskv->arr_type == GGUF_T_I8 || dskv->arr_type == GGUF_T_U8) ? 1
                       : (dskv->arr_type == GGUF_T_I32 || dskv->arr_type == GGUF_T_U32) ? 4 : 0;
            const uint8_t *raw = (const uint8_t *)dskv->arr_raw;
            for (uint64_t k = 0; k < dskv->arr_n * esz; k++) {
                if (raw[k] != 0) { has_ds = true; break; }
            }
        }
        for (uint64_t ti = 0; !has_ds && ti < vm->gf.n_tensors; ti++) {
            if (strstr(vm->gf.tensors[ti].name, "deepstack") != NULL) has_ds = true;
        }
        if (has_ds) {
            vis_set_err(err, err_cap,
                        "mmproj '%s' declares deepstack visual residual layers, which Runner does not implement",
                        mmproj_path);
            runner_vision_free(vm);
            return NULL;
        }
    }

    vm->n_layers      = (int)gguf_get_u32(&vm->gf, "clip.vision.block_count", 0);
    vm->n_embd        = (int)gguf_get_u32(&vm->gf, "clip.vision.embedding_length", 0);
    vm->qkv_dim       = (int)gguf_get_u32(&vm->gf, "clip.vision.attention.qkv_length", (uint32_t)vm->n_embd);
    vm->n_heads       = (int)gguf_get_u32(&vm->gf, "clip.vision.attention.head_count", 0);
    vm->n_ff          = (int)gguf_get_u32(&vm->gf, "clip.vision.feed_forward_length", 0);
    vm->proj_dim      = (int)gguf_get_u32(&vm->gf, "clip.vision.projection_dim", 0);
    vm->patch_size    = (int)gguf_get_u32(&vm->gf, "clip.vision.patch_size", 14);
    vm->image_size    = (int)gguf_get_u32(&vm->gf, "clip.vision.image_size", 1024);
    vm->spatial_merge = (int)gguf_get_u32(&vm->gf, "clip.vision.spatial_merge_size", 2);
    vm->ln_eps        = gguf_get_f32(&vm->gf, "clip.vision.attention.layer_norm_epsilon",
                                     vm->kind == RUNNER_VIS_KIMI_K3 ? FLT_EPSILON
                                     : (vm->kind == RUNNER_VIS_QWEN3VL ? 1e-6f : 1e-5f));
    vm->proj_ln_eps   = gguf_get_f32(&vm->gf, "clip.vision.projector_layer_norm_epsilon", 1e-5f);
    vm->rope_theta    = gguf_get_f32(&vm->gf, "clip.vision.rope_freq_base", 10000.0f);
    vm->use_rms_norm  = (vm->kind == RUNNER_VIS_PIXTRAL) ||
                        (vm->kind == RUNNER_VIS_KIMI_K3) ||
                        gguf_get_bool(&vm->gf, "clip.vision.use_rms_norm", false);
    vm->n_threads     = n_threads > 0 ? n_threads : 4;

    vm->head_dim = (vm->n_heads > 0) ? (vm->qkv_dim / vm->n_heads) : 0;
    if (vm->n_layers <= 0 || vm->n_layers > RUNNER_VISION_MAX_BLOCKS ||
        vm->n_embd <= 0 || vm->qkv_dim <= 0 || vm->n_heads <= 0 ||
        (vm->qkv_dim % vm->n_heads) != 0 ||
        (vm->kind == RUNNER_VIS_KIMI_K3 && (vm->head_dim % 4) != 0) ||
        vm->n_ff <= 0 || vm->proj_dim <= 0 || vm->patch_size <= 0 || vm->spatial_merge <= 0) {
        vis_set_err(err, err_cap, "invalid vision dimensions in '%s'", mmproj_path);
        runner_vision_free(vm);
        return NULL;
    }
    vis_read_arr_f32_3(&vm->gf, "clip.vision.image_mean", vm->image_mean, 0.5f);
    vis_read_arr_f32_3(&vm->gf, "clip.vision.image_std",  vm->image_std,  0.5f);

    vm->class_embd         = gguf_find_tensor(&vm->gf, "v.class_embd");
    vm->class_pos_embd     = gguf_find_tensor(&vm->gf, "v.class_position_embd.weight");
    vm->has_cls            = (vm->class_embd != NULL);
    vm->patch_embd_w       = gguf_find_tensor(&vm->gf, "v.patch_embd.weight");
    vm->patch_embd_w1      = gguf_find_tensor(&vm->gf, "v.patch_embd.weight.1");
    vm->patch_embd_b       = gguf_find_tensor(&vm->gf, "v.patch_embd.bias");
    vm->pos_embd_w         = gguf_find_tensor(&vm->gf, "v.position_embd.weight");
    vm->pre_ln_w           = gguf_find_tensor(&vm->gf, "v.pre_ln.weight");
    vm->pre_ln_b           = gguf_find_tensor(&vm->gf, "v.pre_ln.bias");
    vm->post_ln_w          = gguf_find_tensor(&vm->gf, "v.post_ln.weight");
    vm->post_ln_b          = gguf_find_tensor(&vm->gf, "v.post_ln.bias");
    vm->mm_input_norm_w    = gguf_find_tensor(&vm->gf, "mm.input_norm.weight");
    vm->mm_patch_merger_w  = gguf_find_tensor(&vm->gf, "mm.patch_merger.weight");
    vm->mm0_w              = gguf_find_tensor(&vm->gf, "mm.0.weight");
    vm->mm0_b              = gguf_find_tensor(&vm->gf, "mm.0.bias");
    vm->mm1_w              = gguf_find_tensor(&vm->gf, "mm.1.weight");
    vm->mm1_b              = gguf_find_tensor(&vm->gf, "mm.1.bias");
    vm->mm2_w              = gguf_find_tensor(&vm->gf, "mm.2.weight");
    vm->mm2_b              = gguf_find_tensor(&vm->gf, "mm.2.bias");
    vm->mm_post_norm_w     = gguf_find_tensor(&vm->gf, "mm.post_norm.weight");

    if (!vm->patch_embd_w || !vm->mm2_w ||
        (vm->kind == RUNNER_VIS_KIMI_K3 &&
         (!vm->pos_embd_w || !vm->post_ln_w || !vm->mm0_w || !vm->mm_post_norm_w))) {
        vis_set_err(err, err_cap, "missing required patch/projector tensor in '%s'", mmproj_path);
        runner_vision_free(vm);
        return NULL;
    }
    if (vm->kind == RUNNER_VIS_KIMI_K3) {
        uint64_t mdim = (uint64_t)vm->n_embd * (uint64_t)vm->spatial_merge * (uint64_t)vm->spatial_merge;
        uint64_t n_pos = vm->pos_embd_w->n_dims >= 2 ? vm->pos_embd_w->ne[1] : 0;
        uint64_t pside = (uint64_t)llround(sqrt((double)n_pos));
        uint64_t h0 = vm->mm0_w->n_dims == 2 ? vm->mm0_w->ne[1] : 0;
        bool p_ok = (vm->patch_embd_w->n_dims == 4 &&
                     vm->patch_embd_w->ne[0] == (uint64_t)vm->patch_size &&
                     vm->patch_embd_w->ne[1] == (uint64_t)vm->patch_size &&
                     vm->patch_embd_w->ne[2] == 3ULL &&
                     vm->patch_embd_w->ne[3] == (uint64_t)vm->n_embd) ||
                    (vm->patch_embd_w->n_dims == 2 &&
                     vm->patch_embd_w->ne[0] == 3ULL * (uint64_t)vm->patch_size * (uint64_t)vm->patch_size &&
                     vm->patch_embd_w->ne[1] == (uint64_t)vm->n_embd);
        if (!p_ok ||
            vm->pos_embd_w->n_dims != 2 || vm->pos_embd_w->ne[0] != (uint64_t)vm->n_embd ||
            pside == 0 || pside * pside != n_pos ||
            vm->post_ln_w->n_dims != 1 || vm->post_ln_w->ne[0] != (uint64_t)vm->n_embd ||
            vm->mm0_w->n_dims != 2 || vm->mm0_w->ne[0] != mdim || h0 == 0 ||
            vm->mm2_w->n_dims != 2 || vm->mm2_w->ne[0] != h0 || vm->mm2_w->ne[1] != (uint64_t)vm->proj_dim ||
            vm->mm_post_norm_w->n_dims != 1 || vm->mm_post_norm_w->ne[0] != (uint64_t)vm->proj_dim) {
            vis_set_err(err, err_cap, "invalid Kimi-K3 patch/projector tensor shape in '%s'", mmproj_path);
            runner_vision_free(vm);
            return NULL;
        }
    }

    for (int b = 0; b < vm->n_layers; b++) {
        runner_vision_block *blk = &vm->blocks[b];
        char name[96];
        #define FIND_B(field, suf) do { \
            snprintf(name, sizeof name, "v.blk.%d.%s", b, (suf)); \
            blk->field = gguf_find_tensor(&vm->gf, name); \
        } while (0)
        FIND_B(ln1_w, "ln1.weight");       FIND_B(ln1_b, "ln1.bias");
        FIND_B(ln2_w, "ln2.weight");       FIND_B(ln2_b, "ln2.bias");
        FIND_B(ls1_w, "ls1.weight");       FIND_B(ls2_w, "ls2.weight");
        FIND_B(attn_qkv_w, "attn_qkv.weight"); FIND_B(attn_qkv_b, "attn_qkv.bias");
        FIND_B(attn_q_w, "attn_q.weight"); FIND_B(attn_q_b, "attn_q.bias");
        FIND_B(attn_k_w, "attn_k.weight"); FIND_B(attn_k_b, "attn_k.bias");
        FIND_B(attn_v_w, "attn_v.weight"); FIND_B(attn_v_b, "attn_v.bias");
        FIND_B(attn_out_w, "attn_out.weight"); FIND_B(attn_out_b, "attn_out.bias");
        FIND_B(ffn_gate_w, "ffn_gate.weight"); FIND_B(ffn_gate_b, "ffn_gate.bias");
        FIND_B(ffn_up_w, "ffn_up.weight");     FIND_B(ffn_up_b, "ffn_up.bias");
        FIND_B(ffn_down_w, "ffn_down.weight"); FIND_B(ffn_down_b, "ffn_down.bias");
        #undef FIND_B
        bool attn_ok = (blk->attn_qkv_w != NULL) ||
                       (blk->attn_q_w && blk->attn_k_w && blk->attn_v_w);
        if (!blk->ln1_w || !blk->ln2_w || !attn_ok || !blk->attn_out_w ||
            !blk->ffn_up_w || !blk->ffn_down_w) {
            vis_set_err(err, err_cap, "incomplete vision block %d in '%s'", b, mmproj_path);
            runner_vision_free(vm);
            return NULL;
        }
        if (vm->kind == RUNNER_VIS_KIMI_K3) {
            uint64_t D = (uint64_t)vm->n_embd, QD = (uint64_t)vm->qkv_dim, FF = (uint64_t)vm->n_ff;
            bool qkv_shape_ok = blk->attn_qkv_w
                ? (blk->attn_qkv_w->n_dims == 2 && blk->attn_qkv_w->ne[0] == D && blk->attn_qkv_w->ne[1] == 3ULL * QD)
                : (blk->attn_q_w->n_dims == 2 && blk->attn_q_w->ne[0] == D && blk->attn_q_w->ne[1] == QD &&
                   blk->attn_k_w->n_dims == 2 && blk->attn_k_w->ne[0] == D && blk->attn_k_w->ne[1] == QD &&
                   blk->attn_v_w->n_dims == 2 && blk->attn_v_w->ne[0] == D && blk->attn_v_w->ne[1] == QD);
            if (!qkv_shape_ok ||
                blk->ln1_w->n_dims != 1 || blk->ln1_w->ne[0] != D ||
                blk->ln2_w->n_dims != 1 || blk->ln2_w->ne[0] != D ||
                blk->attn_out_w->n_dims != 2 || blk->attn_out_w->ne[0] != QD || blk->attn_out_w->ne[1] != D ||
                blk->ffn_up_w->n_dims != 2 || blk->ffn_up_w->ne[0] != D || blk->ffn_up_w->ne[1] != FF ||
                blk->ffn_down_w->n_dims != 2 || blk->ffn_down_w->ne[0] != FF || blk->ffn_down_w->ne[1] != D) {
                vis_set_err(err, err_cap, "invalid Kimi-K3 tensor shape in vision block %d of '%s'", b, mmproj_path);
                runner_vision_free(vm);
                return NULL;
            }
        }
    }

    if (use_gpu) {
        vm->gpu = gpu_vision_init(vm);
    }
    return vm;
}

bool runner_vision_bind_gpu(runner_vision_model *vm) {
    if (!vm) return false;
    if (!vm->gpu) vm->gpu = gpu_vision_init(vm);
    return vm->gpu != NULL;
}

bool runner_vision_arch_compatible(const char *model_arch, const runner_vision_model *vm) {
    if (!model_arch || !*model_arch || !vm) return false;
    switch (vm->kind) {
    case RUNNER_VIS_INKLING2V:
        return strcmp(model_arch, "inkling2_loop") == 0;
    case RUNNER_VIS_QWEN3VL:
        return strcmp(model_arch, "qwen4exp") == 0;
    case RUNNER_VIS_PIXTRAL:
        return strcmp(model_arch, "nemochonk") == 0 || strcmp(model_arch, "mistral3") == 0;
    case RUNNER_VIS_MUSE15:
        return strcmp(model_arch, "muse-glimmer") == 0;
    case RUNNER_VIS_KIMI_K3:
        return strcmp(model_arch, "kimi") == 0;
    default:
        return false;
    }
}

void runner_vision_cache_clear(runner_vision_model *vm) {
    if (!vm) return;
    if (vm->cache_mu_init) pthread_mutex_lock(&vm->cache_mu);
    vis_embed_cache_entry *cur = vm->cache_head;
    while (cur) {
        vis_embed_cache_entry *nxt = cur->next;
        runner_vision_embed_free(&cur->emb);
        free(cur);
        cur = nxt;
    }
    vm->cache_head = vm->cache_tail = NULL;
    vm->cache_bytes = 0;
    if (vm->cache_mu_init) pthread_mutex_unlock(&vm->cache_mu);
}

void runner_vision_cache_stats(runner_vision_model *vm, uint64_t *hits,
                               uint64_t *misses, size_t *bytes) {
    if (!vm) {
        if (hits) *hits = 0;
        if (misses) *misses = 0;
        if (bytes) *bytes = 0;
        return;
    }
    if (vm->cache_mu_init) pthread_mutex_lock(&vm->cache_mu);
    if (hits) *hits = vm->cache_hits;
    if (misses) *misses = vm->cache_misses;
    if (bytes) *bytes = vm->cache_bytes;
    if (vm->cache_mu_init) pthread_mutex_unlock(&vm->cache_mu);
}

void runner_vision_free(runner_vision_model *vm) {
    if (!vm) return;
    runner_vision_cache_clear(vm);
    runner_vision_lora_clear(vm);
    free(vm->lora);
    vm->lora = NULL;
    if (vm->gpu) gpu_vision_free(vm->gpu);
    if (vm->gpu_mu_init) {
        pthread_mutex_destroy(&vm->gpu_mu);
        vm->gpu_mu_init = false;
    }
    if (vm->cache_mu_init) {
        pthread_mutex_destroy(&vm->cache_mu);
        vm->cache_mu_init = false;
    }
    gguf_close(&vm->gf);
    free(vm);
}

// ============================================================================
// 3. Publisher-Exact Preprocessors (Antialiased Bicubic + Family Rules)
// ============================================================================

static double vis_bicubic_weight(double d) {
    const double a = -0.5; // Catmull-Rom / PyTorch F.interpolate bicubic antialias
    if (d < 0.0) d = -d;
    if (d < 1.0) return ((a + 2.0) * d - (a + 3.0)) * d * d + 1.0;
    if (d < 2.0) return ((a * d - 5.0 * a) * d + 8.0 * a) * d - 4.0 * a;
    return 0.0;
}

static float *vis_resize_bicubic_aa_rgb(const uint8_t *rgba, int in_h, int in_w,
                                        int out_h, int out_w) {
    float *dst = malloc((size_t)3 * (size_t)out_h * (size_t)out_w * sizeof(float));
    if (!dst) return NULL;
    if (in_h == out_h && in_w == out_w) {
        size_t hw = (size_t)out_h * (size_t)out_w;
        for (size_t i = 0; i < hw; i++) {
            dst[0 * hw + i] = (float)rgba[i * 4 + 0];
            dst[1 * hw + i] = (float)rgba[i * 4 + 1];
            dst[2 * hw + i] = (float)rgba[i * 4 + 2];
        }
        return dst;
    }

    float *tmp = malloc((size_t)3 * (size_t)in_h * (size_t)out_w * sizeof(float));
    if (!tmp) { free(dst); return NULL; }

    // Pass 1: horizontal (in_w -> out_w)
    double sx = (double)in_w / (double)out_w;
    double supp_x = (sx > 1.0) ? 2.0 * sx : 2.0;
    double inv_sx = (sx > 1.0) ? 1.0 / sx : 1.0;
    for (int ox = 0; ox < out_w; ox++) {
        double cx = ((double)ox + 0.5) * sx - 0.5;
        int x0 = (int)floor(cx - supp_x);
        int x1 = (int)ceil(cx + supp_x);
        if (x0 < 0) x0 = 0;
        if (x1 >= in_w) x1 = in_w - 1;
        double wsum = 0.0;
        for (int ix = x0; ix <= x1; ix++) wsum += vis_bicubic_weight(((double)ix - cx) * inv_sx);
        double inv_w = (wsum > 0.0) ? 1.0 / wsum : 0.0;
        for (int iy = 0; iy < in_h; iy++) {
            double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
            const uint8_t *row = rgba + (size_t)iy * (size_t)in_w * 4u;
            for (int ix = x0; ix <= x1; ix++) {
                double wt = vis_bicubic_weight(((double)ix - cx) * inv_sx) * inv_w;
                acc0 += wt * (double)row[ix * 4 + 0];
                acc1 += wt * (double)row[ix * 4 + 1];
                acc2 += wt * (double)row[ix * 4 + 2];
            }
            size_t tidx = (size_t)iy * (size_t)out_w + (size_t)ox;
            size_t plane = (size_t)in_h * (size_t)out_w;
            tmp[0 * plane + tidx] = (float)acc0;
            tmp[1 * plane + tidx] = (float)acc1;
            tmp[2 * plane + tidx] = (float)acc2;
        }
    }

    // Pass 2: vertical (in_h -> out_h) with [0, 255] clamp
    double sy = (double)in_h / (double)out_h;
    double supp_y = (sy > 1.0) ? 2.0 * sy : 2.0;
    double inv_sy = (sy > 1.0) ? 1.0 / sy : 1.0;
    size_t in_plane = (size_t)in_h * (size_t)out_w;
    size_t out_plane = (size_t)out_h * (size_t)out_w;
    for (int oy = 0; oy < out_h; oy++) {
        double cy = ((double)oy + 0.5) * sy - 0.5;
        int y0 = (int)floor(cy - supp_y);
        int y1 = (int)ceil(cy + supp_y);
        if (y0 < 0) y0 = 0;
        if (y1 >= in_h) y1 = in_h - 1;
        double wsum = 0.0;
        for (int iy = y0; iy <= y1; iy++) wsum += vis_bicubic_weight(((double)iy - cy) * inv_sy);
        double inv_w = (wsum > 0.0) ? 1.0 / wsum : 0.0;
        for (int c = 0; c < 3; c++) {
            const float *src_c = tmp + (size_t)c * in_plane;
            float *dst_row = dst + (size_t)c * out_plane + (size_t)oy * (size_t)out_w;
            for (int ox = 0; ox < out_w; ox++) {
                double acc = 0.0;
                for (int iy = y0; iy <= y1; iy++) {
                    double wt = vis_bicubic_weight(((double)iy - cy) * inv_sy) * inv_w;
                    acc += wt * (double)src_c[(size_t)iy * (size_t)out_w + (size_t)ox];
                }
                if (acc < 0.0) acc = 0.0;
                if (acc > 255.0) acc = 255.0;
                dst_row[ox] = (float)acc;
            }
        }
    }
    free(tmp);
    return dst;
}

static void vis_qwen_smart_resize(int h, int w, int factor, int min_px, int max_px,
                                  int *out_h, int *out_w) {
    int hb = (int)(round((double)h / (double)factor)) * factor;
    int wb = (int)(round((double)w / (double)factor)) * factor;
    if (hb < factor) hb = factor;
    if (wb < factor) wb = factor;
    if ((int64_t)hb * (int64_t)wb > (int64_t)max_px) {
        double beta = sqrt(((double)h * (double)w) / (double)max_px);
        hb = (int)floor((double)h / beta / (double)factor) * factor;
        wb = (int)floor((double)w / beta / (double)factor) * factor;
        if (hb < factor) hb = factor;
        if (wb < factor) wb = factor;
    } else if ((int64_t)hb * (int64_t)wb < (int64_t)min_px) {
        double beta = sqrt((double)min_px / ((double)h * (double)w));
        hb = (int)ceil((double)h * beta / (double)factor) * factor;
        wb = (int)ceil((double)w * beta / (double)factor) * factor;
    }
    *out_h = hb;
    *out_w = wb;
}

static void vis_muse_smart_resize(int h, int w, int unit, int max_tokens, int *out_h, int *out_w) {
    double ih = (double)h / (double)unit;
    double iw = (double)w / (double)unit;
    double ratio = (ih > 0.0) ? (iw / ih) : 1.0;
    if (ih * iw > (double)max_tokens) {
        ih = sqrt((double)max_tokens / ratio);
        iw = ih * ratio;
    }
    int hs[2] = { (int)floor(ih), (int)ceil(ih) };
    int ws[2] = { (int)floor(iw), (int)ceil(iw) };
    int best_ph = 0, best_pw = 0;
    double best_err = 1e30;
    double target_ar = (double)h / (double)w;
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            int ph = hs[i], pw = ws[j];
            if (ph >= 1 && pw >= 1 && ph * pw <= max_tokens) {
                double ar_err = fabs((double)ph / (double)pw - target_ar);
                if (ar_err < best_err) {
                    best_err = ar_err;
                    best_ph = ph;
                    best_pw = pw;
                }
            }
        }
    }
    if (best_ph <= 0 || best_pw <= 0) {
        best_ph = (int)round(ih);
        best_pw = (int)round(iw);
        if (best_ph < 1) best_ph = 1;
        if (best_pw < 1) best_pw = 1;
    }
    *out_h = best_ph * unit;
    *out_w = best_pw * unit;
}

// Kimi-K3 / Kimi-K3.1-Pro NaViT resize + right/bottom pad rule (media_utils.py navit_resize_image):
//   in_patch_limit = 65536, patch_limit_on_one_side = 512, factor = patch_size * spatial_merge.
static void vis_kimi_navit_geometry(int h, int w, int patch_size, int merge_size,
                                    int *new_h_out, int *new_w_out,
                                    int *pad_h_out, int *pad_w_out) {
    const int in_patch_limit = 65536;
    const int side_limit     = 512;
    const int max_px_side    = side_limit * patch_size;
    double pw = (double)(w / patch_size);
    double ph = (double)(h / patch_size);
    if (pw < 1.0) pw = 1.0;
    if (ph < 1.0) ph = 1.0;
    double s1 = sqrt((double)in_patch_limit / (pw * ph));
    double s2 = (double)max_px_side / (double)w;
    double s3 = (double)max_px_side / (double)h;
    double scale = 1.0;
    if (s1 < scale) scale = s1;
    if (s2 < scale) scale = s2;
    if (s3 < scale) scale = s3;
    int nw = (int)((double)w * scale);
    int nh = (int)((double)h * scale);
    if (nw < 1) nw = 1;
    if (nh < 1) nh = 1;
    if (nw > max_px_side) nw = max_px_side;
    if (nh > max_px_side) nh = max_px_side;
    int factor = patch_size * merge_size;
    int pad_h = (factor - (nh % factor)) % factor;
    int pad_w = (factor - (nw % factor)) % factor;
    *new_h_out = nh;
    *new_w_out = nw;
    *pad_h_out = pad_h;
    *pad_w_out = pad_w;
}

// PIL Image.resize(..., Image.Resampling.BICUBIC) RGBA premultiplied-alpha bicubic resizer -> RGBA8
static uint8_t *vis_resize_bicubic_aa_rgba_u8(const uint8_t *rgba, int in_h, int in_w,
                                              int out_h, int out_w, bool had_alpha) {
    size_t hw = (size_t)out_h * (size_t)out_w;
    uint8_t *dst = malloc(hw * 4u);
    if (!dst) return NULL;
    if (in_h == out_h && in_w == out_w) {
        memcpy(dst, rgba, hw * 4u);
        return dst;
    }
    float *tmp = malloc(4u * (size_t)in_h * (size_t)out_w * sizeof(float));
    if (!tmp) { free(dst); return NULL; }

    double sx = (double)in_w / (double)out_w;
    double supp_x = (sx > 1.0) ? 2.0 * sx : 2.0;
    double inv_sx = (sx > 1.0) ? 1.0 / sx : 1.0;
    size_t in_plane = (size_t)in_h * (size_t)out_w;
    for (int ox = 0; ox < out_w; ox++) {
        double cx = ((double)ox + 0.5) * sx - 0.5;
        int x0 = (int)floor(cx - supp_x), x1 = (int)ceil(cx + supp_x);
        if (x0 < 0) x0 = 0;
        if (x1 >= in_w) x1 = in_w - 1;
        double wsum = 0.0;
        for (int ix = x0; ix <= x1; ix++) wsum += vis_bicubic_weight(((double)ix - cx) * inv_sx);
        double inv_w = (wsum > 0.0) ? 1.0 / wsum : 0.0;
        for (int iy = 0; iy < in_h; iy++) {
            double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            const uint8_t *row = rgba + (size_t)iy * (size_t)in_w * 4u;
            for (int ix = x0; ix <= x1; ix++) {
                double wt = vis_bicubic_weight(((double)ix - cx) * inv_sx) * inv_w;
                double a  = had_alpha ? ((double)row[ix * 4 + 3] / 255.0) : 1.0;
                acc0 += wt * (double)row[ix * 4 + 0] * a;
                acc1 += wt * (double)row[ix * 4 + 1] * a;
                acc2 += wt * (double)row[ix * 4 + 2] * a;
                acc3 += wt * (had_alpha ? (double)row[ix * 4 + 3] : 255.0);
            }
            size_t tidx = (size_t)iy * (size_t)out_w + (size_t)ox;
            tmp[0 * in_plane + tidx] = (float)acc0;
            tmp[1 * in_plane + tidx] = (float)acc1;
            tmp[2 * in_plane + tidx] = (float)acc2;
            tmp[3 * in_plane + tidx] = (float)acc3;
        }
    }

    double sy = (double)in_h / (double)out_h;
    double supp_y = (sy > 1.0) ? 2.0 * sy : 2.0;
    double inv_sy = (sy > 1.0) ? 1.0 / sy : 1.0;
    for (int oy = 0; oy < out_h; oy++) {
        double cy = ((double)oy + 0.5) * sy - 0.5;
        int y0 = (int)floor(cy - supp_y), y1 = (int)ceil(cy + supp_y);
        if (y0 < 0) y0 = 0;
        if (y1 >= in_h) y1 = in_h - 1;
        double wsum = 0.0;
        for (int iy = y0; iy <= y1; iy++) wsum += vis_bicubic_weight(((double)iy - cy) * inv_sy);
        double inv_w = (wsum > 0.0) ? 1.0 / wsum : 0.0;
        for (int ox = 0; ox < out_w; ox++) {
            double c[4] = {0.0, 0.0, 0.0, 0.0};
            for (int iy = y0; iy <= y1; iy++) {
                double wt = vis_bicubic_weight(((double)iy - cy) * inv_sy) * inv_w;
                size_t tidx = (size_t)iy * (size_t)out_w + (size_t)ox;
                c[0] += wt * (double)tmp[0 * in_plane + tidx];
                c[1] += wt * (double)tmp[1 * in_plane + tidx];
                c[2] += wt * (double)tmp[2 * in_plane + tidx];
                c[3] += wt * (double)tmp[3 * in_plane + tidx];
            }
            for (int k = 0; k < 4; k++) {
                if (c[k] < 0.0) c[k] = 0.0;
                if (c[k] > 255.0) c[k] = 255.0;
            }
            uint8_t au8 = had_alpha ? (uint8_t)floor(c[3] + 0.5) : 255u;
            uint8_t *px = dst + ((size_t)oy * (size_t)out_w + (size_t)ox) * 4u;
            if (!had_alpha || au8 == 255u) {
                px[0] = (uint8_t)floor(c[0] + 0.5);
                px[1] = (uint8_t)floor(c[1] + 0.5);
                px[2] = (uint8_t)floor(c[2] + 0.5);
                px[3] = 255u;
            } else if (au8 == 0u) {
                px[0] = px[1] = px[2] = px[3] = 0u;
            } else {
                for (int k = 0; k < 3; k++) {
                    double unpm = floor(c[k] + 0.5) * 255.0 / (double)au8;
                    if (unpm < 0.0) unpm = 0.0;
                    if (unpm > 255.0) unpm = 255.0;
                    px[k] = (uint8_t)floor(unpm + 0.5);
                }
                px[3] = au8;
            }
        }
    }
    free(tmp);
    return dst;
}

bool runner_vision_image_geometry(const runner_vision_model *vm, int img_h, int img_w,
                                  int *out_h, int *out_w, int *merged_h,
                                  int *merged_w, int *n_tokens) {
    if (!vm || img_h <= 0 || img_w <= 0 || vm->patch_size <= 0 || vm->spatial_merge <= 0)
        return false;
    int unit = vm->patch_size * vm->spatial_merge;
    int th = img_h, tw = img_w;
    if (vm->kind == RUNNER_VIS_INKLING2V) {
        int pad_h = (unit - (img_h % unit)) % unit;
        int pad_w = (unit - (img_w % unit)) % unit;
        th = img_h + pad_h;
        tw = img_w + pad_w;
    } else if (vm->kind == RUNNER_VIS_QWEN3VL) {
        vis_qwen_smart_resize(img_h, img_w, unit, 65536, 16777216, &th, &tw);
    } else if (vm->kind == RUNNER_VIS_PIXTRAL) {
        int max_edge = vm->image_size > 0 ? vm->image_size : 1540;
        double ratio = fmax((double)img_h / (double)max_edge, (double)img_w / (double)max_edge);
        int rh = (ratio > 1.0) ? (int)floor((double)img_h / ratio) : img_h;
        int rw = (ratio > 1.0) ? (int)floor((double)img_w / ratio) : img_w;
        if (rh < 1) rh = 1;
        if (rw < 1) rw = 1;
        th = ((rh + unit - 1) / unit) * unit;
        tw = ((rw + unit - 1) / unit) * unit;
    } else if (vm->kind == RUNNER_VIS_MUSE15) {
        vis_muse_smart_resize(img_h, img_w, unit, 4096, &th, &tw);
    } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
        int nh = 0, nw = 0, ph_pad = 0, pw_pad = 0;
        vis_kimi_navit_geometry(img_h, img_w, vm->patch_size, vm->spatial_merge,
                                &nh, &nw, &ph_pad, &pw_pad);
        th = nh + ph_pad;
        tw = nw + pw_pad;
    } else {
        return false;
    }
    int ph = th / vm->patch_size;
    int pw = tw / vm->patch_size;
    int mh = ph / vm->spatial_merge;
    int mw = pw / vm->spatial_merge;
    if (mh <= 0 || mw <= 0) return false;
    if (out_h) *out_h = th;
    if (out_w) *out_w = tw;
    if (merged_h) *merged_h = mh;
    if (merged_w) *merged_w = mw;
    if (n_tokens) *n_tokens = mh * mw;
    return true;
}

bool runner_vision_preprocess(const runner_vision_model *vm, const runner_vision_image *img,
                              float **chw_out, int *out_h, int *out_w,
                              char *err, size_t err_cap) {
    if (!vm || !img || !img->rgba || !chw_out || !out_h || !out_w) return false;
    *chw_out = NULL;
    int H = img->height, W = img->width;
    int unit = vm->patch_size * vm->spatial_merge;

    if (vm->kind == RUNNER_VIS_INKLING2V) {
        // Inkling 2: RGBA composites onto 8x8 204/153 checkerboard; NO resize unless > max cap;
        // pad right and bottom to multiple of 40 with -1.0 BEFORE (x - 127.5)/127.5.
        int pad_h = (unit - (H % unit)) % unit;
        int pad_w = (unit - (W % unit)) % unit;
        int th = H + pad_h, tw = W + pad_w;
        size_t plane = (size_t)th * (size_t)tw;
        float *chw = malloc(3u * plane * sizeof(float));
        if (!chw) { vis_set_err(err, err_cap, "out of memory in Inkling2 preprocess"); return false; }
        const float pad_val = (-1.0f - 127.5f) / 127.5f;
        for (size_t i = 0; i < 3u * plane; i++) chw[i] = pad_val;
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                const uint8_t *px = img->rgba + ((size_t)y * (size_t)W + (size_t)x) * 4u;
                float r = (float)px[0], g = (float)px[1], b = (float)px[2];
                if (img->had_alpha && px[3] < 255) {
                    float a = (float)px[3] / 255.0f;
                    float bg = (((y / 8) + (x / 8)) % 2 == 0) ? 204.0f : 153.0f;
                    r = r * a + bg * (1.0f - a);
                    g = g * a + bg * (1.0f - a);
                    b = b * a + bg * (1.0f - a);
                }
                size_t o = (size_t)y * (size_t)tw + (size_t)x;
                chw[0 * plane + o] = (r - 127.5f) / 127.5f;
                chw[1 * plane + o] = (g - 127.5f) / 127.5f;
                chw[2 * plane + o] = (b - 127.5f) / 127.5f;
            }
        }
        *chw_out = chw;
        *out_h = th;
        *out_w = tw;
        return true;
    }

    if (vm->kind == RUNNER_VIS_KIMI_K3) {
        // Kimi-K3 / Kimi-K3.1-Pro (kimi_k3_vision_processing.py + media_utils.py):
        //   1. navit_resize_image(W, H, P=14, M=2, in_patch_limit=65536, side_limit=512)
        //   2. PIL bicubic resize (W, H) -> (new_w, new_h)
        //   3. transparent_bg_fill_stage="after_resize": 8x8 chessboard (top-left=255, gray=180)
        //   4. constant 0 right/bottom pad to (new_w + pad_w, new_h + pad_h)
        //   5. normalize: ((u8 / 255.0).astype(f32) - mean) * (1 / std)
        int nh = 0, nw = 0, pad_h = 0, pad_w = 0;
        vis_kimi_navit_geometry(H, W, vm->patch_size, vm->spatial_merge,
                                &nh, &nw, &pad_h, &pad_w);
        int th = nh + pad_h, tw = nw + pad_w;
        uint8_t *rsz = vis_resize_bicubic_aa_rgba_u8(img->rgba, H, W, nh, nw, img->had_alpha);
        size_t plane = (size_t)th * (size_t)tw;
        float *chw = rsz ? malloc(3u * plane * sizeof(float)) : NULL;
        if (!rsz || !chw) {
            free(rsz); free(chw);
            vis_set_err(err, err_cap, "out of memory in Kimi-K3 preprocess");
            return false;
        }
        float inv_s[3] = {
            1.0f / vm->image_std[0],
            1.0f / vm->image_std[1],
            1.0f / vm->image_std[2]
        };
        for (int c = 0; c < 3; c++) {
            float zval = (0.0f - vm->image_mean[c]) * inv_s[c];
            float *p = chw + (size_t)c * plane;
            for (size_t i = 0; i < plane; i++) p[i] = zval;
        }
        for (int y = 0; y < nh; y++) {
            for (int x = 0; x < nw; x++) {
                const uint8_t *px = rsz + ((size_t)y * (size_t)nw + (size_t)x) * 4u;
                uint8_t rgb[3] = { px[0], px[1], px[2] };
                if (img->had_alpha) {
                    float af = (float)px[3] / 255.0f;
                    float bg = (((y / 8) + (x / 8)) % 2 == 1) ? 180.0f : 255.0f;
                    for (int c = 0; c < 3; c++)
                        rgb[c] = (uint8_t)(af * (float)rgb[c] + (1.0f - af) * bg);
                }
                size_t o = (size_t)y * (size_t)tw + (size_t)x;
                for (int c = 0; c < 3; c++) {
                    float vf = (float)((double)rgb[c] / 255.0);
                    chw[(size_t)c * plane + o] = (vf - vm->image_mean[c]) * inv_s[c];
                }
            }
        }
        free(rsz);
        *chw_out = chw;
        *out_h = th;
        *out_w = tw;
        return true;
    }

    int th = H, tw = W;
    if (vm->kind == RUNNER_VIS_QWEN3VL) {
        vis_qwen_smart_resize(H, W, unit, 65536, 16777216, &th, &tw);
    } else if (vm->kind == RUNNER_VIS_PIXTRAL) {
        int max_edge = vm->image_size > 0 ? vm->image_size : 1540;
        double ratio = fmax((double)H / (double)max_edge, (double)W / (double)max_edge);
        int rh = (ratio > 1.0) ? (int)floor((double)H / ratio) : H;
        int rw = (ratio > 1.0) ? (int)floor((double)W / ratio) : W;
        if (rh < 1) rh = 1;
        if (rw < 1) rw = 1;
        th = ((rh + unit - 1) / unit) * unit;
        tw = ((rw + unit - 1) / unit) * unit;
    } else if (vm->kind == RUNNER_VIS_MUSE15) {
        vis_muse_smart_resize(H, W, unit, 4096, &th, &tw);
    }

    float *chw = vis_resize_bicubic_aa_rgb(img->rgba, H, W, th, tw);
    if (!chw) {
        vis_set_err(err, err_cap, "out of memory resizing image to %dx%d", tw, th);
        return false;
    }
    size_t plane = (size_t)th * (size_t)tw;
    for (int c = 0; c < 3; c++) {
        float m = vm->image_mean[c];
        float inv_s = 1.0f / vm->image_std[c];
        float *p = chw + (size_t)c * plane;
        for (size_t i = 0; i < plane; i++) {
            p[i] = ((p[i] / 255.0f) - m) * inv_s;
        }
    }
    *chw_out = chw;
    *out_h = th;
    *out_w = tw;
    return true;
}

// ============================================================================
// 4. Shared Helpers + Multi-Threaded SIMD CPU ViT & Merger Oracle
// ============================================================================

static void vis_tensor_to_f32_vec(const gguf_tensor *t, float *dst, int n) {
    dequant_row((int)t->type, t->data, dst, n);
}

typedef struct {
    const gguf_tensor *W;
    const float *bias_f32;
    const float *X;
    float *Y;
    int N, K, O;
} vis_gemm_job;

static void vis_gemm_worker(void *ctx, int r0, int r1) {
    const vis_gemm_job *J = (const vis_gemm_job *)ctx;
    const int type = (int)J->W->type;
    const size_t rb = ggml_row_size(type, J->K);
    const uint8_t *wbase = (const uint8_t *)J->W->data;
    const bool tile_ok = vec_dot_exact_tile_ok(type, J->K) && J->N >= VEC_DOT_EXACT_TILE_MIN;

    int r = r0;
    if (tile_ok) {
        for (; r < r1; r += VEC_DOT_EXACT_TILE_ROWS) {
            int nr = r1 - r < VEC_DOT_EXACT_TILE_ROWS ? (r1 - r) : VEC_DOT_EXACT_TILE_ROWS;
            vec_dot_exact_tile(type, wbase + (size_t)r * rb, rb, nr,
                               J->X, (size_t)J->K, J->N, J->K, 1.0f,
                               J->Y + r, (size_t)J->O);
            if (J->bias_f32) {
                for (int n = 0; n < J->N; n++) {
                    float *yn = J->Y + (size_t)n * (size_t)J->O + r;
                    for (int dr = 0; dr < nr; dr++) yn[dr] += J->bias_f32[r + dr];
                }
            }
        }
    } else {
        for (; r < r1; r++) {
            const void *wrow = wbase + (size_t)r * rb;
            float b = J->bias_f32 ? J->bias_f32[r] : 0.0f;
            for (int n = 0; n < J->N; n++) {
                J->Y[(size_t)n * (size_t)J->O + (size_t)r] =
                    vec_dot(type, wrow, J->X + (size_t)n * (size_t)J->K, J->K) + b;
            }
        }
    }
}

static void vis_lora_apply_cpu(const runner_vision_lora_w *lw,
                               const float *X, int N, int K, int O, float *Y) {
    if (!lw || lw->r <= 0 || lw->scale == 0.0f || !lw->a || !lw->b) return;
    const int r = lw->r;
    const float s = lw->scale;
    float t[RUNNER_VISION_LORA_R_MAX];
    for (int n = 0; n < N; n++) {
        const float *xn = X + (size_t)n * (size_t)K;
        float *yn = Y + (size_t)n * (size_t)O;
        for (int k = 0; k < r; k++) {
            const float *ak = lw->a + (size_t)k * (size_t)K;
            float acc = 0.0f;
            for (int i = 0; i < K; i++) acc = fmaf(ak[i], xn[i], acc);
            t[k] = acc;
        }
        for (int j = 0; j < O; j++) {
            const float *bj = lw->b + (size_t)j * (size_t)r;
            float acc = 0.0f;
            for (int k = 0; k < r; k++) acc = fmaf(bj[k], t[k], acc);
            yn[j] = fmaf(s, acc, yn[j]);
        }
    }
}

static bool vis_linear_cpu_raw(tpool *tp, const gguf_tensor *W, const gguf_tensor *B,
                               const float *X, int N, int K, int O, float *Y) {
    float *bf = NULL;
    if (B) {
        bf = malloc((size_t)O * sizeof(float));
        if (!bf) return false;
        vis_tensor_to_f32_vec(B, bf, O);
    }
    vis_gemm_job job = { W, bf, X, Y, N, K, O };
    if (tp) tpool_run(tp, vis_gemm_worker, &job, O);
    else    vis_gemm_worker(&job, 0, O);
    free(bf);
    return true;
}

static _Thread_local const runner_vision_model *g_tls_vis_vm;

static bool vis_linear_cpu(tpool *tp, const gguf_tensor *W, const gguf_tensor *B,
                           const float *X, int N, int K, int O, float *Y) {
    if (!vis_linear_cpu_raw(tp, W, B, X, N, K, O, Y)) return false;
    if (g_tls_vis_vm) {
        const runner_vision_lora_w *lw = runner_vision_lora_find(g_tls_vis_vm, W);
        if (lw) vis_lora_apply_cpu(lw, X, N, K, O, Y);
    }
    return true;
}

static bool vis_layernorm_rows(const float *x, const gguf_tensor *tw, const gguf_tensor *tb,
                               int N, int D, float eps, bool rms, float *y) {
    float w_stk[1024], b_stk[1024];
    float *w_heap = NULL, *b_heap = NULL;
    const float *w = NULL, *b = NULL;
    if (tw) {
        if (tw->type == T_F32) {
            w = (const float *)tw->data;
        } else {
            float *wd = (D <= 1024) ? w_stk : (w_heap = malloc((size_t)D * sizeof(float)));
            if (!wd) return false;
            vis_tensor_to_f32_vec(tw, wd, D);
            w = wd;
        }
    }
    if (tb) {
        if (tb->type == T_F32) {
            b = (const float *)tb->data;
        } else {
            float *bd = (D <= 1024) ? b_stk : (b_heap = malloc((size_t)D * sizeof(float)));
            if (!bd) { free(w_heap); return false; }
            vis_tensor_to_f32_vec(tb, bd, D);
            b = bd;
        }
    }
    for (int n = 0; n < N; n++) {
        const float *xn = x + (size_t)n * (size_t)D;
        float *yn = y + (size_t)n * (size_t)D;
        if (rms) {
            double ss = 0.0;
            for (int i = 0; i < D; i++) ss += (double)xn[i] * (double)xn[i];
            float inv = 1.0f / sqrtf((float)(ss / (double)D) + eps);
            if (w) {
                for (int i = 0; i < D; i++) yn[i] = xn[i] * inv * w[i];
            } else {
                for (int i = 0; i < D; i++) yn[i] = xn[i] * inv;
            }
        } else {
            double sum = 0.0;
            for (int i = 0; i < D; i++) sum += (double)xn[i];
            float mean = (float)(sum / (double)D);
            double vsum = 0.0;
            for (int i = 0; i < D; i++) {
                double d = (double)xn[i] - (double)mean;
                vsum += d * d;
            }
            float inv = 1.0f / sqrtf((float)(vsum / (double)D) + eps);
            for (int i = 0; i < D; i++) {
                float v = (xn[i] - mean) * inv;
                if (w) v *= w[i];
                if (b) v += b[i];
                yn[i] = v;
            }
        }
    }
    free(w_heap);
    free(b_heap);
    return true;
}

static inline float vis_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

static inline float vis_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535588f * (x + 0.044715f * x * x * x)));
}

static void vis_bilinear_taps(int idx, int size, int side, bool align_corners, bool zero_pad,
                              int taps[2], float wts[2]) {
    float src;
    if (align_corners) {
        int denom = size > 1 ? (size - 1) : 1;
        src = (float)idx * (float)(side - 1) / (float)denom;
    } else {
        src = ((float)idx + 0.5f) * (float)side / (float)size - 0.5f;
    }
    float fl = floorf(src);
    int base = (int)fl;
    for (int k = 0; k < 2; k++) {
        int raw = base + k;
        int cl = raw < 0 ? 0 : (raw >= side ? side - 1 : raw);
        float dist = fabsf(src - fl - (float)k);
        float w = 1.0f - dist;
        if (w < 0.0f) w = 0.0f;
        if (zero_pad && (raw < 0 || raw >= side)) w = 0.0f;
        taps[k] = cl;
        wts[k] = w;
    }
}

// Shared geometry + cos/sin + window-index builder (also usable by GPU backends!)
static void vis_build_rope_table(const runner_vision_model *vm, int hp, int wp,
                                 const int *patch_rows, const int *patch_cols, int n_seq,
                                 float *cos_tab, float *sin_tab) {
    const int hd = vm->head_dim;
    const float theta = vm->rope_theta;
    if (vm->kind == RUNNER_VIS_INKLING2V) {
        // CLS at index 0 -> (0,0); patches at 1..n_seq-1 -> 1-indexed (w+1, h+1) pairwise
        const int sdim = hd / 2; // 32
        const int nfreq = sdim / 2; // 16
        for (int t = 0; t < n_seq; t++) {
            float *ct = cos_tab + (size_t)t * (size_t)hd;
            float *st = sin_tab + (size_t)t * (size_t)hd;
            if (t == 0) {
                for (int d = 0; d < hd; d++) { ct[d] = 1.0f; st[d] = 0.0f; }
                continue;
            }
            float hpos = (float)(patch_rows[t - 1] + 1);
            float wpos = (float)(patch_cols[t - 1] + 1);
            for (int m = 0; m < nfreq; m++) {
                float inv = 1.0f / powf(theta, (float)(2 * m) / (float)sdim);
                float aw = wpos * inv, ah = hpos * inv;
                ct[2 * m + 0] = ct[2 * m + 1] = cosf(aw);
                st[2 * m + 0] = st[2 * m + 1] = sinf(aw);
                ct[sdim + 2 * m + 0] = ct[sdim + 2 * m + 1] = cosf(ah);
                st[sdim + 2 * m + 0] = st[sdim + 2 * m + 1] = sinf(ah);
            }
        }
    } else if (vm->kind == RUNNER_VIS_QWEN3VL) {
        // 0-indexed [h, w], rotate_half: [H(18), W(18), H(18), W(18)]
        const int half = hd / 2; // 36
        const int q4 = hd / 4;   // 18
        for (int t = 0; t < n_seq; t++) {
            float *ct = cos_tab + (size_t)t * (size_t)hd;
            float *st = sin_tab + (size_t)t * (size_t)hd;
            float hpos = (float)patch_rows[t];
            float wpos = (float)patch_cols[t];
            for (int m = 0; m < q4; m++) {
                float inv = 1.0f / powf(theta, (float)(2 * m) / (float)half);
                float ah = hpos * inv, aw = wpos * inv;
                ct[m]      = ct[half + m]      = cosf(ah);
                st[m]      = st[half + m]      = sinf(ah);
                ct[q4 + m] = ct[half + q4 + m] = cosf(aw);
                st[q4 + m] = st[half + q4 + m] = sinf(aw);
            }
        }
    } else if (vm->kind == RUNNER_VIS_PIXTRAL) {
        // 0-indexed [h, w], even freqs for H, odd freqs for W, adjacent pairs: [H(32 pairs), W(32 pairs)]
        const int sdim = hd / 2;   // 64
        const int nfreq = sdim / 2; // 32
        for (int t = 0; t < n_seq; t++) {
            float *ct = cos_tab + (size_t)t * (size_t)hd;
            float *st = sin_tab + (size_t)t * (size_t)hd;
            float hpos = (float)patch_rows[t];
            float wpos = (float)patch_cols[t];
            for (int m = 0; m < nfreq; m++) {
                float inv_h = 1.0f / powf(theta, (float)(4 * m) / (float)hd);
                float inv_w = 1.0f / powf(theta, (float)(4 * m + 2) / (float)hd);
                float ah = hpos * inv_h, aw = wpos * inv_w;
                ct[2 * m + 0]        = ct[2 * m + 1]        = cosf(ah);
                st[2 * m + 0]        = st[2 * m + 1]        = sinf(ah);
                ct[sdim + 2 * m + 0] = ct[sdim + 2 * m + 1] = cosf(aw);
                st[sdim + 2 * m + 0] = st[sdim + 2 * m + 1] = sinf(aw);
            }
        }
    } else if (vm->kind == RUNNER_VIS_MUSE15) {
        // 1-indexed [w+1, h+1], GGUF converter stores attn_q / attn_k in adjacent pairs:
        // first half of pairs rotates by W, second half of pairs rotates by H.
        const int sdim = hd / 2;   // 48
        const int nfreq = sdim / 2; // 24
        for (int t = 0; t < n_seq; t++) {
            float *ct = cos_tab + (size_t)t * (size_t)hd;
            float *st = sin_tab + (size_t)t * (size_t)hd;
            float wpos = (float)(patch_cols[t] + 1);
            float hpos = (float)(patch_rows[t] + 1);
            for (int m = 0; m < nfreq; m++) {
                float inv = 1.0f / powf(theta, (float)(2 * m) / (float)sdim);
                float aw = wpos * inv, ah = hpos * inv;
                ct[2 * m + 0]        = ct[2 * m + 1]        = cosf(aw);
                st[2 * m + 0]        = st[2 * m + 1]        = sinf(aw);
                ct[sdim + 2 * m + 0] = ct[sdim + 2 * m + 1] = cosf(ah);
                st[sdim + 2 * m + 0] = st[sdim + 2 * m + 1] = sinf(ah);
            }
        }
    } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
        // MoonViT-V2 Rope2DPosEmbRepeated: 0-indexed raster (x=col, y=row),
        // interleaved complex pairs cat([x_cis, y_cis], dim=-1) at freq theta^(-4m/hd).
        const int nfreq = hd / 4; // 32
        for (int t = 0; t < n_seq; t++) {
            float *ct = cos_tab + (size_t)t * (size_t)hd;
            float *st = sin_tab + (size_t)t * (size_t)hd;
            float wpos = (float)patch_cols[t];
            float hpos = (float)patch_rows[t];
            for (int m = 0; m < nfreq; m++) {
                float inv = 1.0f / powf(theta, (float)(4 * m) / (float)hd);
                float aw = wpos * inv, ah = hpos * inv;
                ct[4 * m + 0] = ct[4 * m + 1] = cosf(aw);
                st[4 * m + 0] = st[4 * m + 1] = sinf(aw);
                ct[4 * m + 2] = ct[4 * m + 3] = cosf(ah);
                st[4 * m + 2] = st[4 * m + 3] = sinf(ah);
            }
        }
    }
    (void)hp; (void)wp;
}

typedef struct {
    float *Q, *K, *V, *O;
    int qkv_stride, k_off, v_off;
    const int *cu_seqlens;
    int n_win, nh, hd, D;
    float scale;
    atomic_int failed;
} vis_attn_job;

static void vis_attn_worker(void *ctx, int i0, int i1) {
    vis_attn_job *J = (vis_attn_job *)ctx;
    const int nh = J->nh, hd = J->hd, D = J->D;
    float *scores = malloc(16384u * sizeof(float));
    int scores_cap = scores ? 16384 : 0;
    for (int it = i0; it < i1; it++) {
        int w = it / nh;
        int h = it % nh;
        int s0 = J->cu_seqlens[w];
        int s1 = J->cu_seqlens[w + 1];
        int len = s1 - s0;
        if (len <= 0) continue;
        if (len > scores_cap) {
            float *ns = realloc(scores, (size_t)len * sizeof(float));
            if (!ns) {
                atomic_store_explicit(&J->failed, 1, memory_order_relaxed);
                continue;
            }
            scores = ns;
            scores_cap = len;
        }
        for (int qi = s0; qi < s1; qi++) {
            const float *qh = J->Q + (size_t)qi * (size_t)J->qkv_stride + (size_t)h * (size_t)hd;
            float mx = -1e30f;
            for (int kj = s0; kj < s1; kj++) {
                const float *kh = J->K + (size_t)kj * (size_t)J->qkv_stride + (size_t)J->k_off + (size_t)h * (size_t)hd;
                float dot = 0.0f;
                for (int d = 0; d < hd; d++) dot += qh[d] * kh[d];
                float sc = dot * J->scale;
                scores[kj - s0] = sc;
                if (sc > mx) mx = sc;
            }
            double sum = 0.0;
            for (int j = 0; j < len; j++) {
                float e = expf(scores[j] - mx);
                scores[j] = e;
                sum += (double)e;
            }
            float inv = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
            float *oh = J->O + (size_t)qi * (size_t)D + (size_t)h * (size_t)hd;
            for (int d = 0; d < hd; d++) oh[d] = 0.0f;
            for (int j = 0; j < len; j++) {
                float p = scores[j] * inv;
                const float *vh = J->V + (size_t)(s0 + j) * (size_t)J->qkv_stride + (size_t)J->v_off + (size_t)h * (size_t)hd;
                for (int d = 0; d < hd; d++) oh[d] += p * vh[d];
            }
        }
    }
    free(scores);
}

static bool vis_encode_chw_core(runner_vision_model *vm, const float *chw,
                                int img_h, int img_w, bool force_cpu,
                                bool *ran_gpu_out,
                                runner_vision_embed *out, char *err, size_t err_cap) {
    if (ran_gpu_out) *ran_gpu_out = false;
    if (!vm || !chw || !out) return false;
    memset(out, 0, sizeof *out);
    const int P = vm->patch_size, M = vm->spatial_merge;
    if (img_h <= 0 || img_w <= 0 || (img_h % (P * M)) != 0 || (img_w % (P * M)) != 0) {
        vis_set_err(err, err_cap, "image %dx%d not divisible by patch*merge %d", img_w, img_h, P * M);
        return false;
    }

    if (!force_cpu && vm->gpu) {
        if (vm->gpu_mu_init) pthread_mutex_lock(&vm->gpu_mu);
        bool gok = gpu_vision_encode(vm->gpu, vm, chw, img_h, img_w, out);
        if (vm->gpu_mu_init) pthread_mutex_unlock(&vm->gpu_mu);
        if (gok) {
            if (ran_gpu_out) *ran_gpu_out = true;
            return true;
        }
    }

    const int hp = img_h / P, wp = img_w / P;
    const int hm = hp / M, wm = wp / M;
    const int n_patches = hp * wp;
    const int n_merged = hm * wm;
    const int n_seq = n_patches + (vm->has_cls ? 1 : 0);
    const int D = vm->n_embd, FF = vm->n_ff, nh = vm->n_heads, hd = vm->head_dim;
    const int QD = vm->qkv_dim > 0 ? vm->qkv_dim : (nh * hd);
    const float proj_eps = vm->proj_ln_eps > 0.0f ? vm->proj_ln_eps : 1e-5f;

    tpool *tp = vm->n_threads > 1 ? tpool_create(vm->n_threads) : NULL;
    const runner_vision_model *prev_tls_vm = g_tls_vis_vm;
    g_tls_vis_vm = vm;

    // 1. Patch ordering & 2D patch conv + learned position embeddings
    int *prows = malloc((size_t)n_patches * sizeof(int));
    int *pcols = malloc((size_t)n_patches * sizeof(int));
    float *hidden = calloc((size_t)n_seq * (size_t)D, sizeof(float));
    if ( !prows || !pcols || !hidden ) {
        g_tls_vis_vm = prev_tls_vm;
        free(prows); free(pcols); free(hidden);
        if (tp) tpool_destroy(tp);
        g_tls_vis_vm = prev_tls_vm;
        vis_set_err(err, err_cap, "out of memory allocating vision sequence");
        return false;
    }

    if (vm->kind == RUNNER_VIS_INKLING2V || vm->kind == RUNNER_VIS_QWEN3VL) {
        // 2x2 merge-block order: (by, bx, dy, dx)
        int idx = 0;
        for (int by = 0; by < hm; by++)
            for (int bx = 0; bx < wm; bx++)
                for (int dy = 0; dy < M; dy++)
                    for (int dx = 0; dx < M; dx++) {
                        prows[idx] = by * M + dy;
                        pcols[idx] = bx * M + dx;
                        idx++;
                    }
    } else {
        // Raster order: (r, c)
        for (int r = 0; r < hp; r++)
            for (int c = 0; c < wp; c++) {
                prows[r * wp + c] = r;
                pcols[r * wp + c] = c;
            }
    }

    const int pdim = 3 * P * P;
    float *w_conv = malloc((size_t)D * (size_t)pdim * sizeof(float));
    float *w_conv1 = vm->patch_embd_w1 ? malloc((size_t)D * (size_t)pdim * sizeof(float)) : NULL;
    float *b_conv = vm->patch_embd_b ? malloc((size_t)D * sizeof(float)) : NULL;
    float *patches_flat = malloc((size_t)n_patches * (size_t)pdim * sizeof(float));
    if (!w_conv || (vm->patch_embd_w1 && !w_conv1) || (vm->patch_embd_b && !b_conv) || !patches_flat) {
        free(w_conv); free(w_conv1); free(b_conv); free(patches_flat);
        free(prows); free(pcols); free(hidden);
        if (tp) tpool_destroy(tp);
        g_tls_vis_vm = prev_tls_vm;
        vis_set_err(err, err_cap, "out of memory in patch conv");
        return false;
    }

    const size_t conv_rb = ggml_row_size((int)vm->patch_embd_w->type, pdim);
    for (int d = 0; d < D; d++) {
        dequant_row((int)vm->patch_embd_w->type, (const uint8_t *)vm->patch_embd_w->data + (size_t)d * conv_rb,
                    w_conv + (size_t)d * (size_t)pdim, pdim);
        if (w_conv1) {
            dequant_row((int)vm->patch_embd_w1->type, (const uint8_t *)vm->patch_embd_w1->data + (size_t)d * conv_rb,
                        w_conv1 + (size_t)d * (size_t)pdim, pdim);
            for (int k = 0; k < pdim; k++)
                w_conv[(size_t)d * (size_t)pdim + (size_t)k] += w_conv1[(size_t)d * (size_t)pdim + (size_t)k];
        }
    }
    free(w_conv1);
    if (b_conv) vis_tensor_to_f32_vec(vm->patch_embd_b, b_conv, D);

    const size_t img_plane = (size_t)img_h * (size_t)img_w;
    for (int p = 0; p < n_patches; p++) {
        int r0 = prows[p] * P, c0 = pcols[p] * P;
        float *dst = patches_flat + (size_t)p * (size_t)pdim;
        for (int ch = 0; ch < 3; ch++) {
            const float *cp = chw + (size_t)ch * img_plane;
            for (int py = 0; py < P; py++) {
                memcpy(dst + ((size_t)ch * (size_t)P + (size_t)py) * (size_t)P,
                       cp + (size_t)(r0 + py) * (size_t)img_w + (size_t)c0,
                       (size_t)P * sizeof(float));
            }
        }
    }

    float *patch_hidden = hidden + (vm->has_cls ? (size_t)D : 0u);
    for (int p = 0; p < n_patches; p++) {
        const float *xp = patches_flat + (size_t)p * (size_t)pdim;
        float *yp = patch_hidden + (size_t)p * (size_t)D;
        for (int d = 0; d < D; d++) {
            const float *wd = w_conv + (size_t)d * (size_t)pdim;
            float s = b_conv ? b_conv[d] : 0.0f;
            for (int k = 0; k < pdim; k++) s += wd[k] * xp[k];
            yp[d] = s;
        }
    }
    free(w_conv);
    free(b_conv);
    free(patches_flat);

    // Learned 2D bilinear position embeddings (Inkling2, Qwen4, Muse-1.5)
    if (vm->pos_embd_w) {
        int n_pos = (int)vm->pos_embd_w->ne[1];
        int side = (int)round(sqrt((double)n_pos));
        float *pos_tab = malloc((size_t)n_pos * (size_t)D * sizeof(float));
        if (pos_tab) {
            size_t prb = ggml_row_size((int)vm->pos_embd_w->type, D);
            for (int i = 0; i < n_pos; i++)
                dequant_row((int)vm->pos_embd_w->type, (const uint8_t *)vm->pos_embd_w->data + (size_t)i * prb,
                            pos_tab + (size_t)i * (size_t)D, D);
            bool align_c = (vm->kind == RUNNER_VIS_QWEN3VL);
            bool zero_pad = (vm->kind == RUNNER_VIS_MUSE15);
            bool muse_10_xy = (vm->kind == RUNNER_VIS_MUSE15 && !strcmp(vm->proj_type, "muse-glimmer"));
            for (int p = 0; p < n_patches; p++) {
                int ht[2], wt[2];
                float hw[2], ww[2];
                if (muse_10_xy) {
                    // Muse 1.0 transposed ("xy"); Muse 1.5 ("muse-glimmer-1.5") uses "ij" (prows, pcols)
                    vis_bilinear_taps(p / hp, wp, side, align_c, zero_pad, ht, hw);
                    vis_bilinear_taps(p % hp, hp, side, align_c, zero_pad, wt, ww);
                } else {
                    vis_bilinear_taps(prows[p], hp, side, align_c, zero_pad, ht, hw);
                    vis_bilinear_taps(pcols[p], wp, side, align_c, zero_pad, wt, ww);
                }
                float *yp = patch_hidden + (size_t)p * (size_t)D;
                for (int ih = 0; ih < 2; ih++) {
                    for (int iw = 0; iw < 2; iw++) {
                        float w4 = hw[ih] * ww[iw];
                        if (w4 == 0.0f) continue;
                        const float *pt = pos_tab + (size_t)(ht[ih] * side + wt[iw]) * (size_t)D;
                        for (int d = 0; d < D; d++) yp[d] += w4 * pt[d];
                    }
                }
            }
            free(pos_tab);
        }
    }

    if (vm->has_cls) {
        vis_tensor_to_f32_vec(vm->class_embd, hidden, D);
        if (vm->class_pos_embd) {
            float *cp = malloc((size_t)D * sizeof(float));
            if (cp) {
                vis_tensor_to_f32_vec(vm->class_pos_embd, cp, D);
                for (int d = 0; d < D; d++) hidden[d] += cp[d];
                free(cp);
            }
        }
    }

    // Pre-LayerNorm / RMSNorm
    if (vm->pre_ln_w &&
        !vis_layernorm_rows(hidden, vm->pre_ln_w, vm->pre_ln_b, n_seq, D, vm->ln_eps, vm->use_rms_norm, hidden)) {
        free(prows); free(pcols); free(hidden);
        if (tp) tpool_destroy(tp);
        g_tls_vis_vm = prev_tls_vm;
        vis_set_err(err, err_cap, "out of memory in pre-norm");
        return false;
    }

    // Muse-1.5 window permutation (32x32 patch windows)
    int *win_idx = NULL, *cu_win = NULL;
    int n_win_segs = 1;
    int cu_full[2] = { 0, n_seq };
    if (vm->kind == RUNNER_VIS_MUSE15) {
        const int wside = vm->pos_embd_w ? (int)round(sqrt((double)vm->pos_embd_w->ne[1])) : 32;
        int nwh = (hp + wside - 1) / wside;
        int nww = (wp + wside - 1) / wside;
        win_idx = malloc((size_t)n_seq * sizeof(int));
        cu_win = malloc((size_t)(nwh * nww + 1) * sizeof(int));
        float *perm_h = malloc((size_t)n_seq * (size_t)D * sizeof(float));
        int *perm_r = malloc((size_t)n_seq * sizeof(int));
        int *perm_c = malloc((size_t)n_seq * sizeof(int));
        if (!win_idx || !cu_win || !perm_h || !perm_r || !perm_c) {
            free(win_idx); free(cu_win); free(perm_h); free(perm_r); free(perm_c);
            free(prows); free(pcols); free(hidden);
            if (tp) tpool_destroy(tp);
            g_tls_vis_vm = prev_tls_vm;
            vis_set_err(err, err_cap, "out of memory in Muse window permute");
            return false;
        }
        int cur = 0, wcnt = 0;
        cu_win[0] = 0;
        for (int wy = 0; wy < nwh; wy++) {
            for (int wx = 0; wx < nww; wx++) {
                int start = cur;
                for (int dy = 0; dy < wside; dy++) {
                    int r = wy * wside + dy;
                    if (r >= hp) continue;
                    for (int dx = 0; dx < wside; dx++) {
                        int c = wx * wside + dx;
                        if (c >= wp) continue;
                        int orig = r * wp + c;
                        win_idx[cur] = orig;
                        perm_r[cur] = prows[orig];
                        perm_c[cur] = pcols[orig];
                        memcpy(perm_h + (size_t)cur * (size_t)D,
                               hidden + (size_t)orig * (size_t)D, (size_t)D * sizeof(float));
                        cur++;
                    }
                }
                if (cur > start) cu_win[++wcnt] = cur;
            }
        }
        n_win_segs = wcnt;
        memcpy(hidden, perm_h, (size_t)n_seq * (size_t)D * sizeof(float));
        memcpy(prows, perm_r, (size_t)n_seq * sizeof(int));
        memcpy(pcols, perm_c, (size_t)n_seq * sizeof(int));
        free(perm_h); free(perm_r); free(perm_c);
    }

    // 2. Precompute 2D RoPE cos/sin tables [n_seq, hd]
    float *cos_tab = malloc((size_t)n_seq * (size_t)hd * sizeof(float));
    float *sin_tab = malloc((size_t)n_seq * (size_t)hd * sizeof(float));
    float *normed  = malloc((size_t)n_seq * (size_t)D * sizeof(float));
    float *qkv_buf = malloc((size_t)n_seq * (size_t)3 * (size_t)QD * sizeof(float));
    float *att_out = malloc((size_t)n_seq * (size_t)QD * sizeof(float));
    float *proj_o  = malloc((size_t)n_seq * (size_t)D * sizeof(float));
    float *ff_up   = malloc((size_t)n_seq * (size_t)FF * sizeof(float));
    float *ff_gate = (vm->kind == RUNNER_VIS_PIXTRAL) ? malloc((size_t)n_seq * (size_t)FF * sizeof(float)) : NULL;
    if (!cos_tab || !sin_tab || !normed || !qkv_buf || !att_out || !proj_o || !ff_up ||
        (vm->kind == RUNNER_VIS_PIXTRAL && !ff_gate)) {
        free(cos_tab); free(sin_tab); free(normed); free(qkv_buf); free(att_out);
        free(proj_o); free(ff_up); free(ff_gate); free(win_idx); free(cu_win);
        free(prows); free(pcols); free(hidden);
        if (tp) tpool_destroy(tp);
        g_tls_vis_vm = prev_tls_vm;
        vis_set_err(err, err_cap, "out of memory allocating ViT scratch");
        return false;
    }
    vis_build_rope_table(vm, hp, wp, prows, pcols, n_seq, cos_tab, sin_tab);

    // 3. ViT Transformer Layers
    const float attn_scale = 1.0f / sqrtf((float)hd);
    const bool pairwise_rope = (vm->kind != RUNNER_VIS_QWEN3VL);

    for (int b = 0; b < vm->n_layers; b++) {
        const runner_vision_block *blk = &vm->blocks[b];
        if (!vis_layernorm_rows(hidden, blk->ln1_w, blk->ln1_b, n_seq, D, vm->ln_eps, vm->use_rms_norm, normed)) {
            free(cos_tab); free(sin_tab); free(normed); free(qkv_buf); free(att_out);
            free(proj_o); free(ff_up); free(ff_gate); free(cu_win); free(prows); free(pcols);
            free(win_idx); free(hidden);
            if (tp) tpool_destroy(tp);
            g_tls_vis_vm = prev_tls_vm;
            vis_set_err(err, err_cap, "out of memory in ViT block norm");
            return false;
        }

        float *Q, *K, *V;
        int qkv_stride, k_off, v_off;
        if (blk->attn_qkv_w) {
            vis_linear_cpu(tp, blk->attn_qkv_w, blk->attn_qkv_b, normed, n_seq, D, 3 * QD, qkv_buf);
            Q = qkv_buf; K = qkv_buf; V = qkv_buf;
            qkv_stride = 3 * QD; k_off = QD; v_off = 2 * QD;
        } else {
            Q = qkv_buf;
            K = qkv_buf + (size_t)n_seq * (size_t)QD;
            V = qkv_buf + (size_t)2 * (size_t)n_seq * (size_t)QD;
            vis_linear_cpu(tp, blk->attn_q_w, blk->attn_q_b, normed, n_seq, D, QD, Q);
            vis_linear_cpu(tp, blk->attn_k_w, blk->attn_k_b, normed, n_seq, D, QD, K);
            vis_linear_cpu(tp, blk->attn_v_w, blk->attn_v_b, normed, n_seq, D, QD, V);
            qkv_stride = QD; k_off = 0; v_off = 0;
        }

        // Apply 2D RoPE to Q and K
        for (int t = 0; t < n_seq; t++) {
            const float *ct = cos_tab + (size_t)t * (size_t)hd;
            const float *st = sin_tab + (size_t)t * (size_t)hd;
            float *qt = Q + (size_t)t * (size_t)qkv_stride;
            float *kt = K + (size_t)t * (size_t)qkv_stride + (size_t)k_off;
            for (int h = 0; h < nh; h++) {
                float *qh = qt + (size_t)h * (size_t)hd;
                float *kh = kt + (size_t)h * (size_t)hd;
                if (pairwise_rope) {
                    for (int k = 0; k < hd; k += 2) {
                        float q0 = qh[k], q1 = qh[k + 1];
                        qh[k]     = q0 * ct[k]     - q1 * st[k];
                        qh[k + 1] = q1 * ct[k + 1] + q0 * st[k + 1];
                        float k0 = kh[k], k1 = kh[k + 1];
                        kh[k]     = k0 * ct[k]     - k1 * st[k];
                        kh[k + 1] = k1 * ct[k + 1] + k0 * st[k + 1];
                    }
                } else {
                    int half = hd / 2;
                    for (int j = 0; j < half; j++) {
                        float q0 = qh[j], q1 = qh[j + half];
                        qh[j]        = q0 * ct[j]        - q1 * st[j];
                        qh[j + half] = q1 * ct[j + half] + q0 * st[j + half];
                        float k0 = kh[j], k1 = kh[j + half];
                        kh[j]        = k0 * ct[j]        - k1 * st[j];
                        kh[j + half] = k1 * ct[j + half] + k0 * st[j + half];
                    }
                }
            }
        }

        const int *cus = cu_full;
        int nw = 1;
        if (vm->kind == RUNNER_VIS_MUSE15) {
            bool is_full = (((b + 1) % 4) == 0) || (b == vm->n_layers - 1);
            if (!is_full) { cus = cu_win; nw = n_win_segs; }
        }
        vis_attn_job aj = { Q, K, V, att_out, qkv_stride, k_off, v_off, cus, nw, nh, hd, QD, attn_scale, 0 };
        if (tp) tpool_run(tp, vis_attn_worker, &aj, nw * nh);
        else    vis_attn_worker(&aj, 0, nw * nh);
        if (atomic_load_explicit(&aj.failed, memory_order_relaxed)) {
            free(cos_tab); free(sin_tab); free(normed); free(qkv_buf);
            free(att_out); free(proj_o); free(ff_up); free(ff_gate);
            free(cu_win); free(prows); free(pcols); free(win_idx); free(hidden);
            if (tp) tpool_destroy(tp);
            g_tls_vis_vm = prev_tls_vm;
            vis_set_err(err, err_cap, "out of memory allocating ViT attention score scratch");
            return false;
        }

        vis_linear_cpu(tp, blk->attn_out_w, blk->attn_out_b, att_out, n_seq, QD, D, proj_o);
        if (blk->ls1_w) {
            float *ls = malloc((size_t)D * sizeof(float));
            if (!ls) {
                free(cos_tab); free(sin_tab); free(normed); free(qkv_buf); free(att_out);
                free(proj_o); free(ff_up); free(ff_gate); free(cu_win); free(prows); free(pcols);
                free(win_idx); free(hidden);
                if (tp) tpool_destroy(tp);
                g_tls_vis_vm = prev_tls_vm;
                vis_set_err(err, err_cap, "out of memory in ViT layer scale");
                return false;
            }
            vis_tensor_to_f32_vec(blk->ls1_w, ls, D);
            for (int t = 0; t < n_seq; t++)
                for (int d = 0; d < D; d++)
                    hidden[(size_t)t * (size_t)D + (size_t)d] += proj_o[(size_t)t * (size_t)D + (size_t)d] * ls[d];
            free(ls);
        } else {
            for (size_t i = 0; i < (size_t)n_seq * (size_t)D; i++) hidden[i] += proj_o[i];
        }

        // FFN
        if (!vis_layernorm_rows(hidden, blk->ln2_w, blk->ln2_b, n_seq, D, vm->ln_eps, vm->use_rms_norm, normed)) {
            free(cos_tab); free(sin_tab); free(normed); free(qkv_buf); free(att_out);
            free(proj_o); free(ff_up); free(ff_gate); free(cu_win); free(prows); free(pcols);
            free(win_idx); free(hidden);
            if (tp) tpool_destroy(tp);
            g_tls_vis_vm = prev_tls_vm;
            vis_set_err(err, err_cap, "out of memory in ViT FFN norm");
            return false;
        }
        if (blk->ffn_gate_w) {
            vis_linear_cpu(tp, blk->ffn_gate_w, blk->ffn_gate_b, normed, n_seq, D, FF, ff_gate);
            vis_linear_cpu(tp, blk->ffn_up_w,   blk->ffn_up_b,   normed, n_seq, D, FF, ff_up);
            for (size_t i = 0; i < (size_t)n_seq * (size_t)FF; i++) {
                ff_up[i] *= silu_f(ff_gate[i]);
            }
        } else {
            vis_linear_cpu(tp, blk->ffn_up_w, blk->ffn_up_b, normed, n_seq, D, FF, ff_up);
            if (vm->kind == RUNNER_VIS_QWEN3VL || vm->kind == RUNNER_VIS_KIMI_K3) {
                for (size_t i = 0; i < (size_t)n_seq * (size_t)FF; i++) ff_up[i] = vis_gelu_tanh(ff_up[i]);
            } else {
                for (size_t i = 0; i < (size_t)n_seq * (size_t)FF; i++) ff_up[i] = vis_gelu_exact(ff_up[i]);
            }
        }
        vis_linear_cpu(tp, blk->ffn_down_w, blk->ffn_down_b, ff_up, n_seq, FF, D, proj_o);
        if (blk->ls2_w) {
            float *ls = malloc((size_t)D * sizeof(float));
            if (!ls) {
                free(cos_tab); free(sin_tab); free(normed); free(qkv_buf); free(att_out);
                free(proj_o); free(ff_up); free(ff_gate); free(cu_win); free(prows); free(pcols);
                free(win_idx); free(hidden);
                if (tp) tpool_destroy(tp);
                g_tls_vis_vm = prev_tls_vm;
                vis_set_err(err, err_cap, "out of memory in ViT FFN layer scale");
                return false;
            }
            vis_tensor_to_f32_vec(blk->ls2_w, ls, D);
            for (int t = 0; t < n_seq; t++)
                for (int d = 0; d < D; d++)
                    hidden[(size_t)t * (size_t)D + (size_t)d] += proj_o[(size_t)t * (size_t)D + (size_t)d] * ls[d];
            free(ls);
        } else {
            for (size_t i = 0; i < (size_t)n_seq * (size_t)D; i++) hidden[i] += proj_o[i];
        }
    }

    free(cos_tab); free(sin_tab); free(normed); free(qkv_buf);
    free(att_out); free(proj_o); free(ff_up); free(ff_gate);
    free(cu_win); free(prows); free(pcols);

    // Unpermute Muse-1.5 window order back to raster
    if (win_idx) {
        float *unperm = malloc((size_t)n_seq * (size_t)D * sizeof(float));
        if (unperm) {
            for (int t = 0; t < n_seq; t++)
                memcpy(unperm + (size_t)win_idx[t] * (size_t)D,
                       hidden + (size_t)t * (size_t)D, (size_t)D * sizeof(float));
            memcpy(hidden, unperm, (size_t)n_seq * (size_t)D * sizeof(float));
            free(unperm);
        }
        free(win_idx);
    }

    // 4. Post-ViT norm + Spatial 2x2 Merge + Multimodal Projector
    float *patches = hidden + (vm->has_cls ? (size_t)D : 0u);
    if ((vm->post_ln_w &&
         !vis_layernorm_rows(patches, vm->post_ln_w, vm->post_ln_b, n_patches, D, vm->ln_eps, vm->use_rms_norm, patches)) ||
        (vm->mm_input_norm_w &&
         !vis_layernorm_rows(patches, vm->mm_input_norm_w, NULL, n_patches, D, vm->ln_eps, true, patches))) {
        free(hidden);
        if (tp) tpool_destroy(tp);
        g_tls_vis_vm = prev_tls_vm;
        vis_set_err(err, err_cap, "out of memory in post-ViT norm");
        return false;
    }

    const int mdim = D * M * M;
    float *merged = malloc((size_t)n_merged * (size_t)mdim * sizeof(float));
    float *result = malloc((size_t)n_merged * (size_t)vm->proj_dim * sizeof(float));
    if (!merged || !result) {
        free(merged); free(result); free(hidden);
        if (tp) tpool_destroy(tp);
        g_tls_vis_vm = prev_tls_vm;
        vis_set_err(err, err_cap, "out of memory in spatial merger");
        return false;
    }

    if (vm->kind == RUNNER_VIS_INKLING2V || vm->kind == RUNNER_VIS_QWEN3VL) {
        // Already in (by, bx, dy, dx, D) order!
        memcpy(merged, patches, (size_t)n_merged * (size_t)mdim * sizeof(float));
    } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
        // MoonViT-V2 sd2_tpool: raster (r, c, D) -> (by, bx, dy, dx, D)
        for (int by = 0; by < hm; by++) {
            for (int bx = 0; bx < wm; bx++) {
                float *dst = merged + ((size_t)by * (size_t)wm + (size_t)bx) * (size_t)mdim;
                for (int dy = 0; dy < M; dy++) {
                    for (int dx = 0; dx < M; dx++) {
                        int pr = by * M + dy, pc = bx * M + dx;
                        const float *src = patches + ((size_t)pr * (size_t)wp + (size_t)pc) * (size_t)D;
                        memcpy(dst + (size_t)(dy * M + dx) * (size_t)D, src, (size_t)D * sizeof(float));
                    }
                }
            }
        }
    } else {
        // Pixtral (unfold) & Muse-1.5 (pixel_shuffle permute(0, 2, 1)): channel-outer (D, dy, dx)
        for (int by = 0; by < hm; by++) {
            for (int bx = 0; bx < wm; bx++) {
                float *dst = merged + ((size_t)by * (size_t)wm + (size_t)bx) * (size_t)mdim;
                for (int dy = 0; dy < M; dy++) {
                    for (int dx = 0; dx < M; dx++) {
                        int pr = by * M + dy, pc = bx * M + dx;
                        const float *src = patches + ((size_t)pr * (size_t)wp + (size_t)pc) * (size_t)D;
                        int sub = dy * M + dx;
                        for (int d = 0; d < D; d++) {
                            dst[(size_t)d * (size_t)(M * M) + (size_t)sub] = src[d];
                        }
                    }
                }
            }
        }
    }
    free(hidden);

    bool proj_ok = true;
    if (vm->kind == RUNNER_VIS_INKLING2V) {
        int h1 = (int)vm->mm1_w->ne[1];
        float *mid = malloc((size_t)n_merged * (size_t)h1 * sizeof(float));
        if (!mid) { proj_ok = false; }
        else {
            vis_linear_cpu(tp, vm->mm1_w, vm->mm1_b, merged, n_merged, mdim, h1, mid);
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h1; i++) mid[i] = vis_gelu_exact(mid[i]);
            vis_linear_cpu(tp, vm->mm2_w, vm->mm2_b, mid, n_merged, h1, vm->proj_dim, result);
            free(mid);
        }
    } else if (vm->kind == RUNNER_VIS_QWEN3VL) {
        int h0 = (int)vm->mm0_w->ne[1];
        float *mid = malloc((size_t)n_merged * (size_t)h0 * sizeof(float));
        if (!mid) { proj_ok = false; }
        else {
            vis_linear_cpu(tp, vm->mm0_w, vm->mm0_b, merged, n_merged, mdim, h0, mid);
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h0; i++) mid[i] = vis_gelu_exact(mid[i]);
            vis_linear_cpu(tp, vm->mm2_w, vm->mm2_b, mid, n_merged, h0, vm->proj_dim, result);
            free(mid);
        }
    } else if (vm->kind == RUNNER_VIS_PIXTRAL) {
        int hm0 = (int)vm->mm_patch_merger_w->ne[1];
        int h1  = (int)vm->mm1_w->ne[1];
        float *m0 = malloc((size_t)n_merged * (size_t)hm0 * sizeof(float));
        float *m1 = malloc((size_t)n_merged * (size_t)h1 * sizeof(float));
        if (!m0 || !m1) { free(m0); free(m1); proj_ok = false; }
        else {
            vis_linear_cpu(tp, vm->mm_patch_merger_w, NULL, merged, n_merged, mdim, hm0, m0);
            vis_linear_cpu(tp, vm->mm1_w, vm->mm1_b, m0, n_merged, hm0, h1, m1);
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h1; i++) m1[i] = vis_gelu_tanh(m1[i]);
            vis_linear_cpu(tp, vm->mm2_w, vm->mm2_b, m1, n_merged, h1, vm->proj_dim, result);
            free(m0); free(m1);
        }
    } else if (vm->kind == RUNNER_VIS_MUSE15) {
        int h0 = (int)vm->mm0_w->ne[1];
        int h1 = (int)vm->mm1_w->ne[1];
        float *m0 = malloc((size_t)n_merged * (size_t)h0 * sizeof(float));
        float *m1 = malloc((size_t)n_merged * (size_t)h1 * sizeof(float));
        if (!m0 || !m1) { free(m0); free(m1); proj_ok = false; }
        else {
            vis_linear_cpu(tp, vm->mm0_w, vm->mm0_b, merged, n_merged, mdim, h0, m0);
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h0; i++) m0[i] = vis_gelu_exact(m0[i]);
            vis_linear_cpu(tp, vm->mm1_w, vm->mm1_b, m0, n_merged, h0, h1, m1);
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h1; i++) m1[i] = vis_gelu_exact(m1[i]);
            vis_linear_cpu(tp, vm->mm2_w, vm->mm2_b, m1, n_merged, h1, vm->proj_dim, result);
            // Unweighted perception_emb_norm RMSNorm(1e-5)
            proj_ok = vis_layernorm_rows(result, NULL, NULL, n_merged, vm->proj_dim, 1e-5f, true, result);
            free(m0); free(m1);
        }
    } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
        int h0 = (int)vm->mm0_w->ne[1];
        float *mid = malloc((size_t)n_merged * (size_t)h0 * sizeof(float));
        if (!mid) { proj_ok = false; }
        else {
            vis_linear_cpu(tp, vm->mm0_w, vm->mm0_b, merged, n_merged, mdim, h0, mid);
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h0; i++) mid[i] = vis_gelu_exact(mid[i]);
            vis_linear_cpu(tp, vm->mm2_w, vm->mm2_b, mid, n_merged, h0, vm->proj_dim, result);
            proj_ok = vis_layernorm_rows(result, vm->mm_post_norm_w, NULL, n_merged, vm->proj_dim, proj_eps, true, result);
            free(mid);
        }
    }

    free(merged);
    if (tp) tpool_destroy(tp);
    g_tls_vis_vm = prev_tls_vm;
    if (!proj_ok) {
        free(result);
        vis_set_err(err, err_cap, "out of memory in multimodal projector");
        return false;
    }

    out->data     = result;
    out->n_tokens = n_merged;
    out->proj_dim = vm->proj_dim;
    out->patch_h  = hp;
    out->patch_w  = wp;
    out->merged_h = hm;
    out->merged_w = wm;
    return true;
}

bool runner_vision_encode_chw(runner_vision_model *vm, const float *chw,
                              int img_h, int img_w, bool force_cpu,
                              runner_vision_embed *out, char *err, size_t err_cap) {
    return vis_encode_chw_core(vm, chw, img_h, img_w, force_cpu, NULL, out, err, err_cap);
}

bool runner_vision_lora_forward_frozen(runner_vision_model *vm, const float *chw,
                                       int img_h, int img_w,
                                       bool allow_gpu, bool count_products,
                                       runner_vision_embed *out,
                                       char *err, size_t err_cap) {
    bool ran_gpu = false;
    if (!vis_encode_chw_core(vm, chw, img_h, img_w, !allow_gpu, &ran_gpu, out, err, err_cap))
        return false;
    if (count_products && vm && vm->lora) {
        long n_lin = vm->lora->n_sites > 0 ? vm->lora->n_sites : 1;
        if (ran_gpu) vm->lora->train_dev_fwd  += n_lin;
        else         vm->lora->train_host_fwd += n_lin;
    }
    return true;
}

static size_t vis_cache_budget_bytes(void) {
    const char *e = getenv("RUNNER_VISION_CACHE_MB");
    if (!e || !*e) return (size_t)128u << 20;
    char *end = NULL;
    long mb = strtol(e, &end, 10);
    if (end == e || mb <= 0) return 0;
    if (mb > 16384) mb = 16384;
    return (size_t)mb << 20;
}

static bool vis_lora_is_trainable(const runner_vision_model *vm) {
    if (!vm || !vm->lora) return false;
    const runner_vision_lora *vl = vm->lora;
    for (int i = 0; i < vl->n_sites; i++) {
        if (vl->sites[i].trainable || vl->sites[i].ga || vl->sites[i].gb)
            return true;
    }
    return false;
}

static void vis_cache_key_compute(const runner_vision_model *vm,
                                  const runner_vision_image *img,
                                  uint8_t out_key[32]) {
    vis_sha256_ctx ctx;
    vis_sha256_init(&ctx);
    struct {
        uint64_t load_id;
        uint64_t lora_epoch;
        uint32_t kind;
        int32_t  n_layers, n_embd, qkv_dim, proj_dim, patch_size, image_size, spatial_merge;
        uint32_t ln_eps_bits, proj_ln_eps_bits, rope_theta_bits;
        uint32_t mean_bits[3], std_bits[3];
        uint32_t flags; // bit0=use_rms_norm, bit1=has_cls, bit2=gpu_active, bit3=had_alpha
        int32_t  img_w, img_h;
        uint32_t lora_user_scale_bits;
        int32_t  lora_n_active;
    } hdr;
    memset(&hdr, 0, sizeof hdr);
    hdr.load_id       = vm->load_id;
    hdr.lora_epoch    = vm->lora_epoch;
    hdr.kind          = (uint32_t)vm->kind;
    hdr.n_layers      = vm->n_layers;
    hdr.n_embd        = vm->n_embd;
    hdr.qkv_dim       = vm->qkv_dim;
    hdr.proj_dim      = vm->proj_dim;
    hdr.patch_size    = vm->patch_size;
    hdr.image_size    = vm->image_size;
    hdr.spatial_merge = vm->spatial_merge;
    hdr.ln_eps_bits      = fp_bits_f32(vm->ln_eps);
    hdr.proj_ln_eps_bits = fp_bits_f32(vm->proj_ln_eps);
    hdr.rope_theta_bits  = fp_bits_f32(vm->rope_theta);
    for (int c = 0; c < 3; c++) {
        hdr.mean_bits[c] = fp_bits_f32(vm->image_mean[c]);
        hdr.std_bits[c]  = fp_bits_f32(vm->image_std[c]);
    }
    hdr.flags = (vm->use_rms_norm ? 1u : 0u) |
                (vm->has_cls      ? 2u : 0u) |
                (vm->gpu != NULL  ? 4u : 0u) |
                (img->had_alpha   ? 8u : 0u);
    hdr.img_w = img->width;
    hdr.img_h = img->height;
    hdr.lora_user_scale_bits = vm->lora ? fp_bits_f32(vm->lora->user_scale) : 0u;
    hdr.lora_n_active        = vm->lora ? vm->lora->n_active : 0;
    vis_sha256_update(&ctx, &hdr, sizeof hdr);
    if (vm->lora && vm->lora->n_active > 0) {
        for (int i = 0; i < vm->lora->n_sites; i++) {
            const runner_vision_lora_w *s = &vm->lora->sites[i];
            if (s->r > 0) {
                uint32_t sb[3] = { (uint32_t)i, (uint32_t)s->r, fp_bits_f32(s->scale) };
                vis_sha256_update(&ctx, sb, sizeof sb);
            }
        }
    }
    size_t rgba_bytes = (size_t)img->width * (size_t)img->height * 4u;
    vis_sha256_update(&ctx, img->rgba, rgba_bytes);
    vis_sha256_final(&ctx, out_key);
}

static void vis_cache_detach_locked(runner_vision_model *vm, vis_embed_cache_entry *e) {
    if (e->prev) e->prev->next = e->next;
    else vm->cache_head = e->next;
    if (e->next) e->next->prev = e->prev;
    else vm->cache_tail = e->prev;
    e->prev = e->next = NULL;
}

static void vis_cache_push_front_locked(runner_vision_model *vm, vis_embed_cache_entry *e) {
    e->prev = NULL;
    e->next = vm->cache_head;
    if (vm->cache_head) vm->cache_head->prev = e;
    else vm->cache_tail = e;
    vm->cache_head = e;
}

bool runner_vision_encode_image(runner_vision_model *vm, const runner_vision_image *img,
                                runner_vision_embed *out, char *err, size_t err_cap) {
    float *chw = NULL;
    int h = 0, w = 0;
    if (!runner_vision_preprocess(vm, img, &chw, &h, &w, err, err_cap))
        return false;
    bool ok = runner_vision_encode_chw(vm, chw, h, w, false, out, err, err_cap);
    free(chw);
    if (ok) {
        out->orig_w = img->width;
        out->orig_h = img->height;
    }
    return ok;
}

bool runner_vision_encode_image_cached(runner_vision_model *vm, const runner_vision_image *img,
                                       bool allow_cache, runner_vision_embed *out,
                                       char *err, size_t err_cap) {
    if (!vm || !img || !img->rgba || img->width <= 0 || img->height <= 0 || !out)
        return runner_vision_encode_image(vm, img, out, err, err_cap);
    size_t budget = allow_cache ? vis_cache_budget_bytes() : 0;
    if (budget == 0 || !vm->cache_mu_init || vis_lora_is_trainable(vm))
        return runner_vision_encode_image(vm, img, out, err, err_cap);

    uint8_t key[32];
    vis_cache_key_compute(vm, img, key);

    pthread_mutex_lock(&vm->cache_mu);
    for (vis_embed_cache_entry *e = vm->cache_head; e; e = e->next) {
        if (memcmp(e->key, key, 32) == 0) {
            float *copy = malloc(e->bytes);
            if (!copy) {
                pthread_mutex_unlock(&vm->cache_mu);
                vis_set_err(err, err_cap, "out of memory copying cached vision embedding");
                return false;
            }
            memcpy(copy, e->emb.data, e->bytes);
            vis_cache_detach_locked(vm, e);
            vis_cache_push_front_locked(vm, e);
            vm->cache_hits++;
            *out = e->emb;
            out->data = copy;
            pthread_mutex_unlock(&vm->cache_mu);
            return true;
        }
    }
    vm->cache_misses++;
    pthread_mutex_unlock(&vm->cache_mu);

    if (!runner_vision_encode_image(vm, img, out, err, err_cap))
        return false;

    size_t eb = (size_t)out->n_tokens * (size_t)out->proj_dim * sizeof(float);
    if (eb == 0 || eb > budget || !out->data || vis_lora_is_trainable(vm))
        return true;

    pthread_mutex_lock(&vm->cache_mu);
    for (vis_embed_cache_entry *e = vm->cache_head; e; e = e->next) {
        if (memcmp(e->key, key, 32) == 0) {
            vis_cache_detach_locked(vm, e);
            vis_cache_push_front_locked(vm, e);
            pthread_mutex_unlock(&vm->cache_mu);
            return true;
        }
    }
    vis_embed_cache_entry *ne = calloc(1, sizeof *ne);
    float *ecopy = ne ? malloc(eb) : NULL;
    if (!ne || !ecopy) {
        free(ecopy);
        free(ne);
        pthread_mutex_unlock(&vm->cache_mu);
        return true;
    }
    while (vm->cache_tail && vm->cache_bytes + eb > budget) {
        vis_embed_cache_entry *victim = vm->cache_tail;
        vis_cache_detach_locked(vm, victim);
        if (vm->cache_bytes >= victim->bytes) vm->cache_bytes -= victim->bytes;
        else vm->cache_bytes = 0;
        runner_vision_embed_free(&victim->emb);
        free(victim);
    }
    memcpy(ne->key, key, 32);
    memcpy(ecopy, out->data, eb);
    ne->emb = *out;
    ne->emb.data = ecopy;
    ne->bytes = eb;
    vis_cache_push_front_locked(vm, ne);
    vm->cache_bytes += eb;
    pthread_mutex_unlock(&vm->cache_mu);
    return true;
}

// ============================================================================
// 5. Multimodal Token Expansion, 3D M-RoPE Builder & JSON Image Extraction
// ============================================================================

static _Atomic uint64_t g_mm_turn_epoch = 1;

void runner_mm_turn_free(runner_mm_turn *mm) {
    if (!mm) return;
    for (int i = 0; i < mm->n_spans; i++) {
        free(mm->spans[i].embeds);
        free(mm->spans[i].d_embeds);
    }
    free(mm->spans);
    free(mm->mrope_pos);
    free(mm);
}

static int32_t vis_find_special_id(tokenizer *tok, const char *sp, int32_t fallback) {
    if (tok && tok->tokens && sp && *sp) {
        size_t slen = strlen(sp);
        unsigned char b = (unsigned char)sp[0];
        for (int i = tok->sb_off[b]; i < tok->sb_off[b + 1]; i++) {
            int id = tok->special_ids[i];
            if (id >= 0 && id < tok->n_vocab &&
                tok->tokens[id].n == (uint64_t)slen &&
                tok->tokens[id].s &&
                memcmp(tok->tokens[id].s, sp, slen) == 0)
                return (int32_t)id;
        }
        for (int id = 0; id < tok->n_vocab; id++) {
            if (tok->tokens[id].n == (uint64_t)slen &&
                tok->tokens[id].s &&
                memcmp(tok->tokens[id].s, sp, slen) == 0)
                return (int32_t)id;
        }
        if (tok->n_vocab > 0 && fallback >= tok->n_vocab) return -1;
    }
    return fallback;
}

int32_t runner_vision_marker_id(const runner_vision_model *vm, tokenizer *tok) {
    if (!vm) return -1;
    if (vm->kind == RUNNER_VIS_INKLING2V) return vis_find_special_id(tok, "<|unused_200054|>", 200054);
    if (vm->kind == RUNNER_VIS_QWEN3VL)   return vis_find_special_id(tok, "<|image_pad|>", 248056);
    if (vm->kind == RUNNER_VIS_PIXTRAL)   return vis_find_special_id(tok, "[IMG]", 10);
    if (vm->kind == RUNNER_VIS_MUSE15)    return vis_find_special_id(tok, "<|patch|>", 200092);
    if (vm->kind == RUNNER_VIS_KIMI_K3)   return vis_find_special_id(tok, "<|media_pad|>", 163605);
    return -1;
}

static int vis_kimi_encode_image_hdr(tokenizer *tok, int orig_w, int orig_h, int32_t out_ids[32]) {
    if (!tok || !tok->tokens || !tok->encode_fn) return 0;
    char hdr[64];
    if (orig_w > 0 && orig_h > 0)
        snprintf(hdr, sizeof hdr, "image %dx%d", orig_w, orig_h);
    else
        snprintf(hdr, sizeof hdr, "image");
    int n = tok->encode_fn(tok, hdr, out_ids, 32, false, false);
    return n > 0 ? n : 0;
}

bool runner_vision_expand_tokens(const runner_vision_model *vm, tokenizer *tok,
                                 const int32_t *in_toks, int n_in,
                                 const runner_vision_embed *embs, int n_images,
                                 int32_t **out_toks, int *out_n,
                                 runner_mm_turn **out_mm,
                                 char *err, size_t err_cap) {
    if (!vm || !in_toks || n_in <= 0 || !embs || n_images <= 0 || !out_toks || !out_n || !out_mm) {
        vis_set_err(err, err_cap, "invalid arguments to runner_vision_expand_tokens");
        return false;
    }
    *out_toks = NULL;
    *out_n = 0;
    *out_mm = NULL;

    int32_t marker_id = -1, start_id = -1, cont_id = -1, end_id = -1, brk_id = -1;
    if (vm->kind == RUNNER_VIS_INKLING2V) {
        marker_id = vis_find_special_id(tok, "<|unused_200054|>", 200054);
    } else if (vm->kind == RUNNER_VIS_QWEN3VL) {
        marker_id = vis_find_special_id(tok, "<|image_pad|>", 248056);
    } else if (vm->kind == RUNNER_VIS_PIXTRAL) {
        marker_id = vis_find_special_id(tok, "[IMG]", 10);
        brk_id    = vis_find_special_id(tok, "[IMG_BREAK]", 12);
        end_id    = vis_find_special_id(tok, "[IMG_END]", 13);
    } else if (vm->kind == RUNNER_VIS_MUSE15) {
        marker_id = vis_find_special_id(tok, "<|patch|>", 200092);
        start_id  = vis_find_special_id(tok, "<|image_start|>", 200080);
        end_id    = vis_find_special_id(tok, "<|image_end|>", 200081);
    } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
        marker_id = vis_find_special_id(tok, "<|media_pad|>", 163605);
        start_id  = vis_find_special_id(tok, "<|media_begin|>", 163602);
        cont_id   = vis_find_special_id(tok, "<|media_content|>", 163603);
        end_id    = vis_find_special_id(tok, "<|media_end|>", 163604);
    }

    int n_found = 0;
    size_t extra = 0;
    for (int i = 0; i < n_in; i++) {
        if (in_toks[i] == marker_id) {
            if (n_found < n_images) {
                const runner_vision_embed *e = &embs[n_found];
                if (vm->kind == RUNNER_VIS_PIXTRAL)
                    extra += (size_t)(e->merged_h * (e->merged_w + 1));
                else if (vm->kind == RUNNER_VIS_MUSE15)
                    extra += (size_t)e->n_tokens + 2u;
                else if (vm->kind == RUNNER_VIS_KIMI_K3)
                    extra += (size_t)e->n_tokens + 36u;
                else
                    extra += (size_t)e->n_tokens;
            }
            n_found++;
        }
    }
    if (n_found != n_images) {
        vis_set_err(err, err_cap,
                    "prompt carries %d vision placeholder token(s) (id %d), but %d image(s) were supplied",
                    n_found, (int)marker_id, n_images);
        return false;
    }

    int32_t *toks = malloc(((size_t)n_in + extra + 8u) * sizeof(int32_t));
    runner_mm_turn *mm = calloc(1, sizeof *mm);
    runner_mm_span *spans = calloc((size_t)n_images, sizeof *spans);
    if (!toks || !mm || !spans) {
        free(toks); free(mm); free(spans);
        vis_set_err(err, err_cap, "out of memory expanding vision tokens");
        return false;
    }
    mm->spans = spans;
    mm->n_spans = n_images;
    mm->epoch = atomic_fetch_add_explicit(&g_mm_turn_epoch, 1, memory_order_relaxed);

    int w = 0, img_i = 0;
    for (int i = 0; i < n_in; i++) {
        if (in_toks[i] != marker_id) {
            toks[w++] = in_toks[i];
            continue;
        }
        const runner_vision_embed *e = &embs[img_i];
        size_t eb = (size_t)e->n_tokens * (size_t)e->proj_dim * sizeof(float);
        float *ecopy = malloc(eb);
        if (!ecopy) {
            free(toks);
            runner_mm_turn_free(mm);
            vis_set_err(err, err_cap, "out of memory copying vision embeddings");
            return false;
        }
        if (e->data) memcpy(ecopy, e->data, eb);
        else memset(ecopy, 0, eb);
        runner_mm_span *sp = &mm->spans[img_i++];
        sp->n_tokens   = e->n_tokens;
        sp->merged_h   = e->merged_h;
        sp->merged_w   = e->merged_w;
        sp->proj_dim   = e->proj_dim;
        sp->pixtral_2d = (vm->kind == RUNNER_VIS_PIXTRAL);
        sp->embeds     = ecopy;

        if (vm->kind == RUNNER_VIS_PIXTRAL) {
            sp->pos_start = w;
            for (int r = 0; r < e->merged_h; r++) {
                for (int c = 0; c < e->merged_w; c++) toks[w++] = marker_id;
                toks[w++] = (r + 1 < e->merged_h) ? brk_id : end_id;
            }
        } else if (vm->kind == RUNNER_VIS_PIXTRAL && (brk_id < 0 || end_id < 0)) {
            free(toks);
            runner_mm_turn_free(mm);
            vis_set_err(err, err_cap, "tokenizer lacks Pixtral [IMG_BREAK] / [IMG_END] tokens");
            return false;
        } else if (vm->kind == RUNNER_VIS_MUSE15) {
            bool can_wrap = (start_id >= 0 && end_id >= 0);
            bool has_wrap = can_wrap && (i > 0 && in_toks[i - 1] == start_id &&
                                         i + 1 < n_in && in_toks[i + 1] == end_id);
            if (can_wrap && !has_wrap) toks[w++] = start_id;
            sp->pos_start = w;
            for (int k = 0; k < e->n_tokens; k++) toks[w++] = marker_id;
            if (can_wrap && !has_wrap) toks[w++] = end_id;
        } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
            bool can_wrap = (start_id >= 0 && cont_id >= 0 && end_id >= 0);
            bool has_wrap = can_wrap && (i > 0 && in_toks[i - 1] == cont_id &&
                                         i + 1 < n_in && in_toks[i + 1] == end_id);
            if (can_wrap && !has_wrap) {
                toks[w++] = start_id;
                int32_t hdr_ids[32];
                int nhdr = vis_kimi_encode_image_hdr(tok, e->orig_w, e->orig_h, hdr_ids);
                for (int h = 0; h < nhdr; h++) toks[w++] = hdr_ids[h];
                toks[w++] = cont_id;
            }
            sp->pos_start = w;
            for (int k = 0; k < e->n_tokens; k++) toks[w++] = marker_id;
            if (can_wrap && !has_wrap) toks[w++] = end_id;
        } else {
            sp->pos_start = w;
            for (int k = 0; k < e->n_tokens; k++) toks[w++] = marker_id;
        }
    }

    if (vm->kind == RUNNER_VIS_QWEN3VL) {
        int32_t *mp = malloc((size_t)w * 3u * sizeof(int32_t));
        if (!mp) {
            free(toks);
            runner_mm_turn_free(mm);
            vis_set_err(err, err_cap, "out of memory allocating M-RoPE table");
            return false;
        }
        int cur = 0, p = 0;
        for (int s = 0; s < mm->n_spans; s++) {
            const runner_mm_span *sp = &mm->spans[s];
            while (p < sp->pos_start) {
                mp[3 * p + 0] = cur;
                mp[3 * p + 1] = cur;
                mp[3 * p + 2] = cur;
                cur++;
                p++;
            }
            for (int r = 0; r < sp->merged_h; r++) {
                for (int c = 0; c < sp->merged_w; c++) {
                    mp[3 * p + 0] = cur;
                    mp[3 * p + 1] = cur + r;
                    mp[3 * p + 2] = cur + c;
                    p++;
                }
            }
            cur += (sp->merged_h > sp->merged_w) ? sp->merged_h : sp->merged_w;
        }
        while (p < w) {
            mp[3 * p + 0] = cur;
            mp[3 * p + 1] = cur;
            mp[3 * p + 2] = cur;
            cur++;
            p++;
        }
        mm->mrope_active = true;
        mm->mrope_n      = w;
        mm->mrope_delta  = cur - w;
        mm->mrope_pos    = mp;
    }

    *out_toks = toks;
    *out_n    = w;
    *out_mm   = mm;
    return true;
}

static const jv *vis_jv_get(const jv *obj, const char *key) {
    if (!obj || obj->type != J_OBJ) return NULL;
    for (int i = 0; i < obj->n; i++)
        if (strcmp(obj->keys[i], key) == 0) return obj->items[i];
    return NULL;
}

static const char *vis_jv_str(const jv *v, const char *dflt) {
    return (v && v->type == J_STR) ? v->str : dflt;
}

static bool vis_decode_json_image_part(const jv *part, runner_vision_image *img,
                                       char *err, size_t err_cap) {
    const char *t = vis_jv_str(vis_jv_get(part, "type"), "");
    const char *uri = NULL;
    if (!strcmp(t, "image_url") || !strcmp(t, "input_image")) {
        const jv *iu = vis_jv_get(part, "image_url");
        if (iu && iu->type == J_STR) uri = iu->str;
        else if (iu && iu->type == J_OBJ) uri = vis_jv_str(vis_jv_get(iu, "url"), NULL);
        if (!uri) uri = vis_jv_str(vis_jv_get(part, "url"), NULL);
    } else if (!strcmp(t, "image")) {
        const jv *src = vis_jv_get(part, "source");
        if (src && src->type == J_OBJ) {
            const char *st = vis_jv_str(vis_jv_get(src, "type"), "");
            if (!strcmp(st, "base64")) {
                const char *data = vis_jv_str(vis_jv_get(src, "data"), NULL);
                if (!data || !*data) {
                    vis_set_err(err, err_cap, "image.source.data must be a non-empty base64 string");
                    return false;
                }
                uint8_t *raw = NULL;
                size_t raw_n = 0;
                if (!vis_b64_decode(data, strlen(data), &raw, &raw_n)) {
                    vis_set_err(err, err_cap, "invalid base64 in image.source.data");
                    return false;
                }
                bool ok = runner_vision_decode_image_bytes(raw, raw_n, img, err, err_cap);
                free(raw);
                return ok;
            } else if (!strcmp(st, "url")) {
                uri = vis_jv_str(vis_jv_get(src, "url"), NULL);
            } else {
                vis_set_err(err, err_cap, "image.source.type must be 'base64' or 'url'");
                return false;
            }
        } else {
            uri = vis_jv_str(vis_jv_get(part, "image"), NULL);
            if (!uri) uri = vis_jv_str(vis_jv_get(part, "url"), NULL);
        }
    }
    if (!uri || !*uri) {
        vis_set_err(err, err_cap, "image part is missing a valid url or base64 data URI");
        return false;
    }
    if (!strncmp(uri, "http://", 7) || !strncmp(uri, "https://", 8)) {
        vis_set_err(err, err_cap, "remote http(s) image URLs are not fetched by the server; send a data:image/...;base64,... URI");
        return false;
    }
    if (!strncmp(uri, "file://", 7)) uri += 7;
    return runner_vision_decode_image_file(uri, img, err, err_cap);
}

bool runner_vision_json_has_images(const struct jv *arr) {
    if (!arr || arr->type != J_ARR) return false;
    for (int i = 0; i < arr->n; i++) {
        const jv *msg = arr->items[i];
        if (!msg || msg->type != J_OBJ) continue;
        const char *mt = vis_jv_str(vis_jv_get(msg, "type"), "");
        if (!strcmp(mt, "image_url") || !strcmp(mt, "input_image") || !strcmp(mt, "image"))
            return true;
        const jv *content = vis_jv_get(msg, "content");
        if (!content || content->type != J_ARR) continue;
        for (int k = 0; k < content->n; k++) {
            const jv *part = content->items[k];
            if (!part || part->type != J_OBJ) continue;
            const char *t = vis_jv_str(vis_jv_get(part, "type"), "");
            if (!strcmp(t, "image_url") || !strcmp(t, "input_image") || !strcmp(t, "image"))
                return true;
        }
    }
    return false;
}

bool runner_vision_extract_json_images_cached(runner_vision_model *vm, const struct jv *arr,
                                              const char *surface, bool allow_cache,
                                              runner_vision_embed **out_embs, int *out_n,
                                              char *err, size_t err_cap) {
    (void)surface;
    *out_embs = NULL;
    *out_n = 0;
    if (!arr || arr->type != J_ARR) return true;

    int cap = 0, n = 0;
    runner_vision_embed *embs = NULL;

    for (int i = 0; i < arr->n; i++) {
        const jv *msg = arr->items[i];
        if (!msg || msg->type != J_OBJ) continue;
        const jv *content = vis_jv_get(msg, "content");
        if (!content || content->type != J_ARR) continue;
        const char *role = vis_jv_str(vis_jv_get(msg, "role"), "user");
        for (int k = 0; k < content->n; k++) {
            const jv *part = content->items[k];
            if (!part || part->type != J_OBJ) continue;
            const char *t = vis_jv_str(vis_jv_get(part, "type"), "");
            if (strcmp(t, "image_url") && strcmp(t, "input_image") && strcmp(t, "image"))
                continue;
            if (!vm) {
                vis_set_err(err, err_cap, "request contains an image part, but no --mmproj vision encoder is loaded");
                goto fail;
            }
            if (strcmp(role, "user") && strcmp(role, "tool")) {
                vis_set_err(err, err_cap, "image content parts are only supported in user or tool messages");
                goto fail;
            }
            runner_vision_image img = {0};
            if (!vis_decode_json_image_part(part, &img, err, err_cap))
                goto fail;
            if (n == cap) {
                int nc = cap ? cap * 2 : 4;
                runner_vision_embed *ne = realloc(embs, (size_t)nc * sizeof *ne);
                if (!ne) {
                    runner_vision_image_free(&img);
                    vis_set_err(err, err_cap, "out of memory growing vision embed list");
                    goto fail;
                }
                embs = ne;
                cap = nc;
            }
            memset(&embs[n], 0, sizeof embs[n]);
            bool ok = runner_vision_encode_image_cached(vm, &img, allow_cache, &embs[n], err, err_cap);
            runner_vision_image_free(&img);
            if (!ok) goto fail;
            n++;
        }
    }

    *out_embs = embs;
    *out_n = n;
    return true;

fail:
    for (int j = 0; j < n; j++) runner_vision_embed_free(&embs[j]);
    free(embs);
    return false;
}

bool runner_vision_extract_json_images(runner_vision_model *vm, const struct jv *arr,
                                       const char *surface,
                                       runner_vision_embed **out_embs, int *out_n,
                                       char *err, size_t err_cap) {
    return runner_vision_extract_json_images_cached(vm, arr, surface, true, out_embs, out_n, err, err_cap);
}

bool runner_vision_count_json_tokens(const runner_vision_model *vm, tokenizer *tok,
                                     const struct jv *arr,
                                     const int32_t *in_toks, int n_in, int *out_n,
                                     char *err, size_t err_cap) {
    if (!in_toks || n_in <= 0 || !out_n) return false;
    *out_n = n_in;
    if (!arr || arr->type != J_ARR) return true;

    typedef struct { int mh, mw, n_tok, orig_w, orig_h; } img_geom;
    img_geom *geoms = NULL;
    int cap = 0, n_images = 0;

    for (int i = 0; i < arr->n; i++) {
        const jv *msg = arr->items[i];
        if (!msg || msg->type != J_OBJ) continue;
        const jv *content = vis_jv_get(msg, "content");
        if (!content || content->type != J_ARR) continue;
        const char *role = vis_jv_str(vis_jv_get(msg, "role"), "user");
        for (int k = 0; k < content->n; k++) {
            const jv *part = content->items[k];
            if (!part || part->type != J_OBJ) continue;
            const char *t = vis_jv_str(vis_jv_get(part, "type"), "");
            if (strcmp(t, "image_url") && strcmp(t, "input_image") && strcmp(t, "image"))
                continue;
            if (!vm) {
                free(geoms);
                vis_set_err(err, err_cap, "request contains an image part, but no --mmproj vision encoder is loaded");
                return false;
            }
            if (strcmp(role, "user") && strcmp(role, "tool")) {
                free(geoms);
                vis_set_err(err, err_cap, "image content parts are only supported in user or tool messages");
                return false;
            }
            runner_vision_image img = {0};
            if (!vis_decode_json_image_part(part, &img, err, err_cap)) {
                free(geoms);
                return false;
            }
            int mh = 0, mw = 0, nt = 0, ow = img.width, oh = img.height;
            bool gok = runner_vision_image_geometry(vm, img.height, img.width, NULL, NULL, &mh, &mw, &nt);
            runner_vision_image_free(&img);
            if (!gok) {
                free(geoms);
                vis_set_err(err, err_cap, "invalid image geometry for vision encoder");
                return false;
            }
            if (n_images == cap) {
                int nc = cap ? cap * 2 : 4;
                img_geom *ng = realloc(geoms, (size_t)nc * sizeof *ng);
                if (!ng) {
                    free(geoms);
                    vis_set_err(err, err_cap, "out of memory counting vision tokens");
                    return false;
                }
                geoms = ng;
                cap = nc;
            }
            geoms[n_images++] = (img_geom){ mh, mw, nt, ow, oh };
        }
    }
    if (n_images == 0) {
        free(geoms);
        return true;
    }

    int32_t marker_id = -1, start_id = -1, cont_id = -1, end_id = -1, brk_id = -1;
    if (vm->kind == RUNNER_VIS_INKLING2V) {
        marker_id = vis_find_special_id(tok, "<|unused_200054|>", 200054);
    } else if (vm->kind == RUNNER_VIS_QWEN3VL) {
        marker_id = vis_find_special_id(tok, "<|image_pad|>", 248056);
    } else if (vm->kind == RUNNER_VIS_PIXTRAL) {
        marker_id = vis_find_special_id(tok, "[IMG]", 10);
        brk_id    = vis_find_special_id(tok, "[IMG_BREAK]", 12);
        end_id    = vis_find_special_id(tok, "[IMG_END]", 13);
        if (brk_id < 0 || end_id < 0) {
            free(geoms);
            vis_set_err(err, err_cap, "tokenizer lacks Pixtral [IMG_BREAK] / [IMG_END] tokens");
            return false;
        }
    } else if (vm->kind == RUNNER_VIS_MUSE15) {
        marker_id = vis_find_special_id(tok, "<|patch|>", 200092);
        start_id  = vis_find_special_id(tok, "<|image_start|>", 200080);
        end_id    = vis_find_special_id(tok, "<|image_end|>", 200081);
    } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
        marker_id = vis_find_special_id(tok, "<|media_pad|>", 163605);
        start_id  = vis_find_special_id(tok, "<|media_begin|>", 163602);
        cont_id   = vis_find_special_id(tok, "<|media_content|>", 163603);
        end_id    = vis_find_special_id(tok, "<|media_end|>", 163604);
    }

    int n_found = 0, w = 0;
    for (int i = 0; i < n_in; i++) {
        if (in_toks[i] != marker_id) {
            w++;
            continue;
        }
        if (n_found < n_images) {
            img_geom g = geoms[n_found];
            if (vm->kind == RUNNER_VIS_PIXTRAL) {
                w += g.mh * (g.mw + 1);
            } else if (vm->kind == RUNNER_VIS_MUSE15) {
                bool can_wrap = (start_id >= 0 && end_id >= 0);
                bool has_wrap = can_wrap && (i > 0 && in_toks[i - 1] == start_id &&
                                             i + 1 < n_in && in_toks[i + 1] == end_id);
                w += g.n_tok + (can_wrap && !has_wrap ? 2 : 0);
            } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
                bool can_wrap = (start_id >= 0 && cont_id >= 0 && end_id >= 0);
                bool has_wrap = can_wrap && (i > 0 && in_toks[i - 1] == cont_id &&
                                             i + 1 < n_in && in_toks[i + 1] == end_id);
                int32_t hdr_ids[32];
                int nhdr = (can_wrap && !has_wrap) ? vis_kimi_encode_image_hdr(tok, g.orig_w, g.orig_h, hdr_ids) : 0;
                w += g.n_tok + (can_wrap && !has_wrap ? (3 + nhdr) : 0);
            } else {
                w += g.n_tok;
            }
        }
        n_found++;
    }
    free(geoms);
    if (n_found != n_images) {
        vis_set_err(err, err_cap,
                    "prompt carries %d vision placeholder token(s) (id %d), but %d image(s) were supplied",
                    n_found, (int)marker_id, n_images);
        return false;
    }
    *out_n = w;
    return true;
}

// ============================================================================
// 6. Vision LoRA (ViT Blocks + Multimodal Projector): Serving, Taped Forward & Backward
// ============================================================================

bool runner_vision_lora_is_tensor_name(const char *tname) {
    if (!tname) return false;
    return strncmp(tname, "v.blk.", 6) == 0 || strncmp(tname, "mm.", 3) == 0;
}

static void vis_lora_site_free_bufs(runner_vision_lora_w *s) {
    free(s->a);  s->a  = NULL;
    free(s->b);  s->b  = NULL;
    free(s->ga); s->ga = NULL;
    free(s->gb); s->gb = NULL;
    free(s->ma); s->ma = NULL;
    free(s->va); s->va = NULL;
    free(s->mb); s->mb = NULL;
    free(s->vb); s->vb = NULL;
    s->r = 0;
    s->trainable = false;
    s->scale = 0.0f;
}

static void vis_lora_add_site(runner_vision_lora *vl, const gguf_tensor *t, bool is_proj) {
    if (!t || t->n_dims != 2 || vl->n_sites >= RUNNER_VISION_MAX_LORA_SITES) return;
    runner_vision_lora_w *s = &vl->sites[vl->n_sites++];
    memset(s, 0, sizeof *s);
    s->base = t;
    snprintf(s->name, sizeof s->name, "%.*s", (int)sizeof s->name - 1, t->name);
    s->is_proj = is_proj;
    s->n_in = (int)t->ne[0];
    s->n_out = (int)t->ne[1];
}

bool runner_vision_lora_ensure(runner_vision_model *vm, float alpha, float user_scale) {
    if (!vm) return false;
    if (!vm->lora) {
        runner_vision_lora *vl = calloc(1, sizeof *vl);
        if (!vl) return false;
        for (int b = 0; b < vm->n_layers; b++) {
            const runner_vision_block *blk = &vm->blocks[b];
            vis_lora_add_site(vl, blk->attn_qkv_w, false);
            vis_lora_add_site(vl, blk->attn_q_w,   false);
            vis_lora_add_site(vl, blk->attn_k_w,   false);
            vis_lora_add_site(vl, blk->attn_v_w,   false);
            vis_lora_add_site(vl, blk->attn_out_w, false);
            vis_lora_add_site(vl, blk->ffn_gate_w, false);
            vis_lora_add_site(vl, blk->ffn_up_w,   false);
            vis_lora_add_site(vl, blk->ffn_down_w, false);
        }
        vis_lora_add_site(vl, vm->mm_patch_merger_w, true);
        vis_lora_add_site(vl, vm->mm0_w,             true);
        vis_lora_add_site(vl, vm->mm1_w,             true);
        vis_lora_add_site(vl, vm->mm2_w,             true);
        vm->lora = vl;
    }
    vm->lora->alpha = alpha;
    vm->lora->user_scale = user_scale;
    return true;
}

void runner_vision_lora_clear(runner_vision_model *vm) {
    if (!vm || !vm->lora) return;
    runner_vision_lora *vl = vm->lora;
    for (int i = 0; i < vl->n_sites; i++) vis_lora_site_free_bufs(&vl->sites[i]);
    vl->n_active = 0;
    vm->lora_epoch++;
}

void runner_vision_lora_set_user_scale(runner_vision_model *vm, float user_scale) {
    if (!vm || !vm->lora) return;
    runner_vision_lora *vl = vm->lora;
    vl->user_scale = user_scale;
    for (int i = 0; i < vl->n_sites; i++) {
        runner_vision_lora_w *s = &vl->sites[i];
        if (s->r > 0) s->scale = (vl->alpha / (float)s->r) * user_scale;
    }
    vm->lora_epoch++;
}

bool runner_vision_lora_parse_tensor(runner_vision_model *vm, const gguf_tensor *t,
                                     uint64_t *id_inout, char *err, size_t err_cap) {
    if (!vm || !vm->lora || !t) {
        vis_set_err(err, err_cap, "vision LoRA table not initialized");
        return false;
    }
    const char *suf_a = ".lora_a", *suf_b = ".lora_b";
    size_t tn = strlen(t->name);
    char side = 0;
    if (tn > 7 && strcmp(t->name + tn - 7, suf_a) == 0) side = 'a';
    else if (tn > 7 && strcmp(t->name + tn - 7, suf_b) == 0) side = 'b';
    else {
        vis_set_err(err, err_cap, "adapter tensor '%s' does not end in .lora_a or .lora_b", t->name);
        return false;
    }
    char bname[128];
    size_t blen = tn - 7;
    if (blen >= sizeof bname) {
        vis_set_err(err, err_cap, "adapter tensor name '%s' is too long", t->name);
        return false;
    }
    memcpy(bname, t->name, blen);
    bname[blen] = 0;

    runner_vision_lora_w *site = NULL;
    for (int i = 0; i < vm->lora->n_sites; i++) {
        if (strcmp(vm->lora->sites[i].name, bname) == 0) {
            site = &vm->lora->sites[i];
            break;
        }
    }
    if (!site) {
        vis_set_err(err, err_cap, "adapter tensor '%s' targets '%s', which is not a hooked vision projection in %s",
                    t->name, bname, vm->proj_type);
        return false;
    }
    if (t->type != T_F32 && t->type != T_F16 && t->type != T_BF16) {
        vis_set_err(err, err_cap, "adapter tensor '%s' must be F32, F16 or BF16", t->name);
        return false;
    }
    uint64_t n_in = (uint64_t)site->n_in, n_out = (uint64_t)site->n_out;
    uint64_t r = (side == 'a') ? t->ne[1] : t->ne[0];
    uint64_t want0 = (side == 'a') ? n_in : r;
    uint64_t want1 = (side == 'a') ? r : n_out;
    if (t->n_dims != 2 || r < 1 || r > RUNNER_VISION_LORA_R_MAX ||
        t->ne[0] != want0 || t->ne[1] != want1) {
        vis_set_err(err, err_cap, "adapter tensor '%s' is %u-D [%llu,%llu]; base '%s' is [%llu,%llu]",
                    t->name, t->n_dims, (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
                    bname, (unsigned long long)n_in, (unsigned long long)n_out);
        return false;
    }
    if (site->r && site->r != (int)r) {
        vis_set_err(err, err_cap, "adapter '%s' rank %llu disagrees with its pair (rank %d)",
                    t->name, (unsigned long long)r, site->r);
        return false;
    }
    if (side == 'a' ? site->a != NULL : site->b != NULL) {
        vis_set_err(err, err_cap, "adapter declares lora_%c for '%s' twice", side, bname);
        return false;
    }
    size_t row_sz = ggml_row_size((int)t->type, (int64_t)t->ne[0]);
    if (row_sz == 0 || t->ne[1] > t->nbytes / row_sz) {
        vis_set_err(err, err_cap, "adapter tensor '%s' has truncated byte payload", t->name);
        return false;
    }
    size_t n_el = (size_t)t->ne[0] * (size_t)t->ne[1];
    float *dat = malloc(n_el * sizeof(float));
    if (!dat) {
        vis_set_err(err, err_cap, "out of memory loading '%s'", t->name);
        return false;
    }
    for (uint64_t row = 0; row < t->ne[1]; row++) {
        dequant_row((int)t->type, (const uint8_t *)t->data + row * row_sz,
                    dat + row * t->ne[0], (int)t->ne[0]);
    }
    for (size_t i = 0; i < n_el; i++) {
        if (!fp_isfinite(dat[i])) {
            free(dat);
            vis_set_err(err, err_cap, "adapter tensor '%s' contains non-finite value", t->name);
            return false;
        }
    }
    site->r = (int)r;
    if (side == 'a') site->a = dat;
    else             site->b = dat;
    if (id_inout) {
        uint64_t id = *id_inout;
        for (size_t i = 0; i < n_el; i++) {
            uint32_t bits;
            memcpy(&bits, &dat[i], 4);
            id = (id ^ bits) * 0x100000001B3ull;
        }
        *id_inout = id;
    }
    return true;
}

bool runner_vision_lora_finalize_load(runner_vision_model *vm, char *err, size_t err_cap) {
    if (!vm || !vm->lora) return true;
    runner_vision_lora *vl = vm->lora;
    int active = 0;
    for (int i = 0; i < vl->n_sites; i++) {
        runner_vision_lora_w *s = &vl->sites[i];
        if (!s->r) continue;
        if (!s->a || !s->b) {
            vis_set_err(err, err_cap, "adapter has only half of lora_a/lora_b pair for '%s'", s->name);
            return false;
        }
        s->scale = (vl->alpha / (float)s->r) * vl->user_scale;
        active++;
    }
    vl->n_active = active;
    vm->lora_epoch++;
    return true;
}

bool runner_vision_lora_train_configure(runner_vision_model *vm, runner_vision_lora_mode mode,
                                        bool is_resume, int rank, float alpha, float user_scale,
                                        uint64_t seed, int *out_n_adapted, uint64_t *out_n_params,
                                        char *err, size_t err_cap) {
    if (out_n_adapted) *out_n_adapted = 0;
    if (out_n_params)  *out_n_params = 0;
    if (!vm) return true;
    if (rank < 1 || rank > RUNNER_VISION_LORA_R_MAX) {
        vis_set_err(err, err_cap, "vision LoRA rank %d out of range [1, %d]", rank, RUNNER_VISION_LORA_R_MAX);
        return false;
    }
    if (!runner_vision_lora_ensure(vm, alpha, user_scale)) {
        vis_set_err(err, err_cap, "out of memory allocating vision LoRA table");
        return false;
    }
    runner_vision_lora *vl = vm->lora;
    if (vl->n_active == 0) {
        vl->alpha = alpha;
        vl->user_scale = user_scale;
    }
    if (is_resume) {
        // On --resume, active weights came from the checkpoint GGUF and per-site
        // `trainable` flags will be restored accurately by runner_vision_lora_optim_read.
        int n_ad = 0;
        uint64_t n_par = 0;
        for (int i = 0; i < vl->n_sites; i++) {
            runner_vision_lora_w *s = &vl->sites[i];
            s->trainable = (s->r > 0);
            if (s->trainable) {
                n_ad++;
                n_par += (uint64_t)s->r * (uint64_t)(s->n_in + s->n_out);
            }
        }
        if (out_n_adapted) *out_n_adapted = n_ad;
        if (out_n_params)  *out_n_params = n_par;
        return true;
    }

    uint64_t base_st = (seed ? seed : 0x5EEDBA5Eull) ^ 0x71510A5EED55AA11ull;
    int n_ad = 0, active = 0;
    uint64_t n_par = 0;
    for (int i = 0; i < vl->n_sites; i++) {
        runner_vision_lora_w *s = &vl->sites[i];
        bool want = (mode == RUNNER_VIS_LORA_ALL) ||
                    (mode == RUNNER_VIS_LORA_PROJECTOR && s->is_proj);
        if (want) {
            if (s->r == 0) {
                size_t na = (size_t)rank * (size_t)s->n_in;
                size_t nb = (size_t)s->n_out * (size_t)rank;
                s->a = malloc(na * sizeof(float));
                s->b = calloc(nb, sizeof(float));
                if (!s->a || !s->b) {
                    vis_set_err(err, err_cap, "out of memory initializing vision LoRA site '%s'", s->name);
                    return false;
                }
                s->r = rank;
                s->scale = (vl->alpha / (float)rank) * vl->user_scale;
                float sc = 1.0f / sqrtf((float)s->n_in);
                uint64_t st = base_st ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ull);
                for (size_t c = 0; c < na; c++) {
                    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                    s->a[c] = ((float)(int32_t)(uint32_t)(st >> 32) / 2147483648.0f) * sc;
                }
            }
            s->trainable = true;
            n_ad++;
            n_par += (uint64_t)s->r * (uint64_t)(s->n_in + s->n_out);
        } else {
            // Preserve any loaded --lora delta in the forward pass, but freeze it!
            s->trainable = false;
            free(s->ga); s->ga = NULL;
            free(s->gb); s->gb = NULL;
        }
        if (s->r > 0) active++;
    }
    vl->n_active = active;
    vm->lora_epoch++;
    if (out_n_adapted) *out_n_adapted = n_ad;
    if (out_n_params)  *out_n_params = n_par;
    return true;
}

bool runner_vision_lora_train_init(runner_vision_model *vm, runner_vision_lora_mode mode,
                                   int rank, float alpha, float user_scale, uint64_t seed,
                                   int *out_n_adapted, uint64_t *out_n_params) {
    if (vm) runner_vision_lora_clear(vm);
    return runner_vision_lora_train_configure(vm, mode, false, rank, alpha, user_scale, seed,
                                              out_n_adapted, out_n_params, NULL, 0);
}

int runner_vision_lora_n_trainable(const runner_vision_model *vm) {
    if (!vm || !vm->lora || vm->lora->n_active <= 0) return 0;
    int n = 0;
    for (int i = 0; i < vm->lora->n_sites; i++)
        if (vm->lora->sites[i].r > 0 && vm->lora->sites[i].trainable) n++;
    return n;
}

const char *runner_vision_lora_effective_scope(const runner_vision_model *vm) {
    if (!vm || !vm->lora || vm->lora->n_active <= 0) return "off";
    bool any_tower = false, any_proj = false;
    for (int i = 0; i < vm->lora->n_sites; i++) {
        const runner_vision_lora_w *s = &vm->lora->sites[i];
        if (s->r > 0 && s->trainable) {
            if (s->is_proj) any_proj = true;
            else            any_tower = true;
        }
    }
    if (any_tower) return "all";
    if (any_proj)  return "projector";
    return "off";
}

bool runner_vision_lora_grad_alloc(runner_vision_model *vm) {
    if (!vm || !vm->lora || vm->lora->n_active <= 0) return true;
    runner_vision_lora *vl = vm->lora;
    for (int i = 0; i < vl->n_sites; i++) {
        runner_vision_lora_w *s = &vl->sites[i];
        if (!s->r || !s->trainable) {
            free(s->ga); s->ga = NULL;
            free(s->gb); s->gb = NULL;
            continue;
        }
        size_t na = (size_t)s->r * (size_t)s->n_in;
        size_t nb = (size_t)s->n_out * (size_t)s->r;
        if (!s->ga) s->ga = calloc(na, sizeof(float));
        if (!s->gb) s->gb = calloc(nb, sizeof(float));
        if (!s->ga || !s->gb) return false;
    }
    return true;
}

void runner_vision_lora_grad_zero(runner_vision_model *vm) {
    if (!vm || !vm->lora) return;
    runner_vision_lora *vl = vm->lora;
    for (int i = 0; i < vl->n_sites; i++) {
        runner_vision_lora_w *s = &vl->sites[i];
        if (!s->r) continue;
        if (s->ga) memset(s->ga, 0, (size_t)s->r * (size_t)s->n_in * sizeof(float));
        if (s->gb) memset(s->gb, 0, (size_t)s->n_out * (size_t)s->r * sizeof(float));
    }
}

void runner_vision_lora_grad_scale(runner_vision_model *vm, float sc) {
    if (!vm || !vm->lora) return;
    runner_vision_lora *vl = vm->lora;
    for (int i = 0; i < vl->n_sites; i++) {
        runner_vision_lora_w *s = &vl->sites[i];
        if (!s->r) continue;
        size_t na = (size_t)s->r * (size_t)s->n_in;
        size_t nb = (size_t)s->n_out * (size_t)s->r;
        if (s->ga) for (size_t k = 0; k < na; k++) s->ga[k] *= sc;
        if (s->gb) for (size_t k = 0; k < nb; k++) s->gb[k] *= sc;
    }
}

bool runner_vision_lora_grads_finite(const runner_vision_model *vm) {
    if (!vm || !vm->lora) return true;
    const runner_vision_lora *vl = vm->lora;
    for (int i = 0; i < vl->n_sites; i++) {
        const runner_vision_lora_w *s = &vl->sites[i];
        if (!s->r) continue;
        size_t na = (size_t)s->r * (size_t)s->n_in;
        size_t nb = (size_t)s->n_out * (size_t)s->r;
        if (s->ga) for (size_t k = 0; k < na; k++) if (!fp_isfinite(s->ga[k])) return false;
        if (s->gb) for (size_t k = 0; k < nb; k++) if (!fp_isfinite(s->gb[k])) return false;
    }
    return true;
}

void runner_vision_lora_grad_norms(const runner_vision_model *vm,
                                   double *max_l2_inout, double *sum_l2_inout, int *n_layers_inout) {
    if (!vm || !vm->lora || vm->lora->n_active <= 0) return;
    const runner_vision_lora *vl = vm->lora;
    // Group per ViT block (v.blk.0 .. v.blk.{L-1}) plus one group for mm.* projector
    for (int b = 0; b <= vm->n_layers; b++) {
        bool want_proj = (b == vm->n_layers);
        char prefix[32] = "";
        if (!want_proj) snprintf(prefix, sizeof prefix, "v.blk.%d.", b);
        double ss = 0.0;
        bool any = false;
        for (int i = 0; i < vl->n_sites; i++) {
            const runner_vision_lora_w *s = &vl->sites[i];
            if (!s->r || (!s->ga && !s->gb)) continue;
            if (want_proj ? !s->is_proj : (s->is_proj || strncmp(s->name, prefix, strlen(prefix)) != 0))
                continue;
            any = true;
            size_t na = (size_t)s->r * (size_t)s->n_in;
            size_t nb = (size_t)s->n_out * (size_t)s->r;
            if (s->ga) for (size_t k = 0; k < na; k++) ss += (double)s->ga[k] * (double)s->ga[k];
            if (s->gb) for (size_t k = 0; k < nb; k++) ss += (double)s->gb[k] * (double)s->gb[k];
        }
        if (!any) continue;
        double nrm = sqrt(ss);
        if (max_l2_inout && nrm > *max_l2_inout) *max_l2_inout = nrm;
        if (sum_l2_inout) *sum_l2_inout += nrm;
        if (n_layers_inout) (*n_layers_inout)++;
    }
}

static void vis_adam_buf(float *restrict th, const float *restrict g,
                         float *restrict mo, float *restrict vo,
                         size_t n, float lr, float b1, float b2, float eps,
                         float wd, float bc1, float bc2) {
    for (size_t i = 0; i < n; i++) {
        float gi = g[i];
        mo[i] = b1 * mo[i] + (1.0f - b1) * gi;
        vo[i] = b2 * vo[i] + (1.0f - b2) * gi * gi;
        float mh = mo[i] / bc1;
        float vh = vo[i] / bc2;
        th[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * th[i]);
    }
}

void runner_vision_lora_adam_step(runner_vision_model *vm, int step, float lr,
                                  float beta1, float beta2, float eps, float wd) {
    if (!vm || !vm->lora || vm->lora->n_active <= 0) return;
    runner_vision_lora *vl = vm->lora;
    for (int i = 0; i < vl->n_sites; i++) {
        runner_vision_lora_w *s = &vl->sites[i];
        if (!s->r || !s->ga || !s->gb) continue;
        size_t na = (size_t)s->r * (size_t)s->n_in;
        size_t nb = (size_t)s->n_out * (size_t)s->r;
        if (!s->ma) s->ma = calloc(na, sizeof(float));
        if (!s->va) s->va = calloc(na, sizeof(float));
        if (!s->mb) s->mb = calloc(nb, sizeof(float));
        if (!s->vb) s->vb = calloc(nb, sizeof(float));
        if (!s->ma || !s->va || !s->mb || !s->vb) return;
    }
    float bc1 = 1.0f - powf(beta1, (float)step);
    float bc2 = 1.0f - powf(beta2, (float)step);
    for (int i = 0; i < vl->n_sites; i++) {
        runner_vision_lora_w *s = &vl->sites[i];
        if (!s->r || !s->ga || !s->gb) continue;
        size_t na = (size_t)s->r * (size_t)s->n_in;
        size_t nb = (size_t)s->n_out * (size_t)s->r;
        vis_adam_buf(s->a, s->ga, s->ma, s->va, na, lr, beta1, beta2, eps, wd, bc1, bc2);
        vis_adam_buf(s->b, s->gb, s->mb, s->vb, nb, lr, beta1, beta2, eps, wd, bc1, bc2);
    }
    vm->lora_epoch++;
}

// Vision .optim per-site header tags (top 16 bits = tag, low 16 bits = site index i):
// - Trainable active site writes 0x56540000 | i ("VT\0\0" | i).
// - Frozen active site writes 0x56460000 | i ("VF\0\0" | i).
// Ambiguous pre-release intermediate-branch tags (0x564953xx / 0x564954xx) are
// explicitly refused so a resume never silently alters vision_lora scope.
#define VIS_OPTIM_TAG_TRAIN  0x56540000u
#define VIS_OPTIM_TAG_FROZEN 0x56460000u

bool runner_vision_lora_optim_write(const runner_vision_model *vm, FILE *f) {
    if (!vm || !vm->lora || vm->lora->n_active <= 0) return true;
    const runner_vision_lora *vl = vm->lora;
    for (int i = 0; i < vl->n_sites; i++) {
        const runner_vision_lora_w *s = &vl->sites[i];
        if (!s->r) continue;
        uint32_t tag = (s->trainable ? VIS_OPTIM_TAG_TRAIN : VIS_OPTIM_TAG_FROZEN) | (uint32_t)i;
        uint32_t h[4] = { tag, (uint32_t)s->r,
                          (uint32_t)((size_t)s->r * (size_t)s->n_in),
                          (uint32_t)((size_t)s->n_out * (size_t)s->r) };
        if (fwrite(h, sizeof h, 1, f) != 1) return false;
        const float *bufs[4] = { s->ma, s->va, s->mb, s->vb };
        for (int k = 0; k < 4; k++) {
            size_t n = k < 2 ? h[2] : h[3];
            if (bufs[k]) {
                if (fwrite(bufs[k], sizeof(float), n, f) != n) return false;
            } else {
                float z = 0.0f;
                for (size_t c = 0; c < n; c++)
                    if (fwrite(&z, sizeof z, 1, f) != 1) return false;
            }
        }
    }
    return true;
}

bool runner_vision_lora_optim_read(runner_vision_model *vm, FILE *f, char *why, size_t cap) {
    if (!vm || !vm->lora || vm->lora->n_active <= 0) return true;
    runner_vision_lora *vl = vm->lora;
    for (int i = 0; i < vl->n_sites; i++) {
        runner_vision_lora_w *s = &vl->sites[i];
        if (!s->r) continue;
        size_t na = (size_t)s->r * (size_t)s->n_in;
        size_t nb = (size_t)s->n_out * (size_t)s->r;
        uint32_t h[4];
        if (fread(h, sizeof h, 1, f) != 1) {
            snprintf(why, cap, "it ends before vision site %s", s->name);
            return false;
        }
        uint32_t old_vis = 0x56495300u | (uint32_t)i;
        uint32_t old_vit = 0x56495400u | (uint32_t)i;
        if (h[0] == old_vis || h[0] == old_vit) {
            snprintf(why, cap, "it uses an obsolete pre-release vision optimizer tag (%s); start from a fresh checkpoint", s->name);
            return false;
        }
        uint32_t want_train  = VIS_OPTIM_TAG_TRAIN  | (uint32_t)i;
        uint32_t want_frozen = VIS_OPTIM_TAG_FROZEN | (uint32_t)i;
        if ((h[0] != want_train && h[0] != want_frozen) || h[1] != (uint32_t)s->r ||
            h[2] != (uint32_t)na || h[3] != (uint32_t)nb) {
            snprintf(why, cap, "it was written for another vision adapter (%s)", s->name);
            return false;
        }
        s->trainable = (h[0] == want_train);
        if (!s->trainable) {
            free(s->ga); s->ga = NULL;
            free(s->gb); s->gb = NULL;
        } else if (!s->ga || !s->gb) {
            if (!s->ga) s->ga = calloc(na, sizeof(float));
            if (!s->gb) s->gb = calloc(nb, sizeof(float));
            if (!s->ga || !s->gb) {
                snprintf(why, cap, "out of memory for vision gradient buffers");
                return false;
            }
        }
        if (!s->ma) s->ma = calloc(na, sizeof(float));
        if (!s->va) s->va = calloc(na, sizeof(float));
        if (!s->mb) s->mb = calloc(nb, sizeof(float));
        if (!s->vb) s->vb = calloc(nb, sizeof(float));
        if (!s->ma || !s->va || !s->mb || !s->vb) {
            snprintf(why, cap, "out of memory for vision optimizer moments");
            return false;
        }
        if (fread(s->ma, sizeof(float), na, f) != na ||
            fread(s->va, sizeof(float), na, f) != na ||
            fread(s->mb, sizeof(float), nb, f) != nb ||
            fread(s->vb, sizeof(float), nb, f) != nb) {
            snprintf(why, cap, "it ends inside vision site %s", s->name);
            return false;
        }
    }
    return true;
}

// ---- Taped Vision Forward + Analytical Backward Across All 4 Architectures ----

struct runner_vision_tape {
    int    hp, wp, hm, wm;
    int    n_patches, n_merged, n_seq;
    int    D, QD, FF, nh, hd, mdim;
    int    n_win_segs;
    int   *win_idx;     // [n_seq] on Muse-1.5, else NULL
    int   *cu_win;      // [n_win_segs + 1] on Muse-1.5, else NULL
    float *cos_tab;     // [n_seq * hd]
    float *sin_tab;     // [n_seq * hd]
    float **blk_in;     // [n_layers + 1][n_seq * D] block-boundary checkpoints
    float *pre_post_ln; // [n_patches * D] post-ViT (unpermuted) input to post_ln / mm_input_norm
    float *merged;      // [n_merged * mdim] input to multimodal projector
    float *mm0_pre;     // [n_merged * h0] pre-activation output of mm0 / mm_patch_merger
    float *mm1_pre;     // [n_merged * h1] pre-activation output of mm1
    float *mm2_raw;     // [n_merged * proj_dim] pre-perception_emb_norm output of mm2 (Muse-1.5)
};

void runner_vision_tape_free(runner_vision_tape *tp) {
    if (!tp) return;
    if (tp->blk_in) {
        for (int b = 0; b <= RUNNER_VISION_MAX_BLOCKS; b++) free(tp->blk_in[b]);
        free(tp->blk_in);
    }
    free(tp->win_idx);
    free(tp->cu_win);
    free(tp->cos_tab);
    free(tp->sin_tab);
    free(tp->pre_post_ln);
    free(tp->merged);
    free(tp->mm0_pre);
    free(tp->mm1_pre);
    free(tp->mm2_raw);
    free(tp);
}

static bool vis_train_linear_fwd(runner_vision_model *vm, tpool *tp,
                                 const gguf_tensor *W, const gguf_tensor *B,
                                 const float *X, int N, int K, int O, float *Y) {
    bool did_gpu = false;
    if (vm->lora && vm->lora->train_gpu && vm->gpu) {
        if (vm->gpu_mu_init) pthread_mutex_lock(&vm->gpu_mu);
        did_gpu = gpu_vision_linear_fwd(vm->gpu, vm, W, B, X, N, K, O, Y);
        if (vm->gpu_mu_init) pthread_mutex_unlock(&vm->gpu_mu);
        if (did_gpu) vm->lora->train_dev_fwd++;
    }
    if (!did_gpu) {
        if (!vis_linear_cpu_raw(tp, W, B, X, N, K, O, Y)) return false;
        if (vm->lora) vm->lora->train_host_fwd++;
    }
    const runner_vision_lora_w *lw = runner_vision_lora_find(vm, W);
    if (lw) vis_lora_apply_cpu(lw, X, N, K, O, Y);
    return true;
}

typedef struct {
    const gguf_tensor *W;
    const float *dY;
    float *dX;
    int N, K, O;
} vis_bwd_x_job;

static void vis_bwd_x_worker(void *ctx, int n0, int n1) {
    const vis_bwd_x_job *J = (const vis_bwd_x_job *)ctx;
    const int K = J->K, O = J->O, type = (int)J->W->type;
    const size_t rb = ggml_row_size(type, K);
    const uint8_t *wbase = (const uint8_t *)J->W->data;
    float *wrow = malloc((size_t)K * sizeof(float));
    if (!wrow) return;
    for (int n = n0; n < n1; n++) memset(J->dX + (size_t)n * (size_t)K, 0, (size_t)K * sizeof(float));
    for (int j = 0; j < O; j++) {
        dequant_row(type, wbase + (size_t)j * rb, wrow, K);
        for (int n = n0; n < n1; n++) {
            float dy = J->dY[(size_t)n * (size_t)O + (size_t)j];
            if (dy == 0.0f) continue;
            float *dxn = J->dX + (size_t)n * (size_t)K;
            for (int i = 0; i < K; i++) dxn[i] = fmaf(dy, wrow[i], dxn[i]);
        }
    }
    free(wrow);
}

static runner_vision_lora_w *vis_lora_find_mut(runner_vision_model *vm, const gguf_tensor *base) {
    if (!vm || !vm->lora || !base || vm->lora->n_active <= 0) return NULL;
    runner_vision_lora *vl = vm->lora;
    for (int i = 0; i < vl->n_sites; i++)
        if (vl->sites[i].base == base)
            return (vl->sites[i].r > 0 && vl->sites[i].a && vl->sites[i].b) ? &vl->sites[i] : NULL;
    return NULL;
}

// Differentiates Y[N, O] = X[N, K] @ W[O, K]^T + B + scale * (X @ A^T) @ B^T.
// When `accum_dx` is true, adds into `dX`; otherwise overwrites `dX`.
static bool vis_train_linear_bwd(runner_vision_model *vm, tpool *tp,
                                 const gguf_tensor *W, const float *X,
                                 const float *dY, int N, int K, int O,
                                 float *dX, bool accum_dx) {
    float *base_dx = accum_dx ? malloc((size_t)N * (size_t)K * sizeof(float)) : dX;
    if (!base_dx) return false;
    bool did_gpu = false;
    if (vm->lora && vm->lora->train_gpu && vm->gpu) {
        if (vm->gpu_mu_init) pthread_mutex_lock(&vm->gpu_mu);
        did_gpu = gpu_vision_linear_bwd_x(vm->gpu, vm, W, dY, N, K, O, base_dx);
        if (vm->gpu_mu_init) pthread_mutex_unlock(&vm->gpu_mu);
        if (did_gpu) vm->lora->train_dev_bwd++;
    }
    if (!did_gpu) {
        vis_bwd_x_job job = { W, dY, base_dx, N, K, O };
        if (tp && N >= 4) tpool_run(tp, vis_bwd_x_worker, &job, N);
        else              vis_bwd_x_worker(&job, 0, N);
        if (vm->lora) vm->lora->train_host_bwd++;
    }
    if (accum_dx) {
        for (size_t i = 0; i < (size_t)N * (size_t)K; i++) dX[i] += base_dx[i];
        free(base_dx);
    }

    runner_vision_lora_w *lw = vis_lora_find_mut(vm, W);
    if (lw && lw->r > 0) {
        const bool accum_grad = (lw->trainable && lw->ga && lw->gb);
        const int r = lw->r;
        const float s = lw->scale;
        float t_mid[RUNNER_VISION_LORA_R_MAX];
        float dt_mid[RUNNER_VISION_LORA_R_MAX];
        for (int n = 0; n < N; n++) {
            const float *xn  = X  + (size_t)n * (size_t)K;
            const float *dyn = dY + (size_t)n * (size_t)O;
            float *dxn       = dX + (size_t)n * (size_t)K;
            for (int k = 0; k < r; k++) {
                const float *ak = lw->a + (size_t)k * (size_t)K;
                float acc = 0.0f;
                for (int i = 0; i < K; i++) acc = fmaf(ak[i], xn[i], acc);
                t_mid[k] = acc;
                dt_mid[k] = 0.0f;
            }
            for (int j = 0; j < O; j++) {
                float dyj = dyn[j];
                if (dyj == 0.0f) continue;
                float s_dy = s * dyj;
                const float *bj = lw->b + (size_t)j * (size_t)r;
                if (accum_grad) {
                    float *gbj = lw->gb + (size_t)j * (size_t)r;
                    for (int k = 0; k < r; k++) {
                        gbj[k]    = fmaf(s_dy, t_mid[k], gbj[k]);
                        dt_mid[k] = fmaf(s_dy, bj[k], dt_mid[k]);
                    }
                } else {
                    for (int k = 0; k < r; k++) dt_mid[k] = fmaf(s_dy, bj[k], dt_mid[k]);
                }
            }
            for (int k = 0; k < r; k++) {
                float dtk = dt_mid[k];
                if (dtk == 0.0f) continue;
                const float *ak = lw->a + (size_t)k * (size_t)K;
                if (accum_grad) {
                    float *gak = lw->ga + (size_t)k * (size_t)K;
                    for (int i = 0; i < K; i++) {
                        gak[i] = fmaf(dtk, xn[i], gak[i]);
                        dxn[i] = fmaf(dtk, ak[i], dxn[i]);
                    }
                } else {
                    for (int i = 0; i < K; i++) dxn[i] = fmaf(dtk, ak[i], dxn[i]);
                }
            }
        }
    }
    return true;
}

static inline float vis_gelu_exact_d(float x) {
    return 0.5f * (1.0f + erff(x * 0.7071067811865475244f)) +
           x * 0.39894228040143267794f * expf(-0.5f * x * x);
}

static inline float vis_gelu_tanh_d(float x) {
    const float c = 0.79788456080286535588f, a = 0.044715f;
    float u = c * (x + a * x * x * x);
    float th = tanhf(u);
    float du = c * (1.0f + 3.0f * a * x * x);
    return 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * du;
}

static bool vis_layernorm_rows_bwd(const float *x, const gguf_tensor *tw,
                                   const float *dy, int N, int D, float eps,
                                   bool rms, float *dx, bool accum) {
    float w_stk[1024];
    float *w_heap = NULL;
    const float *w = NULL;
    if (tw) {
        if (tw->type == T_F32) {
            w = (const float *)tw->data;
        } else {
            float *wd = (D <= 1024) ? w_stk : (w_heap = malloc((size_t)D * sizeof(float)));
            if (!wd) return false;
            vis_tensor_to_f32_vec(tw, wd, D);
            w = wd;
        }
    }
    for (int n = 0; n < N; n++) {
        const float *xn  = x  + (size_t)n * (size_t)D;
        const float *dyn = dy + (size_t)n * (size_t)D;
        float *dxn       = dx + (size_t)n * (size_t)D;
        if (rms) {
            double ss = 0.0, dot = 0.0;
            for (int i = 0; i < D; i++) ss += (double)xn[i] * (double)xn[i];
            float inv = 1.0f / sqrtf((float)(ss / (double)D) + eps);
            for (int i = 0; i < D; i++) {
                float gy = dyn[i] * (w ? w[i] : 1.0f);
                dot += (double)gy * (double)xn[i];
            }
            float c = (float)(dot / (double)D) * (inv * inv);
            for (int i = 0; i < D; i++) {
                float gy = dyn[i] * (w ? w[i] : 1.0f);
                float v = inv * (gy - xn[i] * c);
                if (accum) dxn[i] += v; else dxn[i] = v;
            }
        } else {
            double sum = 0.0;
            for (int i = 0; i < D; i++) sum += (double)xn[i];
            float mean = (float)(sum / (double)D);
            double vsum = 0.0;
            for (int i = 0; i < D; i++) {
                double d = (double)xn[i] - (double)mean;
                vsum += d * d;
            }
            float inv = 1.0f / sqrtf((float)(vsum / (double)D) + eps);
            double m1 = 0.0, m2 = 0.0;
            for (int i = 0; i < D; i++) {
                float xhat = (xn[i] - mean) * inv;
                float gy = dyn[i] * (w ? w[i] : 1.0f);
                m1 += (double)gy;
                m2 += (double)gy * (double)xhat;
            }
            float fm1 = (float)(m1 / (double)D), fm2 = (float)(m2 / (double)D);
            for (int i = 0; i < D; i++) {
                float xhat = (xn[i] - mean) * inv;
                float gy = dyn[i] * (w ? w[i] : 1.0f);
                float v = inv * (gy - fm1 - xhat * fm2);
                if (accum) dxn[i] += v; else dxn[i] = v;
            }
        }
    }
    free(w_heap);
    return true;
}

typedef struct {
    const float *Q, *K, *V, *dO;
    float *dQ, *dK, *dV;
    int qkv_stride, k_off, v_off;
    const int *cu_seqlens;
    int n_win, nh, hd, D;
    float scale;
    atomic_int failed;
} vis_attn_bwd_job;

static void vis_attn_bwd_worker(void *ctx, int i0, int i1) {
    vis_attn_bwd_job *J = (vis_attn_bwd_job *)ctx;
    const int nh = J->nh, hd = J->hd, D = J->D;
    float *probs = malloc(16384u * sizeof(float));
    float *dp    = malloc(16384u * sizeof(float));
    int cap = (probs && dp) ? 16384 : 0;
    for (int it = i0; it < i1; it++) {
        int w = it / nh, h = it % nh;
        int s0 = J->cu_seqlens[w], s1 = J->cu_seqlens[w + 1];
        int len = s1 - s0;
        if (len <= 0) continue;
        if (len > cap) {
            float *np = realloc(probs, (size_t)len * sizeof(float));
            float *nd = realloc(dp,    (size_t)len * sizeof(float));
            if (!np || !nd) {
                if (np) probs = np;
                if (nd) dp = nd;
                atomic_store_explicit(&J->failed, 1, memory_order_relaxed);
                continue;
            }
            probs = np; dp = nd; cap = len;
        }
        for (int t = s0; t < s1; t++) {
            memset(J->dQ + (size_t)t * (size_t)J->qkv_stride + (size_t)h * (size_t)hd, 0, (size_t)hd * sizeof(float));
            memset(J->dK + (size_t)t * (size_t)J->qkv_stride + (size_t)J->k_off + (size_t)h * (size_t)hd, 0, (size_t)hd * sizeof(float));
            memset(J->dV + (size_t)t * (size_t)J->qkv_stride + (size_t)J->v_off + (size_t)h * (size_t)hd, 0, (size_t)hd * sizeof(float));
        }
        for (int qi = s0; qi < s1; qi++) {
            const float *qh  = J->Q  + (size_t)qi * (size_t)J->qkv_stride + (size_t)h * (size_t)hd;
            const float *doh = J->dO + (size_t)qi * (size_t)D + (size_t)h * (size_t)hd;
            float *dqh       = J->dQ + (size_t)qi * (size_t)J->qkv_stride + (size_t)h * (size_t)hd;
            float mx = -1e30f;
            for (int j = 0; j < len; j++) {
                const float *kh = J->K + (size_t)(s0 + j) * (size_t)J->qkv_stride + (size_t)J->k_off + (size_t)h * (size_t)hd;
                float dot = 0.0f;
                for (int d = 0; d < hd; d++) dot += qh[d] * kh[d];
                float sc = dot * J->scale;
                probs[j] = sc;
                if (sc > mx) mx = sc;
            }
            double sum = 0.0;
            for (int j = 0; j < len; j++) {
                float e = expf(probs[j] - mx);
                probs[j] = e;
                sum += (double)e;
            }
            float inv = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
            double dot_p_dp = 0.0;
            for (int j = 0; j < len; j++) {
                float p = probs[j] * inv;
                probs[j] = p;
                const float *vh = J->V  + (size_t)(s0 + j) * (size_t)J->qkv_stride + (size_t)J->v_off + (size_t)h * (size_t)hd;
                float *dvh      = J->dV + (size_t)(s0 + j) * (size_t)J->qkv_stride + (size_t)J->v_off + (size_t)h * (size_t)hd;
                float dpj = 0.0f;
                for (int d = 0; d < hd; d++) {
                    dvh[d] += p * doh[d];
                    dpj    += doh[d] * vh[d];
                }
                dp[j] = dpj;
                dot_p_dp += (double)p * (double)dpj;
            }
            float p_dp_mean = (float)dot_p_dp;
            for (int j = 0; j < len; j++) {
                float ds = J->scale * probs[j] * (dp[j] - p_dp_mean);
                const float *kh = J->K  + (size_t)(s0 + j) * (size_t)J->qkv_stride + (size_t)J->k_off + (size_t)h * (size_t)hd;
                float *dkh      = J->dK + (size_t)(s0 + j) * (size_t)J->qkv_stride + (size_t)J->k_off + (size_t)h * (size_t)hd;
                for (int d = 0; d < hd; d++) {
                    dqh[d] += ds * kh[d];
                    dkh[d] += ds * qh[d];
                }
            }
        }
    }
    free(probs);
    free(dp);
}

static void vis_apply_rope_2d(float *Q, float *K, const float *cos_tab, const float *sin_tab,
                              int n_seq, int nh, int hd, int qkv_stride, int k_off,
                              bool pairwise, bool inverse) {
    for (int t = 0; t < n_seq; t++) {
        const float *ct = cos_tab + (size_t)t * (size_t)hd;
        const float *st = sin_tab + (size_t)t * (size_t)hd;
        float *qt = Q + (size_t)t * (size_t)qkv_stride;
        float *kt = K + (size_t)t * (size_t)qkv_stride + (size_t)k_off;
        for (int h = 0; h < nh; h++) {
            float *qh = qt + (size_t)h * (size_t)hd;
            float *kh = kt + (size_t)h * (size_t)hd;
            if (pairwise) {
                for (int k = 0; k < hd; k += 2) {
                    float q0 = qh[k], q1 = qh[k + 1], k0 = kh[k], k1 = kh[k + 1];
                    if (!inverse) {
                        qh[k]     = q0 * ct[k]     - q1 * st[k];
                        qh[k + 1] = q1 * ct[k + 1] + q0 * st[k + 1];
                        kh[k]     = k0 * ct[k]     - k1 * st[k];
                        kh[k + 1] = k1 * ct[k + 1] + k0 * st[k + 1];
                    } else {
                        qh[k]     = q0 * ct[k]     + q1 * st[k + 1];
                        qh[k + 1] = q1 * ct[k + 1] - q0 * st[k];
                        kh[k]     = k0 * ct[k]     + k1 * st[k + 1];
                        kh[k + 1] = k1 * ct[k + 1] - k0 * st[k];
                    }
                }
            } else {
                int half = hd / 2;
                for (int j = 0; j < half; j++) {
                    float q0 = qh[j], q1 = qh[j + half], k0 = kh[j], k1 = kh[j + half];
                    if (!inverse) {
                        qh[j]        = q0 * ct[j]        - q1 * st[j];
                        qh[j + half] = q1 * ct[j + half] + q0 * st[j + half];
                        kh[j]        = k0 * ct[j]        - k1 * st[j];
                        kh[j + half] = k1 * ct[j + half] + k0 * st[j + half];
                    } else {
                        qh[j]        = q0 * ct[j]        + q1 * st[j + half];
                        qh[j + half] = q1 * ct[j + half] - q0 * st[j];
                        kh[j]        = k0 * ct[j]        + k1 * st[j + half];
                        kh[j + half] = k1 * ct[j + half] - k0 * st[j];
                    }
                }
            }
        }
    }
}

bool runner_vision_lora_forward_taped(runner_vision_model *vm, const float *chw,
                                      int img_h, int img_w,
                                      runner_vision_embed *out_emb,
                                      runner_vision_tape **out_tape,
                                      char *err, size_t err_cap) {
    if (!vm || !chw || !out_emb || !out_tape) return false;
    memset(out_emb, 0, sizeof *out_emb);
    *out_tape = NULL;
    const int P = vm->patch_size, M = vm->spatial_merge;
    if (img_h <= 0 || img_w <= 0 || (img_h % (P * M)) != 0 || (img_w % (P * M)) != 0) {
        vis_set_err(err, err_cap, "image %dx%d not divisible by patch*merge %d", img_w, img_h, P * M);
        return false;
    }

    runner_vision_tape *tape = calloc(1, sizeof *tape);
    if (!tape) return false;
    tape->hp = img_h / P; tape->wp = img_w / P;
    tape->hm = tape->hp / M; tape->wm = tape->wp / M;
    tape->n_patches = tape->hp * tape->wp;
    tape->n_merged  = tape->hm * tape->wm;
    tape->n_seq     = tape->n_patches + (vm->has_cls ? 1 : 0);
    tape->D = vm->n_embd;
    tape->QD = vm->qkv_dim > 0 ? vm->qkv_dim : (vm->n_heads * vm->head_dim);
    tape->FF = vm->n_ff;
    tape->nh = vm->n_heads; tape->hd = vm->head_dim;
    tape->mdim = tape->D * M * M;
    const float proj_eps = vm->proj_ln_eps > 0.0f ? vm->proj_ln_eps : 1e-5f;

    const int hp = tape->hp, wp = tape->wp, hm = tape->hm, wm = tape->wm;
    const int n_patches = tape->n_patches, n_merged = tape->n_merged, n_seq = tape->n_seq;
    const int D = tape->D, QD = tape->QD, FF = tape->FF, nh = tape->nh, hd = tape->hd, mdim = tape->mdim;

    tpool *tp = vm->n_threads > 1 ? tpool_create(vm->n_threads) : NULL;
    int *prows = malloc((size_t)n_patches * sizeof(int));
    int *pcols = malloc((size_t)n_patches * sizeof(int));
    tape->blk_in = calloc(RUNNER_VISION_MAX_BLOCKS + 1, sizeof(float *));
    if (!prows || !pcols || !tape->blk_in) goto fail_early;
    for (int b = 0; b <= vm->n_layers; b++) {
        tape->blk_in[b] = calloc((size_t)n_seq * (size_t)D, sizeof(float));
        if (!tape->blk_in[b]) goto fail_early;
    }

    if (vm->kind == RUNNER_VIS_INKLING2V || vm->kind == RUNNER_VIS_QWEN3VL) {
        int idx = 0;
        for (int by = 0; by < hm; by++)
            for (int bx = 0; bx < wm; bx++)
                for (int dy = 0; dy < M; dy++)
                    for (int dx = 0; dx < M; dx++) {
                        prows[idx] = by * M + dy;
                        pcols[idx] = bx * M + dx;
                        idx++;
                    }
    } else {
        for (int r = 0; r < hp; r++)
            for (int c = 0; c < wp; c++) { prows[r * wp + c] = r; pcols[r * wp + c] = c; }
    }

    {
        const int pdim = 3 * P * P;
        float *w_conv  = malloc((size_t)D * (size_t)pdim * sizeof(float));
        float *w_conv1 = vm->patch_embd_w1 ? malloc((size_t)D * (size_t)pdim * sizeof(float)) : NULL;
        float *b_conv  = vm->patch_embd_b  ? malloc((size_t)D * sizeof(float)) : NULL;
        float *pflat   = malloc((size_t)n_patches * (size_t)pdim * sizeof(float));
        if (!w_conv || (vm->patch_embd_w1 && !w_conv1) || (vm->patch_embd_b && !b_conv) || !pflat) {
            free(w_conv); free(w_conv1); free(b_conv); free(pflat);
            goto fail_early;
        }
        const size_t crb = ggml_row_size((int)vm->patch_embd_w->type, pdim);
        for (int d = 0; d < D; d++) {
            dequant_row((int)vm->patch_embd_w->type, (const uint8_t *)vm->patch_embd_w->data + (size_t)d * crb,
                        w_conv + (size_t)d * (size_t)pdim, pdim);
            if (w_conv1) {
                dequant_row((int)vm->patch_embd_w1->type, (const uint8_t *)vm->patch_embd_w1->data + (size_t)d * crb,
                            w_conv1 + (size_t)d * (size_t)pdim, pdim);
                for (int k = 0; k < pdim; k++) w_conv[(size_t)d * (size_t)pdim + (size_t)k] += w_conv1[(size_t)d * (size_t)pdim + (size_t)k];
            }
        }
        free(w_conv1);
        if (b_conv) vis_tensor_to_f32_vec(vm->patch_embd_b, b_conv, D);

        const size_t img_plane = (size_t)img_h * (size_t)img_w;
        for (int p = 0; p < n_patches; p++) {
            int r0 = prows[p] * P, c0 = pcols[p] * P;
            float *dst = pflat + (size_t)p * (size_t)pdim;
            for (int ch = 0; ch < 3; ch++) {
                const float *cp = chw + (size_t)ch * img_plane;
                for (int py = 0; py < P; py++)
                    memcpy(dst + ((size_t)ch * (size_t)P + (size_t)py) * (size_t)P,
                           cp + (size_t)(r0 + py) * (size_t)img_w + (size_t)c0, (size_t)P * sizeof(float));
            }
        }
        float *patch_hidden = tape->blk_in[0] + (vm->has_cls ? (size_t)D : 0u);
        for (int p = 0; p < n_patches; p++) {
            const float *xp = pflat + (size_t)p * (size_t)pdim;
            float *yp = patch_hidden + (size_t)p * (size_t)D;
            for (int d = 0; d < D; d++) {
                const float *wd = w_conv + (size_t)d * (size_t)pdim;
                float s = b_conv ? b_conv[d] : 0.0f;
                for (int k = 0; k < pdim; k++) s += wd[k] * xp[k];
                yp[d] = s;
            }
        }
        free(w_conv); free(b_conv); free(pflat);

        if (vm->pos_embd_w) {
            int n_pos = (int)vm->pos_embd_w->ne[1];
            int side = (int)round(sqrt((double)n_pos));
            float *pos_tab = malloc((size_t)n_pos * (size_t)D * sizeof(float));
            if (!pos_tab) goto fail_early;
            size_t prb = ggml_row_size((int)vm->pos_embd_w->type, D);
            for (int i = 0; i < n_pos; i++)
                dequant_row((int)vm->pos_embd_w->type, (const uint8_t *)vm->pos_embd_w->data + (size_t)i * prb,
                            pos_tab + (size_t)i * (size_t)D, D);
            bool align_c = (vm->kind == RUNNER_VIS_QWEN3VL);
            bool zero_pad = (vm->kind == RUNNER_VIS_MUSE15);
            bool muse_10_xy = (vm->kind == RUNNER_VIS_MUSE15 && !strcmp(vm->proj_type, "muse-glimmer"));
            for (int p = 0; p < n_patches; p++) {
                int ht[2], wt[2];
                float hw[2], ww[2];
                if (muse_10_xy) {
                    vis_bilinear_taps(p / hp, wp, side, align_c, zero_pad, ht, hw);
                    vis_bilinear_taps(p % hp, hp, side, align_c, zero_pad, wt, ww);
                } else {
                    vis_bilinear_taps(prows[p], hp, side, align_c, zero_pad, ht, hw);
                    vis_bilinear_taps(pcols[p], wp, side, align_c, zero_pad, wt, ww);
                }
                float *yp = patch_hidden + (size_t)p * (size_t)D;
                for (int ih = 0; ih < 2; ih++)
                    for (int iw = 0; iw < 2; iw++) {
                        float w4 = hw[ih] * ww[iw];
                        if (w4 == 0.0f) continue;
                        const float *pt = pos_tab + (size_t)(ht[ih] * side + wt[iw]) * (size_t)D;
                        for (int d = 0; d < D; d++) yp[d] += w4 * pt[d];
                    }
            }
            free(pos_tab);
        }
    }

    if (vm->has_cls) {
        vis_tensor_to_f32_vec(vm->class_embd, tape->blk_in[0], D);
        if (vm->class_pos_embd) {
            float *cp = malloc((size_t)D * sizeof(float));
            if (cp) {
                vis_tensor_to_f32_vec(vm->class_pos_embd, cp, D);
                for (int d = 0; d < D; d++) tape->blk_in[0][d] += cp[d];
                free(cp);
            }
        }
    }
    if (vm->pre_ln_w &&
        !vis_layernorm_rows(tape->blk_in[0], vm->pre_ln_w, vm->pre_ln_b, n_seq, D, vm->ln_eps, vm->use_rms_norm, tape->blk_in[0]))
        goto fail_early;

    tape->n_win_segs = 1;
    int cu_full[2] = { 0, n_seq };
    if (vm->kind == RUNNER_VIS_MUSE15) {
        const int wside = vm->pos_embd_w ? (int)round(sqrt((double)vm->pos_embd_w->ne[1])) : 32;
        int nwh = (hp + wside - 1) / wside, nww = (wp + wside - 1) / wside;
        tape->win_idx = malloc((size_t)n_seq * sizeof(int));
        tape->cu_win  = malloc((size_t)(nwh * nww + 1) * sizeof(int));
        float *perm_h = malloc((size_t)n_seq * (size_t)D * sizeof(float));
        int *perm_r   = malloc((size_t)n_seq * sizeof(int));
        int *perm_c   = malloc((size_t)n_seq * sizeof(int));
        if (!tape->win_idx || !tape->cu_win || !perm_h || !perm_r || !perm_c) {
            free(perm_h); free(perm_r); free(perm_c);
            goto fail_early;
        }
        int cur = 0, wcnt = 0;
        tape->cu_win[0] = 0;
        for (int wy = 0; wy < nwh; wy++)
            for (int wx = 0; wx < nww; wx++) {
                int start = cur;
                for (int dy = 0; dy < wside; dy++) {
                    int r = wy * wside + dy;
                    if (r >= hp) continue;
                    for (int dx = 0; dx < wside; dx++) {
                        int c = wx * wside + dx;
                        if (c >= wp) continue;
                        int orig = r * wp + c;
                        tape->win_idx[cur] = orig;
                        perm_r[cur] = prows[orig];
                        perm_c[cur] = pcols[orig];
                        memcpy(perm_h + (size_t)cur * (size_t)D,
                               tape->blk_in[0] + (size_t)orig * (size_t)D, (size_t)D * sizeof(float));
                        cur++;
                    }
                }
                if (cur > start) tape->cu_win[++wcnt] = cur;
            }
        tape->n_win_segs = wcnt;
        memcpy(tape->blk_in[0], perm_h, (size_t)n_seq * (size_t)D * sizeof(float));
        memcpy(prows, perm_r, (size_t)n_seq * sizeof(int));
        memcpy(pcols, perm_c, (size_t)n_seq * sizeof(int));
        free(perm_h); free(perm_r); free(perm_c);
    }

    tape->cos_tab = malloc((size_t)n_seq * (size_t)hd * sizeof(float));
    tape->sin_tab = malloc((size_t)n_seq * (size_t)hd * sizeof(float));
    if (!tape->cos_tab || !tape->sin_tab) goto fail_early;
    vis_build_rope_table(vm, hp, wp, prows, pcols, n_seq, tape->cos_tab, tape->sin_tab);
    free(prows); free(pcols); prows = pcols = NULL;

    {
        float *normed  = malloc((size_t)n_seq * (size_t)D * sizeof(float));
        float *qkv_buf = malloc((size_t)n_seq * 3u * (size_t)QD * sizeof(float));
        float *att_out = malloc((size_t)n_seq * (size_t)QD * sizeof(float));
        float *proj_o  = malloc((size_t)n_seq * (size_t)D * sizeof(float));
        float *ff_up   = malloc((size_t)n_seq * (size_t)FF * sizeof(float));
        float *ff_gate = (vm->kind == RUNNER_VIS_PIXTRAL) ? malloc((size_t)n_seq * (size_t)FF * sizeof(float)) : NULL;
        if (!normed || !qkv_buf || !att_out || !proj_o || !ff_up || (vm->kind == RUNNER_VIS_PIXTRAL && !ff_gate)) {
            free(normed); free(qkv_buf); free(att_out); free(proj_o); free(ff_up); free(ff_gate);
            goto fail_early;
        }
        const float attn_scale = 1.0f / sqrtf((float)hd);
        const bool pairwise_rope = (vm->kind != RUNNER_VIS_QWEN3VL);
        bool ok = true;
        for (int b = 0; ok && b < vm->n_layers; b++) {
            const runner_vision_block *blk = &vm->blocks[b];
            const float *hin = tape->blk_in[b];
            float *hout      = tape->blk_in[b + 1];
            memcpy(hout, hin, (size_t)n_seq * (size_t)D * sizeof(float));

            if (!vis_layernorm_rows(hout, blk->ln1_w, blk->ln1_b, n_seq, D, vm->ln_eps, vm->use_rms_norm, normed)) { ok = false; break; }
            float *Q, *K, *V;
            int qkv_stride, k_off, v_off;
            if (blk->attn_qkv_w) {
                ok = vis_train_linear_fwd(vm, tp, blk->attn_qkv_w, blk->attn_qkv_b, normed, n_seq, D, 3 * QD, qkv_buf);
                Q = K = V = qkv_buf; qkv_stride = 3 * QD; k_off = QD; v_off = 2 * QD;
            } else {
                Q = qkv_buf; K = qkv_buf + (size_t)n_seq * (size_t)QD; V = qkv_buf + 2u * (size_t)n_seq * (size_t)QD;
                ok = vis_train_linear_fwd(vm, tp, blk->attn_q_w, blk->attn_q_b, normed, n_seq, D, QD, Q) &&
                     vis_train_linear_fwd(vm, tp, blk->attn_k_w, blk->attn_k_b, normed, n_seq, D, QD, K) &&
                     vis_train_linear_fwd(vm, tp, blk->attn_v_w, blk->attn_v_b, normed, n_seq, D, QD, V);
                qkv_stride = QD; k_off = 0; v_off = 0;
            }
            if (!ok) break;
            vis_apply_rope_2d(Q, K, tape->cos_tab, tape->sin_tab, n_seq, nh, hd, qkv_stride, k_off, pairwise_rope, false);

            const int *cus = cu_full;
            int nw = 1;
            if (vm->kind == RUNNER_VIS_MUSE15 && tape->cu_win) {
                bool is_full = (((b + 1) % 4) == 0) || (b == vm->n_layers - 1);
                if (!is_full) { cus = tape->cu_win; nw = tape->n_win_segs; }
            }
            vis_attn_job aj = { Q, K, V, att_out, qkv_stride, k_off, v_off, cus, nw, nh, hd, QD, attn_scale, 0 };
            if (tp) tpool_run(tp, vis_attn_worker, &aj, nw * nh);
            else    vis_attn_worker(&aj, 0, nw * nh);
            if (atomic_load_explicit(&aj.failed, memory_order_relaxed)) { ok = false; break; }

            ok = vis_train_linear_fwd(vm, tp, blk->attn_out_w, blk->attn_out_b, att_out, n_seq, QD, D, proj_o);
            if (!ok) break;
            if (blk->ls1_w) {
                float *ls = malloc((size_t)D * sizeof(float));
                if (!ls) { ok = false; break; }
                vis_tensor_to_f32_vec(blk->ls1_w, ls, D);
                for (int t = 0; t < n_seq; t++)
                    for (int d = 0; d < D; d++) hout[(size_t)t * (size_t)D + (size_t)d] += proj_o[(size_t)t * (size_t)D + (size_t)d] * ls[d];
                free(ls);
            } else {
                for (size_t i = 0; i < (size_t)n_seq * (size_t)D; i++) hout[i] += proj_o[i];
            }

            if (!vis_layernorm_rows(hout, blk->ln2_w, blk->ln2_b, n_seq, D, vm->ln_eps, vm->use_rms_norm, normed)) { ok = false; break; }
            if (blk->ffn_gate_w) {
                ok = vis_train_linear_fwd(vm, tp, blk->ffn_gate_w, blk->ffn_gate_b, normed, n_seq, D, FF, ff_gate) &&
                     vis_train_linear_fwd(vm, tp, blk->ffn_up_w,   blk->ffn_up_b,   normed, n_seq, D, FF, ff_up);
                if (!ok) break;
                for (size_t i = 0; i < (size_t)n_seq * (size_t)FF; i++) ff_up[i] *= silu_f(ff_gate[i]);
            } else {
                ok = vis_train_linear_fwd(vm, tp, blk->ffn_up_w, blk->ffn_up_b, normed, n_seq, D, FF, ff_up);
                if (!ok) break;
                if (vm->kind == RUNNER_VIS_QWEN3VL || vm->kind == RUNNER_VIS_KIMI_K3)
                    for (size_t i = 0; i < (size_t)n_seq * (size_t)FF; i++) ff_up[i] = vis_gelu_tanh(ff_up[i]);
                else
                    for (size_t i = 0; i < (size_t)n_seq * (size_t)FF; i++) ff_up[i] = vis_gelu_exact(ff_up[i]);
            }
            ok = vis_train_linear_fwd(vm, tp, blk->ffn_down_w, blk->ffn_down_b, ff_up, n_seq, FF, D, proj_o);
            if (!ok) break;
            if (blk->ls2_w) {
                float *ls = malloc((size_t)D * sizeof(float));
                if (!ls) { ok = false; break; }
                vis_tensor_to_f32_vec(blk->ls2_w, ls, D);
                for (int t = 0; t < n_seq; t++)
                    for (int d = 0; d < D; d++) hout[(size_t)t * (size_t)D + (size_t)d] += proj_o[(size_t)t * (size_t)D + (size_t)d] * ls[d];
                free(ls);
            } else {
                for (size_t i = 0; i < (size_t)n_seq * (size_t)D; i++) hout[i] += proj_o[i];
            }
        }
        free(normed); free(qkv_buf); free(att_out); free(proj_o); free(ff_up); free(ff_gate);
        if (!ok) goto fail_early;
    }

    tape->pre_post_ln = malloc((size_t)n_patches * (size_t)D * sizeof(float));
    tape->merged      = malloc((size_t)n_merged  * (size_t)mdim * sizeof(float));
    float *patches    = malloc((size_t)n_patches * (size_t)D * sizeof(float));
    float *result     = malloc((size_t)n_merged  * (size_t)vm->proj_dim * sizeof(float));
    if (!tape->pre_post_ln || !tape->merged || !patches || !result) {
        free(patches); free(result);
        goto fail_early;
    }
    if (tape->win_idx) {
        for (int t = 0; t < n_seq; t++)
            memcpy(patches + (size_t)tape->win_idx[t] * (size_t)D,
                   tape->blk_in[vm->n_layers] + (size_t)t * (size_t)D, (size_t)D * sizeof(float));
    } else {
        memcpy(patches, tape->blk_in[vm->n_layers] + (vm->has_cls ? (size_t)D : 0u),
               (size_t)n_patches * (size_t)D * sizeof(float));
    }
    memcpy(tape->pre_post_ln, patches, (size_t)n_patches * (size_t)D * sizeof(float));

    if ((vm->post_ln_w &&
         !vis_layernorm_rows(patches, vm->post_ln_w, vm->post_ln_b, n_patches, D, vm->ln_eps, vm->use_rms_norm, patches)) ||
        (vm->mm_input_norm_w &&
         !vis_layernorm_rows(patches, vm->mm_input_norm_w, NULL, n_patches, D, vm->ln_eps, true, patches))) {
        free(patches); free(result);
        goto fail_early;
    }

    if (vm->kind == RUNNER_VIS_INKLING2V || vm->kind == RUNNER_VIS_QWEN3VL) {
        memcpy(tape->merged, patches, (size_t)n_merged * (size_t)mdim * sizeof(float));
    } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
        for (int by = 0; by < hm; by++)
            for (int bx = 0; bx < wm; bx++) {
                float *dst = tape->merged + ((size_t)by * (size_t)wm + (size_t)bx) * (size_t)mdim;
                for (int dy = 0; dy < M; dy++)
                    for (int dx = 0; dx < M; dx++) {
                        const float *src = patches + ((size_t)(by * M + dy) * (size_t)wp + (size_t)(bx * M + dx)) * (size_t)D;
                        memcpy(dst + (size_t)(dy * M + dx) * (size_t)D, src, (size_t)D * sizeof(float));
                    }
            }
    } else {
        for (int by = 0; by < hm; by++)
            for (int bx = 0; bx < wm; bx++) {
                float *dst = tape->merged + ((size_t)by * (size_t)wm + (size_t)bx) * (size_t)mdim;
                for (int dy = 0; dy < M; dy++)
                    for (int dx = 0; dx < M; dx++) {
                        const float *src = patches + ((size_t)(by * M + dy) * (size_t)wp + (size_t)(bx * M + dx)) * (size_t)D;
                        int sub = dy * M + dx;
                        for (int d = 0; d < D; d++) dst[(size_t)d * (size_t)(M * M) + (size_t)sub] = src[d];
                    }
            }
    }
    free(patches);

    bool ok_mm = true;
    if (vm->kind == RUNNER_VIS_INKLING2V) {
        int h1 = (int)vm->mm1_w->ne[1];
        tape->mm1_pre = malloc((size_t)n_merged * (size_t)h1 * sizeof(float));
        float *mid    = malloc((size_t)n_merged * (size_t)h1 * sizeof(float));
        ok_mm = tape->mm1_pre && mid &&
                vis_train_linear_fwd(vm, tp, vm->mm1_w, vm->mm1_b, tape->merged, n_merged, mdim, h1, tape->mm1_pre);
        if (ok_mm) {
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h1; i++) mid[i] = vis_gelu_exact(tape->mm1_pre[i]);
            ok_mm = vis_train_linear_fwd(vm, tp, vm->mm2_w, vm->mm2_b, mid, n_merged, h1, vm->proj_dim, result);
        }
        free(mid);
    } else if (vm->kind == RUNNER_VIS_QWEN3VL) {
        int h0 = (int)vm->mm0_w->ne[1];
        tape->mm0_pre = malloc((size_t)n_merged * (size_t)h0 * sizeof(float));
        float *mid    = malloc((size_t)n_merged * (size_t)h0 * sizeof(float));
        ok_mm = tape->mm0_pre && mid &&
                vis_train_linear_fwd(vm, tp, vm->mm0_w, vm->mm0_b, tape->merged, n_merged, mdim, h0, tape->mm0_pre);
        if (ok_mm) {
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h0; i++) mid[i] = vis_gelu_exact(tape->mm0_pre[i]);
            ok_mm = vis_train_linear_fwd(vm, tp, vm->mm2_w, vm->mm2_b, mid, n_merged, h0, vm->proj_dim, result);
        }
        free(mid);
    } else if (vm->kind == RUNNER_VIS_PIXTRAL) {
        int hm0 = (int)vm->mm_patch_merger_w->ne[1], h1 = (int)vm->mm1_w->ne[1];
        tape->mm0_pre = malloc((size_t)n_merged * (size_t)hm0 * sizeof(float));
        tape->mm1_pre = malloc((size_t)n_merged * (size_t)h1  * sizeof(float));
        float *m1_act = malloc((size_t)n_merged * (size_t)h1  * sizeof(float));
        ok_mm = tape->mm0_pre && tape->mm1_pre && m1_act &&
                vis_train_linear_fwd(vm, tp, vm->mm_patch_merger_w, NULL, tape->merged, n_merged, mdim, hm0, tape->mm0_pre) &&
                vis_train_linear_fwd(vm, tp, vm->mm1_w, vm->mm1_b, tape->mm0_pre, n_merged, hm0, h1, tape->mm1_pre);
        if (ok_mm) {
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h1; i++) m1_act[i] = vis_gelu_tanh(tape->mm1_pre[i]);
            ok_mm = vis_train_linear_fwd(vm, tp, vm->mm2_w, vm->mm2_b, m1_act, n_merged, h1, vm->proj_dim, result);
        }
        free(m1_act);
    } else if (vm->kind == RUNNER_VIS_MUSE15) {
        int h0 = (int)vm->mm0_w->ne[1], h1 = (int)vm->mm1_w->ne[1];
        tape->mm0_pre = malloc((size_t)n_merged * (size_t)h0 * sizeof(float));
        tape->mm1_pre = malloc((size_t)n_merged * (size_t)h1 * sizeof(float));
        tape->mm2_raw = malloc((size_t)n_merged * (size_t)vm->proj_dim * sizeof(float));
        float *m0_act = malloc((size_t)n_merged * (size_t)h0 * sizeof(float));
        float *m1_act = malloc((size_t)n_merged * (size_t)h1 * sizeof(float));
        ok_mm = tape->mm0_pre && tape->mm1_pre && tape->mm2_raw && m0_act && m1_act &&
                vis_train_linear_fwd(vm, tp, vm->mm0_w, vm->mm0_b, tape->merged, n_merged, mdim, h0, tape->mm0_pre);
        if (ok_mm) {
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h0; i++) m0_act[i] = vis_gelu_exact(tape->mm0_pre[i]);
            ok_mm = vis_train_linear_fwd(vm, tp, vm->mm1_w, vm->mm1_b, m0_act, n_merged, h0, h1, tape->mm1_pre);
        }
        if (ok_mm) {
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h1; i++) m1_act[i] = vis_gelu_exact(tape->mm1_pre[i]);
            ok_mm = vis_train_linear_fwd(vm, tp, vm->mm2_w, vm->mm2_b, m1_act, n_merged, h1, vm->proj_dim, tape->mm2_raw);
        }
        if (ok_mm) {
            ok_mm = vis_layernorm_rows(tape->mm2_raw, NULL, NULL, n_merged, vm->proj_dim, 1e-5f, true, result);
        }
        free(m0_act); free(m1_act);
    } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
        int h0 = (int)vm->mm0_w->ne[1];
        tape->mm0_pre = malloc((size_t)n_merged * (size_t)h0 * sizeof(float));
        tape->mm2_raw = malloc((size_t)n_merged * (size_t)vm->proj_dim * sizeof(float));
        float *mid    = malloc((size_t)n_merged * (size_t)h0 * sizeof(float));
        ok_mm = tape->mm0_pre && tape->mm2_raw && mid &&
                vis_train_linear_fwd(vm, tp, vm->mm0_w, vm->mm0_b, tape->merged, n_merged, mdim, h0, tape->mm0_pre);
        if (ok_mm) {
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h0; i++) mid[i] = vis_gelu_exact(tape->mm0_pre[i]);
            ok_mm = vis_train_linear_fwd(vm, tp, vm->mm2_w, vm->mm2_b, mid, n_merged, h0, vm->proj_dim, tape->mm2_raw);
        }
        if (ok_mm) {
            ok_mm = vis_layernorm_rows(tape->mm2_raw, vm->mm_post_norm_w, NULL, n_merged, vm->proj_dim, proj_eps, true, result);
        }
        free(mid);
    }
    if (tp) tpool_destroy(tp);
    if (!ok_mm) {
        free(result);
        runner_vision_tape_free(tape);
        vis_set_err(err, err_cap, "vision taped projector forward failed");
        return false;
    }

    out_emb->data     = result;
    out_emb->n_tokens = n_merged;
    out_emb->proj_dim = vm->proj_dim;
    out_emb->patch_h  = hp;
    out_emb->patch_w  = wp;
    out_emb->merged_h = hm;
    out_emb->merged_w = wm;
    *out_tape = tape;
    return true;

fail_early:
    free(prows); free(pcols);
    if (tp) tpool_destroy(tp);
    runner_vision_tape_free(tape);
    vis_set_err(err, err_cap, "vision taped forward allocation failed");
    return false;
}

bool runner_vision_lora_backward(runner_vision_model *vm, runner_vision_tape *tape,
                                 const float *d_emb, char *err, size_t err_cap) {
    if (!vm || !tape || !d_emb) {
        runner_vision_tape_free(tape);
        return false;
    }
    if (!vm->lora || vm->lora->n_active <= 0) {
        runner_vision_tape_free(tape);
        return true;
    }
    const int M = vm->spatial_merge;
    const int wp = tape->wp, hm = tape->hm, wm = tape->wm;
    const int n_patches = tape->n_patches, n_merged = tape->n_merged, n_seq = tape->n_seq;
    const int D = tape->D, QD = tape->QD, FF = tape->FF, nh = tape->nh, hd = tape->hd, mdim = tape->mdim;

    tpool *tp = vm->n_threads > 1 ? tpool_create(vm->n_threads) : NULL;
    float *d_merged = calloc((size_t)n_merged * (size_t)mdim, sizeof(float));
    if (!d_merged) {
        if (tp) tpool_destroy(tp);
        runner_vision_tape_free(tape);
        vis_set_err(err, err_cap, "out of memory in vision projector backward");
        return false;
    }

    // 1. Multimodal Projector & Merger Backward
    bool ok = true;
    if (vm->kind == RUNNER_VIS_INKLING2V) {
        int h1 = (int)vm->mm1_w->ne[1];
        float *mid   = calloc((size_t)n_merged * (size_t)h1, sizeof(float));
        float *d_mid = calloc((size_t)n_merged * (size_t)h1, sizeof(float));
        if (!mid || !d_mid) ok = false;
        else {
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h1; i++) mid[i] = vis_gelu_exact(tape->mm1_pre[i]);
            ok = vis_train_linear_bwd(vm, tp, vm->mm2_w, mid, d_emb, n_merged, h1, vm->proj_dim, d_mid, false);
            if (ok) {
                for (size_t i = 0; i < (size_t)n_merged * (size_t)h1; i++) d_mid[i] *= vis_gelu_exact_d(tape->mm1_pre[i]);
                ok = vis_train_linear_bwd(vm, tp, vm->mm1_w, tape->merged, d_mid, n_merged, mdim, h1, d_merged, false);
            }
        }
        free(mid); free(d_mid);
    } else if (vm->kind == RUNNER_VIS_QWEN3VL) {
        int h0 = (int)vm->mm0_w->ne[1];
        float *mid   = calloc((size_t)n_merged * (size_t)h0, sizeof(float));
        float *d_mid = calloc((size_t)n_merged * (size_t)h0, sizeof(float));
        if (!mid || !d_mid) ok = false;
        else {
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h0; i++) mid[i] = vis_gelu_exact(tape->mm0_pre[i]);
            ok = vis_train_linear_bwd(vm, tp, vm->mm2_w, mid, d_emb, n_merged, h0, vm->proj_dim, d_mid, false);
            if (ok) {
                for (size_t i = 0; i < (size_t)n_merged * (size_t)h0; i++) d_mid[i] *= vis_gelu_exact_d(tape->mm0_pre[i]);
                ok = vis_train_linear_bwd(vm, tp, vm->mm0_w, tape->merged, d_mid, n_merged, mdim, h0, d_merged, false);
            }
        }
        free(mid); free(d_mid);
    } else if (vm->kind == RUNNER_VIS_PIXTRAL) {
        int hm0 = (int)vm->mm_patch_merger_w->ne[1], h1 = (int)vm->mm1_w->ne[1];
        float *m1_act = calloc((size_t)n_merged * (size_t)h1,  sizeof(float));
        float *d_m1   = calloc((size_t)n_merged * (size_t)h1,  sizeof(float));
        float *d_m0   = calloc((size_t)n_merged * (size_t)hm0, sizeof(float));
        if (!m1_act || !d_m1 || !d_m0) ok = false;
        else {
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h1; i++) m1_act[i] = vis_gelu_tanh(tape->mm1_pre[i]);
            ok = vis_train_linear_bwd(vm, tp, vm->mm2_w, m1_act, d_emb, n_merged, h1, vm->proj_dim, d_m1, false);
            if (ok) {
                for (size_t i = 0; i < (size_t)n_merged * (size_t)h1; i++) d_m1[i] *= vis_gelu_tanh_d(tape->mm1_pre[i]);
                ok = vis_train_linear_bwd(vm, tp, vm->mm1_w, tape->mm0_pre, d_m1, n_merged, hm0, h1, d_m0, false) &&
                     vis_train_linear_bwd(vm, tp, vm->mm_patch_merger_w, tape->merged, d_m0, n_merged, mdim, hm0, d_merged, false);
            }
        }
        free(m1_act); free(d_m1); free(d_m0);
    } else if (vm->kind == RUNNER_VIS_MUSE15) {
        int h0 = (int)vm->mm0_w->ne[1], h1 = (int)vm->mm1_w->ne[1];
        float *d_mm2_raw = calloc((size_t)n_merged * (size_t)vm->proj_dim, sizeof(float));
        float *m0_act    = calloc((size_t)n_merged * (size_t)h0, sizeof(float));
        float *m1_act    = calloc((size_t)n_merged * (size_t)h1, sizeof(float));
        float *d_m1      = calloc((size_t)n_merged * (size_t)h1, sizeof(float));
        float *d_m0      = calloc((size_t)n_merged * (size_t)h0, sizeof(float));
        if (!d_mm2_raw || !m0_act || !m1_act || !d_m1 || !d_m0) ok = false;
        else {
            // Adjoint of trailing unweighted perception_emb_norm RMSNorm(1e-5)
            ok = vis_layernorm_rows_bwd(tape->mm2_raw, NULL, d_emb, n_merged, vm->proj_dim, 1e-5f, true, d_mm2_raw, false);
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h0; i++) m0_act[i] = vis_gelu_exact(tape->mm0_pre[i]);
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h1; i++) m1_act[i] = vis_gelu_exact(tape->mm1_pre[i]);
            if (ok) ok = vis_train_linear_bwd(vm, tp, vm->mm2_w, m1_act, d_mm2_raw, n_merged, h1, vm->proj_dim, d_m1, false);
            if (ok) {
                for (size_t i = 0; i < (size_t)n_merged * (size_t)h1; i++) d_m1[i] *= vis_gelu_exact_d(tape->mm1_pre[i]);
                ok = vis_train_linear_bwd(vm, tp, vm->mm1_w, m0_act, d_m1, n_merged, h0, h1, d_m0, false);
            }
            if (ok) {
                for (size_t i = 0; i < (size_t)n_merged * (size_t)h0; i++) d_m0[i] *= vis_gelu_exact_d(tape->mm0_pre[i]);
                ok = vis_train_linear_bwd(vm, tp, vm->mm0_w, tape->merged, d_m0, n_merged, mdim, h0, d_merged, false);
            }
        }
        free(d_mm2_raw); free(m0_act); free(m1_act); free(d_m1); free(d_m0);
    } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
        int h0 = (int)vm->mm0_w->ne[1];
        float *d_mm2_raw = calloc((size_t)n_merged * (size_t)vm->proj_dim, sizeof(float));
        float *mid       = calloc((size_t)n_merged * (size_t)h0, sizeof(float));
        float *d_mid     = calloc((size_t)n_merged * (size_t)h0, sizeof(float));
        if (!d_mm2_raw || !mid || !d_mid) ok = false;
        else {
            float bwd_proj_eps = vm->proj_ln_eps > 0.0f ? vm->proj_ln_eps : 1e-5f;
            ok = vis_layernorm_rows_bwd(tape->mm2_raw, vm->mm_post_norm_w, d_emb, n_merged,
                                        vm->proj_dim, bwd_proj_eps, true, d_mm2_raw, false);
            for (size_t i = 0; i < (size_t)n_merged * (size_t)h0; i++) mid[i] = vis_gelu_exact(tape->mm0_pre[i]);
            if (ok) ok = vis_train_linear_bwd(vm, tp, vm->mm2_w, mid, d_mm2_raw, n_merged, h0, vm->proj_dim, d_mid, false);
            if (ok) {
                for (size_t i = 0; i < (size_t)n_merged * (size_t)h0; i++) d_mid[i] *= vis_gelu_exact_d(tape->mm0_pre[i]);
                ok = vis_train_linear_bwd(vm, tp, vm->mm0_w, tape->merged, d_mid, n_merged, mdim, h0, d_merged, false);
            }
        }
        free(d_mm2_raw); free(mid); free(d_mid);
    }

    bool has_vit_lora = false;
    for (int i = 0; i < vm->lora->n_sites; i++)
        if (!vm->lora->sites[i].is_proj && vm->lora->sites[i].r > 0) { has_vit_lora = true; break; }

    if (!ok || !has_vit_lora) {
        free(d_merged);
        if (tp) tpool_destroy(tp);
        runner_vision_tape_free(tape);
        if (!ok) vis_set_err(err, err_cap, "vision projector backward failed");
        return ok;
    }

    // 2. Spatial 2x2 Unmerge + Post-ViT Norm + Muse Window Permute Adjoint
    float *d_patches = calloc((size_t)n_patches * (size_t)D, sizeof(float));
    float *d_hid     = calloc((size_t)n_seq     * (size_t)D, sizeof(float));
    if (!d_patches || !d_hid) {
        free(d_patches); free(d_hid); free(d_merged);
        if (tp) tpool_destroy(tp);
        runner_vision_tape_free(tape);
        vis_set_err(err, err_cap, "out of memory in vision unmerge backward");
        return false;
    }
    if (vm->kind == RUNNER_VIS_INKLING2V || vm->kind == RUNNER_VIS_QWEN3VL) {
        memcpy(d_patches, d_merged, (size_t)n_merged * (size_t)mdim * sizeof(float));
    } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
        for (int by = 0; by < hm; by++)
            for (int bx = 0; bx < wm; bx++) {
                const float *src = d_merged + ((size_t)by * (size_t)wm + (size_t)bx) * (size_t)mdim;
                for (int dy = 0; dy < M; dy++)
                    for (int dx = 0; dx < M; dx++) {
                        float *dst = d_patches + ((size_t)(by * M + dy) * (size_t)wp + (size_t)(bx * M + dx)) * (size_t)D;
                        memcpy(dst, src + (size_t)(dy * M + dx) * (size_t)D, (size_t)D * sizeof(float));
                    }
            }
    } else {
        for (int by = 0; by < hm; by++)
            for (int bx = 0; bx < wm; bx++) {
                const float *src = d_merged + ((size_t)by * (size_t)wm + (size_t)bx) * (size_t)mdim;
                for (int dy = 0; dy < M; dy++)
                    for (int dx = 0; dx < M; dx++) {
                        float *dst = d_patches + ((size_t)(by * M + dy) * (size_t)wp + (size_t)(bx * M + dx)) * (size_t)D;
                        int sub = dy * M + dx;
                        for (int d = 0; d < D; d++) dst[d] = src[(size_t)d * (size_t)(M * M) + (size_t)sub];
                    }
            }
    }
    free(d_merged);

    if (vm->mm_input_norm_w) {
        float *tmp = malloc((size_t)n_patches * (size_t)D * sizeof(float));
        if (!tmp) { free(d_patches); free(d_hid); if (tp) tpool_destroy(tp); runner_vision_tape_free(tape); return false; }
        const float *in_x = tape->pre_post_ln;
        float *post_ln_out = NULL;
        if (vm->post_ln_w) {
            post_ln_out = malloc((size_t)n_patches * (size_t)D * sizeof(float));
            if (!post_ln_out ||
                !vis_layernorm_rows(tape->pre_post_ln, vm->post_ln_w, vm->post_ln_b, n_patches, D, vm->ln_eps, vm->use_rms_norm, post_ln_out)) {
                free(post_ln_out); free(tmp); free(d_patches); free(d_hid);
                if (tp) tpool_destroy(tp);
                runner_vision_tape_free(tape);
                return false;
            }
            in_x = post_ln_out;
        }
        if (!vis_layernorm_rows_bwd(in_x, vm->mm_input_norm_w, d_patches, n_patches, D, vm->ln_eps, true, tmp, false)) {
            free(post_ln_out); free(tmp); free(d_patches); free(d_hid);
            if (tp) tpool_destroy(tp);
            runner_vision_tape_free(tape);
            return false;
        }
        memcpy(d_patches, tmp, (size_t)n_patches * (size_t)D * sizeof(float));
        free(post_ln_out);
        free(tmp);
    }
    if (vm->post_ln_w) {
        float *tmp = malloc((size_t)n_patches * (size_t)D * sizeof(float));
        if (!tmp ||
            !vis_layernorm_rows_bwd(tape->pre_post_ln, vm->post_ln_w, d_patches, n_patches, D, vm->ln_eps, vm->use_rms_norm, tmp, false)) {
            free(tmp); free(d_patches); free(d_hid);
            if (tp) tpool_destroy(tp);
            runner_vision_tape_free(tape);
            return false;
        }
        memcpy(d_patches, tmp, (size_t)n_patches * (size_t)D * sizeof(float));
        free(tmp);
    }

    if (tape->win_idx) {
        for (int t = 0; t < n_seq; t++)
            memcpy(d_hid + (size_t)t * (size_t)D,
                   d_patches + (size_t)tape->win_idx[t] * (size_t)D, (size_t)D * sizeof(float));
    } else {
        // When has_cls is true, row 0 (CLS) was dropped before spatial merge, so d_hid[0..D-1] stays 0.
        memcpy(d_hid + (vm->has_cls ? (size_t)D : 0u), d_patches, (size_t)n_patches * (size_t)D * sizeof(float));
    }
    free(d_patches);

    // 3. Reverse ViT Blocks Loop (b = n_layers - 1 .. 0) with Exact Block Recompute
    int cu_full[2] = { 0, n_seq };
    const float attn_scale = 1.0f / sqrtf((float)hd);
    const bool pairwise_rope = (vm->kind != RUNNER_VIS_QWEN3VL);

    float *norm1   = malloc((size_t)n_seq * (size_t)D * sizeof(float));
    float *qkv_buf = malloc((size_t)n_seq * 3u * (size_t)QD * sizeof(float));
    float *dqkv    = malloc((size_t)n_seq * 3u * (size_t)QD * sizeof(float));
    float *att_out = malloc((size_t)n_seq * (size_t)QD * sizeof(float));
    float *d_att   = malloc((size_t)n_seq * (size_t)QD * sizeof(float));
    float *proj_o  = malloc((size_t)n_seq * (size_t)D * sizeof(float));
    float *h_mid   = malloc((size_t)n_seq * (size_t)D * sizeof(float));
    float *norm2   = malloc((size_t)n_seq * (size_t)D * sizeof(float));
    float *d_norm  = malloc((size_t)n_seq * (size_t)D * sizeof(float));
    float *d_proj  = malloc((size_t)n_seq * (size_t)D * sizeof(float));
    float *ff_up_pre = malloc((size_t)n_seq * (size_t)FF * sizeof(float));
    float *ff_act    = malloc((size_t)n_seq * (size_t)FF * sizeof(float));
    float *d_ff_up   = malloc((size_t)n_seq * (size_t)FF * sizeof(float));
    float *ff_gt_pre = (vm->kind == RUNNER_VIS_PIXTRAL) ? malloc((size_t)n_seq * (size_t)FF * sizeof(float)) : NULL;
    float *d_ff_gt   = (vm->kind == RUNNER_VIS_PIXTRAL) ? malloc((size_t)n_seq * (size_t)FF * sizeof(float)) : NULL;
    if (!norm1 || !qkv_buf || !dqkv || !att_out || !d_att || !proj_o || !h_mid ||
        !norm2 || !d_norm || !d_proj || !ff_up_pre || !ff_act || !d_ff_up ||
        (vm->kind == RUNNER_VIS_PIXTRAL && (!ff_gt_pre || !d_ff_gt))) {
        ok = false;
    }

    for (int b = vm->n_layers - 1; ok && b >= 0; b--) {
        const runner_vision_block *blk = &vm->blocks[b];
        const float *hin = tape->blk_in[b];

        // Recompute block b forward intermediates
        if (!vis_layernorm_rows(hin, blk->ln1_w, blk->ln1_b, n_seq, D, vm->ln_eps, vm->use_rms_norm, norm1)) { ok = false; break; }
        float *Q, *K, *V, *dQ, *dK, *dV;
        int qkv_stride, k_off, v_off;
        if (blk->attn_qkv_w) {
            ok = vis_train_linear_fwd(vm, tp, blk->attn_qkv_w, blk->attn_qkv_b, norm1, n_seq, D, 3 * QD, qkv_buf);
            Q = K = V = qkv_buf; dQ = dK = dV = dqkv;
            qkv_stride = 3 * QD; k_off = QD; v_off = 2 * QD;
        } else {
            Q  = qkv_buf; K  = qkv_buf + (size_t)n_seq * (size_t)QD; V  = qkv_buf + 2u * (size_t)n_seq * (size_t)QD;
            dQ = dqkv;    dK = dqkv    + (size_t)n_seq * (size_t)QD; dV = dqkv    + 2u * (size_t)n_seq * (size_t)QD;
            ok = vis_train_linear_fwd(vm, tp, blk->attn_q_w, blk->attn_q_b, norm1, n_seq, D, QD, Q) &&
                 vis_train_linear_fwd(vm, tp, blk->attn_k_w, blk->attn_k_b, norm1, n_seq, D, QD, K) &&
                 vis_train_linear_fwd(vm, tp, blk->attn_v_w, blk->attn_v_b, norm1, n_seq, D, QD, V);
            qkv_stride = QD; k_off = 0; v_off = 0;
        }
        if (!ok) break;
        vis_apply_rope_2d(Q, K, tape->cos_tab, tape->sin_tab, n_seq, nh, hd, qkv_stride, k_off, pairwise_rope, false);

        const int *cus = cu_full;
        int nw = 1;
        if (vm->kind == RUNNER_VIS_MUSE15 && tape->cu_win) {
            bool is_full = (((b + 1) % 4) == 0) || (b == vm->n_layers - 1);
            if (!is_full) { cus = tape->cu_win; nw = tape->n_win_segs; }
        }
        vis_attn_job aj = { Q, K, V, att_out, qkv_stride, k_off, v_off, cus, nw, nh, hd, QD, attn_scale, 0 };
        if (tp) tpool_run(tp, vis_attn_worker, &aj, nw * nh);
        else    vis_attn_worker(&aj, 0, nw * nh);
        if (atomic_load_explicit(&aj.failed, memory_order_relaxed)) { ok = false; break; }

        ok = vis_train_linear_fwd(vm, tp, blk->attn_out_w, blk->attn_out_b, att_out, n_seq, QD, D, proj_o);
        if (!ok) break;
        memcpy(h_mid, hin, (size_t)n_seq * (size_t)D * sizeof(float));
        if (blk->ls1_w) {
            float *ls = malloc((size_t)D * sizeof(float));
            if (!ls) { ok = false; break; }
            vis_tensor_to_f32_vec(blk->ls1_w, ls, D);
            for (int t = 0; t < n_seq; t++)
                for (int d = 0; d < D; d++) h_mid[(size_t)t * (size_t)D + (size_t)d] += proj_o[(size_t)t * (size_t)D + (size_t)d] * ls[d];
            free(ls);
        } else {
            for (size_t i = 0; i < (size_t)n_seq * (size_t)D; i++) h_mid[i] += proj_o[i];
        }

        if (!vis_layernorm_rows(h_mid, blk->ln2_w, blk->ln2_b, n_seq, D, vm->ln_eps, vm->use_rms_norm, norm2)) { ok = false; break; }
        if (blk->ffn_gate_w) {
            ok = vis_train_linear_fwd(vm, tp, blk->ffn_gate_w, blk->ffn_gate_b, norm2, n_seq, D, FF, ff_gt_pre) &&
                 vis_train_linear_fwd(vm, tp, blk->ffn_up_w,   blk->ffn_up_b,   norm2, n_seq, D, FF, ff_up_pre);
            if (!ok) break;
            for (size_t i = 0; i < (size_t)n_seq * (size_t)FF; i++) ff_act[i] = ff_up_pre[i] * silu_f(ff_gt_pre[i]);
        } else {
            ok = vis_train_linear_fwd(vm, tp, blk->ffn_up_w, blk->ffn_up_b, norm2, n_seq, D, FF, ff_up_pre);
            if (!ok) break;
            if (vm->kind == RUNNER_VIS_QWEN3VL || vm->kind == RUNNER_VIS_KIMI_K3)
                for (size_t i = 0; i < (size_t)n_seq * (size_t)FF; i++) ff_act[i] = vis_gelu_tanh(ff_up_pre[i]);
            else
                for (size_t i = 0; i < (size_t)n_seq * (size_t)FF; i++) ff_act[i] = vis_gelu_exact(ff_up_pre[i]);
        }

        // ---- FFN Backward ----
        if (blk->ls2_w) {
            float *ls = malloc((size_t)D * sizeof(float));
            if (!ls) { ok = false; break; }
            vis_tensor_to_f32_vec(blk->ls2_w, ls, D);
            for (int t = 0; t < n_seq; t++)
                for (int d = 0; d < D; d++) d_proj[(size_t)t * (size_t)D + (size_t)d] = d_hid[(size_t)t * (size_t)D + (size_t)d] * ls[d];
            free(ls);
        } else {
            memcpy(d_proj, d_hid, (size_t)n_seq * (size_t)D * sizeof(float));
        }

        ok = vis_train_linear_bwd(vm, tp, blk->ffn_down_w, ff_act, d_proj, n_seq, FF, D, d_ff_up, false);
        if (!ok) break;

        if (blk->ffn_gate_w) {
            for (size_t i = 0; i < (size_t)n_seq * (size_t)FF; i++) {
                float dy = d_ff_up[i], g = ff_gt_pre[i], u = ff_up_pre[i];
                float sig = (g < -80.0f) ? 0.0f : (1.0f / (1.0f + expf(-g)));
                float dsilu = (g < -80.0f) ? 0.0f : (sig * (1.0f + g * (1.0f - sig)));
                d_ff_up[i] = dy * (g * sig);
                d_ff_gt[i] = dy * u * dsilu;
            }
            ok = vis_train_linear_bwd(vm, tp, blk->ffn_up_w,   norm2, d_ff_up, n_seq, D, FF, d_norm, false) &&
                 vis_train_linear_bwd(vm, tp, blk->ffn_gate_w, norm2, d_ff_gt, n_seq, D, FF, d_norm, true);
        } else {
            if (vm->kind == RUNNER_VIS_QWEN3VL || vm->kind == RUNNER_VIS_KIMI_K3)
                for (size_t i = 0; i < (size_t)n_seq * (size_t)FF; i++) d_ff_up[i] *= vis_gelu_tanh_d(ff_up_pre[i]);
            else
                for (size_t i = 0; i < (size_t)n_seq * (size_t)FF; i++) d_ff_up[i] *= vis_gelu_exact_d(ff_up_pre[i]);
            ok = vis_train_linear_bwd(vm, tp, blk->ffn_up_w, norm2, d_ff_up, n_seq, D, FF, d_norm, false);
        }
        if (!ok) break;
        // Accumulate ln2 adjoint onto d_hid (dL / d(h_mid))
        if (!vis_layernorm_rows_bwd(h_mid, blk->ln2_w, d_norm, n_seq, D, vm->ln_eps, vm->use_rms_norm, d_hid, true)) { ok = false; break; }

        // ---- Attention Backward ----
        if (blk->ls1_w) {
            float *ls = malloc((size_t)D * sizeof(float));
            if (!ls) { ok = false; break; }
            vis_tensor_to_f32_vec(blk->ls1_w, ls, D);
            for (int t = 0; t < n_seq; t++)
                for (int d = 0; d < D; d++) d_proj[(size_t)t * (size_t)D + (size_t)d] = d_hid[(size_t)t * (size_t)D + (size_t)d] * ls[d];
            free(ls);
        } else {
            memcpy(d_proj, d_hid, (size_t)n_seq * (size_t)D * sizeof(float));
        }

        ok = vis_train_linear_bwd(vm, tp, blk->attn_out_w, att_out, d_proj, n_seq, QD, D, d_att, false);
        if (!ok) break;

        vis_attn_bwd_job abj = { Q, K, V, d_att, dQ, dK, dV, qkv_stride, k_off, v_off, cus, nw, nh, hd, QD, attn_scale, 0 };
        if (tp) tpool_run(tp, vis_attn_bwd_worker, &abj, nw * nh);
        else    vis_attn_bwd_worker(&abj, 0, nw * nh);
        if (atomic_load_explicit(&abj.failed, memory_order_relaxed)) { ok = false; break; }

        vis_apply_rope_2d(dQ, dK, tape->cos_tab, tape->sin_tab, n_seq, nh, hd, qkv_stride, k_off, pairwise_rope, true);

        if (blk->attn_qkv_w) {
            ok = vis_train_linear_bwd(vm, tp, blk->attn_qkv_w, norm1, dqkv, n_seq, D, 3 * QD, d_norm, false);
        } else {
            ok = vis_train_linear_bwd(vm, tp, blk->attn_q_w, norm1, dQ, n_seq, D, QD, d_norm, false) &&
                 vis_train_linear_bwd(vm, tp, blk->attn_k_w, norm1, dK, n_seq, D, QD, d_norm, true) &&
                 vis_train_linear_bwd(vm, tp, blk->attn_v_w, norm1, dV, n_seq, D, QD, d_norm, true);
        }
        if (!ok) break;

        // Accumulate ln1 adjoint onto d_hid (dL / d(hin))
        if (!vis_layernorm_rows_bwd(hin, blk->ln1_w, d_norm, n_seq, D, vm->ln_eps, vm->use_rms_norm, d_hid, true)) { ok = false; break; }
    }

    free(norm1); free(qkv_buf); free(dqkv); free(att_out); free(d_att);
    free(proj_o); free(h_mid); free(norm2); free(d_norm); free(d_proj);
    free(ff_up_pre); free(ff_act); free(d_ff_up); free(ff_gt_pre); free(d_ff_gt);
    free(d_hid);
    if (tp) tpool_destroy(tp);
    runner_vision_tape_free(tape);
    if (!ok) vis_set_err(err, err_cap, "vision ViT block backward failed");
    return ok;
}
